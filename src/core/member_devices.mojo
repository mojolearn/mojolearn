# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ESTIMATOR'S `devices` (Andrew, 2026-12-20: "I DO NOT WANT DUPLICATES." "things that can should be parameters
should be parameters."; docs/plans/NO_DUPLICATES_2026-12-20.md section 2.1, P1 to P3; lane w520-d2, audited and fixed by
lane w520-d2a).

WHAT IT REPLACES. The 35 functions of `parallel_classical`, `parallel_ensemble`, `parallel_forecasting`,
`parallel_gaussian_process`, `parallel_graph` and `parallel_preprocessing` took (estimator, ..., devices) and ran the
estimator's own fit or method with the device plan bound (or split its trees, columns, rows, classes or series over the
devices). They were a second public name for the estimator's own operation; their bodies are the multi-device drivers
of parallel/parallel_devices_entry.mojo. Now `devices` is a constructor parameter of the estimator (core/schema/*.json:
an int list that packs nothing, default None), kept as one of the state's named values.

RESOLVED ONCE (lane w520-d2a; AGENTS.md "No refactor adds cost on a hot path": "a slot or name lookup that the old code
resolved once" is never added to a repeated call). `member_devices_resolve` reads the named values ONCE, when the state
enters the state table (core/member_state_table.mojo `member_state_mint`: construction, clone, load, a waiting
set_params) and when set_params changes them (core/member_host_params.mojo), into the record's `devices` words
(core/member_schema_state.mojo). Every fit, partial step and method call then reads `len(record.devices)`: one length
load and one compare, no scan, no string compare. (The w520-d2 form scanned the named values with a string compare per
value on EVERY call, predict in a loop included.)

ONE DEVICE (`_one_device`): a list of one device, 0, resolves to no `devices`: the ordinary path, the same instructions
as devices=None, so its answer is the devices=None answer by construction; another single device is refused in words.
Only two devices or more reach the drivers (and the verify's multi-driver check, which rewrites a test's [0] to two
ranks, is what runs them against the one-device digest).

WHICH `devices`. Only a class whose `devices` param is an int list that packs nothing (SCHEMA_INT_LIST, SCHEMA_PACK_NONE)
has the drivers' `devices`. The classes that already had a `devices` of their own read it themselves and are not
routed: the neural sessions (an ignored param), cross_vendor's trainer (a hook packing word 10), CausalLM (an ignored
param: one device per LAYER, a placement its member reads at construction; lane w540-p4). (The Parallel* /
Distributed* holders, a count-tail pack, are gone: lane w540-p4 made them the forests', the neighbors estimators',
KernelDensity's and IVFIndex's own `devices`, whose drivers keep their per-device state between calls:
parallel/parallel_devices_kept.mojo.)

NESTED ESTIMATORS (lane w520-d2a, item 2: nothing is silently ignored). A state whose fit runs the estimators nested in
it (a Pipeline's steps, a search's, a meta-estimator's or a calibrator's base estimator: the record's `nested_index`,
kept at its construction) takes its nested estimators' `devices`: their device list, the same for every nested
estimator that names one, becomes this state's (`devices_nested`), and its own fit and calls run with that plan bound
(parallel/parallel_devices_entry.mojo THE NESTED PLAN), so every nested fit and call the meta-estimator runs on its
calling thread reads it. Refused in words, at construction or set_params: nested estimators that name different device
lists (two plans cannot be bound to one thread: core/device_plan.mojo), and a nested estimator whose multi-device work
is a split of its OWN fit or transform that no plan reaches (StandardScaler, MinMaxScaler, RBFSampler: their column and
row splits), which then names the alternative.

THE CPU LIBRARY. `devices` does not apply there (one device, the host): nothing is resolved (comptime), the record's
`devices` stays empty and the estimator's ordinary fit and methods run (no refusal is left for a CPU user).

THE ENTRY. The drivers live with the parallel family (unit meta of the split C library). The C front publishes the
drivers' entry into the late-bound slot (core/member_late_entry.mojo, key MEMBER_DEVICES_LATE_KEY) before the first
call of a state with `devices` (capi/mojolearn_core_capi.mojo `_devices_publish`: one route lookup, a split library's
asks the meta unit); a fit routed by core/member_state_ops.mojo `member_state_fit` and a method routed by the front
read it there (`member_devices_entry`). The request carries the state's table entry and the call the front prepared
(X, y, weights, keywords, the sized dst) by address: no copy, no second admission.

CARE: per call of a state WITHOUT devices: one length compare (`len(record.devices) > 0`), nothing else. Per call of a
state with devices: one late-slot read (a lock and a scan of a few entries), one entry call, the drivers' own costs.
Resolution: once per mint and per set_params (a scan of the class's params and of its named values, and of its nested
estimators' for a meta-estimator). No state of its own: a CPU and a GPU library may both compile this file."""
from core.member_abi import MemberCall, MemberMatrix, MEMBER_OP_FIT
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_NONE, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_ESTIMATOR_LIST, SCHEMA_INT_LIST,
    SCHEMA_PACK_NONE,
)
from core.member_schema_cache import schema_estimator_ref
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.member_state_entry import MemberStatePtr, member_state_find
from core.entry_table import EntryRef, entry_ref_call
from core.member_late_entry import member_late_entry

#: the drivers' entry table (parallel/parallel_devices_entry.mojo `parallel_devices_entry_v1`)
comptime MEMBER_DEVICES_TABLE = "mojolearn.parallel.devices.v1"
#: the drivers' entry's key in the late-bound slot (core/member_late_entry.mojo; the other non-family keys are listed
#: beside core/meta_fitted_copy.mojo META_WALK_COPY_LATE_KEY: -1001, -1002, -1003)
comptime MEMBER_DEVICES_LATE_KEY = -1004
#: the request's forms (int 0 of the descriptor)
comptime MEMBER_DEVICES_FIT = 0      # a fit or partial step: `call` holds X, y, weights and the fit's keyword arrays
comptime MEMBER_DEVICES_CALL = 1     # a method: `call` holds X (and y) and the sized dst; `second` its second output
comptime MEMBER_DEVICES_FIT_RESULT = 2  # a fit whose output is a RESULT (`query`, `sparse`; the fields into `kept`)
#: the descriptor's counts: one address (the request), one int (the form), no float
comptime MEMBER_DEVICES_ADDRESSES = 1
comptime MEMBER_DEVICES_INTS = 1
#: the named value read at resolution
comptime MEMBER_DEVICES_KEY = "devices"


struct MemberDevicesRequest(Movable):
    """One estimator call with `devices` given, as the caller prepared it (every address lives on the caller's frame for
    the whole entry call; the entry only READS through `keys` and `values`, and writes only the call and the outputs the
    ordinary call writes):
      state       the address of the state's table entry (MemberStatePtr; its record holds the resolved `devices`, its
                  `handle` keys the drivers' twins)
      operation   MEMBER_OP_FIT, MEMBER_OP_PARTIAL_FIT, or the method's member operation
      call        the address of the prepared MemberCall (its query flags and block for a family query)
      keys        the address of the call's keyword names (List[String]) and `values` of their values
                  (List[SchemaValue]): a fit's keywords, a method's keywords
      second      a method's second output (rows 0: none), as the ordinary `member_host_call` takes it
      kept        the address of the call's kept outputs (List[ResultArray]), as `member_host_call` takes it
      rows, cols  a fit's X shape as given (the META admission reads them; `member_state_fit`)
      x_inout     a method's X marked writable (MOJOLEARN_ARRAY_INOUT), as `member_host_call` takes it
      decided     the outputs' "when" was decided by the caller (`member_host_call`'s `outputs_decided`)
      query, sparse, noticed
                  a RESULT fit's fit output and sparse form (core/member_state_ops.mojo `member_state_fit_result`), and
                  its answer (a column-vector y's notice), written by the entry"""
    var state: Int
    var operation: Int
    var call: Int
    var keys: Int
    var values: Int
    var second: MemberMatrix
    var kept: Int
    var rows: Int
    var cols: Int
    var x_inout: Bool
    var decided: Bool
    var query: Int
    var sparse: Bool
    var noticed: Bool

    def __init__(out self, state: Int, operation: Int, call: Int, keys: Int, values: Int):
        self.query = 0
        self.sparse = False
        self.noticed = False
        self.state = state
        self.operation = operation
        self.call = call
        self.keys = keys
        self.values = values
        self.second = MemberMatrix()
        self.kept = 0
        self.rows = 0
        self.cols = 0
        self.x_inout = False
        self.decided = False


# ---- resolution (once per mint and per set_params)


def member_devices_class(index: Int) -> Bool:
    """Whether schema estimator `index` has the drivers' `devices`: a param of that name that is an int list packing
    nothing (module note WHICH `devices`). A scan of the class's params; once per resolution."""
    if index < 0:
        return False
    try:
        ref e = schema_estimator_ref(index)[]
        for j in range(len(e.params)):  # small-loop(the class's params, once per resolution)
            if e.params[j].name == MEMBER_DEVICES_KEY:
                return e.params[j].reads == SCHEMA_INT_LIST and e.params[j].pack == SCHEMA_PACK_NONE
    except:
        pass  # an index outside the table: no devices
    return False


def _given_words(keys: List[String], values: List[SchemaValue]) -> List[Float64]:
    """The `devices` value among `keys` / `values` as float64 words (its exact int64 words when the value carries them);
    empty when not given or given None."""
    for k in range(min(len(keys), len(values))):  # small-loop(the named values, once per resolution)
        if keys[k] != MEMBER_DEVICES_KEY:
            continue
        ref v = values[k]
        if v.kind == SCHEMA_VALUE_NONE:
            return List[Float64]()
        var words = List[Float64](capacity=max(len(v.numbers), len(v.exact)))
        if len(v.exact) > 0:
            for i in range(len(v.exact)):  # small-loop(the device indices: a few)
                words.append(Float64(v.exact[i]))
        else:
            for i in range(len(v.numbers)):  # small-loop(the device indices: a few)
                words.append(v.numbers[i])
        return words^
    return List[Float64]()


def _same(a: List[Float64], b: List[Float64]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(the device indices: a few)
        if a[i] != b[i]:
            return False
    return True


def _listed(words: List[Float64]) -> String:
    var text = String("[")
    for i in range(len(words)):  # small-loop(the device indices: a few)
        if i > 0:
            text += ", "
        text += String(Int(words[i]))
    return text + "]"


def _own_split_only(name: String) -> Bool:
    """The classes whose multi-device work is a split of their OWN fit or transform that no bound plan reaches (module
    note NESTED ESTIMATORS): their `devices` cannot be honoured inside a meta-estimator.
    Lane w540-p4 (audit and fix): the forests (their fit is a split of whole tree-ID ranges into copies and their
    predict a copy whose groves pool spans the devices: parallel/parallel_devices_shard.mojo `devices_fit_forest`,
    parallel/parallel_devices_kept.mojo `devices_forest_predict`), GaussianProcessClassifier (its fit a split of class
    ranges into copies) and IVFIndex (its search the index's parts prepared on the devices) read no bound plan either:
    inside a meta-estimator they ran on one device while the caller named several (the w520-d2 list named only the
    scalers and RBFSampler).
    Audit w540-p4a: KernelDensity too (its score_samples over devices is row blocks of its own, and its kernels read no
    plan: kde/, neighbors/neighbors_kde_run.mojo); the three k-NN estimators are NOT here, because inside a
    meta-estimator their kneighbors / predict read the bound plan themselves (neighbors/estimator.mojo
    `neighbors_device_plan`, `parallel_knn_rows`), so their devices are honoured there."""
    return (name == "StandardScaler" or name == "MinMaxScaler" or name == "RBFSampler"
            or name == "RandomForestClassifier" or name == "RandomForestRegressor"
            or name == "ExtraTreesClassifier" or name == "ExtraTreesRegressor"
            or name == "GaussianProcessClassifier" or name == "IVFIndex" or name == "KernelDensity")


def _take(mut found: List[Float64], mut found_name: String, var words: List[Float64], name: String,
          holder: String) raises:
    """One nested estimator's device list joined to those found so far: the first kept, another equal one accepted, a
    different one refused in words naming both (two plans cannot be bound to one thread)."""
    if len(words) == 0:
        return
    if len(found) == 0:
        found = words^
        found_name = name.copy()
        return
    if not _same(found, words):
        raise Error("ValueError: " + holder + ": its nested " + found_name + " names devices=" + _listed(found)
            + " and its nested " + name + " names devices=" + _listed(words) + "; one fit runs with one device "
            + "list: give every nested estimator the same devices, or devices=None")


def _nested_handles(values: List[SchemaValue], mut found: List[Float64], mut found_name: String,
                    holder: String) raises:
    """The device lists of the LIVE states that `values` name (an ESTIMATOR or ESTIMATOR_LIST value: a nested
    meta-estimator's own nested estimators, deeper), from their records (already resolved at their mint). A handle no
    longer live is skipped: its named values were kept in the holder's record and read by `member_devices_resolve`."""
    for k in range(len(values)):  # small-loop(the named values, once per resolution)
        if values[k].kind != SCHEMA_VALUE_ESTIMATOR and values[k].kind != SCHEMA_VALUE_ESTIMATOR_LIST:
            continue
        for h in range(len(values[k].handles)):  # small-loop(one value's states: one, or a few)
            var handle = Int(values[k].handles[h])
            if handle <= 0:
                continue
            try:
                var inner = member_state_find(handle)
                if len(inner[].record.devices) == 0:
                    continue
                if not inner[].record.devices_nested and _own_split_only(inner[].record.name):
                    raise Error("ValueError: " + holder + ": its nested " + inner[].record.name + "(devices="
                        + _listed(inner[].record.devices) + ") splits its own fit and transform over the devices, "
                        + "which it cannot do inside " + holder + "; fit it on its own with devices, or give it "
                        + "devices=None")
                _take(found, found_name, inner[].record.devices.copy(), inner[].record.name, holder)
            except error:
                if String(error).startswith("ValueError: " + holder):
                    raise error^
                # a handle that is not live (freed by its caller): its values were kept and read above


def member_devices_resolve(mut record: MemberSchemaRecord) raises:
    """The record's `devices` (module note RESOLVED ONCE): its own `devices` when its class has the drivers' one and it
    was given; else, for a state that fits nested estimators, theirs (`devices_nested`); else empty. On the CPU library
    always empty. Refused in words: nested device lists that differ, a nested split-only class with devices, and a
    state's own devices that differ from its nested estimators'. Once per mint and per set_params."""
    record.devices = List[Float64]()
    record.devices_nested = False
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return
    if not record.named():
        return
    var own = List[Float64]()
    if member_devices_class(record.index):
        own = _given_words(record.keys, record.values)
    if len(record.nested_index) == 0:
        if not _one_device(own, record.name):  # (one device: the ordinary path, `_one_device`)
            record.devices = own^
        return
    var found = List[Float64]()
    var found_name = String("")
    for u in range(len(record.nested_index)):  # small-loop(the nested estimators, once per resolution)
        var index = record.nested_index[u]
        if index < 0 or u >= len(record.nested_keys) or u >= len(record.nested_values):
            continue
        var name = String("")
        try:
            name = schema_estimator_ref(index)[].name.copy()
        except:
            continue
        if member_devices_class(index):
            var words = _given_words(record.nested_keys[u], record.nested_values[u])
            if len(words) > 0 and _own_split_only(name):
                raise Error("ValueError: " + record.name + ": its nested " + name + "(devices=" + _listed(words)
                    + ") splits its own fit and transform over the devices, which it cannot do inside "
                    + record.name + "; fit it on its own with devices, or give it devices=None")
            _take(found, found_name, words^, name, record.name)
        _nested_handles(record.nested_values[u], found, found_name, record.name)
    if len(own) > 0:
        if len(found) > 0 and not _same(own, found):
            raise Error("ValueError: " + record.name + "(devices=" + _listed(own) + "): its nested " + found_name
                + " names devices=" + _listed(found) + "; give both the same devices, or one of them None")
        if not _one_device(own, record.name):
            record.devices = own^
        return
    if len(found) > 0 and not _one_device(found, record.name):
        record.devices = found^
        record.devices_nested = True


def _one_device(words: List[Float64], holder: String) raises -> Bool:
    """ONE DEVICE (lane w520-d2a): a list of one device is not a placement over devices: the record keeps no `devices`,
    so every fit and call of the state takes the ORDINARY path, the same instructions as devices=None (no drivers'
    entry, no plan bound), and its answer is the devices=None answer by construction. That device is the library's
    own, 0; another single device is refused in words rather than ignored (the ordinary path runs on device 0).
    True for a list of one device; False for several (or none)."""
    if len(words) != 1:
        return False
    if words[0] != 0.0:
        raise Error("ValueError: " + holder + ": devices=" + _listed(words) + " names one device other than 0; one "
            + "device runs the ordinary fit on device 0: pass devices=None (or [0]), or list several devices to "
            + "spread the work over them")
    return True


# ---- the entry


def member_devices_entry() raises -> EntryRef:
    """The drivers' entry, as the C front published it (module note THE ENTRY). Once per call with devices."""
    return EntryRef(member_late_entry(MEMBER_DEVICES_LATE_KEY, String("multi-device drivers (devices=)")), 0)


def member_devices_invoke(request: Int, form: Int) raises:
    """Call the drivers' entry with the request at address `request` in `form` (MEMBER_DEVICES_FIT /
    MEMBER_DEVICES_CALL). A refusal of the drivers raises in their words. Once per call; no heap (the descriptor's two
    words live on this frame)."""
    var entry = member_devices_entry()
    var address = request
    var which = form
    _ = entry_ref_call(entry, 0, Int(MutPointer(to=address)), MEMBER_DEVICES_ADDRESSES, Int(MutPointer(to=which)),
                       MEMBER_DEVICES_INTS, 0, 0)
    _ = address  # read through its address by the entry (AGENTS.md part 6)
    _ = which


def member_devices_fit(entry: MemberStatePtr, mut call: MemberCall, operation: Int, rows: Int, cols: Int,
                       keys: List[String], values: List[SchemaValue]) raises:
    """A fit or partial step of the state at `entry` whose `devices` were resolved (core/member_state_ops.mojo
    `member_state_fit`): the prepared `call` and the keywords handed to the drivers' entry, which fits the state in
    place. Once per fit with devices."""
    var request = MemberDevicesRequest(Int(entry), operation, Int(MutPointer(to=call)), Int(UnsafePointer(to=keys)),
                                       Int(UnsafePointer(to=values)))
    request.rows = rows
    request.cols = cols
    member_devices_invoke(Int(MutPointer(to=request)), MEMBER_DEVICES_FIT)
    _ = request.state  # read through its address by the entry (AGENTS.md part 6)
    _ = len(keys)  # read through their addresses by the entry
    _ = len(values)


def member_devices_fit_result(entry: MemberStatePtr, mut call: MemberCall, query: Int, sparse: Bool,
                              keys: List[String], values: List[SchemaValue], kept: Int) raises -> Bool:
    """A fit whose output is a RESULT, of a state whose `devices` were resolved (core/member_state_ops.mojo
    `member_state_fit_result`): the drivers' entry runs it, its fields appended to the list at `kept`; answers the
    column-vector y notice as the one-device form does. Once per such fit with devices."""
    var request = MemberDevicesRequest(Int(entry), MEMBER_OP_FIT, Int(MutPointer(to=call)),
                                       Int(UnsafePointer(to=keys)), Int(UnsafePointer(to=values)))
    request.query = query
    request.sparse = sparse
    request.kept = kept
    member_devices_invoke(Int(MutPointer(to=request)), MEMBER_DEVICES_FIT_RESULT)
    _ = len(keys)  # read through their addresses by the entry
    _ = len(values)
    return request.noticed


def member_devices_call(entry: MemberStatePtr, operation: Int, mut call: MemberCall, keys: List[String],
                        values: List[SchemaValue], second: MemberMatrix, kept: Int, x_inout: Bool,
                        decided: Bool) raises:
    """A method of the state at `entry` whose `devices` were resolved (the C front's dst form, and
    core/member_host_door.mojo `member_host_call_result`'s sized call): the drivers' entry runs it into the call's
    outputs. Once per call with devices."""
    var request = MemberDevicesRequest(Int(entry), operation, Int(MutPointer(to=call)), Int(UnsafePointer(to=keys)),
                                       Int(UnsafePointer(to=values)))
    request.second = second
    request.kept = kept
    request.x_inout = x_inout
    request.decided = decided
    member_devices_invoke(Int(MutPointer(to=request)), MEMBER_DEVICES_CALL)
    _ = request.state  # read through its address by the entry (AGENTS.md part 6)
    _ = len(keys)
    _ = len(values)
