# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MULTI-GPU EVIDENCE OF COMPOSED MODELS (lane mgpu-evidence, 2026-12-08; Andrew: "for the multi gpu verifier for
composed models i only want it to be a test that we run and store evidence. it should be in core. and it should not
be exposed publicly"). An internal evidence test, in the form of the custom-models evidence: NOT a public function (no
schema row, no manifest row, no adapter, no docs page); the C library exports one symbol for it,
`mojolearn_verify_multi_gpu` (capi/mojolearn_core_capi.mojo, beside the core verify's own symbols), which only the
release check tests/native/release_multi_gpu.mojo calls (2026-12-15; it replaced tools/ops/multi_gpu_evidence.py): a
Mojo check of the release tier, run on whatever machine the release already runs its checks on (one GPU: its device
counts above one say NOT ASSERTED, which the release accepts; lane w507, 2026-12-19). The same program also starts THE
CROSS-VENDOR FORM (section of that name below), once, on request, never at a release. Not in `python -m mojolearn
verify`.

ONE MECHANISM: every case is a LANE OF THE CORE VERIFY (core/schema/verify_lanes.json, generated into
core/verify_table.mojo; the lanes the old `verify-distributed-program` / `verify-partitioned-program` commands ran,
and the driver's own lanes: Sequential.fit(devices=, logical_shards=, checkpoint_every=), batch norm's per-device
state, the custom-models test's composed models, the optimizer's step_all_reduce), built by `verify_lane` and run by
the core verify's own `_lane_digest`. This file adds no second runner: it only rewrites a lane's `devices` values
before the run (THE DEVICE REWRITE), inserts a Coordinator join into a lane (THE JOINED FORM), and records.

THE PARTS (`parts`, a bit mask; the tool runs each part as its own process, module PARALLEL PLAN):
  1 DEVICES. (a) For every lane of the profiles "distributed." and "partitioned." (and the family lanes of
    DistributedProgram / PartitionedProgram), every device count N = max_devices .. 1 (bounded by the lane's
    logical_shards: THE DEVICE-COUNT RULE, autograd/model.mojo: 1 <= D <= L), the lane's `devices` values rewritten to
    [0 .. N-1]: every N must give the digest of N = 1 (the CPU library: max_devices 1, devices=(0,)). (c) A lane that
    restores a checkpoint (a `load_distributed` / `load_partitioned` call) also runs saved on N and restored on 1, and
    saved on 1 and restored on N (N = the largest count): the restored run must give its same_as lane's digest (the
    uninterrupted fit: parameters, optimizer state and data position). A lane with a same_as partner must give the
    partner's digest at every N; a lane with a recorded reference must give it at N = 1. THE DRIVER LANES
    (2026-12-16): the lanes "distributed.driver_*" of core/schema/verify_lanes.json call the cooperative multi-GPU
    functions (parallel_classical / parallel_ensemble: the row, tree, leaf, block and resample splits of
    svm/multi_gpu.mojo, gemm/gram_multi_gpu.mojo, x_decomp/tsqr_multi_gpu.mojo, cholesky/multi_gpu.mojo,
    mixture/multi_gpu.mojo, resample/multi_gpu.mojo, gbdt/methods/pointwise_multi_gpu.mojo and the others) on
    fixtures sized from each dispatcher's split, so this part holds every operation-level driver to one device too;
    they replace the eleven standalone two-device programs training/checks/*_parallel_check.mojo (deleted 2026-11-21
    by 405df25d67) and their gate tools/two_device_checks.sh. THE SPREAD RULE (`_spread_refusal`): a count above one
    whose variant bound a device plan must have reached two or more ranks, else the case is REFUSED (equal digests of
    work that stayed on one rank prove nothing); a lane that names no devices value is SKIPPED in words, never a MATCH.
  2 PROCESSES. (b) The DistributedProgram lanes `_JOINED_LANE` and `_JOINED_TWO_OUTPUT_LANE` (a two-output program,
    loss="output": genfix6, lane driver-gaps W-DG7), each trained by P workers joined to one Coordinator on
    127.0.0.1 (each worker the lane's own calls with a `join` before its fit and a `leave` after it, owning a
    contiguous block of the logical shards): every worker's state() must be the one-process lane's. Its only form is
    THE OS-PROCESS FORM (mgpu-procs, 2026-12-08; section of that name; `multi_gpu_evidence_role`): the Coordinator and
    every worker a separate OS process started by the caller (one GPU per worker when the host has P GPUs, else
    sharing GPU 0), the one-process run and the verdict in a last "compare" process, on every column. The Coordinator's
    shards and rounds are read from the lane (audit-driver, 2026-12-08). `multi_gpu_evidence` refuses this bit: the
    loopback form (every worker a host task of one process) was deleted (audit w425a, 2026-12-16; the tombstone above
    the OS-process section says why it could never run).
  4 OPTIMIZER. (d) The optimizer lanes `_OPTIMIZER_LANES`: step_all_reduce on device-resident parameters
    (params_to_device) must give the host-parameter step's digest. The optimizer's device count is its plan's
    (MOJOLEARN_OPTIMIZER_DEVICE_COUNT, read once a process): the tool runs this part once per device count and the
    record's compare joins the counts. The resident lane is gpu_only: on the CPU column the case is SKIPPED in words.
  8 PROFILES. (e) DistributedProgram and PartitionedProgram as their existing lanes check them: the profile bodies of
    the old commands (core/verify_profiles.mojo `verify_program_profile`), their reports written beside the record.
(f), each fault of the dist lanes' sabotage patches caught, is the existing native-faults runner's
(tools/ops/native_fault_runner.py --rows dist_: a rebuild per patch), run by that runner, not by the release check.

THE RECORD: one JSON document written to `out_path` (format MGPU_FORMAT): the install block (version, mode, vendor,
column, schema hash), max_devices (the compare's: processes), the parts run, one case per lane and part with its digest per device
count (or per worker), its verdict (MATCH, DIFFER, REFUSED, SKIPPED with the reason) and the words of any refusal, and
the document's status (PASS when no case is DIFFER or REFUSED).

PARALLEL PLAN: serial inside a part, by the core verify's own rule: a lane that makes or calls other states (every
lane here: captured programs, Sequential's layer calls, the optimizer's calls) runs on the calling thread
(core/core_verify.mojo `_parallel_outcome`), and each device-count variant uses every device it names (the GPUs are
the unit, not the cores). The parts are independent units: the tool runs them side by side as processes on the CPU
column, and a part that uses every GPU alone. The joined part (the OS-process form) is P + 1 concurrent OS processes,
one per worker GPU (each role serial inside, by the rule above), then one compare process: it needs every GPU of the
host and runs alone.

CARE: an evidence tool, once per run; nothing here is on a product path. A one-device fit pays nothing for it (no
product file reads anything of this file)."""
# sub-lane split-verify: the front's lane index and its `verify_lane` (built by the table that holds the lane), and the
# lane run's pieces this evidence test drives in-process (core/verify_run.mojo, moved there unchanged from
# core/core_verify.mojo). A split build runs this module in the evidence unit (core/seam_verify_evidence.mojo).
from core.core_verify import verify_lane_find, verify_lane_names, verify_lane
from core.verify_run import (
    _lane_digest, _made, _run_method, _free_handle, _free_held, _is_gpu_only_here,
)
from core.verify_types import VerifyLane, VerifyCall, VerifyArray
from core.verify_profiles import (
    profile_lanes, verify_program_profile, _install, _doc_text, _write_text, _read_text, _text_list,
)
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NUMBERS,
)
# THE SPREAD WITNESS (part 1): the plans bound and the ranks that received work during one variant
from core.device_plan import device_plan_log_take, device_plan_ranks_take
from core.native_json_value import (
    JsonDoc, json_add_object, json_add_array, json_add_string, json_add_int, json_add_bool, json_put, json_push,
    json_parse, json_member, json_string, json_number_int, json_count, json_item,
)

comptime MGPU_FORMAT = "mojolearn-multi-gpu-composed-evidence/1"
comptime MGPU_PART_DEVICES = 1
comptime MGPU_PART_PROCESSES = 2
comptime MGPU_PART_OPTIMIZER = 4
comptime MGPU_PART_PROFILES = 8
comptime MGPU_PARTS_ALL = 15
#: the largest device count and worker count a run may ask (a sanity bound on the caller's words)
comptime MGPU_MAX_DEVICES = 64
comptime MGPU_MAX_PROCESSES = 8
comptime _WORDS = "mojolearn multi-GPU evidence: "

#: THE JOINED FORM's lane: core/schema/verify_lanes.json "distributed.uninterrupted_replay". Its Coordinator's logical
#: shards and round count are READ FROM THE LANE (`_joined_words`: logical_shards; epochs x minibatches of its fit),
#: audit-driver 2026-12-08 (they were two constants, 4 and 15, kept in step with the lane by hand).
comptime _JOINED_LANE = "distributed.uninterrupted_replay"
#: genfix6 (lane driver-gaps W-DG7): the two-output program (loss sum, valid count; loss="output") joined the same way
#: (CROSS_PROTOCOL_V2, autograd/distributed_join.mojo THE WHOLE-GROUP FOLD); its shards and rounds are read from its
#: own lane too.
comptime _JOINED_TWO_OUTPUT_LANE = "distributed.session_two_output"
#: the join's connect / accept / round timeout in seconds when the mode names none (`timeout=`: THE CROSS-VENDOR FORM
#: gives its two machines longer, since they start at different moments)
comptime _JOINED_TIMEOUT = 120.0
comptime _JOINED_MAX_TIMEOUT = 86400
#: the Coordinator's listening host and the workers' address when the mode names none (`host=`, `address=`): one host
comptime _JOINED_HOST = "127.0.0.1"

#: THE OPTIMIZER LANES (core/schema/verify_lanes.json): the device-resident step and the host step it must equal.
comptime _OPTIMIZER_RESIDENT = "distributed.optimizer_resident"
comptime _OPTIMIZER_HOST = "distributed.optimizer_host"


# ---------------------------------------------------------------- THE DEVICE REWRITE


def _device_value(first: Int, count: Int) -> SchemaValue:
    """The NUMBERS value [first, first + 1, .., first + count - 1] (a `devices` list, as the generated table states
    [0]; mgpu-procs: `first` > 0 places an OS-process worker on its own GPU)."""
    var ids = List[Float64](capacity=count)
    for d in range(count):  # small-loop(the device ids: a few)
        ids.append(Float64(first + d))
    return SchemaValue(ids^)


def _set_devices(keys: List[String], mut values: List[SchemaValue], first: Int, count: Int) -> Int:
    """Every value named "devices" among `keys` / `values` set to [first .. first + count - 1]; the number set. A value
    given as INTEGERS (the function lanes' `"kind": "integers"`: exact int64 words beside the float views) stays
    INTEGERS, so the reader that wants exact words still gets them."""
    var n = 0
    for k in range(min(len(keys), len(values))):  # small-loop(one call's values: a handful)
        if keys[k] == "devices":
            var integral = len(values[k].exact) > 0
            var v = _device_value(first, count)
            if integral:
                var words = List[Int64](capacity=count)
                for d in range(count):  # small-loop(the device ids: a few)
                    words.append(Int64(first + d))
                v.exact = words^
            values[k] = v^
            n += 1
    return n


def _restores(method: String) -> Bool:
    return method == "load_distributed" or method == "load_partitioned"


def _with_devices(mut lane: VerifyLane, before: Int, after: Int, first: Int) -> Int:
    """THE DEVICE REWRITE: the lane's `devices` values (construction, makes, fit keywords, calls) set to
    [first .. first + before - 1], and from its first restoring call (load_distributed / load_partitioned) on to
    [first .. first + after - 1]. The number of values set (0: the lane names no devices). `first` is 0 except for an
    OS-process worker placed on GPU `first` (mgpu-procs)."""
    # the keys are copied first: one borrow of the lane's names and one mutable borrow of its values never overlap
    var n = _set_devices(lane.keys.copy(), lane.values, first, before)
    n += _set_devices(lane.fit_keys.copy(), lane.fit_values, first, before)
    for m in range(len(lane.makes)):  # small-loop(the lane's makes: a few)
        n += _set_devices(lane.makes[m].keys.copy(), lane.makes[m].values, first, before)
    var count = before
    for c in range(len(lane.calls)):  # small-loop(the lane's calls: a dozen)
        if _restores(lane.calls[c].method):
            count = after
        n += _set_devices(lane.calls[c].keys.copy(), lane.calls[c].values, first, count)
    return n


def _restoring(lane: VerifyLane) -> Bool:
    for c in range(len(lane.calls)):  # small-loop(the lane's calls)
        if _restores(lane.calls[c].method):
            return True
    return False


def _int_named(keys: List[String], values: List[SchemaValue], name: String) -> Int:
    for k in range(min(len(keys), len(values))):  # small-loop(one call's values)
        if keys[k] == name and values[k].kind == SCHEMA_VALUE_INT:
            return Int(values[k].integer)
    return 0


def _logical_bound(lane: VerifyLane) -> Int:
    """The lane's logical_shards (the device-count rule's bound: 1 <= D <= L), or (audit-driver) a partitioned
    program's stages (autograd/partition_runtime.mojo: physical devices <= logical stages; a device count past them
    was REFUSED by the product's own rule, never a finding); 0 when it names neither."""
    var bound = _int_named(lane.fit_keys, lane.fit_values, String("logical_shards"))
    for c in range(len(lane.calls)):  # small-loop(the lane's calls)
        var l = _int_named(lane.calls[c].keys, lane.calls[c].values, String("logical_shards"))
        if l > 0:
            bound = l
        var st = _int_named(lane.calls[c].keys, lane.calls[c].values, String("stages"))
        if st > 0 and (bound <= 0 or st < bound):
            bound = st
    return bound


def _joined_words(lane: VerifyLane) raises -> Tuple[Int, Int]:
    """audit-driver (2026-12-08): THE JOINED FORM's Coordinator words, read from the lane: (its logical shards, its
    rounds = epochs x minibatches of its first fit on a program state, a minibatch min(rows, batch_size) rows).
    Refused in words when the fit names no epochs, batch_size, rows or logical shards."""
    for c in range(len(lane.calls)):  # small-loop(the lane's calls)
        if lane.calls[c].method == "fit" and lane.calls[c].on_call >= 0:
            var epochs = _int_named(lane.calls[c].keys, lane.calls[c].values, String("epochs"))
            var batch = _int_named(lane.calls[c].keys, lane.calls[c].values, String("batch_size"))
            var rows = 0
            for a in range(len(lane.calls[c].arrays)):  # small-loop(the fit's arrays: inputs and targets)
                if lane.calls[c].arrays[a].key == "arrays" and len(lane.calls[c].arrays[a].shape) > 0:
                    rows = Int(lane.calls[c].arrays[a].shape[0])
            var shards = _logical_bound(lane)
            if epochs < 1 or batch < 1 or rows < 1 or shards < 1:
                raise Error("RuntimeError: " + _WORDS + lane.name + ": its fit names no epochs, batch_size, rows "
                            + "or logical_shards, the joined form's Coordinator words")
            var bs = min(rows, batch)
            return (shards, epochs * ((rows + bs - 1) // bs))
    raise Error("RuntimeError: " + _WORDS + lane.name + " has no fit on a program state to join")


struct _Run(Copyable, Movable):
    """One variant's answer: its digest ("" none) and the words of its refusal ("" none); THE SPREAD WITNESS: `plans`
    the device plans bound during it, `wide` those of two or more devices, `ranks` the distinct ranks whose device an
    owner loop opened (core/device_plan.mojo `used`; -1: not read)."""
    var digest: String
    var error: String
    var plans: Int
    var wide: Int
    var ranks: Int
    #: the distinct physical devices the ONE-DEVICE plans named (lane w507): a driver whose device units each bind
    #: their own one-device plan (parallel/parallel_drive.mojo `par_unit_enter`: fit_forest's tree ranges) spreads its
    #: work by those plans, not by one wide plan
    var unit_devices: Int

    def __init__(out self, var digest: String, var error: String):
        self.digest = digest^
        self.error = error^
        self.plans = 0
        self.wide = 0
        self.ranks = -1
        self.unit_devices = 0


def _variant(which: Int, before: Int, after: Int) -> _Run:
    """Lane `which` built afresh, its devices rewritten (before / after), run by the core verify's `_lane_digest`
    (never tampered), with THE SPREAD WITNESS read around it: the plan log and the rank record are cleared before the
    run and read after it (the parts run their lanes one at a time on the calling thread: module PARALLEL PLAN)."""
    try:
        var lane = verify_lane(which)
        _ = _with_devices(lane, before, after, 0)
        _ = device_plan_log_take()
        _ = device_plan_ranks_take()
        var run = _Run(_lane_digest(lane, False, 0), String(""))
        var logged = device_plan_log_take()
        run.plans = len(logged)
        var seen = List[Int]()
        for p in range(len(logged)):  # small-loop(the plans one variant bound: a few)
            if len(logged[p]) > 1:
                run.wide += 1
            elif len(logged[p]) == 1:
                var known = False
                for s in range(len(seen)):  # small-loop(the distinct devices seen: a few)
                    if seen[s] == logged[p][0]:
                        known = True
                if not known:
                    seen.append(logged[p][0])
        run.unit_devices = len(seen)
        run.ranks = device_plan_ranks_take()
        return run^
    except error:
        return _Run(String(""), String(error))


def _spread_refusal(run: _Run, n: Int) -> String:
    """THE SPREAD RULE (2026-12-16; the rule of the deleted one-card gate, tools/logical_shard_identity.py SPREAD): equal
    digests at N devices prove nothing when the work stayed on one rank (a fixture under the dispatcher's split, or an
    entry that routes a small input to its one-device path). A variant at N > 1 that bound a device plan must have
    bound one of two or more devices and given work to two or more ranks; the words of the refusal, else "". A lane
    that binds no plan (the composed models open DeviceContext(device_id=rank) without one) has no witness here: its
    proof is the digest of each count.
    THE UNIT PLANS (lane w507): a driver whose device units each bind a ONE-device plan of their own (fit_forest: one
    unit a device, `par_unit_enter`, and a unit with no tree range binds none) spread its work when those plans name
    two or more distinct physical devices; only when they all name one device did the rewrite not reach it. A wide plan
    keeps its rule: two or more of its ranks received work."""
    if n < 2 or run.error.byte_length() > 0 or run.plans == 0:
        return String("")
    if run.unit_devices >= 2:
        return String("")
    if run.wide == 0:
        return (String("devices=") + String(n) + ": every device plan it bound (" + String(run.plans)
                + ") held one device, and all of them the same one: the device rewrite did not reach the dispatcher")
    if run.ranks < 2:
        return (String("devices=") + String(n) + ": the work reached " + String(run.ranks) + " rank(s) of " + String(n)
                + ": the fixture is under the dispatcher's split, so equal digests would prove nothing")
    return String("")


# ---------------------------------------------------------------- the record


def _run_node(mut doc: JsonDoc, label: String, count: Int, run: _Run) -> Int:
    var node = json_add_object(doc)
    json_put(doc, node, label, json_add_int(doc, count))
    json_put(doc, node, String("digest"), json_add_string(doc, run.digest))
    if run.ranks >= 0:
        # THE SPREAD WITNESS of the variant (`_variant`)
        json_put(doc, node, String("plans"), json_add_int(doc, run.plans))
        json_put(doc, node, String("wide_plans"), json_add_int(doc, run.wide))
        json_put(doc, node, String("ranks"), json_add_int(doc, run.ranks))
        json_put(doc, node, String("unit_devices"), json_add_int(doc, run.unit_devices))
    if run.error.byte_length() > 0:
        json_put(doc, node, String("error"), json_add_string(doc, run.error))
    return node


def _case(mut doc: JsonDoc, part: String, lane: String, verdict: String, why: String) -> Int:
    var node = json_add_object(doc)
    json_put(doc, node, String("part"), json_add_string(doc, part))
    json_put(doc, node, String("case"), json_add_string(doc, lane))
    json_put(doc, node, String("verdict"), json_add_string(doc, verdict))
    if why.byte_length() > 0:
        json_put(doc, node, String("why"), json_add_string(doc, why))
    return node


def _failing(verdict: String) -> Bool:
    return verdict == "DIFFER" or verdict == "REFUSED"


# ---------------------------------------------------------------- part 1: DEVICES (a), (c)


def _devices_part(mut doc: JsonDoc, cases: Int, max_devices: Int) raises -> Bool:
    """Part 1 (module note); True when no case failed."""
    var family_d: List[String] = [String("DistributedProgram")]
    var family_p: List[String] = [String("PartitionedProgram")]
    var lanes = profile_lanes(String("distributed."), family_d)
    var more = profile_lanes(String("partitioned."), family_p)
    for i in range(len(more)):  # small-loop(the partitioned lanes)
        lanes.append(more[i])
    if len(lanes) == 0:
        # an empty part tests nothing: never a PASS (2026-12-16, the empty-list rule of the deleted two-device gate)
        json_push(doc, cases, _case(doc, String("devices"), String("(none)"), String("REFUSED"),
                                    String("this library's verify table holds no lane of the distributed or "
                                           + "partitioned profile")))
        return False
    var names = verify_lane_names()
    # each lane's digest at N = 1, for the same_as comparisons after every lane ran
    var single = List[String](length=len(lanes), fill=String(""))
    var sames = List[String](length=len(lanes), fill=String(""))
    var nodes = List[Int](length=len(lanes), fill=-1)
    var verdicts = List[String](length=len(lanes), fill=String(""))
    var ok = True
    for i in range(len(lanes)):  # driver-loop: over the evidence lanes (serial: module PARALLEL PLAN)
        var k = lanes[i]
        var name = names[k].copy()
        var probe = verify_lane(k)
        sames[i] = probe.same_as.copy()
        if _is_gpu_only_here(probe):
            nodes[i] = _case(doc, String("devices"), name, String("SKIPPED"),
                             String("its kernels exist on a GPU column only"))
            verdicts[i] = String("SKIPPED")
            continue
        var named = verify_lane(k)
        if _with_devices(named, 1, 1, 0) == 0:
            # a lane that names no `devices` value: the rewrite changes nothing in it, so every count would give the
            # same digest and prove nothing (before 2026-12-16 such a lane was a MATCH here). Said, never counted.
            nodes[i] = _case(doc, String("devices"), name, String("SKIPPED"),
                             String("it names no devices value: the device count does not reach it here (the "
                                    + "optimizer lanes' count is part 4's)"))
            verdicts[i] = String("SKIPPED")
            continue
        var bound = _logical_bound(probe)
        var top = max_devices if bound <= 0 else min(max_devices, bound)
        var restoring = _restoring(probe)
        var expected = probe.expected.copy()
        var node = json_add_object(doc)
        json_put(doc, node, String("part"), json_add_string(doc, String("devices")))
        json_put(doc, node, String("case"), json_add_string(doc, name))
        json_put(doc, node, String("logical_shards"), json_add_int(doc, bound))
        var runs = json_add_array(doc)
        var verdict = String("MATCH")
        var why = String("")
        var first = String("")
        var n = top
        while n >= 1:  # driver-loop: over the device counts, the largest first
            var got = _variant(k, n, n)
            json_push(doc, runs, _run_node(doc, String("devices"), n, got))
            var spread = _spread_refusal(got, n)
            if got.error.byte_length() > 0:
                verdict = String("REFUSED")
                why = String("devices=") + String(n) + ": " + got.error
            elif spread.byte_length() > 0:
                verdict = String("REFUSED")
                why = spread^
            elif first.byte_length() == 0:
                first = got.digest.copy()
            elif got.digest != first and verdict == "MATCH":
                verdict = String("DIFFER")
                why = String("devices=") + String(n) + " gave " + got.digest + ", devices=" + String(top) + " gave " + first
            if n == 1:
                single[i] = got.digest.copy()
            n -= 1
        json_put(doc, node, String("runs"), runs)
        if restoring and top > 1:
            # (c): saved on one count, restored on another
            var across = json_add_array(doc)
            var down = _variant(k, top, 1)
            var up = _variant(k, 1, top)
            var a = _run_node(doc, String("saved_on"), top, down)
            json_put(doc, a, String("restored_on"), json_add_int(doc, 1))
            json_push(doc, across, a)
            var b = _run_node(doc, String("saved_on"), 1, up)
            json_put(doc, b, String("restored_on"), json_add_int(doc, top))
            json_push(doc, across, b)
            json_put(doc, node, String("across_counts"), across)
            if down.error.byte_length() > 0 or up.error.byte_length() > 0:
                verdict = String("REFUSED")
                why = String("across device counts: ") + (down.error if down.error.byte_length() > 0 else up.error)
            elif verdict == "MATCH" and (down.digest != single[i] or up.digest != single[i]):
                verdict = String("DIFFER")
                why = String("a checkpoint restored on another device count gave another digest")
        if expected.byte_length() > 0:
            json_put(doc, node, String("reference"), json_add_string(doc, expected))
            if verdict == "MATCH" and single[i].byte_length() > 0 and single[i] != expected:
                verdict = String("DIFFER")
                why = String("devices=1 gave ") + single[i] + ", the recorded reference is " + expected
        nodes[i] = node
        verdicts[i] = verdict.copy()
        json_put(doc, node, String("verdict"), json_add_string(doc, verdict))
        if why.byte_length() > 0:
            json_put(doc, node, String("why"), json_add_string(doc, why))
    # the same_as pairs at N = 1 (the uninterrupted fit; the other counts equal it by their own rows)
    for i in range(len(lanes)):  # small-loop(the evidence lanes)
        if sames[i].byte_length() == 0 or verdicts[i] != "MATCH":
            continue
        var theirs = String("")
        for j in range(len(lanes)):  # small-loop(the evidence lanes)
            if names[lanes[j]] == sames[i]:
                theirs = single[j].copy()
        if theirs.byte_length() > 0 and theirs != single[i]:
            verdicts[i] = String("DIFFER")
            json_put(doc, nodes[i], String("verdict"), json_add_string(doc, verdicts[i]))
            json_put(doc, nodes[i], String("why"), json_add_string(doc, String("its digest differs from lane '")
                                                                   + sames[i] + "''s (" + theirs + ")"))
    for i in range(len(lanes)):  # small-loop(the evidence lanes)
        if nodes[i] >= 0:
            json_push(doc, cases, nodes[i])
        if _failing(verdicts[i]):
            ok = False
    return ok


# ---------------------------------------------------------------- part 2: PROCESSES (b)


def _shift(index: Int, at: Int) -> Int:
    """An old call index after a call inserted at `at` and another after the old call `at` (the join before the fit, the
    leave after it)."""
    if index < 0 or index < at:
        return index
    if index == at:
        return at + 1
    return index + 2


def _joined(mut lane: VerifyLane, address: String, port: Int, shards: List[Int], worker: Int, timeout: Float64) raises:
    """THE JOINED FORM: a `join(address, shards, name=, connect_timeout=, timeout=)` call before the lane's first fit of a
    DistributedProgram (a fit on an earlier call's state) and a `leave()` after it, on the same state; every call index
    after them shifted. `address` is the Coordinator's host as this worker reaches it (127.0.0.1 on one machine; THE
    CROSS-VENDOR FORM: the address the worker's machine reaches the other machine's Coordinator at)."""
    var at = -1
    for c in range(len(lane.calls)):  # small-loop(the lane's calls)
        if lane.calls[c].method == "fit" and lane.calls[c].on_call >= 0:
            at = c
            break
    if at < 0:
        raise Error("RuntimeError: " + _WORDS + lane.name + " has no fit on a program state to join")
    var target = lane.calls[at].on_call
    var join = VerifyCall(String("join"))
    join.on_call = target
    join.keys.append(String("address"))
    join.values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, address + ":" + String(port)))
    var owned = List[Float64](capacity=len(shards))
    for s in range(len(shards)):  # small-loop(the worker's logical shards)
        owned.append(Float64(shards[s]))
    join.keys.append(String("shards"))
    join.values.append(SchemaValue(owned^))
    join.keys.append(String("name"))
    join.values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("mgpu-evidence-") + String(worker)))
    join.keys.append(String("connect_timeout"))
    join.values.append(SchemaValue(SCHEMA_VALUE_FLOAT, timeout, String("")))
    join.keys.append(String("timeout"))
    join.values.append(SchemaValue(SCHEMA_VALUE_FLOAT, timeout, String("")))
    var leave = VerifyCall(String("leave"))
    leave.on_call = target
    var calls = List[VerifyCall](capacity=len(lane.calls) + 2)
    for c in range(len(lane.calls)):  # small-loop(the lane's calls)
        if c == at:
            calls.append(join.copy())
        var call = lane.calls[c].copy()
        call.on_call = _shift(call.on_call, at)
        for r in range(len(call.ref_calls)):  # small-loop(the call's references to products)
            call.ref_calls[r] = _shift(call.ref_calls[r], at)
        calls.append(call^)
        if c == at:
            calls.append(leave.copy())
    lane.calls = calls^
    if lane.digest_call >= 0:
        lane.digest_call = _shift(lane.digest_call, at)
    for r in range(len(lane.ref_calls)):  # small-loop(the lane's references to products)
        lane.ref_calls[r] = _shift(lane.ref_calls[r], at)


def _owned_shards(worker: Int, workers: Int, logical: Int) -> List[Int]:
    """Worker `worker`'s contiguous block of the logical shards (shard s belongs to s * workers // logical), ascending."""
    var out = List[Int]()
    for s in range(logical):  # small-loop(the logical shards)
        if s * workers // logical == worker:
            out.append(s)
    return out^


def _joined_lanes() -> List[String]:
    """The joined lanes, in the order of the OS-process form's `case=` index (mgpu-procs)."""
    var names: List[String] = [String(_JOINED_LANE), String(_JOINED_TWO_OUTPUT_LANE)]
    return names^


def _joined_coordinator(host: String, port: Int, workers: Int, shards: Int, rounds: Int, timeout: Float64) raises -> Int:
    """A Coordinator for `workers` joined workers listening on `host`:`port` (0: any free port; host 127.0.0.1 on one
    machine, THE CROSS-VENDOR FORM's `host=` otherwise), made by the core verify's own construction path; its handle
    (the OS-process form's coordinator role)."""
    var keys: List[String] = [String("port"), String("workers"), String("logical_shards"), String("steps"),
                              String("host"), String("timeout"), String("accept_timeout")]
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(port), Int64(port), String("")))
    values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(workers), Int64(workers), String("")))
    values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(shards), Int64(shards), String("")))
    values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(rounds), Int64(rounds), String("")))
    values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, host))
    values.append(SchemaValue(SCHEMA_VALUE_FLOAT, timeout, String("")))
    values.append(SchemaValue(SCHEMA_VALUE_FLOAT, timeout, String("")))
    return _made(String("Coordinator"), keys, values)


def _coordinator_run(coordinator: Int) raises:
    """The Coordinator's `run` (it listens, admits the group, folds every round), never tampered."""
    var none = True
    var done = _run_method(coordinator, String("run"), List[String](), List[SchemaValue](), List[VerifyArray](), none)
    _free_held(done.made)


def _worker_digest(k: Int, address: String, port: Int, worker: Int, workers: Int, shards: Int, device: Int,
                   timeout: Float64) raises -> String:
    """Worker `worker` of `workers`: lane `k` on device `device`, joined to the Coordinator at `address`:`port` owning
    its block of the `shards` logical shards; its state() digest (the OS-process form's worker role)."""
    var lane = verify_lane(k)
    _ = _with_devices(lane, 1, 1, device)
    _joined(lane, address, port, _owned_shards(worker, workers, shards), worker, timeout)
    return _lane_digest(lane, False, 0)


struct _RoleRead(Copyable, Movable):
    """One role document as the compare reads it: its digest, its refusal ("" none), its device (-1 none), and where it
    ran: the library's vendor and column (its install block) and the GPU model and driver words the caller probed
    ("" when not given)."""
    var digest: String
    var error: String
    var device: Int
    var vendor: String
    var column: String
    var gpu: String
    var driver: String

    def __init__(out self, var digest: String, var error: String, device: Int):
        self.digest = digest^
        self.error = error^
        self.device = device
        self.vendor = String("")
        self.column = String("")
        self.gpu = String("")
        self.driver = String("")


def _where_node(mut doc: JsonDoc, node: Int, got: _RoleRead):
    """The words of where a role ran, written on its node of the compare's record (THE CROSS-VENDOR FORM: the two GPU
    models and drivers are stated in the record)."""
    json_put(doc, node, String("device"), json_add_int(doc, got.device))
    json_put(doc, node, String("vendor"), json_add_string(doc, got.vendor))
    json_put(doc, node, String("column"), json_add_string(doc, got.column))
    json_put(doc, node, String("gpu"), json_add_string(doc, got.gpu))
    json_put(doc, node, String("driver"), json_add_string(doc, got.driver))


def _joined_close(mut doc: JsonDoc, cases: Int, node: Int, alone: _Run, setup_error: String,
                  workers_read: List[_RoleRead], references: List[_RoleRead], coordinator_error: String) -> Bool:
    """THE JOINED VERDICT (the compare role's): every worker's digest must be the one-process digest `alone`, and so must
    every REFERENCE (THE CROSS-VENDOR FORM: the one-process run of the same lane on another machine's GPU); MATCH, DIFFER
    or REFUSED (the one-process run, the setup, a worker, a reference or the Coordinator's run refused, in that order
    of report). Writes the node's workers, references, verdict and why, pushes it; True when the case did not fail."""
    var verdict = String("MATCH")
    var why = String("")
    if alone.error.byte_length() > 0:
        verdict = String("REFUSED")
        why = String("one process: ") + alone.error
    elif setup_error.byte_length() > 0:
        verdict = String("REFUSED")
        why = setup_error.copy()
    var workers = json_add_array(doc)
    for t in range(len(workers_read)):  # small-loop(the workers)
        var w = _run_node(doc, String("worker"), t, _Run(workers_read[t].digest.copy(), workers_read[t].error.copy()))
        _where_node(doc, w, workers_read[t])
        json_push(doc, workers, w)
        if verdict == "MATCH":
            if workers_read[t].error.byte_length() > 0:
                verdict = String("REFUSED")
                why = String("worker ") + String(t) + ": " + workers_read[t].error
            elif workers_read[t].digest != alone.digest:
                verdict = String("DIFFER")
                why = (String("worker ") + String(t) + " (" + workers_read[t].vendor + ") gave " + workers_read[t].digest
                       + ", one process gave " + alone.digest)
    var refs = json_add_array(doc)
    for r in range(len(references)):  # small-loop(the references: one per machine)
        var n = _run_node(doc, String("reference"), r, _Run(references[r].digest.copy(), references[r].error.copy()))
        _where_node(doc, n, references[r])
        json_push(doc, refs, n)
        if verdict == "MATCH":
            if references[r].error.byte_length() > 0:
                verdict = String("REFUSED")
                why = String("reference ") + String(r) + ": " + references[r].error
            elif references[r].digest != alone.digest:
                verdict = String("DIFFER")
                why = (String("reference ") + String(r) + " (one process on " + references[r].vendor + ") gave "
                       + references[r].digest + ", the compare's one process gave " + alone.digest)
    if len(references) > 0:
        json_put(doc, node, String("references"), refs)
    if coordinator_error.byte_length() > 0:
        json_put(doc, node, String("coordinator_error"), json_add_string(doc, coordinator_error))
        if verdict == "MATCH":
            verdict = String("REFUSED")
            why = String("Coordinator run: ") + coordinator_error
    json_put(doc, node, String("workers"), workers)
    json_put(doc, node, String("verdict"), json_add_string(doc, verdict))
    if why.byte_length() > 0:
        json_put(doc, node, String("why"), json_add_string(doc, why))
    json_push(doc, cases, node)
    return not _failing(verdict)


# TOMBSTONE (audit w425a, 2026-12-16): the loopback form of part 2 (`_processes_part` / `_processes_case`: the
# Coordinator and every worker as host tasks of one process) is deleted. It was SKIPPED on every column: a worker's
# calls go through the library's public functions, which hold the process lock for a neural session's call
# (core/process_lock.mojo), and on a GPU column the device-work lock (core/device_work_lock.mojo), while its joined fit
# waits on the Coordinator's round, which waits on the other workers, so two in-process workers could only wait on
# each other; no caller can run two joined workers in one process. Its body never ran. The claim is made by the
# OS-process form below, which the release check runs on every column (tests/native/release_multi_gpu.mojo
# processes_os). Code recoverable at 741b263aba (src/core/multi_gpu_evidence.mojo `_processes_case`).


# ---------------------------------------------------------------- part 2, THE OS-PROCESS FORM (mgpu-procs)
# The claim "P processes joined to a Coordinator give the bits of one process", shown with REAL processes: the caller
# (the release check tests/native/release_multi_gpu.mojo) starts one OS process in the role "coordinator" and P in
# the role "worker" per joined lane, each loading the library and calling the internal entry with a mode word; then
# one process in the role "compare", which runs the one-process lane and makes the verdict. Every role's document is written beside the
# record's unit document (`_role_path`), so the compare reads them by the same rule. Each worker is its own process,
# so its fit holds only its own process and device-work locks: the form runs on every column.
# The tool only starts the processes, passes the port and the device of each worker, and reaps them.
#
# MODE WORDS (space-separated `key=value`, the first word the role; the words in [ ] are optional):
#   coordinator case=C port=N workers=P [host=H] [timeout=S]
#   worker case=C port=N worker=I workers=P device=D [address=A] [timeout=S] [gpu=G] [driver=V]
#   reference case=C [index=R] [gpu=G] [driver=V]
#   compare workers=P placement=<word> [references=R] [cross=vendors] [commit=<sha>] [date=<word>]
# case: the index into `_joined_lanes()`. host (the Coordinator's listening address) and address (the Coordinator's
# host as a worker reaches it) are 127.0.0.1 when not given (every process on one host); host=any listens on every
# address. timeout: the join's connect, accept and round timeout in seconds (default 120). gpu, driver: the caller's
# probe of the worker's GPU model and driver, one word each (spaces as `_`), recorded. A role refused, or a worker /
# Coordinator whose run failed, writes its document with the words and then raises (the entry answers 1), so the tool
# stops and reaps every other process at once.
#
# THE CROSS-VENDOR FORM (lane w507, 2026-12-19; Andrew: "it is supposed to be 2 different vendors gpus at same time in
# parallel not 2 from same vendor ... a ONE TIME TEST NOT SOMETHING FOR EVERY RELEASE"): the same roles on two
# machines, one worker on an NVIDIA GPU and one on an AMD GPU, joined over the network to one Coordinator (the
# Coordinator and the workers already speak TCP: training/cross_vendor_socket_run.mojo; nothing of the transport is
# local-only, only the host words above were fixed to 127.0.0.1). Each machine also runs the role "reference": the
# same lane in one process on its own GPU, its document `reference-R`. The compare (on either machine, with every
# role's document copied beside its unit document) requires every worker AND every reference to equal its own
# one-process run, and with cross=vendors refuses unless the workers ran on GPU columns of pairwise different vendors.
# It records the commit and date words, the placement, and each worker's and reference's vendor, GPU and driver.
# Started once, on request, by tools/ops/cross_vendor_once.sh (docs/verification/CROSS_VENDOR_ONCE.md); never by a
# release step.

comptime _ROLE_COORDINATOR = "coordinator"
comptime _ROLE_WORKER = "worker"
comptime _ROLE_REFERENCE = "reference"
comptime _ROLE_COMPARE = "compare"
#: the most references a compare reads (one per machine of the cross-vendor form)
comptime _MAX_REFERENCES = 8


def _role_path(base: String, which: Int, role: String) -> String:
    """The document of one role of joined lane `which`, beside the unit document `base`."""
    return base + ".joined" + String(which) + "." + role + ".json"


def _mode_text(mode: String, key: String) -> String:
    """The value of the `key=value` word of `mode`; "" when absent."""
    var words = mode.split(" ")
    var prefix = key + "="
    for i in range(len(words)):  # small-loop(the mode's words: a few)
        var word = String(words[i])
        if word.startswith(prefix):
            return word.replace(prefix, "")
    return String("")


def _mode_int(mode: String, key: String, low: Int, high: Int) raises -> Int:
    """The integer `key=` of `mode`, refused in words when absent, not a number or outside low .. high."""
    var text = _mode_text(mode, key)
    var value = 0
    try:
        value = Int(atol(text))
    except:
        raise Error("ValueError: " + _WORDS + "the mode '" + mode + "' needs " + key + "=<integer>")
    if value < low or value > high:
        raise Error("ValueError: " + _WORDS + key + " is " + String(low) + " .. " + String(high) + ", got "
                    + String(value))
    return value


def _mode_int_or(mode: String, key: String, low: Int, high: Int, default: Int) raises -> Int:
    """The integer `key=` of `mode` (`_mode_int`), or `default` when the mode has no such word."""
    if _mode_text(mode, key).byte_length() == 0:
        return default
    return _mode_int(mode, key, low, high)


def _mode_host(mode: String, key: String) -> String:
    """A host word (`host=`, `address=`; MODE WORDS): 127.0.0.1 when absent, "" (every address) for `any`."""
    var text = _mode_text(mode, key)
    if text.byte_length() == 0:
        return String(_JOINED_HOST)
    if text == "any":
        return String("")
    return text^


def _mode_timeout(mode: String) raises -> Float64:
    """The join's timeout in seconds (`timeout=`; MODE WORDS), 120 when absent."""
    return Float64(_mode_int_or(mode, String("timeout"), 1, _JOINED_MAX_TIMEOUT, Int(_JOINED_TIMEOUT)))


def _put_where(mut doc: JsonDoc, root: Int, mode: String) raises:
    """Where a role runs, on its document: the library's install block (its vendor and column) and the caller's GPU
    model and driver words (`gpu=`, `driver=`)."""
    json_put(doc, root, String("install"), _install(doc))
    json_put(doc, root, String("gpu"), json_add_string(doc, _mode_text(mode, String("gpu"))))
    json_put(doc, root, String("driver"), json_add_string(doc, _mode_text(mode, String("driver"))))


def _role_doc(mut doc: JsonDoc, role: String, lane: String, workers: Int, shards: Int, rounds: Int) -> Int:
    var root = json_add_object(doc)
    json_put(doc, root, String("format"), json_add_string(doc, String(MGPU_FORMAT)))
    json_put(doc, root, String("role"), json_add_string(doc, role))
    json_put(doc, root, String("case"), json_add_string(doc, lane))
    json_put(doc, root, String("workers"), json_add_int(doc, workers))
    json_put(doc, root, String("logical_shards"), json_add_int(doc, shards))
    json_put(doc, root, String("rounds"), json_add_int(doc, rounds))
    return root


def _coordinator_role(out_path: String, mode: String) raises:
    """Role "coordinator": the joined lane's Coordinator on the port the tool chose, its run (it admits the P workers
    and folds every round); its document says the port and the run's refusal, if any."""
    var names = _joined_lanes()
    var which = _mode_int(mode, String("case"), 0, len(names) - 1)
    var port = _mode_int(mode, String("port"), 1, 65535)
    var workers = _mode_int(mode, String("workers"), 2, MGPU_MAX_PROCESSES)
    var host = _mode_host(mode, String("host"))
    var timeout = _mode_timeout(mode)
    var words = _joined_words(verify_lane(verify_lane_find(names[which])))
    var doc = JsonDoc()
    var root = _role_doc(doc, String(_ROLE_COORDINATOR), names[which], workers, words[0], words[1])
    json_put(doc, root, String("port"), json_add_int(doc, port))
    json_put(doc, root, String("host"), json_add_string(doc, host))
    var failure = String("")
    if workers > words[0]:
        failure = String("workers=") + String(workers) + " for " + String(words[0])
        failure += " logical shards: every worker owns at least one shard"
    else:
        try:
            var coordinator = _joined_coordinator(host, port, workers, words[0], words[1], timeout)
            try:
                _coordinator_run(coordinator)
            except run_error:
                failure = String(run_error)
            _free_handle(coordinator)
        except error:
            failure = String("Coordinator: ") + String(error)
    if failure.byte_length() > 0:
        json_put(doc, root, String("error"), json_add_string(doc, failure))
    _write_text(_role_path(out_path, which, String(_ROLE_COORDINATOR)), _doc_text(doc, root))
    if failure.byte_length() > 0:
        raise Error("RuntimeError: " + _WORDS + "coordinator: " + failure)


def _worker_role(out_path: String, mode: String) raises:
    """Role "worker": the joined lane on device `device`, joined to the Coordinator at `address`:`port` (127.0.0.1 when
    the mode names no address) owning worker `worker`'s block of the logical shards; its document holds the state()
    digest and where it ran (`_put_where`)."""
    var names = _joined_lanes()
    var which = _mode_int(mode, String("case"), 0, len(names) - 1)
    var port = _mode_int(mode, String("port"), 1, 65535)
    var workers = _mode_int(mode, String("workers"), 2, MGPU_MAX_PROCESSES)
    var worker = _mode_int(mode, String("worker"), 0, workers - 1)
    var device = _mode_int(mode, String("device"), 0, MGPU_MAX_DEVICES - 1)
    var address = _mode_host(mode, String("address"))
    var timeout = _mode_timeout(mode)
    var k = verify_lane_find(names[which])
    var words = _joined_words(verify_lane(k))
    var doc = JsonDoc()
    var root = _role_doc(doc, String(_ROLE_WORKER), names[which], workers, words[0], words[1])
    json_put(doc, root, String("worker"), json_add_int(doc, worker))
    json_put(doc, root, String("device"), json_add_int(doc, device))
    json_put(doc, root, String("address"), json_add_string(doc, address))
    _put_where(doc, root, mode)
    var failure = String("")
    var digest = String("")
    if workers > words[0]:
        failure = String("workers=") + String(workers) + " for " + String(words[0])
        failure += " logical shards: every worker owns at least one shard"
    elif address.byte_length() == 0:
        failure = String("address=any names no host to connect to: give the Coordinator's host")
    else:
        try:
            digest = _worker_digest(k, address, port, worker, workers, words[0], device, timeout)
        except error:
            failure = String(error)
    json_put(doc, root, String("digest"), json_add_string(doc, digest))
    if failure.byte_length() > 0:
        json_put(doc, root, String("error"), json_add_string(doc, failure))
    _write_text(_role_path(out_path, which, String(_ROLE_WORKER) + "-" + String(worker)), _doc_text(doc, root))
    if failure.byte_length() > 0:
        raise Error("RuntimeError: " + _WORDS + "worker " + String(worker) + ": " + failure)


def _reference_role(out_path: String, mode: String) raises:
    """Role "reference" (THE CROSS-VENDOR FORM): the joined lane run in ONE process on this machine's device 0, its
    document `reference-<index>` beside the unit document with its digest and where it ran (`_put_where`); the compare
    holds it to its own one-process run."""
    var names = _joined_lanes()
    var which = _mode_int(mode, String("case"), 0, len(names) - 1)
    var index = _mode_int_or(mode, String("index"), 0, _MAX_REFERENCES - 1, 0)
    var k = verify_lane_find(names[which])
    var words = _joined_words(verify_lane(k))
    var doc = JsonDoc()
    var root = _role_doc(doc, String(_ROLE_REFERENCE), names[which], 1, words[0], words[1])
    json_put(doc, root, String("index"), json_add_int(doc, index))
    json_put(doc, root, String("device"), json_add_int(doc, 0))
    _put_where(doc, root, mode)
    var alone = _variant(k, 1, 1)
    json_put(doc, root, String("digest"), json_add_string(doc, alone.digest))
    if alone.error.byte_length() > 0:
        json_put(doc, root, String("error"), json_add_string(doc, alone.error))
    _write_text(_role_path(out_path, which, String(_ROLE_REFERENCE) + "-" + String(index)), _doc_text(doc, root))
    if alone.error.byte_length() > 0:
        raise Error("RuntimeError: " + _WORDS + "reference " + String(index) + ": " + alone.error)


def _read_role(path: String) -> _RoleRead:
    """A role's document; a missing or unreadable one is a refusal in words (its process failed before writing it or
    was stopped: its log)."""
    try:
        var doc = JsonDoc()
        var root = json_parse(doc, _text_list(_read_text(path)))
        var device = -1
        var at = json_member(doc, root, String("device"))
        if at >= 0:
            device = json_number_int(doc, at)
        var got = _RoleRead(json_string(doc, json_member(doc, root, String("digest"))),
                            json_string(doc, json_member(doc, root, String("error"))), device)
        var install = json_member(doc, root, String("install"))
        got.vendor = json_string(doc, json_member(doc, install, String("vendor")))
        got.column = json_string(doc, json_member(doc, install, String("column")))
        got.gpu = json_string(doc, json_member(doc, root, String("gpu")))
        got.driver = json_string(doc, json_member(doc, root, String("driver")))
        return got^
    except error:
        return _RoleRead(String(""), String("no readable document ") + path + " (its process failed before writing "
                         + "it or was stopped: its log): " + String(error), -1)


def _cross_refusal(workers_read: List[_RoleRead]) -> String:
    """THE CROSS-VENDOR FORM's setup rule (`cross=vendors`): every worker on a GPU column, no two of the same vendor;
    the words of the refusal, else "" (a worker whose document is missing is the worker's own refusal, not this one)."""
    for t in range(len(workers_read)):  # small-loop(the workers: two)
        if workers_read[t].error.byte_length() > 0 or workers_read[t].digest.byte_length() == 0:
            continue
        if workers_read[t].column != "gpu":
            return (String("cross=vendors: worker ") + String(t) + " ran on the " + workers_read[t].column
                    + " column (" + workers_read[t].vendor + "), not a GPU")
        for u in range(t):  # small-loop(the workers before it)
            if workers_read[u].vendor == workers_read[t].vendor:
                return (String("cross=vendors: workers ") + String(u) + " and " + String(t) + " both ran on "
                        + workers_read[t].vendor + ": the cross-vendor form needs GPUs of different vendors")
    return String("")


def _compare_case(mut doc: JsonDoc, cases: Int, out_path: String, which: Int, lane: String, workers: Int,
                  references: Int, cross: Bool) raises -> Bool:
    """Role "compare", one joined lane: the one-process lane run here, every worker's, every reference's and the
    Coordinator's documents read, THE JOINED VERDICT (`_joined_close`); with `cross` the cross-vendor setup rule."""
    var k = verify_lane_find(lane)
    var words = _joined_words(verify_lane(k))
    var node = json_add_object(doc)
    json_put(doc, node, String("part"), json_add_string(doc, String("processes")))
    json_put(doc, node, String("case"), json_add_string(doc, lane))
    json_put(doc, node, String("form"), json_add_string(doc, String("os processes")))
    json_put(doc, node, String("processes"), json_add_int(doc, workers))
    json_put(doc, node, String("logical_shards"), json_add_int(doc, words[0]))
    json_put(doc, node, String("rounds"), json_add_int(doc, words[1]))
    var alone = _variant(k, 1, 1)
    json_put(doc, node, String("one_process"), _run_node(doc, String("processes"), 1, alone))
    var workers_read = List[_RoleRead](capacity=workers)
    for t in range(workers):  # small-loop(the workers' documents)
        workers_read.append(_read_role(_role_path(out_path, which, String(_ROLE_WORKER) + "-" + String(t))))
    var refs = List[_RoleRead](capacity=references)
    for r in range(references):  # small-loop(the references' documents: one per machine)
        refs.append(_read_role(_role_path(out_path, which, String(_ROLE_REFERENCE) + "-" + String(r))))
    var coordinator = _read_role(_role_path(out_path, which, String(_ROLE_COORDINATOR)))
    var setup_error = String("")
    if workers > words[0]:
        setup_error = String("processes=") + String(workers) + " workers for " + String(words[0])
        setup_error += " logical shards: every worker owns at least one shard"
    elif cross:
        setup_error = _cross_refusal(workers_read)
    return _joined_close(doc, cases, node, alone, setup_error, workers_read, refs, coordinator.error)


def _compare_role(out_path: String, mode: String) raises -> Bool:
    """Role "compare": the unit document of the OS-process form at `out_path` (the shape of `multi_gpu_evidence`'s
    record: one case per joined lane); True when no case failed. THE CROSS-VENDOR FORM adds `references=R` (the
    machines' one-process runs, each held to this one), `cross=vendors` (the setup rule `_cross_refusal`) and the
    `commit=` and `date=` words, recorded at the root."""
    var workers = _mode_int(mode, String("workers"), 2, MGPU_MAX_PROCESSES)
    var references = _mode_int_or(mode, String("references"), 0, _MAX_REFERENCES, 0)
    var cross_word = _mode_text(mode, String("cross"))
    if cross_word.byte_length() > 0 and cross_word != "vendors":
        raise Error("ValueError: " + _WORDS + "cross= takes the one word vendors, got '" + cross_word + "'")
    var cross = cross_word == "vendors"
    var doc = JsonDoc()
    var root = json_add_object(doc)
    json_put(doc, root, String("format"), json_add_string(doc, String(MGPU_FORMAT)))
    json_put(doc, root, String("install"), _install(doc))
    json_put(doc, root, String("form"), json_add_string(doc, String("cross-vendor os processes") if cross
                                                         else String("os processes")))
    json_put(doc, root, String("processes"), json_add_int(doc, workers))
    json_put(doc, root, String("references"), json_add_int(doc, references))
    json_put(doc, root, String("placement"), json_add_string(doc, _mode_text(mode, String("placement"))))
    json_put(doc, root, String("commit"), json_add_string(doc, _mode_text(mode, String("commit"))))
    json_put(doc, root, String("date"), json_add_string(doc, _mode_text(mode, String("date"))))
    json_put(doc, root, String("parts"), json_add_int(doc, MGPU_PART_PROCESSES))
    var cases = json_add_array(doc)
    var names = _joined_lanes()
    var ok = True
    for w in range(len(names)):  # small-loop(the joined lanes: two)
        ok = _compare_case(doc, cases, out_path, w, names[w], workers, references, cross) and ok
    json_put(doc, root, String("cases"), cases)
    json_put(doc, root, String("status"), json_add_string(doc, String("PASS") if ok else String("FAIL")))
    _write_text(out_path, _doc_text(doc, root))
    return ok


def multi_gpu_evidence_role(out_path: String, mode: String) raises -> Bool:
    """The OS-process form's roles (module note PROCESSES; section THE OS-PROCESS FORM): `mode`'s first word is
    coordinator, worker, reference or compare. True when the role's work did not fail (compare: no case DIFFER or
    REFUSED)."""
    if out_path.byte_length() == 0:
        raise Error("ValueError: " + _WORDS + "the record's path is required")
    var role = String(mode.split(" ")[0])
    if role == _ROLE_COORDINATOR:
        _coordinator_role(out_path, mode)
        return True
    if role == _ROLE_WORKER:
        _worker_role(out_path, mode)
        return True
    if role == _ROLE_REFERENCE:
        _reference_role(out_path, mode)
        return True
    if role == _ROLE_COMPARE:
        return _compare_role(out_path, mode)
    raise Error("ValueError: " + _WORDS + "the mode's first word is coordinator, worker, reference or compare, got '"
                + role + "'")


# ---------------------------------------------------------------- part 4: OPTIMIZER (d)


def _optimizer_part(mut doc: JsonDoc, cases: Int, max_devices: Int) raises -> Bool:
    """Part 4 (module note); True when the case did not fail. The resident lane is gpu_only: on the CPU column the case
    is SKIPPED in the words the devices part uses (its kernels exist on a GPU column only), as the verify's own column
    gate (core/verify_run.mojo `_outcome_run`) does; before 2026-12-16 it was run and REFUSED there (params_to_device is
    the CPU library's refusal), which failed the release check on the CPU column."""
    var resident_at = verify_lane_find(String(_OPTIMIZER_RESIDENT))
    if _is_gpu_only_here(verify_lane(resident_at)):
        var skipped = _case(doc, String("optimizer"), String(_OPTIMIZER_RESIDENT), String("SKIPPED"),
                            String("its kernels exist on a GPU column only (device-resident parameters), and this "
                                   + "library is the CPU column"))
        json_put(doc, skipped, String("optimizer_devices"), json_add_int(doc, max_devices))
        json_push(doc, cases, skipped)
        return True
    var resident = _variant(resident_at, 1, 1)
    var host = _variant(verify_lane_find(String(_OPTIMIZER_HOST)), 1, 1)
    var node = json_add_object(doc)
    json_put(doc, node, String("part"), json_add_string(doc, String("optimizer")))
    json_put(doc, node, String("case"), json_add_string(doc, String(_OPTIMIZER_RESIDENT)))
    json_put(doc, node, String("optimizer_devices"), json_add_int(doc, max_devices))
    json_put(doc, node, String("resident"), _run_node(doc, String("devices"), max_devices, resident))
    json_put(doc, node, String("host"), _run_node(doc, String("devices"), max_devices, host))
    var verdict = String("MATCH")
    var why = String("")
    if resident.error.byte_length() > 0 or host.error.byte_length() > 0:
        verdict = String("REFUSED")
        why = resident.error if resident.error.byte_length() > 0 else host.error
    elif resident.digest != host.digest:
        verdict = String("DIFFER")
        why = String("the device-resident step gave ") + resident.digest + ", the host step " + host.digest
    json_put(doc, node, String("verdict"), json_add_string(doc, verdict))
    if why.byte_length() > 0:
        json_put(doc, node, String("why"), json_add_string(doc, why))
    json_push(doc, cases, node)
    return not _failing(verdict)


# ---------------------------------------------------------------- part 8: PROFILES (e)


def _profile_words(answer: String) -> Tuple[String, String]:
    """From a program profile's answer ({"lines", "exit", "report"}): (the report's failure message, the names of its
    cases NOT_ON_COLUMN joined by ", "); "" each when absent or when the answer cannot be read."""
    var failure = String("")
    var absent = String("")
    try:
        var d = JsonDoc()
        var root = json_parse(d, _text_list(answer))
        var report = json_member(d, root, String("report"))
        var f = json_member(d, report, String("failure"))
        failure = json_string(d, json_member(d, f, String("message")))
        var listed = json_member(d, report, String("cases"))
        for i in range(json_count(d, listed)):  # small-loop(the profile's cases: a few dozen)
            var c = json_item(d, listed, i)
            if json_string(d, json_member(d, c, String("status"))) == "NOT_ON_COLUMN":
                if absent.byte_length() > 0:
                    absent += ", "
                absent += json_string(d, json_member(d, c, String("name")))
    except:
        pass  # an unreadable answer: the verdict above still stands, its words are only missing
    return (failure^, absent^)


def _profiles_part(mut doc: JsonDoc, cases: Int, out_path: String) raises -> Bool:
    """Part 8 (module note): the old commands' profile bodies, their reports beside the record; True when both passed."""
    var ok = True
    var which: List[String] = [String("distributed"), String("partitioned")]
    for w in range(len(which)):  # small-loop(the two profiles)
        var report = out_path + "." + which[w] + "-profile.json"
        var verdict = String("MATCH")
        var why = String("")
        var absent = String("")
        try:
            var answer = verify_program_profile(which[w], String(""), report)
            var words = _profile_words(answer)
            absent = words[1].copy()
            if answer.find('"exit": 0,') < 0:
                verdict = String("DIFFER")
                # the report's own failure words (its first failing case and why), so the check's log names it
                why = String("the profile's report says FAIL (") + report + "): " + words[0]
        except error:
            verdict = String("REFUSED")
            why = String(error)
        var node = _case(doc, String("profiles"), which[w] + "_program", verdict, why)
        json_put(doc, node, String("report"), json_add_string(doc, report))
        if absent.byte_length() > 0:
            # the profile's cases this library's column cannot run (NOT_ON_COLUMN): not asserted here, said in words
            json_put(doc, node, String("not_on_column"), json_add_string(doc, absent))
        json_push(doc, cases, node)
        if _failing(verdict):
            ok = False
    return ok


# ---------------------------------------------------------------- the entry


def multi_gpu_evidence(out_path: String, max_devices: Int, parts: Int) raises -> Bool:
    """THE EVIDENCE RUN (module note): the parts `parts` (MGPU_PART_* bits) on device counts max_devices .. 1; the
    record written to `out_path`. True when no case is DIFFER or REFUSED. Refused (in words, nothing written) for an
    empty path, max_devices outside 1 .. MGPU_MAX_DEVICES, parts outside 1 .. MGPU_PARTS_ALL, or the PROCESSES bit,
    whose only form is the OS-process one (`multi_gpu_evidence_role`)."""
    if out_path.byte_length() == 0:
        raise Error("ValueError: " + _WORDS + "the record's path is required")
    if max_devices < 1 or max_devices > MGPU_MAX_DEVICES:
        raise Error("ValueError: " + _WORDS + "max_devices is 1 .. " + String(MGPU_MAX_DEVICES) + ", got "
            + String(max_devices))
    if parts < 1 or parts > MGPU_PARTS_ALL:
        raise Error("ValueError: " + _WORDS + "parts is a mask of 1 (devices), 4 (optimizer), 8 (profiles), got "
            + String(parts))
    if (parts & MGPU_PART_PROCESSES) != 0:
        raise Error("ValueError: " + _WORDS + "parts 2 (processes) runs only as separate OS processes, one a role "
            + "(coordinator, worker, compare: the mode words of mojolearn_verify_multi_gpu), never in one process")
    var doc = JsonDoc()
    var root = json_add_object(doc)
    json_put(doc, root, String("format"), json_add_string(doc, String(MGPU_FORMAT)))
    json_put(doc, root, String("install"), _install(doc))
    json_put(doc, root, String("max_devices"), json_add_int(doc, max_devices))
    json_put(doc, root, String("parts"), json_add_int(doc, parts))
    var cases = json_add_array(doc)
    var ok = True
    if (parts & MGPU_PART_DEVICES) != 0:
        ok = _devices_part(doc, cases, max_devices) and ok
    if (parts & MGPU_PART_OPTIMIZER) != 0:
        ok = _optimizer_part(doc, cases, max_devices) and ok
    if (parts & MGPU_PART_PROFILES) != 0:
        ok = _profiles_part(doc, cases, out_path) and ok
    json_put(doc, root, String("cases"), cases)
    json_put(doc, root, String("status"), json_add_string(doc, String("PASS") if ok else String("FAIL")))
    _write_text(out_path, _doc_text(doc, root))
    return ok
