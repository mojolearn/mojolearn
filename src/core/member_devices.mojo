# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ESTIMATOR'S `devices` (Andrew, 2026-12-20: "I DO NOT WANT DUPLICATES." "things that can should be parameters
should be parameters."; docs/plans/NO_DUPLICATES_2026-12-20.md section 2.1, P1 to P3; lane w520-d2).

WHAT IT REPLACES. The 35 functions of `parallel_classical`, `parallel_ensemble`, `parallel_forecasting`,
`parallel_gaussian_process`, `parallel_graph` and `parallel_preprocessing` took (estimator, ..., devices) and ran the
estimator's own fit or method with the device plan bound (or split its trees, columns, rows, classes or series over the
devices). They were a second public name for the estimator's own operation; their bodies are the multi-device drivers
of parallel/parallel_devices_entry.mojo, unchanged in what they compute. Now `devices` is a constructor parameter of
the estimator (core/schema/*.json, "devices": an int list, default None), kept as one of the state's named values,
and the estimator's own fit and methods read it ONCE per call at the C library's named call
(capi/mojolearn_core_capi.mojo `_call_named_steps`): absent or None, the ordinary step runs exactly as before (one
scan of the state's few named values, nothing more); given, the step goes to the drivers' entry
`mojolearn.parallel.devices.v1` (the meta unit's route row, parallel/function_rows_devices.mojo) with this request.

WHY A REQUEST AND AN ENTRY. The drivers live with the parallel family (unit meta of the split C library: they copy and
merge states, twins and device plans); the named call lives in the front. The front reaches the family's code through
the route of its table (core/function_route_rows.mojo `function_rows_route`), as every function does, and hands the
call it has already prepared (X, y, weights, the fit's keyword arrays, the sized dst) by address: no copy, no second
admission, the same MemberCall the ordinary step would have used.

THE CPU LIBRARY. `devices` does not apply there (one device, the host): `member_devices_words` answers nothing and
the estimator's ordinary fit and methods run (the drivers' CPU forms were that ordinary step: RBFSampler's transform,
the forecasters' fits, the resample functions; the cooperative drivers had no CPU form).

CARE: once per public call: one scan of the state's named values (a handful) for "devices"; nothing for a state
without it but that scan. A call with devices adds one route lookup and one entry call (the drivers' own costs are
theirs). No state of its own: a CPU and a GPU library may both compile this file."""
from core.member_abi import MemberCall, MemberMatrix
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SCHEMA_VALUE_NONE
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.entry_table import EntryRef, entry_ref_call, entry_ref_op

#: the drivers' entry table (parallel/parallel_devices_entry.mojo `parallel_devices_entry_v1`)
comptime MEMBER_DEVICES_TABLE = "mojolearn.parallel.devices.v1"
#: the request's forms (int 0 of the descriptor)
comptime MEMBER_DEVICES_FIT = 0      # a plain fit: `call` holds X, y, weights and the fit's keyword arrays
comptime MEMBER_DEVICES_CALL = 1     # a method: `call` holds X (and y) and the sized dst; `second` its second output
#: the descriptor's counts: one address (the request), one int (the form), no float
comptime MEMBER_DEVICES_ADDRESSES = 1
comptime MEMBER_DEVICES_INTS = 1
#: the state's named value read here, and the shard widths the drivers read beside it (their defaults: 0, one shard per
#: device)
comptime MEMBER_DEVICES_KEY = "devices"


struct MemberDevicesRequest(Movable):
    """One estimator call with `devices` given, as the front prepared it (every address lives on the front's frame for
    the whole entry call):
      entry       the drivers' entry (the route of MEMBER_DEVICES_TABLE on this column)
      handle      the estimator's state handle (the drivers find its entry: member_state_find)
      operation   MEMBER_OP_FIT, or the method's member operation
      call        the address of the prepared MemberCall (its query flags and block for a family query)
      keys        the address of the call's keyword names (List[String]) and `values` of their values
                  (List[SchemaValue]): a fit's keywords, a method's keywords
      second      a method's second output (rows 0: none), as the ordinary `member_host_call` takes it
      kept        the address of the call's kept outputs (List[ResultArray]), as `member_host_call` takes it
      rows, cols  a fit's X shape as given (the META admission reads them; `member_state_fit`)
      x_inout     a method's X marked writable (MOJOLEARN_ARRAY_INOUT), as `member_host_call` takes it
      decided     the outputs' "when" was decided by the caller (`member_host_call`'s `outputs_decided`)
      devices     the state's `devices` value, its float64 words as the reader kept them (the entry admits them:
                  integral, nonnegative, distinct; the vendor's rule)"""
    var entry: EntryRef
    var handle: Int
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
    var devices: List[Float64]

    def __init__(out self, entry: EntryRef, handle: Int, var devices: List[Float64]):
        self.entry = entry
        self.handle = handle
        self.operation = 0
        self.call = 0
        self.keys = 0
        self.values = 0
        self.second = MemberMatrix()
        self.kept = 0
        self.rows = 0
        self.cols = 0
        self.x_inout = False
        self.decided = False
        self.devices = devices^


def member_devices_words(record: MemberSchemaRecord) -> List[Float64]:
    """The state's `devices` value as float64 words (its NUMBERS, the exact int64 words when the value carries them);
    empty when it was not given, was given None, or this is the CPU library (module note). Once per call: a scan of
    the state's named values."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return List[Float64]()
    for k in range(len(record.keys)):  # small-loop(the state's named values: a handful)
        if record.keys[k] != MEMBER_DEVICES_KEY:
            continue
        ref v = record.values[k]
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


def member_devices_invoke(request: Int, form: Int) raises:
    """Call the drivers' entry with the request at address `request` in `form` (MEMBER_DEVICES_FIT /
    MEMBER_DEVICES_CALL). A refusal of the drivers raises in their words. Once per call."""
    var r = MutPointer[MemberDevicesRequest, MutUntrackedOrigin](unsafe_from_address=request)
    var addresses: List[Int] = [request]
    var ints: List[Int] = [form]
    var floats = List[Float64]()
    _ = entry_ref_call(r[].entry, entry_ref_op(r[].entry, 0), addresses, ints, floats)


def member_devices_call(request: Int, operation: Int, mut call: MemberCall, second: MemberMatrix, kept: Int,
                        x_inout: Bool, decided: Bool) raises:
    """A method of the state with `devices` given (core/member_host_door.mojo `member_host_call_result`'s sized call,
    and the front's dst form): the request at `request` completed with this call's words, then the drivers' entry.
    Once per call."""
    var r = MutPointer[MemberDevicesRequest, MutUntrackedOrigin](unsafe_from_address=request)
    r[].operation = operation
    r[].call = Int(MutPointer(to=call))
    r[].second = second
    r[].kept = kept
    r[].x_inout = x_inout
    r[].decided = decided
    member_devices_invoke(request, MEMBER_DEVICES_CALL)
