# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The CatBoost automatic learning rate's function entry (lane M-GBDT, pass 3 wave 1, 2026-12-06): one Python-free
`NativeDescriptorCall` for the public function `ensemble.catboost_auto_learning_rate(loss, n_rows, iterations,
use_best_model, boost_from_average, table=None)` (bindings/mojolearn/ensemble.py:289; its door
bindings/trees_public_gbdt_fit_door.mojo:136 `gbdt_auto_learning_rate`, whose body this is, moved: ONE BODY, the door
switches to this entry in the Python pass). The coefficient rows are the core's (gbdt/gbdt_auto_rate_table.mojo
`gbdt_auto_rate_row`: the GPU rows, as the door reads them for this function), the arithmetic
gbdt/trees_gbdt_fit_run.mojo `gbdt_auto_rate` (CatBoost's exp(A log n + B) scaled by the iterations, capped at 0.5,
rounded to six decimals with the package's portable binary64 routines). A caller's own `table=` (a dict keyed by
tuples) has no C value form: the function schema refuses it in words (core/schema/functions/ensemble.json).

THE OPERATION WORD: GBDT_AUTORATE_OP_RATE (0), the only operation.
THE REQUEST (all words borrowed until return):
  addresses (GBDT_AUTORATE_ADDRESSES): 0 the rate out (one binary64; capacity in ints[2]), 1 the loss's UTF-8 bytes
    (the function's `texts` lending; 0 for a loss that is no str: Python's `loss == 'Logloss'` is then False)
  ints (GBDT_AUTORATE_INTS): 0 use_best_model (0 / 1), 1 boost_from_average (0 / 1), 2 the rate's capacity, 3 the
    loss's byte count
  floats (GBDT_AUTORATE_FLOATS): 0 float(n_rows), 1 float(iterations)
THE RESULT: the result word is 1 when CatBoost has a row (the rate out holds it), 0 when it has none (Python's None:
the rate out holds NaN). The adapters return None for 0.

Cost: one table lookup and a few binary64 operations per call. Serial by nature (one scalar). The same entry on every
column and mode (host code, no kernel, no device state).
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.host_ran import function_ran_on_cpu
from gbdt.gbdt_auto_rate_table import gbdt_auto_rate_row
from gbdt.trees_gbdt_fit_run import gbdt_auto_rate, gbdt_nan

comptime GBDT_AUTORATE_ABI = "mojolearn.gbdt.autorate.v1"
comptime GBDT_AUTORATE_OP_RATE = 0
comptime GBDT_AUTORATE_OPERATION_COUNT = 1
comptime GBDT_AUTORATE_ADDRESSES = 2
comptime GBDT_AUTORATE_INTS = 4
comptime GBDT_AUTORATE_FLOATS = 2
#: The operation list a later tool reads to generate adapters (code, public name, the float words' parameters).
comptime GBDT_AUTORATE_OPERATIONS = "0 catboost_auto_learning_rate -"

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]


def _loss_target(address: Int, length: Int) -> String:
    """The loss the table has rows for ('Logloss', 'MultiClass', 'RMSE'), or "" (the door's three `_eq` tests)."""
    if not address or length < 1 or length > 16:
        return String("")
    var bytes = _U8P(unsafe_from_address=address)
    var text = String(capacity_bytes=length)
    for k in range(length):  # small-loop(the loss name's bytes)
        text += chr(Int(bytes[unsafe_offset=k]))
    if text == "Logloss" or text == "MultiClass" or text == "RMSE":
        return text^
    return String("")


def gbdt_autorate_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != GBDT_AUTORATE_ADDRESSES or np != GBDT_AUTORATE_INTS or nf != GBDT_AUTORATE_FLOATS
                or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: gbdt autorate entry: the request layout differs")
        if operation != GBDT_AUTORATE_OP_RATE:
            raise Error("RuntimeError: unknown gbdt autorate operation " + String(operation))
        var a = _IntP(unsafe_from_address=aa)
        var q = _IntP(unsafe_from_address=pp)
        var f = _F64P(unsafe_from_address=ff)
        if not a[unsafe_offset=0] or q[unsafe_offset=2] < 1:
            raise Error("RuntimeError: gbdt autorate entry: the rate's buffer holds " + String(q[unsafe_offset=2]) + " values")
        var out = _F64P(unsafe_from_address=a[unsafe_offset=0])
        var found = 0
        out[unsafe_offset=0] = gbdt_nan()
        var target = _loss_target(a[unsafe_offset=1], q[unsafe_offset=3])
        if target.byte_length() > 0:
            # the GPU rows (`cpu` False), as the public function's door reads them (DOOR:150); the fit's own rate
            # reads the CPU rows under the negative control (core/gbdt_schema.mojo `gbdt_learner_config`)
            var row = gbdt_auto_rate_row(False, target, q[unsafe_offset=0] != 0, q[unsafe_offset=1] != 0)
            if row.found:
                out[unsafe_offset=0] = gbdt_auto_rate(row.a, row.b, row.c, row.d, f[unsafe_offset=0], f[unsafe_offset=1])
                found = 1
        # (lane w930: a rate read from the table's row on the host says so: core/host_ran.mojo)
        _IntP(unsafe_from_address=result)[] = function_ran_on_cpu(found)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
