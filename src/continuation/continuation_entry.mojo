# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""integrate.continuation and integrate.bifurcation_point behind the C interface: the table "mojolearn.integrate.continuation.v1", one
`NativeDescriptorCall` a column (`continuation_fn_v1[DEVICE]`; continuation/function_rows_continuation.mojo names the instance).
core/schema/functions/integrate_continuation.json describes the functions; continuation/ask.mojo states THE REQUEST. THE RESULT: one this entry mints.

ON THE DEVICE every array is read where a session has it, float32 ones widened there, and the answers of a call that was lent one stay there, but for the
words, the branches and the intervals of the points found, which the host makes. No state; every function here once per call."""
from continuation.ask import CQ_ARRAYS
from continuation.run import bifurcation_point, continuation
from core.fn_entry_kit import FnF64Ptr, FnIntPtr
from core.lent_wide import LentWide
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report

comptime CONT_FN_ABI = "mojolearn.integrate.continuation.v1"
comptime CONT_FN_OPERATION_COUNT = 2
comptime CONT_FN_OPERATIONS = "0 continuation -;1 bifurcation_point -"  # (the operations as text: tools/ops/check_hand_numbers.py)
comptime CONT_FN_ADDRESSES = 4
comptime CONT_FN_INTS = 61
comptime CONT_FN_FLOATS = 11

comptime CONT_FN_BRANCH = 0
comptime CONT_FN_POINT = 1


def continuation_fn_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                                     sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.integrate.continuation.v1" on the column DEVICE names (module note)."""
    try:
        if na != CONT_FN_ADDRESSES or np != CONT_FN_INTS or nf != CONT_FN_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn.integrate continuation entry: the request layout differs")
        var wide = LentWide(aa, na, pp, np)  # (float32 or int32 numbers on the device widened there)
        for k in range(CQ_ARRAYS):  # small-loop(the arrays that may lie on the device)
            wide.ranked(k, 10 * k + 9, 10 * k)
        var a = FnIntPtr(unsafe_from_address=wide.aa)
        var q = FnIntPtr(unsafe_from_address=wide.pp)
        var f = FnF64Ptr(unsafe_from_address=ff)
        if operation == CONT_FN_BRANCH:
            continuation[DEVICE](a, q, f, result)
        elif operation == CONT_FN_POINT:
            bifurcation_point[DEVICE](a, q, f, result)
        else:
            raise Error("RuntimeError: mojolearn.integrate continuation entry: unknown operation " + String(operation))
        wide.keep()  # (its words are read by the run above)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
