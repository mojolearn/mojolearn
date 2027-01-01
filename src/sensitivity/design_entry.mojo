# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""mojolearn.sensitivity.design behind the C interface: the table "mojolearn.sensitivity.design.v1", one `NativeDescriptorCall` a column
(`sensitivity_design_v1[DEVICE]`, as sensitivity/entry.mojo's; sensitivity/function_rows_sensitivity.mojo names the instance).
core/schema/functions/sensitivity_design.json describes the functions.

THE REQUEST (addresses, ints, floats; read by sensitivity/design.mojo and, where it takes a model's derivatives, by sensitivity/identify.mojo
`_Derivatives`, whose slots these are):
  addresses  0 jac, fisher or Y; 1 sigma; 2 x, or the gradient given; 3 log_weights; 4 prior (all float64)
  ints       array k's rank at 10 k, its extents at 10 k + 1 .. 10 k + 8, its dtype at 10 k + 9, k = 0 .. 4
             60 func's handle; 61 axis; 62 k, or num_draws; 63 maxiter; 64 replace; 65 the caller keeps the answers on the device;
             66 criterion, or bound; 67 the seed, 68 a seed is given; 69 candidate_axis, 70 it is given
  floats     0 tol; 1 ridge
THE RESULT: a RESULT this entry mints.

ON THE DEVICE every array is read where a session has it, and the answers of a call that was lent one stay there. No state; every function
here once per call."""
from core.fn_entry_kit import FnF64Ptr, FnIntPtr
from core.lent_wide import LentWide
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from sensitivity.design import expected_information_gain, gain_backward, optimality, select

comptime SENS_DS_ABI = "mojolearn.sensitivity.design.v1"
comptime SENS_DS_OPERATION_COUNT = 4
comptime SENS_DS_OPERATIONS = "0 optimality -;1 select -;2 expected_information_gain -;3 expected_information_gain_backward -"  # (the operations as text: tools/ops/check_hand_numbers.py)
comptime SENS_DS_ADDRESSES = 5
comptime SENS_DS_INTS = 71
comptime SENS_DS_FLOATS = 2

comptime SENS_DS_OPTIMALITY = 0
comptime SENS_DS_SELECT = 1
comptime SENS_DS_GAIN = 2
comptime SENS_DS_GAIN_BACKWARD = 3


def _run[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    if operation == SENS_DS_OPTIMALITY:
        optimality[DEVICE](a, q, result)
    elif operation == SENS_DS_SELECT:
        select[DEVICE](a, q, f, result)
    elif operation == SENS_DS_GAIN:
        expected_information_gain[DEVICE](a, q, result)
    elif operation == SENS_DS_GAIN_BACKWARD:
        gain_backward[DEVICE](a, q, result)
    else:
        raise Error("RuntimeError: mojolearn.sensitivity design entry: unknown operation " + String(operation))


def sensitivity_design_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                                        sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.sensitivity.design.v1" on the column DEVICE names (module note)."""
    try:
        if na != SENS_DS_ADDRESSES or np != SENS_DS_INTS or nf != SENS_DS_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn.sensitivity design entry: the request layout differs")
        var wide = LentWide(aa, na, pp, np)  # (float32 or int32 numbers on the device widened there)
        for k in range(SENS_DS_ADDRESSES):  # small-loop(the arrays)
            wide.ranked(k, 10 * k + 9, 10 * k)
        _run[DEVICE](operation, FnIntPtr(unsafe_from_address=wide.aa), FnIntPtr(unsafe_from_address=wide.pp), FnF64Ptr(unsafe_from_address=ff),
                     result)
        wide.keep()  # (its words are read by the run above)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
