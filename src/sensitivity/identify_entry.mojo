# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The identifiability functions of mojolearn.sensitivity behind the C interface: the table "mojolearn.sensitivity.identify.v1", one
`NativeDescriptorCall` a column (`sensitivity_identify_v1[DEVICE]`, as sensitivity/entry.mojo's; sensitivity/function_rows_sensitivity.mojo
names the instance). core/schema/functions/sensitivity_identify.json describes the functions. A table of its own: its arrays and numbers are
others than the samples' and the indices'.

THE REQUEST (addresses, ints, floats; read by sensitivity/identify.mojo):
  addresses  0 jac, or fisher; 1 sigma, or grid; 2 x; 3 x_scale, or bounds_lower; 4 bounds_upper; 5 parameters (all float64)
  ints       array k's rank at 10 k, its extents at 10 k + 1 .. 10 k + 8, its dtype at 10 k + 9, k = 0 .. 5
             60 func's handle; 61 axis; 62 num; 63 maxiter; 64 absolute_sigma; 65 the caller keeps the answers on the device;
             66 whether reach is given
  floats     0 conf_level; 1 rtol; 2 tol; 3 reach
THE RESULT: a RESULT this entry mints.

ON THE DEVICE every array but `parameters`, which is read on the host, is read where a session has it, and the answers of a call that was
lent one stay there. No state; every function here once per call."""
from core.fn_entry_kit import FnF64Ptr, FnIntPtr
from core.lent_wide import LentWide
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from sensitivity.identify import (
    IA_WHICH, confidence_region, fisher_information, identifiability, parameter_correlation, profile_likelihood, sensitivity_rank,
)

comptime SENS_ID_ABI = "mojolearn.sensitivity.identify.v1"
comptime SENS_ID_OPERATION_COUNT = 6
comptime SENS_ID_OPERATIONS = "0 fisher_information -;1 sensitivity_rank -;2 parameter_correlation -;3 confidence_region -;4 profile_likelihood -;5 identifiability -"  # (the operations as text: tools/ops/check_hand_numbers.py)
comptime SENS_ID_ADDRESSES = 6
comptime SENS_ID_INTS = 67
comptime SENS_ID_FLOATS = 4

comptime SENS_ID_FISHER = 0
comptime SENS_ID_RANK = 1
comptime SENS_ID_CORRELATION = 2
comptime SENS_ID_REGION = 3
comptime SENS_ID_PROFILE = 4
comptime SENS_ID_REPORT = 5


def _run[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    if operation == SENS_ID_FISHER:
        fisher_information[DEVICE](a, q, result)
    elif operation == SENS_ID_RANK:
        sensitivity_rank[DEVICE](a, q, f, result)
    elif operation == SENS_ID_CORRELATION:
        parameter_correlation[DEVICE](a, q, f, result)
    elif operation == SENS_ID_REGION:
        confidence_region[DEVICE](a, q, f, result)
    elif operation == SENS_ID_PROFILE:
        profile_likelihood[DEVICE](a, q, f, result)
    elif operation == SENS_ID_REPORT:
        identifiability[DEVICE](a, q, f, result)
    else:
        raise Error("RuntimeError: mojolearn.sensitivity identify entry: unknown operation " + String(operation))


def sensitivity_identify_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                                          sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.sensitivity.identify.v1" on the column DEVICE names (module note)."""
    try:
        if na != SENS_ID_ADDRESSES or np != SENS_ID_INTS or nf != SENS_ID_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn.sensitivity identify entry: the request layout differs")
        var wide = LentWide(aa, na, pp, np)  # (float32 or int32 numbers on the device widened there)
        for k in range(IA_WHICH):  # small-loop(the arrays that may lie on the device)
            wide.ranked(k, 10 * k + 9, 10 * k)
        _run[DEVICE](operation, FnIntPtr(unsafe_from_address=wide.aa), FnIntPtr(unsafe_from_address=wide.pp), FnF64Ptr(unsafe_from_address=ff),
                     result)
        wide.keep()  # (its words are read by the run above)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
