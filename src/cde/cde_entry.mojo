# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""mojolearn.cde behind the C interface: the table "mojolearn.cde.functions.v1" (core/schema/functions/cde.json; the request:
cde/request.mojo). Names follow torchcde.

   1 natural_cubic_coeffs, 2 hermite_cubic_coefficients_with_backward_differences, 3 linear_interpolation_coeffs   a series as a path
   4 interpolation_coeffs_vjp    the gradient in the series
   5 cubic_path, 16 linear_path  what a path object holds
   6 path_evaluate, 7 path_evaluate_vjp
   8 cdeint, 9 cdeint_vjp        the solve of dz = f(t, z) dX and its gradient
  10 logsig_windows, 11 logsig_windows_vjp
  12 neural_cde_init, 13 neural_cde_fit, 14 neural_cde_predict, 15 neural_cde_predict_vjp, 17 neural_cde_fit_vjp

The column is chosen here, once: the host's cores, or the session's device. Python-free; no state."""
from cde.column import CdeColumn, CdeHost
from cde.column_device import CdeDevice
from cde.neural_entry import neural_answers, neural_first, neural_fit
from cde.path_cells import FIT_HERMITE, FIT_LINEAR, FIT_NATURAL
from cde.path_entry import logsig_windows, path_evaluate, path_fit, path_fit_back, path_held
from cde.request import CDE_FN_ADDRESSES, CDE_FN_FLOATS, CDE_FN_INTS
from cde.solve_entry import cde_integrate, cde_integrate_back
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_floats, f5_ints
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report

comptime CDE_FN_ABI = "mojolearn.cde.functions.v1"
comptime CDE_FN_OPERATION_COUNT = 18  # one past the highest code
comptime CDE_FN_OPERATIONS = "1 natural_cubic_coeffs -;2 hermite_cubic_coefficients_with_backward_differences -;3 linear_interpolation_coeffs -;4 interpolation_coeffs_vjp -;5 cubic_path -;16 linear_path -;6 path_evaluate -;7 path_evaluate_vjp -;8 cdeint -;9 cdeint_vjp -;10 logsig_windows -;11 logsig_windows_vjp -;12 neural_cde_init -;13 neural_cde_fit -;14 neural_cde_predict -;15 neural_cde_predict_vjp -;17 neural_cde_fit_vjp -"


def _run[E: CdeColumn](mut col: E, operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    if operation == 1:
        path_fit(col, a, q, FIT_NATURAL, "mojolearn.cde.natural_cubic_coeffs", result)
    elif operation == 2:
        path_fit(col, a, q, FIT_HERMITE, "mojolearn.cde.hermite_cubic_coefficients_with_backward_differences", result)
    elif operation == 3:
        path_fit(col, a, q, FIT_LINEAR, "mojolearn.cde.linear_interpolation_coeffs", result)
    elif operation == 4:
        path_fit_back(col, a, q, "mojolearn.cde.interpolation_coeffs_vjp", result)
    elif operation == 5 or operation == 16:
        path_held(col, a, q, operation == 16, result)
    elif operation == 6 or operation == 7:
        path_evaluate(col, a, q, operation == 7, result)
    elif operation == 8:
        cde_integrate(col, a, q, f, result)
    elif operation == 9:
        cde_integrate_back(col, a, q, f, result)
    elif operation == 10 or operation == 11:
        logsig_windows(col, a, q, f, operation == 11, result)
    elif operation == 12:
        neural_first(col, a, q, result)
    elif operation == 13:
        neural_fit[False](col, a, q, f, result)
    elif operation == 17:
        neural_fit[True](col, a, q, f, result)
    elif operation == 14 or operation == 15:
        neural_answers(col, a, q, f, operation == 15, result)
    else:
        raise Error("RuntimeError: mojolearn cde entry: unknown operation " + String(operation))


def cde_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                    sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.cde.functions.v1" (module note)."""
    try:
        if na != CDE_FN_ADDRESSES or np != CDE_FN_INTS or nf != CDE_FN_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn cde entry: the request layout differs")
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var col = CdeHost()
            _run(col, operation, f5_ints(aa), f5_ints(pp), f5_floats(ff), result)
        else:
            var col = CdeDevice()
            _run(col, operation, f5_ints(aa), f5_ints(pp), f5_floats(ff), result)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
