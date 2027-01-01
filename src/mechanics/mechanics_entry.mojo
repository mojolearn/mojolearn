# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""mojolearn.mechanics behind the C interface: the table "mojolearn.mechanics.functions.v1" (core/schema/functions/mechanics.json; the request:
mechanics/request.mojo).

   1 solve_hamiltonian, 2 solve_hamiltonian_vjp           a caller's energy by a symplectic method, and its gradient
   3 hamiltonian_nn_solve, 4 hamiltonian_nn_solve_vjp     the same of a Hamiltonian network
   5 hamiltonian_nn_init, 6 _fit, 7 _fit_vjp, 8 _predict, 9 _predict_vjp
  10 lagrangian_nn_init, 11 _fit, 12 _fit_vjp, 13 _predict, 14 _predict_vjp

WHY A MODULE OF ITS OWN (audit S6a): the solve takes an energy, where every solver of `integrate` takes the field, and its methods are words of its one
`method`; the networks are functions of the same energy and share its solve, evaluator and adjoints. In `integrate` or the neural family an edit here
would rebuild those units; the ready models of the controlled equations stand beside their solver in the same way (`cde`).

The column is chosen here, once: the host's cores, or the session's device (cde/column.mojo). Python-free; no state."""
from cde.column import CdeColumn, CdeHost
from cde.column_device import CdeDevice
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_floats, f5_ints
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from mechanics.network_entry import network_answers, network_first, network_fit
from mechanics.request import MECH_FN_ADDRESSES, MECH_FN_FLOATS, MECH_FN_INTS
from mechanics.solve_entry import mech_integrate, mech_integrate_back

comptime MECH_FN_ABI = "mojolearn.mechanics.functions.v1"
comptime MECH_FN_OPERATION_COUNT = 15  # one past the highest code
comptime MECH_FN_OPERATIONS = "1 solve_hamiltonian -;2 solve_hamiltonian_vjp -;3 hamiltonian_nn_solve -;4 hamiltonian_nn_solve_vjp -;5 hamiltonian_nn_init -;6 hamiltonian_nn_fit -;7 hamiltonian_nn_fit_vjp -;8 hamiltonian_nn_predict -;9 hamiltonian_nn_predict_vjp -;10 lagrangian_nn_init -;11 lagrangian_nn_fit -;12 lagrangian_nn_fit_vjp -;13 lagrangian_nn_predict -;14 lagrangian_nn_predict_vjp -"


def _run[E: CdeColumn](mut col: E, operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    if operation == 1 or operation == 3:
        mech_integrate(col, a, q, f, operation == 3, result)
    elif operation == 2 or operation == 4:
        mech_integrate_back(col, a, q, f, operation == 4, result)
    elif operation == 5 or operation == 10:
        network_first(col, q, operation == 10, result)
    elif operation == 6:
        network_fit[False, False](col, a, q, f, result)
    elif operation == 7:
        network_fit[False, True](col, a, q, f, result)
    elif operation == 8 or operation == 9:
        network_answers[False](col, a, q, f, operation == 9, result)
    elif operation == 11:
        network_fit[True, False](col, a, q, f, result)
    elif operation == 12:
        network_fit[True, True](col, a, q, f, result)
    elif operation == 13 or operation == 14:
        network_answers[True](col, a, q, f, operation == 14, result)
    else:
        raise Error("RuntimeError: mojolearn mechanics entry: unknown operation " + String(operation))


def mech_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                     sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.mechanics.functions.v1" (module note)."""
    try:
        if na != MECH_FN_ADDRESSES or np != MECH_FN_INTS or nf != MECH_FN_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn mechanics entry: the request layout differs")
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
