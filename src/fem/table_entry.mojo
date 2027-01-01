# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ENTRY OF mojolearn.fem (lanes w1234, 2026-12-31, and S12, 2027-01-01): the table "mojolearn.fem.functions.v2", one entry on every column
(fem/function_rows_fem.mojo routes it; core/schema/functions/fem.json and fem_forms.json describe the public functions over it).

THE OPERATIONS 0 to 13 are the mesh's and the named forms' (fem/fem_entry.mojo); from 14 on those of a form given as programs:
14 assemble_residual, 15 assemble_jacobian, 16 residual_jvp, 17 residual_vjp (fem/form_entry.mojo), 18 solve, 19 solve_vjp (fem/solve.mojo), 20 estimate_error,
21 mark_cells (fem/estimate.mojo).

THE REQUEST (descriptor; every word borrowed for the call) is one layout for all of them; fem/fem_entry.mojo states the first fifteen
addresses, 165 ints and what a named form reads of them. Behind them:
  addresses: 15 u, 16 fields, 17 geometry, 18 v, 19 spaces (int64), 20 the cells of points, or the parents of cells, 21 the cells of another mesh,
    22 the points of another mesh, 23 a path's bytes
  ints: of array k >= 15 its dtype word at 170 + 10 (k - 15), its rank and its extents behind it; 270 boundary_program, 271 interior_program,
    272 preconditioner_program (handles; 0: none), 273 element (1: 'DG'), 274 fields_on (0: None, 1 cells, 2 nodes), 275 linear_solver, 276
    preconditioner, 277 maxiter, 278 linear_maxiter, 279 method, 280 the path's bytes, 281 the file's format, 282 edge
  floats: 0 rtol, 1 atol, 2 xtol, 3 linear_rtol, 4 theta
THE RESULT: a RESULT the operation mints. CARE: once per call. No state: a second binary compiling this file holds nothing."""
from core.fn_entry_kit import FnIntPtr
from core.fn_f5_shared import F5FloatPtr
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from fem.estimate import estimate_error, mark_cells
from fem.fem_entry import fem_named_call
from fem.form_entry import assemble_jacobian, assemble_residual, residual_jvp, residual_vjp
from fem.solve import solve, solve_vjp

comptime FEM_FN_ABI = "mojolearn.fem.functions.v2"
comptime FEM_FN_OPERATION_COUNT = 22
comptime FEM_FN_OPERATIONS = "0 create_interval -;1 create_rectangle -;2 create_box -;3 create_mesh -;4 refine -;5 function_space -;6 locate_dofs -;7 quadrature -;8 tabulate -;9 assemble_matrix -;10 assemble_vector -;11 assemble_operator -;12 assemble_vjp -;13 dirichlet_bc -;14 assemble_residual -;15 assemble_jacobian -;16 residual_jvp -;17 residual_vjp -;18 solve -;19 solve_vjp -;20 estimate_error -;21 mark_cells -"  # (the operations as text: tools/ops/check_hand_numbers.py)
comptime FEM_FN_ADDRESSES = 24
comptime FEM_FN_INTS = 283
comptime FEM_FN_FLOATS = 5

comptime _NAMED = 14  # the operations of fem/fem_entry.mojo


def fem_fn_entry_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                    sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.fem.functions.v2" (module note)."""
    try:
        if na != FEM_FN_ADDRESSES or np != FEM_FN_INTS or nf != FEM_FN_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn.fem entry: the request layout differs")
        if operation < 0 or operation >= FEM_FN_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn.fem entry: unknown operation " + String(operation))
        var a = FnIntPtr(unsafe_from_address=aa)
        var q = FnIntPtr(unsafe_from_address=pp)
        var handle: Int
        if operation < _NAMED:
            handle = fem_named_call(operation, a, q)
        elif operation == 14:
            handle = assemble_residual(a, q)
        elif operation == 15:
            handle = assemble_jacobian(a, q)
        elif operation == 16:
            handle = residual_jvp(a, q)
        elif operation == 17:
            handle = residual_vjp(a, q)
        elif operation == 18:
            handle = solve(a, q, F5FloatPtr(unsafe_from_address=ff))
        elif operation == 19:
            handle = solve_vjp(a, q, F5FloatPtr(unsafe_from_address=ff))
        elif operation == 20:
            handle = estimate_error(a, q)
        else:
            handle = mark_cells(a, q, F5FloatPtr(unsafe_from_address=ff))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = handle
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
