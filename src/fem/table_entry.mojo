# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ENTRY OF mojolearn.fem (lanes w1234, 2026-12-31, and S12, 2027-01-01): the table "mojolearn.fem.functions.v2", one entry on every column
(fem/function_rows_fem.mojo routes it; core/schema/functions/fem.json and fem_forms.json describe the public functions over it).

THE OPERATIONS 0 to 13 are the mesh's and the named forms' (fem/fem_entry.mojo; 4 refine: fem/refine.mojo); from 14 on those of a form given as programs:
14 assemble_residual, 15 assemble_jacobian, 16 residual_jvp, 17 residual_vjp (fem/form_entry.mojo), 18 solve, 19 solve_vjp (fem/solve.mojo), 20
estimate_error, 21 mark_cells (fem/estimate.mojo), 22 evaluate, 23 evaluate_vjp (fem/evaluate.mojo), 24 read_mesh, 25 write_mesh (fem/mesh_file.mojo), 26
estimate_error_vjp (fem/estimate_back.mojo), 27 points_vjp (fem/points_back.mojo).

THE REQUEST (descriptor; every word borrowed for the call) is one layout for all of them; fem/fem_entry.mojo states the first fifteen
addresses, 166 ints and what a named form reads of them. Behind them:
  addresses: 15 u, 16 fields, 17 geometry, 18 v, 19 spaces (int64), 20 x_cells, 21 marked, 22 x, 23 a path's bytes
  ints: of array k >= 15 its dtype word at 170 + 10 (k - 15), its rank and its extents behind it; 270 boundary_program, 271 interior_program,
    272 preconditioner_program (handles; 0: none), 273 element (1: 'DG'), 274 fields_on (0: None, 1 cells, 2 nodes), 275 linear_solver, 276
    preconditioner, 277 maxiter, 278 linear_maxiter, 279 method, 280 the path's bytes, 281 the file's format, 282 edge (1: 'newest')
  floats: 0 rtol, 1 atol, 2 xtol, 3 linear_rtol, 4 theta
  of mark_cells int 279 is 1 where return_margin asks for the margin; of points_vjp address 21 is cut_edges
  int 165, dtype, says the word of the numbers of 14 to 20, 22, 23, 26 and 27 too, the ways back among them
THE RESULT: a RESULT the operation mints. CARE: once per call. No state: a second binary compiling this file holds nothing."""
from core.fn_entry_kit import FnIntPtr
from core.fn_f5_shared import F5FloatPtr
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from fem.estimate import estimate_error, mark_cells
from fem.estimate_back import estimate_error_vjp
from fem.evaluate import evaluate, evaluate_vjp
from fem.fem_entry import _Q_DTYPE, fem_named_call
from fem.form_entry import assemble_jacobian, assemble_residual, residual_jvp, residual_vjp
from fem.mesh_file import read_mesh, write_mesh
from fem.points_back import points_vjp
from fem.refine import refine
from fem.solve import solve, solve_vjp
from optimize.stepper_call import STEPPER_FLOAT64

comptime FEM_FN_ABI = "mojolearn.fem.functions.v2"
comptime FEM_FN_OPERATION_COUNT = 28
comptime FEM_FN_OPERATIONS = "0 create_interval -;1 create_rectangle -;2 create_box -;3 create_mesh -;4 refine -;5 function_space -;6 locate_dofs -;7 quadrature -;8 tabulate -;9 assemble_matrix -;10 assemble_vector -;11 assemble_operator -;12 assemble_vjp -;13 dirichlet_bc -;14 assemble_residual -;15 assemble_jacobian -;16 residual_jvp -;17 residual_vjp -;18 solve -;19 solve_vjp -;20 estimate_error -;21 mark_cells -;22 evaluate -;23 evaluate_vjp -;24 read_mesh -;25 write_mesh -;26 estimate_error_vjp -;27 points_vjp -"  # (the operations as text: tools/ops/check_hand_numbers.py)
comptime FEM_FN_ADDRESSES = 24
comptime FEM_FN_INTS = 283
comptime FEM_FN_FLOATS = 5

comptime _REFINE = 4
comptime _NAMED = 14  # the operations below it are fem/fem_entry.mojo's, but refine


def _answered(operation: Int, a: FnIntPtr, q: FnIntPtr, f: F5FloatPtr) raises -> Int:
    """The RESULT of an operation."""
    if operation == _REFINE:
        return refine(a, q)
    if operation < _NAMED:
        return fem_named_call(operation, a, q)
    if operation == 21:
        return mark_cells(a, q, f)
    if operation == 24:
        return read_mesh(a, q)
    if operation == 25:
        return write_mesh(a, q)
    if q[unsafe_offset=_Q_DTYPE] == STEPPER_FLOAT64:
        return _with_dtype[DType.uint64](operation, a, q, f)
    return _with_dtype[DType.float32](operation, a, q, f)


def _with_dtype[W: DType](operation: Int, a: FnIntPtr, q: FnIntPtr, f: F5FloatPtr) raises -> Int:
    """An operation of a form given as programs whose numbers are of the word W (fem/run.mojo)."""
    if operation == 14:
        return assemble_residual[W](a, q)
    if operation == 15:
        return assemble_jacobian[W](a, q)
    if operation == 16:
        return residual_jvp[W](a, q)
    if operation == 17:
        return residual_vjp[W](a, q)
    if operation == 18:
        return solve[W](a, q, f)
    if operation == 19:
        return solve_vjp[W](a, q, f)
    if operation == 20:
        return estimate_error[W](a, q)
    if operation == 22:
        return evaluate[W](a, q)
    if operation == 26:
        return estimate_error_vjp[W](a, q)
    if operation == 27:
        return points_vjp[W](a, q)
    return evaluate_vjp[W](a, q)


def fem_fn_entry_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                    sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.fem.functions.v2" (module note)."""
    try:
        if na != FEM_FN_ADDRESSES or np != FEM_FN_INTS or nf != FEM_FN_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn.fem entry: the request layout differs")
        if operation < 0 or operation >= FEM_FN_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn.fem entry: unknown operation " + String(operation))
        var handle = _answered(operation, FnIntPtr(unsafe_from_address=aa), FnIntPtr(unsafe_from_address=pp), F5FloatPtr(unsafe_from_address=ff))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = handle
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
