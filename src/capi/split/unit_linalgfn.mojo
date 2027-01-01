# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LINEAR ALGEBRA FUNCTION UNIT of the split C library (lane w981, 2026-12-28: cut out of the decomposition unit,
whose host compile took 270 s; core/split_unit.mojo): the function tables of linalg (f3a), linalg.tridiag, linalg.eig,
linalg.matrix and linalg.structured, and sparse.direct, with core/function_route_rows.mojo's statements for them, and
the three calls other units make into this code: one operation of the linalg.matrix entry for
sparse.linalg.funm_multiply_krylov (SEAM_MATRIX_FN, decomposition/seam_matrix_fn.mojo), the product of two sparse
matrices for utils.extmath.safe_sparse_dot (SEAM_SPARSE_PRODUCT, decomposition/seam_sparse_product.mojo) and the entry
of the shift-invert operator for sparse.linalg.eigsh and eigs, over the sparse LU that sparse.direct's splu has
(SEAM_SPARSE_SHIFT, decomposition/seam_sparse_shift.mojo), and the entry of a sparse matrix factored again and again in one
structure for the implicit steps of the stiff unit (SEAM_ITERATION_FACTOR, decomposition/seam_iteration_factor.mojo). No member
family. Exports `mjunit_linalgfn_v1` only.

WHY A UNIT. What a root's compile costs is the code its entries instantiate, not the files it reads
(docs/build/HOT_GROUPS.md section 17). The decomposition unit instantiated these six entries (gemm/linalg_fn_entry.mojo,
decomposition/matrix_fn_entry.mojo, structured_fn_entry.mojo, sparse_direct_fn_entry.mojo, tridiag_fn_entry.mojo,
eig_general_fn_entry.mojo) beside the members of PCA, PLS, UMAP and t-SNE; no member row and no other function row of
that unit imports one of them, so neither unit instantiates what the other does, and an edit of a member rebuilds no
linear algebra function (and the reverse). The x_decomp solvers both use stay in the linalg stack unit, asked once per
function plan (x_decomp/seam_linalg.mojo), as before.

WHAT A CALL PAYS. Nothing new: a function's route is asked of this unit once per function per process (its plan), as
it was asked of the decomposition unit; the two seams are the calls they were, of another unit."""
from core.native_descriptor_abi import NativeDescriptorError
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_FN_ROUTE, SPLIT_OP_SEAM, split_int, split_unit_hello, split_put_result,
    split_unit_fail, split_table_at, split_not_here, split_code_of,
)
from core.split_unit_names import SPLIT_UNIT_LINALGFN
# lane w1110: the derivative rules of the linalg functions live with them (decomposition/rule_rows_linalg.mojo) and are
# answered here, for the linalg functions of the decomposition unit's table too (core/split_unit.mojo SPLIT_OP_RULE;
# capi/split/front/autograd/rule_rows.mojo `_beside`): an edit of one rebuilds this unit alone. (The rules of sparse.linalg's
# functions whose tables this unit holds: the unit spectral.)
from core.split_unit import SPLIT_OP_RULE
from autograd.rule_door import rule_ask_at, rule_made_at
from decomposition.rule_rows_linalg import rule_rows_linalg
# this unit's functions' packed layout and params rows (core/function_schema_rows_linalgfn.mojo, generated), answered
# twice per function per process (its plan's build)
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.member_schema_seam import schema_rows_put
from core.function_schema_rows_linalgfn import function_schema_rows_linalgfn
from core.split_unit_fn import split_put_function_route
from decomposition.function_rows_f3a import fn_f3a_route_serves, fn_f3a_route
from decomposition.function_rows_tridiag import fn_tridiag_route_serves, fn_tridiag_route  # lane w530-t8
from decomposition.function_rows_eig_general import fn_eig_general_route_serves, fn_eig_general_route  # lane w729
from decomposition.function_rows_linalg_matrix import fn_linalg_matrix_route_serves, fn_linalg_matrix_route  # lane w746
from decomposition.function_rows_sparse_direct import fn_sparse_direct_route_serves, fn_sparse_direct_route  # lane w786
# lane w811: one operation of this unit's linalg.matrix entry for sparse.linalg.funm_multiply_krylov's named function of
# its projected matrix (seam 613, decomposition/seam_matrix_fn.mojo)
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_call_output import NativeCallOutput
from core.native_descriptor_call import native_descriptor_call_spans
from core.seam_ids_u3 import SEAM_ITERATION_FACTOR, SEAM_MATRIX_FN, SEAM_SPARSE_PRODUCT, SEAM_SPARSE_SHIFT
from decomposition.iteration_factor_run import iteration_factor_v1  # lane S11 (seam 627, decomposition/seam_iteration_factor.mojo)
from decomposition.matrix_fn_entry import linalg_matrix_fn_v1
from decomposition.sparse_shift_run import sparse_shift_v1  # lane w990 (seam 619, decomposition/seam_sparse_shift.mojo)
from decomposition.sparse_product_run import sparse_product_result  # lane w818 (seam 617,decomposition/seam_sparse_product.mojo)


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    """One call of the front or another unit (core/split_unit.mojo SPLIT_OP_SEAM): the seam id, then its words and
    addresses. The statements the decomposition unit's root held for these seams, in their order."""
    var seam = split_int(pp, np, 0)
    # lane w811 (id 613; core/seam_ids_u3.mojo's layout): once per restart cycle of a funm_multiply_krylov call, on this
    # library's column
    if seam == SEAM_MATRIX_FN:
        var output = NativeCallOutput()
        var answer = 0
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            answer = native_descriptor_call_spans(linalg_matrix_fn_v1[False], split_int(pp, np, 1),
                split_int(aa, na, 0), split_int(pp, np, 2), split_int(aa, na, 1), split_int(pp, np, 3),
                split_int(aa, na, 2), split_int(pp, np, 4), output)
        else:
            answer = native_descriptor_call_spans(linalg_matrix_fn_v1[True], split_int(pp, np, 1),
                split_int(aa, na, 0), split_int(pp, np, 2), split_int(aa, na, 1), split_int(pp, np, 3),
                split_int(aa, na, 2), split_int(pp, np, 4), output)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 3))[] = answer
        return
    if seam == SEAM_SPARSE_PRODUCT:  # lane w818: once per safe_sparse_dot call of two sparse operands
        var product = 0
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            product = sparse_product_result[False](split_int(aa, na, 0), split_int(pp, np, 1), split_int(aa, na, 1),
                split_int(pp, np, 2), split_int(pp, np, 3), split_int(pp, np, 4), split_int(pp, np, 5))
        else:
            product = sparse_product_result[True](split_int(aa, na, 0), split_int(pp, np, 1), split_int(aa, na, 1),
                split_int(pp, np, 2), split_int(pp, np, 3), split_int(pp, np, 4), split_int(pp, np, 5))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 2))[] = product
        return
    if seam == SEAM_SPARSE_SHIFT:  # lane w990: once per eigsh or eigs call that iterates on a sparse factorization
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = split_code_of(
                sparse_shift_v1[False])
        else:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = split_code_of(
                sparse_shift_v1[True])
        return
    if seam == SEAM_ITERATION_FACTOR:  # lane S11: once per integration of a sparse stiff equation
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = split_code_of(
                iteration_factor_v1[False])
        else:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = split_code_of(
                iteration_factor_v1[True])
        return
    if seam == SEAM_FUNCTION_SCHEMA_ROWS:  # last: twice per function per process (its plan's build)
        schema_rows_put(function_schema_rows_linalgfn(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
        return
    raise split_not_here("linalgfn", "seam " + String(seam))


def _function_route(table_at: Int, route_at: Int) raises:
    var table = split_table_at(table_at)
    if fn_f3a_route_serves(table[]):
        split_put_function_route(route_at, fn_f3a_route(table[]))
    elif fn_tridiag_route_serves(table[]):
        split_put_function_route(route_at, fn_tridiag_route(table[]))
    elif fn_eig_general_route_serves(table[]):
        split_put_function_route(route_at, fn_eig_general_route(table[]))
    elif fn_linalg_matrix_route_serves(table[]):
        split_put_function_route(route_at, fn_linalg_matrix_route(table[]))
    elif fn_sparse_direct_route_serves(table[]):
        split_put_function_route(route_at, fn_sparse_direct_route(table[]))
    else:
        raise split_not_here("linalgfn", "the function entry table '" + table[] + "'")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # first (per call of another unit), before HELLO and FN_ROUTE
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_LINALGFN, aa, na)
    elif operation == SPLIT_OP_FN_ROUTE:
        _function_route(split_int(aa, na, 0), split_int(aa, na, 1))
        split_put_result(result, 1)
    elif operation == SPLIT_OP_RULE:
        # lane w1110: a question about the derivative rule of a linalg function this unit holds (autograd/rule_door.mojo;
        # ints [the question], addresses [the asker's RuleAsk, its RuleMade]): the family's own rows answer it
        var made = rule_made_at(split_int(aa, na, 1))
        var handled = rule_rows_linalg(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        split_put_result(result, 1 if handled else 0)
    else:
        raise split_not_here("linalgfn", "operation " + String(operation) + " (it holds no member family)")


# the experiment-define refusals of this unit's families (the front root asserts all): the decomposition unit's
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_decomposition import DECOMPOSITION_GUARDS_OK
from core.experiment_guards_linear import LINEAR_GUARDS_OK


@export
def mjunit_linalgfn_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                       context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert DECOMPOSITION_GUARDS_OK, "invalid integrated experiment configuration (decomposition guards)"
    comptime assert LINEAR_GUARDS_OK, "invalid integrated experiment configuration (linear guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
