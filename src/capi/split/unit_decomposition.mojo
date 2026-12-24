# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DECOMPOSITION FAMILY UNIT of the split C library (lane split-build, 2026-12-08; core/split_unit.mojo; the form
of capi/split/unit_neural.mojo): Pls, Decomposition, XDecomp, Manifold, Cholesky, Tsne (fam2e: the kind rule, the kind
word of Decomposition and XDecomp, the route words), and the linalg, fft / decomposition and graph / manifold function
tables (f3a, f3b, f7), linalg.tridiag (lane w530-t8), linalg.eig (lane w729), linalg.matrix and linalg.structured (lane
w746), sparse.direct (lane w786) and interpolate (lane w764). core/member_route_resolve.mojo's and core/function_route_rows.mojo's statements for them.
Exports `mjunit_decomposition_v1` only."""
from core.native_descriptor_abi import NativeDescriptorError
from core.member_abi import MemberPlan
from core.member_families import member_family_name
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_REFUSAL, SPLIT_OP_ROUTE, SPLIT_OP_NEW_KIND, SPLIT_OP_WORDS, SPLIT_OP_FN_ROUTE,
    split_int, split_unit_hello, split_put_text, split_put_plan, split_put_result,
    split_unit_fail, split_table_at, split_not_here,
)
from core.split_unit_names import SPLIT_UNIT_DECOMPOSITION
# wave 55 (lane w55-schema-tables' seam, wired by lane w55-layers): this unit's estimators' packed schema rows
# (core/member_schema_rows_decomposition.mojo, generated), answered to SEAM_SCHEMA_ROWS once per estimator per asking binary
from core.member_schema_seam import SEAM_SCHEMA_ROWS, schema_rows_put
from core.member_schema_rows_decomposition import schema_rows_decomposition
# wave 55 (lane w55-fn-verify-tables' seam, wired by lane w55-layers): this unit's functions' packed layout and params
# rows (core/function_schema_rows_decomposition.mojo, generated), answered twice per function per process (its plan's build)
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.function_schema_rows_decomposition import function_schema_rows_decomposition
# lane w55-layers: this unit's schema hooks (tools/ops/capi_units.json hook_modules: x_decomp.decomposition_schema,
# x_decomp.xdecomp_schema, umap.manifold_schema), which the front and every other unit compiled directly;
# core/split_hooks_decomposition.mojo is generated into the split stage
from core.split_unit import SEAM_SCHEMA_HOOK
from core.split_hooks_decomposition import split_hooks_answer
from core.split_unit_fn import split_put_function_route
from decomposition.member_route_rows_fam2e import (
    fam2e_route_serves, fam2e_route_refusal, fam2e_route_kind, fam2e_route_needs_kind, fam2e_route_words,
)
from decomposition.function_rows_f3a import fn_f3a_route_serves, fn_f3a_route
from decomposition.function_rows_f3b import fn_f3b_route_serves, fn_f3b_route
from decomposition.function_rows_f7 import fn_f7_route_serves, fn_f7_route
from decomposition.function_rows_tridiag import fn_tridiag_route_serves, fn_tridiag_route  # lane w530-t8
from decomposition.function_rows_eig_general import fn_eig_general_route_serves, fn_eig_general_route  # lane w729
from decomposition.function_rows_linalg_matrix import fn_linalg_matrix_route_serves, fn_linalg_matrix_route  # lane w746
from decomposition.function_rows_sparse_direct import fn_sparse_direct_route_serves, fn_sparse_direct_route  # lane w786
from interpolate.function_rows_interpolate import fn_interpolate_route_serves, fn_interpolate_route  # lane w764
# the front's calls into this unit (lane split-seams-b: core/seam_ids_b.mojo), answered with the direct calls the
# single library's seam modules make
from core.split_unit import SPLIT_OP_SEAM
from decomposition.archive_unit_decomposition import archive_unit_decomposition_answer
from decomposition.member_admit_decomposition import member_admit_decomposition_answer
# another family's coarse use of this unit's PCA ops table (lane untangle-classical: decomposition/seam_pca_ops.mojo, ids
# core/seam_ids_decomp.mojo)
from decomposition.pca_ops_unit import pca_ops_unit_answer
# lane w811: one operation of this unit's linalg.matrix entry for sparse.linalg.funm_multiply_krylov's named function of
# its projected matrix (seam 613, decomposition/seam_matrix_fn.mojo)
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_call_output import NativeCallOutput
from core.native_descriptor_call import native_descriptor_call_spans
from core.seam_ids_u3 import SEAM_MATRIX_FN, SEAM_SPARSE_PRODUCT
from decomposition.matrix_fn_entry import linalg_matrix_fn_v1
from decomposition.sparse_product_run import sparse_product_result  # lane w818 (seam 614, decomposition/seam_sparse_product.mojo)


def _seam(aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    """One front call (core/split_unit.mojo SPLIT_OP_SEAM): the seam id, then its words and addresses; each family
    module answers its own seams (`*_answer`: True when the seam is its)."""
    var seam = split_int(pp, np, 0)
    # audit2-seams (2026-12-09): the per-public-call admission (62-65, 68) first, then the PCA ops tables (per route)
    # and the archive (per save / load)
    if member_admit_decomposition_answer(seam, aa, na, pp, np):
        return
    if pca_ops_unit_answer(seam, pp, np, result):
        return
    if archive_unit_decomposition_answer(seam, aa, na, pp, np):
        return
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
    if seam == SEAM_SCHEMA_HOOK:  # once per hooked param of a construction (PCA, the XDecomp and manifold classes)
        split_hooks_answer(aa, na, pp, np)  # this unit's param hooks (generated: core/split_hooks_decomposition.mojo)
        return
    if seam == SEAM_SCHEMA_ROWS:  # last: once per estimator per binary, after every per-call seam
        schema_rows_put(schema_rows_decomposition(split_int(pp, np, 1)), aa, na)
        return
    if seam == SEAM_FUNCTION_SCHEMA_ROWS:  # twice per function per process (its plan's build)
        schema_rows_put(function_schema_rows_decomposition(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
        return
    raise split_not_here("decomposition", "seam " + String(seam))


@always_inline
def _fam2e_kind(kind: Int) -> Int:
    """core/member_route_resolve.mojo `_fam2e_kind`: MEMBER_ROUTE_KIND_ANY (-2) is kind 0's route."""
    return 0 if kind == -2 else kind


def _function_route(table_at: Int, route_at: Int) raises:
    var table = split_table_at(table_at)
    if fn_f3a_route_serves(table[]):
        split_put_function_route(route_at, fn_f3a_route(table[]))
    elif fn_f3b_route_serves(table[]):
        split_put_function_route(route_at, fn_f3b_route(table[]))
    elif fn_tridiag_route_serves(table[]):
        split_put_function_route(route_at, fn_tridiag_route(table[]))
    elif fn_eig_general_route_serves(table[]):
        split_put_function_route(route_at, fn_eig_general_route(table[]))
    elif fn_linalg_matrix_route_serves(table[]):
        split_put_function_route(route_at, fn_linalg_matrix_route(table[]))
    elif fn_sparse_direct_route_serves(table[]):
        split_put_function_route(route_at, fn_sparse_direct_route(table[]))
    elif fn_interpolate_route_serves(table[]):
        split_put_function_route(route_at, fn_interpolate_route(table[]))
    elif fn_f7_route_serves(table[]):
        split_put_function_route(route_at, fn_f7_route(table[]))
    else:
        raise split_not_here("decomposition", "the function entry table '" + table[] + "'")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # audit2-seams: first (per public call), before VERIFY, HELLO and FN_ROUTE
        _seam(aa, na, pp, np, result)
        return
    if operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_DECOMPOSITION, aa, na)
        return
    if operation == SPLIT_OP_FN_ROUTE:
        _function_route(split_int(aa, na, 0), split_int(aa, na, 1))
        split_put_result(result, 1)
        return
    var family = split_int(pp, np, 0)
    if not fam2e_route_serves(family):
        raise split_not_here("decomposition", "the " + member_family_name(family) + " member family")
    if operation == SPLIT_OP_REFUSAL:
        split_put_text(split_int(aa, na, 0), fam2e_route_refusal(family, _fam2e_kind(split_int(pp, np, 1)),
            split_int(pp, np, 2), split_int(pp, np, 3), split_int(pp, np, 4)))
    elif operation == SPLIT_OP_ROUTE:
        split_put_plan(split_int(aa, na, 0), fam2e_route_kind(family, _fam2e_kind(split_int(pp, np, 1)),
            split_int(pp, np, 2), split_int(pp, np, 3), split_int(pp, np, 4)))
    elif operation == SPLIT_OP_NEW_KIND:
        # core/member_route_resolve.mojo `member_route_new_kind`: NEW word 0 of a kind-dependent family
        var params = split_int(pp, np, 1)
        var kind = -1
        if fam2e_route_needs_kind(family) and params != 0 and split_int(pp, np, 2) >= 1:
            kind = Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=params)[])
        split_put_result(result, kind)
    elif operation == SPLIT_OP_WORDS:
        var words = MutPointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
        fam2e_route_words(family, split_int(pp, np, 1), words[])
    else:
        raise split_not_here("decomposition", "operation " + String(operation))


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_decomposition import DECOMPOSITION_GUARDS_OK
from core.experiment_guards_linear import LINEAR_GUARDS_OK


@export
def mjunit_decomposition_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                            context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert DECOMPOSITION_GUARDS_OK, "invalid integrated experiment configuration (decomposition guards)"
    comptime assert LINEAR_GUARDS_OK, "invalid integrated experiment configuration (linear guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
