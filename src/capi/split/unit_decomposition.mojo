# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DECOMPOSITION FAMILY UNIT of the split C library (lane split-build, 2026-12-08; core/split_unit.mojo; the form
of capi/split/unit_neural.mojo): Pls, Decomposition, XDecomp, Manifold, Cholesky, Tsne (fam2e: the kind rule, the kind
word of Decomposition and XDecomp, the route words), and the decomposition (f3b) and manifold / estimator forms (f7)
function tables. core/member_route_resolve.mojo's and core/function_route_rows.mojo's statements for them.
Exports `mjunit_decomposition_v1` only.

CUT ON 2026-12-28 (lane w981; its host compile took 270 s). The function tables whose entries no member reads are
three units of their own: linalg, linalg.tridiag, linalg.eig, linalg.matrix, linalg.structured and sparse.direct
(capi/split/unit_linalgfn.mojo, with the matrix function and sparse product seams other units ask), scipy.interpolate
(capi/split/unit_interpolate.mojo) and the graph functions (capi/split/unit_graphfn.mojo, which asks this unit for the
UMAP operations entry once per function plan: decomposition/seam_umap_ops.mojo, answered below). This unit keeps what
the members and their own functions instantiate."""
from core.native_descriptor_abi import NativeDescriptorError
from core.abi.abi_core import MemberPlan
from core.member_families import member_family_name
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_REFUSAL, SPLIT_OP_ROUTE, SPLIT_OP_NEW_KIND, SPLIT_OP_WORDS, SPLIT_OP_FN_ROUTE,
    split_int, split_unit_hello, split_put_text, split_put_plan, split_put_result,
    split_unit_fail, split_table_at, split_not_here,
)
from core.split_unit_names import SPLIT_UNIT_DECOMPOSITION
# lanes w1110c to w1110e: the derivative rules of this unit's functions that are not linalg's and of its classes are answered here
# (core/split_unit.mojo SPLIT_OP_RULE); those of the linalg functions of this unit's table by the unit linalgfn (capi/split/front/
# autograd/rule_rows.mojo `_beside`), so that an edit of a linalg rule rebuilds one library
from core.split_unit import SPLIT_OP_RULE
from autograd.rule_door import rule_ask_at, rule_made_at
from decomposition.rule_rows_components import rule_rows_components
from decomposition.rule_rows_logdet import rule_rows_logdet
from decomposition.rule_rows_maps import rule_rows_maps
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
from decomposition.function_rows_f3b import fn_f3b_route_serves, fn_f3b_route
from decomposition.function_rows_f7 import fn_f7_route_serves, fn_f7_route
# the front's calls into this unit (lane split-seams-b: core/seam_ids_b.mojo), answered with the direct calls the
# single library's seam modules make
from core.split_unit import SPLIT_OP_SEAM
from decomposition.archive_unit_decomposition import archive_unit_decomposition_answer
from decomposition.member_admit_decomposition import member_admit_decomposition_answer
# another family's coarse use of this unit's PCA ops table (lane untangle-classical: decomposition/seam_pca_ops.mojo, ids
# core/seam_ids_decomp.mojo)
from decomposition.pca_ops_unit import pca_ops_unit_answer
# lane w981: the graph functions' unit's use of this unit's UMAP operations entry (decomposition/seam_umap_ops.mojo)
from decomposition.umap_ops_unit import umap_ops_unit_answer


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
    # (lane w981: the matrix function and sparse product seams, 613 and 617, are the linalgfn unit's: two compares
    # fewer for every seam below)
    if seam == SEAM_SCHEMA_HOOK:  # once per hooked param of a construction (PCA, the XDecomp and manifold classes)
        split_hooks_answer(aa, na, pp, np)  # this unit's param hooks (generated: core/split_hooks_decomposition.mojo)
        return
    # lane w981: once per function of the graph table per process, after every per-call and per-construction seam
    if umap_ops_unit_answer(seam, pp, np, result):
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
    if fn_f3b_route_serves(table[]):
        split_put_function_route(route_at, fn_f3b_route(table[]))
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
    if operation == SPLIT_OP_RULE:
        # (autograd/rule_door.mojo; ints [the question], addresses [the asker's RuleAsk, its RuleMade])
        var made = rule_made_at(split_int(aa, na, 1))
        var handled = rule_rows_logdet(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        if not handled:  # lane w1110e: the decompositions' classes
            handled = rule_rows_components(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        if not handled:  # lane w1249: the embeddings of a fit's own rows
            handled = rule_rows_maps(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        split_put_result(result, 1 if handled else 0)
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
