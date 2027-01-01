# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ROWS WITH MISSING VALUES INSIDE A META-ESTIMATOR: which nested estimators take a NaN in X as their own fit alone does, and
the one finite test of a view's words. scikit-learn's meta-estimators test nothing of X themselves (a Pipeline hands X to
its first step, which imputes, scales or refuses), so a meta-estimator refuses a NaN only for a nested estimator that does.

Read by ensemble/ensemble_member.mojo `_prove_nested_finite` (once per public fit) and by
ensemble/meta_pipeline_run.mojo `_prove_step` (a step of a fit whose X was not finite). No state, no kernel."""
from cluster.xneighbors_kinds import XNEIGHBORS_KIND_IMPUTER
from core.admitted_refusals import META_NONFINITE, meta_nonfinite_member
from core.host_finite_scan import host_all_finite_f32
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.abi.abi_finite import MEMBER_X_NONFINITE
from core.abi.abi_core import MEMBER_X_UNTESTED, MemberMatrix, MemberPlan
from core.member_families import (
    MEMBER_FAMILY_ENSEMBLE, MEMBER_FAMILY_GBDT, MEMBER_FAMILY_PREP, MEMBER_FAMILY_SCALER, MEMBER_FAMILY_SELECT,
    MEMBER_FAMILY_XNEIGHBORS,
)
from core.member_families import MEMBER_FAMILY_EXTRA_TREES, MEMBER_FAMILY_FOREST, MEMBER_FAMILY_TREE  # lane w1101
from core.member_families import MEMBER_FAMILY_ISOLATION_FOREST  # lane w1101b
from ensemble.missing_side import FOREST_MISSING_ET, FOREST_MISSING_RF
from core.meta_words import META_ITERIMP
from core.prep_kinds import (
    PREP_KIND_IMPUTER, PREP_KIND_MAXABS, PREP_KIND_ORDINAL, PREP_KIND_POWER, PREP_KIND_QUANTILE, PREP_KIND_ROBUST,
    PREP_KIND_SC_POINTWISE, SELECT_KIND_VARIANCE,
)


@always_inline
def member_rows_finite(view: MemberMatrix) -> Bool:
    """Whether every word of a dense host float32 view is finite: one scan over the host's cores
    (core/host_finite_scan.mojo)."""
    return host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=view.data), view.rows * view.cols)


def member_rows_infinite(view: MemberMatrix) -> Bool:
    """Whether a dense host float32 view holds an infinity, for a check that takes a NaN and no infinity: one pass over the
    host's cores, of an X already found not finite."""
    var n = view.rows * view.cols
    var words = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=view.data)
    var tasks = max(host_predict_task_count_work(n, n), 1)
    var chunk = host_predict_chunk(n, tasks)
    var held = List[UInt8](length=tasks, fill=UInt8(0))

    def _look(task: Int) {mut held, imm words, imm n, imm chunk}:
        for i in range(task * chunk, min((task + 1) * chunk, n)):  # native input marshaling: this task's words
            var value = words[unsafe_offset=i]
            if value - value != 0.0 and value == value:
                held[task] = UInt8(1)
                return

    host_parallelize(_look, tasks)
    for t in range(tasks):  # small-loop(the tasks)
        if held[t] != UInt8(0):
            return True
    return False


def member_nonfinite_named(text: String, u: Int) raises:
    """The refusal of a non-finite X or y by an estimator nested in nested estimator `u` (core/admitted_refusals.mojo
    META_NONFINITE, whose index is a place in that one), raised again with `u`, the place its reader knows. Nothing for any
    other text. The refusal path only."""
    var found = meta_nonfinite_member(text)
    if found[0] >= 0:
        raise Error(String(META_NONFINITE) + String(u) + " " + found[1])


def member_tree_takes_missing(plan: MemberPlan) -> Bool:
    """Whether `plan` is a tree or a forest whose fit takes a NaN in X as a missing value (lane w1101): the forest
    member's rule (ensemble/forest_member_run.mojo `_takes_missing`) said of its plan words, word 0 the kind (4: a
    RandomTreesEmbedding, whose forest is the ExtraTrees layout's: it takes a NaN since lane w1101b) and word 1 the
    layout (0: the binned builder of RandomForest* and DecisionTree* with splitter='best'; else the random-threshold
    builder of ExtraTrees*, ExtraTree* and splitter='random'), by ensemble/missing_side.mojo FOREST_MISSING_*. A few
    compares."""
    if (plan.family != MEMBER_FAMILY_FOREST and plan.family != MEMBER_FAMILY_TREE
            and plan.family != MEMBER_FAMILY_EXTRA_TREES):
        return False
    if len(plan.params) < 2:
        return False
    if plan.params[0] == 4.0:
        return FOREST_MISSING_ET
    return FOREST_MISSING_ET if plan.params[1] != 0.0 else FOREST_MISSING_RF


@always_inline
def member_tree_untested(mut plan: MemberPlan):
    """A nested tree or forest that takes a NaN, in a fit whose X holds a NaN or an infinity: its fits are told that X
    is untested (MEMBER_X_UNTESTED), so the member makes the one test it owes (an infinity refused in the public
    words; a NaN read as a missing value) and keeps its missing sides (MEMBER_X_NONFINITE). Nothing for any other plan. A
    few compares, for such an X only."""
    if member_tree_takes_missing(plan):
        plan.fit_flags |= MEMBER_X_UNTESTED | MEMBER_X_NONFINITE


def member_takes_missing(plan: MemberPlan) -> Bool:
    """Whether the class of `plan` takes a NaN in X as a missing value (scikit-learn's `input_tags.allow_nan`, and a
    FunctionTransformer, which validates nothing), so its own fit alone makes no finite test of X: the scalers but
    Normalizer, the quantile and power transforms, the imputers and MissingIndicator, OrdinalEncoder (whose code of a NaN is
    a NaN), VarianceThreshold, the boosted trees and (lane w1101) the trees and forests whose builder has the
    missing-aware form (`member_tree_takes_missing`). A meta-estimator is asked by what it holds, not here, but an
    IterativeImputer. A few compares."""
    if plan.family == MEMBER_FAMILY_SCALER or plan.family == MEMBER_FAMILY_GBDT:
        return True
    if plan.family == MEMBER_FAMILY_ISOLATION_FOREST:
        # (lane w1101b) IsolationForest takes a NaN as a missing value (isolation_forest/impl/missing_word.mojo); its
        # image tests the rows it reads and refuses an infinity itself, on both columns
        return True
    if member_tree_takes_missing(plan):
        return True
    if len(plan.params) == 0:
        return False
    var kind = Int(plan.params[0])
    if plan.family == MEMBER_FAMILY_PREP:
        return (kind == PREP_KIND_IMPUTER or kind == PREP_KIND_ROBUST or kind == PREP_KIND_MAXABS or kind == PREP_KIND_QUANTILE
                or kind == PREP_KIND_POWER or kind == PREP_KIND_ORDINAL or kind == PREP_KIND_SC_POINTWISE)
    if plan.family == MEMBER_FAMILY_SELECT:
        return kind == SELECT_KIND_VARIANCE
    if plan.family == MEMBER_FAMILY_XNEIGHBORS:
        return kind == XNEIGHBORS_KIND_IMPUTER
    return plan.family == MEMBER_FAMILY_ENSEMBLE and kind == META_ITERIMP
