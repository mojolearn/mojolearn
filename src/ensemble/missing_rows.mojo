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
from core.member_abi import MemberMatrix, MemberPlan
from core.member_families import (
    MEMBER_FAMILY_ENSEMBLE, MEMBER_FAMILY_GBDT, MEMBER_FAMILY_PREP, MEMBER_FAMILY_SCALER, MEMBER_FAMILY_SELECT,
    MEMBER_FAMILY_XNEIGHBORS,
)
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


def member_nonfinite_named(text: String, u: Int) raises:
    """The refusal of a non-finite X or y by an estimator nested in nested estimator `u` (core/admitted_refusals.mojo
    META_NONFINITE, whose index is a place in that one), raised again with `u`, the place its reader knows. Nothing for any
    other text. The refusal path only."""
    var found = meta_nonfinite_member(text)
    if found[0] >= 0:
        raise Error(String(META_NONFINITE) + String(u) + " " + found[1])


def member_takes_missing(plan: MemberPlan) -> Bool:
    """Whether the class of `plan` takes a NaN in X as a missing value (scikit-learn's `input_tags.allow_nan`, and a
    FunctionTransformer, which validates nothing), so its own fit alone makes no finite test of X: the scalers but
    Normalizer, the quantile and power transforms, the imputers and MissingIndicator, OrdinalEncoder (whose code of a NaN is
    a NaN), VarianceThreshold and the boosted trees. A meta-estimator is asked by what it holds, not here, but an
    IterativeImputer. A few compares."""
    if plan.family == MEMBER_FAMILY_SCALER or plan.family == MEMBER_FAMILY_GBDT:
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
