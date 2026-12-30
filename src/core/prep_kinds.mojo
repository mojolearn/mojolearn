# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PREP AND SELECT KIND WORDS (lane split-seams-b, 2026-12-08): the kind numbers of the Prep (family 35) and Select
(family 36) members, moved here unchanged from x_prep/prep_member.mojo and x_prep/select_member.mojo so that the front's
admission (core/prep_admit.mojo) names them without compiling either member (a split build keeps both members in the
prepsel unit). The two members import them back: every existing importer of `core.prep_member` / `core.select_member`
names them as before. Words only: no code, nothing per call."""

comptime PREP_KIND_ROBUST = 0
comptime PREP_KIND_MAXABS = 1
comptime PREP_KIND_BINARIZER = 2
comptime PREP_KIND_NORMALIZER = 3
comptime PREP_KIND_POLYNOMIAL = 4
comptime PREP_KIND_QUANTILE = 5
comptime PREP_KIND_POWER = 6
comptime PREP_KIND_IMPUTER = 7
comptime PREP_KIND_KBINS = 8
comptime PREP_KIND_SPLINE = 9
comptime PREP_KIND_ORDINAL = 10
comptime PREP_KIND_ONEHOT = 11
#: TargetEncoder
comptime PREP_KIND_TARGET = 12
#: Log1pTransformer / ArcsinhTransformer
comptime PREP_KIND_SC_POINTWISE = 13
#: TotalCountNormalizer
comptime PREP_KIND_SC_ROWTOTAL = 14
comptime PREP_KIND_SC_SCALE = 15
comptime PREP_KIND_SC_REGRESS = 16
comptime PREP_KIND_SC_HVG = 17
comptime PREP_KIND_LABEL = 18
comptime PREP_KIND_SCRUBLET = 19

comptime SELECT_KIND_VARIANCE = 0
comptime SELECT_KIND_KBEST = 1
# lane w550-a2: the univariate selectors on SelectKBest's body (x_prep/select_member.mojo; their rule is word 8, the
# mode, x_prep/select_rule.mojo SELECT_MODE_*): SelectPercentile, SelectFpr, SelectFdr, SelectFwe and
# GenericUnivariateSelect, kinds 1 .. 6 all univariate (`select_kind_univariate`)
comptime SELECT_KIND_PERCENTILE = 2
comptime SELECT_KIND_FPR = 3
comptime SELECT_KIND_FDR = 4
comptime SELECT_KIND_FWE = 5
comptime SELECT_KIND_GENERIC = 6


@always_inline
def select_kind_univariate(kind: Int) -> Bool:
    """SelectKBest and the five univariate selectors on its body (kinds 1 .. 6)."""
    return kind >= SELECT_KIND_KBEST and kind <= SELECT_KIND_GENERIC

# SimpleImputer's strategy words (`ImputerFit.strategy`), moved unchanged from x_prep/prep_encode_imputer_run.mojo (audit
# layer-ens, 2026-12-10) so model_selection/meta_admit_select.mojo (the IterativeImputer admission) names them without
# importing the imputer's run; every importer names them here
comptime IMP_MEAN = 0
comptime IMP_MEDIAN = 1
comptime IMP_MOST_FREQUENT = 2
comptime IMP_CONSTANT = 3
