# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SEAM IDS OF LANE seams (wave 3, 2026-12-10), in its range 640-679: the ids a unit answers under
core/split_unit.mojo SPLIT_OP_SEAM for another group's coarse use of its code (the last rule-b layering edges of
tools/ops/check_layering.py). Words only: no import, so each single form, its split form (capi/split/front/<same path>,
staged over it in a split build) and the answering unit root read the same words.

THE RULE (core/seam_ids_u3.mojo's): each seam is asked ONCE per public operation (a stats call, a score of one fold
side, an RFE fit, an IterativeImputer fit or transform); the loops (rows, rounds, features, steps) run inside the unit
that answers. Nothing here is called per row, per round, per feature or per step.
"""

# ---- core/seam_split.mojo `seam_split_resample_of_handle`: a `method=` SPLIT state read into the stats tests'
# resampling words (model_selection/split_member.mojo `split_resample_of_handle`), asked by the stats functions
# (x_prep/stats_entry.mojo `_resampling`) once per stats call with `method=`; answered by the unit holding SPLIT (meta,
# `split_member_answer`).
#: addresses [the caller's StResample (assigned), the caller's `who` String]; ints after the id [handle, allow_mc 0 / 1];
#: no answer word.
comptime SEAM_SPLIT_RESAMPLE = 640

# ---- core/seam_scorer.mojo `seam_msel_scorer_value`: one search scorer's value on one fold side
# (metrics/msel_scorer_value_run.mojo `msel_scorer_value`), asked by the search RUN (model_selection/msel_search_run.mojo)
# and the scorer function (model_selection/msel_scorer_call.mojo) once per scored side; answered by the metricsfn unit.
#: addresses [route (MetricRoute), cluster (EntryRef), label_words (List[String]), row (MselScorer), notices
#: (List[Float64], appended), the caller's Float64 (assigned the value)]; ints after the id [truth, response, count,
#: classes, cols, positive]; no answer word.
comptime SEAM_MSEL_SCORER_VALUE = 641

# ---- x_prep/seam_select_run.mojo `seam_rfe_fit_run`: one RFE fit's elimination rounds and final fit
# (x_prep/prep_select_run.mojo `rfe_fit_run`), asked by the META member's RFE kind (ensemble/ensemble_member.mojo
# `_fit_rfe`) once per RFE fit; answered by the prep unit.
#: addresses [the caller's RfeFitPlan, the caller's RfeFitResult (assigned)]; no ints after the id; no answer word.
comptime SEAM_PREP_RFE_FIT = 642

# ---- x_prep/seam_iterimp_run.mojo `seam_meta_iterimp_run`: one IterativeImputer FIT or TRANSFORM of the META
# member's ITERIMP kind (x_prep/meta_iterimp_run.mojo `meta_iterimp_fit` / `meta_iterimp_transform`), asked by the
# META member (ensemble/ensemble_member.mojo `_iterimp`) once per such fit or transform; answered by the prep unit.
#: addresses [the caller's MemberCall, the caller's List[IterImpHeldStep] (read: the borrowed steps of a TRANSFORM),
#: the caller's Int (FIT: assigned the box's gil before the run), the caller's Int (FIT: assigned has_member 0 / 1
#: before the run; audit seams: two words, was one Int[2] the caller allocated per fit)]; ints after the id
#: [operation (MEMBER_OP_FIT / MEMBER_OP_TRANSFORM), has_member 0 / 1 (TRANSFORM)]; no answer word.
comptime SEAM_PREP_ITERIMP_RUN = 643

# ---- x_prep/seam_iterimp_owner.mojo `seam_meta_iterimp_owner`: the IterativeImputer owner's member entry
# (x_prep/meta_iterimp_owner.mojo `meta_iterimp_owner_v1`, a host entry on every column), named by the meta admission
# (model_selection/meta_admit_select.mojo) once per IterativeImputer construction; answered by the prep unit. (Not a
# PREP_ENTRY_* of x_prep/seam_prep.mojo: that module is imported by route rows the owner's own closure reaches, so
# naming the owner there would close an import cycle.)
#: no addresses; no ints after the id; the answer word is the entry's address (core/seam_ids_prep.mojo
#: `prep_entry_address` / `prep_entry_of`).
comptime SEAM_PREP_ITERIMP_OWNER = 644

# ---- core/seam_split.mojo `seam_split_bootstrap_of_handle` (lane w816): a BootstrapMethod state read into its words
# (model_selection/split_member.mojo `split_bootstrap_of_handle`), asked by pearsonr's interval
# (x_prep/stats_measures_entry.mojo) once per call with `method=`; answered by the unit holding SPLIT.
#: addresses [the caller's StBootstrap (assigned), the caller's `who` String]; ints after the id [handle]; no answer word.
comptime SEAM_SPLIT_BOOTSTRAP = 645

# ---- core/seam_split.mojo `seam_split_word_splits`: the splits of one nested fit's rows, by the splitter its cv word names
# (model_selection/msel_member_splits.mojo `msel_word_splits`), asked by GraphicalLassoCV's fit inside a composition
# (covariance/covariance_member.mojo `_glasso_splits`) once per such fit; answered by the unit holding SPLIT.
#: addresses [the caller's MemberCall, its PrepSplitsHeld (assigned), its MemberMatrix (assigned), the cv word (Float64)];
#: ints after the id [the fit's rows]; no answer word.
comptime SEAM_SPLIT_WORD_SPLITS = 646
