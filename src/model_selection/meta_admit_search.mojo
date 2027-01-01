# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SEARCH KIND'S ADMISSION WITHOUT PYTHON (lane p3-e1c META-SEARCH, pass 3, 2026-12-06;
docs/plans/C_LIBRARY_PASS3_SPEC.md 3.3, 3.5 row "search 10 / 11", 7.1 row E1c): GridSearchCV and RandomizedSearchCV
made by name through the C library (core/schema/ensemble_search.json), with the words, order and refusals of the
Python admission (bindings/member_ensemble_boundary_door.mojo `_admit_search` :4088, `_search_prepare` :3066,
`_search_seed_word` :2997, `_search_candidates` :3048, `_split_cv` :1039, `_user_folds` :1128, `_own_score` :5457,
`_search_member_refusal` :5578, `_positive_code` :5667, `_door_kind` :5710, `_label_words` :6177, `_brier_marks`
:6194, `_float_positive` :5770, `_label_values` :5873) and of its PACK (`_search_pack` :6216: cv_results_ and the
best_* attributes; `_search_notices_raise` :6392, `_search_failure_warnings` :6423, `_nonfinite_warnings` :6436).
The search RUN itself is the one body every caller runs: core/ensemble_member.mojo `_fit_search` ->
core/msel_search_run.mojo `msel_search_run` (the candidates x folds units over the host's workers, or batched on the
device: nothing here fits, scores or loops over rows).

THE CONTRACT (core/meta_admit_named.mojo; the wiring lane adds the two dispatch lines):

  meta_admit_search_serves(e)          GridSearchCV / RandomizedSearchCV (family ENSEMBLE, kind 10 / 11)
  meta_admit_search(e, keys, values, nested)
                                       THE CONSTRUCTION PLAN: the base estimator cloned (core/meta_admit.mojo
                                       `meta_nested_of_handle`) and the ONE-CANDIDATE plan of a search that has not
                                       read its grid yet (the serving head: scoring None, 5 folds), so NEW is made.
                                       Nothing else is read here: scikit-learn's search reads and checks its
                                       settings at fit, and so does Mojolearn's Python door (`_admit_search` runs at
                                       every fit); so does this file (`meta_search_renew`)
  meta_search_renews(plan)             a state of this kind (one compare on the six words; the C owner's fit asks it)
  meta_search_renew(entry, y, classes, rows, cols, fit_keys, fit_values) -> MetaAdmitFit (core/meta_admit.mojo)
                                       THE FIT'S ADMISSION, once per fit, BEFORE the member fit (the C owner calls it
                                       first in its fit): the settings read and refused in the Python fit's order
                                       and words, the labels encoded ONCE (handed to the member fit as class codes),
                                       the candidates expanded from the grid the caller gave
                                       (`mojolearn_estimator_grid`, ParameterGrid's order; RandomizedSearchCV: the
                                       sampler's permutation of the same grid, lane N-SPLIT's `split_sampler_order`),
                                       each candidate cloned from the base with its parameters (the base's schema
                                       estimator, its construct and fit stages checked), the scorers' word groups with
                                       the fit labels' positive words, the cv (an int, a SPLIT state handle with the
                                       fit's `groups`, or the folds given with `mojolearn_estimator_folds`), a new plan
                                       minted (`meta_admit_plan`), a NEW state made from it and SWAPPED into the entry:
                                       the previous state is freed and its plan store entry released
  meta_search_attribute(entry, name)   a fitted search's PACK attributes as RESULT arrays: cv_results_, best_params_,
                                       best_index_, best_score_, best_estimator_ (a NEW state handle the caller owns),
                                       n_splits_, multimetric_ (the C entry that mints a result of them is the wiring
                                       lane's: RESULT "WIRING LINES")
  meta_search_notices_keep(entry)      the warnings a fitted search raises (the sampler's, its units' notices with the
                                       failed scores' words, the FitFailedWarning, the non-finite means) in the fit's
                                       order, rendered once per fit into the record (notice_texts), read in place

THE TWO-STEP FIT. The C ABI gives a search's grid AFTER its construction (`mojolearn_estimator_grid(state, ...)`,
spec 3.3) and its folds likewise; the plan store entry NEW copies is fixed at NEW (core/ensemble_member.mojo `_new`).
So the plan of a fit is minted by that fit, as the Python door mints it at each fit (`ensemble_member_admit` runs per
fit there): `meta_search_renew` makes the fit's state from it and the entry's member fit then runs on that state. One
NEW and one FREE of a META state per fit (a handful of metadata calls), never per candidate, fold or row.

C_PENDING (refused in words, never silently different; each with its owed work and owner, RESULT "c_pending"): (a
dict of make_scorer specifications, a named ESTIMATOR_LIST `scoring`, is served since parity-main G17: each entry
resolved as one specification, its key the result suffix and refit name; a named scorer over a multi-output
CLASSIFIER is served since lane w27-core: every output's label words, `_fit_labels`); scorer_ (a scorer object; the
names are get_param('scoring')). Served by lane
parity-large-c (were c_pending): a nested `a__b` key in a grid over a meta-estimator base (`_meta_values`,
`_nested_apply`: the nested estimator made again by name with the key set, held through the candidate's admission;
its OWN parameters were served by audit-p3-e0b, `_meta_candidate`), best_estimator_ of a META base
(core/member_meta_archive.mojo `meta_fitted_meta_clone`), score() with a scoring (core/ensemble_member.mojo
`_score_search`). Served by the audit (were c_pending): `groups`, best_estimator_ of a leaf base, a regression scorer over TEXT labels, a 2-D
regression target, `a__b` / unknown keys over a leaf base (the door's set_params words), the sampler's warning.

SECOND BINARY: compiled into the C library only (it reads the C state table); no state of its own.

Cost (AGENTS.md "Care"): construction: one clone and one plan (as every META kind). Fit: once per fit, the reading
of the settings, one clone per candidate (its schema words, route and capability mask: metadata calls, as the Python
admission makes per candidate), ONE label encoding of y for a classifier (the encoder the fit runs, over the host's
cores; its codes are the member fit's y, so the fit does not encode again), one pass over the groups when a group
splitter reads them, one plan mint, one NEW, one FREE. Nothing here runs per fold, per unit or per row; the units run
in the RUN (across the host's workers, or batched on the device: core/msel_search_run.mojo). best_estimator_: one new
state and one copy of the refitted best's fitted blocks per read. Serial by nature: an admission is a sequence of
metadata steps over a handful of candidates and scorers.
"""
from std.memory import bitcast
from core.abi.abi_core import (
    MemberPlan, MemberCall, MemberMatrix, member_call, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_EXPORT,
    MEMBER_OP_IMPORT, MEMBER_OP_CAPABILITIES, MEMBER_OP_PREDICT, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE,
    MEMBER_OP_PREDICT_PROBA, MEMBER_OP_DECISION, MEMBER_OP_SCORE, MEMBER_CAN_FIT, MEMBER_CAN_PREDICT,
    MEMBER_CAN_PREDICT_PROBA, MEMBER_CAN_DECISION, MEMBER_CAN_CLASSIFIER, MEMBER_CAN_SCORE, MEMBER_CAN_EXPORT,
)
from core.member_dtypes import MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.member_families import MEMBER_FAMILY_ENSEMBLE, member_family_reads_splits
from core.seed_none import seed_of_none, SEED_NONE_SEARCH
from core.member_families import MEMBER_FAMILY_SPLIT  # lane lack-a3 (scorer_)
from core.member_route_rule import MEMBER_ROUTE_MODE_DEFAULT, MEMBER_ROUTE_COLUMN_HOST
from core.member_route_resolve import member_route, member_route_words
from model_selection.msel_route_entries import meta_route_entries  # lane untangle2-meta: not the Ensemble rows
from core.member_schema import (
    SchemaAt, schema_check_on, schema_check_at, schema_words_staged_on, schema_find,
)
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT,
    SCHEMA_VALUE_NONE, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_ESTIMATOR_LIST, SCHEMA_STAGE_CONSTRUCT, SCHEMA_STAGE_FIT,
    SCHEMA_STAGE_FIT_X, SCHEMA_STAGE_FIT_XY, SCHEMA_STAGE_FIT_DATA, SCHEMA_ESTIMATOR_CLASSIFIER,
    SCHEMA_ESTIMATOR_REGRESSOR, SCHEMA_ESTIMATOR_OUTLIER_DETECTOR, SCHEMA_HANDLE_DROP,
)
from core.member_schema_cache import schema_estimator_ref
from core.member_param_aliases import schema_param_canonical, schema_param_of
from core.member_host_rules import member_host_aux_admit  # lane nested-meta P3 a3: a candidate's lent array words
from core.host_door_make_api import member_host_cw_codes_spec  # lane nested-meta P3 b: a candidate's class_weight dict
from core.member_plan_cw import member_nested_class_dict, member_plan_cw_dict, member_plan_cw_table
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_text import (
    schema_repr_text, schema_float_repr, schema_float_fixed, schema_text_repr, schema_parse_float,
)
from core.member_state_table import MemberStatePtr, member_state_find
from core.member_state_drop import member_state_free_made, member_state_mint_or_free, member_state_unmade  # lane w904
# A META base re-admitted per grid candidate (audit-p3-e0b): the kind admissions themselves, NOT
# core/meta_admit_named.mojo's dispatch (which imports this file: a call back into it would be mutual recursion across
# admission helpers, AGENTS.md part 6). None of these three imports this file.
from ensemble.meta_admit_vote import meta_admit_vote_serves, meta_admit_vote
from ensemble.meta_admit_vote import meta_same_classes, meta_classes_as  # lane w937a: a search over a FrozenEstimator
from ensemble.ensemble_member import meta_plan_given_labels
from ensemble.ensemble_member import meta_state_bag_handed
from core.meta_words import META_FROZEN
# lane w971: a frozen classifier's classes compared with those of the y a meta-estimator hands it
from ensemble.meta_admit_vote import meta_frozen_refusal
from ensemble.meta_frozen_admit import (
    meta_code_labels, meta_places_among, meta_frozen_admit, meta_outputs_admit, meta_labels_encode, meta_frozen_below,
    meta_labels_as,
)
from core.meta_words import META_PIPE_REGRESSOR, META_MULTI_CLASSIFIER
from ensemble.ensemble_member import meta_plan_search_from, meta_plan_frozen_answers
from core.meta_words import META_PARAM_KIND_RENEW, meta_carrier_renews
# lane w983: the numbers of the labels, for a candidate below which a step reads y as numbers (`meta_search_renew`)
from ensemble.ensemble_member import values_form, meta_state_label_values, VALUES_NUMBERS
from core.member_label_texts import member_label_values
from ensemble.meta_admit_pipeline import meta_label_texts_refused
# lane w965a: which carriers leave the classes to their estimator, and which hand it 0 and 1
from core.meta_words import (
    META_OVO, META_ECOC, META_SELF_TRAINING, META_FIXED_THRESHOLD, META_PIPE_CLASSIFIER, META_PARAM_RENEW_ALONE,
    META_TUNED_THRESHOLD, meta_carrier_compares, META_NUMBERED,
)
from core.member_labels import member_labels_encode_unlabeled
# lane w973: the label -1 below a search, and one output's plan of any meta-estimator (`meta_output_plan`)
from core.meta_words import (
    META_CHAIN_CLASSIFIER, META_CALIBRATED, meta_unlabelled_class, meta_unlabelled_kept, meta_semi_binary_refusal,
)
from ensemble.ensemble_member import meta_plan_semi, SEMI_NONE, SEMI_ENDS, SEMI_BINARY
from ensemble.meta_unlabelled import meta_semi_admit, meta_output_codes, meta_unlabel
from ensemble.meta_admit_boost import meta_admit_boost_serves, meta_admit_boost
from model_selection.meta_admit_select import meta_admit_select_serves, meta_admit_select
# a nested RFECV's or SequentialFeatureSelector's cross-validation (`meta_selector_carrier`)
from model_selection.meta_admit_select import selector_carrier_keys, selector_mode
from x_prep.rfe_fit_words import RFE_MODE_CV, RFE_MODE_SEQUENTIAL
from ensemble.ensemble_member import meta_plan_selector_state, meta_plan_members_set
# lane w696a: the construction plan and its named-value readers, a leaf both this file and meta_admit_select import
from model_selection.meta_admit_search_make import meta_admit_search, _at, _value, _exact_int, _estimator_words
# lane w32-meta: a grid over a composition base (Pipeline, FeatureUnion / ColumnTransformer, TransformedTargetRegressor)
from ensemble.meta_admit_pipeline import meta_admit_pipeline_serves, meta_admit_pipeline
from ensemble.meta_admit_union import meta_admit_union_serves, meta_admit_union
from ensemble.meta_admit_ttr import meta_admit_ttr_serves, meta_admit_ttr
from ensemble.meta_admit_more import meta_admit_more_serves, meta_admit_more  # lane w550-a7
from core.member_labels import MEMBER_CLASSES_LABELS, MemberLabels, member_labels_encode
from core.member_notices import MEMBER_NOTICE_WORDS, MEMBER_NOTICE_SCORE_FAILED
from core.member_notice_text import MemberNoticeTexts, member_notice_texts
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER, MEMBER_NOTICE_CATEGORY_FIT_FAILED
from ensemble.meta_admit import (
    MetaNested, meta_nested_of_handle, meta_nested_of_plan, meta_nested_release, meta_nested_serves,
    meta_admit_cap, meta_admit_plan, meta_admit_handle, meta_admit_release, meta_nested_carry, meta_nested_lend,
    meta_base_cv, meta_nested_cv, meta_same_cv,  # lane w32-meta: THE NESTED CV SPLITTER of a candidate
    # the fit-time admission's shared parts (lane p3-e0b: one body with the other kinds')
    MetaAdmitFit, meta_admit_encode, meta_admit_folds, meta_admit_groups,
    meta_admit_encode_outputs,  # lane w22-meta: a multi-output classifier's labels
    meta_admit_encode_there,  # lane w1143: labels in a slot (`_fit_labels_there`)
)
from core.msel_split_words import msel_spec_stratified, MSEL_SPEC_STRATIFIED_SHUFFLE  # lane w22-meta
from core.meta_words import meta_admit_search_serves, meta_search_renews  # lane split-seams-a (moved unchanged)
from ensemble.ensemble_member import (
    META_SEARCH_CLASSIFIER, META_SEARCH_REGRESSOR, META_PARAM_COUNT, META_PARAM_SERVING, META_BLOCK_SEARCH,
    META_BLOCK_REFIT_TIME,  # lane w520-s5a: refit_time_
    META_SEARCH_HEAD, META_BLOCK_NESTED, META_RFE_CLASSIFIER, META_RFE_REGRESSOR,
    meta_plan_split, meta_plan_metric, meta_plan_metric_kernels, meta_plan_search_labels, meta_plan_refuse,
    meta_state_plans, meta_state_split_spec,
    # read, NOT handed over (audit p3-e1c SHARED NEED A1 in core/ensemble_member.mojo): the C library renders a
    # state's warnings at every mojolearn_estimator_notice call (count, then each index)
    meta_state_refused_draw, meta_state_notices_read, meta_state_search_failures_read,
    meta_state_search_targets,  # THE CV TOOLS' warnings (audit deleted-api-audit): permutation_test_score's targets
)
from core.entry_table import EntryRef, entry_ref_unresolved
# lane seams (2026-12-10): the scorers' table moved unchanged to core (rule b: was model_selection/msel_scorer_run.mojo,
# which imported the metric runs)
from core.msel_scorer_words import (
    MselScorerOptions, msel_scorer_code, msel_scorer_row, msel_scorer_group_words, msel_scorer_positive_kind,
    msel_scorer_cluster, msel_scorer_cluster_entry, msel_scorer_regression, msel_scorer_float_labels,
    msel_scorer_float_proba, msel_scorer_ap, msel_scorer_positive,
    SCORER_ACCURACY, SCORER_POSITIVE_LABEL_ONE, SCORER_POSITIVE_MARKS, SCORER_POSITIVE_ABSENT, SCORER_POSITIVE_KIND,
    SCORER_POSITIVE_MIXED, SCORER_LABEL_NUMBER, SCORER_LABEL_TEXT, SCORER_LABEL_UNREAD,
)
from metrics.mcls_common_run import brier_mark_of  # audit layer-ens: the words leaf
# a make_scorer specification as `scoring` (lane F8, core/msel_scorer_spec.mojo; audit-p3-f8 MERGE NOTE, applied by
# audit-p3-e0b: DEPENDS on lane/audit-p3-f8 being merged, which adds that file)
from model_selection.msel_scorer_spec import msel_scorer_spec_of_handle, msel_scorer_spec_resolve
from model_selection.msel_scorer_spec import MselScorerResolved  # lane doors-meta P2 / D9 (`_add_spec`)
from std.builtin.sort import sort  # lane w1073 (`_labels_chosen`)
from model_selection.msel_scorer_spec import msel_scorer_unserved, msel_scorer_weights_into
from core.msel_scorer_words import MselScorer, msel_scorer_label_row, msel_scorer_takes_labels, _F_KAPPA, _F_ROC, _F_TOP_K
from core.msel_scorer_words import msel_scorer_brier, msel_scorer_d2_proba  # lane doors-meta P2 (pos_label)
from core.abi.abi_core import MEMBER_OP_TRANSFORM, MEMBER_CAN_TRANSFORM  # lane doors-meta P2 (a 'transform' response)
from model_selection.msel_scorer_spec import msel_named_scorer, msel_scorer_spec_values  # lane lack-a3 (scorer_)
from model_selection.msel_search_run import (
    msel_all_fits_failed_words, msel_score_failed_words, msel_some_fits_failed_words,
    msel_keeps_classes,  # lane w941: a search over a frozen classifier, or over a Pipeline that ends in one
)
# a RandomStream given as the estimator's seed: the seed of every fit (core/seed_fit_words.mojo `seed_search_words`)
from core.seed_fit_words import (
    SeedFitWords, SeedSpec, SeedSource, seed_fit_pack, seed_fit_streams, seed_search_words, seed_stream_at,
)
from core.seed_stream import seed_marked
from ensemble.ensemble_member import meta_plan_search_seeded, meta_plan_seed_streams
from ensemble.ensemble_member import meta_plan_search_keyed, meta_plan_seed_below  # a search nested in another fit
from ensemble.meta_admit import meta_seeds_nested_fits
# a candidate that reads a precomputed matrix
from ensemble.meta_admit import meta_pairwise
from model_selection.msel_search_run import msel_pairwise_mask
# lane w28-compose: HalvingGridSearchCV / HalvingRandomSearchCV (their settings, schedule and fitted tail)
from model_selection.meta_halving import (
    halving_serves, halving_read, halving_scoring_words, halving_checks,
)
from model_selection.msel_halving_run import (
    HalvingSettings, halving_resources, halving_first_count, halving_most_count, halving_most_iterations,
    halving_schedule, halving_ask, HALVING_MIN_INT,
    msel_halving_fitted_at, msel_halving_rows_at, HALVING_BY_SAMPLES, HALVING_SEED, HALVING_CANDIDATES,
    HALVING_ITERATIONS, HALVING_REQUIRED, HALVING_POSSIBLE, HALVING_REMAINING, HALVING_MAX, HALVING_MIN,
    HALVING_MIN_FLOAT, HALVING_HEAD,
)
from model_selection.split_member import split_seed_fresh
from core.msel_split_words import (
    MSEL_SPEC_REPEATED_KFOLD, MSEL_SPEC_REPEATED_STRATIFIED_KFOLD, MSEL_SPEC_LOO, MSEL_SPEC_LPO, MSEL_SPEC_PREDEFINED,
    MSEL_SPEC_LISTED, MSEL_SPEC_LOGO, MSEL_SPEC_LPGO,
)
from model_selection.msel_refusal_words import MSEL_NO_FITS_WORDS, MSEL_REFIT_CALLBACK_WORDS, msel_empty_scoring_words, msel_kfold_words
from model_selection.msel_split_spec_run import MselSplitSpec, MSEL_SPEC_NONE, msel_spec_grouped
from model_selection.msel_split_plan_run import msel_seed_refusal
from core.result_store import ResultArray
# lane w6-core: cv_results_ / best_params_ answer the candidates' VALUES (`_cv_candidate_fields`, `_best_values`)
from core.result_store import ResultNesting
from core.answer_fields import answer_value_fields, answer_join, answer_texts, answer_none
# the SPLIT family's contract (lane N-SPLIT, core/split_member.mojo module note "THE CONTRACT FOR OTHER LANES", at
# 90c5a5d3fb): a cv given as a SPLIT state handle as the Python door's strict reader writes its spec (the route set,
# a random_state=None seed drawn once per admission), and ParameterSampler's draw: ONE body for both
# (audit p3-e1c: this file imported a guessed `split_member_spec` and drew the sampler's permutation itself)
from model_selection.split_member import split_spec_of_handle, split_sampler_order
# the grid's expansion (audit-p3-n-split MERGE NOTE A: one body with the SPLIT family's ParameterGrid)
from model_selection.split_grid import SplitGridLayout, split_grid_layout, split_grid_expand
# best_estimator_ as a state of the C state table (audit p3-e1c): made by name as every C state is, its fitted blocks
# copied in from the search's refitted member: the one clone body of every handle attribute (lane p3-e0b)
from ensemble.meta_admit_result import meta_fitted_clone_shaped  # lane w80-shapes: best_estimator_ keeps the shape
from ensemble.meta_admit_result import meta_named_state  # lane lack-a3 (scorer_)
from core.member_meta_archive import meta_fitted_meta_clone  # lane parity-large-c (G17): a META base's best
from core.member_param_tree import tree_nested_of  # lane parity-large-c (G17): a nested key's new handle resolved
# lane meta-rest (item 1): a base (or a nested estimator of it) the other Mojolearn library made: its pairs, its states
# made and freed in that library, its fitted best handed out by that library
from ensemble.ensemble_member import meta_plan_foreign
from core.member_meta_archive import meta_foreign_named, meta_foreign_fitted_handle
from core.member_meta_archive import meta_lend_grid  # lane w50-core: lent grids
from core.meta_kept_copy import meta_kept_copy  # lane w50-core: freed nested handles (lane w60-live-state: moved to a leaf)
from core.member_host_params import member_host_named_state  # lane w50-core: a grid over a search base (`_named_lent`)
from ensemble.ensemble_member import meta_plan_search_kept  # lane w941a (`_frozen_labels`)
from ensemble.ensemble_member import meta_plan_exchange  # a loaded search's best candidate (`_load_best`)
from core.member_state_table import MEMBER_STATE_LIBRARY
from core.member_state_table import member_state_find_held  # lane w22-meta: THE NESTED SEARCH RENEW
from core.member_state_table import member_state_streams_seen  # the seeds over a META base: one load otherwise
from core.process_lock import ProcessLockScope  # lane w22-meta: a nested search's entry read under its own lock
# lane w35-core: THE NESTED SEARCH RENEW OF A CARRIER (moved here from ensemble/meta_admit_named.mojo) and THE PER-STEP
# RENEW of an IterativeImputer (its entry, reached by code address from the prep stack)
from ensemble.ensemble_member import (
    META_OVR, META_VOTE_CLASSIFIER, META_STACK_CLASSIFIER, META_BAG_CLASSIFIER, META_BAG_REGRESSOR, meta_plan_clone,
    META_ADA_CLASSIFIER, META_ADA_REGRESSOR,
    meta_plan_release,
    meta_plan_nested_renew, meta_plan_search_sources, meta_plan_nested_carriers,
    # lane w974: the folds' plan of a calibration with ensemble=False over a search (`meta_calibrated_folds`)
    meta_plan_parts, meta_plan_fold_plan, meta_plan_fold_drop, meta_plan_calibrates_whole, meta_plan_adopt,
    meta_plan_kepts, kept_form, KEPT_NONE,
)
from core.abi.abi_core import member_kind_capabilities
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.meta_iterimp_words import II_RENEW_STEP, II_RENEW_RELEASE, II_RENEW_HANDED
from core.category_map import CategoryKeyPtr, category_distinct_sorted  # the halving splits' group count
from core.d64_math import choose_exact  # the halving splits' LeavePOut counts
from core.device_route import DEVICE_CPU
# audit w1090g: a search's labels lent from a device slot (`_fit_labels_there`), and its candidates' two
# hand-off bits of a fit kept in their masks (`msel_candidate_mask`)
from core.device_route import DeviceRoute
from core.io.io_core import member_handoff_home, member_is_handoff, member_words_view
from core.member_y_columns import member_codes_wide  # lane w1177: several outputs' labels in a slot
from model_selection.msel_search_run import SEARCH_REFUSED_WORDS, msel_candidate_mask
# the public r2 kernel: the CPU column's for a host candidate, this column's otherwise
# the R^2 entries (x_prep/seam_prep.mojo: inlined in the single library, the prep unit's in a split build)
from x_prep.seam_prep import seam_metrics_r2_host, seam_metrics_r2_device

comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]

#: `_own_score`'s answers (bindings/member_ensemble_boundary_door.mojo `_OWN_*`): the class's own score is the
#: accuracy of its predict, the R^2 of its predict, or its member's own score (a nested search, a forecaster).
comptime _OWN_ACCURACY = 0
comptime _OWN_R2 = 1
comptime _OWN_MEMBER = 2
#: The multi-metric separator of a `scoring` TEXT (spec 9.1 D5: several scorer names joined by chr(31)); a list of
#: ONE name ends with it ("accuracy\x1f"), so a one-name list is told from a single scorer (multimetric_, suffixes).
comptime _SCORER_SEPARATOR = "\x1f"
#: lane wiring-rows (G17 W5): core/member_param_tree.mojo SCHEMA_VALUE_TREE (restated: no import of the tree module here)
comptime _SCORING_TREE = 16
#: The C ABI's words for what the C path does not serve yet (each names its owed work; RESULT "c_pending").
comptime _PENDING = "NotImplementedError: mojolearn core C API: "
#: (lane parity-large-c: nested `a__b` keys are served by `_nested_apply`; this is the refusal of a META base whose
#: kind has no per-candidate admission here; lane w50-core: a GridSearchCV / RandomizedSearchCV base is admitted per
#: candidate by `_search_candidate`, an RFE by `meta_admit_select`)
comptime _META_GRID_PENDING = (_PENDING + "a parameter grid over this meta-estimator base is not supported yet; "
    + "give no grid, or search its nested estimator with a leaf base")
# (lane w50-core, wave49-core-causes.md entry 6: _META_GRID_FREED, "keep the nested handles until the search's fit", is
# gone with its check: the search owns copies of its META base's nested estimators, core/member_state_ops.mojo
# `_meta_nested_copies`, and a freed nested handle is read from the base's construction copies, `_meta_candidate_made`;
# what neither can read is refused in the settings hand-over's own words, core/member_meta_archive.mojo `_save_template`)


# ------------------------------------------------------------ who this file serves


# `meta_admit_search_serves` and `meta_search_renews` (one compare each, asked by the shared code) moved unchanged to
# core/meta_words.mojo (lane split-seams-a); imported with the other words at the top


# ------------------------------------------------------------ named values


# `_at`, `_value` and `_exact_int` live in model_selection/meta_admit_search_make.mojo with the construction plan (lane
# w696a: the module cycle with model_selection/meta_admit_select.mojo), imported at the top


def _truthy(v: SchemaValue) -> Bool:
    """Python's bool(v) of a scalar value (the door's `_truthy`)."""
    if v.kind == SCHEMA_VALUE_NONE:
        return False
    if v.kind == SCHEMA_VALUE_INT or v.kind == SCHEMA_VALUE_BOOL:
        return v.integer != 0
    if v.kind == SCHEMA_VALUE_FLOAT:
        return v.number != 0.0
    if v.kind == SCHEMA_VALUE_TEXT:
        return v.text.byte_length() > 0
    return True


def _python_str(v: SchemaValue) -> String:
    """Python's str() of a scalar value (the words that print error_score)."""
    if v.kind == SCHEMA_VALUE_BOOL:
        return String("True") if v.integer != 0 else String("False")
    if v.kind == SCHEMA_VALUE_INT:
        return String(Int(v.integer))
    if v.kind == SCHEMA_VALUE_FLOAT:
        return schema_float_repr(v.number)
    if v.kind == SCHEMA_VALUE_NONE:
        return String("None")
    return v.text.copy()


# ------------------------------------------------------------ THE CONSTRUCTION PLAN


# `meta_admit_search` (the construction plan) and `_estimator_words` moved unchanged to
# model_selection/meta_admit_search_make.mojo (lane w696a): RFECV's construction carrier calls the construction from
# model_selection/meta_admit_select.mojo, which this file imports for an RFE candidate (`_meta_candidate`); the leaf
# breaks that module cycle. Imported at the top, so `from model_selection.meta_admit_search import meta_admit_search`
# still serves its importers


# ------------------------------------------------------------ THE SETTINGS (read at fit, the Python door's order)


struct _Settings(Movable):
    """The search's settings as `_admit_search` reads them (lines :4116-4285), once per fit."""
    var names: List[String]      # the scorer names, one of each, in the caller's order (empty: scoring None)
    var spec_opts: List[MselScorerOptions]   # a make_scorer spec's options, by name index (lane F8)
    var spec_decision: List[Int]             # its dual row's response: -1 the class's, 0 proba, 1 decision
    # lane doors-meta P2 / D9: the rest of each spec's resolution, by name index (core/msel_scorer_spec.mojo
    # MselScorerResolved): its per-score refusal and stand-in flag, its response names and mode, its given pos_label,
    # average=None and its str() (a named scorer: empty / defaults)
    var spec_refusal: List[String]
    var spec_stand: List[Bool]
    var spec_responses: List[List[String]]
    var spec_resp_mode: List[Int]
    var spec_pos_given: List[Bool]
    var spec_pos: List[SchemaValue]
    var spec_avg_none: List[Bool]
    var spec_shown: List[String]
    var spec_labels: List[SchemaValue]  # lane w1073: its `labels` (None: not given)
    var spec_weights: List[SchemaValue]  # audit w1073a: its `sample_weight` (None: not given)
    var spec_ignored: List[String]  # audit w1073a: the warning of a keyword its metric reads past ("" none)
    # parity-main G17: a DICT of make_scorer specifications (scikit-learn's scoring={name: scorer}): each entry's
    # key, by name index (the result suffix and the refit name); empty: the names are the keys
    var keys: List[String]
    var many: Bool             # a multi-metric scoring (several names, or a list of one)
    var refit_false: Bool
    var refit_scorer: Int
    var tolerate: Bool           # a numeric error_score
    var error_value: Float64
    var error_shown: String      # str(error_score), the warnings' words
    var error_fixed: String      # '%f' % error_score (a multi-metric warning's words)
    var return_train: Bool
    var folds: Int               # an int cv's folds (0: a splitter or explicit folds)
    var splitter: Int            # the cv's SPLIT state handle (0: none)
    var explicit: Bool           # folds given with mojolearn_estimator_folds
    var cap: Int
    var randomized: Bool
    var n_iter: Int
    var seed: Int                # the sampler's seed word (-1: a grid)
    var host_folds: Bool         # the fold rows stay on the host (`msel_member_host_folds`, `_host_folds`)
    var refit_callback: Bool     # refit is no bool or str: refused after the candidates (`_refit_callback_refusal`)
    var halving: HalvingSettings  # lane w28-compose: a halving search's settings and schedule (`on` False: none)

    def __init__(out self):
        self.refit_callback = False
        self.halving = HalvingSettings()
        self.names = List[String]()
        self.spec_opts = List[MselScorerOptions]()
        self.spec_decision = List[Int]()
        self.spec_refusal = List[String]()
        self.spec_stand = List[Bool]()
        self.spec_responses = List[List[String]]()
        self.spec_resp_mode = List[Int]()
        self.spec_pos_given = List[Bool]()
        self.spec_pos = List[SchemaValue]()
        self.spec_avg_none = List[Bool]()
        self.spec_shown = List[String]()
        self.spec_labels = List[SchemaValue]()
        self.spec_weights = List[SchemaValue]()
        self.spec_ignored = List[String]()
        self.keys = List[String]()
        self.many = False
        self.refit_false = False
        self.refit_scorer = 0
        self.tolerate = False
        self.error_value = 0.0
        self.error_shown = String("nan")
        self.error_fixed = String("nan")
        self.return_train = False
        self.folds = 0
        self.splitter = 0
        self.explicit = False
        self.cap = 0
        self.randomized = False
        self.n_iter = 0
        self.seed = -1
        self.host_folds = False


def _scorer_names(e: SchemaEstimator, scoring: SchemaValue, mut settings: _Settings) raises:
    """`scoring` as the door reads it (`_scoring_many` :3104, `_admit_search` :4116-4148): None, one scorer name, or
    several names (D5: one TEXT joined by chr(31); a list of one name ends with the separator), one of each in the
    caller's order; an empty multi-metric scoring is refused in scikit-learn's words (`msel_empty_scoring_words`).
    One make_scorer specification is served (lane F8's SPEC state, its row and options read once per fit); a dict of
    them is a multi-metric scoring keyed by the dict's keys (parity-main G17). (Audit p3-e1c: the parameter was named `out`, a reserved
    word that fails the build, AGENTS.md part 6.)"""
    if scoring.kind == SCHEMA_VALUE_NONE:
        return
    if scoring.kind == SCHEMA_VALUE_ESTIMATOR:
        # a make_scorer specification (lane F8, core/msel_scorer_spec.mojo): its row and options, once per fit
        _add_spec(settings, msel_scorer_spec_resolve(msel_scorer_spec_of_handle(Int(scoring.handles[0])), True))
        return
    if scoring.kind == SCHEMA_VALUE_ESTIMATOR_LIST:
        # parity-main G17: A DICT OF make_scorer SPECIFICATIONS (origin/main python/mojolearn/model_selection.py:1785
        # `scoring : ... dict`; was refused as c_pending): a multi-metric scoring, each entry's row and options
        # resolved once per fit as the one-specification branch above, its key the result suffix and refit name
        if len(scoring.handles) == 0:
            raise Error(msel_empty_scoring_words(True, String("{}")))
        settings.many = True
        for k in range(len(scoring.handles)):  # small-loop(the dict's scorers, once per fit)
            _add_spec(settings, msel_scorer_spec_resolve(msel_scorer_spec_of_handle(Int(scoring.handles[k])), True))
            if k < len(scoring.keys):
                settings.keys.append(scoring.keys[k].copy())
            else:
                settings.keys.append(String(k))
        return
    if scoring.kind == _SCORING_TREE:
        # lane wiring-rows (parity-main G17 W5): a dict of scorers as Python gives it, ONE nested value (the reader
        # checked its layout: text keys, each a scorer name or a make_scorer handle): a multi-metric scoring keyed by
        # the dict's keys, a name's row by its name (default options), a specification's resolved as above. Once per fit
        var entries = Int(scoring.exact[0]) >> 8 if len(scoring.exact) >= 2 else 0
        if entries == 0:
            raise Error(msel_empty_scoring_words(True, String("{}")))
        settings.many = True
        for k in range(entries):  # small-loop(the dict's scorers, once per fit)
            var key_at = 1 + 2 * k
            var item_at = key_at + 1
            settings.keys.append(scoring.texts[key_at].copy() if key_at < len(scoring.texts) else String(k))
            if (Int(scoring.exact[2 * item_at]) & 255) == SCHEMA_VALUE_ESTIMATOR:
                _add_spec(settings, msel_scorer_spec_resolve(msel_scorer_spec_of_handle(
                    Int(scoring.exact[2 * item_at + 1])), True))
            else:
                var name = scoring.texts[item_at].copy() if item_at < len(scoring.texts) else String("")
                _scorer_known(name)
                var named = MselScorerResolved()
                named.name = name^
                _add_spec(settings, named^)
        return
    if scoring.kind != SCHEMA_VALUE_TEXT:
        raise Error("TypeError: mojolearn core C API: " + e.name + "'s scoring is a scorer name, several names "
            + "joined by chr(31), or None, got " + schema_text_repr(scoring))
    var text = scoring.text.copy()
    if text.find(_SCORER_SEPARATOR) < 0:
        settings.names.append(text^)
        return
    settings.many = True
    var parts = text.split(_SCORER_SEPARATOR)
    for i in range(len(parts)):  # small-loop(the scorer names, once per fit)
        var name = String(parts[i])
        if name.byte_length() == 0:
            continue  # the separator after the last name (a list of one) or a doubled one
        var repeated = False
        for j in range(len(settings.names)):  # small-loop(the names so far: the door's dict keeps one of each)
            repeated = repeated or settings.names[j] == name
        if not repeated:
            settings.names.append(name^)
    if len(settings.names) == 0:
        # AN EMPTY MULTI-METRIC SCORING (`_admit_search` :4140-4145): scikit-learn's words, with the list's repr
        raise Error(msel_empty_scoring_words(False, String("[]")))


def _add_spec(mut settings: _Settings, var resolved: MselScorerResolved):
    """One scorer of `scoring` by its resolution (core/msel_scorer_spec.mojo MselScorerResolved): its row name and
    every word of its resolution, by name index (lane doors-meta P2 / D9: the refusal, stand-in, responses, pos_label,
    average=None and str() beside the options and dual response). Once per scorer per fit."""
    settings.names.append(resolved.name.copy())
    settings.spec_opts.append(resolved.opts)
    settings.spec_decision.append(resolved.decision)
    settings.spec_refusal.append(resolved.refusal.copy())
    settings.spec_stand.append(resolved.stand_in)
    settings.spec_responses.append(resolved.responses.copy())
    settings.spec_resp_mode.append(resolved.resp_mode)
    settings.spec_pos_given.append(resolved.pos_given)
    settings.spec_pos.append(resolved.pos.copy())
    settings.spec_avg_none.append(resolved.avg_none)
    settings.spec_shown.append(resolved.shown.copy())
    settings.spec_labels.append(resolved.labels.copy())
    settings.spec_weights.append(resolved.weights.copy())
    settings.spec_ignored.append(resolved.ignored.copy())


def _scorer_known(name: String) raises:
    """`msel_get_scorer`'s refusal of an unknown name (bindings/msel_common_door.mojo:896-900): every name of
    `get_scorer_names` has a typed row (core/msel_scorer_run.mojo `_table`), so a name no row holds is unknown. The
    words are the door's exactly, with no class word (audit p3-e1c: this text began "ValueError: ", which the door's
    does not, bindings/msel_common_door.mojo:898-899)."""
    if msel_scorer_code(name, True) < 0 and msel_scorer_code(name, False) < 0:
        raise Error(schema_repr_text(name) + " is not a valid scoring value. Use "
            + "sklearn.metrics.get_scorer_names() to get valid options.")


def _unit_jobs_first(e: SchemaEstimator, keys: List[String], values: List[SchemaValue]) raises:
    """THE SEARCH FIT'S FIRST WORDS (bindings/msel_search_door.mojo `msel_search_fit` :256 -> bindings/msel_cv_door.mojo
    `msel_unit_jobs` :511-523), before anything else of the fit is read: error_score (scikit-learn's parameter
    validation words: 'raise' or a real, a bool included), then n_jobs (None, or an exact int that is not 0: a bool,
    a float or a text is refused in the door's TypeError, 0 in joblib's words). Audit p3-e1c: the C path took any
    n_jobs (n_jobs=0, True, 1.5 fitted) where the Python fit refuses it. Once per fit."""
    var error_score = _value(e, keys, values, "error_score")
    var real = (error_score.kind == SCHEMA_VALUE_FLOAT or error_score.kind == SCHEMA_VALUE_INT
                or error_score.kind == SCHEMA_VALUE_BOOL)
    if not real and not (error_score.kind == SCHEMA_VALUE_TEXT and error_score.text == "raise"):
        raise Error("ValueError: The 'error_score' parameter of " + e.name + " must be a str among {'raise'} or an "
            + "instance of 'float'. Got " + schema_text_repr(error_score) + " instead.")
    var n_jobs = _value(e, keys, values, "n_jobs")
    if n_jobs.kind == SCHEMA_VALUE_NONE:
        return
    if n_jobs.kind != SCHEMA_VALUE_INT:
        raise Error("TypeError: " + e.name + ": n_jobs must be None or an integer")
    if n_jobs.integer == 0:
        raise Error("ValueError: n_jobs == 0 in Parallel has no meaning")


def _settings(e: SchemaEstimator, record: MemberSchemaRecord) raises -> _Settings:
    """The settings of a fit, read and refused in `_admit_search`'s order (:4116-4280): the scorers, refit (a
    callback is only MARKED here: the door refuses it after the base and the candidates, `meta_search_renew`),
    refit=<name> among a multi-metric's names, the cv (an int below 2 in KFold's words; a SPLIT handle; the explicit
    folds), error_score (scikit-learn's parameter validation words), return_train_score, n_jobs. The sampler's n_iter
    and random_state are read with the candidates (`_sampler_settings`), where the door reads them."""
    ref keys = record.keys
    ref values = record.values
    var out = _Settings()
    out.randomized = e.name == "RandomizedSearchCV" or e.name == "HalvingRandomSearchCV"
    if halving_serves(e.name):
        # lane w28-compose: the halving parameters' validation first (scikit-learn validates every parameter at the
        # top of fit; theirs sort before 'scoring'), the schedule after the candidates (`_search_admit`)
        out.halving = halving_read(e.name, _value(e, keys, values, "aggressive_elimination"),
                                   _value(e, keys, values, "factor"), _value(e, keys, values, "max_resources"),
                                   _value(e, keys, values, "min_resources"), _value(e, keys, values, "n_candidates"),
                                   _value(e, keys, values, "random_state"), _value(e, keys, values, "resource"))
    var scoring_value = _value(e, keys, values, "scoring")
    _scorer_names(e, scoring_value, out)
    if out.halving.on and out.many:
        raise Error(halving_scoring_words(e.name, scoring_value))
    var refit = _value(e, keys, values, "refit")
    if refit.kind != SCHEMA_VALUE_BOOL and refit.kind != SCHEMA_VALUE_TEXT:
        # THE DOOR'S REFUSAL of a refit callback (:4149-4161), in its order: the base, the candidates (none: the
        # no-fits words), the scorers' names, then the refit words (audit p3-e1c: the candidates were counted before
        # RandomizedSearchCV's sampling, so n_iter=0 gave the refit words where Python gives the no-fits words)
        out.refit_callback = True
        return out^
    out.refit_false = refit.kind == SCHEMA_VALUE_BOOL and refit.integer == 0
    if out.many and not out.refit_false:
        out.refit_scorer = -1
        if refit.kind == SCHEMA_VALUE_TEXT:
            for j in range(len(out.names)):  # small-loop(the scorer names)
                # a dict scoring's refit names its KEY (parity-main G17)
                if j < len(out.keys):
                    if out.keys[j] == refit.text:
                        out.refit_scorer = j
                elif out.names[j] == refit.text:
                    out.refit_scorer = j
        if out.refit_scorer < 0:
            # the door's words exactly (bindings/member_ensemble_boundary_door.mojo:4171: no class word)
            raise Error("For multi-metric scoring, refit must be False or a scorer key.")
    var device = _value(e, keys, values, "device")
    # `msel_member_host_folds` (bindings/msel_member_device_unpack.mojo:63-70): the search's own 'cpu' keeps the fold
    # rows on the host only in a process with a GPU set; on the CPU column (vendor 0) they stay where they are (audit
    # p3-e1c: the CPU column wrote flag 0 where the Python admission writes 1). A candidate naming a device:
    # `_host_folds`, after the candidates are drawn.
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        out.host_folds = False
    else:
        out.host_folds = device.kind == SCHEMA_VALUE_TEXT and device.text == "cpu"
    var cv = _value(e, keys, values, "cv")
    out.explicit = len(record.fold_test_ends) > 0
    if out.explicit:
        if cv.kind != SCHEMA_VALUE_NONE:
            raise Error("TypeError: mojolearn core C API: " + e.name + " was given cv=" + schema_text_repr(cv)
                + " and explicit folds (mojolearn_estimator_folds): give one of the two")
    elif cv.kind == SCHEMA_VALUE_ESTIMATOR:
        out.splitter = Int(cv.integer)
    else:
        # None, an int or a bool (`int(cv)`, :4243-4251)
        out.folds = 5 if cv.kind == SCHEMA_VALUE_NONE else Int(cv.integer)
        if out.folds < 2:
            raise Error(msel_kfold_words(out.folds))  # KFold's own refusal (:4248-4251)
    var error_score = _value(e, keys, values, "error_score")
    if error_score.kind == SCHEMA_VALUE_TEXT:
        if error_score.text != "raise":
            raise Error("ValueError: The 'error_score' parameter of " + e.name + " must be a str among {'raise'} or "
                + "an instance of 'float'. Got " + schema_text_repr(error_score) + " instead.")
    elif (error_score.kind == SCHEMA_VALUE_FLOAT or error_score.kind == SCHEMA_VALUE_INT
          or error_score.kind == SCHEMA_VALUE_BOOL):
        out.tolerate = True
        out.error_value = error_score.number if error_score.kind == SCHEMA_VALUE_FLOAT else Float64(Int(error_score.integer))
        out.error_shown = _python_str(error_score)
        out.error_fixed = schema_float_fixed(out.error_value, 6)
    else:
        raise Error("ValueError: The 'error_score' parameter of " + e.name + " must be a str among {'raise'} or an "
            + "instance of 'float'. Got " + schema_text_repr(error_score) + " instead.")
    out.return_train = _truthy(_value(e, keys, values, "return_train_score"))
    var n_jobs = _value(e, keys, values, "n_jobs")
    out.cap = meta_admit_cap(Int(n_jobs.integer) if _exact_int(n_jobs) else -1)
    return out^


def _sampler_settings(e: SchemaEstimator, record: MemberSchemaRecord, mut settings: _Settings) raises:
    """RandomizedSearchCV's sampler settings where the door reads them (`_search_prepare` :3084-3089 then
    `msel_sampler_list` :129-130): n_iter's words, then a refused random_state's (None: 52 fresh bits). A grid:
    nothing. A halving search (lane w28-compose): its random_state only (both classes subsample with it; the random
    one's sampler count is `halving_first_count`, read with the schedule)."""
    if settings.halving.on:
        settings.seed = _seed_word(_value(e, record.keys, record.values, "random_state"))
        return
    if not settings.randomized:
        return
    var n_iter = _value(e, record.keys, record.values, "n_iter")
    if n_iter.kind != SCHEMA_VALUE_INT and n_iter.kind != SCHEMA_VALUE_BOOL:
        raise Error("TypeError: n_iter must be an integer")  # bindings/msel_candidates_door.mojo:65-70
    settings.n_iter = Int(n_iter.integer)
    settings.seed = _seed_word(_value(e, record.keys, record.values, "random_state"))


def _seed_word(state: SchemaValue) raises -> Int:
    """`_search_seed_word` (:2997-3031) and the sampler's checks (bindings/msel_candidates_door.mojo `_search_seed`,
    `MselRng`): None is the search group's fixed seed 0 (Andrew, 2026-12-08; was 52 fresh bits per fit); a
    non-negative int is folded to 52 bits (`_seed_fold`); a bool or a negative int is refused in the sampler's
    words. None is core/seed_none.mojo `seed_of_none` once per fit (lane seeds: the one meaning of a None seed; was
    its own /dev/urandom read of seven bytes); the 52-bit fold is the sampler's packing and stays here."""
    if state.kind == SCHEMA_VALUE_NONE:
        return Int(seed_of_none(SEED_NONE_SEARCH, String("")) >> 12)  # 52 random bits
    if state.kind == SCHEMA_VALUE_BOOL:
        raise Error("TypeError: random_state must be None or a non-negative native integer")
    if state.kind != SCHEMA_VALUE_INT:
        raise Error("TypeError: random_state must be None or a non-negative native integer")
    var word = Int(state.integer)
    if word < 0:
        raise Error(msel_seed_refusal())
    comptime LOW = 4503599627370496  # 2^52
    if word < LOW:
        return word
    return (word & (LOW - 1)) ^ (word >> 52)


# ------------------------------------------------------------ THE CANDIDATES (ParameterGrid / ParameterSampler)


struct _Candidate(Copyable, Movable):
    """One candidate: its dict's index in the grid list and, per grid entry of the record (in the record's
    order), the index of the value it takes (-1: the entry is not of its dict)."""
    var grid: Int
    var picks: List[Int]

    def __init__(out self, grid: Int, var picks: List[Int]):
        self.grid = grid
        self.picks = picks^


from core.lent_text import text_before as _byte_less  # Python's `a < b` of two str keys


def _grid_candidates(record: MemberSchemaRecord) raises -> List[_Candidate]:
    """`ParameterGrid(param_grid)` in its order (bindings/msel_parameter_grid_door.mojo, core/
    msel_parameter_grid_run.mojo): each dict in order (a dict index the caller gave no entry for is an empty dict,
    one candidate {}), its keys SORTED, the product with the rightmost key fastest. No grid entry at all: the one
    empty dict (ParameterGrid({}) is [{}]). A key given twice in one dict is refused. Once per fit (and once per
    cv_results_ read); a handful of entries. THE ONE BODY of the expansion is lane N-SPLIT's core/split_grid.mojo
    (`split_grid_layout` / `split_grid_expand`, core/msel_parameter_grid_run.mojo's odometer; audit-p3-n-split MERGE
    NOTE A, applied by audit-p3-e0b: this file expanded the grid a second time, with its own odometer); the picks
    keep their meaning (-1: an entry of another dict)."""
    var layout = split_grid_layout(record.grid_dicts, record.grid_keys, record.grid_counts)
    var dicts = List[Int64]()
    var choices = List[Int64]()
    split_grid_expand(layout, dicts, choices)
    var width = layout.entries
    var out = List[_Candidate](capacity=len(dicts))
    for c in range(len(dicts)):  # driver-loop: over the candidates (one picks row each, once per fit)
        var picks = List[Int](length=width, fill=-1)
        for k in range(width):  # small-loop(the grid entries)
            picks[k] = Int(choices[c * width + k])
        out.append(_Candidate(Int(dicts[c]), picks^))
    return out^


def _sampled(var grid: List[_Candidate], n_iter: Int, seed: Int) raises -> List[_Candidate]:
    """`list(ParameterSampler(...))` (bindings/msel_candidates_door.mojo `msel_sampler_list`): a permutation of the
    full grid drawn by the counter RNG of `seed`, its first `n_iter` (Python's slice, so a negative n_iter counts from
    the end). THE ONE BODY of the draw is lane N-SPLIT's core/split_member.mojo `split_sampler_order` (the same
    `permute` stage on this column's program runner; audit p3-e1c: this file drew it a second time). Fewer
    combinations than n_iter: all of them; the sampler's UserWarning is `meta_search_notices`' (`_sampler_warning`)."""
    var order = split_sampler_order(meta_route_entries().split, UInt64(seed), len(grid), n_iter)
    var out = List[_Candidate](capacity=len(order))
    for i in range(len(order)):  # small-loop(the sampled candidates, once per fit)
        out.append(grid[order[i]].copy())
    return out^


def _is_param(ne: SchemaEstimator, key: String) -> Bool:
    """`key` is a constructor parameter of the base's class (its schema lists every one), under any of its names."""
    return schema_param_of(ne, key) >= 0


struct _GridIndex(Movable):
    """What every candidate of one fit reads of the grid's ENTRIES, resolved ONCE per fit (lane care-members: these
    were answered again per candidate: a scan of the class's parameters per grid key, a sum of the counts before each
    entry, a name test per key): per entry, the first of its values in `record.grid_values` (`starts`), whether its key
    is a parameter of the base's class (`known`), whether it names a device (`device`: `device` or `<step>__device`)
    and whether it is a nested `a__b` key (`nested`). The answers do not depend on the candidate. `names`: the class's
    own name of each key (a grid may give a parameter by its alias). `twice`: per entry, the last entry before it that
    gives the same parameter under another name (-1: none; empty for a class without aliases)."""
    var names: List[String]
    var twice: List[Int]
    var starts: List[Int]
    var known: List[Bool]
    var device: List[Bool]
    var nested: List[Bool]

    def __init__(out self, ne: SchemaEstimator, record: MemberSchemaRecord):
        var entries = len(record.grid_keys)
        self.names = List[String](capacity=entries)
        self.twice = List[Int]()
        self.starts = List[Int](capacity=entries)
        self.known = List[Bool](capacity=entries)
        self.device = List[Bool](capacity=entries)
        self.nested = List[Bool](capacity=entries)
        var start = 0
        for k in range(entries):  # small-loop(the grid entries, once per fit)
            self.starts.append(start)
            start += record.grid_counts[k]
            ref key = record.grid_keys[k]
            self.names.append(schema_param_canonical(ne, key))
            self.known.append(_is_param(ne, key))
            # (a nested member's own names are not at hand here: `device_type` is the one alias of `device` there is)
            self.device.append(self.names[k] == "device" or key.endswith("__device") or key.endswith("__device_type"))
            self.nested.append(key.find("__") >= 0)
            if len(ne.alias_names) > 0:
                var before = -1
                for j in range(k):  # small-loop(the entries before it, once per fit of a class with aliases)
                    if self.names[j] == self.names[k] and record.grid_keys[j] != key:
                        before = j
                self.twice.append(before)


def _candidate_values(ne: SchemaEstimator, record: MemberSchemaRecord, grid: _GridIndex, c: _Candidate,
                      base_keys: List[String], base_values: List[SchemaValue], mut keys: List[String],
                      mut values: List[SchemaValue]) raises:
    """The base's named values with candidate `c`'s parameters set (`msel_native_set_params(clone, candidate)`):
    a given key's value replaced, another key appended. A key that is no parameter of the base's class (a typo, or
    a nested `a__b` key over a leaf base, which has no nested estimator) is refused in the door's set_params words
    before anything changes, the first in the candidate dict's (sorted) key order (bindings/msel_estimator_native_door
    .mojo:824-826; audit p3-e1c: the C path refused `a__b` as c_pending and any other unknown key in the reader's
    `__init__()` words). `a__b` over a META base is `_meta_values` / `_nested_apply`'s (lane parity-large-c); a META base's own keys take
    this body too (audit-p3-e0b: its candidates are then re-admitted, `_meta_candidate`). `grid`: the entries' answers
    resolved once per fit (`_GridIndex`)."""
    var unknown = String("")
    for k in range(len(c.picks)):  # small-loop(the grid entries)
        if c.picks[k] >= 0 and not grid.known[k]:
            if unknown.byte_length() == 0 or _byte_less(record.grid_keys[k], unknown):
                unknown = record.grid_keys[k].copy()
    if unknown.byte_length() > 0:
        raise Error("ValueError: invalid native estimator parameter " + unknown)
    for k in range(len(grid.twice)):  # small-loop(the grid entries of a class with aliases; none for any other)
        if c.picks[k] >= 0 and grid.twice[k] >= 0 and c.picks[grid.twice[k]] >= 0:
            # one candidate giving one parameter under two names, as set_params refuses it (the last one won)
            raise Error("ValueError: " + grid.names[k] + " was given twice, as " + record.grid_keys[grid.twice[k]]
                + " and " + record.grid_keys[k] + "; give one of them")
    keys = base_keys.copy()
    values = base_values.copy()
    for k in range(len(c.picks)):  # small-loop(the grid entries)
        if c.picks[k] < 0:
            continue
        ref key = grid.names[k]
        var value = record.grid_values[grid.starts[k] + c.picks[k]].copy()
        var at = _at(keys, key)
        if at >= 0:
            values[at] = value^
        else:
            keys.append(key.copy())
            values.append(value^)


def _meta_values(ne: SchemaEstimator, record: MemberSchemaRecord, grid: _GridIndex, c: _Candidate,
                 base_keys: List[String], base_values: List[SchemaValue], mut keys: List[String],
                 mut values: List[SchemaValue]) raises:
    """A META base's candidate `c` (lane parity-large-c, G17; the Python search's `clone(base).set_params(**c)`,
    whose nested `a__b` keys set `b` on the clone's nested estimator `a`): its OWN keys set by `_candidate_values`
    (MODEL and one body: the same set_params words for an unknown own key), its nested keys only CHECKED here
    (`_nested_target`: `a` names a nested estimator of the base, else the door's set_params words); `_nested_apply`
    makes their nested estimators at the candidate's admission. Once per candidate per fit."""
    var own = List[Int](capacity=len(c.picks))
    for k in range(len(c.picks)):  # small-loop(the grid entries)
        own.append(-1 if grid.nested[k] else c.picks[k])
    _candidate_values(ne, record, grid, _Candidate(c.grid, own^), base_keys, base_values, keys, values)
    var first = String("")
    for k in range(len(c.picks)):  # small-loop(the grid entries: the nested keys' targets)
        if c.picks[k] < 0 or not grid.nested[k]:
            continue
        ref key = record.grid_keys[k]
        if _nested_target(keys, values, key)[0] < 0:
            if first.byte_length() == 0 or _byte_less(key, first):
                first = key.copy()
    if first.byte_length() > 0:
        raise Error("ValueError: invalid native estimator parameter " + first)


def _nested_target(keys: List[String], values: List[SchemaValue], key: String) -> Tuple[Int, Int]:
    """(value index, handle index) of the nested estimator `a` of a nested key `a__b`: the named value `a` holding
    one ESTIMATOR, or the item named `a` of an ESTIMATOR_LIST value (a Voting / Stacking `estimators` entry); (-1, -1)
    when `a` names none (or a 'drop'). A scan of the handful of named values."""
    var cut = key.find("__")
    if cut <= 0:
        return (-1, -1)
    var name = String(key[byte=0:cut])
    var at = _at(keys, name)
    var none: Tuple[Int, Int] = (-1, -1)
    if at >= 0 and values[at].kind == SCHEMA_VALUE_ESTIMATOR and len(values[at].handles) == 1:
        var h = Int(values[at].handles[0])
        if h == 0 or h == SCHEMA_HANDLE_DROP:
            return none
        var found: Tuple[Int, Int] = (at, 0)
        return found
    for i in range(len(values)):  # small-loop(the base's named values)
        if values[i].kind != SCHEMA_VALUE_ESTIMATOR_LIST:
            continue
        for j in range(min(len(values[i].keys), len(values[i].handles))):  # small-loop(one list's named items)
            if values[i].keys[j] == name:
                var h = Int(values[i].handles[j])
                if h == 0 or h == SCHEMA_HANDLE_DROP:
                    return none
                var item: Tuple[Int, Int] = (i, j)
                return item
    return none


def _nested_apply(record: MemberSchemaRecord, grid: _GridIndex, c: _Candidate, keys: List[String],
                  mut values: List[SchemaValue], mut made: List[Int], base: Int) raises:
    """Candidate `c`'s nested `a__b` keys on its values (lane parity-large-c, G17), in the grid entries' order: each
    nested estimator `a` re-made by name with `b` set (`_nested_set`; a second key on the same `a` sets it on the one
    already re-made). The states made go to `made` (the caller frees them with `_nested_free` once the candidate's
    admission, or the best's clone, has read them). `base`: the state the search was given (lane w50-core: a freed
    nested estimator is read from its construction copies, `_nested_set_kept`). Once per candidate per fit; nothing
    per fold or row."""
    for k in range(len(c.picks)):  # small-loop(the grid entries)
        if c.picks[k] < 0 or not grid.nested[k]:
            continue
        ref key = record.grid_keys[k]
        var value = record.grid_values[grid.starts[k] + c.picks[k]].copy()
        _nested_set(keys, values, key, value, made, base)


def _nested_set_kept(mut values: List[SchemaValue], key: String, value: SchemaValue, mut made: List[Int], at: Int,
                     j: Int, base: Int, handle: Int) raises:
    """`_nested_set` for a nested estimator whose handle `handle` (handle `j` of value `at`) is FREED (lane w50-core,
    wave49-core-causes.md entry 6: a META made by a load or a clone names the children its construction made and
    freed; a search owns copies of such a base, core/member_state_ops.mojo `_meta_nested_copies`): its settings are the
    construction copy the base state `base` kept of it (core/member_meta_archive.mojo `meta_kept_copy`, read live or
    held), made again by name with the key set (`meta_named_state`) in this library, its handle and description put in
    its place. With no base or no copy, refused in the words a freed handle always had. Once per such key."""
    var u = -1
    var address = 0
    try:
        var held = member_state_find_held(base)
        u = meta_kept_copy(held[].record, values, at, j)
        address = Int(held)
    except:
        u = -1
    if u < 0:
        raise Error("ValueError: mojolearn core C API: state " + String(handle) + " is not a live member state (the "
            + "nested estimator of '" + key + "', and its search's base kept no copy of it)")
    var src = MemberStatePtr(unsafe_from_address=address)
    var rest = schema_param_canonical(schema_estimator_ref(src[].record.nested_index[u])[],
                                      String(key[byte=key.find("__") + 2:]))
    var nkeys = src[].record.nested_keys[u].copy()
    var nvalues = src[].record.nested_values[u].copy()
    var given = _at(nkeys, rest)
    if given >= 0:
        nvalues[given] = value.copy()
    else:
        nkeys.append(rest.copy())
        nvalues.append(value.copy())
    var made_one = meta_named_state(src[].record.nested_index[u], nkeys, nvalues)
    made.append(made_one)
    values[at].handles[j] = Int64(made_one)
    if j == 0:
        values[at].integer = Int64(made_one)
    values[at].nested[j] = tree_nested_of(Int64(made_one))


def _nested_set(keys: List[String], mut values: List[SchemaValue], key: String, value: SchemaValue,
                mut made: List[Int], base: Int) raises:
    """ONE nested key `a__b` = `value` (lane parity-large-c, G17): the nested estimator `a` (`_nested_target`) made
    again by name from its CURRENT settings with `b` set (core/meta_admit_result.mojo `meta_named_state`, the one
    construction every C state takes; scikit-learn's clone of the nested estimator, then its set_params), its handle
    put in `a`'s place in `values` (and its resolved nested description, core/member_param_tree.mojo
    `tree_nested_of`, as the C library resolves a handle it is given). A deeper key (`a__b__c`) sets `b__c` on `a`,
    which a META `a` takes as its own nested key in its construction's words. Once per nested key per candidate."""
    var target = _nested_target(keys, values, key)
    var at = target[0]
    var j = target[1]
    if at < 0:
        raise Error("ValueError: invalid native estimator parameter " + key)
    var h = Int(values[at].handles[j])
    var live = True
    try:
        _ = member_state_find(h)
    except:
        live = False
    if not live:
        _nested_set_kept(values, key, value, made, at, j, base, h)
        return
    var entry = member_state_find(h)
    ref nested_record = entry[].record
    if nested_record.index < 0:
        raise Error(_PENDING + "the nested estimator of '" + key + "' was not made by name, so it cannot be made "
            + "again with the key set: make it with mojolearn_estimator_new_named")
    # (the class's own name of an alias: core/member_param_aliases.mojo)
    var rest = schema_param_canonical(schema_estimator_ref(nested_record.index)[], String(key[byte=key.find("__") + 2:]))
    var nkeys = nested_record.keys.copy()
    var nvalues = nested_record.values.copy()
    var given = _at(nkeys, rest)
    if given >= 0:
        nvalues[given] = value.copy()
    else:
        nkeys.append(rest.copy())
        nvalues.append(value.copy())
    var handle = 0
    var library = entry[].library
    if library != MEMBER_STATE_LIBRARY:
        # lane meta-rest (item 1): a nested estimator the other library made (device='cpu' on a GPU library) is made
        # again BY THAT LIBRARY from these settings (core/member_meta_archive.mojo `meta_foreign_named`: its own nested
        # estimators' construction copies come with its record), so the candidate's admission takes it as it took the
        # first (lane meta-cross's foreign route); this library never constructs it with another library's device
        var settings = MemberSchemaRecord()
        settings.index = nested_record.index
        settings.name = nested_record.name.copy()
        settings.keys = nkeys.copy()
        settings.values = nvalues.copy()
        settings.nested_index = nested_record.nested_index.copy()
        settings.nested_stages = nested_record.nested_stages.copy()
        settings.nested_keys = nested_record.nested_keys.copy()
        settings.nested_values = nested_record.nested_values.copy()
        handle = meta_foreign_named(library, settings)
    else:
        handle = meta_named_state(nested_record.index, nkeys, nvalues)
    made.append(handle)
    values[at].handles[j] = Int64(handle)
    if j == 0:
        # lane w978a: the value's own int too (as `_nested_set_kept` and every other writer of a nested handle): a Bagging,
        # an AdaBoost, an RFE, a SelectFromModel and an IterativeImputer read the handle there, so in a grid over one an
        # `estimator__x` key was taken, reported in cv_results_ and best_params_, and never reached the estimator
        values[at].integer = Int64(handle)
    if j < len(values[at].nested):
        if library != MEMBER_STATE_LIBRARY:
            # the construction's description of that state kept, its handle the new one's (`tree_nested_of` answers
            # no estimator for another library's state)
            values[at].nested[j].handle = Int64(handle)
        else:
            values[at].nested[j] = tree_nested_of(Int64(handle))


def _nested_free(made: List[Int]):
    """The nested estimators `_nested_apply` made (lane parity-large-c, G17), or the scorer states of a refused read
    (lane lack-a3), freed whole, in their own library when another one made them (core/member_state_drop.mojo
    `member_state_free_made`). Never raises; nothing for a candidate without nested keys."""
    for i in range(len(made)):  # small-loop(the states one candidate made: one per nested key)
        member_state_free_made(made[i])


# ------------------------------------------------------------ THE FIT LABELS


# WHAT THE FIT'S ADMISSION HANDS THE C OWNER'S FIT: core/meta_admit.mojo `MetaAdmitFit` (lane p3-e0b: the struct
# that stood here as MetaSearchFit, one struct for every kind's fit-time admission; same fields and views).


struct _Labels(Movable):
    """A classifier fit's labels as the Python admission reads them (`labels`): their count, their kind as the
    metric doors read them (`_door_kind`: 1 integral, 2 strings, 0 another: a real), the class code of the label 1
    (`_positive_code`), the brier marks (`_brier_marks`), each label's word (`_label_words`) and each label's value
    as a float32 with its kind (`_label_values`: SCORER_LABEL_NUMBER, SCORER_LABEL_TEXT for a str float() converts,
    SCORER_LABEL_UNREAD for one it does not)."""
    var count: Int
    var kind: Int
    var one: Int
    var marks: Int
    var words: List[String]
    var values: List[Float32]
    var value_kinds: List[Int]
    # lane w35-core (wave34-core-causes, parity_a search row 7): a MULTI-OUTPUT classifier's per-output label words as
    # NumPy's `str` writes them (the raw text, an int, a float's `str`), output-major by class code: the words a
    # StratifiedShuffleSplit joins each target row from (ensemble/ensemble_member.mojo `_joined_rows`); empty otherwise
    var joined: List[String]
    # lane w941a: how many classes y itself holds, where `count` is of a frozen classifier's too (0: `count`)
    var seen: Int

    def __init__(out self):
        self.seen = 0
        self.count = 0
        self.kind = 1
        self.one = -1
        self.marks = 0
        self.words = List[String]()
        self.values = List[Float32]()
        self.value_kinds = List[Int]()
        self.joined = List[String]()


def _fit_labels(y: MemberMatrix, classes: Int, name: String, mut fit: MetaAdmitFit) raises -> _Labels:
    """The labels of this fit: class codes 0 .. classes-1 (an integer label set), or the caller's numeric or TEXT
    labels ENCODED ONCE (core/member_labels.mojo `member_labels_encode`, over the host's cores) into `fit` for the
    member fit (audit p3-e1c: the C fit encoded them twice, here and again in the member fit; the Python door
    encodes once). No y or no classes: none (the fit refuses in its words)."""
    var out = _Labels()
    if classes > 0:
        out.count = classes
        out.kind = 1
        out.one = 1 if classes > 1 else -1
        for i in range(classes):  # small-loop(the class codes, once per fit)
            out.words.append(String(i))
            out.values.append(Float32(Float64(i)))
            out.value_kinds.append(SCORER_LABEL_NUMBER)
            out.marks |= brier_mark_of(i, i)
        return out^
    if classes != MEMBER_CLASSES_LABELS or not y.given():
        return out^
    if y.cols > 1:
        # MULTI-OUTPUT labels (lane w22-meta; scikit-learn's search hands a multi-output estimator its 2-D y as
        # given): each output's column encoded on its own, ONCE (core/meta_admit.mojo `meta_admit_encode_outputs`,
        # the encode a MultiOutputClassifier's own fit runs), the rows x outputs codes and each output's class count
        # handed to the member fit, which scores every output (core/msel_search_run.mojo `y_cols`). Lane w27-core
        # (wave24-w24-audit item 3: a named scorer over a multi-output classifier was refused): each output's label
        # words and values follow, in output order (the RUN's per-output offsets by the class counts,
        # metrics/msel_scorer_run.mojo `_multi_floats`); `count` stays 0 (the one-output set's count, kind, label 1
        # and brier marks are words no multi-output row reads; `_candidate_checks` / `_candidate_cw` read the count)
        meta_admit_encode_outputs(y, name, fit)
        for j in range(len(fit.labels)):  # small-loop(the outputs, once per fit)
            _label_set(out, fit.labels[j], False)
        return out^
    meta_admit_encode(y, name, fit)  # the one encode of the fit-time admission (core/meta_admit.mojo)
    _label_set(out, fit.labels[0], True)
    return out^


def _fit_labels_there(route: DeviceRoute, y: MemberMatrix, name: String, mut fit: MetaAdmitFit) raises -> _Labels:
    """`_fit_labels` of one column of labels LENT FROM A DEVICE SLOT (audit w1090g; `y` a hand-off view, float32 or
    int32): coded where they lie by the library's one encoder run on the device (core/member_handed_y.mojo
    `handed_labels`, the launch a plain classifier's fit on a session's y makes), into a second slot that `fit` owns
    (`MetaAdmitFit.left`, `there`); the classes alone come home, which the admission reads below as it reads a host y's.
    Labels the encoder refuses come home for the host encoder's own words (`handed_labels`). No row of y on the host:
    lane w1090e's search read a y in a slot but its admission, which runs before it, read these labels at a host
    address. Once per fit of a classifier search given such a y. (Lane w1177: several columns too, each output's labels
    coded on their own and their words one output's after another, as `_fit_labels` lists them.)"""
    var out = _Labels()
    meta_admit_encode_there(route, y, name, fit)
    if y.cols > 1:
        for j in range(len(fit.labels)):  # small-loop(the outputs, once per fit)
            _label_set(out, fit.labels[j], False)
        return out^
    _label_set(out, fit.labels[0], True)
    return out^


@always_inline
def _takes_frozen(kind: Int) -> Bool:
    """The kinds whose `classes_` are their one estimator's and whose fit runs on y's classes beside them (lane w971a): a
    SelfTrainingClassifier and the threshold classifiers. Three compares."""
    return kind == META_SELF_TRAINING or kind == META_FIXED_THRESHOLD or kind == META_TUNED_THRESHOLD


def _frozen_level(entry: MemberStatePtr, mut known: List[MemberLabels], mut below: Int) raises:
    """What the search state `entry` is a search over, for `_frozen_known`: a FrozenEstimator, a Pipeline whose last step
    is one that every candidate keeps, or a self-training or a threshold classifier over either that every candidate keeps
    (`known`: the labels it was fitted on); another search that every candidate keeps
    (`below`: its state handle); anything else (neither written). One copy of its one nested plan for a Pipeline."""
    ref record = entry[].record
    if len(record.nested_index) != 1:
        return
    ref only = schema_estimator_ref(record.nested_index[0])[]
    if only.family != MEMBER_FAMILY_ENSEMBLE:
        return
    if only.kind == META_FROZEN:
        known = meta_plan_given_labels(meta_admit_handle(entry[].plan))
        return
    if meta_admit_search_serves(only):
        for k in range(len(record.grid_keys)):  # small-loop(the grid entries)
            if record.grid_keys[k] == "estimator" or record.grid_keys[k].startswith("estimator__"):
                return  # (a grid that gives the search below another estimator: y keeps its own classes)
        for k in range(len(record.keys)):  # small-loop(the search's named values)
            if record.keys[k] == "estimator" and record.values[k].kind == SCHEMA_VALUE_ESTIMATOR:
                below = Int(record.values[k].integer)
        return
    if _takes_frozen(only.kind):
        for k in range(len(record.grid_keys)):  # small-loop(the grid entries)
            if record.grid_keys[k] == "estimator" or record.grid_keys[k].startswith("estimator__"):
                return  # (a grid that changes the estimator below: each candidate's classes are compared with y's)
    var plans = meta_state_plans(entry[].state)
    if len(plans) == 1 and _takes_frozen(only.kind):
        known = meta_plan_frozen_answers(plans[0])
        return
    if len(plans) != 1 or not msel_keeps_classes(plans[0]) or not _grid_spares_last(record):
        return  # (a grid that gives the Pipeline another last step: y keeps its own classes)
    known = meta_plan_given_labels(meta_admit_handle(plans[0]))


def _frozen_known(entry: MemberStatePtr, mut deep: Bool) raises -> List[MemberLabels]:
    """The labels of the frozen classifier that every fit of the search state `entry` ends in, through the searches between
    them (`deep`: there are some; lane w965), or none. The searches below are held by the ones above and read under their
    own locks, as the nested admission reads them (`meta_search_fresh_plan`). Once per fit of a classifier search over a
    meta-estimator: one locked read of the classes, one locked read of each search between."""
    var known = List[MemberLabels]()
    var below = 0
    _frozen_level(entry, known, below)
    deep = below != 0
    for _ in range(_CARRIER_DEPTH):  # small-loop(the searches one inside another)
        if below == 0:
            break
        var inner = member_state_find_held(below)
        below = 0
        if inner[].library != MEMBER_STATE_LIBRARY:
            break  # (the other library made it, and fits it as it is)
        with ProcessLockScope(inner[].process_lock, inner[].record.mask, inner[].state_lock):
            _frozen_level(inner, known, below)
    return known^


#: How the meta-estimator that fits a search hands it y (`MetaHanded.how`, bits): class codes in place of the labels it
#: was given, and rows whose labels it takes from the search's own answers as it goes (a SelfTrainingClassifier).
comptime HANDS_CODES = 1
comptime HANDS_BOTH = 2


struct MetaHanded(Copyable, Movable):
    """What a meta-estimator hands the search it fits (lane w971): `classes` the classes that y's codes stand for (one
    list; none: it hands y as given, or its caller gave codes whose labels nobody knows) and `how` (HANDS_*)."""
    var classes: List[MemberLabels]
    var how: Int

    def __init__(out self):
        self.classes = List[MemberLabels]()
        self.how = 0


struct _FrozenWords(Movable):
    """What a search over a frozen classifier keeps of the comparison of its classes with y's (`_frozen_labels`): `kept` and
    `places` for its plan store entry (`MetaPlanSlot.search_kept`, `search_from`), `known` that classifier's classes. All
    empty for every other search."""
    var kept: List[Int]
    var places: List[Int]
    var known: List[MemberLabels]
    var scored: List[MemberLabels]  # the classes of both, where `kept` places the classifier's among them (one list)

    def __init__(out self):
        self.kept = List[Int]()
        self.places = List[Int]()
        self.known = List[MemberLabels]()
        self.scored = List[MemberLabels]()


def _class_rows(classes: MemberLabels) -> MemberMatrix:
    """A y of one row a class: all that a fit-time admission reads of a y of labels, whose rows its caller encoded once. A
    view: the caller names `classes` after the admissions that read it."""
    return MemberMatrix(Int(classes.text.unsafe_ptr()) if classes.is_text() else classes.address(), classes.count(), 1,
                        classes.dtype)


def meta_output_plan(base: MemberPlan, source: Int, j: Int, mut own: MetaAdmitFit, rows: Int, cols: Int,
                     fit_keys: List[String], fit_values: List[SchemaValue], owner: String,
                     keyed: Bool = False) raises -> MemberPlan:
    """Output `j` of a MultiOutputClassifier (or of a ClassifierChain, which seeds each fit it makes: `keyed`,
    `meta_search_handed_plan`'s) over a meta-estimator that reads the labels of its fit (scikit-learn fits a
    clone of it on each column of y): a search (`source`, its state; lane w965a), or any other over a search or a frozen
    classifier (`source` 0; `base` its plan: a self-training, a threshold classifier, a vote; lane w973), admitted as its
    own fit on that column is, its labels read once, from the output's classes (`own`, encoded by the caller: one row a
    class, which is all the admission reads of y). Where its estimator knows other classes (a frozen classifier's, or y's
    without the label -1), `own`'s classes, count and codes of the output become what it fits and answers. Once per output
    per fit: one admission; one pass over the rows, over the host's cores, only where the codes change. The caller owns the
    answer's entry."""
    var count = own.labels[j].count()
    var table = _class_rows(own.labels[j])
    var inner = MetaAdmitFit()
    var minted = MemberPlan()
    if source != 0:
        minted = meta_search_fresh_plan(source, table, MEMBER_CLASSES_LABELS, rows, cols, fit_keys, fit_values, inner,
                                        owner, keyed, True)
    else:
        var kind = Int(base.params[0])
        if (kind == META_FIXED_THRESHOLD or kind == META_TUNED_THRESHOLD) and count > 2:
            raise Error("ValueError: Only binary classification is supported. Unknown label type: multiclass")
        minted = base.copy()
        minted.params[1] = Float64(meta_carrier_copy_renewed(base, False, table, MEMBER_CLASSES_LABELS, rows, cols, fit_keys,
                                                             fit_values, owner, inner, True))
        try:
            meta_calibrated_folds(base, meta_admit_handle(minted), table, MEMBER_CLASSES_LABELS, rows, cols, fit_keys,
                                  fit_values, owner)
            var holder = 0
            if meta_plan_semi(minted, holder) == SEMI_BINARY and meta_unlabelled_class(own.labels[j]) >= 0:
                raise Error(meta_semi_binary_refusal(count))
            var kepts = List[List[Int]]()  # (one output: its calibration's entry is told)
            _ = meta_semi_admit(minted, inner, kepts)
            var known = meta_plan_frozen_answers(minted)
            if len(known) == 1 and len(inner.labels) == 1:
                inner.labels[0] = known[0].copy()  # (its codes stay: the member places them, `MetaPlanSlot.search_from`)
        except error:
            meta_admit_release(minted)
            raise error^
    if len(inner.labels) != 1 or meta_same_classes(inner.labels[0], own.labels[j]):
        return minted^
    meta_output_codes(own, j, inner.codes.copy())
    if j < len(own.counts):
        own.counts[j] = inner.labels[0].count()
    own.labels[j] = inner.labels[0].copy()
    return minted^


def _frozen_labels(entry: MemberStatePtr, name: String, joins: Bool, handed: MetaHanded, mut fit: MetaAdmitFit,
                   mut labels: _Labels) raises -> _FrozenWords:
    """A search over a FrozenEstimator classifier, over a Pipeline whose last step is one (lanes w937a, w941), or over
    another search over either (lane w965): scikit-learn's fit of each candidate leaves that classifier as it is, so the
    scores compare ITS labels with y's, and `classes_` are its own (`best_estimator_.classes_`), whatever classes y holds.
    So y is coded over the classifier's classes, and with a class the classifier never saw over the classes of both, sorted
    (lane w941a: scikit-learn scores such a row as one the classifier gets wrong): the answer is then [how many those are,
    the place of each of the classifier's among them] for the RUN (`MselSearchPlan.kept`). Over another search it is given
    whatever y holds: the RUN then hands that search y in these codes and codes no fold again, so the search below, which
    makes the same codes of the same y, scores what it scores alone. Empty in every other case.
    `joins`: whoever runs this fit leaves the classes to the search and takes codes of more classes than the fit's own (the
    search's own fit, a search around it, a selector of RFE's kind, a Pipeline whose last step alone reads y, a
    FixedThresholdClassifier, one output of a MultiOutputClassifier). Any other meta-estimator hands it y in codes of its
    own (lane w971): the classes they stand for, `handed`'s or y's, are placed among those of both here, once, and the
    search's fit reads them so (`places`); what the meta-estimator makes of the answers is compared after this
    (ensemble/meta_frozen_admit.mojo). `handed` with `joins`: the search around this one placed the codes already.
    Class codes whose labels nobody knows: nothing. Once per fit of a classifier search over a meta-estimator."""
    var words = _FrozenWords()
    if len(fit.labels) == 0 and len(handed.classes) != 1:
        return words^
    var known = List[MemberLabels]()
    var deep = False
    try:
        known = _frozen_known(entry, deep)
    except:
        return words^  # (no nested plan here: the other library made the base)
    if len(known) != 1:
        return words^
    if len(fit.labels) > 1:
        for j in range(len(fit.labels)):  # small-loop(the outputs of y)
            if not meta_same_classes(known[0], fit.labels[j]):
                raise Error(meta_frozen_refusal(name, "y has several outputs, and the frozen estimator answers one"))
        return words^
    words.known = known.copy()
    if not joins or len(handed.classes) == 1:
        var coded = len(handed.classes) == 1 and (handed.how & HANDS_CODES) != 0
        var own = handed.classes[0].copy() if len(handed.classes) == 1 else fit.labels[0].copy()
        if meta_same_classes(known[0], own):
            return words^
        if coded:
            own = meta_code_labels(own.count())  # (what scikit-learn's label encoder hands the search)
            if meta_same_classes(known[0], own):
                return words^
        var both = List[MemberLabels]()
        var kept = List[Int]()
        var places = List[Int]()
        meta_places_among(known[0], own, name, kept, places, both)
        if len(handed.classes) == 1 and (handed.how & HANDS_BOTH) != 0:
            # the y it hands the search from the second round on holds the labels predicted too, in y's type: scikit-learn's
            # transduction_, a copy of y, cuts a 0.5 to 0, and the search scores the 0.5 it predicts against that
            var where = List[Int]()
            var written = meta_labels_as(known[0], own, where)
            meta_places_among(written, own, name, kept, places, both)
            own = both[0].copy()
            meta_places_among(known[0], own, name, kept, places, both)
        labels = _Labels()
        _label_set(labels, both[0], True)
        labels.seen = own.count()
        words.scored = both^
        words.kept = kept^
        if not joins:
            words.places = places^
        return words^
    var held = List[Int]()
    var count = known[0].count()
    if not meta_same_classes(known[0], fit.labels[0]):
        var seen = fit.labels[0].count()
        var scored = List[MemberLabels]()
        scored.append(known[0].copy())
        if not meta_classes_as(known[0], fit, scored[0], held):
            raise Error("ValueError: mojolearn: " + name + ": y must hold classes the frozen estimator was fitted on")
        labels = _Labels()
        _label_set(labels, scored[0], True)
        labels.seen = seen
        count = scored[0].count()
        if len(held) > 0:
            words.scored = scored^
    if len(held) == 0 and deep:
        for c in range(count):  # small-loop(the classifier's classes, each its own place)
            held.append(c)
    if len(held) > 0:
        held.insert(0, count)
    words.kept = held^
    return words^


def _grid_spares_last(record: MemberSchemaRecord) -> Bool:
    """Whether the grid of a search over a Pipeline leaves its last step as it is (lane w941a): no key is `steps`, that step's
    name, or one of its parameters. Once per fit of a search over a Pipeline that ends in a frozen classifier."""
    var last = String("")
    for k in range(len(record.nested_keys[0])):  # small-loop(the Pipeline's named values)
        ref value = record.nested_values[0][k]
        if record.nested_keys[0][k] == "steps" and value.kind == SCHEMA_VALUE_ESTIMATOR_LIST and len(value.keys) > 0:
            last = value.keys[len(value.keys) - 1].copy()
    if last.byte_length() == 0:
        return False
    for k in range(len(record.grid_keys)):  # small-loop(the grid entries)
        ref key = record.grid_keys[k]
        if key == "steps" or key == last or key.startswith(last + "__"):
            return False
    return True


def _label_set(mut out: _Labels, labels: MemberLabels, one_output: Bool) raises:
    """One output's labels appended to `out` (lane w27-core: ONE BODY of the one-output fit's labels and of each output
    of a multi-output fit; was the one-output body only): each label's word, its float32 value and the value's kind;
    for the one-output set (`one_output`) also its count, the labels' kind, the code of label 1 and the brier marks.
    Once per fit, a pass over the output's classes."""
    var count = labels.count()
    if one_output:
        out.count = count
    if labels.is_text():
        if one_output:
            out.kind = 2
        for i in range(count):  # small-loop(the classes, once per fit)
            var item = labels.text_item(i)  # the class's bytes and its NUL
            var text = String("")
            if len(item) > 1:
                var bytes = Span(unsafe_ptr=Pointer[UInt8, ImmUntrackedOrigin](
                    unsafe_from_address=Int(item.unsafe_ptr())), length=len(item) - 1)
                text = String(from_utf8=bytes)
            _ = len(item)  # read through its address above: keep it alive past the copy
            out.words.append(schema_repr_text(text))
            if not one_output:
                out.joined.append(text)  # lane w35-core: NumPy's str of a str label is the text itself
            # `_label_values` (:5885-5897): a str label's float(label) when that converts (kind TEXT), else UNREAD
            # (the side raises NumPy's words over its repr). Audit p3-e1c: a regression scorer over TEXT labels was
            # refused in C (c_pending) where Python serves it
            var parsed = schema_parse_float(text)
            out.values.append(Float32(parsed.number) if parsed.ok else Float32(0.0))
            out.value_kinds.append(SCORER_LABEL_TEXT if parsed.ok else SCORER_LABEL_UNREAD)
        return
    if labels.dtype == MEMBER_I64:
        if one_output:
            out.kind = 1
        for i in range(count):  # small-loop(the classes, once per fit)
            var value = Int(bitcast[DType.int64](labels.words[i]))
            out.words.append(String(value))
            if not one_output:
                out.joined.append(String(value))  # lane w35-core: NumPy's str of an int label
            out.values.append(Float32(Float64(value)))  # float(label), then float32: Python's two roundings
            out.value_kinds.append(SCORER_LABEL_NUMBER)
            if one_output:
                out.marks |= brier_mark_of(value, i)
                if value == 1:
                    out.one = i
        return
    # float labels (integral values): NumPy floats, which the metric doors read as no integer label (kind 0), and
    # whose repr is NumPy's (`_label_words` keeps a real as it is: 'np.float64(1.0)')
    if one_output:
        out.kind = 0
    for i in range(count):  # small-loop(the classes, once per fit)
        var value = bitcast[DType.float64](labels.words[i])
        out.words.append("np.float64(" + schema_float_repr(value) + ")")
        if not one_output:
            out.joined.append(schema_float_repr(value))  # lane w35-core: np.float64's str ('1.0')
        out.values.append(Float32(value))
        out.value_kinds.append(SCORER_LABEL_NUMBER)
        if one_output and value == 1.0:
            out.one = i


def _label_values_of(labels: _Labels, mut sels: List[Int32], mut shared_from: Int, mut opts: MselScorerOptions):
    """A scorer row's label value words (`opts.lv_from` / `lv_n`): two int32 words per label, its float32 value's bits
    and its kind; an UNREAD label's value word names its label word (the label's index: metrics/msel_scorer_run.mojo
    `_many_side` reads it so; `_label_numbers` reads the label word by the class code and no value word). Written
    into `sels` by the first row that needs them (`shared_from` -1 until then) and shared by every later row (each
    row's word group copies them, core/msel_scorer_words.mojo `msel_scorer_group_words`). ONE BODY of the regression
    rows', hinge's and the multi-output rows' label values (lane w27-core: was two copies in `_scorers`, one per row).
    Once per scorer row per fit; the pass over the labels once per fit."""
    if shared_from < 0:
        shared_from = len(sels)
        for i in range(len(labels.values)):  # small-loop(the fit labels' values, once per fit)
            if labels.value_kinds[i] == SCORER_LABEL_UNREAD:
                sels.append(Int32(i))
            else:
                sels.append(bitcast[DType.int32](labels.values[i]))
            sels.append(Int32(labels.value_kinds[i]))
    opts.lv_from = shared_from
    opts.lv_n = len(labels.values)


def _labels_chosen(labels: _Labels, given: SchemaValue, row: MselScorer, classifier: Bool, several: Bool, name: String,
                   mut sels: List[Int32], mut opts: MselScorerOptions) raises:
    """A make_scorer's `labels` in a search (lane w1073; it was refused, though the rows score a chosen list), as a scorer
    called on an estimator reads it (model_selection/msel_scorer_call.mojo `_selected`): among the fit's labels their class
    codes, one that is no label one more code, which no row holds; of several outputs the columns an averaged label row
    scores. In their order where the metric answers or checks it, else sorted, as the probability metrics read them. A metric
    with no `labels`, and targets that are no labels, refuse the keyword. Once per scorer given one per fit."""
    var form = msel_scorer_label_row(row)
    if form == 1:
        return  # (average='binary' reads none)
    var items = List[SchemaValue]()
    for i in range(len(given.texts)):  # small-loop(the caller's labels)
        items.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, given.texts[i].copy()))
    if given.kind == SCHEMA_VALUE_TEXT and len(items) == 0:
        items.append(given.copy())
    for i in range(len(given.exact)):  # small-loop(the caller's labels)
        items.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, given.exact[i], String("")))
    for i in range(len(given.numbers) if len(items) == 0 else 0):  # small-loop(the caller's labels)
        items.append(SchemaValue(SCHEMA_VALUE_FLOAT, given.numbers[i], String("")))
    var takes = classifier and (form == 2 or (not several and (row.family == _F_KAPPA or msel_scorer_takes_labels(row))))
    if not takes or len(items) == 0:
        raise msel_scorer_unserved(name, "labels")
    opts.sel_from = len(sels)
    opts.sel_n = len(items)
    if several:
        for i in range(len(items)):  # small-loop(the caller's labels: columns)
            if items[i].kind == SCHEMA_VALUE_TEXT:
                raise Error("TypeError: labels must use the same type as the targets")
            sels.append(Int32(items[i].integer) if items[i].kind == SCHEMA_VALUE_INT else Int32(Int(items[i].number)))
        return
    var codes = List[Int32](capacity=len(items))
    var absent = 0
    for i in range(len(items)):  # small-loop(the caller's labels)
        if (items[i].kind == SCHEMA_VALUE_TEXT) != (labels.kind == 2):
            raise Error("TypeError: labels must use the same type as the targets")
        var code = _pos_code(labels, items[i])
        if code < 0:
            code = labels.count + absent
            absent += 1
        codes.append(Int32(code))
    var scores = msel_scorer_float_proba(row)
    if scores and absent > 0:
        raise Error("ValueError: The number of classes in labels is different from that in y_prob. Classes found in labels: "
                    + String(len(items)))
    if scores and row.family != _F_ROC and row.family != _F_TOP_K:
        sort(codes)
    for i in range(len(codes)):  # small-loop(the caller's labels)
        sels.append(codes[i])


def _multi_target_type(fit: MetaAdmitFit) -> String:
    """scikit-learn 1.9's `type_of_target` of a multi-output classifier's labels (lane w22-meta): 'multilabel-indicator'
    when every output's labels are numbers within {0, 1}, else 'multiclass-multioutput' (TEXT labels included). Once
    per refusal: a pass over each output's classes."""
    for j in range(len(fit.labels)):  # small-loop(the outputs)
        ref labels = fit.labels[j]
        if labels.is_text():
            return String("multiclass-multioutput")
        for c in range(labels.count()):  # small-loop(one output's classes)
            var value = Float64(Int(bitcast[DType.int64](labels.words[c]))) if labels.dtype == MEMBER_I64 else (
                bitcast[DType.float64](labels.words[c]))
            if value != 0.0 and value != 1.0:
                return String("multiclass-multioutput")
    return String("multilabel-indicator")


# ------------------------------------------------------------ THE SCORERS


struct _Scoring(Movable):
    """The scorers' words of one fit (`_admit_search` :4338-4881): codes, positive words, options, the selection
    words, the extra label words, the candidates' needs and the flags the plan entry needs."""
    var codes: List[Int]
    var positives: List[Int]
    var options: List[MselScorerOptions]
    var sels: List[Int32]
    var extra: List[String]
    var needs: Int
    var own_score: Int
    var own_row: Bool
    var cluster_entry: Bool
    var all_missing: Bool

    def __init__(out self):
        self.codes = List[Int]()
        self.positives = List[Int]()
        self.options = List[MselScorerOptions]()
        self.sels = List[Int32]()
        self.extra = List[String]()
        self.needs = 0
        self.own_score = -1
        self.own_row = False
        self.cluster_entry = False
        self.all_missing = False


def _has_op(ne: SchemaEstimator, op: Int) -> Bool:
    """The base CLASS has the method of member operation `op` (Python's hasattr of predict / predict_proba /
    decision_function / score: the schema lists every public method of the class)."""
    for m in range(len(ne.methods)):  # small-loop(the class's methods)
        if ne.methods[m].op == op:
            return True
    return False


def _op_name(op: Int) -> String:
    if op == MEMBER_OP_PREDICT_PROBA:
        return String("predict_proba")
    if op == MEMBER_OP_DECISION:
        return String("decision_function")
    return String("predict")


def _scorers(e: SchemaEstimator, ne: SchemaEstimator, settings: _Settings, classifier: Bool, labels: _Labels,
             multi_y: Bool) raises -> _Scoring:
    """The scorer loop of `_admit_search` (:4404-4872) for named scorers: each name's row by the class's
    decision_function (`msel_scorer_code`), a class with none of its response methods scored by a stand-in row
    whose refusal word raises scikit-learn's AttributeError per side (`_response_refusal`), the positive word of the
    binary label rows, average_precision and brier from the fit labels, a regression row on a classifier with the
    labels' values, a non-classifier's pos_label 1 (`_float_positive`); and scoring None (`_own_score`, the class's
    `score`, `_no_score_refusal`)."""
    var out = _Scoring()
    out.needs = MEMBER_CAN_FIT | MEMBER_CAN_PREDICT
    if classifier:
        out.needs |= MEMBER_CAN_CLASSIFIER
    # the label words the extra words follow (a multi-output fit's: every output's, `_fit_labels`)
    var n_labels = len(labels.words) if classifier else 0
    if len(settings.names) == 0:
        # SCORING None (:4363-4382): the class's own score
        out.own_score = _own_score(ne, classifier)
        out.positives.append(-1)
        if not classifier:
            out.needs &= ~MEMBER_CAN_PREDICT
        return out^
    # A MULTI-OUTPUT CLASSIFIER (`multi_lab` :4388; lane w27-core, wave24-w24-audit item 3: was refused here as
    # `_MULTI_OUTPUT_PENDING`): every row reads each output's label values (`_label_value_sels`, written once below
    # and shared by the rows), as the RUN scores such a side: a regression row over the labels' values
    # (`_multi_label_regression`), a probability row by the fold's held classes (`_multi_classes`), a label row in
    # scikit-learn's words over the two sides' target types (`_multi_output_refusal`)
    var shared_from = -1  # where the labels' value words sit in `out.sels`: written once per fit, every row reads them
    var has_decision = _has_op(ne, MEMBER_OP_DECISION)
    out.all_missing = True
    # w31-pa (box run 0098, parity_a search row 16: a make_scorer(response_method='transform') search over
    # StandardScaler refused "'StandardScaler' object has no attribute 'predict'"): a candidate needs predict only
    # when a scorer row reads it (a predict row, or a stand-in row's accuracy / r2 over predict); a transform /
    # predict_proba / decision_function row does not (scikit-learn's `_check_response_method` asks the scorer's own)
    var predicts = False
    for j in range(len(settings.names)):  # driver-loop: over the scorers (once per fit)
        ref name = settings.names[j]
        _scorer_known(name)
        # a make_scorer spec's forced response (audit-p3-f8 MERGE NOTE 4): checked as a single-op row
        var forced = settings.spec_decision[j] if j < len(settings.spec_decision) else -1
        var wants = has_decision if forced < 0 else forced == 1
        var code = msel_scorer_code(name, wants)
        if code < 0:
            code = msel_scorer_code(name, not wants)
        var row = msel_scorer_row(code)
        # the scorer's response methods (`_response_method`: the dual rows read decision_function, else
        # predict_proba) and whether the CLASS has one (`_response_refusal`)
        var dual = forced < 0 and (code != msel_scorer_code(name, not has_decision))
        # lane doors-meta P2 / D9: a spec's response other than its row's (resolved here against the class, the
        # door's `msel_scorer_response`: the first of its names the class has) and a spec refused per score through a
        # stand-in row (its response asked first, as the door's `_response_refusal` did, :4412-4420)
        var spec_at = j < len(settings.spec_resp_mode)
        var mode = settings.spec_resp_mode[j] if spec_at else 0
        var stand_in = settings.spec_stand[j] if spec_at else False
        var method = String("")
        var lacked = String("")
        if mode != 0 or stand_in:
            method = _first_method(ne, settings.spec_responses[j])
            if method.byte_length() == 0:
                lacked = _lacked_words(ne, settings.spec_responses[j])
        elif dual:
            if not _has_op(ne, MEMBER_OP_DECISION) and not _has_op(ne, MEMBER_OP_PREDICT_PROBA):
                lacked = ("AttributeError: " + ne.name + " has none of the following attributes: decision_function, "
                    + "predict_proba.")
        elif not _has_op(ne, row.op):
            lacked = "AttributeError: " + ne.name + " has none of the following attributes: " + _op_name(row.op) + "."
        if lacked.byte_length() == 0 and stand_in:
            out.all_missing = False
            lacked = settings.spec_refusal[j].copy()  # D9: the keyword's refusal, per score (door :4417-4420)
        if lacked.byte_length() > 0:
            # THE STAND-IN ROW (:4427-4451): accuracy (r2 for a regressor) over predict, its refusal word per side
            var stand = SCORER_ACCURACY if classifier else msel_scorer_code(String("r2"), False)
            var ropts = MselScorerOptions()
            ropts.refuse_word = n_labels + len(out.extra)
            out.extra.append(lacked^)
            out.codes.append(stand)
            out.positives.append(-1)
            out.options.append(ropts)
            predicts = True  # the stand-in row reads predict
            continue
        out.all_missing = False
        var opts = settings.spec_opts[j] if j < len(settings.spec_opts) else MselScorerOptions()
        var label_values = False  # lane doors-meta P2: hinge over predicted labels reads their values
        if mode != 0:
            # lane doors-meta P2 (door :4463-4524): the resolved response against the row's own
            var wanted = _op_name(row.op)
            if method != wanted:
                var op = _method_op(method)
                if row.op == MEMBER_OP_PREDICT and msel_scorer_regression(row):
                    # a regression row over the make_scorer's own response (`resp_any`): that answer's columns
                    # (predict_log_proba: the probabilities logged, `opts.log`; transform: the member's block)
                    opts.resp = op
                    opts.log = method == "predict_log_proba"
                    row.op = op
                else:
                    opts.wrong = True  # the metric over that answer (metrics/msel_scorer_other.mojo)
                    opts.resp = op
                    opts.log = method == "predict_log_proba"
                    row.op = op
                    label_values = classifier  # (the labels as numbers: what the metric compares the answer with)
        if label_values or multi_y:
            # lane w3f3-b (door :4494-4501): hinge_loss over predicted labels scores their values; every row of a
            # multi-output classifier reads its outputs' label values (above)
            _label_values_of(labels, out.sels, shared_from, opts)
        if spec_at:
            # lane doors-meta D9: a keyword refused per score (door :4572-4574), then average=None / raw_values'
            # scorer words (door :4538-4543, :4557-4564): the multi-metric key, else str(scorer)
            if settings.spec_refusal[j].byte_length() > 0 and opts.refuse_word < 0:
                opts.refuse_word = n_labels + len(out.extra)
                out.extra.append(settings.spec_refusal[j].copy())
            if settings.spec_avg_none[j] or (opts.mo == 1 and opts.none_word < 0):
                opts.none_word = n_labels + len(out.extra)
                if settings.many:
                    out.extra.append(settings.keys[j].copy() if j < len(settings.keys) else name.copy())
                else:
                    out.extra.append(settings.spec_shown[j].copy())
            if settings.spec_labels[j].kind != SCHEMA_VALUE_NONE:
                _labels_chosen(labels, settings.spec_labels[j], row, classifier, multi_y, name, out.sels, opts)
            if settings.spec_weights[j].kind != SCHEMA_VALUE_NONE:
                msel_scorer_weights_into(settings.spec_weights[j], out.sels, opts)
        var pos_given = settings.spec_pos_given[j] if spec_at else False
        var positive = -1
        if not classifier and msel_scorer_cluster(row):
            pass  # a clusterer scored by a clustering scorer (:4639-4640)
        elif classifier and msel_scorer_regression(row):
            # A REGRESSION SCORER ON A CLASSIFIER (:4641-4648, `_label_values` :5873-5897): each fit label's value
            # and its kind, two words each (a TEXT label: its float() value, or UNREAD)
            _label_values_of(labels, out.sels, shared_from, opts)
        elif not classifier and msel_scorer_float_labels(row):
            pass  # a label scorer on a non-classifier (:4649-4655): each side checks its targets
        elif msel_scorer_regression(row) == classifier:
            # a probability or decision row on a non-classifier whose class has the method (:4656-4679)
            if not msel_scorer_float_proba(row):
                raise Error("RuntimeError: search admission invariant: a non-classifier's probability or decision "
                    + "row is no row `_float_proba_value` reads")
        if msel_scorer_cluster_entry(row):
            out.cluster_entry = True
        var positive_kind = msel_scorer_positive_kind(row)
        var float_proba = not classifier and msel_scorer_float_proba(row)
        # audit doors-meta: the pos value read as an owned copy (SchemaValue is Copyable only: a conditional
        # expression over a borrowed element and a local does not copy implicitly, AGENTS.md part 6)
        var float_pos = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
        if pos_given and (float_proba or (not classifier and msel_scorer_positive(row))):
            float_pos = settings.spec_pos[j].copy()
        if float_proba:
            if msel_scorer_ap(row) or ((msel_scorer_brier(row) or msel_scorer_d2_proba(row)) and pos_given):
                positive = _float_positive(opts, n_labels, out.extra, pos_given, float_pos)
        elif not classifier and msel_scorer_positive(row):
            positive = _float_positive(opts, n_labels, out.extra, pos_given, float_pos)
        elif positive_kind == SCORER_POSITIVE_LABEL_ONE and pos_given:
            # A MAKE_SCORER's pos_label on a binary label row or average_precision (lane doors-meta P2; door
            # :4709-4758): its class code, a float one refused per side by the binary rows (`pos_float`), one that is
            # no label absent (or of the other kind) with its words
            ref pos = settings.spec_pos[j]
            var ap = msel_scorer_ap(row)
            if ap and labels.count > 2 and not _pos_is_one(pos):
                opts.wmode = 1  # more than two classes refuse a pos_label other than 1, per side (door :4715-4722)
            opts.pos_given = True
            positive = _pos_code(labels, pos)
            var pos_kind = _pos_kind(pos)
            opts.pos_float = pos_kind == 0 and not ap
            if labels.kind == 0 and positive < 0:
                positive = SCORER_POSITIVE_MIXED
            elif positive >= 0:
                if pos.kind == SCHEMA_VALUE_FLOAT:
                    opts.pos_word = n_labels + len(out.extra)
                    out.extra.append(_pos_str(pos))
            else:
                var same_kind = pos_kind == 0 or pos_kind == labels.kind
                positive = SCORER_POSITIVE_ABSENT if (same_kind or ap) else SCORER_POSITIVE_KIND
                opts.pos_word = n_labels + len(out.extra)
                out.extra.append(_pos_text(pos))
        elif positive_kind == SCORER_POSITIVE_LABEL_ONE:
            # the binary label rows' and average_precision's pos_label=1 (:4700-4772)
            positive = labels.one
            if labels.kind == 0 and positive < 0:
                positive = SCORER_POSITIVE_MIXED
            elif positive < 0 and (msel_scorer_positive(row) or labels.count == 2):
                positive = SCORER_POSITIVE_ABSENT if labels.kind == 1 else SCORER_POSITIVE_KIND
        elif positive_kind == SCORER_POSITIVE_MARKS:
            positive = labels.marks  # 'neg_brier_score' / the D^2 probability scores (:4773-4777)
            if pos_given:
                # a given pos_label (lane doors-meta P2; door :4779-4809): its class code; none of a binary member's
                # labels: scikit-learn's refusal per side with its words; more than two labels: the marks stay
                ref pos = settings.spec_pos[j]
                var pcode = _pos_code(labels, pos)
                if labels.kind == 0 and pcode < 0:
                    positive = SCORER_POSITIVE_MIXED
                elif pcode >= 0 or labels.count <= 2:
                    positive = pcode if pcode >= 0 else SCORER_POSITIVE_ABSENT
                    opts.pos_given = True
                    opts.pos_float = pos.kind == SCHEMA_VALUE_FLOAT
                    if pcode < 0:
                        opts.pos_word = n_labels + len(out.extra)
                        out.extra.append(_pos_str(pos))
        out.codes.append(code)
        out.positives.append(positive)
        out.options.append(opts)
        if row.op == MEMBER_OP_PREDICT_PROBA:
            out.needs |= MEMBER_CAN_PREDICT_PROBA
        elif row.op == MEMBER_OP_DECISION:
            out.needs |= MEMBER_CAN_DECISION
        elif row.op == MEMBER_OP_TRANSFORM:
            out.needs |= MEMBER_CAN_TRANSFORM  # lane doors-meta P2: a regression row over transform's block
        else:
            predicts = True
    if not predicts:
        out.needs &= ~MEMBER_CAN_PREDICT
    if out.all_missing:
        out.needs &= ~MEMBER_CAN_PREDICT  # every scorer lacks its response (:4878-4881): the units are only fitted
    return out^


def _float_positive(mut opts: MselScorerOptions, n_labels: Int, mut extra: List[String], given: Bool,
                    pos: SchemaValue) -> Int:
    """`_float_positive` (:5770-5793): a binary label row's (or average_precision's) pos_label on a non-classifier,
    1 or the make_scorer's (lane doors-meta P2: `given`, `pos`), read ONCE: its value as `param`, its str() one more
    label word; a string answers SCORER_POSITIVE_KIND, None `pos_float`; else the side finds its code among the float
    targets (SCORER_POSITIVE_ABSENT)."""
    opts.pos_given = given
    opts.param_word = n_labels + len(extra)
    if not given:
        opts.param = 1.0
        extra.append(String("1"))
        return SCORER_POSITIVE_ABSENT
    extra.append(_pos_str(pos))
    var kind = _pos_kind(pos)
    if kind == 2:
        return SCORER_POSITIVE_KIND
    if kind == 1:
        opts.param = Float64(pos.integer)
    elif pos.kind == SCHEMA_VALUE_FLOAT:
        opts.param = pos.number
    else:
        opts.pos_float = True
        opts.pos_given = True
    return SCORER_POSITIVE_ABSENT


def _pos_kind(pos: SchemaValue) -> Int:
    """A pos_label's kind as the metric doors read it (door `_value_kind` :5700): 1 integral (an int or a bool), 2 a
    string, 0 any other (a real, None)."""
    if pos.kind == SCHEMA_VALUE_INT or pos.kind == SCHEMA_VALUE_BOOL:
        return 1
    if pos.kind == SCHEMA_VALUE_TEXT:
        return 2
    return 0


def _pos_is_one(pos: SchemaValue) -> Bool:
    """`pos_label == 1` by value (1, 1.0, True)."""
    if pos.kind == SCHEMA_VALUE_INT or pos.kind == SCHEMA_VALUE_BOOL:
        return pos.integer == 1
    return pos.kind == SCHEMA_VALUE_FLOAT and pos.number == 1.0


def _pos_str(pos: SchemaValue) -> String:
    """str(pos_label) (the door's f-strings)."""
    if pos.kind == SCHEMA_VALUE_NONE:
        return String("None")
    if pos.kind == SCHEMA_VALUE_BOOL:
        return String("True") if pos.integer != 0 else String("False")
    if pos.kind == SCHEMA_VALUE_INT:
        return String(pos.integer)
    if pos.kind == SCHEMA_VALUE_FLOAT:
        return schema_float_repr(pos.number)
    return pos.text.copy()


def _pos_text(pos: SchemaValue) -> String:
    """A pos_label's label word as the refusals print it (door `_pos_text` :5758-5768): an integer's repr (a bool as
    its int), a string's repr, anything else as str() prints it."""
    if pos.kind == SCHEMA_VALUE_INT or pos.kind == SCHEMA_VALUE_BOOL:
        return String(pos.integer)
    if pos.kind == SCHEMA_VALUE_TEXT:
        return schema_repr_text(pos.text)
    return _pos_str(pos)


def _pos_code(labels: _Labels, pos: SchemaValue) -> Int:
    """The class code of the label equal to `pos` among the fit's labels (door `_label_code` :6166, Python's ==),
    -1 none: an int / bool against integral labels by their words, a number against real labels by value, a str
    against str labels by its repr."""
    for i in range(labels.count):  # small-loop(the fit's labels, once per admission)
        if pos.kind == SCHEMA_VALUE_TEXT:
            if labels.kind == 2 and labels.words[i] == schema_repr_text(pos.text):
                return i
        elif pos.kind == SCHEMA_VALUE_INT or pos.kind == SCHEMA_VALUE_BOOL:
            if labels.kind != 2 and Float64(labels.values[i]) == Float64(pos.integer):
                return i
        elif pos.kind == SCHEMA_VALUE_FLOAT:
            if labels.kind != 2 and Float64(labels.values[i]) == pos.number:
                return i
    return -1


def _method_op(method: String) -> Int:
    """The member operation of a response method name (-1: none the scorers read)."""
    if method == "predict":
        return MEMBER_OP_PREDICT
    if method == "predict_proba" or method == "predict_log_proba":
        return MEMBER_OP_PREDICT_PROBA
    if method == "decision_function":
        return MEMBER_OP_DECISION
    if method == "transform":
        return MEMBER_OP_TRANSFORM
    return -1


def _first_method(ne: SchemaEstimator, names: List[String]) -> String:
    """scikit-learn's `_check_response_method`: the first of `names` the class has ("" none)."""
    for i in range(len(names)):  # small-loop(the scorer's response names)
        var op = _method_op(names[i])
        if op >= 0 and _has_op(ne, op):
            return names[i].copy()
    return String("")


def _lacked_words(ne: SchemaEstimator, names: List[String]) -> String:
    """`_check_response_method`'s AttributeError when the class has none of `names`."""
    var text = "AttributeError: " + ne.name + " has none of the following attributes: "
    for i in range(len(names)):  # small-loop(the scorer's response names)
        text += ("" if i == 0 else ", ") + names[i]
    return text + "."


def _no_score_refusal(ne: SchemaEstimator) raises:
    """`_no_score_refusal` (:5490-5501): scoring None on a class with no `score`, in scikit-learn's words, raised
    BEFORE the candidates are drawn (`check_scoring` in the search's `_get_scorers`; the door calls it at :4285, before
    `_search_prepare`). The estimator's repr is its class name with '()' (RESULT doubt: Python prints its full repr
    with the non-default parameters)."""
    if not _has_op(ne, MEMBER_OP_SCORE):
        raise Error("TypeError: If no scoring is specified, the estimator passed should have a 'score' method. The "
            + "estimator " + ne.name + "() does not.")


def _own_score(ne: SchemaEstimator, classifier: Bool) raises -> Int:
    """`_no_score_refusal` (:5490-5501) then `_own_score` (:5457-5487): a class with no `score` is refused in
    scikit-learn's words; a nested search scores by its own scorer (its member's score); a classifier or an outlier
    detector by the accuracy of its predict, a regressor (an RFE over one) by its R^2; any other class by its
    member's score."""
    _no_score_refusal(ne)
    if ne.family == MEMBER_FAMILY_ENSEMBLE and (ne.kind == META_SEARCH_CLASSIFIER or ne.kind == META_SEARCH_REGRESSOR):
        return _OWN_MEMBER
    if classifier:
        return _OWN_ACCURACY
    if ne.role == SCHEMA_ESTIMATOR_REGRESSOR:
        return _OWN_R2
    if ne.role == SCHEMA_ESTIMATOR_OUTLIER_DETECTOR:
        return _OWN_ACCURACY
    if ne.family == MEMBER_FAMILY_ENSEMBLE and (ne.kind == META_RFE_CLASSIFIER or ne.kind == META_RFE_REGRESSOR):
        # an RFE over a regressor scores its estimator's R^2 on the kept columns (:5485-5486; audit p3-e1c: this
        # case was missing, so a C search over an RFE without the score op was refused as _OWN_MEMBER)
        return _OWN_R2
    return _OWN_MEMBER


# ------------------------------------------------------------ THE CANDIDATES' ADMISSION


def _nested_checks_off(mut record: MemberSchemaRecord):
    """The base's fit-stage checks kept at construction (`member_host_nested_fit`) are NOT the fit's: a search
    checks each CANDIDATE's values (a grid may replace a base value its fit would refuse), so the base's stages are
    switched off (its index, keys and values stay: every fit admission reads them). Once per fit."""
    for n in range(len(record.nested_stages)):  # small-loop(the search's one nested estimator)
        record.nested_stages[n] = 0


def _candidate_checks(ne: SchemaEstimator, keys: List[String], values: List[SchemaValue], rows: Int, cols: Int,
                      classes: Int, y_given: Bool) raises:
    """A candidate's own refusals where its fit raises them (the Python admission admits each candidate at the
    search's fit, `member_leaf_admit_labeled` raising its family's words): its fit, fit_x, fit_xy and fit_data
    stages against this fit's X shape and classes. Once per candidate per fit."""
    var at = SchemaAt()
    at.input_y = y_given
    schema_check_at(ne, keys, values, SCHEMA_STAGE_FIT, True, at)
    at.n_samples = rows
    at.n_features = cols
    schema_check_at(ne, keys, values, SCHEMA_STAGE_FIT_X, True, at)
    schema_check_at(ne, keys, values, SCHEMA_STAGE_FIT_XY, True, at)
    if classes > 0:
        at.classes = classes
    schema_check_at(ne, keys, values, SCHEMA_STAGE_FIT_DATA, True, at)


def _candidate_cw(mut nested: MetaNested, keys: List[String], values: List[SchemaValue], fit: MetaAdmitFit,
                  handed: MetaHanded, encoded: Bool, count: Int) raises:
    """A candidate's class_weight DICT (lane nested-meta P3 b) over the labels this fit hands it: the encoded labels
    (`fit.labels`, a fit on labels), those a self-training hands the search in its codes (`handed`), or the codes 0 ..
    count-1 (a fit on class codes; `encoded`: cross_val_predict's by a method of probabilities, which codes y first),
    matched as the standalone fit matches them (core/member_host_door.mojo `member_host_cw_codes_spec`), written as the
    tree families' option table or the MEMBER_CW_GIVEN words on the candidate's plan (every fold fit and the refit lend
    them). The plan keeps the dict by class code, for the table of a fold that lacks a class
    (model_selection/msel_search_run.mojo). Nothing for a candidate without (two compares)."""
    if not member_plan_cw_dict(nested.plan):
        return
    var known = List[MemberLabels]()  # the labels the codes stand for (none: the codes themselves)
    if fit.encoded():
        if not encoded and len(fit.labels) == 1:
            known.append(fit.labels[0].copy())
    elif len(handed.classes) == 1 and (handed.how & HANDS_CODES) == 0 and handed.classes[0].count() == count:
        known.append(handed.classes[0].copy())
    if len(known) == 1:
        var given = member_nested_class_dict(keys, values)  # (its class_weight dict, or a DummyClassifier's constant)
        var names = List[String]()
        var spec = member_host_cw_codes_spec(given, known[0], names)
        nested.plan.cw_keys = spec^
        nested.plan.cw_names = names^
    member_plan_cw_table(nested.plan, count)


def _candidate_nested(ne: SchemaEstimator, index: Int, keys: List[String], values: List[SchemaValue],
                      base_cv: List[MselSplitSpec]) raises -> MetaNested:
    """One leaf candidate cloned from the base's schema estimator with its parameters (`msel_native_clone` +
    `msel_native_set_params`; their set_params check, the construct stage, ran for every candidate before the
    scorers: `meta_search_renew`), the staged NEW words of this library's route (as `member_host_new_named` packs
    them), its family union and kind-exact mask (core/meta_admit.mojo `meta_nested_of_plan`). Its fit options and
    flags are carried on its plan, and call-stage options and lent arrays refused, as for a nested handle."""
    var packed = schema_words_staged_on(ne, keys, values)
    # its lent array words (lane nested-meta P3 a3, was refused META_NESTED_AUX): the candidate's own float32 copy (a
    # grid value of an array parameter included), as a state by name makes it (core/member_host_door.mojo
    # `member_host_aux_admit`); the search's plan store entry owns it for this fit and lends it to every fold fit
    var aux = List[Float32]()
    var aux_parts = List[Int]()
    member_host_aux_admit(ne, packed, aux, aux_parts)
    var plan = member_route(ne.family, ne.kind, packed.device, MEMBER_ROUTE_MODE_DEFAULT, -1)
    member_route_words(ne.family, ne.kind, plan, packed.words)
    var words = List[Float64]()
    swap(words, packed.words)
    plan.params = words^
    # one body with a nested handle's (audit doors-meta G: the candidate's fit option words and flags, its grid
    # values' included, carried on its plan to every fold fit; a call-stage word or a fit-word class_weight dict
    # refused in words, as before; lane sfix-meta's tree rule kept: zero words and the schema flags are none)
    meta_nested_carry(plan, ne.family, ne.name, packed.fit_words, packed.fit_flags, packed.call_words, keys, values, 0)
    plan.classes = 0
    var nested = meta_nested_of_plan(plan^)
    nested.type_classifier = ne.role == SCHEMA_ESTIMATOR_CLASSIFIER
    nested.index = index
    nested.name = ne.name.copy()
    nested.keys = keys.copy()
    nested.values = values.copy()
    if len(aux_parts) > 0:
        meta_nested_lend(nested, aux^, aux_parts, ne.role, ne.aux_eval_x)  # lane nested-meta P3 a3
    # its cv splitter (lane w32-meta, THE NESTED CV SPLITTER; parity_a members rows 6, 7: a RidgeCV /
    # LogisticRegressionCV candidate with cv=listed folds lost them): the base's (`meta_base_cv`), or a grid's, read from
    # the candidate's live splitter handle; a few family compares for every other candidate
    try:
        meta_nested_cv(nested, ne.family, keys, values, base_cv)
    except error:
        meta_nested_release(nested)
        raise error^
    return nested^


def _seeds_named(cand_values: List[List[SchemaValue]]) -> Bool:
    """Whether a candidate's values name a RandomStream given as a seed (core/seed_stream.mojo `seed_marked`). One
    compare per value, once per fit."""
    for c in range(len(cand_values)):  # small-loop(the candidates)
        for k in range(len(cand_values[c])):  # small-loop(one candidate's named values)
            if seed_marked(cand_values[c][k]):
                return True
    return False


def _seed_fit_named(ne: SchemaEstimator, cand_keys: List[List[String]], cand_values: List[List[SchemaValue]],
                    slots: List[MetaNested], meta: Bool) raises -> List[List[Int]]:
    """The streams each candidate's fits draw from, in its order: a plain estimator's, those its values name
    (core/seed_fit_words.mojo `seed_fit_streams`); a META base's, those its plan store entry lists below it
    (ensemble/ensemble_member.mojo `meta_plan_seed_streams`, which every fit of it is given one seed each of). Empty
    lists for a search given no stream."""
    var named = List[List[Int]](capacity=len(slots))
    for c in range(len(slots)):  # small-loop(the candidates)
        if not meta:
            named.append(seed_fit_streams(ne, cand_keys[c], cand_values[c]) if c < len(cand_values) else List[Int]())
        else:
            named.append(_meta_streams(slots[c]))
    return named^


def _meta_streams(slot: MetaNested) -> List[Int]:
    """The streams below a META candidate's plan store entry (`meta_plan_seed_streams`); empty for an entry of the
    other library of the process (never read here) or one this library cannot read. Never raises."""
    if slot.plan.family != MEMBER_FAMILY_ENSEMBLE or len(slot.plan.params) < 2:
        return List[Int]()
    for j in range(len(slot.owned)):  # small-loop(the clones of the candidate)
        if slot.owned[j] <= 0:
            return List[Int]()
    try:
        return meta_plan_seed_streams(Int(slot.plan.params[0]), Int(slot.plan.params[1]))
    except:
        return List[Int]()


def _seed_specs(ne: SchemaEstimator, index: Int, cand_keys: List[List[String]], cand_values: List[List[SchemaValue]],
                named: List[List[Int]], meta: Bool, mut specs: List[SeedSpec], mut streams: List[Int]) raises:
    """The candidates whose fits draw from a RandomStream (`named[c]`: candidate c's streams) as the specs
    core/seed_fit_words.mojo `seed_search_words` reads (`v` the candidate), and every stream they name, first named
    first. A plain candidate's fit words are packed from its values with its seeds (its class `index`, its values and
    their own packing, made once here); a META candidate (`meta`: a Pipeline, a OneVsRest, a search, ... over an
    estimator given a stream) is given its seeds as seed words, from which its own fits take theirs (THE RULE)."""
    for c in range(len(named)):  # driver-loop: over the candidates (their own words, packed once)
        if len(named[c]) == 0:
            continue
        var spec = SeedSpec()
        spec.v = c
        spec.meta = meta
        for i in range(len(named[c])):  # small-loop(the candidate's streams: one or two)
            spec.at.append(seed_stream_at(streams, named[c][i]))
        if not meta:
            spec.index = index
            spec.keys = cand_keys[c].copy()
            spec.values = cand_values[c].copy()
            spec.base = seed_fit_pack(ne, cand_keys[c], cand_values[c])
            spec.handles = named[c].copy()
        specs.append(spec^)


def _handles_live(values: List[SchemaValue]) -> Bool:
    """Whether every nested estimator handle in a candidate's named values is a live state (None, 'drop' and
    'passthrough' are no estimator). Lane w50-core (wave49-core-causes.md entry 6): was `_meta_handles_live`, which
    REFUSED a freed handle ("keep the nested handles until the search's fit"); a freed one is now read from the base's
    construction copies (`_meta_candidate_made`). Once per candidate per fit; a handful of unlocked lookups."""
    for i in range(len(values)):  # small-loop(the candidate's named values)
        if values[i].kind != SCHEMA_VALUE_ESTIMATOR and values[i].kind != SCHEMA_VALUE_ESTIMATOR_LIST:
            continue
        for j in range(len(values[i].handles)):  # small-loop(one value's nested handles)
            var h = Int(values[i].handles[j])
            if h <= 0:
                continue
            try:
                _ = member_state_find(h)
            except:
                return False
    return True


def _candidate_marks(mut nested: MetaNested, ne: SchemaEstimator, index: Int, keys: List[String],
                     values: List[SchemaValue]):
    """A META candidate's own marks (lane w50-core: the one tail of `_meta_candidate`, `_meta_candidate_made` and
    `_search_candidate`, written four times before): its classifier type, class index, name and named values."""
    nested.type_classifier = ne.role == SCHEMA_ESTIMATOR_CLASSIFIER
    nested.index = index
    nested.name = ne.name.copy()
    nested.keys = keys.copy()
    nested.values = values.copy()


def _meta_candidate(ne: SchemaEstimator, index: Int, keys: List[String], values: List[SchemaValue],
                    base: Int) raises -> MetaNested:
    """One candidate of a grid over a META base (audit-p3-e0b): the META kind's own admission over the candidate's
    named values (`ensemble_member_admit` per candidate clone in the Python search; the kind lanes' bodies, called
    directly: module imports), its plan cloned as a nested META (`meta_nested_of_plan`: the plan store entry deep-
    copied into the clone's own), then the admission's plan released (its entry and the nested clones it adopted).
    A kind's refusal-first plan (the door's words raised by its FIT) is a candidate like any other: its fits fail in
    those words, as the Python candidate's fit raises them. Once per candidate per fit: metadata (one admission, one
    plan copy), nothing per fold or row.
    Lane w50-core (wave49-core-causes.md entry 6): a candidate naming a FREED nested handle (a base whose own values
    name states its maker freed: every META made by a load or a clone, whose construction freed the children it made)
    is made through the settings hand-over with the base state's construction copies (`_meta_candidate_made`, `base`
    the search's estimator handle); every other candidate takes the direct admission as before."""
    if not _handles_live(values):
        return _meta_candidate_made(ne, index, keys, values, MEMBER_STATE_LIBRARY, base)
    var made = List[MetaNested]()  # the nested fit-stage checks' copies: their checks ran at the base's construction
    var plan = MemberPlan()
    if meta_admit_vote_serves(ne):
        plan = meta_admit_vote(ne, keys, values, made)
    elif meta_admit_boost_serves(ne):
        plan = meta_admit_boost(ne, keys, values, made)
    elif meta_admit_select_serves(ne):
        plan = meta_admit_select(ne, keys, values, made)
    elif meta_admit_pipeline_serves(ne):
        # lane w32-meta (brief item 6: a Pipeline nests in every carrier): a grid over a Pipeline base
        # (GridSearchCV(Pipeline, {"clf__C": [...]}), scikit-learn's commonest search) re-admits the Pipeline per
        # candidate from its steps (`_nested_apply` made the keyed step again), as the vote / boost kinds; was refused
        # _META_GRID_PENDING. FeatureUnion / ColumnTransformer and TransformedTargetRegressor likewise
        plan = meta_admit_pipeline(ne, keys, values, made)
    elif meta_admit_union_serves(ne):
        plan = meta_admit_union(ne, keys, values, made)
    elif meta_admit_ttr_serves(ne):
        plan = meta_admit_ttr(ne, keys, values, made)
    elif meta_admit_more_serves(ne):
        plan = meta_admit_more(ne, keys, values, made)  # lane w550-a7: OneVsOne .. FrozenEstimator in a grid
    else:
        raise Error(_META_GRID_PENDING)
    var nested = MetaNested(MemberPlan(), 0)
    try:
        nested = meta_nested_of_plan(plan.copy())
    except error:
        meta_admit_release(plan)
        raise error^
    meta_admit_release(plan)
    _candidate_marks(nested, ne, index, keys, values)
    return nested^


def _settings_made(ne: SchemaEstimator, index: Int, keys: List[String], values: List[SchemaValue], library: Int,
                   base: Int) raises -> Int:
    """A candidate's state MADE FROM ITS SETTINGS by library `library` (core/member_meta_archive.mojo
    `meta_foreign_named`: the settings hand-over's one body, this library's own load for its own word): class `index`
    with the candidate's named values; its nested estimators each its live handle's current settings, or, for a freed
    handle, the base state's construction copy of its class (`record.nested_*`, the first unused one, as a save reads
    it); its grid and listed folds the base's (a grid is a state's record, never a named value). `base`: the state the
    search was given (or, for a base the other library made, that library's copy; lane meta-rest), read live or held
    (a search over a search holds its base: core/member_state_ops.mojo `member_state_hold_callers`); a base of another
    class or no longer readable lends nothing. Answers the handle (free it with `_nested_free`). Lane w50-core, folded
    from `_meta_candidate_foreign`'s settings. Once per such candidate per fit: one settings save and load."""
    var settings = MemberSchemaRecord()
    try:
        var src = member_state_find_held(base)
        if src[].record.index == index:
            meta_lend_grid(settings, src[].record)
            settings.nested_index = src[].record.nested_index.copy()
            settings.nested_stages = src[].record.nested_stages.copy()
            settings.nested_keys = src[].record.nested_keys.copy()
            settings.nested_values = src[].record.nested_values.copy()
    except:
        pass  # (no base to read: the candidate's live handles only)
    settings.index = index
    settings.name = ne.name.copy()
    settings.keys = keys.copy()
    settings.values = values.copy()
    return meta_foreign_named(library, settings)


def _named_lent(index: Int, keys: List[String], values: List[SchemaValue], base: Int) raises -> Int:
    """A candidate search made BY NAME from named values whose nested handles are all live (lane w50-core;
    core/member_host_params.mojo `member_host_named_state`, the META construction, so its record names those live
    states, which a candidate's own nested keys then read), with the base search's grid and listed folds
    (core/member_meta_archive.mojo `meta_lend_grid`; `base` read live or held, nothing lent when it cannot be read),
    minted. Answers the handle (free it with `_nested_free`); a refusal frees what was made. Once per candidate."""
    var named = member_host_named_state(index, keys, values)
    var record = MemberSchemaRecord()
    swap(record, named.record)
    try:
        var lender_at = 0
        try:
            lender_at = Int(member_state_find_held(base))
        except:
            lender_at = 0
        if lender_at != 0:
            var lender = MemberStatePtr(unsafe_from_address=lender_at)
            if lender[].record.index == index:
                meta_lend_grid(record, lender[].record)
    except error:
        member_state_unmade(named.plan, named.state)
        raise error^
    return member_state_mint_or_free(named.plan, named.state, record^)


def _meta_candidate_made(ne: SchemaEstimator, index: Int, keys: List[String], values: List[SchemaValue],
                         library: Int, base: Int) raises -> MetaNested:
    """One candidate of a grid over a META base made from its settings (`_settings_made`) by `library`, cloned as a
    nested META (`meta_nested_of_handle`: this library's plan store clone, or lane meta-cross's `_meta_nested_foreign`
    for the other library's state, whose copy the candidate's slot owns), then the made state freed in its library
    (`_nested_free`). Lane meta-rest item 1 (`_meta_candidate_foreign`: a base the other library made, `base` its copy
    there); lane w50-core: also this library's candidate naming a freed nested handle (`_meta_candidate`). Once per
    such candidate per fit: metadata only."""
    var made = List[Int]()
    made.append(_settings_made(ne, index, keys, values, library, base))
    var nested = MetaNested(MemberPlan(), 0)
    try:
        nested = meta_nested_of_handle(made[0])
    except error:
        _nested_free(made)
        raise error^
    _nested_free(made)  # the candidate holds its own clone of it
    _candidate_marks(nested, ne, index, keys, values)
    return nested^


def _search_candidate(ne: SchemaEstimator, index: Int, keys: List[String], values: List[SchemaValue], base: Int,
                      y: MemberMatrix, classes: Int, rows: Int, cols: Int, fit_keys: List[String],
                      fit_values: List[SchemaValue], owner: String, joins: Bool,
                      handed: MetaHanded) raises -> MetaNested:
    """One candidate of a grid over a SEARCH base (lane w50-core; GridSearchCV(GridSearchCV(...), {refit: [True]}),
    `joins` and `handed` as `_frozen_labels` says; scikit-learn's clone of the inner search with the candidate's
    set_params, fitted per fold): the candidate's search made by name when its nested handles are live (`_named_lent`: its
    record then names live states, which its own nested keys read; the usual case, the search owning copies of its
    base's nested estimators: core/member_state_ops.mojo `_meta_nested_copies`), else from its settings (`_settings_made`: construction copies
    for a freed handle), with the base search's grid and listed folds either way (its record, never a named value;
    `base` the search's estimator, which this search holds: `member_state_hold_callers`), admitted for THIS fit with the y the outer
    search hands it (`meta_search_fresh_plan`, the body the no-grid search base's renew takes, its labels answer dropped
    as there), its minted plan cloned as the candidate (`meta_nested_of_plan`: the plan store entry deep-copied, plan
    classes 0 as the no-grid base's), then the minted plan released and the made search freed (`_nested_free`). Was
    refused _META_GRID_PENDING. Once per candidate per fit: one settings save and load, one search admission
    (metadata), one free; nothing per fold or row."""
    var made = List[Int]()
    if _handles_live(values):
        made.append(_named_lent(index, keys, values, base))
    else:
        made.append(_settings_made(ne, index, keys, values, MEMBER_STATE_LIBRARY, base))
    var nested = MetaNested(MemberPlan(), 0)
    try:
        var inner_fit = MetaAdmitFit()
        var fresh = meta_search_handed_plan(made[0], y, classes, rows, cols, fit_keys, fit_values, inner_fit, owner,
                                            True, joins, handed)  # (each fit of a candidate is given its own seeds)
        var plan = fresh.copy()
        plan.classes = 0
        try:
            nested = meta_nested_of_plan(plan^)
        except error:
            meta_admit_release(fresh)
            raise error^
        meta_admit_release(fresh)
    except error:
        _nested_free(made)
        raise error^
    _nested_free(made)
    _candidate_marks(nested, ne, index, keys, values)
    return nested^


def _foreign_base(plan: MemberPlan) raises -> Int:
    """Lane meta-rest (item 1): the other library's C state H holding the base of the search whose plan is `plan`,
    when the base is a meta-estimator that library made (lane meta-cross's pair on the search's plan store entry: the
    construction's (0, H); after a fit, its admitted candidates' (slot, H_c), each a copy of the base's settings when
    there is no grid); 0 otherwise. The pair at slot 0 first, else the first pair. One plan store read per fit."""
    var handle = meta_admit_handle(plan)
    if handle == 0:
        return 0
    var pairs = meta_plan_foreign(handle)
    var first = 0
    for k in range(len(pairs) // 2):  # small-loop(the search's foreign candidates)
        if pairs[2 * k] == 0:
            return pairs[2 * k + 1]
        if first == 0:
            first = pairs[2 * k + 1]
    return first


def _member_refusal(ne: SchemaEstimator, mask: Int, needs: Int, classifier: Bool) -> String:
    """`_search_member_refusal` (:5578-5627) for a candidate its kind does not take: a candidate of the other
    estimator type is an invariant; a response its CLASS lacks is scikit-learn's AttributeError; one its member does
    not answer the NotImplementedError naming the alternative."""
    if ((mask & MEMBER_CAN_CLASSIFIER) != 0) != classifier:
        return "RuntimeError: search admission invariant: a candidate " + ne.name + " is not of its base's estimator type"
    var missing = needs & ~mask
    if missing == 0:
        return ("RuntimeError: search admission invariant: a candidate " + ne.name
            + " with every capability was not admitted (its class_weight tail is unread)")
    var asked = String("predict")
    var op = MEMBER_OP_PREDICT
    if (missing & MEMBER_CAN_PREDICT_PROBA) != 0:
        asked = String("predict_proba")
        op = MEMBER_OP_PREDICT_PROBA
    elif (missing & MEMBER_CAN_DECISION) != 0:
        asked = String("decision_function")
        op = MEMBER_OP_DECISION
    elif (missing & MEMBER_CAN_EXPORT) != 0:
        asked = String("its fitted state (return_estimator)")
        op = -1
    elif (missing & MEMBER_CAN_FIT) != 0:
        asked = String("fit")
        op = -1
    if op >= 0 and not _has_op(ne, op):
        return "AttributeError: '" + ne.name + "' object has no attribute '" + asked + "'"
    if op >= 0:  # (its class has it and its settings turn it off, as SVC(probability=False)'s predict_proba)
        return "AttributeError: " + ne.name + " has none of the following attributes: " + asked + "."
    return ("NotImplementedError: " + ne.name + "'s native member does not answer " + asked + ", so a Mojolearn"
        + " search cannot fit and score it natively. Choose a scorer or method it answers, or fit " + ne.name
        + " on its own.")


# The folds given with `mojolearn_estimator_folds`: core/meta_admit.mojo `meta_admit_folds` (lane p3-e0b: this
# file's `_explicit_folds`, moved there as the one body of every kind's fit-time admission).


# ------------------------------------------------------------ THE FIT'S ADMISSION


def _host_folds(grid: _GridIndex, candidates: List[_Candidate]) -> Bool:
    """A drawn candidate names a `device` (its own, or a nested member's `<step>__device`: bindings/
    msel_member_device_unpack.mojo `msel_params_name_device`, read over the door's candidates :4292-4297): the fold
    rows stay on the host. Audit p3-e1c: this read every grid key (a RandomizedSearchCV's undrawn dicts too) and
    missed `__device`. Lane care-members: each key's name test is `grid.device`, made once per fit (was a string
    compare per key per candidate)."""
    for c in range(len(candidates)):  # driver-loop: over the drawn candidates (one Bool per entry, once per fit)
        for k in range(len(candidates[c].picks)):  # small-loop(the grid entries)
            if candidates[c].picks[k] >= 0 and grid.device[k]:
                return True
    return False


# ------------------------------------------------------------ THE HALVING SEARCHES (lane w28-compose)


def _comb(n: Int, k: Int) -> Int:
    """C(n, k), exact (scipy's comb(exact=True) as LeavePOut / LeavePGroupsOut count their splits)."""
    if k < 0 or k > n:
        return 0
    return choose_exact(n, k)


def _distinct(values: List[Int64]) -> Int:
    """The number of distinct group ids (np.unique(groups).size): the core's parallel sorted distinct of 64-bit keys
    (core/category_map.mojo `category_distinct_sorted`; an int64 id read as its uint64 bits, a bijection, so the count
    is the ids'). Was a serial rows x groups scan (quadratic in the rows for one group per row)."""
    var keys = CategoryKeyPtr(unsafe_from_address=Int(values.unsafe_ptr()))
    return len(category_distinct_sorted(keys, len(values)))


def _halving_spec(settings: _Settings, entry: MemberStatePtr) raises -> MselSplitSpec:
    """The cv splitter's spec: the live splitter's, else the one the state kept."""
    try:
        return split_spec_of_handle(settings.splitter)
    except:
        return meta_state_split_spec(entry[].state)


def _halving_splits(settings: _Settings, entry: MemberStatePtr, fit_keys: List[String], fit_values: List[SchemaValue],
                    rows: Int) raises -> Int:
    """`self._checked_cv_orig.get_n_splits(X, y, groups)` for min_resources 'smallest' / 'exhaust': an int cv's folds,
    the given folds' count, or the splitter's (the KFold family, TimeSeriesSplit and the shuffle family: n_splits; a
    repeated splitter: n_splits * n_repeats; LeaveOneOut: the rows; LeavePOut: C(rows, p); LeaveOneGroupOut /
    LeavePGroupsOut: over the fit's groups; PredefinedSplit: its fold values; a listed cv: its pairs). Once per fit."""
    if settings.explicit:
        return len(entry[].record.fold_test_ends)
    if settings.splitter == 0:
        return settings.folds
    var spec = _halving_spec(settings, entry)
    var kind = spec.kind
    if kind == MSEL_SPEC_REPEATED_KFOLD or kind == MSEL_SPEC_REPEATED_STRATIFIED_KFOLD:
        return spec.k * spec.repeats
    if kind == MSEL_SPEC_LOO:
        return rows
    if kind == MSEL_SPEC_LPO:
        return _comb(rows, spec.k)
    if kind == MSEL_SPEC_PREDEFINED:
        return len(spec.wants)
    if kind == MSEL_SPEC_LISTED:
        return len(spec.listed_test)
    if kind == MSEL_SPEC_LOGO or kind == MSEL_SPEC_LPGO:
        var scratch = MetaAdmitFit()
        meta_admit_groups(fit_keys, fit_values, spec, rows, scratch)
        var groups = _distinct(scratch.groups)
        return groups if kind == MSEL_SPEC_LOGO else _comb(groups, spec.k)
    return spec.k


def _halving_least_splits(settings: _Settings, entry: MemberStatePtr) raises -> Int:
    """The fewest folds that the search's cv makes of any rows it can split: `_halving_splits` for every cv whose count
    the rows do not change; LeaveOneOut and LeaveOneGroupOut split no fewer than 2, LeavePOut and LeavePGroupsOut no
    fewer than p + 1 rows or groups. Once per admission of a random halving search below another meta-estimator."""
    if settings.explicit:
        return len(entry[].record.fold_test_ends)
    if settings.splitter == 0:
        return settings.folds
    var spec = _halving_spec(settings, entry)
    var kind = spec.kind
    if kind == MSEL_SPEC_REPEATED_KFOLD or kind == MSEL_SPEC_REPEATED_STRATIFIED_KFOLD:
        return spec.k * spec.repeats
    if kind == MSEL_SPEC_LOO or kind == MSEL_SPEC_LOGO:
        return 2
    if kind == MSEL_SPEC_LPO or kind == MSEL_SPEC_LPGO:
        return spec.k + 1
    if kind == MSEL_SPEC_PREDEFINED:
        return len(spec.wants)
    if kind == MSEL_SPEC_LISTED:
        return len(spec.listed_test)
    return spec.k


def _halving_numbers(labels: _Labels, fit: MetaAdmitFit) -> List[List[Int]]:
    """Per output of a multi-output classifier's y each class's number among the distinct labels of all outputs (the
    halving ask's, model_selection/msel_halving_run.mojo): two classes of one number are one label of np.unique(y).
    Once per halving fit over several outputs whose min_resources count the labels."""
    var numbers = List[List[Int]](capacity=len(fit.labels))
    var first = 0
    var distinct = 0
    var number = List[Int](capacity=len(labels.words))  # by label word
    for j in range(len(fit.labels)):  # small-loop(the outputs)
        var own = List[Int](capacity=fit.labels[j].count())
        for i in range(first, first + fit.labels[j].count()):  # small-loop(one output's label words)
            var same = -1
            for w in range(first):  # small-loop(the outputs before it: no output has one label twice)
                if labels.words[w] == labels.words[i]:
                    same = number[w]
                    break
            if same < 0:
                same = distinct
                distinct += 1
            number.append(same)
            own.append(same)
        first += len(own)
        numbers.append(own^)
    return numbers^


def _halving_constant(settings: _Settings) -> Bool:
    """`_yields_constant_splits(cv)`: False only for a live splitter that draws with random_state=None
    (model_selection/split_member.mojo `split_seed_fresh`); an int cv, given folds and a freed splitter's kept spec
    give the same folds at every split."""
    if settings.splitter == 0:
        return True
    try:
        var found = member_state_find(settings.splitter)
        return not split_seed_fresh(found[].record.words)
    except:
        return True


def _halving_grid(record: MemberSchemaRecord, resource: String, n_resources: List[Int]) -> MemberSchemaRecord:
    """A grid-only record (only the grid fields: what the candidates' values, cv_results_ and best_params_ read) of
    `record`'s grid and one more entry: the parameter resource, its values the iterations' n_resources (ints)."""
    var g = MemberSchemaRecord()
    g.grid_dicts = record.grid_dicts.copy()
    g.grid_keys = record.grid_keys.copy()
    g.grid_counts = record.grid_counts.copy()
    g.grid_values = record.grid_values.copy()
    g.grid_dicts.append(-1)
    g.grid_keys.append(resource.copy())
    g.grid_counts.append(len(n_resources))
    for i in range(len(n_resources)):  # small-loop(the halving iterations)
        g.grid_values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(n_resources[i]), String("")))
    return g^


def _halving_slots(candidates: List[_Candidate], iterations: Int) -> List[_Candidate]:
    """The (iteration, candidate) slots of a parameter resource, iteration-major: each candidate with the resource
    entry (`_halving_grid`'s last) picked at its iteration's value."""
    var out = List[_Candidate](capacity=max(len(candidates) * iterations, 1))
    for it in range(iterations):  # small-loop(the halving iterations)
        for c in range(len(candidates)):  # driver-loop: over the candidates (one slot each per iteration)
            var picks = candidates[c].picks.copy()
            picks.append(it)
            out.append(_Candidate(candidates[c].grid, picks^))
    return out^


# THE FIT'S `groups`: core/meta_admit.mojo `meta_admit_groups` (lane p3-e0b: this file's `_fit_groups`, moved there
# as one body, audit p3-e1c's text unchanged).


def meta_search_renew(entry: MemberStatePtr, y: MemberMatrix, classes: Int, rows: Int, cols: Int,
                      fit_keys: List[String], fit_values: List[SchemaValue], encoded: Bool = False) raises -> MetaAdmitFit:
    """THE FIT'S ADMISSION of a search state (`_search_admit`), its plan swapped into the entry (`meta_renew_state`).
    `encoded`: cross_val_predict's by a method of probabilities or decisions (`_candidates_semi`).
    Where a candidate is, or hands its y on to, a Pipeline with a step that reads y as numbers (lane w983), the state is
    told the labels' numbers, as scikit-learn's search hands its estimator y as given; none, so the codes, when `encoded`:
    cross_val_predict codes y first. Its fit tells each unit (model_selection/msel_search_run.mojo `valued`)."""
    var minted = MemberPlan()
    var fit = _search_admit(entry, y, classes, rows, cols, fit_keys, fit_values, True, minted, False, False, MetaHanded(),
                            encoded)
    if len(fit.labels) > 0 and not encoded and fit.labels[0].is_text() and values_form(entry[].plan, VALUES_NUMBERS):
        meta_label_texts_refused(fit.labels[0])
    if values_form(entry[].plan):
        var numbers = List[Float64]()
        for j in range(0 if encoded else len(fit.labels)):  # small-loop(the outputs: one's after another)
            # (first compile check, 2026-12-30) two calls: a conditional expression would copy a MemberLabels
            if len(fit.scored) == 1:
                numbers.extend(member_label_values(fit.scored[0]))
            else:
                numbers.extend(member_label_values(fit.labels[j]))
        meta_state_label_values(entry[].state, numbers^)
    return fit^


def meta_search_nested_plan(entry: MemberStatePtr, y: MemberMatrix, classes: Int, rows: Int, cols: Int,
                            fit_keys: List[String], fit_values: List[SchemaValue],
                            mut fit: MetaAdmitFit, keyed: Bool, joins: Bool, handed: MetaHanded) raises -> MemberPlan:
    """THE NESTED SEARCH (lane w4-core-owed; parity_a meta2 rows 11, 13): the fit's admission of the search state
    `entry` given to an RFE, for THAT RFE's fit (its y, classes, X's shape and fit keywords), as scikit-learn's RFE
    fits its clone of the search on each fit: the same admission as the search's own fit (`_search_admit`), its plan
    MINTED (`_mint_plan`) and returned, never swapped into the search's entry (the search keeps its own state and
    plan). `fit` takes the labels it encoded (the RFE's fit takes those codes). The caller owns the plan (its plan
    store entry: core/meta_admit_select.mojo `meta_rfe_renew` hands it to the RFE's admission, which adopts it). Once
    per RFE fit."""
    var minted = MemberPlan()
    fit = _search_admit(entry, y, classes, rows, cols, fit_keys, fit_values, False, minted, keyed, joins, handed)
    return minted^


def meta_search_fresh_plan(handle: Int, y: MemberMatrix, classes: Int, rows: Int, cols: Int,
                           fit_keys: List[String], fit_values: List[SchemaValue], mut fit: MetaAdmitFit,
                           owner: String, keyed: Bool = False, joins: Bool = False) raises -> MemberPlan:
    """`meta_search_handed_plan` for a carrier that hands the search y as given, or class codes whose labels nobody
    knows. Once per nested search per carrier fit."""
    return meta_search_handed_plan(handle, y, classes, rows, cols, fit_keys, fit_values, fit, owner, keyed, joins,
                                   MetaHanded())


def meta_search_handed_plan(handle: Int, y: MemberMatrix, classes: Int, rows: Int, cols: Int,
                            fit_keys: List[String], fit_values: List[SchemaValue], mut fit: MetaAdmitFit,
                            owner: String, keyed: Bool, joins: Bool, handed: MetaHanded) raises -> MemberPlan:
    """THE NESTED SEARCH RENEW, ONE BODY (lane w22-meta; lane w4-core-owed wrote it inline for an RFE): the search
    state `handle` a carrier was made with, admitted again for THAT carrier's fit (`meta_search_nested_plan`: its plan
    minted, the search's own state and plan untouched) with the y and class count the carrier hands its nested
    estimator. Its users: an RFE's fit-time admission (ensemble/meta_admit_named.mojo `meta_rfe_renew`), every other
    carrier's (`meta_carrier_renew`: a Voting, Stacking, Bagging, OneVsRest, MultiOutput, CalibratedClassifierCV, a
    selector), and a search over a search base (`_search_admit`: GridSearchCV(GridSearchCV(...)) and the cross-
    validation tools' carrier search). The search is HELD by the carrier (core/member_state_ops.mojo
    `member_state_hold_callers`), so a caller's free of its handle is deferred and the entry is read free-pending; it is
    READ under its own lock, as its own fit takes it, for the admission only (never across the carrier's admission or
    fit). `owner`: the carrier's class name for the refusals. `keyed`: the carrier gives each fit it makes of the search
    seeds of its own (core/seed_fit_words.mojo THE RULE), so the search draws none here (`_search_admit`); a carrier that
    gives none (a MultiOutputClassifier's one admission per output, an IterativeImputer's step, the
    selectors' own cross-validation) leaves it False. `joins`: the carrier hands the search y in the codes `fit` answers,
    which may be of more classes than a frozen classifier below the search knows (`_frozen_labels`; lane w965): a search
    around it and the selectors of RFE's kind; False: it hands codes of its own, whose classes `handed` says (lane w971;
    none: y's own), and the search's fit places them. The caller owns the plan's store entry. Once per nested
    search per carrier fit: one search admission (its candidates' metadata); nothing per round or row."""
    var search: MemberStatePtr
    try:
        search = member_state_find_held(handle)
    except:
        raise Error("ValueError: mojolearn core C API: the search given to this " + owner + " was freed; " + owner
                    + " admits its search again at each fit (scikit-learn fits a clone of it), so keep the search's "
                    + "handle alive while the " + owner + " fits")
    var minted = MemberPlan()
    with ProcessLockScope(search[].process_lock, search[].record.mask, search[].state_lock):
        if search[].plan.family != MEMBER_FAMILY_ENSEMBLE or (Int(search[].plan.params[0]) != META_SEARCH_CLASSIFIER
                                                              and Int(search[].plan.params[0]) != META_SEARCH_REGRESSOR):
            raise Error("RuntimeError: mojolearn core C API: the " + owner + "'s estimator " + search[].record.name
                        + " is no longer a search")
        minted = meta_search_nested_plan(search, y, classes, rows, cols, fit_keys, fit_values, fit, keyed, joins,
                                         handed)
    return minted^


# ------------------------------------------------------------ THE NESTED SEARCH RENEW OF A CARRIER, ONE BODY
# (moved unchanged from ensemble/meta_admit_named.mojo by lane w35-core, which imports them back: the IterativeImputer's
# per-step renew below takes the same body, and this module is the one both admission callers of
# model_selection/meta_admit_select.mojo reach)


@always_inline
def _hands_binary(kind: Int) -> Bool:
    """A carrier whose units are each fitted on y written as 0 and 1. Three compares."""
    return kind == META_OVR or kind == META_OVO or kind == META_ECOC


@always_inline
def _leaves_classes(kind: Int, marks: Int) -> Bool:
    """A carrier whose classes are whatever its one estimator answers (scikit-learn: `classes_` is that estimator's, and y
    goes to it as given), so a search below it is fitted as on its own: a FixedThresholdClassifier, and a classifier
    Pipeline whose last step alone reads y (`marks`: its NEW word 3). A few compares."""
    return kind == META_FIXED_THRESHOLD or (kind == META_PIPE_CLASSIFIER and (marks & META_PARAM_RENEW_ALONE) != 0)


def _handed_classes(kind: Int, own: List[MemberLabels], above: MetaHanded) -> MetaHanded:
    """What a carrier of kind `kind` hands down (lane w971), as scikit-learn's carriers do: 0 and 1 (a OneVsRest, a
    OneVsOne, an OutputCode); codes of the labels it encoded (`own`: a Voting, a Stacking, a Bagging) or was itself handed
    (`above`); the labels themselves, joined as it goes by those its estimator answers (a SelfTraining). `above` as it is
    for a carrier that hands on what it is handed. No classes when it hands labels as given, or its caller gave codes."""
    var out = MetaHanded()
    if _hands_binary(kind):
        out.classes.append(meta_code_labels(2))
        return out^
    if len(above.classes) == 1:
        out = above.copy()
    elif len(own) == 1:
        out.classes.append(own[0].copy())
    if len(out.classes) == 1:
        if kind == META_VOTE_CLASSIFIER or kind == META_STACK_CLASSIFIER or kind == META_BAG_CLASSIFIER:
            out.how = HANDS_CODES
        elif kind == META_SELF_TRAINING:
            out.how |= HANDS_BOTH
    return out^


def meta_carrier_nested_y(kind: Int, y: MemberMatrix, classes: Int, name: String,
                          mut fit: MetaAdmitFit) raises -> Tuple[Bool, Int]:
    """What a carrier of kind `kind` hands its nested estimator as y, as scikit-learn's carriers do: a OneVsRest, a
    OneVsOne and an OutputCode unit its 0 / 1 target (2 codes); a Voting, Stacking or Bagging classifier the label
    encoder's codes (k codes: the fit's labels ENCODED ONCE into `fit` when it was given labels, which the C owner's fit
    then takes), a SelfTrainingClassifier those of the labelled rows (the label -1 is no class: its code is -1); every
    other carrier (a regressor, CalibratedClassifierCV, MultiOutput, a selector, a causal learner) y as given. Answers
    (codes, their count): True with the code count, or False to hand y and `classes` as given."""
    if _hands_binary(kind):
        return (True, 2)
    if kind == META_SELF_TRAINING and classes == MEMBER_CLASSES_LABELS and y.given():
        # (lane w965a: y as given made -1 a class of the search, and so of the fit: no row was left unlabelled)
        var labelled = member_labels_encode_unlabeled(y, name, fit.codes)
        fit.labels.append(labelled^)
        fit.rows = len(fit.codes)
        fit.outputs = 1
        return (True, fit.labels[0].count())
    if kind == META_VOTE_CLASSIFIER or kind == META_STACK_CLASSIFIER or kind == META_BAG_CLASSIFIER:
        if classes > 0:
            return (True, classes)
        if classes == MEMBER_CLASSES_LABELS and y.given():
            meta_admit_encode(y, name, fit)
            return (True, fit.labels[0].count())
    return (False, 0)


def meta_selector_carrier(name: String, keys: List[String], values: List[SchemaValue], classifier: Bool,
                          var train: List[Int64], var train_ends: List[Int], var test: List[Int64],
                          var test_ends: List[Int], y: MemberMatrix, classes: Int, rows: Int, cols: Int, fit_keys: List[String],
                          fit_values: List[SchemaValue], mut fit: MetaAdmitFit, owner: String,
                          handed: MetaHanded) raises -> MemberPlan:
    """THE CROSS-VALIDATION OF ONE FIT of an RFECV or a SequentialFeatureSelector (class `name`, its named values), which is
    the search kind's: a CARRIER GridSearchCV made by name over the selector's estimator with its cv, scoring and n_jobs and
    refit=False (`selector_carrier_keys`, the construction cross_val_score's carrier takes), its plan for this fit minted by
    the search's own fit-time admission (`meta_search_handed_plan`: its labels encoded once into `fit`, its splitter and
    scorer read), the carrier's C state freed. `train` .. `test_ends`: the folds given to the selector after construction,
    as its record lists them (empty: none; lane w983). Its users: the selector's own fit (ensemble/meta_admit_named.mojo `_selector_renew`) and the fit of a
    meta-estimator it is nested in (`_selector_renewed`). The caller owns the answer's store entry. Once per fit: one
    construction and one search admission (its one candidate's metadata); nothing per fold or row."""
    var index = schema_find(String("GridSearchCV"))
    if index < 0:
        raise Error("RuntimeError: mojolearn core: no estimator named 'GridSearchCV' in this library's schema")
    var carrier_keys = List[String]()
    var carrier_values = List[SchemaValue]()
    selector_carrier_keys(keys, values, selector_mode(name) == RFE_MODE_CV, classifier, carrier_keys, carrier_values)
    var carrier = _named_lent(index, carrier_keys, carrier_values, 0)
    var minted = MemberPlan()
    try:
        if len(test_ends) > 0:
            var held = member_state_find(carrier)
            swap(held[].record.fold_train, train)  # (the caller's own copies: moved, not copied again)
            swap(held[].record.fold_train_ends, train_ends)
            swap(held[].record.fold_test, test)
            swap(held[].record.fold_test_ends, test_ends)
        minted = meta_search_handed_plan(carrier, y, classes, rows, cols, fit_keys, fit_values, fit, owner, False,
                                         len(handed.classes) == 0, handed)
    except error:
        member_state_free_made(carrier)
        raise error^
    member_state_free_made(carrier)  # (the minted plan has a store entry of its own)
    return minted^


def _selector_set(copy: Int, name: String, keys: List[String], values: List[SchemaValue], classifier: Bool, listed: Int,
                  y: MemberMatrix, classes: Int, rows: Int, cols: Int, fit_keys: List[String],
                  fit_values: List[SchemaValue], owner: String, handed: MetaHanded) raises:
    """`meta_selector_carrier` of a selector nested in a meta-estimator, put into the selector's entry `copy` for this fit of
    `owner`: the plan 1 its member fits (ensemble/ensemble_member.mojo `_fit_rfecv`, `_fit_sequential`). `listed`: the
    selector's state, for the folds its record lists."""
    var inner = MetaAdmitFit()  # (the labels it encodes are the outer fit's, encoded there)
    var train = List[Int64]()
    var train_ends = List[Int]()
    var test = List[Int64]()
    var test_ends = List[Int]()
    try:
        ref given = member_state_find_held(listed)[].record
        if given.name == name:
            train = given.fold_train.copy()
            train_ends = given.fold_train_ends.copy()
            test = given.fold_test.copy()
            test_ends = given.fold_test_ends.copy()
    except:
        pass  # (no state holds it: a candidate made from its settings lists none)
    var minted = meta_selector_carrier(name, keys, values, classifier, train^, train_ends^, test^, test_ends^, y, classes,
                                       rows, cols, fit_keys, fit_values, inner, owner, handed)
    try:
        meta_plan_members_set(copy, 1, [minted.copy()], [member_kind_capabilities(minted)], List[Int]())
    except error:
        meta_admit_release(minted)
        raise error^


def _selector_renewed(copy: Int, classifier: Bool, y: MemberMatrix, classes: Int, rows: Int, cols: Int,
                      fit_keys: List[String], fit_values: List[SchemaValue], owner: String, handed: MetaHanded) raises:
    """THE NESTED SEARCH RENEW OF A SELECTOR (lane w1001; refused at construction until then): an RFECV or a
    SequentialFeatureSelector inside another meta-estimator, whose cross-validation scikit-learn's clone of it runs in each
    fit. `copy`, its entry in the outer one's copy for this fit, names the state it was cloned from
    (`meta_plan_selector_state`), held by the outer estimator, whose settings are read. Nothing for an RFE or a
    SelectFromModel, whose entry names none: one locked read."""
    var state = meta_plan_selector_state(copy)
    if state == 0:
        return
    var name = String("")
    var keys = List[String]()
    var values = List[SchemaValue]()
    var at = member_state_find_held(state)
    with ProcessLockScope(at[].process_lock, at[].record.mask, at[].state_lock):
        name = at[].record.name.copy()
        keys = at[].record.keys.copy()
        values = at[].record.values.copy()
    _selector_set(copy, name, keys, values, classifier, state, y, classes, rows, cols, fit_keys, fit_values, owner, handed)


def _outputs_renewed(copy: Int, y: MemberMatrix, classes: Int, rows: Int, cols: Int, fit_keys: List[String],
                     fit_values: List[SchemaValue], owner: String) raises -> Bool:
    """THE OUTPUT PLANS of a MultiOutputClassifier over a search, or over a carrier of one, inside another meta-estimator
    (lane w1001; refused at construction until then): scikit-learn fits a clone of the search on each column of y, so
    `copy`, its entry in the outer one's copy for this fit, takes one plan an output, the search admitted on that output's
    labels (`meta_output_plan`, as its own fit does: ensemble/meta_admit_named.mojo `_outputs_planned`), with how many
    classes each has, by which a fold that lacks one says which it holds (ensemble/ensemble_member.mojo `_fit_multi`).
    False, and nothing done, for a y in codes and for an estimator that admits nothing. Once per such estimator per fit:
    the outputs' encode and one admission an output."""
    if classes != MEMBER_CLASSES_LABELS or not y.given():
        return False
    var base = meta_plan_parts(copy).plans[0].copy()
    var source = 0
    var pairs = meta_plan_search_sources(copy)
    if len(pairs) >= 2 and member_state_find_held(pairs[1])[].library == MEMBER_STATE_LIBRARY:
        source = pairs[1]
    if source == 0 and not meta_carrier_renews(base):
        return False
    var own = MetaAdmitFit()
    meta_admit_encode_outputs(y, owner, own)
    var outputs = len(own.labels)
    var plans = List[MemberPlan](capacity=outputs)
    var masks = List[Int](capacity=outputs)
    var counts = List[Int](capacity=outputs)
    try:
        for j in range(outputs):  # small-loop(the outputs: one admission each)
            var given = own.labels[j].copy()
            plans.append(meta_output_plan(base, source, j, own, rows, cols, fit_keys, fit_values, owner))
            masks.append(member_kind_capabilities(plans[j]))
            if not meta_same_classes(given, own.labels[j]):
                raise Error(meta_frozen_refusal(owner, "an output's estimator answers other classes than the output holds"))
            counts.append(given.count())
        meta_plan_members_set(copy, 0, plans, masks, counts)
    except error:
        for j in range(len(plans)):  # small-loop(the plans minted before the refusal)
            meta_admit_release(plans[j])
        raise error^
    return True


#: How many carriers deep the renew walks (lane w24-audit): a bound on the walk, far above any composition a user
#: writes (scikit-learn sets none; each level is one plan entry of metadata).
comptime _CARRIER_DEPTH = 16


def _carrier_keys(kind: Int, given: Bool) -> Bool:
    """Whether a carrier of kind `kind` gives each fit it makes of a nested meta-estimator seeds of its own
    (core/seed_fit_words.mojo THE RULE): a Bagging and an AdaBoost always (from their own seed), every other kind that
    seeds its nested fits when it is itself given a source (`given`). A few compares per carrier per fit."""
    return (kind == META_BAG_CLASSIFIER or kind == META_BAG_REGRESSOR or kind == META_ADA_CLASSIFIER
            or kind == META_ADA_REGRESSOR or (given and meta_seeds_nested_fits(kind)))


def _renew_carriers_deep(copy: Int, coded: Bool, count: Int, y: MemberMatrix, classes: Int, rows: Int, cols: Int,
                         fit_keys: List[String], fit_values: List[SchemaValue], owner: String,
                         handed: MetaHanded, mut fit: MetaAdmitFit, keyed: Bool = False,
                         joins: Bool = False) raises:
    """THE NESTED SEARCH RENEW, CARRIERS DEEP (lane w24-audit; lane w22-meta refused a carrier of a search nested in
    another carrier): in `copy` (the carrier's entry deep-copied by `meta_carrier_copy_renewed`), every nested carrier's
    entry (`meta_plan_nested_carriers`: the copy's own) has each of ITS nested searches admitted again for this fit
    (`meta_search_fresh_plan` from the state it was cloned from, the one body), level by level down the chain, with the
    y each carrier hands its nested estimator (`meta_carrier_nested_y` over what the level above handed it: codes and
    their count, or y as given). `coded` / `count`: what the top carrier hands its nested estimators. A walk over a work
    list, not a recursion (AGENTS.md part 6: no recursion across admission helpers), bounded by `_CARRIER_DEPTH`. The
    searches are held: the top carrier holds the nested carriers it names (core/member_state_ops.mojo
    `member_state_hold_callers`), each of which holds its own search. On a raise the caller releases `copy` with every
    renewed entry it owns. `keyed`: the top carrier gives its nested fits seeds of their own (`_carrier_keys`), so a
    carrier below it is given a source, and after the walk each carrier's spec of the one below is written again, the
    deepest first (`meta_plan_seed_below`: the streams of a search renewed at any depth reach the top). `handed`: the
    classes the top carrier's codes stand for (`_handed_classes`). `joins`: the top carrier leaves the classes to its
    estimator (`_leaves_classes`); a search below nothing but such carriers is admitted as on its own, and `fit` takes the
    labels it encoded. Once per carrier fit: one plan read per nested carrier, one search admission per nested search;
    nothing per row."""
    # the work list: per entry seven words (entry handle, its kind, codes handed to it 1 / 0, their count, given seeds, the
    # marks of its NEW word 3, every carrier above it leaves the classes to its estimator 1 / 0), and the classes its codes
    # stand for
    var level = List[Int]()
    var level_classes = List[MetaHanded]()
    var links = List[Int]()  # pairs (carrier entry, the index of a nested carrier in it), from the top down
    var top = meta_plan_nested_carriers(copy)
    for i in range(len(top) // 4):  # small-loop(the top carrier's nested carriers)
        level.append(top[4 * i])
        level.append(top[4 * i + 1])
        level.append(1 if coded else 0)
        level.append(count)
        level.append(1 if keyed else 0)
        level.append(top[4 * i + 3])
        level.append(1 if joins else 0)
        level_classes.append(handed.copy())
        if keyed:
            links.append(copy)
            links.append(top[4 * i + 2])
    var depth = 0
    while len(level) > 0:  # driver-loop: over the levels of the carrier chain (bounded)
        depth += 1
        if depth > _CARRIER_DEPTH:
            raise Error("ValueError: mojolearn core C API: " + owner + " nests carriers of a search more than "
                        + String(_CARRIER_DEPTH) + " deep")
        var below = List[Int]()
        var below_classes = List[MetaHanded]()
        for i in range(len(level) // 7):  # small-loop(the nested carriers of one level)
            var handle = level[7 * i]
            var kind = level[7 * i + 1]
            if kind == META_NUMBERED:
                continue  # (each of its fits admits what is below it, for the classes of its own rows' numbers)
            var given = level[7 * i + 2] != 0
            var keys_on = _carrier_keys(kind, level[7 * i + 4] != 0)
            var alone = level[7 * i + 6] != 0 and _leaves_classes(kind, level[7 * i + 5])
            var y_in = MemberMatrix() if given else y
            var classes_in = level[7 * i + 3] if given else classes
            if kind == META_RFE_CLASSIFIER or kind == META_RFE_REGRESSOR:
                _selector_renewed(handle, kind == META_RFE_CLASSIFIER, y_in, classes_in, rows, cols, fit_keys, fit_values,
                                  owner, level_classes[i])
            elif kind == META_MULTI_CLASSIFIER and _outputs_renewed(handle, y_in, classes_in, rows, cols, fit_keys,
                                                                    fit_values, owner):
                continue  # (what is below each output's estimator was admitted with it)
            var encoded = MetaAdmitFit()  # an encoding `meta_carrier_nested_y` makes for this level only
            var hands = meta_carrier_nested_y(kind, y_in, classes_in, owner, encoded)
            var stand = _handed_classes(kind, encoded.labels, level_classes[i])
            var pairs = meta_plan_search_sources(handle)
            for p in range(len(pairs) // 2):  # small-loop(this carrier's nested searches)
                var source = pairs[2 * p + 1]
                if member_state_find_held(source)[].library != MEMBER_STATE_LIBRARY:
                    continue  # a search the other library made keeps its clone (as at the top level)
                var inner = MetaAdmitFit()
                var minted = MemberPlan()
                if hands[0]:
                    minted = meta_search_handed_plan(source, MemberMatrix(), hands[1], rows, cols, fit_keys,
                                                     fit_values, inner, owner, keys_on, False, stand)
                else:
                    minted = meta_search_handed_plan(source, y_in, classes_in, rows, cols, fit_keys, fit_values,
                                                     inner, owner, keys_on, alone, stand)
                    if alone and len(fit.labels) == 0 and len(inner.labels) > 0:
                        fit = inner^  # the labels the search encoded are the top carrier's fit's
                try:
                    meta_plan_nested_renew(handle, pairs[2 * p], minted, member_kind_capabilities(minted))
                except error:
                    meta_admit_release(minted)
                    raise error^
                if keys_on:
                    meta_plan_seed_below(handle, pairs[2 * p])
            var kids = meta_plan_nested_carriers(handle)
            for j in range(len(kids) // 4):  # small-loop(this carrier's nested carriers)
                below.append(kids[4 * j])
                below.append(kids[4 * j + 1])
                below.append(1 if (hands[0] or given) else 0)
                below.append(hands[1] if hands[0] else level[7 * i + 3])
                below.append(1 if keys_on else 0)
                below.append(kids[4 * j + 3])
                below.append(1 if alone else 0)
                below_classes.append(stand.copy())
                if keys_on:
                    links.append(handle)
                    links.append(kids[4 * j + 2])
        level = below^
        level_classes = below_classes^
    for i in range(len(links) // 2 - 1, -1, -1):  # small-loop(the carriers below the top, the deepest first)
        meta_plan_seed_below(links[2 * i], links[2 * i + 1])


def _calibrations_below(top: MemberPlan, copy: Int) raises -> List[Int]:
    """The plan store entries of the CalibratedClassifierCVs of ensemble=False that a fit of `top`, whose entry is `copy`,
    hands its y as given: itself, or below it through the Pipelines (their last step), the threshold classifiers, the
    calibrations and a ClassifierChain. A compare a level for any other, a locked read a meta-estimator, once per renewed
    copy."""
    var found = List[Int]()
    var kind = Int(top.params[0])
    var handle = copy
    for _ in range(_CARRIER_DEPTH):  # small-loop(the estimators one inside another)
        if kind == META_CALIBRATED:
            if meta_plan_calibrates_whole(handle):
                found.append(handle)
        elif (kind != META_PIPE_CLASSIFIER and kind != META_FIXED_THRESHOLD and kind != META_TUNED_THRESHOLD
              and kind != META_CHAIN_CLASSIFIER):
            break
        var parts = meta_plan_parts(handle)
        var u = 0 if kind == META_CALIBRATED else len(parts.plans) - 1
        if u < 0 or u >= len(parts.plans) or not parts.owns(u):
            break
        ref inner = parts.plans[u]
        if inner.family != MEMBER_FAMILY_ENSEMBLE or len(inner.params) != META_PARAM_COUNT or Int(inner.params[1]) == 0:
            break
        kind = Int(inner.params[0])
        handle = Int(inner.params[1])
    return found^


def meta_calibrated_folds(top: MemberPlan, copy: Int, y: MemberMatrix, classes: Int, rows: Int, cols: Int,
                          fit_keys: List[String], fit_values: List[SchemaValue], owner: String) raises:
    """THE FOLDS' PLAN of every CalibratedClassifierCV(ensemble=False) over a search, whose estimator knows other classes than
    y (a frozen classifier's, or y's without the label -1), that a fit of `top` hands y as given (`_calibrations_below`; its
    entry's copy for this fit is `copy`, `meta_carrier_copy_renewed`'s): scikit-learn's cross_val_predict codes y before it
    fits the folds' estimators, so each search below them scores against codes and -1 is a class to it, while the one it
    ends with is fitted on y as given. The calibration's entry takes the estimator admitted on codes beside the other
    (ensemble/ensemble_member.mojo `meta_plan_fold_plan`) and owns it. A walk of the plans for any other, once per carrier
    fit; for such a one y's labels encoded once and one admission of its estimator more."""
    if y.cols != 1 or not y.given() or not (classes == MEMBER_CLASSES_LABELS
                                            or (classes == 0 and Int(top.params[0]) == META_CHAIN_CLASSIFIER)):
        return
    var whole = _calibrations_below(top, copy)
    var own = MetaAdmitFit()
    for i in range(len(whole)):  # small-loop(those calibrations: one at most, mostly)
        var parts = meta_plan_parts(whole[i])
        var base = parts.plans[0].copy()
        if base.family != MEMBER_FAMILY_ENSEMBLE or len(base.params) != META_PARAM_COUNT:
            continue
        var searched = Int(base.params[0]) == META_SEARCH_CLASSIFIER
        var known = meta_plan_frozen_answers(base)
        var holder = 0
        var semi = len(known) != 1 and meta_plan_semi(base, holder) == SEMI_ENDS
        if not (searched and len(known) == 1) and not (semi and (searched or meta_carrier_renews(base))):
            continue  # (no search below; a Pipeline over one over a frozen classifier: `_cal_some_classes` says what is left)
        if len(own.labels) == 0:
            meta_admit_encode(y, owner, own)
        if len(known) == 1:
            if meta_same_classes(known[0], own.labels[0]):
                continue
        elif meta_unlabelled_class(own.labels[0]) < 0:
            continue
        var count = own.labels[0].count()
        var inner = MetaAdmitFit()
        var minted = MemberPlan()
        if searched:
            var source = 0
            var pairs = meta_plan_search_sources(whole[i])
            for p in range(len(pairs) // 2):  # small-loop(its nested searches: one)
                if pairs[2 * p] == 0:
                    source = pairs[2 * p + 1]
            if source == 0 or member_state_find_held(source)[].library != MEMBER_STATE_LIBRARY:
                continue
            var handed = MetaHanded()
            handed.classes.append(own.labels[0].copy())
            handed.how = HANDS_CODES
            minted = meta_search_handed_plan(source, MemberMatrix(), count, rows, cols, fit_keys, fit_values, inner, owner,
                                             False, False, handed)
        else:
            minted = base.copy()
            minted.params[1] = Float64(meta_carrier_copy_renewed(base, False, MemberMatrix(), count, rows, cols, fit_keys,
                                                                 fit_values, owner, inner))
        try:
            meta_plan_fold_plan(whole[i], minted.copy(), member_kind_capabilities(minted))
        except error:
            meta_admit_release(minted)
            raise error^
        meta_plan_adopt(whole[i], [meta_admit_handle(minted)])


def meta_carrier_copy_renewed(top: MemberPlan, multi: Bool, y: MemberMatrix, classes: Int, rows: Int,
                              cols: Int, fit_keys: List[String], fit_values: List[SchemaValue], owner: String,
                              mut fit: MetaAdmitFit, given: Bool = False) raises -> Int:
    """THE NESTED SEARCH RENEW OF A CARRIER, its copy (moved unchanged out of ensemble/meta_admit_named.mojo
    `meta_carrier_renew` by lane w35-core, one body for it and the IterativeImputer's per-step renew): a deep copy of
    the plan entry that the carrier's plan `top` names (`meta_plan_clone`), each nested search plan in it replaced by the
    search admitted again from the state it was cloned from (`meta_plan_search_sources`, `meta_search_handed_plan`) with
    the y the carrier hands it (`meta_carrier_nested_y`), then the carriers below it (`_renew_carriers_deep`), then the
    classes of the frozen classifiers below compared with y's (ensemble/meta_frozen_admit.mojo, lane w971).
    `multi`: a MultiOutputClassifier, whose base search its caller admits once per output (the top level is left).
    `fit` takes the labels the search encoded when the carrier hands y as given, else y's own, encoded here. `given`: the
    carrier's fit is given a source of seeds (the caller's own fit), so a kind that seeds its nested fits gives each its
    own (`_carrier_keys`). The caller owns the copy; on a raise it is released with every renewed entry. Once per carrier
    fit (or per renewed imputation step)."""
    var kind = Int(top.params[0])
    var handle = Int(top.params[1])
    var marks = Int(top.params[META_PARAM_KIND_RENEW])
    var keys_on = _carrier_keys(kind, given)
    var given_codes = meta_carrier_nested_y(kind, y, classes, owner, fit)
    var alone = _leaves_classes(kind, marks)
    var stand = _handed_classes(kind, fit.labels, MetaHanded())
    # lane w973: a ClassifierChain reads y's values and codes each output itself, so its fit takes no codes from here; the
    # one output of such a chain is y to the search below it, whose admission reads its labels as the search alone does
    var chained = kind == META_CHAIN_CLASSIFIER
    var handed_as = MEMBER_CLASSES_LABELS if chained and classes == 0 and y.given() and y.cols == 1 else classes
    var copy = meta_plan_clone(handle, True)  # (its own copy: the estimators given fitted below it stay, lane w931a)
    try:
        var whole = _calibrations_below(top, copy)
        for i in range(len(whole)):  # small-loop(the calibrations of ensemble=False below: one at most, mostly)
            meta_plan_fold_drop(whole[i])  # (the folds' plan of an earlier fit, `meta_calibrated_folds`)
        # lane w1001: a selector or a MultiOutputClassifier that is itself what another meta-estimator fits
        if kind == META_RFE_CLASSIFIER or kind == META_RFE_REGRESSOR:
            _selector_renewed(copy, kind == META_RFE_CLASSIFIER, y, classes, rows, cols, fit_keys, fit_values, owner,
                              MetaHanded())
        elif kind == META_MULTI_CLASSIFIER and not multi and _outputs_renewed(copy, y, classes, rows, cols, fit_keys,
                                                                              fit_values, owner):
            return copy
        var pairs = List[Int]() if multi else meta_plan_search_sources(copy)
        for p in range(len(pairs) // 2):  # small-loop(the carrier's nested searches, once per fit)
            var u = pairs[2 * p]
            var source = pairs[2 * p + 1]
            if member_state_find_held(source)[].library != MEMBER_STATE_LIBRARY:
                continue
            var inner = MetaAdmitFit()
            var minted = MemberPlan()
            if given_codes[0]:
                minted = meta_search_handed_plan(source, MemberMatrix(), given_codes[1], rows, cols, fit_keys,
                                                 fit_values, inner, owner, keys_on, False, stand)
            else:
                minted = meta_search_handed_plan(source, y, handed_as, rows, cols, fit_keys, fit_values, inner, owner,
                                                 keys_on, alone, stand)
                # the labels the search encoded are the carrier fit's (y as given), but for a chain's, and a calibration's
                # over a search that leaves the label -1 out of them, which is one of the calibration's classes
                var holder = 0
                if len(fit.labels) == 0 and len(inner.labels) > 0 and not chained and (
                        kind != META_CALIBRATED or meta_plan_semi(minted, holder) == SEMI_NONE):
                    fit = inner^
            try:
                meta_plan_nested_renew(copy, u, minted, member_kind_capabilities(minted))
            except error:
                meta_admit_release(minted)
                raise error^
            if keys_on:
                meta_plan_seed_below(copy, u)
        if not (multi and classes == MEMBER_CLASSES_LABELS and y.given()):
            # (a MultiOutputClassifier fitted on labels has its caller admit what is below it once per output, too)
            _renew_carriers_deep(copy, given_codes[0], given_codes[1], y, handed_as, rows, cols, fit_keys, fit_values,
                                 owner, stand, fit, keys_on, alone)
        if not multi:
            # lane w971: the classes of every frozen classifier below, searched or not, compared with those of this fit's
            # y (a OneVsRest's, a OneVsOne's and an OutputCode's with 0 and 1), into the copy its states are made from
            if classes == MEMBER_CLASSES_LABELS and y.given() and len(fit.labels) == 0:
                meta_labels_encode(kind, y, owner, fit)  # (the fit takes these codes, and encodes nothing itself)
            if chained and handed_as != classes:
                var column = MetaAdmitFit()  # (the output's labels, for the comparison alone)
                meta_admit_encode(y, owner, column)
                _ = meta_frozen_admit(top, copy, column.labels, owner)
            else:
                _ = meta_frozen_admit(top, copy, fit.labels, owner)
    except error:
        meta_plan_release(copy)  # the copied entry and every clone it owns (the renewed searches' entries included)
        raise error^
    return copy


# ------------------------------------------------------------ THE PER-STEP RENEW OF AN ITERATIVEIMPUTER (lane w35-core)


def _iterimp_step_plan(store: Int, held: MemberPlan, y: MemberMatrix, classes: Int, rows: Int,
                       cols: Int) raises -> MemberPlan:
    """One imputation step's plan of an IterativeImputer whose estimator is a search or a carrier of a search
    (core/meta_iterimp_words.mojo II_OWNER_RENEW; wave33-core-causes.md D): scikit-learn clones the estimator for every
    step and fits the clone on that step's rows, columns and targets, so the step admits it again HERE: a search from
    its source state (the imputer's own entry `store` keeps it: `meta_plan_search_sources`; the imputer state holds the
    caller's search, core/meta_words.mojo `meta_iterimp_renews`) with `y` and `classes` as the step hands them (a
    regressor's float32 targets, or a classifier's, its labels; host words, or a slot's view) and the step's `rows` x `cols`
    (`meta_search_fresh_plan`, the one body every renew uses); a carrier from its copy `held` names
    (`meta_carrier_copy_renewed`, as the carrier's own fit renews it). The caller owns the answer's entry (word 1)."""
    if held.family != MEMBER_FAMILY_ENSEMBLE or len(held.params) != META_PARAM_COUNT:
        raise Error("mojolearn: internal error (please report it): an IterativeImputer step renews a meta-estimator plan only")
    var kind = Int(held.params[0])
    var fit = MetaAdmitFit()
    var none_keys = List[String]()
    var none_values = List[SchemaValue]()
    var owner = String("IterativeImputer")
    if kind == META_SEARCH_CLASSIFIER or kind == META_SEARCH_REGRESSOR:
        var pairs = meta_plan_search_sources(store)
        if len(pairs) < 2:
            raise Error("mojolearn: internal error (please report it): an IterativeImputer over a search keeps the search's state in its plan entry")
        return meta_search_fresh_plan(pairs[1], y, classes, rows, cols, none_keys, none_values, fit, owner)
    # (lane w1184) a classifier step's labels in a slot, for a carrier: coded where they lie, and the carrier is handed one
    # row a class, all that the admissions below read of labels (`_class_rows`)
    var coded = MetaAdmitFit()
    var handed_y = y
    if classes == MEMBER_CLASSES_LABELS and member_is_handoff(y):
        meta_admit_encode_there(held.route, y, owner, coded)
        handed_y = _class_rows(coded.labels[0])
    var copy = meta_carrier_copy_renewed(held, False, handed_y, classes, rows, cols, none_keys, none_values, owner, fit)
    _ = len(coded.labels)  # (read through `handed_y` above)
    var plan = held.copy()
    plan.params[1] = Float64(copy)
    return plan^


def _numbered_plan(source: Int, held: MemberPlan, y: MemberMatrix, rows: Int, cols: Int, keyed: Bool) raises -> MemberPlan:
    """One fit's plan of a classifier search, or of a carrier of one or of a frozen classifier, in a regressor's place
    (core/meta_words.mojo META_NUMBERED; ensemble/ensemble_member.mojo `_numbered_admitted`): scikit-learn fits a clone of
    it on the numbers `y`, whose distinct values are the classes, so it is admitted for them as its own fit is: a search
    from the state `source`, a carrier from its copy `held` names. `keyed`: that fit hands it seeds of its own. The
    caller owns the answer's entry (word 1)."""
    if held.family != MEMBER_FAMILY_ENSEMBLE or len(held.params) != META_PARAM_COUNT:
        raise Error("mojolearn: internal error (please report it): a classifier in a regressor's place is admitted again as a meta-estimator only")
    var fit = MetaAdmitFit()
    var none_keys = List[String]()
    var none_values = List[SchemaValue]()
    var owner = String("meta-estimator over a classifier")
    if Int(held.params[0]) == META_SEARCH_CLASSIFIER:
        if source <= 0:
            raise Error("mojolearn: internal error (please report it): a classifier search in a regressor's place names the search it was made from")
        return meta_search_fresh_plan(source, y, MEMBER_CLASSES_LABELS, rows, cols, none_keys, none_values, fit, owner, keyed)
    var copy = meta_carrier_copy_renewed(held, False, y, MEMBER_CLASSES_LABELS, rows, cols, none_keys, none_values, owner,
                                         fit, keyed)
    var plan = held.copy()
    plan.params[1] = Float64(copy)
    return plan^


def meta_iterimp_renew_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE PER-STEP RENEW's entry (lane w35-core; core/meta_iterimp_words.mojo II_OWNER_RENEW, II_RENEW_STEP and
    II_RENEW_RELEASE): the prep stack's IterativeImputer reaches it through the late-bound slot (II_RENEW_LATE_KEY;
    x_prep/iterimp_run.mojo `iterimp_renew_step`, `iterimp_renew_release`). Its address is taken ONLY by the publishers
    above every member (core/seam_meta_state.mojo `seam_meta_iterimp_publish`, capi/split/unit_meta.mojo HELLO), never
    inside the admission it calls (lane w42-compile-fix: `meta_iterimp_renew_address`, called by `_meta_candidate`
    and ensemble/meta_admit_named.mojo, closed a cycle the compiler refused; deleted)."""
    try:
        var ints = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        if operation == II_RENEW_RELEASE:
            if np >= 1 and ints[unsafe_offset=0] != 0:
                meta_plan_release(ints[unsafe_offset=0])
            return 0
        if (operation != II_RENEW_STEP and operation != II_RENEW_HANDED) or na < 3 or np < 4:
            raise Error("mojolearn: internal error (please report it): an IterativeImputer step's renew takes its plan, the held plan, y and four words")
        var addresses = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        var held = MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=addresses[unsafe_offset=1])
        var y = MutPointer[MemberMatrix, MutUntrackedOrigin](unsafe_from_address=addresses[unsafe_offset=2])
        var plan = MemberPlan()
        if operation == II_RENEW_HANDED:
            plan = _numbered_plan(ints[unsafe_offset=0], held[], y[], ints[unsafe_offset=1], ints[unsafe_offset=2],
                                  ints[unsafe_offset=3] != 0)
        else:
            plan = _iterimp_step_plan(ints[unsafe_offset=0], held[], y[], ints[unsafe_offset=1], ints[unsafe_offset=2],
                                      ints[unsafe_offset=3])
        MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=addresses[unsafe_offset=0])[] = plan^
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1


def _over_frozen(handle: Int) -> Bool:
    """Whether the meta-estimator of C state `handle` may nest a frozen classifier: its plan is marked, its classes are one's,
    or it nests a FrozenEstimator or a Pipeline, which may end in one. A few compares per nested estimator, once per fit of
    a search over a meta-estimator. Never raises."""
    try:
        var at = member_state_find_held(handle)
        if at[].library != MEMBER_STATE_LIBRARY:
            return False
        if meta_carrier_renews(at[].plan) or meta_carrier_compares(at[].plan) or meta_frozen_below(at[].plan):
            return True
        for u in range(len(at[].record.nested_index)):  # small-loop(its nested estimators)
            var index = at[].record.nested_index[u]
            if index < 0:
                continue
            ref nested = schema_estimator_ref(index)[]
            if nested.family == MEMBER_FAMILY_ENSEMBLE and (nested.kind == META_FROZEN or nested.kind == META_PIPE_CLASSIFIER
                                                            or nested.kind == META_PIPE_REGRESSOR):
                return True
    except:
        pass  # (freed and held by nobody: its candidates are made from the settings kept)
    return False


def _candidate_frozen(plan: MemberPlan, labels: List[MemberLabels], owner: String) raises:
    """One candidate of a search over a META base whose fits a frozen classifier below takes part in (lane w971): the
    classes compared as the candidate's own fit compares them (ensemble/meta_frozen_admit.mojo), over the labels the search
    hands it. A candidate whose classes are a frozen classifier's (a self-training or a threshold classifier) is scored by
    class codes of y: those classes only. One locked copy per level, once per candidate per fit."""
    if plan.family != MEMBER_FAMILY_ENSEMBLE or len(plan.params) != META_PARAM_COUNT or Int(plan.params[1]) == 0:
        return
    var known = meta_plan_frozen_answers(plan)
    for j in range(len(labels) if len(known) == 1 else 0):  # small-loop(the outputs of y)
        if not meta_same_classes(known[0], labels[j]):
            raise Error(meta_frozen_refusal(owner, "it scores its candidates' answers as the classes of y"))
    if len(labels) > 1 or Int(plan.params[0]) == META_MULTI_CLASSIFIER:
        meta_outputs_admit(plan, Int(plan.params[1]), labels, owner)
    else:
        _ = meta_frozen_admit(plan, Int(plan.params[1]), labels, owner)


def _candidate_carries(nested: MetaNested) raises -> Bool:
    """Whether a search's META candidate `nested` holds a search cloned from a state, itself or in a carrier below it
    (`meta_plan_search_sources`, `meta_plan_nested_carriers` of its own plan store entry): that search's plan is the
    one its state had when the candidate was cloned, so the candidate is renewed for this fit (`_candidate_renewed`).
    False for a candidate another library made (its entry is that library's). Three compares for a candidate that is
    no meta-estimator of this library; two locked reads otherwise, once per candidate per fit."""
    if nested.plan.family != MEMBER_FAMILY_ENSEMBLE or len(nested.plan.params) != META_PARAM_COUNT:
        return False
    var handle = Int(nested.plan.params[1])
    if handle == 0 or len(nested.owned) != 1 or nested.owned[0] != handle:
        return False
    return len(meta_plan_search_sources(handle)) > 0 or len(meta_plan_nested_carriers(handle)) > 0


def _candidate_renewed(mut nested: MetaNested, y: MemberMatrix, classes: Int, rows: Int, cols: Int,
                       fit_keys: List[String], fit_values: List[SchemaValue], owner: String) raises:
    """THE NESTED SEARCH RENEW OF A SEARCH'S CANDIDATE (lane w978; round r51: cross_val_score of a VotingClassifier, a
    StackingClassifier, a BaggingClassifier and a Pipeline over a search was refused at the carrier search's
    construction, "a meta-estimator over a search is not taken as a nested estimator here"): scikit-learn's search fits
    a clone of its estimator a fold, and a clone of a Voting over a search fits a clone of that search, which reads
    its grid, cv, scoring and y at that fit. So candidate `nested` of the search `owner`, a carrier of a search
    (`_candidate_carries`), has every search below it admitted again for THIS fit of `owner`, with the y `owner`
    hands its candidates (`y`, `classes`: as given) and what each carrier on the way hands on: the one body of a
    carrier's own fit (`meta_carrier_copy_renewed`, with the folds' plan of a calibration of ensemble=False below,
    `meta_calibrated_folds`, as ensemble/meta_admit_named.mojo `meta_carrier_renew` makes them). The renewed copy
    takes the place of the candidate's entry, which goes; the candidate's mask is asked again (a search's mask is its
    candidates'). The searches renewed are the states the candidate's values name: `owner`'s own copies of its base's
    nested estimators (core/member_state_ops.mojo `_meta_nested_copies`), which live as long as it does. On a raise
    the candidate keeps its entry (the caller releases it). Once per such candidate per fit of `owner`: one plan copy
    and one search admission per search below (metadata), one NEW and one FREE for the mask; nothing per fold or row,
    and nothing for any other candidate (`_candidate_carries` is asked first)."""
    var inner = MetaAdmitFit()  # (the labels a carrier encodes for what is below it: `owner` encoded its own)
    var stale = Int(nested.plan.params[1])
    var copy = meta_carrier_copy_renewed(nested.plan, False, y, classes, rows, cols, fit_keys, fit_values, owner, inner,
                                         True)
    var mask = 0
    try:
        meta_calibrated_folds(nested.plan, copy, y, classes, rows, cols, fit_keys, fit_values, owner)
        var renewed = nested.plan.copy()
        renewed.params[1] = Float64(copy)
        mask = member_kind_capabilities(renewed)
    except error:
        meta_plan_release(copy)
        raise error^
    nested.plan.params[1] = Float64(copy)
    nested.owned[0] = copy
    nested.mask = mask
    meta_plan_release(stale)


def _candidate_renew_last(mut nested: List[MetaNested], y: MemberMatrix, classes: Int, rows: Int, cols: Int,
                          fit_keys: List[String], fit_values: List[SchemaValue], owner: String, base: Int) raises:
    """`_candidate_renewed` for the candidate just appended to `nested`, when it carries a search
    (`_candidate_carries`; `base`: the state the search was given); on a refusal that candidate is taken off the list and
    released, as a candidate whose own admission refused never reached it. Once per META candidate per fit. `y`: the
    labels as `_search_admit`'s `below_y` hands them down, one row a class, so no candidate reads y's rows again (sweep
    w1168: each encoded all of them, and a y in a slot came home for it); a regressor's targets and class codes are read
    by no admission."""
    var last = len(nested) - 1
    try:
        var carries = _candidate_carries(nested[last])
        # lane w1001: a candidate that is an RFECV or a SequentialFeatureSelector, made from its named values
        var mode = selector_mode(nested[last].name)
        var selects = (mode == RFE_MODE_CV or mode == RFE_MODE_SEQUENTIAL) and len(nested[last].owned) == 1
        if carries:
            _candidate_renewed(nested[last], y, classes, rows, cols, fit_keys, fit_values, owner)
        if selects:
            _selector_set(nested[last].owned[0], nested[last].name, nested[last].keys, nested[last].values,
                          nested[last].classifier(), base, y, classes, rows, cols, fit_keys, fit_values, owner,
                          MetaHanded())
    except error:
        var refused = nested.pop()
        meta_nested_release(refused)
        raise error^


def _candidates_semi(nested: List[MetaNested], mut fit: MetaAdmitFit, encoded: Bool, scored: Bool, owner: String,
                     mut kepts: List[List[Int]]) raises -> List[Int]:
    """THE LABEL -1 BELOW A SEARCH (lane w973; ensemble/meta_unlabelled.mojo): scikit-learn's search hands every candidate y
    as given, so where the candidates end in an estimator that reads -1 as no label, the search answers y's other classes,
    and `fit`'s codes are of those, -1 for a row of the label -1; its folds and scores keep -1 a class of y's: the answer is
    [how many classes y holds, the place of each other one] for the RUN (`MselSearchPlan.semi`), empty for every other
    search. A candidate that hands y on to an estimator that asks where -1 stands (`kept_form`: a search or a calibration
    below it, each output's of a MultiOutputClassifier) is told it with every fold's fit, for the classes that fold's rows
    hold, and with the refit: `kepts`, one list an output of y (lane w974; `MselSearchPlan.told_kept`). `encoded`:
    cross_val_predict's y for a method of probabilities, which it codes first, so -1 is a class (`_validation.py`).
    `scored`: a search with a named scorer, or one that stratifies on the words of several outputs' labels. Two compares
    per candidate that is no meta-estimator, once per fit of a classifier search on labels."""
    var kept = List[Int]()
    if len(fit.labels) == 0:
        return kept^
    var marked = False
    for j in range(0 if encoded else len(fit.labels)):  # small-loop(the outputs of y)
        marked = marked or meta_unlabelled_class(fit.labels[j]) >= 0
    if not marked:
        return kept^
    var ends = 0
    var asks = False
    for c in range(len(nested)):  # small-loop(the candidates)
        var holder = 0
        var semi = meta_plan_semi(nested[c].plan, holder)
        if semi == SEMI_ENDS:
            ends += 1
        elif semi == SEMI_BINARY:
            for j in range(len(fit.labels)):  # small-loop(the outputs of y)
                if meta_unlabelled_class(fit.labels[j]) >= 0:
                    raise Error(meta_semi_binary_refusal(fit.labels[j].count()))
        asks = asks or kept_form(nested[c].plan) != KEPT_NONE
    for j in range(len(fit.labels) if asks else 0):  # small-loop(the outputs of y)
        kepts.append(meta_unlabelled_kept(fit.labels[j]))
        if len(kepts[j]) == 0:
            kepts[j].append(0)
    if ends == 0:
        return kept^
    if ends != len(nested):
        raise Error("ValueError: mojolearn: " + owner + " searches estimators that read the label -1 as no label beside others "
                    + "to which it is a class: give y without -1, or search the two kinds apart")
    if len(fit.labels) == 1:
        kept = meta_unlabelled_kept(fit.labels[0])
    elif scored:
        raise Error("ValueError: mojolearn: " + owner + ": multiclass-multioutput is not supported by a named scorer or a "
                    + "StratifiedShuffleSplit where y holds the label -1 for its estimators' unlabelled rows; scoring=None "
                    + "scores the estimators' own way")
    for j in range(len(fit.labels)):  # small-loop(the outputs of y)
        _ = meta_unlabel(fit, j)
    return kept^


def _search_admit(entry: MemberStatePtr, y: MemberMatrix, classes: Int, rows: Int, cols: Int,
                  fit_keys: List[String], fit_values: List[SchemaValue], swap: Bool,
                  mut minted: MemberPlan, keyed: Bool, joins: Bool, handed: MetaHanded,
                  encoded: Bool = False) raises -> MetaAdmitFit:
    """THE FIT'S ADMISSION (module note), called by the C owner once per fit of a search state, BEFORE the member fit
    (`meta_search_renews(entry.plan)`): `y` and `classes` as the caller gives them to the fit (class codes with
    their count, MEMBER_CLASSES_LABELS numeric or TEXT labels, or a regressor's targets), `rows` x `cols` X's shape
    (the candidates' fit-stage checks), the fit's keywords (`groups`). On success the entry holds a NEW state of the
    fit's plan (the previous state freed, its plan store entry released), its record's words, mask and role follow,
    and the answer hands the fit its encoded labels and groups (`MetaAdmitFit`: the C owner's fit takes the codes,
    so the labels are encoded ONCE per fit, as the Python door encodes them); on a refusal nothing changed but the
    base's construction-time fit-stage checks, switched off (`_nested_checks_off`).

    THE ORDER (audit p3-e1c: the Python fit's, bindings/msel_search_door.mojo `msel_search_fit` then
    bindings/member_ensemble_boundary_door.mojo `_admit_search` :4116-4973): error_score and n_jobs
    (`msel_unit_jobs`), the labels, the search's own fit-stage values (scoring's and cv's kinds, in the schema's
    words, before this file reads them), scoring / refit / cv / error_score / return_train_score, scoring None on a
    class with no score, the base, the sampler (seed, n_iter, random_state) and the candidates, a refit callback's
    words, every candidate's set_params (never tolerated), the scorers, then each candidate's admission (tolerated as
    a refusal row under a numeric error_score).
    `keyed`: the plan is for a search that another meta-estimator fits, each fit given its own seeds (core/
    seed_fit_words.mojo THE RULE): nothing is drawn here for its fits, which take theirs at each of those fits.
    `joins`: that meta-estimator hands y in the codes this answers, whatever classes they are of, and `handed`: what it
    hands instead (`_frozen_labels`). `encoded`: `_candidates_semi`'s."""
    ref record = entry[].record
    ref e = schema_estimator_ref(record.index)[]
    _unit_jobs_first(e, record.keys, record.values)
    var fit = MetaAdmitFit()
    var classifier = Int(entry[].plan.params[0]) == META_SEARCH_CLASSIFIER
    var labels = _Labels()
    var frozen = _FrozenWords()  # the places of a frozen classifier's classes, where y holds others too (lanes w941a, w971)
    var y_words = List[Float32]()  # (audit w1090g: a classifier's labels in a slot, brought home: `y_host` below)
    var y_host = y
    # y's own labels, encoded once here: what the admissions below a META base read of y (`_class_rows`), whatever the
    # candidates. Empty: a leaf base, several outputs, class codes, a regressor
    var asked = List[MemberLabels]()
    if classifier:
        # A y LENT FROM A DEVICE SLOT (audit w1090g; core/member_abi.mojo MEMBER_DEVICE_Y_FIT): one column of labels over
        # a base that is no meta-estimator is coded where it lies (`_fit_labels_there`); any other form comes home here,
        # once, and is the host y below (a meta-estimator base's admission hands y's words on: `below_y`,
        # `_frozen_labels`). One compare for a host y
        # A PIPELINE AND A FROZEN ESTIMATOR TOO (lane w1090h): their labels are coded where they lie as a leaf's are. Where
        # y holds a class that the frozen classifier at the base's end never saw, `_frozen_labels` writes every row's code
        # as its place among the classes of both, and where it holds the label -1 of an estimator that reads it as no label
        # `_candidates_semi` writes -1 for its rows: each through a table of a few words, by one launch on codes in a slot
        # (lane w1090i, `MetaAdmitFit.codes_there`; y came home for both). No admission below reads the ROWS of such a base's
        # y: a search or a cross-validating selector the base carries is handed its labels, one row a class (`asked`).
        # Before, a classifier search over any meta-estimator brought its labels home here
        if member_is_handoff(y) and classes == MEMBER_CLASSES_LABELS:
            var there = False
            if len(record.nested_index) == 1 and y.cols > 1:
                # (lane w1177: and several outputs' labels, each coded on its own, for a base whose fit reads them there)
                there = member_codes_wide(schema_estimator_ref(record.nested_index[0])[].family)
            elif len(record.nested_index) == 1 and y.cols == 1:
                ref base = schema_estimator_ref(record.nested_index[0])[]
                there = (base.family != MEMBER_FAMILY_ENSEMBLE or base.kind == META_PIPE_CLASSIFIER
                         or base.kind == META_PIPE_REGRESSOR or base.kind == META_FROZEN)
            if there:
                labels = _fit_labels_there(entry[].plan.route, y, e.name, fit)
            else:
                y_words = member_handoff_home(entry[].plan.route, y)
                y_host = MemberMatrix(member_words_view(y_words, y.rows, y.cols).data, y.rows, y.cols, y.dtype)
                labels = _fit_labels(y_host, classes, e.name, fit)
        else:
            labels = _fit_labels(y, classes, e.name, fit)  # (class codes with their count: no word of y is read)
        if len(record.nested_index) == 1:
            ref only = schema_estimator_ref(record.nested_index[0])[]
            if only.family == MEMBER_FAMILY_ENSEMBLE:  # one compare for a leaf
                if classes == MEMBER_CLASSES_LABELS and len(fit.labels) == 1:
                    asked.append(fit.labels[0].copy())  # (before a frozen classifier's take their place)
                frozen = _frozen_labels(entry, e.name, swap or joins, handed, fit, labels)
    var stage_at = SchemaAt()
    stage_at.input_y = y.given()
    schema_check_at(e, record.keys, record.values, SCHEMA_STAGE_FIT, True, stage_at)
    _nested_checks_off(record)
    var base_value = _value(e, record.keys, record.values, "estimator")
    var settings = _settings(e, record)
    var has_base = base_value.kind == SCHEMA_VALUE_ESTIMATOR and len(record.nested_index) == 1
    if has_base and len(settings.names) == 0 and not settings.refit_callback:
        _no_score_refusal(schema_estimator_ref(record.nested_index[0])[])
    if not has_base:
        raise Error(_estimator_words(e.name, base_value))
    _sampler_settings(e, record, settings)
    var candidates = _grid_candidates(record)
    var numbers = List[List[Int]]()  # a halving search over several outputs: their classes' numbers (`_halving_numbers`)
    var unlabelled = List[Int]()  # and the class of each that is the label -1 (-1: none)
    if settings.halving.on:
        var halving_counts = classifier and settings.halving.by_samples and settings.halving.min_kind != HALVING_MIN_INT
        # lane w28-compose: `_check_input_parameters`, the random search's sampler count, the resource among the searched
        # keys, then the schedule
        ref hne = schema_estimator_ref(record.nested_index[0])[]
        var known = settings.halving.by_samples or _is_param(hne, settings.halving.resource)
        if not known and settings.halving.resource.find("__") > 0:
            known = _nested_target(record.nested_keys[0], record.nested_values[0], settings.halving.resource)[0] >= 0
        halving_checks(settings.halving, known, hne.name, _halving_constant(settings))
        if halving_counts and len(fit.labels) > 1:
            numbers = _halving_numbers(labels, fit)
            for j in range(len(fit.labels)):  # small-loop(the outputs of y)
                unlabelled.append(meta_unlabelled_class(fit.labels[j]))
        # THE ROWS OF THE SCHEDULE (lane w983): a search's own fit is on `rows`, and a parameter resource counts none.
        # A search below another meta-estimator is fitted on the rows of each of that one's fits, whose number, folds and
        # classes this admission, made once for all of them, does not know: each of its fits makes the schedule
        # (model_selection/msel_halving_run.mojo), and here the candidates and iterations are as many as any can run
        var sized = swap or not settings.halving.by_samples
        if sized:
            # np.unique(y).shape[0]: the distinct labels over every output
            var n_classes = 1
            if classifier and halving_counts:
                n_classes = max(classes, 1)
                if labels.seen > 0:
                    n_classes = labels.seen  # (y's own, beside a frozen classifier's: lane w941a)
                elif labels.count > 0:
                    n_classes = labels.count
                elif len(numbers) > 0:
                    n_classes = 0
                    for j in range(len(numbers)):  # small-loop(the outputs of y)
                        for i in range(len(numbers[j])):  # small-loop(one output's classes)
                            n_classes = max(n_classes, numbers[j][i] + 1)
            if swap:
                settings.halving.n_labels = n_classes  # (its own fit's: the RUN counts nothing again)
            halving_resources(settings.halving, rows, _halving_splits(settings, entry, fit_keys, fit_values, rows),
                              n_classes)
        if settings.randomized:
            var drawn = halving_first_count(settings.halving) if sized else halving_most_count(
                settings.halving, rows, _halving_least_splits(settings, entry))
            candidates = _sampled(candidates^, drawn, settings.seed)
        if not settings.halving.by_samples:
            for k in range(len(record.grid_keys)):  # small-loop(the grid entries)
                if record.grid_keys[k] != settings.halving.resource:
                    continue
                for c in range(len(candidates)):  # driver-loop: over the candidates (one pick each)
                    if candidates[c].picks[k] >= 0:
                        raise Error("ValueError: Cannot use parameter " + settings.halving.resource + " as the "
                                    + "resource since it is part of the searched parameters.")
        if sized:
            halving_schedule(settings.halving, len(candidates))
        else:
            settings.halving.n_iterations = halving_most_iterations(settings.halving, len(candidates))
    elif settings.randomized:
        candidates = _sampled(candidates^, settings.n_iter, settings.seed)
    if len(candidates) == 0:
        raise Error(MSEL_NO_FITS_WORDS)
    if settings.refit_callback:
        if settings.many:
            for j in range(len(settings.names)):  # small-loop(the scorer names: the door's admission of each)
                _scorer_known(settings.names[j])
        raise Error(MSEL_REFIT_CALLBACK_WORDS)
    # lane w28-compose: A PARAMETER RESOURCE (HalvingGridSearchCV(resource='<param>')): one slot per (iteration,
    # candidate), iteration-major, each the candidate with the resource set to that iteration's n_resources (scikit-
    # learn's `candidate[self.resource] = n_resources`): the resource is one more grid entry of a grid-only record
    # (`_halving_grid`; its values the iterations' n_resources), each slot's pick of it its iteration. The RUN takes
    # the slots of each iteration (model_selection/msel_halving_run.mojo). Once per fit; nothing for any other search
    var c0 = len(candidates)
    var halving_param = settings.halving.on and not settings.halving.by_samples
    var grec = MemberSchemaRecord()
    if halving_param:
        grec = _halving_grid(record, settings.halving.resource, settings.halving.n_resources)
        candidates = _halving_slots(candidates, settings.halving.n_iterations)
    ref ne = schema_estimator_ref(record.nested_index[0])[]
    ref base_keys = record.nested_keys[0]
    ref base_values = record.nested_values[0]
    var meta_base = ne.family == MEMBER_FAMILY_ENSEMBLE
    var base_plan = MemberPlan()
    # EVERY CANDIDATE'S set_params (`_search_prepare` :3090-3098, before the scorers): its keys checked against the
    # base's class and its construct stage, in the door's words; never a refusal row (the door's clone raises them
    # whatever error_score is). Audit p3-e1c: these ran inside the tolerated admission, after the scorers.
    var cand_keys = List[List[String]](capacity=len(candidates))
    var cand_values = List[List[SchemaValue]](capacity=len(candidates))
    # A GRID OVER A META BASE'S OWN PARAMETERS (audit-p3-e0b; was refused whole): each candidate's set_params on the
    # base's named values below (the door's `msel_native_set_params(clone, candidate)` words for a key the class does
    # not have), then, in the candidate loop, the META admitted again from those values (`_meta_candidate`), as the
    # Python search admits each candidate's clone. A nested `a__b` key stays refused in words.
    var meta_grid = meta_base and (len(record.grid_dicts) > 0 or halving_param)
    # A BASE THE OTHER LIBRARY MADE (lane meta-rest item 1; AGENTS.md part 4 "No release without CPU and GPU working":
    # the old package searched a meta-estimator made with device='cpu' on the CPU image): the search's plan store entry
    # holds a foreign pair for it (lane meta-cross: its construction cloned the base THERE), so every candidate is made
    # THERE too: a clone of that copy (no grid), or that library's construction from the candidate's settings (a grid);
    # each candidate's own copy is that library's state, owned by its slot (its -H word), freed there with the plan.
    # One plan store read per fit of a META base; nothing for any other base
    var foreign_base = _foreign_base(entry[].plan) if meta_base else 0
    var grid = _GridIndex(ne, grec) if halving_param else _GridIndex(ne, record)  # once per fit (lane care-members)
    # THE NESTED SEARCH RENEW (lane w22-meta): a SEARCH base (GridSearchCV(GridSearchCV(...)), the cross-validation
    # tools' carrier search over a search) admitted again for THIS fit from its own state, with the y as given (a
    # search hands its estimator y as given); its minted plan is every candidate's base, released after their clones
    var fresh = MemberPlan()
    if meta_base and not meta_grid:
        # a nested META base and no grid: its clone is the current state's candidate (every candidate is the base)
        var plans = meta_state_plans(entry[].state)
        if len(plans) == 0:
            raise Error(_estimator_words(e.name, base_value))
        base_plan = plans[0].copy()
        base_plan.classes = 0
    else:
        for c in range(len(candidates)):  # driver-loop: over the candidates (set_params, once each per fit)
            var keys = List[String]()
            var values = List[SchemaValue]()
            if meta_grid:
                # lane parity-large-c (G17): a META base's own keys set, its nested `a__b` keys checked (`_meta_values`;
                # their nested estimators are made at the candidate's admission, `_nested_apply`)
                if halving_param:
                    _meta_values(ne, grec, grid, candidates[c], base_keys, base_values, keys, values)
                else:
                    _meta_values(ne, record, grid, candidates[c], base_keys, base_values, keys, values)
            elif halving_param:
                _candidate_values(ne, grec, grid, candidates[c], base_keys, base_values, keys, values)
            else:
                _candidate_values(ne, record, grid, candidates[c], base_keys, base_values, keys, values)
            schema_check_on(ne, keys, values, SCHEMA_STAGE_CONSTRUCT, True)
            cand_keys.append(keys^)
            cand_values.append(values^)
        if meta_grid and ne.kind == META_FROZEN:
            # lane w941a: scikit-learn 1.9.1 serves no such search: `_fit_and_score` (model_selection/_validation.py) goes on
            # with what `estimator.set_params(**parameters)` returned, and FrozenEstimator.set_params (frozen/_frozen.py)
            # returns None. Never a refusal row there (it is raised outside the fit's try), nor here. Once per search
            raise Error("ValueError: mojolearn: " + e.name + " cannot search the parameters of a FrozenEstimator (a fit "
                + "leaves it as it is, and scikit-learn searches none); score each frozen estimator with cross_val_score")
    var search_base = (meta_base and not meta_grid and foreign_base == 0 and len(base_plan.params) > 0
                       and (Int(base_plan.params[0]) == META_SEARCH_CLASSIFIER
                            or Int(base_plan.params[0]) == META_SEARCH_REGRESSOR))
    # lane w978: a base with no grid that is a carrier of a search (its plan's mark, copied with its words at this
    # search's construction: core/meta_words.mojo `meta_carrier_renews`, never a search). Three compares, once per fit
    var carried = meta_base and not meta_grid and foreign_base == 0 and meta_carrier_renews(base_plan)
    # where the fold rows live (the docstring of `_admit_search`): the search's own device, or a candidate naming one
    if _host_folds(grid, candidates):
        settings.host_folds = True
    var multi_y = classifier and y.given() and y.cols > 1
    if multi_y and settings.splitter != 0 and not settings.explicit:
        # lane w22-meta: a stratified splitter (StratifiedKFold, its repeated form, StratifiedGroupKFold) over a
        # MULTI-OUTPUT classifier's labels refuses in scikit-learn 1.9's words (model_selection/_split.py: its
        # `type_of_target` check) before any fit or score; StratifiedShuffleSplit stratifies on the joined rows (the
        # member's `_joined_rows`). A regressor's 2-D target is refused by the member (core/ensemble_member.mojo
        # `_fit_search_body`)
        var peek = MselSplitSpec()
        try:
            peek = split_spec_of_handle(settings.splitter)
        except:
            peek = meta_state_split_spec(entry[].state)
        if peek.kind != MSEL_SPEC_NONE and msel_spec_stratified(peek.kind) and peek.kind != MSEL_SPEC_STRATIFIED_SHUFFLE:
            raise Error("ValueError: Supported target types are: ('binary', 'multiclass'). Got '"
                        + _multi_target_type(fit) + "' instead.")
    var scoring = _scorers(e, ne, settings, classifier, labels, multi_y)
    var folds = settings.folds
    var fold_train = List[List[Int32]]()
    var fold_test = List[List[Int32]]()
    var spec = MselSplitSpec()
    if settings.explicit:
        meta_admit_folds(record, rows, fold_train, fold_test)
        folds = len(fold_test)
    elif settings.splitter != 0:
        # read again while the handle lives (a random_state=None splitter draws a fresh seed per fit, as Python reads
        # its cv object at every fit); a handle freed after construction keeps the spec the state holds (the
        # construction's, `meta_admit_search`, or the last fit's, `_renew_with`): lane sfix-meta, smoke
        # p3search:321-329 ("state ... is not a live member state" after the documented free)
        var live = True
        try:
            _ = member_state_find(settings.splitter)
        except:
            live = False
        if not live:
            spec = meta_state_split_spec(entry[].state)
        if live or spec.kind == MSEL_SPEC_NONE:
            spec = split_spec_of_handle(settings.splitter)  # its route is this column's (N-SPLIT sets it)
        meta_admit_groups(fit_keys, fit_values, spec, rows, fit)
    # what the base cross-validates by, for its candidates: one family test for any other base, once per fit
    var base_cv = List[MselSplitSpec]()
    if not meta_base and member_family_reads_splits(ne.family):
        base_cv = meta_base_cv(entry, meta_state_plans(entry[].state), ne)
    # THE CANDIDATES (:4902-4973), in candidate order; a refused one under a numeric error_score is a refusal row
    var n_labels = len(labels.words) if classifier else 0  # the label words the extra words follow (`_scorers`)
    var nested = List[MetaNested]()
    var slot_of = List[Int]()
    var refused_word = List[Int]()
    var refused_fits = List[String]()
    var slots = List[MetaNested](capacity=len(candidates))
    # lane w971: a META base over a frozen classifier that this search does not itself read (`frozen`): each candidate's
    # classes compared with y's. A compare for a leaf base, once per fit
    var compared = (meta_base and classifier and foreign_base == 0 and len(frozen.known) == 0 and len(fit.labels) > 0
                    and not meta_admit_search_serves(ne) and _over_frozen(Int(base_value.integer)))
    # lane w971a: a self-training or a threshold classifier over a frozen one that this search does read: each candidate's
    # own fit is told where its estimator's classes are among those its y is coded over (`frozen.scored`)
    var told = len(frozen.scored) == 1 and _takes_frozen(ne.kind)
    var below_y = _class_rows(asked[0]) if len(asked) == 1 else y_host  # what a search below is handed: the labels, a row each
    var below_classes = classes
    if encoded and len(fit.labels) == 1 and len(frozen.known) == 0 and meta_unlabelled_class(fit.labels[0]) >= 0:
        below_y = MemberMatrix()  # (y's codes: to it -1 is a class like any other)
        below_classes = fit.labels[0].count()
    if told and ne.kind != META_SELF_TRAINING and labels.seen > 2:
        # (their own fits see the estimator's two classes, not y's: BaseThresholdClassifier.fit)
        raise Error("ValueError: Only binary classification is supported. Unknown label type: multiclass")
    try:
        if search_base:
            # THE NESTED SEARCH RENEW (lane w22-meta): the search base admitted again for this fit (the outer search
            # encoded the labels into `fit`; the inner admission reads the same y, its own answer is dropped)
            var inner_fit = MetaAdmitFit()
            # (each fit given its own seeds; y in the codes made here, `handed` to this search as they are to that one)
            fresh = meta_search_handed_plan(Int(base_value.integer), below_y, below_classes, rows, cols, fit_keys,
                                           fit_values, inner_fit, e.name, True, len(frozen.kept) > 0, handed)
            base_plan = fresh.copy()
            base_plan.classes = 0
        for c in range(len(candidates)):  # driver-loop: over the candidates (admission, once each per fit)
            var words = String("")
            var failed = False
            var admitted = False
            try:
                if meta_grid:
                    # lane parity-large-c (G17): the candidate's nested `a__b` keys as nested estimators made by name
                    # (`_nested_apply`), held only through its admission (which clones them), then freed
                    var made = List[Int]()
                    var mkeys = cand_keys[c].copy()
                    var mvalues = cand_values[c].copy()
                    try:
                        if halving_param:
                            _nested_apply(grec, grid, candidates[c], mkeys, mvalues, made, Int(base_value.integer))
                        else:
                            _nested_apply(record, grid, candidates[c], mkeys, mvalues, made, Int(base_value.integer))
                        if foreign_base != 0:
                            # lane meta-rest: made by the library that made the base, from the candidate's settings
                            nested.append(_meta_candidate_made(ne, record.nested_index[0], mkeys, mvalues,
                                                               member_state_find(foreign_base)[].library,
                                                               foreign_base))
                        elif meta_admit_search_serves(ne):
                            # lane w50-core (job 0104 parity_a search row 7: past the freed handle, a grid over a
                            # SEARCH base refused _META_GRID_PENDING): the candidate search admitted for THIS fit
                            nested.append(_search_candidate(ne, record.nested_index[0], mkeys, mvalues,
                                                            Int(base_value.integer), below_y, below_classes, rows, cols,
                                                            fit_keys, fit_values, e.name, len(frozen.kept) > 0, handed))
                        else:
                            nested.append(_meta_candidate(ne, record.nested_index[0], mkeys, mvalues,
                                                          Int(base_value.integer)))
                            # lane w978: a candidate that carries a search has it admitted again for this fit, while
                            # the nested estimators made for its `a__b` keys (`made`) still live
                            _candidate_renew_last(nested, below_y, below_classes, rows, cols, fit_keys, fit_values,
                                                  e.name, Int(base_value.integer))
                        var paired = meta_pairwise(ne.name, ne.family, ne.kind, mkeys, mvalues)
                        nested[len(nested) - 1].mask = msel_pairwise_mask(nested[len(nested) - 1].mask, paired)
                    except error:
                        _nested_free(made)
                        raise error^
                    _nested_free(made)
                elif meta_base:
                    var clone = MetaNested(MemberPlan(), 0)
                    if foreign_base != 0:
                        # lane meta-rest: the base's copy cloned again by its own library (meta-cross's route: the
                        # plan store never copies that library's entry; was refused in META_PLAN_OTHER_LIBRARY's words)
                        clone = meta_nested_of_handle(foreign_base)
                    elif carried:
                        # lane w978 (THE NESTED SEARCH RENEW OF A SEARCH'S CANDIDATE): a base that carries a search is
                        # admitted again from the base's named values, as a grid's candidate is, so the searches it
                        # names are this search's own copies of them (they live as long as it does; the state's base
                        # clone names the caller's, which the caller may have freed)
                        clone = _meta_candidate(ne, record.nested_index[0], base_keys, base_values,
                                                Int(base_value.integer))
                    else:
                        clone = meta_nested_of_plan(base_plan.copy())
                    clone.index = record.nested_index[0]
                    clone.name = ne.name.copy()
                    nested.append(clone^)
                    if carried:
                        _candidate_renew_last(nested, below_y, below_classes, rows, cols, fit_keys, fit_values, e.name,
                                              Int(base_value.integer))
                    var paired = meta_pairwise(ne.name, ne.family, ne.kind, base_keys, base_values)
                    nested[len(nested) - 1].mask = msel_pairwise_mask(nested[len(nested) - 1].mask, paired)
                else:
                    _candidate_checks(ne, cand_keys[c], cand_values[c], rows, cols,
                                      classes if classes > 0 else labels.count, y.given())
                    # (a grid's dict that gives no `cv` leaves the base's, whatever its other dicts give)
                    if len(base_cv) == 0 or meta_same_cv(base_keys, base_values, cand_keys[c], cand_values[c]):
                        nested.append(_candidate_nested(ne, record.nested_index[0], cand_keys[c], cand_values[c], base_cv))
                    else:
                        nested.append(_candidate_nested(ne, record.nested_index[0], cand_keys[c], cand_values[c],
                                                        List[MselSplitSpec]()))
                    # a class_weight DICT (lane nested-meta P3 b; was refused at the carry): read over the labels the
                    # search fits its candidates on (y as given: scikit-learn's search hands its estimator y), once per
                    # candidate per fit, before any fold fit
                    _candidate_cw(nested[len(nested) - 1], cand_keys[c], cand_values[c], fit, handed, encoded,
                                  classes if classes > 0 else labels.count)
                    # (a fold of a candidate that reads a precomputed matrix is its rows at its train rows' columns)
                    var paired = meta_pairwise(ne.name, ne.family, ne.kind, cand_keys[c], cand_values[c])
                    nested[len(nested) - 1].mask = msel_pairwise_mask(nested[len(nested) - 1].mask, paired)
                if compared or told:
                    try:
                        if told:
                            ref taken = nested[len(nested) - 1].plan
                            _ = meta_frozen_admit(taken, meta_admit_handle(taken), frozen.scored, e.name)
                        else:
                            _candidate_frozen(nested[len(nested) - 1].plan, fit.labels, e.name)
                    except error:
                        words = String(error)  # (never a refusal row: y's classes are every fold's)
                        var refused = nested.pop()
                        meta_nested_release(refused)
                        raise error^
                admitted = meta_nested_serves(nested[len(nested) - 1], scoring.needs, classifier)
                if not admitted:
                    words = _member_refusal(ne, nested[len(nested) - 1].mask, scoring.needs, classifier)
                    var last = nested.pop()
                    meta_nested_release(last)
                    raise Error(words)
            except error:
                var text = String(error)
                if not settings.tolerate or text.startswith(_PENDING) or not admitted and words.byte_length() > 0:
                    raise error^
                failed = True
                words = text^
            if failed:
                refused_word.append(n_labels + len(scoring.extra))
                scoring.extra.append(words.copy())
                slot_of.append(-1)
                for _ in range(folds):  # small-loop(the candidate's folds: one failed fit each)
                    refused_fits.append(words.copy())
                continue
            refused_word.append(-1)
            slot_of.append(len(nested) - 1)
        if meta_admit_handle(fresh) != 0:
            # THE NESTED SEARCH RENEW (lane w22-meta): every candidate holds its own deep clone of the minted base plan
            meta_admit_release(fresh)
            fresh = MemberPlan()
        if len(nested) == 0:
            raise Error(msel_all_fits_failed_words(len(candidates) * folds, refused_fits))
        var semi_kept = List[Int]()  # lane w973: the label -1 as no label (`_candidates_semi`)
        var kepts = List[List[Int]]()
        if classifier and len(frozen.known) == 0:
            semi_kept = _candidates_semi(nested, fit, encoded, len(settings.names) > 0
                                         or (multi_y and spec.kind == MSEL_SPEC_STRATIFIED_SHUFFLE), e.name, kepts)
        for j in range(len(numbers)):  # small-loop(the outputs of a halving search's y)
            if fit.labels[j].count() < len(numbers[j]):
                _ = numbers[j].pop(unlabelled[j])  # (the codes leave the label -1 out: `_candidates_semi`)
        # THE SLOTS (:4958-4973): a refused candidate stands on the first admitted one's plan, its word in the mask
        var stand = -1
        for c in range(len(candidates)):  # small-loop(the candidates: the first admitted one)
            if stand < 0 and slot_of[c] >= 0:
                stand = slot_of[c]
        for c in range(len(candidates)):  # driver-loop: over the candidates (their slots, in candidate order)
            var src = slot_of[c] if slot_of[c] >= 0 else stand
            # its clone's entries (a META base) go with its own slot only; every other field (lent words, name) with
            # every slot (`MetaNested.carried`, the one copy: a lent array was dropped here, parity_a members row 5)
            var one = nested[src].carried(slot_of[c] >= 0)
            # (audit w1069a: the capability bits from 2^48 up stand where a refusal's word does and would be read as one)
            # (but whether it reads a CSR, or documents, lane w1095: SEARCH_LAID, which no word reaches)
            # (audit w1090g: an admitted candidate's two hand-off bits of a fit, y and the weights, are kept as the search's
            # own two, above the refusal words: `msel_candidate_mask`. The search answers its own MEMBER_DEVICE_Y_FIT from
            # them, with no state made to ask: ensemble/ensemble_member.mojo `_search_y_lent`)
            if slot_of[c] < 0 and refused_word[c] + 1 > SEARCH_REFUSED_WORDS:
                raise Error("ValueError: mojolearn: " + e.name + " with a numeric error_score keeps the words of a candidate "
                            + "it refuses beside the labels' words, " + String(SEARCH_REFUSED_WORDS) + " at most, and this "
                            + "fit holds " + String(refused_word[c] + 1) + ": pass error_score='raise' to read the refusal")
            one.mask = msel_candidate_mask(one.mask, refused_word[c] if slot_of[c] < 0 else -1)
            slots.append(one^)
        for u in range(len(nested)):  # small-loop(the admitted clones: their entries are the slots' now)
            nested[u].owned = List[Int]()
            nested[u].cv_spec = 0  # lane w32-meta: its cv splitter spec is its own slot's now (`carried`)
        # SCORING None over kinds without the score operation (:4974-5005)
        if scoring.own_score >= 0:
            var lacking = False
            for c in range(len(slots)):  # small-loop(the candidates' masks)
                lacking = lacking or (slots[c].mask & MEMBER_CAN_SCORE) == 0
            if lacking:
                if scoring.own_score == _OWN_MEMBER:
                    raise Error("NotImplementedError: " + ne.name + "'s score is not the accuracy or R^2 of its "
                        + "predict and its native member publishes no score, so a Mojolearn search with scoring=None "
                        + "cannot score it natively. Pass a scoring name.")
                for c in range(len(slots)):  # small-loop(the candidates' masks)
                    if (slots[c].mask & MEMBER_CAN_PREDICT) == 0:
                        raise Error(_member_refusal(ne, slots[c].mask, scoring.needs | MEMBER_CAN_PREDICT, classifier))
                scoring.codes.append(SCORER_ACCURACY if scoring.own_score == _OWN_ACCURACY
                                     else msel_scorer_code(String("r2"), False))
                scoring.own_row = True
        # THE SEED OF EVERY FIT (core/seed_stream.mojo EVERY FIT DRAWS): a plain estimator given a RandomStream (its own
        # random_state, or a grid of streams) fits each (run, candidate, fold) and the refit with a seed of its own, all
        # drawn here, before the RUN hands any unit to a worker. One compare per candidate value for every other search
        var seeded = List[SeedFitWords]()
        var seeded_refit = List[SeedFitWords]()
        var seed_specs = List[SeedSpec]()
        var seed_streams = List[Int]()
        var seed_folds = 0
        var seed_slots = len(candidates) * (settings.halving.n_iterations if settings.halving.on
                                            and settings.halving.by_samples else 1)
        # A META base (a Pipeline, a OneVsRest, ... whose nested estimator is given a stream, at any depth): each of its
        # fits is given one seed per stream below it, drawn here in the same order, from which its own nested fits take
        # theirs (core/seed_fit_words.mojo THE RULE). One load and compare for a META base while no stream was ever
        # given in the process, one locked read per candidate after that
        var named = List[List[Int]]()
        if (meta_base and member_state_streams_seen()) or (not meta_base and _seeds_named(cand_values)):
            named = _seed_fit_named(ne, cand_keys, cand_values, slots, meta_base)
        var any_named = False
        for c in range(len(named)):  # small-loop(the candidates)
            any_named = any_named or len(named[c]) > 0
        if any_named:
            seed_folds = _halving_splits(settings, entry, fit_keys, fit_values, rows)
            _seed_specs(ne, record.nested_index[0], cand_keys, cand_values, named, meta_base, seed_specs, seed_streams)
            if not keyed and record.seed_runs > 0:  # (0: this one fold's seed was dealt with the others')
                var source = SeedSource()  # the caller's own fit: the streams themselves
                source.top = True
                seed_search_words(seed_specs, seed_streams, source, len(named), seed_slots, seed_folds,
                                  max(record.seed_runs, 1), not settings.refit_false, seeded, seeded_refit)
        var plan = _mint_plan(slots, scoring, settings, classifier, labels, folds, fold_train^, fold_test^, spec^, c0,
                              numbers)
        if len(frozen.known) > 0:
            if len(frozen.scored) == 1 and len(frozen.places) == 0:
                fit.scored = frozen.scored.copy()  # (what `fit.codes` are the codes of: lane w1001)
            try:
                meta_plan_search_kept(meta_admit_handle(plan), frozen.kept)
                meta_plan_search_from(meta_admit_handle(plan), frozen.places, frozen.known)
            except error:
                meta_admit_release(plan)
                raise error^
        elif len(semi_kept) > 0 or len(kepts) > 0:
            try:
                meta_plan_search_kept(meta_admit_handle(plan), semi_kept)
                meta_plan_kepts(meta_admit_handle(plan), kepts)
            except error:
                meta_admit_release(plan)
                raise error^
        if keyed and len(seed_specs) > 0:
            try:
                meta_plan_search_keyed(meta_admit_handle(plan), seed_specs^, seed_streams^, seed_folds,
                                       seed_slots * seed_folds)
            except error:
                meta_admit_release(plan)
                raise error^
        elif len(seeded) > 0:
            try:
                meta_plan_search_seeded(meta_admit_handle(plan), seeded^, seeded_refit^, seed_folds,
                                        seed_slots * seed_folds)
            except error:
                meta_admit_release(plan)
                raise error^
        if swap:
            meta_renew_state(entry, plan)
        else:
            minted = plan^
    except error:
        # the clones this admission made: each is held by its `nested` entry until the slots take it, then by its
        # slot until `meta_admit_plan` adopts it (which clears the slots' lists); a release of an emptied list is a
        # no-op, so no clone is released twice
        for u in range(len(nested)):  # small-loop(the clones this admission made)
            meta_nested_release(nested[u])
        for u in range(len(slots)):  # small-loop(the slots' clones not adopted yet)
            meta_nested_release(slots[u])
        if meta_admit_handle(fresh) != 0:
            meta_admit_release(fresh)  # lane w22-meta: the renewed search base's plan, not taken by a candidate
        raise error^
    # A SEARCH'S TYPE IS ITS BASE'S (scikit-learn's BaseSearchCV `_estimator_type` delegates to the estimator; audit
    # p3-e1c: the schema's static role is a placeholder, "regressor" for both classes): the record says the base's
    record.role = ne.role
    if ne.family == MEMBER_FAMILY_ENSEMBLE:
        # lane w941: a meta-estimator's type is its state's (a FrozenEstimator's estimator's, a Pipeline's last step's), not
        # its class's: a search over a frozen regressor said "classifier"
        try:
            record.role = member_state_find_held(Int(base_value.integer))[].record.role
        except:
            pass  # (freed and held by nobody: the class's)
    _ = len(y_words)  # (a y in a slot brought home: read through `y_host` and `below_y` by the admissions above)
    _ = len(asked)  # (and the labels, through `below_y`)
    return fit^


def _mint_plan(mut slots: List[MetaNested], scoring: _Scoring, settings: _Settings, classifier: Bool,
               labels: _Labels, folds: Int, var fold_train: List[List[Int32]], var fold_test: List[List[Int32]],
               var spec: MselSplitSpec, candidates: Int, numbers: List[List[Int]]) raises -> MemberPlan:
    """The settings words (:5164-5175), the plan (`meta_admit_plan`) and its store fields (the splitter, the labels
    and cluster entry, the metric route, the default-option kernels: :5266-5355, from this column's route row): the
    fit's search plan, which the caller swaps into the search's entry (`meta_renew_state`) or hands to the RFE it is
    nested in (`meta_search_nested_plan`; lane w4-core-owed split this from the swap). On a refusal the plan goes.
    A halving search (lane w28-compose): the halving ask after the scorer groups (`halving_ask`: its settings, the
    `candidates` minted and the `numbers` of several outputs' classes, from which each fit makes its schedule), and a split
    route pinned even without a splitter (its subsamples draw on it)."""
    var many = settings.many
    var one = scoring.codes[0] if len(scoring.codes) == 1 and not many else 0
    var count = len(scoring.codes) if many else 0
    var words: List[Float64] = [Float64(one), 1.0 if settings.tolerate else 0.0, settings.error_value,
                                1.0 if settings.return_train else 0.0, Float64(settings.seed),
                                0.0 if settings.refit_false else 1.0, Float64(settings.refit_scorer), Float64(count)]
    for j in range(len(scoring.positives)):  # small-loop(one word group per scorer)
        var code_j = scoring.codes[j] if j < len(scoring.codes) else one
        var opts_j = scoring.options[j] if j < len(scoring.options) else MselScorerOptions()
        msel_scorer_group_words(words, code_j, scoring.positives[j], opts_j, scoring.sels)
    if settings.halving.on:
        halving_ask(settings.halving, settings.seed, candidates, numbers, words)
    var kind = META_SEARCH_CLASSIFIER if classifier else META_SEARCH_REGRESSOR
    var flag = 0.0 if settings.host_folds else 1.0
    var plan = meta_admit_plan(kind, flag, folds, settings.cap, False, slots, List[Float64](), List[Int](), words^,
                               fold_train^, fold_test^)
    try:
        var handle = meta_admit_handle(plan)
        var entries = meta_route_entries()
        # lane w35-core (wave34-core-causes; parity_a search row 7: "a multi-output classifier's StratifiedShuffleSplit
        # has no per-output label words"): its rows are joined from each output's NumPy `str` label words, which follow
        # the label words and the scorers' extra words (`split.row_words` names the first; nothing ever set it since
        # the Python door went). Once per fit
        var joined = classifier and spec.kind == MSEL_SPEC_STRATIFIED_SHUFFLE and len(labels.joined) > 0
        if joined:
            spec.row_words = len(labels.words) + len(scoring.extra)
        if spec.kind != MSEL_SPEC_NONE:
            meta_plan_split(handle, spec)
        elif settings.halving.on and settings.halving.by_samples:
            # lane w28-compose: no splitter, but the subsample draws need this column's split entries: a spec of no
            # splitter holding only the route (the member reads `split.kind` NONE as no splitter)
            var route_only = MselSplitSpec()
            route_only.route = entries.split
            meta_plan_split(handle, route_only)
        var label_words = labels.words.copy() if classifier else List[String]()
        for j in range(len(scoring.extra)):  # small-loop(the extra label words, after the fit's labels)
            label_words.append(scoring.extra[j])
        if joined:
            for j in range(len(labels.joined)):  # small-loop(the outputs' str label words, at split.row_words)
                label_words.append(labels.joined[j])
        # (audit w1090g) THE CLUSTER ENTRY GOES WITH THE METRIC ROUTE, whatever the scorers. The RUN leaves a member's
        # answers on the device, and reads a y lent from a slot there, only where it holds both
        # (model_selection/msel_search_run.mojo `scored_there`: the default-option kernels and the class's own R^2 are
        # this entry's device-input forms), and the search answers MEMBER_DEVICE_Y_FIT by the same two
        # (ensemble/ensemble_member.mojo `_search_y_stays`). It was set for a label-pair scorer alone, so a search scored
        # by accuracy or by a regression scorer brought every answer and its y home, and answered by whether another
        # scorer stood beside. `entries` holds it already (`meta_route_entries`): nothing is resolved here that was not.
        # BITS: the default 'roc_auc' scorer of a search now always runs roc_auc_score's own body
        # (metrics/msel_scorer_run.mojo `_binary_area`), which it ran before only beside a label-pair scorer
        # (and for scoring None over regressors, whose own score is the class's R^2: with y lent from a slot the RUN
        # scores them by that row on the device, `own_there_score`; with a host y the route is held and not read)
        var scored = (len(scoring.codes) > 0
                      or (len(settings.names) == 0 and (classifier or scoring.own_score == _OWN_R2)))
        if scored or scoring.cluster_entry or len(label_words) > 0:
            meta_plan_search_labels(handle,
                                    entries.cluster if scored or scoring.cluster_entry else entry_ref_unresolved(),
                                    label_words^)
        if scored:
            meta_plan_metric(handle, entries.metric)
        if len(scoring.codes) > 0:
            var kernels = List[EntryRef](capacity=len(slots))
            var kernel_ok = List[UInt8](capacity=len(slots))
            # the two R^2 entries, asked once per plan (x_prep/seam_prep.mojo), never per candidate
            var r2_host = EntryRef(seam_metrics_r2_host(), 0)
            var r2_device = r2_host
            comptime if not MEMBER_ROUTE_COLUMN_HOST:
                r2_device = EntryRef(seam_metrics_r2_device(), 0)
            for c in range(len(slots)):  # small-loop(the candidates: the r2 kernel of each one's route)
                # the image the door picks PER CANDIDATE (:5333-5354): the CPU image for a host route (a candidate
                # with device='cpu' on a GPU column included; audit p3-e1c: this took the column's kernel for every
                # candidate), else this column's device image; the CPU column has no device image to name
                comptime if MEMBER_ROUTE_COLUMN_HOST:
                    kernels.append(r2_host)
                else:
                    if slots[c].plan.route.device == DEVICE_CPU:
                        kernels.append(r2_host)
                    else:
                        kernels.append(r2_device)
                kernel_ok.append(UInt8(1))
            meta_plan_metric_kernels(handle, kernels^, kernel_ok^, scoring.own_row)
    except error:
        meta_admit_release(plan)
        raise error^
    return plan^


def meta_renew_state(entry: MemberStatePtr, plan: MemberPlan) raises:
    """THE SWAP of a fit-time admission (a search's, an RFE over a search's: core/meta_admit_select.mojo
    `meta_rfe_renew`): a NEW state of `plan` (its kind-exact mask into the record), then the entry holds the new plan
    and state, the old state is freed and its plan store entry released. On a refusal before the swap the new state and
    `plan` go and the entry is as it was. Once per fit (moved unchanged out of the search's `_renew_with`)."""
    var state = 0
    try:
        var call = MemberCall(plan.route)
        call.params = Int(plan.params.unsafe_ptr())
        call.param_count = len(plan.params)
        _ = member_call(plan.member, MEMBER_OP_NEW, call)
        _ = len(plan.params)  # read by NEW through the address above
        state = call.state
        var probe = MemberCall(plan.route, state)
        entry[].record.mask = member_call(plan.member, MEMBER_OP_CAPABILITIES, probe)
    except error:
        if state != 0:
            member_state_unmade(plan, state)
        else:
            meta_admit_release(plan)
        raise error^
    # THE SWAP: the entry's state and plan are this fit's; the previous ones go (their FREE frees their nested
    # states; their plan store entry goes with every clone it owns)
    var old_plan = entry[].plan.copy()
    var old_state = entry[].state
    entry[].plan = plan.copy()
    entry[].state = state
    entry[].record.words = plan.params.copy()
    if (plan.family == MEMBER_FAMILY_ENSEMBLE and len(plan.params) > 0
            and (Int(plan.params[0]) == META_BAG_CLASSIFIER or Int(plan.params[0]) == META_BAG_REGRESSOR)):
        meta_state_bag_handed(old_state, state)  # lane w1001: the members a warm Bagging keeps
    member_state_unmade(old_plan, old_state)  # (its FREE's refusal is dropped: the new state is kept)


# ------------------------------------------------------------ THE PACK: attributes and warnings


struct _Fitted(Movable):
    """A fitted search's META_BLOCK_SEARCH words (core/ensemble_member.mojo `_fit_search`'s layout), copied once per
    read."""
    var words: List[Float64]

    def __init__(out self, var words: List[Float64]):
        self.words = words^

    def best(self) -> Int:
        return Int(self.words[0])

    def folds(self) -> Int:
        return Int(self.words[1])

    def m(self) -> Int:
        return Int(self.words[3])

    def train(self) -> Bool:
        return self.words[4] != 0.0

    def seed(self) -> Int:
        return Int(self.words[5])

    def tables(self) -> Int:
        return Int(self.words[6])

    def refitted(self) -> Bool:
        return self.words[7] != 0.0


def _fitted(entry: MemberStatePtr) raises -> _Fitted:
    """The search words of the fitted state (its EXPORT of META_BLOCK_SEARCH, as the PACK reads them through
    `_export_view`), refused in the member's words when it is not fitted."""
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.block = META_BLOCK_SEARCH
    _ = member_call(entry[].plan.member, MEMBER_OP_EXPORT, call)
    var count = call.dst.rows * call.dst.cols
    if count < META_SEARCH_HEAD:
        raise Error("RuntimeError: mojolearn: the search member state has no tables")
    var at = _F64P(unsafe_from_address=call.dst.data)
    var words = List[Float64](capacity=count)
    for i in range(count):  # driver-loop: over the search words (once per attribute read)
        words.append(at[unsafe_offset=i])
    return _Fitted(words^)


def meta_search_fitted_words(entry: MemberStatePtr) raises -> List[Float64]:
    """A fitted search's META_BLOCK_SEARCH words (`_fitted`, the one export and copy), for a reader outside this file
    (lane misc-a2: core/msel_cv_entry.mojo imported the private `_fitted`). Once per read."""
    var fitted = _fitted(entry)
    var words = List[Float64]()
    swap(words, fitted.words)
    return words^


def _f64_array(var name: String, values: List[Float64]) -> ResultArray:
    var data = List[UInt8](capacity=8 * len(values))
    for i in range(len(values)):  # driver-loop: over one result column's values (once per read)
        var bits = bitcast[DType.uint64](values[i])
        for b in range(8):  # small-loop(one float64's bytes, little-endian)
            data.append(UInt8((bits >> UInt64(8 * b)) & 255))
    return ResultArray(name^, MEMBER_F64, 1, len(values), 0, data^)


def _i64_array(var name: String, values: List[Int], rank: Int) -> ResultArray:
    var data = List[UInt8](capacity=8 * len(values))
    for i in range(len(values)):  # driver-loop: over one result column's values (once per read)
        var bits = UInt64(values[i]) if values[i] >= 0 else ~UInt64(-values[i] - 1)
        for b in range(8):  # small-loop(one int64's bytes, little-endian)
            data.append(UInt8((bits >> UInt64(8 * b)) & 255))
    return ResultArray(name^, MEMBER_I64, rank, len(values) if rank > 0 else 1, 0, data^)


def _i32_array(var name: String, values: List[Int]) -> ResultArray:
    var data = List[UInt8](capacity=4 * len(values))
    for i in range(len(values)):  # driver-loop: over one result column's values (once per read)
        var bits = UInt32(values[i]) if values[i] >= 0 else ~UInt32(-values[i] - 1)
        for b in range(4):  # small-loop(one int32's bytes, little-endian)
            data.append(UInt8((bits >> UInt32(8 * b)) & 255))
    return ResultArray(name^, MEMBER_I32, 1, len(values), 0, data^)


def _drawn(record: MemberSchemaRecord, e: SchemaEstimator, fitted: _Fitted) raises -> List[_Candidate]:
    """The candidates of the fitted search whose settings are `record`, drawn again as its PACK draws them
    (`_search_candidates` with the fit's seed word, META_BLOCK_SEARCH word 5): the grid, or the sampler's permutation of
    it with the same seed."""
    var candidates = _grid_candidates(record)
    var ht = msel_halving_fitted_at(fitted.words)
    if ht >= 0:
        # lane w28-compose: a halving search's ROWS (iteration, candidate) in evaluation order, each its candidate
        # (the grid, or the sampler's first c of it with the fit's seed) and, for a parameter resource, its pick of the
        # resource entry (`_halving_grid`): its iteration
        var c = Int(fitted.words[ht + HALVING_CANDIDATES])
        if e.name == "HalvingRandomSearchCV":
            candidates = _sampled(candidates^, c, Int(fitted.words[ht + HALVING_SEED]))
        var rows_at = msel_halving_rows_at(fitted.words, ht)
        if len(candidates) != c or len(fitted.words) <= rows_at:
            raise Error("RuntimeError: mojolearn: the search's candidates changed since its fit (a grid given after "
                + "the fit); fit it again")
        var count = Int(fitted.words[rows_at])
        if count != fitted.m() or len(fitted.words) < rows_at + 1 + 2 * count:
            raise Error("RuntimeError: mojolearn: the search member state's tables are malformed")
        var by_samples = fitted.words[ht + HALVING_BY_SAMPLES] != 0.0
        var rows = List[_Candidate](capacity=max(count, 1))
        for r in range(count):  # driver-loop: over the halving rows (once per read)
            var cand = Int(fitted.words[rows_at + 1 + 2 * r])
            if cand < 0 or cand >= c:
                raise Error("RuntimeError: mojolearn: the search member state's tables are malformed")
            var picks = candidates[cand].picks.copy()
            if not by_samples:
                picks.append(Int(fitted.words[rows_at + 2 + 2 * r]))
            rows.append(_Candidate(candidates[cand].grid, picks^))
        return rows^
    if e.name == "RandomizedSearchCV":
        var n_iter = _value(e, record.keys, record.values, "n_iter")
        candidates = _sampled(candidates^, Int(n_iter.integer), fitted.seed())
    if len(candidates) != fitted.m():
        raise Error("RuntimeError: mojolearn: the search's candidates changed since its fit (a grid given after "
            + "the fit); fit it again")
    return candidates^


def _halving_param(fitted: _Fitted) -> Bool:
    """A fitted halving search with a parameter resource (its rows' values carry the resource: `_pack_grid`)."""
    var ht = msel_halving_fitted_at(fitted.words)
    return ht >= 0 and fitted.words[ht + HALVING_BY_SAMPLES] == 0.0


def _pack_grid(record: MemberSchemaRecord, e: SchemaEstimator, fitted: _Fitted) raises -> MemberSchemaRecord:
    """A parameter-resource halving search's grid-only record for its PACK (`_halving_grid` with the fitted
    iterations' n_resources and the `resource` it was fitted with). Once per read of such a search only."""
    var ht = msel_halving_fitted_at(fitted.words)
    var n_resources = List[Int]()
    for i in range(Int(fitted.words[ht + HALVING_ITERATIONS])):  # small-loop(the halving iterations)
        n_resources.append(Int(fitted.words[ht + HALVING_HEAD + 2 * i]))
    var resource = _value(e, record.keys, record.values, "resource")
    return _halving_grid(record, resource.text, n_resources)


def _halving_attribute(e: SchemaEstimator, fitted: _Fitted, name: String, mut out: List[ResultArray]) raises -> Bool:
    """A fitted halving search's own attributes (BaseSuccessiveHalving's fitted attributes, from its tail):
    n_resources_ and n_candidates_ (int64 [iterations]), n_remaining_candidates_, max_resources_,
    n_possible_iterations_, n_required_iterations_, n_iterations_ (int64 scalars) and min_resources_ (int64, or float64
    when a float factor's 'exhaust' made it a float). False: `name` is none of them (or the search is no halving one)."""
    var ht = msel_halving_fitted_at(fitted.words)
    if ht < 0:
        return False
    ref w = fitted.words
    var iterations = Int(w[ht + HALVING_ITERATIONS])
    if name == "n_resources_" or name == "n_candidates_":
        var column = List[Int](capacity=max(iterations, 1))
        var which = 0 if name == "n_resources_" else 1
        for i in range(iterations):  # small-loop(the halving iterations)
            column.append(Int(w[ht + HALVING_HEAD + 2 * i + which]))
        out.append(_i64_array(name.copy(), column, 1))
        return True
    var word = -1
    if name == "n_remaining_candidates_":
        word = HALVING_REMAINING
    elif name == "max_resources_":
        word = HALVING_MAX
    elif name == "n_possible_iterations_":
        word = HALVING_POSSIBLE
    elif name == "n_required_iterations_":
        word = HALVING_REQUIRED
    elif name == "n_iterations_":
        word = HALVING_ITERATIONS
    elif name == "min_resources_":
        if w[ht + HALVING_MIN_FLOAT] != 0.0:
            out.append(_f64_array(String("min_resources_"), [w[ht + HALVING_MIN]]))
            out[len(out) - 1].rank = 0
            return True
        word = HALVING_MIN
    if word < 0:
        return False
    out.append(_i64_array(name.copy(), [Int(w[ht + word])], 0))
    return True


def meta_search_attribute(entry: MemberStatePtr, name: String) raises -> List[ResultArray]:
    """A fitted search's PACK attribute `name` (`_search_pack` :6216-6323) as RESULT arrays:

      cv_results_     per scorer (suffixed '_<name>' for a multi-metric scoring, in its name order)
                      split<i>_test_score, mean_test_score, std_test_score (float64 [m]), rank_test_score (int32
                      [m]); with return_train_score split<i>_train_score and mean_train_score; and the candidates:
                      `params_grid` (int64 [m], each candidate's dict in the grid list), and scikit-learn's `params`
                      (a list of each candidate's dict of values) and, per grid key in sorted order (Python's
                      sorted(set(chain(candidates)))), `param_<key>` (the candidates' values: `_cv_candidate_fields`;
                      lane w6-core, was the index of each value among those given)
      best_params_    the best candidate's dict of values, one field per key (`_best_values`; was its indices)
      best_index_     int64 scalar; best_score_ float64 scalar
      n_splits_       int64 scalar; multimetric_ int64 scalar 0 / 1

    best_index_, best_score_ and best_params_ do not exist for a multi-metric search with refit=False (Python's
    AttributeError words). Once per read; nothing is kept."""
    ref record = entry[].record
    ref e = schema_estimator_ref(record.index)[]
    var fitted = _fitted(entry)
    var settings_names = _Settings()
    _scorer_names(e, _value(e, record.keys, record.values, "scoring"), settings_names)
    var many = settings_names.many
    var out = List[ResultArray]()
    if name == "n_splits_":
        out.append(_i64_array(String("n_splits_"), [fitted.folds()], 0))
        return out^
    if name == "multimetric_":
        out.append(_i64_array(String("multimetric_"), [1 if many else 0], 0))
        return out^
    if name == "refit_time_":
        # lane w520-s5a: scikit-learn's refit_time_, the seconds the refit of the best took (the member's
        # META_BLOCK_REFIT_TIME word, timed by the RUN around the refit's one fit wave); refit=False has none
        # (scikit-learn's search then has no such attribute). A timing, not bits: no verify digest reads it.
        var call = MemberCall(entry[].plan.route, entry[].state)
        call.block = META_BLOCK_REFIT_TIME
        _ = member_call(entry[].plan.member, MEMBER_OP_EXPORT, call)
        if call.dst.rows * call.dst.cols != 1:
            raise Error("AttributeError: '" + e.name + "' object has no attribute 'refit_time_'")
        var seconds = ResultArray(String("refit_time_"), MEMBER_F64, 0, 1, 0, List[UInt8]())
        var bits = bitcast[DType.uint64](_F64P(unsafe_from_address=call.dst.data)[unsafe_offset=0])
        for b in range(8):  # small-loop(one float64's bytes)
            seconds.data.append(UInt8((bits >> UInt64(8 * b)) & 255))
        out.append(seconds^)
        return out^
    if name == "best_estimator_":
        return _best_estimator(entry, e, fitted)
    if name == "scorer_":
        return _scorer_states(e, _value(e, record.keys, record.values, "scoring"), settings_names, fitted)
    if _halving_attribute(e, fitted, name, out):  # lane w28-compose: n_resources_, n_candidates_, ...
        return out^
    var halving_param = _halving_param(fitted)
    var has_best = fitted.refitted() or not many
    if name == "best_index_" or name == "best_score_" or name == "best_params_":
        if not has_best:
            raise Error("AttributeError: '" + e.name + "' object has no attribute '" + name + "'")
        if name == "best_index_":
            out.append(_i64_array(String("best_index_"), [fitted.best()], 0))
            return out^
        if name == "best_score_":
            var best = ResultArray(String("best_score_"), MEMBER_F64, 0, 1, 0, List[UInt8]())
            var bits = bitcast[DType.uint64](fitted.words[2])
            for b in range(8):  # small-loop(one float64's bytes)
                best.data.append(UInt8((bits >> UInt64(8 * b)) & 255))
            out.append(best^)
            return out^
        var candidates = _drawn(record, e, fitted)
        if halving_param:
            var grec = _pack_grid(record, e, fitted)
            _best_values(grec, candidates[fitted.best()], _sorted_keys(grec, candidates), out)
        else:
            _best_values(record, candidates[fitted.best()], _sorted_keys(record, candidates), out)
        return out^
    if name != "cv_results_":
        var halving_names = String("")
        if halving_serves(e.name):
            halving_names = (", n_resources_, n_candidates_, n_remaining_candidates_, max_resources_, min_resources_, "
                + "n_possible_iterations_, n_required_iterations_, n_iterations_")
        raise Error("AttributeError: mojolearn core C API: " + e.name + " has no result attribute "
            + schema_repr_text(name) + " (cv_results_, best_params_, best_index_, best_score_, best_estimator_, "
            + "n_splits_, multimetric_, refit_time_, scorer_" + halving_names + ")")
    var candidates = _drawn(record, e, fitted)
    var m = fitted.m()
    var folds = fitted.folds()
    var tables = fitted.tables()
    if (len(settings_names.names) if many else 1) != tables:
        raise Error("RuntimeError: mojolearn: the search's scorers changed since its fit; fit it again")
    var per = m * (2 * folds + 4) if fitted.train() else m * (folds + 3)
    if len(fitted.words) < META_SEARCH_HEAD + tables * per:
        raise Error("RuntimeError: mojolearn: the search member state's tables are malformed")
    var grids = List[Int](capacity=m)
    for c in range(m):  # driver-loop: over the candidates (their dicts)
        grids.append(candidates[c].grid)
    out.append(_i64_array(String("params_grid"), grids, 1))
    if halving_param:
        var grec = _pack_grid(record, e, fitted)
        _cv_candidate_fields(grec, candidates, _sorted_keys(grec, candidates), out)
    else:
        _cv_candidate_fields(record, candidates, _sorted_keys(record, candidates), out)
    var ht = msel_halving_fitted_at(fitted.words)
    if ht >= 0:
        # lane w28-compose: cv_results_'s `iter` and `n_resources` (scikit-learn's more_results), one per row
        var rows_at = msel_halving_rows_at(fitted.words, ht)
        var iters = List[Int](capacity=m)
        var resources = List[Int](capacity=m)
        for r in range(m):  # driver-loop: over the halving rows
            var it = Int(fitted.words[rows_at + 2 + 2 * r])
            iters.append(it)
            resources.append(Int(fitted.words[ht + HALVING_HEAD + 2 * it]))
        out.append(_i64_array(String("iter"), iters, 1))
        out.append(_i64_array(String("n_resources"), resources, 1))
    ref w = fitted.words
    for j in range(tables):  # small-loop(the scorers' tables, in their order)
        var suffix = String("")
        if many:
            # a dict scoring's suffix is its key (parity-main G17), else the scorer name
            if j < len(settings_names.keys):
                suffix = "_" + settings_names.keys[j]
            else:
                suffix = "_" + settings_names.names[j]
        var at = META_SEARCH_HEAD + j * per
        for f in range(folds):  # driver-loop: over the folds (one column each)
            var column = List[Float64](capacity=m)
            for c in range(m):  # driver-loop: over one fold's candidates
                column.append(w[at + c * folds + f])
            out.append(_f64_array("split" + String(f) + "_test_score" + suffix, column))
        at += m * folds
        var means = List[Float64](capacity=m)
        var stds = List[Float64](capacity=m)
        var ranks = List[Int](capacity=m)
        for c in range(m):  # driver-loop: over the candidates (their tables)
            means.append(w[at + c])
            stds.append(w[at + m + c])
            ranks.append(Int(w[at + 2 * m + c]))
        at += 3 * m
        out.append(_f64_array("mean_test_score" + suffix, means))
        out.append(_f64_array("std_test_score" + suffix, stds))
        out.append(_i32_array("rank_test_score" + suffix, ranks))
        if fitted.train():
            for f in range(folds):  # driver-loop: over the folds (one train column each)
                var column = List[Float64](capacity=m)
                for c in range(m):  # driver-loop: over one fold's candidates
                    column.append(w[at + c * folds + f])
                out.append(_f64_array("split" + String(f) + "_train_score" + suffix, column))
            var train_means = List[Float64](capacity=m)
            for c in range(m):  # driver-loop: over the candidates (their train means)
                train_means.append(w[at + m * folds + c])
            out.append(_f64_array("mean_train_score" + suffix, train_means))
    return out^


def _refitted_state(entry: MemberStatePtr) raises -> Int:
    """The member state word of the search's refitted best (its EXPORT of META_BLOCK_NESTED: one int64 word, as the
    PACK reads it through `_export_i64`, :6228-6230)."""
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.block = META_BLOCK_NESTED
    _ = member_call(entry[].plan.member, MEMBER_OP_EXPORT, call)
    if call.dst.rows * call.dst.cols != 1 or call.dst.dtype != MEMBER_I64 or call.dst.data == 0:
        raise Error("RuntimeError: mojolearn: the search member state does not match its best estimator")
    var word = Int(_I64P(unsafe_from_address=call.dst.data)[unsafe_offset=0])
    if word == 0:
        raise Error("RuntimeError: mojolearn: the search member state holds no refitted best")
    return word


# THE FITTED STATE COPIED: core/meta_admit_result.mojo `meta_fitted_copy` / `meta_fitted_clone` (lane p3-e0b: this
# file's `_copy_fitted` moved there as the ONE body of every handle-valued attribute, with the publication-block rule).


def _scorer_states(e: SchemaEstimator, scoring: SchemaValue, settings: _Settings,
                   fitted: _Fitted) raises -> List[ResultArray]:
    """scorer_ AS STATE HANDLES (lane lack-a3; was c_pending): the Python PACK's `scorer_` (bindings/
    member_ensemble_boundary_door.mojo:6337-6347, written only with refit: refit=False has no such attribute) is
    `get_scorer(scoring)`: None for scoring=None, the scorer object of a name (the named table's make_scorer: its
    metric, sign, response and keywords, core/msel_scorer_spec.mojo `msel_named_scorer`), the given make_scorer
    itself, or for a multi-metric scoring a dict name -> scorer. The C form: `scorer_` int64, one NEW make_scorer
    state the caller owns per scorer (a given make_scorer: a new state of the same named values), rank 0 for one
    scorer, rank 1 in the names' order for several (the dict's keys are get_param('scoring')'s names); None is the
    handle 0 with family -1. `family` int64 beside it. Once per read; nothing is kept."""
    if not fitted.refitted():
        raise Error("AttributeError: '" + e.name + "' object has no attribute 'scorer_'")
    var out = List[ResultArray]()
    if scoring.kind == SCHEMA_VALUE_NONE:
        out.append(_i64_array(String("scorer_"), [0], 0))
        out.append(_i64_array(String("family"), [-1], 0))
        return out^
    var index = schema_find(String("make_scorer"))
    if index < 0:
        raise Error("RuntimeError: mojolearn core: no estimator named 'make_scorer' in this library's schema")
    var handles = List[Int]()
    var families = List[Int]()
    try:
        if scoring.kind == SCHEMA_VALUE_ESTIMATOR:
            var keys = List[String]()
            var values = List[SchemaValue]()
            msel_scorer_spec_values(msel_scorer_spec_of_handle(Int(scoring.handles[0])), keys, values)
            handles.append(meta_named_state(index, keys, values))
            families.append(MEMBER_FAMILY_SPLIT)
        elif scoring.kind == SCHEMA_VALUE_ESTIMATOR_LIST:
            # parity-main G17: a dict of specifications: one new state of each entry's values, in the dict's order
            for k in range(len(scoring.handles)):  # small-loop(the dict's scorers, once per read)
                var keys = List[String]()
                var values = List[SchemaValue]()
                msel_scorer_spec_values(msel_scorer_spec_of_handle(Int(scoring.handles[k])), keys, values)
                handles.append(meta_named_state(index, keys, values))
                families.append(MEMBER_FAMILY_SPLIT)
        elif scoring.kind == _SCORING_TREE:
            # lane wiring-rows (parity-main G17 W5): a dict given as one nested value: each entry's scorer, a name's
            # named scorer or a specification's own values, in the dict's order
            var entries = Int(scoring.exact[0]) >> 8 if len(scoring.exact) >= 2 else 0
            for k in range(entries):  # small-loop(the dict's scorers, once per read)
                var item_at = 2 + 2 * k
                var keys = List[String]()
                var values = List[SchemaValue]()
                if (Int(scoring.exact[2 * item_at]) & 255) == SCHEMA_VALUE_ESTIMATOR:
                    msel_scorer_spec_values(msel_scorer_spec_of_handle(Int(scoring.exact[2 * item_at + 1])), keys,
                                            values)
                else:
                    msel_scorer_spec_values(msel_named_scorer(scoring.texts[item_at]), keys, values)
                handles.append(meta_named_state(index, keys, values))
                families.append(MEMBER_FAMILY_SPLIT)
        else:
            for j in range(len(settings.names)):  # small-loop(the scorer names, once per read)
                var keys = List[String]()
                var values = List[SchemaValue]()
                msel_scorer_spec_values(msel_named_scorer(settings.names[j]), keys, values)
                handles.append(meta_named_state(index, keys, values))
                families.append(MEMBER_FAMILY_SPLIT)
    except error:
        _nested_free(handles)
        raise error^
    var rank = 1 if settings.many else 0
    out.append(_i64_array(String("scorer_"), handles, rank))
    out.append(_i64_array(String("family"), families, rank))
    return out^


def _best_estimator(entry: MemberStatePtr, e: SchemaEstimator, fitted: _Fitted) raises -> List[ResultArray]:
    """best_estimator_ AS A STATE HANDLE (audit p3-e1c: c_pending before; the Python PACK's `best_estimator_`,
    :6326-6336, is the best candidate's clone holding the refit state): a NEW C state of the base's class made by
    name with the best candidate's parameters (core/member_host_door.mojo `member_host_new_named`, the one
    construction every C state takes), the search's refitted member's fitted blocks copied into it
    (`_copy_fitted`), the fit's labels kept with it (a classifier fitted on labels predicts labels), minted in the
    state table. The RESULT holds `best_estimator_` (int64: the handle) and `family` (int64: its family, for
    mojolearn_member_* calls). The caller OWNS the state: free it with mojolearn_member_free(family, handle); it is
    independent of the search (a later fit or free of the search does not touch it). Each read makes a new state:
    read it once and keep the handle. Refused in words: refit=False (Python's AttributeError, the attribute does not
    exist). A META base (lane parity-large-c): its whole fitted state through `meta_fitted_meta_clone`. Once per
    read; one copy of the fitted blocks."""
    if not fitted.refitted():
        raise Error("AttributeError: '" + e.name + "' object has no attribute 'best_estimator_'")
    ref record = entry[].record
    if len(record.nested_index) != 1:
        raise Error("RuntimeError: mojolearn: the search member state does not match its best estimator")
    ref ne = schema_estimator_ref(record.nested_index[0])[]
    var plans = meta_state_plans(entry[].state)
    if len(plans) != 1:
        raise Error("RuntimeError: mojolearn: the search member state does not match its best estimator")
    var source = _refitted_state(entry)
    var candidates = _drawn(record, e, fitted)
    var keys = List[String]()
    var values = List[SchemaValue]()
    # lane w28-compose: a parameter-resource halving search's best is made with its row's resource value too (the grid
    # record with the resource entry: `_pack_grid`); every other search reads its own record's grid
    var halving_param = _halving_param(fitted)
    var grec = _pack_grid(record, e, fitted) if halving_param else MemberSchemaRecord()
    var grid = _GridIndex(ne, grec) if halving_param else _GridIndex(ne, record)
    var labels = List[MemberLabels]()
    if len(record.labels) > 0:
        # lane owed-core: every output's classes of a search fitted on a 2-D y (one table per output; the member
        # clone keeps them all, ensemble/meta_admit_result.mojo `meta_fitted_clone`), so best_estimator_.classes_
        # answers one list per output, as the search's own fit did. It handed output 0's table only. Owed-core
        # audit: a META base too (core/member_meta_archive.mojo `meta_fitted_meta_clone`, `meta_foreign_fitted_handle`
        # keep every table); a one-output fit's one table is the same list as before
        labels = record.labels.copy()
    var handle = 0
    if ne.family == MEMBER_FAMILY_ENSEMBLE:
        # lane parity-large-c (G17): a META base's refitted best is a whole META state: made by name with the best
        # candidate's values (its nested `a__b` keys as nested estimators made by name, held through the clone, then
        # freed) and its fitted walk carried by the model file's one save / load body
        # (core/member_meta_archive.mojo `meta_fitted_meta_clone`); the caller owns it, as every other base's
        if halving_param:
            _meta_values(ne, grec, grid, candidates[fitted.best()], record.nested_keys[0], record.nested_values[0],
                         keys, values)
        else:
            _meta_values(ne, record, grid, candidates[fitted.best()], record.nested_keys[0], record.nested_values[0],
                         keys, values)
        var made = List[Int]()
        # lane meta-rest (item 1): a base the other library made: its refitted best is that library's state (it
        # writes its own fitted walk and loads it back: core/member_meta_archive.mojo `meta_foreign_fitted_handle`);
        # its free goes there through the C entry's forward. One plan store read per read
        var foreign_base = _foreign_base(entry[].plan)
        # lane w50-core: the state the search was given (a freed nested estimator read from its construction copies;
        # a search base's grid lent to the refitted best, whose cv_results_ reads it)
        var base = Int(_value(e, record.keys, record.values, "estimator").integer)
        try:
            if halving_param:
                _nested_apply(grec, grid, candidates[fitted.best()], keys, values, made, base)
            else:
                _nested_apply(record, grid, candidates[fitted.best()], keys, values, made, base)
            if foreign_base != 0:
                handle = meta_foreign_fitted_handle(foreign_base, plans[0], source, keys, values, labels,
                                                    record.fitted_shape, record.y_dtype)
            else:
                handle = meta_fitted_meta_clone(record.nested_index[0], keys, values, plans[0], source, labels,
                                                record.fitted_shape, record.y_dtype,
                                                base if meta_admit_search_serves(ne) else 0)
        except error:
            _nested_free(made)
            raise error^
        _nested_free(made)
    else:
        if halving_param:
            _candidate_values(ne, grec, grid, candidates[fitted.best()], record.nested_keys[0],
                              record.nested_values[0], keys, values)
        else:
            _candidate_values(ne, record, grid, candidates[fitted.best()], record.nested_keys[0],
                              record.nested_values[0], keys, values)
        # the one clone body (core/meta_admit_result.mojo; lane p3-e0b): made by name with the best candidate's
        # values, the refitted member's blocks copied in, the fit's labels kept, minted; the caller owns it. Lane
        # w80-shapes: with the search's fitted shape (the refit saw the search's X and y as given), kept by a leaf of a
        # from-fit family that reads none from its blocks (an SVC / GaussianNB / GP best refused n_features_in_), as
        # the META base above keeps it
        handle = meta_fitted_clone_shaped(record.nested_index[0], keys, values, plans[0], source, labels,
                                          record.fitted_shape, record.y_dtype)
    var out = List[ResultArray]()
    out.append(_i64_array(String("best_estimator_"), [handle], 0))
    out.append(_i64_array(String("family"), [ne.family], 0))
    return out^


def meta_search_load_best(plan: MemberPlan, outer: Int, u: Int, record: MemberSchemaRecord,
                          words: List[Float64]) raises -> List[Int]:
    """A SEARCH THAT IS LOADED HOLDS ITS BEST CANDIDATE, NOT THE ESTIMATOR IT WAS GIVEN: before the fitted state is read
    into it, the plan store entry of `plan` (a search made by name, whose one candidate is the estimator it was given) is
    made the entry of a search over that estimator with the best candidate's values. A meta-estimator's nested members and
    its own words come from there, and the values of a candidate may name other estimators (a Pipeline step, a
    TransformedTargetRegressor's regressor), another vote or another passthrough: the load refused the first ("the model
    bytes hold nested member ...") and answered the others by the estimator's own.
    `record`: the search's settings; for a search nested in another meta-estimator, whose entry is `outer` and place there
    `u`, those of the state it was made from (`meta_plan_search_sources`), and `record` is not read. `words`: its fitted
    words (META_BLOCK_SEARCH). Answers the states made on the way, which the caller frees when the load is over (a search
    below the best is read from one of them). Nothing is done for a leaf (its words are in the file), for a search without
    a grid or without a refit, for an estimator the other library made (it loads its own) and for a grid given after the
    fit, whose candidates are not the fitted ones. Once per loaded search over a meta-estimator: one construction by
    name."""
    if outer == 0:
        return _load_best(plan, record, words)
    var pairs = meta_plan_search_sources(outer)
    for k in range(len(pairs) // 2):  # small-loop(the holder's nested searches)
        if pairs[2 * k] == u:
            var source: MemberStatePtr
            try:
                source = member_state_find_held(pairs[2 * k + 1])
            except:
                return List[Int]()  # (its settings are gone: the estimator it was given stands, as before)
            return _load_best(plan, source[].record, words)
    return List[Int]()


def _load_best(plan: MemberPlan, record: MemberSchemaRecord, words: List[Float64]) raises -> List[Int]:
    """`meta_search_load_best` with the search's settings at hand."""
    var made = List[Int]()
    if (record.index < 0 or len(record.nested_index) != 1 or record.nested_index[0] < 0 or len(record.grid_keys) == 0
            or len(words) < META_SEARCH_HEAD):
        return made^
    ref ne = schema_estimator_ref(record.nested_index[0])[]
    var fitted = _Fitted(words.copy())
    var given_at = _at(record.keys, String("estimator"))
    if (ne.family != MEMBER_FAMILY_ENSEMBLE or not fitted.refitted() or given_at < 0
            or record.values[given_at].kind != SCHEMA_VALUE_ESTIMATOR or len(record.values[given_at].handles) != 1
            or _foreign_base(plan) != 0):
        return made^
    ref e = schema_estimator_ref(record.index)[]
    var candidates = List[_Candidate]()
    try:
        candidates = _drawn(record, e, fitted)
    except:
        return made^  # (a grid given after the fit)
    var best = fitted.best()
    if best < 0 or best >= len(candidates):
        return made^  # (the import of the words refuses it)
    var halving_param = _halving_param(fitted)
    var grec = _pack_grid(record, e, fitted) if halving_param else MemberSchemaRecord()
    var grid = _GridIndex(ne, grec) if halving_param else _GridIndex(ne, record)
    var base = Int(record.values[given_at].handles[0])
    var keys = List[String]()
    var values = List[SchemaValue]()
    try:
        if halving_param:
            _meta_values(ne, grec, grid, candidates[best], record.nested_keys[0], record.nested_values[0], keys, values)
            _nested_apply(grec, grid, candidates[best], keys, values, made, base)
        else:
            _meta_values(ne, record, grid, candidates[best], record.nested_keys[0], record.nested_values[0], keys, values)
            _nested_apply(record, grid, candidates[best], keys, values, made, base)
        # as a candidate of a fit is made (`_search_candidate`)
        var handle = 0
        if _handles_live(values):
            handle = _named_lent(record.nested_index[0], keys, values, base)
        else:
            handle = _settings_made(ne, record.nested_index[0], keys, values, MEMBER_STATE_LIBRARY, base)
        made.append(handle)
        var given = record.values.copy()
        given[given_at].handles[0] = Int64(handle)
        given[given_at].integer = Int64(handle)
        if len(given[given_at].nested) > 0:
            given[given_at].nested[0] = tree_nested_of(Int64(handle))
        var nested = List[MetaNested]()
        var fresh = meta_admit_search(e, record.keys, given, nested)
        try:
            meta_plan_exchange(meta_admit_handle(plan), meta_admit_handle(fresh))
        except error:
            meta_admit_release(fresh)
            raise error^
        meta_admit_release(fresh)  # (what the plan's entry held before)
    except error:
        _nested_free(made)
        raise error^
    return made^


def _sorted_keys(record: MemberSchemaRecord, candidates: List[_Candidate]) -> List[String]:
    """The keys of every candidate, one of each, sorted (Python's `sorted(set(chain.from_iterable(candidates)))`)."""
    var keys = List[String]()
    for c in range(len(candidates)):  # driver-loop: over the candidates (their keys)
        for k in range(len(candidates[c].picks)):  # small-loop(the grid entries)
            if candidates[c].picks[k] < 0:
                continue
            ref key = record.grid_keys[k]
            var seen = False
            for q in range(len(keys)):  # small-loop(the keys so far)
                seen = seen or keys[q] == key
            if seen:
                continue
            var at = len(keys)
            while at > 0 and _byte_less(key, keys[at - 1]):  # small-loop(the keys so far)
                at -= 1
            keys.insert(at, key.copy())
    return keys^


def _value_index(record: MemberSchemaRecord, starts: List[Int], c: _Candidate, key: String) -> Int:
    """Where candidate `c`'s value of `key` is in `record.grid_values` (`starts`: each entry's first value, `_starts`);
    -1 when its dict has no such key."""
    for k in range(len(c.picks)):  # small-loop(the grid entries)
        if c.picks[k] >= 0 and record.grid_keys[k] == key:
            return starts[k] + c.picks[k]
    return -1


def _starts(record: MemberSchemaRecord) -> List[Int]:
    """Each grid entry's first value in `record.grid_values` (the values end to end, `grid_counts` per entry)."""
    var starts = List[Int](capacity=len(record.grid_counts))
    var at = 0
    for k in range(len(record.grid_counts)):  # small-loop(the grid entries)
        starts.append(at)
        at += record.grid_counts[k]
    return starts^


def _cv_candidate_fields(record: MemberSchemaRecord, candidates: List[_Candidate], keys: List[String],
                      mut out: List[ResultArray]) raises:
    """lane w6-core (wave5-w5-python-failures: cv_results_ had no `params`; the core answered grid INDICES and no
    adapter may map them): cv_results_'s candidates as the VALUES the caller gave, scikit-learn's two forms:
      params           a LIST of one mapping per candidate, "params.<i>.<key>" (core/answer_fields.mojo
                       `answer_value_fields`: each value as given, an estimator its handle given)
      param_<key>      per key in sorted order: int64 [m] when every candidate has the key with an int value, float64 [m]
                       when every one is an int or a float, TEXT [m] when every one is a str; any other column (an
                       absent entry: scikit-learn's masked entry, None; a bool, an estimator, a list, mixed kinds) a
                       LIST of the values, "param_<key>.<i>", an absent one None
    Was: `param_<key>` the index of the value among those given (-1 absent), which only the old Python door mapped
    back. Once per cv_results_ read; over the candidates and keys (tens)."""
    var m = len(candidates)
    var starts = _starts(record)
    var nesting = ResultNesting()
    for q in range(len(keys)):  # small-loop(the grid's keys)
        var at = List[Int](capacity=m)
        var ints = True
        var numbers = True
        var texts = True
        for c in range(m):  # driver-loop: over the candidates (their value of this key)
            var v = _value_index(record, starts, candidates[c], keys[q])
            at.append(v)
            var kind = record.grid_values[v].kind if v >= 0 else -1
            var scalar_text = kind == SCHEMA_VALUE_TEXT and len(record.grid_values[v].texts) == 0
            ints = ints and kind == SCHEMA_VALUE_INT
            numbers = numbers and (kind == SCHEMA_VALUE_INT or kind == SCHEMA_VALUE_FLOAT)
            texts = texts and scalar_text
        var name = "param_" + keys[q]
        if m > 0 and ints:
            var column = List[Int](capacity=m)
            for c in range(m):  # driver-loop: over the candidates
                column.append(Int(record.grid_values[at[c]].integer))
            out.append(_i64_array(name^, column, 1))
        elif m > 0 and numbers:
            var column = List[Float64](capacity=m)
            for c in range(m):  # driver-loop: over the candidates
                ref v = record.grid_values[at[c]]
                column.append(Float64(v.integer) if v.kind == SCHEMA_VALUE_INT else v.number)
            out.append(_f64_array(name^, column))
        elif m > 0 and texts:
            var column = List[String](capacity=m)
            for c in range(m):  # driver-loop: over the candidates
                column.append(record.grid_values[at[c]].text.copy())
            out.append(answer_texts(name^, column))
        else:
            nesting.as_list(name, m)
            for c in range(m):  # driver-loop: over the candidates
                var path = answer_join(name, String(c))
                if at[c] < 0:
                    out.append(answer_none(path^))
                else:
                    answer_value_fields(record.grid_values[at[c]], path, False, out, nesting)
    nesting.as_list(String("params"), m)
    for c in range(m):  # driver-loop: over the candidates (their dicts)
        var item = answer_join(String("params"), String(c))
        var given = 0
        for q in range(len(keys)):  # small-loop(the grid's keys, sorted: ParameterGrid's key order)
            var v = _value_index(record, starts, candidates[c], keys[q])
            if v < 0:
                continue
            given += 1
            answer_value_fields(record.grid_values[v], answer_join(item, keys[q]), False, out, nesting)
        if given == 0:
            nesting.as_empty_mapping(item)  # ParameterGrid({}): the one candidate {}
    var extra = nesting.fields()
    for i in range(len(extra)):  # small-loop(the three nesting fields)
        out.append(extra[i].copy())


def _best_values(record: MemberSchemaRecord, best: _Candidate, keys: List[String],
                 mut out: List[ResultArray]) raises:
    """best_params_ as scikit-learn's dict of the best candidate's VALUES, one field per key at the root (each value as
    given: `answer_value_fields`). Was: `params_grid` and `param_<key>` indices (lane w6-core). Once per read."""
    var starts = _starts(record)
    var nesting = ResultNesting()
    for q in range(len(keys)):  # small-loop(the grid's keys)
        var v = _value_index(record, starts, best, keys[q])
        if v >= 0:
            answer_value_fields(record.grid_values[v], keys[q], False, out, nesting)
    var extra = nesting.fields()
    for i in range(len(extra)):  # small-loop(the three nesting fields)
        out.append(extra[i].copy())


def meta_search_notices_keep(entry: MemberStatePtr) raises:
    """Lane design-choices (decision 1): the search's warnings rendered ONCE per fit into its record
    (`notice_categories` / `notice_texts`, MemberSchemaRecord), at the first notice read after the fit; every later
    read (the count, then each index) reads the kept texts. A state whose rendering is current pays one Int compare;
    a state never read pays nothing."""
    if entry[].record.notice_epoch == entry[].record.fit_epoch:
        return
    var found = _search_notices_render(entry)
    swap(entry[].record.notice_categories, found.categories)
    swap(entry[].record.notice_texts, found.texts)
    entry[].record.notice_epoch = entry[].record.fit_epoch


# `meta_search_notices` (the copy-out wrapper kept until WIRING W1) is removed by lane audit-late-a: the C entry reads
# the record's kept texts in place after `meta_search_notices_keep`.


def meta_search_tool_notices(entry: MemberStatePtr, mut texts: List[String], mut categories: List[Int]) raises:
    """THE CV TOOLS' warnings (core/msel_cv_entry.mojo: cross_val_score, cross_validate, cross_val_predict,
    validation_curve, learning_curve, permutation_test_score), appended to `texts` / `categories` for the tool's
    result: its carrier's units' notices and its FitFailedWarning, then each permuted target's (THE TARGETS, in
    target order), and no non-finite means warning, as the old door's PACK raised them for a tool (bindings/
    member_ensemble_boundary_door.mojo :6360-6389 at e8b04101e1^, `tool is not None`; audit deleted-api-audit: the
    tools minted their results with no notice, so scikit-learn's FitFailedWarning of cross_val_score(..., error_score=
    np.nan) with a failing fit, and every fit's own warning, were lost). Once per tool call, after its one fit."""
    var found = _search_notices_render(entry, True)
    for t in range(found.count()):  # small-loop(the carrier's warnings: a few)
        categories.append(found.categories[t])
        texts.append(found.texts[t].copy())


def _search_notices_render(entry: MemberStatePtr, tool: Bool = False) raises -> MemberNoticeTexts:
    """The warnings of a fitted search in its fit's order: RandomizedSearchCV's sampler warning (raised at the
    admission: `_sampler_warning`), then the PACK's (`_search_pack` :6353-6389): each unit's notices (a failed score:
    scikit-learn's "Scoring failed ..." UserWarning with the failure's own words, `msel_score_failed_words`; every
    other notice its core text, core/member_notice_text.mojo), then scikit-learn's FitFailedWarning when some fits
    failed under a numeric error_score (`msel_some_fits_failed_words`, MEMBER_NOTICE_CATEGORY_FIT_FAILED), then one
    UserWarning per scorer table whose means hold a non-finite value. With `tool` (a cv tool's carrier,
    `meta_search_tool_notices`): each permuted target's notices and FitFailedWarning after the base's, and no
    non-finite means warning (the old PACK's `tool is not None` branch). READ, not handed over (audit p3-e1c: they were
    taken at the first read, so the C protocol's second call, `mojolearn_estimator_notice` index i after index -1's
    count, found none), as `member_notices_render` reads every other state's: they stay until the next fit makes a
    new state. This replaces `member_notices_render` for a search state (RESULT WIRING LINES)."""
    ref record = entry[].record
    ref e = schema_estimator_ref(record.index)[]
    var settings = _Settings()
    _scorer_names(e, _value(e, record.keys, record.values, "scoring"), settings)
    var error_score = _value(e, record.keys, record.values, "error_score")
    if error_score.kind == SCHEMA_VALUE_FLOAT or error_score.kind == SCHEMA_VALUE_INT or error_score.kind == SCHEMA_VALUE_BOOL:
        settings.error_shown = _python_str(error_score)
        settings.error_fixed = schema_float_fixed(error_score.number, 6)
    var owners = List[Int]()
    var notices = List[List[Float64]]()
    meta_state_notices_read(entry[].state, owners, notices)
    var fit_failed = List[String]()
    var score_failed = List[String]()
    meta_state_search_failures_read(entry[].state, fit_failed, score_failed)
    var found = MemberNoticeTexts()
    # the search words copied ONCE (`_fitted`'s one copy, moved here; lane care-members: a second whole copy of every
    # table was made here, at every notice read: count, then each index)
    var fitted = _Fitted(List[Float64]())
    try:
        fitted = _fitted(entry)
    except:
        # a search that is not fitted answers what a fit that refused left: the sampler's warning, then its units' up to
        # the refusal (ensemble/ensemble_member.mojo `_refused_search`). One that was never fitted has none: every other
        # state answers 0 then, never a refusal (audit p3-e1c)
        var drawn = meta_state_refused_draw(entry[].state)
        if drawn >= 0:
            if e.name == "RandomizedSearchCV":
                _sampler_says(found, drawn, _value(e, record.keys, record.values, "n_iter"))
            elif e.name == "HalvingRandomSearchCV":
                # ('exhaust' counts from the schedule, which is the fitted state's: `_sampler_warning`)
                var asked = _value(e, record.keys, record.values, "n_candidates")
                if asked.kind == SCHEMA_VALUE_INT:
                    _sampler_says(found, drawn, asked)
            _units_into(found, notices, score_failed, settings)
        return found^
    _sampler_warning(found, e, record, fitted)
    for j in range(len(settings.spec_ignored)):  # small-loop(the make_scorers)
        if settings.spec_ignored[j].byte_length() > 0:
            found.add(MEMBER_NOTICE_CATEGORY_USER, settings.spec_ignored[j].copy())
    _units_into(found, notices, score_failed, settings)
    if len(fit_failed) > 0:
        # (lane deleted-api-audit: scikit-learn's FitFailedWarning, its own category; it was RUNTIME, its base class)
        found.add(MEMBER_NOTICE_CATEGORY_FIT_FAILED, msel_some_fits_failed_words(fitted.m() * fitted.folds(), fit_failed, settings.error_shown))
    if tool:
        # THE TARGETS (permutation_test_score's carrier; empty for every other tool): per permuted target, in order,
        # its units' notices then its FitFailedWarning over its own fits (the old PACK :6366-6380)
        var t_fits = List[Int]()
        var t_fit_failed = List[List[String]]()
        var t_score_failed = List[List[String]]()
        var t_notices = List[List[List[Float64]]]()
        var t_error = String("")
        meta_state_search_targets(entry[].state, t_fits, t_fit_failed, t_score_failed, t_notices, t_error)
        for t in range(len(t_fits)):  # driver-loop: over the permuted targets (permutation_test_score), in order
            if t < len(t_notices) and t < len(t_score_failed):
                _units_into(found, t_notices[t], t_score_failed[t], settings)
            if t < len(t_fit_failed) and len(t_fit_failed[t]) > 0:
                found.add(MEMBER_NOTICE_CATEGORY_FIT_FAILED,
                          msel_some_fits_failed_words(t_fits[t], t_fit_failed[t], settings.error_shown))
        return found^
    _nonfinite_into(found, fitted)
    return found^


def _units_into(mut found: MemberNoticeTexts, notices: List[List[Float64]], score_failed: List[String],
                settings: _Settings) raises:
    """Each unit's notices in order (moved whole from `_search_notices_render`, statements unchanged): a failed score
    is scikit-learn's "Scoring failed ..." UserWarning with the failure's own words; every other notice its core
    text."""
    for i in range(len(notices)):  # driver-loop: over the units' notices (a few warnings each)
        var plain = List[Float64]()
        var count = len(notices[i]) // MEMBER_NOTICE_WORDS
        for q in range(count):  # small-loop(a unit's notices)
            var code = Int(notices[i][MEMBER_NOTICE_WORDS * q])
            if code != MEMBER_NOTICE_SCORE_FAILED:
                for r in range(MEMBER_NOTICE_WORDS):  # small-loop(one notice's words)
                    plain.append(notices[i][MEMBER_NOTICE_WORDS * q + r])
                continue
            _plain_into(found, plain)
            var at = Int(notices[i][MEMBER_NOTICE_WORDS * q + 1])
            var details = score_failed[at].copy() if at >= 0 and at < len(score_failed) else String("")
            var shown = settings.error_fixed.copy() if settings.many else settings.error_shown.copy()
            found.add(MEMBER_NOTICE_CATEGORY_USER, msel_score_failed_words(shown, details))
        _plain_into(found, plain)


def _sampler_warning(mut found: MemberNoticeTexts, e: SchemaEstimator, record: MemberSchemaRecord, fitted: _Fitted):
    """RandomizedSearchCV's UserWarning when the grid has fewer combinations than n_iter (bindings/
    msel_candidates_door.mojo `msel_sampler_list` :133-137, raised at the admission, so before every fit notice):
    "The total space of parameters <N> is smaller than n_iter=<n_iter>. Running <N> iterations. For exhaustive
    searches, use GridSearchCV." The fit drew min(n_iter, N) = m candidates (META_BLOCK_SEARCH word 3), so the
    warning was due exactly when m < n_iter (then N = m). Audit p3-e1c: the C path was silent here (c_pending 6)."""
    if e.name == "HalvingRandomSearchCV":
        # lane w28-compose: its sampler count (n_candidates, or 'exhaust': max_resources_ // min_resources_, whose
        # min_resources_ 'exhaust' cannot then be) against the c candidates drawn (the halving tail)
        var ht = msel_halving_fitted_at(fitted.words)
        if ht < 0:
            return
        var given = _value(e, record.keys, record.values, "n_candidates")
        var asked = Int(given.integer) if given.kind == SCHEMA_VALUE_INT else (
            Int(fitted.words[ht + HALVING_MAX]) // max(Int(fitted.words[ht + HALVING_MIN]), 1))
        var drawn = Int(fitted.words[ht + HALVING_CANDIDATES])
        if drawn < asked:
            found.add(MEMBER_NOTICE_CATEGORY_USER, "The total space of parameters " + String(drawn)
                + " is smaller than n_iter=" + String(asked) + ". Running " + String(drawn) + " iterations. For "
                + "exhaustive searches, use GridSearchCV.")
        return
    if e.name != "RandomizedSearchCV":
        return
    _sampler_says(found, fitted.m(), _value(e, record.keys, record.values, "n_iter"))


def _sampler_says(mut found: MemberNoticeTexts, m: Int, n_iter: SchemaValue):
    """The sampler's warning when it drew `m` candidates, fewer than `n_iter` (an int)."""
    if m < Int(n_iter.integer):
        found.add(MEMBER_NOTICE_CATEGORY_USER, "The total space of parameters " + String(m) + " is smaller than n_iter="
            + _python_str(n_iter) + ". Running " + String(m) + " iterations. For exhaustive searches, use "
            + "GridSearchCV.")


def _plain_into(mut found: MemberNoticeTexts, mut plain: List[Float64]) raises:
    """The notices gathered so far, as their core texts, in order; `plain` emptied."""
    if len(plain) == 0:
        return
    var texts = member_notice_texts(plain)
    for t in range(texts.count()):  # small-loop(the texts of a unit's notices)
        found.add(texts.categories[t], texts.texts[t].copy())
    plain = List[Float64]()


def _nonfinite_into(mut found: MemberNoticeTexts, fitted: _Fitted):
    """`_nonfinite_warnings` (:6436-6455): per table in `_format_results` order (test, then train, per scorer) whose
    means hold a non-finite value, "One or more of the test (train) scores are non-finite: <means>" with the means
    printed as NumPy prints a float64 array (RESULT doubt: NumPy's array str is approximated by its elements'
    shortest repr, space separated)."""
    var m = fitted.m()
    var folds = fitted.folds()
    var train = fitted.train()
    var per = m * (2 * folds + 4) if train else m * (folds + 3)
    for j in range(fitted.tables()):  # small-loop(the scorers' tables)
        var at = META_SEARCH_HEAD + j * per + m * folds
        _nonfinite_one(found, fitted.words, at, m, String("test"))
        if train:
            _nonfinite_one(found, fitted.words, at + 3 * m + m * folds, m, String("train"))


def _nonfinite_one(mut found: MemberNoticeTexts, words: List[Float64], at: Int, m: Int, side: String):
    var finite = True
    for c in range(m):  # driver-loop: over the candidates' means
        var v = words[at + c]
        finite = finite and (v - v == 0.0)
    if finite:
        return
    var shown = String("[")
    for c in range(m):  # driver-loop: over the candidates' means (their printed values)
        if c > 0:
            shown += " "
        shown += schema_float_repr(words[at + c])
    shown += "]"
    found.add(MEMBER_NOTICE_CATEGORY_USER, "One or more of the " + side + " scores are non-finite: " + shown)
