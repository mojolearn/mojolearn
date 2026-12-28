# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE META MEMBER KIND (lane mf-meta3, 2026-11-23; core/member_abi.mojo,
MEMBER-ABI-V2.md): VotingClassifier, VotingRegressor, StackingClassifier and
StackingRegressor as MEMBERS of another meta-estimator, a search, a
calibration or an imputer, through the one member ABI. Family
`MEMBER_FAMILY_ENSEMBLE`, published by both x_trees images
(bindings/_mojolearn_x_trees.mojo, bindings/_mojolearn_x_trees_host.mojo)
beside their glue table. No Python: no Python object parameter, field, local
or import.

A META STATE OWNS A NESTED SET. Its nested members are ordinary native
members (any family, this one included since lane mf-meta3c: a nested META
state is one more member, admitted by the boundary's work-list), each
with its own typed `MemberPlan`. The plans cannot travel as Float64 words,
so the boundary's UNPACK (providers/python/member_ensemble_boundary_door.mojo)
MINTS them once per admission into the process-wide META PLAN STORE
(`meta_plan_mint`) and puts the handle in the META plan's words; the plan
entry is released by the capsule the admission keeps in the owner's pins
(bindings/meta_plan_capsule_pack.mojo), so it lives exactly as long as any
copy of the META plan can still make a state. `MEMBER_OP_NEW` COPIES the
nested plans into the new state: a state never reads the plan store again.

MEMBER_OP_NEW parameters (Float64 words, count `META_PARAM_COUNT`):
[0] kind (`META_VOTE_CLASSIFIER`, `META_VOTE_REGRESSOR`,
`META_STACK_CLASSIFIER`, `META_STACK_REGRESSOR`), [1] the plan store handle,
[2] soft voting (vote) / passthrough (stack), 1.0 or 0.0, [3] the stacking
cv fold count (0 for a vote), [4] the worker bound (the estimator's
`n_jobs`, 0: none), [5] META_PARAM_SERVING (a serving search plan: 1.0; else 0),
[6] .. [12] the price of its nested fits (core/member_fit_work.mojo
`MemberNestedWork`: for a split over several members; NEW reads none of them).

The plan entry holds, in member order: the nested plans (a stack's final
estimator LAST), the vote weights (one per voting member), the stack kinds
(`STACK_PREDICT` / `_PROBA` / `_DECISION`, one per stacked member) and each
nested KIND's capability mask (asked once by the admission).

FIT (`MEMBER_OP_FIT`, x float32 dense host rows x features, y one column:
int32 class codes 0 .. classes-1 for a classifier kind, float32 targets for
a regressor kind, optional float32 weights handed to every nested fit):
  * vote: the voting members as ONE native member set over the META's X
    (core/member_set_run.mojo `member_set_fit`: the GIL-free kinds on host
    workers), exactly the set VotingClassifier / VotingRegressor.fit makes
    (bindings/trees_public_meta_door.mojo `_voting_fit`);
  * stack (`_stacking_fit`, same steps, same order): the members on every
    row (one set); the width probe over the first rows
    (xtrees/trees_meta_vote_run.mojo `stack_place_run`, no meta block); the
    cv folds of `xt_device_folds` (stratified over the codes for a
    classifier, plain for a regressor) as waves of fold units (one set per
    wave, the train rows as each unit's row draw), each fold's test outputs
    placed by `stack_place_run`; passthrough X scattered after the members'
    columns; the meta features rounded to float32 and the final estimator
    fitted on them (a set of one). The fold states are released after their
    test outputs (scikit-learn keeps no fold estimator).
A fold whose train rows lack a class is fitted on the classes it holds,
re-coded (`_held_and_codes`), as is a Bagging unit's gathered draw. A
stratified fold of `xt_device_folds` never lacks one (each class has at
least `cv` rows, or the folds refuse).

PREDICT / PREDICT_PROBA / DECISION: the meta-estimator's own predict RUNs
(xtrees/trees_meta_vote_run.mojo, one body per operation): `vote_codes_run`
(int32 codes), `vote_soft_run` (float64 probabilities, soft only),
`vote_regress_run` (float64 predictions); stacking `stack_place_run` over
the members, passthrough, float32 meta features, then ONE call of the final
member, whose output (its own width and element type) is the META's. A
nested member that refuses raises its own words.

OUTPUTS: predict one column (int32 codes for the voting classifier,
float64 for the voting regressor, the final member's type for a stack);
predict_proba `classes` columns (float64 for a vote; the final's for a
stack); decision (stack only) the final's. Without a state the plan entry's
final plan is asked (`member_outputs` / `member_output_dtype`).

FITTED-STATE BLOCKS: `META_BLOCK_NESTED` (64), int64 1 x members: the nested
state handles in member order (the final last), owned by this state;
`META_BLOCK_WIDTHS` (65), int64 1 x stacked members: each member's meta
feature columns; `MEMBER_BLOCK_SCALARS` (4), float64 [features, classes]
(export only). EXPORT hands out views; IMPORT takes the handles over (the
state frees them) and `MEMBER_IMPORT_DONE` reads `call.classes`.
`MEMBER_EXPORT_OWN` is forwarded to every nested state (`member_own`).
The boundary's PACK reads the nested plans of a state with
`meta_state_plans` and its nested fit notices with `meta_state_notices`
(direct reads of this process-wide store: the ABI has no word for a plan).

KIND-EXACT BITS: `MEMBER_GIL_FREE` when every nested kind has it,
`MEMBER_GIL_DOOR` when every nested kind has one of the two (the nested
turns then run on the calling thread, as `member_set_fit` runs them);
`MEMBER_CAN_SAMPLE_WEIGHT` when every nested kind has it;
`MEMBER_BORROWS_FIT` always (the nested states read the META's X by view).
No `MEMBER_CAN_TEST_ROWS`: a caller that sends no MEMBER_X_UNTESTED proves X
finite (a member set never sends it). With MEMBER_X_UNTESTED (wave 4h, THE
NESTED FINITE PROOF, `_prove_nested_finite`) FIT proves X once, and with
MEMBER_Y_UNTESTED (wave 4i) a float y once, when a nested kind does not test
its rows, refusing with `META_NONFINITE` and that nested member's index
(`meta_nonfinite_member`). Each flag covers its own block only.

THE LIFETIME RULE: a state owns its nested states, the stack's float32 meta
features (the final member's fit buffer) and the folds' row numbers until
its FREE. Parallel: the nested sets run their GIL-free members on host
workers; the fold waves hold at most one gathered train block per worker.

THE UNIT KINDS (lane mf-meta3b, 2026-11-23): OneVsRestClassifier
(`META_OVR`), CalibratedClassifierCV (`META_CALIBRATED`), BaggingClassifier
and BaggingRegressor (`META_BAG_CLASSIFIER` / `_REGRESSOR`). Their plan
entry holds ONE nested plan, the base estimator; a fit makes as many units
of it as the door's fit makes clones (`_expand`), each unit its own nested
state, fitted as one member set. The kind's settings are the entry's
`words` (`META_OVR_*`, `META_CAL_*`, `META_BAG_*`), read by the boundary's
UNPACK as the door's fit reads them:
  * OneVsRest (`_ovr_fit`): k == 2 one unit on the codes, else k units on
    the class indicators (`xt_indicator_codes`), two classes each. predict:
    k == 2 the unit's codes, else `ovr_assemble_run` over each unit's
    decision column (the base has decision_function) or the probability
    column of code 1; predict_proba: k == 2 `xt_binary_proba` of the unit's
    code-1 probabilities, else `ovr_assemble_run` (finish 1).
  * CalibratedClassifierCV (`_cal_native`, an int cv: the stratified folds
    of `xt_device_folds`): one unit per fold over its train rows (plus one
    over every row for ensemble=False), the whole fit as
    xtrees/trees_calibrated_fit_run.mojo `calibrated_fit_run`; the kept
    pairs (each fold's unit, or only the full unit for ensemble=False) with
    their held classes and calibrators. predict_proba / predict:
    `calibrated_proba_run` over the pairs, by the door's pair words
    (`calibrated_pair_words`: the code-1 column for two classes, THE
    PLACEMENT RULE `cal_fold_place` for a pair that lacks a class), then the
    row argmax for predict.
  * Bagging (`_bagging_fit_bags`, the per-member route): unit k draws its
    rows (core/bag_draws.mojo `bag_draw_units`, stream 2k) and features (stream 2k + 1) and
    holds the seed `_sub_seed(seed, k)` in its seed words
    (xtrees/trees_ada_fit_run.mojo `ADA_MEMBER_SEED_WORD`, the RF and ET
    layouts' `random_state` slot); a weighted fit draws its rows with
    probability w / sum(w) (core/bag_draws.mojo). A unit whose kind takes
    sample_weight is fitted on every row and the whole y with the draw's
    counts as its weights (times the tree's class_weight rows over y), so
    it holds every class (scikit-learn 1.9.1 _bagging.py:164-172); a unit
    whose kind takes none is fitted on its gathered draw. oob_score: each unit's out-of-bag rows (`xt_unseen_rows`) and
    `bag_oob_run`, then `bag_oob_classifier_finish` / `bag_oob_r2_run`.
    predict / predict_proba: `bag_predict_run` over each unit's feature
    subset of X, then the row argmax for a classifier's predict; X staged
    ONCE in the base's forest image when two or more units read it whole on
    a device route (`_stage_units`, lane mf-meta3c: the door's
    `_staged_input`, no upload per unit).
    THE BATCHED ROUTE (lane mf-meta3c; `_bagging_batched_ok` /
    `_bagging_fit_batched`, a measured winner kept as it is): a
    configuration whose fit may take it is admitted with the forest the
    door builds from the decision-tree base as the entry's SECOND plan
    (`META_BAG_BATCHED`). Each fit decides as the door decides (no weights,
    every feature, bootstrap or every row) and then fits that ONE forest
    (`_fit_bag_batched`: max_samples n_rows / n when bootstrap, the image's
    bin count for a regressor base left at n_bins=None); predict /
    predict_proba widen its float32 output (`_predict_batched`). PACK
    writes `_batched` = (forest, base); IMPORT takes the one forest state
    and `META_BLOCK_BATCHED`.
A unit kind keeps each kept unit's draws and re-coded targets until FREE,
and every unit fitted on a drawn block owns its rows (`member_own`) before
the set's gathered blocks go.

THE ADABOOST KIND (lane mf-ada4, 2026-11-23): AdaBoostClassifier (SAMME,
`META_ADA_CLASSIFIER`) and AdaBoostRegressor (AdaBoost.R2,
`META_ADA_REGRESSOR`), a unit kind whose units are the kept rounds. The plan
entry holds ONE nested plan, the base's forest member (Tree, Forest or
ExtraTrees family; admitted by the boundary from the base's first round
clone, with the caller's target checks, as the door's `_ada_member_admit`),
and the settings words `META_ADA_*`. FIT (`_fit_ada`) is the door's
`ada_fit` RUN whole (xtrees/trees_ada_fit_run.mojo `ada_fit_run`), its
configuration decoded from the base plan's words (`_ada_config`, the words
the forest member decodes for its own fit), from the uniform starting
weights of sample_weight=None:
  * the SESSION ROUNDS (`META_ADA_NATIVE`: a best-splitter DecisionTree
    base, squared error for the regressor; the door's `_ada_native`): the
    data session opened on the base's forest entry over the classifier's
    column-major X or the regressor's X (THE STATE OWNS IT from the open: it
    is closed when the rounds are imported, by FREE and by the next fit),
    the device rounds (XF_CAP_ADA) or the host rounds; each kept round's
    export imported into a NEW state of the base's tree member
    (`_ada_import_round`), its export handle released;
  * the MEMBER ROUNDS (every other tree base; the door's `_ada_members`):
    each round a new state of the base's member, kept as it is; X staged
    once in its image on a device route.
The rounds' fit notices travel to the PACK (nested member 0). Sample
weights (lane mf-split4b): the caller's float32 weights are the words the
door's `_normalized_weights` reads (`admit_weights` makes float32 words),
normalized here as there (`x_trees_exact_sum` into float64, its refusals);
the kind carries MEMBER_CAN_SAMPLE_WEIGHT. PREDICT / PREDICT_PROBA / DECISION: each round's member
predict (in parallel over the rounds on the host column; X staged once on a
device route), then `ada_classifier_run` (ADA_CODES / ADA_PROBA /
ADA_DECISION) or `ada_regressor_run` (float32, the door's dtype), the
door's predict RUNs. EXPORT: `META_BLOCK_NESTED` (the round states) and
`META_BLOCK_ADA` (the weights and errors); IMPORT the same two.

THE RFE KIND (lane mf-meta5, 2026-11-23): RFE (`META_RFE_CLASSIFIER` /
`META_RFE_REGRESSOR`, one mark (39, 14); the admission picks the kind from its
estimator). The plan entry holds ONE nested plan, the estimator's leaf member
with the importance word the rounds read (providers/python/member_rfe_boundary_door.mojo
`rfe_base_admit`, the admission RFE's own door runs), its settings words
`META_RFE_*`, the x_prep image of the rounds' programs and the words a first
round raises (`meta_plan_rfe`). FIT (`_fit_rfe`) is RFE's RUN whole
(bindings/prep_select_run.mojo `rfe_fit_run`, THE ONE BODY the door runs too):
the rounds' member fits and programs, then the final estimator, the state's one
nested member (it owns its rows); sample weights ride every fit (RFE.fit's
`sample_weight`). PREDICT / PREDICT_PROBA / DECISION / SCORE: the kept columns
of X gathered, then the final estimator's own call; TRANSFORM writes the
gathered block. EXPORT `META_BLOCK_NESTED` (the final estimator) and
`META_BLOCK_RFE` (support, ranking, kept columns); IMPORT the same two. A
DOTTED importance_getter (lane mf-del5b): the one nested plan is a META
estimator's (a search, an RFE, a stack: admitted by the boundary's work-list),
`META_RFE_BLOCK` is `META_BLOCK_FORWARD` and the entry carries the forwarded
path's hops (`meta_plan_rfe`), which `_fit_rfe` hands to the rounds' plan.

STACKING, lane mf-meta3b: a user's cv INDEX LIST is read by the UNPACK into
the entry's typed folds (`fold_train` / `fold_test`, int32 row numbers) and
checked against the fit's rows as the door's `_splits` checks them; a fold
whose train rows lack a class is fitted on its own classes, re-coded, and
placed by `stack_place_run`'s lacking-class rule. A classifier stacked with
stack_method='predict' writes its predicted codes as float32 meta features
(`_label_block`: the label scikit-learn's encoded fit predicts).
"""
from std.math import isnan, log
from std.memory import bitcast, unsafe_memcpy, unsafe_memset_zero
from std.sys.info import size_of
from core.native_unit_os_threads_run import native_unit_cores
from core.fit_loop_clock import fit_loop_start, fit_loop_stop
from core.seed_u64 import seed_of_word
from core.host_parallel import host_parallelize
from core.checked_indices import checked_indices  # w463a: the imported held class codes, once per import
from core.member_convert import member_convert, member_convert_columns  # a hard vote's transform codes as float32 (lane care-members)
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from ensemble.ensemble_meta_run import meta_f64_zero
from checks.numerics import GLOBAL_NUMERIC_MODE, identical_mul64
from core.device_route import DEVICE_CPU
from core.entry_table import EntryRef, entry_ref_unresolved, entry_ref_gil_free
from ensemble.forest_calls import (
    xf_stage_input, xf_unstage_input, xf_dt_default_bins, xf_caps, xf_session_open, xf_session_close,
    xf_export_sizes, xf_export_into, xf_export_release,
)
from ensemble.forest_fit_request import XF_CAP_SESSION, XF_CAP_ADA
from core.arena_prog_run import MetricRoute
from x_prep.prep_classify_prog_run import ClsRunPlan
# lane seams (2026-12-10): RFE's types from the prep leaf, its counts and final plan from core, its RUN through the
# prep stack's seam (rule b: was x_prep/prep_select_run.mojo)
from x_prep.rfe_fit_words import RfeFitPlan, RfeFitResult
# lane w550-a2: the selectors on RFE's body (their mode words; a leaf of the prep stack, as RfeFitPlan)
from x_prep.rfe_fit_words import RFE_MODE_RFE, RFE_MODE_FROM_MODEL, RFE_MODE_CV, RFE_MODE_SEQUENTIAL
from x_prep.rfe_fit_words import RfeStepScore  # lane w550-a2a: RFECV's step score handed to RFE's body
from core.rfe_source import rfe_select_count, rfe_step_count, rfe_final_plan
from x_prep.seam_select_run import seam_rfe_fit_run
from model_selection.msel_search_run import MselSearchPlan, MselSearchResult, msel_search_run, MselOtherTier, msel_search_run_targets
from model_selection.msel_search_run import SEARCH_SCORE_MEMBER  # lane parity-large-c (G17): `_search_scored`
from model_selection.msel_search_run import msel_int_fold_rows  # lane w550-a2a: RFECV's int cv folds, the RUN's body
# lane w550-a2: RFECV's cv_results_ means and deviations by the search's own bodies
from model_selection.msel_search_stats_run import msel_row_means, msel_row_stds
# the seed of every fit and of every nested fit (core/seed_fit_words.mojo)
from core.seed_fit_words import (
    SeedFitWords, SeedSpec, SeedSource, seed_unit_words, seed_keys_given, seed_derived, SEED_QUERY_TOP,
    seed_search_words, seed_stream_at,  # a search fitted as one fit of another; `meta_plan_seed_below`
)
# lane w28-compose: HalvingGridSearchCV / HalvingRandomSearchCV, iterations of the one search RUN
from model_selection.msel_halving_run import (
    msel_halving_ask_at, msel_halving_ask_length, msel_halving_run, msel_halving_fitted_at, msel_halving_slot,
    msel_halving_asks_labels,
)
from core.msel_scorer_words import MselScorerOptions, msel_scorer_group_read, msel_multi_output_type  # lane seams
from core.admitted_refusals import admitted_entry_nonfinite, META_NONFINITE, meta_nonfinite_member
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_call_of, member_free, member_own, member_new,
    member_pins_offered,
    member_call_staged, member_call_options,  # lane nested-meta: a nested estimator's call-stage option words
    MEMBER_CW_FORM_OPTION, MEMBER_CW_FORM_GIVEN,  # lane nested-meta P3 b: a nested class_weight dict's table form
    member_block_view, member_outputs, member_output_dtype, member_outputs_of,
    MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_DTYPE_UNSAID, MEMBER_U8, MEMBER_FAMILY_QUERY,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_PREDICT_PROBA, MEMBER_OP_DECISION, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT,
    MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_PREDICT_PROBA, MEMBER_CAN_DECISION, MEMBER_CAN_EXPORT,
    MEMBER_CAN_IMPORT, MEMBER_CAN_CLASSIFIER, MEMBER_CAN_SAMPLE_WEIGHT, MEMBER_CAN_TEST_ROWS,
    MEMBER_BORROWS_FIT, MEMBER_GIL_FREE, MEMBER_GIL_DOOR, MEMBER_CAN_SCORE, MEMBER_CAN_MULTI_OUTPUT, MEMBER_OP_SCORE,
    MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_BY_INDEX, MEMBER_EXPORT_OWN, MEMBER_IMPORT_DONE,
    MEMBER_BLOCK_NOTICES, MEMBER_CAN_NOTICES, MEMBER_CAN_SCOPE, MEMBER_SCOPE_NONE, MEMBER_CAN_TRANSFORM, MEMBER_OP_TRANSFORM, MEMBER_FIT_OPTIONS,
    MEMBER_READS_Y_GIVEN, MEMBER_HOME_HOST, MEMBER_CAN_STEPS, MEMBER_CAN_ROW_INDEX, MEMBER_X_UNTESTED,
    MEMBER_Y_UNTESTED, MEMBER_Y_COLUMNS, member_publish, member_call_from_spans, member_unsupported,
    MEMBER_BLOCK_FEATURE_IMPORTANCES,  # a batched Bagging's estimators_ assignment (`_set_bag_batched`)
)
# w520-s2: OneVsRestClassifier / MultiOutput*.partial_fit (`_partial_fit_units`)
from core.member_abi import MEMBER_OP_PARTIAL_FIT, MEMBER_CAN_PARTIAL_FIT
from core.member_families import (
    MEMBER_FAMILY_ENSEMBLE, MEMBER_FAMILY_GP, MEMBER_FAMILY_TREE, MEMBER_FAMILY_FOREST, MEMBER_FAMILY_EXTRA_TREES,
    MEMBER_FAMILY_XNEIGHBORS,
)
from core.member_families import MEMBER_FAMILY_GBDT  # old-python-core r2 F13: RFE's y words per base
from core.member_abi import MEMBER_IGNORES_Y
from core.member_abi import MEMBER_ROWS_TOGETHER
from core.member_abi import MEMBER_DEVICE_X_PREDICT, MEMBER_DEVICE_X_TRANSFORM  # THE DEVICE HAND-OFF (`_handed_bits`)
from core.member_device_io import (
    MemberHanded, MemberHandoff, member_handoff_columns, member_handoff_input, member_handoff_new, member_handoff_route,
    member_handoff_routes_match, member_handoff_write_view, member_handoffs_free, member_identity_columns,
    member_word_view, member_x_word,
)
from core.member_abi import MEMBER_COLS_ZERO_WIDTH  # a selector that kept no column: an (n, 0) output
from core.member_abi import MEMBER_PROBA_F32_EXACT  # a member asked for its float32 probabilities (`_nested_outputs`)
from core.member_chain import member_step_dtype, member_step_notices  # ONE BODY: a nested member's answer's type; its fit notices, kept in fit order
from core.host_finite_scan import host_all_finite_f32
from ensemble.member_unit_classes import member_unit_recode_rows
from core.array_helpers_impl import class_ratio_f64
from core.class_weight_plan import ClassWeightInputs, class_weight_rows_plan
from core.member_plan_cw import member_plan_cw_codes  # lane nested-meta P3 b (the Bagging / AdaBoost tail)
from core.member_plan_cw import (  # nested-meta AUDIT C / H: the per-fit tables, one body in core
    member_plan_cw_dict, member_plan_cw_table, member_plan_cw_narrow,
)
# lane w708c: the label 1 of a nested RidgeClassifierCV's `scoring`
from core.member_class_weight import member_cw_subset  # audit w974a: a nested search's candidates (`_fit_search_body`)
from core.member_label_one import member_plan_label_one, member_plan_label_one_set, member_plan_label_one_narrow
from core.member_label_one import member_label_words_read, member_label_words_same
from ensemble.bag_draws import BagWeights, bag_weights, bag_rows_count, bag_draw_units, bag_counts_units
from core.label_weights_native_api import (
    LabelWeightsDriver, LabelWeightsRequest, LABEL_WEIGHTS_COUNTS, LABEL_WEIGHTS_ROWS,
)
from core.label_weights_native import label_weights_native_v1
from ensemble.forest_class_weight import forest_class_rows
from core.member_notices import member_notice_add, MEMBER_NOTICE_SPLIT_LEAST, MEMBER_NOTICE_BAG_NO_BOOTSTRAP, MEMBER_NOTICE_FOLD_LACKING
from core.member_notices import MEMBER_NOTICE_SELF_NO_UNLABELED, MEMBER_NOTICE_SELF_K_BEST  # audit w550-a7a
from core.member_notices import MEMBER_LACKING_STRATIFY  # audit w550-a7a: a chain's fold lacking a class
from model_selection.msel_split_spec_run import (
    MselSplitSpec, MselGroupCodes, MselSides, MSEL_SPEC_NONE, MSEL_SPEC_LOO, MSEL_SPEC_STRATIFIED_SHUFFLE, msel_spec_sides, msel_sides_i32,
    msel_group_codes_run, msel_spec_has_n_splits, msel_spec_sides_targets, msel_spec_stratified,
    msel_joined_row_codes,
)
# lane w32-meta (THE NESTED CV SPLITTER): the entry's owned splitter specs, released and copied with it
from model_selection.msel_split_spec_run import msel_spec_mint, msel_spec_copy, msel_spec_release
from core.native_archive_scalar_text import archive_float_text
from core.member_set_run import (
    MemberSetRun, member_set_fit, member_set_fit_at, member_set_run_release, member_set_first_failure,
    MEMBER_SET_WORKER, MEMBER_SET_TURN_RELEASED, MEMBER_SET_TURN_HELD, MemberGilHooks, member_set_fit_hooked,
    member_set_run_workers,  # lane w550-a2a: RFECV's folds take the member set's worker rule
)
from core.member_fit_work import member_fit_work, member_answer_work, member_work_times  # what a split over fits states
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock, shared_slot_wait_lock
from core.member_store import MemberStore
from xtrees.trees_entry_table import TreesEntryKey
from xtrees.glue_calls import (
    xt_ref, xt_device_folds, gather_view_f32, xt_scatter, xt_indicator_codes, xt_binary_proba, xt_argmax_rows,
    xt_unseen_rows, xt_transpose_f32, xt_exact_sum, xt_iota_i32,
    xt_forest_log_proba,  # lane w973: a chain's logged column
    xt_gather_i32, xt_accumulate_onehot, xt_scale_to_f32,  # lane w22-meta: THE VOTE OF A MEMBER WITHOUT predict_proba
    xt_ovo_vote, xt_ecoc_nearest, xt_threshold_codes,  # audit w550-a7a: THE MORE KINDS' per-row stages
)
from xtrees.trees_meta_ridge_run import RidgeMultiFit, ridge_multi_fit_run
from core.arena_cache_run import arena_scope_store_hold, arena_cache_unhold, arena_store_take_rows, arena_cache_free
from core.arena_cache_run import arena_scope_new, arena_scope_close, arena_scope_finalize
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
# lane untangle3 (O2 of untangle2-meta): the AdaBoost plan's words and structs from their leaf; the RUN (the rounds'
# loop, the forest member's run) once per AdaBoost fit through its seam, compiled in the trees unit
from xtrees.trees_ada_plan import (
    ADA_MEMBER_SEED_WORD, AdaFitPlan, AdaFitResult, ada_release_handles, ada_release_members,
    ada_target_extreme,
)
from xtrees.seam_ada_fit import seam_ada_fit_run
from xtrees.trees_forest_run import forest_export_counts
# lane untangle3: the forest member's head and slot-count words from their homes (core / the forest member's words
# leaf), not the forest member's run
from core.member_admit_words import FM_HEAD
from ensemble.forest_member_flags import FM_WORD_SLOTS, FM_FLAG_TREE_IMPORTANCE, FM_BLOCK_TREE_IMPORTANCES
from ensemble.forest_member_flags import FM_BLOCK_NODE_COUNTS
from ensemble.forest_member_flags import FM_RF_SLOT_WARM  # lane w1001: THE WARM BAG's one forest
from core.member_notice_code_warm_start import MEMBER_NOTICE_WARM_NO_TREES
from ensemble.forest_importance_body import forest_importances_from_gains
from core.log_words import log_words32_wide, log_words64  # the log of a probability block (lane w904)
from ensemble.forest_config_run import (
    FOREST_RF_SLOT_BINS, FOREST_RF_SLOT_MAX_SAMPLES, ForestConfig, forest_target_need, forest_target_check,
    FOREST_TARGET_ANY, FOREST_TARGET_POISSON,
)
from xtrees.trees_public_inputs_run import TREES_NONFINITE
from xtrees.trees_boost_run import _sub_seed, boost_count_check, boost_weight_flags_check
from xtrees.trees_calibrated_fit_run import (
    CalFitPlan, CalFitOut, calibrated_fit_run, cal_fold_place, cal_cv_check, CAL_ALL_ANSWERED, CAL_FIT_FAILED,
)
from xtrees.trees_meta_run import meta_binary_column_check
# Lane ENS2 (wave 6): THE ITERATIVEIMPUTER KIND's boxes and RUN. Lane seams (2026-12-10): reached through the prep
# stack's seam (the run and its boxes stay x_prep's), the box word from core (rule b: was x_prep/meta_iterimp_run.mojo)
from x_prep.seam_iterimp_run import seam_meta_iterimp_run
from core.meta_iterimp_words import META_ITERIMP_BOX
from core.meta_iterimp_words import IterImpHeldStep  # audit layer-ens: moved from x_prep/iterimp_run.mojo (rule b)
from xtrees.trees_meta_vote_run import (
    VoteMember, VoteRows, vote_codes_run, vote_soft_run, vote_regress_run, vote_transform_run, stack_place_run,
    member_f32_block,
    ovr_assemble_run, bag_predict_run, bag_oob_run, bag_oob_classifier_finish, bag_oob_r2_run,
    calibrated_proba_run, CalPair, CalFit, ada_classifier_run, ada_regressor_run, ADA_DECISION, ADA_PROBA, ADA_CODES,
    VOTE_ALL_ANSWERED, STACK_PREDICT, STACK_PROBA, STACK_DECISION, vote_rows_point, vote_rows_call,
    vote_codes_into,  # ONE BODY: a nested member's class codes (`_codes_into`)
    vote_member_raise,
    multioutput_codes_run,  # lane w22-meta: a Bagging member's codes (THE VOTE OF A MEMBER WITHOUT predict_proba)
)
# lane w24-audit: THE BATCHED ROUTE's `estimators_samples_`, the forest's own row draw (`_bag_samples_view`)
from ensemble.host.rf_oracle import host_sampled_rows, host_weight_qcdf, n_sampled_rows_host

# lane split-seams-a: the ENSEMBLE kinds and NEW words (META_VOTE_CLASSIFIER .. META_EXPORT_RELEASE) and
# `MetaStateView` moved unchanged to core/meta_words.mojo (the shared code names them without this member)
from core.meta_words import (
    META_VOTE_CLASSIFIER, META_VOTE_REGRESSOR, META_STACK_CLASSIFIER, META_STACK_REGRESSOR, META_OVR, META_CALIBRATED,
    META_BAG_CLASSIFIER, META_BAG_REGRESSOR, META_ADA_CLASSIFIER, META_ADA_REGRESSOR, META_SEARCH_CLASSIFIER,
    META_SEARCH_REGRESSOR, META_MULTI_CLASSIFIER, META_MULTI_REGRESSOR, META_RFE_CLASSIFIER, META_RFE_REGRESSOR,
    META_KIND_LAST, META_ITERIMP, META_PARAM_COUNT, META_PARAM_SERVING, META_BLOCK_NESTED, META_EXPORT_RELEASE,
    MetaStateView,
)
# lane w25-pipeline: THE PIPELINE KIND (its body: ensemble/meta_pipeline_run.mojo; this member holds its state)
from core.meta_words import META_PIPE_CLASSIFIER, META_PIPE_REGRESSOR, META_UNION, META_COLUMNS, META_TTR
# lane w550-a7: THE MORE KINDS (their bodies: ensemble/meta_more_run.mojo; this member holds their state)
from core.meta_words import (
    META_OVO, META_ECOC, META_CHAIN_CLASSIFIER, META_CHAIN_REGRESSOR, META_SELF_TRAINING, META_FIXED_THRESHOLD,
    META_TUNED_THRESHOLD, META_FROZEN, meta_more_kind,
)
from core.meta_words import meta_admit_handle  # lane w708c: `_label_one_plans`
from core.nan_canon import nan_f64  # lane w708c: `meta_state_label_one`
from ensemble.meta_more_run import (
    more_words_ok, ovo_pairs, ecoc_code_book,
    chain_order_valid, chain_random_order, chain_columns_copy, chain_column_put,
    linspace, isclose, tuned_objective, chain_rows_place, chain_target_put, column_words,
    OVO_DECISION, OVO_PAIRWISE,
    ECOC_CODE_SIZE, ECOC_SEED, ECOC_DECISION, CHAIN_ORDER_KIND, CHAIN_SEED, CHAIN_CV, CHAIN_METHOD,
    CHAIN_ORDER_COUNT, CHAIN_HEAD, CHAIN_ORDER_RANDOM, CHAIN_ORDER_GIVEN, CHAIN_BY_PREDICT, CHAIN_BY_PROBA,
    CHAIN_BY_LOG_PROBA, CHAIN_BY_DECISION, SELF_THRESHOLD, SELF_CRITERION, SELF_K_BEST, SELF_MAX_ITER, FIX_AUTO,
    FIX_THRESHOLD, FIX_POS_GIVEN, FIX_RESPONSE, TUN_SCORER, TUN_RESPONSE, TUN_THRESHOLDS, TUN_REFIT, TUN_STORE,
    TUN_POSITIVE, TUN_GIVEN, TUN_HEAD, MORE_RESPONSE_DECISION, SELF_DONE_MAX_ITER, SELF_DONE_NO_CHANGE,
    SELF_DONE_ALL_LABELED,
)
from ensemble.meta_more_run import CHAIN_CV_PREFIT, TUN_CV_KIND, TUN_CV_PREFIT  # audit w550-a7a: cv='prefit'
from ensemble.meta_more_run import CHAIN_CV_FOLDS, TUN_CV_FOLDS  # lane w983: a user's index list (`meta_state_cv_folds`)
from core.meta_words import META_BLOCK_ADOPT  # audit w550-a7a: THE ADOPTION (FrozenEstimator, every prefit form)
# lane w931: the prefit forms (SelectFromModel, Stacking, a calibrated FrozenEstimator)
from core.meta_words import META_BLOCK_PREFIT_LABELS, META_SELECT_UNFITTED, MetaAdmitFit
from core.member_labels_types import MEMBER_LABELS_TEXT
from core.state_copy_words import state_copy_refusal  # audit w934a: a refused copy of a given estimator, in the user's words
# lane w931a: the read of a fitted estimator's importances and SelectFromModel's rule, one body with RFE's rounds
from core.rfe_source import RFE_COMPUTED_BAYES_SIGMA, rfe_block_of
from core.select_model_rule import SELECT_THRESHOLD_FITTED_L1, fitted_importances, fitted_l1_ratio, select_support
from xtrees.trees_calibrated_fit_run import calibrated_fit_scores_run
from core.member_labels import member_labels_encode_columns  # lane w550-a7: ClassifierChain's outputs' labels
from core.member_labels_types import MemberLabels
from core.msel_scorer_words import msel_scorer_row  # lane w550-a7: TunedThresholdClassifierCV's label scorer
from core.seam_scorer import seam_msel_scorer_value
from model_selection.msel_route_entries import meta_route_entries
from model_selection.msel_helpers_calls import (  # lane w973: the row steps of the fits below
    msel_place_i32, msel_rows_where_i32, msel_self_round, msel_f64_column, msel_place_w64, msel_pair_rows, msel_rows_equal,
    msel_class_counts_i32,
)
from core.seam_metrics import seam_score_accuracy, seam_score_accuracy_weighted  # lane w973: `_rows_right`, staged_score
from core.seam_metrics import seam_score_r2_weighted  # lane w550-a7: RegressorChain.score (TTR's one R^2 body)
from x_prep.seam_prep import seam_metrics_r2_host, seam_metrics_r2_device  # lane w720: `_scorer_take`
from ensemble.meta_ttr_run import (
    TtrFit, ttr_fit, ttr_fit_check, ttr_predict, ttr_score, ttr_mask, ttr_outputs, ttr_words_ok,
)
from ensemble.meta_union_run import (
    union_parse, union_columns, union_mask, union_words_ok, union_transform, union_outputs_fitted, union_outputs_plan,
    union_fit_check, union_sparse_decided, UNION_SEL_ALL,
    union_output_bounds,  # lane w520-s5: ColumnTransformer.output_indices_ (`meta_columns_output_bounds`)
    UNION_DROP, _gather_columns,  # lane w938a: an entry's block of a table with columns of texts (`_fit_entry_texts`)
)
from core.admission_table import TableColumns, table_select, table_columns_numbers  # lane w938a
from core.member_abi import MEMBER_X_TEXTS, member_fit_own  # lane w938a
from core.member_abi import (
    MEMBER_OP_INVERSE_TRANSFORM, MEMBER_OP_SCORE_SAMPLES, MEMBER_CAN_INVERSE_TRANSFORM, MEMBER_CAN_SCORE_SAMPLES,
)
from ensemble.meta_pipeline_run import (
    PipeFit, PipeNodes, pipe_nodes, pipe_fit, pipe_fit_check, pipe_call, pipe_inverse, pipe_outputs_fitted,
    pipe_outputs_plan, pipe_words_ok, meta_score_composed,
    meta_log_in_place,  # lane w520-s5: the search kind's predict_log_proba (`_forward_best`)
    meta_log_proba_own,  # lane w695b: the final estimator's own predict_log_proba (`_forward_best`, `_call_rfe`)
)
from core.meta_words import meta_carrier_renews  # lane w24-audit: `meta_plan_nested_carriers`
from core.meta_words import META_PARAM_KIND_RENEW, META_PARAM_RENEW_ALONE  # lane w965a: `_unit_keeps_classes`
from core.meta_words import (  # lane w973: the label -1 as "no label" (`_chain_semi`, `_cal_semi_codes`)
    meta_unlabelled_class, meta_labels_without, meta_unlabelled_kept, meta_unlabelled_places, meta_semi_binary_refusal,
    meta_kept_tell, meta_kept_untell, meta_told_given, meta_kept_narrow,  # lane w974: where -1 stands in one fit
    meta_told_places,  # lane w983: the same, for several outputs of y
    meta_values_asked, meta_values_tell, meta_values_narrow,  # lane w983: the numbers the classes stand for
    MetaStepWeights, meta_steps_tell, meta_searches,  # lane w1001: the row weights of a Pipeline's steps
    meta_held_tell, meta_kept_place,  # audit w974a: the classes of one fit among its admission's
)
from model_selection.msel_search_run import msel_keeps_classes, msel_fold_classes  # `_unit_keeps_classes`, `_cal_tells`
# lane fault-arms (2026-12-09; property row 26): Bagging's estimators_ setter (`_set_bag_estimators`) reads the given
# handles' states and copies each fitted state into its unit by the one walk
from core.member_state_entry import member_state_find
from core.member_state_entry import member_state_find_held  # lane w931: THE ADOPTION reads a held caller's state too
# lane meta-cross (wave 6): THE NESTED META OF THE OTHER LIBRARY (MetaPlanSlot `library` / `foreign`)
from core.member_state_entry import MEMBER_STATE_LIBRARY
from core.column_forward import column_forward_clone, column_forward_free
# lane w49-compile-fix: the copy a member body calls (a state that owns states through the late-bound walk entry; the
# direct walk here put `ensemble_member_v2`'s own address inside its instantiation: core/meta_fitted_copy.mojo note)
from core.meta_fitted_copy_late import meta_fitted_copy_late  # a leaf: the trees library compiles no model file archive
from core.member_schema_types import SCHEMA_DTYPE_TEXT  # lane w971a: a transduction of texts
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_ESTIMATOR_LIST
#: lane fault-arms (2026-12-09): the PREDICT query of BaggingClassifier / BaggingRegressor.set_estimators (schema
#: python_property_setter "estimators_"; core/member_host_door.mojo `member_host_admit_call` hands it under
#: MEMBER_FAMILY_QUERY with the estimator list in call.values). No other META query uses this number.
comptime META_QUERY_SET_ESTIMATORS = 40
#: predict_log_proba of BaggingClassifier and AdaBoostClassifier (lane w520-s4; core/schema/ensemble_boost.json "query": 42): a
#: PREDICT_PROBA with MEMBER_FAMILY_QUERY and this block runs their predict_proba, then the logarithm in place
#: (`_log_proba_meta`). 41 is core/seed_fit_words.mojo SEED_QUERY_TOP.
comptime META_QUERY_LOG_PROBA = 42
#: AdaBoost's staged_predict / staged_predict_proba / staged_decision_function (lane w520-s4; core/schema/ensemble_boost.json
#: "query" 43 to 45): a PREDICT with MEMBER_FAMILY_QUERY and one of these blocks writes rows x (kept rounds x width): stage s
#: (the first s kept rounds' weighted vote or weighted median) in columns [(s - 1) width, s width) (`_staged_ada`).
comptime META_QUERY_ADA_STAGED = 43
comptime META_QUERY_ADA_STAGED_PROBA = 44
comptime META_QUERY_ADA_STAGED_DECISION = 45
#: (lane w520-s4a) AdaBoost's staged_score(X, y, sample_weight): a PREDICT with MEMBER_FAMILY_QUERY and this block; its
#: answer, one score per kept round, is the float64 1 x rounds dst
comptime META_QUERY_ADA_STAGED_SCORE = 46
#: lane w520-s5: the PREDICT_PROBA query of the search kinds' predict_log_proba (schema "query": 1; `_forward_best`),
#: the same number as the Pipeline kind's PIPE_QUERY_LOG_PROBA (each kind reads only its own)
comptime SEARCH_QUERY_LOG_PROBA = 1
comptime META_BLOCK_WIDTHS = MEMBER_BLOCK_FAMILY + 1
#: Calibrated: the pairs' words (`meta_cal_words`), float64 1 x count.
comptime META_BLOCK_CAL = MEMBER_BLOCK_FAMILY + 2
#: Bagging: the units' draws (`meta_bag_words`), int32 1 x count.
comptime META_BLOCK_DRAWS = MEMBER_BLOCK_FAMILY + 3
#: Bagging oob_score: the out-of-bag outputs, float64 1 x (n * width + 1), the score last.
comptime META_BLOCK_OOB = MEMBER_BLOCK_FAMILY + 4
#: rt4r2-walk (2026-12-08): by name only, a vote's / a stack's answer-deciding settings the admission keeps outside
#: the packed words: [flag (soft vote / passthrough), the weight count, the weights...] float64 (`_vote_form`;
#: core/schema/ensemble_vote.json _vote_form, hashed by digest_)
comptime META_BLOCK_VOTE_FORM = MEMBER_BLOCK_FAMILY + 23
#: lane w550-a7, THE MORE KINDS' blocks (numbered from FAMILY + 40, apart from the kinds before them): the fitted words
#: (`more_words`, float64) and codes (`more_codes`, int32: SelfTrainingClassifier's transduction then labeled_iter) of
#: the restore walk, then views by name only: OutputCodeClassifier's code_book_ (k x m float64 inside the fitted
#: words), a chain's order_ (int64), SelfTrainingClassifier's transduction_ (int32 codes), labeled_iter_ (int64),
#: n_iter_ (int64), termination_condition_ (its text code), TunedThresholdClassifierCV's best_threshold_ and best_score_
#: (float64), ClassifierChain's chain_method_ (its text code).
comptime META_BLOCK_MORE = MEMBER_BLOCK_FAMILY + 40
comptime META_BLOCK_MORE_CODES = MEMBER_BLOCK_FAMILY + 41
comptime META_BLOCK_CODE_BOOK = MEMBER_BLOCK_FAMILY + 42
comptime META_BLOCK_ORDER = MEMBER_BLOCK_FAMILY + 43
comptime META_BLOCK_TRANSDUCTION = MEMBER_BLOCK_FAMILY + 44
comptime META_BLOCK_LABELED_ITER = MEMBER_BLOCK_FAMILY + 45
comptime META_BLOCK_N_ITER = MEMBER_BLOCK_FAMILY + 46
comptime META_BLOCK_TERMINATION = MEMBER_BLOCK_FAMILY + 47
comptime META_BLOCK_BEST_THRESHOLD = MEMBER_BLOCK_FAMILY + 48
comptime META_BLOCK_BEST_SCORE = MEMBER_BLOCK_FAMILY + 49
comptime META_BLOCK_CHAIN_METHOD = MEMBER_BLOCK_FAMILY + 50

#: The entry's settings words of each unit kind.
comptime META_OVR_DECISION = 0          # the base has decision_function (1.0)
comptime META_OVR_WORDS = 1
#: CalibratedClassifierCV(ensemble=False) over a LabelPropagation / LabelSpreading base whose y holds the
#: unlabeled -1 and one class (two labels): scikit-learn's own fit fails (lane mf-ens6). calibration.py
#: `_fit_calibrator`: `Y = label_binarize(y, classes=classes)` makes ONE column for two classes, the base's
#: classes_ exclude -1, so `pos_class_indices` is [1] and `calibrator.fit(this_pred, Y[:, class_idx], ...)`
#: indexes column 1 of a one-column array: NumPy's IndexError, in its words. Raised natively by the meta door
#: (`_cal_native`) and THE CALIBRATED KIND's admission (`_admit_cal_base`).
comptime META_CAL_BINARY_MARKER_WORDS = "IndexError: index 1 is out of bounds for axis 1 with size 1"
comptime META_CAL_SIGMOID = 0           # method='sigmoid' (1.0), else isotonic
comptime META_CAL_ENSEMBLE = 1          # ensemble=True (1.0)
comptime META_CAL_DECISION = 2          # the base has decision_function (1.0)
comptime META_CAL_INT_CV = 3            # cv was an exact int (1.0; scikit-learn's fold-count check reads it, lane mf-del5)
comptime META_CAL_WORDS = 4
#: THE SCORES' METHOD (lane typed-core-L7, wave 4j; the public door's `_cal_native` checks, moved): a
#: CalibratedClassifierCV FIT whose base has no native call for the scores it reads raises this prefix and
#: one digit, before any fit, which the boundary words in the base's name (`meta_cal_scores_refuse`):
#: 0 a hard VotingClassifier base, 1 a base whose kind has neither decision_function nor predict_proba
#: (scikit-learn 1.9's `_check_response_method` AttributeError, unless its class answers predict_proba),
#: 2 a base whose kind lacks the one its class answers (NotImplementedError).
comptime META_CAL_NO_SCORES = "mojolearn META calibrated scores "
comptime META_BAG_COUNT = 0             # n_estimators
comptime META_BAG_SEED = 1              # `_seed(random_state)`
comptime META_BAG_ROWS_INT = 2          # max_samples is an int (1.0), a fraction (0.0) or None (2.0: every row)
comptime META_BAG_ROWS = 3              # its value
comptime META_BAG_COLS_INT = 4          # max_features is an int (1.0) or a fraction (0.0)
comptime META_BAG_COLS = 5              # its value
comptime META_BAG_BOOTSTRAP = 6
comptime META_BAG_BOOTSTRAP_FEATURES = 7
comptime META_BAG_OOB = 8               # oob_score
# Lane mf-meta3c: 1.0 when the entry's SECOND plan is the batched forest
# (THE BATCHED ROUTE in the module note), and 1.0 when its slot-7 bin count
# is the image's (a DecisionTreeRegressor base left at n_bins=None).
comptime META_BAG_BATCHED = 9
comptime META_BAG_IMAGE_BINS = 10
#: Lane w1001: 1.0 for warm_start=True (THE WARM BAG, `_fit_bag_warm`): a fit of a fitted state keeps its members.
comptime META_BAG_WARM = 11
comptime META_BAG_WORDS = 12
#: the import block that marks a batched Bagging fit (one word, any value),
#: sent after `META_BLOCK_NESTED` (its one state is the forest's)
comptime META_BLOCK_BATCHED = MEMBER_BLOCK_FAMILY + 5
#: AdaBoost (lane mf-ada4): float64 [weights count, estimator_weights_..., errors count,
#: estimator_errors_...], the kept rounds' words in round order.
comptime META_BLOCK_ADA = MEMBER_BLOCK_FAMILY + 6
#: Export-only VIEWS for the C attributes (lane p3-e1b SHARED NEED 2, applied by lane p3-e0b;
#: core/schema/ensemble_boost.json): a Bagging's out-of-bag outputs without the score word (n x classes, a
#: regressor's n x 1) and the score alone (1 x 1); an AdaBoost's estimator_weights_ and estimator_errors_ without
#: META_BLOCK_ADA's counts. No storage: views of `oob_words` / `ada_words`, read after a fit or an import.
comptime META_BLOCK_OOB_OUT = MEMBER_BLOCK_FAMILY + 10
comptime META_BLOCK_OOB_SCORE = MEMBER_BLOCK_FAMILY + 11
comptime META_BLOCK_ADA_WEIGHTS = MEMBER_BLOCK_FAMILY + 12
comptime META_BLOCK_ADA_ERRORS = MEMBER_BLOCK_FAMILY + 13
#: Export only (lane p3-e0b, the number audit-p3-e1a reserved): a Stacking's `stack_method_`, int32 1 x stacked
#: members, each member's stack method code (xtrees/trees_meta_vote_run.mojo STACK_PREDICT 0 / STACK_PROBA 1 /
#: STACK_DECISION 2; core/schema/ensemble_vote.json turns the codes into the method names).
comptime META_BLOCK_STACK_METHODS = MEMBER_BLOCK_FAMILY + 14
#: FAMILY + 15 stays reserved (audit-p3-e1a: calibrated_classifiers_' pairs; served as handles, not as a block).
#: THE RFE KIND's fitted support and ranking words alone (lane p3-e1d SHARED NEED 1, applied by lane p3-e0b:
#: support_ / ranking_ of the C path), float32 1 x d views of `rfe_support` / `rfe_ranking`.
comptime META_BLOCK_RFE_SUPPORT = MEMBER_BLOCK_FAMILY + 17
comptime META_BLOCK_RFE_RANKING = MEMBER_BLOCK_FAMILY + 18
#: (lane lack-a2) RFE get_support(): the support mask as bool bytes (U8 1 x d), and get_support(indices=True): the kept
#: columns (I64 1 x k), by name only (the RESULT blocks of the RFE kind's query RFE_QUERY_SUPPORT, which only checks
#: the state is fitted). FAMILY + 21 and + 22: the next free META blocks (META_BLOCK_BAG_FEATURES note).
comptime META_BLOCK_RFE_MASK = MEMBER_BLOCK_FAMILY + 21
comptime META_BLOCK_RFE_INDICES = MEMBER_BLOCK_FAMILY + 22
comptime RFE_QUERY_SUPPORT = 0  # (+ 1: get_support(indices=True), its own RESULT block)
#: `fit_loop_` of a Bagging or AdaBoost state (lane p3-e0b; the Python doors' tuple, bindings/forest_fit_loop_pack.mojo
#: `forest_fit_loop_store`): float64 1 x 2 [iterations, milliseconds], kept in the state by its fit
#: (`loop_words`); a state whose fit recorded no loop (an import) answers Python's AttributeError.
comptime META_BLOCK_FIT_LOOP = MEMBER_BLOCK_FAMILY + 19
#: A Bagging's `estimators_features_` (lane p3-e0b; the Python PACK's list, bindings/member_ensemble_boundary_door
#: .mojo:2389-2444): item u is block META_BLOCK_BAG_FEATURES + u, int32 1 x its features: the unit's drawn columns,
#: or every column 0 .. d-1 (a unit over every feature, every tree of THE BATCHED ROUTE). The item count is the
#: SCALARS word META_SCALAR_BAG_UNITS. The next free META block after these is FAMILY + 21 (FAMILY + 20 below).
comptime META_BLOCK_BAG_FEATURES = MEMBER_BLOCK_FAMILY + 4096
#: A Bagging's `estimators_samples_` (lane w22-meta; scikit-learn's `_BaggingBase.estimators_samples_`): item u is
#: block META_BLOCK_BAG_SAMPLES + u, int32 1 x its drawn rows (the in-bag row numbers in draw order, a bootstrap's
#: repeats kept), or every row 0 .. n-1 for a unit fitted on every row without bootstrap. The item count is the
#: SCALARS word META_SCALAR_BAG_UNITS, as for `estimators_features_`. Set 2^20 blocks past the features' items so a
#: bag of more than 4096 members never reads one list's item as the other's.
comptime META_BLOCK_BAG_SAMPLES = MEMBER_BLOCK_FAMILY + 1048576
#: Lane META-SAVE (THE RESTORE WALK, `_walk_blocks`): a MultiOutputClassifier's per-output class counts, int64 1 x
#: outputs (`out_classes`), exported and imported by the walk so that its MEMBER_IMPORT_DONE needs no
#: `call.class_counts` (the C import and a byte archive carry none); a caller that passes class_counts still wins.
comptime META_BLOCK_OUT_CLASSES = MEMBER_BLOCK_FAMILY + 20
#: MEMBER_BLOCK_SCALARS of a Bagging state: [features, classes, batched, max_samples, bins, units] (word 5 added by
#: lane p3-e0b: the `estimators_features_` item count; the Python PACK reads words 0-4 only).
comptime META_SCALAR_BAG_UNITS = 5
#: Lane w1001: the seed THE BATCHED ROUTE's forest drew its rows by, which a set_params(random_state=) after the fit
#: does not change (`estimators_samples_` replays those draws); the high and the low 32 bits, each exact in a float64.
comptime META_SCALAR_BAG_SEED = 6
comptime META_SCALAR_BAG_WORDS = 8  # with it, a Bagging's whole block (a file written before holds the first six)
#: AdaBoost's settings words (THE ADABOOST KIND in the module note), read by the boundary's UNPACK as the
#: door's `ada_fit` reads them.
comptime META_ADA_COUNT = 0             # n_estimators
comptime META_ADA_SEED = 1              # `_seed(random_state)`
comptime META_ADA_RATE = 2              # learning_rate
comptime META_ADA_LOSS = 3              # the regressor's loss code (`trees_ada_losses`), 0 for a classifier
comptime META_ADA_NATIVE = 4            # 1.0: the data session rounds (`_ada_native_base`), else the member rounds
comptime META_ADA_SHARE = 5             # 1.0: the session shares its quantile tables (`_member_session`'s share)
comptime META_ADA_SQUARED = 6           # the squared_error criterion code (`plan.squared`)
comptime META_ADA_TARGET = 7            # the regressor's target check codes (`ForestConfig.target_code`,
comptime META_ADA_POISSON = 8           # `.poisson`, `.gamma`, `.inverse_gaussian`; -2: none read)
comptime META_ADA_GAMMA = 9
comptime META_ADA_INVERSE_GAUSSIAN = 10
comptime META_ADA_DT_RANDOM = 11         # 1.0: a DecisionTree splitter='random' base, whose rounds fit its inner
                                        # extra-trees forest (lane mf-split4; `ada_fit_run`'s tree_base word 1)
comptime META_ADA_WORDS = 12
#: THE SEARCH KIND's fitted words (float64, export / import): [best index,
#: folds, best score, candidates m, train flag, sampler seed, tables S,
#: refitted (1.0)], then PER SCORER TABLE (S >= 1, in the scorers' order;
#: lane mf-search4b) m x folds test scores (candidate-major), m means, m
#: deviations, m ranks, and with the train flag m x folds train scores and
#: m train means. The best index and score are the refit scorer's.
comptime META_BLOCK_SEARCH = MEMBER_BLOCK_FAMILY + 7
#: Lane w520-s5a: a refitted search's refit_time_ (scikit-learn's: the seconds of the refit of the best on every row),
#: float64 1 x 1 (0 x 0 with refit=False); export and import (the restore walk keeps it after META_BLOCK_SEARCH).
comptime META_BLOCK_REFIT_TIME = MEMBER_BLOCK_FAMILY + 25
#: Lane w28-compose: a ColumnTransformer's entry words as its fit left them (its columns by name resolved from the fit's
#: feature names, ensemble/meta_union_run.mojo UNION_SEL_NAMES), float64 1 x words; export and import (the restore
#: walk), so a loaded state takes the columns its fit resolved. Its IMPORT replaces words of the same length only.
comptime META_BLOCK_UNION_WORDS = MEMBER_BLOCK_FAMILY + 24
#: ColumnTransformer's sparse_output_ (the last of those words, `union_sparse_decided`), float64 1 x 1, by name only
comptime META_BLOCK_UNION_SPARSE = MEMBER_BLOCK_FAMILY + 28
comptime META_SEARCH_HEAD = 8
#: THE SEARCH KIND's settings words: the fixed head, then `META_SEARCH_COUNT`
#: scorer codes (a multi-metric `scoring` in its name order; none: the one
#: `META_SEARCH_SCORING`).
comptime META_SEARCH_SCORING = 0        # core/msel_search_run.mojo SEARCH_SCORE_MEMBER / a scorer code
comptime META_SEARCH_TOLERATE = 1       # a numeric error_score (1.0)
comptime META_SEARCH_ERROR = 2          # its value
comptime META_SEARCH_TRAIN = 3          # return_train_score (1.0)
comptime META_SEARCH_SEED = 4           # the sampler's seed the PACK re-draws the candidates with (-1: a grid)
comptime META_SEARCH_REFIT = 5          # 1.0: refit the best (refit=True or a scorer name); 0.0: refit=False
comptime META_SEARCH_REFIT_SCORER = 6   # the index among the codes whose table chooses the best (refit=<name>)
comptime META_SEARCH_COUNT = 7          # the number of scorer codes that follow (0: one scorer)
comptime META_SEARCH_WORDS = 8          # the head; then one scorer word group per scorer
#: THE SEARCH KIND's scorer word groups (lane mf-tail5b, one layout for every
#: scorer option; core/msel_scorer_run.mojo SCORER_GROUP_WORDS): one group
#: per scorer (the one `META_SEARCH_SCORING`, or each of `count`), each its
#: code, its positive word (the class code of its pos_label among the fit's
#: labels, -1: none), its make_scorer options and its `labels` codes, read
#: by `msel_scorer_group_read` only. Was: `count` codes, then one positive
#: word per scorer (lane mf-search4b item 3).
#: THE CV TOOLS' words (lane mf-msel5; core/msel_search_run.mojo module
#: note): an optional tail of `META_SEARCH_TOOL_WORDS` after the scorer
#: groups, [keep the units' states (1.0), the test-side response op (-1.0:
#: score), the folds' rows (1.0), and (lane mf-msel5b) the caller's result
#: buffer the responses are written into: its address, its words per row,
#: its element type (MEMBER_I64 / MEMBER_F64), predict_log_proba (1.0)];
#: absent for a public search.
comptime META_SEARCH_TOOL_WORDS = 7
#: THE CV TOOLS' kept unit states (int64 1 x units, export only; the
#: search's own block numbers end at META_BLOCK_SEARCH, this one is set
#: apart from the other kinds' blocks).
comptime META_BLOCK_FOLDS = MEMBER_BLOCK_FAMILY + 16
#: THE MULTI-OUTPUT KIND's settings words: [0] reserved.
comptime META_MULTI_WORDS = 1
#: A MultiOutputClassifier plan's flag word (params[2]) written by the C library's admission ONLY
#: (core/meta_admit_vote.mojo `_admit_multi`; every Python admission writes 0, its door decodes each output itself):
#: the C host door decodes this state's predict and codes its score's y per OUTPUT, each with its own label list
#: (core/member_host_door.mojo `_out_close` / `_apply`; audit-p3-e0b SHARED NEED F, applied by lane W2-CORE, which
#: deleted the guard that refused them before). The word is no longer read here (kept 0 / 1 by the admission). A
#: MultiOutputRegressor's flag is its RIDGE-ONLY word (`ridge_only`), unrelated.
comptime META_MULTI_HOST_DECODE = 1.0
#: THE RFE KIND's settings words (lane mf-meta5), read by the boundary's UNPACK as the door reads RFE's
#: fields (core/prep_select_run.mojo `rfe_select_count` / `rfe_step_count` resolve them per fit over its
#: X's columns): n_features_to_select's kind (RFE_SELECT_*), fraction and count; step as a fraction (1.0)
#: or a count, and its value and count; the importance block and whether it is squared
#: (`rfe_member_source`); whether the rounds' plan has the importance word set (`rfe_final_plan` clears
#: it); the x_prep image's `work` switch; whether the image keeps a pinned X resident in a caller's scope
#: (device store and range runner: MEMBER_CAN_SCOPE).
comptime META_RFE_SELECT_KIND = 0
comptime META_RFE_SELECT_FRACTION = 1
comptime META_RFE_SELECT_COUNT = 2
comptime META_RFE_STEP_FRACTION = 3
comptime META_RFE_STEP_VALUE = 4
comptime META_RFE_STEP_COUNT = 5
comptime META_RFE_BLOCK = 6
comptime META_RFE_SQUARED = 7
comptime META_RFE_IMPORTANCE_WORD = 8
comptime META_RFE_WORK_ON = 9
comptime META_RFE_SCOPE = 10
comptime META_RFE_WORDS = 11
#: THE SELECTORS ON RFE'S BODY (lane w550-a2; x_prep/rfe_fit_words.mojo RFE_MODE_*): SelectFromModel, RFECV and
#: SequentialFeatureSelector are this kind with a tail after the eleven words, written by their admission
#: (model_selection/meta_admit_select.mojo); RFE has no tail (mode RFE). Their nested plans: the estimator (base 0)
#: and, for RFECV and SequentialFeatureSelector, the cross-validation's search carrier (base 1: a GridSearchCV over the
#: estimator with the selector's cv and scoring, refit=False, admitted at each fit, ensemble/meta_admit_named.mojo
#: `meta_rfe_renew`).
#:   [11] the mode
#:   SelectFromModel  [12] threshold kind (x_prep/select_rule.mojo SELECT_THRESHOLD_*), [13] its scale, [14] its
#:                    number, [15] norm_order (+-inf as such), [16] max_features (-1: None), [17] prefit (lane w931)
#:   RFECV            [12] min_features_to_select
#:   SequentialFeatureSelector  [12] n_features_to_select's kind (META_SFS_*), [13] its value, [14] 1.0: tol given,
#:                    [15] tol, [16] direction (0 forward, 1 backward)
comptime META_RFE_MODE = 11
comptime META_RFE_P0 = 12
comptime META_RFE_PREFIT = 17
#: WHICH ESTIMATORS A PLAN'S STATES USE AS THEY WERE FITTED (lane w931a; `meta_plan_form`): decided once by the admission
#: (MetaPlanSlot.adopts), copied by NEW (EnsembleMemberSlot.adopts), read by `_fit` in the place of the FrozenEstimator
#: compare it made: a fit of any other state tests this one word and runs the statements it ran before the prefit forms
#: existed. FROZEN: a FrozenEstimator; TUNED: TunedThresholdClassifierCV(cv='prefit'); BASES: Stacking*(cv='prefit');
#: SELECT: SelectFromModel(prefit=True); CALIBRATED: a CalibratedClassifierCV over a FrozenEstimator
comptime META_ADOPTS_NONE = 0
comptime META_ADOPTS_FROZEN = 1
comptime META_ADOPTS_TUNED = 2
comptime META_ADOPTS_BASES = 3
comptime META_ADOPTS_SELECT = 4
comptime META_ADOPTS_CALIBRATED = 5
comptime META_SFS_AUTO = 0
comptime META_SFS_COUNT = 1
comptime META_SFS_FRACTION = 2
#: lane w550-a2: the selector's fitted tail (float64 1 x t, by name only; also carried in META_BLOCK_RFE after the
#: kept columns): SelectFromModel [threshold_], RFECV the cross-validation table (`_rfecv_tail`),
#: SequentialFeatureSelector [n_features_to_select_]. RFE: none (0 words).
comptime META_BLOCK_RFE_TAIL = MEMBER_BLOCK_FAMILY + 26
#: Lane w720: THE FITTED SCORER of a search with a scorer and of an RFECV (`_scorer_pack`): the fit's settings words up
#: to the end of its scorer groups and its labels' reprs, float64 1 x n; export and import (the restore walk, before the
#: scalars). A model made by name holds no scorer (its construction plan is scoring None, model_selection/
#: meta_admit_search_make.mojo), so a loaded search scored by its best estimator's own score whatever its scoring was,
#: and a loaded RFECV over a class with no score operation was refused.
comptime META_BLOCK_SCORER = MEMBER_BLOCK_FAMILY + 27
#: THE RFE KIND's fitted words (float64, export / import): [d, k], the d support words (1.0 kept), the d
#: ranking words, the k kept column ids.
comptime META_BLOCK_RFE = MEMBER_BLOCK_FAMILY + 8
#: THE FORWARDED EXPORT (lane mf-meta5b; export only): a nested member's block along an attribute path, the
#: path a dotted importance_getter names (RFE's 'best_estimator_.coef_', 'estimator_.coef_',
#: 'final_estimator_.coef_'). `call.params` / `call.param_count`: float64 words [index, ..., block], each
#: index a nested member of the state at that step (-1: the last: a stack's final estimator), then the leaf's
#: block; the view is the leaf state's own (it lives as long as this state).
comptime META_BLOCK_FORWARD = MEMBER_BLOCK_FAMILY + 9
#: THE CLASS-WEIGHT TAIL of a tree base (lane mf-split4): appended after a
#: Bagging's META_BAG_WORDS (its batched forest's or per-member tree's
#: class_weight) and an AdaBoost's META_ADA_WORDS (its base's): [mode, K,
#: all-one, K weights].
#: Mode META_CW_NONE, META_CW_BALANCED (the FIT computes the ratios from its
#: codes) or META_CW_DICT (the dict's weights over the codes' labels, read at
#: UNPACK with the forest door's admission; K = -1: no labels were known, the
#: FIT refuses).
comptime META_CW_MODE = 0
comptime META_CW_K = 1
comptime META_CW_ALL_ONE = 2
comptime META_CW_HEAD = 3
comptime META_CW_NONE = 0
comptime META_CW_BALANCED = 1
comptime META_CW_DICT = 2
#: THE SPLITTER CV of a stack, a calibration or a search (lanes mf-split4,
#: mf-split5): one of OUR splitters, read at UNPACK as typed words
#: (core/msel_split_spec_run.mojo `MselSplitSpec`, every native splitter),
#: its folds computed inside each FIT over that fit's own rows by the public
#: split door's own plans and fill (`msel_spec_sides`). Before (mf-split4)
#: only KFold and StratifiedKFold had words (META_SPLIT_*, removed).

# TOMBSTONE: MOJOLEARN_CALIB_FAST_HOST_FOLDS (NOISE: NV L40S 4 cells, median 1.00, 0.97..1.04) deleted 2026-11-24 by lane/ab-outcome-3 (o3-trees); code recoverable at c23cb55fda.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_CALIB_FAST_HOST_FOLDS.ab-outcome-3.patch

comptime _CHUNK = 64
comptime _INDEX_SPAN = 16777216
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]


def _stack_kind_code(kind: Int) -> Bool:
    return kind == META_STACK_CLASSIFIER or kind == META_STACK_REGRESSOR


def _classifier_kind(kind: Int) -> Bool:
    return (kind == META_VOTE_CLASSIFIER or kind == META_STACK_CLASSIFIER or kind == META_OVR
            or kind == META_CALIBRATED or kind == META_BAG_CLASSIFIER or kind == META_ADA_CLASSIFIER
            or kind == META_SEARCH_CLASSIFIER or kind == META_MULTI_CLASSIFIER or kind == META_RFE_CLASSIFIER
            or kind == META_PIPE_CLASSIFIER or _more_classifier(kind))


def _more_kind(kind: Int) -> Bool:
    """THE MORE KINDS (lane w550-a7; core/meta_words.mojo META_OVO .. META_FROZEN)."""
    return meta_more_kind(kind)


def _more_classifier(kind: Int) -> Bool:
    """The more kinds fitted on the META's class codes (a ClassifierChain reads its outputs' values and codes them
    itself; a FrozenEstimator is what its estimator is)."""
    return (kind == META_OVO or kind == META_ECOC or kind == META_SELF_TRAINING or kind == META_FIXED_THRESHOLD
            or kind == META_TUNED_THRESHOLD)


def _pipe_kind(kind: Int) -> Bool:
    """THE PIPELINE KIND (lane w25-pipeline; ensemble/meta_pipeline_run.mojo)."""
    return kind == META_PIPE_CLASSIFIER or kind == META_PIPE_REGRESSOR


def _union_kind(kind: Int) -> Bool:
    """THE UNION KIND (lane w25-pipeline; ensemble/meta_union_run.mojo): FeatureUnion, ColumnTransformer."""
    return kind == META_UNION or kind == META_COLUMNS


def _named_kind(kind: Int) -> Bool:
    """The kinds NEW accepts by name outside META_VOTE_CLASSIFIER .. META_KIND_LAST (lane w25-pipeline)."""
    return _pipe_kind(kind) or _union_kind(kind) or kind == META_TTR or _more_kind(kind)


def _search_kind(kind: Int) -> Bool:
    return kind == META_SEARCH_CLASSIFIER or kind == META_SEARCH_REGRESSOR


def _multi_kind(kind: Int) -> Bool:
    return kind == META_MULTI_CLASSIFIER or kind == META_MULTI_REGRESSOR


def _ada_kind(kind: Int) -> Bool:
    return kind == META_ADA_CLASSIFIER or kind == META_ADA_REGRESSOR


def _rfe_kind(kind: Int) -> Bool:
    return kind == META_RFE_CLASSIFIER or kind == META_RFE_REGRESSOR


def _unit_kind(kind: Int) -> Bool:
    """One nested base estimator, as many units as the fit makes (module note, THE UNIT KINDS; AdaBoost: one
    unit per kept round)."""
    return (kind == META_OVR or kind == META_CALIBRATED or kind == META_BAG_CLASSIFIER or kind == META_BAG_REGRESSOR
            or _ada_kind(kind) or _multi_kind(kind))


def _bag_kind(kind: Int) -> Bool:
    return kind == META_BAG_CLASSIFIER or kind == META_BAG_REGRESSOR


@always_inline
def _frozen_plan(plan: MemberPlan) -> Bool:
    """`plan` is a FrozenEstimator's. Three compares at most."""
    return plan.family == MEMBER_FAMILY_ENSEMBLE and len(plan.params) > 0 and Int(plan.params[0]) == META_FROZEN


def meta_plan_form(kind: Int, words: List[Float64], plans: List[MemberPlan]) -> Int:
    """The META_ADOPTS_* form of a plan of `kind` with these settings words and nested plans. A few compares, once per
    admission (ensemble/meta_admit.mojo `meta_admit_plan`)."""
    if kind == META_FROZEN:
        return META_ADOPTS_FROZEN
    if kind == META_TUNED_THRESHOLD and len(words) > TUN_CV_KIND and Int(words[TUN_CV_KIND]) == TUN_CV_PREFIT:
        return META_ADOPTS_TUNED
    if _stack_kind_code(kind) and len(words) > 0 and words[0] == META_STACK_PREFIT:
        return META_ADOPTS_BASES
    if _rfe_kind(kind) and len(words) > META_RFE_PREFIT and words[META_RFE_PREFIT] != 0.0:
        return META_ADOPTS_SELECT
    if kind == META_CALIBRATED and len(plans) > 0 and _frozen_plan(plans[0]):
        return META_ADOPTS_CALIBRATED
    return META_ADOPTS_NONE


def meta_form_given(form: Int, u: Int, count: Int) -> Bool:
    """Whether nested estimator `u` of the `count` of a plan of `form` is used as it was fitted, so no fit admits it (a
    stack's final estimator, its last, is fitted). A few compares, at an admission."""
    if form == META_ADOPTS_NONE:
        return False
    return form != META_ADOPTS_BASES or u < count - 1


def _indexed_kind(kind: Int) -> Bool:
    """THE INDEXED ROWS (lane vdf-meta2): the kinds whose fit and predict hand a caller's row index (and its
    resident scope and X's pin) on to their nested members, so a search's fold rows stay where the caller
    holds them (on the device inside `resident()`): voting, one-vs-rest and multi-output. Every nested member
    of these is fitted and asked over the same rows. Any other kind given a row index gathers the rows once
    at its entry (`_fit`, `_operate_gathered`), what a member set's worker did for it before the family
    union carried MEMBER_CAN_ROW_INDEX."""
    return (kind == META_VOTE_CLASSIFIER or kind == META_VOTE_REGRESSOR or kind == META_OVR
            or _multi_kind(kind))


# ------------------------------------------------------------ the plan store


struct MetaGiven(Copyable, Movable, Defaultable):
    """THE GIVEN ESTIMATORS of a plan store entry (lane w931a; `meta_plan_give`): fitted copies the ENTRY owns, freed with it
    (`meta_plan_release`) and made again by a deep copy of it (`_plan_given_clone`). `states` on `plans` (a
    FrozenEstimator's estimator, a cv='prefit' form's, a stack's in member order), `labels` the classes each knows (empty:
    fitted on codes), `words` a FrozenEstimator's [features, classes] or a selector's importances (`_prefit_read`);
    `refusal` the words of a state that has none of them, and of a clone of one that has: empty when a clone keeps
    them, as scikit-learn's clone of a FrozenEstimator does. `source`: during a deep copy, the entry they are copied
    from. `busy`: one lock word, held around a copy out of `states` (states made in parallel from one entry, a search's
    folds over a FrozenEstimator, read the same ones; an export writes its state's view). Empty (no allocation) for
    every other entry."""
    var states: List[Int]
    var plans: List[MemberPlan]
    var labels: List[List[MemberLabels]]
    var words: List[Float64]
    var refusal: String
    var source: Int
    var busy: List[Int64]

    def __init__(out self):
        self.states = List[Int]()
        self.plans = List[MemberPlan]()
        self.labels = List[List[MemberLabels]]()
        self.words = List[Float64]()
        self.refusal = String("")
        self.source = 0
        self.busy = List[Int64]()


struct MetaPlanSlot(Copyable, Movable, Defaultable):
    var generation: Int
    var live: Bool
    var plans: List[MemberPlan]
    var weights: List[Float64]
    var stack_kinds: List[Int]
    var masks: List[Int]
    # Lane mf-meta3b: the kind's settings words and a stack's user cv folds.
    var words: List[Float64]
    var fold_train: List[List[Int32]]
    var fold_test: List[List[Int32]]
    # Lane mf-search4: THE SEARCH KIND's metric program route (scoring
    # 'accuracy'), resolved by the admission; its connection is pinned there.
    var metric: MetricRoute
    # Lanes mf-split4, mf-split5: THE SPLITTER CV (kind MSEL_SPEC_NONE: an
    # int cv or a user's index list), its entries pinned by the admission.
    var split: MselSplitSpec
    # Lane mf-cluster5: THE SEARCH KIND's cluster label-pair entry and its
    # labels' reprs (`meta_plan_search_labels`).
    var cluster: EntryRef
    var label_words: List[String]
    # Lane w941a: THE SEARCH KIND's classes of a frozen classifier among those of the fit's codes
    # (`meta_plan_search_kept`; empty: the codes are of the fit's own classes). Lane w971: a SelfTrainingClassifier's and
    # a TunedThresholdClassifierCV's too, over a frozen classifier of other classes than y's (`meta_plan_frozen_write`).
    var search_kept: List[Int]
    # Lane w971: beside `search_kept`, the place among those classes of each class of the codes this fit is handed, for a
    # fit handed codes of its caller's own classes (`meta_plan_search_from`; empty: the codes are of those classes already).
    var search_from: List[Int]
    # Lane w974: where the label -1 stands among the classes of each output of y, for a search one of whose candidates hands
    # y on to an estimator that asks it (`meta_plan_kepts`; empty: y holds none, or no candidate asks).
    var kepts: List[List[Int]]
    # Lane w971: the classes a search over a frozen classifier answers, that classifier's (`meta_plan_search_from`; empty:
    # every other plan), and, per nested plan, the classes of a frozen classifier that this kind's fit and calls read by
    # their VALUE, as scikit-learn reads the labels an estimator predicts (`meta_plan_frozen_write`; no list for a plan
    # whose every nested classifier's class c is the fit's class c).
    var answers: List[MemberLabels]
    var frozen_read: List[List[MemberLabels]]
    # Lane gs-fix-3: THE SEARCH KIND's words for an X its caller found
    # non-finite (`meta_plan_search_x_refusal`; empty: X proved finite).
    var x_refusal: String
    # Lane mf-r9d: THE SEARCH KIND's other numeric_mode tier
    # (`meta_plan_metric_other`; core/msel_search_run.mojo `MselOtherTier`).
    var other: MselOtherTier
    # THE SEARCH KIND's seed of every fit (`meta_plan_search_seeded`; core/seed_fit_words.mojo `SeedFitWords`; empty:
    # no RandomStream given), copied into the state NEW makes from it.
    var seeded: List[SeedFitWords]
    var seeded_refit: List[SeedFitWords]
    var seeded_folds: Int
    var seeded_block: Int
    # THE SEED OF EVERY NESTED FIT (core/seed_fit_words.mojo THE RULE; `meta_plan_seed_specs`, the C admission
    # core/meta_admit.mojo `meta_admit_plan`): each nested estimator whose fits draw from a RandomStream (a leaf that
    # names one, a nested META with one below it) and the streams below this entry in their order. Empty for every
    # entry given none (no allocation); copied into every state NEW makes from it and with the entry by
    # `meta_plan_clone`.
    var seed_specs: List[SeedSpec]
    var seed_streams: List[Int]
    # Lane mf-meta5: THE RFE KIND's x_prep image (the rounds' programs, `meta_plan_rfe`; the admission
    # pins its selection) and the words its first round raises (empty: none).
    var rfe_run: ClsRunPlan
    var refusal: String
    # Lane mf-refuse5, THE DOOR'S REFUSAL (`meta_plan_refuse`): a non-RFE kind's `refusal` is the meta door's
    # words for a constructor value it refuses; `refusal_late`: raised after the nested fits (the door's check
    # follows them), else before anything (the plan may then hold no members).
    var refusal_late: Bool
    # Lane mf-del5b: THE FORWARDED EXPORT's hops of a dotted importance_getter (empty: none), copied into
    # every state NEW makes from it (`_fit_rfe` hands them to the rounds' plan).
    var rfe_hops: List[Float64]
    # Lane audit-p3-e1d, THE RFE DOOR'S WORDS (`meta_plan_rfe_door`, the C admission core/meta_admit_select.mojo;
    # applied by lane p3-e0b): the Python RFE fit's words for a value the C construction took, raised by FIT where
    # the door raises them (`rfe_door_at`: META_RFE_DOOR_COUNTS after X before n_features_to_select,
    # META_RFE_DOOR_STEP after step's check; 0 none), and its words for sample weights the estimator does not read
    # (empty: the generic text).
    var rfe_door: String
    var rfe_door_at: Int
    var rfe_weights: String
    # Lane p3-e0b: a BaggingRegressor's base's deviance target codes [target, poisson, gamma, inverse_gaussian] (the
    # forest door's `_target_check` of each member's targets; `meta_plan_bag_targets`, the C admission
    # core/meta_admit_boost.mojo); empty: none read (every Python admission's entry: its door checks them)
    var bag_targets: List[Int]
    # Lane w22-meta (THE GENERAL BAGGING ROUTE): a Bagging over an estimator that is not a tree, forest or extra-trees
    # member and whose schema packs a random_state: member u's NEW words with random_state = `_sub_seed(seed, u)`
    # (scikit-learn's `_set_random_states` on each clone; the C admission core/meta_admit_boost.mojo packs them from
    # the base's named values, `meta_plan_bag_params`); empty: the tree seed slot (`_seed_words`) or no seed to set
    var bag_params: List[List[Float64]]
    # Lane w22-meta (THE NESTED SEARCH RENEW): per nested plan, the C state handle of the SEARCH it was cloned from
    # (core/meta_admit.mojo `meta_admit_plan`; 0: not a search, or a plan built in core). A carrier's fit-time
    # admission admits each such search again from that state (ensemble/meta_admit_named.mojo `meta_carrier_renew`).
    # Empty for every entry without a nested search (no allocation).
    var sources: List[Int]
    # Lane p3-e0 (THE OWNED CLONES): the handles of the plan entries this entry OWNS and releases with itself
    # (`meta_plan_release`): the nested META plans a C admission cloned for it (core/meta_admit.mojo
    # `meta_nested_of_state`), so the caller may free its nested handle at once. Empty for every entry the Python
    # admission mints (its nested entries are released by their own capsules, kept in the owner's pins).
    var owned: List[Int]
    # Lane nested-meta (P3 a3): THE NESTED LENT ARRAYS, the float32 words of each nested estimator's lent arrays (its
    # aux, D11) this entry OWNS (`meta_plan_lend`): a nested plan with `lent_index` i names buffer i - 1 by address
    # (`MemberPlan.lent`), so every state NEW makes from this entry, every unit and fold copy of its plans, lends
    # them without a copy; freed with the entry (after the META's FREE); a deep copy re-points its plans at its own
    # copies (`_plan_clone_one`). Empty for every entry without.
    var lent: List[List[Float32]]
    # Lane meta-cross (wave 6), THE NESTED META OF THE OTHER LIBRARY: `library` the word of the library whose code
    # minted this entry (core/member_state_table.mojo MEMBER_STATE_LIBRARY; the store is one process-wide slot shared
    # by name, so an entry another library minted is never copied or released here: `meta_plan_clone` refuses it,
    # `_plan_nested_meta` never walks into it); `foreign` pairs (nested index u, C state handle H) for each nested
    # META of THIS entry that is the other library's: H is that library's unfitted copy (made by its
    # mojolearn_estimator_clone, core/column_forward.mojo `column_forward_clone`), plan u carries H's member, route and
    # NEW words, and the entry OWNS H: `meta_plan_release` frees it there (`column_forward_free`), `meta_plan_clone`
    # clones it there again. Empty for every other entry (no allocation).
    var library: Int
    var foreign: List[Int]
    # Lane w32-meta, THE NESTED CV SPLITTER: triples (nested index u, plan word w, splitter spec handle h) for each
    # nested x_linear CV leaf whose `cv` is a splitter: plan u's word w is -h, which the member's own split path reads
    # (x_linear/xlinear_member.mojo `_cv_sides`), so every fold, unit and refit fit of it splits its own rows by the
    # nested estimator's cv, as scikit-learn's clone of it does. The entry OWNS each h (minted by core/meta_admit.mojo
    # `meta_nested_cv`, adopted by `meta_plan_specs`): `meta_plan_release` releases them, a deep copy mints its own
    # (`_plan_specs_clone`). Empty for every other entry (no allocation).
    var specs: List[Int]
    # Lane w931a: the plan's META_ADOPTS_* form (`meta_plan_adopts`), and, for a NESTED plan of such a form, the fitted
    # estimators it was given, which every state NEW makes from the entry adopts (`meta_plan_give`, `_given_new`)
    var adopts: Int
    var given: MetaGiven

    def __init__(out self):
        self.generation = 0
        self.live = False
        self.owned = List[Int]()
        self.specs = List[Int]()
        self.lent = List[List[Float32]]()
        self.library = -1
        self.foreign = List[Int]()
        self.plans = List[MemberPlan]()
        self.weights = List[Float64]()
        self.stack_kinds = List[Int]()
        self.masks = List[Int]()
        self.words = List[Float64]()
        self.fold_train = List[List[Int32]]()
        self.fold_test = List[List[Int32]]()
        self.metric = MetricRoute(entry_ref_unresolved().call, False, False)
        self.split = MselSplitSpec()
        self.cluster = entry_ref_unresolved()
        self.label_words = List[String]()
        self.search_kept = List[Int]()
        self.search_from = List[Int]()
        self.kepts = List[List[Int]]()
        self.answers = List[MemberLabels]()
        self.frozen_read = List[List[MemberLabels]]()
        self.x_refusal = String("")
        self.other = MselOtherTier()
        self.seeded = List[SeedFitWords]()
        self.seeded_refit = List[SeedFitWords]()
        self.seeded_folds = 0
        self.seeded_block = 0
        self.seed_specs = List[SeedSpec]()
        self.seed_streams = List[Int]()
        self.rfe_run = ClsRunPlan(entry_ref_unresolved(), False, False, False, False, False)
        self.refusal = String("")
        self.refusal_late = False
        self.rfe_hops = List[Float64]()
        self.rfe_door = String("")
        self.rfe_door_at = 0
        self.rfe_weights = String("")
        self.bag_targets = List[Int]()
        self.bag_params = List[List[Float64]]()
        self.sources = List[Int]()
        self.adopts = META_ADOPTS_NONE
        self.given = MetaGiven()


struct MetaPlanStore(Defaultable, Movable):
    var synchronization: List[Int64]
    var chunks: List[List[MetaPlanSlot]]
    var free: List[Int]
    var count: Int

    def __init__(out self):
        self.synchronization = List[Int64](length=2, fill=0)
        self.chunks = List[List[MetaPlanSlot]]()
        self.free = List[Int]()
        self.count = 0


# V2 (lane p3-e0): MetaPlanSlot gained `owned`; a new name, so no binary built with the V1 slot layout (a Python
# image and the C library share the store by name in one process) ever shares this store (THE RULE,
# core/shared_slot.mojo).
# V3 (lane p3-e0b, audit-p3-e1d SHARED NEED 7): MetaPlanSlot gained `rfe_door`, `rfe_door_at`, `rfe_weights`, and
# (lane p3-e0b) `bag_targets`.
# V6 (lane meta-cross, wave 6): MetaPlanSlot gained `library` and `foreign` (THE NESTED META OF THE OTHER LIBRARY).
# V8 (lane w22-meta): MetaPlanSlot gained `bag_params` (THE GENERAL BAGGING ROUTE's per-member seeded words) and
# `sources` (THE NESTED SEARCH RENEW's search handles).
# V9 (lane w32-meta): MetaPlanSlot gained `specs` (THE NESTED CV SPLITTER's owned splitter spec handles).
comptime _PLANS = SharedSlot[MetaPlanStore, "MojolearnEnsembleMemberPlanStoreV19", 19]  # V19 (lane w974: MetaPlanSlot.kepts); V18 (lane w971: MetaPlanSlot.search_from, answers, frozen_read); V17 (lane w941a: MetaPlanSlot.search_kept); V16 (lane w931a: MetaPlanSlot.adopts and given); V15 (2026-12-24: the plan grew with the parameter audit, lanes w845 and w848); V14 (2026-12-22: MemberPlan gained log_proba_op / _query / _dtype, lane w695b); V13 (2026-12-22: SchemaValue gained the text-column view, lane w663); V12: a struct the plan slots hold changed layout with the feature-selector and array-parameter merges (2026-12-21; check_hand_numbers hashes held structs); V11: MetaPlanSlot.seed_specs, seed_streams (2026-12-16, the seed of every nested fit); V10: MetaPlanSlot.seeded (2026-12-16, the seed of every fit of an estimator given a RandomStream); V7: MemberPlan.cw_given became MemberCwGiven (lane core-owed-f: a float64 table for the float64 readers); V5: MemberPlan's call_options / cw_given / lent words and MetaPlanSlot.lent (lane nested-meta, 2026-12-09); V4: the nested fit options (audit doors-meta G)
comptime _PlanSlotPtr = MutPointer[MetaPlanSlot, MutUntrackedOrigin]


def _plan_slot_address(index: Int) raises -> Int:
    var store = _PLANS.get_or_create_ptr()
    return Int(store[].chunks[index // _CHUNK].unsafe_ptr()) + (index % _CHUNK) * size_of[MetaPlanSlot]()


def meta_plan_mint(var plans: List[MemberPlan], var weights: List[Float64], var stack_kinds: List[Int],
                   var masks: List[Int]) raises -> Int:
    """UNPACK (the boundary's admission): keep the nested plans of one META
    plan; the handle goes into the META plan's words. Released by
    `meta_plan_release` (the admission's capsule)."""
    return meta_plan_mint_with(plans^, weights^, stack_kinds^, masks^, List[Float64](), List[List[Int32]](),
                               List[List[Int32]]())


def meta_plan_mint_with(var plans: List[MemberPlan], var weights: List[Float64], var stack_kinds: List[Int],
                        var masks: List[Int], var words: List[Float64], var fold_train: List[List[Int32]],
                        var fold_test: List[List[Int32]]) raises -> Int:
    """`meta_plan_mint` with the kind's settings words (THE UNIT KINDS) and
    a stack's user cv folds (int32 train / test row numbers per fold, in
    the order the user's list gives them; empty: the int cv of the
    parameter words)."""
    # A minted slot starts whole from the default (lane w3f5-d, gate
    # 3cda8a05b3): the optional words (`split`, `metric`, `other`,
    # `cluster` / `label_words`, `rfe_run`, `refusal`) are written only by
    # the admissions that have them (`meta_plan_split` ...), so a search
    # with a user's index list (no splitter spec) read the previous
    # entry's splitter: its folds and fit count were another plan's (a
    # GridSearchCV over listed folds scored other rows, a member's inner
    # listed cv indexed rows the stale folds did not hold), depending on
    # which entry the free list handed back. One slot write per admission
    # (`_plan_mint_slot`; lane p3-e0: the entry is built here, off the lock).
    var entry = MetaPlanSlot()
    entry.plans = plans^
    entry.weights = weights^
    entry.stack_kinds = stack_kinds^
    entry.masks = masks^
    entry.words = words^
    entry.fold_train = fold_train^
    entry.fold_test = fold_test^
    return _plan_mint_slot(entry^)


def _plan_mint_slot(var entry: MetaPlanSlot) raises -> Int:
    """Keep the whole entry `entry` in a free slot (its generation bumped, marked live) and return its handle: the
    one slot write of every mint (`meta_plan_mint_with`, `meta_plan_clone`). Once per admission."""
    var store = _PLANS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var index = -1
        if len(store[].free) > 0:
            index = store[].free.pop()
        else:
            if store[].count >= _INDEX_SPAN - 1:
                raise Error("RuntimeError: mojolearn: too many live meta member plans")
            if store[].count == len(store[].chunks) * _CHUNK:
                store[].chunks.append(List[MetaPlanSlot](length=_CHUNK, fill=MetaPlanSlot()))
            index = store[].count
            store[].count += 1
        var slot = _PlanSlotPtr(unsafe_from_address=_plan_slot_address(index))
        var generation = slot[].generation + 1
        entry.generation = generation
        entry.live = True
        entry.library = MEMBER_STATE_LIBRARY  # lane meta-cross: the library whose code mints it (one word)
        slot[] = entry^
        return generation * _INDEX_SPAN + index + 1
    finally:
        shared_slot_unlock(lock)


def meta_plan_clone(handle: Int, keep: Bool = False) raises -> Int:
    """`keep` (lane w931a): the copied entries keep the fitted estimators they were given, a fitted copy each
    (`_plan_given_clone`); without it only those scikit-learn's clone keeps, a FrozenEstimator's.
    THE OWNED CLONES (lane p3-e0; docs/plans/C_LIBRARY_PASS3_SPEC.md 3.3: "the META clones the nested handle's
    unfitted specification"): a DEEP copy of the plan entry `handle` names, as a new entry, and of every nested
    META plan entry it names (a nested plan of family ENSEMBLE names its entry in params[1]): each copy's nested
    META plans name the copies, which the copy OWNS (`owned`), so releasing the returned handle releases the
    whole copied tree and nothing of the source's. The source may then be released at once (the C caller frees
    its nested handle). Raises the store's words; on a raise nothing is left minted. Once per nested META
    estimator per construction (core/meta_admit.mojo `meta_nested_of_state`), never per call."""
    var root = _plan_clone_one(handle)
    try:
        var pending: List[Int] = [root]
        var gives = List[Int]()  # pairs (copy, source) of the entries with given estimators
        while len(pending) > 0:  # driver-loop: over the copied entries (the nesting depth x the nested METAs)
            var current = pending.pop()
            var sources = _plan_nested_meta(current, gives)
            for j in range(len(sources) // 2):  # small-loop(this entry's nested META plans)
                var copy = _plan_clone_one(sources[2 * j + 1])
                try:
                    _plan_own_nested(current, sources[2 * j], copy)
                except error:
                    meta_plan_release(copy)  # not owned by any copy yet
                    raise error^
                pending.append(copy)
        for g in range(len(gives) // 2 - 1, -1, -1):  # small-loop(those entries, an inner one before its holder)
            _plan_given_clone(gives[2 * g], gives[2 * g + 1], keep)
    except error:
        meta_plan_release(root)  # with every copy made so far (each is owned by its parent copy)
        raise error^
    return root


def _plan_clone_one(handle: Int) raises -> Int:
    """A copy of the one entry `handle` names (every field; it owns nothing yet), minted as a new entry. Lane
    meta-cross: an entry another library minted is refused in words before anything is copied (its plans and pins are
    that library's; it clones them itself, through its mojolearn_estimator_clone); each nested META of the entry that
    is the other library's (`foreign`) is cloned THERE again (`_plan_foreign_clone`), so the copy owns its own."""
    var store = _PLANS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    var entry = MetaPlanSlot()
    var minted_by = MEMBER_STATE_LIBRARY
    shared_slot_lock(lock)
    try:
        var source = _PlanSlotPtr(unsafe_from_address=_plan_live_address(handle, store[].count))
        minted_by = source[].library  # read first: another library's entry is not copied (one word)
        if minted_by == MEMBER_STATE_LIBRARY:
            # (lane w41-audit, w39's doubt) the by-value fields `metric` (MetricRoute), `split` (MselSplitSpec),
            # `cluster` (EntryRef), `other` (MselOtherTier) and `rfe_run` (ClsRunPlan) own nothing: function addresses
            # (NativeDescriptorCall), flags, words and texts, no destructor and no pin (a pin lives in ClsBorrowed, built
            # per run). Copying them releases nothing twice; what the entry OWNS (owned, specs, foreign, lent) is
            # re-pointed below
            entry = source[].copy()
    finally:
        shared_slot_unlock(lock)
    if minted_by != MEMBER_STATE_LIBRARY:
        raise Error(String(META_PLAN_OTHER_LIBRARY) + String(minted_by) + ")")
    entry.owned = List[Int]()
    if len(entry.given.states) > 0:  # lane w931a: the source's fitted states are never the copy's (`_plan_given_clone`)
        entry.given = MetaGiven()
        entry.given.source = handle
    _plan_lent_point(entry)  # lane nested-meta: the copy's plans name the copy's lent words, never the source's
    _plan_specs_clone(entry)  # lane w32-meta: the copy's own splitter specs (off the store's lock: the spec store's)
    var specs = entry.specs.copy()  # released if the mint is refused (`entry` moves into the slot)
    if len(entry.foreign) == 0:
        try:
            return _plan_mint_slot(entry^)
        except error:
            _plan_specs_free(specs)
            raise error^
    try:
        _plan_foreign_clone(entry)  # off the store's lock: the other library's clone takes its own locks
    except error:
        _plan_specs_free(specs)
        raise error^
    var made = entry.foreign.copy()  # the clones, freed there if the mint is refused (`entry` moves into the slot)
    try:
        return _plan_mint_slot(entry^)
    except error:
        _plan_foreign_free(made)
        _plan_specs_free(specs)
        raise error^


def _plan_specs_clone(mut entry: MetaPlanSlot) raises:
    """THE NESTED CV SPLITTER (lane w32-meta): each triple (u, w, h) of `entry.specs` (a copy's, still naming the
    SOURCE's specs) replaced by (u, w, h2), h2 a new spec store entry holding a copy of h's spec, and plan u's word w
    set to -h2, so the copy and the source each release only their own. On a raise the specs made so far are released
    and `entry.specs` is empty. Once per nested CV splitter per clone of the entry; metadata only."""
    if len(entry.specs) == 0:
        return
    var source = entry.specs.copy()
    entry.specs = List[Int]()
    try:
        for k in range(len(source) // 3):  # small-loop(this entry's nested CV splitters)
            var u = source[3 * k]
            var w = source[3 * k + 1]
            var made = msel_spec_mint(msel_spec_copy(source[3 * k + 2]))
            entry.specs.append(u)
            entry.specs.append(w)
            entry.specs.append(made)
            if u < 0 or u >= len(entry.plans) or w < 0 or w >= len(entry.plans[u].params):
                raise Error("RuntimeError: mojolearn core: a nested cv splitter names word " + String(w) + " of member "
                    + String(u) + " of a plan entry holding " + String(len(entry.plans)))
            entry.plans[u].params[w] = -Float64(made)
    except error:
        _plan_specs_free(entry.specs)
        entry.specs = List[Int]()
        raise error^


def _plan_specs_free(specs: List[Int]):
    """Release each splitter spec of triples `specs` (u, w, h) (THE NESTED CV SPLITTER). Never raises; a handle
    already gone is left (the spec store's generation check)."""
    for k in range(len(specs) // 3):  # small-loop(an entry's nested CV splitters)
        msel_spec_release(specs[3 * k + 2])


def meta_plan_specs(handle: Int, triples: List[Int]) raises:
    """THE NESTED CV SPLITTER (lane w32-meta; core/meta_admit.mojo `meta_admit_plan`): entry `handle` owns the
    splitter specs of `triples` (nested index u, plan word w, spec handle h; plan u's word w is already -h), released
    with it by `meta_plan_release` and copied by `meta_plan_clone`. Once per admission holding one."""
    var store = _PLANS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var entry = _PlanSlotPtr(unsafe_from_address=_plan_live_address(handle, store[].count))
        for i in range(len(triples)):  # small-loop(the nested CV splitters: triples)
            entry[].specs.append(triples[i])
    finally:
        shared_slot_unlock(lock)


#: The words of a plan store entry another Mojolearn library minted, asked to be copied here (lane meta-cross): never
#: reached by a META this library holds (its foreign nested METAs are cloned by their own library), so a caller that
#: meets it walked into another library's plan.
comptime META_PLAN_OTHER_LIBRARY = (
    "RuntimeError: mojolearn core: a meta-estimator's plan entry was made by another Mojolearn library in this process"
    " and is copied only by that library (its mojolearn_estimator_clone); library word "
)
#: The words of a META member state another Mojolearn library minted, reached by this library's code (lane meta-cross,
#: `_held`): its member runs in its own library (a nested META of that library is called through that library's
#: member entry), so a caller that meets this walked into another library's state.
comptime META_STATE_OTHER_LIBRARY = (
    "RuntimeError: mojolearn core: this meta-estimator member state was made by another Mojolearn library in this"
    " process and is read only through that library's member entry; library word "
)


def _plan_foreign_clone(mut entry: MetaPlanSlot) raises:
    """THE NESTED META OF THE OTHER LIBRARY (lane meta-cross): each pair (u, H) of `entry.foreign` (a copy's, still
    naming the SOURCE's states) replaced by (u, H2), H2 the other library's clone of H (core/column_forward.mojo
    `column_forward_clone`: its mojolearn_estimator_clone), and plan u given H2's member, route and NEW words (read from
    the state table entry that library minted, as a foreign leaf's are). On a raise the clones made so far are freed
    there and `entry.foreign` is empty. Once per foreign nested META per clone of the entry; metadata only."""
    var source = entry.foreign.copy()
    entry.foreign = List[Int]()
    try:
        for k in range(len(source) // 2):  # small-loop(this entry's foreign nested METAs)
            var u = source[2 * k]
            var held = member_state_find(source[2 * k + 1])
            var made = column_forward_clone(held[].library, source[2 * k + 1])
            entry.foreign.append(u)
            entry.foreign.append(made)
            var clone = member_state_find(made)
            if u < 0 or u >= len(entry.plans):
                raise Error("RuntimeError: mojolearn core: a foreign nested meta-estimator names member " + String(u)
                    + " of a plan entry holding " + String(len(entry.plans)))
            entry.plans[u].member = clone[].plan.member
            entry.plans[u].route = clone[].plan.route
            entry.plans[u].params = clone[].plan.params.copy()
    except error:
        _plan_foreign_free(entry.foreign)
        entry.foreign = List[Int]()
        raise error^


def _plan_foreign_free(foreign: List[Int]):
    """Free each foreign nested META state of pairs `foreign` (u, H) in the library that made it
    (core/column_forward.mojo `column_forward_free`: its mojolearn_member_free). Never raises; a state already gone
    is left. Once per foreign nested META per release."""
    for k in range(len(foreign) // 2):  # small-loop(an entry's foreign nested METAs)
        var h = foreign[2 * k + 1]
        try:
            var held = member_state_find(h)
            column_forward_free(held[].library, held[].family, h)
        except:
            pass


def meta_plan_adopt_foreign(handle: Int, pairs: List[Int]) raises:
    """THE NESTED META OF THE OTHER LIBRARY (lane meta-cross; core/meta_admit.mojo `meta_admit_plan`): entry `handle`
    owns the other library's states of `pairs` (nested index u, C state handle H), freed with it by
    `meta_plan_release` and cloned there by `meta_plan_clone`; `_plan_nested_meta` never walks plan u. Once per
    admission holding one."""
    var store = _PLANS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var entry = _PlanSlotPtr(unsafe_from_address=_plan_live_address(handle, store[].count))
        for i in range(len(pairs)):  # small-loop(the foreign nested METAs: pairs)
            entry[].foreign.append(pairs[i])
    finally:
        shared_slot_unlock(lock)


def meta_plan_foreign(handle: Int) raises -> List[Int]:
    """The pairs (nested index u, the other library's C state H) entry `handle` owns (lane meta-cross), copied. A
    read for a caller that re-makes a nested META from its plan (a search's per-fit candidates over such a base)."""
    var store = _PLANS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        return _PlanSlotPtr(unsafe_from_address=_plan_live_address(handle, store[].count))[].foreign.copy()
    finally:
        shared_slot_unlock(lock)


def _plan_lent_point(mut entry: MetaPlanSlot):
    """Each nested plan of `entry` with lent words (`lent_index` i) names the address of `entry.lent[i - 1]`: the
    words this entry owns. A List's words stay where they are when the entry moves into its slot, so the address
    holds for the entry's life. Once per mint or copy of an entry with lent words; one compare per plan otherwise."""
    for u in range(len(entry.plans)):  # small-loop(the entry's nested plans)
        var i = entry.plans[u].lent_index
        if i > 0 and i <= len(entry.lent):
            entry.plans[u].lent = Int(entry.lent[i - 1].unsafe_ptr())


def meta_plan_lend(handle: Int, var lent: List[List[Float32]]) raises:
    """THE NESTED LENT ARRAYS (lane nested-meta P3 a3; core/meta_admit.mojo `meta_admit_plan`): entry `handle` owns
    `lent` (each nested estimator's lent array words, in its plans' `lent_index` order) and its plans name them
    (`_plan_lent_point`). Freed with the entry. Once per admission with lent words."""
    var store = _PLANS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var entry = _PlanSlotPtr(unsafe_from_address=_plan_live_address(handle, store[].count))
        entry[].lent = lent^
        _plan_lent_point(entry[])
    finally:
        shared_slot_unlock(lock)


def _plan_nested_meta(handle: Int, mut gives: List[Int]) raises -> List[Int]:
    """The nested META plans of entry `handle`: pairs (nested index, the entry handle its params[1] names), and, when the
    entry is a copy of one with given estimators, the pair (`handle`, that one) appended to `gives` (lane w931a). An
    IterativeImputer plan (kind word META_ITERIMP) is walked when its word 1 names its own entry (lane w35-core:
    core/meta_iterimp_words.mojo II_OWNER_STORE; was never walked, so a copy of a holder with such a step, a Pipeline or a
    search candidate over an IterativeImputer whose estimator is a meta-estimator, named the SOURCE's entry and owned
    nothing: freed under it with the source); its word 1 is 0 over a leaf that owns nothing. Lane meta-cross: a
    nested META of the other library (`foreign`: its params[1] names an entry THAT library minted) is never walked:
    `_plan_clone_one` clones it there (one compare per nested plan against the foreign pairs, none when empty)."""
    var store = _PLANS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    var pairs = List[Int]()
    shared_slot_lock(lock)
    try:
        var entry = _PlanSlotPtr(unsafe_from_address=_plan_live_address(handle, store[].count))
        for u in range(len(entry[].plans)):  # small-loop(the entry's nested plans)
            if _plan_is_foreign(entry[].foreign, u):
                continue
            if (entry[].plans[u].family == MEMBER_FAMILY_ENSEMBLE and len(entry[].plans[u].params) >= 2
                    and Int(entry[].plans[u].params[1]) != 0):
                pairs.append(u)
                pairs.append(Int(entry[].plans[u].params[1]))
        if entry[].given.source != 0:
            gives.append(handle)
            gives.append(entry[].given.source)
    finally:
        shared_slot_unlock(lock)
    return pairs^


def _plan_is_foreign(foreign: List[Int], u: Int) -> Bool:
    """Nested plan `u` is one of the pairs (u, H) of `foreign` (lane meta-cross). A scan of a handful of words."""
    for k in range(len(foreign) // 2):  # small-loop(an entry's foreign nested METAs)
        if foreign[2 * k] == u:
            return True
    return False


def _plan_own_nested(handle: Int, u: Int, copy: Int) raises:
    """Entry `handle`'s nested plan `u` names the copied entry `copy`, which `handle` now owns."""
    var store = _PLANS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var entry = _PlanSlotPtr(unsafe_from_address=_plan_live_address(handle, store[].count))
        entry[].plans[u].params[1] = Float64(copy)
        entry[].owned.append(copy)
    finally:
        shared_slot_unlock(lock)


def meta_plan_sources(handle: Int, var sources: List[Int]) raises:
    """THE NESTED SEARCH RENEW (lane w22-meta; core/meta_admit.mojo `meta_admit_plan`): per nested plan of entry
    `handle`, the state handle of the search it was cloned from (0: none). Copied with the entry by `meta_plan_clone`.
    Once per construction of a meta-estimator with a nested search."""
    var store = _PLANS.get_or_create_ptr()
    var address = _plan_lookup(handle)
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        _PlanSlotPtr(unsafe_from_address=address)[].sources = sources^
    finally:
        shared_slot_unlock(lock)


def meta_plan_search_sources(handle: Int) raises -> List[Int]:
    """THE NESTED SEARCH RENEW (lane w22-meta): pairs (nested index u, search state handle) of entry `handle`'s nested
    plans that are searches cloned from a state (`meta_plan_sources`), in nested order; empty for none. One locked read
    per carrier fit."""
    var store = _PLANS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    var pairs = List[Int]()
    shared_slot_lock(lock)
    try:
        var entry = _PlanSlotPtr(unsafe_from_address=_plan_live_address(handle, store[].count))
        for u in range(min(len(entry[].sources), len(entry[].plans))):  # small-loop(the entry's nested plans)
            if entry[].sources[u] <= 0 or entry[].plans[u].family != MEMBER_FAMILY_ENSEMBLE:
                continue  # (a negative word: `meta_plan_selector_state`)
            if len(entry[].plans[u].params) < 1:
                continue
            var kind = Int(entry[].plans[u].params[0])
            if kind == META_SEARCH_CLASSIFIER or kind == META_SEARCH_REGRESSOR:
                pairs.append(u)
                pairs.append(entry[].sources[u])
    finally:
        shared_slot_unlock(lock)
    return pairs^


def meta_plan_wrapped(handle: Int, mut foreign: Int) raises -> MemberPlan:
    """THE IMPUTER'S OWN ENTRY (lane w35-core; core/meta_iterimp_words.mojo II_OWNER_STORE): entry `handle`'s one nested
    plan, the supplied estimator's as this entry holds it NOW (a copy's cv splitter spec word, nested copy and foreign
    clone are the copy's own: `meta_plan_clone`), and `foreign` set to the other library's state of its pair (0, H),
    0 for none. One locked read per IterativeImputer NEW (x_prep/meta_iterimp_owner.mojo `_new`)."""
    var store = _PLANS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var entry = _PlanSlotPtr(unsafe_from_address=_plan_live_address(handle, store[].count))
        if len(entry[].plans) != 1:
            raise Error("member ABI: an IterativeImputer's plan entry holds its one estimator, not "
                + String(len(entry[].plans)) + " plans")
        foreign = 0
        for k in range(len(entry[].foreign) // 2):  # small-loop(the entry's one foreign pair at most)
            if entry[].foreign[2 * k] == 0:
                foreign = entry[].foreign[2 * k + 1]
        return entry[].plans[0].copy()
    finally:
        shared_slot_unlock(lock)


def meta_plan_nested_carriers(handle: Int) raises -> List[Int]:
    """THE NESTED SEARCH RENEW, CARRIERS DEEP (lane w24-audit; ensemble/meta_admit_named.mojo `meta_carrier_renew`):
    four words each (the plan store entry its params[1] names, its kind word, its index in the entry, its NEW word 3: a
    Pipeline's marks) of entry `handle`'s nested plans that are themselves carriers of a nested search (NEW word 5 META_PARAM_RENEW_NESTED, never a search or
    an RFE; another library's nested META is not walked). In a copy made by `meta_plan_clone` each named entry is the
    copy's own, so renewing its nested searches touches nothing of the source's. One locked read per nested carrier per
    carrier fit."""
    var store = _PLANS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    var pairs = List[Int]()
    shared_slot_lock(lock)
    try:
        var entry = _PlanSlotPtr(unsafe_from_address=_plan_live_address(handle, store[].count))
        for u in range(len(entry[].plans)):  # small-loop(the entry's nested plans)
            if _plan_is_foreign(entry[].foreign, u) or not meta_carrier_renews(entry[].plans[u]):
                continue
            pairs.append(Int(entry[].plans[u].params[1]))
            pairs.append(Int(entry[].plans[u].params[0]))
            pairs.append(u)
            pairs.append(Int(entry[].plans[u].params[META_PARAM_KIND_RENEW]))  # (a carrier has every word)
    finally:
        shared_slot_unlock(lock)
    return pairs^


def meta_plan_nested_renew(handle: Int, u: Int, plan: MemberPlan, mask: Int) raises:
    """THE NESTED SEARCH RENEW (lane w22-meta; ensemble/meta_admit_named.mojo `meta_carrier_renew`): entry `handle`'s
    nested plan `u` (a nested search's clone, in the copy of the carrier's entry: the search's plan at construction) becomes
    `plan`, the search admitted again for this fit (its own plan store entry, which `handle` now owns), with its kind
    mask `mask`; the stale clone's entry is released (it was owned by `handle`). Raises the store's words, or when
    plan `u` is no nested META clone this entry owns; on a raise nothing changed. Once per nested search per carrier
    fit."""
    var store = _PLANS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    var fresh = Int(plan.params[1]) if len(plan.params) >= 2 else 0
    var stale = 0
    var hops = List[Float64]()
    shared_slot_lock(lock)
    try:
        var entry = _PlanSlotPtr(unsafe_from_address=_plan_live_address(handle, store[].count))
        if (u < 0 or u >= len(entry[].plans) or entry[].plans[u].family != MEMBER_FAMILY_ENSEMBLE
                or len(entry[].plans[u].params) < 2 or fresh == 0):
            raise Error("member ABI: a renewed nested search names no nested meta plan " + String(u) + " of its carrier")
        stale = Int(entry[].plans[u].params[1])
        var at = -1
        for i in range(len(entry[].owned)):  # small-loop(the entries this carrier owns: its nested METAs)
            if entry[].owned[i] == stale:
                at = i
        if at < 0:
            raise Error("member ABI: a renewed nested search's stale clone is not owned by its carrier")
        entry[].owned[at] = fresh
        # lane w695b: the renewed plan is the same nested class as the stale one (a search admitted again for this
        # fit), so it keeps the stale plan's own predict_log_proba words (set where the carrier was admitted,
        # ensemble/meta_admit.mojo `meta_admit_plan`); a freshly minted search plan holds none. Three integer copies
        # per renewal, once per carrier fit
        var renewed = plan.copy()
        renewed.log_proba_op = entry[].plans[u].log_proba_op
        renewed.log_proba_query = entry[].plans[u].log_proba_query
        renewed.log_proba_dtype = entry[].plans[u].log_proba_dtype
        renewed.answers_sparse = entry[].plans[u].answers_sparse
        entry[].plans[u] = renewed^
        entry[].masks[u] = mask
        hops = entry[].rfe_hops.copy()
    finally:
        shared_slot_unlock(lock)
    if len(hops) > 1:
        # lane w983: an RFE's: the tree its getter's path ends in computes the importances the rounds read (it ends in one
        # or it does not: `meta_plan_leaf_importances` writes only the word of a tree)
        _ = meta_plan_leaf_importances(plan, hops)
    meta_plan_release(stale)  # off the store's lock: the release takes it


def meta_plan_selector_mark(handle: Int, state: Int) raises:
    """Entry `handle`, the clone of an RFECV's or a SequentialFeatureSelector's plan nested in another meta-estimator (lane
    w1001), keeps the C state it was cloned from, whose cross-validation each fit of that meta-estimator admits again
    (model_selection/meta_admit_search.mojo `meta_selector_carrier`): in `sources`, where plan 1, the carrier search, would
    have its own, as a negative word. Once per such nested selector per construction."""
    var store = _PLANS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var entry = _PlanSlotPtr(unsafe_from_address=_plan_live_address(handle, store[].count))
        while len(entry[].sources) < 2:  # small-loop(the selector's two plans)
            entry[].sources.append(0)
        entry[].sources[1] = -state
    finally:
        shared_slot_unlock(lock)


def meta_plan_selector_state(handle: Int) raises -> Int:
    """The state `meta_plan_selector_mark` kept with entry `handle`; 0 for none. One locked read."""
    var store = _PLANS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var entry = _PlanSlotPtr(unsafe_from_address=_plan_live_address(handle, store[].count))
        return -entry[].sources[1] if len(entry[].sources) > 1 and entry[].sources[1] < 0 else 0
    finally:
        shared_slot_unlock(lock)


def meta_plan_members_set(handle: Int, first: Int, plans: List[MemberPlan], masks: List[Int], counts: List[Int]) raises:
    """Entry `handle`'s nested plans from `first` on become `plans`, each a meta-estimator admitted for this fit with a plan
    store entry of its own, which `handle` now owns; the ones they replace are released (lane w1001). Two uses, on the copy
    of a carrier's entry its fit renews: a nested RFECV's or SequentialFeatureSelector's cross-validation (plan 1), and THE
    OUTPUT PLANS of a nested MultiOutputClassifier (`meta_state_output_plans`), one an output, with how many classes each
    was admitted on (`counts`, kept as `search_from`). On a raise nothing changed. Once per such estimator per fit."""
    if len(plans) == 0 or len(plans) != len(masks):
        raise Error("member ABI: the plans set in a meta plan entry come with one mask each")
    var store = _PLANS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    var stale = List[Int]()
    shared_slot_lock(lock)
    try:
        var entry = _PlanSlotPtr(unsafe_from_address=_plan_live_address(handle, store[].count))
        if first < 0 or first > len(entry[].plans) or len(entry[].masks) != len(entry[].plans):
            raise Error("member ABI: the plans set in a meta plan entry follow the ones it holds")
        var like = entry[].plans[min(first, len(entry[].plans) - 1)].copy()  # (its class's own words: `meta_plan_nested_renew`)
        while len(entry[].plans) > first:  # small-loop(the plans replaced)
            var gone = entry[].plans.pop()
            _ = entry[].masks.pop()
            var named = Int(gone.params[1]) if gone.family == MEMBER_FAMILY_ENSEMBLE and len(gone.params) > 1 else 0
            for i in range(len(entry[].owned) if named != 0 else 0):  # small-loop(the entries this one owns)
                if entry[].owned[i] == named:
                    _ = entry[].owned.pop(i)
                    stale.append(named)
                    break
        for p in range(len(plans)):  # small-loop(the plans set)
            var plan = plans[p].copy()
            if first == 0:
                plan.log_proba_op = like.log_proba_op
                plan.log_proba_query = like.log_proba_query
                plan.log_proba_dtype = like.log_proba_dtype
                plan.answers_sparse = like.answers_sparse
            entry[].owned.append(Int(plan.params[1]))
            entry[].plans.append(plan^)
            entry[].masks.append(masks[p])
        if len(counts) > 0:
            entry[].search_from = counts.copy()
    finally:
        shared_slot_unlock(lock)
    for i in range(len(stale)):  # small-loop(the replaced entries)
        meta_plan_release(stale[i])  # off the store's lock: the release takes it


def meta_plan_adopt(handle: Int, owned: List[Int]) raises:
    """THE OWNED CLONES (lane p3-e0): entry `handle` owns the entries `owned` (core/meta_admit.mojo: the nested
    META clones its admission made before minting it), released with it by `meta_plan_release`. Once per
    admission."""
    var store = _PLANS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var entry = _PlanSlotPtr(unsafe_from_address=_plan_live_address(handle, store[].count))
        for i in range(len(owned)):  # small-loop(the nested META clones)
            entry[].owned.append(owned[i])
    finally:
        shared_slot_unlock(lock)


def meta_plan_words(handle: Int) raises -> List[Float64]:
    """Lane w28-compose: a minted plan entry's kind words, copied (a nested ColumnTransformer by name's entry words,
    read by its carrier's fit-time admission). Once per such fit."""
    var store = _PLANS.get_or_create_ptr()
    var address = _plan_lookup(handle)
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    var out = List[Float64]()
    try:
        out = _PlanSlotPtr(unsafe_from_address=address)[].words.copy()
    finally:
        shared_slot_unlock(lock)
    return out^


def meta_plan_words_set(handle: Int, words: List[Float64]) raises:
    """Lane w28-compose: a minted plan entry's kind words replaced by words of the same length (a nested
    ColumnTransformer's columns by name resolved from its carrier fit's feature names), copied into every state NEW makes
    from it (the carrier's fit makes the nested state after its admission). Once per such fit."""
    var store = _PLANS.get_or_create_ptr()
    var address = _plan_lookup(handle)
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var entry = _PlanSlotPtr(unsafe_from_address=address)
        if len(entry[].words) != len(words):
            raise Error("member ABI: a plan entry's renewed kind words must keep their length")
        entry[].words = words.copy()
    finally:
        shared_slot_unlock(lock)


def meta_plan_split(handle: Int, spec: MselSplitSpec) raises:
    """UNPACK (a stack's, a calibration's or a search's admission, lanes
    mf-split4, mf-split5): THE SPLITTER CV of a minted plan entry, copied
    into every state NEW makes from it."""
    var store = _PLANS.get_or_create_ptr()
    var address = _plan_lookup(handle)
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var entry = _PlanSlotPtr(unsafe_from_address=address)
        entry[].split = spec.copy()
    finally:
        shared_slot_unlock(lock)


def meta_plan_metric(handle: Int, route: MetricRoute) raises:
    """UNPACK (THE SEARCH KIND's admission): the metric program route of a
    minted plan entry, copied into every state NEW makes from it."""
    var store = _PLANS.get_or_create_ptr()
    var address = _plan_lookup(handle)
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        _PlanSlotPtr(unsafe_from_address=address)[].metric = route
    finally:
        shared_slot_unlock(lock)


def meta_plan_metric_other(handle: Int, var other: MselOtherTier) raises:
    """UNPACK (THE SEARCH KIND's admission, lane mf-r9d): the other
    numeric_mode tier of a minted plan entry (its metric route, its cluster
    entry and the candidates' host flags; core/msel_search_run.mojo
    `MselOtherTier`), copied into every state NEW makes from it."""
    var store = _PLANS.get_or_create_ptr()
    var address = _plan_lookup(handle)
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        _PlanSlotPtr(unsafe_from_address=address)[].other = other^
    finally:
        shared_slot_unlock(lock)


def meta_plan_metric_kernels(handle: Int, var kernels: List[EntryRef], var kernel_ok: List[UInt8],
                             own_score: Bool) raises:
    """UNPACK (THE SEARCH KIND's admission, lane w3f3-c): per candidate the
    default-option metric kernels' entry (core/msel_search_run.mojo
    `MselOtherTier.kernels`) and whether the one scorer is the class's own
    score, written into the plan entry's tier record after
    `meta_plan_metric_other` (which replaces that record whole)."""
    var store = _PLANS.get_or_create_ptr()
    var address = _plan_lookup(handle)
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        _PlanSlotPtr(unsafe_from_address=address)[].other.kernels = kernels^
        _PlanSlotPtr(unsafe_from_address=address)[].other.kernel_ok = kernel_ok^
        _PlanSlotPtr(unsafe_from_address=address)[].other.own_score = own_score
    finally:
        shared_slot_unlock(lock)


def meta_plan_search_labels(handle: Int, cluster: EntryRef, var label_words: List[String]) raises:
    """UNPACK (THE SEARCH KIND's admission, lane mf-cluster5): the metrics
    image's cluster label-pair entry (core/metrics_cluster_table.mojo,
    resolved once; its image pinned by the admission) and the fit's labels'
    reprs by class code, copied into every state NEW makes from it."""
    var store = _PLANS.get_or_create_ptr()
    var address = _plan_lookup(handle)
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var entry = _PlanSlotPtr(unsafe_from_address=address)
        entry[].cluster = cluster
        entry[].label_words = label_words^
    finally:
        shared_slot_unlock(lock)


def meta_plan_search_kept(handle: Int, kept: List[Int]) raises:
    """UNPACK (THE SEARCH KIND's fit admission, model_selection/meta_admit_search.mojo `_frozen_labels`; lane w941a): how many
    classes the fit's codes are of and the place of each of the frozen classifier's among them, copied into every state NEW
    makes from the plan. Written only for a y with a class that classifier never saw (a plan is one admission's, so it
    starts empty)."""
    var store = _PLANS.get_or_create_ptr()
    var address = _plan_lookup(handle)
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        _PlanSlotPtr(unsafe_from_address=address)[].search_kept = kept.copy()
    finally:
        shared_slot_unlock(lock)


def meta_plan_kepts(handle: Int, kepts: List[List[Int]]) raises:
    """UNPACK (THE SEARCH KIND's fit admission, model_selection/meta_admit_search.mojo `_candidates_semi`; lane w974): where
    the label -1 stands among the classes of each output of the fit's y (core/meta_words.mojo `meta_unlabelled_kept`), copied
    into every state NEW makes from the plan. Written only where a candidate asks it and y holds -1."""
    var store = _PLANS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        _PlanSlotPtr(unsafe_from_address=_plan_live_address(handle, store[].count))[].kepts = kepts.copy()
    finally:
        shared_slot_unlock(lock)


def meta_plan_fold_plan(handle: Int, var plan: MemberPlan, mask: Int) raises:
    """THE FIT-TIME ADMISSION of a CalibratedClassifierCV(ensemble=False) (its entry `handle`, copied for this fit) whose
    estimator, over a search, knows other classes than y (lane w973; ensemble/meta_admit_named.mojo `meta_calibrated_folds`):
    scikit-learn's cross_val_predict codes y before it fits the folds' estimators, and the last one is fitted on y as given,
    so their searches choose and score by different labels: `plan`, admitted on codes, is the plan of the folds' units,
    beside the base plan. The entry owns it (the caller adopted it). Once per such fit."""
    var store = _PLANS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var entry = _PlanSlotPtr(unsafe_from_address=_plan_live_address(handle, store[].count))
        if len(entry[].plans) != 1 or len(entry[].masks) != 1:
            raise Error("member ABI: a CalibratedClassifierCV member takes one plan more for its folds")
        entry[].plans.append(plan^)
        entry[].masks.append(mask)
    finally:
        shared_slot_unlock(lock)


def meta_plan_fold_drop(handle: Int) raises:
    """Entry `handle` (a CalibratedClassifierCV's, copied for this fit) without the folds' plan of an earlier fit
    (`meta_plan_fold_plan`): it was admitted on that fit's labels. Once per fit of one over a search."""
    var store = _PLANS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var entry = _PlanSlotPtr(unsafe_from_address=_plan_live_address(handle, store[].count))
        while len(entry[].plans) > 1:  # small-loop(one plan at most)
            _ = entry[].plans.pop()
        while len(entry[].masks) > 1:  # small-loop(its mask)
            _ = entry[].masks.pop()
    finally:
        shared_slot_unlock(lock)


def meta_plan_calibrates_whole(handle: Int) raises -> Bool:
    """Whether the CalibratedClassifierCV of plan entry `handle` is one of ensemble=False. One locked read, once per fit of
    one over a search."""
    var words = meta_plan_words(handle)
    return len(words) > META_CAL_ENSEMBLE and words[META_CAL_ENSEMBLE] == 0.0


def meta_plan_search_from(handle: Int, places: List[Int], known: List[MemberLabels]) raises:
    """UNPACK (THE SEARCH KIND's fit admission, model_selection/meta_admit_search.mojo `_frozen_labels`; lane w971): the
    place, among the classes `meta_plan_search_kept` counts, of each class of the codes the search is handed by the
    meta-estimator that fits it (empty: the codes are of those classes), and the classes of its frozen classifier, which
    it answers whatever y holds. Once per such admission of a search over a frozen classifier."""
    var store = _PLANS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var entry = _PlanSlotPtr(unsafe_from_address=_plan_live_address(handle, store[].count))
        entry[].search_from = places.copy()
        entry[].answers = known.copy()
    finally:
        shared_slot_unlock(lock)


struct MetaPlanParts(Movable):
    """What the comparison of a frozen classifier's classes reads of a plan store entry
    (ensemble/meta_frozen_admit.mojo): its nested plans, their masks and a stack's methods."""
    var plans: List[MemberPlan]
    var masks: List[Int]
    var stack_kinds: List[Int]
    var foreign: List[Int]  # the nested plans whose entry is the process's other library's (`MetaPlanSlot.foreign`)

    def __init__(out self):
        self.plans = List[MemberPlan]()
        self.masks = List[Int]()
        self.stack_kinds = List[Int]()
        self.foreign = List[Int]()

    def owns(self, u: Int) -> Bool:
        """Nested plan `u`'s entry, if any, is this library's. A length test where every one is."""
        return not _plan_is_foreign(self.foreign, u)


def meta_plan_parts(handle: Int) raises -> MetaPlanParts:
    """Entry `handle`'s nested plans, masks and stack methods, copied once under the store's lock. Once per fit of a
    meta-estimator over a frozen classifier, per level."""
    var out = MetaPlanParts()
    var store = _PLANS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var entry = _PlanSlotPtr(unsafe_from_address=_plan_live_address(handle, store[].count))
        out.plans = entry[].plans.copy()
        out.masks = entry[].masks.copy()
        out.stack_kinds = entry[].stack_kinds.copy()
        out.foreign = entry[].foreign.copy()
    finally:
        shared_slot_unlock(lock)
    return out^


def meta_plan_frozen_answers(plan: MemberPlan) raises -> List[MemberLabels]:
    """The classes an estimator fitted on `plan` answers whatever classes its y holds (lane w971): a FrozenEstimator's
    classifier's; those of a search over one (`answers`); those of the estimator that a Pipeline ends in or that a
    SelfTrainingClassifier or a threshold classifier is over, whose `classes_` are that estimator's in scikit-learn. None
    for any other plan, for one of the process's other library, and for a classifier fitted on class codes. One compare
    for a leaf, one locked read per meta-estimator down to the frozen one. Once per construction and per fit."""
    if plan.family != MEMBER_FAMILY_ENSEMBLE:
        return List[MemberLabels]()
    var at = plan.copy()
    for _ in range(16):  # small-loop(the estimators one inside another)
        if at.family != MEMBER_FAMILY_ENSEMBLE or len(at.params) != META_PARAM_COUNT or Int(at.params[1]) == 0:
            return List[MemberLabels]()
        var kind = Int(at.params[0])
        var last = kind == META_PIPE_CLASSIFIER
        if not (last or kind == META_FROZEN or kind == META_SEARCH_CLASSIFIER or kind == META_SELF_TRAINING
                or kind == META_FIXED_THRESHOLD or kind == META_TUNED_THRESHOLD):
            return List[MemberLabels]()
        var store = _PLANS.get_or_create_ptr()
        var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
        var inner = MemberPlan()
        shared_slot_lock(lock)
        try:
            var entry = _PlanSlotPtr(unsafe_from_address=_plan_live_address(Int(at.params[1]), store[].count))
            if entry[].library != MEMBER_STATE_LIBRARY:
                return List[MemberLabels]()
            if kind == META_SEARCH_CLASSIFIER:
                return entry[].answers.copy()
            if kind == META_FROZEN:
                if len(entry[].given.labels) != 1 or len(entry[].given.labels[0]) != 1:
                    return List[MemberLabels]()
                return entry[].given.labels[0].copy()
            if len(entry[].plans) == 0:
                return List[MemberLabels]()
            var which = len(entry[].plans) - 1 if last else 0
            inner = entry[].plans[which].copy()
        finally:
            shared_slot_unlock(lock)
        at = inner^
    return List[MemberLabels]()


#: What a nested plan ends in whose fit reads the label -1 of its y as "no label" (`meta_plan_semi`): nothing such;
#: a SelfTrainingClassifier, a LabelPropagation or a LabelSpreading, whose classes are y's without -1; a threshold
#: classifier over one; a CalibratedClassifierCV over one, whose classes are all of y's.
comptime SEMI_NONE = 0
comptime SEMI_ENDS = 1
comptime SEMI_BINARY = 2
comptime SEMI_CALIBRATED = 3


def meta_plan_semi(plan: MemberPlan, mut holder: Int) raises -> Int:
    """What `plan` ends in (SEMI_*), through the Pipelines (their last step), searches, threshold classifiers and
    MultiOutputClassifiers (each output) that hand y on as given and answer what the estimator below answers; `holder`: the
    plan store entry of the calibration it ends in. A self-training over a frozen classifier is none: that classifier's
    classes are compared with y's (ensemble/meta_frozen_admit.mojo), -1 among them. Two compares for a leaf, a locked read a
    meta-estimator. Once per construction and once per fit of the meta-estimators that hand y on."""
    var found = SEMI_ENDS
    var at = plan.copy()
    for _ in range(16):  # small-loop(the estimators one inside another)
        if at.family != MEMBER_FAMILY_ENSEMBLE:
            var reads_mark = (at.family == MEMBER_FAMILY_XNEIGHBORS
                              and (at.kind == _LP_KIND_PROPAGATION or at.kind == _LP_KIND_SPREADING))
            return found if reads_mark else SEMI_NONE
        if len(at.params) != META_PARAM_COUNT or Int(at.params[1]) == 0:
            return SEMI_NONE
        var kind = Int(at.params[0])
        if kind == META_SELF_TRAINING:
            return SEMI_NONE if len(meta_plan_frozen_answers(at)) == 1 else found
        if kind == META_CALIBRATED:
            found = SEMI_CALIBRATED
            holder = Int(at.params[1])
        elif kind == META_FIXED_THRESHOLD or kind == META_TUNED_THRESHOLD:
            found = SEMI_BINARY if found == SEMI_ENDS else found
        elif kind != META_PIPE_CLASSIFIER and kind != META_SEARCH_CLASSIFIER and kind != META_MULTI_CLASSIFIER:
            return SEMI_NONE
        var store = _PLANS.get_or_create_ptr()
        var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
        var inner = MemberPlan()
        shared_slot_lock(lock)
        try:
            var entry = _PlanSlotPtr(unsafe_from_address=_plan_live_address(Int(at.params[1]), store[].count))
            if entry[].library != MEMBER_STATE_LIBRARY or len(entry[].plans) == 0:
                return SEMI_NONE
            inner = entry[].plans[len(entry[].plans) - 1].copy()
        finally:
            shared_slot_unlock(lock)
        at = inner^
    return SEMI_NONE


def _semi_unit(plan: MemberPlan) raises -> Bool:
    """Whether a unit fitted on `plan` is handed the code -1 for a row of no label (`SEMI_ENDS`). Once per fit of a kind
    that hands y on as given; two compares for a leaf."""
    var holder = 0
    return meta_plan_semi(plan, holder) == SEMI_ENDS


#: What `kept_form` says of a nested plan: its fits are not told where the label -1 stands; they are, and their codes leave
#: -1 out; they are, and -1 is a class of their codes.
comptime KEPT_NONE = 0
comptime KEPT_ENDS = 1
comptime KEPT_ALL = 2


def kept_form(plan: MemberPlan) raises -> Int:
    """Whether the fits of `plan` ask where the label -1 stands among the classes of their y (KEPT_*; core/meta_words.mojo
    `meta_kept_tell`): a search or a calibration that ends in an estimator that reads it as no label, themselves or below
    the meta-estimators that hand y on, a MultiOutputClassifier over one. Such an estimator itself is handed codes that say
    it (a row's code is -1). Two compares for a leaf, a locked read a meta-estimator; once per fit of those that tell it."""
    if (plan.family != MEMBER_FAMILY_ENSEMBLE or len(plan.params) != META_PARAM_COUNT
            or Int(plan.params[0]) == META_SELF_TRAINING):
        return KEPT_NONE
    var holder = 0
    var semi = meta_plan_semi(plan, holder)
    if semi == SEMI_NONE:
        return KEPT_NONE
    return KEPT_ALL if semi == SEMI_CALIBRATED else KEPT_ENDS


def _plan_kept(plan: MemberPlan) raises -> List[Int]:
    """Where this fit's admission told the first search or calibration below `plan` that the label -1 stands (its entry's
    `search_kept`); empty when it told none. A locked read a meta-estimator, once per fit of a calibration over one."""
    var at = plan.copy()
    for _ in range(16):  # small-loop(the estimators one inside another)
        if at.family != MEMBER_FAMILY_ENSEMBLE or len(at.params) != META_PARAM_COUNT or Int(at.params[1]) == 0:
            break
        var kind = Int(at.params[0])
        if kind == META_SEARCH_CLASSIFIER or kind == META_CALIBRATED:
            var store = _PLANS.get_or_create_ptr()
            var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
            shared_slot_lock(lock)
            try:
                var entry = _PlanSlotPtr(unsafe_from_address=_plan_live_address(Int(at.params[1]), store[].count))
                if len(entry[].search_kept) > 0:
                    return entry[].search_kept.copy()
            finally:
                shared_slot_unlock(lock)
        elif kind != META_PIPE_CLASSIFIER and kind != META_FIXED_THRESHOLD and kind != META_TUNED_THRESHOLD:
            break
        var below = Int(at.params[1])
        if kind == META_CALIBRATED:
            at = _plan_first(below)
        else:
            at = _plan_final(below)
    return List[Int]()


def _kept_take(slot: _SlotPtr, call: _CallPtr) raises:
    """WHERE THE LABEL -1 STANDS AMONG THE CLASSES OF THIS FIT, when the meta-estimator that makes it says so
    (core/meta_words.mojo `meta_kept_tell`; lane w974), taken off the call before any other reader of its option words: over
    what the admission, which saw the whole y, wrote for every fit of the plan (a state fitted by another meta-estimator is
    fitted once). One flag test for every other fit."""
    if (call[].flags & MEMBER_FIT_OPTIONS) == 0:
        return
    var given = List[List[Int]]()
    var held = List[Int]()
    var values = List[Float32]()
    var valued = False
    var steps = MetaStepWeights()
    var words = meta_told_given(call[].params, call[].param_count, given, held, values, valued, steps)
    if words == 0:
        return
    if steps.count() > 0:
        # lane w1001: the weights of this fit's rows for steps of the Pipeline it is of, or of the ones a search fits
        if slot[].kind != META_PIPE_CLASSIFIER and slot[].kind != META_PIPE_REGRESSOR and not _search_kind(slot[].kind):
            raise Error("member ABI: the row weights of a Pipeline's steps were handed to a fit of another kind")
        slot[].step_weights = steps^
    if valued:
        # lane w983: the numbers its codes stand for, for a step below that reads y so (`meta_values_tell`)
        for c in range(call[].classes if len(values) == 0 and slot[].kind == META_PIPE_CLASSIFIER else 0):  # small-loop(the fit's classes: their codes)
            values.append(Float32(c))
        slot[].pipe_label_values = values^
    call[].param_count -= words
    call[].params += 8 * words
    if call[].param_count == 0:
        call[].params = 0
        call[].flags &= ~MEMBER_FIT_OPTIONS
    var search = slot[].kind == META_SEARCH_CLASSIFIER and len(slot[].base_plans) > 0
    var semi = ((slot[].kind == META_CALIBRATED or search) and len(slot[].base_plans) > 0
                and _semi_unit(slot[].base_plans[0]))
    if len(given) > 0:
        if semi and len(given) == 1:
            slot[].search_kept = given[0].copy() if given[0][0] != 0 else List[Int]()
        slot[].kepts = given^
    if len(held) < 3:
        return
    if held[0] == 0:
        # lane w983: of several outputs of y: for a search, or the one at the end of a Pipeline (`_fit_search_body`)
        # (or, lane w1001, each output's search of a MultiOutputClassifier: `_fit_multi`)
        if search or slot[].kind == META_PIPE_CLASSIFIER or slot[].kind == META_MULTI_CLASSIFIER:
            slot[].held_told = held^
        return
    if search:
        # THE CLASSES OF THIS FIT AMONG ITS ADMISSION'S (`meta_held_tell`): its folds and scorers read y by the admission's,
        # its units by the fit's own, as over an estimator that reads -1 as no label (`_fit_search_body`). A frozen
        # classifier below answers its own classes whatever the rows hold: nothing is told of it
        if len(slot[].search_from) > 0 or (not semi and (len(slot[].search_kept) > 0
                                                         or _unit_keeps_classes(slot[].base_plans[0]))):
            return
        slot[].search_kept = [held[0]]
        for c in range(2, len(held)):  # small-loop(the fit's classes)
            slot[].search_kept.append(held[c])
    slot[].held_told = held^


def held_form(plan: MemberPlan) raises -> Bool:
    """Whether the fits of `plan` ask which of their admission's classes their rows hold (core/meta_words.mojo
    `meta_held_tell`): a search of classifiers, or a Pipeline that ends in one, a calibration, a Voting, a Stacking or a
    Bagging over one; not a search over a frozen classifier, which answers its own classes whatever the rows hold. Two
    compares for a leaf, a locked read a meta-estimator; once per fit of those that tell it."""
    if plan.family != MEMBER_FAMILY_ENSEMBLE:
        return False
    var below: List[MemberPlan] = [plan.copy()]
    while len(below) > 0:  # small-loop(the estimators one inside another)
        var at = below.pop()
        if at.family != MEMBER_FAMILY_ENSEMBLE or len(at.params) != META_PARAM_COUNT or Int(at.params[1]) == 0:
            continue
        var kind = Int(at.params[0])
        if kind == META_SEARCH_CLASSIFIER:
            if not _unit_keeps_classes(at):
                return True
        elif kind == META_PIPE_CLASSIFIER:
            below.append(_plan_final(Int(at.params[1])))
        elif kind == META_CALIBRATED or kind == META_RFE_CLASSIFIER or kind == META_MULTI_CLASSIFIER:
            # (lane w983: an RFE hands y on, `_rfe_run`; w1001: a MultiOutputClassifier each output's, `_fit_multi`)
            below.append(_plan_first(Int(at.params[1])))
        elif _hands_own_codes(kind):
            var parts = meta_plan_parts(Int(at.params[1]))
            for u in range(len(parts.plans)):  # small-loop(its nested estimators)
                if parts.owns(u):
                    below.append(parts.plans[u].copy())
    return False


def values_form(plan: MemberPlan) raises -> Bool:
    """Whether the fits of `plan` ask what numbers their codes stand for (core/meta_words.mojo `meta_values_tell`): a
    classifier Pipeline with a step that reads y as numbers, itself or below the meta-estimators that hand their own y
    on. Not a chain, which reads y's values itself, nor below the kinds that hand codes of their own, which say them
    (`_unit_values`). One compare for a leaf, a locked read a meta-estimator."""
    if plan.family != MEMBER_FAMILY_ENSEMBLE:
        return False
    var below: List[MemberPlan] = [plan.copy()]
    while len(below) > 0:  # small-loop(the estimators one inside another)
        var at = below.pop()
        if at.family != MEMBER_FAMILY_ENSEMBLE or len(at.params) != META_PARAM_COUNT or Int(at.params[1]) == 0:
            continue
        if meta_values_asked(at):
            return True
        var kind = Int(at.params[0])
        if (kind == META_SEARCH_CLASSIFIER or kind == META_CALIBRATED or kind == META_MULTI_CLASSIFIER
                or kind == META_SELF_TRAINING or kind == META_FIXED_THRESHOLD or kind == META_TUNED_THRESHOLD
                or kind == META_RFE_CLASSIFIER):
            var parts = meta_plan_parts(Int(at.params[1]))
            for u in range(len(parts.plans)):  # small-loop(a search's candidates; else the one estimator)
                if parts.owns(u):
                    below.append(parts.plans[u].copy())
    return False


def _unit_values(slot: _SlotPtr, u: Int) raises -> List[Float32]:
    """The numbers the codes of unit `u` stand for (`values_form`), as scikit-learn hands that unit its y: this fit's own
    labels' (`pipe_label_values`) from a kind that hands its y on; the codes themselves (no word) from a kind that codes
    y first, a Voting's, a Stacking's and a Bagging's label encoder, a one-vs-rest's and a one-vs-one's 0 and 1, and the
    folds of a CalibratedClassifierCV(ensemble=False), whose cross_val_predict codes y; -1 and 1 from an
    OutputCodeClassifier whose estimator has a decision_function (multiclass.py `code_book_`). A calibration over an
    estimator that reads the label -1 as no label hands it the other labels'. A few words, once per such unit."""
    var kind = slot[].kind
    if kind == META_ECOC and slot[].words[ECOC_DECISION] != 0.0:
        var signs: List[Float32] = [-1.0, 1.0]
        return signs^
    if not (_hands_labels(kind) or kind == META_MULTI_CLASSIFIER):
        return List[Float32]()
    if kind != META_CALIBRATED:
        return slot[].pipe_label_values.copy()
    if slot[].words[META_CAL_ENSEMBLE] == 0.0 and u < len(slot[].plans) - 1:
        return List[Float32]()
    var values = slot[].pipe_label_values.copy()
    var none = meta_kept_place(slot[].search_kept) if len(slot[].search_kept) > 0 else -1
    if none >= 0 and none < len(values):
        _ = values.pop(none)
    return values^


def _scored_below(plan: MemberPlan) raises -> Bool:
    """Whether the `score` of an estimator fitted on `plan` is a search's named scorer: a search with a `scoring`, itself, or
    at the end of the searches without one and the Pipelines around it, which hand `score` on. A compare for a leaf, a locked
    read a meta-estimator, once per fit of a search over it."""
    var at = plan.copy()
    for _ in range(16):  # small-loop(the estimators one inside another)
        if at.family != MEMBER_FAMILY_ENSEMBLE or len(at.params) != META_PARAM_COUNT or Int(at.params[1]) == 0:
            return False
        var kind = Int(at.params[0])
        if kind == META_SEARCH_CLASSIFIER:
            if _words_scored(_plan_words(Int(at.params[1]))):
                return True
            at = _plan_first(Int(at.params[1]))
        elif kind == META_PIPE_CLASSIFIER:
            at = _plan_final(Int(at.params[1]))
        else:
            return False
    return False


def meta_state_first_plan(state: Int) raises -> MemberPlan:
    """The first base estimator's plan of a unit kind's `state` (a blank plan for a state whose construction was refused).
    One copy, once per fit of the kinds whose admission reads it."""
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    if len(slot[].base_plans) == 0:
        return MemberPlan()
    return slot[].base_plans[0].copy()


def meta_state_kepts(state: Int, kepts: List[List[Int]]) raises:
    """Where the label -1 stands in each output of this fit's y (ensemble/meta_unlabelled.mojo `meta_semi_admit`; none: an
    earlier fit's go), which the fit of a MultiOutputClassifier, or of a Pipeline that ends in one, says to each output's
    estimator. Once per fit of one over an estimator that reads -1 as no label."""
    _SlotPtr(unsafe_from_address=_held(state))[].kepts = kepts.copy()


def meta_state_base_count(state: Int) raises -> Int:
    """How many base plans a unit kind's `state` holds: more than one after a fit that gave each output its own."""
    return len(_SlotPtr(unsafe_from_address=_held(state))[].base_plans)


def meta_plan_frozen_write(handle: Int, reads: List[List[MemberLabels]], kept: List[Int], places: List[Int]) raises:
    """The words of THIS fit's admission (ensemble/meta_frozen_admit.mojo) into entry `handle`, whatever an earlier fit's
    wrote: per nested plan the frozen classes read by their value (`frozen_read`), and the class places of a
    SelfTrainingClassifier or a TunedThresholdClassifierCV (`search_kept`, `search_from`). Each nested plan read so has
    its frozen classifier told that its fit is of another number of classes (its NEW word 2, `_fit_frozen`), and every
    other is told it is not. Once per fit of a meta-estimator over a frozen classifier, per level."""
    var store = _PLANS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var entry = _PlanSlotPtr(unsafe_from_address=_plan_live_address(handle, store[].count))
        entry[].frozen_read = reads.copy()
        entry[].search_kept = kept.copy()
        entry[].search_from = places.copy()
        var alone = len(kept) > 0
        for u in range(len(entry[].plans)):  # small-loop(the nested estimators)
            var own = 1.0 if alone or (u < len(reads) and len(reads[u]) > 0) else 0.0
            var holder = entry
            var v = u
            for _ in range(16):  # small-loop(the Pipelines one inside another, down to the frozen classifier)
                if holder[].plans[v].family != MEMBER_FAMILY_ENSEMBLE or len(holder[].plans[v].params) != META_PARAM_COUNT:
                    break
                var kind = Int(holder[].plans[v].params[0])
                if kind == META_FROZEN:
                    holder[].plans[v].params[2] = own
                if kind != META_PIPE_CLASSIFIER or _plan_is_foreign(holder[].foreign, v):
                    break
                holder = _PlanSlotPtr(unsafe_from_address=_plan_live_address(Int(holder[].plans[v].params[1]),
                                                                             store[].count))
                v = len(holder[].plans) - 1
                if v < 0:
                    break
    finally:
        shared_slot_unlock(lock)


def meta_state_frozen_take(state: Int, handle: Int) raises:
    """The words `meta_plan_frozen_write` wrote into entry `handle` into the live state made from it before them: a fit
    whose admission makes no new state (no search below it). Once per such fit."""
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    var store = _PLANS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var entry = _PlanSlotPtr(unsafe_from_address=_plan_live_address(handle, store[].count))
        slot[].frozen_read = entry[].frozen_read.copy()
        slot[].search_kept = entry[].search_kept.copy()
        slot[].search_from = entry[].search_from.copy()
        for u in range(len(entry[].plans)):  # small-loop(the nested estimators)
            if not _frozen_plan(entry[].plans[u]):
                continue
            # a unit kind copies its base plan per unit at each fit; a vote and a stack fit their plans in place
            if u < len(slot[].base_plans) and _frozen_plan(slot[].base_plans[u]):
                slot[].base_plans[u].params[2] = entry[].plans[u].params[2]
            elif u < len(slot[].plans) and _frozen_plan(slot[].plans[u]):
                slot[].plans[u].params[2] = entry[].plans[u].params[2]
    finally:
        shared_slot_unlock(lock)


def meta_state_base_answers(state: Int, mut base: MemberPlan) raises -> List[MemberLabels]:
    """The classes that the one base estimator of a meta-estimator's `state` answers whatever its y holds
    (`meta_plan_frozen_answers`), and that estimator's plan in `base`; none, and `base` as it was, for a leaf, for a state
    whose construction was refused, and for any estimator over no frozen classifier. A length test and a compare for a leaf,
    once per fit."""
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    if len(slot[].base_plans) == 0 or slot[].base_plans[0].family != MEMBER_FAMILY_ENSEMBLE:
        return List[MemberLabels]()
    var known = meta_plan_frozen_answers(slot[].base_plans[0])
    if len(known) == 1:
        base = slot[].base_plans[0].copy()
    return known^


def meta_state_class_places(state: Int, kept: List[Int], places: List[Int]) raises:
    """The class places of this fit of a TunedThresholdClassifierCV (`search_kept`, `search_from`; both empty: its
    estimator's classes are y's), over an earlier fit's. Once per fit of one over a frozen classifier or with
    cv='prefit' (ensemble/meta_admit_more.mojo)."""
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    slot[].search_kept = kept.copy()
    slot[].search_from = places.copy()


def meta_plan_search_seeded(handle: Int, var seeded: List[SeedFitWords], var refit: List[SeedFitWords], folds: Int,
                            block: Int) raises:
    """UNPACK (THE SEARCH KIND's fit admission, model_selection/meta_admit_search.mojo `_search_admit`): the seed of
    every fit of an estimator given a RandomStream (core/seed_fit_words.mojo `SeedFitWords`): one per
    (candidate, fold) of each run, `folds` folds a candidate and `block` fits a run, then one refit seed per candidate;
    copied into every state NEW makes from the plan. Written only for a search given a stream (a plan is one
    admission's, so it starts empty)."""
    var store = _PLANS.get_or_create_ptr()
    var address = _plan_lookup(handle)
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var entry = _PlanSlotPtr(unsafe_from_address=address)
        entry[].seeded = seeded^
        entry[].seeded_refit = refit^
        entry[].seeded_folds = folds
        entry[].seeded_block = block
    finally:
        shared_slot_unlock(lock)


def meta_plan_search_x_refusal(handle: Int, var words: String) raises:
    """UNPACK (THE SEARCH KIND's fit caller, lane gs-fix-3): X holds a NaN
    or an infinity; `words` are check_array's words for it, copied into every
    state NEW makes from the plan. The RUN then fails only the units and
    sides whose rows hold one (core/msel_search_run.mojo
    `MselSearchPlan.x_refusal`). Written on that refusal path only: a plan
    is one admission's (`_plan_mint` resets its slot), so it starts empty."""
    var store = _PLANS.get_or_create_ptr()
    var address = _plan_lookup(handle)
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var entry = _PlanSlotPtr(unsafe_from_address=address)
        entry[].x_refusal = words^
    finally:
        shared_slot_unlock(lock)


def meta_plan_rfe(handle: Int, run: ClsRunPlan, var refusal: String, var hops: List[Float64]) raises:
    """UNPACK (THE RFE KIND's admission, lane mf-meta5): the x_prep image the elimination rounds' programs
    run on (its selection pinned by the admission), the words the first round raises (a base kind that
    exports no importance block; empty: none) and (lane mf-del5b) a dotted importance_getter's hops
    (META_BLOCK_FORWARD's words over the nested META base; empty: a leaf base), copied into every state NEW
    makes from it."""
    var store = _PLANS.get_or_create_ptr()
    var address = _plan_lookup(handle)
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var entry = _PlanSlotPtr(unsafe_from_address=address)
        entry[].rfe_run = run
        entry[].refusal = refusal^
        entry[].rfe_hops = hops^
    finally:
        shared_slot_unlock(lock)


def meta_plan_bag_targets(handle: Int, var codes: List[Int]) raises:
    """UNPACK (lane p3-e0b; the C admission core/meta_admit_boost.mojo): a BaggingRegressor's base's deviance target
    codes [the base's criterion code, poisson, gamma, inverse_gaussian] (the forest tables' codes, as AdaBoost's
    META_ADA_TARGET .. words), copied into every state NEW makes from the entry: its FIT checks the members' targets as
    the forest door's `_target_check` checks each member's (`_bag_target_check`). Once per construction."""
    if len(codes) != 4:
        raise Error("member ABI: a Bagging member's target codes are four words")
    var store = _PLANS.get_or_create_ptr()
    var address = _plan_lookup(handle)
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        _PlanSlotPtr(unsafe_from_address=address)[].bag_targets = codes^
    finally:
        shared_slot_unlock(lock)


def meta_plan_seed_specs(handle: Int, var specs: List[SeedSpec], var streams: List[Int]) raises:
    """UNPACK (core/meta_admit.mojo `meta_admit_plan`): THE SEED OF EVERY NESTED FIT of entry `handle` (core/
    seed_fit_words.mojo THE RULE): its nested estimators whose fits draw from a RandomStream and the streams below it,
    in their order. Copied into every state NEW makes from the entry and with the entry by `meta_plan_clone`. Once per
    construction of a meta-estimator given a stream below it."""
    var store = _PLANS.get_or_create_ptr()
    var address = _plan_lookup(handle)
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        _PlanSlotPtr(unsafe_from_address=address)[].seed_specs = specs^
        _PlanSlotPtr(unsafe_from_address=address)[].seed_streams = streams^
    finally:
        shared_slot_unlock(lock)


def meta_plan_search_keyed(handle: Int, var specs: List[SeedSpec], var streams: List[Int], folds: Int,
                           block: Int) raises:
    """UNPACK (the fit admission of a search that is ONE fit of another meta-estimator, model_selection/
    meta_admit_search.mojo `_search_admit` with `keyed`): the candidates whose fits draw (`specs`, `v` the candidate) and
    the streams below the search, kept instead of seeds: each fit of the search is given one seed per stream
    (`meta_plan_seed_streams`) and its own fits take theirs from it (`_fit_search_body`). `folds` and `block` as
    `meta_plan_search_seeded`'s. Once per such admission, for a search given a stream."""
    meta_plan_seed_specs(handle, specs^, streams^)
    meta_plan_search_seeded(handle, List[SeedFitWords](), List[SeedFitWords](), folds, block)


def meta_plan_seed_below(handle: Int, u: Int) raises:
    """THE SEED OF EVERY NESTED FIT after THE NESTED SEARCH RENEW: nested META plan `u` of the carrier entry `handle` was
    renewed for this fit (a search by `meta_plan_nested_renew`, or a carrier below which one was), so the carrier's spec
    of it is written again from the streams its entry lists now: each fit the carrier makes of it is given one seed per
    stream (`_seed_unit`). None listed: no spec. Once per renewed nested plan per carrier fit; two short locked
    reads."""
    var store = _PLANS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    var kind = 0
    var below = 0
    shared_slot_lock(lock)
    try:
        var entry = _PlanSlotPtr(unsafe_from_address=_plan_live_address(handle, store[].count))
        if u < 0 or u >= len(entry[].plans) or len(entry[].plans[u].params) < 2:
            raise Error("member ABI: a renewed nested estimator names no nested meta plan " + String(u)
                        + " of its carrier")
        kind = Int(entry[].plans[u].params[0])
        below = Int(entry[].plans[u].params[1])
    finally:
        shared_slot_unlock(lock)
    var streams = meta_plan_seed_streams(kind, below)  # off the lock: the read takes it
    shared_slot_lock(lock)
    try:
        var entry = _PlanSlotPtr(unsafe_from_address=_plan_live_address(handle, store[].count))
        var kept = List[SeedSpec]()
        for s in range(len(entry[].seed_specs)):  # small-loop(the carrier's nested estimators given a stream)
            if entry[].seed_specs[s].v != u:
                kept.append(entry[].seed_specs[s].copy())
        if len(streams) > 0:
            var spec = SeedSpec()
            spec.v = u
            spec.meta = True
            for i in range(len(streams)):  # small-loop(the streams below it: one or two)
                spec.at.append(seed_stream_at(entry[].seed_streams, streams[i]))
            kept.append(spec^)
        # the entry's list is the streams its specs name now: the copy a second fit renews still lists those of the first
        # fit's search, whose stream may have been replaced and freed since (a carrier above would draw from it)
        var named = List[Int]()
        for s in range(len(kept)):  # small-loop(the nested estimators given a stream)
            for i in range(len(kept[s].at)):  # small-loop(the streams of one: one or two)
                kept[s].at[i] = seed_stream_at(named, entry[].seed_streams[kept[s].at[i]])
        entry[].seed_streams = named^
        entry[].seed_specs = kept^
    finally:
        shared_slot_unlock(lock)


def meta_plan_seed_streams(kind: Int, handle: Int) raises -> List[Int]:
    """The streams below entry `handle` (a META of `kind`) in their order (`meta_plan_seed_specs`): a fit of it is given
    one seed per stream, in this order (core/seed_fit_words.mojo `seed_key_words`). Empty for an entry given none, and
    for a Bagging: its members take theirs from its own seed (`_fit_bag`), so a fit of it is given none and its caller
    draws none for it (scikit-learn's `_set_random_states` replaces a stream below a Bagging's member). One locked
    read per nested META at a construction, per candidate at a search's fit admission."""
    if kind == META_BAG_CLASSIFIER or kind == META_BAG_REGRESSOR:
        return List[Int]()
    var store = _PLANS.get_or_create_ptr()
    var address = _plan_lookup(handle)
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    var streams = List[Int]()
    try:
        streams = _PlanSlotPtr(unsafe_from_address=address)[].seed_streams.copy()
    finally:
        shared_slot_unlock(lock)
    return streams^


def meta_plan_bag_params(handle: Int, var params: List[List[Float64]]) raises:
    """UNPACK (lane w22-meta, THE GENERAL BAGGING ROUTE; the C admission core/meta_admit_boost.mojo `_unit_params`):
    member u's NEW words with random_state = `_sub_seed(seed, u)`, one list per member, copied into every state NEW
    makes from the entry; the FIT gives unit u's plan these words (`_fit_bag`), as scikit-learn's Bagging sets each
    clone's random_state before its fit. Once per construction."""
    var store = _PLANS.get_or_create_ptr()
    var address = _plan_lookup(handle)
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        _PlanSlotPtr(unsafe_from_address=address)[].bag_params = params^
    finally:
        shared_slot_unlock(lock)


#: `rfe_door_at` (audit-p3-e1d): where the RFE kind's FIT raises the admission's kept words.
comptime META_RFE_DOOR_COUNTS = 1   # after X, before n_features_to_select is resolved (int()'s words)
comptime META_RFE_DOOR_STEP = 2     # after step's check (the estimator's admission words)
#: lane w550-a2a: raised by the read of a fitted mask (transform, inverse_transform, get_support, threshold_), never
#: by FIT: SelectFromModel's threshold string `_calculate_threshold` refuses (scikit-learn's fit does not read it)
comptime META_RFE_DOOR_MASK = 3


def meta_plan_rfe_door(handle: Int, var door: String, at: Int, var weights: String) raises:
    """UNPACK (audit-p3-e1d SHARED NEED 7, applied by lane p3-e0b; the C admission core/meta_admit_select.mojo): the
    Python RFE fit's words for a value the C construction took (`door`, raised at `at`; 0: none) and for sample
    weights its estimator does not read (`weights`; empty: none), copied into every state NEW makes from the entry
    (`_rfe_check` raises them). A plan the Python admission mints carries none (its door raised them). Once per
    construction."""
    var store = _PLANS.get_or_create_ptr()
    var address = _plan_lookup(handle)
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var entry = _PlanSlotPtr(unsafe_from_address=address)
        entry[].rfe_door = door^
        entry[].rfe_door_at = at
        entry[].rfe_weights = weights^
    finally:
        shared_slot_unlock(lock)


#: The tree / forest member's importance word (core/forest_member_run.mojo FM_WORD_IMPORTANCES): set, its FIT
#: computes the feature importances its EXPORT MEMBER_BLOCK_FEATURE_IMPORTANCES hands out.
comptime META_LEAF_IMPORTANCE_WORD = 10


def meta_plan_leaf_importances(plan: MemberPlan, hops: List[Float64]) raises -> Bool:
    """UNPACK, once per admission (lane mf-rfe6): a dotted importance_getter that ends in a tree or forest
    leaf's `feature_importances_` ('best_estimator_.feature_importances_', ...). The leaf computes them only
    when its importance word asks (META_LEAF_IMPORTANCE_WORD), and the word lives in the nested plan this
    admission minted, so it is set there, in the plan store, before any state is made: every state NEW makes
    copies it, and THE FORWARDED EXPORT reads the leaf's block after each round's fit. `plan`: the META
    estimator's admitted plan; `hops`: META_BLOCK_FORWARD's words (each step's nested index, -1 the last,
    then the leaf's block). A search step sets it on every candidate (any may be best_estimator_). False: a
    step this store does not hold, or a leaf that is not a tree or forest with the word (not served)."""
    var steps = len(hops) - 1
    if steps < 1 or plan.family != MEMBER_FAMILY_ENSEMBLE or len(plan.params) < 2:
        return False
    var store = _PLANS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    var kinds: List[Int] = [Int(plan.params[0])]
    var handles: List[Int] = [Int(plan.params[1])]
    for s in range(steps):  # driver-loop: over the attribute path's steps
        var last = s == steps - 1
        var next_kinds = List[Int]()
        var next_handles = List[Int]()
        for h in range(len(handles)):  # driver-loop: over this step's plan entries (a search's candidates)
            var address = _plan_lookup(handles[h])
            var served = True
            shared_slot_lock(lock)
            try:
                var entry = _PlanSlotPtr(unsafe_from_address=address)
                var count = len(entry[].plans)
                var lo = Int(hops[s])
                if lo < 0:
                    lo = count - 1
                var hi = lo + 1
                if _search_kind(kinds[h]):
                    lo = 0
                    hi = count
                if lo < 0 or hi > count or lo >= hi:
                    served = False
                else:
                    for u in range(lo, hi):  # driver-loop: over the step's nested plans
                        var family = entry[].plans[u].family
                        if last:
                            if ((family != MEMBER_FAMILY_TREE and family != MEMBER_FAMILY_FOREST)
                                    or len(entry[].plans[u].params) <= META_LEAF_IMPORTANCE_WORD):
                                served = False
                        elif family != MEMBER_FAMILY_ENSEMBLE or len(entry[].plans[u].params) < 2:
                            served = False
                    if served:
                        for u in range(lo, hi):  # driver-loop: over the step's nested plans
                            if last:
                                entry[].plans[u].params[META_LEAF_IMPORTANCE_WORD] = 1.0
                            else:
                                next_kinds.append(Int(entry[].plans[u].params[0]))
                                next_handles.append(Int(entry[].plans[u].params[1]))
            finally:
                shared_slot_unlock(lock)
            if not served:
                return False
        kinds = next_kinds^
        handles = next_handles^
    return True


def meta_plan_refuse(handle: Int, var words: String, late: Bool) raises:
    """UNPACK (lane mf-refuse5, THE DOOR'S REFUSAL; not the RFE kind, whose `refusal` is
    `meta_plan_rfe`'s): the meta door's words for a constructor value it refuses, raised by every
    state's FIT (`_fit`) where the door raises them, so the admission serves the input and no caller
    falls back to the door to raise them. `late`: after the nested fits (the plan is whole); else first,
    before anything is read (the plan may hold no members: NEW then checks nothing and CAPABILITIES
    answers `_refused_mask`). Words come from the door's own check (bindings/
    trees_meta_validate_unpack.mojo), never written here."""
    var store = _PLANS.get_or_create_ptr()
    var address = _plan_lookup(handle)
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var entry = _PlanSlotPtr(unsafe_from_address=address)
        entry[].refusal = words^
        entry[].refusal_late = late
    finally:
        shared_slot_unlock(lock)


def _refused_first(slot: _SlotPtr) -> Bool:
    """THE DOOR'S REFUSAL raised before anything (lane mf-refuse5): a non-RFE state whose entry
    carries the door's words with `late` False."""
    # an RFE kind's `refusal` is its first-round words, except in a plan with no member (audit-p3-e1d SHARED NEED 7g:
    # the C admission's placeholder for a value that is not an estimator, whose fit stage refuses it first)
    return slot[].refusal.byte_length() != 0 and not slot[].refusal_late and (
        not _rfe_kind(slot[].kind) or len(slot[].plans) == 0)


def _refused_mask(kind: Int) -> Int:
    """CAPABILITIES of a state refused before anything (lane mf-refuse5): every call a caller may
    admit it for (its FIT raises the door's words first), its kind's classifier bit; no scope, no
    multi-output y but for a multi-output kind, GIL-free (its FIT reads nothing)."""
    var mask = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_PREDICT_PROBA | MEMBER_CAN_DECISION
                | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_CAN_SAMPLE_WEIGHT | MEMBER_CAN_SCORE
                | MEMBER_CAN_TRANSFORM | MEMBER_GIL_FREE)
    if _classifier_kind(kind):
        mask |= MEMBER_CAN_CLASSIFIER
    if _multi_kind(kind) or kind == META_CHAIN_CLASSIFIER or kind == META_CHAIN_REGRESSOR:
        mask |= MEMBER_CAN_MULTI_OUTPUT  # (lane w550-a7: a chain's fit reads rows x outputs too)
    return mask


def _plan_first(handle: Int) raises -> MemberPlan:
    """The FIRST nested plan of a plan entry (a search's first candidate),
    copied under the store's lock."""
    var store = _PLANS.get_or_create_ptr()
    var address = _plan_lookup(handle)
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var slot = _PlanSlotPtr(unsafe_from_address=address)
        if len(slot[].plans) == 0:
            raise Error("member ABI: a meta member plan holds no members")
        return slot[].plans[0].copy()
    finally:
        shared_slot_unlock(lock)


def _plan_words(handle: Int) raises -> List[Float64]:
    """A plan entry's settings words, copied under the store's lock."""
    var store = _PLANS.get_or_create_ptr()
    var address = _plan_lookup(handle)
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        return _PlanSlotPtr(unsafe_from_address=address)[].words.copy()
    finally:
        shared_slot_unlock(lock)


def _plan_parts(handle: Int, mut plans: List[MemberPlan], mut words: List[Float64]) raises:
    """A plan entry's nested plans and settings words, copied under the store's lock in one section (lane
    w25-pipeline: THE PIPELINE KIND's sizing before a fit reads every step's plan). Once per sizing."""
    var store = _PLANS.get_or_create_ptr()
    var address = _plan_lookup(handle)
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var entry = _PlanSlotPtr(unsafe_from_address=address)
        plans = entry[].plans.copy()
        words = entry[].words.copy()
    finally:
        shared_slot_unlock(lock)


def _plan_live_address(handle: Int, count: Int) raises -> Int:
    """The slot address of the live entry `handle` names, refused in words for a released or made-up handle.
    The caller holds the store's lock and passes the store's `count` (`_plan_lookup`, `_plan_release`): audit
    p3-e0-audit, so the check fetches the named slot no more often than the old `_plan_lookup` did (one fetch by
    the caller, one in `_plan_slot_address`)."""
    var index = handle % _INDEX_SPAN - 1
    if handle <= 0 or index < 0 or index >= count:
        raise Error("RuntimeError: mojolearn: this meta member plan was released")
    var address = _plan_slot_address(index)
    var slot = _PlanSlotPtr(unsafe_from_address=address)
    if not slot[].live or slot[].generation != handle // _INDEX_SPAN:
        raise Error("RuntimeError: mojolearn: this meta member plan was released")
    return address


def _plan_lookup(handle: Int) raises -> Int:
    var store = _PLANS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        return _plan_live_address(handle, store[].count)
    finally:
        shared_slot_unlock(lock)


def _plan_release(handle: Int, mut foreign: List[Int], mut specs: List[Int], mut given: MetaGiven) raises -> List[Int]:
    """Lane w931a: its given estimators are moved to `given`, freed by the caller after the lock.
    Release the live entry `handle` names (one locked section, as `_plan_lookup(handle, True)` was) and hand
    back the handles of the entries it OWNED (`MetaPlanSlot.owned`: the clones a C admission minted for it; empty
    for every entry the Python admission mints). Lane meta-cross: its foreign nested META pairs are appended to
    `foreign`, for the caller to free in their library AFTER the store's lock is given back. Lane w32-meta: its
    nested cv splitter triples are appended to `specs`, released by the caller after the lock too."""
    var store = _PLANS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var address = _plan_live_address(handle, store[].count)
        var slot = _PlanSlotPtr(unsafe_from_address=address)
        var owned = List[Int]()
        swap(owned, slot[].owned)
        for i in range(len(slot[].foreign)):  # small-loop(the entry's foreign nested METAs: none for almost every entry)
            foreign.append(slot[].foreign[i])
        for i in range(len(slot[].specs)):  # small-loop(the entry's nested cv splitters: none for almost every entry)
            specs.append(slot[].specs[i])
        for i in range(len(slot[].given.states)):  # small-loop(the entry's given estimators: none for almost every entry)
            given.states.append(slot[].given.states[i])
            given.plans.append(slot[].given.plans[i].copy())
        # Every word goes (lane w3f5-d): the generation alone is kept, so
        # a released handle stays refused and the next mint starts clean.
        var generation = slot[].generation
        slot[] = MetaPlanSlot()
        slot[].generation = generation
        store[].free.append(handle % _INDEX_SPAN - 1)
        return owned^
    finally:
        shared_slot_unlock(lock)


def meta_plan_release(handle: Int):
    """The admission's capsule destructor (and the C owner's, core/meta_admit.mojo `meta_admit_release`): the plan
    entry goes, with every entry it owns (lane p3-e0: the nested META clones a C admission minted, `owned`; none
    for a Python admission's entry, whose nested entries its own capsules release). A state made from it copied
    what it reads. Never raises."""
    # The entry first: an entry that owns nothing (every Python admission's) allocates nothing here.
    # Lane meta-cross: the other library's nested META states the entries own (`foreign`) are freed there, after every
    # entry of this store is released and with no store lock held (its free takes its own locks; it never touches an
    # entry of this library). An entry with none allocates nothing more.
    var pending = List[Int]()
    var foreign = List[Int]()
    var specs = List[Int]()  # lane w32-meta: the entries' nested cv splitter specs, released after the store's lock
    var given = MetaGiven()  # lane w931a: the entries' given estimators, freed after the store's lock (a FREE reads no plan)
    try:
        pending = _plan_release(handle, foreign, specs, given)
    except:
        return
    while len(pending) > 0:  # driver-loop: over the entries it owns, and theirs (the nesting depth)
        var current = pending.pop()
        try:
            var owned = _plan_release(current, foreign, specs, given)
            for i in range(len(owned)):  # small-loop(the nested META clones this entry owns)
                pending.append(owned[i])
        except:
            pass
    if len(foreign) > 0:
        _plan_foreign_free(foreign)
    if len(specs) > 0:
        _plan_specs_free(specs)
    _given_free(given)


# ---- THE GIVEN ESTIMATORS of a plan store entry (lane w931a; `MetaGiven`): the fitted estimators a FrozenEstimator or a
# prefit form NESTED in another meta-estimator was given. scikit-learn 1.9.1: a Pipeline and a FeatureUnion fit the very
# objects they hold, so such a step uses what it was given; every other carrier fits a clone, unfitted but for a
# FrozenEstimator (frozen/_frozen.py `__sklearn_clone__` answers the same object).


def _given_free(given: MetaGiven):
    """Each fitted copy of `given` freed once. Never raises."""
    for i in range(min(len(given.states), len(given.plans))):  # small-loop(the given estimators)
        _free_unit(given.plans[i], given.states[i])


def _given_plan(form: Int, words: List[Float64], plans: List[MemberPlan], u: Int) -> MemberPlan:
    """The plan the adopted estimator `u` of a META_ADOPTS_* form is kept on, among its own nested `plans` (words the
    admission read from the same estimator's settings); a selector's final plan. Once per adopted estimator."""
    if form == META_ADOPTS_BASES:
        return plans[u].copy()
    if form == META_ADOPTS_SELECT:
        return rfe_final_plan(plans[0], words[META_RFE_IMPORTANCE_WORD] != 0.0)
    return plans[0].copy()


def _unfitted_words(form: Int, name: String) -> String:
    """scikit-learn's words for a prefit form given an estimator that is not fitted (`name` its class)."""
    if form == META_ADOPTS_SELECT:
        return String(META_SELECT_UNFITTED)
    if form == META_ADOPTS_TUNED:
        return String("NotFittedError: When cv='prefit', `estimator` must be fitted.")
    if form == META_ADOPTS_CALIBRATED:
        return ("NotFittedError: This FrozenEstimator's estimator is not fitted yet. Fit the estimator before "
                + "freezing it.")
    return ("NotFittedError: This " + name + " instance is not fitted yet. Call 'fit' with appropriate arguments "
            + "before using this estimator.")


def _frozen_ready(plan: MemberPlan, state: Int) -> Bool:
    """The new `state` on `plan` is a FrozenEstimator's that its plan store entry made fitted (`_given_new`). Never
    raises (another library's state: False, the walk copies it)."""
    if not _frozen_plan(plan):
        return False
    try:
        return _SlotPtr(unsafe_from_address=_held(state))[].fitted
    except:
        return False


def _fitted_on(src: MemberPlan, src_state: Int, plan: MemberPlan) raises -> Int:
    """A new fitted state on `plan`: the fitted `src_state` (on `src`, of `src.classes` classes) copied by the one walk of
    every fitted copy; a FrozenEstimator whose plan was given that estimator is fitted by its NEW, copied once. The caller
    owns it. Once per adopted estimator, and per unit a prefit form's fit keeps."""
    var made = member_new(plan)
    if _frozen_ready(plan, made.state):
        return made.state
    try:
        meta_fitted_copy_late(src, src_state, plan, made.state)
    except error:
        member_free(plan, made)
        raise error^
    return made.state


def _given_copy(handle: Int, kept: Int, plan: MemberPlan) raises -> Int:
    """`_fitted_on` of given estimator `kept` of entry `handle`, one copy at a time (`MetaGiven.busy`; the entry outlives
    every state made from it, its holder frees it last). The caller owns the state."""
    var store = _PLANS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    var source = MemberPlan()
    var state = 0
    shared_slot_lock(lock)
    var busy = lock
    try:
        var entry = _PlanSlotPtr(unsafe_from_address=_plan_live_address(handle, store[].count))
        if kept >= len(entry[].given.states) or len(entry[].given.busy) == 0:
            raise Error("RuntimeError: mojolearn: this meta member plan holds no given estimator " + String(kept))
        state = entry[].given.states[kept]
        source = entry[].given.plans[kept].copy()
        busy = rebind[MutPointer[Int64, MutUntrackedOrigin]](entry[].given.busy.unsafe_ptr())
    finally:
        shared_slot_unlock(lock)
    shared_slot_wait_lock(busy)
    try:
        return _fitted_on(source, state, plan)
    finally:
        shared_slot_unlock(busy)


def _plan_given_set(handle: Int, mut given: MetaGiven) raises:
    """`given` becomes entry `handle`'s; what the entry held before is left in it, for the caller to free."""
    given.source = 0
    given.busy = List[Int64](length=1, fill=Int64(0))
    var store = _PLANS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var entry = _PlanSlotPtr(unsafe_from_address=_plan_live_address(handle, store[].count))
        swap(entry[].given, given)
    finally:
        shared_slot_unlock(lock)


def _plan_give_copies(handle: Int, form: Int, from_plans: List[MemberPlan], from_states: List[Int], lent: Int,
                      mut given: MetaGiven) raises:
    """Entry `handle` given a fitted copy of each of `from_states` (on `from_plans`; `lent`: they are that entry's given
    ones) on its own nested plans, with the labels, words and refusal `given` holds. Once per nested clone."""
    var plans = List[MemberPlan]()
    var words = List[Float64]()
    _plan_parts(handle, plans, words)
    try:
        for u in range(len(from_states)):  # small-loop(the given estimators: one copy of a fitted state each)
            var plan = _given_plan(form, words, plans, u)
            plan.classes = from_plans[u].classes
            plan.class_counts = from_plans[u].class_counts.copy()
            var made = 0
            if lent != 0:
                made = _given_copy(lent, u, plan)
            else:
                made = _fitted_on(from_plans[u], from_states[u], plan)
            given.states.append(made)
            given.plans.append(plan^)
        _plan_given_set(handle, given)
    except error:
        _given_free(given)
        raise error^
    _given_free(given)


def _plan_given_clone(handle: Int, source: Int, keep: Bool) raises:
    """The given estimators of entry `source` for its copy `handle` (`meta_plan_clone`), or, for a clone that scikit-learn
    makes unfitted (not `keep`, and not a FrozenEstimator's), the words its fit then raises."""
    var given = MetaGiven()
    var plans = List[MemberPlan]()
    var states = List[Int]()
    var form = META_ADOPTS_NONE
    var store = _PLANS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var entry = _PlanSlotPtr(unsafe_from_address=_plan_live_address(source, store[].count))
        form = entry[].adopts
        states = entry[].given.states.copy()
        plans = entry[].given.plans.copy()
        given.labels = entry[].given.labels.copy()
        given.words = entry[].given.words.copy()
        given.refusal = entry[].given.refusal.copy()
    finally:
        shared_slot_unlock(lock)
    if not keep and given.refusal.byte_length() > 0:
        given.labels = List[List[MemberLabels]]()
        given.words = List[Float64]()
        _plan_given_set(handle, given)  # (the copy held none)
        return
    _plan_give_copies(handle, form, plans, states, source, given)


def _plan_has_given(handle: Int) raises -> Bool:
    """Entry `handle` holds given estimators. One locked read."""
    var store = _PLANS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        return len(_PlanSlotPtr(unsafe_from_address=_plan_live_address(handle, store[].count))[].given.states) > 0
    finally:
        shared_slot_unlock(lock)


def meta_plan_give(handle: Int, state: Int, labels: List[MemberLabels], keep: Bool) raises:
    """THE GIVEN ESTIMATORS of META state `state` handed to entry `handle`, a copy of its plan (a nested clone of it,
    ensemble/meta_admit.mojo `meta_nested_of_state`; the copy a carrier's fit renews, ensemble/meta_admit_named.mojo
    `meta_carrier_renew`): a FrozenEstimator's fitted estimator (`labels` the classes it knows); a prefit form's, with
    `keep` or when each is a FrozenEstimator; else the words the clone's fit raises. Nothing for any other state (one
    word), nor when the copied entry already holds them. One fitted copy per estimator, once per nested clone."""
    var src = _SlotPtr(unsafe_from_address=_held(state))
    var form = src[].adopts
    if form == META_ADOPTS_NONE or _plan_has_given(handle):
        return
    var given = MetaGiven()
    if form == META_ADOPTS_FROZEN:
        if not src[].fitted or len(src[].states) != 1 or src[].states[0] == 0:
            return  # its fit raises that it is not fitted
        if len(labels) > 0:
            given.labels.append(labels.copy())
        given.words = [Float64(src[].features), Float64(src[].classes)]
        _plan_give_copies(handle, form, src[].plans, src[].states, 0, given)
        return
    var fitted = len(src[].more_prefit) > 0
    given.refusal = src[].prefit_clone_words.copy() if fitted else src[].prefit_refusal.copy()
    if not fitted or (not keep and given.refusal.byte_length() > 0):
        _plan_given_set(handle, given)
        return
    given.labels = src[].prefit_labels.copy()
    given.words = src[].prefit_words.copy()
    _plan_give_copies(handle, form, src[].prefit_plans, src[].more_prefit, src[].prefit_lent, given)


def meta_plan_adopts(handle: Int, form: Int) raises:
    """Entry `handle`'s META_ADOPTS_* form, from its admission (ensemble/meta_admit.mojo `meta_admit_plan`)."""
    var store = _PLANS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        _PlanSlotPtr(unsafe_from_address=_plan_live_address(handle, store[].count))[].adopts = form
    finally:
        shared_slot_unlock(lock)


def meta_plan_given_member(handle: Int, u: Int) -> Bool:
    """Whether nested estimator `u` of plan entry `handle` is used as it was fitted (`meta_form_given`). Asked by an
    admission for a nested search only. Never raises."""
    try:
        var store = _PLANS.get_or_create_ptr()
        var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
        shared_slot_lock(lock)
        try:
            var entry = _PlanSlotPtr(unsafe_from_address=_plan_live_address(handle, store[].count))
            return meta_form_given(entry[].adopts, u, len(entry[].plans))
        finally:
            shared_slot_unlock(lock)
    except:
        return False


def meta_plan_given_labels(handle: Int) raises -> List[MemberLabels]:
    """The classes the FrozenEstimator that is the last nested plan of entry `handle` was fitted on (a Pipeline's last
    step: ensemble/meta_admit_pipeline.mojo `meta_pipe_renew`); empty when they are not known. Two locked reads, once per
    fit of such a Pipeline."""
    var last = _plan_final(handle)
    var store = _PLANS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var entry = _PlanSlotPtr(unsafe_from_address=_plan_live_address(Int(last.params[1]), store[].count))
        if len(entry[].given.labels) == 0:
            return List[MemberLabels]()
        return entry[].given.labels[0].copy()
    finally:
        shared_slot_unlock(lock)


def meta_output_counts(labels: List[MemberLabels]) -> List[Int]:
    """How many classes each output of a classifier fitted on several has (`MemberPlan.class_counts`), by which the copy of
    its fitted state is completed (core/meta_fitted_copy_late.mojo); none for one output, whose count is the plan's
    `classes`. Once per adopted or handed-out estimator."""
    var counts = List[Int]()
    for j in range(len(labels) if len(labels) > 1 else 0):  # small-loop(the outputs)
        counts.append(labels[j].count())
    return counts^


def _given_new(slot: _SlotPtr, handle: Int) raises:
    """The last step of NEW for a state of a META_ADOPTS_* form on plan entry `handle`: a FrozenEstimator given its fitted
    estimator is fitted from here (one fitted copy); a prefit form reads the entry's given ones by lend (`prefit_lent`:
    each fit copies what it keeps), or keeps the words its fit raises. A state its construction adopts for finds an
    entry that holds none."""
    var form = slot[].adopts
    var given = MetaGiven()
    var store = _PLANS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        given = _PlanSlotPtr(unsafe_from_address=_plan_live_address(handle, store[].count))[].given.copy()
    finally:
        shared_slot_unlock(lock)
    if len(given.states) == 0:
        slot[].prefit_refusal = (given.refusal.copy() if given.refusal.byte_length() > 0
                                 else _unfitted_words(form, String("estimator")))
        return
    if form == META_ADOPTS_FROZEN:
        _expand(slot, 1)
        slot[].features = Int(given.words[0])
        slot[].classes = Int(given.words[1])
        slot[].plans[0].classes = given.plans[0].classes
        slot[].plans[0].class_counts = given.plans[0].class_counts.copy()
        slot[].states = List[Int](length=1, fill=0)
        slot[].states[0] = _given_copy(handle, 0, slot[].plans[0])
        try:
            _nested_outputs(slot)
        except error:
            _drop_states(slot)
            raise error^
        slot[].fitted = True
        return
    slot[].more_prefit = given.states.copy()
    slot[].prefit_plans = given.plans.copy()
    slot[].prefit_labels = given.labels.copy()
    slot[].prefit_words = given.words.copy()
    slot[].prefit_clone_words = given.refusal.copy()
    slot[].prefit_lent = handle


def _plan_refused_first(handle: Int, rfe: Bool) raises -> Bool:
    """THE DOOR'S REFUSAL raised before anything (lane mf-refuse5) on a plan
    entry (`_refused_first` on a state): the door's words with `late` False,
    not the RFE kind's (`rfe`: the member's kind word is an RFE kind; its
    `refusal` is the door's only in a plan with no member, audit-p3-e1d
    SHARED NEED 7g). Read under the store's lock."""
    var store = _PLANS.get_or_create_ptr()
    var address = _plan_lookup(handle)
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var slot = _PlanSlotPtr(unsafe_from_address=address)
        return slot[].refusal.byte_length() != 0 and not slot[].refusal_late and (not rfe or len(slot[].plans) == 0)
    finally:
        shared_slot_unlock(lock)


def _plan_final(handle: Int) raises -> MemberPlan:
    """The LAST nested plan of a plan entry (a stack's final estimator), copied
    under the store's lock."""
    var store = _PLANS.get_or_create_ptr()
    var address = _plan_lookup(handle)
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var slot = _PlanSlotPtr(unsafe_from_address=address)
        if len(slot[].plans) == 0:
            raise Error("member ABI: a meta member plan holds no members")
        return slot[].plans[len(slot[].plans) - 1].copy()
    finally:
        shared_slot_unlock(lock)


def meta_plan_last(handle: Int) raises -> MemberPlan:
    """`_plan_final` for a Pipeline's fit-time admission (ensemble/meta_admit_pipeline.mojo): its last fitted step."""
    return _plan_final(handle)


def _unit_keeps_classes(plan: MemberPlan) raises -> Bool:
    """Whether a unit fitted on `plan` answers a frozen classifier's classes whatever classes its y holds (lane w965a): a
    search over one (`msel_keeps_classes`), at any depth, a Pipeline that ends in such a search and whose other steps read
    no y, or a self-training or threshold classifier over any of them. Such a unit's y need not hold every class of the
    fit (the member set's cover pass refused it). Once per fit of a MultiOutputClassifier, a BaggingClassifier, a chain or
    a FixedThresholdClassifier: one compare for a leaf, one locked read a search."""
    if plan.family != MEMBER_FAMILY_ENSEMBLE:
        return False
    var at = plan.copy()
    for _ in range(16):  # small-loop(the searches one inside another)
        if at.family != MEMBER_FAMILY_ENSEMBLE or len(at.params) != META_PARAM_COUNT:
            return False
        var kind = Int(at.params[0])
        if (kind != META_SEARCH_CLASSIFIER and kind != META_SELF_TRAINING and kind != META_FIXED_THRESHOLD
                and kind != META_TUNED_THRESHOLD and (
                kind != META_PIPE_CLASSIFIER or (Int(at.params[META_PARAM_KIND_RENEW]) & META_PARAM_RENEW_ALONE) == 0)):
            return msel_keeps_classes(at)
        var inner = _plan_final(Int(at.params[1]))
        at = inner^
    return False


# ------------------------------------------------------------ the state store


struct BagKept(Copyable, Movable, Defaultable):
    """THE WARM BAG (lane w1001): what a fit of a fitted Bagging with warm_start=True sets aside before the fit releases
    the state's members, and puts back in front of the new ones (`_bag_joined`), or whole when the fit was refused or
    grows none (`_bag_swap`). Empty outside such a fit."""
    var held: Bool
    var states: List[Int]
    var plans: List[MemberPlan]
    var masks: List[Int]
    var unit_held: List[List[Int32]]
    var unit_rows: List[List[Int32]]
    var unit_cols: List[List[Int32]]
    var unit_oob: List[List[Int32]]
    var oob_words: List[Float64]
    var loop_words: List[Float64]
    var weights: List[Float32]
    var sample_rows: Int
    var features: Int
    var classes: Int
    var batched: Bool
    var fraction: Float64
    var bins: Int
    var seed: Int

    def __init__(out self):
        self.held = False
        self.states = List[Int]()
        self.plans = List[MemberPlan]()
        self.masks = List[Int]()
        self.unit_held = List[List[Int32]]()
        self.unit_rows = List[List[Int32]]()
        self.unit_cols = List[List[Int32]]()
        self.unit_oob = List[List[Int32]]()
        self.oob_words = List[Float64]()
        self.loop_words = List[Float64]()
        self.weights = List[Float32]()
        self.sample_rows = 0
        self.features = 0
        self.classes = 0
        self.batched = False
        self.fraction = 0.0
        self.bins = 0
        self.seed = 0


struct EnsembleMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var kind: Int
    var flag: Bool        # soft (vote) / passthrough (stack)
    var stacked: Bool     # a soft vote with flatten_transform=False: transform is members x rows x classes
    var folds: Int
    var cap: Int
    var plans: List[MemberPlan]
    var weights: List[Float64]
    var stack_kinds: List[Int]
    var masks: List[Int]
    var vote_form: List[Float64]  # rt4r2-walk: META_BLOCK_VOTE_FORM's words (filled at its export)
    var glue: EntryRef
    var fitted: Bool
    var classes: Int
    # The fitted X's feature count (0 after an import) and the scalar block
    # [features, classes] PACK reads (MEMBER_BLOCK_SCALARS).
    var features: Int
    var scalar_words: List[Float64]
    # The nested states (the final last), owned; their int64 export view.
    var states: List[Int]
    var state_words: List[Int64]
    # Per nested member, per operation: columns and element type (after fit).
    var pred_cols: List[Int]
    var pred_dtype: List[Int]
    var proba_cols: List[Int]
    var proba_dtype: List[Int]
    var dec_cols: List[Int]
    var dec_dtype: List[Int]
    # Stack: each stacked member's columns, their sum, the float32 meta
    # features the final member was fitted on (it may borrow them).
    var widths: List[Int]
    var width_words: List[Int64]
    var total: Int
    var meta32: List[Float32]
    # The class columns 0 .. classes-1 every nested classifier answers in.
    var iota: List[Int32]
    # The nested fit notices, in fit order: the nested member index and its words.
    var notice_owner: List[Int]
    var notice_words: List[List[Float64]]
    # lane w17-core: the notices above flattened for one MEMBER_BLOCK_NOTICES read (`_export`; the view it hands out)
    var notice_flat: List[Float64]
    # THE NOTICE PHASES (audit L7f, a public Stacking FIT under THE DOOR'S FOLDS): how many of the notices
    # above the full set's fits left (its members' notices first, then the folds', then the final's); -1
    # otherwise. The PACK raises each phase where the door raised it (`meta_state_notice_cut`).
    var notice_cut: Int
    var fail_notices: List[List[Float64]]  # a failed FIT's notices to raise before its words (wave 4j)
    # Lane mf-meta3b. The entry's settings words and a stack's user folds;
    # THE UNIT KINDS' base plan and mask (the entry's; `plans` / `masks` hold
    # one copy per unit after a fit or an import).
    var words: List[Float64]
    var fold_train: List[List[Int32]]
    var fold_test: List[List[Int32]]
    # Lanes mf-split4, mf-split5: THE SPLITTER CV (the entry's): each fit
    # writes its folds into `fold_train` / `fold_test` (`_split_folds`).
    var split: MselSplitSpec
    var base_plans: List[MemberPlan]
    var base_masks: List[Int]
    # THE GIVEN y (lane mf-tail5; core/member_abi.mojo `MemberCall.y_given`):
    # DURING a fit only (`_fit` writes them, clears them on return), the fit's
    # float32 target address `fit_y` and its given y (`fit_given`, 0: none,
    # of `fit_given_dtype`). `_add_drawn` hands the given y to a nested
    # member whose kind reads it and whose target IS `fit_y` (the same rows:
    # a draw selects both); every other target (class codes, re-coded or
    # per-output columns) carries none of it.
    var fit_y: Int
    var fit_given: Int
    var fit_given_dtype: Int
    # Per kept unit: its classes as ensemble codes when it lacks some (empty:
    # every class), its re-coded targets (n words), its row draw and its
    # feature subset (Bagging; empty: every row / column), its out-of-bag rows.
    var unit_held: List[List[Int32]]
    var unit_codes: List[List[Int32]]
    var unit_rows: List[List[Int32]]
    var unit_cols: List[List[Int32]]
    var unit_oob: List[List[Int32]]
    # Lane w22-meta, a Bagging's `estimators_samples_` (META_BLOCK_BAG_SAMPLES): `unit_rows` is KEPT after the fit (it
    # was dropped once the out-of-bag rows were taken) and travels in META_BLOCK_DRAWS; `sample_rows` the fit's row
    # count n and `row_iota` the item an `estimators_samples_` read built when the unit keeps no draw list (0 .. n-1,
    # or THE BATCHED ROUTE's replayed forest draw; lane w24-audit: built per read, `_bag_samples_view`).
    var sample_rows: Int
    var row_iota: List[Int32]
    # Lane w24-audit (THE BATCHED ROUTE's `estimators_samples_`): the float32 row weights the one forest drew its
    # bootstrap rows by (the tree's class_weight rows over y, `_tree_class_rows`), kept only when there were some and
    # the bag bootstraps, exported as the draws' trailing run; empty otherwise (the forest drew unweighted).
    var batch_weights: List[Float32]
    # Lane w22-meta: the plan entry's per-member seeded words (`MetaPlanSlot.bag_params`), copied by NEW
    var bag_params: List[List[Float64]]
    # OneVsRest: the class indicators its units were fitted on.
    var targets: List[List[Int32]]
    # Calibrated: the calibrators (CalFitOut's lists) and each pair's first and count.
    var cal_iso: List[Bool]
    var cal_a: List[Float64]
    var cal_b: List[Float64]
    var cal_m: List[Int]
    var cal_kx: List[List[Float64]]
    var cal_ky: List[List[Float64]]
    var pair_first: List[Int]
    var pair_count: List[Int]
    # The export views: the calibrated pairs' words, the bags' draws, the oob outputs.
    var cal_words: List[Float64]
    var draw_words: List[Int32]
    var oob_words: List[Float64]
    # Lane mf-meta3c, THE BATCHED ROUTE: this Bagging fit is ONE forest
    # state (nested member 0, plan `base_plans[1]`); `batch_fraction` its
    # max_samples (0.0: None) and `batch_bins` its slot-7 bin count, the words
    # PACK writes into the public forest (MEMBER_BLOCK_SCALARS).
    var batched: Bool
    var batch_fraction: Float64
    var batch_bins: Int
    var batch_seed: Int  # lane w1001: the seed its rows were drawn by (META_SCALAR_BAG_SEED)
    var bag_kept: BagKept  # lane w1001, THE WARM BAG: the members set aside during a warm fit
    # Lane mf-ada4, THE ADABOOST KIND: the kept rounds' estimator weights and
    # errors (the units are the round members, in round order), their export
    # view (META_BLOCK_ADA), and the fit's data session: its handle, its forest
    # entry and the column-major X it was opened on (a classifier's), OWNED by
    # the state from the open until it is closed (the fit's end, or FREE).
    var ada_alphas: List[Float64]
    var ada_errors: List[Float64]
    var ada_words: List[Float64]
    #: (lane w520-s4a) AdaBoost's feature_importances_ of the last read (`_ada_importances`), float64 1 x features
    var ada_imp: List[Float64]
    var ada_session: Int
    var ada_forest: EntryRef
    var ada_xcm: List[Float32]
    # Lane mf-search4. THE SEARCH KIND: the metric route, the fitted words
    # (META_BLOCK_SEARCH; the state's one nested member is the refitted best
    # candidate). THE MULTI-OUTPUT KIND: each output's class count.
    var metric: MetricRoute
    var search_words: List[Float64]
    # lane w520-s5a: scikit-learn's refit_time_, the refit's seconds (one word; empty with refit=False), exported as
    # META_BLOCK_REFIT_TIME and kept by a save (`_walk_blocks`)
    var search_refit: List[Float64]
    # lane w720: META_BLOCK_SCORER's words: the export's view, and a loaded RFECV's scorer (`_call_rfe`)
    var scorer_words: List[Float64]
    # LANE w3f3-b: the search's failed fits' and failed scores' words under a
    # numeric error_score (`MselSearchResult.fit_failed` / `score_failed`),
    # handed to its PACK once (`meta_state_search_failures`).
    var search_fit_failed: List[String]
    var search_score_failed: List[String]
    # THE TARGETS (lane typed-core-L8 wave 5; core/msel_search_run.mojo `msel_search_run_targets`): per permuted
    # target of a call with `MemberCall.targets`, in target order, its fits' count, its failed fits' and failed
    # scores' words and its notices, handed to the PACK once (`meta_state_search_targets`). Empty otherwise.
    var target_fits: List[Int]
    var target_fit_failed: List[List[String]]
    var target_score_failed: List[List[String]]
    var target_notices: List[List[List[Float64]]]
    # THE DEFERRED TARGET ERROR (audit AM, second run; core/msel_search_run.mojo `msel_search_run_targets`): the
    # words of the permuted target that raised (empty: none), raised by the PACK after every earlier warning.
    var target_error: String
    var out_classes: List[Int]
    # Lane mf-cluster5: the search's cluster entry and labels' reprs.
    var cluster: EntryRef
    var label_words: List[String]
    # Lane w941a: the classes of the search's frozen classifier (`MetaPlanSlot.search_kept`), kept by a save with the scorer.
    var search_kept: List[Int]
    # Lane w971: `MetaPlanSlot.search_from` and `frozen_read` of the plan this state was made from, or of this fit's
    # admission (`meta_state_frozen_take`). Read by fits only: what a fitted state's calls read is `fitted_labels`,
    # `unit_held` and the fitted words.
    var search_from: List[Int]
    # Lane w974: `MetaPlanSlot.kepts`, or what the fit that made this one said of its own rows (`_kept_take`); `held_told`
    # which of the admission's classes those rows hold (core/meta_words.mojo `meta_told_given`; empty: not said, every one).
    var kepts: List[List[Int]]
    var held_told: List[Int]
    var frozen_read: List[List[MemberLabels]]
    # Lane gs-fix-3: the search's words for a non-finite X (empty: none).
    var x_refusal: String
    # Lane mf-r9d: the search's other numeric_mode tier (`MselOtherTier`).
    var other: MselOtherTier
    # The search's seed of every fit (`MetaPlanSlot.seeded`; empty: no RandomStream given).
    var seeded: List[SeedFitWords]
    var seeded_refit: List[SeedFitWords]
    var seeded_folds: Int
    var seeded_block: Int
    # THE SEED OF EVERY NESTED FIT (core/seed_fit_words.mojo THE RULE; `MetaPlanSlot.seed_specs`, empty: no stream
    # below): the specs and streams the plan entry lists, where THIS fit takes its nested fits' seeds
    # (`_seed_fit_begin`) and, per plan of `plans` after `_expand`, the nested plan it is a fit of (empty: plan u is
    # nested plan u)
    var seed_specs: List[SeedSpec]
    var seed_streams: List[Int]
    var seed_source: SeedSource
    var seed_origin: List[Int]
    # Lane mf-msel5, THE CV TOOLS: the kept unit states (owned; 0: a failed
    # fit), each unit's candidate (its plan in `base_plans`), and their
    # handles as export words (META_BLOCK_FOLDS).
    var fold_states: List[Int]
    var fold_owner: List[Int]
    var fold_words: List[Int64]
    # Lane mf-meta5, THE RFE KIND: the entry's x_prep image and first-round refusal; the fitted support and
    # ranking (float32, d words each), the kept column ids (int32, k) and their export view
    # (META_BLOCK_RFE). The one nested member is the final estimator.
    var rfe_run: ClsRunPlan
    var refusal: String
    var refusal_late: Bool  # lane mf-refuse5: THE DOOR'S REFUSAL after the nested fits (`meta_plan_refuse`)
    var rfe_support: List[Float32]
    var rfe_ranking: List[Float32]
    var rfe_columns: List[Int32]
    # (lane lack-a2) get_support(): the support mask as bool bytes, and get_support(indices=True): the kept columns as
    # int64 (export blocks META_BLOCK_RFE_MASK / _INDICES by name, built per ask from rfe_support / rfe_columns)
    var rfe_mask: List[UInt8]
    var rfe_indices: List[Int64]
    var rfe_words: List[Float64]
    # lane w550-a2: the selector's fitted tail (META_BLOCK_RFE_TAIL; empty for RFE)
    var rfe_tail: List[Float64]
    # Lane mf-del5b: the plan entry's dotted-getter hops (`meta_plan_rfe`; empty: a leaf base).
    var rfe_hops: List[Float64]
    # audit-p3-e1d: the plan entry's RFE door words, copied by NEW (`meta_plan_rfe_door`, raised by `_rfe_check`)
    var rfe_door: String
    var rfe_door_at: Int
    var rfe_weights: String
    # lane p3-e0b: the plan entry's Bagging deviance target codes, copied by NEW (`meta_plan_bag_targets`)
    var bag_targets: List[Int]
    # Lane p3-e0b, the C attributes' views (export only, rebuilt by every fit or import): `fit_loop_`
    # (META_BLOCK_FIT_LOOP, [iterations, ms]; empty: no loop recorded), a Bagging's every-column feature list
    # 0 .. d-1 (META_BLOCK_BAG_FEATURES of a unit over every feature), a stack's stack method codes
    # (META_BLOCK_STACK_METHODS).
    var loop_words: List[Float64]
    var feature_iota: List[Int32]
    var stack_words: List[Int32]
    # THE GATHERED ROWS (lane vdf-meta2, `_fit`): a kind that hands no row index on (`_indexed_kind`) fitted
    # on a caller's row index fits on these gathered X / y / weights / given-y words (8-byte storage), owned
    # by the slot because its nested states may borrow them (THE LIFETIME RULE) until the next fit or FREE.
    var rows_x: List[Int64]
    var rows_y: List[Int64]
    var rows_w: List[Int64]
    var rows_given: List[Int64]
    # Lane ENS2, THE ITERATIVEIMPUTER KIND: a supplied estimator's fitted steps (each step's plan and BORROWED
    # member state, its feature, neighbours, classes and code type: audit lane AIMP, the states stay their
    # step estimators' or the caller's, who frees them after the state's TRANSFORM; `_drop_states` only
    # forgets them), whether the fit
    # was a supplied estimator's (`ii_member`) and the GIL bits its steps' kinds allow (`ii_gil`, answered by
    # CAPABILITIES). (Lane seams, 2026-12-10: `ii_words`, the run words a result state kept, is deleted with its only
    # writer `meta_iterimp_keep_result`, which had no caller; the store's name and version moved to V11 / 11.)
    var ii_steps: List[IterImpHeldStep]
    var ii_member: Bool
    var ii_gil: Int
    # Lane w25-pipeline, THE PIPELINE KIND: the float32 training blocks between its steps (each step's fit block after
    # the first; a nested state may borrow its fit block: THE LIFETIME RULE), owned until the next fit or FREE
    var pipe_blocks: List[List[Float32]]
    # Lane w28-compose, THE PIPELINE KIND: a classifier pipeline's label VALUES by class code (float32), written by its
    # fit-time admission when a step reads y as numbers (ensemble/meta_admit_pipeline.mojo `meta_pipe_renew`); such a
    # step is fitted on them (ensemble/meta_pipeline_run.mojo `_step_y`). Lane w983: of a state that hands its y on to
    # such a Pipeline too (`values_form`), written by its own fit's admission (ensemble/meta_admit_named.mojo
    # `_values_given`) or said by the meta-estimator that fits it (`_kept_take`): `_unit_values` tells its units. Empty:
    # the codes are the numbers, or nothing asks
    var pipe_label_values: List[Float32]
    # Lane w1001: a Pipeline whose last step is a FrozenEstimator of other classes than y's, one of whose other steps reads
    # y: y's own codes and their class count, which those steps are fitted on (0: the fit's; `_pipe_step_codes`)
    var pipe_own_codes: List[Int32]
    var pipe_own_classes: Int
    # Lane w1001: what THIS fit alone was given beside X and y (empty after it): a weight a row for steps of a Pipeline, or of
    # the Pipelines a search fits (core/meta_words.mojo `meta_steps_tell`), and whether a search's own row weights stay out
    # of its scores (a cross-validation tool's carrier: `meta_state_search_params`)
    var step_weights: MetaStepWeights
    var unscored: Bool
    # Lane w887, THE PIPELINE KIND: its steps as resolved nodes (ensemble/meta_pipeline_run.mojo `pipe_nodes`), made by
    # NEW from the step words, the plans' routes and the masks, which no fit, import or set_params of the state changes
    var pipe_nodes: PipeNodes
    # Lane w550-a7, THE MORE KINDS (ensemble/meta_more_run.mojo): their fitted words (`more_words`: OutputCode's book and
    # constant columns, a chain's order and each output's labels, SelfTraining's iteration count and end, a threshold
    # classifier's class codes and best threshold) and SelfTraining's codes (`more_codes`: transduction then
    # labeled_iter), both exported in the restore walk; `more_view` the int64 / int32 words an attribute read builds;
    # `more_fit` the fit-time admission's words (pos_label's class code, the class code of label 1; -2 when absent) and
    # `more_label_words` the labels' reprs (a scorer's refusal words), written before each fit of a threshold classifier
    var more_words: List[Float64]
    var more_codes: List[Int32]
    var more_view: List[Int64]
    var more_fit: List[Float64]
    var more_label_words: List[String]
    var more_bytes: List[UInt8]  # the texts an attribute read builds (`_export_transduction`, lane w971a)
    var more_text: List[Int32]  # one text code an attribute read hands out (termination_condition_, chain_method_)
    # THE ADOPTED ESTIMATORS (audit w550-a7a; lane w931: every prefit form, so a list): the fitted copies of the
    # estimators a cv='prefit', prefit=True or calibrated FrozenEstimator state was given (core/meta_words.mojo
    # META_BLOCK_ADOPT, adopted at the construction; `_prefit_keep`), one per adopted estimator, owned here (freed at
    # FREE, `_prefit_drop`), and the plans they were made on. Empty for every other state
    var more_prefit: List[Int]
    var prefit_plans: List[MemberPlan]
    # Lane w931: the classes each adopted base of a StackingClassifier was fitted on (META_BLOCK_PREFIT_LABELS; an empty
    # list for a base fitted on codes), how many, and their export words
    var prefit_labels: List[List[MemberLabels]]
    var fitted_labels: List[List[MemberLabels]]  # (those of the fitted estimators_: `prefit_labels` at the fit)
    var fitted_counts: List[Int]
    var prefit_label_words: List[Int64]
    # A SelectFromModel(prefit=True)'s importances as its adopted estimator gives them (`_prefit_read`: META_PREFIT_HEAD
    # head words, then the block), from which its mask is made under the settings of the moment
    var prefit_words: List[Float64]
    # Lane w931a: the words the fit of a state that adopted nothing raises (a selector's mask too), and those a clone of
    # this state would raise (empty: each adopted estimator is a FrozenEstimator, which a clone keeps); the plan store entry
    # whose given estimators `more_prefit` names (a nested state's, never freed here; 0: this state's own copies); the
    # plan's META_ADOPTS_* form
    var prefit_refusal: String
    var prefit_clone_words: String
    var prefit_lent: Int
    var adopts: Int
    # Lane meta-cross (wave 6): the word of the library whose code minted this state (core/member_state_table.mojo
    # MEMBER_STATE_LIBRARY). The store is one process-wide slot shared by name, and a META of one library runs a nested
    # META of the other through THAT library's member (ensemble/meta_admit.mojo THE NESTED META OF THE OTHER LIBRARY):
    # `_held` refuses a state another library minted, so this library's code never reads or frees it in place.
    var library: Int

    def __init__(out self):
        self.library = -1
        self.kind = 0
        self.flag = False
        self.stacked = False
        self.folds = 0
        self.cap = 0
        self.plans = List[MemberPlan]()
        self.weights = List[Float64]()
        self.stack_kinds = List[Int]()
        self.masks = List[Int]()
        self.vote_form = List[Float64]()
        self.glue = entry_ref_unresolved()
        self.fitted = False
        self.classes = 0
        self.features = 0
        self.scalar_words = List[Float64]()
        self.states = List[Int]()
        self.state_words = List[Int64]()
        self.pred_cols = List[Int]()
        self.pred_dtype = List[Int]()
        self.proba_cols = List[Int]()
        self.proba_dtype = List[Int]()
        self.dec_cols = List[Int]()
        self.dec_dtype = List[Int]()
        self.widths = List[Int]()
        self.width_words = List[Int64]()
        self.total = 0
        self.meta32 = List[Float32]()
        self.iota = List[Int32]()
        self.notice_owner = List[Int]()
        self.notice_words = List[List[Float64]]()
        self.notice_flat = List[Float64]()
        self.notice_cut = -1
        self.fail_notices = List[List[Float64]]()
        self.words = List[Float64]()
        self.fold_train = List[List[Int32]]()
        self.fold_test = List[List[Int32]]()
        self.split = MselSplitSpec()
        self.base_plans = List[MemberPlan]()
        self.base_masks = List[Int]()
        self.fit_y = 0
        self.fit_given = 0
        self.fit_given_dtype = MEMBER_F32
        self.unit_held = List[List[Int32]]()
        self.unit_codes = List[List[Int32]]()
        self.unit_rows = List[List[Int32]]()
        self.unit_cols = List[List[Int32]]()
        self.unit_oob = List[List[Int32]]()
        self.sample_rows = 0
        self.row_iota = List[Int32]()
        self.batch_weights = List[Float32]()
        self.bag_params = List[List[Float64]]()
        self.targets = List[List[Int32]]()
        self.cal_iso = List[Bool]()
        self.cal_a = List[Float64]()
        self.cal_b = List[Float64]()
        self.cal_m = List[Int]()
        self.cal_kx = List[List[Float64]]()
        self.cal_ky = List[List[Float64]]()
        self.pair_first = List[Int]()
        self.pair_count = List[Int]()
        self.cal_words = List[Float64]()
        self.draw_words = List[Int32]()
        self.oob_words = List[Float64]()
        self.batched = False
        self.batch_fraction = 0.0
        self.batch_bins = 0
        self.batch_seed = 0
        self.bag_kept = BagKept()
        self.ada_alphas = List[Float64]()
        self.ada_errors = List[Float64]()
        self.ada_words = List[Float64]()
        self.ada_imp = List[Float64]()
        self.ada_session = 0
        self.ada_forest = entry_ref_unresolved()
        self.ada_xcm = List[Float32]()
        self.metric = MetricRoute(entry_ref_unresolved().call, False, False)
        self.search_words = List[Float64]()
        self.search_refit = List[Float64]()
        self.scorer_words = List[Float64]()
        self.search_fit_failed = List[String]()
        self.search_score_failed = List[String]()
        self.target_fits = List[Int]()
        self.target_fit_failed = List[List[String]]()
        self.target_score_failed = List[List[String]]()
        self.target_notices = List[List[List[Float64]]]()
        self.target_error = String("")
        self.out_classes = List[Int]()
        self.cluster = entry_ref_unresolved()
        self.label_words = List[String]()
        self.search_kept = List[Int]()
        self.search_from = List[Int]()
        self.kepts = List[List[Int]]()
        self.held_told = List[Int]()
        self.frozen_read = List[List[MemberLabels]]()
        self.x_refusal = String("")
        self.other = MselOtherTier()
        self.seeded = List[SeedFitWords]()
        self.seeded_refit = List[SeedFitWords]()
        self.seeded_folds = 0
        self.seeded_block = 0
        self.seed_specs = List[SeedSpec]()
        self.seed_streams = List[Int]()
        self.seed_source = SeedSource()
        self.seed_origin = List[Int]()
        self.fold_states = List[Int]()
        self.fold_owner = List[Int]()
        self.fold_words = List[Int64]()
        self.rfe_run = ClsRunPlan(entry_ref_unresolved(), False, False, False, False, False)
        self.refusal = String("")
        self.refusal_late = False
        self.rfe_support = List[Float32]()
        self.rfe_ranking = List[Float32]()
        self.rfe_columns = List[Int32]()
        self.rfe_mask = List[UInt8]()
        self.rfe_indices = List[Int64]()
        self.rows_x = List[Int64]()
        self.rows_y = List[Int64]()
        self.rows_w = List[Int64]()
        self.rows_given = List[Int64]()
        self.rfe_words = List[Float64]()
        self.rfe_tail = List[Float64]()
        self.rfe_hops = List[Float64]()
        self.rfe_door = String("")
        self.rfe_door_at = 0
        self.rfe_weights = String("")
        self.bag_targets = List[Int]()
        self.loop_words = List[Float64]()
        self.feature_iota = List[Int32]()
        self.stack_words = List[Int32]()
        self.ii_steps = List[IterImpHeldStep]()
        self.ii_member = False
        self.ii_gil = 0
        self.pipe_blocks = List[List[Float32]]()
        self.pipe_label_values = List[Float32]()
        self.pipe_own_codes = List[Int32]()
        self.pipe_own_classes = 0
        self.step_weights = MetaStepWeights()
        self.unscored = False
        self.pipe_nodes = PipeNodes()
        self.more_words = List[Float64]()
        self.more_codes = List[Int32]()
        self.more_view = List[Int64]()
        self.more_fit = List[Float64]()
        self.more_label_words = List[String]()
        self.more_bytes = List[UInt8]()
        self.more_text = List[Int32]()
        self.more_prefit = List[Int]()
        self.prefit_plans = List[MemberPlan]()
        self.prefit_labels = List[List[MemberLabels]]()
        self.fitted_labels = List[List[MemberLabels]]()
        self.prefit_label_words = List[Int64]()
        self.fitted_counts = List[Int]()
        self.prefit_words = List[Float64]()
        self.prefit_refusal = String("")
        self.prefit_clone_words = String("")
        self.prefit_lent = 0
        self.adopts = META_ADOPTS_NONE


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# EnsembleMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same
# refusals; FREE's state is freed after the unlock). The library check (lane meta-cross) is the family's own word on
# top of the store's lookup (`_held`, `_release_held`): `library` is written once, at NEW, and never changes while the
# state is live, so reading it after the store's unlock answers what reading it under the lock did. V11: the store
# became MemberStoreTable[EnsembleMemberSlot] (generation / live moved from the slot to the store's cell); name and
# version moved together. (The plan store `_PLANS` below is a different store: its locked readers copy entries under
# its lock, so it is not this generic's; left as it is.)
# V2 (audit XC, wave 6): EnsembleMemberSlot gained the search and failure fields (`fail_notices`, `notice_cut`,
# `target_*`, ...) this wave (THE RULE, core/shared_slot.mojo).
# V3 (integration merge, wave 6): the slot's layout changed again with the IterativeImputer kind (lane ENS2,
# 03f5cd3028 / 8f450eb77f), merged after the V2 bump; the name and the version move together.
# V4 (pass 3 merge, 2026-12-06): the layout check saw the slot's layout change again with the device-lock and W1b
# merges (W1b: MemberLabels gained `text`); the name and the version move together.
# V5 (lane p3-e0b): EnsembleMemberSlot gained `rfe_door`, `rfe_door_at`, `rfe_weights` (audit-p3-e1d SHARED NEED 7),
# `bag_targets` (a C Bagging's deviance target codes) and `loop_words`, `feature_iota`, `stack_words` (the C
# attributes' views). (audit-p3-e0b: no layout change after V5; its decode guard reads the existing `flag`.)
# V6 (lane lack-a2): EnsembleMemberSlot gained `rfe_mask`, `rfe_indices` (RFE get_support).
# V7 (rt4r2-walk): EnsembleMemberSlot gained `vote_form` (META_BLOCK_VOTE_FORM).
# V10 (lane meta-cross, wave 6): EnsembleMemberSlot gained `library` (the minting library's word, checked by `_lookup`).
# V12 (audit store-rollout merge, 2026-12-10): both V11s at once -- the store became MemberStoreTable[EnsembleMemberSlot]
# (lane store-rollout) and EnsembleMemberSlot.ii_words was deleted (lane seams); name and version move together.
comptime _STORE = MemberStore[EnsembleMemberSlot, "MojolearnEnsembleMemberStoreV35", 35, "meta", _CHUNK, _INDEX_SPAN]  # V35 (lane w1001: EnsembleMemberSlot.batch_seed, bag_kept, pipe_own_codes, pipe_own_classes, step_weights, unscored); V34 (lane w974: EnsembleMemberSlot.kepts); V33 (lane w971: EnsembleMemberSlot.search_from, frozen_read, more_bytes); V32 (lane w941a: EnsembleMemberSlot.search_kept); V31 (lane w931a: EnsembleMemberSlot.fitted_counts, prefit_clone_words, prefit_lent, adopts); V30 (lane w931: EnsembleMemberSlot.more_prefit a list, prefit_plans, prefit_labels, fitted_labels, prefit_label_words, prefit_words, prefit_refusal); V29 (lane w887: EnsembleMemberSlot.pipe_nodes, a Pipeline's resolved steps); V27 (lane w720: EnsembleMemberSlot.scorer_words, a loaded RFECV's scorer); V26 (2026-12-22: MemberPlan gained log_proba_op / _query / _dtype, lane w695b); V25 (2026-12-22: SchemaValue gained the text-column view, lane w663); V24 (audit w550-a7a merge: both V23s at once); V23 (lane w550-a2: EnsembleMemberSlot.rfe_tail, the feature selectors' fitted tail) / (lane w550-a7: EnsembleMemberSlot.more_words, more_codes, more_view, more_fit, more_label_words, THE MORE KINDS); V22 (lane w520-s4a: EnsembleMemberSlot.ada_imp, AdaBoost's feature_importances_); V21 (2026-12-21, the scikit-learn alignment: refit_time_ and the search forwards; layout changed); V20: EnsembleMemberSlot.seed_specs, seed_streams, seed_source, seed_origin (2026-12-16, the seed of every nested fit); V19: EnsembleMemberSlot.seeded (2026-12-16, a RandomStream's seed of every fit); V18: lane w28-compose (EnsembleMemberSlot.pipe_label_values); V17: both V16s at once (lane w24-audit batch_weights + lane w25-pipeline pipe_blocks); V16: lane w24-audit (EnsembleMemberSlot.batch_weights) / lane w25-pipeline (pipe_blocks); V15: lane w22-meta (EnsembleMemberSlot.bag_params, sample_rows, row_iota); V13: the MemberPlan change of lane core-owed-f (MemberCwGiven); V9: the MemberPlan change of lane nested-meta (2026-12-09); V8: audit doors-meta G
comptime _SlotPtr = MutPointer[EnsembleMemberSlot, MutUntrackedOrigin]


def _mint() raises -> Int:
    """A new state, unfitted, of this library (lane meta-cross: the minting library's word), built outside the store's
    lock; its words are written by the caller, which owns it from here."""
    var state = EnsembleMemberSlot()
    state.library = MEMBER_STATE_LIBRARY  # lane meta-cross: the minting library (one word)
    return _STORE.mint(state^)


@always_inline
def _own(address: Int) raises -> Int:
    """lane meta-cross: a state another Mojolearn library minted (a nested META of that library, run through its own
    member) is never read or freed by this library's code. One compare per lookup, as before."""
    var library = _SlotPtr(unsafe_from_address=address)[].library
    if library != MEMBER_STATE_LIBRARY:
        raise Error(String(META_STATE_OTHER_LIBRARY) + String(library) + ")")
    return address


@always_inline
def _held(handle: Int) raises -> Int:
    """The state address of a live handle of this library (`_STORE.lookup`, then the library word); a released,
    foreign or made-up handle is refused in the store's words, another library's in META_STATE_OTHER_LIBRARY's."""
    return _own(_STORE.lookup(handle))


def _name(kind: Int) -> String:
    if kind == META_VOTE_CLASSIFIER:
        return String("VotingClassifier")
    if kind == META_VOTE_REGRESSOR:
        return String("VotingRegressor")
    if kind == META_STACK_CLASSIFIER:
        return String("StackingClassifier")
    if kind == META_OVR:
        return String("OneVsRestClassifier")
    if kind == META_CALIBRATED:
        return String("CalibratedClassifierCV")
    if kind == META_BAG_CLASSIFIER:
        return String("BaggingClassifier")
    if kind == META_BAG_REGRESSOR:
        return String("BaggingRegressor")
    if kind == META_ADA_CLASSIFIER:
        return String("AdaBoostClassifier")
    if kind == META_ADA_REGRESSOR:
        return String("AdaBoostRegressor")
    if _search_kind(kind):
        return String("BaseSearchCV")
    if kind == META_MULTI_CLASSIFIER:
        return String("MultiOutputClassifier")
    if kind == META_MULTI_REGRESSOR:
        return String("MultiOutputRegressor")
    if _rfe_kind(kind):
        return String("RFE")
    if kind == META_ITERIMP:
        return String("IterativeImputer")
    if _pipe_kind(kind):
        return String("Pipeline")
    if kind == META_UNION:
        return String("FeatureUnion")
    if kind == META_COLUMNS:
        return String("ColumnTransformer")
    if kind == META_TTR:
        return String("TransformedTargetRegressor")
    if kind == META_OVO:
        return String("OneVsOneClassifier")
    if kind == META_ECOC:
        return String("OutputCodeClassifier")
    if kind == META_CHAIN_CLASSIFIER:
        return String("ClassifierChain")
    if kind == META_CHAIN_REGRESSOR:
        return String("RegressorChain")
    if kind == META_SELF_TRAINING:
        return String("SelfTrainingClassifier")
    if kind == META_FIXED_THRESHOLD:
        return String("FixedThresholdClassifier")
    if kind == META_TUNED_THRESHOLD:
        return String("TunedThresholdClassifierCV")
    if kind == META_FROZEN:
        return String("FrozenEstimator")
    return String("StackingRegressor")


def _ada_close_session(slot: _SlotPtr):
    """Close the state's AdaBoost data session, if one is open, and drop the
    column-major X it was opened on (THE ADABOOST KIND). Never raises."""
    if slot[].ada_session > 0:
        var handle = slot[].ada_session
        slot[].ada_session = 0
        try:
            xf_session_close(slot[].ada_forest, handle)
        except:
            pass
    slot[].ada_xcm = List[Float32]()


def _drop_states(slot: _SlotPtr):
    """Free every nested state the slot owns. Never raises."""
    for u in range(len(slot[].states)):  # driver-loop: over the nested members (their states)
        if slot[].states[u] != 0 and u < len(slot[].plans):
            var call = MemberCall(slot[].plans[u].route, slot[].states[u])
            member_free(slot[].plans[u], call)
        slot[].states[u] = 0
    slot[].states = List[Int]()
    slot[].state_words = List[Int64]()
    # THE CV TOOLS' kept unit states (lane mf-msel5).
    for u in range(len(slot[].fold_states)):  # driver-loop: over the kept unit states (one release each)
        var c = slot[].fold_owner[u] if u < len(slot[].fold_owner) else -1
        if slot[].fold_states[u] != 0 and c >= 0 and c < len(slot[].base_plans):
            var call = MemberCall(slot[].base_plans[c].route, slot[].fold_states[u])
            member_free(slot[].base_plans[c], call)
        slot[].fold_states[u] = 0
    slot[].fold_states = List[Int]()
    slot[].fold_owner = List[Int]()
    slot[].fold_words = List[Int64]()
    slot[].fitted = False
    slot[].meta32 = List[Float32]()
    slot[].notice_owner = List[Int]()
    slot[].notice_words = List[List[Float64]]()
    slot[].notice_cut = -1
    slot[].unit_held = List[List[Int32]]()
    slot[].unit_codes = List[List[Int32]]()
    slot[].unit_rows = List[List[Int32]]()
    slot[].unit_cols = List[List[Int32]]()
    slot[].unit_oob = List[List[Int32]]()
    slot[].sample_rows = 0
    slot[].row_iota = List[Int32]()
    slot[].batch_weights = List[Float32]()
    slot[].targets = List[List[Int32]]()
    slot[].cal_iso = List[Bool]()
    slot[].cal_a = List[Float64]()
    slot[].cal_b = List[Float64]()
    slot[].cal_m = List[Int]()
    slot[].cal_kx = List[List[Float64]]()
    slot[].cal_ky = List[List[Float64]]()
    slot[].pair_first = List[Int]()
    slot[].pair_count = List[Int]()
    slot[].cal_words = List[Float64]()
    slot[].draw_words = List[Int32]()
    slot[].oob_words = List[Float64]()
    slot[].batched = False
    slot[].batch_fraction = 0.0
    slot[].batch_bins = 0
    slot[].batch_seed = 0
    _ada_close_session(slot)
    slot[].ada_alphas = List[Float64]()
    slot[].ada_errors = List[Float64]()
    slot[].ada_words = List[Float64]()
    slot[].search_words = List[Float64]()
    slot[].search_refit = List[Float64]()
    slot[].scorer_words = List[Float64]()
    slot[].out_classes = List[Int]()
    slot[].rfe_support = List[Float32]()
    slot[].rfe_ranking = List[Float32]()
    slot[].rfe_columns = List[Int32]()
    slot[].rfe_words = List[Float64]()
    slot[].rfe_tail = List[Float64]()  # lane w550-a2
    # lane p3-e0b: the C attributes' views (a fit that records no loop leaves `fit_loop_` absent, as the doors do)
    slot[].loop_words = List[Float64]()
    slot[].feature_iota = List[Int32]()
    slot[].stack_words = List[Int32]()
    # Lane ENS2, THE ITERATIVEIMPUTER KIND: its borrowed step states (forgotten, never freed here: audit lane
    # AIMP). (Lane seams: the kept run words and their free loop are deleted with `ii_words`.)
    slot[].ii_steps = List[IterImpHeldStep]()
    slot[].ii_member = False
    slot[].pipe_blocks = List[List[Float32]]()  # lane w25-pipeline: after the states that may borrow them (freed above)
    slot[].more_words = List[Float64]()  # lane w550-a7: THE MORE KINDS' fitted words (`more_fit` is the next fit's own)
    slot[].more_codes = List[Int32]()
    slot[].more_view = List[Int64]()
    slot[].more_bytes = List[UInt8]()
    # lane w3-fix-c (2026-11-23): `rfe_hops` is NEW's (the plan entry's dotted-getter path, as `rfe_run` and
    # `refusal`), not fitted state: FIT's `_drop_states` emptied it before `_fit_rfe` read it, so the rounds'
    # forwarded export read the base plan's NEW words (META_RFE_CLASSIFIER 14) as its first hop. The release
    # (`_STORE.release`, the whole state swapped out) still clears it.


# --------------------------------------------------------------- the masks


def _all(masks: List[Int], bit: Int) -> Bool:
    for u in range(len(masks)):  # driver-loop: over the nested kinds (one mask each)
        if (masks[u] & bit) == 0:
            return False
    return True


def _any(masks: List[Int], bit: Int) -> Bool:
    for u in range(len(masks)):  # driver-loop: over the nested kinds (one mask each)
        if (masks[u] & bit) != 0:
            return True
    return False


def _transformer_search(masks: List[Int]) -> Bool:
    """A search over pure transformers (lane w3f5-b): every candidate
    transforms and none predicts, so its scorers read transform(X) against
    y as given (a reconstruction error with y = X): a 2-D y is the scorers'."""
    return len(masks) > 0 and _all(masks, MEMBER_CAN_TRANSFORM) and not _any(masks, MEMBER_CAN_PREDICT)


def _reads_given(slot: _SlotPtr, masks: List[Int]) -> Int:
    """`MEMBER_READS_Y_GIVEN` of a META state (core/member_abi.mojo, lane
    mf-tail5; kind-exact): a REGRESSOR kind whose own splitter is stratified
    (Stacking's, the search's: `_split_folds` codes the targets' values), or
    one holding a nested kind that reads it (`_add_drawn` hands it on). A
    classifier kind reads class codes, never the given y."""
    if _classifier_kind(slot[].kind):
        return 0
    if (slot[].split.kind != MSEL_SPEC_NONE and msel_spec_stratified(slot[].split.kind)) or _any(masks, MEMBER_READS_Y_GIVEN):
        return MEMBER_READS_Y_GIVEN
    # lane w3f2-cal: a regressor search's scorers print y_true as it was
    # given in a refusal (core/msel_scorer_run.mojo `_unknown_label_words`,
    # `_label_text`): the given y is a view read once at UNPACK, handed on
    # only to the candidates whose kind reads it (`_add_drawn`), so nothing
    # else changes.
    if slot[].kind == META_SEARCH_REGRESSOR:
        return MEMBER_READS_Y_GIVEN
    return 0


def _kind_mask(kind: Int, flag: Bool, masks: List[Int]) -> Int:
    """The kind-exact capability mask of a META state over nested kinds
    `masks` (module note, KIND-EXACT BITS; a unit kind: its base's one
    mask). A unit kind answers what the door's operations of its class
    answer: OneVsRest predict_proba when its base has it, Calibrated and a
    Bagging classifier predict_proba always (their admission requires the
    base's scores), sample weights for Bagging only (the OneVsRest and
    Calibrated fits take none), decision_function for AdaBoost and for a Bagging classifier whose base has one."""
    var mask = MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_BORROWS_FIT
    if _classifier_kind(kind):
        mask |= MEMBER_CAN_CLASSIFIER
    if _bag_kind(kind):
        # lane w17-core (w17-python C3): a bag's fit keeps notices (scikit-learn's bootstrap=False sample_weight
        # UserWarning, `_bag_fit`), exported as MEMBER_BLOCK_NOTICES (`_export`) and rendered by
        # mojolearn_estimator_notice; without the bit no adapter read them
        mask |= MEMBER_CAN_NOTICES
    if _search_kind(kind):
        # THE SEARCH KIND: what every candidate answers (the refitted best may
        # be any of them); a fit takes no sample weights.
        if len(masks) > 0 and _all(masks, MEMBER_CAN_PREDICT_PROBA):
            mask |= MEMBER_CAN_PREDICT_PROBA
        if len(masks) > 0 and _all(masks, MEMBER_CAN_DECISION):
            mask |= MEMBER_CAN_DECISION
        if len(masks) > 0 and _all(masks, MEMBER_CAN_SCORE):
            mask |= MEMBER_CAN_SCORE
        # lane w520-s5a: score_samples and inverse_transform, delegated to best_estimator_ (`_forward_best`), when
        # every candidate answers them (a Pipeline over the search reads these bits for its own inverse_transform)
        if len(masks) > 0 and _all(masks, MEMBER_CAN_SCORE_SAMPLES):
            mask |= MEMBER_CAN_SCORE_SAMPLES
        if len(masks) > 0 and _all(masks, MEMBER_CAN_INVERSE_TRANSFORM):
            mask |= MEMBER_CAN_INVERSE_TRANSFORM
        if (len(masks) > 0 and _all(masks, MEMBER_CAN_MULTI_OUTPUT)) or _transformer_search(masks):
            # LANE w3-fix-6: a pure-transformer search takes a 2-D y too (its
            # scorers', `_fit` two_d), so the search fit's UNPACK
            # (bindings/msel_member_units_door.mojo `two_d`) admits it as
            # rows x outputs; before, it refused "RandomizedSearchCV currently
            # requires one target" (test_public_model_selection_verifier_gaps
            # transform_delegates_to_refitted_native_scaler).
            mask |= MEMBER_CAN_MULTI_OUTPUT
        if len(masks) > 0 and _all(masks, MEMBER_CAN_STEPS):
            # lane w3f5-c: a search over sequence members (recurrent, CNN)
            # takes their (rows, T, F) X; the RUN hands the steps on.
            mask |= MEMBER_CAN_STEPS
        if len(masks) > 0 and _all(masks, MEMBER_GIL_FREE):
            mask |= MEMBER_GIL_FREE
        elif len(masks) > 0 and _all_either(masks):
            mask |= MEMBER_GIL_DOOR
        # THE RESIDENT ROUTE (lane mf-search5): `flag` is the admission's
        # word that the search's fold rows may stay on the device (its own
        # `device` is not 'cpu' beside a GPU set and no candidate names a
        # `device`); then a caller in a resident scope hands the fit its
        # scope and X's pin (`_fit_search`), for the candidates that keep X
        # resident.
        if flag and _any(masks, MEMBER_CAN_SCOPE):
            mask |= MEMBER_CAN_SCOPE
        return mask
    if _unit_kind(kind):
        var base = masks[0] if len(masks) > 0 else 0
        if _multi_kind(kind):
            # THE MULTI-OUTPUT KIND: predict and score over a 2-D y; the base's
            # sample weights (MultiOutput's fit hands them to every output).
            mask |= MEMBER_CAN_MULTI_OUTPUT | MEMBER_CAN_SCORE
            if kind == META_MULTI_CLASSIFIER and (base & MEMBER_CAN_PREDICT_PROBA) != 0:
                # (lane mf-tail5) predict_proba: every output's block in one float64 dst
                mask |= MEMBER_CAN_PREDICT_PROBA
        if kind == META_CALIBRATED or kind == META_BAG_CLASSIFIER:
            mask |= MEMBER_CAN_PREDICT_PROBA
        if kind == META_CALIBRATED and (base & (MEMBER_CAN_DECISION | MEMBER_CAN_PREDICT_PROBA)) == 0:
            # THE FIT ROUTE IS THE MEMBER'S (wave 4j): a base without scores is admitted for its fit alone
            # (whose FIT refuses it); the calibrated predict reads them, so predict is not served.
            mask &= ~(MEMBER_CAN_PREDICT | MEMBER_CAN_PREDICT_PROBA)
        elif kind == META_ADA_CLASSIFIER:
            # AdaBoostClassifier's predict_proba and decision_function
            mask |= MEMBER_CAN_PREDICT_PROBA | MEMBER_CAN_DECISION
        elif kind == META_OVR and (base & MEMBER_CAN_PREDICT_PROBA) != 0:
            mask |= MEMBER_CAN_PREDICT_PROBA
        elif kind == META_BAG_CLASSIFIER and (base & MEMBER_CAN_DECISION) != 0:
            # lane w24-audit: BaggingClassifier.decision_function when its base has one (scikit-learn's
            # `available_if(_estimator_has("decision_function"))`; `_predict_bag`)
            mask |= MEMBER_CAN_DECISION
        if kind == META_OVR and (base & MEMBER_CAN_DECISION) != 0:
            # w520-s2 (scikit-learn's OneVsRestClassifier.decision_function, available when the base has one): each
            # unit's decision column (`_predict_ovr`)
            mask |= MEMBER_CAN_DECISION
        if (kind == META_OVR or _multi_kind(kind)) and (base & MEMBER_CAN_PARTIAL_FIT) != 0:
            # w520-s2 (scikit-learn's OneVsRestClassifier / MultiOutput*.partial_fit, available when the base has
            # one): one more batch for every unit (`_partial_fit_units`)
            mask |= MEMBER_CAN_PARTIAL_FIT
        if kind == META_OVR and ((base & MEMBER_CAN_PREDICT) == 0
                                 or (base & (MEMBER_CAN_DECISION | MEMBER_CAN_PREDICT_PROBA)) == 0):
            # THE FIT ROUTE IS THE MEMBER'S (wave 4i): a fit admission takes a base with a native fit
            # alone; the OneVsRest predict needs its scores, so without them only FIT is served.
            mask &= ~MEMBER_CAN_PREDICT
        if _multi_kind(kind) and (base & MEMBER_CAN_SAMPLE_WEIGHT) != 0:
            mask |= MEMBER_CAN_SAMPLE_WEIGHT
        if _indexed_kind(kind) and (base & MEMBER_CAN_ROW_INDEX) != 0:
            # THE INDEXED ROWS (lane vdf-meta2): every unit is the base, which reads a row index; the
            # scope and X's pin go on to it when it keeps X resident (route-exact: never on a CPU route).
            mask |= MEMBER_CAN_ROW_INDEX
            if (base & MEMBER_CAN_SCOPE) != 0:
                mask |= MEMBER_CAN_SCOPE
        if _bag_kind(kind):
            # Bagging (lane w3f3-h, scikit-learn 1.9.1 _bagging.py:82-93,
            # 164-178): the caller's weights only drive the row draw; a base
            # that takes sample_weight is handed the draw's counts, one that
            # takes none the gathered draw, so the base's bit is not read.
            mask |= MEMBER_CAN_SAMPLE_WEIGHT
        if _ada_kind(kind):
            # AdaBoost (lane mf-split4b): the caller's float32 sample weights
            # are the words its door normalizes (`_fit_ada`); every round
            # hands its base its own boosting weights (whatever the caller
            # gave), so the base's bit is not read.
            mask |= MEMBER_CAN_SAMPLE_WEIGHT
        # A Bagging entry's batched forest (its second mask) runs on the same
        # thread rules: the GIL bits both kinds have.
        if len(masks) > 0 and _all(masks, MEMBER_GIL_FREE):
            mask |= MEMBER_GIL_FREE
        elif len(masks) > 0 and _all_either(masks):
            mask |= MEMBER_GIL_DOOR
        return mask
    if len(masks) > 0:
        var final = masks[len(masks) - 1]
        if kind == META_VOTE_CLASSIFIER and flag and _all(masks, MEMBER_CAN_PREDICT_PROBA):
            mask |= MEMBER_CAN_PREDICT_PROBA
        # THE FIT ROUTE IS THE MEMBER'S (wave 4i): a fit admission takes nested members with a native fit
        # alone (as the door's clone set did); predict is served only when every member the predict
        # reads answers it: a soft vote's probabilities, a hard vote's or a regressor vote's predictions,
        # a stack's final estimator (its bases' stack methods are asked at every admission).
        var predicts = True
        if kind == META_VOTE_CLASSIFIER and flag:
            predicts = _all(masks, MEMBER_CAN_PREDICT_PROBA)
        elif _stack_kind_code(kind):
            predicts = (final & MEMBER_CAN_PREDICT) != 0
        else:
            predicts = _all(masks, MEMBER_CAN_PREDICT)
        if not predicts:
            mask &= ~MEMBER_CAN_PREDICT
        # TRANSFORM (audit-p3-e1a SHARED NEED 3c, applied by lane p3-e0b): what the vote's predict reads (a soft
        # vote the probabilities, else the predictions); a stack's bases' stack methods are asked at every admission
        if _stack_kind_code(kind) or predicts:
            mask |= MEMBER_CAN_TRANSFORM
        if kind == META_STACK_CLASSIFIER:
            if (final & MEMBER_CAN_PREDICT_PROBA) != 0:
                mask |= MEMBER_CAN_PREDICT_PROBA
            if (final & MEMBER_CAN_DECISION) != 0:
                mask |= MEMBER_CAN_DECISION
        if _indexed_kind(kind) and _all(masks, MEMBER_CAN_ROW_INDEX):
            # THE INDEXED ROWS (lane vdf-meta2): a vote hands the caller's row index to every member, so
            # only when every member reads one (no member gathers its own copy); the scope and X's pin
            # go to the members that keep X resident.
            mask |= MEMBER_CAN_ROW_INDEX
            if _any(masks, MEMBER_CAN_SCOPE):
                mask |= MEMBER_CAN_SCOPE
    if _all(masks, MEMBER_CAN_SAMPLE_WEIGHT):
        mask |= MEMBER_CAN_SAMPLE_WEIGHT
    if _all(masks, MEMBER_GIL_FREE):
        mask |= MEMBER_GIL_FREE
    elif _all_either(masks):
        mask |= MEMBER_GIL_DOOR
    return mask


def _all_either(masks: List[Int]) -> Bool:
    for u in range(len(masks)):  # driver-loop: over the nested kinds (one mask each)
        if (masks[u] & (MEMBER_GIL_FREE | MEMBER_GIL_DOOR)) == 0:
            return False
    return True


#: lane w520-s5a: inverse_transform and score_samples are in the family's union (Pipeline's pipe_mask, the searches'
#: delegations to best_estimator_, RFE's SelectorMixin inverse_transform)
comptime _UNION = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_PREDICT_PROBA | MEMBER_CAN_DECISION
    | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_CAN_CLASSIFIER | MEMBER_CAN_SAMPLE_WEIGHT | MEMBER_BORROWS_FIT
    | MEMBER_GIL_FREE | MEMBER_GIL_DOOR | MEMBER_CAN_SCORE | MEMBER_CAN_MULTI_OUTPUT | MEMBER_CAN_SCOPE
    | MEMBER_CAN_TRANSFORM | MEMBER_READS_Y_GIVEN | MEMBER_CAN_STEPS | MEMBER_CAN_ROW_INDEX
    | MEMBER_CAN_INVERSE_TRANSFORM | MEMBER_CAN_SCORE_SAMPLES
    | MEMBER_CAN_PARTIAL_FIT)  # w520-s2: OneVsRest / MultiOutput partial_fit


def _set_word(mask: Int) -> UInt8:
    """THE GIL RULE word of a nested member in its set."""
    if (mask & MEMBER_GIL_FREE) != 0:
        return MEMBER_SET_WORKER
    if (mask & MEMBER_GIL_DOOR) != 0:
        return MEMBER_SET_TURN_RELEASED
    return MEMBER_SET_TURN_HELD


# ------------------------------------------------------------------ NEW


def _glue_of(call: _CallPtr) raises -> EntryRef:
    """THE TREES GLUE A STATE RUNS ON, once per NEW (lane p3-e0, pass 3; the precedent of lane cfix-c for DART,
    core/trees_dart_rounds_run.mojo): the entry the META plan's route CARRIES in `second` when it carries one (the
    C library's route row, core/member_route_rows_meta.mojo `meta_route`: x_trees_glue_v1 named at compile time,
    no table read), else the entry resolved by key from the x_trees table a Python image published, as every
    state resolved it before (the Python admission, bindings/member_ensemble_boundary_door.mojo `_finish`, builds a
    route with no `second`). Both name the same function with the same layout word (xtrees/glue_calls.mojo `xt_ref`,
    `entry_ref_word(mode, vendor, XT_OP_COUNT)`): the same runs, the same bits. The table branch is removed with the
    Python door's switch to the generated adapter (spec 7.4 PY2), or when that door's `_finish` sets `route.second`
    itself (RESULT p3-e0 "REMOVAL OWED")."""
    if call[].route.has_second:
        return call[].route.second
    return xt_ref(TreesEntryKey(call[].route.mode, call[].route.vendor))


def _new(call: _CallPtr) raises:
    if call[].param_count != META_PARAM_COUNT or not call[].params:
        raise Error("member ABI: a meta member takes " + String(META_PARAM_COUNT) + " parameters (kind, plan, soft or "
            + "passthrough, folds, worker bound, serving, the price of its nested fits)")
    var words = _F64P(unsafe_from_address=call[].params)
    var kind = Int(words[unsafe_offset=0])
    if kind == META_ITERIMP:
        _new_iterimp(call)
        return
    if kind < META_VOTE_CLASSIFIER or (kind > META_KIND_LAST and not _named_kind(kind)):
        raise Error("member ABI: unknown meta member kind")
    var plan_address = _plan_lookup(Int(words[unsafe_offset=1]))
    var state = _mint()
    var store = _PLANS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    slot[].kind = kind
    slot[].flag = words[unsafe_offset=2] != 0.0
    slot[].stacked = kind == META_VOTE_CLASSIFIER and words[unsafe_offset=2] == 2.0
    slot[].folds = Int(words[unsafe_offset=3])
    slot[].cap = Int(words[unsafe_offset=4])
    shared_slot_lock(lock)
    try:
        var entry = _PlanSlotPtr(unsafe_from_address=plan_address)
        slot[].plans = entry[].plans.copy()
        slot[].weights = entry[].weights.copy()
        slot[].stack_kinds = entry[].stack_kinds.copy()
        slot[].masks = entry[].masks.copy()
        slot[].words = entry[].words.copy()
        slot[].fold_train = entry[].fold_train.copy()
        slot[].fold_test = entry[].fold_test.copy()
        slot[].metric = entry[].metric
        slot[].split = entry[].split.copy()
        slot[].cluster = entry[].cluster
        slot[].label_words = entry[].label_words.copy()
        slot[].search_kept = entry[].search_kept.copy()
        slot[].search_from = entry[].search_from.copy()  # (empty lists for every plan over no frozen classifier)
        slot[].kepts = entry[].kepts.copy()  # (empty for every plan but a search's over a y that holds the label -1)
        slot[].frozen_read = entry[].frozen_read.copy()
        slot[].x_refusal = entry[].x_refusal.copy()
        slot[].other = entry[].other.copy()
        slot[].seeded = entry[].seeded.copy()  # (empty lists for a search given no RandomStream)
        slot[].seeded_refit = entry[].seeded_refit.copy()
        slot[].seeded_folds = entry[].seeded_folds
        slot[].seeded_block = entry[].seeded_block
        if len(entry[].seed_specs) > 0:  # (one length test for an entry given no stream)
            slot[].seed_specs = entry[].seed_specs.copy()
            slot[].seed_streams = entry[].seed_streams.copy()
        slot[].rfe_run = entry[].rfe_run
        slot[].refusal = entry[].refusal.copy()
        slot[].refusal_late = entry[].refusal_late
        slot[].rfe_hops = entry[].rfe_hops.copy()
        slot[].rfe_door = entry[].rfe_door.copy()
        slot[].rfe_door_at = entry[].rfe_door_at
        slot[].rfe_weights = entry[].rfe_weights.copy()
        slot[].bag_targets = entry[].bag_targets.copy()
        slot[].bag_params = entry[].bag_params.copy()  # lane w22-meta: empty for every entry but a general Bagging's
        slot[].adopts = entry[].adopts  # lane w931a: one word, read by `_fit`
    finally:
        shared_slot_unlock(lock)
    try:
        if _refused_first(slot):
            # THE DOOR'S REFUSAL (lane mf-refuse5): its FIT raises the words first; nothing to check.
            slot[].glue = _glue_of(call)
            call[].state = state
            return
        # A RIDGE-ONLY MultiOutputRegressor plan (lane 7 wave 5; the flag word, a public fit over a plain
        # Ridge whose unit the leaf member does not serve) holds none: its FIT is THE ONE-PROGRAM RIDGE only.
        var ridge_only = kind == META_MULTI_REGRESSOR and slot[].flag
        # (a Pipeline of passthrough steps holds none: its transform is X itself, lane w25-pipeline)
        if len(slot[].plans) == 0 and not ridge_only and not _named_kind(kind):
            raise Error("member ABI: a meta member plan holds no members")
        var user_folds = len(slot[].fold_test)
        # THE SPLITTER CV: its fold count is the fit's (word 3 is 0).
        var splitter = slot[].split.kind != MSEL_SPEC_NONE
        if len(slot[].fold_train) != user_folds:
            raise Error("member ABI: a meta member's user folds need a train and a test side each")
        if _stack_kind_code(kind) and (len(slot[].stack_kinds) + 1 != len(slot[].plans)
                                       or (slot[].folds < 2 and user_folds == 0 and not splitter)):
            raise Error("member ABI: a stacking member needs its members, its final estimator and cv >= 2")
        if _search_kind(kind):
            var count = Int(slot[].words[META_SEARCH_COUNT]) if len(slot[].words) >= META_SEARCH_WORDS else -1
            var plain = _search_groups_end(slot[].words, count) if count >= 0 else -1
            # lane w28-compose: or a halving search's ask (its own length)
            var halving_ask = plain >= 0 and msel_halving_ask_at(slot[].words, plain)
            if (count < 0 or plain < 0
                    or (len(slot[].words) != plain and len(slot[].words) != plain + META_SEARCH_TOOL_WORDS
                        and not (halving_ask
                                 and len(slot[].words) == plain + msel_halving_ask_length(slot[].words, plain)))
                    or len(slot[].masks) != len(slot[].plans) or (slot[].folds < 2 and user_folds == 0 and not splitter)
                    or (count > 0 and (slot[].words[META_SEARCH_REFIT_SCORER] < 0.0
                                       or Int(slot[].words[META_SEARCH_REFIT_SCORER]) >= count))):
                raise Error("member ABI: a search member needs its candidates, one mask each, its "
                            + String(META_SEARCH_WORDS) + " settings words, one scorer word group per "
                            + "scorer, a refit scorer among them and cv >= 2")
            slot[].base_plans = slot[].plans.copy()
            slot[].base_masks = slot[].masks.copy()
        elif _pipe_kind(kind):
            # THE PIPELINE KIND (lane w25-pipeline): its step words name every nested plan once, in step order
            if len(slot[].masks) != len(slot[].plans) or not pipe_words_ok(slot[].words, len(slot[].plans)):
                raise Error("member ABI: a Pipeline member needs its step words (the step count, then each step's "
                            + "plan or passthrough) and one mask per fitted step")
            slot[].pipe_nodes = pipe_nodes(slot[].words, slot[].plans, slot[].masks, kind == META_PIPE_CLASSIFIER)
        elif _union_kind(kind):
            # THE UNION KIND (lane w25-pipeline): its entry words name every nested plan once, in entry order
            if len(slot[].masks) != len(slot[].plans) or not union_words_ok(slot[].words, len(slot[].plans)):
                raise Error("member ABI: a " + _name(kind) + " member needs its entry words (each entry's plan, drop "
                            + "or passthrough, weight and columns) and one mask per estimator entry")
        elif kind == META_TTR:
            if len(slot[].masks) != len(slot[].plans) or not ttr_words_ok(slot[].words, len(slot[].plans)):
                raise Error("member ABI: a TransformedTargetRegressor member needs its regressor (and transformer), "
                            + "one mask each and its two words")
        elif _more_kind(kind):
            # THE MORE KINDS (lane w550-a7): one base estimator and mask, the kind's settings words (ensemble/
            # meta_more_run.mojo `more_words_ok`); the base copied per unit at each fit or import (`_expand`)
            if len(slot[].plans) != 1 or len(slot[].masks) != 1 or not more_words_ok(
                    kind == META_OVO, kind == META_ECOC, kind == META_CHAIN_CLASSIFIER or kind == META_CHAIN_REGRESSOR,
                    kind == META_SELF_TRAINING, kind == META_FIXED_THRESHOLD, kind == META_TUNED_THRESHOLD,
                    slot[].words):
                raise Error("member ABI: a " + _name(kind) + " member needs its one base estimator, its mask and its "
                            + "settings words")
            slot[].base_plans = slot[].plans.copy()
            slot[].base_masks = slot[].masks.copy()
        elif _rfe_kind(kind):
            # lane w550-a2: a selector on this kind carries its tail after the eleven words, and RFECV /
            # SequentialFeatureSelector a second plan once their fit admitted it (the cross-validation carrier)
            var mode = _rfe_mode(slot[].words)
            var tailed = (len(slot[].words) > META_RFE_WORDS and mode >= RFE_MODE_FROM_MODEL
                          and mode <= RFE_MODE_SEQUENTIAL)
            var plans = len(slot[].plans)
            var plans_ok = plans == 1 or (plans == 2 and (mode == RFE_MODE_CV or mode == RFE_MODE_SEQUENTIAL))
            if (not plans_ok or len(slot[].masks) != plans
                    or (len(slot[].words) != META_RFE_WORDS and not tailed)):
                raise Error("member ABI: an RFE member needs its one estimator, its mask and its "
                            + String(META_RFE_WORDS) + " settings words")
            slot[].base_plans = slot[].plans.copy()
            slot[].base_masks = slot[].masks.copy()
        elif _unit_kind(kind):
            var need = META_OVR_WORDS
            if kind == META_CALIBRATED:
                need = META_CAL_WORDS
            elif _bag_kind(kind):
                need = META_BAG_WORDS
            elif _ada_kind(kind):
                need = META_ADA_WORDS
            elif _multi_kind(kind):
                need = META_MULTI_WORDS
            # A Bagging or AdaBoost entry may carry its tree's class-weight
            # tail after its settings words (META_CW_*, lane mf-split4; none:
            # no class_weight).
            if (_bag_kind(kind) or _ada_kind(kind)) and len(slot[].words) >= need + META_CW_HEAD:
                need += _cw_tail_words(slot[].words, need)
            # A Bagging entry may hold a second plan: its batched forest.
            var plans = 1
            if _bag_kind(kind) and len(slot[].words) == need and slot[].words[META_BAG_BATCHED] != 0.0:
                plans = 2
            if ridge_only:
                plans = 0
            elif kind == META_MULTI_CLASSIFIER and len(slot[].plans) > 1:
                # THE OUTPUT PLANS (lane L7d, wave 6): the public MultiOutputClassifier fit admits the base once per
                # output when a class_weight dict or a nested meta-estimator reads that output's own labels (as
                # the door's member set admitted one clone per output); `_fit_multi` checks the count.
                plans = len(slot[].plans)
            elif kind == META_CALIBRATED and len(slot[].plans) == 2 and slot[].words[META_CAL_ENSEMBLE] == 0.0:
                plans = 2  # the folds' units have a plan of their own (`meta_plan_fold_plan`)
            if len(slot[].plans) != plans or len(slot[].masks) != plans or len(slot[].words) != need:
                raise Error("member ABI: a " + _name(kind) + " member needs its one base estimator and its "
                            + String(need) + " settings words")
            if kind == META_CALIBRATED and slot[].folds < 2 and user_folds == 0 and not splitter:
                raise Error("member ABI: a CalibratedClassifierCV member needs cv >= 2 or its listed folds")
            if _ada_kind(kind):
                var family = slot[].plans[0].family
                if (family != MEMBER_FAMILY_TREE and family != MEMBER_FAMILY_FOREST
                        and family != MEMBER_FAMILY_EXTRA_TREES):
                    raise Error("member ABI: an " + _name(kind) + " member's base is a tree, forest or "
                                + "extra-trees member")
                if slot[].words[META_ADA_NATIVE] != 0.0 and family != MEMBER_FAMILY_TREE:
                    raise Error("member ABI: an " + _name(kind) + " member's session rounds fit a decision tree")
                if Int(slot[].words[META_ADA_COUNT]) < 1:
                    raise Error("member ABI: an " + _name(kind) + " member needs n_estimators >= 1")
            slot[].base_plans = slot[].plans.copy()
            slot[].base_masks = slot[].masks.copy()
        elif not _stack_kind_code(kind) and len(slot[].weights) != len(slot[].plans):
            raise Error("member ABI: a voting member needs one weight per member")
        # The glue entry of the x_trees image this META entry runs on,
        # resolved once per state (never per call): the plan's (`_glue_of`).
        slot[].glue = _glue_of(call)
        if slot[].adopts != META_ADOPTS_NONE:
            _given_new(slot, Int(words[unsafe_offset=1]))  # lane w931a: the estimators it uses as they were fitted
    except error:
        _ = _STORE.release(state)  # this library's state (minted above): the store's release, its words freed after
        raise error^
    call[].state = state


# ------------------------------------------------------------------ helpers


def _nested_outputs(slot: _SlotPtr) raises:
    """After a fit or import: each nested member's columns and element type
    per operation it answers (asked of its fitted state once)."""
    var count = len(slot[].plans)
    slot[].pred_cols = List[Int](length=count, fill=0)
    slot[].pred_dtype = List[Int](length=count, fill=MEMBER_F32)
    slot[].proba_cols = List[Int](length=count, fill=0)
    slot[].proba_dtype = List[Int](length=count, fill=MEMBER_F32)
    slot[].dec_cols = List[Int](length=count, fill=0)
    slot[].dec_dtype = List[Int](length=count, fill=MEMBER_F32)
    for u in range(count):  # driver-loop: over the nested members (one OUTPUTS question per operation)
        if slot[].states[u] == 0:
            continue  # not fitted yet (a stack's final, during its fit)
        var plan = slot[].plans[u].copy()
        var call = member_call_of(plan, slot[].states[u])
        # LANE w3f3-b (row 2): a nested member that does not predict (a
        # search's refitted encoder, scaler or decomposition, scored only by
        # refusal-only rows: core/msel_search_run.mojo `no_predict`) is not
        # asked its predict columns; its OUTPUTS answer raised "a <family>
        # member has no predict" out of the refit, where scikit-learn's
        # search refits it and keeps it (predict then raises, as here: no
        # route reads pred_cols of a member without the bit).
        if plan.member.can(MEMBER_CAN_PREDICT) and (slot[].masks[u] & MEMBER_CAN_PREDICT) != 0:
            slot[].pred_cols[u] = member_outputs_of(plan, call, MEMBER_OP_PREDICT)
            slot[].pred_dtype[u] = member_step_dtype(call)
        if plan.member.can(MEMBER_CAN_PREDICT_PROBA) and (slot[].masks[u] & MEMBER_CAN_PREDICT_PROBA) != 0:
            slot[].proba_cols[u] = member_outputs_of(plan, call, MEMBER_OP_PREDICT_PROBA)
            slot[].proba_dtype[u] = member_step_dtype(call)
            if slot[].proba_dtype[u] == MEMBER_F64 and (slot[].masks[u] & MEMBER_PROBA_F32_EXACT) != 0:
                # a member that computes its probabilities in float32 (the forests and trees: MEMBER_PROBA_F32_EXACT)
                # is asked for those float32 words: no widening pass in the member and no narrowing pass in the
                # vote run (xtrees/trees_meta_vote_run.mojo `member_f32_block`) on every predict_proba; the same
                # values. Two compares per member, once per fit or import
                slot[].proba_dtype[u] = MEMBER_F32
        if plan.member.can(MEMBER_CAN_DECISION) and (slot[].masks[u] & MEMBER_CAN_DECISION) != 0:
            slot[].dec_cols[u] = member_outputs_of(plan, call, MEMBER_OP_DECISION)
            slot[].dec_dtype[u] = member_step_dtype(call)
    slot[].iota = List[Int32](length=max(slot[].classes, 1), fill=Int32(0))
    for c in range(slot[].classes):  # small-loop(the class columns 0 .. classes-1, once per fit)
        slot[].iota[c] = Int32(c)
    slot[].state_words = List[Int64](length=count, fill=Int64(0))
    for u in range(count):  # driver-loop: over the nested members (the export view)
        slot[].state_words[u] = Int64(slot[].states[u])
    # [features, classes]; a Bagging state adds [batched, max_samples, bins]
    # (THE BATCHED ROUTE: the words PACK writes into the public forest).
    slot[].scalar_words = [Float64(slot[].features), Float64(slot[].classes)]
    if slot[].kind == META_OVO:
        slot[].scalar_words.append(Float64(count))  # lane w983: `pairwise_indices_`' item count
    if _bag_kind(slot[].kind):
        slot[].scalar_words.append(1.0 if slot[].batched else 0.0)
        slot[].scalar_words.append(slot[].batch_fraction)
        slot[].scalar_words.append(Float64(slot[].batch_bins))
        # META_SCALAR_BAG_UNITS (lane p3-e0b): `estimators_features_`' item count, the Python PACK's list length
        # (THE BATCHED ROUTE: one all-columns item per tree, n_estimators; else one per unit)
        var units = len(slot[].states)
        if slot[].batched and len(slot[].states) == 1 and slot[].states[0] != 0:
            # (lane w1001) the trees the forest holds: after a set_params(n_estimators=) the parameter is another number
            units = _bag_forest_trees(slot[].plans[0], slot[].states[0])
        slot[].scalar_words.append(Float64(units))
        slot[].scalar_words.append(Float64(slot[].batch_seed >> 32))  # META_SCALAR_BAG_SEED, its two halves
        slot[].scalar_words.append(Float64(slot[].batch_seed & 0xFFFFFFFF))
        # the every-column list 0 .. d-1 the items of units over every feature view (once per fit or import)
        slot[].feature_iota = List[Int32](length=max(slot[].features, 1), fill=Int32(0))
        for j in range(slot[].features):  # small-loop(the column numbers 0 .. d-1, once per fit)
            slot[].feature_iota[j] = Int32(j)
    if _stack_kind_code(slot[].kind):
        # META_BLOCK_STACK_METHODS (lane p3-e0b): `stack_method_`'s codes, one per stacked member
        slot[].stack_words = List[Int32](length=len(slot[].stack_kinds), fill=Int32(0))
        for j in range(len(slot[].stack_kinds)):  # small-loop(the stacked members)
            slot[].stack_words[j] = Int32(slot[].stack_kinds[j])
    slot[].width_words = List[Int64](length=len(slot[].widths), fill=Int64(0))
    for j in range(len(slot[].widths)):  # driver-loop: over the stacked members (the export view)
        slot[].width_words[j] = Int64(slot[].widths[j])


def _member_of(slot: _SlotPtr, u: Int, state: Int, operation: Int, weight: Float64) -> VoteMember:
    """Nested member `u` over `state` as a RUN's `VoteMember` (its plan read
    in place: the slot's list never moves while the state lives)."""
    var cols = slot[].pred_cols[u]
    var dtype = slot[].pred_dtype[u]
    if operation == MEMBER_OP_PREDICT_PROBA:
        cols = slot[].proba_cols[u]
        dtype = slot[].proba_dtype[u]
    elif operation == MEMBER_OP_DECISION:
        cols = slot[].dec_cols[u]
        dtype = slot[].dec_dtype[u]
    return VoteMember(Int(Pointer(to=slot[].plans[u])), state, operation, cols, dtype,
                      Int(slot[].iota.unsafe_ptr()), weight)


def _stack_operation(kind: Int) -> Int:
    if kind == STACK_PROBA:
        return MEMBER_OP_PREDICT_PROBA
    if kind == STACK_DECISION:
        return MEMBER_OP_DECISION
    return MEMBER_OP_PREDICT


def _set_of(slot: _SlotPtr, x: Int, rows: Int, cols: Int, y_dtype: Int) -> MemberSetRun:
    var run = MemberSetRun(x, rows, cols, y_dtype, MEMBER_I32)
    run.cap = slot[].cap
    return run^


def _index_given(call: _CallPtr) -> Bool:
    """The call carries a row index the member reads (THE INDEXED ROWS)."""
    return call[].row_index.rows > 0


def _index_ok(m: MemberMatrix) -> Bool:
    """A row index this member reads: dense host int32 or int64 row numbers."""
    return m.dense_host(MEMBER_I32) or m.dense_host(MEMBER_I64)


def _set_of_call(slot: _SlotPtr, call: _CallPtr, y_dtype: Int) -> MemberSetRun:
    """The nested set of an indexed kind's fit (`_indexed_kind`) over the caller's X: its whole base when the
    call carries a row index (each nested member draws the index; its index type is the set's), the
    caller's resident scope recorded for the members `_offer_scope` offers X's pin to."""
    var index_dtype = call[].row_index.dtype if _index_given(call) else MEMBER_I32
    var run = MemberSetRun(call[].x.data, call[].x.rows, call[].x.cols, y_dtype, index_dtype)
    run.cap = slot[].cap
    run.scope = call[].scope
    return run^


def _draw(call: _CallPtr) -> Int:
    """The row draw every nested member of an indexed kind reads: the caller's row index (0: every row)."""
    return call[].row_index.data if _index_given(call) else 0


def _draw_count(call: _CallPtr) -> Int:
    return call[].row_index.rows if _index_given(call) else 0


def _offer_scope(slot: _SlotPtr, mut run: MemberSetRun, call: _CallPtr) -> List[UInt8]:
    """THE PIN RULE handed down (lane vdf-meta2): the caller's resident scope and X's pin token, offered on
    the fit of every nested member of `run` (run member v is slot member v) whose kind keeps X resident
    (MEMBER_CAN_SCOPE) AND reaches the one cache of the first such member (`_scope_offers`, lane
    vdf-scope-pins: one reference, at most one cache can take it). The set offers it only to a member that
    reads X by view or by index (a member whose drawn rows its worker gathers is offered nothing). The same
    token goes to each such member, as the search RUN offers one token to its candidates
    (core/msel_search_run.mojo): a cache that takes it takes the caller's one reference, and the next
    member's fit is that cache's hit. THE PER-INPUT PINS (lane vdf-scope-pins): the caller's y and weights
    tokens go to the same members, each only where the member's target / weights ARE the caller's (a
    member fitting re-coded or own targets is offered nothing for them). Per run member, 1 when offered
    (empty: nothing offered)."""
    var offered = List[UInt8]()
    if call[].scope == MEMBER_SCOPE_NONE or not member_pins_offered(call[]):
        return offered^
    var offers = _scope_offers(slot, len(run.plans))
    offered = List[UInt8](length=len(run.plans), fill=UInt8(0))
    for v in range(len(run.plans)):  # driver-loop: over the set's members (one mask test each)
        if offers[v] == UInt8(0):
            continue
        offered[v] = UInt8(1)
        if call[].pin != 0:
            run.pin_tokens[v] = call[].pin
        if call[].y_pin != 0 and call[].y.data != 0 and run.targets[v] == call[].y.data:
            run.y_pin_tokens[v] = call[].y_pin
        if call[].weights_pin != 0 and call[].weights.data != 0 and run.weights[v] == call[].weights.data:
            run.weights_pin_tokens[v] = call[].weights_pin
    return offered^


def _note_scope(run: MemberSetRun, call: _CallPtr, offered: List[UInt8]):
    """After the set's fits (returned or raised): the caller's `pin_kept` (nonzero) when an offered nested
    member's cache took X's reference (the set wrote its token to 0), which the caller's
    `member_pin_settle` reads; `y_pin_kept` / `weights_pin_kept` likewise (the set's taken bytes)."""
    for v in range(len(offered)):  # driver-loop: over the set's members (one token each)
        if offered[v] == UInt8(0):
            continue
        if call[].pin != 0 and v < len(run.pin_tokens) and run.pin_tokens[v] == 0:
            call[].pin_kept = 1
        if v < len(run.y_taken) and run.y_taken[v] != UInt8(0):
            call[].y_pin_kept = 1
        if v < len(run.weights_taken) and run.weights_taken[v] != UInt8(0):
            call[].weights_pin_kept = 1


def _fit_set(mut run: MemberSetRun, call: _CallPtr, stride: Int, hooks: MemberGilHooks = MemberGilHooks()) raises:
    """`member_set_fit` of a nested set. THE GIL HOOKS (wave 7b lane MSE-D; `hooks` held: a public Voting or
    Stacking FIT whose caller holds the GIL, `_gil_of`): the set's worker phase and each GIL_DOOR turn run
    with the GIL released, its held turns with it held (`member_set_fit_hooked`, the old door's
    `member_set_run` windows); else as the caller runs it. THE NESTED REFUSAL NAME (lane typed-core-L7, wave 4j; failure
    path only): under the caller's deferred finite test (MEMBER_X_UNTESTED / MEMBER_Y_UNTESTED), a nested
    kind that tests its own rows and refused a non-finite X / y in its kernel entry's words is raised as
    `META_NONFINITE` with THAT nested member's index (its set index modulo `stride`, the members per fold
    or per set; 1 for a unit kind, whose units are clones of its one base), as `_prove_nested_finite`
    names a scanned block, so the boundary raises scikit-learn's words in that member's name. Any other
    failure is raised in its own words, unchanged."""
    var failed_at = -1
    try:
        member_set_fit_hooked(run, failed_at, hooks)
    except error:
        if failed_at >= 0 and (call[].flags & (MEMBER_X_UNTESTED | MEMBER_Y_UNTESTED)) != 0:
            var text = String(error)
            var member = failed_at % max(stride, 1)
            if admitted_entry_nonfinite(text, "X"):
                raise Error(String(META_NONFINITE) + String(member) + " X")
            if admitted_entry_nonfinite(text, "y"):
                raise Error(String(META_NONFINITE) + String(member) + " y")
        raise error^


def _fit_offered(slot: _SlotPtr, mut run: MemberSetRun, call: _CallPtr, stride: Int) raises:
    """`_fit_set` of an indexed kind's nested set with the caller's scope and pin offered
    (`_offer_scope`), the answer noted whether the fits returned or raised (THE PIN RULE)."""
    var offered = _offer_scope(slot, run, call)
    try:
        _fit_set(run, call, stride)
    finally:
        _note_scope(run, call, offered)


def _gather_bytes(src: Int, index: Int, wide: Bool, count: Int, row_bytes: Int, dst: Int):
    """Rows `index[0 .. count)` (int64 when `wide`, else int32 row numbers) of `src`, `row_bytes` bytes
    each, copied as bytes into `dst` (row-major, `count` rows): THE GATHERED ROWS. Row tasks across the
    host cores; the same rows in the same order as a member set's worker gather, so the same bits."""
    if count <= 0 or row_bytes <= 0 or src == 0:
        return
    var tasks = max(1, min(count, native_unit_cores()))
    var per = (count + tasks - 1) // tasks

    def _part(t: Int) {imm src, imm index, imm wide, imm count, imm row_bytes, imm dst, imm per}:
        var s = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src)
        var d = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=dst)
        var first = t * per
        var last = min(count, first + per)
        for i in range(first, last):
            var r = 0
            if wide:
                r = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=index)[unsafe_offset=i])
            else:
                r = Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=index)[unsafe_offset=i])
            unsafe_memcpy(dest=d.unsafe_offset(i * row_bytes), src=s.unsafe_offset(r * row_bytes), count=row_bytes)

    host_parallelize(_part, tasks, count * (row_bytes // 4 + 4))


def _gather_view(view: MemberMatrix, index: MemberMatrix, mut store: List[Int64]) -> MemberMatrix:
    """`view`'s rows at `index` gathered into `store` (8-byte words, resized), as a dense host view of the
    same element type and columns; a view not given stays not given."""
    if not view.given():
        return view
    var row_bytes = view.cols * view.element_bytes()
    var count = index.rows
    store = List[Int64](length=max((count * row_bytes + 7) // 8, 1), fill=Int64(0))
    _gather_bytes(view.data, index.data, index.dtype == MEMBER_I64, count, row_bytes, Int(store.unsafe_ptr()))
    var out = MemberMatrix(Int(store.unsafe_ptr()), count, view.cols, view.dtype)
    out.steps = view.steps
    return out


def _add(slot: _SlotPtr, mut run: MemberSetRun, u: Int, classes: Int, target: Int, weights: Int, draw: Int,
         count: Int) raises:
    _add_drawn(slot, run, u, classes, target, weights, draw, count, 0, 0)


def _add_drawn(slot: _SlotPtr, mut run: MemberSetRun, u: Int, classes: Int, target: Int, weights: Int, draw: Int,
               count: Int, column_draw: Int, column_count: Int) raises:
    # raises since lane nested-meta: a nested class_weight dict's absent-key refusal (core/member_plan_cw.mojo
    # `member_plan_cw_table`); every caller is a raising FIT
    """Nested member `u` into `run`, reading its row draw and its feature
    subset (counts 0: every row / column)."""
    # The slot's own plan carries the class count too: the RUNs' member calls
    # read it in place (`_member_of`).
    slot[].plans[u].classes = classes
    if member_plan_cw_dict(slot[].plans[u]) and not _cw_built(slot[].plans[u], classes):
        # a nested class_weight DICT (lane nested-meta P3 b): its table over the codes this member is fitted on (a
        # vote's, a stack's codes 0 .. k-1, a OneVsRest unit's 0 / 1, a calibration's or an output's codes over the
        # spec its fit-time admission rebuilt from the labels: `meta_state_nested_cw`), built ONCE into the slot's
        # plan (a stack's folds and later fits over the same classes copy it); one compare for every plan without
        member_plan_cw_table(slot[].plans[u], classes)
    _add_plan(slot, run, u, slot[].plans[u].copy(), List[Int32](), target, weights, draw, count, column_draw,
              column_count)


def _add_held(slot: _SlotPtr, mut run: MemberSetRun, u: Int, held: List[Int32], target: Int, weights: Int, draw: Int,
              count: Int, column_draw: Int = 0, column_count: Int = 0) raises:
    """`_add` for a stack's fold whose rows LACK some classes (re-coded onto the `held` codes they hold;
    nested-meta AUDIT C): a nested class_weight
    dict's table is read over the held codes (re-coded class c' weighs as code held[c'], core/member_plan_cw.mojo
    `member_plan_cw_narrow`), built on this unit's plan copy only (never cached on the slot's plan, whose table is the
    full fit's). The caller asks it only for a plan that reads the held codes (`_reads_held`): one with a dict, or a
    RidgeClassifierCV whose `scoring` reads the label 1 (lane w708c, core/member_label_one.mojo). `column_draw` /
    `column_count`: the unit's feature subset (0: every column), as `_add_drawn`'s."""
    slot[].plans[u].classes = len(held)
    var plan = slot[].plans[u].copy()
    if member_plan_cw_dict(plan):
        member_plan_cw_narrow(plan, held)
    member_plan_label_one_narrow(plan, held)
    _add_plan(slot, run, u, plan^, held, target, weights, draw, count, column_draw, column_count)


@always_inline
def _reads_held(plan: MemberPlan) raises -> Bool:
    """A nested plan whose words depend on which classes a lacking fold holds (`_add_held`). A few compares."""
    return member_plan_cw_dict(plan) or member_plan_label_one(plan) or values_form(plan)


def _hands_own_codes(kind: Int) -> Bool:
    """A Voting, a Stacking and a Bagging of classifiers fit their estimators on the codes 0, 1, .. of the classes their own
    rows hold, as scikit-learn's label encoders number them, whichever of the admission's classes those are."""
    return kind == META_VOTE_CLASSIFIER or kind == META_STACK_CLASSIFIER or kind == META_BAG_CLASSIFIER


def _first_codes(count: Int) -> List[Int32]:
    """0, 1, .. count - 1."""
    var codes = List[Int32](capacity=max(count, 0))
    for c in range(count):  # small-loop(the classes)
        codes.append(Int32(c))
    return codes^


def _add_plan(slot: _SlotPtr, mut run: MemberSetRun, u: Int, var plan: MemberPlan, held: List[Int32], target: Int,
              weights: Int, draw: Int, count: Int, column_draw: Int, column_count: Int) raises:
    """The tail of `_add_drawn` / `_add_held` (moved unchanged): unit `u`'s plan copy into `run`, its mask's words,
    and the given y. THE SEED OF EVERY NESTED FIT: the copy first takes its own seed (`_seed_unit`; raises since
    then: a stream's refusal), here, on the fit's thread, in the order the units are added. Then, for a Pipeline below
    with a step that reads y as numbers, what its codes stand for (`held`: the classes a lacking unit's rows hold, else
    none): one compare for a leaf."""
    _seed_unit(slot, u, plan)
    if values_form(plan):
        meta_values_tell(plan, _unit_values(slot, u))
        if len(held) > 0:
            meta_values_narrow(plan, held)
    if len(slot[].kepts) == 1 and (slot[].kind == META_FIXED_THRESHOLD or slot[].kind == META_TUNED_THRESHOLD):
        # (lane w974) a threshold classifier hands its one estimator y as it is given it, in every fold too: a binary y
        if kept_form(plan) != KEPT_NONE:
            meta_kept_tell(plan, slot[].kepts)
    if len(slot[].held_told) > 2 and _hands_own_codes(slot[].kind) and held_form(plan):
        meta_held_tell(plan, slot[].held_told[0], -1, _first_codes(plan.classes))
    var mask = slot[].masks[u]
    run.add(plan^, target, weights, draw, count, column_draw, column_count,
            UInt8(1) if (mask & MEMBER_CAN_TEST_ROWS) != 0 else UInt8(0),
            UInt8(1) if (mask & MEMBER_BORROWS_FIT) != 0 else UInt8(0), _set_word(mask))
    # THE GIVEN y (lane mf-tail5, the slot's `fit_given`): only to a kind that
    # reads it, and only beside the fit's own targets (the set selects its
    # rows with the member's draw, as it selects y's).
    if slot[].fit_given != 0 and target != 0 and target == slot[].fit_y and (mask & MEMBER_READS_Y_GIVEN) != 0:
        run.given_target(slot[].fit_given, slot[].fit_given_dtype)


def _cw_built(plan: MemberPlan, classes: Int) -> Bool:
    """The plan's dict table is already over `classes` codes (core/member_plan_cw.mojo `member_plan_cw_table` wrote
    it: the option table's count word, or the MEMBER_CW_GIVEN table's length). Two compares. (The tables of the
    nested-meta lane's `_nested_cw_table` / `_nested_cw_write` moved to core/member_plan_cw.mojo, AUDIT H: one body
    with the calibration folds, the outputs and the IterativeImputer steps.)"""
    if plan.cw_form == MEMBER_CW_FORM_GIVEN:
        return plan.cw_given.count() == classes
    var at = plan.cw_word + 1
    return at >= 1 and len(plan.fit_options) > at and plan.fit_options[at] == Float64(classes)


def _expand(slot: _SlotPtr, units: Int) raises:
    """A unit kind: one copy of the base plan and mask per unit (module
    note, THE UNIT KINDS); unit u's own plan when the admission gave one
    per unit (THE OUTPUT PLANS of a public MultiOutputClassifier fit)."""
    # (lane w610) a state whose NEW kept no base plan is refused in words here, once per fit or import, never indexed
    # past the end of its empty lists. (lane w610a) Reachable only by a state NEW returned early for: a plan the door
    # refused first (its FIT and its nested IMPORT raise the door's words before they get here) or a ridge-only
    # MultiOutputRegressor plan (its FIT is the one-program Ridge; only a model file naming nested units reaches here)
    if units > 0 and (len(slot[].base_plans) < 1 or len(slot[].base_masks) < 1):
        raise Error("RuntimeError: mojolearn: this " + _name(slot[].kind) + " holds no base estimator plan for its "
                    + String(units) + " fitted copies")
    var own = slot[].kind == META_MULTI_CLASSIFIER and len(slot[].base_plans) == units and units > 1
    slot[].plans = List[MemberPlan](capacity=units)
    slot[].masks = List[Int](capacity=units)
    for u in range(units):  # driver-loop: over the units (one plan copy each)
        slot[].plans.append(slot[].base_plans[u if own else 0].copy())
        slot[].masks.append(slot[].base_masks[u if own else 0])
    if len(slot[].seed_specs) > 0:
        # THE SEED OF EVERY NESTED FIT: every unit is a fit of the one nested estimator, plan 0 (an output's own plan
        # too: the same estimator over that output's classes), for `_seed_unit`
        slot[].seed_origin = List[Int](length=units, fill=0)


def _held_and_codes(codes: Int, k: Int, n: Int, draws: List[Int], counts: List[Int],
                    mut held: List[List[Int32]], mut recoded: List[List[Int32]]):
    """Per unit (its rows: the int32 row numbers at `draws[u]`, `counts[u]`
    of them; 0: every row): the ensemble codes its rows hold, ascending,
    when it lacks some (else empty), and its re-coded targets (`n` words:
    the unit's own code at every row of a held class; else empty), the y
    the door's member fit on those rows encodes. Both passes on the host
    cores, one task per unit."""
    var units = len(draws)
    var seen = List[UInt8](length=max(units * k, 1), fill=UInt8(0))
    var seen_at = Int(seen.unsafe_ptr())
    var draws_at = Int(draws.unsafe_ptr())
    var counts_at = Int(counts.unsafe_ptr())

    def _mark(u: Int) {imm seen_at, imm draws_at, imm counts_at, imm codes, imm k, imm n}:
        var draw = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=draws_at)[unsafe_offset=u]
        var count = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=counts_at)[unsafe_offset=u]
        var rows = count if draw != 0 else n
        var picks = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=draw)
        var y = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=codes)
        var marks = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=seen_at + u * k)
        for i in range(rows):  # small-loop(one pass over one unit's rows)
            var c = Int(y[unsafe_offset=Int(picks[unsafe_offset=i]) if draw != 0 else i])
            if c >= 0 and c < k:
                marks[unsafe_offset=c] = UInt8(1)

    host_parallelize(_mark, units, 4 * units * n)
    held = List[List[Int32]](capacity=units)
    recoded = List[List[Int32]](capacity=units)
    var maps = List[Int32](length=max(units * k, 1), fill=Int32(0))
    var lacking = List[Int]()
    for u in range(units):  # driver-loop: over the units (their held classes)
        var present = List[Int32]()
        for c in range(k):  # small-loop(the classes of one unit)
            if seen[u * k + c] != UInt8(0):
                maps[u * k + c] = Int32(len(present))
                present.append(Int32(c))
        if len(present) == k:
            held.append(List[Int32]())
            recoded.append(List[Int32]())
        else:
            held.append(present^)
            recoded.append(List[Int32](length=max(n, 1), fill=Int32(0)))
            lacking.append(u)
    _ = len(seen)  # read through the tasks above
    if len(lacking) == 0:
        return
    var targets = List[Int](capacity=len(lacking))
    for i in range(len(lacking)):  # driver-loop: over the lacking units (their target addresses)
        targets.append(Int(recoded[lacking[i]].unsafe_ptr()))
    var lacking_at = Int(lacking.unsafe_ptr())
    var targets_at = Int(targets.unsafe_ptr())
    var maps_at = Int(maps.unsafe_ptr())

    # THE RE-CODE's one body (core/member_unit_classes.mojo
    # `member_unit_recode_rows`; lane w3f3-i, 2026-11-24: was a copy of it
    # here), unit u's code table its `maps` row, one task per lacking unit.
    def _recode(i: Int) {imm lacking_at, imm targets_at, imm maps_at, imm codes, imm k, imm n}:
        var u = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=lacking_at)[unsafe_offset=i]
        var dst = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=targets_at)[unsafe_offset=i]
        member_unit_recode_rows(codes, dst, maps_at + 4 * u * k, k, 0, n)

    host_parallelize(_recode, len(lacking), 4 * len(lacking) * n)
    _ = len(maps)  # read through the tasks above
    _ = len(targets)
    _ = len(lacking)


def _held_classes(held: List[Int32], k: Int) -> Int:
    return len(held) if len(held) > 0 else k


def _index_of_code(held: List[Int32], code: Int) -> Int:
    """`list.index(code)` of a unit's classes (`held`; empty: 0 .. k-1, so
    any code below k is its own index), -1 when absent."""
    if len(held) == 0:
        return code
    for c in range(len(held)):  # small-loop(a unit's classes)
        if Int(held[c]) == code:
            return c
    return -1


def _codes_into(slot: _SlotPtr, u: Int, state: Int, rows: VoteRows, dst: Int) raises:
    """Nested member `u`'s int32 class codes over `rows` at `dst`
    (xtrees/trees_meta_vote_run.mojo `vote_codes_into`, the vote's body);
    its call refusing raises its own words."""
    vote_codes_into(slot[].plans[u], state, MEMBER_OP_PREDICT, slot[].pred_dtype[u], rows, dst)


def _label_block(slot: _SlotPtr, u: Int, state: Int, rows: VoteRows, held: List[Int32],
                 mut keep: List[List[Float32]]) raises -> VoteMember:
    """A classifier stacked with stack_method='predict' (lane mf-meta3b):
    its predicted codes over `rows` as one float32 column, the meta feature
    of scikit-learn's encoded fit (`held` non-empty: a re-coded fold's
    member, whose code c is the ensemble code held[c]; a base of a
    cv='prefit' stack fitted on labels, and a frozen classifier of other
    classes than y's: those labels, which scikit-learn stacks, in every fold
    too: lanes w931, w971). Which of the three is asked once per block, not
    per row (lane w931a). The block is answered here, so the RUN reads it as a
    door block."""
    var n = rows.n
    var codes = List[Int32](length=max(n, 1), fill=Int32(0))
    _codes_into(slot, u, state, rows, Int(codes.unsafe_ptr()))
    var words = List[Float32](length=max(n, 1), fill=0.0)
    var valued = len(slot[].fitted_labels) > 0 and len(slot[].fitted_labels[u]) > 0
    if len(held) > 0 or valued:
        # each code's label (or the ensemble's code) out of the table of them, one gather on the glue's device (lanes w971a,
        # w973: was a pass over the rows here); a code that is no class of the estimator is refused by the gather
        var values = List[Float32](capacity=len(held))
        if valued:
            values = _prefit_label_values(slot[].fitted_labels[u][0])
        else:
            for c in range(len(held)):  # small-loop(the fold's classes)
                values.append(Float32(Int(held[c])))
        var one: List[Int32] = [Int32(0)]  # (the table's one column)
        if n > 0:
            gather_view_f32(slot[].glue, Int(values.unsafe_ptr()), len(values), 1, Span(codes), n, Span(one), 1, words)
        _ = len(values)  # read through its address by the gather
    else:
        member_convert(Int(codes.unsafe_ptr()), MEMBER_I32, 1, Int(words.unsafe_ptr()), MEMBER_F32, n, 1, False)
    _ = len(codes)
    keep.append(words^)
    return VoteMember(Int(keep[len(keep) - 1].unsafe_ptr()), 1, 0, 1.0)


def _stack_members(slot: _SlotPtr, states: List[Int], offset: Int, rows: VoteRows, held: List[Int32],
                   mut keep: List[List[Float32]]) raises -> List[VoteMember]:
    """The stacked members (member u over `states[offset + u]`) as the
    RUN's VoteMembers over `rows`: a classifier's predict as its label block
    (`_label_block`), every other operation a native call; `held`
    non-empty: the fold's classes (each member's class columns)."""
    var bases = len(slot[].stack_kinds)
    var classifier = slot[].kind == META_STACK_CLASSIFIER
    var members = List[VoteMember](capacity=bases)
    for u in range(bases):  # driver-loop: over the stacked members
        var state = states[offset + u]
        if classifier and slot[].stack_kinds[u] == STACK_PREDICT:
            # (`member_rows(u)`, audit L7f: under one reference per member call, `VoteRows.took_each`, member u's
            # call answers in its own byte, as the RUN's calls do; the same rows otherwise.)
            members.append(_label_block(slot, u, state, rows.member_rows(u), held, keep))
            continue
        var m = _member_of(slot, u, state, _stack_operation(slot[].stack_kinds[u]), 1.0)
        if len(held) > 0:
            m.class_cols = Int(held.unsafe_ptr())
            # A lacking fold's state was fitted on its own classes (`held`):
            # its columns are its own, not the full members' `proba_cols` /
            # `dec_cols` (k). Lane w3-fix-9-s1 (2026-11-25): the k-wide
            # destination made the fold member refuse its call ("the
            # probability buffer holds one row of class probabilities per row
            # of X", core/forest_member_run.mojo `_predict`), so every stack
            # with a lacking fold refused (trees-stacking-clf `lacking_member`).
            # One OUTPUTS question per member per lacking fold.
            var call = member_call_of(slot[].plans[u], state)
            m.cols = member_outputs_of(slot[].plans[u], call, m.operation)
        members.append(m)
    return members^


def _stack_counts(slot: _SlotPtr, k: Int, held: List[Int32]) -> List[Int]:
    """Each stacked member's fitted class count (0 for STACK_PREDICT)."""
    var bases = len(slot[].stack_kinds)
    var counts = List[Int](length=bases, fill=0)
    for u in range(bases):  # driver-loop: over the stacked members (their class counts)
        if slot[].stack_kinds[u] != STACK_PREDICT:
            counts[u] = _held_classes(held, k)
    return counts^


def _user_folds(slot: _SlotPtr, n: Int, mut tr_at: List[Int], mut tr_n: List[Int], mut te_at: List[Int],
                mut te_n: List[Int], partition: Bool) raises:
    """A user's cv index list (the entry's typed folds) against the fit's
    `n` rows, refused as the door's `_splits` refuses it, in its words and
    order: per fold its empty side, its train then test rows outside
    [0, n); no fold; then, when `partition` (stacking's and an
    ensemble=False calibration's cross_val_predict, the door's
    `_splits(..., partition)`), a test side that is not a partition. The
    bounds of every fold on the host cores."""
    var folds = len(slot[].fold_test)
    var bad = List[Int](length=max(folds, 1), fill=0)
    var bad_at = Int(bad.unsafe_ptr())
    var tr_ptrs = List[Int](length=max(folds, 1), fill=0)
    var tr_counts = List[Int](length=max(folds, 1), fill=0)
    var te_ptrs = List[Int](length=max(folds, 1), fill=0)
    var te_counts = List[Int](length=max(folds, 1), fill=0)
    for f in range(folds):  # driver-loop: over the user's folds (their addresses)
        tr_ptrs[f] = Int(slot[].fold_train[f].unsafe_ptr())
        tr_counts[f] = len(slot[].fold_train[f])
        te_ptrs[f] = Int(slot[].fold_test[f].unsafe_ptr())
        te_counts[f] = len(slot[].fold_test[f])
    var trp = Int(tr_ptrs.unsafe_ptr())
    var trc = Int(tr_counts.unsafe_ptr())
    var tep = Int(te_ptrs.unsafe_ptr())
    var tec = Int(te_counts.unsafe_ptr())

    def _check(f: Int) {imm bad_at, imm trp, imm trc, imm tep, imm tec, imm n}:
        var flag = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=bad_at)
        var ntr = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=trc)[unsafe_offset=f]
        var nte = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=tec)[unsafe_offset=f]
        if ntr == 0 or nte == 0:
            flag[unsafe_offset=f] = 1
            return
        var tr = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=MutPointer[Int, MutUntrackedOrigin](
            unsafe_from_address=trp)[unsafe_offset=f])
        var te = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=MutPointer[Int, MutUntrackedOrigin](
            unsafe_from_address=tep)[unsafe_offset=f])
        for i in range(ntr):  # small-loop(one bounds pass over one fold's train rows)
            if Int(tr[unsafe_offset=i]) < 0 or Int(tr[unsafe_offset=i]) >= n:
                flag[unsafe_offset=f] = 2
                return
        for i in range(nte):  # small-loop(one bounds pass over one fold's test rows)
            if Int(te[unsafe_offset=i]) < 0 or Int(te[unsafe_offset=i]) >= n:
                flag[unsafe_offset=f] = 2
                return

    host_parallelize(_check, folds, 4 * folds * n)
    for f in range(folds):  # driver-loop: over the user's folds (the first refusal in fold order)
        if bad[f] == 1:
            raise Error("every cv split needs train and test rows")
        if bad[f] == 2:
            raise Error("a cv index is outside [0, " + String(n) + ")")
    if folds == 0:
        raise Error("cv produced no splits")
    if partition:
        var seen = List[Int32](length=max(n, 1), fill=Int32(0))
        for f in range(folds):  # driver-loop: over the user's folds (the partition count)
            for i in range(te_counts[f]):  # small-loop(one count per test row: n rows in all over a partition)
                seen[Int(slot[].fold_test[f][i])] += 1
        for i in range(n):  # small-loop(the partition check: one word per row, once per fit)
            if seen[i] != 1:
                raise Error("cross_val_predict only works for partitions: every row must be in exactly one test set")
    for f in range(folds):  # driver-loop: over the user's folds (the RUN's addresses)
        tr_at.append(tr_ptrs[f])
        tr_n.append(tr_counts[f])
        te_at.append(te_ptrs[f])
        te_n.append(te_counts[f])
    _ = len(bad)
    _ = len(tr_ptrs)
    _ = len(tr_counts)
    _ = len(te_ptrs)
    _ = len(te_counts)


def _split_folds(slot: _SlotPtr, n: Int, codes: Int, k: Int, groups: MselGroupCodes, targets: Int,
                 given: Int, given_dtype: Int) raises:
    """THE SPLITTER CV (lanes mf-split4, mf-split5): the folds of the entry's
    splitter over THIS fit's `n` rows (the door's `_splits` ->
    `prep_native_split` -> bindings/msel_split_door.mojo `msel_split`, whose
    plans and fill these are: bindings/msel_split_spec_run.mojo
    `msel_spec_sides` over the int32 codes `codes` of `k` classes and the
    fit's `groups`), written as the typed folds (`fold_train` / `fold_test`,
    int32 rows), which `_user_folds` then checks as the door checks a
    split's rows (a stack's or an ensemble=False calibration's partition
    included). Each splitter warning ("The least populated class in y has
    only ...", once per plan: a repeated splitter's repeats each warn)
    becomes a fit notice of the state (core/member_notices.mojo
    MEMBER_NOTICE_SPLIT_LEAST, raised by the PACK in its words; the door
    raised it before the fits). A REGRESSOR's fit (no `codes`) hands its
    float32 `targets` (0: none): a stratified splitter stratifies on their
    values, as the splitter door does with a regressor's y, its refusal and
    warning in its words (`msel_spec_sides_targets`, lane mf-del5; the
    door kept every such fit before). `given` (lane mf-tail5): THE GIVEN y
    of those targets (core/member_abi.mojo `MemberCall.y_given`, 0: none),
    whose values are coded instead of the float32 words. No Python."""
    var sides: MselSides
    if codes == 0 and targets != 0:
        sides = msel_spec_sides_targets(slot[].split, n, targets, given, given_dtype, groups)
    else:
        sides = msel_spec_sides(slot[].split, n, codes, k, groups)
    for w in range(len(sides.least)):  # small-loop(one notice per splitter warning)
        var words = List[Float64]()
        member_notice_add(words, MEMBER_NOTICE_SPLIT_LEAST, Float64(sides.least[w]), Float64(slot[].split.k))
        slot[].notice_owner.append(0)
        slot[].notice_words.append(words^)
    var tr32 = List[List[Int32]]()
    var te32 = List[List[Int32]]()
    msel_sides_i32(sides, tr32, te32)
    _ = sides.splits()  # the narrowing read the int64 sides through their addresses
    slot[].fold_train = tr32^
    slot[].fold_test = te32^


def _joined_rows(slot: _SlotPtr, call: _CallPtr, outputs: Int, classifier: Bool,
                 class_counts: List[Int]) raises -> List[String]:
    """RUN (lane mf-rows8d): each row of a multi-output fit's target as
    `" ".join(row.astype("str"))` writes it (StratifiedShuffleSplit's
    strings). A CLASSIFIER's row: each output's class code's word (the
    admission's per-output label words at `split.row_words`, NumPy's `str`
    of each label, output-major by code; `class_counts` their counts). A
    REGRESSOR's row: its values in NumPy's scalar notation, of THE GIVEN y
    when the caller handed one (float64, int64 or int32 words), else of the
    float32 targets (the y it was given). Rows across the host cores."""
    if classifier:
        var first = slot[].split.row_words
        if first < 0 or len(class_counts) != outputs:
            raise Error("RuntimeError: search admission invariant: a multi-output classifier's "
                        + "StratifiedShuffleSplit has no per-output label words")
        return meta_joined_labels(call[].y.data, slot[].label_words, first, class_counts, call[].x.rows, outputs)
    var given = slot[].fit_given
    return meta_joined_values(given if given != 0 else call[].y.data,
                              slot[].fit_given_dtype if given != 0 else MEMBER_F32, call[].x.rows, outputs)


def meta_joined_labels(codes: Int, words: List[String], first: Int, class_counts: List[Int], n: Int,
                       outputs: Int) raises -> List[String]:
    """`_joined_rows` of a classifier's int32 `codes` (rows x outputs): the word of each code, the outputs' words end to
    end in `words` from `first`. Its users: that fit, and cross_val_score over several devices, which splits before any
    fit."""
    var rows_text = List[String](length=n, fill=String(""))
    if n == 0:
        return rows_text^
    var offsets = List[Int](length=outputs, fill=0)
    var total = 0
    for j in range(outputs):  # small-loop(the outputs' first word index)
        offsets[j] = first + total
        total += class_counts[j]
    if first + total > len(words):
        raise Error("RuntimeError: search admission invariant: the per-output label words are short")
    var dst_at = Int(rows_text.unsafe_ptr())
    var tasks = host_predict_task_count_work(n, n * outputs)
    var chunk = host_predict_chunk(n, tasks)
    var words_at = Int(words.unsafe_ptr())
    var off_at = Int(offsets.unsafe_ptr())

    def label_rows(t: Int) {imm dst_at, imm words_at, imm off_at, imm codes, imm chunk, imm n, imm outputs}:
        var dst = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=dst_at)
        var held = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=words_at)
        var off = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=off_at)
        var src = _I32P(unsafe_from_address=codes)
        var begin = t * chunk
        var end = min(begin + chunk, n)
        for i in range(begin, end):
            var text = String("")
            for j in range(outputs):  # small-loop(one row's outputs)
                if j > 0:
                    text += " "
                text += held[unsafe_offset=off[unsafe_offset=j] + Int(src[unsafe_offset=i * outputs + j])]
            dst[unsafe_offset=i] = text^

    host_parallelize(label_rows, max(tasks, 1))
    _ = len(offsets)  # read through its address by the workers above
    _ = len(words)
    return rows_text^


def meta_joined_values(values: Int, kind: Int, n: Int, outputs: Int) raises -> List[String]:
    """`_joined_rows` of a regressor's targets (`kind` their MEMBER dtype, rows x outputs): each as NumPy writes it."""
    var rows_text = List[String](length=n, fill=String(""))
    if n == 0:
        return rows_text^
    var dst_at = Int(rows_text.unsafe_ptr())
    var tasks = host_predict_task_count_work(n, n * outputs)
    var chunk = host_predict_chunk(n, tasks)

    var failed = List[Int](length=max(tasks, 1), fill=0)
    var failed_at = Int(failed.unsafe_ptr())

    def value_rows(t: Int) {imm dst_at, imm values, imm kind, imm chunk, imm n, imm outputs, imm failed_at}:
        var dst = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=dst_at)
        var begin = t * chunk
        var end = min(begin + chunk, n)
        try:
            for i in range(begin, end):
                var text = String("")
                for j in range(outputs):  # small-loop(one row's outputs)
                    if j > 0:
                        text += " "
                    var at = i * outputs + j
                    if kind == MEMBER_F64:
                        text += archive_float_text(bitcast[DType.uint64](_F64P(unsafe_from_address=values)[unsafe_offset=at]), 8,
                                                   _NUMPY_PRINT_MODE)
                    elif kind == MEMBER_I64:
                        text += String(_I64P(unsafe_from_address=values)[unsafe_offset=at])
                    elif kind == MEMBER_I32:
                        text += String(_I32P(unsafe_from_address=values)[unsafe_offset=at])
                    else:
                        var bits = UInt64(bitcast[DType.uint32](_F32P(unsafe_from_address=values)[unsafe_offset=at]))
                        text += archive_float_text(bits, 4, _NUMPY_PRINT_MODE)
                dst[unsafe_offset=i] = text^
        except:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=failed_at)[unsafe_offset=t] = 1

    host_parallelize(value_rows, max(tasks, 1))
    for t in range(len(failed)):  # small-loop(one flag per task)
        if failed[t] != 0:
            raise Error("RuntimeError: mojolearn: a target value could not be written as NumPy writes it")
    return rows_text^


#: NumPy's default print mode (`np.get_printoptions()['legacy']` is
#: sys.maxsize when no legacy mode is set): core/sequence_array_format.mojo.
comptime _NUMPY_PRINT_MODE = 2147483647


def _no_groups() -> MselGroupCodes:
    """A fit with no groups (Stacking and CalibratedClassifierCV hand their
    splitter none, as scikit-learn's do)."""
    return MselGroupCodes()


def _call_groups(call: _CallPtr) raises -> MselGroupCodes:
    """THE SEARCH KIND's groups: the call's group ids (`MemberCall.groups`,
    int32 or int64, rows x 1) as sorted-order codes; none when not given."""
    var g = call[].groups
    if g.rows == 0:
        return MselGroupCodes()
    if g.cols != 1 or not (g.dense_host(MEMBER_I32) or g.dense_host(MEMBER_I64)):
        raise Error("TypeError: a search member reads groups as int32 or int64 ids, rows x 1")
    return msel_group_codes_run(g.data, g.dtype == MEMBER_I64, g.rows)


def _keep_states(slot: _SlotPtr, mut run: MemberSetRun, first: Int):
    """The fitted states of `run` become the slot's nested members `first`,
    `first + 1`, ... (their fit notices kept)."""
    for v in range(len(run.states)):  # driver-loop: over the set's members (their states change owner)
        slot[].states[first + v] = run.states[v]
        member_step_notices(run.plans[v], run.states[v], first + v, slot[].notice_owner, slot[].notice_words)
        run.states[v] = 0


# ------------------------------------------------------------------ FIT


def _fit_vote(slot: _SlotPtr, call: _CallPtr) raises:
    var classes = call[].classes if slot[].kind == META_VOTE_CLASSIFIER else 0
    var y_dtype = MEMBER_I32 if slot[].kind == META_VOTE_CLASSIFIER else MEMBER_F32
    var weights = call[].weights.data if call[].weights.given() else 0
    var m = len(slot[].plans)
    # THE INDEXED ROWS (lane vdf-meta2): every member draws the caller's row index (0: every row) out of
    # the caller's X, its scope and X's pin offered to the members that keep X resident.
    var run = _set_of_call(slot, call, y_dtype)
    for u in range(m):  # driver-loop: over the voting members (admission into the set, once each)
        _add(slot, run, u, classes, call[].y.data, weights, _draw(call), _draw_count(call))
    if _vote_refs_call(slot, call):
        # THE PIN REFERENCES of a public Voting FIT (audit R1-MSE, wave 7; `META_VOTE_REFS_FIT`): every scoped
        # member offered the caller's tokens on any image, the references its cache took counted, as the
        # public door's member set offered each member its own reference.
        _stack_fit_offered(slot, run, call, call[].params, m, 0, True)
    else:
        _fit_offered(slot, run, call, m)
    slot[].states = List[Int](length=m, fill=0)
    _keep_states(slot, run, 0)
    slot[].classes = classes
    slot[].widths = List[Int]()
    _frozen_labels_kept(slot, m, classes)


def _frozen_labels_kept(slot: _SlotPtr, members: Int, k: Int) raises:
    """This fit's `fitted_labels` and `fitted_counts` of its first `members` nested estimators, from what its admission
    says is read by value (`frozen_read`, lane w971): both empty for every fit over no such classifier. A vote's are codes
    of this fit's classes, as a stack's final estimator's, its last, and so must be whole numbers: one that is no code is
    refused at a predict it decides (`_votes_by_value`, `_label_codes_decoded`), as in scikit-learn. One length test, once
    per fit of a vote, a stack, a OneVsOne or a self-training."""
    slot[].fitted_labels = List[List[MemberLabels]]()
    slot[].fitted_counts = List[Int]()
    if len(slot[].frozen_read) < members:
        return
    for u in range(members):  # small-loop(the nested estimators)
        if len(slot[].frozen_read[u]) > 0 and (slot[].kind == META_VOTE_CLASSIFIER or (
                slot[].kind == META_STACK_CLASSIFIER and u == members - 1)):
            if not frozen_codes_counted(slot[].frozen_read[u][0], k):
                _codes_covered(slot[].frozen_read[u][0], k)
        slot[].fitted_labels.append(slot[].frozen_read[u].copy())
        slot[].fitted_counts.append(slot[].frozen_read[u][0].count() if len(slot[].frozen_read[u]) > 0 else k)


def frozen_codes_within(labels: MemberLabels, k: Int) -> Bool:
    """Every class of a frozen classifier is a whole number among the class codes 0 .. k-1. Once per fit or import."""
    if labels.is_text():
        return False
    for c in range(labels.count()):  # small-loop(the classifier's classes)
        if labels.dtype == MEMBER_I64:
            var v = bitcast[DType.int64](labels.words[c])
            if v < 0 or v >= Int64(k):
                return False
        else:
            var v = bitcast[DType.float64](labels.words[c])
            if not (v >= 0.0 and v < Float64(k)) or v != Float64(Int(v)):
                return False
    return True


def frozen_codes_counted(labels: MemberLabels, k: Int) -> Bool:
    """The labels of a frozen classifier that scikit-learn takes for class codes where it counts them (a hard vote's
    `np.bincount`) or decodes them (a stack's final estimator's): whole numbers of an integer type, codes of the fit's `k`
    classes or not, below 2^31 here; numbers of a float type only where each is a code (scikit-learn takes no float there
    at any predict). Once per fit or import."""
    if labels.is_text() or labels.dtype != MEMBER_I64:
        return frozen_codes_within(labels, k)
    for c in range(labels.count()):  # small-loop(the classifier's classes)
        var v = bitcast[DType.int64](labels.words[c])
        if v < -2147483648 or v > 2147483647:
            return False
    return True


def _codes_covered(labels: MemberLabels, k: Int) raises:
    """A fit on `k` classes over a frozen classifier whose classes are read as its class codes: each is one of them. Once
    per such estimator per fit."""
    if not frozen_codes_within(labels, k):
        raise Error("ValueError: mojolearn: a FrozenEstimator's classifier answers a class code this fit's rows lack ("
                    + String(k) + " classes in them)")


def _class_values(labels: MemberLabels) -> List[Int32]:
    """A frozen classifier's classes as the class codes their values are, to the fit that reads them so, -1 for a value
    that is none (lane w971: a hard vote, a OneVsOne's votes, a stack's final estimator, a Bagging's columns: scikit-learn
    reads the labels an estimator predicts as they are). The table of `_codes_taken`; once per such estimator per call."""
    var k = labels.count()
    var values = List[Int32](length=max(k, 1), fill=Int32(-1))
    for c in range(k):  # small-loop(the classifier's classes)
        var v = Float64(bitcast[DType.int64](labels.words[c])) if labels.dtype == MEMBER_I64 else (
            bitcast[DType.float64](labels.words[c]) if labels.dtype == MEMBER_F64 else Float64(-1.0))
        if v >= 0.0 and v < 2147483648.0 and v == Float64(Int(v)):
            values[c] = Int32(Int(v))
    return values^


def _class_places(places: List[Int]) -> List[Int32]:
    """The places `search_from` gives the classes, as the table of `_codes_taken`. Once per fit handed codes of other
    classes than its scorers'."""
    var table = List[Int32](capacity=max(len(places), 1))
    for c in range(len(places)):  # small-loop(the classes)
        table.append(Int32(places[c]))
    return table^


def _rows_entry() raises -> EntryRef:
    """This column's model-selection helpers, whose row steps (model_selection/msel_entry_table.mojo layout V5) the fits
    below take. Once per fit or call that takes one."""
    return meta_route_entries().split.helpers


def _codes_placed(table: List[Int32], codes: Int, n: Int, mut placed: List[Int32]) raises:
    """`placed[i]` = `table[c + 1]` of each of the `n` int32 class codes c at `codes`, so `table[0]` for a row of no class
    (the code -1): one device step (MH_PLACE_I32), the host column's on the host. A code past the table is refused. Once
    per fit that asks it."""
    placed = List[Int32](length=max(n, 1), fill=Int32(-1))
    if n > 0:
        _ = msel_place_i32(_rows_entry(), Int(table.unsafe_ptr()), len(table), codes, n, Int(placed.unsafe_ptr()))


def _class_counts(codes: Int, n: Int, k: Int, rows: Int, m: Int) raises -> List[Int32]:
    """How many of the `m` rows whose int32 numbers are at `rows` (0: the first m) have each of the `k` class codes among
    the `n` at `codes`: one step on this column (MH_CLASS_COUNTS_I32), however many classes. Once per fit, or per fold."""
    var counts = List[Int32](length=max(k, 1), fill=Int32(0))
    if m > 0:
        _ = msel_class_counts_i32(_rows_entry(), codes, n, k, Int(counts.unsafe_ptr()), rows, m)
    return counts^


def _codes_taken(slot: _SlotPtr, table: List[Int32], codes: Int, n: Int, mut taken: List[Int32]) raises:
    """`taken[i]` = `table[c]` of each of the `n` int32 class codes c at `codes`: one gather on the glue's device, the host
    column's on the host (XT_GATHER_I32; lane w971a: was a pass over the rows here). A code past the table is refused by
    the gather. Once per call or fit that reads a frozen classifier of other classes than y's; nothing else calls it."""
    taken = List[Int32](length=max(n, 1), fill=Int32(0))
    if n > 0:
        _ = xt_gather_i32(slot[].glue, Int(table.unsafe_ptr()), codes, Int(taken.unsafe_ptr()), len(table), n)


def _label_words(labels: MemberLabels) -> List[Int32]:
    """A frozen classifier's labels that `frozen_codes_counted` takes, as numbers, codes of the fit or not."""
    var words = List[Int32](capacity=labels.count())
    for c in range(labels.count()):  # small-loop(the classifier's classes)
        words.append(Int32(Int(bitcast[DType.int64](labels.words[c]))) if labels.dtype == MEMBER_I64 else Int32(
            Int(bitcast[DType.float64](labels.words[c]))))
    return words^


def _unseen_refusal(unseen: List[Int32]) raises:
    """scikit-learn's LabelEncoder.inverse_transform of labels (ascending) that are no codes of the fit's classes; nothing
    for none."""
    if len(unseen) == 0:
        return
    var shown = String("")
    for i in range(len(unseen)):  # small-loop(the labels)
        shown += (" " if i > 0 else "") + String(Int(unseen[i]))
    raise Error("ValueError: y contains previously unseen labels: [" + shown + "]")


def _vote_extra(slot: _SlotPtr, k: Int) -> List[Int32]:
    """The labels past the vote's `k` codes that some member's frozen classifier may answer, ascending and once each: a
    hard vote counts them after the codes (`np.bincount`), so a tie goes to a code. A few words, once per predict of a vote
    with a member read by value."""
    var extra = List[Int32]()
    for u in range(len(slot[].fitted_labels)):  # small-loop(the voting members)
        if len(slot[].fitted_labels[u]) == 0:
            continue
        var words = _label_words(slot[].fitted_labels[u][0])
        for c in range(len(words)):  # small-loop(the classifier's classes)
            if Int(words[c]) < k:
                continue
            var at = 0
            while at < len(extra) and extra[at] < words[c]:  # small-loop(the labels found so far, ascending)
                at += 1
            if at == len(extra) or extra[at] != words[c]:
                extra.insert(at, words[c])
    return extra^


def _label_codes_decoded(codes: Int, n: Int, k: Int, extra: List[Int32]) raises:
    """A hard vote's `n` winners at `codes`: one that is a label past the `k` codes (code k + e: `extra[e]`) is refused as
    scikit-learn's decoder refuses it. One counting step, once per predict of a vote that has one."""
    var counts = _class_counts(codes, n, k + len(extra), 0, n)
    var unseen = List[Int32]()
    for e in range(len(extra)):  # small-loop(the labels past the codes)
        if counts[k + e] > 0:
            unseen.append(extra[e])
    _unseen_refusal(unseen)


def _votes_by_value(slot: _SlotPtr, rows: VoteRows, k: Int, extra: List[Int32], mut members: List[VoteMember],
                    mut keep: List[List[Int32]]) raises:
    """A hard vote's members whose classes are read by value (`fitted_labels`): each answers here, its labels the vote's
    codes, a label past them the code of its place in `extra`, and is handed to the RUN as an answered member. A row whose
    label is negative is refused in NumPy's words (`np.bincount`). Once per predict of a vote that has one."""
    var n = rows.n
    for u in range(len(slot[].fitted_labels)):  # driver-loop: over the voting members
        if len(slot[].fitted_labels[u]) == 0:
            continue
        var codes = List[Int32](length=max(n, 1), fill=Int32(0))
        _codes_into(slot, u, slot[].states[u], rows.member_rows(u), Int(codes.unsafe_ptr()))
        var labels = List[Int32]()
        var words = _label_words(slot[].fitted_labels[u][0])
        var table = List[Int32](capacity=len(words))
        var negative = False
        for c in range(len(words)):  # small-loop(the classifier's classes)
            var place = Int(words[c])
            if place < 0:
                negative = True
                place = -1
            for e in range(len(extra)):  # small-loop(the labels past the codes)
                if words[c] == extra[e]:
                    place = k + e
            table.append(Int32(place))
        _codes_taken(slot, table, Int(codes.unsafe_ptr()), n, labels)
        _ = len(codes)  # read through its address by the gather
        if negative and n > 0 and msel_rows_where_i32(_rows_entry(), Int(labels.unsafe_ptr()), n, -1, 0, 0) > 0:
            raise Error("ValueError: 'list' argument must have no negative elements")
        keep.append(labels^)
        members[u] = VoteMember(Int(keep[len(keep) - 1].unsafe_ptr()), 1, 0, slot[].weights[u])


#: THE DOOR'S FOLDS of a public Stacking fit (lane L7e, wave 6): the family-local meaning of `call.params` /
#: `call.param_count` of a META_STACK_* FIT: `param_count` is META_STACK_FOLDS_FIT and `params` the address of
#: ONE `MetaStackFit` the caller filled. Its UNPACK read the cv ONCE, in the public door's words and order
#: (bindings/trees_public_meta_door.mojo `_splits`: the X / y row check, an int cv's stratified device folds, a
#: splitter's split, a user's index list checked as a partition), before X was admitted, and hands the folds as
#: int32 fold positions: the FIT computes and checks none. With an int32 row index (THE FOLD IN PLACE: X, y and
#: the weights are the caller's whole base, the fit's `n` rows are the index's) the members read the base by
#: number (the full fit draws the index, each fold's units draw its composed train rows, inside the caller's
#: resident scope, X's pin offered), each fold's test rows are read by number on the device when every base
#: member reads a row index and a scope (`resident`), else gathered once, and the final estimator reads the
#: meta features with the fit's own targets / weights / given y (`y_fold`, `w_fold`, `given_fold`: what the
#: public door's final fit read; no gather).
comptime META_STACK_FOLDS_FIT = 3

#: THE PIN REFERENCES of a public Voting fit (audit R1-MSE, wave 7): the family-local meaning of `call.params` /
#: `call.param_count` of a META_VOTE_* FIT: `param_count` is META_VOTE_REFS_FIT and `params` the address of ONE
#: `MetaStackFit` of which only `pin_refs` (references the caller took on EACH token, one per voting member) and
#: the three taken counts are read and written (`_stack_offer` / `_stack_taken`, stride = the members, first 0):
#: each image's scope cache may keep X, as the public door's member set at f2ed0dbf1e let every member take its
#: own reference (bindings/member_set_door.mojo `member_set_pins_take`). Without it (a nested vote: a search
#: candidate, a member of another meta-estimator) the caller's one reference goes to one cache (`_scope_offers`).
comptime META_VOTE_REFS_FIT = 5


struct MetaStackFit(Movable):
    """THE DOOR'S FOLDS (`META_STACK_FOLDS_FIT`): `n` the fit's rows; per fold its train and test int32 fold
    positions (addresses and counts, the caller's arrays, alive through the FIT); `y_fold` the fit's own
    targets (n int32 codes / float32 targets), `w_fold` its own float32 weights (0: none), `given_fold` /
    `given_dtype` THE GIVEN y of the fit's rows (0: none), all read by the final estimator; `resident`: the
    public fit runs in a resident scope of its own or the caller's (the door's `_meta_rows_resident`), so the
    test rows may be read by number.

    THE PIN REFERENCES (audit L7f, wave 6): the public door's member sets took ONE reference per member on X's,
    y's and the weights' owners (bindings/member_set_door.mojo `member_set_pins_take` at f2ed0dbf1e) and its
    by-number test placement one per member call (`_FoldPin`), so every image's scope cache could keep X
    resident: X went up once per image per fit and never per fold. `pin_refs` is how many references the caller
    took on EACH of `call.pin`, `call.y_pin` and `call.weights_pin` (one per nested member, the final included;
    0: none offered): the FIT then offers each token to every nested member that keeps an input resident, on any
    image (each image's cache publishes at most one entry per buffer, so at most `pin_refs` are kept), and counts
    in `pin_taken` / `y_pin_taken` / `weights_pin_taken` the references the caches took, as they are taken (also
    when the FIT raises), for the caller to return the rest. Before, the single reference reached only the first
    scoped member's image (`_scope_offers`), and the test placement offered none unless every scoped member,
    the final estimator included, was on one image: X was uploaded again per fit and per fold.

    `fit_failed` (audit L7f): the caller's own word, never read by the FIT: True while the caller's META NEW /
    FIT is running and still True when it raised, so the public fit takes the door's route WHOLE instead (the
    door fitted what a member call refused mid-run: it asked the estimator's public method).

    `gil` (wave 7b lane MSE-D): THE GIL HOOKS of a public Voting / Stacking FIT. Held: the caller called the
    FIT with the GIL held, and the FIT releases it only where the public door at f2ed0dbf1e released it (each
    nested set's worker phase and GIL_DOOR turns, `_fit_set`; each stacked placement whose members all run
    without the GIL, `_stack_place_released`), so the X gathers, finite scans and class passes the old door
    made with the GIL held are made with it held again. Default: not held (the caller chose the window)."""
    var n: Int
    var train_at: List[Int]
    var train_n: List[Int]
    var test_at: List[Int]
    var test_n: List[Int]
    var y_fold: Int
    var w_fold: Int
    var given_fold: Int
    var given_dtype: Int
    var resident: Bool
    var pin_refs: Int
    var pin_taken: Int
    var y_pin_taken: Int
    var weights_pin_taken: Int
    var fit_failed: Bool
    var gil: MemberGilHooks

    def __init__(out self, n: Int):
        self.n = n
        self.train_at = List[Int]()
        self.train_n = List[Int]()
        self.test_at = List[Int]()
        self.test_n = List[Int]()
        self.y_fold = 0
        self.w_fold = 0
        self.given_fold = 0
        self.given_dtype = MEMBER_F32
        self.resident = False
        self.pin_refs = 0
        self.pin_taken = 0
        self.y_pin_taken = 0
        self.weights_pin_taken = 0
        self.fit_failed = False
        self.gil = MemberGilHooks()


def _stack_folds_call(slot: _SlotPtr, call: _CallPtr) -> Bool:
    """A Stacking FIT whose caller handed THE DOOR'S FOLDS (`META_STACK_FOLDS_FIT`)."""
    return (_stack_kind_code(slot[].kind) and call[].params != 0
            and call[].param_count == META_STACK_FOLDS_FIT)


def _vote_refs_call(slot: _SlotPtr, call: _CallPtr) -> Bool:
    """A public Voting FIT whose caller took one pin reference per member (`META_VOTE_REFS_FIT`)."""
    return ((slot[].kind == META_VOTE_CLASSIFIER or slot[].kind == META_VOTE_REGRESSOR) and call[].params != 0
            and call[].param_count == META_VOTE_REFS_FIT)


def _gil_of(slot: _SlotPtr, call: _CallPtr) -> MemberGilHooks:
    """THE GIL HOOKS (wave 7b lane MSE-D) the caller of a public Voting / Stacking FIT handed in its box
    (`MetaStackFit.gil`); not held for every other FIT (its caller chose the window)."""
    if _stack_folds_call(slot, call) or _vote_refs_call(slot, call):
        return MutPointer[MetaStackFit, MutUntrackedOrigin](unsafe_from_address=call[].params)[].gil
    return MemberGilHooks()


def _stack_place_released(slot: _SlotPtr, call: _CallPtr, bases: Int) -> MemberGilHooks:
    """THE GIL HOOKS (wave 7b lane MSE-D) a public Stacking FIT releases around one stacked placement
    (`stack_place_run`, the members' calls one after the other on this thread): held only when every base
    member's kind runs without the GIL (MEMBER_GIL_FREE or MEMBER_GIL_DOOR), as the public door at
    f2ed0dbf1e released its placement RUN over the members it opened GIL-free (`_stack_place` /
    `_stack_place_indexed`); otherwise not held: the placement runs with the GIL held."""
    var gil = _gil_of(slot, call)
    if not gil.held:
        return gil
    for u in range(bases):  # driver-loop: over the stacked members (one mask test each)
        if u >= len(slot[].masks) or (slot[].masks[u] & (MEMBER_GIL_FREE | MEMBER_GIL_DOOR)) == 0:
            return MemberGilHooks()
    return gil


def _stack_reads_index(slot: _SlotPtr, call: _CallPtr) -> Bool:
    """THE FOLD IN PLACE of a public Stacking FIT (lane L7e, wave 6): an int32 host row index beside THE
    DOOR'S FOLDS is read in place (no gather, `_fit`); any other stacking fit's index is gathered by `_fit`."""
    return (_stack_folds_call(slot, call) and _index_given(call) and call[].row_index.dtype == MEMBER_I32
            and _index_ok(call[].row_index))


#: THE PIN REFERENCES (audit L7f): what `_stack_offer` offered a unit (bits of its answer byte).
comptime _STACK_OFFER_X = 1
comptime _STACK_OFFER_Y = 2
comptime _STACK_OFFER_W = 4


def _stack_offer(slot: _SlotPtr, mut run: MemberSetRun, call: _CallPtr, box: Int, stride: Int, first: Int,
                 x_too: Bool) -> List[UInt8]:
    """THE PIN REFERENCES of a public Stacking FIT (audit L7f, wave 6; `MetaStackFit` note): the caller's scope
    and tokens offered to EVERY unit of `run` whose nested member (`first + v % stride`: a fold's units are
    `stride` members per fold, the final set member `first`) keeps an offered input resident (`_scoped`), on any
    image, as the public door's member sets offered each member its own reference (`member_set_resident` /
    `member_set_resident_inputs`); X's token only when `x_too` (the final estimator reads the meta features, not
    X), y's and the weights' only where the unit reads the caller's own. Nothing when the caller took no
    references (`pin_refs` 0). Per unit, the `_STACK_OFFER_*` bits of what it was offered (empty: nothing)."""
    var offered = List[UInt8]()
    var held = MutPointer[MetaStackFit, MutUntrackedOrigin](unsafe_from_address=box)
    if call[].scope == MEMBER_SCOPE_NONE or not member_pins_offered(call[]) or held[].pin_refs < 1:
        return offered^
    var per = max(stride, 1)
    run.scope = call[].scope
    offered = List[UInt8](length=len(run.plans), fill=UInt8(0))
    for v in range(len(run.plans)):  # driver-loop: over the set's units (one mask test each)
        if not _scoped(slot, first + v % per):
            continue
        var bits = 0
        if x_too and call[].pin != 0:
            run.pin_tokens[v] = call[].pin
            bits |= _STACK_OFFER_X
        if call[].y_pin != 0 and call[].y.data != 0 and run.targets[v] == call[].y.data:
            run.y_pin_tokens[v] = call[].y_pin
            bits |= _STACK_OFFER_Y
        if call[].weights_pin != 0 and call[].weights.data != 0 and run.weights[v] == call[].weights.data:
            run.weights_pin_tokens[v] = call[].weights_pin
            bits |= _STACK_OFFER_W
        offered[v] = UInt8(bits)
    return offered^


def _stack_taken(run: MemberSetRun, offered: List[UInt8], box: Int):
    """After a set's fits (returned or raised): one reference counted per token a unit was offered and its cache
    took (the set zeroed the X token, marked y's / the weights'), into the caller's `MetaStackFit` counts."""
    var held = MutPointer[MetaStackFit, MutUntrackedOrigin](unsafe_from_address=box)
    for v in range(len(offered)):  # driver-loop: over the set's units (one answer byte each)
        var bits = Int(offered[v])
        if bits == 0:
            continue
        if (bits & _STACK_OFFER_X) != 0 and v < len(run.pin_tokens) and run.pin_tokens[v] == 0:
            held[].pin_taken += 1
        if (bits & _STACK_OFFER_Y) != 0 and v < len(run.y_taken) and run.y_taken[v] != UInt8(0):
            held[].y_pin_taken += 1
        if (bits & _STACK_OFFER_W) != 0 and v < len(run.weights_taken) and run.weights_taken[v] != UInt8(0):
            held[].weights_pin_taken += 1


def _stack_fit_offered(slot: _SlotPtr, mut run: MemberSetRun, call: _CallPtr, box: Int, stride: Int, first: Int,
                       x_too: Bool) raises:
    """`_fit_set` of a public Stacking FIT's set with THE PIN REFERENCES offered (`_stack_offer`) and the
    references the caches took counted (`_stack_taken`) whether the fits returned or raised."""
    var offered = _stack_offer(slot, run, call, box, stride, first, x_too)
    try:
        _fit_set(run, call, stride, _gil_of(slot, call))
    finally:
        _stack_taken(run, offered, box)


def _stack_fit_scoped(slot: _SlotPtr, mut run: MemberSetRun, call: _CallPtr, stride: Int) raises:
    """`_fit_set` of a Stacking FIT's set without THE DOOR'S FOLDS (a fit through the C functions, or a nested stack)
    inside a resident scope (2026-12-17; before, this route offered no member the caller's scope, so a
    StackingClassifier fitted inside the caller-held scope of the C library uploaded X for every member of every fold
    and kept nothing: identity.resident-scope.stacking on the AMD GPU). The set's units read the caller's whole X by
    view or by fold row number, so the caller's scope is recorded on the set and X's (y's, the weights') token
    offered by THE PIN RULE (`_fit_offered`: one reference, the first scoped member's cache; its next members and
    folds are that cache's hits). No scope on the call: `_fit_set`, as before (one compare)."""
    if call[].scope == MEMBER_SCOPE_NONE:
        _fit_set(run, call, stride)
        return
    run.scope = call[].scope
    _fit_offered(slot, run, call, stride)


def _fit_stack(slot: _SlotPtr, call: _CallPtr) raises:
    """`_StackingBase._fit_stack`: the members on every row, the width probe, the cv folds' members and
    their test outputs into the meta features, the passthrough columns, the final estimator. THE DOOR'S
    FOLDS (`META_STACK_FOLDS_FIT`, lane L7e wave 6: the public fit, module note above): the folds are the
    caller's, X may be read by row index in the caller's resident scope (the public door's routes, moved:
    bindings/trees_public_meta_door.mojo `_stacking_fit_run` at e9704b4913), and the final estimator reads
    the fit's own targets. Without it (a nested stack: a search candidate, a member of another
    meta-estimator) the folds are computed here over the fit's rows, as before."""
    var classifier = slot[].kind == META_STACK_CLASSIFIER
    var k = call[].classes if classifier else 0
    var y_dtype = MEMBER_I32 if classifier else MEMBER_F32
    var nb = call[].x.rows  # rows of X as the members read it (a fold's whole base under a row index)
    var d = call[].x.cols
    var x = call[].x.data
    var y = call[].y.data  # the members' targets at the rows of X
    var weights = call[].weights.data if call[].weights.given() else 0
    var bases = len(slot[].stack_kinds)
    var glue = slot[].glue
    var binary = k == 2
    var every = List[Int32]()  # a member that holds every class
    var door_folds = _stack_folds_call(slot, call)
    var index = call[].row_index.data if (door_folds and _index_given(call)) else 0
    var n = nb  # the fit's rows (the meta features' rows)
    var y_fold = y
    var w_fold = weights
    var given_fold = 0
    var given_dtype = MEMBER_F32
    var resident = False
    var pin_refs = 0  # THE PIN REFERENCES (audit L7f): the caller's references per token, 0 without THE DOOR'S FOLDS
    var tr_at = List[Int]()
    var tr_n = List[Int]()
    var te_at = List[Int]()
    var te_n = List[Int]()
    if door_folds:
        var box = MutPointer[MetaStackFit, MutUntrackedOrigin](unsafe_from_address=call[].params)
        n = box[].n
        pin_refs = box[].pin_refs
        if (index != 0 and call[].row_index.rows != n) or (index == 0 and n != nb) or len(box[].train_at) < 1 or (
                len(box[].train_n) != len(box[].train_at) or len(box[].test_at) != len(box[].train_at)
                or len(box[].test_n) != len(box[].train_at)):
            raise Error("member ABI: a stacking member's caller folds need the fit's rows and a train and a test "
                        + "side per fold")
        y_fold = box[].y_fold
        w_fold = box[].w_fold
        given_fold = box[].given_fold
        given_dtype = box[].given_dtype
        resident = box[].resident
        tr_at = box[].train_at.copy()
        tr_n = box[].train_n.copy()
        te_at = box[].test_at.copy()
        te_n = box[].test_n.copy()
    elif slot[].split.kind != MSEL_SPEC_NONE:
        # THE SPLITTER CV (lane mf-split4): this fit's folds first, as the door
        # computes its splits before any member fit.
        _split_folds(slot, n, y if classifier else 0, k, _no_groups(), 0 if classifier else y,
                     0 if classifier else slot[].fit_given, slot[].fit_given_dtype)
    var columns = List[Int32](length=max(d, 1), fill=Int32(0))
    for j in range(d):  # small-loop(the column numbers 0 .. d-1 of a fold's gather, once per fit)
        columns[j] = Int32(j)
    slot[].classes = k
    slot[].states = List[Int](length=bases + 1, fill=0)
    _frozen_labels_kept(slot, bases + 1, k)
    # 1. The members on every row (one set). THE DOOR'S FOLDS: they draw the caller's row index (0: every row)
    # out of X in the caller's resident scope, X's, y's and the weights' pins offered (the door's full
    # `_fit_units_drawn` with `full_draws`, its set's `member_set_resident` / `_inputs`).
    var full = _set_of_call(slot, call, y_dtype) if door_folds else _set_of(slot, x, n, d, y_dtype)
    for u in range(bases):  # driver-loop: over the stacked members (admission, once each)
        _add(slot, full, u, k, y, weights, index, n if index != 0 else 0)
    if door_folds:
        # THE PIN REFERENCES (audit L7f): every scoped member offered the caller's tokens, on any image.
        _stack_fit_offered(slot, full, call, call[].params, bases, 0, True)
    else:
        _stack_fit_scoped(slot, full, call, bases)
    _keep_states(slot, full, 0)
    if door_folds:
        # THE NOTICE PHASES (audit L7f): the full set's notices end here (the door raised them after that set).
        slot[].notice_cut = len(slot[].notice_owner)
    _nested_outputs(slot)
    var counts = _stack_counts(slot, k, every)
    # THE TEST ROWS BY NUMBER (the door's `indexable`, its full fit's kind masks): inside a resident scope,
    # every base member's kind reads a row index and keeps X resident. A fit through the C functions (no door's
    # folds) inside the caller's scope reads them by number too (`_stack_fit_scoped`): X is the caller's whole X.
    var indexable = (resident or not door_folds) and call[].scope != MEMBER_SCOPE_NONE and bases > 0
    for u in range(bases):  # driver-loop: over the stacked members (one mask test each)
        if u >= len(slot[].masks) or (slot[].masks[u] & MEMBER_CAN_ROW_INDEX) == 0 or (
                slot[].masks[u] & MEMBER_CAN_SCOPE) == 0:
            indexable = False
    # 2. The width probe over the first rows (THE FOLD IN PLACE: the fit's first rows, gathered: the door's
    # `head`).
    var head_keep = List[List[Float32]]()
    var head_n = min(n, 2)
    var head_rows = List[Float32]()
    var head = VoteRows(x, head_n, d)
    if index != 0:
        head_rows = List[Float32](length=max(head_n * d, 1), fill=0.0)
        gather_view_f32(glue, x, nb, d, index, head_n, Span(columns), d, head_rows)
        head = VoteRows(Int(head_rows.unsafe_ptr()), head_n, d)
    var members = _stack_members(slot, slot[].states, 0, head, every, head_keep)
    var widths = List[Int]()
    # THE GIL HOOKS (wave 7b lane MSE-D): the placement's window, the old door's (`_stack_place_released`).
    var place_gil = _stack_place_released(slot, call, bases)
    var refused = VOTE_ALL_ANSWERED
    var probe_state = place_gil.release()
    try:
        refused = stack_place_run(glue, head, members, slot[].stack_kinds, counts, k, binary, 0, 0, 0, 0, 0,
                                  widths, 0)
    finally:
        place_gil.reacquire(probe_state)
    _ = len(head_keep)  # the label blocks are read through the RUN above
    if refused != VOTE_ALL_ANSWERED:
        vote_member_raise(members[refused], head)
    var total = 0
    for j in range(len(widths)):  # driver-loop: over the stacked members
        total += widths[j]
    var width = total + (d if slot[].flag else 0)
    slot[].widths = widths.copy()
    slot[].total = total
    var meta = List[Float64](length=max(n * width, 1), fill=0.0)
    var meta_at = Int(meta.unsafe_ptr())
    # 3. The cv folds: THE DOOR'S FOLDS (read above), else a user's index list (the entry's typed folds,
    # checked here), else stratified over the codes (classifier) or plain (regressor).
    var n_splits = 0 if door_folds else slot[].folds
    var fold_counts = List[Int32](length=n_splits + 1, fill=Int32(0))
    var fold_rows = List[Int32](length=max(n_splits * n, 1), fill=Int32(0))
    var rows_at = Int(fold_rows.unsafe_ptr())
    if door_folds:
        pass
    elif len(slot[].fold_test) > 0:
        _user_folds(slot, n, tr_at, tr_n, te_at, te_n, True)
    else:
        var codes_at = y if classifier else Int(fold_counts.unsafe_ptr())
        var status = xt_device_folds(glue, codes_at, rows_at, Int(fold_counts.unsafe_ptr()), n, n_splits, k)
        if status == 1:
            raise Error("ValueError: n_splits=" + String(n_splits)
                        + " cannot be greater than the number of members in each class")
        if status != 0:
            raise Error("ValueError: y codes outside [0, n_classes)")
        var last = 0
        for f in range(n_splits):  # driver-loop: over the cv folds
            if Int(fold_counts[f]) > 0:
                last = f
        for f in range(last + 1):  # driver-loop: over the cv folds (their train and test rows)
            var c = Int(fold_counts[f])
            tr_at.append(rows_at + 4 * (f * n))
            tr_n.append(n - c)
            te_at.append(rows_at + 4 * (f * n + n - c))
            te_n.append(c)
    var used = len(te_at)
    # THE FOLD IN PLACE: each fold's train and test rows as rows of X (one parallel gather each, the door's
    # `_meta_compose`); without an index they are the fold positions themselves.
    var tr_x = tr_at.copy()
    var te_x = te_at.copy()
    var composed = List[List[Int32]]()
    if index != 0:
        for f in range(used):  # driver-loop: over the cv folds (their train and test rows composed, once each)
            composed.append(List[Int32](length=max(tr_n[f], 1), fill=Int32(0)))
            tr_x[f] = Int(composed[len(composed) - 1].unsafe_ptr())
            _gather_bytes(index, tr_at[f], False, tr_n[f], 4, tr_x[f])
            composed.append(List[Int32](length=max(te_n[f], 1), fill=Int32(0)))
            te_x[f] = Int(composed[len(composed) - 1].unsafe_ptr())
            _gather_bytes(index, te_at[f], False, te_n[f], 4, te_x[f])
    # A classifier fold whose train rows lack a class (a user's folds can) is
    # fitted on its own classes, re-coded, as the door's member fit on that
    # fold's codes; its members' columns are then placed at their classes.
    # (THE FOLD IN PLACE: over the members' targets at the rows of X, the fold's composed train rows: the
    # door's `_fit_units_drawn` class pass and re-code over its `_meta_take` targets.)
    var held = List[List[Int32]]()
    var recoded = List[List[Int32]]()
    if classifier:
        _held_and_codes(y, k, nb, tr_x, tr_n, held, recoded)
    # Waves of folds: as many folds' train blocks as the workers use at once
    # (ceil(workers / members) folds on the CPU, one fold when a member runs on
    # a GPU), the wave rule of `_stacking_fit`.
    var host = True
    for u in range(bases):  # driver-loop: over the stacked members (their routes)
        if slot[].plans[u].route.device != DEVICE_CPU:
            host = False
    var workers = 1
    if host:
        workers = native_unit_cores()
        if slot[].cap > 0:
            workers = min(workers, slot[].cap)
    var wave = max(1, (workers + bases - 1) // max(bases, 1))
    var f0 = 0
    while f0 < used:  # driver-loop: over waves of cv folds
        var f1 = min(used, f0 + wave)
        # THE DOOR'S FOLDS: the units draw their composed train rows out of X in the caller's resident scope
        # (`_set_of_call`), X's pin (and y's / the weights' where a unit reads the caller's own) offered.
        var run = _set_of_call(slot, call, y_dtype) if door_folds else _set_of(slot, x, n, d, y_dtype)
        # The held classes were read above: the set makes no second cover pass.
        run.skip_lacking = classifier
        for f in range(f0, f1):  # driver-loop: over the wave's cv folds (their units)
            var target = y
            var classes = k
            if classifier and len(held[f]) > 0:
                target = Int(recoded[f].unsafe_ptr())
                classes = len(held[f])
            var lacking = classifier and len(held[f]) > 0
            for u in range(bases):  # driver-loop: over the stacked members
                if lacking and _reads_held(slot[].plans[u]):
                    # a lacking fold: a nested class_weight dict read over its held codes (nested-meta AUDIT C)
                    _add_held(slot, run, u, held[f], target, weights, tr_x[f], tr_n[f])
                else:
                    _add(slot, run, u, classes, target, weights, tr_x[f], tr_n[f])
                if lacking and held_form(slot[].plans[u]):
                    # audit w974a: a search's scorers read the codes of every class, which are y's labels to a stack's folds
                    meta_held_tell(run.plans[run.count() - 1], slot[].held_told[0] if len(slot[].held_told) > 2 else k, -1,
                                   held[f])
        try:
            if door_folds:
                # THE PIN REFERENCES (audit L7f): each unit of every scoped member, on any image.
                _stack_fit_offered(slot, run, call, call[].params, bases, 0, True)
            else:
                _stack_fit_scoped(slot, run, call, bases)
            for v in range(len(run.states)):  # driver-loop: over the wave's units (their fit notices)
                member_step_notices(run.plans[v], run.states[v], v % bases, slot[].notice_owner, slot[].notice_words)
            for f in range(f0, f1):  # driver-loop: over the wave's cv folds (test outputs)
                var c = te_n[f]
                var test_at = te_at[f]
                var fold_held = held[f].copy() if classifier else List[Int32]()
                # The members' calls read their class count from the slot's plans in place.
                for u in range(bases):  # driver-loop: over the stacked members (the fold's class count)
                    slot[].plans[u].classes = _held_classes(fold_held, k) if classifier else 0
                var fold_counts_of = _stack_counts(slot, k, fold_held)
                var got = List[Int]()
                # THE TEST ROWS BY NUMBER (the door's `_stack_place_indexed`): every member reads the fold's
                # test rows by number out of the resident X, X's pin offered (THE PIN RULE, as `_rows`); a
                # refused call or one that raises places nothing the gathered placement below does not
                # place again (the door's fallback rule).
                var placed = False
                if indexable:
                    # THE PIN REFERENCES (audit L7f; the door's `_FoldPin`: one reference per member call, each
                    # member's answer in its own byte, `took_each`): X's token offered on every member's call,
                    # whatever image each member (or the final estimator) runs on; the references taken counted.
                    var pin = call[].pin if pin_refs > 0 else 0
                    var took = List[UInt8](length=max(bases, 1), fill=UInt8(0))
                    var by_number = VoteRows(x, nb, d, te_x[f], c, call[].scope, pin,
                                             Int(took.unsafe_ptr()) if pin != 0 else 0)
                    by_number.took_each = True
                    try:
                        var number_keep = List[List[Float32]]()
                        var number_members = _stack_members(slot, run.states, (f - f0) * bases, by_number, fold_held,
                                                            number_keep)
                        var answered = VOTE_ALL_ANSWERED
                        var number_state = place_gil.release()
                        try:
                            answered = stack_place_run(glue, by_number, number_members, slot[].stack_kinds,
                                                       fold_counts_of, k, binary, meta_at, n, width, test_at, 0, got,
                                                       0)
                        finally:
                            place_gil.reacquire(number_state)
                        _ = len(number_keep)  # the label blocks are read through the RUN above
                        placed = answered == VOTE_ALL_ANSWERED
                    except:
                        placed = False
                    if pin != 0:
                        var held_box = MutPointer[MetaStackFit, MutUntrackedOrigin](unsafe_from_address=call[].params)
                        for j in range(bases):  # driver-loop: over the stacked members (one answer byte each)
                            if took[j] != UInt8(0):
                                held_box[].pin_taken += 1
                    _ = len(took)  # written through the member calls above
                if not placed:
                    got = List[Int]()
                    var xte = List[Float32](length=max(c * d, 1), fill=0.0)
                    gather_view_f32(glue, x, nb, d, te_x[f], c, Span(columns), d, xte)
                    var rows = VoteRows(Int(xte.unsafe_ptr()), c, d)
                    var fold_keep = List[List[Float32]]()
                    var fold_members = _stack_members(slot, run.states, (f - f0) * bases, rows, fold_held, fold_keep)
                    var missed = VOTE_ALL_ANSWERED
                    var rows_state = place_gil.release()
                    try:
                        missed = stack_place_run(glue, rows, fold_members, slot[].stack_kinds, fold_counts_of, k,
                                                 binary, meta_at, n, width, test_at, 0, got, 0)
                    finally:
                        place_gil.reacquire(rows_state)
                    _ = len(fold_keep)  # the label blocks are read through the RUN above
                    if missed != VOTE_ALL_ANSWERED:
                        vote_member_raise(fold_members[missed], rows)
                    _ = len(xte)  # read through the RUN above
                _ = len(fold_held)  # the class columns are read through the RUN above
                for j in range(bases):  # driver-loop: over the stacked members
                    if got[j] != widths[j]:
                        # THE DOOR'S FOLDS: the public door's words (`_stacking_fit_run`); a nested stack's, as before.
                        if door_folds:
                            raise Error("a member's output width changed between folds")
                        raise Error("ValueError: a member's output width changed between folds")
        finally:
            # scikit-learn keeps no fold estimator: the wave's states and
            # gathered train blocks go here; the full members' class count
            # comes back to the slot's plans.
            member_set_run_release(run)
            for u in range(bases):  # driver-loop: over the stacked members (their class count)
                slot[].plans[u].classes = k
        f0 = f1
    _ = len(recoded)  # the re-coded targets are read through the fold sets above
    _ = len(composed)  # the composed fold rows are read through the fold sets and gathers above
    # 4. Passthrough: X after the members' columns (THE FOLD IN PLACE: the fit's own rows of X, gathered once,
    # as the door's passthrough gathered `mx.draw`).
    if slot[].flag:
        var order = List[Int32](length=max(n, 1), fill=Int32(0))
        _ = xt_iota_i32(slot[].glue, Int(order.unsafe_ptr()), n)  # the rows the scatter places, once per fit
        var source = x
        var fold_x = List[Float32]()
        if index != 0:
            fold_x = List[Float32](length=max(n * d, 1), fill=0.0)
            gather_view_f32(glue, x, nb, d, index, n, Span(columns), d, fold_x)
            source = Int(fold_x.unsafe_ptr())
        _ = xt_scatter(glue, meta_at, source, Int(order.unsafe_ptr()), n, width, n, d, total)
        _ = len(order)
        _ = len(fold_x)  # read through the scatter above
    # 5. The final estimator on the float32 meta features.
    slot[].meta32 = List[Float32](length=max(n * width, 1), fill=0.0)
    # one rounding pass of the meta features (the door's float32 admission), over row tasks (lane care-members sweep:
    # was a serial pass over every element per fit); the same rounding
    member_convert(Int(meta.unsafe_ptr()), MEMBER_F64, width, Int(slot[].meta32.unsafe_ptr()), MEMBER_F32, n, width,
                   False)
    _ = len(meta)
    _ = len(fold_rows)  # the fold draws are read through the fold sets above
    _ = len(fold_counts)
    _ = len(columns)
    _ = len(head_rows)
    # THE DOOR'S FOLDS: the final estimator's finite proof of the meta features, as the public door's final
    # fit proved its float32 meta block (`_fit_units_drawn`: one host scan when its kind does not test its
    # rows, refused in scikit-learn's words in the final estimator's name: member `bases`).
    if door_folds and bases < len(slot[].masks) and (slot[].masks[bases] & MEMBER_CAN_TEST_ROWS) == 0:
        if not host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(
                slot[].meta32.unsafe_ptr())), n * width):
            raise Error(String(META_NONFINITE) + String(bases) + " X")
    var last_set = _set_of(slot, Int(slot[].meta32.unsafe_ptr()), n, width, y_dtype)
    # The final estimator reads the fit's own rows: THE DOOR'S FOLDS hand its targets, weights and given y
    # (the public door's final fit read y, the weights and THE GIVEN y as given); else the caller's.
    _add(slot, last_set, bases, k, y_fold, w_fold, 0, 0)
    if (door_folds and y_fold != slot[].fit_y and given_fold != 0 and not classifier and bases < len(slot[].masks)
            and (slot[].masks[bases] & MEMBER_READS_Y_GIVEN) != 0):
        last_set.given_target(given_fold, given_dtype)
    if door_folds:
        # THE PIN REFERENCES (audit L7f; the door's final set offered its own references on y and the weights):
        # y's and the weights' tokens where the final reads the caller's own (no fold), never X's.
        var final_offered = _stack_offer(slot, last_set, call, call[].params, 1, bases, False)
        try:
            # THE GIL HOOKS (wave 7b lane MSE-D): the final set's windows, as the door's final member set.
            var final_failed = -1
            member_set_fit_hooked(last_set, final_failed, _gil_of(slot, call))
        finally:
            _stack_taken(last_set, final_offered, call[].params)
    else:
        member_set_fit(last_set)
    _keep_states(slot, last_set, bases)


def _fit_ovr(slot: _SlotPtr, call: _CallPtr) raises:
    """`_ovr_fit`: one binary unit on the codes (k == 2), else one per class
    on its indicator (`xt_indicator_codes`, the door's `_indicator`), every
    unit two classes, fitted as ONE set."""
    var k = call[].classes
    if k < 2:
        raise Error("y has fewer than 2 classes")
    var n = call[].x.rows
    var y = call[].y.data
    var units = 1 if k == 2 else k
    _expand(slot, units)
    slot[].targets = List[List[Int32]]()
    if k > 2:
        for j in range(k):  # driver-loop: over the classes (one native indicator each)
            var yj = List[Int32](length=max(n, 1), fill=Int32(0))
            _ = xt_indicator_codes(slot[].glue, y, Int(yj.unsafe_ptr()), 0, n, j)
            slot[].targets.append(yj^)
    # THE INDEXED ROWS (lane vdf-meta2): `n` is the caller's X rows (its whole base with a row index: the
    # indicators cover every base row, addressed as y), each unit drawing the row index.
    var run = _set_of_call(slot, call, MEMBER_I32)
    for u in range(units):  # driver-loop: over the units (admission into the set, once each)
        var target = y if k == 2 else Int(slot[].targets[u].unsafe_ptr())
        _add(slot, run, u, 2, target, 0, _draw(call), _draw_count(call))
    _fit_offered(slot, run, call, 1)
    slot[].states = List[Int](length=units, fill=0)
    _keep_states(slot, run, 0)
    slot[].classes = k


def _own_drawn(slot: _SlotPtr, drawn: List[Bool]) raises:
    """THE LIFETIME RULE: every kept unit fitted on a drawn block (a fold's
    train rows, a bag's draw) owns its rows before the set's gathered
    blocks, the draws and the re-coded targets go."""
    for u in range(len(slot[].states)):  # driver-loop: over the kept units (one ownership question each)
        if u < len(drawn) and drawn[u] and slot[].states[u] != 0:
            member_own(slot[].plans[u], slot[].states[u])


def _cal_some_classes(slot: _SlotPtr, mut plan: CalFitPlan, k: Int) raises:
    """THE CLASSES OF EVERY FOLD of a calibration over a frozen classifier that knows some of y's `k` classes (lane w971a;
    `search_kept`, `frozen_read`: ensemble/meta_frozen_admit.mojo), as scikit-learn 1.9.1's calibration.py reads them: each
    pair's member holds those classes, whatever its fold holds, and is calibrated on them (`cal_fold_place`'s rule of a
    fold that lacks a class); a class it never saw has probability 0. ensemble=False: cross_val_predict puts each fold's
    probabilities in the columns that the classifier's own labels number (`_enforce_prediction_order`), so they must be
    numbers among 0 .. k-1, and the calibrators are zipped with the columns from the first (`full_held`). A search that is
    the estimator is fitted by scikit-learn on codes for the folds and on labels at the end: the admission made it a plan
    for each (`meta_plan_fold_plan`, lane w973); one deeper down has one, taken only where the two are the same. Two small
    lists, once per such fit."""
    if slot[].search_kept[0] != k:
        raise Error("ValueError: mojolearn: CalibratedClassifierCV over a frozen classifier was handed " + String(k)
                    + " of the " + String(slot[].search_kept[0]) + " classes of y: the meta-estimator around it fitted it "
                    + "on rows that lack a class")
    var places = List[Int32](capacity=len(slot[].search_kept))
    for c in range(1, len(slot[].search_kept)):  # small-loop(the classifier's classes: their places among y's)
        places.append(Int32(slot[].search_kept[c]))
    plan.held_given = True
    var columns = places.copy()
    if not plan.ensemble:
        ref known = slot[].frozen_read[0][0]
        if not frozen_codes_within(known, k):
            raise Error("IndexError: mojolearn: CalibratedClassifierCV with ensemble=False (its 'auto' over a "
                        + "FrozenEstimator) numbers the columns of its cross-validated probabilities by the labels of a "
                        + "classifier that knows fewer classes than y, and they are not among 0 .. " + String(k - 1)
                        + "; give ensemble=True")
        columns = _class_values(known)
        var alike = msel_keeps_classes(slot[].base_plans[0]) or len(slot[].base_plans) > 1  # (`meta_plan_fold_plan`)
        for c in range(0 if alike else len(columns)):  # small-loop(the classes)
            if columns[c] != places[c]:
                raise Error("ValueError: mojolearn: CalibratedClassifierCV with ensemble=False over a search over a frozen "
                            + "classifier of fewer classes than y takes a y of 0 .. " + String(k - 1)
                            + "; give ensemble=True")
        plan.full_held = places.copy()
    for f in range(plan.folds()):  # small-loop(the cv folds: a few words each)
        plan.fold_classes[f] = columns.copy()


def _cal_semi_places(slot: _SlotPtr, k: Int) raises -> List[Int32]:
    """The places among y's `k` classes of the ones an estimator that reads the label -1 as no label knows, every one but
    -1 (`search_kept`: ensemble/meta_unlabelled.mojo; lane w973). A few words, once per calibration of such a one whose y
    holds -1."""
    if slot[].search_kept[0] != k:
        raise Error("ValueError: mojolearn: CalibratedClassifierCV over an estimator that reads -1 as no label was handed "
                    + String(k) + " of the " + String(slot[].search_kept[0]) + " classes of y: the meta-estimator around it "
                    + "fitted it on rows that lack a class")
    var places = List[Int32](capacity=k)
    for c in range(1, len(slot[].search_kept)):  # small-loop(the labelled classes)
        places.append(Int32(slot[].search_kept[c]))
    return places^


def _cal_semi_codes(slot: _SlotPtr, k: Int, places: List[Int32], codes: Int, n: Int, mut own: List[Int32]) raises:
    """y's `n` codes, of `k` classes, as the codes of the classes at `places`, -1 for a row of the label -1: one gather."""
    var table = List[Int32](length=max(k, 1), fill=Int32(-1))
    for c in range(len(places)):  # small-loop(the labelled classes)
        table[Int(places[c])] = Int32(c)
    _codes_taken(slot, table, codes, n, own)


def _cal_tells(slot: _SlotPtr, mut run: MemberSetRun, k: Int, codes: Int, tr_at: List[Int], tr_n: List[Int],
               semi: Bool, ensemble: Bool) raises:
    """WHERE THE LABEL -1 STANDS, for a calibration's units that ask it (`kept_form`: a search or another calibration that
    ends in an estimator that reads it as no label; lane w974): scikit-learn's calibration.py fits each fold's estimator on
    y as given, so on the classes that the fold's rows hold, -1 among them or not, and with ensemble=False on y's codes, in
    which no label is -1, but for the last, on every row of y as given. And WHICH CLASSES a fold holds, for a search among
    its units (`held_form`; audit w974a), whose scorers read the labels of all of them. Nothing for a leaf estimator; else
    one pass over y's labels, which are host words here as the folds are, a host task a fold that stops when it has seen
    every class (`msel_fold_classes`), once per such fit and before any of its units: nothing goes to a device or back."""
    var asks = held_form(slot[].base_plans[0])
    var kept = List[Int]()
    if kept_form(slot[].base_plans[0]) != KEPT_NONE:
        if len(slot[].kepts) == 1:
            kept = slot[].kepts[0].copy()
        elif semi:
            kept = slot[].search_kept.copy()
        else:
            kept = _plan_kept(slot[].base_plans[0])
    var used = len(tr_at)
    var held = List[List[Int32]]()
    var unlabelled = List[Bool]()  # (not asked: -1 is a class of these codes)
    var narrow = ensemble and len(kept) > 0 and kept[0] != 0
    if narrow or asks:
        msel_fold_classes(codes, [k], tr_at, tr_n, False, held, unlabelled)
    for f in range(used if len(kept) > 0 else 0):  # small-loop(the folds: a few words each)
        var told: List[Int] = [0]
        if narrow:
            told = meta_kept_narrow(kept, held[f], False, False)
        meta_kept_tell(run.plans[f], [told^])
    if not ensemble and len(kept) > 0:
        meta_kept_tell(run.plans[used], [kept^])
    if not asks:
        return
    # (`outer`: this fit's own rows lack a class of its admission, whose classes the places then name)
    var outer = len(slot[].held_told) > 2
    var whole = slot[].held_told[0] if outer else k
    var none = meta_kept_place(slot[].search_kept) if semi else -1  # the class of these codes that is the label -1
    var mark = slot[].held_told[1] if outer else -1
    if semi:
        mark = slot[].held_told[2 + none] if outer else none
    for f in range(used + (0 if ensemble else 1)):  # small-loop(the folds and the fit on every row: a few words each)
        var coded = f < used and not ensemble  # (fitted on codes, in which no label is -1)
        var lacking = f < used and len(held[f]) > 0
        if not outer and not lacking:
            continue
        var places = List[Int32]()
        for i in range(len(held[f]) if lacking else k):  # small-loop(the classes it holds)
            var c = Int(held[f][i]) if lacking else i
            if c == none and not coded:
                continue  # (its rows have the code -1)
            places.append(Int32(slot[].held_told[2 + c] if outer else c))
        meta_held_tell(run.plans[f], whole, -1 if coded else mark, places)


def _fit_cal[frozen: Bool = False](slot: _SlotPtr, call: _CallPtr) raises:
    """`frozen` (lane w931; chosen by `_fit_run`, so a fit of any other base compiles to the statements it had): the base
    is a FrozenEstimator: no unit is fitted, the scores are the adopted estimator's (`_cal_frozen_run`).
    `_cal_native`: the folds (an int cv: the stratified folds of
    `xt_device_folds`; THE SPLITTER CV, lane mf-split4b: our KFold /
    StratifiedKFold over this fit's rows, `_split_folds`; a user's index
    list: the entry's typed folds, checked by `_user_folds` as the door's
    `_splits` checks them, a partition only for ensemble=False), one unit
    per fold over its train rows (and one over every row for
    ensemble=False), `calibrated_fit_run`, then the kept pairs and their
    calibrators. A failing fit raises the first failing fold's words in
    fold order (GaussianProcessClassifier's one-class words with the label
    suffix its fit door adds, `_cal_fit_words`)."""
    if call[].weights.rows > 0:
        # lane w520-s1: scikit-learn's fit(X, y, sample_weight=None) takes the keyword; the weighted fold fits and
        # weighted calibrators are not implemented, so a given weight is refused, never ignored
        raise Error("NotImplementedError: mojolearn CalibratedClassifierCV: sample_weight is not implemented; fit "
            + "without it (each fold's classifier and calibrators are fitted unweighted)")
    var k = call[].classes
    if k < 2:
        raise Error("y has fewer than 2 classes")
    var some = len(slot[].search_kept) > 0  # lane w971a: a frozen classifier of some of y's classes (`_cal_some_classes`)
    var semi = some and not (len(slot[].frozen_read) > 0 and len(slot[].frozen_read[0]) > 0)  # or (lane w973) an
    # estimator that knows every class but the label -1, which it reads as no label
    some = some and not semi
    var semi_places = List[Int32]()
    if semi:
        semi_places = _cal_semi_places(slot, k)
        if k == 2 and slot[].words[META_CAL_ENSEMBLE] == 0.0:
            raise Error(META_CAL_BINARY_MARKER_WORDS)  # (a fit another meta-estimator makes: `meta_calibrated_semi` else)
    comptime if frozen:
        if slot[].prefit_plans[0].classes != k and not some:
            raise Error("ValueError: mojolearn: CalibratedClassifierCV: the frozen estimator was fitted on "
                        + String(slot[].prefit_plans[0].classes) + " classes and y holds " + String(k))
    # THE FOLD IN PLACE (lane typed-core-L7, wave 4j; the public door's `_cal_native` two indexes, moved):
    # with an int32 row index (`_cal_reads_index`) X and y are the caller's whole base (`x_rows` rows) and
    # this fit's `n` rows are the index's. The folds are computed over the fold's own codes, each fold's
    # train and test rows are composed into base rows (the door's `_meta_compose`), the units draw them out
    # of the base, and the caller's y is the units' target words at the base rows (the door's `_meta_take`).
    # THE FOLD'S OWN CODES (audit A7, wave 5): the public fit hands them (`_cal_fold_codes`: the n codes the
    # old door's RUN read, nothing gathered); a caller that does not (a nested set) has them gathered once
    # from the base-addressed y (it gathered X and y whole before wave 4j).
    var indexed = _index_given(call)
    var x_rows = call[].x.rows
    var n = call[].row_index.rows if indexed else x_rows
    var index = call[].row_index.data if indexed else 0
    var d = call[].x.cols
    var x = call[].x.data
    var draw_codes = call[].y.data
    var local = List[Int32]()
    var y = draw_codes
    if indexed:
        y = _cal_fold_codes(call, n)
        if y == 0:
            local = List[Int32](length=max(n, 1), fill=Int32(0))
            _gather_bytes(draw_codes, index, False, n, 4, Int(local.unsafe_ptr()))
            y = Int(local.unsafe_ptr())
    var glue = slot[].glue
    var sigmoid = slot[].words[META_CAL_SIGMOID] != 0.0
    var ensemble = slot[].words[META_CAL_ENSEMBLE] != 0.0
    var decision = slot[].words[META_CAL_DECISION] != 0.0
    # scikit-learn's two cv refusals, before any split or fit (lane mf-del5;
    # the door's one body, `cal_cv_check`): the fold count of an exact int
    # cv or of a splitter that stores `n_splits`, and a LeaveOneOut.
    var n_folds = 0
    if slot[].words[META_CAL_INT_CV] != 0.0:
        n_folds = slot[].folds
    elif msel_spec_has_n_splits(slot[].split.kind):
        n_folds = slot[].split.k
    cal_cv_check(y, n, k, n_folds, slot[].split.kind == MSEL_SPEC_LOO)
    # THE SPLITTER CV: this fit's folds first, as the door computes its
    # splits before any member fit.
    if slot[].split.kind != MSEL_SPEC_NONE:
        _split_folds(slot, n, y, k, _no_groups(), 0, 0, 0)
    var listed = len(slot[].fold_test) > 0
    var tr_at = List[Int]()
    var tr_n = List[Int]()
    var te_at = List[Int]()
    var te_n = List[Int]()
    var n_splits = 0 if listed else slot[].folds
    var fold_counts = List[Int32](length=n_splits + 1, fill=Int32(0))
    var fold_rows = List[Int32](length=max(n_splits * n, 1), fill=Int32(0))
    var rows_at = Int(fold_rows.unsafe_ptr())
    if listed:
        _user_folds(slot, n, tr_at, tr_n, te_at, te_n, not ensemble)
    else:
        var status = xt_device_folds(glue, y, rows_at, Int(fold_counts.unsafe_ptr()), n, n_splits, k)
        if status == 1:
            raise Error("n_splits=" + String(n_splits)
                        + " cannot be greater than the number of members in each class")
        if status != 0:
            raise Error("y codes outside [0, n_classes)")
        var last = 0
        for f in range(n_splits):  # driver-loop: over the cv folds
            if Int(fold_counts[f]) > 0:
                last = f
        for f in range(last + 1):  # driver-loop: over the cv folds (their train and test rows)
            var c = Int(fold_counts[f])
            tr_at.append(rows_at + 4 * (f * n))
            tr_n.append(n - c)
            te_at.append(rows_at + 4 * (f * n + n - c))
            te_n.append(c)
    var used = len(te_at)
    var units = used if ensemble else used + 1
    _expand(slot, units)
    # THE FOLD IN PLACE: each fold's train and test rows as base rows (one parallel gather each, the
    # door's `_meta_compose`); without an index they are the fold rows themselves.
    var tr_x = tr_at.copy()
    var te_x = te_at.copy()
    var composed = List[List[Int32]]()
    if indexed:
        for f in range(used):  # driver-loop: over the cv folds (their train and test rows composed, once each)
            composed.append(List[Int32](length=max(tr_n[f], 1), fill=Int32(0)))
            tr_x[f] = Int(composed[len(composed) - 1].unsafe_ptr())
            _gather_bytes(index, tr_at[f], False, tr_n[f], 4, tr_x[f])
            composed.append(List[Int32](length=max(te_n[f], 1), fill=Int32(0)))
            te_x[f] = Int(composed[len(composed) - 1].unsafe_ptr())
            _gather_bytes(index, te_at[f], False, te_n[f], 4, te_x[f])
    # THE RESIDENT ROWS (wave 4j; the door's `member_set_resident`): the caller's scope on the set, and X's
    # pin offered on the units' fits (`_offer_scope`: one reference, one cache).
    var run = MemberSetRun(x, x_rows, d, MEMBER_I32, MEMBER_I32)
    run.cap = slot[].cap
    run.scope = call[].scope
    # A nested class_weight DICT (nested-meta AUDIT H; its spec rebuilt over this fit's labels by the fit-time
    # admission, `meta_state_nested_cw`): a fold whose train rows lack classes reads it over the classes it holds (the
    # codes `cal_fold_classes_run` re-codes it onto, ascending: the same marks), as scikit-learn's fold fit reads the
    # dict over the fold's labels; one class pass over the folds, only for a base with a dict (one compare otherwise)
    var cal_held = List[List[Int32]]()
    if used > 0 and _reads_held(slot[].plans[0]):
        var cal_recoded = List[List[Int32]]()
        _held_and_codes(draw_codes, k, x_rows, tr_x, tr_n, cal_held, cal_recoded)
    # THE LABEL -1 AS NO LABEL (lane w973; calibration.py): every fold's fit reads y as given and so knows the other classes
    # its rows hold (`semi_held`); with ensemble=False cross_val_predict codes y first, so -1 is one more class to the
    # folds' fits, and only the fit over every row reads it as no label
    var semi_own = List[Int32]()
    var semi_held = List[List[Int32]]()
    var semi_recoded = List[List[Int32]]()
    if semi:
        _cal_semi_codes(slot, k, semi_places, draw_codes, x_rows, semi_own)
        if ensemble:
            _held_and_codes(Int(semi_own.unsafe_ptr()), k - 1, x_rows, tr_x, tr_n, semi_held, semi_recoded)
    if not ensemble and len(slot[].base_plans) > 1:
        for f in range(used):  # small-loop(the folds: the search as cross_val_predict fits it, `meta_plan_fold_plan`)
            slot[].plans[f] = slot[].base_plans[1].copy()
            slot[].masks[f] = slot[].base_masks[1]
    for f in range(used):  # driver-loop: over the cv folds (admission, once each)
        if f < len(semi_held):
            if len(semi_held[f]) > 0:
                _add_held(slot, run, f, semi_held[f], Int(semi_recoded[f].unsafe_ptr()), 0, tr_x[f], tr_n[f])
            else:
                _add(slot, run, f, k - 1, Int(semi_own.unsafe_ptr()), 0, tr_x[f], tr_n[f])
        elif f < len(cal_held) and len(cal_held[f]) > 0:
            _add_held(slot, run, f, cal_held[f], draw_codes, 0, tr_x[f], tr_n[f])
        else:
            _add(slot, run, f, k, draw_codes, 0, tr_x[f], tr_n[f])
    if not ensemble and semi:
        _add(slot, run, used, k - 1, Int(semi_own.unsafe_ptr()), 0, index, n if indexed else 0)
    elif not ensemble:
        _add(slot, run, used, k, draw_codes, 0, index, n if indexed else 0)
    if not some and (semi or len(slot[].kepts) > 0 or held_form(slot[].base_plans[0])
                     or kept_form(slot[].base_plans[0]) == KEPT_ALL):
        _cal_tells(slot, run, k, draw_codes, tr_x, tr_n, semi, ensemble)
    var offered = _offer_scope(slot, run, call)
    # THE SCORES' METHOD (wave 4j; the door's `_cal_native` checks, moved, in its order, before any fit): the
    # base's kind-exact mask was read at its admission (`base_masks`), so nothing is minted here.
    var kind_mask = slot[].base_masks[0] if len(slot[].base_masks) > 0 else 0
    var scoring = MEMBER_CAN_DECISION if decision else MEMBER_CAN_PREDICT_PROBA
    var both = MEMBER_CAN_DECISION | MEMBER_CAN_PREDICT_PROBA
    if (run.plans[0].family == MEMBER_FAMILY_ENSEMBLE and len(run.plans[0].params) > 2
            and Int(run.plans[0].params[0]) == 0 and run.plans[0].params[2] == 0.0 and (kind_mask & both) == 0):
        member_set_run_release(run)
        raise Error(String(META_CAL_NO_SCORES) + "0")
    if not run.plans[0].member.can(scoring) or (kind_mask & scoring) == 0:
        member_set_run_release(run)
        raise Error(String(META_CAL_NO_SCORES) + ("1" if not decision and (kind_mask & both) == 0 else "2"))
    var operation = MEMBER_OP_DECISION if decision else MEMBER_OP_PREDICT_PROBA
    var plan = CalFitPlan(x, n, d, y, k, operation, sigmoid, ensemble)
    if indexed:
        plan.in_base(x_rows, draw_codes)
    for f in range(used):  # driver-loop: over the cv folds (their test rows: fold positions, rows of X)
        plan.fold_in(te_at[f], te_x[f], te_n[f])
    if some:
        try:
            _cal_some_classes(slot, plan, k)
        except error:
            member_set_run_release(run)
            raise error^
    if semi and not ensemble:
        plan.full_held = semi_places.copy()  # (its calibrators are zipped with the folds' columns from the first)
    elif semi:
        plan.held_given = True
        for f in range(used):  # small-loop(the cv folds: a few words each)
            var held = semi_places.copy()
            if len(semi_held[f]) > 0:
                held = List[Int32](capacity=len(semi_held[f]))
                for c in range(len(semi_held[f])):  # small-loop(the classes the fold's rows hold)
                    held.append(semi_places[Int(semi_held[f][c])])
            plan.fold_classes[f] = held^
    # THE RESIDENT ROWS (wave 4j; the door's scoring pin): for a base whose kind reads a row index and keeps
    # X resident, every fold's scores are asked over X by row index in the caller's scope, X's pin offered.
    # The fits were offered the same one reference: the scope's one cache takes it at most once.
    if (call[].scope != MEMBER_SCOPE_NONE and call[].pin != 0 and (kind_mask & MEMBER_CAN_ROW_INDEX) != 0
            and run.plans[0].member.can(MEMBER_CAN_ROW_INDEX) and run.plans[0].member.can(MEMBER_CAN_SCOPE)):
        plan.resident(call[].scope, call[].pin)
    var res = CalFitOut()
    var answered = CAL_ALL_ANSWERED
    var failure = String("")
    try:
        comptime if frozen:
            _cal_frozen_run(slot, run, plan, res, used)  # lane w931: the adopted estimator's scores, no unit fitted
        else:
            answered = calibrated_fit_run(glue, run, plan, res)
    except error:
        # A refused scoring call (its member's words; the door's `_cal_native` caught it the same way).
        failure = String(error)
        answered = CAL_FIT_FAILED
    # THE PIN RULE: the caller's reference was taken when a unit's fit or a fold's scoring cache took it.
    _note_scope(run, call, offered)
    if call[].pin != 0 and plan.pins_taken() > 0:
        call[].pin_kept = 1
    if answered != CAL_ALL_ANSWERED:
        var first = member_set_first_failure(run)
        var words = String("RuntimeError: mojolearn: a CalibratedClassifierCV member's fit failed")
        if failure.byte_length() > 0:
            words = failure
            first = -1
        # A unit whose kind tests its rows refused a non-finite X / y in its entry's words: the base's
        # scikit-learn words (`META_NONFINITE`, member 0), under the caller's deferred test (wave 4j).
        if (call[].flags & (MEMBER_X_UNTESTED | MEMBER_Y_UNTESTED)) != 0:
            var which = String("X") if admitted_entry_nonfinite(words, "X") else (
                String("y") if admitted_entry_nonfinite(words, "y") else String(""))
            if which.byte_length() > 0:
                member_set_run_release(run)
                raise Error(String(META_NONFINITE) + "0 " + which)
        if first >= 0:
            words = run.errors[first].copy()
            if (first < plan.folds() and len(plan.fold_classes[first]) == 1
                    and run.plans[first].family == MEMBER_FAMILY_GP and words.endswith("got 1 class")):
                words += " (only class " + String(Int(plan.fold_classes[first][0])) + " is present)"
        # THE LACKING FOLDS (wave 4j; the door's `_cal_warn_lacking` on its failure path): ensemble=False
        # warned for each fold before the failing one (and the failing one when its scores were refused),
        # kept for the boundary to raise before these words.
        slot[].fail_notices = List[List[Float64]]()
        if not ensemble and plan.failed_fold >= 0:
            _cal_lacking(plan, plan.failed_fold + 1 if plan.failed_scoring else plan.failed_fold, k,
                         slot[].fail_notices)
        member_set_run_release(run)
        raise Error(words)
    # The kept pairs: every fold's unit (ensemble), else only the unit over every row.
    var kept = List[Int]()
    if ensemble:
        for f in range(used):  # driver-loop: over the cv folds
            kept.append(f)
    else:
        kept.append(used)
    var pairs = len(kept)
    var plans = List[MemberPlan](capacity=pairs)
    var masks = List[Int](capacity=pairs)
    var drawn = List[Bool](capacity=pairs)
    slot[].states = List[Int](length=pairs, fill=0)
    slot[].unit_held = List[List[Int32]](capacity=pairs)
    for i in range(pairs):  # driver-loop: over the kept pairs (their states change owner)
        var u = kept[i]
        plans.append(run.plans[u].copy())
        meta_kept_untell(plans[i])  # (that fit's own words: no later one's)
        masks.append(slot[].masks[u])
        drawn.append(u < used or indexed)  # the full unit over a fold drew the caller's index
        slot[].states[i] = run.states[u]
        run.states[u] = 0
        slot[].unit_held.append(plan.fold_classes[u].copy() if u < plan.folds() else plan.full_held.copy())
    # Every unit's fit notices, in unit order (a discarded fold's with the first pair's context: one base class).
    for u in range(len(run.states)):  # driver-loop: over the units (their fit notices)
        var owner = 0
        for i in range(pairs):  # small-loop(the kept pairs)
            if kept[i] == u:
                owner = i
        var state = slot[].states[owner] if run.states[u] == 0 else run.states[u]
        member_step_notices(run.plans[u], state, owner, slot[].notice_owner, slot[].notice_words)
    if not ensemble:
        # THE LACKING FOLDS (wave 4j; the door's `_cal_warn_lacking` after the fit notices): one
        # MEMBER_NOTICE_FOLD_LACKING per fold whose train rows lack a class, in fold order, owned by the
        # one kept pair (its context's RuntimeWarning, as the door warned).
        var lacking = List[List[Float64]]()
        _cal_lacking(plan, plan.folds(), k, lacking)
        for i in range(len(lacking)):  # small-loop(one notice per lacking fold)
            slot[].notice_owner.append(0)
            slot[].notice_words.append(lacking[i].copy())
    slot[].plans = plans^
    slot[].masks = masks^
    try:
        _own_drawn(slot, drawn)
    finally:
        # The discarded fold units (ensemble=False) and the gathered blocks go.
        member_set_run_release(run)
    _ = plan.folds()  # its re-coded targets were read through the fits and the ownership above
    _ = len(fold_rows)  # the fold rows are read through the fits and the ownership above
    _ = len(fold_counts)
    _ = len(slot[].fold_train)  # a listed or split cv's rows, read through the fits and the ownership above
    _ = len(local)  # THE FOLD IN PLACE: the fold's codes, the composed rows, read through the RUN and the ownership
    _ = len(composed)
    _ = len(semi_own)  # the codes without the label -1, read as those are
    _ = len(semi_recoded)
    _ = len(tr_x)
    _ = len(te_x)
    slot[].cal_iso = res.isotonic.copy()
    slot[].cal_a = res.a.copy()
    slot[].cal_b = res.b.copy()
    slot[].cal_m = res.m.copy()
    slot[].cal_kx = res.knots_x.copy()
    slot[].cal_ky = res.knots_y.copy()
    slot[].pair_first = List[Int](capacity=pairs)
    slot[].pair_count = List[Int](capacity=pairs)
    if ensemble:
        for f in range(used):  # driver-loop: over the cv folds (their calibrators)
            slot[].pair_first.append(res.first[f])
            slot[].pair_count.append(res.count[f])
    else:
        slot[].pair_first.append(res.final_first)
        slot[].pair_count.append(res.final_count)
    slot[].classes = k


def _bag_count(is_int: Bool, value: Float64, total: Int, name: String) raises -> Int:
    """`_BaggingBase._count`: an int as it is, a fraction of `total`
    truncated (its domain (0, 1] proved by the UNPACK); the resolved count's
    refusal in the door's words."""
    var k = Int(value) if is_int else Int(value * Float64(total))
    return boost_count_check(name, k, total)


@always_inline
def _tree_plan_family(family: Int) -> Bool:
    """A tree, forest or extra-trees member (the families whose plan words hold the forest seed slot)."""
    return family == MEMBER_FAMILY_TREE or family == MEMBER_FAMILY_FOREST or family == MEMBER_FAMILY_EXTRA_TREES


def _seed_words(mut plan: MemberPlan, seed: Int) raises:
    """A Bagging unit's member seed in its forest seed slot words (an exact
    nonnegative int: both readings, no flag; the door's `_clone_from`)."""
    if len(plan.params) < ADA_MEMBER_SEED_WORD + 3:
        raise Error("member ABI: a Bagging member's base has no seed slot")
    plan.params[ADA_MEMBER_SEED_WORD] = bitcast[DType.float64](Int64(seed))
    plan.params[ADA_MEMBER_SEED_WORD + 1] = Float64(seed)
    plan.params[ADA_MEMBER_SEED_WORD + 2] = 0.0


def _cw_tail_words(words: List[Float64], at: Int) -> Int:
    """The class-weight tail's length at `at`: its head and K weights (the
    dict's K named flags were deleted 2026-11-24 by lane/w3f3-h with their
    one reader, `_bag_class_rows`)."""
    var count = max(Int(words[at + META_CW_K]), 0)
    return META_CW_HEAD + count


def _cw_mode(words: List[Float64], at: Int) -> Int:
    """The class-weight tail's mode at `at` (META_CW_NONE when absent)."""
    if len(words) < at + META_CW_HEAD:
        return META_CW_NONE
    return Int(words[at + META_CW_MODE])


def _cw_spec(slot: _SlotPtr) -> List[Float64]:
    """The class_weight dict of a Bagging's / an AdaBoost's base (lane nested-meta P3 b: `MemberPlan.cw_keys`, its keys
    and weights kept at construction), empty when its base has none. Once per fit (a copy of a few words)."""
    for u in range(len(slot[].base_plans)):  # small-loop(the base plans: one or two)
        if len(slot[].base_plans[u].cw_keys) > 0:
            return slot[].base_plans[u].cw_keys.copy()
    return List[Float64]()


def _tree_class_rows(words: List[Float64], at: Int, codes: Int, n: Int, k: Int, mut rows: List[Float32],
                     spec: List[Float64]) raises -> Int:
    """FIT: the float32 class_weight row weights of a tree, forest or
    extra-trees fit over the int32 codes `codes` (n rows, k classes) from
    the class-weight tail at `at` (META_CW_*), the forest door's own rows
    (bindings/class_weight_rows_boundary_pack.mojo
    `class_weight_rows_admitted[CLASS_WEIGHT_TREES]`, as
    bindings/trees_public_inputs_door.mojo `trees_class_rows_only` calls it):
    for 'balanced' the class counts (LABEL_WEIGHTS_COUNTS), widened to
    int64, and scikit-learn's ratios (`class_ratio_f64`, mode 0); for a dict
    the weights read at UNPACK; then the per-class float32 plan
    (`class_weight_rows_plan`) and the row gather (LABEL_WEIGHTS_ROWS), with
    the x_trees image's own label-weights kernels (the descriptor the door
    reaches through its provider: `label_weights_native_v1`). Answers the
    rows' address (in `rows`), or 0 when every class weight is 1 (the door
    then hands the fit no weights). No Python.
    ONE BODY (audit of lane M-TREES, 2026-12-06): the counts, ratios, plan and gather are
    core/forest_class_weight.mojo `forest_class_rows`, the body the forest member's own C fit
    (`class_weight='balanced'` / a dict table) runs; this function reads only the tail's mode and its dict
    table. The body that stood here was that function word for word (recoverable at 97957df7ed)."""
    var mode = _cw_mode(words, at)
    if mode == META_CW_NONE:
        return 0
    var inputs = ClassWeightInputs()
    var balanced = mode == META_CW_BALANCED
    if not balanced:
        var table = Int(words[at + META_CW_K])
        if table < 0 and len(spec) > 0:
            # lane nested-meta (P3 b): the base's dict read over THIS fit's codes 0 .. k-1 (scikit-learn's Bagging and
            # AdaBoost fit their base on the label encoder's codes; core/member_plan_cw.mojo, its absent-key words)
            var all_one = True
            inputs.values = member_plan_cw_codes(spec, k, all_one)
            inputs.all_one = all_one
            return forest_class_rows(False, inputs, codes, n, k, rows)
        if table < 0:
            raise Error("TypeError: mojolearn: a member whose tree has a class_weight dict is fitted only by a "
                        + "caller that hands over its labels")
        if table != k:
            raise Error("member ABI: the class_weight table has " + String(table) + " entries for " + String(k)
                        + " classes")
        for c in range(k):  # small-loop(the k dict weights read at UNPACK)
            inputs.values.append(words[at + META_CW_HEAD + c])
        inputs.all_one = words[at + META_CW_ALL_ONE] != 0.0
    return forest_class_rows(balanced, inputs, codes, n, k, rows)


# TOMBSTONE: _bag_class_rows (the per-draw class_weight rows of a Bagging unit fitted on its draw's classes) deleted
# 2026-11-24 by lane/w3f3-h: a unit that takes sample_weight is now fitted on the whole y (scikit-learn 1.9.1
# _bagging.py:164-172), its class_weight rows over y (`_tree_class_rows`); code recoverable at a5b8bf2008.


# ------------------------------------------------------------ THE WARM BAG (lane w1001)
#
# scikit-learn 1.9.1 ensemble/_bagging.py `BaseBagging._fit` with warm_start=True on a fitted ensemble: n_more =
# n_estimators - len(estimators_); below zero its ValueError, zero its UserWarning and nothing fitted, above zero the
# members kept and n_more fitted after them, their seeds the ones a whole fit gives those places. Here a member's draws
# and seed come from (random_state, its place) alone, so members 0 .. 4 of a bag grown from 5 to 10 stay as they are and
# 5 .. 9 are a whole fit's, word for word, on every column. THE BATCHED ROUTE grows its one forest by the forest member's
# own warm start (ensemble/forest_member_run.mojo THE WARM START, the same rule) where this fit's rows are drawn as the
# kept trees' were; otherwise its trees become members one by one and the new ones are fitted beside them.


def _forest_scalars(plan: MemberPlan, state: Int) raises -> List[Float64]:
    """A fitted forest's scalars and metadata words (ensemble/forest_member_run.mojo `_scalars`: features, trees, nodes,
    outputs, ..), as a list of the caller's own."""
    var own = dense_block_view(plan, state, MEMBER_BLOCK_SCALARS)
    var count = own.rows * own.cols
    if count < 6:
        raise Error("RuntimeError: mojolearn core C API: the batched forest's scalars block is short")
    var words = _F64P(unsafe_from_address=own.data)
    var scalars = List[Float64](capacity=count)
    for k in range(count):  # small-loop(the forest's scalars and metadata words)
        scalars.append(words[unsafe_offset=k])
    return scalars^


struct BagForestViews(Movable):
    """The blocks of a batched Bagging's forest, read once, from which one tree at a time is made a decision tree's
    fitted state (`tree_into`): the nodes offsets[u] .. offsets[u + 1] of colid / quesval / left_child (tree-local child
    numbers) and of the leaves, the tree's own feature importances and node counts when the forest holds them, and the
    forest's scalars for one tree. ONE BODY for estimators_ (ensemble/meta_admit_result.mojo `_batched_trees`) and
    THE WARM BAG's `_bag_trees_apart`. The views are the forest's words: it outlives this."""
    var scalars: List[Float64]
    var model: List[MemberMatrix]
    var tree_imp: MemberMatrix
    var node_counts: MemberMatrix
    var trees: Int
    var features: Int
    var outputs: Int

    def __init__(out self, src: MemberPlan, forest: Int) raises:
        self.scalars = _forest_scalars(src, forest)
        self.features = Int(self.scalars[0])
        self.trees = Int(self.scalars[1])
        self.outputs = Int(self.scalars[3])
        self.model = List[MemberMatrix](capacity=5)
        for i in range(5):  # small-loop(the five model arrays: offsets, colid, quesval, left_child, leaves)
            self.model.append(dense_block_view(src, forest, MEMBER_BLOCK_FAMILY + i))
        # a forest of a file written before they were kept holds none: its trees go without them
        self.tree_imp = MemberMatrix()
        self.node_counts = MemberMatrix()
        try:
            self.tree_imp = dense_block_view(src, forest, FM_BLOCK_TREE_IMPORTANCES)
        except:
            self.tree_imp = MemberMatrix()
        try:
            self.node_counts = dense_block_view(src, forest, FM_BLOCK_NODE_COUNTS)
        except:
            self.node_counts = MemberMatrix()
        if self.model[0].rows * self.model[0].cols != self.trees + 1:
            raise Error("RuntimeError: mojolearn core C API: the batched forest's offsets do not match its trees")
        if (self.tree_imp.data == 0 or self.tree_imp.rows != self.trees or self.tree_imp.cols != self.features
                or self.features < 1):
            self.tree_imp = MemberMatrix()
        if (self.node_counts.data == 0
                or self.node_counts.rows * self.node_counts.cols != self.model[1].rows * self.model[1].cols):
            self.node_counts = MemberMatrix()

    def tree_into(self, u: Int, plan: MemberPlan, state: Int, classes: Int) raises:
        """Tree `u` imported into the unfitted decision tree `state` of `plan`. One copy of its slice (the IMPORT's)."""
        var offsets = _I32P(unsafe_from_address=self.model[0].data)
        var lo = Int(offsets[unsafe_offset=u])
        var nodes = Int(offsets[unsafe_offset=u + 1]) - lo
        var own_scalars = self.scalars.copy()
        own_scalars[1] = 1.0
        own_scalars[2] = Float64(nodes)
        if Int(self.scalars[5]) >= 1 and len(own_scalars) > 6:
            own_scalars[6] = 1.0  # the RF metadata's tree count (ensemble/forest_member_run.mojo `_scalars`)
        var own_offsets: List[Int32] = [Int32(0), Int32(nodes)]
        var parts = List[MemberMatrix](capacity=8)
        parts.append(MemberMatrix(Int(own_offsets.unsafe_ptr()), 1, 2, MEMBER_I32))
        parts.append(MemberMatrix(self.model[1].data + 4 * lo, 1, nodes, MEMBER_I32))
        parts.append(MemberMatrix(self.model[2].data + 4 * lo, 1, nodes, MEMBER_F32))
        parts.append(MemberMatrix(self.model[3].data + 4 * lo, 1, nodes, MEMBER_I32))
        parts.append(MemberMatrix(self.model[4].data + 4 * lo * self.outputs, nodes, self.outputs, MEMBER_F32))
        var names: List[Int] = [MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_FAMILY + 1, MEMBER_BLOCK_FAMILY + 2,
                                MEMBER_BLOCK_FAMILY + 3, MEMBER_BLOCK_FAMILY + 4]
        if self.tree_imp.data != 0:
            # its row of the per-tree importances: the tree's feature_importances_ (after block 0, which clears them)
            parts.append(MemberMatrix(self.tree_imp.data + 4 * u * self.features, 1, self.features, MEMBER_F32))
            names.append(MEMBER_BLOCK_FEATURE_IMPORTANCES)
        if self.node_counts.data != 0:
            parts.append(MemberMatrix(self.node_counts.data + 4 * lo, 1, nodes, MEMBER_I32))
            names.append(FM_BLOCK_NODE_COUNTS)
        parts.append(MemberMatrix(Int(own_scalars.unsafe_ptr()), 1, len(own_scalars), MEMBER_F64))
        names.append(MEMBER_BLOCK_SCALARS)
        for b in range(len(parts)):  # small-loop(the tree's blocks: the model arrays, its importances, the scalars)
            var into = MemberCall(plan.route, state)
            into.block = names[b]
            into.flags = MEMBER_IMPORT_DONE if b == len(parts) - 1 else 0
            into.classes = classes
            into.x = parts[b]
            _ = member_call(plan.member, MEMBER_OP_IMPORT, into)
        _ = len(own_offsets)  # read by the IMPORT through `parts`: alive past it
        _ = len(own_scalars)


def _bag_forest_trees(plan: MemberPlan, state: Int) raises -> Int:
    """How many trees a batched Bagging's fitted forest holds. One question of the state."""
    return Int(_forest_scalars(plan, state)[1])


@always_inline
def _bag_asks_warm(slot: _SlotPtr) -> Bool:
    """This fit is of a fitted Bagging with warm_start=True. A few compares, once per fit of a meta-estimator."""
    return (_bag_kind(slot[].kind) and slot[].fitted and len(slot[].words) > META_BAG_WARM
            and slot[].words[META_BAG_WARM] != 0.0)


def _bag_swap(slot: _SlotPtr):
    """The state's fitted members and `bag_kept`'s change places: set aside before a warm fit, put back after a refused
    one. Lists swapped, never copied."""
    var kept = BagKept()
    swap(kept, slot[].bag_kept)
    swap(kept.states, slot[].states)
    swap(kept.plans, slot[].plans)
    swap(kept.masks, slot[].masks)
    swap(kept.unit_held, slot[].unit_held)
    swap(kept.unit_rows, slot[].unit_rows)
    swap(kept.unit_cols, slot[].unit_cols)
    swap(kept.unit_oob, slot[].unit_oob)
    swap(kept.oob_words, slot[].oob_words)
    swap(kept.loop_words, slot[].loop_words)
    swap(kept.weights, slot[].batch_weights)
    swap(kept.sample_rows, slot[].sample_rows)
    swap(kept.features, slot[].features)
    swap(kept.classes, slot[].classes)
    swap(kept.batched, slot[].batched)
    swap(kept.fraction, slot[].batch_fraction)
    swap(kept.bins, slot[].batch_bins)
    swap(kept.seed, slot[].batch_seed)
    kept.held = not kept.held
    swap(kept, slot[].bag_kept)


def _fit_bag_warm(slot: _SlotPtr, call: _CallPtr) raises:
    """A fit of a fitted Bagging with warm_start=True: the members set aside, the fit's own routes (its checks, its
    gathered rows, `_fit_bag`, which joins them), and, when it was refused, the bag as it was, as scikit-learn's
    estimators_ stay when its fit raises. The kept members first own what they read of the last fit's rows (THE LIFETIME
    RULE: a gathered block goes with the next fit); a member that owns its rows copies nothing."""
    for u in range(len(slot[].states)):  # driver-loop: over the kept members (one ownership question each)
        if slot[].states[u] != 0:
            member_own(slot[].plans[u], slot[].states[u])
    _bag_swap(slot)
    slot[].fitted = False
    try:
        _fit_routes[False](slot, call)
    except error:
        if slot[].bag_kept.held:
            _drop_states(slot)  # (what the refused fit made; the kept members are in `bag_kept`)
            _bag_swap(slot)
            slot[].bag_kept = BagKept()
            _nested_outputs(slot)
            _unit_views(slot)
            slot[].fitted = True
        raise error^


def meta_state_bag_handed(source: Int, state: Int) raises:
    """THE SWAP of a fit-time admission (model_selection/meta_admit_search.mojo `meta_renew_state`: a Bagging over a
    search is admitted again at each fit, in a new state): the fitted members of the Bagging state `source` with
    warm_start=True become the new state's, whose fit then finds them (`_bag_asks_warm`). A nested meta-estimator's plan
    is the new admission's from here (the old plan entry goes with `source`). A few compares for every other state; for
    this one the lists move and nothing is copied but what a member read of the last fit's rows."""
    var src = _SlotPtr(unsafe_from_address=_held(source))
    if not _bag_asks_warm(src):
        return
    for u in range(len(src[].states)):  # driver-loop: over the members (one ownership question each)
        if src[].states[u] != 0:
            member_own(src[].plans[u], src[].states[u])
    _bag_swap(src)
    src[].fitted = False
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    var kept = BagKept()
    swap(kept, src[].bag_kept)
    swap(kept, slot[].bag_kept)
    _bag_swap(slot)
    slot[].bag_kept = BagKept()
    for u in range(len(slot[].plans)):  # small-loop(the members' plans: a few words each)
        if slot[].plans[u].family == MEMBER_FAMILY_ENSEMBLE and len(slot[].base_plans) > 0:
            slot[].plans[u].params = slot[].base_plans[0].params.copy()
    _nested_outputs(slot)
    _unit_views(slot)
    slot[].fitted = True


def _bag_first(slot: _SlotPtr, members: Int, k: Int) raises -> Int:
    """How many members a warm fit keeps, after scikit-learn's refusal of a smaller n_estimators, in its words. A kept
    member is read on this fit's columns and at this fit's classes: X of another feature count and y of another class
    count are refused in words before anything is fitted (scikit-learn joins them and fails, or answers wrongly, at the
    prediction). `slot[].features` is this fit's already."""
    ref kept = slot[].bag_kept
    var held = _bag_forest_trees(kept.plans[0], kept.states[0]) if kept.batched else len(kept.states)
    if members < held:
        raise Error("ValueError: n_estimators=" + String(members) + " must be larger or equal to len(estimators_)="
                    + String(held) + " when warm_start==True")
    if (kept.features > 0 and kept.features != slot[].features) or kept.classes != k:
        raise Error("ValueError: " + _name(slot[].kind) + " warm_start=True: the fitted estimators read "
                    + String(kept.features) + " features and " + String(kept.classes) + " classes but this fit has "
                    + String(slot[].features) + " and " + String(k) + "; fit with warm_start=False to grow a new "
                    + "ensemble")
    return held


def _bag_draws_alike(slot: _SlotPtr, call: _CallPtr, k: Int, n_rows: Int, bootstrap: Bool, seed: Int) raises -> Bool:
    """Whether this fit's one forest draws its rows as the kept forest drew its own, so the two are one forest whose
    draws one seed, row count, max_samples and set of row weights replay (`_bag_samples_view`). Once per warm fit of a
    kept forest; the class weights' rows are formed only for a tree that has some."""
    var n = call[].x.rows
    var fraction = Float64(n_rows) / Float64(n) if bootstrap else 0.0
    ref kept = slot[].bag_kept
    if not kept.batched or kept.sample_rows != n or kept.fraction != fraction or (bootstrap and kept.seed != seed):
        return False
    if not bootstrap:
        return True
    var rows = List[Float32]()
    if k > 0 and _cw_mode(slot[].words, META_BAG_WORDS) != META_CW_NONE:
        _ = _tree_class_rows(slot[].words, META_BAG_WORDS, call[].y.data, n, k, rows, _cw_spec(slot))
    if len(rows) != len(kept.weights):
        return False
    for i in range(len(rows)):  # small-loop(the row weights of a class-weighted warm fit)
        if bitcast[DType.uint32](rows[i]) != bitcast[DType.uint32](kept.weights[i]):
            return False
    return True


def _bag_trees_apart(slot: _SlotPtr, trees: Int) raises:
    """The kept forest of THE BATCHED ROUTE as `trees` members of the bag's decision tree, for a warm fit whose new
    members are fitted one by one: each tree a state of its own (`BagForestViews.tree_into`), the rows it was grown on
    replayed (`_bag_samples_view`), every column read, every class held. Once per such fit; serial by nature: one import
    of a tree's arrays each."""
    var plan = slot[].base_plans[0].copy()
    plan.classes = slot[].bag_kept.classes
    var states = List[Int](capacity=trees)
    try:
        var views = BagForestViews(slot[].bag_kept.plans[0], slot[].bag_kept.states[0])
        for u in range(trees):  # driver-loop: over the kept trees (one import each)
            var made = member_new(plan)
            states.append(made.state)
            views.tree_into(u, plan, made.state, plan.classes)
    except error:
        for u in range(len(states)):  # driver-loop: over the trees made so far (each freed)
            _free_unit(plan, states[u])
        raise error^
    var rows = List[List[Int32]](capacity=trees)
    if slot[].bag_kept.sample_rows > 0 and slot[].bag_kept.fraction != 0.0:
        _bag_swap(slot)  # (the replay reads the state's own words)
        try:
            for u in range(trees):  # driver-loop: over the kept trees (their drawn rows)
                _bag_samples_view(slot, u)
                var drawn = List[Int32]()
                swap(drawn, slot[].row_iota)
                rows.append(drawn^)
        except error:
            _bag_swap(slot)
            for u in range(len(states)):  # driver-loop: over the trees made (each freed)
                _free_unit(plan, states[u])
            raise error^
        _bag_swap(slot)
    var forest = slot[].bag_kept.states[0]
    var forest_plan = slot[].bag_kept.plans[0].copy()
    slot[].bag_kept.states = states^
    slot[].bag_kept.plans = List[MemberPlan](length=trees, fill=plan)
    slot[].bag_kept.masks = List[Int](length=trees, fill=slot[].base_masks[0])
    slot[].bag_kept.unit_held = List[List[Int32]](length=trees, fill=List[Int32]())
    slot[].bag_kept.unit_cols = List[List[Int32]](length=trees, fill=List[Int32]())
    slot[].bag_kept.unit_rows = rows^
    slot[].bag_kept.batched = False
    _free_unit(forest_plan, forest)


def _every_row(mut rows: List[List[Int32]], units: Int, n: Int):
    """The drawn rows of `units` members written out for those that keep none (every one of `n` rows)."""
    while len(rows) < units:  # small-loop(the members of a bag that kept no list)
        rows.append(List[Int32]())
    for u in range(units):  # driver-loop: over the members
        if len(rows[u]) == 0:
            rows[u] = _first_codes(n)


def _bag_joined(slot: _SlotPtr, var states: List[Int], n: Int):
    """The kept members in front of the new ones `states`, whose plans, draws and classes are the slot's: member u of the
    bag is what a whole fit makes at that place. An every-row member keeps no row list, only the fit's row count, so the
    lists are written out when the two fits had different ones. Lists moved; once per warm fit."""
    var kept = BagKept()
    swap(kept, slot[].bag_kept)
    var fresh = len(states)
    var rows = n
    if kept.sample_rows != n:
        _every_row(kept.unit_rows, len(kept.states), kept.sample_rows)
        _every_row(slot[].unit_rows, fresh, n)
        rows = max(n, kept.sample_rows)
    while len(kept.unit_rows) < len(kept.states):  # small-loop(the kept members)
        kept.unit_rows.append(List[Int32]())
    kept.states.extend(states^)
    swap(kept.states, slot[].states)
    var plans = List[MemberPlan]()
    swap(plans, slot[].plans)
    kept.plans.extend(plans^)
    swap(kept.plans, slot[].plans)
    var masks = List[Int]()
    swap(masks, slot[].masks)
    kept.masks.extend(masks^)
    swap(kept.masks, slot[].masks)
    var held = List[List[Int32]]()
    swap(held, slot[].unit_held)
    kept.unit_held.extend(held^)
    swap(kept.unit_held, slot[].unit_held)
    var cols = List[List[Int32]]()
    swap(cols, slot[].unit_cols)
    kept.unit_cols.extend(cols^)
    swap(kept.unit_cols, slot[].unit_cols)
    var drawn = List[List[Int32]]()
    swap(drawn, slot[].unit_rows)
    kept.unit_rows.extend(drawn^)
    swap(kept.unit_rows, slot[].unit_rows)
    slot[].sample_rows = rows


def _bag_unchanged(slot: _SlotPtr) raises:
    """A warm fit with n_estimators unchanged: scikit-learn's UserWarning, no member fitted, the out-of-bag score gone
    (its `del self.oob_score_`)."""
    _bag_swap(slot)
    slot[].bag_kept = BagKept()
    slot[].oob_words = List[Float64]()
    slot[].unit_oob = List[List[Int32]]()
    var words = List[Float64]()
    member_notice_add(words, MEMBER_NOTICE_WARM_NO_TREES)
    slot[].notice_owner.append(0)
    slot[].notice_words.append(words^)
    _nested_outputs(slot)


def _fit_bag(slot: _SlotPtr, call: _CallPtr) raises:
    """`_bagging_fit_bags`' per-member route as ONE set: unit u's draws
    (`bag_draw_units`, streams 2u and 2u + 1) and seed `_sub_seed(seed,
    u)`, the door's order and words; then the out-of-bag outputs
    (oob_score)."""
    var classifier = slot[].kind == META_BAG_CLASSIFIER
    var k = call[].classes if classifier else 0
    if classifier and k < 2:
        raise Error("y has fewer than 2 classes")
    var n = call[].x.rows
    var d = call[].x.cols
    var x = call[].x.data
    var y = call[].y.data
    var weights = call[].weights.data if call[].weights.given() else 0
    var count = Int(slot[].words[META_BAG_COUNT])
    var seed = seed_of_word(slot[].words[META_BAG_SEED])
    var bootstrap = slot[].words[META_BAG_BOOTSTRAP] != 0.0
    # THE DRAW WEIGHTS (core/bag_draws.mojo): the caller's weights drive the
    # row draw only; a float max_samples of a weighted fit is a fraction of
    # their sum (scikit-learn 1.9.1 sklearn/ensemble/_bootstrap.py:49-59).
    var rows_every = slot[].words[META_BAG_ROWS_INT] == 2.0
    var rows_int = slot[].words[META_BAG_ROWS_INT] == 1.0
    var bw = BagWeights()
    var total = Float64(n)
    if weights != 0:
        bw = bag_weights(weights, n)
        total = bw.total
        if not bootstrap:
            # scikit-learn's UserWarning (_bagging.py:380-384), raised by the PACK
            var words = List[Float64]()
            member_notice_add(words, MEMBER_NOTICE_BAG_NO_BOOTSTRAP, 1.0 if classifier else 0.0)
            slot[].notice_owner.append(0)
            slot[].notice_words.append(words^)
    var n_rows = bag_rows_count(rows_every, rows_int, Int(slot[].words[META_BAG_ROWS]), slot[].words[META_BAG_ROWS],
                                n, total, bootstrap)
    var n_feat = _bag_count(slot[].words[META_BAG_COLS_INT] != 0.0, slot[].words[META_BAG_COLS], d, "max_features")
    var bootstrap_features = slot[].words[META_BAG_BOOTSTRAP_FEATURES] != 0.0
    var all_rows = n_rows == n and not bootstrap
    var all_cols = n_feat == d and not bootstrap_features
    # THE BATCHED ROUTE (`_bagging_batched_ok`, decided per fit as the door
    # decides it): no weights, every feature, and bootstrap or every row.
    var one_forest = (slot[].words[META_BAG_BATCHED] != 0.0 and weights == 0 and n_feat == d and not bootstrap_features
                      and (bootstrap or n_rows == n) and n_rows <= n)
    # THE WARM BAG (lane w1001): `first` members are kept, and members first .. n_estimators - 1 fitted below
    var first = 0
    if slot[].bag_kept.held:
        first = _bag_first(slot, count, k)
        if first == count:
            _bag_unchanged(slot)
            return
        one_forest = one_forest and _bag_draws_alike(slot, call, k, n_rows, bootstrap, seed)
        if slot[].bag_kept.batched and not one_forest:
            _bag_trees_apart(slot, first)
    if one_forest:
        if not classifier and len(slot[].bag_targets) == 4:
            # THE BATCHED ROUTE's one forest fits the whole y (its door checks it once; lane p3-e0b)
            _bag_target_check(slot, y, n, True, List[Int](), List[Int]())
        _fit_bag_batched(slot, call, k, n_rows, bootstrap, seed)
        return
    var members = count
    count -= first
    _expand(slot, count)
    slot[].unit_rows = List[List[Int32]](capacity=count)
    slot[].unit_cols = List[List[Int32]](capacity=count)
    var draw_at = List[Int](capacity=count)
    var draw_n = List[Int](capacity=count)
    # THE MEMBER SEEDS (lane w22-meta, THE GENERAL BAGGING ROUTE): a tree, forest or extra-trees base takes
    # `_sub_seed(seed, u)` in its seed slot; any other base whose schema has a random_state takes the words its
    # admission packed with that seed (`bag_params`, scikit-learn's `_set_random_states`); a base with no random_state
    # draws nothing and keeps its words. Once per member per fit (a word copy), before any member fit.
    var tree_base = _tree_plan_family(slot[].base_plans[0].family)
    var seeded = len(slot[].bag_params) == members
    if not tree_base and len(slot[].bag_params) > 0 and not seeded:
        raise Error("member ABI: a Bagging member's seeded words are " + String(len(slot[].bag_params))
                    + " lists for " + String(members) + " members")
    for u in range(count):  # driver-loop: over the member estimators (their draw words and seeds, the door's order)
        slot[].unit_rows.append(List[Int32](length=max(n_rows, 1), fill=Int32(0)) if not all_rows else List[Int32]())
        slot[].unit_cols.append(List[Int32](length=max(n_feat, 1), fill=Int32(0)) if not all_cols else List[Int32]())
        if tree_base:
            _seed_words(slot[].plans[u], _sub_seed(seed, first + u))
        elif seeded:
            slot[].plans[u].params = slot[].bag_params[first + u].copy()
    if len(slot[].seed_specs) > 0:
        # A NESTED META BASE WITH RandomStreams BELOW IT (core/seed_fit_words.mojo THE RULE; ensemble/meta_admit.mojo
        # `_seed_spec_add` meta_only): as scikit-learn's `_set_random_states` sets the random_state of every estimator
        # below a Bagging's member from the Bagging's own seed, member u is given, for stream p below, the u-th seed of
        # RandomStream(k_p), k_p = RandomStream(seed)'s p-th (`seed_derived`), by `_seed_unit` when `_add_drawn` adds
        # it: never a draw from the streams, the same for any worker count. An integer below a META base is kept (the
        # help says so). Once per fit; nothing for a Bagging with no stream below a META base (one length test).
        slot[].seed_source = SeedSource()
        for p in range(len(slot[].seed_streams)):  # small-loop(the streams below the base: one or two)
            slot[].seed_source.keys.append(seed_derived(Int64(seed), p))
            slot[].seed_source.counts.append(first)  # (the seeds the kept members took, lane w1001)
    var cols_at = List[Int](capacity=count)
    for u in range(count):  # driver-loop: over the member estimators (their draws' addresses, now final)
        draw_at.append(0 if all_rows else Int(slot[].unit_rows[u].unsafe_ptr()))
        draw_n.append(0 if all_rows else n_rows)
        cols_at.append(0 if all_cols else Int(slot[].unit_cols[u].unsafe_ptr()))
    # Every unit's draws on the host cores (core/bag_draws.mojo `bag_draw_units`; unit u: streams 2u and 2u + 1,
    # the door's law and order).
    bag_draw_units(draw_at, cols_at, first, bw, weights != 0, n, n_rows, bootstrap, d, n_feat, bootstrap_features,
                   seed)
    # THE MEMBER'S ROWS (lane w3f3-h, scikit-learn 1.9.1 _bagging.py:164-178):
    # a unit whose kind takes sample_weight (the units' kind-exact mask) reads
    # every row and the whole y, weighted by its draw's counts (`bag_counts_units`)
    # times the tree's class_weight rows over y (as the tree's own fit
    # multiplies them over the y it is given); every class is held. A unit
    # whose kind takes none reads its gathered draw, unweighted but for the
    # class_weight rows (gathered with it).
    var by_weight = (slot[].masks[0] & MEMBER_CAN_SAMPLE_WEIGHT) != 0 if count > 0 else True
    if not classifier and len(slot[].bag_targets) == 4:
        # a deviance criterion's target check (lane p3-e0b; a C admission's entry only: the Python door checks them)
        _bag_target_check(slot, y, n, by_weight or all_rows, draw_at, draw_n)
    var cw_rows = List[Float32]()
    var cw_at = 0
    if classifier and _cw_mode(slot[].words, META_BAG_WORDS) != META_CW_NONE:
        cw_at = _tree_class_rows(slot[].words, META_BAG_WORDS, y, n, k, cw_rows, _cw_spec(slot))
    var unit_w = List[List[Float32]](capacity=count)
    var unit_w_at = List[Int](length=max(count, 1), fill=cw_at)
    if by_weight and not all_rows:
        for u in range(count):  # driver-loop: over the member estimators (their count weights' words)
            unit_w.append(List[Float32](length=max(n, 1), fill=0.0))
        for u in range(count):  # driver-loop: over the member estimators (their weights' addresses, now final)
            unit_w_at[u] = Int(unit_w[u].unsafe_ptr())
        bag_counts_units(unit_w_at, draw_at, draw_n, n, cw_at)
    # lane w971: a frozen classifier that knows other class codes than this fit's (scikit-learn places its answers at the
    # codes its classes_ name: `_parallel_predict_proba`'s proba[:, estimator.classes_]); empty: every class held
    var known = List[Int32]()
    if len(slot[].frozen_read) > 0 and len(slot[].frozen_read[0]) > 0:
        _codes_covered(slot[].frozen_read[0][0], k)
        known = _class_values(slot[].frozen_read[0][0])
    var held = List[List[Int32]](capacity=count)
    var recoded = List[List[Int32]]()
    # A unit over the whole y holds every class, and a frozen classifier's fit reads no y (lane w971): no class to read.
    # A GATHERED CLASSIFIER DRAW may lack one (lane w975): scikit-learn 1.9.1 fits the unit on the codes the draw holds and
    # adds its answers at the codes its classes_ name (_bagging.py `_parallel_build_estimators`, `_parallel_predict_proba`).
    # So such a unit is fitted on its own classes, re-coded, as a stack's lacking fold is, and `unit_held` keeps them. The
    # one pass over each draw is the one the member set made to refuse it.
    var keeps = classifier and not by_weight and _unit_keeps_classes(slot[].base_plans[0])
    var gathered = classifier and not by_weight and not all_rows and not keeps
    if gathered:
        _held_and_codes(y, k, n, draw_at, draw_n, held, recoded)
    else:
        for _ in range(count):  # driver-loop: over the member estimators (the classes each holds)
            held.append(known.copy())
    var run = _set_of(slot, x, n, d, MEMBER_I32 if classifier else MEMBER_F32)
    run.skip_lacking = classifier and (by_weight or gathered or keeps)
    # a search's scorers are of the admission's classes: a unit that lacks one is told which it holds (`meta_held_tell`)
    var tells = gathered and held_form(slot[].base_plans[0])
    var whole = slot[].held_told[0] if len(slot[].held_told) > 2 else k
    for u in range(count):  # driver-loop: over the member estimators (admission, once each)
        if gathered and len(held[u]) > 0:
            _add_held(slot, run, u, held[u], Int(recoded[u].unsafe_ptr()), unit_w_at[u], draw_at[u], draw_n[u],
                      0 if all_cols else Int(slot[].unit_cols[u].unsafe_ptr()), 0 if all_cols else n_feat)
            if tells:
                meta_held_tell(run.plans[run.count() - 1], whole, -1, held[u])
            continue
        _add_drawn(slot, run, u, k if classifier else 0, y, unit_w_at[u], 0 if by_weight else draw_at[u],
                   0 if by_weight else draw_n[u], 0 if all_cols else Int(slot[].unit_cols[u].unsafe_ptr()),
                   0 if all_cols else n_feat)
    # `fit_loop_` (lane p3-e0b; the public door's bag loop record, bindings/trees_public_boost_door.mojo:729-858):
    # two host clock reads around the members' one set fit, the iterations the members it fitted. Measurement only
    var loop_start = fit_loop_start()
    member_set_fit(run)
    var loop = fit_loop_stop(loop_start, count)
    slot[].loop_words = [Float64(loop.iterations), loop.milliseconds()]
    slot[].states = List[Int](length=count, fill=0)
    _keep_states(slot, run, 0)
    var drawn = List[Bool](length=count, fill=not ((all_rows or by_weight) and all_cols))
    try:
        _own_drawn(slot, drawn)
    finally:
        member_set_run_release(run)
    _ = len(unit_w)  # the units' count weights are read through the fits and the ownership above
    _ = len(unit_w_at)
    _ = len(cw_rows)  # the class rows are read through the counts, the fits and the ownership above
    _ = len(recoded)  # the lacking draws' targets are read through the fits and the ownership above
    slot[].unit_held = held^
    slot[].classes = k
    slot[].sample_rows = n
    if first > 0:
        var states = List[Int]()
        swap(states, slot[].states)
        _bag_joined(slot, states^, n)
        for i in range(len(slot[].notice_owner)):  # small-loop(the new members' notices: their places in the bag)
            slot[].notice_owner[i] += first
    _nested_outputs(slot)
    if slot[].words[META_BAG_OOB] != 0.0:
        _bag_oob(slot, call, draw_at, draw_n, n_rows)
    _ = len(draw_at)
    # The row draws are KEPT (lane w22-meta): they are `estimators_samples_` (scikit-learn's in-bag rows of each
    # member), exported with the draws (META_BLOCK_DRAWS) and as META_BLOCK_BAG_SAMPLES + u. The lists are the ones
    # the fit drew into (no copy); an every-row unit keeps none and a read builds its item (`_bag_samples_view`).


def _slot_words_float(mut plan: MemberPlan, index: Int, value: Float64) raises:
    """Forest parameter slot `index` of a forest plan's words as the
    admission writes a Python float (bindings/forest_config_run.mojo
    `_slot_float`: both readings, the integer view truncated, no flag)."""
    var at = FM_HEAD + 3 * index
    if len(plan.params) < at + 3:
        raise Error("member ABI: a Bagging member's batched forest has no slot " + String(index))
    var whole = 0
    if not isnan(value) and value > -9.0e18 and value < 9.0e18:
        whole = Int(value)
    plan.params[at] = bitcast[DType.float64](Int64(whole))
    plan.params[at + 1] = value
    plan.params[at + 2] = 0.0


def _slot_words_int(mut plan: MemberPlan, index: Int, value: Int) raises:
    """Forest parameter slot `index` as an exact int (`_slot_int`)."""
    var at = FM_HEAD + 3 * index
    if len(plan.params) < at + 3:
        raise Error("member ABI: a Bagging member's batched forest has no slot " + String(index))
    plan.params[at] = bitcast[DType.float64](Int64(value))
    plan.params[at + 1] = Float64(value)
    plan.params[at + 2] = 0.0


def _forest_grown(slot: _SlotPtr, call: _CallPtr, var plan: MemberPlan, k: Int, weights: Int) raises:
    """THE BATCHED ROUTE of THE WARM BAG: the kept forest copied into a state of this fit's plan (its n_estimators the
    whole bag's) and fitted there with the forest's own warm start, which keeps its trees and grows the ones after them,
    tree u drawn and split as tree u of a whole fit (ensemble/forest_member_run.mojo THE WARM START). The kept forest is
    freed once the new one is whole, so a refused fit leaves it. Once per warm fit: one copy of the model's arrays."""
    _slot_words_int(plan, FM_RF_SLOT_WARM, 1)
    plan.classes = k
    var made = member_new(plan)  # (its class count and words, as a member set's unit)
    try:
        meta_fitted_copy_late(slot[].bag_kept.plans[0], slot[].bag_kept.states[0], plan, made.state)
        made.x = MemberMatrix(call[].x.data, call[].x.rows, call[].x.cols)
        made.y = MemberMatrix(call[].y.data, call[].y.rows, 1, MEMBER_I32 if k > 0 else MEMBER_F32)
        if weights != 0:
            made.weights = MemberMatrix(weights, call[].x.rows, 1)
        member_fit_own(plan, made)
        _ = member_call(plan.member, MEMBER_OP_FIT, made)
        member_step_notices(plan, made.state, 0, slot[].notice_owner, slot[].notice_words)
    except error:
        member_free(plan, made)
        raise error^
    _free_unit(slot[].bag_kept.plans[0], slot[].bag_kept.states[0])
    slot[].bag_kept = BagKept()
    slot[].plans = [plan^]
    slot[].states = List[Int](length=1, fill=made.state)


def _fit_bag_batched(slot: _SlotPtr, call: _CallPtr, k: Int, n_rows: Int, bootstrap: Bool, seed: Int) raises:
    """THE BATCHED ROUTE (`_bagging_fit_batched`, a measured winner kept as
    it is: TOMBSTONE MOJOLEARN_TREES_FAST_HR2_BAGGING_MEMBERS): the members
    as ONE forest fit, the forest the door builds from the decision-tree
    base (the entry's second plan, admitted by the boundary with those
    settings), its max_samples the fraction n_rows / n when bootstrap (the
    door's `_F(n_rows / n)`, written as the door's float) and, for a
    DecisionTreeRegressor base left at n_bins=None, its image's bin count
    (`_dt_tier_bins`, XF_DT_DEFAULT_BINS). One set of one member: X, y and
    the classes as given (no weights: the route takes none)."""
    var n = call[].x.rows
    var plan = slot[].base_plans[1].copy()
    var fraction = 0.0
    if bootstrap:
        fraction = Float64(n_rows) / Float64(n)
        _slot_words_float(plan, FOREST_RF_SLOT_MAX_SAMPLES, fraction)
    var bins = 0
    if slot[].words[META_BAG_IMAGE_BINS] != 0.0:
        bins = xf_dt_default_bins(entry_ref_gil_free(plan.route.entry))
        _slot_words_int(plan, FOREST_RF_SLOT_BINS, bins)
    # each member tree's own feature importances (lane w4-core-owed: estimators_' trees answer feature_importances_,
    # as scikit-learn's bagged trees do; ensemble/meta_admit_result.mojo `_batched_trees`): the forest's importance
    # body writes every tree's vector (one pass over the nodes per fit, trees x features words). (lane w1001: a grown
    # forest's vectors are the kept trees' own and its new trees', which its warm start joins)
    var grows = slot[].bag_kept.held
    if not grows:
        plan.fit_flags |= FM_FLAG_TREE_IMPORTANCE
    slot[].plans = [plan.copy()]
    slot[].masks = [slot[].base_masks[1]]
    # The tree's class_weight (lane mf-split4): the forest's row weights over
    # the codes, as the forest door computes them for its own fit (0: none).
    var cw_rows = List[Float32]()
    var cw = 0
    if k > 0:
        cw = _tree_class_rows(slot[].words, META_BAG_WORDS, call[].y.data, n, k, cw_rows, _cw_spec(slot))
    # `fit_loop_` (lane p3-e0b): THE BATCHED ROUTE's one forest fit, its trees the iterations (the Python door
    # copies the forest's own record, whose region starts after binning: this one brackets the whole forest fit;
    # RESULT p3-e0b doubt)
    var loop_start = fit_loop_start()
    if grows:
        _forest_grown(slot, call, plan^, k, cw)
    else:
        var run = _set_of(slot, call[].x.data, n, call[].x.cols, MEMBER_I32 if k > 0 else MEMBER_F32)
        _add(slot, run, 0, k, call[].y.data, cw, 0, 0)
        member_set_fit(run)
        slot[].states = List[Int](length=1, fill=0)
        _keep_states(slot, run, 0)
        member_set_run_release(run)
    var loop = fit_loop_stop(loop_start, Int(slot[].words[META_BAG_COUNT]))
    slot[].loop_words = [Float64(loop.iterations), loop.milliseconds()]
    _ = len(cw_rows)  # the fit (and a borrowing state, until its release above) read the rows through `cw`
    # THE BATCHED ROUTE's `estimators_samples_` (lane w24-audit): the forest drew its bootstrap rows by these weights
    # (its weighted arm); kept (swapped in, no copy) only then, so `_batched_samples` replays the same draws
    slot[].batch_weights = List[Float32]()
    if cw != 0 and bootstrap:
        swap(slot[].batch_weights, cw_rows)
    slot[].batched = True
    slot[].batch_fraction = fraction
    slot[].batch_bins = bins
    slot[].batch_seed = seed
    slot[].unit_held = [List[Int32]()]
    slot[].unit_cols = [List[Int32]()]
    slot[].unit_oob = [List[Int32]()]
    slot[].unit_rows = [List[Int32]()]  # lane w22-meta: the forest draws its trees' rows itself (none kept here)
    slot[].sample_rows = n
    slot[].classes = k
    _nested_outputs(slot)


def _predict_batched(slot: _SlotPtr, call: _CallPtr, operation: Int, rows: VoteRows, k: Int) raises:
    """THE BATCHED ROUTE's predictions (`_bagging_proba` / `bagging_predict`
    over `_batched`): the forest's float32 probabilities (or values) widened
    to float64, then the row argmax for a classifier's predict."""
    var n = rows.n
    var classifier = slot[].kind == META_BAG_CLASSIFIER
    var width = k if classifier else 1
    var f32 = List[Float32](length=max(n * width, 1), fill=0.0)
    var plan = slot[].plans[0].copy()
    var inner = member_call_staged(plan, slot[].states[0])  # its call-stage option words (lane nested-meta)
    inner.x = member_word_view(rows.x, n, rows.d)
    inner.dst = MemberMatrix(Int(f32.unsafe_ptr()), n, width)
    _ = member_call(plan.member, MEMBER_OP_PREDICT_PROBA if classifier else MEMBER_OP_PREDICT, inner)
    var wide = List[Float64]()
    var dst = call[].dst.data
    if classifier and operation == MEMBER_OP_PREDICT:
        wide = List[Float64](length=max(n * width, 1), fill=0.0)
        dst = Int(wide.unsafe_ptr())
    var p = _F64P(unsafe_from_address=dst)
    for i in range(n * width):  # small-loop(one widening pass of the forest's float32 output, as trees_cast)
        p[unsafe_offset=i] = f32[i].cast[DType.float64]()
    _ = len(f32)
    if classifier and operation == MEMBER_OP_PREDICT:
        _ = xt_argmax_rows(slot[].glue, dst, call[].dst.data, n, k)
    _ = len(wide)


def _bag_oob(slot: _SlotPtr, call: _CallPtr, draw_at: List[Int], draw_n: List[Int], n_rows: Int) raises:
    """`_set_oob_score`: each unit's output on the rows it never drew (its
    feature subset), summed with `bag_oob_run`; a classifier's
    `oob_decision_function_` and `oob_score_` (`bag_oob_classifier_finish`),
    a regressor's `oob_prediction_` and R2 (`bag_oob_r2_run`). Into
    `oob_words`, the score last. The out-of-bag rows of every unit are kept
    (PACK writes them, `_oob_rows`)."""
    var classifier = slot[].kind == META_BAG_CLASSIFIER
    var n = call[].x.rows
    var d = call[].x.cols
    var x = call[].x.data
    var y = call[].y.data
    var k = slot[].classes if classifier else 1
    var glue = slot[].glue
    var count = len(slot[].states)
    if classifier:
        for u in range(count):  # driver-loop: over the member estimators (their class counts, once per out-of-bag score)
            var known = len(slot[].unit_held[u])
            if known > 1 and known < k and not _bag_voter(slot, u):
                raise Error("ValueError: mojolearn: BaggingClassifier: oob_score=True adds each estimator's predict_proba "
                            + "columns to y's " + String(k) + " classes one for one, as scikit-learn does, and estimator "
                            + String(u) + " was fitted on rows of " + String(known) + " of them: draw more rows, or fit "
                            + "with oob_score=False")
    var every = List[Int32](length=max(d, 1), fill=Int32(0))
    for j in range(d):  # small-loop(the column numbers 0 .. d-1, once per fit)
        every[j] = Int32(j)
    slot[].unit_oob = List[List[Int32]](capacity=count)
    var blocks = List[List[Float32]](capacity=count)
    var xs = List[Int](capacity=count)
    var ns = List[Int](capacity=count)
    var ds = List[Int](capacity=count)
    var oobs = List[Int](capacity=count)
    var members = List[VoteMember](capacity=count)
    for u in range(count):  # driver-loop: over the member estimators (their out-of-bag rows and blocks)
        var unseen = List[Int32](length=max(n, 1), fill=Int32(0))
        # oob_score needs bootstrap=True (the UNPACK refuses it otherwise), so every unit drew its rows.
        var m = xt_unseen_rows(glue, draw_at[u], Int(unseen.unsafe_ptr()), draw_n[u], n) if draw_at[u] != 0 else 0
        var oob = List[Int32](length=m, fill=Int32(0))
        if m > 0:  # the list cut to the rows found
            unsafe_memcpy(dest=oob.unsafe_ptr(), src=unseen.unsafe_ptr(), count=m)
        var width = d if len(slot[].unit_cols[u]) == 0 else len(slot[].unit_cols[u])
        var block = List[Float32]()
        if m > 0:
            block = List[Float32](length=m * width, fill=0.0)
            if len(slot[].unit_cols[u]) == 0:
                gather_view_f32(glue, x, n, d, Span(oob), m, Span(every), width, block)
            else:
                gather_view_f32(glue, x, n, d, Span(oob), m, Span(slot[].unit_cols[u]), width, block)
        slot[].unit_oob.append(oob^)
        blocks.append(block^)
        ns.append(m)
        ds.append(width)
        if m == 0:
            members.append(VoteMember(0, 0, 0, 1.0))
            continue
        var operation = MEMBER_OP_PREDICT_PROBA if classifier else MEMBER_OP_PREDICT
        var member = _member_of(slot, u, slot[].states[u], operation, 1.0)
        if classifier and len(slot[].unit_held[u]) > 0:
            member.class_cols = Int(slot[].unit_held[u].unsafe_ptr())
        members.append(member)
    for u in range(count):  # driver-loop: over the member estimators (their blocks' addresses, now final)
        xs.append(Int(blocks[u].unsafe_ptr()))
        oobs.append(Int(slot[].unit_oob[u].unsafe_ptr()))
    # THE VOTE OF A MEMBER WITHOUT predict_proba (lane w22-meta): its one-hot votes on its out-of-bag rows, as
    # scikit-learn's `_oob_outputs` reads `_parallel_predict_proba` of each member
    var votes = List[List[Float32]]()
    for u in range(count):  # driver-loop: over the member estimators (the voters' one-hot blocks)
        if ns[u] > 0 and _bag_voter(slot, u):
            members[u] = _bag_votes(slot, u, VoteRows(xs[u], ns[u], ds[u]), k, votes)
        elif ns[u] > 0 and classifier and len(slot[].unit_held[u]) == 1:
            # one class drawn (lane w975): scikit-learn adds the member's one column, 1 in every row, to every class's
            votes.append(List[Float32](length=ns[u] * k, fill=Float32(1.0)))
            members[u] = VoteMember(Int(votes[len(votes) - 1].unsafe_ptr()), k, Int(slot[].iota.unsafe_ptr()), 1.0)
    var acc = List[Float64](length=max(n * k, 1), fill=0.0)
    var counts = List[Int32](length=max(n, 1), fill=Int32(0))
    var refused = bag_oob_run(glue, members, xs, ns, ds, oobs, n, k, classifier, Int(acc.unsafe_ptr()),
                              Int(counts.unsafe_ptr()), 0)
    if refused != VOTE_ALL_ANSWERED:
        vote_member_raise(members[refused], VoteRows(xs[refused], ns[refused], ds[refused]))
    _ = len(blocks)  # read through the RUN above
    _ = len(votes)  # the voters' blocks, read through the RUN above
    _ = len(every)
    if classifier:
        var pred = List[Int32](length=max(n, 1), fill=Int32(0))
        var hits = bag_oob_classifier_finish(glue, Int(acc.unsafe_ptr()), y, Int(pred.unsafe_ptr()), n, k)
        _ = len(pred)
        slot[].oob_words = List[Float64](capacity=n * k + 1)
        for i in range(n * k):  # small-loop(one copy of the out-of-bag decision function into the export view)
            slot[].oob_words.append(acc[i])
        slot[].oob_words.append(Float64(hits) / Float64(n))
    else:
        var pred = List[Float64](length=max(n, 1), fill=0.0)
        var r2 = bag_oob_r2_run(glue, Int(acc.unsafe_ptr()), Int(counts.unsafe_ptr()), y, Int(pred.unsafe_ptr()), n)
        if not r2.finite:
            raise Error("BaggingRegressor oob_score: a non-finite target or out-of-bag prediction, "
                        + "or a sum that overflows float64")
        var score = 1.0 - r2.ss_res / r2.ss_tot if r2.ss_tot > 0 else (1.0 if r2.ss_res == 0 else 0.0)
        slot[].oob_words = List[Float64](capacity=n + 1)
        for i in range(n):  # small-loop(one copy of the out-of-bag predictions into the export view)
            slot[].oob_words.append(pred[i])
        slot[].oob_words.append(score)
    _ = len(acc)
    _ = len(counts)


# ------------------------------------------------------------ THE ADABOOST KIND (lane mf-ada4)


def _ada_config(base: MemberPlan, words: List[Float64]) raises -> ForestConfig:
    """The base's forest configuration from its member plan's words, decoded
    as the forest member decodes them for its own fit (core/forest_member_run.mojo
    `_mint` / `_fit`: the slots' int and float readings and flags, the
    criterion word, the max_features form, the image bin flag, the ET rows
    fraction), with the regressor target check's codes the admission read
    (`META_ADA_TARGET` ..). The words are the configuration the door's
    `forest_config` gives the base's first validated member; the rounds
    differ only in the seed slot (`ada_fit_run`)."""
    return _forest_config_of(base, Int(words[META_ADA_TARGET]), Int(words[META_ADA_POISSON]),
                             Int(words[META_ADA_GAMMA]), Int(words[META_ADA_INVERSE_GAUSSIAN]))


def _forest_config_of(base: MemberPlan, target: Int, poisson: Int, gamma: Int, inverse_gaussian: Int) raises -> ForestConfig:
    """The base's forest configuration decoded from its plan's words (ONE body of an AdaBoost's rounds and a
    Bagging's target check, lane p3-e0b: was inline in `_ada_config`, unchanged) with the target check's codes."""
    var params = base.params.copy()
    if len(params) < FM_HEAD:
        raise Error("member ABI: an AdaBoost member's base has no forest parameter words")
    var slots = Int(params[FM_WORD_SLOTS])
    if len(params) != FM_HEAD + 3 * slots:
        raise Error("member ABI: an AdaBoost member's base words disagree with their slot count")
    var ints = List[Int](length=slots, fill=0)
    var floats = List[Float64](length=slots, fill=0.0)
    var bad = List[UInt8](length=slots, fill=UInt8(0))
    for k in range(slots):  # small-loop(slots): about twenty parameter slots, once per fit
        ints[k] = Int(bitcast[DType.int64](params[FM_HEAD + 3 * k]))
        floats[k] = params[FM_HEAD + 3 * k + 1]
        bad[k] = UInt8(1) if params[FM_HEAD + 3 * k + 2] != 0.0 else UInt8(0)
    var config = ForestConfig(params[1] != 0.0, ints^, floats^, bad^)
    config.criterion = Int(params[2])
    config.features.form = Int(params[3])
    config.features.count = Int(params[4])
    config.features.fraction = params[5]
    config.bins_image = params[6] != 0.0
    config.rows_fraction = params[7]
    config.target_code = target
    config.poisson = poisson
    config.gamma = gamma
    config.inverse_gaussian = inverse_gaussian
    return config^


def _bag_target_check(slot: _SlotPtr, y: Int, n: Int, whole: Bool, draw_at: List[Int], draw_n: List[Int]) raises:
    """A BaggingRegressor's deviance criterion (lane p3-e0b; `bag_targets` the C admission read): the forest door's
    `_target_check` of each member's targets before its fit (finite, the smallest and, for Poisson when that passed,
    the largest: xtrees/trees_ada_fit_run.mojo `_target_check`'s statistics, `forest_target_check`'s words). A member
    that reads every row (`whole`: its kind takes sample_weight and fits the whole y with its draw's counts, scikit-
    learn 1.9.1 _bagging.py:164-178) checks the whole y, the same check for every member: once. A member fitted on
    its gathered draw checks its drawn targets, gathered once per member (the forest door's member y). Before any
    member fit; nothing per row here but the gathers and the parallel extremes.
    Lane care-members: ONE gather buffer for every member (sized once to the largest draw; was a new list per member)
    and the whole y checked at most once (a member with no draw of its own reads the whole y: was re-scanned per such
    member). Same checks, same order, same refusal; serial over the members because the first member refused is the
    one reported (each step is parallel over the rows inside)."""
    var config = _forest_config_of(slot[].base_plans[0], slot[].bag_targets[0], slot[].bag_targets[1],
                                   slot[].bag_targets[2], slot[].bag_targets[3])
    var need = forest_target_need(config)
    if need == FOREST_TARGET_ANY:
        return
    var units = 1 if whole else len(draw_at)
    var widest = 1
    if not whole:
        for u in range(units):  # small-loop(the members' draw sizes, once per fit)
            if draw_at[u] != 0 and draw_n[u] > widest:
                widest = draw_n[u]
    var drawn = List[Float32](length=widest if not whole else 1, fill=0.0)
    var one = List[Int32](length=1, fill=Int32(0))
    var whole_checked = False
    for u in range(units):  # driver-loop: over the members whose targets differ (one when every member reads all rows)
        var at = y
        var rows = n
        if not whole and draw_at[u] != 0:
            rows = draw_n[u]
            gather_view_f32(slot[].glue, y, n, 1, draw_at[u], rows, Span(one), 1, drawn)
            at = Int(drawn.unsafe_ptr())
        elif whole_checked:
            continue  # the whole y passed its check already: the same check, the same answer
        else:
            whole_checked = True
        var finite = host_all_finite_f32(_F32P(unsafe_from_address=at), rows)
        var lowest = 0.0
        var highest = 1.0
        if finite and rows > 0:
            lowest = ada_target_extreme(at, rows, False)
            if need == FOREST_TARGET_POISSON and not lowest < 0.0:
                highest = ada_target_extreme(at, rows, True)
        forest_target_check(config, finite, lowest, highest)
        _ = len(drawn)
    _ = len(one)


def _ada_import_round(base: MemberPlan, forest: EntryRef, handle: Int, d: Int, k: Int) raises -> Int:
    """One kept session round as a NEW state of the base's tree member: its
    export copied out of the image (the five arrays the door's PACK
    `forest_export_handle` copies, XF_EXPORT_INTO), imported block by block
    (core/forest_member_run.mojo IMPORT 0 .. 4, then the scalars [features,
    trees, nodes, outputs, classes, meta count, meta words] with
    MEMBER_IMPORT_DONE: the words its own fit keeps). The handle is NOT
    released here (the caller releases it on every path)."""
    var sizes = xf_export_sizes(forest, handle)
    var counts = forest_export_counts(sizes)
    var offsets = List[Int32](length=max(counts[0], 1), fill=Int32(0))
    var colid = List[Int32](length=max(counts[1], 1), fill=Int32(0))
    var quesval = List[Float32](length=max(counts[2], 1), fill=0.0)
    var left = List[Int32](length=max(counts[3], 1), fill=Int32(0))
    var leaves = List[Float32](length=max(counts[4], 1), fill=0.0)
    # THE NODE COUNTS (ensemble/forest_member_flags.mojo): the round's per-node covers, the export's sixth array,
    # imported with the model so the round's tree answers TreeExplainer without data. A REGRESSOR's round (k 0) fits
    # its drawn rows unweighted (xtrees/trees_ada_fit_run.mojo; scikit-learn's AdaBoostRegressor fits the drawn rows
    # without weights too): its training row counts. A classifier round fits with the round's sample weights: the
    # image's export writes each node's summed weights in the fit's weight units (as a weighted forest fit,
    # ensemble/forest_member_run.mojo `_store_export`; was not asked for, and the round's tree kept none).
    var node_counts = List[Int32](length=max(counts[1], 1), fill=Int32(0))
    # (lane w520-s4a) THE SPLIT GAINS, the export's seventh array: the round's feature_importances_ folded from them and
    # imported with the round, so AdaBoost's feature_importances_ (`_ada_importances`) reads each round's own
    var gains = List[UInt64](length=max(counts[1], 1), fill=UInt64(0))
    var dst: List[Int] = [Int(offsets.unsafe_ptr()), Int(colid.unsafe_ptr()), Int(quesval.unsafe_ptr()),
                          Int(left.unsafe_ptr()), Int(leaves.unsafe_ptr()), Int(node_counts.unsafe_ptr()),
                          Int(gains.unsafe_ptr())]
    xf_export_into(forest, sizes, dst)
    var scalars = List[Float64](capacity=6 + len(sizes.meta))
    scalars.append(Float64(d))
    scalars.append(Float64(sizes.trees))
    scalars.append(Float64(sizes.nodes))
    scalars.append(Float64(sizes.outputs))
    scalars.append(Float64(k))
    scalars.append(Float64(len(sizes.meta)))
    for i in range(len(sizes.meta)):  # small-loop(meta): at most XF_META_MAX export metadata words
        scalars.append(Float64(sizes.meta[i]))
    var call = member_new(base)
    try:
        for i in range(5):  # small-loop(the five model arrays of one round)
            call.block = MEMBER_BLOCK_FAMILY + i
            call.flags = 0
            var dtype = MEMBER_F32 if i == 2 or i == 4 else MEMBER_I32
            call.x = MemberMatrix(dst[i], 1, counts[i], dtype)
            _ = member_call(base.member, MEMBER_OP_IMPORT, call)
        call.block = FM_BLOCK_NODE_COUNTS
        call.flags = 0
        call.x = MemberMatrix(dst[5], 1, counts[1], MEMBER_I32)
        _ = member_call(base.member, MEMBER_OP_IMPORT, call)
        # (lane w520-s4a) the round's own feature_importances_, folded once from its split gains (one pass over its
        # nodes, at the import) and imported with it
        var round_trees = List[Float32]()  # (lane w610a) not asked for: a round's one tree's vector is its own
        var round_imp = forest_importances_from_gains(offsets, left, colid, node_counts, gains, sizes.trees, d,
                                                      round_trees, False)
        call.block = MEMBER_BLOCK_FEATURE_IMPORTANCES
        call.flags = 0
        call.x = MemberMatrix(Int(round_imp.unsafe_ptr()), 1, len(round_imp), MEMBER_F32)
        _ = member_call(base.member, MEMBER_OP_IMPORT, call)
        _ = len(round_imp)
        call.block = MEMBER_BLOCK_SCALARS
        call.flags = MEMBER_IMPORT_DONE
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        _ = member_call(base.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(base, call)
        raise error^
    _ = len(node_counts)
    _ = len(gains)  # (lane w520-s4a) read through its address by the export above
    _ = len(dst)  # the export and the imports above read the five arrays through these addresses
    _ = len(offsets)
    _ = len(colid)
    _ = len(quesval)
    _ = len(left)
    _ = len(leaves)
    _ = len(scalars)
    return call.state


def _stage_whole(base: MemberPlan, x: Int, n: Int, d: Int) raises -> Bool:
    """Stage X (n x d float32 host rows) once in the forest image of a tree,
    forest or extra-trees base on a device route (`xf_stage_input`, the
    door's `trees_stage_native` / `_staged_input`). True: the caller unstages
    (`xf_unstage_input`), also on an error. A host route, another family or
    an image that cannot stage answers False."""
    if n < 1 or d < 1 or base.route.device == DEVICE_CPU:
        return False
    if (base.family != MEMBER_FAMILY_TREE and base.family != MEMBER_FAMILY_FOREST
            and base.family != MEMBER_FAMILY_EXTRA_TREES):
        return False
    return xf_stage_input(entry_ref_gil_free(base.route.entry), x, n, d)


def _fit_ada(slot: _SlotPtr, call: _CallPtr) raises:
    """`ada_fit` as the kind's fit (module note, THE ADABOOST KIND): the
    door's UNPACK minus Python (the configuration and route words the
    admission read; the uniform starting weights 1 / n of sample_weight=None,
    `_normalized_weights`; the classifier's column-major X, `_colmajor`; the
    data session opened on the base's forest entry as `_member_session`
    opens it, OWNED by the state until it is closed below or by FREE), then
    `ada_fit_run`, the door's RUN, whole. The kept rounds become the state's
    units in round order: a session round's export imported into a new state
    of the base's tree member (`_ada_import_round`, its handle released), a
    member round's state kept as it is. The rounds' fit notices go to the
    PACK (nested member 0)."""
    var classifier = slot[].kind == META_ADA_CLASSIFIER
    var n = call[].x.rows
    var d = call[].x.cols
    var x = call[].x.data
    var y = call[].y.data
    var k = call[].classes if classifier else 0
    if classifier and k < 2:
        raise Error("y has fewer than 2 classes")
    if n < 1:
        raise Error("ValueError: Found array with 0 sample(s) (shape=(0, " + String(d) + ")) while a minimum of 1 "
                    + "is required.")
    var words = slot[].words.copy()
    var base = slot[].base_plans[0].copy()
    base.classes = k
    var native = words[META_ADA_NATIVE] != 0.0
    var glue = slot[].glue
    # sample_weight=None: 1 / n per row (`_normalized_weights`, the fill of `_class_major([1 / n])`).
    var weights = List[Float64](length=n, fill=1.0 / Float64(n))
    if call[].weights.given():
        # THE CALLER'S SAMPLE WEIGHTS (lane mf-split4b): the door's
        # `_normalized_weights` over them, whole: its weights are the float32
        # words `admit_weights` made (the member's `weights` are those words),
        # summed exactly and divided into float64 by `x_trees_exact_sum`, the
        # refusals from its flag words (`boost_weight_flags_check`).
        var normalized = List[Float64](length=n + 1, fill=0.0)
        var flags = List[Int32](length=8, fill=Int32(0))
        _ = xt_exact_sum(glue, call[].weights.data, Int(normalized.unsafe_ptr()), Int(flags.unsafe_ptr()), n, 1)
        boost_weight_flags_check(flags[0] != 0 or flags[1] != 0 or flags[2] != 0 or flags[3] != 0, flags[4] != 0)
        for i in range(n):  # small-loop(one copy of the n normalized weights past the sum word, once per fit)
            weights[i] = normalized[i + 1]
    var forest = entry_ref_unresolved()
    var caps = 0
    # the base's forest configuration BEFORE anything is held (audit-p3-e0b: it raised after the column-major X and
    # the session below were made, which then stayed held until the next fit or FREE); it raises only on malformed
    # plan words, so no refusal order a caller sees moves
    var config = _ada_config(base, words)
    _ada_close_session(slot)
    if native:
        forest = entry_ref_gil_free(base.route.entry)
        caps = xf_caps(forest)
        if classifier:
            # `_colmajor`: the transpose the session uploads and the fit without a session reads.
            slot[].ada_xcm = List[Float32](length=n * d, fill=0.0)
            _ = xt_transpose_f32(glue, x, Int(slot[].ada_xcm.unsafe_ptr()), n, d)
        if (caps & XF_CAP_SESSION) != 0:
            var source = Int(slot[].ada_xcm.unsafe_ptr()) if classifier else x
            var share = words[META_ADA_SHARE] != 0.0
            slot[].ada_forest = forest
            try:
                slot[].ada_session = xf_session_open(forest, source, n, d, not classifier, share)
            except error:
                _ada_close_session(slot)  # the column-major X made above (audit-p3-e0b: freed on every path)
                if TREES_NONFINITE in String(error):
                    raise Error(TREES_NONFINITE)
                raise error^
    var plan = AdaFitPlan(classifier, n, d, k, Int(words[META_ADA_COUNT]), words[META_ADA_RATE],
                          seed_of_word(words[META_ADA_SEED]), config^, glue, forest, caps, slot[].ada_session)
    plan.x = x
    plan.weights = Int(weights.unsafe_ptr())
    if classifier:
        plan.codes = y
    else:
        plan.loss = Int(words[META_ADA_LOSS])
        plan.y = y
    var staged = False
    if native:
        plan.device_rounds = slot[].ada_session > 0 and (caps & XF_CAP_ADA) != 0
        plan.fast = base.params[8] != 0.0
        plan.groves = base.params[9] != 0.0
        plan.squared = Int(words[META_ADA_SQUARED])
        plan.xcm = Int(slot[].ada_xcm.unsafe_ptr())
    else:
        plan.member_route = True
        plan.member_plan = base.copy()
        # THE ROUNDS' COLUMN-MAJOR X, ONCE PER FIT (lane p3-e1b SHARED NEED 5, applied by lane p3-e0b): every
        # classifier round fits this X weighted, and an RF-layout member (params[1] 0: Tree, Forest) copies a weighted
        # X column-major on EVERY fit (core/forest_member_run.mojo `_fit`, `_column_major`). Made once here and handed
        # with MEMBER_X_F_ORDER, which takes the same column-major entry on the same bytes (`xt_transpose_f32` writes
        # what `_column_major` writes): no value change. A thin X needs no copy on either path; the ET layout (an
        # extra-trees base, a random-splitter tree: params[1] != 0) reads rows. Dropped with the session's source by
        # `_ada_close_session` (below on every path, FREE, the next fit).
        if classifier and base.params[1] == 0.0 and n > 1 and d > 1:
            slot[].ada_xcm = List[Float32](length=n * d, fill=0.0)
            _ = xt_transpose_f32(glue, x, Int(slot[].ada_xcm.unsafe_ptr()), n, d)
            plan.xcm = Int(slot[].ada_xcm.unsafe_ptr())
        # A random-splitter tree's rounds fit its inner extra-trees forest and
        # step as the tree they are (the door's `kind.startswith("dt_")`).
        plan.tree_base = 1 if base.family == MEMBER_FAMILY_TREE or words[META_ADA_DT_RANDOM] != 0.0 else 0
        if not classifier:
            plan.target_need = forest_target_need(plan.config)
        # Every round's member predicts the same training X: staged once in
        # the members' image (the door's `trees_stage_native`, m > 1).
        if plan.rounds > 1:
            try:
                staged = _stage_whole(base, x, n, d)
            except error:
                _ada_close_session(slot)  # the rounds' column-major X made above (audit-p3-e0b: every path)
                raise error^
    # The base's class_weight (lane mf-split4): its row weights over the
    # codes, as the door's `trees_class_rows_only` (0: every weight 1, no
    # rows), multiplied into each host round's weights by the x_trees
    # image's label-weights kernel (the door's driver; a device round reads
    # the rows itself).
    var cw_rows = List[Float32]()
    if classifier:
        var cw = 0
        try:
            cw = _tree_class_rows(words, META_ADA_WORDS, y, n, k, cw_rows, _cw_spec(slot))
        except error:
            if staged:
                xf_unstage_input(entry_ref_gil_free(base.route.entry))
            _ada_close_session(slot)
            raise error^
        if cw != 0:
            plan.class_rows = cw
            if not plan.device_rounds:
                plan.multiply = LabelWeightsDriver(label_weights_native_v1)
    var result = AdaFitResult()
    try:
        # lane untangle3: the RUN once per fit through its seam (xtrees/seam_ada_fit.mojo; the single library inlines
        # `result = ada_fit_run(plan)`), the plan and the result by address
        seam_ada_fit_run(Int(Pointer(to=plan)), Int(Pointer(to=result)))
        _ = plan.n  # the run read and rescaled the plan through its address
    except error:
        if staged:
            xf_unstage_input(entry_ref_gil_free(base.route.entry))
        # a refused or failed run drops the session and the column-major X too (audit p3-e1b 5', applied by lane
        # p3-e0b: they stayed held until the next fit or FREE)
        _ada_close_session(slot)
        raise error^
    if staged:
        xf_unstage_input(entry_ref_gil_free(base.route.entry))
    # `fit_loop_` (lane p3-e0b): the rounds' loop record `ada_fit_run` measured (the public door's `_ada_loop_store`,
    # bindings/trees_public_boost_door.mojo:1446-1450); none recorded leaves the attribute absent
    if result.loop.recorded:
        slot[].loop_words = [Float64(result.loop.iterations), result.loop.milliseconds()]
    _ = len(weights)  # RUN rescaled the weights in place through their address
    _ = len(cw_rows)  # RUN read the class rows through `plan.class_rows`
    var states = List[Int]()
    try:
        if result.members:
            states = result.handles.copy()
            result.handles = List[Int]()
        else:
            var j = 0
            try:
                while j < len(result.handles):  # driver-loop: over the kept boosting rounds (one import each)
                    var handle = result.handles[j]
                    result.handles[j] = 0
                    try:
                        states.append(_ada_import_round(base, forest, handle, d, k))
                    except error:
                        try:
                            xf_export_release(forest, handle)
                        except:
                            pass
                        raise error^
                    xf_export_release(forest, handle)
                    j += 1
            except error:
                var rest = List[Int]()
                for i in range(j + 1, len(result.handles)):  # small-loop(the kept rounds not imported, error path only)
                    rest.append(result.handles[i])
                ada_release_handles(forest, rest)
                raise error^
    except error:
        ada_release_members(base, states)
        if result.members:
            ada_release_members(base, result.handles)
        _ada_close_session(slot)
        raise error^
    # The rounds are states now: the session and its source go (the door
    # closes it when its fit returns).
    _ada_close_session(slot)
    _expand(slot, len(states))
    for u in range(len(states)):  # driver-loop: over the kept rounds (their class count)
        slot[].plans[u].classes = k
    slot[].states = states^
    slot[].ada_alphas = result.alphas.copy()
    slot[].ada_errors = result.errors.copy()
    if len(result.notices) > 0:
        slot[].notice_owner = [0]
        slot[].notice_words = [result.notices.copy()]
    slot[].classes = k


def _ada_round_outputs(slot: _SlotPtr, rows: VoteRows, classifier: Bool, dsts: List[Int]) raises:
    """Every kept round's own predict of `rows` (int32 codes or float32
    values at `dsts[u]`), the members the door's predict asks one by one: on
    the host column one task per round across the host cores (independent
    states; each forest member's walk splits its rows again), on a device
    route one after the other (each launch fills the device). A round that
    refuses raises its own words."""
    var m = len(slot[].states)
    var host = len(slot[].base_plans) > 0 and slot[].base_plans[0].route.device == DEVICE_CPU
    var dtype = MEMBER_I32 if classifier else MEMBER_F32
    if host and m > 1:
        var failed = List[UInt8](length=m, fill=UInt8(0))
        var failed_at = Int(failed.unsafe_ptr())
        var dst_at = Int(dsts.unsafe_ptr())
        var x = rows.x
        var n = rows.n
        var d = rows.d

        def task(u: Int) {imm slot, imm failed_at, imm dst_at, imm x, imm n, imm d, imm dtype}:
            var flags = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=failed_at)
            try:
                var inner = member_call_staged(slot[].plans[u], slot[].states[u])  # its call words (nested-meta)
                inner.x = MemberMatrix(x, n, d, MEMBER_F32)
                inner.dst = MemberMatrix(MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=dst_at)[unsafe_offset=u], n, 1,
                                         dtype)
                _ = member_call(slot[].plans[u].member, MEMBER_OP_PREDICT, inner)
            except:
                flags[unsafe_offset=u] = UInt8(1)

        host_parallelize(task, m, m * member_answer_work(slot[].base_plans[0].family, slot[].base_plans[0].params, n, d,
                                                      slot[].classes))
        for u in range(m):  # driver-loop: over the kept rounds (the first refusal, raised in its words)
            if failed[u] != UInt8(0):
                var again = member_call_staged(slot[].plans[u], slot[].states[u])
                again.x = MemberMatrix(rows.x, rows.n, rows.d, MEMBER_F32)
                again.dst = MemberMatrix(dsts[u], rows.n, 1, dtype)
                _ = member_call(slot[].plans[u].member, MEMBER_OP_PREDICT, again)
                raise Error("RuntimeError: mojolearn: an AdaBoost member's round refused its predict")
        _ = len(failed)
        return
    for u in range(m):  # driver-loop: over the kept rounds (one member predict each, the door's order)
        var inner = member_call_staged(slot[].plans[u], slot[].states[u])  # its call words (lane nested-meta)
        inner.x = member_word_view(rows.x, rows.n, rows.d)
        inner.dst = MemberMatrix(dsts[u], rows.n, 1, dtype)
        _ = member_call(slot[].plans[u].member, MEMBER_OP_PREDICT, inner)


def _predict_ada(slot: _SlotPtr, call: _CallPtr, operation: Int) raises:
    """AdaBoost's public predicts over the kept rounds (`_ada_classify` /
    `ada_predict`): each round's member predict of X (X staged ONCE in the
    base's image on a device route when two or more rounds read it, the
    door's `trees_stage_members`), then `ada_classifier_run` (ADA_CODES:
    predict, ADA_PROBA: predict_proba, ADA_DECISION: decision_function) or
    `ada_regressor_run` (the weighted median, float32), the door's RUNs."""
    var name = _name(slot[].kind)
    var classifier = slot[].kind == META_ADA_CLASSIFIER
    var rows = _rows(slot, call, name)
    var n = rows.n
    var d = rows.d
    var k = slot[].classes
    var glue = slot[].glue
    if classifier:
        if operation == MEMBER_OP_PREDICT:
            _codes_dst(call, n, name)
        elif operation == MEMBER_OP_PREDICT_PROBA:
            _proba_dst(call, n, k, name)
        elif operation == MEMBER_OP_DECISION:
            if not call[].dst.dense_host(MEMBER_F64) or call[].dst.rows != n or call[].dst.cols != (
                    1 if k == 2 else k):
                raise Error("TypeError: an AdaBoostClassifier member writes decision_function as dense host "
                            + "float64 rows (one column for two classes)")
        else:
            member_unsupported(name, operation)
    elif operation == MEMBER_OP_PREDICT:
        if not call[].dst.dense_host(MEMBER_F32) or call[].dst.rows != n:
            raise Error("TypeError: an AdaBoostRegressor member writes predict as one dense host float32 column")
    else:
        member_unsupported(name, operation)
    var m = len(slot[].states)
    var codes = List[List[Int32]](capacity=m)
    var values = List[List[Float32]](capacity=m)
    var dsts = List[Int](capacity=m)
    for _ in range(m):  # driver-loop: over the kept rounds (their output blocks)
        if classifier:
            codes.append(List[Int32](length=max(n, 1), fill=Int32(0)))
        else:
            values.append(List[Float32](length=max(n, 1), fill=0.0))
    for u in range(m):  # driver-loop: over the kept rounds (their blocks' addresses, now final)
        dsts.append(Int(codes[u].unsafe_ptr()) if classifier else Int(values[u].unsafe_ptr()))
    var staged = False
    if m > 1 and len(slot[].base_plans) > 0:
        staged = _stage_whole(slot[].base_plans[0], rows.x, n, d)
    try:
        _ada_round_outputs(slot, rows, classifier, dsts)
    finally:
        if staged:
            xf_unstage_input(entry_ref_gil_free(slot[].base_plans[0].route.entry))
    if classifier:
        var scratch = List[Float64]()
        var acc = call[].dst.data
        var finish = ADA_CODES
        if operation == MEMBER_OP_PREDICT_PROBA:
            finish = ADA_PROBA
        elif operation == MEMBER_OP_DECISION:
            finish = ADA_DECISION
        if finish == ADA_CODES or k == 2:
            # the n x k decision block the finish reads (zero, as the door's)
            scratch = List[Float64](length=max(n * k, 1), fill=0.0)
            acc = Int(scratch.unsafe_ptr())
        else:
            _zero_dst(call, n * k)
        ada_classifier_run(glue, dsts, slot[].ada_alphas, n, k, acc, finish, call[].dst.data)
        _ = len(scratch)
    else:
        ada_regressor_run(glue, dsts, slot[].ada_alphas, n, call[].dst.data)
    _ = len(codes)  # the RUNs above read the round blocks through `dsts`
    _ = len(values)


def _ada_staged_width(slot: _SlotPtr, which: Int) -> Int:
    """The columns one stage of AdaBoost's staged query `which` writes: the class count for staged_predict_proba, 1
    (two classes) or the class count for staged_decision_function, 1 for staged_predict."""
    var k = slot[].classes
    if which == META_QUERY_ADA_STAGED_PROBA:
        return k
    if which == META_QUERY_ADA_STAGED_DECISION:
        return 1 if k == 2 else k
    return 1


def _staged_ada(slot: _SlotPtr, call: _CallPtr, which: Int) raises:
    """AdaBoost's staged_predict / staged_predict_proba / staged_decision_function (lane w520-s4, META_QUERY_ADA_STAGED*):
    every kept round's own predict of X once (`_ada_round_outputs`, as `_predict_ada`), then for each stage s the
    finish `_predict_ada` runs over the first s rounds and their weights (`ada_classifier_run` / `ada_regressor_run`,
    the same RUNs, so the last stage is predict's own answer), written as columns [(s - 1) width, s width) of the
    caller's rows x (rounds x width) buffer: int32 class codes, float64 probabilities or scores, or the regressor's
    float32 weighted median. The rounds' predicts are paid once; the finishes cost rounds (rounds + 1) / 2 votes over
    the rows, paid only by the staged methods' callers."""
    _fitted(slot)
    var name = _name(slot[].kind)
    var classifier = slot[].kind == META_ADA_CLASSIFIER
    if not classifier and which != META_QUERY_ADA_STAGED:
        member_unsupported(name, MEMBER_OP_PREDICT_PROBA if which == META_QUERY_ADA_STAGED_PROBA else MEMBER_OP_DECISION)
    var rows = _rows(slot, call, name)
    var n = rows.n
    var d = rows.d
    var k = slot[].classes
    var glue = slot[].glue
    var m = len(slot[].states)
    var width = _ada_staged_width(slot, which)
    var codes_out = classifier and which == META_QUERY_ADA_STAGED
    var out_dtype = MEMBER_I32 if codes_out else (MEMBER_F64 if classifier else MEMBER_F32)
    var item = 8 if out_dtype == MEMBER_F64 else 4
    if not call[].dst.dense_host(out_dtype) or call[].dst.rows != n or call[].dst.cols != m * width:
        raise Error("TypeError: an " + name + " member writes a staged answer as dense host rows of " + String(m)
                    + " stages x " + String(width) + " columns")
    if n == 0 or m == 0:
        return
    var codes = List[List[Int32]](capacity=m)
    var values = List[List[Float32]](capacity=m)
    var dsts = List[Int](capacity=m)
    for _ in range(m):  # driver-loop: over the kept rounds (their output blocks)
        if classifier:
            codes.append(List[Int32](length=n, fill=Int32(0)))
        else:
            values.append(List[Float32](length=n, fill=0.0))
    for u in range(m):  # driver-loop: over the kept rounds (their blocks' addresses, now final)
        dsts.append(Int(codes[u].unsafe_ptr()) if classifier else Int(values[u].unsafe_ptr()))
    var staged = False
    if m > 1 and len(slot[].base_plans) > 0:
        staged = _stage_whole(slot[].base_plans[0], rows.x, n, d)
    try:
        _ada_round_outputs(slot, rows, classifier, dsts)
    finally:
        if staged:
            xf_unstage_input(entry_ref_gil_free(slot[].base_plans[0].route.entry))
    var finish = ADA_CODES
    if which == META_QUERY_ADA_STAGED_PROBA:
        finish = ADA_PROBA
    elif which == META_QUERY_ADA_STAGED_DECISION:
        finish = ADA_DECISION
    var stage = List[UInt64](length=n * max(k, 1), fill=UInt64(0))  # one stage's answer (8-byte words hold any of the three)
    var scratch = List[Float64](length=n * max(k, 1), fill=0.0)
    var tasks = host_predict_task_count_work(n, n * width)
    var chunk = host_predict_chunk(n, tasks)
    var dst_at = call[].dst.data
    var stage_at = Int(stage.unsafe_ptr())
    var row_bytes = m * width * item
    for s in range(1, m + 1):  # driver-loop: over the kept rounds (stage s reads the first s)
        var sub = List[Int](capacity=s)
        var weights = List[Float64](capacity=s)
        for u in range(s):  # small-loop(the stage's rounds)
            sub.append(dsts[u])
            weights.append(slot[].ada_alphas[u])
        if classifier:
            # zeroed every stage: the finish adds each round's vote into the decision block (`_predict_ada`'s rule:
            # its own scratch for the codes or two classes, else the answer itself)
            unsafe_memset_zero(MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=stage_at), len(stage))
            var acc = stage_at
            if finish == ADA_CODES or k == 2:
                unsafe_memset_zero(_F64P(unsafe_from_address=Int(scratch.unsafe_ptr())), len(scratch))
                acc = Int(scratch.unsafe_ptr())
            ada_classifier_run(glue, sub, weights, n, k, acc, finish, stage_at)
        else:
            ada_regressor_run(glue, sub, weights, n, stage_at)
        var col_bytes = (s - 1) * width * item
        var stage_row = width * item

        def task(unit: Int) {imm dst_at, imm stage_at, imm row_bytes, imm col_bytes, imm stage_row, imm chunk, imm n}:
            for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # native data loop (one host task's rows)
                unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=dst_at + r * row_bytes
                                                                          + col_bytes),
                              src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=stage_at + r * stage_row),
                              count=stage_row)

        host_parallelize(task, tasks)
    _ = len(codes)  # the RUNs above read the round blocks through `dsts`
    _ = len(values)
    _ = len(stage)
    _ = len(scratch)


def _staged_score_ada(slot: _SlotPtr, call: _CallPtr) raises:
    """AdaBoost's staged_score(X, y, sample_weight) (lane w520-s4a, META_QUERY_ADA_STAGED_SCORE): staged_predict's own
    stages (`_staged_ada`: each kept round predicted once, the glue's finish over the first s rounds), then per stage
    the classifier's (weighted) accuracy against y's class codes or the regressor's (weighted) R^2, one float64 per
    kept round into the float64 dst."""
    _fitted(slot)
    var classifier = slot[].kind == META_ADA_CLASSIFIER
    var rows = call[].x.rows
    var m = len(slot[].states)
    if call[].y.rows * max(call[].y.cols, 1) != rows:
        raise Error("ValueError: y holds " + String(call[].y.rows * call[].y.cols) + " values for " + String(rows)
            + " rows")
    if not call[].dst.dense_host(MEMBER_F64) or call[].dst.rows * call[].dst.cols != m:
        raise Error("TypeError: AdaBoost's staged_score writes one float64 per kept round (" + String(m) + ")")
    var weighted = call[].weights.rows > 0
    if weighted and (not call[].weights.dense_host(MEMBER_F32) or call[].weights.rows * call[].weights.cols != rows):
        raise Error("ValueError: sample_weight holds one float32 per row of X")
    # MemberCall is Movable only: the stages are asked on the caller's own call with its dst swapped for the stage
    # buffer and put back after (forest_member_run.mojo `_rte_transform`'s precedent); `which` names the query.
    var dtype = MEMBER_I32 if classifier else MEMBER_F32
    var answers = List[Int32](length=max(rows * m, 1), fill=Int32(0))  # 4-byte words: codes or float32 predictions
    var held_dst = call[].dst
    call[].dst = MemberMatrix(Int(answers.unsafe_ptr()), rows, m, dtype)
    try:
        _staged_ada(slot, call, META_QUERY_ADA_STAGED)
    finally:
        call[].dst = held_dst
    if not call[].y.dense_host(dtype):
        raise Error("TypeError: an AdaBoost member's staged_score reads y as "
                    + ("int32 class codes" if classifier else "float32"))
    var weights = call[].weights.data if weighted else 0
    var truth = call[].y.data
    if not classifier:
        # the library's one R^2 body, every stage in one call: y's mean and total sum of squares are formed once
        _ = seam_score_r2_weighted(truth, Int(answers.unsafe_ptr()), rows, m, weights, False, call[].dst.data)
        _ = len(answers)
        return
    # each stage's column of codes in one piece, then the library's one accuracy a stage
    var stages = List[Int32](length=max(rows * m, 1), fill=Int32(0))
    member_convert(Int(answers.unsafe_ptr()), dtype, m, Int(stages.unsafe_ptr()), dtype, rows, m, True)
    var dp = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].dst.data)
    var classes = slot[].classes
    var stages_at = Int(stages.unsafe_ptr())
    var failed = List[UInt8](length=max(m, 1), fill=UInt8(0))
    var errors = List[String](length=max(m, 1), fill=String(""))
    var failed_at = Int(failed.unsafe_ptr())
    var errors_at = Int(errors.unsafe_ptr())

    def _stage(s: Int) {imm dp, imm stages_at, imm rows, imm weighted, imm truth, imm weights, imm classes, imm failed_at,
                        imm errors_at}:
        var at = stages_at + 4 * s * rows
        try:
            if weighted:
                dp[unsafe_offset=s] = seam_score_accuracy_weighted(truth, at, rows, classes, weights)
            else:
                dp[unsafe_offset=s] = seam_score_accuracy(truth, at, rows)
        except error:
            MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=failed_at)[unsafe_offset=s] = UInt8(1)
            MutPointer[String, MutUntrackedOrigin](unsafe_from_address=errors_at)[unsafe_offset=s] = String(error)

    host_parallelize(_stage, m, 8 * rows * m)  # the stages are independent: one task a stage
    for s in range(m):  # small-loop(the stages: the first refusal)
        if failed[s] != UInt8(0):
            raise Error(errors[s])
    _ = len(answers)
    _ = len(stages)


def _outputs_ada(call: _CallPtr, kind: Int, classes: Int) raises:
    """AdaBoost's outputs: predict one column (int32 codes for the
    classifier, float32 for the regressor, the door's dtypes); predict_proba
    `classes` float64 columns; decision_function float64, one column for two
    classes, else `classes`."""
    var classifier = kind == META_ADA_CLASSIFIER
    if call[].flags == MEMBER_OP_PREDICT:
        call[].out_cols = 1
        call[].out_dtype = MEMBER_I32 if classifier else MEMBER_F32
    elif call[].flags == MEMBER_OP_PREDICT_PROBA and classifier:
        call[].out_cols = classes
        call[].out_dtype = MEMBER_F64
    elif call[].flags == MEMBER_OP_DECISION and classifier:
        call[].out_cols = 1 if classes == 2 else classes
        call[].out_dtype = MEMBER_F64
    else:
        member_unsupported(_name(kind), call[].flags)
    call[].classes = classes if classifier else 0


def _ada_view(slot: _SlotPtr):
    """META_BLOCK_ADA's words: [weights count, estimator_weights_..., errors
    count, estimator_errors_...]."""
    var w = List[Float64](capacity=2 + len(slot[].ada_alphas) + len(slot[].ada_errors))
    w.append(Float64(len(slot[].ada_alphas)))
    for i in range(len(slot[].ada_alphas)):  # small-loop(the kept rounds' weights)
        w.append(slot[].ada_alphas[i])
    w.append(Float64(len(slot[].ada_errors)))
    for i in range(len(slot[].ada_errors)):  # small-loop(the kept rounds' errors)
        w.append(slot[].ada_errors[i])
    slot[].ada_words = w^


def _import_ada(slot: _SlotPtr, words: _F64P, count: Int) raises:
    """IMPORT `META_BLOCK_ADA` (`_ada_view`'s layout)."""
    var bad = String("member ABI: an AdaBoost member's weight words are malformed")
    if count < 2:
        raise Error(bad)
    var na = Int(words[unsafe_offset=0])
    if na < 0 or 1 + na >= count:
        raise Error(bad)
    var ne = Int(words[unsafe_offset=1 + na])
    if ne < 0 or 2 + na + ne != count:
        raise Error(bad)
    slot[].ada_alphas = List[Float64](capacity=na)
    for i in range(na):  # small-loop(the rounds' weights)
        slot[].ada_alphas.append(words[unsafe_offset=1 + i])
    slot[].ada_errors = List[Float64](capacity=ne)
    for i in range(ne):  # small-loop(the rounds' errors)
        slot[].ada_errors.append(words[unsafe_offset=2 + na + i])


def _unit_views(slot: _SlotPtr):
    """A unit kind's export views after a fit or an import: the calibrated
    pairs' words (`META_BLOCK_CAL`: pairs, then per pair its held count and
    codes, its calibrator count and per calibrator isotonic, a, b, m, the m
    knots x and the m knots y) and the bags' words (`META_BLOCK_DRAWS`:
    units, then per unit its feature count and columns, its held count and
    codes, its out-of-bag count and rows)."""
    if slot[].kind == META_CALIBRATED:
        var w = List[Float64]()
        w.append(Float64(len(slot[].states)))
        for i in range(len(slot[].states)):  # driver-loop: over the pairs
            var held = slot[].unit_held[i].copy() if i < len(slot[].unit_held) else List[Int32]()
            w.append(Float64(len(held)))
            for c in range(len(held)):  # small-loop(a pair's held classes)
                w.append(Float64(Int(held[c])))
            w.append(Float64(slot[].pair_count[i]))
            for j in range(slot[].pair_first[i], slot[].pair_first[i] + slot[].pair_count[i]):  # driver-loop: over the pair's calibrators
                w.append(1.0 if slot[].cal_iso[j] else 0.0)
                w.append(slot[].cal_a[j])
                w.append(slot[].cal_b[j])
                w.append(Float64(slot[].cal_m[j]))
                for q in range(slot[].cal_m[j]):  # small-loop(one calibrator's knots)
                    w.append(slot[].cal_kx[j][q])
                for q in range(slot[].cal_m[j]):  # small-loop(one calibrator's knots)
                    w.append(slot[].cal_ky[j][q])
        slot[].cal_words = w^
    elif _bag_kind(slot[].kind):
        var w = List[Int32]()
        var units = len(slot[].states)
        w.append(Int32(units))
        # lane w22-meta: the fit's row count (an every-row unit's `estimators_samples_` item is 0 .. n-1), then per
        # unit a fourth run, its in-bag rows (`unit_rows`; empty: every row)
        w.append(Int32(slot[].sample_rows))
        for u in range(units):  # driver-loop: over the member estimators
            var cols = slot[].unit_cols[u].copy() if u < len(slot[].unit_cols) else List[Int32]()
            w.append(Int32(len(cols)))
            for j in range(len(cols)):  # small-loop(a member's feature subset)
                w.append(cols[j])
            var held = slot[].unit_held[u].copy() if u < len(slot[].unit_held) else List[Int32]()
            w.append(Int32(len(held)))
            for c in range(len(held)):  # small-loop(a member's held classes)
                w.append(held[c])
            var oob = slot[].unit_oob[u].copy() if u < len(slot[].unit_oob) else List[Int32]()
            w.append(Int32(len(oob)))
            for i in range(len(oob)):  # small-loop(a member's out-of-bag rows, once per fit)
                w.append(oob[i])
            var drawn = len(slot[].unit_rows[u]) if u < len(slot[].unit_rows) else 0
            w.append(Int32(drawn))
            for i in range(drawn):  # small-loop(a member's in-bag rows, once per fit or import)
                w.append(slot[].unit_rows[u][i])
        # lane w24-audit: THE BATCHED ROUTE's row weights (`batch_weights`) as a trailing run of float32 bit words, so
        # a restored batched bag replays its forest's weighted draws (`_batched_samples`); absent when it has none
        if slot[].batched and len(slot[].batch_weights) > 0:
            w.append(Int32(len(slot[].batch_weights)))
            for i in range(len(slot[].batch_weights)):  # small-loop(the forest's row weights, once per fit or import)
                w.append(bitcast[DType.int32](slot[].batch_weights[i]))
        slot[].draw_words = w^
        # lane w24-audit: no every-row list is built here any more (it was n words per fit for every caller): an
        # `estimators_samples_` read builds the item it answers (`_bag_samples_view`)
        slot[].row_iota = List[Int32]()
    elif slot[].kind == META_MULTI_CLASSIFIER:
        # THE UNIT CLASSES (lane L7d, wave 6; `META_BLOCK_DRAWS`): units, then per unit its held count and codes
        # (0: every class of its output), which the PACK labels the unit's member with.
        var w = List[Int32]()
        var units = len(slot[].states)
        w.append(Int32(units))
        for u in range(units):  # driver-loop: over the outputs' units
            var count = len(slot[].unit_held[u]) if u < len(slot[].unit_held) else 0
            w.append(Int32(count))
            for c in range(count):  # small-loop(a unit's held classes)
                w.append(slot[].unit_held[u][c])
        slot[].draw_words = w^
    elif _ada_kind(slot[].kind):
        _ada_view(slot)
    elif _rfe_kind(slot[].kind):
        _rfe_view(slot)


# ------------------------------------------------------------ THE SEARCH KIND (lane mf-search4)


def _search_groups_end(words: List[Float64], count: Int) raises -> Int:
    """The index after the search kind's scorer word groups (one per scorer,
    `max(count, 1)`; lane mf-tail5b), -1 when they are cut short."""
    var at = META_SEARCH_WORDS
    var sels = List[Int32]()
    for _ in range(max(count, 1)):  # small-loop(one word group per scorer)
        var code = 0
        var positive = -1
        var opts = MselScorerOptions()
        try:
            at = msel_scorer_group_read(words, at, code, positive, opts, sels)
        except:
            return -1
    return at


#: THE CALL'S OWN RESIDENT SCOPE (lane old-python-core r3 RES, 2026-12-08). The old package's model selection opened a
#: `resident()` scope on the caller's behalf around every search and cv tool (bindings/mojolearn/_arena_io.py,
#: bindings/msel_member_units_door.mojo), so X crossed the bus ONCE per search and every fold and candidate read that
#: copy. The C library offers no scope (capi/mojolearn_core.h: no scope entry; core/member_host_door.mojo leaves
#: `call.scope` MEMBER_SCOPE_NONE), so a search fitted through it took THE RESIDENT ROUTE never and re-uploaded X per
#: unit. The search kind now opens that scope itself when its caller gives none: one scope state per search fit (a
#: registry insert and a close, never per unit), freed before the fit returns or raises. Its floor is the old scope's
#: RESIDENT_MIN_WORDS. Its pin token is `_SEARCH_LENT_PIN`: a C caller lends X for the whole call (the header's
#: borrowed-for-the-call rule), so the scope's caches may keep X until the scope closes at the end of this fit; the
#: token is opaque (core/arena_state.mojo: RUN never interprets pins) and the pins the close returns are dropped here,
#: there being no CPython reference to give back. Same rows, same bytes either way (core/member_scope_rows.mojo):
#: no bit changes.
comptime _SEARCH_SCOPE_MIN_WORDS = 1 << 16
comptime _SEARCH_LENT_PIN = 1


def _search_scope_end(scope: Int) -> String:
    """Close the call's own scope (every cache freed into its store) and release its state; the first failure's text
    (empty: none). Never raises, so a fit's own error is the one that propagates."""
    var failure = String("")
    try:
        var closed = arena_scope_close(scope)
        failure = closed.failure
    except error:
        failure = String(error)
    _ = arena_scope_finalize(scope)  # best effort on whatever a failed free left, then the state and the live count
    return failure^


def _fit_search(slot: _SlotPtr, call: _CallPtr) raises:
    """THE SEARCH KIND's fit with THE CALL'S OWN RESIDENT SCOPE (above): a caller without a scope (every C caller) gets
    one for this fit only, on a device column where the fold rows may stay on the device (`slot[].flag`)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _fit_search_body(slot, call)
        return
    # lane doors-device (P1): a caller's scope serves the search when it carries X's token (the C library's
    # caller-held scope, core/resident_scope.mojo `resident_offer`: X then stays resident across the caller's calls);
    # a caller scope that does not carry X (X below its floor, or only y offered) gets the search's own scope for this
    # fit, as a caller without one does, and has its words back after it. One compare more per search fit
    if not slot[].flag or (call[].scope != MEMBER_SCOPE_NONE and call[].pin != 0) or call[].x.data == 0:
        _fit_search_body(slot, call)
        return
    var caller_scope = call[].scope
    var caller_y_pin = call[].y_pin
    var caller_w_pin = call[].weights_pin
    var scope = arena_scope_new(_SEARCH_SCOPE_MIN_WORDS)
    call[].scope = scope
    call[].pin = _SEARCH_LENT_PIN
    call[].pin_kept = 0
    if caller_scope != MEMBER_SCOPE_NONE:
        call[].y_pin = 0  # the caller's tokens name the caller's scope, not this one
        call[].weights_pin = 0
    try:
        _fit_search_body(slot, call)
    except error:
        call[].scope = caller_scope
        call[].pin = 0
        call[].pin_kept = 0
        call[].y_pin = caller_y_pin
        call[].weights_pin = caller_w_pin
        _ = _search_scope_end(scope)
        raise error^
    call[].scope = caller_scope
    call[].pin = 0
    call[].pin_kept = 0
    call[].y_pin = caller_y_pin
    call[].weights_pin = caller_w_pin
    var failure = _search_scope_end(scope)
    if failure.byte_length() > 0:
        raise Error(failure)


def _labels_among(kept: List[Int], mark: Int, y: Int, n: Int, mut codes: List[Int32]):
    """`codes[i]`: the place, among the more classes that a search's scorers read, of each of the `n` int32 class codes at
    `y`: class c of them is `kept[1 + c]`, and any other code (a row of no label, a label this fit never saw) is `mark`. y is
    in host memory, where the folds and the scorers read it: one pass over the host's cores before any unit or prediction,
    once per fit or score of such a search, with no launch, upload or download."""
    codes = List[Int32](length=max(n, 1), fill=Int32(mark))
    var dst = Int(codes.unsafe_ptr())
    var held = Int(kept.unsafe_ptr())
    var k = len(kept) - 1
    var tasks = max(host_predict_task_count_work(n, n), 1)
    var chunk = host_predict_chunk(n, tasks)

    def recode(t: Int) {imm y, imm dst, imm held, imm k, imm n, imm chunk}:
        var src = _I32P(unsafe_from_address=y)
        var into = _I32P(unsafe_from_address=dst)
        var places = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=held)
        for i in range(t * chunk, min((t + 1) * chunk, n)):  # native input marshaling: one host task's labels
            var c = Int(src[unsafe_offset=i])
            if c >= 0 and c < k:
                into[unsafe_offset=i] = Int32(places[unsafe_offset=1 + c])

    host_parallelize(recode, tasks)
    _ = len(kept)  # read through its address by the tasks


def _kept_into(slot: _SlotPtr, k: Int, mut plan: MselSearchPlan):
    """The classes of a frozen classifier of `k` classes among the more that the fit's codes and scorers are of
    (`search_kept`, lane w941a) into the RUN's `plan`; nothing for every other search: one length test, once per fit or
    score call."""
    if k > 0 and len(slot[].search_kept) == k + 1:
        plan.classes = slot[].search_kept[0]
        for c in range(k):  # small-loop(the classifier's classes)
            plan.kept.append(Int32(slot[].search_kept[1 + c]))


def _fit_search_body(slot: _SlotPtr, call: _CallPtr) raises:
    """THE SEARCH KIND's fit (`_BaseSearch.fit` over native member units):
    core/msel_search_run.mojo `msel_search_run` over the entry's candidates;
    the refitted best is the state's one nested member, the tables are the
    state's search words (`META_BLOCK_SEARCH`), the units' and the refit's
    fit notices go to the PACK with the best estimator's context."""
    var classifier = slot[].kind == META_SEARCH_CLASSIFIER
    var outputs = max(call[].y.cols, 1)
    var k = call[].classes if classifier and outputs == 1 else 0
    var y_at = call[].y.data
    var placed = List[Int32]()
    if k > 0 and len(slot[].search_from) > 0:
        # lane w971: this search is fitted by a meta-estimator on codes of that one's classes, which are not the frozen
        # classifier's below it: they become codes of the classes its scorers are of. One pass, once per such fit
        if k != len(slot[].search_from):
            raise Error("ValueError: mojolearn: a search over a frozen classifier was handed " + String(k) + " of the "
                        + String(len(slot[].search_from)) + " classes of y: the meta-estimator around it fitted it on "
                        + "rows that lack a class")
        _codes_taken(slot, _class_places(slot[].search_from), y_at, call[].x.rows, placed)
        y_at = Int(placed.unsafe_ptr())
        k = len(slot[].search_kept) - 1
    var semi = k > 0 and len(slot[].search_kept) > 0 and len(slot[].search_from) == 0 and _semi_unit(slot[].base_plans[0])
    var told = k > 0 and len(slot[].held_told) > 2
    var own = -1
    if semi:
        # lane w973: y's rows of the label -1 have the code -1, for the self-training below; the folds and the scorers read
        # -1 as the class it is among y's own (`search_kept`, ensemble/meta_unlabelled.mojo `meta_unlabelled_kept`)
        if len(slot[].search_kept) != k + 1:
            raise Error("ValueError: mojolearn: a search over an estimator that reads -1 as no label was handed " + String(k)
                        + " of the " + String(len(slot[].search_kept) - 1) + " labelled classes of y: the meta-estimator "
                        + "around it fitted it on rows that lack a class")
        # the place of -1: said with this fit where its rows lack a class (-1: these are codes, in which no label is -1), else
        # the one no labelled class has
        own = slot[].held_told[1] if told else meta_kept_place(slot[].search_kept)
        _labels_among(slot[].search_kept, own, y_at, call[].x.rows, placed)
        y_at = Int(placed.unsafe_ptr())
    elif told:
        # audit w974a: this fit's rows lack a class that the scorers were given the label of (`_kept_take`): the folds and
        # the scorers read y among the admission's classes, each unit and the refit by the fit's own
        if len(slot[].search_kept) != k + 1:
            raise Error("member ABI: a search told of " + String(len(slot[].search_kept) - 1) + " classes was handed "
                        + String(k))
        _labels_among(slot[].search_kept, -1, y_at, call[].x.rows, placed)
        y_at = Int(placed.unsafe_ptr())
    elif (k > 0 and len(slot[].search_kept) == 0 and _semi_unit(slot[].base_plans[0]) and call[].x.rows > 0
          and msel_rows_where_i32(_rows_entry(), y_at, call[].x.rows, -1, 0, 0) > 0):
        # (never expected: whatever hands a search such codes has it admitted on the labels, which say where -1 stands among
        # them, for its folds and scorers. Never scored as if the class were not there. One counting step, once per such fit)
        raise Error("ValueError: mojolearn: a search over an estimator that reads the label -1 as no label was handed rows "
                    + "of -1 by a meta-estimator that does not say where -1 stands among y's classes")
    var plan = MselSearchPlan(slot[].base_plans.copy(), slot[].base_masks.copy(), call[].x.data, call[].x.rows,
                              call[].x.cols, y_at, k, slot[].folds, slot[].glue, slot[].metric)
    _kept_into(slot, k, plan)
    plan.semi = semi or told
    if plan.semi:
        plan.fit_y = call[].y.data  # (the codes this fit was handed are the ones its units read)
        plan.mark = own
    if told:
        # a class_weight table and the label 1's code, given over the labelled classes of the admission, over the fit's own
        var labelled = List[Int32](capacity=k)
        for c in range(k):  # small-loop(the fit's classes)
            var place = slot[].search_kept[1 + c]
            labelled.append(Int32(place - 1 if own >= 0 and place > own else place))
        for c in range(len(plan.plans)):  # small-loop(the candidates, once per fit of such a search)
            member_cw_subset(plan.plans[c], labelled)
            member_plan_label_one_narrow(plan.plans[c], labelled)
    if classifier:
        # lane w983: the numbers the classes of this fit stand for, for the candidates below which a step reads y so
        for c in range(len(plan.plans)):  # small-loop(the candidates: one compare for a leaf, once per fit)
            plan.valued = plan.valued or values_form(plan.plans[c])
        if plan.valued:
            plan.values = slot[].pipe_label_values.copy()
            if len(plan.kept) > 0 and len(slot[].search_from) > 0 and len(plan.values) == len(slot[].search_from):
                # (told by the codes this fit was handed, which became codes of the frozen classifier's classes and theirs)
                var wide = List[Float32](length=plan.classes, fill=0.0)
                for c in range(len(plan.values)):  # small-loop(the classes handed: the others stand in no row)
                    wide[slot[].search_from[c]] = plan.values[c]
                plan.values = wide^
    if k > 0:
        for c in range(len(plan.plans)):  # small-loop(the candidates: two compares for a leaf, once per fit)
            plan.held_tells = plan.held_tells or held_form(plan.plans[c])
        plan.scored_below = plan.held_tells and _scored_below(plan.plans[0])
    elif classifier and outputs > 1:
        # lane w983: each output's classes that this fit's rows hold among the admission's, and whether a search below asks
        if len(slot[].held_told) > 2:
            plan.places = meta_told_places(slot[].held_told)
        for c in range(len(plan.plans)):  # small-loop(the candidates: two compares for a leaf, once per fit)
            plan.held_tells = plan.held_tells or held_form(plan.plans[c])
    if classifier and len(slot[].kepts) > 0:
        # lane w974: the candidates that ask where the label -1 stands are told it in every fold and in the refit
        var asked = False
        for c in range(len(plan.plans)):  # small-loop(the candidates, once per fit of such a search)
            var form = kept_form(plan.plans[c])
            plan.told.append(UInt8(0) if form == KEPT_NONE else UInt8(1))
            asked = asked or form != KEPT_NONE
            plan.told_ends = plan.told_ends or form == KEPT_ENDS
        if asked:
            plan.told_kept = slot[].kepts.copy()
        else:
            plan.told = List[UInt8]()
    plan.y_dtype = MEMBER_I32 if classifier else MEMBER_F32
    plan.y_cols = outputs
    plan.weights = call[].weights.data if call[].weights.given() else 0
    plan.weighs = plan.weights != 0 and not slot[].unscored
    plan.step_weights = slot[].step_weights.copy()  # (none, two empty lists, for a fit given none)
    # THE SEQUENCES (lane w3f5-c): X's steps go on to every candidate's
    # views; the kind has MEMBER_CAN_STEPS only when every candidate does
    # (`_kind_mask`), so a caller hands steps > 1 to such a search only.
    plan.steps = call[].x.steps
    if not classifier:
        # THE GIVEN y (lane mf-tail5): the RUN hands it to the candidates that read it.
        plan.given = slot[].fit_given
        plan.given_dtype = slot[].fit_given_dtype
    if outputs > 1 and call[].class_counts != 0:
        var counts = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].class_counts)
        for j in range(outputs):  # small-loop(the outputs' class counts)
            plan.class_counts.append(counts[unsafe_offset=j])
    plan.scoring = Int(slot[].words[META_SEARCH_SCORING])
    plan.tolerate = slot[].words[META_SEARCH_TOLERATE] != 0.0
    plan.error_value = slot[].words[META_SEARCH_ERROR]
    plan.return_train = slot[].words[META_SEARCH_TRAIN] != 0.0
    # MULTI-METRIC, refit=<name> and refit=False (lane mf-search4b item 1):
    # the scorer codes in the caller's name order, the refit scorer's index,
    # the refit word; then one positive class word per scorer (item 3).
    var count = Int(slot[].words[META_SEARCH_COUNT])
    plan.refit_scorer = Int(slot[].words[META_SEARCH_REFIT_SCORER]) if count > 0 else 0
    plan.refit = slot[].words[META_SEARCH_REFIT] != 0.0
    # One scorer word group per scorer (lane mf-tail5b): its code (each of a
    # multi-metric list's; the one scorer's is META_SEARCH_SCORING's too), its
    # positive word and its make_scorer options with their labels codes.
    var at = META_SEARCH_WORDS
    for j in range(max(count, 1)):  # small-loop(one word group per scorer)
        var code = 0
        var positive = -1
        var opts = MselScorerOptions()
        at = msel_scorer_group_read(slot[].words, at, code, positive, opts, plan.selections)
        if count > 0:
            plan.scorers.append(code)
        plan.positives.append(positive)
        plan.options.append(opts)
    # THE HALVING SEARCHES (lane w28-compose): their ask after the scorer groups (model_selection/msel_halving_run.mojo
    # module note: the settings this fit makes its schedule from). One compare for every other search.
    var halving = msel_halving_ask_at(slot[].words, at)
    # THE CV TOOLS (lane mf-msel5): the optional tail after the scorer groups.
    var tool_at = at
    var tool = not halving and len(slot[].words) == tool_at + META_SEARCH_TOOL_WORDS
    if tool:
        plan.keep = slot[].words[tool_at] != 0.0
        plan.respond = Int(slot[].words[tool_at + 1])
        plan.indices = slot[].words[tool_at + 2] != 0.0
        plan.respond_dst = Int(slot[].words[tool_at + 3])
        plan.respond_width = Int(slot[].words[tool_at + 4])
        plan.respond_dtype = Int(slot[].words[tool_at + 5])
        plan.respond_log = slot[].words[tool_at + 6] != 0.0
    plan.cap = slot[].cap
    plan.cluster = slot[].cluster
    plan.label_words = slot[].label_words.copy()
    plan.x_refusal = slot[].x_refusal.copy()
    plan.other = slot[].other.copy()  # lane mf-r9d: the other numeric_mode tier
    if len(slot[].seeded) > 0:
        # THE SEED OF EVERY FIT (core/seed_stream.mojo): an estimator given a RandomStream (one length test otherwise)
        plan.seeded = slot[].seeded.copy()
        plan.seeded_refit = slot[].seeded_refit.copy()
        plan.seeded_folds = slot[].seeded_folds
        plan.seeded_block = slot[].seeded_block
    # THE SPLITTER CV and a user's index list (lane mf-search4b item 6): the
    # folds of this fit's rows, as Stacking's and Calibrated's (`_split_folds`;
    # the user's are the entry's typed folds), handed to the RUN.
    if (slot[].split.kind != MSEL_SPEC_NONE and not classifier and outputs > 1
            and msel_spec_stratified(slot[].split.kind) and slot[].split.kind != MSEL_SPEC_STRATIFIED_SHUFFLE):
        # LANE mf-rows8b (row :3779): StratifiedKFold, its repeated form and
        # StratifiedGroupKFold over a multi-output regressor's target refuse
        # in scikit-learn's words before any fit (sklearn 1.9
        # model_selection/_split.py lines 786-791 and 1019-1024: the target's
        # `type_of_target`, its float32 rows x outputs here). A multi-output
        # classifier's is refused by its admission (its labels say the type).
        raise Error("ValueError: Supported target types are: ('binary', 'multiclass'). Got '"
                    + msel_multi_output_type(call[].y.data, call[].x.rows * outputs) + "' instead.")
    if slot[].split.kind == MSEL_SPEC_STRATIFIED_SHUFFLE and outputs > 1:
        # LANE mf-rows8d (door rows :4044 / :4062): StratifiedShuffleSplit over
        # a MULTI-OUTPUT target stratifies on each row's joined words (sklearn
        # 1.9 model_selection/_split.py lines 2341-2348), a classifier's its
        # labels' NumPy `str` words, a regressor's its values' (`_joined_rows`);
        # their sorted-order codes are the split's classes, its refusals and
        # draws the one-output path's (`msel_spec_sides`).
        var joined = msel_joined_row_codes(_joined_rows(slot, call, outputs, classifier, plan.class_counts))
        _split_folds(slot, call[].x.rows, Int(joined.codes.unsafe_ptr()), joined.m, _call_groups(call), 0, 0,
                     MEMBER_F32)
        _ = len(joined.codes)  # the split read the codes through their address
    elif slot[].split.kind != MSEL_SPEC_NONE:
        # A one-output regressor hands its targets (a stratified splitter
        # stratifies on their values, as the door's split does; lane mf-del5).
        # (`plan.classes`: k, or with `plan.kept` the classes the codes are of, lane w941a; a fit whose rows lack some of
        # those is split by the classes it holds, the label -1 among them: a splitter counts each class it is told of)
        var split_at = y_at
        var split_k = plan.classes
        var split_codes = List[Int32]()
        if told:
            split_at = call[].y.data
            split_k = k
            if semi and len(slot[].kepts) == 1 and slot[].kepts[0][0] != 0:
                _labels_among(slot[].kepts[0], meta_kept_place(slot[].kepts[0]), split_at, call[].x.rows, split_codes)
                split_at = Int(split_codes.unsafe_ptr())
                split_k = k + 1
        _split_folds(slot, call[].x.rows, split_at if k > 0 else 0, split_k, _call_groups(call),
                     call[].y.data if not classifier and outputs == 1 else 0,
                     slot[].fit_given if not classifier and outputs == 1 else 0, slot[].fit_given_dtype)
        _ = len(split_codes)  # read through its address by the split
    if len(slot[].fold_test) > 0:
        # Views of the slot's int32 sides (kept alive by the slot through the
        # RUN), checked as the door checks a split's rows.
        _user_folds(slot, call[].x.rows, plan.fold_train_at, plan.fold_train_n, plan.fold_test_at,
                    plan.fold_test_n, False)
    if len(slot[].seeded) == 0 and len(slot[].seed_specs) > 0:
        # A SEARCH FITTED AS ONE FIT OF ANOTHER META-ESTIMATOR (core/seed_fit_words.mojo THE RULE): its own fits take
        # their seeds from the ones this fit was given (`_seed_fit_begin`), in its admission's order, over THIS fit's
        # folds: a LeaveOneOut's are its rows, not the rows its admission saw (lane w983; `meta_plan_search_keyed` wrote
        # that one's folds and fits, whose quotient is the candidate slots). Given none, its fits keep their plans' seeds
        slot[].seeded_refit = List[SeedFitWords]()  # (an earlier fit's)
        if slot[].seeded_folds > 0 and slot[].seed_source.live(len(slot[].seed_streams)):
            var own_folds = len(plan.fold_test_at) if len(plan.fold_test_at) > 0 else slot[].folds
            var candidate_slots = slot[].seeded_block // slot[].seeded_folds
            seed_search_words(slot[].seed_specs, slot[].seed_streams, slot[].seed_source, len(slot[].base_plans),
                              candidate_slots, own_folds, 1, plan.refit, plan.seeded, plan.seeded_refit)
            slot[].seeded_refit = plan.seeded_refit.copy()
            plan.seeded_folds = own_folds
            plan.seeded_block = candidate_slots * own_folds
    # THE RESIDENT ROUTE (lane mf-search5; core/msel_search_run.mojo
    # `msel_search_rows`): the caller's resident scope and X's pin, read by
    # its UNPACK once per fit (bindings/msel_member_units_door.mojo, the
    # search's own fit door opening the scope the old DeviceRows units
    # opened), reach every unit's fit and score when the admission allowed
    # resident fold rows (`flag`, the search's own `device`). The RUN writes
    # this call's `pin_kept` the moment a candidate's cache takes X's
    # reference (THE PIN RULE: whether it returns or raises).
    if slot[].flag and call[].scope != MEMBER_SCOPE_NONE and call[].pin != 0:
        plan.scope = call[].scope
        plan.pin = call[].pin
        plan.kept_at = Int(Pointer(to=call[].pin_kept))
        # THE PER-INPUT PINS (lane vdf-scope-pins): the target's own token,
        # its kept word this call's `y_pin_kept` (the caller settles it).
        if call[].y_pin != 0 and call[].y.data == plan.y:
            plan.y_pin = call[].y_pin
            plan.y_kept_at = Int(Pointer(to=call[].y_pin_kept))
    var halving_slot = 0
    var halving_words = List[Float64]()
    var res: MselSearchResult
    if halving:
        # the distinct labels of this fit's y, for a search below another meta-estimator whose schedule counts them: the
        # classes it was handed, and the label -1 where a row has none
        var labels_held = call[].classes if k > 0 else 1
        var unlabelled = semi and own >= 0
        if len(slot[].kepts) > 0:
            unlabelled = False
            for j in range(len(slot[].kepts)):  # small-loop(the outputs)
                unlabelled = unlabelled or slot[].kepts[j][0] != 0
        if (k > 0 and msel_halving_asks_labels(slot[].words, at)
                and ((len(slot[].search_kept) > 0 and not semi and not told) or _unit_keeps_classes(slot[].base_plans[0]))):
            # over a frozen classifier y is in codes of that one's classes too, whichever the rows hold: counted, one step
            var of_each = _class_counts(plan.y, plan.rows, plan.classes, 0, plan.rows)
            labels_held = 0
            for c in range(len(of_each)):  # small-loop(the classes)
                labels_held += 1 if of_each[c] > 0 else 0
        res = msel_halving_run(plan, slot[].words, at, slot[].split.route, labels_held, unlabelled, halving_slot,
                               halving_words)
    else:
        res = msel_search_run(plan)
    slot[].search_fit_failed = res.fit_failed.copy()  # lane w3f3-b: the PACK's warnings
    slot[].search_score_failed = res.score_failed.copy()
    # THE CV TOOLS: the kept unit states are the slot's from here (freed by
    # `_drop_states`), each with its candidate.
    slot[].fold_states = res.unit_states.copy()
    res.unit_states = List[Int]()
    slot[].fold_owner = List[Int](capacity=len(slot[].fold_states))
    slot[].fold_words = List[Int64](capacity=len(slot[].fold_states))
    for u in range(len(slot[].fold_states)):  # driver-loop: over the kept unit states (their candidates and handles)
        slot[].fold_owner.append(u // max(res.n_splits, 1))
        slot[].fold_words.append(Int64(slot[].fold_states[u]))
    # (a halving search's best is a ROW (iteration, candidate): the RUN answers its plan slot)
    var best_slot = halving_slot if halving else res.best
    var best = slot[].base_plans[best_slot].copy()
    if best_slot < len(slot[].seeded_refit):
        slot[].seeded_refit[best_slot].apply(best)  # (the refitted best's plan holds the seed its refit ran with)
    best.classes = k
    best.class_counts = plan.class_counts.copy()
    slot[].plans = [best.copy()]
    slot[].masks = [slot[].base_masks[best_slot]]
    # refit=False: no refitted best (state 0: `_nested_outputs` skips it,
    # `_forward_best` refuses, the PACK writes no best_estimator_).
    slot[].states = [res.best_state]
    for i in range(len(res.notices)):  # driver-loop: over the units' fit notices, in unit order
        slot[].notice_owner.append(0)
        slot[].notice_words.append(res.notices[i].copy())
    slot[].classes = k
    slot[].out_classes = plan.class_counts.copy()
    var m = len(res.means)
    var folds = res.n_splits
    var tables = len(res.scorer_means)
    var w = List[Float64](capacity=META_SEARCH_HEAD + tables * m * (2 * folds + 4))
    w.append(Float64(res.best))
    w.append(Float64(folds))
    w.append(res.best_score)
    w.append(Float64(m))
    w.append(1.0 if plan.return_train else 0.0)
    w.append(slot[].words[META_SEARCH_SEED])
    w.append(Float64(tables))
    w.append(1.0 if plan.refit else 0.0)
    for j in range(tables):  # driver-loop: over the scorers (one table each, in their order)
        for c in range(m):  # driver-loop: over the candidates (their test scores)
            for f in range(folds):  # small-loop(one candidate's folds)
                w.append(res.scorer_test[j][c][f])
        for c in range(m):  # driver-loop: over the candidates (their means)
            w.append(res.scorer_means[j][c])
        for c in range(m):  # driver-loop: over the candidates (their deviations)
            w.append(res.scorer_stds[j][c])
        for c in range(m):  # driver-loop: over the candidates (their ranks)
            w.append(Float64(res.scorer_ranks[j][c]))
        if plan.return_train:
            for c in range(m):  # driver-loop: over the candidates (their train scores)
                for f in range(folds):  # small-loop(one candidate's folds)
                    w.append(res.scorer_train[j][c][f])
            for c in range(m):  # driver-loop: over the candidates (their train means)
                w.append(res.scorer_train_means[j][c])
    if tool:
        _search_tool_words(res, plan.indices, w)
    if halving:
        # THE HALVING TAIL of the fitted words (the PACK's n_resources_ ... and cv_results_ iter / n_resources): the
        # schedule this fit ran, the row count, then per row its candidate and iteration
        for i in range(len(halving_words)):  # small-loop(the halving tail's words)
            w.append(halving_words[i])
    slot[].search_words = w^
    # lane w520-s5a: refit_time_ (the RUN timed the refit's one fit wave; nothing with refit=False)
    slot[].search_refit = List[Float64]()
    if plan.refit:
        slot[].search_refit.append(res.refit_seconds)
    # THE TARGETS (lane typed-core-L8 wave 5): permutation_test_score's permuted targets, each searched by the
    # same candidates after this search (its tables above are the base target's), one entry each for the PACK.
    # A call without the descriptor (every other search and cv tool) reads one word here.
    if call[].targets != 0:
        slot[].target_fits = List[Int]()
        slot[].target_fit_failed = List[List[String]]()
        slot[].target_score_failed = List[List[String]]()
        slot[].target_notices = List[List[List[Float64]]]()
        slot[].target_error = String("")
        msel_search_run_targets(plan, call[].targets, slot[].target_fits, slot[].target_fit_failed,
                                slot[].target_score_failed, slot[].target_notices, slot[].target_error)
    _ = len(placed)  # y's codes, read through `plan.y` above


def _search_tool_words(res: MselSearchResult, rows: Bool, mut w: List[Float64]):
    """THE CV TOOLS' tail of the search words (lane mf-msel5), after the
    tables: [units U], U fit seconds, U test-score seconds; with `rows` per
    fold [train n, test n, its train rows, its test rows]. Exact: rows are
    below 2^53. The units' responses are not here: the RUN wrote them into
    the caller's result buffer (lane mf-msel5b)."""
    var units = len(res.fit_seconds)
    w.append(Float64(units))
    for u in range(units):  # driver-loop: over the units (their fits' seconds)
        w.append(res.fit_seconds[u])
    for u in range(units):  # driver-loop: over the units (their test scores' seconds)
        w.append(res.score_seconds[u])
    if rows:
        for f in range(len(res.fold_test)):  # driver-loop: over the folds (their rows)
            w.append(Float64(len(res.fold_train[f])))
            w.append(Float64(len(res.fold_test[f])))
            for i in range(len(res.fold_train[f])):  # native output marshaling: the fold's row numbers as words
                w.append(Float64(res.fold_train[f][i]))
            for i in range(len(res.fold_test[f])):  # native output marshaling: the fold's row numbers as words
                w.append(Float64(res.fold_test[f][i]))


def _forward_best(slot: _SlotPtr, call: _CallPtr, operation: Int) raises:
    """THE SEARCH KIND's predict / predict_proba / decision_function / score (and, lane w520-s5, predict_log_proba,
    score_samples, inverse_transform: scikit-learn's delegations to best_estimator_):
    the refitted best's own call (the door's `best_estimator_` delegation),
    on the caller's views."""
    if len(slot[].states) != 1 or slot[].states[0] == 0:
        # refit=False (lane mf-search4b): scikit-learn's `_check_refit` words.
        raise Error("AttributeError: This " + _name(slot[].kind) + " instance was initialized with `refit=False`. "
                    + "The operation is available only after refitting on the best parameters. You can refit an "
                    + "estimator manually using the `best_params_` attribute")
    var plan = slot[].plans[0].copy()
    var inner = member_call_of(plan, slot[].states[0])
    inner.x = _handed_x(call)
    inner.y = call[].y
    inner.weights = call[].weights
    inner.dst = call[].dst
    inner.row_index = call[].row_index
    inner.column_index = call[].column_index
    if operation == MEMBER_OP_SCORE and call[].classes > slot[].classes:
        inner.classes = call[].classes  # (y is among more classes than this fit's: `_score_search`)
    # lane w520-s5: predict_log_proba is PREDICT_PROBA with the family query SEARCH_QUERY_LOG_PROBA: the best's
    # probabilities (asked without the query), then their natural log in place (scikit-learn's estimators answer
    # predict_log_proba as log(predict_proba) where they have no closed form; the same words on every column).
    # Lane w695b: the best estimator's OWN predict_log_proba where its plan carries one (`meta_log_proba_own`)
    var log_proba = (operation == MEMBER_OP_PREDICT_PROBA and (call[].flags & MEMBER_FAMILY_QUERY) != 0
                     and call[].block == SEARCH_QUERY_LOG_PROBA)
    var own_log = log_proba and meta_log_proba_own(plan, inner, call[].flags)
    if not own_log:
        inner.flags = (call[].flags & ~MEMBER_FAMILY_QUERY) if log_proba else call[].flags
        member_call_options(plan, inner)  # the best estimator's call-stage option words, after the flags (lane nested-meta)
        _ = member_call(plan.member, operation, inner)
    call[].value = inner.value
    call[].out_cols = inner.out_cols
    if log_proba and not own_log:
        meta_log_in_place(call[].dst)


def _search_scored(slot: _SlotPtr) -> Bool:
    """A search fitted with a `scoring` (a named scorer, a make_scorer, a multi-metric list or dict): its `score` is
    the refit scorer over best_estimator_ (`_score_search`); scoring None: best_estimator_'s own score
    (`_forward_best`). Two word reads per score call."""
    return _words_scored(slot[].words)


def _words_scored(words: List[Float64]) -> Bool:
    """`_search_scored` of a search's settings words."""
    if len(words) <= META_SEARCH_COUNT:
        return False
    return Int(words[META_SEARCH_COUNT]) > 0 or Int(words[META_SEARCH_SCORING]) != SEARCH_SCORE_MEMBER


def _score_search(slot: _SlotPtr, call: _CallPtr) raises:
    """THE SEARCH KIND's `score(X, y)` with a scoring (lane parity-large-c, G17; origin/main
    bindings/model_selection_native_door.mojo:212-234 `_msel_search_score`: `scorer_[refit]` when multi-metric, else
    `scorer_`, called on best_estimator_ with X and y). MODEL: `_fit_search` above (the same plan words, read the
    same way), run by core/msel_search_run.mojo `msel_search_run` with THE FITTED UNIT (`MselSearchPlan.prefit`):
    one candidate (the refitted best's plan), one given fold whose test side is every row of X, the refitted best's
    state as its unit; the RUN fits nothing and scores it by the one scorer body every unit is scored by (its
    response, the scorer's metric program, its sign). Only the refit scorer is asked (one metric program). refit=False
    raises `_forward_best`'s words. Once per score call; the row numbers are one int32 pass over X's rows."""
    if len(slot[].states) != 1 or slot[].states[0] == 0:
        _forward_best(slot, call, MEMBER_OP_SCORE)  # refit=False: scikit-learn's `_check_refit` words
        return
    var classifier = slot[].kind == META_SEARCH_CLASSIFIER
    var outputs = max(call[].y.cols, 1)
    var k = slot[].classes if classifier and outputs == 1 else 0
    var n = call[].x.rows
    if not call[].y.given():
        raise Error("TypeError: " + _name(slot[].kind) + ".score() missing 1 required positional argument: 'y'")
    if classifier and call[].y.dtype != MEMBER_I32:
        raise Error("member ABI: a classifier search's score takes y as int32 class codes")
    var y = call[].y.data
    var codes = List[Int32]()
    # (a search around this one hands y among the classes that both searches' scorers read, and says how many: the labels this
    # fit never saw have their own codes there; `MselSearchPlan.scored_below`)
    var among = len(slot[].search_from) == 0 and call[].classes > k and call[].classes == (
        slot[].search_kept[0] if len(slot[].search_kept) > 0 else -1)
    if k > 0 and len(slot[].search_kept) == k + 1 and not among:
        # lane w941a: the scorer's words are of more classes than the frozen classifier's: y's codes, which are of the
        # classifier's, become theirs (a label it never saw stays -1)
        _labels_among(slot[].search_kept, -1, y, n, codes)
        y = Int(codes.unsafe_ptr())
    call[].value = _search_state_score(slot, slot[].plans[0], slot[].masks[0], slot[].states[0], call[].x.data, n,
                                       call[].x.cols, call[].x.steps, y, k, outputs)
    _ = len(codes)  # read through its address by the score above
    call[].out_cols = 1


def _search_state_score(slot: _SlotPtr, base: MemberPlan, mask: Int, state: Int, x: Int, n: Int, cols: Int,
                        steps: Int, y: Int, k: Int, outputs: Int) raises -> Float64:
    """THE FITTED UNIT's score (`_score_search`'s body, moved unchanged by lane w550-a2 so RFECV scores each round's
    fitted state with its carrier's scorer, as scikit-learn's `_score(estimator, X_test[:, features], y_test, scorer)`):
    the fitted `state` of plan `base` (mask `mask`) scored on the n x cols float32 rows at `x` and the targets at `y`
    (int32 codes of k classes, or float32) by the fitted search `slot`'s refit scorer (or the member's own score), one
    unit, nothing fitted. Once per scored state."""
    var classifier = slot[].kind == META_SEARCH_CLASSIFIER
    var plan = MselSearchPlan([base.copy()], [mask], x, n, cols, y, k, 0, slot[].glue, slot[].metric)
    _kept_into(slot, k, plan)
    plan.y_dtype = MEMBER_I32 if classifier else MEMBER_F32
    plan.y_cols = outputs
    plan.steps = steps
    plan.class_counts = slot[].out_classes.copy()
    plan.scoring = Int(slot[].words[META_SEARCH_SCORING])
    plan.refit = False
    plan.prefit = state
    # The scorer word groups, read as `_fit_search` reads them (their make_scorer labels codes into
    # `plan.selections`, every group's, so each group's options index them as at the fit); the refit scorer's kept.
    var count = Int(slot[].words[META_SEARCH_COUNT])
    var refit_at = Int(slot[].words[META_SEARCH_REFIT_SCORER]) if count > 0 else 0
    var at = META_SEARCH_WORDS
    for j in range(max(count, 1)):  # small-loop(one word group per scorer)
        var code = 0
        var positive = -1
        var opts = MselScorerOptions()
        at = msel_scorer_group_read(slot[].words, at, code, positive, opts, plan.selections)
        if j != refit_at:
            continue
        if count > 0:
            plan.scorers.append(code)
        plan.positives.append(positive)
        plan.options.append(opts)
    plan.refit_scorer = 0
    plan.cap = slot[].cap
    plan.cluster = slot[].cluster
    plan.label_words = slot[].label_words.copy()
    plan.other = slot[].other.copy()  # lane mf-r9d: the other numeric_mode tier
    # THE ONE GIVEN FOLD: every row of X is its test side (a view of X: one run of rows, never gathered); its train
    # side names the same rows (never fitted: THE FITTED UNIT).
    var rows = List[Int32](length=max(n, 1), fill=Int32(0))
    _ = xt_iota_i32(slot[].glue, Int(rows.unsafe_ptr()), n)
    plan.fold_train_at = [Int(rows.unsafe_ptr())]
    plan.fold_train_n = [n]
    plan.fold_test_at = [Int(rows.unsafe_ptr())]
    plan.fold_test_n = [n]
    var res = msel_search_run(plan)
    _ = len(rows)  # read through its address by the RUN above
    if len(res.scorer_test) == 0 or len(res.scorer_test[0]) == 0 or len(res.scorer_test[0][0]) == 0:
        raise Error("member ABI: a search's score answered no value")
    return res.scorer_test[0][0][0]


def _scorer_pack(slot: _SlotPtr) raises -> List[Float64]:
    """EXPORT `META_BLOCK_SCORER` (lane w720) of a fitted search, or of the search that carries an RFECV's scorer: [own,
    W, the W settings words up to the end of the scorer groups, L, then per label repr its byte count and its bytes, then
    `search_kept`]. `own` 1.0: the one scorer is the class's own score (`MselOtherTier.own_score`). Once per save."""
    var count = Int(slot[].words[META_SEARCH_COUNT])
    var at = META_SEARCH_WORDS
    var sels = List[Int32]()
    for _ in range(max(count, 1)):  # small-loop(one word group per scorer: where the last one ends)
        var code = 0
        var positive = -1
        var opts = MselScorerOptions()
        at = msel_scorer_group_read(slot[].words, at, code, positive, opts, sels)
    var packed: List[Float64] = [1.0 if slot[].other.own_score else 0.0, Float64(at)]
    for i in range(at):  # small-loop(the settings words)
        packed.append(slot[].words[i])
    packed.append(Float64(len(slot[].label_words)))
    for i in range(len(slot[].label_words)):  # small-loop(the labels' reprs, once per save)
        var text = slot[].label_words[i].as_bytes()
        packed.append(Float64(len(text)))
        for j in range(len(text)):  # small-loop(one repr's bytes)
            packed.append(Float64(Int(text[j])))
    for i in range(len(slot[].search_kept)):  # small-loop(a frozen classifier's classes: lane w941a; mostly none)
        packed.append(Float64(slot[].search_kept[i]))
    return packed^


def _scorer_take(slot: _SlotPtr, packed: List[Float64], device: Int) raises:
    """IMPORT of `_scorer_pack`'s words into a search state: its settings words and label reprs, and this library's
    metric entries as the fit's admission resolves them (model_selection/meta_admit_search.mojo `_mint_plan`); `device`
    the estimator's route, whose R^2 entry the fit took. Every count is checked against what is left. Once per loaded
    search, and once per score call of a loaded RFECV."""
    var bad = String("member ABI: a meta member's scorer words are malformed")
    var n = len(packed)
    if n < 3:
        raise Error(bad)
    var held = Int(packed[1])
    if held < META_SEARCH_WORDS or held > n - 3:
        raise Error(bad)
    var words = List[Float64](capacity=held)
    for i in range(held):  # small-loop(the settings words)
        words.append(packed[2 + i])
    var count = Int(words[META_SEARCH_COUNT])
    var refit_at = Int(words[META_SEARCH_REFIT_SCORER])
    if count < 0 or count > held or refit_at < 0 or refit_at >= max(count, 1):
        raise Error(bad)
    var at = 2 + held
    var total = Int(packed[at])
    at += 1
    if total < 0 or total > n - at:
        raise Error(bad)
    var labels = List[String](capacity=total)
    for _ in range(total):  # small-loop(the labels' reprs)
        if at >= n:
            raise Error(bad)
        var size = Int(packed[at])
        at += 1
        if size < 0 or size > n - at:
            raise Error(bad)
        var bytes = List[UInt8](capacity=size)
        for j in range(size):  # small-loop(one repr's bytes)
            bytes.append(UInt8(Int(packed[at + j]) & 255))
        at += size
        labels.append(String(from_utf8=Span(bytes)))
    var kept = List[Int]()  # lane w941a: what is left is [classes, a place among them per class of a frozen classifier]
    for i in range(at, n):  # small-loop(the classifier's classes)
        kept.append(Int(packed[i]))
        if kept[i - at] < 0 or (i > at and kept[i - at] >= kept[0]) or kept[0] > total:
            raise Error(bad)
    var entries = meta_route_entries()
    slot[].search_kept = kept^
    slot[].words = words^
    slot[].label_words = labels^
    slot[].metric = entries.metric
    slot[].cluster = entries.cluster
    var kernel = EntryRef(seam_metrics_r2_host(), 0)
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if device != DEVICE_CPU:
            kernel = EntryRef(seam_metrics_r2_device(), 0)
    var kernels = List[EntryRef]()
    kernels.append(kernel)
    var kernel_ok = List[UInt8]()
    kernel_ok.append(UInt8(1))
    slot[].other.kernels = kernels^
    slot[].other.kernel_ok = kernel_ok^
    slot[].other.own_score = packed[0] != 0.0


def _rfecv_scorer(slot: _SlotPtr) raises -> List[Float64]:
    """An RFECV's scorer words (`_scorer_pack`): a loaded one's as it was loaded, else its cross-validation carrier's
    (base plan 1, the fit's admission). Once per save."""
    if len(slot[].scorer_words) > 0:
        return slot[].scorer_words.copy()
    var cplan = slot[].base_plans[1].copy()
    var carrier = member_new(cplan)
    var packed = List[Float64]()
    try:
        packed = _scorer_pack(_SlotPtr(unsafe_from_address=_held(carrier.state)))
    finally:
        member_free(cplan, carrier)
    return packed^


def _import_search(slot: _SlotPtr, words: _F64P, count: Int) raises:
    """IMPORT `META_BLOCK_SEARCH` (`_fit_search`'s layout), after
    `META_BLOCK_NESTED`: the best candidate's plan becomes the one nested
    plan."""
    if count < META_SEARCH_HEAD:
        raise Error("member ABI: a search member's words are malformed")
    var best = Int(words[unsafe_offset=0])
    # A ONE-CANDIDATE plan (lane META-SAVE: a search made by name and not fitted here, whose one candidate is the
    # base the fitted best was cloned from, as the Python serving plan's is) takes the fit's best index as it is:
    # the words keep it (best_index_, cv_results_), the nested state imported before is the refitted best
    var imported = List[Float64](capacity=count)
    for i in range(count):  # small-loop(the imported search words)
        imported.append(words[unsafe_offset=i])
    var at = best
    if len(slot[].base_plans) > 1:
        # lane w28-compose: a halving search's best is a row (iteration, candidate); its plan slot
        var halving_at = msel_halving_fitted_at(imported)
        if halving_at >= 0 and best >= 0:
            at = msel_halving_slot(imported, halving_at, best)
    if best >= len(slot[].base_plans) and len(slot[].base_plans) == 1:
        at = 0
    if best < 0 or at >= len(slot[].base_plans):
        raise Error("member ABI: a search member's best candidate is not one of its candidates")
    slot[].search_words = imported^
    slot[].plans = [slot[].base_plans[at].copy()]
    slot[].masks = [slot[].base_masks[at]]


def _outputs_search(call: _CallPtr, first: MemberPlan, classes: Int) raises:
    """A search's outputs before a fit: its first candidate's (every
    candidate is the same estimator class)."""
    var plan = first.copy()
    plan.classes = classes
    var asked = call[].flags
    call[].out_cols = member_outputs(plan, asked, max(call[].x.cols, 1), max(call[].y.cols, 1))
    call[].out_dtype = member_output_dtype(plan, asked, max(call[].x.cols, 1), max(call[].y.cols, 1),
                                           MEMBER_DTYPE_UNSAID)
    call[].classes = classes


# ------------------------------------------------------------ THE MULTI-OUTPUT KIND (lane mf-search4)


#: THE UNIT CLASSES of a public MultiOutputClassifier FIT (lane L7d, wave 6): the family-local meaning of
#: `call.params` / `call.param_count` of a META_MULTI_CLASSIFIER FIT: `param_count` is META_MULTI_HELD_FIT and
#: `params` the address of ONE `MetaMultiHeld` the caller filled. Its UNPACK read each output's classes on the
#: fit's rows (core/member_unit_classes.mojo `member_unit_classes` at the row draw, the door's
#: `_fit_units_drawn` pass, moved unchanged), re-coded a lacking output's codes onto the classes it holds (its
#: column in THE COLUMN TABLE is the re-coded one, its count in `class_counts` the held count) and admitted the
#: base over those labels (a class_weight dict is read over them). The FIT then makes no second cover pass
#: (`skip_lacking`) and keeps each unit's held codes (`unit_held`, exported in META_BLOCK_DRAWS) for the PACK,
#: which labels the unit's member with them, as the door's set packed it.
comptime META_MULTI_HELD_FIT = 2


struct MetaMultiHeld(Movable):
    """THE UNIT CLASSES the public MultiOutputClassifier fit's UNPACK read (`META_MULTI_HELD_FIT`): per output
    the ensemble codes its rows hold, ascending, when they lack one (else empty: every class)."""
    var held: List[List[Int32]]

    def __init__(out self, var held: List[List[Int32]]):
        self.held = held^


def _multi_held_call(slot: _SlotPtr, call: _CallPtr) -> Bool:
    """A META_MULTI_CLASSIFIER FIT whose caller read THE UNIT CLASSES (`META_MULTI_HELD_FIT`)."""
    return (slot[].kind == META_MULTI_CLASSIFIER and call[].params != 0
            and call[].param_count == META_MULTI_HELD_FIT)


def _fit_multi(slot: _SlotPtr, call: _CallPtr) raises:
    """`MultiOutputClassifier.fit` / `MultiOutputRegressor.fit`: one unit
    of the base per output (THE 2-D y: column j of the caller's rows x
    outputs targets, with output j's class count for a classifier), fitted
    as ONE member set, the sample weights handed to every unit. THE UNIT
    CLASSES (`META_MULTI_HELD_FIT`, lane L7d wave 6): the caller read each
    output's classes; no cover pass is made here, each unit keeps them."""
    var classifier = slot[].kind == META_MULTI_CLASSIFIER
    var n = call[].x.rows
    var d = call[].x.cols
    var outputs = call[].y.cols
    if len(slot[].base_plans) == 0:
        # A RIDGE-ONLY plan (`_new`): its base is fitted by THE ONE-PROGRAM RIDGE only.
        raise Error("member ABI: a MultiOutputRegressor member admitted for its one-program ridge fits no "
                    + "output unit")
    if outputs < 1:
        raise Error("member ABI: a " + _name(slot[].kind) + " member needs at least one output")
    if len(slot[].base_plans) > 1 and len(slot[].base_plans) != outputs:
        raise Error("member ABI: a MultiOutputClassifier member admitted with one plan per output is fitted on "
                    + "as many outputs")
    var given_held = _multi_held_call(slot, call)
    var held = List[List[Int32]](capacity=outputs)
    if given_held:
        var h = MutPointer[MetaMultiHeld, MutUntrackedOrigin](unsafe_from_address=call[].params)
        if len(h[].held) != outputs:
            raise Error("member ABI: a MultiOutputClassifier member's unit classes need one list per output")
        for j in range(outputs):  # driver-loop: over the outputs (their held codes, a few words each)
            held.append(h[].held[j].copy())
    else:
        for _ in range(outputs):  # driver-loop: over the outputs (every class held)
            held.append(List[Int32]())
    var counts = List[Int](length=outputs, fill=0)
    if classifier:
        if call[].class_counts != 0:
            var given = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].class_counts)
            for j in range(outputs):  # small-loop(the outputs' class counts)
                counts[j] = given[unsafe_offset=j]
        elif outputs == 1:
            counts[0] = call[].classes
        else:
            raise Error("member ABI: a MultiOutputClassifier member needs each output's class count at fit")
        for j in range(outputs):  # small-loop(the outputs' class counts)
            if counts[j] < 1:
                raise Error("member ABI: a MultiOutputClassifier member needs each output's class count at fit")
    _expand(slot, outputs)
    slot[].targets = List[List[Int32]](capacity=outputs)
    var columns = List[Int](length=outputs, fill=0)
    # THE COLUMN TABLE (MEMBER_Y_COLUMNS, lane 7 wave 5: the public MultiOutput fits): y is the caller's
    # per-output columns (each `n` words, at the base rows of a fold), read in place as the public door's member
    # set read its per-output targets; nothing is copied. They live through the FIT and the caller's PACK and
    # adoption (an adopted state owns its rows, `member_held_adopt`; any other nested state is freed with this
    # state before the caller lets the columns go).
    var table = (call[].flags & MEMBER_Y_COLUMNS) != 0
    if table:
        var given_columns = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].y.data)
        for j in range(outputs):  # small-loop(the outputs' column addresses)
            columns[j] = given_columns[unsafe_offset=j]
    else:
        # the outputs' columns one after another in one block (the core's converter; lane w973: was a loop of its own):
        # 4-byte words of either element type, as bits
        slot[].targets.append(List[Int32](length=max(n * outputs, 1), fill=Int32(0)))
        var block = Int(slot[].targets[0].unsafe_ptr())
        member_convert(call[].y.data, MEMBER_I32, outputs, block, MEMBER_I32, n, outputs, True)
        for j in range(outputs):  # small-loop(the outputs' column addresses)
            columns[j] = block + 4 * j * n
    var weights = call[].weights.data if call[].weights.given() else 0
    # THE GIVEN y per output (lane mf-tail5): a regressor base that reads it
    # fits output j with column j of the given y (float64 words, one parallel
    # pass); none is made for a base that does not read it.
    var given_cols = List[Float64]()  # (one block, an output's column after another)
    var given_src = slot[].fit_given
    var given_kind = slot[].fit_given_dtype
    # Under THE COLUMN TABLE the given y is a table too (core/member_abi.mojo MEMBER_Y_COLUMNS): output j's
    # float64 column, read in place (the public door gathered it per output, as its caller did here).
    var given_table = List[Int]()
    if (table and not classifier and given_src != 0 and given_kind == MEMBER_F64 and len(slot[].base_masks) > 0
            and (slot[].base_masks[0] & MEMBER_READS_Y_GIVEN) != 0):
        var given_columns = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=given_src)
        for j in range(outputs):  # small-loop(the outputs' given column addresses)
            given_table.append(given_columns[unsafe_offset=j])
    elif (not table and not classifier and given_src != 0 and len(slot[].base_masks) > 0
            and (slot[].base_masks[0] & MEMBER_READS_Y_GIVEN) != 0):
        given_cols = List[Float64](length=max(n * outputs, 1), fill=0.0)
        member_convert(given_src, given_kind if given_kind == MEMBER_I64 or given_kind == MEMBER_I32 else MEMBER_F64,
                       outputs, Int(given_cols.unsafe_ptr()), MEMBER_F64, n, outputs, True)
    # lane w983: each output's estimator below which a step reads y as numbers is told its own output's
    var valued = classifier and values_form(slot[].base_plans[0])
    var numbers = slot[].pipe_label_values.copy()
    var number_at = 0
    # THE INDEXED ROWS (lane vdf-meta2): with a row index `n` is the base's rows (the target columns are
    # addressed as y) and each output's unit draws the index.
    var run = _set_of_call(slot, call, MEMBER_I32 if classifier else MEMBER_F32)
    # THE UNIT CLASSES: the caller read every unit's classes (the door's set's `skip_lacking`).
    # Lane w965a: nor is one asked of a search over a frozen classifier, whose classes need not be the output's
    # Lane w973: nor of one that reads -1 as no label, whose rows of it have the code -1 (each output's codes hold every
    # one of its classes: the admission encoded them from the output's own labels)
    run.skip_lacking = given_held or (classifier and (_unit_keeps_classes(slot[].base_plans[0])
                                                      or _semi_unit(slot[].base_plans[0])))
    # (lane w974) told where the label -1 stands in each output: each output's estimator that asks it is told its own
    var tells = classifier and len(slot[].kepts) == outputs and kept_form(slot[].base_plans[0]) != KEPT_NONE
    # (lane w1001) and which classes of its admission each output's rows hold, for a search over that output
    var told_places = List[List[Int32]]()
    if classifier and len(slot[].held_told) > 2 and slot[].held_told[0] == 0 and held_form(slot[].base_plans[0]):
        told_places = meta_told_places(slot[].held_told)
    for j in range(outputs):  # driver-loop: over the outputs (admission into the set, once each)
        if valued:
            var own = List[Float32]()  # (none: a fit on codes, which are the numbers)
            for c in range(counts[j] if len(numbers) >= number_at + counts[j] else 0):  # small-loop(the output's classes)
                own.append(numbers[number_at + c])
            number_at += counts[j]
            slot[].pipe_label_values = own^
        _add(slot, run, j, counts[j], columns[j], weights, _draw(call), _draw_count(call))
        if tells:
            meta_kept_tell(run.plans[j], [slot[].kepts[j].copy()])
        if len(told_places) == outputs and len(slot[].search_from) == outputs:
            meta_held_tell(run.plans[j], slot[].search_from[j], -1, told_places[j])
        if len(given_table) > 0:
            run.given_target(given_table[j], MEMBER_F64)
        elif len(given_cols) > 0:
            run.given_target(Int(given_cols.unsafe_ptr()) + 8 * j * n, MEMBER_F64)
    # THE COLUMN PINS (audit A7b, wave 5; core/member_abi.mojo MEMBER_Y_COLUMNS): under the column table a
    # nonzero `y_pin` is one token per column, offered to output j's unit by THE PIN RULE (`_scope_offers`, as
    # `_offer_scope` offers X's), as the public door's member set offered each unit its target's own reference
    # (a forest keeps its labels on the device only with it). A token a nested cache took is zeroed in the
    # caller's table, which returns the rest. `_offer_scope` offers the generic y token to no unit here (no
    # unit's target is `y.data`, the table).
    var column_pins = 0
    if table and call[].y_pin != 0 and call[].scope != MEMBER_SCOPE_NONE:
        column_pins = call[].y_pin
        var offers = _scope_offers(slot, outputs)
        var tokens = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=column_pins)
        for j in range(outputs):  # small-loop(the outputs' column tokens)
            if offers[j] != UInt8(0):
                run.y_pin_tokens[j] = tokens[unsafe_offset=j]
    try:
        _fit_offered(slot, run, call, 1)
    finally:
        if column_pins != 0:
            var taken = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=column_pins)
            for j in range(outputs):  # small-loop(the outputs' column tokens)
                if j < len(run.y_taken) and run.y_taken[j] != UInt8(0):
                    taken[unsafe_offset=j] = 0
    _ = len(given_cols)  # read through their addresses by the fits above
    _ = len(given_table)
    _ = len(columns)
    slot[].states = List[Int](length=outputs, fill=0)
    _keep_states(slot, run, 0)
    slot[].out_classes = counts^
    slot[].unit_held = held^
    slot[].classes = 0


def _partial_fit_units(slot: _SlotPtr, call: _CallPtr) raises:
    """w520-s2 (scikit-learn 1.9.1 sklearn/multiclass.py OneVsRestClassifier.partial_fit and sklearn/multioutput.py
    _MultiOutputEstimator.partial_fit): one more batch for every unit, each unit the base's own MEMBER_OP_PARTIAL_FIT
    over its state, kept between calls. The first call (an unfitted state) makes the units from the base plan, new and
    unfitted (`_expand`, `member_new`): OneVsRest one per class (one for two classes), MultiOutput one per output.
    Every call hands unit u its target: OneVsRest the indicator codes of class u (`xt_indicator_codes`, the fit's
    native indicator; for two classes the codes themselves), MultiOutput column u of y (each output's class count for
    a classifier, `call.class_counts`, or `call.classes` for one output). The first call's class count (OneVsRest) or
    output count is kept and a later batch of another is refused in words. sample_weight goes to every unit of a
    MultiOutput (OneVsRest takes none, as its fit). A driver loop over the units; one column gather per output (a
    parallel pass), nothing per row beyond it. Bits: each unit's are its own partial_fit's."""
    var name = _name(slot[].kind)
    var kind = slot[].kind
    if len(slot[].base_masks) == 0 or (slot[].base_masks[0] & MEMBER_CAN_PARTIAL_FIT) == 0:
        raise Error("AttributeError: This '" + name + "' has no attribute 'partial_fit'")
    if not call[].x.dense_host(MEMBER_F32):
        raise Error("TypeError: a " + name + " member reads X as dense host float32 rows")
    var n = call[].x.rows
    var classifier = _classifier_kind(kind)
    var y_dtype = MEMBER_I32 if classifier else MEMBER_F32
    var outputs = call[].y.cols if call[].y.given() else 0
    if not call[].y.dense_host(y_dtype) or call[].y.rows != n or outputs < 1:
        raise Error("TypeError: a " + name + " member reads y as dense host rows of "
                    + (String("int32 class codes") if classifier else String("float32 targets")))
    if kind == META_OVR and outputs != 1:
        raise Error("ValueError: y should be a 1d array, got an array of shape (" + String(n) + ", " + String(outputs)
                    + ") instead.")
    if call[].weights.given() and kind == META_OVR:
        raise Error("TypeError: a " + name + " member's partial_fit takes no sample weights")
    var k = call[].classes
    var units = outputs
    var counts = List[Int](length=outputs, fill=0)
    if kind == META_OVR:
        if k < 2:
            raise Error("ValueError: OneVsRestClassifier.partial_fit needs at least two classes: pass classes= on "
                        + "the first call")
        if slot[].fitted and k != slot[].classes:
            raise Error("ValueError: Mini-batch contains " + String(k) + " classes where the first partial_fit had "
                        + String(slot[].classes))
        units = 1 if k == 2 else k
    elif classifier:
        if call[].class_counts != 0:
            var given = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].class_counts)
            for j in range(outputs):  # small-loop(the outputs' class counts)
                counts[j] = given[unsafe_offset=j]
        elif outputs == 1:
            counts[0] = k
        for j in range(outputs):  # small-loop(the outputs' class counts)
            if counts[j] < 1:
                raise Error("member ABI: a MultiOutputClassifier member needs each output's class count at "
                            + "partial_fit")
    if slot[].fitted and len(slot[].states) != units:
        raise Error("ValueError: " + name + ".partial_fit was given " + String(units) + " outputs where the first "
                    + "call had " + String(len(slot[].states)))
    if not slot[].fitted:
        _drop_states(slot)
        _expand(slot, units)
        slot[].states = List[Int](length=units, fill=0)
        for u in range(units):  # driver-loop: over the units (one new unfitted state each)
            var made = member_new(slot[].plans[u])
            slot[].states[u] = made.state
    # the targets: OneVsRest's indicators (k > 2) or MultiOutput's columns (several outputs), allocated once
    var y = call[].y.data
    var targets = List[List[Int32]]()
    if kind == META_OVR and k > 2:
        for j in range(k):  # driver-loop: over the classes (one native indicator each)
            var yj = List[Int32](length=max(n, 1), fill=Int32(0))
            _ = xt_indicator_codes(slot[].glue, y, Int(yj.unsafe_ptr()), 0, n, j)
            targets.append(yj^)
    elif kind != META_OVR and outputs > 1:
        # the outputs' columns one after another in one block, as `_fit_multi`'s
        targets.append(List[Int32](length=max(n * outputs, 1), fill=Int32(0)))
        member_convert(y, MEMBER_I32, outputs, Int(targets[0].unsafe_ptr()), MEMBER_I32, n, outputs, True)
    for u in range(units):  # driver-loop: over the units (one PARTIAL_FIT each)
        var unit = member_call_of(slot[].plans[u], slot[].states[u])
        # (lane w695) a PARTIAL_FIT reads no NEW words: its unit state holds them, as a direct call's state does (a leaf
        # made by name has an empty plan). The unit plan's words reached GaussianNB as its "previous state" word list
        # ("partial_fit takes no words, or one: the previous state": the first verify run, local-units-r9,
        # identity.nested-meta.ovr-partial-fit). Two stores per unit call
        unit.params = 0
        unit.param_count = 0
        unit.x = call[].x
        var target = y
        if len(targets) > 0:
            target = Int(targets[u].unsafe_ptr()) if kind == META_OVR else Int(targets[0].unsafe_ptr()) + 4 * u * n
        unit.y = MemberMatrix(target, n, 1, y_dtype)
        unit.classes = 2 if kind == META_OVR else (counts[u] if classifier else 0)
        if call[].weights.given():
            unit.weights = call[].weights
        _ = member_call(slot[].plans[u].member, MEMBER_OP_PARTIAL_FIT, unit)
    _ = len(targets)  # read by the units' partial fits through their addresses
    slot[].features = call[].x.cols
    if kind == META_OVR:
        slot[].classes = k
    else:
        slot[].classes = 0
        if classifier:
            slot[].out_classes = counts^
    _nested_outputs(slot)
    slot[].fitted = True


#: THE ONE-PROGRAM RIDGE of a public MultiOutputRegressor FIT (lane typed-core-L7, wave 5): the family-local
#: meaning of `call.params` / `call.param_count` of a META_MULTI_REGRESSOR FIT (a META FIT reads no params
#: otherwise): `param_count` is META_MULTI_RIDGE_FIT and `params` the address of ONE `MetaMultiRidge` the
#: caller filled. The FIT then runs every output in one ridge program of the estimators image (the public
#: door's `_multioutput_ridge_fit` / `_ridge_store_fit` RUN, moved here unchanged) instead of one nested
#: unit per output.
comptime META_MULTI_RIDGE_FIT = 1


struct MetaMultiRidge(Movable):
    """What the public MultiOutputRegressor fit's UNPACK resolved for its one-program ridge (FAST and Apple
    builds, a plain Ridge base, no sample weights; bindings/trees_public_meta_door.mojo
    `_ridge_multi_entry`, read once per fit): the estimators image's ridge multi entry (`key`), its
    resident store's transport entry when the image has one (`store`, `has_store`), the targets (float32
    n x m at `y`, the fit's own rows: a fold's rows, never its base's), the base's alpha and intercept
    choice, and the four outputs the caller allocated and publishes in its PACK (float32 x_mean[d],
    coef[m x d], y_mean[m], icpt[m]), written in place as the door's RUN wrote them.

    `gil` (wave 7b lane MSE-D): THE GIL HOOKS. Held: the caller called the FIT with the GIL held, and the FIT
    releases it only around the four programs (`ridge_multi_fit_run`), as the public door at f2ed0dbf1e did
    (`_multioutput_ridge_fit`); the fold's store take or gather runs with it held, as the door's
    `_ridge_store_take` / `_gather` did. Default: not held (the caller chose the window)."""
    var key: EntryRef
    var store: EntryRef
    var has_store: Bool
    var y: Int
    var m: Int
    var alpha: Float64
    var intercept: Bool
    var x_mean: Int
    var coef: Int
    var y_mean: Int
    var icpt: Int
    var gil: MemberGilHooks

    def __init__(out self, key: EntryRef, y: Int, m: Int, alpha: Float64, intercept: Bool):
        self.key = key
        self.store = entry_ref_unresolved()
        self.has_store = False
        self.y = y
        self.m = m
        self.alpha = alpha
        self.intercept = intercept
        self.x_mean = 0
        self.coef = 0
        self.y_mean = 0
        self.icpt = 0
        self.gil = MemberGilHooks()


def _multi_ridge_call(slot: _SlotPtr, call: _CallPtr) -> Bool:
    """A META_MULTI_REGRESSOR FIT that carries THE ONE-PROGRAM RIDGE (`META_MULTI_RIDGE_FIT`)."""
    return (slot[].kind == META_MULTI_REGRESSOR and call[].params != 0
            and call[].param_count == META_MULTI_RIDGE_FIT)


def _widen_rows(draw: Int, n: Int) -> List[Int64]:
    """The `n` int32 row numbers at `draw` as int64 (the door's `_index_i64` widening of a fold's rows, which
    the store's take reads), row tasks across the host cores."""
    var wide = List[Int64](length=max(n, 1), fill=Int64(0))
    var wide_at = Int(wide.unsafe_ptr())
    var tasks = max(1, min(n, native_unit_cores()))
    var per = (n + tasks - 1) // tasks

    def _widen(t: Int) {imm draw, imm wide_at, imm n, imm per}:
        var src = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=draw)
        var dst = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=wide_at)
        for i in range(t * per, min(n, t * per + per)):
            dst[unsafe_offset=i] = Int64(src[unsafe_offset=i])

    if n > 0:
        host_parallelize(_widen, tasks, n)
    return wide^


def meta_ridge_store_take(store: EntryRef, x: Int, base_rows: Int, d: Int, draw: Int, n: Int, scope: Int,
                          pin: Int, mut kept: Bool) -> Int:
    """THE FOLD FROM THE STORE (lane vdf-meta5; the public door's `_ridge_store_take`, moved here as the
    one body: the META FIT's ridge route and the public door's ridge predict both call it): a
    model-selection fold's rows (`draw`: n int32 row numbers of the base at `x`, base_rows x d) in the
    estimators store: the WHOLE base kept once per `scope` in the scope's "estimators" cache, then the
    fold's rows taken on the device into a fresh slot, whose id the caller frees. THE PIN RULE: `pin` is
    the caller's one reference on the base's owner; `kept` is set when the cache took it. -1 when the store
    refuses (the caller gathers the fold as before). Never raises."""
    var slot_id = -1
    kept = False
    try:
        var wide = _widen_rows(draw, n)
        # HELD (lane gd-device-store): the cached whole X is not freed under the gather.
        var held = arena_scope_store_hold(scope, store, String("estimators"), x, base_rows * d, pin)
        kept = held.pinned
        try:
            slot_id = arena_store_take_rows(store, held.store_id, d, Int(wide.unsafe_ptr()), n)
        except:
            slot_id = -1
        _ = len(wide)  # read through its address above
        try:
            arena_cache_unhold(held)
        except:
            if slot_id >= 0:
                try:
                    arena_cache_free(store, slot_id)
                except:
                    pass
            slot_id = -1
    except:
        slot_id = -1
    return slot_id


def _fit_multi_ridge(slot: _SlotPtr, call: _CallPtr) raises:
    """THE ONE-PROGRAM RIDGE (`META_MULTI_RIDGE_FIT`; the public door's RUN, moved here unchanged): every
    output's ridge in one program of the estimators image over X: the caller's whole X, or a fold read in
    place (an int32 host row index into the base X): its rows taken in the estimators store when the
    caller holds a resident scope and the image has a store (`_ridge_store_take`; the four programs read
    that slot, X never uploaded again), else gathered once by the x_trees glue (`xt_gather_f32`, as the
    door's `_gather`). The outputs are the caller's buffers (`MetaMultiRidge`); the scratch (the column sums
    and float64 means, and the centered X off the store route, with an intercept) is this call's, as the
    door's. This state keeps nothing fitted: the caller publishes the outputs and frees it."""
    var r = MutPointer[MetaMultiRidge, MutUntrackedOrigin](unsafe_from_address=call[].params)
    if _refused_first(slot):
        raise Error(slot[].refusal.copy())
    if not call[].x.dense_host(MEMBER_F32):
        raise Error("TypeError: a MultiOutputRegressor member reads X as a dense host float32 view")
    var indexed = _index_given(call)
    if indexed and not call[].row_index.dense_host(MEMBER_I32):
        raise Error("TypeError: a MultiOutputRegressor member's one-program ridge reads an int32 host row index")
    var base_rows = call[].x.rows
    var d = call[].x.cols
    var n = call[].row_index.rows if indexed else base_rows
    _drop_states(slot)
    slot[].fitted = False
    slot[].features = d
    var request = RidgeMultiFit(call[].x.data, r[].y, n, d, r[].m, r[].alpha, r[].intercept)
    request.x_mean = r[].x_mean
    request.coef = r[].coef
    request.y_mean = r[].y_mean
    request.icpt = r[].icpt
    # The centering scratch, only with an intercept (`_column_means`, `_center`).
    var sums = List[Float64]()
    var means64 = List[Float64]()
    if r[].intercept:
        sums = List[Float64](length=max(d, 1), fill=0.0)
        means64 = List[Float64](length=max(d, 1), fill=0.0)
        request.sums = Int(sums.unsafe_ptr())
        request.means64 = Int(means64.unsafe_ptr())
    var gathered = List[Float32]()
    if indexed:
        if r[].has_store and call[].scope != MEMBER_SCOPE_NONE:
            var kept = False
            var slot_id = meta_ridge_store_take(r[].store, call[].x.data, base_rows, d, call[].row_index.data, n,
                                                call[].scope, call[].pin, kept)
            if kept:
                call[].pin_kept = 1
            if slot_id >= 0:
                request.x = 0
                request.slot = slot_id
                try:
                    # THE GIL HOOKS: the four programs with the GIL released, the take above with it held.
                    var store_state = r[].gil.release()
                    try:
                        ridge_multi_fit_run(r[].key, request)
                    finally:
                        r[].gil.reacquire(store_state)
                finally:
                    try:
                        arena_cache_free(r[].store, slot_id)
                    except:
                        pass
                _ = len(sums)  # read through their addresses by the programs above
                _ = len(means64)
                return
        # The fold gathered once (the store refused, or no store / no scope), as the door's `_gather`.
        var columns = List[Int32](length=max(d, 1), fill=Int32(0))
        if d > 0:
            _ = xt_iota_i32(slot[].glue, Int(columns.unsafe_ptr()), d)
        gathered = List[Float32](length=max(n * d, 1), fill=0.0)
        gather_view_f32(slot[].glue, call[].x.data, base_rows, d, call[].row_index.data, n, Span(columns), d, gathered)
        request.x = Int(gathered.unsafe_ptr())
    var work = List[Float32]()
    if r[].intercept:
        work = List[Float32](length=max(n * d, 1), fill=0.0)
        request.work = Int(work.unsafe_ptr())
    # THE GIL HOOKS: the four programs with the GIL released, the fold's gather above with it held.
    var run_state = r[].gil.release()
    try:
        ridge_multi_fit_run(r[].key, request)
    finally:
        r[].gil.reacquire(run_state)
    _ = len(sums)  # keep the scratch alive through the programs above
    _ = len(means64)
    _ = len(work)
    _ = len(gathered)


def _multi_dtype(slot: _SlotPtr) -> Int:
    """The element type of a multi-output predict: int32 codes for the
    classifier, the base's own float type for the regressor (float64 where any
    output's member answers it: the outputs' searches may keep unlike ones)."""
    if slot[].kind == META_MULTI_CLASSIFIER:
        return MEMBER_I32
    for j in range(len(slot[].pred_dtype)):  # small-loop(the outputs)
        if slot[].pred_dtype[j] == MEMBER_F64:
            return MEMBER_F64
    return MEMBER_F32


def _multi_outputs(slot: _SlotPtr, rows: VoteRows, dtype: Int, dst: Int) raises:
    """Each output's member predict over `rows`, column j of the dense
    rows x outputs `dst` (`dtype`), one task per output on the host workers
    when every unit is GIL-free, else one after the other."""
    var outputs = len(slot[].states)
    var n = rows.n
    var bufs = List[Int64](length=max(outputs * n, 1), fill=Int64(0))  # 8 bytes an element: room for any answer dtype
    var bufs_at = Int(bufs.unsafe_ptr())
    var buf_at = List[Int](length=max(outputs, 1), fill=0)
    for j in range(outputs):  # small-loop(the outputs: where each one's answers go)
        buf_at[j] = bufs_at + 8 * j * n
    var failed = List[UInt8](length=max(outputs, 1), fill=UInt8(0))
    var errors = List[String](length=max(outputs, 1), fill=String(""))
    var slot_at = Int(slot)
    var bufs_list = Int(buf_at.unsafe_ptr())
    var failed_at = Int(failed.unsafe_ptr())
    var errors_at = Int(errors.unsafe_ptr())
    var x = rows.x
    var d = rows.d
    # THE INDEXED ROWS (lane vdf-meta2): the words of `rows`, rebuilt in each task (`_rows_again`).
    var base_rows = rows.base_rows
    var index = rows.index
    var scope = rows.scope
    var pin = rows.pin
    var took = rows.took

    def _one(j: Int) {imm slot_at, imm bufs_list, imm failed_at, imm errors_at, imm x, imm d, imm n,
                       imm base_rows, imm index, imm scope, imm pin, imm took}:
        var s = _SlotPtr(unsafe_from_address=slot_at)
        var buf = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=bufs_list)[unsafe_offset=j]
        try:
            var pd = s[].pred_dtype[j]
            var inner = member_call_staged(s[].plans[j], s[].states[j])  # its call words (lane nested-meta)
            var at = _rows_again(x, base_rows, d, index, n, scope, pin, took)
            vote_rows_point(inner, at)
            inner.dst = MemberMatrix(buf, n, 1, pd)
            vote_rows_call(s[].plans[j], MEMBER_OP_PREDICT, inner, at)
        except error:
            MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=failed_at)[unsafe_offset=j] = UInt8(1)
            MutPointer[String, MutUntrackedOrigin](unsafe_from_address=errors_at)[unsafe_offset=j] = String(error)

    if _all(slot[].masks, MEMBER_GIL_FREE):
        var work = outputs * member_answer_work(slot[].plans[0].family, slot[].plans[0].params, n, d,
                                                slot[].plans[0].classes) if outputs > 0 else 0
        host_parallelize(_one, outputs, work)
    else:
        for j in range(outputs):  # driver-loop: over the outputs (THE GIL RULE: kinds that are not GIL-free)
            _one(j)
    for j in range(outputs):  # driver-loop: over the outputs (the first refusal, in output order)
        if failed[j] != UInt8(0):
            raise Error(errors[j])
    # the answers as rows x outputs in `dtype`: one pass of the core's converter, an output a task (lane w973: was a loop
    # here), where the outputs' members answer one element type
    var alike = True
    for j in range(1, outputs):  # small-loop(the outputs)
        alike = alike and slot[].pred_dtype[j] == slot[].pred_dtype[0]
    if alike and outputs > 0:
        var said = slot[].pred_dtype[0]
        var wide = said == MEMBER_F64 or said == MEMBER_I64
        member_convert(bufs_at, said, n if wide else 2 * n, dst, dtype, outputs, n, True)
    elif n > 0:
        # (searches whose best members answer float32 and float64: each output converted first)
        var size = 8 if dtype == MEMBER_F64 else 4
        var block = List[Int64](length=(n * outputs * size + 7) // 8, fill=Int64(0))
        var block_at = Int(block.unsafe_ptr())
        for j in range(outputs):  # driver-loop: over the outputs
            member_convert(buf_at[j], slot[].pred_dtype[j], 1, block_at + j * n * size, dtype, n, 1, False)
        member_convert(block_at, dtype, n, dst, dtype, outputs, n, True)
        _ = len(block)
    _ = len(bufs)
    _ = len(buf_at)


def _multi_proba_width(slot: _SlotPtr) -> Int:
    """THE MULTI-OUTPUT PROBABILITIES (lane mf-tail5): the columns of one
    predict_proba row, every output's classes in turn (0: an output's
    member has none)."""
    var total = 0
    for j in range(len(slot[].proba_cols)):  # small-loop(the outputs)
        if slot[].proba_cols[j] <= 0:
            return 0
        total += slot[].proba_cols[j]
    return total


def _proba_multi(slot: _SlotPtr, call: _CallPtr) raises:
    """MultiOutputClassifier.predict_proba (lane mf-tail5): scikit-learn's
    list of per-output (n, classes_j) arrays as ONE block, output j's member
    proba in columns `sum(proba_cols[:j]) ..` of the dense host float64 rows
    x `_multi_proba_width` `dst` (each output's own classes, in its member's
    order); the caller's PACK cuts the list. One task per output when every
    member is GIL-free."""
    var name = _name(slot[].kind)
    var width = _multi_proba_width(slot)
    if width == 0:
        member_unsupported(name, MEMBER_OP_PREDICT_PROBA)
    var rows = _rows(slot, call, name)
    var n = rows.n
    if not call[].dst.dense_host(MEMBER_F64) or call[].dst.rows != n or call[].dst.cols != width:
        raise Error("TypeError: a " + name + " member writes predict_proba as dense host float64 rows x "
                    + String(width) + " (every output's classes)")
    var outputs = len(slot[].states)
    var offsets = List[Int](length=max(outputs, 1), fill=0)
    for j in range(1, outputs):  # small-loop(the outputs' first columns)
        offsets[j] = offsets[j - 1] + slot[].proba_cols[j - 1]
    var bufs = List[List[Float64]](capacity=outputs)
    var buf_at = List[Int](length=max(outputs, 1), fill=0)
    for j in range(outputs):  # driver-loop: over the outputs (their probability buffers)
        bufs.append(List[Float64](length=max(n * slot[].proba_cols[j], 1), fill=0.0))
        buf_at[j] = Int(bufs[j].unsafe_ptr())
    var failed = List[UInt8](length=max(outputs, 1), fill=UInt8(0))
    var errors = List[String](length=max(outputs, 1), fill=String(""))
    var slot_at = Int(slot)
    var bufs_list = Int(buf_at.unsafe_ptr())
    var failed_at = Int(failed.unsafe_ptr())
    var errors_at = Int(errors.unsafe_ptr())
    var x = rows.x
    var d = rows.d
    # THE INDEXED ROWS (lane vdf-meta2): the words of `rows`, rebuilt in each task (`_rows_again`).
    var base_rows = rows.base_rows
    var index = rows.index
    var scope = rows.scope
    var pin = rows.pin
    var took = rows.took

    def _one(j: Int) {imm slot_at, imm bufs_list, imm failed_at, imm errors_at, imm x, imm d, imm n,
                       imm base_rows, imm index, imm scope, imm pin, imm took}:
        var s = _SlotPtr(unsafe_from_address=slot_at)
        var buf = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=bufs_list)[unsafe_offset=j]
        try:
            var pd = s[].proba_dtype[j]
            var cols = s[].proba_cols[j]
            var inner = member_call_staged(s[].plans[j], s[].states[j])  # its call words (lane nested-meta)
            var at = _rows_again(x, base_rows, d, index, n, scope, pin, took)
            vote_rows_point(inner, at)
            inner.dst = MemberMatrix(buf, n, cols, pd)
            vote_rows_call(s[].plans[j], MEMBER_OP_PREDICT_PROBA, inner, at)
        except error:
            MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=failed_at)[unsafe_offset=j] = UInt8(1)
            MutPointer[String, MutUntrackedOrigin](unsafe_from_address=errors_at)[unsafe_offset=j] = String(error)

    if _all(slot[].masks, MEMBER_GIL_FREE):
        var work = outputs * member_answer_work(slot[].plans[0].family, slot[].plans[0].params, n, d,
                                                slot[].plans[0].classes) if outputs > 0 else 0
        host_parallelize(_one, outputs, work)
    else:
        for j in range(outputs):  # driver-loop: over the outputs (THE GIL RULE: kinds that are not GIL-free)
            _one(j)
    for j in range(outputs):  # driver-loop: over the outputs (the first refusal, in output order)
        if failed[j] != UInt8(0):
            raise Error(errors[j])
    for j in range(outputs):  # driver-loop: over the outputs (each one's columns of the answer, by the core's converter)
        member_convert_columns(buf_at[j], slot[].proba_dtype[j], call[].dst.data + 8 * offsets[j], width, n,
                               slot[].proba_cols[j])
    _ = len(bufs)


# (lane W2-CORE, audit-p3-e0b SHARED NEED F5: `_multi_decode_guard` and its two calls are gone: the host door decodes
# and codes each output with its own labels, core/member_labels.mojo `member_labels_decode_columns` /
# `member_labels_codes_columns`; code recoverable at a506095879.)


def _predict_multi(slot: _SlotPtr, call: _CallPtr, operation: Int) raises:
    """predict: n x outputs (int32 codes per output, or the regressor's
    floats). predict_proba (MultiOutputClassifier, lane mf-tail5): every
    output's block in one float64 dst (`_proba_multi`). decision_function:
    scikit-learn's MultiOutputClassifier has none (refused)."""
    var name = _name(slot[].kind)
    if operation == MEMBER_OP_PREDICT_PROBA and slot[].kind == META_MULTI_CLASSIFIER:
        _fitted(slot)
        _proba_multi(slot, call)
        return
    if operation != MEMBER_OP_PREDICT:
        member_unsupported(name, operation)
    var rows = _rows(slot, call, name)
    var outputs = len(slot[].states)
    var dtype = _multi_dtype(slot)
    if not call[].dst.dense_host(dtype) or call[].dst.rows != rows.n or call[].dst.cols != outputs:
        raise Error("TypeError: a " + name + " member writes predict as dense host rows x outputs")
    _multi_outputs(slot, rows, dtype, call[].dst.data)


def _score_multi(slot: _SlotPtr, call: _CallPtr) raises:
    """`score(X, y)`: MultiOutputClassifier the share of rows whose every
    output is predicted (`np.mean(np.all(y == y_pred, axis=1))`);
    MultiOutputRegressor `r2_score(y, y_pred)` averaged uniformly over the
    outputs (float64 sums; an output with no variance scores 1.0 when its
    residual is 0, else 0.0, scikit-learn's `force_finite`). Weights: the
    weighted forms of both."""
    _fitted(slot)
    var name = _name(slot[].kind)
    var rows = _rows(slot, call, name)
    var n = rows.n
    var outputs = len(slot[].states)
    var classifier = slot[].kind == META_MULTI_CLASSIFIER
    var y_dtype = MEMBER_I32 if classifier else MEMBER_F32
    # THE INDEXED ROWS (lane vdf-meta2): with a row index y and the weights are addressed as X (the base's
    # rows); row i of the score is base row index[i].
    var index = rows.index
    var y_rows = rows.base_rows if index != 0 else n
    if not call[].y.dense_host(y_dtype) or call[].y.rows != y_rows or call[].y.cols != outputs:
        raise Error("TypeError: a " + name + " member scores y as dense host rows x outputs")
    var has_w = call[].weights.given()
    if has_w and (not call[].weights.dense_host(MEMBER_F32) or call[].weights.rows != y_rows):
        raise Error("TypeError: a " + name + " member reads the sample weights as one dense host float32 column")
    # the predictions in the type predict answers them in: codes, or the base's own floats, float64 ones scored whole
    var dtype = _multi_dtype(slot)
    var pred = List[Int64](length=max(n * outputs, 1), fill=Int64(0))  # 8 bytes an element: room for any answer dtype
    _multi_outputs(slot, rows, dtype, Int(pred.unsafe_ptr()))
    # the weights, and a regressor's targets, of the rows scored: gathered by the glue under a row index (4-byte words)
    var w = call[].weights.data if has_w else 0
    var own_w = List[Int32]()
    if has_w and index != 0 and n > 0:
        own_w = List[Int32](length=n, fill=Int32(0))
        _ = xt_gather_i32(slot[].glue, w, index, Int(own_w.unsafe_ptr()), y_rows, n)
        w = Int(own_w.unsafe_ptr())
    if classifier:
        call[].value = _rows_right(Int(pred.unsafe_ptr()), call[].y.data, n, outputs, y_rows, False, index, w)
    else:
        # the library's one R^2 of several outputs, averaged uniformly
        var y = call[].y.data
        var own_y = List[Float32]()
        if index != 0 and n > 0:
            own_y = List[Float32](length=n * outputs, fill=0.0)
            var cols = _all_columns(outputs)
            gather_view_f32(slot[].glue, y, y_rows, outputs, index, n, Span(cols), outputs, own_y)
            y = Int(own_y.unsafe_ptr())
        call[].value = seam_score_r2_weighted(y, Int(pred.unsafe_ptr()), n, outputs, w, dtype == MEMBER_F64)
        _ = len(own_y)
    _ = len(own_w)
    _ = len(pred)


def _rows_right(pred: Int, y: Int, n: Int, t: Int, y_rows: Int, numbers: Bool, index: Int, weights: Int) raises -> Float64:
    """The share of the `n` rows whose every one of `t` outputs is right (scikit-learn's `np.all(y == y_pred, axis=1)`
    averaged), by the float32 `weights` of the rows scored (0: none): 4-byte words, numbers or codes, y's row index[i] for
    an `index`. One step marks the rows on this column, the library's one weighted accuracy adds the weights. The score of
    MultiOutputClassifier and ClassifierChain; once per score call."""
    if n == 0:
        return 0.0
    if weights == 0:
        return Float64(msel_rows_equal(_rows_entry(), pred, y, n, t, y_rows, numbers, index)) / Float64(n)
    var right = List[Int32](length=n, fill=Int32(0))
    _ = msel_rows_equal(_rows_entry(), pred, y, n, t, y_rows, numbers, index, Int(right.unsafe_ptr()))
    var ones = List[Int32](length=n, fill=Int32(1))
    var value = seam_score_accuracy_weighted(Int(ones.unsafe_ptr()), Int(right.unsafe_ptr()), n, 2, weights)
    _ = len(right)  # read through their addresses above
    _ = len(ones)
    return value


# ------------------------------------------------------------ THE RFE KIND (lane mf-meta5)


def _rfe_mask(slot: _SlotPtr) -> Int:
    """THE RFE KIND's kind-exact mask: fit, predict, transform, export and import, and what its base (the
    final estimator) answers: predict_proba, decision_function, score, sample weights (RFE.fit hands
    `sample_weight` to every fit). THE GIL RULE: MEMBER_GIL_DOOR at most, when the base has either bit (the
    rounds' x_prep programs run on the calling thread, as the naive Bayes members' do: the transports are
    not traced for parallel workers). MEMBER_CAN_SCOPE when the image keeps a pinned X resident in a
    caller's scope. No MEMBER_BORROWS_FIT: the rounds read X during the fit only and the final estimator
    owns its rows (`rfe_fit_run`)."""
    # lane w520-s5a: inverse_transform is SelectorMixin's, so every fitted RFE answers it (`_call_rfe`)
    var mask = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_TRANSFORM | MEMBER_CAN_INVERSE_TRANSFORM
                | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT)
    if slot[].kind == META_RFE_CLASSIFIER:
        mask |= MEMBER_CAN_CLASSIFIER
    var base = slot[].base_masks[0] if len(slot[].base_masks) > 0 else 0
    var mode = _rfe_mode(slot[].words)
    if mode == RFE_MODE_FROM_MODEL or mode == RFE_MODE_SEQUENTIAL:
        # lane w550-a2: SelectFromModel and SequentialFeatureSelector are transformers only (scikit-learn's have no
        # predict, predict_proba, decision_function or score); get_support is the PREDICT family query (`_call_rfe`)
        var only = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_TRANSFORM | MEMBER_CAN_INVERSE_TRANSFORM
                    | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT)
        if slot[].kind == META_RFE_CLASSIFIER:
            only |= MEMBER_CAN_CLASSIFIER
        if mode == RFE_MODE_FROM_MODEL:
            only |= base & MEMBER_CAN_SAMPLE_WEIGHT  # fit's sample_weight goes to the estimator's one fit
        if (base & (MEMBER_GIL_FREE | MEMBER_GIL_DOOR)) != 0:
            only |= MEMBER_GIL_DOOR
        return only
    mask |= base & (MEMBER_CAN_PREDICT_PROBA | MEMBER_CAN_DECISION | MEMBER_CAN_SAMPLE_WEIGHT)
    # lane smoke-rest: RFE.score is estimator_.score on the kept columns; a base whose member has no SCORE of its own
    # (LinearDiscriminantAnalysis: its schema composes accuracy in the core) is scored by its PREDICT and the core's
    # accuracy / R^2 (`_rfe_score_composed`), so every RFE answers SCORE
    mask |= MEMBER_CAN_SCORE
    if (base & (MEMBER_GIL_FREE | MEMBER_GIL_DOOR)) != 0:
        mask |= MEMBER_GIL_DOOR
    # (lane w550-a2: a selector's words carry a tail after the eleven)
    if len(slot[].words) >= META_RFE_WORDS and slot[].words[META_RFE_SCOPE] != 0.0 and mode == RFE_MODE_RFE:
        mask |= MEMBER_CAN_SCOPE
    return mask


@always_inline
def _rfe_mode(words: List[Float64]) -> Int:
    """The selector an RFE-kind state is (lane w550-a2; x_prep/rfe_fit_words.mojo RFE_MODE_*): its word 11, RFE when
    the words have no tail. One length test and one read."""
    if len(words) > META_RFE_MODE:
        return Int(words[META_RFE_MODE])
    return RFE_MODE_RFE


def _rfe_class(words: List[Float64]) -> String:
    """The public class of an RFE-kind state, for its refusals' words (lane w550-a2)."""
    var mode = _rfe_mode(words)
    if mode == RFE_MODE_FROM_MODEL:
        return String("SelectFromModel")
    if mode == RFE_MODE_CV:
        return String("RFECV")
    if mode == RFE_MODE_SEQUENTIAL:
        return String("SequentialFeatureSelector")
    return String("RFE")


def _rfe_selected(words: List[Float64], d: Int) -> Int:
    """n_features_to_select resolved over `d` columns (`rfe_select_count`)."""
    return rfe_select_count(d, Int(words[META_RFE_SELECT_KIND]), words[META_RFE_SELECT_FRACTION],
                            Int(words[META_RFE_SELECT_COUNT]))


#: lane wiring-core (G01 W1): where RFE.fit's forwarded fit keywords' words start: after RFE.fit's own option words
#: (one: feature_importances, core/schema/ensemble_select.json "pack": {"option": 0}), as SchemaMethod.options says
comptime _RFE_FORWARD_AT = 1


def _rfe_cw_spec(call: _CallPtr) -> List[Float64]:
    """The nested class_weight dict's codes spec the host door packed after RFE.fit's forwarded words (nested-meta
    AUDIT H: [count, count words, spec length, spec...] from word _RFE_FORWARD_AT), empty when the fit holds none.
    A copy of a handful of words, once per RFE fit."""
    var spec = List[Float64]()
    if (call[].flags & MEMBER_FIT_OPTIONS) == 0 or call[].params == 0 or call[].param_count <= _RFE_FORWARD_AT + 1:
        return spec^
    var words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
    var at = _RFE_FORWARD_AT + 1 + Int(words[unsafe_offset=_RFE_FORWARD_AT])
    if at >= call[].param_count:
        return spec^
    var length = Int(words[unsafe_offset=at])
    if length <= 0 or at + 1 + length > call[].param_count:
        return spec^
    for k in range(length):  # small-loop(the spec's words, once per RFE fit)
        spec.append(words[unsafe_offset=at + 1 + k])
    return spec^


def _fit_rfe(slot: _SlotPtr, call: _CallPtr) raises:
    """RFE.fit(X, y[, sample_weight]) over its member, the door's RUN whole (bindings/prep_select_run.mojo
    `rfe_fit_run`, THE ONE BODY: the same rounds, programs and final fit as
    bindings/prep_select_native_door.mojo `_rfe_rounds`). The final estimator is the state's one nested
    member; the rounds' and the final fit's notices go to the PACK with the estimator's context; the
    support, ranking and kept columns are the state's (META_BLOCK_RFE).
    THE SELECTORS ON RFE'S BODY (lane w550-a2): RFECV (`_fit_rfecv`) and SequentialFeatureSelector (`_fit_sequential`)
    have their own drivers over this body and the search kind; SelectFromModel is this fit with the mode
    RFE_MODE_FROM_MODEL (no round: its one fit is the final estimator), its threshold_ kept as the state's tail. One
    read of the mode per fit."""
    var mode = _rfe_mode(slot[].words)
    if mode == RFE_MODE_CV:
        _fit_rfecv(slot, call)
        return
    if mode == RFE_MODE_SEQUENTIAL:
        _fit_sequential(slot, call)
        return
    var classifier = slot[].kind == META_RFE_CLASSIFIER
    var d = call[].x.cols
    # The door's order: n_features_to_select, then step (its refusal), before any fit. SelectFromModel eliminates
    # nothing: its count is every column (no round; its seeds are the one fit's).
    var nsel = d if mode == RFE_MODE_FROM_MODEL else _rfe_selected(slot[].words, d)
    var res = _rfe_run(slot, call, call[].x.data, call[].x.rows, call[].y.data, call[].weights.data
                       if call[].weights.given() else 0, nsel, 0, 0, True)
    _rfe_keep(slot, res, call[].classes if classifier else 0)
    if mode == RFE_MODE_FROM_MODEL:
        slot[].rfe_tail = [res.threshold]


def _rfe_keep(slot: _SlotPtr, res: RfeFitResult, classes: Int):
    """An RFE run's result kept as the state's fit (`_fit_rfe`'s tail, shared with RFECV's final RFE): the final
    estimator as the one nested member, the notices for the PACK, the support, ranking and kept columns."""
    slot[].plans = [res.final_plan.copy()]
    slot[].masks = [slot[].base_masks[0]]
    slot[].states = [res.final_state]
    for i in range(len(res.notices)):  # driver-loop: over the member fits' notices, in fit order
        slot[].notice_owner.append(0)
        slot[].notice_words.append(res.notices[i].copy())
    slot[].classes = classes
    slot[].rfe_support = res.support.copy()
    slot[].rfe_ranking = res.ranking.copy()
    slot[].rfe_columns = res.columns.copy()


def _rfe_run(slot: _SlotPtr, call: _CallPtr, x: Int, n: Int, y: Int, weights: Int, nsel: Int, step_score_at: Int,
             step_context: Int, full: Bool) raises -> RfeFitResult:
    """THE RFE RUN of one fit of this state (the body `_fit_rfe` held, lane w550-a2 split it out unchanged so RFECV runs
    it per fold and at its chosen count): the rounds' member plan (classes, class_weight table), the run's plan over
    the n x d float32 rows at `x`, the targets at `y` and the sample weights at `weights` (0: none), `nsel` kept columns,
    every fit option, extra input and seed as before; `step_score_at` / `step_context`: RFECV's step score
    (x_prep/rfe_fit_words.mojo `RfeStepScore`; 0: none), called by each round on its fitted state. `full`: `x` is the
    call's own X (its groups, pairs and resident scope go with it; a fold's rows take none of them). Returns the run's
    result; the caller owns its states."""
    var classifier = slot[].kind == META_RFE_CLASSIFIER
    var d = call[].x.cols
    var words = slot[].words.copy()
    var step = rfe_step_count(d, words[META_RFE_STEP_FRACTION] != 0.0, words[META_RFE_STEP_VALUE],
                              Int(words[META_RFE_STEP_COUNT]))
    var member = slot[].base_plans[0].copy()
    member.classes = call[].classes if classifier else 0
    if classifier and member_plan_cw_dict(member):
        # nested-meta AUDIT H (was refused at construction): the estimator's class_weight DICT, re-keyed by class code
        # over this fit's labels by the host door (core/member_host_door.mojo `_nested_cw_codes`, after the forwarded
        # words: [spec length, spec...]), else (an RFE a META fits on codes) the construction's spec over the codes;
        # its table written once per RFE fit into the plan every round and the final fit copy
        var spec = _rfe_cw_spec(call)
        if len(spec) > 0:
            member.cw_keys = spec^
        member_plan_cw_table(member, member.classes)
    # a target-free estimator's rounds and final fit get no y (`_fit_check`: its y may be 2-D or labels, read by nothing)
    var ignores_y = len(slot[].base_masks) > 0 and (slot[].base_masks[0] & MEMBER_IGNORES_Y) != 0
    var plan = RfeFitPlan(member^, slot[].rfe_run, words[META_RFE_WORK_ON] != 0.0, x, n, d,
                          0 if ignores_y else y, MEMBER_I32 if classifier else MEMBER_F32)
    plan.nsel = nsel
    plan.step = step
    plan.block = Int(words[META_RFE_BLOCK])
    plan.squared = words[META_RFE_SQUARED] != 0.0
    plan.importance_word = words[META_RFE_IMPORTANCE_WORD] != 0.0
    plan.step_score_at = step_score_at
    plan.step_context = step_context
    if _rfe_mode(words) == RFE_MODE_FROM_MODEL:
        # lane w550-a2: SelectFromModel's rule words (META_RFE_P0 note), read once per fit
        plan.mode = RFE_MODE_FROM_MODEL
        plan.threshold_kind = Int(words[META_RFE_P0])
        plan.threshold_scale = words[META_RFE_P0 + 1]
        plan.threshold_number = words[META_RFE_P0 + 2]
        plan.norm_order = words[META_RFE_P0 + 3]
        plan.max_features = Int(words[META_RFE_P0 + 4])
    if len(slot[].seed_specs) > 0:
        # THE SEED OF EVERY NESTED FIT (core/seed_fit_words.mojo THE RULE): the rounds (scikit-learn's RFE drops
        # min(step, left - n_features_to_select) a round while more are left) and the final fit, counted and given their
        # seeds in that order, here, before the first round runs. One length test for an estimator given no stream
        var rounds = 0
        var left = d
        while left > nsel:  # small-loop(RFE's rounds, counted once per fit of a plan given a stream)
            left -= max(min(step, left - nsel), 1)
            rounds += 1
        for _ in range(rounds + 1):  # small-loop(the rounds and the final fit: one seed set each)
            var one = plan.member.copy()
            _seed_unit(slot, 0, one)
            plan.seeded.append(one^)
    var merged = List[Float64]()  # lane nested-meta: forwarded + own fit words, lent to every round (empty: none)
    if (call[].flags & MEMBER_FIT_OPTIONS) != 0 and call[].param_count > 0 and call[].params != 0:
        # RFE.fit(feature_importances=True) (lane parity-main G01; core/schema/ensemble_select.json fit option 0): a
        # forest's request keeps the final fit's importance word, so estimator_ publishes feature_importances_, as
        # origin/main's door did (bindings/prep_select_native_door.mojo:463-465 `importance_word and not
        # final_importances`); the rounds set it whatever the option says. One word read per fit.
        var fit_options = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
        if fit_options[unsafe_offset=0] != 0.0:
            plan.importance_word = False
        if call[].param_count > _RFE_FORWARD_AT + 1:
            # lane wiring-core (parity-main G01 W1): RFE.fit(**fit_params): the nested estimator's own fit option words
            # the host door packed after RFE's one (core/member_host_door.mojo `_forwarded_fit_words`: [count,
            # words...] at word _RFE_FORWARD_AT), lent to every round's fit and the final fit (THE LIFETIME RULE: the
            # door's words live until this FIT returns)
            var count = Int(fit_options[unsafe_offset=_RFE_FORWARD_AT])
            if count > 0 and _RFE_FORWARD_AT + 1 + count <= call[].param_count:
                plan.extras.options = call[].params + 8 * (_RFE_FORWARD_AT + 1)
                plan.extras.option_count = count
                # its own words (with its class_weight table: AUDIT H), read from the plan's member (a copy below,
                # no reference held across the writes to `plan.extras`)
                if len(plan.member.fit_options) > 0:
                    # lane nested-meta (audit doors-meta G c): RFE.fit(**fit_params) TOGETHER WITH the nested
                    # estimator's own constructor fit words (scikit-learn: the constructor's values stand, fit's
                    # keywords are the fit's): its words with each forwarded nonzero word over them, merged ONCE per
                    # RFE fit (every round and the final fit lend this one list; it lives past `rfe_fit_run` below)
                    merged = plan.member.fit_options.copy()
                    var given = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=plan.extras.options)
                    for k in range(count):  # small-loop(the forwarded option words, once per RFE fit)
                        while len(merged) <= k:  # small-loop(the merged words' length, once per RFE fit)
                            merged.append(0.0)
                        if bitcast[DType.uint64](given[unsafe_offset=k]) != 0:
                            merged[k] = given[unsafe_offset=k]
                    plan.extras.options = Int(merged.unsafe_ptr())
                    plan.extras.option_count = len(merged)
    if classifier and values_form(plan.member):
        # lane w983: what the codes stand for, for a step below that reads y as numbers: every round's fit and the final
        # one's (after their seeds: they stay behind these words). A class that a fold of RFECV lacks keeps its code here
        for r in range(len(plan.seeded)):  # small-loop(the rounds and the final fit)
            meta_values_tell(plan.seeded[r], slot[].pipe_label_values)
        meta_values_tell(plan.member, slot[].pipe_label_values)
    if classifier and len(slot[].held_told) > 2 and held_form(plan.member):
        # and which of its admission's classes these rows hold, for a search below (as `_fit_pipe` tells its last step)
        var places = List[Int32]()
        for c in range(2, len(slot[].held_told)):  # small-loop(the classes its rows hold)
            places.append(Int32(slot[].held_told[c]))
        for r in range(len(plan.seeded)):  # small-loop(the rounds and the final fit)
            meta_held_tell(plan.seeded[r], slot[].held_told[0], slot[].held_told[1], places)
        meta_held_tell(plan.member, slot[].held_told[0], slot[].held_told[1], places)
    plan.refusal = slot[].refusal.copy()
    # A dotted importance_getter over a META base (lane mf-del5b): THE FORWARDED EXPORT's hops, as the
    # door's `_rfe_native` hands them (`plan.block` is then META_BLOCK_FORWARD).
    plan.hops = slot[].rfe_hops.copy()
    if slot[].fit_given != 0 and len(slot[].base_masks) > 0 and (slot[].base_masks[0] & MEMBER_READS_Y_GIVEN) != 0:
        # THE GIVEN y (lane mf-tail5): every round's and the final fit's (the same rows).
        plan.extras.y_given = slot[].fit_given
        plan.extras.y_given_dtype = slot[].fit_given_dtype
    if weights != 0:
        # RFE.fit's sample_weight, handed to every round's fit and the final fit (scikit-learn's
        # `**fit_params`): the caller's float32 column (a fold's rows of it for RFECV), as the base's own fit reads it.
        plan.extras.rows = n
        plan.extras.weights = weights
    # lane core8 (capi-root2 FOR ensemble owner; checks-a gap 3): RFE.fit's estimator keyword arrays (eval_set,
    # group_id, pairs, pairs_weight as core/member_fit_arrays.mojo forwarded them into this call) handed to every
    # round's fit and the final fit, in the dtypes given (never narrowed). The held-out X keeps the caller's full
    # columns: each round reads its kept columns of it (`member_fit_extras_apply`); a held-out TABLE's keys cover every
    # column, so a round on a selection refuses them in the member ABI's words
    if call[].eval_x.given():
        plan.extras.eval_x = call[].eval_x.data
        plan.extras.eval_rows = call[].eval_x.rows
        plan.extras.eval_cols = call[].eval_x.cols
        plan.extras.eval_y = call[].eval_y.data
        plan.extras.eval_y_dtype = call[].eval_y.dtype & 255
        if call[].eval_weights.given():
            plan.extras.eval_weights = call[].eval_weights.data  # (lane w726) one a held-out row, checked at admission
        if call[].eval_x_text.given():
            plan.extras.eval_text = call[].eval_x_text.data
            plan.extras.eval_text_keyed = call[].eval_x_text.rows
            plan.extras.eval_text_info = call[].eval_x_text_info.data
            plan.extras.eval_text_info_cols = call[].eval_x_text_info.cols
    if full and call[].groups.given():
        plan.extras.rows = n
        plan.extras.groups = call[].groups.data
        plan.extras.groups_dtype = call[].groups.dtype & 255
    if full and call[].pairs.given():
        plan.extras.pairs = call[].pairs.data
        plan.extras.pair_count = call[].pairs.rows
        plan.extras.pairs_dtype = call[].pairs.dtype & 255
        plan.extras.pairs_weight = call[].pairs_weight.data if call[].pairs_weight.given() else 0
    # THE RESIDENT ROUTE: a caller in a resident scope hands the rounds its scope and X's pin (THE PIN
    # RULE: the run writes this call's `pin_kept` the moment the scope's cache takes the reference).
    if full and (_rfe_mask(slot) & MEMBER_CAN_SCOPE) != 0 and call[].scope != MEMBER_SCOPE_NONE and call[].pin != 0:
        plan.scope = call[].scope
        plan.pin = call[].pin
        plan.kept_at = Int(Pointer(to=call[].pin_kept))
    # lane seams (2026-12-10): the RUN through the prep stack's seam (x_prep/seam_select_run.mojo: the direct call in
    # the single library, one prep-unit call in a split build), once per RFE fit; the plan and the result by address
    var res = RfeFitResult()
    seam_rfe_fit_run(Int(Pointer(to=plan)), Int(Pointer(to=res)))
    _ = plan.n  # read by the run through its address: alive past it
    _ = len(merged)  # lent to every round's fit by address (lane nested-meta): alive past the run
    return res^


# ------------------------------------------------------------ RFECV AND SEQUENTIALFEATURESELECTOR (lane w550-a2)
#
# Both compose what the library already has, with no cross-validation loop of their own: the folds, the fits of a
# candidate column set on them and the scores are THE SEARCH KIND's (a GridSearchCV over the estimator with the
# selector's cv and scoring, refit=False: the state's base plan 1, admitted at each fit by
# ensemble/meta_admit_named.mojo `meta_rfe_renew`, so its labels, splitter and scorer are read as a search's), and
# RFECV's eliminations are RFE's body (`_rfe_run`). scikit-learn 1.9.1 sklearn/feature_selection/_rfe.py (RFECV.fit,
# `_rfe_single_fit`) and _sequential.py (SequentialFeatureSelector.fit, `_get_best_new_feature_score`).
#
# PARALLEL PLAN: SequentialFeatureSelector's greedy steps read the step before (serial by nature); the candidates of
# one step are independent units and run as ONE member set across the host workers, each a carrier fit on its column
# draw (`_fit_sequential`). RFECV's folds run one after the other, each a whole RFE body with its fits parallel inside
# (`_fit_rfecv` says why the folds are not split across workers).


def _gather_at(glue: EntryRef, x: Int, n_src: Int, d: Int, rows_at: Int, r: Int, cols_at: Int,
               k: Int) raises -> List[Float32]:
    """The `r` rows (int32 ids at `rows_at`) and `k` columns (int32 ids at `cols_at`) of the n_src x d float32 rows at
    `x`, gathered into a new block by the glue (`xt_gather_f32`, the RFE transform's and the search's gather: on the
    device for a device glue; no host loop over rows here)."""
    var block = List[Float32](length=max(r * k, 1), fill=0.0)
    if r * k > 0:
        gather_view_f32(glue, x, n_src, d, rows_at, r, cols_at, k, block)
    return block^


def _gather_words_at(glue: EntryRef, src: Int, n_src: Int, rows_at: Int, r: Int) raises -> List[Int32]:
    """The 4-byte words (int32 class codes, float32 targets or weights, as bits) of the `r` rows (int32 ids at
    `rows_at`) of the n_src words at `src` (`xt_gather_i32`, the glue's word gather)."""
    var out = List[Int32](length=max(r, 1), fill=Int32(0))
    if r > 0:
        _ = xt_gather_i32(glue, src, rows_at, Int(out.unsafe_ptr()), n_src, r)
    return out^


def _fit_rfecv(slot: _SlotPtr, call: _CallPtr) raises:
    """RFECV.fit (module note above; scikit-learn's RFECV.fit and `_rfe_single_fit`):
      1. THE FOLDS, as the search kind makes them for its RUN (`check_cv(cv, y, classifier)`), nothing fitted: the
         carrier's given folds (`_user_folds`), its splitter's (`_split_folds`), or an int cv's KFold / StratifiedKFold
         written by the glue (model_selection/msel_search_run.mojo `msel_int_fold_rows`, the RUN's `_int_folds`, on
         the device for a device glue); each fold's sides are views of those int32 rows, never copied row by row;
      2. per fold, RFE's body on the fold's training rows down to min(min_features_to_select, n_features) columns, each
         round's fitted state scored the moment it is fitted (`_rfecv_step_score`, handed to RFE's body as its step
         score: scikit-learn's `step_score` inside `RFE._fit`) and the final one after the run, on the fold's test rows
         restricted to their columns by the carrier's scorer (`_search_state_score`: scikit-learn's `_score(estimator,
         X_test[:, features], y_test, scorer)`); each state is freed as RFE frees it, so a fold holds one fitted state
         at a time, never one per round;
      3. the count whose fold scores sum highest, the fewest columns among ties (scikit-learn's argmax over the reversed
         sums), then RFE's body on every row at that count: estimator_, support_, ranking_ (`_rfe_keep`);
      4. cv_results_ as the state's tail (`_rfecv_tail`): the counts in ascending order, each fold's scores, their means
         and population deviations (model_selection/msel_search_stats_run.mojo, a search's own mean_test_score and
         std_test_score bodies), and each fold's step supports (split<i>_support; split<i>_ranking is read from them).
    Once per fit. THE FOLDS RUN AT ONCE, as one wave of units across the host workers (`_rfecv_fold`, one fold's RFE
    body with its step scores per unit; the RFE run writes nothing of the state, `_rfe_run`). WHAT BOUNDS IT is the
    member set's own rule, asked of a member set of the folds' estimator units (core/member_set_run.mojo
    `member_set_run_workers`): on the CPU route the host cores, bounded by the RFECV's n_jobs and by the GIL rule (one
    worker unless the estimator's kind is GIL-free); one fold at a time when the estimator runs on a GPU (the folds
    share one device and its memory: per fold the gathered train block, n_train x d float32 words, the test targets
    and one fitted state; the A/B arm MOJOLEARN_MSEL_UNITS_GPU_PARALLEL lifts it for every member set alike) and in
    a Metal build (concurrent device calls from host workers crashed there, `_metal_units_serial`). The scores are
    written per fold into their own slots, so the bits do not depend on the worker count."""
    var classifier = slot[].kind == META_RFE_CLASSIFIER
    var n = call[].x.rows
    var d = call[].x.cols
    var nsel = min(Int(slot[].words[META_RFE_P0]), d)
    var k = call[].classes if classifier else 0
    var weights = call[].weights.data if call[].weights.given() else 0
    if len(slot[].base_plans) < 2 or len(slot[].base_masks) < 2:
        raise Error("RuntimeError: mojolearn core: the RFECV holds no cross-validation carrier (its construction "
                    + "admits one)")
    var cplan = slot[].base_plans[1].copy()
    var carrier = member_new(cplan)  # unfitted: its splitter, folds and scorer words only
    var counts = List[Int]()
    var scores = List[List[Float64]]()  # per fold, per point of the path (most columns first)
    var supports = List[List[List[Int32]]]()  # per fold, per point: its column ids (scikit-learn's step_support_)
    try:
        var cslot = _SlotPtr(unsafe_from_address=_held(carrier.state))
        # how many classes y's codes are of: the fit's, or with a frozen classifier that never saw one of y's the classes
        # of both (`search_kept`, as the search kind's own folds read it: `_fit_search_body`; lane w965)
        var coded = cslot[].search_kept[0] if k > 0 and len(cslot[].search_kept) == k + 1 else k
        var tr_at = List[Int]()
        var tr_n = List[Int]()
        var te_at = List[Int]()
        var te_n = List[Int]()
        var fold_rows = List[Int32]()  # an int cv's folds, n_splits x n int32 rows (train rows, then test rows)
        var fold_counts = List[Int32]()
        if len(cslot[].fold_test) == 0 and cslot[].split.kind != MSEL_SPEC_NONE:
            # THE SPLITTER CV, as the search's fit makes its folds (`_fit_search_body`)
            _split_folds(cslot, n, call[].y.data if k > 0 else 0, coded, _call_groups(call),
                         call[].y.data if not classifier else 0, slot[].fit_given if not classifier else 0,
                         slot[].fit_given_dtype)
            for i in range(len(cslot[].notice_words)):  # small-loop(the splitter's warnings, the RFECV's notices)
                slot[].notice_owner.append(0)
                slot[].notice_words.append(cslot[].notice_words[i].copy())
        if len(cslot[].fold_test) > 0:
            _user_folds(cslot, n, tr_at, tr_n, te_at, te_n, False)  # views of the int32 sides, checked
        else:
            var n_splits = cslot[].folds
            fold_counts = List[Int32](length=max(n_splits, 0) + 1, fill=Int32(0))
            fold_rows = List[Int32](length=max(n_splits * n, 1), fill=Int32(0))
            var used = msel_int_fold_rows(cslot[].glue, call[].y.data if k > 0 else 0, coded, n, n_splits,
                                          Int(fold_rows.unsafe_ptr()), fold_counts)
            var base = Int(fold_rows.unsafe_ptr())
            for f in range(used):  # driver-loop: over the folds (their sides' addresses in the fold rows)
                var c = Int(fold_counts[f])
                tr_at.append(base + 4 * f * n)
                tr_n.append(n - c)
                te_at.append(base + 4 * (f * n + n - c))
                te_n.append(c)
        var folds = len(tr_at)
        var columns = List[Int32](capacity=max(d, 1))
        for j in range(d):  # driver-loop: over the features (the train gather's column ids, once per fit)
            columns.append(Int32(j))
        for _ in range(folds):  # driver-loop: over the folds (their result slots)
            scores.append(List[Float64]())
            supports.append(List[List[Int32]]())
        var errors = List[String](capacity=max(folds, 1))
        for _ in range(folds):  # driver-loop: over the folds (their error slots)
            errors.append(String(""))
        var job = _RfecvFolds(Int(slot), Int(call), Int(cslot), Int(columns.unsafe_ptr()), Int(tr_at.unsafe_ptr()),
                              Int(tr_n.unsafe_ptr()), Int(te_at.unsafe_ptr()), Int(te_n.unsafe_ptr()), nsel, weights,
                              k, Int(scores.unsafe_ptr()), Int(supports.unsafe_ptr()), Int(errors.unsafe_ptr()))
        var job_at = Int(Pointer(to=job))
        # THE WORKERS (module note above): the member set's rule over the folds' estimator units
        var probe = _set_of(slot, call[].x.data, n, d, call[].y.dtype)
        for _ in range(folds):  # driver-loop: over the folds (one probe unit each, nothing fitted)
            probe.add(slot[].base_plans[0].copy(), 0, 0, 0, 0, 0, 0, UInt8(0), UInt8(0),
                      _set_word(slot[].base_masks[0]))
        var workers = member_set_run_workers(probe)

        def _fold(t: Int) {imm job_at}:
            _rfecv_fold_task(job_at, t)

        # a fold's work: a fit at every point of its path (the eliminations `step` columns at a time, then the last), on
        # the columns between the first and the last on average
        var step = rfe_step_count(d, slot[].words[META_RFE_STEP_FRACTION] != 0.0, slot[].words[META_RFE_STEP_VALUE],
                                  Int(slot[].words[META_RFE_STEP_COUNT]))
        var fold_work = member_work_times(
            (d - nsel + step - 1) // step + 1,
            member_fit_work(slot[].base_plans[0].family, slot[].base_plans[0].params, n, (d + nsel + 1) // 2, 0,
                            call[].classes))
        while job.first < folds:  # driver-loop: over the waves of folds (each `workers` folds at once)
            var width = min(workers, folds - job.first)
            if width > 1:
                host_parallelize(_fold, width, width * fold_work)
            else:
                _fold(0)
            job.first += width
        _ = job.k  # read by every fold through its address
        _ = len(columns)
        _ = len(tr_at)
        _ = len(tr_n)
        _ = len(te_at)
        _ = len(te_n)
        _ = len(fold_rows)  # the int cv's sides are views of these words
        for f in range(folds):  # driver-loop: over the folds, for the first failure in fold order
            if errors[f].byte_length() > 0:
                raise Error(errors[f].copy())
        if folds > 0:
            for r in range(len(supports[0])):  # driver-loop: over the path's points (their counts, model structure)
                counts.append(len(supports[0][r]))
        for f in range(folds):  # driver-loop: over the folds (each path's length)
            if len(scores[f]) != len(counts):
                raise Error("RuntimeError: mojolearn core: RFECV's folds ran paths of different lengths")
    finally:
        member_free(cplan, carrier)
    # scikit-learn: n_features_to_select = step_n_features_rev[argmax(sum(scores, axis=0)[::-1])]
    var points = len(counts)
    var best = -1
    var best_sum = Float64(0)
    var p = points - 1
    while p >= 0:  # driver-loop: over the path's points, fewest columns first (the reversed order)
        var total = Float64(0)
        for f in range(len(scores)):  # small-loop(the folds' scores of one point, in fold order)
            total += scores[f][p]
        if best < 0 or total > best_sum:
            best = p
            best_sum = total
        p -= 1
    var count = counts[best] if best >= 0 else nsel
    var final_res = _rfe_run(slot, call, call[].x.data, n, call[].y.data, weights, count, 0, 0, True)
    _rfe_keep(slot, final_res, k)
    slot[].rfe_tail = _rfecv_tail(scores, counts, supports, d)


struct _RfecvFolds(Movable):
    """RFECV's folds as one wave of units (lane w550-a2a, `_fit_rfecv`): the RFECV's slot and call, the unfitted
    carrier's slot (its scorer), the train gather's column ids, each fold's train and test row views (address and count
    lists), the kept count, the weights, the class count, the per-fold result slots (scores, supports, errors) and the
    wave's first fold. Lives on `_fit_rfecv`'s frame through the waves; each unit writes only its own fold's slots."""

    var slot: Int
    var call: Int
    var carrier: Int
    var columns_at: Int
    var tr_at: Int
    var tr_n: Int
    var te_at: Int
    var te_n: Int
    var nsel: Int
    var weights: Int
    var k: Int
    var scores_at: Int
    var supports_at: Int
    var errors_at: Int
    var first: Int

    def __init__(out self, slot: Int, call: Int, carrier: Int, columns_at: Int, tr_at: Int, tr_n: Int, te_at: Int,
                 te_n: Int, nsel: Int, weights: Int, k: Int, scores_at: Int, supports_at: Int, errors_at: Int):
        self.slot = slot
        self.call = call
        self.carrier = carrier
        self.columns_at = columns_at
        self.tr_at = tr_at
        self.tr_n = tr_n
        self.te_at = te_at
        self.te_n = te_n
        self.nsel = nsel
        self.weights = weights
        self.k = k
        self.scores_at = scores_at
        self.supports_at = supports_at
        self.errors_at = errors_at
        self.first = 0


def _rfecv_fold_task(job_at: Int, t: Int):
    """One unit of a wave of RFECV's folds: fold `first + t` (`_rfecv_fold`), its refusal kept in its error slot (the
    caller raises the first in fold order). Never raises."""
    var job = MutPointer[_RfecvFolds, MutUntrackedOrigin](unsafe_from_address=job_at)
    var f = job[].first + t
    try:
        _rfecv_fold(job_at, f)
    except error:
        MutPointer[String, MutUntrackedOrigin](unsafe_from_address=job[].errors_at)[unsafe_offset=f] = String(error)


def _rfecv_fold(job_at: Int, f: Int) raises:
    """Fold `f` of RFECV.fit (`_fit_rfecv`; scikit-learn's `_rfe_single_fit`): the fold's train rows of X, y and the
    weights gathered by the glue (`_gather_at`: views of the fold's int32 rows, no host loop over rows), RFE's body on
    them with the step score (`_rfecv_step_score` over the fold's test rows of X), the final estimator scored, then
    freed; the fold's scores and step supports written into its own result slots."""
    var job = MutPointer[_RfecvFolds, MutUntrackedOrigin](unsafe_from_address=job_at)
    var slot = _SlotPtr(unsafe_from_address=job[].slot)
    var call = _CallPtr(unsafe_from_address=job[].call)
    var n = call[].x.rows
    var d = call[].x.cols
    var tr = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=job[].tr_at)[unsafe_offset=f]
    var n_tr = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=job[].tr_n)[unsafe_offset=f]
    var te = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=job[].te_at)[unsafe_offset=f]
    var n_te = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=job[].te_n)[unsafe_offset=f]
    var x_tr = _gather_at(slot[].glue, call[].x.data, n, d, tr, n_tr, job[].columns_at, d)
    var y_tr = _gather_words_at(slot[].glue, call[].y.data, n, tr, n_tr)
    var y_te = _gather_words_at(slot[].glue, call[].y.data, n, te, n_te)
    var w_tr = List[Int32]()
    if job[].weights != 0:
        w_tr = _gather_words_at(slot[].glue, job[].weights, n, tr, n_tr)
    var step = _RfecvStep(job[].slot, job[].carrier, call[].x.data, n, d, te, n_te, Int(y_te.unsafe_ptr()), job[].k,
                          slot[].base_masks[0])
    var step_score: RfeStepScore = _rfecv_step_score
    var res = _rfe_run(slot, call, Int(x_tr.unsafe_ptr()), n_tr, Int(y_tr.unsafe_ptr()),
                       Int(w_tr.unsafe_ptr()) if job[].weights != 0 else 0, job[].nsel,
                       Int(Pointer(to=step_score)), Int(Pointer(to=step)), False)
    var fold_scores = res.step_scores.copy()
    var fold_support = res.step_columns.copy()
    try:
        # the final estimator (min_features_to_select columns), scored after the run as scikit-learn's last
        # step_score is
        fold_scores.append(_rfecv_step_score(Int(Pointer(to=step)), Int(Pointer(to=res.final_plan)),
                                             res.final_state, Int(res.columns.unsafe_ptr()), len(res.columns)))
        fold_support.append(res.columns.copy())
    finally:
        var fin = MemberCall(res.final_plan.route, res.final_state)
        member_free(res.final_plan, fin)
    _ = step.n_te  # read by every step score through its address
    _ = step_score  # (lane w693) the run called it through its address, after its last named use
    _ = len(x_tr)  # read by the run through its address
    _ = len(y_tr)
    _ = len(w_tr)
    _ = len(y_te)
    MutPointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=job[].scores_at)[unsafe_offset=f] = fold_scores^
    MutPointer[List[List[Int32]], MutUntrackedOrigin](unsafe_from_address=job[].supports_at)[unsafe_offset=f] = fold_support^


struct _RfecvStep(Movable):
    """The context of RFECV's step score for one fold (lane w550-a2a): the RFECV's slot, the carrier's slot (its
    scorer), X (n_src x d float32), the fold's test row ids (int32 view) and count, its gathered targets, the class
    count and the estimator's mask. Lives on the fold's frame through the RFE run."""

    var slot: Int
    var carrier: Int
    var x: Int
    var n_src: Int
    var d: Int
    var rows_at: Int
    var n_te: Int
    var y_te: Int
    var classes: Int
    var mask: Int

    def __init__(out self, slot: Int, carrier: Int, x: Int, n_src: Int, d: Int, rows_at: Int, n_te: Int, y_te: Int,
                 classes: Int, mask: Int):
        self.slot = slot
        self.carrier = carrier
        self.x = x
        self.n_src = n_src
        self.d = d
        self.rows_at = rows_at
        self.n_te = n_te
        self.y_te = y_te
        self.classes = classes
        self.mask = mask


def _rfecv_step_score(context: Int, plan_at: Int, state: Int, columns_at: Int, count: Int) raises -> Float64:
    """RFECV's step score (x_prep/rfe_fit_words.mojo `RfeStepScore`; scikit-learn's `_score(estimator, X_test[:,
    features], y_test, scorer)`): the fold's test rows of X at the step's `count` columns (int32 ids at `columns_at`),
    gathered by the glue (`_gather_at`), and the fitted `state` of the MemberPlan at `plan_at` scored on them by the
    carrier's scorer (`_search_state_score`, which fits nothing). Once per elimination step."""
    var step = MutPointer[_RfecvStep, MutUntrackedOrigin](unsafe_from_address=context)
    var slot = _SlotPtr(unsafe_from_address=step[].slot)
    var n_te = step[].n_te
    var block = _gather_at(slot[].glue, step[].x, step[].n_src, step[].d, step[].rows_at, n_te, columns_at, count)
    var plan = MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=plan_at)
    var value = _search_state_score(_SlotPtr(unsafe_from_address=step[].carrier), plan[], step[].mask, state,
                                    Int(block.unsafe_ptr()), n_te, count, 0, step[].y_te, step[].classes, 1)
    _ = len(block)  # read by the gather and the score through its address
    return value


def _rfecv_tail(scores: List[List[Float64]], counts: List[Int], supports: List[List[List[Int32]]],
                d: Int) raises -> List[Float64]:
    """RFECV's cv_results_ as the state's tail: [folds F, points P, the P counts ascending (n_features), the F x P
    scores in that order (split<i>_test_score), the P means (mean_test_score), the P population deviations
    (std_test_score), d, then per fold per point (ascending counts) d support words, 1.0 kept (split<i>_support;
    split<i>_ranking is derived from them at the read, ensemble/meta_admit_result.mojo `_rfecv_results`)]:
    scikit-learn's `scores_rev`, the means and deviations by a search's own bodies (msel_row_means / msel_row_stds over
    each point's fold scores)."""
    var folds = len(scores)
    var points = len(counts)
    var per_point = List[List[Float64]](capacity=points)
    for q in range(points):  # driver-loop: over the points, ascending counts (the reversed path)
        var p = points - 1 - q
        var row = List[Float64](capacity=folds)
        for f in range(folds):  # small-loop(the folds)
            row.append(scores[f][p])
        per_point.append(row^)
    var means = msel_row_means(per_point)
    var stds = msel_row_stds(per_point, means)
    var t = List[Float64](capacity=3 + points * (folds + 3) + folds * points * d)
    t.append(Float64(folds))
    t.append(Float64(points))
    for q in range(points):  # driver-loop: over the points (their counts, ascending)
        t.append(Float64(counts[points - 1 - q]))
    for f in range(folds):  # driver-loop: over the folds (each its scores, ascending counts)
        for q in range(points):  # small-loop(the points)
            t.append(per_point[q][f])
    for q in range(points):  # driver-loop: over the points (their means)
        t.append(means[q])
    for q in range(points):  # driver-loop: over the points (their deviations)
        t.append(stds[q])
    t.append(Float64(d))
    for f in range(folds):  # driver-loop: over the folds (each its step supports, ascending counts)
        for q in range(points):  # small-loop(the points)
            var at = len(t)
            for _ in range(d):  # small-loop(one support's features, feature metadata)
                t.append(0.0)
            ref ids = supports[f][points - 1 - q]
            for j in range(len(ids)):  # small-loop(the step's kept column ids)
                t[at + Int(ids[j])] = 1.0
    return t^


def _fit_sequential(slot: _SlotPtr, call: _CallPtr) raises:
    """SequentialFeatureSelector.fit (module note above; scikit-learn's `fit` and `_get_best_new_feature_score`):
    n_features_to_select_ from its kind ('auto': n_features - 1 with tol, else n_features // 2; an int, < n_features; a
    fraction: int(n_features * fraction)) and tol's check in scikit-learn's order and words; then each greedy step
    scores every feature not yet chosen by the carrier's cross-validation of the column set with it added (forward) or
    without it (backward): one carrier fit on that set's columns of every row, its mean test score (the search's
    best_score_ of its one candidate: cross_val_score(...).mean()), the step's candidates as one member set across the
    host workers (the loop's note); the first best feature is chosen; with tol and
    'auto' the steps stop when the best gain is below tol. support_ is the chosen set (its complement backward); the
    state keeps no estimator (scikit-learn's keeps none). Once per fit."""
    var classifier = slot[].kind == META_RFE_CLASSIFIER
    var n = call[].x.rows
    var d = call[].x.cols
    var words = slot[].words.copy()
    var kind = Int(words[META_RFE_P0])
    var value = words[META_RFE_P0 + 1]
    var tol_given = words[META_RFE_P0 + 2] != 0.0
    var tol = words[META_RFE_P0 + 3]
    var backward = words[META_RFE_P0 + 4] != 0.0
    var target = 0
    if kind == META_SFS_AUTO:
        target = d - 1 if tol_given else d // 2
    elif kind == META_SFS_COUNT:
        target = Int(value)
        if target >= d:
            raise Error("ValueError: n_features_to_select must be < n_features.")
    else:
        target = Int(identical_mul64(Float64(d), value))  # int(n_features * fraction): truncation
    if tol_given and tol < 0.0 and not backward:
        raise Error("ValueError: tol must be strictly positive when doing forward selection")
    var iterations = target if (kind == META_SFS_AUTO or not backward) else d - target
    var auto_select = tol_given and kind == META_SFS_AUTO
    var chosen = List[Bool](length=max(d, 1), fill=False)
    var old = Float64(-1.7976931348623157e308)
    var old_inf = True  # old_score = -inf before the first step
    if len(slot[].base_plans) < 2 or len(slot[].base_masks) < 2:
        raise Error("RuntimeError: mojolearn core: the SequentialFeatureSelector holds no cross-validation carrier "
                    + "(its fit admits one)")
    var outputs = max(call[].y.cols, 1)
    var counts = List[Int]()
    if outputs > 1 and call[].class_counts != 0:
        var given = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].class_counts)
        for o in range(outputs):  # small-loop(the outputs' class counts)
            counts.append(given[unsafe_offset=o])
    var cmask = slot[].base_masks[1]
    # lane w983: the carriers below which a step reads y as numbers are told what this fit's codes stand for
    var valued = classifier and values_form(slot[].base_plans[1])
    for _ in range(iterations):  # driver-loop: over the greedy steps (serial by nature: each reads the last)
        # THE STEP'S CANDIDATES, ONE MEMBER SET (lane w550-a2a): every feature not yet chosen is one unit, the carrier
        # (a GridSearchCV over the estimator, refit=False: cross_val_score's carrier) fitted on that candidate's column
        # set, drawn from X by the set (core/member_set_run.mojo: a unit's column draw, gathered by its worker). The set
        # runs the units across the host workers as a search runs its candidates (THE GIL RULE: one worker unit per
        # GIL-free carrier; Metal one unit at a time); each carrier's folds then run inside its worker. Why not one
        # search over the candidates: a search's candidates are parameter sets over ONE X (model_selection/
        # msel_search_run.mojo: every unit of a wave reads the same fold block, `MemberSetRun.add` with its fold's rows
        # and no column draw), so a column set is not a candidate it can take; the member set takes a column draw per
        # unit, which is what a candidate column set is.
        var candidates = List[Int]()
        var col_sets = List[List[Int32]]()
        for j in range(d):  # driver-loop: over the candidate features (model structure: one unit each)
            if chosen[j]:
                continue
            var cols = List[Int32]()
            for c in range(d):  # small-loop(the candidate's column set, feature metadata)
                var take = chosen[c] or c == j
                if take != backward:
                    cols.append(Int32(c))
            candidates.append(j)
            col_sets.append(cols^)
        if len(candidates) == 0:
            break
        var run = _set_of(slot, call[].x.data, n, d, call[].y.dtype)
        run.y_cols = outputs
        run.skip_lacking = True  # every unit reads the whole y: it holds every class; the carriers' folds decide
        for c in range(len(candidates)):  # driver-loop: over the step's candidates (their units, model structure)
            var p = slot[].base_plans[1].copy()
            p.classes = call[].classes if classifier and outputs == 1 else 0
            p.class_counts = counts.copy()
            if valued:
                meta_values_tell(p, slot[].pipe_label_values)
            run.add(p^, call[].y.data, 0, 0, 0, Int(col_sets[c].unsafe_ptr()), len(col_sets[c]),
                    UInt8(1) if (cmask & MEMBER_CAN_TEST_ROWS) != 0 else UInt8(0),
                    UInt8(1) if (cmask & MEMBER_BORROWS_FIT) != 0 else UInt8(0), _set_word(cmask))
        member_set_fit(run)  # a failing unit releases every state and raises its words (member order)
        var best_j = -1
        var best_s = Float64(0)
        try:
            for c in range(len(candidates)):  # driver-loop: over the step's candidates, in feature order
                # best_score_: the one candidate's mean test score (cross_val_score(...).mean())
                var s = _SlotPtr(unsafe_from_address=_held(run.states[c]))[].search_words[2]
                if best_j < 0 or s > best_s:
                    best_j = candidates[c]
                    best_s = s
        finally:
            member_set_run_release(run)
        _ = len(col_sets)  # read by the units' column draws through their addresses
        if best_j < 0:
            break
        if auto_select and not old_inf and (best_s - old) < tol:
            break
        old = best_s
        old_inf = False
        chosen[best_j] = True
    # (the previous fit's states were released before this FIT: `_fit_run`)
    slot[].plans = List[MemberPlan]()
    slot[].masks = List[Int]()
    slot[].states = List[Int]()
    slot[].classes = call[].classes if classifier else 0
    slot[].rfe_support = List[Float32](length=d, fill=0.0)
    slot[].rfe_ranking = List[Float32](length=d, fill=1.0)
    slot[].rfe_columns = List[Int32]()
    for c in range(d):  # driver-loop: over the features (the fitted support, feature metadata)
        if chosen[c] != backward:
            slot[].rfe_support[c] = 1.0
            slot[].rfe_columns.append(Int32(c))
    slot[].rfe_tail = [Float64(len(slot[].rfe_columns))]


def _rfe_view(slot: _SlotPtr):
    """THE RFE KIND's export view (META_BLOCK_RFE's layout)."""
    var d = len(slot[].rfe_support)
    var k = len(slot[].rfe_columns)
    var w = List[Float64](capacity=2 + 2 * d + k)
    w.append(Float64(d))
    w.append(Float64(k))
    for j in range(d):  # small-loop(the fitted support, feature count)
        w.append(Float64(slot[].rfe_support[j]))
    for j in range(d):  # small-loop(the fitted ranking, feature count)
        w.append(Float64(slot[].rfe_ranking[j]))
    for j in range(k):  # small-loop(the kept column ids)
        w.append(Float64(Int(slot[].rfe_columns[j])))
    # lane w550-a2: a selector's fitted tail after the kept columns (RFE: none), so a saved model carries it
    for j in range(len(slot[].rfe_tail)):  # small-loop(the selector's tail words)
        w.append(slot[].rfe_tail[j])
    slot[].rfe_words = w^


def _import_rfe(slot: _SlotPtr, words: _F64P, count: Int) raises:
    """IMPORT META_BLOCK_RFE (`_rfe_view`'s layout), after META_BLOCK_NESTED (the final estimator). Lane w550-a2: a
    selector's words carry its tail after the kept columns, and SelectFromModel / SequentialFeatureSelector may keep
    no column (scikit-learn's selectors then transform to zero columns); RFE keeps at least one and has no tail."""
    var bad = String("member ABI: an RFE member's words are malformed")
    if count < 2:
        raise Error(bad)
    var d = Int(words[unsafe_offset=0])
    var k = Int(words[unsafe_offset=1])
    var mode = _rfe_mode(slot[].words)
    var least = 1 if mode == RFE_MODE_RFE or mode == RFE_MODE_CV else 0
    if d < 1 or k < least or k > d or count < 2 + 2 * d + k or (mode == RFE_MODE_RFE and count != 2 + 2 * d + k):
        raise Error(bad)
    slot[].rfe_tail = List[Float64](capacity=count - (2 + 2 * d + k))
    for j in range(2 + 2 * d + k, count):  # small-loop(the selector's tail words)
        slot[].rfe_tail.append(words[unsafe_offset=j])
    slot[].rfe_support = List[Float32](length=d, fill=0.0)
    slot[].rfe_ranking = List[Float32](length=d, fill=0.0)
    slot[].rfe_columns = List[Int32](length=k, fill=Int32(0))
    for j in range(d):  # small-loop(the imported support and ranking, feature count)
        slot[].rfe_support[j] = Float32(words[unsafe_offset=2 + j])
        slot[].rfe_ranking[j] = Float32(words[unsafe_offset=2 + d + j])
    for j in range(k):  # small-loop(the imported kept column ids)
        var c = Int(words[unsafe_offset=2 + 2 * d + j])
        if c < 0 or c >= d:
            raise Error(bad)
        slot[].rfe_columns[j] = Int32(c)
    slot[].features = d


def _rfe_block(slot: _SlotPtr, call: _CallPtr, name: String, mut slots: List[MemberHandoff]) raises -> List[Float32]:
    """`self.transform(X)` (`_SelectorMixin.transform`): the kept columns of the caller's X, gathered into a
    new n x k float32 block (bit for bit the door's gather), after its feature check. Of a slot X (lane w833): gathered
    on the device into a slot of `slots`, and the block is empty."""
    var rows = _rows(slot, call, name)
    var d = len(slot[].rfe_support)
    if rows.d != d:
        raise Error("mojolearn: X has " + String(rows.d) + " features, " + _rfe_class(slot[].words)
                    + " was fitted with " + String(d))
    var n = rows.n
    var k = len(slot[].rfe_columns)
    if rows.x < 0 and n > 0 and k > 0:
        slots.append(member_handoff_new(slot[].plans[0].route, n, k))
        _slot_columns(slot, member_word_view(rows.x, n, d), slot[].rfe_columns, slots[0].view(), 0)
        return List[Float32]()
    var block = List[Float32](length=max(n * k, 1), fill=0.0)
    if n == 0 or k == 0:
        return block^  # (lane w550-a2: a selector that kept no column transforms to n x 0)
    var order = List[Int32](length=n, fill=Int32(0))
    _ = xt_iota_i32(slot[].glue, Int(order.unsafe_ptr()), n)  # the rows of the column gather, once per call
    gather_view_f32(slot[].glue, rows.x, n, d, Span(order), n, Span(slot[].rfe_columns), k, block)
    return block^


def _rfe_score_composed(slot: _SlotPtr, call: _CallPtr, x: Int, n: Int, k: Int) raises -> Float64:
    """RFE.score over a base with no member SCORE (lane smoke-rest): the base's PREDICT on the kept columns at `x`
    (n x k; or a slot's word), then the core's accuracy (the classifier kind: y the caller's int32 codes, the door's
    labelled path) or R^2 (the regressor kind: y float32), weighted when the call gives sample_weight, as the core scores the base
    class itself (core/member_host_door.mojo `_score_composed`). One predict and one metric pass per call. ONE BODY
    (lane w25-pipeline fold: the body was here, THE PIPELINE KIND needed the same; the same checks, words, calls and
    metric seams in the same order): ensemble/meta_pipeline_run.mojo `meta_score_composed`."""
    return meta_score_composed(slot[].plans[0], slot[].states[0], x, n, k, slot[].kind == META_RFE_CLASSIFIER,
                               slot[].classes, call[], "an RFE")


def _call_rfe(slot: _SlotPtr, call: _CallPtr, operation: Int) raises:
    """`_call_rfe_rows`, and the slot it made (a slot X's kept columns) freed, returned or raised."""
    var slots = List[MemberHandoff]()
    try:
        _call_rfe_rows(slot, call, operation, slots)
    except error:
        _ = member_handoffs_free(slots)
        raise error^
    _slots_done(slots, _name(slot[].kind))


def _call_rfe_rows(slot: _SlotPtr, call: _CallPtr, operation: Int, mut slots: List[MemberHandoff]) raises:
    """RFE.predict / predict_proba / decision_function / score / transform: the kept columns of X, then the
    final estimator's own call on them (`self.estimator_.<op>(self.transform(X)[, y])`); transform writes
    the block. The caller's dst, y, weights and flags are the final call's."""
    _fitted(slot)
    if slot[].rfe_door_at == META_RFE_DOOR_MASK:
        raise Error(slot[].rfe_door.copy())  # lane w550-a2a: the mask's read raises (META_RFE_DOOR_MASK)
    if operation == MEMBER_OP_PREDICT and (call[].flags & MEMBER_FAMILY_QUERY) != 0:
        # get_support (lane lack-a2): RFE_QUERY_SUPPORT reads no X; its RESULT is the export block the method names
        # (META_BLOCK_RFE_MASK, or META_BLOCK_RFE_INDICES for indices=True), so the query only checks the fit (above)
        if call[].block != RFE_QUERY_SUPPORT and call[].block != RFE_QUERY_SUPPORT + 1:
            raise Error("member ABI: an RFE member answers queries 0 (get_support) and 1 (its indices) only, not "
                + String(call[].block))
        return
    var mode = _rfe_mode(slot[].words)
    if ((mode == RFE_MODE_FROM_MODEL or mode == RFE_MODE_SEQUENTIAL) and operation != MEMBER_OP_TRANSFORM
            and operation != MEMBER_OP_INVERSE_TRANSFORM):
        # lane w550-a2: SelectFromModel and SequentialFeatureSelector transform only (`_rfe_mask`)
        member_unsupported(_rfe_class(slot[].words), operation)
    if operation == MEMBER_OP_TRANSFORM and len(slot[].rfe_columns) == 0:
        # a selector that kept no column (lane w550-a2): scikit-learn's transform answers X[:, []], n x 0
        if call[].x.cols != slot[].features:
            raise Error("ValueError: X has " + String(call[].x.cols) + " features, but " + _rfe_class(slot[].words)
                        + " is expecting " + String(slot[].features) + " features as input.")
        call[].out_cols = 0
        return
    var name = _name(slot[].kind)
    if call[].row_index.rows > 0 or call[].column_index.rows > 0:
        raise Error("TypeError: an RFE member reads whole host views (no row or column index)")
    var mask = _rfe_mask(slot)
    if operation == MEMBER_OP_PREDICT_PROBA and (mask & MEMBER_CAN_PREDICT_PROBA) == 0:
        member_unsupported(name, operation)
    if operation == MEMBER_OP_DECISION and (mask & MEMBER_CAN_DECISION) == 0:
        member_unsupported(name, operation)
    if operation == MEMBER_OP_INVERSE_TRANSFORM:
        # lane w520-s5 (scikit-learn's SelectorMixin.inverse_transform): X (n x k, the kept columns) back to the fitted
        # width, each kept column in its place and every removed column zero; host copies, as transform's gather
        # (`_rfe_block`). Once per call: one pass over the n x k words.
        var kk = len(slot[].rfe_columns)
        var dd = slot[].features
        var rows = call[].x.rows
        if call[].x.cols == 0 and rows > 0:
            # (lane w696b: scikit-learn's check_array, before the width is compared; x_prep/select_member.mojo's rule)
            raise Error("ValueError: Found array with 0 feature(s) (shape=(" + String(rows) + ", 0)) while a minimum "
                        + "of 1 is required.")
        if call[].x.cols != kk or not call[].x.dense_host(MEMBER_F32):
            raise Error("ValueError: X has a different shape than during fitting.")
        if not call[].dst.dense_host(MEMBER_F32) or call[].dst.rows != rows or call[].dst.cols != dd:
            raise Error("TypeError: an RFE member writes inverse_transform as dense host float32 rows of its "
                        + String(dd) + " fitted features")
        var src_at = call[].x.data
        var dst_at = call[].dst.data
        var cols_at = Int(slot[].rfe_columns.unsafe_ptr())
        var tasks = max(1, min(rows, native_unit_cores()))
        var per = (rows + tasks - 1) // tasks

        def _part(t: Int) {imm src_at, imm dst_at, imm cols_at, imm rows, imm kk, imm dd, imm per}:
            # row tasks across the host cores (rows are independent; copies only, the same words in any split)
            var src = _F32P(unsafe_from_address=src_at)
            var dst = _F32P(unsafe_from_address=dst_at)
            var cols = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=cols_at)
            for r in range(t * per, min(rows, t * per + per)):  # small-loop(one task's rows)
                for c in range(dd):  # small-loop(one row's fitted features: zeros first)
                    dst[unsafe_offset=r * dd + c] = Float32(0)
                for j in range(kk):  # small-loop(one row's kept columns)
                    dst[unsafe_offset=r * dd + Int(cols[unsafe_offset=j])] = src[unsafe_offset=r * kk + j]

        host_parallelize(_part, tasks, 2 * rows * dd)
        _ = len(slot[].rfe_columns)  # read by the tasks above
        call[].out_cols = dd
        return
    # lane w520-s5: predict_log_proba is PREDICT_PROBA with the family query SEARCH_QUERY_LOG_PROBA (the search kinds'
    # number): the final estimator's probabilities on the kept columns, then their natural log in place
    var log_proba = (operation == MEMBER_OP_PREDICT_PROBA and (call[].flags & MEMBER_FAMILY_QUERY) != 0
                     and call[].block == SEARCH_QUERY_LOG_PROBA)
    var block = _rfe_block(slot, call, name, slots)
    # where the kept columns are: the block, or the slot's word
    var kept = member_x_word(slots[0].view()) if len(slots) > 0 else Int(block.unsafe_ptr())
    var n = call[].x.rows
    var k = len(slot[].rfe_columns)
    if operation == MEMBER_OP_SCORE and mode == RFE_MODE_CV:
        # scikit-learn 1.9.1 _rfe.py RFECV.score: `self._get_scorer()(self, X, y)`, the `scoring` scorer (None:
        # "accuracy" for a classifier, "r2" otherwise, never the estimator's own score) on this RFECV's predictions,
        # i.e. estimator_ on the kept columns. The scorer is the cross-validation carrier's (base plan 1, admitted with
        # that scoring at the fit, ensemble/meta_admit_named.mojo `_selector_renew`): a new unfitted carrier state lends
        # its scorer words to the search's FITTED UNIT score (`_search_state_score`), which fits nothing. Once per call.
        if not call[].y.given():
            raise Error("TypeError: RFECV.score() missing 1 required positional argument: 'y'")
        if len(slot[].base_plans) < 2:
            # (its construction admits the carrier from its parameters, a loaded model's included:
            # model_selection/meta_admit_select.mojo `_construction_carrier`)
            raise Error("RuntimeError: mojolearn core: this RFECV's plan holds no scorer (its construction admits one)")
        var cplan = slot[].base_plans[1].copy()
        var carrier = member_new(cplan)
        try:
            var cslot = _SlotPtr(unsafe_from_address=_held(carrier.state))
            if len(slot[].scorer_words) > 0:
                # lane w720: a loaded RFECV: its carrier is the construction's (scoring None), the scorer the saved fit's
                _scorer_take(cslot, slot[].scorer_words, slot[].plans[0].route.device)
            var labels = slot[].classes if slot[].kind == META_RFE_CLASSIFIER else 0
            call[].value = _search_state_score(cslot, slot[].plans[0], slot[].masks[0], slot[].states[0],
                                               kept, n, k, 0, call[].y.data, labels,
                                               max(call[].y.cols, 1))
        finally:
            member_free(cplan, carrier)
        _ = len(block)  # read by the score above
        call[].out_cols = 1
        return
    if operation == MEMBER_OP_SCORE:
        var base_mask = slot[].base_masks[0] if len(slot[].base_masks) > 0 else 0
        if (base_mask & MEMBER_CAN_SCORE) == 0:
            # lane smoke-rest (smoke 17b5d89640 identity.x-prep-score-edges-rfe-methods: "a RFE member has no score"):
            # the base's score composed from its PREDICT, as the core scores that class (`_rfe_mask`). Once per call
            call[].value = _rfe_score_composed(slot, call, kept, n, k)
            _ = len(block)  # read by the base's predict above
            return
    if operation == MEMBER_OP_TRANSFORM:
        if not call[].dst.dense_host(MEMBER_F32) or call[].dst.rows != n or call[].dst.cols != k:
            raise Error("TypeError: an RFE member writes transform as dense host float32 rows of its "
                        + String(k) + " kept columns")
        if n * k > 0:
            unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data), src=block.unsafe_ptr(), count=n * k)
        call[].out_cols = k
        return
    var plan = slot[].plans[0].copy()
    var inner = member_call_of(plan, slot[].states[0])
    inner.x = member_word_view(kept, n, k)
    inner.y = call[].y
    inner.weights = call[].weights
    inner.dst = call[].dst
    # lane w695b: scikit-learn's RFE.predict_log_proba is `estimator_.predict_log_proba` on the kept columns: the
    # final estimator's OWN method where its class has one (`meta_log_proba_own`: a LinearDiscriminantAnalysis answers
    # it in the log domain, finite where its float32 probability is 0, and the log of predict_proba answered -inf),
    # else the log of its predict_proba as before. Three integer compares per predict_log_proba call
    var own_log = log_proba and meta_log_proba_own(plan, inner, call[].flags)
    if not own_log:
        inner.flags = (call[].flags & ~MEMBER_FAMILY_QUERY) if log_proba else call[].flags
        member_call_options(plan, inner)  # the estimator's call-stage option words, after the flags (lane nested-meta)
        _ = member_call(plan.member, operation, inner)
    _ = len(block)  # read through the final estimator's call above
    call[].value = inner.value
    call[].out_cols = inner.out_cols
    if log_proba and not own_log:
        meta_log_in_place(call[].dst)


def _outputs_rfe_fitted(call: _CallPtr, slot: _SlotPtr) raises:
    """THE RFE KIND's outputs after a fit or an import: transform its kept columns (float32), every other
    operation its final estimator's."""
    var asked = call[].flags
    if asked == MEMBER_OP_TRANSFORM:
        # (lane w696b: a SelectFromModel / SequentialFeatureSelector that kept no column answers scikit-learn's n x 0, as
        # x_prep/select_member.mojo's selectors; 0 is the core's "not sized" and was refused)
        var kept = len(slot[].rfe_columns)
        call[].out_cols = kept if kept > 0 else MEMBER_COLS_ZERO_WIDTH
        call[].out_dtype = MEMBER_F32
    elif asked == MEMBER_OP_INVERSE_TRANSFORM:
        call[].out_cols = slot[].features  # lane w520-s5: the fitted width (`_call_rfe`)
        call[].out_dtype = MEMBER_F32
    elif len(slot[].states) == 0 or _rfe_mode(slot[].words) == RFE_MODE_SEQUENTIAL:
        # lane w550-a2: SequentialFeatureSelector keeps no estimator (transform only)
        member_unsupported(_rfe_class(slot[].words), asked)
    else:
        var plan = slot[].plans[0].copy()
        var inner = member_call_of(plan, slot[].states[0])
        call[].out_cols = member_outputs_of(plan, inner, asked)
        call[].out_dtype = inner.out_dtype
    call[].classes = slot[].classes


def _outputs_rfe(call: _CallPtr, base: MemberPlan, words: List[Float64], classes: Int) raises:
    """THE RFE KIND's outputs before a fit: transform n_features_to_select over the caller's X width
    (float32), every other operation its estimator's plan's."""
    var asked = call[].flags
    if asked == MEMBER_OP_TRANSFORM:
        if _rfe_mode(words) != RFE_MODE_RFE:
            # lane w550-a2: a selector's kept count is chosen by its fit (its threshold, its cross-validation). Lane w696:
            # the words say "known after its fit", the phrase core/member_present_entry.mojo `_WIDTH_AFTER_FIT` reads to
            # present fit_transform as a RESULT the fit sizes (the C root's `_fit_output_result`); "chosen by its fit"
            # made every SelectFromModel / RFECV / SequentialFeatureSelector fit_transform a refusal
            raise Error("NotFittedError: a " + _rfe_class(words) + " member's output width (its kept columns) is "
                        + "known after its fit")
        call[].out_cols = _rfe_selected(words, max(call[].x.cols, 1))
        call[].out_dtype = MEMBER_F32
        call[].classes = classes
        return
    var plan = base.copy()
    plan.classes = classes
    call[].out_cols = member_outputs(plan, asked, max(call[].x.cols, 1), max(call[].y.cols, 1))
    call[].out_dtype = member_output_dtype(plan, asked, max(call[].x.cols, 1), max(call[].y.cols, 1),
                                           MEMBER_DTYPE_UNSAID)
    call[].classes = classes


# ------------------------------------------------------------ THE PIPELINE KIND (lane w25-pipeline)


def _pipe_step_codes(slot: _SlotPtr, call: _CallPtr, classes: Int, mut made: PipeFit) raises:
    """A Pipeline that ends in an estimator that reads the label -1 as no label (its rows' code is -1), one of whose steps
    before it reads y: scikit-learn hands that step y as given, so -1 is a class to it (lane w973). Its codes, one more
    than the fit's each, so -1 is class 0, are made once, kept with the fit's blocks, when the fit's rows hold one. A
    compare a step for any other classifier Pipeline, once per fit."""
    var last = slot[].pipe_nodes.chain.last()
    var reads = False
    for i in range(last):  # small-loop(the steps before the last)
        reads = reads or (slot[].pipe_nodes.chain.steps[i].mask & MEMBER_IGNORES_Y) == 0
    if reads and _frozen_plan(slot[].plans[slot[].pipe_nodes.chain.steps[last].plan]):
        _pipe_frozen_codes(slot, call, classes, last, made)
        return
    if not reads or not _semi_unit(slot[].plans[slot[].pipe_nodes.chain.steps[last].plan]):
        return
    var n = call[].y.rows
    var steps = _rows_entry()
    if msel_rows_where_i32(steps, call[].y.data, n, -1, 0, 0) == 0:
        return
    var table = List[Int32](capacity=classes + 1)
    for c in range(classes + 1):  # small-loop(the classes)
        table.append(Int32(c))
    made.blocks.append(List[Float32](length=max(n, 1), fill=0.0))  # (int32 words in a block the state keeps)
    made.step_codes = Int(made.blocks[len(made.blocks) - 1].unsafe_ptr())
    made.step_classes = classes + 1
    _ = msel_place_i32(steps, Int(table.unsafe_ptr()), len(table), call[].y.data, n, made.step_codes)
    _ = len(table)  # read through its address by the step
    for i in range(last):  # small-loop(the steps before the last: their later calls read the count from their plan)
        var u = slot[].pipe_nodes.chain.steps[i].plan
        if (slot[].masks[u] & MEMBER_CAN_CLASSIFIER) != 0:
            slot[].plans[u].classes = classes + 1


def _pipe_frozen_codes(slot: _SlotPtr, call: _CallPtr, classes: Int, last: Int, mut made: PipeFit) raises:
    """A Pipeline that ends in a FrozenEstimator, one of whose other steps reads y (lane w1001): scikit-learn hands that
    step y as given, whatever classes the frozen classifier answers, so its classes are the ones y holds. The admission's
    (`meta_state_pipe_own`), or, for a fit in the codes of more classes than its rows hold (a search's, which codes y over
    the frozen classifier's classes and y's), those of them the rows hold: one count a class, then one placing of the
    codes, on the column's own route. Nothing where the rows hold every class of the fit."""
    var values = List[Float32]()
    if slot[].pipe_own_classes > 0:
        made.step_classes = slot[].pipe_own_classes
        made.step_codes = Int(slot[].pipe_own_codes.unsafe_ptr())  # (the slot's until the next admission)
    else:
        var n = call[].y.rows
        var steps = _rows_entry()
        var table = List[Int32](capacity=classes + 1)
        table.append(Int32(-1))
        var held = 0
        var numbered = len(made.label_values) > 0
        var seen = msel_rows_where_i32(steps, call[].y.data, n, -1, 0, 0)
        var c = 0
        while seen < n:  # driver-loop: over the classes of the codes, until every row has its own (one count each)
            var count = msel_rows_where_i32(steps, call[].y.data, n, c, 0, 0)
            if numbered and count > 0:
                if c >= len(made.label_values):
                    raise Error("member ABI: a Pipeline's class code is outside its label values")
                values.append(made.label_values[c])
            table.append(Int32(held) if count > 0 else Int32(-1))
            held += 1 if count > 0 else 0
            seen += count
            c += 1
        if held == 0 or (held == classes and c == classes):
            return
        made.blocks.append(List[Float32](length=max(n, 1), fill=0.0))  # (int32 words in a block the state keeps)
        made.step_codes = Int(made.blocks[len(made.blocks) - 1].unsafe_ptr())
        made.step_classes = held
        _ = msel_place_i32(steps, Int(table.unsafe_ptr()), len(table), call[].y.data, n, made.step_codes)
        _ = len(table)  # read through its address by the step
        if numbered:
            made.label_values = values^
    for i in range(last):  # small-loop(the steps before the last: their later calls read the count from their plan)
        var u = slot[].pipe_nodes.chain.steps[i].plan
        if (slot[].masks[u] & MEMBER_CAN_CLASSIFIER) != 0:
            slot[].plans[u].classes = made.step_classes


def _pipe_step_weights(slot: _SlotPtr, rows: Int, mut made: PipeFit) raises:
    """`step__sample_weight` (scikit-learn's Pipeline.fit): the weight column of each step given one, by its place in the
    chain, for its fit (ensemble/meta_pipeline_run.mojo `_fit_step`). A search takes them too: it hands them to its
    candidates and scorers. A keyword of a step deeper down goes with that step's plan (`_fit_pipe`). Once per fit given
    such weights."""
    var steps = len(slot[].pipe_nodes.chain.steps)
    made.step_weights = List[List[Float32]](length=steps, fill=List[Float32]())
    for j in range(slot[].step_weights.count()):  # small-loop(the keywords)
        if len(slot[].step_weights.columns[j]) != rows:
            raise Error("ValueError: sample_weight.shape == (" + String(len(slot[].step_weights.columns[j]))
                        + ",), expected (" + String(rows) + ",)!")
    for i in range(steps):  # small-loop(the steps)
        var j = slot[].step_weights.of_step(slot[].pipe_nodes.chain.steps[i].step)
        if j < 0:
            continue
        var u = slot[].pipe_nodes.chain.steps[i].plan
        if (slot[].masks[u] & MEMBER_CAN_SAMPLE_WEIGHT) == 0 and not meta_searches(slot[].plans[u]):
            raise Error("TypeError: fit() got an unexpected keyword argument 'sample_weight'")
        made.step_weights[i] = slot[].step_weights.columns[j].copy()


def _fit_pipe(slot: _SlotPtr, call: _CallPtr) raises:
    """Pipeline.fit (ensemble/meta_pipeline_run.mojo `pipe_fit`, its module note): each classifier step's plan takes
    the fit's class count (its later calls read it from the plan, `member_call_of`), then the steps are fitted in
    order; the fitted states, the float32 blocks between the steps and the steps' notices become the state's."""
    var classifier = slot[].kind == META_PIPE_CLASSIFIER
    var classes = call[].classes if classifier else 0
    for u in range(len(slot[].plans)):  # driver-loop: over the fitted steps (their class count, once per fit)
        slot[].plans[u].classes = classes if (slot[].masks[u] & MEMBER_CAN_CLASSIFIER) != 0 else 0
    var made = PipeFit(len(slot[].plans))
    made.label_values = slot[].pipe_label_values.copy()  # lane w28-compose: empty unless a step reads y as numbers
    if classes > 0:
        _pipe_step_codes(slot, call, classes, made)
    if made.step_codes != 0 and made.step_classes == classes + 1 and len(made.label_values) == classes:
        made.label_values.insert(0, Float32(-1.0))  # (the label -1, a class to the steps before the last)
    if (classes > 0 and len(made.label_values) > 0
            and len(made.label_values) != (made.step_classes if made.step_codes != 0 else classes)):
        raise Error("member ABI: a Pipeline's steps read y as numbers, one a class of the y they are fitted on")
    # (lane w974) the last step is handed y as this pipeline is, and told where the label -1 stands when this one was
    var tells = False
    if classifier and len(slot[].kepts) > 0 and slot[].pipe_nodes.chain.last() >= 0:
        tells = kept_form(slot[].plans[slot[].pipe_nodes.chain.steps[slot[].pipe_nodes.chain.last()].plan]) != KEPT_NONE
    # audit w974a: and which of its admission's classes this pipeline's rows hold, for a search at its end
    var among = len(slot[].held_told) > 2
    if among:
        among = held_form(slot[].plans[slot[].pipe_nodes.chain.steps[slot[].pipe_nodes.chain.last()].plan])
    # lane w983: a step below which another one reads y as numbers is told them too, as this pipeline hands it y
    var valued = List[Int]()
    for u in range(len(slot[].plans) if classifier and len(slot[].pipe_label_values) > 0 else 0):  # small-loop(the steps)
        if values_form(slot[].plans[u]):
            valued.append(u)
    var stepped = slot[].step_weights.count() > 0  # (lane w1001: `step__sample_weight`)
    if stepped:
        _pipe_step_weights(slot, call[].x.rows, made)
    if len(slot[].seed_specs) > 0 or tells or among or len(valued) > 0 or stepped:
        # THE SEED OF EVERY NESTED FIT: each step is fitted once; its copy takes its seed in step order, before the
        # first step runs (one length test for a pipeline given no stream)
        var seeded = _seeded_plans(slot)
        for i in range(len(valued)):  # small-loop(those steps)
            if valued[i] == slot[].pipe_nodes.chain.steps[slot[].pipe_nodes.chain.last()].plan:
                meta_values_tell(seeded[valued[i]], slot[].pipe_label_values)
            else:
                meta_values_tell(seeded[valued[i]], made.label_values)
        if tells:
            meta_kept_tell(seeded[slot[].pipe_nodes.chain.steps[slot[].pipe_nodes.chain.last()].plan], slot[].kepts)
        if among:
            var places = List[Int32]()
            for c in range(2, len(slot[].held_told)):  # small-loop(the classes its rows hold)
                places.append(Int32(slot[].held_told[c]))
            meta_held_tell(seeded[slot[].pipe_nodes.chain.steps[slot[].pipe_nodes.chain.last()].plan],
                           slot[].held_told[0], slot[].held_told[1], places)
        for i in range(len(slot[].pipe_nodes.chain.steps) if stepped else 0):  # small-loop(the steps of such a fit)
            var below = slot[].step_weights.below(slot[].pipe_nodes.chain.steps[i].step)
            if below.count() > 0:
                meta_steps_tell(seeded[slot[].pipe_nodes.chain.steps[i].plan], below, List[Int32]())
        pipe_fit(slot[].pipe_nodes, seeded, call[], classifier, made)
        _ = len(seeded)  # read by the steps' fits by address (their option words)
    else:
        pipe_fit(slot[].pipe_nodes, slot[].plans, call[], classifier, made)
    swap(slot[].states, made.states)
    for i in range(len(made.step_weights)):  # small-loop(the steps of a fit given weights: kept as its other blocks are)
        var column = List[Float32]()
        swap(column, made.step_weights[i])
        if len(column) > 0:
            made.blocks.append(column^)
    swap(slot[].pipe_blocks, made.blocks)
    for i in range(len(made.owner)):  # small-loop(the steps' fit notices, in fit order)
        slot[].notice_owner.append(made.owner[i])
        slot[].notice_words.append(made.notices[i].copy())
    slot[].classes = classes
    slot[].widths = List[Int]()


def _call_pipe(slot: _SlotPtr, call: _CallPtr, operation: Int) raises:
    """Every call of a fitted Pipeline but FIT, EXPORT and IMPORT (ensemble/meta_pipeline_run.mojo `pipe_call`,
    `pipe_inverse`): refused in the ABI's words when its kind-exact mask lacks the call (scikit-learn's `available_if`
    AttributeError: the final step, or a step for inverse_transform, has no such method)."""
    _fitted(slot)
    var name = _name(slot[].kind)
    var classifier = slot[].kind == META_PIPE_CLASSIFIER
    var mask = slot[].pipe_nodes.answers
    var needs = 0
    if operation == MEMBER_OP_PREDICT:
        needs = MEMBER_CAN_PREDICT
    elif operation == MEMBER_OP_PREDICT_PROBA:
        needs = MEMBER_CAN_PREDICT_PROBA
    elif operation == MEMBER_OP_DECISION:
        needs = MEMBER_CAN_DECISION
    elif operation == MEMBER_OP_SCORE:
        needs = MEMBER_CAN_SCORE
    elif operation == MEMBER_OP_TRANSFORM:
        needs = MEMBER_CAN_TRANSFORM
    elif operation == MEMBER_OP_SCORE_SAMPLES:
        needs = MEMBER_CAN_SCORE_SAMPLES
    elif operation == MEMBER_OP_INVERSE_TRANSFORM:
        needs = MEMBER_CAN_INVERSE_TRANSFORM
    if needs == 0 or (mask & needs) == 0:
        member_unsupported(name, operation)
    if operation == MEMBER_OP_INVERSE_TRANSFORM:
        pipe_inverse(slot[].pipe_nodes, slot[].plans, slot[].states, call[])
        return
    pipe_call(slot[].pipe_nodes, slot[].plans, slot[].states, call[], operation, classifier, slot[].classes, name)


# ------------------------------------------------------------ THE UNION KIND (lane w25-pipeline)


def _fit_entry_texts(slot: _SlotPtr, call: _CallPtr, code: Int, columns: List[Int32], picked: TableColumns,
                     mut blocks: List[List[Float32]]) raises:
    """One entry of a union fitted on its columns of a table X, some of them texts (lane w938a; `picked`, their keys): the
    member set hands its units a dense X alone, so such an entry is fitted here, on a gathered block kept in `blocks`
    until it owns what it reads. One entry after another, each one's rows on every core (its sort, its search and its
    program); its state and its fit notices are the union's at once, freed with the others' when a later entry
    refuses. The plan, its seed and y as `_add_drawn` hands them."""
    blocks.append(_gather_columns(call[].x, columns))
    slot[].plans[code].classes = 0
    var plan = slot[].plans[code].copy()
    _seed_unit(slot, code, plan)
    var fit = member_new(plan)
    slot[].states[code] = fit.state
    fit.x = MemberMatrix(Int(blocks[len(blocks) - 1].unsafe_ptr()), call[].x.rows, len(columns))
    picked.lend(fit)
    if call[].y.given():
        fit.y = MemberMatrix(call[].y.data, call[].x.rows, 1, MEMBER_F32)
    member_fit_own(plan, fit)
    _ = member_call(plan.member, MEMBER_OP_FIT, fit)
    member_step_notices(plan, fit.state, code, slot[].notice_owner, slot[].notice_words)
    _ = len(plan.params)  # its words were lent to the fit


def _fit_union[texts: Bool](slot: _SlotPtr, call: _CallPtr) raises:
    """FeatureUnion.fit / ColumnTransformer.fit (ensemble/meta_union_run.mojo module note): the estimator entries are
    independent units, fitted as ONE member set over the caller's X (the GIL-free kinds on host workers, every core),
    each drawing its own columns (the set's column draw; none for an entry over every column), y as the fit's float32
    targets (address 0 without y). An entry fitted on a drawn block owns its rows before the drawn blocks go (THE
    LIFETIME RULE, `_own_drawn`).
    AN EMPTY SELECTION (an empty list or mask, a slice over no column, a remainder estimator with no column left; lane
    w35-core, was refused in words by lane w33-compose-audit, and before that fitted on EVERY column: the set reads
    column count 0 as all of X): scikit-learn's `_iter(skip_empty_columns=True)` leaves that entry UNFITTED and gives
    it no output column. So here: it never enters the set, its nested state stays 0 (unfitted), transform and OUTPUTS
    give it width 0 (ensemble/meta_union_run.mojo), get_feature_names_out skips it (ensemble/meta_names_run.mojo),
    named_transformers_ hands out its unfitted clone (ensemble/meta_admit_result.mojo), and the save walk writes it as
    a nested member with no state (core/member_meta_archive.mojo, as a search fitted with refit=False).
    `texts` (lane w938a): X is a table with columns of texts. An entry that selects one and takes it is fitted apart
    (`_fit_entry_texts`); one that reads numbers, or 'passthrough', is refused a column of texts; every other entry is
    the set's, as for any X."""
    var u = union_parse(slot[].words)
    var d = call[].x.cols
    var m = len(slot[].plans)
    var y = call[].y.data if call[].y.given() else 0
    var run = _set_of_call(slot, call, MEMBER_F32)
    var columns = List[List[Int32]](capacity=m)  # each entry's drawn columns, alive past the set's fits
    var drawn = List[Bool](length=max(m, 1), fill=False)
    var units = List[Int](capacity=m)  # the set's units' nested indices, in set order (an empty entry has none)
    var text_blocks = List[List[Float32]]()  # `texts` only: the blocks of the entries fitted apart
    comptime if texts:
        # every selection is checked before anything is fitted (CHECK FIRST)
        for e in range(u.count()):  # driver-loop: over the entries (their columns' info rows, once each)
            if u.codes[e] != UNION_DROP and (u.codes[e] < 0 or (slot[].masks[u.codes[e]] & MEMBER_X_TEXTS) == 0):
                table_columns_numbers(call[].x_text_info, union_columns(u, e, d))
        slot[].states = List[Int](length=m, fill=0)
    for e in range(u.count()):  # driver-loop: over the entries (admission into the set, once each)
        var code = u.codes[e]
        if code < 0:
            continue
        comptime if texts:
            if (slot[].masks[code] & MEMBER_X_TEXTS) != 0:
                var own = union_columns(u, e, d)
                var picked = table_select(call[].x_text, call[].x_text_info, own)
                if picked.keyed > 0:
                    drawn[code] = True
                    _fit_entry_texts(slot, call, code, own, picked, text_blocks)
                    continue
        if u.sels[e] == UNION_SEL_ALL:
            columns.append(List[Int32]())
            units.append(code)
            _add_drawn(slot, run, code, 0, y, 0, _draw(call), _draw_count(call), 0, 0)
        else:
            var cols = union_columns(u, e, d)
            if len(cols) == 0:
                continue  # AN EMPTY SELECTION (doc above): unfitted, no column
            columns.append(cols^)
            drawn[code] = True
            units.append(code)
            ref kept = columns[len(columns) - 1]
            _add_drawn(slot, run, code, 0, y, 0, _draw(call), _draw_count(call), Int(kept.unsafe_ptr()), len(kept))
    if len(units) > 0:
        _fit_offered(slot, run, call, m)
    comptime if not texts:
        slot[].states = List[Int](length=m, fill=0)
    for v in range(len(run.states)):  # driver-loop: over the set's units (their states change owner, by nested index)
        slot[].states[units[v]] = run.states[v]
        member_step_notices(run.plans[v], run.states[v], units[v], slot[].notice_owner, slot[].notice_words)
        run.states[v] = 0
    _own_drawn(slot, drawn)
    _ = len(columns)  # read by the set's column draws above
    _ = len(text_blocks)  # owned by their entries' states now
    slot[].classes = 0
    slot[].widths = List[Int]()
    if slot[].kind == META_COLUMNS:
        # sparse_output_, on the rows this fit read
        var gathered = List[Int64]()
        var x = _gather_view(call[].x, call[].row_index, gathered) if _index_given(call) else call[].x
        slot[].words = union_sparse_decided(slot[].plans, slot[].masks, slot[].states, slot[].words, x, call[])
        _ = len(gathered)  # read through `x` above


def _call_union(slot: _SlotPtr, call: _CallPtr, operation: Int) raises:
    """FeatureUnion / ColumnTransformer transform (ensemble/meta_union_run.mojo `union_transform`); every other call
    is refused in the ABI's words (they are transformers)."""
    _fitted(slot)
    if operation != MEMBER_OP_TRANSFORM:
        member_unsupported(_name(slot[].kind), operation)
    if call[].row_index.rows > 0 or call[].column_index.rows > 0:
        raise Error("TypeError: a " + _name(slot[].kind) + " member reads whole host views (no row or column index)")
    if call[].x_text.rows > 0:  # lane w938a: a table with columns of texts
        union_transform[True](slot[].plans, slot[].masks, slot[].states, slot[].words, call[])
    else:
        union_transform[False](slot[].plans, slot[].masks, slot[].states, slot[].words, call[])


# ------------------------------------------------------------ THE TRANSFORMED-TARGET KIND (lane w25-pipeline)


def _fit_ttr(slot: _SlotPtr, call: _CallPtr) raises:
    """TransformedTargetRegressor.fit (ensemble/meta_ttr_run.mojo `ttr_fit`): the transformed float32 targets kept in
    the state (`pipe_blocks`: its regressor may borrow them) until the next fit or FREE."""
    var made = TtrFit(len(slot[].plans))
    if len(slot[].seed_specs) > 0:
        # THE SEED OF EVERY NESTED FIT: the regressor's and the transformer's one fit each (`_seeded_plans`)
        var seeded = _seeded_plans(slot)
        ttr_fit(seeded, slot[].words, call[], made)
        _ = len(seeded)  # read by the fits by address (their option words)
    else:
        ttr_fit(slot[].plans, slot[].words, call[], made)
    swap(slot[].states, made.states)
    var targets = List[Float32]()
    swap(targets, made.targets)
    slot[].pipe_blocks = List[List[Float32]]()
    slot[].pipe_blocks.append(targets^)
    for i in range(len(made.owner)):  # small-loop(the two members' fit notices, in fit order)
        slot[].notice_owner.append(made.owner[i])
        slot[].notice_words.append(made.notices[i].copy())
    slot[].classes = 0
    slot[].widths = List[Int]()


def _call_ttr(slot: _SlotPtr, call: _CallPtr, operation: Int) raises:
    """TransformedTargetRegressor predict and score (ensemble/meta_ttr_run.mojo); every other call refused in the ABI's
    words."""
    _fitted(slot)
    if call[].row_index.rows > 0 or call[].column_index.rows > 0:
        raise Error("TypeError: a TransformedTargetRegressor member reads whole host views (no row or column index)")
    if not call[].x.dense_host(MEMBER_F32):
        raise Error("TypeError: a TransformedTargetRegressor member reads X as a dense host float32 view")
    if operation == MEMBER_OP_PREDICT:
        ttr_predict(slot[].plans, slot[].states, slot[].words, call[])
    elif operation == MEMBER_OP_SCORE:
        call[].value = ttr_score(slot[].plans, slot[].states, slot[].words, call[])
    else:
        member_unsupported(_name(slot[].kind), operation)


# ------------------------------------------------------------ THE MORE KINDS (lane w550-a7)
#
# scikit-learn 1.9.1's OneVsOneClassifier, OutputCodeClassifier, ClassifierChain, RegressorChain,
# SelfTrainingClassifier, FixedThresholdClassifier, TunedThresholdClassifierCV and FrozenEstimator on THE UNIT KINDS'
# machinery: the base estimator's plan copied per unit (`_expand`), independent units fitted as ONE member set over the
# caller's X (`_set_of`, `_add` / `_add_drawn` with each unit's row draw, target and column draw: the GIL-free kinds on
# the host's workers, a device member on its device), each unit's answers read through its member (`_member_of` /
# `member_f32_block`, `_codes_into`, `_unit_answer`); the arithmetic between them is ensemble/meta_more_run.mojo's.
# A driver loop runs only over model structure: the chain's members (each reads the columns the earlier ones made),
# the self-training rounds, the folds and thresholds of a tuned threshold. The kinds are not indexed (`_indexed_kind`):
# a caller's row index is gathered once at the entry (`_fit`, `_operate_gathered`).


#: The most int32 label words one batch of a tuned threshold's candidate thresholds holds (`_fit_tuned`: one glue call
#: labels a batch of thresholds over a fold's test rows; 2^24 words, 64 MiB, bound the batch's memory on any input size
#: while a fold of up to 2^24 / 100 rows still labels scikit-learn's default 100 thresholds in one call).
comptime _TUNED_LABEL_WORDS = 1 << 24


def _more_log_kind(kind: Int) -> Bool:
    """The more kinds with predict_log_proba (META_QUERY_LOG_PROBA, `_log_proba_meta`: the log of their
    predict_proba)."""
    return (kind == META_CHAIN_CLASSIFIER or kind == META_SELF_TRAINING or kind == META_FIXED_THRESHOLD
            or kind == META_TUNED_THRESHOLD or kind == META_FROZEN)


def _more_mask(kind: Int, base: Int) -> Int:
    """The kind-exact capability mask of a more kind over its base's mask `base`: what scikit-learn's class answers
    (its `available_if` rules), fit, export and import always, the base's GIL bits and notices; never sample weights
    (scikit-learn routes none to these fits)."""
    var mask = MEMBER_CAN_FIT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_BORROWS_FIT
    mask |= base & (MEMBER_GIL_FREE | MEMBER_GIL_DOOR | MEMBER_CAN_NOTICES)
    if kind == META_FROZEN:
        # FrozenEstimator: every method its estimator has (`__getattr__`), fit doing nothing
        return mask | (base & (MEMBER_CAN_PREDICT | MEMBER_CAN_PREDICT_PROBA | MEMBER_CAN_DECISION | MEMBER_CAN_SCORE
                               | MEMBER_CAN_TRANSFORM | MEMBER_CAN_INVERSE_TRANSFORM | MEMBER_CAN_SCORE_SAMPLES
                               | MEMBER_CAN_CLASSIFIER | MEMBER_CAN_MULTI_OUTPUT))
    var scores = (base & (MEMBER_CAN_DECISION | MEMBER_CAN_PREDICT_PROBA)) != 0
    if kind == META_OVO:
        mask |= MEMBER_CAN_CLASSIFIER
        if (base & MEMBER_CAN_PREDICT) != 0 and scores:
            mask |= MEMBER_CAN_PREDICT | MEMBER_CAN_DECISION
        if (base & MEMBER_CAN_PARTIAL_FIT) != 0:
            mask |= MEMBER_CAN_PARTIAL_FIT
    elif kind == META_ECOC:
        mask |= MEMBER_CAN_CLASSIFIER
        if scores:
            mask |= MEMBER_CAN_PREDICT
    elif kind == META_CHAIN_CLASSIFIER or kind == META_CHAIN_REGRESSOR:
        mask |= MEMBER_CAN_MULTI_OUTPUT | MEMBER_CAN_SCORE
        if (base & MEMBER_CAN_PREDICT) != 0:
            mask |= MEMBER_CAN_PREDICT
        if kind == META_CHAIN_CLASSIFIER:
            # (audit w550-a7a: a cv fold lacking a class warns, `_chain_cv_column`: the kind keeps notices)
            mask |= (base & (MEMBER_CAN_PREDICT_PROBA | MEMBER_CAN_DECISION)) | MEMBER_CAN_NOTICES
    else:
        mask |= MEMBER_CAN_CLASSIFIER | (base & (MEMBER_CAN_PREDICT_PROBA | MEMBER_CAN_DECISION))
        if kind == META_SELF_TRAINING:
            # its fit's own UserWarnings are notices (`_fit_self`), whatever the base keeps
            mask |= (base & MEMBER_CAN_PREDICT) | MEMBER_CAN_NOTICES
        elif scores:
            mask |= MEMBER_CAN_PREDICT
        if kind == META_TUNED_THRESHOLD:
            # audit w550-a7a: its scorer's and its folds' warnings are fit notices (`_fit_tuned`, `_more_folds`);
            # without the bit no adapter read them
            mask |= MEMBER_CAN_NOTICES
    return mask


def _more_fit_check(slot: _SlotPtr, call: _CallPtr, name: String) raises:
    """A more kind's fit arguments, in order (CHECK FIRST: nothing released or written): no sample weights
    (scikit-learn routes none to these fits), y given with X's rows; a chain's float32 rows x outputs (its labels' values:
    it codes each output itself), every other kind's one column of int32 class codes and its class count. A
    FrozenEstimator's fit reads nothing (`_fit_frozen`)."""
    var kind = slot[].kind
    if call[].weights.given():
        raise Error("TypeError: " + name + ".fit() got an unexpected keyword argument 'sample_weight'")
    if not call[].y.given():
        raise Error("ValueError: " + name + " requires y to be passed, but the target y is None")
    if call[].y.rows != call[].x.rows:
        raise Error("ValueError: Found input variables with inconsistent numbers of samples: [" + String(call[].x.rows)
                    + ", " + String(call[].y.rows) + "]")
    if kind == META_CHAIN_CLASSIFIER or kind == META_CHAIN_REGRESSOR:
        if not call[].y.dense_host(MEMBER_F32) or call[].y.cols < 1:
            raise Error("TypeError: a " + name + " member reads Y as dense host float32 rows of outputs")
        return
    if not call[].y.dense_host(MEMBER_I32) or call[].y.cols != 1:
        raise Error("TypeError: a " + name + " member reads y as one dense host column of int32 class codes")
    if call[].classes < 1:
        raise Error("member ABI: a " + name + " member needs its class count at fit")
    if (kind == META_FIXED_THRESHOLD or kind == META_TUNED_THRESHOLD) and call[].classes > 2:
        # BaseThresholdClassifier.fit: `type_of_target(y) != 'binary'`
        raise Error("ValueError: Only binary classification is supported. Unknown label type: multiclass")


def _unit_answer(plan: MemberPlan, state: Int, operation: Int, x: Int, n: Int, d: Int,
                 mut answer: List[Float64]) raises -> Int:
    """One unit's `operation` (predict, predict_proba or decision_function) over the n x d float32 rows at `x`, its
    answer widened once into float64 `answer` (n x columns; a classifier's predict as its class codes); answers the
    column count. The unit's own call-stage option words ride on the call (`member_call_staged`)."""
    var asked = member_call_of(plan, state)
    var cols = max(member_outputs_of(plan, asked, operation), 1)
    var said = asked.out_dtype
    var dtype = MEMBER_F32
    if operation == MEMBER_OP_PREDICT and plan.classes > 0:
        dtype = MEMBER_I64 if said == MEMBER_I64 else MEMBER_I32
    elif said == MEMBER_F64:
        # a float64 answer is written where it is read (lane w892): no second block, no pass over it
        answer = List[Float64](length=max(n * cols, 1), fill=0.0)
        var direct = member_call_staged(plan, state)
        direct.x = member_word_view(x, n, d)
        direct.dst = MemberMatrix(Int(answer.unsafe_ptr()), n, cols, MEMBER_F64)
        _ = member_call(plan.member, operation, direct)
        return cols
    var raw = List[Int64](length=max(n * cols, 1), fill=Int64(0))  # 8 bytes an element: room for any answer dtype
    var call = member_call_staged(plan, state)
    call.x = member_word_view(x, n, d)
    call.dst = MemberMatrix(Int(raw.unsafe_ptr()), n, cols, dtype)
    _ = member_call(plan.member, operation, call)
    answer = List[Float64](length=max(n * cols, 1), fill=0.0)
    member_convert(Int(raw.unsafe_ptr()), dtype, cols, Int(answer.unsafe_ptr()), MEMBER_F64, n, cols, False)
    _ = len(raw)  # read by the convert through its address
    return cols


def _block_column(block: Int, n: Int, stride: Int, col: Int, dst: Int) raises:
    """Column `col` of the float32 rows at `block` (n x stride) at `dst`: a member's answer is in host memory, and so is the
    column, so its words are moved by the core's converter over the host's cores (audit w973a: a gather sent every column
    of the answer up and this one down, a launch a unit). Once per unit whose answer has a column a class and whose second
    alone is read (OneVsOne, OutputCode, OneVsRest over two classes)."""
    member_convert(block + 4 * col, MEMBER_F32, stride, dst, MEMBER_F32, n, 1, False)


def _all_columns(d: Int) -> List[Int32]:
    var cols = List[Int32](capacity=max(d, 1))
    for c in range(d):  # small-loop(the column numbers 0 .. d-1, once per call)
        cols.append(Int32(c))
    return cols^


def _fit_one(slot: _SlotPtr, call: _CallPtr, u: Int, classes: Int, target: Int, draw: Int, count: Int,
             notices: Bool, keeps: Bool = False) raises -> Int:
    """Unit `u` fitted alone (a member set of one: its seed, class weights and option words as every unit's) on the
    caller's X at its row draw (`draw` 0: every row) with `target`; its state handed to the caller, owning its rows
    when drawn (THE LIFETIME RULE); its fit notices kept when `notices`. `keeps`: it answers a frozen classifier's
    classes, so `target` need not hold every one (`_unit_keeps_classes`)."""
    var run = _set_of(slot, call[].x.data, call[].x.rows, call[].x.cols, MEMBER_I32)
    run.skip_lacking = keeps
    _add(slot, run, u, classes, target, 0, draw, count)
    _fit_set(run, call, 1)
    var state = run.states[0]
    run.states[0] = 0
    if notices:
        member_step_notices(run.plans[0], state, u, slot[].notice_owner, slot[].notice_words)
    if draw != 0:
        try:
            member_own(slot[].plans[u], state)
        except error:
            var gone = MemberCall(slot[].plans[u].route, state)
            member_free(slot[].plans[u], gone)
            raise error^
    return state


def _free_unit(plan: MemberPlan, state: Int):
    """A unit state no fitted attribute keeps (a fold's member, a self-training round's member) freed. Never raises."""
    if state != 0:
        var gone = MemberCall(plan.route, state)
        member_free(plan, gone)


def _more_folds(slot: _SlotPtr, n: Int, codes: Int, k: Int, targets: Int, partition: Bool, mut rows: List[Int32],
                mut counts: List[Int32], mut tr_at: List[Int], mut tr_n: List[Int], mut te_at: List[Int],
                mut te_n: List[Int]) raises:
    """The folds of a chain's or a tuned threshold's cv over the fit's n rows, as int32 row numbers: a splitter's (THE
    SPLITTER CV: its spec's sides over `codes` of k classes, or a regressor's float32 `targets`, then checked as a
    user's index list, a partition when `partition`) or an int cv's (`xt_device_folds`, Stacking's folds: stratified
    over `codes` of k classes as scikit-learn's StratifiedKFold, plain KFold for k 0). Once per fit."""
    if slot[].split.kind != MSEL_SPEC_NONE:
        _split_folds(slot, n, codes, k, _no_groups(), targets, 0, MEMBER_F32)
        _user_folds(slot, n, tr_at, tr_n, te_at, te_n, partition)
        return
    if len(slot[].fold_test) > 0:  # lane w983: a user's index list (`meta_state_cv_folds`)
        _user_folds(slot, n, tr_at, tr_n, te_at, te_n, partition)
        return
    var n_splits = slot[].folds
    if k == 0 and n_splits > n:
        raise Error("ValueError: Cannot have number of splits n_splits=" + String(n_splits) + " greater than the "
                    + "number of samples: n_samples=" + String(n) + ".")
    rows = List[Int32](length=max(n_splits * n, 1), fill=Int32(0))
    counts = List[Int32](length=n_splits + 1, fill=Int32(0))
    var zeros = List[Int32]()
    var codes_at = codes
    if k == 0:
        zeros = List[Int32](length=max(n, 1), fill=Int32(0))  # (KFold reads no codes)
        codes_at = Int(zeros.unsafe_ptr())
    var status = xt_device_folds(slot[].glue, codes_at, Int(rows.unsafe_ptr()), Int(counts.unsafe_ptr()), n, n_splits,
                                 k)
    _ = len(zeros)
    if status == 1:
        raise Error("ValueError: n_splits=" + String(n_splits)
                    + " cannot be greater than the number of members in each class.")
    if status != 0:
        raise Error("ValueError: y codes outside [0, n_classes)")
    if k > 0:
        # StratifiedKFold's UserWarning when the least populated class has fewer rows than folds (audit w550-a7a:
        # scikit-learn warns and splits; the folds above then may lack that class, `_chain_cv_column`)
        var per_class = _class_counts(codes, n, k, 0, n)
        var least = n
        for c in range(k):  # small-loop(the classes)
            least = min(least, Int(per_class[c]))
        if least < n_splits:
            var note = List[Float64]()
            member_notice_add(note, MEMBER_NOTICE_SPLIT_LEAST, Float64(least), Float64(n_splits))
            slot[].notice_owner.append(0)
            slot[].notice_words.append(note^)
    var rows_at = Int(rows.unsafe_ptr())
    for f in range(n_splits):  # driver-loop: over the cv folds (their train and test rows)
        var c = Int(counts[f])
        if c == 0:
            continue
        tr_at.append(rows_at + 4 * (f * n))
        tr_n.append(n - c)
        te_at.append(rows_at + 4 * (f * n + n - c))
        te_n.append(c)


def _fit_more(slot: _SlotPtr, call: _CallPtr) raises:
    """FIT of a more kind (after `_more_fit_check` and the previous fit's release)."""
    var kind = slot[].kind
    if kind == META_OVO:
        _fit_ovo(slot, call)
    elif kind == META_ECOC:
        _fit_ecoc(slot, call)
    elif kind == META_CHAIN_CLASSIFIER or kind == META_CHAIN_REGRESSOR:
        _fit_chain(slot, call)
    elif kind == META_SELF_TRAINING:
        if len(slot[].search_kept) > 1:
            _fit_self[True](slot, call)
        else:
            _fit_self[False](slot, call)
    elif kind == META_FIXED_THRESHOLD:
        _fit_fixed(slot, call)
    else:
        _fit_tuned(slot, call)


# ---- OneVsOneClassifier


def _fit_ovo(slot: _SlotPtr, call: _CallPtr) raises:
    """OneVsOneClassifier.fit (multiclass.py `_fit_ovo_binary`): one unit per class pair (i, j), i < j in order, fitted
    on the rows of the two classes (ascending) with code 0 for class i and 1 for class j (class j's indicator, read at the
    pair's rows), every pair a unit of ONE member set. Over an estimator that reads a precomputed matrix (lane w983;
    `_safe_split`) a pair reads the columns of its own rows too, and those rows are kept, as `pairwise_indices_`: where
    each pair's start in `more_words`, the rows themselves, the block the pairs were drawn by, in `more_codes`."""
    var k = call[].classes
    if k < 2:
        raise Error("ValueError: OneVsOneClassifier can not be fit when only one class is present.")
    var n = call[].x.rows
    var pairwise = slot[].words[OVO_PAIRWISE] != 0.0
    if pairwise and call[].x.cols != n:
        raise Error("ValueError: X should be a square kernel matrix")
    # every class's indicator (1 at its rows), one class's after another in one block: one step for all the classes (audit
    # w973a: was a launch and an upload of the codes a class)
    slot[].targets = List[List[Int32]]()
    slot[].targets.append(List[Int32](length=max(k * n, 1), fill=Int32(0)))
    var of_class = Int(slot[].targets[0].unsafe_ptr())
    var bits = List[Int32](length=k * (k + 1), fill=Int32(0))
    for j in range(k):  # small-loop(the classes)
        bits[j * (k + 1) + j + 1] = Int32(1)
    if n > 0:
        _ = msel_place_i32(_rows_entry(), Int(bits.unsafe_ptr()), k + 1, call[].y.data, n, of_class, k)
    _ = len(bits)  # read through its address by the step
    var pairs = ovo_pairs(k)
    _expand(slot, pairs)
    # every pair's rows (scikit-learn's `X[indcond]`), listed in one step on this column (lane w973: was one host pass over
    # the codes and a host merge a pair)
    var draws = List[Int32](length=max((k - 1) * n, 1), fill=Int32(0))
    var starts = List[Int64](length=pairs + 1, fill=Int64(0))
    _ = msel_pair_rows(_rows_entry(), call[].y.data, n, k, Int(draws.unsafe_ptr()), Int(starts.unsafe_ptr()))
    var run = _set_of(slot, call[].x.data, n, call[].x.cols, MEMBER_I32)
    var p = 0
    for i in range(k):  # driver-loop: over the pairs' first class
        for j in range(i + 1, k):  # driver-loop: over the pairs' second class (admission into the set)
            var own = Int(draws.unsafe_ptr()) + 4 * Int(starts[p])
            var count = Int(starts[p + 1] - starts[p])
            _add_drawn(slot, run, p, 2, of_class + 4 * j * n, 0, own, count, own if pairwise else 0,
                       count if pairwise else 0)
            p += 1
    _fit_set(run, call, 1)
    slot[].states = List[Int](length=pairs, fill=0)
    _keep_states(slot, run, 0)
    _own_drawn(slot, List[Bool](length=pairs, fill=True))
    _ = len(draws)  # read by the set's draws above
    if pairwise:
        slot[].more_words = List[Float64](capacity=pairs + 1)
        for u in range(pairs + 1):  # small-loop(the pairs: where each one's rows start)
            slot[].more_words.append(Float64(starts[u]))
        swap(slot[].more_codes, draws)
    slot[].classes = k
    _frozen_labels_kept(slot, 1, 2)  # (every pair's estimator is the one base)


def _partial_fit_ovo(slot: _SlotPtr, call: _CallPtr) raises:
    """OneVsOneClassifier.partial_fit (multiclass.py `_partial_fit_ovo_binary`): the first call (classes= given) makes
    one unfitted unit per pair; every call hands each pair's unit its own partial_fit over this batch's rows of the
    two classes (codes 0 / 1), a pair with no rows in the batch left as it is. A later batch of another class count is
    refused in words. A driver loop over the pairs; one gather of the pair's rows each."""
    var name = _name(slot[].kind)
    if len(slot[].base_masks) == 0 or (slot[].base_masks[0] & MEMBER_CAN_PARTIAL_FIT) == 0:
        raise Error("AttributeError: This '" + name + "' has no attribute 'partial_fit'")
    if not call[].x.dense_host(MEMBER_F32):
        raise Error("TypeError: a " + name + " member reads X as dense host float32 rows")
    var n = call[].x.rows
    var d = call[].x.cols
    if not call[].y.dense_host(MEMBER_I32) or call[].y.rows != n or call[].y.cols != 1:
        raise Error("TypeError: a " + name + " member reads y as one dense host column of int32 class codes")
    if call[].weights.given():
        raise Error("TypeError: " + name + ".partial_fit() got an unexpected keyword argument 'sample_weight'")
    var k = call[].classes
    if k < 2:
        raise Error("ValueError: OneVsOneClassifier.partial_fit needs at least two classes: pass classes= on the first "
                    + "call")
    if slot[].fitted and k != slot[].classes:
        raise Error("ValueError: Mini-batch contains " + String(k) + " classes where the first partial_fit had "
                    + String(slot[].classes))
    var pairs = ovo_pairs(k)
    if not slot[].fitted:
        _drop_states(slot)
        _expand(slot, pairs)
        slot[].states = List[Int](length=pairs, fill=0)
        for u in range(pairs):  # driver-loop: over the pairs (one new unfitted state each)
            var made = member_new(slot[].plans[u])
            slot[].states[u] = made.state
            slot[].plans[u].classes = 2
    # every pair's rows of the batch and which are of its second class, in one step (lane w973: `_fit_ovo`'s)
    var rows = List[Int32](length=max((k - 1) * n, 1), fill=Int32(0))
    var upper = List[Int32](length=max((k - 1) * n, 1), fill=Int32(0))
    var starts = List[Int64](length=pairs + 1, fill=Int64(0))
    _ = msel_pair_rows(_rows_entry(), call[].y.data, n, k, Int(rows.unsafe_ptr()), Int(starts.unsafe_ptr()),
                       Int(upper.unsafe_ptr()))
    var cols = _all_columns(d)
    for p in range(pairs):  # driver-loop: over the class pairs (one partial_fit each)
        var m = Int(starts[p + 1] - starts[p])
        if m == 0:
            continue
        var block = List[Float32](length=max(m * d, 1), fill=0.0)
        gather_view_f32(slot[].glue, call[].x.data, n, d, Span(rows)[Int(starts[p]) : Int(starts[p + 1])], m, Span(cols), d,
                        block)
        var unit = member_call_of(slot[].plans[p], slot[].states[p])
        unit.params = 0  # (lane w695) no NEW words on a PARTIAL_FIT (`_partial_fit_units`' note)
        unit.param_count = 0
        unit.x = MemberMatrix(Int(block.unsafe_ptr()), m, d)
        unit.y = MemberMatrix(Int(upper.unsafe_ptr()) + 4 * Int(starts[p]), m, 1, MEMBER_I32)
        unit.classes = 2
        _ = member_call(slot[].plans[p].member, MEMBER_OP_PARTIAL_FIT, unit)
        member_own(slot[].plans[p], slot[].states[p])  # (the batch block goes with this call)
        _ = len(block)
    _ = len(rows)  # read through their addresses above
    _ = len(upper)
    _ = len(cols)
    slot[].features = d
    slot[].classes = k
    # the units' outputs: asked now; a pair no batch has reached yet is unfitted, so they are asked again at the first
    # predict (`_ovo_scores`), which then raises that unit's own words as scikit-learn's predict would
    slot[].state_words = List[Int64](capacity=pairs)
    for u in range(pairs):  # driver-loop: over the pairs (the export view)
        slot[].state_words.append(Int64(slot[].states[u]))
    try:
        _nested_outputs(slot)
        slot[].more_words = List[Float64]()
    except:
        slot[].more_words = [0.0]
    slot[].fitted = True


def _ovo_pair_view(slot: _SlotPtr, p: Int) raises -> MemberMatrix:
    """The training rows of pair `p` of a OneVsOneClassifier over an estimator that reads a precomputed matrix (lane w983;
    `pairwise_indices_` item p), a view of the state's own. Once per pair per predict, and per item read."""
    if p < 0 or p + 1 >= len(slot[].more_words):
        raise Error("IndexError: list index out of range (pairwise_indices_ has " + String(max(len(slot[].more_words) - 1, 0))
                    + " items)")
    var start = Int(slot[].more_words[p])
    return MemberMatrix(Int(slot[].more_codes.unsafe_ptr()) + 4 * start, 1, Int(slot[].more_words[p + 1]) - start,
                        MEMBER_I32)


def _ovo_pair_scores(slot: _SlotPtr, p: Int, rows: VoteRows, decision: Bool, codes_at: Int, confs_at: Int) raises:
    """Pair `p`'s predicted codes and its confidences over `rows`, as int32 at `codes_at` and float32 at `confs_at`
    (`_ovo_scores`' body of one pair). Once per pair per call."""
    _codes_into(slot, p, slot[].states[p], rows, codes_at)
    var keep = List[List[Float32]]()
    var m = _member_of(slot, p, slot[].states[p], MEMBER_OP_DECISION if decision else MEMBER_OP_PREDICT_PROBA, 1.0)
    var block = member_f32_block(m, rows, keep)
    var stride = max(m.cols, 1)
    _block_column(block, rows.n, stride, 0 if decision else (1 if stride > 1 else 0), confs_at)
    _ = len(keep)  # read through its address by the move


def _ovo_scores(slot: _SlotPtr, call: _CallPtr, decision_at: Int) raises:
    """OneVsOneClassifier.decision_function before its two-class cut: every pair unit's predicted code and its
    confidence (its decision value, or its probability of code 1: `_predict_binary`), then the vote
    (the x_trees glue's XT_OVO_VOTE, one body per row on the glue's device or the host column: audit w550-a7a, was a
    host loop) into the float64 n x k words at `decision_at` (the caller's dst when it is the answer). The units'
    codes and confidences are laid out pair-major."""
    var name = _name(slot[].kind)
    if len(slot[].more_words) == 1 and slot[].more_words[0] == 0.0:
        _nested_outputs(slot)  # a partial_fit state: each unit's outputs, asked now (an unfitted pair raises here)
        slot[].more_words = List[Float64]()
    var rows = _rows(slot, call, name)
    var n = rows.n
    var k = slot[].classes
    var pairs = ovo_pairs(k)
    var decision = slot[].words[OVO_DECISION] != 0.0 and (slot[].base_masks[0] & MEMBER_CAN_DECISION) != 0
    var codes = List[Int32](length=max(pairs * n, 1), fill=Int32(0))
    var confs = List[Float32](length=max(pairs * n, 1), fill=0.0)
    var codes_at = Int(codes.unsafe_ptr())
    var pairwise = slot[].words[OVO_PAIRWISE] != 0.0
    var every = List[Int32](length=max(n, 1) if pairwise else 1, fill=Int32(0))
    if pairwise:
        _ = xt_iota_i32(slot[].glue, Int(every.unsafe_ptr()), n)  # the rows of the pairs' column gathers, once per call
    for p in range(pairs):  # driver-loop: over the pair units (their codes and confidences)
        if not pairwise:
            _ovo_pair_scores(slot, p, rows, decision, codes_at + 4 * p * n, Int(confs.unsafe_ptr()) + 4 * p * n)
            continue
        # lane w983: scikit-learn's X[:, idx], the columns of the pair's training rows
        var width = _ovo_pair_view(slot, p).cols
        var start = Int(slot[].more_words[p])
        var part = List[Float32](length=max(n * width, 1), fill=0.0)
        gather_view_f32(slot[].glue, rows.x, n, rows.d, Span(every), n, Span(slot[].more_codes)[start : start + width], width,
                        part)
        _ovo_pair_scores(slot, p, VoteRows(Int(part.unsafe_ptr()), n, width), decision, codes_at + 4 * p * n,
                         Int(confs.unsafe_ptr()) + 4 * p * n)
        _ = len(part)  # read through its address by the pair's two answers
    if len(slot[].fitted_labels) > 0:
        # lane w971: scikit-learn counts a vote where a pair's estimator predicts the label 0 or 1 (`_ovr_decision_function`):
        # a frozen classifier's other labels vote for neither class, and its confidences alone decide
        var votes = List[Int32]()
        _codes_taken(slot, _class_values(slot[].fitted_labels[0][0]), codes_at, pairs * n, votes)
        swap(codes, votes)
        codes_at = Int(codes.unsafe_ptr())
        _ = len(votes)  # the units' own codes, read through their address by the gather
    _ = xt_ovo_vote(slot[].glue, codes_at, Int(confs.unsafe_ptr()), decision_at, n, k)
    _ = len(codes)  # read by the vote through their addresses
    _ = len(confs)


def _call_ovo(slot: _SlotPtr, call: _CallPtr, operation: Int) raises:
    """OneVsOneClassifier predict (k > 2: the row argmax of the decision; k == 2: the decision of class 1 above
    `_threshold_for_binary_predict`, 0.0 with decision_function, else 0.5) and decision_function (n x k; one column of
    class 1 for two classes), float64. The caller's dst is checked first; a k > 2 decision_function is voted straight
    into it (audit w550-a7a: no copy of the vote's rows)."""
    var name = _name(slot[].kind)
    if operation != MEMBER_OP_PREDICT and operation != MEMBER_OP_DECISION:
        member_unsupported(name, operation)
    var n = call[].x.rows
    var k = slot[].classes
    if operation == MEMBER_OP_PREDICT:
        _codes_dst(call, n, name)
    else:
        var width = 1 if k == 2 else k
        if not call[].dst.dense_host(MEMBER_F64) or call[].dst.rows != n or call[].dst.cols != width:
            raise Error("TypeError: a " + name + " member writes decision_function as dense host float64 rows")
        if k > 2:
            _ovo_scores(slot, call, call[].dst.data)
            return
    var rows = List[Float64](length=max(n * k, 1), fill=0.0)
    _ovo_scores(slot, call, Int(rows.unsafe_ptr()))
    if operation == MEMBER_OP_PREDICT:
        if k == 2:
            # `classes_[(Y > _threshold_for_binary_predict(estimators_[0])).astype(int)]` over Y's class-1 column
            # (read in place: width 2, column 1): the glue's compare (strict), one body per row (audit w550-a7a)
            var decides = slot[].words[OVO_DECISION] != 0.0 and (slot[].base_masks[0] & MEMBER_CAN_DECISION) != 0
            var cut: List[Float64] = [0.0 if decides else 0.5]
            _ = xt_threshold_codes(slot[].glue, Int(rows.unsafe_ptr()), 2, 1, Int(cut.unsafe_ptr()), 1,
                                   call[].dst.data, n, 0, 1, True)
            _ = len(cut)
        else:
            # numpy's argmax(axis=1), the first largest: the library's one row argmax (the glue's XT_ARGMAX_ROWS, as
            # OneVsRest's; audit w550-a7a folded a second argmax of ensemble/meta_more_run.mojo)
            _ = xt_argmax_rows(slot[].glue, Int(rows.unsafe_ptr()), call[].dst.data, n, k)
        _ = len(rows)
        return
    # a two-class decision_function: Y[:, 1], the vote's class-1 column
    member_convert(Int(rows.unsafe_ptr()) + 8, MEMBER_F64, 2, call[].dst.data, MEMBER_F64, n, 1, False)
    _ = len(rows)


# ---- OutputCodeClassifier


def _fit_ecoc(slot: _SlotPtr, call: _CallPtr) raises:
    """OutputCodeClassifier.fit: the code book (ensemble/meta_more_run.mojo `ecoc_code_book`, int(k * code_size)
    columns), then one unit per column whose codes differ between classes, fitted on code 1 where the row's class has
    the bit 1 (else 0), every unit of ONE member set; a column with one code for every class is scikit-learn's
    `_ConstantPredictor` (its value answers that column; no unit). Fitted words: [k, m, the book (k x m), each column's
    unit (-1: constant)]."""
    var k = call[].classes
    var n = call[].x.rows
    var size = slot[].words[ECOC_CODE_SIZE]
    var m = Int(identical_mul64(Float64(k), size))  # int(n_classes * code_size), the product pinned (it decides m)
    if m < 1:
        raise Error("ValueError: OutputCodeClassifier fits int(n_classes * code_size) estimators, and "
                    + String(k) + " classes with code_size=" + String(size) + " give none")
    var decision = slot[].words[ECOC_DECISION] != 0.0
    var book = ecoc_code_book(seed_of_word(slot[].words[ECOC_SEED]), k, m, decision)
    var unit_of = List[Float64](length=m, fill=-1.0)
    var columns = List[Int]()
    for c in range(m):  # small-loop(the code columns, once per fit)
        var same = True
        for i in range(1, k):  # small-loop(the classes' bits in one column)
            if book[i * m + c] != book[c]:
                same = False
                break
        if not same:
            unit_of[c] = Float64(len(columns))
            columns.append(c)
    var units = len(columns)
    _expand(slot, units)
    slot[].targets = List[List[Int32]]()
    var target_at = List[Int](length=max(units, 1), fill=0)
    # every unit's code of each row's class, one unit's after another in one block: one step for all the units (lane w973)
    slot[].targets.append(List[Int32](length=max(units * n, 1), fill=Int32(0)))
    var bits = List[Int32](capacity=max(units * (k + 1), 1))
    for u in range(units):  # small-loop(the units: a word a class)
        target_at[u] = Int(slot[].targets[0].unsafe_ptr()) + 4 * u * n
        bits.append(Int32(0))  # (no row has the code -1)
        for c in range(k):  # small-loop(the classes)
            bits.append(Int32(1) if book[c * m + columns[u]] == 1.0 else Int32(0))
    if n > 0 and units > 0:
        _ = msel_place_i32(_rows_entry(), Int(bits.unsafe_ptr()), k + 1, call[].y.data, n, target_at[0], units)
    _ = len(bits)  # read through its address by the step
    var run = _set_of(slot, call[].x.data, n, call[].x.cols, MEMBER_I32)
    for u in range(units):  # driver-loop: over the units (admission into the set, once each)
        _add(slot, run, u, 2, target_at[u], 0, 0, 0)
    if units > 0:
        _fit_set(run, call, 1)
    slot[].states = List[Int](length=units, fill=0)
    _keep_states(slot, run, 0)
    _ = len(target_at)
    _ = len(columns)
    var words = List[Float64](capacity=2 + k * m + m)
    words.append(Float64(k))
    words.append(Float64(m))
    for i in range(k * m):  # small-loop(the book's words)
        words.append(book[i])
    for c in range(m):  # small-loop(the columns' units)
        words.append(unit_of[c])
    slot[].more_words = words^
    slot[].classes = k


def _predict_ecoc(slot: _SlotPtr, call: _CallPtr) raises:
    """OutputCodeClassifier.predict: each column's score (its unit's decision value with a decision_function base,
    else its probability of code 1; a constant column its code), then the nearest code row by euclidean distance
    (the x_trees glue's XT_ECOC_NEAREST, xtrees/ops_device_elem.mojo `ecoc_nearest_row`): int32 class codes."""
    var name = _name(slot[].kind)
    var rows = _rows(slot, call, name)
    var n = rows.n
    var k = Int(slot[].more_words[0])
    var m = Int(slot[].more_words[1])
    _codes_dst(call, n, name)
    var book = List[Float64](capacity=k * m)
    for i in range(k * m):  # small-loop(the book's words)
        book.append(slot[].more_words[2 + i])
    var decision = slot[].words[ECOC_DECISION] != 0.0
    # a column's scores after another, then as rows x columns, widened, in one pass of the core's converter: nothing goes up
    # before the vote (audit w973a: each column's step sent the whole table up and down)
    var columns = List[Float32](length=max(m * n, 1), fill=0.0)
    var columns_at = Int(columns.unsafe_ptr())
    for c in range(m):  # driver-loop: over the code columns (one unit's scores, or the constant)
        var u = Int(slot[].more_words[2 + k * m + c])
        if u < 0:
            var constant: List[Float32] = [Float32(book[c])]  # one constant column: its one word at every row (stride 0)
            member_convert(Int(constant.unsafe_ptr()), MEMBER_F32, 0, columns_at + 4 * c * n, MEMBER_F32, n, 1, False)
            _ = len(constant)  # read through its address by the move
            continue
        var keep = List[List[Float32]]()
        var unit = _member_of(slot, u, slot[].states[u], MEMBER_OP_DECISION if decision else MEMBER_OP_PREDICT_PROBA,
                              1.0)
        var block = member_f32_block(unit, rows, keep)
        var stride = max(unit.cols, 1)
        var col = 0 if decision else (1 if stride > 1 else 0)
        _block_column(block, n, stride, col, columns_at + 4 * c * n)
        _ = len(keep)  # read through its address by the move
    var scores = List[Float64](length=max(n * m, 1), fill=0.0)
    member_convert(columns_at, MEMBER_F32, n, Int(scores.unsafe_ptr()), MEMBER_F64, m, n, True)
    _ = len(columns)
    # the nearest code row: the glue's XT_ECOC_NEAREST, one body per row on its device or the host column (audit
    # w550-a7a: was a host loop)
    _ = xt_ecoc_nearest(slot[].glue, Int(scores.unsafe_ptr()), Int(book.unsafe_ptr()), call[].dst.data, n, m, k)
    _ = len(scores)
    _ = len(book)


# ---- ClassifierChain / RegressorChain


def _chain_order(words: List[Float64], t: Int) raises -> List[Int]:
    """The chain's order_: 0 .. t-1 (order=None), a permutation of this library's stream ('random'), or the given
    order, refused as scikit-learn refuses one that is not a permutation of the outputs."""
    var kind = Int(words[CHAIN_ORDER_KIND])
    var order = List[Int]()
    if kind == CHAIN_ORDER_RANDOM:
        return chain_random_order(seed_of_word(words[CHAIN_SEED]), t)
    if kind == CHAIN_ORDER_GIVEN:
        for j in range(Int(words[CHAIN_ORDER_COUNT])):  # small-loop(the given order)
            order.append(Int(words[CHAIN_HEAD + j]))
        if not chain_order_valid(order, t):
            raise Error("ValueError: invalid order")
        return order^
    for j in range(t):  # small-loop(the outputs)
        order.append(j)
    return order^


@always_inline
def _label_value(labels: MemberLabels, c: Int) -> Float64:
    """Class c's label as a float64 (a chain output's labels are numbers: its Y is float32)."""
    if labels.dtype == MEMBER_I64:
        return Float64(bitcast[DType.int64](labels.words[c]))
    return bitcast[DType.float64](labels.words[c])


def _label_numbers(labels: MemberLabels) -> List[Float32]:
    """Every class of one chain output as a number. Once per member of a chain that asks them."""
    var values = List[Float32](capacity=labels.count())
    for c in range(labels.count()):  # small-loop(the output's classes)
        values.append(Float32(_label_value(labels, c)))
    return values^


def _chain_operation(method: Int) -> Int:
    if method == CHAIN_BY_DECISION:
        return MEMBER_OP_DECISION
    if method == CHAIN_BY_PROBA or method == CHAIN_BY_LOG_PROBA:
        return MEMBER_OP_PREDICT_PROBA
    return MEMBER_OP_PREDICT


def _chain_values(glue: EntryRef, answer: List[Float64], cols: Int, n: Int, operation: Int, log: Bool, classifier: Bool,
                  more: List[Float64], at: Int, k: Int, held: List[Int], name: String,
                  wide: Bool = False) raises -> List[Float64]:
    """One chain member's answer as one value per row (scikit-learn's `_get_response_values` of one output): predict a
    classifier's label value (its class codes looked up in its output's `k` labels at fitted word `at`) or a regressor's
    prediction; predict_proba the probability of the second class (`predict_proba[:, 1]`; log when `log`);
    decision_function its one column. A multiclass output answers no single column: refused in words, but for a fold's of
    an output of two labelled classes and the label -1 (`wide`): its member is fitted on codes in which -1 is a class, and
    scikit-learn's chain takes the second column of what it answers (`cv_result[:, 1]`), whatever class that is. `held`: a fold
    member's classes among the `k` where its rows lack one (`_enforce_prediction_order`: another's probability is 0, its
    log numpy's float64 min), else empty. One move of the column by the core's converter, over the host's cores, and one
    step on this column for a predict of labels or a log (lane w973)."""
    var values = List[Float64](length=max(n, 1), fill=0.0)
    if operation == MEMBER_OP_PREDICT and classifier:
        var codes = List[Int32](length=max(n, 1), fill=Int32(0))
        member_convert(Int(answer.unsafe_ptr()), MEMBER_F64, cols, Int(codes.unsafe_ptr()), MEMBER_I32, n, 1, False)
        var table: List[Float64] = [0.0]  # (no row predicts the code -1)
        for c in range(len(held) if len(held) > 0 else k):  # small-loop(the member's classes: their labels)
            table.append(more[at + (held[c] if len(held) > 0 else c)])
        if n > 0:
            _ = msel_place_w64(_rows_entry(), Int(table.unsafe_ptr()), len(table), Int(codes.unsafe_ptr()), n,
                               Int(values.unsafe_ptr()))
        _ = len(codes)  # read through their addresses by the step
        _ = len(table)
        return values^
    var width = k if len(held) > 0 else cols
    if not wide and ((operation == MEMBER_OP_PREDICT_PROBA and width > 2) or (operation == MEMBER_OP_DECISION
                                                                              and width > 1)):
        raise Error("ValueError: " + name + " reads one column of predict_proba or decision_function per output: an "
                    + "output with " + String(width) + " classes answers none (scikit-learn's chain takes binary outputs "
                    + "for these methods)")
    var col = 1 if ((operation == MEMBER_OP_PREDICT_PROBA or wide) and width > 1) else 0
    if len(held) > 0:
        var second = col
        col = -1
        for c in range(len(held)):  # small-loop(the fold's classes)
            if held[c] == second:
                col = c
        if col < 0:  # the fold lacks the class whose column is read
            return List[Float64](length=max(n, 1), fill=-1.7976931348623157e308 if log else 0.0)
    member_convert(Int(answer.unsafe_ptr()) + 8 * col, MEMBER_F64, cols, Int(values.unsafe_ptr()), MEMBER_F64, n, 1, False)
    if log and n > 0:
        _ = xt_forest_log_proba(glue, Int(values.unsafe_ptr()), n)
    return values^


def _chain_value_starts(more: List[Float64], t: Int) -> List[Int]:
    """Each output's first label word in a classifier chain's fitted words ([t, order, counts, values])."""
    var starts = List[Int](capacity=t)
    var at = 1 + 2 * t
    for o in range(t):  # small-loop(the outputs)
        starts.append(at)
        at += Int(more[1 + t + o])
    return starts^


def _plan_places_codes(plan: MemberPlan) raises -> Bool:
    """Whether this fit's admission told the search, the self-training or the tuned threshold that `plan` ends in where the
    classes of the codes it is handed stand (`MetaPlanSlot.search_from`), through the Pipelines in between. One locked read
    a meta-estimator, once per fit of a one-output chain over one over a frozen classifier of other classes."""
    var at = plan.copy()
    for _ in range(16):  # small-loop(the Pipelines one inside another)
        if at.family != MEMBER_FAMILY_ENSEMBLE or len(at.params) != META_PARAM_COUNT or Int(at.params[1]) == 0:
            return False
        if Int(at.params[0]) != META_PIPE_CLASSIFIER:
            var store = _PLANS.get_or_create_ptr()
            var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
            shared_slot_lock(lock)
            try:
                var entry = _PlanSlotPtr(unsafe_from_address=_plan_live_address(Int(at.params[1]), store[].count))
                return len(entry[].search_from) > 0
            finally:
                shared_slot_unlock(lock)
        var inner = _plan_final(Int(at.params[1]))
        at = inner^
    return False


def _chain_frozen_labels(plan: MemberPlan, mut labels: List[MemberLabels], mut counts: List[Int],
                         mut asked: List[Int]) raises -> Bool:
    """A ClassifierChain over a frozen classifier (`plan`, its base; lane w971): scikit-learn's chain fits a clone per
    output on y's column as given, which leaves that classifier as it is, and predicts what it answers, so an output whose
    y holds other classes has the classifier's (`counts`, `labels`); `asked`: of how many classes its codes are, y's own
    for the one output of a chain over a search, a self-training or a tuned threshold over one, whose admission placed
    them (lane w973). Answers whether no member's y need hold every class. One compare for a leaf base, once per fit."""
    asked = counts.copy()
    var known = meta_plan_frozen_answers(plan)
    if len(known) != 1:
        return False
    var keeps = msel_keeps_classes(plan)  # (a search below reads y's codes for its own scores)
    var placed = not keeps and len(labels) == 1 and _plan_places_codes(plan)
    for o in range(len(labels)):  # small-loop(the outputs)
        var same = known[0].count() == labels[o].count() and not known[0].is_text()
        for c in range(labels[o].count() if same else 0):  # small-loop(one output's classes)
            same = same and _label_value(known[0], c) == _label_value(labels[o], c)
        if same:
            continue
        if known[0].is_text() or not (keeps or placed):
            raise Error("ValueError: mojolearn: ClassifierChain: y must hold the classes the frozen estimator was fitted "
                        + "on where they are texts (a chain's answers are numbers), and where a step that reads y, or in a "
                        + "chain of several outputs a search, stands between the two")
        labels[o] = known[0].copy()
        counts[o] = known[0].count()
        if keeps:
            asked[o] = counts[o]
    return keeps or placed


def _chain_semi(plan: MemberPlan, mut labels: List[MemberLabels], mut counts: List[Int], mut asked: List[Int],
                mut place: List[List[Int32]], mut told: List[List[Int]]) raises -> Bool:
    """A ClassifierChain over an estimator that reads the label -1 as no label (`plan`, its base; lane w973): scikit-learn's
    chain fits a clone per output on y's column as given, so an output that holds -1 has the other classes, and the codes
    of its column are `place`'s words of them (an empty list: as they are). Over a search or a calibration of one (whose
    classes are all of the output's) each output's own fits are told where -1 stands among its classes (`told`, one list an
    output, none when no output holds it; lane w974), and nothing is written into the plan, which every output and every
    fold of a search around this chain shares.
    Answers whether some output holds -1 below. Two compares for a leaf base, once per fit."""
    for _ in range(len(labels)):  # small-loop(the outputs)
        place.append(List[Int32]())
    var holder = 0
    var semi = meta_plan_semi(plan, holder)
    if semi == SEMI_NONE:
        return False
    var marked = False
    for o in range(len(labels)):  # small-loop(the outputs)
        marked = marked or meta_unlabelled_class(labels[o]) >= 0
    if marked and kept_form(plan) != KEPT_NONE:
        for o in range(len(labels)):  # small-loop(the outputs)
            var kept = meta_unlabelled_kept(labels[o])
            if len(kept) == 0:
                kept.append(0)
            told.append(kept^)
    if semi == SEMI_CALIBRATED:
        return False
    var any_mark = False
    for o in range(len(labels)):  # small-loop(the outputs)
        var u = meta_unlabelled_class(labels[o])
        if u < 0:
            continue
        if semi == SEMI_BINARY:
            raise Error(meta_semi_binary_refusal(labels[o].count()))
        any_mark = True
        place[o] = meta_unlabelled_places(labels[o].count(), u)
        labels[o] = meta_labels_without(labels[o], u)
        counts[o] = labels[o].count()
        asked[o] = counts[o]
    return any_mark


def _fit_chain(slot: _SlotPtr, call: _CallPtr) raises:
    """ClassifierChain / RegressorChain.fit (multioutput.py `_BaseChain.fit`): the order, the augmented X (X then one
    column per chain position: the true targets of the earlier outputs with cv=None, else their cross-validated
    answers by chain_method, `_chain_cv_column`), member j fitted on X and the first j added columns (a column draw of
    the augmented rows) with output order[j] as its target (a classifier's codes, each output coded on its own:
    core/member_labels.mojo `member_labels_encode_columns`). With cv=None the members are independent: ONE member set;
    with a cv they are fitted along the chain. Fitted words: [t, the order, (a classifier) each output's class count,
    then its labels' values]."""
    var classifier = slot[].kind == META_CHAIN_CLASSIFIER
    var name = _name(slot[].kind)
    var n = call[].x.rows
    var d = call[].x.cols
    var t = call[].y.cols
    var words = slot[].words.copy()
    var order = _chain_order(words, t)
    var codes = List[Int32]()
    var labels = List[MemberLabels]()
    var counts = List[Int]()
    if classifier:
        member_labels_encode_columns(call[].y, name, codes, labels, counts)
        if len(counts) == 0:
            counts.append(labels[0].count())
    var asked = List[Int]()  # how many classes each output's codes are of
    var place = List[List[Int32]]()
    var full_counts = counts.copy()  # with the label -1 a class: what cross_val_predict codes y over for probabilities
    var keeps = classifier and _chain_frozen_labels(slot[].base_plans[0], labels, counts, asked)
    var planned = classifier and t > 1 and len(slot[].base_plans) >= t  # THE OUTPUT PLANS, in y's order
    var told = List[List[Int]]()  # where the label -1 stands in each output, for a base that asks it
    if classifier and _chain_semi(slot[].base_plans[0], labels, counts, asked, place, told):
        keeps = True  # (every output's codes hold each of its classes; its rows of no label have the code -1)
    var width = d + t
    var xa = List[Float32](length=max(n * width, 1), fill=0.0)
    var xa_at = Int(xa.unsafe_ptr())
    chain_rows_place(call[].x.data, n, d, xa_at, width)
    var cv = words[CHAIN_CV] != 0.0
    if not cv:
        for j in range(t):  # driver-loop: over the chain (the true targets as the later members' columns)
            chain_target_put(xa_at, n, width, d + j, call[].y.data, t, order[j])
    var y_dtype = MEMBER_I32 if classifier else MEMBER_F32
    var targets = List[List[Int32]](capacity=t)  # each position's codes, or its float32 targets as their bits
    var full = List[List[Int32]](capacity=t)  # a position's codes with -1 a class, where `targets` leaves it out
    var cols = List[List[Int32]](capacity=t)
    for j in range(t):  # driver-loop: over the chain (one target column and one column list each)
        var column = List[Int32](length=max(n, 1), fill=Int32(0))
        if classifier:
            column_words(Int(codes.unsafe_ptr()), n, t, order[j], Int(column.unsafe_ptr()))
        else:
            column_words(call[].y.data, n, t, order[j], Int(column.unsafe_ptr()))
        if classifier and len(place[order[j]]) > 0:
            var own = List[Int32]()
            _codes_taken(slot, place[order[j]], Int(column.unsafe_ptr()), n, own)
            _ = len(column)  # y's own codes, read through their address by the gather
            targets.append(own^)
            full.append(column^)
        else:
            targets.append(column^)
            full.append(List[Int32]())
        cols.append(_all_columns(d + j))
    _expand(slot, t)
    for j in range(t if planned else 0):  # small-loop(the chain: each member's output's own plan)
        slot[].plans[j] = slot[].base_plans[order[j]].copy()
        slot[].masks[j] = slot[].base_masks[order[j]]
    slot[].states = List[Int](length=t, fill=0)
    var method = Int(words[CHAIN_METHOD]) if classifier else CHAIN_BY_PREDICT
    var more = List[Float64]()
    more.append(Float64(t))
    for j in range(t):  # small-loop(the order)
        more.append(Float64(order[j]))
    if classifier:
        for o in range(t):  # small-loop(the outputs' class counts)
            more.append(Float64(counts[o]))
        for o in range(t):  # small-loop(the outputs)
            for c in range(counts[o]):  # small-loop(one output's labels)
                more.append(_label_value(labels[o], c))
    var starts = _chain_value_starts(more, t) if classifier else List[Int]()
    # lane w983: an estimator below which a step reads y as numbers is told each output's (`_unit_values`)
    var valued = classifier and values_form(slot[].base_plans[0])
    if not cv:
        var run = _set_of(slot, xa_at, n, width, y_dtype)
        run.skip_lacking = keeps
        for j in range(t):  # driver-loop: over the chain (admission into the set, once each)
            if valued:
                slot[].pipe_label_values = _label_numbers(labels[order[j]])
            _add_drawn(slot, run, j, asked[order[j]] if classifier else 0, Int(targets[j].unsafe_ptr()), 0, 0, 0,
                       Int(cols[j].unsafe_ptr()), d + j)
            if len(told) > 0:
                meta_kept_tell(run.plans[j], [told[order[j]].copy()])
        _fit_set(run, call, 1)
        _keep_states(slot, run, 0)
    else:
        for j in range(t):  # driver-loop: over the chain (each member reads the columns the earlier ones filled)
            var k_j = counts[order[j]] if classifier else 0
            var run = _set_of(slot, xa_at, n, width, y_dtype)
            run.skip_lacking = keeps
            if valued:
                slot[].pipe_label_values = _label_numbers(labels[order[j]])
            _add_drawn(slot, run, j, asked[order[j]] if classifier else 0, Int(targets[j].unsafe_ptr()), 0, 0, 0,
                       Int(cols[j].unsafe_ptr()), d + j)
            if len(told) > 0:
                meta_kept_tell(run.plans[0], [told[order[j]].copy()])
            _fit_set(run, call, 1)
            _keep_states(slot, run, j)
            if j < t - 1 and Int(words[CHAIN_CV]) == CHAIN_CV_PREFIT:
                # scikit-learn's chain hands cv='prefit' to cross_val_predict after fitting member 0, whose check_cv
                # refuses it (audit w550-a7a; a one-output chain never calls it and fits); member 0 is released with
                # the state's other units by the caller's fit failure path
                raise Error("ValueError: Expected `cv` as an integer, a cross-validation object (from "
                            + "sklearn.model_selection), or an iterable yielding (train, test) splits as arrays of "
                            + "indices. Got prefit.")
            if j < t - 1:
                # cross_val_predict folds y as given, -1 a class, and by a method of probabilities or decisions fits y
                # coded with it (`_validation.py`: a LabelEncoder); by predict it fits y as given
                var folds_at = Int(targets[j].unsafe_ptr())
                var folds_k = full_counts[order[j]] if classifier else 0  # (y's own, whatever a frozen classifier answers)
                var marked = len(full[j]) > 0
                if marked:
                    folds_at = Int(full[j].unsafe_ptr())
                var coded = marked and _chain_operation(method) != MEMBER_OP_PREDICT
                var own_plan = slot[].plans[j].copy()
                if planned and len(slot[].base_plans) == 2 * t:
                    slot[].plans[j] = slot[].base_plans[t + order[j]].copy()  # (the folds': admitted on codes)
                var kept = List[Int]()  # (to folds fitted on codes no label is -1)
                if len(told) > 0:
                    kept = told[order[j]].copy()
                    if _chain_operation(method) != MEMBER_OP_PREDICT:
                        kept = [0]
                if valued and _chain_operation(method) != MEMBER_OP_PREDICT:
                    slot[].pipe_label_values = List[Float32]()  # (cross_val_predict codes y first)
                _chain_cv_column(slot, call, xa_at, n, width, d, j, folds_at if coded else Int(targets[j].unsafe_ptr()),
                                 folds_k if coded else k_j, folds_at, folds_k, marked, classifier, method, more,
                                 starts[order[j]] if classifier else 0, name, kept)
                slot[].plans[j] = own_plan^
    for j in range(t if classifier else 0):  # small-loop(the chain: its members answer the classes `counts` counts)
        slot[].plans[j].classes = counts[order[j]]
    _own_drawn(slot, List[Bool](length=t, fill=True))
    _ = len(xa)  # read by the sets' column draws above
    _ = len(targets)
    _ = len(full)
    _ = len(cols)
    _ = len(codes)
    slot[].more_words = more^
    slot[].classes = 0


def _chain_cv_column(slot: _SlotPtr, call: _CallPtr, xa_at: Int, n: Int, width: Int, d: Int, j: Int, target: Int,
                     k_j: Int, folds_at: Int, folds_k: Int, marked: Bool, classifier: Bool, method: Int,
                     more: List[Float64], at: Int, name: String, kept: List[Int]) raises:
    """`cross_val_predict(estimator, X_aug[:, :d + j], y, cv=cv, method=chain_method)` of chain member j: its fold
    members (one member set, the train rows of each fold of the chain's cv) answer their test rows by chain_method
    (column 1 of a two-column answer), written into column d + j of the augmented rows; the fold members are then
    freed (scikit-learn keeps none).

    A FOLD LACKING A CLASS (audit w550-a7a: scikit-learn's cross_val_predict fits the clone on the classes its train
    rows hold and `_enforce_prediction_order` places its answer): the fold's member is fitted on its own classes (the
    codes of the classes present, re-numbered in order); predict maps its codes back; predict_proba and
    predict_log_proba warn scikit-learn's RuntimeWarning and put 0 (the log: numpy's float64 min) in an absent class's
    column; decision_function with two or fewer classes in the fold raises scikit-learn's ValueError.

    `folds_at`, `folds_k`: the codes the folds are stratified over and of how many classes, `target`'s own but for an output
    whose rows of the label -1 have no class in `target` (`marked`; lane w973). `kept`: where -1 stands among the output's
    classes, for a base that asks it (else empty): each fold's member is told it for the classes its own rows hold."""
    var dj = d + j
    var rows = List[Int32]()
    var counts = List[Int32]()
    var tr_at = List[Int]()
    var tr_n = List[Int]()
    var te_at = List[Int]()
    var te_n = List[Int]()
    _more_folds(slot, n, folds_at if classifier else 0, folds_k, 0 if classifier else target, True, rows, counts, tr_at,
                tr_n, te_at, te_n)
    var operation = _chain_operation(method)
    # each fold's classes present in its train rows (a classifier), and a re-numbered target where any is absent
    var present = List[List[Int]](capacity=len(tr_at))
    var fold_targets = List[List[Int32]](capacity=len(tr_at))
    # a frozen classifier (lane w973) answers its own classes in every fold, whichever its rows hold: nothing is numbered
    # again; its probabilities are placed at y's classes, as many as it has or NumPy finds no column for them
    var frozen = classifier and msel_keeps_classes(slot[].plans[j])
    if frozen and operation != MEMBER_OP_PREDICT and folds_k != k_j:
        raise Error("ValueError: mojolearn: " + name + ": the frozen estimator answers " + String(k_j) + " classes where an "
                    + "output of y has " + String(folds_k) + ": its columns cannot be placed at them (chain_method)")
    var unlabelled = List[Bool](length=len(tr_at), fill=False)  # some train row has the code -1
    for f in range(len(tr_at)):  # driver-loop: over the cv folds (their train rows' classes)
        var have = List[Int]()
        var recoded = List[Int32]()
        if frozen:
            for c in range(k_j):  # small-loop(the classifier's classes)
                have.append(c)
        elif classifier:
            var held_rows = _class_counts(target, n, k_j, tr_at[f], tr_n[f])  # of each class among the train rows
            var rank = List[Int32](length=max(k_j, 1), fill=Int32(0))
            var classed = 0
            for c in range(k_j):  # small-loop(the output's classes)
                classed += Int(held_rows[c])
                if held_rows[c] > 0:
                    rank[c] = Int32(len(have))
                    have.append(c)
            unlabelled[f] = classed < tr_n[f]
            if len(have) < k_j:
                if operation == MEMBER_OP_DECISION and len(have) <= 2:
                    raise Error("ValueError: Only " + String(len(have)) + " class/es in training fold, but "
                                + String(k_j) + " in overall dataset. This is not supported for decision_function "
                                + "with imbalanced folds. " + MEMBER_LACKING_STRATIFY)
                if operation == MEMBER_OP_PREDICT_PROBA:
                    var note = List[Float64]()
                    member_notice_add(note, MEMBER_NOTICE_FOLD_LACKING, Float64(len(have)), Float64(k_j))
                    slot[].notice_owner.append(0)
                    slot[].notice_words.append(note^)
                rank.insert(0, Int32(-1))  # (a row of no label, code -1, stays one)
                _codes_placed(rank, target, n, recoded)  # the output's codes, re-numbered over the fold's classes
        present.append(have^)
        fold_targets.append(recoded^)
    var cols = _all_columns(dj)
    var run = _set_of(slot, xa_at, n, width, MEMBER_I32 if classifier else MEMBER_F32)
    run.skip_lacking = marked or frozen  # (each fold's classes are read above; a row of no label has none)
    for f in range(len(tr_at)):  # driver-loop: over the cv folds (admission into the set, once each)
        var lacking = classifier and len(present[f]) < k_j
        if lacking and _reads_held(slot[].plans[j]):
            # (lane w708c) its words over the classes the fold holds, as a stack's lacking fold (`_add_held`)
            var held = List[Int32](capacity=len(present[f]))
            for c in range(len(present[f])):  # small-loop(the fold's classes)
                held.append(Int32(present[f][c]))
            _add_held(slot, run, j, held, Int(fold_targets[f].unsafe_ptr()), 0, tr_at[f], tr_n[f],
                      Int(cols.unsafe_ptr()), dj)
            continue
        _add_drawn(slot, run, j, len(present[f]) if lacking else k_j,
                   Int(fold_targets[f].unsafe_ptr()) if lacking else target, 0, tr_at[f], tr_n[f],
                   Int(cols.unsafe_ptr()), dj)
    for f in range(len(tr_at) if len(kept) > 0 else 0):  # small-loop(the folds: a few words each)
        var own = List[Int32]()
        for c in range(len(present[f]) if len(present[f]) < k_j else 0):  # small-loop(the classes a lacking fold holds)
            own.append(Int32(present[f][c]))
        meta_kept_tell(run.plans[f], [meta_kept_narrow(kept, own, marked, unlabelled[f])])
    # audit w974a: a search is told which of the output's classes a lacking fold holds (its scorers read them all), the label
    # -1 among them where its rows have no class in `target`
    var among = marked and len(kept) > 0 and kept[0] != 0
    var asks = classifier and not frozen and held_form(slot[].plans[j])
    for f in range(len(tr_at) if asks else 0):  # small-loop(the folds: a few words each)
        if len(present[f]) == k_j:
            continue
        var places = List[Int32]()
        for c in range(len(present[f])):  # small-loop(the classes the fold holds)
            places.append(Int32(kept[1 + present[f][c]] if among else present[f][c]))
        meta_held_tell(run.plans[f], kept[0] if among else k_j, meta_kept_place(kept) if among else -1, places)
    # the column: every fold's test rows and their values one fold after another, then one scatter (the folds are a partition)
    var tested = List[Int32](length=max(n, 1), fill=Int32(0))
    var words = List[Float32](length=max(n, 1), fill=0.0)  # (the augmented rows are float32)
    var done = 0
    try:
        _fit_set(run, call, 1)
        for f in range(len(te_at)):  # driver-loop: over the cv folds (each fold's test rows answered)
            var m = te_n[f]
            var block = List[Float32](length=max(m * dj, 1), fill=0.0)
            gather_view_f32(slot[].glue, xa_at, n, width, te_at[f], m, Span(cols), dj, block)
            var answer = List[Float64]()
            var acols = _unit_answer(run.plans[f], run.states[f], operation, Int(block.unsafe_ptr()), m, dj, answer)
            var held = List[Int]()
            if classifier and len(present[f]) < k_j:
                held = present[f].copy()
            var values = _chain_values(slot[].glue, answer, acols, m, operation, method == CHAIN_BY_LOG_PROBA, classifier,
                                       more, at, k_j, held, name,
                                       marked and operation != MEMBER_OP_PREDICT and folds_k <= 3)
            if done + m > n:
                raise Error("member ABI: a chain's folds test more rows than the fit has")
            member_convert(Int(values.unsafe_ptr()), MEMBER_F64, 1, Int(words.unsafe_ptr()) + 4 * done, MEMBER_F32, m, 1,
                           False)
            if m > 0:
                unsafe_memcpy(dest=tested.unsafe_ptr().unsafe_offset(done), src=_I32P(unsafe_from_address=te_at[f]), count=m)
            done += m
            _ = len(values)  # read through its address by the move
            _ = len(block)
        var whole = List[Float64](length=max(n, 1), fill=0.0)
        if done > 0:
            _ = xt_scatter(slot[].glue, Int(whole.unsafe_ptr()), Int(words.unsafe_ptr()), Int(tested.unsafe_ptr()), n, 1,
                           done, 1, 0)
        _ = len(words)  # read through their addresses by the scatter
        _ = len(tested)
        chain_column_put(xa_at, n, width, dj, Int(whole.unsafe_ptr()), 1, 0)
        _ = len(whole)
    finally:
        for f in range(len(run.states)):  # driver-loop: over the fold members (none is kept)
            _free_unit(run.plans[f], run.states[f])
            run.states[f] = 0
    _ = len(rows)  # read through the fold addresses above
    _ = len(counts)
    _ = len(cols)
    _ = len(fold_targets)  # read by the set's fits through their addresses


def _chain_answer(slot: _SlotPtr, call: _CallPtr, operation: Int, mut table: List[Float64]) raises:
    """`_chain_answer_rows`, and the slots it made (a slot X's growing columns) freed, returned or raised."""
    var slots = List[MemberHandoff]()
    try:
        _chain_answer_rows(slot, call, operation, table, slots)
    except error:
        _ = member_handoffs_free(slots)
        raise error^
    _slots_done(slots, _name(slot[].kind))


def _chain_answer_rows(slot: _SlotPtr, call: _CallPtr, operation: Int, mut table: List[Float64],
                       mut slots: List[MemberHandoff]) raises:
    """`_BaseChain._get_predictions(X, output_method)`: along the chain, member j answers X and the earlier members'
    chain_method answers (its feature column), and its `operation` answer goes to output order[j] of `table`
    (float64 n x t)."""
    var classifier = slot[].kind == META_CHAIN_CLASSIFIER
    var name = _name(slot[].kind)
    var n = call[].x.rows
    var d = call[].x.cols
    var t = Int(slot[].more_words[0])
    var method = Int(slot[].words[CHAIN_METHOD]) if classifier else CHAIN_BY_PREDICT
    var feature_op = _chain_operation(method)
    var starts = _chain_value_starts(slot[].more_words, t) if classifier else List[Int]()
    var width = d + t
    # a slot X (lane w833): the augmented rows, each member's rows of it and the column a member adds are slots, so only
    # that column crosses the bus; host rows: the augmented rows and each member's are host blocks, as before
    var handed = call[].x.data < 0
    var xa = List[Float32](length=1 if handed else max(n * width, 1), fill=0.0)
    var xa_at = Int(xa.unsafe_ptr())
    if not handed:
        chain_rows_place(call[].x.data, n, d, xa_at, width)
    elif t > 1:
        ref route = slot[].plans[0].route
        slots.append(member_handoff_new(route, n, width))
        slots.append(member_handoff_new(route, n, width))
        slots.append(member_handoff_new(route, n, 1))
        _slot_columns(slot, member_word_view(call[].x.data, n, d), member_identity_columns(d), slots[0].view(), 0)
    # an output's answers after another, laid out as rows x outputs in one pass of the core's converter after the chain (audit
    # w973a: each member's step sent the whole table up and down)
    var by_output = List[Float64](length=max(n * t, 1), fill=0.0)
    for j in range(t):  # driver-loop: over the chain (each member reads the columns the earlier ones made)
        var o = Int(slot[].more_words[1 + j])
        var at = starts[o] if classifier else 0
        var dj = d + j
        var block = List[Float32]()
        var bx = call[].x.data
        if j > 0 and handed:
            bx = member_x_word(slots[1].view())
            _slot_columns(slot, slots[0].view(), member_identity_columns(dj), member_word_view(bx, n, dj), 0)
        elif j > 0:
            block = List[Float32](length=max(n * dj, 1), fill=0.0)
            chain_columns_copy(xa_at, n, width, dj, Int(block.unsafe_ptr()))
            bx = Int(block.unsafe_ptr())
        var answer = List[Float64]()
        var acols = _unit_answer(slot[].plans[j], slot[].states[j], feature_op, bx, n, dj, answer)
        var labels = Int(slot[].more_words[1 + t + o]) if classifier else 0
        var feature = _chain_values(slot[].glue, answer, acols, n, feature_op, method == CHAIN_BY_LOG_PROBA, classifier,
                                    slot[].more_words, at, labels, List[Int](), name)
        if j < t - 1 and handed:
            var column = List[Float32](length=max(n, 1), fill=0.0)
            chain_column_put(Int(column.unsafe_ptr()), n, 1, 0, Int(feature.unsafe_ptr()), 1, 0)
            member_handoff_write_view(slot[].plans[0].route, slots[2].view(), Int(column.unsafe_ptr()))
            _ = len(column)  # read by the upload above
            _slot_columns(slot, slots[2].view(), member_identity_columns(1), slots[0].view(), dj)
        elif j < t - 1:
            chain_column_put(xa_at, n, width, dj, Int(feature.unsafe_ptr()), 1, 0)
        if operation != feature_op or method == CHAIN_BY_LOG_PROBA:
            var asked = List[Float64]()
            var ocols = _unit_answer(slot[].plans[j], slot[].states[j], operation, bx, n, dj, asked)
            var output = _chain_values(slot[].glue, asked, ocols, n, operation, False, classifier, slot[].more_words, at,
                                       labels, List[Int](), name)
            if n > 0:
                unsafe_memcpy(dest=by_output.unsafe_ptr().unsafe_offset(o * n), src=output.unsafe_ptr(), count=n)
        elif n > 0:  # the feature column IS the answer
            unsafe_memcpy(dest=by_output.unsafe_ptr().unsafe_offset(o * n), src=feature.unsafe_ptr(), count=n)
        _ = len(feature)
        _ = len(block)
    table = List[Float64](length=max(n * t, 1), fill=0.0)
    member_convert(Int(by_output.unsafe_ptr()), MEMBER_F64, n, Int(table.unsafe_ptr()), MEMBER_F64, t, n, True)
    _ = len(by_output)
    _ = len(xa)


def _call_chain(slot: _SlotPtr, call: _CallPtr, operation: Int) raises:
    """ClassifierChain / RegressorChain predict (each output's label value or prediction), predict_proba and
    decision_function (a classifier chain: each output's probability of its second class, its decision value), float64
    rows x outputs; score: the subset accuracy of a classifier chain (ClassifierMixin.score: every output right, weighted
    by sample_weight) or the uniform-average R^2 of a regressor chain (RegressorMixin.score, TransformedTargetRegressor's
    one R^2 body)."""
    var classifier = slot[].kind == META_CHAIN_CLASSIFIER
    var name = _name(slot[].kind)
    var n = call[].x.rows
    var t = Int(slot[].more_words[0])
    if operation == MEMBER_OP_SCORE:
        var table = List[Float64]()
        _chain_answer(slot, call, MEMBER_OP_PREDICT, table)
        if not call[].y.dense_host(MEMBER_F32) or call[].y.rows != n or call[].y.cols != t:
            raise Error("TypeError: a " + name + " member scores Y as dense host float32 rows of its outputs")
        var weights = call[].weights.data if call[].weights.rows > 0 else 0
        if classifier:
            var pred = List[Float32](length=max(n * t, 1), fill=0.0)  # (a label is one of Y's float32 numbers)
            member_convert(Int(table.unsafe_ptr()), MEMBER_F64, t, Int(pred.unsafe_ptr()), MEMBER_F32, n, t, False)
            call[].value = _rows_right(Int(pred.unsafe_ptr()), call[].y.data, n, t, n, True, 0, weights)
            _ = len(pred)
        else:
            call[].value = seam_score_r2_weighted(call[].y.data, Int(table.unsafe_ptr()), n, t, weights, True)
        _ = len(table)
        return
    if operation != MEMBER_OP_PREDICT and not (classifier and (operation == MEMBER_OP_PREDICT_PROBA
                                                               or operation == MEMBER_OP_DECISION)):
        member_unsupported(name, operation)
    if not call[].dst.dense_host(MEMBER_F64) or call[].dst.rows != n or call[].dst.cols != t:
        raise Error("TypeError: a " + name + " member writes its answer as dense host float64 rows of its outputs")
    var answer = List[Float64]()
    _chain_answer(slot, call, operation, answer)
    member_convert(Int(answer.unsafe_ptr()), MEMBER_F64, t, call[].dst.data, MEMBER_F64, n, t, False)  # the caller's words
    _ = len(answer)


# ---- SelfTrainingClassifier


def _fit_self[placed: Bool](slot: _SlotPtr, call: _CallPtr) raises:
    """SelfTrainingClassifier.fit (semi_supervised/_self_training.py): y's unlabelled rows carry the code -1 (the
    schema's "unlabeled": the label -1 is no class). Each round fits the base on the labelled rows (one unit at its row
    draw), takes its predict_proba of the unlabelled rows (one gather), labels the rows the criterion picks
    (MH_SELF_ROUND, model_selection/msel_rows_host.mojo and msel_rows_device.mojo), until every row is labelled,
    max_iter rounds ran, or a round picks none; then the base is fitted on every labelled row (estimator_). Fitted words:
    [n_iter, termination]; codes: transduction (-1: still unlabelled), then labeled_iter.
    `placed` (lane w971; chosen once per fit by `_fit_more`, so any other fit compiles to the statements it had): the base
    answers a frozen classifier's classes, which are not y's. The rounds then run on codes of the classes of both, as
    scikit-learn's transduction_ holds y's labels and the ones the estimator predicts: y's class c is search_from[c] of
    them and the classifier's class c search_kept[1 + c]. classes_ are the classifier's; the transduction keeps the codes
    of both, and `fitted_labels` their labels in y's own type (`_export_transduction`)."""
    var n = call[].x.rows
    var d = call[].x.cols
    var k = call[].classes
    var units_k = k
    comptime if placed:
        k = len(slot[].search_kept) - 1  # (the classifier's own count, whatever a meta-estimator around this one codes)
        units_k = slot[].search_kept[0]
    # every step over the rows is one device step of this column's helpers (lane w973: was host loops over the rows)
    var steps = _rows_entry()
    var given: List[Int32] = [-1]  # the round's code of each class of y (first: of a row of none)
    var place = List[Int32](capacity=max(k, 1))  # the round's code of each class the base answers
    comptime if placed:
        given.extend(_class_places(slot[].search_from))  # (-1 too for y's class -1, which a search around this fit codes)
        for c in range(k):  # small-loop(the classifier's classes)
            place.append(Int32(slot[].search_kept[1 + c]))
    else:
        for c in range(k):  # small-loop(the fit's classes)
            given.append(Int32(c))
            place.append(Int32(c))
    # the codes the rounds run on (transduction_) and, after them, labeled_iter_ before the rounds: 0, and -1 with no label.
    # Two tables, one step
    var of_y = len(given)
    for c in range(of_y):  # small-loop(y's classes)
        given.append(Int32(0) if given[c] >= 0 else Int32(-1))
    var marks = List[Int32](length=max(2 * n, 1), fill=Int32(-1))
    var trans = Int(marks.unsafe_ptr())
    var iters = trans + 4 * n
    if n > 0:
        _ = msel_place_i32(steps, Int(given.unsafe_ptr()), of_y, call[].y.data, n, trans, 2)
    _ = len(given)  # read through its address by the step
    var rows_l = List[Int32](length=max(n, 1), fill=Int32(0))  # the labelled rows' numbers, ascending
    var rows_u = List[Int32](length=max(n, 1), fill=Int32(0))  # and the others'
    var left = msel_rows_where_i32(steps, trans, n, -1, Int(rows_u.unsafe_ptr()), Int(rows_l.unsafe_ptr()))
    if left == n:
        raise Error("ValueError: SelfTrainingClassifier needs at least one labelled row (a label other than -1)")
    var max_iter = Int(slot[].words[SELF_MAX_ITER])
    var criterion = Int(slot[].words[SELF_CRITERION])
    var threshold = slot[].words[SELF_THRESHOLD]
    var k_best = Int(slot[].words[SELF_K_BEST])
    # scikit-learn's two UserWarnings of SelfTrainingClassifier.fit, in its order, as fit notices the PACK raises
    # (audit w550-a7a: the lane raised neither)
    if left == 0:
        var words = List[Float64]()
        member_notice_add(words, MEMBER_NOTICE_SELF_NO_UNLABELED)
        slot[].notice_owner.append(0)
        slot[].notice_words.append(words^)
    if criterion == 1 and k_best > left:
        var words = List[Float64]()
        member_notice_add(words, MEMBER_NOTICE_SELF_K_BEST)
        slot[].notice_owner.append(0)
        slot[].notice_words.append(words^)
    _expand(slot, 1)
    var cols = _all_columns(d)
    var n_iter = 0
    var done = -1
    while left > 0 and (max_iter < 0 or n_iter < max_iter):  # driver-loop: over the self-training rounds
        n_iter += 1
        var state = _fit_one(slot, call, 0, units_k, trans, Int(rows_l.unsafe_ptr()), n - left, False, placed)
        var taken = 0
        try:
            var block = List[Float32](length=max(left * d, 1), fill=0.0)
            gather_view_f32(slot[].glue, call[].x.data, n, d, Span(rows_u), left, Span(cols), d, block)
            var proba = List[Float64]()
            var pcols = _unit_answer(slot[].plans[0], state, MEMBER_OP_PREDICT_PROBA, Int(block.unsafe_ptr()), left, d,
                                     proba)
            if pcols > len(place):
                raise Error("member ABI: a SelfTrainingClassifier's estimator answers " + String(pcols) + " columns of "
                            + String(len(place)) + " classes")
            taken = msel_self_round(steps, Int(proba.unsafe_ptr()), left, pcols, Int(rows_u.unsafe_ptr()),
                                    Int(place.unsafe_ptr()), n, criterion == 1, threshold, k_best, n_iter, trans, iters)
            _ = len(block)
            _ = len(proba)
        finally:
            _free_unit(slot[].plans[0], state)
        if taken == 0:
            done = SELF_DONE_NO_CHANGE
            break
        left = msel_rows_where_i32(steps, trans, n, -1, Int(rows_u.unsafe_ptr()), Int(rows_l.unsafe_ptr()))
    if n_iter == max_iter:
        done = SELF_DONE_MAX_ITER
    if left == 0:
        done = SELF_DONE_ALL_LABELED
    var kept = _fit_one(slot, call, 0, units_k, trans, Int(rows_l.unsafe_ptr()), n - left, True, placed)
    slot[].states = List[Int](length=1, fill=kept)
    _ = len(cols)
    _ = len(rows_l)  # read through their addresses by the steps and the fits above (the last-use rule)
    _ = len(rows_u)
    _ = len(place)
    _frozen_labels_kept(slot, 1, k)  # (`placed`: the labels of the classes of both, which the kept transduction's codes name)
    slot[].more_words = [Float64(n_iter), Float64(done)]
    slot[].more_codes = marks^  # (transduction_, then labeled_iter_)
    slot[].classes = k


# ---- FixedThresholdClassifier / TunedThresholdClassifierCV


def _fit_fixed(slot: _SlotPtr, call: _CallPtr) raises:
    """FixedThresholdClassifier.fit: estimator_ fitted on every row (one unit). Fitted words: the negative and positive
    class codes of `_threshold_scores_to_class_labels` (pos_label None: codes 0 and 1; given: its class code from the
    fit-time admission, -2 when it names no class, raised at predict as scikit-learn raises it there)."""
    var k = call[].classes
    _expand(slot, 1)
    slot[].states = List[Int](length=1, fill=_fit_one(slot, call, 0, k, call[].y.data, 0, 0, True,
                                                      _unit_keeps_classes(slot[].plans[0])))
    var neg = 0
    var pos = 1
    if slot[].words[FIX_POS_GIVEN] != 0.0:
        pos = Int(slot[].more_fit[0]) if len(slot[].more_fit) > 0 else -2
        neg = 1 - pos if pos >= 0 else 0
    slot[].more_words = [Float64(neg), Float64(pos)]
    slot[].classes = k


def _fit_tuned(slot: _SlotPtr, call: _CallPtr) raises:
    """TunedThresholdClassifierCV.fit (model_selection/_classification_threshold.py `_fit`): estimator_ on every row
    (refit=True) or on the first fold's train rows; the fold members (one member set, the train rows of each fold of
    the cv: stratified folds of an int cv, or a splitter's) answer their test rows by the response method (the
    probability of class 1, or the decision value); per fold the candidate thresholds (numpy's linspace from the
    lowest to the highest answer, or the given list) and the scorer at each (`_CurveScorer`: the labels the threshold
    gives, the search's ONE scorer body `seam_msel_scorer_value`); the folds' scores interpolated at the decision
    thresholds and averaged; the best. Fitted words: [best_threshold_, best_score_, m, (store_cv_results) the m
    thresholds, the m scores]."""
    var n = call[].x.rows
    var d = call[].x.cols
    var w = slot[].words.copy()
    var y = call[].y.data
    # Lane w971: the base answers a frozen classifier's classes, which are not y's (scikit-learn scores the labels each
    # threshold gives, two of that classifier's, against y's own). The scorer's codes are then of the classes of both: y's
    # class c is search_from[c] of them, the classifier's two are search_kept[1] and [2]. Otherwise class c is class c.
    var placed = len(slot[].search_kept) == 3 and len(slot[].search_from) > 0
    var classes = 2
    var low_class = 0
    var high_class = 1
    var truth_from = y
    var truth_codes = List[Int32]()
    if placed:
        classes = slot[].search_kept[0]
        low_class = slot[].search_kept[1]
        high_class = slot[].search_kept[2]
        _codes_taken(slot, _class_places(slot[].search_from), y, n, truth_codes)
        truth_from = Int(truth_codes.unsafe_ptr())
    var refit = w[TUN_REFIT] != 0.0
    var operation = MEMBER_OP_DECISION if Int(w[TUN_RESPONSE]) == MORE_RESPONSE_DECISION else MEMBER_OP_PREDICT_PROBA
    var rows = List[Int32]()
    var counts = List[Int32]()
    var tr_at = List[Int]()
    var tr_n = List[Int]()
    var te_at = List[Int]()
    var te_n = List[Int]()
    # cv='prefit' (audit w550-a7a; scikit-learn's `_fit`: refit must be False, the estimator fitted; estimator_ IS it
    # and its one "split" scores every row): the copy adopted at the construction (`more_prefit`) is copied again into
    # estimator_, so a refit of this state starts from the same estimator
    var prefit = Int(w[TUN_CV_KIND]) == TUN_CV_PREFIT
    var all_rows = List[Int32]()
    if prefit:
        if refit:
            raise Error("ValueError: When cv='prefit', refit cannot be True.")
        if len(slot[].more_prefit) == 0:
            raise Error("NotFittedError: When cv='prefit', `estimator` must be fitted.")
        all_rows = List[Int32](length=max(n, 1), fill=Int32(0))  # every row: the prefit estimator's one validation side
        _ = xt_iota_i32(slot[].glue, Int(all_rows.unsafe_ptr()), n)
        te_at.append(Int(all_rows.unsafe_ptr()))
        te_n.append(n)
    else:
        # (`placed`: y's codes are of as many classes as `search_from` places, more than two inside a search)
        var y_classes = len(slot[].search_from) if placed else 2
        _more_folds(slot, n, y, y_classes, 0, False, rows, counts, tr_at, tr_n, te_at, te_n)
        if not refit and len(te_at) > 1:
            raise Error("ValueError: When cv has several folds, refit cannot be False.")
    _expand(slot, 1)
    var kept = 0
    if prefit:
        slot[].plans[0].classes = 2
        slot[].prefit_plans[0].classes = 2  # (the copy's class count, read by its completing import)
        kept = _prefit_copy(slot, 0, 0)
    elif refit:
        kept = _fit_one(slot, call, 0, 2, y, 0, 0, True, placed)
    else:
        kept = _fit_one(slot, call, 0, 2, y, tr_at[0], tr_n[0], True, placed)
    slot[].states = List[Int](length=1, fill=kept)
    var given = List[Float64]()
    for i in range(Int(w[TUN_GIVEN])):  # small-loop(the given thresholds)
        given.append(w[TUN_HEAD + i])
    var count = Int(w[TUN_THRESHOLDS])
    var row = msel_scorer_row(Int(w[TUN_SCORER]))
    var positive = -1
    if w[TUN_POSITIVE] != 0.0:
        positive = Int(slot[].more_fit[1]) if len(slot[].more_fit) > 1 else -2
    var entries = meta_route_entries()
    var steps = entries.split.helpers
    var notices = List[Float64]()
    var fold_thresholds = List[List[Float64]]()
    var fold_scores = List[List[Float64]]()
    var cols = _all_columns(d)
    var run = _set_of(slot, call[].x.data, n, d, MEMBER_I32)
    run.skip_lacking = placed
    for f in range(len(tr_at)):  # driver-loop: over the cv folds (admission into the set, once each)
        _add(slot, run, 0, 2, y, 0, tr_at[f], tr_n[f])
    try:
        if not prefit:
            _fit_set(run, call, 1)
        for f in range(len(te_at)):  # driver-loop: over the cv folds (each fold's curve)
            var m = te_n[f]
            var block = List[Float32](length=max(m * d, 1), fill=0.0)
            gather_view_f32(slot[].glue, call[].x.data, n, d, te_at[f], m, Span(cols), d, block)
            var answer = List[Float64]()
            # (prefit: the one side is every row, answered by estimator_ itself, as scikit-learn's curve scorer)
            var acols = 0
            if prefit:
                acols = _unit_answer(slot[].plans[0], kept, operation, Int(block.unsafe_ptr()), m, d, answer)
            else:
                acols = _unit_answer(run.plans[f], run.states[f], operation, Int(block.unsafe_ptr()), m, d, answer)
            var col = 1 if (operation == MEMBER_OP_PREDICT_PROBA and acols > 1) else 0
            var scores = List[Float64](length=max(m, 1), fill=0.0)
            var truth = List[Int32](length=max(m, 1), fill=Int32(0))
            var ends: List[Float64] = [0.0, 0.0]
            # the fold's test rows: their class (one gather), their score and the least and largest one (one device step)
            if m > 0:
                _ = xt_gather_i32(slot[].glue, truth_from, te_at[f], Int(truth.unsafe_ptr()), n, m)
                _ = msel_f64_column(steps, Int(answer.unsafe_ptr()), m, acols, col, Int(scores.unsafe_ptr()), False,
                                    Int(ends.unsafe_ptr()))
            _ = len(answer)
            var thresholds = given.copy() if count < 0 else linspace(ends[0], ends[1], count)
            # every candidate threshold's labels in ONE glue call per batch of thresholds (audit w550-a7a: was one
            # call, upload and device synchronization per threshold); a batch holds at most _TUNED_LABEL_WORDS words
            var total = len(thresholds)
            var per = max(1, min(total, _TUNED_LABEL_WORDS // max(m, 1)))
            var labels = List[Int32](length=max(per * m, 1), fill=Int32(0))
            var values = List[Float64](capacity=total)
            var first = 0
            while first < total:  # driver-loop: over the batches of candidate thresholds (one glue call each)
                var batch = min(per, total - first)
                _ = xt_threshold_codes(slot[].glue, Int(scores.unsafe_ptr()), 1, 0,
                                       Int(thresholds.unsafe_ptr()) + 8 * first, batch, Int(labels.unsafe_ptr()), m,
                                       low_class, high_class, False)
                for q in range(batch):  # driver-loop: over the batch's thresholds (one score each)
                    values.append(seam_msel_scorer_value(entries.metric, entries.cluster, slot[].more_label_words, row,
                                                         Int(truth.unsafe_ptr()), Int(labels.unsafe_ptr()) + 4 * q * m,
                                                         m, classes, 1, positive, notices))
                first += batch
            if len(thresholds) > 0 and isclose(thresholds[0], thresholds[len(thresholds) - 1]):
                raise Error("ValueError: The provided estimator makes constant predictions. Therefore, it is "
                            + "impossible to optimize the decision threshold.")
            fold_thresholds.append(thresholds^)
            fold_scores.append(values^)
            _ = len(block)
            _ = len(scores)
            _ = len(truth)
            _ = len(labels)
    finally:
        for f in range(len(run.states)):  # driver-loop: over the fold members (none is kept)
            _free_unit(run.plans[f], run.states[f])
            run.states[f] = 0
    _ = len(rows)
    _ = len(counts)
    _ = len(cols)
    _ = len(all_rows)  # prefit's one side, read through its address above
    _ = len(truth_codes)  # y's codes among the classes of both, read through `truth_from`
    if len(notices) > 0:
        # the scorer's warnings (an ill-defined metric at some threshold), raised by the PACK after the fit
        slot[].notice_owner.append(0)
        slot[].notice_words.append(notices^)
    var decision = given.copy()
    if count >= 0:
        var low = Float64(0.0)
        var high = Float64(0.0)
        for f in range(len(fold_thresholds)):  # small-loop(the folds: their lowest and highest threshold)
            for q in range(len(fold_thresholds[f])):  # small-loop(one fold's thresholds)
                var v = fold_thresholds[f][q]
                if (f == 0 and q == 0) or v < low:
                    low = v
                if (f == 0 and q == 0) or v > high:
                    high = v
        decision = linspace(low, high, count)
    var objective = List[Float64]()
    var best = tuned_objective(decision, fold_thresholds, fold_scores, objective)
    var store = w[TUN_STORE] != 0.0
    var more = List[Float64]()
    more.append(decision[best])
    more.append(objective[best])
    more.append(Float64(len(decision)) if store else 0.0)
    if store:
        for i in range(len(decision)):  # small-loop(cv_results_' thresholds)
            more.append(decision[i])
        for i in range(len(objective)):  # small-loop(cv_results_' scores)
            more.append(objective[i])
    slot[].more_words = more^
    slot[].classes = 2


def _threshold_scores(slot: _SlotPtr, call: _CallPtr, mut scores: List[Float64]) raises -> Bool:
    """A threshold classifier's y_score over X (`_get_response_values_binary`): estimator_'s probability of the positive
    class (classes[-1] when pos_label is None), or its decision value (negated when the positive class is the first);
    answers whether it was predict_proba."""
    var kind = slot[].kind
    var n = call[].x.rows
    var proba = True
    var pos = 1
    if kind == META_FIXED_THRESHOLD:
        proba = Int(slot[].words[FIX_RESPONSE]) != MORE_RESPONSE_DECISION
        pos = Int(slot[].more_words[1])
        if pos < 0:
            var shown = String("")
            for i in range(len(slot[].more_label_words)):  # small-loop(the classes' reprs)
                shown += (" " if i > 0 else "") + slot[].more_label_words[i]
            raise Error("ValueError: pos_label is not a valid label: It should be one of [" + shown + "]")
    else:
        proba = Int(slot[].words[TUN_RESPONSE]) != MORE_RESPONSE_DECISION
    var answer = List[Float64]()
    var cols = _unit_answer(slot[].plans[0], slot[].states[0],
                            MEMBER_OP_PREDICT_PROBA if proba else MEMBER_OP_DECISION, call[].x.data, n,
                            call[].x.cols, answer)
    scores = List[Float64](length=max(n, 1), fill=0.0)
    if proba or pos != 0:  # one column of estimator_'s answer, moved
        var col = min(pos, cols - 1) if proba else 0
        member_convert(Int(answer.unsafe_ptr()) + 8 * col, MEMBER_F64, cols, Int(scores.unsafe_ptr()), MEMBER_F64, n, 1,
                       False)
    elif n > 0:  # its sign turned: one step on this column
        _ = msel_f64_column(_rows_entry(), Int(answer.unsafe_ptr()), n, cols, 0, Int(scores.unsafe_ptr()), True)
    _ = len(answer)
    return proba


def _predict_threshold(slot: _SlotPtr, call: _CallPtr) raises:
    """FixedThresholdClassifier / TunedThresholdClassifierCV predict: `_threshold_scores_to_class_labels(y_score,
    threshold, classes_, pos_label)` (the x_trees glue's XT_THRESHOLD_CODES, xtrees/ops_device_elem.mojo
    `threshold_row`): the positive class where the
    score is at or above the threshold ('auto': 0.5 over probabilities, 0.0 over decision values; the tuned
    best_threshold_), int32 codes."""
    var name = _name(slot[].kind)
    var n = call[].x.rows
    _codes_dst(call, n, name)
    if slot[].classes != 2:
        # (lane w696c: scikit-learn's _get_response_values_binary, utils/_response.py; a fit on one class passes
        # type_of_target's "binary", and the positive code 1 written here names no label of it)
        raise Error("ValueError: Expected 'estimator' to be a binary classifier. Got " + String(slot[].classes)
                    + " classes instead.")
    var scores = List[Float64]()
    var proba = _threshold_scores(slot, call, scores)
    var threshold = Float64(0.0)
    var neg = 0
    var pos = 1
    if slot[].kind == META_FIXED_THRESHOLD:
        if slot[].words[FIX_AUTO] != 0.0:
            threshold = 0.5 if proba else 0.0
        else:
            threshold = slot[].words[FIX_THRESHOLD]
        neg = Int(slot[].more_words[0])
        pos = Int(slot[].more_words[1])
    else:
        threshold = slot[].more_words[0]
    # the glue's XT_THRESHOLD_CODES, one body per row on its device or the host column (audit w550-a7a: was a host loop)
    var cut: List[Float64] = [threshold]
    _ = xt_threshold_codes(slot[].glue, Int(scores.unsafe_ptr()), 1, 0, Int(cut.unsafe_ptr()), 1, call[].dst.data, n,
                           neg, pos, False)
    _ = len(scores)
    _ = len(cut)


# ---- THE ADOPTED ESTIMATORS (audit w550-a7a's kept copy; lane w931: one mechanism for every prefit form)
#
# TunedThresholdClassifierCV(cv='prefit'), SelectFromModel(prefit=True), Stacking*(cv='prefit') and a CalibratedClassifierCV
# over a FrozenEstimator keep one fitted copy per estimator they were given (`more_prefit`, on `prefit_plans`), made at
# the construction from the caller's states (IMPORT META_BLOCK_ADOPT) or, for a loaded state, from its own fitted
# estimators. Each fit copies them into the fitted state's own units (`_prefit_copy`), so a refit starts from the same
# estimators and the units are freed as any fit's. Nothing here runs for any other state.


#: a Stacking's one settings word, written by its admission for cv='prefit' only (ensemble/meta_admit_vote.mojo
#: `_admit_stack`; no word otherwise)
comptime META_STACK_PREFIT = 1.0


#: a SelectFromModel(prefit=True)'s kept importances (`prefit_words`): this many head words [features, rows, the fitted
#: l1_ratio_ of an ElasticNetCV (0 otherwise), classes], then rows x features float32 words
comptime META_PREFIT_HEAD = 4


def _prefit_plan(slot: _SlotPtr, u: Int) -> MemberPlan:
    """The plan adopted estimator `u` is kept on (`_given_plan`): this state's own clone of it, whose words the admission
    read from the same caller's state."""
    if slot[].adopts == META_ADOPTS_BASES:
        return slot[].plans[u].copy()
    return _given_plan(slot[].adopts, slot[].words, slot[].base_plans, u)


def _prefit_drop(slot: _SlotPtr):
    """The kept copies freed, once each (one lent by the plan store entry is the entry's: `prefit_lent`), and what was
    read with them. Never raises."""
    if slot[].prefit_lent == 0:
        for u in range(len(slot[].more_prefit)):  # small-loop(the adopted estimators)
            _free_unit(slot[].prefit_plans[u], slot[].more_prefit[u])
    slot[].prefit_lent = 0
    slot[].more_prefit = List[Int]()
    slot[].prefit_plans = List[MemberPlan]()
    slot[].prefit_labels = List[List[MemberLabels]]()
    slot[].prefit_words = List[Float64]()
    slot[].prefit_clone_words = String("")


def _prefit_keep(slot: _SlotPtr, u: Int, src: MemberPlan, src_state: Int, classes: Int, name: String,
                 counts: List[Int]) raises:
    """One more kept copy: the fitted `src_state` (on `src`, of `classes` classes, or of `counts` an output, of class
    `name`) copied into a new state on `_prefit_plan(slot, u)` (`_fitted_on`)."""
    var source = src.copy()
    source.classes = classes
    source.class_counts = counts.copy()
    var plan = _prefit_plan(slot, u)
    plan.classes = classes
    plan.class_counts = counts.copy()
    var kept = _fitted_on(source, src_state, plan)
    if slot[].prefit_clone_words.byte_length() == 0 and not _frozen_plan(plan):
        slot[].prefit_clone_words = _unfitted_words(slot[].adopts, name)
    slot[].more_prefit.append(kept)
    slot[].prefit_plans.append(plan^)


def _prefit_copy(slot: _SlotPtr, u: Int, kept: Int) raises -> Int:
    """A fitted state of this fit's own for nested member `u`: kept copy `kept` copied again on the slot's plan `u`. The
    caller owns it. Once per fitted unit of a prefit form's fit."""
    if slot[].prefit_lent != 0:
        return _given_copy(slot[].prefit_lent, kept, slot[].plans[u])
    return _fitted_on(slot[].prefit_plans[kept], slot[].more_prefit[kept], slot[].plans[u])


def _prefit_adopt(slot: _SlotPtr, call: _CallPtr) raises:
    """IMPORT META_BLOCK_ADOPT of the forms above: each C state handle of the call (one per adopted estimator, a stack's
    in member order) copied once and kept; the copies of an earlier adoption go first. When one is not fitted nothing is
    adopted and the fit raises scikit-learn's words for it (`prefit_refusal`). A SelectFromModel reads the importances
    and makes its selection at once (`_prefit_read`): scikit-learn's mask reads the prefit estimator before any fit. A
    refusal keeps nothing; a selector keeps its words for its fit and its mask. Once per construction or set_params."""
    var count = call[].x.rows * call[].x.cols
    var need = len(slot[].stack_kinds) if slot[].adopts == META_ADOPTS_BASES else 1
    if count != need or call[].x.dtype != MEMBER_I64 or call[].x.data == 0 or call[].class_counts == 0:
        raise Error("member ABI: a " + _name(slot[].kind) + " member adopts one int64 state handle and one class count per "
                    + "estimator")
    _prefit_drop(slot)
    var handles = _I64P(unsafe_from_address=call[].x.data)
    var counts = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].class_counts)
    var asked_name = String("estimator")
    var select = slot[].adopts == META_ADOPTS_SELECT
    try:
        for u in range(count):  # small-loop(the adopted estimators)
            var asked = member_state_find_held(Int(handles[unsafe_offset=u]))
            if not asked[].record.fitted:
                slot[].prefit_refusal = _unfitted_words(slot[].adopts, asked[].record.name)
                if select:
                    _drop_states(slot)  # (an earlier estimator's mask is not this one's)
                return
        for u in range(count):  # small-loop(the adopted estimators: one copy of a fitted state each)
            var given = member_state_find_held(Int(handles[unsafe_offset=u]))
            asked_name = given[].record.name.copy()
            _prefit_keep(slot, u, given[].plan, given[].state, counts[unsafe_offset=u], given[].record.name,
                         meta_output_counts(given[].record.labels))
            slot[].prefit_labels.append(given[].record.labels.copy())
            if select:
                ref shape = given[].record.fitted_shape
                _prefit_read(slot, given[].plan, given[].state, shape[0] if len(shape) == 3 else 0, counts[unsafe_offset=u])
                _drop_states(slot)
                _prefit_install(slot)
                _nested_outputs(slot)
                _unit_views(slot)
                slot[].fitted = True
        slot[].prefit_refusal = String("")
    except error:
        _drop_states(slot)
        _prefit_drop(slot)
        var words = state_copy_refusal(String("SelectFromModel(prefit=True)") if select else _name(slot[].kind), asked_name,
                                       String(error))  # audit w934a: a refused copy in the user's words
        if select:
            slot[].prefit_refusal = words.copy()
        raise Error(words^)


def _prefit_from_fit(slot: _SlotPtr) raises:
    """After the completing import of a prefit form that adopted nothing (a loaded state: it is made from its
    estimators' settings; lane w696c for a tuned threshold, w931 for every form): scikit-learn's fitted estimators ARE the
    given ones, so the imported ones are kept as the adopted ones, copied once. Best effort: a refused copy loses the
    later refit (refused there in words), never the loaded fit. A selector's mask is made again from the importances its
    words carry, under the settings of the state they were imported into (a set_params of a loaded one). Once per such
    load."""
    if len(slot[].more_prefit) > 0:
        return
    var select = slot[].adopts == META_ADOPTS_SELECT
    var words = List[Float64]()
    if select:
        for i in range(1, len(slot[].rfe_tail)):  # small-loop(the kept importances, after threshold_)
            words.append(slot[].rfe_tail[i])
        var head = len(words) >= META_PREFIT_HEAD
        if (not head or not (words[0] == Float64(slot[].features) and words[1] >= 1.0 and words[3] >= 0.0
                             and words[1] * words[0] == Float64(len(words) - META_PREFIT_HEAD))):
            raise Error("member ABI: a SelectFromModel(prefit=True) member's importances are malformed")
        slot[].classes = Int(words[3]) if slot[].kind == META_RFE_CLASSIFIER else 0
        slot[].plans[0].classes = slot[].classes
    var count = len(slot[].stack_kinds) if slot[].adopts == META_ADOPTS_BASES else 1
    try:
        for u in range(count):  # small-loop(the adopted estimators)
            _prefit_keep(slot, u, slot[].plans[u], slot[].states[u], slot[].plans[u].classes, String("estimator"),
                         slot[].plans[u].class_counts)
        slot[].prefit_labels = slot[].fitted_labels.copy()
        while len(slot[].prefit_labels) > count:  # small-loop(a stack's final estimator's list: it is fitted, not adopted)
            _ = slot[].prefit_labels.pop()
        slot[].prefit_refusal = String("")
    except:
        _prefit_drop(slot)
    if select:
        slot[].prefit_words = words^
        _prefit_mask(slot)
        _unit_views(slot)


# ---- SelectFromModel(prefit=True)


def _prefit_read(slot: _SlotPtr, plan: MemberPlan, state: Int, features: Int, classes: Int) raises:
    """The importances of the fitted estimator `state` (core/select_model_rule.mojo `fitted_importances`, RFE's one read)
    kept as `prefit_words`: every later mask is made from them, never from a copy of the estimator, whose member may not
    export what it publishes. An estimator with neither coef_ nor feature_importances_ is refused in scikit-learn's
    words; the admission's refusals come first, as a fit raises them. `features` 0: as many as the importances say. Once
    per adoption."""
    if slot[].rfe_door_at == META_RFE_DOOR_COUNTS or slot[].rfe_door_at == META_RFE_DOOR_STEP:
        raise Error(slot[].rfe_door.copy())
    if slot[].refusal.byte_length() > 0:
        raise Error(slot[].refusal.copy())  # a kind with no importance block
    var block = Int(slot[].words[META_RFE_BLOCK])
    if block == RFE_COMPUTED_BAYES_SIGMA:
        raise Error("NotImplementedError: mojolearn: SelectFromModel(prefit=True) does not read sigma_ of a fitted "
                    + "BayesianRidge; use importance_getter='coef_'")
    var d = features
    if d < 1:
        var probe = MemberCall(plan.route, state)
        probe.block = rfe_block_of(block)
        _ = member_call(plan.member, MEMBER_OP_EXPORT, probe)
        d = probe.dst.cols
    var rows = 1
    var asked = MemberCall(plan.route, state)
    var scores = fitted_importances(plan, asked, d, block, slot[].words[META_RFE_SQUARED] != 0.0, slot[].rfe_hops, rows)
    var ratio = 0.0
    if Int(slot[].words[META_RFE_P0]) == SELECT_THRESHOLD_FITTED_L1:
        ratio = fitted_l1_ratio(plan, state)
    var words: List[Float64] = [Float64(d), Float64(rows), ratio, Float64(classes)]
    for i in range(len(scores)):  # small-loop(one importance block, once per adoption)
        words.append(Float64(scores[i]))
    slot[].prefit_words = words^


def _prefit_mask(slot: _SlotPtr) raises:
    """The selection over the kept importances under this state's threshold, norm_order and max_features
    (core/select_model_rule.mojo `select_support`, the rule of a fitted SelectFromModel), as the state's fitted words; its
    tail is threshold_, then the kept importances, so a model file carries them. Once per adoption, fit or load."""
    var d = Int(slot[].prefit_words[0])
    var rows = Int(slot[].prefit_words[1])
    var scores = List[Float32](capacity=rows * d)
    for i in range(rows * d):  # small-loop(one importance block)
        scores.append(Float32(slot[].prefit_words[META_PREFIT_HEAD + i]))
    var w = slot[].words.copy()
    var threshold = 0.0
    slot[].rfe_support = select_support(scores, rows, d, slot[].prefit_words[2], Int(w[META_RFE_P0]),
                                        w[META_RFE_P0 + 1], w[META_RFE_P0 + 2], w[META_RFE_P0 + 3],
                                        Int(w[META_RFE_P0 + 4]), threshold)
    slot[].rfe_ranking = List[Float32](length=d, fill=1.0)
    slot[].rfe_columns = List[Int32](capacity=d)
    for j in range(d):  # small-loop(the features: 1 kept, 2 dropped, as a fitted selector's)
        if slot[].rfe_support[j] != 0.0:
            slot[].rfe_columns.append(Int32(j))
        else:
            slot[].rfe_ranking[j] = 2.0
    slot[].rfe_tail = [threshold]
    for i in range(len(slot[].prefit_words)):  # small-loop(the kept importances)
        slot[].rfe_tail.append(slot[].prefit_words[i])
    slot[].features = d


def _prefit_install(slot: _SlotPtr) raises:
    """SelectFromModel(prefit=True)'s fitted state (scikit-learn's `fit`: estimator_ a deep copy of the estimator, no
    member fitted, y read by nothing): the kept copy copied into estimator_, the mask made from the kept importances. At
    the adoption (the mask answers before any fit) and at each fit."""
    slot[].plans = [slot[].prefit_plans[0].copy()]
    slot[].masks = [slot[].base_masks[0]]
    slot[].states = [0]
    slot[].states[0] = _prefit_copy(slot, 0, 0)
    slot[].classes = slot[].prefit_plans[0].classes if slot[].kind == META_RFE_CLASSIFIER else 0
    _prefit_mask(slot)


def _prefit_check(slot: _SlotPtr, call: _CallPtr) raises:
    """What the fit of a state that uses estimators as they were fitted refuses (CHECK FIRST: the previous fit stays): one
    that is not fitted, in scikit-learn's words; for a selector another column count than its estimator's, and more
    max_features than columns (`_check_max_features`)."""
    if len(slot[].more_prefit) == 0:
        raise Error(slot[].prefit_refusal.copy() if slot[].prefit_refusal.byte_length() > 0
                    else _unfitted_words(slot[].adopts, String("estimator")))
    if slot[].adopts != META_ADOPTS_SELECT:
        return
    var d = Int(slot[].prefit_words[0])
    if call[].x.cols != d:
        raise Error("ValueError: X has " + String(call[].x.cols) + " features, but SelectFromModel is expecting "
                    + String(d) + " features as input.")
    var most = Int(slot[].words[META_RFE_P0 + 4])
    if most > d:
        raise Error("ValueError: max_features == " + String(most) + ", must be <= " + String(d) + ".")


def meta_state_prefit_fit(state: Int, rows: Int, mut fit: MetaAdmitFit) raises:
    """THE FIT-TIME ADMISSION of a SelectFromModel(prefit=True) (ensemble/meta_admit_named.mojo `meta_rfe_renew`, asked for
    no other state): the classes of the adopted classifier handed out as the fit's (estimator_ is that classifier whatever
    y is, and scikit-learn's fit reads no y), with one code a row in y's place. Codes when it was fitted on codes; nothing
    for a regressor. Once per such fit."""
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    if slot[].kind != META_RFE_CLASSIFIER or len(slot[].more_prefit) == 0:
        return
    if len(slot[].prefit_labels) > 0 and len(slot[].prefit_labels[0]) > 0:
        fit.labels.append(slot[].prefit_labels[0][0].copy())
    else:
        var words = List[UInt64]()
        for c in range(slot[].prefit_plans[0].classes):  # small-loop(the classes)
            words.append(bitcast[DType.uint64](Int64(c)))
        fit.labels.append(MemberLabels(MEMBER_I64, words^))
    fit.codes = List[Int32](length=max(rows, 1), fill=Int32(0))
    fit.rows = rows
    fit.outputs = 1


def meta_state_prefit_labels(state: Int) raises -> List[List[MemberLabels]]:
    """The classes each fitted base of a StackingClassifier(cv='prefit') knows (ensemble/meta_admit_result.mojo:
    estimators_ ARE the given estimators); empty for every other state. Once per attribute read."""
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    return slot[].fitted_labels.copy()


def meta_state_prefit_classes(state: Int) raises -> List[MemberLabels]:
    """The classes the estimator a TunedThresholdClassifierCV(cv='prefit') adopted was fitted on, for the fit-time
    admission (ensemble/meta_admit_more.mojo `_more_classes`); empty when they are not known (fitted on codes, or a loaded
    state)."""
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    if slot[].kind != META_TUNED_THRESHOLD or len(slot[].prefit_labels) == 0:
        return List[MemberLabels]()
    return slot[].prefit_labels[0].copy()


# ---- Stacking*(cv='prefit')


def _fit_stack_prefit(slot: _SlotPtr, call: _CallPtr) raises:
    """StackingClassifier / StackingRegressor.fit with cv='prefit' (scikit-learn 1.9.1 ensemble/_stacking.py
    `_BaseStacking.fit`): estimators_ the adopted estimators, no base fitted and no fold; the final estimator fitted on
    their outputs over the fit's own rows (`_stack_meta`, predict's one body, so the meta features of a row are the same
    words at the fit and at a predict), with y and the sample weights as given. A base may know other classes than y
    holds: scikit-learn stacks its columns as they are (the first of predict_proba left out when y has two classes,
    `_concatenate_predictions`), and so does `stack_place_run`."""
    var classifier = slot[].kind == META_STACK_CLASSIFIER
    var k = call[].classes if classifier else 0
    var y_dtype = MEMBER_I32 if classifier else MEMBER_F32
    var n = call[].x.rows
    var d = call[].x.cols
    var bases = len(slot[].stack_kinds)
    if _index_given(call) or _stack_folds_call(slot, call):
        raise Error("member ABI: a stacking member with cv='prefit' reads whole rows and no folds")
    if len(slot[].more_prefit) != bases:
        raise Error("member ABI: a stacking member with cv='prefit' holds one fitted estimator per stacked member")
    slot[].classes = k
    slot[].states = List[Int](length=bases + 1, fill=0)
    slot[].fitted_counts = List[Int]()
    for u in range(bases):  # small-loop(the stacked members: one copy of a fitted state each)
        slot[].plans[u].classes = slot[].prefit_plans[u].classes if classifier else 0
        slot[].fitted_counts.append(slot[].plans[u].classes)
        slot[].states[u] = _prefit_copy(slot, u, u)
    slot[].fitted_labels = List[List[MemberLabels]]()
    if classifier:
        # (the final estimator's last: a frozen classifier of fewer classes than y, read by value, lane w971a)
        slot[].fitted_labels = slot[].prefit_labels.copy()
        slot[].fitted_labels.append(slot[].frozen_read[bases].copy() if len(slot[].frozen_read) > bases
                                    else List[MemberLabels]())
        slot[].fitted_counts.append(k)
    _nested_outputs(slot)
    # the width probe over the first rows, as `_fit_stack`'s
    var every = List[Int32]()
    var counts = _stack_counts(slot, k, every)
    var head_keep = List[List[Float32]]()
    var head = VoteRows(call[].x.data, min(n, 2), d)
    var members = _stack_members(slot, slot[].states, 0, head, every, head_keep)
    var widths = List[Int]()
    var refused = stack_place_run(slot[].glue, head, members, slot[].stack_kinds, counts, k, k == 2, 0, 0, 0, 0, 0,
                                  widths, 0)
    _ = len(head_keep)  # the label blocks are read through the RUN above
    _ = len(every)
    if refused != VOTE_ALL_ANSWERED:
        vote_member_raise(members[refused], head)
    var total = 0
    for j in range(len(widths)):  # small-loop(the stacked members)
        total += widths[j]
    var width = total + (d if slot[].flag else 0)
    slot[].widths = widths.copy()
    slot[].total = total
    var meta = List[Float64](length=max(n * width, 1), fill=0.0)
    _stack_meta(slot, VoteRows(call[].x.data, n, d), Int(meta.unsafe_ptr()), width)
    slot[].meta32 = List[Float32](length=max(n * width, 1), fill=0.0)
    member_convert(Int(meta.unsafe_ptr()), MEMBER_F64, width, Int(slot[].meta32.unsafe_ptr()), MEMBER_F32, n, width,
                   False)
    _ = len(meta)
    var last_set = _set_of(slot, Int(slot[].meta32.unsafe_ptr()), n, width, y_dtype)
    _add(slot, last_set, bases, k, call[].y.data, call[].weights.data if call[].weights.given() else 0, 0, 0)
    member_set_fit(last_set)
    _keep_states(slot, last_set, bases)


def _prefit_label_values(labels: MemberLabels) raises -> List[Float32]:
    """The value of each class a prefit base stacked by predict was fitted on: scikit-learn stacks a prefit estimator's
    own predictions (`_label_block`). TEXT labels are no meta feature, as numpy refuses them. Once per label block."""
    if labels.is_text():
        raise Error("ValueError: could not convert string to float: a prefit estimator stacked by predict answers text "
                    + "labels")
    var values = List[Float32](capacity=labels.count())
    for c in range(labels.count()):  # small-loop(the classes)
        if labels.dtype == MEMBER_I64:
            values.append(Float32(Int(bitcast[DType.int64](labels.words[c]))))
        else:
            values.append(Float32(bitcast[DType.float64](labels.words[c])))
    return values^


def _prefit_labels_out(slot: _SlotPtr):
    """EXPORT META_BLOCK_PREFIT_LABELS: per base its labels' dtype, count and text length, then the words and the text
    bytes, one int64 each (dtype -1, the class count and 0: fitted on codes)."""
    var w = List[Int64]()
    for u in range(len(slot[].fitted_labels)):  # small-loop(the stacked members)
        if len(slot[].fitted_labels[u]) == 0:
            w.append(Int64(-1))
            w.append(Int64(slot[].fitted_counts[u]))
            w.append(Int64(0))
            continue
        ref labels = slot[].fitted_labels[u][0]
        w.append(Int64(labels.dtype))
        w.append(Int64(labels.count()))
        w.append(Int64(len(labels.text)))
        for c in range(labels.count()):  # small-loop(the classes)
            w.append(bitcast[DType.int64](labels.words[c]))
        for b in range(len(labels.text)):  # small-loop(the classes' bytes)
            w.append(Int64(Int(labels.text[b])))
    slot[].prefit_label_words = w^


def _labels_block_members(slot: _SlotPtr) -> Int:
    """How many lists of classes META_BLOCK_PREFIT_LABELS holds: one for each of a stack's bases and its final estimator
    and of a vote's members, one for a OneVsOne's base, one for the labels a SelfTrainingClassifier's kept codes name; 0
    for a kind without the block. A few compares, once per export or import of it."""
    if slot[].kind == META_STACK_CLASSIFIER or slot[].kind == META_VOTE_CLASSIFIER:
        return len(slot[].plans)
    return 1 if slot[].kind == META_OVO or slot[].kind == META_SELF_TRAINING else 0


def _prefit_labels_in(slot: _SlotPtr, words: _I64P, count: Int) raises:
    """IMPORT META_BLOCK_PREFIT_LABELS (`_prefit_labels_out`'s layout), every length and byte checked: the words are a
    file's. TEXT classes' offsets are counted again from their NUL-ended bytes."""
    var bad = String("member ABI: a meta member's class words are malformed")
    var members = _labels_block_members(slot)
    var taken = List[List[MemberLabels]]()
    var counts = List[Int]()
    var at = 0
    while at < count:  # small-loop(the stacked members)
        if at + 3 > count or len(taken) >= members:
            raise Error(bad)
        var dtype = Int(words[unsafe_offset=at])
        var classes = Int(words[unsafe_offset=at + 1])
        var length = Int(words[unsafe_offset=at + 2])
        at += 3
        var one = List[MemberLabels]()
        counts.append(classes)
        if dtype == -1 and classes >= 1 and length == 0:
            taken.append(one^)  # fitted on codes: the count alone
            continue
        if classes < 1 or length < 0 or classes > count - at or length > count - at - classes:
            raise Error(bad)
        if dtype == MEMBER_LABELS_TEXT:
            var offsets = List[UInt64]()
            var text = List[UInt8](capacity=length)
            var start = 0
            for b in range(length):  # small-loop(the classes' bytes)
                var v = Int(words[unsafe_offset=at + classes + b])
                if v < 0 or v > 255:
                    raise Error(bad)
                text.append(UInt8(v))
                if v == 0:
                    offsets.append(UInt64(start))
                    start = b + 1
            if start != length or len(offsets) != classes:
                raise Error(bad)
            one.append(MemberLabels(offsets^, text^))
        elif (dtype == MEMBER_I64 or dtype == MEMBER_F64) and length == 0:
            var values = List[UInt64](capacity=classes)
            for c in range(classes):  # small-loop(the classes)
                values.append(bitcast[DType.uint64](words[unsafe_offset=at + c]))
            one.append(MemberLabels(dtype, values^))
        else:
            raise Error(bad)
        at += classes + length
        taken.append(one^)
    if len(taken) != members or (len(taken[0]) == 0 and (slot[].kind == META_OVO or slot[].kind == META_SELF_TRAINING)):
        raise Error(bad)  # (these two write the block only when they have a list for it)
    slot[].fitted_labels = taken^
    slot[].fitted_counts = counts^


# ---- CalibratedClassifierCV over a FrozenEstimator


def _cal_frozen_run(slot: _SlotPtr, mut run: MemberSetRun, plan: CalFitPlan, mut res: CalFitOut, used: Int) raises:
    """`calibrated_fit_run` for a frozen base (scikit-learn 1.9.1: a fold's fit of a FrozenEstimator changes nothing):
    no unit is fitted; every fold's scores are the adopted estimator's own over the fold's test rows and the calibrators
    those of the RUN's one body (`calibrated_fit_scores_run`). The units the fit keeps (each fold's pair, or with
    ensemble=False the one pair, which every fold's scores then borrow) are copies of the adopted estimator, made first
    and asked for the scores, so the adopted one, which another state may read, is never called."""
    if plan.ensemble:
        for f in range(used):  # small-loop(the cv folds: one kept pair each)
            run.states[f] = _prefit_copy(slot, f, 0)
        calibrated_fit_scores_run(slot[].glue, run, plan, res)
        return
    run.states[used] = _prefit_copy(slot, used, 0)
    for f in range(used):  # small-loop(the cv folds: the one pair borrowed)
        run.states[f] = run.states[used]
    try:
        calibrated_fit_scores_run(slot[].glue, run, plan, res)
    finally:
        for f in range(used):  # small-loop(the cv folds: given back, freed once, as the pair)
            run.states[f] = 0


# ---- FrozenEstimator


def _fit_frozen(slot: _SlotPtr, call: _CallPtr) raises:
    """FrozenEstimator.fit: `check_is_fitted(self.estimator)`, then nothing (the frozen state is the estimator's fitted
    copy the construction adopted: core/member_state_ops.mojo `member_state_new_named`; a nested one's, its plan store
    entry's: `_given_new`). A frozen classifier fitted inside another meta-estimator answers its own classes in the
    places of that fit's (lane w931a), so another number of them is refused, unless this fit's admission compared the two
    and reads or places its classes one by one (NEW word 2: `meta_plan_frozen_write`, lane w971). A caller's own fit of a
    fitted one never comes here (lane w937: core/member_state_ops.mojo `_state_fit`, which reads neither X nor y). A
    Pipeline and a search hand this classifier's own classes down (lanes w931a, w937a: ensemble/meta_admit_pipeline.mojo
    `_pipe_frozen_renew`, model_selection/meta_admit_search.mojo `_frozen_labels`). The refusal is what is left: a fit on
    class codes, whose labels nobody knows, and a fold that lacks a class."""
    if _refused_first(slot):
        raise Error(slot[].refusal.copy())
    if not slot[].fitted or len(slot[].states) != 1 or slot[].states[0] == 0:
        raise Error(_unfitted_words(META_ADOPTS_CALIBRATED, String("")))
    if call[].classes > 0 and slot[].classes > 0 and call[].classes != slot[].classes and not slot[].flag:
        raise Error("ValueError: mojolearn: a FrozenEstimator's classifier was fitted on " + String(slot[].classes)
                    + " classes and this fit's y holds " + String(call[].classes))


def _forward_unit(slot: _SlotPtr, call: _CallPtr, operation: Int) raises:
    """A more kind's call its estimator_ answers (scikit-learn's delegation): SelfTraining's, the threshold
    classifiers' predict_proba and decision_function, every call of a FrozenEstimator; refused in scikit-learn's
    AttributeError words when the estimator has no such method. Its own call-stage option words ride on it."""
    var name = _name(slot[].kind)
    var need = 0
    var method = String("")
    if operation == MEMBER_OP_PREDICT:
        need = MEMBER_CAN_PREDICT
        method = String("predict")
    elif operation == MEMBER_OP_PREDICT_PROBA:
        need = MEMBER_CAN_PREDICT_PROBA
        method = String("predict_proba")
    elif operation == MEMBER_OP_DECISION:
        need = MEMBER_CAN_DECISION
        method = String("decision_function")
    elif operation == MEMBER_OP_SCORE:
        need = MEMBER_CAN_SCORE
        method = String("score")
    elif operation == MEMBER_OP_TRANSFORM:
        need = MEMBER_CAN_TRANSFORM
        method = String("transform")
    elif operation == MEMBER_OP_INVERSE_TRANSFORM:
        need = MEMBER_CAN_INVERSE_TRANSFORM
        method = String("inverse_transform")
    elif operation == MEMBER_OP_SCORE_SAMPLES:
        need = MEMBER_CAN_SCORE_SAMPLES
        method = String("score_samples")
    if need == 0:
        member_unsupported(name, operation)
    if len(slot[].base_masks) == 0 or (slot[].base_masks[0] & need) == 0:
        raise Error("AttributeError: This '" + name + "' has no attribute '" + method + "'")
    var plan = slot[].plans[0].copy()
    var inner = member_call_of(plan, slot[].states[0])
    inner.x = _handed_x(call)
    inner.y = call[].y
    inner.weights = call[].weights
    inner.dst = call[].dst
    inner.flags = call[].flags & ~MEMBER_FAMILY_QUERY  # (no query of this META is its estimator's)
    member_call_options(plan, inner)
    _ = member_call(plan.member, operation, inner)
    call[].value = inner.value
    call[].out_cols = inner.out_cols


def _call_more(slot: _SlotPtr, call: _CallPtr, operation: Int) raises:
    """Every call of a fitted more kind but FIT, EXPORT and IMPORT (refused in the ABI's words where scikit-learn's
    class has no such method). X is read whole (a row index was gathered at the entry)."""
    _fitted(slot)
    var kind = slot[].kind
    var name = _name(kind)
    if call[].row_index.rows > 0 or call[].column_index.rows > 0:
        raise Error("TypeError: a " + name + " member reads whole host views (no row or column index)")
    if kind == META_FROZEN:
        _forward_unit(slot, call, operation)
        return
    if not call[].x.dense_host(MEMBER_F32):
        raise Error("TypeError: a " + name + " member reads X as a dense host float32 view")
    if kind == META_OVO:
        _call_ovo(slot, call, operation)
    elif kind == META_ECOC:
        if operation != MEMBER_OP_PREDICT:
            member_unsupported(name, operation)
        _predict_ecoc(slot, call)
    elif kind == META_CHAIN_CLASSIFIER or kind == META_CHAIN_REGRESSOR:
        _call_chain(slot, call, operation)
    elif kind == META_SELF_TRAINING:
        if operation == MEMBER_OP_PREDICT:
            var rows = _rows(slot, call, name)
            _codes_dst(call, rows.n, name)
            _codes_into(slot, 0, slot[].states[0], rows, call[].dst.data)
        elif operation == MEMBER_OP_PREDICT_PROBA or operation == MEMBER_OP_DECISION:
            _forward_unit(slot, call, operation)
        else:
            member_unsupported(name, operation)
    else:
        if operation == MEMBER_OP_PREDICT:
            _predict_threshold(slot, call)
        elif operation == MEMBER_OP_PREDICT_PROBA or operation == MEMBER_OP_DECISION:
            _forward_unit(slot, call, operation)
        else:
            member_unsupported(name, operation)


def _outputs_more(call: _CallPtr, kind: Int, plan: MemberPlan, state: Int, fitted: Bool, classes: Int,
                  more: List[Float64]) raises:
    """OUTPUTS of a more kind: predict one int32 code column (a chain: float64 rows x outputs; a FrozenEstimator: its
    estimator's); OneVsOne's decision_function k float64 columns (one for two classes); a chain's predict_proba and
    decision_function one float64 column per output; the forwarded calls (SelfTraining's and the threshold
    classifiers' predict_proba and decision_function, every FrozenEstimator call) the estimator's own width and dtype:
    its fitted unit's when there is one (`state`), else its plan's with the class count."""
    var asked = call[].flags
    var name = _name(kind)
    var forwarded = kind == META_FROZEN or (
        (kind == META_SELF_TRAINING or kind == META_FIXED_THRESHOLD or kind == META_TUNED_THRESHOLD)
        and (asked == MEMBER_OP_PREDICT_PROBA or asked == MEMBER_OP_DECISION))
    if forwarded:
        if state != 0:
            var inner = member_call_of(plan, state)
            call[].out_cols = member_outputs_of(plan, inner, asked)
            call[].out_dtype = inner.out_dtype
        else:
            var base = plan.copy()
            base.classes = classes
            call[].out_cols = member_outputs(base, asked, max(call[].x.cols, 1), max(call[].y.cols, 1))
            call[].out_dtype = member_output_dtype(base, asked, max(call[].x.cols, 1), max(call[].y.cols, 1),
                                                   MEMBER_DTYPE_UNSAID)
        call[].classes = classes
        return
    if kind == META_CHAIN_CLASSIFIER or kind == META_CHAIN_REGRESSOR:
        if asked != MEMBER_OP_PREDICT and not (kind == META_CHAIN_CLASSIFIER and (asked == MEMBER_OP_PREDICT_PROBA
                                                                                  or asked == MEMBER_OP_DECISION)):
            member_unsupported(name, asked)
        call[].out_cols = Int(more[0]) if (fitted and len(more) > 0) else max(call[].y.cols, 1)
        call[].out_dtype = MEMBER_F64
        call[].classes = 0
        return
    if asked == MEMBER_OP_PREDICT:
        call[].out_cols = 1
        call[].out_dtype = MEMBER_I32
    elif asked == MEMBER_OP_DECISION and kind == META_OVO:
        call[].out_cols = 1 if classes == 2 else classes
        call[].out_dtype = MEMBER_F64
    else:
        member_unsupported(name, asked)
    call[].classes = classes


def _export_transduction(slot: _SlotPtr, call: _CallPtr, n: Int) raises:
    """transduction_ of a SelfTrainingClassifier over a frozen classifier of other classes than y's (lane w971a): the
    labels themselves, since classes_ names that classifier's alone (core/member_schema_run.mojo
    SCHEMA_ATTR_CODES_AS_LABELS): int64 words, `out_dtype` their type, or TEXT; -1 for a row still unlabelled. Once per
    read of the attribute, over the kept rows, as the core names any other fit's codes."""
    ref table = slot[].fitted_labels[0][0]
    for r in range(n):  # native data loop (SAFE INPUT: a file's codes)
        if Int(slot[].more_codes[r]) >= table.count():
            raise Error("ValueError: mojolearn: a SelfTrainingClassifier member's transduction names a class it has not; "
                        + "the state is damaged")
    if table.is_text():
        slot[].more_bytes = List[UInt8]()
        for r in range(n):  # native data loop (one label a row)
            var c = Int(slot[].more_codes[r])
            if c < 0:
                slot[].more_bytes.append(UInt8(45))  # "-1"
                slot[].more_bytes.append(UInt8(49))
                slot[].more_bytes.append(UInt8(0))
            else:
                slot[].more_bytes.extend(table.text_item(c))
        call[].dst = MemberMatrix(Int(slot[].more_bytes.unsafe_ptr()), 1, len(slot[].more_bytes), SCHEMA_DTYPE_TEXT)
        return
    var unlabelled = Int64(-1) if table.dtype == MEMBER_I64 else bitcast[DType.int64](Float64(-1.0))
    slot[].more_view = List[Int64](length=max(n, 1), fill=Int64(0))
    if n > 0:  # each code's label out of the table of them, one step on this column (lane w973)
        var words: List[Int64] = [unlabelled]
        for c in range(table.count()):  # small-loop(the classes of both)
            words.append(bitcast[DType.int64](table.words[c]))
        _ = msel_place_w64(_rows_entry(), Int(words.unsafe_ptr()), len(words), Int(slot[].more_codes.unsafe_ptr()), n,
                           Int(slot[].more_view.unsafe_ptr()))
        _ = len(words)
    call[].dst = MemberMatrix(Int(slot[].more_view.unsafe_ptr()), 1, n, MEMBER_I64)
    call[].out_dtype = table.dtype


def _export_more(slot: _SlotPtr, call: _CallPtr, block: Int) raises:
    """EXPORT of a more kind's blocks: its fitted words (META_BLOCK_MORE), SelfTraining's codes or the rows of a
    OneVsOne's pairs over a precomputed matrix (the restore walk),
    and, by name only, the attribute views (META_BLOCK_CODE_BOOK .. META_BLOCK_CHAIN_METHOD; built once per read)."""
    var kind = slot[].kind
    var name = _name(kind)
    if block == META_BLOCK_MORE:
        var count = len(slot[].more_words)
        call[].dst = MemberMatrix(Int(slot[].more_words.unsafe_ptr()), 1 if count > 0 else 0, count, MEMBER_F64)
        return
    if block == META_BLOCK_MORE_CODES and (kind == META_SELF_TRAINING or kind == META_OVO):
        var count = len(slot[].more_codes)
        call[].dst = MemberMatrix(Int(slot[].more_codes.unsafe_ptr()), 1 if count > 0 else 0, count, MEMBER_I32)
        return
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        raise Error("member ABI: a meta member has no fitted-state block " + String(block))
    var words_at = Int(slot[].more_words.unsafe_ptr())
    if block == META_BLOCK_CODE_BOOK and kind == META_ECOC:
        var k = Int(slot[].more_words[0])
        var m = Int(slot[].more_words[1])
        call[].dst = MemberMatrix(words_at + 2 * size_of[Float64](), k, m, MEMBER_F64)
        return
    if block == META_BLOCK_ORDER and (kind == META_CHAIN_CLASSIFIER or kind == META_CHAIN_REGRESSOR):
        var t = Int(slot[].more_words[0])
        slot[].more_view = List[Int64](capacity=t)
        for j in range(t):  # small-loop(the order)
            slot[].more_view.append(Int64(Int(slot[].more_words[1 + j])))
        call[].dst = MemberMatrix(Int(slot[].more_view.unsafe_ptr()), 1, t, MEMBER_I64)
        return
    if block == META_BLOCK_CHAIN_METHOD and kind == META_CHAIN_CLASSIFIER:
        slot[].more_text = [Int32(Int(slot[].words[CHAIN_METHOD]))]
        call[].dst = MemberMatrix(Int(slot[].more_text.unsafe_ptr()), 1, 1, MEMBER_I32)
        return
    if kind == META_SELF_TRAINING:
        var n = len(slot[].more_codes) // 2
        if block == META_BLOCK_TRANSDUCTION:
            if len(slot[].fitted_labels) > 0:
                _export_transduction(slot, call, n)
                return
            call[].dst = MemberMatrix(Int(slot[].more_codes.unsafe_ptr()), 1, n, MEMBER_I32)
            return
        if block == META_BLOCK_LABELED_ITER:
            slot[].more_view = List[Int64](length=max(n, 1), fill=Int64(0))
            if n > 0:
                member_convert(Int(slot[].more_codes.unsafe_ptr()) + 4 * n, MEMBER_I32, 1,
                               Int(slot[].more_view.unsafe_ptr()), MEMBER_I64, n, 1, False)
            call[].dst = MemberMatrix(Int(slot[].more_view.unsafe_ptr()), 1, n, MEMBER_I64)
            return
        if block == META_BLOCK_N_ITER:
            slot[].more_view = [Int64(Int(slot[].more_words[0]))]
            call[].dst = MemberMatrix(Int(slot[].more_view.unsafe_ptr()), 1, 1, MEMBER_I64)
            return
        if block == META_BLOCK_TERMINATION:
            slot[].more_text = [Int32(Int(slot[].more_words[1]))]
            call[].dst = MemberMatrix(Int(slot[].more_text.unsafe_ptr()), 1, 1, MEMBER_I32)
            return
    if kind == META_TUNED_THRESHOLD and (block == META_BLOCK_BEST_THRESHOLD or block == META_BLOCK_BEST_SCORE):
        call[].dst = MemberMatrix(words_at + (0 if block == META_BLOCK_BEST_THRESHOLD else 1) * size_of[Float64](), 1, 1,
                                  MEMBER_F64)
        return
    raise Error("member ABI: a " + name + " member has no fitted-state block " + String(block))


def _import_more_done(slot: _SlotPtr, call: _CallPtr) raises:
    """MEMBER_IMPORT_DONE of a more kind: its fitted words checked against its units (a pair per class pair, a unit per
    varying code column, a member per output, one estimator_), each unit's class count set from them (a pair or a code
    column 2, a chain member its output's, estimator_ the class count), the units' outputs asked, the state fitted."""
    var kind = slot[].kind
    var name = _name(kind)
    var classes = call[].classes
    var units = len(slot[].states)
    var more = slot[].more_words.copy()
    if kind == META_FROZEN:
        slot[].classes = classes if (len(slot[].base_masks) > 0
                                     and (slot[].base_masks[0] & MEMBER_CAN_CLASSIFIER) != 0) else 0
    elif kind == META_CHAIN_CLASSIFIER or kind == META_CHAIN_REGRESSOR:
        slot[].classes = 0
    else:
        slot[].classes = classes
    if kind == META_OVO and (classes < 2 or units != ovo_pairs(classes)):
        raise Error("member ABI: a " + name + " member import needs one member per class pair")
    if kind == META_OVO and (slot[].words[OVO_PAIRWISE] != 0.0 or len(slot[].more_codes) > 0):
        # lane w983: every pair's training rows, the columns its estimator reads: a file's words, so each is checked
        var ok = (slot[].words[OVO_PAIRWISE] != 0.0 and len(more) == units + 1 and more[0] == 0.0
                  and more[units] == Float64(len(slot[].more_codes)))
        for p in range(units if ok else 0):  # small-loop(the pairs)
            ok = ok and more[p] < more[p + 1]
        for r in range(len(slot[].more_codes) if ok else 0):  # driver-loop: over the pairs' kept rows (once per restore)
            ok = ok and Int(slot[].more_codes[r]) >= 0 and Int(slot[].more_codes[r]) < slot[].features
        if not ok:
            raise Error("member ABI: a " + name + " member import over a precomputed matrix needs each pair's rows")
    if kind == META_ECOC:
        # (lane w696c: both extents bounded by the words given before their product is taken: a file's k x m that wraps
        # to a short list's length was read past its end)
        var ok = (len(more) >= 2 and Int(more[0]) == classes and classes >= 1 and classes <= len(more)
                  and Int(more[1]) >= 1 and Int(more[1]) <= len(more))
        if ok:
            var k = Int(more[0])
            var m = Int(more[1])
            ok = len(more) == 2 + k * m + m
            var fitted_units = 0
            for c in range(m if ok else 0):  # small-loop(the code columns)
                var u = Int(more[2 + k * m + c])
                if u >= units or u < -1:
                    ok = False
                if u >= 0:
                    fitted_units += 1
            ok = ok and fitted_units == units
        if not ok:
            raise Error("member ABI: a " + name + " member import needs its code book and one member per varying "
                        + "column")
    if kind == META_CHAIN_CLASSIFIER or kind == META_CHAIN_REGRESSOR:
        var t = Int(more[0]) if len(more) > 0 else -1
        var order = List[Int]()
        for j in range(t if t > 0 and len(more) > t else 0):  # small-loop(the order)
            order.append(Int(more[1 + j]))
        var ok = t == units and chain_order_valid(order, t)
        if ok and kind == META_CHAIN_CLASSIFIER:
            var total = 0
            for o in range(t):  # small-loop(the outputs' class counts)
                var held = Int(more[1 + t + o]) if len(more) > 1 + t + o else 0
                ok = ok and held >= 1 and held <= len(more)  # (lane w696c: a count below 1 moved the later labels)
                total += held if ok else 0
            ok = ok and len(more) == 1 + 2 * t + total
        if not ok:
            raise Error("member ABI: a " + name + " member import needs its order and one member per output")
    if (kind == META_SELF_TRAINING or kind == META_FIXED_THRESHOLD or kind == META_TUNED_THRESHOLD
            or kind == META_FROZEN) and units != 1:
        raise Error("member ABI: a " + name + " member import needs its one estimator")
    if (kind == META_SELF_TRAINING and (len(more) != 2 or len(slot[].more_codes) % 2 != 0)) or (
            kind == META_FIXED_THRESHOLD and len(more) != 2) or (kind == META_TUNED_THRESHOLD and len(more) < 3):
        raise Error("member ABI: a " + name + " member import needs its fitted words")
    if (kind == META_FIXED_THRESHOLD and (classes > 2 or not (more[0] >= 0.0 and more[0] <= 1.0 and more[1] >= -2.0
                                                              and more[1] <= 1.0))) or (
            kind == META_TUNED_THRESHOLD and (classes != 2 or not (more[2] >= 0.0 and more[2] <= Float64(len(more)))
                                              or len(more) != 3 + 2 * Int(more[2]))):
        # lane w696c: a threshold classifier's predict WRITES its two class codes, which are decoded with no test a row,
        # and cv_results_ reads as many thresholds and scores as the third word says
        raise Error("member ABI: a " + name + " member's fitted words are malformed")
    for u in range(units):  # driver-loop: over the units (their class count)
        var c = slot[].classes
        if kind == META_OVO or kind == META_ECOC:
            c = 2
        elif kind == META_CHAIN_CLASSIFIER:
            var t = Int(more[0])
            c = Int(more[1 + t + Int(more[1 + u])])
        elif kind == META_CHAIN_REGRESSOR:
            c = 0
        slot[].plans[u].classes = c
    if slot[].adopts == META_ADOPTS_TUNED:
        _prefit_from_fit(slot)  # lane w696c, w931: a loaded cv='prefit' state keeps its estimator_ as the adopted one
    _nested_outputs(slot)
    slot[].fitted = True


def meta_state_more_words(state: Int) raises -> List[Float64]:
    """A fitted more kind's fitted words (a ClassifierChain's labels for classes_, a TunedThresholdClassifierCV's
    cv_results_: ensemble/meta_admit_result.mojo). Once per attribute read."""
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    _fitted(slot)
    return slot[].more_words.copy()


def meta_state_more_fit(state: Int, var words: List[Float64], var label_words: List[String]) raises:
    """THE FIT-TIME ADMISSION of a threshold classifier (ensemble/meta_admit_more.mojo `meta_more_renew`), before its
    fit: [pos_label's class code, the class code of label 1] (-2: not a class) and the labels' reprs."""
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    slot[].more_fit = words^
    slot[].more_label_words = label_words^


def _gather_wanted(slot: _SlotPtr, call: _CallPtr) -> Bool:
    """THE GATHERED ROWS (lane vdf-meta2): a call with a host row index to a kind that hands none on
    (`_indexed_kind`), or an index type the indexed predict does not read (int64 rows: VoteRows reads
    int32), over a dense host float32 X and no column index."""
    if not _index_given(call) or call[].column_index.rows > 0 or not _index_ok(call[].row_index):
        return False
    if not call[].x.dense_host(MEMBER_F32):
        return False
    return not _indexed_kind(slot[].kind)


def _cal_fold_codes(call: _CallPtr, n: Int) -> Int:
    """THE FOLD'S OWN CODES of a CalibratedClassifierCV FIT reading its row index in place (audit A7,
    wave 5; family-local meaning of `call.y_given`, which a classifier kind's fit reads for nothing else,
    `_fit_run`): the caller's int32 class codes of the fit's `n` indexed rows, in index order (the
    public door's labels: the codes its old RUN read), host, one column. Their address, else 0 (gather
    them from y)."""
    var g = call[].y_given
    if (g.given() and g.home == MEMBER_HOME_HOST and g.dtype == MEMBER_I32 and g.rows == n and g.cols == 1
            and g.stride == g.cols and g.offset == 0):
        return g.data
    return 0


def _cal_reads_index(slot: _SlotPtr, call: _CallPtr) -> Bool:
    """THE FOLD IN PLACE of a CalibratedClassifierCV FIT (lane typed-core-L7, wave 4j; the public door's two
    indexes, `_fit_cal`): an int32 host row index is read in place (no gather); an int64 one is gathered by
    `_fit` as before. Fit only: its predict gathers a row index as every unit kind's does."""
    return (slot[].kind == META_CALIBRATED and _index_given(call) and call[].row_index.dtype == MEMBER_I32
            and _index_ok(call[].row_index))


#: THE NESTED FINITE PROOF's error text `META_NONFINITE` and its reader `meta_nonfinite_member` live in
#: core/admitted_refusals.mojo (lane w4-core-owed: the C door maps it there, core/member_host_door.mojo).


def _nested_tester_masks(slot: _SlotPtr) -> List[Int]:
    """The kind-exact masks of the nested members that read the caller's X at fit, in member order: the
    voting members, a stack's base members (not its final, which reads the meta features), a unit kind's
    one base (every unit is a clone of it). Empty for the kinds whose fit proves X its own way (search,
    RFE, AdaBoost)."""
    var out = List[Int]()
    var kind = slot[].kind
    if _search_kind(kind) or _rfe_kind(kind) or _ada_kind(kind):
        return out^
    if _pipe_kind(kind):
        # THE PIPELINE KIND (lane w25-pipeline): only its first fitted step reads the caller's X (index 0 of the scan's
        # words names it: its plan index is 0)
        if slot[].pipe_nodes.chain.last() >= 0:
            out.append(slot[].pipe_nodes.chain.steps[0].mask)
        return out^
    if kind == META_TTR:
        # a TransformedTargetRegressor's regressor (plan 0) reads X; its transformer reads y
        if len(slot[].masks) > 0:
            out.append(slot[].masks[0])
        return out^
    if _unit_kind(kind):
        if len(slot[].base_masks) > 0:
            out.append(slot[].base_masks[0])
        return out^
    var count = len(slot[].stack_kinds) if _stack_kind_code(kind) else len(slot[].masks)
    for u in range(min(count, len(slot[].masks))):  # driver-loop: over the nested members (one mask copy each)
        out.append(slot[].masks[u])
    return out^


def _prove_nested_finite(slot: _SlotPtr, call: _CallPtr) raises:
    """THE NESTED FINITE PROOF (lane typed-core-L7, wave 4h; the public meta door's rule,
    bindings/trees_public_meta_door.mojo `_fit_units_drawn`, moved here): the first nested member whose
    kind does not test its own rows (no MEMBER_CAN_TEST_ROWS) has X (under MEMBER_X_UNTESTED), then a
    float y (under MEMBER_Y_UNTESTED), proved by ONE host scan each (SIMD tasks across the cores); a member that tests its rows
    refuses them in its own fit, so when every member tests nothing is scanned. A non-finite block raises
    `META_NONFINITE` with that member's index. Runs before any state is released or fitted.
    THE SEARCH KIND (and the CV tools' carrier search; lane w4-core-owed, parity_a refusals row 4): not every unit reads
    a non-finite row, so a search is not refused whole: X found non-finite (one host scan) gives the RUN check_array's
    words (`x_refusal`, the old door's `meta_plan_search_x_refusal` words of the C path, which hands X untested), and
    the RUN fails only the units whose train rows hold one (core/msel_search_run.mojo `MselSearchPlan.x_refusal`);
    error_score='raise' raises them. Before, the C path handed no words and the fold fits ran on the NaN rows."""
    if _search_kind(slot[].kind):
        var sx = call[].x
        if ((call[].flags & MEMBER_X_UNTESTED) != 0 and slot[].x_refusal.byte_length() == 0 and sx.dense_host(MEMBER_F32)
                and not host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=sx.data),
                                            sx.rows * sx.cols)):
            slot[].x_refusal = String("ValueError: Input X contains NaN or infinity")
        return
    var masks = _nested_tester_masks(slot)
    var first = -1
    for u in range(len(masks)):  # driver-loop: over the nested members (one mask test each)
        if (masks[u] & MEMBER_CAN_TEST_ROWS) == 0:
            first = u
            break
    if first < 0:
        return
    # Wave 4i: X only under MEMBER_X_UNTESTED, y only under MEMBER_Y_UNTESTED (a regressor whose X the
    # caller holds proved sends the y flag alone), so each block is scanned at most once per fit.
    var x = call[].x
    if (call[].flags & MEMBER_X_UNTESTED) != 0 and x.dense_host(MEMBER_F32) and not host_all_finite_f32(
            MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=x.data), x.rows * x.cols):
        raise Error(String(META_NONFINITE) + String(first) + " X")
    var y = call[].y
    if (call[].flags & MEMBER_Y_COLUMNS) != 0:
        # THE COLUMN TABLE (lane 7 wave 5): each output's column, in output order, as the public door's set
        # proved each distinct target a non-testing member read (one scan per column).
        if (call[].flags & MEMBER_Y_UNTESTED) != 0 and y.dense_host(MEMBER_F32):
            var columns = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=y.data)
            for j in range(y.cols):  # driver-loop: over the outputs (one scan per column)
                if not host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=columns[unsafe_offset=j]),
                                           y.rows):
                    raise Error(String(META_NONFINITE) + String(first) + " y")
        return
    if (call[].flags & MEMBER_Y_UNTESTED) != 0 and y.dense_host(MEMBER_F32) and not host_all_finite_f32(
            MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=y.data), y.rows * y.cols):
        raise Error(String(META_NONFINITE) + String(first) + " y")


def _fit(slot: _SlotPtr, call: _CallPtr) raises:
    """FIT. THE INDEXED ROWS (lane vdf-meta2): the family union carries MEMBER_CAN_ROW_INDEX, so a member
    set hands a drawn meta member its row index instead of gathering for it; an indexed kind hands it on
    (`_fit_vote`, `_fit_ovr`, `_fit_multi`), every other kind fits on the rows gathered here once.
    MEMBER_X_UNTESTED (wave 4h): THE NESTED FINITE PROOF first, over the caller's whole X, as the public
    door proved the whole block its drawn members read. THE ONE-PROGRAM RIDGE (lane 7 wave 5,
    `META_MULTI_RIDGE_FIT`) is its own route: no nested unit is fitted (the door's ridge route proved
    nothing either)."""
    if slot[].adopts != META_ADOPTS_NONE:  # (lane w931a: in the place of the FrozenEstimator compare)
        if slot[].adopts == META_ADOPTS_FROZEN:
            _fit_frozen(slot, call)  # lane w550-a7: FrozenEstimator.fit changes nothing (no state is released or fitted)
        elif slot[].adopts == META_ADOPTS_TUNED:
            _fit_begun[False](slot, call)  # (`_fit_tuned` reads its cv word, as for every cv)
        else:
            _fit_begun[True](slot, call)
        return
    _fit_begun[False](slot, call)


def _fit_begun[adopted: Bool](slot: _SlotPtr, call: _CallPtr) raises:
    """`_fit` of a state that fits something. `adopted` (lane w931a; a Stacking(cv='prefit'), a SelectFromModel(prefit=
    True), a CalibratedClassifierCV over a FrozenEstimator): known when this compiles, so its checks and its drivers
    (`_prefit_check`, `_fit_run`) are in no statement of any other fit."""
    if call[].labels_told.rows > 0:
        # (lane w708c) the label words of this fit's own labels (core/member_label_one.mojo), said by the C door for its
        # caller's fit; a fit another meta-estimator makes carries none (its plans were marked by it)
        if _hands_labels(slot[].kind):
            _label_one_down(slot, member_label_words_read(call[].labels_told))
        call[].labels_told = MemberMatrix()
    _kept_take(slot, call)
    _seed_fit_begin(slot, call)
    try:
        if _bag_asks_warm(slot):
            _fit_bag_warm(slot, call)  # lane w1001: a fitted Bagging with warm_start=True
        else:
            _fit_routes[adopted](slot, call)
    except error:
        slot[].seed_source = SeedSource()  # (this fit's source only: the next fit is told its own)
        slot[].step_weights = MetaStepWeights()  # (and its row weights)
        slot[].unscored = False
        raise error^
    slot[].seed_source = SeedSource()
    slot[].step_weights = MetaStepWeights()
    slot[].unscored = False


def _hands_labels(kind: Int) -> Bool:
    """The kinds that fit their nested estimators on their own y, as scikit-learn's do; the others hand codes, whose
    label 1 is the code 1 (core/member_label_one.mojo), and a MultiOutputClassifier each output's y
    (`meta_state_label_one`). A few compares, once per kind walked."""
    return (kind == META_CALIBRATED or kind == META_ADA_CLASSIFIER or kind == META_SEARCH_CLASSIFIER
            or kind == META_RFE_CLASSIFIER or kind == META_PIPE_CLASSIFIER or kind == META_UNION or kind == META_COLUMNS
            or kind == META_CHAIN_CLASSIFIER or kind == META_SELF_TRAINING or kind == META_FIXED_THRESHOLD
            or kind == META_TUNED_THRESHOLD)


def _label_one_plans(mut plans: List[MemberPlan], words: List[Float64], mut below: List[Int]) raises:
    """Write the label `words` on each of `plans` that carries them; the plan store handles of the nested
    meta-estimators that hand their y on are appended to `below`."""
    for u in range(len(plans)):  # small-loop(one meta-estimator's nested plans)
        if member_plan_label_one(plans[u]):
            member_plan_label_one_set(plans[u], words)
        elif plans[u].family == MEMBER_FAMILY_ENSEMBLE and len(plans[u].params) >= 2 and (
                _hands_labels(Int(plans[u].params[0])) or Int(plans[u].params[0]) == META_MULTI_CLASSIFIER):
            # (a nested MultiOutputClassifier's outputs share the words the C door found for all of them, or NaN)
            var handle = meta_admit_handle(plans[u])
            if handle != 0:
                below.append(handle)


def _label_one_down(slot: _SlotPtr, words: List[Float64]) raises:
    """THE LABEL WORDS of this fit's own labels to every nested linear classifier with a `scoring` fitted on them, through
    the nested meta-estimators that hand their y on (their plan store entries, which this state's entry owns). A walk of
    the nested plans, once per fit the C door makes of a kind that hands labels on; nothing per fold or unit."""
    var below = List[Int]()
    _label_one_plans(slot[].base_plans, words, below)
    _label_one_plans(slot[].plans, words, below)
    _label_one_entries(below^, words)


def _label_one_entries(var below: List[Int], words: List[Float64]) raises:
    """`_label_one_plans` on the plan store entries `below` names and on those below them, each under the store's lock."""
    var store = _PLANS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    while len(below) > 0:  # driver-loop: over the nested meta-estimators' plan entries
        var handle = below.pop()
        shared_slot_lock(lock)
        try:
            var entry = _PlanSlotPtr(unsafe_from_address=_plan_live_address(handle, store[].count))
            _label_one_plans(entry[].plans, words, below)
        finally:
            shared_slot_unlock(lock)


def meta_state_label_one(state: Int, words: List[List[Float64]]) raises:
    """A MultiOutputClassifier's fit: each output's label words (`words`, one list an output) on the plans its units
    are fitted with: one base plan an output when the outputs' words differ (THE OUTPUT PLANS, `_expand`), else the
    base plan(s) it has. Once per such fit."""
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    if len(slot[].base_plans) < 1 or len(words) < 1:
        return
    var same = True
    for j in range(1, len(words)):  # small-loop(the outputs)
        same = same and member_label_words_same(words[j], words[0])
    if same:
        var below = List[Int]()
        _label_one_plans(slot[].base_plans, words[0], below)
        _label_one_entries(below^, words[0])
        return
    if len(slot[].base_plans) == len(words):
        # one plan an output already (a class_weight dict's, a search's): each its own word
        for j in range(len(words)):  # small-loop(the outputs)
            var one = List[MemberPlan]()
            one.append(slot[].base_plans[j].copy())
            var below = List[Int]()
            _label_one_plans(one, words[j], below)
            _label_one_entries(below^, words[j])
            slot[].base_plans[j] = one[0].copy()
        return
    if not member_plan_label_one(slot[].base_plans[0]):
        # a nested meta-estimator's one plan entry serves every output: the label 1's word where all agree on it, no table
        # of their labels, refused only where a scorer below it reads what they differ in
        var below = List[Int]()
        var shared: List[Float64] = [words[0][0], nan_f64()]
        for j in range(1, len(words)):  # small-loop(the outputs)
            if words[j][0] != shared[0]:
                shared[0] = nan_f64()
        _label_one_plans(slot[].base_plans, shared, below)
        _label_one_entries(below^, shared)
        return
    var template = slot[].base_plans[0].copy()
    var mask = slot[].base_masks[0] if len(slot[].base_masks) > 0 else 0
    var plans = List[MemberPlan](capacity=len(words))
    var masks = List[Int](capacity=len(words))
    for j in range(len(words)):  # small-loop(the outputs: one plan each)
        var plan = template.copy()
        member_plan_label_one_set(plan, words[j])
        plans.append(plan^)
        masks.append(mask)
    slot[].base_plans = plans^
    slot[].base_masks = masks^


def _fit_routes[adopted: Bool](slot: _SlotPtr, call: _CallPtr) raises:
    """`_fit`'s routes (unchanged): THE ONE-PROGRAM RIDGE, THE NESTED FINITE PROOF, the gathered or the given rows."""
    if _multi_ridge_call(slot, call):
        _fit_multi_ridge(slot, call)
        return
    if (call[].flags & (MEMBER_X_UNTESTED | MEMBER_Y_UNTESTED)) != 0:
        _prove_nested_finite(slot, call)
    # (THE FOLD IN PLACE of a public Stacking fit, lane L7e wave 6: `_stack_reads_index`, read in place too.)
    if _gather_wanted(slot, call) and not _cal_reads_index(slot, call) and not _stack_reads_index(slot, call):
        _fit_gathered[adopted](slot, call)
        return
    _fit_views[adopted](slot, call)


def _seed_fit_begin(slot: _SlotPtr, call: _CallPtr):
    """THE SEED OF EVERY NESTED FIT (core/seed_fit_words.mojo THE RULE), before anything of the fit reads its option
    words: the seeds this fit was given as one fit of another (`seed_key_words`, its fit option words, taken off the
    call so no reader of the kind's own words meets them) become its source, one per stream of its list; else the
    caller's own fit (`SEED_QUERY_TOP`, asked just before) draws from the streams themselves; else its nested fits keep
    the seeds their plans were packed with. Two compares for a fit of a plan given no stream and no seed words."""
    slot[].seed_origin = List[Int]()
    if len(slot[].seed_specs) == 0 and (call[].flags & MEMBER_FIT_OPTIONS) == 0:
        return
    var top = slot[].seed_source.top
    slot[].seed_source = SeedSource()
    var keys = List[Int64]()
    if (call[].flags & MEMBER_FIT_OPTIONS) != 0:
        keys = seed_keys_given(call[].params, call[].param_count)
    if len(keys) > 0:
        call[].flags &= ~MEMBER_FIT_OPTIONS
        call[].params = 0
        call[].param_count = 0
        if len(keys) == len(slot[].seed_streams):
            slot[].seed_source.keys = keys^
        return
    slot[].seed_source.top = top and len(slot[].seed_specs) > 0


def _seeded_plans(slot: _SlotPtr) raises -> List[MemberPlan]:
    """A kind that fits each nested plan once, in plan order (a Pipeline's steps, a TransformedTargetRegressor's two):
    a copy of `plans` with each plan's seed of this fit (`_seed_unit`), in that order. The kept `plans` stay as they
    were made (their later calls read no seed)."""
    var seeded = slot[].plans.copy()
    for u in range(len(seeded)):  # small-loop(the steps: one seed set each)
        _seed_unit(slot, u, seeded[u])
    return seeded^


def _seed_unit(slot: _SlotPtr, u: Int, mut plan: MemberPlan) raises:
    """THE SEED OF THE NEXT FIT (core/seed_fit_words.mojo `seed_unit_words`) set on `plan`, this fit's copy of plan `u`
    of `plans` (after `_expand`, a unit of nested plan `seed_origin[u]`). Called where each fit is set up, in the order
    the fits would run one after another, on this fit's thread, before its member set runs. One length test for a
    plan given no stream."""
    if len(slot[].seed_specs) == 0:
        return
    var v = slot[].seed_origin[u] if u < len(slot[].seed_origin) else u
    var words = seed_unit_words(slot[].seed_specs, slot[].seed_streams, slot[].seed_source, v)
    words.apply(plan)


def _fit_gathered[adopted: Bool](slot: _SlotPtr, call: _CallPtr) raises:
    """THE GATHERED ROWS of a fit: X, y, the weights and the given y at the caller's row index, gathered once
    into the slot's words (its nested states may borrow them: they live until the next fit or FREE), the
    call pointed at them for `_fit_views` and restored after it whether it returned or raised. X's pin is
    not offered (the gathered block is not the pinned X).

    CHECK FIRST, RELEASE AFTER (lane vdf-meta3): the rows are gathered into words this call owns, the call's
    arguments are checked on them (`_fit_check`), and only then are the previous fit's states released (they
    may borrow the previous gathered words) and the new words moved into the slot (a List move keeps its heap
    block, so the views stay valid). A refused fit leaves the previous fit as it was."""
    var index = call[].row_index
    var x_view = call[].x
    var y_view = call[].y
    var w_view = call[].weights
    var g_view = call[].y_given
    var pin = call[].pin
    var gx = List[Int64]()
    var gy = List[Int64]()
    var gw = List[Int64]()
    var gg = List[Int64]()
    call[].x = _gather_view(x_view, index, gx)
    call[].y = _gather_view(y_view, index, gy)
    call[].weights = _gather_view(w_view, index, gw)
    call[].y_given = _gather_view(g_view, index, gg)
    call[].row_index = MemberMatrix()
    call[].pin = 0
    try:
        _fit_check[adopted](slot, call)
        _drop_states(slot)
        slot[].rows_x = gx^
        slot[].rows_y = gy^
        slot[].rows_w = gw^
        slot[].rows_given = gg^
        _fit_run[adopted](slot, call)
    finally:
        call[].x = x_view
        call[].y = y_view
        call[].weights = w_view
        call[].y_given = g_view
        call[].row_index = index
        call[].pin = pin


def _fit_views[adopted: Bool](slot: _SlotPtr, call: _CallPtr) raises:
    """FIT over the call's own views: the arguments checked, then the previous fit released, then the fit."""
    _fit_check[adopted](slot, call)
    _drop_states(slot)
    _fit_run[adopted](slot, call)


def _fit_check[adopted: Bool](slot: _SlotPtr, call: _CallPtr) raises:
    """FIT's argument checks, in order; nothing is released or written (lane vdf-meta3: CHECK FIRST)."""
    # THE DOOR'S REFUSAL (lane mf-refuse5, `meta_plan_refuse`): the door's words for a constructor value,
    # first, as the door's validation runs before it reads X.
    if _refused_first(slot):
        raise Error(slot[].refusal.copy())
    var name = _name(slot[].kind)
    if not call[].x.dense_host(MEMBER_F32):
        raise Error("TypeError: a " + name + " member reads X as a dense host float32 view")
    # THE INDEXED ROWS (lane vdf-meta2): an indexed kind reads a host row index (y and the weights are then
    # addressed as X: the whole base's rows); every other kind's index was gathered by `_fit`.
    if call[].column_index.rows > 0 or (_index_given(call) and not ((_indexed_kind(slot[].kind)
                                                                       and _index_ok(call[].row_index))
                                                                      or _cal_reads_index(slot, call)
                                                                      or _stack_reads_index(slot, call))):
        raise Error("TypeError: a " + name + " member reads whole host views or a host row index (no column index)")
    comptime if adopted:
        _prefit_check(slot, call)
        if slot[].adopts == META_ADOPTS_SELECT:
            return  # lane w931: SelectFromModel(prefit=True).fit reads no y and no sample weight, as scikit-learn's
    if _pipe_kind(slot[].kind):
        # THE PIPELINE KIND (lane w25-pipeline): its own y and weights rule (y optional when no step reads one)
        pipe_fit_check(slot[].masks, slot[].words, call[], slot[].kind == META_PIPE_CLASSIFIER)
        return
    if _union_kind(slot[].kind):
        union_fit_check(slot[].masks, call[], name)  # THE UNION KIND (lane w25-pipeline)
        return
    if slot[].kind == META_TTR:
        ttr_fit_check(call[], name)  # THE TRANSFORMED-TARGET KIND (lane w25-pipeline)
        return
    if _more_kind(slot[].kind):
        _more_fit_check(slot, call, name)  # THE MORE KINDS (lane w550-a7)
        return
    var y_dtype = MEMBER_I32 if _classifier_kind(slot[].kind) else MEMBER_F32
    # THE 2-D y (lane mf-search4): a multi-output kind, or a search whose
    # every candidate is one, reads rows x outputs.
    # LANE w3f5-b: a search over pure transformers (every candidate
    # transforms and none predicts: its scorers read transform(X) against
    # y, e.g. a reconstruction error with y = X) reads its 2-D y for the
    # scorers only, as scikit-learn's search hands y to the scorer.
    var two_d = _multi_kind(slot[].kind) or (_search_kind(slot[].kind)
                                              and (_all(slot[].base_masks, MEMBER_CAN_MULTI_OUTPUT)
                                                   or _transformer_search(slot[].base_masks)))
    # A SEARCH WITHOUT A TARGET (lane mf-msel5b): an unsupervised base fitted
    # with y=None hands no y (the search RUN's target-free words).
    var y_free = (_search_kind(slot[].kind) and not _classifier_kind(slot[].kind) and call[].y.rows == 0
                  and call[].y.data == 0)
    # SequentialFeatureSelector.fit(X, y=None) validates X only and hands y=None to cross_val_score (scikit-learn 1.9.1
    # _sequential.py): over an estimator that is not a classifier its candidates are fitted and scored with no y (the
    # member set's target-free units, the carrier search's y=None fit), lane w550-a2a; a classifier's carrier reads class
    # codes, so a classifier given no y keeps the words below
    var sfs_y_free = (_rfe_kind(slot[].kind) and slot[].kind != META_RFE_CLASSIFIER
                      and _rfe_mode(slot[].words) == RFE_MODE_SEQUENTIAL)
    if _rfe_kind(slot[].kind) and not call[].y.given() and not sfs_y_free:
        # scikit-learn's RFE.fit validates (X, y) with check_X_y, whatever its estimator reads (lane w4-core-owed,
        # parity_a meta2 row 3; the schema's y is optional so these words come, not the missing-argument TypeError)
        # (lane w550-a2: in the selector's own name: SelectFromModel, RFECV, SequentialFeatureSelector on this kind)
        raise Error("ValueError: " + _rfe_class(slot[].words) + " requires y to be passed, but the target y is None")
    # AN RFE OVER A TARGET-FREE ESTIMATOR (MEMBER_IGNORES_Y: NearestNeighbors, the scalers, PCA, ...): y is required
    # (above) and its rows checked (below), but nothing reads it, so any form check_X_y takes is taken: a 2-D y, labels
    # (their codes) (parity_a meta2 row 2; `_fit_rfe` hands the rounds no y). One compare per RFE fit
    var y_any = (_rfe_kind(slot[].kind) and len(slot[].base_masks) > 0
                 and (slot[].base_masks[0] & MEMBER_IGNORES_Y) != 0)
    if sfs_y_free and not call[].y.given():
        y_free = True  # SequentialFeatureSelector given y=None (above): no y to check
    if not y_free and call[].y.given() and call[].y.rows != call[].x.rows:
        # lane nf-pa: scikit-learn's check_consistent_length words before the ABI's (a RFE / search given a short y:
        # box run 0083, parity_a meta row 6); one compare per fit
        raise Error("ValueError: Found input variables with inconsistent numbers of samples: [" + String(call[].x.rows)
                    + ", " + String(call[].y.rows) + "]")
    if not y_free and not y_any and (not call[].y.dense_host(y_dtype) or call[].y.rows != call[].x.rows
            or (call[].y.cols != 1 and not two_d) or call[].y.cols < 1):
        raise Error("TypeError: a " + name + " member reads y as one dense host column of "
                    + (String("int32 class codes") if y_dtype == MEMBER_I32 else String("float32 targets")))
    if call[].weights.given() and (not call[].weights.dense_host(MEMBER_F32) or call[].weights.rows != call[].x.rows):
        raise Error("TypeError: a " + name + " member reads the sample weights as one dense host float32 column")
    if _classifier_kind(slot[].kind) and call[].classes < 1 and call[].class_counts == 0:
        raise Error("member ABI: a " + name + " member needs its class count at fit")
    # (a search hands its own to its candidates' fits and to its scorers, `MselSearchPlan.weights`: lane w1001)
    if call[].weights.given() and (slot[].kind == META_OVR or slot[].kind == META_CALIBRATED):
        raise Error("TypeError: a " + name + " member's fit takes no sample weights")
    if _rfe_kind(slot[].kind):
        _rfe_check(slot, call)


def _rfe_check(slot: _SlotPtr, call: _CallPtr) raises:
    """THE RFE KIND's fit refusals in the Python door's order (bindings/prep_select_native_door.mojo
    `_rfe_rounds` :651-656, `_rfe_member` :240-300; audit-p3-e1d SHARED NEED 7f, applied by lane p3-e0b): int() of
    n_features_to_select / step (the C admission's kept words), step's count over X's columns, the estimator's
    admission (kept words), then sample weights the estimator does not read. CHECK FIRST: nothing released or
    written. Once per fit. A plan the Python admission mints keeps no door words: only step's check moved here from
    `_fit_rfe` (same words, raised before `_drop_states` instead of after it)."""
    if slot[].rfe_door_at == META_RFE_DOOR_COUNTS:
        raise Error(slot[].rfe_door.copy())
    _ = rfe_step_count(call[].x.cols, slot[].words[META_RFE_STEP_FRACTION] != 0.0,
                       slot[].words[META_RFE_STEP_VALUE], Int(slot[].words[META_RFE_STEP_COUNT]))
    if slot[].rfe_door_at == META_RFE_DOOR_STEP:
        raise Error(slot[].rfe_door.copy())
    if (slot[].kind != META_RFE_CLASSIFIER and len(slot[].base_plans) > 0 and len(slot[].base_masks) > 0
            and call[].y.dense_host(MEMBER_F32)):
        _rfe_y_finite(slot, call)
    if call[].weights.given() and (_rfe_mask(slot) & MEMBER_CAN_SAMPLE_WEIGHT) == 0:
        if slot[].rfe_weights.byte_length() > 0:
            raise Error(slot[].rfe_weights.copy())
        raise Error("TypeError: an RFE member's estimator fits no sample weights")


comptime _RFE_GBDT_KIND_REGRESSOR_ADAPTER = 2  # GradientBoostingRegressor (core/schema/gbdt.json kind 2)


def _rfe_y_finite(slot: _SlotPtr, call: _CallPtr) raises:
    """A regressor RFE's numeric y, finite, in the old door's words per base (bindings/prep_select_native_door.mojo
    `_rfe_member` :298-338, `_rfe_unread_y` :405-414): a base that reads no target -> "Input y contains NaN." /
    "... infinity ..."; GradientBoostingRegressor -> "Input y contains NaN or infinity (GradientBoostingRegressor)."
    (:322); another GBDT kind -> "... (GradientBoosting)." (:333); a tree / forest / extra-trees base has no finite
    test (its criterion decides); any other regressor's own fit admits y (classical_check_y). ONE parallel host scan
    per fit (host_all_finite_f32), only for the bases that test; the NaN-or-infinity walk runs on the refusal only."""
    ref base = slot[].base_plans[0]
    var ignores_y = (slot[].base_masks[0] & MEMBER_IGNORES_Y) != 0
    var gbdt = base.family == MEMBER_FAMILY_GBDT
    if not ignores_y and not gbdt:
        return
    var words = call[].y.rows * call[].y.cols
    var values = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=call[].y.data)
    if host_all_finite_f32(values, words):
        return
    if gbdt:
        if base.kind == _RFE_GBDT_KIND_REGRESSOR_ADAPTER:
            raise Error("ValueError: Input y contains NaN or infinity (GradientBoostingRegressor).")
        raise Error("ValueError: Input y contains NaN or infinity (GradientBoosting).")
    for i in range(words):  # small-loop(the refusal path only: is a non-finite word a NaN)
        if values[unsafe_offset=i] != values[unsafe_offset=i]:
            raise Error("ValueError: Input y contains NaN.")
    raise Error("ValueError: Input y contains infinity or a value too large for dtype('float64').")


def _fit_run[adopted: Bool](slot: _SlotPtr, call: _CallPtr) raises:
    """FIT after `_fit_check` passed and the previous fit's states were released."""
    slot[].features = call[].x.cols
    # THE GIVEN y (lane mf-tail5): a regressor's, for this fit only.
    slot[].fit_y = call[].y.data
    slot[].fit_given = 0
    slot[].fit_given_dtype = MEMBER_F32
    var g = call[].y_given
    if (not _classifier_kind(slot[].kind) and g.given() and g.home == MEMBER_HOME_HOST and g.rows == call[].y.rows
            and g.cols == call[].y.cols and g.stride == g.cols and g.offset == 0
            and (g.dtype == MEMBER_F64 or g.dtype == MEMBER_I64 or g.dtype == MEMBER_I32)):
        slot[].fit_given = g.data
        slot[].fit_given_dtype = g.dtype
    try:
        comptime if adopted:
            # lane w931: the estimators used as they were fitted
            if slot[].adopts == META_ADOPTS_BASES:
                _fit_stack_prefit(slot, call)
            elif slot[].adopts == META_ADOPTS_CALIBRATED:
                _fit_cal[True](slot, call)
            else:
                _prefit_install(slot)  # SelectFromModel(prefit=True) fits no estimator
        else:
            if _stack_kind_code(slot[].kind):
                _fit_stack(slot, call)
            elif slot[].kind == META_OVR:
                _fit_ovr(slot, call)
            elif slot[].kind == META_CALIBRATED:
                _fit_cal(slot, call)
            elif _bag_kind(slot[].kind):
                _fit_bag(slot, call)   # its own `_nested_outputs` (the out-of-bag outputs read them)
            elif _ada_kind(slot[].kind):
                _fit_ada(slot, call)
            elif _search_kind(slot[].kind):
                _fit_search(slot, call)
            elif _multi_kind(slot[].kind):
                _fit_multi(slot, call)
            elif _rfe_kind(slot[].kind):
                _fit_rfe(slot, call)
            elif _pipe_kind(slot[].kind):
                _fit_pipe(slot, call)  # lane w25-pipeline
            elif _union_kind(slot[].kind):
                if call[].x_text.rows > 0:  # lane w938a: a table with columns of texts
                    _fit_union[True](slot, call)
                else:
                    _fit_union[False](slot, call)  # lane w25-pipeline
            elif slot[].kind == META_TTR:
                _fit_ttr(slot, call)  # lane w25-pipeline
            elif _more_kind(slot[].kind):
                _fit_more(slot, call)  # lane w550-a7: THE MORE KINDS
            else:
                _fit_vote(slot, call)
        if slot[].refusal_late and slot[].refusal.byte_length() != 0 and not _rfe_kind(slot[].kind):
            # THE DOOR'S REFUSAL after the nested fits (lane mf-refuse5): the door checks it there.
            raise Error(slot[].refusal.copy())
        if not _bag_kind(slot[].kind):
            _nested_outputs(slot)
        _unit_views(slot)
        slot[].fitted = True
    except error:
        slot[].fit_y = 0
        slot[].fit_given = 0
        _drop_states(slot)
        raise error^
    slot[].fit_y = 0
    slot[].fit_given = 0  # read during the fit only (core/member_abi.mojo `MemberCall.y_given`)


# ------------------------------------------------------------------ PREDICT


def _fitted(slot: _SlotPtr) raises:
    if not slot[].fitted:
        if slot[].adopts == META_ADOPTS_SELECT and slot[].prefit_refusal.byte_length() > 0:
            raise Error(slot[].prefit_refusal.copy())  # lane w931: SelectFromModel(prefit=True)'s mask, in its words
        raise Error("NotFittedError: this " + _name(slot[].kind) + " member is not fitted yet")


def _same_cache(a: MemberPlan, b: MemberPlan) -> Bool:
    """Two nested members run on one image of one family's kind: their calls reach one scope cache
    (core/msel_search_run.mojo `_same_image`)."""
    return (a.family == b.family and a.kind == b.kind and a.route.device == b.route.device
            and a.route.mode == b.route.mode and a.route.vendor == b.route.vendor)


def _scoped(slot: _SlotPtr, v: Int) -> Bool:
    """Nested member v may keep an offered input resident (its kind's mask, else its family's union)."""
    if v < len(slot[].masks):
        return (slot[].masks[v] & MEMBER_CAN_SCOPE) != 0
    return slot[].plans[v].member.can(MEMBER_CAN_SCOPE)


def _scope_offers(slot: _SlotPtr, count: Int) -> List[UInt8]:
    """ONE TAKER PER REFERENCE (lane vdf-scope-pins; the fix vdf-meta4 asked for). The caller hands this
    member ONE reference per pin (core/member_abi.mojo THE PIN RULE). Offered to nested members of two
    images, two scope caches could each publish an entry holding it and each release it at the scope's
    close. So a token is offered only to the nested members on the image of the FIRST scoped member
    (`_same_cache`): they all reach one cache, which publishes at most one entry per buffer, so at most
    one cache ever owns the reference. Per member (the first `count` plans), 1 when offered."""
    var out = List[UInt8](length=max(count, 1), fill=UInt8(0))
    var first = -1
    for v in range(min(count, len(slot[].plans))):  # driver-loop: over the nested members (one mask test each)
        if not _scoped(slot, v):
            continue
        if first < 0:
            first = v
        if _same_cache(slot[].plans[v], slot[].plans[first]):
            out[v] = UInt8(1)
    return out^


def _one_cache(slot: _SlotPtr) -> Bool:
    """Every scoped nested member is on one image (`_scope_offers` offers every one of them)."""
    var offers = _scope_offers(slot, len(slot[].plans))
    for v in range(len(slot[].plans)):  # driver-loop: over the nested members
        if _scoped(slot, v) and offers[v] == UInt8(0):
            return False
    return True


def _rows(slot: _SlotPtr, call: _CallPtr, name: String) raises -> VoteRows:
    """The rows a predict reads. THE INDEXED ROWS (lane vdf-meta2; only an indexed kind gets here with a
    row index, `_operate`): the caller's whole base, its int32 row index, its resident scope and X's pin
    offered on every nested call (core/member_abi.mojo THE PIN RULE). A nested cache that takes the
    reference writes a nonzero byte into this call's `pin_kept` (zeroed here, before any nested call), which
    the caller's `member_pin_settle` reads; concurrent nested calls write the same byte value."""
    if not call[].x.dense_host(MEMBER_F32):
        raise Error("TypeError: a " + name + " member reads X as a dense host float32 view")
    if not _index_given(call):
        if call[].scope == MEMBER_SCOPE_NONE:
            return VoteRows(call[].x.data, call[].x.rows, call[].x.cols)
        # (2026-12-17) THE CALLER'S SCOPE ON A PREDICT BY VIEW: the caller's X, its resident scope and X's pin offered
        # on every nested call (xtrees/trees_meta_vote_run.mojo `vote_rows_point`), as the fit offers them
        # (`_offer_scope`), under the same ONE TAKER PER REFERENCE rule; was: no scope, so a member that keeps X
        # resident uploaded it again on every predict, predict_proba and score inside the caller's scope. Outside
        # every scope: the one compare above
        call[].pin_kept = 0
        var view_pin = call[].pin if _one_cache(slot) else 0
        var view_took = Int(Pointer(to=call[].pin_kept)) if view_pin != 0 else 0
        return VoteRows(call[].x.data, call[].x.rows, call[].x.cols, 0, call[].x.rows, call[].scope, view_pin,
                        view_took)
    if not call[].row_index.dense_host(MEMBER_I32):
        raise Error("TypeError: a " + name + " member reads its row index as dense host int32 row numbers")
    call[].pin_kept = 0
    # ONE TAKER PER REFERENCE (`_scope_offers`): the one reference is offered on every nested call only
    # when every scoped nested member reaches one cache; else no nested call keeps X (each puts its own).
    var pin = call[].pin if _one_cache(slot) else 0
    var took = Int(Pointer(to=call[].pin_kept)) if pin != 0 else 0
    return VoteRows(call[].x.data, call[].x.rows, call[].x.cols, call[].row_index.data, call[].row_index.rows,
                    call[].scope, pin, took)


def _rows_again(x: Int, base_rows: Int, d: Int, index: Int, n: Int, scope: Int, pin: Int, took: Int) -> VoteRows:
    """`VoteRows` rebuilt from its words inside a host task (a closure captures plain words only); rows by view keep
    their scope and pin too (`_rows`)."""
    if index == 0 and scope == MEMBER_SCOPE_NONE:
        return VoteRows(x, n, d)
    return VoteRows(x, base_rows, d, index, n, scope, pin, took)


@always_inline
def _handed_x(call: _CallPtr) -> MemberMatrix:
    """The caller's X as a delegation hands it to its estimator: the view as given, or the hand-off view of the slot
    its word names (THE DEVICE HAND-OFF, `ensemble_member_v2`)."""
    if call[].x.data >= 0:
        return call[].x
    return member_word_view(call[].x.data, call[].x.rows, call[].x.cols)


def _handed_bits(slot: _SlotPtr, call: _CallPtr) -> Int:
    """What a META state answers of a prediction's X for the models it holds: MEMBER_ROWS_TOGETHER, on every column,
    where one of them reads its rows together (lane w839: its copies of X were stacked, because the caller saw the
    wrapper's own kind), and `_slot_bits`. One compare a member, once per capability question."""
    var together = _any(slot[].masks, MEMBER_ROWS_TOGETHER) or _any(slot[].base_masks, MEMBER_ROWS_TOGETHER)
    return _slot_bits(slot, call) | (MEMBER_ROWS_TOGETHER if together else 0)


def _slot_bits(slot: _SlotPtr, call: _CallPtr) -> Int:
    """MEMBER_DEVICE_X_PREDICT of a META state (lane w833): its members on the state's own GPU route read a
    prediction's X from a hand-off slot, so it hands them the caller's slot (`member_word_view`), or a slot it makes of
    it (a bag's or RFE's columns, a chain's growing X, a stack's passthrough), and no row of X visits the host. Not for
    a union, which predicts nothing. One compare a member, once per capability question."""
    var kind = slot[].kind
    if _union_kind(kind) or not member_handoff_route(call[].route):
        return 0
    var based = _more_kind(kind) or _unit_kind(kind) or _search_kind(kind) or _rfe_kind(kind)
    var first = 0
    var last = len(slot[].base_masks) if based else len(slot[].masks)
    var bit = MEMBER_DEVICE_X_PREDICT
    if _stack_kind_code(kind):
        if not slot[].flag:
            last -= 1  # the final estimator reads the bases' outputs (with passthrough, X beside them)
    elif _rfe_kind(kind):
        last = min(last, 1)  # (a second plan is the scorer's carrier)
    elif kind == META_TTR:
        last = min(last, 1)  # the transformer reads the regressor's output
    elif _pipe_kind(kind):
        # the first fitted step reads X: at its TRANSFORM, or at the call itself when it is the only one
        var steps = slot[].pipe_nodes.chain.last()
        if steps < 0:
            return 0
        first = slot[].pipe_nodes.chain.steps[0].plan
        last = first + 1
        if steps > 0:
            bit = MEMBER_DEVICE_X_TRANSFORM
    var plans = len(slot[].base_plans) if based else len(slot[].plans)
    var masks = len(slot[].base_masks) if based else len(slot[].masks)
    if first < 0 or last <= first or last > plans or last > masks:
        return 0
    for u in range(first, last):  # driver-loop: over the members that read X (one mask and one route each)
        var mask = slot[].base_masks[u] if based else slot[].masks[u]
        var same = False
        if based:
            same = member_handoff_routes_match(call[].route, slot[].base_plans[u].route)
        else:
            same = member_handoff_routes_match(call[].route, slot[].plans[u].route)
        if (mask & bit) == 0 or not same:
            return 0
    return MEMBER_DEVICE_X_PREDICT


def _zero_dst(call: _CallPtr, count: Int):
    """The float64 accumulator the vote RUN sums into, zeroed once per call: ONE body with the public door's
    refused-round zero pass (core/ensemble_meta_run.mojo `meta_f64_zero`, lane FW-ENS wave 6; the same stores)."""
    meta_f64_zero(call[].dst.data, count)


def _predict_vote(slot: _SlotPtr, call: _CallPtr, operation: Int) raises:
    var name = _name(slot[].kind)
    var rows = _rows(slot, call, name)
    var n = rows.n
    var m = len(slot[].plans)
    var soft = slot[].flag
    var k = slot[].classes
    var members = List[VoteMember](capacity=m)
    var op = MEMBER_OP_PREDICT
    if slot[].kind == META_VOTE_CLASSIFIER and soft:
        op = MEMBER_OP_PREDICT_PROBA
    for u in range(m):  # driver-loop: over the voting members
        members.append(_member_of(slot, u, slot[].states[u], op, slot[].weights[u]))
    var refused = VOTE_ALL_ANSWERED
    if slot[].kind == META_VOTE_REGRESSOR:
        if operation != MEMBER_OP_PREDICT:
            member_unsupported(name, operation)
        if not call[].dst.dense_host(MEMBER_F64) or call[].dst.rows != n:
            raise Error("TypeError: a VotingRegressor member writes predict as one dense host float64 column")
        _zero_dst(call, n)
        refused = vote_regress_run(slot[].glue, rows, members, call[].dst.data)
    elif operation == MEMBER_OP_PREDICT:
        if not call[].dst.dense_host(MEMBER_I32) or call[].dst.rows != n:
            raise Error("TypeError: a VotingClassifier member writes predict as one dense host int32 column")
        var valued = List[List[Int32]]()
        var extra = List[Int32]()  # the labels a hard vote counts past its codes (lane w973)
        if len(slot[].fitted_labels) > 0:
            extra = _vote_extra(slot, k)
            _votes_by_value(slot, rows, k, extra, members, valued)
        var counted = k + len(extra)
        var acc = List[Float64](length=max(n * counted, 1), fill=0.0)
        refused = vote_codes_run(slot[].glue, rows, members, counted, soft, Int(acc.unsafe_ptr()), call[].dst.data)
        _ = len(acc)  # read through the RUN above
        _ = len(valued)
        if refused == VOTE_ALL_ANSWERED and len(extra) > 0 and n > 0:
            _label_codes_decoded(call[].dst.data, n, k, extra)
    elif operation == MEMBER_OP_PREDICT_PROBA and soft:
        if not call[].dst.dense_host(MEMBER_F64) or call[].dst.rows != n or call[].dst.cols != k:
            raise Error("TypeError: a VotingClassifier member writes predict_proba as dense host float64 rows")
        _zero_dst(call, n * k)
        refused = vote_soft_run(slot[].glue, rows, members, k, call[].dst.data)
    else:
        member_unsupported(name, operation)
    if refused != VOTE_ALL_ANSWERED:
        vote_member_raise(members[refused], rows)


def _slots_done(mut slots: List[MemberHandoff], name: String) raises:
    """The hand-off slots a prediction made, freed after every call that read them returned."""
    var failure = member_handoffs_free(slots)
    if failure.byte_length() > 0:
        raise Error("RuntimeError: a " + name + " member's device hand-off slot was not freed: " + failure)


def _slot_columns(slot: _SlotPtr, src: MemberMatrix, columns: List[Int32], dst: MemberMatrix, offset: Int) raises:
    """Columns `columns` of the slot `src` into the slot `dst` from its column `offset`, on the members' device."""
    member_handoff_columns(slot[].plans[0].route, src, columns, dst, offset, 1.0)


def _predict_stack(slot: _SlotPtr, call: _CallPtr, operation: Int) raises:
    """`_predict_stack_rows`, and the slots it made (a slot X beside the meta features) freed, returned or raised."""
    var slots = List[MemberHandoff]()
    try:
        _predict_stack_rows(slot, call, operation, slots)
    except error:
        _ = member_handoffs_free(slots)
        raise error^
    _slots_done(slots, _name(slot[].kind))


def _predict_stack_rows(slot: _SlotPtr, call: _CallPtr, operation: Int, mut slots: List[MemberHandoff]) raises:
    var name = _name(slot[].kind)
    var rows = _rows(slot, call, name)
    var n = rows.n
    var d = rows.d
    var bases = len(slot[].stack_kinds)
    var beside = slot[].flag and rows.x < 0  # passthrough of a slot X (lane w833): placed on the device below
    var width = slot[].total + (d if slot[].flag and not beside else 0)
    var meta = List[Float64](length=max(n * width, 1), fill=0.0)
    _stack_meta(slot, rows, Int(meta.unsafe_ptr()), width)
    var meta32 = List[Float32](length=max(n * width, 1), fill=0.0)
    # one rounding pass of the meta features, as the door's float32 admission: the core's converter over row tasks
    # (lane care-members: was a serial pass over every element per predict call); the same rounding, the same words
    member_convert(Int(meta.unsafe_ptr()), MEMBER_F64, width, Int(meta32.unsafe_ptr()), MEMBER_F32, n, width, False)
    _ = len(meta)
    var plan = slot[].plans[bases].copy()
    var final = member_call_staged(plan, slot[].states[bases])  # its call-stage option words (lane nested-meta)
    final.x = MemberMatrix(Int(meta32.unsafe_ptr()), n, width)
    if beside:
        # the meta features, then X's columns, in one slot: the words the host block holds
        slots.append(member_handoff_input(plan.route, Int(meta32.unsafe_ptr()), n, width))
        slots.append(member_handoff_new(plan.route, n, width + d))
        var whole = slots[1].view()
        _slot_columns(slot, slots[0].view(), member_identity_columns(width), whole, 0)
        _slot_columns(slot, member_word_view(rows.x, n, d), member_identity_columns(d), whole, width)
        final.x = whole
    if operation == MEMBER_OP_PREDICT and len(slot[].fitted_labels) > bases and len(slot[].fitted_labels[bases]) > 0:
        # lane w971a: a frozen final estimator of fewer classes than y: the labels it predicts are the codes of y's
        # classes (scikit-learn decodes them, StackingClassifier.predict)
        _codes_dst(call, n, name)
        var own = List[Int32](length=max(n, 1), fill=Int32(0))
        _codes_into(slot, bases, slot[].states[bases], VoteRows(final.x.data, n, final.x.cols), Int(own.unsafe_ptr()))
        var table = _label_words(slot[].fitted_labels[bases][0])
        var outside = False
        for c in range(len(table)):  # small-loop(the classifier's classes)
            outside = outside or Int(table[c]) < 0 or Int(table[c]) >= slot[].classes
        if outside:  # a label that is no code is refused where predicted: one counting step
            var counts = _class_counts(Int(own.unsafe_ptr()), n, len(table), 0, n)
            var unseen = List[Int32]()
            for c in range(len(table)):  # small-loop(the classifier's classes)
                if (Int(table[c]) < 0 or Int(table[c]) >= slot[].classes) and counts[c] > 0:
                    unseen.append(table[c])
            _unseen_refusal(unseen)
        if n > 0:
            _ = xt_gather_i32(slot[].glue, Int(table.unsafe_ptr()), Int(own.unsafe_ptr()), call[].dst.data, len(table), n)
        _ = len(own)  # read through their addresses by the gather
        _ = len(table)
        _ = len(meta32)  # read through the final member's call above
        return
    final.dst = call[].dst
    _ = member_call(plan.member, operation, final)
    _ = len(meta32)  # read through the final member's call above


def _stack_meta(slot: _SlotPtr, rows: VoteRows, meta: Int, width: Int) raises:
    """The stack's meta features over `rows` into `meta` (float64 rows.n x width, zero): each base's stacked output
    (`stack_place_run`), then passthrough's X from column `total`. ONE BODY of predict and transform (audit-p3-e1a
    SHARED NEED 3a, applied by lane p3-e0b: these steps stood inline in `_predict_stack`, unchanged)."""
    var n = rows.n
    var d = rows.d
    var k = slot[].classes
    var every = List[Int32]()
    var counts = _stack_counts(slot, k, every)
    var keep = List[List[Float32]]()
    var members = _stack_members(slot, slot[].states, 0, rows, every, keep)
    var order = List[Int32](length=max(n, 1), fill=Int32(0))
    _ = xt_iota_i32(slot[].glue, Int(order.unsafe_ptr()), n)  # the rows the scatter places, once per call
    var got = List[Int]()
    var refused = stack_place_run(slot[].glue, rows, members, slot[].stack_kinds, counts, k, k == 2, meta, n,
                                  width, Int(order.unsafe_ptr()), 0, got, 0)
    _ = len(keep)  # the label blocks are read through the RUN above
    _ = len(every)
    if refused != VOTE_ALL_ANSWERED:
        vote_member_raise(members[refused], rows)
    if slot[].flag and rows.x >= 0:  # (a slot X is placed on the device: `_predict_stack_rows`)
        _ = xt_scatter(slot[].glue, meta, rows.x, Int(order.unsafe_ptr()), n, width, n, d, slot[].total)
    _ = len(order)


def _transforms(kind: Int) -> Bool:
    """The kinds whose TRANSFORM is the META's own (`Voting*.transform`, `Stacking*.transform`)."""
    return _stack_kind_code(kind) or kind == META_VOTE_CLASSIFIER or kind == META_VOTE_REGRESSOR


def _transform_width(slot: _SlotPtr, d: Int) -> Int:
    """transform's columns: a stack's meta features (+ X's d with passthrough); a soft vote m * classes; a hard
    vote and a regressor vote m."""
    if _stack_kind_code(slot[].kind):
        return slot[].total + (d if slot[].flag else 0)
    if slot[].kind == META_VOTE_CLASSIFIER and slot[].flag:
        return len(slot[].plans) * slot[].classes
    return len(slot[].plans)


def _transform_codes[valued: Bool](slot: _SlotPtr, call: _CallPtr, rows: VoteRows, width: Int) raises:
    """A hard vote's transform: each member's class codes as a float column of the caller's dst. `valued` (known when this
    compiles, chosen once per call): some member's classes are read by value (`fitted_labels`, lane w971)."""
    var n = rows.n
    var codes = List[Int32](length=max(n, 1), fill=Int32(0))
    var block = List[Float32](length=max(n, 1), fill=0.0)
    var order = List[Int32](length=max(n, 1), fill=Int32(0))
    _ = xt_iota_i32(slot[].glue, Int(order.unsafe_ptr()), n)  # the rows the scatter places, once per call
    for u in range(len(slot[].plans)):  # driver-loop: over the voting members
        _codes_into(slot, u, slot[].states[u], rows, Int(codes.unsafe_ptr()))
        comptime if valued:
            if len(slot[].fitted_labels[u]) > 0:
                var labels = List[Int32]()
                _codes_taken(slot, _label_words(slot[].fitted_labels[u][0]), Int(codes.unsafe_ptr()), n, labels)
                swap(codes, labels)
                _ = len(labels)  # the member's own codes, read through their address by the gather
        # one member's codes as float32, the door's block of its labels: the core's converter over row tasks (lane
        # care-members: was a serial pass over the rows per member); the same words (small ints are exact)
        member_convert(Int(codes.unsafe_ptr()), MEMBER_I32, 1, Int(block.unsafe_ptr()), MEMBER_F32, n, 1, False)
        _ = xt_scatter(slot[].glue, call[].dst.data, Int(block.unsafe_ptr()), Int(order.unsafe_ptr()), n,
                       width, n, 1, u)
    _ = len(codes)
    _ = len(block)
    _ = len(order)


def _transform_meta(slot: _SlotPtr, call: _CallPtr) raises:
    """`Voting*.transform` / `Stacking*.transform` (bindings/trees_public_meta_door.mojo `_voting_transform`,
    `_stacking_transform`; audit-p3-e1a SHARED NEED 3, applied by lane p3-e0b): float64 rows into the caller's dense
    host dst. A stack: its meta features (`_stack_meta`, before the float32 rounding its final estimator reads). A
    soft vote: each member's probabilities at its class columns (`vote_transform_run`); a regressor vote: each
    member's prediction as float32 (`vote_transform_run`); a hard vote: each member's class codes as float32 (the
    door's block of its predict labels, fitted on codes). The same RUNs as predict: no new math. A soft vote with
    flatten_transform=False writes members x (rows * classes): scikit-learn's (members, rows, classes)."""
    _fitted(slot)
    var name = _name(slot[].kind)
    var rows = _rows(slot, call, name)
    var n = rows.n
    var width = _transform_width(slot, rows.d)
    var dst_rows = n
    if slot[].stacked:
        dst_rows = len(slot[].plans)
        width = n * slot[].classes
    if not call[].dst.dense_host(MEMBER_F64) or call[].dst.rows != dst_rows or call[].dst.cols != width:
        raise Error("TypeError: a " + name + " member writes transform as " + String(dst_rows)
                    + " dense host float64 rows of " + String(width) + " columns")
    _zero_dst(call, dst_rows * width)
    if _stack_kind_code(slot[].kind):
        _stack_meta(slot, rows, call[].dst.data, width)
    elif slot[].kind == META_VOTE_CLASSIFIER and not slot[].flag:
        if len(slot[].fitted_labels) > 0:
            _transform_codes[True](slot, call, rows, width)  # lane w971: a frozen classifier's labels are the codes
        else:
            _transform_codes[False](slot, call, rows, width)
    else:
        var soft = slot[].kind == META_VOTE_CLASSIFIER and slot[].flag
        var op = MEMBER_OP_PREDICT_PROBA if soft else MEMBER_OP_PREDICT
        var members = List[VoteMember](capacity=len(slot[].plans))
        for u in range(len(slot[].plans)):  # driver-loop: over the voting members
            members.append(_member_of(slot, u, slot[].states[u], op, slot[].weights[u]))
        var refused = vote_transform_run(slot[].glue, rows, members, slot[].classes, soft, width, call[].dst.data,
                                         slot[].stacked)
        if refused != VOTE_ALL_ANSWERED:
            vote_member_raise(members[refused], rows)
    call[].out_cols = width


def _codes_dst(call: _CallPtr, n: Int, name: String) raises:
    if not call[].dst.dense_host(MEMBER_I32) or call[].dst.rows != n:
        raise Error("TypeError: a " + name + " member writes predict as one dense host int32 column")


def _proba_dst(call: _CallPtr, n: Int, k: Int, name: String) raises:
    if not call[].dst.dense_host(MEMBER_F64) or call[].dst.rows != n or call[].dst.cols != k:
        raise Error("TypeError: a " + name + " member writes predict_proba as dense host float64 rows")


def _ovr_two_proba(slot: _SlotPtr, rows: VoteRows, dst: Int) raises:
    """A two-class OneVsRest's probabilities (1 - p, p) over `rows` into the float64 n x 2 words at `dst`:
    `_proba_positive` then `_trees_binary_proba`, p the one unit's code-1 probabilities (float32, as the door's admission
    rounds them). Moved unchanged out of `_predict_ovr` (lane w971a), whose predict over a unit of more classes reads them
    too."""
    var n = rows.n
    var keep = List[List[Float32]]()
    var m = _member_of(slot, 0, slot[].states[0], MEMBER_OP_PREDICT_PROBA, 1.0)
    var block = member_f32_block(m, rows, keep)
    var col = _index_of_code(List[Int32](), 1)
    if col >= m.cols:
        col = -1
    var p = List[Float32](length=max(n, 1), fill=0.0)
    if col >= 0:
        _block_column(block, n, m.cols, col, Int(p.unsafe_ptr()))
    _ = len(keep)
    _ = xt_binary_proba(slot[].glue, Int(p.unsafe_ptr()), dst, n)
    _ = len(p)


def _predict_ovr(slot: _SlotPtr, call: _CallPtr, operation: Int) raises:
    """`_ovr_codes` / `_ovr_predict_proba` (module note)."""
    var name = _name(slot[].kind)
    var rows = _rows(slot, call, name)
    var n = rows.n
    var k = slot[].classes
    var glue = slot[].glue
    if operation == MEMBER_OP_PREDICT:
        _codes_dst(call, n, name)
        if k == 2 and slot[].proba_cols[0] > 2:
            # lane w971a: a frozen classifier of three or more classes: its second is "yes" and every other "no", over 0.5
            # (`_predict_binary`), not the class it predicts. One compare per predict for any other unit
            var two = List[Float64](length=max(2 * n, 1), fill=0.0)
            _ovr_two_proba(slot, rows, Int(two.unsafe_ptr()))
            var cut: List[Float64] = [0.5]
            _ = xt_threshold_codes(glue, Int(two.unsafe_ptr()), 2, 1, Int(cut.unsafe_ptr()), 1, call[].dst.data, n, 0, 1,
                                   True)
            _ = len(two)  # read through their addresses by the glue
            _ = len(cut)
            return
        if k == 2:
            _codes_into(slot, 0, slot[].states[0], rows, call[].dst.data)
            return
    elif operation == MEMBER_OP_PREDICT_PROBA:
        _proba_dst(call, n, k, name)
    elif operation == MEMBER_OP_DECISION:
        # w520-s2 (scikit-learn's OneVsRestClassifier.decision_function: each binary unit's decision_function, one
        # column per class; with two classes the one unit's, one value per row), float64. The base's decision
        # column is the one predict reads (META_OVR_DECISION), so the scores are predict's
        if (slot[].base_masks[0] & MEMBER_CAN_DECISION) == 0:
            raise Error("AttributeError: This '" + name + "' has no attribute 'decision_function'")
        var width = 1 if k == 2 else k
        if not call[].dst.dense_host(MEMBER_F64) or call[].dst.rows != n or call[].dst.cols != width:
            raise Error("TypeError: a " + name + " member writes decision_function as dense host float64 rows")
        if k == 2:
            var keep2 = List[List[Float32]]()
            var unit = _member_of(slot, 0, slot[].states[0], MEMBER_OP_DECISION, 1.0)
            var scores = member_f32_block(unit, rows, keep2)
            member_convert(scores, MEMBER_F32, max(unit.cols, 1), call[].dst.data, MEMBER_F64, n, 1, False)
            _ = len(keep2)  # read through its address by the convert
            return
        var dec_members = List[VoteMember](capacity=k)
        var dec_at = List[Int](capacity=k)
        for u in range(k):  # driver-loop: over the units (their decision column 0)
            dec_members.append(_member_of(slot, u, slot[].states[u], MEMBER_OP_DECISION, 1.0))
            dec_at.append(0)
        var dec_refused = ovr_assemble_run(glue, rows, dec_members, dec_at, k, 0, call[].dst.data)
        if dec_refused != VOTE_ALL_ANSWERED:
            vote_member_raise(dec_members[dec_refused], rows)
        return
    else:
        member_unsupported(name, operation)
    if operation == MEMBER_OP_PREDICT_PROBA and k == 2:
        _ovr_two_proba(slot, rows, call[].dst.data)
        return
    # k > 2: each unit's decision column (the base has decision_function and
    # predict asks), else its probability column of code 1.
    var decision = operation == MEMBER_OP_PREDICT and slot[].words[META_OVR_DECISION] != 0.0
    var op = MEMBER_OP_DECISION if decision else MEMBER_OP_PREDICT_PROBA
    var members = List[VoteMember](capacity=k)
    var at = List[Int](capacity=k)
    for u in range(k):  # driver-loop: over the units
        members.append(_member_of(slot, u, slot[].states[u], op, 1.0))
        at.append(0 if decision else 1)
    if operation == MEMBER_OP_PREDICT_PROBA:
        _zero_dst(call, n * k)
    var refused = ovr_assemble_run(glue, rows, members, at, k, 2 if operation == MEMBER_OP_PREDICT else 1,
                                   call[].dst.data)
    if refused != VOTE_ALL_ANSWERED:
        vote_member_raise(members[refused], rows)


def _predict_cal(slot: _SlotPtr, call: _CallPtr, operation: Int) raises:
    """`_calibrated_fused` over the kept pairs (`calibrated_pair_words`),
    then the row argmax for predict (`_calibrated_codes`)."""
    var name = _name(slot[].kind)
    var rows = _rows(slot, call, name)
    var n = rows.n
    var k = slot[].classes
    var glue = slot[].glue
    if operation == MEMBER_OP_PREDICT:
        _codes_dst(call, n, name)
    elif operation == MEMBER_OP_PREDICT_PROBA:
        _proba_dst(call, n, k, name)
    else:
        member_unsupported(name, operation)
    var op = MEMBER_OP_DECISION if slot[].words[META_CAL_DECISION] != 0.0 else MEMBER_OP_PREDICT_PROBA
    var pairs = len(slot[].states)
    var members = List[VoteMember](capacity=pairs)
    var cal_pairs = List[CalPair](capacity=pairs)
    var cals = List[CalFit]()
    var placed = List[List[Int32]]()
    for i in range(pairs):  # driver-loop: over the (member, calibrators) pairs (their words, once per call)
        var m = _member_of(slot, i, slot[].states[i], op, 1.0)
        var cols = m.cols
        var at = 0
        var cols_at = 0
        var ks = 0
        var used = slot[].pair_count[i]
        if k == 2:
            if cols != 1:
                at = _index_of_code(slot[].unit_held[i], 1)
                meta_binary_column_check(at)
        elif len(slot[].unit_held[i]) == 0:
            cols_at = Int(slot[].iota.unsafe_ptr())
            ks = k
        else:
            # THE PLACEMENT RULE of a pair whose member lacks a class (lane mf-cal3b).
            var place = cal_fold_place(k, slot[].unit_held[i], op, cols, True, 0)
            # scikit-learn's predict zips the score columns with the calibrators: a pair fitted with more
            # calibrators than its member's columns place (ensemble=False's full fit with the unlabeled marker,
            # lane mf-meta5b: zipped there with the out-of-fold columns) reads the first of them.
            if len(place.calibrate) > slot[].pair_count[i]:
                raise Error("ValueError: mojolearn: CalibratedClassifierCV: a pair holds " + String(slot[].pair_count[i])
                            + " calibrators for a member placed at " + String(len(place.calibrate)) + " columns")
            used = len(place.calibrate)
            placed.append(place.place.copy())
            cols_at = Int(placed[len(placed) - 1].unsafe_ptr())
            ks = len(place.place)
        m.class_cols = cols_at
        members.append(m)
        cal_pairs.append(CalPair(at, cols_at, ks, len(cals), used))
        for j in range(slot[].pair_first[i], slot[].pair_first[i] + used):  # driver-loop: over the pair's calibrators
            cals.append(CalFit(slot[].cal_iso[j], slot[].cal_a[j], slot[].cal_b[j],
                               Int(slot[].cal_kx[j].unsafe_ptr()), Int(slot[].cal_ky[j].unsafe_ptr()), slot[].cal_m[j]))
    var scratch = List[Float64]()
    var acc = call[].dst.data
    if operation == MEMBER_OP_PREDICT:
        scratch = List[Float64](length=max(n * k, 1), fill=0.0)
        acc = Int(scratch.unsafe_ptr())
    else:
        _zero_dst(call, n * k)
    var refused = calibrated_proba_run(glue, rows, members, cal_pairs, cals, k, acc)
    if refused != VOTE_ALL_ANSWERED:
        vote_member_raise(members[refused], rows)
    _ = len(placed)  # the placed class codes are read through the RUN above (named past the refusal: lane w693)
    if operation == MEMBER_OP_PREDICT:
        _ = xt_argmax_rows(glue, acc, call[].dst.data, n, k)
    _ = len(scratch)


def _bag_samples_view(slot: _SlotPtr, u: Int) raises:
    """`estimators_samples_` item u of a unit that keeps no draw list, built into `row_iota` (lane w24-audit; once
    per read, only for the caller who asks; was: every row built at each fit, and THE BATCHED ROUTE refused).
    A unit fitted on every row: 0 .. n-1. THE BATCHED ROUTE: tree u's rows as its one forest drew them inside the
    fit, replayed by the host column's own draw (ensemble/host/rf_oracle.mojo `host_sampled_rows`, the body every
    column of the forest draws the same rows by): the forest's seed (`batch_seed`, the fit's random_state),
    tree id u, its max_samples (`batch_fraction`, narrowed to float32 as the forest's fit reads it) and, for a class-weighted bootstrap, the integer CDF of the row weights it drew by
    (`batch_weights`). Without bootstrap the forest takes every row in order (i mod n)."""
    var n = slot[].sample_rows
    if n < 1:
        raise Error("AttributeError: '" + _name(slot[].kind) + "' object has no attribute 'estimators_samples_' "
                    + "(this state does not carry its fitted row count)")
    # (lane w1001) the fit's own bootstrap (its max_samples, 0.0 without one) and seed, which a set_params after it
    # leaves as they were
    if not slot[].batched or slot[].batch_fraction == 0.0:
        slot[].row_iota = List[Int32](length=n, fill=Int32(0))
        _ = xt_iota_i32(slot[].glue, Int(slot[].row_iota.unsafe_ptr()), n)  # once per estimators_samples_ read
        return
    var seed = UInt64(slot[].batch_seed)
    var sampled = n_sampled_rows_host(True, Float32(slot[].batch_fraction), n)
    var qcdf = List[UInt64]()
    if len(slot[].batch_weights) > 0:
        if len(slot[].batch_weights) != n:
            raise Error("member ABI: a batched Bagging member's row weights are " + String(len(slot[].batch_weights))
                        + " words for " + String(n) + " rows")
        qcdf = host_weight_qcdf(slot[].batch_weights, n)
    slot[].row_iota = host_sampled_rows(seed, u, True, n, sampled, weight_qcdf=qcdf)


def _bag_no_decision(kind: Int) -> String:
    """scikit-learn's `available_if` words for a Bagging whose base has no decision_function (lane w24-audit)."""
    return "AttributeError: This '" + _name(kind) + "' has no attribute 'decision_function'"


@always_inline
def _bag_voter(slot: _SlotPtr, u: Int) -> Bool:
    """Bagging classifier member u answers no predict_proba (an SVC without probability, a LinearSVC, a
    RidgeClassifier): it votes with its predictions (`_bag_votes`)."""
    return slot[].kind == META_BAG_CLASSIFIER and (slot[].masks[u] & MEMBER_CAN_PREDICT_PROBA) == 0


def _bag_votes(slot: _SlotPtr, u: Int, rows: VoteRows, k: Int, mut keep: List[List[Float32]]) raises -> VoteMember:
    """THE VOTE OF A MEMBER WITHOUT predict_proba (lane w22-meta; scikit-learn 1.9.1 sklearn/ensemble/_bagging.py
    `_parallel_predict_proba`'s else-branch, `proba[i, predictions[i]] += 1`): member u's predicted class codes over
    `rows` (its own codes mapped to the ensemble's through its held classes) as a float32 rows.n x k one-hot block
    kept in `keep`, handed to the bag's sums as an answered member over every class column (weight 1), so the mean
    over the members is the vote fraction where a member votes and its probabilities where it has them. The
    member's predict, then the trees glue's gather and one-hot ops (each parallel over the rows on its column; no
    host loop over rows). Once per such member per predict or out-of-bag score."""
    var n = rows.n
    var glue = slot[].glue
    var codes = List[Int32](length=max(n, 1), fill=Int32(0))
    var m = _member_of(slot, u, slot[].states[u], MEMBER_OP_PREDICT, 1.0)
    var one: List[VoteMember] = [m]
    var dst: List[Int] = [Int(codes.unsafe_ptr())]
    if multioutput_codes_run(VoteRows(rows.x, n, rows.d), one, dst, 0) != VOTE_ALL_ANSWERED:
        vote_member_raise(m, VoteRows(rows.x, n, rows.d))
    var at = Int(codes.unsafe_ptr())
    var mapped = List[Int32]()
    var held = len(slot[].unit_held[u]) if u < len(slot[].unit_held) else 0
    if held > 0:
        mapped = List[Int32](length=max(n, 1), fill=Int32(0))
        _ = xt_gather_i32(glue, Int(slot[].unit_held[u].unsafe_ptr()), at, Int(mapped.unsafe_ptr()), held, n)
        at = Int(mapped.unsafe_ptr())
    var acc = List[Float64](length=max(n * k, 1), fill=0.0)
    _ = xt_accumulate_onehot(glue, Int(acc.unsafe_ptr()), at, n, k, 1.0, 0.0)
    var block = List[Float32](length=max(n * k, 1), fill=0.0)
    _ = xt_scale_to_f32(glue, Int(acc.unsafe_ptr()), Int(block.unsafe_ptr()), n * k, 1.0)
    _ = len(codes)  # read through the gather and the one-hot above
    _ = len(mapped)
    _ = len(acc)
    keep.append(block^)
    return VoteMember(Int(keep[len(keep) - 1].unsafe_ptr()), k, Int(slot[].iota.unsafe_ptr()), 1.0)


def _predict_bag(slot: _SlotPtr, call: _CallPtr, operation: Int) raises:
    """`_predict_bag_rows`, and the hand-off slots it made (a slot X's feature subsets) freed, returned or raised."""
    var slots = List[MemberHandoff]()
    try:
        _predict_bag_rows(slot, call, operation, slots)
    except error:
        _ = member_handoffs_free(slots)
        raise error^
    _slots_done(slots, _name(slot[].kind))


def _predict_bag_rows(slot: _SlotPtr, call: _CallPtr, operation: Int, mut slots: List[MemberHandoff]) raises:
    """`_bagging_proba` / `bagging_predict`: each unit over its feature
    subset of X (`_sub_x`; of a hand-off slot, gathered on the device into a
    slot of `slots`), `bag_predict_run`, then the row argmax for a
    classifier's predict (`bagging_codes`)."""
    var name = _name(slot[].kind)
    var classifier = slot[].kind == META_BAG_CLASSIFIER
    var rows = _rows(slot, call, name)
    var n = rows.n
    var d = rows.d
    var k = slot[].classes if classifier else 1
    var glue = slot[].glue
    if operation == MEMBER_OP_PREDICT:
        if classifier:
            _codes_dst(call, n, name)
        elif not call[].dst.dense_host(MEMBER_F64) or call[].dst.rows != n:
            raise Error("TypeError: a BaggingRegressor member writes predict as one dense host float64 column")
    elif operation == MEMBER_OP_PREDICT_PROBA and classifier:
        _proba_dst(call, n, k, name)
    elif operation == MEMBER_OP_DECISION and classifier:
        # lane w24-audit: BaggingClassifier.decision_function (scikit-learn 1.9.1 sklearn/ensemble/_bagging.py
        # `decision_function` -> `_parallel_decision_function`): the members' decision_function over their feature
        # subsets, summed and divided by the member count. Only when every member has one (THE BATCHED ROUTE's forest
        # and a base without one: scikit-learn's AttributeError words)
        if slot[].batched or len(slot[].dec_cols) < len(slot[].states):
            raise Error(_bag_no_decision(slot[].kind))
        for u in range(len(slot[].states)):  # driver-loop: over the member estimators (one mask word each)
            if (slot[].masks[u] & MEMBER_CAN_DECISION) == 0:
                raise Error(_bag_no_decision(slot[].kind))
        var width = slot[].dec_cols[0] if len(slot[].dec_cols) > 0 else 0
        for u in range(len(slot[].states)):  # driver-loop: over the member estimators (their decision widths)
            if slot[].dec_cols[u] != width:
                raise Error("ValueError: mojolearn: the members of this " + name + " answer decision_function with "
                            + String(slot[].dec_cols[u]) + " and " + String(width) + " columns")
        if not call[].dst.dense_host(MEMBER_F64) or call[].dst.rows != n or call[].dst.cols != width:
            raise Error("TypeError: a " + name + " member writes decision_function as dense host float64 rows")
        k = width
    else:
        member_unsupported(name, operation)
    if slot[].batched:
        _predict_batched(slot, call, operation, rows, k)
        return
    var count = len(slot[].states)
    var order = List[Int32](length=max(n, 1), fill=Int32(0))
    _ = xt_iota_i32(slot[].glue, Int(order.unsafe_ptr()), n)  # the rows of the feature gathers, once per call
    var blocks = List[List[Float32]](capacity=count)
    var subsets = List[Int](capacity=count)  # a unit's gathered slot of a slot X, as its word (0: none)
    var xs = List[Int](capacity=count)
    var ds = List[Int](capacity=count)
    var members = List[VoteMember](capacity=count)
    var decision = operation == MEMBER_OP_DECISION
    var unit_op = MEMBER_OP_PREDICT_PROBA if classifier else MEMBER_OP_PREDICT
    var dec_iota = List[Int32]()
    if decision:
        unit_op = MEMBER_OP_DECISION
        dec_iota = List[Int32](length=max(k, 1), fill=Int32(0))
        for c in range(k):  # small-loop(the decision's columns, once per call)
            dec_iota[c] = Int32(c)
    for u in range(count):  # driver-loop: over the member estimators (their feature subsets, `_sub_x`)
        var c = len(slot[].unit_cols[u])
        var block = List[Float32]()
        subsets.append(0)
        if c > 0 and rows.x < 0 and not _all_columns(slot[].unit_cols[u], d):
            ref route = slot[].plans[u].route
            slots.append(member_handoff_new(route, n, c))  # in `slots` before the gather: freed when it raises
            var part = slots[len(slots) - 1].view()
            member_handoff_columns(route, member_word_view(rows.x, n, d), slot[].unit_cols[u], part, 0, 1.0)
            subsets[u] = member_x_word(part)
        elif c > 0 and not _all_columns(slot[].unit_cols[u], d):
            block = List[Float32](length=n * c, fill=0.0)
            gather_view_f32(glue, rows.x, n, d, Span(order), n, Span(slot[].unit_cols[u]), c, block)
        blocks.append(block^)
        var m = _member_of(slot, u, slot[].states[u], unit_op, 1.0)
        if decision:
            m.class_cols = Int(dec_iota.unsafe_ptr())  # the decision's own columns, in place
        elif classifier and len(slot[].unit_held[u]) > 0:
            m.class_cols = Int(slot[].unit_held[u].unsafe_ptr())
        members.append(m)
    for u in range(count):  # driver-loop: over the member estimators (their rows' addresses, now final)
        if len(blocks[u]) > 0:
            xs.append(Int(blocks[u].unsafe_ptr()))
            ds.append(len(slot[].unit_cols[u]))
        elif subsets[u] != 0:
            xs.append(subsets[u])
            ds.append(len(slot[].unit_cols[u]))
        else:
            xs.append(rows.x)
            ds.append(d)
    # THE VOTE OF A MEMBER WITHOUT predict_proba (lane w22-meta): such a member's one-hot votes, answered before the
    # sums (`_bag_votes`); none for a regressor, a decision_function or a bag whose members all answer probabilities
    var votes = List[List[Float32]]()
    for u in range(count):  # driver-loop: over the member estimators (the voters' one-hot blocks)
        if not decision and _bag_voter(slot, u):
            members[u] = _bag_votes(slot, u, VoteRows(xs[u], n, ds[u]), k, votes)
    var scratch = List[Float64]()
    var acc = call[].dst.data
    if classifier and operation == MEMBER_OP_PREDICT:
        scratch = List[Float64](length=max(n * k, 1), fill=0.0)
        acc = Int(scratch.unsafe_ptr())
    else:
        _zero_dst(call, n * k)
    # ONE DEVICE COPY OF X PER PREDICT (lane mf-meta3c; the door's
    # `_staged_input`, bindings/trees_staged_input_door.mojo): when two or
    # more units read X itself (every feature) through a forest image on a
    # device, X is staged once in that image and every unit's resident
    # predict reads the staged rows (no upload or scan per unit). Units over
    # a feature subset read their own gathered block and upload it, as the
    # door's did.
    var staged = _stage_units(slot, rows.x, n, d, xs)
    var refused = VOTE_ALL_ANSWERED
    try:
        refused = bag_predict_run(glue, members, xs, ds, n, k, classifier, acc, 0)
    finally:
        if staged:
            xf_unstage_input(entry_ref_gil_free(slot[].base_plans[0].route.entry))
    if refused != VOTE_ALL_ANSWERED:
        vote_member_raise(members[refused], VoteRows(xs[refused], n, ds[refused]))
    # (lane w693) named past the refusal too: `vote_member_raise` calls the refused unit again over `xs[refused]`, its
    # gathered block (blocks were named before it, so the words call read freed rows)
    _ = len(blocks)  # read through the RUN above
    _ = len(votes)  # the voters' blocks, read through the RUN above
    _ = len(order)
    _ = len(dec_iota)  # the decision members' column map, read through the RUN above
    if classifier and operation == MEMBER_OP_PREDICT:
        _ = xt_argmax_rows(glue, acc, call[].dst.data, n, k)
    _ = len(scratch)


def _stage_units(slot: _SlotPtr, x: Int, n: Int, d: Int, xs: List[Int]) raises -> Bool:
    """Stage X (`x`, n x d float32 host rows) once in the forest image of a
    unit kind's base when two or more units read it whole and the base is a
    tree, forest or extra-trees member on a device route (the door's rule:
    staged in each binary two or more members predict through). True: the
    caller unstages (`xf_unstage_input`) after the units' predictions, also
    on an error. A host image or a build that cannot stage answers False and
    every unit uploads as before."""
    if len(slot[].base_plans) == 0 or n < 1 or d < 1:
        return False
    var base = slot[].base_plans[0].copy()
    if base.route.device == DEVICE_CPU:
        return False
    if (base.family != MEMBER_FAMILY_TREE and base.family != MEMBER_FAMILY_FOREST
            and base.family != MEMBER_FAMILY_EXTRA_TREES):
        return False
    var whole = 0
    for u in range(len(xs)):  # driver-loop: over the units (which read X itself)
        if xs[u] == x:
            whole += 1
    if whole < 2:
        return False
    return xf_stage_input(entry_ref_gil_free(base.route.entry), x, n, d)


def _all_columns(cols: List[Int32], d: Int) -> Bool:
    """`cols.tolist() == list(range(d))` (`_BaggingBase._sub_X`'s rule)."""
    if len(cols) != d:
        return False
    for j in range(d):  # small-loop(a member's feature subset)
        if Int(cols[j]) != j:
            return False
    return True


def _predict(slot: _SlotPtr, call: _CallPtr, operation: Int) raises:
    _fitted(slot)
    if _stack_kind_code(slot[].kind):
        if operation == MEMBER_OP_PREDICT_PROBA or operation == MEMBER_OP_DECISION:
            if slot[].kind != META_STACK_CLASSIFIER:
                member_unsupported(_name(slot[].kind), operation)
        _predict_stack(slot, call, operation)
    elif slot[].kind == META_OVR:
        _predict_ovr(slot, call, operation)
    elif slot[].kind == META_CALIBRATED:
        _predict_cal(slot, call, operation)
    elif _bag_kind(slot[].kind):
        _predict_bag(slot, call, operation)
    elif _ada_kind(slot[].kind):
        _predict_ada(slot, call, operation)
    elif _search_kind(slot[].kind):
        _forward_best(slot, call, operation)
    elif _multi_kind(slot[].kind):
        _predict_multi(slot, call, operation)
    elif _rfe_kind(slot[].kind):
        _call_rfe(slot, call, operation)
    else:
        _predict_vote(slot, call, operation)


# ------------------------------------------------------------------ OUTPUTS


def _outputs_vote(call: _CallPtr, kind: Int, soft: Bool, classes: Int) raises:
    if call[].flags == MEMBER_OP_PREDICT:
        call[].out_cols = 1
        call[].out_dtype = MEMBER_I32 if kind == META_VOTE_CLASSIFIER else MEMBER_F64
    elif call[].flags == MEMBER_OP_PREDICT_PROBA and kind == META_VOTE_CLASSIFIER and soft:
        call[].out_cols = classes
        call[].out_dtype = MEMBER_F64
    else:
        member_unsupported(_name(kind), call[].flags)
    call[].classes = classes if kind == META_VOTE_CLASSIFIER else 0


def _outputs_unit(call: _CallPtr, kind: Int, classes: Int) raises:
    """A unit kind's outputs: predict one column (int32 codes for a
    classifier, float64 for BaggingRegressor), predict_proba `classes`
    float64 columns (classifiers)."""
    var classifier = _classifier_kind(kind)
    # (a kind code is never written beside `call[].flags` in one expression: tools/ops/check_hand_numbers.py reads
    # every name there as a flag)
    var one_vs_rest = kind == META_OVR
    if call[].flags == MEMBER_OP_PREDICT:
        call[].out_cols = 1
        call[].out_dtype = MEMBER_I32 if classifier else MEMBER_F64
    elif call[].flags == MEMBER_OP_PREDICT_PROBA and classifier:
        call[].out_cols = classes
        call[].out_dtype = MEMBER_F64
    elif call[].flags == MEMBER_OP_DECISION and one_vs_rest:
        # w520-s2: OneVsRestClassifier.decision_function, one column for two classes (the one unit's), else one per
        # class, float64 (`_predict_ovr`)
        call[].out_cols = 1 if classes == 2 else classes
        call[].out_dtype = MEMBER_F64
    else:
        member_unsupported(_name(kind), call[].flags)
    call[].classes = classes if classifier else 0


def _outputs_refused(call: _CallPtr, kind: Int):
    """OUTPUTS of a plan refused before anything (lane w3-fix-6): its FIT
    raises the door's words first (`_refused_first`), so these widths are
    only what a caller sizes before that FIT (a search's admission over the
    candidates' responses) and are never read. Every call `_refused_mask`
    admits answers: predict one column per output (int32 codes for a
    classifier, else float64), a classifier's probabilities or decision its
    classes, anything else its input's width."""
    var classifier = _classifier_kind(kind)
    if call[].flags == MEMBER_OP_PREDICT:
        call[].out_cols = max(call[].y.cols, 1) if _multi_kind(kind) else 1
        call[].out_dtype = MEMBER_I32 if classifier else MEMBER_F64
    elif classifier and (call[].flags == MEMBER_OP_PREDICT_PROBA or call[].flags == MEMBER_OP_DECISION):
        call[].out_cols = max(call[].classes, 1)
        call[].out_dtype = MEMBER_F64
    else:
        call[].out_cols = max(call[].x.cols, 1)
        call[].out_dtype = MEMBER_F64
    if not classifier:
        call[].classes = 0


def _outputs_transform(call: _CallPtr, slot: _SlotPtr) raises:
    """OUTPUTS of TRANSFORM of a vote or a stack (float64): a fitted state's `_transform_width` over the asked X's
    columns; an UNFITTED state (the C fit_transform's sizing, asked before its fit: capi/mojolearn_core.h
    mojolearn_member_outputs "A FIT OUTPUT") from its NEW words and the caller's class count, as the fit will make
    it: a hard or regressor vote m, a soft vote m * classes, a stack each stacked member's columns of its stack
    method (scikit-learn's `_concatenate_predictions`: predict 1; predict_proba the classes, one for two classes; a
    decision_function one for two classes, else the classes; a regressor's predict 1) plus X's columns with
    passthrough. A classifier asked without its class count refuses in words. Once per sizing (lane p3-e0b)."""
    call[].out_dtype = MEMBER_F64
    var d = max(call[].x.cols, 0)
    if slot[].fitted:
        # lane w63a-audit (the w63-compose-ct defect's second site): a fitted state asked with no X width (a Pipeline
        # step's OUTPUTS in core/member_chain.mojo `member_step_through`: member_call_of carries x.cols 0) sizes a
        # passthrough stack over the width it was fitted on (slot features, kept by `_fit_run` and the scalars
        # import), as `union_outputs_fitted` and `pipe_outputs_fitted` do. It sized `total + 0`, and the step's
        # transform then refused its dst of `total` columns. One compare per OUTPUTS call.
        if d == 0:
            d = max(slot[].features, 0)
        call[].out_cols = _transform_width(slot, d)
        if slot[].stacked:
            _outputs_stacked(call, slot, slot[].classes)
        call[].classes = slot[].classes if _classifier_kind(slot[].kind) else 0
        return
    var k = call[].classes
    var classifier = _classifier_kind(slot[].kind)
    var needs_k = (slot[].kind == META_VOTE_CLASSIFIER and slot[].flag) or slot[].kind == META_STACK_CLASSIFIER
    if needs_k and k < 1:
        # "known after its fit": a fit output's sizing then presents the width after the fit (one fit, then the
        # transform of the fitted state: core/member_present_entry.mojo `_WIDTH_AFTER_FIT`)
        raise Error("NotFittedError: this " + _name(slot[].kind) + " member's transform columns follow its classes, "
                    + "known after its fit: give the fit's class count, or fit it first")
    if _stack_kind_code(slot[].kind):
        var width = d if slot[].flag else 0
        for j in range(len(slot[].stack_kinds)):  # small-loop(the stacked members' stack methods)
            var method = slot[].stack_kinds[j]
            if not classifier or method == STACK_PREDICT:
                width += 1
            elif slot[].adopts == META_ADOPTS_BASES:
                # (a prefit base may know other classes than y: its columns are asked of it at the fit)
                raise Error("NotFittedError: this StackingClassifier member's transform columns follow its fitted "
                            + "estimators' classes, known after its fit: fit it first")
            else:
                width += 1 if k == 2 else k
        call[].out_cols = width
    elif slot[].kind == META_VOTE_CLASSIFIER and slot[].flag:
        call[].out_cols = len(slot[].plans) * k
        if slot[].stacked:
            _outputs_stacked(call, slot, k)
    else:
        call[].out_cols = len(slot[].plans)
    call[].classes = k if classifier else 0


def _outputs_stacked(call: _CallPtr, slot: _SlotPtr, k: Int):
    """OUTPUTS of a soft vote's transform with flatten_transform=False, a RANK-3 answer: a row a member, the asked X's
    rows x the classes wide, its last extent in `dst.steps` (core/member_host_door.mojo reads it on both paths)."""
    call[].out_cols = call[].x.rows * k
    call[].dst.rows = len(slot[].plans)
    call[].dst.steps = k


def _outputs(call: _CallPtr) raises:
    if call[].state == 0:
        if call[].param_count != META_PARAM_COUNT or not call[].params:
            raise Error("member ABI: a meta member takes " + String(META_PARAM_COUNT) + " parameters")
        var words = _F64P(unsafe_from_address=call[].params)
        var kind = Int(words[unsafe_offset=0])
        if kind == META_ITERIMP:
            # audit lane AIMP: THE ITERATIVEIMPUTER KIND answers no OUTPUTS (its adapter sizes nothing through it);
            # refused in the ABI's words, never read as a vote kind's plan entry 0
            member_unsupported(_name(kind), MEMBER_OP_OUTPUTS)
            return
        if _ada_kind(kind):
            _outputs_ada(call, kind, call[].classes)
            return
        if _plan_refused_first(Int(words[unsafe_offset=1]), _rfe_kind(kind)):
            # LANE w3-fix-6: THE DOOR'S REFUSAL first (a nested Stacking whose
            # cv is a user's splitter, in a search's candidates): the entry may
            # hold no members, so `_plan_final` / `_plan_first` below raised
            # "a meta member plan holds no members" at the search's admission
            # before any fit raised the door's words (test_mf_rows8c
            # test_nested_meta_refusal_*). Its FIT raises them first.
            _outputs_refused(call, kind)
            return
        if _pipe_kind(kind):
            # THE PIPELINE KIND (lane w25-pipeline): the steps' plans and words copied once under the store's lock
            var pipe_plans = List[MemberPlan]()
            var pipe_words = List[Float64]()
            _plan_parts(Int(words[unsafe_offset=1]), pipe_plans, pipe_words)
            pipe_outputs_plan(pipe_plans, pipe_words, call[], call[].classes if kind == META_PIPE_CLASSIFIER else 0,
                              _name(kind))
            return
        if _union_kind(kind):
            # THE UNION KIND (lane w25-pipeline): the entries' plans and words copied once under the store's lock
            var union_plans = List[MemberPlan]()
            var union_words = List[Float64]()
            _plan_parts(Int(words[unsafe_offset=1]), union_plans, union_words)
            union_outputs_plan(union_plans, union_words, call[])
            return
        if kind == META_TTR:
            var ttr_plans = List[MemberPlan]()
            var ttr_words = List[Float64]()
            _plan_parts(Int(words[unsafe_offset=1]), ttr_plans, ttr_words)
            ttr_outputs(ttr_plans, List[Int](), ttr_words, False, call[], _name(kind))
            return
        if _more_kind(kind):
            # lane w550-a7: THE MORE KINDS before a fit, from the base's plan and the settings words
            _outputs_more(call, kind, _plan_first(Int(words[unsafe_offset=1])), 0, False, call[].classes, List[Float64]())
            return
        if _rfe_kind(kind):
            var entry_words = _plan_words(Int(words[unsafe_offset=1]))
            if len(entry_words) < META_RFE_WORDS:  # (lane w550-a2: a selector's tail follows the eleven)
                raise Error("member ABI: an RFE member needs its " + String(META_RFE_WORDS) + " settings words")
            _outputs_rfe(call, _plan_first(Int(words[unsafe_offset=1])), entry_words,
                         call[].classes if kind == META_RFE_CLASSIFIER else 0)
            return
        if _search_kind(kind):
            _outputs_search(call, _plan_first(Int(words[unsafe_offset=1])), call[].classes if kind == META_SEARCH_CLASSIFIER else 0)
            return
        if _multi_kind(kind):
            if call[].flags == MEMBER_OP_PREDICT_PROBA and kind == META_MULTI_CLASSIFIER:
                # (lane mf-tail5) every output's classes, float64 (`_proba_multi`)
                var total = 0
                if call[].class_counts != 0:
                    var given = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].class_counts)
                    for j in range(max(call[].y.cols, 1)):  # small-loop(the outputs' class counts)
                        total += given[unsafe_offset=j]
                call[].out_cols = total
                call[].out_dtype = MEMBER_F64
                return
            if call[].flags != MEMBER_OP_PREDICT:
                member_unsupported(_name(kind), call[].flags)
            call[].out_cols = max(call[].y.cols, 1)
            if kind == META_MULTI_CLASSIFIER:
                call[].out_dtype = MEMBER_I32
            else:
                var base = _plan_final(Int(words[unsafe_offset=1]))
                var dtype = member_output_dtype(base, MEMBER_OP_PREDICT, max(call[].x.cols, 1), 1, MEMBER_F32)
                call[].out_dtype = MEMBER_F64 if dtype == MEMBER_F64 else MEMBER_F32
            call[].classes = 0
            return
        if _unit_kind(kind):
            if kind == META_BAG_CLASSIFIER and call[].flags == MEMBER_OP_DECISION:
                # lane w24-audit: BaggingClassifier.decision_function is its base's width (one column for two
                # classes, k for 'ovr', k (k - 1) / 2 for 'ovo'), float64 (`_predict_bag`)
                var base = _plan_first(Int(words[unsafe_offset=1]))
                if not base.member.can(MEMBER_CAN_DECISION):
                    raise Error(_bag_no_decision(kind))
                base.classes = call[].classes
                call[].out_cols = member_outputs(base, MEMBER_OP_DECISION, max(call[].x.cols, 1), 1)
                call[].out_dtype = MEMBER_F64
                return
            _outputs_unit(call, kind, call[].classes)
            return
        if not _stack_kind_code(kind):
            _outputs_vote(call, kind, words[unsafe_offset=2] != 0.0, call[].classes)
            return
        var final = _plan_final(Int(words[unsafe_offset=1]))
        final.classes = call[].classes if kind == META_STACK_CLASSIFIER else 0
        var asked = call[].flags
        if asked != MEMBER_OP_PREDICT and kind != META_STACK_CLASSIFIER:
            member_unsupported(_name(kind), asked)
        # The final member's width does not depend on its input width.
        call[].out_cols = member_outputs(final, asked, max(call[].x.cols, 1), max(call[].y.cols, 1))
        call[].out_dtype = member_output_dtype(final, asked, max(call[].x.cols, 1), max(call[].y.cols, 1),
                                               MEMBER_DTYPE_UNSAID)
        if kind != META_STACK_CLASSIFIER:
            call[].classes = 0
        return
    var slot = _SlotPtr(unsafe_from_address=_held(call[].state))
    if slot[].kind == META_ITERIMP:
        member_unsupported(_name(slot[].kind), MEMBER_OP_OUTPUTS)  # audit lane AIMP (as above)
        return
    if (_ada_kind(slot[].kind) and (call[].flags & MEMBER_FAMILY_QUERY) != 0
            and call[].block == META_QUERY_ADA_STAGED_SCORE):
        # AdaBoost's staged_score (lane w520-s4a): one float64 per kept round
        _fitted(slot)
        call[].dst.rows = 1
        call[].out_cols = len(slot[].states)
        call[].out_dtype = MEMBER_F64
        call[].classes = 0
        return
    if (_ada_kind(slot[].kind) and (call[].flags & MEMBER_FAMILY_QUERY) != 0 and call[].block >= META_QUERY_ADA_STAGED
            and call[].block <= META_QUERY_ADA_STAGED_DECISION):
        # AdaBoost's staged_* (lane w520-s4), sized from the fitted state as `_staged_ada` checks it
        _fitted(slot)
        var codes_out = slot[].kind == META_ADA_CLASSIFIER and call[].block == META_QUERY_ADA_STAGED
        call[].dst.rows = call[].x.rows
        call[].out_cols = len(slot[].states) * _ada_staged_width(slot, call[].block)
        call[].out_dtype = MEMBER_I32 if codes_out else (
            MEMBER_F64 if slot[].kind == META_ADA_CLASSIFIER else MEMBER_F32)
        call[].classes = slot[].classes if slot[].kind == META_ADA_CLASSIFIER else 0
        return
    if _ada_kind(slot[].kind):
        _outputs_ada(call, slot[].kind, slot[].classes if slot[].fitted else call[].classes)
        return
    if _pipe_kind(slot[].kind):
        # THE PIPELINE KIND (lane w25-pipeline); refused first: the widths a caller sizes before that FIT raises
        if _refused_first(slot):
            _outputs_refused(call, slot[].kind)
            return
        var pipe_classes = slot[].classes if slot[].fitted else (
            call[].classes if slot[].kind == META_PIPE_CLASSIFIER else 0)
        if slot[].fitted:
            pipe_outputs_fitted(slot[].pipe_nodes, slot[].plans, slot[].states, slot[].features, call[], pipe_classes,
                                _name(slot[].kind))
        else:
            pipe_outputs_plan(slot[].plans, slot[].words, call[], pipe_classes, _name(slot[].kind))
        return
    if _union_kind(slot[].kind):
        # THE UNION KIND (lane w25-pipeline); refused first as above
        if _refused_first(slot):
            _outputs_refused(call, slot[].kind)
        elif slot[].fitted:
            union_outputs_fitted(slot[].plans, slot[].states, slot[].words, slot[].features, call[])
        else:
            union_outputs_plan(slot[].plans, slot[].words, call[])
        return
    if slot[].kind == META_TTR:
        if _refused_first(slot):
            _outputs_refused(call, slot[].kind)
        else:
            ttr_outputs(slot[].plans, slot[].states, slot[].words, slot[].fitted, call[], _name(slot[].kind))
        return
    if _more_kind(slot[].kind):
        # lane w550-a7: THE MORE KINDS (a fitted state's units answer; else the base's plan)
        if _refused_first(slot):
            _outputs_refused(call, slot[].kind)
        elif slot[].fitted and len(slot[].states) > 0 and slot[].states[0] != 0:
            _outputs_more(call, slot[].kind, slot[].plans[0], slot[].states[0], True, slot[].classes,
                          slot[].more_words)
        else:
            _outputs_more(call, slot[].kind, slot[].base_plans[0], 0, slot[].fitted,
                          slot[].classes if slot[].fitted else call[].classes, slot[].more_words)
        return
    if _rfe_kind(slot[].kind):
        if slot[].fitted:
            _outputs_rfe_fitted(call, slot)
        else:
            if slot[].adopts == META_ADOPTS_SELECT and slot[].prefit_refusal.byte_length() > 0:
                # lanes w935, w933a: scikit-learn's mask raises these words at transform and at fit alike; the width a
                # caller asks first is refused in them too, not in the sizing's own ("known after its fit"), which no fit
                # of such a selector can answer
                raise Error(slot[].prefit_refusal.copy())
            _outputs_rfe(call, slot[].base_plans[0], slot[].words,
                         call[].classes if slot[].kind == META_RFE_CLASSIFIER else 0)
        return
    if _search_kind(slot[].kind):
        if not slot[].fitted:
            _outputs_search(call, slot[].base_plans[0], call[].classes if slot[].kind == META_SEARCH_CLASSIFIER else 0)
            return
        var best = slot[].plans[0].copy()
        var inner = member_call_of(best, slot[].states[0])
        call[].out_cols = member_outputs_of(best, inner, call[].flags)
        call[].out_dtype = inner.out_dtype
        call[].classes = slot[].classes
        return
    if _multi_kind(slot[].kind):
        if call[].flags == MEMBER_OP_PREDICT_PROBA and slot[].kind == META_MULTI_CLASSIFIER and slot[].fitted:
            # (lane mf-tail5) every output's own classes, float64 (`_proba_multi`)
            var width = _multi_proba_width(slot)
            if width == 0:
                member_unsupported(_name(slot[].kind), call[].flags)
            call[].out_cols = width
            call[].out_dtype = MEMBER_F64
            call[].classes = 0
            return
        if call[].flags != MEMBER_OP_PREDICT:
            member_unsupported(_name(slot[].kind), call[].flags)
        if not slot[].fitted:
            raise Error("NotFittedError: this " + _name(slot[].kind) + " member is not fitted yet")
        call[].out_cols = len(slot[].states)
        call[].out_dtype = _multi_dtype(slot)
        call[].classes = 0
        return
    if _unit_kind(slot[].kind):
        if slot[].kind == META_BAG_CLASSIFIER and call[].flags == MEMBER_OP_DECISION:
            # lane w24-audit: the base's decision width (a fitted bag: its first member's, `_nested_outputs`)
            if slot[].batched or len(slot[].base_masks) < 1 or (slot[].base_masks[0] & MEMBER_CAN_DECISION) == 0:
                raise Error(_bag_no_decision(slot[].kind))
            if slot[].fitted and len(slot[].dec_cols) > 0:
                call[].out_cols = slot[].dec_cols[0]
            else:
                var base = slot[].base_plans[0].copy()
                base.classes = call[].classes
                call[].out_cols = member_outputs(base, MEMBER_OP_DECISION, max(call[].x.cols, 1), 1)
            call[].out_dtype = MEMBER_F64
            call[].classes = slot[].classes if slot[].fitted else call[].classes
            return
        _outputs_unit(call, slot[].kind, slot[].classes if slot[].fitted else call[].classes)
        return
    if call[].flags == MEMBER_OP_TRANSFORM and _transforms(slot[].kind):
        _outputs_transform(call, slot)  # audit-p3-e1a SHARED NEED 3d, with the unfitted sizing (lane p3-e0b)
        return
    if not _stack_kind_code(slot[].kind):
        _outputs_vote(call, slot[].kind, slot[].flag, slot[].classes if slot[].fitted else call[].classes)
        return
    if not slot[].fitted:
        raise Error("NotFittedError: this " + _name(slot[].kind) + " member is not fitted yet")
    var asked = call[].flags
    if asked != MEMBER_OP_PREDICT and slot[].kind != META_STACK_CLASSIFIER:
        member_unsupported(_name(slot[].kind), asked)
    var bases = len(slot[].stack_kinds)
    var plan = slot[].plans[bases].copy()
    var final = member_call_of(plan, slot[].states[bases])
    call[].out_cols = member_outputs_of(plan, final, asked)
    call[].out_dtype = final.out_dtype
    if asked == MEMBER_OP_PREDICT and len(slot[].fitted_labels) > bases and len(slot[].fitted_labels[bases]) > 0:
        call[].out_dtype = MEMBER_I32  # (`_predict_stack_rows` writes y's codes itself, lane w971a)
    call[].classes = slot[].classes


# ------------------------------------------------------------------ EXPORT / IMPORT


#: LabelPropagation / LabelSpreading (cluster/xneighbors_member.mojo kinds 7 / 8), whose fit reads the code -1 as a row of
#: no label (`meta_plan_semi`).
comptime _LP_KIND_PROPAGATION = 7
comptime _LP_KIND_SPREADING = 8


def _export_forward(slot: _SlotPtr, call: _CallPtr) raises:
    """EXPORT `META_BLOCK_FORWARD` (its note): the nested member the first word names, asked for the rest of
    the path (one more forwarded export when more than its block is left), its view handed back as this
    state's answer. A path step this state does not hold raises in the ABI's words."""
    var count = call[].param_count
    if count < 2 or call[].params == 0:
        raise Error("member ABI: a forwarded export names a nested member and a block")
    var words = _F64P(unsafe_from_address=call[].params)
    var nested = len(slot[].states)
    var at = Int(words[unsafe_offset=0])
    if at < 0:
        at = nested - 1
    if at < 0 or at >= nested or slot[].states[at] == 0:
        raise Error("member ABI: a meta member has no nested member " + String(Int(words[unsafe_offset=0])) + " of "
                    + String(nested))
    var inner = MemberCall(slot[].plans[at].route, slot[].states[at])
    inner.flags = 0
    if count == 2:
        inner.block = Int(words[unsafe_offset=1])
    else:
        inner.block = META_BLOCK_FORWARD
        inner.params = call[].params + 8
        inner.param_count = count - 1
    _ = member_call(slot[].plans[at].member, MEMBER_OP_EXPORT, inner)
    call[].dst = inner.dst
    call[].out_cols = inner.out_cols


def _export(slot: _SlotPtr, call: _CallPtr) raises:
    if call[].flags == META_EXPORT_RELEASE:
        # THE NESTED ADOPTION (wave 4h): one handle changes owner; nothing is freed or copied.
        var u = call[].classes
        if call[].block != META_BLOCK_NESTED or u < 0 or u >= len(slot[].states):
            raise Error("member ABI: a meta member releases one nested state of META_BLOCK_NESTED by its index")
        slot[].states[u] = 0
        if u < len(slot[].state_words):
            slot[].state_words[u] = Int64(0)
        return
    if call[].flags == MEMBER_EXPORT_OWN:
        for u in range(len(slot[].states)):  # driver-loop: over the nested members (each owns its rows)
            if slot[].states[u] != 0:
                member_own(slot[].plans[u], slot[].states[u])
        for u in range(len(slot[].fold_states)):  # driver-loop: over the cv tools' kept unit states (each owns its rows)
            if slot[].fold_states[u] != 0:
                member_own(slot[].base_plans[slot[].fold_owner[u]], slot[].fold_states[u])
        return
    var block = call[].block
    if block == MEMBER_BLOCK_NOTICES and call[].flags != MEMBER_BLOCK_BY_INDEX:
        # lane w17-core (w17-python C3): the fit's notices in fit order (every nested member's and the state's own),
        # flattened once per read into `notice_flat` (core/member_notices.mojo `member_notices_take` copies the view);
        # rows 0 when there are none, as every member answers. A read never hands them over (the PACK's
        # `meta_state_notices` does)
        slot[].notice_flat = List[Float64]()
        for i in range(len(slot[].notice_words)):  # small-loop(the fit's notices: a few triples)
            for j in range(len(slot[].notice_words[i])):  # small-loop(one notice's words)
                slot[].notice_flat.append(slot[].notice_words[i][j])
        var flat_n = len(slot[].notice_flat) // 3
        call[].dst = MemberMatrix(Int(slot[].notice_flat.unsafe_ptr()) if flat_n > 0 else 0, flat_n, 3, MEMBER_F64)
        call[].block = block
        return
    _fitted(slot)
    if block == META_BLOCK_FORWARD and call[].flags != MEMBER_BLOCK_BY_INDEX:
        _export_forward(slot, call)
        return
    var walk_count = 2
    if call[].flags == MEMBER_BLOCK_BY_INDEX:
        # THE RESTORE WALK (`_walk_blocks`, lane META-SAVE: every block a restore needs, in import order; was: vote /
        # stack nested, widths; a unit kind nested, its own words, a bag's out-of-bag outputs, which its IMPORT
        # refused; no batched mark, no MultiOutputClassifier classes, no scalars; and the count answered was 2 for
        # every kind)
        var names = _walk_blocks(slot)
        walk_count = len(names)
        if block < 0 or block >= walk_count:
            raise Error("member ABI: a meta member has " + String(walk_count) + " blocks")
        block = names[block]
        call[].block = block
    call[].out_cols = walk_count
    if block == META_BLOCK_NESTED:
        call[].dst = MemberMatrix(Int(slot[].state_words.unsafe_ptr()), 1, len(slot[].state_words), MEMBER_I64)
    elif block == META_BLOCK_WIDTHS and not _unit_kind(slot[].kind):
        call[].dst = MemberMatrix(Int(slot[].width_words.unsafe_ptr()), 1 if len(slot[].width_words) > 0 else 0,
                                  len(slot[].width_words), MEMBER_I64)
    elif block == META_BLOCK_PREFIT_LABELS and _labels_block_members(slot) > 0:
        _prefit_labels_out(slot)  # lane w931
        call[].dst = MemberMatrix(Int(slot[].prefit_label_words.unsafe_ptr()),
                                  1 if len(slot[].prefit_label_words) > 0 else 0, len(slot[].prefit_label_words),
                                  MEMBER_I64)
    elif block == META_BLOCK_VOTE_FORM and call[].flags != MEMBER_BLOCK_BY_INDEX and (
            _stack_kind_code(slot[].kind) or slot[].kind == META_VOTE_CLASSIFIER or slot[].kind == META_VOTE_REGRESSOR):
        # rt4r2-walk: by name only (never in the restore walk); built once per export (a few words)
        var form: List[Float64] = [1.0 if slot[].flag else 0.0, Float64(len(slot[].weights))]
        for w in range(len(slot[].weights)):  # small-loop(one weight per member)
            form.append(slot[].weights[w])
        slot[].vote_form = form^
        call[].dst = MemberMatrix(Int(slot[].vote_form.unsafe_ptr()), 1, len(slot[].vote_form), MEMBER_F64)
    elif block == META_BLOCK_CAL and slot[].kind == META_CALIBRATED:
        call[].dst = MemberMatrix(Int(slot[].cal_words.unsafe_ptr()), 1, len(slot[].cal_words), MEMBER_F64)
    elif block == META_BLOCK_DRAWS and (_bag_kind(slot[].kind) or slot[].kind == META_MULTI_CLASSIFIER):
        # A MultiOutputClassifier state: THE UNIT CLASSES (`_unit_views`, lane L7d wave 6).
        call[].dst = MemberMatrix(Int(slot[].draw_words.unsafe_ptr()), 1, len(slot[].draw_words), MEMBER_I32)
    elif block == META_BLOCK_OOB and _bag_kind(slot[].kind):
        call[].dst = MemberMatrix(Int(slot[].oob_words.unsafe_ptr()), 1 if len(slot[].oob_words) > 0 else 0,
                                  len(slot[].oob_words), MEMBER_F64)
    elif block == META_BLOCK_ADA and _ada_kind(slot[].kind):
        call[].dst = MemberMatrix(Int(slot[].ada_words.unsafe_ptr()), 1, len(slot[].ada_words), MEMBER_F64)
    elif (block == META_BLOCK_OOB_OUT or block == META_BLOCK_OOB_SCORE) and _bag_kind(slot[].kind):
        # lane p3-e1b SHARED NEED 2 (applied by lane p3-e0b): views of `oob_words` ([n * width outputs, score])
        var width = slot[].classes if slot[].kind == META_BAG_CLASSIFIER else 1
        if len(slot[].oob_words) < 1 or width < 1:
            var attribute = String("oob_score_")
            if block == META_BLOCK_OOB_OUT:
                attribute = String("oob_decision_function_") if slot[].kind == META_BAG_CLASSIFIER else String(
                    "oob_prediction_")
            raise Error("AttributeError: '" + _name(slot[].kind) + "' object has no attribute '" + attribute + "'")
        var outputs = len(slot[].oob_words) - 1
        if block == META_BLOCK_OOB_OUT:
            call[].dst = MemberMatrix(Int(slot[].oob_words.unsafe_ptr()), outputs // width, width, MEMBER_F64)
        else:
            call[].dst = MemberMatrix(Int(slot[].oob_words.unsafe_ptr()) + outputs * size_of[Float64](), 1, 1,
                                      MEMBER_F64)
    elif block == MEMBER_BLOCK_FEATURE_IMPORTANCES and _ada_kind(slot[].kind) and (
            call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # AdaBoost's feature_importances_ (lane w520-s4a), by name only: `_ada_importances`
        _ada_importances(slot)
        call[].dst = MemberMatrix(Int(slot[].ada_imp.unsafe_ptr()), 1, len(slot[].ada_imp), MEMBER_F64)
    elif (block == META_BLOCK_ADA_WEIGHTS or block == META_BLOCK_ADA_ERRORS) and _ada_kind(slot[].kind):
        # lane p3-e1b SHARED NEED 2 (applied by lane p3-e0b): `_ada_view`'s [na, w.., ne, e..] without its counts
        var na = len(slot[].ada_alphas)
        if block == META_BLOCK_ADA_WEIGHTS:
            call[].dst = MemberMatrix(Int(slot[].ada_words.unsafe_ptr()) + size_of[Float64](), 1, na, MEMBER_F64)
        else:
            call[].dst = MemberMatrix(Int(slot[].ada_words.unsafe_ptr()) + (2 + na) * size_of[Float64](), 1,
                                      len(slot[].ada_errors), MEMBER_F64)
    elif block == META_BLOCK_STACK_METHODS and _stack_kind_code(slot[].kind):
        call[].dst = MemberMatrix(Int(slot[].stack_words.unsafe_ptr()), 1, len(slot[].stack_words), MEMBER_I32)
    elif block == META_BLOCK_FIT_LOOP and (_bag_kind(slot[].kind) or _ada_kind(slot[].kind)):
        if len(slot[].loop_words) < 2:
            # the Python doors remove `fit_loop_` when the fit recorded no loop (an imported state has none)
            raise Error("AttributeError: '" + _name(slot[].kind) + "' object has no attribute 'fit_loop_'")
        call[].dst = MemberMatrix(Int(slot[].loop_words.unsafe_ptr()), 1, 2, MEMBER_F64)
    elif block >= META_BLOCK_BAG_SAMPLES and _bag_kind(slot[].kind):
        # `estimators_samples_` item u (lane w22-meta): the unit's in-bag rows in draw order, or every row
        var u = block - META_BLOCK_BAG_SAMPLES
        var units = Int(slot[].scalar_words[META_SCALAR_BAG_UNITS]) if len(slot[].scalar_words) > META_SCALAR_BAG_UNITS else 0
        if u < 0 or u >= units:
            raise Error("IndexError: list index out of range (estimators_samples_ has " + String(units) + " items)")
        if not slot[].batched and u < len(slot[].unit_rows) and len(slot[].unit_rows[u]) > 0:
            call[].dst = MemberMatrix(Int(slot[].unit_rows[u].unsafe_ptr()), 1, len(slot[].unit_rows[u]), MEMBER_I32)
        else:
            _bag_samples_view(slot, u)
            call[].dst = MemberMatrix(Int(slot[].row_iota.unsafe_ptr()), 1 if len(slot[].row_iota) > 0 else 0,
                                      len(slot[].row_iota), MEMBER_I32)
    elif block >= META_BLOCK_BAG_FEATURES and _bag_kind(slot[].kind):
        # `estimators_features_` item u (lane p3-e0b): the unit's drawn columns, or every column
        var u = block - META_BLOCK_BAG_FEATURES
        var units = Int(slot[].scalar_words[META_SCALAR_BAG_UNITS]) if len(slot[].scalar_words) > META_SCALAR_BAG_UNITS else 0
        if u >= units:
            raise Error("IndexError: list index out of range (estimators_features_ has " + String(units) + " items)")
        if not slot[].batched and u < len(slot[].unit_cols) and len(slot[].unit_cols[u]) > 0:
            call[].dst = MemberMatrix(Int(slot[].unit_cols[u].unsafe_ptr()), 1, len(slot[].unit_cols[u]), MEMBER_I32)
        else:
            call[].dst = MemberMatrix(Int(slot[].feature_iota.unsafe_ptr()), 1, slot[].features, MEMBER_I32)
    elif block >= META_BLOCK_BAG_FEATURES and slot[].kind == META_OVO and len(slot[].more_codes) > 0:
        call[].dst = _ovo_pair_view(slot, block - META_BLOCK_BAG_FEATURES)  # lane w983: `pairwise_indices_`
    elif block == META_BLOCK_SEARCH and _search_kind(slot[].kind):
        call[].dst = MemberMatrix(Int(slot[].search_words.unsafe_ptr()), 1, len(slot[].search_words), MEMBER_F64)
    elif block == META_BLOCK_REFIT_TIME and _search_kind(slot[].kind):
        # lane w520-s5a: refit_time_ (0 x 0 with refit=False: scikit-learn's search then has no such attribute)
        var held = len(slot[].search_refit)
        call[].dst = MemberMatrix(Int(slot[].search_refit.unsafe_ptr()), 1 if held > 0 else 0, held, MEMBER_F64)
    elif block == META_BLOCK_SCORER and ((_search_kind(slot[].kind) and _search_scored(slot)) or (
            _rfe_kind(slot[].kind) and _rfe_mode(slot[].words) == RFE_MODE_CV)):
        if _search_kind(slot[].kind):
            slot[].scorer_words = _scorer_pack(slot)
        else:
            slot[].scorer_words = _rfecv_scorer(slot)
        call[].dst = MemberMatrix(Int(slot[].scorer_words.unsafe_ptr()), 1, len(slot[].scorer_words), MEMBER_F64)
    elif block == META_BLOCK_UNION_WORDS and slot[].kind == META_COLUMNS:
        # lane w28-compose: the entry words with the fit's resolved columns by name
        call[].dst = MemberMatrix(Int(slot[].words.unsafe_ptr()), 1, len(slot[].words), MEMBER_F64)
    elif block == META_BLOCK_UNION_SPARSE and slot[].kind == META_COLUMNS and len(slot[].words) > 0:
        call[].dst = MemberMatrix(Int(slot[].words.unsafe_ptr()) + 8 * (len(slot[].words) - 1), 1, 1, MEMBER_F64)
    elif block == META_BLOCK_FOLDS and _search_kind(slot[].kind):
        call[].dst = MemberMatrix(Int(slot[].fold_words.unsafe_ptr()), 1 if len(slot[].fold_words) > 0 else 0,
                                  len(slot[].fold_words), MEMBER_I64)
    elif block == META_BLOCK_RFE and _rfe_kind(slot[].kind):
        call[].dst = MemberMatrix(Int(slot[].rfe_words.unsafe_ptr()), 1, len(slot[].rfe_words), MEMBER_F64)
    elif block == META_BLOCK_RFE_TAIL and _rfe_kind(slot[].kind) and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # lane w550-a2: the selector's fitted tail (threshold_, RFECV's table, n_features_to_select_), by name only
        if slot[].rfe_door_at == META_RFE_DOOR_MASK:
            raise Error(slot[].rfe_door.copy())  # threshold_ reads the refused threshold (lane w550-a2a)
        var held = len(slot[].rfe_tail)
        if slot[].adopts == META_ADOPTS_SELECT:
            held = min(held, 1)  # lane w931a: threshold_ alone (the kept importances after it are the model file's)
        call[].dst = MemberMatrix(Int(slot[].rfe_tail.unsafe_ptr()), 1 if held > 0 else 0, held, MEMBER_F64)
    elif block == META_BLOCK_RFE_SUPPORT and _rfe_kind(slot[].kind):
        # lane p3-e1d SHARED NEED 1 (applied by lane p3-e0b)
        call[].dst = MemberMatrix(Int(slot[].rfe_support.unsafe_ptr()), 1, len(slot[].rfe_support), MEMBER_F32)
    elif block == META_BLOCK_RFE_RANKING and _rfe_kind(slot[].kind):
        call[].dst = MemberMatrix(Int(slot[].rfe_ranking.unsafe_ptr()), 1, len(slot[].rfe_ranking), MEMBER_F32)
    elif block == META_BLOCK_RFE_MASK and _rfe_kind(slot[].kind) and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # get_support() (lane lack-a2): the support words as bool bytes, once per ask (by name only)
        var d = len(slot[].rfe_support)
        slot[].rfe_mask = List[UInt8](length=d, fill=UInt8(0))
        for j in range(d):  # small-loop(the input columns, once per get_support)
            if slot[].rfe_support[j] != 0.0:
                slot[].rfe_mask[j] = UInt8(1)
        call[].dst = MemberMatrix(Int(slot[].rfe_mask.unsafe_ptr()), 1, d, MEMBER_U8)
    elif block == META_BLOCK_RFE_INDICES and _rfe_kind(slot[].kind) and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # get_support(indices=True) (lane lack-a2): the kept columns in ascending order, int64 (numpy's intp)
        var k = len(slot[].rfe_columns)
        slot[].rfe_indices = List[Int64](capacity=k)
        for j in range(k):  # small-loop(the kept columns, once per get_support)
            slot[].rfe_indices.append(Int64(slot[].rfe_columns[j]))
        call[].dst = MemberMatrix(Int(slot[].rfe_indices.unsafe_ptr()), 1 if k > 0 else 0, k, MEMBER_I64)
    elif block == META_BLOCK_BATCHED and _bag_kind(slot[].kind) and slot[].batched:
        # lane META-SAVE: THE BATCHED ROUTE's mark (one word; its IMPORT reads none of it): the scalars' first word
        call[].dst = MemberMatrix(Int(slot[].scalar_words.unsafe_ptr()), 1, 1, MEMBER_F64)
    elif block == META_BLOCK_OUT_CLASSES and slot[].kind == META_MULTI_CLASSIFIER:
        # lane META-SAVE: each output's class count (an Int is an int64 word)
        call[].dst = MemberMatrix(Int(slot[].out_classes.unsafe_ptr()), 1 if len(slot[].out_classes) > 0 else 0,
                                  len(slot[].out_classes), MEMBER_I64)
    elif block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalar_words.unsafe_ptr()), 1, len(slot[].scalar_words), MEMBER_F64)
    elif _more_kind(slot[].kind) and block >= META_BLOCK_MORE and block <= META_BLOCK_CHAIN_METHOD:
        _export_more(slot, call, block)  # lane w550-a7: THE MORE KINDS' fitted words and attribute views
    else:
        raise Error("member ABI: a meta member has no fitted-state block " + String(block))


def _walk_blocks(slot: _SlotPtr) -> List[Int]:
    """THE RESTORE WALK of a fitted META state (lane META-SAVE): the names of the blocks its EXPORT by index answers,
    in the order its IMPORT takes them back (the last with MEMBER_IMPORT_DONE and the class count): the nested states
    (`META_BLOCK_NESTED`) first, then the kind's own fitted words (a search's tables, an RFE's selection, a vote's or a
    stack's widths, an AdaBoost's weights, a calibrated's pairs; a Bagging's batched mark when it took THE BATCHED
    ROUTE, its draws and its out-of-bag outputs; a MultiOutputClassifier's unit classes and per-output class counts),
    then MEMBER_BLOCK_SCALARS (the fitted feature count and a Bagging's batched words: an import kept 0 before).
    Indexes 0 and 1 name what they named before (a bag's out-of-bag outputs stay index 2 unless it is batched).
    Pure; once per export by index (a save, a set_params carry)."""
    var kind = slot[].kind
    var names: List[Int] = [META_BLOCK_NESTED]
    if _search_kind(kind):
        names.append(META_BLOCK_SEARCH)
        if len(slot[].search_refit) > 0:
            names.append(META_BLOCK_REFIT_TIME)  # lane w520-s5a: refit_time_ of a refitted search
        if _search_scored(slot):
            names.append(META_BLOCK_SCORER)  # lane w720: the scorer its score calls
    elif _rfe_kind(kind):
        names.append(META_BLOCK_RFE)
        if _rfe_mode(slot[].words) == RFE_MODE_CV and (len(slot[].base_plans) > 1 or len(slot[].scorer_words) > 0):
            names.append(META_BLOCK_SCORER)
    elif _more_kind(kind):
        # lane w550-a7: THE MORE KINDS' fitted words, and SelfTrainingClassifier's codes
        names.append(META_BLOCK_MORE)
        if kind == META_SELF_TRAINING or len(slot[].more_codes) > 0:
            names.append(META_BLOCK_MORE_CODES)  # (lane w983: or the rows of a OneVsOne's pairs)
        if len(slot[].fitted_labels) > 0:
            # lane w971: a OneVsOne's frozen classifier's classes, read by value; the labels a self-training's codes name
            names.append(META_BLOCK_PREFIT_LABELS)
    elif not _unit_kind(kind):
        names.append(META_BLOCK_WIDTHS)
        if len(slot[].fitted_labels) > 0:
            # lane w931: a StackingClassifier(cv='prefit')'s bases' classes; lane w971: a vote's and a stack's frozen
            # classifiers' that are read by value
            names.append(META_BLOCK_PREFIT_LABELS)
        if kind == META_COLUMNS:
            names.append(META_BLOCK_UNION_WORDS)  # lane w28-compose: the fit's resolved columns by name
    elif _ada_kind(kind):
        names.append(META_BLOCK_ADA)
    elif kind == META_CALIBRATED:
        names.append(META_BLOCK_CAL)
    elif _bag_kind(kind):
        if slot[].batched:
            names.append(META_BLOCK_BATCHED)
        names.append(META_BLOCK_DRAWS)
        names.append(META_BLOCK_OOB)
    elif kind == META_MULTI_CLASSIFIER:
        names.append(META_BLOCK_DRAWS)
        names.append(META_BLOCK_OUT_CLASSES)
    names.append(MEMBER_BLOCK_SCALARS)
    return names^


def _import_cal(slot: _SlotPtr, words: _F64P, count: Int) raises:
    """IMPORT `META_BLOCK_CAL` (`_unit_views`' layout): each pair's held
    classes and calibrators."""
    var bad = String("member ABI: a CalibratedClassifierCV member's pair words are malformed")
    if count < 1:
        raise Error(bad)
    var pairs = Int(words[unsafe_offset=0])
    if pairs < 0 or pairs > count:
        raise Error(bad)  # lane META-SAVE: a hostile count never sizes a list (each pair takes words)
    var at = 1
    slot[].unit_held = List[List[Int32]](capacity=pairs)
    slot[].cal_iso = List[Bool]()
    slot[].cal_a = List[Float64]()
    slot[].cal_b = List[Float64]()
    slot[].cal_m = List[Int]()
    slot[].cal_kx = List[List[Float64]]()
    slot[].cal_ky = List[List[Float64]]()
    slot[].pair_first = List[Int](capacity=pairs)
    slot[].pair_count = List[Int](capacity=pairs)
    for _ in range(pairs):  # driver-loop: over the pairs
        if at >= count:
            raise Error(bad)
        var h = Int(words[unsafe_offset=at])
        at += 1
        if h < 0 or at + h + 1 > count:  # lane META-SAVE: a negative count refused too
            raise Error(bad)
        var held = List[Int32](capacity=h)
        for c in range(h):  # small-loop(a pair's held classes)
            held.append(Int32(Int(words[unsafe_offset=at + c])))
        at += h
        slot[].unit_held.append(held^)
        var cals = Int(words[unsafe_offset=at])
        at += 1
        if cals < 0 or cals > count:  # lane META-SAVE
            raise Error(bad)
        slot[].pair_first.append(len(slot[].cal_iso))
        slot[].pair_count.append(cals)
        for _ in range(cals):  # driver-loop: over the pair's calibrators
            if at + 4 > count:
                raise Error(bad)
            slot[].cal_iso.append(words[unsafe_offset=at] != 0.0)
            slot[].cal_a.append(words[unsafe_offset=at + 1])
            slot[].cal_b.append(words[unsafe_offset=at + 2])
            var m = Int(words[unsafe_offset=at + 3])
            at += 4
            if m < 0 or at + 2 * m > count:
                raise Error(bad)
            slot[].cal_m.append(m)
            var kx = List[Float64](capacity=m)
            var ky = List[Float64](capacity=m)
            for q in range(m):  # small-loop(one calibrator's knots)
                kx.append(words[unsafe_offset=at + q])
            for q in range(m):  # small-loop(one calibrator's knots)
                ky.append(words[unsafe_offset=at + m + q])
            at += 2 * m
            slot[].cal_kx.append(kx^)
            slot[].cal_ky.append(ky^)


def _import_draws(slot: _SlotPtr, words: _I32P, count: Int) raises:
    """IMPORT `META_BLOCK_DRAWS` (`_unit_views`' layout): each member's
    feature subset, held classes and out-of-bag rows."""
    var bad = String("member ABI: a Bagging member's draw words are malformed")
    if count < 1:
        raise Error(bad)
    var units = Int(words[unsafe_offset=0])
    if units < 0 or units > count or count < 2:
        raise Error(bad)  # lane META-SAVE: a hostile count never sizes a list (each unit takes four words)
    var rows = Int(words[unsafe_offset=1])  # lane w22-meta: the fit's row count (`estimators_samples_` of an every-row unit)
    if rows < 0:
        raise Error(bad)
    slot[].sample_rows = rows
    var at = 2
    slot[].unit_cols = List[List[Int32]](capacity=units)
    slot[].unit_held = List[List[Int32]](capacity=units)
    slot[].unit_oob = List[List[Int32]](capacity=units)
    slot[].unit_rows = List[List[Int32]](capacity=units)
    for _ in range(units):  # driver-loop: over the member estimators
        for part in range(4):  # small-loop(a member's four runs: columns, held classes, out-of-bag rows, in-bag rows)
            if at >= count:
                raise Error(bad)
            var c = Int(words[unsafe_offset=at])
            at += 1
            if c < 0 or at + c > count:
                raise Error(bad)
            var run = List[Int32](capacity=c)
            for j in range(c):  # small-loop(one run of words)
                run.append(words[unsafe_offset=at + j])
            at += c
            if part == 0:
                slot[].unit_cols.append(run^)
            elif part == 1:
                slot[].unit_held.append(run^)
            elif part == 2:
                slot[].unit_oob.append(run^)
            else:
                slot[].unit_rows.append(run^)
    # lane w24-audit: THE BATCHED ROUTE's row weights, the trailing run `_unit_views` writes only when it has some
    slot[].batch_weights = List[Float32]()
    if at < count:
        var c = Int(words[unsafe_offset=at])
        at += 1
        if c < 0 or at + c != count:
            raise Error(bad)
        slot[].batch_weights = List[Float32](capacity=c)
        for j in range(c):  # small-loop(the forest's row weights, once per restore)
            slot[].batch_weights.append(bitcast[DType.float32](words[unsafe_offset=at + j]))


def _import_unit_classes(slot: _SlotPtr, words: _I32P, count: Int) raises:
    """IMPORT `META_BLOCK_DRAWS` of a MultiOutputClassifier (lane META-SAVE; `_unit_views`' layout THE UNIT CLASSES):
    units, then per unit its held count and class codes (0: every class of its output)."""
    var bad = String("member ABI: a MultiOutputClassifier member's unit class words are malformed")
    if count < 1:
        raise Error(bad)
    var units = Int(words[unsafe_offset=0])
    if units < 0 or units > count:
        raise Error(bad)
    var at = 1
    slot[].unit_held = List[List[Int32]](capacity=units)
    for _ in range(units):  # driver-loop: over the outputs' units
        if at >= count:
            raise Error(bad)
        var c = Int(words[unsafe_offset=at])
        at += 1
        if c < 0 or at + c > count:
            raise Error(bad)
        var held = List[Int32](capacity=c)
        for j in range(c):  # small-loop(a unit's held classes)
            held.append(words[unsafe_offset=at + j])
        at += c
        slot[].unit_held.append(held^)


def _import(slot: _SlotPtr, call: _CallPtr) raises:
    if call[].block == META_BLOCK_NESTED:
        var count = call[].x.rows * call[].x.cols
        # lane w550-a7: THE MORE KINDS hold one unit per fitted clone of their base, as the unit kinds
        var unit = _unit_kind(slot[].kind) or _more_kind(slot[].kind)
        var wrong = count < 1 if unit else count != len(slot[].plans)
        if _search_kind(slot[].kind) or _rfe_kind(slot[].kind) or slot[].kind == META_FROZEN:
            wrong = count != 1  # the refitted best only; an RFE's final estimator; a FrozenEstimator's estimator
        # a Pipeline of passthrough steps holds no nested state (lane w25-pipeline): its empty list is whole; nor does
        # a SequentialFeatureSelector (lane w550-a2: scikit-learn's keeps no fitted estimator); an OutputCodeClassifier
        # whose every code column is constant fits no unit (lane w550-a7)
        var sequential = _rfe_kind(slot[].kind) and _rfe_mode(slot[].words) == RFE_MODE_SEQUENTIAL
        wrong = wrong or sequential  # (it holds none: a file that hands it one is refused)
        var none_held = ((_pipe_kind(slot[].kind) and len(slot[].plans) == 0 and count == 0)
                         or (sequential and count == 0)
                         or (slot[].kind == META_ECOC and count == 0))
        if not none_held and (wrong or call[].x.dtype != MEMBER_I64 or call[].x.data == 0):
            raise Error("member ABI: a meta member imports one int64 state handle per member")
        if _refused_first(slot):
            # (lane w610a) a state NEW made on a plan the door refused first holds no base plan and no member (its NEW
            # returns before them): a model file whose saved settings the admission refuses again raises the door's
            # own words here, as that state's FIT would, before any nested state is taken (was a segfault in
            # `_expand`, which indexed the empty base plans: parity_a_members_check_suite at f3d45a9a58)
            raise Error(slot[].refusal.copy())
        _drop_states(slot)
        if unit:
            _expand(slot, count)
        elif _rfe_kind(slot[].kind):
            # lane w696b: AN RFE KIND'S FITTED PLANS ARE ITS FINAL ESTIMATOR'S ALONE, as its fits keep them (`_rfe_keep`;
            # `_fit_sequential`'s none), not the plans it was admitted with: a RFECV / SequentialFeatureSelector made by name
            # is admitted with its cross-validation carrier beside its estimator (two plans), so the completing import
            # counted two plans against RFECV's one state and SequentialFeatureSelector's none and refused every saved
            # one ("a meta member import needs its nested states"). One plan copied, once per restore
            slot[].plans = List[MemberPlan]()
            slot[].masks = List[Int]()
            if count == 1:
                slot[].plans.append(slot[].base_plans[0].copy())
                slot[].masks.append(slot[].base_masks[0])
        var words = _I64P(unsafe_from_address=call[].x.data)
        slot[].states = List[Int](length=count, fill=0)
        for u in range(count):  # driver-loop: over the nested members (their imported states change owner)
            slot[].states[u] = Int(words[unsafe_offset=u])
    elif call[].block == META_BLOCK_WIDTHS and not _unit_kind(slot[].kind):
        var count = call[].x.rows * call[].x.cols
        if count != len(slot[].stack_kinds) or (count > 0 and (call[].x.dtype != MEMBER_I64 or call[].x.data == 0)):
            raise Error("member ABI: a stacking member imports one int64 width per stacked member")
        var words = _I64P(unsafe_from_address=call[].x.data)
        slot[].widths = List[Int](length=count, fill=0)
        slot[].total = 0
        for j in range(count):  # driver-loop: over the stacked members
            slot[].widths[j] = Int(words[unsafe_offset=j])
            slot[].total += slot[].widths[j]
    elif call[].block == META_BLOCK_CAL and slot[].kind == META_CALIBRATED:
        if call[].x.dtype != MEMBER_F64 or call[].x.data == 0:
            raise Error("member ABI: a CalibratedClassifierCV member imports its pairs as float64 words")
        _import_cal(slot, _F64P(unsafe_from_address=call[].x.data), call[].x.rows * call[].x.cols)
    elif call[].block == META_BLOCK_DRAWS and _bag_kind(slot[].kind):
        if call[].x.dtype != MEMBER_I32 or call[].x.data == 0:
            raise Error("member ABI: a Bagging member imports its draws as int32 words")
        _import_draws(slot, _I32P(unsafe_from_address=call[].x.data), call[].x.rows * call[].x.cols)
    elif call[].block == META_BLOCK_DRAWS and slot[].kind == META_MULTI_CLASSIFIER:
        # lane META-SAVE: THE UNIT CLASSES (`_unit_views`' layout), exported by the walk and refused here before
        if call[].x.dtype != MEMBER_I32 or call[].x.data == 0:
            raise Error("member ABI: a MultiOutputClassifier member imports its unit classes as int32 words")
        _import_unit_classes(slot, _I32P(unsafe_from_address=call[].x.data), call[].x.rows * call[].x.cols)
    elif call[].block == META_BLOCK_OUT_CLASSES and slot[].kind == META_MULTI_CLASSIFIER:
        # lane META-SAVE: each output's class count, read at MEMBER_IMPORT_DONE when the call carries none
        var count = call[].x.rows * call[].x.cols
        if count > 0 and (call[].x.dtype != MEMBER_I64 or call[].x.data == 0):
            raise Error("member ABI: a MultiOutputClassifier member imports its class counts as int64 words")
        var words = _I64P(unsafe_from_address=call[].x.data)
        slot[].out_classes = List[Int](capacity=count)
        for j in range(count):  # small-loop(the outputs)
            if Int(words[unsafe_offset=j]) < 1:
                raise Error("member ABI: a MultiOutputClassifier member's class count is not positive")
            slot[].out_classes.append(Int(words[unsafe_offset=j]))
    elif call[].block == META_BLOCK_OOB and _bag_kind(slot[].kind):
        # lane META-SAVE: the out-of-bag outputs and score (exported by the walk since lane mf-meta3b, refused here
        # before: every Bagging restore stopped at its third block). Empty: the fit had oob_score=False
        var count = call[].x.rows * call[].x.cols
        if count > 0 and (call[].x.dtype != MEMBER_F64 or call[].x.data == 0):
            raise Error("member ABI: a Bagging member imports its out-of-bag outputs as float64 words")
        var words = _F64P(unsafe_from_address=call[].x.data)
        slot[].oob_words = List[Float64](capacity=count)
        for i in range(count):  # driver-loop: over the out-of-bag words (once per restore)
            slot[].oob_words.append(words[unsafe_offset=i])
    elif call[].block == MEMBER_BLOCK_SCALARS:
        # lane META-SAVE: the fitted feature count (an import kept 0: estimators_features_ of an every-column unit
        # answered no columns) and a Bagging's batched max_samples and bin words; classes come with MEMBER_IMPORT_DONE
        var count = call[].x.rows * call[].x.cols
        if count < 2 or call[].x.dtype != MEMBER_F64 or call[].x.data == 0:
            raise Error("member ABI: a meta member imports its scalars as float64 words [features, classes, ...]")
        var words = _F64P(unsafe_from_address=call[].x.data)
        if words[unsafe_offset=0] < 0.0 or words[unsafe_offset=0] > 1.0e15:
            raise Error("member ABI: a meta member's fitted feature count is out of range")
        slot[].features = Int(words[unsafe_offset=0])
        if _bag_kind(slot[].kind) and count > 4:
            slot[].batch_fraction = words[unsafe_offset=3]
            slot[].batch_bins = Int(words[unsafe_offset=4])
            if count >= META_SCALAR_BAG_WORDS:
                slot[].batch_seed = (Int(words[unsafe_offset=META_SCALAR_BAG_SEED]) << 32) + Int(
                    words[unsafe_offset=META_SCALAR_BAG_SEED + 1])
            else:  # (a file written before the seed was kept: its forest's is its parameters')
                slot[].batch_seed = seed_of_word(slot[].words[META_BAG_SEED])
    elif call[].block == META_BLOCK_SEARCH and _search_kind(slot[].kind):
        if call[].x.dtype != MEMBER_F64 or call[].x.data == 0:
            raise Error("member ABI: a search member imports its words as float64 words")
        _import_search(slot, _F64P(unsafe_from_address=call[].x.data), call[].x.rows * call[].x.cols)
    elif call[].block == META_BLOCK_REFIT_TIME and _search_kind(slot[].kind):
        # lane w520-s5a: the saved refit_time_ (one float64 word)
        if call[].x.dtype != MEMBER_F64 or call[].x.data == 0 or call[].x.rows * call[].x.cols != 1:
            raise Error("member ABI: a search member imports its refit_time_ as one float64 word")
        slot[].search_refit = List[Float64]()
        slot[].search_refit.append(_F64P(unsafe_from_address=call[].x.data)[unsafe_offset=0])
    elif call[].block == META_BLOCK_SCORER and (_search_kind(slot[].kind) or _rfe_kind(slot[].kind)):
        # lane w720: the saved fit's scorer (`_scorer_pack`)
        var count = call[].x.rows * call[].x.cols
        if call[].x.dtype != MEMBER_F64 or call[].x.data == 0 or count < 1:
            raise Error("member ABI: a meta member imports its scorer as float64 words")
        var words = _F64P(unsafe_from_address=call[].x.data)
        var packed = List[Float64](capacity=count)
        for i in range(count):  # small-loop(the scorer's words, once per restore)
            packed.append(words[unsafe_offset=i])
        if _search_kind(slot[].kind):
            _scorer_take(slot, packed, slot[].plans[0].route.device)
        else:
            slot[].scorer_words = packed^
    elif call[].block == META_BLOCK_UNION_WORDS and slot[].kind == META_COLUMNS:
        # lane w28-compose: the saved entry words (the fit's resolved columns by name), of the admitted words' length
        var count = call[].x.rows * call[].x.cols
        if call[].x.dtype != MEMBER_F64 or call[].x.data == 0 or count != len(slot[].words):
            raise Error("member ABI: a ColumnTransformer member imports its entry words as float64 words of its "
                        + "admitted length")
        var words = _F64P(unsafe_from_address=call[].x.data)
        for i in range(count):  # small-loop(the entry words)
            slot[].words[i] = words[unsafe_offset=i]
    elif call[].block == META_BLOCK_RFE and _rfe_kind(slot[].kind):
        if call[].x.dtype != MEMBER_F64 or call[].x.data == 0:
            raise Error("member ABI: an RFE member imports its words as float64 words")
        _import_rfe(slot, _F64P(unsafe_from_address=call[].x.data), call[].x.rows * call[].x.cols)
    elif call[].block == META_BLOCK_ADA and _ada_kind(slot[].kind):
        if call[].x.dtype != MEMBER_F64 or call[].x.data == 0:
            raise Error("member ABI: an AdaBoost member imports its weights and errors as float64 words")
        _import_ada(slot, _F64P(unsafe_from_address=call[].x.data), call[].x.rows * call[].x.cols)
    elif call[].block == META_BLOCK_BATCHED and _bag_kind(slot[].kind):
        # THE BATCHED ROUTE: the one imported state is the batched forest's
        # (after META_BLOCK_NESTED; no draws follow).
        if len(slot[].states) != 1 or len(slot[].base_plans) != 2:
            raise Error("member ABI: a batched Bagging member imports one forest state, admitted batched")
        slot[].plans = [slot[].base_plans[1].copy()]
        slot[].masks = [slot[].base_masks[1]]
        slot[].batched = True
        slot[].unit_held = [List[Int32]()]
        slot[].unit_cols = [List[Int32]()]
        slot[].unit_oob = [List[Int32]()]
    elif call[].block == META_BLOCK_MORE and _more_kind(slot[].kind):
        # lane w550-a7: THE MORE KINDS' fitted words (empty for a kind that keeps none)
        var count = call[].x.rows * call[].x.cols
        if count > 0 and (call[].x.dtype != MEMBER_F64 or call[].x.data == 0):
            raise Error("member ABI: a " + _name(slot[].kind) + " member imports its fitted words as float64 words")
        var words = _F64P(unsafe_from_address=call[].x.data)
        slot[].more_words = List[Float64](capacity=count)
        for i in range(count):  # small-loop(the fitted words, once per restore)
            slot[].more_words.append(words[unsafe_offset=i])
    elif call[].block == META_BLOCK_PREFIT_LABELS and _labels_block_members(slot) > 0:
        # lane w931: the classes of a StackingClassifier(cv='prefit')'s bases (`_prefit_labels_out`'s words); lane w971:
        # those of the frozen classifiers a vote, a stack or a OneVsOne reads by value
        var count = call[].x.rows * call[].x.cols
        if count > 0 and (call[].x.dtype != MEMBER_I64 or call[].x.data == 0):
            raise Error("member ABI: a " + _name(slot[].kind) + " member imports its estimators' classes as int64 words")
        _prefit_labels_in(slot, _I64P(unsafe_from_address=call[].x.data), count)
    elif call[].block == META_BLOCK_ADOPT and slot[].kind != META_FROZEN:
        # lane w931, THE ADOPTION of every form that keeps its copies apart (`_prefit_adopt`). A plan the door refused
        # first adopts nothing: its FIT raises the door's words
        if _refused_first(slot):
            return
        if slot[].adopts == META_ADOPTS_NONE:
            if _rfe_kind(slot[].kind) and slot[].rfe_door.byte_length() > 0:
                raise Error(slot[].rfe_door.copy())  # a selector's refused parameter, in its fit's words
            raise Error("member ABI: a " + _name(slot[].kind) + " member adopts no fitted estimator")
        _prefit_adopt(slot, call)
        return
    elif call[].block == META_BLOCK_ADOPT:
        # audit w550-a7a, THE ADOPTION (core/meta_words.mojo META_BLOCK_ADOPT; core/member_host_params.mojo
        # `member_host_adopt_fitted`): the C state handle of a fitted estimator, copied ONCE here as this state's own by the
        # one walk of every fitted copy: a FrozenEstimator's one unit (its scalars and DONE follow)
        if (call[].x.rows * call[].x.cols != 1 or call[].x.dtype != MEMBER_I64 or call[].x.data == 0
                or call[].class_counts == 0):
            raise Error("member ABI: a " + _name(slot[].kind) + " member adopts one int64 state handle and its class count")
        var given = member_state_find_held(Int(_I64P(unsafe_from_address=call[].x.data)[unsafe_offset=0]))
        var plan = given[].plan.copy()
        if plan.family != MEMBER_FAMILY_ENSEMBLE and len(given[].record.words) > 0:
            # lane w696: a LEAF state's construction words are its record's (what its NEW read: core/member_host_door.mojo
            # `_new_made` calls NEW with them and keeps them in `record.words`); its plan holds only the route's words, so
            # NEW over `given[].plan` refused every leaf ("a logistic member takes ten parameters": FrozenEstimator of a
            # fitted LogisticRegression). The same reading as ensemble/meta_admit.mojo `meta_nested_of_state` and
            # model_selection/msel_cv_entry.mojo `_asked_plan`; a META's plan keeps its admitted words. Once per adoption
            plan.params = given[].record.words.copy()
        # audit w934a: the fit's class count, which the completing import of a LinearSVC, a recurrent classifier .. reads (a
        # state made by name keeps none in its plan: "a fitted LinearSVC state needs its class count")
        plan.classes = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].class_counts)[unsafe_offset=0]
        plan.class_counts = meta_output_counts(given[].record.labels)  # (lane w1001: or each output's)
        var made = member_new(plan)
        try:
            meta_fitted_copy_late(plan, given[].state, plan, made.state)
        except error:
            member_free(plan, made)
            raise Error(state_copy_refusal(_name(slot[].kind), given[].record.name, String(error)))
        _drop_states(slot)
        _expand(slot, 1)
        slot[].plans[0].class_counts = plan.class_counts.copy()
        slot[].states = List[Int](length=1, fill=made.state)
        return
    elif call[].block == META_BLOCK_MORE_CODES and (slot[].kind == META_SELF_TRAINING or slot[].kind == META_OVO):
        var count = call[].x.rows * call[].x.cols
        if count > 0 and (call[].x.dtype != MEMBER_I32 or call[].x.data == 0):
            raise Error("member ABI: a " + _name(slot[].kind) + " member imports its codes as int32 words")
        slot[].more_codes = List[Int32](length=count, fill=Int32(0))
        if count > 0:
            unsafe_memcpy(dest=slot[].more_codes.unsafe_ptr(), src=_I32P(unsafe_from_address=call[].x.data), count=count)
    elif call[].block != 0 or call[].flags != MEMBER_IMPORT_DONE:
        raise Error("member ABI: a meta member has no fitted-state block " + String(call[].block))
    if call[].flags == MEMBER_IMPORT_DONE:
        var kind = slot[].kind
        # (a SequentialFeatureSelector keeps no estimator: its import holds no nested state, lane w696b)
        var holds_none = (_pipe_kind(kind) or kind == META_ECOC
                          or (_rfe_kind(kind) and _rfe_mode(slot[].words) == RFE_MODE_SEQUENTIAL))
        if len(slot[].states) != len(slot[].plans) or (len(slot[].states) == 0 and not holds_none):
            raise Error("member ABI: a meta member import needs its nested states")
        if _more_kind(kind):
            _import_more_done(slot, call)  # lane w550-a7: THE MORE KINDS (their units' class counts, their words)
            return
        if _stack_kind_code(kind) and len(slot[].widths) != len(slot[].stack_kinds):
            raise Error("member ABI: a stacking member import needs its widths")
        if kind == META_CALIBRATED and len(slot[].pair_first) != len(slot[].states):
            raise Error("member ABI: a CalibratedClassifierCV member import needs one pair per member")
        if _bag_kind(kind) and len(slot[].unit_cols) != len(slot[].states):
            raise Error("member ABI: a Bagging member import needs one draw per member")
        if _bag_kind(kind) and slot[].features > 0:
            # audit deleted-doors-audit (table re-read G1 row 7): each imported feature subset's columns within the
            # fitted features, in the deleted door's words (old bindings/member_ensemble_boundary_door.mojo:2608-2612);
            # no successor checked them, so a loaded / C-given state with a column out of range was gathered from
            # outside X. Once per restore over the subsets' words (never on a fit or a query)
            var n_features = slot[].features
            for u in range(len(slot[].unit_cols)):  # driver-loop: over the member estimators (once per restore)
                for j in range(len(slot[].unit_cols[u])):  # small-loop(a member's feature subset)
                    var column = Int(slot[].unit_cols[u][j])
                    if column < -n_features or column >= n_features:
                        raise Error("IndexError: index " + String(column) + " is out of bounds for axis 1 with size "
                                    + String(n_features))
                    if column < 0:
                        raise Error("ValueError: mojolearn: a Bagging member's feature subset holds a negative column")
        if _bag_kind(kind):
            # lane w22-meta: each imported in-bag row list (`estimators_samples_`) within the fit's rows; once per
            # restore over the lists' words
            for u in range(len(slot[].unit_rows)):  # driver-loop: over the member estimators (once per restore)
                for i in range(len(slot[].unit_rows[u])):  # small-loop(a member's in-bag rows)
                    var row = Int(slot[].unit_rows[u][i])
                    if row < 0 or row >= slot[].sample_rows:
                        raise Error("member ABI: a Bagging member's in-bag row " + String(row) + " is outside its "
                                    + String(slot[].sample_rows) + " fitted rows")
        if kind == META_OVR and len(slot[].states) != (1 if call[].classes == 2 else call[].classes):
            raise Error("member ABI: a OneVsRestClassifier member import needs one member per class (one for two)")
        # AdaBoost's predicts read one weight per member (the door's `IndexError` otherwise).
        if _ada_kind(kind) and len(slot[].ada_alphas) < len(slot[].states):
            raise Error("member ABI: an AdaBoost member import needs one weight per round member")
        if _search_kind(kind) and len(slot[].search_words) == 0:
            raise Error("member ABI: a search member import needs its search words")
        # (lane w696b: the support, one word per fitted feature, says the words came; the kept columns may be none for a
        # SelectFromModel or a SequentialFeatureSelector, `_import_rfe`, whose saved state was refused here)
        if _rfe_kind(kind) and len(slot[].rfe_support) == 0:
            raise Error("member ABI: an RFE member import needs its fitted words")
        if _rfe_kind(kind) and len(slot[].states) > 0:
            # The final estimator's plan: the rounds' plan with the importance word cleared, as its fit made it.
            slot[].plans = [rfe_final_plan(slot[].base_plans[0], slot[].words[META_RFE_IMPORTANCE_WORD] != 0.0)]
        var counts = List[Int]()
        if call[].class_counts != 0:
            var given = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].class_counts)
            for j in range(len(slot[].states) if _multi_kind(kind) else 0):  # small-loop(the outputs' class counts)
                # (core/member_meta_archive.mojo: a closing 0 ends the counts a file holds; nothing past it is read)
                if given[unsafe_offset=j] < 1:
                    raise Error("ValueError: a saved several-output model names fewer class counts than outputs")
                counts.append(given[unsafe_offset=j])
        elif kind == META_MULTI_CLASSIFIER:
            counts = slot[].out_classes.copy()  # lane META-SAVE: META_BLOCK_OUT_CLASSES of the walk (empty: none)
        if kind == META_MULTI_CLASSIFIER and len(counts) != len(slot[].states):
            raise Error("member ABI: a MultiOutputClassifier member import needs each output's class count")
        slot[].out_classes = counts.copy()
        slot[].classes = call[].classes if _classifier_kind(kind) and not _multi_kind(kind) else 0
        for u in range(len(slot[].plans)):  # driver-loop: over the nested members (their class count)
            var classes = slot[].classes
            if kind == META_OVR:
                classes = 2
            elif (kind == META_CALIBRATED or kind == META_BAG_CLASSIFIER) and u < len(slot[].unit_held):
                # (a batched forest's one held list is empty: every class)
                classes = _held_classes(slot[].unit_held[u], slot[].classes)
            elif kind == META_MULTI_CLASSIFIER:
                classes = counts[u]
            elif _pipe_kind(kind) and (slot[].masks[u] & MEMBER_CAN_CLASSIFIER) == 0:
                classes = 0  # lane w25-pipeline: a Pipeline's transformer steps take no class count (`_fit_pipe`)
            slot[].plans[u].classes = classes
        if slot[].adopts == META_ADOPTS_BASES and len(slot[].fitted_counts) == len(slot[].stack_kinds) + 1:
            for u in range(len(slot[].stack_kinds)):  # small-loop(the prefit bases: each its own class count)
                slot[].plans[u].classes = slot[].fitted_counts[u]
        # SAFE INPUT, as below: the class codes a hard vote and a stack's final estimator, the last list, read a frozen
        # classifier's answers as (lane w971)
        var first = 0 if kind == META_VOTE_CLASSIFIER else len(slot[].stack_kinds)
        for u in range(first, len(slot[].fitted_labels)):  # small-loop(once per import)
            if len(slot[].fitted_labels[u]) > 0 and not frozen_codes_counted(slot[].fitted_labels[u][0], slot[].classes):
                raise Error("ValueError: mojolearn: a " + _name(kind) + " member's estimator answers classes the fit has "
                            + "not; the state is damaged")
        _nested_outputs(slot)
        # SAFE INPUT (w463a, rules 4 and 6): a member's held class codes (Bagging's and CalibratedClassifierCV's
        # `unit_held`, MultiOutputClassifier's per output) are the file's or the C caller's words, and predict uses
        # them as columns of its k-wide rows (Bagging's `class_cols` and code gather, the calibrated placement) with no
        # bound of its own: each code is proven in [0, k) of its output, and a Bagging member's probability columns
        # within its held list (each column reads one held code). Once per import, over the members.
        for u in range(len(slot[].unit_held)):  # driver-loop: over the members (once per import)
            var held = len(slot[].unit_held[u])
            if held == 0:
                continue
            var k = counts[u] if kind == META_MULTI_CLASSIFIER and u < len(counts) else slot[].classes
            checked_indices[DType.int32](MutPointer[Int32, MutUntrackedOrigin](
                unsafe_from_address=Int(slot[].unit_held[u].unsafe_ptr())), held, 0, k,
                "a meta-estimator member's held class codes")
            if kind == META_BAG_CLASSIFIER and u < len(slot[].proba_cols) and slot[].proba_cols[u] > held:
                raise Error("ValueError: mojolearn: a Bagging member answers " + String(slot[].proba_cols[u])
                            + " probability columns and holds " + String(held) + " classes; the state is damaged")
        _unit_views(slot)
        slot[].fitted = True
        if slot[].adopts != META_ADOPTS_NONE:
            _prefit_from_fit(slot)  # lane w931: a loaded prefit form keeps its fitted estimators as the adopted ones


# ------------------------------------------------------------------ PACK reads


def meta_state_plans(state: Int) raises -> List[MemberPlan]:
    """PACK (the boundary): the nested plans of a META state, in member
    order (a stack's final last), copied. The state owns their states
    (`META_BLOCK_NESTED`)."""
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    return slot[].plans.copy()


def meta_state_words(state: Int) raises -> List[Float64]:
    """PACK (lane w28-compose): a META state's kind settings words (a union's entry words, a Pipeline's step words),
    copied. Once per get_feature_names_out of a composition."""
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    return slot[].words.copy()


def meta_state_words_set(state: Int, words: List[Float64]) raises:
    """THE FIT-TIME ADMISSION (lane w28-compose: a ColumnTransformer's columns by name resolved from the fit's feature
    names, ensemble/meta_admit_union.mojo `meta_columns_renew`): the state's kind words replaced, BEFORE its fit, by
    words of the same length. Once per such fit."""
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    if len(words) != len(slot[].words):
        raise Error("member ABI: a meta member's renewed kind words must keep their length")
    slot[].words = words.copy()


def meta_state_label_values(state: Int, var values: List[Float32]) raises:
    """THE FIT-TIME ADMISSION (lane w28-compose: a classifier Pipeline with a step that reads y as numbers,
    ensemble/meta_admit_pipeline.mojo `meta_pipe_renew`): the fit's label values by class code, written into the state
    BEFORE its fit (`_fit_pipe` hands them to the steps that read numbers). Once per such fit."""
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    slot[].pipe_label_values = values^


def meta_state_pipe_own(state: Int, var codes: List[Int32], classes: Int) raises:
    """THE FIT-TIME ADMISSION of a Pipeline whose last step is a FrozenEstimator of other classes than y's, one of whose
    other steps reads y (ensemble/meta_admit_pipeline.mojo `_pipe_frozen_renew`): y's own codes and class count, for those
    steps (`_pipe_step_codes`); 0 classes: the fit's are theirs. Once per such fit."""
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    slot[].pipe_own_codes = codes^
    slot[].pipe_own_classes = classes


def meta_state_nested_plan(state: Int, u: Int, family: Int, kind: Int) raises -> MemberPlan:
    """THE RESTORE OF A NESTED STATE (lane META-SAVE, core/member_meta_archive.mojo): the plan nested state `u` of an
    UNFITTED META state (made by name, before its IMPORT) is made on, for a saved nested state of member `family` and
    `kind`: a vote's or a stack's member u (`plans`); a unit kind's base (`base_plans[0]`; a MultiOutputClassifier
    admitted per output: output u's; THE BATCHED ROUTE's forest, `base_plans[1]`, when the saved state is of its
    family and kind); a search's one candidate; an RFE's estimator (the final plan's member and route). Its NEW words
    are the admission's: the caller replaces a leaf's with the saved ones (a nested META's name this state's own
    plan store clone and are kept). A saved family or kind the META does not hold there is refused in words (a
    hostile or foreign file never makes a state of another member). Once per nested state per load."""
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    var plan = MemberPlan()
    if len(slot[].base_plans) > 0:
        var at = 0
        if (_bag_kind(slot[].kind) and len(slot[].base_plans) == 2 and slot[].base_plans[1].family == family
                and slot[].base_plans[1].kind == kind):
            at = 1
        elif slot[].kind == META_MULTI_CLASSIFIER and len(slot[].base_plans) > 1:
            if u < 0 or u >= len(slot[].base_plans):
                raise Error("ValueError: mojolearn: the model bytes hold more outputs than this "
                    + _name(slot[].kind) + " was admitted with")
            at = u
        plan = slot[].base_plans[at].copy()
    else:
        if u < 0 or u >= len(slot[].plans):
            raise Error("ValueError: mojolearn: the model bytes hold nested member " + String(u) + ", this "
                + _name(slot[].kind) + " holds " + String(len(slot[].plans)))
        plan = slot[].plans[u].copy()
    if plan.family != family or plan.kind != kind:
        raise Error("ValueError: mojolearn: the model bytes hold nested member " + String(u) + " of member family "
            + String(family) + " kind " + String(kind) + "; this " + _name(slot[].kind) + " holds family "
            + String(plan.family) + " kind " + String(plan.kind) + " there")
    plan.classes = 0
    return plan^


def meta_state_nested_words(state: Int, words: List[List[Float64]]) raises:
    """THE RESTORE OF A NESTED STATE (lane META-SAVE), after the META state's IMPORT completed: each LEAF nested plan's
    NEW words are the saved ones (the words its state was made with and every call of it carries: a Bagging unit's
    seed, a search's best candidate, an RFE's final estimator), and the per-member outputs are asked again of the
    restored states (`_nested_outputs`). A nested META's plan keeps its words (they name this state's plan store
    clone). Refused in words when the counts differ. Once per load of a META state."""
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    _fitted(slot)
    if len(words) != len(slot[].plans):
        raise Error("ValueError: mojolearn: the model bytes hold " + String(len(words)) + " nested states; the restored "
            + _name(slot[].kind) + " holds " + String(len(slot[].plans)))
    for u in range(len(words)):  # small-loop(the nested members of one META, once per load)
        if slot[].plans[u].family != MEMBER_FAMILY_ENSEMBLE:
            slot[].plans[u].params = words[u].copy()
    _nested_outputs(slot)


# `MetaStateView` moved unchanged to core/meta_words.mojo (lane split-seams-a); imported above


def meta_state_view(state: Int) raises -> MetaStateView:
    """The fitted META state's `MetaStateView` (refused in the member's words when it is not fitted). Once per C
    attribute read."""
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    _fitted(slot)
    var view = MetaStateView()
    view.kind = slot[].kind
    view.plans = slot[].plans.copy()
    view.states = slot[].states.copy()
    view.held = slot[].unit_held.copy()
    view.bases = len(slot[].stack_kinds) if _stack_kind_code(slot[].kind) else 0
    view.batched = slot[].batched
    view.classes = slot[].classes
    if _bag_kind(slot[].kind) and len(slot[].words) > META_BAG_SEED:
        view.seed = seed_of_word(slot[].words[META_BAG_SEED])
    elif _ada_kind(slot[].kind) and len(slot[].words) > META_ADA_SEED:
        view.seed = seed_of_word(slot[].words[META_ADA_SEED])
    view.pair_first = slot[].pair_first.copy()
    view.pair_count = slot[].pair_count.copy()
    return view^


def meta_columns_output_bounds(state: Int) raises -> List[Int]:
    """ColumnTransformer.output_indices_ of the fitted META state `state` (lane w520-s5;
    ensemble/meta_union_run.mojo `union_output_bounds`): each entry's [start, stop) in transform's output, start then
    stop, in entry order (the remainder last). Refused before fit in the member's words. Once per attribute read."""
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    _fitted(slot)
    return union_output_bounds(slot[].plans, slot[].states, slot[].words, slot[].features)


def meta_state_folds(state: Int, var fold_train: List[List[Int32]], var fold_test: List[List[Int32]]) raises:
    """THE FIT-TIME ADMISSION (lane p3-e0b; core/meta_admit_named.mojo `meta_admit_renew`): a Stacking's or a
    CalibratedClassifierCV's cv given as explicit folds AFTER construction (mojolearn_estimator_folds), the typed
    int32 rows the Python UNPACK reads from a user's index list (`_user_folds`), written into the STATE before its
    FIT reads them (`_user_folds` checks them against the fit's rows in the door's words; the int cv and a splitter
    are then not read: the splitter spec is cleared). Once per fit of such a state; Python callers never call it."""
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    if len(fold_train) != len(fold_test):
        raise Error("member ABI: a meta member's user folds need a train and a test side each")
    slot[].fold_train = fold_train^
    slot[].fold_test = fold_test^
    slot[].split = MselSplitSpec()


def meta_state_cv_folds(state: Int, var fold_train: List[List[Int32]], var fold_test: List[List[Int32]]) raises:
    """`meta_state_folds` of a ClassifierChain, a RegressorChain or a TunedThresholdClassifierCV (lane w983: folds given with
    mojolearn_estimator_folds were taken and never read): its cv is these folds, whatever its cv word said (a chain's
    None: no cross-validation). Once per fit of such a state that was given folds."""
    meta_state_folds(state, fold_train^, fold_test^)
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    if slot[].kind == META_TUNED_THRESHOLD and len(slot[].words) > TUN_CV_KIND:
        slot[].words[TUN_CV_KIND] = Float64(TUN_CV_FOLDS)
    elif ((slot[].kind == META_CHAIN_CLASSIFIER or slot[].kind == META_CHAIN_REGRESSOR)
          and len(slot[].words) > CHAIN_CV):
        slot[].words[CHAIN_CV] = Float64(CHAIN_CV_FOLDS)


def meta_state_split(state: Int, spec: MselSplitSpec) raises:
    """THE FIT-TIME ADMISSION (lane p3-e0b): a Stacking's or a CalibratedClassifierCV's cv given as a SPLIT state,
    read again at this fit (as the Python admission reads its cv object at every fit: a random_state=None splitter
    draws a new seed), written into the STATE (THE SPLITTER CV: `_split_folds` writes each fit's folds from it).
    Once per fit of such a state."""
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    slot[].split = spec.copy()


def meta_state_split_spec(state: Int) raises -> MselSplitSpec:
    """THE FIT-TIME ADMISSION (lane sfix-meta): the SPLITTER CV a search state holds (its plan entry's spec, copied
    into the state at NEW: `meta_plan_split`), read by a search's fit when the SPLIT handle it was made with was freed
    after construction (spec 3.3: the caller may free a nested handle at once), as `meta_vote_renew` keeps the
    construction's spec for a Stacking / CalibratedClassifierCV. Kind MSEL_SPEC_NONE: the state holds none. Once per
    fit of such a state; one copy of the spec."""
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    return slot[].split.copy()


def meta_state_calibrates_whole(state: Int) raises -> Bool:
    """Whether a CalibratedClassifierCV's `state` is one of ensemble=False. One word read, once per fit of one over a
    search."""
    ref words = _SlotPtr(unsafe_from_address=_held(state))[].words
    return len(words) > META_CAL_ENSEMBLE and words[META_CAL_ENSEMBLE] == 0.0


def meta_state_chain_codes(state: Int) raises -> Bool:
    """Whether a ClassifierChain's `state` fills its columns by cross-validated probabilities or decisions, whose folds
    scikit-learn fits on y's codes. Two words read, once per fit of one whose outputs have a plan each."""
    ref words = _SlotPtr(unsafe_from_address=_held(state))[].words
    return (len(words) > CHAIN_METHOD and len(words) > CHAIN_CV and words[CHAIN_CV] != 0.0
            and _chain_operation(Int(words[CHAIN_METHOD])) != MEMBER_OP_PREDICT)


def meta_state_nested_cw(state: Int, var specs: List[List[Float64]], var names: List[List[String]]) raises:
    """THE FIT-TIME ADMISSION (nested-meta AUDIT H): a unit kind's nested class_weight DICT rebuilt over THIS fit's
    labels (core/meta_admit_vote.mojo `meta_vote_renew`; core/member_host_door.mojo `member_host_cw_codes_spec`: its
    weights keyed by class CODE, the keys that name no label counted, the labels as scikit-learn prints them), so each
    unit's table (`_add_drawn`, a lacking calibration fold's `_add_held`) reads the dict as the estimator's own fit on
    those labels does. CalibratedClassifierCV: one spec, the base plan's. MultiOutputClassifier: one spec per output,
    THE OUTPUT PLANS (`_expand` takes unit u's own plan when the base plans are one per unit). Nothing for a base
    without a dict (its cw_form). Once per fit of such a state."""
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    if len(slot[].base_plans) < 1 or len(specs) == 0 or len(specs) != len(names):
        return
    if not member_plan_cw_dict(slot[].base_plans[0]):
        return
    var template = slot[].base_plans[0].copy()
    var mask = slot[].base_masks[0] if len(slot[].base_masks) > 0 else 0
    var plans = List[MemberPlan](capacity=len(specs))
    var masks = List[Int](capacity=len(specs))
    for j in range(len(specs)):  # small-loop(the outputs: one spec each, once per fit)
        var plan = template.copy()
        plan.cw_keys = specs[j].copy()
        plan.cw_names = names[j].copy()
        plans.append(plan^)
        masks.append(mask)
    slot[].base_plans = plans^
    slot[].base_masks = masks^


def meta_state_output_plans(state: Int, var plans: List[MemberPlan], var masks: List[Int]) raises:
    """THE NESTED SEARCH RENEW of a MultiOutputClassifier (lane w22-meta; ensemble/meta_admit_named.mojo
    `meta_carrier_renew`): its base, a search, admitted once per OUTPUT over that output's labels (scikit-learn fits
    one clone of the search per output), so the state's base plans become one plan per output (THE OUTPUT PLANS:
    `_expand` takes unit u's own plan when the base plans are one per unit); their plan store entries are owned by the
    state's plan entry (the caller adopted them). A ClassifierChain's too (`_chain_planned` there; `_fit_chain` gives each
    member its output's), and after them, where its folds are fitted on codes, one an output for those. Once per fit of
    such a state."""
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    if ((slot[].kind != META_MULTI_CLASSIFIER and slot[].kind != META_CHAIN_CLASSIFIER) or len(plans) == 0
            or len(plans) != len(masks)):
        raise Error("member ABI: a MultiOutputClassifier or ClassifierChain member takes one renewed base plan and mask "
                    + "per output")
    slot[].base_plans = plans^
    slot[].base_masks = masks^


def _cal_lacking(plan: CalFitPlan, upto: Int, k: Int, mut out: List[List[Float64]]):
    """THE LACKING FOLDS (wave 4j): one MEMBER_NOTICE_FOLD_LACKING (a = the fold's classes, b = k) for each
    of the first `upto` folds whose train rows lack a class, in fold order (the door's `_cal_warn_lacking`)."""
    for f in range(min(upto, plan.folds())):  # driver-loop: over the cv folds (one notice per lacking fold)
        if len(plan.fold_classes[f]) > 0:
            var words = List[Float64]()
            member_notice_add(words, MEMBER_NOTICE_FOLD_LACKING, Float64(len(plan.fold_classes[f])), Float64(k))
            out.append(words^)


def meta_state_fail_notices(state: Int) raises -> List[List[Float64]]:
    """The boundary's failure path (wave 4j): the notices a failed FIT kept to be raised before its words
    (CalibratedClassifierCV's lacking folds), handed over once."""
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    var out = slot[].fail_notices.copy()
    slot[].fail_notices = List[List[Float64]]()
    return out^


def meta_state_notices(state: Int, mut owners: List[Int], mut words: List[List[Float64]]) raises:
    """PACK: the nested fit notices of a META state, in fit order (each with
    the nested member it belongs to), handed over once."""
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    owners = slot[].notice_owner.copy()
    words = slot[].notice_words.copy()
    slot[].notice_owner = List[Int]()
    slot[].notice_words = List[List[Float64]]()


def meta_state_notice_cut(state: Int) raises -> Int:
    """PACK (audit L7f): THE NOTICE PHASES of a public Stacking FIT, read BEFORE `meta_state_notices` hands
    the notices over: how many of them the full set left (the first phase), else -1 (one phase)."""
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    return slot[].notice_cut


def meta_state_search_failures(state: Int, mut fit_failed: List[String], mut score_failed: List[String]) raises:
    """PACK (lane w3f3-b): a search state's failed fits' and failed scores'
    words under a numeric error_score, handed over once."""
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    fit_failed = slot[].search_fit_failed.copy()
    score_failed = slot[].search_score_failed.copy()
    slot[].search_fit_failed = List[String]()
    slot[].search_score_failed = List[String]()


def meta_state_notices_read(state: Int, mut owners: List[Int], mut words: List[List[Float64]]) raises:
    """`meta_state_notices` COPIED, not handed over (audit p3-e1c SHARED NEED A1, applied by lane p3-e0b): the C
    library renders a state's warnings at every mojolearn_estimator_notice call (the count, then each index), as
    `member_notices_take` reads every other state's. Once per notice read."""
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    owners = slot[].notice_owner.copy()
    words = slot[].notice_words.copy()


def meta_state_search_failures_read(state: Int, mut fit_failed: List[String], mut score_failed: List[String]) raises:
    """`meta_state_search_failures` COPIED, not handed over (as `meta_state_notices_read`)."""
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    fit_failed = slot[].search_fit_failed.copy()
    score_failed = slot[].search_score_failed.copy()


def meta_state_search_targets(state: Int, mut fits: List[Int], mut fit_failed: List[List[String]],
                              mut score_failed: List[List[String]], mut notices: List[List[List[Float64]]],
                              mut failure: String) raises:
    """PACK (lane typed-core-L8 wave 5): a search state's permuted targets (THE TARGETS, `_fit_search`), per
    target its fits' count, failed fits' and failed scores' words and notices, and the deferred error of the
    target that raised (`failure`, empty: none; audit AM), handed over once. Empty for a search fitted without
    `MemberCall.targets`."""
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    fits = slot[].target_fits.copy()
    fit_failed = slot[].target_fit_failed.copy()
    score_failed = slot[].target_score_failed.copy()
    notices = slot[].target_notices.copy()
    failure = slot[].target_error.copy()
    slot[].target_fits = List[Int]()
    slot[].target_fit_failed = List[List[String]]()
    slot[].target_score_failed = List[List[String]]()
    slot[].target_notices = List[List[List[Float64]]]()
    slot[].target_error = String("")


def meta_state_search_tool(state: Int, tool: List[Float64]) raises:
    """THE CV TOOLS' tail (META_SEARCH_TOOL_WORDS: keep, response, rows, the result buffer, its width and dtype, log)
    appended to a search state's words, between the fit-time admission that made the state and the member fit that
    reads them (lane misc-a2, misc-a WIRING W-MSEL-2: core/msel_cv_entry.mojo wrote the slot through the private
    `_lookup`). Once per tool call; seven appends."""
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    for i in range(len(tool)):  # small-loop(the seven tail words)
        slot[].words.append(tool[i])


def meta_state_search_params(state: Int, given: MetaStepWeights) raises:
    """What a cross-validation tool's `params` give the one fit of its carrier, the search state `state`, beside X and y
    (lane w1001): the row weights of a Pipeline's steps, and that the carrier's own row weights are for its fits alone, as
    scikit-learn's tools hand `params` to no scorer. Between the fit-time admission and the member fit, as
    `meta_state_search_tool`. Once per call that gives `params`."""
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    slot[].step_weights = given.copy()
    slot[].unscored = True


def meta_state_search_seeds(state: Int) raises -> List[SeedFitWords]:
    """The seeds a search state's fit-time admission dealt, one per fit in the order the fits would run one after another
    (core/seed_fit_words.mojo `seed_search_words`), copied: cross_val_score over several devices deals every fold's
    before a device starts (model_selection/msel_cv_entry.mojo `_fold_seeds`). Once per such call."""
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    return slot[].seeded.copy()


def meta_state_search_seed(state: Int, seed: SeedFitWords) raises:
    """The one fit of a one-fold search state given its seed (`meta_state_search_seeds`' entry of that fold), between the
    fit-time admission, which drew none (`seed_runs` 0), and the member fit. Once per fold."""
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    slot[].seeded = [seed.copy()]
    slot[].seeded_refit = List[SeedFitWords]()
    slot[].seeded_folds = 1
    slot[].seeded_block = 1


def meta_state_kept_units(state: Int) raises -> List[Int]:
    """A fitted search state's kept unit states (THE CV TOOLS' keep word: cross_validate's return_estimator), 0 for a
    failed fit, copied (the state keeps owning them). Lane misc-a2: replaces core/msel_cv_entry.mojo's private
    `_lookup` read. Once per call that returns estimators."""
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    return slot[].fold_states.copy()


def meta_state_base_plan(state: Int) raises -> MemberPlan:
    """A search state's base estimator's plan (its first base plan), copied. Lane misc-a2 (as `meta_state_kept_units`).
    Once per call that returns estimators."""
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    if len(slot[].base_plans) == 0:
        raise Error("RuntimeError: mojolearn: the search state holds no base estimator plan")
    return slot[].base_plans[0].copy()


# ------------------------------------------------------------------ the entry


# ------------------------------------------------------------------ THE ITERATIVEIMPUTER KIND (lane ENS2)


def _new_iterimp(call: _CallPtr) raises:
    """NEW of META_ITERIMP: a state with no plan entry (the kind reads no nested plan: a supplied estimator's
    plan travels in the FIT box, each step's in its held step), its six words [META_ITERIMP, 0, 0, 0, 0, 0]."""
    var state = _mint()
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    slot[].kind = META_ITERIMP
    call[].state = state


def _iterimp(slot: _SlotPtr, call: _CallPtr, operation: Int) raises:
    """FIT (`MetaIterImpFitBox`) and TRANSFORM (`MetaIterImpApplyBox`) of META_ITERIMP over the call's X / row
    index / scope / pin and the x_prep route (core/meta_iterimp_run.mojo); every other operation is refused.
    A FIT drops what the state held (a NEW state holds nothing) and leaves the supplied estimator's step states
    in its box, the caller's (audit lane AIMP: the adapter hands them to the step estimators, as the door did);
    its GIL bits are the box's `gil` (the caller's: MEMBER_GIL_DOOR for the ridge's x_prep programs only, as the
    door released the GIL around each of them, or a supplied estimator's kind that allows it, the door's
    `_member` :593 `release`; a kind without either bit never reaches this member: the adapter takes the door's
    route for it)."""
    if operation != MEMBER_OP_FIT and operation != MEMBER_OP_TRANSFORM:
        member_unsupported(_name(slot[].kind), operation)
        return
    if call[].param_count != META_ITERIMP_BOX or call[].params == 0:
        raise Error("member ABI: an IterativeImputer member operation takes its request box")
    # lane seams (2026-12-10): the box and the RUN are the prep stack's, reached through x_prep/seam_iterimp_run.mojo
    # (inlined in the single library: the same reads and calls in the same order; one prep-unit call per FIT or
    # TRANSFORM in a split build), so this member names no box type of x_prep/meta_iterimp_run.mojo (rule b)
    if operation == MEMBER_OP_FIT:
        _drop_states(slot)
        # the box's gil is written into `ii_gil` itself before the run (as the direct form set it, a failed run
        # included) and has_member into a stack word (audit seams: was a two-word List, a heap allocation per fit)
        var supplied = 0
        seam_meta_iterimp_run(MEMBER_OP_FIT, Int(call), 0, False, Int(Pointer(to=slot[].ii_gil)),
                              Int(Pointer(to=supplied)))
        # the door's transform route: the member transform whenever an estimator was supplied (its steps may be
        # none: fewer than two kept features), else the ridge's (door `_transform` :1006)
        slot[].ii_member = supplied != 0
        slot[].fitted = True
        return
    seam_meta_iterimp_run(MEMBER_OP_TRANSFORM, Int(call), Int(Pointer(to=slot[].ii_steps)), slot[].ii_member,
                          0, 0)


# (lane seams, 2026-12-10: `meta_iterimp_keep_result`, a RESULT STATE's keep of one handed MetaIterImpOut, is deleted:
# no caller anywhere (grep of src/ and tools/: its definition and a docstring mention only; the IterativeImputer owner,
# x_prep/meta_iterimp_owner.mojo, writes or keeps its results itself). It was the META member's only use of the x_prep
# run's MetaIterImpOut type. Recoverable at this commit's parent.)


def meta_iterimp_adopt(state: Int, var steps: List[IterImpHeldStep], gil: Int) raises:
    """The steps one transform of a supplied estimator runs (audit lane AIMP: the adapter read them this call
    as the door's `_held_steps` did, each its step estimator's held state or one imported for the call): the
    per-call META_ITERIMP `state` BORROWS them (it never frees their states: the caller frees the imported
    ones after the TRANSFORM and before or after this state's FREE, the held ones stay their estimators'),
    with its GIL bits `gil`. When this raises it took nothing."""
    var slot = _SlotPtr(unsafe_from_address=_held(state))
    if slot[].kind != META_ITERIMP:
        raise Error("member ABI: imported imputation steps go to an IterativeImputer member state")
    _drop_states(slot)
    slot[].ii_steps = steps^
    slot[].ii_member = True
    slot[].ii_gil = gil
    slot[].fitted = True


def _ensemble_member(operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        if call[].state == 0:
            return _UNION
        var kind = _SlotPtr(unsafe_from_address=_held(call[].state))
        if kind[].kind == META_ITERIMP:
            return MEMBER_CAN_FIT | MEMBER_CAN_TRANSFORM | kind[].ii_gil
        if _refused_first(kind):
            return _refused_mask(kind[].kind)
        if _rfe_kind(kind[].kind):
            return _rfe_mask(kind) | _reads_given(kind, kind[].base_masks) | _handed_bits(kind, call)
        if _pipe_kind(kind[].kind):
            # THE PIPELINE KIND (lane w25-pipeline): what its declared final step and its steps answer
            return (kind[].pipe_nodes.answers | _reads_given(kind, kind[].masks) | _handed_bits(kind, call))
        if _union_kind(kind[].kind):
            return union_mask(kind[].masks, kind[].words) | _reads_given(kind, kind[].masks)  # lane w25-pipeline
        if kind[].kind == META_TTR:
            # lane w25-pipeline (its regressor reads the transformed y, never the given)
            return ttr_mask(kind[].masks) | _handed_bits(kind, call)
        if _more_kind(kind[].kind):
            # lane w550-a7: THE MORE KINDS (the units are the base's clones; a classifier unit reads re-coded codes,
            # a chain unit the augmented X, so the given y is never handed down)
            return (_more_mask(kind[].kind, kind[].base_masks[0] if len(kind[].base_masks) > 0 else 0)
                    | _handed_bits(kind, call))
        if _unit_kind(kind[].kind) or _search_kind(kind[].kind):
            return (_kind_mask(kind[].kind, kind[].flag, kind[].base_masks) | _reads_given(kind, kind[].base_masks)
                    | _handed_bits(kind, call))
        return (_kind_mask(kind[].kind, kind[].flag, kind[].masks) | _reads_given(kind, kind[].masks)
                | _handed_bits(kind, call))
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    if operation == MEMBER_OP_FREE:
        var held = _SlotPtr(unsafe_from_address=_held(call[].state))
        _drop_states(held)
        if len(held[].more_prefit) > 0:
            _prefit_drop(held)  # audit w550-a7a, lane w931: the adopted estimators' copies, each freed once
        _ = _STORE.release(call[].state)  # `held` passed the library check; the state is freed after the unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        _outputs(call)
        return 0
    var slot = _SlotPtr(unsafe_from_address=_held(call[].state))
    if (operation == MEMBER_OP_PREDICT and (call[].flags & MEMBER_FAMILY_QUERY) != 0
            and call[].block == SEED_QUERY_TOP):
        # THE SEED OF EVERY NESTED FIT (core/seed_fit_words.mojo THE RULE): the fit that follows is the caller's own
        # (core/member_state_ops.mojo `_seed_fit`), so it draws its nested fits' seeds from the streams themselves
        slot[].seed_source.top = True
        return 0
    if slot[].kind == META_ITERIMP:
        # THE ITERATIVEIMPUTER KIND: its own FIT and TRANSFORM (X read where the door read it: never gathered here)
        _iterimp(slot, call, operation)
        return 0
    if (operation == MEMBER_OP_PREDICT and (call[].flags & MEMBER_FAMILY_QUERY) != 0
            and call[].block == META_QUERY_SET_ESTIMATORS):
        # lane fault-arms (2026-12-09): Bagging*.estimators_ = [...] (one compare per query call; never on a fit or a
        # plain predict, which carry no MEMBER_FAMILY_QUERY)
        _set_bag_estimators(slot, call)
        return 0
    if (operation == MEMBER_OP_PREDICT and (call[].flags & MEMBER_FAMILY_QUERY) != 0 and _ada_kind(slot[].kind)
            and call[].block == META_QUERY_ADA_STAGED_SCORE):
        _staged_score_ada(slot, call)  # AdaBoost's staged_score (lane w520-s4a)
        return 0
    if (operation == MEMBER_OP_PREDICT and (call[].flags & MEMBER_FAMILY_QUERY) != 0 and _ada_kind(slot[].kind)
            and call[].block >= META_QUERY_ADA_STAGED and call[].block <= META_QUERY_ADA_STAGED_DECISION):
        _staged_ada(slot, call, call[].block)  # AdaBoost's staged_* (lane w520-s4)
        return 0
    if (operation == MEMBER_OP_PREDICT_PROBA and (call[].flags & MEMBER_FAMILY_QUERY) != 0
            and call[].block == META_QUERY_LOG_PROBA
            and (slot[].kind == META_BAG_CLASSIFIER or slot[].kind == META_ADA_CLASSIFIER or _more_log_kind(slot[].kind))):
        # predict_log_proba (lane w520-s4): one compare for every other query call
        _log_proba_meta(slot, call)
        return 0
    if operation == MEMBER_OP_FIT:
        _fit(slot, call)
        if call[].fit_output == MEMBER_OP_TRANSFORM and _transforms(slot[].kind):
            # TransformerMixin.fit_transform: fit, then transform(X) (audit-p3-e1a SHARED NEED 3e, applied by lane
            # p3-e0b); one compare more for every other FIT
            _transform_meta(slot, call)
        elif call[].fit_output == MEMBER_OP_TRANSFORM and _union_kind(slot[].kind):
            # FeatureUnion / ColumnTransformer .fit_transform (lane w25-pipeline): fit, then its transform of X
            _call_union(slot, call, MEMBER_OP_TRANSFORM)
        elif call[].fit_output == MEMBER_OP_TRANSFORM and _rfe_kind(slot[].kind):
            # RFE.fit_transform (lane w16-rest, parity_b_prep2 test_rfe_fit_transform: the fit wrote nothing into dst):
            # fit, then RFE's own transform of the same X (the kept columns, `_call_rfe`). A plain fit pays nothing
            _call_rfe(slot, call, MEMBER_OP_TRANSFORM)
    elif operation == MEMBER_OP_PARTIAL_FIT and (slot[].kind == META_OVR or _multi_kind(slot[].kind)):
        _partial_fit_units(slot, call)  # w520-s2: OneVsRestClassifier / MultiOutput*.partial_fit
    elif operation == MEMBER_OP_PARTIAL_FIT and slot[].kind == META_OVO:
        _partial_fit_ovo(slot, call)  # lane w550-a7: OneVsOneClassifier.partial_fit
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    elif _index_given(call) and (_gather_wanted(slot, call) or (call[].x.dense_host(MEMBER_F32)
                                                                and call[].row_index.dense_host(MEMBER_I64)
                                                                and call[].column_index.rows == 0)):
        _operate_gathered(slot, call, operation)
    else:
        _operate(slot, call, operation)
    return 0


def _log_proba_meta(slot: _SlotPtr, call: _CallPtr) raises:
    """BaggingClassifier / AdaBoostClassifier `predict_log_proba` (lane w520-s4, META_QUERY_LOG_PROBA): the state's own
    predict_proba (the route a plain PREDICT_PROBA takes, the query flag cleared for it and restored after), then the
    natural logarithm of each probability in place (-inf for an exact 0; scikit-learn's Bagging takes the log of the
    members' mean probability the same way), by the one pass of core/log_words.mojo. Once per call."""
    var flags = call[].flags
    var block = call[].block
    call[].flags = flags & ~MEMBER_FAMILY_QUERY
    try:
        if _index_given(call) and (_gather_wanted(slot, call) or (call[].x.dense_host(MEMBER_F32)
                                                                    and call[].row_index.dense_host(MEMBER_I64)
                                                                    and call[].column_index.rows == 0)):
            _operate_gathered(slot, call, MEMBER_OP_PREDICT_PROBA)
        else:
            _operate(slot, call, MEMBER_OP_PREDICT_PROBA)
    finally:
        call[].flags = flags
        call[].block = block
    var wide = call[].dst.dense_host(MEMBER_F64)
    if not wide and not call[].dst.dense_host(MEMBER_F32):
        raise Error("TypeError: a " + _name(slot[].kind) + " member's predict_log_proba writes a dense host buffer")
    var count = call[].dst.rows * call[].dst.cols
    if wide:
        log_words64(call[].dst.data, count)
    else:
        log_words32_wide(call[].dst.data, count)


def _set_bag_estimators(slot: _SlotPtr, call: _CallPtr) raises:
    """BaggingClassifier / BaggingRegressor `estimators_ = value` (lane fault-arms, 2026-12-09; the old package's
    setter, bindings/mojolearn/_trees_bagging.py:59 at e8b04101e1^, `_OP.trees_bagging_members_set`): `value` is a
    list of fitted estimator handles, one per member; each one's fitted state is copied (core/meta_fitted_copy.mojo
    `meta_fitted_copy_late`: the walk estimators_' read clones with, reached by the late-bound slot) into a NEW state of that member's plan, and only when
    every copy succeeded the old member states are freed and replaced, so a refusal leaves the bag as it was. The
    given handles stay the caller's (read, never kept). The members' draws (rows, features, held classes) are kept: a
    member replaced is read on its drawn features, as scikit-learn reads `estimators_features_` beside
    `estimators_`. THE BATCHED ROUTE (its one forest holds every member tree) builds a new forest from the given
    trees (`_set_bag_batched`). Refused: an unfitted bag; a count other than the members'; a handle of another family
    than its member's. Once per assignment."""
    _fitted(slot)
    var name = _name(slot[].kind)
    if not _bag_kind(slot[].kind):
        raise Error("AttributeError: '" + name + "' object has no attribute setter 'estimators_'")
    if call[].value_count < 1 or call[].values == 0:
        raise Error("TypeError: " + name + ".estimators_ must be a list of fitted estimators")
    ref v = MutPointer[SchemaValue, MutUntrackedOrigin](unsafe_from_address=call[].values)[]
    if v.kind != SCHEMA_VALUE_ESTIMATOR_LIST and v.kind != SCHEMA_VALUE_ESTIMATOR:
        raise Error("TypeError: " + name + ".estimators_ must be a list of fitted estimators")
    if slot[].batched:
        _set_bag_batched(slot, v.handles, name)
        return
    var count = len(slot[].states)
    if len(v.handles) != count:
        raise Error("ValueError: " + name + ".estimators_ must hold " + String(count) + " estimators (one per "
            + "member), got " + String(len(v.handles)))
    # admission before any copy: every handle live and of its member's family
    for u in range(count):  # driver-loop: over the members (their given handles, read)
        var given = member_state_find(Int(v.handles[u]))
        if given[].family != slot[].plans[u].family or given[].plan.kind != slot[].plans[u].kind:
            raise Error("TypeError: " + name + ".estimators_[" + String(u) + "] is not an estimator of its member's "
                + "kind")
        # audit fault-arms (2026-12-09): predict maps a member's probability columns through its held classes
        # (`unit_held[u]` as class_cols): a given classifier with another class count would index past that list
        if (u < len(slot[].unit_held) and len(slot[].unit_held[u]) > 0 and len(given[].record.labels) > 0
                and given[].record.labels[0].count() != len(slot[].unit_held[u])):
            raise Error("ValueError: " + name + ".estimators_[" + String(u) + "] has "
                + String(given[].record.labels[0].count()) + " classes, its member holds "
                + String(len(slot[].unit_held[u])))
    var fresh = List[Int](capacity=count)
    try:
        for u in range(count):  # driver-loop: over the members (one copy of each given fitted state)
            var given = member_state_find(Int(v.handles[u]))
            var made = member_new(slot[].plans[u])
            fresh.append(made.state)
            var source = given[].plan.copy()
            source.classes = slot[].plans[u].classes  # audit w934a: its member's (checked above), which its own plan lacks
            meta_fitted_copy_late(source, given[].state, slot[].plans[u], made.state)
    except error:
        for u in range(len(fresh)):  # driver-loop: over the copies made so far (each freed)
            var free = MemberCall(slot[].plans[u].route, fresh[u])
            member_free(slot[].plans[u], free)
        if len(fresh) == 0:
            raise error^
        raise Error(state_copy_refusal(name, member_state_find(Int(v.handles[len(fresh) - 1]))[].record.name,
                                       String(error)))  # audit w934a: the refused copy is the last one begun
    for u in range(count):  # driver-loop: over the members (the old state freed, the copy in its place)
        if slot[].states[u] != 0:
            var old = MemberCall(slot[].plans[u].route, slot[].states[u])
            member_free(slot[].plans[u], old)
        slot[].states[u] = fresh[u]
        if u < len(slot[].state_words):
            slot[].state_words[u] = Int64(fresh[u])


def _ada_importances(slot: _SlotPtr) raises:
    """AdaBoost's feature_importances_ (lane w520-s4a): scikit-learn's weighted mean of the kept rounds' own
    feature_importances_ (`sum(w_i * imp_i) / sum(w_i)` over estimator_weights_), each round's read from its state
    (a tree computes its own at the first read, ensemble/forest_member_run.mojo `_lazy_importances`; a loaded round
    reads the importances its file holds). Once per read; one pass over the rounds' vectors."""
    _fitted(slot)
    var m = len(slot[].states)
    if m == 0 or len(slot[].ada_alphas) < m:
        raise Error("AttributeError: '" + _name(slot[].kind) + "' object has no attribute 'feature_importances_'")
    var acc = List[Float64]()
    var norm = 0.0
    for u in range(m):  # driver-loop: over the kept rounds
        var view = dense_block_view(slot[].plans[u], slot[].states[u], MEMBER_BLOCK_FEATURE_IMPORTANCES)
        var d = view.rows * view.cols
        if u == 0:
            acc = List[Float64](length=d, fill=0.0)
        elif d != len(acc):
            raise Error("RuntimeError: mojolearn: AdaBoost's rounds hold importances of different widths")
        var w = slot[].ada_alphas[u]
        norm += w
        if view.dtype == MEMBER_F32:
            var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=view.data)
            for c in range(d):  # small-loop(the features)
                acc[c] += w * Float64(src[unsafe_offset=c])
        else:
            var src64 = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=view.data)
            for c in range(d):  # small-loop(the features)
                acc[c] += w * src64[unsafe_offset=c]
    if norm > 0.0:
        for c in range(len(acc)):  # small-loop(the features)
            acc[c] /= norm
    slot[].ada_imp = acc^


def dense_block_view(plan: MemberPlan, state: Int, block: Int) raises -> MemberMatrix:
    """Block `block` (by name) of a fitted state (`member_block_view`), refused when it is not dense and row-major: its
    readers walk its words. ONE BODY (lane w904a): ensemble/meta_admit_result.mojo had its copy."""
    var view = member_block_view(plan, state, block)
    if view.rows > 1 and (view.stride != view.cols or view.offset != 0):
        raise Error("RuntimeError: mojolearn core C API: forest block " + String(block) + " is not a dense row-major "
            + "view")
    return view


def _set_bag_batched(slot: _SlotPtr, handles: List[Int64], name: String) raises:
    """`estimators_ = value` on THE BATCHED ROUTE: the bag's ONE forest (RF layout) is rebuilt from the given fitted
    decision trees, the inverse of the read (ensemble/meta_admit_result.mojo `_batched_trees`, which slices the
    forest into one tree state per member): each tree's five model arrays are appended in order (its offsets moved
    by the nodes before it; colid, quesval, left_child and the leaves copied as they are: the child numbers are
    tree-local in both forms) and the forest's own scalars kept with the tree and node counts of the new arrays (and
    the RF metadata's tree count), then imported into a NEW forest state of the bag's forest plan, which replaces the
    old one only when the import succeeded (a refusal leaves the bag as it was). The trees' own
    feature_importances_ become the forest's per-tree importances when every given tree holds them (what the next
    estimators_ read hands back); the forest's summed importances and fit loop are not kept (an imported forest's
    form; a Bagging answers neither). The draws (`estimators_samples_`, the forest's replayed row draw) are kept, as
    scikit-learn keeps `_seeds` beside an assigned `estimators_`. Refused: a count other than the forest's trees; a
    handle that is not a decision tree of the bag's base kind in the RF layout (splitter='best'); a tree fitted on
    another feature count, output width or class count. Once per assignment, on the host: a setter, never inside a
    fit or predict (serial by nature: one export of each given tree, then one import)."""
    if len(slot[].states) < 1 or slot[].states[0] == 0 or len(slot[].plans) < 1 or len(slot[].base_plans) < 1:
        raise Error("RuntimeError: mojolearn core C API: the " + name + " holds no fitted batched forest")
    ref plan = slot[].plans[0]
    var forest = slot[].states[0]
    var own = dense_block_view(plan, forest, MEMBER_BLOCK_SCALARS)
    var n_scalars = own.rows * own.cols
    if n_scalars < 6:
        raise Error("RuntimeError: mojolearn core C API: the batched forest's scalars block is short")
    var sc = _F64P(unsafe_from_address=own.data)
    var scalars = List[Float64](capacity=n_scalars)
    for k in range(n_scalars):  # small-loop(the forest's scalars and metadata words)
        scalars.append(sc[unsafe_offset=k])
    var trees = Int(scalars[1])
    var features = Int(scalars[0])
    var outputs = Int(scalars[3])
    var classes = Int(scalars[4])
    if len(handles) != trees:
        raise Error("ValueError: " + name + ".estimators_ must hold " + String(trees) + " estimators (one per "
            + "member), got " + String(len(handles)))
    ref base = slot[].base_plans[0]
    # admission before any copy: every handle live, a decision tree of the base's kind in the RF layout (word 1 = 0:
    # a splitter='random' tree holds the ExtraTrees layout, ensemble/forest_member_run.mojo `state.et`), one tree, and
    # the forest's feature count, output width and class count. The layout word is read from the state's construction
    # words, `record.words` (what its NEW read: core/member_host_door.mojo `_made_record`), as
    # ensemble/meta_admit.mojo `meta_nested_of_state` reads a leaf's: a leaf state's `plan.params` is empty
    # (`member_route` leaves the words to the caller), so reading it refused every tree, the bag's own included
    var nodes = 0
    var imp_all = True
    for u in range(trees):  # driver-loop: over the member trees (their given handles, read)
        var given = member_state_find(Int(handles[u]))
        if (given[].plan.family != MEMBER_FAMILY_TREE or given[].plan.family != base.family
                or given[].plan.kind != base.kind or len(given[].record.words) < 2
                or given[].record.words[1] != 0.0):
            raise Error("TypeError: " + name + ".estimators_[" + String(u) + "] is not a decision tree of its "
                + "member's kind (splitter='best')")
        var ts = dense_block_view(given[].plan, given[].state, MEMBER_BLOCK_SCALARS)
        if ts.rows * ts.cols < 6:
            raise Error("RuntimeError: mojolearn core C API: " + name + ".estimators_[" + String(u) + "] has a short "
                + "scalars block")
        var tw = _F64P(unsafe_from_address=ts.data)
        if Int(tw[unsafe_offset=1]) != 1 or Int(tw[unsafe_offset=0]) != features or Int(tw[unsafe_offset=3]) != outputs or Int(tw[unsafe_offset=4]) != classes:
            raise Error("ValueError: " + name + ".estimators_[" + String(u) + "] was fitted on " + String(Int(tw[unsafe_offset=0]))
                + " features with " + String(Int(tw[unsafe_offset=4])) + " classes and " + String(Int(tw[unsafe_offset=3])) + " outputs; its "
                + "member reads " + String(features) + " features with " + String(classes) + " classes and "
                + String(outputs) + " outputs")
        # the metadata words (ensemble/forest_member_run.mojo `_scalars`: [.., n_meta, meta...]; the RF layout's
        # meta is [trees, outputs, fit notices], ensemble/mojolearn_rf_run.mojo:483): the same count, and every word
        # equal to the forest's but the tree count (the rebuilt forest's, set below) and the fit-notice mask (a note
        # about how the forest itself was fitted, which the rebuilt forest keeps: no model word)
        var t_meta = Int(tw[unsafe_offset=5])
        if t_meta != Int(scalars[5]) or ts.rows * ts.cols != 6 + t_meta:
            raise Error("ValueError: " + name + ".estimators_[" + String(u) + "] holds " + String(t_meta)
                + " model metadata words; its member's forest holds " + String(Int(scalars[5])))
        for k in range(1, t_meta):  # small-loop(one tree's metadata words, at most XF_META_MAX)
            if k != 2 and tw[unsafe_offset=6 + k] != scalars[6 + k]:
                raise Error("ValueError: " + name + ".estimators_[" + String(u) + "]'s model metadata word " + String(k)
                    + " is " + String(tw[unsafe_offset=6 + k]) + "; its member's forest holds " + String(scalars[6 + k]))
        nodes += Int(tw[unsafe_offset=2])
        if imp_all:
            try:
                var ti = dense_block_view(given[].plan, given[].state, MEMBER_BLOCK_FEATURE_IMPORTANCES)
                imp_all = ti.rows * ti.cols == features
            except:
                imp_all = False
    var offsets = List[Int32](capacity=trees + 1)
    var colid = List[Int32](capacity=nodes)
    var quesval = List[Float32](capacity=nodes)
    var left = List[Int32](capacity=nodes)
    var leaves = List[Float32](capacity=nodes * outputs)
    var tree_imp = List[Float32]()
    if imp_all:
        tree_imp = List[Float32](capacity=trees * features)
    offsets.append(Int32(0))
    for u in range(trees):  # driver-loop: over the member trees (one append of each tree's arrays)
        var given = member_state_find(Int(handles[u]))
        var count = Int(_F64P(unsafe_from_address=dense_block_view(given[].plan, given[].state, MEMBER_BLOCK_SCALARS).data)[unsafe_offset=2])
        var t_off = dense_block_view(given[].plan, given[].state, MEMBER_BLOCK_FAMILY)
        var t_col = dense_block_view(given[].plan, given[].state, MEMBER_BLOCK_FAMILY + 1)
        var t_val = dense_block_view(given[].plan, given[].state, MEMBER_BLOCK_FAMILY + 2)
        var t_left = dense_block_view(given[].plan, given[].state, MEMBER_BLOCK_FAMILY + 3)
        var t_leaf = dense_block_view(given[].plan, given[].state, MEMBER_BLOCK_FAMILY + 4)
        if (t_off.rows * t_off.cols != 2 or Int(_I32P(unsafe_from_address=t_off.data)[unsafe_offset=1]) != count
                or t_col.rows * t_col.cols != count or t_val.rows * t_val.cols != count
                or t_left.rows * t_left.cols != count or t_leaf.rows * t_leaf.cols != count * outputs):
            raise Error("RuntimeError: mojolearn core C API: " + name + ".estimators_[" + String(u) + "]'s model "
                + "arrays do not match its node count")
        var pc = _I32P(unsafe_from_address=t_col.data)
        var pv = _F32P(unsafe_from_address=t_val.data)
        var pl = _I32P(unsafe_from_address=t_left.data)
        for i in range(count):  # small-loop(one tree's nodes: a copy, once per assignment)
            colid.append(pc[unsafe_offset=i])
            quesval.append(pv[unsafe_offset=i])
            left.append(pl[unsafe_offset=i])
        var pf = _F32P(unsafe_from_address=t_leaf.data)
        for i in range(count * outputs):  # small-loop(one tree's leaves: a copy, once per assignment)
            leaves.append(pf[unsafe_offset=i])
        offsets.append(offsets[u] + Int32(count))
        if imp_all:
            var t_imp = dense_block_view(given[].plan, given[].state, MEMBER_BLOCK_FEATURE_IMPORTANCES)
            var pi = _F32P(unsafe_from_address=t_imp.data)
            for j in range(features):  # small-loop(one tree's feature importances)
                tree_imp.append(pi[unsafe_offset=j])
    scalars[2] = Float64(nodes)
    if Int(scalars[5]) >= 1 and n_scalars > 6:
        scalars[6] = Float64(trees)  # the RF metadata's tree count (ensemble/forest_member_run.mojo `_scalars`)
    var parts = List[MemberMatrix](capacity=7)
    parts.append(MemberMatrix(Int(offsets.unsafe_ptr()), 1, trees + 1, MEMBER_I32))
    parts.append(MemberMatrix(Int(colid.unsafe_ptr()), 1, nodes, MEMBER_I32))
    parts.append(MemberMatrix(Int(quesval.unsafe_ptr()), 1, nodes, MEMBER_F32))
    parts.append(MemberMatrix(Int(left.unsafe_ptr()), 1, nodes, MEMBER_I32))
    parts.append(MemberMatrix(Int(leaves.unsafe_ptr()), nodes, outputs, MEMBER_F32))
    var names: List[Int] = [MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_FAMILY + 1, MEMBER_BLOCK_FAMILY + 2,
                            MEMBER_BLOCK_FAMILY + 3, MEMBER_BLOCK_FAMILY + 4]
    if imp_all:
        # after block 0, which clears them (ensemble/forest_member_run.mojo `_import`)
        parts.append(MemberMatrix(Int(tree_imp.unsafe_ptr()), trees, features, MEMBER_F32))
        names.append(FM_BLOCK_TREE_IMPORTANCES)
    parts.append(MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64))
    names.append(MEMBER_BLOCK_SCALARS)
    var made = member_new(plan)
    try:
        for b in range(len(parts)):  # small-loop(the forest's blocks: the model arrays, the importances, the scalars)
            var into = MemberCall(plan.route, made.state)
            into.block = names[b]
            into.flags = MEMBER_IMPORT_DONE if b == len(parts) - 1 else 0
            into.classes = slot[].classes
            into.x = parts[b]
            _ = member_call(plan.member, MEMBER_OP_IMPORT, into)
    except error:
        member_free(plan, made)
        raise error^
    _ = len(offsets)  # read by the IMPORT through `parts`: alive past it
    _ = len(colid)
    _ = len(quesval)
    _ = len(left)
    _ = len(leaves)
    _ = len(tree_imp)
    _ = len(scalars)
    var old = MemberCall(plan.route, forest)
    member_free(plan, old)
    slot[].states[0] = made.state
    if len(slot[].state_words) > 0:
        slot[].state_words[0] = Int64(made.state)


def _operate_gathered(slot: _SlotPtr, call: _CallPtr, operation: Int) raises:
    """THE GATHERED ROWS of a predict, score or transform (lane vdf-meta2): a kind that hands no row index on,
    or an int64 index (the indexed predict reads int32 rows), reads X (and a score's y and weights) at the
    caller's row index gathered into this call's own buffers (two sides of one state may be asked at once:
    nothing is kept in the slot), the call restored after it. No pin is offered (the block is not the
    pinned X)."""
    var index = call[].row_index
    var x_view = call[].x
    var y_view = call[].y
    var w_view = call[].weights
    var pin = call[].pin
    var gx = List[Int64]()
    var gy = List[Int64]()
    var gw = List[Int64]()
    call[].x = _gather_view(x_view, index, gx)
    if operation == MEMBER_OP_SCORE:
        call[].y = _gather_view(y_view, index, gy)
        call[].weights = _gather_view(w_view, index, gw)
    call[].row_index = MemberMatrix()
    call[].pin = 0
    try:
        _operate(slot, call, operation)
    finally:
        call[].x = x_view
        call[].y = y_view
        call[].weights = w_view
        call[].row_index = index
        call[].pin = pin
    _ = len(gx)  # the gathered words are read through the operation above
    _ = len(gy)
    _ = len(gw)


def _operate(slot: _SlotPtr, call: _CallPtr, operation: Int) raises:
    """Every operation but NEW, FREE, OUTPUTS, FIT, EXPORT and IMPORT."""
    if _pipe_kind(slot[].kind):
        _call_pipe(slot, call, operation)  # THE PIPELINE KIND (lane w25-pipeline): one compare for every other kind
        return
    if _union_kind(slot[].kind):
        _call_union(slot, call, operation)  # THE UNION KIND (lane w25-pipeline)
        return
    if slot[].kind == META_TTR:
        _call_ttr(slot, call, operation)  # THE TRANSFORMED-TARGET KIND (lane w25-pipeline)
        return
    if _more_kind(slot[].kind):
        _call_more(slot, call, operation)  # THE MORE KINDS (lane w550-a7)
        return
    if operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_PREDICT_PROBA or operation == MEMBER_OP_DECISION:
        _predict(slot, call, operation)
    elif operation == MEMBER_OP_SCORE and _multi_kind(slot[].kind):
        _score_multi(slot, call)
    elif (operation == MEMBER_OP_SCORE or operation == MEMBER_OP_TRANSFORM) and _search_kind(slot[].kind):
        # TRANSFORM too (lane p3-e1c SHARED NEED 2, applied by lane p3-e0b): `family_msel_delegate("transform")`,
        # the refitted best's own transform (`_forward_best` forwards any operation)
        _fitted(slot)
        if operation == MEMBER_OP_SCORE and _search_scored(slot):
            _score_search(slot, call)  # lane parity-large-c (G17): the refit scorer over best_estimator_
        else:
            _forward_best(slot, call, operation)
    elif (operation == MEMBER_OP_SCORE_SAMPLES or operation == MEMBER_OP_INVERSE_TRANSFORM) and _search_kind(slot[].kind):
        # lane w520-s5: scikit-learn's search delegations to best_estimator_ (`_forward_best`; the best refuses an
        # operation its class does not have, in its own words)
        _fitted(slot)
        _forward_best(slot, call, operation)
    elif (operation == MEMBER_OP_SCORE or operation == MEMBER_OP_TRANSFORM or operation == MEMBER_OP_INVERSE_TRANSFORM) and _rfe_kind(
            slot[].kind):  # lane w520-s5: inverse_transform
        _call_rfe(slot, call, operation)
    elif operation == MEMBER_OP_TRANSFORM and _transforms(slot[].kind):
        _transform_meta(slot, call)  # audit-p3-e1a SHARED NEED 3b (applied by lane p3-e0b)
    else:
        member_unsupported(_name(slot[].kind), operation)


# TWO COPIES OF THIS MEMBER IN ONE PROCESS (lane untangle3, 2026-12-09; split-wiring-AUDIT doubt, ensemble/meta_admit.mojo
# `meta_nested_of_handle`): in a split library every unit that compiles this module (meta; trees' explain) has its own
# `ensemble_member_v2`, and a nested META cloned in such a unit runs that unit's copy. That is safe because every piece
# of process state this member and its callees touch is a NAMED SharedSlot (core/shared_slot.mojo: one value per name
# per process, whichever image asks; a layout mismatch aborts, never reinterprets): the state store `_STORE`
# (MojolearnEnsembleMemberStoreV29) and plan store `_PLANS` (MojolearnEnsembleMemberPlanStoreV15) here, the member state
# table (MojolearnMemberStateTableV28), the split spec store (MojolearnMselSplitSpecStoreV2), the arena stores, the entry
# tables, the label-weights API, the trees glue's per-section address (MojolearnSplitTreesGlueV1). The tree holds no
# `_Global` outside core/shared_slot.mojo and no other global mechanism; nothing compares a state's entry with this
# image's `ensemble_member_v2` address (a nested META is told apart by its library word, MEMBER_STATE_LIBRARY, the same
# in every image of one library); the function pointers a slot keeps point into units that are never closed. So a state
# minted by one copy is read and freed by the other with the same values. No state moved; nothing to fix.
def ensemble_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the META kind (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        # THE DEVICE HAND-OFF (lane w833): a slot's word in X's place, the flags as given (the members' own entries
        # test what they read, as they do for the caller's host rows)
        var call = _CallPtr(unsafe_from_address=address)
        var handed = MemberHanded(call, operation, "meta-estimator", entry_tests=True)
        var word = 0
        try:
            word = _ensemble_member(operation, address)
        finally:
            handed.close(call)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1


def ensemble_member_publish(mode: Int, vendor: Int, publisher: Int) raises:
    """Publish this image's META member entry: one line in each x_trees
    image's module initialization, after its glue table (`vendor` -1: a build
    with no GPU vendor publishes nothing)."""
    if vendor < 0:
        return
    member_publish[MEMBER_FAMILY_ENSEMBLE](mode, vendor, publisher, ensemble_member_v2)


def ensemble_member_publish_image(vendor_word: Int) raises:
    """The one publication line of an x_trees image's module initialization,
    after its glue table: the image's tier and the vendor word of its glue
    table key (`x_trees_glue_vendor`; -1 publishes nothing)."""
    if vendor_word < 0:
        return
    ensemble_member_publish(Int(GLOBAL_NUMERIC_MODE), vendor_word, _STORE.store_address())
