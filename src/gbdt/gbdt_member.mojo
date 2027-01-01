# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""GradientBoosting as a MEMBER (core/member_abi.mojo), family 16
(`MEMBER_FAMILY_GBDT`).

One entry, `gbdt_member_v2[I]`, named by the member route rows of both
columns. It runs the estimator's EXISTING
typed fit RUN: the typed config words (bindings/gbdt_config_run.mojo, the
same `gbdt_fit_words` / `gbdt_fit_options` the fit door calls), then
`xg_fit` and `xg_model_dim` through `call.route.entry` (the gbdt entry of
the image; gbdt/fit_calls.mojo), and the estimator's own predict route:
the image's resident model (XG_RESIDENT_PREPARE once per fitted state, on
its first predict, XG_RESIDENT_PREDICT per call) where the image holds one
(XG_CAP_RESIDENT), else the per-call parse (XG_PREDICT / XG_PREDICT_MULTI)
of a column-major X, as `GradientBoosting.predict` / `predict_proba`. No
kernel is touched. Three kinds, one fitted form (the booster's model
text):
  0 `GradientBoostingClassifier` (scikit-learn's parameters, lane w520-s4:
    Logloss for two classes, y int32 class codes 0 / 1, predict int32 codes
    and predict_proba float32 rows x 2 through the image's XG_BINARY
    transform of the margins, decision float32 rows x 1, the raw margin;
    for more (lane w1067) one tree per class per stage over one score column
    a class, none held at 0, scikit-learn's own raw scores (`_sk_fit_config`,
    gbdt/methods/stage_tree_body.mojo): predict the class of the largest raw
    score, predict_proba the softmax of the scores, decision the raw scores
    as the model holds them; staged_* and predict_log_proba queries;
    score the unweighted accuracy, float32 count / rows as the adapter's
    metric; MEMBER_CAN_CLASSIFIER),
  1 `GradientBoosting` (the booster: CatBoost's predict, `_prediction_form`),
  2 `GradientBoostingRegressor` (scikit-learn's parameters: RMSE, MAE or
    Quantile; predict float32 rows x 1; staged_predict; its own R^2 score),
  3 `ExperimentalTwoLevelFeatureFreq` (lane mf-meta5): its own fit, the
    estimator's two-level FeatureFreq RUN (`xg_feature_freq_fit`, the gbdt
    entry's `feature_freq_fit`, the body its door runs) after its data checks
    (gbdt/trees_gbdt_fit_run.mojo `gbdt_feature_freq_check` /
    `gbdt_weights_check`, the door's ONE BODY), then the booster's predict
    (raw float32 rows x 1). NEW words: [3, the GradientBoosting config, the
    learning rate, l2_leaf_reg, random_state, the S source columns, S, then
    the feature-list tail (0, 0)], read at UNPACK as its fit door reads them.
  4 `OrderedRMSE` (lane mf-hostent5): its own fit, the estimator's ordered
    RMSE RUN (`xg_ordered_fit`, the gbdt entry's `ordered_fit`, the body its
    door runs) after its data checks (gbdt/trees_gbdt_fit_run.mojo
    `gbdt_ordered_rows_check` / `gbdt_ordered_target_check` /
    `gbdt_ordered_order` / `gbdt_weights_check`, the door's ONE BODY), over
    the caller's `call.permutation` (int64 row ids: the fit's required
    `permutation`, read at the caller's UNPACK by the door's admission; not
    given: the fit's TypeError in Python's words), then the booster's predict
    (raw float32 rows x 1). NEW words: [4, the GradientBoosting config,
    n_estimators, max_depth, border_count, learning_rate, l2_leaf_reg, then
    the feature-list tail (0, 0)], read at UNPACK as its fit door reads them.
  (kind 5, the predict-only `HostGBDT`, is deleted, 2026-12-17: one name per
    feature. NEW kind word 6, `GradientBoosting.from_text`, makes the
    booster, kind 1, with the saved model imported at NEW on this image's
    column, CPU or GPU: `_KIND_TEXT_MODEL`.)
The adapters' NEW words are their inner learner's config (the learner the
adapter's fit builds), so their fit is the learner's fit.

Route slots: `route.entry` the gbdt entry; `route.mode` / `route.vendor`
the image's key. `I.release(handle)` returns a resident model to the
image's registry (under the image's registry lock).

MEMBER_OP_NEW parameters (Float64 words): [0] kind (0 .. 5), then the
`GbdtConfig` words in `gbdt_config_words` order (bindings/gbdt_config_run.mojo:
ints as the bit pattern of their Int64, booleans 0/1, strings as a length
and one word per byte, lists as a length and their words), then the
feature-list tail (lane mf-img3): the C `cat_features` indices and the H
`one_hot_features` indices as the estimator holds them, then C, then H (the
last two words; 0, 0 for neither).
Views: X dense row-major host float32 (rows x features; finite or NaN:
nan_mode decides, as the estimator); y a host float32 column (the target,
or the class codes of a classification loss), or rows x n_targets for the
multi-target losses (MultiRMSE); optional `weights` a host float32 column
(MEMBER_CAN_SAMPLE_WEIGHT); optional `groups` the int32 or int64 group id of
each row (the query-wise losses' `group_id`: contiguous runs, a split
group refused in the fit door's words; PairLogit takes every pair within a
group, as the door with no `pairs`). Categorical columns hold numbers (their
Float32 words are the keys, gbdt/data/category_map.mojo, as the fit door
keys a float X), or, for a text X, the caller hands the keys its UNPACK read
with the door's encoding (`cat_keys`, lane mf-left4); the fit writes their
dense codes into its own column-major copy and keeps the map, and every
predict codes the query's columns through it (from `cat_keys` when given).
Since lane mf-left4 FIT also reads the door's held-out set (`eval_x` /
`eval_y`, with `eval_cat_keys`: early stopping, use_best_model and the test
loss curve as the door's fit) and PairLogit's explicit `pairs` /
`pairs_weight` (with `groups`, as the door requires). Refused in words: a row or column index, a device-home view, a nonzero
`fit_output`, a multi-column y for a one-target loss.
FAST (the route's tier word 0): GradientBoostingClassifier's class codes are
the resident direct-class kernel's, else the argmax of the learner's
probabilities, as the adapter's `_binary_output` in fast.
Outputs: predict float32, what the call's prediction_type names
(`_prediction_form`; the raw scores are rows x approx_dim); predict_proba
float64 rows x 2 (Logloss, CrossEntropy) or float32 rows x classes
(MultiClass softmax, MultiClassOneVsAll sigmoid); other losses refuse it in
the estimator's words.

Fitted-state blocks (MEMBER_OP_EXPORT / MEMBER_OP_IMPORT), in index order:
  0 `MEMBER_BLOCK_FAMILY + 0` int32 1 x ceil(bytes / 4): the model text's
    UTF-8 bytes, four per word, little-endian, zero padded
  1 `MEMBER_BLOCK_FAMILY + 1` float64 1 x iterations: the learn loss curve
  2 `MEMBER_BLOCK_SCALARS` float64 [features, approx_dim, n_classes (an
    export writes -1 for None, Python's n_classes_ None; an import reads
    0 or -1 as None), bias, best_iteration, stopped_early, learning_rate, text bytes,
    boosting (0 Plain, 1 Ordered)]
  3 `MEMBER_BLOCK_FAMILY + 2` int64 1 x words: the category map
    (`category_map_`), 0 rows for a model fitted without cat_features
  4 `MEMBER_BLOCK_FAMILY + 3` float64 1 x iterations: the held-out loss
    curve (`test_loss_curve_`, lane mf-left4), 0 rows for a fit without an
    eval set (None)
  5 `MEMBER_BLOCK_FEATURE_IMPORTANCES` float32 1 x features: the fit's
    `feature_importances_` (lane mf-imp6: `xg_importances` on the block the
    fit read, core/gbdt_importance.mojo), 0 rows for an imported model saved
    without them; an import takes float32 or the public float64 vector
  6.. of a scikit-learn class, each only when the fit set it: GB_BLOCK_EARLY
    (the fit stopped early), GB_BLOCK_MAX_FEATURES (the resolved
    max_features_), GB_BLOCK_OOB_CURVE (the out-of-bag curve)
An import needs blocks 0 to 2 (and 3 for a CTR model, before the scalars;
4 and later are optional); the block that carries MEMBER_IMPORT_DONE comes last.

LIFETIME: the state owns everything it reads after FIT (the model text and
the curves); it keeps no pointer into a fit buffer (no MEMBER_BORROWS_FIT).
The state is OWNED by its slot in a process-wide store of fixed chunks
(lock for mint, free and lookup only). SERIAL BY NATURE: the boosting rounds
(round t reads round t-1's trees) run inside the image; the member's own
per-row work (the code scan, the NaN scan, the column-major copy, the
widening cast) splits rows or columns over the host workers.
"""
from core.abi.abi_reads import MEMBER_READS_Y_COLUMNS
from std.memory import unsafe_memcpy, bitcast
from std.math import isfinite
from checks.numerics import identical_mul64
from model_selection.holdout_split import holdout_count, holdout_mask
from model_selection.holdout_there import holdout_mask_there  # lane w1179: `_sk_fit_split`
from core.member_class_weight import MEMBER_CW_BALANCED, member_cw_rows  # (lane w1049) class_weight='balanced'
from core.member_class_weight import member_cw_given_f64  # (lane w1056) a class_weight dict's lent table
from core.abi.abi_core import MEMBER_CW_GIVEN
from core.member_fit_names import MEMBER_COLUMN_BY_NAME, MEMBER_FIT_NAMES_AT  # (lane w1056) a constraint by column name
from core.member_label_one import member_label_words_read  # (audit w1056a) a fit's option words as a list
from core.member_label_one import member_label_words  # (lane w1068) a scorer's labels
from core.member_notices import MEMBER_NOTICE_WORDS
from core.member_labels_types import MemberLabels
from gbdt.gbdt_sk_words import (
    GBDT_SK_WORDS as _SK_WORDS, GBDT_SK_W_MF_FORM as _SK_W_MF_FORM, GBDT_SK_W_MF_VALUE as _SK_W_MF_VALUE,
    GBDT_SK_W_ITER as _SK_W_ITER, GBDT_SK_W_VFRAC as _SK_W_VFRAC, GBDT_SK_W_EARLY as _SK_W_EARLY,
    GBDT_SK_W_FAMILY as _SK_W_FAMILY, GBDT_SK_W_LEAF as _SK_W_LEAF, GBDT_SK_W_WFRAC as _SK_W_WFRAC,
    GBDT_SK_W_MIN_DECREASE as _SK_W_MIN_DECREASE, GBDT_SK_W_CCP as _SK_W_CCP, GBDT_SK_W_WARM as _SK_W_WARM,
    GBDT_SK_W_HUBER as _SK_W_HUBER, GBDT_SK_W_SPLIT_FRACTION as _SK_W_SPLIT_FRACTION,
    GBDT_SK_W_LEAF_FRACTION as _SK_W_LEAF_FRACTION, GBDT_SK_W_INTERACTION as _SK_W_INTERACTION,
    GBDT_SK_W_CLASS_WEIGHT as _SK_W_CLASS_WEIGHT, GBDT_SK_W_SCORING as _SK_W_SCORING,
    GBDT_SK_INTER_PAIRWISE as _SK_INTER_PAIRWISE,
    GBDT_SK_INTER_SINGLE as _SK_INTER_SINGLE, GBDT_SK_GB as _SK_GB, GBDT_SK_HGB as _SK_HGB,
    GBDT_SK_MF_ALL as _SK_MF_ALL, GBDT_SK_MF_COUNT as _SK_MF_COUNT, GBDT_SK_MF_FRACTION as _SK_MF_FRACTION,
    GBDT_SK_MF_SQRT as _SK_MF_SQRT, GBDT_SK_MF_LOG2 as _SK_MF_LOG2,
    GBDT_SK_W_CATEGORICAL as _SK_W_CATEGORICAL, GBDT_SK_CAT_INDICES as _SK_CAT_INDICES,
    GBDT_SK_CAT_MASK as _SK_CAT_MASK, GBDT_SK_CAT_NAMES as _SK_CAT_NAMES, GBDT_SK_CAT_DTYPE as _SK_CAT_DTYPE,
    GBDT_SK_CAT_MASK_NONE as _SK_CAT_MASK_NONE, GBDT_SK_SCORER_WORDS, GBDT_SK_W_SCORER_OPTS,
)
# (lane w1070) the category-set columns of a HistGradientBoosting fit, in its request's tail
from gbdt.options.split_constraints_request import (
    SPLIT_CONSTRAINTS_TEXT_SETS, SplitConstraintsRequest, split_constraints_sets_tail, split_constraints_text,
)
from gbdt.metrics.percentile_body import LEAF_PERCENTILE_LINEAR, LEAF_PERCENTILE_LOWER
from core.entry_table import EntryRef, entry_ref_gil_free, entry_ref_vendor
from gbdt.fit_request import GbdtFitArgs, GbdtFitOutcome, gbdt_string_at
from gbdt.fit_calls import (
    xg_row_major, xg_model_dim, xg_fit, xg_resident, xg_resident_prepare, xg_resident_predict, xg_predict,
    xg_predict_multi, xg_sigmoid_pair, xg_binary, xg_feature_freq_fit, xg_ordered_fit, xg_importances, xg_slot_x,
    xg_caps, xg_slot_nan, xg_slot_category_fit, xg_gb_oob, xg_resident_oob,
)
from gbdt.fit_request import XG_CAP_RESIDENT, XG_CAP_SLOT_X, XG_CAP_FIT_SLOT_X
from core.abi.abi_residency import MEMBER_CODES_OF_DECISION, MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_X_PREDICT, MEMBER_DEVICE_DST_PREDICT
from core.abi.abi_given import MEMBER_X_KINDS
from core.fold_x_word import fold_x_word
from core.member_handed_dst import MemberHandedDst, member_second_there
# lane w1179: `_sk_split_there`, `_handoff_op`
# audit w1070a: `_codes_absent_handed`
# audit w1070a: `_sk_spare_missing`
from core.io.io_core import (
    MemberHandoff, member_is_handoff, member_handoff_free, member_handoff_home, member_handoff_new,
    member_handoff_read_view, member_word_view, member_words_view,
)
from core.io.io_enter import MemberHandoffSaved, member_handoff_enter
from core.io.io_columns import (
    member_handoff_codes, member_handoff_rows, member_handoff_columns, member_identity_columns,
)
from core.io.io_fit_output import member_handoff_adopt
from core.io.io_words import member_handoff_class_counts
from core.io.io_block import member_handoff_copy
from core.io.io_inspection import member_handoff_part, member_handoff_sorted
from core.member_predict_dst import MemberLeft, member_left_keep
# lane w1090d: a fit's y in a slot
from core.abi.abi_residency import MEMBER_DEVICE_Y_FIT, MEMBER_DEVICE_W_FIT
from core.io.io_words import member_handoff_label_codes, member_y_floats
from core.io.io_core import member_x_word
from core.member_admit_words import member_value_error_finite
# audit w1090da: a class weight's row weights in a slot
from core.admitted_weights import admitted_weight_words
from core.member_class_weight_there import member_cw_rows_there
from core.io.io_words import (
    member_handoff_weight_marks, HANDED_W_NONFINITE, HANDED_W_NEGATIVE, HANDED_W_POSITIVE, HANDED_W_ZERO,
)
from gbdt.fit_calls import xg_weight_sum
from core.member_refusals import member_whole_views as _whole
from core.member_fold_x import (
    MemberFoldX, member_fold_x_open, member_fold_x_finish, member_fold_index, member_fold_take_f32,
    member_fold_take_view, member_fold_store_ready,
)
from gbdt.trees_gbdt_run import gbdt_text_has_ctr
from core.hostptr import read_f32  # (lane w1068) the held-out relevances, checked
from gbdt.targets.pfound_metric import pfound_request_text  # (lane w1068) eval_metric='PFound'
from gbdt.targets.ranking_options import check_eval_at  # lane lack-a2: the fit keyword eval_at, the door's check
from gbdt.trees_gbdt_fit_run import (
    gbdt_bias_of, gbdt_check_group_rows, _pair_end_range, gbdt_feature_freq_check, gbdt_weights_check,
    gbdt_ordered_rows_check, gbdt_ordered_target_check, gbdt_ordered_order, gbdt_ordered_shape, gbdt_feature_freq_shape,
)
from core.category_map import (
    CategoryMaps, CategoryKeyPtr, CategoryF32Ptr, category_keys_from_f32, category_block_columns,
    category_block_feature, category_apply_column, category_block_count, category_block_keys, category_code_of,
    CATEGORY_KEY_MISSING, category_key_integer,
)
# lane old-python-core r2 F8: THE TABLE X (core/admission_table.mojo): the keys and info rows of a table X's
# non-numeric columns, admitted at the C boundary; the refusals of the role each column has here, in the old door's words
from core.admission_table import table_refusal, table_keys_of_column, TABLE_INFO_WORDS, TABLE_INFO_CATEGORICAL
from gbdt.host_archive_gbdt import host_archive_gbdt_text
from core.sha256 import Sha256
from core.seed_u64 import seed_of_word
from core.host_helpers_impl import argmax_rows_f64
from core.label_words_impl import id_words_coded, group_runs_scan
from gbdt.gbdt_config_run import (
    GbdtConfig, GBDT_UNSET, gbdt_config_of_words, gbdt_fit_words, gbdt_fit_options, gbdt_pad_tail, gbdt_push_int,
    gbdt_add_stage_options, gbdt_add_held_metric, gbdt_add_ctr_words,
)
from xtrees.trees_public_inputs_run import trees_finite_f32
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_PREDICT_PROBA, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_OP_DECISION, MEMBER_OP_SCORE,
    MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_PREDICT_PROBA, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT,
    MEMBER_CAN_SAMPLE_WEIGHT, MEMBER_HOME_DEVICE, MEMBER_GIL_FREE, MEMBER_CAN_DECISION, MEMBER_CAN_SCORE,
    MEMBER_CAN_CLASSIFIER, MEMBER_CAN_IMPORTANCES, MEMBER_BLOCK_FEATURE_IMPORTANCES, MEMBER_CAN_ROW_INDEX,
    MEMBER_CAN_SCOPE, MEMBER_FIT_OPTIONS, MEMBER_CAN_NOTICES, MEMBER_BLOCK_NOTICES, MEMBER_BLOCK_SCALARS,
    MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE, MEMBER_FAMILY_QUERY, member_call_from_spans,
    member_unsupported,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8
from core.abi.abi_layouts import MEMBER_EXPORT_BYTES
from gbdt.trees_gbdt_metadata import (
    gbdt_tree_metadata, gbdt_text_tree_count, gbdt_decision_trees, gbdt_text_leaf_nodes, gbdt_text_join,
    gbdt_text_scaled, gbdt_text_symmetric, gbdt_text_leaf_room, gbdt_text_leaf_weights,
)
from gbdt.options.stage_options import GBDT_NO_SPLIT_GAIN, GbdtStageOptions, stage_options_text
from gbdt.options.ctr_descriptions import ctr_described_features  # lane w1089h: per_feature_ctr
# (lane w1072) THE START: init=<an estimator>
from core.member_held_block import MEMBER_BLOCK_HELD
from core.nested_start import nested_start_drop, nested_start_fit, nested_start_hold
from core.seam_words import seam_word
from gbdt.gbdt_sk_words import GBDT_SK_W_INIT as _SK_W_INIT
from core.nested_block import NestedBlock as GbdtStartScores, NestedHeld as GbdtStartHeld
from gbdt.gbdt_start import gbdt_start_link, gbdt_start_scores
from ensemble.forest_member_flags import fm_saved_words
from ensemble.forest_config_run import forest_features_count, FOREST_FEATURES_SQRT, FOREST_FEATURES_LOG2
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.seam_metrics import seam_score_accuracy, seam_score_r2_weighted  # the library's one accuracy and one R^2
from core.shared_slot import shared_slot_lock, shared_slot_unlock
from core.member_store import MemberStore
from std.atomic import Atomic, Ordering

# V4 (wave 5 audit A3b): the slot gained `parse_ready` / `resident_ready` / `build_lock` (core/shared_slot.mojo
# THE RULE). V5 (wave 7b TREE-D D1): the slot gained `text_addr` / `text_len` (THE LENT TEXT). V6 (wave 7b
# TREE-D D3): the slot gained `host_addrs` / `host_meta` / `host_bias` / `host_nonsym` / `host_lent` (THE LENT PARSE).
# V7 (audit lane AUDIT-P3-M-GBDT, 2026-12-06): the slot gained `x_query` (THE QUERY BLOCKS: the tree inspection and
# boosting-type blocks a C caller's query methods export); a new layout is a new name, so a binary built before it
# never shares this store with one built after (recorded in tools/ops/hand_numbers_slots.tsv).
# Version 7 (lane fix-slots, 2026-12-06): AUDIT-P3-M-GBDT moved the name from the recorded V6 and left the version at 6.
# V8, version 8 (lane lack-a, 2026-12-07): the slot gained `fit_loop_ms` (GB_BLOCK_FIT_LOOP_MS, `fit_loop_` through
# C); a new layout is a new name and version (recorded in tools/ops/hand_numbers_slots.tsv).
# V9, version 9 (lane store-rollout, 2026-12-10): the store became core/member_store.mojo
# MemberStoreTable[GbdtMemberSlot] (generation / live moved from the slot to the store's cell); name and version (9,
# `_STORE`) moved together.
# V10, version 10 (2026-12-16): the slot lost `text_addr` / `text_len`, `host_parsed` / `parse_ready` and the five
# `host_*` words (the lent text, the lent parse and the CPU CTR apply were set by no caller); name and version moved
# together (tools/ops/hand_numbers_slots.tsv is regenerated by tools/ops/check_hand_numbers.py).
# V11, version 11 (lane w520-s4, 2026-12-20): the slot gained `base_config`, the four scikit-learn words (`sk_mf_form`,
# `sk_mf_value`, `sk_iter`, `sk_vfrac`) and `max_features` (GradientBoostingClassifier / Regressor with scikit-learn's
# parameters); name and version moved together (recorded in tools/ops/hand_numbers_slots.tsv).
# V12, version 12 (lane w707, 2026-12-22): the slot gained `class_trees`; name and version moved together
# (recorded in tools/ops/hand_numbers_slots.tsv).
# V13, version 13 (lane w707b, 2026-12-22): the slot gained `leaf_pairs`, `full_text` and `bias_rest`; name and version
# moved together (recorded in tools/ops/hand_numbers_slots.tsv).
# V14, version 14 (lane w1049, 2026-12-28): the slot's `sk` list grew from 11 to 16 words (gbdt/gbdt_sk_words.mojo
# GBDT_SK_WORDS), which every reader indexes: an image built before it must not meet this one's states; name and version
# moved together (recorded in tools/ops/hand_numbers_slots.tsv). A lane that adds a word changes the count
# there and nothing here in the same release.
# V15, version 15 (lane w1067, 2026-12-28): a scikit-learn classifier's state of three classes or more holds one score
# column a class (`dim` is its class count; it was one fewer, the last class at 0), always one tree per class per
# stage, and the slot lost `leaf_pairs` and `full_text` (the leaf weights of the shared trees such a classifier no
# longer grows): an image built before must not meet this one's states; name and version moved together, once
# (recorded in tools/ops/hand_numbers_slots.tsv). A saved state of the earlier form is refused in words
# at its import (`_import`). (lane w1068, the same release) the slot's two configs gained `eval_metric`.
# V16, version 16 (lane w1072, 2026-12-28): the slot gained `start`, and `sk` its last word (gbdt/gbdt_sk_words.mojo
# GBDT_SK_W_INIT); name and version moved together (recorded in tools/ops/hand_numbers_slots.tsv).
# (lane w1070 and audit w1070a, the same release and so the same version, V14's rule: `sk` holds one word more, the
# form of HistGradientBoosting's categorical_features, at index 17 BEFORE the init word, which is index 18 and the
# last; GBDT_SK_WORDS is 19. The slot's fields are the ones V16 names.)
# V17, version 17 (lane w1089c, 2026-12-28): the slot gained `leaf_pairs` and `full_text` again, for every fit of
# symmetric trees; name and version moved together (recorded in tools/ops/hand_numbers_slots.tsv).
comptime _STORE_NAME: StaticString = "MojolearnGbdtMemberStoreV17"
comptime _ESTIMATOR = "GradientBoosting"
#: the member kinds (the classes' `_mojolearn_member` words)
comptime _KIND_CLASSIFIER = 0
comptime _KIND_BOOSTER = 1
comptime _KIND_REGRESSOR = 2
# Lane mf-meta5: `ExperimentalTwoLevelFeatureFreq` (module note, KIND 3).
comptime _KIND_FEATURE_FREQ = 3
# Lane mf-hostent5: `OrderedRMSE` (its own fit) (module note, KIND 4). Kind 5 (HostGBDT) deleted 2026-12-17.
comptime _KIND_ORDERED = 4
#: OrderedRMSE's fit without `permutation` (Python's words for the missing keyword-only argument).
comptime _ORDERED_NO_PERMUTATION = "TypeError: OrderedRMSE.fit() missing 1 required keyword-only argument: 'permutation'"
comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _BLOCKS = 6
comptime _SCALARS = 9
#: THE QUERY METHODS (audit lane AUDIT-P3-M-GBDT; core/schema/gbdt.json "query"): a PREDICT whose `call.flags` has
#: MEMBER_FAMILY_QUERY names one of these in `call.block` (core/member_host_door.mojo reads the method's query so).
#:   GB_QUERY_LEAF_COUNTS  `get_tree_leaf_counts` (no X): the fitted check; its RESULT is GB_BLOCK_LEAF_COUNTS
#:   GB_QUERY_LEAF_VALUES  `get_leaf_values` (no X): the fitted check; its RESULT is GB_BLOCK_LEAF_VALUES
#: (query 0 was `predict_classes`: predict's default for a classification loss answers it, lane w1057)
comptime GB_QUERY_LEAF_COUNTS = 1
comptime GB_QUERY_LEAF_VALUES = 2
#: The scikit-learn classes' queries (lane w520-s4; core/schema/gbdt.json GradientBoostingClassifier /
#: GradientBoostingRegressor):
#:   GB_QUERY_LOG_PROBA        `predict_log_proba` (the classifier; a PREDICT_PROBA with the query flag): `_log_proba`
#:   GB_QUERY_STAGED           `staged_predict` (class codes int32, or the regressor's float32 values): `_staged`
#:   GB_QUERY_STAGED_PROBA     `staged_predict_proba` (the classifier): float32 rows x (stages x classes)
#:   GB_QUERY_STAGED_DECISION  `staged_decision_function` (the classifier): float32 rows x (stages x k)
comptime GB_QUERY_LOG_PROBA = 3
comptime GB_QUERY_STAGED = 4
comptime GB_QUERY_STAGED_PROBA = 5
comptime GB_QUERY_STAGED_DECISION = 6
#: (lane w520-s4a) `apply` of the GradientBoosting pair: float64 rows x (trees x K), each tree's leaf node in its
#: estimators_ tree (`_apply_leaves`); K is 1, or the class count of a fit of three classes or more (each class's own
#: tree of the stage).
comptime GB_QUERY_APPLY = 7
#: (lane w520-s4a) THE SCIKIT-LEARN BLOCKS, by name only (never in the index walk: a save's blocks are unchanged):
#: train_score_ in the reference's units (`_sk_scores`), the HistGradientBoosting pair's validation_score_, and
#: do_early_stopping_ (float64 1 x 1); init_ (a one-leaf decision tree of the starting score: its spec words, then the
#: TREE family's six fitted blocks at GB_BLOCK_INIT + 1 .. + 6) and estimators_ (tree u's at GB_BLOCK_ESTIMATORS +
#: u * GB_ESTIMATOR_STEP + j, j as init_'s; core/schema/gbdt.json "state" attributes, core/member_host_door.mojo
#: `member_host_attribute_state`).
comptime GB_BLOCK_TRAIN_SCORE = MEMBER_BLOCK_FAMILY + 11
comptime GB_BLOCK_VALIDATION_SCORE = MEMBER_BLOCK_FAMILY + 12
comptime GB_BLOCK_EARLY = MEMBER_BLOCK_FAMILY + 13
#: (audit w1070a) is_categorical_ of the HistGradientBoosting pair, by name only: float64 1 x features, 1 for a
#: categorical feature; no rows for a fit without one (`_export`)
comptime GB_BLOCK_IS_CATEGORICAL = MEMBER_BLOCK_FAMILY + 14
comptime GB_BLOCK_INIT = MEMBER_BLOCK_FAMILY + 15
comptime GB_BLOCK_ESTIMATORS = MEMBER_BLOCK_FAMILY + 100
comptime GB_ESTIMATOR_STEP = 10
#: the per-call predict's exponential link and capture words (gbdt/estimator.mojo PREDICT_EXP, PREDICT_CAPTURE_SHIFT;
#: per-call only: the resident predict's mode 4 is another transform)
comptime _PREDICT_MULTI_EXP = 4
#: (lane w520-s4a) the device links of predict_log_proba (binary 8) and apply's float64 nodes (9); (lane w1067) those of
#: a classifier of three classes or more, over its one score column a class: predict_log_proba (5), predict_proba (6)
#: and predict's int32 codes (7) (gbdt/estimator.mojo PREDICT_*). Its decision_function is `_PREDICT_RAW`
comptime _PREDICT_MULTI_LOG_SOFTMAX = 5
comptime _PREDICT_MULTI_CLASS_SOFTMAX = 6
comptime _PREDICT_MULTI_CODES = 7
comptime _PREDICT_MULTI_LOG_PAIR = 8
comptime _PREDICT_MULTI_APPLY = 9
#: (audit w1049a) an exponential-loss classifier's twice the raw score, and the log pair at it (gbdt/estimator.mojo
#: PREDICT_RAW_TWICE, PREDICT_LOG_PAIR_TWICE)
comptime _PREDICT_MULTI_RAW_TWICE = 10
comptime _PREDICT_MULTI_LOG_PAIR_TWICE = 11
#: (lane w1057) the booster's class codes as float32 (binary, MultiClass, MultiClassOneVsAll) and the log of a
#: MultiClassOneVsAll model's probabilities (gbdt/estimator.mojo PREDICT_CLASS_*, PREDICT_LOG_SIGMOID)
comptime _PREDICT_MULTI_CLASS_BINARY = 12
comptime _PREDICT_MULTI_CLASS_PINNED = 13
comptime _PREDICT_MULTI_CLASS_OVA = 14
comptime _PREDICT_MULTI_LOG_SIGMOID = 15
#: the log of a MultiClass booster's probabilities, its last class held at 0 (gbdt/estimator.mojo PREDICT_LOG_PINNED)
comptime _PREDICT_MULTI_LOG_PINNED = 3
#: the newest link: the mode word holds a link in four bits, all taken (gbdt/estimator.mojo PREDICT_LAST_LINK)
comptime _PREDICT_MULTI_LAST = _PREDICT_MULTI_LOG_SIGMOID
comptime _CAPTURE_STAGED = 1
comptime _CAPTURE_PER_TREE = 2
#: (lane w707) the staged capture of a model of one tree per class per stage: a stage closes after its K-th tree
comptime _CAPTURE_CLASS_STAGES = 3
#: `max_features_` of the scikit-learn classes (lane w520-s4): float64 1 x 1, the count `_sk_fit_config` resolved, by
#: name only (never in the index walk: a save's blocks are unchanged); absent (AttributeError) for an imported state.
comptime GB_BLOCK_MAX_FEATURES = MEMBER_BLOCK_FAMILY + 10
#: The words the four scikit-learn classes append before the feature-list tail, kept whole in the slot's `sk`: their
#: count and indices are gbdt/gbdt_sk_words.mojo's (imported at the top under these names; audit w1049a: they were
#: stated here and in gbdt/gbdt_schema.mojo).
#: early stopping 'auto' is on above this many rows (scikit-learn's HistGradientBoosting `n_samples > 10000`)
comptime _SK_AUTO_ROWS = 10000
#: THE QUERY BLOCKS (exported by name only, never by index: a save's block walk is unchanged): the leaf count of
#: each tree (int64 1 x trees; its column count is GradientBoosting's `n_trees`), the leaf values tree-major then
#: leaf-major (float64 1 x values, the stored float32 widened exactly), and the boosting type code (float64 1 x 1:
#: 0 'Plain', 1 'Ordered'; `boosting_type_`), each from the model text (core/trees_gbdt_metadata.mojo, the body
#: GradientBoosting's door reads per call).
comptime GB_BLOCK_LEAF_COUNTS = MEMBER_BLOCK_FAMILY + 4
comptime GB_BLOCK_LEAF_VALUES = MEMBER_BLOCK_FAMILY + 5
comptime GB_BLOCK_BOOSTING = MEMBER_BLOCK_FAMILY + 6
#: `fit_loop_` (lane lack-a): float64 1 x 2 [iterations, milliseconds] of the last fit's boosting loop (the slot's
#: `fit_loop_ms`), by name only (never in the index walk: a save's blocks are unchanged); refused as Python's missing
#: attribute when the fit recorded none (an import, an OrderedRMSE / FeatureFreq text fit).
comptime GB_BLOCK_FIT_LOOP_MS = MEMBER_BLOCK_FAMILY + 7
#: `model_` (lane lack-a2): the model text as ONE NUL-ended UTF-8 value (MEMBER_U8 1 x bytes + 1), the form of every
#: TEXT attribute (core/member_schema_run.mojo's text block read), by name only (never in the index walk: a save's
#: blocks are unchanged). It is the int32 export's own word list (`x_text`, the text's bytes zero padded), sized with
#: at least one zero byte after the text, so no second copy of the text is kept.
comptime GB_BLOCK_MODEL_TEXT = MEMBER_BLOCK_FAMILY + 8
#: `model_sha256()` (lane parity-classic): the SHA-256 hex digest of the model text, then of the category map's int64
#: words when there is one (the door's `host_tree_hash`), as ONE NUL-ended UTF-8 value (MEMBER_U8 1 x 65), by name only
#: (never in the index walk), in the query words `x_query`.
comptime GB_BLOCK_MODEL_SHA = MEMBER_BLOCK_FAMILY + 9
#: FAMILY FLAGS (removed 2026-12-16). This member had ten family-local call flags (2^40 and 2^44 .. 2^54):
#: X column-major, X coded, classes, symmetric, binary out, host admitted, fit request, text fit request, the lent
#: text and the lent parse, plus the CPU CTR apply reached through `call.route.fourth`. Each was read here and set by
#: no caller after the Python doors (bindings/) were deleted: every C path calls with the shared MEMBER_* flags only
#: (src/capi/mojolearn_core_capi.mojo), no schema row carries a Gbdt fit flag, and p3gbdt_route never sets
#: `route.fourth`. So each read was dead (the CTR models already predict through the gbdt entry: the from_text CTR
#: cases of tests/native/parity_a_tail4_check_suite.mojo), and the one flag that was set, symmetric, sat on 2^40,
#: the value of the shared MEMBER_DEVICE_X_PREDICT (its one reader went with `predict_classes`). The host
#: admitted flag, never set, made the old HostGBDT refuse every multiclass predict_proba.
comptime _PREDICT_RAW = 0
comptime _PREDICT_SOFTMAX = 1
comptime _PREDICT_SIGMOID = 2
comptime _PREDICT_SIGMOID_PAIR = 3
comptime _PREDICT_CLASSES_BINARY = 4

comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]


trait GbdtMemberImage:
    """What an image adds to the member: the return of a resident model to
    its registry (the host image holds none and never gets a handle)."""

    @staticmethod
    def release(handle: Int) raises:
        ...


struct GbdtMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var kind: Int
    var config: GbdtConfig
    var fitted: Bool
    var text: String
    var learn: List[Float64]
    var features: Int
    var dim: Int
    var classes: Int
    var bias: Float64
    var best_iteration: Int
    var stopped_early: Bool
    var rate: Float64
    var ordered: Bool
    var resident: Int
    # NEW's feature lists (lane mf-img3): `cat_features` and `one_hot_features`
    # as the estimator holds them (their order; the range test reads them).
    var cat_given: List[Int]
    var hot_given: List[Int]
    # The fitted category map (gbdt/data/category_map.mojo's stored words; the
    # estimator's `category_map_`); empty for a model without cat_features.
    var cat_map: List[UInt64]
    # The held-out loss curve (lane mf-left4: a fit given `call.eval_x`), the
    # estimator's `test_loss_curve_`; `has_test` False: None.
    var test: List[Float64]
    var has_test: Bool
    # `feature_importances_` (lane mf-imp6: float32 per input column, the
    # fit's xg_importances; empty for an imported model saved without them).
    var imp: List[Float32]
    # Kind 3 (lane mf-meta5): the FeatureFreq fit's source columns and settings.
    var ff_sources: List[Int]
    var ff_rate: Float64
    var ff_l2: Float64
    var ff_seed: Int
    # Kind 4 (lane mf-hostent5): the OrderedRMSE fit's settings.
    var od_trees: Int
    var od_depth: Int
    var od_border: Int
    var od_rate: Float64
    var od_l2: Float64
    # Export forms, built at export.
    var x_text: List[Int32]
    var x_scalars: List[Float64]
    # 1 once `resident` is prepared (read with acquire); `build_lock` the slot's own lock word for that one-time
    # build (wave 5 audit A3b: concurrent first predicts of one state, the GIL released, both prepared a resident
    # model and one leaked; `_resident`, the forest member's `_ensure_prepared` pattern).
    var resident_ready: Int64
    var build_lock: Int64
    # THE QUERY BLOCKS (audit lane AUDIT-P3-M-GBDT): the words of the last export of GB_BLOCK_LEAF_COUNTS (int64),
    # GB_BLOCK_LEAF_VALUES (float64) or GB_BLOCK_BOOSTING (float64), built from the model text at that export (the
    # door's per-call `gbdt_tree_metadata`, the same body); valid until the state's next export, fit, import or free.
    var x_query: List[UInt64]
    # GB_BLOCK_FIT_LOOP_MS (lane lack-a): [iterations, milliseconds] of the last fit's boosting loop (the fit's own two
    # clock reads, `xg_fit`'s FitLoop), the Python door's `fit_loop_` tuple; empty when the fit recorded none (an
    # import, a text fit), refused then as Python's missing attribute.
    var fit_loop_ms: List[Float64]
    # THE SCIKIT-LEARN CLASSES (lanes w520-s4, w520-s4a; kinds 0 and 2): the config NEW made (`base_config`; each fit
    # starts from it, `_sk_fit_config`, since a fit of more than two classes switches the working config to MultiClass
    # and early stopping 'auto' may switch the detector off), the `_SK_WORDS` words NEW read (`sk`, empty for every
    # other kind), the max_features count the last fit resolved (`max_features_`; 0 none: an import or another kind),
    # whether the last fit stopped early on validation rows (`do_early_stopping_`), and THE TREES AS DECISION TREES
    # (`estimators_`, `apply`): `trees_ready` 0 until the first read after a fit or import parses the model text once
    # (`_sk_trees`), then each tree's nodes in the TREE family's layout (`tree_offsets` the prefix of node counts;
    # `tree_colid`, `tree_quesval`, `tree_left` with -1 for a leaf, `tree_value` nodes x outputs, the leaves' values
    # divided by the learning rate as scikit-learn's trees hold them; `tree_leaf_node` each leaf's node, leaf after
    # leaf in the model's leaf order, `tree_leaf_offsets` its prefix), and the words one estimators_ read hands out.
    var base_config: GbdtConfig
    var sk: List[Float64]
    var max_features: Int
    var early_on: Bool
    var trees_ready: Int
    var tree_offsets: List[Int32]
    var tree_colid: List[Int32]
    var tree_quesval: List[Float32]
    var tree_left: List[Int32]
    var tree_value: List[Float32]
    var tree_leaf_node: List[Int32]
    var tree_leaf_offsets: List[Int32]
    var tree_outputs: Int
    var est_words: List[Float64]
    var est_offsets: List[Int32]
    var est_scalars: List[Float64]
    var est_column: List[Float32]
    var est_colid: List[Int32]
    var est_left: List[Int32]
    var est_scores: List[Float64]
    #: (lane w520-s4a) the GradientBoosting pair's out-of-bag curve of a fit with subsample < 1 (`_sk_oob`: stages + 1 words,
    #: the initial loss then each stage's), empty otherwise; oob_improvement_ / oob_scores_ / oob_score_ read it
    var oob: List[Float64]
    #: (lane w707) the model holds one tree per class per stage (gbdt/methods/stage_tree_body.mojo), stage after stage,
    #: class after class: (lane w1067) every scikit-learn classifier of three classes or more, whose model holds one
    #: score column a class
    var class_trees: Bool
    #: (lane w707b) the starting scores of output columns 1, 2, ... of a MultiClass model that starts at its classes'
    #: shares (`bias` is column 0's); empty for every other model. Read from the text, which holds them
    var bias_rest: List[Float64]
    #: THE START (lane w1072): the fitted copy of init=<an estimator> this fit started from, a state of the state table
    #: this one holds (core/nested_start.mojo; 0: None or 'zero'). Its predictions of a row are where that row's raw
    #: score starts, at the fit and at every predict (gbdt/gbdt_start.mojo), and `bias` is 0. Nothing writes it after its
    #: fit, so the copies of one fitted booster hold the same one (MEMBER_BLOCK_HELD)
    var start: Int
    #: (audit w1068a) the last fit's notices (core/member_notices.mojo triples): what the metric of a scorer that decided
    #: when to stop warned of (HistGradientBoosting's `scoring`); empty for every other fit
    var notices: List[Float64]
    #: (lane w1089c) the leaf weights of the symmetric trees the last fit grew, which `text` does not hold: what the
    #: fit's importances summed (`_leaf_pairs`; empty for other trees and for an import, whose text holds them); and
    #: `text` with them, made at its first read out of the state (`_text_view`), "" until then
    var leaf_pairs: List[UInt32]
    var full_text: String

    def __init__(out self):
        self.leaf_pairs = List[UInt32]()
        self.full_text = String("")
        self.notices = List[Float64]()
        self.start = 0
        self.bias_rest = List[Float64]()
        self.kind = _KIND_BOOSTER
        self.config = GbdtConfig()
        self.base_config = GbdtConfig()
        self.sk = List[Float64]()
        self.max_features = 0
        self.early_on = False
        self.trees_ready = 0
        self.tree_offsets = List[Int32]()
        self.tree_colid = List[Int32]()
        self.tree_quesval = List[Float32]()
        self.tree_left = List[Int32]()
        self.tree_value = List[Float32]()
        self.tree_leaf_node = List[Int32]()
        self.tree_leaf_offsets = List[Int32]()
        self.tree_outputs = 0
        self.est_words = List[Float64]()
        self.est_offsets = List[Int32]()
        self.est_scalars = List[Float64]()
        self.est_column = List[Float32]()
        self.est_colid = List[Int32]()
        self.est_left = List[Int32]()
        self.est_scores = List[Float64]()
        self.oob = List[Float64]()
        self.class_trees = False
        self.fitted = False
        self.text = String("")
        self.learn = List[Float64]()
        self.features = 0
        self.dim = 0
        self.classes = 0
        self.bias = 0.0
        self.best_iteration = 0
        self.stopped_early = False
        self.rate = 0.0
        self.ordered = False
        self.resident = -1
        self.cat_given = List[Int]()
        self.hot_given = List[Int]()
        self.cat_map = List[UInt64]()
        self.test = List[Float64]()
        self.has_test = False
        self.imp = List[Float32]()
        self.ff_sources = List[Int]()
        self.ff_rate = 0.0
        self.ff_l2 = 0.0
        self.ff_seed = 0
        self.od_trees = 0
        self.od_depth = 0
        self.od_border = 0
        self.od_rate = 0.0
        self.od_l2 = 0.0
        self.x_text = List[Int32]()
        self.x_scalars = List[Float64]()
        self.resident_ready = 0
        self.build_lock = 0
        self.x_query = List[UInt64]()
        self.fit_loop_ms = List[Float64]()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# GbdtMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same refusals;
# FREE's `_clear` still runs first, then the state's lists are freed after the store's unlock).
comptime _STORE = MemberStore[GbdtMemberSlot, _STORE_NAME, 17, "Gbdt", _CHUNK, _INDEX_SPAN]
comptime _SlotPtr = MutPointer[GbdtMemberSlot, MutUntrackedOrigin]


def _release_resident[I: GbdtMemberImage](slot: _SlotPtr):
    """The state's resident model back to its image (non-raising); the next predict prepares one from the text."""
    if slot[].resident >= 0:
        var handle = slot[].resident
        slot[].resident = -1
        try:
            I.release(handle)
        except:
            pass
    slot[].resident_ready = 0


def _clear[I: GbdtMemberImage](slot: _SlotPtr):
    """The fitted state dropped; a resident model back to its image
    (non-raising)."""
    _release_resident[I](slot)
    var start = slot[].start
    slot[].start = 0
    nested_start_drop(start)  # (0: nothing)
    slot[].fitted = False
    slot[].class_trees = False
    slot[].bias_rest = List[Float64]()
    slot[].notices = List[Float64]()
    slot[].leaf_pairs = List[UInt32]()
    slot[].full_text = String("")
    slot[].text = String("")
    slot[].learn = List[Float64]()
    slot[].oob = List[Float64]()  # (lane w520-s4a)
    slot[].x_text = List[Int32]()
    slot[].x_scalars = List[Float64]()
    slot[].x_query = List[UInt64]()
    slot[].fit_loop_ms = List[Float64]()
    slot[].max_features = 0
    slot[].early_on = False
    _sk_trees_clear(slot)
    slot[].cat_map = List[UInt64]()
    slot[].test = List[Float64]()
    slot[].has_test = False
    slot[].imp = List[Float32]()
    slot[].features = 0
    slot[].dim = 0
    slot[].classes = 0


@always_inline
def _text_address(slot: _SlotPtr) -> Int:
    """The address of the state's model text bytes (the slot's String's)."""
    return Int(slot[].text.unsafe_ptr())


@always_inline
def _text_bytes(slot: _SlotPtr) -> Int:
    """The byte count of the state's model text (`_text_address`)."""
    return slot[].text.byte_length()


def _exponential(slot: _SlotPtr) -> Bool:
    """Whether the state is a GradientBoostingClassifier(loss='exponential') (lane w1049): its probability of class 1
    is the sigmoid of TWICE the raw score (sklearn/_loss/loss.py ExponentialLoss, the half logit link)."""
    return slot[].kind == _KIND_CLASSIFIER and slot[].config.loss == "Exponential"


def _leaf_pairs(text: String) -> List[UInt32]:
    """The room a fit gives the importances for its symmetric trees' leaf weights (XG_IMPORTANCES' `pairs`: the scale's
    pair, then two words a leaf, their count bounded by the text's length); empty for non-symmetric trees, whose text
    holds its weights. Reads the text's records up to its first tree, once a fit."""
    if not gbdt_text_symmetric(text):
        return List[UInt32]()
    return List[UInt32](length=2 + 2 * gbdt_text_leaf_room(text.byte_length()), fill=UInt32(0))


def _text_view(slot: _SlotPtr) raises -> MemberMatrix:
    """The model text's bytes as they leave the state (an export, a digest, a warm fit's kept model), 1 x byte count:
    `text`, or for symmetric trees fitted here `text` with their leaf weights, made at the first such read and kept
    beside it (a predict on another thread may be reading `text`, so it is not replaced)."""
    if len(slot[].leaf_pairs) == 0:
        return MemberMatrix(_text_address(slot), 1, _text_bytes(slot), MEMBER_U8)
    if slot[].full_text.byte_length() == 0:
        slot[].full_text = gbdt_text_leaf_weights(slot[].text, slot[].leaf_pairs)
    return MemberMatrix(Int(slot[].full_text.unsafe_ptr()), 1, slot[].full_text.byte_length(), MEMBER_U8)


def _text_words(slot: _SlotPtr, spare: Int) raises -> Int:
    """`_text_view` in the slot's int32 export words with at least `spare` zero bytes behind it, copied when the words
    held are too few (none after a fit or an import); the text's byte count."""
    var text = _text_view(slot)
    if len(slot[].x_text) * 4 < text.cols + spare or len(slot[].x_text) == 0:
        slot[].x_text = List[Int32](length=max((text.cols + spare + 3) // 4, 1), fill=0)
        var into = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(slot[].x_text.unsafe_ptr()))
        var from_text = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=text.data)
        unsafe_memcpy(dest=into, src=from_text, count=text.cols)
    return text.cols


def _name(kind: Int) -> String:
    if kind == _KIND_CLASSIFIER:
        return String("GradientBoostingClassifier")
    if kind == _KIND_REGRESSOR:
        return String("GradientBoostingRegressor")
    if kind == _KIND_FEATURE_FREQ:
        return String("ExperimentalTwoLevelFeatureFreq")
    if kind == _KIND_ORDERED:
        return String("OrderedRMSE")
    return String(_ESTIMATOR)


#: NEW's kind word 6 (lane M-GBDT, pass 3; 2026-12-17 `GradientBoosting.from_text`, which replaced HostGBDT): the
#: booster (kind 1) whose SAVED MODEL travels in its NEW words, made by name through the C library on the column its
#: `device` names (gbdt/gbdt_schema.mojo `gbdt_text_model_hook`; core/schema/gbdt.json GradientBoosting.from_text): [6, a
#: config carrying the loss, THE SAVED MODEL (B the text's byte count, ceil(B / 4) words of four bytes each,
#: little-endian, features, approx_dim, n_classes (0 None), bias, M, the M category-map words as 2 M exact 32-bit
#: halves (low, high: a 64-bit key never travels as one float64), the model word count, 0, 0]. NEW makes the state
#: FITTED by importing them as blocks 0, 2 and 3 through THE ONE IMPORT BODY (`_import`, via `_text_model_import`;
#: audit lane AUDIT-P3-M-GBDT: the lane's own copy of `_import`'s DONE step is gone); a count of 0 makes an unfitted
#: booster. The state is an ordinary GradientBoosting: predict, predict_proba, a later fit (from scratch, with the
#: saved loss) and every attribute answer as for any fitted GradientBoosting. Every other caller's kind words are
#: unchanged.
comptime _KIND_TEXT_MODEL = 6
#: NEW's kind words of HistGradientBoostingClassifier / Regressor (core/gbdt_names.mojo GBDT_KIND_HIST_*; lane w520-s4a)
comptime _KIND_HIST_CLASSIFIER = 7
comptime _KIND_HIST_REGRESSOR = 8


def _kind_word(word: Float64) raises -> Int:
    """NEW's kind word as the member kind (6 is the booster, kind 1, with its model in its words; 7 and 8 the
    HistGradientBoosting pair, served as kinds 0 and 2 with their scikit-learn words, lane w520-s4a; 5, the deleted
    HostGBDT, is refused)."""
    if word < 0.0 or word > 8.0 or word != Float64(Int(word)) or Int(word) == 5:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Gbdt member's kind word is 0, 1, 2, 3, 4, 6, 7 or 8")
    if Int(word) == _KIND_TEXT_MODEL:
        return _KIND_BOOSTER
    if Int(word) == _KIND_HIST_CLASSIFIER:
        return _KIND_CLASSIFIER
    if Int(word) == _KIND_HIST_REGRESSOR:
        return _KIND_REGRESSOR
    return Int(word)


def _text_model_span(words: _F64P, count: Int) raises -> List[Int]:
    """[first, model word count] of THE SAVED MODEL in NEW words of kind word 6 (before the feature-list tail, its
    word count last); [-1, 0] for any other kind word."""
    var cat = List[Int]()
    var hot = List[Int]()
    var head = _feature_tail(words, count, cat, hot)
    var span: List[Int] = [-1, 0]
    if Int(words[unsafe_offset=0]) != _KIND_TEXT_MODEL:
        return span^
    var model_count = Int(words[unsafe_offset=head - 1]) if head >= 2 else -1
    if model_count < 0 or head - 1 - model_count < 2:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a GradientBoosting.from_text state's saved model words do not fit its words")
    span[0] = head - 1 - model_count
    span[1] = model_count
    return span^


def _text_model_import[I: GbdtMemberImage](call: _CallPtr, words: _F64P, first: Int, count: Int) raises:
    """THE SAVED MODEL of NEW kind word 6 (`_KIND_TEXT_MODEL`) imported into the state NEW just made (`call.state`)
    through THE ONE IMPORT BODY (`_import`): block FAMILY (the text's int32 words), FAMILY + 2 (the category map's
    int64 words, rebuilt exactly from their 32-bit halves) when it has one, then SCALARS [features, approx_dim,
    n_classes, bias, 0, 0, 0, text bytes, 0] with MEMBER_IMPORT_DONE: the same blocks, checks and words an import of
    a saved state takes (`_import`'s byte count, dimension and category-map checks refuse here, at NEW). The call's
    block, flags and X are the NEW call's again on return. Once per construction; the loops are over the model's
    own words (decoded once, as an import copies them once)."""
    if count < 7:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a GradientBoosting.from_text state's saved model words are [bytes, text words, features, approx_dim, "
                    + "n_classes, bias, map count, map halves]")
    var nbytes = Int(words[unsafe_offset=first])
    var text_words = (nbytes + 3) // 4
    if nbytes < 1 or 1 + text_words + 5 > count:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the GradientBoosting.from_text model text words are shorter than its byte count")
    var packed = List[Int32](length=text_words, fill=Int32(0))
    for k in range(text_words):  # small-loop(the model text's words, once per construction)
        packed[k] = bitcast[DType.int32](UInt32(Int(words[unsafe_offset=first + 1 + k])))
    var at = first + 1 + text_words
    var map_count = Int(words[unsafe_offset=at + 4])
    if map_count < 0 or at + 5 + 2 * map_count != first + count:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the GradientBoosting.from_text category map words do not fit its model words")
    var cat_map = List[UInt64](length=max(map_count, 1), fill=UInt64(0))
    for k in range(map_count):  # small-loop(the category map's words, once per construction)
        var low = UInt64(Int(words[unsafe_offset=at + 5 + 2 * k]))
        var high = UInt64(Int(words[unsafe_offset=at + 6 + 2 * k]))
        cat_map[k] = low | (high << 32)
    var scalars: List[Float64] = [words[unsafe_offset=at], words[unsafe_offset=at + 1], words[unsafe_offset=at + 2], words[unsafe_offset=at + 3], 0.0, 0.0, 0.0,
                                  Float64(nbytes), 0.0]
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
    var block = call[].block
    var flags = call[].flags
    var x = call[].x
    try:
        call[].flags = 0
        call[].block = MEMBER_BLOCK_FAMILY
        call[].x = MemberMatrix(Int(packed.unsafe_ptr()), 1, text_words, MEMBER_I32)
        _import[I](slot, call)
        if map_count > 0:
            call[].block = MEMBER_BLOCK_FAMILY + 2
            call[].x = MemberMatrix(Int(cat_map.unsafe_ptr()), 1, map_count, MEMBER_I64)
            _import[I](slot, call)
        call[].block = MEMBER_BLOCK_SCALARS
        call[].flags = MEMBER_IMPORT_DONE
        call[].x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, _SCALARS, MEMBER_F64)
        _import[I](slot, call)
    finally:
        call[].block = block
        call[].flags = flags
        call[].x = x
    _ = len(packed)  # the three blocks are read through their addresses by `_import` (copied in): kept past it
    _ = len(cat_map)
    _ = len(scalars)


def _feature_tail(words: _F64P, count: Int, mut cat: List[Int], mut hot: List[Int]) raises -> Int:
    """NEW's feature-list tail (lane mf-img3): `[..., cat indices, one-hot
    indices, C, H]` at the end of the words; the count of the words before
    it (the kind word and the config)."""
    if count < 4:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Gbdt member takes its kind word, its config words and its feature-list tail")
    var h = Int(words[unsafe_offset=count - 1])
    var c = Int(words[unsafe_offset=count - 2])
    if h < 0 or c < 0 or c + h + 4 > count:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Gbdt member's feature-list tail does not fit its words")
    var start = count - 2 - c - h
    for i in range(c):  # small-loop(cat_features)
        cat.append(Int(words[unsafe_offset=start + i]))
    for i in range(h):  # small-loop(one_hot_features)
        hot.append(Int(words[unsafe_offset=start + c + i]))
    return start


def _mint(words: _F64P, count: Int) raises -> Int:
    var cat = List[Int]()
    var hot = List[Int]()
    var head = _feature_tail(words, count, cat, hot)
    var kind = _kind_word(words[unsafe_offset=0])
    # Kind word 6 (lane M-GBDT): THE SAVED MODEL before the feature-list tail, its word count last (`_KIND_TEXT_MODEL`);
    # the config words end where it starts. The model itself is imported after NEW by `_member` (`_text_model_import`)
    var model = _text_model_span(words, count)
    if model[0] >= 0:
        head = model[0]
    # Kind 3: the FeatureFreq words before the feature-list tail (module note).
    var sources = List[Int]()
    var ff_rate = 0.0
    var ff_l2 = 0.0
    var ff_seed = 0
    if kind == _KIND_FEATURE_FREQ:
        var s_count = Int(words[unsafe_offset=head - 1]) if head >= 1 else -1
        if s_count < 2 or head - 1 - s_count - 3 < 1:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an ExperimentalTwoLevelFeatureFreq member takes its settings and source columns")
        for i in range(s_count):  # small-loop(the source columns)
            sources.append(Int(words[unsafe_offset=head - 1 - s_count + i]))
        var at = head - 1 - s_count - 3
        ff_rate = words[unsafe_offset=at]
        ff_l2 = words[unsafe_offset=at + 1]
        ff_seed = seed_of_word(words[unsafe_offset=at + 2])  # the seed's int64 bits (core/gbdt_schema.mojo gbdt_feature_freq_hook)
        head = at
    # Kind 4: the five OrderedRMSE settings before the feature-list tail (module note).
    var od_trees = 0
    var od_depth = 0
    var od_border = 0
    var od_rate = 0.0
    var od_l2 = 0.0
    if kind == _KIND_ORDERED:
        if head - 5 < 2:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an OrderedRMSE member takes its five settings")
        var at = head - 5
        od_trees = Int(words[unsafe_offset=at])
        od_depth = Int(words[unsafe_offset=at + 1])
        od_border = Int(words[unsafe_offset=at + 2])
        od_rate = words[unsafe_offset=at + 3]
        od_l2 = words[unsafe_offset=at + 4]
        head = at
    # Kinds 0 and 2 (lanes w520-s4, w520-s4a): the scikit-learn classes' `_SK_WORDS` before the feature-list tail.
    var sk = List[Float64]()
    if kind == _KIND_CLASSIFIER or kind == _KIND_REGRESSOR:
        if head - _SK_WORDS < 2:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(kind) + " member takes its " + String(_SK_WORDS)
                + " scikit-learn words")
        var at = head - _SK_WORDS
        sk = List[Float64](length=_SK_WORDS, fill=0.0)
        for i in range(_SK_WORDS):  # small-loop(the scikit-learn words, once per NEW)
            sk[i] = words[unsafe_offset=at + i]
        var form = Int(sk[_SK_W_MF_FORM])
        var family = Int(sk[_SK_W_FAMILY])
        var early = Int(sk[_SK_W_EARLY])
        if (form < _SK_MF_ALL or form > _SK_MF_LOG2 or sk[_SK_W_ITER] < 0.0 or not (sk[_SK_W_VFRAC] < 1.0)
                or early < 0 or early > 2 or (family != _SK_GB and family != _SK_HGB) or not (sk[_SK_W_LEAF] >= 1.0)
                or not (sk[_SK_W_WFRAC] >= 0.0 and sk[_SK_W_WFRAC] <= 0.5) or not (sk[_SK_W_MIN_DECREASE] >= 0.0)
                or not (sk[_SK_W_CCP] >= 0.0) or not (sk[_SK_W_HUBER] >= 0.0 and sk[_SK_W_HUBER] < 1.0)
                or not (sk[_SK_W_SPLIT_FRACTION] >= 0.0 and sk[_SK_W_SPLIT_FRACTION] <= 1.0)
                or not (sk[_SK_W_LEAF_FRACTION] >= 0.0 and sk[_SK_W_LEAF_FRACTION] < 1.0)
                or not (sk[_SK_W_INTERACTION] >= 0.0 and sk[_SK_W_INTERACTION] <= 2.0)
                or not (sk[_SK_W_CLASS_WEIGHT] == 0.0 or sk[_SK_W_CLASS_WEIGHT] == 1.0)
                or not (sk[_SK_W_SCORING] >= 0.0)
                or not (sk[_SK_W_CATEGORICAL] >= 0.0 and sk[_SK_W_CATEGORICAL] <= 5.0)):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(kind) + " member's scikit-learn words are out of range")
        head = at
    var copied = List[Float64](length=head, fill=0.0)
    unsafe_memcpy(dest=copied.unsafe_ptr(), src=words, count=head)
    var config = gbdt_config_of_words(copied^, 1)
    # The scikit-learn classes' losses (gbdt/gbdt_schema.mojo `_sk_learner`); a classifier of more than two classes
    # switches to MultiClass at its fit (`_sk_fit_config`).
    if kind == _KIND_CLASSIFIER and not (config.loss == "Logloss" or config.loss == "Exponential"):
        raise Error("mojolearn: GradientBoostingClassifier fits the log loss and the exponential loss only")
    if kind == _KIND_REGRESSOR and not (config.loss == "RMSE" or config.loss == "MAE" or config.loss == "Quantile"
                                        or config.loss == "Poisson" or config.loss == "Gamma"):
        raise Error("mojolearn: GradientBoostingRegressor fits the squared error, absolute error, Huber, quantile, "
            + "Poisson and gamma losses only")
    if (kind == _KIND_FEATURE_FREQ or kind == _KIND_ORDERED) and config.loss != "RMSE":
        raise Error("mojolearn: " + _name(kind) + " fits loss_function='RMSE' only")
    # the state is built here, outside the store's lock (a default state is unfitted, with no resident model and
    # nothing parsed), then minted (core/member_store.mojo)
    var state = GbdtMemberSlot()
    state.kind = kind
    state.base_config = config.copy()
    state.config = config^
    state.sk = sk^
    state.cat_given = cat^
    state.hot_given = hot^
    state.ff_sources = sources^
    state.ff_rate = ff_rate
    state.ff_l2 = ff_l2
    state.ff_seed = ff_seed
    state.od_trees = od_trees
    state.od_depth = od_depth
    state.od_border = od_border
    state.od_rate = od_rate
    state.od_l2 = od_l2
    return _STORE.mint(state^)


# ---- THE FOLD ROUTE (lane vdf-scope-trees2b, 2026-11-24): MEMBER_CAN_ROW_INDEX
# and MEMBER_CAN_SCOPE (core/member_fold_x.mojo, the pattern of
# glm/linear_member.mojo `_fold_op`). The caller hands the WHOLE host X, the
# fold's row numbers and, inside a `resident()` scope, the scope and X's pin.
# PREDICT / PREDICT_PROBA / DECISION / SCORE of a fitted state without a
# category map on a resident image: X is kept resident in the scope's x_prep
# cache (or a slot this call owns), the fold's rows are taken ON THE DEVICE and
# the resident predict copies the slot into its staging buffer
# (gbdt/resident_model.mojo `_predict_device`, XG_CAP_SLOT_X): the rows never
# visit the host.
#
# FIT (lane vdf-scope-trees4): the device quantizer is the default of every GPU
# image (gbdt/gpu_data/sym_feat_switches.mojo GBDT_QUANT_DEVICE, promoted on the
# L40S A/B of 2026-12-15; an image built with
# -D MOJOLEARN_GBDT_QUANT_DEVICE_OFF answers no XG_CAP_FIT_SLOT_X), so on an image
# with XG_CAP_FIT_SLOT_X a raw float fit (no cat_features;
# nan_mode='Forbidden' refuses by a device NaN
# scan of the slot, XG_SLOT_NAN) hands the fold slot to the ROW-MAJOR fit, whose upload
# is one device-to-device copy (gbdt/train.mojo `_qd_upload_float_columns`), and
# to the importances (gbdt/gpu_importance.mojo): X never visits the host. A
# one_hot_features fit (lane vdf2-gbdtcat) hands the slot to the column-major
# fit, whose trainer lays it out column-major on the device
# (`_rows_to_device_columns`) and reads its one-hot columns there; an eval set is
# the caller's own host input on either route. A cat_features fit (lane
# vdf2-gbdtcat2) takes the column-major route too: its category map is fitted
# over the slot on the device (XG_SLOT_CATEGORY_FIT, the codes written into
# the slot, only the distinct keys come home). A text X's cat_keys (host keys
# of the caller's cells) and an image without the slot bits take the fold's
# rows of X on the host (`member_fold_take_f32`, row chunks across the host's
# cores), as the caller's gather did. y, the weights
# and the group ids are columns of the base taken through the index on the
# host (the y words cross the bus as the entry uploads them). Same bytes as the
# caller's host gather: a byte copy of the same rows in the same order (no bit
# moves).
#
# CATEGORIES AND PAIRS (lane vdf-scope-trees4) take the same route: a fold's
# categorical keys (`cat_keys`, one row per categorical column, one column per
# BASE row) are the base's key columns taken through the index (host keys: the
# category map is a host map), and the fold's PairLogit pairs are the base's
# pairs (numbered in BASE rows) whose two ends are both fold rows, renumbered
# to fold positions in their given order, with their weights (CatBoost's cv
# keeps exactly the pairs inside the fold). A fold with a repeated row reads
# no pairs (a pair end would name two rows): refused in words.


def _route_slot_x(call: _CallPtr) -> Bool:
    """Whether the route's image reads the fold word in its resident
    predict and ships the x_prep family store (asked with the
    capabilities, once per member class at the caller's UNPACK)."""
    try:
        if not xg_slot_x(entry_ref_gil_free(call[].route.entry)):
            return False
    except:
        return False
    return member_fold_store_ready(call)


def _fold_kind(kind: Int) -> Bool:
    """The kinds with the fold route: the classifier, the booster and the
    regressor (the FeatureFreq and ordered fits read their own row words; a
    saved model has no fit)."""
    return kind == _KIND_CLASSIFIER or kind == _KIND_BOOSTER or kind == _KIND_REGRESSOR


def _fold_take(view: MemberMatrix, fold: MemberFoldX, base_rows: Int, mut keep: List[UInt64],
               what: String) raises -> MemberMatrix:
    """The fold's rows of a dense host 4- or 8-byte view (the targets, the
    weights or the group ids), into `keep` (which the caller holds until the
    operation returned)."""
    if view.home == MEMBER_HOME_DEVICE or not view.dense_host(view.dtype):
        raise Error("TypeError: a Gbdt member reads " + what + " as a dense host view")
    if view.rows != base_rows:
        raise Error("ValueError: " + what + " and X have different numbers of rows")
    keep = List[UInt64](unsafe_uninit_length=max(fold.rows * view.cols, 1))
    member_fold_take_view(view, fold.index, fold.rows, Int(keep.unsafe_ptr()))
    return MemberMatrix(Int(keep.unsafe_ptr()), fold.rows, view.cols, view.dtype)


#: Rows (or pairs) of one host task of the fold's key and pair takes.
comptime _FOLD_KEY_CHUNK = 16384


def _fold_keys(keys: MemberMatrix, fold: MemberFoldX, base_rows: Int, mut keep: List[UInt64],
               what: String) raises -> MemberMatrix:
    """The fold's columns of the caller's categorical keys (`n_cat` rows of
    int64 words, one column per BASE row): row c, column r of the result is
    base key `index[r]` of column c, split over the host workers (index
    bookkeeping of host keys; no X word is read)."""
    if not keys.dense_host(MEMBER_I64):
        raise Error("TypeError: a Gbdt member reads " + what + " as a dense host int64 view")
    if keys.cols != base_rows:
        raise Error("mojolearn: internal error (please report it): " + what + " has " + String(keys.cols) + " columns for " + String(base_rows)
                    + " rows of X")
    var n_cat = keys.rows
    var rows = fold.rows
    keep = List[UInt64](unsafe_uninit_length=max(n_cat * rows, 1))
    var src = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=keys.data)
    var dst = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(keep.unsafe_ptr()))
    var index = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=fold.index)
    var per = max(1, (rows + _FOLD_KEY_CHUNK - 1) // _FOLD_KEY_CHUNK)
    var tasks = n_cat * per

    def task(unit: Int) {imm src, imm dst, imm index, imm per, imm rows, imm base_rows}:
        var c = unit // per
        var lo = (unit % per) * _FOLD_KEY_CHUNK
        for r in range(lo, min(rows, lo + _FOLD_KEY_CHUNK)):  # native data loop (one task's keys of one column)
            dst[unsafe_offset=c * rows + r] = src[unsafe_offset=c * base_rows + Int(index[unsafe_offset=r])]

    host_parallelize(task, tasks, 2 * n_cat * rows)
    return MemberMatrix(Int(keep.unsafe_ptr()), n_cat, rows, MEMBER_I64)


@always_inline
def _fold_pair_end(data: Int, wide: Bool, at: Int, base_rows: Int) -> Int:
    """A pair end inside the base, else -1."""
    var v = _pair_end(data, wide, at)
    return v if (v >= 0 and v < base_rows) else -1


def _fold_pairs(call: _CallPtr, fold: MemberFoldX, base_rows: Int, mut keep: List[Int64],
                mut keep_w: List[Float32]) raises -> Tuple[MemberMatrix, MemberMatrix]:
    """The fold's PairLogit pairs (module note above): the base's pairs
    whose two ends are fold rows, renumbered to fold positions in their
    given order, and their weights (none given: none). Three passes over
    the host workers: the base-to-fold position map (and the refusal of a
    repeated fold row), the kept count per task, the writes at each task's
    offset (so the order is the given order)."""
    var view = call[].pairs
    if view.home == MEMBER_HOME_DEVICE or not (view.dense_host(MEMBER_I64) or view.dense_host(MEMBER_I32)):
        raise Error("TypeError: a Gbdt member reads pairs as a dense host int32 or int64 view")
    if view.cols != 2:
        raise Error("mojolearn: Length of pairs[0] isn't equal to 2.")
    var m = view.rows
    var rows = fold.rows
    var position = List[Int64](length=max(base_rows, 1), fill=Int64(-1))
    var pos = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(position.unsafe_ptr()))
    var index = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=fold.index)
    var row_tasks = max(1, (rows + _FOLD_KEY_CHUNK - 1) // _FOLD_KEY_CHUNK)

    def place(unit: Int) {imm pos, imm index, imm rows}:
        var lo = unit * _FOLD_KEY_CHUNK
        for r in range(lo, min(rows, lo + _FOLD_KEY_CHUNK)):  # native data loop (one task's fold rows)
            pos[unsafe_offset=Int(index[unsafe_offset=r])] = Int64(r)

    host_parallelize(place, row_tasks, 4 * rows)
    var repeats = List[UInt8](length=row_tasks, fill=UInt8(0))
    var rep_p = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(repeats.unsafe_ptr()))

    def verify(unit: Int) {imm pos, imm index, imm rows, imm rep_p}:
        var lo = unit * _FOLD_KEY_CHUNK
        for r in range(lo, min(rows, lo + _FOLD_KEY_CHUNK)):  # native data loop (one task's fold rows)
            if pos[unsafe_offset=Int(index[unsafe_offset=r])] != Int64(r):
                rep_p[unsafe_offset=unit] = UInt8(1)
                return

    host_parallelize(verify, row_tasks, 4 * rows)
    for t in range(row_tasks):  # small-loop(tasks): one flag per host task
        if repeats[t] != UInt8(0):
            raise Error("ValueError: a Gbdt member reads pairs only over a fold without repeated rows")
    var data = view.data
    var wide = view.dtype == MEMBER_I64
    var weighted = call[].pairs_weight.rows > 0
    var wsrc = 0
    if weighted:
        _dense(call[].pairs_weight, MEMBER_F32, "pairs_weight")
        if call[].pairs_weight.rows * call[].pairs_weight.cols != m:
            raise Error("mojolearn: len(pairs_weight) = " + String(call[].pairs_weight.rows * call[].pairs_weight.cols)
                        + " is not equal to len(pairs) = " + String(m) + " ")
        wsrc = call[].pairs_weight.data
    var pair_tasks = max(1, (m + _FOLD_KEY_CHUNK - 1) // _FOLD_KEY_CHUNK)
    var counts = List[Int](length=pair_tasks + 1, fill=0)
    var cnt = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(counts.unsafe_ptr()))
    var firsts = List[Int](length=pair_tasks, fill=-1)
    var first_p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(firsts.unsafe_ptr()))

    def count(unit: Int) {imm data, imm wide, imm pos, imm cnt, imm first_p, imm m, imm base_rows}:
        var lo = unit * _FOLD_KEY_CHUNK
        var kept = 0
        for i in range(lo, min(m, lo + _FOLD_KEY_CHUNK)):  # native data loop (one task's pairs)
            var w0 = _fold_pair_end(data, wide, 2 * i, base_rows)
            var w1 = _fold_pair_end(data, wide, 2 * i + 1, base_rows)
            if w0 < 0 or w1 < 0 or w0 == w1:
                first_p[unsafe_offset=unit] = i  # the door's refusal of the first bad pair (below)
                return
            if pos[unsafe_offset=w0] >= 0 and pos[unsafe_offset=w1] >= 0:
                kept += 1
        cnt[unsafe_offset=unit + 1] = kept

    host_parallelize(count, pair_tasks, 16 * m)  # a pair: two ends read, tested and looked up
    for t in range(pair_tasks):  # small-loop(tasks): the first task that noted a bad pair (index order)
        if firsts[t] >= 0:
            _pair_refuse(data, wide, firsts[t], base_rows)
    for t in range(pair_tasks):  # small-loop(tasks): the running offset of each host task
        counts[t + 1] += counts[t]
    var total = counts[pair_tasks]
    keep = List[Int64](length=max(2 * total, 2), fill=Int64(0))
    keep_w = List[Float32](length=max(total, 1), fill=Float32(1.0))
    var out = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(keep.unsafe_ptr()))
    var out_w = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(keep_w.unsafe_ptr()))

    def write(unit: Int) {imm data, imm wide, imm pos, imm cnt, imm m, imm base_rows, imm out, imm out_w,
                          imm weighted, imm wsrc}:
        var lo = unit * _FOLD_KEY_CHUNK
        var at = cnt[unsafe_offset=unit]
        var ws = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=wsrc)
        for i in range(lo, min(m, lo + _FOLD_KEY_CHUNK)):  # native data loop (one task's pairs)
            var w0 = _fold_pair_end(data, wide, 2 * i, base_rows)
            var w1 = _fold_pair_end(data, wide, 2 * i + 1, base_rows)
            if pos[unsafe_offset=w0] >= 0 and pos[unsafe_offset=w1] >= 0:
                out[unsafe_offset=2 * at] = pos[unsafe_offset=w0]
                out[unsafe_offset=2 * at + 1] = pos[unsafe_offset=w1]
                if weighted:
                    out_w[unsafe_offset=at] = ws[unsafe_offset=i]
                at += 1

    host_parallelize(write, pair_tasks, 16 * m)
    _ = len(position)  # read by every task above
    _ = len(counts)
    _ = len(firsts)
    if total == 0:
        raise Error("ValueError: no pair of the given pairs has both rows in this fold")
    var pairs = MemberMatrix(Int(keep.unsafe_ptr()), total, 2, MEMBER_I64)
    var weights = MemberMatrix(Int(keep_w.unsafe_ptr()), total, 1) if weighted else MemberMatrix()
    return (pairs, weights)


def _handoff_device(slot: _SlotPtr, call: _CallPtr, operation: Int) -> Bool:
    """Whether this operation reads a slot X on the device: the fold route's own rule (`_fold_op`): a fit on an image
    whose trainer reads the slot (no text keys), a query of a fitted model through the resident predict that reads it
    (its categorical columns coded in a slot of their own first, `_handoff_op`; keys given with a table are host words).
    One capability call (the image's words)."""
    var caps = 0
    try:
        caps = xg_caps(entry_ref_gil_free(call[].route.entry))
    except:
        return False
    var device: Bool
    if operation == MEMBER_OP_FIT:
        device = (caps & XG_CAP_FIT_SLOT_X) != 0 and call[].cat_keys.rows == 0
    else:
        device = (slot[].fitted and (len(slot[].cat_map) == 0 or call[].cat_keys.rows == 0)
                  and (caps & XG_CAP_RESIDENT) != 0 and (caps & XG_CAP_SLOT_X) != 0)
    return device and member_fold_store_ready(call)


def _handoff_op[I: GbdtMemberImage](slot: _SlotPtr, call: _CallPtr, operation: Int) raises:
    """THE DEVICE HAND-OFF (lane w29-device-io; core/member_abi.mojo): FIT / PREDICT / PREDICT_PROBA / DECISION /
    SCORE of a hand-off X. Where the fold route reads its slot on the device (`_handoff_device`), the slot's fold word
    (core/member_device_io.mojo `member_handoff_enter`: its deferred test on the device); a query of a fitted model with a
    category map reads a second slot, the rows with the map's codes in their categorical columns
    (`member_handoff_codes`, on the device: lane w833; the rows were read home and coded there). A call that brings its
    keys as host words (a table's text columns) reads the slot home once (counted, RUC_HANDOFF) and runs the host route.
    Views and flags restored and the second slot freed on every path."""
    var name = _name(slot[].kind)
    if operation == MEMBER_OP_FIT and not _fold_kind(slot[].kind) and slot[].kind != _KIND_FEATURE_FREQ and (
            slot[].kind != _KIND_ORDERED):
        raise Error("TypeError: a " + name + " member fits a hand-off X only as a fitting kind")
    var device = _handoff_device(slot, call, operation)
    var x = call[].x
    var home = List[Float32]()
    var coded = MemberHandoff()
    var saved = MemberHandoffSaved(x, call[].flags)
    if device and len(slot[].cat_map) > 0 and x.cols == slot[].features and (
            operation != MEMBER_OP_FIT or _sk_warm_sets(slot)):
        # (another width goes on to the query's own refusal) (audit w1070a) A WARM HistGradientBoosting fit with
        # categorical features keeps the first fit's categories: its rows are coded with the kept map on the device,
        # as a query's are, and `_fit_body` (`sets_kept`) reads the slot so coded
        coded = member_handoff_codes(call[].route, x, Int(slot[].cat_map.unsafe_ptr()), len(slot[].cat_map))
        call[].x = coded.view()
    elif device and operation == MEMBER_OP_FIT and len(slot[].cat_given) > 0:
        # (lane w1179) any other categorical fit writes its codes over the rows it reads (`xg_slot_category_fit`): over a
        # copy, for the slot is the caller's, and the next member of a composition reads the same one
        coded = member_handoff_copy(call[].route, x)
        call[].x = coded.view()
    var y_home = List[Float32]()
    var w_home = List[Float32]()
    if device:
        # `saved` holds the caller's own X view and flags; (lane w1090d) a fit's y in a slot is its word from here on too
        var entered = member_handoff_enter(call, name)
        entered.x = saved.x  # (the caller's rows, not the coded ones)
        entered.flags = saved.flags
        saved = entered  # (its y's and its weights' views too)
    else:
        if call[].row_index.rows > 0 or call[].column_index.rows > 0:
            raise Error("TypeError: a " + name + " member reads a hand-off X whole (no row or column index)")
        home = List[Float32](length=max(x.rows * x.cols, 1), fill=Float32(0))
        member_handoff_read_view(call[].route, x, Int(home.unsafe_ptr()))
        if member_is_handoff(call[].y):
            # (lane w1090d) the host route reads y there too: brought home beside X, counted
            y_home = member_handoff_home(call[].route, call[].y)
            saved.y = call[].y
            saved.y_there = True
            call[].y = MemberMatrix(member_words_view(y_home, saved.y.rows, saved.y.cols).data, saved.y.rows, saved.y.cols,
                                    saved.y.dtype)
        if member_is_handoff(call[].weights):
            # (lane w1132b) and its sample weights
            w_home = member_handoff_home(call[].route, call[].weights)
            saved.weights = call[].weights
            saved.w_there = True
            call[].weights = member_words_view(w_home, saved.weights.rows, saved.weights.cols)
        call[].x = MemberMatrix(Int(home.unsafe_ptr()), x.rows, x.cols)
    try:
        if operation == MEMBER_OP_FIT:
            _fit[I](slot, call)
        elif operation == MEMBER_OP_PREDICT:
            _predict(slot, call)
        elif operation == MEMBER_OP_PREDICT_PROBA:
            _proba(slot, call)
        elif operation == MEMBER_OP_DECISION:
            _decision(slot, call)
        else:
            _score(slot, call)
    finally:
        saved.restore(call)
        member_handoff_free(coded)
    _ = len(home)  # read through the call above
    _ = len(y_home)
    _ = len(w_home)


def _fold_op[I: GbdtMemberImage](slot: _SlotPtr, call: _CallPtr, operation: Int) raises:
    """FIT / PREDICT / PREDICT_PROBA / DECISION / SCORE over the rows
    `call.row_index` of the WHOLE host X (the fold route above). The call's
    views are restored before this returns or raises."""
    var name = _name(slot[].kind)
    if not _fold_kind(slot[].kind):
        raise Error("TypeError: a " + name + " member reads whole host views (no row index)")
    if call[].column_index.rows > 0:
        raise Error("TypeError: a Gbdt member reads no column index")
    if operation != MEMBER_OP_FIT and (call[].pairs.rows > 0 or call[].pairs_weight.rows > 0):
        raise Error("TypeError: a Gbdt member reads pairs only at fit")
    var x = call[].x
    var y = call[].y
    var weights = call[].weights
    var groups = call[].groups
    var keys = call[].cat_keys
    var pairs = call[].pairs
    var pairs_weight = call[].pairs_weight
    var index = call[].row_index
    var fold = MemberFoldX()
    # ONE capability call per fold operation (the image's words; the host
    # image answers none of the slot bits)
    var caps = 0
    try:
        caps = xg_caps(entry_ref_gil_free(call[].route.entry))
    except:
        caps = 0
    var device: Bool
    if operation == MEMBER_OP_FIT:
        # lane vdf2-gbdtcat: one_hot_features and an eval set read the slot
        # too (the trainer lays it out column-major on the device; the eval
        # set is the caller's own host input, never a fold take). Lane
        # vdf2-gbdtcat2: a cat_features fit too, its category map fitted over
        # the slot on the device (XG_SLOT_CATEGORY_FIT); only a text X's
        # cat_keys (the caller's host keys) still take host rows.
        # (audit w1070a) a warm fit that keeps a category map takes host rows: the kept map is applied to them
        # (`_fit_body`, `sets_kept`); the fold slot has no coded twin. One compare a fold fit of an unfitted state
        device = (caps & XG_CAP_FIT_SLOT_X) != 0 and keys.rows == 0 and not _sk_warm_sets(slot)
    else:
        device = (slot[].fitted and len(slot[].cat_map) == 0 and (caps & XG_CAP_RESIDENT) != 0
                  and (caps & XG_CAP_SLOT_X) != 0)
    if device:
        device = member_fold_store_ready(call)
    var host_x = List[Float32]()
    var keep_y = List[UInt64]()
    var keep_w = List[UInt64]()
    var keep_g = List[UInt64]()
    var keep_k = List[UInt64]()
    var keep_p = List[Int64]()
    var keep_pw = List[Float32]()
    var failure = String("")
    try:
        _dense(x, MEMBER_F32, "X")
        if device:
            member_fold_x_open(call, fold, name)
            call[].x = MemberMatrix(fold.word(), fold.rows, fold.cols)
        else:
            member_fold_index(call, fold, name)
            host_x = List[Float32](unsafe_uninit_length=max(fold.rows * fold.cols, 1))
            member_fold_take_f32(x.data, fold.index, fold.rows, fold.cols, Int(host_x.unsafe_ptr()))
            call[].x = MemberMatrix(Int(host_x.unsafe_ptr()), fold.rows, fold.cols)
        if (operation == MEMBER_OP_FIT or operation == MEMBER_OP_SCORE) and y.rows > 0:
            call[].y = _fold_take(y, fold, x.rows, keep_y, "y")
        if operation == MEMBER_OP_FIT and weights.rows > 0:
            call[].weights = _fold_take(weights, fold, x.rows, keep_w, "sample_weight")
        if operation == MEMBER_OP_FIT and groups.rows > 0:
            call[].groups = _fold_take(groups, fold, x.rows, keep_g, "group_id")
        if keys.rows > 0:
            call[].cat_keys = _fold_keys(keys, fold, x.rows, keep_k, "cat_keys")
        if operation == MEMBER_OP_FIT and pairs.rows > 0:
            var taken = _fold_pairs(call, fold, x.rows, keep_p, keep_pw)
            call[].pairs = taken[0]
            call[].pairs_weight = taken[1]
        call[].row_index = MemberMatrix()
        if operation == MEMBER_OP_FIT:
            _fit[I](slot, call)
        elif operation == MEMBER_OP_PREDICT:
            _predict(slot, call)
        elif operation == MEMBER_OP_PREDICT_PROBA:
            _proba(slot, call)
        elif operation == MEMBER_OP_DECISION:
            _decision(slot, call)
        else:
            _score(slot, call)
    except error:
        failure = String(error)
    call[].x = x
    call[].y = y
    call[].weights = weights
    call[].groups = groups
    call[].cat_keys = keys
    call[].pairs = pairs
    call[].pairs_weight = pairs_weight
    call[].row_index = index
    member_fold_x_finish(fold, name, failure^)
    _ = host_x^
    _ = keep_y^
    _ = keep_w^
    _ = keep_g^
    _ = keep_k^
    _ = keep_p^
    _ = keep_pw^


def _dense(view: MemberMatrix, dtype: Int, what: String) raises:
    if view.home == MEMBER_HOME_DEVICE or not view.dense_host(dtype):
        var words = String("float32") if dtype == MEMBER_F32 else (
            String("float64") if dtype == MEMBER_F64 else String("int32"))
        raise Error("TypeError: a Gbdt member reads " + what + " as a dense host " + words + " view")


def _column_major(src: Int, rows: Int, cols: Int) -> List[Float32]:
    """A row-major float32 block as column-major words (the layout the
    image's column-major fit and per-call parse read; the fit door admits X
    in that order with the same one copy), split by columns over the host
    workers."""
    var out = List[Float32](length=max(rows * cols, 1), fill=0.0)
    var source = _F32P(unsafe_from_address=src)
    var target = _F32P(unsafe_from_address=Int(out.unsafe_ptr()))
    var tasks = host_predict_task_count_work(cols, rows * cols)
    var chunk = host_predict_chunk(cols, tasks)

    def task(unit: Int) {imm source, imm target, imm chunk, imm rows, imm cols}:
        for j in range(unit * chunk, min((unit + 1) * chunk, cols)):  # native data loop (one host task's columns)
            for i in range(rows):  # native data loop (the column's rows)
                target[unsafe_offset=j * rows + i] = source[unsafe_offset=i * cols + j]

    host_parallelize(task, tasks)
    return out^


def _has_nan(src: Int, count: Int) -> Bool:
    """Whether a float32 block holds a NaN (per-task flags)."""
    var tasks = host_predict_task_count_work(count, count)
    var chunk = host_predict_chunk(count, tasks)
    var flags = List[UInt8](length=max(tasks, 1), fill=0)
    var source = _F32P(unsafe_from_address=src)
    var marks = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(flags.unsafe_ptr()))

    def task(unit: Int) {imm source, imm marks, imm chunk, imm count}:
        for i in range(unit * chunk, min((unit + 1) * chunk, count)):  # native data loop (one host task's cells)
            if source[unsafe_offset=i] != source[unsafe_offset=i]:
                marks[unsafe_offset=unit] = 1
                return

    host_parallelize(task, tasks)
    for t in range(len(flags)):  # small-loop(tasks): one flag per host task
        if flags[t] != 0:
            return True
    return False


def _code_classes(src: Int, rows: Int, loss: String) raises -> Int:
    """`_codes` of the fit door on the member's float32 class codes: the
    number of distinct codes, refused in the door's words when a label is not
    a finite nonnegative integer, when fewer than two classes are present or
    when the codes are not 0..k-1 (two passes split over the host workers:
    the range, then the presence of each code)."""
    var tasks = host_predict_task_count_work(rows, rows)
    var chunk = host_predict_chunk(rows, tasks)
    var source = _F32P(unsafe_from_address=src)
    var lows = List[Float32](length=max(tasks, 1), fill=Float32(3.0e38))
    var highs = List[Float32](length=max(tasks, 1), fill=Float32(-1.0))
    var bads = List[UInt8](length=max(tasks, 1), fill=0)
    var lo_p = _F32P(unsafe_from_address=Int(lows.unsafe_ptr()))
    var hi_p = _F32P(unsafe_from_address=Int(highs.unsafe_ptr()))
    var bad_p = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(bads.unsafe_ptr()))

    def scan(unit: Int) {imm source, imm lo_p, imm hi_p, imm bad_p, imm chunk, imm rows}:
        for i in range(unit * chunk, min((unit + 1) * chunk, rows)):  # native data loop (one host task's rows)
            var v = source[unsafe_offset=i]
            # (a float32 at or above 2**24 is an integer; Int() of it is exact
            # below 1e15, and such a code is past the rows: not dense, below.)
            if not isfinite(v) or v < 0 or (v < Float32(1.0e15) and Float32(Int(v)) != v):
                bad_p[unsafe_offset=unit] = 1
                return
            lo_p[unsafe_offset=unit] = min(lo_p[unsafe_offset=unit], v)
            hi_p[unsafe_offset=unit] = max(hi_p[unsafe_offset=unit], v)

    host_parallelize(scan, tasks)
    var low = Float32(3.0e38)
    var high = Float32(-1.0)
    for t in range(len(bads)):  # small-loop(tasks): one range per host task
        if bads[t] != 0:
            raise Error("mojolearn: " + loss + " labels must be finite nonnegative integer class codes")
        low = min(low, lows[t])
        high = max(high, highs[t])
    if rows == 0 or low == high:
        raise Error("mojolearn: " + loss + " needs at least two classes")
    if high >= Float32(rows):
        raise Error("mojolearn: " + loss + " labels must be dense class codes 0..k-1; encode labels before fitting")
    var top = Int(high)
    if top >= rows:
        raise Error("mojolearn: " + loss + " labels must be dense class codes 0..k-1; encode labels before fitting")
    var width = top + 1
    var seen = List[UInt8](length=max(tasks, 1) * width, fill=0)
    var seen_p = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(seen.unsafe_ptr()))

    def mark(unit: Int) {imm source, imm seen_p, imm chunk, imm rows, imm width}:
        for i in range(unit * chunk, min((unit + 1) * chunk, rows)):  # native data loop (one host task's rows)
            seen_p[unsafe_offset=unit * width + Int(source[unsafe_offset=i])] = 1

    host_parallelize(mark, tasks)
    var k = 0
    for c in range(width):  # native data loop (the codes; tasks per code are a small-loop)
        var any = False
        for t in range(max(tasks, 1)):  # small-loop(tasks)
            if seen[t * width + c] != 0:
                any = True
                break
        if any:
            k += 1
    if k != width:
        raise Error("mojolearn: " + loss + " labels must be dense class codes 0..k-1; encode labels before fitting")
    return k


def _slot_code_classes(call: _CallPtr, loss: String) raises -> Int:
    """`_code_classes` of the booster's float32 labels in a slot (lane w1090d): their distinct values, found on the device
    by the library's one label coder, refused in the same words. Only the classes come home."""
    var words = List[UInt64]()
    var coded = MemberLeft(member_handoff_label_codes(
        call[].route, member_word_view(call[].y.data, call[].y.rows, call[].y.cols), words))
    var k = len(words)
    if not coded.slot.given() or (k > 0 and bitcast[DType.float64](words[0]) < 0.0):
        raise Error("mojolearn: " + loss + " labels must be finite nonnegative integer class codes")
    if k < 2:
        raise Error("mojolearn: " + loss + " needs at least two classes")
    for c in range(k):  # small-loop(the classes, once per such fit)
        if bitcast[DType.float64](words[c]) != Float64(c):
            raise Error("mojolearn: " + loss + " labels must be dense class codes 0..k-1; encode labels before fitting")
    return k


struct _FitWeights(Movable):
    """What one fit's sample weights were found to hold (lane w1144; `_weights_found`): their exact sum, 0 until they are
    read, and whether a row's weight in a slot is 0 (a host fit's: `_sk_zero_weight`)."""
    var total: Float64
    var zero: Bool

    def __init__(out self):
        self.total = 0.0
        self.zero = False


def _weights_found(call: _CallPtr, entry: EntryRef, rows: Int, mut found: _FitWeights) raises -> Float64:
    """THE ONE weights body every fit of `_fit_body` takes (lane nf-pa, wave 4): one a row, finite, non-negative, a positive
    sum, which it returns; read once a fit, by whoever asks first (lane w1144: `_sk_fit_config`'s bounds that are shares of
    the weights read them in a serial pass of their own, and a slot's came home for it)."""
    if found.total > 0.0:
        return found.total
    _dense(call[].weights, MEMBER_F32, "sample weights")
    if call[].weights.rows * call[].weights.cols != rows:
        raise Error("ValueError: sample_weight has " + String(call[].weights.rows * call[].weights.cols)
                    + " values for " + String(rows) + " rows")
    if call[].weights.data < 0:
        found.total = _slot_weights_check(call, entry, call[].weights, rows, found.zero)  # (audit w1090da)
    else:
        found.total = gbdt_weights_check(call[].weights.data, rows)
    return found.total


def _slot_weights_check(call: _CallPtr, entry: EntryRef, weights: MemberMatrix, rows: Int, mut zero: Bool,
                        name: StaticString = "sample_weight") raises -> Float64:
    """`gbdt_weights_check` of the row `weights` in a slot (audit w1090da; the fit's own, or lane w1179 its held-out rows'):
    what they hold tested on the device in one pass (four flag words home), refused in the same words and order, then
    their exact sum (one double home). `zero`: whether one is 0; `name`: the argument a refusal names."""
    var marks = member_handoff_weight_marks(call[].route, weights)
    zero = (marks & HANDED_W_ZERO) != 0
    if (marks & (HANDED_W_NONFINITE | HANDED_W_NEGATIVE)) != 0:
        raise Error(admitted_weight_words(String(name), False))
    if (marks & HANDED_W_POSITIVE) == 0:
        raise Error(admitted_weight_words(String(name), True))
    return xg_weight_sum(entry, weights.data, rows)


#: a classifier fitted on one class (`_class_codes_f32`, and a slot's codes in `_fit_body`)
comptime _ONE_CLASS: StaticString = "Classifier can't train when only one class is present."


def _class_codes_f32(src: Int, rows: Int, classes: Int) raises -> List[Float32]:
    """GradientBoostingClassifier's targets: the caller's int32 class codes
    0 .. classes-1 as float32 (the adapter's `_codes_f32`), refused in the
    adapter's words for one class; the cast split over the host workers.
    Two classes are the Logloss targets 0 / 1, more the MultiClass codes
    (lane w520-s4: the classifier was binary only, "Only binary
    classification is supported")."""
    if classes < 2:
        raise Error(_ONE_CLASS)
    var out = List[Float32](length=max(rows, 1), fill=0.0)
    var tasks = host_predict_task_count_work(rows, rows)
    var chunk = host_predict_chunk(rows, tasks)
    var bads = List[UInt8](length=max(tasks, 1), fill=0)
    var source = _I32P(unsafe_from_address=src)
    var target = _F32P(unsafe_from_address=Int(out.unsafe_ptr()))
    var bad_p = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(bads.unsafe_ptr()))

    var top = Int32(classes - 1)

    def task(unit: Int) {imm source, imm target, imm bad_p, imm chunk, imm rows, imm top}:
        for i in range(unit * chunk, min((unit + 1) * chunk, rows)):  # native data loop (one host task's rows)
            var c = source[unsafe_offset=i]
            if c < 0 or c > top:
                bad_p[unsafe_offset=unit] = 1
                return
            target[unsafe_offset=i] = Float32(c)

    host_parallelize(task, tasks)
    for t in range(len(bads)):  # small-loop(tasks): one flag per host task
        if bads[t] != 0:
            raise Error("ValueError: a GradientBoostingClassifier member reads the class codes 0 .. "
                + String(classes - 1))
    return out^


def _multi_output(loss: String) -> Bool:
    return loss == "MultiClass" or loss == "MultiClassOneVsAll"


def _binary(loss: String) -> Bool:
    return loss == "Logloss" or loss == "CrossEntropy"


def _log_link(loss: String) -> Bool:
    """The regression losses fitted under the log link, whose predict is the exponential of the raw score:
    HistGradientBoostingRegressor's 'poisson' and (lane w1049) 'gamma'."""
    return loss == "Poisson" or loss == "Gamma"


def _multi_regression(loss: String) -> Bool:
    """`MULTI_REGRESSION_LOSSES` (python/mojolearn/ensemble.py): y of
    n_targets columns."""
    return loss == "MultiRMSE"


def _sorted_unique(values: List[Int]) -> List[Int]:
    """`gbdt_category_columns`: the indices ascending, without repeats."""
    var out = List[Int]()
    for k in range(len(values)):  # small-loop(cat_features): sorted insert of one index
        var at = values[k]
        var pos = 0
        while pos < len(out) and out[pos] < at:  # small-loop(out)
            pos += 1
        if pos < len(out) and out[pos] == at:
            continue
        out.append(at)
        var i = len(out) - 1
        while i > pos:  # small-loop(out)
            out[i] = out[i - 1]
            i -= 1
        out[pos] = at
    return out^


def _feature_flags(slot: _SlotPtr, cols: Int) raises -> List[UInt32]:
    """`GradientBoosting._flags`: one word per feature (bit 0 categorical,
    bit 1 one-hot), the range refusal in its words and order (cat_features,
    then one_hot_features); one zero word when neither list is given."""
    if len(slot[].cat_given) == 0 and len(slot[].hot_given) == 0:
        return List[UInt32](length=1, fill=0)
    var out = List[UInt32](length=cols, fill=0)
    if _sk_sets_form(slot) != 0:
        # (lane w1070) HistGradientBoosting's categorical columns of THIS fit (`cat_given` holds them resolved for the
        # fit's duration, `_fit`): one bin a category, the one-hot form, and no target statistic; the member codes
        # them through its own category map (`_fit_body`)
        for k in range(len(slot[].cat_given)):  # small-loop(the fit's categorical columns)
            out[slot[].cat_given[k]] = UInt32(2)
        return out^
    for which in range(2):  # small-loop(lists): the two feature-list arguments
        var name = String("cat_features") if which == 0 else String("one_hot_features")
        var count = len(slot[].cat_given) if which == 0 else len(slot[].hot_given)
        for k in range(count):  # small-loop(the feature-list indices)
            var at = slot[].cat_given[k] if which == 0 else slot[].hot_given[k]
            if at < 0 or at >= cols:
                raise Error("mojolearn: " + name + " index " + String(at) + " out of range for "
                            + String(cols) + " features")
            out[at] = out[at] | UInt32(1 if which == 0 else 2)
    return out^


def _keys_of(keys: MemberMatrix, n_cat: Int, rows: Int, what: String) raises -> Int:
    """The address of a caller's categorical keys (`MemberCall.cat_keys`:
    int64 words, one row per categorical column, one column per row of X),
    0 when not given (the columns' Float32 words are then the keys)."""
    if keys.rows == 0:
        return 0
    if not keys.dense_host(MEMBER_I64):
        raise Error("TypeError: a Gbdt member reads " + what + " as a dense host int64 view")
    if keys.rows != n_cat or keys.cols != rows:
        raise Error("mojolearn: internal error (please report it): " + what + " is " + String(keys.rows) + " x " + String(keys.cols) + " for "
                    + String(n_cat) + " categorical columns of " + String(rows) + " rows")
    return keys.data


def _category_fit(columns: List[Int], cm: Int, rows: Int, keys: MemberMatrix) raises -> List[UInt64]:
    """`gbdt_category_fit` on the member's column-major float32 block: each
    categorical column keyed from its Float32 words, or (lane mf-left4) from
    the caller's keys of a text X (`keys`, the door's `from_cells` branch),
    its map fitted and its dense codes written over it (each column's rows
    on every worker); the stored map's words (the estimator's
    `category_map_`)."""
    var maps = CategoryMaps()
    var given = _keys_of(keys, len(columns), rows, "cat_keys")
    var scratch = List[UInt64](length=max(rows, 1) if given == 0 else 1, fill=0)
    var sp = CategoryKeyPtr(unsafe_from_address=Int(scratch.unsafe_ptr()))
    for c in range(len(columns)):  # driver-loop: over the categorical columns (each column's rows run on every worker)
        var column = CategoryF32Ptr(unsafe_from_address=cm + 4 * columns[c] * rows)
        if given != 0:
            maps.fit_column(columns[c], CategoryKeyPtr(unsafe_from_address=given).unsafe_offset(c * rows), rows, column)
        else:
            category_keys_from_f32(column, rows, sp)
            maps.fit_column(columns[c], sp, rows, column)
    var words = List[UInt64](length=maps.block_words(), fill=0)
    maps.write_block(CategoryKeyPtr(unsafe_from_address=Int(words.unsafe_ptr())))
    _ = len(scratch)
    return words^


def _category_apply_map(cat_map: List[UInt64], features: Int, cm: Int, rows: Int, keys: MemberMatrix) raises:
    """`gbdt_category_apply` on a column-major float32 block (a query, or the
    fit's held-out set): the dense codes of the map `cat_map` over its
    categorical columns (a value the fit did not see takes the unseen code),
    keyed from the columns' Float32 words or from the caller's keys of a
    text X (`keys`, lane mf-left4); the map searched in place."""
    var block = CategoryKeyPtr(unsafe_from_address=Int(cat_map.unsafe_ptr()))
    var n_cat = category_block_columns(block, len(cat_map), features)
    var given = _keys_of(keys, n_cat, rows, "cat_keys")
    var scratch = List[UInt64](length=max(rows, 1) if given == 0 else 1, fill=0)
    var sp = CategoryKeyPtr(unsafe_from_address=Int(scratch.unsafe_ptr()))
    for c in range(n_cat):  # driver-loop: over the categorical columns (each column's rows run on every worker)
        var column = CategoryF32Ptr(unsafe_from_address=cm + 4 * category_block_feature(block, c) * rows)
        if given != 0:
            category_apply_column(block, c, CategoryKeyPtr(unsafe_from_address=given).unsafe_offset(c * rows), rows, column)
        else:
            category_keys_from_f32(column, rows, sp)
            category_apply_column(block, c, sp, rows, column)
    _ = len(scratch)


def _group_sizes(call: _CallPtr, rows: Int) raises -> List[UInt32]:
    """`_group_sizes` of the caller's group ids (int32 or int64, one per
    row): the run lengths of consecutive equal ids, a split group refused in
    the fit door's words (`group_runs_scan`, the door's own scan). Restored by
    nn-integrate: lane mf-left4 deleted it while the grouped fit still calls it."""
    return _id_sizes(call[].groups, rows)


def _id_sizes(view: MemberMatrix, rows: Int) raises -> List[UInt32]:
    """`_group_sizes` of one id view (the training rows' `call.groups`, or the held-out rows' `call.eval_groups`,
    lane lack-a2: the door's `_group_sizes(items[2], xe.rows)`), the same scan and words."""
    if view.home == MEMBER_HOME_DEVICE or not (view.dense_host(MEMBER_I64) or view.dense_host(MEMBER_I32)):
        raise Error("TypeError: a Gbdt member reads the group ids as a dense host int32 or int64 view")
    var n = view.rows * view.cols
    gbdt_check_group_rows(n, rows)
    var words = id_words_coded(view.data, 0 if view.dtype == MEMBER_I64 else 1, n)
    var sizes = List[Int]()
    var split = group_runs_scan(words, sizes)
    if split >= 0:
        raise Error("mojolearn: group Ids are not consecutive: the rows of group "
                    + String(words[split]) + " are split into more than one run (row " + String(split) + "); "
                    + "CatBoost requires every group's rows to be contiguous")
    var out = List[UInt32](capacity=len(sizes))
    for i in range(len(sizes)):  # native data loop (one word per group)
        out.append(UInt32(sizes[i]))
    return out^


def _category_apply(slot: _SlotPtr, cm: Int, rows: Int, keys: MemberMatrix) raises:
    """`_category_apply_map` with the state's fitted map."""
    _category_apply_map(slot[].cat_map, slot[].features, cm, rows, keys)


def _table_keys(slot: _SlotPtr, call: _CallPtr, operation: Int, mut held: List[UInt64],
                mut eval_held: List[UInt64]) raises:
    """THE TABLE X (lane old-python-core r2 F8; `MemberCall.x_text` / `x_text_info` and, for a fit's eval_set X,
    `eval_x_text` / `eval_x_text_info`; core/admission_table.mojo): a caller's X given as columns, its non-numeric
    columns' category keys admitted at the C boundary. The categorical columns are this state's (FIT: its
    cat_features, `gbdt_category_columns`; a predict: its fitted map's columns), as the old door's
    `gbdt_category_admit` read them. Each table's keyed columns are refused in the role they have here, in the old
    door's words (`_table_view_keys`); then the categorical columns' keys become `call.cat_keys` / `eval_cat_keys`
    (the encoding `_category_fit` / `_category_apply_map` read). Once per FIT or predict call, only for a table X;
    nothing for any other caller (one compare at `_member`). A state whose call refuses first (unfitted, another
    width, an index out of range, a saved model's fit) is left to that refusal, in its
    words."""
    var cols = call[].x.cols
    var columns = List[Int]()
    if operation == MEMBER_OP_FIT:
        var kind = slot[].kind
        if _sk_sets_form(slot) != 0:
            # (lane w1070; audit w1070a: here, for a fit on a table, and no longer in `_member` for every call)
            # HistGradientBoosting's categorical_features: the categorical columns of THIS X (`_sk_set_columns`),
            # which `_fit` resolves again for the fit itself (twice for a fit on a table: a few compares)
            columns = _sk_set_columns(slot, call)
        elif kind != _KIND_FEATURE_FREQ and kind != _KIND_ORDERED:
            columns = _sorted_unique(slot[].cat_given)
        for c in range(len(columns)):  # small-loop(cat_features): the range is the fit's refusal (`_feature_flags`)
            if columns[c] < 0 or columns[c] >= cols:
                return
    else:
        if not slot[].fitted or cols != slot[].features:
            return
        if len(slot[].cat_map) > 0:
            var block = CategoryKeyPtr(unsafe_from_address=Int(slot[].cat_map.unsafe_ptr()))
            var map_columns = category_block_columns(block, len(slot[].cat_map), slot[].features)
            for c in range(map_columns):  # small-loop(the map's categorical columns)
                columns.append(category_block_feature(block, c))
    if call[].x_text.rows > 0:
        call[].cat_keys = _table_view_keys("X", columns, call[].x, call[].x_text, call[].x_text_info, held)
    if operation == MEMBER_OP_FIT and call[].eval_x_text.rows > 0 and call[].eval_x.cols == cols:
        # (another width is the fit's refusal, in its words: "eval_set X has ... features")
        call[].eval_cat_keys = _table_view_keys("eval_set X", columns, call[].eval_x, call[].eval_x_text,
                                                call[].eval_x_text_info, eval_held)


def _table_view_keys(name: String, columns: List[Int], x: MemberMatrix, text: MemberMatrix, info_view: MemberMatrix,
                     mut held: List[UInt64]) raises -> MemberMatrix:
    """One table's keyed columns (`text`: keyed x rows keys; `info_view`: their info rows) against the categorical
    `columns`: each refused in the role it has, in the old door's words naming `name`; then the categorical columns'
    keys: `text` as it is when the keyed columns are exactly the categorical ones (no copy), else one block in `held`
    (a keyed column's rows, or a numeric categorical column's keys from its float32 words). Not given (rows 0): no
    categorical columns."""
    var keyed = text.rows
    var rows = x.rows
    var cols = x.cols
    if keyed == 0 or rows == 0:
        return MemberMatrix()
    if (not text.dense_host(MEMBER_I64) or text.cols != rows or not info_view.dense_host(MEMBER_I64)
            or info_view.rows != keyed or info_view.cols != TABLE_INFO_WORDS):
        raise Error("mojolearn: internal error (please report it): a Gbdt member reads a table X's keys as keyed x rows and its info rows as keyed x "
                    + String(TABLE_INFO_WORDS) + " dense host int64 views")
    var info = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=info_view.data)
    var n_cat = len(columns)
    var keyed_at = List[Int](length=max(n_cat, 1), fill=-1)
    var at = 0
    var same = keyed == n_cat
    for k in range(keyed):  # driver-loop: over the table's keyed columns (ascending feature order, as `columns`)
        var feature = Int(info[unsafe_offset=k * TABLE_INFO_WORDS])
        while at < n_cat and columns[at] < feature:  # small-loop(columns): the merge of two ascending lists
            at += 1
        if at < n_cat and columns[at] == feature:
            keyed_at[at] = k
            if at != k:
                same = False
            var why = Int(info[unsafe_offset=k * TABLE_INFO_WORDS + 4])
            if why != 0:
                raise Error(table_refusal(name, why, Int(info[unsafe_offset=k * TABLE_INFO_WORDS + 5]),
                                          Int(info[unsafe_offset=k * TABLE_INFO_WORDS + 6]), feature))
        else:
            same = False
            var why = Int(info[unsafe_offset=k * TABLE_INFO_WORDS + 1])
            if why != 0:
                raise Error(table_refusal(name, why, Int(info[unsafe_offset=k * TABLE_INFO_WORDS + 2]),
                                          Int(info[unsafe_offset=k * TABLE_INFO_WORDS + 3]), feature))
    if n_cat == 0:
        return MemberMatrix()
    if same:
        # the keyed columns are the categorical columns, in the same order: the boundary's keys as they are
        return text
    held = List[UInt64](unsafe_uninit_length=n_cat * rows)
    var base = Int(held.unsafe_ptr())
    for c in range(n_cat):  # driver-loop: over the categorical columns (a numeric one's rows run on every worker)
        var dst = base + 8 * c * rows
        if keyed_at[c] >= 0:
            unsafe_memcpy(dest=CategoryKeyPtr(unsafe_from_address=dst),
                          src=CategoryKeyPtr(unsafe_from_address=text.data + 8 * keyed_at[c] * rows),
                          count=rows)
        else:
            table_keys_of_column(x.data, rows, cols, columns[c], dst)
    return MemberMatrix(base, n_cat, rows, MEMBER_I64)


def _eval_scan(src: Int, rows: Int, codes: Bool) raises -> Tuple[Bool, Bool, Float32]:
    """One pass over the held-out targets split over the host workers (lane
    mf-left4): whether every value is the same (the door's `reduce_stat`
    min == max, `eval_constant`), whether one is not a finite nonnegative
    integer (read when `codes`: a classification loss's labels), and the
    largest value."""
    var tasks = host_predict_task_count_work(rows, rows)
    var chunk = host_predict_chunk(rows, tasks)
    var source = _F32P(unsafe_from_address=src)
    var lows = List[Float32](length=max(tasks, 1), fill=Float32(3.0e38))
    var highs = List[Float32](length=max(tasks, 1), fill=Float32(-3.0e38))
    var bads = List[UInt8](length=max(tasks, 1), fill=0)
    var lo_p = _F32P(unsafe_from_address=Int(lows.unsafe_ptr()))
    var hi_p = _F32P(unsafe_from_address=Int(highs.unsafe_ptr()))
    var bad_p = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(bads.unsafe_ptr()))

    def scan(unit: Int) {imm source, imm lo_p, imm hi_p, imm bad_p, imm chunk, imm rows, imm codes}:
        for i in range(unit * chunk, min((unit + 1) * chunk, rows)):  # native data loop (one host task's rows)
            var v = source[unsafe_offset=i]
            if codes and (not isfinite(v) or v < 0 or (v < Float32(1.0e15) and Float32(Int(v)) != v)):
                bad_p[unsafe_offset=unit] = 1
            lo_p[unsafe_offset=unit] = min(lo_p[unsafe_offset=unit], v)
            hi_p[unsafe_offset=unit] = max(hi_p[unsafe_offset=unit], v)

    host_parallelize(scan, tasks)
    var low = Float32(3.0e38)
    var high = Float32(-3.0e38)
    var bad = False
    for t in range(len(bads)):  # small-loop(tasks): one range per host task
        bad = bad or bads[t] != 0
        low = min(low, lows[t])
        high = max(high, highs[t])
    return (low == high, bad, high)


@always_inline
def _pair_end(data: Int, wide: Bool, at: Int) -> Int:
    if wide:
        return Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=data)[unsafe_offset=at])
    return Int(_I32P(unsafe_from_address=data)[unsafe_offset=at])


def _pair_refuse(data: Int, wide: Bool, i: Int, rows: Int) raises:
    """The door's refusal of pair `i` (the first bad one), in its order."""
    var w0 = _pair_end(data, wide, 2 * i)
    _pair_end_range(w0, i, 0, rows)
    var w1 = _pair_end(data, wide, 2 * i + 1)
    _pair_end_range(w1, i, 1, rows)
    raise Error("mojolearn: pairs[" + String(i) + "] pairs row " + String(w0) + " with itself")


def _pairs_words(call: _CallPtr, rows: Int, mut flat: List[UInt32], mut weights: List[Float32]) raises:
    """The door's `_pairs_arrays` on the member's views (lane mf-left4): the
    uint32 winner / loser words, each end inside the fit's rows and never a
    row paired with itself, and the float32 pair weights (ones when not
    given), each finite and nonnegative; the refusal names the first bad
    pair or weight in the door's words. The pairs and the weights are split
    over the host workers (each task notes its first bad index; tasks are in
    index order, so the first task that noted one holds the door's)."""
    var view = call[].pairs
    if view.home == MEMBER_HOME_DEVICE or not (view.dense_host(MEMBER_I64) or view.dense_host(MEMBER_I32)):
        raise Error("TypeError: a Gbdt member reads pairs as a dense host int32 or int64 view")
    if view.cols != 2:
        raise Error("mojolearn: Length of pairs[0] isn't equal to 2.")
    var m = view.rows
    var data = view.data
    var wide = view.dtype == MEMBER_I64
    flat = List[UInt32](length=2 * m, fill=0)
    var tasks = host_predict_task_count_work(m, m)
    var chunk = host_predict_chunk(m, tasks)
    var firsts = List[Int](length=max(tasks, 1), fill=-1)
    var fp = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=Int(flat.unsafe_ptr()))
    var first_p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(firsts.unsafe_ptr()))

    def check(unit: Int) {imm data, imm wide, imm fp, imm first_p, imm chunk, imm m, imm rows}:
        for i in range(unit * chunk, min((unit + 1) * chunk, m)):  # native data loop (one host task's pairs)
            var w0 = _pair_end(data, wide, 2 * i)
            var w1 = _pair_end(data, wide, 2 * i + 1)
            if w0 < 0 or w0 >= rows or w1 < 0 or w1 >= rows or w0 == w1:
                first_p[unsafe_offset=unit] = i
                return
            fp[unsafe_offset=2 * i] = UInt32(w0)
            fp[unsafe_offset=2 * i + 1] = UInt32(w1)

    host_parallelize(check, tasks)
    for t in range(len(firsts)):  # small-loop(tasks): the first task that noted a bad pair
        if firsts[t] >= 0:
            _pair_refuse(data, wide, firsts[t], rows)
    weights = List[Float32](length=m, fill=Float32(1.0))
    var given = call[].pairs_weight
    if given.rows == 0:
        return
    _dense(given, MEMBER_F32, "pairs_weight")
    if given.rows * given.cols != m:
        raise Error("mojolearn: len(pairs_weight) = " + String(given.rows * given.cols) + " is not equal to "
                    + "len(pairs) = " + String(m) + " ")
    var source = _F32P(unsafe_from_address=given.data)
    var wp = _F32P(unsafe_from_address=Int(weights.unsafe_ptr()))
    var bads = List[Int](length=max(tasks, 1), fill=-1)
    var bad_p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(bads.unsafe_ptr()))

    def copy(unit: Int) {imm source, imm wp, imm bad_p, imm chunk, imm m}:
        for i in range(unit * chunk, min((unit + 1) * chunk, m)):  # native data loop (one host task's weights)
            var f = source[unsafe_offset=i]
            if not (isfinite(f) and f >= 0):
                bad_p[unsafe_offset=unit] = i
                return
            wp[unsafe_offset=i] = f

    host_parallelize(copy, tasks)
    for t in range(len(bads)):  # small-loop(tasks): the first task that noted a bad weight
        if bads[t] >= 0:
            raise Error("mojolearn: pairs_weight[" + String(bads[t]) + "] must be a finite nonnegative number")


# ---- THE SCIKIT-LEARN CLASSES' FIT (lane w520-s4, kinds 0 and 2: GradientBoostingClassifier / Regressor with
# scikit-learn's parameters; gbdt/gbdt_schema.mojo `_sk_learner` made their NEW config). What only the fit knows:
# the class count (more than two classes: MultiClass), X's width (max_features) and, for n_iter_no_change without an
# eval_set, the validation rows. Once per fit; nothing here runs per tree or per iteration.


def _sk_fraction_rows(fraction: Float64, rows: Int) -> Float64:
    """(lane w1049) scikit-learn's count of a min_samples_split or min_samples_leaf given as a fraction of the rows:
    ceil(fraction * n_samples), the product in binary64 as its `int(ceil(self.min_samples_leaf * n_samples))`."""
    var product = identical_mul64(fraction, Float64(rows))
    var whole = Float64(Int(product))
    return whole if whole >= product else whole + 1.0


def _sk_interaction_text(text: String, mode: Int, cols: Int) raises -> String:
    """(lane w1049) The fit's split-constraint request (gbdt/options/split_constraints_request.mojo: version, three
    scalars, the monotone part, then the group count and each group's size and features) with the groups of
    HistGradientBoosting's interaction_cst word over this fit's `cols` features in place of the one group NEW packed
    for it (gbdt/gbdt_schema.mojo `_sk_learner`): 'no_interactions' one group a feature, 'pairwise' every pair of
    features (sklearn _hist_gradient_boosting/gradient_boosting.py `_check_interaction_cst`; one feature: its own
    group). The pairs are cols (cols - 1) / 2 groups, as the reference's. Once per fit of those two words."""
    var words = text.split(" ")
    if len(words) < 7:
        raise Error("RuntimeError: mojolearn: the interaction_cst word reached a fit without its constraint request")
    var at = 6 + 2 * Int(String(words[5]))  # the group count's place, behind the monotone features and signs
    if at >= len(words):
        raise Error("RuntimeError: mojolearn: the fit's constraint request ends before its interaction groups")
    var out = String("")
    for k in range(at):  # small-loop(the request's words before the groups)
        out += String(words[k]) + " "
    if mode == _SK_INTER_SINGLE or cols < 2:
        out += String(cols)
        for f in range(cols):  # driver-loop: over the features (one group each)
            out += " 1 " + String(f)
    else:
        out += String(cols * (cols - 1) // 2)
        for a in range(cols):  # driver-loop: over the feature pairs
            for b in range(a + 1, cols):
                out += " 2 " + String(a) + " " + String(b)
    return out^


def _named_constraints(slot: _SlotPtr, call: _CallPtr) raises -> String:
    """(lane w1056) THIS fit's split-constraint request when the state's monotone constraint names features by column
    name (core/member_fit_names.mojo: the packer wrote MEMBER_COLUMN_BY_NAME for each, and the core's fit hands the
    names' own columns as the option words from MEMBER_FIT_NAMES_AT: n, then n pairs (column, sign)): the request's words with
    the nonzero pairs in place of its monotone part (gbdt/options/split_constraints_request.mojo: version, three
    scalars, the by-position length, the pair count and the pairs, then the groups). "" for every other state: nothing
    to write. A named constraint that the names did not reach (a fit the core's own fit did not start: a nested
    estimator fitted on an array) is refused in scikit-learn's words for `monotonic_cst`, in this library's for
    `monotone_constraints`. (lane w1089) A feature an interaction group names by column name takes its column from the
    block behind the pairs (m, then the m columns in the groups' order). Read from the config NEW made (`base_config`),
    never from the last fit's working one. Once per fit of a state with a constraint request: one split of a short
    text."""
    var words = List[String]()  # (its own words: a named feature's place takes the column's number below)
    for word in slot[].base_config.constraints.split(" "):  # small-loop(the request's words)
        words.append(String(word))
    if len(words) < 7:
        return String("")
    var pairs = Int(String(words[5]))
    if pairs < 0 or 6 + 2 * pairs >= len(words):
        return String("")  # (malformed: the learner's own reader refuses it in its words)
    var named = False
    for k in range(pairs):  # small-loop(the constrained features)
        if Int(String(words[6 + 2 * k])) == MEMBER_COLUMN_BY_NAME:
            named = True
    # (lane w1089) the places, among the request's words, of the interaction groups' features given by column name
    var group_places = List[Int]()
    var g_at = 6 + 2 * pairs
    var groups = Int(String(words[g_at]))
    g_at += 1
    for _ in range(groups):  # small-loop(the interaction groups)
        if g_at >= len(words):
            return String("")  # (malformed, as above)
        var size = Int(String(words[g_at]))
        g_at += 1
        if size < 0 or g_at + size > len(words):
            return String("")
        for _ in range(size):  # small-loop(one group's features)
            if Int(String(words[g_at])) == MEMBER_COLUMN_BY_NAME:
                group_places.append(g_at)
            g_at += 1
    if not named and len(group_places) == 0:
        return String("")
    var given = 0
    var group_from = 0  # where the groups' own columns start among the option words (0: none told)
    var told = List[Float64]()  # the fit's option words, read as a Pipeline's lent words are (one copy of a few words)
    if (call[].flags & MEMBER_FIT_OPTIONS) != 0 and call[].params != 0 and call[].param_count > MEMBER_FIT_NAMES_AT:
        told = member_label_words_read(MemberMatrix(call[].params, call[].param_count, 1, MEMBER_F64))
        given = Int(told[MEMBER_FIT_NAMES_AT])
        if given < 0 or len(told) < MEMBER_FIT_NAMES_AT + 1 + 2 * given:
            raise Error("member ABI: a Gbdt fit's named constraints hold " + String(given) + " entries in "
                + String(len(told)) + " option words")
        var count_at = MEMBER_FIT_NAMES_AT + 1 + 2 * given
        if len(group_places) > 0 and len(told) > count_at and Int(told[count_at]) == len(group_places) and (
                len(told) >= count_at + 1 + len(group_places)):
            group_from = count_at + 1
    if len(group_places) > 0 and group_from == 0:
        raise Error("ValueError: Constrained features are not a subset of training data feature names: "
            + "interaction_constraints names a feature by column name, but X has no column names")
    for k in range(len(group_places)):  # small-loop(the named features of the groups, in the groups' order)
        words[group_places[k]] = String(Int(told[group_from + k]))
    if not named:
        var whole = String(words[0])
        for k in range(1, len(words)):  # small-loop(the request's words)
            whole += " " + String(words[k])
        return whole^
    if given == 0:
        if _sk_family(slot) == _SK_HGB:
            raise Error("ValueError: " + _sk_name(slot) + " was not fitted on data with feature names. Pass "
                + "monotonic_cst as an integer array instead.")
        raise Error("ValueError: mojolearn: monotone_constraints names a feature by column name, but X has no "
            + "column names; fit a pandas DataFrame with string column names or give column indices")
    var kept = 0
    var listed = String("")
    for k in range(given):  # small-loop(the dict's entries)
        var column = Int(told[MEMBER_FIT_NAMES_AT + 1 + 2 * k])
        var sign = Int(told[MEMBER_FIT_NAMES_AT + 2 + 2 * k])
        if sign != 0:
            listed += " " + String(column) + " " + String(sign)
            kept += 1
    var out = String("")
    for k in range(5):  # small-loop(the request's five words before its pairs)
        out += String(words[k]) + " "
    out += String(kept) + listed
    for k in range(6 + 2 * pairs, len(words)):  # small-loop(the request's interaction groups)
        out += " " + String(words[k])
    return out^


def _sk_set_fraction(mut config: GbdtConfig, fraction: Float64):
    """The learner's per-tree feature fraction: the config's third tail word (`gbdt_learner_config`'s order:
    min_split_gain, min_child_hessian, feature_fraction; GBDT_UNSET the words not given), the two before it kept."""
    var gain = config.tail[0] if len(config.tail) >= 1 else GBDT_UNSET
    var hessian = config.tail[1] if len(config.tail) >= 2 else GBDT_UNSET
    var t: List[Float64] = [gain, hessian, fraction]
    config.tail = t^


def _sk_family(slot: _SlotPtr) -> Int:
    """`_SK_GB` or `_SK_HGB` for one of the four scikit-learn classes, 0 for any other state."""
    if len(slot[].sk) < _SK_WORDS:
        return 0
    return Int(slot[].sk[_SK_W_FAMILY])


def _sk_name(slot: _SlotPtr) -> String:
    """The public class name of a state (the HistGradientBoosting pair shares the member kinds 0 and 2)."""
    if _sk_family(slot) == _SK_HGB:
        return String("HistGradientBoostingClassifier") if slot[].kind == _KIND_CLASSIFIER else String(
            "HistGradientBoostingRegressor")
    return _name(slot[].kind)


# ---- HistGradientBoosting's categorical_features (lane w1070). A categorical column is coded by the member's own
# category map (core/category_map.mojo, as cat_features' columns are) and held one bin a category; the trees split it
# by category sets (gbdt/methods/greedy_subsets_searcher/set_split_body.mojo). What only a fit knows: which columns
# the parameter names in THIS X (`_sk_set_columns`), each one's categories and its missing code (`_sk_sets_request`).


def _sk_sets_form(slot: _SlotPtr) -> Int:
    """The form of the state's categorical_features (gbdt/gbdt_sk_words.mojo GBDT_SK_CAT_*), 0 for a state without the
    parameter or with none given. Two compares."""
    if len(slot[].sk) < _SK_WORDS:
        return 0
    return Int(slot[].sk[_SK_W_CATEGORICAL])


def _sk_warm_sets(slot: _SlotPtr) -> Bool:
    """(audit w1070a) Whether a fit of this state is a WARM HistGradientBoosting fit that keeps a category map
    (`_fit_body`, `sets_kept`): fitted with categorical features, warm_start=True. `fitted` first: an unfitted state
    (every clone a search or a meta-estimator fits) answers in one compare."""
    return (slot[].fitted and len(slot[].cat_map) > 0 and _sk_family(slot) == _SK_HGB
            and slot[].sk[_SK_W_WARM] != 0.0)


def _sk_set_columns(slot: _SlotPtr, call: _CallPtr) raises -> List[Int]:
    """The categorical columns of THIS fit's X, ascending, from the items NEW kept in `cat_given` (gbdt/gbdt_schema.mojo
    `_sk_categorical_tail`): column indices, a boolean mask's words, or column names, whose columns the core's fit
    handed as option words behind the monotone dict's block (core/member_fit_names.mojo: at MEMBER_FIT_NAMES_AT the
    dict's count n and its n pairs, then m and the m columns). Refused in scikit-learn's words
    (sklearn/utils/validation.py `_check_categorical_features`). Under 'from_dtype' they are the columns a table X
    gives as categoricals (`_sk_dtype_columns`). An empty result ('from_dtype' on an X without one, a mask without a
    set flag) is the fit without categorical columns. Once per fit of a state whose parameter is not None (`_fit`),
    and once more for a fit on a table (`_table_keys`)."""
    var form = _sk_sets_form(slot)
    var cols = call[].x.cols
    var columns = List[Int]()
    if form == _SK_CAT_INDICES:
        for k in range(len(slot[].cat_given)):  # small-loop(the indices given, once per fit)
            if slot[].cat_given[k] < 0 or slot[].cat_given[k] >= cols:
                raise Error("ValueError: categorical_features set as integer indices must be in [0, n_features - 1]")
        return _sorted_unique(slot[].cat_given)
    if form == _SK_CAT_MASK:
        if len(slot[].cat_given) != cols:
            raise Error("ValueError: categorical_features set as a boolean mask must have shape (n_features,), got: ("
                + String(len(slot[].cat_given)) + ",)")
        for f in range(cols):  # small-loop(one flag per feature, once per fit)
            if slot[].cat_given[f] != 0:
                columns.append(f)
        return columns^
    if form == _SK_CAT_DTYPE:
        # (audit w1070a) 'from_dtype': the columns THIS X gives as categoricals (an array X, and a table of none: no
        # categorical feature, as scikit-learn reads a NumPy array)
        return _sk_dtype_columns(call)
    if form == _SK_CAT_MASK_NONE:
        # (audit w1070a) a mask without a set flag: scikit-learn's refusal of a mask of another length than X's
        # width; the fit is the one without the parameter (`cat_given` holds the mask's length, its one item)
        if len(slot[].cat_given) != 1 or slot[].cat_given[0] != cols:
            raise Error("ValueError: categorical_features set as a boolean mask must have shape (n_features,), got: ("
                + String(slot[].cat_given[0] if len(slot[].cat_given) == 1 else 0) + ",)")
        return columns^
    if form != _SK_CAT_NAMES:
        return columns^
    var told = List[Float64]()
    if (call[].flags & MEMBER_FIT_OPTIONS) != 0 and call[].params != 0 and call[].param_count > MEMBER_FIT_NAMES_AT:
        told = member_label_words_read(MemberMatrix(call[].params, call[].param_count, 1, MEMBER_F64))
    var at = MEMBER_FIT_NAMES_AT
    var named = 0
    if len(told) > at:
        var pairs = Int(told[at])
        at += 1 + 2 * max(pairs, 0)
        if len(told) > at:
            named = Int(told[at])
    if named != len(slot[].cat_given) or len(told) < at + 1 + named:
        # the names did not reach this fit (a nested estimator fitted on an array, or an X without column names)
        raise Error("ValueError: categorical_features should be passed as an array of integers or as a boolean mask "
            + "when the model is fitted on data without feature names.")
    var listed = List[Int](capacity=named)
    for k in range(named):  # small-loop(the column names given, once per fit)
        var column = Int(told[at + 1 + k])
        if column < 0 or column >= cols:
            raise Error("member ABI: a Gbdt fit's categorical column " + String(column) + " is outside X's "
                + String(cols) + " features")
        listed.append(column)
    return _sorted_unique(listed)


def _sk_dtype_columns(call: _CallPtr) -> List[Int]:
    """(audit w1070a) categorical_features='from_dtype' (scikit-learn's default: the columns of a data frame whose
    dtype is categorical): the columns the fit's TABLE X gives as categoricals, ascending, read off the kind word the
    table's admission wrote for each keyed column (core/admission_table.mojo TABLE_INFO_CATEGORICAL: a pandas
    Categorical, R's factor, Julia's CategoricalArray, an Arrow dictionary of text). Empty for an array X and for a
    table without one: the fit is then the one without categorical features. One word read a keyed column, once per
    fit on a table; one compare for every other fit of the pair."""
    var columns = List[Int]()
    var keyed = call[].x_text_info.rows
    if keyed == 0 or call[].x_text_info.cols != TABLE_INFO_WORDS or not call[].x_text_info.dense_host(MEMBER_I64):
        return columns^
    var info = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=call[].x_text_info.data)
    for k in range(keyed):  # small-loop(the table's keyed columns, once per fit)
        if Int(info[unsafe_offset=k * TABLE_INFO_WORDS + TABLE_INFO_CATEGORICAL]) != 0:
            columns.append(Int(info[unsafe_offset=k * TABLE_INFO_WORDS]))
    return columns^


def _sk_config_bounded(mut config: GbdtConfig):
    """(audit w1070a) A HistGradientBoosting config made WITHOUT categorical features, as the config of a fit that has
    some: what gbdt/gbdt_schema.mojo makes at construction when the parameter names columns (`_sk_learner` under
    `_sk_rows_rule`, `gbdt_learner_config` with `sets`, gbdt/gbdt_config_run.mojo `gbdt_apply_constraints`), for the
    one form whose columns only a fit knows, 'from_dtype' on a table with categorical columns:
    - the search plane is the summed Hessian (NewtonL2, code 2) unless the loss's leaves are solved (the absolute
      error, the quantile loss), and a split needs a gain above 0 (the learner's split bound, the first tail word);
    - the leaves are Newton steps (code 1) where the method was left unset and the leaves are not solved;
    - the fit's request is scikit-learn's bounded search with category-set columns (format 3; `_sk_sets_request`
      writes the columns). A request the config already holds (a monotone or interaction constraint) keeps its words.
    A few word writes, once per such fit."""
    var solved = config.loss == "MAE" or config.loss == "Quantile"
    if not solved:
        config.score_code = 2
        if config.method_code < 0:
            config.method_code = 1
    var hessian = config.tail[1] if len(config.tail) >= 2 else GBDT_UNSET
    var fraction = config.tail[2] if len(config.tail) >= 3 else 1.0  # the fraction slot's default (`gbdt_pad_tail`)
    var t: List[Float64] = [0.0, hessian, fraction]
    config.tail = t^
    if config.constraints.byte_length() == 0:
        var request = SplitConstraintsRequest()
        request.rows_rule = True
        request.sets = True
        config.constraints = split_constraints_text(request)


def _sk_sets_request(text: String, columns: List[Int], counts: List[Int], missing: List[Int]) raises -> String:
    """THIS fit's split-constraint request with its category-set columns in the tail (gbdt/options/
    split_constraints_request.mojo, format 3: `S (feature count missing){S}` after the interaction groups): the
    request's words up to the end of its groups, as the config holds them (the monotone part and the groups the fit
    already resolved), then the tail. Whatever tail NEW packed (no column) is replaced. Once per fit with
    categorical_features: one split of a short text."""
    var words = text.split(" ")
    if len(words) < 7:
        raise Error("RuntimeError: mojolearn: categorical_features reached a fit without its constraint request")
    var at = 6 + 2 * Int(String(words[5]))  # the group count's place, behind the monotone features and signs
    if at >= len(words):
        raise Error("RuntimeError: mojolearn: the fit's constraint request ends before its interaction groups")
    var groups = Int(String(words[at]))
    at += 1
    for _ in range(groups):  # small-loop(the request's interaction groups)
        if at >= len(words):
            raise Error("RuntimeError: mojolearn: the fit's constraint request ends inside its interaction groups")
        at += 1 + Int(String(words[at]))
    if at > len(words):
        raise Error("RuntimeError: mojolearn: the fit's constraint request ends inside its interaction groups")
    var out = String(SPLIT_CONSTRAINTS_TEXT_SETS)
    for k in range(1, at):  # small-loop(the request's words before its tail)
        out += " " + String(words[k])
    out += split_constraints_sets_tail(columns, counts, missing)
    return out^


def _keys_hold(keys: CategoryKeyPtr, n: Int, key: UInt64) -> Bool:
    """Whether `keys[0..n)` holds `key`: the rows split over the host workers, a flag a task. Once per categorical
    column whose map holds the missing key, of a fit whose map was made over more rows than the trees are grown on."""
    if n <= 0:
        return False
    var units = max(1, host_predict_task_count_work(n, n))
    var chunk = host_predict_chunk(n, units)
    # (audit w1070a: the tasks' flags through a pointer to the list, `_sk_not_positive`'s form; it was a raw address)
    var found = List[Int](length=units, fill=0)
    var fp = Pointer(to=found)

    def scan(unit: Int) {imm chunk, imm n, imm keys, imm key, imm fp}:
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # native data loop (one host task's rows)
            if keys[unsafe_offset=r] == key:
                fp[][unit] = 1
                return

    host_parallelize(scan, units)
    var any = False
    for u in range(units):  # small-loop(the tasks' flags)
        if found[u] != 0:
            any = True
    return any


#: (audit w1070a) the categories of a column in THE SPARE FORM: scikit-learn's max_bins at its most, 255, the cells of
#: a one-byte column (gbdt/methods/greedy_subsets_searcher/set_split_body.mojo `SET_MAX_CATEGORIES`, restated). Such
#: a column's map holds no missing key: a missing value takes the unseen code, 255, as scikit-learn's bin mapper puts
#: it in the bin past max_bins with every unknown category, and the search derives its sums (`set_spare_code`)
comptime _SK_SPARE_CATEGORIES = 255


@always_inline
def _warm_read_code(keys: CategoryKeyPtr, count: Int) -> Int:
    """The code whose presence among a WARM fit's rows its request states: the missing category's when the kept map
    holds one; the unseen code of a column in the spare form (`_SK_SPARE_CATEGORIES` categories and no missing key),
    which is its missing value's; -1 for any other column. One binary search."""
    var code = category_code_of(keys, count, CATEGORY_KEY_MISSING)
    if code < count:
        return code
    return count if count == _SK_SPARE_CATEGORIES else -1


def _spare_present_kept(cat_map: List[UInt64], features: Int, absent: List[Bool]) raises -> List[Bool]:
    """Per categorical column of a WARM fit's kept map: whether it is in the spare form and this fit's rows hold its
    spare code (`absent` is `_codes_absent`'s or `_codes_absent_handed`'s answer for it). A few words, once per warm
    fit with categorical features."""
    var block = CategoryKeyPtr(unsafe_from_address=Int(cat_map.unsafe_ptr()))
    var n_cat = category_block_columns(block, len(cat_map), features)
    var present = List[Bool](length=n_cat, fill=False)
    for c in range(n_cat):  # small-loop(the fit's categorical columns)
        var count = category_block_count(block, c)
        if _warm_read_code(category_block_keys(block, c), count) == count and c < len(absent) and not absent[c]:
            present[c] = True
    _ = len(cat_map)
    return present^


def _recoded_there(call: _CallPtr, word: Int, rows: Int, cols: Int, recode: List[UInt64]) raises:
    """The categorical columns `recode` maps, coded again in the row-major slot `word` names: the device's coder into a
    second slot (`member_handoff_codes`), copied back over the first and freed."""
    var view = member_word_view(word, rows, cols)
    var twin = member_handoff_codes(call[].route, view, Int(recode.unsafe_ptr()), len(recode))
    try:
        member_handoff_columns(call[].route, twin.view(), member_identity_columns(cols), view, 0, 1.0)
    finally:
        member_handoff_free(twin)


def _sk_spare_missing(call: _CallPtr, mut fitted_map: List[UInt64], cols: Int, x_addr: Int, rows: Int, eval_at: Int,
                      n_eval: Int, missing_absent: List[Bool]) raises -> List[Bool]:
    """(audit w1070a; such a fit was refused by name) A categorical column of 255 categories AND a missing value:
    scikit-learn serves it (gradient_boosting.py `_check_categories` counts the categories without the missing value
    against max_bins; binning.py gives the missing value the bin past them, `missing_values_bin_idx_ = n_bins - 1`).
    The map just fitted holds 256 keys for it, one code more than a one-byte column has cells. So, for each such
    column, the fit's map loses the missing key (`fitted_map` is rewritten: its 255 categories, codes 0 .. 254), and
    the rows already coded are coded again: the missing value to 255, the unseen code, and the codes above the
    missing one a step down. The recoding is the coder's own, with a map of the old codes' keys (a whole float's key
    is its integer's, ascending with it): the host block at `x_addr` and the held-out block at `eval_at` (0: none)
    through `_category_apply_map`; a device slot (either below 0) through `_recoded_there`. Answers, per categorical column, whether it is such a
    column AND a training row is missing (`missing_absent`: the joint map's answer). One pass over the map's header
    for every other categorical fit; nothing for a fit without categorical features (it does not come here)."""
    var block = CategoryKeyPtr(unsafe_from_address=Int(fitted_map.unsafe_ptr()))
    var n_cat = category_block_columns(block, len(fitted_map), cols)
    var present = List[Bool](length=n_cat, fill=False)
    var spare = List[Int](length=n_cat, fill=-1)  # the missing key's code of a column to rewrite
    var found = 0
    for c in range(n_cat):  # small-loop(the fit's categorical columns)
        var count = category_block_count(block, c)
        if count == _SK_SPARE_CATEGORIES + 1:
            var code = category_code_of(category_block_keys(block, c), count, CATEGORY_KEY_MISSING)
            if code < count:
                spare[c] = code
                found += 1
                present[c] = not (c < len(missing_absent) and missing_absent[c])
    if found == 0:
        return present^
    var kept = List[UInt64](capacity=len(fitted_map))
    var recode = List[UInt64](capacity=2 + found * (2 + _SK_SPARE_CATEGORIES))
    kept.append(fitted_map[0])
    kept.append(fitted_map[1])
    recode.append(fitted_map[0])
    recode.append(UInt64(found))
    for c in range(n_cat):  # small-loop(the fit's categorical columns): the two headers
        var count = category_block_count(block, c)
        kept.append(UInt64(category_block_feature(block, c)))
        kept.append(UInt64(count - 1 if spare[c] >= 0 else count))
        if spare[c] >= 0:
            recode.append(UInt64(category_block_feature(block, c)))
            recode.append(UInt64(count - 1))
    for c in range(n_cat):  # driver-loop: over the categorical columns (their keys, once per such fit)
        var count = category_block_count(block, c)
        var keys = category_block_keys(block, c)
        for i in range(count):  # small-loop(one column's keys)
            if i != spare[c]:
                kept.append(keys[unsafe_offset=i])
    for c in range(n_cat):  # small-loop(the fit's categorical columns): the old codes' keys, ascending
        if spare[c] < 0:
            continue
        for i in range(_SK_SPARE_CATEGORIES + 1):  # small-loop(one column's codes)
            if i != spare[c]:
                recode.append(category_key_integer(i))
    if x_addr < 0:
        _recoded_there(call, x_addr, rows, cols, recode)
    else:
        _category_apply_map(recode, cols, x_addr, rows, MemberMatrix())
    if n_eval > 0 and eval_at < 0:
        _recoded_there(call, eval_at, n_eval, cols, recode)
    elif n_eval > 0 and eval_at != 0:
        _category_apply_map(recode, cols, eval_at, n_eval, MemberMatrix())
    _ = len(recode)  # read through its address by the device's coder
    fitted_map = kept^
    return present^


def _codes_absent(cat_map: List[UInt64], features: Int, cm: Int, rows: Int) raises -> List[Bool]:
    """(audit w1070a) Per categorical column of the map `cat_map`, whether the map holds the missing category and NO
    row of the column-major block at `cm` (already coded with it, `_category_apply_map`) has its code: what a warm
    fit's request says of a missing value the first fit saw and this fit's rows do not hold (`_sk_sets_of_map`). The
    same for the spare code of a column in the spare form (`_warm_read_code`). The
    rows of a column split over the host workers, a flag a task, and only for a column whose map holds the missing
    key or is in the spare form; once per warm fit with categorical features."""
    var block = CategoryKeyPtr(unsafe_from_address=Int(cat_map.unsafe_ptr()))
    var n_cat = category_block_columns(block, len(cat_map), features)
    var absent = List[Bool](length=n_cat, fill=False)
    if rows <= 0:
        return absent^
    var units = max(1, host_predict_task_count_work(rows, rows))
    var chunk = host_predict_chunk(rows, units)
    for c in range(n_cat):  # driver-loop: over the categorical columns (each column's rows run on every worker)
        var count = category_block_count(block, c)
        var code = _warm_read_code(category_block_keys(block, c), count)
        if code < 0:
            continue
        var column = CategoryF32Ptr(unsafe_from_address=cm + 4 * category_block_feature(block, c) * rows)
        var wanted = Float32(code)
        var found = List[Int](length=units, fill=0)
        var fp = Pointer(to=found)

        def scan(unit: Int) {imm chunk, imm rows, imm column, imm wanted, imm fp}:
            for r in range(unit * chunk, min((unit + 1) * chunk, rows)):  # native data loop (one host task's rows)
                if column[unsafe_offset=r] == wanted:
                    fp[][unit] = 1
                    return

        host_parallelize(scan, units)
        var any = False
        for u in range(units):  # small-loop(the tasks' flags)
            if found[u] != 0:
                any = True
        absent[c] = not any
    _ = len(cat_map)
    return absent^


def _codes_absent_handed(call: _CallPtr, cat_map: List[UInt64], features: Int, x_word: Int,
                         rows: Int) raises -> List[Bool]:
    """(audit w1070a) `_codes_absent` of an X held ON THE DEVICE: the row-major slot the fold X word `x_word` names,
    already coded with `cat_map` (`_handoff_op`: `member_handoff_codes`). For each categorical column whose map holds
    the missing category, the column's distinct codes are listed on the device (`member_handoff_sorted`, the fold the
    inspection functions read a column's values with) and come home, at most 257 words a column; X does not. It was
    taken as present for every such column, which sent a missing value the kept trees' split side where this fit's
    rows hold none. Once per warm fit of a hand-off X with categorical features, and only for such a column."""
    var block = CategoryKeyPtr(unsafe_from_address=Int(cat_map.unsafe_ptr()))
    var n_cat = category_block_columns(block, len(cat_map), features)
    var absent = List[Bool](length=n_cat, fill=False)
    if rows <= 0:
        return absent^
    # the fit's own X: named here, never freed here
    var held = member_handoff_adopt(call[].route, member_word_view(x_word, rows, features))
    for c in range(n_cat):  # driver-loop: over the categorical columns (each column's rows are folded on the device)
        var count = category_block_count(block, c)
        var code = _warm_read_code(category_block_keys(block, c), count)
        if code < 0:
            continue
        var distinct = 0
        var numbers = 0
        var column = member_handoff_sorted(held, category_block_feature(block, c), distinct, numbers)
        var seen = False
        try:
            var values = member_handoff_part(column, rows, distinct)
            for i in range(len(values)):  # small-loop(one column's distinct codes)
                if values[i] == Float32(code):
                    seen = True
        finally:
            member_handoff_free(column)
        absent[c] = not seen
    _ = len(cat_map)
    _ = held.slot  # the fit's slot, read by the folds above
    return absent^


def _category_fit_joint(columns: List[Int], cm: Int, rows: Int, keys: MemberMatrix, eval_cm: Int, n_eval: Int,
                        eval_keys: MemberMatrix, mut missing_absent: List[Bool]) raises -> List[UInt64]:
    """`_category_fit` over the training rows AND the rows an early-stopping split set aside, one map for both:
    scikit-learn fits its encoder on every row before it sets the validation rows aside (_hist_gradient_boosting/
    gradient_boosting.py `fit`: `_preprocess_X(X, reset=True)`, then the split), so a category seen only among the
    validation rows is a known category with no training row, never an unknown one. Each categorical column's keys
    (its float32 words, or the caller's keys of a text column), the training rows' then the validation rows', its map
    and both blocks' codes written over them. `missing_absent[c]`: column c's map holds the missing key and no
    TRAINING row has it. The stored map's words. Each column's rows run on every worker; once per such fit."""
    var maps = CategoryMaps()
    var n_cat = len(columns)
    var given = _keys_of(keys, n_cat, rows, "cat_keys")
    var eval_given = _keys_of(eval_keys, n_cat, n_eval, "eval_set cat_keys")
    var total = rows + n_eval
    var scratch = List[UInt64](length=max(total, 1), fill=0)
    var coded = List[Float32](length=max(total, 1), fill=0.0)
    var sp = CategoryKeyPtr(unsafe_from_address=Int(scratch.unsafe_ptr()))
    var cp = CategoryF32Ptr(unsafe_from_address=Int(coded.unsafe_ptr()))
    missing_absent = List[Bool](length=n_cat, fill=False)
    for c in range(n_cat):  # driver-loop: over the categorical columns (each column's rows run on every worker)
        var column = CategoryF32Ptr(unsafe_from_address=cm + 4 * columns[c] * rows)
        var eval_column = CategoryF32Ptr(unsafe_from_address=eval_cm + 4 * columns[c] * n_eval)
        if given != 0:
            unsafe_memcpy(dest=sp, src=CategoryKeyPtr(unsafe_from_address=given).unsafe_offset(c * rows), count=rows)
        else:
            category_keys_from_f32(column, rows, sp)
        if eval_given != 0:
            unsafe_memcpy(dest=sp.unsafe_offset(rows),
                          src=CategoryKeyPtr(unsafe_from_address=eval_given).unsafe_offset(c * n_eval), count=n_eval)
        else:
            category_keys_from_f32(eval_column, n_eval, sp.unsafe_offset(rows))
        maps.fit_column(columns[c], sp, total, cp)
        unsafe_memcpy(dest=column, src=cp, count=rows)
        unsafe_memcpy(dest=eval_column, src=cp.unsafe_offset(rows), count=n_eval)
        if _keys_hold(sp.unsafe_offset(rows), n_eval, CATEGORY_KEY_MISSING) and not _keys_hold(
                sp, rows, CATEGORY_KEY_MISSING):
            missing_absent[c] = True
    var words = List[UInt64](length=maps.block_words(), fill=0)
    maps.write_block(CategoryKeyPtr(unsafe_from_address=Int(words.unsafe_ptr())))
    _ = len(scratch)
    _ = len(coded)
    return words^


def _sk_sets_of_map(slot: _SlotPtr, fitted_map: List[UInt64], cols: Int, missing_absent: List[Bool],
                    spare_present: List[Bool], mut counts: List[Int], mut missing: List[Int]) raises:
    """Each categorical column's category count and missing word, from the fit's map (its columns are the fit's
    categorical columns, ascending): the count is the map's keys (a missing value is one), the missing word the
    missing key's code (`TSplitConstraints.set_missing`: -(code + 2) when no training row holds it, -1 for none).
    Refused in scikit-learn's words: more categories than max_bins (the missing value not counted; sklearn
    `_check_categories`). scikit-learn's bound, max_bins categories and at most 255, is held (audit w1070a: 254 were,
    the unseen code had a histogram cell of its own), with a missing value beside them: a column of 255 categories
    is in the spare form (`_sk_spare_missing` rewrote its map: no missing key), and its missing word is the unseen
    code itself, 255, when its training rows hold it (`spare_present`), which the search reads as the code whose
    sums it derives (set_split_body.mojo `set_spare_code`). One binary search a column, once per fit."""
    var block = CategoryKeyPtr(unsafe_from_address=Int(fitted_map.unsafe_ptr()))
    var n_cat = category_block_columns(block, len(fitted_map), cols)
    var max_bins = slot[].config.border_count + 1
    for c in range(n_cat):  # small-loop(the fit's categorical columns)
        var count = category_block_count(block, c)
        var code = category_code_of(category_block_keys(block, c), count, CATEGORY_KEY_MISSING)
        var known = count - 1 if code < count else count
        var feature = category_block_feature(block, c)
        if known > max_bins:
            raise Error("ValueError: Categorical feature at index " + String(feature) + " is expected to have a "
                + "cardinality <= " + String(max_bins) + " but actually has a cardinality of " + String(known) + ".")
        if count > _SK_SPARE_CATEGORIES:
            # (255 categories and a missing key: `_sk_spare_missing` rewrites that map before this is asked)
            raise Error("RuntimeError: mojolearn: internal error (please report it): categorical feature at index "
                + String(feature) + " reached the fit's request with " + String(count) + " codes")
        counts.append(count)
        if code >= count:
            if count == _SK_SPARE_CATEGORIES and c < len(spare_present) and spare_present[c]:
                missing.append(count)  # the spare code: this column's missing value, among the training rows
            else:
                missing.append(-1)
        elif c < len(missing_absent) and missing_absent[c]:
            missing.append(-(code + 2))
        else:
            missing.append(code)


def _sk_set_child_bound(mut config: GbdtConfig, bound: Float64):
    """The learner's child bound: the config's second tail word (`_sk_set_fraction`'s order); GBDT_UNSET (-1) clears it."""
    var gain = config.tail[0] if len(config.tail) >= 1 else GBDT_UNSET
    var fraction = config.tail[2] if len(config.tail) >= 3 else 1.0  # the fraction slot's default (`gbdt_pad_tail`)
    var t: List[Float64] = [gain, bound, fraction]
    config.tail = t^


struct _WarmPlan(Movable):
    """What a warm fit (warm_start=True on a fitted state, lane w707) keeps of the last fit, copied before the fit so a
    refused refit leaves the state as it was: the model text (its leaves at this fit's learning rate for the
    GradientBoosting pair), its stage count, its loss curves and its out-of-bag curve. `stages` 0: a cold fit, which
    holds nothing."""
    var stages: Int
    var text: String
    var learn: List[Float64]
    var test: List[Float64]
    var oob: List[Float64]
    var scaled: Bool

    def __init__(out self):
        self.stages = 0
        self.text = String("")
        self.learn = List[Float64]()
        self.test = List[Float64]()
        self.oob = List[Float64]()
        self.scaled = False


def _columns_text(columns: List[Int]) -> String:
    """`[0, 2]`: a list of column indices as a refusal names it."""
    var text = String("[")
    for c in range(len(columns)):  # small-loop(a fit's categorical columns, refusal words only)
        text += (", " if c > 0 else "") + String(columns[c])
    return text + "]"


def _warm_columns_check(slot: _SlotPtr) raises:
    """(audit w1070a) A warm HistGradientBoosting fit's categorical columns (`cat_given`, resolved for this fit's X)
    against the kept model's (its category map's columns): refused when they differ, since the kept trees split
    those columns by sets of the kept categories' codes. Once per warm fit that has, or kept, a categorical column."""
    var kept = List[Int]()
    if len(slot[].cat_map) > 0:
        var block = CategoryKeyPtr(unsafe_from_address=Int(slot[].cat_map.unsafe_ptr()))
        for c in range(category_block_columns(block, len(slot[].cat_map), slot[].features)):  # small-loop(the kept map's columns)
            kept.append(category_block_feature(block, c))
    var same = len(kept) == len(slot[].cat_given)
    if same:
        for c in range(len(kept)):  # small-loop(the kept map's columns)
            if kept[c] != slot[].cat_given[c]:
                same = False
    if not same:
        raise Error("ValueError: " + _sk_name(slot) + " warm_start=True: the fitted model's categorical features are "
            + "the columns " + _columns_text(kept) + " and this fit's are " + _columns_text(slot[].cat_given)
            + "; a warm fit keeps the first fit's categories. Fit with warm_start=False to fit a new model")


def _warm_plan(slot: _SlotPtr, call: _CallPtr) raises -> _WarmPlan:
    """THE WARM START of the four scikit-learn classes (sklearn/ensemble/_gb.py `fit`,
    _hist_gradient_boosting/gradient_boosting.py `fit`): a fit on a fitted state with warm_start=True keeps the fitted
    stages and grows n_estimators (max_iter) minus that many. A smaller count is scikit-learn's ValueError in its
    words; an equal one grows none (`_fit_body` returns with the state as it was). Data with another number of columns
    or classes cannot join the kept trees: refused before anything changes. scikit-learn's kept GradientBoosting trees
    are multiplied by the CURRENT learning_rate at each predict, so the kept leaves are brought to it; the
    HistGradientBoosting trees hold theirs. The held-out losses of the kept stages go on into the
    HistGradientBoosting pair's stopping rule (its validation_score_); the GradientBoosting pair's starts afresh. A few
    compares, once per fit of the four classes."""
    var plan = _WarmPlan()
    var family = _sk_family(slot)
    if family == 0 or not slot[].fitted or slot[].sk[_SK_W_WARM] == 0.0:
        return plan^
    var held = _sk_tree_count(slot)
    var wanted = slot[].base_config.n_estimators
    if wanted < held:
        if family == _SK_GB:
            raise Error("ValueError: n_estimators=" + String(wanted) + " must be larger or equal to "
                + "estimators_.shape[0]=" + String(held) + " when warm_start==True")
        raise Error("ValueError: max_iter=" + String(wanted) + " must be larger than or equal to n_iter_="
            + String(held) + " when warm_start==True")
    var classes = call[].classes if slot[].kind == _KIND_CLASSIFIER else slot[].classes
    if call[].x.cols != slot[].features or classes != slot[].classes:
        raise Error("ValueError: " + _sk_name(slot) + " warm_start=True: the fitted model has "
            + String(slot[].features) + " features and " + String(slot[].classes) + " classes but this fit has "
            + String(call[].x.cols) + " and " + String(classes) + "; fit with warm_start=False to fit a new model")
    if family == _SK_HGB and (len(slot[].cat_map) > 0 or len(slot[].cat_given) > 0):
        # (audit w1070a) a warm fit with categorical features keeps the first fit's categories and their codes
        # (`_fit_body`, `sets_kept`): its categorical columns (`cat_given`, which `_fit` resolved for this X) must be
        # the kept model's. One length test a warm fit of the pair without them
        _warm_columns_check(slot)
    plan.stages = held
    if len(slot[].leaf_pairs) > 0:
        _ = _text_view(slot)  # the kept stages' leaf weights are of their own fit's rows
        plan.text = slot[].full_text.copy()
    else:
        plan.text = slot[].text.copy()
    plan.learn = slot[].learn.copy()
    if slot[].has_test:
        plan.test = slot[].test.copy()
    plan.oob = slot[].oob.copy()
    var rate = slot[].base_config.rate  # the four classes give a number (GBDT_RATE_FIXED)
    if family == _SK_GB and rate != slot[].rate:
        if slot[].rate == 0.0:
            raise Error("NotImplementedError: " + _sk_name(slot) + " warm_start=True: the kept trees were fitted at "
                + "learning_rate=0.0 and hold no leaf values to bring to " + String(rate) + "; fit with "
                + "warm_start=False")
        plan.text = gbdt_text_scaled(plan.text, rate / slot[].rate)
        plan.scaled = True
    return plan^


def _sk_set_min_gain(mut config: GbdtConfig, decrease: Float64, total: Float64, huber: Bool = False) -> Bool:
    """min_impurity_decrease (lane w706) as the learner's split bound (min_split_gain, the config's first tail word).
    scikit-learn 1.9.1 (tree/_tree.pyx) makes a node a leaf when `improvement + EPSILON < min_impurity_decrease`, with
    improvement = N_t / N (impurity - N_tR / N_t right - N_tL / N_t left) of the squared error of the negative gradients,
    which is (S_L^2 / W_L + S_R^2 / W_R - S^2 / W_t) / N: the learner's first-order L2 gain over N, the summed weights
    the tree is fitted on. So a split is kept when gain > (decrease - EPSILON) N. N is `total` when every tree is fitted
    on every row. With subsample < 1 each tree's N is the summed weight of its own subsample, known when it is drawn:
    the bound is then left per unit of weight and True answered, and the stage driver multiplies it by each tree's N
    (gbdt/options/stage_options.mojo `bag_gain`; lane w707: it was the average subsample's). The learner's
    absolute-error gradient is +-1/2 where scikit-learn's is +-1 (its quantile loss at 0.5): a quarter of the gain.
    Once per fit."""
    var bag = config.bootstrap == "Bernoulli"
    # the learner keeps a split of gain > bound, scikit-learn one of improvement + EPSILON >= min_impurity_decrease: the
    # bound is one step below it. From 4 on `decrease - EPSILON` is `decrease` itself (audit w707a: a split whose
    # decrease equals a bound of 4 or more was dropped), so the step there is relative
    var bound = max(min(decrease - 2.220446049250313e-16, identical_mul64(decrease, 1.0 - 2.220446049250313e-16)), 0.0)
    if not bag:
        bound = identical_mul64(bound, total)
    if config.loss == "MAE" and not huber:  # (lane w1049) a Huber fit's trees are grown on scikit-learn's own gradient
        bound = identical_mul64(bound, 0.25)
    var hessian = config.tail[1] if len(config.tail) >= 2 else GBDT_UNSET
    var fraction = config.tail[2] if len(config.tail) >= 3 else 1.0  # the fraction slot's default (`gbdt_pad_tail`)
    var t: List[Float64] = [bound, hessian, fraction]
    config.tail = t^
    return bag


def _sk_not_positive(view: MemberMatrix, what: String) raises -> Bool:
    """Whether a float32 word of `view` is zero or below: the words split over the host's cores. Once per fit, and
    only of the two callers: the weights (`_sk_zero_weight`) and a gamma fit's y (lane w1049, scikit-learn's
    "requires strictly positive y")."""
    _dense(view, MEMBER_F32, what)
    var n = view.rows * view.cols
    var w = _F32P(unsafe_from_address=view.data)
    var tasks = max(host_predict_task_count_work(n, n), 1)
    var chunk = host_predict_chunk(n, tasks)
    var found = List[Int](length=tasks, fill=0)
    var fp = Pointer(to=found)

    def scan(task: Int) {imm w, imm fp, imm chunk, imm n}:
        for i in range(task * chunk, min((task + 1) * chunk, n)):  # native data loop (one task's words)
            if w[unsafe_offset=i] <= Float32(0.0):
                fp[][task] = 1
                return

    host_parallelize(scan, tasks)
    var hits = 0
    for t in range(tasks):  # small-loop(the tasks)
        hits += found[t]
    return hits > 0


def _sk_zero_weight(call: _CallPtr, mut found: _FitWeights) raises -> Bool:
    """Whether a row of the fit has sample weight 0 (a negative weight is refused by the fit's own check after): once
    per fit of min_samples_split above 2 with sample_weight; no other fit reads them here."""
    if call[].weights.rows == 0:
        return False
    if call[].weights.data < 0:  # (lane w1144: told by the one pass a slot's weights are tested in)
        _ = _weights_found(call, entry_ref_gil_free(call[].route.entry), call[].x.rows, found)
        return found.zero
    return _sk_not_positive(call[].weights, "sample weights")


def _sk_no_split(mut config: GbdtConfig):
    """The learner's split bound (the config's first tail word) above every gain: each tree is its root."""
    var hessian = config.tail[1] if len(config.tail) >= 2 else GBDT_UNSET
    var fraction = config.tail[2] if len(config.tail) >= 3 else 1.0  # the fraction slot's default (`gbdt_pad_tail`)
    var t: List[Float64] = [GBDT_NO_SPLIT_GAIN, hessian, fraction]
    config.tail = t^


def _sk_tree_size(mut config: GbdtConfig, rows: Int, least: Int, every: Bool):
    """(lane w1089b) The leaf budget and the depth of a best-first tree over `rows` rows. A split of these classes leaves
    `least` rows on each side (min_samples_leaf, lane w1089c; 1 under sample weights, which the bound is then of), so a
    tree has at most rows / least leaves, and at most one level less than its leaves: `max_leaf_nodes` and `max_depth`
    of any size, and none given, are cut to those two and the searcher's pools with them. `every`: a
    HistGradientBoosting fit, whose split must improve (its gain is above 0). A GradientBoosting fit given
    max_leaf_nodes may take a split that improves nothing, so only a budget above 65536 and a depth above 16 are cut
    there. A few compares, once per fit."""
    if config.grow_code != 2:  # Lossguide (gbdt/gbdt_schema.mojo `_grow_code`)
        return
    var most = max(rows // max(least, 1), 2)
    if not every and config.max_leaves <= 65536:
        most = 65536
    config.max_leaves = min(config.max_leaves, most)
    if config.max_depth > 16:
        config.max_depth = max(min(config.max_depth, config.max_leaves - 1), 16)


def _sk_fit_config(slot: _SlotPtr, call: _CallPtr, warm: _WarmPlan, mut stage: GbdtStageOptions,
                   mut found: _FitWeights) raises -> Int:
    """The working config of this fit, from the config NEW made (`base_config`), once per fit (a few word writes; one
    pass over the weights only for min_weight_fraction_leaf, min_impurity_decrease or min_samples_split above 2 with
    sample_weight):
    - more than two classes fit the multinomial loss as scikit-learn does (lane w1067), both classes, every parameter
      setting: one Depthwise or Lossguide tree per class per stage, each on its own class's gradient, over one score
      column a class with none held at 0, starting at the log of each class's weighted share less the mean of those
      logs (scikit-learn's prior init and baseline; init='zero' at zero: boost_from_average, as with two classes), so
      decision_function, staged_decision_function and init_ are scikit-learn's own numbers
      (gbdt/methods/stage_tree_body.mojo, the module note). (Before, a GradientBoostingClassifier with its node
      parameters at their defaults grew the learner's symmetric trees, one a stage with a value per class and the last
      class at 0: another model than the reference's K trees an iteration, the scores a column short.) The detector
      reads the multinomial loss as it is (scikit-learn's factor 1);
    - min_weight_fraction_leaf: the child bound becomes max(min_samples_leaf, fraction * the summed weights), as
      scikit-learn requires both;
    - min_impurity_decrease: the learner's split bound (`_sk_set_min_gain`); ccp_alpha: the stage driver's pruning, in
      the learner's gradient units (`stage`, gbdt/options/stage_options.mojo);
    - a warm fit (`warm`): the number of new stages;
    - early stopping off (`_fit` decides 'auto': on above 10000 rows, scikit-learn's rule): the detector cleared;
    - max_features resolved against X's width (scikit-learn's counts: int, int(fraction * n), int(sqrt(n)),
      int(log2(n)), each at least 1) into the learner's per-tree feature fraction. The count it returns is
      `max_features_`."""
    slot[].config = slot[].base_config.copy()
    var cols = call[].x.cols
    var rows = call[].x.rows
    var family = _sk_family(slot)
    var leaf = slot[].sk[_SK_W_LEAF]
    _sk_tree_size(slot[].config, rows, Int(leaf) if call[].weights.rows == 0 else 1, family == _SK_HGB)
    var bound = leaf
    # (lane w1049) min_samples_leaf and min_samples_split as fractions of the fit's rows, scikit-learn's rule
    # (sklearn/tree/_classes.py `_fit`): ceil(fraction n_samples) rows a leaf, max(2, ceil(fraction n_samples)) rows to
    # split, n_samples the rows the trees are fitted on (after an early-stopping split). Two products once per fit
    var leaf_fraction = slot[].sk[_SK_W_LEAF_FRACTION]
    if leaf_fraction > 0.0:
        bound = max(bound, _sk_fraction_rows(leaf_fraction, rows))
    var split_fraction = slot[].sk[_SK_W_SPLIT_FRACTION]
    if split_fraction > 0.0:
        # the config's word is the count less one (gbdt/gbdt_schema.mojo `gbdt_learner_config`, lane w800)
        slot[].config.min_data_in_leaf = max(Int(max(_sk_fraction_rows(split_fraction, rows), 2.0)) - 1, 1)
    if slot[].config.constraints.byte_length() > 0:
        # (audit w1056a) a monotonic_cst list of another length than X's width, in scikit-learn's words
        # (sklearn/utils/validation.py `_check_monotonic_cst`); the request's fifth word is the list's length, -1 for a
        # dict. One length test a fit without constraints
        var given = Int(String(slot[].config.constraints.split(" ")[4]))
        if given >= 0 and given != cols:
            raise Error("ValueError: monotonic_cst has shape (" + String(given) + ",) but the input data X has "
                + String(cols) + " features.")
    var inter = Int(slot[].sk[_SK_W_INTERACTION])
    if inter != 0:
        # (lane w1049) interaction_cst 'pairwise' / 'no_interactions': the groups over this fit's features
        slot[].config.constraints = _sk_interaction_text(slot[].config.constraints, inter, cols)
    var wfrac = slot[].sk[_SK_W_WFRAC]
    var decrease = slot[].sk[_SK_W_MIN_DECREASE]
    # (lane w1049) loss='huber': the stage driver's option over this absolute-error config (`_sk_learner`)
    var huber = slot[].sk[_SK_W_HUBER]
    if huber > 0.0:
        stage.huber_level = huber
    if slot[].config.method_code < 0 and (slot[].config.loss == "MAE" or slot[].config.loss == "Quantile"):
        # (audit w1049a) the absolute error, the quantile loss and the Huber loss start from and give a leaf
        # scikit-learn's percentile of the class (gbdt/metrics/percentile_body.mojo): the linear one in a
        # HistGradientBoosting leaf of unit weights, the lower one in every GradientBoosting leaf. A fit with split
        # constraints too (audit w1056a, gbdt/gbdt_config_run.mojo `gbdt_apply_constraints`: its leaves are not held to
        # the bounds, as the reference's). Two compares once per fit
        slot[].config.method_code = LEAF_PERCENTILE_LINEAR if family == _SK_HGB else LEAF_PERCENTILE_LOWER
    if wfrac > 0.0 or decrease > 0.0:
        var total = Float64(rows)
        if call[].weights.rows > 0:
            total = _weights_found(call, entry_ref_gil_free(call[].route.entry), rows, found)
        if wfrac > 0.0:
            if slot[].config.bootstrap == "Bernoulli":
                # (audit w707a) scikit-learn's fraction is of the weights the tree was fitted on (_gb.py `_fit_stage`
                # masks sample_weight before tree.fit): each tree's own drawn weight, known when it is drawn
                stage.leaf_fraction = wfrac
            else:
                bound = max(bound, identical_mul64(wfrac, total))
        if decrease > 0.0:
            stage.bag_gain = _sk_set_min_gain(slot[].config, decrease, total, huber > 0.0)
    var ccp = slot[].sk[_SK_W_CCP]
    if ccp > 0.0:
        # the absolute-error gradient is half scikit-learn's (`_sk_set_min_gain`), so every node's cost is a quarter
        stage.ccp_alpha = identical_mul64(ccp, 0.25) if slot[].config.loss == "MAE" and not (huber > 0.0) else ccp
    if slot[].config.min_data_in_leaf > 1:
        # (lane w707b) min_samples_split above 2: scikit-learn tests n_node_samples, the rows of the tree's own sample:
        # those of nonzero weight times draw (_splitter.pyx `init`), so with a sample weight of 0 too (lane w707c)
        if slot[].config.bootstrap == "Bernoulli" or _sk_zero_weight(call, found):
            stage.drawn_rows = True  # counted a leaf, the root with them (gbdt/methods/stage_boosting.mojo)
        elif rows <= slot[].config.min_data_in_leaf:
            _sk_no_split(slot[].config)  # the learner tests a split's children only: here no root may split
    if warm.stages > 0:
        slot[].config.n_estimators -= warm.stages
    if family == _SK_GB and slot[].config.bootstrap == "Bernoulli":
        # (lane w1067) subsample < 1: scikit-learn estimates each tree's leaves from the rows of its own sample
        # (sklearn/ensemble/_gb.py `_update_terminal_regions`), which the stage driver does and the learner's ordinary
        # loop does not (it estimates a leaf from all its rows). One compare a fit
        stage.bag_leaves = True
    var many = slot[].kind == _KIND_CLASSIFIER and call[].classes > 2
    if many and slot[].config.loss == "Exponential":
        # (lane w1049) scikit-learn's words (sklearn/ensemble/_gb.py GradientBoostingClassifier `_get_loss`)
        raise Error("ValueError: loss='exponential' is only suitable for a binary classification problem, you have "
            + "n_classes=" + String(call[].classes) + ". Please use loss='log_loss' instead.")
    if many:
        # (lane w1067) every fit of three classes or more: scikit-learn's K trees an iteration (the docstring)
        if slot[].config.constraints != "":
            # the request string's sixth word counts the monotone signs (gbdt/options/split_constraints_text.mojo)
            var signs = String(slot[].config.constraints.split(" ")[5])
            if signs != "0":
                raise Error("ValueError: monotonic constraints are not supported for multiclass classification.")
        stage.class_trees = True
        stage.whole_step = family == _SK_HGB
        slot[].config.loss = String("MultiClass")
        if bound > 1.0 and bound != leaf:
            _sk_set_child_bound(slot[].config, bound)
        if slot[].config.od == "sklearn_gb_x2":
            slot[].config.od = String("sklearn_gb")
    elif bound > 1.0 and bound != leaf:
        _sk_set_child_bound(slot[].config, bound)
    # early stopping off (or 'auto' at most 10000 rows): `_fit` decided it on the caller's rows, before any split
    if not slot[].early_on:
        # (lane w686) the WHOLE detector cleared: its type, and its p-value (`tol`) and wait (`n_iter_no_change`) the
        # schema packs with it (gbdt/gbdt_schema.mojo, `early`). The learner reads an unset type with a given p-value as
        # IncToDec and a given wait as Iter (gbdt/options/overfitting_detector_options.mojo
        # `load_overfitting_detector_options`, CatBoost's Load), so clearing the type alone left a detector that the fit
        # refused for want of an eval set ("od_type='' needs an eval set": every default HistGradientBoosting fit of
        # at most 10000 rows). Two word writes once per fit.
        slot[].config.od = String("")
        slot[].config.od_pvalue = GBDT_UNSET
        slot[].config.od_wait = -1
    elif slot[].sk[_SK_W_SCORING] != 0.0:
        # (lane w1068) a scorer decides: the rule reads the scorer's own number, so no loss's factor. (audit w1068a) With
        # monotonic_cst or interaction_cst too: the driver that scores holds the bounded search
        # (gbdt/methods/stage_tree_body.mojo `stage_constraints_check`)
        slot[].config.od = String("sklearn_hgb")
    var form = Int(slot[].sk[_SK_W_MF_FORM])
    var k = cols
    if form == _SK_MF_COUNT:
        k = Int(slot[].sk[_SK_W_MF_VALUE])
        if k > cols:
            raise Error("ValueError: max_features must be in (0, n_features], got " + String(k) + " for "
                + String(cols) + " features")
    elif form == _SK_MF_FRACTION:
        k = max(1, Int(identical_mul64(slot[].sk[_SK_W_MF_VALUE], Float64(cols))))
    elif form == _SK_MF_SQRT:
        k = forest_features_count(FOREST_FEATURES_SQRT, 0, 0.0, cols)  # the forests' one integer rule
    elif form == _SK_MF_LOG2:
        k = forest_features_count(FOREST_FEATURES_LOG2, 0, 0.0, cols)
    if k < cols:
        _sk_set_fraction(slot[].config, Float64(k) / Float64(cols))
    return k



#: sklearn/ensemble/_gb.py's refusal of a split that takes every row of a class from the training part
comptime _SPLIT_CLASS_LOST: StaticString = "ValueError: The training data after the early stopping split is missing some classes. Try using another random seed."


def _sk_split_part(call: _CallPtr, column: MemberMatrix, numbers: List[Int64], mut there: List[MemberLeft],
                   mut here: List[List[UInt32]]) raises -> Int:
    """The four-byte words of the rows `numbers` of a fit's targets, class codes or weights, for the trainer: gathered on
    the device into a slot of `there` where `column` is a slot's word, else host words `here` owns (copied as integers over
    the host's cores). Their address word."""
    if column.data < 0:
        var given = member_handoff_adopt(call[].route, member_word_view(column.data, column.rows, 1))
        return member_left_keep(there, member_handoff_rows(given, numbers))
    var words = List[UInt32](length=len(numbers), fill=UInt32(0))
    var at = Int(words.unsafe_ptr())
    member_fold_take_f32(column.data, Int(numbers.unsafe_ptr()), len(numbers), 1, at)
    here.append(words^)  # (a move keeps the words where `at` says)
    return at


def _sk_split_there[I: GbdtMemberImage](slot: _SlotPtr, call: _CallPtr, held_out: List[UInt8], n_val: Int) raises:
    """`_sk_fit_split`'s two parts and its fit where X lies on the device (lane w1179; audit w1072a gathered the training
    rows there and read the held-out ones, y and the weights home): each part of X, and of the targets and the weights that
    lie there too, gathered in a slot of its own in the rows' own order, which the trainer reads (gbdt/train.mojo
    `eval_x_word`, `eval_y_word`). With categorical_features the one map of both parts is made first, over every row,
    as `_category_fit_joint` makes it of two host blocks. Row numbers go up; no row of any array crosses. Once per fit."""
    var rows = call[].x.rows
    var cols = call[].x.cols
    var classifier = slot[].kind == _KIND_CLASSIFIER
    var weighted = call[].weights.rows > 0
    var train = List[Int64](capacity=rows - n_val)
    var held = List[Int64](capacity=n_val)
    for i in range(len(held_out)):  # native data loop (one row number a row, once per such fit)
        if held_out[i] != 0:
            held.append(Int64(i))
        else:
            train.append(Int64(i))
    var joint = List[UInt64]()
    var categories = _sorted_unique(slot[].cat_given)
    if len(categories) > 0 and not _sk_warm_sets(slot):
        # (the rows are this fit's own copy: `_handoff_op`, or a fold's; a warm fit's hold the kept map's codes already)
        joint = xg_slot_category_fit(entry_ref_gil_free(call[].route.entry), call[].x.data, rows, cols, categories)
    var there = List[MemberLeft]()
    var here = List[List[UInt32]]()
    var given = member_handoff_adopt(call[].route, member_word_view(call[].x.data, rows, cols))  # (never freed here)
    var x_train = member_left_keep(there, member_handoff_rows(given, train))
    var x_held = member_left_keep(there, member_handoff_rows(given, held))
    var y_train = _sk_split_part(call, call[].y, train, there, here)
    var y_held = _sk_split_part(call, call[].y, held, there, here)
    if classifier and slot[].sk[_SK_W_FAMILY] == 1.0 and y_train < 0:
        # (`_sk_fit_split` asks it of host codes) two counts of the classes, k integers home each
        var k = max(call[].classes, 1)
        var every = List[Int64]()
        var trained = List[Int64]()
        _ = member_handoff_class_counts(call[].route, MemberMatrix(call[].y.data, rows, 1, MEMBER_I32), k, every)
        _ = member_handoff_class_counts(call[].route, MemberMatrix(y_train, len(train), 1, MEMBER_I32), k, trained)
        for c in range(min(len(every), len(trained))):  # small-loop(classes)
            if every[c] > 0 and trained[c] == 0:
                raise Error(_SPLIT_CLASS_LOST)
    var w_train = _sk_split_part(call, call[].weights, train, there, here) if weighted else 0
    var w_held = _sk_split_part(call, call[].weights, held, there, here) if weighted else 0
    var y_dtype = MEMBER_I32 if classifier else MEMBER_F32
    var saved_x = call[].x
    var saved_y = call[].y
    var saved_w = call[].weights
    var saved_ex = call[].eval_x
    var saved_ey = call[].eval_y
    var eval_weights = MemberMatrix(w_held, len(held), 1, MEMBER_F32) if weighted else MemberMatrix()
    try:
        call[].x = MemberMatrix(x_train, len(train), cols, MEMBER_F32)
        call[].y = MemberMatrix(y_train, len(train), 1, y_dtype)
        if weighted:
            call[].weights = MemberMatrix(w_train, len(train), 1, MEMBER_F32)
        call[].eval_x = MemberMatrix(x_held, len(held), cols, MEMBER_F32)
        call[].eval_y = MemberMatrix(y_held, len(held), 1, y_dtype)
        _fit_body[I](slot, call, eval_weights, joint, joint_map=True)
    finally:
        call[].x = saved_x
        call[].y = saved_y
        call[].weights = saved_w
        call[].eval_x = saved_ex
        call[].eval_y = saved_ey
    _ = len(there)  # the parts' slots and host words: read by the fit through their words
    _ = len(here)


def _sk_fit_split[I: GbdtMemberImage](slot: _SlotPtr, call: _CallPtr) raises:
    """scikit-learn's early stopping without an eval_set (n_iter_no_change set): ceil(validation_fraction * rows)
    rows set aside (scikit-learn's test_size), drawn from random_state, stratified by class for the classifier (as
    train_test_split(stratify=y): model_selection/holdout_split.mojo, its refusals too), and the fit
    run on the other rows with those as its held-out set (the learner's 'Iter' detector reads its loss); the caller's
    views come back after. A weighted fit's held-out rows keep their weights, and their loss is the weighted average
    (scikit-learn's sample_weight_val). The row draw is serial by
    nature (Fisher-Yates: each swap reads the order the last left); the two row copies split rows over the host
    workers. An X held on the device (a slot's word) is split there, its y and weights where they lie (`_sk_split_there`):
    the draw reads the class codes in their slot (model_selection/holdout_there.mojo), the same rows held out. Once per
    fit."""
    _whole(call, "Gbdt")
    _dense(call[].x, MEMBER_F32, "X")
    var handed = call[].x.data < 0
    var rows = call[].x.rows
    var cols = call[].x.cols
    var classifier = slot[].kind == _KIND_CLASSIFIER
    if classifier:
        _dense(call[].y, MEMBER_I32, "y (class codes)")
    else:
        _dense(call[].y, MEMBER_F32, "y")
    if call[].y.rows != rows or call[].y.cols != 1:
        raise Error("mojolearn: y has " + String(call[].y.rows * call[].y.cols) + " values for " + String(rows)
            + " rows")
    var weighted = call[].weights.rows > 0
    if weighted:
        _dense(call[].weights, MEMBER_F32, "sample weights")
        if call[].weights.rows * call[].weights.cols != rows:
            raise Error("ValueError: sample_weight has " + String(call[].weights.rows * call[].weights.cols)
                + " values for " + String(rows) + " rows")
    # (lane w1070) the keys of a table X's categorical columns are split with the rows below, for a fit with
    # categorical_features; any other state has no categorical column to key
    var keyed = call[].cat_keys.rows
    if keyed > 0 and _sk_sets_form(slot) == 0:
        raise Error("TypeError: a Gbdt member reads categorical keys only with cat_features")
    if keyed > 0 and (not call[].cat_keys.dense_host(MEMBER_I64) or call[].cat_keys.cols != rows):
        raise Error("TypeError: a Gbdt member reads cat_keys as a dense host int64 view, one column a row of X")
    var vfrac = slot[].sk[_SK_W_VFRAC]
    if vfrac == 0.0:
        # validation_fraction=None (HistGradientBoosting): the loss of the training rows themselves decides
        var saved_ex0 = call[].eval_x
        var saved_ey0 = call[].eval_y
        var saved_ek0 = call[].eval_cat_keys
        try:
            call[].eval_x = call[].x
            call[].eval_y = call[].y
            call[].eval_cat_keys = call[].cat_keys  # the same rows: the same keys
            _fit_body[I](slot, call, call[].weights, List[UInt64](), train_decides=True)
        finally:
            call[].eval_x = saved_ex0
            call[].eval_y = saved_ey0
            call[].eval_cat_keys = saved_ek0
        # (audit w707a) scikit-learn's validation_score_ is empty here: the scores its rule reads are train_score_
        slot[].test = List[Float64]()
        slot[].has_test = False
        return
    var n_val = holdout_count(vfrac, rows)
    if vfrac < 0.0:
        # an int validation_fraction (HistGradientBoosting): that many rows
        n_val = Int(-vfrac)
        vfrac = Float64(n_val) / Float64(rows)
    if n_val < 1 or n_val >= rows:
        raise Error("ValueError: validation_fraction=" + String(vfrac) + " sets aside " + String(n_val) + " of "
            + String(rows) + " rows; the training and the validation rows must both be non-empty")
    # THE HOLD-OUT SPLIT (model_selection/holdout_split.mojo, lane w698: the draw and the per-class counts, one body with the SGD
    # family and the MLPs). WHY THE COUNTS CHANGED (bits change): scikit-learn's train_test_split(stratify=y) holds out
    # exactly ceil(fraction rows) rows, the training part taking each class's `_approximate_mode` share (its floor, then
    # the largest remainders); the rounded per-class quota this replaces held out another number: class counts 5 and 5 at
    # 0.1 gave 1 + 1 = 2 rows (5 x 0.1 + 0.5 = 1.0) where scikit-learn holds out ceil(1.0) = 1
    var seed = UInt64(abs(slot[].config.random_state))
    var held_out: List[UInt8]
    if classifier and call[].y.data < 0:
        held_out = holdout_mask_there(call[].route, call[].y.data, rows, n_val, max(call[].classes, 1), seed)
    else:
        held_out = holdout_mask(rows, n_val, call[].y.data if classifier else 0, max(call[].classes, 1), seed)
    if classifier and slot[].sk[_SK_W_FAMILY] == 1.0 and call[].y.data > 0:  # (a slot's codes: `_sk_split_there`)
        # GradientBoostingClassifier's own refusal (sklearn/ensemble/_gb.py; HistGradientBoostingClassifier has none): a
        # small class whose training share is zero rows. A flag a class, one pass a fit that stops early
        var codes = _I32P(unsafe_from_address=call[].y.data)
        var seen = List[UInt8](length=max(call[].classes, 1), fill=0)
        var trained = List[UInt8](length=max(call[].classes, 1), fill=0)
        for i in range(rows):  # native data loop (two flags per row, once per fit)
            seen[Int(codes[unsafe_offset=i])] = 1
            if held_out[i] == 0:
                trained[Int(codes[unsafe_offset=i])] = 1
        for c in range(len(seen)):  # small-loop(classes)
            if seen[c] != trained[c]:
                raise Error(_SPLIT_CLASS_LOST)
    if handed:
        _sk_split_there[I](slot, call, held_out, n_val)
        return
    # each row's place in its part: the rows keep their order within the training and the validation part
    var place = List[Int](length=rows, fill=0)
    var n_eval = 0
    var n_train = 0
    for i in range(rows):  # native data loop (a running count, one per row)
        if held_out[i] != 0:
            place[i] = n_eval
            n_eval += 1
        else:
            place[i] = n_train
            n_train += 1
    var x_train = List[Float32](length=max(n_train * cols, 1), fill=0.0)
    var x_eval = List[Float32](length=max(n_eval * cols, 1), fill=0.0)
    var y_train = List[UInt32](length=n_train, fill=0)
    var y_eval = List[UInt32](length=n_eval, fill=0)
    var w_train = List[UInt32](length=n_train if weighted else 1, fill=0)
    var w_eval = List[UInt32](length=n_eval if weighted else 1, fill=0)
    var xs = call[].x.data
    var ys = call[].y.data
    var ws = call[].weights.data if weighted else 0
    var xt = Int(x_train.unsafe_ptr())
    var xe = Int(x_eval.unsafe_ptr())
    var yt = Int(y_train.unsafe_ptr())
    var ye = Int(y_eval.unsafe_ptr())
    var wt = Int(w_train.unsafe_ptr())
    var we = Int(w_eval.unsafe_ptr())
    var hp = Int(held_out.unsafe_ptr())
    var pp = Int(place.unsafe_ptr())
    var tasks = host_predict_task_count_work(rows, rows * cols)
    var chunk = host_predict_chunk(rows, tasks)

    def copy(unit: Int) {imm xs, imm ys, imm ws, imm xt, imm xe, imm yt, imm ye, imm wt, imm we, imm hp, imm pp,
                         imm chunk, imm rows, imm cols, imm weighted}:
        var held = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=hp)
        var at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        var src_y = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=ys)
        for i in range(unit * chunk, min((unit + 1) * chunk, rows)):  # native data loop (one host task's rows)
            var p = at[unsafe_offset=i]
            var into = (xe if held[unsafe_offset=i] != 0 else xt) + p * cols * 4
            unsafe_memcpy(dest=_F32P(unsafe_from_address=into), src=_F32P(unsafe_from_address=xs + i * cols * 4),
                          count=cols)
            if held[unsafe_offset=i] != 0:
                MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=ye)[unsafe_offset=p] = src_y[unsafe_offset=i]
            else:
                MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=yt)[unsafe_offset=p] = src_y[unsafe_offset=i]
            if weighted:
                MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=we if held[unsafe_offset=i] != 0 else wt)[unsafe_offset=p] = MutPointer[
                    UInt32, MutUntrackedOrigin](unsafe_from_address=ws)[unsafe_offset=i]

    host_parallelize(copy, tasks)
    # (lane w1070) the categorical columns' keys of a table X, each column's rows into its two parts in the rows'
    # order (the rows of a column run on every worker); empty lists for every other fit
    var k_train = List[UInt64](length=keyed * n_train if keyed > 0 else 1, fill=0)
    var k_eval = List[UInt64](length=keyed * n_eval if keyed > 0 else 1, fill=0)
    if keyed > 0:
        var ks = call[].cat_keys.data
        var kt = Int(k_train.unsafe_ptr())
        var ke = Int(k_eval.unsafe_ptr())
        for c in range(keyed):  # driver-loop: over the keyed categorical columns (each column's rows on every worker)

            def copy_keys(unit: Int) {imm ks, imm kt, imm ke, imm hp, imm pp, imm chunk, imm rows, imm n_train,
                                      imm n_eval, imm c}:
                var held = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=hp)
                var at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
                var src = CategoryKeyPtr(unsafe_from_address=ks + 8 * c * rows)
                var train = CategoryKeyPtr(unsafe_from_address=kt + 8 * c * n_train)
                var evals = CategoryKeyPtr(unsafe_from_address=ke + 8 * c * n_eval)
                for i in range(unit * chunk, min((unit + 1) * chunk, rows)):  # native data loop (one task's rows)
                    if held[unsafe_offset=i] != 0:
                        evals[unsafe_offset=at[unsafe_offset=i]] = src[unsafe_offset=i]
                    else:
                        train[unsafe_offset=at[unsafe_offset=i]] = src[unsafe_offset=i]

            host_parallelize(copy_keys, tasks)
    var y_dtype = MEMBER_I32 if classifier else MEMBER_F32
    var saved_x = call[].x
    var saved_y = call[].y
    var saved_w = call[].weights
    var saved_ex = call[].eval_x
    var saved_ey = call[].eval_y
    var saved_k = call[].cat_keys
    var saved_ek = call[].eval_cat_keys
    var eval_weights = MemberMatrix()
    if weighted:
        eval_weights = MemberMatrix(we, n_eval, 1, MEMBER_F32)
    try:
        call[].x = MemberMatrix(xt, n_train, cols, MEMBER_F32)
        call[].y = MemberMatrix(yt, n_train, 1, y_dtype)
        if weighted:
            call[].weights = MemberMatrix(wt, n_train, 1, MEMBER_F32)
        call[].eval_x = MemberMatrix(xe, n_eval, cols, MEMBER_F32)
        call[].eval_y = MemberMatrix(ye, n_eval, 1, y_dtype)
        if keyed > 0:
            call[].cat_keys = MemberMatrix(Int(k_train.unsafe_ptr()), keyed, n_train, MEMBER_I64)
            call[].eval_cat_keys = MemberMatrix(Int(k_eval.unsafe_ptr()), keyed, n_eval, MEMBER_I64)
        # (lane w1070) `joint_map`: a categorical column's map is fitted over both parts, as scikit-learn's encoder
        # is fitted before its split
        _fit_body[I](slot, call, eval_weights, List[UInt64](), joint_map=True)
    finally:
        call[].x = saved_x
        call[].y = saved_y
        call[].weights = saved_w
        call[].eval_x = saved_ex
        call[].eval_y = saved_ey
        call[].cat_keys = saved_k
        call[].eval_cat_keys = saved_ek
    _ = len(k_train)  # the two key blocks the fit read through their addresses
    _ = len(k_eval)
    _ = len(x_train)  # the training and validation copies: read by the fit through their words
    _ = len(x_eval)
    _ = len(y_train)
    _ = len(y_eval)
    _ = len(w_train)
    _ = len(w_eval)
    _ = len(held_out)
    _ = len(place)


def _fit[I: GbdtMemberImage](slot: _SlotPtr, call: _CallPtr) raises:
    """`gbdt_fit` of the door on the member's views: its checks in its
    order and words (the ones the member's views can reach), the typed
    request from the config, `xg_fit` and the model dimension. Since lane
    mf-img3 also cat_features (numeric categories, keyed from their Float32
    words as the door keys a float X), one_hot_features, the multi-target
    losses (y of n_targets columns) and the query-wise losses (the caller's
    group ids, `call.groups`). Since lane mf-left4 also the fit door's
    held-out set (`call.eval_x` / `eval_y`: its checks in its words, the
    category map applied to it, `eval_constant`, the test loss curve kept),
    PairLogit's explicit `pairs` / `pairs_weight`, and the categorical keys
    of a text X (`call.cat_keys` / `eval_cat_keys`, the door's encoding read
    at the caller's UNPACK)."""
    if slot[].kind == _KIND_FEATURE_FREQ:
        _fit_feature_freq[I](slot, call)
        return
    if slot[].kind == _KIND_ORDERED:
        _fit_ordered[I](slot, call)
        return
    if _sk_family(slot) != 0:
        # decided on the rows the caller gave, before any split. (lane w1179) No setting of these classes reads a slot's y or
        # weights on the host: early stopping's rows are drawn, split and scored where they lie (`_sk_split_there`,
        # gbdt/stage_scorer.mojo), class weights are made there (below), and a starting estimator is handed the slots
        # (ensemble/nested_start_entry.mojo `_fit`)
        slot[].early_on = _sk_early(slot, call[].x.rows, call[].eval_x.rows)
    if call[].eval_weights.rows > 0:
        # (lane w726) the held-out rows' own weights (sample_weight_val): one compare a fit for every other caller
        _dense(call[].eval_weights, MEMBER_F32, "sample_weight_val")
        if call[].eval_weights.rows != call[].eval_x.rows or call[].eval_weights.cols != 1:
            raise Error("ValueError: sample_weight_val has " + String(call[].eval_weights.rows
                * call[].eval_weights.cols) + " values for " + String(call[].eval_x.rows) + " held-out rows")
    # (lane w1049) HistGradientBoostingClassifier(class_weight='balanced'): every row's weight times n_samples /
    # (n_classes * its class's count), over all the fit's rows before any validation rows are set aside, as
    # scikit-learn's `_finalize_sample_weight` (the library's one class-weight rows step, core/member_class_weight.mojo
    # `member_cw_rows`: the counts and the products split over the host's cores). One compare a fit without it
    # (lane w1056) A DICT class_weight: the core matched its keys to this fit's classes and lends the weights, one a
    # class in the order of classes_ (core/member_host_door.mojo `_class_weight_given`, `_cw_match`: the one body every
    # class_weight dict goes through; MEMBER_CW_GIVEN, `call.y_given`); they go through the same rows step as
    # 'balanced'. One flag test a fit without one. The rows the caller gives as X_val keep their own weights
    # (sample_weight_val) under either form: scikit-learn 1.9.1 finalizes the training rows' weights only
    # (_hist_gradient_boosting/gradient_boosting.py `fit`: `_finalize_sample_weight(sample_weight, y)`; the validation
    # rows' are checked and used as given), so 'balanced' with X_val, refused before, is that fit too.
    var class_rows = List[Float32]()
    var class_there = List[MemberLeft]()  # (audit w1090da: the slots of such rows)
    var class_table = List[Float64]()
    var given_weights = call[].weights
    var class_dict = (call[].flags & MEMBER_CW_GIVEN) != 0
    if _sk_family(slot) != 0 and slot[].kind == _KIND_CLASSIFIER and (
            slot[].sk[_SK_W_CLASS_WEIGHT] == 1.0 or class_dict):
        # (audit w1049a) X_val's rows keep the weights the caller gave them (sample_weight_val, or none), as
        # scikit-learn's `fit` leaves them; X_val beside class_weight was refused
        _dense(call[].y, MEMBER_I32, "y (class codes)")
        var n = call[].x.rows
        if call[].y.rows != n or call[].y.cols != 1:
            raise Error("mojolearn: y has " + String(call[].y.rows * call[].y.cols) + " values for " + String(n)
                + " rows")
        var sample = 0
        if call[].weights.rows > 0:
            _dense(call[].weights, MEMBER_F32, "sample weights")
            if call[].weights.rows * call[].weights.cols != n:
                raise Error("ValueError: sample_weight has " + String(call[].weights.rows * call[].weights.cols)
                    + " values for " + String(n) + " rows")
            sample = call[].weights.data
        var balanced_tail: List[Float64] = [Float64(MEMBER_CW_BALANCED), 0.0, 0.0]
        var lent = member_cw_given_f64(call[].flags, call[].y_given, max(call[].classes, 1), _sk_name(slot),
                                       class_table)  # 0 without a dict: the tail's 'balanced' decides
        var at: Int
        if call[].y.data < 0:
            # (audit w1090da) the codes in a slot: the same step where they lie (core/member_class_weight_there.mojo),
            # the row weights a slot's word, which the trainer, the importances and the out-of-bag curve copy there
            at = member_cw_rows_there(call[].route, balanced_tail, 0, call[].y, n, max(call[].classes, 1), sample,
                                      String(""), class_there, lent)
        else:
            at = member_cw_rows(balanced_tail, 0, call[].y.data, MEMBER_I32, n, max(call[].classes, 1), sample,
                                String(""), class_rows, lent)
        call[].weights = MemberMatrix(at, n, 1, MEMBER_F32)
    # (lane w1056) a monotone constraint given by column name: this one fit's request holds the names' own columns
    # (`_named_constraints`); the state keeps the named form, so the next fit reads its own table's names. One length
    # test a fit without a constraint request. (audit w1056a) Written into `base_config` too: a scikit-learn class's fit
    # starts its working config from that one (`_sk_fit_config`), which put the unresolved names back, so every
    # HistGradientBoosting fit by name was refused as naming a column outside the data
    # (lane w1070) the categorical columns of THIS X, resolved (and refused) before anything of the state is changed
    # for the fit's length; what they are for is said where they are put in place, below
    var sets_form = _sk_sets_form(slot)
    var set_columns = List[Int]()
    if sets_form != 0:
        set_columns = _sk_set_columns(slot, call)
    var named_request = String("")
    var renamed = False
    if slot[].base_config.constraints.byte_length() > 0:
        var resolved = _named_constraints(slot, call)
        if resolved.byte_length() > 0:
            named_request = slot[].base_config.constraints.copy()
            slot[].base_config.constraints = resolved.copy()
            slot[].config.constraints = resolved^
            renamed = True
    # (lane w1070; audit w1070a: here, where a fit starts; lane w1070 did it in `_member`, for every call of every
    # operation) HistGradientBoosting's categorical_features: for the length of this fit the state's `cat_given` holds
    # the categorical columns of THIS X (`_sk_set_columns`: the indices, the mask or the names resolved, or the
    # columns a table gives as categoricals under 'from_dtype'; refused in scikit-learn's words), which the feature
    # flags and the category map read as they read cat_features; the items NEW kept come back after, so the next fit
    # resolves its own X. A fit under 'from_dtype' whose table has categorical columns runs from the config such a fit
    # has (`_sk_config_bounded`), in `base_config`'s place for its length, as a named constraint's columns are above.
    # The last statements before the `try`, so nothing can raise between the swap and its restore. Two compares a fit
    # of a state without the parameter's words
    var sets_given = List[Int]()
    var sets_swapped = False
    var plain_base = List[GbdtConfig]()
    if sets_form != 0:
        if sets_form == _SK_CAT_DTYPE and len(set_columns) > 0:
            plain_base.append(slot[].base_config.copy())
            _sk_config_bounded(slot[].base_config)
        swap(slot[].cat_given, set_columns)
        swap(sets_given, set_columns)
        sets_swapped = True
    try:
        if _sk_family(slot) != 0 and slot[].early_on and call[].eval_x.rows == 0:
            # scikit-learn's early stopping without an eval_set: the validation_fraction split, then this fit's body
            _sk_fit_split[I](slot, call)
        else:
            _fit_body[I](slot, call, call[].eval_weights, List[UInt64](), "sample_weight_val")
    finally:
        call[].weights = given_weights
        if sets_swapped:
            swap(slot[].cat_given, sets_given)
        if len(plain_base) == 1:
            slot[].base_config = plain_base[0].copy()
        if renamed:
            slot[].base_config.constraints = named_request.copy()
            slot[].config.constraints = named_request.copy()
    _ = len(class_rows)  # the class-weighted rows the fit read through their address
    _ = len(class_there)  # or their slots
    _ = len(class_table)  # a lent float32 table's float64 words, read through their address by the rows step


def _sk_scorer(slot: _SlotPtr, call: _CallPtr, weights: Int, train_decides: Bool, mut stage: GbdtStageOptions) raises:
    """(lane w1068) HistGradientBoosting's `scoring` by a scorer's name, for a fit that stops early, as the stage
    driver's options (gbdt/stage_scorer.mojo): the scorer's code, the rows' targets as the caller lent them (int32
    class codes, or float32 targets), their weights at `weights` (0: none; class_weight's product too, as
    scikit-learn's), and the label words of a classifier: those of the labels the core's fit lends
    (`call.labels_told`), or of the codes themselves for a fit made on codes. Once per such fit."""
    var classifier = slot[].kind == _KIND_CLASSIFIER
    stage.score_code = Int(slot[].sk[_SK_W_SCORING])
    for i in range(GBDT_SK_SCORER_WORDS):  # small-loop(a make_scorer's options, once per such fit)
        stage.score_opts.append(slot[].sk[GBDT_SK_W_SCORER_OPTS + i])
    stage.score_classes = max(call[].classes, 2) if classifier else 0
    stage.score_held = not train_decides
    stage.score_exponential = slot[].config.loss == "Poisson" or slot[].config.loss == "Gamma"
    stage.score_y = call[].y.data
    stage.score_weights = weights
    stage.score_held_y = call[].eval_y.data
    if classifier:
        if call[].labels_told.rows > 0:
            stage.score_told = member_label_words_read(call[].labels_told)
        else:
            stage.score_told = member_label_words(List[MemberLabels](), stage.score_classes)


def _pfound_check(call: _CallPtr, eval_at: Int, targets: Int, held_out: Int) raises:
    """(lane w1068) What eval_metric='PFound' asks of the fit: held-out queries to rank (`held_out` rows, their float32
    relevances at `targets`), each relevance the probability that its document satisfies the reader, so from 0 to 1,
    and no `eval_at`, NDCG's cutoff (PFound's is its own `top`). Once per fit with the metric, one pass over the
    held-out relevances."""
    if held_out == 0 or call[].eval_groups.rows == 0:
        raise Error("ValueError: mojolearn: eval_metric='PFound' is computed on held-out queries: pass "
            + "eval_set=(X_eval, y_eval, eval_group_id), with each row's subgroup as a fourth item where it has one")
    if eval_at != 0:
        raise Error("ValueError: mojolearn: eval_at is the cutoff of NDCG; eval_metric='PFound:top=<positions>' cuts "
            + "PFound")
    if call[].eval_subgroups.rows > 0 and call[].eval_subgroups.rows != held_out:
        raise Error("mojolearn: Length of eval_subgroup_id=" + String(call[].eval_subgroups.rows)
            + " and length of eval_set X=" + String(held_out) + " are different.")
    var y = read_f32(targets, held_out)
    # each task's first row that is no probability (-1: none); the ranges are ascending, so the first task that has one
    # holds the first of all, whatever the task count (audit w1086ba: one serial pass)
    var tasks = max(host_predict_task_count_work(held_out, held_out), 1)
    var chunk = host_predict_chunk(held_out, tasks)
    var first = List[Int](length=tasks, fill=-1)
    var yp = Pointer(to=y)
    var fp = Pointer(to=first)

    def scan(unit: Int) {imm chunk, imm held_out, imm yp, imm fp}:
        for i in range(unit * chunk, min(held_out, (unit + 1) * chunk)):  # native data loop (one task's relevances)
            if not (yp[][i] >= 0.0 and yp[][i] <= 1.0):
                fp[][unit] = i
                return

    host_parallelize(scan, tasks)
    for t in range(tasks):  # small-loop(tasks): one row number per host task
        if first[t] >= 0:
            raise Error("ValueError: mojolearn: eval_metric='PFound' reads each held-out y as a probability, so it "
                + "must be from 0 to 1; row " + String(first[t]) + " has " + String(y[first[t]]))


def _sk_early(slot: _SlotPtr, rows: Int, held_out: Int) -> Bool:
    """Whether a scikit-learn class's fit stops early (`_SK_W_EARLY`: on, or 'auto' above 10000 rows or with the
    `held_out` rows of an X_val given, as scikit-learn documents 'auto') with n_iter_no_change set. Lane w848
    (2026-12-24): 'auto' on fewer rows took X_val and y_val and never stopped on them."""
    var early = Int(slot[].sk[_SK_W_EARLY])
    return slot[].sk[_SK_W_ITER] > 0.0 and (early == 1 or (early == 2 and (rows > _SK_AUTO_ROWS or held_out > 0)))


def _fit_body[I: GbdtMemberImage](slot: _SlotPtr, call: _CallPtr, eval_weights: MemberMatrix, joint_words: List[UInt64],
                                  weights_name: StaticString = "sample_weight", train_decides: Bool = False,
                                  joint_map: Bool = False) raises:
    """The fit of kinds 0 to 2 (`_fit`'s body, the door's `gbdt_fit`; `_sk_fit_split` runs it on its split).
    `eval_weights`: the held-out rows' weights (the rows the split set aside, or the caller's sample_weight_val; no
    rows for unit weight), `weights_name` the argument they came from, which their refusal names. `train_decides`: the
    held-out rows are the training rows themselves (validation_fraction=None). `joint_map` (lane w1070): the held-out
    rows are the fit's own, set aside by `_sk_fit_split`: a fit with categorical_features makes its category map over
    both parts (`_category_fit_joint`). `joint_words` (lane w1179): that map, already made where both parts were one slot,
    whose rows hold its codes (`_sk_split_there`); empty for any other fit. The held-out rows, their targets and their
    weights are host words, or the words of slots beside a fit's own in slots."""
    _whole(call, "Gbdt")
    if call[].fit_output != 0:
        raise Error("TypeError: a Gbdt member has no fit output")
    _dense(call[].x, MEMBER_F32, "X")
    var cat_columns = _sorted_unique(slot[].cat_given)
    var rows = call[].x.rows
    var cols = call[].x.cols
    if rows == 0 or cols == 0:
        raise Error("mojolearn: fit requires at least one row and one feature")
    var kind = slot[].kind
    var sk_features = 0
    # (lane w707) a warm fit's kept model, and what the learner has no slot for; both empty for every other fit
    var warm = _WarmPlan()
    var stage = GbdtStageOptions()
    var found = _FitWeights()
    if kind == _KIND_CLASSIFIER or kind == _KIND_REGRESSOR:
        # the scikit-learn classes' fit-time settings, before the config is read below (lane w520-s4)
        warm = _warm_plan(slot, call)
        sk_features = _sk_fit_config(slot, call, warm, stage, found)
    if kind == _KIND_CLASSIFIER:
        _dense(call[].y, MEMBER_I32, "y (class codes)")
    else:
        _dense(call[].y, MEMBER_F32, "y")
    ref config = slot[].config
    var grouped = call[].groups.rows > 0
    var target_dim = 1
    if _multi_regression(config.loss):
        target_dim = call[].y.cols
        if target_dim < 2:
            raise Error("mojolearn: " + config.loss + " needs y of shape (n_samples, "
                        + "n_targets) with n_targets >= 2, got " + String(target_dim) + " "
                        + "(CatBoost: \"Only one class found, can't learn "
                        + "multiclass objective\")")
        if grouped or call[].pairs.rows > 0:
            raise Error("mojolearn: loss_function='" + config.loss + "' does not read group_id or pairs")
    elif call[].y.cols != 1:
        raise Error("TypeError: a Gbdt member reads one target column")
    if call[].y.rows != rows:
        raise Error("mojolearn: y has " + String(call[].y.rows) + " values for " + String(rows) + " rows")
    var multi = _multi_output(config.loss)
    # The classifier's codes become the learner's float32 targets (the
    # adapter's `_codes_f32`); finite by construction. A multi-target y is
    # read column-major (the door admits it in that order).
    var codes = List[Float32]()
    # (lane w1090d) A y IN A SLOT (a negative word; `_handoff_op`): the trainer reads the targets there (gbdt/train.mojo
    # `y_word`), several of them row by row; a classifier's codes become float32 in a second slot, on the device
    var y_there = call[].y.data < 0
    var codes_there = MemberLeft(MemberHandoff())
    var y_addr = call[].y.data
    if kind == _KIND_CLASSIFIER and y_there:
        if call[].classes < 2:
            raise Error(_ONE_CLASS)
        codes_there = MemberLeft(member_y_floats(call[].route, call[].y))
        y_addr = member_x_word(codes_there.slot.view())
    elif kind == _KIND_CLASSIFIER:
        codes = _class_codes_f32(call[].y.data, rows, call[].classes)
    elif target_dim > 1 and not y_there:
        codes = _column_major(call[].y.data, rows, target_dim)
    if len(codes) > 0:
        y_addr = Int(codes.unsafe_ptr())  # the finished list's; named past the fit below
    if kind != _KIND_CLASSIFIER and not y_there and not trees_finite_f32(y_addr, rows * target_dim):
        # (lane w1090d: the words a y in a slot is refused in, core/member_handed_y.mojo `handed_targets`)
        raise Error(member_value_error_finite(_sk_name(slot), "y"))
    if config.loss == "Gamma" and not y_there and _sk_not_positive(call[].y, "y"):
        # (lane w1049) scikit-learn's words (_hist_gradient_boosting/gradient_boosting.py `_encode_y`); one compare a
        # fit of any other loss (a slot's words are tested by the trainer, gbdt/train.mojo, in this text)
        raise Error("ValueError: loss='gamma' requires strictly positive y.")
    if config.nan_mode == "Forbidden":
        var has_nan: Bool
        if call[].x.data < 0:
            # THE FOLD X WORD (lane vdf2-tail2): the same test as a device
            # reduction over the fold slot (XG_SLOT_NAN, gbdt/fold_x_scan.mojo:
            # a NaN refuses, an infinity does not), at the host check's place
            # in the refusal order; one word comes home, X never does
            has_nan = xg_slot_nan(entry_ref_gil_free(call[].route.entry), call[].x.data, rows * cols) >= 0
        else:
            has_nan = not trees_finite_f32(call[].x.data, rows * cols) and _has_nan(call[].x.data, rows * cols)
        if has_nan:
            raise Error("mojolearn: nan_mode='Forbidden' but X contains NaN. "
                        + "CatBoost refuses this pair; this implementation would otherwise "
                        + "bin the NaNs silently with no NaN bin. Use "
                        + "nan_mode='Min' or 'Max', or clean the column.")
    var n_classes = 0
    if multi:
        if not y_there:
            n_classes = _code_classes(y_addr, rows, config.loss)
        elif kind == _KIND_CLASSIFIER:
            n_classes = call[].classes  # (the codes were made of these labels: every class has a row)
        else:
            n_classes = _slot_code_classes(call, config.loss)
        if len(config.class_weights) != 0 and len(config.class_weights) != n_classes:
            raise Error("mojolearn: class_weights needs " + String(n_classes) + " entries for " + config.loss)
    var flags = _feature_flags(slot, cols)
    var n_flags = cols if len(slot[].cat_given) + len(slot[].hot_given) > 0 else 0
    var entry = entry_ref_gil_free(call[].route.entry)
    var row_major = False
    if n_flags == 0:
        try:
            row_major = xg_row_major(entry)
        except:
            row_major = False
    var scratch = List[Float32]()
    var x_addr = call[].x.data
    if x_addr < 0 and not row_major and n_flags == 0:
        # THE FOLD X WORD (lane vdf-scope-trees4): the row-major fit reads it,
        # and (lanes vdf2-gbdtcat, vdf2-gbdtcat2) a one-hot or cat_features
        # fit, whose trainer lays the slot out column-major on the device;
        # `_fold_op` hands it only to an image that says so
        raise Error("RuntimeError: a Gbdt member's fold X word reached a fit without the row-major device quantizer")
    if not row_major and x_addr >= 0:
        scratch = _column_major(call[].x.data, rows, cols)
        x_addr = Int(scratch.unsafe_ptr())
    # The category map of this fit: the dense codes replace the categorical
    # columns of the member's own column-major copy (the caller's X is never
    # written).
    var fit_map = len(cat_columns) != 0
    var fitted_map = List[UInt64]()
    # (lane w1070) HistGradientBoosting's categorical_features: `cat_columns` are this fit's categorical columns
    # (`_fit` resolved them); `sets_joint`: their map is made over the training rows and the fit's own validation
    # rows together; `sets_absent[c]`: column c's map then holds a missing value no training row has.
    # (audit w1070a) `sets_fit`: this fit has such columns (a fit without a categorical column pays the one length
    # test `fit_map` is); `sets_kept`: it is a WARM fit, which keeps the first fit's categories and their codes as it
    # keeps every feature's bins (the kept trees and the new ones then read one grid; scikit-learn fits its encoder and
    # its bins again and reads the kept trees on the new ones: the class's documented difference, warm_start's note)
    var sets_fit = fit_map and _sk_sets_form(slot) != 0
    var sets_kept = sets_fit and warm.stages > 0
    # (of two host blocks; the two slots of an X held on the device were coded with one map before the split: `joint_words`)
    var sets_joint = joint_map and sets_fit and not sets_kept and x_addr >= 0
    var sets_absent = List[Bool]()
    if not fit_map and (call[].cat_keys.rows > 0 or call[].eval_cat_keys.rows > 0):
        raise Error("TypeError: a Gbdt member reads categorical keys only with cat_features")
    if fit_map and x_addr < 0:
        # THE FOLD X WORD (lane vdf2-gbdtcat2): `_category_fit` on the device
        # over the fold slot (its rows are the fold's own copy, ROW-MAJOR):
        # the same keys, the same ascending distinct run, the same codes,
        # written over the slot's categorical columns; the stored map's words
        # come home, X does not. `_fold_op` sends no slot with cat_keys.
        if call[].cat_keys.rows > 0:
            raise Error("RuntimeError: a Gbdt member's fold X word reached a fit with cat_keys")
        if sets_kept:
            # a warm categorical fit of a hand-off X: `_handoff_op` coded the slot with the kept map on the device
            # (`member_handoff_codes`, as a predict's). Whether a kept missing category is among THESE rows is read
            # on the device, as the host route reads it off its rows (`_codes_absent_handed`)
            fitted_map = slot[].cat_map.copy()
            sets_absent = _codes_absent_handed(call, fitted_map, cols, x_addr, rows)
        elif len(joint_words) > 0:
            # the same question of the joint map: whether a missing category is among the TRAINING rows
            fitted_map = joint_words.copy()
            sets_absent = _codes_absent_handed(call, fitted_map, cols, x_addr, rows)
        else:
            fitted_map = xg_slot_category_fit(entry, x_addr, rows, cols, cat_columns)
    elif sets_kept:
        # the kept map over this fit's rows: a category the first fit did not see takes the unseen code, which the
        # kept trees and the new ones route as a missing value (set_split_body.mojo, the last rule)
        fitted_map = slot[].cat_map.copy()
        _category_apply_map(fitted_map, cols, x_addr, rows, call[].cat_keys)
        sets_absent = _codes_absent(fitted_map, cols, x_addr, rows)
    elif fit_map and not (sets_joint and call[].eval_x.rows > 0):
        # (a categorical fit's own validation rows: the map is made over both parts, below)
        fitted_map = _category_fit(cat_columns, x_addr, rows, call[].cat_keys)
    var n_weights = 0
    var weight_sum = 0.0  # of the fit's sample weights (0 without them)
    var w_addr = call[].x.data
    if call[].weights.rows > 0:
        # lane nf-pa (wave 4): THE ONE weights body every Gbdt fit takes (the OrderedRMSE / FeatureFreq fits below
        # already did): finite, non-negative, a positive sum. The plain fit refused NaN, inf and a negative weight
        # deeper in, but fitted all-zero weights (box run 0083, parity_a inputs row 1). One pass, once per fit
        weight_sum = _weights_found(call, entry, rows, found)
        w_addr = call[].weights.data
        n_weights = rows
    # THE HELD-OUT SET (lane mf-left4): the fit door's `_eval_set` on the
    # member's views, in its order and words; its X column-major (the door
    # admits it F-order on either route) with the fit's category map over it.
    var n_eval = 0
    var eval_constant = False
    var eval_cm = List[Float32]()
    var eval_targets = List[Float32]()
    var eval_codes = MemberLeft(MemberHandoff())  # (lane w1179: a classifier's held-out codes of a slot, as float32 there)
    var ex_addr = x_addr
    var ey_addr = y_addr
    if call[].eval_x.rows > 0:
        _dense(call[].eval_x, MEMBER_F32, "eval_set X")
        if call[].eval_x.cols != cols:
            raise Error("mojolearn: eval_set X has " + String(call[].eval_x.cols) + " features "
                        + "for a fit on " + String(cols))
        n_eval = call[].eval_x.rows
        # (lane w1179) the fit's OWN held-out rows of an X held on the device: a slot, row by row, whose categorical columns
        # hold the map's codes already (the kept map's by `_handoff_op`, the joint one's by `_sk_split_there`; under
        # validation_fraction=None it is the training rows' own slot, coded above)
        var eval_there = call[].eval_x.data < 0
        if not eval_there:
            eval_cm = _column_major(call[].eval_x.data, n_eval, cols)
        if eval_there:
            pass
        elif fit_map and sets_joint:
            fitted_map = _category_fit_joint(cat_columns, x_addr, rows, call[].cat_keys, Int(eval_cm.unsafe_ptr()),
                                             n_eval, call[].eval_cat_keys, sets_absent)
        elif fit_map:
            _category_apply_map(fitted_map, cols, Int(eval_cm.unsafe_ptr()), n_eval, call[].eval_cat_keys)
        if kind == _KIND_CLASSIFIER:
            _dense(call[].eval_y, MEMBER_I32, "eval_set y (class codes)")
        else:
            _dense(call[].eval_y, MEMBER_F32, "eval_set y")
        if call[].eval_y.cols != target_dim:
            if target_dim > 1:
                raise Error("ValueError: mojolearn: eval_set y has " + String(call[].eval_y.cols)
                            + " targets a row for a fit of " + String(target_dim))
            raise Error("TypeError: a Gbdt member reads one eval_set target column")
        if call[].eval_y.rows != n_eval:
            raise Error("mojolearn: eval_set y has " + String(call[].eval_y.rows) + " values for "
                        + String(n_eval) + " rows")
        var own_y = call[].eval_y.data == call[].y.data  # (validation_fraction=None: the training rows' targets)
        ey_addr = call[].eval_y.data
        var ey_there = ey_addr < 0
        if ey_there and own_y:
            ey_addr = y_addr
        elif ey_there and kind == _KIND_CLASSIFIER:
            eval_codes = MemberLeft(member_y_floats(call[].route, call[].eval_y))
            ey_addr = member_x_word(eval_codes.slot.view())
        elif ey_there:
            pass  # (float32 targets, read row by row there)
        elif kind == _KIND_CLASSIFIER:
            # the caller's int32 class codes, as the fit's y
            eval_targets = _class_codes_f32(call[].eval_y.data, n_eval, call[].classes)
        elif target_dim > 1:
            # (lane w1089b) MultiRMSE's held-out targets, one plane a target as the fit's y
            eval_targets = _column_major(call[].eval_y.data, n_eval, target_dim)
        if len(eval_targets) > 0:
            ey_addr = Int(eval_targets.unsafe_ptr())  # the finished list's; named past the fit below
        if not ey_there and kind != _KIND_CLASSIFIER and not trees_finite_f32(ey_addr, n_eval * target_dim):
            raise Error("mojolearn: " + (String("eval_set y (the eval_set labels)") if multi else String("eval_set y"))
                        + " must be finite (no NaN or infinity)")
        if not ey_there:
            # (a slot's are rows of the fit's own y, tested whole at the door; `eval_constant` is read by an automatic
            # learning rate alone, which the classes that split a fit do not have)
            var scanned = _eval_scan(ey_addr, n_eval * target_dim, multi)
            if multi and (scanned[1] or Int(scanned[2]) >= n_classes):
                raise Error("mojolearn: eval_set labels must be integer class codes "
                            + "within the training class range")
            eval_constant = scanned[0]
        ex_addr = call[].eval_x.data if eval_there else Int(eval_cm.unsafe_ptr())
        if eval_weights.rows > 0:
            # the weights of the held-out rows; validation_fraction=None reads the fit's own, checked above (the same
            # words AND as many of them: lane w726, a caller's sample_weight_val may start where its sample_weight does)
            stage.eval_weights = eval_weights.data
            var no_weight = False
            if n_weights == n_eval and eval_weights.data == w_addr:
                stage.eval_weight_sum = weight_sum
            elif eval_weights.data < 0:
                stage.eval_weight_sum = _slot_weights_check(call, entry, eval_weights, n_eval, no_weight, weights_name)
            else:
                stage.eval_weight_sum = gbdt_weights_check(eval_weights.data, n_eval, weights_name)
    if sets_fit:
        # (lane w1070) THE FIT'S CATEGORY-SET COLUMNS into its request (`_sk_sets_request`): each one's categories and
        # its missing code from the map just fitted (`_sk_sets_of_map`, scikit-learn's cardinality refusal with it).
        # A monotone constraint on one is refused in scikit-learn's words (_hist_gradient_boosting/grower.py).
        # (audit w1070a: a mask that selects no column, and 'from_dtype' on an X without a categorical column, are
        # not here: they are the fit without the parameter, its search, its bits and its cost)
        var set_counts = List[Int]()
        var set_missing = List[Int]()
        # (audit w1070a) a column of 255 categories and a missing value: its map and the rows' codes take the spare
        # form here, after the held-out rows were coded (`_sk_spare_missing`); a warm fit reads the kept map's form
        var spare_present = List[Bool]()
        if sets_kept:
            spare_present = _spare_present_kept(fitted_map, cols, sets_absent)
        else:
            # (the held-out rows' block, but where they are the training rows themselves in one slot, coded again once)
            spare_present = _sk_spare_missing(call, fitted_map, cols, x_addr, rows,
                                              ex_addr if ex_addr != x_addr else 0, n_eval, sets_absent)
        _sk_sets_of_map(slot, fitted_map, cols, sets_absent, spare_present, set_counts, set_missing)
        var request = slot[].config.constraints.split(" ")
        var signed = Int(String(request[5])) if len(request) > 5 else 0
        for k in range(signed):  # small-loop(the request's monotone features, once per fit)
            if 7 + 2 * k >= len(request):
                break
            var constrained = Int(String(request[6 + 2 * k]))
            for c in range(len(cat_columns)):  # small-loop(the fit's categorical columns)
                if cat_columns[c] == constrained:
                    raise Error("ValueError: Categorical features cannot have monotonic constraints.")
        slot[].config.constraints = _sk_sets_request(slot[].config.constraints, cat_columns, set_counts, set_missing)
    if call[].pairs_weight.rows > 0 and call[].pairs.rows == 0:
        raise Error("mojolearn: pairs_weight needs pairs")
    var paired = call[].pairs.rows > 0
    if paired:
        if config.loss != "PairLogit":
            raise Error("NotImplementedError: mojolearn: pairs are read by loss_function='PairLogit' only; "
                        + "loss_function='" + config.loss + "' does not use them")
    var words = gbdt_fit_words(config, rows, cols, n_flags, n_weights, n_eval, eval_constant)
    if target_dim != 1:
        gbdt_pad_tail(words)
        gbdt_push_int(words, target_dim)
    var sizes = List[UInt32]()
    var pair_words = List[UInt32]()
    var pair_weights = List[Float32]()
    if grouped or paired:
        if grouped:
            sizes = _group_sizes(call, rows)
        else:
            # (lane w1089b) pairs without group_id: the pairs alone say which rows are compared, so the rows are one
            # group. CatBoost groups them by the pairs' connected components, and its trees are the ones of any
            # grouping that holds every pair (Q3 of w1089/probes.txt: the fit without group_id, the components as
            # group_id and one group for every row are one model); the pair was refused
            sizes.append(UInt32(rows))
        gbdt_pad_tail(words)
        gbdt_push_int(words, Int(sizes.unsafe_ptr()))
        gbdt_push_int(words, len(sizes))
        if config.loss == "PairLogit":
            if not paired:
                # No pairs: every pair within a group, as the door with none.
                gbdt_push_int(words, Int(sizes.unsafe_ptr()))
                gbdt_push_int(words, -1)
                gbdt_push_int(words, Int(sizes.unsafe_ptr()))
            else:
                # The caller's pairs (lane mf-left4), as the door pushes them.
                _pairs_words(call, rows, pair_words, pair_weights)
                gbdt_push_int(words, Int(pair_words.unsafe_ptr()))
                gbdt_push_int(words, len(pair_weights))
                gbdt_push_int(words, Int(pair_weights.unsafe_ptr()))
    # (lane lack-a2) eval_at and a GROUPED held-out set, the door's order and words (gbdt_fit_unpack :1588-1602):
    # eval_at is the fit keyword's option word 0 (MEMBER_FIT_OPTIONS; 0 None: the schema refuses 0 as Python does), the
    # held-out query ids `call.eval_groups` (core/member_fit_arrays.mojo). A fit with neither pays two tests.
    var eval_at = 0
    if (call[].flags & MEMBER_FIT_OPTIONS) != 0 and call[].params != 0 and call[].param_count >= 1:
        eval_at = Int(_F64P(unsafe_from_address=call[].params)[unsafe_offset=0])
    if eval_at != 0:
        if n_eval == 0 or not (config.loss == "lambdarank" or config.loss == "rank_xendcg"):
            raise Error("eval_at requires a held-out lambdarank or rank_xendcg pool")
        check_eval_at(eval_at)
    if config.eval_metric.byte_length() > 0:
        _pfound_check(call, eval_at, ey_addr, n_eval)
    var eval_sizes = List[UInt32]()
    if call[].eval_groups.rows > 0:
        if n_eval == 0:
            raise Error("mojolearn: eval_group_id must name the query of each held-out row")
        if not grouped and not paired:
            raise Error("mojolearn: a grouped eval_set needs training group_id")
        eval_sizes = _id_sizes(call[].eval_groups, n_eval)
        if eval_at != 0:
            gbdt_push_int(words, eval_at)
        gbdt_push_int(words, Int(eval_sizes.unsafe_ptr()))
        gbdt_push_int(words, len(eval_sizes))
    var options = gbdt_fit_options(config, rows)
    var rate = words.rate
    if warm.stages > 0:
        if config.n_estimators == 0:
            # the kept stages are all this fit asks for: scikit-learn grows none, and its GradientBoosting predicts
            # with the kept trees at the current learning rate
            if warm.scaled:
                _release_resident[I](slot)
                _sk_trees_clear(slot)
                slot[].x_text = List[Int32]()
                swap(slot[].text, warm.text)  # it holds its leaf weights (`_warm_plan`)
                slot[].leaf_pairs = List[UInt32]()
                slot[].full_text = String("")
                slot[].rate = rate
            slot[].max_features = sk_features  # (audit w707a) scikit-learn sets max_features_ before it counts the stages
            slot[].notices = List[Float64]()  # (this fit scored nothing)
            return
        # (lane w1067) a kept model of three classes or more holds one tree per class already (every such fit grows
        # them; `gbdt_text_class_stages`, which turned a kept model of shared trees into that form, is gone with them)
        stage.kept_text = Int(warm.text.unsafe_ptr())
        stage.kept_bytes = warm.text.byte_length()
        stage.kept_stages = warm.stages
        if _sk_family(slot) == _SK_HGB and n_eval > 0:
            if slot[].sk[_SK_W_VFRAC] == 0.0 and len(warm.test) == 0:
                # validation_fraction=None: the scores of the training rows (scikit-learn's `_should_stop(train_score_)`)
                stage.kept_test = Int(warm.learn.unsafe_ptr())
                stage.kept_tests = len(warm.learn)
            else:
                stage.kept_test = Int(warm.test.unsafe_ptr())
                stage.kept_tests = len(warm.test)
    # THE START (lane w1072): init=<an estimator>, a copy of it fitted on this fit's rows (after an early-stopping split,
    # as scikit-learn's `fit`), a warm fit's the kept one; its predictions of the training and the held-out rows are the
    # scores the stages start from. Two compares for any other fit
    var held = GbdtStartHeld(0)
    var start = slot[].start if warm.stages > 0 else 0
    var given = _init_given(slot)
    if given != 0 and warm.stages == 0:
        held.fitted = nested_start_fit(given, call[].x.data, call[].y.data, w_addr if n_weights > 0 else 0, rows, cols,
                                       call[].classes if kind == _KIND_CLASSIFIER else 0)
        start = held.fitted
    var row_scores = GbdtStartScores()
    var held_out_scores = GbdtStartScores()
    if start != 0:
        var device = _start_device(call)
        var link = gbdt_start_link(config.loss) if kind == _KIND_CLASSIFIER else 0
        row_scores = gbdt_start_scores(call[].route, entry, start, call[].x, link, call[].classes, device, call[].crossed)
        stage.start = row_scores.word
        if n_eval > 0:
            held_out_scores = gbdt_start_scores(call[].route, entry, start, call[].eval_x, link, call[].classes, device,
                                                call[].crossed)
            stage.start_held = held_out_scores.word
    if slot[].early_on and slot[].sk[_SK_W_SCORING] != 0.0:
        # (lane w1068) early_on: a scikit-learn class's fit, so it has its words
        _sk_scorer(slot, call, w_addr if n_weights > 0 else 0, train_decides, stage)
    if stage.active():
        gbdt_add_stage_options(options, config.border, stage_options_text(stage))
    if config.eval_metric.byte_length() > 0:
        # (lane w1068) the held-out queries' metric and their subgroup codes, the core's words until the fit returns
        gbdt_add_held_metric(options, config.border, pfound_request_text(
            config.eval_metric, call[].eval_subgroups.data, call[].eval_subgroups.rows))
    if config.ctr_words.byte_length() > 0:
        # (lane w1089g) simple_ctr / combinations_ctr; (lane w1089h) per_feature_ctr, whose columns are asked here
        # against this fit's, once for both columns of the library
        var described = ctr_described_features(config.ctr_words)
        for k in range(len(described)):  # small-loop(the features per_feature_ctr describes)
            if described[k] >= cols:
                raise Error("ValueError: mojolearn: per_feature_ctr: Feature " + String(described[k])
                            + " in per-feature-priors does not exist (X has " + String(cols) + " columns)")
            if n_flags == 0 or (flags[described[k]] & UInt32(1)) == UInt32(0):
                raise Error("ValueError: mojolearn: per_feature_ctr: Feature " + String(described[k])
                            + " in per-feature-priors is not categorical (it is not in cat_features)")
        gbdt_add_ctr_words(options, config.border, config.ctr_words)
    # The word lists move into the request by swap: moving the fields would leave
    # `words` and `options` partly destroyed.
    var fit_ints = List[Int]()
    swap(fit_ints, words.ints)
    var fit_floats = List[Float64]()
    swap(fit_floats, words.floats)
    var fit_bad = List[UInt8]()
    swap(fit_bad, words.bad)
    var fit_strs = List[String]()
    swap(fit_strs, options.strs)
    var args = GbdtFitArgs(x_addr, y_addr, w_addr, Int(flags.unsafe_ptr()), ex_addr, ey_addr,
                           fit_ints^, fit_floats^, fit_bad^, fit_strs^)
    var outcome = xg_fit(entry, row_major, args)
    _ = held_out_scores.word  # the starting scores the fit read through their addresses
    var scored = n_eval > 0
    if _sk_family(slot) == _SK_HGB:
        # (audit w707a) scikit-learn's two score lists of the HistGradientBoosting pair grow only in a fit that stops
        # early, and a warm fit that does not keeps the ones it has (gradient_boosting.py `fit`)
        if config.od.byte_length() == 0:
            outcome.learn = List[Float64]()
            outcome.test = List[Float64]()
        scored = len(outcome.test) + len(warm.test) > 0
    if n_weights > 0 and _sk_family(slot) != 0 and not stage.scored() and not stage.bag_leaves:
        # the learner's curve is the weighted sum of the rows' losses over the ROW COUNT; scikit-learn's train_score_ is
        # their weighted average, over the summed weights. (A scorer's value is weighted already; with subsample < 1 the
        # stage driver divides each stage's loss by the weights that stage drew: audit w1067a)
        var scale = Float64(rows) / weight_sum
        for i in range(len(outcome.learn)):  # small-loop(the new stages' losses, once per weighted fit)
            outcome.learn[i] = identical_mul64(outcome.learn[i], scale)
    if warm.stages > 0:
        _warm_join(warm, outcome, scored)  # the new trees behind the kept ones, the curves with them
    # `feature_importances_` (lane mf-imp6): the door's RUN on the same block
    # the fit read (its layout, the categorical columns as their codes, the
    # fit's weights), on the route's column.
    # (the fold slot holds C-order rows whatever route the fit took)
    # (lane w1089c) symmetric trees hold no leaf weights; the importances sum them, so the state keeps that sum for
    # TreeExplainer without background data (the model file's leaf weights, CatBoost's `leaf_weights`): two words a leaf
    # in the same drain, no row read again
    var pairs = _leaf_pairs(outcome.text)
    var imp = xg_importances(entry, outcome.text, x_addr, rows, cols, row_major or x_addr < 0, w_addr, n_weights,
                             Int(pairs.unsafe_ptr()) if len(pairs) > 0 else 0, len(pairs) // 2 - 1)
    _ = len(scratch)  # the column-major copy lives until the fit and the importances returned
    _ = len(codes)  # the classifier's float32 targets (or the column-major y) too
    _ = len(flags)
    _ = len(sizes)
    _ = len(eval_sizes)  # (lane lack-a2) the held-out query sizes the fit read
    _ = len(eval_cm)  # the held-out X and targets the fit read
    _ = len(eval_targets)
    _ = eval_codes.slot.slot
    _ = len(pair_words)  # the pairs and their weights the fit read
    _ = len(pair_weights)
    var ctr = gbdt_text_has_ctr(outcome.text)
    if ctr and not fit_map:
        raise Error("RuntimeError: mojolearn: a Gbdt member fit returned a CTR model (no cat_features were given)")
    var dim: Int
    if ctr and entry_ref_vendor(entry) == 0:
        # The host image's CTR model: its dimension from the model text's own
        # parse (the door reads the same word, `host_archive_gbdt_state`).
        var parsed = host_archive_gbdt_text(outcome.text)
        dim = parsed.metadata["dim"]
    else:
        dim = xg_model_dim(entry, outcome.text)
    if warm.stages > 0:
        slot[].start = 0  # the kept estimator stays held through the clear, and goes back below
    _clear[I](slot)
    slot[].start = held.take() if warm.stages == 0 else start
    swap(slot[].cat_map, fitted_map)
    slot[].max_features = sk_features  # `max_features_` (lane w520-s4; 0 for the booster)
    slot[].early_on = slot[].config.od.byte_length() > 0 and sk_features > 0  # `do_early_stopping_` (lane w520-s4a)
    swap(slot[].imp, imp)
    slot[].bias = gbdt_bias_of(outcome.text, slot[].bias_rest)  # `_clear` emptied the list
    swap(slot[].text, outcome.text)  # by swap: `outcome` is read after (moving a field out of it is refused)
    swap(slot[].learn, outcome.learn)
    swap(slot[].notices, outcome.notices)
    # The held-out curve (`test_loss_curve_`: None without an eval set).
    slot[].has_test = scored
    if scored:
        swap(slot[].test, outcome.test)
    slot[].best_iteration = outcome.best_iteration
    slot[].stopped_early = outcome.stopped_early
    slot[].features = cols
    slot[].dim = dim
    # (lane w1067) a model of one tree per class holds one score column a class; the learner's own MultiClass model
    # (the booster's) holds the last class at 0, one column fewer than its classes
    slot[].classes = dim + 1 if config.loss == "MultiClass" else (dim if config.loss == "MultiClassOneVsAll" else 0)
    if stage.class_trees:
        slot[].classes = dim
    if kind == _KIND_CLASSIFIER and slot[].classes == 0:
        slot[].classes = 2  # the binary classifier's two classes (lane w520-s4: its OUTPUTS and n_classes read them)
    slot[].rate = rate
    slot[].ordered = options.boosting == "Ordered"
    slot[].class_trees = stage.class_trees
    swap(slot[].leaf_pairs, pairs)
    if outcome.fit_loop.recorded:
        # `fit_loop_` through C (GB_BLOCK_FIT_LOOP_MS, lane lack-a): the fit's own loop clock, as the door's PACK
        # (bindings/trees_public_gbdt_fit_door.mojo:1680-1686) reads it; two words once per fit, nothing in the loop
        slot[].fit_loop_ms = [Float64(outcome.fit_loop.iterations), outcome.fit_loop.milliseconds()]
    slot[].fitted = True
    if _sk_family(slot) == _SK_GB and config.bootstrap == "Bernoulli" and config.subsample < 1.0:
        # (lane w520-s4a) oob_improvement_ / oob_scores_ / oob_score_: the fitted model's staged raw predictions over
        # this fit's rows, then the curve over each stage's subsample regenerated from the fit's seed (`_sk_oob`)
        _sk_oob(slot, call, y_addr, w_addr if n_weights > 0 else 0, row_scores)
        if warm.stages > 0 and len(warm.oob) == warm.stages + 1:
            # the kept stages' values stand as their own fit computed them (scikit-learn extends the two arrays); a
            # state carried without its curve (set_params) takes them from this fit's rows. The first new stages, when
            # their draws took every row, hold the last kept stage's loss (`gb_oob_carry`): its own fit's value too
            var recomputed = slot[].oob[warm.stages]
            var fresh = warm.stages + 1
            while fresh < len(slot[].oob) and slot[].oob[fresh] == recomputed:  # small-loop(the new stages)
                slot[].oob[fresh] = warm.oob[warm.stages]
                fresh += 1
            for i in range(len(warm.oob)):  # small-loop(the kept stages, once per warm fit)
                slot[].oob[i] = warm.oob[i]
    _ = len(codes)  # the classifier's float32 codes, read by the curve through `y_addr`
    _ = codes_there.slot.slot  # (or the slot of them: lane w1090d)
    _ = row_scores.word  # the training rows' starting scores, read by the fit and the curve through their address
    _ = len(warm.oob)


def _init_given(slot: _SlotPtr) -> Int:
    """The caller's estimator `init` names (the state's handle), 0 for None, 'zero' and the classes that have none."""
    return Int(bitcast[DType.int64](slot[].sk[_SK_W_INIT])) if len(slot[].sk) == _SK_WORDS else 0


def _start_device(call: _CallPtr) -> Bool:
    """Whether the starting scores lie in a hand-off slot: an image whose predict and trainer read one, with the store
    (`_handoff_device`'s rule). One capability call, once per fit or prediction of a model with a starting estimator."""
    try:
        if (xg_caps(entry_ref_gil_free(call[].route.entry)) & XG_CAP_SLOT_X) == 0:
            return False
    except:
        return False
    return member_fold_store_ready(call)


def _start_scores(slot: _SlotPtr, call: _CallPtr) raises -> GbdtStartScores:
    """The starting scores of the caller's rows, for one prediction of a model that starts from an estimator."""
    var link = gbdt_start_link(slot[].config.loss) if slot[].kind == _KIND_CLASSIFIER else 0
    return gbdt_start_scores(call[].route, entry_ref_gil_free(call[].route.entry), slot[].start, call[].x, link,
                             _classifier_classes(slot), _start_device(call), call[].crossed)


def _warm_join(mut warm: _WarmPlan, mut outcome: GbdtFitOutcome, has_test: Bool) raises:
    """The model a warm fit leaves, in `outcome`'s place: the kept text with the new trees behind it
    (gbdt/trees_gbdt_metadata.mojo `gbdt_text_join`), the kept curves before the new values, and the best iteration of
    the whole held-out curve (its first smallest value, the detector's rule). Once per warm fit."""
    outcome.text = gbdt_text_join(warm.text, outcome.text)
    swap(warm.learn, outcome.learn)
    for i in range(len(warm.learn)):  # small-loop(the new stages' losses)
        outcome.learn.append(warm.learn[i])
    if has_test:
        # a kept fit without held-out rows left no values: the curve then starts at a later stage (audit w707a: the best
        # iteration counted from the curve's first value)
        var lead = warm.stages - len(warm.test)
        swap(warm.test, outcome.test)
        for i in range(len(warm.test)):  # small-loop(the new stages' held-out losses)
            outcome.test.append(warm.test[i])
        var best = 0
        for i in range(1, len(outcome.test)):  # small-loop(the stages)
            if outcome.test[i] < outcome.test[best]:
                best = i
        outcome.best_iteration = max(best + lead, 0)  # (a HistGradientBoosting curve begins with the starting point's)


def _own_fit_weights(call: _CallPtr, entry: EntryRef, rows: Int) raises:
    """The sample weights of the two kinds with a fit of their own, `rows` of them, tested: host words by
    `gbdt_weights_check`; a slot's (lane w1179) where they lie, in the same words (`_slot_weights_check`)."""
    _dense(call[].weights, MEMBER_F32, "sample weights")
    if call[].weights.rows * call[].weights.cols != rows:
        raise Error("mojolearn: sample_weight must have one value per row")
    if call[].weights.data < 0:
        var zero = False
        _ = _slot_weights_check(call, entry, call[].weights, rows, zero)
    else:
        _ = gbdt_weights_check(call[].weights.data, rows)


def _fit_feature_freq[I: GbdtMemberImage](slot: _SlotPtr, call: _CallPtr) raises:
    """`ExperimentalTwoLevelFeatureFreq.fit(X, y, sample_weight=)` on the member's views: the door's
    checks in its order and words (`gbdt_feature_freq_check` over the member's column-major copy of X, as
    the door admits X in F order; y finite, one per row; `gbdt_weights_check`), then the estimator's own
    fit (`xg_feature_freq_fit` through the route's gbdt entry: the body its door runs) and the state the
    door's PACK publishes (one model dimension, bias 0, no curves). (lane w1179) X, y and the weights may each be
    a slot's word (`_handoff_op`): what they hold is tested by the fit on the device, in the same words
    (gbdt/estimator.mojo `gbdt_fit_two_level_feature_freq`), and no row comes home."""
    _whole(call, "Gbdt")
    var name = _name(slot[].kind)
    if call[].fit_output != 0:
        raise Error("TypeError: a Gbdt member has no fit output")
    if (call[].eval_x.rows > 0 or call[].groups.rows > 0 or call[].pairs.rows > 0 or call[].cat_keys.rows > 0
            or call[].eval_cat_keys.rows > 0):
        raise Error("TypeError: an " + name + " member's fit reads X, y and sample weights only")
    _dense(call[].x, MEMBER_F32, "X")
    var rows = call[].x.rows
    var cols = call[].x.cols
    var entry = entry_ref_gil_free(call[].route.entry)
    var x_addr = call[].x.data
    var xcm = List[Float32]()
    if x_addr < 0:
        gbdt_feature_freq_shape(rows, cols, slot[].ff_sources)
    else:
        xcm = _column_major(x_addr, rows, cols)
        x_addr = Int(xcm.unsafe_ptr())
        gbdt_feature_freq_check(x_addr, rows, cols, slot[].ff_sources)
    _dense(call[].y, MEMBER_F32, "y")
    if call[].y.cols != 1 or call[].y.rows != rows or (
            call[].y.data > 0 and not trees_finite_f32(call[].y.data, rows)):
        raise Error("mojolearn: y must be finite with one value per row")
    var w_addr = call[].y.data
    var n_weights = 0
    if call[].weights.rows > 0:
        _own_fit_weights(call, entry, rows)
        w_addr = call[].weights.data
        n_weights = rows
    var src = List[UInt32](length=len(slot[].ff_sources), fill=UInt32(0))
    for i in range(len(slot[].ff_sources)):  # small-loop(the source columns)
        src[i] = UInt32(slot[].ff_sources[i])
    var text = xg_feature_freq_fit(entry, x_addr, call[].y.data, w_addr, Int(src.unsafe_ptr()), rows,
                                   cols, n_weights, len(src), slot[].ff_rate, slot[].ff_l2, slot[].ff_seed)
    var pairs = _leaf_pairs(text)  # `_fit_body`'s note
    # (a slot holds row-major rows, the copy column-major ones)
    var imp = xg_importances(entry, text, x_addr, rows, cols, x_addr < 0, w_addr, n_weights,
                             Int(pairs.unsafe_ptr()) if len(pairs) > 0 else 0, len(pairs) // 2 - 1)
    _ = len(xcm)  # the column-major copy lives until the fit and the importances returned
    _ = len(src)
    _clear[I](slot)
    swap(slot[].imp, imp)
    swap(slot[].leaf_pairs, pairs)
    slot[].text = text^
    slot[].learn = List[Float64]()
    slot[].has_test = False
    slot[].bias = 0.0
    slot[].best_iteration = 0
    slot[].stopped_early = False
    slot[].features = cols
    slot[].dim = 1
    slot[].classes = 0
    slot[].rate = slot[].ff_rate
    slot[].ordered = False
    slot[].fitted = True


def _fit_ordered[I: GbdtMemberImage](slot: _SlotPtr, call: _CallPtr) raises:
    """`OrderedRMSE.fit(X, y, permutation=, sample_weight=)` on the member's views (lane mf-hostent5): the
    door's checks in its order and words (`gbdt_ordered_rows_check` over the member's column-major copy of X, as
    the door admits X in F order; `gbdt_ordered_target_check`; the permutation through `gbdt_ordered_order`, its
    bijection test and uint32 cast; `gbdt_weights_check`), then the estimator's own fit (`xg_ordered_fit`
    through the route's gbdt entry: the body its door runs) and the state the door's PACK publishes (one model
    dimension, bias 0, no curves). The door's settings checks (`_ordered_options`) ran at the caller's UNPACK.
    No permutation given (every caller but one that hands the fit parameters): Python's TypeError for the
    missing keyword-only argument, as `OrderedRMSE.fit(X, y)` raises it. (lane w1179) X, y and the weights may each
    be a slot's word (`_handoff_op`): what they hold is tested by the fit on the device, in the same words
    (gbdt/train.mojo `train_ordered_rmse_ptr`); the permutation is numbers of the call."""
    _whole(call, "Gbdt")
    var name = _name(slot[].kind)
    if call[].fit_output != 0:
        raise Error("TypeError: a Gbdt member has no fit output")
    if (call[].eval_x.rows > 0 or call[].groups.rows > 0 or call[].pairs.rows > 0 or call[].cat_keys.rows > 0
            or call[].eval_cat_keys.rows > 0):
        raise Error("TypeError: an " + name + " member's fit reads X, y, the permutation and sample weights only")
    # THE FIT KEYWORD (lane M-GBDT, the C path): no `call.permutation`, but the option words [n, id 0 .. id n-1] of
    # the fit's `permutation` keyword (core/schema/gbdt.json OrderedRMSE fit; MEMBER_FIT_OPTIONS; the reader refused
    # a non-integral id in the door's words), widened once into the int64 ids the door's view holds. One pass over
    # the fit's rows, once per fit of a C caller; a caller that hands `call.permutation` pays one flag test.
    var keyword_ids = List[Int64]()
    var keyword_given = False
    if (call[].permutation.rows == 0 and (call[].flags & MEMBER_FIT_OPTIONS) != 0 and call[].params
            and call[].param_count >= 1):
        var option = _F64P(unsafe_from_address=call[].params)
        var n = Int(option[unsafe_offset=0])
        if n < 0 or 1 + n > call[].param_count:
            raise Error("mojolearn: internal error (please report it): OrderedRMSE's permutation option words end early")
        keyword_ids = List[Int64](length=n, fill=Int64(0))
        for i in range(n):  # small-loop(the fit's row ids: one widening pass, C path only)
            keyword_ids[i] = Int64(Int(option[unsafe_offset=1 + i]))
        keyword_given = True
    if call[].permutation.rows == 0 and not keyword_given:
        raise Error(_ORDERED_NO_PERMUTATION)
    _dense(call[].x, MEMBER_F32, "X")
    var rows = call[].x.rows
    var cols = call[].x.cols
    var entry = entry_ref_gil_free(call[].route.entry)
    var x_addr = call[].x.data
    var xcm = List[Float32]()
    if x_addr < 0:
        gbdt_ordered_shape(rows, cols)
    else:
        xcm = _column_major(x_addr, rows, cols)
        x_addr = Int(xcm.unsafe_ptr())
        gbdt_ordered_rows_check(x_addr, rows, cols)
    _dense(call[].y, MEMBER_F32, "y")
    if call[].y.cols != 1 or call[].y.rows != rows:
        raise Error("mojolearn: y must be one-dimensional with one value per row")
    if call[].y.data > 0:
        gbdt_ordered_target_check(call[].y.data, rows)
    var perm = call[].permutation
    if keyword_given:
        perm = MemberMatrix(Int(keyword_ids.unsafe_ptr()), len(keyword_ids), 1, MEMBER_I64)
    elif perm.home == MEMBER_HOME_DEVICE or not perm.dense_host(MEMBER_I64):
        raise Error("TypeError: a Gbdt member reads the permutation as a dense host int64 view")
    var order = gbdt_ordered_order(perm.data, perm.rows * perm.cols, rows)
    _ = len(keyword_ids)  # read through `perm` up to here
    var w_addr = call[].y.data
    var n_weights = 0
    if call[].weights.rows > 0:
        _own_fit_weights(call, entry, rows)
        w_addr = call[].weights.data
        n_weights = rows
    var text = xg_ordered_fit(entry, x_addr, call[].y.data, w_addr, Int(order.unsafe_ptr()), rows,
                              cols, n_weights, slot[].od_trees, slot[].od_depth, slot[].od_border, slot[].od_rate,
                              slot[].od_l2)
    var pairs = _leaf_pairs(text)  # `_fit_body`'s note
    var imp = xg_importances(entry, text, x_addr, rows, cols, x_addr < 0, w_addr, n_weights,
                             Int(pairs.unsafe_ptr()) if len(pairs) > 0 else 0, len(pairs) // 2 - 1)
    _ = len(xcm)  # the column-major copy lives until the fit and the importances returned
    _ = len(order)
    _clear[I](slot)
    swap(slot[].imp, imp)
    swap(slot[].leaf_pairs, pairs)
    slot[].text = text^
    slot[].learn = List[Float64]()
    slot[].has_test = False
    slot[].bias = 0.0
    slot[].best_iteration = 0
    slot[].stopped_early = False
    slot[].features = cols
    slot[].dim = 1
    slot[].classes = 0
    slot[].rate = slot[].od_rate
    slot[].ordered = False
    slot[].fitted = True


def _require_fitted(slot: _SlotPtr, before: String) raises:
    if not slot[].fitted:
        # audit deleted-doors-audit (table re-read G1 row 4): the deleted door's class, scikit-learn's NotFittedError
        # (old bindings/member_gbdt_boundary_door.mojo:881-886 "NotFittedError: this member is not fitted yet"); was
        # RuntimeError. Refusal path only
        raise Error("NotFittedError: mojolearn: " + before + " before fit(): this estimator is not fitted yet")


def _x(slot: _SlotPtr, call: _CallPtr) raises:
    _whole(call, "Gbdt")
    _dense(call[].x, MEMBER_F32, "X")
    if call[].x.cols != slot[].features:
        raise Error("mojolearn: model was fitted on " + String(slot[].features) + " features, got "
                    + String(call[].x.cols))


def _resident(slot: _SlotPtr, entry: EntryRef) raises -> Int:
    """The image's resident model of this state (prepared on the first
    predict, as `GradientBoosting._resident_handle`), or -1 on an image
    without one. After the first prepare: one acquire load (was one Int compare); an image without one asks
    its capability per call, as before. Concurrent first predicts of one state (the GIL released) prepare it
    once under the slot's own lock word (wave 5 audit A3b: each prepared one before, and one leaked)."""
    var flag = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=slot[].resident_ready)))
    if Atomic.load[ordering=Ordering.ACQUIRE](flag) != 0:
        return slot[].resident
    if not xg_resident(entry):
        return -1
    var lock = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=slot[].build_lock)))
    shared_slot_lock(lock)
    try:
        if Atomic.load[ordering=Ordering.ACQUIRE](flag) == 0:
            slot[].resident = xg_resident_prepare(entry, _text_address(slot), _text_bytes(slot))
            Atomic.store[ordering=Ordering.RELEASE](flag, Int64(1))
    finally:
        shared_slot_unlock(lock)
    return slot[].resident


def _apply(slot: _SlotPtr, call: _CallPtr, mode: Int, dst: Int) raises -> Int:
    """One predict in `mode` into `dst` (`_apply_from`); the rows of a model that starts from an estimator start at that
    estimator's scores (lane w1072). One compare a call for any other model."""
    if slot[].start == 0:
        return _apply_from(slot, call, mode, dst, 0)
    var scores = _start_scores(slot, call)
    var width = _apply_from(slot, call, mode, dst, scores.word)
    _ = scores.word  # read through its address above
    return width


def _apply_from(slot: _SlotPtr, call: _CallPtr, mode: Int, dst: Int, start: Int) raises -> Int:
    """One predict in `mode` into `dst`: the resident model (row-major X as
    it is), else the per-call parse of a column-major copy. A model fitted
    with cat_features reads the column-major copy with the fitted map's
    codes over its categorical columns (the door's `_fitted_x`), on either
    route. `start`: the rows' own starting scores, 0 none. The width per row written."""
    var entry = entry_ref_gil_free(call[].route.entry)
    var rows = call[].x.rows
    var handle = _resident(slot, entry)
    var coded = len(slot[].cat_map) > 0 and call[].x.data >= 0  # (a slot's rows hold their codes: `_handoff_op`)
    if handle < 0 and dst < 0:
        # (the capability word says no such thing of an image without a resident model: `_fold_caps`)
        raise Error("TypeError: this Gbdt member's image leaves no prediction in a slot")
    if handle >= 0 and not coded:
        return xg_resident_predict(entry, handle, call[].x.data, rows, dst, mode, True, start)
    var cm = _column_major(call[].x.data, rows, call[].x.cols)
    if coded:
        _category_apply(slot, Int(cm.unsafe_ptr()), rows, call[].cat_keys)
        if handle >= 0:
            var wrote = xg_resident_predict(entry, handle, Int(cm.unsafe_ptr()), rows, dst, mode, False, start)
            _ = len(cm)
            return wrote
    var width = _apply_text(slot, entry, mode, Int(cm.unsafe_ptr()), rows, dst, start)
    _ = len(cm)
    return width


def _apply_text(slot: _SlotPtr, entry: EntryRef, mode: Int, cm: Int, rows: Int, dst: Int, start: Int) raises -> Int:
    """The per-call parse of the model text over the column-major X at `cm`; the width per row written. `start`:
    `_apply_from`'s (the multi-dimensional predict takes it, a one-column model's raw scores included)."""
    var text = _text_address(slot)
    var nbytes = _text_bytes(slot)
    if mode == _PREDICT_RAW and slot[].dim == 1 and start == 0:
        var wrote = xg_predict(entry, text, nbytes, cm, rows, dst)
        if wrote != rows:
            raise Error("RuntimeError: mojolearn: predict wrote " + String(wrote) + " of " + String(rows) + " rows")
        return 1
    return xg_predict_multi(entry, text, nbytes, cm, rows, dst, mode, start)


def _binary_margins(slot: _SlotPtr, call: _CallPtr, probabilities: Bool, dst: Int) raises -> Int:
    """The margins the binary transform reads, one float32 a row into `dst` (host words, or a slot's word): the raw
    scores, or for an exponential-loss classifier's probabilities twice them, by the model's own link on the device or
    the host column (audit w1049a: a doubled copy of the model's text was made, kept and parsed on every such call).
    Its class codes read the raw score's sign. One compare a call for any other model."""
    if probabilities and _exponential(slot):
        return _captured(slot, call, _PREDICT_MULTI_RAW_TWICE, 0, 0, dst)
    return _apply(slot, call, _PREDICT_RAW, dst)


def _binary_slot(slot: _SlotPtr, call: _CallPtr, dst: Int) raises:
    """`_binary_out`'s probabilities into the hand-off slot the negative `dst` names (lane w1041): the raw margins stay on
    the device too, in a slot of this call's own, and the same transform reads them there; it refuses a margin that is
    not finite on the device itself (gbdt/binary_prediction.mojo, as `_staged`'s margins)."""
    var rows = call[].x.rows
    var margins = member_handoff_new(call[].route, rows, 1)
    try:
        var word = fold_x_word(margins.slot)
        var width = _binary_margins(slot, call, True, word)
        if width != 1:
            raise Error("RuntimeError: mojolearn: a binary GBDT model wrote width " + String(width))
        if xg_binary(entry_ref_gil_free(call[].route.entry), True, word, dst, rows) != 2 * rows:
            raise Error("RuntimeError: GBDT binary output returned an unexpected row count")
    finally:
        member_handoff_free(margins)


def _binary_out(slot: _SlotPtr, call: _CallPtr, probabilities: Bool, dst: Int) raises:
    """GradientBoostingClassifier's `_binary_output` into `dst` (int32 codes,
    rows, or float32 `[1 - p, p]`, rows x 2): the learner's raw margins (the
    route `_apply` takes), the adapter's finiteness refusal, then the image's
    XG_BINARY transform. X is checked by the caller."""
    var rows = call[].x.rows
    # The adapter's margins check before any write (wave 5 audit A3): a learner of more than one output column
    # was refused by the door's `ndim != 1` test in these words (zero rows included); `raw` below holds one
    # word per row, so the learner's rows x dim scores must never be written into it.
    if slot[].dim != 1:
        raise Error("Classifier margins must be finite scalar Float32 values")
    if rows == 0:
        return
    if dst < 0:
        _binary_slot(slot, call, dst)  # (codes were refused: `_member`)
        return
    var raw = List[Float32](length=rows, fill=0.0)
    var width = _binary_margins(slot, call, probabilities, Int(raw.unsafe_ptr()))
    if width != 1:
        raise Error("RuntimeError: mojolearn: a binary GBDT model wrote width " + String(width))
    if not trees_finite_f32(Int(raw.unsafe_ptr()), rows):
        raise Error("Classifier margins must be finite scalar Float32 values")
    var entry = entry_ref_gil_free(call[].route.entry)
    var wrote = xg_binary(entry, probabilities, Int(raw.unsafe_ptr()), dst, rows)
    _ = len(raw)
    if wrote != (2 * rows if probabilities else rows):
        raise Error("RuntimeError: GBDT binary output returned an unexpected row count")


def _sigmoid_pair(slot: _SlotPtr, call: _CallPtr, dst: Int) raises:
    """`GradientBoosting.predict_proba` of a binary loss into `dst` (float64
    rows x 2): the resident sigmoid pair, else the raw scores widened and
    the image's XG_SIGMOID_PAIR."""
    var rows = call[].x.rows
    var entry = entry_ref_gil_free(call[].route.entry)
    if _resident(slot, entry) >= 0:
        var width = _apply(slot, call, _PREDICT_SIGMOID_PAIR, dst)
        if width != 2:
            raise Error("RuntimeError: mojolearn: predict_proba wrote width " + String(width) + ", expected 2")
        return
    # The raw scores are rows x approx_dim words (the door's `gbdt_predict` output, widened whole): sized so a
    # state whose dimension is not 1 never writes past the buffer (wave 5 audit A3: it was rows words).
    var count = rows * slot[].dim
    var raw32 = List[Float32](length=max(count, 1), fill=0.0)
    _ = _apply(slot, call, _PREDICT_RAW, Int(raw32.unsafe_ptr()))
    var raw = List[Float64](length=max(count, 1), fill=0.0)
    _widen(Int(raw32.unsafe_ptr()), Int(raw.unsafe_ptr()), count)
    var wrote = xg_sigmoid_pair(entry, Int(raw.unsafe_ptr()), dst, rows)
    _ = len(raw)
    _ = len(raw32)
    if wrote != rows:
        raise Error("RuntimeError: mojolearn: gbdt_sigmoid_pair wrote " + String(wrote) + " of " + String(rows) + " rows")


def _narrow_codes(src: Int, dst: Int, rows: Int):
    """int64 class codes to the member's int32 codes, split over the host
    workers."""
    var tasks = host_predict_task_count_work(rows, rows)
    var chunk = host_predict_chunk(rows, tasks)
    var source = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=src)
    var target = _I32P(unsafe_from_address=dst)

    def task(unit: Int) {imm source, imm target, imm chunk, imm rows}:
        for i in range(unit * chunk, min((unit + 1) * chunk, rows)):  # native data loop (one host task's rows)
            target[unsafe_offset=i] = Int32(source[unsafe_offset=i])

    host_parallelize(task, tasks)


def _fast_codes(slot: _SlotPtr, call: _CallPtr, dst: Int) raises:
    """GradientBoostingClassifier's FAST class codes (`_binary_output` with
    numeric_mode_='fast', lane mf-img3):
    the resident direct-class kernel where the image holds the model, else
    the first-max argmax of the learner's `predict_proba`; int32 codes into
    `dst`."""
    var rows = call[].x.rows
    if rows == 0:
        return
    var wide = List[Int64](length=rows, fill=0)
    var entry = entry_ref_gil_free(call[].route.entry)
    if _resident(slot, entry) >= 0:
        var width = _apply(slot, call, _PREDICT_CLASSES_BINARY, Int(wide.unsafe_ptr()))
        if width != 1:
            raise Error("resident binary class prediction returned an invalid width")
    else:
        var proba = List[Float64](length=2 * rows, fill=0.0)
        _sigmoid_pair(slot, call, Int(proba.unsafe_ptr()))
        var tasks = host_predict_task_count_work(rows, 2 * rows)
        var chunk = host_predict_chunk(rows, tasks)
        var pp = Int(proba.unsafe_ptr())
        var wp = Int(wide.unsafe_ptr())

        def task(unit: Int) {imm pp, imm wp, imm chunk, imm rows}:
            var begin = unit * chunk
            var end = min(begin + chunk, rows)
            if end > begin:
                argmax_rows_f64(_F64P(unsafe_from_address=pp + begin * 16), end - begin, 2,
                    MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=wp + begin * 8))

        host_parallelize(task, tasks)
        _ = len(proba)
    _narrow_codes(Int(wide.unsafe_ptr()), dst, rows)
    _ = len(wide)


def _classifier_classes(slot: _SlotPtr) -> Int:
    """GradientBoostingClassifier's class count: 2 (Logloss), or the MultiClass fit's (lane w520-s4)."""
    return slot[].classes if slot[].classes > 2 else 2


def _multi_codes(slot: _SlotPtr, call: _CallPtr, dst: Int) raises:
    """The int32 class codes of a classifier of three classes or more: the class of each row's largest raw score, the
    first of equals (scikit-learn's argmax of the raw scores, the class of the largest probability; lane w1067: no
    softmax is taken for it), computed on the device after the predict (or the host column's twin) and written as the
    caller's int32 codes (lane w520-s4a: was a host argmax and narrowing over the downloaded rows)."""
    if call[].x.rows == 0:
        return
    var width = _captured(slot, call, _PREDICT_MULTI_CODES, 0, 0, dst)
    if width != 1:
        raise Error("RuntimeError: mojolearn: the class codes wrote width " + String(width))


def _class_codes(slot: _SlotPtr, call: _CallPtr, dst: Int) raises:
    """GradientBoostingClassifier's int32 class codes (`_binary_output(X,
    False)`): FAST (the route's tier word 0) the learner's class kernels,
    else the margins through the image's XG_BINARY transform; a MultiClass
    fit's (lane w520-s4) the argmax of its softmax, in either mode."""
    if _multi_output(slot[].config.loss):
        _multi_codes(slot, call, dst)
    elif call[].route.mode == 0:
        _fast_codes(slot, call, dst)
    else:
        _binary_out(slot, call, False, dst)


def _classify(slot: _SlotPtr, call: _CallPtr, probabilities: Bool) raises:
    """GradientBoostingClassifier's `predict` (int32 codes, rows x 1) and
    `predict_proba` (float32 rows x classes: the binary [1 - p, p], or a
    MultiClass fit's softmax, lane w520-s4)."""
    _require_fitted(slot, String("predict_proba()") if probabilities else String("predict()"))
    _x(slot, call)
    var classes = _classifier_classes(slot)
    if probabilities:
        _dense(call[].dst, MEMBER_F32, "the predict_proba output")
        if call[].dst.rows != call[].x.rows or call[].dst.cols != classes:
            raise Error("TypeError: a GradientBoostingClassifier member predict_proba writes rows x "
                        + String(classes) + " float32")
    else:
        _dense(call[].dst, MEMBER_I32, "the predict output (class codes)")
        if call[].dst.rows != call[].x.rows or call[].dst.cols != 1:
            raise Error("TypeError: a GradientBoostingClassifier member predict writes rows x 1 int32 codes")
    if probabilities:
        if _multi_output(slot[].config.loss):
            if call[].x.rows == 0:
                return
            # (lane w1067) the softmax over the model's one score column a class, none held at 0
            var width = _captured(slot, call, _PREDICT_MULTI_CLASS_SOFTMAX, 0, 0, call[].dst.data)
            if width != classes:
                raise Error("RuntimeError: mojolearn: predict_proba wrote width " + String(width) + ", expected "
                            + String(classes))
        else:
            _binary_out(slot, call, True, call[].dst.data)
    else:
        _class_codes(slot, call, call[].dst.data)


def _log_proba(slot: _SlotPtr, call: _CallPtr) raises:
    """GradientBoostingClassifier's `predict_log_proba` (GB_QUERY_LOG_PROBA): the fixed-order log (`identical_log`)
    of predict_proba's own float32 words, computed on the device after the predict (or the host column's twin):
    the softmax's for a MultiClass fit, the binary pair's otherwise (lane w520-s4a: was a host log over the
    downloaded rows)."""
    if slot[].kind != _KIND_CLASSIFIER:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(slot[].kind) + " member has no query " + String(GB_QUERY_LOG_PROBA))
    _require_fitted(slot, "predict_log_proba()")
    _x(slot, call)
    var classes = _classifier_classes(slot)
    _dense(call[].dst, MEMBER_F32, "the predict_log_proba output")
    if call[].dst.rows != call[].x.rows or call[].dst.cols != classes:
        raise Error("TypeError: a GradientBoostingClassifier member predict_log_proba writes rows x "
                    + String(classes) + " float32")
    if call[].x.rows == 0:
        return
    var multi = _multi_output(slot[].config.loss)
    var link = _PREDICT_MULTI_LOG_SOFTMAX if multi else _PREDICT_MULTI_LOG_PAIR
    if _exponential(slot):
        link = _PREDICT_MULTI_LOG_PAIR_TWICE
    var width = _captured(slot, call, link, 0, 0, call[].dst.data)
    if width != classes:
        raise Error("RuntimeError: mojolearn: predict_log_proba wrote width " + String(width) + ", expected "
                    + String(classes))


def _decision(slot: _SlotPtr, call: _CallPtr) raises:
    """GradientBoostingClassifier's `decision_function`: the learner's raw
    float32 margin, rows x 1 (one column: a binary decision); with three classes or more (lane w1067) the model's raw
    scores as they are, rows x classes, one column a class: scikit-learn's own numbers, nothing appended and nothing
    subtracted (the form that held the last class at 0 appended that 0 and took the starting scores' centre off every
    word of every row)."""
    if slot[].kind != _KIND_CLASSIFIER:
        member_unsupported(_name(slot[].kind), MEMBER_OP_DECISION)
    _require_fitted(slot, "decision_function()")
    _x(slot, call)
    _dense(call[].dst, MEMBER_F32, "the decision output")
    var multi = _multi_output(slot[].config.loss)
    var width_out = slot[].classes if multi else 1
    if call[].dst.rows != call[].x.rows or call[].dst.cols != width_out:
        raise Error("TypeError: a GradientBoostingClassifier member decision_function writes rows x "
                    + String(width_out) + " float32")
    var rows = call[].x.rows
    if rows == 0:
        return
    var width = _apply(slot, call, _PREDICT_RAW, call[].dst.data)
    if width != width_out:
        raise Error("RuntimeError: mojolearn: decision_function wrote width " + String(width) + ", expected "
                    + String(width_out))


# ---- STAGED (lanes w520-s4, w520-s4a): the scikit-learn classes' staged_predict / staged_predict_proba /
# staged_decision_function (GB_QUERY_STAGED*). ONE PASS over the trees: the image's per-call predict with the capture
# words (gbdt/estimator.mojo PREDICT_CAPTURE_SHIFT; gbdt/models/kernel/stage_capture.mojo) captures the cursor after
# every tree on the device (or the host column's walk), applies the link to all rows x stages at once and downloads
# once, row-major [row][stage][width], the C order of the answer's (rows, stages, width). Stage k holds the bits the
# predict of the first k trees gives (the same float32 adds in the same order). The answer has
# n_estimators_ stages, one per tree the fit grew (an early-stopped fit has fewer than n_estimators), as
# scikit-learn's. The binary classifier's probabilities and codes are the image's XG_BINARY over the
# rows x stages captured margins, as predict's; with three classes or more (lane w1067: one score column a class) the
# codes are the first largest captured raw score, as predict's `_multi_codes`, the probabilities the softmax of the
# captured scores and the decision the captured scores as they are (the device links). (Was: one predict of
# the first k trees for every k, n_estimators (n_estimators + 1) / 2 tree evaluations.)


def _staged_width(slot: _SlotPtr, which: Int) -> Int:
    """The columns one stage writes: 1 for staged_predict (a class code or a value), the class count for
    staged_predict_proba, 1 (two classes) or the class count (a MultiClass fit) for staged_decision_function."""
    if which == GB_QUERY_STAGED_PROBA:
        return _classifier_classes(slot)
    if which == GB_QUERY_STAGED_DECISION:
        return slot[].classes if _multi_output(slot[].config.loss) else 1
    return 1


def _resident_link(link: Int) -> Int:
    """The resident predict's mode of a per-call link word (gbdt/models/kernel/resident_link.mojo LINK_*: the first
    three words are the same; 4, the resident's binary class codes, is the per-call predict's exponential)."""
    if link == _PREDICT_MULTI_EXP:
        return 7
    if link == _PREDICT_MULTI_LOG_PINNED:
        return 19
    if link == _PREDICT_MULTI_LOG_SOFTMAX:
        return 8
    if link == _PREDICT_MULTI_CLASS_SOFTMAX:
        return 9
    if link == _PREDICT_MULTI_CODES:
        return 10
    if link == _PREDICT_MULTI_LOG_PAIR:
        return 11
    if link == _PREDICT_MULTI_RAW_TWICE:
        return 13
    if link == _PREDICT_MULTI_LOG_PAIR_TWICE:
        return 14
    if link >= _PREDICT_MULTI_CLASS_BINARY and link <= _PREDICT_MULTI_LOG_SIGMOID:
        return link + 3  # LINK_CLASS_BINARY 15, LINK_CLASS_PINNED 16, LINK_CLASS_OVA 17, LINK_LOG_SIGMOID 18
    return link


def _captured(slot: _SlotPtr, call: _CallPtr, link: Int, capture: Int, stages: Int, dst: Int) raises -> Int:
    """The per-call predict of the slot's model over the caller's X with the capture words: rows x stages x width
    float32 into `dst`; the width of one stage. A link of the whole model (`capture` 0) runs behind the image's
    resident predict where it has one (lane w833): the same launches and link kernel over the prepared model, X read
    as it is (host rows, or a slot's word); before, it parsed the model text and transposed X on the host per call."""
    comptime assert _PREDICT_MULTI_LAST < 16, "a predict link past four bits is read as another link and a capture"
    var entry = entry_ref_gil_free(call[].route.entry)
    if capture == 0 and _resident(slot, entry) >= 0:
        return _apply(slot, call, _resident_link(link), dst)
    if dst < 0:
        # (lane w1067: predict_proba of three classes or more comes here; `_apply`'s words) the per-call parse writes
        # host words only
        raise Error("TypeError: this Gbdt member's image leaves no prediction in a slot")
    if slot[].start == 0:
        return _captured_from(slot, call, link, capture, stages, dst, 0)
    var scores = _start_scores(slot, call)
    var width = _captured_from(slot, call, link, capture, stages, dst, scores.word)
    _ = scores.word  # read through its address above
    return width


def _captured_from(slot: _SlotPtr, call: _CallPtr, link: Int, capture: Int, stages: Int, dst: Int,
                   start: Int) raises -> Int:
    """`_captured` by the per-call parse of the model text; `start`: the rows' own starting scores, 0 none."""
    var entry = entry_ref_gil_free(call[].route.entry)
    var rows = call[].x.rows
    var cm = _column_major(call[].x.data, rows, call[].x.cols)  # (host rows: no slot reaches the staged queries, `_handoff_op`)
    if len(slot[].cat_map) > 0:
        _category_apply(slot, Int(cm.unsafe_ptr()), rows, call[].cat_keys)
    var kind = _CAPTURE_CLASS_STAGES if capture == _CAPTURE_STAGED and slot[].class_trees else capture
    var mode = link + (kind << 4) + (stages << 8)
    var width = xg_predict_multi(entry, _text_address(slot), _text_bytes(slot), Int(cm.unsafe_ptr()), rows, dst, mode,
                                 start)
    _ = len(cm)  # read through its address above
    return width


def _staged(slot: _SlotPtr, call: _CallPtr, which: Int) raises:
    """GB_QUERY_STAGED / _PROBA / _DECISION (the section note): int32 class codes (the classifier's staged_predict)
    or float32 rows x (n_estimators x width) into `call.dst`."""
    _require_fitted(slot, "staged_predict()")
    _x(slot, call)
    var rows = call[].x.rows
    var classifier = slot[].kind == _KIND_CLASSIFIER
    var multi = _multi_output(slot[].config.loss)
    var classes = _classifier_classes(slot)
    var codes = classifier and which == GB_QUERY_STAGED
    var width = _staged_width(slot, which)
    var stages = max(_sk_tree_count(slot), 1)  # n_estimators_: one stage per tree the fit grew, as scikit-learn's
    _dense(call[].dst, MEMBER_I32 if codes else MEMBER_F32, "the staged buffer")
    if call[].dst.rows != rows or call[].dst.cols != stages * width:
        raise Error("ValueError: the staged buffer holds rows x (n_estimators_ * " + String(width) + ") values")
    if rows == 0:
        return
    var dim = slot[].dim
    var count = rows * stages
    if not classifier:
        # the regressor's values: raw, or exp of raw for the Poisson loss, written straight into the answer
        var link = _PREDICT_MULTI_EXP if _log_link(slot[].config.loss) else _PREDICT_RAW
        _ = _captured(slot, call, link, _CAPTURE_STAGED, stages, call[].dst.data)
        return
    if multi:
        if which == GB_QUERY_STAGED_PROBA:
            var wrote = _captured(slot, call, _PREDICT_MULTI_CLASS_SOFTMAX, _CAPTURE_STAGED, stages, call[].dst.data)
            if wrote != classes:
                raise Error("RuntimeError: mojolearn: predict_proba wrote width " + String(wrote) + ", expected "
                            + String(classes))
            return
        if which == GB_QUERY_STAGED_DECISION:
            # (lane w1067) each stage's raw scores as the model holds them, one column a class
            _ = _captured(slot, call, _PREDICT_RAW, _CAPTURE_STAGED, stages, call[].dst.data)
            return
        _ = _captured(slot, call, _PREDICT_MULTI_CODES, _CAPTURE_STAGED, stages, call[].dst.data)
        return
    # the binary classifier: the captured margins, then predict's own transform of them
    if which == GB_QUERY_STAGED_DECISION:
        _ = _captured(slot, call, _PREDICT_RAW, _CAPTURE_STAGED, stages, call[].dst.data)
        return
    var margins = List[Float32](length=count, fill=0.0)
    var probabilities = which == GB_QUERY_STAGED_PROBA
    # (lane w1049) the exponential loss's staged probabilities read twice the staged margins (`_binary_margins`)
    var link = _PREDICT_MULTI_RAW_TWICE if probabilities and _exponential(slot) else _PREDICT_RAW
    _ = _captured(slot, call, link, _CAPTURE_STAGED, stages, Int(margins.unsafe_ptr()))
    # (xg_binary refuses a non-finite margin on the device itself: gbdt/binary_prediction.mojo)
    var entry = entry_ref_gil_free(call[].route.entry)
    var wrote = xg_binary(entry, probabilities, Int(margins.unsafe_ptr()), call[].dst.data, count)
    if wrote != (2 * count if probabilities else count):
        raise Error("RuntimeError: GBDT binary output returned an unexpected row count")
    _ = len(margins)


# ---- THE TREES AS DECISION TREES (lane w520-s4a): estimators_, apply and init_ of the GradientBoosting pair.


def _sk_trees_clear(slot: _SlotPtr):
    """Forget the parsed trees (a fit, an import or a free makes them stale)."""
    slot[].trees_ready = 0
    slot[].tree_offsets = List[Int32]()
    slot[].tree_colid = List[Int32]()
    slot[].tree_quesval = List[Float32]()
    slot[].tree_left = List[Int32]()
    slot[].tree_value = List[Float32]()
    slot[].tree_leaf_node = List[Int32]()
    slot[].tree_leaf_offsets = List[Int32]()
    slot[].tree_outputs = 0


def _sk_trees(slot: _SlotPtr) raises:
    """The model's trees in the TREE family's layout (gbdt/trees_gbdt_metadata.mojo `gbdt_decision_trees`), parsed
    once at the first estimators_ / apply / init_ read after a fit or import and kept: the leaves divided by the
    learning rate, as scikit-learn's trees hold them (0 for a fit at learning_rate 0)."""
    if slot[].trees_ready != 0:
        return
    var full = gbdt_string_at(_text_address(slot), _text_bytes(slot))
    var scale = Float32(1.0 / slot[].rate) if slot[].rate > 0.0 else Float32(0.0)
    var parsed = gbdt_decision_trees(full, scale)
    swap(slot[].tree_offsets, parsed.offsets)
    swap(slot[].tree_colid, parsed.colid)
    swap(slot[].tree_quesval, parsed.quesval)
    swap(slot[].tree_left, parsed.left)
    swap(slot[].tree_value, parsed.value)
    swap(slot[].tree_leaf_node, parsed.leaf_node)
    swap(slot[].tree_leaf_offsets, parsed.leaf_offsets)
    slot[].tree_outputs = parsed.dim
    slot[].trees_ready = 1


def _sk_columns(slot: _SlotPtr) -> Int:
    """K, the trees per stage of estimators_ and apply: the class count of a fit of three classes or more (each class's
    own tree, `class_trees`), else 1."""
    return slot[].classes if (slot[].kind == _KIND_CLASSIFIER and slot[].classes > 2) else 1


def _sk_tree_count(slot: _SlotPtr) raises -> Int:
    """The fitted model's stage count: its text's tree count (the header record), over the class count for a model of
    one tree per class per stage."""
    var trees = gbdt_text_tree_count(slot[].text)
    return trees // slot[].classes if slot[].class_trees else trees


def _apply_leaves(slot: _SlotPtr, call: _CallPtr) raises:
    """GB_QUERY_APPLY, scikit-learn's apply: each row's leaf node in every tree of estimators_, float64 rows x
    (n_estimators_ x K). The predict traversal itself gives it: the per-tree capture of the model text whose leaves
    hold their nodes (`gbdt_text_leaf_nodes`), widened to float64 by the device's apply link
    (gbdt/models/kernel/resident_link.mojo `apply_link_kernel`; the host column's twin), one download straight into
    the answer (lane w520-s4a: no host pass over the downloaded rows); one column per tree the fit grew, in the
    answer's (stage, class) order. Of GradientBoosting and OrderedRMSE, whose reference is CatBoost, it is
    calc_leaf_indexes: the same traversal, each leaf holding its place among its tree's leaves. Of the
    HistGradientBoosting pair, which has no such method in scikit-learn, leaf_nodes: the nodes, read by the derivative
    rule of its fit alone (gbdt/rules_stages.mojo; lane w1250; core/schema/gbdt.json `python_hidden`)."""
    var booster = slot[].kind == _KIND_BOOSTER or slot[].kind == _KIND_ORDERED  # (lane w1249: calc_leaf_indexes)
    var by_histogram = _sk_family(slot) == _SK_HGB
    if not booster and not by_histogram and _sk_family(slot) != _SK_GB:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _sk_name(slot) + " member has no query " + String(GB_QUERY_APPLY))
    _require_fitted(slot, "calc_leaf_indexes()" if booster else ("leaf_nodes()" if by_histogram else "apply()"))
    _x(slot, call)
    _sk_trees(slot)
    if booster and slot[].tree_outputs != 1:
        raise Error("NotImplementedError: mojolearn: calc_leaf_indexes reads a model of one output per row; this one has "
            + String(slot[].tree_outputs))
    var rows = call[].x.rows
    var trees = len(slot[].tree_offsets) - 1
    # every tree has its own column: the one tree of a stage, or (lane w707) each class's own, K a stage
    _dense(call[].dst, MEMBER_F64, "the apply output")
    if call[].dst.rows != rows or call[].dst.cols != trees:
        raise Error("ValueError: the apply output holds rows x (n_estimators_ * " + String(_sk_columns(slot))
            + ") values")
    if rows == 0 or trees == 0:
        return
    var dim = slot[].tree_outputs
    # CatBoost's calc_leaf_indexes numbers the LEAVES of a tree, 0 first, in the order get_leaf_values answers them (a symmetric
    # tree: the first split is the lowest bit); scikit-learn's apply the nodes. Once a call, over the model's leaves
    var marked: String
    if booster:
        var places = List[Int32](capacity=len(slot[].tree_leaf_node))
        for t in range(len(slot[].tree_leaf_offsets) - 1):  # driver-loop: over the model's trees
            for i in range(Int(slot[].tree_leaf_offsets[t + 1]) - Int(slot[].tree_leaf_offsets[t])):  # driver-loop: over its leaves
                places.append(Int32(i))
        marked = gbdt_text_leaf_nodes(gbdt_string_at(_text_address(slot), _text_bytes(slot)),
                                      places, slot[].tree_leaf_offsets, dim, slot[].class_trees)
    else:
        marked = gbdt_text_leaf_nodes(gbdt_string_at(_text_address(slot), _text_bytes(slot)),
                                      slot[].tree_leaf_node, slot[].tree_leaf_offsets, dim, slot[].class_trees)
    var entry = entry_ref_gil_free(call[].route.entry)
    var cm = _column_major(call[].x.data, rows, call[].x.cols)
    var mode = _PREDICT_MULTI_APPLY + (_CAPTURE_PER_TREE << 4) + (trees << 8)
    _ = xg_predict_multi(entry, Int(marked.unsafe_ptr()), marked.byte_length(), Int(cm.unsafe_ptr()), rows,
                         call[].dst.data, mode)
    _ = marked.byte_length()  # read through its address above
    _ = len(cm)


def _sk_tree_export(slot: _SlotPtr, call: _CallPtr, base: Int, block: Int) raises -> Bool:
    """estimators_' tree u (base GB_BLOCK_ESTIMATORS) or init_ (base GB_BLOCK_INIT): part j of block `base + u *
    GB_ESTIMATOR_STEP + j` (init_: u 0) into `call.dst`, the TREE family's state of a fitted DecisionTreeRegressor:
    j 0 its spec words [1 (the regressor's kind), `fm_saved_words`], j 1 its scalars [features, 1 tree, nodes, 1
    output, no classes, no metadata], j 2 its offsets [0, nodes], j 3 .. 6 its colid, quesval, left and node values.
    False for a block outside both lists. The slices are views of the parsed trees (valid until the next fit, import
    or free) or of the slot's per-read words."""
    var init = base == GB_BLOCK_INIT
    if init:
        if block < GB_BLOCK_INIT or block > GB_BLOCK_INIT + 6:
            return False
    elif block < GB_BLOCK_ESTIMATORS:
        return False
    if not slot[].fitted:
        raise Error("NotFittedError: mojolearn: " + _sk_name(slot) + " is not fitted yet")
    if _sk_family(slot) != _SK_GB:
        raise Error("AttributeError: '" + _sk_name(slot) + "' object has no attribute '"
            + (String("init_") if init else String("estimators_")) + "'")
    if init and slot[].start != 0:
        # (lane w1072) no one-leaf tree: whoever reads the attribute asks MEMBER_BLOCK_HELD first (core/nested_start.mojo)
        raise Error("AttributeError: '" + _sk_name(slot) + "' object's init_ is the fitted init estimator, not a tree")
    _sk_trees(slot)
    var trees = len(slot[].tree_offsets) - 1
    var k_cols = _sk_columns(slot)
    var u = (block - base) // GB_ESTIMATOR_STEP
    var part = (block - base) % GB_ESTIMATOR_STEP
    # estimators_' item u is the model's tree u: the one tree of stage u, or (lane w707; lane w1067: every fit of three
    # classes or more) class u % K's own tree of stage u // K, whose values are its class's column of the model
    if (not init and u >= trees) or part > 6:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Gbdt member has no fitted block " + String(block))
    # a one-leaf tree: init_ (the starting scores). (The last class's fixed zero tree is gone with the class held at 0)
    var constant = init
    var tree = u
    var column = u % k_cols
    var lo = 0
    var nodes = 1
    if not constant:
        lo = Int(slot[].tree_offsets[tree])
        nodes = Int(slot[].tree_offsets[tree + 1]) - lo
    if part == 0:
        var saved = fm_saved_words(1.0, False, False)
        var words = List[Float64](capacity=1 + len(saved))
        words.append(1.0)  # DecisionTreeRegressor's member kind (core/schema/tree.json)
        for k in range(len(saved)):  # small-loop(the saved form's NEW words, once per tree read)
            words.append(saved[k])
        slot[].est_words = words^
        call[].dst = MemberMatrix(Int(slot[].est_words.unsafe_ptr()), 1, len(slot[].est_words), MEMBER_F64)
    elif part == 1:
        # init_ of more than two classes predicts one starting score a class (lane w707b; it was one 0)
        slot[].est_scalars = [Float64(slot[].features), 1.0, Float64(nodes), Float64(k_cols if init else 1), 0.0, 0.0]
        call[].dst = MemberMatrix(Int(slot[].est_scalars.unsafe_ptr()), 1, 6, MEMBER_F64)
    elif part == 2:
        slot[].est_offsets = [Int32(0), Int32(nodes)]
        call[].dst = MemberMatrix(Int(slot[].est_offsets.unsafe_ptr()), 1, 2, MEMBER_I32)
    elif constant and (part == 3 or part == 5):
        if part == 3:
            slot[].est_colid = [Int32(0)]  # the leaf's unread column
        else:
            slot[].est_colid = [Int32(-1)]  # a leaf's left child
        call[].dst = MemberMatrix(Int(slot[].est_colid.unsafe_ptr()), 1, 1, MEMBER_I32)
    elif constant:
        # quesval 0 (unread for a leaf) or the leaf's value: the starting scores (init_)
        var outputs = k_cols if part == 6 else 1
        slot[].est_column = List[Float32](length=outputs, fill=Float32(0.0))
        if part == 6:
            # (lane w1067) the model's own starting scores, one a class: it stores them centred over the classes, as
            # scikit-learn's (gbdt/metrics/optimal_const_for_loss.mojo `class_starts_of_sums`), so nothing is taken off
            # them here; one output: the start itself
            for c in range(outputs):  # small-loop(the classes)
                slot[].est_column[c] = Float32(_sk_start(slot, c))
        call[].dst = MemberMatrix(Int(slot[].est_column.unsafe_ptr()), 1, outputs, MEMBER_F32)
    elif part == 3:
        call[].dst = MemberMatrix(Int(slot[].tree_colid.unsafe_ptr()) + 4 * lo, 1, nodes, MEMBER_I32)
    elif part == 4:
        call[].dst = MemberMatrix(Int(slot[].tree_quesval.unsafe_ptr()) + 4 * lo, 1, nodes, MEMBER_F32)
    elif part == 5:
        call[].dst = MemberMatrix(Int(slot[].tree_left.unsafe_ptr()) + 4 * lo, 1, nodes, MEMBER_I32)
    else:
        var dim = slot[].tree_outputs
        if dim == 1:
            call[].dst = MemberMatrix(Int(slot[].tree_value.unsafe_ptr()) + 4 * lo, nodes, 1, MEMBER_F32)
        else:
            # a class's own tree: its class's column of the model's values, copied (they are node-major, dim wide, the
            # other classes' columns 0: gbdt/methods/stage_tree_body.mojo `stage_class_leaves`)
            if column >= dim:
                raise Error("mojolearn: internal error (please report it): a Gbdt state of " + String(k_cols)
                    + " classes holds trees of " + String(dim) + " columns")
            var col = List[Float32](length=nodes, fill=0.0)
            for i in range(nodes):  # small-loop(the tree's nodes, once per read)
                col[i] = slot[].tree_value[(lo + i) * dim + column]
            slot[].est_column = col^
            call[].dst = MemberMatrix(Int(slot[].est_column.unsafe_ptr()), nodes, 1, MEMBER_F32)
    return True


def _sk_scores(slot: _SlotPtr, validation: Bool) raises:
    """train_score_ (`validation` False) or the HistGradientBoosting pair's validation_score_ in the reference's own
    numbers, float64 1 x stages into `call.dst` via the slot's words: the GradientBoosting pair's train_score_ is
    scikit-learn's factor * loss of the learner's loss curve (the deviance 2 * log loss for two classes, twice the curve
    for the absolute error, whose learner loss is the quantile one at 0.5, and the curve as it is for the squared error,
    whose learner curve is the mean squared error itself, the multinomial and the quantile losses), over the training
    rows, or with subsample < 1 over the rows each stage drew (gbdt/methods/stage_tree_body.mojo `stage_bag_losses`); the
    HistGradientBoosting pair's scores are the negative losses (half the mean squared error, the whole absolute error),
    which `_fit_body` keeps, as scikit-learn keeps them, only from fits that stop early (empty otherwise). One pass over the
    curve, once per read."""
    var family = _sk_family(slot)
    if family == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(slot[].kind) + " member has no scikit-learn scores")
    var curve = slot[].test.copy() if validation else slot[].learn.copy()
    var out = List[Float64]()
    if validation and not slot[].has_test:
        slot[].est_scores = out^
        return
    ref loss = slot[].config.loss
    var factor = 1.0
    if slot[].sk[_SK_W_HUBER] > 0.0 or slot[].sk[_SK_W_SCORING] != 0.0:
        # (lane w1049) the curve is the Huber loss itself, scikit-learn's factor 1; (lane w1068) or the negative of a
        # scorer's own values
        factor = 1.0
    elif loss == "MAE" or (family == _SK_GB and loss == "Logloss"):
        factor = 2.0
    elif family == _SK_HGB and loss == "RMSE":
        factor = 0.5
    for i in range(len(curve)):  # small-loop(the stages' losses, once per read)
        var v = identical_mul64(factor, curve[i])
        out.append(v if family == _SK_GB else -v)
    slot[].est_scores = out^


def _score(slot: _SlotPtr, call: _CallPtr) raises:
    """GradientBoostingClassifier's `score` without weights: the accuracy of
    the predicted codes against the caller's int32 codes, the library's one
    accuracy body (metricsfn/member_score.mojo). A weighted score is the
    caller's metric (no MEMBER_CAN_WEIGHTED_SCORE)."""
    var name = _name(slot[].kind)
    if slot[].kind == _KIND_REGRESSOR:
        _score_r2(slot, call)
        return
    if slot[].kind != _KIND_CLASSIFIER:
        member_unsupported(name, MEMBER_OP_SCORE)
    if call[].weights.rows > 0:
        raise Error("NotImplementedError: mojolearn: a weighted score of a " + name
                    + " member is not published; the caller predicts and runs its own weighted metric")
    _require_fitted(slot, "score()")
    _x(slot, call)
    _dense(call[].y, MEMBER_I32, "y (class codes)")
    var rows = call[].x.rows
    if call[].y.cols != 1 or call[].y.rows != rows:
        raise Error("mojolearn metrics: y_true has " + String(call[].y.rows * call[].y.cols) + " entries and "
                    + "y_pred has " + String(rows) + "; they must be the same length")
    if rows <= 0:
        raise Error("accuracy_score: n must be positive, got " + String(rows) + " (0 / 0 is refused by name)")
    var codes = List[Int32](length=rows, fill=0)
    _class_codes(slot, call, Int(codes.unsafe_ptr()))
    call[].value = seam_score_accuracy(call[].y.data, Int(codes.unsafe_ptr()), rows)
    _ = len(codes)  # read through its address above


#: (lane w520-s4a) the GradientBoosting pair's out-of-bag attributes (by name): oob_improvement_, oob_scores_ (float64
#: 1 x n_estimators_ each) and oob_score_ (one word), from the slot's curve (`_sk_oob`); absent without subsample < 1
comptime GB_BLOCK_OOB_IMPROVEMENT = MEMBER_BLOCK_FAMILY + 30
comptime GB_BLOCK_OOB_SCORES = MEMBER_BLOCK_FAMILY + 31
comptime GB_BLOCK_OOB_SCORE = MEMBER_BLOCK_FAMILY + 32
#: (lane w695) the out-of-bag curve whole (`slot.oob`: stages + 1 float64 words, the initial loss then each stage's), by
#: name only: exported for a model file's save and taken back by `_import`, so a saved and loaded fit with subsample < 1
#: answers oob_improvement_ / oob_scores_ / oob_score_ (the first verify run, local-units-r9: identity.gbdt-gb-*-oob
#: refused "(differs: -oob_improvement_, -oob_score_, -oob_scores_ ...)"). Not a public attribute
comptime GB_BLOCK_OOB_CURVE = MEMBER_BLOCK_FAMILY + 33


def _sk_start(slot: _SlotPtr, column: Int) -> Float64:
    """The starting score of one of the model's output columns (0 past them)."""
    if column == 0 or (len(slot[].bias_rest) == 0 and column < slot[].dim):
        return slot[].bias
    return slot[].bias_rest[column - 1] if column <= len(slot[].bias_rest) else 0.0


def _oob_starts(scores: List[Float32], rows: Int, dim: Int, mut staged: List[Float32], first: Int):
    """(lane w1072) Each row's own starting scores behind the stages' in the out-of-bag curve's block: `scores`, a plane
    of `rows` an output column, row by row at `first`; the rows split over the host workers. Of a fit with subsample < 1
    that starts from an estimator only."""
    var tasks = host_predict_task_count_work(rows, rows * dim)
    var chunk = host_predict_chunk(rows, tasks)
    var src = Pointer(to=scores)
    var dst = Pointer(to=staged)

    def task(unit: Int) {imm src, imm dst, imm rows, imm dim, imm first, imm chunk}:
        for r in range(unit * chunk, min((unit + 1) * chunk, rows)):  # native data loop (one host task's rows)
            for d in range(dim):  # small-loop(the output columns)
                dst[][first + r * dim + d] = src[][d * rows + r]

    host_parallelize(task, tasks)


def _sk_oob(slot: _SlotPtr, call: _CallPtr, y: Int, w: Int, scores: GbdtStartScores) raises:
    """The out-of-bag curve of a GradientBoosting fit with subsample < 1, once at its end: the staged raw predictions
    over the fit's own rows, then the curve, on the route's gbdt entry (gbdt/gb_oob_body.mojo: each stage's subsample
    regenerated from the fit's seed by the fit's own draw, the rows it left out scored in scikit-learn's units). An image
    with the resident model runs both there in one call, the scores never on the host and X read where the fit read it
    (XG_RESIDENT_OOB, audit w1072a: they came home and went up again); the host image over host words (`_captured_from`,
    XG_GB_OOB). Paid only by a fit that sets subsample < 1. `scores`: the rows' own starting scores of a fit that starts
    from an estimator (lane w1072), whose initial loss each row's own score gives; no block otherwise."""
    var entry = entry_ref_gil_free(call[].route.entry)
    var rows = call[].x.rows
    var stages = max(_sk_tree_count(slot), 1)
    var dim = slot[].dim
    var started = scores.word != 0
    var loss = slot[].config.loss
    var code = 0  # gbdt/gb_oob_body.mojo GB_OOB_SQUARED
    if loss == "MAE":
        code = 1
    elif loss == "Quantile":
        code = 2
    elif loss == "Logloss":
        code = 3
    elif loss == "MultiClass":
        code = 4
    elif loss == "Exponential":
        code = 5  # (lane w1049) GB_OOB_EXPONENTIAL
    var alpha = slot[].config.loss_alpha if slot[].config.loss_alpha >= 0.0 else 0.5
    if slot[].sk[_SK_W_HUBER] > 0.0:
        # (audit w1049a) GB_OOB_HUBER over the absolute-error config: each stage's threshold is taken again at the level
        code = 6
        alpha = slot[].sk[_SK_W_HUBER]
    var curve = List[Float64](length=stages + 1, fill=0.0)
    var handle = _resident(slot, entry)
    if handle >= 0:
        var asked: List[Int] = [rows, stages, 1 if slot[].class_trees else 0, slot[].config.random_state, code,
            Int(bitcast[DType.uint32](Float32(slot[].config.subsample))), Int(bitcast[DType.int64](alpha))]
        _ = xg_resident_oob(entry, handle, call[].x.data, y, w, scores.word, Int(curve.unsafe_ptr()), asked)
        slot[].oob = curve^
        return
    var staged = List[Float32](length=(rows * stages + (rows if started else 1)) * dim, fill=0.0)
    _ = _captured_from(slot, call, 0, _CAPTURE_STAGED, stages, Int(staged.unsafe_ptr()), scores.word)
    if started:
        _oob_starts(scores.host, rows, dim, staged, rows * stages * dim)  # (a host image's scores are host words)
    else:
        for d in range(dim):  # small-loop(the output columns): the initial prediction behind the stages'
            staged[rows * stages * dim + d] = Float32(_sk_start(slot, d))
    var words: List[Int] = [rows, stages, dim, slot[].config.random_state, code,
        Int(bitcast[DType.uint32](Float32(slot[].config.subsample))), Int(bitcast[DType.int64](alpha)),
        1 if started else 0]
    _ = xg_gb_oob(entry, Int(staged.unsafe_ptr()), y, w, Int(curve.unsafe_ptr()), words)
    slot[].oob = curve^
    _ = len(staged)  # read by the curve through its address


def _sk_oob_view(slot: _SlotPtr, call: _CallPtr, block: Int) raises:
    """oob_improvement_ / oob_scores_ / oob_score_ into `call.dst` (the slot's words; improvement[i] = the previous
    loss (the initial loss at i = 0, else oob_scores_[i - 1]) minus oob_scores_[i], scikit-learn's)."""
    if len(slot[].oob) < 2:
        var names: List[String] = ["oob_improvement_", "oob_scores_", "oob_score_"]
        raise Error("AttributeError: '" + _name(slot[].kind) + "' object has no attribute '"
            + names[block - GB_BLOCK_OOB_IMPROVEMENT] + "' (it is set by a fit with subsample < 1)")
    var stages = len(slot[].oob) - 1
    if block == GB_BLOCK_OOB_SCORE:
        call[].dst = MemberMatrix(Int(slot[].oob.unsafe_ptr()) + stages * 8, 1, 1, MEMBER_F64)
        return
    if block == GB_BLOCK_OOB_SCORES:
        call[].dst = MemberMatrix(Int(slot[].oob.unsafe_ptr()) + 8, 1, stages, MEMBER_F64)
        return
    var gains = List[Float64](capacity=stages)
    for i in range(stages):  # small-loop(the stages, once per read)
        gains.append(slot[].oob[i] - slot[].oob[i + 1])
    slot[].est_scores = gains^
    call[].dst = MemberMatrix(Int(slot[].est_scores.unsafe_ptr()), 1, stages, MEMBER_F64)


def _score_r2(slot: _SlotPtr, call: _CallPtr) raises:
    """GradientBoostingRegressor's `score` without weights: the library's one
    float64 R^2 body (metricsfn/member_score.mojo) over the raw float32
    predict, the number a search with scoring=None and the core's own score
    give. A weighted score is the caller's metric."""
    var name = _name(slot[].kind)
    if call[].weights.rows > 0:
        raise Error("NotImplementedError: mojolearn: a weighted score of a " + name
                    + " member is not published; the caller predicts and runs its own weighted metric")
    _require_fitted(slot, "score()")
    _x(slot, call)
    _dense(call[].y, MEMBER_F32, "y")
    var rows = call[].x.rows
    if call[].y.cols != 1 or call[].y.rows <= 0:
        raise Error("y must be nonempty one-dimensional targets")
    if not trees_finite_f32(call[].y.data, call[].y.rows):
        raise Error("y must be finite")
    if call[].y.rows != rows:
        raise Error("mojolearn metrics: y_true has " + String(call[].y.rows) + " entries and "
                    + "y_pred has " + String(rows) + "; they must be the same length")
    var prediction = List[Float32](length=max(rows * slot[].dim, 1), fill=0.0)
    var width: Int
    if _log_link(slot[].config.loss):
        # (lane w1049) score is R^2 of predict, the exponential of the raw score under the log link (it read the raw
        # score itself for 'poisson')
        width = _captured(slot, call, _PREDICT_MULTI_EXP, 0, 0, Int(prediction.unsafe_ptr()))
    else:
        width = _apply(slot, call, _PREDICT_RAW, Int(prediction.unsafe_ptr()))
    if width != 1:
        raise Error("RuntimeError: mojolearn: predict wrote width " + String(width) + ", expected 1")
    call[].value = seam_score_r2_weighted(call[].y.data, Int(prediction.unsafe_ptr()), rows, 1, 0)
    _ = len(prediction)  # read through its address above


def _proba_loss_refusal(loss: String) -> String:
    """`predict_proba`'s refusal of a loss with no probabilities (one text for the call and its sizing)."""
    return ("mojolearn: predict_proba is defined for Logloss, CrossEntropy, MultiClass and MultiClassOneVsAll; this "
        + "model was fitted with '" + loss + "'. Use predict() and apply the link yourself.")


def _query(slot: _SlotPtr, call: _CallPtr) raises:
    """THE QUERY METHODS (GB_QUERY_*; a C caller's named method, core/schema/gbdt.json): the two tree inspections'
    fitted check in the door's words (bindings/trees_public_gbdt_door.mojo `gbdt_tree_metadata_op`), their values the
    RESULT's export blocks; the scikit-learn classes' staged answers and apply. Once per call."""
    var which = call[].block
    var kind = slot[].kind
    var booster = kind == _KIND_BOOSTER or kind == _KIND_FEATURE_FREQ or kind == _KIND_ORDERED
    if (which == GB_QUERY_LEAF_COUNTS or which == GB_QUERY_LEAF_VALUES) and booster:
        # lane fix-csmoke (round 1: csmoke_b.p3gbdt_audit_logloss_tree_inspection; the audit deleted-doors-audit G1 row 4
        # changed `_require_fitted`'s class to NotFittedError and missed this sizing site): one refusal, one class
        _require_fitted(slot, "tree inspection")
        return
    if (which == GB_QUERY_STAGED or which == GB_QUERY_STAGED_PROBA or which == GB_QUERY_STAGED_DECISION) and (
            kind == _KIND_CLASSIFIER or (kind == _KIND_REGRESSOR and which == GB_QUERY_STAGED)):
        # the scikit-learn classes' staged_* (lane w520-s4)
        _staged(slot, call, which)
        return
    if which == GB_QUERY_APPLY and (kind == _KIND_CLASSIFIER or kind == _KIND_REGRESSOR):
        _apply_leaves(slot, call)  # the GradientBoosting pair's apply (lane w520-s4a)
        return
    if which == GB_QUERY_APPLY and (kind == _KIND_BOOSTER or kind == _KIND_ORDERED):
        _apply_leaves(slot, call)  # calc_leaf_indexes, CatBoost's name for it (lane w1249)
        return
    raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _sk_name(slot) + " member has no query " + String(which))


def _query_blocks(slot: _SlotPtr, block: Int) raises -> MemberMatrix:
    """THE QUERY BLOCKS' export (GB_BLOCK_*): the leaf counts / leaf values parsed from the model text by the door's
    body (core/trees_gbdt_metadata.mojo `gbdt_tree_metadata`, its refusals and words), or the boosting type code,
    into `x_query`. Once per export (the door parsed once per call too); a pass over the text and its leaves."""
    if block == GB_BLOCK_BOOSTING:
        slot[].x_query = List[UInt64](length=1, fill=bitcast[DType.uint64](Float64(1.0 if slot[].ordered else 0.0)))
        return MemberMatrix(Int(slot[].x_query.unsafe_ptr()), 1, 1, MEMBER_F64)
    var parsed = gbdt_tree_metadata(gbdt_string_at(_text_address(slot), _text_bytes(slot)))
    if block == GB_BLOCK_LEAF_COUNTS:
        var n = len(parsed.counts)
        slot[].x_query = List[UInt64](length=max(n, 1), fill=UInt64(0))
        for t in range(n):  # small-loop(the model's trees, once per export)
            slot[].x_query[t] = UInt64(parsed.counts[t])
        if slot[].class_trees:
            # trees per stage x stages (lane w707): the rows are n_trees_per_iteration_, the columns n_estimators_
            return MemberMatrix(Int(slot[].x_query.unsafe_ptr()), slot[].classes, n // slot[].classes, MEMBER_I64)
        return MemberMatrix(Int(slot[].x_query.unsafe_ptr()), 1, n, MEMBER_I64)
    var m = len(parsed.values)
    slot[].x_query = List[UInt64](length=max(m, 1), fill=UInt64(0))
    for v in range(m):  # small-loop(the model's leaf values, once per export: the door's copy)
        slot[].x_query[v] = bitcast[DType.uint64](parsed.values[v])
    return MemberMatrix(Int(slot[].x_query.unsafe_ptr()), 1, m, MEMBER_F64)


def _predict(slot: _SlotPtr, call: _CallPtr) raises:
    """`GradientBoosting.predict`: raw float32 scores, rows x approx_dim
    (the regressor's: rows x 1); the classifier's: `_classify`. MEMBER_FAMILY_QUERY: `_query` (a C caller's
    query method)."""
    if (call[].flags & MEMBER_FAMILY_QUERY) != 0:
        _query(slot, call)
        return
    if slot[].kind == _KIND_CLASSIFIER:
        _classify(slot, call, False)
        return
    _require_fitted(slot, "predict()")
    ref loss = slot[].config.loss
    # HistGradientBoostingRegressor(loss='poisson' or 'gamma') predicts exp of the raw score (lane w520-s4a); the
    # booster what its prediction_type names (lane w1057)
    var form = _FORM_RAW
    if slot[].kind == _KIND_REGRESSOR:
        form = _FORM_EXPONENT if _log_link(loss) else _FORM_RAW
    elif slot[].kind == _KIND_BOOSTER:
        form = _prediction_form(loss, call)
        if form == _FORM_PROBABILITY:
            _proba(slot, call)
            return
    _x(slot, call)
    _dense(call[].dst, MEMBER_F32, "the predict output")
    var cols = _form_columns(form, loss, slot[].dim, slot[].classes)
    if call[].dst.rows != call[].x.rows or call[].dst.cols != cols:
        raise Error("TypeError: a Gbdt member predict writes rows x " + String(cols) + " float32")
    var width: Int
    if form == _FORM_RAW:
        width = _apply(slot, call, _PREDICT_RAW, call[].dst.data)
    elif call[].x.rows == 0:
        return
    else:
        width = _captured(slot, call, _form_link(form, loss), 0, 0, call[].dst.data)
    if width != cols:
        raise Error("RuntimeError: mojolearn: predict wrote width " + String(width) + ", expected " + String(cols))


# ---- WHAT GradientBoosting's predict ANSWERS (lane w1057): CatBoost's `prediction_type`, the call's option word 0
# (core/schema/gbdt.json predict; 0: not given). Not given, it is the class code for a classification loss, the
# exponential of the raw score for Poisson and Tweedie, whose raw score is a logarithm, else the raw score. A meta-
# estimator, a search or an inspection function that calls predict gets the same answer as the caller of predict.
# Every form is one float32 matrix, the pair of a binary loss's 'Probability' excepted (float64, as predict_proba's);
# the links run on the device after the predict (gbdt/models/kernel/resident_link.mojo), or on the host column's twin.
comptime _FORM_RAW = 1
comptime _FORM_CLASS = 2
comptime _FORM_PROBABILITY = 3
comptime _FORM_LOG_PROBABILITY = 4
comptime _FORM_EXPONENT = 5


def _prediction_form(loss: String, call: _CallPtr) raises -> Int:
    """The form this call's predict answers; a form of the classes is refused for a loss that has none. Once per call and
    once per sizing."""
    var form = 0
    if (call[].flags & MEMBER_FIT_OPTIONS) != 0 and call[].params != 0 and call[].param_count >= 1:
        form = Int(_F64P(unsafe_from_address=call[].params)[unsafe_offset=0])
    var classes = _multi_output(loss) or _binary(loss)
    if form == 0:
        if classes:
            return _FORM_CLASS
        return _FORM_EXPONENT if loss == "Poisson" or loss == "Tweedie" else _FORM_RAW
    if not classes and form >= _FORM_CLASS and form <= _FORM_LOG_PROBABILITY:
        var word = String("Class") if form == _FORM_CLASS else (
            String("Probability") if form == _FORM_PROBABILITY else String("LogProbability"))
        raise Error("ValueError: mojolearn: prediction_type='" + word + "' needs a classification loss_function; this "
            + "model was fitted with '" + loss + "', which answers 'RawFormulaVal' and 'Exponent'")
    return form


def _form_columns(form: Int, loss: String, dim: Int, classes: Int) -> Int:
    """The columns a row of the form has."""
    if form == _FORM_CLASS:
        return 1
    if form == _FORM_PROBABILITY or form == _FORM_LOG_PROBABILITY:
        return 2 if _binary(loss) else classes
    return dim


def _form_link(form: Int, loss: String) -> Int:
    """The per-call predict's link word of a form that is not the raw score."""
    if form == _FORM_EXPONENT:
        return _PREDICT_MULTI_EXP
    if form == _FORM_CLASS:
        if _binary(loss):
            return _PREDICT_MULTI_CLASS_BINARY
        return _PREDICT_MULTI_CLASS_PINNED if loss == "MultiClass" else _PREDICT_MULTI_CLASS_OVA
    if _binary(loss):
        return _PREDICT_MULTI_LOG_PAIR
    return _PREDICT_MULTI_LOG_PINNED if loss == "MultiClass" else _PREDICT_MULTI_LOG_SIGMOID


def _widen(src: Int, dst: Int, count: Int):
    """float32 raw scores to float64, split over the host workers."""
    var tasks = host_predict_task_count_work(count, count)
    var chunk = host_predict_chunk(count, tasks)
    var source = _F32P(unsafe_from_address=src)
    var target = _F64P(unsafe_from_address=dst)

    def task(unit: Int) {imm source, imm target, imm chunk, imm count}:
        for i in range(unit * chunk, min((unit + 1) * chunk, count)):  # native data loop (one host task's rows)
            target[unsafe_offset=i] = Float64(source[unsafe_offset=i])

    host_parallelize(task, tasks)


def _proba(slot: _SlotPtr, call: _CallPtr) raises:
    """`GradientBoosting.predict_proba`: the same routes and dtypes (the
    classifier's: `_classify`; the regressor has none). A model made by from_text is the booster itself and runs it over its saved
    model, so its answers are GradientBoosting's own bits for the same model text (a MultiClass /
    MultiClassOneVsAll model included: before, it refused those through a flag no caller set)."""
    if (call[].flags & MEMBER_FAMILY_QUERY) != 0 and call[].block == GB_QUERY_LOG_PROBA:
        _log_proba(slot, call)  # predict_log_proba, the scikit-learn classifier's query (lane w520-s4)
        return
    if slot[].kind == _KIND_CLASSIFIER:
        _classify(slot, call, True)
        return
    if slot[].kind == _KIND_REGRESSOR:
        member_unsupported(_name(slot[].kind), MEMBER_OP_PREDICT_PROBA)
    # (audit lane AUDIT-P3-M-GBDT) OrderedRMSE and ExperimentalTwoLevelFeatureFreq inherit
    # GradientBoosting.predict_proba: their loss is RMSE, so they reach its refusal below in its words (before, a
    # generic unsupported-operation text no Python caller sees)
    ref loss = slot[].config.loss
    var rows = call[].x.rows
    if _multi_output(loss):
        _require_fitted(slot, "predict_proba()")
        _x(slot, call)
        _dense(call[].dst, MEMBER_F32, "the predict_proba output")
        if call[].dst.rows != rows or call[].dst.cols != slot[].classes:
            raise Error("TypeError: a Gbdt member predict_proba writes rows x " + String(slot[].classes) + " float32")
        var mode = _PREDICT_SIGMOID if loss == "MultiClassOneVsAll" else _PREDICT_SOFTMAX
        var width = _apply(slot, call, mode, call[].dst.data)
        if width != slot[].classes:
            raise Error("RuntimeError: mojolearn: predict_proba wrote width " + String(width) + ", expected "
                        + String(slot[].classes))
        return
    if not _binary(loss):
        raise Error(_proba_loss_refusal(loss))
    _require_fitted(slot, "predict_proba()")
    _x(slot, call)
    # (a hand-off slot, a negative address: the float64 pair rounded once to float32 words there, lane w1041; or, in a slot of
    # float64 words, as it is, lane w1184)
    _dense(call[].dst, MEMBER_F64 if call[].dst.data >= 0 else call[].dst.dtype, "the predict_proba output")
    if call[].dst.rows != rows or call[].dst.cols != 2:
        raise Error("TypeError: a Gbdt member predict_proba writes rows x 2 float64")
    _sigmoid_pair(slot, call, call[].dst.data)


def _walk_count(slot: _SlotPtr) -> Int:
    """The blocks of the walk by index: the six every state has, then one for each word of a scikit-learn class's fit
    that this fit set (they were read by name only: a HistGradientBoosting model loaded from its file, or either pair
    after set_params, answered do_early_stopping_ False and had no max_features_ or out-of-bag curve). A model that
    starts from an estimator (lane w1072) has that held state before them all: a load hands it over before the last
    block."""
    return (_BLOCKS + (1 if slot[].early_on else 0) + (1 if slot[].max_features > 0 else 0)
            + (1 if len(slot[].oob) > 1 else 0) + (1 if slot[].start != 0 else 0))


def _block_of(slot: _SlotPtr, place: Int) raises -> Int:
    if place < 0 or place >= _walk_count(slot):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: this Gbdt member has " + String(_walk_count(slot)) + " fitted blocks")
    var index = place
    if slot[].start != 0:
        if place == 0:
            return MEMBER_BLOCK_HELD
        index -= 1
    if index >= _BLOCKS:
        var at = index - _BLOCKS
        if slot[].early_on:
            if at == 0:
                return GB_BLOCK_EARLY
            at -= 1
        if slot[].max_features > 0:
            if at == 0:
                return GB_BLOCK_MAX_FEATURES
            at -= 1
        return GB_BLOCK_OOB_CURVE
    if index == 5:
        return MEMBER_BLOCK_FEATURE_IMPORTANCES
    if index == 4:
        return MEMBER_BLOCK_FAMILY + 3
    if index == 3:
        return MEMBER_BLOCK_FAMILY + 2
    return MEMBER_BLOCK_SCALARS if index == 2 else MEMBER_BLOCK_FAMILY + index


def _held_view(slot: _SlotPtr, call: _CallPtr):
    """The held estimator's handle as the held-states block (core/member_held_block.mojo): int64 1 x 1, the slot's own
    word; no rows for a model that starts from none."""
    var given = 1 if slot[].start != 0 else 0
    call[].dst = MemberMatrix(Int(Pointer(to=slot[].start)), given, given, MEMBER_I64)


def _export(slot: _SlotPtr, call: _CallPtr) raises:
    """A view of one fitted block (the slot owns the words; valid until the
    state's next fit, import or free)."""
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0 and call[].block == MEMBER_BLOCK_HELD:
        # (lane w1072) asked of any state (core/nested_start.mojo `nested_start_of`): the estimator it starts from, or none
        _held_view(slot, call)
        call[].out_cols = _walk_count(slot)
        return
    _require_fitted(slot, "export")
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        block = _block_of(slot, block)
    if block == MEMBER_BLOCK_HELD:
        _held_view(slot, call)
    elif block == MEMBER_BLOCK_FAMILY and (call[].flags & MEMBER_EXPORT_BYTES) != 0:
        # MEMBER_EXPORT_BYTES (wave 5 audit A3): the model text as the state keeps it, its UTF-8 bytes in place
        # (MEMBER_U8, 1 x byte count), for a PACK that copies them once into the public str. Before, the public
        # fit PACKs read the int32 block below: a second copy of the whole text, kept in the slot (`x_text`) for
        # the state's life.
        var text = _text_view(slot)
        call[].dst = MemberMatrix(text.data, 1 if text.cols > 0 else 0, text.cols, MEMBER_U8)
    elif block == MEMBER_BLOCK_FAMILY:
        _ = _text_words(slot, 0)
        call[].dst = MemberMatrix(Int(slot[].x_text.unsafe_ptr()), 1, len(slot[].x_text), MEMBER_I32)
    elif block == MEMBER_BLOCK_FAMILY + 1:
        call[].dst = MemberMatrix(Int(slot[].learn.unsafe_ptr()), 1, len(slot[].learn), MEMBER_F64)
    elif block == MEMBER_BLOCK_FAMILY + 2:
        # The category map (no rows for a model fitted without cat_features).
        var words = len(slot[].cat_map)
        call[].dst = MemberMatrix(Int(slot[].cat_map.unsafe_ptr()), 1 if words > 0 else 0, words, MEMBER_I64)
    elif block == MEMBER_BLOCK_FAMILY + 3:
        # The held-out loss curve (lane mf-left4): no rows for a fit without
        # an eval set (`test_loss_curve_` None), else one row of its values.
        call[].dst = MemberMatrix(Int(slot[].test.unsafe_ptr()), 1 if slot[].has_test else 0, len(slot[].test),
                                  MEMBER_F64)
    elif block == MEMBER_BLOCK_FEATURE_IMPORTANCES:
        # `feature_importances_` (lane mf-imp6): float32 1 x features; no
        # rows for an imported model saved without them.
        var n = len(slot[].imp)
        call[].dst = MemberMatrix(Int(slot[].imp.unsafe_ptr()), 1 if n > 0 else 0, n, MEMBER_F32)
    elif block == MEMBER_BLOCK_SCALARS:
        # (parity-main G09) n_classes None is -1 here, so the schema's none_negative answers Python's None
        # (origin/main python/mojolearn/_gbdt_host.py: "n_classes_ : int or None"); an import reads it back as 0
        var classes_word = Float64(slot[].classes) if slot[].classes > 0 else -1.0
        # the byte count is `_text_view`'s where the text goes with it (a save's walk by index; a model file's save has
        # read the text before: gbdt/archive_member_gbdt.mojo); an attribute read by name makes no text
        var nbytes = max(slot[].full_text.byte_length(), _text_bytes(slot))
        if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
            nbytes = _text_view(slot).cols
        slot[].x_scalars = [Float64(slot[].features), Float64(slot[].dim), classes_word, slot[].bias,
                            Float64(slot[].best_iteration), 1.0 if slot[].stopped_early else 0.0, slot[].rate,
                            Float64(nbytes), 1.0 if slot[].ordered else 0.0]
        call[].dst = MemberMatrix(Int(slot[].x_scalars.unsafe_ptr()), 1, _SCALARS, MEMBER_F64)
        if (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0 and _sk_family(slot) == _SK_GB and slot[].fitted:
            # (lane w520-s4a) a read by name (never a save's walk) carries word 9: estimators_' item count, trees x K
            slot[].x_scalars.append(Float64(_sk_tree_count(slot) * _sk_columns(slot)))
            call[].dst = MemberMatrix(Int(slot[].x_scalars.unsafe_ptr()), 1, _SCALARS + 1, MEMBER_F64)
    elif (block == GB_BLOCK_LEAF_COUNTS or block == GB_BLOCK_LEAF_VALUES or block == GB_BLOCK_BOOSTING) and (
            call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # THE QUERY BLOCKS (by name only: `_block_of` never yields them, so a save's walk is unchanged)
        call[].dst = _query_blocks(slot, block)
    elif block == GB_BLOCK_FIT_LOOP_MS and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # `fit_loop_` (lane lack-a), by name only: the door removes the attribute when the fit recorded no loop
        if len(slot[].fit_loop_ms) < 2:
            raise Error("AttributeError: '" + _name(slot[].kind) + "' object has no attribute 'fit_loop_'")
        call[].dst = MemberMatrix(Int(slot[].fit_loop_ms.unsafe_ptr()), 1, 2, MEMBER_F64)
    elif block == GB_BLOCK_MODEL_TEXT and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # `model_` (lane lack-a2), by name only: the text's bytes and one NUL in the int32 export's words (built once
        # per state on first ask, one word longer when the text fills its last word, so a zero byte always follows)
        var nbytes = _text_words(slot, 1)
        call[].dst = MemberMatrix(Int(slot[].x_text.unsafe_ptr()), 1, nbytes + 1, MEMBER_U8)
    elif block == GB_BLOCK_MODEL_SHA and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # `model_sha256()` (lane parity-classic), by name only: the old door's `host_tree_hash` digest, built at this
        # ask (one SHA-256 pass over the text, then the category map's int64 words when the model has one), the 64
        # hex digits as one NUL-ended value in the query words (valid until the state's next export)
        var hasher = Sha256()
        var text = _text_view(slot)
        hasher.update(text.data, text.cols)
        if len(slot[].cat_map) > 0:
            hasher.update(Int(slot[].cat_map.unsafe_ptr()), len(slot[].cat_map) * 8)
        var digest = hasher.hexdigest()
        var nhex = digest.byte_length()
        slot[].x_query = List[UInt64](length=nhex // 8 + 1, fill=0)
        var into_q = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(slot[].x_query.unsafe_ptr()))
        var from_q = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(digest.unsafe_ptr()))
        unsafe_memcpy(dest=into_q, src=from_q, count=nhex)
        _ = digest.byte_length()  # read through `from_q` above
        call[].dst = MemberMatrix(Int(slot[].x_query.unsafe_ptr()), 1, nhex + 1, MEMBER_U8)
    elif block == GB_BLOCK_MAX_FEATURES:
        # `max_features_` (lane w520-s4), by name, and in the walk when the fit resolved one:
        # the count the last fit resolved, in the query words
        if slot[].max_features < 1:
            raise Error("AttributeError: '" + _sk_name(slot) + "' object has no attribute 'max_features_'")
        slot[].x_query = List[UInt64](length=1, fill=bitcast[DType.uint64](Float64(slot[].max_features)))
        call[].dst = MemberMatrix(Int(slot[].x_query.unsafe_ptr()), 1, 1, MEMBER_F64)
    elif block >= GB_BLOCK_OOB_IMPROVEMENT and block <= GB_BLOCK_OOB_SCORE and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        _require_fitted(slot, "oob_scores_")
        _sk_oob_view(slot, call, block)  # (lane w520-s4a) the out-of-bag curve, by name only
    elif block == GB_BLOCK_OOB_CURVE:
        # (lane w695) the out-of-bag curve whole, by name, and in the walk when the fit kept one: what a model
        # file saves (gbdt/archive_member_gbdt.mojo `oob_curve`) so a loaded model answers the three out-of-bag attributes (`_import` takes it back)
        _require_fitted(slot, "oob_scores_")
        if len(slot[].oob) < 2:
            raise Error("AttributeError: '" + _name(slot[].kind) + "' object has no attribute 'oob_scores_' (it is "
                + "set by a fit with subsample < 1)")
        call[].dst = MemberMatrix(Int(slot[].oob.unsafe_ptr()), 1, len(slot[].oob), MEMBER_F64)
    elif (block == GB_BLOCK_TRAIN_SCORE or block == GB_BLOCK_VALIDATION_SCORE) and (
            call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # train_score_ / validation_score_ in the reference's numbers (lane w520-s4a, `_sk_scores`), by name only
        _require_fitted(slot, "train_score_")
        _sk_scores(slot, block == GB_BLOCK_VALIDATION_SCORE)
        var n = len(slot[].est_scores)
        call[].dst = MemberMatrix(Int(slot[].est_scores.unsafe_ptr()), 1 if n > 0 else 0, n, MEMBER_F64)
    elif block == GB_BLOCK_EARLY:
        # do_early_stopping_ (lane w520-s4a), by name, and in the walk when it is True: whether the last
        # fit stopped early on validation rows
        _require_fitted(slot, "do_early_stopping_")
        slot[].est_scores = [1.0 if slot[].early_on else 0.0]
        call[].dst = MemberMatrix(Int(slot[].est_scores.unsafe_ptr()), 1, 1, MEMBER_F64)
    elif block == GB_BLOCK_IS_CATEGORICAL and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # is_categorical_ (audit w1070a; it answered None for every fit), by name only: scikit-learn's mask of the
        # fit's categorical features, one word a feature, 1 for a categorical one; no rows (None) for a fit without
        # one. Read off the fitted category map at this ask (its columns are the fit's categorical features), so a
        # model loaded from its file answers too; one pass over the map's few header words
        _require_fitted(slot, "is_categorical_")
        var mask = List[Float64]()
        if len(slot[].cat_map) > 0:
            mask = List[Float64](length=slot[].features, fill=0.0)
            var map_block = CategoryKeyPtr(unsafe_from_address=Int(slot[].cat_map.unsafe_ptr()))
            for c in range(category_block_columns(map_block, len(slot[].cat_map), slot[].features)):  # small-loop(the map's columns)
                mask[category_block_feature(map_block, c)] = 1.0
        var n_mask = len(mask)
        slot[].est_scores = mask^
        call[].dst = MemberMatrix(Int(slot[].est_scores.unsafe_ptr()), 1 if n_mask > 0 else 0, n_mask, MEMBER_F64)
    elif (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0 and (_sk_tree_export(slot, call, GB_BLOCK_INIT, block)
            or _sk_tree_export(slot, call, GB_BLOCK_ESTIMATORS, block)):
        pass  # init_ / estimators_ (lane w520-s4a): the TREE family's blocks, `_sk_tree_export`
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Gbdt member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = _walk_count(slot)


def _import[I: GbdtMemberImage](slot: _SlotPtr, call: _CallPtr) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE builds the model text
    and marks the state fitted."""
    var block = call[].block
    if slot[].fitted:
        _clear[I](slot)
    var view = call[].x
    if block == MEMBER_BLOCK_FAMILY:
        _dense(view, MEMBER_I32, "a fitted block")
        slot[].x_text = List[Int32](length=max(view.rows * view.cols, 1), fill=0)
        unsafe_memcpy(dest=slot[].x_text.unsafe_ptr(), src=_I32P(unsafe_from_address=view.data),
                      count=view.rows * view.cols)
    elif block == MEMBER_BLOCK_FAMILY + 1:
        # the training loss curve; empty for a state that recorded none (an imported model text): its SAVE walk
        # exports it 1 x 0 (lane SFIX-RESTORE: the restore refused that as "not a dense host view")
        slot[].learn = List[Float64](length=view.rows * view.cols, fill=0.0)
        if view.rows * view.cols > 0:
            _dense(view, MEMBER_F64, "a fitted block")
            unsafe_memcpy(dest=slot[].learn.unsafe_ptr(), src=_F64P(unsafe_from_address=view.data),
                          count=view.rows * view.cols)
    elif block == MEMBER_BLOCK_FAMILY + 2:
        # The category map of a model fitted with cat_features (optional; before
        # the scalars block).
        var words = view.rows * view.cols
        slot[].cat_map = List[UInt64](length=words, fill=0)
        if words > 0:
            _dense(view, MEMBER_I64, "a fitted block")
            unsafe_memcpy(dest=slot[].cat_map.unsafe_ptr(),
                          src=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=view.data), count=words)
    elif block == MEMBER_BLOCK_FAMILY + 3:
        # The held-out loss curve (optional; lane mf-left4): rows 0 = None.
        slot[].has_test = view.rows > 0
        slot[].test = List[Float64](length=view.rows * view.cols, fill=0.0)
        if view.rows * view.cols > 0:
            _dense(view, MEMBER_F64, "a fitted block")
            unsafe_memcpy(dest=slot[].test.unsafe_ptr(), src=_F64P(unsafe_from_address=view.data),
                          count=view.rows * view.cols)
    elif block == MEMBER_BLOCK_FEATURE_IMPORTANCES:
        # `feature_importances_` (optional; lane mf-imp6): float32, or the
        # public float64 vector (an exact widening of float32, narrowed back
        # exactly).
        var n = view.rows * view.cols
        slot[].imp = List[Float32](length=n, fill=Float32(0.0))
        if n > 0:
            if view.dense_host(MEMBER_F64):
                var src = _F64P(unsafe_from_address=view.data)
                for c in range(n):  # small-loop(one word per input column: the import narrowing)
                    slot[].imp[c] = Float32(src[unsafe_offset=c])
            else:
                _dense(view, MEMBER_F32, "a fitted block")
                unsafe_memcpy(dest=slot[].imp.unsafe_ptr(), src=_F32P(unsafe_from_address=view.data), count=n)
    elif block == GB_BLOCK_MAX_FEATURES:
        # (lane w695) `max_features_` of the saved fit (a model file's `max_features`, gbdt/archive_member_gbdt.mojo):
        # one float64 word, the count the fit resolved; an import without it holds none (AttributeError, as before)
        _dense(view, MEMBER_F64, "a fitted block")
        if view.rows * view.cols != 1 or _F64P(unsafe_from_address=view.data)[unsafe_offset=0] < 1.0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Gbdt max_features_ block is one host float64 word, at least 1")
        slot[].max_features = Int(_F64P(unsafe_from_address=view.data)[unsafe_offset=0])
    elif block == MEMBER_BLOCK_HELD:
        # (lane w1072) the fitted estimator the exported model starts from: held by this state too
        _dense(view, MEMBER_I64, "a fitted block")
        if view.rows * view.cols != 1 or _sk_family(slot) != _SK_GB:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Gbdt held block is the one estimator a "
                        + "GradientBoostingClassifier or GradientBoostingRegressor starts from")
        var taken = seam_word(view.data, 1, 0)
        nested_start_hold(taken)
        nested_start_drop(slot[].start)  # (0: nothing; else one an unfinished import handed over)
        slot[].start = taken
    elif block == GB_BLOCK_EARLY:
        # `do_early_stopping_` of the exported fit: one float64 word, 0 or 1
        _dense(view, MEMBER_F64, "a fitted block")
        if view.rows * view.cols != 1:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Gbdt do_early_stopping_ block is one host float64 word")
        slot[].early_on = _F64P(unsafe_from_address=view.data)[unsafe_offset=0] != 0.0
    elif block == GB_BLOCK_OOB_CURVE:
        # (lane w695) the out-of-bag curve of the saved fit (a model file's `oob_curve`): stages + 1 float64 words
        _dense(view, MEMBER_F64, "a fitted block")
        var words = view.rows * view.cols
        if words < 2:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Gbdt out-of-bag curve block holds the initial loss and each stage's")
        slot[].oob = List[Float64](length=words, fill=0.0)
        unsafe_memcpy(dest=slot[].oob.unsafe_ptr(), src=_F64P(unsafe_from_address=view.data), count=words)
    elif block == MEMBER_BLOCK_SCALARS:
        _dense(view, MEMBER_F64, "a fitted block")
        if view.rows * view.cols != _SCALARS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Gbdt scalars block is [features, approx_dim, n_classes, bias, "
                        + "best_iteration, stopped_early, learning_rate, text bytes, boosting]")
        var s = _F64P(unsafe_from_address=view.data)
        slot[].x_scalars = List[Float64](length=_SCALARS, fill=0.0)
        for k in range(_SCALARS):  # small-loop(scalars)
            slot[].x_scalars[k] = s[unsafe_offset=k]
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Gbdt member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].x_scalars) != _SCALARS:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted Gbdt state needs its three blocks")
    var nbytes = Int(slot[].x_scalars[7])
    if nbytes < 1 or nbytes > len(slot[].x_text) * 4:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Gbdt model text block is shorter than its byte count")
    # (w463a) the text's UTF-8 proven once here, in the same one copy (a model file's reader proved it when it parsed
    # the text; that parse is now this import's, below)
    slot[].text = String(from_utf8=Span(unsafe_ptr=Pointer[UInt8, ImmUntrackedOrigin](
        unsafe_from_address=Int(slot[].x_text.unsafe_ptr())), length=nbytes))
    # The imported int32 words are dropped once the text is built (audit w7 R1-TREE): kept, they were a second
    # whole-model-text copy in the slot for the state's life. An int32 EXPORT of the text rebuilds them on
    # demand (`_export`, the empty-list test), as after a fit.
    slot[].x_text = List[Int32]()
    slot[].features = Int(slot[].x_scalars[0])
    slot[].dim = Int(slot[].x_scalars[1])
    slot[].classes = max(Int(slot[].x_scalars[2]), 0)  # -1 (an export's None) and 0 both mean None
    slot[].bias = slot[].x_scalars[3]
    slot[].best_iteration = Int(slot[].x_scalars[4])
    slot[].stopped_early = slot[].x_scalars[5] != 0.0
    slot[].rate = slot[].x_scalars[6]
    slot[].ordered = slot[].x_scalars[8] != 0.0
    if slot[].features < 1 or slot[].dim < 1:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted Gbdt state needs its features and model dimension")
    # SAFE INPUT (w463a, rule 6): the scalars' approx_dim and features against the model text's own, from ONE parse
    # here, the one body every import of a GBDT state passes (a raw C import, a model file's load, from_text). The
    # per-call predict writes rows x the text's dim into a buffer of rows x `dim` words, and the text reads its own
    # n_input columns of an X admitted at `features` columns: a state whose words disagree with its text wrote and
    # read past both. A model file's reader parsed the text for its dimension before; it no longer does
    # (gbdt/archive_member_gbdt.mojo `archive_load_gbdt`), so a load parses once, as before. Once per import.
    # A text without trees answers its bias in one column, which fits any dim >= 1.
    var parsed = host_archive_gbdt_text(slot[].text)
    var text_dim = parsed.metadata["dim"]
    slot[].bias_rest = parsed.bias_rest.copy()
    if len(slot[].bias_rest) != 0 and len(slot[].bias_rest) != slot[].dim - 1:
        raise Error("ValueError: mojolearn: a Gbdt state's model text holds " + String(len(slot[].bias_rest) + 1)
                    + " starting points for " + String(slot[].dim) + " model dimensions; the state is damaged")
    var text_input = parsed.metadata["n_input_features"]
    if parsed.metadata["n_trees"] > 0 and text_dim != slot[].dim:
        raise Error("ValueError: mojolearn: a Gbdt state's approx_dim " + String(slot[].dim)
                    + " disagrees with its model text's " + String(text_dim) + "; the state is damaged")
    if text_input > slot[].features:
        raise Error("ValueError: mojolearn: a Gbdt state's model text reads " + String(text_input)
                    + " input features and the state says " + String(slot[].features) + "; the state is damaged")
    if len(slot[].imp) != 0 and len(slot[].imp) != slot[].features:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Gbdt feature importances block holds " + String(len(slot[].imp))
                    + " values for " + String(slot[].features) + " features")
    if slot[].kind == _KIND_CLASSIFIER:
        # (lane w520-s4; lane w1067) a scikit-learn classifier of more than two classes is a model of one score column
        # a class and one tree per class per stage; of two, a Logloss model of one column: its working config takes the
        # loss its saved scalars say
        slot[].config = slot[].base_config.copy()
        if slot[].classes > 2:
            if slot[].dim == slot[].classes - 1:
                # AN OLDER FILE: before 0.9.2 such a state held the last class at 0 (one column fewer than its
                # classes; a GradientBoostingClassifier's trees could be shared by the classes). Its scores are not
                # scikit-learn's and this version's links read one column a class: refused in words, never read
                raise Error("ValueError: mojolearn: this " + _sk_name(slot) + " state of " + String(slot[].classes)
                            + " classes was saved by an earlier version of Mojolearn, whose scores held the last "
                            + "class at 0 (" + String(slot[].dim) + " score columns); this version holds one score "
                            + "column a class, scikit-learn's own raw scores. Fit the classifier again and save it")
            if slot[].dim != slot[].classes:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _sk_name(slot) + " state of "
                            + String(slot[].classes) + " classes has " + String(slot[].dim) + " model dimensions")
            slot[].config.loss = String("MultiClass")
            slot[].class_trees = True
            # (lane w707) one tree per class per stage
            if parsed.metadata["n_trees"] % slot[].classes != 0:
                raise Error("ValueError: mojolearn: a Gbdt state of " + String(slot[].classes) + " classes holds "
                    + String(parsed.metadata["n_trees"]) + " trees, not one per class per stage; the state is "
                    + "damaged")
        elif slot[].dim != 1:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a GradientBoostingClassifier state of two classes has one model dimension")
        else:
            slot[].classes = 2
    elif slot[].kind != _KIND_BOOSTER and slot[].dim != 1:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(slot[].kind) + " state has one model dimension")
    # A CTR model without its category map (a file saved without one) is imported as GradientBoosting's own
    # predict serves it: its columns read as numbers (wave 4f; the import refused it before).
    if len(slot[].cat_map) > 0:
        _ = category_block_columns(CategoryKeyPtr(unsafe_from_address=Int(slot[].cat_map.unsafe_ptr())),
                                   len(slot[].cat_map), slot[].features)
    slot[].fitted = True


def _capabilities(kind: Int, loss: String) -> Int:
    """No `MEMBER_CAN_TEST_ROWS`: the fit tests y here and X only for
    nan_mode='Forbidden' (NaN; infinities reach the kernel), and predict
    does not test X (the classifier tests its margins, not X). No
    MEMBER_BORROWS_FIT: the state owns its text (the classifier's float32
    targets are freed when its fit returns). MEMBER_CAN_NOTICES (audit
    w1068a): the scikit-learn kinds, whose fit may stop by a scorer: its
    metric's warnings; the other kinds' fits raise none."""
    # MEMBER_GIL_FREE (THE GIL RULE): every operation of both kinds is traced
    # (fx-gil-RESULT.md, "gbdt"): the route entry is marked `entry_ref_gil_free`
    # at every operation, the image's operations never touch the GIL, and the
    # store (SharedSlot) and the resident registry have their own lock words.
    # The adapter kinds (0, 2) reach nothing the booster's trace did not:
    # the same entry operations (XG_FIT, XG_CAPS, XG_MODEL_DIM, the predicts
    # and the resident prepare / predict) plus XG_BINARY, an operation of the
    # same traced entry (`gbdt_entry_dispatch` runs it bare under the bit;
    # `gbdt_binary_native` touches no CPython; its device context is
    # `process_ctx`, own lock, as XG_SIGMOID_PAIR's), the same store and the
    # same resident registry; their own work is host loops over plain words.
    # MEMBER_CAN_IMPORTANCES (lane mf-imp6): every fitting kind computes
    # `feature_importances_` at FIT (MEMBER_BLOCK_FEATURE_IMPORTANCES), so RFE
    # reads it (x_prep/prep_select_run.mojo `rfe_member_source`). A model loaded or made by from_text
    # exports what its file carried.
    # MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE (lane vdf-scope-trees2b): the
    # three fitting kinds 0..2 on a route whose resident predict reads THE
    # FOLD X WORD (`_route_slot_x`); `_fold_op`. Answered by `_member` (the
    # route is the call's), never here.
    var mask = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT
                | MEMBER_CAN_SAMPLE_WEIGHT | MEMBER_GIL_FREE | MEMBER_CAN_IMPORTANCES)
    if kind == _KIND_CLASSIFIER:
        return (mask | MEMBER_CAN_PREDICT_PROBA | MEMBER_CAN_DECISION | MEMBER_CAN_SCORE | MEMBER_CAN_CLASSIFIER
                | MEMBER_CAN_NOTICES)
    if kind == _KIND_REGRESSOR:
        # lane w3f3-c: its own score (`_score_r2`, the adapter's float32 R^2)
        return mask | MEMBER_CAN_SCORE | MEMBER_CAN_NOTICES
    if kind == _KIND_FEATURE_FREQ or kind == _KIND_ORDERED:
        return mask
    if _multi_output(loss) or _binary(loss):
        mask |= MEMBER_CAN_PREDICT_PROBA
    return mask


def _fold_caps(kind: Int, call: _CallPtr) -> Int:
    """MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE for a fold kind on a route
    whose image reads the fold word (the fold route, `_fold_op`), else 0."""
    if _fold_kind(kind) and _route_slot_x(call):
        # THE DEVICE HAND-OFF (lane w29-device-io): the same kinds read a hand-off X (`_handoff_op`)
        # and leave a prediction in a hand-off dst (lane w1041, `_member`)
        return (MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE | MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_X_PREDICT
                | MEMBER_DEVICE_DST_PREDICT) | MEMBER_DEVICE_Y_FIT | MEMBER_DEVICE_W_FIT  # (lanes w1090d, w1132b: y and the
        # sample weights beside X)
    if (kind == _KIND_FEATURE_FREQ or kind == _KIND_ORDERED) and _route_slot_x(call):
        # (lane w833) they predict as every other, and (lane w1179) fit rows, targets and weights where they lie
        return (MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_DST_PREDICT | MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_Y_FIT
                | MEMBER_DEVICE_W_FIT)
    if not _fold_kind(kind) and _route_slot_x(call):
        return MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_DST_PREDICT
    return 0


def _loss_of_words(call: _CallPtr) raises -> String:
    if not call[].params or call[].param_count < 2:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Gbdt member answers without a state from its parameter words")
    var words = _F64P(unsafe_from_address=call[].params)
    var n = Int(words[unsafe_offset=1])
    if n < 0 or 2 + n > call[].param_count:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Gbdt member's parameter words end early")
    var out = String(capacity_bytes=n)
    for k in range(n):  # small-loop(loss name bytes)
        out += chr(Int(words[unsafe_offset=2 + k]))
    return out^


def _member[I: GbdtMemberImage](operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        call[].reads = MEMBER_READS_Y_COLUMNS
        if call[].state == 0:
            if call[].params and call[].param_count >= 2:
                var new_kind = _kind_word(_F64P(unsafe_from_address=call[].params)[unsafe_offset=0])
                return _capabilities(new_kind, _loss_of_words(call)) | _fold_caps(new_kind, call)
            # The family's union: the booster's widest kind and the classifier.
            return (_capabilities(_KIND_BOOSTER, String("MultiClass")) | _capabilities(_KIND_CLASSIFIER, String("Logloss"))
                    | _fold_caps(_KIND_BOOSTER, call))
        var asked = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
        # (a GradientBoostingClassifier's codes are read off its raw scores: `_multi_codes`, gbdt/models/binary_link_body
        # .mojo `binary_code`; a `fast` library's two classes off their probabilities, `_fast_codes`)
        var scored = asked[].kind == _KIND_CLASSIFIER and (call[].route.mode != 0 or _multi_output(asked[].config.loss))
        return (_capabilities(asked[].kind, asked[].config.loss) | _fold_caps(asked[].kind, call)
                | (MEMBER_CODES_OF_DECISION if scored else 0)
                # (lane w1085) categorical_features='from_dtype' alone reads a table's column kinds (`_sk_dtype_columns`)
                | (MEMBER_X_KINDS if _sk_sets_form(asked) == _SK_CAT_DTYPE else 0))
    if operation == MEMBER_OP_NEW:
        if not call[].params:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Gbdt member needs its parameter words")
        var words = _F64P(unsafe_from_address=call[].params)
        call[].state = _mint(words, call[].param_count)
        if Int(words[unsafe_offset=0]) == _KIND_TEXT_MODEL:
            # THE SAVED MODEL of GradientBoosting.from_text: imported through `_import` (one body); a refused model
            # frees the new state, so no live state is left behind
            var model = _text_model_span(words, call[].param_count)
            if model[1] > 0:
                try:
                    _text_model_import[I](call, words, model[0], model[1])
                except error:
                    var made = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
                    _clear[I](made)
                    _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
                    call[].state = 0
                    raise error^
        return 0
    if operation == MEMBER_OP_FREE:
        var held = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
        _clear[I](held)
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        # With a fitted state the state answers; without one the loss word:
        # a one-dimensional loss predicts one column, a binary proba two; the
        # width of a multi-class model is chosen by the fit (refused).
        var loss: String
        var kind: Int
        var dim = 0
        var classes = 0
        if call[].state != 0:
            var known = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
            loss = known[].config.loss
            kind = known[].kind
            if known[].fitted:
                dim = known[].dim
                classes = known[].classes
        else:
            loss = _loss_of_words(call)
            kind = _kind_word(_F64P(unsafe_from_address=call[].params)[unsafe_offset=0])
        if kind == _KIND_BOOSTER and (call[].flags & ~MEMBER_FIT_OPTIONS) == MEMBER_OP_PREDICT:
            # (lane w1057) predict's answer, sized by what it answers (`_prediction_form`): a call with a
            # prediction_type is asked with its option word (core/member_host_door.mojo `member_host_call_result`,
            # which takes the answer that gives its rows)
            var keyworded = (call[].flags & MEMBER_FIT_OPTIONS) != 0
            var form = _prediction_form(loss, call)
            if dim == 0:
                if _multi_output(loss) and form != _FORM_CLASS:
                    raise Error("mojolearn: a GradientBoosting with loss_function='" + loss + "' has its output width "
                        + "chosen by its fit: call fit first")
                dim = 1
            call[].out_cols = _form_columns(form, loss, dim, classes)
            call[].out_dtype = MEMBER_F64 if form == _FORM_PROBABILITY and _binary(loss) else MEMBER_F32
            call[].classes = classes
            if keyworded:
                call[].dst.rows = call[].x.rows
            return 0
        var proba_ask = call[].flags == MEMBER_OP_PREDICT_PROBA
        if proba_ask and (kind == _KIND_FEATURE_FREQ or kind == _KIND_ORDERED):
            # lane fix-trees-meta (smoke 2afcec3334: their predict_proba refused in other words, "a OrderedRMSE member
            # has no predict_proba"): they inherit GradientBoosting.predict_proba, whose RMSE fit is refused in
            # `_proba`'s words; the sizing refuses in the same words before any buffer is made
            raise Error(_proba_loss_refusal(loss))
        # the scikit-learn classes' staged_* and apply (lanes w520-s4, w520-s4a), sized from the fitted state: rows X's,
        # one stage per tree the fit grew (n_estimators_, reported in `value` as the answer's stages: an early-stopped
        # fit has fewer than n_estimators, as scikit-learn's), `_staged_width` columns a stage (apply: K float64 node
        # numbers). The query test and the kind test are separate expressions (a kind code is never written beside
        # the flags word)
        var asks_query = (call[].flags & MEMBER_FAMILY_QUERY) != 0
        var sk_kind = kind == _KIND_CLASSIFIER or kind == _KIND_REGRESSOR
        var asked_block = call[].block
        var staged_query = (asked_block == GB_QUERY_STAGED or asked_block == GB_QUERY_STAGED_PROBA
                            or asked_block == GB_QUERY_STAGED_DECISION or asked_block == GB_QUERY_APPLY)
        if asks_query and asked_block == GB_QUERY_APPLY and (kind == _KIND_BOOSTER or kind == _KIND_ORDERED):
            # (lane w1249) calc_leaf_indexes: one column a tree of the fitted model
            if call[].state == 0:
                raise Error("NotFittedError: mojolearn: calc_leaf_indexes() before fit(): this estimator is not fitted yet")
            var held = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
            _require_fitted(held, "calc_leaf_indexes()")
            var grown = _sk_tree_count(held)
            call[].dst.rows = call[].x.rows
            call[].value = Float64(max(grown, 1))
            call[].out_cols = grown
            call[].out_dtype = MEMBER_F64
            call[].classes = classes
            return 0
        if asks_query and sk_kind and staged_query:
            if call[].state == 0:
                raise Error("NotFittedError: mojolearn: staged_predict() before fit(): this estimator is not fitted yet")
            var asked = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
            _require_fitted(asked, "staged_predict()")
            var trees = _sk_tree_count(asked)
            call[].dst.rows = call[].x.rows
            call[].value = Float64(max(trees, 1))
            if asked_block == GB_QUERY_APPLY:
                call[].out_cols = trees * _sk_columns(asked)
                call[].out_dtype = MEMBER_F64
            else:
                call[].out_cols = trees * _staged_width(asked, asked_block)
                var codes_out = kind == _KIND_CLASSIFIER and asked_block == GB_QUERY_STAGED
                call[].out_dtype = MEMBER_I32 if codes_out else MEMBER_F32
            call[].classes = classes
            return 0
        if kind == _KIND_CLASSIFIER:
            # One model dimension and two classes (Logloss), or a MultiClass fit's classes (lane w520-s4: the
            # fitted state's; before a fit the caller's class count, two when it gives none).
            var k = classes if classes >= 2 else (call[].classes if call[].classes >= 2 else 2)
            if call[].flags == MEMBER_OP_PREDICT:
                call[].out_cols = 1
                call[].out_dtype = MEMBER_I32
            elif call[].flags == MEMBER_OP_PREDICT_PROBA:
                call[].out_cols = k
                call[].out_dtype = MEMBER_F32
            elif call[].flags == MEMBER_OP_DECISION:
                call[].out_cols = 1 if k == 2 else k
                call[].out_dtype = MEMBER_F32
            else:
                member_unsupported(_name(kind), call[].flags)
            call[].classes = k
            return 0
        if kind == _KIND_REGRESSOR or kind == _KIND_FEATURE_FREQ or kind == _KIND_ORDERED:
            if call[].flags != MEMBER_OP_PREDICT:
                member_unsupported(_name(kind), call[].flags)
            call[].out_cols = 1
            call[].out_dtype = MEMBER_F32
            call[].classes = 0
            return 0
        if dim == 0:
            if _multi_output(loss):
                raise Error("mojolearn: a GradientBoosting with loss_function='" + loss + "' has its output width chosen by its fit: call fit first")
            dim = 1
        if call[].flags == MEMBER_OP_PREDICT_PROBA:
            if _binary(loss):
                call[].out_cols = 2
                call[].out_dtype = MEMBER_F64
                member_second_there(call)  # (lane w1184: the pair is left unrounded in a slot of float64 words)
            elif _multi_output(loss):
                call[].out_cols = classes
                call[].out_dtype = MEMBER_F32
            else:
                member_unsupported(_ESTIMATOR, MEMBER_OP_PREDICT_PROBA)
        else:
            member_unsupported(_ESTIMATOR, call[].flags)
        call[].classes = classes
        return 0
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
    # THE TABLE X (lane old-python-core r2 F8): its categorical columns' keys, once per call (`_table_keys`); one
    # compare for every other caller. `table_keys` holds a gathered block past the operation below.
    var table_keys = List[UInt64]()
    var eval_table_keys = List[UInt64]()
    # (audit w1070a: lane w1070 resolved HistGradientBoosting's categorical columns here, two compares and a try /
    # finally for every call of every operation; they are resolved where a fit starts, `_fit`, and by `_table_keys`
    # for a table's keys. This is the entry as it was)
    if (call[].x_text.rows > 0 or call[].eval_x_text.rows > 0) and (operation == MEMBER_OP_FIT
            or operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_PREDICT_PROBA
            or operation == MEMBER_OP_DECISION or operation == MEMBER_OP_SCORE):
        if call[].row_index.rows > 0:
            raise Error("mojolearn: internal error (please report it): a Gbdt member takes a table X's keys without a row index")
        _table_keys(slot, call, operation, table_keys, eval_table_keys)
    # THE DEVICE HAND-OFF's dst (lane w1041; core/member_handed_dst.mojo): every prediction of an image that answers the
    # bit runs its resident model, whose one download stores into the slot (gbdt/resident_model.mojo `_predict_device`,
    # gbdt/binary_prediction.mojo). One compare for any other call
    var handed = MemberHandedDst(call, operation)
    if handed.given:
        handed.refuse(_name(slot[].kind), slot[].kind == _KIND_CLASSIFIER and operation == MEMBER_OP_PREDICT,
                      (call[].flags & MEMBER_FAMILY_QUERY) != 0)
        handed.open_slot(call, operation == MEMBER_OP_PREDICT_PROBA and slot[].kind != _KIND_CLASSIFIER
                         and _binary(slot[].config.loss))
    try:
        _operate[I](slot, call, operation)
    finally:
        handed.close(call)
    _ = len(table_keys)  # `call.cat_keys` read the gathered block through the operation above
    _ = len(eval_table_keys)  # `call.eval_cat_keys` likewise
    return 0


def _operate[I: GbdtMemberImage](slot: _SlotPtr, call: _CallPtr, operation: Int) raises:
    """The operations of a live state, once `_member` has set the call's views."""
    if member_is_handoff(call[].x) and (operation == MEMBER_OP_FIT or operation == MEMBER_OP_PREDICT
            or operation == MEMBER_OP_PREDICT_PROBA or operation == MEMBER_OP_DECISION
            or operation == MEMBER_OP_SCORE):
        _handoff_op[I](slot, call, operation)  # THE DEVICE HAND-OFF (lane w29-device-io)
    elif call[].row_index.rows > 0 and (operation == MEMBER_OP_FIT or operation == MEMBER_OP_PREDICT
            or operation == MEMBER_OP_PREDICT_PROBA or operation == MEMBER_OP_DECISION
            or operation == MEMBER_OP_SCORE):
        _fold_op[I](slot, call, operation)
    elif operation == MEMBER_OP_FIT:
        _fit[I](slot, call)
    elif operation == MEMBER_OP_PREDICT:
        _predict(slot, call)
    elif operation == MEMBER_OP_PREDICT_PROBA:
        _proba(slot, call)
    elif operation == MEMBER_OP_EXPORT and call[].block == MEMBER_BLOCK_NOTICES and (
            call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # the last fit's notices (core/member_notices.mojo), rows 0: none
        call[].dst = MemberMatrix(Int(slot[].notices.unsafe_ptr()), len(slot[].notices) // MEMBER_NOTICE_WORDS,
                                  MEMBER_NOTICE_WORDS, MEMBER_F64)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import[I](slot, call)
    elif operation == MEMBER_OP_DECISION:
        _decision(slot, call)
    elif operation == MEMBER_OP_SCORE:
        _score(slot, call)
    else:
        member_unsupported(_name(slot[].kind), operation)


def gbdt_member_v2[I: GbdtMemberImage](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of GradientBoosting and its two adapters (schema
    `MEMBER_ABI`)."""
    try:
        var word = _member[I](operation, member_call_from_spans(operation, aa, na, np, nf))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
