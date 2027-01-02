# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The forest member RUN shared by the Tree (13), Forest (14) and ExtraTrees
(15) families (core/member_abi.mojo). Each family file
(core/tree_member.mojo, core/forest_member.mojo, core/extra_trees_member.mojo)
names its own store and calls `fm_member[store, rf_layout, notices]` from its entry.

It runs the families' EXISTING typed forest RUN over the entry the caller's
route holds in `route.entry` (the forest entry of the image the estimator's
own doors call, core/forest_calls.mojo): the request
(bindings/forest_config_run.mojo `forest_request`), the fit core
(xtrees/trees_forest_run.mojo `forest_fit_core`, XF_FIT), the export into
the five model arrays (XF_EXPORT_*), and the predict route the estimator's
own predict takes (bindings/forest_predict_run.mojo `ForestState`: the
sequential walk, the host strict snapshot or the resident snapshot; the
fused resident labels where the image serves them). No kernel is touched.

MEMBER_OP_NEW parameters (Float64 words):
  [0] kind: 0 classifier, 1 regressor (kinds 2 / 3, HostForest's predict-only
      states, and their saved-model host route over the forest host entry
      `route.fourth`, which no forest route set, deleted 2026-12-17 with
      HostForest: <Class>.from_arrays makes kind 0 / 1 states)
  [1] layout: 0 the RF slots (RandomForest, DecisionTree splitter='best'),
      1 the ET slots (ExtraTrees; and a DecisionTree splitter='random' made by
      name, its inner one-tree ExtraTrees estimator's words, core/tree_schema.mojo:
      such a Tree state runs on the route's `second`, `_route_entry`)
  [2] criterion (the XF_W_CRITERION word; -1 for the ET layout)
  [3] max_features form (FOREST_FEATURES_*), [4] its count, [5] its fraction
  [6] 1: a DecisionTreeRegressor left at n_bins=None (the image's bin count)
  [7] ET max_samples as a fraction of the fit's rows (0.0: the slot holds it)
  [8] 1: the fast tier; [9] 1: the parallel_groves predict engine
  [10] 1: every fit also computes the feature importances, exported as
      `MEMBER_BLOCK_FEATURE_IMPORTANCES`; a caller that reads importances
      per tree (recursive elimination, selection from a model, a batched
      Bagging) sets it to 1 in `plan.params` before `member_new`. RF layout
      only (a 1 for the ExtraTrees layout is refused). The schemas write 0:
      every fit keeps each node's split gain from its export and
      feature_importances_ is folded from them at its first read (lane
      w520-s4a, `_lazy_importances`), for either layout.
  [11] 1: every fit also computes the out-of-bag outputs (the estimator's
      `oob_score=True`: `oob_decision_function_` or `oob_prediction_`, and
      `oob_score_`), in the same fit body the estimator's own fit runs
      (the ForestFit oob and score words). The admission writes it from the
      estimator (lane mf-oob3, 2026-11-23). On the ET layout (lane w520-s4a) the
      image fits without it and `_forest_oob` runs the RF out-of-bag body after the fit, over its draws regenerated;
      since lane w707a on the RF layout too for a warm start, a pruned fit and a weighted regressor).
  [12] S, the parameter slot count; then S triples
      [13 + 3k] the int reading of slot k as the Float64 bit pattern of its
      Int64 (std.memory.bitcast: seeds and counts travel exactly),
      [14 + 3k] its float reading, [15 + 3k] 1 when it has no reading.
  `FM_WORD_IMPORTANCES`, `FM_WORD_OOB`, `FM_WORD_SLOTS` and `FM_HEAD` name
  these positions: every caller that writes or rewrites a word uses them.
  (Lane mf-oob3: the out-of-bag word [11] was inserted ONCE for every
  caller; before it the slot count was word 11 and the triples began at 12.)
Views: X dense row-major host float32 (finite: the caller's admission, as
the estimator's own door; an image with the device scan tests it again);
y host int32 class codes 0..classes-1 (classifier, `call.classes` >= 2) or a
float32 target column (regressor); `call.weights` (optional) host float32,
one per row (finite and non-negative: the caller's admission, as the
estimator's `admit_weights`), multiplied by nothing unless the FIT's option
word FM_OPTION_CLASS_WEIGHT asks `class_weight='balanced'` (lane M-TREES: the
row weights made from the fit's codes, core/forest_class_weight.mojo; the
Python doors hand the weighted rows themselves). Refused in words: a
column index, a device-home view, a nonzero `fit_output`, a multi-column
y, a weighted score, and on a regressor of the RF layout weights together
with importances or the out-of-bag outputs (the estimator's own refusal). predict writes int32 codes
(classifier; int64 into a MEMBER_I64 destination) or float32 values; predict_proba float32 rows x classes; score
(classifier only) the accuracy count / rows, unweighted.

THE FOLD ROWS (lane vdf-scope-trees, 2026-11-24; ExtraTrees and the
predictions lane vdf-scope-trees2a): `call.row_index` (host int32 or int64,
MEMBER_CAN_ROW_INDEX on a route whose image answers XF_CAP_DEV_ROWS, the
RandomForest and ExtraTrees GPU images) selects the rows of the WHOLE X, y
and weights. FIT: under a resident scope with a pin (MEMBER_CAN_SCOPE) X goes
once into the image's device store through the scope's cache of this family
(`arena_scope_store_put`, prefix "forest_rf" / "forest_et"; `pin_kept` as THE
PIN RULE says) and the image takes the rows on the device (XF_FIT_ROWS: the
same fit bodies on the plane a row-major upload of those rows makes, so the
same bits); without one the rows are gathered on the host. y and the weights
are gathered on the host (one word a row), in row tasks. PREDICT / SCORE:
under the same scope, on the resident route, the same store slot (a hit in
the scope's cache) and the image's resident snapshot reads the rows taken on
the device (XF_RESIDENT_ROWS: the image's store, fits and snapshots share
its one context); otherwise the rows are gathered on the host. A
classifier's score there reads the fold's y on the device against those
codes (XF_RESIDENT_ROWS mode 2, lane vdf-scope-trees3): one count comes back.
y and the weights of a fit are not kept in the store: they belong to no
pinned object (THE PIN RULE), so a scope cache entry keyed by their address
could be hit by a later buffer at the same address (the permutation test's
shuffled y under its enclosing scope); they are gathered per fold (one word a
row) and uploaded by the fit as before.

Fits, as the estimator's own fit door picks them: unweighted without
importances reads X row-major (the view itself, no copy); the ExtraTrees
weighted fit also reads it row-major; the RF layout's weighted fit and its
importance fit read X column-major, so the member writes the column-major
float32 copy the estimator's door writes for them (`order="F"`; the out-of-bag fit
too, as the estimator's oob fit reads `_x_for(X, False)`), split over
the host workers, alive until the launch returns. The RF regressor's
weighted fit also carries the largest weight (a parallel max).

Fitted-state blocks (MEMBER_OP_EXPORT / MEMBER_OP_IMPORT), in index order:
  0 `MEMBER_BLOCK_FAMILY + 0` offsets int32 1 x (trees + 1)
  1 `MEMBER_BLOCK_FAMILY + 1` colid int32 1 x nodes
  2 `MEMBER_BLOCK_FAMILY + 2` quesval float32 1 x nodes
  3 `MEMBER_BLOCK_FAMILY + 3` left_child int32 1 x nodes
  4 `MEMBER_BLOCK_FAMILY + 4` leaves float32 nodes x outputs
  5 `MEMBER_BLOCK_SCALARS` float64 [features, trees, nodes, outputs,
    classes, n_meta, meta words...] (meta: the export's metadata words)
  6 `MEMBER_BLOCK_FEATURE_IMPORTANCES` float32 1 x features, only when the
    fit computed them (or they were imported): the block count is then 7
An import needs the first six (importances optional, before the last); the
last one carries MEMBER_IMPORT_DONE.
THE NODE COUNTS (2026-12-15): `FM_BLOCK_NODE_COUNTS` (`MEMBER_BLOCK_FAMILY + 28`,
ensemble/forest_member_flags.mojo) int32 1 x nodes, each node's training row
count (a fit over a weighted objective: its summed row weights in the fit's
fixed-point weight units), kept by every fit from the image's export and in
the index walk (after the per-tree importances) when held; optional on import
(block 0 clears it). A state without it (an older model file; a <Class>.from_arrays
arrays given without n_node_samples) answers AttributeError, and TreeExplainer
made without data refuses it in words.
OUT-OF-BAG OUTPUTS (word 11), by name, and (lane META-SAVE, sfix-restore doubt 2: a
restore dropped them, Python's pickle keeps them) at the END of the index walk
when the state holds them, then `FM_BLOCK_FIT_LOOP_MS` when the fit recorded
its loop; an import takes them back (after block 0, which clears them):
  `FM_BLOCK_OOB` (`MEMBER_BLOCK_FAMILY + 5`) float64 rows x classes (a
    classifier's `oob_decision_function_`) or rows x 1 (a regressor's
    `oob_prediction_`), rows = the fit's rows
  `FM_BLOCK_OOB_SCORE` (`MEMBER_BLOCK_FAMILY + 6`) float64 1 x 1, `oob_score_`
A state fitted without word 11 refuses both in words.
FIT NOTICES (Forest: MEMBER_CAN_NOTICES; Tree has none since 2026-11-24): `MEMBER_BLOCK_NOTICES` by name,
one `MEMBER_NOTICE_FOREST` with the fit's notice mask (core/member_notices.mojo);
never in the index walk, empty after an import.
THE PREDICT SNAPSHOT, by name only: `FM_BLOCK_SNAPSHOT` (`MEMBER_BLOCK_FAMILY + 8`) int64 1 x 1, the slot's
snapshot handle after the route is built (`_ensure_prepared`); the explainers' device-model gate asks it.

The state (the five arrays, the snapshot handle) is OWNED by its slot in a
process-wide store of fixed chunks: a slot never moves, the lock covers
mint, free and the handle lookup only. Members are independent: a caller
runs them on its own workers, one handle each. The snapshot is prepared once,
at the first predict / predict_proba / score (or `FM_BLOCK_SNAPSHOT` export) after a fit or import, as the
estimator's own predict door does (a state only fitted and published or
freed uploads nothing); concurrent first predicts of one state build it
once under the slot's own lock word (`_ensure_prepared`). It is released at
the next fit, import or free, or evicted earlier by THE TREE RESIDENT BOUND
(wave 7b TREE-D D5, xtrees/trees_resident_lru.mojo: the old tree resident
table's 64 snapshots / 1 GiB per image, least recently used first, never one
a predict has pinned; the next predict of an evicted state builds it again).
Parallel: the ET classifier's code cast (host images only: an image with
XF_CAP_ET_CODES takes the int32 codes and makes the class ids on the device),
the column-major copy, the largest
weight, the argmax of the votes and the accuracy count split rows over the
host workers. Serial by nature: the
store's bookkeeping.
"""
from core.abi.abi_reads import MEMBER_READS_Y_COLUMNS, MEMBER_READS_LABEL_COLUMNS
from std.memory import unsafe_memcpy, unsafe_memset_zero, bitcast
from core.rf_notices import RF_NOTICE_OOB_PARTIAL
from core.member_plan_cw import MEMBER_TREE_MONOTONIC_WORD  # lane w652: monotonic_cst's fit option word
from core.sparse_result import sparse_csr_result
from core.entry_table import EntryRef, entry_ref_unresolved, entry_ref_gil_free
from ensemble.forest_calls import (
    xf_caps, xf_export_sizes, xf_export_into, xf_export_release, xf_predict, xf_resident_prepare,
    xf_resident_predict, xf_resident_labels, xf_strict_prepare, xf_strict_predict, xf_snapshot_release,
)
from ensemble.forest_fit_request import (
    XF_CAP_DEVICE_SCAN, XF_CAP_DEV_ROWS, XF_CAP_ET_CODES, XF_RESIDENT_RELEASE, XF_STRICT_RELEASE, XF_P_TREES,
)
from ensemble.forest_fit_request import forest_set_trees  # lane w665: a warm fit's new tree count
from core.member_notice_code_warm_start import MEMBER_NOTICE_WARM_NO_TREES  # lane w665: n_estimators unchanged
from core.member_notice_code_warm_balanced import MEMBER_NOTICE_WARM_BALANCED  # lane w665: 'balanced' under warm
from core.member_notice_code_friedman_mse import MEMBER_NOTICE_FRIEDMAN_MSE  # lane w1048: criterion='friedman_mse'
from core.abi.abi_core import MEMBER_CAN_WEIGHTED_SCORE  # audit w1048a: `_score` reads call.weights
from core.member_refusals import member_score_weights  # the weights' address, checked once a score
from core.member_labels import member_labels_subset_misses  # a multi-output score's row words
from core.seam_metrics import seam_score_accuracy_weighted  # the library's one weighted accuracy body
from core.step_words import StepWords  # lane w1048: `_abs_tree_words` reads and writes its words through it (a leaf)
from ensemble.forest_calls import xf_fit_rows, xf_resident_rows
from ensemble.forest_entry_table import FOREST_TABLE_RF, FOREST_TABLE_ET
from ensemble.forest_store_transport import forest_store_transport_ref, FOREST_STORE_PREFIX_RF, FOREST_STORE_PREFIX_ET
from core.arena_cache_run import arena_scope_store_put
from core.fold_x_word import fold_x_word
from core.abi.abi_residency import MEMBER_DEVICE_X_PREDICT  # THE DEVICE HAND-OFF (lane w830: `_query_handoff`)
from core.abi.abi_residency import MEMBER_CODES_OF_PROBA, MEMBER_DEVICE_DST_PREDICT  # its dst (lane w1027: `_predict_handed`)
from core.abi.abi_residency import MEMBER_DEVICE_DST_CODES  # lane w1196: `_codes_handed`
from core.member_codes_there import member_votes_codes
from core.io.io_core import (
    member_handoff_read_view, member_handoff_route, member_is_handoff, member_x_word,
)
from core.io.io_core import member_handoff_write_view  # lane w1027: `_predict_handed`'s fallback
# audit w1027a: a multi-output vote's columns gathered into the caller's slot on the device (`_predict_handed`)
from core.io.io_core import member_handoff_new, member_handoff_free
from core.io.io_columns import member_handoff_columns
# lane w1090d: a fit whose X and y are in slots (`_fit_handed`)
from core.abi.abi_residency import MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_Y_FIT
from core.abi.abi_residency import MEMBER_DEVICE_W_FIT  # lane w1107: and its sample weights
from core.abi.abi_chain import MEMBER_WRITES_CSR  # lane w1131: a chain's word (RandomTreesEmbedding, `_rte_transform`)
from core.io.io_tests import member_handoff_infinite  # audit w1107a: a NaN in X's slot is a missing value
from core.io.io_enter import member_w_home
from core.fold_x_word import fold_x_slot
from core.member_admit_words import member_value_error_finite
from core.io.io_fit_output import member_handoff_adopt
from core.io.io_enter import member_handoff_enter
from core.io.io_core import member_handoff_finite, member_word_view
from core.io.io_inspection import member_handoff_part, member_handoff_sorted
from core.member_predict_dst import MemberLeft
# audit w1090da: a class weight's row weights made where the class codes lie (`_class_rows_there`)
from core.member_class_weight import member_cw_ratios
from core.member_class_weight_there import member_class_counts_there
from core.io.io_words import member_handoff_class_weight_rows
from core.io.io_core import member_handoff_input
from ensemble.forest_config_run import forest_target_check, forest_target_need, FOREST_TARGET_ANY
from core.host_parallel import host_widen_index_i64
from core.class_weight_plan import ClassWeightInputs, class_weight_rows_plan
from ensemble.forest_class_weight import (
    forest_class_rows, forest_weighted_rows, FOREST_CW_NONE, FOREST_CW_BALANCED, FOREST_CW_DICT,
    forest_class_rows_multi, FOREST_CW_DICT_LIST, FOREST_CW_SUBSAMPLE,
)
from ensemble.forest_config_run import (
    ForestConfig, forest_request, forest_bootstrap_rows, forest_count_fraction, forest_features_count, FOREST_RF_SLOT_MAX_SAMPLES,
)
from ensemble.forest_predict_run import (
    ForestState, forest_labels_route, FOREST_ROUTE_SEQUENTIAL, FOREST_ROUTE_STRICT,
)
from xtrees.trees_forest_run import ForestFit, forest_fit_core, forest_export_counts
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.abi.abi_core import (
    MEMBER_GIL_FREE, MemberCall, MemberMatrix, MEMBER_HOME_HOST, MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE,
    MEMBER_SCOPE_NONE, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_PREDICT_PROBA, MEMBER_OP_SCORE, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_CAN_FIT,
    MEMBER_CAN_PREDICT, MEMBER_CAN_PREDICT_PROBA, MEMBER_CAN_SCORE, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT,
    MEMBER_CAN_CLASSIFIER, MEMBER_CAN_SAMPLE_WEIGHT, MEMBER_CAN_IMPORTANCES, MEMBER_CAN_NOTICES, MEMBER_BLOCK_SCALARS,
    MEMBER_BLOCK_FEATURE_IMPORTANCES, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE,
    MEMBER_BLOCK_NOTICES, member_unsupported, MEMBER_FAMILY_QUERY, MEMBER_FIT_OPTIONS, MEMBER_OP_SCORE_SAMPLES,
    MEMBER_OP_TRANSFORM, MEMBER_CAN_TRANSFORM,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_NONE
from core.abi.abi_layouts import MEMBER_X_F_ORDER
from core.abi.abi_refusals import member_score_lengths_refusal
from core.abi.abi_residency import MEMBER_PROBA_F32_EXACT
from xtrees.ops import tree_shape
from xtrees.glue_calls import (
    xt_forest_auxiliary, xt_forest_decision_path, xt_forest_log_proba, xt_forest_et_oob,
    xt_forest_poisson_sums,
)
from xtrees.trees_boost_run import rte_fit_run, rte_numbering_run, rte_transform_run, rte_transform_csr_run
from xtrees.trees_boost_run import rte_leaves_run  # lane w1101b
from xtrees.trees_forest_run import trees_check_features
from core.fit_loop_clock import FitLoop
from core.sha256 import Sha256
from core.member_notices import member_notice_add, MEMBER_NOTICE_FOREST, MEMBER_NOTICE_WORDS
from core.shared_slot import shared_slot_lock, shared_slot_unlock
from core.member_store import MemberStore
from std.atomic import Atomic, Ordering
from ensemble.forest_multi_output import (
    MultiOutputShape, multi_output_admit, multi_output_argmax, multi_output_compact, multi_output_subset_hits,
    MULTI_OUTPUT_PLANES_MAX,
)
from xtrees.trees_resident_counts import trees_resident_built, trees_resident_released
from xtrees.trees_resident_lru import (
    TreesLruVictim, trees_lru_image, trees_lru_register, trees_lru_use, trees_lru_unpin, trees_lru_drop,
    TREES_LRU_RF, TREES_LRU_ET,
)

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
#: MEMBER_OP_NEW word positions (module docstring), shared by every caller
comptime FM_WORD_IMPORTANCES = 10
#: THE FIT OPTION WORDS (lane CORE-ADMIT): a FIT with MEMBER_FIT_OPTIONS reads `call.params` as these words for
#: that one fit (`_fit`); a caller without the flag hands none (every caller before it). Word 0 (the importances
#: request of the deleted fit keyword `feature_importances`, lane w520-s4) is read by nothing.
#: THE CLASS-WEIGHT OPTION WORD (lane M-TREES, pass 3): option word 1 of a FIT with MEMBER_FIT_OPTIONS is the
#: constructor's `class_weight` as the schemas pack it (core/schema/tree.json, forest.json, extra_trees.json:
#: `"pack": {"fit_option": 1}`, spec C21): FOREST_CW_NONE 0, FOREST_CW_BALANCED 1 (the fit makes the row weights
#: from its codes, core/forest_class_weight.mojo). A caller that hands the row weights itself (the Python doors,
#: the ensemble member's `_tree_class_rows`) writes 0 or no option word: nothing changes for it.
comptime FM_OPTION_CLASS_WEIGHT = 1
#: With option word 1 = FOREST_CW_DICT (audit of lane M-TREES): option words FM_OPTION_CW_TABLE .. are the dict's
#: table in the fit's class order: [k, 1.0 when every weight is exactly 1, the k float64 weights]
#: (core/forest_class_weight.mojo `forest_class_rows`, the inputs the Python door's `class_weight_dictionary_values`
#: makes; the C reader matches the dict's keys to the encoded labels).
comptime FM_OPTION_CW_TABLE = 2
comptime FM_WORD_OOB = 11
#: (lane w520-s4a) the ExtraTrees parameter slots the out-of-bag pass reads (extratrees/mojolearn_trees_run.mojo's
#: params: 11 bootstrap, 13 random_state, 18 max_samples as a count, 0 every row; oob_score is word 11, not slot 12)
comptime _ET_P_BOOTSTRAP = 11
comptime _ET_P_SEED = 13
comptime _ET_P_MAX_SAMPLES = 18
# FM_WORD_SLOTS (12): ensemble/forest_member_flags.mojo (lane untangle3, moved unchanged), imported back
from ensemble.forest_member_flags import FM_WORD_SLOTS, fm_saved_words
# (lane w1101) MISSING VALUES: the stored form and how the unchanged walks read it (ensemble/forest_missing.mojo)
from ensemble.forest_member_flags import FM_BLOCK_MISSING_LEFT
from ensemble.forest_tree_rows import (  # lane w1107
    forest_draws_all, forest_rows_drop, forest_rows_keep, forest_rows_kept, forest_rows_of, forest_tree_rows,
)
from ensemble.forest_missing import (
    MISSING_X_INFINITE, MISSING_X_NAN, missing_remap, missing_sides_of,
    missing_x_state, missing_x_state_rows, missing_mark_columns,
)
from ensemble.missing_side import FOREST_MISSING_ET, FOREST_MISSING_RF, FOREST_MISSING_TAKEN, MISSING_ALL_LEFT
from core.abi.abi_finite import MEMBER_X_FINITE, MEMBER_X_NONFINITE
from core.abi.abi_core import MEMBER_X_UNTESTED
from core.io.io_core import member_handoff_home
from ensemble.forest_member_flags import FM_RF_SLOT_WARM
from ensemble.forest_member_flags import FM_BLOCK_IMP_ACC  # (audit w665a) the importance accumulator's block
from std.math import inf
from checks.numerics import ftz, identical_mul64, identical_log64, identical_log2_64
from ensemble.monotonic_cst import mono_child_bounds, mono_clip, mono_highest, mono_lowest, mono_middle  # (lane w707a)
from ensemble.forest_export_binding_impl import FOREST_NODE_MOMENTS, forest_moment_words
from ensemble.forest_importance_body import forest_importances_fold  # (lane w665a) the one fold, from a kept accumulator
from ensemble.ccp_weakest_link import ccp_collapse_links  # (lane w707) the pruning loop, shared with the boosting classes
# FM_HEAD (13): core/member_admit_words.mojo (lane split-seams-b, moved unchanged), imported back
from core.member_admit_words import FM_HEAD
#: the out-of-bag output blocks, exported by name only
comptime FM_BLOCK_OOB = MEMBER_BLOCK_FAMILY + 5
comptime FM_BLOCK_OOB_SCORE = MEMBER_BLOCK_FAMILY + 6
#: THE FIT LOOP WORDS (lane typed-core-L3, wave 4c): a FIT whose `call.flags` has `FM_FLAG_FIT_LOOP` passes the
#: image the two `fit_loop_` words (XF_W_LOOP: iterations, ns) the estimator's own fit door asks
#: (`_rf_fit_arrays` / `_et_fit_arrays`); exported by name as FM_BLOCK_FIT_LOOP, float64 1 x 2 ([-1, -1]: not
#: asked, or an imported state). Family-local flag; off, a fit asks nothing (every older caller).
comptime FM_FLAG_FIT_LOOP = 1048576
comptime FM_BLOCK_FIT_LOOP = MEMBER_BLOCK_FAMILY + 7
#: ONE CLASS (lane typed-core-L3, wave 4d): an ExtraTrees classifier FIT whose `call.flags` has `FM_FLAG_ONE_CLASS`
#: takes any class count, as the ExtraTrees classifier's own fit door (`et_fit` checks no class count; the image
#: fits the codes it is given). Family-local flag; off (every older caller), a fit refuses fewer than 2 classes
#: as before. The RF layout ignores it (its door refuses fewer than 2 classes itself).
comptime FM_FLAG_ONE_CLASS = 2097152
#: (2026-12-16) FM_FLAG_FIT_DST (2^47, the caller's fit output destinations) was deleted: the Python fit door that
#: set it is gone and no C path sets it (capi/mojolearn_core_capi.mojo passes the schema's fit flags, 2^20 | 2^21 for
#: the tree families), so the fit always writes the slot's own importances and out-of-bag arrays.
#: VALUES (audit lane XC, wave 6): FM_FLAG_TREE_START sat on 2^38, the value of the shared MEMBER_SEEDS_LENT
#: (core/member_abi.mojo), which a meta caller forwarding its call's flags (core/ensemble_member.mojo `inner.flags =
#: call[].flags`) could set; it moved to the family-local 2^48. FM_FLAG_FIT_LOOP (2^20) and FM_FLAG_ONE_CLASS (2^21)
#: are clear.
# FM_FLAG_TREE_START (2^48): ensemble/forest_member_flags.mojo (lane untangle2-meta, moved unchanged), imported back
from ensemble.forest_member_flags import (
    FM_FLAG_TREE_START, FM_FLAG_TREE_IMPORTANCE, FM_BLOCK_TREE_IMPORTANCES, FM_BLOCK_NODE_COUNTS, FM_BLOCK_NODE_MOMENTS,
)
#: THE PREDICT SNAPSHOT (wave 5 audit A3b): an EXPORT of `FM_BLOCK_SNAPSHOT`, by name only (never in the index
#: walk), builds the state's predict route and snapshot if no predict has yet (`_ensure_prepared`: the same one
#: build a first predict makes, kept in the slot) and returns a view of the slot's snapshot handle word, int64
#: 1 x 1 (0: the route keeps none, the sequential walk or a saved model's host route). The forest explainers'
#: device-model gate asks it, so a model both explained and predicted uploads its forest once (the door's
#: explainers shared the predict snapshot of the tree resident table). Valid until the state's next fit,
#: import or free. Family-local block; nothing else asks it.
comptime FM_BLOCK_SNAPSHOT = MEMBER_BLOCK_FAMILY + 8
#: THE TREE SHAPE QUERY (wave 6 lane L3e: DecisionTree* `get_depth` / `get_n_leaves`, moved from the public
#: door bindings/trees_public_auxiliary_door.mojo `forest_shape`, which called the x_trees image's
#: `x_trees_tree_shape` by name with a boxed list): MEMBER_OP_PREDICT with the shared MEMBER_FAMILY_QUERY flag and
#: `call.block` = FM_QUERY_TREE_SHAPE. It reads NO state (`call.state` is not looked up: the door read the
#: model's fields, never a held state, so a loaded model is not imported for it): `call.x` the model's
#: `_offsets` (host int32 1 x n, n >= 2, admitted by the caller), `call.y` its `_left_child` (host int32 1 x m),
#: `call.dst` host int32 1 x 2 <- [depth, leaf count] of the first tree (`xtrees/ops.mojo` `tree_shape`, the
#: kernel the export ran). Family-local block id; nothing else asks it.
comptime FM_QUERY_TREE_SHAPE = MEMBER_BLOCK_FAMILY + 9
#: An IMPORT of the five model blocks copies them into the state (the borrowed-block form, FM_FLAG_BORROW, was set
#: by no caller once the Python doors were gone and is deleted with the state's lent words).
#: (FM_FLAG_HOST_SAVED, 2^51, the HostForest mark for its own refusal words, deleted 2026-12-17 with HostForest: a
#: model made by <Class>.from_arrays is the public class and refuses in its words.)
# FM_FLAG_TREE_IMPORTANCE / FM_BLOCK_TREE_IMPORTANCES (lane w4-core-owed): ensemble/forest_member_flags.mojo
#: THE C PATH'S SURFACE (lane M-TREES, pass 3: the parity rows of TREE, FOREST and EXTRA_TREES, served by name through
#: the schemas' methods and attributes; the Python doors keep their own, bindings/trees_public_auxiliary_door.mojo):
#: `fit_loop_` as the Python door's tuple, float64 1 x 2 [iterations, milliseconds] (core/fit_loop_clock.mojo
#: `FitLoop.milliseconds` of the FM_BLOCK_FIT_LOOP words; refused as Python's missing attribute when the fit recorded
#: no loop: a fit without FM_FLAG_FIT_LOOP, an imported state), by name only.
comptime FM_BLOCK_FIT_LOOP_MS = MEMBER_BLOCK_FAMILY + 10
#: `inference_engine_`: float64 1 x 1, the engine the state predicts with (0 'sequential', 1 'parallel_groves': NEW
#: word 9, 'auto' resolved by the schema's mode spellings), by name only.
comptime FM_BLOCK_ENGINE = MEMBER_BLOCK_FAMILY + 11
#: The queries (MEMBER_OP_PREDICT with MEMBER_FAMILY_QUERY, `call.block` the code; spec C24): the forests' `apply`
#: (int32 rows x trees leaf ids into `call.dst`), `staged_predict` (float32 rows x (trees * outputs) prefixes) and
#: `predict_with_leaves` (float32 rows x outputs into `call.dst`, int32 rows x trees into `call.y`: the second output),
#: the x_trees glue entry's XT_FOREST_AUXILIARY over the state's five arrays (`route.third`: the C route rows), as
#: bindings/trees_public_auxiliary_door.mojo `forest_auxiliary` runs it; and a DecisionTree's `get_depth` /
#: `get_n_leaves` (no X; `call.value` <- the first tree's depth / leaf count, xtrees/ops.mojo `tree_shape`, as the
#: door's `forest_shape`).
comptime FM_QUERY_APPLY = MEMBER_BLOCK_FAMILY + 12
comptime FM_QUERY_STAGED = MEMBER_BLOCK_FAMILY + 13
comptime FM_QUERY_WITH_LEAVES = MEMBER_BLOCK_FAMILY + 14
comptime FM_QUERY_DEPTH = MEMBER_BLOCK_FAMILY + 15
comptime FM_QUERY_N_LEAVES = MEMBER_BLOCK_FAMILY + 16
#: THE SCHEMAS' FIT FLAGS (spec C19: one literal per estimator, read by tools/ops/gen_member_schema.py): every C fit of
#: a forest records its loop (FM_FLAG_FIT_LOOP, 2^20: the Python doors ask it for every fit) and an ExtraTrees-layout
#: classifier fit takes any class count (FM_FLAG_ONE_CLASS, 2^21: the ExtraTrees door's rule; a RF-layout fit ignores
#: it). FM_FIT_FLAGS_C_CLASSIFIER = 2^20 + 2^21 (DecisionTreeClassifier, ExtraTreesClassifier, RandomForestClassifier);
#: FM_FIT_FLAGS_C = 2^20 (the regressors).
comptime FM_FIT_FLAGS_C = 1048576
comptime FM_FIT_FLAGS_C_CLASSIFIER = 3145728
#: RANDOMTREESEMBEDDING (lane M-TREES, pass 3; C_LIBRARY_PASS3_SPEC.md 5.1 "FOREST / EXTRA_TREES kind"): NEW word 0
#: = 4, the ExtraTrees layout (its forest's ExtraTreesRegressor slots, core/schema/trees_extra.json), on the
#: ExtraTrees route with the x_trees glue entry third. FIT is the door's `_rte_fit` (bindings/trees_public_dart_door.mojo
#: :317): the uniform targets and the forest fit (xtrees/trees_boost_run.mojo `rte_fit_run`), the export, the leaf
#: numbering (`rte_numbering_run`); TRANSFORM its `_rte_transform` (`rte_transform_run`: XT_APPLY, then the dense
#: float64 one-hot, rows x width); a FIT with fit_output TRANSFORM is `fit_transform`; FM_QUERY_APPLY its `apply`
#: (XT_APPLY, int32 rows x trees, the door's bindings/trees_public_auxiliary_door.mojo rte branch). Blocks by name:
#: FM_BLOCK_RTE_NODE_COL int32 1 x nodes, FM_BLOCK_RTE_TREE_BASE int32 1 x trees, FM_BLOCK_RTE_WIDTH float64 1 x 1
#: (`n_output_features_`). An IMPORT of the six blocks makes the numbering again at MEMBER_IMPORT_DONE.
comptime FM_KIND_EMBEDDING = 4
comptime FM_BLOCK_RTE_NODE_COL = MEMBER_BLOCK_FAMILY + 17
comptime FM_BLOCK_RTE_TREE_BASE = MEMBER_BLOCK_FAMILY + 18
comptime FM_BLOCK_RTE_WIDTH = MEMBER_BLOCK_FAMILY + 19
#: `fit_transform`'s embedding kept for the call's RESULT (audit of lane M-TREES): a FIT with fit_output TRANSFORM and
#: no dst writes it into the slot (`_rte_fit`), float64 rows x n_output_features_, exported right after the call.
comptime FM_BLOCK_RTE_EMBEDDING = MEMBER_BLOCK_FAMILY + 20
#: forest_ (lane lack-a2): the spec words, then the six fitted blocks (`_export`), by name only
comptime FM_BLOCK_RTE_FOREST = MEMBER_BLOCK_FAMILY + 21
#: `model_sha256()` (lane parity-classic2; was HostForest's, bindings/mojolearn/_forest_host.py:195; now every forest's): the SHA-256 hex digest
#: of the five model arrays' bytes in save order (offsets, colid, quesval, left_child, leaves: int32 / float32 words as
#: imported, the old door's bindings/host_tree_native_door.mojo `host_tree_hash`), as ONE NUL-ended UTF-8 value
#: (MEMBER_U8 1 x 65) in `model_sha`, built at the ask, by name only (never in the index walk).
comptime FM_BLOCK_MODEL_SHA = MEMBER_BLOCK_FAMILY + 22
#: THE MULTI-OUTPUT CLASSIFIER's per-output class counts (lane trees-multioutput): int64 1 x n_outputs, the schema's
#: `n_classes_per_output_` (MEMBER_NONE for a one-output state, Python's None) and the predict_proba cut every adapter
#: makes ("split_by_attribute"). In the index walk (last) of a multi-output state only, so a state copied by the walk
#: (export then import) keeps its outputs; an import takes it (or `call.class_counts` at the completing import of a
#: model file) before its completing checks.
comptime FM_BLOCK_CLASSES_PER_OUTPUT = MEMBER_BLOCK_FAMILY + 23
#: `n_classes_` of a forest / tree classifier (audit trees-multioutput E): int64 1 x 1, the class count, for a
#: one-output fit (the schema's "scalar_when_one": scikit-learn's int); 1 x n_outputs, each output's count, for a
#: multi-output fit (scikit-learn's list). By name only, never in the index walk (it is derived: no digest moves).
comptime FM_BLOCK_N_CLASSES = MEMBER_BLOCK_FAMILY + 24
#: THE SCIKIT-LEARN QUERIES (lane w520-s4; core/schema/tree.json, forest.json, extra_trees.json, trees_extra.json):
#: `decision_path` (MEMBER_OP_PREDICT with MEMBER_FAMILY_QUERY, `call.block` FM_QUERY_DECISION_PATH): the nodes each row
#: of X passes through in every tree, scikit-learn's CSR indicator, into the slot's path words, exported right after the
#: call as the RESULT's blocks FM_BLOCK_PATH_INDPTR (int64 rows + 1 row starts), FM_BLOCK_PATH_INDICES (int64 node
#: columns, root first within each tree, a tree's columns from its `_offsets` start) and FM_BLOCK_PATH_NODES (int64
#: trees + 1: the forests' n_nodes_ptr, the `_offsets` widened), by name only; `predict_log_proba` (MEMBER_OP_PREDICT_PROBA
#: with the query flag, `call.block` FM_QUERY_LOG_PROBA): predict_proba's own route, then the logarithm in place;
#: `n_outputs_` (FM_BLOCK_N_OUTPUTS, float64 1 x 1, by name only). FAMILY + 36 and + 28 are FM_BLOCK_TREE_IMPORTANCES
#: and FM_BLOCK_NODE_COUNTS (ensemble/forest_member_flags.mojo; + 25 is free: lane w694 moved the per-tree importances
#: out of RandomTreesEmbedding's forest_ blocks, FAMILY + 21 .. + 27).
comptime FM_QUERY_DECISION_PATH = MEMBER_BLOCK_FAMILY + 26
comptime FM_QUERY_LOG_PROBA = MEMBER_BLOCK_FAMILY + 27
comptime FM_BLOCK_PATH_INDPTR = MEMBER_BLOCK_FAMILY + 29
comptime FM_BLOCK_PATH_INDICES = MEMBER_BLOCK_FAMILY + 30
comptime FM_BLOCK_PATH_NODES = MEMBER_BLOCK_FAMILY + 31
comptime FM_BLOCK_N_OUTPUTS = MEMBER_BLOCK_FAMILY + 32
#: `max_features_` of a decision tree (lane w520-s4): float64 1 x 1, NEW words 3 to 5 resolved against the fitted width as
#: scikit-learn resolves them (all, int(sqrt(n)), int(log2(n)), the count, int(fraction * n), each at least 1), by name
#: only; refused for the ExtraTrees layout (a splitter='random' tree keeps its inner estimator's setting).
comptime FM_BLOCK_MAX_FEATURES = MEMBER_BLOCK_FAMILY + 33
#: (lane w707a) `cost_complexity_pruning_path` of the decision trees: a FIT with fit_output FM_FIT_CCP_PATH (a RESULT
#: method, core/schema/tree.json), which the core runs on an unfitted twin (core/member_host_door.mojo
#: `member_host_fit_on_twin`), leaves the tree's pruning path in two float64 blocks, by name only: the effective alphas
#: and the summed leaf impurities, one word a step (`_ccp_path`)
comptime FM_FIT_CCP_PATH = MEMBER_OP_SCORE_SAMPLES
comptime FM_BLOCK_CCP_ALPHAS = MEMBER_BLOCK_FAMILY + 37  # (34 to 36 are ensemble/forest_member_flags.mojo's 98 to 100)
comptime FM_BLOCK_CCP_IMPURITIES = MEMBER_BLOCK_FAMILY + 38
#: `estimators_` of the forests and RandomTreesEmbedding (lane w520-s4; the schemas' state-list attribute, core/member_host_door.mojo
#: `member_host_attribute_state`): tree u's blocks at FM_BLOCK_ESTIMATORS + u * FM_ESTIMATOR_STEP + j, by name only:
#: j 0 its spec words [the decision tree's member kind (0 classifier, 1 regressor), then `fm_saved_words` of this
#: layout], j 1 the forest's scalars for one tree (trees 1, nodes the tree's, the metadata's tree count 1), j 2 its
#: offsets [0, nodes], j 3 .. 6 its slices of colid, quesval, left_child (tree-local) and leaves, j 7 and 8 (lane
#: w520-s4a) its slices of the node counts and of tree_'s node moments (empty when the forest holds none), j 9 (lane w610a)
#: its own feature_importances_ (its row of the per-tree importances, `_lazy_importances`; empty when none): the TREE family's
#: import takes them as a fitted tree's own (the slicing ensemble/meta_admit_result.mojo `_batched_trees` does for a
#: Bagging's batched forest).
#: (lane w1101) j 10 its slice of the missing sides (FM_BLOCK_MISSING_LEFT; empty when the forest holds none), so the
#: step is 11 (core/schema/forest.json, extra_trees.json, trees_extra.json: `"step": 11`).
comptime FM_BLOCK_ESTIMATORS = MEMBER_BLOCK_FAMILY + 100
comptime FM_ESTIMATOR_STEP = 11
#: (lane w1107) `estimators_samples_`, tree u's at FM_BLOCK_SAMPLES + u, by name only (`_samples_export`); the isolation
#: forest's number for its own
comptime FM_BLOCK_SAMPLES = MEMBER_BLOCK_FAMILY + 1048576
comptime _HEAD = FM_HEAD
comptime _BLOCKS = 6
comptime _SLOTS_WORD = FM_WORD_SLOTS


comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


struct ForestMemberSlot(Copyable, Movable, Defaultable):
    var classifier: Bool
    var et: Bool
    var criterion: Int
    var form: Int
    var count: Int
    var fraction: Float64
    var bins_image: Bool
    var rows_fraction: Float64
    var fast: Bool
    var groves: Bool
    var importances: Bool
    #: word 11: every fit computes the out-of-bag outputs
    var oob: Bool
    var ints: List[Int]
    var floats: List[Float64]
    var bad: List[UInt8]
    var fitted: Bool
    var features: Int
    var trees: Int
    var nodes: Int
    var outputs: Int
    var classes: Int
    #: THE MULTI-OUTPUT CLASSIFIER (lane trees-multioutput): the fit's label outputs, each output's class count and
    #: the leaf stride (ensemble/forest_multi_output.mojo); `mo.n_outputs` 0 for a one-output state (every
    #: single-output fit and import leaves it so). `outputs` is then `n_outputs * stride`, the leaf values a node.
    var mo: MultiOutputShape
    var offsets: List[Int32]
    var colid: List[Int32]
    var quesval: List[Float32]
    var left: List[Int32]
    var leaves: List[Float32]
    #: THE NODE COUNTS (FM_BLOCK_NODE_COUNTS): each node's training row count (a fit over a weighted objective: its
    #: summed row weights in the fit's weight units), int32 1 x nodes, from the fit's export (or imported); empty:
    #: none (a model file written before they were kept, <Class>.from_arrays given without n_node_samples)
    var counts: List[Int32]
    #: (lane w520-s4a) EACH NODE'S SPLIT GAIN from the fit's export (ensemble/forest_importance_body.mojo
    #: `forest_export_gain`; 0 for a leaf), the importances' input at their first read (`_lazy_importances`); empty:
    #: an imported state (its file holds the importances themselves) or one fitted before
    var gains: List[UInt64]
    #: (lane w665a) THE IMPORTANCE ACCUMULATOR: the forest's unnormalized importance sum over its trees in tree order,
    #: one soft binary64 word a feature (ensemble/forest_importance_body.mojo `forest_importances_fold`), formed by the
    #: fold at the first importances read (`_lazy_importances`, which then drops the gains as before) or imported (the
    #: index walk's FM_BLOCK_IMP_ACC, so a saved, loaded or set_params-carried forest keeps it). A warm fit
    #: (THE WARM START) folds only its new trees onto it, the cold fold's adds in the same order. Empty: not yet folded,
    #: or a state that holds no gains (made from its arrays, or a model file written without it)
    var imp_acc: List[UInt64]
    #: (lane w520-s4a) THE NODE MOMENTS (FM_BLOCK_NODE_MOMENTS): nodes x FOREST_NODE_MOMENTS float64 the export wrote
    #: (every fit; a regressor fitted on t >= 2 targets: nodes x `forest_moment_words(t)`, lane w702, the width held is
    #: `_moment_width`) or the import read (a file written before them: none); tree_'s named arrays built from them at its
    #: first read (`_tree_arrays`), and why tree_.impurity is refused when it is
    var moments: List[Float64]
    var tree_i64: List[List[Int64]]
    var tree_f64: List[List[Float64]]
    var tree_impurity_note: String
    var scalars: List[Float64]
    #: the fitted (or imported) feature importances; empty: none
    var imp: List[Float32]
    #: each tree's own feature importances, trees x features (FM_FLAG_TREE_IMPORTANCE); empty: none
    var tree_imp: List[Float32]
    #: the last fit's out-of-bag outputs (word 11): `oob_rows` x `oob_cols`
    #: float64 words and the one score word; empty: none
    var oob_out: List[Float64]
    var oob_score: List[Float64]
    #: (lane w707a) the last pruning path (FM_BLOCK_CCP_ALPHAS / _IMPURITIES); empty: none asked
    var ccp_alphas: List[Float64]
    var ccp_impurities: List[Float64]
    var oob_rows: Int
    var oob_cols: Int
    #: FIT NOTICES (core/member_notices.mojo): the RF layout's notice mask of
    #: the last fit (the third metadata word); empty after an import.
    var notices: List[Float64]
    #: the fit loop words of the last fit (FM_BLOCK_FIT_LOOP), [-1, -1] when not asked
    var fit_loop: List[Float64]
    #: FM_BLOCK_FIT_LOOP_MS: [iterations, milliseconds] of the last fit's loop, empty when none was recorded
    var fit_loop_ms: List[Float64]
    #: FM_BLOCK_ENGINE: [0 sequential / 1 parallel_groves], NEW word 9
    var engine_word: List[Float64]
    #: kind 4 (FM_KIND_EMBEDDING, lane M-TREES): RandomTreesEmbedding over the ET layout; its leaf numbering
    #: (`node_col`: each node's output column, `tree_base`: each tree's first node) and width, made at its fit or
    #: import (xtrees/trees_boost_run.mojo `rte_numbering_run`)
    var rte: Bool
    var node_col: List[Int32]
    var tree_base: List[Int32]
    var rte_width: List[Float64]
    #: FM_BLOCK_RTE_EMBEDDING: the last fit_transform's embedding when its caller gave no dst (a RESULT), float64
    #: rte_rows x width; empty otherwise (audit of lane M-TREES)
    var rte_embedding: List[Float64]
    #: THE DECISION PATH (lane w520-s4, FM_QUERY_DECISION_PATH): the last decision_path's CSR words (row starts,
    #: node columns) and the trees' node starts, exported by name right after the call; empty otherwise
    var path_indptr: List[Int64]
    var path_indices: List[Int64]
    var path_nodes: List[Int64]
    #: FM_BLOCK_N_OUTPUTS's word, built at the ask
    var n_outputs_word: List[Float64]
    #: `estimators_`' last exported tree (FM_BLOCK_ESTIMATORS): its spec words, scalars and offsets, built at the ask;
    #: `max_features_`'s word (FM_BLOCK_MAX_FEATURES)
    var est_words: List[Float64]
    var est_scalars: List[Float64]
    var est_offsets: List[Int32]
    var max_features_word: List[Float64]
    #: (lane lack-a2) FM_BLOCK_RTE_FOREST: forest_'s spec words (an ExtraTreesRegressor of the saved form), per ask
    var rte_forest: List[Float64]
    #: (lane parity-classic2) FM_BLOCK_MODEL_SHA: the model digest's 64 hex digits and a NUL, per ask
    var model_sha: List[UInt64]
    var rte_rows: Int
    #: the image the snapshot lives in, and the predict route words
    var key: EntryRef
    var route: Int
    var labels: Bool
    var snapshot: Int
    var release_op: Int
    #: the kept snapshot's bytes as the tree resident counts record them (xtrees/trees_resident_counts.mojo;
    #: wave 5 lane L3c), 0 with no snapshot
    var snapshot_bytes: Int
    #: 1 once the predict route words and snapshot above are built for the
    #: current fit or import (lazily, at the first predict / score; lane
    #: fx-audit, audit-trees F2), read with acquire; `prepare_lock` is the
    #: slot's own lock word for that one build
    var prepared: Int64
    var prepare_lock: Int64
    #: the XF_CAPS word of the member's route image, resolved ONCE at the
    #: state's admission (MEMBER_OP_NEW; lane vdf-scope-trees3); -1 when that
    #: entry call failed (then each use asks the image, as before)
    var caps: Int
    # THE TREE RESIDENT BOUND (wave 7b TREE-D D5, xtrees/trees_resident_lru.mojo): `lru_kept` the prepared route
    # keeps a snapshot listed in the process registry (written by `_prepare` under `prepare_lock`); `lru_pins` the
    # predicts running on it now; `lru_transient` 1 when the registry did not keep it within the bound (released
    # at its last unpin). The registry writes `snapshot`, `snapshot_bytes`, `prepared` and `lru_transient` when it
    # evicts the snapshot (under its lock, never while pinned).
    var lru_kept: Bool
    var lru_pins: Int64
    var lru_transient: Int64
    #: (lane w1101) THE MISSING SIDES (FM_BLOCK_MISSING_LEFT, ensemble/forest_member_flags.mojo): one byte a node, 1 when
    #: a missing value (a NaN in X) goes to the node's left child; stored by a fit whose data held a NaN (`_store_export`)
    #: and imported. Empty for every other fit, whose NaN at a prediction goes by the node moments' rows or the node
    #: counts, the same rule (`_marked_columns`). Its length is the word that says which walk an untested X takes
    var missing: List[UInt8]
    #: THE MISSING TWIN (lane w1101, reshaped by lane w1101b): the handle of the state of this store that holds this
    #: model as a MISSING MODEL (ensemble/missing_side.mojo, THE PREDICTION'S COLUMN WORD: each split node's column word
    #: carries its missing side), built at the first prediction whose X holds a NaN and freed with this state, at its
    #: next fit and at its next import (`_twin_drop`); 0: none yet. `marked`: 1 on such a twin state itself (its
    #: `colid` holds the words; every walk it asks for is the walks' MISSING compile-time form and its rows may hold a
    #: NaN), 0 on every other state
    var twin: Int
    var marked: Int

    def __init__(out self):
        self.classifier = False
        self.et = False
        self.criterion = -1
        self.form = 0
        self.count = 0
        self.fraction = 0.0
        self.bins_image = False
        self.rows_fraction = 0.0
        self.fast = False
        self.groves = False
        self.importances = False
        self.oob = False
        self.ints = List[Int]()
        self.floats = List[Float64]()
        self.bad = List[UInt8]()
        self.fitted = False
        self.features = 0
        self.trees = 0
        self.nodes = 0
        self.outputs = 0
        self.classes = 0
        self.mo = MultiOutputShape()
        self.offsets = List[Int32]()
        self.colid = List[Int32]()
        self.quesval = List[Float32]()
        self.left = List[Int32]()
        self.leaves = List[Float32]()
        self.counts = List[Int32]()
        self.gains = List[UInt64]()
        self.imp_acc = List[UInt64]()
        self.moments = List[Float64]()
        self.tree_i64 = List[List[Int64]]()
        self.tree_f64 = List[List[Float64]]()
        self.tree_impurity_note = String("")
        self.scalars = List[Float64]()
        self.imp = List[Float32]()
        self.tree_imp = List[Float32]()
        self.oob_out = List[Float64]()
        self.oob_score = List[Float64]()
        self.ccp_alphas = List[Float64]()
        self.ccp_impurities = List[Float64]()
        self.oob_rows = 0
        self.oob_cols = 0
        self.notices = List[Float64]()
        self.fit_loop = [-1.0, -1.0]
        self.fit_loop_ms = List[Float64]()
        self.engine_word = List[Float64]()
        self.rte = False
        self.node_col = List[Int32]()
        self.tree_base = List[Int32]()
        self.rte_width = List[Float64]()
        self.rte_embedding = List[Float64]()
        self.path_indptr = List[Int64]()
        self.path_indices = List[Int64]()
        self.path_nodes = List[Int64]()
        self.n_outputs_word = List[Float64]()
        self.est_words = List[Float64]()
        self.est_scalars = List[Float64]()
        self.est_offsets = List[Int32]()
        self.max_features_word = List[Float64]()
        self.rte_rows = 0
        self.rte_forest = List[Float64]()
        self.model_sha = List[UInt64]()
        self.key = entry_ref_unresolved()
        self.route = FOREST_ROUTE_SEQUENTIAL
        self.labels = False
        self.snapshot = 0
        self.release_op = 0
        self.snapshot_bytes = 0
        self.prepared = 0
        self.prepare_lock = 0
        self.caps = -1
        self.lru_kept = False
        self.lru_pins = 0
        self.lru_transient = 0
        self.missing = List[UInt8]()
        self.twin = 0
        self.marked = 0


# The store's SharedSlot version is 5 (names ...MemberStoreV5 in the three member files; wave 5 lane L3c: the slot
# gained `snapshot_bytes` (V4); wave 7b TREE-D D4: `lent` / `lent_addrs` / `lent_counts` (V5); D5: `lru_kept` /
# `lru_pins` / `lru_transient` (V6); lane M-TREES, pass 3: `fit_loop_ms` / `engine_word` and the embedding's `rte`,
# `node_col`, `tree_base`, `rte_width`, with its audit's `rte_embedding` / `rte_rows` (V7: the SharedSlot's version
# argument, so a binary of the older slot layout never shares this store; one bump for the whole unreleased change)).
# V7 / 7 (lane fix-slots, 2026-12-06): lanes M-TREES items 3 / 4 and audit M-TREES moved the layout from the recorded V5 / 6.
# V10 / 10 (lane trees-multioutput, 2026-12-09): the slot gained `mo` (the multi-output classifier's shape); the four
# store names (Forest, ExtraTrees, Tree and the hostent5 check's) moved together. (Every version's layout is recorded in
# tools/ops/hand_numbers_slots.tsv, by tools/ops/check_hand_numbers.py --record-slots.)
# V11 / 11 (lane stores-rest, 2026-12-11): THE STORE below, core/member_store.mojo, the process this file carried as
# ForestMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same refusals,
# same family word), one store per family name as before: generation / live moved from the slot to the store's cell
# (the store became MemberStoreTable[ForestMemberSlot]); the four names (Forest, ExtraTrees, Tree, the hostent5
# check's) moved together again.
# V13 / 13 (2026-12-15): the slot gained `counts` (THE NODE COUNTS, FM_BLOCK_NODE_COUNTS); the four names (Forest,
# ExtraTrees, Tree, the hostent5 check's) and the store's version argument moved together.
# V14 / 14: the slot lost `lent` / `lent_addrs` / `lent_counts` (the borrowed-block import no caller used); the four
# names and the version argument moved together.
# V15 / 15 (lane w520-s4, 2026-12-20): the slot gained `path_indptr` / `path_indices` / `path_nodes` (decision_path) and
# `n_outputs_word`, `est_words` / `est_scalars` / `est_offsets` (estimators_) and `max_features_word`; the four names
# and the version argument moved together.
# V16 / 16 (lane w520-s4a, 2026-12-20): the slot gained `gains` (lazy importances), `moments` (tree_'s node moments,
# FM_BLOCK_NODE_MOMENTS, in the walk), the out-of-bag ExtraTrees words and `tree_i64` / `tree_f64` /
# `tree_impurity_note` (tree_ at its first read); the four names and the version argument moved together. A
# file written before the moments loads; its tree_ raises AttributeError.
# V17 / 17 (lane w665a, 2026-12-22): the slot gained `imp_acc` (THE IMPORTANCE ACCUMULATOR, which a warm start adds to).
# V18 / 18 (lane w707a, 2026-12-22): the slot gained `ccp_alphas` / `ccp_impurities` (cost_complexity_pruning_path); the
# four names and the version argument moved together.
# V19 / 19 (lane w1101, 2026-12-29): the slot gained `missing` (THE MISSING SIDES, FM_BLOCK_MISSING_LEFT) and `twin` /
# `twin_blocks` (THE MISSING TWIN); the four names and the version argument moved together. (Lane w1101b, the same
# unreleased version: `twin_blocks` is `marked`, the same Int word in the same place; the slots' record is taken again.)


struct _ForestStore[name: StaticString]:
    """The member state store of the forest family named `name` (each of the three member files and the hostent5
    check passes its own `_STORE_NAME`): one body, one store per name. tools/ops/check_hand_numbers.py records it per
    site with every name it is instantiated with (the forwarded name is followed to the families' constants).
    Called by a static method on this generic struct (as the old store's `get_or_create_ptr()` was called on its
    generic slot type), each forwarding to `Self.S` (as core/member_store.mojo's `Self.SLOT.get_or_create_ptr()`):
    audit of lane stores-rest, 2026-12-11; was a call through `.S` from outside the struct (a type member reached
    through a generic from outside it, with no precedent in the tree). Each forward is inlined: the call costs what
    `MemberStore`'s own does."""

    comptime S = MemberStore[ForestMemberSlot, Self.name, 19, "forest", _CHUNK, _INDEX_SPAN]

    @staticmethod
    @always_inline
    def mint(var state: ForestMemberSlot) raises -> Int:
        return Self.S.mint(state^)

    @staticmethod
    @always_inline
    def lookup(handle: Int) raises -> Int:
        return Self.S.lookup(handle)

    @staticmethod
    @always_inline
    def release(handle: Int) raises -> ForestMemberSlot:
        return Self.S.release(handle)


comptime _SlotPtr = MutPointer[ForestMemberSlot, MutUntrackedOrigin]


def _mint[name: StaticString](words: _F64P, count: Int) raises -> Int:
    var slots = Int(words[unsafe_offset=_SLOTS_WORD])
    if count != _HEAD + 3 * slots or slots < 3:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a forest member takes " + String(_HEAD) + " words and three per parameter slot")
    if words[unsafe_offset=0] != 0.0 and words[unsafe_offset=0] != 1.0 and words[unsafe_offset=0] != Float64(FM_KIND_EMBEDDING):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown forest member kind")
    if words[unsafe_offset=0] == Float64(FM_KIND_EMBEDDING) and words[unsafe_offset=1] != 1.0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a RandomTreesEmbedding member state takes the ExtraTrees layout (word 1 = 1)")
    if words[unsafe_offset=FM_WORD_IMPORTANCES] != 0.0 and words[unsafe_offset=1] != 0.0:
        raise Error("NotImplementedError: mojolearn: the ExtraTrees fit computes no feature importances")
    if words[unsafe_offset=FM_WORD_OOB] != 0.0 and words[unsafe_offset=FM_WORD_OOB] != 1.0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the forest member's out-of-bag word is 0 or 1")
    # the state is built here, outside the store's lock (a default state: not fitted, no snapshot, not listed in the
    # resident bound, no borrowed blocks, no host route, no out-of-bag words), then minted (core/member_store.mojo)
    var state = ForestMemberSlot()
    state.classifier = words[unsafe_offset=0] == 0.0
    state.rte = words[unsafe_offset=0] == Float64(FM_KIND_EMBEDDING)
    state.et = words[unsafe_offset=1] != 0.0
    state.criterion = Int(words[unsafe_offset=2])
    state.form = Int(words[unsafe_offset=3])
    state.count = Int(words[unsafe_offset=4])
    state.fraction = words[unsafe_offset=5]
    state.bins_image = words[unsafe_offset=6] != 0.0
    state.rows_fraction = words[unsafe_offset=7]
    state.fast = words[unsafe_offset=8] != 0.0
    state.groves = words[unsafe_offset=9] != 0.0
    state.importances = words[unsafe_offset=FM_WORD_IMPORTANCES] != 0.0
    state.oob = words[unsafe_offset=FM_WORD_OOB] != 0.0
    state.ints = List[Int](length=slots, fill=0)
    state.floats = List[Float64](length=slots, fill=0.0)
    state.bad = List[UInt8](length=slots, fill=0)
    for k in range(slots):  # small-loop(slots): about twenty parameter slots, once per state
        state.ints[k] = Int(bitcast[DType.int64](words[unsafe_offset=_HEAD + 3 * k]))
        state.floats[k] = words[unsafe_offset=_HEAD + 3 * k + 1]
        state.bad[k] = UInt8(1) if words[unsafe_offset=_HEAD + 3 * k + 2] != 0.0 else UInt8(0)
    state.engine_word = [1.0 if state.groves else 0.0]
    return _ForestStore[name].mint(state^)


def _model_addresses(slot: _SlotPtr, extra: Int = 0) -> List[Int]:
    """The five model arrays' addresses [offsets, colid, quesval, left_child, leaves]: the slot's own Lists. The
    same one small List every caller built before. `extra`: room for that many more words the caller appends
    (`_host_vote` appends x and dst per predict, so one allocation serves the call)."""
    var model = List[Int](capacity=5 + extra)
    model.append(Int(slot[].offsets.unsafe_ptr()))
    model.append(Int(slot[].colid.unsafe_ptr()))
    model.append(Int(slot[].quesval.unsafe_ptr()))
    model.append(Int(slot[].left.unsafe_ptr()))
    model.append(Int(slot[].leaves.unsafe_ptr()))
    return model^


def _model_count(slot: _SlotPtr, index: Int) -> Int:
    """The word count of model array `index` (0 .. 4)."""
    if index == 0:
        return len(slot[].offsets)
    if index == 1:
        return len(slot[].colid)
    if index == 2:
        return len(slot[].quesval)
    if index == 3:
        return len(slot[].left)
    return len(slot[].leaves)


def _clear_oob(slot: _SlotPtr):
    slot[].oob_out = List[Float64]()
    slot[].oob_score = List[Float64]()
    slot[].oob_rows = 0
    slot[].oob_cols = 0


def _release_snapshot(slot: _SlotPtr):
    """The slot's snapshot back to its image (non-raising: free and refit)."""
    # THE TREE RESIDENT BOUND: a listed snapshot's handle comes back from the registry unless it evicted (and
    # released) it already; an unlisted one (its registration failed) is the slot's own, as before.
    var handle = slot[].snapshot
    if slot[].lru_kept:
        slot[].lru_kept = False
        try:
            handle = trees_lru_drop(Int(Pointer(to=slot[].snapshot)))
        except:
            handle = 0
    var bytes = slot[].snapshot_bytes
    slot[].snapshot = 0
    slot[].snapshot_bytes = 0
    slot[].lru_transient = 0
    if handle == 0:
        return
    trees_resident_released(bytes)
    try:
        xf_snapshot_release(slot[].key, slot[].release_op, handle)
    except:
        pass


def _release_victims(victims: List[TreesLruVictim]):
    """Snapshots the registry evicted (THE TREE RESIDENT BOUND; every one of this family group): released through
    their image entries and counted, after the registry's lock (non-raising)."""
    for i in range(len(victims)):  # small-loop(victims: the evictions of one build, usually none)
        trees_resident_released(victims[i].bytes)
        try:
            xf_snapshot_release(victims[i].key, victims[i].release_op, victims[i].handle)
        except:
            pass


def _let_go(slot: _SlotPtr):
    """The end of one predict's pin on the slot's snapshot (`_hold`): an atomic decrement; a transient snapshot's
    last unpin releases it."""
    try:
        var victims = trees_lru_unpin(Int(Pointer(to=slot[].snapshot)), Int(Pointer(to=slot[].lru_pins)),
                                      Int(Pointer(to=slot[].lru_transient)))
        _release_victims(victims)
    except:
        pass


def _dense(view: MemberMatrix, dtype: Int, what: String, estimator: String) raises:
    if not view.dense_host(dtype):
        var words = String("float32") if dtype == MEMBER_F32 else String("int32")
        raise Error("TypeError: a " + estimator + " member reads " + what + " as a dense host " + words + " view")


def _cast_codes(src: Int, dst: Int, rows: Int):
    """int32 class codes to the float32 codes the ET classifier reads
    (`codes.astype('<f4')`), split over the host workers."""
    var tasks = host_predict_task_count_work(rows, rows)
    var chunk = host_predict_chunk(rows, tasks)
    var source = _I32P(unsafe_from_address=src)
    var target = _F32P(unsafe_from_address=dst)

    def task(unit: Int) {imm source, imm target, imm chunk, imm rows}:
        for i in range(unit * chunk, min((unit + 1) * chunk, rows)):  # native data loop (one host task's rows)
            target[unsafe_offset=i] = Float32(source[unsafe_offset=i])

    host_parallelize(task, tasks)


def _widen_proba(src: Int, dst: Int, words: Int):
    """parity-main G14: an ExtraTrees classifier's float32 probabilities widened exactly into the caller's float64
    buffer, origin/main's public dtype (python/mojolearn/_forest_host.py:208-212: 'extra-trees probabilities as
    float64'; the old door's one cast pass), split over the host workers. Once per predict_proba of a float64 dst."""
    var tasks = host_predict_task_count_work(words, words)
    var chunk = host_predict_chunk(words, tasks)
    var source = _F32P(unsafe_from_address=src)
    var target = _F64P(unsafe_from_address=dst)

    def task(unit: Int) {imm source, imm target, imm chunk, imm words}:
        for i in range(unit * chunk, min((unit + 1) * chunk, words)):  # native data loop (one host task's words)
            target[unsafe_offset=i] = Float64(source[unsafe_offset=i])

    host_parallelize(task, tasks)


def _column_major(src: Int, dst: Int, rows: Int, cols: Int):
    """The float32 rows x cols matrix at `src` (row-major) as its
    column-major copy at `dst` (the estimator's `order="F"` copy), split
    over the host workers by rows."""
    var tasks = host_predict_task_count_work(rows, rows * cols)
    var chunk = host_predict_chunk(rows, tasks)
    var source = _F32P(unsafe_from_address=src)
    var target = _F32P(unsafe_from_address=dst)

    def task(unit: Int) {imm source, imm target, imm chunk, imm rows, imm cols}:
        for i in range(unit * chunk, min((unit + 1) * chunk, rows)):  # native data loop (one host task's rows)
            for c in range(cols):  # native data loop (one row's columns)
                target[unsafe_offset=c * rows + i] = source[unsafe_offset=i * cols + c]

    host_parallelize(task, tasks)


def _largest(src: Int, rows: Int) -> Float64:
    """The largest of `rows` float32 weights (the estimator's
    `reduce_stat` max): per-task maxima, then their max (any order gives
    the same value). `rows` >= 1."""
    var tasks = host_predict_task_count_work(rows, rows)
    var chunk = host_predict_chunk(rows, tasks)
    var source = _F32P(unsafe_from_address=src)
    var tops = List[Float32](length=max(tasks, 1), fill=source[unsafe_offset=0])
    var top_words = _F32P(unsafe_from_address=Int(tops.unsafe_ptr()))

    def task(unit: Int) {imm source, imm top_words, imm chunk, imm rows}:
        var first = unit * chunk
        var last = min(first + chunk, rows)
        if first >= last:
            return
        var top = source[unsafe_offset=first]
        for i in range(first + 1, last):  # native data loop (one host task's rows)
            if source[unsafe_offset=i] > top:
                top = source[unsafe_offset=i]
        top_words[unsafe_offset=unit] = top

    host_parallelize(task, tasks)
    var best = tops[0]
    for t in range(1, len(tops)):  # small-loop(tasks): one maximum per host task
        if tops[t] > best:
            best = tops[t]
    return Float64(best)


def _argmax_rows[wide: Bool = False](src: Int, dst: Int, rows: Int, width: Int):
    """The first-max column of each row of the float32 votes at `src` as
    int32 codes at `dst` (`wide`: int64 codes, the dtype the estimator's
    `trees_argmax_rows` wrote), split over the host workers."""
    var tasks = host_predict_task_count_work(rows, rows * width)
    var chunk = host_predict_chunk(rows, tasks)
    var votes = _F32P(unsafe_from_address=src)
    var codes = _I32P(unsafe_from_address=dst)
    var wide_codes = _I64P(unsafe_from_address=dst)

    def task(unit: Int) {imm votes, imm codes, imm wide_codes, imm chunk, imm rows, imm width}:
        for i in range(unit * chunk, min((unit + 1) * chunk, rows)):  # native data loop (one host task's rows)
            var best = 0
            for c in range(1, width):  # native data loop (one row's classes)
                if votes[unsafe_offset=i * width + c] > votes[unsafe_offset=i * width + best]:
                    best = c
            comptime if wide:
                wide_codes[unsafe_offset=i] = Int64(best)
            else:
                codes[unsafe_offset=i] = Int32(best)

    host_parallelize(task, tasks)


def _widen_codes(src: Int, dst: Int, rows: Int):
    """The int32 class codes at `src` as int64 codes at `dst`, split over the host workers (lane LOOP-TREES: the
    fused-labels route's MEMBER_I64 widening was one serial pass over the rows)."""
    var tasks = host_predict_task_count_work(rows, rows)
    var chunk = host_predict_chunk(rows, tasks)
    var narrow = _I32P(unsafe_from_address=src)
    var wide = _I64P(unsafe_from_address=dst)

    def task(unit: Int) {imm narrow, imm wide, imm chunk, imm rows}:
        for i in range(unit * chunk, min((unit + 1) * chunk, rows)):  # native data loop (one host task's rows)
            wide[unsafe_offset=i] = Int64(narrow[unsafe_offset=i])

    host_parallelize(task, tasks)


def _count_equal(left: Int, right: Int, rows: Int) -> Int:
    """The rows where two int32 code vectors agree: per-task counts, summed
    in task order (an integer count: any order gives the same value)."""
    var tasks = host_predict_task_count_work(rows, rows)
    var chunk = host_predict_chunk(rows, tasks)
    var counts = List[Int](length=max(tasks, 1), fill=0)
    var a = _I32P(unsafe_from_address=left)
    var b = _I32P(unsafe_from_address=right)
    var sums = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(counts.unsafe_ptr()))

    def task(unit: Int) {imm a, imm b, imm sums, imm chunk, imm rows}:
        var hits = 0
        for i in range(unit * chunk, min((unit + 1) * chunk, rows)):  # native data loop (one host task's rows)
            if a[unsafe_offset=i] == b[unsafe_offset=i]:
                hits += 1
        sums[unsafe_offset=unit] = hits

    host_parallelize(task, tasks)
    var total = 0
    for t in range(len(counts)):  # small-loop(tasks): one count per host task
        total += counts[t]
    return total


def _prepare(slot: _SlotPtr, key: EntryRef) raises:
    """The predict route of the fitted state on the image `key` (the
    estimator's own `ForestState` rule) and, off the sequential route, its
    snapshot, owned by the slot. THE SAVED-MODEL HOST ROUTE (wave 4h): the
    host tree door's grove snapshot on the forest host entry when the saved
    engine is parallel_groves (its `host_tree_groves`, moved unchanged:
    built at the first predict, the same five arrays and words), else
    nothing (the door's sequential vote prepares nothing).
    THE KEPT WORD ON A REBUILD (w7 round 3 R3-TREE): `lru_kept` is written once, with its final value, never
    cleared first. A rebuild after an eviction runs while another predict may have read `prepared` 1 just before
    the eviction and is about to read `lru_kept` in `_hold`: a transient False there made that predict run the
    snapshot kernel unpinned on handle 0 or on this build's handle (released at its transient unpin)."""
    var caps = _slot_caps(slot, key)
    var state = ForestState(key, 0, caps, slot[].fast, slot[].groves, slot[].features, slot[].trees, slot[].outputs)
    slot[].key = key
    slot[].route = state.route
    slot[].labels = slot[].classifier and forest_labels_route(state)
    if state.route == FOREST_ROUTE_SEQUENTIAL:
        slot[].lru_kept = False
        return
    var model = _model_addresses(slot)
    # (lane w1101b) THE MISSING TWIN's snapshot is a MISSING snapshot (`slot.marked`; False for every other state,
    # whose requests are the ones they were)
    if state.route == FOREST_ROUTE_STRICT:
        slot[].snapshot = xf_strict_prepare(key, model, slot[].features, slot[].trees, slot[].outputs,
            slot[].marked != 0)
        slot[].release_op = XF_STRICT_RELEASE
    else:
        slot[].snapshot = xf_resident_prepare(key, model, slot[].features, slot[].trees, slot[].outputs,
            state.ordered, slot[].marked != 0)
        slot[].release_op = XF_RESIDENT_RELEASE
    if slot[].snapshot != 0:
        # The tree resident counts (wave 5 lane L3c): the table's bytes of a forest snapshot, the five flat
        # arrays at 4 bytes an item (core/forest_predict_run.mojo `forest_snapshot_prepare` at f2ed0dbf1e).
        slot[].snapshot_bytes = 4 * ((slot[].trees + 1) + 3 * slot[].nodes + slot[].nodes * slot[].outputs)
        trees_resident_built(slot[].snapshot_bytes)
        # THE TREE RESIDENT BOUND (wave 7b D5): listed in the process registry, PINNED for the builder (so no other
        # build evicts it before the caller's `prepared` store), within the old table's bound per image (the
        # evicted ones, other states of this family group, are released here, after the registry's lock).
        var victims = List[TreesLruVictim]()
        try:
            victims = trees_lru_register(trees_lru_image(TREES_LRU_ET if slot[].et else TREES_LRU_RF, key),
                key, slot[].release_op, slot[].snapshot, slot[].snapshot_bytes, Int(Pointer(to=slot[].snapshot)),
                Int(Pointer(to=slot[].snapshot_bytes)), Int(Pointer(to=slot[].prepared)),
                Int(Pointer(to=slot[].lru_pins)), Int(Pointer(to=slot[].lru_transient)), True)
        except error:
            slot[].lru_kept = False  # unlisted: the slot's own snapshot (`_release_snapshot` releases it)
            raise error^
        slot[].lru_kept = True
        _release_victims(victims)
    else:
        slot[].lru_kept = False


def _unprepared(slot: _SlotPtr, key: EntryRef):
    # A new fit or import: the route words wait for the first predict on
    # `key` (`_ensure_prepared`). Called after `_release_snapshot`, with the
    # state owned by the fitting caller (no predict runs concurrently).
    slot[].key = key
    slot[].route = FOREST_ROUTE_SEQUENTIAL
    slot[].labels = False
    slot[].prepared = 0


def _hold(slot: _SlotPtr) raises -> Bool:
    """`_ensure_prepared` for a caller that reads the snapshot (THE TREE RESIDENT BOUND): True when the slot's
    snapshot is pinned for this caller (it calls `_let_go` after its kernel), False when the route keeps none
    (the sequential walk, the saved-model host route: no lock, as their old routes took none). A kept route costs
    one registry lock per call (`trees_lru_use`, the old table's find-and-pin); a snapshot evicted since is built
    again here (the old table's re-upload at the next predict)."""
    var flag = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=slot[].prepared)))
    while True:  # driver-loop: a build retried only after an eviction raced this call (rare)
        if Atomic.load[ordering=Ordering.ACQUIRE](flag) != 0:
            if not slot[].lru_kept:
                return False
            if trees_lru_use(Int(Pointer(to=slot[].snapshot))):
                return True
            # Evicted since the flag was read: the registry set it to 0 under its lock; build again.
            continue
        var lock = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=slot[].prepare_lock)))
        var built = False
        var kept = False
        shared_slot_lock(lock)
        try:
            if Atomic.load[ordering=Ordering.ACQUIRE](flag) == 0:
                var key = slot[].key  # a copy: `_prepare` writes the slot's own word
                _prepare(slot, key)  # a kept snapshot is registered pinned for this caller
                kept = slot[].lru_kept
                Atomic.store[ordering=Ordering.RELEASE](flag, Int64(1))
                built = True
        finally:
            shared_slot_unlock(lock)
        if built:
            return kept


def _ensure_prepared(slot: _SlotPtr) raises:
    """The predict route and snapshot of the fitted state, built at its
    first predict / predict_proba / score (as the estimator's own predict
    door builds it, bindings/forest_predict_run.mojo), never at fit: a state
    only fitted and published or freed (bagging on a device route, RFE steps,
    freed stacking fits) uploads nothing. After the first call: one acquire
    load. Concurrent first predicts on one state build it once (the slot's
    own lock word)."""
    var flag = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=slot[].prepared)))
    if Atomic.load[ordering=Ordering.ACQUIRE](flag) != 0:
        return
    var lock = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=slot[].prepare_lock)))
    var built = False
    shared_slot_lock(lock)
    try:
        if Atomic.load[ordering=Ordering.ACQUIRE](flag) == 0:
            var key = slot[].key  # a copy: `_prepare` writes the slot's own word
            _prepare(slot, key)
            built = slot[].lru_kept
            Atomic.store[ordering=Ordering.RELEASE](flag, Int64(1))
    finally:
        shared_slot_unlock(lock)
    if built:
        # THE TREE RESIDENT BOUND: the build's pin is this route-only caller's; dropped at once.
        _let_go(slot)


def _scalars(slot: _SlotPtr, meta: List[Int]):
    slot[].scalars = List[Float64](length=6 + len(meta), fill=0.0)
    slot[].scalars[0] = Float64(slot[].features)
    slot[].scalars[1] = Float64(slot[].trees)
    slot[].scalars[2] = Float64(slot[].nodes)
    slot[].scalars[3] = Float64(slot[].outputs)
    slot[].scalars[4] = Float64(slot[].classes)
    slot[].scalars[5] = Float64(len(meta))
    for k in range(len(meta)):  # small-loop(meta): at most XF_META_MAX export metadata words
        slot[].scalars[6 + k] = Float64(meta[k])


struct _FoldRows(Movable):
    """The fit's rows under `call.row_index` (lane vdf-scope-trees): `n`
    rows, `index` the address of their int64 numbers (the call's own, or
    `wide`, the int32 index widened), and `store_id` the slot of the whole X
    in the image's device store (-1: the rows are gathered on the host)."""
    var n: Int
    var index: Int
    var store_id: Int
    var wide: List[Int64]

    def __init__(out self):
        self.n = 0
        self.index = 0
        self.store_id = -1
        self.wide = List[Int64]()


def _dev_rows_route(call: MutPointer[MemberCall, MutUntrackedOrigin]) -> Bool:
    """The route's image keeps a device store, fits its rows and predicts
    them (XF_CAP_DEV_ROWS: the RandomForest and ExtraTrees GPU images). One
    entry call: asked by MEMBER_OP_CAPABILITIES without a state (once per
    member class) and at a state's admission (`_admit_caps`); a fit or a
    prediction reads the slot's word (`_slot_dev_rows`)."""
    try:
        return (xf_caps(call[].route.entry) & XF_CAP_DEV_ROWS) != 0
    except:
        return False


def _route_entry(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin]) -> EntryRef:
    """THE RANDOM-SPLITTER TREE (lane M-TREES, pass 3): the forest entry this state fits, imports and predicts on.
    A Tree state whose NEW words are the ET layout (a splitter='random' DecisionTree made by name: core/tree_schema.mojo)
    runs on the route's `second`, the ExtraTrees image's forest entry (core/member_route_rows_fam2c.mojo
    `tree_route_row`), as the Python door's inner one-tree ExtraTrees estimator runs on its own route. Every other
    state (every route without a second: Forest, ExtraTrees, the Python doors' routes) runs on `route.entry`, as
    before. Two compares, once per fit, import and admission (a predict reads the slot's kept key)."""
    if slot[].et and call[].route.has_second:
        return call[].route.second
    return call[].route.entry


def _admit_caps(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin]):
    """The route image's XF_CAPS word, resolved ONCE per member state at its
    admission (MEMBER_OP_NEW; lane vdf-scope-trees3). Before, every predict,
    predict_proba and score under a row index asked the image again
    (`_scope_rows_route`), and every fit once more for the device scan.
    The state's own entry (`_route_entry`: a random-splitter tree's is the ExtraTrees image's)."""
    try:
        slot[].caps = xf_caps(_route_entry(slot, call))
    except:
        slot[].caps = -1


def _slot_caps(slot: _SlotPtr, key: EntryRef) raises -> Int:
    """The slot's admitted XF_CAPS word; an image that did not answer at
    admission is asked now (its refusal raises here, as before)."""
    if slot[].caps >= 0:
        return slot[].caps
    return xf_caps(key)


def _slot_dev_rows(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin]) -> Bool:
    """`_dev_rows_route` from the slot's admitted word (no entry call)."""
    if slot[].caps >= 0:
        return (slot[].caps & XF_CAP_DEV_ROWS) != 0
    try:
        return (xf_caps(_route_entry(slot, call)) & XF_CAP_DEV_ROWS) != 0
    except:
        return False


def _index_bad(index: Int, n: Int, base_rows: Int) -> Int:
    """The int64 row numbers outside 0 .. base_rows - 1, counted in row
    tasks across the host's cores (any order gives the same count)."""
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)
    var counts = List[Int](length=max(tasks, 1), fill=0)
    var ids = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=index)
    var sums = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(counts.unsafe_ptr()))

    def task(unit: Int) {imm ids, imm sums, imm chunk, imm n, imm base_rows}:
        var bad = 0
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # native data loop (one host task's rows)
            var r = Int(ids[unsafe_offset=i])
            if r < 0 or r >= base_rows:
                bad += 1
        sums[unsafe_offset=unit] = bad
    host_parallelize(task, tasks)
    var total = 0
    for t in range(len(counts)):  # small-loop(tasks): one count per host task
        total += counts[t]
    return total


def _take_rows_f32(src: Int, index: Int, n: Int, width: Int, dst: Int):
    """Rows `index` (int64, `n` of them) of the float32 rows x `width`
    matrix at `src` into `dst`, in row tasks across the host's cores (a byte
    copy: the bytes the caller's own gather writes)."""
    var tasks = host_predict_task_count_work(n, n * width)
    var chunk = host_predict_chunk(n, tasks)
    var source = _F32P(unsafe_from_address=src)
    var target = _F32P(unsafe_from_address=dst)
    var ids = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=index)

    def task(unit: Int) {imm source, imm target, imm ids, imm chunk, imm n, imm width}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # native data loop (one host task's rows)
            var r = Int(ids[unsafe_offset=i])
            for c in range(width):  # native data loop (one row's columns)
                target[unsafe_offset=i * width + c] = source[unsafe_offset=r * width + c]
    host_parallelize(task, tasks)


def _take_rows_i32(src: Int, index: Int, n: Int, dst: Int):
    """Rows `index` of the int32 column at `src` into `dst` (row tasks)."""
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)
    var source = _I32P(unsafe_from_address=src)
    var target = _I32P(unsafe_from_address=dst)
    var ids = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=index)

    def task(unit: Int) {imm source, imm target, imm ids, imm chunk, imm n}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # native data loop (one host task's rows)
            target[unsafe_offset=i] = source[unsafe_offset=Int(ids[unsafe_offset=i])]
    host_parallelize(task, tasks)


def _take_rows_i32_wide(src: Int, index: Int, n: Int, width: Int, dst: Int):
    """Rows `index` of the int32 rows x `width` matrix at `src` (row-major) into `dst`, in row tasks (lane
    trees-multioutput: a multi-output fold's codes)."""
    var tasks = host_predict_task_count_work(n, n * width)
    var chunk = host_predict_chunk(n, tasks)
    var source = _I32P(unsafe_from_address=src)
    var target = _I32P(unsafe_from_address=dst)
    var ids = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=index)

    def task(unit: Int) {imm source, imm target, imm ids, imm chunk, imm n, imm width}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # native data loop (one host task's rows)
            var r = Int(ids[unsafe_offset=i])
            for c in range(width):  # native data loop (one row's outputs)
                target[unsafe_offset=i * width + c] = source[unsafe_offset=r * width + c]
    host_parallelize(task, tasks)


def _multi_output_fit_shape(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin], estimator: String,
                            class_weighted: Bool) raises -> MultiOutputShape:
    """THE MULTI-OUTPUT CLASSIFIER's admission (lane trees-multioutput), once per fit of a y of several columns: the
    kinds that fit it (every forest and tree classifier: the RF layout's, and lane trees-multi2's ExtraTreesClassifier / DecisionTreeClassifier
    splitter='random' through the ExtraTrees builder's multi-output passes, within the same bound); then the shape and its capacity refusals
    (ensemble/forest_multi_output.mojo `multi_output_admit`)."""
    var name = _public_name(slot, estimator)
    # audit trees-multi2 B: the ExtraTrees builder takes the same n_outputs x stride bound as the RF builder
    # (multi_output_admit's MULTI_OUTPUT_PLANES_MAX; its WIDE passes above its 32 per-thread slots), so the one
    # capacity refusal of multi_output_admit covers both
    var shape = multi_output_admit(call[].y.cols, call[].class_counts, name)
    if slot[].oob and shape.stride > 2:
        # scikit-learn's BaseForest.fit (lane trees-multi2): the OOB estimates take a multilabel-indicator y (every
        # output of at most two classes) and refuse a multiclass-multioutput one, in its words
        raise Error("ValueError: The type of target cannot be used to compute OOB estimates. Got "
            + "multiclass-multioutput while only the following are supported: continuous, continuous-multioutput, "
            + "binary, multiclass, multilabel-indicator.")
    return shape^


def _multi_output_reg_targets(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin],
                              estimator: String) raises -> Int:
    """THE MULTI-OUTPUT REGRESSOR's admission (lane trees-multi2), once per fit of a y of several columns: the
    target count, within the builder's leaf planes (ensemble/forest_multi_output.mojo MULTI_OUTPUT_PLANES_MAX, the
    classifier's cap); every tree and forest regressor fits it (the RF layout's RandomForestRegressor /
    DecisionTreeRegressor, and since audit trees-multi2 ExtraTreesRegressor / splitter='random' on the ExtraTrees
    builder)."""
    var name = _public_name(slot, estimator)
    # audit trees-multi2: ExtraTreesRegressor / splitter='random' fit several targets on the ExtraTrees builder (its
    # multi-output regression passes, extratrees/impl/decisiontree/batched_levelalgo/builder.mojo
    # `upload_dataset_targets_multi`); the refusal that stood here is gone
    var targets = call[].y.cols
    if targets > MULTI_OUTPUT_PLANES_MAX:
        raise Error("ValueError: mojolearn: a multi-output " + name + " holds " + String(targets) + " target values "
            + "per leaf; the tree builder's leaf holds at most " + String(MULTI_OUTPUT_PLANES_MAX) + ". Use "
            + "MultiOutputRegressor(" + name + "(...)), one model per target")
    return targets


def _row_numbers(call: MutPointer[MemberCall, MutUntrackedOrigin], estimator: String,
                 mut wide: List[Int64]) raises -> Int:
    """The address of the call's row index as int64 numbers (an int32 index
    widened into `wide` across the host's cores), checked in range of X."""
    var given = call[].row_index
    if given.cols != 1 or given.home != MEMBER_HOME_HOST:
        raise Error("TypeError: a " + estimator + " member reads its row index as one host int32 or int64 column")
    var index = 0
    if given.dense_host(MEMBER_I64):
        index = given.data
    elif given.dense_host(MEMBER_I32):
        wide = List[Int64](unsafe_uninit_length=given.rows)
        host_widen_index_i64(given.data, Int(wide.unsafe_ptr()), given.rows)
        index = Int(wide.unsafe_ptr())
    else:
        raise Error("TypeError: a " + estimator + " member reads its row index as one host int32 or int64 column")
    if _index_bad(index, given.rows, call[].x.rows) != 0:
        raise Error("IndexError: a row index of the " + estimator + " member is outside X")
    return index


def _fold_rows(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin], estimator: String,
               host_only: Bool = False) raises -> _FoldRows:
    """THE FOLD ROWS of a fit (`_fit`): the row numbers and, under a
    resident scope with a pin on a route whose image keeps a device store,
    the store slot of the WHOLE X, put once per scope through the scope's
    cache of this family (bindings/arena_cache_run.mojo
    `arena_scope_store_put`; THE PIN RULE: `pin_kept` is written the moment
    the cache took the reference, before anything after it can raise).
    `host_only` (lane trees-multioutput: a multi-output fit): the rows are
    gathered on the host, no store slot."""
    var fold = _FoldRows()
    fold.n = call[].row_index.rows
    fold.index = _row_numbers(call, estimator, fold.wide)
    if not host_only and call[].scope != MEMBER_SCOPE_NONE and call[].pin != 0 and _slot_dev_rows(slot, call):
        fold.store_id = _scope_store_id(slot, call)
    return fold^


def _scope_store_id(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin]) raises -> Int:
    """The store slot of the WHOLE X in the image's device store, put once
    per scope through the scope's cache of this family (a hit after the
    first put: a fold's fit and its predictions share it). THE PIN RULE:
    `pin_kept` is written the moment the cache took the reference, before
    anything after it can raise."""
    var family = FOREST_TABLE_ET if slot[].et else FOREST_TABLE_RF
    var prefix = String(FOREST_STORE_PREFIX_ET) if slot[].et else String(FOREST_STORE_PREFIX_RF)
    var store = forest_store_transport_ref(family, call[].route.mode, call[].route.vendor)
    var put = arena_scope_store_put(call[].scope, store, prefix, call[].x.data,
                                    call[].x.rows * call[].x.cols, call[].pin)
    if put.pinned:
        call[].pin_kept = call[].pin
    return put.store_id


def _scope_y_word(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin]) raises -> Int:
    """THE PER-INPUT PINS for the fit's labels (lane vdf2-tail2;
    core/member_abi.mojo `MemberCall.y_pin`): the WHOLE base's labels (one
    4-byte word a row: the classifier's int32 codes or the regressor's
    float32 targets) put once per scope into the image's device store under
    the labels' own token, through the scope's cache of this family (a hit
    after the first put: every fold's fit shares it); their store slot as a
    NEGATIVE label word (THE FOLD X WORD numbering), which the image's
    XF_FIT_ROWS body takes rows of on the device (core/mojolearn_rf_run.mojo
    `rf_store_rows_y`, extratrees/mojolearn_trees_run.mojo
    `et_store_take_column`). THE PIN RULE: `y_pin_kept` is written the moment
    the cache took the reference."""
    var family = FOREST_TABLE_ET if slot[].et else FOREST_TABLE_RF
    var prefix = String(FOREST_STORE_PREFIX_ET) if slot[].et else String(FOREST_STORE_PREFIX_RF)
    var store = forest_store_transport_ref(family, call[].route.mode, call[].route.vendor)
    var put = arena_scope_store_put(call[].scope, store, prefix, call[].y.data, call[].y.rows, call[].y_pin)
    if put.pinned:
        call[].y_pin_kept = call[].y_pin
    return fold_x_word(put.store_id)


def _scope_w_word(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin]) raises -> Int:
    """`_scope_y_word` for the sample weights under their own token
    (`MemberCall.weights_pin`; the RF image's XF_FIT_ROWS body takes their
    rows on the device, core/mojolearn_rf_run.mojo `_rf_weights_into`)."""
    var store = forest_store_transport_ref(FOREST_TABLE_RF, call[].route.mode, call[].route.vendor)
    var put = arena_scope_store_put(call[].scope, store, String(FOREST_STORE_PREFIX_RF), call[].weights.data,
                                    call[].weights.rows, call[].weights_pin)
    if put.pinned:
        call[].weights_pin_kept = call[].weights_pin
    return fold_x_word(put.store_id)


def _largest_rows(src: Int, index: Int, rows: Int) -> Float64:
    """`_largest` over the base's float32 weights at the fold's `rows` int64
    row numbers `index` (lane vdf2-tail2: the weights stay in the store on
    the device route, so the max reads them through the index; no gather,
    per-task maxima as `_largest`). `rows` >= 1."""
    var tasks = host_predict_task_count_work(rows, rows)
    var chunk = host_predict_chunk(rows, tasks)
    var source = _F32P(unsafe_from_address=src)
    var ids = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=index)
    var tops = List[Float32](length=max(tasks, 1), fill=source[unsafe_offset=Int(ids[unsafe_offset=0])])
    var top_words = _F32P(unsafe_from_address=Int(tops.unsafe_ptr()))

    def task(unit: Int) {imm source, imm ids, imm top_words, imm chunk, imm rows}:
        var first = unit * chunk
        var last = min(first + chunk, rows)
        if first >= last:
            return
        var top = source[unsafe_offset=Int(ids[unsafe_offset=first])]
        for i in range(first + 1, last):  # native data loop (one host task's fold rows)
            var v = source[unsafe_offset=Int(ids[unsafe_offset=i])]
            if v > top:
                top = v
        top_words[unsafe_offset=unit] = top

    host_parallelize(task, tasks)
    var best = tops[0]
    for t in range(1, len(tops)):  # small-loop(host tasks: one maximum each)
        if tops[t] > best:
            best = tops[t]
    _ = tops^
    return Float64(best)


struct _Query(Movable):
    """A predict / score X (lane vdf-scope-trees2a): `x` its view (`data`
    0 when the rows stay on the device), and under `call.row_index` the
    int64 row numbers `index` (the call's own, or `wide`, the int32 index
    widened) with either `store_id`, the image's store slot of the WHOLE X
    whose rows the snapshot takes on the device, or -1 and `x_fold`, the
    rows gathered on the host."""
    var x: MemberMatrix
    var store_id: Int
    var index: Int
    var x_fold: List[Float32]
    var wide: List[Int64]

    def __init__(out self, x: MemberMatrix):
        self.x = x
        self.store_id = -1
        self.index = 0
        self.x_fold = List[Float32]()
        self.wide = List[Int64]()


def _scope_rows_route(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin]) raises -> Bool:
    """A prediction reads the fold's rows on the device: a resident scope
    with a pin, an image with a device store, and the state's resident
    snapshot route (the sequential and strict routes take a host X)."""
    if call[].scope == MEMBER_SCOPE_NONE or call[].pin == 0 or not _slot_dev_rows(slot, call):
        return False
    _ensure_prepared(slot)
    return slot[].route != FOREST_ROUTE_SEQUENTIAL and slot[].route != FOREST_ROUTE_STRICT


def _query_handoff(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin], estimator: String) raises -> _Query:
    """THE DEVICE HAND-OFF's X of a prediction or a score (lane w830; core/member_abi.mojo): the slot's fold word, which
    the resident snapshot copies device to device where it uploads a host X (ensemble/forest_inference_model.mojo) and
    tests there. The sequential and strict routes walk host rows (no GPU image takes them): the rows are read back once,
    counted."""
    var x = call[].x
    if call[].row_index.rows > 0:
        raise Error("TypeError: a " + estimator + " member reads a hand-off X whole (no row index)")
    if x.dtype != MEMBER_F32 or x.stride != x.cols or x.offset != 0 or x.rows <= 0:
        raise Error("TypeError: a " + estimator + " member reads a hand-off X as float32 rows")
    _ensure_prepared(slot)
    var q = _Query(MemberMatrix(member_x_word(x), x.rows, x.cols, MEMBER_F32))
    if slot[].route == FOREST_ROUTE_SEQUENTIAL or slot[].route == FOREST_ROUTE_STRICT:
        q.x_fold = List[Float32](length=x.rows * x.cols, fill=0.0)
        member_handoff_read_view(call[].route, x, Int(q.x_fold.unsafe_ptr()))
        call[].crossed += 1
        q.x = MemberMatrix(Int(q.x_fold.unsafe_ptr()), x.rows, x.cols, MEMBER_F32)
    return q^


def _query_rows(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin], estimator: String) raises -> _Query:
    """A predict / score X: the call's own view, or under `call.row_index`
    its rows: kept on the device under a resident scope (`_scope_rows_route`:
    the snapshot takes them out of the image's store, XF_RESIDENT_ROWS), else
    gathered across the host's cores."""
    if call[].column_index.rows > 0:
        raise Error("TypeError: a " + estimator + " member reads every column (no column index)")
    if member_is_handoff(call[].x):
        return _query_handoff(slot, call, estimator)
    _dense(call[].x, MEMBER_F32, "X", estimator)
    var q = _Query(call[].x)
    if call[].row_index.rows == 0:
        return q^
    var n = call[].row_index.rows
    var cols = call[].x.cols
    q.index = _row_numbers(call, estimator, q.wide)
    if _scope_rows_route(slot, call):
        q.store_id = _scope_store_id(slot, call)
        q.x = MemberMatrix(0, n, cols, MEMBER_F32)
        return q^
    q.x_fold = List[Float32](length=n * cols, fill=0.0)
    _take_rows_f32(call[].x.data, q.index, n, cols, Int(q.x_fold.unsafe_ptr()))
    q.x = MemberMatrix(Int(q.x_fold.unsafe_ptr()), n, cols, MEMBER_F32)
    return q^


def _store_export(slot: _SlotPtr, key: EntryRef, handle: Int, cols: Int, classes: Int) raises -> Bool:
    """Answers whether the fit's X held a missing value (lane w1101: the image wrote the missing sides itself).
    The fit's export into the slot's five model arrays (XF_EXPORT_SIZES / XF_EXPORT_INTO), its shape words,
    scalars and notices; the export handle released on every
    path. Moved unchanged out of `_fit` (lane M-TREES: RandomTreesEmbedding's fit, `_rte_fit`, stores its forest the
    same way); once per fit. The node counts are asked for as the export's sixth array by every fit (THE NODE
    COUNTS): the image writes each node's training row count, or, for a fit over its weighted objective, each node's
    summed row weights in the fit's fixed-point weight units (was not asked for a fit with row weights, whose state
    kept none; the `keep_counts` argument that said so is gone)."""
    var saw_missing = False
    try:
        var sizes = xf_export_sizes(key, handle)
        var counts = forest_export_counts(sizes)
        slot[].offsets = List[Int32](length=counts[0], fill=0)
        slot[].colid = List[Int32](length=counts[1], fill=0)
        slot[].quesval = List[Float32](length=counts[2], fill=0.0)
        slot[].left = List[Int32](length=counts[3], fill=0)
        slot[].leaves = List[Float32](length=counts[4], fill=0.0)
        # THE NODE COUNTS: the export's optional sixth array, written by the image in the node loop that writes colid
        # (one Int32 a node, once per fit; nothing in the fit's split loop). A fit over the image's weighted objective
        # gets each node's cover in the fit's weight units there instead (the leaves' totals its leaf pass already
        # sums, folded up each tree by the export: ensemble/forest_export_binding_impl.mojo
        # `forest_export_tree_covers`).
        slot[].counts = List[Int32](length=counts[1], fill=0)
        # (lane w520-s4a) THE SPLIT GAINS: the export's optional seventh array, written in the same node loop (one word a
        # node, once per fit), read only by the first feature_importances_ read (`_lazy_importances`)
        slot[].gains = List[UInt64](length=counts[1], fill=UInt64(0))  # zeros where an image writes none
        slot[].imp_acc = List[UInt64]()  # (lane w665a) the importance accumulator of these trees: at their first fold
        # (lane w520-s4a) tree_'s NODE MOMENTS: the export's optional eighth array, four words a node written in the same
        # node loop from the leaf pass's words (FM_BLOCK_NODE_MOMENTS); nothing per row. (lane w702) A regressor's
        # outputs are its targets: a pair of words a target
        slot[].moments = List[Float64](
            length=counts[1] * forest_moment_words(1 if slot[].classifier else sizes.outputs), fill=0.0)
        var dst: List[Int] = [Int(slot[].offsets.unsafe_ptr()), Int(slot[].colid.unsafe_ptr()),
            Int(slot[].quesval.unsafe_ptr()), Int(slot[].left.unsafe_ptr()), Int(slot[].leaves.unsafe_ptr()),
            Int(slot[].counts.unsafe_ptr()), Int(slot[].gains.unsafe_ptr()), Int(slot[].moments.unsafe_ptr())]
        # (lane w1101) THE MISSING SIDES, one byte a node, of a fit whose X held a NaN alone: the export's optional ninth
        # array (the sides its split search scored). The sizes word says so; every other fit keeps none
        saw_missing = sizes.missing
        slot[].missing = List[UInt8](length=counts[1] if saw_missing else 0, fill=UInt8(0))
        if saw_missing:
            dst.append(Int(slot[].missing.unsafe_ptr()))
        xf_export_into(key, sizes, dst)
        slot[].features = cols
        slot[].trees = sizes.trees
        slot[].nodes = sizes.nodes
        slot[].outputs = sizes.outputs
        slot[].classes = classes
        _scalars(slot, sizes.meta)
        # The RF layout's third metadata word is the `ensemble/rf_notices.mojo`
        # mask the door's `_rf_fit_notices` reads (ExtraTrees': its depth cap).
        slot[].notices = List[Float64]()
        if not slot[].et and len(sizes.meta) >= 3 and sizes.meta[2] != 0:
            member_notice_add(slot[].notices, MEMBER_NOTICE_FOREST, Float64(sizes.meta[2]))
    finally:
        xf_export_release(key, handle)
    return saw_missing


#: (lane w665) THE WARM START: scikit-learn's `warm_start=True` of the forests (sklearn/ensemble/_forest.py
#: BaseForest.fit, scikit-learn 1.9.1), read ONCE per fit from the state's own parameter slot (`_warm_asked`). The RF
#: layout's slot 6 is the max_features fraction of the REQUEST only (ensemble/forest_config_run.mojo `forest_request`
#: writes FOREST_RF_SLOT_FRACTION into every RF-layout request it makes), so in the state's NEW words it was a fixed 0
#: that nothing read: core/schema/forest.json packs `warm_start` there, and every other writer of RF-layout NEW words
#: (core/schema/tree.json's fixed slot 6, core/member_host_surface.mojo's default forest, the meta members' slot writes)
#: leaves it 0. The ExtraTrees layout's slot 14 is its `warm_start` slot (extratrees/mojolearn_trees_run.mojo's params,
#: core/schema/extra_trees.json, trees_extra.json); the member answers it and hands the image 0 (`_fit`, `_rte_fit`),
#: so the image's own refusal stays for its direct callers only. A fit option word could not carry it: the fixed fit
#: option words are all taken (0 ccp_alpha, 1 class_weight's form, then the class_weight dict's table from word 2 and
#: the monotonic constraints from word 8, which have no fixed end).
#: (audit w665a) WHY THE TWO READINGS OF RF SLOT 6 NEVER MEET: the STATE's slot 6 (warm_start) is read by
#: `_warm_asked` only; the REQUEST's slot 6 (the max_features fraction) is written by `forest_request`'s RF branch,
#: unconditionally, before any image reads the request, and `forest_request` is the one builder of a fit request from
#: state words (ForestFitArgs is otherwise made only from a request's own wire words, forest_fit_args_at, and by native
#: tests): so an image never sees the warm flag and `_warm_asked` never sees a fraction. The state's words reach the
#: state only from the schema (a construction, a clone, set_params, a model file's load: all pack `warm_start` by name
#: into slot 6) or from writers that leave it 0 (core/schema/tree.json's fixed slot 6, the default forest of
#: core/member_host_surface.mojo, a Bagging's or AdaBoost's forest made from a tree's words); the ONNX and model file
#: exports read the model arrays, never the slots. The ExtraTrees layout's slot 14 had one meaning before (warm_start,
#: refused by the image unless 0: so every ET-layout writer, xtrees/tree_schema.mojo `tree_schema_finish`'s
#: random-splitter tree included, writes 0 there) and keeps it; the member zeroes it in the request it builds.
#: (FM_RF_SLOT_WARM, the RF layout's: ensemble/forest_member_flags.mojo, a leaf the Bagging's one forest names too)
comptime FM_ET_SLOT_WARM = 14
#: (audit w665a) THE IMPORTANCE ACCUMULATOR's block, FM_BLOCK_IMP_ACC (ensemble/forest_member_flags.mojo, beside the
#: node counts: the model file names it too): `imp_acc`, float64 words holding the soft binary64 bits, one a feature;
#: the index walk's last block when held (`_acc_held`), so a save, a load and a set_params carry keep it. `features`
#: words a model, once per walk.


def _warm_asked(slot: _SlotPtr) -> Bool:
    """(lane w665) The state's `warm_start` (THE WARM START): its layout's slot, an integer reading. A state of fewer
    slots (an import-only state's three, `fm_saved_words`) never asks it. Two compares, once per fit."""
    var at = FM_ET_SLOT_WARM if slot[].et else FM_RF_SLOT_WARM
    return len(slot[].ints) > at and slot[].bad[at] == UInt8(0) and slot[].ints[at] != 0


struct _ForestTrees(Movable):
    """(lane w665) The fitted trees a warm fit keeps (THE WARM START), moved out of the slot before the new trees'
    export takes their place (`_take_trees`) and joined in front of them after it (`_join_trees`). Model structure on
    the host: the lists are moved, never copied, until the one join. (Audit w665a: the kept trees' importances travel as
    their per-tree vectors and the forest's importance accumulator, `features` words, never as their split gains: a
    forest keeps no gains past its first importances read, as before this lane.)"""
    var trees: Int
    var nodes: Int
    var offsets: List[Int32]
    var colid: List[Int32]
    var quesval: List[Float32]
    var left: List[Int32]
    var leaves: List[Float32]
    var counts: List[Int32]
    var moments: List[Float64]
    var tree_imp: List[Float32]
    var imp_acc: List[UInt64]
    #: (lane w1101) the kept trees' missing sides (empty: no fit of theirs held a NaN)
    var missing: List[UInt8]

    def __init__(out self):
        self.missing = List[UInt8]()
        self.trees = 0
        self.nodes = 0
        self.offsets = List[Int32]()
        self.colid = List[Int32]()
        self.quesval = List[Float32]()
        self.left = List[Int32]()
        self.leaves = List[Float32]()
        self.counts = List[Int32]()
        self.moments = List[Float64]()
        self.tree_imp = List[Float32]()
        self.imp_acc = List[UInt64]()


def _take_trees(slot: _SlotPtr) -> _ForestTrees:
    """(lane w665) The slot's fitted trees moved out whole (swapped with empty lists: no copy), once per warm fit,
    before the new trees' export: their per-tree importances and the importance accumulator with them (`_warm_plan`
    folded them, audit w665a)."""
    var kept = _ForestTrees()
    kept.trees = slot[].trees
    kept.nodes = slot[].nodes
    swap(kept.offsets, slot[].offsets)
    swap(kept.colid, slot[].colid)
    swap(kept.quesval, slot[].quesval)
    swap(kept.left, slot[].left)
    swap(kept.leaves, slot[].leaves)
    swap(kept.counts, slot[].counts)
    swap(kept.moments, slot[].moments)
    swap(kept.tree_imp, slot[].tree_imp)
    swap(kept.imp_acc, slot[].imp_acc)
    swap(kept.missing, slot[].missing)  # (lane w1101)
    return kept^


def _join_into(mut front: List[Int32], mut back: List[Int32]):
    """(lane w665) `back` becomes `front` then `back` (the kept words, then the new): `back`'s words are moved out and
    appended to `front` once, and the joined list is swapped into `back`'s place, `front` left empty. Model words, once
    per warm fit; the lists move by swaps (no field is moved out of its struct with `^`). One overload per word type
    the node arrays hold (no generic element bound to get wrong)."""
    var tail = List[Int32]()
    swap(tail, back)
    front.extend(tail^)
    swap(front, back)


def _join_into(mut front: List[Float32], mut back: List[Float32]):
    """(lane w665) `_join_into` of float32 node words (thresholds, leaves)."""
    var tail = List[Float32]()
    swap(tail, back)
    front.extend(tail^)
    swap(front, back)


def _join_into(mut front: List[Float64], mut back: List[Float64]):
    """(lane w665) `_join_into` of the node moments' float64 words."""
    var tail = List[Float64]()
    swap(tail, back)
    front.extend(tail^)
    swap(front, back)


def _join_trees(slot: _SlotPtr, mut kept: _ForestTrees) raises:
    """(lane w665) THE WARM START's append: the kept trees first, then the slot's new ones (the fit just exported and,
    under ccp_alpha, pruned), as scikit-learn's `self.estimators_.extend(trees)`. Each of the eight node arrays is the
    kept list followed by the new one; the new trees' offsets move by the kept node count (left children are local to
    their tree, so no node word changes). The scalars keep the new export's metadata words with the forest's tree count
    (word 6, the metadata's first). No row data is read: one host pass over the new trees' node words, once per warm
    fit. The node counts and moments are joined when both parts hold them (a fit always does), else dropped with the
    attributes they serve.
    (Audit w665a) THE IMPORTANCES over every tree, before the join, from the new trees' own arrays: their split gains
    folded onto the kept trees' importance accumulator (`forest_importances_fold`: the cold fold's adds in the same tree
    order, so feature_importances_ is a cold fit's word for word), their per-tree vectors after the kept trees'; the
    new trees' gains then dropped, as `_lazy_importances` drops a fold's. One pass over the new trees' nodes and
    `features` words, once per warm fit; nothing kept per node."""
    var new_nodes = slot[].nodes
    var new_trees = slot[].trees
    if len(kept.offsets) != kept.trees + 1 or len(slot[].offsets) != new_trees + 1:
        raise Error("RuntimeError: mojolearn core: a warm fit's forests hold no tree offsets to join")
    if len(kept.imp_acc) != slot[].features:
        raise Error("RuntimeError: mojolearn core: a warm fit's kept trees hold no importance accumulator")
    # each tree's own vector when the kept trees hold theirs (every fit's first read forms them; a model file keeps
    # none, so a loaded forest's grown form answers feature_importances_ and, as the loaded one, no per-tree vectors)
    var per_tree = len(kept.tree_imp) == kept.trees * slot[].features
    var new_tree_imp = List[Float32]()
    var imp = forest_importances_fold(slot[].offsets, slot[].left, slot[].colid, slot[].counts, slot[].gains,
                                      new_trees, slot[].features, new_tree_imp, per_tree, kept.imp_acc)
    if per_tree:
        _join_into(kept.tree_imp, new_tree_imp)  # the kept trees' vectors, then the new trees'
    else:
        new_tree_imp = List[Float32]()
    slot[].imp = imp^
    slot[].tree_imp = new_tree_imp^
    swap(slot[].imp_acc, kept.imp_acc)
    slot[].gains = List[UInt64]()
    # (lane w1101) THE MISSING SIDES where the kept trees or the new ones hold them (a fit of the two held a NaN): every
    # tree's, the kept trees' then the new ones', the part without them by its nodes' row counts. Two length tests a
    # warm fit otherwise. A kept part without row counts (made from its arrays) leaves the forest without sides: a later
    # X with NaN is then refused in words
    if len(kept.missing) > 0 or len(slot[].missing) > 0:
        try:
            var sides = missing_sides_of(kept.missing, kept.offsets, kept.left, kept.moments, kept.counts)
            sides.extend(missing_sides_of(slot[].missing, slot[].offsets, slot[].left, slot[].moments, slot[].counts))
            slot[].missing = sides^
        except:
            slot[].missing = List[UInt8]()
    kept.offsets.reserve(kept.trees + new_trees + 1)
    for t in range(1, new_trees + 1):  # driver-loop: over the new trees (their node starts after the kept nodes)
        kept.offsets.append(slot[].offsets[t] + Int32(kept.nodes))
    swap(kept.offsets, slot[].offsets)
    _join_into(kept.colid, slot[].colid)
    _join_into(kept.quesval, slot[].quesval)
    _join_into(kept.left, slot[].left)
    _join_into(kept.leaves, slot[].leaves)
    if len(kept.counts) == kept.nodes and len(slot[].counts) == new_nodes:
        _join_into(kept.counts, slot[].counts)
    else:
        slot[].counts = List[Int32]()
    var width = forest_moment_words(1 if slot[].classifier else slot[].outputs)
    if len(kept.moments) == kept.nodes * width and len(slot[].moments) == new_nodes * width:
        _join_into(kept.moments, slot[].moments)
    else:
        slot[].moments = List[Float64]()
    slot[].trees = kept.trees + new_trees
    slot[].nodes = kept.nodes + new_nodes
    if len(slot[].scalars) >= 6:
        slot[].scalars[1] = Float64(slot[].trees)
        slot[].scalars[2] = Float64(slot[].nodes)
        if Int(slot[].scalars[5]) >= 1 and len(slot[].scalars) > 6:
            slot[].scalars[6] = Float64(slot[].trees)  # the metadata's tree count (`forest_export_counts`)


#: (lane w707a) `_warm_plan`'s answer for a warm fit that grows no tree but owes the existing ones their out-of-bag score
comptime WARM_OOB_ONLY = -1


def _warm_plan(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin], estimator: String, cols: Int,
               classes: Int, mo: MultiOutputShape, targets: Int, tree_importance: Bool, balanced: Bool) raises -> Int:
    """(lane w665) THE WARM START of a fit whose state holds a fitted forest and asks `warm_start` (`_warm_asked`):
    scikit-learn's rule (BaseForest.fit): n_more = n_estimators - len(estimators_); below zero its ValueError, in its
    words; zero its UserWarning (this fit's one notice, MEMBER_NOTICE_WARM_NO_TREES) and nothing changes: answers 0, and
    the caller returns with the forest as it was, unless oob_score=True was asked and the forest holds no out-of-bag
    score: answers WARM_OOB_ONLY and the caller scores the existing trees on this fit's rows, as theirs does (lane
    w707a); above zero the kept tree count (the caller fits n_more trees from tree
    index len(estimators_) on and appends them, `_join_trees`). Refused in words before anything changes, where the
    kept trees cannot join this fit's: another feature count, class count or output count (scikit-learn does not check
    them and then answers from a mixed forest), a forest whose importances cannot be continued (no importance
    accumulator: made from its arrays, or loaded from a model file written without FM_BLOCK_IMP_ACC; audit w665a: a
    forest this library fitted, saved and loaded, or carried by set_params, holds it), a tree-ID shard
    (FM_FLAG_TREE_START) and the per-tree importance fit of a batched Bagging (FM_FLAG_TREE_IMPORTANCE). A handful of compares, once per
    fit that asks it."""
    var wanted = slot[].ints[XF_P_TREES]
    var held = slot[].trees
    if wanted < held:
        raise Error("ValueError: n_estimators=" + String(wanted) + " must be larger or equal to len(estimators_)="
            + String(held) + " when warm_start==True")
    var score_only = wanted == held and slot[].oob and len(slot[].oob_score) == 0
    if wanted == held:
        slot[].notices = List[Float64]()
        if balanced:
            # scikit-learn's class_weight='balanced' warning under warm_start comes first (its y check, before the count)
            member_notice_add(slot[].notices, MEMBER_NOTICE_WARM_BALANCED)
        member_notice_add(slot[].notices, MEMBER_NOTICE_WARM_NO_TREES)
        if not score_only:
            return 0
    if (call[].flags & FM_FLAG_TREE_START) != 0 or tree_importance:
        raise Error("mojolearn: internal error (please report it): a forest member's warm start grows the caller's own forest (no tree-ID shard, no "
            + "per-tree importance fit)")
    var outputs = 1
    if mo.multi():
        outputs = mo.planes()
    elif targets > 1:
        outputs = targets
    elif slot[].classifier:
        outputs = classes
    var same = cols == slot[].features and outputs == slot[].outputs and mo.multi() == slot[].mo.multi()
    if slot[].classifier:
        same = same and classes == slot[].classes
        if mo.multi() and slot[].mo.multi():
            same = same and mo.n_outputs == slot[].mo.n_outputs and mo.stride == slot[].mo.stride
            for j in range(min(len(mo.counts), len(slot[].mo.counts))):  # small-loop(the label outputs)
                same = same and mo.counts[j] == slot[].mo.counts[j]
    if not same:
        raise Error("ValueError: " + _public_name(slot, estimator) + " warm_start=True: the fitted forest has "
            + String(slot[].features) + " features and " + String(slot[].outputs) + " outputs a leaf but this fit has "
            + String(cols) + " and " + String(outputs) + "; fit with warm_start=False to grow a new forest")
    if score_only:
        return WARM_OOB_ONLY
    # (audit w665a) the kept trees' importances as the warm fit continues them: their fold now when it has not run (the
    # first importances read's own work, once per model: it forms the accumulator and drops the gains), else the
    # accumulator a save, a load or a set_params carry kept (FM_BLOCK_IMP_ACC)
    _lazy_importances(slot)
    if len(slot[].imp_acc) != slot[].features:
        raise Error("NotImplementedError: " + _public_name(slot, estimator) + " warm_start=True adds trees to a "
            + "forest whose feature_importances_ can be continued; this one was made from its arrays or loaded from a "
            + "model file that keeps no importance accumulator: fit it with warm_start=False")
    return held


def _handed_targets(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin]) raises:
    """The deviance criteria's refusals of a regressor's targets in a slot (lane w1090d): what xtrees/
    trees_member_admit.mojo `trees_member_admit_targets` reads of a host y, its smallest and largest value, read off the
    column sorted on the device (two words come home), refused by the same body. Nothing for any other criterion."""
    var y = call[].y
    if slot[].classifier or y.data >= 0:
        return
    var config = ForestConfig(slot[].et, List[Int](), List[Float64](), List[UInt8]())
    config.target_code = _fitted_criterion(slot)
    config.poisson = FM_CRIT_POISSON
    config.gamma = _CRIT_GAMMA
    config.inverse_gaussian = _CRIT_INVERSE_GAUSSIAN
    if forest_target_need(config) == FOREST_TARGET_ANY:
        return
    var words = y.rows * y.cols
    var distinct = 0
    var numbers = 0
    var ordered = MemberLeft(member_handoff_sorted(
        member_handoff_adopt(call[].route, member_word_view(y.data, words, 1)), 0, distinct, numbers))
    var ends = member_handoff_part(ordered.slot, 0, 1, words - 1)
    forest_target_check(config, True, Float64(ends[0]), Float64(ends[1]))


def _class_rows_there(call: MutPointer[MemberCall, MutUntrackedOrigin], balanced: Bool, mut inputs: ClassWeightInputs,
                      sample: Int, rows: Int, classes: Int, et: Bool, mut ones: List[Float32],
                      mut product: List[Float32], mut held: List[MemberLeft]) raises -> Int:
    """`forest_class_rows` and `forest_weighted_rows` for class codes in a slot (audit w1090da; `call.y` is its word): the
    class counts counted there ('balanced'; k integers home), the same ratios and per-class plan on the host (k words),
    then each row's class word times its sample weight at `sample` (host words, 0: every row 1; or their slot's word,
    lane w1107) by one launch, one
    float32 product a row, the host body's statement. The answer is the row weights' word, a slot `held` owns until the
    fit and the passes after it returned; every class weight 1: the host body's answer, which reads no code."""
    if balanced:
        inputs.values = member_cw_ratios(member_class_counts_there(call[].route, call[].y, classes), rows, classes)
    var plan = class_weight_rows_plan(inputs, balanced)
    if plan.all_one:
        return forest_weighted_rows(sample, 0, rows, et, ones, product)
    var weights = -1
    if sample != 0:
        if sample < 0:
            weights = fold_x_slot(sample)
        else:
            held.append(MemberLeft(member_handoff_input(call[].route, sample, rows, 1)))
            weights = held[len(held) - 1].slot.slot
    var made = member_handoff_class_weight_rows(call[].route, call[].y, plan.words, weights)
    var word = member_x_word(made.view())
    held.append(MemberLeft(made^))
    return word


def _class_rows_multi_there(call: MutPointer[MemberCall, MutUntrackedOrigin], balanced: Bool, table: ClassWeightInputs,
                            sample: Int, rows: Int, counts: List[Int], et: Bool, mut ones: List[Float32],
                            mut product: List[Float32], mut held: List[MemberLeft]) raises -> Int:
    """`forest_class_rows_multi` and `forest_weighted_rows` for a multi-output fit's codes in a slot (lane w1090i;
    `call.y` is its word, rows x outputs): the host body's factors in its order, the sample weights at `sample` (host
    words, 0: none) first, then each output's class words, one float32 product a row and output. An output whose class
    weights are all 1 is no factor. For each other output two launches a fit (its column taken out, its rows' product),
    and one more for 'balanced' (its class counts; k integers home). The answer as `_class_rows_there`'s."""
    var given = member_word_view(call[].y.data, rows, len(counts))
    var weights = -1  # the slot of the product so far; -1: no factor yet
    var made = False
    var offset = 0
    for o in range(len(counts)):  # driver-loop: over outputs (each output's class rows, a factor each)
        var k = counts[o]
        var inputs = ClassWeightInputs()
        var column = MemberLeft(member_handoff_new(call[].route, rows, 1))
        var which: List[Int32] = [Int32(o)]
        if balanced:
            member_handoff_columns(call[].route, given, which, column.slot.view(), 0, 1.0)
            inputs.values = member_cw_ratios(member_class_counts_there(call[].route, column.slot.view(), k), rows, k)
        else:
            for c in range(k):  # small-loop(one output's dict weights)
                var value = table.values[offset + c] if offset + c < len(table.values) else 1.0
                inputs.append_validated(value, value == 1.0)
        offset += k
        var plan = class_weight_rows_plan(inputs, balanced)
        if plan.all_one:
            continue
        if not balanced:
            member_handoff_columns(call[].route, given, which, column.slot.view(), 0, 1.0)
        if not made and sample < 0:
            weights = fold_x_slot(sample)  # (lane w1107: the sample weights in a slot too)
        elif not made and sample != 0:
            held.append(MemberLeft(member_handoff_input(call[].route, sample, rows, 1)))
            weights = held[len(held) - 1].slot.slot
        held.append(MemberLeft(member_handoff_class_weight_rows(call[].route, column.slot.view(), plan.words, weights)))
        weights = held[len(held) - 1].slot.slot
        made = True
        _ = column.slot.given()  # read by the launches above
    if not made:
        return forest_weighted_rows(sample, 0, rows, et, ones, product)
    return member_x_word(held[len(held) - 1].slot.view())


def _fit_handed(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin], estimator: String) raises:
    """A fit whose X (and y, where the caller has it there) is a hand-off slot (lane w1090d; MEMBER_DEVICE_X_FIT,
    MEMBER_DEVICE_Y_FIT): `_fit` on the slots' words, which the image's uploads and the passes after the fit copy on the
    device (core/fold_x_device.mojo `fold_x_fill`). X's finite test, the host admission's of a host X, is made there in
    its words. (Audit w1090da) class weights are made where the codes lie (`_class_rows_there`) and an absolute-error
    fit's medians come home as a node's own words, so neither reads y on the host. (Lane w1090i) nor do several LABEL
    outputs: their codes, rows x outputs in one slot, are copied into the fit's own buffer. (Lane w1107) the sample
    weights in a slot (MEMBER_DEVICE_W_FIT) likewise, and an embedding's fit (`_rte_fit`, whose y is not read) comes
    here too. Nothing of the slots is kept. (Audit w1107a) an X that holds a NaN and no infinity is a fit with missing
    values, as the same host X is (`_fit_x_test`): the second test, for an infinity, is of an X already found not
    finite alone."""
    var x_nan = False
    if not member_handoff_finite(call[].route, call[].x):
        if member_handoff_infinite(call[].route, call[].x):
            raise Error(member_value_error_finite(_public_name(slot, estimator), "X"))
        if not _takes_missing(slot):
            raise Error(member_value_error_finite(_public_name(slot, estimator), "X") + " "
                + _public_name(slot, estimator) + " takes no missing values: " + FOREST_MISSING_TAKEN)
        x_nan = True
    call[].flags = call[].flags & ~MEMBER_X_UNTESTED  # tested here, once
    var saved = member_handoff_enter(call, estimator)
    try:
        if slot[].rte:
            _rte_fit(slot, call, estimator, x_nan)
        else:
            _handed_targets(slot, call)
            _fit(slot, call, estimator, x_nan)
    finally:
        saved.restore(call)


def _fit(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin], estimator: String,
         x_holds_nan: Bool = False) raises:
    """`x_holds_nan` (audit w1107a): the caller's own test of X found a NaN and no infinity (`_fit_handed`)."""
    # THE GIL RULE: the route entry is marked once per operation; the image
    # then runs its fit and walks with no release (ensemble/forest_entry.mojo).
    # The marked ref is what the slot keeps for its predicts. A random-splitter tree's is the ExtraTrees image's
    # (`_route_entry`).
    var key = entry_ref_gil_free(_route_entry(slot, call))
    var cols = call[].x.cols
    if call[].column_index.rows > 0:
        raise Error("TypeError: a " + estimator + " member reads every column (no column index)")
    # (lane w707a) FM_FIT_CCP_PATH: a decision tree's fit asked for its pruning path (`_ccp_path`), one compare per fit
    var asks_path = call[].fit_output == FM_FIT_CCP_PATH and estimator == "DecisionTree"
    if call[].fit_output != 0 and not asks_path:
        member_unsupported(estimator, call[].fit_output)
    # THE IMPORTANCES: the NEW word FM_WORD_IMPORTANCES asks them for every fit of the state. (Lane w520-s4: option
    # word FM_OPTION_IMPORTANCES, the fit keyword `feature_importances=True`, is gone with that keyword: the random
    # forest and the best-splitter tree compute them at every fit, as scikit-learn's do (core/schema/forest.json /
    # tree.json fixed word 10), so the keyword had nothing left to ask; option word 0 is packed by no schema now.)
    var importances = slot[].importances
    # FM_FLAG_TREE_IMPORTANCE (lane w4-core-owed): each tree's vector too, after the forest's in the one buffer
    var tree_importance = (call[].flags & FM_FLAG_TREE_IMPORTANCE) != 0
    if tree_importance:
        if slot[].et or len(slot[].ints) <= XF_P_TREES:
            raise Error("mojolearn: internal error (please report it): per-tree importances are an RF-layout fit's own")
        importances = True
    # THE CLASS WEIGHTS (lane M-TREES, FM_OPTION_CLASS_WEIGHT): option word 1 = FOREST_CW_BALANCED, the schemas'
    # constructor `class_weight='balanced'` packed as a fit option word of every fit of the state (spec C21); the
    # row weights are made below from this fit's codes (core/forest_class_weight.mojo). One compare per fit.
    var cw_balanced = False
    # class_weight='balanced_subsample' with a bootstrap: the image weighs each tree's own draws
    # (request.tree_balanced), so no row weights are made here; without a bootstrap it is 'balanced' (one compare per fit)
    var cw_subsample = False
    # A DICT class_weight (audit of lane M-TREES): option word 1 = FOREST_CW_DICT, then FM_OPTION_CW_TABLE the
    # table's count k, its all-one flag, and the k weights in the fit's class order (the reader matches the dict's
    # keys to the encoded labels: SHARED NEED in the audit RESULT); read once per fit into the plan's inputs.
    var cw_dict = False
    var cw_inputs = ClassWeightInputs()
    # (the option-word INDEX is tested on its own line: it is no call flag, and the hand-numbers check reads every
    # constant on a `.flags` line as one)
    var has_options = (call[].flags & MEMBER_FIT_OPTIONS) != 0 and call[].params != 0
    var has_cw_word = call[].param_count > FM_OPTION_CLASS_WEIGHT
    if has_options and has_cw_word:
        var options = _F64P(unsafe_from_address=call[].params)
        var cw = options[unsafe_offset=FM_OPTION_CLASS_WEIGHT]
        if cw == Float64(FOREST_CW_BALANCED):
            cw_balanced = True
        elif cw == Float64(FOREST_CW_DICT):
            if call[].param_count < FM_OPTION_CW_TABLE + 2:
                raise Error("mojolearn: internal error (please report it): a forest member's class_weight table option words are [k, all-one, k weights]")
            var table = Int(options[unsafe_offset=FM_OPTION_CW_TABLE])
            if table < 0 or call[].param_count < FM_OPTION_CW_TABLE + 2 + table:
                raise Error("mojolearn: internal error (please report it): a forest member's class_weight table option words are [k, all-one, k weights]")
            for c in range(table):  # small-loop(the k dict weights, once per fit)
                cw_inputs.values.append(options[unsafe_offset=FM_OPTION_CW_TABLE + 2 + c])
            cw_inputs.all_one = options[unsafe_offset=FM_OPTION_CW_TABLE + 1] != 0.0
            cw_dict = True
        elif cw == Float64(FOREST_CW_DICT_LIST):
            # lane trees-multi2: one dict per output of a 2-D y (scikit-learn's multi-output class_weight): the K
            # weights of every output's classes in turn, [K, all-one, K weights] (core/member_host_door.mojo
            # `_class_weight_tables_multi`); a 1-D y refuses a list in scikit-learn's words
            if call[].y.cols == 1:
                raise Error("ValueError: class_weight must be dict, 'balanced', or None, got: a list of "
                    + "dicts (a list of dicts is the class_weight of a fit on a 2-D y, one dict per output)")
            if call[].param_count < FM_OPTION_CW_TABLE + 2:
                raise Error("mojolearn: internal error (please report it): a forest member's class_weight list option words are [K, all-one, K weights]")
            var table = Int(options[unsafe_offset=FM_OPTION_CW_TABLE])
            if table < 0 or call[].param_count < FM_OPTION_CW_TABLE + 2 + table:
                raise Error("mojolearn: internal error (please report it): a forest member's class_weight list option words are [K, all-one, K weights]")
            for c in range(table):  # small-loop(the K dict weights, once per fit)
                cw_inputs.values.append(options[unsafe_offset=FM_OPTION_CW_TABLE + 2 + c])
            cw_inputs.all_one = options[unsafe_offset=FM_OPTION_CW_TABLE + 1] != 0.0
            cw_dict = True
        elif cw == Float64(FOREST_CW_SUBSAMPLE):
            cw_subsample = slot[].ints[_ET_P_BOOTSTRAP] != 0
            cw_balanced = not cw_subsample
        elif cw != Float64(FOREST_CW_NONE):
            raise Error("mojolearn: internal error (please report it): the forest member's class-weight option word is 0, 1, 2, 5 or 6")
    if (cw_balanced or cw_dict or cw_subsample) and not slot[].classifier:
        raise Error("TypeError: a " + estimator + " regressor takes no class_weight")
    # (lane w643b) THE PRUNING: option word FM_OPTION_CCP_ALPHA = the constructor's ccp_alpha (0.0, the default and
    # every caller that packs no option words: no pruning, nothing below runs). One read and one compare per fit.
    var ccp_alpha = 0.0
    if has_options and call[].param_count > FM_OPTION_CCP_ALPHA:
        ccp_alpha = _F64P(unsafe_from_address=call[].params)[unsafe_offset=FM_OPTION_CCP_ALPHA]
        if not (ccp_alpha >= 0.0):  # a negative or NaN word (the schema's range check refuses both first)
            raise Error("ValueError: The 'ccp_alpha' parameter of " + _public_name(slot, estimator)
                + " must be a float in the range [0.0, inf). Got " + String(ccp_alpha) + " instead.")
    _dense(call[].x, MEMBER_F32, "X", estimator)
    # (lane w1101) MISSING VALUES: an X the caller hands untested (MEMBER_X_UNTESTED: the public door in place of its
    # admission's scan, a meta-estimator whose X held a NaN) is tested here, where the image does not test the plane it
    # uploads: an infinity refused, a NaN left to the image's own scan, which takes the missing-aware fit for it. One
    # flag test for every other fit. (Lane w1101b) `x_nan`: this scan found a NaN, said to the image in its request
    var x_nan = x_holds_nan
    var x_told = (call[].flags & MEMBER_X_NONFINITE) != 0  # (a meta-estimator's word on its whole X)
    if (call[].flags & MEMBER_X_UNTESTED) != 0:
        x_nan = _fit_x_test(slot, call, estimator, key)
    # THE MULTI-OUTPUT CLASSIFIER (lane trees-multioutput): a y of `y.cols` >= 2 label outputs (the core's codes rows x
    # outputs and `call.class_counts`, lane labels-2d) on the RF layout grows one tree per draw over every output
    # (ensemble/forest_multi_output.mojo). One compare (`y.cols != 1`) for every other fit; the shape is admitted once.
    var mo = MultiOutputShape()
    # THE MULTI-OUTPUT REGRESSOR (lane trees-multi2): `targets` float32 target columns (rows x targets, row-major); the
    # image fits them on one tree a draw (ensemble/mojolearn_rf_multi_run.mojo, the ExtraTrees images). 1 for every
    # other fit; the same one compare `y.cols != 1` decides both
    var targets = 1
    if call[].y.cols != 1:
        if slot[].classifier:
            mo = _multi_output_fit_shape(slot, call, estimator, cw_balanced or cw_dict)
        else:
            targets = _multi_output_reg_targets(slot, call, estimator)
    # (lane w652) THE MONOTONIC CONSTRAINTS: option words FM_OPTION_MONOTONIC.. = scikit-learn's monotonic_cst (its
    # count, then one word a feature; count 0, the default None and every caller that packs no option words: nothing
    # below runs and the request's word stays 0, the unconstrained fit). Read and refused once per fit, in
    # scikit-learn's order and words (`_monotonic_words`).
    var mono_words = List[Int32]()
    if has_options:
        mono_words = _monotonic_words(slot, call, estimator, cw_dict, cols)
    # (lanes w707b, w707c) criterion='poisson': a node's impurity (tree_.impurity, an estimators_ entry's too, and the
    # pruning's costs) needs its sum of w y ln y, which the leaf pass does not keep: such a fit, and no other, makes one
    # pass over its rows for it after the trees are grown (`_poisson_moments`), as scikit-learn's criterion='poisson'
    # sums it at every node. One test a fit for the rest
    var poisson = not slot[].classifier and _fitted_criterion(slot) == FM_CRIT_POISSON
    # (lane w1048) criterion='absolute_error': the images hand the fit to the absolute-error grower
    # (ensemble/forest_absolute_*.mojo), whose export holds every node's value and summed deviations; the passes
    # below that assume a mean's foldable sums are told so (one compare a fit). 'friedman_mse' is the squared
    # error with scikit-learn's FutureWarning (`_criterion_word`: one compare a fit)
    var absolute = not slot[].classifier and _fitted_criterion(slot) == FM_CRIT_ABSOLUTE
    var friedman = not slot[].classifier and _criterion_word(slot) == FM_CRIT_FRIEDMAN
    if ccp_alpha > 0.0 or asks_path:
        # (lane w643b) what the pruning reads, admitted before the fit: each node's impurity from the export's node
        # moments (`_ccp_prune_tree`; over several outputs their mean, lane w702a), for a regressor the squared
        # error's sums, or (lane w707a) the poisson deviance's from the pass after the fit (`_poisson_moments`), or
        # (lane w1048) the absolute error's summed deviations of every node
        var crit = _fitted_criterion(slot)
        if not slot[].classifier and crit != 2 and not poisson and not absolute:
            raise Error("NotImplementedError: " + _public_name(slot, estimator) + (String(": cost_complexity_pruning_path")
                if asks_path else String(": ccp_alpha > 0")) + " is served with "
                + "criterion='squared_error', 'absolute_error' and 'poisson' (the fit keeps no per-node sums for this "
                + "criterion's impurity)")
    # THE FOLD ROWS (lane vdf-scope-trees, MEMBER_CAN_ROW_INDEX): X, y and the
    # weights are the WHOLE base and `call.row_index` the fit's rows. Under a
    # resident scope with a pin, X goes ONCE into the image's device store
    # through the scope's cache and the image takes the rows on the device
    # (XF_FIT_ROWS); otherwise the rows are gathered here across the host's
    # cores and the fit is the plain one. The weights (one word a row) are
    # gathered here; y too, except on XF_FIT_ROWS with y's own pin (lane
    # vdf2-tail2: `_scope_y_word`, the labels taken on the device).
    var fold = _FoldRows()
    var base_rows = call[].x.rows
    var rows = base_rows
    # MEMBER_X_F_ORDER (wave 5 audit A3): X's words are already the column-major float32 copy the estimator's
    # own fit door made (`_x_for` / `trees_forest_x`); the fit takes the column-major entry on them as given.
    var x_f_order = (call[].flags & MEMBER_X_F_ORDER) != 0
    if x_f_order and call[].row_index.rows > 0:
        raise Error("TypeError: a " + estimator + " member takes a column-major X only without a row index")
    if call[].row_index.rows > 0:
        # a multi-output fold gathers its rows on the host (its fit takes no device store rows)
        fold = _fold_rows(slot, call, estimator, mo.multi() or targets > 1)
        rows = fold.n
    if call[].y.rows != base_rows:
        raise Error("ValueError: Found input variables with inconsistent numbers of samples")
    var weighted = call[].weights.rows > 0
    if weighted:
        _dense(call[].weights, MEMBER_F32, "the sample weights", estimator)
        if call[].weights.rows != base_rows or call[].weights.cols != 1:
            raise Error("ValueError: sample_weight.shape == (" + String(call[].weights.rows)
                + ",), expected (" + String(base_rows) + ",)!")
    var classes = 0
    if slot[].classifier:
        _dense(call[].y, MEMBER_I32, "y (class codes)", estimator)
        # a multi-output fit's class word is the leaf stride (the largest count over the outputs, at least 2)
        classes = mo.stride if mo.multi() else call[].classes
        if classes < 2 and not (slot[].et and (call[].flags & FM_FLAG_ONE_CLASS) != 0):
            raise Error("ValueError: y has fewer than 2 classes")
    else:
        # (lane w707a) a weighted out-of-bag fit is served: the image fits without its out-of-bag words and the pass
        # after the fit scores the trees over the weighted bootstrap's own draws (`_forest_oob`); refused before
        _dense(call[].y, MEMBER_F32, "y", estimator)
    # (lane w665) THE WARM START: `warm_start=True` on a state that holds a fitted forest keeps its trees and grows
    # n_estimators - len(estimators_) more (`_warm_plan`: scikit-learn's ValueError, its UserWarning and nothing new
    # when the count is unchanged, the refusals). `kept_trees` 0 is the cold fit, every line below as before: one slot
    # read and one compare per fit (`_warm_asked`) for a fit that does not ask it
    var kept_trees = 0
    var warm = _warm_asked(slot)
    if warm and slot[].fitted:
        kept_trees = _warm_plan(slot, call, estimator, cols, classes, mo, targets, tree_importance,
                                cw_balanced or cw_subsample)
        if kept_trees == 0:
            return  # n_estimators unchanged: the forest, its snapshot and its outputs as they were (the warning only)
    # (lane w707a) no tree to grow, but the existing ones owe their out-of-bag score: the forest stays as it is and the
    # rows are gathered below for the pass alone
    var score_only = kept_trees == WARM_OOB_ONLY
    if not score_only:
        _release_snapshot(slot)
        slot[].fitted = False
        slot[].imp = List[Float32]()
        _clear_oob(slot)
    # The fit's own views: the call's, or the fold's gathered words.
    var x_rows_addr = call[].x.data
    var y_addr = call[].y.data
    var w_addr = call[].weights.data if weighted else 0
    var y_fold = List[Int32]()
    var t_fold = List[Float32]()
    var w_fold = List[Float32]()
    var x_fold = List[Float32]()
    # The ET classifier on an image answering XF_CAP_ET_CODES (the ET GPU
    # images; lane vdf-scope-trees3) hands its int32 codes as they are.
    # lane trees-multi2: a multi-output ExtraTrees classifier hands every image its int32 codes rows x outputs (the host
    # image reads them as the GPU image does: `_et_host_multi_fit`); the one-output fit as before
    var y_codes = slot[].classifier and slot[].et and ((_slot_caps(slot, key) & XF_CAP_ET_CODES) != 0 or mo.multi())
    # The labels on the device (lane vdf2-tail2): on the XF_FIT_ROWS route
    # inside a scope with the labels' own pin, the image takes the fold's
    # labels out of its store (no host gather); the ET classifier only when
    # it hands int32 codes (the store's words are the caller's bytes). (lane
    # w1089c) An absolute-error fit takes the fold's rows of X on the device
    # as the others do; its grower reads y and the weights, a word a row, on
    # the host as well, so those two are gathered here.
    var y_dev = (fold.store_id >= 0 and call[].scope != MEMBER_SCOPE_NONE and call[].y_pin != 0
                 and (not (slot[].classifier and slot[].et) or y_codes) and not absolute)
    # The RF weights likewise under their own pin (the RF image reads its
    # weights on the device only: ensemble/mojolearn_rf_run.mojo); ET keeps the
    # host gather (its builder's weight checks read host words).
    var w_dev = (weighted and not slot[].et and fold.store_id >= 0 and call[].scope != MEMBER_SCOPE_NONE
                 and call[].weights_pin != 0 and not absolute)
    if fold.n > 0:
        if y_dev:
            y_addr = _scope_y_word(slot, call)
        elif mo.multi():
            # the fold's rows of every output's codes (rows x outputs, row-major)
            y_fold = List[Int32](length=rows * mo.n_outputs, fill=0)
            _take_rows_i32_wide(call[].y.data, fold.index, rows, mo.n_outputs, Int(y_fold.unsafe_ptr()))
            y_addr = Int(y_fold.unsafe_ptr())
        elif slot[].classifier:
            y_fold = List[Int32](length=rows, fill=0)
            _take_rows_i32(call[].y.data, fold.index, rows, Int(y_fold.unsafe_ptr()))
            y_addr = Int(y_fold.unsafe_ptr())
        else:
            # every target column of the fold's rows (lane trees-multi2: rows x targets, row-major)
            t_fold = List[Float32](length=rows * targets, fill=0.0)
            _take_rows_f32(call[].y.data, fold.index, rows, targets, Int(t_fold.unsafe_ptr()))
            y_addr = Int(t_fold.unsafe_ptr())
        if w_dev:
            w_addr = _scope_w_word(slot, call)
        elif weighted:
            w_fold = List[Float32](length=rows, fill=0.0)
            _take_rows_f32(call[].weights.data, fold.index, rows, 1, Int(w_fold.unsafe_ptr()))
            w_addr = Int(w_fold.unsafe_ptr())
        if fold.store_id < 0:
            x_fold = List[Float32](length=rows * cols, fill=0.0)
            _take_rows_f32(call[].x.data, fold.index, rows, cols, Int(x_fold.unsafe_ptr()))
            x_rows_addr = Int(x_fold.unsafe_ptr())
    var on_device = fold.store_id >= 0
    # THE CLASS WEIGHTS ('balanced', above): the class rows over this fit's own int32 codes (the call's, or the
    # fold's gathered ones), then the door's combination with the sample weights by layout
    # (core/forest_class_weight.mojo module note). Before the ET code cast: the counts read int32 codes.
    var cw_rows = List[Float32]()
    var cw_ones = List[Float32]()
    var cw_product = List[Float32]()
    var cw_there = List[MemberLeft]()
    var w_home = List[Float32]()
    if cw_balanced or cw_dict:
        if y_dev or w_dev:
            raise Error("NotImplementedError: mojolearn: class_weight is computed from host class codes "
                        + "and host weights; this fit keeps them on the device")
        if w_addr < 0 and y_addr >= 0:
            # (lane w1107) weights in a slot beside class codes on the host: the product is formed where the codes lie,
            # so the weights come home, once and counted
            member_w_home(call, w_home)
            w_addr = call[].weights.data
        var class_rows = 0
        if mo.multi():
            # lane trees-multi2: each output's class rows over its own codes and classes, their product over the
            # outputs (ensemble/forest_class_weight.mojo `forest_class_rows_multi`; scikit-learn compute_sample_weight)
            if cw_dict and len(cw_inputs.values) != mo.proba_cols():
                raise Error("mojolearn: the class_weight list has " + String(len(cw_inputs.values)) + " entries for "
                            + String(mo.proba_cols()) + " classes over the outputs")
            # (lane w1090i) the sample weights are the product's first factor; codes in a slot are read there, below
            if y_addr >= 0:
                class_rows = forest_class_rows_multi(cw_balanced, cw_inputs, y_addr, rows, mo.counts, cw_rows, w_addr)
                w_addr = 0 if class_rows != 0 else w_addr
        else:
            if cw_dict and len(cw_inputs.values) != classes:
                raise Error("mojolearn: the class_weight table has " + String(len(cw_inputs.values)) + " entries for "
                            + String(classes) + " classes")
            if y_addr >= 0:
                class_rows = forest_class_rows(cw_balanced, cw_inputs, y_addr, rows, classes, cw_rows)
        if y_addr < 0 and mo.multi():
            w_addr = _class_rows_multi_there(call, cw_balanced, cw_inputs, w_addr, rows, mo.counts, slot[].et, cw_ones,
                                             cw_product, cw_there)
        elif y_addr < 0:
            # (audit w1090da) codes in a slot: the row weights made there, in a slot too (y came home for them)
            w_addr = _class_rows_there(call, cw_balanced, cw_inputs, w_addr, rows, classes, slot[].et, cw_ones, cw_product,
                                       cw_there)
        else:
            w_addr = forest_weighted_rows(w_addr, class_rows, rows, slot[].et, cw_ones, cw_product)
        weighted = w_addr != 0
    var y_rows = 0 if y_dev else y_addr  # this fit's y on the host as the out-of-bag pass reads it (int32 codes, targets)
    if score_only:
        # (lane w707a) warm_start with n_estimators unchanged and oob_score=True asked since: scikit-learn's fit scores
        # the existing trees on this fit's rows (`self.oob_score and (n_more_estimators > 0 or not hasattr(self,
        # "oob_score_"))`); written into the state only when the pass succeeded
        var late_cols = slot[].outputs
        var late_out = List[Float64](length=rows * late_cols, fill=0.0)
        var late_score = List[Float64](length=1, fill=0.0)
        var held = _late_rows(slot, call, fold, x_rows_addr, not x_f_order or (fold.n > 0 and not on_device), y_rows,
                              0 if w_dev or not weighted else w_addr, w_dev, rows, cols,
                              mo.n_outputs if mo.multi() else targets)
        # (lane w1101) no image fit tests these rows: `x_nan` is this fit's own test of X where it made one, and a forest
        # whose data held a NaN is walked by its sides
        if x_nan or len(slot[].missing) > 0:
            # rows that hold a NaN: the trees are scored over those same rows by the walk's MISSING form and the
            # state's MISSING MODEL column words (lane w1101b; was: over widened rows and twin columns)
            var s_marked = _marked_columns(slot)
            _forest_oob(slot, call, estimator, held, rows, cols, targets, 0, Int(late_out.unsafe_ptr()),
                        Int(late_score.unsafe_ptr()), Int(s_marked.unsafe_ptr()))
            _ = len(s_marked)  # read through its address by the pass above
        else:
            _forest_oob(slot, call, estimator, held, rows, cols, targets, 0, Int(late_out.unsafe_ptr()),
                        Int(late_score.unsafe_ptr()))
        slot[].oob_out = late_out^
        slot[].oob_rows = rows
        slot[].oob_cols = late_cols
        slot[].oob_score = late_score^
        _ = len(x_fold)  # read through their addresses by the pass above
        _ = len(y_fold)
        _ = len(t_fold)
        _ = len(w_fold)
        _ = len(cw_rows)
        _ = len(cw_ones)
        _ = len(cw_product)
        _ = len(cw_there)
        _ = len(w_home)
        _ = len(fold.wide)
        return
    # The ET classifier reads float32 codes; the cast lives until the launch
    # returns. An image answering XF_CAP_ET_CODES (the ET GPU images; lane
    # vdf-scope-trees3) takes the int32 codes as they are and makes the class
    # ids on the device (XF_SHAPE_Y_CODES): no host cast. The host images keep it.
    var codes = List[Float32]()
    if slot[].classifier and slot[].et and not y_codes:
        if y_addr < 0:  # (audit w1090da: no image with a device store lacks XF_CAP_ET_CODES; never read as an address)
            raise Error("mojolearn: internal error (please report it): this image reads an ExtraTrees fit's class codes "
                        + "from the host alone")
        codes = List[Float32](length=rows, fill=0.0)
        _cast_codes(y_addr, Int(codes.unsafe_ptr()), rows)
        y_addr = Int(codes.unsafe_ptr())
    # The fit the estimator's own door picks (module docstring): the RF
    # layout's weighted, importance and out-of-bag fits read X column-major.
    # XF_FIT_ROWS makes its own column-major plane on the device.
    # A THIN X (one row or one column; lane typed-core-L3, wave 4c): the estimator's door takes the row-major
    # entry only for a matrix of more than one row and column (`trees_forest_x`), every other X goes as its
    # column-major copy to the column-major entry; the member now picks the same entry (the copy holds the
    # same bytes, so only the entry follows the door).
    # A caller that hands X column-major (MEMBER_X_F_ORDER: the public door's own layout rule, which also sends a
    # tree-ID shard and any X that is not C-order float32 column-major) gets the column-major entry on its words,
    # no second copy.
    # (lane w1090d) A hand-off X (a negative word) holds rows: the row-major entry of every fit copies the slot and
    # transposes it on the device (ensemble/device_layout.mojo `upload_forest_x`), as XF_FIT_ROWS does its rows.
    var thin = rows <= 1 or cols <= 1
    var column_major = x_f_order or (not on_device and x_rows_addr >= 0 and (thin or (not slot[].et and (weighted or importances
                                                                                    or slot[].oob))))
    var x_cols = List[Float32]()
    var x_addr = x_rows_addr
    # A THIN X needs no copy (audit w7 R1-TREE): with one row or one column the column-major words ARE the
    # row-major words (`_column_major` writes target[c * rows + i] = source[i * cols + c], the same index when
    # rows == 1 or cols == 1), so the column-major entry reads the rows' own words. 0e88aa08a5 copied them: one
    # O(n d) pass and buffer per fit (every CV / meta fold of a one-feature X), where the member before it copied
    # nothing. Same bytes, same entry: no value change.
    if column_major and not x_f_order and not thin:
        x_cols = List[Float32](length=rows * cols, fill=0.0)
        _column_major(x_rows_addr, Int(x_cols.unsafe_ptr()), rows, cols)
        x_addr = Int(x_cols.unsafe_ptr())
    if on_device:
        x_addr = fold.index  # XF_FIT_ROWS: x = the int64 row ids
    var imp = List[Float32]()
    if importances:
        # the forest's vector, then (FM_FLAG_TREE_IMPORTANCE) each tree's: cols x (1 + trees) words, once per fit
        imp = List[Float32](length=cols * (1 + (slot[].ints[XF_P_TREES] if tree_importance else 0)), fill=0.0)
    # The out-of-bag outputs the estimator's oob fit writes (zero-filled, as
    # its `admitted_array` destinations): rows x classes (classifier) or rows
    # float64 words, and the one score word. Moved into the slot after the
    # launch (their last named use).
    var oob_cols = classes if slot[].classifier else 1
    # lane trees-multi2: a multi-output fit's out-of-bag rows are its leaf width (the classifier's classes x outputs,
    # in scikit-learn's (n, max_classes, n_outputs) order; the regressor's outputs). One compare per OOB-free fit
    if mo.multi():
        oob_cols = mo.planes()
    elif targets > 1:
        oob_cols = targets
    var oob_out = List[Float64]()
    var oob_score = List[Float64]()
    if slot[].oob:
        oob_out = List[Float64](length=rows * oob_cols, fill=0.0)
        oob_score = List[Float64](length=1, fill=0.0)
    var w_max = 0.0
    if weighted and not slot[].classifier and not slot[].et and (w_dev or w_addr >= 0):
        # (lane w1107: of weights in a slot the image's own scan finds it, ensemble/mojolearn_rf_run.mojo `lent`)
        w_max = _largest_rows(call[].weights.data, fold.index, rows) if w_dev else _largest(w_addr, rows)
    # THE FIT LOOP WORDS (FM_FLAG_FIT_LOOP): the image writes them here, as into the door's frame words.
    var loop_words = List[Int](length=2, fill=-1)
    var asks_loop = (call[].flags & FM_FLAG_FIT_LOOP) != 0
    var imp_addr = Int(imp.unsafe_ptr()) if importances else 0
    # (lane w520-s4a) an ExtraTrees image fits without the out-of-bag words: `_forest_oob` writes them after the export;
    # (lane w707a) so does the RF image where the forest scored is not the one it grows (warm_start adding trees, the
    # pruning, a constrained fit's node values: `_mono_finish`) and for the weighted regressor, whose out-of-bag fit it
    # refuses
    # (lane w1048) and for criterion='absolute_error', whose grower forms no out-of-bag words
    var image_oob = (slot[].oob and not slot[].et and kept_trees == 0 and ccp_alpha == 0.0 and len(mono_words) == 0
                     and (slot[].classifier or not weighted) and not absolute)
    var oob_addr = Int(oob_out.unsafe_ptr()) if image_oob else 0
    var fit = ForestFit(slot[].classifier, rowmajor_ok=not column_major, weights=w_addr,
                        oob=oob_addr,
                        score=Int(oob_score.unsafe_ptr()) if image_oob else 0,
                        importance=imp_addr, weight_max=w_max,
                        loop=Int(loop_words.unsafe_ptr()) if asks_loop else 0)
    if (call[].flags & FM_FLAG_TREE_START) != 0:
        fit.tree_start = Int(call[].value)
    var config = _config_of(slot)
    if friedman:
        # (lane w1048) the images are asked for the squared error, which 'friedman_mse' computes: the RF layout's
        # criterion word or the ExtraTrees layout's slot (both readings), once per such fit
        if slot[].et:
            config.ints[_ET_P_CRITERION] = FM_CRIT_SQUARED
            config.floats[_ET_P_CRITERION] = Float64(FM_CRIT_SQUARED)
        else:
            config.criterion = FM_CRIT_SQUARED
    if warm and slot[].et:
        # (lane w665) the ExtraTrees image refuses its warm_start slot: the member serves it (THE WARM START), so the
        # image's request holds 0 there (both readings), once per fit that asks it
        config.ints[FM_ET_SLOT_WARM] = 0
        config.floats[FM_ET_SLOT_WARM] = 0.0
    # `unweighted` as the ET door passes it: a weighted ET classifier fit
    # clears the class-weight slot (its class weights travel as row weights).
    var request = forest_request(config, key, rows, cols, classes, x_addr, y_addr, fit,
        weighted and slot[].classifier and slot[].et)
    if kept_trees > 0:
        # (lane w665) THE WARM START: only the new trees, n_estimators - len(estimators_), from tree index
        # len(estimators_) on. Every tree's draws and splits come from (random_state, its tree index) in both builders
        # (the RF image's sampler and `reset_for_tree(tree_start + t)`, ensemble/randomforest.mojo; ensemble/host/
        # rf_oracle.mojo `tree_id = tree_start + t`; the ExtraTrees builders' `tree_start + tree_id`, extratrees/impl/
        # randomforest/host_forest.mojo and randomforest.mojo: the tree-ID shards' start), so tree k of a warm fit to N
        # trees is tree k of a cold fit to N trees, word for word
        forest_set_trees(request, slot[].ints[XF_P_TREES] - kept_trees)
        request.tree_start = fit.tree_start + kept_trees
    request.y_codes = y_codes
    request.tree_importance = tree_importance
    # XF_W_OUTPUTS: 0 for a one-output fit (lane trees-multioutput); a multi-output regressor's target count (lane
    # trees-multi2)
    request.outputs = mo.n_outputs if mo.multi() else (targets if targets > 1 else 0)
    # XF_W_MONOTONIC (lane w652): the constraint words' address, 0 for an unconstrained fit (one compare)
    request.monotonic = Int(mono_words.unsafe_ptr()) if len(mono_words) > 0 else 0
    request.x_missing = x_nan  # XF_SHAPE_X_MISSING (lane w1101b): the member's own scan of X found a NaN
    request.tree_balanced = cw_subsample  # XF_SHAPE_TREE_BALANCED
    var handle: Int
    if on_device:
        request.session = fold.store_id
        handle = xf_fit_rows(key, slot[].classifier, request)
    else:
        var device_scan = (_slot_caps(slot, key) & XF_CAP_DEVICE_SCAN) != 0
        handle = forest_fit_core(key, slot[].classifier, not column_major, request, device_scan)
    _ = len(codes)
    _ = len(mono_words)  # (lane w652) the image read the constraint words through their address
    _ = len(cw_rows)  # the class-weighted fit read its row weights through these addresses
    _ = len(cw_ones)
    _ = len(cw_product)
    _ = len(x_cols)
    _ = len(loop_words)  # written through its address by the fit above
    _ = len(y_fold)
    _ = len(t_fold)
    _ = len(fold.wide)
    # (lane w693) x_fold and w_fold are named again after the out-of-bag pass below: `_forest_oob` reads a
    # gathered fold's rows through `x_rows_addr` (x_fold's address), which was freed here before it
    # (lane w665) THE WARM START: the kept trees leave the slot (moved, not copied) before the new trees' export takes
    # their place; joined in front of them below. Nothing for a cold fit
    var kept = _ForestTrees()
    var kept_steered = False  # (audit w1107a) row weights chose the kept trees' rows: estimators_samples_ stays refused
    if kept_trees > 0:
        kept_steered = forest_rows_kept(slot[].scalars) < 0
        kept = _take_trees(slot)
    # THE NODE COUNTS for every fit (`_store_export`): row counts, or the weight units of a fit over the image's
    # weighted objective (sample_weight, or the class_weight rows folded in above)
    # (lane w1101) a fit whose X held a NaN (its export wrote the missing sides): the image formed no out-of-bag words
    # (its in-fit pass walks `x <= threshold` alone), so the pass after the fit forms them over the missing sides, and
    # every pass below that walks this fit's rows walks them by its MISSING form (`_marked_columns`). One Bool a fit
    var x_missing = _store_export(slot, key, handle, cols, classes)
    if x_missing:
        image_oob = False
    if warm and (cw_balanced or cw_subsample):
        # (lane w665) scikit-learn's UserWarning for a class_weight preset under warm_start, at every such fit
        member_notice_add(slot[].notices, MEMBER_NOTICE_WARM_BALANCED)
    if friedman:
        # (lane w1048) scikit-learn's FutureWarning for criterion='friedman_mse', at every such fit
        member_notice_add(slot[].notices, MEMBER_NOTICE_FRIEDMAN_MSE)
    if mo.multi() and slot[].outputs != mo.planes():
        raise Error("RuntimeError: mojolearn core: the multi-output forest exported " + String(slot[].outputs)
            + " leaf values a node for " + String(mo.planes()) + " class planes")
    if targets > 1 and slot[].outputs != targets:
        raise Error("RuntimeError: mojolearn core: the forest regressor exported " + String(slot[].outputs)
            + " leaf values a node for " + String(targets) + " targets")
    slot[].mo = mo^  # one move per fit (the empty shape for a one-output fit)
    var late = _LateRows()
    if poisson or (slot[].oob and not image_oob):
        # (lane w707a) a pass after the fit reads this fit's rows: gathered once where the fit read them on the device
        late = _late_rows(slot, call, fold, x_rows_addr, not x_f_order or (fold.n > 0 and not on_device), y_rows,
                          0 if w_dev or not weighted else w_addr, w_dev, rows, cols,
                          slot[].mo.n_outputs if slot[].mo.multi() else targets)
    if poisson and x_missing:
        # (lane w1101, lane w1101b) the pass walks this fit's rows, which hold a NaN: by its MISSING form over the new
        # trees' MISSING MODEL column words (before any pruning); the rows as they are
        var p_marked = _marked_columns(slot)
        _poisson_moments(slot, call, estimator, late, rows, cols, targets, fit.tree_start + kept_trees,
                         Int(p_marked.unsafe_ptr()))
        _ = len(p_marked)  # read through its address by the pass above
    elif poisson:
        _poisson_moments(slot, call, estimator, late, rows, cols, targets, fit.tree_start + kept_trees)
    # (lane w1101) the unpruned trees' shape, kept for the missing sides of a pruned fit (`missing_remap`); nothing
    # for a fit without a NaN or without pruning
    var old_offsets = List[Int32]()
    var old_left = List[Int32]()
    if x_missing and ccp_alpha > 0.0:
        old_offsets = slot[].offsets.copy()
        old_left = slot[].left.copy()
    if len(mono_words) > 0 and not absolute:
        # (lane w707a) a constrained fit's node values (`_mono_finish_tree`); (lane w1048) the absolute-error grower
        # stores every node's clipped median itself, and its sums do not fold: not asked of it
        _mono_finish(slot, mono_words, estimator)
    if asks_path:
        if absolute:
            # (lane w1048) the absolute error's variant of the pruning's node words (`_ccp_prune_tree` ABS)
            if targets > 1:
                _ccp_path[True, True](slot, estimator)
            else:
                _ccp_path[False, True](slot, estimator)
        elif targets > 1 or slot[].mo.multi():
            _ccp_path[True](slot, estimator)
        else:
            _ccp_path[False](slot, estimator)
    # (lane w643b) THE PRUNING, before anything reads the trees (ExtraTrees' out-of-bag pass below included); a
    # pruned fit's importances are folded from the pruned trees' gains at their first read (`_lazy_importances`), as
    # scikit-learn's come from the pruned tree_, so a fit-time vector of the unpruned trees is dropped
    var pruned = False
    if ccp_alpha > 0.0:
        # (lane w665) a warm fit's new trees only, as scikit-learn's
        if absolute:
            # (lane w1048) the absolute error's variant: a collapsed split keeps its own value and deviations
            if targets > 1:
                pruned = _ccp_prune[True, True](slot, ccp_alpha, estimator)
            else:
                pruned = _ccp_prune[False, True](slot, ccp_alpha, estimator)
        elif targets > 1 or slot[].mo.multi():
            pruned = _ccp_prune[True](slot, ccp_alpha, estimator)  # (lane w702a) a fit on several outputs
        else:
            pruned = _ccp_prune[False](slot, ccp_alpha, estimator)
    if pruned and x_missing:
        # (lane w1101) the pruned trees' missing sides: each kept split's own (one pass over the pruned nodes)
        slot[].missing = missing_remap(old_offsets, old_left, slot[].missing, slot[].offsets, slot[].left)
    elif x_told:
        # the caller's whole X holds a NaN and this fit's rows of it none (a fold, a draw): the sides are kept, by the
        # nodes' rows, so that the caller's predictions over its other rows are walked by them
        slot[].missing = missing_sides_of(slot[].missing, slot[].offsets, slot[].left, slot[].moments, slot[].counts)
    if kept_trees > 0:
        # (lane w665) THE WARM START: the kept trees in front of the new ones (`_join_trees`), before the out-of-bag
        # pass (over every tree, below); the importances over every tree (audit w665a: the new trees' gains folded onto
        # the kept accumulator)
        _join_trees(slot, kept)
    if slot[].oob and not image_oob:
        # (lane w520-s4a) ExtraTrees' out-of-bag outputs and score: the RF body over the exported forest
        # (`_forest_oob`); (lane w707a) a RandomForest's too where its image could not form them (`image_oob`)
        if x_missing:
            # (lane w1101) this fit's rows hold a NaN: the same body's MISSING form over those rows and every tree's
            # MISSING MODEL column words (after the pruning and the join: the forest the state now holds)
            var o_marked = _marked_columns(slot)
            _forest_oob(slot, call, estimator, late, rows, cols, targets, fit.tree_start, Int(oob_out.unsafe_ptr()),
                        Int(oob_score.unsafe_ptr()), Int(o_marked.unsafe_ptr()))
            _ = len(o_marked)  # read through its address by the pass above
        else:
            _forest_oob(slot, call, estimator, late, rows, cols, targets, fit.tree_start, Int(oob_out.unsafe_ptr()),
                        Int(oob_score.unsafe_ptr()))
    _ = len(late.xs)  # the gathered rows, read through their addresses by the passes above
    _ = len(x_fold)  # (lane w693) read through `x_rows_addr` by the fit and by the out-of-bag pass above
    _ = len(w_fold)  # (lane w693) read through `w_addr` (the fit's `fit.weights`)
    _ = len(y_fold)  # (lane w707a) y, the class-weighted rows and the fold's row numbers: the out-of-bag pass's too
    _ = len(t_fold)
    _ = len(cw_rows)
    _ = len(cw_ones)
    _ = len(cw_product)
    _ = len(cw_there)  # (audit w1090da: the class-weighted rows' slot, the fit's and the out-of-bag pass's)
    _ = len(w_home)  # (lane w1107) read through `w_addr` where a class weight left the sample weights as they are
    _ = len(fold.wide)
    slot[].tree_i64 = List[List[Int64]]()
    slot[].tree_f64 = List[List[Float64]]()
    if kept_trees == 0:
        # (audit w665a) a warm fit's per-tree vectors, its importances and their accumulator are every tree's, set by
        # `_join_trees` (one compare per fit)
        slot[].tree_imp = List[Float32]()
    if pruned and kept_trees == 0:
        # (lane w643b) the fit-time vectors were the unpruned trees': the first read folds both from the pruned gains
        slot[].imp = List[Float32]()
    elif tree_importance:
        # the trees' vectors after the forest's (one copy per such fit), the forest's vector kept as before
        slot[].tree_imp = List[Float32](capacity=len(imp) - cols)
        for k in range(cols, len(imp)):  # small-loop(the trees' importances: trees x features words, once per fit)
            slot[].tree_imp.append(imp[k])
        imp.resize(cols, 0.0)
    if importances and not pruned and kept_trees == 0:
        # (lane w665) a warm fit's fit-time vector covers its new trees only: not taken; `_join_trees` set the vector
        # over every tree (audit w665a: the kept accumulator continued by the new trees' gains)
        slot[].imp = imp^
    if slot[].oob:
        slot[].oob_out = oob_out^
        slot[].oob_rows = rows
        slot[].oob_cols = oob_cols
        slot[].oob_score = oob_score^
    _fit_closed(slot, key, estimator, rows, loop_words, tree_importance, weighted, cw_subsample, kept_steered)


def _config_of(slot: _SlotPtr) -> ForestConfig:
    """A fit's configuration, from the state's parameter words (moved unchanged out of `_fit`, lane w1443: a member of a
    set is configured by the same statements)."""
    var config = ForestConfig(slot[].et, slot[].ints.copy(), slot[].floats.copy(), slot[].bad.copy())
    config.criterion = slot[].criterion
    config.features.form = slot[].form
    config.features.count = slot[].count
    config.features.fraction = slot[].fraction
    config.bins_image = slot[].bins_image
    config.rows_fraction = slot[].rows_fraction
    return config^


def _fit_closed(slot: _SlotPtr, key: EntryRef, estimator: String, rows: Int, loop_words: List[Int], tree_importance: Bool,
                weighted: Bool, cw_subsample: Bool, kept_steered: Bool) raises:
    """A fit's last words: its loop, its rows and its state fitted (moved unchanged out of `_fit`, lane w1443: a member of
    a set ends by the same statements)."""
    slot[].fit_loop = [Float64(loop_words[0]), Float64(loop_words[1])]
    # `fit_loop_` as the Python door's tuple (FM_BLOCK_FIT_LOOP_MS; bindings/forest_fit_loop_pack.mojo
    # `forest_fit_loop_store`: none when the fit recorded no loop), two words once per fit
    slot[].fit_loop_ms = List[Float64]()
    if loop_words[0] >= 0:
        slot[].fit_loop_ms = [Float64(loop_words[0]), FitLoop(loop_words[0], loop_words[1], True).milliseconds()]
    if estimator != "DecisionTree" and not tree_importance:
        # (lane w1107) estimators_samples_: the row count, two words, of a fit with row weights or with fewer draws than
        # rows; the trees' roots hold it after any other (audit w1107a: every fit kept them). Not a tree's, nor a batched
        # Bagging's forest (its trees' rows are the Bagging's own draws)
        var draws = slot[].ints[_ET_P_BOOTSTRAP] != 0
        # (a fit of 'balanced_subsample' too: its nodes' counts are weight units, as a weighted fit's)
        if weighted or cw_subsample or kept_steered or (draws and not forest_draws_all(rows, slot[].et, _late_draws(slot, rows),
                                                                      _late_fraction(slot, rows))):
            forest_rows_keep(slot[].scalars, rows, kept_steered or (weighted and not slot[].et and draws))
    _unprepared(slot, key)
    slot[].fitted = True


def _samples_export(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin], estimator: String) raises:
    """`estimators_samples_` (lane w1107; ensemble/forest_tree_rows.mojo): tree u's rows at FM_BLOCK_SAMPLES + u, int32, by
    name only, in the words an estimators_ read uses (valid until the state's next such read, fit, import or free)."""
    var kept = forest_rows_of(slot[].scalars, slot[].offsets, slot[].counts)
    if kept <= 0:
        raise Error("AttributeError: '" + _public_name(slot, estimator) + "' object has no attribute 'estimators_samples_' ("
            + (String("sample or class weights chose the rows of its bootstrap, and the fit does not keep them)") if kept < 0
               else String("the model it was made from does not hold its fit's row count)")))
    slot[].est_offsets = forest_tree_rows(UInt64(slot[].ints[_ET_P_SEED]), call[].block - FM_BLOCK_SAMPLES, kept,
                                          slot[].ints[_ET_P_BOOTSTRAP] != 0 and not slot[].rte, slot[].et,
                                          _late_draws(slot, kept), _late_fraction(slot, kept))
    call[].dst = MemberMatrix(Int(slot[].est_offsets.unsafe_ptr()), 1, len(slot[].est_offsets), MEMBER_I32)


struct _LateRows(Movable):
    """This fit's rows on the host as a pass AFTER the fit reads them (lane w707a: `_forest_oob`, `_poisson_moments`):
    the addresses of X (`by_rows` or column-major), y (int32 codes or float32 targets, rows x outputs) and the row
    weights (0: none), and the words gathered for them (`_late_rows`). The caller keeps what else they point at alive."""
    var x: Int
    var by_rows: Bool
    var y: Int
    var w: Int
    var xs: List[Float32]
    var yc: List[Int32]
    var yt: List[Float32]
    var ws: List[Float32]

    def __init__(out self):
        self.x = 0
        self.by_rows = True
        self.y = 0
        self.w = 0
        self.xs = List[Float32]()
        self.yc = List[Int32]()
        self.yt = List[Float32]()
        self.ws = List[Float32]()


def _late_rows(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin], fold: _FoldRows, x_rows: Int,
               row_major: Bool, y_rows: Int, w_rows: Int, w_dev: Bool, rows: Int, cols: Int,
               n_outputs: Int) raises -> _LateRows:
    """`x_rows`, `y_rows` and `w_rows` as the fit held them on the host; what a fold's fit read on the device (X under
    `fold.store_id`, y at 0, the weights under `w_dev`) gathered here, once: only a fit with such a pass pays it."""
    var late = _LateRows()
    late.x = x_rows
    late.by_rows = row_major
    late.y = y_rows
    late.w = w_rows
    if fold.store_id >= 0:
        late.xs = List[Float32](length=rows * cols, fill=0.0)
        _take_rows_f32(call[].x.data, fold.index, rows, cols, Int(late.xs.unsafe_ptr()))
        late.x = Int(late.xs.unsafe_ptr())
        late.by_rows = True
    if y_rows == 0 and slot[].classifier:
        late.yc = List[Int32](length=rows * n_outputs, fill=0)
        _take_rows_i32_wide(call[].y.data, fold.index, rows, n_outputs, Int(late.yc.unsafe_ptr()))
        late.y = Int(late.yc.unsafe_ptr())
    elif y_rows == 0:
        late.yt = List[Float32](length=rows * n_outputs, fill=0.0)
        _take_rows_f32(call[].y.data, fold.index, rows, n_outputs, Int(late.yt.unsafe_ptr()))
        late.y = Int(late.yt.unsafe_ptr())
    if w_dev:
        late.ws = List[Float32](length=rows, fill=0.0)
        _take_rows_f32(call[].weights.data, fold.index, rows, 1, Int(late.ws.unsafe_ptr()))
        late.w = Int(late.ws.unsafe_ptr())
    return late^


def _late_draws(slot: _SlotPtr, rows: Int) raises -> Int:
    """The rows an ExtraTrees tree draws as the fit resolved them (ensemble/forest_config_run.mojo: a float
    max_samples's count, else the slot's count, 0 every row); 0 for the RF layout, whose fraction goes as it is (its
    slot FOREST_RF_SLOT_MAX_SAMPLES)."""
    if not slot[].et:
        return 0
    if slot[].rows_fraction != 0.0:
        return forest_bootstrap_rows(slot[].rows_fraction, rows)
    return slot[].ints[_ET_P_MAX_SAMPLES]


def _late_fraction(slot: _SlotPtr, rows: Int) raises -> Float64:
    """The RF layout's drawn share of the rows as the fit resolved it (ensemble/forest_config_run.mojo: an int
    max_samples's count over the rows, else the slot's fraction); 0 for ExtraTrees (`_late_draws`). Once per pass."""
    if slot[].et:
        return 0.0
    if slot[].rows_fraction != 0.0:
        return forest_count_fraction(slot[].rows_fraction, rows)
    return slot[].floats[FOREST_RF_SLOT_MAX_SAMPLES]


def _forest_oob(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin], estimator: String, late: _LateRows,
                rows: Int, cols: Int, targets: Int, tree_start: Int, dst: Int, score: Int,
                colid_at: Int = 0) raises:
    """oob_decision_function_ / oob_prediction_ and oob_score_ over the slot's flat forest AFTER its fit (lane w520-s4a
    for ExtraTrees; lane w707a: every layout and several outputs): one XT_FOREST_ET_OOB glue call on the glue's device or
    its host column, the fit's own in-bag draws regenerated from the seed into masks, then the RF out-of-bag body
    (ensemble/forest_auxiliary_units.mojo `forest_et_oob_host`, forest_auxiliary_device.mojo `forest_et_oob_device`).
    The row weights steer a RandomForest's bootstrap; an ExtraTrees fit draws without them.
    `colid_at` (lane w1101, reshaped by lane w1101b; 0: the state's own column array and rows without a NaN): the
    address of the state's MISSING MODEL column words (`_marked_columns`) for a pass over rows that hold a NaN: the
    pass's walk is then its MISSING form over those same rows (no row is widened)."""
    if slot[].ints[_ET_P_BOOTSTRAP] == 0:
        raise Error("ValueError: Out of bag estimation only available if bootstrap=True")
    var n_outputs = slot[].mo.n_outputs if slot[].mo.multi() else targets
    var stride = slot[].mo.stride if slot[].mo.multi() else 1
    var fraction = _late_fraction(slot, rows)
    var forest: List[Int] = [Int(slot[].offsets.unsafe_ptr()),
        colid_at if colid_at != 0 else Int(slot[].colid.unsafe_ptr()),
        Int(slot[].quesval.unsafe_ptr()), Int(slot[].left.unsafe_ptr()),
        Int(slot[].leaves.unsafe_ptr())]
    var valid = xt_forest_et_oob(_glue(call, estimator), forest, late.x, late.y, dst, score, slot[].trees,
        slot[].outputs, rows, cols, slot[].classifier, slot[].ints[_ET_P_SEED], tree_start, _late_draws(slot, rows),
        late.by_rows, not slot[].et, fraction, 0 if slot[].et else late.w, n_outputs, stride, colid_at != 0)
    if valid != rows:
        # scikit-learn's warning that some inputs have no out-of-bag estimate (the RF fit's RF_NOTICE_OOB_PARTIAL)
        member_notice_add(slot[].notices, MEMBER_NOTICE_FOREST, Float64(RF_NOTICE_OOB_PARTIAL))


def _poisson_moments(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin], estimator: String,
                     late: _LateRows, rows: Int, cols: Int, targets: Int, tree_start: Int,
                     colid_at: Int = 0) raises:
    """THE POISSON NODE COSTS (lane w707a): tree_.impurity and the pruning of a criterion='poisson' fit, a tree's or a
    forest's (lane w707c), need each node's sum of w y ln y,
    which the leaf pass does not keep: one XT_FOREST_POISSON_SUMS glue call over this fit's new trees and rows
    (ensemble/forest_poisson_units.mojo), whose [sum w y, sum w y ln y] a leaf and target take the place of the leaf's
    label sum and second moment in the node moments, which the pruning and tree_ fold (`_poisson_impurity`). The weights multiply
    the terms where the fit weighed its rows (ExtraTrees, and a fit without bootstrap) and steer the draws where a
    RandomForest's bootstrap did. Only such a fit calls it."""
    var bootstrap = slot[].ints[_ET_P_BOOTSTRAP] != 0
    var steers = bootstrap and not slot[].et
    var nodes = slot[].nodes
    var width = forest_moment_words(targets)
    if len(slot[].moments) < nodes * width:
        raise Error("RuntimeError: mojolearn core: the fitted " + estimator + " holds no node moments to prune")
    var sums = List[Float64](length=max(2 * nodes * targets, 1), fill=0.0)
    # (lane w1101, lane w1101b) `colid_at`: `_forest_oob`'s, for rows that hold a NaN
    var forest: List[Int] = [Int(slot[].offsets.unsafe_ptr()),
        colid_at if colid_at != 0 else Int(slot[].colid.unsafe_ptr()),
        Int(slot[].quesval.unsafe_ptr()), Int(slot[].left.unsafe_ptr())]
    _ = xt_forest_poisson_sums(_glue(call, estimator), forest, late.x, late.y, 0 if steers else late.w,
        late.w if steers else 0, Int(sums.unsafe_ptr()), slot[].trees, targets, rows, cols, slot[].ints[_ET_P_SEED],
        tree_start, _late_draws(slot, rows), _late_fraction(slot, rows),
        late.by_rows, not slot[].et, bootstrap, colid_at != 0)
    for i in range(nodes):  # small-loop(the trees' nodes: model structure, once per poisson fit)
        if Int(slot[].left[i]) != -1:
            continue
        for o in range(targets):  # small-loop(the targets)
            slot[].moments[i * width + 2 + 2 * o] = sums[2 * (i * targets + o)]
            slot[].moments[i * width + 3 + 2 * o] = sums[2 * (i * targets + o) + 1]


#: (lane w643b) the ExtraTrees layout's criterion slot (core/schema/extra_trees.json `criterion`, slot 21: 0 gini, 1
#: entropy / log_loss, 2 squared_error, 4 poisson, 5 gamma, 6 inverse_gaussian); the RF layout writes the same codes
#: into word 2 (`slot.criterion`), which the ExtraTrees layout leaves -1
comptime _ET_P_CRITERION = 21
#: (lane w732) the scalar that holds an ExtraTrees fit's resolved max_features: metadata word 4 of the export
#: (extratrees/mojolearn_trees_run.mojo: [trees, outputs, depth cap, max depth, max features, sampled rows]) after the
#: six words `_scalars` writes
comptime _ET_SCALAR_MAX_FEATURES = 10

#: (lane w643b) the fit option word of `ccp_alpha` (core/schema/tree.json, forest.json, extra_trees.json: pack
#: fit_option 0, free since the fit keyword `feature_importances` went, lane w520-s4); 0.0 grows the trees unpruned
comptime FM_OPTION_CCP_ALPHA = 0

#: (lane w652) the fit option words of scikit-learn's `monotonic_cst` (core/schema/tree.json, forest.json: pack
#: fit_option 8, the reader's list form, core/member_schema.mojo `_array_pack`): word 8 the constraint count plus one
#: (0: None or no option words; 1: an empty list, refused in scikit-learn's shape words), words 9 .. 8 + n one
#: constraint a feature. Word 8 lies past the class-weight dict's table [k, all-one, k weights]
#: at FM_OPTION_CW_TABLE for every k <= 4 (a constraint needs at most two classes); a longer table covers it, and the
#: table writers refuse to cover a given constraint (core/member_plan_cw.mojo `member_plan_cw_option_table`,
#: core/member_host_door.mojo `_class_weight_tables_multi`), so the words read here are always the constraint's.
comptime FM_OPTION_MONOTONIC = MEMBER_TREE_MONOTONIC_WORD


def _numpy_unique_ints(words: _F64P, start: Int, n: Int) -> String:
    """(audit w652a) numpy's print of np.unique of the `n` integer words at `start` (scikit-learn's value refusal
    shows `np.unique(monotonic_cst)`: sorted, each distinct value once, every element right-aligned to the widest, one
    space between: [2], [-1  2], [ 0  1  5]). Only on that refusal, once."""
    var seen = List[Int](capacity=n)
    for i in range(n):  # small-loop(the given constraints, on a refusal only)
        var v = Int(words[unsafe_offset=start + i])
        var j = 0
        for _ in range(len(seen)):  # small-loop(the distinct values so far: the sorted insertion point)
            if seen[j] >= v:
                break
            j += 1
        if j < len(seen) and seen[j] == v:
            continue
        seen.insert(j, v)
    var width = 0
    for k in range(len(seen)):  # small-loop(the distinct values: the widest print)
        width = max(width, String(seen[k]).byte_length())
    var shown = String("[")
    for k in range(len(seen)):  # small-loop(the distinct values)
        if k > 0:
            shown += " "
        var one = String(seen[k])
        for _ in range(width - one.byte_length()):  # small-loop(the pad of one value)
            shown += " "
        shown += one
    return shown + "]"


def _monotonic_words(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin], estimator: String,
                     cw_dict: Bool, cols: Int) raises -> List[Int32]:
    """THE MONOTONIC CONSTRAINTS of one fit (lane w652; the ExtraTrees layout since lane w707:
    extratrees/impl/decisiontree/batched_levelalgo/mono_device.mojo): the constraint words the images read (XF_W_MONOTONIC),
    empty for a fit without them (None packs word 0). scikit-learn's checks in its order and words
    (sklearn/tree/_classes.py:387-424, 1.9.1): several outputs, then the count against X's features (an empty list
    included), then the values (the reader refused a non-integer first; any other integer than -1, 0, 1 is refused
    here, with numpy's print of np.unique of the given values, as theirs), then a classifier's class
    count; a classifier's signs are then flipped, as theirs are (the trees constrain the probability of class 0;
    ensemble/monotonic_cst.mojo). One pass over n words, once per fit."""
    var out = List[Int32]()
    var at = FM_OPTION_MONOTONIC
    if call[].param_count <= at:
        return out^
    var options = _F64P(unsafe_from_address=call[].params)
    if cw_dict:
        # a dict class_weight's table reaching word 8 holds these words (no constraint was given: see the constant)
        var table = Int(options[unsafe_offset=FM_OPTION_CW_TABLE])
        if FM_OPTION_CW_TABLE + 2 + table > at:
            return out^
    var given = Int(options[unsafe_offset=at])
    if given == 0:
        return out^
    var n = given - 1  # (audit w652a) the reader packs the count plus one (`_array_pack`)
    if n < 0 or call[].param_count < at + 1 + n:
        raise Error("mojolearn: internal error (please report it): a forest member's monotonic_cst option words are [n, n constraints]")
    if call[].y.cols != 1:
        raise Error("ValueError: Monotonicity constraints are not supported with multiple outputs.")
    if n != cols:
        raise Error("ValueError: monotonic_cst has shape " + String(n) + " but the input data X has " + String(cols)
            + " features.")
    out = List[Int32](capacity=n)
    for i in range(n):  # small-loop(the features' constraints, once per fit)
        var v = options[unsafe_offset=at + 1 + i]
        if not (v == -1.0 or v == 0.0 or v == 1.0):
            raise Error("ValueError: monotonic_cst must be None or an array-like of -1, 0 or 1, but got "
                + _numpy_unique_ints(options, at + 1, n))
        out.append(Int32(Int(v)))
    if slot[].classifier:
        if call[].classes > 2:
            raise Error("ValueError: Monotonicity constraints are not supported with multiclass classification")
        # scikit-learn: "Binary classification trees are built by constraining probabilities of the *negative
        # class* ... all signs must be flipped" (_classes.py:418-424)
        for i in range(n):  # small-loop(the features' constraints, once per fit)
            out[i] = -out[i]
    return out^


# ---- A CONSTRAINED TREE'S NODE VALUES (lane w707a). scikit-learn stores every node's value clipped into its bounds
# (_tree.pyx:266-267 `clip_node_value` on the split nodes and the leaves alike), so tree_.value and a leaf that
# ccp_alpha makes of a split hold clipped values, while the impurities are of the unclipped ones. The images clip the
# leaves; the split nodes' values are formed here, once per constrained fit, right after the export: each tree's label
# sums (a classifier's class-0 weights) folded up from its leaves, the bounds pushed down from the root by the one body
# of the constraint's arithmetic (ensemble/monotonic_cst.mojo: a split's middle value from its children's unclipped
# values), each node's value clipped into them. The leaves are clipped once more by the same bounds, so every value a
# constrained tree can answer, pruned or not, obeys one set of bounds and the predictions stay monotone word for word.
#
# WHERE THE WORDS LIVE: in the node moments (FOREST_NODE_MOMENTS words a node), in the words an unconstrained tree leaves
# 0, so no block, no model-file entry and no other fit's bytes change: a split node's word 2 is its clipped value and its
# word 3 is MONO_MARK; a classifier leaf's word 2 is its unclipped class-0 weight and its word 3 MONO_MARK. A regressor's
# leaf keeps its label sum and second moment there. `_tree_constrained` reads the mark at the root.

comptime MONO_MARK = 1.0


@always_inline
def _tree_constrained(left: _I32P, moments: _F64P, classifier: Bool) -> Bool:
    """Whether the tree at `left` / `moments` was grown under monotonic_cst (the section note). A regressor whose root
    is a leaf has no bound to obey: False. An unconstrained split's or classifier's word 3 is 0."""
    return moments[unsafe_offset=3] == MONO_MARK and (classifier or Int(left[unsafe_offset=0]) != -1)


@always_inline
def _mono_node_value(raw: Float64, clipped: Float32) -> Float64:
    """A constrained node's float64 value: its unclipped one where the clip left it, else the bound."""
    return raw if Float32(raw) == clipped else Float64(clipped)


def _mono_finish_tree(left: _I32P, colid: _I32P, moments: _F64P, leaves: _F32P, nodes: Int, k: Int, classifier: Bool,
                      cst: _I32P, w: _F64P, sums: _F64P, lower: _F32P, upper: _F32P):
    """One constrained tree's values (the section note). `leaves` holds `k` words a node (a regressor's 1, a binary
    classifier's 2: the clipped and the unclipped class-0 probability, as the images' clip left them); `cst` one word a
    feature; the four scratch arrays one word a node. One tree's words only: the trees run in parallel."""
    var held = classifier
    for i in range(nodes - 1, -1, -1):  # small-loop(the tree's nodes, leaves first: weights and sums folded up)
        var l = Int(left[unsafe_offset=i])
        if l == -1:
            w[unsafe_offset=i] = moments[unsafe_offset=i * FOREST_NODE_MOMENTS + 1]
            if classifier:
                sums[unsafe_offset=i] = identical_mul64(Float64(leaves[unsafe_offset=i * k + 1]), w[unsafe_offset=i])
            else:
                sums[unsafe_offset=i] = moments[unsafe_offset=i * FOREST_NODE_MOMENTS + 2]
                held = held or sums[unsafe_offset=i] != 0.0 or moments[unsafe_offset=i * FOREST_NODE_MOMENTS + 3] != 0.0
        else:
            w[unsafe_offset=i] = w[unsafe_offset=l] + w[unsafe_offset=l + 1]
            sums[unsafe_offset=i] = sums[unsafe_offset=l] + sums[unsafe_offset=l + 1]
    if not held:
        # a regressor whose label sums and second moments are all 0: every target 0 (every value is 0, inside every
        # bound), or a route that exports none (`_ccp_prune_tree`'s -2 says so); the image's clipped leaves stand
        return
    lower[unsafe_offset=0] = mono_lowest()
    upper[unsafe_offset=0] = mono_highest()
    for i in range(nodes):  # small-loop(the tree's nodes, parents first: the bounds pushed down, the values clipped)
        var l = Int(left[unsafe_offset=i])
        var at = i * FOREST_NODE_MOMENTS
        if l == -1:
            var value = mono_clip(leaves[unsafe_offset=i * k], lower[unsafe_offset=i], upper[unsafe_offset=i])
            leaves[unsafe_offset=i * k] = value
            if classifier:
                leaves[unsafe_offset=i * k + 1] = ftz(Float32(1.0) - value)
                moments[unsafe_offset=at + 2] = sums[unsafe_offset=i]
                moments[unsafe_offset=at + 3] = MONO_MARK
            continue
        var raw = sums[unsafe_offset=i] / w[unsafe_offset=i] if w[unsafe_offset=i] > 0.0 else 0.0
        moments[unsafe_offset=at + 2] = _mono_node_value(raw, mono_clip(Float32(raw), lower[unsafe_offset=i], upper[unsafe_offset=i]))
        moments[unsafe_offset=at + 3] = MONO_MARK
        var left_value = Float32(sums[unsafe_offset=l] / w[unsafe_offset=l] if w[unsafe_offset=l] > 0.0 else 0.0)
        var right_value = Float32(sums[unsafe_offset=l + 1] / w[unsafe_offset=l + 1] if w[unsafe_offset=l + 1] > 0.0 else 0.0)
        var b = mono_child_bounds(cst[unsafe_offset=Int(colid[unsafe_offset=i])], lower[unsafe_offset=i], upper[unsafe_offset=i], mono_middle(left_value, right_value))
        lower[unsafe_offset=l] = b[0]
        upper[unsafe_offset=l] = b[1]
        lower[unsafe_offset=l + 1] = b[2]
        upper[unsafe_offset=l + 1] = b[3]


def _mono_finish(slot: _SlotPtr, cst: List[Int32], estimator: String) raises:
    """`_mono_finish_tree` over every tree of a constrained fit's export, one task a tree across the host's cores,
    before the pruning, the warm join and the out-of-bag pass read them. Host code on every column (the exported arrays
    are the host's), so every column writes the same words. A fit without monotonic_cst never calls it."""
    var trees = slot[].trees
    var total = len(slot[].colid)
    var classifier = slot[].classifier
    var k = slot[].outputs if classifier else 1
    if trees < 1 or total < 1 or len(slot[].offsets) != trees + 1 or len(slot[].moments) < total * FOREST_NODE_MOMENTS:
        raise Error("RuntimeError: mojolearn core: the fitted " + estimator + " holds no node moments")
    if classifier and k < 2:
        return  # ExtraTrees' one-class fit: one word a leaf, 1.0, which no bound moves
    var w = List[Float64](length=total, fill=0.0)
    var sums = List[Float64](length=total, fill=0.0)
    var lower = List[Float32](length=total, fill=0.0)
    var upper = List[Float32](length=total, fill=0.0)
    var off_p = _I32P(unsafe_from_address=Int(slot[].offsets.unsafe_ptr()))
    var left_p = _I32P(unsafe_from_address=Int(slot[].left.unsafe_ptr()))
    var col_p = _I32P(unsafe_from_address=Int(slot[].colid.unsafe_ptr()))
    var mom_p = _F64P(unsafe_from_address=Int(slot[].moments.unsafe_ptr()))
    var leaf_p = _F32P(unsafe_from_address=Int(slot[].leaves.unsafe_ptr()))
    var cst_p = _I32P(unsafe_from_address=Int(cst.unsafe_ptr()))
    var w_p = _F64P(unsafe_from_address=Int(w.unsafe_ptr()))
    var s_p = _F64P(unsafe_from_address=Int(sums.unsafe_ptr()))
    var lo_p = _F32P(unsafe_from_address=Int(lower.unsafe_ptr()))
    var hi_p = _F32P(unsafe_from_address=Int(upper.unsafe_ptr()))

    def finish_task(t: Int) {imm off_p, imm left_p, imm col_p, imm mom_p, imm leaf_p, imm cst_p, imm w_p, imm s_p,
                             imm lo_p, imm hi_p, imm k, imm classifier}:
        var base = Int(off_p[unsafe_offset=t])
        _mono_finish_tree(left_p.unsafe_offset(base), col_p.unsafe_offset(base), mom_p.unsafe_offset(base * FOREST_NODE_MOMENTS), leaf_p.unsafe_offset(base * k),
            Int(off_p[unsafe_offset=t + 1]) - base, k, classifier, cst_p, w_p.unsafe_offset(base), s_p.unsafe_offset(base), lo_p.unsafe_offset(base), hi_p.unsafe_offset(base))

    host_parallelize(finish_task, trees, total)
    _ = len(w)  # read through their addresses by the split above
    _ = len(sums)
    _ = len(lower)
    _ = len(upper)
    _ = len(cst)


#: (lane w1048) criterion='absolute_error' in both layouts' criterion words: the weighted median and the mean absolute
#: deviation, grown by ensemble/forest_absolute_*.mojo. Its node moments are [rows, weight, 0, the node's summed
#: absolute deviations] for EVERY node (ensemble/forest_absolute_export.mojo) and its leaves array every node's value
comptime FM_CRIT_ABSOLUTE = 3
#: (lane w1048) the word the schemas pack for the spelling criterion='friedman_mse' (core/schema/forest.json, tree.json,
#: extra_trees.json): scikit-learn 1.9 deprecates it and computes squared_error's splits, so every reader below sees
#: the squared error's code (`_fitted_criterion`) and the fit adds scikit-learn's FutureWarning as a notice
comptime FM_CRIT_FRIEDMAN = 9
#: the two criteria that need y > 0 (xtrees/trees_member_admit.mojo's codes, both layouts)
comptime _CRIT_GAMMA = 5
comptime _CRIT_INVERSE_GAUSSIAN = 6
comptime FM_CRIT_SQUARED = 2


def _criterion_word(slot: _SlotPtr) -> Int:
    """The state's criterion word as its schema packed it: word 2 for the RF layout, the criterion slot for the
    ExtraTrees layout; -1 when neither holds one."""
    if slot[].criterion >= 0:
        return slot[].criterion
    if slot[].et and len(slot[].ints) > _ET_P_CRITERION:
        return slot[].ints[_ET_P_CRITERION]
    return -1


def _fitted_criterion(slot: _SlotPtr) -> Int:
    """The fitted criterion's code (lane w643b): `_criterion_word`, with (lane w1048) the deprecated spelling
    'friedman_mse' read as the squared error it computes. Once per model read or per fit."""
    var word = _criterion_word(slot)
    return FM_CRIT_SQUARED if word == FM_CRIT_FRIEDMAN else word


def _fold_tree_moments(left: _I32P, moments: _F64P, leaves: _F32P, nodes: Int, k: Int, classifier: Bool, w: _F64P,
                       sy: _F64P, syy: _F64P, cw: _F64P):
    """One tree's node weights, label sums and second moments and, for a classifier, its class weights (each leaf's
    fractions times its weight), folded up from the leaves in decreasing node order (children follow their parent).
    `left` holds the tree's own child indices, `moments` its FOREST_NODE_MOMENTS words a node, `leaves` its k words a
    node. Moved unchanged out of `_tree_arrays` (lane w643b) so tree_ and the cost-complexity pruning read one body.
    A constrained binary classifier's class weights are the unclipped ones (lane w707a: `_tree_constrained`, word 2 of
    a leaf's moments), asked once a tree. Once per model read or per pruned tree; nothing per row."""
    if classifier and k == 2 and _tree_constrained(left, moments, True):
        for i in range(nodes - 1, -1, -1):  # small-loop(the tree's nodes, leaves first: the fold up)
            var l = Int(left[unsafe_offset=i])
            if l == -1:
                w[unsafe_offset=i] = moments[unsafe_offset=i * FOREST_NODE_MOMENTS + 1]
                cw[unsafe_offset=i * 2] = moments[unsafe_offset=i * FOREST_NODE_MOMENTS + 2]
                cw[unsafe_offset=i * 2 + 1] = w[unsafe_offset=i] - cw[unsafe_offset=i * 2]
            else:
                w[unsafe_offset=i] = w[unsafe_offset=l] + w[unsafe_offset=l + 1]
                cw[unsafe_offset=i * 2] = cw[unsafe_offset=l * 2] + cw[unsafe_offset=(l + 1) * 2]
                cw[unsafe_offset=i * 2 + 1] = cw[unsafe_offset=l * 2 + 1] + cw[unsafe_offset=(l + 1) * 2 + 1]
        return
    for i in range(nodes - 1, -1, -1):  # small-loop(the tree's nodes, leaves first: the fold up)
        var l = Int(left[unsafe_offset=i])
        if l == -1:
            var at = i * FOREST_NODE_MOMENTS
            w[unsafe_offset=i] = moments[unsafe_offset=at + 1]
            sy[unsafe_offset=i] = moments[unsafe_offset=at + 2]
            syy[unsafe_offset=i] = moments[unsafe_offset=at + 3]
            if classifier:
                for c in range(k):  # small-loop(the classes)
                    cw[unsafe_offset=i * k + c] = identical_mul64(Float64(leaves[unsafe_offset=i * k + c]), w[unsafe_offset=i])
            continue
        w[unsafe_offset=i] = w[unsafe_offset=l] + w[unsafe_offset=l + 1]
        sy[unsafe_offset=i] = sy[unsafe_offset=l] + sy[unsafe_offset=l + 1]
        syy[unsafe_offset=i] = syy[unsafe_offset=l] + syy[unsafe_offset=l + 1]
        if classifier:
            for c in range(k):  # small-loop(the classes)
                cw[unsafe_offset=i * k + c] = cw[unsafe_offset=l * k + c] + cw[unsafe_offset=(l + 1) * k + c]


@always_inline
def _class_impurity(cw: _F64P, at: Int, k: Int, weight: Float64, crit: Int) -> Float64:
    """The k class weights cw[at ..] of a node of weight `weight` as its impurity: gini 1 - sum p^2 (crit 0), else
    entropy in bits -sum p log2 p. ONE BODY (lane w695b: moved unchanged out of `_node_impurity`, the same arithmetic
    in the same order) for a one-output node (`_node_impurity`) and each output of a multi-output node
    (`_node_impurity_outputs`). Inlined: no call where `_node_impurity` had none. Every product pinned."""
    var acc = 0.0
    for c in range(k):  # small-loop(the classes)
        var p = cw[unsafe_offset=at + c] / weight if weight > 0.0 else 0.0
        if crit == 0:
            acc += identical_mul64(p, p)
        elif p > 0.0:
            acc -= identical_mul64(p, identical_log2_64(p))
    return 1.0 - acc if crit == 0 else acc


def _node_impurity_outputs(i: Int, n_outputs: Int, stride: Int, crit: Int, w: _F64P, cw: _F64P) -> Float64:
    """Node i's impurity of a MULTI-OUTPUT classifier (lane w695b), scikit-learn's (sklearn/tree/_criterion.pyx
    Gini / Entropy `node_impurity`: each output's impurity over its own classes, summed over the outputs in order and
    divided by n_outputs): output o's `stride` class weights lie at cw[i * n_outputs * stride + o * stride ..]
    (ensemble/forest_multi_output.mojo: the planes above an output's class count are 0 and add nothing). Once per
    node per tree_ build; nothing per row."""
    var total = 0.0
    var k = n_outputs * stride
    for o in range(n_outputs):  # small-loop(the outputs)
        total += _class_impurity(cw, i * k + o * stride, stride, w[unsafe_offset=i], crit)
    return total / Float64(n_outputs)


#: criterion='poisson' in both layouts' criterion words (`_ET_P_CRITERION`'s note)
comptime FM_CRIT_POISSON = 4


@always_inline
def _poisson_impurity(weight: Float64, sum_y: Float64, sum_y_log_y: Float64) -> Float64:
    """A node's half Poisson deviance (lane w707a), scikit-learn's (sklearn/tree/_criterion.pyx `poisson_loss`: sum
    w y ln(y / mean) / W, here (sum w y ln y - sum w y ln(mean)) / W), floored at 0 where rounding leaves a pure node
    below it; 0 for a node of no weight or no label sum, which no split makes."""
    if not (weight > 0.0 and sum_y > 0.0):
        return 0.0
    var loss = (sum_y_log_y - identical_mul64(sum_y, identical_log64(sum_y / weight))) / weight
    return loss if loss > 0.0 else 0.0


def _node_impurity(i: Int, k: Int, classifier: Bool, crit: Int, w: _F64P, sy: _F64P, syy: _F64P,
                   cw: _F64P) -> Float64:
    """Node i's impurity by the fitted criterion, as tree_.impurity states it (lane w643b: moved out of `_tree_arrays`,
    the same arithmetic in the same order): gini 1 - sum p^2, else entropy in bits -sum p log2 p (entropy and
    log_loss: scikit-learn's _utils.log is log2); a regressor's squared error E[y^2] - mean^2 floored at 0 (a NaN second
    moment passes through; 0 for a node of no weight); (lane w707a) criterion='poisson' the half Poisson deviance, with
    `syy` the sums of w y ln y (`_poisson_moments`). The squared error and that are the regressor criteria it serves: the
    caller asks it for nothing else. Every product pinned."""
    if classifier:
        return _class_impurity(cw, i * k, k, w[unsafe_offset=i], crit)
    if crit == FM_CRIT_POISSON:
        return _poisson_impurity(w[unsafe_offset=i], sy[unsafe_offset=i], syy[unsafe_offset=i])
    var imp = 0.0
    if w[unsafe_offset=i] > 0.0:
        var mean = sy[unsafe_offset=i] / w[unsafe_offset=i]
        imp = syy[unsafe_offset=i] / w[unsafe_offset=i] - identical_mul64(mean, mean)
        if imp < 0.0:
            imp = 0.0
    return imp


def _moment_width(slot: _SlotPtr) -> Int:
    """(lane w702) The words a node the held node moments take: FOREST_NODE_MOMENTS, or `forest_moment_words(t)` for a
    regressor fitted on t >= 2 targets (FOREST_NODE_MOMENTS there too for a state a file wrote before every target's
    were kept); 0 when none are held. One division, once per read of the block or of tree_."""
    return len(slot[].moments) // max(slot[].nodes, 1)


def _fold_target_moments(left: _I32P, moments: _F64P, nodes: Int, targets: Int, w: _F64P, sy: _F64P, syy: _F64P):
    """(lane w702) `_fold_tree_moments` for a MULTI-OUTPUT regressor's tree: `moments` holds
    `forest_moment_words(targets)` words a node; the node weights into `w` (nodes words), target o's label sums and
    second moments into `sy` / `syy` at [o * nodes, (o + 1) * nodes) (targets x nodes words each), each folded up from
    the leaves in decreasing node order. The targets are independent and run across the host's cores. Once per tree_
    build of such a tree; no other tree calls it."""
    var width = forest_moment_words(targets)
    for i in range(nodes - 1, -1, -1):  # small-loop(the tree's nodes, leaves first: the fold up)
        var l = Int(left[unsafe_offset=i])
        w[unsafe_offset=i] = moments[unsafe_offset=i * width + 1] if l == -1 else w[unsafe_offset=l] + w[unsafe_offset=l + 1]

    def target_task(o: Int) {imm left, imm moments, imm nodes, imm width, imm sy, imm syy}:
        var q = sy.unsafe_offset(o * nodes)
        var z = syy.unsafe_offset(o * nodes)
        for i in range(nodes - 1, -1, -1):  # small-loop(the tree's nodes, leaves first: one target's fold up)
            var l = Int(left[unsafe_offset=i])
            if l == -1:
                var at = i * width + 2 + 2 * o
                q[unsafe_offset=i] = moments[unsafe_offset=at]
                z[unsafe_offset=i] = moments[unsafe_offset=at + 1]
            else:
                q[unsafe_offset=i] = q[unsafe_offset=l] + q[unsafe_offset=l + 1]
                z[unsafe_offset=i] = z[unsafe_offset=l] + z[unsafe_offset=l + 1]

    host_parallelize(target_task, targets, targets * nodes)


def _node_impurity_targets(i: Int, nodes: Int, targets: Int, crit: Int, w: _F64P, sy: _F64P, syy: _F64P,
                           cw: _F64P) -> Float64:
    """Node i's impurity of a MULTI-OUTPUT regressor (lane w702), scikit-learn's (sklearn/tree/_criterion.pyx MSE
    `node_impurity`: the weighted mean of y^2 less the squared weighted mean, summed over the outputs and divided by
    n_outputs): each target's by the one-target body (`_node_impurity`) over its words (`_fold_target_moments`), in
    target order. A NaN second moment passes through. Once per node per tree_ build; nothing per row."""
    var total = 0.0
    for o in range(targets):  # small-loop(the targets)
        total += _node_impurity(i, 1, False, crit, w, sy.unsafe_offset(o * nodes), syy.unsafe_offset(o * nodes), cw)
    return total / Float64(targets)


def _abs_tree_words(moments: _F64P, nodes: Int, targets: Int, w: _F64P, sy: _F64P, syy: _F64P):
    """(lane w1048) One criterion='absolute_error' tree's node words for tree_ and the pruning, in the arrays the
    other criteria's folds fill: `w` every node's own weight (its moments' word 1), and, a target, `sy` 0 and `syy` the
    node's summed absolute deviations (word 3 + 2 o), at [o * nodes, (o + 1) * nodes). With a label sum of 0 the
    squared error's impurity body (`_node_impurity`: syy / w - (sy / w)^2) IS the mean absolute deviation, so no reader
    gains a branch a node. A median does not fold from the leaves, so the export holds every node's words
    (ensemble/forest_absolute_export.mojo) and nothing is summed here. Once per tree_ build or pruned tree."""
    var width = forest_moment_words(targets)
    var from_words = StepWords[DType.float64](moments)
    var weights = StepWords[DType.float64](w)
    var sums = StepWords[DType.float64](sy)
    var deviations = StepWords[DType.float64](syy)
    for i in range(nodes):  # small-loop(the tree's nodes)
        weights.store(i, from_words.load(i * width + 1))
        for o in range(targets):  # small-loop(the targets)
            sums.store(o * nodes + i, 0.0)
            deviations.store(o * nodes + i, from_words.load(i * width + 3 + 2 * o))


def _ccp_prune_tree[MULTI: Bool, PATH: Bool = False, ABS: Bool = False](
        left: _I32P, moments: _F64P, leaves: _F32P, nodes: Int, k: Int, classifier: Bool, crit: Int,
        alpha: Float64, w: _F64P, sy: _F64P, syy: _F64P, cw: _F64P, r_node: _F64P, r_branch: _F64P,
        parent: _I32P, n_leaves: _I64P, keep: _I32P, stride: Int, path: Int = 0) -> Int:
    """scikit-learn's minimal cost-complexity pruning of one grown tree (sklearn/tree/_tree.pyx 1.9.1
    `_cost_complexity_prune` with `_AlphaPruner`): R(t) = weighted_n_node_samples[t] * impurity[t] /
    weighted_n_node_samples[root]; each branch's leaf count and summed leaf cost; then, while the root is a split,
    the weakest link (the split of the smallest (R(t) - R(branch)) / (leaves - 1), the first in node order on a tie)
    is collapsed into a leaf unless its effective alpha exceeds `alpha`, and its ancestors' counts and costs follow.
    Writes keep[i] = 1 for the nodes of the pruned tree (a kept node whose children are gone is a new leaf) and
    returns their count; -1 when a node's impurity is NaN (a regression leaf past the fit's 32-bit label scale), -2
    when a regression leaf of nonzero value holds no label sum (an export without node moments: audit w643a).
    One tree's words only, so the trees run in parallel (`_ccp_prune`). The sums run leaves first in this
    layout's node order (children after their parent, siblings adjacent), so they are this library's words on
    every column, not scikit-learn's bit for bit; the pruned tree is the same.
    MULTI (lane w702a; a compile-time variant, so a fit on one output runs the statements it ran): a fit on several
    outputs, whose impurity is the mean of the outputs' as tree_'s is. A classifier's `k` words a node are its outputs'
    `stride` classes each (`_node_impurity_outputs`); a regressor's `k` is its targets, `sy` / `syy` k planes of
    `nodes` words (`_fold_target_moments`, `_node_impurity_targets`) and `stride` unread.
    PATH (lane w707a, a compile-time variant): the whole pruning path of the tree into `path` and its step count returned
    (`ccp_collapse_links`' PATH), for cost_complexity_pruning_path (`_ccp_path`)."""
    if nodes < 1:
        return 0
    var by_target = False
    comptime if MULTI:
        by_target = not classifier
    comptime if ABS:
        # (lane w1048; a compile-time variant, so every other fit runs the statements it ran) criterion=
        # 'absolute_error': every node's own weight and summed deviations (`_abs_tree_words`); nothing folds, and
        # the label-sum checks below do not apply (a pure leaf's deviations are 0 with a value that is not)
        _abs_tree_words(moments, nodes, k if by_target else 1, w, sy, syy)
    else:
        if by_target:
            _fold_target_moments(left, moments, nodes, k, w, sy, syy)
            for i in range(nodes):  # small-loop(the tree's leaves: every target's label sum held, as below)
                for o in range(k if Int(left[unsafe_offset=i]) == -1 and w[unsafe_offset=i] > 0.0 else 0):  # small-loop(the targets)
                    if (sy[unsafe_offset=o * nodes + i] == 0.0 and syy[unsafe_offset=o * nodes + i] == 0.0
                            and leaves[unsafe_offset=i * k + o] != Float32(0.0)):
                        return -2
        else:
            _fold_tree_moments(left, moments, leaves, nodes, k, classifier, w, sy, syy, cw)
        if not classifier and not by_target and not _tree_constrained(left, moments, False):
            # (audit w643a) a regression leaf whose value is not 0 has a label sum: an export that wrote no label sums
            # (all zero) would give every node impurity 0 and prune every tree to its root, so it is refused in words
            # (lane w707a: not asked of a constrained tree, whose label sums `_mono_finish_tree` found held: a leaf of
            # zero targets clipped to a bound above 0 has none)
            for i in range(nodes):  # small-loop(the tree's leaves: their label sums held; pruned fits only)
                if Int(left[unsafe_offset=i]) == -1 and w[unsafe_offset=i] > 0.0 and sy[unsafe_offset=i] == 0.0 and syy[unsafe_offset=i] == 0.0 and leaves[unsafe_offset=i] != Float32(0.0):
                    return -2
    var total = w[unsafe_offset=0]
    parent[unsafe_offset=0] = -1
    for i in range(nodes):  # small-loop(the tree's nodes: parents, node costs)
        keep[unsafe_offset=i] = 1
        var l = Int(left[unsafe_offset=i])
        if l != -1:
            parent[unsafe_offset=l] = Int32(i)
            parent[unsafe_offset=l + 1] = Int32(i)
        var imp: Float64
        comptime if MULTI:
            if by_target:
                imp = _node_impurity_targets(i, nodes, k, crit, w, sy, syy, cw)
            else:
                imp = _node_impurity_outputs(i, k // stride, stride, crit, w, cw)
        else:
            imp = _node_impurity(i, k, classifier, crit, w, sy, syy, cw)
        if imp != imp:
            return -1
        var r = 0.0
        if total > 0.0:
            r = identical_mul64(w[unsafe_offset=i], imp) / total
        r_node[unsafe_offset=i] = r
    # (lane w707) the weakest-link loop, one body with the boosting classes' stage trees (ensemble/ccp_weakest_link.mojo)
    return ccp_collapse_links[PATH](left, parent, r_node, r_branch, n_leaves, keep, nodes, alpha, path)


def _ccp_path[MULTI: Bool, ABS: Bool = False](slot: _SlotPtr, estimator: String) raises:
    """THE PRUNING PATH of a decision tree (lane w707a): scikit-learn's `cost_complexity_pruning_path` (sklearn/tree/
    _classes.py: a clone fitted with ccp_alpha=0.0, then _tree.pyx `ccp_pruning_path`): the effective alpha of every
    pruning step and the tree's summed leaf cost after it, the grown tree first at alpha 0, into the slot's FM_BLOCK_CCP_
    blocks. Called by a fit asked with FM_FIT_CCP_PATH (the core fits an unfitted twin, core/member_host_door.mojo
    `_fit_result_on_twin`), over the one tree it grew; the node costs by the pruning's own body."""
    var nodes = Int(slot[].offsets[1])
    var classifier = slot[].classifier
    var k = slot[].outputs if (classifier or MULTI) else 1
    var planes = k if MULTI and not classifier else 1
    var width = forest_moment_words(planes)
    if nodes < 1 or len(slot[].moments) < nodes * width:
        raise Error("RuntimeError: mojolearn core: the fitted " + estimator + " holds no node moments to prune")
    var w = List[Float64](length=nodes, fill=0.0)
    var sy = List[Float64](length=nodes * planes, fill=0.0)
    var syy = List[Float64](length=nodes * planes, fill=0.0)
    var cw = List[Float64](length=nodes * k if classifier else 1, fill=0.0)
    var r_node = List[Float64](length=nodes, fill=0.0)
    var r_branch = List[Float64](length=nodes, fill=0.0)
    var parent = List[Int32](length=nodes, fill=0)
    var n_leaves = List[Int64](length=nodes, fill=0)
    var keep = List[Int32](length=nodes, fill=0)
    var path = List[Float64](length=2 * nodes, fill=0.0)
    # ABS (lane w1048, a compile-time variant): criterion='absolute_error', whose node words do not fold
    var steps = _ccp_prune_tree[MULTI, True, ABS](
        _I32P(unsafe_from_address=Int(slot[].left.unsafe_ptr())),
        _F64P(unsafe_from_address=Int(slot[].moments.unsafe_ptr())),
        _F32P(unsafe_from_address=Int(slot[].leaves.unsafe_ptr())), nodes, k, classifier, _fitted_criterion(slot),
        inf[DType.float64](), _F64P(unsafe_from_address=Int(w.unsafe_ptr())),
        _F64P(unsafe_from_address=Int(sy.unsafe_ptr())), _F64P(unsafe_from_address=Int(syy.unsafe_ptr())),
        _F64P(unsafe_from_address=Int(cw.unsafe_ptr())), _F64P(unsafe_from_address=Int(r_node.unsafe_ptr())),
        _F64P(unsafe_from_address=Int(r_branch.unsafe_ptr())), _I32P(unsafe_from_address=Int(parent.unsafe_ptr())),
        _I64P(unsafe_from_address=Int(n_leaves.unsafe_ptr())), _I32P(unsafe_from_address=Int(keep.unsafe_ptr())),
        slot[].mo.stride if slot[].mo.multi() else 0, Int(path.unsafe_ptr()))
    if steps < 1:
        raise Error("NotImplementedError: " + _public_name(slot, estimator) + ": cost_complexity_pruning_path needs "
            + "each node's impurity, and " + (String("this fit's route exported no per-leaf label sums") if steps == -2
            else String("a leaf's second moment overflowed the fit's 32-bit label scale")))
    slot[].ccp_alphas = List[Float64](capacity=steps)
    slot[].ccp_impurities = List[Float64](capacity=steps)
    for s in range(steps):  # small-loop(the pruning steps: at most the tree's splits and one)
        slot[].ccp_alphas.append(path[s])
        slot[].ccp_impurities.append(path[nodes + s])
    _ = len(w)  # read through their addresses above
    _ = len(sy)
    _ = len(syy)
    _ = len(cw)
    _ = len(r_node)
    _ = len(r_branch)
    _ = len(parent)
    _ = len(n_leaves)
    _ = len(keep)


def _ccp_prune[MULTI: Bool, ABS: Bool = False](slot: _SlotPtr, alpha: Float64, estimator: String) raises -> Bool:
    """`ccp_alpha` > 0 (lane w643b, class A of docs/plans/refused_params_2026-12-23.tsv): every exported tree pruned by
    minimal cost-complexity pruning (`_ccp_prune_tree`, scikit-learn's _prune_tree after each tree's growth), right
    after the fit's export and before anything reads the model, so predict, predict_proba, apply, decision_path,
    tree_, get_depth / get_n_leaves, the lazy feature importances and ExtraTrees' out-of-bag pass all see the pruned
    trees. The node words are rewritten in place of the old ones, each tree's kept nodes in their old order (a split
    and its two children stay together, so siblings stay adjacent and after their parent); a collapsed split becomes
    a leaf whose value is its node's folded value (a classifier's weighted class fractions, a regressor's weighted
    mean), its moments its folded weight and sums, its gain 0. The trees run in parallel across the host's cores (two
    splits of one task a tree); the one serial loop is the driver loop over the trees for the new offsets. Host code
    on every column (the exported arrays are the host's; the GPU library's predict snapshot is built from them at the
    first predict), so every column writes the same words. Runs only for a fit that asked: a default fit never calls
    it. Returns whether a node was removed. MULTI (lane w702a): a fit on several outputs (`_ccp_prune_tree`); its
    collapsed split holds every target's mean and moments, a classifier's every output's class fractions."""
    var trees = slot[].trees
    var total = len(slot[].colid)
    var classifier = slot[].classifier
    var k = slot[].outputs if classifier else 1
    var width = FOREST_NODE_MOMENTS  # the moment words a node
    var planes = 1  # the label sums (and second moments) a node: a multi-output regressor's one a target
    var stride = 0  # a multi-output classifier's classes an output
    comptime if MULTI:
        if classifier:
            stride = slot[].mo.stride
            if stride < 1 or k != slot[].mo.planes():
                raise Error("RuntimeError: mojolearn core: the fitted " + estimator + " holds no class planes to prune")
        else:
            k = slot[].outputs
            planes = k
            width = forest_moment_words(k)
    if trees < 1 or total < 1 or len(slot[].offsets) != trees + 1 or len(slot[].moments) < total * width:
        raise Error("RuntimeError: mojolearn core: the fitted " + estimator + " holds no node moments to prune")
    var crit = _fitted_criterion(slot)
    var w = List[Float64](length=total, fill=0.0)
    var sy = List[Float64](length=total * planes, fill=0.0)
    var syy = List[Float64](length=total * planes, fill=0.0)
    var cw = List[Float64](length=total * k if classifier else 1, fill=0.0)
    var r_node = List[Float64](length=total, fill=0.0)
    var r_branch = List[Float64](length=total, fill=0.0)
    var parent = List[Int32](length=total, fill=0)
    var n_leaves = List[Int64](length=total, fill=0)
    var keep = List[Int32](length=total, fill=0)
    var kept = List[Int64](length=trees, fill=0)
    var off_p = _I32P(unsafe_from_address=Int(slot[].offsets.unsafe_ptr()))
    var left_p = _I32P(unsafe_from_address=Int(slot[].left.unsafe_ptr()))
    var mom_p = _F64P(unsafe_from_address=Int(slot[].moments.unsafe_ptr()))
    var leaf_p = _F32P(unsafe_from_address=Int(slot[].leaves.unsafe_ptr()))
    var w_p = _F64P(unsafe_from_address=Int(w.unsafe_ptr()))
    var sy_p = _F64P(unsafe_from_address=Int(sy.unsafe_ptr()))
    var syy_p = _F64P(unsafe_from_address=Int(syy.unsafe_ptr()))
    var cw_p = _F64P(unsafe_from_address=Int(cw.unsafe_ptr()))
    var rn_p = _F64P(unsafe_from_address=Int(r_node.unsafe_ptr()))
    var rb_p = _F64P(unsafe_from_address=Int(r_branch.unsafe_ptr()))
    var par_p = _I32P(unsafe_from_address=Int(parent.unsafe_ptr()))
    var nl_p = _I64P(unsafe_from_address=Int(n_leaves.unsafe_ptr()))
    var keep_p = _I32P(unsafe_from_address=Int(keep.unsafe_ptr()))
    var kept_p = _I64P(unsafe_from_address=Int(kept.unsafe_ptr()))
    var ck = k if classifier else 0  # the class-weight words a node (none for a regressor)

    def prune_task(t: Int) {imm off_p, imm left_p, imm mom_p, imm leaf_p, imm w_p, imm sy_p, imm syy_p, imm cw_p,
                            imm rn_p, imm rb_p, imm par_p, imm nl_p, imm keep_p, imm kept_p, imm k, imm ck,
                            imm classifier, imm crit, imm alpha, imm width, imm planes, imm stride}:
        var base = Int(off_p[unsafe_offset=t])
        var n = Int(off_p[unsafe_offset=t + 1]) - base
        kept_p[unsafe_offset=t] = Int64(_ccp_prune_tree[MULTI, False, ABS](left_p.unsafe_offset(base), mom_p.unsafe_offset(base * width), leaf_p.unsafe_offset(base * k), n, k,
            classifier, crit, alpha, w_p.unsafe_offset(base), sy_p.unsafe_offset(base * planes), syy_p.unsafe_offset(base * planes), cw_p.unsafe_offset(base * ck),
            rn_p.unsafe_offset(base), rb_p.unsafe_offset(base), par_p.unsafe_offset(base), nl_p.unsafe_offset(base), keep_p.unsafe_offset(base), stride))

    host_parallelize(prune_task, trees, total)
    var offsets = List[Int32](length=trees + 1, fill=0)
    for t in range(trees):  # driver-loop: over the forest's trees (each pruned tree's node count into the offsets)
        if kept[t] == -2:
            raise Error("NotImplementedError: " + _public_name(slot, estimator) + ": ccp_alpha needs each node's "
                + "impurity, and this fit's route exported no per-leaf label sums")
        if kept[t] < 0:
            raise Error("NotImplementedError: " + _public_name(slot, estimator) + ": ccp_alpha needs each node's "
                + "impurity, and a leaf's second moment overflowed the fit's 32-bit label scale")
        offsets[t + 1] = offsets[t] + Int32(kept[t])
    var nodes = Int(offsets[trees])
    if nodes == total:
        return False
    var colid = List[Int32](length=nodes, fill=0)
    var quesval = List[Float32](length=nodes, fill=0.0)
    var left = List[Int32](length=nodes, fill=-1)
    var leaves = List[Float32](length=nodes * k, fill=0.0)
    var counts = List[Int32](length=nodes, fill=0)
    var gains = List[UInt64](length=nodes, fill=UInt64(0))
    var moments = List[Float64](length=nodes * width, fill=0.0)
    var new_p = _I32P(unsafe_from_address=Int(offsets.unsafe_ptr()))
    var colid_p = _I32P(unsafe_from_address=Int(slot[].colid.unsafe_ptr()))
    var ques_p = _F32P(unsafe_from_address=Int(slot[].quesval.unsafe_ptr()))
    var counts_p = _I32P(unsafe_from_address=Int(slot[].counts.unsafe_ptr()))
    var has_counts = len(slot[].counts) >= total
    var gains_p = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(slot[].gains.unsafe_ptr()))
    var has_gains = len(slot[].gains) >= total
    var colid2 = _I32P(unsafe_from_address=Int(colid.unsafe_ptr()))
    var ques2 = _F32P(unsafe_from_address=Int(quesval.unsafe_ptr()))
    var left2 = _I32P(unsafe_from_address=Int(left.unsafe_ptr()))
    var leaves2 = _F32P(unsafe_from_address=Int(leaves.unsafe_ptr()))
    var counts2 = _I32P(unsafe_from_address=Int(counts.unsafe_ptr()))
    var gains2 = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(gains.unsafe_ptr()))
    var mom2 = _F64P(unsafe_from_address=Int(moments.unsafe_ptr()))

    def write_task(t: Int) {imm off_p, imm new_p, imm left_p, imm mom_p, imm leaf_p, imm colid_p, imm ques_p,
                            imm counts_p, imm has_counts, imm gains_p, imm has_gains, imm w_p, imm sy_p, imm syy_p,
                            imm cw_p, imm nl_p, imm keep_p, imm colid2, imm ques2, imm left2, imm leaves2,
                            imm counts2, imm gains2, imm mom2, imm k, imm ck, imm classifier, imm width}:
        # the words a node: a compile-time constant for a fit on one output
        var words = width if MULTI else FOREST_NODE_MOMENTS
        var base = Int(off_p[unsafe_offset=t])
        var n = Int(off_p[unsafe_offset=t + 1]) - base
        var dst_base = Int(new_p[unsafe_offset=t])
        var constrained = _tree_constrained(left_p.unsafe_offset(base), mom_p.unsafe_offset(base * words), classifier)  # once a tree
        var rank = 0
        for i in range(n):  # small-loop(the tree's nodes: each kept node's new index, reusing its leaf-count word)
            if keep_p[unsafe_offset=base + i] != 0:
                nl_p[unsafe_offset=base + i] = Int64(rank)
                rank += 1
        for i in range(n):  # small-loop(the tree's nodes: the kept ones written in their old order)
            var g = base + i
            if keep_p[unsafe_offset=g] == 0:
                continue
            var d = dst_base + Int(nl_p[unsafe_offset=g])
            var l = Int(left_p[unsafe_offset=g])
            if has_counts:
                counts2[unsafe_offset=d] = counts_p[unsafe_offset=g]
            if l != -1 and keep_p[unsafe_offset=base + l] != 0:
                colid2[unsafe_offset=d] = colid_p[unsafe_offset=g]
                ques2[unsafe_offset=d] = ques_p[unsafe_offset=g]
                left2[unsafe_offset=d] = Int32(nl_p[unsafe_offset=base + l])
                if has_gains:
                    gains2[unsafe_offset=d] = gains_p[unsafe_offset=g]
                for c in range(k):  # small-loop(the node's leaf words)
                    leaves2[unsafe_offset=d * k + c] = leaf_p[unsafe_offset=g * k + c]
                for m in range(words):  # small-loop(the node's moment words)
                    mom2[unsafe_offset=d * words + m] = mom_p[unsafe_offset=g * words + m]
            elif l == -1 or ABS:
                # a leaf: its own words. (lane w1048) ABS, a compile-time constant (False folds out of every other
                # fit's test): a collapsed split of a criterion='absolute_error' tree too, whose own value (its median,
                # in the leaves array) and own moments (its summed deviations) are held for every node and do not
                # fold from its leaves
                colid2[unsafe_offset=d] = colid_p[unsafe_offset=g]
                ques2[unsafe_offset=d] = ques_p[unsafe_offset=g]
                left2[unsafe_offset=d] = -1
                if has_gains:
                    gains2[unsafe_offset=d] = gains_p[unsafe_offset=g]
                for c in range(k):  # small-loop(the leaf's words)
                    leaves2[unsafe_offset=d * k + c] = leaf_p[unsafe_offset=g * k + c]
                for m in range(words):  # small-loop(the leaf's moment words)
                    mom2[unsafe_offset=d * words + m] = mom_p[unsafe_offset=g * words + m]
                comptime if ABS:
                    if l != -1:
                        # the collapsed split is a leaf: column 0, threshold 0, gain 0, the layout's defaults
                        StepWords[DType.int32](colid2).store(d, Int32(0))
                        StepWords[DType.float32](ques2).store(d, Float32(0.0))
                        if has_gains:
                            StepWords[DType.uint64](gains2).store(d, UInt64(0))
            else:
                # a collapsed split: a leaf (colid 0, quesval 0, left -1, gain 0: the defaults) holding its node's
                # folded value and moments
                var wt = w_p[unsafe_offset=g]
                comptime if MULTI:
                    if not classifier:
                        # (lane w702a) every target's: its plane of the tree's folded sums (`_fold_target_moments`)
                        for o in range(k):  # small-loop(the targets)
                            var at = base * k + o * n + i
                            leaves2[unsafe_offset=d * k + o] = Float32(sy_p[unsafe_offset=at] / wt if wt > 0.0 else 0.0)
                            mom2[unsafe_offset=d * words + 2 + 2 * o] = sy_p[unsafe_offset=at]
                            mom2[unsafe_offset=d * words + 3 + 2 * o] = syy_p[unsafe_offset=at]
                        mom2[unsafe_offset=d * words] = mom_p[unsafe_offset=g * words]
                        mom2[unsafe_offset=d * words + 1] = wt
                        continue
                if classifier:
                    for c in range(k):  # small-loop(the classes: the weighted class fractions)
                        var frac = 0.0
                        if wt > 0.0:
                            frac = cw_p[unsafe_offset=base * ck + i * k + c] / wt
                        leaves2[unsafe_offset=d * k + c] = Float32(frac)
                else:
                    var mean = 0.0
                    if wt > 0.0:
                        mean = sy_p[unsafe_offset=g] / wt
                    leaves2[unsafe_offset=d] = Float32(mean)
                mom2[unsafe_offset=d * words] = mom_p[unsafe_offset=g * words]
                mom2[unsafe_offset=d * words + 1] = wt
                mom2[unsafe_offset=d * words + 2] = sy_p[unsafe_offset=g]
                mom2[unsafe_offset=d * words + 3] = syy_p[unsafe_offset=g]
                if constrained:
                    # (lane w707a) the node's clipped value, held at its split's word 2 (`_mono_finish_tree`)
                    leaves2[unsafe_offset=d * k] = Float32(mom_p[unsafe_offset=g * words + 2])
                    if classifier:
                        leaves2[unsafe_offset=d * k + 1] = ftz(Float32(1.0) - leaves2[unsafe_offset=d * k])
                        mom2[unsafe_offset=d * words + 2] = cw_p[unsafe_offset=base * ck + i * k]
                        mom2[unsafe_offset=d * words + 3] = MONO_MARK

    host_parallelize(write_task, trees, total)
    _ = len(w)  # read through their addresses by both splits above
    _ = len(sy)
    _ = len(syy)
    _ = len(cw)
    _ = len(r_node)
    _ = len(r_branch)
    _ = len(parent)
    _ = len(n_leaves)
    _ = len(keep)
    slot[].offsets = offsets^
    slot[].colid = colid^
    slot[].quesval = quesval^
    slot[].left = left^
    slot[].leaves = leaves^
    if has_counts:
        slot[].counts = counts^
    if has_gains:
        slot[].gains = gains^
    slot[].moments = moments^
    slot[].nodes = nodes
    if len(slot[].scalars) > 2:
        slot[].scalars[2] = Float64(nodes)
    return True


#: (lane w520-s4a) a DecisionTree's tree_, scikit-learn's Tree as named arrays (by name only), FM_BLOCK_TREE + k:
#: 0 children_left, 1 children_right (int64, -1 at a leaf), 2 feature (int64, -2 at a leaf), 3 threshold (float64, -2
#: at a leaf; the split goes left when x <= threshold), 4 value (float64 nodes x outputs x classes: a classifier's
#: weighted class fractions, a regressor's weighted mean), 5 impurity, 6 n_node_samples (int64), 7
#: weighted_n_node_samples (float64), 8 node_count and 9 max_depth (int64 one word each). Built at the first read
#: (`_tree_arrays`) from the fitted arrays and the node moments the export kept (FM_BLOCK_NODE_MOMENTS): no fit cost.
comptime FM_BLOCK_TREE = MEMBER_BLOCK_FAMILY + 40
comptime FM_TREE_ITEMS = 10


def _tree_arrays(slot: _SlotPtr, estimator: String) raises:
    """tree_ once per fit or import, at its first read, from what the fitted tree stores: the node moments
    (FM_BLOCK_NODE_MOMENTS: each node's rows, each leaf's weight and, for a regressor, its label sum and second
    moment, kept by the leaf pass and the export's node loop) and the leaves' values. The internal nodes' weights,
    sums and a classifier's class weights (each leaf's fractions times its weight) are folded up from the leaves in
    decreasing node order (children follow their parent); then each node's value and impurity by the fitted
    criterion: gini, or entropy in bits (entropy and log_loss); the squared error E[y^2] - mean^2. Every product
    pinned (identical_mul64), the logs the identical body: the same words on every column. A tree with no moments
    (a model file written before they were kept) has no tree_."""
    if len(slot[].tree_i64) == FM_TREE_ITEMS:
        return
    var name = _public_name(slot, estimator)
    if len(slot[].offsets) < 2 or len(slot[].moments) < Int(slot[].offsets[1]) * FOREST_NODE_MOMENTS:
        raise Error("AttributeError: '" + name + "' object has no attribute 'tree_'")
    # (lane w695b) A FIT ON SEVERAL OUTPUTS has a tree_ too, as scikit-learn's (it was refused "tree_ is served for a
    # fit on one output"): a node's `k` words are its leaf's (a multi-output classifier's n_outputs x stride class
    # fractions, each output's block in turn; a multi-output regressor's weighted mean per target), folded up by the
    # leaves' weights as a one-output classifier's are. `value` is nodes x k. The impurity is scikit-learn's mean of the
    # outputs': a classifier's by `_node_impurity_outputs`, a regressor's by `_node_impurity_targets` from each target's
    # label sum and second moment (lane w702; its `value` the targets' label sums over the weight, as a one-target
    # regressor's). A state read from a file that kept one target's moments serves every item but impurity, which says
    # so in words (`tree_impurity_note`, as for the deviance criteria).
    var nodes = Int(slot[].offsets[1])
    var k = slot[].outputs if (slot[].classifier or slot[].outputs > 1) else 1
    var width = _moment_width(slot)
    var by_target = not slot[].classifier and k > 1 and width == forest_moment_words(k)
    var folded = slot[].classifier or (k > 1 and not by_target)  # the leaves' k words folded up by weight (`cw`)
    var n_out = slot[].mo.n_outputs if slot[].mo.multi() else 1
    var sums = nodes * k if by_target else nodes  # the words of `sy` and `syy`: a node's, or a node's per target
    var w = List[Float64](length=max(nodes, 1), fill=0.0)
    var sy = List[Float64](length=max(sums, 1), fill=0.0)
    var syy = List[Float64](length=max(sums, 1), fill=0.0)
    var cw = List[Float64](length=max(nodes * k, 1) if folded else 1, fill=0.0)
    var depth = List[Int](length=max(nodes, 1), fill=0)
    var max_depth = 0
    for i in range(nodes):  # small-loop(the tree's nodes: each child's depth is its parent's plus one)
        var l = Int(slot[].left[i])
        if l != -1:
            depth[l] = depth[i] + 1
            depth[l + 1] = depth[i] + 1
        max_depth = max(max_depth, depth[i])
    # the fold up (lane w643b: moved unchanged into `_fold_tree_moments`, the one body the cost-complexity pruning
    # reads too; the same words in the same order)
    var w_p = _F64P(unsafe_from_address=Int(w.unsafe_ptr()))
    var sy_p = _F64P(unsafe_from_address=Int(sy.unsafe_ptr()))
    var syy_p = _F64P(unsafe_from_address=Int(syy.unsafe_ptr()))
    var cw_p = _F64P(unsafe_from_address=Int(cw.unsafe_ptr()))
    var crit = _fitted_criterion(slot)
    # (lane w1048) criterion='absolute_error': every node's own weight and summed deviations (`_abs_tree_words`); a
    # median does not fold from the leaves. One compare a tree_ build
    var absolute = not slot[].classifier and crit == FM_CRIT_ABSOLUTE
    var mom_p = _F64P(unsafe_from_address=Int(slot[].moments.unsafe_ptr()))
    # (audit w1048a) the children's words taken once for the three readers below (was taken at each)
    var kids_p = _I32P(unsafe_from_address=Int(slot[].left.unsafe_ptr()))
    if absolute:
        _abs_tree_words(mom_p, nodes, k if by_target else 1, w_p, sy_p, syy_p)
    elif by_target:
        _fold_target_moments(kids_p, mom_p, nodes, k, w_p, sy_p, syy_p)
    else:
        _fold_tree_moments(kids_p, mom_p,
            _F32P(unsafe_from_address=Int(slot[].leaves.unsafe_ptr())), nodes, k, folded, w_p, sy_p, syy_p, cw_p)
    # the regressor criteria `_node_impurity` has (lane w707b: poisson; lane w1048: the absolute error, whose words
    # make the squared error's body the mean absolute deviation)
    var served = crit == 2 or crit == FM_CRIT_POISSON or absolute
    var impurity_known = slot[].classifier or (served and k == 1)
    var left = List[Int64](capacity=nodes)
    var right = List[Int64](capacity=nodes)
    var feature = List[Int64](capacity=nodes)
    var threshold = List[Float64](capacity=nodes)
    var value = List[Float64](capacity=nodes * k)
    var impurity = List[Float64](capacity=nodes)
    var samples = List[Int64](capacity=nodes)
    var weighted = List[Float64](capacity=nodes)
    for i in range(nodes):  # small-loop(the tree's nodes)
        var l = Int(slot[].left[i])
        left.append(Int64(-1) if l == -1 else Int64(l))
        right.append(Int64(-1) if l == -1 else Int64(l + 1))
        feature.append(Int64(-2) if l == -1 else Int64(slot[].colid[i]))
        # (lane w1101) a node that sends every number left and the missing values right stores the largest float32;
        # scikit-learn's tree_.threshold reads inf there, and so do export_text and export_graphviz
        threshold.append(-2.0 if l == -1 else (
            inf[DType.float64]() if slot[].quesval[i] == MISSING_ALL_LEFT else Float64(slot[].quesval[i])))
        samples.append(Int64(slot[].moments[i * width]))
        weighted.append(w[i])
        if folded:
            for c in range(k):  # small-loop(the classes, or a multi-output fit's k leaf words)
                var p = cw[i * k + c] / w[i] if w[i] > 0.0 else 0.0
                value.append(p)
        else:
            var mean = sy[i] / w[i] if w[i] > 0.0 else 0.0
            value.append(mean)
        # (lane w643b) the node's impurity by the one body the cost-complexity pruning reads (`_node_impurity`: the
        # same arithmetic that was written here, in the same order)
        var imp = 0.0
        if impurity_known and n_out > 1:
            imp = _node_impurity_outputs(i, n_out, slot[].mo.stride, crit, w_p, cw_p)  # (lane w695b)
        elif impurity_known:
            imp = _node_impurity(i, k, slot[].classifier, crit, w_p, sy_p, syy_p, cw_p)
        impurity.append(imp)
    if by_target:
        # (lane w702) a multi-output regressor's values (each target's mean) and impurities, in a pass of their own over
        # its nodes, so the node loop above is every other tree's unchanged (it appended target 0's mean a node, which
        # this replaces)
        impurity_known = served
        value = List[Float64](length=nodes * k, fill=0.0)
        for i in range(nodes):  # small-loop(the tree's nodes)
            if w[i] > 0.0:
                for o in range(k):  # small-loop(the targets)
                    value[i * k + o] = sy[o * nodes + i] / w[i]
            if impurity_known:
                impurity[i] = _node_impurity_targets(i, nodes, k, crit, w_p, sy_p, syy_p, cw_p)
    elif not absolute and k <= 2 and _tree_constrained(kids_p, mom_p, slot[].classifier):
        # (lane w707a) a tree grown under monotonic_cst: every node's value clipped into its bounds, as scikit-learn
        # stores it (`_mono_finish_tree`); the impurities above are of the unclipped values, as theirs
        for i in range(nodes):  # small-loop(the tree's nodes)
            var v = slot[].moments[i * width + 2]
            if Int(slot[].left[i]) == -1:
                v = _mono_node_value(value[i * k], slot[].leaves[i * k])
            value[i * k] = v
            if k == 2:
                value[i * k + 1] = 1.0 - v
    if absolute:
        # (lane w1048) criterion='absolute_error': every node's value is its own weighted median (clipped into its
        # bounds under monotonic_cst, as scikit-learn stores it), which the export holds a node in the leaves array;
        # in a pass of its own, so the node loop above is every other tree's unchanged
        for i in range(nodes * k):  # small-loop(the tree's node values)
            value[i] = Float64(slot[].leaves[i])
    # (lane w686) THE FOUR FOLD LISTS ARE NAMED AGAIN HERE, after the last read through w_p .. cw_p (AGENTS.md part 6:
    # Mojo frees a local at its last named use). Since lane w643b moved the fold into `_fold_tree_moments`, `syy` was
    # last named where `syy_p` was taken: it was freed before the fold wrote through `syy_p`, so the root's second
    # moment landed in the freed block's free-list word (the C estimator smoke's DecisionTreeRegressor on y = 0 .. 11:
    # sum y^2 = 506.0 = 0x407FA00000000000, the address the allocator then followed inside the next List of this
    # size, `_export` -> `_tree_export` -> here). Four length reads once per tree_ build, outside every loop.
    _ = len(w)
    _ = len(sy)
    _ = len(syy)
    _ = len(cw)
    if not slot[].classifier and impurity_known:
        for i in range(nodes):  # small-loop(the tree's nodes: a NaN second moment marks a leaf past the 32-bit scale)
            if impurity[i] != impurity[i]:
                impurity_known = False
    slot[].tree_impurity_note = String("")
    if not impurity_known:
        # gamma and inverse_gaussian are this library's criteria, which scikit-learn has no impurity for (they need sum
        # log y and sum 1 / y a node). A squared error's NaN marks a label past the fit's 32-bit scale
        var why = String("criterion's deviance needs per-node sums of log y the fit does not keep")
        if crit == 2 and k > 1 and not by_target:
            # (lane w702) a multi-output regressor read from a file older than every target's second moment
            why = String("its model file holds one target's second moment (it was saved before every target's was kept); "
                + "fit and save the model again")
        elif crit == 2:
            why = String("its second moment overflowed the fit's 32-bit label scale")
        slot[].tree_impurity_note = (String("NotImplementedError: ") + name + ".tree_.impurity is not available "
            + "for this fit: " + why)
    slot[].tree_i64 = [left^, right^, feature^, List[Int64](), List[Int64](), List[Int64](), samples^, List[Int64](),
                       [Int64(nodes)], [Int64(max_depth)]]
    slot[].tree_f64 = [List[Float64](), List[Float64](), List[Float64](), threshold^, value^, impurity^,
                       List[Float64](), weighted^, List[Float64](), List[Float64]()]


def _tree_export(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin], estimator: String) raises:
    """tree_'s item `call.block - FM_BLOCK_TREE` (by name, `_tree_arrays` at the first read)."""
    _tree_arrays(slot, estimator)
    var item = call[].block - FM_BLOCK_TREE
    var nodes = Int(slot[].tree_i64[8][0])
    if item == 5 and slot[].tree_impurity_note.byte_length() > 0:
        raise Error(slot[].tree_impurity_note)  # a criterion or overflow whose impurity the fit cannot give: in words
    if item == 3 or item == 5 or item == 7:
        call[].dst = MemberMatrix(Int(slot[].tree_f64[item].unsafe_ptr()), 1, nodes, MEMBER_F64)
    elif item == 4:
        var k = len(slot[].tree_f64[4]) // max(nodes, 1)
        call[].dst = MemberMatrix(Int(slot[].tree_f64[4].unsafe_ptr()), nodes, k, MEMBER_F64)
    else:
        call[].dst = MemberMatrix(Int(slot[].tree_i64[item].unsafe_ptr()), 1, len(slot[].tree_i64[item]), MEMBER_I64)


def _require_fitted(slot: _SlotPtr, estimator: String) raises:
    if not slot[].fitted:
        raise Error("NotFittedError: This " + estimator + " instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")


def _public_name(slot: _SlotPtr, estimator: String) -> String:
    """The public class name of the state's kind for a refusal the public surface also raises (lane CAPI,
    2026-12-05: the schema's names, core/schema/forest.json; the family word "RandomForest" / "ExtraTrees" /
    "DecisionTree" plus Classifier / Regressor). Built only on a refusal path: nothing on a call that passes.
    """
    if slot[].rte:
        return String("RandomTreesEmbedding")  # (lane w665) the embedding's warm-start refusals name it
    return estimator + (String("Classifier") if slot[].classifier else String("Regressor"))


def _width(slot: _SlotPtr, x: MemberMatrix, estimator: String) raises:
    if x.cols != slot[].features:
        raise Error("ValueError: X has " + String(x.cols) + " features, but " + _public_name(slot, estimator)
            + " is expecting " + String(slot[].features) + " features as input.")


def _vote(slot: _SlotPtr, q: _Query, dst: Int) raises:
    """The rows' votes or values (flat float32 at `dst`) on the state's route. A kept snapshot is pinned for the
    kernel (`_hold` / `_let_go`, THE TREE RESIDENT BOUND)."""
    var held = _hold(slot)
    var x = q.x
    var wrote = 0
    try:
        wrote = _vote_run(slot, q, dst)
    finally:
        if held:
            _let_go(slot)
    if wrote != x.rows:
        raise Error("RuntimeError: forest prediction wrote " + String(wrote) + " of " + String(x.rows) + " rows")


def _vote_run(slot: _SlotPtr, q: _Query, dst: Int) raises -> Int:
    """`_vote`'s kernel on the prepared route (the snapshot pinned by the caller when one is kept)."""
    var x = q.x
    var wrote = 0
    if q.store_id >= 0:
        # XF_RESIDENT_ROWS: the fold's rows taken on the device (resident route)
        wrote = xf_resident_rows(slot[].key, 0, slot[].snapshot, q.store_id, q.index, dst, x.rows, x.cols,
                                 slot[].outputs)
    elif slot[].route == FOREST_ROUTE_SEQUENTIAL:
        var model = _model_addresses(slot)
        # The RF regressor's sequential walk averages (`rf_predict_reg`); the
        # other kinds vote (`rf_predict_proba` / `et_predict`).
        wrote = xf_predict(slot[].key, model, x.data, dst, x.rows, x.cols, slot[].trees, slot[].outputs,
            not slot[].classifier and not slot[].et, slot[].marked != 0)
    elif slot[].route == FOREST_ROUTE_STRICT:
        wrote = xf_strict_predict(slot[].key, slot[].snapshot, x.data, dst, x.rows, x.cols, slot[].outputs)
    else:
        wrote = xf_resident_predict(slot[].key, slot[].snapshot, x.data, dst, x.rows, x.cols, slot[].outputs)
    return wrote


def _codes(slot: _SlotPtr, q: _Query, dst: Int, wide: Bool) raises:
    """A classifier's int32 class codes at `dst`: the resident fused labels
    where the image serves them, else the first-max argmax of the vote.
    `wide` (a MEMBER_I64 destination): int64 codes, the argmax written in
    int64 directly as the estimator's door did (its fused labels route is
    int32: a caller that asks int64 there gets them widened once)."""
    _ensure_prepared(slot)
    var x = q.x
    if slot[].labels:
        # The fused labels are int32; a MEMBER_I64 destination gets them widened once (the public adapter asks
        # int32 on this route, as the door returned).
        var narrow = List[Int32]()
        var target = dst
        if wide:
            narrow = List[Int32](length=x.rows, fill=0)
            target = Int(narrow.unsafe_ptr())
        var wrote = 0
        # THE TREE RESIDENT BOUND: the snapshot pinned for the kernel (built again if it was evicted).
        var held = _hold(slot)
        try:
            if q.store_id >= 0:
                wrote = xf_resident_rows(slot[].key, 1, slot[].snapshot, q.store_id, q.index, target, x.rows, x.cols,
                                         slot[].outputs)
            else:
                wrote = xf_resident_labels(slot[].key, slot[].snapshot, x.data, target, x.rows, x.cols,
                                           slot[].outputs)
        finally:
            if held:
                _let_go(slot)
        if wrote != x.rows:
            raise Error("RuntimeError: forest label prediction wrote " + String(wrote) + " of " + String(x.rows) + " rows")
        if wide:
            _widen_codes(Int(narrow.unsafe_ptr()), dst, x.rows)
        _ = len(narrow)  # read through its address by the widening above
        return
    var votes = List[Float32](length=x.rows * slot[].outputs, fill=0.0)
    _vote(slot, q, Int(votes.unsafe_ptr()))
    if wide:
        _argmax_rows[True](Int(votes.unsafe_ptr()), dst, x.rows, slot[].outputs)
    else:
        _argmax_rows(Int(votes.unsafe_ptr()), dst, x.rows, slot[].outputs)
    _ = len(votes)


def _multi_codes(slot: _SlotPtr, q: _Query, dst: Int, wide: Bool) raises:
    """A multi-output classifier's int32 codes rows x n_outputs at `dst` (lane trees-multi2, audit trees-multioutput
    C): `_codes`' rule per output. Where the image serves the fused labels (`slot.labels`: a GPU image) the vote stays
    on the device and the argmax runs there per output block (XF_RESIDENT_LABELS / XF_RESIDENT_ROWS mode 1 with the
    output groups: ensemble/forest_inference_model.mojo `_labels_on`), one read of the codes; a MEMBER_I64 `dst` gets
    them widened once. Otherwise (a host image: the CPU column) the vote then `multi_output_argmax` across the host's
    cores, as before. Each output's first-max class on both columns."""
    _ensure_prepared(slot)
    var x = q.x
    var n_out = slot[].mo.n_outputs
    if slot[].labels:
        var narrow = List[Int32]()
        var target = dst
        if wide:
            narrow = List[Int32](length=max(x.rows * n_out, 1), fill=0)
            target = Int(narrow.unsafe_ptr())
        var wrote = 0
        # THE TREE RESIDENT BOUND: the snapshot pinned for the kernel (built again if it was evicted).
        var held = _hold(slot)
        try:
            if q.store_id >= 0:
                wrote = xf_resident_rows(slot[].key, 1, slot[].snapshot, q.store_id, q.index, target, x.rows, x.cols,
                                         slot[].outputs, n_out)
            else:
                wrote = xf_resident_labels(slot[].key, slot[].snapshot, x.data, target, x.rows, x.cols,
                                           slot[].outputs, n_out)
        finally:
            if held:
                _let_go(slot)
        if wrote != x.rows:
            raise Error("RuntimeError: forest label prediction wrote " + String(wrote) + " of " + String(x.rows) + " rows")
        if wide:
            _widen_codes(Int(narrow.unsafe_ptr()), dst, x.rows * n_out)
        _ = len(narrow)  # read through its address by the widening above
        return
    var votes = List[Float32](length=max(x.rows * slot[].outputs, 1), fill=Float32(0))
    _vote(slot, q, Int(votes.unsafe_ptr()))
    if wide:
        multi_output_argmax[True](Int(votes.unsafe_ptr()), dst, x.rows, slot[].mo)
    else:
        multi_output_argmax[False](Int(votes.unsafe_ptr()), dst, x.rows, slot[].mo)
    _ = len(votes)  # read through its address above


def _multi_predict(slot: _SlotPtr, q: _Query, call: MutPointer[MemberCall, MutUntrackedOrigin], proba: Bool,
                   estimator: String) raises:
    """A multi-output classifier's predict / predict_proba (lane trees-multioutput): predict is each output's
    first-max class (`_multi_codes`: on the device where the image serves the fused labels, lane trees-multi2; int32
    codes rows x n_outputs, int64 into a MEMBER_I64 dst); predict_proba the forest's vote on the state's route (rows x
    `n_outputs * stride`, each output's block averaged over the trees) with each output's probability columns side by
    side (rows x the counts' sum; float64 into a MEMBER_F64 dst). The vote's scratch is one allocation per call."""
    var rows = q.x.rows
    if not proba:
        var wide = call[].dst.dtype == MEMBER_I64
        _dense(call[].dst, MEMBER_I64 if wide else MEMBER_I32, "the prediction buffer (class codes)", estimator)
        if call[].dst.rows != rows or call[].dst.cols != slot[].mo.n_outputs:
            raise Error("ValueError: the prediction buffer holds one class code per output, one row per row of X")
        _multi_codes(slot, q, call[].dst.data, wide)
        return
    var votes = List[Float32](length=max(rows * slot[].outputs, 1), fill=Float32(0))
    var wide = call[].dst.dense_host(MEMBER_F64)
    if not wide:
        _dense(call[].dst, MEMBER_F32, "the probability buffer", estimator)
    if call[].dst.rows != rows or call[].dst.cols != slot[].mo.proba_cols():
        raise Error("ValueError: the probability buffer holds every output's class probabilities, one row per "
            + "row of X")
    _vote(slot, q, Int(votes.unsafe_ptr()))
    if wide:
        multi_output_compact[True](Int(votes.unsafe_ptr()), call[].dst.data, rows, slot[].mo)
    else:
        multi_output_compact[False](Int(votes.unsafe_ptr()), call[].dst.data, rows, slot[].mo)
    _ = len(votes)  # read through its address above


def _predict_handed(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin], proba: Bool,
                    estimator: String) raises:
    """THE DEVICE HAND-OFF's dst of PREDICT / PREDICT_PROBA (lane w1027, audit w1027a; core/member_abi.mojo
    MEMBER_DEVICE_DST_PREDICT): the answer left in the caller's slot as float32 rows: a regressor's values (rows x
    targets), a classifier's float32 vote (rows x classes; several outputs: each output's classes side by side, rows x
    the counts' sum, predict_proba's own columns).
    ON THE DEVICE on the resident route of a GPU image (`_slot_dev_rows`): the kernel's output buffer goes into the
    slot device to device (ensemble/forest_inference_model.mojo `_predict_into_buffers`; several devices: the owners'
    finished outputs, joined on the first owner's device, cross to the slot's device, `ResidentForest.predict_rows_into`
    and ensemble/forest_inference_pool.mojo `PooledForest.predict_rows_onto`; the output word is the slot's fold word,
    as X's is), and none comes home. A classifier of several outputs whose
    outputs have different class counts votes into a slot of its own (rows x outputs x the largest count) and its
    columns are gathered into the caller's on the device (core/member_device_io.mojo `member_handoff_columns`: the
    bytes `multi_output_compact` copies on the host).
    REFUSED IN WORDS: a classifier's predict. Its answer is class codes, integers, and a hand-off slot is float32 rows:
    every reader of a slot would read their bits as numbers. (Was: the codes uploaded as int32 words into the float32
    slot; no caller asked, and a caller that did was answered wrongly without a word.)
    THE FALLBACK, counted (core/member_device_io.mojo `member_handoff_write_view`: one crossing, RUC_HANDOFF, which the
    check of "no host step between device steps" reads): the sequential and the strict route, which ARE host walks
    (the inference engine the caller named: `_query_handoff` brings X home for them too), and an image with no device
    store: the route's own call into words this call owns, then one upload into the slot.
    Once per call that hands a slot; nothing per row here."""
    _require_fitted(slot, estimator)
    var view = call[].dst
    var rows = call[].row_index.rows if call[].row_index.rows > 0 else call[].x.rows
    if slot[].classifier and not proba:
        raise Error("TypeError: a " + estimator + " member's predict answers class codes, which a hand-off slot of "
                    + "float32 rows does not hold: ask predict_proba into the slot, or predict into host words")
    if proba and not slot[].classifier:
        member_unsupported(estimator, MEMBER_OP_PREDICT_PROBA)
    var cols = slot[].mo.proba_cols() if slot[].mo.multi() else slot[].outputs
    if (view.dtype != MEMBER_F32 or view.stride != view.cols or view.offset != 0 or view.rows != rows
            or view.cols != cols):
        raise Error("ValueError: the prediction slot holds " + String(cols) + " float32 words per row of X")
    _ensure_prepared(slot)
    if (slot[].route != FOREST_ROUTE_SEQUENTIAL and slot[].route != FOREST_ROUTE_STRICT
            and _slot_dev_rows(slot, call)):
        var q = _query_rows(slot, call, estimator)
        _width(slot, q.x, estimator)
        if cols == slot[].outputs:
            _vote(slot, q, member_x_word(view))
        else:
            # several outputs of different class counts: the vote's rows x outputs x stride block in a slot of this
            # call's own, then each output's own columns into the caller's slot, on the device
            var whole = member_handoff_new(call[].route, rows, slot[].outputs)
            try:
                _vote(slot, q, fold_x_word(whole.slot))
                var kept = List[Int32](capacity=cols)
                for o in range(slot[].mo.n_outputs):  # small-loop(the outputs)
                    for c in range(slot[].mo.counts[o]):  # small-loop(one output's classes)
                        kept.append(Int32(o * slot[].mo.stride + c))
                member_handoff_columns(call[].route, whole.view(), kept, view, 0, 1.0)
            finally:
                member_handoff_free(whole)  # (after the gather returned: the store's free waits for its context)
        _ = len(q.x_fold)  # the walk above read the gathered rows
        _ = len(q.wide)
        return
    var home = List[Float32](length=max(rows * cols, 1), fill=Float32(0))
    var at = Int(home.unsafe_ptr())
    call[].dst = MemberMatrix(at, rows, cols, MEMBER_F32)
    try:
        _predict_host(slot, call, proba, estimator)  # (never `_predict`: no function here calls its own caller)
    finally:
        call[].dst = view
    member_handoff_write_view(call[].route, view, at)
    call[].crossed += 1
    _ = len(home)  # written by the call above and read by the upload


def _predict(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin], proba: Bool, estimator: String) raises:
    """PREDICT / PREDICT_PROBA: into the caller's host words (`_predict_host`, the body as it was), or (lane w1027) into
    its hand-off slot (`_predict_handed`). One compare for a call into host words."""
    if member_is_handoff(call[].dst):
        if not proba and slot[].mo.multi() and call[].dst.dtype == MEMBER_I32:
            _codes_handed(slot, call, estimator)
            return
        _predict_handed(slot, call, proba, estimator)
        return
    _predict_host(slot, call, proba, estimator)


def _codes_handed(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin], estimator: String) raises:
    """The predict of a classifier of SEVERAL OUTPUTS into a hand-off slot of rows x outputs int32 codes (lane w1196;
    MEMBER_DEVICE_DST_CODES): the votes `_predict_handed` leaves in a slot of this call's own, then the first largest class of
    each output there, as `_multi_codes` reads it. Before, a session's labels of such a fit came home, and so did its score's.
    One prediction and three launches an output."""
    _require_fitted(slot, estimator)
    var view = call[].dst
    var rows = call[].row_index.rows if call[].row_index.rows > 0 else call[].x.rows
    if view.rows != rows or view.cols != slot[].mo.n_outputs or view.stride != view.cols or view.offset != 0:
        raise Error("ValueError: the prediction slot holds one int32 class code per output, one row per row of X")
    var votes = member_handoff_new(call[].route, rows, slot[].mo.proba_cols())
    try:
        call[].dst = votes.view()
        _predict_handed(slot, call, True, estimator)
        member_votes_codes(call[].route, votes, slot[].mo.counts, view)
    finally:
        call[].dst = view
        member_handoff_free(votes)


def _predict_host(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin], proba: Bool,
                  estimator: String) raises:
    _require_fitted(slot, estimator)
    var q = _query_rows(slot, call, estimator)
    var x = q.x
    _width(slot, x, estimator)
    var rows = x.rows
    if slot[].mo.multi():
        # THE MULTI-OUTPUT CLASSIFIER (lane trees-multioutput): one compare for every other predict
        _multi_predict(slot, q, call, proba, estimator)
    elif proba:
        if not slot[].classifier:
            member_unsupported(estimator, MEMBER_OP_PREDICT_PROBA)
        # a float64 buffer (every classifier's public dtype, its OUTPUTS answer below; scikit-learn's): the float32
        # vote into a scratch, then one widening pass; a caller's float32 buffer (an ensemble member's) is voted into
        # directly. One compare otherwise
        var wide = call[].dst.dense_host(MEMBER_F64)
        if not wide:
            _dense(call[].dst, MEMBER_F32, "the probability buffer", estimator)
        if call[].dst.rows != rows or call[].dst.cols != slot[].outputs:
            raise Error("ValueError: the probability buffer holds one row of class probabilities per row of X")
        if wide:
            var words = rows * slot[].outputs
            # zeroed, as the RESULT buffer the float32 path votes into (core/member_host_door.mojo `first`)
            var held = List[Float32](length=max(words, 1), fill=Float32(0))
            _vote(slot, q, Int(held.unsafe_ptr()))
            _widen_proba(Int(held.unsafe_ptr()), call[].dst.data, words)
            _ = len(held)  # read by the widening above
        else:
            _vote(slot, q, call[].dst.data)
    elif call[].dst.rows != rows or call[].dst.cols != (1 if slot[].classifier else slot[].outputs):
        # a regressor writes its leaf width (lane trees-multi2: rows x targets for a multi-output fit, else one)
        raise Error("ValueError: the prediction buffer holds one value per row of X and target")
    elif slot[].classifier:
        # int32 codes, or int64 (MEMBER_I64: the dtype the estimator's door returned off the fused labels route).
        var wide = call[].dst.dtype == MEMBER_I64
        _dense(call[].dst, MEMBER_I64 if wide else MEMBER_I32, "the prediction buffer (class codes)", estimator)
        _codes(slot, q, call[].dst.data, wide)
    else:
        _dense(call[].dst, MEMBER_F32, "the prediction buffer", estimator)
        _vote(slot, q, call[].dst.data)
    _ = len(q.x_fold)  # the walk above read the gathered rows
    _ = len(q.wide)


def _multi_score(slot: _SlotPtr, q: _Query, call: MutPointer[MemberCall, MutUntrackedOrigin], rows: Int,
                 weights: Int) raises:
    """A multi-output classifier's score (lane trees-multioutput): y the codes rows x n_outputs (the core codes each
    output's labels by that output's classes), under a row index the base's rows read through the same index; the
    predicted codes (`_multi_predict`'s argmax) against them, a row counted when every output agrees. `weights`
    (audit w1048a; 0: none) the address of the rows' float32 sample weights: each row's miss word
    (core/member_labels.mojo `member_labels_subset_misses`) is then weighed by the library's one weighted accuracy
    against a truth of zeros, as the composed score of the host door does."""
    var n_out = slot[].mo.n_outputs
    if call[].y.rows != call[].x.rows or call[].y.cols != n_out:
        raise Error("ValueError: y holds " + String(call[].y.cols) + " label columns for a fit of "
            + String(n_out) + " outputs (or another row count than X)")
    var y_fold = List[Int32]()
    var y_addr = call[].y.data
    if call[].row_index.rows > 0:
        y_fold = List[Int32](length=max(rows * n_out, 1), fill=0)
        _take_rows_i32_wide(call[].y.data, q.index, rows, n_out, Int(y_fold.unsafe_ptr()))
        y_addr = Int(y_fold.unsafe_ptr())
    var codes = List[Int32]()
    var hits = 0
    _ensure_prepared(slot)
    if weights != 0:
        # the weighted score: the codes predicted as below, then each row's miss word weighed (one compare a score)
        codes = List[Int32](length=max(rows * n_out, 1), fill=0)
        var codes_at = Int(codes.unsafe_ptr())
        _multi_codes(slot, q, codes_at, False)
        var missed = member_labels_subset_misses(y_addr, codes_at, rows, n_out)
        var zeros = List[Int32](length=max(rows, 1), fill=Int32(0))
        call[].value = seam_score_accuracy_weighted(Int(zeros.unsafe_ptr()), Int(missed.unsafe_ptr()), rows, 2, weights)
        _ = len(codes)
        _ = len(y_fold)
        _ = len(missed)
        _ = len(zeros)
        return
    if q.store_id >= 0 and slot[].labels and rows > 0:
        # XF_RESIDENT_ROWS mode 2 with the output groups (lane trees-multi2): the fold's rows x n_outputs codes read
        # ON THE DEVICE against the per-output argmax; one word (the rows whose every output agrees) comes back
        var held = _hold(slot)  # THE TREE RESIDENT BOUND: pinned for the kernel
        try:
            hits = xf_resident_rows(slot[].key, 2, slot[].snapshot, q.store_id, q.index, y_addr, rows, q.x.cols,
                                    slot[].outputs, n_out)
        finally:
            if held:
                _let_go(slot)
    else:
        codes = List[Int32](length=max(rows * n_out, 1), fill=0)
        _multi_codes(slot, q, Int(codes.unsafe_ptr()), False)
        hits = multi_output_subset_hits(Int(codes.unsafe_ptr()), y_addr, rows, n_out)
    _ = len(codes)
    _ = len(y_fold)
    call[].value = Float64(hits) / Float64(rows) if rows > 0 else 0.0


def _score(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin], estimator: String) raises:
    """A classifier's accuracy (the estimator's `score`): matching codes /
    rows. A regressor's R^2 is not published: the caller predicts and runs
    its own metric."""
    _require_fitted(slot, estimator)
    if not slot[].classifier:
        member_unsupported(estimator, MEMBER_OP_SCORE)
    # (audit w1047a / w1048a) score(sample_weight=) in the member itself: the weights' address (0: none), checked
    # once (one column, X's rows, finite); the codes are predicted as for a plain score and the weighing is the
    # library's ONE weighted accuracy body (core/seam_metrics.mojo), as for every other member. Under a row index
    # the weights are the base's, read through the same rows as y
    var weights = member_score_weights(call, estimator)
    var q = _query_rows(slot, call, estimator)
    var x = q.x
    _width(slot, x, estimator)
    _dense(call[].y, MEMBER_I32, "y (class codes)", estimator)
    var rows = x.rows
    var w_fold = List[Float32]()
    if weights != 0 and call[].row_index.rows > 0:
        w_fold = List[Float32](length=max(rows, 1), fill=0.0)
        var base_weights = weights
        weights = Int(w_fold.unsafe_ptr())
        _take_rows_i32(base_weights, q.index, rows, weights)  # four-byte words: the float32 weights
    if slot[].mo.multi():
        # THE MULTI-OUTPUT CLASSIFIER (lane trees-multioutput): scikit-learn's multi-output accuracy, the share of
        # rows whose every output is predicted (subset accuracy). One compare for every other score
        _multi_score(slot, q, call, rows, weights)
        _ = len(q.x_fold)
        _ = len(q.wide)
        _ = len(w_fold)
        return
    if call[].y.rows != call[].x.rows:
        # w51-native (job 0105 parity_a members row 21): the one score refusal (core/member_abi.mojo)
        raise member_score_lengths_refusal(call[].x.rows, call[].y.rows)
    if call[].y.cols != 1:
        raise Error("ValueError: Found input variables with inconsistent numbers of samples")
    # Under a row index y is the base's column, read through the same rows.
    var y_fold = List[Int32]()
    var y_addr = call[].y.data
    if call[].row_index.rows > 0:
        var index = q.index
        y_fold = List[Int32](length=rows, fill=0)
        _take_rows_i32(call[].y.data, index, rows, Int(y_fold.unsafe_ptr()))
        y_addr = Int(y_fold.unsafe_ptr())
    var codes = List[Int32]()
    var hits = 0
    var weighed = 0.0
    _ensure_prepared(slot)
    if weights == 0 and q.store_id >= 0 and slot[].labels and rows > 0:
        # XF_RESIDENT_ROWS mode 2 (lane vdf-scope-trees3): the fold's y is
        # read ON THE DEVICE against the codes the snapshot made of the rows
        # it took there; one word (the matching count) comes back, no codes.
        # (A weighted score takes the codes branch: the count is one integer.)
        var held = _hold(slot)  # THE TREE RESIDENT BOUND: pinned for the kernel
        try:
            hits = xf_resident_rows(slot[].key, 2, slot[].snapshot, q.store_id, q.index, y_addr, rows, x.cols,
                                    slot[].outputs)
        finally:
            if held:
                _let_go(slot)
    else:
        codes = List[Int32](length=rows, fill=0)
        _codes(slot, q, Int(codes.unsafe_ptr()), False)
        if weights != 0:
            weighed = seam_score_accuracy_weighted(y_addr, Int(codes.unsafe_ptr()), rows, slot[].outputs, weights)
        else:
            hits = _count_equal(Int(codes.unsafe_ptr()), y_addr, rows)
    _ = len(codes)
    _ = len(q.x_fold)
    _ = len(y_fold)
    _ = len(q.wide)
    var by_weight = weights != 0
    _ = len(w_fold)  # named after the last read through `weights`, its address under a row index (AGENTS.md part 6)
    if by_weight:
        call[].value = weighed
        return
    call[].value = Float64(hits) / Float64(rows) if rows > 0 else 0.0


def _imp_held(slot: _SlotPtr) -> Bool:
    """Whether the state answers feature_importances_: computed (a fit that asked, or an import), or computable at the
    first read from the fit's split gains (lane w520-s4a). One length test each."""
    return len(slot[].imp) > 0 or len(slot[].gains) > 0


def _lazy_importances(slot: _SlotPtr) raises:
    """feature_importances_ at its first read (lane w520-s4a): folded from the split gains the fit's export wrote
    (ensemble/forest_importance_body.mojo `forest_importances_fold` from zeros, the arithmetic of the fit-time
    importance pass), then kept in `imp` (a save writes it; the gains are dropped). Once per model; no fit pays for it.
    (Audit w665a: the fold's accumulator is kept too, `imp_acc`, `features` words: THE WARM START continues it with
    the new trees' gains, so the gains are dropped here as before lane w665, which had kept them for the state's life.)"""
    if len(slot[].gains) == 0:
        return
    # (lane w610a) each tree's own vector too (`tree_imp`, trees x features: the shares the fold forms anyway), so
    # `estimators_[i].feature_importances_` is served and a save keeps it (the walk's FM_BLOCK_TREE_IMPORTANCES); a fit
    # that computed either at the fit (parameter word 10, FM_FLAG_TREE_IMPORTANCE) keeps its own
    # (lane w1001) and the fold runs for the accumulator alone where the fit computed both (a Bagging's one forest, which
    # a set_params(warm_start=True) may ask to grow after its trees were read): once per model, at that first read
    if len(slot[].imp) == 0 or len(slot[].tree_imp) == 0 or len(slot[].imp_acc) == 0:
        var per_tree = List[Float32]()
        var acc = List[UInt64](length=max(slot[].features, 0), fill=UInt64(0))
        var imp = forest_importances_fold(slot[].offsets, slot[].left, slot[].colid, slot[].counts,
                                          slot[].gains, slot[].trees, slot[].features, per_tree,
                                          len(slot[].tree_imp) == 0, acc)
        if len(slot[].imp) == 0:
            slot[].imp = imp^
        if len(slot[].tree_imp) == 0:
            slot[].tree_imp = per_tree^
        slot[].imp_acc = acc^
    slot[].gains = List[UInt64]()


def _tree_imp_held(slot: _SlotPtr) -> Bool:
    """Whether the state answers each tree's importances (FM_BLOCK_TREE_IMPORTANCES): kept (a batched Bagging's fit, an
    import, an earlier first read) or computable at the first read from the fit's split gains (lane w610a; one length
    test each), so the index walk counts the block the same before and after `_lazy_importances`."""
    return len(slot[].tree_imp) > 0 or len(slot[].gains) > 0


def _acc_held(slot: _SlotPtr) -> Bool:
    """(audit w665a) Whether the state answers its importance accumulator (FM_BLOCK_IMP_ACC): kept (a fold, an import)
    or formed by the fold `_lazy_importances` runs at the first read (gains held), so the index walk counts the block the
    same before and after the fold. Two length tests."""
    return len(slot[].imp_acc) > 0 or len(slot[].gains) > 0


def _block_count(slot: _SlotPtr) -> Int:
    """The index walk's length: the six blocks, the importances when held, then (lane META-SAVE) the out-of-bag
    outputs and score when held and the fit loop when recorded. One length test each. (Audit w665a: then the
    importance accumulator when held, `_acc_held`.)"""
    var count = _BLOCKS + 1 if _imp_held(slot) else _BLOCKS
    if _tree_imp_held(slot):
        count += 1  # lane w6-core: each tree's importances (FM_BLOCK_TREE_IMPORTANCES), after imp (lane w610a: every fit)
    if len(slot[].counts) > 0:
        count += 1  # THE NODE COUNTS (FM_BLOCK_NODE_COUNTS), after the per-tree importances
    if len(slot[].moments) > 0:
        count += 1  # (lane w520-s4a) tree_'s NODE MOMENTS (FM_BLOCK_NODE_MOMENTS), after the node counts
    if len(slot[].missing) > 0:
        count += 1  # (lane w1101) THE MISSING SIDES (FM_BLOCK_MISSING_LEFT), after the node moments
    if len(slot[].oob_score) > 0:
        count += 2
    if len(slot[].fit_loop_ms) >= 2:
        count += 1
    if slot[].mo.multi():
        count += 1  # FM_BLOCK_CLASSES_PER_OUTPUT (lane trees-multioutput)
    if _acc_held(slot):
        count += 1  # (audit w665a) FM_BLOCK_IMP_ACC, after every other block
    return count


def _block_of(slot: _SlotPtr, index: Int) raises -> Int:
    if index < 0 or index >= _block_count(slot):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: this forest member has " + String(_block_count(slot)) + " fitted blocks")
    if index < 5:
        return MEMBER_BLOCK_FAMILY + index
    if index == 5:
        return MEMBER_BLOCK_SCALARS
    var at = index - 6
    if _imp_held(slot):
        if at == 0:
            return MEMBER_BLOCK_FEATURE_IMPORTANCES
        at -= 1
    if _tree_imp_held(slot):
        # lane w6-core (FOLLOWUPS w4-core-owed): in the walk, so a saved and reloaded batched Bagging's trees keep their
        # own feature_importances_ (ensemble/meta_admit_result.mojo `_batched_trees`); was by name only, lost at a save
        if at == 0:
            return FM_BLOCK_TREE_IMPORTANCES
        at -= 1
    if len(slot[].counts) > 0:
        # THE NODE COUNTS: in the walk, so a saved and reloaded (or cloned) state keeps them
        if at == 0:
            return FM_BLOCK_NODE_COUNTS
        at -= 1
    if len(slot[].moments) > 0:
        # (lane w520-s4a) tree_'s node moments: in the walk, so a saved and reloaded state keeps tree_
        if at == 0:
            return FM_BLOCK_NODE_MOMENTS
        at -= 1
    if len(slot[].missing) > 0:
        # (lane w1101) the missing sides: in the walk, so a saved and reloaded (or cloned) state keeps them
        if at == 0:
            return FM_BLOCK_MISSING_LEFT
        at -= 1
    if len(slot[].oob_score) > 0:
        if at == 0:
            return FM_BLOCK_OOB
        if at == 1:
            return FM_BLOCK_OOB_SCORE
        at -= 2
    if len(slot[].fit_loop_ms) >= 2:
        if at == 0:
            return FM_BLOCK_FIT_LOOP_MS
        at -= 1
    if slot[].mo.multi():
        if at == 0:
            return FM_BLOCK_CLASSES_PER_OUTPUT  # a multi-output state's block (`_block_count`)
        at -= 1
    return FM_BLOCK_IMP_ACC  # (audit w665a) the walk's last block when held (`_acc_held`; the count admitted it)


def _export(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin], estimator: String) raises:
    """A view of one fitted block. The slot owns the words; they stay valid
    until this state's next fit, import or free."""
    _require_fitted(slot, estimator)
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        block = _block_of(slot, block)
    if block >= MEMBER_BLOCK_FAMILY and block <= MEMBER_BLOCK_FAMILY + 4:
        # The five model arrays, the slot's own.
        var index = block - MEMBER_BLOCK_FAMILY
        var model = _model_addresses(slot)
        var address = model[index]
        if index == 4:
            call[].dst = MemberMatrix(address, slot[].nodes, slot[].outputs, MEMBER_F32)
        else:
            call[].dst = MemberMatrix(address, 1, _model_count(slot, index), _dtype_of(index))
    elif block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block >= FM_BLOCK_TREE and block < FM_BLOCK_TREE + FM_TREE_ITEMS and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        _tree_export(slot, call, estimator)  # (lane w520-s4a) a DecisionTree's tree_, by name
    elif slot[].rte and block >= FM_BLOCK_RTE_FOREST and block <= FM_BLOCK_RTE_FOREST + 6:
        # forest_ (lane lack-a2; decision (d) with "state_fitted" 6, core/member_host_door.mojo
        # `member_host_attribute_state`): the embedding's forest as a fitted ExtraTreesRegressor state of the saved
        # form. FM_BLOCK_RTE_FOREST its spec words: kind 1 (ExtraTreesRegressor), then `fm_saved_words` of a public
        # regressor of this layout (the import constructors' one body); + 1 the scalars, + 2 .. + 6 the five model
        # arrays, in the order the import takes them (the scalars first, the leaves last). By name only.
        if block == FM_BLOCK_RTE_FOREST:
            var saved = fm_saved_words(1.0, slot[].et, slot[].groves)
            var words = List[Float64](capacity=1 + len(saved))
            words.append(1.0)
            for k in range(len(saved)):  # small-loop(the saved form's NEW words, once per forest_ read)
                words.append(saved[k])
            slot[].rte_forest = words^
            call[].dst = MemberMatrix(Int(slot[].rte_forest.unsafe_ptr()), 1, len(slot[].rte_forest), MEMBER_F64)
        elif block == FM_BLOCK_RTE_FOREST + 1:
            call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
        else:
            var index = block - FM_BLOCK_RTE_FOREST - 2
            var model = _model_addresses(slot)
            if index == 4:
                call[].dst = MemberMatrix(model[index], slot[].nodes, slot[].outputs, MEMBER_F32)
            else:
                call[].dst = MemberMatrix(model[index], 1, _model_count(slot, index), _dtype_of(index))
    elif block == FM_BLOCK_IMP_ACC:
        # (audit w665a) THE IMPORTANCE ACCUMULATOR (by name, and the index walk's last block when held): its soft
        # binary64 words as float64 bits, one a feature (copied, never read as floats); formed by the first fold
        _lazy_importances(slot)
        if len(slot[].imp_acc) == 0:
            raise Error("AttributeError: this " + estimator + " holds no importance accumulator (made from its arrays, "
                + "or loaded from a model file written without it)")
        call[].dst = MemberMatrix(Int(slot[].imp_acc.unsafe_ptr()), 1, len(slot[].imp_acc), MEMBER_F64)
    elif block == FM_BLOCK_TREE_IMPORTANCES:
        # each tree's own importances (FM_FLAG_TREE_IMPORTANCE), trees x features; by name, and in the index walk when
        # held (lane w6-core: `_block_of`); (lane w610a) folded from the fit's split gains at the first read
        _lazy_importances(slot)
        if len(slot[].tree_imp) == 0 or slot[].features < 1:
            raise Error("AttributeError: this " + estimator + " member was fitted without per-tree importances")
        call[].dst = MemberMatrix(Int(slot[].tree_imp.unsafe_ptr()), len(slot[].tree_imp) // slot[].features,
                                  slot[].features, MEMBER_F32)
    elif block == FM_BLOCK_NODE_COUNTS:
        # THE NODE COUNTS (by name, and in the index walk when held): each node's training row count (a weighted
        # fit's: its summed row weights in the fit's weight units)
        if len(slot[].counts) == 0:
            raise Error("AttributeError: this " + estimator + " holds no training node counts (a model file saved "
                + "before they were kept, or a forest made from its arrays without n_node_samples)")
        call[].dst = MemberMatrix(Int(slot[].counts.unsafe_ptr()), 1, len(slot[].counts), MEMBER_I32)
    elif block == FM_BLOCK_NODE_MOMENTS:
        # (lane w520-s4a) tree_'s node moments (by name, and in the index walk when held)
        if len(slot[].moments) == 0:
            raise Error("AttributeError: this " + estimator + " holds no node moments (a model file saved before they "
                + "were kept)")
        var words = _moment_width(slot)  # (lane w702) a pair a target for a multi-output regressor
        call[].dst = MemberMatrix(Int(slot[].moments.unsafe_ptr()), len(slot[].moments) // words, words, MEMBER_F64)
    elif block == FM_BLOCK_MISSING_LEFT:
        # (lane w1101) THE MISSING SIDES (by name, and in the index walk when held): one byte a node
        if len(slot[].missing) == 0:
            raise Error("AttributeError: this " + estimator + " holds no missing-value sides (its fit saw no NaN, or "
                + "it was made from arrays without them): a missing value goes to the child with more "
                + "training rows")
        call[].dst = MemberMatrix(Int(slot[].missing.unsafe_ptr()), 1, len(slot[].missing), MEMBER_U8)
    elif block == MEMBER_BLOCK_FEATURE_IMPORTANCES and _imp_held(slot):
        _lazy_importances(slot)  # (lane w520-s4a) at the first read, from the fit's split gains
        call[].dst = MemberMatrix(Int(slot[].imp.unsafe_ptr()), 1, len(slot[].imp), MEMBER_F32)
    elif block == MEMBER_BLOCK_FEATURE_IMPORTANCES:
        # (lane w610) every fit holds its split gains (`_imp_held`); only an imported state without saved importances
        # (a forest made from its arrays, a model file that holds none) reaches here
        raise Error("AttributeError: this " + estimator + " holds no feature importances: it was made from its "
            + "arrays or loaded from a model file that holds none, not fitted")
    elif (block == FM_BLOCK_OOB or block == FM_BLOCK_OOB_SCORE) and len(slot[].oob_score) == 0:
        raise Error("AttributeError: this " + estimator + " member was fitted without out-of-bag outputs "
            + "(parameter word 11)")
    elif block == FM_BLOCK_OOB:
        call[].dst = MemberMatrix(Int(slot[].oob_out.unsafe_ptr()), slot[].oob_rows, slot[].oob_cols, MEMBER_F64)
    elif block == FM_BLOCK_OOB_SCORE:
        call[].dst = MemberMatrix(Int(slot[].oob_score.unsafe_ptr()), 1, 1, MEMBER_F64)
    elif block == FM_BLOCK_FIT_LOOP:
        call[].dst = MemberMatrix(Int(slot[].fit_loop.unsafe_ptr()), 1, 2, MEMBER_F64)
    elif block == FM_BLOCK_FIT_LOOP_MS:
        if len(slot[].fit_loop_ms) < 2:
            # the Python door removes `fit_loop_` when the fit recorded no loop (an imported state has none)
            raise Error("AttributeError: '" + _public_name(slot, estimator) + "' object has no attribute 'fit_loop_'")
        call[].dst = MemberMatrix(Int(slot[].fit_loop_ms.unsafe_ptr()), 1, 2, MEMBER_F64)
    elif block == FM_BLOCK_ENGINE:
        call[].dst = MemberMatrix(Int(slot[].engine_word.unsafe_ptr()), 1, 1, MEMBER_F64)
    elif block == FM_BLOCK_MODEL_SHA and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # `model_sha256()` (lane parity-classic2), by name only: the old door's `host_tree_hash` over the five model
        # arrays in save order (each word 4 bytes: int32 offsets / colid / left_child, float32 quesval / leaves),
        # built at this ask (one SHA-256 pass over the model bytes, as the door did per call), the 64 hex digits as
        # one NUL-ended value in `model_sha` (valid until the state's next export of this block, fit, import or free)
        var model = _model_addresses(slot)
        var hash = Sha256()
        for index in range(5):  # driver-loop: over the five model arrays
            hash.update(model[index], 4 * _model_count(slot, index))
        var digest = hash.hexdigest()
        var nhex = digest.byte_length()
        slot[].model_sha = List[UInt64](length=nhex // 8 + 1, fill=0)
        var into = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(slot[].model_sha.unsafe_ptr()))
        var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(digest.unsafe_ptr()))
        unsafe_memcpy(dest=into, src=src, count=nhex)
        _ = digest.byte_length()  # keep the digest alive past the read through `src`
        call[].dst = MemberMatrix(Int(slot[].model_sha.unsafe_ptr()), 1, nhex + 1, MEMBER_U8)
    elif slot[].rte and block == FM_BLOCK_RTE_NODE_COL:
        call[].dst = MemberMatrix(Int(slot[].node_col.unsafe_ptr()), 1, slot[].nodes, MEMBER_I32)
    elif slot[].rte and block == FM_BLOCK_RTE_TREE_BASE:
        call[].dst = MemberMatrix(Int(slot[].tree_base.unsafe_ptr()), 1, slot[].trees, MEMBER_I32)
    elif slot[].rte and block == FM_BLOCK_RTE_WIDTH:
        call[].dst = MemberMatrix(Int(slot[].rte_width.unsafe_ptr()), 1, 1, MEMBER_F64)
    elif slot[].rte and block == FM_BLOCK_RTE_EMBEDDING:
        if slot[].rte_rows == 0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a RandomTreesEmbedding state keeps no embedding (a fit_transform without dst "
                        + "keeps it until the next fit)")
        var width = Int(slot[].rte_width[0]) if len(slot[].rte_width) > 0 else 0
        call[].dst = MemberMatrix(Int(slot[].rte_embedding.unsafe_ptr()), slot[].rte_rows, width, MEMBER_F64)
    elif block == FM_BLOCK_SNAPSHOT:
        _ensure_prepared(slot)
        call[].dst = MemberMatrix(Int(Pointer(to=slot[].snapshot)), 1, 1, MEMBER_I64)
    elif block == FM_BLOCK_CLASSES_PER_OUTPUT:
        # `n_classes_per_output_` (lane trees-multioutput): each output's class count, int64 1 x n_outputs; Python's
        # None (MEMBER_NONE) for a one-output classifier, whose predict_proba every adapter answers whole
        if not slot[].classifier:
            raise Error("AttributeError: '" + _public_name(slot, estimator)
                + "' object has no attribute 'n_classes_per_output_'")
        if slot[].mo.multi():
            call[].dst = MemberMatrix(Int(slot[].mo.count_words.unsafe_ptr()), 1, slot[].mo.n_outputs, MEMBER_I64)
        else:
            call[].dst = MemberMatrix(0, 0, 0, MEMBER_NONE)
    elif block == FM_BLOCK_N_CLASSES and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # `n_classes_` (audit trees-multioutput E): the class count (1 x 1, an Int word read as int64) of a
        # one-output classifier, each output's count of a multi-output one; by name only
        if not slot[].classifier:
            raise Error("AttributeError: '" + _public_name(slot, estimator) + "' object has no attribute 'n_classes_'")
        if slot[].mo.multi():
            call[].dst = MemberMatrix(Int(slot[].mo.count_words.unsafe_ptr()), 1, slot[].mo.n_outputs, MEMBER_I64)
        else:
            call[].dst = MemberMatrix(Int(Pointer(to=slot[].classes)), 1, 1, MEMBER_I64)
    elif (block == FM_BLOCK_PATH_INDPTR or block == FM_BLOCK_PATH_INDICES or block == FM_BLOCK_PATH_NODES) and (
            call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # THE DECISION PATH (lane w520-s4): the last decision_path's CSR words, by name only (the RESULT's blocks)
        if len(slot[].path_indptr) == 0:
            raise Error("RuntimeError: mojolearn: " + estimator + " has no decision_path answer to export")
        if block == FM_BLOCK_PATH_INDPTR:
            call[].dst = MemberMatrix(Int(slot[].path_indptr.unsafe_ptr()), 1, len(slot[].path_indptr), MEMBER_I64)
        elif block == FM_BLOCK_PATH_NODES:
            call[].dst = MemberMatrix(Int(slot[].path_nodes.unsafe_ptr()), 1, len(slot[].path_nodes), MEMBER_I64)
        else:
            var nnz = Int(slot[].path_indptr[len(slot[].path_indptr) - 1])
            call[].dst = MemberMatrix(Int(slot[].path_indices.unsafe_ptr()), 1 if nnz > 0 else 0, nnz, MEMBER_I64)
    elif block == FM_BLOCK_N_OUTPUTS and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # `n_outputs_` (lane w520-s4), by name only: a classifier's label outputs (1 for a 1-D y), a regressor's
        # targets (its leaf width), as scikit-learn's
        var n = slot[].outputs
        if slot[].classifier:
            n = slot[].mo.n_outputs if slot[].mo.multi() else 1
        slot[].n_outputs_word = [Float64(n)]
        call[].dst = MemberMatrix(Int(slot[].n_outputs_word.unsafe_ptr()), 1, 1, MEMBER_F64)
    elif (block == FM_BLOCK_CCP_ALPHAS or block == FM_BLOCK_CCP_IMPURITIES) and (
            call[].flags & MEMBER_BLOCK_BY_INDEX) == 0 and len(slot[].ccp_alphas) > 0:
        # (lane w707a) the pruning path of a fit asked for it (`_ccp_path`), by name only (the RESULT's blocks)
        var at = Int(slot[].ccp_alphas.unsafe_ptr()) if block == FM_BLOCK_CCP_ALPHAS else (
            Int(slot[].ccp_impurities.unsafe_ptr()))
        call[].dst = MemberMatrix(at, 1, len(slot[].ccp_alphas), MEMBER_F64)
    elif block == FM_BLOCK_MAX_FEATURES and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # `max_features_` (lane w520-s4), by name only: NEW words 3 .. 5 (ensemble/forest_config_run.mojo
        # FOREST_FEATURES_*: 0 all, 1 sqrt, 2 log2, 3 a count, 4 a fraction) resolved as scikit-learn resolves them
        var n = slot[].features
        var k = n
        if slot[].et:
            # (lane w732) the ExtraTrees layout: the count the fit resolved (extratrees/estimator.mojo
            # `resolve_max_features`), kept in the export's metadata words and in every model file
            k = Int(slot[].scalars[_ET_SCALAR_MAX_FEATURES]) if len(slot[].scalars) > _ET_SCALAR_MAX_FEATURES else 0
            if k < 1:
                raise Error("AttributeError: '" + _public_name(slot, estimator) + "' object has no attribute "
                    + "'max_features_' (the model it was made from does not hold it)")
        elif slot[].form == 1 or slot[].form == 2:
            # the count the builder samples (ensemble/forest_config_run.mojo `forest_features_count`, one integer rule)
            k = forest_features_count(slot[].form, slot[].count, slot[].fraction, n)
        elif slot[].form == 3:
            k = slot[].count
        elif slot[].form == 4:
            k = max(1, Int(identical_mul64(slot[].fraction, Float64(n))))  # pinned: it decides the count
        slot[].max_features_word = [Float64(k)]
        call[].dst = MemberMatrix(Int(slot[].max_features_word.unsafe_ptr()), 1, 1, MEMBER_F64)
    elif block >= FM_BLOCK_SAMPLES and block < FM_BLOCK_SAMPLES + slot[].trees and (
            call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        _samples_export(slot, call, estimator)
    elif block >= FM_BLOCK_ESTIMATORS and block < FM_BLOCK_ESTIMATORS + FM_ESTIMATOR_STEP * slot[].trees and (
            call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # `estimators_` (lane w520-s4), by name only: tree u's spec words, scalars and model slices (FM_BLOCK_ESTIMATORS
        # note); the slices are views of the slot's own arrays, valid until its next fit, import or free
        var u = (block - FM_BLOCK_ESTIMATORS) // FM_ESTIMATOR_STEP
        var part = (block - FM_BLOCK_ESTIMATORS) % FM_ESTIMATOR_STEP
        var model = _model_addresses(slot)
        var starts = _I32P(unsafe_from_address=model[0])
        var lo = Int(starts[unsafe_offset=u])
        var nodes = Int(starts[unsafe_offset=u + 1]) - lo
        if lo < 0 or nodes < 1 or lo + nodes > _model_count(slot, 1):
            raise Error("ValueError: mojolearn: tree " + String(u) + "'s offsets exceed the forest's node storage")
        if part == 0:
            var saved = fm_saved_words(0.0 if slot[].classifier else 1.0, slot[].et, False)
            var words = List[Float64](capacity=1 + len(saved))
            words.append(0.0 if slot[].classifier else 1.0)  # the decision tree's member kind (core/schema/tree.json)
            for k in range(len(saved)):  # small-loop(the saved form's NEW words, once per tree read)
                words.append(saved[k])
            # (lane w720) NEW word 2, the forest's criterion, which its tree's tree_.impurity is of: the saved form
            # leaves it -1 (a loaded forest is made by name with its own), so a regressor's tree was refused its
            # impurity and an entropy classifier's tree answered gini
            words[3] = Float64(_fitted_criterion(slot))
            slot[].est_words = words^
            call[].dst = MemberMatrix(Int(slot[].est_words.unsafe_ptr()), 1, len(slot[].est_words), MEMBER_F64)
        elif part == 1:
            slot[].est_scalars = slot[].scalars.copy()
            if len(slot[].est_scalars) < 6:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted forest state needs its scalars")
            forest_rows_drop(slot[].est_scalars)  # (lane w1107) the forest's row count is no word of a tree's
            slot[].est_scalars[1] = 1.0
            slot[].est_scalars[2] = Float64(nodes)
            if Int(slot[].est_scalars[5]) >= 1 and len(slot[].est_scalars) > 6:
                slot[].est_scalars[6] = 1.0  # the RF metadata's tree count (`_scalars`)
            call[].dst = MemberMatrix(Int(slot[].est_scalars.unsafe_ptr()), 1, len(slot[].est_scalars), MEMBER_F64)
        elif part == 2:
            slot[].est_offsets = [Int32(0), Int32(nodes)]
            call[].dst = MemberMatrix(Int(slot[].est_offsets.unsafe_ptr()), 1, 2, MEMBER_I32)
        elif part == 3:
            call[].dst = MemberMatrix(model[1] + 4 * lo, 1, nodes, MEMBER_I32)
        elif part == 4:
            call[].dst = MemberMatrix(model[2] + 4 * lo, 1, nodes, MEMBER_F32)
        elif part == 5:
            call[].dst = MemberMatrix(model[3] + 4 * lo, 1, nodes, MEMBER_I32)
        elif part == 6:
            call[].dst = MemberMatrix(model[4] + 4 * lo * slot[].outputs, nodes, slot[].outputs, MEMBER_F32)
        elif part == 7:
            # (lane w520-s4a) its slice of the node counts and of tree_'s node moments, so estimators_[u].tree_ reads
            # what the fit kept (an empty view when the forest holds none: the tree then holds none either)
            if len(slot[].counts) == 0:
                call[].dst = MemberMatrix(Int(slot[].offsets.unsafe_ptr()), 1, 0, MEMBER_I32)
            else:
                call[].dst = MemberMatrix(Int(slot[].counts.unsafe_ptr()) + 4 * lo, 1, nodes, MEMBER_I32)
        elif part == 8:
            if len(slot[].moments) == 0:
                call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, 0, MEMBER_F64)
            else:
                var words = _moment_width(slot)  # (lane w702) a pair a target for a multi-output regressor
                call[].dst = MemberMatrix(Int(slot[].moments.unsafe_ptr()) + 8 * words * lo, nodes, words, MEMBER_F64)
        elif part == 9:
            # (lane w610a) its own feature_importances_ (scikit-learn's tree's: its normalized vector, the one the
            # forest's averages), tree u's row of the per-tree importances (folded from the split gains at the first
            # read, `_lazy_importances`); an empty view when the forest holds none (made from arrays without node
            # counts): the tree then holds none either and refuses feature_importances_ in words
            _lazy_importances(slot)
            if len(slot[].tree_imp) == slot[].trees * slot[].features and slot[].features > 0:
                call[].dst = MemberMatrix(Int(slot[].tree_imp.unsafe_ptr()) + 4 * u * slot[].features, 1,
                                          slot[].features, MEMBER_F32)
            else:
                call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, 0, MEMBER_F32)
        elif part == 10:
            # (lane w1101) its slice of the missing sides, so estimators_[u] sends a missing value as the forest's
            # tree does (an empty view when the forest holds none: the tree then goes by its nodes' row counts)
            if len(slot[].missing) == 0:
                call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, 0, MEMBER_U8)
            else:
                call[].dst = MemberMatrix(Int(slot[].missing.unsafe_ptr()) + lo, 1, nodes, MEMBER_U8)
        else:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a forest member has no fitted block " + String(block))
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a forest member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = _block_count(slot)


def _copy_i32(view: MemberMatrix, estimator: String) raises -> List[Int32]:
    _dense(view, MEMBER_I32, "a fitted block", estimator)
    var count = view.rows * view.cols
    var words = List[Int32](length=count, fill=0)
    unsafe_memcpy(dest=words.unsafe_ptr(), src=_I32P(unsafe_from_address=view.data), count=count)
    return words^


def _copy_f32(view: MemberMatrix, estimator: String) raises -> List[Float32]:
    _dense(view, MEMBER_F32, "a fitted block", estimator)
    var count = view.rows * view.cols
    var words = List[Float32](length=count, fill=0.0)
    unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=view.data), count=count)
    return words^


def _dtype_of(index: Int) -> Int:
    return MEMBER_F32 if index == 2 or index == 4 else MEMBER_I32


def _import(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin], estimator: String) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE checks the six blocks
    against each other (the estimator's `forest_shape_check`), prepares the
    predict route and marks the state fitted."""
    var block = call[].block
    if block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        _release_snapshot(slot)
        slot[].fitted = False
    if block == MEMBER_BLOCK_FAMILY:
        # The first block of an import: one output until FM_BLOCK_CLASSES_PER_OUTPUT; importances only when
        # imported again; an imported state has no out-of-bag outputs.
        slot[].mo = MultiOutputShape()
        slot[].imp = List[Float32]()
        slot[].tree_imp = List[Float32]()  # lane w6-core: imported again when the walk holds it
        slot[].counts = List[Int32]()  # THE NODE COUNTS: imported again when the walk or the file holds them
        slot[].gains = List[UInt64]()  # (lane w520-s4a) an imported state reads its saved importances
        slot[].imp_acc = List[UInt64]()  # (audit w665a) imported again when the walk or the file holds it
        slot[].moments = List[Float64]()  # (lane w520-s4a) tree_ of an imported state: no training moments
        slot[].missing = List[UInt8]()  # (lane w1101) THE MISSING SIDES: imported again when the walk or the file holds them
        slot[].tree_i64 = List[List[Int64]]()
        slot[].tree_f64 = List[List[Float64]]()
        _clear_oob(slot)
        slot[].fit_loop = [-1.0, -1.0]
        slot[].fit_loop_ms = List[Float64]()
        slot[].offsets = _copy_i32(call[].x, estimator)
    elif block == MEMBER_BLOCK_FAMILY + 1:
        slot[].colid = _copy_i32(call[].x, estimator)
    elif block == MEMBER_BLOCK_FAMILY + 2:
        slot[].quesval = _copy_f32(call[].x, estimator)
    elif block == MEMBER_BLOCK_FAMILY + 3:
        slot[].left = _copy_i32(call[].x, estimator)
    elif block == MEMBER_BLOCK_FAMILY + 4:
        slot[].leaves = _copy_f32(call[].x, estimator)
    elif block == MEMBER_BLOCK_FEATURE_IMPORTANCES:
        # (lane w520-s4a) the ExtraTrees layout too: its importances come from its split gains at the first read and a
        # save writes them. (lane w610a) An empty block (an estimators_ item of a forest that holds none) leaves them
        # absent
        slot[].imp = List[Float32]() if call[].x.rows * call[].x.cols == 0 else _copy_f32(call[].x, estimator)
    elif block == FM_BLOCK_TREE_IMPORTANCES:
        # lane w6-core: a batched Bagging forest's per-tree importances, trees x features (the walk's block after imp;
        # block 0 cleared them first). Its shape is checked against the scalars at the completing import below
        slot[].tree_imp = _copy_f32(call[].x, estimator)
    elif block == FM_BLOCK_NODE_COUNTS:
        # THE NODE COUNTS (the walk's block, a model file's `n_node_samples`, a Bagging tree's slice, an AdaBoost
        # round's export; block 0 cleared them first): checked against the nodes and for sign at the completing import
        # (lane w520-s4a) an empty block (an estimators_ item of a forest that holds none) leaves them absent
        slot[].counts = List[Int32]() if call[].x.rows * call[].x.cols == 0 else _copy_i32(call[].x, estimator)
    elif block == FM_BLOCK_NODE_MOMENTS:
        # (lane w520-s4a) tree_'s node moments (the walk's block, an estimators_ item's slice; checked against the nodes
        # at the completing import)
        if call[].x.rows * call[].x.cols == 0:
            slot[].moments = List[Float64]()  # an empty block: none held
        elif not call[].x.dense_host(MEMBER_F64):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the forest node moments block is host float64 words, nodes x (2 + 2 a target)")
        var mc = call[].x.rows * call[].x.cols
        slot[].moments = List[Float64](length=mc, fill=0.0)
        unsafe_memcpy(dest=slot[].moments.unsafe_ptr(), src=_F64P(unsafe_from_address=call[].x.data), count=mc)
    elif block == FM_BLOCK_MISSING_LEFT:
        # (lane w1101) THE MISSING SIDES (the walk's block, a model file's `missing_go_to_left`, an estimators_ item's
        # slice; block 0 cleared them first): one byte a node, checked against the nodes at the completing import
        # below. An empty block (a forest that holds none) leaves them absent: the node counts' rule
        var sc = call[].x.rows * call[].x.cols
        if sc == 0:
            slot[].missing = List[UInt8]()
        elif not call[].x.dense_host(MEMBER_U8):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the forest missing sides block is host uint8 words, one a node")
        else:
            slot[].missing = List[UInt8](length=sc, fill=UInt8(0))
            unsafe_memcpy(dest=slot[].missing.unsafe_ptr(),
                          src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=call[].x.data), count=sc)
    elif block == FM_BLOCK_IMP_ACC:
        # (audit w665a) THE IMPORTANCE ACCUMULATOR (the walk's last block when held, a model file's
        # `importance_accumulator`; block 0 cleared it first): its words copied as bits, checked against the features
        # at the completing import below. An empty block leaves it absent
        if call[].x.rows * call[].x.cols == 0:
            slot[].imp_acc = List[UInt64]()
        elif not call[].x.dense_host(MEMBER_F64):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the forest importance accumulator block is host float64 words, one a feature")
        else:
            var ac = call[].x.rows * call[].x.cols
            slot[].imp_acc = List[UInt64](length=ac, fill=UInt64(0))
            unsafe_memcpy(dest=slot[].imp_acc.unsafe_ptr(),
                          src=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=call[].x.data), count=ac)
    elif block == MEMBER_BLOCK_SCALARS:
        if not call[].x.dense_host(MEMBER_F64) or call[].x.rows * call[].x.cols < 6:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the forest scalars block is host float64 words "
                + "[features, trees, nodes, outputs, classes, n_meta, meta...]")
        var count = call[].x.rows * call[].x.cols
        var source = _F64P(unsafe_from_address=call[].x.data)
        if count != 6 + Int(source[unsafe_offset=5]):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the forest scalars block's metadata count disagrees with its length")
        slot[].scalars = List[Float64](length=count, fill=0.0)
        unsafe_memcpy(dest=slot[].scalars.unsafe_ptr(), src=source, count=count)
        slot[].notices = List[Float64]()
    elif block == FM_BLOCK_OOB:
        # lane META-SAVE: the out-of-bag outputs a fit kept (the walk's end; block 0 cleared them first)
        if not call[].x.dense_host(MEMBER_F64):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the forest out-of-bag block is host float64 rows x columns")
        var count = call[].x.rows * call[].x.cols
        slot[].oob_out = List[Float64](unsafe_uninit_length=count)  # every word is copied below (no zero pass)
        unsafe_memcpy(dest=slot[].oob_out.unsafe_ptr(), src=_F64P(unsafe_from_address=call[].x.data), count=count)
        slot[].oob_rows = call[].x.rows
        slot[].oob_cols = call[].x.cols
    elif block == FM_BLOCK_OOB_SCORE:
        if not call[].x.dense_host(MEMBER_F64) or call[].x.rows * call[].x.cols != 1:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the forest out-of-bag score block is one host float64 word")
        slot[].oob_score = [_F64P(unsafe_from_address=call[].x.data)[unsafe_offset=0]]
    elif block == FM_BLOCK_FIT_LOOP_MS:
        # lane META-SAVE: fit_loop_ (iterations, milliseconds) of the saved fit, as Python's pickle keeps it
        if not call[].x.dense_host(MEMBER_F64) or call[].x.rows * call[].x.cols != 2:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the forest fit-loop block is two host float64 words")
        var loop = _F64P(unsafe_from_address=call[].x.data)
        slot[].fit_loop_ms = [loop[unsafe_offset=0], loop[unsafe_offset=1]]
    elif block == FM_BLOCK_CLASSES_PER_OUTPUT:
        # lane trees-multioutput: a multi-output classifier's per-output class counts (the walk's last block)
        if not call[].x.dense_host(MEMBER_I64) or call[].x.rows * call[].x.cols < 2:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the forest per-output class counts block is host int64 words, one per output "
                + "(at least two)")
        slot[].mo = multi_output_admit(call[].x.rows * call[].x.cols, call[].x.data, _public_name(slot, estimator))
    elif block != 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a forest member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].scalars) < 6:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted forest state needs its six blocks")
    slot[].features = Int(slot[].scalars[0])
    slot[].trees = Int(slot[].scalars[1])
    slot[].nodes = Int(slot[].scalars[2])
    slot[].outputs = Int(slot[].scalars[3])
    slot[].classes = Int(slot[].scalars[4])
    if call[].class_counts != 0 and slot[].classifier and slot[].classes >= 2 and slot[].outputs > slot[].classes:
        # a model file's multi-output classifier (lane trees-multioutput): the loader hands each output's class count
        # (core/archive_member_common.mojo `ArchiveLoad.class_counts`); the outputs are the leaf width over the stride
        slot[].mo = multi_output_admit(slot[].outputs // slot[].classes, call[].class_counts,
                                       _public_name(slot, estimator))
    var nodes = slot[].nodes
    var last = -1
    var n_offsets = _model_count(slot, 0)
    if n_offsets > 0:
        var model = _model_addresses(slot)
        last = Int(_I32P(unsafe_from_address=model[0])[unsafe_offset=n_offsets - 1])
    if (slot[].features < 1 or slot[].trees < 1 or slot[].outputs < 1 or n_offsets != slot[].trees + 1
            or nodes < 1 or _model_count(slot, 1) != nodes or _model_count(slot, 2) != nodes
            or _model_count(slot, 3) != nodes or _model_count(slot, 4) != nodes * slot[].outputs or last != nodes):
        raise Error("forest model array shapes do not match metadata")
    if slot[].mo.multi():
        # lane trees-multioutput: the leaf holds n_outputs x stride values, the class word is the stride
        if not slot[].classifier or slot[].mo.stride != slot[].classes or (
                slot[].mo.planes() != slot[].outputs):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a multi-output forest classifier's leaf width is its outputs times its class "
                + "stride (" + String(slot[].mo.n_outputs) + " x " + String(slot[].mo.stride) + " != "
                + String(slot[].outputs) + ")")
    elif slot[].classifier and slot[].classes != slot[].outputs:
        if slot[].classes >= 2 and slot[].outputs > slot[].classes and slot[].outputs % slot[].classes == 0:
            # lane trees-multioutput: the leaf width of a multi-output classifier, imported without its per-output
            # class counts (a reader that does not pass them); built on this refusal only
            raise Error("NotImplementedError: mojolearn: this forest classifier was fit on several label outputs; "
                + "its import needs each output's class count (load it with the estimator's own load)")
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a forest classifier's class count differs from its outputs")
    if len(slot[].tree_imp) > 0 and len(slot[].tree_imp) != slot[].trees * slot[].features:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the forest's per-tree importances block holds " + String(len(slot[].tree_imp))
            + " values for " + String(slot[].trees) + " trees x " + String(slot[].features) + " features")
    if len(slot[].imp) > 0 and len(slot[].imp) != slot[].features:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the forest feature importances block holds one word per feature")
    if len(slot[].counts) > 0:
        # THE NODE COUNTS: one per node, none negative (a word per node, once per import; nothing per row)
        if len(slot[].counts) != nodes:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the forest node counts block holds " + String(len(slot[].counts))
                + " values for " + String(nodes) + " nodes")
        for i in range(nodes):  # driver-loop: over the imported model's nodes (once per import)
            if slot[].counts[i] < 0:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the forest node counts block holds a negative count")
    # (lane w702) a multi-output regressor's block holds a pair of words a target, or the four of a file written before
    # every target's were kept (tree_.impurity then says so); every other state's the four
    if (len(slot[].moments) > 0 and len(slot[].moments) != nodes * FOREST_NODE_MOMENTS
            and (slot[].classifier or len(slot[].moments) != nodes * forest_moment_words(slot[].outputs))):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the forest node moments block holds " + String(len(slot[].moments))
            + " values for " + String(nodes) + " nodes")  # (lane w520-s4a)
    if len(slot[].imp_acc) > 0 and len(slot[].imp_acc) != slot[].features:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the forest importance accumulator block holds " + String(len(slot[].imp_acc))
            + " values for " + String(slot[].features) + " features")  # (audit w665a)
    if len(slot[].missing) > 0:
        # (lane w1101) THE MISSING SIDES: one a node, each 0 or 1 (a byte per node, once per import; nothing per row)
        if len(slot[].missing) != nodes:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the forest missing sides block holds " + String(len(slot[].missing))
                + " values for " + String(nodes) + " nodes")
        for i in range(nodes):  # driver-loop: over the imported model's nodes (once per import)
            if slot[].missing[i] > UInt8(1):
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the forest missing sides block holds a word other than 0 (right) and 1 (left)")
    _unprepared(slot, entry_ref_gil_free(_route_entry(slot, call)))
    if slot[].rte:
        # RandomTreesEmbedding: its leaf numbering made again over the imported arrays (FM_KIND_EMBEDDING note)
        _rte_number(slot, _glue(call, estimator))
    slot[].fitted = True


def _capabilities(classifier: Bool, importances: Bool, weights: Bool, notices: Bool,
                  ) -> Int:
    """The bits a kind honors. `weights` False: the kind's fit refuses
    `call.weights` (the RF-layout regressor with the out-of-bag fit, the
    estimator's own refusal), so it is not advertised. No
    `MEMBER_CAN_TEST_ROWS`: the predict entries (XF_PREDICT,
    XF_RESIDENT_PREDICT, XF_RESIDENT_LABELS, XF_STRICT_PREDICT) never test X,
    and only images with XF_CAP_DEVICE_SCAN test it at fit; the caller's
    admission scans. No `MEMBER_CAN_DEVICE_VIEWS`: every forest predict entry
    takes a HOST address of X and uploads it itself (no entry op binds a
    resident store id), so a device-home X is refused (`_dense`).
    `notices`: the kind carries its fit notices (Forest; `fm_member`)."""
    # MEMBER_CAN_ROW_INDEX and MEMBER_CAN_SCOPE are added by `fm_member` on a
    # route whose image answers XF_CAP_DEV_ROWS (lanes vdf-scope-trees, -trees2a).
    # MEMBER_GIL_FREE (THE GIL RULE): every operation of the six kinds is
    # traced (fx-gil-RESULT.md, "forest / tree / extra_trees: HAS the bit"):
    # the route entry is marked `entry_ref_gil_free` at fit and import and
    # kept so, the four images run their fits and walks bare under the bit,
    # and the member store, the export, resident, grove and strict
    # registries and the workspace pool each have their own lock word.
    # Withdrawn at 45e90deaa7 and restored by lane pv-race (2026-11-22): the
    # random crash of parallel meta fits was the export registry's
    # pre-lock snapshot read (ensemble/forest_export_run.mojo, THE TABLE IS
    # BEHIND A POINTER), now fixed.
    var mask = MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_GIL_FREE
    if notices:
        mask |= MEMBER_CAN_NOTICES
    if weights:
        mask |= MEMBER_CAN_SAMPLE_WEIGHT
    if importances:
        mask |= MEMBER_CAN_IMPORTANCES
    if classifier:
        # MEMBER_PROBA_F32_EXACT: `_predict` / `_multi_predict` vote in float32 and write a float32 dst as those
        # words (a float64 dst gets them widened), so a composition asks this member for float32
        # (audit w1048a) MEMBER_CAN_WEIGHTED_SCORE: `_score` reads call.weights (one call, no second predict)
        mask |= (MEMBER_CAN_PREDICT_PROBA | MEMBER_CAN_SCORE | MEMBER_CAN_WEIGHTED_SCORE | MEMBER_CAN_CLASSIFIER
                 | MEMBER_PROBA_F32_EXACT)
    return mask


def _tree_shape_query(call: MutPointer[MemberCall, MutUntrackedOrigin], estimator: String) raises:
    """FM_QUERY_TREE_SHAPE (above): the public door's bound check of the first tree's node range and the
    `x_trees_tree_shape` export's body, moved unchanged (the door's words); one walk over that tree's nodes."""
    _dense(call[].x, MEMBER_I32, "the tree offsets", estimator)
    _dense(call[].y, MEMBER_I32, "the tree child storage", estimator)
    _dense(call[].dst, MEMBER_I32, "the tree shape buffer", estimator)
    if call[].x.rows * call[].x.cols < 2 or call[].dst.rows * call[].dst.cols != 2:
        raise Error("TypeError: tree shape requires flat int32 offsets covering the first tree")
    var offsets = _I32P(unsafe_from_address=call[].x.data)
    var lo = Int(offsets[unsafe_offset=0])
    var hi = Int(offsets[unsafe_offset=1])
    if lo < 0 or hi <= lo or hi > call[].y.rows * call[].y.cols:
        raise Error("tree shape offsets exceed child storage")
    tree_shape(_I32P(unsafe_from_address=call[].y.data + 4 * lo), hi - lo, _I32P(unsafe_from_address=call[].dst.data))


# (lane w520-s4a) fm_saved_words moved to ensemble/forest_member_flags.mojo (imported above), unchanged.


def _glue(call: MutPointer[MemberCall, MutUntrackedOrigin], estimator: String) raises -> EntryRef:
    """The x_trees glue entry the C route rows name third (core/member_route_rows_fam2c.mojo
    `forest_auxiliary_route`), refused in words on a route without one."""
    if not call[].route.has_third:
        raise Error("NotImplementedError: mojolearn: this " + estimator + " member's route names no x_trees glue "
            + "entry (apply, staged_predict, predict_with_leaves and RandomTreesEmbedding run on the C library's route)")
    return call[].route.third


def _rte_number(slot: _SlotPtr, glue: EntryRef) raises:
    """The embedding's leaf numbering over the state's model arrays (the door's `_rte_fit` PACK: `rte_numbering_run`
    over the left children, the first `trees` offsets as `_tree_base`); once per fit or import."""
    var model = _model_addresses(slot)
    var nodes = slot[].nodes
    slot[].node_col = List[Int32](length=max(nodes, 1), fill=0)
    var width = rte_numbering_run(glue, model[3], Int(slot[].node_col.unsafe_ptr()), nodes)
    var trees = slot[].trees
    slot[].tree_base = List[Int32](length=max(trees, 1), fill=0)
    unsafe_memcpy(dest=slot[].tree_base.unsafe_ptr(), src=_I32P(unsafe_from_address=model[0]), count=trees)
    slot[].rte_width = [Float64(width)]


def _rte_fit(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin], estimator: String,
             x_holds_nan: Bool = False) raises:
    """FM_KIND_EMBEDDING's FIT (the constant note): the door's `_rte_fit` on the member's ET-layout words (its forest's
    configuration) and the seed of slot 13; a fit_output TRANSFORM also writes the transform of X into `call.dst`
    (`fit_transform`: X read once by the caller). `x_holds_nan`: `_fit`'s."""
    var glue = _glue(call, estimator)
    var key = entry_ref_gil_free(_route_entry(slot, call))
    if call[].row_index.rows > 0 or call[].column_index.rows > 0:
        raise Error("TypeError: a " + estimator + " member reads the whole X (no row or column index)")
    if call[].fit_output != 0 and call[].fit_output != MEMBER_OP_TRANSFORM:
        member_unsupported(estimator, call[].fit_output)
    _dense(call[].x, MEMBER_F32, "X", estimator)
    # (lane w1107) THE ROW WEIGHTS: scikit-learn's RandomTreesEmbedding.fit(X, y=None, sample_weight=None) hands them to
    # its forest of extremely randomized regressors on the uniform targets, as a weighted ExtraTreesRegressor fit does
    # here (0: none). A host address or (`_fit_handed`) their slot's word
    var weights = 0
    if call[].weights.rows > 0:
        _dense(call[].weights, MEMBER_F32, "the sample weights", estimator)
        if call[].weights.rows != call[].x.rows or call[].weights.cols != 1:
            raise Error("ValueError: sample_weight.shape == (" + String(call[].weights.rows)
                + ",), expected (" + String(call[].x.rows) + ",)!")
        weights = call[].weights.data
    var x_nan = x_holds_nan
    # what this fit knows of X for its own transform below (`_rte_missing`): 0 finite (proved by the caller or tested
    # here), 1 it holds a NaN, -1 not known here (the image tests the plane it uploads)
    var x_known = 1 if x_holds_nan else 0
    if (call[].flags & MEMBER_X_UNTESTED) != 0:
        # (lane w1101) X handed untested (`_fit_x_test`): an infinity refused; (lane w1101b) a NaN is a missing value,
        # as scikit-learn's RandomTreesEmbedding takes it (its forest is the random-threshold layout's)
        x_nan = _fit_x_test(slot, call, estimator, key)
        if x_nan:
            x_known = 1
        elif (_slot_caps(slot, key) & XF_CAP_DEVICE_SCAN) != 0:
            x_known = -1
    var rows = call[].x.rows
    var cols = call[].x.cols
    # (lane w665) THE WARM START (`_fit`'s, scikit-learn's RandomTreesEmbedding.fit_transform -> BaseForest.fit): a
    # fitted embedding asked warm_start grows only n_estimators - len(estimators_) more trees on the same targets
    # (stream 0 of the seed, the same words every fit) and keeps the fitted ones; an unchanged count warns and fits no
    # tree (a fit_transform still transforms X with the fitted forest, as scikit-learn's does). One slot read per fit
    var warm = _warm_asked(slot)
    var kept_trees = 0
    var grows = True
    if warm and slot[].fitted:
        kept_trees = _warm_plan(slot, call, estimator, cols, 0, MultiOutputShape(), 1, False, False)
        grows = kept_trees > 0
    slot[].rte_embedding = List[Float64]()  # a previous fit_transform's kept RESULT block
    slot[].rte_rows = 0
    if grows:
        _release_snapshot(slot)
        slot[].fitted = False
        var config = ForestConfig(slot[].et, slot[].ints.copy(), slot[].floats.copy(), slot[].bad.copy())
        config.criterion = slot[].criterion
        config.rows_fraction = slot[].rows_fraction
        if warm and len(config.ints) > FM_ET_SLOT_WARM:
            # (lane w665) the image refuses its warm_start slot: the member serves it (once per fit that asks it)
            config.ints[FM_ET_SLOT_WARM] = 0
            config.floats[FM_ET_SLOT_WARM] = 0.0
        var device_scan = (_slot_caps(slot, key) & XF_CAP_DEVICE_SCAN) != 0
        # The door's X: `_x_for(X, True)` borrows a C-order float32 matrix of more than one row and column (row-major
        # entry) and copies anything else column-major; a thin X's column-major words ARE its row-major words, so the
        # member passes the call's own words with the entry the door picks. (lane w1107) A slot's word goes to the
        # row-major entry, which copies the slot, as `_fit`'s does.
        var row_major = call[].x.data < 0 or (rows > 1 and cols > 1)
        var seed = slot[].ints[13]
        var handle = rte_fit_run(glue, key, config, call[].x.data, rows, cols, row_major, device_scan, seed, kept_trees,
                                 x_nan, weights)
        var kept = _ForestTrees()
        if kept_trees > 0:
            kept = _take_trees(slot)  # (lane w665) moved out before the new trees' export takes their place
        if not _store_export(slot, key, handle, cols, 0) and (call[].flags & MEMBER_X_NONFINITE) != 0:
            # the caller's whole X holds a NaN and these rows none: the sides kept, as `_fit` keeps them
            slot[].missing = missing_sides_of(slot[].missing, slot[].offsets, slot[].left, slot[].moments,
                                              slot[].counts)
        slot[].imp = List[Float32]()
        # (audit w665a) a refit's per-tree importances are its own trees': folded from its gains at the first read (the
        # previous fit's were kept here, stale, after a refit of a state whose importances had been read)
        slot[].tree_imp = List[Float32]()
        if kept_trees > 0:
            # (lane w665) the kept trees in front of the new ones, with the importances over every tree (audit w665a)
            _join_trees(slot, kept)
        _clear_oob(slot)
        slot[].fit_loop = [-1.0, -1.0]
        slot[].fit_loop_ms = List[Float64]()
        _rte_number(slot, glue)
        if weights != 0:
            # (lane w1107) estimators_samples_: every tree reads every row; its root counts them in a fit without weights
            forest_rows_keep(slot[].scalars, rows, False)
        _unprepared(slot, key)
        slot[].fitted = True
        if x_known < 0 and not warm:
            # the image tested the X of this whole fit: its answer is whether the fit holds missing sides
            x_known = 1 if len(slot[].missing) > 0 else 0
    if call[].fit_output == MEMBER_OP_TRANSFORM:
        if call[].dst.given() or call[].result_sink != 0:  # (lane w520-s4a) a result list: sparse_output's CSR
            _rte_transform(slot, call, estimator, x_known)
        else:
            # `fit_transform` as a RESULT (audit of lane M-TREES): the width is the fit's leaf count, known only now,
            # so a caller that could not size dst gets the embedding kept in the slot as FM_BLOCK_RTE_EMBEDDING
            # (float64 rows x n_output_features_), which the core copies into the call's RESULT right after the
            # call (core/member_host_door.mojo out_blocks; SHARED NEED: the fit side of that copy). The same
            # `_rte_transform` body writes it; once per such fit, held until the state's next fit or its release.
            var width = Int(slot[].rte_width[0]) if len(slot[].rte_width) > 0 else 0
            # zeroed by `_rte_transform` (one memset, not two)
            slot[].rte_embedding = List[Float64](unsafe_uninit_length=max(rows * width, 1))
            slot[].rte_rows = rows
            var held = call[].dst
            call[].dst = MemberMatrix(Int(slot[].rte_embedding.unsafe_ptr()), rows, width, MEMBER_F64)
            try:
                _rte_transform(slot, call, estimator, x_known)
            finally:
                call[].dst = held


def _rte_transform(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin], estimator: String,
                   x_known: Int = -1) raises:
    """FM_KIND_EMBEDDING's TRANSFORM (`_rte_transform_rows`), and where its walk found a NaN in an X nobody had read
    (`_rte_refused_missing`), the same by the trees' missing sides. `x_known` (lane w1101b): what the caller already
    knows of X (a fit_transform's own test: 0 finite, 1 it holds a NaN), -1 nothing (`_rte_missing`)."""
    try:
        _rte_transform_rows(slot, call, estimator, x_known)
        return
    except error:
        if not _rte_refused_missing(slot, call, estimator, String(error), x_known):
            raise error^
    _rte_transform_rows(slot, call, estimator, 1)


def _rte_refused_missing(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin], estimator: String,
                         text: String, x_known: Int) raises -> Bool:
    """Whether an embedding's walk refused an X (`_x_refused_missing`; an infinity is raised there in the public words)
    that holds a NaN and that nobody had read: the caller walks it once more, by the missing sides. False for a walk that
    was by them already. The refusal path only."""
    return _x_refused_missing(slot, call, estimator, text) and x_known < 0 and len(slot[].missing) == 0


def _rte_transform_rows(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin], estimator: String,
                        x_known: Int) raises:
    """The door's `_rte_transform` (`rte_transform_run`: the leaves of every row in every tree, then the dense float64
    one-hot) into `call.dst`, float64 rows x width. An X the caller knows nothing of (`x_known` -1) is read once beside
    the walk (`rte_leaves_run`'s `untested`)."""
    _require_fitted(slot, estimator)
    var glue = _glue(call, estimator)
    if call[].row_index.rows > 0 or call[].column_index.rows > 0:
        raise Error("TypeError: a " + estimator + " member reads the whole X (no row or column index)")
    _dense(call[].x, MEMBER_F32, "X", estimator)
    var rows = call[].x.rows
    trees_check_features(call[].x.cols, slot[].features)
    var width = Int(slot[].rte_width[0]) if len(slot[].rte_width) > 0 else 0
    # (lane w1101b) MISSING VALUES: an embedding whose fit held a NaN is walked by its missing sides (`_rte_missing`:
    # the MISSING MODEL's column words in `marked`, the rows as they are)
    var model = _model_addresses(slot)
    var marked = List[Int32]()
    var missing_outputs = 0
    if x_known != 0 and _rte_missing(slot, call, model, marked, x_known):
        missing_outputs = slot[].outputs
    var untested = x_known < 0 and len(slot[].missing) == 0
    if call[].result_sink != 0:
        # (lane w520-s4a) sparse_output=True: the core hands a result list for this transform (core/member_host_door.mojo
        # `member_host_call`), answered as the CSR result (core/sparse_result.mojo): one entry per (row, tree), the
        # indices from apply through the leaf columns and the fixed row stride, both on the glue's device
        var trees_c = slot[].trees
        var leaves_c = List[Int32](length=max(rows * trees_c, 1), fill=0)
        var indices = List[Int32](length=max(rows * trees_c, 1), fill=0)
        var indptr = List[Int32](length=rows + 1, fill=0)
        var data = List[Float32](length=max(rows * trees_c, 1), fill=0.0)
        rte_transform_csr_run(glue, model, call[].x.data, Int(leaves_c.unsafe_ptr()),
                              Int(slot[].tree_base.unsafe_ptr()), Int(slot[].node_col.unsafe_ptr()),
                              Int(indices.unsafe_ptr()), Int(indptr.unsafe_ptr()), Int(data.unsafe_ptr()), rows,
                              call[].x.cols, trees_c, width, missing_outputs, untested)
        sparse_csr_result(call[].result_sink, rows, width, Int(indptr.unsafe_ptr()), Int(indices.unsafe_ptr()),
                          Int(data.unsafe_ptr()))
        _ = len(leaves_c)
        _ = len(indices)
        _ = len(indptr)
        _ = len(data)
        _ = len(marked)  # (lane w1101b) read through its address by the run above
        return
    if not call[].dst.dense_host(MEMBER_F64):
        raise Error("TypeError: a " + estimator + " member writes its embedding as a dense host float64 view")
    if call[].dst.rows != rows or call[].dst.cols != width:
        raise Error("ValueError: the embedding buffer holds rows x n_output_features_ float64 values")
    var trees = slot[].trees
    var leaves = List[Int32](length=max(rows * trees, 1), fill=0)
    # XT_ONEHOT_LEAVES writes only the ones (its contract: `res` zeroed, the door's `np.zeros`); the caller's dst is
    # not, so the zeros are written here, once per call (sfix-trees: 90 smoke FAILs read uninitialized words).
    if rows * width > 0:
        unsafe_memset_zero(_F64P(unsafe_from_address=call[].dst.data), rows * width)
    rte_transform_run(glue, model, call[].x.data, Int(leaves.unsafe_ptr()),
                      Int(slot[].tree_base.unsafe_ptr()), Int(slot[].node_col.unsafe_ptr()), call[].dst.data, rows,
                      call[].x.cols, trees, width, missing_outputs, untested)
    _ = len(leaves)  # written and read through its address by the run above
    _ = len(marked)  # (lane w1101b) read through its address by the run above


def _rte_missing(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin], mut model: List[Int],
                 mut marked: List[Int32], x_known: Int = -1) raises -> Bool:
    """(lane w1101b) Whether an embedding's TRANSFORM or apply is walked by its trees' missing sides (scikit-learn's
    `missing_go_to_left`): where its fit's data held a NaN, or the caller knows X holds one (`x_known` 1: a
    fit_transform). `marked` is then the forest's MISSING MODEL column words (`_marked_columns`; nodes words, made for
    this call) and `model[1]` their address (the caller asks the leaves of xtrees/trees_boost_run.mojo
    `rte_leaves_run`'s missing form). An embedding whose fit held no NaN runs XT_APPLY, which reads X once and refuses a
    NaN; the caller then says so here (`_rte_refused_missing`)."""
    if x_known != 1 and len(slot[].missing) == 0:
        return False
    marked = _marked_columns(slot)
    model[1] = Int(marked.unsafe_ptr())
    return True


def _rte_apply(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin], estimator: String) raises:
    """FM_KIND_EMBEDDING's `apply` (the door's rte branch of bindings/trees_public_auxiliary_door.mojo: XT_APPLY over
    the forest's first four arrays, its checks and words): scikit-learn's int64 leaf indices, rows x trees, into
    `call.dst` (the traversal's int32 ids widened once, as every forest's apply)."""
    _require_fitted(slot, estimator)
    var glue = _glue(call, estimator)
    _dense(call[].x, MEMBER_F32, "X", estimator)
    var rows = call[].x.rows
    var features = slot[].features
    if call[].x.cols != features:
        raise Error("X has " + String(call[].x.cols) + " features, fit saw " + String(features))
    var trees = slot[].trees
    if features < 1 or trees < 1 or rows > 2147483647 or features > 2147483647 or trees > 2147483647:
        raise Error("tree embedding requires positive Int32 dimensions")
    if rows > 0 and trees > 2305843009213693951 // rows:
        raise Error("tree embedding output exceeds addressable bytes")
    _apply_dst(call[].dst, rows, trees, estimator)
    var ids = List[Int32](length=max(rows * trees, 1), fill=Int32(0))
    var model = _model_addresses(slot)
    # (lane w1101b) MISSING VALUES: an embedding whose fit held a NaN is walked by its missing sides (`_rte_missing`:
    # the MISSING MODEL's column words, the rows as they are); XT_APPLY otherwise, which reads X once
    # (`rte_leaves_run`'s `untested`), and the sides again where it found a NaN
    var marked = List[Int32]()
    var missing_outputs = 0
    if _rte_missing(slot, call, model, marked):
        missing_outputs = slot[].outputs
    var ids_at = Int(ids.unsafe_ptr())
    var by_sides = False
    try:
        rte_leaves_run(glue, model, call[].x.data, ids_at, rows, features, trees, missing_outputs, missing_outputs == 0)
    except error:
        by_sides = _rte_refused_missing(slot, call, estimator, String(error), -1)
        if not by_sides:
            raise error^
    if by_sides and _rte_missing(slot, call, model, marked, 1):
        rte_leaves_run(glue, model, call[].x.data, ids_at, rows, features, trees, slot[].outputs)
    host_widen_index_i64(Int(ids.unsafe_ptr()), call[].dst.data, rows * trees)
    _ = len(ids)  # written through its address by the glue above
    _ = len(marked)  # read through its address by the glue above


def _state_shape(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin], depth: Bool,
                 estimator: String) raises:
    """FM_QUERY_DEPTH / FM_QUERY_N_LEAVES (a DecisionTree's `get_depth` / `get_n_leaves`, no X): the first tree's
    depth or leaf count of the state's own arrays into `call.value`, the body of the door's `forest_shape`
    (xtrees/ops.mojo `tree_shape`, one walk over that tree's nodes, with the door's bound check)."""
    _require_fitted(slot, estimator)
    var model = _model_addresses(slot)
    if _model_count(slot, 0) < 2:
        raise Error("TypeError: tree shape requires flat int32 offsets covering the first tree")
    var offsets = _I32P(unsafe_from_address=model[0])
    var lo = Int(offsets[unsafe_offset=0])
    var hi = Int(offsets[unsafe_offset=1])
    if lo < 0 or hi <= lo or hi > _model_count(slot, 3):
        raise Error("tree shape offsets exceed child storage")
    var shape = List[Int32](length=2, fill=0)
    tree_shape(_I32P(unsafe_from_address=model[3] + 4 * lo), hi - lo, _I32P(unsafe_from_address=Int(shape.unsafe_ptr())))
    call[].value = Float64(shape[0]) if depth else Float64(shape[1])


def _auxiliary[rf_input: Bool](slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin], which: Int,
                               estimator: String) raises:
    """FM_QUERY_APPLY / FM_QUERY_STAGED / FM_QUERY_WITH_LEAVES (the module flag note): the door's
    `forest_auxiliary` (bindings/trees_public_auxiliary_door.mojo) over the state's own five arrays, its checks and
    words, through the x_trees glue entry the C route rows name third (XT_FOREST_AUXILIARY, the body the door runs;
    `rf_input`: the RF families' input convention, the door's `not kind.startswith("et_")`: Tree and Forest, a
    random-splitter tree included). One glue call per method call; the glue splits the rows itself."""
    _require_fitted(slot, estimator)
    if not call[].route.has_third:
        raise Error("NotImplementedError: mojolearn: this " + estimator + " member's route names no x_trees glue "
            + "entry (apply, staged_predict and predict_with_leaves run on the C library's route)")
    if call[].row_index.rows > 0 or call[].column_index.rows > 0:
        raise Error("TypeError: a " + estimator + " member's auxiliary outputs read the whole X (no row or column index)")
    _dense(call[].x, MEMBER_F32, "X", estimator)
    var rows = call[].x.rows
    var features = slot[].features
    if call[].x.cols != features:
        raise Error("X has " + String(call[].x.cols) + " features, fit saw " + String(features))
    var trees = slot[].trees
    var outputs = slot[].outputs
    if features < 1 or trees < 1 or outputs < 1:
        raise Error("forest auxiliary requires positive dimensions")
    if rows > 2147483647 or features > 2147483647 or trees > 2147483647 or outputs > 2147483647:
        raise Error("forest auxiliary dimensions exceed Int32")
    if rows > 0 and (features > 2305843009213693951 // rows or trees > 2305843009213693951 // rows // outputs):
        raise Error("forest auxiliary requested buffers exceed addressable bytes")
    var leaf = 0
    var prefix = 0
    var prediction = 0
    # apply and predict_with_leaves answer scikit-learn's int64 leaf indices: the traversal writes its int32 ids here,
    # widened into the caller's int64 buffer once after it (host_widen_index_i64, split over the host's cores; only
    # these two queries pay the words)
    var ids = List[Int32]()
    var leaf_dst = 0
    if which == FM_QUERY_APPLY:
        _apply_dst(call[].dst, rows, trees, estimator)
        leaf_dst = call[].dst.data
    elif which == FM_QUERY_STAGED:
        _dense(call[].dst, MEMBER_F32, "the staged buffer", estimator)
        if call[].dst.rows != rows or call[].dst.cols != trees * outputs:
            raise Error("ValueError: the staged buffer holds rows x (trees * outputs) float32 prefixes")
        prefix = call[].dst.data
    else:
        _dense(call[].dst, MEMBER_F32, "the prediction buffer", estimator)
        if call[].dst.rows != rows or call[].dst.cols != outputs:
            raise Error("ValueError: the prediction buffer holds one row of raw outputs per row of X")
        _apply_dst(call[].y, rows, trees, estimator)
        prediction = call[].dst.data
        leaf_dst = call[].y.data
    if leaf_dst != 0:
        ids = List[Int32](length=max(rows * trees, 1), fill=Int32(0))
        leaf = Int(ids.unsafe_ptr())
    var model = _model_addresses(slot)
    # (lane w1101b) `slot.marked`: THE MISSING TWIN's model and rows (the walk's MISSING form); False otherwise
    var wrote = xt_forest_auxiliary(call[].route.third, model[0], model[1], model[2], model[3], model[4],
                                    call[].x.data, leaf, prefix, prediction, rows, features, trees, outputs, rf_input,
                                    slot[].marked != 0)
    if wrote != rows:
        raise Error("RuntimeError: forest auxiliary wrote " + String(wrote) + " of " + String(rows) + " rows")
    if leaf_dst != 0:
        host_widen_index_i64(Int(ids.unsafe_ptr()), leaf_dst, rows * trees)
    _ = len(ids)  # written through its address by the glue above


def _decision_path[rf_input: Bool](slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin],
                                   estimator: String) raises:
    """FM_QUERY_DECISION_PATH (lane w520-s4): scikit-learn's decision_path, the nodes each row of X passes through in
    every tree. Each row's leaf comes from the traversal `apply` runs (XT_FOREST_AUXILIARY over the state's arrays,
    the x_trees glue entry the route names third, `rf_input` the family's input convention as `_auxiliary`'s), so a
    path ends where apply says; the path is the leaf's ancestors, read from a parent table built once per call from
    `_left_child` (a node's children are `left` and `left + 1`). The CSR words, root first within each tree and a
    tree's node columns from its `_offsets` start, go into the slot (`path_*`, the RESULT's blocks). The parent table
    is a driver pass over the model's nodes; the leaves, the row counts, their prefix sum and the columns run on the
    glue's device (XT_FOREST_DECISION_PATH, lane w520-s4a), or the host column from the same bodies."""
    _require_fitted(slot, estimator)
    if not call[].route.has_third:
        raise Error("NotImplementedError: mojolearn: this " + estimator + " member's route names no x_trees glue "
            + "entry (decision_path runs on the C library's route)")
    if call[].row_index.rows > 0 or call[].column_index.rows > 0:
        raise Error("TypeError: a " + estimator + " member's decision_path reads the whole X (no row or column index)")
    _dense(call[].x, MEMBER_F32, "X", estimator)
    var rows = call[].x.rows
    var features = slot[].features
    if call[].x.cols != features:
        raise Error("X has " + String(call[].x.cols) + " features, fit saw " + String(features))
    var trees = slot[].trees
    var outputs = slot[].outputs
    if features < 1 or trees < 1 or outputs < 1:
        raise Error("decision_path requires positive dimensions")
    var model = _model_addresses(slot)
    var starts = _I32P(unsafe_from_address=model[0])
    var left = _I32P(unsafe_from_address=model[3])
    var nodes = _model_count(slot, 3)
    var parent = List[Int32](length=max(nodes, 1), fill=Int32(-1))
    for t in range(trees):  # driver-loop: over the model's trees
        var lo = Int(starts[unsafe_offset=t])
        var hi = Int(starts[unsafe_offset=t + 1])
        if lo < 0 or hi < lo or hi > nodes:
            raise Error("ValueError: mojolearn: a tree's offsets exceed its node storage")
        for i in range(hi - lo):  # driver-loop: over one tree's nodes
            var child = Int(left[unsafe_offset=lo + i])
            if child >= 0:
                if lo + child + 1 >= hi:
                    raise Error("ValueError: mojolearn: a tree's left_child " + String(child) + " points past its nodes")
                parent[lo + child] = Int32(i)
                parent[lo + child + 1] = Int32(i)
    slot[].path_nodes = List[Int64](length=trees + 1, fill=0)
    for t in range(trees + 1):  # driver-loop: over the model's trees
        slot[].path_nodes[t] = Int64(starts[unsafe_offset=t])
    slot[].path_indptr = List[Int64](length=rows + 1, fill=0)
    slot[].path_indices = List[Int64](length=1, fill=0)
    if rows == 0:
        return
    # (lane w520-s4a) THE CSR ON THE GLUE'S DEVICE (or the host column from the same bodies:
    # ensemble/forest_auxiliary_units.mojo DECISION PATH): the row starts by the device's prefix sum, one download, then
    # the columns, one download; nothing per row here (was: the leaves downloaded and the paths walked on the host)
    # (lane w1101b) `slot.marked`: THE MISSING TWIN's model and rows (the walk's MISSING form); False otherwise
    var marked = slot[].marked != 0
    _ = xt_forest_decision_path(call[].route.third, model[0], model[1], model[2], model[3], model[4], call[].x.data,
                                Int(parent.unsafe_ptr()), Int(slot[].path_indptr.unsafe_ptr()), 0, rows, features,
                                trees, outputs, rf_input, 0, marked)
    var nnz = Int(slot[].path_indptr[rows])
    slot[].path_indices = List[Int64](length=max(nnz, 1), fill=0)
    _ = xt_forest_decision_path(call[].route.third, model[0], model[1], model[2], model[3], model[4], call[].x.data,
                                Int(parent.unsafe_ptr()), Int(slot[].path_indptr.unsafe_ptr()),
                                Int(slot[].path_indices.unsafe_ptr()), rows, features, trees, outputs, rf_input, 1,
                                marked)
    _ = len(parent)  # read by the glue through its address


def _log_in_place(call: MutPointer[MemberCall, MutUntrackedOrigin], estimator: String) raises:
    """predict_log_proba's logarithm (FM_QUERY_LOG_PROBA): the soft binary64 log (log 0 is -inf) of every float64
    probability of the dense answer, on the x_trees glue's device in place (XT_FOREST_LOG_PROBA; the host column runs
    the same body), lane w520-s4a: was the host libm's log over the downloaded rows."""
    var view = call[].dst
    if not view.dense_host(MEMBER_F64):
        raise Error("TypeError: a " + estimator + " member's predict_log_proba writes a dense host float64 buffer")
    if not call[].route.has_third:
        raise Error("NotImplementedError: mojolearn: this " + estimator + " member's route names no x_trees glue "
            + "entry (predict_log_proba runs on the C library's route)")
    var count = view.rows * view.cols
    if count == 0:
        return
    _ = xt_forest_log_proba(call[].route.third, view.data, count)


def _apply_dst(view: MemberMatrix, rows: Int, trees: Int, estimator: String) raises:
    """The leaf indices' destination of apply and predict_with_leaves: scikit-learn's int64 leaf indices, rows x
    trees (a single tree's apply (n,) is rows x 1)."""
    if not view.dense_host(MEMBER_I64):
        raise Error("TypeError: a " + estimator + " member writes the leaf indices as a dense host int64 view")
    if view.rows != rows or view.cols != trees:
        raise Error("ValueError: the leaf buffer holds one int64 leaf index per row of X and tree")


# ======================================================================================================================
# MISSING VALUES (lane w1101, lane w1101b; ensemble/missing_side.mojo the rule and the prediction's column word,
# ensemble/forest_missing.mojo the stored form and WHO FINDS THE NaN). Everything below runs for a model whose fit held a
# NaN or a call whose X holds one, or in the place of the admission's test of X (`_x_missing`). Nothing is inside a walk.
# ======================================================================================================================


# TOMBSTONE: the twin model over widened rows (lane w1101's `_MissingOps`, `_missing_model`, `_missing_ops`, and
# ensemble/forest_missing.mojo `missing_twin_wide`, `missing_twin_columns`, `missing_widen_rows`: X copied two or three
# times as wide and a twin column / threshold array, so that the unchanged `x <= threshold` walks answered by the
# missing sides) deleted 2026-12-29 by lane w1101b: every walk that reads a fitted forest has a MISSING compile-time
# form over the caller's own rows and the MISSING MODEL's column words (`_marked_columns`). Not an experiment arm; the
# code is recoverable at lane/w1101's head 491e06426a.


def _marked_columns(slot: _SlotPtr) raises -> List[Int32]:
    """(lane w1101b) The column words of the state's MISSING MODEL (ensemble/missing_side.mojo, THE PREDICTION'S
    COLUMN WORD; ensemble/forest_missing.mojo `missing_mark_columns`): each split node's column and its missing side
    (the state's own, or made here from its nodes' rows where its fit saw no NaN: `missing_sides_of`, which refuses in
    words a model that holds no row counts either). A driver loop over the model's nodes, once per twin (and once per
    call of an embedding whose fit held a NaN)."""
    var sides = missing_sides_of(slot[].missing, slot[].offsets, slot[].left, slot[].moments, slot[].counts)
    return missing_mark_columns(slot[].colid, slot[].left, sides, slot[].features)


def _fit_x_test(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin], estimator: String,
                key: EntryRef) raises -> Bool:
    """A FIT's X handed untested (MEMBER_X_UNTESTED): where the image scans the plane it uploads (XF_CAP_DEVICE_SCAN)
    the image answers; else ONE host scan here, the pass the caller's admission made before it deferred to the member:
    an infinity is refused in the public words, a NaN is a missing value (refused here for the kinds that take none).
    The flag is cleared: X is tested once. (Lane w1101b) Answers whether this scan found a NaN: the fit's request
    says so to its image (XF_SHAPE_X_MISSING), so an image that scans nothing itself (the ExtraTrees images) takes
    its missing-value form without a second pass; the RF images scan the plane they upload and do not read it."""
    call[].flags = call[].flags & ~MEMBER_X_UNTESTED
    if not call[].x.dense_host(MEMBER_F32):
        return False
    if (_slot_caps(slot, key) & XF_CAP_DEVICE_SCAN) != 0:
        return False
    var state = missing_x_state(call[].x)
    if state == MISSING_X_INFINITE:
        raise Error(member_value_error_finite(_public_name(slot, estimator), "X"))
    if state == MISSING_X_NAN and not _takes_missing(slot):
        # the public non-finite words, then who does take a missing value
        raise Error(member_value_error_finite(_public_name(slot, estimator), "X") + " " + _public_name(slot, estimator)
            + " takes no missing values: " + FOREST_MISSING_TAKEN)
    return state == MISSING_X_NAN


def _takes_missing(slot: _SlotPtr) -> Bool:
    """Whether the state's FIT takes a NaN in X as a missing value (ensemble/missing_rows.mojo `member_takes_missing`
    says the same of its plan): the layouts ensemble/missing_side.mojo FOREST_MISSING_* name (lane w1101b: the
    ExtraTrees layout and RandomTreesEmbedding, whose forest is that layout's, too). The criteria and settings an
    image does not serve with missing values are refused by the image in words. (A PREDICTION takes a NaN for every
    tree kind: by the missing sides, or by the node counts.)"""
    return FOREST_MISSING_ET if (slot[].et or slot[].rte) else FOREST_MISSING_RF


def _x_state(call: MutPointer[MemberCall, MutUntrackedOrigin], estimator: String) raises -> Int:
    """What the rows a call reads of its dense host X hold (`missing_x_state`): every row, or under a row index that
    index's alone (a fold's prediction over the whole base X)."""
    if call[].row_index.rows == 0:
        return missing_x_state(call[].x)
    var wide = List[Int64]()
    var index = _row_numbers(call, estimator, wide)
    var state = missing_x_state_rows(call[].x.data, index, call[].row_index.rows, call[].x.cols)
    _ = len(wide)  # read through its address above
    return state


def _x_missing(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin], estimator: String) raises -> Bool:
    """Whether a vote (predict, predict_proba, score) is walked by the missing sides. X is read HERE only in the place of
    the admission's one test of it, which the public door and the composed score defer to the member (MEMBER_X_UNTESTED;
    core/member_host_surface.mojo `member_host_x_deferred`), or where the caller did not find its X finite
    (MEMBER_X_NONFINITE: a meta-estimator's prediction, an explainer's):
      * on a route that walks host rows (the sequential and strict routes): one host scan across the cores, of the rows
        the call reads, the scan the admission made;
      * on the resident route: nothing here. That route tests the words it uploads and refuses a non-finite one;
        `_x_refused_missing` reads that refusal (the caller's fallback).
    A call told neither (a prediction inside a meta-estimator's fit, whose X its proof read, or of rows its caller found
    finite) reads nothing: the model says it, by its missing sides, which a fit whose data held a NaN keeps.
    An infinity is refused in the public words (scikit-learn's `ensure_all_finite="allow-nan"`)."""
    var asks = (call[].flags & (MEMBER_X_UNTESTED | MEMBER_X_NONFINITE)) != 0
    call[].flags = call[].flags & ~MEMBER_X_UNTESTED
    if not slot[].fitted or not call[].x.dense_host(MEMBER_F32) or (call[].flags & MEMBER_X_FINITE) != 0:
        return False  # (MEMBER_X_FINITE: the meta-estimator that asks read X and found it finite)
    if not asks:
        return len(slot[].missing) > 0
    _ensure_prepared(slot)
    if slot[].route != FOREST_ROUTE_SEQUENTIAL and slot[].route != FOREST_ROUTE_STRICT:
        return False
    var state = _x_state(call, estimator)
    if state == MISSING_X_INFINITE:
        raise Error(member_value_error_finite(_public_name(slot, estimator), "X"))
    return state == MISSING_X_NAN


def _x_refused_missing(slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin], estimator: String,
                       text: String) raises -> Bool:
    """A prediction refused by its route: True when the refusal is the route's own finite test of X (the resident
    snapshot's and the host groves' "requires finite Float32 values") and the caller should predict by the missing
    sides: host rows that hold a NaN and no infinity (one host scan, on this refusal path only), or (lane w1101b)
    rows in a device slot, which are NOT brought home: THE MISSING TWIN's own input test is a launch over the rows
    where they are, passes a NaN and refuses an infinity in the same words, which the caller then raises. False for
    every other refusal and for host rows with an infinity (the caller raises the refusal again).
    The auxiliary walk (apply, staged_predict, predict_with_leaves, decision_path: ensemble/forest_auxiliary_units.mojo)
    tests each row as it walks it and refuses one that is not finite in its own words: the same answer; an infinity is
    refused here in the public words, which no door puts on that text."""
    var by_walk = "valid finite trees and input" in text
    if not by_walk and "requires finite Float32 values" not in text:
        return False
    var x = call[].x
    if by_walk:
        if not x.dense_host(MEMBER_F32):
            return False
        var held = _x_state(call, estimator)
        if held == MISSING_X_INFINITE:
            raise Error(member_value_error_finite(_public_name(slot, estimator), "X"))
        return held == MISSING_X_NAN
    if member_is_handoff(x):
        return True
    if not x.dense_host(MEMBER_F32):
        return False
    return _x_state(call, estimator) == MISSING_X_NAN


def _twin_drop[name: StaticString](slot: _SlotPtr):
    """THE MISSING TWIN's end: its snapshot back to its image and its state out of the store. Called before the
    state's next fit, its next import and its release; nothing for a state with no twin (one compare)."""
    var handle = slot[].twin
    if handle == 0:
        return
    slot[].twin = 0
    try:
        var held = _SlotPtr(unsafe_from_address=_ForestStore[name].lookup(handle))
        _release_snapshot(held)
        _ = _ForestStore[name].release(handle)
    except:
        pass


def _twin[name: StaticString](slot: _SlotPtr) raises -> _SlotPtr:
    """THE MISSING TWIN (lane w1101; lane w1101b: no widened rows): a state of this store holding this model as a
    MISSING MODEL (ensemble/missing_side.mojo, THE PREDICTION'S COLUMN WORD: the same features, thresholds, children
    and leaves; each split node's column word carries its missing side, `_marked_columns`) and `marked` 1, built ONCE
    at the state's first prediction whose X holds a NaN (concurrent first calls build it once, under the state's own
    lock word) and kept until the state's next fit, import or release. It is an ordinary fitted state: its route, its
    snapshot and the bound on resident snapshots are the member's own (`_prepare`, `_hold`), and every walk it asks
    of an image or of the glue is that walk's MISSING compile-time form (its `marked` word in the request), over the
    caller's own rows: no row is copied or widened for it. Its cost: one copy of the model's arrays a state that
    predicts rows with a NaN."""
    var lock = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=slot[].prepare_lock)))
    shared_slot_lock(lock)
    try:
        if slot[].twin == 0:
            var state = ForestMemberSlot()
            state.colid = _marked_columns(slot)
            state.marked = 1
            state.classifier = slot[].classifier
            state.et = slot[].et
            state.fast = slot[].fast
            state.groves = slot[].groves
            state.engine_word = [1.0 if state.groves else 0.0]
            state.features = slot[].features
            state.trees = slot[].trees
            state.nodes = slot[].nodes
            state.outputs = slot[].outputs
            state.classes = slot[].classes
            state.mo = slot[].mo.copy()
            state.offsets = slot[].offsets.copy()
            state.quesval = slot[].quesval.copy()
            state.left = slot[].left.copy()
            state.leaves = slot[].leaves.copy()
            state.scalars = slot[].scalars.copy()
            state.caps = slot[].caps
            state.key = slot[].key
            state.fitted = True
            slot[].twin = _ForestStore[name].mint(state^)
    finally:
        shared_slot_unlock(lock)
    return _SlotPtr(unsafe_from_address=_ForestStore[name].lookup(slot[].twin))


# TOMBSTONE: the widened rows of a prediction whose X holds a NaN (lane w1101's `_MissingCall`, `_missing_enter`,
# `_missing_leave`: the call's rows copied two or three times as wide, a row index's rows gathered and a hand-off slot's
# brought home for it) deleted 2026-12-29 by lane w1101b: every prediction walk has a MISSING compile-time form that
# reads the caller's own rows (ensemble/missing_side.mojo, THE PREDICTION'S COLUMN WORD). Not an experiment arm; the
# code is recoverable at lane/w1101's head 491e06426a.


def _predict_missing[name: StaticString](slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin],
                                         proba: Bool, estimator: String) raises:
    """PREDICT / PREDICT_PROBA of an X that holds a NaN: the member's own predict (`_predict`: its routes, its vote,
    its codes, its row index, its device rows, its hand-off X and dst) on THE MISSING TWIN, over the call as it is:
    no row is copied (lane w1101b)."""
    _require_fitted(slot, estimator)
    var twin = _twin[name](slot)
    _predict(twin, call, proba, estimator)


def _predict_any[name: StaticString](slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin], proba: Bool,
                                     estimator: String) raises:
    """PREDICT / PREDICT_PROBA: `_predict` as it was for an X without a NaN; for one that holds a NaN (`_x_missing`,
    or the resident route's own refusal of the words it uploaded, `_x_refused_missing`), `_predict_missing`."""
    if _x_missing(slot, call, estimator):
        _predict_missing[name](slot, call, proba, estimator)
        return
    try:
        _predict(slot, call, proba, estimator)
        return
    except error:
        if not _x_refused_missing(slot, call, estimator, String(error)):
            raise error^
    _predict_missing[name](slot, call, proba, estimator)


def _score_any[name: StaticString](slot: _SlotPtr, call: MutPointer[MemberCall, MutUntrackedOrigin],
                                   estimator: String) raises:
    """SCORE, as `_predict_any`: the member's own `_score` on THE MISSING TWIN for an X that holds a NaN."""
    var missing = _x_missing(slot, call, estimator)
    if not missing:
        try:
            _score(slot, call, estimator)
            return
        except error:
            if not _x_refused_missing(slot, call, estimator, String(error)):
                raise error^
    _require_fitted(slot, estimator)
    var twin = _twin[name](slot)
    _score(twin, call, estimator)  # (lane w1101b) over the call as it is: its rows, y and weights where they are


def _auxiliary_any[name: StaticString, rf_input: Bool](slot: _SlotPtr,
                                                       call: MutPointer[MemberCall, MutUntrackedOrigin], which: Int,
                                                       estimator: String) raises:
    """apply / staged_predict / predict_with_leaves: `_auxiliary` as it was; for an X that holds a NaN the same glue
    call on THE MISSING TWIN (the walk's MISSING form over the caller's rows; the twin's node ids are the model's). X is
    read by the walk alone, whose every row's test finds the NaN (`_x_refused_missing`): nothing is read for it here. A
    model whose fit held a NaN is walked on the twin at once, which refuses an infinity by the same test."""
    if len(slot[].missing) == 0:
        try:
            _auxiliary[rf_input](slot, call, which, estimator)
            return
        except error:
            if not _x_refused_missing(slot, call, estimator, String(error)):
                raise error^
    _require_fitted(slot, estimator)
    var twin = _twin[name](slot)
    try:
        _auxiliary[rf_input](twin, call, which, estimator)
    except error:
        _ = _x_refused_missing(slot, call, estimator, String(error))  # (an infinity in the public words)
        raise error^


def _decision_path_any[name: StaticString, rf_input: Bool](slot: _SlotPtr,
                                                           call: MutPointer[MemberCall, MutUntrackedOrigin],
                                                           estimator: String) raises:
    """decision_path, as `_auxiliary_any`; the twin's answer (the CSR words of the model's own node ids) is moved
    into this state, which the RESULT's blocks are read from."""
    if len(slot[].missing) == 0:
        try:
            _decision_path[rf_input](slot, call, estimator)
            return
        except error:
            if not _x_refused_missing(slot, call, estimator, String(error)):
                raise error^
    _require_fitted(slot, estimator)
    var twin = _twin[name](slot)
    try:
        _decision_path[rf_input](twin, call, estimator)
    except error:
        _ = _x_refused_missing(slot, call, estimator, String(error))  # (an infinity in the public words)
        raise error^
    swap(slot[].path_indptr, twin[].path_indptr)
    swap(slot[].path_indices, twin[].path_indices)
    swap(slot[].path_nodes, twin[].path_nodes)


def fm_member[name: StaticString, rf_layout: Bool, notices: Bool](operation: Int, address: Int,
                                                                   estimator: String) raises -> Int:
    """One member call on the store `name` (the family's own store).
    `rf_layout`: the family fits on the RF slots (Tree, Forest), whose fit
    computes feature importances; the ExtraTrees family does not.
    `notices`: the family's fit can raise a notice (Forest: max_samples
    without bootstrap, partial out-of-bag scores). Tree's only notice was the
    n_bins clamp, no longer raised (lane w3-fix-h, 2026-11-24), so it does
    not advertise MEMBER_CAN_NOTICES and its callers skip the notice read."""
    var call = MutPointer[MemberCall, MutUntrackedOrigin](unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        call[].reads = MEMBER_READS_Y_COLUMNS | MEMBER_READS_LABEL_COLUMNS
        # THE FOLD ROWS (lane vdf-scope-trees): MEMBER_CAN_ROW_INDEX and
        # MEMBER_CAN_SCOPE on a route whose image keeps a device store
        # (XF_CAP_DEV_ROWS: the RandomForest and ExtraTrees GPU images; one
        # entry call per capability question, asked once per member class).
        if call[].state == 0:
            var held = _capabilities(True, rf_layout, True, notices)
            if _dev_rows_route(call):
                held |= MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE
                if member_handoff_route(call[].route):
                    held |= MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_DST_PREDICT  # (dst: lane w1027, `_predict_handed`)
            return held
        var known = _SlotPtr(unsafe_from_address=_ForestStore[name].lookup(call[].state))
        if known[].rte:
            # RandomTreesEmbedding (FM_KIND_EMBEDDING): a transformer; (lane w665) with the family's notices (the warm
            # start's UserWarning when n_estimators is unchanged)
            var rte_mask = MEMBER_CAN_FIT | MEMBER_CAN_TRANSFORM | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_GIL_FREE
            # (lane w1107) its fit reads row weights, and on a GPU image X and the weights where they lie (`_fit_handed`)
            rte_mask |= MEMBER_CAN_SAMPLE_WEIGHT | MEMBER_WRITES_CSR
            if _slot_dev_rows(known, call) and member_handoff_route(call[].route):
                rte_mask |= MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_W_FIT
            return (rte_mask | MEMBER_CAN_NOTICES) if notices else rte_mask
        # every setting takes row weights (lane w707a: the out-of-bag regressor's fit too, `_forest_oob`; it refused
        # them before)
        # (lane w665) every state of a family with notices advertises them (the ExtraTrees family's since this lane:
        # the warm start's UserWarning and the partial out-of-bag one); was `notices and not known[].et`
        var mask = _capabilities(known[].classifier, known[].importances or len(known[].imp) > 0, True, notices)
        if known[].caps >= 0 and (known[].caps & XF_CAP_MEMBERS) != 0:
            # (lane w1443) KIND-EXACT, of a state whose image grows several members' trees in the same launches or
            # rounds: an identical ExtraTrees GPU image, or an identical NVIDIA or AMD RandomForest one (`_fit_members`)
            call[].reads |= MEMBER_READS_MEMBERS
        if _slot_dev_rows(known, call):
            if call[].route.vendor != VENDOR_METAL:
                # (lane w1448) several members' scores, or a regressor's predictions, in one request (`_answer_members`). Not
                # on Apple, where macOS cuts a command buffer that holds the GPU too long
                call[].reads |= MEMBER_READS_SCORE_MEMBERS if known[].classifier else MEMBER_READS_PREDICT_MEMBERS
            mask |= MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE
            if member_handoff_route(call[].route):
                mask |= MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_DST_PREDICT  # (dst: lane w1027, `_predict_handed`)
                # (lane w1090d: `_fit_handed`; lane w1107: the sample weights too)
                mask |= MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_Y_FIT | MEMBER_DEVICE_W_FIT
                if known[].classifier:
                    # (the first largest of the float32 vote: `forest_argmax_row`; lane w1196: of several outputs, written)
                    mask |= MEMBER_DEVICE_DST_CODES if known[].mo.multi() else MEMBER_CODES_OF_PROBA
        return mask
    if operation == MEMBER_OP_NEW:
        if not call[].params:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a forest member needs its parameter words")
        call[].state = _mint[name](_F64P(unsafe_from_address=call[].params), call[].param_count)
        _admit_caps(_SlotPtr(unsafe_from_address=_ForestStore[name].lookup(call[].state)), call)
        return 0
    if operation == MEMBER_OP_FREE:
        var held = _SlotPtr(unsafe_from_address=_ForestStore[name].lookup(call[].state))
        _twin_drop[name](held)  # (lane w1101) THE MISSING TWIN goes with its state (one compare)
        _release_snapshot(held)
        _ = _ForestStore[name].release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        # With a state the state answers; with none, the kind word of the NEW
        # parameters (word 0) and the caller's `call.classes` (item 10).
        var proba = call[].flags == MEMBER_OP_PREDICT_PROBA
        var classifier: Bool
        # (the ExtraTrees layout no longer decides the probabilities' dtype: every classifier's is float64, below)
        if call[].state != 0:
            var known = _SlotPtr(unsafe_from_address=_ForestStore[name].lookup(call[].state))
            if known[].rte:
                # RandomTreesEmbedding: TRANSFORM writes float64 rows x n_output_features_ (0 before a fit)
                call[].classes = 0
                if (call[].flags & MEMBER_FAMILY_QUERY) != 0 and call[].block == FM_QUERY_APPLY:
                    # lane fix-csmoke (round 1: csmoke_c.p3trees_embedding_case, RandomTreesEmbedding.apply refused "its
                    # output is not sized by the core"): apply is int64 rows x trees (`_rte_apply`, scikit-learn's
                    # dtype), its rows X's, as the other forests' apply is answered below
                    _require_fitted(known, estimator)
                    call[].dst.rows = call[].x.rows
                    call[].out_cols = known[].trees
                    call[].out_dtype = MEMBER_I64
                    return 0
                call[].out_cols = Int(known[].rte_width[0]) if len(known[].rte_width) > 0 else 0
                if call[].flags == MEMBER_OP_TRANSFORM:
                    call[].out_dtype = MEMBER_F64
                return 0
            call[].classes = known[].classes
            classifier = known[].classifier
            if (call[].flags & MEMBER_FAMILY_QUERY) != 0:
                # lane fix-trees-meta (smoke 2afcec3334: "RandomForestClassifier.apply's output is not sized by the
                # core", and staged_predict / predict_with_leaves, every tree class): the C path's row queries asked
                # as themselves (core/member_host_door.mojo `member_host_call_result`, a query with no size rule) are
                # answered here from the fitted shape `_auxiliary` checks: rows X's, apply int32 rows x trees,
                # staged_predict float32 rows x (trees * outputs), predict_with_leaves float32 rows x outputs and its
                # second output (the leaves, int32 rows x trees) as `dst.cols`. One compare on every other OUTPUTS
                var which = call[].block
                if which == FM_QUERY_APPLY or which == FM_QUERY_STAGED or which == FM_QUERY_WITH_LEAVES:
                    _require_fitted(known, estimator)
                    call[].dst.rows = call[].x.rows
                    if which == FM_QUERY_APPLY:
                        # scikit-learn's int64 leaf indices (a single tree's (n,): one column)
                        call[].out_cols = known[].trees
                        call[].out_dtype = MEMBER_I64
                    elif which == FM_QUERY_STAGED:
                        call[].out_cols = known[].trees * known[].outputs
                        call[].out_dtype = MEMBER_F32
                    else:
                        call[].out_cols = known[].outputs
                        call[].out_dtype = MEMBER_F32
                        call[].dst.cols = known[].trees
                    return 0
            if known[].mo.multi():
                # THE MULTI-OUTPUT CLASSIFIER (lane trees-multioutput): predict int32 codes rows x n_outputs,
                # predict_proba rows x the counts' sum, float64 (scikit-learn's: a list of float64 arrays for every
                # tree and forest, below). One compare for every other state
                call[].out_cols = known[].mo.proba_cols() if proba else known[].mo.n_outputs
                if call[].flags == MEMBER_OP_PREDICT:
                    call[].out_dtype = MEMBER_I32
                elif proba:
                    call[].out_dtype = MEMBER_F64
                return 0
            if not known[].classifier and known[].outputs > 1 and call[].flags == MEMBER_OP_PREDICT:
                # THE MULTI-OUTPUT REGRESSOR (lane trees-multi2): predict float32 rows x targets (its leaf width)
                call[].out_cols = known[].outputs
                call[].out_dtype = MEMBER_F32
                return 0
        else:
            if not call[].params or call[].param_count < 1:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a forest member answers OUTPUTS without a state from its parameter words")
            var word = _F64P(unsafe_from_address=call[].params)[unsafe_offset=0]
            classifier = word == 0.0 or word == 2.0
            if classifier and call[].y.cols > 1 and call[].class_counts != 0:
                # THE 2-D y with no state (lane trees-multioutput, as the k-NN member answers it): every output's
                # columns in turn for predict_proba, one code per output for predict
                var given = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].class_counts)
                var proba_cols = 0
                for j in range(call[].y.cols):  # small-loop(the outputs' class counts)
                    proba_cols += given[unsafe_offset=j]
                call[].out_cols = proba_cols if proba else call[].y.cols
                if call[].flags == MEMBER_OP_PREDICT:
                    call[].out_dtype = MEMBER_I32
                elif proba:
                    call[].out_dtype = MEMBER_F64  # (as with a state, above)
                return 0
            if not classifier and call[].y.cols > 1 and call[].flags == MEMBER_OP_PREDICT:
                # THE 2-D y of a regressor with no state (lane trees-multi2): one value per target
                call[].out_cols = call[].y.cols
                call[].out_dtype = MEMBER_F32
                return 0
        call[].out_cols = call[].classes if proba else 1
        # predict: int32 codes (classifier) or float32 values; predict_proba
        # (classifier only) float64. Another operation stays unsaid.
        if call[].flags == MEMBER_OP_PREDICT:
            call[].out_dtype = MEMBER_I32 if classifier else MEMBER_F32
        elif proba and classifier:
            # 2026-12-15: every tree and forest classifier's probabilities are float64, scikit-learn's predict_proba
            # dtype for DecisionTree, ExtraTree, RandomForest and ExtraTrees alike (`_predict` widens the float32
            # vote into a float64 buffer). Was float64 for ExtraTrees only (parity-main G14) and float32 for the
            # random forest and the trees, against their schema's F64 since this change and scikit-learn's
            call[].out_dtype = MEMBER_F64
        return 0
    if (operation == MEMBER_OP_PREDICT and (call[].flags & MEMBER_FAMILY_QUERY) != 0
            and call[].block == FM_QUERY_TREE_SHAPE):
        # THE TREE SHAPE QUERY: no state read (above).
        _tree_shape_query(call, estimator)
        return 0
    var slot = _SlotPtr(unsafe_from_address=_ForestStore[name].lookup(call[].state))
    if slot[].twin != 0 and (operation == MEMBER_OP_FIT or operation == MEMBER_OP_IMPORT):
        # (lane w1101) THE MISSING TWIN holds the model that this fit or import replaces (one compare an operation)
        _twin_drop[name](slot)
    if slot[].rte:
        # RANDOMTREESEMBEDDING (FM_KIND_EMBEDDING): fit (fit_transform), transform, apply, export, import
        if operation == MEMBER_OP_FIT and member_is_handoff(call[].x):
            _fit_handed(slot, call, estimator)
        elif operation == MEMBER_OP_FIT:
            _rte_fit(slot, call, estimator)
        elif operation == MEMBER_OP_TRANSFORM:
            # (MEMBER_X_FINITE: the meta-estimator that asks read X and found it finite)
            _rte_transform(slot, call, estimator, 0 if (call[].flags & MEMBER_X_FINITE) != 0 else -1)
        elif (operation == MEMBER_OP_PREDICT and (call[].flags & MEMBER_FAMILY_QUERY) != 0
                and call[].block == FM_QUERY_APPLY):
            _rte_apply(slot, call, estimator)
        elif (operation == MEMBER_OP_PREDICT and (call[].flags & MEMBER_FAMILY_QUERY) != 0
                and call[].block == FM_QUERY_DECISION_PATH):
            _decision_path_any[name, False](slot, call, "RandomTreesEmbedding")  # the ExtraTrees layout's input
        elif operation == MEMBER_OP_EXPORT and call[].block == MEMBER_BLOCK_NOTICES and (
                call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
            # (lane w665) FIT NOTICES by name (the warm start's), as every forest state's below
            call[].dst = MemberMatrix(Int(slot[].notices.unsafe_ptr()), len(slot[].notices) // MEMBER_NOTICE_WORDS,
                                      MEMBER_NOTICE_WORDS, MEMBER_F64)
        elif operation == MEMBER_OP_EXPORT:
            _export(slot, call, estimator)
        elif operation == MEMBER_OP_IMPORT:
            _import(slot, call, estimator)
        else:
            member_unsupported("RandomTreesEmbedding", operation)
        return 0
    if operation == MEMBER_OP_PREDICT and (call[].flags & MEMBER_FAMILY_QUERY) != 0:
        # THE C PATH'S QUERIES (lane M-TREES, module flag note): one compare on a plain predict
        var which = call[].block
        if which == FM_QUERY_APPLY or which == FM_QUERY_STAGED or which == FM_QUERY_WITH_LEAVES:
            _auxiliary_any[name, rf_layout](slot, call, which, estimator)  # (lane w1101) a NaN by the missing sides
        elif which == FM_QUERY_DEPTH or which == FM_QUERY_N_LEAVES:
            _state_shape(slot, call, which == FM_QUERY_DEPTH, estimator)
        elif which == FM_QUERY_DECISION_PATH:
            _decision_path_any[name, rf_layout](slot, call, estimator)  # scikit-learn's decision_path (lane w520-s4)
        else:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a forest member has no query " + String(which))
        return 0
    if (operation == MEMBER_OP_PREDICT_PROBA and (call[].flags & MEMBER_FAMILY_QUERY) != 0
            and call[].block == FM_QUERY_LOG_PROBA):
        # predict_log_proba (lane w520-s4): predict_proba's own route, then the logarithm in place
        if member_is_handoff(call[].dst):
            # audit w1027a: refused at the door, before a vote is made (was: the vote went into the slot, and only then
            # did `_log_in_place` refuse what is not a host float64 buffer). One compare per predict_log_proba call
            raise Error("TypeError: a " + estimator + " member's predict_log_proba writes a dense host float64 buffer "
                        + "(no hand-off slot: ask predict_proba into the slot)")
        _predict_any[name](slot, call, True, estimator)
        _log_in_place(call, estimator)
        return 0
    # (lane w1101) PREDICT / PREDICT_PROBA / SCORE through `_predict_any` / `_score_any`: the member's own bodies, and
    # for an X that holds a NaN the same bodies on THE MISSING TWIN
    if operation == MEMBER_OP_FIT:
        if (call[].flags & MEMBER_FIT_MEMBERS) != 0:  # (lane w1443: one bit test a fit; 0 of every lone fit)
            _fit_members[name](call, estimator)
        elif member_is_handoff(call[].x):
            _fit_handed(slot, call, estimator)
        else:
            _fit(slot, call, estimator)
    elif (operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_SCORE) and (call[].flags & MEMBER_FIT_MEMBERS) != 0:
        _answer_members[name](call, estimator, operation == MEMBER_OP_SCORE)  # (lane w1448: one bit test; 0 of a lone call)
    elif operation == MEMBER_OP_PREDICT:
        _predict_any[name](slot, call, False, estimator)
    elif operation == MEMBER_OP_PREDICT_PROBA:
        _predict_any[name](slot, call, True, estimator)
    elif operation == MEMBER_OP_SCORE:
        _score_any[name](slot, call, estimator)
    elif operation == MEMBER_OP_EXPORT and call[].block == MEMBER_BLOCK_NOTICES and (
            call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # FIT NOTICES, by name (never in the index walk).
        call[].dst = MemberMatrix(Int(slot[].notices.unsafe_ptr()), len(slot[].notices) // MEMBER_NOTICE_WORDS,
                                  MEMBER_NOTICE_WORDS, MEMBER_F64)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call, estimator)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call, estimator)
    else:
        member_unsupported(estimator, operation)
    return 0


# ---------------------------------------------------------------- several members in one request (lane w1443)
from core.abi.abi_members import (
    MEMBER_FIT_MEMBERS, MEMBERS_FITTED, member_members_answer, member_members_call, member_members_of,
    member_members_refuse,
)
from core.abi.abi_reads import MEMBER_READS_MEMBERS, MEMBER_READS_PREDICT_MEMBERS, MEMBER_READS_SCORE_MEMBERS
from core.abi.abi_members import MembersAt  # lane w1448 (`_answer_members`)
from core.device_route import VENDOR_METAL
from ensemble.forest_calls import xf_answer_members
from ensemble.forest_members_types import ForestAnswers
from core.abi.abi_core import MEMBER_HOME_HANDOFF
from core.io.io_enter import MemberHandoffSaved
from ensemble.forest_calls import xf_fit_members
from ensemble.forest_fit_request import XF_CAP_MEMBERS, ForestFitArgs
from ensemble.forest_members_types import FOREST_MEMBER_FITTED, ForestMembers

comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]
#: How a member's call names its rows (`_members_shape`): X in a hand-off slot; the whole host X and a host row index;
#: host rows as they are
comptime _FM_HANDED = 0
comptime _FM_INDEXED = 1
comptime _FM_WHOLE = 2
#: the call flags no member of a set may carry: what each asks is its lone fit's alone
comptime _FM_LONE_FLAGS = FM_FLAG_TREE_IMPORTANCE | FM_FLAG_TREE_START | MEMBER_X_F_ORDER | MEMBER_X_NONFINITE


struct _GroupRows(Movable):
    """One fold group's rows as the image's request names them, and the host words behind them, kept to the request's
    end."""
    var ready: Bool
    var x: Int
    var y: Int
    var n: Int
    var store_id: Int  # XF_FIT_ROWS's store slot (`x` the int64 row numbers), or -1: `x` is the rows
    var entered: Bool
    var saved: MemberHandoffSaved
    var flags: Int  # the first member's own, put back with its views
    var fold: _FoldRows
    var x_rows: List[Float32]
    var y_rows: List[Int32]  # codes, or targets as their bits

    def __init__(out self, lead: _CallPtr):
        self.ready = False
        self.x = lead[].x.data
        self.y = lead[].y.data
        self.n = lead[].x.rows
        self.store_id = -1
        self.entered = False
        self.saved = MemberHandoffSaved(lead[].x, lead[].flags)
        self.flags = lead[].flags
        self.fold = _FoldRows()
        self.x_rows = List[Float32]()
        self.y_rows = List[Int32]()

    def open(mut self, slot: _SlotPtr, lead: _CallPtr, shape: Int, estimator: String) raises:
        """The statements of `_fit_handed` and `_fit` that take a fit's rows and targets, once for the group."""
        if shape == _FM_HANDED:
            if not member_handoff_finite(lead[].route, lead[].x):
                raise Error("the rows are not finite")  # (never shown: each member's lone fit)
            lead[].flags = lead[].flags & ~MEMBER_X_UNTESTED
            self.saved = member_handoff_enter(lead, estimator)
            self.entered = True
            self.x = lead[].x.data
            self.y = lead[].y.data
        elif shape == _FM_INDEXED:
            self.fold = _fold_rows(slot, lead, estimator)
            self.n = self.fold.n
            self.store_id = self.fold.store_id
            if self.store_id >= 0 and lead[].y_pin != 0:
                self.y = _scope_y_word(slot, lead)
            else:
                self.y_rows = List[Int32](length=self.n, fill=0)
                _take_rows_i32(lead[].y.data, self.fold.index, self.n, Int(self.y_rows.unsafe_ptr()))
                self.y = Int(self.y_rows.unsafe_ptr())
            if self.store_id >= 0:
                self.x = self.fold.index
            else:
                self.x_rows = List[Float32](length=self.n * lead[].x.cols, fill=0.0)
                _take_rows_f32(lead[].x.data, self.fold.index, self.n, lead[].x.cols, Int(self.x_rows.unsafe_ptr()))
                self.x = Int(self.x_rows.unsafe_ptr())
        self.ready = True

    def close(self, lead: _CallPtr):
        """The first member's views and flags as the caller gave them."""
        if self.entered:
            self.saved.restore(lead)
        lead[].flags = self.flags


struct _Grown(Movable):
    """What one member's request writes outside its export: its importances and its loop's two words."""
    var member: Int  # its number in the caller's request
    var rows: Int
    var cols: Int
    var classes: Int
    var imp: List[Float32]
    var loop: List[Int]

    def __init__(out self, member: Int, rows: Int, cols: Int, classes: Int, importances: Bool):
        self.member = member
        self.rows = rows
        self.cols = cols
        self.classes = classes
        self.imp = List[Float32](length=cols if importances else 0, fill=0.0)
        self.loop = List[Int](length=2, fill=-1)


def _members_shape(slot: _SlotPtr, call: _CallPtr) -> Int:
    """Whether `_fit_members` fits this member, and by which form (_FM_*): a tree or a forest of either layout over one
    column of targets, a classifier's or the squared error's, with no row or class weights, out-of-bag words, warm start,
    constraints or pruning. -1: anything else (its lone fit's). No word of the call or the state is changed."""
    if slot[].rte or slot[].oob or slot[].caps < 0 or _warm_asked(slot):
        return -1
    if slot[].et and slot[].classifier and (slot[].caps & XF_CAP_ET_CODES) == 0:
        return -1  # (a host image's float32 codes: no image that serves the request)
    if (call[].fit_output != 0 or call[].column_index.rows > 0 or call[].weights.rows > 0 or call[].y.cols != 1
            or call[].y.rows != call[].x.rows or (call[].flags & _FM_LONE_FLAGS) != 0):
        return -1
    if slot[].classifier:
        if call[].classes < 2:
            return -1
    elif _criterion_word(slot) != FM_CRIT_SQUARED:
        return -1
    if (call[].flags & MEMBER_FIT_OPTIONS) != 0 and call[].params != 0:
        var options = _F64P(unsafe_from_address=call[].params)
        if call[].param_count > FM_OPTION_CCP_ALPHA and options[unsafe_offset=FM_OPTION_CCP_ALPHA] != 0.0:
            return -1
        if call[].param_count > FM_OPTION_CLASS_WEIGHT and options[unsafe_offset=FM_OPTION_CLASS_WEIGHT] != Float64(FOREST_CW_NONE):
            return -1
        if call[].param_count > FM_OPTION_MONOTONIC and options[unsafe_offset=FM_OPTION_MONOTONIC] != 0.0:
            return -1
    var words = MEMBER_I32 if slot[].classifier else MEMBER_F32
    if call[].x.home == MEMBER_HOME_HANDOFF:
        var served = call[].y.home == MEMBER_HOME_HANDOFF or call[].y.dense_host(words)
        return _FM_HANDED if served and call[].row_index.rows == 0 else -1
    if (call[].flags & MEMBER_X_UNTESTED) != 0 or not call[].x.dense_host(MEMBER_F32) or not call[].y.dense_host(words):
        return -1
    return _FM_INDEXED if call[].row_index.rows > 0 else _FM_WHOLE


@always_inline
def _view_same(a: MemberMatrix, b: MemberMatrix) -> Bool:
    """Two views name the same words in the same layout."""
    return (a.data == b.data and a.rows == b.rows and a.cols == b.cols and a.stride == b.stride and a.offset == b.offset
        and a.dtype == b.dtype and a.home == b.home)


def _members_alike(a: _CallPtr, b: _CallPtr) -> Bool:
    """Two members' calls name the same rows and targets by the same words, taken alike (one fold's candidates). Two
    dozen compares."""
    return (_view_same(a[].x, b[].x) and _view_same(a[].y, b[].y) and _view_same(a[].row_index, b[].row_index)
        and a[].scope == b[].scope and a[].classes == b[].classes and (a[].pin != 0) == (b[].pin != 0)
        and (a[].y_pin != 0) == (b[].y_pin != 0))


@no_inline
def _forest_members_request(key: EntryRef, mut fm: ForestMembers) raises -> Int:
    """XF_FIT_MEMBERS of the image. Out of line, so that `fm` is real memory across the call: the image writes its
    statuses, handles, `waits` and `queued` through the address."""
    return xf_fit_members(key, Int(MutPointer(to=fm)))


def _member_request(slot: _SlotPtr, call: _CallPtr, key: EntryRef, rows: _GroupRows, mut grown: _Grown) raises -> ForestFitArgs:
    """One member's request, by the statements of `_fit` for a fit of `_members_shape`'s form over its group's rows, its
    state made unfitted as there."""
    _release_snapshot(slot)
    slot[].fitted = False
    slot[].imp = List[Float32]()
    _clear_oob(slot)
    var asks_loop = (call[].flags & FM_FLAG_FIT_LOOP) != 0
    var fit = ForestFit(slot[].classifier, rowmajor_ok=True,
                        importance=Int(grown.imp.unsafe_ptr()) if slot[].importances else 0,
                        loop=Int(grown.loop.unsafe_ptr()) if asks_loop else 0)
    var request = forest_request(_config_of(slot), key, grown.rows, grown.cols, grown.classes, rows.x, rows.y, fit, False)
    if rows.store_id >= 0:
        request.session = rows.store_id
    request.y_codes = slot[].et and slot[].classifier
    return request^


def _member_grown(slot: _SlotPtr, key: EntryRef, handle: Int, mut grown: _Grown, estimator: String) raises:
    """One member's export into its state, by the statements of `_fit` after its launch for a fit of `_members_shape`'s
    form."""
    _ = _store_export(slot, key, handle, grown.cols, grown.classes)
    slot[].mo = MultiOutputShape()
    slot[].tree_i64 = List[List[Int64]]()
    slot[].tree_f64 = List[List[Float64]]()
    slot[].tree_imp = List[Float32]()
    if slot[].importances:
        swap(slot[].imp, grown.imp)
    _fit_closed(slot, key, estimator, grown.rows, grown.loop, False, False, False, False)


#: the most snapshots one request of answers pins on the device (THE TREE RESIDENT BOUND evicts none that is pinned): as many
#: as the calls a large host makes at once of a wave's members one by one
comptime _FM_ANSWERS_MOST = 64


def _answer_served(slot: _SlotPtr, call: _CallPtr, scored: Bool) raises -> Bool:
    """Whether `_answer_members` answers this member: a fitted tree or forest on the resident route of a GPU image, whose fit
    held no NaN; scored, a classifier of one output whose codes the image counts, with no row weights; else a regressor."""
    if (not slot[].fitted or slot[].rte or slot[].mo.multi() or len(slot[].missing) > 0 or slot[].classifier != scored
            or not _slot_dev_rows(slot, call) or call[].column_index.rows > 0 or call[].x.rows < 1
            or (call[].flags & MEMBER_X_NONFINITE) != 0):
        return False
    _ensure_prepared(slot)
    if slot[].route == FOREST_ROUTE_SEQUENTIAL or slot[].route == FOREST_ROUTE_STRICT:
        return False
    if scored:
        return (slot[].labels and call[].weights.rows == 0 and call[].y.dense_host(MEMBER_I32) and call[].y.cols == 1
            and call[].y.rows == call[].x.rows)
    return True


@no_inline
def _forest_answers_request(key: EntryRef, mut fa: ForestAnswers) raises -> Int:
    """XF_ANSWER_MEMBERS of the image. Out of line, so that `fa` is real memory across the call."""
    return xf_answer_members(key, Int(MutPointer(to=fa)))


def _answer_members[name: StaticString](carrier: _CallPtr, estimator: String, scored: Bool) raises:
    """MEMBER_OP_SCORE of several classifiers, or MEMBER_OP_PREDICT of several regressors (core/abi/abi_members.mojo THE
    SCORES, THE PREDICTIONS; lane w1448): the members that read the same rows answer by ONE request of the image
    (XF_ANSWER_MEMBERS, ensemble/forest_inference_model.mojo `resident_answers`: the rows there once, each model's own
    launches, one wait), each answer's words its lone one's. ALONE: a member `_answer_served` leaves out or of another image
    than the first, a group of one, and every member whose rows, output or whole group was refused (its lone call says it, or
    walks a NaN by the missing sides)."""
    var request = member_members_of(carrier)
    var count = request[].count
    var group_of = List[Int](length=count, fill=-1)
    var leads = List[Int]()
    var sizes = List[Int]()
    var et = False
    for i in range(count):  # driver-loop: over the members (which the request answers, and whose rows they share)
        var call = member_members_call(request, i)
        try:
            var slot = _SlotPtr(unsafe_from_address=_ForestStore[name].lookup(call[].state))
            if not _answer_served(slot, call, scored) or (len(leads) > 0 and slot[].et != et):
                continue
            et = slot[].et
        except:
            continue  # (its lone call's words)
        var group = -1
        for k in range(len(leads)):  # driver-loop: over the groups so far (a wave's sides)
            if _members_alike(member_members_call(request, leads[k]), call) and sizes[k] < _FM_ANSWERS_MOST:
                group = k
                break
        if group < 0:
            leads.append(i)
            sizes.append(0)
            group = len(leads) - 1
        group_of[i] = group
        sizes[group] += 1
    for g in range(len(leads)):  # driver-loop: over the groups (one request of the image each)
        if sizes[g] < 2:
            continue
        try:
            _answer_group[name](request, leads[g], g, group_of, estimator, scored)
        except:
            pass  # (MEMBERS_ALONE: each lone call refuses in its own words, or has the device to itself)


def _answer_group[name: StaticString](request: MembersAt, first: Int, group: Int, group_of: List[Int], estimator: String,
                                      scored: Bool) raises:
    """One group of `_answer_members`: its rows by `_query_rows` of its first member's call, its snapshots pinned (`_hold`)."""
    var lead = member_members_call(request, first)
    var slot = _SlotPtr(unsafe_from_address=_ForestStore[name].lookup(lead[].state))
    var q = _query_rows(slot, lead, estimator)
    var rows = q.x.rows
    var truth = lead[].y.data if scored else 0
    var y_rows = List[Int32]()
    if scored and lead[].row_index.rows > 0:
        y_rows = List[Int32](length=max(rows, 1), fill=0)
        _take_rows_i32(lead[].y.data, q.index, rows, Int(y_rows.unsafe_ptr()))
        truth = Int(y_rows.unsafe_ptr())
    var fa = ForestAnswers(q.store_id, q.index, q.x.data, rows, q.x.cols, truth)
    var members = List[Int]()
    var held = List[Int]()  # the members whose snapshot is pinned here
    try:
        for i in range(first, len(group_of)):  # driver-loop: over the members (this group's snapshots and answers)
            if group_of[i] != group:
                continue
            var call = member_members_call(request, i)
            var one = _SlotPtr(unsafe_from_address=_ForestStore[name].lookup(call[].state))
            _width(one, q.x, estimator)
            var into = 0
            if not scored:
                var view = call[].dst
                var there = member_is_handoff(view)
                if (view.rows != rows or view.cols != one[].outputs or view.dtype != MEMBER_F32 or view.stride != view.cols
                        or view.offset != 0 or not (there or view.dense_host(MEMBER_F32))):
                    continue  # (MEMBERS_ALONE: its lone call says what is wrong)
                into = member_x_word(view) if there else view.data
            if _hold(one):
                held.append(i)
            fa.model(one[].snapshot, one[].outputs, into)
            members.append(i)
        if len(members) > 1 and _forest_answers_request(slot[].key, fa) == 0:
            for m in range(len(members)):  # driver-loop: over the request's models (their answers)
                if fa.status[m] != FOREST_MEMBER_FITTED:
                    continue
                if scored:
                    member_members_call(request, members[m])[].value = Float64(fa.hits[m]) / Float64(rows)
                member_members_answer(request, members[m], MEMBERS_FITTED)
            request[].waits += fa.waits
            request[].queued = max(request[].queued, fa.queued)
    finally:
        for i in range(len(held)):  # driver-loop: over the pinned snapshots
            try:
                _let_go(_SlotPtr(unsafe_from_address=_ForestStore[name].lookup(
                    member_members_call(request, held[i])[].state)))
            except:
                pass  # (a state that is gone has no snapshot to let go)
    _ = len(fa.status)  # the request's words and rows, read through their addresses above
    _ = len(y_rows)
    _ = len(q.x_fold)
    _ = len(q.wide)


def _fit_members[name: StaticString](carrier: _CallPtr, estimator: String) raises:
    """MEMBER_FIT_MEMBERS (core/abi/abi_members.mojo): the fits of several tree or forest members by ONE request of the
    image (XF_FIT_MEMBERS, ensemble/forest_members.mojo: a fold's rows and tables made once, every member's trees in
    flight served by one wait a cycle; extratrees/forest_members.mojo: the members' trees more trees of the same
    launches), each member's words its lone fit's.

    WHICH MEMBERS: `_members_shape`, of the first such member's kind and layout (a search over `splitter` holds two
    images' trees). Every other is left MEMBERS_ALONE, untouched.
    THE FOLD GROUPS: `_members_alike`. A group's rows are taken ONCE (`_GroupRows.open`), by `_fit`'s own statements.
    WHAT A MEMBER IS ANSWERED: FITTED, its state as `_fit` leaves it; ALONE, where its group's rows or its request refused,
    or the image did not serve it or said so of it; FAILED where its export is refused.
    THE ROOM: the image's queues hold the rows on the device; here a group holds its index, or host rows.
    Never refuses the whole request."""
    var request = member_members_of(carrier)
    var count = request[].count
    var group_of = List[Int](length=count, fill=-1)
    var shapes = List[Int](length=count, fill=-1)
    var leads = List[Int]()  # per group: its first member
    var classifier = False
    var et = False
    var key = entry_ref_gil_free(carrier[].route.entry)
    for i in range(count):  # driver-loop: over the members (which the request fits, and whose rows they share)
        var call = member_members_call(request, i)
        try:
            var slot = _SlotPtr(unsafe_from_address=_ForestStore[name].lookup(call[].state))
            var shape = _members_shape(slot, call)
            if shape < 0 or (len(leads) > 0 and (slot[].classifier != classifier or slot[].et != et)):
                continue
            if len(leads) == 0:
                key = entry_ref_gil_free(_route_entry(slot, call))
            classifier = slot[].classifier
            et = slot[].et
            shapes[i] = shape
        except:
            continue  # (its lone fit's words)
        var group = -1
        for k in range(len(leads)):  # driver-loop: over the groups so far (a set's folds)
            if _members_alike(member_members_call(request, leads[k]), call):
                group = k
                break
        if group < 0:
            leads.append(i)
            group = len(leads) - 1
        group_of[i] = group
    var groups = len(leads)
    if groups == 0:
        return
    var rows = List[_GroupRows](capacity=groups)
    var grown = List[_Grown](capacity=count)
    var fm = ForestMembers(classifier)
    for g in range(groups):  # driver-loop: over the fold groups (their rows, once each; then their members)
        var lead = member_members_call(request, leads[g])
        var taken = _GroupRows(lead)
        try:
            var slot = _SlotPtr(unsafe_from_address=_ForestStore[name].lookup(lead[].state))
            taken.open(slot, lead, shapes[leads[g]], estimator)
        except:
            pass  # (MEMBERS_ALONE: the group's members' lone fits say what is refused)
        var begun = False
        if taken.ready:
            for i in range(leads[g], count):  # driver-loop: over the members (this group's, in the caller's order)
                if group_of[i] != g:
                    continue
                var call = member_members_call(request, i)
                try:
                    var slot = _SlotPtr(unsafe_from_address=_ForestStore[name].lookup(call[].state))
                    _twin_drop[name](slot)
                    var one = _Grown(i, taken.n, call[].x.cols, call[].classes if classifier else 0, slot[].importances)
                    var args = _member_request(slot, call, key, taken, one)
                    if not begun:
                        fm.fold(taken.store_id >= 0)
                        begun = True
                    fm.member(args^)
                    grown.append(one^)
                except:
                    pass  # (MEMBERS_ALONE: its lone fit raises its own words)
        rows.append(taken^)
    if len(grown) > 0:
        try:
            _ = _forest_members_request(key, fm)
        except:
            pass  # (the members it had answered hold their handles; every other is its lone fit's)
    for r in range(len(grown)):  # driver-loop: over the request's members (their fitted states)
        if fm.status[r] != FOREST_MEMBER_FITTED:
            continue  # MEMBERS_ALONE: its lone fit
        var i = grown[r].member
        try:
            var slot = _SlotPtr(unsafe_from_address=_ForestStore[name].lookup(member_members_call(request, i)[].state))
            _member_grown(slot, key, fm.handles[r], grown[r], estimator)
            member_members_answer(request, i, MEMBERS_FITTED)
        except error:
            member_members_refuse(request, i, String(error))
    for g in range(groups):  # driver-loop: over the fold groups (their first members' calls put back)
        rows[g].close(member_members_call(request, leads[g]))
    request[].waits += fm.waits
    request[].queued = max(request[].queued, fm.queued)
    # read and written through their addresses by the request above
    _ = len(rows)
    _ = len(grown)
    _ = len(fm.status)
