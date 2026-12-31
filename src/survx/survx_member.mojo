# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SURVX FAMILY AS A MEMBER (family 45 SURVX; lane N-SURV, pass 3 wave 1, 2026-12-06; docs/plans/
C_LIBRARY_PASS3_SPEC.md 5.1, 7.1 row N-SURV): competing risks, parametric survival and the random survival forest
through the member ABI (core/member_abi.mojo).

Kinds: 0 AalenJohansenFitter, 1 FineGrayFitter, 2 CauseSpecificCoxFitter, 3 WeibullAFTFitter, 4 ExponentialAFTFitter,
5 LogNormalAFTFitter, 6 LogLogisticAFTFitter (the AFT model is kind - 3: survx/aft.mojo AFT_*), 7 RandomSurvivalForest.

ONE BODY. Every fit and read is the Python doors' RUN, unchanged (bindings/survx_aj_door.mojo, survx_cr_door.mojo,
survx_aft_door.mojo, survx_rsf_door.mojo): on the host column the host bodies (survx/aj.mojo `aj_fit`,
survx/finegray.mojo `fg_expand`, survx/aft.mojo `aft_fit`, survx/reads.mojo `survx_reads_host`, the random survival
forest's host table survx/rsf_host_native.mojo); on a GPU column the same requests through the route's entries: `entry`
the survx GPU image's typed table (survx/native_entry.mojo `survx_native_v1`: the AJ, Fine-Gray rows and AFT fit
requests and every read), `second` the survival GPU image's (the Cox steps of the Fine-Gray and cause-specific fits,
survival/survival_member.mojo `surv_run_words`), `third` the forest's table (host or device image), `fourth` (GPU
only) the forest's resident-model release (survx/rsf_release_entry.mojo). The Cox fits are the survival member's one
Cox body (`surv_cox_admit_data`, `surv_cox_fit`, `surv_penalties`), as the doors call the Cox door. The doors' UNPACK
decisions are made here on typed words, in their order and words; the Python doors switch to these bodies in the
Python pass. Same requests on the same words: the same bits as the Python path on the same column.

THE INPUTS (core/schema/survx.json): kinds 0-6 read X and y AS GIVEN (their capabilities carry survival/
surv_member_words.mojo SURV_AS_GIVEN, the one mechanism core/member_abi.mojo MEMBER_X_AS_GIVEN | MEMBER_Y_AS_GIVEN)
and read them here as dense row-major float64 (`surv_cast_f64`: a float64 row-major view read in place, any other
numeric view widened once), so the event times and their ties are the caller's float64 values, as the doors'
`admit_family_f64`; the forest takes the door's float32 rows (no AS GIVEN bit: its door's `_opt_admit(..., "<f4")`).
y is the durations (n x 1), or the forest's (event, time) pairs (n x 2: scikit-survival's structured array has no C
form); every other array is a method keyword in the call's option words (survival/surv_member_words.mojo
SURV_FORM_*), a TEXT value's bytes for label / ci_labels.

NEW WORDS: AJ [0] kind, [1] alpha, [2] jitter_level, [3] calculate_variance. FineGray / CauseSpecificCox [0] kind,
[1] alpha, [2] ties, [3] l1_ratio, [4] penalizer (a number), [5] penalizer's form, [6] its array count; then the
penalizer array. AFT [0] kind, [1] alpha, [2] penalizer, [3] l1_ratio, [4] fit_intercept, [5] model_ancillary. Forest
[0] kind 7, [1] n_estimators, [2] max_depth form (0 None, 1 int), [3] max_depth, [4] min_samples_split, [5]
min_samples_leaf, [6] max_features form (0 None, 1 'sqrt', 2 'log2', 3 an int, 4 a float), [7] its value, [8]
bootstrap, [9] max_samples form (0 None, 1 int, 2 float), [10] its value, [11] random_state form, [12] random_state,
[13] n_bins, [14] max_leaf_nodes form, [15] max_leaf_nodes, [16] min_impurity_decrease, [17] oob_score (task T17).

THE OPTION WORDS (the pack words of core/schema/survx.json):
  AJ fit: [0] event_observed count, [1] timeline form, [2] count, [3] entry form, [4] count, [5] weights form, [6]
    count, [7] alpha form, [8] alpha, [9] event_of_interest form, [10] its value, [11] label given, [12] its byte
    count, [13] ci_labels given, [14] its byte count, [15] event_observed form (the highest word: the first array
    param writes it before any array is appended); arrays: event_observed, timeline, entry, label, ci_labels, weights.
  FineGray fit: [0] event_observed count, [1] weights form, [2] count, [3] event_of_interest form, [4] its value,
    [5..9] fit_options, [10] robust, [11] event_observed form. predict_cumulative_incidence: [0] times count, [1]
    times value, [2] times form.
  CauseSpecificCox fit: [0] event_observed count, [1] weights form, [2] count, [3] entry form, [4] count, [5..9]
    fit_options, [10] robust, [11] event_observed form. predict_cumulative_incidence: [0] times count, [1] times
    value, [2] event_of_interest form, [3] its value, [4] times form.
  AFT fit: [0] event_observed count, [1] weights form, [2] count, [3..6] fit_options, [7] initial_point form, [8] its
    count, [9] ancillary=True, [10] ancillary form, [11] its count, [12] its columns, [13] event_observed form. The
    curves: [0] times count, [1] times value, [2] ancillary form, [3] its count, [4] its columns, [5] times form; the
    other reads: [0] predict_percentile's p, [1] ancillary count, [2] its columns, [3] its form.
  AJ predict: [0] interpolate.
  Forest predict_cumulative_hazard_function / predict_survival_function: [0] return_array.

METHODS (each non-fit method keeps its output in a RESULT; op PREDICT with the query in `call.block`): AJ
predict (no query), cumulative_density_at_times 1; FineGray predict_cumulative_incidence 1; CauseSpecificCox predict_cumulative_incidence
1 (every cause: one matrix of n_causes x n_times rows, cause k's block the rows k * n_times ..); AFT
predict_survival_function 1, predict_cumulative_hazard 2, predict_percentile 3, predict_median 4,
predict_expectation 5; forest predict (no query, risk), predict_cumulative_hazard_function 1,
predict_survival_function 2 (float32, n_samples x n_unique_times).

FITTED BLOCKS: kinds 0-6 as the survival member's (survival/survival_member.mojo SurvFitBlocks: SCALARS float64
words, FAMILY + i float64 arrays or TEXT blocks, FAMILY + SURV_RESULT_BLOCK + j the last call's RESULT, named reads
only). CauseSpecificCoxFitter keeps every cause's whole Cox model (`fitters_`, Python's dict of fitted models): cause
c's block j at FAMILY + SURVX_CS_CAUSE_BASE + c * SURVX_CS_CAUSE_STEP + j, j 0 its spec words (the CoxPHFitter
kind, then its NEW words, whose first is the kind again), 1 its scalars, 2 + i its Cox block i (survival_member.mojo
SURV_COX_B_*, SURV_COX_OWN_BLOCKS of them); the forest: SCALARS [n_features_in_, slots, n_trees, nodes],
FAMILY + 0 unique_times_ (float32), + 1 offsets (int32), + 2 colid (int32), + 3 quesval (float32), + 4 left (int32),
+ 5 curves (float32), FAMILY + SURV_RESULT_BLOCK the last read (float32);
with oob_score=True (task T17) also FAMILY + 6 oob_prediction_ (float64, n) and FAMILY + 7 oob_score_ (float64, one
word), absent otherwise (a read is refused in scikit-learn's AttributeError words); FAMILY + 8 the nodes' missing sides
(uint8, 1: a NaN goes to the left child), kept by a fit whose X held a NaN and absent otherwise; FAMILY + 9 the nodes'
training rows (int32), kept by every other fit: the child with more of them is where a NaN at a prediction goes.

LIFETIME: the state owns every fitted word; the forest's resident device copy (GPU column) is made at its first
predict and released at its refit, import or free (the Python door's capsule rule). THE GIL: MEMBER_GIL_FREE (lane
lock-device, 2026-12-09; was MEMBER_GIL_DOOR): the store has its lock, the forest's resident store
(ensemble/rsf_device.mojo `_RSF_RESIDENT`) its lock word (a predict reads the entry's device addresses under it; a
handle is one state's), the entries are API tables published once. So its C calls take no process lock. The
store is one process slot by name. SERIAL BY NATURE here: admission, p-sized statistics, the cause loop of the
cause-specific fit (a handful of causes, each fit parallel inside); every n-sized step is the requests' RUN.
"""
from std.memory import ArcPointer, unsafe_memcpy, bitcast
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_U8, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW,
    MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT,
    MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_GIL_FREE, MEMBER_BLOCK_SCALARS,
    MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE, MEMBER_FAMILY_QUERY,
    member_call_from_spans, member_unsupported, member_outputs_in_result, MEMBER_DEVICE_X_PREDICT,
    MEMBER_DEVICE_X_FIT,
)
from core.member_abi import MEMBER_DEVICE_X_QUERY  # lane w1132c
from core.member_device_io import MemberHanded, member_handoff_finite, member_handoff_route, member_word_view
from core.member_abi import MEMBER_DEVICE_Y_FIT
from core.member_abi import MEMBER_HOME_HANDOFF
from core.member_device_io import member_handoff_below, member_handoff_new, member_handoff_read, member_x_word
from core.member_predict_dst import MemberLeft
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from core.entry_table import EntryRef, entry_ref_call
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from survival.common import F64P, any_not_positive
from survival.cox_door_run import cox_aic_partial
from survival.surv_member_words import (
    SurvOptions, SurvTail, surv_vec_check, surv_fit_options_refuse, surv_copy, surv_cast_f64, surv_text_tail,
    surv_label_text, SURV_FORM_SCALAR, SURV_AS_GIVEN,
)
from survival.survival_member import (
    SurvFitBlocks, SurvOut, surv_answer_view, SurvCoxInputs, surv_cox_admit_data, surv_cox_fit, surv_cox_fit_options, surv_penalties, surv_matrix, surv_durations,
    SurvCoxRun, surv_cox_fit_causes, surv_cox_pack, surv_events, surv_weights, surv_alpha_check, surv_options, surv_export, surv_import,
    surv_run_words, surv_read_points,
    surv_label_repr, SURV_COX_BLOCKS, SURV_COX_OWN_BLOCKS, SURV_COX_SCALARS, SURV_COX_B_PARAMS, SURV_COX_B_SE,
    SURV_COX_B_MEAN, SURV_COX_B_BASE_TIMES, SURV_COX_B_BASE_HAZARD, SURV_COX_B_BASE_CUMULATIVE, SURV_COX_B_TIMELINE,
    SURV_COX_B_STRATA_TEXT, SURV_COX_S_N, SURV_COX_S_P, SURV_COX_S_CINDEX, SURV_SUMMARY_COLUMNS, SURV_RESULT_BLOCK,
    SURV_RESULTS, SURV_KIND_COX, SURV_COX_WORDS,
)
from survx.common import distinct_causes, indicator_eq
from survx.native_abi import SURVX_OP_DEVICE_RUN
from survx.reads import AJ_INTERPOLATE, AJ_STEP, ReadWords, survx_reads_host, CSH_ALL_CAUSES
from survx.aj import AjFit, aj_fit, aj_table_rows, aj_band_rows, aj_read_back, AJ_TABLE_COLUMNS, AJW_LEN
from survx.finegray import FgRows, fg_expand, FGW_LEN, FGW_OX
from survx.aft import (
    AftFit, aft_fit, aft_read_back, FW_LEN, AFT_SCALARS, AFT_SURVIVAL, AFT_CUMULATIVE_HAZARD,
    AFT_PERCENTILE, AFT_EXPECTATION,
)
from survx.aft_body import AftLayout, aft_layout
from survx.aft_run import (
    aft_who, aft_check_durations, aft_check_rows, aft_check_events, aft_check_options, aft_fit_words, aft_summary,
    aft_aic, aft_bic, aft_log_scale, aft_curve_read, aft_check_quantile, aft_read_width,
    aft_read_words, aft_read_own, aft_location_name, aft_ancillary_name, aft_check_ancillary, aft_check_ancillary_shape,
)
from survx.cr_run import (
    survx_check_count, survx_check_codes, survx_check_cause, survx_cause_code, survx_cause_list, survx_check_subjects,
    survx_check_columns, survx_sorted_times, survx_words_copy, aj_check_jitter, aj_check_count, aj_check_entry,
    aj_fit_plan, aj_fit_columns, aj_fit_words, aj_out_rows, aj_read_words, fg_check_durations, fg_rows_words,
    fg_rows_take, fg_read_words, cs_check_causes, cs_check_entry, cs_check_fitted, csh_which, csh_blocks,
    csh_read_words,
)
from survx.rsf_run import (
    RSF_WHO, RSF_MAX_WORD, RSF_FEATURES_ALL, RSF_FEATURES_SQRT, RSF_FEATURES_LOG2, RSF_PREDICT_RISK,
    RSF_PREDICT_CHF, RSF_PREDICT_SURVIVAL, rsf_features_fraction, rsf_features_count, rsf_features_real,
    rsf_check_settings, rsf_check_labels, rsf_samples_count, rsf_samples_real, rsf_fit_plan, rsf_fit_refuse,
    rsf_fit_ints, rsf_fit_floats, rsf_leaf_rows, rsf_warm_refuse, rsf_warm_trees,
    rsf_unique_times, rsf_fit_nodes, rsf_curve_words, rsf_check_return_array,
    rsf_check_features, rsf_outputs, rsf_check_fitted,
)
from survx.rsf_words import (
    RSF_OP_GRID, RSF_OP_FIT, RSF_OP_PREDICT, RSF_OP_RESIDENT, RSF_OP_PREDICT_RESIDENT, RSF_OP_OOB, GI_T, GI_LEN, FI_LEN,
    PW_MISSING, QW_MISSING,
    RUN_RSF_GRID, RGW_N, RGW_Y, RGW_CODES, RGW_TIMES, RGW_INFO, RGW_LEN,  # lane w1179
)
from core.member_device_io import MemberHandoff, member_handoff_columns, member_handoff_home, member_words_view  # lane w1179
from core.member_predict_dst import member_left_keep
from core.member_abi import MEMBER_CAN_NOTICES, MEMBER_BLOCK_NOTICES
from core.member_notices import MEMBER_NOTICE_WORDS, member_notice_add
from core.member_notice_code_warm_start import MEMBER_NOTICE_WARM_NO_TREES  # a leaf: n_estimators unchanged
from ensemble.rsf_body import rsf_leaf_risk
from ensemble.missing_side import (
    MISSING_SIDE_LEFT, MISSING_SIDE_RIGHT, missing_column, missing_side, missing_word, missing_word_bound,
)
from survival.run import MetricRequest, RUN_PAIRS
from survival.metrics import PC_NUMERATOR, PC_DENOMINATOR, PC_WORDS

comptime SURVX_KIND_AJ = 0
comptime SURVX_KIND_FG = 1
comptime SURVX_KIND_CS = 2
comptime SURVX_KIND_AFT_FIRST = 3  # .. 6, the four AFT models
comptime SURVX_KIND_RSF = 7
comptime SURVX_AJ_WORDS = 4
comptime SURVX_COX_WORDS = 7
comptime SURVX_AFT_WORDS = 6
comptime SURVX_RSF_WORDS = 21  # (lane w1289b: [18] min_weight_fraction_leaf, [19] warm_start, [20] low_memory)

#: AalenJohansenFitter's arrays and scalars
comptime SURVX_AJ_B_TIMELINE = 0
comptime SURVX_AJ_B_CIF = 1
comptime SURVX_AJ_B_VARIANCE = 2
comptime SURVX_AJ_B_BAND = 3
comptime SURVX_AJ_B_TABLE = 4
comptime SURVX_AJ_B_LABEL = 5       # TEXT: label_ (fit's label, else 'AJ_estimate')
comptime SURVX_AJ_B_CI_LABELS = 6   # TEXT: ci_labels_ (fit's ci_labels as given; no value: None)
comptime SURVX_AJ_BLOCKS = 7
comptime SURVX_AJ_S_CAUSE = 0
comptime SURVX_AJ_S_ALPHA = 1
comptime SURVX_AJ_S_N = 2
comptime SURVX_AJ_S_NO_VARIANCE = 3
comptime SURVX_AJ_SCALARS = 4

#: FineGrayFitter: the Cox blocks and scalars, then
comptime SURVX_FG_B_CAUSES = SURV_COX_BLOCKS
comptime SURVX_FG_BLOCKS = SURV_COX_BLOCKS + 1
comptime SURVX_FG_S_ROWS = SURV_COX_SCALARS
comptime SURVX_FG_S_CAUSE = SURV_COX_SCALARS + 1
comptime SURVX_FG_S_JUMPS = SURV_COX_SCALARS + 2
comptime SURVX_FG_SCALARS = SURV_COX_SCALARS + 3

#: CauseSpecificCoxFitter's arrays and scalars
comptime SURVX_CS_B_CAUSES = 0
comptime SURVX_CS_B_PARAMS = 1
comptime SURVX_CS_B_SE = 2
comptime SURVX_CS_B_HAZARDS = 3
comptime SURVX_CS_B_MEAN = 4
comptime SURVX_CS_B_BASE_TIMES = 5
comptime SURVX_CS_BLOCKS = 6
comptime SURVX_CS_S_N = 0
comptime SURVX_CS_S_P = 1
comptime SURVX_CS_S_K = 2
comptime SURVX_CS_SCALARS = 3
#: fitters_: cause c's whole Cox model (module note FITTED BLOCKS), above the RESULT blocks (SURV_RESULT_BLOCK ..
#: + SURV_RESULTS, read by name only), so no per-cause block shares a number with a RESULT read
comptime SURVX_CS_CAUSE_BASE = 40
comptime SURVX_CS_CAUSE_STEP = 2 + SURV_COX_OWN_BLOCKS

#: the AFT fitters' arrays and scalars
comptime SURVX_AFT_B_PARAMS = 0
comptime SURVX_AFT_B_SE = 1
comptime SURVX_AFT_B_VARIANCE = 2
comptime SURVX_AFT_B_CI = 3
comptime SURVX_AFT_B_SUMMARY = 4
comptime SURVX_AFT_B_SCORE = 5
comptime SURVX_AFT_B_MEAN = 6
comptime SURVX_AFT_B_STD = 7
comptime SURVX_AFT_B_TIMELINE = 8
comptime SURVX_AFT_B_NAMES = 9      # TEXT: param_names_, lifelines' (parameter, covariate) pairs as 2 P values
comptime SURVX_AFT_BLOCKS = 10
comptime SURVX_AFT_S_LOGLIK = 0
comptime SURVX_AFT_S_AIC = 1
comptime SURVX_AFT_S_BIC = 2
comptime SURVX_AFT_S_ITERATIONS = 3
comptime SURVX_AFT_S_CONVERGED = 4
comptime SURVX_AFT_S_ALPHA = 5
comptime SURVX_AFT_S_N = 6
comptime SURVX_AFT_S_P = 7
comptime SURVX_AFT_S_IC = 8        # fit_intercept, the ancillary covariates' count, and whether they are X's
comptime SURVX_AFT_S_Q = 9
comptime SURVX_AFT_S_FROM_X = 10
comptime SURVX_AFT_SCALARS = 11

#: the forest's blocks (module note)
comptime SURVX_RSF_BLOCKS = 6
comptime SURVX_RSF_SCALARS = 4
#: oob_score=True's two blocks (task T17), after the six: oob_prediction_ and oob_score_
comptime SURVX_RSF_B_OOB = 6
comptime SURVX_RSF_B_OOB_SCORE = 7
comptime SURVX_RSF_OOB_BLOCKS = 2
#: the nodes' missing sides (uint8), of a fit whose X held a NaN alone
comptime SURVX_RSF_B_MISSING = 8
#: the nodes' training rows (int32), of every other fit: what a node's side for a NaN is made from
comptime SURVX_RSF_B_ROWS = 9
#: scikit-survival's `concordance_index_censored` tie tolerance (tied_tol), the one oob_score_ uses
comptime SURVX_RSF_OOB_TIED_TOL = 1.0e-8

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _CAPABILITIES = MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_GIL_FREE
#: RandomSurvivalForest's (and the family's, asked with no state): a warm fit that grows no tree says so
comptime _RSF_CAPABILITIES = _CAPABILITIES | MEMBER_CAN_NOTICES


struct SurvxForest(Copyable, Movable, Defaultable):
    """The forest's fitted arrays (the door's `_offsets` ... `_curves`, `unique_times_`) and its resident handle."""
    var times: List[Float32]
    var offsets: List[Int32]
    var colid: List[Int32]
    var quesval: List[Float32]
    var left: List[Int32]
    var curves: List[Float32]
    var scalars: List[Float64]
    var handle: Int
    var result: List[Float32]
    var result_cols: Int
    # (lane w1132d) the last prediction of rows that lie in a slot, in a slot of float32 words (one or none; `result` is empty)
    var kept: List[ArcPointer[MemberLeft]]
    # task T17: oob_score=True's outputs (empty without it: nothing is kept for a fit that did not ask)
    var oob: List[Float64]
    var oob_score: List[Float64]
    # MISSING VALUES (survx/rsf_body.mojo F8). `missing`: one byte a node, 1 when a NaN goes to its left child, of a fit
    # whose X held a NaN alone; `node_rows`: each node's training rows, of every other fit (one of the two is saved with
    # the model; a file written before the rows were kept holds neither). `marked`: the MISSING model's column words
    # (ensemble/missing_side.mojo), which the walk of rows with a NaN reads: such a fit's, or made once from either
    # (`_rsf_make_words`) at the first prediction whose X holds a NaN
    var missing: List[UInt8]
    var node_rows: List[Int32]
    var marked: List[Int32]

    def __init__(out self):
        self.times = List[Float32]()
        self.offsets = List[Int32]()
        self.colid = List[Int32]()
        self.quesval = List[Float32]()
        self.left = List[Int32]()
        self.curves = List[Float32]()
        self.scalars = List[Float64]()
        self.handle = 0
        self.result = List[Float32]()
        self.result_cols = 0
        self.kept = List[ArcPointer[MemberLeft]]()
        self.oob = List[Float64]()
        self.oob_score = List[Float64]()
        self.missing = List[UInt8]()
        self.node_rows = List[Int32]()
        self.marked = List[Int32]()


struct SurvxSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var fitted: Bool
    var kind: Int
    var params: List[Float64]
    var fit: SurvFitBlocks
    var result: SurvFitBlocks
    var forest: SurvxForest
    #: the forest's last fit's notices (core/member_notices.mojo; MEMBER_BLOCK_NOTICES by name)
    var notices: List[Float64]

    def __init__(out self):
        self.fitted = False
        self.kind = 0
        self.params = List[Float64]()
        self.fit = SurvFitBlocks()
        self.result = SurvFitBlocks()
        self.forest = SurvxForest()
        self.notices = List[Float64]()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as SurvxStore /
# _slot_address / _lookup and the store half of _mint (same lock, same handle words, same refusals; FREE's blocks and
# forest are freed after the unlock). V3: the store became MemberStoreTable[SurvxSlot] (generation / live moved from
# the slot to the store's cell); name and version moved together. V4 (task T17): SurvxForest holds the out-of-bag
# prediction and score (two lists), so the slot's layout changed; name and version moved together. V5: SurvxForest holds
# the missing sides and the MISSING model's words. V6: and the nodes' training rows. V7 (lane w1132c): SurvFitBlocks holds
# a read's answer left in a slot. V8 (lane w1132d): SurvxForest too.
# V9: the slot holds the forest's fit notices.
comptime _STORE = MemberStore[SurvxSlot, "MojolearnSurvxMemberStoreV9", 9, "survx", _CHUNK, _INDEX_SPAN]
comptime _SlotPtr = MutPointer[SurvxSlot, MutUntrackedOrigin]
comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]


def _mint(words: F64P, count: Int) raises -> Int:
    """A new state holding the NEW words (built here, outside the store's lock)."""
    var state = SurvxSlot()
    state.kind = Int(words[unsafe_offset=0])
    state.params = surv_copy(words, count)
    return _STORE.mint(state^)


def _who(kind: Int) -> String:
    if kind == SURVX_KIND_AJ:
        return String("AalenJohansenFitter")
    if kind == SURVX_KIND_FG:
        return String("FineGrayFitter")
    if kind == SURVX_KIND_CS:
        return String("CauseSpecificCoxFitter")
    if kind == SURVX_KIND_RSF:
        return String(RSF_WHO)
    return aft_who(kind - SURVX_KIND_AFT_FIRST)


def _device_run(call: _CallPtr, address: Int, count: Int) raises:
    """One request on the survx GPU image's typed table (operation SURVX_OP_DEVICE_RUN; bindings/survx_run_door.mojo
    `survx_image_run`)."""
    var addresses: List[Int] = [address]
    var ints: List[Int] = [count]
    _ = entry_ref_call(call[].route.entry, SURVX_OP_DEVICE_RUN, addresses, ints, List[Float64]())


def _read_run(call: _CallPtr, words: ReadWords) raises:
    """A read request on the host cores or the survx GPU image (bindings/survx_run_door.mojo `survx_read_run`)."""
    if call[].on_cpu():
        survx_reads_host(words.address(), words.count())
    else:
        _device_run(call, words.address(), words.count())
    _ = words.count()


def _codes(t: SurvTail, n: Int, who: String) raises:
    """The event codes (bindings/survx_aj_door.mojo `survx_codes`): required, finite, whole numbers >= 0."""
    if not t.given():
        raise Error("ValueError: " + who + ": event_observed is required (0 for censored, k > 0 for an event of "
            + "cause k)")
    surv_vec_check(t.ptr(), t.count, who, "event_observed")
    survx_check_codes(t.ptr(), t.count, n, who)


def _cause(form: Int, value: Float64, causes: List[Float64], who: String) raises -> Float64:
    """The cause of interest (bindings/survx_aj_door.mojo `survx_cause`): required, among the codes."""
    if form == 0:
        raise Error("ValueError: " + who + ": event_of_interest is required")
    return survx_check_cause(value, causes, who)


def _times_or(t: SurvTail, fallback: F64P, n_fallback: Int, who: String) raises -> List[Float64]:
    """The caller's times sorted ascending, or the fitted timeline (bindings/survx_cr_door.mojo `_times_or`)."""
    if t.given():
        surv_vec_check(t.ptr(), t.count, who, "times")
        return survx_sorted_times(t.ptr(), t.count, who, "times")
    return survx_words_copy(fallback, n_fallback)


# ---------------------------------------------------------------- Aalen-Johansen


def _aj_fit(slot: _SlotPtr, call: _CallPtr) raises:
    """AalenJohansenFitter.fit: bindings/survx_aj_door.mojo `survx_aj_fit`'s order and words, its RUN on either
    column, its PACK as blocks."""
    var who = String("AalenJohansenFitter")
    aj_check_jitter(slot[].params[2])
    var calc_var = slot[].params[3] != 0.0
    var opts = surv_options(call)
    var tails: List[Int] = [0, 2, 4, 12, 14, 6]
    opts.begin(tails)
    var ev = opts.tail(15, 0, -1)
    var tl = opts.tail(1, 2, -1)
    var en = opts.tail(3, 4, -1)
    var label = opts.tail(11, 12, -1)
    var ci_labels = opts.tail(13, 14, -1)
    var wt = opts.tail(5, 6, -1)
    var n = surv_durations(call[].y, who)
    aj_check_count(n)
    var dur = F64P(unsafe_from_address=call[].y.data)
    _codes(ev, n, who)
    var causes = distinct_causes(ev.ptr(), n)
    var cause = _cause(Int(opts.word(9)), opts.word(10), causes, who)
    if wt.given():
        surv_weights(wt, n, who)
    var ones = List[Float64](length=max(n, 1), fill=1.0)
    var wt_ptr = F64P(unsafe_from_address=Int(ones.unsafe_ptr()))
    if wt.given():
        wt_ptr = wt.ptr()
    var has_entry = en.given()
    if has_entry:
        surv_vec_check(en.ptr(), en.count, who, "entry")
        if call[].y.data < 0:  # (lane w1132c: durations in a slot)
            survx_check_count(en.count, n, who, "entry", "durations")
            if member_handoff_below(call[].route, member_word_view(call[].y.data, n, 1), en.address, True):
                raise Error("ValueError: AalenJohansenFitter: an entry time is after its duration")
        else:
            aj_check_entry(en.ptr(), en.count, dur, n)
    var timeline = List[Float64]()
    var n_timeline = 0
    if tl.given():
        surv_vec_check(tl.ptr(), tl.count, who, "timeline")
        timeline = survx_sorted_times(tl.ptr(), tl.count, who, "timeline")
        n_timeline = tl.count
    var dummy = List[Float64](length=1, fill=0.0)
    var tl_ptr = F64P(unsafe_from_address=Int(dummy.unsafe_ptr()))
    if n_timeline > 0:
        tl_ptr = F64P(unsafe_from_address=Int(timeline.unsafe_ptr()))
    var en_ptr = F64P(unsafe_from_address=Int(dummy.unsafe_ptr()))
    if has_entry:
        en_ptr = en.ptr()
    var alpha = opts.word(8) if opts.flag(7) else slot[].params[1]
    surv_alpha_check(alpha, who)
    var fit = AjFit()
    if call[].on_cpu():
        fit = aj_fit(dur, ev.ptr(), wt_ptr, en_ptr, n, has_entry, cause, tl_ptr, n_timeline, alpha)
    else:
        var plan = aj_fit_plan(n, has_entry, n_timeline)
        var cols = aj_fit_columns(plan)
        var t_word = List[Int](length=1, fill=0)
        var words = aj_fit_words(plan, dur, ev.ptr(), wt_ptr, en_ptr, cause, tl_ptr, alpha, cols,
                                 Int(t_word.unsafe_ptr()))
        _device_run(call, Int(words.unsafe_ptr()), AJW_LEN)
        _ = len(words)
        fit = aj_read_back(cols, t_word[0], aj_out_rows(t_word[0], n_timeline))
    _ = len(ones)
    _ = len(timeline)
    _ = len(dummy)
    var t_count = fit.table.count()
    var m = aj_out_rows(t_count, n_timeline)
    var blocks = SurvFitBlocks(SURVX_AJ_BLOCKS, SURVX_AJ_SCALARS)
    blocks.put(SURVX_AJ_B_TIMELINE, surv_copy(F64P(unsafe_from_address=Int(fit.timeline.unsafe_ptr())), m), 0)
    blocks.put(SURVX_AJ_B_CIF, surv_copy(F64P(unsafe_from_address=Int(fit.cif.unsafe_ptr())), m), 0)
    if calc_var:
        blocks.put(SURVX_AJ_B_VARIANCE, surv_copy(F64P(unsafe_from_address=Int(fit.variance.unsafe_ptr())), m), 0)
        var band = aj_band_rows(fit)
        blocks.put(SURVX_AJ_B_BAND, surv_copy(F64P(unsafe_from_address=Int(band.unsafe_ptr())), 2 * m), 2)
        _ = len(band)
    var table = aj_table_rows(fit)
    blocks.put(SURVX_AJ_B_TABLE, surv_copy(F64P(unsafe_from_address=Int(table.unsafe_ptr())), t_count * AJ_TABLE_COLUMNS),
               AJ_TABLE_COLUMNS)
    _ = len(table)
    blocks.scalars[SURVX_AJ_S_CAUSE] = Float64(survx_cause_code(cause))
    blocks.scalars[SURVX_AJ_S_ALPHA] = alpha
    blocks.scalars[SURVX_AJ_S_N] = Float64(n)
    blocks.scalars[SURVX_AJ_S_NO_VARIANCE] = 0.0 if calc_var else 1.0
    # label_ (fit's label, else 'AJ_estimate') and ci_labels_ (as given): bindings/survx_aj_door.mojo:98-100, :155-156
    blocks.put_text(SURVX_AJ_B_LABEL, surv_label_text(label, SurvTail(0, 0, 0), "AJ_estimate"))
    blocks.put_text(SURVX_AJ_B_CI_LABELS, surv_text_tail(ci_labels)[0].copy())
    _ = fit^
    slot[].fit = blocks^
    slot[].result = SurvFitBlocks()
    slot[].fitted = True


def _aj_at(slot: _SlotPtr, call: _CallPtr) raises:
    """AalenJohansenFitter.predict (no query; option word 0: interpolate) and cumulative_density_at_times
    (bindings/survx_aj_door.mojo `survx_aj_at`): X holds the times, one column (none: an empty result), in predict also a
    slot of the device."""
    var who = String("AalenJohansenFitter")
    if not slot[].fitted:
        raise Error("ValueError: This AalenJohansenFitter instance is not fitted yet. Call 'fit' first.")
    var opts = surv_options(call)
    var kind = AJ_INTERPOLATE if (call[].flags & MEMBER_FAMILY_QUERY) == 0 and opts.flag(0) else AJ_STEP
    var points = surv_read_points(call, who, String("times"))
    var n_x = points[0]
    var xs = points[1]
    var made = SurvOut(call[].route, xs, n_x)
    if n_x > 0:
        ref fit = slot[].fit
        var words = aj_read_words(Int(fit.ptr(SURVX_AJ_B_TIMELINE)), fit.count(SURVX_AJ_B_TIMELINE),
                                  Int(fit.ptr(SURVX_AJ_B_CIF)), xs, n_x, made.address(), kind)
        _read_run(call, words)
        _ = words^
    slot[].result = made.result(n_x, 0)


# ---------------------------------------------------------------- Fine-Gray and cause-specific Cox


def _subjects(call: _CallPtr, who: String) raises -> Tuple[Int, Int]:
    """X of the subjects (bindings/survx_cr_door.mojo `_subjects`): finite, at least one covariate and two subjects."""
    var shape = surv_matrix(call[].x, who)
    survx_check_subjects(shape[0], shape[1], who)
    return shape


def _new_words(slot: _SlotPtr) -> SurvOptions:
    """The state's NEW words, read as option words (survival/survival_member.mojo `surv_new_words`, which takes the
    survival member's slot type; this family's slot holds the same `params`)."""
    return SurvOptions(Int(slot[].params.unsafe_ptr()), len(slot[].params))


def _cox_settings(mut inp: SurvCoxInputs, slot: _SlotPtr, who: String) raises:
    """The Cox door's constructor checks at its place (origin/main bindings/survival_cox_door.mojo: alpha, then
    l1_ratio; ties is the schema's enum), AFTER the subjects' checks, in the words of `who` ('FineGrayFitter', or
    'CauseSpecificCoxFitter (cause k)' as origin/main bindings/survx_cr_door.mojo:337 renamed them). parity-main G14:
    the schema checked them at fit before the data, without the cause. Once per fit."""
    surv_alpha_check(slot[].params[1], who)
    # ties after alpha, as the Cox door (origin/main bindings/survival_cox_door.mojo:146-153) in `who`'s words: the
    # schema's enum packs 0 / 1 today; a spelling it defers (WIRING W11 of lane parity-large-b: an unknown spelling
    # packed as -1) is refused here, after the subjects, with the cause (parity-main G14 leftover). One compare per fit
    var ties = Int(slot[].params[2])
    if ties != 0 and ties != 1:
        raise Error("ValueError: " + who + ": ties must be 'efron' or 'breslow'")
    var l1 = slot[].params[3]
    if not (l1 >= 0.0 and l1 <= 1.0):
        raise Error("ValueError: " + who + ": l1_ratio must be in [0, 1]")
    inp.alpha = slot[].params[1]
    inp.ties = Int(slot[].params[2])
    inp.l1 = l1


def _fg_table(call: _CallPtr, rows: Int, p: Int) raises -> List[MemberLeft]:
    """Room for `rows` Fine-Gray rows on the device (lane w1132c), in the request's order (survx/finegray.mojo FGW_OX ..
    FGW_OSUBJECT): the covariates, start, stop, status and weight as float64 words, the subjects as int32 codes."""
    var table = List[MemberLeft](capacity=6)
    table.append(MemberLeft(member_handoff_new(call[].route, rows, p, MEMBER_F64)))
    for _ in range(4):  # small-loop(the four columns)
        table.append(MemberLeft(member_handoff_new(call[].route, rows, 1, MEMBER_F64)))
    table.append(MemberLeft(member_handoff_new(call[].route, rows, 1, MEMBER_I32)))
    return table^


def _fg_table_admit(mut inp: SurvCoxInputs, table: List[MemberLeft], call: _CallPtr, count: Int, p: Int, n: Int,
                    robust: Bool, opts: SurvOptions) raises:
    """`surv_cox_admit_data` of the first `count` rows of `table`, which the expansion made of admitted subjects: finite
    covariates, a status of 0 or 1, each start before its stop. Their weights alone are the expansion's own numbers,
    tested where they lie; a subject has at least one row, so its number is its cluster's code."""
    inp.n = count
    inp.p = p
    inp.x = member_x_word(table[0].slot.view())
    inp.has_entry = True
    inp.entry = member_x_word(table[1].slot.view())
    inp.t = member_x_word(table[2].slot.view())
    inp.e = member_x_word(table[3].slot.view())
    inp.w = member_x_word(table[4].slot.view())
    var weights = member_word_view(inp.w, count, 1)
    if not member_handoff_finite(call[].route, weights):
        raise Error("ValueError: " + inp.who + ": weights must be finite (NaN or infinity found)")
    if member_handoff_below(call[].route, weights, 0, False):
        raise Error("ValueError: " + inp.who + ": weights must be positive")
    if robust:
        inp.has_cluster = True
        inp.n_clusters = n
        inp.cluster_at = member_x_word(table[5].slot.view())
    inp.beta0 = List[Float64](length=p, fill=0.0)
    surv_cox_fit_options(inp, opts, 5)


def _fg_fit(slot: _SlotPtr, call: _CallPtr) raises:
    """FineGrayFitter.fit (bindings/survx_cr_door.mojo `survx_fg_fit`): the subjects, the rows (survx/finegray.mojo on
    either column), then the Cox fit of the rows (the survival member's Cox body: entry = start, durations = stop,
    events = status, weights = the IPCW weights, the subjects as clusters when `robust`), then the subjects' words."""
    var who = String("FineGrayFitter")
    var ctor = _new_words(slot)
    var ctor_tails: List[Int] = [6]
    ctor.begin(ctor_tails)
    var pen_tail = ctor.tail(5, 6, 4)
    var opts = surv_options(call)
    var tails: List[Int] = [0, 2]
    opts.begin(tails)
    var ev = opts.tail(11, 0, -1)
    var wt = opts.tail(1, 2, -1)
    var shape = _subjects(call, who)
    var n = shape[0]
    var p = shape[1]
    var n_t = surv_durations(call[].y, who)
    var dur = F64P(unsafe_from_address=call[].y.data)
    if call[].y.data < 0:  # (lane w1132c: durations in a slot)
        survx_check_count(n_t, n, who, "durations", "rows")
        if member_handoff_below(call[].route, member_word_view(call[].y.data, n, 1), 0, False):
            raise Error("ValueError: FineGrayFitter: durations must be positive")
    else:
        fg_check_durations(dur, n_t, n)
    _codes(ev, n, who)
    var causes = distinct_causes(ev.ptr(), n)
    var cause = _cause(Int(opts.word(3)), opts.word(4), causes, who)
    if wt.given():
        surv_weights(wt, n, who)
    var robust = opts.flag(10)
    var ones = List[Float64](length=max(n, 1), fill=1.0)
    var wt_ptr = F64P(unsafe_from_address=Int(ones.unsafe_ptr()))
    if wt.given():
        wt_ptr = wt.ptr()
    var x_ptr = F64P(unsafe_from_address=call[].x.data)
    var rows = FgRows()
    # (lane w1132c) THE EXPANDED ROWS STAY ON THE DEVICE: six slots the expansion writes and the Cox fit reads. Before, the
    # table (a subject repeated over the event times) came home and went up again, column by column, once a fit
    var table = List[MemberLeft]()
    if call[].on_cpu():
        rows = fg_expand(dur, ev.ptr(), wt_ptr, x_ptr, n, p, cause)
    else:
        # room for one row per subject first; when the expansion has more rows, a second request with exactly that
        # room (bindings/survx_cr_door.mojo `_fg_rows_on_image`, once per fit)
        var cap = n
        var scalars = List[Float64](length=3, fill=0.0)
        var done = False
        var stays = member_handoff_route(call[].route)
        for _ in range(2):  # driver-loop: the first room, then (only when it was short) the exact room
            rows.allocate(0 if stays else cap, p)
            var words = fg_rows_words(n, p, dur, ev.ptr(), wt_ptr, x_ptr, cause, cap, rows,
                                      Int(scalars.unsafe_ptr()))
            if stays:
                table = _fg_table(call, cap, p)  # (a room that was short is freed here)
                for j in range(len(table)):  # small-loop(the six columns, FGW_OX and on)
                    words[FGW_OX + j] = member_x_word(table[j].slot.view())
            _device_run(call, Int(words.unsafe_ptr()), FGW_LEN)
            _ = len(words)
            var need = fg_rows_take(rows, scalars, cap)
            if need == 0:
                done = True
                break
            cap = need
        if not done:
            raise Error("RuntimeError: FineGrayFitter: the row expansion did not fit its exact room (internal)")
    var r_count = rows.count
    # the Cox fit of the rows: the Cox door's admission and RUN (its words name this estimator)
    var inp = SurvCoxInputs(who)
    _cox_settings(inp, slot, who)
    inp.robust = robust
    var x_rows = MemberMatrix(Int(rows.x.unsafe_ptr()), r_count, p, MEMBER_F64)
    var status = SurvTail(1, Int(rows.status.unsafe_ptr()), r_count)
    var weight = SurvTail(1, Int(rows.weight.unsafe_ptr()), r_count)
    var cluster = SurvTail(1 if robust else 0, Int(rows.subject.unsafe_ptr()), r_count if robust else 0)
    var start = SurvTail(1, Int(rows.start.unsafe_ptr()), r_count)
    var none = SurvTail(0, 0, 0)
    var stop = MemberMatrix(Int(rows.stop.unsafe_ptr()), r_count, 1, MEMBER_F64)
    if len(table) > 0:
        _fg_table_admit(inp, table, call, r_count, p, n, robust, opts)
    else:
        surv_cox_admit_data(inp, x_rows, stop, status, weight, none, cluster, none, none, start, opts, 5, call[].route)
    inp.pen = surv_penalties(Int(ctor.word(5)), ctor.word(4), pen_tail, p, who)
    var fit = surv_cox_fit(inp, call[].on_cpu(), call[].route.second, 0)
    # PACK: what the Cox words do not say about the subjects (the concordance of the expanded rows is not served)
    fit.scalars[SURV_COX_S_CINDEX] = 0.0
    fit.scalars[SURV_COX_S_N] = Float64(n)
    while len(fit.scalars) < SURVX_FG_SCALARS:  # small-loop(three words)
        fit.scalars.append(0.0)
    fit.scalars[SURVX_FG_S_ROWS] = Float64(r_count)
    fit.scalars[SURVX_FG_S_CAUSE] = Float64(survx_cause_code(cause))
    fit.scalars[SURVX_FG_S_JUMPS] = Float64(rows.jumps)
    fit.put(SURVX_FG_B_CAUSES, survx_cause_list(causes), 0)
    _ = len(ones)
    _ = rows^
    _ = len(table)  # (its slots are read by the fit above)
    _ = inp^
    slot[].fit = fit^
    slot[].result = SurvFitBlocks()
    slot[].fitted = True


def _fg_predict(slot: _SlotPtr, call: _CallPtr) raises:
    """FineGrayFitter.predict_cumulative_incidence (bindings/survx_cr_door.mojo `survx_fg_predict`): one row per time
    (ascending), one column per subject."""
    var who = String("FineGrayFitter")
    if not slot[].fitted:
        raise Error("ValueError: This FineGrayFitter instance is not fitted yet. Call 'fit' first.")
    ref fit = slot[].fit
    var p = Int(fit.scalars[SURV_COX_S_P])
    var shape = surv_matrix(call[].x, who)
    survx_check_columns(shape[1], p, who)
    var m = shape[0]
    var opts = surv_options(call)
    var tails: List[Int] = [0]
    opts.begin(tails)
    var tt = opts.tail(2, 0, 1)
    var times = _times_or(tt, fit.ptr(SURV_COX_B_TIMELINE), fit.count(SURV_COX_B_TIMELINE), who)
    var nt = len(times)
    var made = SurvOut(call[].route, call[].x.data, nt * m)
    if nt * m > 0:
        var words = fg_read_words(m, p, nt, fit.count(SURV_COX_B_BASE_TIMES), call[].x.data,
                                  Int(fit.ptr(SURV_COX_B_PARAMS)), Int(fit.ptr(SURV_COX_B_MEAN)),
                                  Int(times.unsafe_ptr()), Int(fit.ptr(SURV_COX_B_BASE_TIMES)),
                                  Int(fit.ptr(SURV_COX_B_BASE_CUMULATIVE)), made.address())
        _read_run(call, words)
        _ = words^
    _ = len(times)
    slot[].result = made.result(nt * m, m)


def _cs_fit(slot: _SlotPtr, call: _CallPtr) raises:
    """CauseSpecificCoxFitter.fit (bindings/survx_cr_door.mojo `survx_cs_fit`): the subjects, one Cox admission, one
    Cox RUN per cause (the causes ascending, the events of the other causes censored); each cause's refusal named
    "CauseSpecificCoxFitter (cause k)" as the door names it."""
    var who = String("CauseSpecificCoxFitter")
    var ctor = _new_words(slot)
    var ctor_tails: List[Int] = [6]
    ctor.begin(ctor_tails)
    var pen_tail = ctor.tail(5, 6, 4)
    var opts = surv_options(call)
    var tails: List[Int] = [0, 2, 4]
    opts.begin(tails)
    var ev = opts.tail(11, 0, -1)
    var wt = opts.tail(1, 2, -1)
    var en = opts.tail(3, 4, -1)
    var shape = _subjects(call, who)
    var n = shape[0]
    var p = shape[1]
    var n_t = surv_durations(call[].y, who)
    var dur = F64P(unsafe_from_address=call[].y.data)
    survx_check_count(n_t, n, who, "durations", "rows")
    _codes(ev, n, who)
    var causes = distinct_causes(ev.ptr(), n)
    cs_check_causes(len(causes))
    if en.given():
        surv_vec_check(en.ptr(), en.count, who, "entry")
        if call[].y.data < 0:  # (lane w1132c: durations in a slot)
            survx_check_count(en.count, n, who, "entry", "rows")
            if member_handoff_below(call[].route, member_word_view(call[].y.data, n, 1), en.address, False):
                raise Error("ValueError: CauseSpecificCoxFitter: every entry time must be before its duration")
        else:
            cs_check_entry(en.ptr(), en.count, dur, n)
    var robust = opts.flag(10)
    var k_count = len(causes)
    var first = who + " (cause " + String(survx_cause_code(causes[0])) + ")"
    var inp = SurvCoxInputs(first)
    _cox_settings(inp, slot, first)
    inp.robust = robust
    var none = SurvTail(0, 0, 0)
    surv_cox_admit_data(inp, call[].x, call[].y, none, wt, none, none, none, none, en, opts, 5, call[].route)
    inp.pen = surv_penalties(Int(ctor.word(5)), ctor.word(4), pen_tail, p, first)
    var params = List[Float64](length=k_count * p, fill=0.0)
    var errors = List[Float64](length=k_count * p, fill=0.0)
    var hazards = List[Float64]()
    var mean = List[Float64]()
    var base_times = List[Float64]()
    var u_count = 0
    var models = List[SurvFitBlocks]()
    # lane design-choices (decision 2; care-survival design choice 1): the causes' fits as ONE request of one table
    # (survival/survival_member.mojo `surv_cox_fit_causes`): on a GPU column x, the durations, the weights and the
    # entry times go up once, only each cause's event flags per cause. Was one `surv_cox_fit` per cause, each uploading
    # the whole table. The refusals keep their words: the refused cause is named, and the causes before it are checked
    # first, as the loop did
    var flags = List[List[Float64]]()
    var flag_addresses = List[Int]()
    for c in range(k_count):  # small-loop(the causes: a handful; each flag list is one parallel pass)
        flags.append(indicator_eq(ev.ptr(), n, causes[c]))
        flag_addresses.append(Int(flags[c].unsafe_ptr()))
    var runs = List[SurvCoxRun]()
    try:
        surv_cox_fit_causes(inp, call[].on_cpu(), call[].route.second, flag_addresses, runs)
    except error:
        if call[].x.data < 0 and "X must be finite" in String(error):
            # (lane w1132c) rows in a slot, whose first fit's means are not finite: no cause's own refusal
            raise Error(String(error).replace("CoxPHFitter", who))
        for c in range(len(runs)):  # small-loop(the causes that ran before the refused one)
            if runs[c].failed():
                raise Error(String(error).replace("CoxPHFitter", who + " (cause " + String(survx_cause_code(causes[c]))
                    + ")"))
            var before = surv_cox_pack(inp, runs[c])
            cs_check_fitted(before.ptr(SURV_COX_B_PARAMS), before.ptr(SURV_COX_B_SE), p, who)
            _ = before^
        raise error^
    _ = len(flags)  # read in place by the request above
    for c in range(k_count):  # driver-loop: over the causes (a handful): each cause's PACK and blocks
        var fit = surv_cox_pack(inp, runs[c])
        cs_check_fitted(fit.ptr(SURV_COX_B_PARAMS), fit.ptr(SURV_COX_B_SE), p, who)
        for j in range(p):  # small-loop(p: the cause's coefficients)
            params[c * p + j] = fit.ptr(SURV_COX_B_PARAMS)[unsafe_offset=j]
            errors[c * p + j] = fit.ptr(SURV_COX_B_SE)[unsafe_offset=j]
        var u = fit.count(SURV_COX_B_BASE_TIMES)
        if c == 0:
            u_count = u
            hazards = List[Float64](length=max(k_count * u, 1), fill=0.0)
            mean = fit.blocks[SURV_COX_B_MEAN].copy()
            base_times = fit.blocks[SURV_COX_B_BASE_TIMES].copy()
        elif u != u_count:
            raise Error("ValueError: CauseSpecificCoxFitter: the fitted models do not share one baseline grid")
        if u > 0:
            unsafe_memcpy(dest=hazards.unsafe_ptr().unsafe_offset(c * u_count), src=fit.ptr(SURV_COX_B_BASE_HAZARD), count=u)
        models.append(fit^)  # the cause's whole model (fitters_), moved: no copy
    var blocks = SurvFitBlocks(SURVX_CS_BLOCKS, SURVX_CS_SCALARS)
    _cs_keep_models(blocks, models, slot[].params)
    blocks.put(SURVX_CS_B_CAUSES, survx_cause_list(causes), 0)
    blocks.put(SURVX_CS_B_PARAMS, params^, p)
    blocks.put(SURVX_CS_B_SE, errors^, p)
    blocks.put(SURVX_CS_B_HAZARDS, hazards^, u_count)
    blocks.put(SURVX_CS_B_MEAN, mean^, 0)
    blocks.put(SURVX_CS_B_BASE_TIMES, base_times^, 0)
    blocks.scalars[SURVX_CS_S_N] = Float64(n)
    blocks.scalars[SURVX_CS_S_P] = Float64(p)
    blocks.scalars[SURVX_CS_S_K] = Float64(k_count)
    _ = inp^
    slot[].fit = blocks^
    slot[].result = SurvFitBlocks()
    slot[].fitted = True


def _cs_keep_models(mut blocks: SurvFitBlocks, mut models: List[SurvFitBlocks], params: List[Float64]):
    """fitters_ (module note FITTED BLOCKS; bindings/survx_cr_door.mojo:328-345: one fitted Cox model per cause, with
    the CauseSpecificCoxFitter's own penalizer, l1_ratio, ties and alpha): cause c's spec words, its scalars and its
    Cox blocks, MOVED in (each array swapped out of the cause's fit, never copied). Once per fit."""
    # the spec words (core/member_host_door.mojo `member_host_attribute_state`, which drops word 0 only): word 0 the new
    # state's member KIND, then its WHOLE NEW words, whose own word 0 is the kind again. (lane w724: the kind went in
    # once, so the new state's words began at alpha, 0.05 read as kind 0, and a KaplanMeierFitter was made)
    var spec = List[Float64](length=1 + SURV_COX_WORDS, fill=0.0)
    spec[0] = Float64(SURV_KIND_COX)
    spec[1] = Float64(SURV_KIND_COX)
    for w in range(1, SURVX_COX_WORDS):  # small-loop(alpha, ties, l1_ratio, penalizer, its form and count: words 1-6)
        spec[1 + w] = params[w]  # the same NEW words 1-6 in both; CoxPHFitter's [7] strata given 0, [8] count 0
    for w in range(SURVX_COX_WORDS, len(params)):  # small-loop(the penalizer array: one value per covariate)
        spec.append(params[w])
    for c in range(len(models)):  # driver-loop: over the causes (a handful)
        var base = SURVX_CS_CAUSE_BASE + c * SURVX_CS_CAUSE_STEP
        blocks.put(base, spec.copy(), 0)
        var scalars = List[Float64]()
        swap(scalars, models[c].scalars)
        blocks.put(base + 1, scalars^, 0)
        for i in range(SURV_COX_BLOCKS):  # small-loop(the Cox model's blocks: fifteen)
            var words = List[Float64]()
            swap(words, models[c].blocks[i])
            blocks.put(base + 2 + i, words^, models[c].cols[i])
        # CoxPHFitter's own blocks past the shared ones: none (FAMILY + 15) and no TEXT strata (FAMILY + 16)
        blocks.put(base + 2 + SURV_COX_BLOCKS, List[Float64](), 0)
        blocks.put_text(base + 2 + SURV_COX_B_STRATA_TEXT, List[UInt8]())


def _cs_predict(slot: _SlotPtr, call: _CallPtr) raises:
    """CauseSpecificCoxFitter.predict_cumulative_incidence (bindings/survx_cr_door.mojo `survx_cs_predict`)."""
    var who = String("CauseSpecificCoxFitter")
    if not slot[].fitted:
        raise Error("ValueError: This CauseSpecificCoxFitter instance is not fitted yet. Call 'fit' first.")
    ref fit = slot[].fit
    var k_count = Int(fit.scalars[SURVX_CS_S_K])
    var p = Int(fit.scalars[SURVX_CS_S_P])
    var causes = survx_words_copy(fit.ptr(SURVX_CS_B_CAUSES), k_count)
    var opts = surv_options(call)
    var tails: List[Int] = [0]
    opts.begin(tails)
    var tt = opts.tail(4, 0, 1)
    var which: Int = CSH_ALL_CAUSES
    if Int(opts.word(2)) != 0:
        which = csh_which(causes, survx_check_cause(opts.word(3), causes, who))
    var shape = surv_matrix(call[].x, who)
    survx_check_columns(shape[1], p, who)
    var m = shape[0]
    var u_count = fit.count(SURVX_CS_B_BASE_TIMES)
    var times = _times_or(tt, fit.ptr(SURVX_CS_B_BASE_TIMES), u_count, who)
    var nt = len(times)
    var blocks = csh_blocks(k_count, which)
    var made = SurvOut(call[].route, call[].x.data, blocks * nt * m)
    if blocks * nt * m > 0:
        var words = csh_read_words(m, p, nt, k_count, which, u_count, call[].x.data, Int(fit.ptr(SURVX_CS_B_MEAN)),
                                   Int(fit.ptr(SURVX_CS_B_PARAMS)), Int(fit.ptr(SURVX_CS_B_BASE_TIMES)),
                                   Int(fit.ptr(SURVX_CS_B_HAZARDS)), Int(times.unsafe_ptr()),
                                   made.address())
        _read_run(call, words)
        _ = words^
    _ = len(times)
    slot[].result = made.result(blocks * nt * m, m)


# ---------------------------------------------------------------- the AFT models


def _text_append(mut dst: List[UInt8], value: String):
    """One NUL-ended TEXT value appended (its UTF-8 bytes, then a NUL)."""
    var raw = value.as_bytes()
    for k in range(len(raw)):  # small-loop(the bytes of one name)
        dst.append(raw[k])
    dst.append(UInt8(0))


def _aft_names(model: Int, lay: AftLayout) -> List[UInt8]:
    """param_names_ as TEXT (bindings/survx_aft_door.mojo:198-206): lifelines' (parameter, covariate) pairs, each
    pair two values, in the parameters' order (survx/aft_body.mojo `AftLayout`): (location, 'x0') .., (location,
    'Intercept'), then (ancillary, 'x0') .. of its own covariates and (ancillary, 'Intercept'). Once per fit."""
    var dst = List[UInt8]()
    for part in range(2):  # small-loop(the location, then the ancillary parameter)
        var name = aft_location_name(model) if part == 0 else aft_ancillary_name(model)
        for j in range(lay.p if part == 0 else lay.q):  # small-loop(covariate names, once per fit)
            _text_append(dst, name)
            _text_append(dst, "x" + String(j))
        if (lay.ic if part == 0 else lay.sc) == 1:
            _text_append(dst, name)
            _text_append(dst, "Intercept")
    return dst^


def _aft_fit(slot: _SlotPtr, call: _CallPtr) raises:
    """<AFT>.fit (bindings/survx_aft_door.mojo `survx_aft_fit`): the constructor's checks ran at the fit stage
    (core/schema/survx.json: alpha, penalizer, l1_ratio, fit_intercept, model_ancillary, ancillary, initial_point,
    in the door's order); then the durations, X (None: the intercept-only model), the events, the weights,
    fit_options; RUN on either column; PACK as blocks."""
    var model = slot[].kind - SURVX_KIND_AFT_FIRST
    var who = aft_who(model)
    var alpha = slot[].params[1]
    var penalizer = slot[].params[2]
    var opts = surv_options(call)
    # the array params in the schema's order: event_observed (its form is [13], the highest word, written before any
    # array is appended), weights, ancillary ([9] ancillary=True, [10] its form, [11] its count, [12] its columns),
    # initial_point (core/schema/survx.json)
    var tails: List[Int] = [0, 2, 11, 8]
    opts.begin(tails)
    var ev = opts.tail(13, 0, -1)
    var wt = opts.tail(1, 2, -1)
    var anc = opts.tail(10, 11, -1)
    var ip = opts.tail(7, 8, -1)
    var init_addr = Int(ip.ptr()) if ip.given() else 0
    var intercept = slot[].params[4] != 0.0
    # lifelines' rule: ancillary=True or model_ancillary=True takes X's covariates; an array its own
    var from_x = not anc.given() and (opts.flag(9) or slot[].params[5] != 0.0)
    aft_check_ancillary(model, anc.given() or from_x, who)
    var n = surv_durations(call[].y, who)
    var dur = F64P(unsafe_from_address=call[].y.data)
    if call[].y.data < 0 and n > 1:  # (lane w1132c: durations in a slot; one subject is refused below in its words)
        if member_handoff_below(call[].route, member_word_view(call[].y.data, n, 1), 0, False):
            raise Error("ValueError: " + who + ": durations must be positive (the model is on the log time)")
    else:
        aft_check_durations(dur, n, who)
    var p = 0
    if call[].x.given():
        var shape = surv_matrix(call[].x, who)
        aft_check_rows(shape[0], n, who)
        p = shape[1]
    var q = p if from_x else 0
    var xa_addr = call[].x.data if from_x and p > 0 else 0
    if anc.given():
        q = Int(opts.word(12))
        aft_check_ancillary_shape(anc.count, q, n, -1, who)
        surv_vec_check(anc.ptr(), anc.count, who, "ancillary")
        xa_addr = Int(anc.ptr())
    var lay = aft_layout(model, p, q, intercept)
    if lay.loc < 1:
        raise Error("ValueError: " + who + ": fit_intercept=False needs at least one covariate in X")
    if init_addr != 0:
        # one start word per parameter, in the parameters' order, each finite
        var want = lay.total
        if ip.count != want:
            raise Error("ValueError: " + who + ": initial_point must hold " + String(want) + " values (the "
                        + String(p) + " standardized slopes" + (", the intercept" if lay.ic == 1 else "")
                        + (", the " + String(lay.q) + " ancillary slopes" if lay.q > 0 else "")
                        + (", the log scale" if lay.sc == 1 else "") + "), got " + String(ip.count))
        for k in range(want):  # small-loop(P: the start's parameters, once per fit)
            var v0 = ip.ptr()[unsafe_offset=k]
            if v0 != v0 or v0 - v0 != 0.0:
                raise Error("ValueError: " + who + ": initial_point must be finite")
    if ev.given():
        surv_events(ev, n, who)
    aft_check_events(ev.ptr(), ev.given(), n, who)
    if wt.given():
        surv_weights(wt, n, who)
    var precision = 1.0e-7
    var r_precision = 1.0e-9
    var max_steps = 500
    var code = Int(opts.word(3))
    surv_fit_options_refuse(code, who, True)
    if code != 0:
        precision = opts.word(4)
        r_precision = opts.word(5)
        max_steps = Int(opts.word(6))
        aft_check_options(precision, r_precision, max_steps, who)
    var ones = List[Float64](length=max(n, 1), fill=1.0)
    var dummy = List[Float64](length=1, fill=0.0)
    var x_ptr = F64P(unsafe_from_address=Int(dummy.unsafe_ptr()))
    if p > 0:
        x_ptr = F64P(unsafe_from_address=call[].x.data)
    var ev_ptr = F64P(unsafe_from_address=Int(ones.unsafe_ptr()))
    if ev.given():
        ev_ptr = ev.ptr()
    var wt_ptr = F64P(unsafe_from_address=Int(ones.unsafe_ptr()))
    if wt.given():
        wt_ptr = wt.ptr()
    var fit = AftFit()
    if call[].on_cpu():
        fit = aft_fit(model, x_ptr, n, p, dur, ev_ptr, wt_ptr, penalizer, precision, r_precision, max_steps, who,
                      init_addr, xa_addr, q, intercept)
    else:
        var big_p_run = lay.total
        var o_params = List[Float64](length=big_p_run, fill=0.0)
        var o_var = List[Float64](length=big_p_run * big_p_run, fill=0.0)
        var o_grad = List[Float64](length=big_p_run, fill=0.0)
        var o_mean = List[Float64](length=max(p, 1), fill=0.0)
        var o_std = List[Float64](length=max(p, 1), fill=1.0)
        var o_timeline = List[Float64](length=max(n, 1), fill=0.0)
        var o_scalars = List[Float64](length=AFT_SCALARS, fill=0.0)
        var words = aft_fit_words(model, n, p, x_ptr, dur, ev_ptr, wt_ptr, penalizer, precision, r_precision,
                                  max_steps, Int(o_params.unsafe_ptr()), Int(o_var.unsafe_ptr()),
                                  Int(o_grad.unsafe_ptr()), Int(o_mean.unsafe_ptr()), Int(o_std.unsafe_ptr()),
                                  Int(o_timeline.unsafe_ptr()), Int(o_scalars.unsafe_ptr()), init_addr,
                                  xa_addr, q, intercept)
        _device_run(call, Int(words.unsafe_ptr()), FW_LEN)
        _ = len(words)
        fit = aft_read_back(o_params, o_var, o_grad, o_mean, o_std, o_timeline, o_scalars, big_p_run, p)
    _ = len(ones)
    _ = len(dummy)
    # PACK (bindings/survx_aft_door.mojo :165-225)
    var big_p = lay.total
    var se = List[Float64](length=big_p, fill=0.0)
    var hr = List[Float64](length=big_p, fill=0.0)
    var z = List[Float64](length=big_p, fill=0.0)
    var pv = List[Float64](length=big_p, fill=0.0)
    var lo = List[Float64](length=big_p, fill=0.0)
    var hi = List[Float64](length=big_p, fill=0.0)
    var elo = List[Float64](length=big_p, fill=0.0)
    var ehi = List[Float64](length=big_p, fill=0.0)
    var nlp = List[Float64](length=big_p, fill=0.0)
    var ci = List[Float64](length=2 * big_p, fill=0.0)
    aft_summary(fit, big_p, alpha, se, hr, z, pv, lo, hi, elo, ehi, nlp, ci)
    var summary = List[Float64](length=big_p * SURV_SUMMARY_COLUMNS, fill=0.0)
    for j in range(big_p):  # small-loop(P: the summary's rows)
        var row = j * SURV_SUMMARY_COLUMNS
        summary[row] = fit.params[j]
        summary[row + 1] = hr[j]
        summary[row + 2] = se[j]
        summary[row + 3] = lo[j]
        summary[row + 4] = hi[j]
        summary[row + 5] = elo[j]
        summary[row + 6] = ehi[j]
        summary[row + 7] = 0.0
        summary[row + 8] = z[j]
        summary[row + 9] = pv[j]
        summary[row + 10] = nlp[j]
    var blocks = SurvFitBlocks(SURVX_AFT_BLOCKS, SURVX_AFT_SCALARS)
    blocks.put(SURVX_AFT_B_PARAMS, fit.params.copy(), 0)
    blocks.put(SURVX_AFT_B_SE, se^, 0)
    blocks.put(SURVX_AFT_B_VARIANCE, fit.variance.copy(), big_p)
    blocks.put(SURVX_AFT_B_CI, ci^, 2)
    blocks.put(SURVX_AFT_B_SUMMARY, summary^, SURV_SUMMARY_COLUMNS)
    blocks.put(SURVX_AFT_B_SCORE, fit.grad.copy(), 0)
    blocks.put(SURVX_AFT_B_MEAN, surv_copy(F64P(unsafe_from_address=Int(fit.mean.unsafe_ptr())), p), 0)
    blocks.put(SURVX_AFT_B_STD, surv_copy(F64P(unsafe_from_address=Int(fit.std.unsafe_ptr())), p), 0)
    blocks.put(SURVX_AFT_B_TIMELINE, fit.timeline.copy(), 0)
    blocks.put_text(SURVX_AFT_B_NAMES, _aft_names(model, lay))
    var ll = fit.loglik
    blocks.scalars[SURVX_AFT_S_LOGLIK] = ll
    blocks.scalars[SURVX_AFT_S_AIC] = aft_aic(ll, big_p)
    blocks.scalars[SURVX_AFT_S_BIC] = aft_bic(ll, big_p, n)
    blocks.scalars[SURVX_AFT_S_ITERATIONS] = Float64(fit.iterations)
    blocks.scalars[SURVX_AFT_S_CONVERGED] = 1.0 if fit.converged else 0.0
    blocks.scalars[SURVX_AFT_S_ALPHA] = alpha
    blocks.scalars[SURVX_AFT_S_N] = Float64(n)
    blocks.scalars[SURVX_AFT_S_P] = Float64(p)
    blocks.scalars[SURVX_AFT_S_IC] = 1.0 if intercept else 0.0
    blocks.scalars[SURVX_AFT_S_Q] = Float64(lay.q)
    blocks.scalars[SURVX_AFT_S_FROM_X] = 1.0 if from_x else 0.0
    _ = fit^
    slot[].fit = blocks^
    slot[].result = SurvFitBlocks()
    slot[].fitted = True


def _aft_predict(slot: _SlotPtr, call: _CallPtr, query: Int) raises:
    """<AFT>.predict_* (bindings/survx_aft_door.mojo `survx_aft_predict`): curves (n_times x n_rows, the times
    ascending), else n_rows values."""
    var model = slot[].kind - SURVX_KIND_AFT_FIRST
    var who = aft_who(model)
    if not slot[].fitted:
        raise Error("ValueError: This " + who + " instance is not fitted yet. Call 'fit' first.")
    var read = AFT_SURVIVAL
    var q = 0.5
    if query == 2:
        read = AFT_CUMULATIVE_HAZARD
    elif query == 3 or query == 4:
        read = AFT_PERCENTILE
    elif query == 5:
        read = AFT_EXPECTATION
    elif query != 1:
        raise Error("RuntimeError: unknown accelerated failure time read " + String(query))
    ref fit = slot[].fit
    var big_p = fit.count(SURVX_AFT_B_PARAMS)
    var p = Int(fit.scalars[SURVX_AFT_S_P])
    var lay = aft_layout(model, p, Int(fit.scalars[SURVX_AFT_S_Q]), fit.scalars[SURVX_AFT_S_IC] != 0.0)
    var log_scale = aft_log_scale(model, fit.ptr(SURVX_AFT_B_PARAMS), big_p) if lay.plain(model) else 0.0
    var shape = surv_matrix(call[].x, who)
    var m = shape[0]
    survx_check_columns(shape[1], p, who)
    var opts = surv_options(call)
    var times = List[Float64]()
    var nt = 0
    # a curve's words: times' count [0], value [1] and form [5] (the first array param's form is the highest word),
    # ancillary's form [2], count [3] and columns [4]. The other reads have no times: ancillary's count [1], columns [2]
    # and form [3], after the percentile's p [0]
    var curve = aft_curve_read(read)
    var tails = List[Int]()
    var anc_at = 1
    if curve:
        tails.append(0)
        anc_at = 3
    tails.append(anc_at)
    opts.begin(tails)
    var tt = opts.tail(5, 0, 1) if curve else SurvTail(0, 0, 0)
    var anc = opts.tail(2 if curve else 3, anc_at, -1)
    var xa_addr = 0
    if anc.given():
        if lay.q == 0:
            raise Error("ValueError: " + who + ": the model was fitted without ancillary covariates; leave ancillary None")
        aft_check_ancillary_shape(anc.count, Int(opts.word(anc_at + 1)), m, lay.q, who)
        surv_vec_check(anc.ptr(), anc.count, who, "ancillary")
        xa_addr = Int(anc.ptr())
    elif lay.q > 0:
        if fit.scalars[SURVX_AFT_S_FROM_X] == 0.0:
            raise Error("ValueError: " + who + ": the model was fitted with ancillary covariates of their own; pass "
                        + "ancillary, " + String(lay.q) + " columns, one row per row of X")
        xa_addr = call[].x.data
    if query == 3:
        q = opts.word(0) if opts.count > 0 else 0.5
        aft_check_quantile(q, who)
    elif curve:
        if tt.given():
            surv_vec_check(tt.ptr(), tt.count, who, "times")
            times = survx_sorted_times(tt.ptr(), tt.count, who, "times")
        else:
            times = survx_sorted_times(fit.ptr(SURVX_AFT_B_TIMELINE), fit.count(SURVX_AFT_B_TIMELINE), who, "times")
        nt = len(times)
    var width = aft_read_width(read, nt)
    var made = SurvOut(call[].route, call[].x.data, width * m)
    var dummy = List[Float64](length=1, fill=0.0)
    var times_address = Int(dummy.unsafe_ptr())
    if nt > 0:
        times_address = Int(times.unsafe_ptr())
    if width * m > 0:
        var words = aft_read_words(model, read, q, m, p, nt, log_scale, call[].x.data, Int(fit.ptr(SURVX_AFT_B_PARAMS)),
                                   big_p, times_address, made.address())
        if not lay.plain(model):
            aft_read_own(words, lay, xa_addr)
        _read_run(call, words)
        _ = words^
    _ = len(times)
    _ = len(dummy)
    slot[].result = made.result(width * m, m if aft_curve_read(read) else 0)


# ---------------------------------------------------------------- the random survival forest


def _rsf_release(call: _CallPtr, mut forest: SurvxForest):
    """The previous fit's resident device copy goes now (the door's capsule rule: refit, import, free); never
    raises (a stale handle is ignored by the store)."""
    if forest.handle == 0 or not call[].route.has_fourth:
        forest.handle = 0
        return
    try:
        var ints: List[Int] = [forest.handle]
        _ = entry_ref_call(call[].route.fourth, 0, List[Int](), ints, List[Float64]())
    except:
        pass
    forest.handle = 0


def _rsf_take_words(mut forest: SurvxForest):
    """A fit whose X held a NaN wrote the MISSING model's words as its columns (survx/rsf_words.mojo): they are kept as
    `marked`, and the columns and the nodes' sides are read out of them. One pass over the nodes, such a fit alone."""
    forest.marked = forest.colid.copy()
    forest.missing = List[UInt8](length=len(forest.colid), fill=UInt8(0))
    for k in range(len(forest.colid)):  # driver-loop: over the fitted nodes
        if forest.left[k] >= Int32(0):
            var word = forest.marked[k]
            forest.colid[k] = missing_column(word)
            if missing_side(word) == Int32(MISSING_SIDE_LEFT):
                forest.missing[k] = UInt8(1)


def _rsf_make_words(mut forest: SurvxForest) raises:
    """The MISSING model's words of a forest that has none yet: a loaded one's from its nodes' sides, and of a forest
    whose fit held no NaN from its nodes' training rows (the child with more of them, a tie to the right: ensemble/
    missing_side.mojo). One pass over the nodes, once a model, at its first prediction of rows with a NaN."""
    if len(forest.marked) > 0:
        return
    var nodes = len(forest.colid)
    var by_side = len(forest.missing) == nodes
    if not by_side and len(forest.node_rows) != nodes:
        raise Error("ValueError: " + String(RSF_WHO) + ": X contains NaN and this model holds no training row counts to "
            + "send a missing value by (a model file written before they were kept): fit the model again, or impute the "
            + "missing values")
    _ = missing_word_bound(Int(forest.scalars[0]))
    var marked = forest.colid.copy()
    for t in range(len(forest.offsets) - 1):  # driver-loop: over the fitted trees
        var lo = Int(forest.offsets[t])
        for k in range(lo, Int(forest.offsets[t + 1])):  # driver-loop: over one tree's nodes
            if forest.left[k] < Int32(0):
                continue
            var goes_left: Bool
            if by_side:
                goes_left = forest.missing[k] != UInt8(0)
            else:
                var child = lo + Int(forest.left[k])
                if child + 1 >= nodes:
                    raise Error("ValueError: " + String(RSF_WHO) + ": the fitted arrays do not agree")
                goes_left = forest.node_rows[child] > forest.node_rows[child + 1]
            marked[k] = missing_word(forest.colid[k], Int32(MISSING_SIDE_LEFT) if goes_left else Int32(MISSING_SIDE_RIGHT))
    forest.marked = marked^


def _rsf_keep_risks(mut forest: SurvxForest):
    """low_memory=True (lane w1289b): in place of a leaf's two curves over the event times its risk score alone
    (ensemble/rsf_body.mojo `rsf_leaf_risk`), written as the cumulative hazard at the one event time of a grid of two
    slots, so that the walk, its average over the trees and the out-of-bag pass read it as they read any forest. Once a
    fit that asks it, the nodes across the host's cores."""
    var slots = Int(forest.scalars[1])
    var nodes = Int(forest.scalars[3])
    var kept = List[Float32](length=max(4 * nodes, 1), fill=Float32(0))
    var dst = _F32P(unsafe_from_address=Int(kept.unsafe_ptr()))
    var src = Int(forest.curves.unsafe_ptr())
    var tasks = host_predict_task_count_work(nodes, nodes * slots)
    var chunk = host_predict_chunk(nodes, tasks)

    def risks(unit: Int) {imm dst, imm src, imm slots, imm nodes, imm chunk}:
        for k in range(unit * chunk, min((unit + 1) * chunk, nodes)):  # this task's nodes (an inner node's curves are 0)
            dst[unsafe_offset=4 * k + 1] = rsf_leaf_risk(
                MutPointer[Float32, MutAnyOrigin](unsafe_from_address=src + 8 * k * slots), slots)

    host_parallelize(risks, tasks)
    swap(forest.curves, kept)
    _ = len(kept)  # (the curves the tasks read)
    forest.scalars[1] = 2.0


def _rsf_low(forest: SurvxForest) -> Bool:
    """The forest keeps risk scores alone (`_rsf_keep_risks`): its grid is shorter than its event times."""
    return Int(forest.scalars[1]) != len(forest.times) + 1


def _rsf_warm_check(forest: SurvxForest, times: List[Float32], T: Int, d: Int, low_memory: Bool) raises:
    """What the new trees of a warm fit must share with the kept ones: the columns, the event times their curves stand
    at, and what a leaf keeps. Once a warm fit."""
    if Int(forest.scalars[0]) != d:
        rsf_warm_refuse("trees read " + String(Int(forest.scalars[0])) + " features, not " + String(d))
    var same = len(forest.times) == T
    for k in range(T if same else 0):  # small-loop(the event times, once a warm fit)
        same = same and forest.times[k] == times[k]
    if not same:
        rsf_warm_refuse("curves stand at other event times than this y's")
    if T > 1 and _rsf_low(forest) != low_memory:
        rsf_warm_refuse("leaves were kept with another low_memory")


def _rsf_join(kept: SurvxForest, mut forest: SurvxForest) raises:
    """The trees of a warm fit behind the kept ones, in `forest`; `kept` stays as it is until the fit is whole. A child's
    number is its tree's own, so the arrays are laid end to end. Where one of the two was fitted on rows with a NaN the
    nodes' sides are kept of both (a side made of the rows is `_rsf_make_words`'s)."""
    var sided = len(kept.missing) > 0 or len(forest.missing) > 0
    var joined = kept.copy()
    joined.handle = 0
    if sided:
        for which in range(2):  # small-loop(the two parts)
            var part = joined.copy() if which == 0 else forest.copy()
            if len(part.missing) == 0:
                _rsf_make_words(part)
                _rsf_split_words(part)
            elif len(part.marked) == 0:
                _rsf_make_words(part)
            part.node_rows = List[Int32]()
            if which == 0:
                swap(joined, part)
            else:
                swap(forest, part)
    var base = Int32(Int(joined.scalars[3]))
    var trees = Int(forest.scalars[2])
    for t in range(trees):  # driver-loop: over the new trees
        joined.offsets.append(base + forest.offsets[t + 1])
    joined.colid.extend(forest.colid.copy())
    joined.quesval.extend(forest.quesval.copy())
    joined.left.extend(forest.left.copy())
    joined.curves.extend(forest.curves.copy())
    if sided:
        joined.missing.extend(forest.missing.copy())
        joined.marked.extend(forest.marked.copy())
    else:
        joined.marked = List[Int32]()  # (the kept trees' alone; made again at the first rows with a NaN)
        if len(joined.node_rows) == len(kept.colid):
            joined.node_rows.extend(forest.node_rows.copy())
        else:
            joined.node_rows = List[Int32]()
    joined.scalars[2] += forest.scalars[2]
    joined.scalars[3] += forest.scalars[3]
    joined.result = List[Float32]()
    joined.kept = List[ArcPointer[MemberLeft]]()
    joined.oob = List[Float64]()
    joined.oob_score = List[Float64]()
    if len(joined.curves) > RSF_MAX_WORD:
        rsf_warm_refuse("leaf curves with the new trees' pass " + String(RSF_MAX_WORD) + " words")
    swap(forest, joined)


def _rsf_split_words(mut forest: SurvxForest):
    """The nodes' sides read out of the MISSING model's words that `_rsf_make_words` made of a forest fitted without a
    NaN; its columns stay as they are."""
    forest.missing = List[UInt8](length=len(forest.colid), fill=UInt8(0))
    for k in range(len(forest.colid)):  # driver-loop: over the fitted nodes
        if forest.left[k] >= Int32(0) and missing_side(forest.marked[k]) == Int32(MISSING_SIDE_LEFT):
            forest.missing[k] = UInt8(1)


def _rsf_columns(forest: SurvxForest) -> Int:
    """The address of the column words the out-of-bag walk after this forest's fit reads: the MISSING model's where the
    fit held a NaN. The forest is the state's: it outlives the table call the address is handed to."""
    return Int(forest.marked.unsafe_ptr()) if len(forest.marked) > 0 else Int(forest.colid.unsafe_ptr())


def _rsf_split_columns(y: MemberMatrix, ev: List[Float32], tm: List[Float32], n: Int):
    """y's (event, time) rows into the two columns the door reads as the structured array's fields, over row tasks. A time of
    -0.0 is the time +0.0 (the grid holds one of the two: survx/rsf_grid_device.mojo holds this one)."""
    var src = _F32P(unsafe_from_address=y.data)
    var ep = _F32P(unsafe_from_address=Int(ev.unsafe_ptr()))
    var tp = _F32P(unsafe_from_address=Int(tm.unsafe_ptr()))
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)

    def split(unit: Int) {imm src, imm ep, imm tp, imm n, imm chunk}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            ep[unsafe_offset=i] = src[unsafe_offset=2 * i]
            var time = src[unsafe_offset=2 * i + 1]
            tp[unsafe_offset=i] = time if time != Float32(0) else Float32(0)

    host_parallelize(split, tasks)


def _rsf_grid_there(call: _CallPtr, y: MemberMatrix, times: Int, codes: Int) raises -> Int:
    """The grid of a y whose (event, time) rows lie in a slot (lane w1179; survx/rsf_grid_device.mojo): the codes into the
    slot the word `codes` names, the distinct event times into the host words at `times`; their count. A y the fit refuses
    is read home for the refusal alone, whose words name the sample (`rsf_check_labels`)."""
    var n = y.rows
    var said = List[Int](length=1, fill=0)
    var words = List[Int](length=RGW_LEN, fill=0)
    words[0] = RUN_RSF_GRID
    words[RGW_N] = n
    words[RGW_Y] = y.data
    words[RGW_CODES] = codes
    words[RGW_TIMES] = times
    words[RGW_INFO] = Int(said.unsafe_ptr())
    _device_run(call, Int(words.unsafe_ptr()), len(words))
    _ = len(words)  # read in place by the entry above
    if said[0] < 0:
        var home = member_handoff_home(call[].route, member_word_view(y.data, n, 2))
        var ev = List[Float32](unsafe_uninit_length=n)
        var tm = List[Float32](unsafe_uninit_length=n)
        _rsf_split_columns(member_words_view(home, n, 2), ev, tm, n)
        _ = len(home)  # read through its view above
        rsf_check_labels(Int(ev.unsafe_ptr()), Int(tm.unsafe_ptr()), n)
        _ = len(ev)  # each read through its address above
        _ = len(tm)
        raise Error("RuntimeError: mojolearn: internal error (please report it): the device refused a y the host takes")
    return said[0]


def _rsf_oob(call: _CallPtr, table: EntryRef, mut forest: SurvxForest, n: Int, d: Int, n_trees: Int, slots: Int,
             nodes: Int, seed: Int, max_samples: Float64, ev: List[Float32], tm: List[Float32]) raises:
    """oob_score=True (task T17; scikit-survival's `_set_oob_score_and_attributes`): `oob_prediction_`, each row's mean
    over the trees that left it out of their bootstrap of that tree's risk score (0 where no tree did, as
    scikit-survival leaves it after its warning), on the route's forest table (operation 6: the fit's own draws
    regenerated from its seed, the random forest's out-of-bag walk; host or device image); then `oob_score_`, Harrell's
    concordance of those predictions with the training (event, time) at scikit-survival's tied_tol 1e-8, by the
    library's one concordance body (survival/metrics.mojo `pair_counts`: the survival request RUN_PAIRS on the host
    column, the survival GPU image's table on a GPU column). Runs once per fit, only when asked. A y in a slot (lane w1179):
    its two columns in slots of their own, which that table widens where they lie; `ev` and `tm` are then empty."""
    var pred = List[Float64](unsafe_uninit_length=max(n, 1))
    var counts = List[Int32](unsafe_uninit_length=max(n, 1))
    var oa: List[Int] = [call[].x.data, Int(forest.offsets.unsafe_ptr()), _rsf_columns(forest),
                         Int(forest.quesval.unsafe_ptr()), Int(forest.left.unsafe_ptr()), Int(forest.curves.unsafe_ptr()),
                         Int(pred.unsafe_ptr()), Int(counts.unsafe_ptr())]
    var ow: List[Int] = [n, d, n_trees, slots, nodes, seed, 1 if len(forest.marked) > 0 else 0]
    var of: List[Float64] = [max_samples]
    _ = entry_ref_call(table, RSF_OP_OOB, oa, ow, of)
    # the training (event, time) as float64 words (the concordance body's), over row tasks
    var there = call[].y.data < 0
    var t64 = List[Float64](unsafe_uninit_length=0 if there else max(n, 1))
    var e64 = List[Float64](unsafe_uninit_length=0 if there else max(n, 1))
    var columns = List[MemberLeft]()
    var t_at = Int(t64.unsafe_ptr())
    var e_at = Int(e64.unsafe_ptr())
    if there:
        var y = member_word_view(call[].y.data, n, 2)
        e_at = member_left_keep(columns, member_handoff_new(call[].route, n, 1))
        t_at = member_left_keep(columns, member_handoff_new(call[].route, n, 1))
        member_handoff_columns(call[].route, y, [Int32(0)], columns[0].slot.view(), 0, 1.0)
        member_handoff_columns(call[].route, y, [Int32(1)], columns[1].slot.view(), 0, 1.0)
    var tp = F64P(unsafe_from_address=Int(t64.unsafe_ptr()))
    var ep = F64P(unsafe_from_address=Int(e64.unsafe_ptr()))
    var ts = _F32P(unsafe_from_address=Int(tm.unsafe_ptr()))
    var es = _F32P(unsafe_from_address=Int(ev.unsafe_ptr()))
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)

    def widen(unit: Int) {imm tp, imm ep, imm ts, imm es, imm n, imm chunk}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            tp[unsafe_offset=i] = Float64(ts[unsafe_offset=i])
            ep[unsafe_offset=i] = Float64(es[unsafe_offset=i])

    if not there:
        host_parallelize(widen, tasks)
    var pc = List[Float64](length=PC_WORDS, fill=0.0)
    var req = MetricRequest(RUN_PAIRS)
    req.n = n
    req.t = t_at
    req.e = e_at
    req.risk = Int(pred.unsafe_ptr())
    req.negate = False  # the prediction is a risk (higher: an earlier event), scikit-survival's estimate
    req.tol = SURVX_RSF_OOB_TIED_TOL
    req.out = Int(pc.unsafe_ptr())
    var words = req.write()
    surv_run_words(call[].on_cpu(), call[].route.second, words)
    _ = words^
    if not (pc[PC_DENOMINATOR] > 0.0):
        raise Error("ValueError: " + String(RSF_WHO) + ": the out-of-bag predictions have no comparable pairs, so "
            + "there is no out-of-bag concordance index (scikit-survival's NoComparablePairException)")
    var score: List[Float64] = [pc[PC_NUMERATOR] / pc[PC_DENOMINATOR]]
    forest.oob = List[Float64](unsafe_uninit_length=n)
    if n > 0:
        unsafe_memcpy(dest=forest.oob.unsafe_ptr(), src=pred.unsafe_ptr(), count=n)
    forest.oob_score = score^
    _ = len(counts)
    _ = len(t64)
    _ = len(e64)
    _ = len(columns)
    _ = len(pred)
    _ = len(ev)
    _ = len(tm)


def _rsf_fit(slot: _SlotPtr, call: _CallPtr) raises:
    """RandomSurvivalForest.fit (bindings/survx_rsf_door.mojo `_rsf_fit`): the settings (their kinds checked at the fit
    stage, core/schema/survx.json; their ranges here, `rsf_check_settings`), X (float32 rows), y (the C form of the
    structured array: n x 2, the event column then the time column), max_samples, max_features, then the grid and
    the forest on the route's table (host or device image), the fitted arrays at their exact sizes."""
    ref w = slot[].params
    var n_trees = Int(w[1])
    var max_depth = Int(w[3]) if w[2] != 0.0 else RSF_MAX_WORD
    var min_split = Int(w[4])
    var min_leaf = Int(w[5])
    var bootstrap = w[8] != 0.0
    var seed = Int(w[12]) if w[11] != 0.0 else 0
    var n_bins = Int(w[13])
    var leaves_given = w[14] != 0.0
    var max_leaves = Int(w[15]) if leaves_given else 0
    var min_impurity = w[16]
    var oob_score = len(w) > 17 and w[17] != 0.0
    var low_memory = w[20] != 0.0
    rsf_check_settings(n_trees, max_depth, min_split, min_leaf, seed, n_bins, leaves_given, max_leaves, min_impurity)
    # (lane w1289b) warm_start on a fitted forest: `held` trees are kept and n_trees - held grown, tree k as tree k of a
    # forest grown at once (its draws are of the seed and its number)
    slot[].notices = List[Float64]()
    var held = Int(slot[].forest.scalars[2]) if w[19] != 0.0 and slot[].fitted else 0
    if held > 0:
        n_trees = rsf_warm_trees(n_trees, held)
    if oob_score and not bootstrap:
        # scikit-survival's words (sklearn/ensemble/_forest.py `fit`, before the trees are grown)
        raise Error("ValueError: Out of bag estimation only available if bootstrap=True")
    if not call[].x.given() or not call[].x.dense_host(MEMBER_F32):
        raise Error("ValueError: " + String(RSF_WHO) + ": X must be two-dimensional (n_samples, n_features), got 0 "
            + "dimensions")
    var n = call[].x.rows
    var d = call[].x.cols
    if not call[].y.given() or call[].y.cols != 2 or not call[].y.dense_host(MEMBER_F32):
        raise Error("ValueError: " + String(RSF_WHO) + ": y through the C library is n_samples x 2 (the event "
            + "indicator, then the time: the fields of sksurv.util.Surv.from_arrays), got " + String(call[].y.cols)
            + " columns")
    if call[].y.rows != n:
        raise Error("ValueError: " + String(RSF_WHO) + ": y's event field must hold one value per sample ("
            + String(n) + ")")
    # (lane w1179) A y IN A SLOT: its test, its grid and its codes are made there, and the codes stay for the fit
    # (ensemble/rsf_device.mojo `_up_i32` reads them in their slot)
    var there = call[].y.data < 0
    var ev = List[Float32](unsafe_uninit_length=0 if there else max(n, 1))
    var tm = List[Float32](unsafe_uninit_length=0 if there else max(n, 1))
    var times = List[Float32](unsafe_uninit_length=max(n, 1))
    var codes = List[Int32](unsafe_uninit_length=0 if there else max(n, 1))
    var codes_there = MemberLeft(MemberHandoff())
    var codes_at = Int(codes.unsafe_ptr())
    var T = 0
    if there:
        var room = member_handoff_new(call[].route, n, 1, MEMBER_I32)
        codes_there = MemberLeft(room^)
        codes_at = member_x_word(codes_there.slot.view())
        T = _rsf_grid_there(call, call[].y, Int(times.unsafe_ptr()), codes_at)
    else:
        _rsf_split_columns(call[].y, ev, tm, n)
        rsf_check_labels(Int(ev.unsafe_ptr()), Int(tm.unsafe_ptr()), n)
    var max_samples = Float64(1)
    var samples_form = Int(w[9])
    if samples_form == 1:
        max_samples = rsf_samples_count(Int(w[10]), n)
    elif samples_form == 2:
        max_samples = rsf_samples_real(w[10])
    min_leaf = rsf_leaf_rows(min_leaf, w[18], n, bootstrap, max_samples)
    var features_form = Int(w[6])
    var max_features: Float64
    if features_form == 0:
        max_features = rsf_features_fraction(RSF_FEATURES_ALL, d)
    elif features_form == 1:
        max_features = rsf_features_fraction(RSF_FEATURES_SQRT, d)
    elif features_form == 2:
        max_features = rsf_features_fraction(RSF_FEATURES_LOG2, d)
    elif features_form == 3:
        max_features = rsf_features_count(Int(w[7]), d)
    else:
        max_features = rsf_features_real(w[7])
    var table = call[].route.third
    var ginfo = List[Float32](length=GI_LEN, fill=Float32(0))
    if not there:
        var grid_a: List[Int] = [Int(tm.unsafe_ptr()), Int(ev.unsafe_ptr()), Int(times.unsafe_ptr()), codes_at,
                                 Int(ginfo.unsafe_ptr())]
        var grid_p: List[Int] = [n]
        _ = entry_ref_call(table, RSF_OP_GRID, grid_a, grid_p, List[Float64]())
        T = rsf_unique_times(ginfo[GI_T])
    var plan = rsf_fit_plan(n, d, T, n_trees, max_depth, max_leaves, n_bins, min_leaf, min_split, bootstrap, seed,
                            max_samples)
    rsf_fit_refuse(plan)
    if held > 0:
        _rsf_warm_check(slot[].forest, times, T, d, low_memory)
        if n_trees == 0:
            # n_estimators unchanged: no tree is grown, as in scikit-learn; the forest stays as it is, scored on the rows
            # its trees left out where that is asked for the first time, and the fit warns in scikit-learn's words
            member_notice_add(slot[].notices, MEMBER_NOTICE_WARM_NO_TREES)
            if oob_score and len(slot[].forest.oob) == 0:
                var whole = slot[].forest.copy()
                whole.handle = 0
                _rsf_oob(call, table, whole, n, d, held, Int(whole.scalars[1]), Int(whole.scalars[3]), seed, max_samples,
                         ev, tm)
                swap(slot[].forest.oob, whole.oob)
                swap(slot[].forest.oob_score, whole.oob_score)
            _ = len(codes)
            _ = codes_there.slot.given()
            _ = len(tm)
            return
    var slots = plan.slots
    var cap = plan.cap
    var offsets = List[Int32](unsafe_uninit_length=n_trees + 1)
    var colid = List[Int32](unsafe_uninit_length=max(cap, 1))
    var quesval = List[Float32](unsafe_uninit_length=max(cap, 1))
    var left = List[Int32](unsafe_uninit_length=max(cap, 1))
    var curves = List[Float32](unsafe_uninit_length=max(cap * 2 * slots, 1))
    var node_rows = List[Int32](unsafe_uninit_length=max(cap, 1))
    var finfo = List[Float32](length=FI_LEN, fill=Float32(0))
    var fit_a: List[Int] = [call[].x.data, codes_at, Int(offsets.unsafe_ptr()), Int(colid.unsafe_ptr()),
                            Int(quesval.unsafe_ptr()), Int(left.unsafe_ptr()), Int(curves.unsafe_ptr()),
                            Int(finfo.unsafe_ptr()), Int(node_rows.unsafe_ptr())]
    var x_missing = entry_ref_call(table, RSF_OP_FIT, fit_a, rsf_fit_ints(plan, held),
                                   rsf_fit_floats(max_features, max_samples, min_impurity)) != 0
    var nodes = rsf_fit_nodes(Int(finfo.unsafe_ptr()))
    var forest = SurvxForest()
    forest.times = List[Float32](unsafe_uninit_length=max(T, 0))
    if T > 0:
        unsafe_memcpy(dest=forest.times.unsafe_ptr(), src=times.unsafe_ptr(), count=T)
    forest.offsets = offsets^
    forest.colid = List[Int32](unsafe_uninit_length=max(nodes, 0))
    forest.quesval = List[Float32](unsafe_uninit_length=max(nodes, 0))
    forest.left = List[Int32](unsafe_uninit_length=max(nodes, 0))
    var curve_words = rsf_curve_words(nodes, slots)
    forest.curves = List[Float32](unsafe_uninit_length=max(curve_words, 0))
    if nodes > 0:
        unsafe_memcpy(dest=forest.colid.unsafe_ptr(), src=colid.unsafe_ptr(), count=nodes)
        unsafe_memcpy(dest=forest.quesval.unsafe_ptr(), src=quesval.unsafe_ptr(), count=nodes)
        unsafe_memcpy(dest=forest.left.unsafe_ptr(), src=left.unsafe_ptr(), count=nodes)
        unsafe_memcpy(dest=forest.curves.unsafe_ptr(), src=curves.unsafe_ptr(), count=curve_words)
    var scalars: List[Float64] = [Float64(d), Float64(slots), Float64(n_trees), Float64(nodes)]
    forest.scalars = scalars^
    if x_missing:
        _rsf_take_words(forest)
    elif nodes > 0:
        forest.node_rows = List[Int32](unsafe_uninit_length=nodes)
        unsafe_memcpy(dest=forest.node_rows.unsafe_ptr(), src=node_rows.unsafe_ptr(), count=nodes)
    if low_memory and slots > 2:
        _rsf_keep_risks(forest)
    if held > 0:
        _rsf_join(slot[].forest, forest)
    n_trees = Int(forest.scalars[2])
    slots = Int(forest.scalars[1])
    nodes = Int(forest.scalars[3])
    if oob_score:
        _rsf_oob(call, table, forest, n, d, n_trees, slots, nodes, seed, max_samples, ev, tm)
    # every buffer the table wrote is named past the copies above (AGENTS.md part 6; the door's lane tfix-a finding)
    _ = len(times)
    _ = len(codes)
    _ = codes_there.slot.given()
    _ = len(ginfo)
    _ = len(colid)
    _ = len(quesval)
    _ = len(left)
    _ = len(curves)
    _ = len(node_rows)
    _ = len(finfo)
    _ = len(ev)
    _ = len(tm)
    _rsf_release(call, slot[].forest)  # (after everything that can refuse: a refused fit keeps the last forest whole)
    slot[].forest = forest^
    slot[].fitted = True


def _rsf_predict(slot: _SlotPtr, call: _CallPtr, query: Int) raises:
    """RandomSurvivalForest.predict / predict_cumulative_hazard_function / predict_survival_function (bindings/
    survx_rsf_door.mojo `_rsf_predict`): which, return_array, X, the fitted shape, then the resident model on a GPU
    column (made once per fit, released at the next fit, import or free) or the host arrays in place."""
    if not slot[].fitted:
        raise Error("NotFittedError: This RandomSurvivalForest instance is not fitted yet. Call 'fit' with appropriate "
            + "arguments before using this estimator.")
    var which = RSF_PREDICT_RISK
    if query == 1:
        which = RSF_PREDICT_CHF
    elif query == 2:
        which = RSF_PREDICT_SURVIVAL
    elif query != -1:
        raise Error("RuntimeError: " + String(RSF_WHO) + ": unknown prediction " + String(query))
    if which != RSF_PREDICT_RISK:
        var opts = surv_options(call)
        rsf_check_return_array(opts.flag(0) if opts.count > 0 else True)
        if _rsf_low(slot[].forest) or slot[].params[20] != 0.0:
            raise Error("NotImplementedError: " + (String("predict_cumulative_hazard_function") if which == RSF_PREDICT_CHF
                else String("predict_survival_function")) + " is not implemented in low memory mode. Run fit with "
                + "low_memory=False to keep each leaf's curves.")
    if not call[].x.given() or not call[].x.dense_host(MEMBER_F32):
        raise Error("ValueError: " + String(RSF_WHO) + ": X must be two-dimensional (n_samples, n_features), got 0 "
            + "dimensions")
    var n = call[].x.rows
    var d = call[].x.cols
    ref forest = slot[].forest
    rsf_check_features(d, Int(forest.scalars[0]))
    var slots = Int(forest.scalars[1])
    var n_trees = Int(forest.scalars[2])
    var nodes = Int(forest.scalars[3])
    var t_count = max(slots - 1, 0)
    # (lane w1132d) rows in a slot: the asked answer in a slot of the call's own, which the state keeps for the caller's RESULT;
    # no other output leaves the device (`rsf_outputs`), so the three host buffers are one word each. One compare otherwise
    var there = call[].x.data < 0
    var words = n if which == RSF_PREDICT_RISK else n * t_count
    var kept = List[ArcPointer[MemberLeft]]()
    if there and words > 0:
        kept.append(ArcPointer(MemberLeft(member_handoff_new(call[].route, n, words // n))))
    var chf = List[Float32](unsafe_uninit_length=1 if there else max(n * t_count, 1))
    var surv = List[Float32](unsafe_uninit_length=1 if there else max(n * t_count, 1))
    var risk = List[Float32](unsafe_uninit_length=1 if there else max(n, 1))
    var chf_at = Int(chf.unsafe_ptr())
    var surv_at = Int(surv.unsafe_ptr())
    var risk_at = Int(risk.unsafe_ptr())
    if len(kept) > 0:
        var word = member_x_word(kept[0][].slot.view())
        if which == RSF_PREDICT_CHF:
            chf_at = word
        elif which == RSF_PREDICT_SURVIVAL:
            surv_at = word
        else:
            risk_at = word
    var outputs = rsf_outputs(which)
    var table = call[].route.third
    # X is read once, by the table: finite rows are answered by the plain walk; for an X with a NaN the table answers 1 and
    # is asked again by the missing form, over the MISSING model's words (survx/rsf_words.mojo MISSING VALUES)
    if call[].route.has_fourth:
        if forest.handle == 0:
            rsf_check_fitted(nodes, len(forest.quesval), len(forest.left), len(forest.curves), slots)
            var ra: List[Int] = [Int(forest.offsets.unsafe_ptr()), Int(forest.colid.unsafe_ptr()),
                                 Int(forest.quesval.unsafe_ptr()), Int(forest.left.unsafe_ptr()),
                                 Int(forest.curves.unsafe_ptr())]
            var rw: List[Int] = [n_trees, slots, nodes]
            forest.handle = entry_ref_call(table, RSF_OP_RESIDENT, ra, rw, List[Float64]())
        var qa: List[Int] = [call[].x.data, chf_at, surv_at, risk_at, Int(forest.colid.unsafe_ptr())]
        var qw: List[Int] = [n, d, n_trees, slots, nodes, outputs, forest.handle, 0]
        if entry_ref_call(table, RSF_OP_PREDICT_RESIDENT, qa, qw, List[Float64]()) != 0:
            _rsf_make_words(forest)
            qa[4] = Int(forest.marked.unsafe_ptr())
            qw[QW_MISSING] = 1
            _ = entry_ref_call(table, RSF_OP_PREDICT_RESIDENT, qa, qw, List[Float64]())
    else:
        var pa: List[Int] = [call[].x.data, Int(forest.offsets.unsafe_ptr()), Int(forest.colid.unsafe_ptr()),
                             Int(forest.quesval.unsafe_ptr()), Int(forest.left.unsafe_ptr()),
                             Int(forest.curves.unsafe_ptr()), chf_at, surv_at, risk_at]
        var pw: List[Int] = [n, d, n_trees, slots, nodes, outputs, 0]
        if entry_ref_call(table, RSF_OP_PREDICT, pa, pw, List[Float64]()) != 0:
            _rsf_make_words(forest)
            pa[2] = Int(forest.marked.unsafe_ptr())
            pw[PW_MISSING] = 1
            _ = entry_ref_call(table, RSF_OP_PREDICT, pa, pw, List[Float64]())
    # the asked output's buffer becomes the RESULT by swap (lane care-survival: it was copied, n x T words); each
    # buffer is exactly its output's size whenever that size is positive
    forest.result = List[Float32]()
    forest.kept = kept^
    if there:
        forest.result_cols = 0 if which == RSF_PREDICT_RISK else t_count
    elif which == RSF_PREDICT_CHF:
        if n * t_count > 0:
            swap(forest.result, chf)
        forest.result_cols = t_count
    elif which == RSF_PREDICT_SURVIVAL:
        if n * t_count > 0:
            swap(forest.result, surv)
        forest.result_cols = t_count
    else:
        if n > 0:
            swap(forest.result, risk)
        forest.result_cols = 0
    _ = len(chf)
    _ = len(surv)
    _ = len(risk)


def _rsf_export(mut forest: SurvxForest, fitted: Bool, mut call: MemberCall) raises:
    if not fitted:
        raise Error("NotFittedError: This RandomSurvivalForest instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    var block = call.block
    if len(forest.kept) > 0 and block == MEMBER_BLOCK_FAMILY + SURV_RESULT_BLOCK and (
            call.flags & MEMBER_BLOCK_BY_INDEX) == 0 and call.dst.home != MEMBER_HOME_HANDOFF:
        # (lane w1132d) the last prediction, in a slot, read by a caller of host words: home once, counted, the slot freed
        ref h = forest.kept[0][].slot
        var home = List[Float32](length=h.rows * h.cols, fill=Float32(0))
        member_handoff_read(h, Int(home.unsafe_ptr()))
        forest.result = home^
        forest.kept = List[ArcPointer[MemberLeft]]()
    var has_oob = len(forest.oob_score) > 0
    var has_sides = len(forest.missing) > 0
    var last = 1 + SURVX_RSF_BLOCKS + (SURVX_RSF_OOB_BLOCKS if has_oob else 0)
    var has_rows = len(forest.node_rows) > 0  # (never beside the sides: `SurvxForest.node_rows`)
    var count = last + (1 if has_sides or has_rows else 0)
    if (call.flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= count:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a RandomSurvivalForest member has " + String(count) + " fitted blocks")
        # the missing sides, or the nodes' rows, are the last one, whether or not the out-of-bag two are there
        if block == last:
            block = MEMBER_BLOCK_FAMILY + (SURVX_RSF_B_MISSING if has_sides else SURVX_RSF_B_ROWS)
        else:
            block = MEMBER_BLOCK_SCALARS if block == 0 else MEMBER_BLOCK_FAMILY + block - 1
    if block == MEMBER_BLOCK_SCALARS:
        call.dst = MemberMatrix(Int(forest.scalars.unsafe_ptr()), 1, len(forest.scalars), MEMBER_F64)
    elif block == MEMBER_BLOCK_FAMILY:
        call.dst = MemberMatrix(Int(forest.times.unsafe_ptr()), 1, len(forest.times), MEMBER_F32)
    elif block == MEMBER_BLOCK_FAMILY + 1:
        call.dst = MemberMatrix(Int(forest.offsets.unsafe_ptr()), 1, len(forest.offsets), MEMBER_I32)
    elif block == MEMBER_BLOCK_FAMILY + 2:
        call.dst = MemberMatrix(Int(forest.colid.unsafe_ptr()), 1, len(forest.colid), MEMBER_I32)
    elif block == MEMBER_BLOCK_FAMILY + 3:
        call.dst = MemberMatrix(Int(forest.quesval.unsafe_ptr()), 1, len(forest.quesval), MEMBER_F32)
    elif block == MEMBER_BLOCK_FAMILY + 4:
        call.dst = MemberMatrix(Int(forest.left.unsafe_ptr()), 1, len(forest.left), MEMBER_I32)
    elif block == MEMBER_BLOCK_FAMILY + 5:
        call.dst = MemberMatrix(Int(forest.curves.unsafe_ptr()), 1, len(forest.curves), MEMBER_F32)
    elif ((block == MEMBER_BLOCK_FAMILY + SURVX_RSF_B_OOB or block == MEMBER_BLOCK_FAMILY + SURVX_RSF_B_OOB_SCORE)
            and not has_oob):
        raise Error("AttributeError: 'RandomSurvivalForest' object has no attribute '"
            + (String("oob_score_") if block == MEMBER_BLOCK_FAMILY + SURVX_RSF_B_OOB_SCORE
               else String("oob_prediction_"))
            + "' (it is computed by fit with oob_score=True)")
    elif block == MEMBER_BLOCK_FAMILY + SURVX_RSF_B_OOB:
        call.dst = MemberMatrix(Int(forest.oob.unsafe_ptr()), 1, len(forest.oob), MEMBER_F64)
    elif block == MEMBER_BLOCK_FAMILY + SURVX_RSF_B_OOB_SCORE:
        call.dst = MemberMatrix(Int(forest.oob_score.unsafe_ptr()), 1, 1, MEMBER_F64)
    elif block == MEMBER_BLOCK_FAMILY + SURVX_RSF_B_MISSING:
        if not has_sides:
            raise Error("AttributeError: 'RandomSurvivalForest' object has no attribute '_missing_go_to_left' (it is "
                + "kept by a fit whose X holds a NaN)")
        call.dst = MemberMatrix(Int(forest.missing.unsafe_ptr()), 1, len(forest.missing), MEMBER_U8)
    elif block == MEMBER_BLOCK_FAMILY + SURVX_RSF_B_ROWS:
        if not has_rows:
            raise Error("AttributeError: 'RandomSurvivalForest' object has no attribute '_n_node_samples' (it is kept by "
                + "a fit whose X holds no NaN)")
        call.dst = MemberMatrix(Int(forest.node_rows.unsafe_ptr()), 1, len(forest.node_rows), MEMBER_I32)
    elif block == MEMBER_BLOCK_FAMILY + SURV_RESULT_BLOCK:
        var c = forest.result_cols
        if len(forest.kept) > 0 and call.dst.home == MEMBER_HOME_HANDOFF:
            # (lane w1132d) a caller that keeps answers on the device: the slot, a vector as one row, as below
            call.dst = forest.kept[0][].slot.view()
            if c <= 0:
                call.dst = MemberMatrix(call.dst.data, 1, call.dst.rows, MEMBER_F32)
                call.dst.home = MEMBER_HOME_HANDOFF
        elif c <= 0:
            call.dst = MemberMatrix(Int(forest.result.unsafe_ptr()), 1, len(forest.result), MEMBER_F32)
        else:
            call.dst = MemberMatrix(Int(forest.result.unsafe_ptr()), len(forest.result) // c, c, MEMBER_F32)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a RandomSurvivalForest member has no fitted block " + String(block))
    call.block = block
    call.out_cols = count


def _take_f32(x: MemberMatrix) raises -> List[Float32]:
    if x.rows > 0 and not x.dense_host(MEMBER_F32):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: this RandomSurvivalForest block is dense host float32")
    var n = x.rows * x.cols if x.rows > 0 else 0
    var out = List[Float32](unsafe_uninit_length=n)
    if n > 0:
        unsafe_memcpy(dest=out.unsafe_ptr(), src=_F32P(unsafe_from_address=x.data), count=n)
    return out^


def _take_i32(x: MemberMatrix) raises -> List[Int32]:
    if x.rows > 0 and not x.dense_host(MEMBER_I32):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: this RandomSurvivalForest block is dense host int32")
    var n = x.rows * x.cols if x.rows > 0 else 0
    var out = List[Int32](unsafe_uninit_length=n)
    if n > 0:
        unsafe_memcpy(dest=out.unsafe_ptr(), src=_I32P(unsafe_from_address=x.data), count=n)
    return out^


def _rsf_import(slot: _SlotPtr, call: _CallPtr) raises:
    """One forest block in; MEMBER_IMPORT_DONE checks the arrays agree (`rsf_check_fitted`) and completes the state.
    The previous resident device copy goes (it belongs to the replaced arrays)."""
    var block = call[].block
    var x = call[].x
    _rsf_release(call, slot[].forest)
    if block == MEMBER_BLOCK_SCALARS:
        if not x.dense_host(MEMBER_F64) or x.rows * x.cols != SURVX_RSF_SCALARS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the RandomSurvivalForest scalars block is " + String(SURVX_RSF_SCALARS)
                + " host float64 words")
        slot[].forest.scalars = surv_copy(F64P(unsafe_from_address=x.data), SURVX_RSF_SCALARS)
        # the scalars open a model's walk: a model saved without oob_score keeps no earlier state's outputs
        slot[].forest.oob = List[Float64]()
        slot[].forest.oob_score = List[Float64]()
        slot[].forest.missing = List[UInt8]()  # (nor its missing sides, for a model whose fit held no NaN)
        slot[].forest.node_rows = List[Int32]()
        slot[].forest.marked = List[Int32]()
    elif block == MEMBER_BLOCK_FAMILY + SURVX_RSF_B_ROWS:
        slot[].forest.node_rows = _take_i32(x)
        slot[].forest.marked = List[Int32]()
    elif block == MEMBER_BLOCK_FAMILY + SURVX_RSF_B_MISSING:
        if x.rows > 0 and not x.dense_host(MEMBER_U8):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the RandomSurvivalForest _missing_go_to_left block is dense host uint8")
        var held = x.rows * x.cols if x.rows > 0 else 0
        slot[].forest.missing = List[UInt8](unsafe_uninit_length=held)
        if held > 0:
            unsafe_memcpy(dest=slot[].forest.missing.unsafe_ptr(),
                          src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=x.data), count=held)
        slot[].forest.marked = List[Int32]()
    elif block == MEMBER_BLOCK_FAMILY + SURVX_RSF_B_OOB:
        if x.rows > 0 and not x.dense_host(MEMBER_F64):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the RandomSurvivalForest oob_prediction_ block is host float64")
        var count = x.rows * x.cols if x.rows > 0 else 0
        slot[].forest.oob = surv_copy(F64P(unsafe_from_address=x.data), count)
    elif block == MEMBER_BLOCK_FAMILY + SURVX_RSF_B_OOB_SCORE:
        if not x.dense_host(MEMBER_F64) or x.rows * x.cols != 1:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the RandomSurvivalForest oob_score_ block is one host float64 word")
        slot[].forest.oob_score = surv_copy(F64P(unsafe_from_address=x.data), 1)
    elif block == MEMBER_BLOCK_FAMILY:
        slot[].forest.times = _take_f32(x)
    elif block == MEMBER_BLOCK_FAMILY + 1:
        slot[].forest.offsets = _take_i32(x)
    elif block == MEMBER_BLOCK_FAMILY + 2:
        slot[].forest.colid = _take_i32(x)
    elif block == MEMBER_BLOCK_FAMILY + 3:
        slot[].forest.quesval = _take_f32(x)
    elif block == MEMBER_BLOCK_FAMILY + 4:
        slot[].forest.left = _take_i32(x)
    elif block == MEMBER_BLOCK_FAMILY + 5:
        slot[].forest.curves = _take_f32(x)
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a RandomSurvivalForest member has no fitted block " + String(block))
    slot[].fitted = False
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    ref forest = slot[].forest
    if len(forest.scalars) != SURVX_RSF_SCALARS:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted RandomSurvivalForest state needs its scalars")
    var nodes = Int(forest.scalars[3])
    rsf_check_fitted(nodes, len(forest.quesval), len(forest.left), len(forest.curves), Int(forest.scalars[1]))
    if (len(forest.colid) != nodes or len(forest.offsets) != Int(forest.scalars[2]) + 1
            or (len(forest.missing) != 0 and len(forest.missing) != nodes)
            or (len(forest.node_rows) != 0 and len(forest.node_rows) != nodes)):
        raise Error("ValueError: " + String(RSF_WHO) + ": the fitted arrays do not agree")
    slot[].fitted = True


# ---------------------------------------------------------------- the entry


def _blocks_of(kind: Int) -> Int:
    if kind == SURVX_KIND_AJ:
        return SURVX_AJ_BLOCKS
    if kind == SURVX_KIND_FG:
        return SURVX_FG_BLOCKS
    if kind == SURVX_KIND_CS:
        return SURVX_CS_BLOCKS
    return SURVX_AFT_BLOCKS


def _scalars_of(kind: Int) -> Int:
    if kind == SURVX_KIND_AJ:
        return SURVX_AJ_SCALARS
    if kind == SURVX_KIND_FG:
        return SURVX_FG_SCALARS
    if kind == SURVX_KIND_CS:
        return SURVX_CS_SCALARS
    return SURVX_AFT_SCALARS


def _new_words(kind: Int) -> Int:
    if kind == SURVX_KIND_AJ:
        return SURVX_AJ_WORDS
    if kind == SURVX_KIND_FG or kind == SURVX_KIND_CS:
        return SURVX_COX_WORDS
    if kind == SURVX_KIND_RSF:
        return SURVX_RSF_WORDS
    return SURVX_AFT_WORDS


def _survx_run(slot: _SlotPtr, call: _CallPtr, operation: Int, kind: Int, who: String) raises:
    """FIT or PREDICT of one state (`_survx_member`). A FIT that raises keeps the previous fit (each fit writes the
    slot only at its end; the forest's resident copy of that fit stays until a refit succeeds, an import or the free:
    `_rsf_release`), as the Python door, which raises before its PACK (audit-p3-n-surv: the state was marked unfitted
    first, so one refused refit lost the model Python keeps)."""
    if operation == MEMBER_OP_FIT:
        if call[].fit_output != 0:
            member_unsupported(who, call[].fit_output)
        if call[].weights.rows > 0:
            raise Error("TypeError: mojolearn core: " + who + ".fit takes its weights as the keyword weights")
        if kind == SURVX_KIND_AJ:
            if call[].x.given():
                raise Error("TypeError: mojolearn core: AalenJohansenFitter.fit takes the durations (y), not X")
            _aj_fit(slot, call)
        elif kind == SURVX_KIND_FG:
            _fg_fit(slot, call)
        elif kind == SURVX_KIND_CS:
            _cs_fit(slot, call)
        elif kind == SURVX_KIND_RSF:
            _rsf_fit(slot, call)
        else:
            _aft_fit(slot, call)
        return
    var query = call[].block if (call[].flags & MEMBER_FAMILY_QUERY) != 0 else -1
    if (call[].x.data < 0 and kind != SURVX_KIND_RSF and kind != SURVX_KIND_AJ and slot[].fitted
            and not member_handoff_finite(call[].route, member_word_view(call[].x.data, call[].x.rows, call[].x.cols))):
        # (lane w1132c) rows in a slot: the host's test of them (`surv_matrix`), made there
        raise Error("ValueError: " + who + ": X must be finite (NaN or infinity found)")
    if kind == SURVX_KIND_RSF:
        _rsf_predict(slot, call, query)
    elif kind == SURVX_KIND_AJ:
        _aj_at(slot, call)
    elif kind == SURVX_KIND_FG:
        _fg_predict(slot, call)
    elif kind == SURVX_KIND_CS:
        _cs_predict(slot, call)
    else:
        _aft_predict(slot, call, query)


def _survx_member(operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        # kind-exact (the door reads a state's mask once, at construction): every kind but the forest reads X and y
        # AS GIVEN (module note THE INPUTS); the family's union (no state) is the forest's, the narrower one
        if call[].state != 0:
            try:
                var held = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
                if held[].kind == SURVX_KIND_AJ and member_handoff_route(call[].route):
                    # AalenJohansenFitter's two reads take their times from a hand-off slot (lane w839: `_aj_at`, one body);
                    # its fit, which has no X, its durations (lane w1132c: the y bit is asked beside the fit's own)
                    return (_CAPABILITIES | SURV_AS_GIVEN | MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_X_QUERY
                            | MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_Y_FIT)
                if held[].kind != SURVX_KIND_RSF:
                    if not member_handoff_route(call[].route):
                        return _CAPABILITIES | SURV_AS_GIVEN
                    # (lane w1132c) the regressions' rows: every upload of the family widens a slot's words where they lie
                    # (survival/device_words.mojo `surv_up_w`), and the durations are compared there with 0 and with the
                    # entry times (`member_handoff_below`)
                    return (_CAPABILITIES | SURV_AS_GIVEN | MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_X_QUERY
                            | MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_Y_FIT)
                if member_handoff_route(call[].route):
                    # (lane w1132b) its fit too: the forest's one upload and the out-of-bag walk's take the slot's word
                    # (ensemble/device_layout.mojo `upload_forest_x`), and test it; (lane w1179) its y beside it (`_rsf_grid_there`)
                    return (_RSF_CAPABILITIES | MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_X_QUERY | MEMBER_DEVICE_X_FIT
                            | MEMBER_DEVICE_Y_FIT)
            except:
                pass
        if member_handoff_route(call[].route):
            # RandomSurvivalForest's predict reads X from a hand-off slot (lane w833; ensemble/rsf_device.mojo `_up_f32`)
            return _RSF_CAPABILITIES | MEMBER_DEVICE_X_PREDICT
        return _RSF_CAPABILITIES
    if operation == MEMBER_OP_NEW:
        if not call[].params or call[].param_count < 1:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a survx member takes its NEW words (kind first)")
        var words = F64P(unsafe_from_address=call[].params)
        var kind = Int(words[unsafe_offset=0])
        if kind < SURVX_KIND_AJ or kind > SURVX_KIND_RSF:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown survx member kind " + String(kind))
        var need = _new_words(kind)
        var cox = kind == SURVX_KIND_FG or kind == SURVX_KIND_CS
        if (cox and call[].param_count < need) or (not cox and call[].param_count != need):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _who(kind) + " member takes " + String(need) + " NEW words")
        call[].state = _mint(words, call[].param_count)
        return 0
    if operation == MEMBER_OP_FREE:
        var held = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
        _rsf_release(call, held[].forest)
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        # every read keeps its output in a RESULT (module note): sized by its call, said in those words, so the
        # presented form is the RESULT's (lane w17-core; was member_unsupported's "has no operation 8")
        member_outputs_in_result("survx")
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
    var kind = slot[].kind
    var who = _who(kind)
    if (operation == MEMBER_OP_FIT or operation == MEMBER_OP_PREDICT) and kind != SURVX_KIND_RSF:
        # X and y AS GIVEN (module note THE INPUTS): read here as dense row-major float64; the caller's views are put
        # back after the call
        var given_x = call[].x
        var given_y = call[].y
        var x_held = List[Float64]()
        var y_held = List[Float64]()
        if given_x.data >= 0:  # (a hand-off slot's word stays: `_aj_at`)
            call[].x = surv_cast_f64(given_x, x_held)
        if given_y.data >= 0:
            call[].y = surv_cast_f64(given_y, y_held)
        try:
            _survx_run(slot, call, operation, kind, who)
        finally:
            call[].x = given_x
            call[].y = given_y
        _ = len(x_held)  # read through the views above until the call returned
        _ = len(y_held)
    elif operation == MEMBER_OP_FIT or operation == MEMBER_OP_PREDICT:
        _survx_run(slot, call, operation, kind, who)
    elif operation == MEMBER_OP_EXPORT:
        if (kind == SURVX_KIND_RSF and call[].block == MEMBER_BLOCK_NOTICES
                and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0):
            # the last fit's notices by name (never in the index walk), as the other forests'
            call[].dst = MemberMatrix(Int(slot[].notices.unsafe_ptr()), len(slot[].notices) // MEMBER_NOTICE_WORDS,
                                      MEMBER_NOTICE_WORDS, MEMBER_F64)
        elif kind == SURVX_KIND_RSF:
            _rsf_export(slot[].forest, slot[].fitted, call[])
        else:
            if (kind == SURVX_KIND_AJ and slot[].fitted and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0
                    and (call[].block == MEMBER_BLOCK_FAMILY + SURVX_AJ_B_VARIANCE
                         or call[].block == MEMBER_BLOCK_FAMILY + SURVX_AJ_B_BAND)
                    and slot[].fit.scalars[SURVX_AJ_S_NO_VARIANCE] != 0.0):
                # calculate_variance=False: Python sets neither variance_ nor confidence_interval_
                # (bindings/survx_aj_door.mojo:147-149); a by-index walk still carries the empty blocks
                var name = String("variance_") if call[].block == MEMBER_BLOCK_FAMILY + SURVX_AJ_B_VARIANCE else String(
                    "confidence_interval_")
                raise Error("AttributeError: 'AalenJohansenFitter' object has no attribute '" + name + "'")
            if surv_answer_view(slot[].result, call[]):
                return 0  # (lane w1132c: the last read's answer, where it lies)
            surv_export(slot[].fit, slot[].result, slot[].fitted, call[], who)
    elif operation == MEMBER_OP_IMPORT:
        if kind == SURVX_KIND_RSF:
            _rsf_import(slot, call)
        else:
            var blocks = _blocks_of(kind)
            if kind == SURVX_KIND_CS and len(slot[].fit.scalars) == SURVX_CS_SCALARS:
                # fitters_: every cause's model (the scalars, imported first by the by-index walk, give the count)
                blocks = SURVX_CS_CAUSE_BASE + Int(slot[].fit.scalars[SURVX_CS_S_K]) * SURVX_CS_CAUSE_STEP
            surv_import(slot[].fit, slot[].fitted, call[], blocks, _scalars_of(kind), who)
    else:
        member_unsupported(who, operation)
    return 0


def survx_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of family 45 SURVX (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var handed = MemberHanded(_CallPtr(unsafe_from_address=address), operation, "SURVX", False, True)
        var word = 0
        try:
            word = _survx_member(operation, address)
        finally:
            handed.close(_CallPtr(unsafe_from_address=address))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
