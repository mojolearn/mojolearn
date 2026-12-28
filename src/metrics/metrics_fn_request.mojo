# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE REQUEST WORDS OF THE METRICS' TYPED FUNCTION ENTRY (`mojolearn.metrics.functions.v1`, core/metrics_fn_entry.mojo;
lane P3-F1B widened it from 10 / 10 / 2 to these counts for the 43 label metrics). One name per slot, so the entry,
its op files and the schema rows (core/schema/functions/metrics.json: "pack" {"address": k} / {"int": k} /
{"float": k}; a union form's "words" index a float slot as METRICS_FN_INTS + k) read the same words.

ADDRESSES (METRICS_FN_ADDRESSES = 24):
   0 FA_TRUE     y_true / labels_true / y1 / X / P / clustering (the first array)
   1 FA_PRED     y_pred / labels_pred / y2 / y_score / y_proba / pred_decision / labels / Q / X_embedded
   2 FA_WEIGHTS  sample_weight, n float32 (0: none)
   3 FA_OUT0, 4 FA_OUT1, 5 FA_OUT2   the call-kept outputs of ops 0, 2 and of the ops that answer only scalars
                                     (values); an op whose outputs the entry decides MINTS the RESULT itself
                                     (audit-p3-f1b: THE ONE LIST "entry-minted RESULT", core/metrics_fn_out.mojo)
   6 FA_COUNTS   F1's curves: the length (one Int64 word)
   7 FA_PROGRAM  the column's x_metrics program entry (a NativeDescriptorCall address; the route row's companion)
   8 FA_LABELS   `labels=` (F1's log_loss: binary64 values; every other op: an array of the targets' kind,
                 its dtype in FI_LABELS_DTYPE, its count in FI_LABELS_COUNT)
   9 FA_OUT3     F1's curve totals (two binary64)
  10 FA_CLUSTER  the column's cluster label-pair table entry (core/metrics_cluster_table.mojo; companion)
  11 FA_POS_TEXT the UTF-8 bytes of a str pos_label or of a contingency dtype name (0: none; length FI_POS_LENGTH)
  12 FA_NAMES    classification_report's target_names (TEXT values or numbers; count FI_NAMES_COUNT)
  13 FA_MULTI    r2_score / the errors' custom multioutput weights (binary64, count FI_MULTI_COUNT; owed with
                 THE ONE LIST "union words into an int slot")
  14 FA_R2       the column's regression default table entry (core/metrics_entry_table.mojo; companion)
  15 FA_WARN_FOR precision_recall_fscore_support's warn_for: the lent UTF-8 text of its str, or of its list of str
                 joined by "\\x1f" (MOJOLEARN_VALUE_TEXTS); its byte count in FI_CAP1 (0: not given, the default)
  16 FA_DICT_VALUES metric_at_thresholds' metric_params: the dict's numbers (binary64, count FI_K; S-DICT)
  17 FA_DICT_KEYS   its keys as one chr(31)-joined text (byte count FI_BATCH)
  18 FA_TRUE_CODES, 19 FA_PRED_CODES   the entry's own words, of a call lent a label side on the device (lane w911,
                 metrics/metrics_fn_lent.mojo): the hand-off word of the slot its codes are written into; no schema packs them
  20, 21         the silhouettes' V and VI (metrics/silhouette_forms.mojo, which reads their p, sample_size and random_state
                 at FF_PARAM (given: FI_FORM), FI_BATCH and FI_D, and writes int 7)
  22, 23         spare
A side LENT ON THE DEVICE (its schema array's "device_read"): the call packs its device address and a dtype word with the
device bit; `fn_lent_request` puts the hand-off word of its slot (negative, core/fold_x_word.mojo) in the address and
the plain dtype in the dtype word before an op reads either. A host side's address is never negative.
INTS (METRICS_FN_INTS = 28):
   0 FI_N, 1 FI_TRUE_DTYPE (MEMBER dtype of the first array), 2 FI_POS (pos_label's int; FN_NONE: None),
   3 FI_FORM (the op's flag: normalize / adjusted / drop_intermediate / samplewise / output_dict / force_finite),
   4 FI_FLAGS (the column's range switches, OR-ed by the route row), 5 FI_COLS (the second array's columns),
   6 FI_CAP0 (F1's out 0 capacity), 7 FI_LABELS_COUNT, 8 FI_CAP1, 9 FI_CAP2, 10 FI_PRED_DTYPE,
  11 FI_AVERAGE (FN_AVG_*; the regression ops: multioutput's REG_MO_* code), 12 FI_CHOICE (the op's spelling:
     kappa's weights, multi_class, average_method, metric; metric_at_thresholds' metric_func, calibration_curve's
     strategy, consensus_score's similarity), 13 FI_POS_LENGTH, 14 FI_LABELS_DTYPE,
  15 FI_NAMES_COUNT, 16 FI_K (k / n_neighbors / chunksize / digits; calibration_curve's n_bins; metric_at_thresholds'
     metric_params count), 17 FI_BATCH (batch_size; metric_at_thresholds' metric_params key bytes), 18 FI_D
     (X_embedded's columns), 19 FI_PRED_ROWS (the second array's rows), 20 FI_TRUE_COLS (the first array's second
     extent: 1 for a vector), 21 FI_PRED_COLS, 22 FI_NAMES_DTYPE (target_names' MEMBER dtype),
  23 FI_TRUE_RANK, 24 FI_PRED_RANK, 25 FI_LABELS_RANK, 26 FI_NAMES_RANK: each array's RANK as the caller gave it
     (THE ONE LIST "rank_pack": the C words of a vector and of an (n, 1) column bind the same symbols; Python's
     1-D rules tell them apart), 27 FI_MULTI_COUNT (the regression ops) / FI_WEIGHTS_DTYPE (every other op that takes
     sample_weight: its dtype word; the regression ops' is int 18, FI_REG_WEIGHTS_DTYPE, which they do not pack otherwise)
FLOATS (METRICS_FN_FLOATS = 4):
   0 FF_PARAM (beta / base / max_fpr / replace_undefined_by / eps / alpha), 1 FF_ZD (zero_division's number;
   roc_auc_score: 1.0 when multi_class is a str none of its spellings; the regression ops: 1.0 when multioutput
   was None), 2 FF_ZD_NUMBER (1.0 when zero_division is a number, 0.0 for 'warn'), 3 FF_PARAM2 (1.0 when the
   optional number of FF_PARAM was given)
"""
from core.native_descriptor_abi import NativeDescriptorCall
from core.arena_prog_run import MetricRoute
from core.entry_table import EntryRef

comptime METRICS_FN_ADDRESSES = 24
#: audit-p3-f1b: 24 -> 28 for the four arrays' ranks (once per call: four words more on the call's frame, nothing per
#: row; the request has no older caller outside the C function call)
comptime METRICS_FN_INTS = 28
comptime METRICS_FN_FLOATS = 4

comptime FA_TRUE = 0
comptime FA_PRED = 1
comptime FA_WEIGHTS = 2
comptime FA_OUT0 = 3
comptime FA_OUT1 = 4
comptime FA_OUT2 = 5
comptime FA_COUNTS = 6
comptime FA_PROGRAM = 7
comptime FA_LABELS = 8
comptime FA_OUT3 = 9
comptime FA_CLUSTER = 10
comptime FA_POS_TEXT = 11
comptime FA_NAMES = 12
comptime FA_MULTI = 13
comptime FA_R2 = 14
comptime FA_WARN_FOR = 15
#: lane w550-a6: metric_at_thresholds' metric_params (a dict lent with its text keys, S-DICT: its numbers here, its
#: keys' chr(31)-joined text at FA_DICT_KEYS; the count in FI_K, the keys' byte count in FI_BATCH)
comptime FA_DICT_VALUES = 16
comptime FA_DICT_KEYS = 17
#: lane w911: the slots of a lent label side's codes (module note)
comptime FA_TRUE_CODES = 18
comptime FA_PRED_CODES = 19

comptime FI_N = 0
comptime FI_TRUE_DTYPE = 1
comptime FI_POS = 2
comptime FI_FORM = 3
comptime FI_FLAGS = 4
comptime FI_COLS = 5
comptime FI_CAP0 = 6
comptime FI_LABELS_COUNT = 7
comptime FI_CAP1 = 8
comptime FI_CAP2 = 9
comptime FI_PRED_DTYPE = 10
comptime FI_AVERAGE = 11
comptime FI_CHOICE = 12
comptime FI_POS_LENGTH = 13
comptime FI_LABELS_DTYPE = 14
comptime FI_NAMES_COUNT = 15
comptime FI_K = 16
comptime FI_BATCH = 17
comptime FI_D = 18
comptime FI_PRED_ROWS = 19
comptime FI_TRUE_COLS = 20
comptime FI_PRED_COLS = 21
comptime FI_NAMES_DTYPE = 22
comptime FI_TRUE_RANK = 23
comptime FI_PRED_RANK = 24
comptime FI_LABELS_RANK = 25
comptime FI_NAMES_RANK = 26
comptime FI_MULTI_COUNT = 27
#: lane AUDIT-W2-CORE: pos_label's none_flag_word (metrics.json, W2-GEN: the FN_NONE sentinel of FI_POS is no longer
#: packed; None packs 0 into FI_POS and 0 here, a given int / bool / str 1 here). The classification functions only
#: (int 18 is FI_D in trustworthiness, which takes no pos_label)
comptime FI_POS_GIVEN = 18
#: lane w911: sample_weight's dtype word (its device bit), in a word the same op packs nothing else into: the label and
#: score ops', and the regression ops' (module note)
comptime FI_WEIGHTS_DTYPE = 27
comptime FI_REG_WEIGHTS_DTYPE = 18

comptime FF_PARAM = 0
comptime FF_ZD = 1
comptime FF_ZD_NUMBER = 2
comptime FF_PARAM2 = 3

#: The operations (core/metrics_fn_entry.mojo METRICS_FN_OPERATIONS; the schema rows' "operation").
comptime FN_LOG_LOSS = 0
comptime FN_ROC_CURVE = 1
comptime FN_DET_CURVE = 2
comptime FN_ACCURACY = 3
comptime FN_CONFUSION = 4
comptime FN_PRECISION = 5
comptime FN_RECALL = 6
comptime FN_F1 = 7
comptime FN_ROC_AUC = 8
comptime FN_PR_CURVE = 9
comptime FN_ADJUSTED_RAND = 10
comptime FN_COMPLETENESS = 11
comptime FN_ENTROPY = 12
comptime FN_FOWLKES_MALLOWS = 13
comptime FN_HCV = 14
comptime FN_HOMOGENEITY = 15
comptime FN_KL_DIVERGENCE = 16
comptime FN_MUTUAL_INFO = 17
comptime FN_RAND = 18
comptime FN_SILHOUETTE_SAMPLES = 19
comptime FN_SILHOUETTE_SCORE = 20
comptime FN_TRUSTWORTHINESS = 21
comptime FN_V_MEASURE = 22
comptime FN_BALANCED_ACCURACY = 23
comptime FN_LIKELIHOOD_RATIOS = 24
comptime FN_REPORT = 25
comptime FN_KAPPA = 26
comptime FN_FBETA = 27
comptime FN_HAMMING = 28
comptime FN_JACCARD = 29
comptime FN_MATTHEWS = 30
comptime FN_MLCM = 31
comptime FN_PRFS = 32
comptime FN_ZERO_ONE = 33
comptime FN_AVERAGE_PRECISION = 34
comptime FN_TOP_K = 35
comptime FN_BRIER = 36
comptime FN_D2_BRIER = 37
comptime FN_D2_LOG_LOSS = 38
comptime FN_HINGE = 39
comptime FN_AMI = 40
comptime FN_CALINSKI = 41
comptime FN_CONTINGENCY = 42
comptime FN_DAVIES = 43
comptime FN_NMI = 44
comptime FN_PAIR_CONFUSION = 45
#: audit-p3-f1b (the brief's item 3): r2_score and the three errors take the route Python takes for the call's
#: shape and options (core/metrics_fn_regression.mojo): the regression default table for the 1-D default call, the
#: regression entry's program otherwise.
comptime FN_R2 = 46
comptime FN_MSE = 47
comptime FN_MAE = 48
comptime FN_RMSE = 49
#: lane old-python-core r2 F12: the two combined reports (the old bindings/mojolearn/_metrics_reports.py), served on
#: this entry: regression_report (core/metrics_fn_regression.mojo `metrics_fn_regression_report`: the regression
#: entry's REG_REPORT) and ranking_report (core/metrics_fn_entry.mojo `_ranking_report`: CV_REPORT)
comptime FN_REG_REPORT = 50
comptime FN_RANKING_REPORT = 51
#: lane w550-a6 (w523-result.md task A6; metrics/metrics_fn_thresholds.mojo): the threshold forms over roc_curve's
#: counts, calibration_curve (mojolearn.calibration) and consensus_score
comptime FN_CM_THRESHOLDS = 52
comptime FN_METRIC_THRESHOLDS = 53
comptime FN_CALIBRATION = 54
comptime FN_CONSENSUS = 55

#: The column's range switches (the same bit values as every metrics entry's: core/metrics_reg_entry.mojo).
comptime METRICS_FN_FLAG_RANGES = 4
comptime METRICS_FN_FLAG_OUTPUT_RANGES = 8
comptime METRICS_FN_FLAG_STORE = 16

#: `average` (the schema's spelling codes; None packs FN_AVG_NONE): the doors' `_epi_avg` reads them.
comptime FN_AVG_NONE = 0
comptime FN_AVG_MICRO = 1
comptime FN_AVG_MACRO = 2
comptime FN_AVG_WEIGHTED = 3
comptime FN_AVG_SAMPLES = 4
comptime FN_AVG_BINARY = 5

comptime FnWords = MutPointer[Int, MutUntrackedOrigin]
comptime FnFloats = MutPointer[Float64, MutUntrackedOrigin]


struct FnAsk(ImplicitlyCopyable, Movable):
    """A request's address and int words read by their names: the raw pointers are touched here and nowhere else in a body
    that takes one. Cost: none (two pointers, every method inlined, a read is the read the body had). The call's frame owns
    the words and outlives the entry."""
    var a: FnWords
    var q: FnWords

    @always_inline
    def __init__(out self, a: FnWords, q: FnWords):
        self.a = a
        self.q = q

    @always_inline
    def at(self, slot: Int) -> Int:
        """Address word `slot` (FA_*)."""
        return self.a[unsafe_offset=slot]

    @always_inline
    def word(self, slot: Int) -> Int:
        """Int word `slot` (FI_*)."""
        return self.q[unsafe_offset=slot]


def fn_route(a: FnWords, q: FnWords) -> MetricRoute:
    """The x_metrics program entry of the column (address FA_PROGRAM) with the column's range switches (int
    FI_FLAGS), as every metrics entry builds it."""
    var call = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=FA_PROGRAM])[unsafe_offset=0]
    var flags = q[unsafe_offset=FI_FLAGS]
    return MetricRoute(call, (flags & METRICS_FN_FLAG_RANGES) != 0, (flags & METRICS_FN_FLAG_OUTPUT_RANGES) != 0,
                       (flags & METRICS_FN_FLAG_STORE) != 0)


def fn_companion(a: FnWords, slot: Int, what: String) raises -> EntryRef:
    """A companion table entry the route row lends (FA_CLUSTER, FA_R2): the NativeDescriptorCall at that address."""
    if a[unsafe_offset=slot] == 0:
        raise Error("RuntimeError: metrics function entry: the route lends no " + what + " entry")
    var call = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=slot])[unsafe_offset=0]
    return EntryRef(call, 0)


def fn_column(q: FnWords, rank_slot: Int, cols_slot: Int) -> Bool:
    """The array was given as an (n, 1) COLUMN (rank 2, one column): Python's 1-D vector rules tell it from a vector
    (`mx_scores` takes it as 1-D, `mx_encode` / `mc_labels` refuse it as labels, `mc_i32_1d` takes it). The rank
    word is the call's `rank_pack` (THE ONE LIST); a call surface that does not write it leaves 0: then the column
    reads as a vector (the old reading)."""
    return q[rank_slot] == 2 and q[cols_slot] <= 1


def fn_scalar(a: FnWords, slot: Int, value: Float64):
    """One binary64 scalar output at address `slot` (the call's frame word)."""
    MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=slot])[] = value


def fn_shape_text(q: FnWords, rows: Int, rank_slot: Int, cols_slot: Int) -> String:
    """An array's shape as Python prints it ("(4,)", "(4, 3)"): refusals only."""
    if q[unsafe_offset=rank_slot] == 1:
        return "(" + String(rows) + ",)"
    return "(" + String(rows) + ", " + String(q[unsafe_offset=cols_slot]) + ")"


def fn_zero_division(f: FnFloats, nan_ok: Bool, text: String) raises -> Int:
    """`_zero_division_value` / `_epi_zd` of the packed zero_division (the schema reads 'warn' or a number; this
    checks the number as the door does): 'warn' -> 0 (and the caller warns), 0 / 1 -> 0 / 1, NaN -> 2 (`nan_ok`:
    the doors that take np.nan), anything else refused in `text`. Answers the cls_epi ZD code."""
    if f[unsafe_offset=FF_ZD_NUMBER] == 0.0:
        return 0
    var v = f[unsafe_offset=FF_ZD]
    if v == 0.0:
        return 0
    if v == 1.0:
        return 1
    if nan_ok and v != v:
        return 2
    raise Error(text)


def fn_zd_warns(f: FnFloats) -> Bool:
    """zero_division is the str 'warn' (the doors' `mx_is_str(zero_division)` before a warning)."""
    return f[unsafe_offset=FF_ZD_NUMBER] == 0.0
