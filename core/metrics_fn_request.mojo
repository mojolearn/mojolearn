# SPDX-License-Identifier: Apache-2.0
"""THE REQUEST WORDS OF THE METRICS' TYPED FUNCTION ENTRY (`mojolearn.metrics.functions.v1`, core/metrics_fn_entry.mojo;
lane P3-F1B widened it from 10 / 10 / 2 to these counts for the 43 label metrics). One name per slot, so the entry,
its op files and the schema rows (core/schema/functions/metrics.json: "pack" {"address": k} / {"int": k} /
{"float": k}; a union form's "words" index a float slot as METRICS_FN_INTS + k) read the same words.

ADDRESSES (METRICS_FN_ADDRESSES = 24):
   0 FA_TRUE     y_true / labels_true / y1 / X / P / clustering (the first array)
   1 FA_PRED     y_pred / labels_pred / y2 / y_score / y_proba / pred_decision / labels / Q / X_embedded
   2 FA_WEIGHTS  sample_weight, n float32 (0: none)
   3 FA_OUT0, 4 FA_OUT1, 5 FA_OUT2   outputs (a caller-sized buffer, or an ENTRY-SIZED output: the address of the
                                     call's List[UInt8], SHARED NEED S7 of p3-f1b-RESULT.md)
   6 FA_COUNTS   the hidden Int64 words: F1's curves the length (word 0); an entry-sized output s answers its rows,
                 cols (0: a vector) and MEMBER dtype at words 3 s, 3 s + 1, 3 s + 2 (FN_COUNTS_WORDS words)
   7 FA_PROGRAM  the column's x_metrics program entry (a NativeDescriptorCall address; the route row's companion)
   8 FA_LABELS   `labels=` (F1's log_loss: binary64 values; every other op: an array of the targets' kind,
                 its dtype in FI_LABELS_DTYPE, its count in FI_LABELS_COUNT)
   9 FA_OUT3     F1's curve totals (two binary64); else an output
  10 FA_CLUSTER  the column's cluster label-pair table entry (core/metrics_cluster_table.mojo; companion)
  11 FA_POS_TEXT the UTF-8 bytes of a str pos_label (0: none; its length in FI_POS_LENGTH)
  12 FA_NAMES    classification_report's target_names (TEXT values; count FI_NAMES_COUNT)
  13 FA_OUT4     an output
  14 FA_R2       the column's regression default table entry (core/metrics_entry_table.mojo; companion)
  15 .. 23       FA_OUT5 .. FA_OUT13: outputs
INTS (METRICS_FN_INTS = 24):
   0 FI_N, 1 FI_TRUE_DTYPE (MEMBER dtype of the first array), 2 FI_POS (pos_label's int; FN_NONE: None),
   3 FI_FORM (the op's flag: normalize / adjusted / drop_intermediate / samplewise / output_dict),
   4 FI_FLAGS (the column's range switches, OR-ed by the route row), 5 FI_COLS (the second array's columns),
   6 FI_CAP0 (F1's out 0 capacity), 7 FI_LABELS_COUNT, 8 FI_CAP1, 9 FI_CAP2, 10 FI_PRED_DTYPE,
  11 FI_AVERAGE (FN_AVG_*), 12 FI_CHOICE (the op's spelling: kappa's weights, multi_class, average_method, metric),
  13 FI_POS_LENGTH, 14 FI_LABELS_DTYPE, 15 FI_NAMES_COUNT, 16 FI_K (k / n_neighbors / chunksize / digits),
  17 FI_BATCH (batch_size), 18 FI_D (X_embedded's columns), 19 FI_PRED_ROWS, 20 FI_TRUE_COLS (the first array's
  second extent: 0 or 1 for labels), 21 FI_PRED_COLS, 22 FI_NAMES_DTYPE (target_names' MEMBER dtype), 23 spare
FLOATS (METRICS_FN_FLOATS = 4):
   0 FF_PARAM (beta / base / max_fpr / replace_undefined_by / eps), 1 FF_ZD (zero_division's number),
   2 FF_ZD_NUMBER (1.0 when zero_division is a number, 0.0 for 'warn'), 3 FF_PARAM2 (class_likelihood_ratios'
   second replacement; spare)
"""
from core.native_descriptor_abi import NativeDescriptorCall
from core.arena_prog_run import MetricRoute
from core.entry_table import EntryRef

comptime METRICS_FN_ADDRESSES = 24
comptime METRICS_FN_INTS = 24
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
comptime FA_OUT4 = 13
comptime FA_R2 = 14
comptime FA_OUT5 = 15
comptime FA_OUT6 = 16
comptime FA_OUT7 = 17
comptime FA_OUT8 = 18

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

comptime FF_PARAM = 0
comptime FF_ZD = 1
comptime FF_ZD_NUMBER = 2
comptime FF_PARAM2 = 3

#: Hidden Int64 words of the counts output: four per entry-sized output (rows, cols, a third extent, MEMBER dtype;
#: SHARED NEED S7), up to nine (classification_report's).
comptime FN_COUNTS_WORDS = 36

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


def fn_route(a: FnWords, q: FnWords) -> MetricRoute:
    """The x_metrics program entry of the column (address FA_PROGRAM) with the column's range switches (int
    FI_FLAGS), as every metrics entry builds it."""
    var call = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[FA_PROGRAM])[0]
    var flags = q[FI_FLAGS]
    return MetricRoute(call, (flags & METRICS_FN_FLAG_RANGES) != 0, (flags & METRICS_FN_FLAG_OUTPUT_RANGES) != 0,
                       (flags & METRICS_FN_FLAG_STORE) != 0)


def fn_companion(a: FnWords, slot: Int, what: String) raises -> EntryRef:
    """A companion table entry the route row lends (FA_CLUSTER, FA_R2): the NativeDescriptorCall at that address."""
    if a[slot] == 0:
        raise Error("RuntimeError: metrics function entry: the route lends no " + what + " entry")
    var call = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[slot])[0]
    return EntryRef(call, 0)


def fn_shape(a: FnWords, s: Int, rows: Int, cols: Int, third: Int, dtype: Int):
    """Entry-sized output `s` (0 ..): its rows, cols (0: a vector), third extent (0: rank 2 or less) and MEMBER
    dtype into the counts words (SHARED NEED S7)."""
    var counts = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=a[FA_COUNTS])
    counts[4 * s] = Int64(rows)
    counts[4 * s + 1] = Int64(cols)
    counts[4 * s + 2] = Int64(third)
    counts[4 * s + 3] = Int64(dtype)


def fn_scalar(a: FnWords, slot: Int, value: Float64):
    """One binary64 scalar output at address `slot` (the call's frame word)."""
    MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[slot])[] = value


def fn_zero_division(f: FnFloats, nan_ok: Bool, text: String) raises -> Int:
    """`_zero_division_value` / `_epi_zd` of the packed zero_division (the schema reads 'warn' or a number; this
    checks the number as the door does): 'warn' -> 0 (and the caller warns), 0 / 1 -> 0 / 1, NaN -> 2 (`nan_ok`:
    the doors that take np.nan), anything else refused in `text`. Answers the cls_epi ZD code."""
    if f[FF_ZD_NUMBER] == 0.0:
        return 0
    var v = f[FF_ZD]
    if v == 0.0:
        return 0
    if v == 1.0:
        return 1
    if nan_ok and v != v:
        return 2
    raise Error(text)


def fn_zd_warns(f: FnFloats) -> Bool:
    """zero_division is the str 'warn' (the doors' `mx_is_str(zero_division)` before a warning)."""
    return f[FF_ZD_NUMBER] == 0.0
