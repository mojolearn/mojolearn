# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CLASSIFICATION LABEL METRICS OF THE TYPED FUNCTION ENTRY (lane P3-F1B FN-METRICS-REST, 2026-12-06; audit-p3-f1b):
the door sequences of bindings/mcls_classify_door.mojo (accuracy_score, confusion_matrix, precision_score /
recall_score / f1_score) and bindings/metrics_exp_cls_door.mojo (the eleven classification metrics of
_metrics_classification.py) moved into core for core/metrics_fn_entry.mojo. ONE BODY: the label step is
core/metrics_fn_labels.mojo (THE core encoder), the programs are the doors' own (core/mcls_classify_run.mojo
`cls_request_run`, `mc_sums_stages`, `mc_count_tail`, `mc_confusion_weighted_stages`; the cluster table's
CLUSTER_OP_CONFUSION / CLUSTER_OP_PRF one-call runs (care-classical 2026-12-08: no GIL in a C call, so not the
Python door's two-phase form); the regression default table's MR_ACCURACY runs), the refusal
words are the doors' (file:line at each op). The Python doors keep their own sequence until the Python pass, which
switches them here.

OUTPUTS (audit-p3-f1b): every op but hamming_loss and matthews_corrcoef MINTS its RESULT (core/metrics_fn_out.mojo):
Python's return in Python's shapes and dtypes (a float rank 0 F64, an int rank 0 I64, an array its rank and dtype,
classification_report's text a TEXT field), and every warning the door raises as a NOTICE in its class and exact
words, in the door's order. hamming_loss and matthews_corrcoef answer one float (`values`) and never warn.

RANKS (audit-p3-f1b): the four arrays' ranks are the request's FI_*_RANK words (the call's `rank_pack`), so an (n, 1)
column of labels is refused as the doors refuse it (`mx_list_labels` / `mc_label_list`) while `mc_i32_1d` takes it.

CARE: per call the label step (module note of core/metrics_fn_labels.mojo), one program run, the RESULT's few small
allocations; nothing per row in this file (every row pass is `fn_mapped`'s parallel one). No state.
"""
from std.memory import bitcast, unsafe_memcpy
from core.member_abi import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.member_convert import member_convert
from core.member_labels import MEMBER_LABELS_TEXT
from core.result_keys import answer_text_key  # lane w7-core: classification_report's dict keys as TEXT key segments
from core.metrics_program_plan import MetricProgramPlan
from core.arena_prog_run import MetricRoute, MetricKeptInputs, metric_slots_run
from core.entry_table import EntryRef
from metrics.metrics_fn_kept import fn_kept_open, fn_kept_lab, fn_kept_raw, fn_kept_input, fn_kept_buffer  # THE KEPT INPUTS
from metrics.metric_lent import metric_check_weights
from metrics.metrics_fn_lent import fn_i32_of, fn_lab_number_of, fn_lab_of  # lane w911: the sides lent on the device
from metrics.mcls_classify_run import (
    cls_request_run, CLS_PRFS, CLS_JACCARD, CLS_BALANCED, CLS_MCC, CLS_MLCM, CLS_COUNT, CLS_KAPPA, CLS_CLR,
    CLS_REPORT, CLS_HEAD_WORDS, mc_sums_stages, mc_count_tail, mc_confusion_weighted_stages,
)
from metrics.metrics_cluster_table import cluster_confusion_run, cluster_prf_run, cluster_slots_run
from metrics.mcls_multilabel_run import MlSetScores, ml_count_run
from metrics.metrics_fn_multilabel import (
    fn_ml_confusion, fn_ml_count, fn_ml_pair, fn_ml_selected, fn_ml_set, fn_ml_warn, fn_pair_multilabel,
)
from metrics.slot_ops import MS_ACCURACY, MS_CONFUSION, MS_PRFS
from metrics.metrics_entry_table import metrics_accuracy_run
from metrics.metrics_fn_labels import (
    FnClasses, FnLab, FnPair, fn_pair_of, fn_selected, fn_order, fn_index_in, fn_mapped, fn_compose,
    fn_pair_codes, fn_pos_label, fn_list_text, fn_given_labels, fn_text_values, fn_refuse_multilabel, fn_label_cols,
    fn_refuse_rank2, FN_INT32_MAX, FN_FLOAT_LABELS,
)
from metrics.metrics_fn_labels import fn_refuse_target_types  # lane owed-core: scikit-learn's continuous words
from metrics.metrics_fn_request import (
    FnAsk, FnWords, FnFloats, fn_route, fn_companion, fn_scalar, fn_zero_division, fn_zd_warns,
    FA_TRUE, FA_PRED, FA_WEIGHTS, FA_OUT0, FA_LABELS, FA_CLUSTER, FA_POS_TEXT, FA_NAMES, FA_R2, FA_WARN_FOR, FI_CAP1,
    FI_N, FI_TRUE_DTYPE, FI_PRED_DTYPE, FI_POS, FI_FORM, FI_AVERAGE, FI_CHOICE, FI_POS_LENGTH, FI_LABELS_DTYPE,
    FI_POS_GIVEN,
    FI_LABELS_COUNT, FI_NAMES_COUNT, FI_NAMES_DTYPE, FI_TRUE_COLS, FI_PRED_COLS, FI_PRED_ROWS, FI_K,
    FI_TRUE_RANK, FI_PRED_RANK, FI_LABELS_RANK, FI_NAMES_RANK,
    FF_PARAM, FF_PARAM2, FF_ZD_NUMBER,
    FN_AVG_NONE, FN_AVG_MICRO, FN_AVG_MACRO, FN_AVG_WEIGHTED, FN_AVG_SAMPLES, FN_AVG_BINARY,
    FN_ACCURACY, FN_CONFUSION, FN_PRECISION, FN_RECALL, FN_F1, FN_BALANCED_ACCURACY, FN_LIKELIHOOD_RATIOS,
    FN_REPORT, FN_KAPPA, FN_FBETA, FN_HAMMING, FN_JACCARD, FN_MATTHEWS, FN_MLCM, FN_PRFS, FN_ZERO_ONE,
)
from metrics.metrics_fn_out import FnOut, FN_NOTICE_USER, FN_NOTICE_UNDEFINED_METRIC
from metrics.metrics_fn_text import fn_py_repr, fn_py_fixed, fn_py_len, fn_rjust

comptime _NAN = bitcast[DType.float64](UInt64(0x7FF8000000000000))
#: The exp doors' zero_division words (`mx_zero_division_value`, metrics_exp_common_unpack.mojo:564-575) and the
#: precision door's weighted route's (`_zero_division_value`, bindings/mcls_classify_door.mojo:488-499: the same).
comptime _ZD_TEXT = "ValueError: zero_division must be 'warn', 0.0, 1.0 or np.nan"
#: The precision door's unweighted words (bindings/mcls_classify_door.mojo:603-607).
comptime _ZD_TEXT_01 = "ValueError: zero_division must be 'warn', 0 or 1"
#: average='samples' of labels in one column, in scikit-learn's words (`multilabel_confusion_matrix`).
comptime _SAMPLES = "ValueError: Samplewise metrics are not available outside of multilabel classification."
#: The two precision routes' average words (mcls_classify_door.mojo:509 the weighted `_set_wise_labels`, :602 the
#: unweighted `_prf`): the schema marks any other value (FF_PARAM2 1.0) and the op refuses it in its route's words.
comptime _AVG_TEXT_SET_WISE = "ValueError: average has to be one of (None, 'micro', 'macro', 'weighted', 'samples', 'binary')"
comptime _AVG_TEXT_01 = "ValueError: average must be 'binary', 'micro', 'macro', 'weighted' or None"
#: zero_division given as None, a bool or a str other than 'warn': the precision rows' schema marks it 2.0 in
#: FF_ZD_NUMBER, refused in the route's words.
comptime _ZD_OTHER = 2.0
#: The words of `_prf_warn` (metrics_exp_cls_door.mojo:232-241) and the weighted precision route (:562-567).
comptime _ILL_TAIL = " is ill-defined and being set to 0.0 in labels with no predicted/true samples. Use `zero_division` parameter to control this behavior."
#: class_likelihood_ratios' replace_undefined_by given as a dict (lane parity-main G01; core/schema/functions/metrics.json
#: its union's {"address": 16} pack, `aux_counts` and `aux_keys`): the values (binary64; 0: not a dict) at address 16,
#: their count in int 16, the text keys joined by "\x1f" at address 17 and their byte count in int 17. Op
#: FN_LIKELIHOOD_RATIOS only: addresses 16-17 are spare (core/metrics_fn_request.mojo) and ints 16-17 (FI_K / FI_BATCH)
#: are packed by no param of that op.
comptime _FA_RUB_DICT = 16
comptime _FA_RUB_KEYS = 17
comptime _FI_RUB_COUNT = 16
comptime _FI_RUB_KEYS = 17
#: precision_recall_fscore_support's warn_for given as an int (1), a float (2) or a bool (3): its union's own pack,
#: int 6 (FI_CAP0, unread by FN_PRFS; lane parity-main G01)
comptime _FI_WARN_FOR_KIND = 6


struct _Head(Movable):
    """The classification entry's result head (CLS_HEAD_WORDS raw arena words; the door's `_ClsHead`)."""
    var words: Array[UInt32, CLS_HEAD_WORDS]

    def __init__(out self):
        self.words = Array[UInt32, CLS_HEAD_WORDS](fill=UInt32(0))

    def address(mut self) -> Int:
        return Int(self.words.unsafe_ptr())

    def i32(self, at: Int) -> Int:
        return Int(bitcast[DType.int32](self.words[at]))

    def i64(self, at: Int) -> Int:
        return Int(bitcast[DType.int64](UInt64(self.words[at]) | (UInt64(self.words[at + 1]) << 32)))

    def f64(self, at: Int) -> Float64:
        return bitcast[DType.float64](UInt64(self.words[at]) | (UInt64(self.words[at + 1]) << 32))


def _run(a: FnWords, q: FnWords, program: Int, t: List[Int32], p: List[Int32], w: Int, labels: Int, k: Int, avg: Int,
         zd: Int, fmode: Int, b2: Float64, wm: Int, mut head: _Head, a0: Int, a1: Int, a2: Int, a3: Int) raises:
    """The door's `_cls_run` without its UNPACK: the classification program (core/mcls_classify_run.mojo
    `cls_request_run`, the body core/metrics_cls_entry.mojo runs) over host codes, on the column's program entry."""
    var n = q[unsafe_offset=FI_N]
    cls_request_run(fn_route(a, q), program, Int(t.unsafe_ptr()), Int(p.unsafe_ptr()), w, n, labels, k, avg, zd,
                    fmode, b2, wm, List[Int](), head.address(), a0, a1, a2, a3)
    _ = len(t)  # read through its address above
    _ = len(p)


def _kept_pair(a: FnWords, q: FnWords, route: MetricRoute, pair: FnPair, var t_table: List[Int32],
               var p_table: List[Int32], mut kept: MetricKeptInputs) raises:
    """THE KEPT LABEL CODES of a pair (metrics/metrics_fn_kept.mojo; `fn_kept_open` answered True): each side's codes
    over its own classes kept under the caller's label buffer (int32 or int64 labels; a TEXT side is not kept, its
    codes go up as before) and the weights in the scope's x_prep cache, entered in `kept` with each side's class ->
    program code table (`t_table` / `p_table`), which the program or the table entry applies first. Nothing is
    entered when neither side is kept (the caller then maps on the host, as outside a scope). A side or weights lent on
    the device (lane w911, `FnPair.lent`) are read from their own slots, in a scope or not. Once per call."""
    var st = fn_kept_lab(route, a[unsafe_offset=FA_TRUE], q[unsafe_offset=FI_TRUE_DTYPE], pair.true)
    var sp = fn_kept_lab(route, a[unsafe_offset=FA_PRED], q[unsafe_offset=FI_PRED_DTYPE], pair.pred)
    if st < 0 and sp < 0 and pair.w >= 0:
        return
    kept.add(Int(pair.true.codes.unsafe_ptr()), st, t_table^)
    kept.add(Int(pair.pred.codes.unsafe_ptr()), sp, p_table^)
    if pair.w != 0:
        kept.add(pair.w, fn_kept_input(route, pair.w, pair.true.n), List[Int32]())


def _run_pair(a: FnWords, q: FnWords, program: Int, pair: FnPair, var t_table: List[Int32], var p_table: List[Int32],
              labels: Int, k: Int, avg: Int, zd: Int, fmode: Int, b2: Float64, wm: Int, mut head: _Head, a0: Int,
              a1: Int, a2: Int, a3: Int) raises:
    """`_run` over the pair's codes mapped through each side's class -> program code table (`t_table` / `p_table`:
    `fn_compose(pair.t_union, rank)`, or `pair.t_union` for the present labels). THE KEPT LABEL CODES (2026-12-17):
    inside the caller-held resident scope on a GPU image (`_kept_pair`), the program reads each side's own codes from
    the scope and maps them itself (core/arena_prog_run.mojo MetricKeptInputs): a second call on the same labels
    uploads nothing. Anywhere else (no scope, the host column, TEXT labels on both sides) the host maps the codes and
    `_run` uploads them, as before: no stage is added and nothing is kept. The same codes reach the stages either way:
    the same bits."""
    var route = fn_route(a, q)
    var n = q[unsafe_offset=FI_N]
    var kept = MetricKeptInputs()
    if pair.lent() or fn_kept_open(route):
        _kept_pair(a, q, route, pair, t_table.copy(), p_table.copy(), kept)
    if not kept.active():
        var t = fn_mapped(pair.true.codes, t_table)
        var p = fn_mapped(pair.pred.codes, p_table)
        _run(a, q, program, t, p, pair.w, labels, k, avg, zd, fmode, b2, wm, head, a0, a1, a2, a3)
        return
    cls_request_run(route.with_kept(kept), program, Int(pair.true.codes.unsafe_ptr()), Int(pair.pred.codes.unsafe_ptr()),
                    pair.w, n, labels, k, avg, zd, fmode, b2, wm, List[Int](), head.address(), a0, a1, a2, a3)
    _ = len(kept.slots)  # the route's run reads it through its address above
    _ = len(pair.true.codes)  # read through their addresses above (a side not kept)
    _ = len(pair.pred.codes)


def _side(a: FnWords, q: FnWords, true: Bool) raises -> FnLab:
    """One label vector of the pair: its rank rule (`mx_list_labels` / `mc_label_list`), then THE core encoder."""
    var name = String("y_true") if true else String("y_pred")
    var dtype = q[unsafe_offset=FI_TRUE_DTYPE] if true else q[unsafe_offset=FI_PRED_DTYPE]
    fn_refuse_rank2(q[unsafe_offset=FI_TRUE_RANK] if true else q[unsafe_offset=FI_PRED_RANK], dtype, name)
    return fn_lab_of(a, q, FA_TRUE if true else FA_PRED, q[unsafe_offset=FI_N] if true else q[unsafe_offset=FI_PRED_ROWS], name)


def _pair(a: FnWords, q: FnWords, caller: String) raises -> FnPair:
    """`mx_pair` / `mc_pair` of the request: the multilabel refusals of both sides first
    (`mx_refuse_multilabel` / `mc_refuse_multilabel`), then each side's rank rule and encoding, then the pair."""
    fn_refuse_multilabel(fn_label_cols(q[unsafe_offset=FI_TRUE_COLS], q[unsafe_offset=FI_TRUE_DTYPE]), "y_true", caller)
    fn_refuse_multilabel(fn_label_cols(q[unsafe_offset=FI_PRED_COLS], q[unsafe_offset=FI_PRED_DTYPE]), "y_pred", caller)
    var true = _side(a, q, True)
    var pred = _side(a, q, False)
    return fn_pair_of(true^, pred^, a[unsafe_offset=FA_WEIGHTS], caller)


def _route_pair(a: FnWords, q: FnWords, caller: String, weighted: Bool) raises -> FnPair:
    """The precision / confusion doors' two pair forms: weighted `mc_pair(..., caller)` (its words name the caller),
    unweighted `mc_classification_pair` (bindings/mcls_classify_door.mojo:144-155: plain words, no weights, no
    multilabel refusal: any 2-D label array, a column included, is refused by `mc_label_list`'s rank rule,
    bindings/mcls_common_unpack.mojo:324-325)."""
    if weighted:
        return _pair(a, q, caller)
    var true = _side(a, q, True)
    var pred = _side(a, q, False)
    return fn_pair_of(true^, pred^, 0, "")


def _present_codes(pair: FnPair, mut t: List[Int32], mut p: List[Int32]):
    """Both sides' rows as indices into `present` (the order `_sums(pair, pair.present)` takes)."""
    t = fn_mapped(pair.true.codes, pair.t_union)
    p = fn_mapped(pair.pred.codes, pair.p_union)


def _labels_rank(q: FnWords) raises:
    """`labels=` is one-dimensional (`mx_list_labels(labels, "labels")`'s rank rule): checked where the door reads
    it (`fn_selected` reads the values)."""
    fn_refuse_rank2(q[unsafe_offset=FI_LABELS_RANK], q[unsafe_offset=FI_LABELS_DTYPE], "labels")


def _chosen(a: FnWords, q: FnWords, pair: FnPair) raises -> FnClasses:
    """`mx_selected(labels, kind, present)` of the request's `labels=`."""
    if a[unsafe_offset=FA_LABELS] != 0:
        _labels_rank(q)
    return fn_selected(a[unsafe_offset=FA_LABELS], q[unsafe_offset=FI_LABELS_DTYPE], q[unsafe_offset=FI_LABELS_COUNT], pair.kind_text(), pair.present)


def _pos(a: FnWords, q: FnWords) -> FnClasses:
    return fn_pos_label(q[unsafe_offset=FI_POS], a[unsafe_offset=FA_POS_TEXT], q[unsafe_offset=FI_POS_LENGTH])


def _pos_given(a: FnWords, q: FnWords) -> Bool:
    # lane AUDIT-W2-CORE: pos_label's none flag (FI_POS_GIVEN), not the FN_NONE sentinel metrics.json no longer packs
    return a[unsafe_offset=FA_POS_TEXT] != 0 or q[unsafe_offset=FI_POS_GIVEN] != 0


def _pos_listed(a: FnWords, q: FnWords) raises -> FnClasses:
    """`mx_list_labels([pos_label], "pos_label")` / `mc_positive`: None is neither an int nor a str."""
    if not _pos_given(a, q):
        raise Error("TypeError: pos_label" + FN_FLOAT_LABELS)
    return _pos(a, q)


def _pos_repr(a: FnWords, q: FnWords) -> String:
    """`repr(pos_label)` (a warning's words): None, the int, or the str's repr."""
    if not _pos_given(a, q):
        return String("None")
    return _pos(a, q).item_text(0, True)


def _avg_repr(avg: Int) -> String:
    """`repr(average)` of the spellings the warning can see."""
    if avg == FN_AVG_NONE:
        return String("None")
    if avg == FN_AVG_MICRO:
        return String("'micro'")
    if avg == FN_AVG_MACRO:
        return String("'macro'")
    if avg == FN_AVG_SAMPLES:
        return String("'samples'")
    return String("'weighted'")


def _epi_avg(avg: Int) -> Int:
    """`_epi_codes`' AVG (metrics_exp_cls_door.mojo:173-183): 0 per label, 1 micro, 3 weighted, 2 the plain mean."""
    if avg == FN_AVG_NONE:
        return 0
    if avg == FN_AVG_MICRO:
        return 1
    if avg == FN_AVG_WEIGHTED:
        return 3
    return 2


def _set_wise(a: FnWords, q: FnWords, pair: FnPair, avg: Int, caller: String, mut res: FnOut) raises -> FnClasses:
    """`_set_wise_labels` (bindings/metrics_exp_cls_door.mojo:191-219; bindings/mcls_classify_door.mojo:502-530 in
    the same words): 'samples' refused, 'binary' the one positive label, otherwise the chosen labels; a pos_label not
    in (None, 1) warns (UserWarning, its exact words, before the run). The average's spelling was checked."""
    if avg == FN_AVG_SAMPLES:
        raise Error(_SAMPLES)
    if avg == FN_AVG_BINARY:
        if pair.present.count() > 2:
            raise Error("ValueError: Target is multiclass but average='binary'. Please choose another "
                        + "average setting, one of [None, 'micro', 'macro', 'weighted'].")
        var pos = _pos_listed(a, q)
        if pos.text != pair.kind_text():
            raise Error("ValueError: pos_label must use the same type as the targets")
        if pair.present.find(pos, 0) < 0 and pair.present.count() >= 2:
            raise Error("ValueError: pos_label=" + pos.item_text(0, False) + " is not a valid label. It should be one of "
                        + fn_list_text(pair.present))
        return pos^
    _pos_unread_notice(a, q, avg, res)
    return _chosen(a, q, pair)


def _pos_unread_notice(a: FnWords, q: FnWords, avg: Int, mut res: FnOut):
    """scikit-learn's UserWarning of a pos_label given with an average that does not read it. Once per call."""
    # `pos_label not in (None, 1)`: True == 1, and a str never equals 1
    var quiet = not _pos_given(a, q) or (a[unsafe_offset=FA_POS_TEXT] == 0 and q[unsafe_offset=FI_POS] == 1)
    if not quiet:
        res.notice(FN_NOTICE_USER, "Note that pos_label (set to " + _pos_repr(a, q) + ") is ignored when average != "
                   + "'binary' (got " + _avg_repr(avg) + "). You may use labels=[pos_label] to specify a single "
                   + "positive class.")


def _beta(f: FnFloats) raises -> Float64:
    """`_check_beta` (metrics_exp_cls_door.mojo:222-225): the schema refused a bool or a non-number."""
    var beta = f[unsafe_offset=FF_PARAM]
    if not (beta >= 0.0):
        raise Error("ValueError: beta should be >=0 in the F-beta score")
    return beta


def _fmode(fb: Float64) -> Int:
    """`_fmode` (metrics_exp_cls_door.mojo:228-229): 0 for an infinite beta (inf - inf is NaN; a NaN beta was
    refused by `_beta`), 1 for beta 0, else 2."""
    return 0 if (fb - fb) != (fb - fb) else (1 if fb == 0 else 2)


def _prf_warn(bad: Int, which: Int, mut res: FnOut):
    """`_prf_warn(bad, warn_for, zero_division)` (metrics_exp_cls_door.mojo:232-241) for a str zero_division: one
    UndefinedMetricWarning per bit of `bad` that `which` (bits 1 precision, 2 recall, 4 f-score: warn_for) names,
    in that order."""
    var names: List[String] = ["Precision", "Recall", "F-score"]
    for i in range(3):  # small-loop(3: the three metric names): fixed
        var bit = 1 << i
        if (bad & bit) != 0 and (which & bit) != 0:
            res.notice(FN_NOTICE_UNDEFINED_METRIC, names[i] + _ILL_TAIL)


def _warn_for_kind(q: FnWords) raises:
    """warn_for given as an int, a float or a bool (metrics.json marks its kind 1 / 2 / 3 in int 6, its own unread
    pack; lane parity-main G01): origin/main's `py_contains(warn_for, name)` (metrics_exp_cls_door.mojo:232) raised
    Python's words at the first warning due; the caller calls this only when one is due. Once per call."""
    var kind = q[unsafe_offset=_FI_WARN_FOR_KIND]
    if kind == 1:
        raise Error("TypeError: argument of type 'int' is not iterable")
    if kind == 2:
        raise Error("TypeError: argument of type 'float' is not iterable")
    if kind == 3:
        raise Error("TypeError: argument of type 'bool' is not iterable")
    if kind == 4:
        # lane wiring-core (parity-main G01 W5): warn_for=None GIVEN (an explicit MOJOLEARN_VALUE_NONE; not given is the
        # default tuple), as origin/main's `py_contains(None, name)` raised at the first warning due
        raise Error("TypeError: argument of type 'NoneType' is not iterable")


def _warn_for(a: FnWords, q: FnWords) -> Int:
    """`py_contains(warn_for, name)` for 'precision' (bit 1), 'recall' (2), 'f-score' (4) (metrics_exp_cls_door.mojo
    :239) over warn_for's lent text (FA_WARN_FOR, its bytes in FI_CAP1): a list of str (MOJOLEARN_VALUE_TEXTS: its
    items joined by "\\x1f") tests each item for equality; one str tests a substring, as Python's `in` on a str. Not
    given: the default ("precision", "recall", "f-score"), all three. Once per call (a few bytes)."""
    var at = a[unsafe_offset=FA_WARN_FOR]
    var length = q[unsafe_offset=FI_CAP1]
    if at == 0:
        return 7
    var text = FnClasses(True)
    text.append_text(at, length)
    var value = text.item_text(0, False)
    var names: List[String] = ["precision", "recall", "f-score"]
    var mask = 0
    var listed = value.find("\x1f") >= 0
    var items = value.split("\x1f")
    for i in range(3):  # small-loop(3: the three metric names): fixed
        var hit = False
        if listed:
            for j in range(len(items)):  # small-loop(warn_for's few items)
                if String(items[j]) == names[i]:
                    hit = True
        else:
            hit = value.find(names[i]) >= 0
        if hit:
            mask |= 1 << i
    return mask


# ---- multilabel targets (metrics/metrics_fn_multilabel.mojo)


def _multilabel_scores(a: FnWords, q: FnWords, jaccard: Bool, which: Int, zd: Int, fmode: Int, b2: Float64, caller: String,
                       mut res: FnOut) raises -> MlSetScores:
    """Precision, recall and F (`which`: bits 1, 2, 4) or Jaccard of a request with several columns of labels, in
    `_check_set_wise_labels`' order: the targets, average='binary', the pos_label nothing reads, `labels`."""
    var avg = q[unsafe_offset=FI_AVERAGE]
    var pair = fn_ml_pair(a, q, caller)
    if avg == FN_AVG_BINARY:
        raise Error("ValueError: Target is multilabel-indicator but average='binary'. Please choose another average "
                    + "setting, one of [None, 'micro', 'macro', 'weighted', 'samples'].")
    _pos_unread_notice(a, q, avg, res)
    var selected = fn_ml_selected(a, q, pair.k)
    var averages: List[Int] = [avg]
    var answers = fn_ml_set(a, q, pair, jaccard, which, averages, selected, zd, fmode, b2)
    var got = answers.pop()
    if avg == FN_AVG_SAMPLES:
        got.labels = pair.n  # (the values a warning's words count: the rows)
    return got^


def _multilabel_one(a: FnWords, q: FnWords, f: FnFloats, metric: Int, zd: Int, fmode: Int, b2: Float64, caller: String,
                    mut res: FnOut) raises:
    """`_multilabel_scores` of one metric (0 precision, 1 recall, 2 F, 3 Jaccard) as the field "score": a float, or with
    average=None one float64 a label; its warning."""
    var avg = q[unsafe_offset=FI_AVERAGE]
    var jaccard = metric == 3
    var place = 0 if jaccard else metric
    var got = _multilabel_scores(a, q, jaccard, 1 << place, zd, fmode, b2, caller, res)
    if (got.warn & (1 << place)) != 0 and fn_zd_warns(f):
        fn_ml_warn(metric, avg, got.labels, res)
    if avg != FN_AVG_NONE:
        res.f64("score", got.values[place])
        return
    res.f64_values("score", got.per, place * got.labels, got.labels)


# ---- precision_recall_fscore_support / fbeta_score (metrics_exp_cls_door.mojo:253-282)


def _prfs(a: FnWords, q: FnWords, f: FnFloats, fbeta_only: Bool) raises -> Int:
    """precision_recall_fscore_support: (precision, recall, fbeta_score, support) per label with average=None (four
    arrays; support int64, float64 with sample_weight), else three floats and Python's None for support (no field);
    fbeta_score its F alone. warn_for: its default only (the schema refuses another value in words)."""
    var caller = String("precision_recall_fscore_support")
    var fb = _beta(f)
    var zd = fn_zero_division(f, True, _ZD_TEXT)
    var avg = q[unsafe_offset=FI_AVERAGE]
    var res = FnOut()
    if fn_pair_multilabel(q):
        if fbeta_only:
            _multilabel_one(a, q, f, 2, zd, _fmode(fb), fb * fb, caller, res)
            return res.mint()
        var got = _multilabel_scores(a, q, False, 7, zd, _fmode(fb), fb * fb, caller, res)
        if fn_zd_warns(f):
            if got.warn != 0:
                _warn_for_kind(q)
            var asked = got.warn & _warn_for(a, q)
            for i in range(3):  # small-loop(3: precision, recall, F): fixed
                if (asked & (1 << i)) != 0:
                    fn_ml_warn(i, avg, got.labels, res)
        if avg != FN_AVG_NONE:
            res.f64("precision", got.values[0])
            res.f64("recall", got.values[1])
            res.f64("fbeta_score", got.values[2])
            return res.mint()
        var m = got.labels
        res.f64_values("precision", got.per, 0, m)
        res.f64_values("recall", got.per, m, m)
        res.f64_values("fbeta_score", got.per, 2 * m, m)
        if got.weighted:
            res.f64_values("support", got.support, 0, m)
        else:
            res.i64_values("support", got.support)
        return res.mint()
    var pair = _pair(a, q, caller)
    var chosen = _set_wise(a, q, pair, avg, caller, res)
    var rank = List[Int32]()
    var order = fn_order(chosen, pair.present, rank)
    var k = chosen.count()
    var weighted = pair.w != 0
    var a0 = 0
    var a1 = 0
    var a2 = 0
    var a3 = 0
    if avg == FN_AVG_NONE:
        if fbeta_only:
            a2 = res.vector("score", MEMBER_F64, k)
        else:
            a0 = res.vector("precision", MEMBER_F64, k)
            a1 = res.vector("recall", MEMBER_F64, k)
            a2 = res.vector("fbeta_score", MEMBER_F64, k)
            a3 = res.vector("support", MEMBER_F64 if weighted else MEMBER_I64, k)
    var head = _Head()
    _run_pair(a, q, CLS_PRFS, pair, fn_compose(pair.t_union, rank), fn_compose(pair.p_union, rank), order.count(), k,
              _epi_avg(avg), zd, _fmode(fb), fb * fb, 0, head, a0, a1, a2, a3)
    if fn_zd_warns(f):
        if not fbeta_only and (head.i32(0) & 7) != 0:
            _warn_for_kind(q)
        # warn_for: fbeta_score's ("f-score",); precision_recall_fscore_support's given one (`_warn_for`)
        _prf_warn(head.i32(0), 4 if fbeta_only else _warn_for(a, q), res)
    if avg != FN_AVG_NONE:
        if fbeta_only:
            res.f64("score", head.f64(6))
        else:
            res.f64("precision", head.f64(2))
            res.f64("recall", head.f64(4))
            res.f64("fbeta_score", head.f64(6))
    return res.mint()


# ---- jaccard_score (metrics_exp_cls_door.mojo:285-307)


def _jaccard(a: FnWords, q: FnWords, f: FnFloats) raises -> Int:
    var caller = String("jaccard_score")
    var zd = fn_zero_division(f, True, _ZD_TEXT)
    var avg = q[unsafe_offset=FI_AVERAGE]
    var res = FnOut()
    if fn_pair_multilabel(q):
        _multilabel_one(a, q, f, 3, zd, 0, 0.0, caller, res)
        return res.mint()
    var pair = _pair(a, q, caller)
    var chosen = _set_wise(a, q, pair, avg, caller, res)
    var k = chosen.count()
    var rank = List[Int32]()
    var order = fn_order(chosen, pair.present, rank)
    var scores = 0
    if avg == FN_AVG_NONE:
        scores = res.vector("score", MEMBER_F64, k)
    var head = _Head()
    _run_pair(a, q, CLS_JACCARD, pair, fn_compose(pair.t_union, rank), fn_compose(pair.p_union, rank), order.count(),
              k, _epi_avg(avg), zd, 0, 0.0, 0, head, scores, 0, 0, 0)
    if head.i32(0) != 0 and fn_zd_warns(f):
        res.notice(FN_NOTICE_UNDEFINED_METRIC, "Jaccard is ill-defined and being set to 0.0 in labels with no true "
                   + "or predicted samples. Use `zero_division` parameter to control this behavior.")
    if avg != FN_AVG_NONE:
        res.f64("score", head.f64(2))
    return res.mint()


# ---- balanced_accuracy_score, matthews_corrcoef, hamming_loss, zero_one_loss (metrics_exp_cls_door.mojo:310-393)


def _present_run(a: FnWords, q: FnWords, caller: String, program: Int, zd: Int,
                 mut head: _Head) raises -> Tuple[Bool, Int]:
    """The pair over its present labels, one program (`_cm_count` / the balanced / matthews door bodies). Answers
    (whether the call is weighted, the present label count)."""
    var pair = _pair(a, q, caller)
    var labels = pair.present.count()
    _run_pair(a, q, program, pair, pair.t_union.copy(), pair.p_union.copy(), labels, labels, 0, zd, 0, 0.0, 0, head,
              0, 0, 0, 0)
    return (pair.w != 0, labels)


def _balanced(a: FnWords, q: FnWords) raises -> Int:
    var head = _Head()
    var got = _present_run(a, q, "balanced_accuracy_score", CLS_BALANCED, 1 if q[unsafe_offset=FI_FORM] != 0 else 0, head)
    var res = FnOut()
    if head.i32(1) != got[1]:
        res.notice(FN_NOTICE_USER, "y_pred contains classes not in y_true")
    res.f64("score", head.f64(2))
    return res.mint()


def _matthews(a: FnWords, q: FnWords) raises -> Int:
    var head = _Head()
    _ = _present_run(a, q, "matthews_corrcoef", CLS_MCC, 0, head)
    if head.i32(0) != 0:
        raise Error("ValueError: math domain error")
    fn_scalar(a, FA_OUT0, head.f64(2))
    return 0


def _hamming(a: FnWords, q: FnWords) raises -> Int:
    if fn_pair_multilabel(q):
        fn_scalar(a, FA_OUT0, fn_ml_count(a, q, "hamming_loss", False).wrong_share)
        return 0
    var head = _Head()
    _ = _present_run(a, q, "hamming_loss", CLS_COUNT, 0, head)
    if head.i32(0) != 0:
        raise Error("ZeroDivisionError: float division by zero")
    fn_scalar(a, FA_OUT0, head.f64(6))
    return 0


def _zero_one(a: FnWords, q: FnWords) raises -> Int:
    """normalize (FI_FORM; a bool only: the schema). normalize=False answers the misclassified count: Python's int
    unweighted (an I64 field), the weighted sum otherwise (a float). Of multilabel targets a row is wrong when any label
    is, and the count is a float, as scikit-learn's is."""
    var res = FnOut()
    if fn_pair_multilabel(q):
        var got = fn_ml_count(a, q, "zero_one_loss", True)
        res.f64("loss", got.wrong_share if FnAsk(a, q).word(FI_FORM) != 0 else got.wrong)
        return res.mint()
    var head = _Head()
    var weighted = _present_run(a, q, "zero_one_loss", CLS_COUNT, 0, head)[0]
    if q[unsafe_offset=FI_FORM] != 0:
        if head.i32(0) != 0:
            raise Error("ZeroDivisionError: " + ("float division by zero" if weighted else "division by zero"))
        res.f64("loss", head.f64(6))
    elif weighted:
        res.f64("loss", head.f64(4))
    else:
        res.i64("loss", head.i32(10))
    return res.mint()


# ---- multilabel_confusion_matrix (metrics_exp_cls_door.mojo:339-356)


def _mlcm(a: FnWords, q: FnWords) raises -> Int:
    """samplewise (FI_FORM): a matrix a row of multilabel targets; refused beside labels in one column."""
    var samplewise = FnAsk(a, q).word(FI_FORM) != 0
    if fn_pair_multilabel(q):
        var out = FnOut()
        fn_ml_confusion(a, q, "multilabel_confusion_matrix", samplewise, out)
        return out.mint()
    if samplewise:
        raise Error(_SAMPLES)
    var pair = _pair(a, q, "multilabel_confusion_matrix")
    var chosen = _chosen(a, q, pair)
    var k = chosen.count()
    var rank = List[Int32]()
    var order = fn_order(chosen, pair.present, rank)
    var res = FnOut()
    var matrix = res.cube("matrix", MEMBER_F64 if pair.w != 0 else MEMBER_I64, k, 2, 2)
    var head = _Head()
    _run_pair(a, q, CLS_MLCM, pair, fn_compose(pair.t_union, rank), fn_compose(pair.p_union, rank), order.count(), k,
              0, 0, 0, 0.0, 0, head, matrix, 0, 0, 0)
    return res.mint()


# ---- cohen_kappa_score (metrics_exp_cls_door.mojo:403-442)


def _kappa(a: FnWords, q: FnWords, f: FnFloats) raises -> Int:
    """weights (FI_CHOICE: 0 None, 1 'linear', 2 'quadratic'; the schema refused other values in the door's words
    before any label is read), replace_undefined_by (FF_PARAM, a real in [-1, 1] or nan: the answer when kappa is
    undefined)."""
    var wm = q[unsafe_offset=FI_CHOICE]
    var pair = _pair(a, q, "cohen_kappa_score")
    var chosen = _chosen(a, q, pair)
    var in_y1 = False
    for j in range(chosen.count()):  # small-loop(the chosen labels: one of y1's classes)
        if pair.true.classes.text == chosen.text and pair.true.classes.find(chosen, j) >= 0:
            in_y1 = True
            break
    if not in_y1:
        raise Error("ValueError: At least one label in `labels` must be present in `y1` (even though "
                    + "`cohen_kappa_score` is otherwise agnostic to the order of `y1` and `y2`).")
    var k = chosen.count()
    if k > 4096:
        raise Error("ValueError: mojolearn metrics: at most 4096 labels in a confusion matrix")
    # the codes in `chosen`'s order, -1 for a label outside it (`mx_codes`)
    var rank = fn_index_in(chosen, pair.present)
    var head = _Head()
    _run_pair(a, q, CLS_KAPPA, pair, fn_compose(pair.t_union, rank), fn_compose(pair.p_union, rank), k, k, 0, 0, 0,
              0.0, wm, head, 0, 0, 0, 0)
    var flags = head.i32(0)
    var res = FnOut()
    # w2-core-b: an undefined kappa answers replace_undefined_by itself, a float (NaN its default), as scikit-learn
    # returns it; the core admits only a real in [-1, 1] or nan for it (core/member_schema.mojo `undefined_any`), so
    # no adapter stands its caller's object in (was the EXPLICIT ABSENT answer here for a NaN, which Go read as 0 and
    # Rust / Julia as no score: core10.cohen_kappa_replace_undefined_by_text)
    var replace = f[unsafe_offset=FF_PARAM]
    if flags & 1:
        res.notice(FN_NOTICE_UNDEFINED_METRIC, "`y2` contains no labels that are present in both `y1` and `labels`.")
        res.f64("score", replace)
    elif flags & 2:
        res.notice(FN_NOTICE_UNDEFINED_METRIC, "`y1`, `y2` and `labels` have only one label in common.")
        res.f64("score", replace)
    else:
        res.f64("score", head.f64(2))
    return res.mint()


# ---- class_likelihood_ratios (metrics_exp_cls_door.mojo:453-517)


def _likelihood_ratios(a: FnWords, q: FnWords, f: FnFloats) raises -> Int:
    """replace_undefined_by: a number (FF_PARAM: np.nan or 1.0, the replacement of both ratios), or a dict
    {'LR+': v1, 'LR-': v2} (lent with its keys, _FA_RUB_DICT / _FA_RUB_KEYS: lane parity-main G01);
    the door's "replace_undefined_by must be np.nan, 1.0 or a dict" for any other number is checked here, after the
    pair, in the door's order."""
    var pair = _pair(a, q, "class_likelihood_ratios")
    if pair.present.count() > 2:
        raise Error("ValueError: class_likelihood_ratios only supports binary classification problems, "
                    + "got targets of type: multiclass")
    var r = f[unsafe_offset=FF_PARAM]
    var r_pos = r
    var r_neg = r
    if a[unsafe_offset=_FA_RUB_DICT] != 0:
        # a dict {'LR+': v1, 'LR-': v2} (lane parity-main G01: origin/main metrics_exp_cls_door.mojo:474-486 served
        # it; the schema lends its values at _FA_RUB_DICT, their count in _FI_RUB_COUNT, its text keys joined by
        # "\x1f" at _FA_RUB_KEYS, their bytes in _FI_RUB_KEYS): exactly the two keys, LR+ in [1, inf] or NaN, LR- in
        # [0, 1] or NaN, else the door's words. Once per call (two items).
        var count = q[unsafe_offset=_FI_RUB_COUNT]
        var values = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=_FA_RUB_DICT])
        var at_pos = -1
        var at_neg = -1
        if count > 0 and a[unsafe_offset=_FA_RUB_KEYS] != 0:
            var keys = FnClasses(True)
            keys.append_text(a[unsafe_offset=_FA_RUB_KEYS], q[unsafe_offset=_FI_RUB_KEYS])
            var joined = keys.item_text(0, False)
            var names = joined.split("\x1f")
            for i in range(min(count, len(names))):  # small-loop(the dict's few keys)
                var name = String(names[i])
                if name == "LR+":
                    at_pos = i
                elif name == "LR-":
                    at_neg = i
        var pos = values[unsafe_offset=at_pos] if at_pos >= 0 else 0.0
        var neg = values[unsafe_offset=at_neg] if at_neg >= 0 else 0.0
        if (count != 2 or at_pos < 0 or at_neg < 0 or not (pos != pos or pos >= 1.0)
                or not (neg != neg or (neg >= 0.0 and neg <= 1.0))):
            raise Error("ValueError: The dictionary passed as `replace_undefined_by` needs to be in the form "
                        + "`{'LR+': `value_1`, 'LR-': `value_2`}`")
        r_pos = pos
        r_neg = neg
    elif not (r != r or r == 1.0):
        raise Error("ValueError: replace_undefined_by must be np.nan, 1.0 or a dict")
    var chosen = _chosen(a, q, pair)
    if chosen.count() == 1:
        var unused = List[Int32]()
        chosen = fn_order(chosen, pair.present, unused)
    var k = chosen.count()
    if k > 4096:
        raise Error("ValueError: mojolearn metrics: at most 4096 labels in a confusion matrix")
    if k != 2:
        raise Error("ValueError: class_likelihood_ratios needs a 2 x 2 confusion matrix")
    var rank = fn_index_in(chosen, pair.present)
    var head = _Head()
    _run_pair(a, q, CLS_CLR, pair, fn_compose(pair.t_union, rank), fn_compose(pair.p_union, rank), k, k, 0, 0, 0,
              0.0, 0, head, 0, 0, 0, 0)
    var flags = head.i32(0)
    var res = FnOut()
    if flags & 1:
        res.notice(FN_NOTICE_UNDEFINED_METRIC, "No samples of the positive class are present in `y_true`.")
        res.f64("positive_likelihood_ratio", _NAN)
        res.f64("negative_likelihood_ratio", _NAN)
        return res.mint()
    var lr_pos = head.f64(2)
    var lr_neg = head.f64(4)
    if flags & 2:
        res.notice(FN_NOTICE_UNDEFINED_METRIC, "`positive_likelihood_ratio` is ill-defined and set to `np.nan`.")
        lr_pos = r_pos
    if flags & 4:
        res.notice(FN_NOTICE_UNDEFINED_METRIC, "`negative_likelihood_ratio` is ill-defined and set to `np.nan`.")
        lr_neg = r_neg
    res.f64("positive_likelihood_ratio", lr_pos)
    res.f64("negative_likelihood_ratio", lr_neg)
    return res.mint()


# ---- classification_report (metrics_exp_cls_door.mojo:531-633)


def _report_row(name: String, width: Int, p: Float64, r: Float64, f: Float64, support: String, digits: Int) -> String:
    """`"{:>{width}s}  {:>9.{digits}f} {:>9.{digits}f} {:>9.{digits}f} {:>9}\\n".format(name, p, r, f, support)`."""
    return (fn_rjust(name, width) + "  " + fn_rjust(fn_py_fixed(p, digits), 9) + " "
            + fn_rjust(fn_py_fixed(r, digits), 9) + " " + fn_rjust(fn_py_fixed(f, digits), 9) + " "
            + fn_rjust(support, 9) + "\n")


def _report_dict_row(mut res: FnOut, key: String, p: Float64, r: Float64, f: Float64, support: Float64, weighted: Bool):
    """One row of the output_dict form under `key`: precision / recall / f1-score / support (Python's int unweighted, a float
    weighted)."""
    var at = String("report.") + key + "."
    res.f64(at + "precision", p)
    res.f64(at + "recall", r)
    res.f64(at + "f1-score", f)
    if weighted:
        res.f64(at + "support", support)
    else:
        res.i64(at + "support", Int(support))


def _support_text(support: Float64, weighted: Bool) -> String:
    """A support as the text report prints it: a count, or (weighted) a float."""
    return fn_py_repr(support) if weighted else String(Int(support))


def _report(a: FnWords, q: FnWords, f: FnFloats) raises -> Int:
    """classification_report, in the door's order: both sides encoded (`mx_resident_lab`), labels and target_names
    read (flattened: their refusals come later, at `mx_selected`), target_names' count, zero_division, the pair
    (lengths, kind, INT32 bound, weights), the chosen labels (`_set_wise_labels(None, labels, 1)`: the labels'
    refusals), one program, the answer (`_report_answer`). Multilabel targets: `_report_multilabel`."""
    var ask = FnAsk(a, q)
    var res = FnOut()
    _report_vectors(ask)
    if fn_pair_multilabel(q):
        return _report_multilabel(a, q, f, res^)
    # `metric_resident_labels` / `mx_resident_lab` (mx_encode: its rank rule, no multilabel refusal), both sides
    var t0 = _side(a, q, True)
    var p0 = _side(a, q, False)
    var labels_given = ask.at(FA_LABELS) != 0
    if ask.at(FA_NAMES) != 0:
        # (the chosen labels as given: their refusals come at `fn_selected` below)
        _report_names_count(ask, ask.word(FI_LABELS_COUNT) if labels_given else fn_union_count(t0, p0), res)
    var zd = fn_zero_division(f, True, _ZD_TEXT)
    var pair = fn_pair_of(t0^, p0^, ask.at(FA_WEIGHTS), "precision_recall_fscore_support")
    # `_set_wise_labels(pair, None, chosen, 1, ...)`: pos_label 1 never warns; labels read (their refusals) here
    var sel = fn_selected(ask.at(FA_LABELS), ask.word(FI_LABELS_DTYPE), ask.word(FI_LABELS_COUNT), pair.kind_text(), pair.present)
    var micro_is_accuracy = True
    if labels_given:
        # `set(chosen).issuperset(present)` over the (now admitted) chosen labels
        var count = 0
        if sel.text == pair.present.text:
            var seen = List[Bool](length=max(pair.present.count(), 1), fill=False)
            for j in range(sel.count()):  # small-loop(the chosen labels: their places among the present)
                var at = pair.present.find(sel, j)
                if at >= 0 and not seen[at]:
                    seen[at] = True
                    count += 1
        micro_is_accuracy = count == pair.present.count()
    var rank = List[Int32]()
    var order = fn_order(sel, pair.present, rank)
    var k = sel.count()
    var weighted = pair.w != 0
    var per = List[Float64](length=max(3 * k, 1), fill=0.0)
    var sup = List[Float64](length=max(k, 1), fill=0.0)
    var sup_i = List[Int64](length=max(k, 1), fill=Int64(0))
    var ap = Int(per.unsafe_ptr())
    var ar = ap + 8 * k
    var af = ap + 16 * k
    var asup = Int(sup.unsafe_ptr()) if weighted else Int(sup_i.unsafe_ptr())
    var head = _Head()
    _run_pair(a, q, CLS_REPORT, pair, fn_compose(pair.t_union, rank), fn_compose(pair.p_union, rank), order.count(),
              k, 0, zd, 2, 1.0, 0, head, ap, ar, af, asup)
    var warns = fn_zd_warns(f)
    # `_prf_warn` per label, then the accuracy row's (micro) when it is the accuracy row, then each average row's
    if warns:
        # the accuracy row's (micro) warnings come next whether it is printed as accuracy or as 'micro avg'
        _prf_warn(head.i32(0), 7, res)
        _prf_warn(head.i32(8), 7, res)
        _prf_warn(head.i32(16), 7, res)
        _prf_warn(head.i32(24), 7, res)
    if not weighted:
        for i in range(k):  # small-loop(the report's label rows: their counts)
            sup[i] = Float64(Int(sup_i[i]))
    var rows = _ReportRows(_report_names(ask, sel), per^, sup^, weighted)
    rows.total = head.f64(32) if weighted else Float64(head.i64(32))
    rows.accuracy = micro_is_accuracy
    for i in range(1, 4):  # small-loop(3: micro, macro, weighted): fixed
        for j in range(3):  # small-loop(3: precision, recall, F): fixed
            rows.averages.append(head.f64(8 * i + 2 + 2 * j))
    _ = len(sup_i)  # read through its address above
    return _report_answer(ask, rows, res^)


struct _ReportRows(Movable):
    """What a report shows: a name, precision, recall, F (`per`: k each, in that order) and support a label; the averages'
    three values (micro, macro, weighted and, of multilabel targets, samples); the supports' total. `weighted`: supports are
    weights (floats), else counts. `accuracy`: the micro average is the accuracy and is shown as it."""
    var names: FnClasses
    var per: List[Float64]
    var support: List[Float64]
    var averages: List[Float64]
    var total: Float64
    var weighted: Bool
    var accuracy: Bool

    def __init__(out self, var names: FnClasses, var per: List[Float64], var support: List[Float64], weighted: Bool):
        self.names = names^
        self.per = per^
        self.support = support^
        self.averages = List[Float64]()
        self.total = 0.0
        self.weighted = weighted
        self.accuracy = False


def _report_vectors(ask: FnAsk) raises:
    """labels / target_names are one vector of values, in every language; a matrix is refused in words."""
    if ask.at(FA_LABELS) != 0 and ask.word(FI_LABELS_RANK) == 2 and ask.word(FI_LABELS_DTYPE) != MEMBER_LABELS_TEXT:
        raise Error("TypeError: mojolearn core C API: classification_report(): labels is given as one vector of "
                    + "labels, not a matrix")
    if ask.at(FA_NAMES) != 0 and ask.word(FI_NAMES_RANK) == 2 and ask.word(FI_NAMES_DTYPE) != MEMBER_LABELS_TEXT:
        raise Error("TypeError: mojolearn core C API: classification_report(): target_names is given as one vector "
                    + "of names, not a matrix")


def _report_names_count(ask: FnAsk, rows: Int, mut res: FnOut) raises:
    """target_names against the report's `rows` labels: another count is refused, or, beside `labels`, warned of (the
    report then shows as many rows as the shorter has)."""
    var names = ask.word(FI_NAMES_COUNT)
    if ask.at(FA_NAMES) == 0 or names == rows:
        return
    if ask.at(FA_LABELS) != 0:
        res.notice(FN_NOTICE_USER, "labels size, " + String(rows) + ", does not match size of target_names, "
                   + String(names))
        return
    raise Error("ValueError: Number of classes, " + String(rows) + ", does not match size of target_names, "
                + String(names) + ". Try specifying the labels parameter")


def _report_names(ask: FnAsk, sel: FnClasses) raises -> FnClasses:
    """The rows' names: target_names (TEXT values as given, numbers as str(number)), else str(label) of the labels `sel`."""
    if ask.at(FA_NAMES) != 0:
        var dtype = ask.word(FI_NAMES_DTYPE)
        var count = ask.word(FI_NAMES_COUNT)
        if dtype == MEMBER_LABELS_TEXT:
            return fn_text_values(ask.at(FA_NAMES), count)
        if dtype == MEMBER_F32 or dtype == MEMBER_F64:
            # str(v) of ndarray.tolist's Python floats (a float32 widened first)
            var values = List[Float64](length=max(count, 1), fill=0.0)
            member_convert(ask.at(FA_NAMES), dtype, 1, Int(values.unsafe_ptr()), MEMBER_F64, count, 1, False)
            var names = FnClasses(True)
            for i in range(count):  # small-loop(the caller's target names)
                _append_name(names, fn_py_repr(values[i]))
            return names^
        return _names_of(fn_given_labels(ask.at(FA_NAMES), dtype, count, "target_names"))
    return _names_of(sel)


def _append_name(mut names: FnClasses, name: String):
    names.append_text(Int(name.unsafe_ptr()), name.byte_length())
    _ = name.byte_length()  # read through its address above


def _names_of(labels: FnClasses) -> FnClasses:
    """str(label) of each label."""
    var names = FnClasses(True)
    for i in range(labels.count()):  # small-loop(the labels a report shows)
        _append_name(names, labels.item_text(i, False))
    return names^


def _report_multilabel(a: FnWords, q: FnWords, f: FnFloats, var res: FnOut) raises -> Int:
    """The report of multilabel targets: a row a label, then the micro, macro, weighted and samples averages, all of one
    program; each average's warnings, in scikit-learn's order."""
    var ask = FnAsk(a, q)
    var zd = fn_zero_division(f, True, _ZD_TEXT)
    var pair = fn_ml_pair(a, q, "precision_recall_fscore_support")
    var selected = fn_ml_selected(a, q, pair.k)
    var m = len(selected) if len(selected) > 0 else pair.k
    _report_names_count(ask, m, res)
    var labels = FnClasses(False)
    for j in range(m):  # small-loop(the labels the report shows: their column numbers)
        labels.append_int(Int64(Int(selected[j])) if len(selected) > 0 else Int64(j))
    var averages: List[Int] = [FN_AVG_NONE, FN_AVG_MICRO, FN_AVG_MACRO, FN_AVG_WEIGHTED, FN_AVG_SAMPLES]
    var got = fn_ml_set(a, q, pair, False, 7, averages, selected, zd, 2, 1.0)
    var rows = _ReportRows(_report_names(ask, labels), got[0].per.copy(), got[0].support.copy(), got[0].weighted)
    for j in range(m):  # small-loop(the labels: the total of their supports)
        rows.total += rows.support[j]
    for i in range(len(averages)):  # small-loop(5: the labels' own row and the four averages): fixed
        for j in range(3):  # small-loop(3: precision, recall, F): fixed
            if (got[i].warn & (1 << j)) != 0 and fn_zd_warns(f):
                fn_ml_warn(j, averages[i], pair.n if averages[i] == FN_AVG_SAMPLES else m, res)
            if averages[i] != FN_AVG_NONE:
                rows.averages.append(got[i].values[j])
    return _report_answer(ask, rows, res^)


def _report_answer(ask: FnAsk, rows: _ReportRows, var res: FnOut) raises -> Int:
    """The report as its text, or (output_dict: FI_FORM) as scikit-learn's dict."""
    var k = len(rows.support)
    var shown = min(k, rows.names.count())
    var heads: List[String] = ["micro avg", "macro avg", "weighted avg", "samples avg"]
    if ask.word(FI_FORM) != 0:
        # output_dict=True (lane w7-core): scikit-learn's dict ITSELF, as the output "report" nested in the one dotted
        # grammar every adapter's nested reader reads (core/result_store.mojo THE NESTING OF A DOTTED RESULT, the form
        # get_params and the per-key results use): "report.<row key>.precision" / ".recall" / ".f1-score" /
        # ".support" per row label (its key written as a TEXT key segment, core/result_keys.mojo: str(label) "0" is
        # the text "0", never an integer key), then "report.accuracy" (a float) or the "micro avg" row, then the
        # "macro avg" and "weighted avg" rows, in the dict's order. Was flat outputs (precision .. support_total) no
        # adapter could name back into the dict. A key given twice (repeated target_names) keeps its LAST row, as the
        # dict comprehension does. Once per call: k rows of four rank-0 fields.
        for i in range(shown):  # small-loop(the report's label rows)
            var key = rows.names.item_text(i, False)
            var later = False
            for j in range(i + 1, shown):  # small-loop(the later row keys: a repeated key keeps its last row)
                if rows.names.item_text(j, False) == key:
                    later = True
                    break
            if later:
                continue
            _report_dict_row(res, answer_text_key(key), rows.per[i], rows.per[k + i], rows.per[2 * k + i], rows.support[i],
                             rows.weighted)
        for i in range(len(rows.averages) // 3):  # small-loop(the averages: at most four)
            if i == 0 and rows.accuracy:
                res.f64("report.accuracy", rows.averages[0])
                continue
            _report_dict_row(res, heads[i], rows.averages[3 * i], rows.averages[3 * i + 1], rows.averages[3 * i + 2],
                             rows.total, rows.weighted)
        return res.mint()
    # the text (metrics_exp_cls_door.mojo:615-633): width = max(len(names) + [12, digits])
    var digits = ask.word(FI_K)
    if digits < 0:
        raise Error("ValueError: Format specifier missing precision")
    var width = max(12, digits)
    for i in range(rows.names.count()):  # small-loop(the report's row names)
        width = max(width, fn_py_len(rows.names.item_text(i, False)))
    var total = _support_text(rows.total, rows.weighted)
    var text = (fn_rjust(String(""), width) + "  " + fn_rjust(String("precision"), 9) + " "
                + fn_rjust(String("recall"), 9) + " " + fn_rjust(String("f1-score"), 9) + " "
                + fn_rjust(String("support"), 9) + "\n\n")
    for i in range(shown):  # small-loop(the report's label rows: zip(names, ...))
        text += _report_row(rows.names.item_text(i, False), width, rows.per[i], rows.per[k + i], rows.per[2 * k + i],
                            _support_text(rows.support[i], rows.weighted), digits)
    text += "\n"
    for i in range(len(rows.averages) // 3):  # small-loop(the averages: at most four)
        if i == 0 and rows.accuracy:
            # "{:>{width}s}  {:>9.{digits}} {:>9.{digits}} {:>9.{digits}f} {:>9}\n": "" cut to nothing, padded
            text += (fn_rjust(String("accuracy"), width) + "  " + fn_rjust(String(""), 9) + " " + fn_rjust(String(""), 9)
                     + " " + fn_rjust(fn_py_fixed(rows.averages[0], digits), 9) + " " + fn_rjust(total, 9) + "\n")
            continue
        text += _report_row(heads[i], width, rows.averages[3 * i], rows.averages[3 * i + 1], rows.averages[3 * i + 2], total,
                            digits)
    res.text("report", text)
    return res.mint()


def fn_union_count(t: FnLab, p: FnLab) -> Int:
    """`len(sorted(set(a) | set(b)))` of two encoded vectors' classes (a str never equals an int)."""
    if t.classes.text != p.classes.text:
        return t.classes.count() + p.classes.count()
    var count = t.classes.count()
    for j in range(p.classes.count()):  # small-loop(the second side's classes)
        if t.classes.find(p.classes, j) < 0:
            count += 1
    return count


# ---- accuracy_score (bindings/mcls_classify_door.mojo:190-253)


def _weighted_share(a: FnWords, q: FnWords, kept: MetricKeptInputs, t: Int, p: Int, w: Int, n: Int) raises -> Float64:
    """The share of the weights that lies on the rows whose int32 labels are equal: the COUNT program every score and the
    multilabel accuracy run (its weights summed in binary64), a row of one label."""
    return ml_count_run(fn_route(a, q).with_kept(kept), True, t, p, w, n, 1, 1).right_share


def _accuracy(a: FnWords, q: FnWords) raises -> Int:
    """normalize (FI_FORM; a bool only: the schema). True: the R^2 table's MR_ACCURACY, or with weights `_weighted_share`, over
    the raw int32 labels (`mc_i32_1d` each side, then `_pair_1d`'s length words; `metrics_accuracy_two_phase`'s body,
    core/metrics_entry_table.mojo): a float; False: the COUNT program over the pair's present labels
    (`accuracy_count`, `mc_pair`'s words): Python's int unweighted (an I64 field), the weighted sum otherwise."""
    var n = q[unsafe_offset=FI_N]
    var res = FnOut()
    if fn_pair_multilabel(q):
        # subset accuracy: a row is right when every label is; the count too is a float, as scikit-learn's is
        var got = fn_ml_count(a, q, "accuracy_score", True)
        res.f64("score", got.right_share if FnAsk(a, q).word(FI_FORM) != 0 else got.right)
        return res.mint()
    var td = q[unsafe_offset=FI_TRUE_DTYPE]
    var pd = q[unsafe_offset=FI_PRED_DTYPE]
    if td == MEMBER_F32 or td == MEMBER_F64 or pd == MEMBER_F32 or pd == MEMBER_F64:
        return _accuracy_float(a, q)  # two compares for every other call (lane fix-round2)
    if q[unsafe_offset=FI_FORM] == 0:
        var pair = _pair(a, q, "accuracy_score")
        _accuracy_count(a, q, pair, True, res)
        return res.mint()
    if td == MEMBER_LABELS_TEXT or pd == MEMBER_LABELS_TEXT:
        return _accuracy_text_fraction(a, q)  # two compares per call, nothing per row (audit r8-jrlo)
    var held_t = List[Int32]()
    var held_p = List[Int32]()
    var kept = MetricKeptInputs()
    var ta = fn_i32_of(a, q, FA_TRUE, n, 1, "y_true", held_t, kept)  # (a vector or one column: the matrices went above)
    var pa = fn_i32_of(a, q, FA_PRED, q[unsafe_offset=FI_PRED_ROWS], 1, "y_pred", held_p, kept)
    if q[unsafe_offset=FI_PRED_ROWS] != n:
        # `mc_pair_check(yt, yp, "y_true", "y_pred")` (bindings/mcls_common_unpack.mojo:747-753)
        raise Error("ValueError: mojolearn metrics: y_true has " + String(n) + " entries and y_pred has " + String(q[unsafe_offset=FI_PRED_ROWS])
                    + "; they must be the same length")
    var weighted = a[unsafe_offset=FA_WEIGHTS] != 0
    if weighted:
        metric_check_weights(a[unsafe_offset=FA_WEIGHTS], n, "accuracy_score")
    # THE KEPT INPUTS (2026-12-17, metrics/metrics_fn_kept.mojo): inside the caller-held resident scope on a GPU image,
    # each side's int32 words (the caller's int32 buffer, or int64 labels' narrowed copy kept under the caller's
    # buffer) and the weights stay in the scope, read by the weighted count's program, or by the device-input form of
    # MR_ACCURACY (the cluster table's CLUSTER_OP_SLOTS, MS_ACCURACY: the same kernel on the same words); else the
    # table's host-input form, as before. A side or weights lent on the device (lane w911) are read from their own slots
    var route = fn_route(a, q)
    var keeping = fn_kept_open(route)
    if keeping:
        if ta > 0:
            kept.add(ta, fn_kept_raw(route, a[unsafe_offset=FA_TRUE], td, ta, n), List[Int32]())
        if pa > 0:
            kept.add(pa, fn_kept_raw(route, a[unsafe_offset=FA_PRED], pd, pa, n), List[Int32]())
    if weighted:
        fn_kept_buffer(route, keeping and kept.active(), a[unsafe_offset=FA_WEIGHTS], n, kept)
    var value: Float64
    if weighted:
        value = _weighted_share(a, q, kept, ta, pa, a[unsafe_offset=FA_WEIGHTS], n)
        _ = len(kept.slots)
    elif kept.active():
        var values = List[Float64]()
        var addrs: List[Int] = [ta, pa]
        var ints: List[Int] = [n]
        _ = cluster_slots_run(fn_companion(a, FA_CLUSTER, "cluster label-pair table"),
                              MS_ACCURACY, kept, addrs, ints, List[Float64](), List[Int](), values)
        _ = len(kept.slots)
        value = values[0]
    else:
        var entry = fn_companion(a, FA_R2, "regression default table")
        # care-classical (2026-12-08): the one-call MR_ACCURACY. The two-phase form
        # (MR_ACC_LOAD, MR_ON_LOADED, MR_FREE) exists only so the Python door copies with the GIL held; a C call
        # holds no GIL, so it paid a heap handle and two more entry calls per call for nothing. The same body and
        # copies (same bits).
        value = metrics_accuracy_run(entry, False, ta, pa, 0, n)
    _ = len(held_t)  # read through its address above
    _ = len(held_p)
    res.f64("score", value)
    return res.mint()


def _accuracy_text_fraction(a: FnWords, q: FnWords) raises -> Int:
    """accuracy_score of TEXT labels with normalize=True (audit r8-jrlo, 2026-12-10; scikit-learn serves it: the
    fraction of rows whose labels are equal, a float64; the int32 path refused text "must be an integer label array").
    The pair as the COUNT form takes it (`_pair`: the multilabel refusals, each side's rank rule and THE core encoder,
    the lengths, the label-type check, the weights), the union codes (`_present_codes`: equal codes exactly where the
    labels are equal), then `_accuracy_of_codes` over them on the call's column, as `_accuracy_float`'s normalize=True. Once per call: two encoder passes, a merge of the class lists, two row passes."""
    var n = q[unsafe_offset=FI_N]
    if n == 0:
        raise Error("ValueError: mojolearn metrics: y_true is empty")
    if q[unsafe_offset=FI_PRED_ROWS] == 0:
        raise Error("ValueError: mojolearn metrics: y_pred is empty")
    if q[unsafe_offset=FI_PRED_ROWS] != n:
        # normalize=True's length words (`mc_pair_check`, as the integer path and the schema's mismatch_text)
        raise Error("ValueError: mojolearn metrics: y_true has " + String(n) + " entries and y_pred has "
                    + String(q[unsafe_offset=FI_PRED_ROWS]) + "; they must be the same length")
    var pair = _pair(a, q, "accuracy_score")
    var res = FnOut()
    res.f64("score", _accuracy_of_codes(a, q, pair))
    return res.mint()


def _accuracy_of_codes(a: FnWords, q: FnWords, pair: FnPair) raises -> Float64:
    """The fraction of rows whose labels are equal, over the pair's union codes: the R^2 table's MR_ACCURACY, or for a side or
    weights lent on the device (lane w911) its device-input form (the same kernel), each side's codes mapped into the union
    on the device; with weights the fraction of the weights (`_weighted_share`). Once per call."""
    var n = pair.true.n
    var weighted = pair.w != 0
    if pair.lent():
        var kept = MetricKeptInputs()
        _kept_pair(a, q, fn_route(a, q), pair, pair.t_union.copy(), pair.p_union.copy(), kept)
        var addrs: List[Int] = [Int(pair.true.codes.unsafe_ptr()), Int(pair.pred.codes.unsafe_ptr())]
        var values = List[Float64]()
        if weighted:
            values.append(_weighted_share(a, q, kept, addrs[0], addrs[1], pair.w, n))
        else:
            var ints: List[Int] = [n]
            _ = cluster_slots_run(fn_companion(a, FA_CLUSTER, "cluster label-pair table"),
                                  MS_ACCURACY, kept, addrs, ints, List[Float64](), List[Int](), values)
        _ = len(kept.slots)
        _ = len(pair.true.codes)  # read through their addresses above (a host side's)
        _ = len(pair.pred.codes)
        return values[0]
    var t = List[Int32]()
    var p = List[Int32]()
    _present_codes(pair, t, p)
    var value: Float64
    if weighted:
        value = _weighted_share(a, q, MetricKeptInputs(), Int(t.unsafe_ptr()), Int(p.unsafe_ptr()), pair.w, n)
    else:
        value = metrics_accuracy_run(fn_companion(a, FA_R2, "regression default table"), False, Int(t.unsafe_ptr()),
                                     Int(p.unsafe_ptr()), 0, n)
    _ = len(t)  # read through its address above
    _ = len(p)
    return value


def _accuracy_count(a: FnWords, q: FnWords, pair: FnPair, int_count: Bool, mut res: FnOut) raises:
    """normalize=False: the COUNT program over the pair's present labels (`accuracy_count`): the matches, Python's int
    unweighted (`int_count`: an I64 field) or a float64 (float labels: scikit-learn's float), the weighted sum
    otherwise. (lane fix-round2: the body moved here unchanged from `_accuracy` so the float labels run the same
    program; one call more per accuracy_score call, nothing per row.) THE KEPT LABEL CODES (`_run_pair`): integer
    labels (`int_count`) inside the caller-held resident scope on a GPU image keep each side's own codes under the
    caller's label buffer and map them in the program; float labels (their codes are the float order's) never."""
    var n = q[unsafe_offset=FI_N]
    var labels = pair.present.count()
    var weighted = pair.w != 0
    var route = fn_route(a, q)
    var kept = MetricKeptInputs()
    if pair.lent() or (int_count and fn_kept_open(route)):
        _kept_pair(a, q, route, pair, pair.t_union.copy(), pair.p_union.copy(), kept)
    var t = List[Int32]()
    var p = List[Int32]()
    var addresses = List[Int](capacity=3)
    if kept.active():
        addresses.append(Int(pair.true.codes.unsafe_ptr()))
        addresses.append(Int(pair.pred.codes.unsafe_ptr()))
    else:
        _present_codes(pair, t, p)
        addresses.append(Int(t.unsafe_ptr()))
        addresses.append(Int(p.unsafe_ptr()))
    var plan = MetricProgramPlan()
    var s = mc_sums_stages(plan, n, labels, weighted)
    var tail = mc_count_tail(plan, s, labels)
    var sizes: List[Int] = [n, n]
    if weighted:
        addresses.append(pair.w)
        sizes.append(n)
    var arena = metric_slots_run(route.with_kept(kept), plan, addresses, sizes, List[Int]())
    _ = len(kept.slots)  # the run reads it through the route above
    _ = len(t)  # copied into the program's arena above
    _ = len(p)
    _ = len(pair.true.codes)  # read through their addresses above (a side not kept)
    _ = len(pair.pred.codes)
    if weighted:
        res.f64("score", arena.f64(tail + 2))
    elif int_count:
        res.i64("score", arena.i32(tail + 1))
    else:
        res.f64("score", Float64(arena.i32(tail + 1)))


def _accuracy_float(a: FnWords, q: FnWords) raises -> Int:
    """accuracy_score of FLOAT labels on either side (lane fix-round2; scikit-learn serves them and answers a float64,
    the doors refused them): each side encoded by THE core encoder as numbers (core/metrics_fn_labels.mojo
    `fn_lab_number`: float order keys, an int side compared as its float values, NumPy's `y_true == y_pred`), the
    pair's union codes (`_present_codes`, one parallel row pass per side), then the SAME programs as integer labels:
    normalize=False the COUNT program (`_accuracy_count`, a float64 count), normalize=True `_accuracy_of_codes` over the int32
    union codes (equal codes exactly where the labels are equal), on the call's
    column. Each form's refusals in the integer path's words and order (rank / columns, then the lengths). Once per
    call: two encoder passes, a merge of the class lists, two parallel row passes."""
    var n = q[unsafe_offset=FI_N]
    var res = FnOut()
    if q[unsafe_offset=FI_FORM] == 0:
        # `_pair`'s order: each side's rank rule and encoding, then the pair (`_accuracy` took the matrices)
        fn_refuse_rank2(q[unsafe_offset=FI_TRUE_RANK], q[unsafe_offset=FI_TRUE_DTYPE], "y_true")
        var t_continuous = False
        var p_continuous = False
        var true = fn_lab_number_of(a, q, FA_TRUE, n, "y_true", t_continuous)
        fn_refuse_rank2(q[unsafe_offset=FI_PRED_RANK], q[unsafe_offset=FI_PRED_DTYPE], "y_pred")
        var pred = fn_lab_number_of(a, q, FA_PRED, q[unsafe_offset=FI_PRED_ROWS], "y_pred", p_continuous)
        # lane owed-core: a non-integral float side in scikit-learn's `_check_targets` words, after the lengths
        # (`fn_pair_of` refuses different lengths in its words first)
        if true.n == pred.n:
            fn_refuse_target_types(true, t_continuous, pred, p_continuous)
        var pair = fn_pair_of(true^, pred^, a[unsafe_offset=FA_WEIGHTS], "accuracy_score")
        _accuracy_count(a, q, pair, False, res)
        return res.mint()
    # normalize=True: `fn_i32_labels`' shape words for each side (a vector or an (n, 1) column, not empty), then the
    # lengths in `mc_pair_check`'s words, then the weights (in `fn_pair_of`)
    if n == 0:
        raise Error("ValueError: mojolearn metrics: y_true is empty")
    var t_continuous = False
    var p_continuous = False
    var true = fn_lab_number_of(a, q, FA_TRUE, n, "y_true", t_continuous)
    var m = q[unsafe_offset=FI_PRED_ROWS]
    if m == 0:
        raise Error("ValueError: mojolearn metrics: y_pred is empty")
    var pred = fn_lab_number_of(a, q, FA_PRED, m, "y_pred", p_continuous)
    if m != n:
        raise Error("ValueError: mojolearn metrics: y_true has " + String(n) + " entries and y_pred has " + String(m)
                    + "; they must be the same length")
    fn_refuse_target_types(true, t_continuous, pred, p_continuous)  # lane owed-core: scikit-learn's words
    var pair = fn_pair_of(true^, pred^, a[unsafe_offset=FA_WEIGHTS], "accuracy_score")
    res.f64("score", _accuracy_of_codes(a, q, pair))
    return res.mint()


# ---- confusion_matrix (bindings/mcls_classify_door.mojo:268-482)


def _confusion(a: FnWords, q: FnWords) raises -> Int:
    """normalize (FI_CHOICE: 0 None, 1 'true', 2 'pred', 3 'all'; the schema refused other values in the door's
    words). Unweighted: the cluster table's CLUSTER_OP_CONFUSION (int64 counts, or float32 ratios when normalized);
    weighted: the weighted confusion program (float64). The k x k "matrix"."""
    var norm = q[unsafe_offset=FI_CHOICE]
    var n = q[unsafe_offset=FI_N]
    var weighted = a[unsafe_offset=FA_WEIGHTS] != 0
    var pair = _route_pair(a, q, "confusion_matrix", weighted)
    var chosen = _chosen(a, q, pair)
    var hit = False
    for j in range(chosen.count()):  # small-loop(the chosen labels: one of y_true's classes)
        if pair.true.classes.text == chosen.text and pair.true.classes.find(chosen, j) >= 0:
            hit = True
            break
    if not hit:
        raise Error("ValueError: At least one label specified must be in y_true")
    var k = chosen.count()
    if k > 4096:
        raise Error("ValueError: mojolearn metrics: at most 4096 labels in a confusion matrix" if weighted
                    else "confusion_matrix supports at most 4096 output labels")
    var rank = fn_index_in(chosen, pair.present)
    var t = List[Int32]()
    var p = List[Int32]()
    var res = FnOut()
    # THE KEPT LABEL CODES (`_run_pair`): inside the caller-held resident scope on a GPU image, each side's own codes
    # kept under the caller's label buffer and mapped through the side's table where the kernel reads them (the
    # weighted program; the unweighted table entry's device-input form, CLUSTER_OP_SLOTS); else the host map, as before
    var route = fn_route(a, q)
    var kept = MetricKeptInputs()
    if pair.lent() or fn_kept_open(route):
        _kept_pair(a, q, route, pair, fn_compose(pair.t_union, rank), fn_compose(pair.p_union, rank), kept)
    if weighted:
        # `_confusion_weighted_run`: mode 1 'all', 2 'true', 3 'pred', 4 none
        var mode = 4 if norm == 0 else (2 if norm == 1 else (3 if norm == 2 else 1))
        var addresses: List[Int] = [Int(pair.true.codes.unsafe_ptr()), Int(pair.pred.codes.unsafe_ptr()), pair.w]
        if not kept.active():
            fn_pair_codes(pair, rank, t, p)
            addresses[0] = Int(t.unsafe_ptr())
            addresses[1] = Int(p.unsafe_ptr())
        var plan = MetricProgramPlan()
        var ia = plan.input(n)
        var ib = plan.input(n)
        var got = mc_confusion_weighted_stages(plan, ia, ib, n, k, mode)
        var sizes: List[Int] = [n, n, n]
        var arena = metric_slots_run(route.with_kept(kept), plan, addresses, sizes, List[Int]())
        _ = len(kept.slots)  # the run reads it through the route above
        _ = len(t)  # copied into the program's arena above
        _ = len(p)
        _ = len(pair.true.codes)  # read through their addresses above (a side not kept)
        _ = len(pair.pred.codes)
        var dst = res.matrix("matrix", MEMBER_F64, k, k)
        if k > 0:
            unsafe_memcpy(dest=MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=dst),
                          src=MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=arena.base() + 4 * got[1]),
                          count=2 * k * k)
        _ = arena^
        return res.mint()
    var entry = fn_companion(a, FA_CLUSTER, "cluster label-pair table")
    var ra = res.matrix("matrix", MEMBER_I64 if norm == 0 else MEMBER_F32, k, k)
    if kept.active():
        # the device-input form of CLUSTER_OP_CONFUSION (the same kernel on the same codes, mapped on the device)
        var values = List[Float64]()
        var addrs: List[Int] = [Int(pair.true.codes.unsafe_ptr()), Int(pair.pred.codes.unsafe_ptr())]
        var ints: List[Int] = [n, k, norm]
        var outs: List[Int] = [ra]
        _ = cluster_slots_run(entry, MS_CONFUSION, kept, addrs, ints, List[Float64](), outs, values)
        _ = len(kept.slots)
        _ = len(pair.true.codes)  # read through their addresses above (a side not kept)
        _ = len(pair.pred.codes)
        return res.mint()
    fn_pair_codes(pair, rank, t, p)
    var ta = Int(t.unsafe_ptr())
    var pa = Int(p.unsafe_ptr())
    # care-classical (2026-12-08): the one-call CLUSTER_OP_CONFUSION (the two-phase form is the Python door's GIL
    # window; a C call holds no GIL: no heap handle, one entry call; the same body and copies).
    _ = cluster_confusion_run(entry, ta, pa, n, k, norm, ra)
    _ = len(t)  # read through its address above
    _ = len(p)
    return res.mint()


# ---- precision_score / recall_score / f1_score (bindings/mcls_classify_door.mojo:485-734)


def _prf_selected(a: FnWords, q: FnWords, pair: FnPair, binary: Bool, mut positive: Int) raises -> FnClasses:
    """`_prf_order`'s selected labels (bindings/mcls_classify_door.mojo:686-702): average='binary' the observed
    labels with pos_label appended when not observed (`positive` its index), else `mc_selected(labels, ...)`."""
    positive = 0
    if not binary:
        return _chosen(a, q, pair)
    if pair.present.count() > 2:
        raise Error("ValueError: average='binary' requires at most two observed classes")
    var pos = _pos_listed(a, q)
    if pos.text != pair.kind_text():
        raise Error("ValueError: pos_label must use the same type as the targets")
    var at = pair.present.find(pos, 0)
    if at < 0 and pair.present.count() == 2:
        raise Error("ValueError: pos_label is not a valid observed label")
    var selected = pair.present.copy()
    if at < 0:
        selected.append_from(pos, 0)
        positive = selected.count() - 1
    else:
        positive = at
    return selected^


def _prf(a: FnWords, q: FnWords, f: FnFloats, metric: Int) raises -> Int:
    """metric 0 precision, 1 recall, 2 F1, on the door's two routes (sample_weight decides, as `_prf` decides): each
    route's checks in its own order and words (the schema accepts any average and zero_division and marks the ones
    no spelling takes: FF_PARAM2 1.0 for average, FF_ZD_NUMBER 2.0 for zero_division). "score": a float, or with
    average=None the per-label array (float32 unweighted, float64 weighted, as the two routes answer)."""
    var avg = q[unsafe_offset=FI_AVERAGE]
    var n = q[unsafe_offset=FI_N]
    var avg_other = f[unsafe_offset=FF_PARAM2] != 0.0
    var res = FnOut()
    if fn_pair_multilabel(q):
        if f[unsafe_offset=FF_ZD_NUMBER] == _ZD_OTHER:
            raise Error(_ZD_TEXT)
        var share = fn_zero_division(f, True, _ZD_TEXT)
        if avg_other:
            raise Error(_AVG_TEXT_SET_WISE)
        _multilabel_one(a, q, f, metric, share, 2, 1.0, "precision_recall_fscore_support", res)
        return res.mint()
    if a[unsafe_offset=FA_WEIGHTS] != 0:
        # `_prf_weighted`: `_zero_division_value` first, then `mc_pair`, then `_set_wise_labels` (its average words)
        var caller = String("precision_recall_fscore_support")
        if f[unsafe_offset=FF_ZD_NUMBER] == _ZD_OTHER:
            raise Error(_ZD_TEXT)
        var zd = fn_zero_division(f, True, _ZD_TEXT)
        var pair = _pair(a, q, caller)
        if avg_other:
            raise Error(_AVG_TEXT_SET_WISE)
        var chosen = _set_wise(a, q, pair, avg, caller, res)
        var rank = List[Int32]()
        var order = fn_order(chosen, pair.present, rank)
        var k = chosen.count()
        var arrays: List[Int] = [0, 0, 0]
        if avg == FN_AVG_NONE:
            arrays[metric] = res.vector("score", MEMBER_F64, k)
        var head = _Head()
        _run_pair(a, q, CLS_PRFS, pair, fn_compose(pair.t_union, rank), fn_compose(pair.p_union, rank), order.count(),
                  k, _epi_avg(avg), zd, 2, 1.0, 0, head, arrays[0], arrays[1], arrays[2], 0)
        if fn_zd_warns(f):
            _prf_warn(head.i32(0), 1 << metric, res)
        if avg != FN_AVG_NONE:
            res.f64("score", head.f64(2 + 2 * metric))
        return res.mint()
    # `_prf`: the unweighted route (the cluster table's CLUSTER_OP_PRF, float32 words): average first, then
    # zero_division, in its words
    if avg_other:
        raise Error(_AVG_TEXT_01)
    if avg == FN_AVG_SAMPLES:
        raise Error(_SAMPLES)
    if f[unsafe_offset=FF_ZD_NUMBER] == _ZD_OTHER:
        raise Error(_ZD_TEXT_01)
    var warns = fn_zd_warns(f)
    var zero = fn_zero_division(f, False, _ZD_TEXT_01)
    var pair = _route_pair(a, q, "precision_recall_fscore_support", False)
    # `_prf_order` (bindings/mcls_classify_door.mojo:680-707); code: 1 binary, 2 micro, 3 macro, 4 weighted, 0 None
    var code = 0 if avg == FN_AVG_NONE else (1 if avg == FN_AVG_BINARY else (2 if avg == FN_AVG_MICRO else (
        3 if avg == FN_AVG_MACRO else 4)))
    var positive = 0
    if code != 1:
        # (lane w848) the weighted route above warned of a pos_label nothing reads, this one did not
        _pos_unread_notice(a, q, avg, res)
    var selected = _prf_selected(a, q, pair, code == 1, positive)
    var selected_count = selected.count()
    var rank = List[Int32]()
    var all_labels = fn_order(selected, pair.present, rank)
    if all_labels.count() > 715827882:
        raise Error("ValueError: classification metrics exceed the native class-index bound")
    var t = List[Int32]()
    var p = List[Int32]()
    var width = selected_count if avg == FN_AVG_NONE else 1
    var words = List[Float32](length=3 * width + 3, fill=Float32(0.0))
    var entry = fn_companion(a, FA_CLUSTER, "cluster label-pair table")
    var oa = Int(words.unsafe_ptr())
    # THE KEPT LABEL CODES (`_run_pair`; 2026-12-17): inside the caller-held resident scope on a GPU image, each side's
    # own codes kept under the caller's label buffer and mapped on the device by the device-input form of
    # CLUSTER_OP_PRF (CLUSTER_OP_SLOTS, MS_PRFS: the same kernel on the same codes); else the host map, as before
    var route = fn_route(a, q)
    var kept = MetricKeptInputs()
    if pair.lent() or fn_kept_open(route):
        _kept_pair(a, q, route, pair, fn_compose(pair.t_union, rank), fn_compose(pair.p_union, rank), kept)
    if kept.active():
        var values = List[Float64]()
        var addrs: List[Int] = [Int(pair.true.codes.unsafe_ptr()), Int(pair.pred.codes.unsafe_ptr())]
        var ints: List[Int] = [n, all_labels.count(), code, positive, zero, selected_count]
        var outs: List[Int] = [oa]
        _ = cluster_slots_run(entry, MS_PRFS, kept, addrs, ints, List[Float64](), outs, values)
        _ = len(kept.slots)
        _ = len(pair.true.codes)  # read through their addresses above (a side not kept)
        _ = len(pair.pred.codes)
    else:
        fn_pair_codes(pair, rank, t, p)
        var ta = Int(t.unsafe_ptr())
        var pa = Int(p.unsafe_ptr())
        # care-classical (2026-12-08): the one-call CLUSTER_OP_PRF (the two-phase form is the Python door's GIL
        # window; a C call holds no GIL: no heap handle, one entry call; the same body and copies).
        _ = cluster_prf_run(entry, ta, pa, n, all_labels.count(), code, positive, zero, selected_count, oa)
        _ = len(t)  # read through its address above
        _ = len(p)
    if warns and words[3 * width + metric] != 0:
        var names: List[String] = ["Precision", "Recall", "F-score"]
        res.notice(FN_NOTICE_UNDEFINED_METRIC, names[metric] + " is ill-defined and being set to 0.0 due to zero "
                   + "denominator; use zero_division to control this behavior.")
    if avg == FN_AVG_NONE:
        res.copy_in("score", MEMBER_F32, Int(words.unsafe_ptr()) + 4 * metric * width, width)
    else:
        res.f64("score", Float64(words[metric * width]))
    _ = len(words)
    return res.mint()


def metrics_fn_cls(op: Int, a: FnWords, q: FnWords, f: FnFloats) raises -> Int:
    """One classification label metric (module note); answers the result word: the minted RESULT's handle, or 0
    (hamming_loss, matthews_corrcoef: the value in `values`)."""
    if op == FN_ACCURACY:
        return _accuracy(a, q)
    if op == FN_CONFUSION:
        return _confusion(a, q)
    if op == FN_PRECISION:
        return _prf(a, q, f, 0)
    if op == FN_RECALL:
        return _prf(a, q, f, 1)
    if op == FN_F1:
        return _prf(a, q, f, 2)
    if op == FN_BALANCED_ACCURACY:
        return _balanced(a, q)
    if op == FN_LIKELIHOOD_RATIOS:
        return _likelihood_ratios(a, q, f)
    if op == FN_REPORT:
        return _report(a, q, f)
    if op == FN_KAPPA:
        return _kappa(a, q, f)
    if op == FN_FBETA:
        return _prfs(a, q, f, True)
    if op == FN_HAMMING:
        return _hamming(a, q)
    if op == FN_JACCARD:
        return _jaccard(a, q, f)
    if op == FN_MATTHEWS:
        return _matthews(a, q)
    if op == FN_MLCM:
        return _mlcm(a, q)
    if op == FN_PRFS:
        return _prfs(a, q, f, False)
    if op == FN_ZERO_ONE:
        return _zero_one(a, q)
    raise Error("RuntimeError: metrics function entry: " + String(op) + " is not a classification label metric")
