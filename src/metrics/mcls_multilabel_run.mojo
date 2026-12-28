# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE METRICS OF MULTILABEL TARGETS: the programs and their typed runs (y_true a matrix of rows x labels whose cells say
whether the row holds the label). Called by the public functions (metrics/metrics_fn_multilabel.mojo) and by the scorers
(metrics/msel_scorer_run.mojo): one body for both.

INPUTS: a side is `n * k` int32 codes in row order, 1 where the row holds the label, else 0 (the caller maps its labels to
them: its class table, applied by the host or by the program's first stage); probabilities and scores `n * k` float32;
weights `n` float32, one a row.

ONE BODY PER METRIC: a multilabel form is the one-dimensional metric over other rows, so each program is made of its stages.

  a label average of precision,   a cell is a row whose class is its label (`pair_key` LABEL: the chosen column, or no class
      recall, F, Jaccard; the      where the row does not hold it), so the sums are metrics/mcls_classify_run.mojo
      confusion matrix by label    `mc_sums_groups`' and the tail the metric's own (`cls_epi`, `cm_epi`)
  averaged 'samples'              the same three counts of each ROW, one unit a row (`row_metric`'s sum of squares, which of
                                  cells 0 and 1 is their count), the row's ratio (`rank_epi` RATIO: a / b, 0 for a zero b)
                                  and the rows' weighted mean
  the confusion matrix by sample  one unit a row (`cm_epi` MLCM_ROW)
  accuracy, zero-one loss         the COUNT tail over rows that are right when every label is (`pair_key` ROW)
  Hamming loss                    the COUNT tail over the cells
  ROC AUC, average precision      the binary curve of each label (or row, or of every cell for 'micro'):
                                  metrics/metrics_exp_curve_run.mojo `curve_fold_stages`, `rank_epi` CURVE_SCORE and AVERAGE
  log loss                        -log of each cell's clipped probability (`row_metric` LOGLOSS, a cell a unit), summed by the
                                  cell's value
  Brier score                     (y - p)^2 of every cell (`reg_term` SQ), summed, over the rows
  D^2 of both                     1 - the loss / the loss of the labels' own frequencies, from each label's count

The F score of a row is (1 + b^2) tp / (b^2 true + pred), read as tp / (u true + v pred) with u = b^2 / (1 + b^2) and
v = 1 / (1 + b^2): the same number, and no beta overflows a float32.

COUNTS ARE INTEGERS: unweighted, the rows or cells of a label, the right rows and the rows a mean is over are group sizes and
Int32 words, exact for as many cells as a program holds (2^31); each is converted at its division. Weighted sums and the sums
of losses are binary64 pairwise sums (x_metrics/sum64.mojo), as the one-dimensional metrics' are; every division is binary64.

HOME come a scalar, one value a label, or (samplewise) the matrices asked for: never a word a row otherwise.

CARE: one program a call; nothing per row on the host. No state."""
from std.memory import bitcast
from checks.numerics import pinned_mul_f64
from core.arena_prog_run import MetricArenaOwner, MetricRoute, metric_inputs_run
from core.metric_tail_math import share_log_cost64
from core.metrics_program_plan import MetricProgramPlan, METRIC_FOLD_WORDS
from core.metric_codes import LBL_F1, LBL_JACCARD, LBL_PRECISION, LBL_RECALL
from metrics.mcls_classify_run import _cls_words, McEpi, McSums, mc_count_tail, mc_epi_stage, mc_sums_groups
from metrics.mcls_ranking_run import MC_AVG_PLAIN, MC_AVG_SUPPORTED, mc_stage_average
from metrics.metrics_exp_common_run import MX_NONE
from metrics.metric_side_run import side_coded
from metrics.metrics_exp_curve_run import curve_fold_stages
from metrics.metrics_exp_rank_run import ProbaShape, proba_stages

#: The averages (x_metrics/cls_epi.mojo's words), and the average over the rows, which the epilogue has no word for.
comptime ML_NONE = 0
comptime ML_MICRO = 1
comptime ML_MACRO = 2
comptime ML_WEIGHTED = 3
comptime ML_SAMPLES = 4

#: The probability metrics of `ml_proba_run`.
comptime ML_LOG_LOSS = 0
comptime ML_BRIER = 1
comptime ML_D2_LOG = 2
comptime ML_D2_BRIER = 3

# the stages' own words: pair_key's modes (x_metrics/group.mojo), onehot's layouts (x_metrics/onehot.mojo), reg_term's terms
# (x_metrics/regression.mojo), row_metric's kinds (x_metrics/ranking.mojo), rank_epi's and cm_epi's (x_metrics/rank_epi.mojo,
# cm_epi.mojo)
comptime _KEY_BOTH = 1
comptime _KEY_ZERO = 2
comptime _KEY_LABEL = 3
comptime _KEY_ROW = 4
comptime _BY_ROW = 1
comptime _TURNED = 2
comptime _TERM_SQ = 0
comptime _TERM_PINBALL = 4
comptime _TERM_DIFF = 6
comptime _ROW_SQUARES = 1
comptime _ROW_LOGLOSS = 2
comptime _RANK_RATIO = 1
comptime _RANK_CURVE_SCORE = 6
comptime _FOLD_AUC = 0
comptime _FOLD_AP = 1
comptime _FOLD_PARTIAL = 2
comptime _CM_MLCM = 0
comptime _CM_MLCM_ROW = 9
#: x_metrics/cls_epi.mojo CLS_HEAD
comptime _CLS_HEAD = 8
#: CURVE_SCORE's flags: a problem of one class (no AUC), and one of no positive (its average precision is 0).
comptime _ONE_CLASS = 1
comptime _NO_POSITIVE = 3
#: The least normal float32: a share of an F score that rounds to zero would read a row with a label as one without.
comptime _TINY = 1.1754943508222875e-38
comptime _NAN = bitcast[DType.float64](UInt64(0x7FF8000000000000))


def _bits(v: Float32) -> Int32:
    return bitcast[DType.int32](v)


struct _Rows(ImplicitlyCopyable, Movable):
    """The rows of a program: their number, their weights (`w`; MX_NONE: none) and, once `_one_group` made them, the zero key
    of each (`zero`) and its one group's offsets and order (`off`, `order`)."""
    var n: Int
    var w: Int
    var zero: Int
    var off: Int
    var order: Int

    def __init__(out self, n: Int):
        self.n = n
        self.w = MX_NONE
        self.zero = MX_NONE
        self.off = MX_NONE
        self.order = MX_NONE


struct _Inputs(Movable):
    """The host words a program's inputs are copied from, in the order the plan took them."""
    var addresses: List[Int]
    var sizes: List[Int]

    def __init__(out self):
        self.addresses = List[Int]()
        self.sizes = List[Int]()

    def take(mut self, mut plan: MetricProgramPlan, address: Int, words: Int) raises -> Int:
        self.addresses.append(address)
        self.sizes.append(words)
        return plan.input(words)

    def weights(mut self, mut plan: MetricProgramPlan, address: Int, n: Int) raises -> Int:
        """The weights' slot, MX_NONE for none (address 0)."""
        if address == 0:
            return MX_NONE
        return self.take(plan, address, n)


def _one_group(mut plan: MetricProgramPlan, mut rows: _Rows) raises:
    """Every row in one group: the group every sum over the rows is taken in (sorted once)."""
    rows.zero = plan.scratch(rows.n)
    plan.stage_op("pair_key", rows.n, [0, 0, rows.zero, 1, _KEY_ZERO])
    rows.off = plan.scratch(2)
    rows.order = plan.scratch(rows.n)
    plan.stage_op("group_sort", 1, [rows.zero, rows.n, 1, rows.off, rows.order])


def _sum_home(mut plan: MetricProgramPlan, rows: _Rows, values: Int, weights: Int) raises -> Int:
    """The sum over the rows of values[r] x weights[r] (`values` MX_NONE: of the weights alone), a binary64 that comes home."""
    var dst = plan.want(plan.alloc(2), 2, -1, 1)
    plan.stage_op("group_sum64", 1, [rows.off, rows.order, values, weights, dst])
    return dst


def _table_of(mut plan: MetricProgramPlan, codes: Int, count: Int, var table: List[Int32], first: Int = 0) raises -> Int:
    """`count` words table[codes[t] + first] (a program-owned table of int32 words or of float32 bits)."""
    var at = plan.input_words(table^)
    var dst = plan.scratch(count)
    plan.stage_op("gather_i32", count, [at + first, codes, dst])
    return dst


def _term(mut plan: MetricProgramPlan, count: Int, y: Int, p: Int, kind: Int, scalar: Int, broadcast: Bool) raises -> Int:
    """`count` words of reg_term `kind` over y and p (`broadcast`: p is one word)."""
    var dst = plan.scratch(count)
    plan.stage_op("reg_term", count, [y, p, dst, 1, kind, scalar, 1 if broadcast else 0])
    return dst


def _scaled(mut plan: MetricProgramPlan, count: Int, x: Int, by: Float64, zero: Int) raises -> Int:
    """`count` words by * x, x at least 0: the pinball term of x against 0."""
    var scalar = plan.input_f32(by)
    return _term(plan, count, x, zero, _TERM_PINBALL, scalar, True)


def _repeated(mut plan: MetricProgramPlan, w: Int, n: Int, m: Int) raises -> Int:
    """Each row's weight for each of its `m` cells (MX_NONE for no weights)."""
    if w < 0:
        return MX_NONE
    var dst = plan.scratch(n * m)
    plan.stage_op("rep_rows", n * m, [w, dst, m])
    return dst


def _columns(selected: List[Int32], k: Int) -> List[Int32]:
    """The scored columns in their order: `selected`, or (empty) every one."""
    if len(selected) > 0:
        return selected.copy()
    var every = List[Int32](capacity=k)
    for j in range(k):  # small-loop(the labels)
        every.append(Int32(j))
    return every^


def _label_codes(mut plan: MetricProgramPlan, side: Int, n: Int, k: Int, columns: Int, m: Int) raises -> Int:
    """`n * m` codes: the place among the `m` columns at `columns` of the label a row holds, -1 for one it does not."""
    var dst = plan.scratch(n * m)
    plan.stage_op("pair_key", n * m, [side, columns, dst, m, _KEY_LABEL, k])
    return dst


def _matched(mut plan: MetricProgramPlan, a: Int, b: Int, count: Int, labels: Int) raises -> Int:
    """`count` codes: a's where a and b are the same label, else -1."""
    var dst = plan.scratch(count)
    plan.stage_op("pair_key", count, [a, b, dst, labels, _KEY_BOTH])
    return dst


def _sums_of_cells(mut plan: MetricProgramPlan, y: Int, p: Int, w: Int, cells: Int, m: Int) raises -> McSums:
    """The match, true and predicted groupings of `cells` label codes (`w`: a weight a cell, MX_NONE: none)."""
    var s = McSums()
    s.n = cells
    s.labels = m
    s.weighted = w >= 0
    s.match_off = _matched(plan, y, p, cells, m)
    s.w_off = w
    mc_sums_groups(plan, s, y, p)
    return s^


# ---------------------------------------------------------------- precision, recall, F and Jaccard


struct MlSetScores(Copyable, Movable):
    """What `ml_set_run` answers: the averaged values (precision, recall, F; Jaccard in the first), or with average=None
    every label's (`per`, m each in that order) and the labels' true sums (`support`: rows, or their weight when `weighted`);
    `warn`: the metrics that met a zero denominator (bit 1 precision or Jaccard, 2 recall, 4 F)."""
    var values: List[Float64]
    var per: List[Float64]
    var support: List[Float64]
    var weighted: Bool
    var labels: Int
    var warn: Int

    def __init__(out self):
        self.weighted = False
        self.values = List[Float64](length=3, fill=0.0)
        self.per = List[Float64]()
        self.support = List[Float64]()
        self.labels = 0
        self.warn = 0


def _held(mut plan: MetricProgramPlan, rows: _Rows, codes: Int, m: Int, no_class: Int) raises -> Int:
    """How many of its `m` cells hold a label in each row of `codes` (-1: none), a float32 word a row (exact: m is far below
    2^24)."""
    var words = List[Int32](length=m + 1, fill=_bits(1.0))
    words[0] = Int32(0)
    var cells = _table_of(plan, codes, rows.n * m, words^, 1)
    var dst = plan.scratch(rows.n)
    # the Brier term of a row that holds no class: the sum of the squares of its cells
    plan.stage_op("row_metric", rows.n, [cells, m, no_class, dst, _ROW_SQUARES, 0, MX_NONE])
    return dst


struct _RowMean(ImplicitlyCopyable, Movable):
    """Where a mean over the rows comes home (`_rows_mean`): the ratios' weighted sum, the weights' (MX_NONE: a weight of one),
    the ratios' plain sum (MX_NONE: not asked) and the offsets of the group of the rows without a denominator."""
    var total: Int
    var weight: Int
    var plain: Int
    var undefined: Int

    def __init__(out self):
        self.total = MX_NONE
        self.weight = MX_NONE
        self.plain = MX_NONE
        self.undefined = MX_NONE


def _rows_mean(mut plan: MetricProgramPlan, rows: _Rows, tp: Int, den: Int, zd: Int, one: Int) raises -> _RowMean:
    """The parts of the mean over the rows of tp / den, a row of no `den` read as `zd` has it (0: 0, 1: 1, 2: left out)."""
    var at = _RowMean()
    # the rows of no denominator, counted as a group: the one float32 whose bits are the code 0 is 0.0
    var none = _matched(plan, den, den, rows.n, 1)
    at.undefined = plan.want(plan.alloc(2), 2, -1, 1)
    var order = plan.scratch(rows.n)
    plan.stage_op("group_sort", 1, [none, rows.n, 1, at.undefined, order])
    var ratio = plan.scratch(rows.n)
    plan.stage_op("rank_epi", rows.n, [_RANK_RATIO, tp, den, rows.n, ratio])
    var counted = MX_NONE
    if zd != 0:
        # 1 for a row that has a `den`, else 0
        var defined = plan.scratch(rows.n)
        plan.stage_op("rank_epi", rows.n, [_RANK_RATIO, den, den, rows.n, defined])
        if zd == 1:
            var less = _term(plan, rows.n, defined, one, _TERM_DIFF, one, True)  # defined - 1
            ratio = _term(plan, rows.n, ratio, less, _TERM_DIFF, one, False)
        else:
            counted = defined
            if rows.w >= 0:
                at.plain = _sum_home(plan, rows, ratio, MX_NONE)
    if rows.w >= 0:
        at.weight = _sum_home(plan, rows, counted, rows.w)
    at.total = _sum_home(plan, rows, ratio, rows.w)
    return at


def _rows_mean_value(arena: MetricArenaOwner, at: _RowMean, n: Int, zd: Int) -> Float64:
    """The mean of `_rows_mean` (scikit-learn's `_nanaverage`: NaN when every row was left out, the plain mean when the rows
    that were not have no weight)."""
    var kept = n - arena.i32(at.undefined + 1) if zd == 2 else n
    if kept == 0:
        return _NAN
    if at.weight < 0:
        return arena.f64(at.total) / Float64(kept)
    var weight = arena.f64(at.weight)
    if weight == 0.0 and at.plain >= 0:
        return arena.f64(at.plain) / Float64(kept)
    return arena.f64(at.total) / weight


def ml_set_averages_run(route: MetricRoute, jaccard: Bool, which: Int, averages: List[Int], truth: Int, pred: Int, w: Int,
                        n: Int, k: Int, selected: List[Int32], zd: Int, fmode: Int, b2: Float64) raises -> List[MlSetScores]:
    """Precision, recall and F (`which`: bits 1, 2 and 4, the ones averaged over the rows; a label average answers the
    three together) or Jaccard (`jaccard`) of n x k multilabel targets: `truth` and `pred` as the module note has them, `w`
    the weights (0: none), `selected` the columns that are scored, in their order, one twice when it is named twice (empty:
    every one). One answer an entry of `averages` (ML_*), all of one program: the cells are grouped once. `zd`, `fmode` and
    `b2` are the epilogue's (metrics/mcls_classify_run.mojo McEpi)."""
    var m = len(selected) if len(selected) > 0 else k
    var plan = MetricProgramPlan()
    var inputs = _Inputs()
    var rows = _Rows(n)
    var y_in = inputs.take(plan, truth, n * k)
    var p_in = inputs.take(plan, pred, n * k)
    rows.w = inputs.weights(plan, w, n)
    var columns = plan.input_words(_columns(selected, k))
    var y = _label_codes(plan, y_in, n, k, columns, m)
    var p = _label_codes(plan, p_in, n, k, columns, m)
    var s = McSums()
    var tails = List[Int](length=len(averages), fill=MX_NONE)
    var over = List[_RowMean]()
    for a in range(len(averages)):  # small-loop(the averages asked for: at most five)
        var avg = averages[a]
        if avg == ML_SAMPLES:
            over = _over_rows(plan, rows, jaccard, which, y, p, m, zd, fmode, b2)
            continue
        if s.labels == 0:
            var cell_weights = _repeated(plan, rows.w, n, m)
            s = _sums_of_cells(plan, y, p, cell_weights, n * m, m)
        var at = mc_epi_stage(plan, s, McEpi(0 if jaccard else 2, m, avg, zd, fmode, b2))
        tails[a] = plan.want(at, _CLS_HEAD + 6 * m, -1, 1)
        if avg == ML_NONE:
            # the labels' true sums: their weights, or their groups' offsets
            _ = plan.want(s.groups[3] if rows.w >= 0 else s.groups[2], 2 * m if rows.w >= 0 else m + 1, -1, 1)
    var arena = metric_inputs_run(route, plan, inputs.addresses, inputs.sizes)
    var answers = List[MlSetScores](capacity=len(averages))
    for a in range(len(averages)):  # small-loop(the averages asked for: at most five)
        var res = MlSetScores()
        res.labels = m
        res.weighted = rows.w >= 0
        var at = tails[a]
        if at < 0:
            for i in range(3):  # small-loop(the metrics: three)
                if over[i].total < 0:
                    continue
                res.values[i] = _rows_mean_value(arena, over[i], n, zd)
                # (an F of beta 0 or infinity is the precision or the recall, whose warning is theirs)
                if arena.i32(over[i].undefined + 1) != 0 and not (i == 2 and fmode != 2):
                    res.warn |= 1 << i
        elif averages[a] == ML_NONE:
            res.warn = arena.i32(at)
            for i in range(m if jaccard else 3 * m):  # small-loop(the labels' values)
                res.per.append(arena.f64(at + _CLS_HEAD + 2 * i))
            for i in range(m):  # small-loop(the labels' true sums)
                if rows.w >= 0:
                    res.support.append(arena.f64(s.groups[3] + 2 * i))
                else:
                    res.support.append(Float64(arena.i32(s.groups[2] + i + 1) - arena.i32(s.groups[2] + i)))
        else:
            res.warn = arena.i32(at)
            for i in range(1 if jaccard else 3):  # small-loop(the metrics: at most three)
                res.values[i] = arena.f64(at + 2 + 2 * i)
        answers.append(res^)
    return answers^


def _over_rows(mut plan: MetricProgramPlan, mut rows: _Rows, jaccard: Bool, which: Int, y: Int, p: Int, m: Int, zd: Int,
               fmode: Int, b2: Float64) raises -> List[_RowMean]:
    """The stages of the metrics averaged over the rows, from the label codes `y` and `p` (n rows of `m` cells)."""
    var n = rows.n
    var one = plan.input_f32(1.0)
    var zero = plan.input_f32(0.0)
    _one_group(plan, rows)
    var no_class = _table_of(plan, rows.zero, n, [Int32(-1)])
    var both = _matched(plan, y, p, n * m, m)
    var tp = _held(plan, rows, both, m, no_class)
    var tr = _held(plan, rows, y, m, no_class)
    var pr = _held(plan, rows, p, m, no_class)
    var at: List[_RowMean] = [_RowMean(), _RowMean(), _RowMean()]
    for i in range(1 if jaccard else 3):  # small-loop(the metrics: at most three)
        if not jaccard and (which & (1 << i)) == 0:
            continue
        var den = pr
        if jaccard:
            var less = _term(plan, n, tp, pr, _TERM_DIFF, one, False)
            den = _term(plan, n, tr, less, _TERM_DIFF, one, False)  # true - (tp - pred)
        elif i == 1 or (i == 2 and fmode == 0):
            den = tr
        elif i == 2 and fmode == 2:
            var u = max(b2 / (1.0 + b2), _TINY)
            var v = max(1.0 / (1.0 + b2), _TINY)
            var of_true = _scaled(plan, n, tr, u, zero)
            var of_pred = _scaled(plan, n, pr, -v, zero)
            den = _term(plan, n, of_true, of_pred, _TERM_DIFF, one, False)
        at[i] = _rows_mean(plan, rows, tp, den, zd, one)
    return at^


def ml_set_run(route: MetricRoute, jaccard: Bool, which: Int, avg: Int, truth: Int, pred: Int, w: Int, n: Int, k: Int,
               selected: List[Int32], zd: Int, fmode: Int, b2: Float64) raises -> MlSetScores:
    """`ml_set_averages_run` of one average."""
    var averages: List[Int] = [avg]
    var answers = ml_set_averages_run(route, jaccard, which, averages, truth, pred, w, n, k, selected, zd, fmode, b2)
    return answers.pop()


def ml_set_value(route: MetricRoute, metric: Int, avg: Int, truth: Int, pred: Int, w: Int, n: Int, k: Int,
                 selected: List[Int32], zd: Int, fmode: Int, b2: Float64, mut per_label: List[Float64],
                 mut warn: Int) raises -> Float64:
    """One label metric (LBL_PRECISION, LBL_RECALL, LBL_F1 or LBL_JACCARD) of `ml_set_run`, as
    metrics/mcls_classify_run.mojo `label_metric_options_run` answers the one-dimensional ones: with average=None the labels'
    values in `per_label` and the first of them."""
    if metric != LBL_PRECISION and metric != LBL_RECALL and metric != LBL_F1 and metric != LBL_JACCARD:
        raise Error("RuntimeError: unknown multilabel metric " + String(metric))
    var place = 1 if metric == LBL_RECALL else (2 if metric == LBL_F1 else 0)
    var got = ml_set_run(route, metric == LBL_JACCARD, 1 << place, avg, truth, pred, w, n, k, selected, zd, fmode, b2)
    warn = got.warn
    if avg != ML_NONE:
        return got.values[place]
    per_label = List[Float64](capacity=got.labels)
    for i in range(got.labels):  # small-loop(the labels)
        per_label.append(got.per[place * got.labels + i])
    return per_label[0]


# ---------------------------------------------------------------- accuracy, zero-one loss, Hamming loss, the confusion matrices


struct MlCount(ImplicitlyCopyable, Movable):
    """The COUNT tail's answer: the right ones and the wrong ones (their number, or their weight) and both over the whole."""
    var right: Float64
    var wrong: Float64
    var right_share: Float64
    var wrong_share: Float64

    def __init__(out self, arena: MetricArenaOwner, tail: Int):
        self.right = arena.f64(tail + 2)
        self.wrong = arena.f64(tail + 4)
        self.wrong_share = arena.f64(tail + 6)
        self.right_share = arena.f64(tail + 8)


def ml_count_run(route: MetricRoute, by_row: Bool, truth: Int, pred: Int, w: Int, n: Int, k: Int,
                 values: Int) raises -> MlCount:
    """The rows whose every label is right (`by_row`: accuracy_score, zero_one_loss) or the cells that are (hamming_loss) of
    two n x k matrices of codes 0 .. `values` - 1, the same number the same code on both sides."""
    var plan = MetricProgramPlan()
    var inputs = _Inputs()
    var y = inputs.take(plan, truth, n * k)
    var p = inputs.take(plan, pred, n * k)
    var weights = inputs.weights(plan, w, n)
    var s = McSums()
    s.weighted = weights >= 0
    if by_row:
        s.n = n
        s.labels = 1
        s.w_off = weights
        s.match_off = plan.scratch(n)
        plan.stage_op("pair_key", n, [y, p, s.match_off, k, _KEY_ROW])
    else:
        s.n = n * k
        s.labels = values
        s.w_off = _repeated(plan, weights, n, k)
        s.match_off = _matched(plan, y, p, n * k, values)
    # (the tail reads the matches' group sizes, or with weights the match key itself)
    s.groups = List[Int](length=2, fill=MX_NONE)
    if not s.weighted:
        s.groups[0] = plan.alloc(s.labels + 1)
        var order = plan.scratch(s.n)
        plan.stage_op("group_sort", 1, [s.match_off, s.n, s.labels, s.groups[0], order])
    var tail = mc_count_tail(plan, s, s.labels)
    var arena = metric_inputs_run(route, plan, inputs.addresses, inputs.sizes)
    return MlCount(arena, tail)


def ml_confusion_run(route: MetricRoute, samplewise: Bool, truth: Int, pred: Int, w: Int, n: Int, k: Int,
                     selected: List[Int32], dst: Int) raises:
    """multilabel_confusion_matrix: [[tn, fp], [fn, tp]] of each scored label, or of each row over the scored labels
    (`samplewise`), written at `dst`: eight arena words a matrix, int64 counts or, weighted, binary64 sums."""
    var m = len(selected) if len(selected) > 0 else k
    var plan = MetricProgramPlan()
    var inputs = _Inputs()
    var rows = _Rows(n)
    var y_in = inputs.take(plan, truth, n * k)
    var p_in = inputs.take(plan, pred, n * k)
    rows.w = inputs.weights(plan, w, n)
    var columns = plan.input_words(_columns(selected, k))
    var y = _label_codes(plan, y_in, n, k, columns, m)
    var p = _label_codes(plan, p_in, n, k, columns, m)
    var matrices = n if samplewise else m
    var res = plan.want(plan.alloc(8 * matrices), 8 * matrices, -1, 1)
    if samplewise:
        plan.stage_op("cm_epi", n, [_CM_MLCM_ROW, y, p, n, m, rows.w, res])
    else:
        var cell_weights = _repeated(plan, rows.w, n, m)
        var s = _sums_of_cells(plan, y, p, cell_weights, n * m, m)
        var col = 0
        var total = n
        if rows.w >= 0:
            col = 1
            _one_group(plan, rows)
            total = _sum_home(plan, rows, MX_NONE, rows.w)
        plan.stage_op("cm_epi", m, [_CM_MLCM, s.groups[col], s.groups[2 + col], s.groups[4 + col], m, col, total, res])
    var arena = metric_inputs_run(route, plan, inputs.addresses, inputs.sizes)
    _cls_words(arena, res, 8 * matrices, dst)


# ---------------------------------------------------------------- ROC AUC, average precision


struct MlRankScores(Movable):
    """What `ml_rank_run` answers: the averaged score, or with average=None every label's (`per`), and how many curves had no
    score of their own (`undefined`: of one class for an AUC, of no positive for an average precision; averaged 'samples', 1
    for any)."""
    var value: Float64
    var per: List[Float64]
    var undefined: Int

    def __init__(out self):
        self.value = 0.0
        self.per = List[Float64]()
        self.undefined = 0


def ml_rank_run(route: MetricRoute, precision: Bool, avg: Int, truth: Int, scores: Int, w: Int, n: Int, k: Int,
                max_fpr: Float64, classes: Bool = False, other: Float64 = 0.0,
                table: List[Int32] = List[Int32]()) raises -> MlRankScores:
    """roc_auc_score (up to `max_fpr`; 0 or 1: the whole area) or average_precision_score (`precision`) of n x k multilabel
    targets and their finite scores: scikit-learn's `_average_binary_score`. An AUC of one class is NaN, and so is a mean
    over it, except where its weight is 0. `classes`: `truth` is one class code 0 .. k - 1 a row, the one label it holds, or
    with a `table` any code, which the program maps through it first.
    `other`: the number the targets hold where a row does not hold the label (-1 for targets of -1 and 1): the average
    'weighted' weighs a label by the sum of its column of numbers, as scikit-learn does, and is 0 where those sums add to 0."""
    var cells = n * k
    var partial = not precision and max_fpr > 0.0 and max_fpr != 1.0
    var fold = _FOLD_AP if precision else (_FOLD_PARTIAL if partial else _FOLD_AUC)
    var plan = MetricProgramPlan()
    var inputs = _Inputs()
    var rows = _Rows(n)
    var s = inputs.take(plan, scores, cells)
    var y = inputs.take(plan, truth, n if classes else cells)
    rows.w = inputs.weights(plan, w, n)
    if classes:
        var hot = plan.scratch(cells)
        plan.stage_op("onehot", cells, [y, hot, n, k, _BY_ROW])
        y = hot
    var fpr = plan.input_f64(max_fpr) if partial else 0
    var res = MlRankScores()
    if avg == ML_SAMPLES:
        # a curve a row: the rows' flags lie as the curves read them, the scores are turned
        var turned = plan.scratch(cells)
        plan.stage_op("onehot", cells, [s, turned, n, k, _TURNED])
        var folds = plan.scratch(METRIC_FOLD_WORDS * n)
        _ = curve_fold_stages(plan, turned, n, y, MX_NONE, k, n, not precision, partial, max_fpr, folds)
        var wide = plan.scratch(2 * n)
        var flags = plan.scratch(n)
        var each = plan.scratch(n)
        plan.stage_op("rank_epi", n, [_RANK_CURVE_SCORE, folds, n, fold, wide, flags, MX_NONE, 0, 0, each, fpr])
        _one_group(plan, rows)
        var total = _sum_home(plan, rows, each, rows.w)
        var none = _table_of(plan, flags, n, [Int32(0), _bits(1.0), Int32(0), _bits(1.0)])
        var warned = _sum_home(plan, rows, none, MX_NONE)
        var lost = warned
        var weight = MX_NONE
        if rows.w >= 0:
            lost = _sum_home(plan, rows, none, rows.w)
            weight = _sum_home(plan, rows, MX_NONE, rows.w)
        if len(table) > 0:
            plan = side_coded(plan, 1, n, table)
        var arena = metric_inputs_run(route, plan, inputs.addresses, inputs.sizes)
        res.undefined = 1 if arena.f64(warned) != 0.0 else 0
        if not precision and arena.f64(lost) != 0.0:
            res.value = _NAN
        else:
            res.value = arena.f64(total) / (arena.f64(weight) if weight >= 0 else Float64(n))
        return res^
    var micro = avg == ML_MICRO
    var curves = 1 if micro else k
    var folds = plan.scratch(METRIC_FOLD_WORDS * curves)
    var cell_weights = MX_NONE
    if micro or avg == ML_WEIGHTED:
        cell_weights = _repeated(plan, rows.w, n, k)
    if micro:
        # every cell is a row of one curve
        _ = curve_fold_stages(plan, s, 1, y, cell_weights, cells, 1, not precision, partial, max_fpr, folds)
    else:
        var turned = plan.scratch(cells)
        plan.stage_op("onehot", cells, [y, turned, n, k, _TURNED])
        _ = curve_fold_stages(plan, s, k, turned, rows.w, n, k, not precision, partial, max_fpr, folds)
    var held = MX_NONE
    var support = 0
    var low = 0
    var whole = n
    if avg == ML_WEIGHTED:
        # the rows (or their weight) that hold each label
        var columns = plan.input_words(_columns(List[Int32](), k))
        var codes = _label_codes(plan, y, n, k, columns, k)
        var got = plan.group64(codes, cells, k, MX_NONE, cell_weights)
        held = got[1] if rows.w >= 0 else got[0]
        support = plan.want(plan.alloc(2 * k), 2 * k, -1, 1)
        if other != 0.0:
            low = plan.input_f64(other)
            if rows.w >= 0:
                _one_group(plan, rows)
                whole = _sum_home(plan, rows, MX_NONE, rows.w)
    if len(table) > 0:
        plan = side_coded(plan, 1, n, table)
    var each = plan.want(plan.alloc(2 * curves), 2 * curves, -1, 1)
    var flags = plan.want(plan.alloc(curves), curves, -1, 1)
    plan.stage_op("rank_epi", curves, [_RANK_CURVE_SCORE, folds, curves, fold, each, flags, held, 1 if rows.w >= 0 else 0,
                                       support, 0, fpr, low, whole])
    var mean = each
    if avg == ML_MACRO or avg == ML_WEIGHTED:
        mean = mc_stage_average(plan, each, support, k, MC_AVG_SUPPORTED if avg == ML_WEIGHTED else MC_AVG_PLAIN)
    var arena = metric_inputs_run(route, plan, inputs.addresses, inputs.sizes)
    if avg == ML_WEIGHTED:
        var sums = Float64(0.0)
        for c in range(k):  # small-loop(the labels: the sums of their columns)
            sums += arena.f64(support + 2 * c)
        if abs(sums) <= 1e-8:
            # scikit-learn's `_average_binary_score` answers 0 here before it scores a label, so it warns of none
            return res^
    var flag = _NO_POSITIVE if precision else _ONE_CLASS
    for c in range(curves):  # small-loop(the labels: their flags)
        if arena.i32(flags + c) == flag:
            res.undefined += 1
    if avg == ML_NONE:
        for c in range(k):  # small-loop(the labels: their scores)
            res.per.append(arena.f64(each + 2 * c))
        res.value = res.per[0]
        return res^
    res.value = arena.f64(mean)
    return res^


# ---------------------------------------------------------------- log loss, Brier score and their D^2


def ml_proba_run(route: MetricRoute, metric: Int, truth: Int, proba: Int, w: Int, n: Int, k: Int, one_column: Bool,
                 normalize: Bool, half: Bool, low: Float64, high: Float64, mut check: Int) raises -> Float64:
    """log_loss, brier_score_loss (`half`: times 0.5) or a D^2 score (`metric`: ML_LOG_LOSS ..) of n x k multilabel targets
    and their probabilities (`one_column`: n words p, read as the rows (1 - p, p) of two labels). A cell's code 0 stands for
    the number `low`, 1 for `high`: scikit-learn's LabelBinarizer hands these metrics the matrix as it was given, so targets
    of 0 and 2 are scored as 0 and 2. `check`: 0, or the first the probabilities fail of 1 finite, 2 within [0, 1], 3 a
    row's sum is one (metrics/mcls_classify_run.mojo `mc_proba_code`); the caller refuses the first two and warns of the
    third."""
    var cells = n * k
    var logs = metric == ML_LOG_LOSS or metric == ML_D2_LOG
    var d2 = metric == ML_D2_LOG or metric == ML_D2_BRIER
    var plan = MetricProgramPlan()
    var inputs = _Inputs()
    var rows = _Rows(n)
    var given = inputs.take(plan, proba, n if one_column else cells)
    var y = inputs.take(plan, truth, cells)
    rows.w = inputs.weights(plan, w, n)
    var checked = proba_stages(plan, given, ProbaShape(n, k, one_column))
    var flags = plan.want(checked[1], 3, -1, 1)
    var cell_weights = _repeated(plan, rows.w, n, k)
    var losses: Int  # logs: the summed cost of the cells of each code; else of every cell
    if logs:
        var zeros = plan.scratch(cells)
        plan.stage_op("pair_key", cells, [0, 0, zeros, 1, _KEY_ZERO])
        var loss = plan.scratch(cells)
        plan.stage_op("row_metric", cells, [checked[0], 1, zeros, loss, _ROW_LOGLOSS, 0, MX_NONE])
        losses = plan.group64(y, cells, 2, loss, cell_weights)[1]
        losses = plan.want(losses, 4, -1, 1)
    else:
        var numbers = _table_of(plan, y, cells, [_bits(Float32(low)), _bits(Float32(high))])
        var squares = _term(plan, cells, numbers, checked[0], _TERM_SQ, MX_NONE, False)
        var every = _Rows(cells)
        _one_group(plan, every)
        losses = _sum_home(plan, every, squares, cell_weights)
    var weight = MX_NONE
    if rows.w >= 0:
        _one_group(plan, rows)
        weight = _sum_home(plan, rows, MX_NONE, rows.w)
    var held = MX_NONE
    if d2:
        # the rows of each label whose code is 1: a group's size, or its weight
        var columns = plan.input_words(_columns(List[Int32](), k))
        var codes = _label_codes(plan, y, n, k, columns, k)
        var got = plan.group64(codes, cells, k, MX_NONE, cell_weights)
        held = plan.want(got[1], 2 * k, -1, 1) if rows.w >= 0 else plan.want(got[0], k + 1, -1, 1)
    var arena = metric_inputs_run(route, plan, inputs.addresses, inputs.sizes)
    check = 0
    for i in range(3):  # small-loop(3: the checks): fixed
        if check == 0 and arena.i32(flags + i) != 0:
            check = i + 1
    if check == 1 or check == 2:
        return _NAN  # (refused by the caller)
    var over = arena.f64(weight) if weight >= 0 else Float64(n)
    var total = arena.f64(losses)
    if logs:
        total = pinned_mul_f64(low, total) + pinned_mul_f64(high, arena.f64(losses + 2))
    if not d2:
        var value = total / over if normalize else total
        return pinned_mul_f64(0.5, value) if half else value
    # the same loss of each label's own frequency
    var base = Float64(0.0)
    for j in range(k):  # small-loop(the labels)
        var ones = arena.f64(held + 2 * j) if rows.w >= 0 else Float64(arena.i32(held + j + 1) - arena.i32(held + j))
        if logs:
            var told = pinned_mul_f64(high, ones) + pinned_mul_f64(low, over - ones)
            base += bitcast[DType.float64](share_log_cost64(bitcast[DType.uint64](told), bitcast[DType.uint64](over)))
        else:
            var share = ones / over
            base += pinned_mul_f64(share, 1.0 - share)
    if logs:
        if base == 0.0:
            raise Error("ZeroDivisionError: float division by zero")
        return 1.0 - total / base
    var gap = high - low
    return 1.0 - (total / over) / pinned_mul_f64(pinned_mul_f64(gap, gap), base)
