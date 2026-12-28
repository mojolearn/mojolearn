# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE METRICS OF MULTILABEL TARGETS: the programs and their typed runs (y_true a matrix of rows x labels whose cells say
whether the row holds the label). Called by the public functions (metrics/metrics_fn_multilabel.mojo) and by the scorers
(metrics/msel_scorer_run.mojo): one body for both.

INPUTS: a side is `n * k` int32 codes in row order, 1 where the row holds the label, else 0 (the caller maps its labels to
them: its class table, applied by the host or by the program's first stage); probabilities `n * k` float32; weights `n`
float32, one a row.

ONE BODY PER METRIC. No unit is written here: each program is made of the stages the one-dimensional metrics have.

  precision, recall, F, Jaccard   each label's hits, true and predicted sums (`group_sum` over the columns) into the
      averaged None, micro,       epilogue every label metric ends in (`cls_epi`, metrics/mcls_classify_run.mojo
      macro, weighted             `mc_epi_words`)
      averaged 'samples'          the same three sums of each ROW, one unit a row (`row_metric`'s sum of squares, which of
                                  cells 0 and 1 is their count), the row's ratio (`rank_epi` NDCG_ROW: a / b, 0 for a zero
                                  b) and the rows' weighted mean (`rank_epi` MEAN)
  log loss                        -log of the clipped probability of every cell the row holds (`row_metric` LOGLOSS, a cell
                                  a unit), summed over the held cells, over the rows
  Brier score                     (y - p)^2 of every cell (`reg_term` SQ), summed, over the rows
  D^2 of both                     1 - the loss / the loss of the labels' own frequencies

The F score of a row is (1 + b^2) tp / (b^2 true + pred), read as tp / (u true + v pred) with u = b^2 / (1 + b^2) and
v = 1 / (1 + b^2): the same number, and no beta overflows a float32.

DTYPES: the sums are float32 pairwise sums (x_metrics/common.mojo PairSum): of cells 0 and 1 they are exact up to 2^24 rows,
as the weighted sums of the one-dimensional metrics are read; the ratios of labels and every mean are binary64.

CARE: one program a call; nothing per row on the host. No state."""
from std.memory import bitcast
from core.arena_prog_run import MetricRoute, metric_inputs_run
from core.metrics_program_plan import MetricProgramPlan
from core.metric_codes import LBL_F1, LBL_JACCARD, LBL_PRECISION, LBL_RECALL
from metrics.mcls_classify_run import McEpi, mc_epi_words
from metrics.metrics_exp_common_run import MX_NONE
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

# the stages' own words: pair_key's modes (x_metrics/group.mojo), reg_term's terms (x_metrics/regression.mojo),
# row_metric's kinds (x_metrics/ranking.mojo), rank_epi's and reg_epi's (x_metrics/rank_epi.mojo, reg_epi.mojo)
comptime _KEY_CELL = 0
comptime _KEY_ZERO = 2
comptime _TERM_SQ = 0
comptime _TERM_PINBALL = 4
comptime _TERM_DIFF = 6
comptime _ROW_SQUARES = 1
comptime _ROW_LOGLOSS = 2
comptime _RANK_MEAN = 0
comptime _RANK_RATIO = 1
comptime _REG_MEAN = 0
comptime _REG_ASM = 2
comptime _REG_SIGN = 4
#: x_metrics/cls_epi.mojo CLS_HEAD
comptime _CLS_HEAD = 8
#: The least normal float32: a share of an F score that rounds to zero would read a row with a label as one without.
comptime _TINY = 1.1754943508222875e-38


def _bits(v: Float32) -> Int32:
    return bitcast[DType.int32](v)


struct _Cells(ImplicitlyCopyable, Movable):
    """A program's shape and the stages' common words: the zero key of every row (`rows`, and its one group's offsets and
    order `off` / `order`), the weights (`w`; MX_NONE: none)."""
    var n: Int
    var k: Int
    var rows: Int
    var off: Int
    var order: Int
    var w: Int

    def __init__(out self, n: Int, k: Int):
        self.n = n
        self.k = k
        self.rows = MX_NONE
        self.off = MX_NONE
        self.order = MX_NONE
        self.w = MX_NONE


def _one_group(mut plan: MetricProgramPlan, mut c: _Cells) raises:
    """Every row in one group: the group every sum over the rows is taken in (sorted once)."""
    c.rows = plan.scratch(c.n)
    plan.stage_op("pair_key", c.n, [0, 0, c.rows, 1, _KEY_ZERO])
    c.off = plan.scratch(2)
    c.order = plan.scratch(c.n)
    plan.stage_op("group_sort", 1, [c.rows, c.n, 1, c.off, c.order])


def _row_sums(mut plan: MetricProgramPlan, c: _Cells, values: Int, width: Int, weights: Int, dst: Int) raises:
    """dst[j] = the sum over the rows of values[r * width + j] x weights[r] (`values` MX_NONE: of the weights alone)."""
    plan.stage_op("group_sum", width, [c.off, c.order, values, width, weights, dst, width])


def _table_of(mut plan: MetricProgramPlan, codes: Int, count: Int, var table: List[Int32]) raises -> Int:
    """`count` words table[codes[t]] (a program-owned table of int32 words or of float32 bits)."""
    var at = plan.input_words(table^)
    var dst = plan.scratch(count)
    plan.stage_op("gather_i32", count, [at, codes, dst])
    return dst


def _term(mut plan: MetricProgramPlan, count: Int, y: Int, p: Int, width: Int, kind: Int, scalar: Int,
          broadcast: Bool) raises -> Int:
    """`count` words of reg_term `kind` over y and p (`broadcast`: p holds one word a column of `width`)."""
    var dst = plan.scratch(count)
    plan.stage_op("reg_term", count, [y, p, dst, width, kind, scalar, 1 if broadcast else 0])
    return dst


def _scaled(mut plan: MetricProgramPlan, count: Int, x: Int, by: Float64, zero: Int) raises -> Int:
    """`count` words by * x, x at least 0: the pinball term of x against 0."""
    return _term(plan, count, x, zero, 1, _TERM_PINBALL, plan.input_f32(by), True)


def _chosen(selected: List[Int32], k: Int) -> Int:
    return len(selected) if len(selected) > 0 else k


# ---------------------------------------------------------------- precision, recall, F and Jaccard


struct MlSetScores(Movable):
    """What `ml_set_run` answers: the averaged values (precision, recall, F; Jaccard in the first), or with average=None
    every label's (`per`, m each in that order) and the labels' true sums (`support`); `warn`: the metrics that met a zero
    denominator (bit 1 precision or Jaccard, 2 recall, 4 F)."""
    var values: List[Float64]
    var per: List[Float64]
    var support: List[Float64]
    var labels: Int
    var warn: Int

    def __init__(out self):
        self.values = List[Float64](length=3, fill=0.0)
        self.per = List[Float64]()
        self.support = List[Float64]()
        self.labels = 0
        self.warn = 0


def _label_sums(mut plan: MetricProgramPlan, c: _Cells, cells: Int, picks: Int, m: Int) raises -> Int:
    """Each label's sum of `cells` (n x k words 0 and 1) over the weighted rows; `picks` >= 0: of the m labels whose
    columns it holds, in their order."""
    if picks < 0:
        var dst = plan.alloc(c.k)
        _row_sums(plan, c, cells, c.k, c.w, dst)
        return dst
    var every = plan.scratch(c.k)
    _row_sums(plan, c, cells, c.k, c.w, every)
    var dst = plan.alloc(m)
    plan.stage_op("gather_i32", m, [every, picks, dst])
    return dst


def _held(mut plan: MetricProgramPlan, c: _Cells, cells: Int, mask: Int, one: Int, no_class: Int) raises -> Int:
    """How many of its labels each row holds in `cells`: one unit a row. `mask` >= 0: a word a column, 0 for a label that is
    counted and 1 for one that is not (the pinball term with alpha 1 of a cell against it: the cell, or 0)."""
    var counted = cells
    if mask >= 0:
        counted = _term(plan, c.n * c.k, cells, mask, c.k, _TERM_PINBALL, one, True)
    var dst = plan.scratch(c.n)
    # the Brier term of a row that holds no class: the sum of the squares of its cells
    plan.stage_op("row_metric", c.n, [counted, c.k, no_class, dst, _ROW_SQUARES, 0, MX_NONE])
    return dst


def _rows_mean(mut plan: MetricProgramPlan, c: _Cells, tp: Int, den: Int, zd: Int, one: Int) raises -> Tuple[Int, Int]:
    """The mean over the rows of tp / den, a row of no `den` read as `zd` has it (0: 0, 1: 1, 2: left out). (the binary64
    mean, the two words the zero test writes: the second is 1 when a row had no `den`)."""
    var flags = plan.alloc(2)
    plan.stage_op("reg_epi", c.n, [_REG_SIGN, c.n, den, flags])
    var ratio = plan.scratch(c.n)
    plan.stage_op("rank_epi", c.n, [_RANK_RATIO, tp, den, c.n, ratio])
    var total_weight = MX_NONE
    if zd != 0:
        # 1 for a row that has a `den`, else 0
        var defined = plan.scratch(c.n)
        plan.stage_op("rank_epi", c.n, [_RANK_RATIO, den, den, c.n, defined])
        if zd == 1:
            var less = _term(plan, c.n, defined, one, 1, _TERM_DIFF, one, True)  # defined - 1
            ratio = _term(plan, c.n, ratio, less, 1, _TERM_DIFF, one, False)
        else:
            total_weight = plan.scratch(1)
            _row_sums(plan, c, defined, 1, c.w, total_weight)
    if total_weight < 0 and c.w >= 0:
        total_weight = plan.scratch(1)
        _row_sums(plan, c, MX_NONE, 1, c.w, total_weight)
    var total = plan.scratch(1)
    _row_sums(plan, c, ratio, 1, c.w, total)
    var res = plan.alloc(2)
    plan.stage_op("rank_epi", 1, [_RANK_MEAN, total, c.n, total_weight, 1, 0, res])
    return (res, flags)


def ml_set_run(route: MetricRoute, jaccard: Bool, which: Int, avg: Int, truth: Int, pred: Int, w: Int, n: Int, k: Int,
               selected: List[Int32], zd: Int, fmode: Int, b2: Float64) raises -> MlSetScores:
    """Precision, recall and F (`which`: bits 1, 2 and 4, the ones averaged over the rows; a label average answers the
    three together) or Jaccard (`jaccard`) of n x k multilabel targets: `truth` and `pred` as the module note has them, `w`
    the weights (0: none), `selected` the columns that are scored, in their order (empty: every one), `avg` ML_*. `zd`,
    `fmode` and `b2` are the epilogue's (metrics/mcls_classify_run.mojo McEpi)."""
    var cells = n * k
    var m = _chosen(selected, k)
    var plan = MetricProgramPlan()
    var c = _Cells(n, k)
    var y = plan.input(cells)
    var p = plan.input(cells)
    if w != 0:
        c.w = plan.input(n)
    var one_bits = _bits(1.0)
    var both = plan.scratch(cells)
    plan.stage_op("pair_key", cells, [y, p, both, 2, _KEY_CELL])
    var hits = _table_of(plan, both, cells, [Int32(0), Int32(0), Int32(0), one_bits])
    var trues = _table_of(plan, y, cells, [Int32(0), one_bits])
    var preds = _table_of(plan, p, cells, [Int32(0), one_bits])
    _one_group(plan, c)
    var addresses: List[Int] = [truth, pred]
    var sizes: List[Int] = [cells, cells]
    if w != 0:
        addresses.append(w)
        sizes.append(n)
    var res = MlSetScores()
    res.labels = m
    if avg != ML_SAMPLES:
        var picks = MX_NONE
        if len(selected) > 0:
            picks = plan.input_words(selected.copy())
        var tp = _label_sums(plan, c, hits, picks, m)
        var tr = _label_sums(plan, c, trues, picks, m)
        var pr = _label_sums(plan, c, preds, picks, m)
        var at = mc_epi_words(plan, tp, tr, pr, m, 1, McEpi(0 if jaccard else 2, m, avg, zd, fmode, b2))
        var arena = metric_inputs_run(route, plan, addresses, sizes)
        res.warn = arena.i32(at)
        if avg == ML_NONE:
            for i in range(m if jaccard else 3 * m):  # small-loop(the labels' values)
                res.per.append(arena.f64(at + _CLS_HEAD + 2 * i))
            for i in range(m):  # small-loop(the labels' true sums)
                res.support.append(arena.f32(tr + i))
            return res^
        for i in range(1 if jaccard else 3):  # small-loop(the metrics: at most three)
            res.values[i] = arena.f64(at + 2 + 2 * i)
        return res^
    # ---- averaged over the rows
    var one = plan.input_f32(1.0)
    var zero = plan.input_f32(0.0)
    var mask = MX_NONE
    if len(selected) > 0:
        var words = List[Int32](length=k, fill=one_bits)
        for i in range(m):  # small-loop(the caller's labels)
            words[Int(selected[i])] = Int32(0)
        mask = plan.input_words(words^)
    var no_class = _table_of(plan, c.rows, n, [Int32(-1)])
    var tp = _held(plan, c, hits, mask, one, no_class)
    var tr = _held(plan, c, trues, mask, one, no_class)
    var pr = _held(plan, c, preds, mask, one, no_class)
    var at: List[Int] = [MX_NONE, MX_NONE, MX_NONE]
    var flags: List[Int] = [MX_NONE, MX_NONE, MX_NONE]
    for i in range(1 if jaccard else 3):  # small-loop(the metrics: at most three)
        if not jaccard and (which & (1 << i)) == 0:
            continue
        var den = pr
        if jaccard:
            # true + pred - tp
            den = _term(plan, n, tr, _term(plan, n, tp, pr, 1, _TERM_DIFF, one, False), 1, _TERM_DIFF, one, False)
        elif i == 1 or (i == 2 and fmode == 0):
            den = tr
        elif i == 2 and fmode == 2:
            var u = max(b2 / (1.0 + b2), _TINY)
            var v = max(1.0 / (1.0 + b2), _TINY)
            den = _term(plan, n, _scaled(plan, n, tr, u, zero), _scaled(plan, n, pr, -v, zero), 1, _TERM_DIFF, one, False)
        var got = _rows_mean(plan, c, tp, den, zd, one)
        at[i] = got[0]
        flags[i] = got[1]
    var arena = metric_inputs_run(route, plan, addresses, sizes)
    for i in range(3):  # small-loop(the metrics: three)
        if at[i] < 0:
            continue
        res.values[i] = arena.f64(at[i])
        # (an F of beta 0 or infinity is the precision or the recall, whose warning is theirs)
        if arena.i32(flags[i] + 1) != 0 and not (i == 2 and fmode != 2):
            res.warn |= 1 << i
    return res^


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


# ---------------------------------------------------------------- log loss, Brier score and their D^2


def ml_proba_run(route: MetricRoute, metric: Int, truth: Int, proba: Int, w: Int, n: Int, k: Int, one_column: Bool,
                 normalize: Bool, half: Bool, mut check: Int) raises -> Float64:
    """log_loss, brier_score_loss (`half`: times 0.5) or a D^2 score (`metric`: ML_LOG_LOSS ..) of n x k multilabel targets
    and their probabilities (`one_column`: n words p, read as the rows (1 - p, p) of two labels). `check`: 0, or the first
    the probabilities fail of 1 finite, 2 within [0, 1], 3 a row's sum is one (metrics/mcls_classify_run.mojo
    `mc_proba_code`); the caller refuses the first two and warns of the third."""
    var cells = n * k
    var logs = metric == ML_LOG_LOSS or metric == ML_D2_LOG
    var plan = MetricProgramPlan()
    var c = _Cells(n, k)
    var given = plan.input(n if one_column else cells)
    var y = plan.input(cells)
    if w != 0:
        c.w = plan.input(n)
    var read_rows = proba_stages(plan, given, ProbaShape(n, k, one_column))
    var s = read_rows[0]
    var flags = read_rows[1]
    _one_group(plan, c)
    var zeros = plan.scratch(cells)
    plan.stage_op("pair_key", cells, [0, 0, zeros, 1, _KEY_ZERO])
    var cell_weights = MX_NONE
    if w != 0:
        cell_weights = plan.scratch(cells)
        plan.stage_op("rep_rows", cells, [c.w, cell_weights, k])
    var total: Int
    var truths = MX_NONE
    if not logs or metric == ML_D2_LOG:
        truths = _table_of(plan, y, cells, [Int32(0), _bits(1.0)])
    if logs:
        var loss = plan.scratch(cells)
        plan.stage_op("row_metric", cells, [s, 1, zeros, loss, _ROW_LOGLOSS, 0, MX_NONE])
        # (a key of -1 drops the cell: a label the row does not hold)
        var held = _table_of(plan, y, cells, [Int32(-1), Int32(0)])
        total = plan.group(held, cells, 1, loss, 1, cell_weights, 1)[1]
    else:
        total = plan.group(zeros, cells, 1, _term(plan, cells, truths, s, k, _TERM_SQ, MX_NONE, False), 1, cell_weights,
                           1)[1]
    var res = plan.alloc(2)
    if metric == ML_LOG_LOSS or metric == ML_BRIER:
        var total_weight = MX_NONE
        if w != 0:
            total_weight = plan.scratch(1)
            _row_sums(plan, c, MX_NONE, 1, c.w, total_weight)
        plan.stage_op("rank_epi", 1, [_RANK_MEAN, total, n, total_weight, 1 if normalize else 0, 1 if half else 0, res])
    else:
        # the same loss of the labels' frequencies: each label's (weighted) rows over all of them
        var held_rows = plan.scratch(k)
        _row_sums(plan, c, truths, k, c.w, held_rows)
        var every = MX_NONE
        if w != 0:
            every = plan.scratch(1)
            _row_sums(plan, c, MX_NONE, 1, c.w, every)
        else:
            every = plan.input_f32(Float64(n))
        var wide = plan.scratch(k)
        plan.stage_op("rep_rows", k, [every, wide, k])
        var shares = plan.scratch(k)
        plan.stage_op("rank_epi", k, [_RANK_RATIO, held_rows, wide, k, shares])
        var base: Int
        if logs:
            var labels = plan.scratch(k)
            plan.stage_op("pair_key", k, [0, 0, labels, 1, _KEY_ZERO])
            var loss = plan.scratch(k)
            plan.stage_op("row_metric", k, [shares, 1, labels, loss, _ROW_LOGLOSS, 0, MX_NONE])
            base = plan.group(labels, k, 1, loss, 1, held_rows, 1)[1]
        else:
            base = plan.group(zeros, cells, 1, _term(plan, cells, truths, shares, k, _TERM_SQ, MX_NONE, True), 1,
                              cell_weights, 1)[1]
        var wide_total = plan.scratch(2)
        plan.stage_op("reg_epi", 1, [_REG_MEAN, 1, total, MX_NONE, 1, wide_total, MX_NONE, 0])
        var wide_base = plan.scratch(2)
        plan.stage_op("reg_epi", 1, [_REG_MEAN, 1, base, MX_NONE, 1, wide_base, MX_NONE, 0])
        plan.stage_op("reg_epi", 1, [_REG_ASM, 1, wide_total, wide_base, 0, res])
    var addresses: List[Int] = [proba, truth]
    var sizes: List[Int] = [n if one_column else cells, cells]
    if w != 0:
        addresses.append(w)
        sizes.append(n)
    var arena = metric_inputs_run(route, plan, addresses, sizes)
    check = 0
    for i in range(3):  # small-loop(3: the checks): fixed
        if check == 0 and arena.i32(flags + i) != 0:
            check = i + 1
    return arena.f64(res)
