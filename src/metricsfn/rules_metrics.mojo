# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE RULES OF THE METRICS (lane w918, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4; moved here
unchanged from autograd/function_rules_metrics.mojo by lane w1110c, whose distances are spatial/rules_distances.mojo), answered by
metricsfn/rule_rows_metrics.mojo. G is the gradient of the answer, w the sample weights (1 without), W their sum, e = y - q for
a true value y and a predicted one q. Each derivative is that of the function's own body (metrics/metrics_reg_run.mojo and
x_metrics/regression.mojo; x_metrics/ranking.mojo and rank_epi.mojo).

A MEAN of terms t, L = sum(w t) / W: dq = G w t_q / W, dy = G w t_y / W, dw = G (t - L) / W; its root R: over 2 R.
  squared            t = e^2                      t_q = -2 e
  absolute           |e|                          -sign(e)
  squared log        (log(1 + y) - log(1 + q))^2  -2 (log(1 + y) - log(1 + q)) / (1 + q)
  percentage         |e| / m, m = max(|y|, 2^-52)  -sign(e) / m; in y also -t sign(y) / m where |y| is the greater
  pinball            a e or (a - 1) e             -(a - 1/2 + sign(e) / 2)
  Tweedie, power p   the unit deviance            -2 e q^-p; in y 2 (y^(1-p) - q^(1-p)) / (1 - p), at p = 1 2 log(y / q)
A SCORE of terms t against those of a constant, u: S = 1 - sum(w t) / sum(w u): dq = -G w t_q / U, dy = G w ((1 - S) u_y -
t_y) / U, dw = G ((1 - S) u - t) / U, U = sum(w u). The constant is the mean or the quantile of y, or the classes' shares,
which makes U least, so its own movement adds nothing; where the quantile IS a value of y, that value carries the sum of
the others' slopes. r2_score, explained_variance_score (e less its mean), d2_tweedie_score, d2_pinball_score,
d2_absolute_error_score, and in the probabilities and weights d2_log_loss_score and d2_brier_score.
SEVERAL OUTPUTS: G is one a column ('raw_values'), or G over their number, or by the weights given; 'variance_weighted' is
the one score of all the columns' sums.
median_absolute_error, max_error: the one or two samples whose |e| the answer is.
log_loss (y the classes): -1 / P of the class that is true, 0 where the function clips P to [2^-23, 1 - 2^-23] (its answer
does not move there); brier_score_loss 2 (P - Y), halved as asked; hinge_loss on its active rows.

AT A CORNER THAT IS SERVED the answer is halfway between the two sides, as linalg.norm's of order 1 and the session's own
abs: e = 0 in a sum of |e| and of pinball terms; hinge_loss at a margin of 1.
REFUSED BEFORE A GRADIENT IS WRITTEN (autograd/function_rule_kit.mojo, THE GUARD): an answer that is not finite; a root score of
0 (a perfect fit); a constant y_true in a score; two samples that tie for the median, the greatest error or a pinball score's
quantile; y_true = 0 where the deviance's slope is infinite; a class label of 2^24 or more, which float32 does not tell from the
next.
NO RULE (`fn_metrics_words` says it): labels; the sample weights of median_absolute_error and of the pinball scores (an order
statistic steps with them).

WIDTHS. The functions compute in float32, the rules in the session's float32.
MEMORY of a backward: a constant number of arrays of the inputs' size, and no second run of the function but for the median of
several outputs averaged into one, which the answer does not hold; a matrix of probabilities without `labels` ranks y_true by
stats.rankdata, which reads the labels on the host, where the function itself encodes them. Every GUARD holds arrays of the
inputs' or the answer's size. All but the ranks runs on the session's device.
CARE: once per node and set of shapes; the loops are over outputs and arguments. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import (
    RuleProgram, RuleCall, RuleBuild, rule_mark, RULE_EPS, RULE_EQ, RULE_GT, RULE_LT, RULE_GE, RULE_LE, RULE_NE,
)
from autograd.function_rule_means import _average, _line_where, _one_less, _refuse_lines, _total

#: the rules' numbers (of lane w918's range 8886 .. 8899; the others are the distances')
comptime FN_RULE_METRICS_FIRST = 8886
comptime FN_RULE_METRICS_LAST = 8889
comptime _ERRORS = 8886
comptime _EXTREME = 8887
comptime _PROBABILITY = 8888
comptime _HINGE = 8889

# session operations the kit has no method for (autograd/ops_api.mojo OPS_*, nn_scatter.mojo, session_ops_extra.mojo)
comptime _LOG = 10
comptime _EXPAND = 71         # [dims...]
comptime _TOPK_INDICES = 181  # [k, axis, largest]
comptime _GATHER_AXIS = 182   # (x, ids) [axis]
comptime _CLIP = 56
comptime _CUMSUM = 75

# the terms of a regression metric
comptime _SQUARED = 0
comptime _ABSOLUTE = 1
comptime _SQUARED_LOG = 2
comptime _PERCENTAGE = 3
comptime _PINBALL = 4
comptime _DEVIANCE = 5
#: numpy's float64 epsilon, the least size mean_absolute_percentage_error divides by (x_metrics/regression.mojo EPS64)
comptime _LEAST_SIZE = Float32(2.220446049250313e-16)
#: the least finite float32: below every value a maximum is taken of
comptime _LEAST = Float32(-3.4028234e38)
#: 2^24: from here on a float32 does not hold every whole number
comptime _WHOLE = Float32(16777216)


def fn_metrics_find(name: String) raises -> Int:
    """The rule of metric `name`, -1 for none. Once per function node per session."""
    if not name.startswith("metrics."):
        return -1
    if name == "metrics.median_absolute_error" or name == "metrics.max_error":
        return _EXTREME
    if (name == "metrics.log_loss" or name == "metrics.brier_score_loss" or name == "metrics.d2_log_loss_score"
            or name == "metrics.d2_brier_score"):
        return _PROBABILITY
    if name == "metrics.hinge_loss":
        return _HINGE
    if name == "metrics.regression_report" or _term_of(name) >= 0:
        return _ERRORS
    return -1


def fn_metrics_words(name: String) raises -> String:
    """What the rule of `name` serves, for the refusal of what it does not; empty: every argument, or a function without a
    rule. Error path only."""
    var rule = fn_metrics_find(name)
    if rule == _EXTREME:
        return String(". Its rule serves y_true and y_pred: the answer steps with sample_weight")
    if name == "metrics.d2_pinball_score" or name == "metrics.d2_absolute_error_score":
        return String(". Its rule serves y_true and y_pred: the quantile it compares with steps with sample_weight")
    if rule == _ERRORS:
        return String(". Its rule serves y_true, y_pred and sample_weight")
    if rule == _PROBABILITY:
        return String(". Its rule serves y_proba and sample_weight, of classes given as whole numbers")
    if rule == _HINGE:
        return String(". Its rule serves pred_decision and sample_weight, of classes given as whole numbers")
    return String("")


def fn_metrics_rule(rule: Int, call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of `rule` for this node into `r`; False: no rule for these arguments (module note)."""
    if call.complex:
        return False
    if rule == _ERRORS:
        return _errors(call, r)
    if rule == _EXTREME:
        return _extreme(call, r)
    if rule == _PROBABILITY:
        return _probability(call, r)
    return _hinge(call, r)


def _columns(mut p: RuleProgram, k: Int) raises -> Int:
    """The numbers 1 .. k as one row (1, k)."""
    var ones = p.full([1, k], Float32(1))
    var shape = p.shapes[ones]
    return p.node(_CUMSUM, [ones], [1, 0, 0], List[Float32](), shape)


# ---------------------------------------------------------------- the regression metrics
def _term_of(name: String) -> Int:
    """The term of a mean or a score of regression, -1 for another function."""
    if (name == "metrics.mean_squared_error" or name == "metrics.root_mean_squared_error" or name == "metrics.r2_score"
            or name == "metrics.explained_variance_score"):
        return _SQUARED
    if name == "metrics.mean_absolute_error":
        return _ABSOLUTE
    if name == "metrics.mean_squared_log_error" or name == "metrics.root_mean_squared_log_error":
        return _SQUARED_LOG
    if name == "metrics.mean_absolute_percentage_error":
        return _PERCENTAGE
    if (name == "metrics.mean_pinball_loss" or name == "metrics.d2_pinball_score"
            or name == "metrics.d2_absolute_error_score"):
        return _PINBALL
    if (name == "metrics.mean_tweedie_deviance" or name == "metrics.d2_tweedie_score"
            or name == "metrics.mean_poisson_deviance" or name == "metrics.mean_gamma_deviance"):
        return _DEVIANCE
    return -1


def _log1p(mut p: RuleProgram, v: Int) raises -> Int:
    var dims = p.dims(v)
    return p.call(String("special.log1p"), [v], rule_mark(String("x"), 0), dims)


def _term(mut p: RuleProgram, kind: Int, y: Int, q: Int, option: Float64, value: Bool, pred: Bool,
          truth: Bool) raises -> List[Int]:
    """A term of the module's first table: [its value, its slope in q, its slope in y], -1 for one that `value`, `pred` or
    `truth` does not ask. `option`: pinball's alpha, the deviance's power."""
    var e = p.sub(y, q)
    var t = -1
    var by_q = -1
    var by_y = -1
    if kind == _SQUARED or (kind == _DEVIANCE and option == 0.0):
        if value:
            t = p.mul(e, e)
        if pred:
            by_q = p.scale(e, Float32(-2))
        if truth:
            by_y = p.scale(e, Float32(2))
        return [t, by_q, by_y]
    if kind == _ABSOLUTE:
        if value:
            t = p.abs(e)
        if pred or truth:
            by_y = p.sign(e)
        if pred:
            by_q = p.scale(by_y, Float32(-1))
        return [t, by_q, by_y]
    if kind == _SQUARED_LOG:
        var apart = p.sub(_log1p(p, y), _log1p(p, q))
        var one = p.number(q, Float32(1))
        if value:
            t = p.mul(apart, apart)
        if pred:
            by_q = p.div(p.scale(apart, Float32(-2)), p.add(q, one))
        if truth:
            by_y = p.div(p.scale(apart, Float32(2)), p.add(y, one))
        return [t, by_q, by_y]
    if kind == _PERCENTAGE:
        var size = p.abs(y)
        var least = p.number(size, _LEAST_SIZE)
        var above = p.compare(RULE_GT, size, least)
        var under = p.pick(above, size, least)
        var slope = p.div(p.sign(e), under)
        if value or truth:
            t = p.div(p.abs(e), under)
        if pred:
            by_q = p.scale(slope, Float32(-1))
        if truth:
            var turn = p.div(p.mul(t, p.sign(y)), under)
            by_y = p.sub(slope, p.mul(turn, above))
        return [t, by_q, by_y]
    if kind == _PINBALL:
        var half = p.scale(p.sign(e), Float32(0.5))
        var middle = p.number(half, Float32(option - 0.5))
        by_y = p.add(half, middle)
        if value:
            t = p.mul(by_y, e)
        if pred:
            by_q = p.scale(by_y, Float32(-1))
        return [t, by_q, by_y]
    # the unit deviance of power `option`, not 0
    if option == 1.0:
        if value:
            var names = rule_mark(String("x"), 0) + ", " + rule_mark(String("y"), 1)
            var dims = p.dims(e)
            t = p.scale(p.call(String("special.kl_div"), [y, q], names, dims), Float32(2))
        if pred:
            by_q = p.div(p.scale(e, Float32(-2)), q)
        if truth:
            by_y = p.scale(p._unary(_LOG, p.div(y, q)), Float32(2))
        return [t, by_q, by_y]
    if option == 2.0:
        if value:
            var ratio = p.div(y, q)
            var one = p.number(ratio, Float32(1))
            var over = p.sub(ratio, one)
            t = p.scale(p.sub(over, p._unary(_LOG, ratio)), Float32(2))
        if pred:
            by_q = p.div(p.scale(e, Float32(-2)), p.mul(q, q))
        if truth:
            by_y = p.scale(p.sub(p.reciprocal(q), p.reciprocal(y)), Float32(2))
        return [t, by_q, by_y]
    if pred:
        by_q = p.mul(p.scale(e, Float32(-2)), p.power(q, Float32(-option)))
    if value or truth:
        var zero = p.number(y, Float32(0))
        var positive = p.pick(p.compare(RULE_GT, y, zero), y, zero)  # (y below 0, at a power below 0, counts as 0)
        var less = 1.0 - option
        if truth:
            var rise = p.sub(p.power(positive, Float32(less)), p.power(q, Float32(less)))
            by_y = p.scale(rise, Float32(2.0 / less))
        if value:
            var two = 2.0 - option
            var first = p.scale(p.power(positive, Float32(two)), Float32(1.0 / (less * two)))
            var second = p.scale(p.mul(y, p.power(q, Float32(less))), Float32(1.0 / less))
            var third = p.scale(p.power(q, Float32(two)), Float32(1.0 / two))
            t = p.scale(p.add(p.sub(first, second), third), Float32(2))
    return [t, by_q, by_y]


def _shares(call: RuleCall, mut p: RuleProgram, g: Int, d: Int) raises -> Int:
    """The gradient of each output's own value, (1, d) or one number for all: `multioutput`."""
    if call.text("multioutput", String("")) == "raw_values":
        return p.reshape(g, [1, d])
    var one = p.reshape(g, [1, 1])
    var at = call.at("multioutput")
    if at < 0 or len(call.values[at].numbers) == 0:
        return p.scale(one, Float32(1.0 / Float64(d)))
    var total = 0.0
    for j in range(d):  # small-loop(the outputs' weights)
        total += call.values[at].numbers[j]
    var parts = List[Int]()
    for j in range(d):  # small-loop(the outputs' weights)
        parts.append(p.full([1, 1], Float32(call.values[at].numbers[j] / total)))
    return p.mul(one, p.join(parts, 1))


def _medians(mut p: RuleProgram, y: Int, q: Int, w: Int, answer: Int, d: Int) raises -> Int:
    """The median absolute error of each output, (1, d): the answer itself, or the function's own 'raw_values' where the
    answer is their average."""
    if p.shapes[answer].count() == d:
        return p.reshape(answer, [1, d])
    var args: List[Int] = [y, q]
    var members = rule_mark(String("y_true"), 0) + ", " + rule_mark(String("y_pred"), 1)
    if w >= 0:
        args.append(w)
        members += ", " + rule_mark(String("sample_weight"), 2)
    members += ", \"multioutput\": \"raw_values\""
    var values = p.call(String("metrics.median_absolute_error"), args, members, [d])
    return p.reshape(values, [1, d])


def _outputs_agree(call: RuleCall, d: Int) -> Bool:
    """The answer has the number of values `multioutput` says, and as many output weights as outputs."""
    var raw = call.text("multioutput", String("")) == "raw_values"
    var at = call.at("multioutput")
    if at >= 0 and len(call.values[at].numbers) > 0 and len(call.values[at].numbers) != d:
        return False
    return call.out_shape.count() == (d if raw else 1)


def _constant(mut p: RuleProgram, y: Int, w: Int) raises -> Int:
    """A line, one value a column of y: 1.0 where the values that count (w above 0) are all equal."""
    var up = y
    var down = p.scale(y, Float32(-1))
    if w >= 0:
        var zero = p.number(w, Float32(0))
        var counts = p.compare(RULE_GT, w, zero)
        var least = p.number(y, _LEAST)
        up = p.pick(counts, up, least)
        down = p.pick(counts, down, least)
    var width = p.add(p.largest(up, [0]), p.largest(down, [0]))
    return _line_where(p, RULE_EQ, width, Float32(0))


def _quantile(mut p: RuleProgram, y: Int, w: Int, alpha: Float64) raises -> Int:
    """The quantile (1, d) the pinball scores compare with: the first value of the sorted column at which the running weight
    reaches alpha of the whole, or its mean with the next where it reaches it exactly (x_metrics/regression.mojo
    `wpct_select`, the same numbers and the same tolerance). By the session's own sort and running sum, on its device: the
    library's stats.quantile answers on the host, and its `quantile` takes no weights. y (n, d); w (n, 1), or -1."""
    var n = p.dim(y, 0)
    var whole = p.shapes[y]
    var none = List[Float32]()
    var order = p.node(_TOPK_INDICES, [y], [n, 0, 0], none, whole)
    var up = p.node(_GATHER_AXIS, [y, order], [0], none, whole)
    var weight: Int
    if w < 0:
        weight = p.full([n, 1], Float32(1))
    else:
        var wide = p.node(_EXPAND, [w], [n, p.dim(y, 1)], none, whole)
        weight = p.node(_GATHER_AXIS, [wide, order], [0], none, whole)
    var shape = p.shapes[weight]
    var run = p.node(_CUMSUM, [weight], [0, 0, 0], none, shape)
    var total = p.narrow(run, 0, n - 1, 1)
    var goal = p.scale(total, Float32(alpha * 100.0) / Float32(100))
    var some = p.compare(RULE_GT, run, p.number(run, Float32(0)))
    var reached = p.mul(p.compare(RULE_GE, run, goal), some)
    var least = p.number(up, _LEAST)
    var down = p.scale(up, Float32(-1))
    var first = p.scale(p.largest(p.pick(reached, down, least), [0]), Float32(-1))
    var at = p.scale(p.largest(p.pick(reached, p.scale(run, Float32(-1)), least), [0]), Float32(-1))
    var beyond = p.compare(RULE_GT, run, at)
    var next = p.scale(p.largest(p.pick(beyond, down, least), [0]), Float32(-1))
    var over = p.sub(at, goal)
    var exact = p.compare(RULE_LE, over, p.number(over, RULE_EPS))
    var both = p.mul(exact, p.compare(RULE_GT, total, at))
    var middle = p.scale(p.add(first, next), Float32(0.5))
    return p.pick(both, middle, first)


def _errors(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The means and the scores of regression (module note, A MEAN and A SCORE)."""
    var yi = call.array("y_true")
    var qi = call.array("y_pred")
    var wi = call.array("sample_weight")
    if yi < 0 or qi < 0 or len(call.array_keys) != (3 if wi >= 0 else 2) or call.in_shapes[yi].ndim < 1:
        return False
    var name = call.name.copy()
    if name == "metrics.regression_report":
        if call.output == 0:
            name = String("metrics.mean_squared_error")
        elif call.output == 1:
            name = String("metrics.mean_absolute_error")
        else:
            name = String("metrics.r2_score")
    var kind = _term_of(name)
    var root = name.startswith("metrics.root_")
    var score = not (name.startswith("metrics.mean_") or root)
    var centred = name == "metrics.explained_variance_score"
    var option = 0.0
    if kind == _PINBALL:
        option = 0.5 if name == "metrics.d2_absolute_error_score" else call.real("alpha", 0.5)
    elif kind == _DEVIANCE:
        option = call.real("power", 0.0)
        if name == "metrics.mean_poisson_deviance":
            option = 1.0
        elif name == "metrics.mean_gamma_deviance":
            option = 2.0
    var n = call.in_shapes[yi].d[0]
    if n < 1:
        return False
    var d = call.in_shapes[yi].count() // n
    if call.in_shapes[qi].count() != n * d or not _outputs_agree(call, d):
        return False
    var by_y = r.wants(yi)
    var by_q = r.wants(qi)
    var by_w = r.wants(wi)
    var quantile = score and kind == _PINBALL
    if quantile and by_w:
        return False
    var given_y = r.keep_input(yi)
    var given_q = r.keep_input(qi)
    var given_w = r.keep_input(wi) if wi >= 0 else -1
    # the value of each output's mean, where the backward reads it: the answer, or the mean of the terms where the answer is
    # the outputs' average
    var each = call.out_shape.count() == d
    var levels = root or (by_w and not score)
    var answer = r.keep_answer() if levels and each else -1
    var g = r.gradient()
    var y = r.backward.reshape(r.backward.values(given_y, call.in_ids[yi]), [n, d])
    var q = r.backward.reshape(r.backward.values(given_q, call.in_ids[qi]), [n, d])
    var w = -1
    if wi >= 0:
        w = r.backward.reshape(r.backward.values(given_w, call.in_ids[wi]), [n, 1])
    if centred:
        # e less its mean is y - (q + that mean)
        var shift = _average(r.backward, r.backward.sub(y, q), w, n)
        q = r.backward.add(q, shift)
    var term = _term(r.backward, kind, y, q, option, by_w or score or (root and not each), by_q, by_y)
    var dq = -1
    var dy = -1
    var dw = -1
    if not score:
        var share = _shares(call, r.backward, g, d)
        var level = -1
        if levels and each:
            level = r.backward.reshape(answer, [1, d])
        elif levels:
            level = _average(r.backward, term[0], w, n)
            if root:
                level = r.backward.sqrt(level)
        if root:
            share = r.backward.scale(r.backward.div(share, level), Float32(0.5))
        if w < 0:
            share = r.backward.scale(share, Float32(1.0 / Float64(n)))
        else:
            share = r.backward.div(share, r.backward.sum(w, [0]))
        var rows = share if w < 0 else r.backward.mul(share, w)
        if by_q:
            dq = r.backward.mul(rows, term[1])
        if by_y:
            dy = r.backward.mul(rows, term[2])
        if by_w:
            var mean = r.backward.mul(level, level) if root else level
            dw = r.backward.sum(r.backward.mul(share, r.backward.sub(term[0], mean)), [1])
    else:
        var axes: List[Int] = [0]
        var share: Int
        if call.text("multioutput", String("")) == "variance_weighted":
            axes.append(1)  # (the mean of the scores by U is one score of the sums)
            share = r.backward.reshape(g, [1, 1])
        else:
            share = _shares(call, r.backward, g, d)
        var centre: Int
        if quantile:
            centre = _quantile(r.backward, y, w, option)
        else:
            centre = _average(r.backward, y, w, n)
        var flat = _term(r.backward, kind, y, centre, option, True, False, by_y)
        var under = _total(r.backward, flat[0], w, axes)
        var left = r.backward.div(_total(r.backward, term[0], w, axes), under)  # 1 - S
        var weight = r.backward.div(share, under)
        if by_q:
            var pulled = term[1] if w < 0 else r.backward.mul(term[1], w)
            dq = r.backward.scale(r.backward.mul(weight, pulled), Float32(-1))
        if by_y:
            var own = term[2] if w < 0 else r.backward.mul(term[2], w)
            var others = flat[2] if w < 0 else r.backward.mul(flat[2], w)
            if quantile:
                # the value the quantile is has no slope of its own (y - centre stays 0) and moves the others'
                var at = r.backward.compare(RULE_EQ, y, centre)
                others = r.backward.mul(others, _one_less(r.backward, at))
                var moved = r.backward.mul(r.backward.sum(others, [0]), at)
                others = r.backward.sub(others, moved)
            var apart = r.backward.sub(r.backward.mul(left, others), own)
            dy = r.backward.mul(weight, apart)
        if by_w:
            var apart = r.backward.sub(r.backward.mul(left, flat[0]), term[0])
            dw = r.backward.sum(r.backward.mul(weight, apart), [1])
    # (each laid out as its input is: r.give sums from the right, and a vector's rows are the first axis here)
    if by_q:
        r.give(qi, r.backward.reshape(dq, call.in_shapes[qi].dims()))
    if by_y:
        r.give(yi, r.backward.reshape(dy, call.in_shapes[yi].dims()))
    if by_w:
        r.give(wi, r.backward.reshape(dw, call.in_shapes[wi].dims()))
    # the conditions
    var lines = List[Int]()
    var words = String("the answer is not a finite number")
    if root and each:
        lines.append(_line_where(r.guard, RULE_EQ, r.n, Float32(0)))
    if (root and not each) or score or (kind == _DEVIANCE and by_y):
        var there = r.guard.reshape(r.guard.values(yi, call.in_ids[yi]), [n, d])
        var weights = -1
        if wi >= 0:
            weights = r.guard.reshape(r.guard.values(wi, call.in_ids[wi]), [n, 1])
        if root and not each:
            var guess = r.guard.reshape(r.guard.values(qi, call.in_ids[qi]), [n, d])
            var errors = _term(r.guard, kind, there, guess, option, True, False, False)
            lines.append(_line_where(r.guard, RULE_EQ, _average(r.guard, errors[0], weights, n), Float32(0)))
        if score:
            lines.append(_constant(r.guard, there, weights))
            words = String("y_true is constant in an output (or the score is not a finite number), where the score jumps")
        if kind == _DEVIANCE and by_y and option >= 1.0 and option < 2.0:
            lines.append(_line_where(r.guard, RULE_EQ, there, Float32(0)))
            words += ", or a value of y_true is 0, where the deviance has an infinite derivative"
        if quantile and by_y:
            var centre = _quantile(r.guard, there, weights, option)
            var count = r.guard.sum(r.guard.compare(RULE_EQ, there, centre), [0])
            lines.append(_line_where(r.guard, RULE_GT, count, Float32(1)))
            words += ", or two samples share the quantile it is compared with"
    if root:
        words = String("every prediction of an output is exact, where the root of its mean error has no derivative")
    _refuse_lines(r, lines^, words)
    return True


def _middle(mut p: RuleProgram, t: Int, v: Int, w: Int) raises -> Int:
    """The part of each error t (n, d) in the weighted median v (1, d) of its column: 1 for the one that is it, 1/2 each
    for the two about it (metrics/metrics_reg_run.mojo `percentile`: the value at half the weight, or the mean of it and
    the next)."""
    var hit = p.compare(RULE_EQ, t, v)
    var below = p.compare(RULE_LT, t, v)
    var above = p.compare(RULE_GT, t, v)
    if w >= 0:
        var zero = p.number(w, Float32(0))
        var counts = p.compare(RULE_GT, w, zero)
        hit = p.mul(hit, counts)
        below = p.mul(below, counts)
        above = p.mul(above, counts)
    var least = p.number(t, _LEAST)
    var low = p.largest(p.pick(below, t, least), [0])
    var high = p.scale(p.largest(p.pick(above, p.scale(t, Float32(-1)), least), [0]), Float32(-1))
    var at_low = p.mul(p.compare(RULE_EQ, t, low), below)
    var at_high = p.mul(p.compare(RULE_EQ, t, high), above)
    var between = _one_less(p, p.largest(hit, [0]))
    var halves = p.scale(p.mul(p.add(at_low, at_high), between), Float32(0.5))
    return p.add(hit, halves)


def _extreme(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """median_absolute_error and max_error: G sign(e) at the samples whose |e| the answer is."""
    var yi = call.array("y_true")
    var qi = call.array("y_pred")
    var wi = call.array("sample_weight")
    var median = call.name == "metrics.median_absolute_error"
    if yi < 0 or qi < 0 or len(call.array_keys) != (3 if wi >= 0 else 2) or call.in_shapes[yi].ndim < 1 or r.wants(wi):
        return False
    var n = call.in_shapes[yi].d[0]
    if n < 1:
        return False
    var d = call.in_shapes[yi].count() // n
    if call.in_shapes[qi].count() != n * d or not _outputs_agree(call, d):
        return False
    var given_y = r.keep_input(yi)
    var given_q = r.keep_input(qi)
    var given_w = r.keep_input(wi) if wi >= 0 else -1
    var answer = r.keep_answer()
    var g = r.gradient()
    var share = _shares(call, r.backward, g, d)
    var made = _chosen(call, r.backward, median, given_y, given_q, given_w, answer, n, d)
    var dy = r.backward.mul(r.backward.mul(made[0], r.backward.sign(made[2])), share)
    r.give(yi, r.backward.reshape(dy, call.in_shapes[yi].dims()))
    if r.wants(qi):
        var dq = r.backward.scale(dy, Float32(-1))
        r.give(qi, r.backward.reshape(dq, call.in_shapes[qi].dims()))
    var there = _chosen(call, r.guard, median, yi, qi, wi, r.n, n, d)
    var count = r.guard.sum(there[0], [0])
    var lines: List[Int] = [
        _line_where(r.guard, RULE_NE, count, Float32(1)), _line_where(r.guard, RULE_EQ, there[1], Float32(0)),
    ]
    var words = String("two samples tie for the greatest error, or it is 0, where it has no derivative")
    if median:
        words = String("two samples tie for the median error of an output, or it is 0, where it has no derivative")
    _refuse_lines(r, lines^, words)
    return True


def _chosen(call: RuleCall, mut p: RuleProgram, median: Bool, given_y: Int, given_q: Int, given_w: Int, answer: Int,
            n: Int, d: Int) raises -> List[Int]:
    """[the part of each sample's |e| in the answer (n, d), the answer of each output (1, d), e]."""
    var y = p.reshape(p.values(given_y, call.in_ids[call.array("y_true")]), [n, d])
    var q = p.reshape(p.values(given_q, call.in_ids[call.array("y_pred")]), [n, d])
    var e = p.sub(y, q)
    var size = p.abs(e)
    if not median:
        var top = p.largest(size, [0])
        return [p.compare(RULE_EQ, size, top), top, e]
    var w = -1
    if given_w >= 0:
        w = p.reshape(p.values(given_w, call.in_ids[call.array("sample_weight")]), [n, 1])
    var each = _medians(p, given_y, given_q, given_w, answer, d)
    return [_middle(p, size, each, w), each, e]


# ---------------------------------------------------------------- the metrics of probabilities and decisions
def _classes(mut p: RuleProgram, y: Int, labels: Int, n: Int, k: Int) raises -> Int:
    """1.0 at each row's class (n, k), the classes in sorted order: a class's place is the number of `labels` below it, or
    its dense rank among the labels y (n, 1) holds."""
    var place: Int
    if labels >= 0:
        var row = p.reshape(labels, [1, k])
        var before = p.sum(p.compare(RULE_LT, row, y), [1])
        var one = p.number(before, Float32(1))
        place = p.add(before, one)
    else:
        var ranks = p.call(String("stats.rankdata"), [p.reshape(y, [n])],
                           rule_mark(String("a"), 0) + ", \"method\": \"dense\"", [n])
        place = p.reshape(ranks, [n, 1])
    return p.compare(RULE_EQ, place, _columns(p, k))


def _label_lines(call: RuleCall, mut r: RuleBuild, yi: Int, li: Int) raises -> List[Int]:
    """Lines of the guard: 1.0 for each class label of y_true and of `labels` that float32 may take for another."""
    var lines = List[Int]()
    var given: List[Int] = [yi, li]
    for k in range(2):  # small-loop(y_true and labels)
        if given[k] >= 0:
            var size = r.guard.abs(r.guard.values(given[k], call.in_ids[given[k]]))
            lines.append(_line_where(r.guard, RULE_GE, size, _WHOLE))
    return lines^


def _all_one(mut p: RuleProgram, y: Int, top: Int) raises -> Int:
    """1.0 (1, 1) where every label of y is its greatest, `top`."""
    var least = p.scale(p.largest(p.scale(y, Float32(-1)), [0]), Float32(-1))
    return p.compare(RULE_EQ, least, top)


def _positive(call: RuleCall, mut p: RuleProgram, y: Int, labels: Int) raises -> Int:
    """1.0 (n, 1) where a row is of the positive class of one-column probabilities: the greater of `labels` (log_loss),
    pos_label, else 1 of the classes {0}, {1}, {-1}, {0, 1} or {-1, 1} and the greatest label of any other."""
    if labels >= 0:
        var top = p.worst(labels)
        return p.compare(RULE_EQ, y, p.reshape(top, [1, 1]))
    if call.at("pos_label") >= 0:
        return p.compare(RULE_EQ, y, p.number(y, Float32(call.real("pos_label", 1.0))))
    var top = p.largest(y, [0])
    var flag = p.compare(RULE_EQ, y, top)
    var zero = p.number(top, Float32(0))
    var minus = p.number(top, Float32(-1))
    var neither = p.add(p.compare(RULE_EQ, top, zero), p.compare(RULE_EQ, top, minus))
    var alone = p.mul(_all_one(p, y, top), neither)  # (only 0, or only -1: the positive class 1 has no row)
    return p.mul(flag, _one_less(p, alone))


def _clipped(mut p: RuleProgram, v: Int) raises -> Int:
    """v within [2^-23, 1 - 2^-23] (x_metrics/ranking.mojo `_clip01`)."""
    var shape = p.shapes[v]
    return p.node(_CLIP, [v], List[Int](), [RULE_EPS, Float32(1) - RULE_EPS], shape)


def _probability(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """log_loss, brier_score_loss, d2_log_loss_score, d2_brier_score: t a row, its slopes in the row's probabilities."""
    var yi = call.array("y_true")
    var pi = call.array("y_proba")
    var wi = call.array("sample_weight")
    var li = call.array("labels")
    if yi < 0 or pi < 0 or r.wants(yi) or r.wants(li) or call.is_text("pos_label") or call.in_shapes[pi].ndim < 1:
        return False
    if len(call.array_keys) != 2 + (1 if wi >= 0 else 0) + (1 if li >= 0 else 0):
        return False
    var n = call.in_shapes[pi].d[0]
    var k = call.in_shapes[pi].count() // max(n, 1)
    if n < 1 or call.in_shapes[yi].count() != n:
        return False
    var one_column = k == 1
    var logs = call.name == "metrics.log_loss" or call.name == "metrics.d2_log_loss_score"
    var score = call.name.startswith("metrics.d2_")
    if one_column and call.name != "metrics.log_loss":
        li = -1  # (labels names the columns of a matrix; one column reads pos_label)
    if li >= 0 and not one_column and call.in_shapes[li].count() != k:
        return False
    var by_w = r.wants(wi)
    var given_y = r.keep_input(yi)
    var given_p = r.keep_input(pi)
    var given_w = r.keep_input(wi) if wi >= 0 else -1
    var given_l = r.keep_input(li) if li >= 0 else -1
    var mean = not score and (call.name != "metrics.log_loss" or call.truth("normalize", True))
    var answer = r.keep_answer() if by_w and mean else -1
    var g = r.gradient()
    var y = r.backward.reshape(r.backward.values(given_y, call.in_ids[yi]), [n, 1])
    var proba = r.backward.reshape(r.backward.values(given_p, call.in_ids[pi]), [n, k])
    var w = -1
    if wi >= 0:
        w = r.backward.reshape(r.backward.values(given_w, call.in_ids[wi]), [n, 1])
    var labels = r.backward.values(given_l, call.in_ids[li]) if li >= 0 else -1
    # the row's class: of one column its flag (n, 1), of k its place (n, k)
    var own: Int
    if one_column:
        own = _positive(call, r.backward, y, labels)
    else:
        own = _classes(r.backward, y, labels, n, k)
    var t = -1
    var slope: Int
    if logs:
        var chance: Int
        var side = own
        if one_column:
            chance = r.backward.pick(own, proba, _one_less(r.backward, proba))
            var twice = r.backward.scale(own, Float32(2))
            side = r.backward.sub(twice, r.backward.number(twice, Float32(1)))
        else:
            chance = r.backward.sum(r.backward.mul(own, proba), [1])
        var held = _clipped(r.backward, chance)
        var moves = r.backward.compare(RULE_EQ, held, chance)
        slope = r.backward.scale(r.backward.mul(r.backward.div(moves, held), side), Float32(-1))
        if by_w or score:
            t = r.backward.scale(r.backward._unary(_LOG, held), Float32(-1))
    else:
        var apart = r.backward.sub(proba, own)
        # a column of one counts its two classes; halved: 'auto' of at most two classes, or as asked
        var half = one_column or k < 3
        if call.named("scale_by_half") and call.text("scale_by_half", String("")) != "auto":
            half = call.truth("scale_by_half", False)
        var factor = 2.0 if one_column else 1.0
        if half and not score:
            factor *= 0.5
        slope = r.backward.scale(apart, Float32(2.0 * factor))
        if by_w or score:
            t = r.backward.scale(r.backward.sum(r.backward.mul(apart, apart), [1]), Float32(factor))
    var share = r.backward.reshape(g, [1, 1])
    var dw = -1
    if score:
        # against the classes' shares, pi = sum(w Y) / W
        var member = own
        if one_column:
            member = r.backward.join([_one_less(r.backward, own), own], 1)
        var shares = _average(r.backward, member, w, n)
        var flat: Int
        if logs:
            var log_of = r.backward._unary(_LOG, _clipped(r.backward, shares))
            flat = r.backward.scale(r.backward.sum(r.backward.mul(member, log_of), [1]), Float32(-1))
        else:
            var apart = r.backward.sub(member, shares)
            flat = r.backward.sum(r.backward.mul(apart, apart), [1])
        var under = _total(r.backward, flat, w, [0])
        var left = r.backward.div(_total(r.backward, t, w, [0]), under)  # 1 - S
        share = r.backward.scale(r.backward.div(share, under), Float32(-1))
        if by_w:
            dw = r.backward.mul(share, r.backward.sub(t, r.backward.mul(left, flat)))
    else:
        if mean:
            if w < 0:
                share = r.backward.scale(share, Float32(1.0 / Float64(n)))
            else:
                share = r.backward.div(share, r.backward.sum(w, [0]))
        if by_w:
            var over = t
            if mean:
                over = r.backward.sub(t, r.backward.reshape(answer, [1, 1]))
            dw = r.backward.mul(share, over)
    if r.wants(pi):
        var rows = share if w < 0 else r.backward.mul(share, w)
        var dp = r.backward.mul(rows, slope)
        r.give(pi, r.backward.reshape(dp, call.in_shapes[pi].dims()))
    if by_w:
        r.give(wi, r.backward.reshape(dw, call.in_shapes[wi].dims()))
    var lines = _label_lines(call, r, yi, li)
    _refuse_lines(r, lines^, String("the answer is not a finite number (every sample of one class, ")
                  +"or no weight), or a class label is 2^24 or more, which float32 does not tell from the next")
    return True


def _hinge(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """hinge_loss: t = max(0, 1 - m), m = +-s of a vector, or the class's score less the greatest other."""
    var yi = call.array("y_true")
    var si = call.array("pred_decision")
    var wi = call.array("sample_weight")
    var li = call.array("labels")
    if yi < 0 or si < 0 or r.wants(yi) or r.wants(li) or call.in_shapes[si].ndim < 1:
        return False
    if len(call.array_keys) != 2 + (1 if wi >= 0 else 0) + (1 if li >= 0 else 0):
        return False
    var n = call.in_shapes[si].d[0]
    var k = call.in_shapes[si].count() // max(n, 1)
    if n < 1 or call.in_shapes[yi].count() != n or (li >= 0 and k > 1 and call.in_shapes[li].count() != k):
        return False
    var by_w = r.wants(wi)
    var given_y = r.keep_input(yi)
    var given_s = r.keep_input(si)
    var given_w = r.keep_input(wi) if wi >= 0 else -1
    var given_l = r.keep_input(li) if li >= 0 else -1
    var answer = r.keep_answer() if by_w else -1
    var g = r.gradient()
    var made = _margins(call, r.backward, given_y, given_s, given_l, n, k)
    var w = -1
    if wi >= 0:
        w = r.backward.reshape(r.backward.values(given_w, call.in_ids[wi]), [n, 1])
    var share = r.backward.reshape(g, [1, 1])
    if w < 0:
        share = r.backward.scale(share, Float32(1.0 / Float64(n)))
    else:
        share = r.backward.div(share, r.backward.sum(w, [0]))
    var half = r.backward.scale(r.backward.sign(made[0]), Float32(0.5))
    var active = r.backward.add(half, r.backward.number(half, Float32(0.5)))
    if r.wants(si):
        var rows = r.backward.mul(share, active)
        if w >= 0:
            rows = r.backward.mul(rows, w)
        var ds = r.backward.mul(rows, made[1])
        r.give(si, r.backward.reshape(ds, call.in_shapes[si].dims()))
    if by_w:
        var zero = r.backward.number(made[0], Float32(0))
        var t = r.backward.pick(r.backward.compare(RULE_GT, made[0], zero), made[0], zero)
        var over = r.backward.sub(t, r.backward.reshape(answer, [1, 1]))
        r.give(wi, r.backward.reshape(r.backward.mul(share, over), call.in_shapes[wi].dims()))
    var lines = _label_lines(call, r, yi, li)
    if k > 1:
        var there = _margins(call, r.guard, yi, si, li, n, k)
        var zero = r.guard.number(there[0], Float32(0))
        var counts = r.guard.compare(RULE_GE, there[0], zero)
        lines.append(_line_where(r.guard, RULE_GT, r.guard.mul(there[2], counts), Float32(1)))
    _refuse_lines(r, lines^, String("two other classes tie for the greatest decision of a row within its margin, or the answer ")
                  + "is not a finite number, or a class label is 2^24 or more, which float32 does not tell from the next")
    return True


def _margins(call: RuleCall, mut p: RuleProgram, given_y: Int, given_s: Int, given_l: Int, n: Int,
             k: Int) raises -> List[Int]:
    """[1 - m (n, 1), its slope in the decisions, how many classes are the greatest other (-1 of a vector)]."""
    var y = p.reshape(p.values(given_y, call.in_ids[call.array("y_true")]), [n, 1])
    var s = p.reshape(p.values(given_s, call.in_ids[call.array("pred_decision")]), [n, k])
    var labels = -1
    if given_l >= 0:
        labels = p.values(given_l, call.in_ids[call.array("labels")])
    if k == 1:
        # the second of two classes is +1; with one class every row is -1
        var top: Int
        var flag: Int
        if labels >= 0:
            top = p.reshape(p.worst(labels), [1, 1])
            flag = p.compare(RULE_EQ, y, top)
            if p.shapes[labels].count() < 2:
                flag = p.full([n, 1], Float32(0))
        else:
            top = p.largest(y, [0])
            flag = p.mul(p.compare(RULE_EQ, y, top), _one_less(p, _all_one(p, y, top)))
        var twice = p.scale(flag, Float32(2))
        var side = p.sub(twice, p.number(twice, Float32(1)))
        return [_one_less(p, p.mul(side, s)), p.scale(side, Float32(-1)), -1]
    var own = _classes(p, y, labels, n, k)
    var mine = p.sum(p.mul(own, s), [1])
    var others = p.pick(own, p.number(s, _LEAST), s)
    var best = p.largest(others, [1])
    var at_best = p.compare(RULE_EQ, others, best)
    return [_one_less(p, p.sub(mine, best)), p.sub(at_best, own), p.sum(at_best, [1])]
