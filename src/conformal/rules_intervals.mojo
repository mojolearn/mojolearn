# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""CONFORMAL INTERVALS AS THEIR OWN FORMULAS (lanes w1106 and w1106g; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4; beside the
functions since lane w1110d, answered by conformal/rule_rows_conformal.mojo): an end is a prediction less or plus one residual,
which one is constant between the points where it changes (autograd/function_rule_state.mojo).

  conformal.split_conformal_interval           the prediction less and plus the k-th smallest residual (times sigma)
  conformal.regression_mean_width_score        a mean of hi - lo
  conformal.cross_conformal_interval, conformalized_quantile_interval   the residual its rank names
  conformal.adaptive_conformal_interval        the residual the answered width is

REFUSED in words: confidence levels whose interval is infinite.

A TIE (audit w1268a): of equal numbers at the rank an end names, the gradient is that of the one the stable sort puts there, the
convention of a sort's own derivative (torch.sort): one of the derivatives on the two sides, not 0. It is not refused, since rows of one
fold with one residual tie at every X, where their ends move together.

THE CHECK of the last three: where a formula does not give the function's own answer to 0.002 of its size, the backward is refused in
words. A pair table holds at most 67,108,864 numbers.

CARE: once per node, output and set of shapes; the loops are over the confidence levels. State: none. Unsafe memory operations:
none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ
from autograd.function_rule_rows import MOST_ROWS, _column, _least, _ranked, _row
from autograd.function_rule_state import RuleStatement, stated_beside, stated_checked
from autograd.function_rule_steps import _index

#: the split intervals and their width; and those that write the function's answer again (`stated_checked`)
comptime SPLIT_INTERVALS = 21106
comptime CHECKED_INTERVALS = 21111

comptime _MOST_VALUES = 67108864
comptime _FAR = 1e30


def intervals_find(name: String) -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    if name == "conformal.split_conformal_interval" or name == "conformal.regression_mean_width_score":
        return SPLIT_INTERVALS
    var checked = (name == "conformal.cross_conformal_interval" or name == "conformal.conformalized_quantile_interval"
                   or name == "conformal.adaptive_conformal_interval")
    return CHECKED_INTERVALS if checked else -1


def intervals_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if intervals_find(name) < 0:
        return String("")
    if name == "conformal.regression_mean_width_score":
        return String(". Its rule serves dense real matrices, with respect to y_intervals")
    if name == "conformal.split_conformal_interval":
        return String(". Its rule serves the predictions, the targets and sigma, where every interval is finite")
    return String(". Its rule serves the predictions and the targets, where the ends are finite; of tied numbers, the one the sort puts first")


def intervals_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula, -1 where these arguments have none here; an argument the method does not read (the whole fit's
    predictions, by 'plus') has the gradient 0."""
    var made = _formula_of(call, s)
    return stated_beside(s, made) if made >= 0 else -1


def _formula_of(call: RuleCall, mut s: RuleStatement) raises -> Int:
    if call.complex or call.output != 0:
        return -1
    if call.name == "conformal.split_conformal_interval":
        return _interval(call, s)
    if call.name == "conformal.adaptive_conformal_interval":
        return _adaptive(call, s)
    if call.name == "conformal.conformalized_quantile_interval":
        return _corrected(call, s)
    if call.name == "conformal.cross_conformal_interval":
        return _crossed(call, s)
    var intervals = s.arg(String("y_intervals"))  # (rows, 2, levels), or (rows, 2) of one level
    if intervals >= 0 and s.p.rank(intervals) == 2:
        intervals = s.p.reshape(intervals, [s.p.dim(intervals, 0), s.p.dim(intervals, 1), 1])
    if intervals < 0 or s.p.rank(intervals) != 3 or s.p.dim(intervals, 1) != 2:
        return -1
    # (hi - lo as conformal/words.mojo `cw_width_chunk` adds it: a crossed interval's width is below 0, not turned)
    var width = s.p.sub(s.p.narrow(intervals, 1, 1, 1), s.p.narrow(intervals, 1, 0, 1))
    return s.p.line(s.mean(width, [0]))


def _rank_at_least(count: Int, level: Float64) -> Int:
    """The ceiling of one float64 product (conformal/common.mojo `rank_at_least`)."""
    var product = Float64(count) * level
    var k = Int(product)
    return k + 1 if Float64(k) < product else k


def _ends(mut s: RuleStatement, low: Int, high: Int) raises -> Int:
    """(rows, 2, levels) of the two ends (rows, levels)."""
    var rows = s.p.dim(low, 0)
    var levels = s.p.dim(low, 1)
    return s.p.join([s.p.reshape(low, [rows, 1, levels]), s.p.reshape(high, [rows, 1, levels])], 1)


def _interval(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var given = s.arg(String("y_pred"))
    var y = s.arg(String("y_conformalize"))
    var told = s.arg(String("y_pred_conformalize"))
    if given < 0 or y < 0 or told < 0 or s.p.shapes[y].count() != s.p.shapes[told].count() or call.out_shape.ndim != 3:
        return -1
    var rows = s.p.shapes[given].count()
    var m = s.p.shapes[y].count()
    var levels = List[Float64]()
    var at = call.at("confidence_level")
    if at >= 0 and len(call.values[at].numbers) > 0:
        levels = call.values[at].numbers.copy()
    else:
        levels.append(call.real("confidence_level", 0.9))
    if s.arg(String("confidence_level")) >= 0 or call.out_shape.d[0] != rows or call.out_shape.d[2] != len(levels):
        return -1
    var residuals = s.p.abs(s.p.sub(s.p.line(y), s.p.line(told)))
    var spread = -1
    if call.text("conformity_score", String("absolute")) != "absolute":
        spread = s.arg(String("sigma"))
        var known = s.arg(String("sigma_conformalize"))
        if spread < 0 or known < 0 or s.p.shapes[spread].count() != rows or s.p.shapes[known].count() != m:
            return -1
        spread = s.p.reshape(spread, [rows, 1, 1])
        residuals = s.p.div(residuals, s.p.line(known))
    var ordered = s.sorted(s.p.reshape(residuals, [1, m]))
    var half = List[Int]()
    for l in range(len(levels)):  # small-loop(the confidence levels)
        var k = _rank_at_least(m + 1, levels[l])
        if k > m and not call.truth("allow_infinite_bounds", False):
            k = m  # (more coverage than the rows certify: the largest residual, `order_stat`'s clip)
        if k < 1 or k > m:
            return -1
        half.append(s.p.reshape(s.p.narrow(ordered, 1, k - 1, 1), [1, 1, 1]))
    var width = s.p.join(half, 2)  # (1, 1, levels)
    if spread >= 0:
        width = s.p.mul(width, spread)
    var middle = s.p.add(s.p.reshape(given, [rows, 1, 1]), s.p.full([1, 1, len(levels)], Float32(0)))
    return s.p.join([s.p.sub(middle, width), s.p.add(middle, width)], 1)


def _corrected(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var low = s.arg(String("y_pred_low"))
    var high = s.arg(String("y_pred_high"))
    var y = s.arg(String("y_conformalize"))
    var under = s.arg(String("y_pred_low_conformalize"))
    var over = s.arg(String("y_pred_high_conformalize"))
    if low < 0 or high < 0 or y < 0 or under < 0 or over < 0 or s.arg(String("confidence_level")) >= 0:
        return -1
    var m = s.p.shapes[y].count()
    var level = call.real("confidence_level", 0.9)
    var target = _row(s, y)
    var below = s.p.sub(_row(s, under), target)
    var above = s.p.sub(target, _row(s, over))
    var ends = List[Int]()
    if call.truth("symmetric_correction", False):
        var k = _rank_at_least(m + 1, level)
        if k < 1 or k > m:
            return -1
        var q = _ranked(s, s.most_of(below, above), k)
        ends = [q, q]
    else:
        var k = _rank_at_least(m + 1, (1.0 + level) * 0.5)
        if k < 1 or k > m:
            return -1
        ends = [_ranked(s, below, k), _ranked(s, above, k)]
    var made = _ends(s, s.p.sub(_column(s, low), ends[0]), s.p.add(_column(s, high), ends[1]))
    stated_checked(s, made, s.answer)
    return made


def _crossed(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var y = s.arg(String("y_true"))
    var told = s.arg(String("y_pred_oof"))
    var folds = s.arg(String("folds"))
    var models = s.arg(String("y_pred_folds"))
    if y < 0 or told < 0 or folds < 0 or models < 0 or s.p.rank(models) != 2 or s.wants(String("folds")):
        return -1
    var n = s.p.shapes[y].count()
    var rows = s.p.dim(models, 1)
    var levels = List[Float64]()
    var at = call.at("confidence_level")
    if s.arg(String("confidence_level")) >= 0 or n * rows > _MOST_VALUES:
        return -1
    if at >= 0 and len(call.values[at].numbers) > 0:
        levels = call.values[at].numbers.copy()
    else:
        levels.append(call.real("confidence_level", 0.9))
    var residuals = s.p.abs(s.p.sub(_row(s, y), _row(s, told)))
    var method = call.text("method", String("plus"))
    var lows = List[Int]()
    var highs = List[Int]()
    var lower = -1
    var upper = -1
    if method == "plus":
        var each = s.p.transpose(_index(s.p, models, [s.p.line(folds)], [n]))  # (rows, n): the row's prediction by i's model
        lower = s.sorted(s.p.sub(each, residuals))
        upper = s.sorted(s.p.add(each, residuals))
    elif method == "minmax":
        lower = _column(s, _least(s, models, [0]))
        upper = _column(s, s.p.largest(models, [0]))
    else:
        lower = s.arg(String("y_pred"))
        if lower < 0:
            return -1
        lower = _column(s, lower)
        upper = lower
    for l in range(len(levels)):  # small-loop(the confidence levels)
        var k = _rank_at_least(n + 1, levels[l])
        if k < 1 or k > n:
            return -1
        if method == "plus":
            lows.append(s.p.narrow(lower, 1, n - k, 1))
            highs.append(s.p.narrow(upper, 1, k - 1, 1))
        else:
            var q = _ranked(s, residuals, k)
            lows.append(s.p.sub(lower, q))
            highs.append(s.p.add(upper, q))
    var made = _ends(s, s.p.join(lows, 1), s.p.join(highs, 1))
    stated_checked(s, made, s.answer)
    return made


def _adaptive(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """Each width is one of the residuals before its step (inside the window): the nearest to the width answered. The steps whose ends
    are infinite are constant."""
    var y = s.arg(String("y_true"))
    var told = s.arg(String("y_pred"))
    if y < 0 or told < 0:
        return -1
    var n = s.p.shapes[y].count()
    if n > MOST_ROWS:
        return -1
    var known = s.p.reshape(s.answer, [n, 2])
    var middle = _column(s, told)
    var residuals = s.p.abs(s.p.sub(_column(s, y), middle))
    var width = s.p.sub(s.p.narrow(known, 1, 1, 1), s.hold(middle))
    var finite = s.hold(s.formula(String("lt(abs(w),1e30)"), [String("w")], [width]))
    var window = call.whole("window", 0)
    var back = s.p.sub(s.p._places(n, 0), s.p._places(n, 1))
    var before = s.formula(String("where(gt(w,0),gt(b,0)*le(b,w),gt(b,0))"), [String("b"), String("w")], [back, s.constant(Float64(window))])
    var gaps = s.p.abs(s.p.sub(s.hold(s.p.transpose(residuals)), s.p.pick(finite, width, s.p.full([1, 1], Float32(0)))))
    var held = s.p.pick(before, gaps, s.p.full([1, 1], Float32(_FAR)))
    var nearest = s.p.compare(RULE_EQ, held, _least(s, held, [1]))
    nearest = s.p.mul(nearest, before)
    var ties = s.p.sum(nearest, [1])
    var share = s.hold(s.formula(String("a/where(gt(t,0),t,1)"), [String("a"), String("t")], [nearest, ties]))
    var q = s.p.matmul(share, residuals)
    var made = s.p.join([s.p.sub(middle, q), s.p.add(middle, q)], 1)
    s.loose = True
    var off = s.formula(String("where(f,gt(abs(q-w),0.002*abs(w)+0.00001),0)"), [String("f"), String("q"), String("w")],
                        [finite, s.hold(q), s.p.pick(finite, width, s.p.full([1, 1], Float32(0)))])
    s.refuse(off, String("a width answered is no residual before its step"))
    return s.p.pick(finite, made, known)
