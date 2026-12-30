# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""HEIGHTS OF A TREE, INTERVALS, DIAGNOSTICS, SCORES AND DRAWN ROWS, AS THEIR OWN FORMULAS (lane w1106g, 2026-12-30;
docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4), over autograd/function_rule_state.mojo.

  cluster.hierarchy.cophenet, maxdists,   of a linkage table the third column alone moves (the clusters' numbers are constant): the height
  maxinconsts, maxRstat, inconsistent,    of the merge that joins a pair; the greatest, the mean and the deviation of the merges below
  to_tree, dendrogram, *_mlab_linkage,    one; or the heights themselves at their places
  optimal_leaf_ordering
  conformal.cross_conformal_interval,     an end is a prediction less or plus one residual: the one its rank names, or (adaptive) the one
  conformalized_quantile_interval,        the answered width is
  adaptive_conformal_interval
  bayes.rhat, ess, mcse, summary          the variances between and within chains; Geyer's sums of the autocorrelations, which lags they
                                          take held. The methods made of ranks or of indicators are constant between two orders
  ecg.calc_rr, calc_mean_hr               differences, and 60 over a mean
  brier_score, integrated_brier_score     in the estimate, the censoring weights of the training subjects held
  survival.to_long_format, schoenfeld_residuals, proportional_hazard_test, survival_along_path
  scorecard_points, logistic_conf_int, calibration.calibration_curve, vario_estimate
  resample.resample, utils.shuffle, model_selection.train_test_split   each row answered IS a row given: the function is asked with the
                                          rows' numbers in their place

THE CHECK: where a formula does not give the function's own answer to 0.002 of its size, the backward is refused in words.
A pair table holds at most 67,108,864 numbers.

CARE: once per node, output and set of shapes; the loops are over a call's arguments, confidence levels and doublings. State: none.
Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GE, RULE_GT, RULE_LE, RULE_LT, RULE_NE
from autograd.function_rule_parts import RECORDS_FIRST
from autograd.function_rule_state import RuleStatement
from autograd.function_rules_expr import rule_row
from autograd.function_rule_steps import _add_at, _counting, _index, _spread
from autograd.rule_text import rule_value_text as _value_text
from core.json_schema_value import json_number_value
from core.native_json_value import JsonDoc, JSON_NUMBER, JSON_OBJECT, json_kind, json_member, json_parse

comptime RECORD_NAMES: StaticString = """
cluster.hierarchy.cophenet,cluster.hierarchy.maxdists,cluster.hierarchy.maxinconsts,cluster.hierarchy.maxRstat,cluster.hierarchy.inconsistent
cluster.hierarchy.to_tree,cluster.hierarchy.dendrogram,cluster.hierarchy.from_mlab_linkage,cluster.hierarchy.to_mlab_linkage,cluster.hierarchy.optimal_leaf_ordering
conformal.cross_conformal_interval,conformal.conformalized_quantile_interval,conformal.adaptive_conformal_interval
bayes.rhat,bayes.ess,bayes.mcse,bayes.summary
ecg.calc_rr,ecg.calc_mean_hr
brier_score,integrated_brier_score
survival.to_long_format,survival.schoenfeld_residuals,survival.proportional_hazard_test,survival.survival_along_path
scorecard_points,logistic_conf_int,calibration.calibration_curve,vario_estimate
resample.resample,utils.shuffle,model_selection.train_test_split
"""

comptime _MOST_VALUES = 67108864
comptime _MOST_ROWS = 4096
comptime _FAR = 1e30


def records_find(name: String) raises -> Int:
    var row = String("")
    return RECORDS_FIRST if rule_row(RECORD_NAMES, name, row) >= 0 else -1


def records_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name == "ecg.hrv_time_domain":
        return String(". It reads beats as whole sample numbers, which no gradient passes: ecg.calc_rr of the beats' times has a rule")
    if name == "logistic_inference":
        return String(". It reads a fitted estimator given as a value: logistic_conf_int has a rule in the coefficients and their errors")
    if name == "survival.add_covariate_to_timeline":
        return String(". It splits a table's rows at the changes' times and answers its columns again: take the rows with a gather")
    if name.startswith("concordance_index"):
        return String(". A concordance counts pairs: it is constant between two orders of the scores")
    if records_find(name) < 0:
        return String("")
    if name.startswith("bayes."):
        return String(". Its rule serves the methods 'split' and 'identity' of rhat, 'mean', 'sd' and 'identity' of ess, 'mean' and 'sd' of "
                      + "mcse, and summary's mean, sd and their two errors; the others are made of ranks or of indicators of a quantile")
    if name.startswith("cluster."):
        return String(". Its rule serves the distances of the linkage table (its third column)")
    if name.startswith("conformal."):
        return String(". Its rule serves the predictions and the targets, where the ends are finite")
    if name.startswith("survival."):
        return String(". Its rule serves the covariates, the coefficients and the baseline; the times decide who is at risk")
    if name.endswith("brier_score"):
        return String(". Its rule serves the estimate; the score is constant in the times between two subjects'")
    if name == "vario_estimate":
        return String(". Its rule serves the field, all directions together; which pairs a bin holds is constant in the positions")
    if name == "scorecard_points":
        return String(". Its rule serves the coefficients, without rounding")
    if name == "calibration.calibration_curve":
        return String(". Its rule serves prob_pred in y_prob; which bin a row is in is constant")
    return String(". Its rule serves the arrays whose rows it answers, and the values it is a formula of")


def records_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The other outputs of the call its statement reads, and their extents."""
    if call.name == "survival.schoenfeld_residuals" and call.output < 2 and call.out_shape.ndim == 2:
        outputs = [2]  # (each residual's row of X)
        dims = [[call.out_shape.d[0]]]


def records_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    if call.complex:
        return -1
    ref name = call.name
    if name.startswith("cluster."):
        return _tree(call, s)
    if name == "conformal.adaptive_conformal_interval":
        return _adaptive(call, s)
    if name == "conformal.conformalized_quantile_interval":
        return _corrected(call, s)
    if name == "conformal.cross_conformal_interval":
        return _crossed(call, s)
    if name.startswith("bayes."):
        return _chains(call, s)
    if name.startswith("ecg."):
        return _beats(call, s)
    if name.endswith("brier_score"):
        return _brier(call, s)
    if name == "survival.to_long_format":
        var stop = s.arg(String("durations"))
        return s.p.scale(stop, Float32(1)) if call.output == 1 and stop >= 0 else -1
    if name == "survival.survival_along_path":
        return _along_path(call, s)
    if name.startswith("survival."):
        return _residuals(call, s)
    if name == "scorecard_points":
        return _points(call, s)
    if name == "logistic_conf_int":
        return _limits(call, s)
    if name == "calibration.calibration_curve":
        return _curve(call, s)
    if name == "vario_estimate":
        return _variogram(call, s)
    return _drawn(call, s)


# ================================================================================================ steps
def _checked(mut s: RuleStatement, made: Int, known: Int) raises:
    """Refuses where `made` is not the function's own answer `known`."""
    var a = s.hold(s.p.line(made))
    var b = s.p.line(known)
    var off = s.formula(String("gt(abs(a-b),0.002*abs(b)+0.00001)"), [String("a"), String("b")], [a, b])
    s.refuse(off, String("the formula does not give the function's answer in float32"))


def _row(mut s: RuleStatement, v: Int) raises -> Int:
    return s.p.reshape(v, [1, s.p.shapes[v].count()])


def _column(mut s: RuleStatement, v: Int) raises -> Int:
    return s.p.reshape(v, [s.p.shapes[v].count(), 1])


def _same(mut s: RuleStatement, a: Int, b: Int) raises -> Int:
    """(rows of a, rows of b): 1 where two values are equal."""
    return s.p.compare(RULE_EQ, _column(s, a), _row(s, b))


def _least(mut s: RuleStatement, a: Int, axes: List[Int]) raises -> Int:
    var less = s.p.scale(a, Float32(-1))
    return s.p.scale(s.p.largest(less, axes), Float32(-1))


def _ranked(mut s: RuleStatement, rows: Int, k: Int) raises -> Int:
    """The k-th smallest of each row, (rows, 1)."""
    var ordered = s.sorted(rows)
    return s.p.narrow(ordered, 1, k - 1, 1)


def _rank_at_least(count: Int, level: Float64) -> Int:
    """The ceiling of one float64 product (conformal/common.mojo `rank_at_least`)."""
    var product = Float64(count) * level
    var k = Int(product)
    return k + 1 if Float64(k) < product else k


# ================================================================================================ trees of merges
def _below(mut s: RuleStatement, step: Int, merges: Int, levels: Int) raises -> Int:
    """(merges, merges): 1 where merge j is merge i or at most `levels` below it (-1: any number), of the matrix `step` of children."""
    var reach = s.p.pattern(merges, RULE_EQ)
    if levels < 0:
        reach = s.p.add(reach, step)
        var covered = 1
        while covered < merges:  # small-loop(the doublings of the depth: at most 12)
            var twice = s.p.matmul(reach, reach)
            reach = s.p.compare(RULE_GT, twice, s.p.number(twice, Float32(0)))
            covered *= 2
        return s.hold(reach)
    var layer = reach
    for _ in range(min(levels, merges)):  # small-loop(the levels asked for)
        layer = s.p.matmul(layer, step)
        reach = s.p.add(reach, layer)
    return s.hold(reach)


def _tree(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var name = String(call.name[byte=call.name.rfind(".") + 1:])
    var table = s.arg(String("Z"))
    if table < 0 or s.p.rank(table) != 2 or s.p.dim(table, 1) < 3:
        return -1
    var m = s.p.dim(table, 0)
    var heights = s.p.narrow(table, 1, 2, 1)  # (m, 1)
    if name == "from_mlab_linkage" or name == "optimal_leaf_ordering":
        return s.p.pad(heights, 1, 2, 1) if call.output == 0 else -1  # (the clusters and the sizes are whole numbers: constant)
    if name == "to_mlab_linkage":
        return s.p.pad(heights, 1, 2, 0) if call.output == 0 else -1
    if name == "to_tree":
        return s.p.pad(s.p.line(heights), 0, m + 1, 0) if call.output == 3 else -1
    if m > _MOST_ROWS or s.p.dim(table, 1) != 4:
        return -1
    if name == "dendrogram":
        # each distance answered is 0 or one merge's height, bit for bit
        if call.output != 1 or call.out_shape.count() * m > _MOST_VALUES:
            return -1
        var known = s.p.line(s.answer)
        var is_it = s.hold(_same(s, known, heights))
        var found = s.p.sum(is_it, [1])
        s.refuse(s.formula(String("gt(f,1)*gt(y,0)"), [String("f"), String("y")], [found, _column(s, known)]),
                 String("two merges have one height, and which of them a link shows is a choice"))
        return s.p.mul(s.p.matmul(is_it, heights), s.p.compare(RULE_GT, _column(s, known), s.p.full([1, 1], Float32(0))))
    var first = s.hold(s.p.narrow(table, 1, 0, 1))
    var second = s.hold(s.p.narrow(table, 1, 1, 1))
    var numbers = s.p.reshape(_counting(s.p, m), [1, m])
    var above = s.p.add(numbers, s.p.full([1, 1], Float32(m + 1)))
    var left = s.p.compare(RULE_EQ, first, above)  # (m, m): 1 where merge i's first cluster is merge j's
    var step = s.p.add(left, s.p.compare(RULE_EQ, second, above))
    if name == "cophenet":
        var n = m + 1
        var each = s.p.reshape(_counting(s.p, n), [1, n])
        var own = s.p.add(s.p.compare(RULE_EQ, first, each), s.p.compare(RULE_EQ, second, each))
        var members = s.p.matmul(_below(s, step, m, -1), own)  # (m, n)
        var u = s.p.add(s.p.compare(RULE_EQ, first, each), s.p.matmul(left, members))
        var v = s.hold(s.p.sub(members, u))
        var half = s.p.matmul(s.p.transpose(s.hold(u)), s.p.mul(v, heights))
        var square = s.p.add(half, s.p.transpose(half))
        # the pairs i < j in condensed order
        var pairs = n * m // 2
        var row_of = _places_of_pairs(s, n, pairs)
        var made = _index(s.p, square, row_of, [pairs])
        if call.out_shape.ndim == 1:
            return made
        var y = s.arg(String("Y"))
        if y < 0 or s.p.shapes[y].count() != pairs:
            return -1
        var a = s.p.sub(made, s.mean(made, [0]))
        var b = s.p.sub(y, s.mean(y, [0]))
        var sizes = s.p.mul(s.total(s.p.mul(a, a)), s.total(s.p.mul(b, b)))
        return s.p.div(s.total(s.p.mul(a, b)), s.p.sqrt(sizes))
    if call.output != 0:
        return -1
    if name == "inconsistent":
        var depth = call.whole("d", 2)
        if depth < 1:
            return -1
        var reach = _below(s, step, m, depth - 1)
        var count = s.p.sum(reach, [1])
        var mean = s.p.div(s.p.matmul(reach, heights), count)
        var apart = s.p.sub(s.p.transpose(heights), mean)  # (m, m)
        var squares = s.p.sum(s.p.mul(reach, s.p.mul(apart, apart)), [1])
        var spread = s.formula(String("V=q/where(gt(c,1),c-1,1); where(gt(V,0),sqrt(where(gt(V,0),V,1)),0)"), [String("q"), String("c")],
                               [squares, count])
        var share = s.formula(String("where(gt(s,0),(h-m)/where(gt(s,0),s,1),0)"), [String("h"), String("m"), String("s")],
                              [heights, mean, spread])
        return s.p.join([mean, spread, s.hold(count), share], 1)
    var values = heights
    if name == "maxinconsts" or name == "maxRstat":
        var r = s.arg(String("R"))
        if r < 0 or s.p.rank(r) != 2 or s.p.dim(r, 0) != m or s.p.dim(r, 1) != 4:
            return -1
        var which = 3 if name == "maxinconsts" else call.whole("i", 0)
        if which < 0 or which > 3:
            return -1
        values = s.p.narrow(r, 1, which, 1)
    var all = _below(s, step, m, -1)
    var wide = _spread(s.p, s.p.transpose(values), [m, m])
    return s.p.line(s.p.largest(s.p.pick(all, wide, s.p.full([1, 1], Float32(-_FAR))), [1]))


def _places_of_pairs(mut s: RuleStatement, n: Int, pairs: Int) raises -> List[Int]:
    """The row and the column of each of the n (n - 1) / 2 pairs in condensed order: row i's pairs begin at n i - i (i + 1) / 2, and a
    pair's row is how many rows begin at or before it, less one."""
    var lines = _counting(s.p, n - 1)
    var begins = s.formula(String("n*i-i*(i+1)/2"), [String("i"), String("n")], [lines, s.constant(Float64(n))])
    var ones = s.p.full([n - 1], Float32(1))
    var marks = _add_at(s.p, [pairs], [begins], [n - 1], ones)
    var row = s.hold(s.p.sub(_running(s, marks, 0, False), s.constant(1.0)))
    var past = s.p.sub(_counting(s.p, pairs), _index(s.p, begins, [row], [pairs]))
    var column = s.hold(s.p.add(s.p.add(past, row), s.constant(1.0)))
    return [row, column]


def _running(mut s: RuleStatement, a: Int, axis: Int, before: Bool) raises -> Int:
    """The sums of a up to each place of `axis`, that place included (`before`: not included)."""
    var shape = s.p.shapes[a]
    return s.p.node(75, [a], [axis, 1 if before else 0, 0], List[Float32](), shape)  # (75: the session's cumsum)


# ================================================================================================ conformal intervals
def _ends(mut s: RuleStatement, low: Int, high: Int) raises -> Int:
    """(rows, 2, levels) of the two ends (rows, levels)."""
    var rows = s.p.dim(low, 0)
    var levels = s.p.dim(low, 1)
    return s.p.join([s.p.reshape(low, [rows, 1, levels]), s.p.reshape(high, [rows, 1, levels])], 1)


def _corrected(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var low = s.arg(String("y_pred_low"))
    var high = s.arg(String("y_pred_high"))
    var y = s.arg(String("y_conformalize"))
    var under = s.arg(String("y_pred_low_conformalize"))
    var over = s.arg(String("y_pred_high_conformalize"))
    if low < 0 or high < 0 or y < 0 or under < 0 or over < 0 or call.output != 0 or s.arg(String("confidence_level")) >= 0:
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
    _checked(s, made, s.answer)
    return made


def _crossed(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var y = s.arg(String("y_true"))
    var told = s.arg(String("y_pred_oof"))
    var folds = s.arg(String("folds"))
    var models = s.arg(String("y_pred_folds"))
    if y < 0 or told < 0 or folds < 0 or models < 0 or call.output != 0 or s.p.rank(models) != 2 or s.wants(String("folds")):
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
    _checked(s, made, s.answer)
    return made


def _adaptive(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """Each width is one of the residuals before its step (inside the window): the nearest to the width answered. The steps whose ends
    are infinite are constant."""
    var y = s.arg(String("y_true"))
    var told = s.arg(String("y_pred"))
    if y < 0 or told < 0 or call.output != 0:
        return -1
    var n = s.p.shapes[y].count()
    if n > _MOST_ROWS:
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


# ================================================================================================ chains of draws
def _split_halves(mut s: RuleStatement, x: Int) raises -> Int:
    """(k, 2 m, n / 2): the first halves of the chains, then the last ones."""
    var n = s.p.dim(x, 2)
    var half = n // 2
    return s.p.join([s.p.narrow(x, 2, 0, half), s.p.narrow(x, 2, n - half, half)], 1)


def _variance(mut s: RuleStatement, x: Int, axis: Int) raises -> Int:
    """The variance (ddof 1) along `axis`."""
    var apart = s.p.sub(x, s.mean(x, [axis]))
    return s.p.scale(s.p.sum(s.p.mul(apart, apart), [axis]), Float32(1.0 / Float64(s.p.dim(x, axis) - 1)))


def _reduction(mut s: RuleStatement, x: Int) raises -> Int:
    """(k, 1): sqrt((B / W + n - 1) / n) of the chains x (k, m, n)."""
    var k = s.p.dim(x, 0)
    var n = s.p.dim(x, 2)
    var within = s.p.reshape(s.mean(_variance(s, x, 2), [1]), [k, 1])
    var between = s.p.reshape(_variance(s, s.mean(x, [2]), 1), [k, 1])
    return s.formula(String("sqrt((n*b/w+n-1)/n)"), [String("b"), String("w"), String("n")], [between, within, s.constant(Float64(n))])


def _effective(mut s: RuleStatement, x: Int, relative: Bool) raises -> Int:
    """(k, 1): the effective size of the chains x (k, m, n) (bayes/diagnostics.mojo `ess_of`): the autocorrelations' pairs up to the
    first that is not above 0, each at most the one before it; which pairs those are is held. -1: too many lags."""
    var k = s.p.dim(x, 0)
    var m = s.p.dim(x, 1)
    var n = s.p.dim(x, 2)
    if n < 4:
        return -1
    var last = (n - 3) // 2  # the last pair the walk may read
    var lags = 2 * last + 2
    if k * m * n * lags > _MOST_VALUES:
        return -1
    var apart = s.p.reshape(s.p.sub(x, s.mean(x, [2])), [k * m, n])
    var by_draw = s.p.transpose(apart)  # (n, k m)
    var place = s.formula(String("where(lt(i+t,n),i+t,0)"), [String("i"), String("t"), String("n")],
                          [s.p.reshape(_counting(s.p, n), [n, 1]), s.p.reshape(_counting(s.p, lags), [1, lags]), s.constant(Float64(n))])
    var inside = s.formula(String("lt(i+t,n)"), [String("i"), String("t"), String("n")],
                           [s.p.reshape(_counting(s.p, n), [n, 1]), s.p.reshape(_counting(s.p, lags), [1, lags]), s.constant(Float64(n))])
    var later = _index(s.p, by_draw, [s.p.line(place)], [n * lags])
    var products = s.p.mul(s.p.reshape(later, [n, lags, k * m]), s.p.reshape(by_draw, [n, 1, k * m]))
    products = s.p.mul(products, s.p.reshape(inside, [n, lags, 1]))
    var sums = s.p.scale(s.p.sum(products, [0]), Float32(1.0 / Float64(n)))  # (1, lags, k m)
    var by_lag = s.p.scale(s.p.sum(s.p.reshape(sums, [lags, k, m]), [2]), Float32(1.0 / Float64(m)))  # (lags, k, 1)
    var together = s.p.transpose(s.p.reshape(by_lag, [lags, k]))  # (k, lags)
    var first = s.p.scale(s.p.narrow(together, 1, 0, 1), Float32(Float64(n) / Float64(n - 1)))
    var whole = s.p.scale(first, Float32(Float64(n - 1) / Float64(n)))
    if m > 1:
        whole = s.p.add(whole, s.p.reshape(_variance(s, s.mean(x, [2]), 1), [k, 1]))
    var rho = s.formula(String("1-(w-a)/v"), [String("w"), String("a"), String("v")], [first, together, whole])
    # (the lag 0 is 1 by definition)
    var unit = s.hold(s.p.pad(s.p.full([1, 1], Float32(1)), 1, 0, lags - 1))
    rho = s.p.add(s.p.mul(rho, s.p.sub(s.p.number(unit, Float32(1)), unit)), unit)
    var pairs = s.p.reshape(rho, [k, last + 1, 2])
    var even = s.p.reshape(s.p.narrow(pairs, 2, 0, 1), [k, last + 1])
    var joined = s.p.reshape(s.p.sum(pairs, [2]), [k, last + 1])
    var stops = s.hold(s.p.compare(RULE_LE, joined, s.p.number(joined, Float32(0))))
    var stopped = _running(s, stops, 1, True)  # (the stops before each pair)
    var reads = s.hold(s.p.compare(RULE_EQ, stopped, s.p.number(stopped, Float32(0))))
    var full = s.p.full([k, 1], Float32(0))
    var next_reads = full
    if last > 0:
        next_reads = s.p.join([s.p.narrow(reads, 1, 1, last), full], 1)
    var whole_pairs = s.hold(next_reads)  # the pairs before the last one read
    var ends = s.hold(s.p.sub(reads, whole_pairs))
    # each pair at most the ones before it: the least up to it
    var wide = _spread(s.p, s.p.reshape(joined, [k, 1, last + 1]), [k, last + 1, last + 1])
    var earlier = s.p.reshape(s.p.pattern(last + 1, RULE_GE), [1, last + 1, last + 1])
    var least = s.p.reshape(_least(s, s.p.pick(earlier, wide, s.p.full([1, 1, 1], Float32(_FAR))), [2]), [k, last + 1])
    var taken = s.p.sum(s.p.mul(least, whole_pairs), [1])
    var extra = s.p.pick(s.hold(s.formula(String("where(gt(e,0),1,ge(p,0))"), [String("e"), String("p")], [even, joined])), even,
                         s.p.full([1, 1], Float32(0)))
    var tail = s.p.sum(s.p.mul(extra, ends), [1])
    var tau = s.formula(String("T=2*a+e-1; F=2.302585092994046/log(n); where(gt(T,F),T,F)"), [String("a"), String("e"), String("n")],
                        [taken, tail, s.constant(Float64(m * n))])
    var size = s.constant(1.0 if relative else Float64(m * n))
    return s.p.div(size, tau)


def _chains(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var data = s.arg(String("data"))
    if data < 0 or s.p.rank(data) < 2:
        return -1
    var m = s.p.dim(data, 0)
    var n = s.p.dim(data, 1)
    var k = s.p.shapes[data].count() // (m * n)
    var x = s.p.permute(s.p.reshape(data, [m, n, k]), [2, 0, 1])  # (k, chains, draws)
    var all = s.p.reshape(x, [k, m * n])
    var middle = s.mean(all, [1])
    var spread = s.p.sqrt(_variance(s, all, 1))
    var made = -1
    if call.name == "bayes.rhat":
        var method = call.text("method", String("rank"))
        if call.output != 0 or m < 2 or (method != "split" and method != "identity"):
            return -1
        made = _reduction(s, _split_halves(s, x) if method == "split" else x)
    elif call.name == "bayes.ess":
        var method = call.text("method", String("bulk"))
        if call.output != 0 or (method != "mean" and method != "sd" and method != "identity"):
            return -1
        var relative = call.truth("relative", False)
        if method == "identity":
            made = _effective(s, x, relative)
        elif method == "mean":
            made = _effective(s, _split_halves(s, x), relative)
        else:
            made = _effective(s, _squared(s, x, middle), relative)
    else:
        var which = call.output
        if call.name == "bayes.mcse":
            var method = call.text("method", String("mean"))
            if call.output != 0 or (method != "mean" and method != "sd"):
                return -1
            which = 2 if method == "mean" else 3
        if which == 0:
            made = middle
        elif which == 1:
            made = spread
        elif which == 2:
            var size = _effective(s, _split_halves(s, x), False)
            if size < 0:
                return -1
            made = s.p.div(spread, s.p.sqrt(size))
        elif which == 3:
            var size = _effective(s, _squared(s, x, middle), False)
            if size < 0:
                return -1
            var apart = s.p.sub(all, middle)
            var squares = s.p.mul(apart, apart)
            made = s.formula(String("sqrt((q-e*e)/n/e/4)"), [String("q"), String("e"), String("n")],
                             [s.mean(s.p.mul(squares, squares), [1]), s.mean(squares, [1]), size])
        else:
            return -1
    if made < 0:
        return -1
    _checked(s, made, s.answer)
    return made


def _squared(mut s: RuleStatement, x: Int, middle: Int) raises -> Int:
    """The split chains of (x - mean)^2."""
    var apart = s.p.sub(x, s.p.reshape(middle, [s.p.dim(x, 0), 1, 1]))
    return _split_halves(s, s.p.mul(apart, apart))


# ================================================================================================ beats
def _beats(call: RuleCall, mut s: RuleStatement) raises -> Int:
    if call.output != 0:
        return -1
    var rate = call.real("fs", 1.0)
    if call.name == "ecg.calc_mean_hr":
        var rr = s.arg(String("rr"))
        if rr < 0 or s.p.rank(rr) != 2:
            return -1
        var low = call.real("min_rr", -1.0) if call.at("min_rr") >= 0 else -_FAR
        var high = call.real("max_rr", 0.0) if call.at("max_rr") >= 0 else _FAR
        # (a line's intervals are followed by values that are no numbers: no comparison holds of one)
        var kept = s.hold(s.formula(String("gt(r,l)*lt(r,h)"), [String("r"), String("l"), String("h")],
                                    [rr, s.constant(low), s.constant(high)]))
        var count = s.p.sum(kept, [1])
        var total = s.p.sum(s.p.pick(kept, rr, s.p.full([1, 1], Float32(0))), [1])
        var scale = 60.0 if call.text("rr_units", String("samples")) == "seconds" else 60.0 * rate
        return s.formula(String("where(gt(n,0),k*n/where(gt(n,0),t,1),0)"), [String("n"), String("t"), String("k")],
                         [count, total, s.constant(scale)])
    var beats = s.arg(String("qrs_locs"))
    if beats < 0 or s.p.rank(beats) != 2:
        return -1
    var lines = s.p.dim(beats, 0)
    var cap = s.p.dim(beats, 1)
    if lines * cap * cap > _MOST_VALUES or cap < 2:
        return -1
    var given = call.text("qrs_units", String("samples"))
    var asked = call.text("rr_units", String("samples"))
    var factor = 1.0
    if given != asked:
        factor = 1.0 / rate if asked == "seconds" else rate
    var after = s.p.narrow(beats, 1, 1, cap - 1)
    var gaps = s.p.scale(s.p.sub(after, s.p.narrow(beats, 1, 0, cap - 1)), Float32(factor))
    var low = call.real("min_rr", 0.0) if call.at("min_rr") >= 0 else -_FAR
    var high = call.real("max_rr", 0.0) if call.at("max_rr") >= 0 else _FAR
    var kept = s.hold(s.formula(String("ge(b,0)*gt(r,l)*lt(r,h)"), [String("b"), String("r"), String("l"), String("h")],
                                [after, gaps, s.constant(low), s.constant(high)]))
    var place = s.p.mul(kept, _running(s, kept, 1, False))  # (the count of those kept up to each)
    var slot = s.p.add(s.p.reshape(_counting(s.p, cap), [1, cap, 1]), s.p.full([1, 1, 1], Float32(1)))
    var is_it = s.p.compare(RULE_EQ, s.p.reshape(place, [lines, 1, cap - 1]), slot)  # (lines, cap, cap - 1)
    var made = s.p.reshape(s.p.matmul(is_it, s.p.reshape(gaps, [lines, cap - 1, 1])), [lines, cap])
    s.loose = True  # (past a line's last interval the answer is no number)
    var filled = s.p.reshape(s.p.sum(is_it, [2]), [lines, cap])
    return s.p.pick(s.hold(filled), made, s.p.reshape(s.answer, [lines, cap]))


# ================================================================================================ survival
def _curve_at(mut s: RuleStatement, t: Int, logs: Int, at: Int) raises -> Int:
    """(points, 1): exp of the sum of the training subjects' shares `logs` (1, n) whose time t (1, n) is at or before each point."""
    var before = s.p.compare(RULE_LE, _row(s, t), _column(s, at))
    return s.exp(s.p.sum(s.p.mul(before, _row(s, logs)), [1]))


def _censoring(mut s: RuleStatement, train: Int) raises -> Int:
    """(1, m): each censored training subject's share of the logarithm of the censoring distribution's factor at its time, the events of
    that time out of its risk set."""
    var m = s.p.dim(train, 1)
    var event = s.formula(String("where(eq(e,0),0,1)"), [String("e")], [s.p.narrow(train, 0, 0, 1)])
    var t = s.p.narrow(train, 0, 1, 1)
    var later = s.p.compare(RULE_GE, t, _column(s, t))  # (m, m): 1 where j is at risk at i's time
    var ties = s.p.compare(RULE_EQ, t, _column(s, t))
    var one = s.p.full([1, 1], Float32(1))
    var risk = s.p.sum(later, [1])
    var events = s.p.sum(s.p.mul(ties, event), [1])
    var lost = s.p.sum(s.p.mul(ties, s.p.sub(one, event)), [1])
    var names: List[String] = [String("e"), String("n"), String("d"), String("c")]
    var given: List[Int] = [_column(s, event), risk, events, lost]
    # (a factor of 0: the curve is 0 from there on)
    return _row(s, s.formula(String("F=1-c/where(gt(n-d,0),n-d,1); where(eq(e,0),where(gt(F,0),log(where(gt(F,0),F,1)),-1e9)/where(gt(c,0),c,1),0)"),
                             names, given))


def _brier(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var train = s.arg(String("survival_train"))
    var test = s.arg(String("survival_test"))
    var estimate = s.arg(String("estimate"))
    var times = s.arg(String("times"))
    var integrated = call.name == "integrated_brier_score"
    if train < 0 or test < 0 or estimate < 0 or times < 0 or call.output != (0 if integrated else 1):
        return -1
    if s.p.rank(train) != 2 or s.p.dim(train, 0) != 2 or s.p.rank(test) != 2 or s.p.dim(test, 0) != 2:
        return -1
    var m = s.p.dim(train, 1)
    var n = s.p.dim(test, 1)
    var points = s.p.shapes[times].count()
    if m > _MOST_ROWS or n * max(m, points) > _MOST_VALUES or s.p.shapes[estimate].count() != n * points:
        return -1
    var shares = _censoring(s, train)
    var known = s.p.narrow(train, 0, 1, 1)
    var event = s.p.transpose(s.p.narrow(test, 0, 0, 1))
    var t = s.p.transpose(s.p.narrow(test, 0, 1, 1))
    var by_own = _curve_at(s, known, shares, t)  # (n, 1)
    var by_time = s.p.transpose(_curve_at(s, known, shares, times))  # (1, points)
    var names: List[String] = [String("s"), String("t"), String("e"), String("a"), String("b"), String("k")]
    var given: List[Int] = [s.p.reshape(estimate, [n, points]), t, event, by_own, by_time, _row(s, times)]
    var each = s.formula(String("where(le(t,k),where(eq(e,0),0,where(gt(a,0),s*s/where(gt(a,0),a,1),0)),"
                                + "where(gt(b,0),(1-s)*(1-s)/where(gt(b,0),b,1),0))"), names, given)
    var scores = s.p.line(s.mean(each, [0]))
    var made = scores
    if integrated:
        if points < 2:
            return -1
        var line = s.p.line(times)
        var steps = s.p.sub(s.p.narrow(line, 0, 1, points - 1), s.p.narrow(line, 0, 0, points - 1))
        var both = s.p.add(s.p.narrow(scores, 0, 1, points - 1), s.p.narrow(scores, 0, 0, points - 1))
        made = s.p.div(s.p.scale(s.total(s.p.mul(steps, both)), Float32(0.5)), s.total(steps))
    _checked(s, made, s.answer)
    return made


def _strata(mut s: RuleStatement, n: Int) raises -> Int:
    """(n, n): 1 where two rows are of one stratum."""
    var strata = s.arg(String("strata"))
    if strata < 0:
        return s.p.full([1, 1], Float32(1))
    return _same(s, strata, strata)


def _residuals(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The Schoenfeld residuals of a Cox model and the test made of them (survival/cox_tv_diag.mojo): x_i less the mean of the risk set's
    covariates by exp(x' b); Efron's ties: the mean over a tie's events of the sets less a part of the tie's own."""
    var x = s.arg(String("X"))
    var stop = s.arg(String("stop"))
    var event = s.arg(String("event"))
    var beta = s.arg(String("params"))
    var spread = s.arg(String("variance_matrix"))
    if x < 0 or stop < 0 or event < 0 or beta < 0 or spread < 0 or s.p.rank(x) != 2 or call.output > 1:
        return -1
    var n = s.p.dim(x, 0)
    var p = s.p.dim(x, 1)
    if n > _MOST_ROWS or n * n * p > _MOST_VALUES or s.p.shapes[beta].count() != p or s.p.shapes[spread].count() != p * p:
        return -1
    var strata = _strata(s, n)
    var happened = s.formula(String("where(eq(e,0),0,1)"), [String("e")], [_column(s, event)])
    var risk = s.p.mul(s.p.compare(RULE_GE, _row(s, stop), _column(s, stop)), strata)  # (n, n): j at risk at i's time
    var start = s.arg(String("start"))
    if start >= 0:
        risk = s.p.mul(risk, s.p.compare(RULE_LT, _row(s, start), _column(s, stop)))
    risk = s.p.mul(risk, happened)
    var ties = s.p.mul(s.p.mul(_same(s, stop, stop), strata), s.p.mul(happened, s.p.transpose(happened)))
    var many = s.p.sum(ties, [1])
    var column = s.p.reshape(beta, [p, 1])
    var middle = s.arg(String("norm_mean"))
    var centred = x
    if middle >= 0:
        centred = s.p.sub(x, s.hold(_row(s, middle)))  # (a shift of every score alike changes no mean)
    var score = s.exp(s.p.matmul(centred, column))
    var weights = s.arg(String("weights"))
    if weights >= 0:
        score = s.p.mul(score, _column(s, weights))
    var weighed = s.p.mul(score, x)
    var r0 = s.p.matmul(risk, score)
    var r1 = s.p.matmul(risk, weighed)
    var safe = s.p.sub(s.p.full([1, 1], Float32(1)), happened)  # (1 under the rows without an event)
    var expected: Int
    if call.text("ties", String("efron")) == "breslow":
        expected = s.p.div(r1, s.p.add(r0, safe))
    else:
        var before = s.p.sum(s.p.mul(ties, s.p.pattern(n, RULE_GT)), [1])
        var part = s.p.div(before, s.p.add(many, safe))
        var top = s.p.sub(r1, s.p.mul(part, s.p.matmul(ties, weighed)))
        var under = s.p.sub(r0, s.p.mul(part, s.p.matmul(ties, score)))
        var each = s.p.div(top, s.p.add(under, safe))
        expected = s.p.div(s.p.matmul(ties, each), s.p.add(many, safe))
    var rest = s.p.mul(s.p.sub(x, expected), happened)  # (n, p), 0 where there was no event
    var count = s.total(happened)
    var events = s.p.reshape(count, [1, 1])
    var turned = s.p.matmul(rest, s.p.transpose(s.p.reshape(spread, [p, p])))
    var scaled = s.p.mul(s.p.add(s.p.mul(turned, events), s.p.transpose(column)), happened)
    if call.name == "survival.schoenfeld_residuals":
        if len(s.others) != 1:
            return -1
        var table = rest if call.output == 0 else scaled
        var made = _index(s.p, table, [s.p.line(s.others[0])], [call.out_shape.d[0]])
        _checked(s, made, s.answer)
        return made
    var errors = s.arg(String("standard_errors"))
    if errors < 0 or s.p.shapes[errors].count() != p:
        return -1
    var word = call.text("time_transform", String("rank"))
    var time = _column(s, stop)
    var g: Int
    if word == "identity":
        g = time
    elif word == "log":
        g = s.formula(String("log(where(e,t,1))"), [String("t"), String("e")], [time, happened])
    elif word == "rank":
        var held = s.p.transpose(happened)
        var below = s.p.sum(s.p.mul(s.p.compare(RULE_LT, _row(s, stop), time), held), [1])
        var level = s.p.sum(s.p.mul(_same(s, stop, stop), held), [1])
        g = s.formula(String("b+0.5*(l+1)"), [String("b"), String("l")], [below, level])
    else:
        # 1 less the Kaplan-Meier estimate at each event's time, over the same risk sets (all strata together)
        var all = s.p.compare(RULE_GE, _row(s, stop), time)
        if start >= 0:
            all = s.p.mul(all, s.p.compare(RULE_LT, _row(s, start), time))
        var w = _column(s, weights) if weights >= 0 else s.p.full([n, 1], Float32(1))
        var level = s.p.mul(_same(s, stop, stop), s.p.transpose(happened))
        var died = s.p.matmul(level, w)
        var alive = s.p.matmul(all, w)
        var share = s.formula(String("F=1-d/y; where(e,where(gt(F,0),log(where(gt(F,0),F,1)),-1e9)/where(gt(c,0),c,1),0)"),
                              [String("d"), String("y"), String("e"), String("c")], [died, alive, happened, s.p.sum(level, [1])])
        g = s.p.sub(s.p.full([1, 1], Float32(1)), _curve_at(s, stop, share, stop))
    g = s.hold(s.p.mul(g, happened))
    var mean = s.p.div(s.p.sum(g, [0]), events)
    var apart = s.hold(s.p.mul(s.p.sub(g, mean), happened))
    var top = s.p.sum(s.p.mul(apart, scaled), [0])  # (1, p)
    var under = s.p.sum(s.p.mul(apart, apart), [0])
    var made = s.formula(String("a*a/(n*s*s*b)"), [String("a"), String("n"), String("s"), String("b")],
                         [top, events, _row(s, errors), under])
    if call.output == 1:
        made = s.special(String("chdtrc"), [s.p.full([1, 1], Float32(1)), made])
    _checked(s, made, s.answer)
    return made


def _along_path(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """H(t) = sum over the subject's rows of exp((x - mean)' b) times the baseline's growth inside the row's interval, up to t."""
    var who = s.arg(String("path_id"))
    var start = s.arg(String("start"))
    var stop = s.arg(String("stop"))
    var x = s.arg(String("X"))
    var middle = s.arg(String("norm_mean"))
    var beta = s.arg(String("params"))
    var line = s.arg(String("baseline_timeline"))
    var base = s.arg(String("baseline_cumulative_hazard"))
    var times = s.arg(String("times"))
    if (who < 0 or start < 0 or stop < 0 or x < 0 or middle < 0 or beta < 0 or line < 0 or base < 0 or times < 0 or call.output > 1
            or s.p.rank(x) != 2 or call.out_shape.ndim != 2):
        return -1
    var n = s.p.dim(x, 0)
    var p = s.p.dim(x, 1)
    var knots = s.p.shapes[line].count()
    var points = s.p.shapes[times].count()
    var subjects = call.out_shape.d[0]
    if max(n * knots, max(knots * points, subjects * n)) > _MOST_VALUES or s.p.shapes[beta].count() != p or call.out_shape.d[1] != points:
        return -1
    var score = s.exp(s.p.matmul(s.p.sub(x, _row(s, middle)), s.p.reshape(beta, [p, 1])))  # (n, 1)
    var columns = s.p.shapes[base].count() // knots
    var table = s.p.reshape(base, [knots, columns])
    var growth = table
    if knots > 1:
        growth = s.p.sub(table, s.p.pad(s.p.narrow(table, 0, 0, knots - 1), 0, 1, 0))
    var strata = s.arg(String("strata"))
    var of_row = s.p.transpose(growth)  # (columns, knots)
    if strata >= 0:
        of_row = _index(s.p, of_row, [s.p.line(strata)], [n])
    elif columns != 1:
        return -1
    var knot = _row(s, line)
    var inside = s.p.mul(s.p.compare(RULE_GT, knot, _column(s, start)), s.p.compare(RULE_LE, knot, _column(s, stop)))
    var up_to = s.p.compare(RULE_LE, s.p.transpose(knot), _row(s, times))  # (knots, points)
    var each = s.p.mul(s.p.matmul(s.p.mul(inside, of_row), up_to), score)  # (n, points)
    # the subject's number of each row: how often the name changed before it
    var number = s.p.full([n], Float32(0))
    if n > 1:
        var names = s.p.line(who)
        var changed = s.p.compare(RULE_NE, s.p.narrow(names, 0, 1, n - 1), s.p.narrow(names, 0, 0, n - 1))
        number = _running(s, s.p.pad(changed, 0, 1, 0), 0, False)
    var member = s.hold(s.p.compare(RULE_EQ, s.p.reshape(_counting(s.p, subjects), [subjects, 1]), _row(s, number)))
    var hazard = s.p.matmul(member, each)
    var made = hazard if call.output == 0 else s.exp(s.p.scale(hazard, Float32(-1)))
    _checked(s, made, s.answer)
    return made


# ================================================================================================ scorecards, limits, curves
def _points(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The points of x_prep/scorecard.mojo `sc_points_unit` in the coefficients c: c W by row of the table, W the weights of evidence,
    asked of the function with every coefficient 1; the rows a feature has are asked with every coefficient 0."""
    var c = s.arg(String("coef"))
    var binning = s.arg(String("binning"))
    if c < 0 or binning < 0 or call.truth("rounding", False) or call.output > 7 or call.output == 6:
        return -1
    var d = s.p.shapes[c].count()
    var rows = s.p.dim(binning, 0)
    var words = String("\"binning\": {\"@input\": 0}, \"coef\": {\"@input\": 1}")
    for k in range(len(call.keys)):  # small-loop(the call's named values)
        if call.keys[k] == "metric_special" or call.keys[k] == "metric_missing":
            var fine = True
            words += String(", \"") + call.keys[k] + "\": " + _value_text(call.values[k], fine)
    if call.output == 0:
        rows = call.out_shape.d[1]
    elif call.output == 7:
        rows = call.out_shape.d[0] - 6
    else:
        return -1  # (the factor, the offset and the range: read them from the points)
    var ones = s.p.full([d], Float32(1))
    var none = s.p.full([d], Float32(0))
    var table = s.p.call(call.name, [s.hold(binning), ones], words + ", \"intercept\": 0.0", [d, rows])
    var shown = s.p.call(call.name, [s.hold(binning), none], words + ", \"intercept\": 0.0, \"scaling_method\": \"pdo_odds\"", [d, rows])
    var has = s.p.compare(RULE_NE, shown, s.p.full([1, 1], Float32(0)))
    var each = s.p.mul(s.p.reshape(c, [d, 1]), table)  # (d, rows)
    var at = call.at("intercept")
    var level = 0.0
    if at >= 0:
        level = call.values[at].numbers[0] if len(call.values[at].numbers) > 0 else call.values[at].number
    var method = call.text("scaling_method", String(""))
    var turned = call.truth("reverse_scorecard", False)
    var share = level / Float64(d)
    var scaled = each
    if method == "pdo_odds":
        var factor = _of_dict(call, "pdo", 20.0) / 0.6931471805599453
        var log_odds = s.log(s.constant(_of_dict(call, "odds", 50.0)))
        var names: List[String] = [String("c"), String("f"), String("i"), String("o"), String("p"), String("d"), String("t")]
        scaled = s.formula(String("(p-f*o)/d-f*(t*c+i)"), names,
                           [each, s.constant(factor), s.constant(share), log_odds, s.constant(_of_dict(call, "scorecard_points", 600.0)),
                            s.constant(Float64(d)), s.constant(-1.0 if turned else 1.0)])
    elif method == "min_max":
        var far = s.p.full([1, 1], Float32(_FAR))
        var low = _least(s, s.p.pick(has, each, far), [1])
        var high = s.p.largest(s.p.pick(has, each, s.p.scale(far, Float32(-1))), [1])
        var names: List[String] = [String("c"), String("l"), String("h"), String("i"), String("a"), String("b"), String("d")]
        var given: List[Int] = [each, s.p.sum(low, [0]), s.p.sum(high, [0]), s.constant(level), s.constant(_of_dict(call, "min", 0.0)),
                                s.constant(_of_dict(call, "max", 0.0)), s.constant(Float64(d))]
        var head = String("W=h-l; F=where(gt(W,0),(b-a)/where(gt(W,0),W,1),0); ")
        scaled = s.formula(head + (String("F*(c+i/d)+(a-F*(l+i))/d") if turned else String("(b+F*(l+i))/d-F*(c+i/d)")), names, given)
    elif method.byte_length() > 0:
        return -1
    if call.truth("intercept_based", False):
        scaled = s.p.sub(scaled, _least(s, s.p.pick(has, scaled, s.p.full([1, 1], Float32(_FAR))), [1]))
    var made = s.p.mul(scaled, has)
    if call.output == 7:
        made = s.p.pad(s.p.transpose(made), 0, 6, 0)
        var body = s.p.narrow(made, 0, 6, rows)
        _checked(s, body, s.p.narrow(s.p.reshape(s.answer, [rows + 6, d]), 0, 6, rows))
        return made
    _checked(s, made, s.answer)
    return made


def _of_dict(call: RuleCall, key: String, default: Float64) raises -> Float64:
    """The number a scaling's settings give `key`: a mapping, read in the node's arguments as they were written. At most three a
    binding."""
    if call.arguments.byte_length() == 0:
        return default
    var doc = JsonDoc()
    var root = json_parse(doc, List[UInt8](call.arguments.as_bytes()))
    var given = json_member(doc, root, "scaling_method_params")
    if given < 0 or json_kind(doc, given) != JSON_OBJECT:
        return default
    var at = json_member(doc, given, key)
    if at < 0 or json_kind(doc, at) != JSON_NUMBER:
        return default
    return json_number_value(doc.text[at].copy())


def _limits(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var params = s.arg(String("params"))
    var errors = s.arg(String("bse"))
    if params < 0 or errors < 0 or call.output != 0 or s.arg(String("alpha")) >= 0 or s.p.shapes[params].count() != s.p.shapes[errors].count():
        return -1
    var reach = s.special(String("ndtri"), [s.constant(1.0 - 0.5 * call.real("alpha", 0.05))])
    var a = params
    var b = errors
    if s.p.rank(params) == 2:  # (a column a class: the classes come first in the answer)
        a = s.p.transpose(params)
        b = s.p.transpose(errors)
    var half = s.p.mul(_column(s, b), reach)
    var middle = _column(s, a)
    var made = s.p.join([s.p.sub(middle, half), s.p.add(middle, half)], 1)
    _checked(s, made, s.answer)
    return made


def _curve(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var prob = s.arg(String("y_prob"))
    if prob < 0 or call.output != 1 or s.wants(String("y_true")):
        return -1
    var n = s.p.shapes[prob].count()
    var bins = call.whole("n_bins", 5)
    var shown = call.out_shape.count()
    if n * bins > _MOST_VALUES or bins < 1:
        return -1
    var line = _row(s, prob)
    var inner = s.p.full([1, 1], Float32(2))  # (one bin: no edge between)
    if bins > 1:
        var share = s.p.scale(s.p.add(_counting(s.p, bins - 1), s.p.full([1], Float32(1))), Float32(1.0 / Float64(bins)))
        inner = _row(s, share)
        if call.text("strategy", String("uniform")) == "quantile":
            var ordered = s.p.line(s.sorted(s.hold(line)))
            var place = s.p.scale(share, Float32(n - 1))
            var names: List[String] = [String("p"), String("n")]
            var given: List[Int] = [place, s.constant(Float64(n - 1))]
            var lower = _index(s.p, ordered, [s.formula(String("floor(p+0.000001)"), names, given)], [bins - 1])
            var upper = _index(s.p, ordered, [s.formula(String("F=floor(p+0.000001)+1; where(lt(F,n),F,n)"), names, given)], [bins - 1])
            var rest = s.formula(String("R=p-floor(p+0.000001); where(gt(R,0),R,0)"), names, given)
            inner = _row(s, s.p.add(lower, s.p.mul(s.p.sub(upper, lower), rest)))
    var bin = s.p.sum(s.p.compare(RULE_LT, inner, s.p.transpose(s.hold(line))), [1])  # (n, 1): the edges below each row's value
    var member = s.p.compare(RULE_EQ, _column(s, _counting(s.p, bins)), s.p.transpose(bin))  # (bins, n)
    var some = s.p.compare(RULE_GT, s.p.sum(member, [1]), s.p.full([1, 1], Float32(0)))
    var order = s.p.mul(some, _running(s, some, 0, False))
    var wanted = s.p.add(_column(s, _counting(s.p, shown)), s.p.full([1, 1], Float32(1)))
    var rows = s.hold(s.p.matmul(s.p.compare(RULE_EQ, wanted, s.p.transpose(order)), member))  # (shown, n)
    var made = s.p.div(s.p.matmul(rows, s.p.transpose(line)), s.p.sum(rows, [1]))
    _checked(s, made, s.answer)
    return made


def _variogram(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """Half the mean squared difference of the pairs whose distance a bin holds, or Cressie and Hawkins' fourth power of the mean root."""
    var pos = s.arg(String("pos"))
    var field = s.arg(String("field"))
    if pos < 0 or field < 0 or s.wants(String("pos")) or s.arg(String("direction")) >= 0 or s.arg(String("angles")) >= 0 or call.output != 1:
        return -1
    var n = s.p.shapes[field].count()
    var bins = call.out_shape.count()
    var d = s.p.shapes[pos].count() // n
    if n * n * max(bins, d) > _MOST_VALUES or call.at("angles") >= 0:
        return -1
    var edges = s.arg(String("bin_edges"))
    var place = s.p.reshape(pos, [d, n])
    if edges < 0:  # (the function's own edges)
        edges = s.p.call(String("standard_bins"), [place], String("\"pos\": {\"@input\": 0}, \"dim\": ") + String(d), [bins + 1])
    if s.p.shapes[edges].count() != bins + 1:
        return -1
    var apart = s.p.sub(s.p.reshape(place, [d, n, 1]), s.p.reshape(place, [d, 1, n]))
    var far = s.p.reshape(s.p.sqrt(s.p.sum(s.p.mul(apart, apart), [0])), [1, n * n])
    var line = _column(s, edges)
    var held = s.p.mul(s.p.compare(RULE_GE, far, s.p.narrow(line, 0, 0, bins)), s.p.compare(RULE_LT, far, s.p.narrow(line, 0, 1, bins)))
    held = s.hold(s.p.mul(held, s.p.reshape(s.p.pattern(n, RULE_LT), [1, n * n])))  # (bins, pairs)
    var gaps = s.p.reshape(s.p.sub(_column(s, field), _row(s, field)), [n * n, 1])
    var count = s.p.sum(held, [1])
    var made: Int
    if call.text("estimator", String("matheron")) == "cressie":
        var roots = s.formula(String("A=abs(g); where(gt(A,0),sqrt(where(gt(A,0),A,1)),0)"), [String("g")], [gaps])
        made = s.formula(String("N=where(gt(n,0),n,1); M=t/N; where(gt(n,0),0.5*M*M*M*M/(0.457+0.494/N+0.045/(N*N)),0)"),
                         [String("t"), String("n")], [s.p.matmul(held, roots), count])
    else:
        made = s.formula(String("0.5*t/where(gt(n,0),n,1)"), [String("t"), String("n")], [s.p.matmul(held, s.p.mul(gaps, gaps)), count])
    _checked(s, made, s.answer)
    return made


# ================================================================================================ rows drawn
def _drawn(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The rows of one of the arrays given, at the places the function draws: asked of it with the rows' numbers for an array."""
    var given = s.items(String("arrays"))
    if len(given) == 0:
        return -1
    var which = 0
    var asked = 0
    if call.name.endswith("train_test_split"):
        which = call.output // 2 - 1  # (part j of output k of two is number k + 2 (j + 1))
        asked = 2 + call.output % 2
    elif len(given) > 1 or call.output > 0:
        which = call.output - 1
    if which < 0 or which >= len(given):
        return -1
    var x = given[which]
    var n = s.p.dim(x, 0)
    var count = call.out_shape.d[0]
    if s.p.rank(x) < 1 or n >= 16777216:
        return -1
    var args: List[Int] = [_counting(s.p, n)]
    var words = String("\"arrays\": [{\"@input\": 0}]")
    for k in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        if call.array_keys[k] != "arrays":
            words += String(", \"") + call.array_keys[k] + "\": {\"@input\": " + String(len(args)) + "}"
            args.append(s.raw[k])
    for k in range(len(call.keys)):  # small-loop(the call's named values)
        if call.keys[k] != "device":
            var fine = True
            words += String(", \"") + call.keys[k] + "\": " + _value_text(call.values[k], fine)
    var places: Int
    if asked == 0:
        places = s.p.call(call.name, args, words, [count])
    else:
        var other = n - count  # (every row is in one of the two parts, unless fewer were asked for)
        var called = s.p.call(call.name, args, words, [count if asked == 2 else max(other, 1)])
        places = s.p.output(called, asked, [count])
    var made = _index(s.p, x, [s.hold(places)], [count])
    _checked(s, made, s.answer)
    return made
