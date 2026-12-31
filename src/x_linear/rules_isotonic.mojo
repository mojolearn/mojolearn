# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ISOTONIC FIT AS ITS OWN FORMULA (lane w1106, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4), over
autograd/function_rule_state.mojo; beside the linear models' functions since lane w1110b, answered by
x_linear/rule_rows_linear.mojo (out of optimize's constrained problems, unchanged).

  isotonic.isotonic_regression, optimize.isotonic_regression   each value is the weighted mean of the targets of its pool
  IsotonicRegression.predict, transform   the line pieces between them, in X and through the fit (x_linear/rule_rows_models.mojo)

THE POOLS ARE THE SOLVER'S OWN RECORD, NEVER A TOLERANCE (audit w1106a): two values of the fit that are equal bit for bit are
one pool (the algorithm writes one mean to all of a pool, and a monotone fit's equal values are neighbours), so in
`identical` they are the same on every column and on the host.

THE COST. An (n, n) matrix of pools, for at most 4096 values. CARE: once per node, output and set of shapes. State: none.
Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GT
from autograd.function_rule_pieces import line_pieces
from autograd.function_rule_rows import _row
from autograd.function_rule_state import RuleStatement, stated_checked
from autograd.member_family import MEMBER_FIT_ROWS, MEMBER_FIT_TARGET, MEMBER_FIT_WEIGHTS

comptime ISOTONIC_FIRST = 20901
comptime _MOST_POOLED = 4096
#: rows of the fit times points asked for
comptime _MOST_MATCHED = 67108864


def isotonic_find(name: String) -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    return ISOTONIC_FIRST if name == "isotonic.isotonic_regression" or name == "optimize.isotonic_regression" else -1


def isotonic_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if isotonic_find(name) < 0:
        return String("")
    return String(". Its rule serves the fit of at most 4096 targets, without y_min or y_max, with respect to whichever of y, weights and "
                  + "sample_weight it takes")


def isotonic_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The fit as it moves with its targets and their weights (module note); -1: no rule for these arguments."""
    if call.complex:
        return -1
    var y = s.arg(String("y"))
    var w = s.arg(String("weights"))
    if w < 0:
        w = s.arg(String("sample_weight"))
    if y < 0 or s.p.rank(y) != 1 or call.output != 0 or call.at("y_min") >= 0 or call.at("y_max") >= 0:
        return -1
    return _pooled(s, s.hold(s.p.line(s.answer)), y, w)


def _pooled(mut s: RuleStatement, fit: Int, y: Int, w: Int) raises -> Int:
    """By target its pool's mean, weighted by `w` (-1: evenly); a pool is the targets whose fitted values `fit` (n,) are one number. -1:
    more targets than the matrix of pools is made for."""
    var n = s.p.dim(fit, 0)
    if n > _MOST_POOLED:
        return -1
    var same = s.p.compare(RULE_EQ, s.p.reshape(fit, [n, 1]), s.p.reshape(fit, [1, n]))
    var targets = s.p.reshape(y, [n, 1])
    if w < 0:
        var each = s.p.sum(same, [1])
        return s.p.line(s.p.div(s.p.matmul(same, targets), each))
    var weights = s.p.reshape(w, [s.p.shapes[w].count(), 1])
    var above = s.p.matmul(same, s.p.mul(weights, targets))
    return s.p.line(s.p.div(above, s.p.matmul(same, weights)))


# ------------------------------------------------------------------------------------------------ IsotonicRegression (lane w1268)
def isotonic_map_reads(call: RuleCall, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
    """What `isotonic_map_state` reads of the state: the knots and the fitted values there."""
    var k = call.whole("#X_thresholds_", 0)
    if k < 1:
        return False
    names.append(String("X_thresholds_"))
    dims.append([k])
    names.append(String("y_thresholds_"))
    dims.append([k])
    return True


def isotonic_map_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """IsotonicRegression.predict and transform: line pieces between the fitted values (autograd/function_rule_pieces.mojo), in the call's X;
    through fit(X, y, sample_weight) the knots are the rows' own X in their order and a height is its pool's weighted mean. -1: none for
    these arguments. The fitted value of a row is read from the thresholds, at the first knot not below it: a prediction there is
    interpolated, and may differ from its own pool's number in the last bit."""
    var x = s.arg(String("X"))
    if x < 0:
        return -1
    var n = s.p.shapes[x].count()
    if n != call.out_shape.count():
        return -1
    var at = s.p.reshape(x, [1, n])
    var knots = _row(s, s.others[0])
    var heights = _row(s, s.others[1])
    var rows = s.arg(String(MEMBER_FIT_ROWS))
    if rows >= 0:
        var y = s.arg(String(MEMBER_FIT_TARGET))
        var w = s.arg(String(MEMBER_FIT_WEIGHTS))
        var m = s.p.shapes[rows].count()
        if (y < 0 or s.p.shapes[y].count() != m or m > _MOST_POOLED or m * n > _MOST_MATCHED or call.at("y_min") >= 0
                or call.at("y_max") >= 0):
            return -1
        var k = s.p.dim(knots, 1)
        var given = s.p.reshape(rows, [1, m])
        var held = s.p.reshape(s.hold(rows), [m, 1])
        var under = s.p.reshape(s.p.sum(s.p.compare(RULE_GT, held, knots), [1]), [1, m])
        var last = s.formula(String("where(gt(c,k),k,c)"), [String("c"), String("k")], [under, s.constant(Float64(k - 1))])
        var fit = s.hold(s.p.line(s.picked(heights, s.hold(last))))
        var means = _pooled(s, fit, s.p.values(s.p.line(y), call.in_ids[call.array(MEMBER_FIT_TARGET)]), w)
        if w >= 0:
            s.refuse(s.formula(String("le(w,0)"), [String("w")], [s.hold(w)]), String("a sample weight is 0, whose row the fit leaves out"))
        if s.wants(String(MEMBER_FIT_ROWS)):
            var twins = s.p.sum(s.p.compare(RULE_EQ, held, s.p.reshape(held, [1, m])), [1])
            s.refuse(s.formula(String("gt(c,1)"), [String("c")], [twins]), String("two rows of the fit have one X, which it takes as one row"))
        var order = s.places(s.hold(given), False)
        knots = s.picked(given, order)
        heights = s.picked(_row(s, means), order)
    var made = line_pieces(s, knots, heights, at, s.wants(String("X")) or s.wants(String(MEMBER_FIT_ROWS)))
    stated_checked(s, made, s.answer)
    return s.p.line(made)
