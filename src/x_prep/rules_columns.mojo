# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SCORES AND THE SCALE OF A TABLE'S COLUMNS AS THEIR OWN FORMULAS (lane w1106, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md
part (d), T4; beside the functions since lane w1110d, answered by x_prep/rule_rows_utils.mojo): one statement each (autograd/
function_rule_state.mojo), after scikit-learn's definitions.

  feature_selection.r_regression     r = the correlation of each column with y;   f_regression   F = r^2 (n - 2) / (1 - r^2)
  feature_selection.f_classif, chi2  the classes as pairs: E_ij = 1 where rows i and j have one label, c_i the size of row i's
                                     class, E X / c the class means; a sum over the classes is the rows' sum over c
  preprocessing.robust_scale         (x - median) / (q3 - q1) by column
  utils.safe_sqr                     a square

REFUSED in words: labels as a tensor that requires a gradient (they are names), centred=False.

CARE: once per node, output and set of shapes; no loop over rows. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GT
from autograd.function_rule_rows import MOST_ROWS, _centred, _is_table, _pairs
from autograd.function_rule_state import RuleStatement
from autograd.function_rules_expr import rule_row

comptime TABLE_COLUMNS_FIRST = 21100

comptime TABLE_COLUMN_NAMES: StaticString = """
feature_selection.r_regression,feature_selection.f_regression,feature_selection.f_classif,feature_selection.chi2
preprocessing.robust_scale,utils.safe_sqr
"""


def table_columns_find(name: String) raises -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    var row = String("")
    return TABLE_COLUMNS_FIRST if rule_row(TABLE_COLUMN_NAMES, name, row) >= 0 else -1


def table_columns_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if table_columns_find(name) < 0:
        return String("")
    if name.startswith("feature_selection."):
        return String(". Its rule serves X (r_regression, f_regression: and y), centred; class labels are names")
    return String(". Its rule serves dense real matrices")


def table_columns_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    if call.complex:
        return -1
    ref name = call.name
    if name == "feature_selection.r_regression" or name == "feature_selection.f_regression":
        return _correlated(call, s)
    if name == "feature_selection.f_classif" or name == "feature_selection.chi2":
        return _by_class(call, s)
    if name == "preprocessing.robust_scale":
        return tables_robust(call, s, s.arg(String("X")))
    if call.output != 0:
        return -1
    var x = s.arg(String("X"))
    return s.p.mul(x, x) if x >= 0 else -1  # (utils.safe_sqr)


def _tail(mut s: RuleStatement, freedom: Int, rest: Int, f: Int) raises -> Int:
    """P(F > f) of the F law."""
    return s.special(String("fdtrc"), [freedom, rest, f])


# ================================================================================================ scores of the columns
def _correlated(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("X"))
    var y = s.arg(String("y"))
    if not _is_table(s, x) or y < 0 or s.p.shapes[y].count() != s.p.dim(x, 0) or not call.truth("center", True):
        return -1
    var n = s.p.dim(x, 0)
    if n < 3:
        return -1
    var a = _centred(s, x)
    var b = _centred(s, s.p.reshape(y, [n, 1]))
    var above = s.p.sum(s.p.mul(a, b), [0])
    var under = s.p.sqrt(s.p.mul(s.p.sum(s.p.mul(a, a), [0]), s.p.sum(s.p.mul(b, b), [0])))
    var r = s.p.line(s.p.div(above, under))
    if call.name == "feature_selection.r_regression":
        return r if call.output == 0 else -1
    var rest = s.constant(Float64(n - 2))
    var f = s.formula(String("r*r/(1-r*r)*d"), [String("r"), String("d")], [r, rest])
    if call.output == 0:
        return f
    return _tail(s, s.constant(1.0), rest, f) if call.output == 1 else -1


def _by_class(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("X"))
    var y = s.arg(String("y"))
    if not _is_table(s, x) or y < 0 or s.wants(String("y")) or s.p.shapes[y].count() != s.p.dim(x, 0) or call.output > 1:
        return -1
    var n = s.p.dim(x, 0)
    if n > MOST_ROWS:
        return -1
    var sizes = -1
    var classes = -1
    var same = _pairs(s, y, n, sizes, classes)
    var sums = s.p.matmul(same, x)
    var one = s.constant(1.0)
    var between = s.p.sub(classes, one)
    if call.name == "feature_selection.chi2":
        # observed O = the class sums, expected E = the class' share of the column's sum
        var expected = s.p.mul(s.p.scale(sizes, Float32(1.0 / Float64(n))), s.p.sum(x, [0]))
        var lost = s.p.sub(sums, expected)
        var each = s.p.div(s.p.div(s.p.mul(lost, lost), expected), sizes)
        var statistic = s.p.line(s.p.sum(each, [0]))
        return statistic if call.output == 0 else s.special(String("chdtrc"), [between, statistic])
    var middles = s.p.div(sums, sizes)
    var out_of = s.p.sub(middles, s.mean(x, [0]))
    var inside = s.p.sub(x, middles)
    var b = s.p.line(s.p.sum(s.p.mul(out_of, out_of), [0]))
    var w = s.p.line(s.p.sum(s.p.mul(inside, inside), [0]))
    var rest = s.p.sub(s.constant(Float64(n)), classes)
    var f = s.p.div(s.p.div(b, between), s.p.div(w, rest))
    return f if call.output == 0 else _tail(s, between, rest, f)


# ================================================================================================ a column's own scale
def tables_robust(call: RuleCall, mut s: RuleStatement, x: Int) raises -> Int:
    """The rows x less their columns' medians, over the distance of two quantiles; RobustScaler.fit_transform's too, whose
    construction has the parameters of these names (autograd/member_rules_stated.mojo)."""
    if not _is_table(s, x) or call.output != 0 or call.whole("axis", 0) != 0 or call.truth("unit_variance", False):
        return -1
    var n = s.p.dim(x, 0)
    var d = s.p.dim(x, 1)
    var low = 25.0
    var high = 75.0
    var at = call.at("quantile_range")
    if at >= 0:
        if len(call.values[at].numbers) != 2:
            return -1
        low = call.values[at].numbers[0]
        high = call.values[at].numbers[1]
    elif s.arg(String("quantile_range")) >= 0:
        return -1
    var ordered = s.sorted(s.p.transpose(x))  # (d, n), each column of x ascending
    var made = x
    if call.truth("with_centering", True):
        made = s.p.sub(made, s.p.reshape(_quantile(s, ordered, n, 0.5), [1, d]))
    if call.truth("with_scaling", True):
        var span = s.p.sub(_quantile(s, ordered, n, high / 100.0), _quantile(s, ordered, n, low / 100.0))
        var size = s.p.reshape(span, [1, d])
        var none = s.p.number(size, Float32(0))
        var some = s.p.compare(RULE_GT, size, none)
        s.refuse(s.p.compare(RULE_EQ, size, none), String("a column's quantiles are equal, and it is not divided by their distance"))
        made = s.p.div(made, s.p.pick(some, size, s.p.number(size, Float32(1))))
    return made


def _quantile(mut s: RuleStatement, ordered: Int, n: Int, q: Float64) raises -> Int:
    """The quantile q of each ascending row (rows, n), linear between two values."""
    var place = q * Float64(n - 1)
    var below = min(Int(place), n - 1)
    var above = min(below + 1, n - 1)
    var part = place - Float64(below)
    var a = s.p.scale(s.p.narrow(ordered, 1, below, 1), Float32(1.0 - part))
    var b = s.p.scale(s.p.narrow(ordered, 1, above, 1), Float32(part))
    return s.p.add(a, b)
