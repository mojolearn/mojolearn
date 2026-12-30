# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""FUNCTIONS OF A TABLE OF ROWS AS THEIR OWN FORMULAS (lane w1106, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4): one
statement each (autograd/function_rule_state.mojo), after scikit-learn's and SciPy's definitions.

  feature_selection.r_regression     r = the correlation of each column with y;   f_regression   F = r^2 (n - 2) / (1 - r^2)
  feature_selection.f_classif, chi2  the classes as pairs: E_ij = 1 where rows i and j have one label, c_i the size of row i's
                                     class, E X / c the class means; a sum over the classes is the rows' sum over c
  metrics.calinski_harabasz_score    (B (n - k)) / (W (k - 1)), B and W the squares between and within
  metrics.davies_bouldin_score       the mean over clusters of the greatest (s_i + s_j) / |m_i - m_j|
  metrics.silhouette_samples, silhouette_score   (b - a) / max(a, b) of Euclidean distances
  covariance.oas, ledoit_wolf, ledoit_wolf_shrinkage, log_likelihood
  spatial.procrustes                 both centred and of unit size; R the polar factor and s the singular values' sum of A' B
  spatial.distance.directed_hausdorff   the greatest of the least distances
  cluster.hierarchy.single, complete, linkage of these two   each height is ONE of the distances given: the merges are constant
                                     the other methods and spatial's rectangles: autograd/function_rules_merges.mojo
  preprocessing.robust_scale         (x - median) / (q3 - q1) by column
  mcrisk.stress_test, conformal.regression_mean_width_score, utils.safe_sqr   a product, a mean of hi - lo, a square
  pde.heat (periodic, 'explicit' or 'jacobi'), pde.spectral_heat, pde.spectral_poisson   linear maps equal to their own
                                     transpose: the gradient is the same call of G (function_rule_state.mojo `_pull_call`)

TIES AND KINKS. The greatest and least of a slice share a gradient equally among equals; a distance of 0 has slope 0 (torch.cdist's).
Two equal distances of a hierarchy are refused: which of them merges is a choice.
A pair table holds (n, n) numbers, for at most 4096 rows. REFUSED in words: labels as a tensor that requires a gradient (they are
names), a sampled silhouette, metrics but Euclid's, centred=False.

CARE: once per node, output and set of shapes; no loop over rows. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GT, RULE_NE
from autograd.function_rule_state import RuleStatement
from autograd.function_rules_expr import rule_row
from autograd.function_rules_merges import merged_heights, rectangle_state
from core.member_schema_types import SchemaValue

comptime TABLES_FIRST = 21100

comptime TABLE_NAMES: StaticString = """
feature_selection.r_regression,feature_selection.f_regression,feature_selection.f_classif,feature_selection.chi2
metrics.calinski_harabasz_score,metrics.davies_bouldin_score,metrics.silhouette_samples,metrics.silhouette_score
covariance.oas,covariance.ledoit_wolf,covariance.ledoit_wolf_shrinkage,covariance.log_likelihood
spatial.procrustes,spatial.distance.directed_hausdorff
cluster.hierarchy.single,cluster.hierarchy.complete,cluster.hierarchy.linkage,cluster.hierarchy.average,cluster.hierarchy.weighted,cluster.hierarchy.centroid,cluster.hierarchy.median,cluster.hierarchy.ward
spatial.rectangle,spatial.rectangle_volume,spatial.rectangle_split,spatial.rectangle_min_distance_point,spatial.rectangle_max_distance_point,spatial.rectangle_min_distance_rectangle,spatial.rectangle_max_distance_rectangle
preprocessing.robust_scale,mcrisk.stress_test,conformal.regression_mean_width_score,utils.safe_sqr
pde.heat,pde.spectral_heat,pde.spectral_poisson
"""

comptime _MOST_ROWS = 4096
comptime _MOST_PAIRS = 67108864
comptime _LOG_2PI = 1.8378770664093453


def fn_tables_find(name: String) raises -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    var row = String("")
    return TABLES_FIRST if rule_row(TABLE_NAMES, name, row) >= 0 else -1


def fn_tables_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if fn_tables_find(name) < 0:
        return String("")
    if name.startswith("pde."):
        return String(". Its rule serves the field at the start; pde.heat with periodic ends and method 'explicit' or 'jacobi'")
    if name.startswith("cluster."):
        return String(". Its rule serves the condensed distances of a linkage with the merges held: single and complete where the "
                      + "distances are all different, the other methods for at most 256 observations")
    if name.startswith("spatial.rectangle"):
        return String(". Its rule serves the bounds, the split, the points and the other rectangle, for at most 64 axes")
    if name.startswith("metrics."):
        return String(". Its rule serves X, of at most 4096 rows, by Euclidean distances and without a sample; the labels are names")
    if name.startswith("feature_selection."):
        return String(". Its rule serves X (r_regression, f_regression: and y), centred; class labels are names")
    return String(". Its rule serves dense real matrices")


def fn_tables_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    if call.complex:
        return -1
    ref name = call.name
    if name.startswith("pde."):
        return _own_transpose(call, s)
    if name == "feature_selection.r_regression" or name == "feature_selection.f_regression":
        return _correlated(call, s)
    if name == "feature_selection.f_classif" or name == "feature_selection.chi2":
        return _by_class(call, s)
    if name.startswith("metrics."):
        return _clusters(call, s)
    if name.startswith("covariance."):
        return _covariances(call, s)
    if name == "spatial.procrustes":
        return _procrustes(call, s)
    if name == "spatial.distance.directed_hausdorff":
        return _hausdorff(call, s)
    if name.startswith("spatial.rectangle"):
        return rectangle_state(call, s)
    if name.startswith("cluster."):
        return _heights(call, s)
    if name == "preprocessing.robust_scale":
        return tables_robust(call, s, s.arg(String("X")))
    if call.output != 0:
        return -1
    if name == "utils.safe_sqr":
        var x = s.arg(String("X"))
        return s.p.mul(x, x) if x >= 0 else -1
    if name == "mcrisk.stress_test":
        var positions = s.arg(String("positions"))
        var scenarios = s.arg(String("scenarios"))
        if positions < 0 or scenarios < 0 or s.p.rank(positions) != 1 or s.p.rank(scenarios) != 2:
            return -1
        return s.p.line(s.p.matmul(scenarios, s.p.reshape(positions, [s.p.dim(positions, 0), 1])))
    var intervals = s.arg(String("y_intervals"))  # (rows, 2, levels), or (rows, 2) of one level
    if intervals >= 0 and s.p.rank(intervals) == 2:
        intervals = s.p.reshape(intervals, [s.p.dim(intervals, 0), s.p.dim(intervals, 1), 1])
    if intervals < 0 or s.p.rank(intervals) != 3 or s.p.dim(intervals, 1) != 2:
        return -1
    # (hi - lo as conformal/words.mojo `cw_width_chunk` adds it: a crossed interval's width is below 0, not turned)
    var width = s.p.sub(s.p.narrow(intervals, 1, 1, 1), s.p.narrow(intervals, 1, 0, 1))
    return s.p.line(s.mean(width, [0]))


# ================================================================================================ steps
def _centred(mut s: RuleStatement, x: Int) raises -> Int:
    return s.p.sub(x, s.mean(x, [0]))


def _is_table(s: RuleStatement, v: Int) -> Bool:
    return v >= 0 and s.p.rank(v) == 2


def _distances(mut s: RuleStatement, a: Int, b: Int) raises -> Int:
    """The Euclidean distances of the rows of a from those of b; 0, of slope 0, where two are equal."""
    var n = s.p.dim(a, 0)
    var m = s.p.dim(b, 0)
    var d = s.p.dim(a, 1)
    var apart = s.p.sub(s.p.reshape(a, [n, 1, d]), s.p.reshape(b, [1, m, d]))
    var squares = s.p.reshape(s.p.sum(s.p.mul(apart, apart), [2]), [n, m])
    return s.formula(String("where(gt(q,0),sqrt(where(gt(q,0),q,1)),0)"), [String("q")], [squares])


def _pairs(mut s: RuleStatement, labels: Int, n: Int, mut sizes: Int, mut classes: Int) raises -> Int:
    """(n, n): 1 where two rows have one label. `sizes` (n, 1): how many rows have row i's; `classes`, one number: how many
    labels there are (the sum over the rows of 1 / sizes, a whole number)."""
    var column = s.p.reshape(labels, [n, 1])
    var same = s.hold(s.p.compare(RULE_EQ, column, s.p.reshape(labels, [1, n])))
    sizes = s.hold(s.p.sum(same, [1]))
    var shares = s.total(s.p.reciprocal(sizes))
    classes = s.hold(s.formula(String("floor(k+0.5)"), [String("k")], [shares]))
    return same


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
    if n > _MOST_ROWS:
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


# ================================================================================================ clusterings
def _clusters(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("X"))
    var labels = s.arg(String("labels"))
    if not _is_table(s, x) or labels < 0 or s.wants(String("labels")) or call.output != 0:
        return -1
    var n = s.p.dim(x, 0)
    if n > _MOST_ROWS or s.p.shapes[labels].count() != n:
        return -1
    var sizes = -1
    var classes = -1
    if call.name.startswith("metrics.silhouette_"):
        if call.text("metric", String("euclidean")) != "euclidean" or call.at("sample_size") >= 0:
            return -1
        var same = _pairs(s, labels, n, sizes, classes)
        var d = _distances(s, x, x)
        var own = s.p.sum(s.p.mul(d, same), [1])
        var a = s.formula(String("where(gt(c,1),t/where(gt(c,1),c-1,1),0)"), [String("t"), String("c")], [own, sizes])
        # the mean distance of row i from the cluster of row j, and the least of them over the other clusters
        var means = s.p.div(s.p.matmul(d, same), s.p.transpose(sizes))
        var others = s.formula(String("where(gt(e,0),1e30,m)"), [String("e"), String("m")], [same, means])
        var b = s.p.scale(s.p.largest(s.p.scale(others, Float32(-1)), [1]), Float32(-1))
        var greater = s.most_of(a, b)
        var each = s.formula(String("where(gt(c,1),(b-a)/where(gt(c,1),g,1),0)"),
                             [String("a"), String("b"), String("g"), String("c")], [a, b, greater, sizes])
        var line = s.p.line(each)
        return line if call.name == "metrics.silhouette_samples" else s.mean(line, [0])
    var same = _pairs(s, labels, n, sizes, classes)
    var middles = s.p.div(s.p.matmul(same, x), sizes)
    var inside = s.p.sub(x, middles)
    if call.name == "metrics.calinski_harabasz_score":
        var out_of = s.p.sub(middles, s.mean(x, [0]))
        var b = s.total(s.p.mul(out_of, out_of))
        var w = s.total(s.p.mul(inside, inside))
        var between = s.p.sub(classes, s.constant(1.0))
        var rest = s.p.sub(s.constant(Float64(n)), classes)
        return s.p.div(s.p.mul(b, rest), s.p.mul(w, between))
    # Davies and Bouldin: s_i the mean distance of a cluster's rows from their middle
    var squares = s.p.sum(s.p.mul(inside, inside), [1])
    var far = s.formula(String("where(gt(q,0),sqrt(where(gt(q,0),q,1)),0)"), [String("q")], [squares])
    var spread = s.p.div(s.p.matmul(same, far), sizes)
    var gaps = _distances(s, middles, middles)
    var both = s.p.add(spread, s.p.transpose(spread))
    # (a cluster beside itself is left out by its label: two rows' sums of one cluster need not have one last bit)
    var ratios = s.formula(String("where(gt(g,0)*(1-e),t/where(gt(g,0),g,1),0)"), [String("t"), String("g"), String("e")],
                           [both, gaps, same])
    var worst = s.p.largest(ratios, [1])
    var total = s.total(s.p.div(worst, sizes))
    return s.p.div(total, classes)


# ================================================================================================ covariances
def _covariances(call: RuleCall, mut s: RuleStatement) raises -> Int:
    if call.name == "covariance.log_likelihood":
        var emp = s.arg(String("emp_cov"))
        var precision = s.arg(String("precision"))
        if not _is_table(s, emp) or not _is_table(s, precision) or call.output != 0:
            return -1
        var p = s.p.dim(precision, 0)
        var made = s.call(String("linalg.slogdet"), [String("a")], [precision], List[Int]())
        var log_volume = s.p.reshape(s.part(made, 1, List[Int]()), [1])
        var fit = s.total(s.p.mul(emp, precision))
        var whole = s.p.sub(s.p.sub(log_volume, fit), s.constant(Float64(p) * _LOG_2PI))
        return s.p.scale(whole, Float32(0.5))
    var x = s.arg(String("X"))
    if not _is_table(s, x) or call.output > 1:
        return -1
    if call.name == "covariance.oas":
        return tables_shrunk(call, s, x, String("oas"), 0.0, call.output)
    if call.name == "covariance.ledoit_wolf_shrinkage":
        return tables_shrunk(call, s, x, String("ledoit_wolf"), 0.0, 1) if call.output == 0 else -1
    return tables_shrunk(call, s, x, String("ledoit_wolf"), 0.0, call.output)


def tables_shrunk(call: RuleCall, mut s: RuleStatement, x: Int, how: String, given: Float64, output: Int) raises -> Int:
    """The covariance of the rows x shrunk towards the mean variance times the identity (`output` 0) or the share itself (1).
    `how`: 'none', 'given' (the share `given`), 'oas', 'ledoit_wolf'. The classes' too (autograd/member_rules_stated.mojo)."""
    var n = s.p.dim(x, 0)
    var p = s.p.dim(x, 1)
    if n < 2 or (p < 2 and how != "none" and how != "given"):
        return -1
    var rows = x if call.truth("assume_centered", False) else _centred(s, x)
    var emp = s.p.scale(s.p.matmul(s.p.transpose(rows), rows), Float32(1.0 / Float64(n)))
    if how == "none":
        return emp if output == 0 else -1
    var unit = s.p.pattern(p, RULE_EQ)
    var level = s.p.scale(s.total(s.p.mul(emp, unit)), Float32(1.0 / Float64(p)))  # the mean variance
    var squares = s.total(s.p.mul(emp, emp))
    var share: Int
    if how == "given":
        share = s.constant(given)
    elif how == "oas":
        var mean_square = s.p.scale(squares, Float32(1.0 / Float64(p * p)))
        share = s.formula(String("R=(a+m*m)/((n+1)*(a-m*m/p)); where(lt(R,1),R,1)"),
                          [String("a"), String("m"), String("n"), String("p")],
                          [mean_square, level, s.constant(Float64(n)), s.constant(Float64(p))])
    else:
        # beta over delta: the variance of the entries over their distance from level I (Ledoit and Wolf)
        var each = s.p.sum(s.p.mul(rows, rows), [1])
        var fourth = s.total(s.p.mul(each, each))
        share = s.formula(String("B=(f/n-q)/(p*n); D=(q-p*m*m)/p; where(lt(B,D),B/D,1)"),
                          [String("f"), String("q"), String("m"), String("n"), String("p")],
                          [fourth, squares, level, s.constant(Float64(n)), s.constant(Float64(p))])
    if output == 1:
        return share
    var one = s.p.reshape(share, [1, 1])
    var kept = s.p.sub(emp, s.p.mul(emp, one))
    var added = s.p.mul(unit, s.p.mul(one, s.p.reshape(level, [1, 1])))
    return s.p.add(kept, added)


# ================================================================================================ points
def _unit_size(mut s: RuleStatement, x: Int) raises -> Int:
    var middle = _centred(s, x)
    var size = s.p.sqrt(s.total(s.p.mul(middle, middle)))
    return s.p.div(middle, s.p.reshape(size, [1, 1]))


def _procrustes(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var first = s.arg(String("data1"))
    var second = s.arg(String("data2"))
    if not _is_table(s, first) or not _is_table(s, second) or call.output > 2:
        return -1
    var a = _unit_size(s, first)
    if call.output == 0:
        return a
    var b = _unit_size(s, second)
    var d = s.p.dim(a, 1)
    var both = s.p.matmul(s.p.transpose(a), b)
    var turn = s.call(String("linalg.polar"), [String("a")], [both], [d, d])
    var sizes = s.call(String("linalg.svdvals"), [String("a")], [both], [d])
    var scale = s.p.reshape(s.total(sizes), [1, 1])
    var moved = s.p.mul(s.p.matmul(b, s.p.transpose(turn)), scale)
    if call.output == 1:
        return moved
    var lost = s.p.sub(a, moved)
    return s.total(s.p.mul(lost, lost))


def _hausdorff(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var u = s.arg(String("u"))
    var v = s.arg(String("v"))
    if not _is_table(s, u) or not _is_table(s, v) or call.output != 0:
        return -1
    if s.p.dim(u, 0) * s.p.dim(v, 0) > _MOST_PAIRS // max(s.p.dim(u, 1), 1):
        return -1
    var d = _distances(s, u, v)
    var least = s.p.scale(s.p.largest(s.p.scale(d, Float32(-1)), [1]), Float32(-1))
    return s.p.line(s.p.largest(least, [0]))


def _heights(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The heights of a single or complete linkage: each is one of the distances, bit for bit (the least or greatest of those between
    two clusters), so the answer itself says which."""
    var y = s.arg(String("y"))
    if y < 0 or s.p.rank(y) != 1 or call.output != 0 or call.out_shape.ndim != 2 or call.truth("optimal_ordering", False):
        return -1
    var method = String(call.name[byte=call.name.rfind(".") + 1:])
    if method == "linkage":
        method = call.text("method", String("single"))
    if method != "single" and method != "complete":
        return merged_heights(call, s, y, method)
    var merges = call.out_shape.d[0]
    var count = s.p.dim(y, 0)
    if merges < 1 or merges * count > _MOST_PAIRS:
        return -1
    var table = s.hold(s.p.reshape(s.answer, [merges, 4]))
    var heights = s.p.narrow(table, 1, 2, 1)
    var row = s.p.reshape(y, [1, count])
    var is_it = s.hold(s.p.compare(RULE_EQ, heights, row))
    var found = s.p.sum(is_it, [1])
    var one = s.p.number(found, Float32(1))
    s.refuse(s.p.compare(RULE_NE, found, one), String("two of the distances are equal, and which of them merges is a choice"))
    var moved = s.p.matmul(is_it, s.p.reshape(y, [count, 1]))
    return s.p.pad(moved, 1, 2, 1)  # (the merged clusters and their sizes are whole numbers: constant)


# ================================================================================================ a column's own scale, and linear maps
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


def _own_transpose(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """A linear map whose matrix is symmetric: the call itself, whose adjoint is the same call of the gradient."""
    var key = String("f") if call.name == "pde.spectral_poisson" else String("u0")
    var x = s.arg(key)
    if x < 0 or call.output != 0:
        return -1
    if call.name == "pde.heat":
        var method = call.text("method", String("explicit"))
        if call.text("bc", String("periodic")) != "periodic" or (method != "explicit" and method != "jacobi"):
            return -1  # (conjugate gradients are no linear map of the field; at other ends the map is not its own transpose)
    var named = List[String]()
    var values = List[SchemaValue]()
    for k in range(len(call.keys)):  # small-loop(the call's named values)
        if call.keys[k] != "device":  # (every call of a rule's program names the node's device already)
            named.append(call.keys[k].copy())
            values.append(call.values[k].copy())
    return s.call_with(call.name, [key], [x], named, values, s.p.dims(x))
