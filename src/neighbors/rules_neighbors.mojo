# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT IS MADE OF THE NEAREST ROWS, AS FORMULAS OF THE ROWS (lane w1249, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md part (f)),
answered by neighbors/rule_rows_neighbors.mojo. Which fitted rows are nearest is a choice, constant between two distances' ties; with the
rows the call itself names standing, i of the query q, everything is a formula of q, of the fitted rows F and of the fit's targets y:

  near       kneighbors, query                    d(q, F_i)
  edges      radius_neighbors, query_radius       the same, an entry each, compressed by rows; graph: a sparse graph's data
  votes      KNeighborsRegressor.predict          sum a_i y_i / sum a_i, a = 1, or 1 / d with weights='distance'
             KNeighborsClassifier.predict_proba   the same of the classes as 0 and 1
  ball       the same of the rows within the radius
  outlier    LocalOutlierFactor: with r_ij = max(d_ij, the distance of j to its k-th nearest), l_i = 1 / (mean of i's r + 1e-10),
             score(q) = -mean of its rows' l_j / l_q; decision_function takes offset_ off
  centroids  NearestCentroid: 2 log prior_c - |(q - c) / s|^2, s the pooled deviation; two classes: their difference; its softmax

The gradient passes in X, in the fitted rows and the targets where the state was fitted in the graph on tensors that require it, and in
nothing the search decides. d is autograd/function_rule_apart.mojo's, whose two equal rows have the slope 0.
Where two rows tie for the k-th place, the derivative is that of the rows the call names.
REFUSED, in words: in the rows, 1 / d at a distance of 0 and a row at the radius itself (the vote jumps); metric_params; a radius that holds no row; a contamination
whose offset the fitted rows would move; what the formula does not give again in float32 (mode='connectivity', whose values are 1).

CARE: once per node, output and set of shapes. A recorded call of a vote asks the state for the rows its queries found (one more
search); `ball` and `outlier` through the fit measure every pair, at most 67,108,864 numbers. State: none. Unsafe memory operations:
none."""
from autograd.function_rule_apart import apart_rows, apart_serves, apart_table, rows_at
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_LE
from autograd.function_rule_rows import _row, row_places
from autograd.function_rule_state import RuleStatement, stated_checked
from autograd.function_rule_steps import _counting, _index, _spread
from autograd.member_family import ANSWERS_OF_X, MEMBER_FIT_ROWS, MEMBER_FIT_TARGET, member_fit_tensors
from autograd.rule_sparse import sparse_lines

#: the parameters whose lengths tell how many rows a state holds
comptime _ROWS_OF: StaticString = "#_fit_X"
comptime _ROWS_OF_TREE: StaticString = "#data"
comptime _WHICH: StaticString = "#@output "


def _is_tree(call: RuleCall) -> Bool:
    return call.name.startswith("KDTree.") or call.name.startswith("BallTree.")


def _fitted_rows(call: RuleCall) -> Int:
    """How many rows the state was fitted on, 0 where it does not say."""
    var tensors = member_fit_tensors(call.whole("@fit", 0))
    if tensors > 0:
        return call.in_shapes[len(call.in_shapes) - tensors].d[0]
    return call.whole(String(_ROWS_OF_TREE) if _is_tree(call) else String(_ROWS_OF), 0)


def _columns(call: RuleCall) -> Int:
    """How many columns the rows have, 0 where nothing of the node says it."""
    var tensors = member_fit_tensors(call.whole("@fit", 0))
    var at = call.array("X")
    if at < 0 and tensors > 0:
        at = len(call.in_shapes) - tensors
    return call.in_shapes[at].d[1] if at >= 0 and call.in_shapes[at].ndim == 2 else 0


def _metric(call: RuleCall) -> String:
    return call.text("metric", String("minkowski"))


def neighbors_reads(call: RuleCall, word: String, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
    """The rows found, and the fitted rows and targets where no tensor holds them; False: no rule for these arguments."""
    if word == "centroids":
        return _centroids_reads(call, names, dims)
    var m = _fitted_rows(call)
    var d = _columns(call)
    if m < 1 or d < 1 or call.at("metric_params") >= 0 or not apart_serves(_metric(call)):
        return False
    var tensors = member_fit_tensors(call.whole("@fit", 0))
    var x = call.array("X")
    var queries = call.in_shapes[x].d[0] if x >= 0 else m
    if word == "outlier":
        return _outlier_reads(call, m, d, tensors, names, dims)
    if word == "near":
        if call.out_shape.ndim != 2 or call.out_shape.d[0] != queries:
            return False
        names.append(String(_WHICH) + "1")
        dims.append(call.out_shape.dims())
    elif word == "edges" or word == "graph":
        if call.out_shape.ndim != 1 or call.out_shape.d[0] < 1:
            return False
        names.append(String(_WHICH) + ("0" if word == "edges" else "2"))
        dims.append([queries + 1])
        names.append(String(_WHICH) + "1")
        dims.append([call.out_shape.d[0]])
    elif word == "votes":
        var k = call.whole("n_neighbors", 5)
        if k < 1 or k > m or x < 0:
            return False
        names.append(String("#") + ANSWERS_OF_X + "kneighbors:1")
        dims.append([queries, k])
    elif x < 0:
        return False
    if tensors == 0:
        names.append(String("data") if _is_tree(call) else String("_fit_X"))
        dims.append([m, d])
    if (word == "votes" or word == "ball") and tensors < 2:
        var shares = call.name.endswith(".predict_proba")
        var several = 1 if shares else call.out_shape.count() // queries
        names.append(String("#_y") if shares else String("_y"))
        dims.append([several, m])
    return True


def neighbors_state(call: RuleCall, mut s: RuleStatement, word: String) raises -> Int:
    """The answer's formula, -1 where these arguments have none (module note)."""
    if word == "centroids":
        return _centroids(call, s)
    if word == "outlier":
        return _outlier(call, s)
    var metric = _metric(call)
    var p = call.real("p", 2.0)
    var x = s.arg(String("X"))
    var rows = s.arg(String(MEMBER_FIT_ROWS))
    var by_rows = word == "edges" or word == "graph"
    var next = 2 if by_rows else (0 if word == "ball" else 1)  # (the reads of the word itself come first)
    if rows < 0:
        rows = s.others[next]
        next += 1
    if x < 0:
        x = rows
    var made: Int
    if word == "near":
        var n = call.out_shape.d[0]
        var k = call.out_shape.d[1]
        var asked = s.p.line(_spread(s.p, s.p.reshape(_counting(s.p, n), [n, 1]), [n, k]))
        made = apart_rows(s, rows_at(s, x, asked), rows_at(s, rows, s.p.line(s.others[0])), metric, p)
    elif by_rows:
        var lines = s.hold(sparse_lines(s, s.others[0], call.out_shape.d[0]))
        made = apart_rows(s, rows_at(s, x, lines), rows_at(s, rows, s.others[1]), metric, p)
    else:
        made = _vote(call, s, word, x, rows, s.others[next] if next < len(s.others) else -1, metric, p)
    if made >= 0:
        stated_checked(s, made, s.answer)
    return made


# ================================================================================================ votes
def _targets(call: RuleCall, mut s: RuleStatement, held: Int, m: Int, t: Int) raises -> Int:
    """(m, t): the fitted targets; of a classifier each row's class as 0 and 1. `held`: the state's own, (outputs, rows)."""
    var y = s.arg(String(MEMBER_FIT_TARGET))
    if y >= 0:
        y = s.p.values(y, call.in_ids[call.array(MEMBER_FIT_TARGET)])
    if not call.name.endswith(".predict_proba"):
        if y >= 0:
            return s.p.reshape(y, [m, t]) if s.p.shapes[y].count() == m * t else -1
        return s.p.transpose(held) if held >= 0 else -1
    var codes = held
    if y >= 0:
        if s.p.shapes[y].count() != m:
            return -1
        codes = row_places(s, _row(s, y))
    if codes < 0:
        return -1
    return s.hold(s.p.compare(RULE_EQ, s.p.reshape(codes, [m, 1]), _row(s, _counting(s.p, t))))


def _shares_by_distance(mut s: RuleStatement, far: Int, inside: Int, moves: Bool) raises -> Int:
    """1 / far for each row of `inside`; where a query lies on rows of the fit, those alone, each 1."""
    var on_it = s.hold(s.formula(String("eq(d,0)*i"), [String("d"), String("i")], [far, inside]))
    if moves:
        s.refuse(on_it, String("a query lies on a fitted row, where the vote by distance jumps"))
    var any = s.hold(s.p.largest(on_it, [1]))
    return s.formula(String("i*where(gt(a,0),z,1/where(gt(d,0),d,1))"), [String("i"), String("a"), String("z"), String("d")],
                     [inside, any, on_it, far])


def _vote(call: RuleCall, mut s: RuleStatement, word: String, x: Int, rows: Int, held: Int, metric: String, p: Float64) raises -> Int:
    var n = s.p.dim(x, 0)
    var m = s.p.dim(rows, 0)
    var t = call.out_shape.count() // n
    var by = call.text("weights", String("uniform"))
    if by != "uniform" and by != "distance":
        return -1
    var y = _targets(call, s, held, m, t)
    if y < 0:
        return -1
    var moves = s.wants(String("X")) or s.wants(String(MEMBER_FIT_ROWS))
    if word == "ball":
        var far = apart_table(s, x, rows, metric, p)
        if far < 0:
            return -1
        var inside = s.hold(s.p.compare(RULE_LE, far, s.constant(call.real("radius", 1.0))))
        var weights = inside if by == "uniform" else _shares_by_distance(s, far, inside, moves)
        if moves:
            s.refuse(s.hold(s.p.compare(RULE_EQ, far, s.constant(call.real("radius", 1.0)))),
                     String("a fitted row lies at the radius itself, where it enters the vote and the vote jumps"))
        return s.p.div(s.p.matmul(weights, y), s.p.sum(weights, [1]))
    var k = s.p.dim(s.others[0], 1)
    var found = s.p.line(s.others[0])
    var each = s.p.reshape(rows_at(s, y, found), [n, k, t])
    if by == "uniform":
        return s.p.reshape(s.mean(each, [1]), [n, t])
    var asked = s.p.line(_spread(s.p, s.p.reshape(_counting(s.p, n), [n, 1]), [n, k]))
    var far = s.p.reshape(apart_rows(s, rows_at(s, x, asked), rows_at(s, rows, found), metric, p), [n, k])
    var weights = _shares_by_distance(s, far, s.p.full([n, k], Float32(1)), moves)
    var above = s.p.reshape(s.p.sum(s.p.mul(each, s.p.reshape(weights, [n, k, 1])), [1]), [n, t])
    return s.p.div(above, s.p.sum(weights, [1]))


# ================================================================================================ outliers
def _outlier_reads(call: RuleCall, m: Int, d: Int, tensors: Int, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
    var k = min(call.whole("n_neighbors", 20), m - 1)
    var x = call.array("X")
    if k < 1 or (x < 0 and tensors == 0):
        return False
    if call.name.endswith(".decision_function"):
        if tensors > 0 and not call.is_text("contamination") and call.at("contamination") >= 0:
            return False  # (the offset is a quantile of the fitted rows' own scores)
        names.append(String("offset_"))
        dims.append([1])
    if x >= 0:
        names.append(String("#") + ANSWERS_OF_X + "kneighbors:1")
        dims.append([call.in_shapes[x].d[0], k])
    if tensors == 0:
        names.append(String("_fit_X"))
        dims.append([m, d])
        names.append(String("_distances_fit_X_"))
        dims.append([m, k])
        names.append(String("_lrd"))
        dims.append([m])
    return m * m <= 67108864


def _outlier(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var metric = _metric(call)
    var p = call.real("p", 2.0)
    var x = s.arg(String("X"))
    var rows = s.arg(String(MEMBER_FIT_ROWS))
    var next = 0
    var offset = -1
    if call.name.endswith(".decision_function"):
        offset = s.others[0]
        next = 1
    var found = -1
    if x >= 0:
        found = s.others[next]
        next += 1
    var reach: Int  # (m): each fitted row's distance to its k-th nearest
    var dense: Int  # (m): its density
    if rows < 0:
        rows = s.others[next]
        var k = s.p.dim(s.others[next + 1], 1)
        reach = s.p.line(s.p.narrow(s.others[next + 1], 1, k - 1, 1))
        dense = s.others[next + 2]
    else:
        var m = s.p.dim(rows, 0)
        var k = min(call.whole("n_neighbors", 20), m - 1)
        var all = apart_table(s, rows, rows, metric, p)
        if all < 0:
            return -1
        # (a row is none of its own nearest)
        var others = s.p.add(s.hold(all), s.p.scale(s.p.pattern(m, RULE_EQ), Float32(1e30)))
        var nearest = s.hold(s.p.narrow(s.places(others, False), 1, 0, k))
        var far = s.picked(all, nearest)
        reach = s.p.line(s.p.narrow(far, 1, k - 1, 1))
        dense = _density(s, far, nearest, reach)
        if x < 0:
            var made = _factor(s, dense, dense, nearest)
            stated_checked(s, made, s.answer)
            return made
    var n = s.p.dim(x, 0)
    var k = s.p.dim(found, 1)
    var asked = s.p.line(_spread(s.p, s.p.reshape(_counting(s.p, n), [n, 1]), [n, k]))
    var far = apart_rows(s, rows_at(s, x, asked), rows_at(s, rows, s.p.line(found)), metric, p)
    if far < 0:
        return -1
    var made = _factor(s, _density(s, s.p.reshape(far, [n, k]), found, reach), dense, found)
    if offset >= 0:
        made = s.p.sub(made, offset)
    stated_checked(s, made, s.answer)
    return made


def _density(mut s: RuleStatement, far: Int, found: Int, reach: Int) raises -> Int:
    """(n): 1 / (the mean of max(far, the found row's reach) + 1e-10)."""
    var n = s.p.dim(found, 0)
    var k = s.p.dim(found, 1)
    var theirs = s.p.reshape(_index(s.p, reach, [s.p.line(found)], [n * k]), [n, k])
    var mean = s.p.line(s.mean(s.most_of(far, theirs), [1]))
    return s.p.reciprocal(s.p.add(mean, s.constant(1e-10)))


def _factor(mut s: RuleStatement, own: Int, dense: Int, found: Int) raises -> Int:
    """(n): minus the mean density of the rows found over the row's own."""
    var n = s.p.dim(found, 0)
    var k = s.p.dim(found, 1)
    var theirs = s.p.reshape(_index(s.p, dense, [s.p.line(found)], [n * k]), [n, k])
    return s.p.scale(s.p.div(s.p.line(s.mean(theirs, [1])), own), Float32(-1))


# ================================================================================================ the nearest centroid
def _centroids_reads(call: RuleCall, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
    var x = call.array("X")
    var classes = call.whole("#class_prior_", 0)
    if x < 0 or call.in_shapes[x].ndim != 2 or classes < 2 or call.text("metric", String("euclidean")) != "euclidean":
        return False
    var tensors = member_fit_tensors(call.whole("@fit", 0))
    var d = call.in_shapes[x].d[1]
    names.append(String("class_prior_"))
    dims.append([1, classes])
    if tensors == 0:
        names.append(String("centroids_"))
        dims.append([classes, d])
        names.append(String("within_class_std_dev_"))
        dims.append([1, d])
        return True
    return tensors == 2 and call.real("shrink_threshold", 0.0) == 0.0  # (a shrunken centre has corners of its own)


def _centroids(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("X"))
    var rows = s.arg(String(MEMBER_FIT_ROWS))
    var classes = s.p.dim(s.others[0], 1)
    var n = s.p.dim(x, 0)
    var d = s.p.dim(x, 1)
    var centres: Int
    var spread: Int
    if rows < 0:
        centres = s.others[1]
        spread = s.others[2]
    else:
        var m = s.p.dim(rows, 0)
        var labels = s.p.values(s.arg(String(MEMBER_FIT_TARGET)), call.in_ids[call.array(MEMBER_FIT_TARGET)])
        var codes = s.p.reshape(row_places(s, _row(s, labels)), [m, 1])
        var is_in = s.hold(s.p.compare(RULE_EQ, codes, _row(s, _counting(s.p, classes))))  # (m, classes)
        centres = s.p.div(s.p.matmul(s.p.transpose(is_in), rows), s.p.transpose(s.p.sum(is_in, [0])))
        var apart = s.p.sub(rows, s.p.matmul(is_in, centres))
        spread = s.p.sqrt(s.p.scale(s.p.sum(s.p.mul(apart, apart), [0]), Float32(1.0 / Float64(m - classes))))
    # (a column without a deviation is not divided)
    var by = s.formula(String("where(gt(s,0),1/where(gt(s,0),s,1),1)"), [String("s")], [spread])
    var q = s.p.mul(x, by)
    var c = s.p.mul(centres, by)
    var steps = s.p.sub(s.p.reshape(q, [n, 1, d]), s.p.reshape(c, [1, classes, d]))
    var squares = s.p.reshape(s.p.sum(s.p.mul(steps, steps), [2]), [n, classes])
    var scores = s.p.sub(s.p.scale(s.log(s.others[0]), Float32(2)), squares)
    var made: Int
    if call.name.endswith(".decision_function"):
        made = scores
        if call.out_shape.count() == n:
            made = s.p.sub(s.p.narrow(scores, 1, 1, 1), s.p.narrow(scores, 1, 0, 1))
    else:
        # the softmax, by the greatest score
        var less = s.p.sub(scores, s.hold(s.p.largest(scores, [1])))
        var powers = s.exp(less)
        var total = s.p.sum(powers, [1])
        made = s.p.div(powers, total) if call.name.endswith(".predict_proba") else s.p.sub(less, s.log(total))
    if s.p.shapes[made].count() != call.out_shape.count():
        return -1
    stated_checked(s, made, s.answer)
    return made
