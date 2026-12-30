# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SCORES OF CLUSTERINGS AND OF RANKINGS AS THEIR OWN FORMULAS (lane w1106, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part
(d), T4; beside the metrics' functions since lane w1110d, answered by metricsfn/rule_rows_metrics.mojo): one statement each
(autograd/function_rule_state.mojo), after scikit-learn's definitions.

  metrics.calinski_harabasz_score    (B (n - k)) / (W (k - 1)), B and W the squares between and within
  metrics.davies_bouldin_score       the mean over clusters of the greatest (s_i + s_j) / |m_i - m_j|
  metrics.silhouette_samples, silhouette_score   (b - a) / max(a, b) of Euclidean distances
  metrics.dcg_score, ndcg_score      in the relevances: each item's discount is that of its rank, a tied group's mean discount

THE CLASSES ARE PAIRS: E_ij = 1 where rows i and j have one label, c_i the size of row i's cluster, E X / c the clusters' means; a sum
over the clusters is the rows' sum over c (autograd/function_rule_rows.mojo `_pairs`).

TIES AND KINKS. The greatest and least of a slice share a gradient equally among equals; a distance of 0 has slope 0 (torch.cdist's).
REFUSED in words: labels as a tensor that requires a gradient (they are names), a sampled silhouette, metrics but Euclid's, the
scores a ranking is made of (piecewise constant).

CARE: once per node, output and set of shapes; no loop over rows. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GT, RULE_LE, RULE_LT
from autograd.function_rule_rows import MOST_ROWS, _distances, _is_table, _pairs
from autograd.function_rule_state import RuleStatement
from autograd.function_rules_expr import rule_row

comptime SCORES_FIRST = 21101

comptime SCORE_NAMES: StaticString = """
metrics.calinski_harabasz_score,metrics.davies_bouldin_score,metrics.silhouette_samples,metrics.silhouette_score
metrics.dcg_score,metrics.ndcg_score
"""

comptime _MOST_VALUES = 67108864


def scores_find(name: String) raises -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    var row = String("")
    return SCORES_FIRST if rule_row(SCORE_NAMES, name, row) >= 0 else -1


def scores_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if scores_find(name) < 0:
        return String("")
    if name.endswith("cg_score"):
        return String(". Its rule serves the relevances y_true; the score is constant in y_score between two orders of it")
    return String(". Its rule serves X, of at most 4096 rows, by Euclidean distances and without a sample; the labels are names")


def scores_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    if call.complex or call.output != 0:
        return -1
    return _gain(call, s) if call.name.endswith("cg_score") else _clusters(call, s)


# ================================================================================================ clusterings
def _clusters(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("X"))
    var labels = s.arg(String("labels"))
    if not _is_table(s, x) or labels < 0 or s.wants(String("labels")):
        return -1
    var n = s.p.dim(x, 0)
    if n > MOST_ROWS or s.p.shapes[labels].count() != n:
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


# ================================================================================================ rankings
def _discounts(mut s: RuleStatement, scores: Int, places: Int, log_base: Float64, ties_shared: Bool) raises -> Int:
    """(n, c): the discount log(b) / log(1 + rank) of each item of the rows `scores` (n, c), 0 past the rank `places`; a tied group
    has the mean of the ranks it fills, or, not `ties_shared`, its later items come first."""
    var n = s.p.dim(scores, 0)
    var c = s.p.dim(scores, 1)
    var others = s.p.reshape(scores, [n, 1, c])
    var own = s.p.reshape(scores, [n, c, 1])
    var above = s.p.compare(RULE_GT, others, own)
    var equal = s.p.compare(RULE_EQ, others, own)
    var size: Int
    if ties_shared:
        size = s.p.sum(equal, [2])  # (n, c, 1): how many share the place
    else:
        above = s.p.add(above, s.p.mul(equal, s.p.pattern(c, RULE_LT)))
        size = s.p.full([1, 1, 1], Float32(1))
    var before = s.p.sum(above, [2])  # how many stand before the group
    var ranks = s.p.reshape(s.p.narrow(s.p._places(c, 1), 0, 0, 1), [1, 1, c])  # 1, 2, .., c
    var each = s.formula(String("where(le(r,k),log(b)/log(r+1),0)"), [String("r"), String("k"), String("b")],
                         [ranks, s.constant(Float64(places)), s.constant(log_base)])
    var filled = s.p.mul(s.p.compare(RULE_GT, ranks, before), s.p.compare(RULE_LE, ranks, s.p.add(before, size)))
    var mean = s.p.div(s.p.sum(s.p.mul(filled, each), [2]), size)
    return s.hold(s.p.reshape(mean, [n, c]))


def _gain(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var y = s.arg(String("y_true"))
    var scores = s.arg(String("y_score"))
    if y < 0 or scores < 0 or s.p.rank(y) != 2 or s.p.rank(scores) != 2 or s.wants(String("y_score")):
        return -1
    var n = s.p.dim(y, 0)
    var c = s.p.dim(y, 1)
    if s.p.dim(scores, 0) != n or s.p.dim(scores, 1) != c or n * c * c > _MOST_VALUES:
        return -1
    var places = call.whole("k", 0)
    if places <= 0 or places > c:
        places = c
    var shared = not call.truth("ignore_ties", False)
    var base = call.real("log_base", 2.0) if call.name == "metrics.dcg_score" else 2.0
    var each = s.p.sum(s.p.mul(y, _discounts(s, scores, places, base, shared)), [1])
    if call.name == "metrics.ndcg_score":
        var best = s.p.sum(s.p.mul(y, _discounts(s, s.hold(y), places, 2.0, True)), [1])
        each = s.formula(String("where(eq(b,0),0,g/where(eq(b,0),1,b))"), [String("g"), String("b")], [each, best])
    var weights = s.arg(String("sample_weight"))
    if weights < 0:
        return s.mean(each, [0])
    weights = s.p.reshape(weights, [n, 1])
    return s.p.div(s.p.sum(s.p.mul(each, weights), [0]), s.p.sum(weights, [0]))
