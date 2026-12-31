# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""HOW FAR TWO ROWS ARE FROM ONE ANOTHER, AS A STEP OF A STATEMENT (lane w1249, 2026-12-31): the distances an estimator or a function of
nearest rows measures by, row a_e from row b_e, by the metric's name. Which rows are paired is the search's choice and constant; how far
they are is a formula of the two. Read by the rules of the neighbours' classes (neighbors/rules_neighbors.mojo), of the graphs of
neighbours (decomposition/rules_neighbours.mojo) and of the clusterings by density (hdbscan/rules_density_fits.mojo).

  euclidean, l2, minkowski of p = 2      sqrt sum d^2, d = a - b
  sqeuclidean                            sum d^2
  manhattan, cityblock, l1, taxicab      sum |d|
  chebyshev, linf                        max |d|
  minkowski, lp                          (sum |d|^p)^(1/p)
  cosine, correlation                    1 - a b' / (|a| |b|), of the rows, or of the rows less their means
  canberra, braycurtis                   sum |d| / (|a| + |b|), 0 where both are 0; sum |d| / sum |a + b|

These are of rows with rows (`apart_rows`). Of every row with every row (`apart_table`) the distances are a call of
spatial.distance.cdist, whose rule gives the same slopes but at a greatest difference two columns share (each takes the whole of it).

Two equal rows: the distance 0 has the slope 0 (torch.cdist's), and so has |d| at 0. A greatest difference two columns share is shared
between them.

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_state import RuleStatement
from autograd.function_rule_steps import _index
from core.member_schema_types import SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_TEXT, SchemaValue


def apart_serves(metric: String) -> Bool:
    """Whether a formula of the metric of that name is here."""
    var known: List[String] = [
        String("euclidean"), String("l2"), String("minkowski"), String("lp"), String("sqeuclidean"), String("manhattan"),
        String("cityblock"), String("l1"), String("taxicab"), String("chebyshev"), String("linf"), String("cosine"),
        String("correlation"), String("canberra"), String("braycurtis"),
    ]
    return metric in known


def _root(mut s: RuleStatement, q: Int) raises -> Int:
    return s.formula(String("where(gt(q,0),sqrt(where(gt(q,0),q,1)),0)"), [String("q")], [q])


def apart_rows(mut s: RuleStatement, a: Int, b: Int, metric: String, p: Float64) raises -> Int:
    """(e): the distance of row e of a (e, d) from row e of b (e, d); -1 for a metric without a formula here."""
    if not apart_serves(metric):
        return -1
    if metric == "cosine" or metric == "correlation":
        var x = a
        var y = b
        if metric == "correlation":
            x = s.p.sub(a, s.mean(a, [1]))
            y = s.p.sub(b, s.mean(b, [1]))
        var lengths = s.p.mul(s.p.sum(s.p.mul(x, x), [1]), s.p.sum(s.p.mul(y, y), [1]))
        var share = s.p.div(s.p.sum(s.p.mul(x, y), [1]), s.p.sqrt(lengths))
        return s.p.line(s.p.sub(s.p.full([1, 1], Float32(1)), share))
    var apart = s.p.sub(a, b)
    if metric == "canberra":
        var each = s.formula(String("T=abs(a)+abs(b); where(gt(T,0),abs(a-b)/where(gt(T,0),T,1),0)"), [String("a"), String("b")], [a, b])
        return s.p.line(s.p.sum(each, [1]))
    var size = s.p.abs(apart)
    if metric == "braycurtis":
        return s.p.line(s.p.div(s.p.sum(size, [1]), s.p.sum(s.p.abs(s.p.add(a, b)), [1])))
    if metric == "chebyshev" or metric == "linf":
        return s.p.line(s.p.largest(size, [1]))
    var named = metric == "minkowski" or metric == "lp"
    if metric == "manhattan" or metric == "cityblock" or metric == "l1" or metric == "taxicab" or (named and p == 1.0):
        return s.p.line(s.p.sum(size, [1]))
    if named and p != 2.0:
        var total = s.p.sum(s.p.power(size, Float32(p)), [1])
        var there = s.hold(s.formula(String("gt(t,0)"), [String("t")], [total]))
        var held = s.p.pick(there, total, s.p.full([1, 1], Float32(1)))
        return s.p.line(s.p.mul(s.p.power(held, Float32(1.0 / p)), there))
    var squares = s.p.line(s.p.sum(s.p.mul(apart, apart), [1]))
    return squares if metric == "sqeuclidean" else _root(s, squares)


def apart_table(mut s: RuleStatement, a: Int, b: Int, metric: String, p: Float64) raises -> Int:
    """(n, m): the distances of every row of a (n, d) from every row of b (m, d), spatial.distance.cdist's own answer, which moves by
    cdist's own rule (spatial/rules_distances.mojo, asked through the rule door): it holds one number a pair, and its corners and what
    it refuses are that rule's. -1 for a metric without a formula here."""
    if not apart_serves(metric):
        return -1
    var word = metric.copy()
    var named = metric == "minkowski" or metric == "lp"
    if metric == "l2" or (named and p == 2.0):
        word = String("euclidean")
    elif metric == "manhattan" or metric == "l1" or metric == "taxicab" or (named and p == 1.0):
        word = String("cityblock")
    elif metric == "linf":
        word = String("chebyshev")
    elif named:
        word = String("minkowski")
    var names: List[String] = [String("metric")]
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, word.copy()))
    if word == "minkowski":
        names.append(String("p"))
        values.append(SchemaValue(SCHEMA_VALUE_FLOAT, p, String("")))
    return s.call_with(String("spatial.distance.cdist"), [String("XA"), String("XB")], [a, b], names, values,
                       [s.p.dim(a, 0), s.p.dim(b, 0)])


def rows_at(mut s: RuleStatement, table: Int, at: Int) raises -> Int:
    """(e, ..): the rows of `table` whose numbers the line `at` holds."""
    return _index(s.p, table, [at], [s.p.shapes[at].count()])
