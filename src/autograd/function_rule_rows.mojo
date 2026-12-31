# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""STEPS OF A STATEMENT OVER A TABLE OF ROWS (lane w1106, 2026-12-29; a module of its own since lane w1110d; AGENTS.md "Where a
body lives"): a table less its columns' means, the distances of two tables' rows, the rows of one label as pairs; a value as one
row or one column, the k-th smallest of a row, running sums. Read by the rules of the scores of columns (x_prep/rules_columns.mojo),
of the clusterings (metricsfn/rules_scores.mojo), of the covariances (covariance/rules_covariance.mojo), of the points
(spatial/rules_points.mojo), of the conformal intervals (conformal/rules_intervals.mojo) and of the others that write these steps,
each its own family's.

A pair table holds (n, n) numbers, for at most MOST_ROWS rows.

CARE: each runs when a rule is bound, once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RULE_EQ, RULE_NE
from autograd.function_rule_state import RuleStatement
from autograd.function_rule_steps import _add_at, _counting, _spread

comptime MOST_ROWS = 4096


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


def _apart_squared(mut s: RuleStatement, x: Int) raises -> Int:
    """(n, n): the squared distances between the rows of x (n, d)."""
    var n = s.p.dim(x, 0)
    var d = s.p.dim(x, 1)
    var steps = s.p.sub(s.p.reshape(x, [n, 1, d]), s.p.reshape(x, [1, n, d]))
    return s.p.reshape(s.p.sum(s.p.mul(steps, steps), [2]), [n, n])


def _pairs(mut s: RuleStatement, labels: Int, n: Int, mut sizes: Int, mut classes: Int) raises -> Int:
    """(n, n): 1 where two rows have one label. `sizes` (n, 1): how many rows have row i's; `classes`, one number: how many
    labels there are (the sum over the rows of 1 / sizes, a whole number)."""
    var column = s.p.reshape(labels, [n, 1])
    var same = s.hold(s.p.compare(RULE_EQ, column, s.p.reshape(labels, [1, n])))
    sizes = s.hold(s.p.sum(same, [1]))
    var shares = s.total(s.p.reciprocal(sizes))
    classes = s.hold(s.formula(String("floor(k+0.5)"), [String("k")], [shares]))
    return same


# ================================================================================================ lines, orders and running sums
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


def _running(mut s: RuleStatement, a: Int, axis: Int, before: Bool) raises -> Int:
    """The sums of a up to each place of `axis`, that place included (`before`: not included)."""
    var shape = s.p.shapes[a]
    return s.p.node(75, [a], [axis, 1 if before else 0, 0], List[Float32](), shape)  # (75: the session's cumsum)


# ================================================================================================ the arguments served
def wants_only(s: RuleStatement, names: List[String]) -> Bool:
    """Whether every array argument a gradient is asked in is one of `names`, those the answer moves with smoothly. A statement
    whose answer is a step function of another (a time that decides who is at risk, a score that decides an order) asks this
    first and has no formula then: the refusal says what the rule serves, and no gradient of zeros is given."""
    for k in range(len(s.array_keys)):  # small-loop(the node's array arguments, once per binding)
        if s.needs[k] and s.array_keys[k] not in names:
            return False
    return True


# ================================================================================================ groups by place (lane w1249)
def row_places(mut s: RuleStatement, rows: Int) raises -> Int:
    """The place of each value of a row of `rows` (r, m) among the row's different values in ascending order, 0 first: a sort and a
    running count, m log m a row, no table of pairs."""
    var r = s.p.dim(rows, 0)
    var m = s.p.dim(rows, 1)
    if m == 1:
        return s.p.full([r, 1], Float32(0))
    var still = s.hold(rows)
    var order = s.places(still, False)
    var up = s.picked(still, order)
    var steps = s.p.compare(RULE_NE, s.p.narrow(up, 1, 1, m - 1), s.p.narrow(up, 1, 0, m - 1))
    var numbers = _running(s, s.p.pad(steps, 1, 1, 0), 1, False)
    return s.hold(row_sums(s, m, order, numbers))


def row_sums(mut s: RuleStatement, bins: Int, places: Int, v: Int) raises -> Int:
    """(r, bins): row by row, the values v (r, m) added at their `places` (r, m)."""
    var r = s.p.dim(places, 0)
    var m = s.p.dim(places, 1)
    var lines = _spread(s.p, s.p.reshape(_counting(s.p, r), [r, 1]), [r, m])
    return _add_at(s.p, [r, bins], [lines, places], [r, m], v)
