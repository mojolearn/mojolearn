# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE HEIGHTS OF A HIERARCHY'S MERGES AS FORMULAS (lane w1106, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4; beside the
functions since lane w1110d, answered by hierarchy/rule_rows_hierarchy.mojo): cluster.hierarchy.single, complete, average, weighted,
centroid, median, ward, and linkage of these methods.

Which clusters merge is constant between the distances at which the order of two merges changes; with the merges the answer names
held, a height is a formula of the distances D given.
  single, complete      each height is ONE of the distances given (the least or greatest of those between two clusters), bit for bit.
                        Two equal distances are refused: which of them merges is a choice
The others by Lance and Williams' recursion, solved. u and v are the weights of the two clusters over the observations, each summing
to 1: the mean of the clusters' own, by their sizes (average, centroid, ward) or half and half (weighted, median).
  average, weighted     h = u D v'
  centroid, median      h^2 = u E v' - u E u' / 2 - v E v' / 2, E the squares of D: the squared distance of the two middles
  ward                  h^2 = 2 a b / (a + b) times that, a and b the sizes
A height of 0 under a root has an infinite slope, and is refused by the guard. At most 256 observations for these: the weights of a
merge need those of the merges before it, a step each.

CARE: once per node, output and set of shapes; the loop is over the merges. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_NE
from autograd.function_rule_state import RuleStatement
from autograd.function_rule_steps import _index
from autograd.function_rules_expr import rule_row

comptime HEIGHTS_FIRST = 21104

comptime HEIGHT_NAMES: StaticString = """
cluster.hierarchy.single,cluster.hierarchy.complete,cluster.hierarchy.linkage,cluster.hierarchy.average,cluster.hierarchy.weighted,cluster.hierarchy.centroid,cluster.hierarchy.median,cluster.hierarchy.ward
"""

comptime _MOST_PAIRS = 67108864
comptime _MOST_OBSERVATIONS = 256


def heights_find(name: String) raises -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    var row = String("")
    return HEIGHTS_FIRST if rule_row(HEIGHT_NAMES, name, row) >= 0 else -1


def heights_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if heights_find(name) < 0:
        return String("")
    return String(". Its rule serves the condensed distances of a linkage with the merges held: single and complete where the "
                  + "distances are all different, the other methods for at most 256 observations")


def heights_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The linkage table's formula, -1 where these arguments have none here. The heights of a single or complete linkage are each one
    of the distances, so the answer itself says which."""
    if call.complex:
        return -1
    var y = s.arg(String("y"))
    if y < 0 or s.p.rank(y) != 1 or call.output != 0 or call.out_shape.ndim != 2 or call.truth("optimal_ordering", False):
        return -1
    var method = String(call.name[byte=call.name.rfind(".") + 1:])
    if method == "linkage":
        method = call.text("method", String("single"))
    if method != "single" and method != "complete":
        return _merged(call, s, y, method)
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


def _merged(call: RuleCall, mut s: RuleStatement, y: Int, method: String) raises -> Int:
    """The linkage table (n - 1, 4) of the condensed distances y, whose third column moves."""
    var merges = call.out_shape.d[0]
    var n = merges + 1
    if n > _MOST_OBSERVATIONS or s.p.dim(y, 0) != n * merges // 2:
        return -1
    var root = method == "centroid" or method == "median" or method == "ward"
    if not root and method != "average" and method != "weighted":
        return -1
    var halves = method == "weighted" or method == "median"
    var table = s.hold(s.p.reshape(s.answer, [merges, 4]))
    # the square matrix: the distance of i < j stands at n i - i (i + 1) / 2 + j - i - 1
    var places = s.formula(String("I=(r+c-abs(r-c))/2-1; J=(r+c+abs(r-c))/2-1; where(eq(r,c),0,n*I-I*(I+1)/2+J-I-1)"),
                           [String("r"), String("c"), String("n")],
                           [s.p._places(n, 0), s.p._places(n, 1), s.constant(Float64(n))])
    var square = s.p.mul(_index(s.p, y, [places], [n, n]), s.p.pattern(n, RULE_NE))
    if root:
        square = s.p.mul(square, square)
    # by cluster: its weights over the observations, and its size
    var weights = s.p.pattern(n, RULE_EQ)
    var sizes = s.p.full([n, 1], Float32(1))
    var firsts = List[Int]()
    var seconds = List[Int]()
    var shares = List[Int]()  # ward: 2 a b / (a + b)
    for i in range(merges):  # driver-loop: over the merges, each of which reads the clusters of the ones before it
        var line = s.p.narrow(table, 0, i, 1)
        var a = s.p.reshape(s.p.narrow(line, 1, 0, 1), [1])
        var b = s.p.reshape(s.p.narrow(line, 1, 1, 1), [1])
        var u = _index(s.p, weights, [a], [1])  # (1, n)
        var v = _index(s.p, weights, [b], [1])
        var na = _index(s.p, sizes, [a], [1])  # (1, 1)
        var nb = _index(s.p, sizes, [b], [1])
        firsts.append(u)
        seconds.append(v)
        var whole = s.p.add(na, nb)
        shares.append(s.p.scale(s.p.div(s.p.mul(na, nb), whole), Float32(2)))
        var both: Int
        if halves:
            both = s.p.scale(s.p.add(u, v), Float32(0.5))
        else:
            both = s.p.div(s.p.add(s.p.mul(u, na), s.p.mul(v, nb)), whole)
        if i + 1 < merges:
            weights = s.p.join([weights, both], 0)
            sizes = s.p.join([sizes, whole], 0)
    var u = s.p.join(firsts, 0)  # (merges, n)
    var v = s.p.join(seconds, 0)
    var heights = _between(s, u, square, v)
    if root:
        var inside = s.p.add(_between(s, u, square, u), _between(s, v, square, v))
        heights = s.p.sub(heights, s.p.scale(inside, Float32(0.5)))
        if method == "ward":
            heights = s.p.mul(heights, s.p.join(shares, 0))
        heights = s.p.sqrt(heights)
    return s.p.pad(heights, 1, 2, 1)  # (the merged clusters and their sizes are whole numbers: constant)


def _between(mut s: RuleStatement, u: Int, square: Int, v: Int) raises -> Int:
    """u_i M v_i' of each row i, (rows, 1)."""
    return s.p.sum(s.p.mul(s.p.matmul(u, square), v), [1])
