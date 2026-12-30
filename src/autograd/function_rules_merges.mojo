# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE HEIGHTS OF A HIERARCHY'S MERGES, AND HYPERRECTANGLES, AS FORMULAS (lane w1106, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md
part (d), T4). Two statements that autograd/function_rules_tables.mojo hands on.

THE HEIGHTS. Which clusters merge is constant between the distances at which the order of two merges changes; with the merges the
answer names held, a height is a formula of the distances D given (Lance and Williams' recursion, solved). u and v are the weights
of the two clusters over the observations, each summing to 1: the mean of the clusters' own, by their sizes (average, centroid, ward)
or half and half (weighted, median).
  average, weighted     h = u D v'
  centroid, median      h^2 = u E v' - u E u' / 2 - v E v' / 2, E the squares of D: the squared distance of the two middles
  ward                  h^2 = 2 a b / (a + b) times that, a and b the sizes
A height of 0 under a root has an infinite slope, and is refused by the guard. At most 256 observations: the weights of a merge need
those of the merges before it, a step each.

HYPERRECTANGLES. The upper bounds are the greater of the two numbers given along each axis, the lower ones the lesser; a volume is the
product of the sides; a distance is the norm of the gaps, 0 inside, or of the widest reach. The norm's slope at 0 is 0.

CARE: once per node, output and set of shapes; the loops are over the merges and a rectangle's axes. State: none. Unsafe memory
operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_NE
from autograd.function_rule_state import RuleStatement
from autograd.function_rule_steps import _index

comptime _MOST_OBSERVATIONS = 256
comptime _MOST_AXES = 64


def merged_heights(call: RuleCall, mut s: RuleStatement, y: Int, method: String) raises -> Int:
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


# ================================================================================================ hyperrectangles
def rectangle_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """scipy.spatial.Rectangle's functions (module note), for the output asked for."""
    var first = s.arg(String("maxes"))
    var second = s.arg(String("mins"))
    if first < 0 or second < 0 or s.p.rank(first) != 1 or s.p.rank(second) != 1:
        return -1
    var m = s.p.dim(first, 0)
    if s.p.dim(second, 0) != m or m > _MOST_AXES:
        return -1
    var high = s.most_of(first, second)
    var low = s.least_of(first, second)
    if call.name == "spatial.rectangle":
        if call.output == 2:
            return s.p.join([s.p.reshape(high, [1, m]), s.p.reshape(low, [1, m])], 0)
        return high if call.output == 0 else low
    if call.name == "spatial.rectangle_volume":
        var sides = s.p.sub(high, low)
        var volume = s.p.narrow(sides, 0, 0, 1)
        for k in range(1, m):  # small-loop(the axes)
            volume = s.p.mul(volume, s.p.narrow(sides, 0, k, 1))
        return volume
    if call.name == "spatial.rectangle_split":
        return _split(call, s, high, low, m)
    if call.output != 0:
        return -1
    var gaps: Int
    if call.name.endswith("_point"):
        var x = s.arg(String("x"))
        if x < 0 or s.p.rank(x) < 1 or s.p.dim(x, -1) != m:
            return -1
        if call.name == "spatial.rectangle_min_distance_point":
            gaps = s.most_of(s.p.sub(low, x), s.p.sub(x, high))
        else:
            gaps = s.most_of(s.p.sub(high, x), s.p.sub(x, low))
    else:
        var other = s.arg(String("other"))
        if other < 0 or s.p.rank(other) != 2 or s.p.dim(other, 0) != 2 or s.p.dim(other, 1) != m:
            return -1
        var one = s.p.reshape(s.p.narrow(other, 0, 0, 1), [m])
        var two = s.p.reshape(s.p.narrow(other, 0, 1, 1), [m])
        var top = s.most_of(one, two)
        var bottom = s.least_of(one, two)
        if call.name == "spatial.rectangle_min_distance_rectangle":
            gaps = s.most_of(s.p.sub(low, top), s.p.sub(bottom, high))
        else:
            gaps = s.most_of(s.p.sub(high, bottom), s.p.sub(top, low))
    return _norm(s, s.most_of(gaps, s.p.number(gaps, Float32(0))), call.real("p", 2.0))


def _norm(mut s: RuleStatement, gaps: Int, p: Float64) raises -> Int:
    """The norm of order p of the last axis of `gaps`, none of them below 0."""
    var axis: List[Int] = [s.p.rank(gaps) - 1]
    if p == 1.0:
        return s.p.sum(gaps, axis)
    if p > 1.0e30:
        return s.p.largest(gaps, axis)
    if p == 2.0:
        var squares = s.p.sum(s.p.mul(gaps, gaps), axis)
        return s.formula(String("where(gt(q,0),sqrt(where(gt(q,0),q,1)),0)"), [String("q")], [squares])
    if p <= 0.0:
        return -1
    var order = s.constant(p)
    var names: List[String] = [String("g"), String("p")]
    var powers = s.formula(String("where(gt(g,0),exp(p*log(where(gt(g,0),g,1))),0)"), names, [gaps, order])
    var total = s.p.sum(powers, axis)
    return s.formula(String("where(gt(g,0),exp(log(where(gt(g,0),g,1))/p),0)"), names, [total, order])


def _split(call: RuleCall, mut s: RuleStatement, high: Int, low: Int, m: Int) raises -> Int:
    var d = call.whole("d", -1)
    if d < 0 or d >= m or call.output > 3:
        return -1
    var at = s.number_or(call, String("split"), 0.0)
    if s.p.shapes[at].count() != 1:
        return -1
    var here = s.p.pad(s.p.full([1], Float32(1)), 0, d, m - 1 - d)
    var rest = s.p.sub(s.p.full([m], Float32(1)), here)
    var cut = s.p.mul(here, s.p.reshape(at, [1]))
    # the part below: the upper bound of axis d is the split; the part above: its lower bound is
    if call.output < 2:
        var top = s.p.add(s.p.mul(high, rest), cut)
        return s.most_of(top, low) if call.output == 0 else s.least_of(top, low)
    var bottom = s.p.add(s.p.mul(low, rest), cut)
    return s.most_of(high, bottom) if call.output == 2 else s.least_of(high, bottom)
