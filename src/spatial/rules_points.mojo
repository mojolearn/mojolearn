# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SETS OF POINTS AND HYPERRECTANGLES AS THEIR OWN FORMULAS (lane w1106, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4;
beside spatial's functions since lane w1110d, answered by spatial/rule_rows_spatial.mojo): one statement each (autograd/
function_rule_state.mojo), after SciPy's definitions.

  spatial.procrustes                 both centred and of unit size; R the polar factor and s the singular values' sum of A' B
  spatial.distance.directed_hausdorff   the greatest of the least distances
  spatial.rectangle, rectangle_*     the upper bounds are the greater of the two numbers given along each axis, the lower ones the
                                     lesser; a volume is the product of the sides; a distance is the norm of the gaps, 0 inside,
                                     or of the widest reach
  spatial.distance.hamming, jaccard, dice, rogerstanimoto, russellrao, sokalsneath, yule   in the weights w: ratios of the sums of w
                                     over the elements where u and v differ, are both true, .. (lane w1248). In u and v they count

TIES AND KINKS. The greatest and least of a slice share a gradient equally among equals; a distance of 0 and a norm at 0 have slope 0.

CARE: once per node, output and set of shapes; the loop is over a rectangle's axes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_rows import _centred, _distances, _is_table
from autograd.function_rule_state import RuleStatement
from autograd.function_rules_expr import rule_row

comptime POINTS_FIRST = 21103

comptime POINT_NAMES: StaticString = """
spatial.procrustes,spatial.distance.directed_hausdorff
spatial.rectangle,spatial.rectangle_volume,spatial.rectangle_split,spatial.rectangle_min_distance_point,spatial.rectangle_max_distance_point,spatial.rectangle_min_distance_rectangle,spatial.rectangle_max_distance_rectangle
spatial.distance.hamming,spatial.distance.jaccard,spatial.distance.dice,spatial.distance.rogerstanimoto,spatial.distance.russellrao,spatial.distance.sokalsneath,spatial.distance.yule
"""

comptime _MOST_PAIRS = 67108864
comptime _MOST_AXES = 64


def points_find(name: String) raises -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    var row = String("")
    return POINTS_FIRST if rule_row(POINT_NAMES, name, row) >= 0 else -1


def points_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if points_find(name) < 0:
        return String("")
    if name.startswith("spatial.rectangle"):
        return String(". Its rule serves the bounds, the split, the points and the other rectangle, for at most 64 axes")
    if points_weighs(name):
        return String(". Its rule serves w. It counts the elements that differ, so in u and v it is constant but for jumps")
    return String(". Its rule serves dense real matrices")


def points_weighs(name: String) -> Bool:
    """Whether `name` is a distance that counts, whose derivative is in its weights alone."""
    return (name == "spatial.distance.hamming" or name == "spatial.distance.jaccard" or name == "spatial.distance.dice"
            or name == "spatial.distance.rogerstanimoto" or name == "spatial.distance.russellrao"
            or name == "spatial.distance.sokalsneath" or name == "spatial.distance.yule")


def points_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    if call.complex:
        return -1
    if points_weighs(call.name):
        return _counted(call, s)
    if call.name == "spatial.procrustes":
        return _procrustes(call, s)
    if call.name == "spatial.distance.directed_hausdorff":
        return _hausdorff(call, s)
    return _rectangle(call, s)


# ================================================================================================ distances that count
def _weight_where(mut s: RuleStatement, w: Int, u: Int, v: Int, text: String) raises -> Int:
    """The sum of w over the elements where the expression `text` of u and v is 1."""
    return s.total(s.formula(String("w*(") + text + ")", [String("w"), String("u"), String("v")], [w, u, v]))


def _counted(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The distance of the still vectors u and v as a ratio of sums of w (neighbors/impl/distance/detail/distance_cells.mojo)."""
    var u = s.arg(String("u"))
    var v = s.arg(String("v"))
    var w = s.arg(String("w"))
    if u < 0 or v < 0 or w < 0 or call.output != 0:
        return -1
    u = s.hold(s.p.line(u))
    v = s.hold(s.p.line(v))
    w = s.p.line(w)
    var n = s.p.dim(w, 0)
    if s.p.dim(u, 0) != n or s.p.dim(v, 0) != n:
        return -1
    if call.name.endswith(".hamming"):
        return s.p.div(_weight_where(s, w, u, v, String("1-eq(u,v)")), s.total(w))
    if call.name.endswith(".jaccard"):
        # (the elements that are 0 in one alone, over those that are not 0 in both)
        var apart = _weight_where(s, w, u, v, String("eq(u,0)+eq(v,0)-2*eq(u,0)*eq(v,0)"))
        return s.p.div(apart, _weight_where(s, w, u, v, String("1-eq(u,0)*eq(v,0)")))
    # both true, both false, true in one alone
    var both = _weight_where(s, w, u, v, String("(1-eq(u,0))*(1-eq(v,0))"))
    var none = _weight_where(s, w, u, v, String("eq(u,0)*eq(v,0)"))
    var first = _weight_where(s, w, u, v, String("(1-eq(u,0))*eq(v,0)"))
    var second = _weight_where(s, w, u, v, String("eq(u,0)*(1-eq(v,0))"))
    var all = s.total(w)
    var names: List[String] = [String("t"), String("f"), String("a"), String("b"), String("n")]
    var text: String
    if call.name.endswith(".dice"):
        text = String("(a+b)/(2*t+a+b)")
    elif call.name.endswith(".rogerstanimoto"):
        text = String("2*(a+b)/(t+f+2*(a+b))")
    elif call.name.endswith(".russellrao"):
        text = String("(n-t)/n")
    elif call.name.endswith(".sokalsneath"):
        text = String("2*(a+b)/(t+2*(a+b))")
    else:
        text = String("2*a*b/(t*f+a*b)")
    return s.formula(text, names, [both, none, first, second, all])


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


# ================================================================================================ hyperrectangles
def _rectangle(call: RuleCall, mut s: RuleStatement) raises -> Int:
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
