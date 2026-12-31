# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE RULES OF THE PICTURES' COORDINATES, each its function's own formula (autograd/function_rule_state.mojo HOW A FAMILY
USES IT; autograd/rule_door.mojo THE RULE INTERFACE). Which points an edge, a side or a ridge joins stands between two arrangements of
the points, so a segment moves with the coordinates it is made of:

  segments (a triangulation, a hull)   the ends are points given: each reads its point
  bounds                               the least and the greatest of a column, less and more a tenth of their difference; points equal
                                       to one share its gradient
  finite_segments (a diagram)          the ends are vertices given; the points do not enter
  infinite_segments                    v and v + s r n: n = (-t_y, t_x) / |t|, t = q - p; r = long^2 / short of the points' box;
                                       s = +-1, the side of the points' mean on which the ridge's middle lies, which stands
  the grid of a decision boundary      point k of a side of m is (1 - w) (low - eps) + w (high + eps), w = k / (m - 1)

A diagram's vertices are the circumcentres of three points each: that derivative is spatial.Voronoi's, where they are made.

REFUSED in words: an open ridge whose middle lies level with the points' mean, where its direction jumps (SciPy draws no line
there); a hull's or a diagram's indices given as a plain list; more than 16,777,216 points or segments.

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ
from autograd.function_rule_state import RuleStatement, STATED_WHOLE, stated_checked_by_size
from autograd.function_rule_steps import _counting, _index, _spread
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of

#: the rules' numbers: 22410 to 22413, this family's alone
comptime PLOTS_FIRST = 22410
comptime _DELAUNAY = PLOTS_FIRST
comptime _HULL = PLOTS_FIRST + 1
comptime _VORONOI = PLOTS_FIRST + 2
comptime _GRID = PLOTS_FIRST + 3

#: the whole numbers a float32 holds, one after another
comptime _MOST = 16777216
#: the outputs of voronoi_plot_2d by their numbers
comptime _FINITE = 0
comptime _INFINITE = 1
comptime _LIMITS = 2


def _box(mut s: RuleStatement, points: Int) raises -> Tuple[Int, Int]:
    """The least and the greatest of the two columns, (1, 2) each."""
    var turned = s.p.scale(points, Float32(-1))
    var least = s.p.scale(s.p.largest(turned, [0]), Float32(-1))
    var greatest = s.p.largest(points, [0])
    return (least, greatest)


def _bounds(mut s: RuleStatement, points: Int) raises -> Int:
    """The picture's limits, a row (least, greatest) an axis."""
    var box = _box(s, points)
    var margin = s.p.scale(s.p.sub(box[1], box[0]), Float32(0.1))
    var sides: List[Int] = [s.p.sub(box[0], margin), s.p.add(box[1], margin)]
    return s.p.transpose(s.p.join(sides, 0))


def _ends(mut s: RuleStatement, points: Int, pairs: Int, count: Int) raises -> Int:
    """The points the pairs (count, 2) name, (count, 2, 2)."""
    return _index(s.p, points, [pairs], [count, 2])


def _column(mut s: RuleStatement, a: Int, k: Int) raises -> Int:
    """Column k of a (rows, 2), (rows, 1)."""
    return s.p.narrow(a, 1, k, 1)


def _open_ridges(call: RuleCall, mut s: RuleStatement, points: Int, start: Int, ridge: Int, count: Int) raises -> Int:
    """The segments that go on to infinity, (count, 2, 2): `start` the vertex of each, `ridge` its ridge."""
    var ridge_points = s.arg(String("ridge_points"))
    if ridge_points < 0:
        return -1
    var ends = _index(s.p, ridge_points, [ridge], [count])
    var first = s.p.line(_column(s, ends, 0))
    var second = s.p.line(_column(s, ends, 1))
    var p = _index(s.p, points, [first], [count])
    var q = _index(s.p, points, [second], [count])
    var t = s.p.sub(q, p)
    var size = s.p.sqrt(s.p.sum(s.p.mul(t, t), [1]))
    var turned: List[Int] = [s.p.scale(_column(s, t, 1), Float32(-1)), _column(s, t, 0)]
    var n = s.p.div(s.p.join(turned, 1), size)
    var middle = s.p.scale(s.p.add(p, q), Float32(0.5))
    var off = s.p.sub(middle, s.mean(points, [0]))
    var side = s.p.sum(s.p.mul(off, n), [1])
    s.refuse(s.p.compare(RULE_EQ, side, s.p.number(side, Float32(0))),
             String("an open ridge's middle lies level with the points' mean, where its direction jumps"))
    var sign = s.p.sign(side)
    if call.truth("furthest_site", False):
        sign = s.p.scale(sign, Float32(-1))
    var box = _box(s, points)
    var spans = s.p.sub(box[1], box[0])
    var wide = _column(s, spans, 0)
    var tall = _column(s, spans, 1)
    var long = s.most_of(wide, tall)
    var reach = s.p.div(s.p.mul(long, long), s.least_of(wide, tall))
    var far = s.p.add(start, s.p.mul(s.p.mul(sign, reach), n))
    var parts: List[Int] = [s.p.reshape(start, [count, 1, 2]), s.p.reshape(far, [count, 1, 2])]
    var made = s.p.join(parts, 1)
    var known = s.answer
    stated_checked_by_size(s, made, known)  # (a middle so near the mean's level that float32 takes the other side)
    return made


def _diagram(call: RuleCall, mut s: RuleStatement, points: Int) raises -> Int:
    var vertices = s.arg(String("vertices"))
    var pairs = s.arg(String("ridge_vertices"))
    var starts = s.arg(String("ridge_indptr"))
    if vertices < 0 or pairs < 0 or starts < 0 or len(s.others) != 1:
        return -1
    var count = call.out_shape.d[0]
    var ridge = s.others[0]
    var at = _index(s.p, starts, [ridge], [count])
    var next = s.p.add(at, s.p.number(at, Float32(1)))
    var v = _index(s.p, pairs, [at], [count])
    var w = _index(s.p, pairs, [next], [count])
    if call.output == _INFINITE:
        var there = s.most_of(v, w)  # (the one that is not -1)
        var start = _index(s.p, vertices, [there], [count])
        return _open_ridges(call, s, points, start, ridge, count)
    var parts: List[Int] = [s.p.reshape(_index(s.p, vertices, [v], [count]), [count, 1, 2]),
                            s.p.reshape(_index(s.p, vertices, [w], [count]), [count, 1, 2])]
    return s.p.join(parts, 1)


def _grid(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("X"))
    var m = call.whole("grid_resolution", 100)
    if x < 0 or m < 2 or m * m > _MOST or call.output > 2:
        return -1
    var eps = Float32(call.real("eps", 1.0))
    var box = _box(s, x)
    var low = s.p.sub(box[0], s.p.number(box[0], eps))
    var high = s.p.add(box[1], s.p.number(box[1], eps))
    var w = s.p.reshape(s.p.scale(_counting(s.p, m), Float32(1.0 / Float64(m - 1))), [m, 1])
    var rest = s.p.sub(s.p.number(w, Float32(1)), w)
    var sides = s.p.add(s.p.mul(rest, low), s.p.mul(w, high))  # (m, 2)
    var across = _spread(s.p, s.p.reshape(_column(s, sides, 0), [1, m]), [m, m])
    if call.output == 0:
        return across
    var down = _spread(s.p, _column(s, sides, 1), [m, m])
    if call.output == 1:
        return down
    var columns: List[Int] = [s.p.reshape(across, [m * m, 1]), s.p.reshape(down, [m * m, 1])]
    return s.p.join(columns, 1)


struct PlotsRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if name == "spatial.delaunay_plot_2d":
            return _DELAUNAY
        if name == "spatial.convex_hull_plot_2d":
            return _HULL
        if name == "spatial.voronoi_plot_2d":
            return _VORONOI
        return _GRID if name == "inspection.decision_boundary_grid" else -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule >= PLOTS_FIRST and rule <= _GRID

    @staticmethod
    def words(name: String) raises -> String:
        if name.startswith("spatial.") and name.endswith("_plot_2d"):
            return String(". Its rule serves the segments and the bounds with respect to points and vertices, the indices given as "
                          + "tensors of whole numbers")
        return String("")

    @staticmethod
    def constants(call: RuleCall) raises -> List[String]:
        """The points where the answer is a diagram's finite segments, the vertices where it is its bounds."""
        if call.name != "spatial.voronoi_plot_2d" or call.output == _INFINITE:
            return List[String]()
        return [String("points") if call.output == _FINITE else String("vertices")]

    @staticmethod
    def stated(rule: Int) -> Bool:
        return True

    @staticmethod
    def outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
        """The edges a triangulation's segments are; the ridges a diagram's are (its outputs 3 and 4)."""
        if rule == _DELAUNAY and call.output == 0:
            outputs = [STATED_WHOLE + 1]
            dims = [[call.out_shape.d[0], 2]]
        elif rule == _VORONOI and call.output < _LIMITS:
            outputs = [STATED_WHOLE + 3 + call.output]
            dims = [[call.out_shape.d[0]]]

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        if call.complex or call.out_shape.count() < 1:
            return -1
        if rule == _GRID:
            return _grid(call, s)
        var points = s.arg(String("points"))
        if points < 0 or s.p.rank(points) != 2 or s.p.dim(points, 0) > _MOST or call.out_shape.d[0] > _MOST:
            return -1
        if call.output == (1 if rule == _HULL else 2):
            return _bounds(s, points)
        if rule == _VORONOI and call.output < _LIMITS:
            return _diagram(call, s, points)
        if call.output != 0:
            return -1  # (numbers of points and of ridges)
        if rule == _HULL:
            var sides = s.arg(String("simplices"))
            return -1 if sides < 0 else _ends(s, points, sides, call.out_shape.d[0])
        var edges = s.others[0]
        return _ends(s, points, edges, call.out_shape.d[0])


def rule_rows_plots(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the pictures' rules to one question of the rule door."""
    return rule_rows_of[PlotsRules](operation, ask, made)
