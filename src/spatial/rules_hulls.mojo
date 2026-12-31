# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF HULLS, DIAGRAMS AND NEAREST POINTS (lane w1248, 2026-12-31), each its function's own formula
(autograd/function_rule_state.mojo), answered by spatial/rule_rows_spatial.mojo. WHICH points make a facet, a simplex, a vertex or a
neighbour is whole numbers: it stays as the call found it, and the numbers move with those points.

  ConvexHull            volume: the cones from a fixed point c inside to the facets, |det(p_1 - c, .., p_d - c)| / d! each. area: the
                        facets, sqrt(det(E E')) / (d - 1)! with E the rows p_j - p_1. equations: the unit normal n has E n = 0, so
                        (E; n') dn = (-dE n; 0), and the offset is -n . p_1
  Voronoi               vertices: x is as far from d + 1 points: 2 (p_j - p_0) . dx = d(|p_j - x|^2 - |p_0 - x|^2) at a fixed x. The points
                        are the d + 1 nearest to it (with furthest_site the farthest), which the diagram is defined by
  SphericalVoronoi      vertices: the center and the radius times the unit normal of the d nearest points' facet, as the hull's. areas:
                        in three dimensions the triangles (p_k, w, w') of a region's successive vertices, whose solid angle is
                        2 atan2(p . (w x w'), 1 + p . w + w . w' + w' . p) (Van Oosterom and Strackee); in two the angles from p_k to the
                        two vertices. THE POINTS STAY ON THE SPHERE (the function refuses any that do not): a gradient's part along a
                        point's own radius says how the facets would tilt, and a step on the sphere never reads it
  HalfspaceIntersection intersections: A x + b = 0 of the d halfspaces that meet in x: dx = -A^-1 (dA x + db). dual_points: A / -(b +
                        A . x0). dual_equations: the face dual to x has the normal along x - x0 and the offset -1 / |x - x0|. dual_area
                        and dual_volume: the hull's, of the faces dual to the points x
  kdtree_query          d: the distance to the neighbour i, of order p; what is missing (inf) moves with nothing. The class KDTree
                        answers no more than this in real numbers: its tree is an index. WHICH neighbour is the k-th is held as the call
                        found it, of two equally far the one it answered (torch.topk's convention)

NO RULE: Delaunay, whose triangulation is whole numbers (src/core/schema/gradient_reasons.tsv); of the others the lists of points,
facets, ridges and regions.
WHERE THERE IS NO DERIVATIVE, refused in words by the guard: more points on the plane of a hull's facet, or on one empty sphere, or more
halfspaces through one point, than the dimension needs (the hull breaks one way or another, or which of them decide is a choice).

THE NUMBER OF A HULL'S FACETS is in no shape of its area or its volume: it is read from the call's own record (`hull_extent`), as a
solver's steps are.

CARE: once per node, output and set of shapes; `hull_extent` once per hull that carries a gradient. State: none. Unsafe memory
operations: none."""
from autograd.function_node_words import FnOut
from autograd.function_rule_kit import RuleBuild, RuleCall, RULE_GE, RULE_LT, rule_mark
from autograd.function_rule_state import (
    RuleStatement, STATED_NO_RULE, STATED_WHOLE, stated_beside, stated_close, stated_open, stated_reads_all,
)
from autograd.function_rule_steps import _add_at, _counting, _index
from core.result_store import result_at
from spatial.rules_points import _norm

comptime HULL_RULE = 23400
comptime DIAGRAM_RULE = 23401

comptime _CONVEX: StaticString = "spatial.ConvexHull"
#: the pairs of a vertex and a point whose distances one rule may hold
comptime _MOST_PAIRS = 67108864


def hulls_find(name: String) raises -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    if name == _CONVEX or name == "spatial.HalfspaceIntersection":
        return HULL_RULE
    if name == "spatial.Voronoi" or name == "spatial.SphericalVoronoi" or name == "spatial.kdtree_query":
        return DIAGRAM_RULE
    return -1


def hulls_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name == _CONVEX:
        return String(". Its rule serves points and added: the volume, the area and the equations; the rows are whole numbers")
    if name == "spatial.Delaunay":  # (no rule: src/core/schema/gradient_reasons.tsv)
        return String(". A triangulation is whole numbers: which points make each simplex, and which simplices touch; the points it "
                      + "hands back are the ones it was given")
    if name == "spatial.Voronoi":
        return String(". Its rule serves points and added: the vertices; ridges and regions are whole numbers")
    if name == "spatial.SphericalVoronoi":
        return String(". Its rule serves points and center: the vertices, and in two and three dimensions the areas")
    if name == "spatial.HalfspaceIntersection":
        return String(". Its rule serves halfspaces, interior_point and added: the intersections, dual_points, dual_equations, dual_area "
                      + "and dual_volume")
    if name == "spatial.kdtree_query":
        return String(". Its rule serves data and x: the distances d; the rows i are whole numbers")
    return String("")


def hull_extent(names: List[String], outs: List[FnOut]) raises -> Int:
    """The number of facets of the hull a call answered: the rows of its `simplices`, or of its `intersections`, a facet of the dual hull
    each; 0 where its record holds none."""
    for k in range(len(names)):  # small-loop(the call's outputs: name compares only)
        if (names[k] == "simplices" or names[k] == "intersections") and k < len(outs) and outs[k].result != 0:
            return result_at(outs[k].result)[].arrays[outs[k].field].extent(0)
    return 0


def _is_rows(s: RuleStatement, v: Int) -> Bool:
    return v >= 0 and s.p.rank(v) == 2 and s.p.dim(v, 0) > 0 and s.p.dim(v, 1) > 1


def _all_rows(mut s: RuleStatement, name: String) raises -> Int:
    """The points of argument `name`, those added behind them."""
    var given = s.arg(name)
    var added = s.arg(String("added"))
    if not _is_rows(s, given):
        return -1
    if added < 0:
        return given
    if s.p.rank(added) != 2 or s.p.dim(added, 1) != s.p.dim(given, 1):
        return -1
    if s.p.dim(added, 0) == 0:
        return given
    return s.p.join([given, added], 0)


def _factorial(n: Int) -> Float64:
    var made = Float64(1)
    for k in range(2, n + 1):  # small-loop(a dimension)
        made *= Float64(k)
    return made


def _edges(mut s: RuleStatement, corners: Int) raises -> Int:
    """corners (f, k, d) less the first of each: (f, k - 1, d)."""
    var k = s.p.dim(corners, 1)
    return s.p.sub(s.p.narrow(corners, 1, 1, k - 1), s.p.narrow(corners, 1, 0, 1))


def _normal(mut s: RuleStatement, edges: Int, n: Int) raises -> Int:
    """The unit normals (f, d), whose value is n, of the planes with the edges (f, d - 1, d)."""
    var f = s.p.dim(n, 0)
    var d = s.p.dim(n, 1)
    var still = s.hold(n)
    var system = s.p.join([s.hold(edges), s.p.reshape(still, [f, 1, d])], 1)
    var inverse = s.p.call(String("linalg.inv"), [system], rule_mark(String("a"), 0), [f, d, d])
    var step = s.p.sub(edges, s.hold(edges))
    var off = s.p.matmul(step, s.p.reshape(still, [f, d, 1]))
    var right = s.p.pad(s.p.scale(off, Float32(-1)), 1, 0, 1)
    return s.p.add(still, s.p.reshape(s.p.matmul(inverse, right), [f, d]))


# ================================================================================================ the convex hull
def hull_rule(call: RuleCall, mut r: RuleBuild, facets: Int) raises -> Bool:
    """The programs of the rule of ConvexHull, and of HalfspaceIntersection by its dual hull, whose hull has `facets` facets; False:
    none for these arguments."""
    var convex = call.name == _CONVEX
    var at = call.array(String("points") if convex else String("halfspaces"))
    # (`stated_reads_all`: `added` written as a plain list would be read as not given, and the facets of all the points as facets of the
    # first ones)
    if at < 0 or call.complex or call.in_shapes[at].ndim != 2 or facets < 1 or not stated_reads_all(call, True):
        return False
    var width = call.in_shapes[at].d[1]
    for side in range(2):  # small-loop(the backward's program, then the guard's)
        var outputs = List[Int]()
        var dims = List[List[Int]]()
        if convex and call.output != 6:
            outputs.append(STATED_WHOLE + 1)
            dims.append([facets, width])
            if side == 1 and call.output != 3:  # (the facets' planes, which `_crowded` reads)
                outputs.append(3)
                dims.append([facets, width + 1])
        elif not convex and call.output >= 6:
            outputs.append(1)
            dims.append([facets, width - 1])
        var s = stated_open(call, r, side, outputs, dims)
        var y = _hull(call, s) if convex else _halfspaces(call, s)
        if y < 0:
            return False
        try:
            stated_close(call, r, s, y)
        except e:
            if String(e).startswith(STATED_NO_RULE):
                return False
            raise e^
    return True


def _crowded(mut s: RuleStatement, points: Int, planes: Int) raises:
    """Refuses a hull with more points on the plane of a facet than the facet's own (a cube's four, a point on an edge or given twice):
    where one of them moves outwards the facet breaks another way than where it moves inwards, and volume and area have two slopes.
    `planes`: the facets' [normal, offset]. In the guard's program alone, once a node. A point counts as on a plane within float32's
    rounding of its coordinates."""
    if s.side == 0:
        return
    var d = s.p.dim(points, 1)
    var f = s.p.dim(planes, 0)
    var still = s.hold(points)
    var normals = s.p.transpose(s.p.narrow(planes, 1, 0, d))
    var offsets = s.p.reshape(s.p.narrow(planes, 1, d, 1), [1, f])
    var apart = s.p.abs(s.p.add(s.p.matmul(still, normals), offsets))  # (n, f)
    var on = s.formula(String("le(a,0.000001*m)"), [String("a"), String("m")], [apart, s.p.largest(s.p.abs(still), [0, 1])])
    var count = s.p.sum(on, [0])
    s.refuse(s.formula(String("gt(c,k)"), [String("c"), String("k")], [count, s.constant(Float64(d) + 0.5)]),
             String("more points than the dimension needs lie on the plane of one facet, where the hull breaks one way or another"))


def _sizes_of(mut s: RuleStatement, corners: Int, inside: Int, volume: Bool) raises -> Int:
    """The volume or the area of the hull with the facets `corners` (f, d, d) around the still point `inside` (1, 1, d)."""
    var f = s.p.dim(corners, 0)
    var d = s.p.dim(corners, 2)
    if volume:
        var sizes = s.call(String("linalg.det"), [String("a")], [s.p.sub(corners, inside)], [f])
        return s.p.scale(s.total(s.p.abs(sizes)), Float32(1.0 / _factorial(d)))
    var edges = _edges(s, corners)
    var squares: Int
    if d == 2:
        squares = s.p.reshape(s.p.sum(s.p.mul(edges, edges), [2]), [f])
    else:
        squares = s.call(String("linalg.det"), [String("a")], [s.p.matmul(edges, s.p.transpose(edges))], [f])
    return s.p.scale(s.total(s.p.sqrt(squares)), Float32(1.0 / _factorial(d - 1)))


def _hull(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var points = _all_rows(s, String("points"))
    if points < 0 or call.output < 3 or call.output > 6:
        return -1
    if call.output == 6:
        return points
    var d = s.p.dim(points, 1)
    var f = s.p.dim(s.others[0], 0)
    if s.p.dim(points, 0) * f > _MOST_PAIRS:
        return -1
    var corners = _index(s.p, points, [s.others[0]], [f, d])  # (f, d, d)
    if s.side == 1:
        var planes = s.answer if call.output == 3 else s.others[1]
        _crowded(s, points, planes)
    if call.output == 3:
        if call.out_shape.ndim != 2 or call.out_shape.d[0] != f:
            return -1
        var known = s.p.narrow(s.answer, 1, 0, d)
        var n = _normal(s, _edges(s, corners), known)
        var first = s.p.reshape(s.p.narrow(corners, 1, 0, 1), [f, d])
        var offset = s.p.scale(s.p.sum(s.p.mul(n, first), [1]), Float32(-1))
        return s.p.join([n, offset], 1)
    var inside = s.hold(s.p.reshape(s.mean(points, [0]), [1, 1, d]))
    return _sizes_of(s, corners, inside, call.output == 5)


# ================================================================================================ the diagrams
def diagram_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The other outputs a statement reads."""
    if call.name == "spatial.SphericalVoronoi" and call.output == 4 and call.out_shape.ndim == 1:
        var n = call.out_shape.d[0]
        var at = call.array(String("points"))
        var d = call.in_shapes[at].d[1] if at >= 0 and call.in_shapes[at].ndim == 2 else 0
        if (d == 3 or d == 2) and n > d:
            # (Euler: a hull of n corners on a sphere has 2 n - 4 triangles, on a circle n sides, and a region an entry a facet's corner)
            var facets = 2 * n - 4 if d == 3 else n
            outputs.append(0)
            dims.append([facets, d])
            outputs.append(STATED_WHOLE + 2)
            dims.append([n + 1])
            outputs.append(STATED_WHOLE + (3 if d == 3 else 1))  # (sorted_regions, which the plane has none of; regions)
            dims.append([d * facets])
    elif call.name == "spatial.kdtree_query" and call.output == 0:
        outputs.append(STATED_WHOLE + 1)
        dims.append(call.out_shape.dims())


def diagram_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    if call.complex:
        return -1
    if call.name == "spatial.Voronoi":
        return _voronoi(call, s)
    if call.name == "spatial.SphericalVoronoi":
        return _sphere(call, s)
    return _nearest(call, s)


def _deciding(mut s: RuleStatement, apart: Int, count: Int, x: Int, words: String) raises -> Int:
    """By row of `apart` (rows, n), squares of distances from the rows of x that no gradient passes: the places (rows, count) of its least
    values; refused in `words` where the next one is as small to float32: a square r^2 is off by its own rounding, and by 2 r times the
    rounding of x's coordinates, which are far from 0 where the points are."""
    var order = s.places(apart, False)
    var n = s.p.dim(apart, 1)
    if n > count and s.side == 1:
        var pair = s.picked(apart, s.p.narrow(order, 1, count - 1, 2))
        var last = s.p.narrow(pair, 1, 0, 1)
        var more = s.p.narrow(pair, 1, 1, 1)
        var most = s.p.largest(s.p.abs(x), [0, 1])
        var near = s.formula(String("le(b-a,0.000001*b+0.0000005*m*sqrt(b))"), [String("a"), String("b"), String("m")],
                             [last, more, most])
        s.refuse(near, words)
    return s.p.narrow(order, 1, 0, count)


def _squares_apart(mut s: RuleStatement, rows: Int, points: Int) raises -> Int:
    """|rows_i - points_j|^2 of still rows and points, (rows, points)."""
    var m = s.p.dim(rows, 0)
    var n = s.p.dim(points, 0)
    var d = s.p.dim(points, 1)
    var t = s.p.sub(s.p.reshape(rows, [m, 1, d]), s.p.reshape(points, [1, n, d]))
    return s.p.reshape(s.p.sum(s.p.mul(t, t), [2]), [m, n])


comptime _ONE_SPHERE = "more points than the dimension needs lie on one empty sphere, and which of them decide is a choice"


def _voronoi(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var points = _all_rows(s, String("points"))
    if points < 0 or call.out_shape.ndim != 2:
        return -1
    if call.output == 6:
        return points
    var d = s.p.dim(points, 1)
    var n = s.p.dim(points, 0)
    var m = call.out_shape.d[0]
    if call.output != 0 or m < 1 or n <= d or n * m > _MOST_PAIRS // d:
        return -1
    var x = s.hold(s.answer)
    var far = _squares_apart(s, x, s.hold(points))
    if call.truth("furthest_site", False):
        # (the farthest: the least of what is left of twice the greatest)
        far = s.p.sub(s.p.scale(s.p.largest(far, [1]), Float32(2)), far)
    var which = _deciding(s, far, d + 1, x, String(_ONE_SPHERE))
    # q = p - x: 2 (q_j - q_0) . dx = |q_j|^2 - |q_0|^2, which is 0 here
    var corners = s.p.sub(_index(s.p, points, [which], [m, d + 1]), s.p.reshape(x, [m, 1, d]))
    var system = s.p.scale(s.hold(_edges(s, corners)), Float32(2))
    var inverse = s.p.call(String("linalg.inv"), [system], rule_mark(String("a"), 0), [m, d, d])
    var sizes = s.p.sum(s.p.mul(corners, corners), [2])
    var right = _edges(s, sizes)
    var move = s.p.matmul(inverse, s.p.sub(right, s.hold(right)))
    return s.p.add(x, s.p.reshape(move, [m, d]))


def _sphere(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var given = s.arg(String("points"))
    if not _is_rows(s, given):
        return -1
    var n = s.p.dim(given, 0)
    var d = s.p.dim(given, 1)
    var center = s.arg(String("center"))
    var middle = s.p.full([1, d], Float32(0))
    if center >= 0:
        middle = s.p.reshape(center, [1, d])
    var radius = Float32(call.real("radius", 1.0))
    var vertices: Int
    if call.output == 0:
        vertices = s.answer
    elif call.output == 4 and len(s.others) == 3:
        vertices = s.others[0]
    else:
        return -1
    var m = s.p.dim(vertices, 0)
    if m < 1 or n * m > _MOST_PAIRS // d:
        return -1
    var known = s.p.scale(s.p.sub(vertices, s.hold(middle)), Float32(1) / radius)  # the unit normals
    var which = _deciding(s, _squares_apart(s, s.hold(vertices), s.hold(given)), d, s.hold(vertices), String(_ONE_SPHERE))
    var corners = _index(s.p, given, [which], [m, d])
    var normal = _normal(s, _edges(s, corners), known)
    if call.output == 0:
        return s.p.add(s.p.scale(normal, radius), middle)
    # the regions' triangles: entry e of the sorted lists, its region k and the next entry around it
    var starts = s.others[1]
    var entries = s.others[2]
    var count = s.p.dim(entries, 0)
    var e = _counting(s.p, count)
    var past = s.p.compare(RULE_GE, s.p.reshape(e, [count, 1]), s.p.reshape(s.p.narrow(starts, 0, 1, n), [1, n]))
    var region = s.p.reshape(s.p.sum(past, [1]), [count])
    if d == 2:
        # the plane: a region is the arc between its two vertices, and an entry's part of it the angle from the point to the vertex
        var to = _index(s.p, normal, [entries], [count])
        var axis = _index(s.p, s.hold(s.p.scale(s.p.sub(given, middle), Float32(1) / radius)), [region], [count])
        var turned = s.p.join([s.p.scale(s.p.narrow(axis, 1, 1, 1), Float32(-1)), s.p.narrow(axis, 1, 0, 1)], 1)
        return stated_beside(s, _angles_added(s, n, region, _row_dot(s, turned, to), _row_dot(s, axis, to), radius))
    var begins = _index(s.p, starts, [region], [count])
    var stops = _index(s.p, starts, [s.p.add(region, s.p.full([1], Float32(1)))], [count])
    var following = s.formula(String("where(lt(e+1,b),e+1,a)"), [String("e"), String("a"), String("b")], [e, begins, stops])
    var w = _index(s.p, normal, [entries], [count])
    var w_next = _index(s.p, normal, [_index(s.p, entries, [following], [count])], [count])
    var axis = s.hold(s.p.scale(s.p.sub(given, middle), Float32(1) / radius))
    var p = _index(s.p, axis, [region], [count])
    var top = _row_dot(s, p, _cross_rows(s, w, w_next))
    var under = s.p.add(s.p.add(s.p.full([1, 1], Float32(1)), _row_dot(s, p, w)),
                        s.p.add(_row_dot(s, w, w_next), _row_dot(s, w_next, p)))
    # (the center moves the points' directions and the vertices' alike: the areas stand still)
    return stated_beside(s, _angles_added(s, n, region, top, under, Float32(2) * radius * radius))


def _angles_added(mut s: RuleStatement, n: Int, region: Int, top: Int, under: Int, weight: Float32) raises -> Int:
    """The answer (n,), which moves by `weight` d |atan2(top, under)| of every entry (count, 1) of its region: counted as the size it is
    whichever way round the region's list goes."""
    var count = s.p.dim(region, 0)
    var still_top = s.hold(top)
    var still_under = s.hold(under)
    var size = s.p.add(s.p.mul(still_top, still_top), s.p.mul(still_under, still_under))
    var turn = s.p.div(s.p.sub(s.p.mul(still_under, top), s.p.mul(still_top, under)), size)
    var moved = s.p.mul(s.p.scale(turn, weight), s.p.sign(still_top))
    return s.p.add(s.hold(s.answer), _add_at(s.p, [n], [region], [count], s.p.reshape(moved, [count])))


def _row_dot(mut s: RuleStatement, a: Int, b: Int) raises -> Int:
    return s.p.sum(s.p.mul(a, b), [1])


def _cross_rows(mut s: RuleStatement, a: Int, b: Int) raises -> Int:
    """The cross products of the rows (n, 3)."""
    var parts = List[Int]()
    for k in range(3):  # small-loop(the three components)
        var i = (k + 1) % 3
        var j = (k + 2) % 3
        var first = s.p.mul(s.p.narrow(a, 1, i, 1), s.p.narrow(b, 1, j, 1))
        var second = s.p.mul(s.p.narrow(a, 1, j, 1), s.p.narrow(b, 1, i, 1))
        parts.append(s.p.sub(first, second))
    return s.p.join(parts, 1)


def _halfspaces(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var rows = _all_rows(s, String("halfspaces"))
    var inside = s.arg(String("interior_point"))
    if rows < 0 or inside < 0:
        return -1
    var n = s.p.dim(rows, 0)
    var d = s.p.dim(rows, 1) - 1
    if d < 2 or s.p.rank(inside) != 1 or s.p.dim(inside, 0) != d:
        return -1
    if call.output == 0:
        return stated_beside(s, rows)
    var a = s.p.narrow(rows, 1, 0, d)
    var b = s.p.narrow(rows, 1, d, 1)
    var duals = -1
    if call.output == 2 or call.output == 7 or call.output == 8:
        var room = s.p.add(b, s.p.matmul(a, s.p.reshape(inside, [d, 1])))
        duals = s.p.scale(s.p.div(a, room), Float32(-1))
        if call.output == 2:
            return duals
    var point: Int
    if call.output == 1:
        point = s.answer
    elif call.output >= 6 and call.output <= 8 and len(s.others) == 1:
        point = s.others[0]
    else:
        return -1
    var m = s.p.dim(point, 0)
    if m < 1 or n * m > _MOST_PAIRS // d:
        return -1
    var x = s.hold(point)
    # the d halfspaces nearest to each point, by their own units
    var still_a = s.hold(a)
    var lengths = s.p.sqrt(s.p.sum(s.p.mul(still_a, still_a), [1]))
    var left = s.p.div(s.p.abs(s.p.add(s.p.matmul(still_a, s.p.transpose(x)), s.hold(b))), lengths)  # (n, m)
    var apart = s.p.transpose(left)
    if n > d and s.side == 1:
        var beyond = s.picked(apart, s.p.narrow(s.places(apart, False), 1, d, 1))
        # (what float32 leaves of a . x + b is of the size of its terms)
        var scale = s.p.add(s.p.largest(s.p.div(s.p.abs(s.hold(b)), lengths), [0, 1]), s.p.largest(s.p.abs(x), [1]))
        s.refuse(s.formula(String("le(b,0.000002*c)"), [String("b"), String("c")], [beyond, scale]),
                 String("more halfspaces than the dimension needs meet in one point, and which of them decide is a choice"))
    var which = s.p.narrow(s.places(apart, False), 1, 0, d)
    if duals >= 0:
        # the dual hull's sizes: the face dual to a point has the dual points of its d halfspaces, and the origin is inside
        var corners = _index(s.p, duals, [which], [m, d])
        return _sizes_of(s, corners, s.p.full([1, 1, d], Float32(0)), call.output == 8)
    var a_rows = _index(s.p, a, [which], [m, d])  # (m, d, d)
    var b_rows = _index(s.p, b, [which], [m, d])  # (m, d, 1)
    var inverse = s.p.call(String("linalg.inv"), [s.hold(a_rows)], rule_mark(String("a"), 0), [m, d, d])
    var off = s.p.add(s.p.matmul(a_rows, s.p.reshape(x, [m, d, 1])), b_rows)
    var move = s.p.matmul(inverse, s.p.sub(off, s.hold(off)))
    var made = s.p.sub(x, s.p.reshape(move, [m, d]))
    if call.output == 1:
        return stated_beside(s, made)  # (where the halfspaces meet does not depend on the point inside)
    var t = s.p.sub(made, s.p.reshape(inside, [1, d]))
    var over = s.p.reciprocal(s.p.sqrt(s.p.sum(s.p.mul(t, t), [1])))
    return s.p.join([s.p.mul(t, over), s.p.scale(over, Float32(-1))], 1)


# ================================================================================================ the nearest points
def _nearest(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var data = s.arg(String("data"))
    var x = s.arg(String("x"))
    if data < 0 or x < 0 or call.output != 0 or len(s.others) != 1 or s.p.rank(data) != 2 or s.p.rank(x) < 1:
        return -1
    var n = s.p.dim(data, 0)
    var d = s.p.dim(data, 1)
    if d < 1 or s.p.dim(x, -1) != d or s.p.shapes[x].count() == 0 or call.out_shape.count() == 0:
        return -1
    var rows = s.p.shapes[x].count() // d
    var k = call.out_shape.count() // rows
    if rows * k != call.out_shape.count():
        return -1
    var i = s.p.reshape(s.others[0], [rows, k])
    var there = s.p.compare(RULE_LT, i, s.p.full([1, 1], Float32(n)))
    var place = s.p.mul(i, there)
    var t = s.p.sub(s.p.reshape(x, [rows, 1, d]), _index(s.p, data, [place], [rows, k]))
    if call.at("boxsize") >= 0:
        # the shorter way round a periodic axis; an axis of size 0 is none
        var sizes = _sizes(call, s, d)
        if sizes < 0:
            return -1
        t = s.formula(String("t-b*floor(t/where(gt(b,0),b,1)+0.5)"), [String("t"), String("b")], [t, sizes])
    var length = _norm(s, s.p.abs(t), call.real("p", 2.0))
    if length < 0:
        return -1
    s.loose = True  # (a neighbour that is missing is at the distance inf, and has no gradient)
    var made = s.p.mul(s.p.reshape(length, [rows, k]), there)
    return s.shaped(made, call.out_shape)


def _sizes(call: RuleCall, mut s: RuleStatement, d: Int) raises -> Int:
    """The box's size along each axis, (1, 1, d); -1: not as many as axes."""
    ref given = call.values[call.at("boxsize")]
    if call.is_text("boxsize"):
        return -1
    if len(given.numbers) == 0:
        return s.p.full([1, 1, d], Float32(given.number))
    if len(given.numbers) != d:
        return -1
    var each = List[Int]()
    for j in range(d):  # small-loop(the axes)
        each.append(s.p.full([1, 1, 1], Float32(given.numbers[j])))
    return s.p.join(each, 2)
