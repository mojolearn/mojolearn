# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF interpolate's PARAMETRIC AND SCATTERED FITS, OF A SPLINE'S ROOTS, AND OF THE TRANSPOSED EVALUATIONS (lane w1248,
2026-12-31), answered by interpolate/rule_rows_interpolate.mojo.

  THE B-SPLINES AT A POINT are written here as Cox and de Boor's recursion over the points AND the knots (`_basis`), so a fit moves with
  both. Which piece a point lies in is held.

  splprep, make_splprep     u, the chords' lengths up to a point over the whole length, is a formula of the points. s = 0: the knots are the
                            data's own places (not-a-knot), and c solves A(u, t) c = x: dc = A^-1 (dx - dA c). Knots given (t, task=-1) with
                            nothing to smooth: least squares, dc = (A' W A)^-1 d(A' W (x - A c)) at a fixed c. s above 0, with u given:
                            the coefficients of the smallest jumps J c whose weighted squared distances are s: J' J c + p A' W (A c - x) =
                            0 and |x - A c|^2_W = s, the implicit function theorem in (c, p), p read off the solution
  bisplrep                  the same least squares over products of two splines, on knots that are given or where there is none inside: the
                            ends alone, which are the data's own where the call names none
  sproot                    s(r) = 0: dr = -(s at r as c and the knots move) / s'(r)
  linear_nd_weights         the weights w of a point q in its simplex: sum of w_j (p_j, 1) = (q, 1); the slopes are the inverse's columns
  barycentric_interpolate_backward   L' dy, linear in dy: its adjoint is barycentric_interpolate itself. With G its answer's gradient and P the
                            polynomial through G: in x dy P'(x); in the nodes -P'(x_i) times the answer (a node's shift changes the
                            polynomial by -P'(x_i) times the one that is 1 there)
  rbf_interpolator_backward   the same: in dy rbf_interpolator(y, G)(x), in x its gradient times dy

WHERE THERE IS NO DERIVATIVE, refused in words by the guard: a double root, a piece that is zero, data that do not determine a
coefficient. NOT SERVED: closed curves; knots the smoothing chose for a curve whose u is made from the points, or for a surface (they
jump, and move, with the data); rbf_interpolator_backward in the data points y.

CARE: once per node, output and set of shapes; the loops are over a degree and an axis' columns. State: none. Unsafe memory operations:
none."""
from autograd.function_rule_calls import _points_first, _settings, _wants_only, rule_reads_all
from autograd.function_rule_kit import RuleBuild, RuleCall, RULE_EQ, RULE_GE, RULE_NE, rule_mark
from autograd.function_rule_state import RuleStatement, STATED_WHOLE, stated_beside, stated_checked
from autograd.function_rule_steps import _add_at, _counting, _index, _spread

comptime FITS_FORMULA = 23300
comptime FITS_BACKWARD = 23301

#: the coefficients of a fit whose system one rule holds
comptime _MOST_COEFFICIENTS = 2048


def fits_find(name: String) raises -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    if name == "interpolate.barycentric_interpolate_backward" or name == "interpolate.rbf_interpolator_backward":
        return FITS_BACKWARD
    if (name == "interpolate.splprep" or name == "interpolate.make_splprep" or name == "interpolate.bisplrep"
            or name == "interpolate.sproot" or name == "interpolate.linear_nd_weights"):
        return FITS_FORMULA
    return -1


def fits_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name == "interpolate.splprep" or name == "interpolate.make_splprep":
        return String(". Its rule serves x, u and w: t, c and u of an open curve through the points (s=0), on knots t that are given, or "
                      + "smoothed with u given")
    if name == "interpolate.bisplrep":
        return String(". Its rule serves x, y, z and w: c, on knots that are given (task=-1) or where the answer has none inside")
    if name == "interpolate.sproot":
        return String(". Its rule serves t and c")
    if name == "interpolate.linear_nd_weights":
        return String(". Its rule serves points and xi: weights and slopes, in the simplex the call found")
    if name == "interpolate.barycentric_interpolate_backward":
        return String(". Its rule serves dy, x and xi; with wi given, dy alone")
    if name == "interpolate.rbf_interpolator_backward":
        return String(". Its rule serves dy and x, not the data points y")
    return String("")


# ================================================================================================ the transposed evaluations
def fits_backward_rule(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of a transposed evaluation's rule for this node into `r`; False: no rule for these arguments."""
    if call.complex or call.output != 0 or not rule_reads_all(call):
        return False
    var dy = call.array(String("dy"))
    var x = call.array(String("x"))
    var radial = call.name == "interpolate.rbf_interpolator_backward"
    var nodes = call.array(String("y") if radial else String("xi"))
    if dy < 0 or x < 0 or nodes < 0:
        return False
    var weights = call.array(String("smoothing_points") if radial else String("wi"))
    var served: List[String] = [String("dy"), String("x")]
    if not radial:
        if weights >= 0:
            _ = served.pop()
        else:
            served.append(String("xi"))
    if not _wants_only(call, r, served):
        return False
    if radial and (call.in_shapes[x].ndim != 2 or call.in_shapes[dy].ndim < 1):
        return False
    r.refuse_answer(False, String("the answer is not a finite number"))
    var kept = List[Int]()
    for i in range(len(call.in_shapes)):  # small-loop(the node's inputs)
        kept.append(r.keep_input(i))
    var answer = r.keep_answer()
    var g = r.gradient()
    var name = String("interpolate.rbf_interpolator") if radial else String("interpolate.barycentric_interpolate")
    var args: List[Int] = [kept[nodes], g, kept[x]]
    var members = rule_mark(String("y") if radial else String("xi"), 0) + ", " + rule_mark(String("d") if radial else String("yi"), 1)
    members += ", " + rule_mark(String("x"), 2)
    if weights >= 0:
        members += ", " + rule_mark(String("smoothing_points") if radial else String("wi"), 3)
        args.append(kept[weights])
    members += _settings(call, List[String]())
    var shape = call.in_shapes[dy].dims()
    if r.wants(dy):
        r.give(dy, r.backward.call(name, args, members, shape))
    if radial:
        if r.wants(x):
            var m = shape[0]
            var wide = call.in_shapes[x].d[1]
            var slope_dims = shape.copy()
            slope_dims.append(wide)
            var rest = 1
            for k in range(1, len(shape)):  # small-loop(the data's own axes)
                rest *= shape[k]
            var slopes = r.backward.call(name, args, members + ", \"gradient\": true", slope_dims)
            var weighed = r.backward.mul(r.backward.reshape(slopes, [m, rest, wide]), r.backward.reshape(kept[dy], [m, rest, 1]))
            r.give(x, r.backward.reshape(r.backward.sum(weighed, [1]), call.in_shapes[x].dims()))
        return True
    var axis = call.whole("axis", 0)
    if axis < 0:
        axis += call.out_shape.ndim
    if r.wants(x):
        var slopes = r.backward.call(name, args, members + ", \"der\": 1", shape)
        var weighed = r.backward.mul(slopes, kept[dy])
        var rows = _points_first(r.backward, weighed, axis, call.in_shapes[x].ndim)
        r.give(x, r.backward.reshape(r.backward.sum(rows, [1]), call.in_shapes[x].dims()))
    if r.wants(nodes):
        var at_nodes: List[Int] = [kept[nodes], g, kept[nodes]]
        var slopes = r.backward.call(name, at_nodes, members + ", \"der\": 1", call.out_shape.dims())
        var weighed = r.backward.mul(slopes, answer)
        var rows = _points_first(r.backward, weighed, axis, 1)
        r.give(nodes, r.backward.reshape(r.backward.scale(r.backward.sum(rows, [1]), Float32(-1)), call.in_shapes[nodes].dims()))
    return True


# ================================================================================================ the formulas
def fits_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The other outputs a statement reads."""
    if call.name == "interpolate.linear_nd_weights":
        if call.output != 1 and call.output != 2:
            return
        var lead = call.out_shape.dims()
        if call.output == 2:
            _ = lead.pop()
        outputs.append(STATED_WHOLE)
        dims.append(lead^)
    elif call.name.endswith("splprep") and call.output == 1 and call.out_shape.ndim == 2:
        outputs.append(0)  # (the knots)
        dims.append([call.out_shape.d[1] + call.whole("k", 3) + 1])


def fits_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    if call.complex:
        return -1
    if call.name == "interpolate.sproot":
        return _roots(call, s)
    if call.name == "interpolate.linear_nd_weights":
        return _simplex_weights(call, s)
    if call.name == "interpolate.bisplrep":
        return _surface(call, s)
    return _curve(call, s)


struct _Basis(Copyable, Movable):
    """The B-splines of degree k at m points: the k + 1 that are not 0 there, (m,) each, and the first one's number."""
    var values: List[Int]
    var first: Int

    def __init__(out self, var values: List[Int], first: Int):
        self.values = values^
        self.first = first


def _basis(mut s: RuleStatement, x: Int, t: Int, k: Int, count: Int) raises -> _Basis:
    """At the points x (m,), of `count` splines of degree k on the knots t (count + k + 1,)."""
    var m = s.p.dim(x, 0)
    # the piece l with t[l] <= x < t[l + 1]; the last point of all stands in the last piece
    var piece = s.p.full([m], Float32(k))
    if count - k - 1 > 0:
        var inner = s.p.reshape(s.hold(s.p.narrow(t, 0, k + 1, count - k - 1)), [1, count - k - 1])
        var past = s.p.compare(RULE_GE, s.p.reshape(s.hold(x), [m, 1]), inner)
        piece = s.p.add(piece, s.p.reshape(s.p.sum(past, [1]), [m]))
    var values: List[Int] = [s.p.full([m], Float32(1))]
    var left = List[Int]()   # x - t[l + 1 - j], j = 1 ..
    var right = List[Int]()  # t[l + j] - x
    for d in range(1, k + 1):  # small-loop(the degrees up to k)
        left.append(s.p.sub(x, _index(s.p, t, [s.p.add(piece, s.p.full([1], Float32(1 - d)))], [m])))
        right.append(s.p.sub(_index(s.p, t, [s.p.add(piece, s.p.full([1], Float32(d)))], [m]), x))
        var next = List[Int]()
        var saved = -1
        for j in range(d):  # small-loop(as above)
            var share = s.p.div(values[j], s.p.add(right[j], left[d - 1 - j]))
            var here = s.p.mul(right[j], share)
            next.append(here if saved < 0 else s.p.add(saved, here))
            saved = s.p.mul(left[d - 1 - j], share)
        next.append(saved)
        values = next^
    return _Basis(values^, s.p.sub(piece, s.p.full([1], Float32(k))))


def _table(mut s: RuleStatement, b: _Basis, count: Int) raises -> Int:
    """The matrix (m, count) of the splines at the points."""
    var m = s.p.dim(b.first, 0)
    var line = _counting(s.p, m)
    var made = -1
    for j in range(len(b.values)):  # small-loop(a degree)
        var place = s.p.add(b.first, s.p.full([1], Float32(j)))
        var part = _add_at(s.p, [m, count], [line, place], [m], b.values[j])
        made = part if made < 0 else s.p.add(made, part)
    return made


def _still_inverse(mut s: RuleStatement, a: Int) raises -> Int:
    """The inverse of the still matrix a, refused where float32 does not hold one."""
    var n = s.p.dim(a, 0)
    var made = s.p.call(String("linalg.inv"), [s.hold(a)], rule_mark(String("a"), 0), [n, n])
    if s.side == 1:
        var apart = s.p.abs(s.p.sub(s.p.matmul(s.hold(a), made), s.p.pattern(n, RULE_EQ)))
        var bad = s.formula(String("1-le(e,0.05)"), [String("e")], [apart])
        s.refuse(bad, String("the data do not determine every coefficient"))
    return made


def _least_squares(mut s: RuleStatement, a: Int, y: Int, weights: Int, c: Int) raises -> Int:
    """The coefficients c (n, d), still, as they move with the table a (m, n), the values y (m, d) and the weights (m, 1), -1 for none."""
    var left = a if weights < 0 else s.p.mul(a, weights)
    var right = y if weights < 0 else s.p.mul(y, weights)
    var rest = s.p.sub(right, s.p.matmul(left, c))
    if s.p.dim(a, 0) == s.p.dim(a, 1):
        return s.p.add(c, s.p.matmul(_still_inverse(s, left), s.p.sub(rest, s.hold(rest))))
    var turned = s.p.transpose(left)
    var pull = s.p.matmul(turned, rest)
    var inverse = _still_inverse(s, s.p.matmul(turned, left))
    return s.p.add(c, s.p.matmul(inverse, s.p.sub(pull, s.hold(pull))))


# ------------------------------------------------------------------------------------------------ curves
def _curve(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """splprep and make_splprep: outputs t, c, k, u."""
    var classic = call.name == "interpolate.splprep"
    if call.truth("per", False) or call.text("bc_type", String("")) == "periodic" or call.output == 2 or call.output > 3:
        return -1
    var parts = s.items(String("x"))
    if len(parts) == 0:
        return -1
    var x: Int
    if len(parts) == 1:
        if s.p.rank(parts[0]) != 2:
            return -1
        x = parts[0]
    else:
        var rows = List[Int]()
        for j in range(len(parts)):  # small-loop(the curve's coordinates)
            if s.p.rank(parts[j]) != 1:
                return -1
            rows.append(s.p.reshape(parts[j], [1, s.p.dim(parts[j], 0)]))
        x = s.p.join(rows, 0)
    var d = s.p.dim(x, 0)
    var m = s.p.dim(x, 1)
    var k = call.whole("k", 3)
    if k < 1 or k > 5 or m <= k:
        return -1
    var points = s.p.transpose(x)  # (m, d)
    # the parameter
    var u = s.arg(String("u"))
    var made_here = u < 0
    if made_here:
        var step = s.p.sub(s.p.narrow(points, 0, 1, m - 1), s.p.narrow(points, 0, 0, m - 1))
        var chords = s.p.sqrt(s.p.reshape(s.p.sum(s.p.mul(step, step), [1]), [m - 1]))
        var shape = s.p.shapes[chords]
        var sums = s.p.node(_CUMSUM, [chords], [0, 0, 0], List[Float32](), shape)
        u = s.p.pad(s.p.div(sums, s.p.narrow(sums, 0, m - 2, 1)), 0, 1, 0)
    elif s.p.rank(u) != 1 or s.p.dim(u, 0) != m:
        return -1
    if call.output == 3:
        stated_checked(s, u, s.answer)
        return stated_beside(s, u)
    # how the call fits: through the points, on knots given, or smoothed
    var given = s.arg(String("t"))
    var task = call.whole("task", 0)
    var smoothing = call.real("s", 0.0)
    if classic and call.at("s") < 0:
        smoothing = Float64(m) - _root(2.0 * Float64(m))  # (SciPy's default)
    if given >= 0 and ((classic and task == 1) or (not classic and smoothing == 0.0)):
        return -1  # (task=1 goes on from the knots given and adds its own)
    var through = given < 0 and smoothing == 0.0
    if call.output == 0:
        if given >= 0:
            return stated_beside(s, given) if s.p.dim(given, 0) == call.out_shape.count() else -1
        if not through:
            if call.out_shape.count() != 2 * (k + 1):
                return -1  # (knots of the smoothing's choice)
            var ends = _own_ends(call, s, u, k)
            stated_checked(s, ends, s.answer)
            return stated_beside(s, ends)
        var knots = _own_knots(call, s, u, k)
        stated_checked(s, knots, s.answer)
        return stated_beside(s, knots)
    if len(s.others) < 1 or call.out_shape.ndim != 2 or call.out_shape.d[0] != d:
        return -1
    var count = call.out_shape.d[1]
    if count > _MOST_COEFFICIENTS or count <= k:
        return -1
    var knots: Int
    if through:
        if count != m:
            return -1
        knots = _own_knots(call, s, u, k)
        stated_checked(s, knots, s.others[0])
    elif given >= 0:
        knots = given
    else:
        if made_here and count > k + 1:
            return -1  # (knots of the smoothing's choice, among places that move with the points)
        knots = s.hold(s.others[0])
        if made_here or s.wants(String("u")):
            if count > k + 1:
                return -1
            # (no knot inside: the ends alone, which are u's own)
            knots = _own_ends(call, s, u, k)
    var a = _table(s, _basis(s, u, knots, k, count), count)
    var w = s.arg(String("w"))
    if w >= 0:
        w = s.p.reshape(w, [m, 1])
    var c = s.hold(s.p.transpose(s.answer))  # (count, d)
    var fitted = _least_squares(s, a, points, w if not through else -1, c)
    if through or count == k + 1 or (classic and given >= 0) or smoothing <= 0.0:
        return stated_beside(s, s.p.transpose(fitted))
    if given >= 0 and s.wants(String("t")):
        return -1
    return stated_beside(s, s.p.transpose(_smoothed(s, a, points, w, c, s.hold(knots), k, smoothing, fitted)))


comptime _CUMSUM = 75  # (the session's operation: autograd/ops_api.mojo OPS_CUMSUM)


def _root(x: Float64) -> Float64:
    """The square root of a small positive number, by Newton's steps."""
    var y = max(x, 1.0)
    for _ in range(40):  # small-loop(past the last digit of any count of points)
        y = 0.5 * (y + x / y)
    return y


def _own_ends(call: RuleCall, mut s: RuleStatement, u: Int, k: Int) raises -> Int:
    """The knots of one polynomial: each end k + 1 times."""
    var m = s.p.dim(u, 0)
    var first = s.p.narrow(u, 0, 0, 1) if call.at("ub") < 0 else s.p.full([1], Float32(call.real("ub", 0.0)))
    var last = s.p.narrow(u, 0, m - 1, 1) if call.at("ue") < 0 else s.p.full([1], Float32(call.real("ue", 1.0)))
    return s.p.join([_spread(s.p, first, [k + 1]), _spread(s.p, last, [k + 1])], 0)


def _own_knots(call: RuleCall, mut s: RuleStatement, u: Int, k: Int) raises -> Int:
    """The knots of a curve through its points: the ends, and between them the places but the first and last of them (an odd k), or the
    middles between two of them (an even one)."""
    var m = s.p.dim(u, 0)
    var ends = _own_ends(call, s, u, k)
    if m == k + 1:
        return ends
    var inner: Int
    if k % 2 == 1:
        var off = (k + 1) // 2
        inner = s.p.narrow(u, 0, off, m - 2 * off)
    else:
        var middles = s.p.scale(s.p.add(s.p.narrow(u, 0, 1, m - 1), s.p.narrow(u, 0, 0, m - 1)), Float32(0.5))
        inner = s.p.narrow(middles, 0, k // 2, m - 1 - k)
    return s.p.join([s.p.narrow(ends, 0, 0, k + 1), inner, s.p.narrow(ends, 0, k + 1, k + 1)], 0)


def _jumps(mut s: RuleStatement, t: Int, k: Int, count: Int) raises -> Int:
    """The jumps of the k-th derivative at the inner knots, (count - k - 1, count), but for one factor of all of them."""
    var rows = s.p.pattern(count, RULE_EQ)
    var from_ = 0  # the number of the first coefficient left
    for d in range(1, k + 1):  # small-loop(the derivatives)
        var left = s.p.dim(rows, 0) - 1
        from_ += 1
        var gap = s.p.sub(s.p.narrow(t, 0, from_ + k - d + 1, left), s.p.narrow(t, 0, from_, left))
        rows = s.p.div(s.p.sub(s.p.narrow(rows, 0, 1, left), s.p.narrow(rows, 0, 0, left)), s.p.reshape(gap, [left, 1]))
    var pieces = s.p.dim(rows, 0)
    return s.p.sub(s.p.narrow(rows, 0, 1, pieces - 1), s.p.narrow(rows, 0, 0, pieces - 1))


def _smoothed(mut s: RuleStatement, a: Int, y: Int, w: Int, c: Int, t: Int, k: Int, size: Float64, plain: Int) raises -> Int:
    """The smoothed coefficients c (n, d) as they move with a, y and w; `plain`, the least-squares ones, where s was not reached."""
    var n = s.p.dim(c, 0)
    var d = s.p.dim(c, 1)
    var left = a if w < 0 else s.p.mul(a, w)
    var right = y if w < 0 else s.p.mul(y, w)
    var jumps = _jumps(s, t, k, n)
    # (the jumps in the size of the greatest, so that the system's two parts are of one size)
    jumps = s.p.div(jumps, s.p.reshape(s.p.worst(s.p.abs(jumps)), [1, 1]))
    var bend = s.hold(s.p.matmul(s.p.transpose(jumps), jumps))
    var rest = s.p.sub(s.p.matmul(left, c), right)
    var far = s.total(s.p.mul(rest, rest))
    var pull = s.p.matmul(s.p.transpose(left), rest)  # (n, d)
    var stiff = s.p.matmul(bend, c)
    # the multiplier, off the solution: stiff + p pull = 0
    var top = s.total(s.p.mul(stiff, pull))
    var under = s.total(s.p.mul(pull, pull))
    var reached = s.hold(s.formula(String("le(abs(f-s),0.003*s)*gt(q,0)*lt(m,0)"), [String("f"), String("s"), String("q"), String("m")],
                                   [far, s.constant(size), under, top]))
    var p = s.hold(s.formula(String("where(r,-m/where(gt(q,0),q,1),1)"), [String("r"), String("m"), String("q")], [reached, top, under]))
    # the equations of every coordinate, one behind another, and the size of the distances
    var normal = s.p.add(bend, s.p.mul(s.hold(s.p.matmul(s.p.transpose(left), left)), s.p.reshape(p, [1, 1])))
    var blocks = List[Int]()
    for j in range(d):  # small-loop(the curve's coordinates)
        var row = s.p.pad(normal, 1, j * n, (d - 1 - j) * n)
        var side = s.hold(s.p.narrow(pull, 1, j, 1))
        blocks.append(s.p.join([row, side], 1))
    var border = s.hold(s.p.reshape(s.p.transpose(pull), [1, n * d]))
    blocks.append(s.p.join([border, s.p.full([1, 1], Float32(0))], 1))
    var system = s.p.join(blocks, 0)
    var order = n * d + 1
    var safe = s.p.pick(s.p.reshape(reached, [1, 1]), system, s.p.pattern(order, RULE_EQ))
    var inverse = _still_inverse(s, safe)
    var gradient = s.p.mul(s.p.sub(pull, s.hold(pull)), s.p.reshape(p, [1, 1]))
    var length = s.p.scale(s.p.sub(far, s.hold(far)), Float32(0.5))
    var off = s.p.join([s.p.reshape(s.p.transpose(gradient), [n * d, 1]), s.p.reshape(length, [1, 1])], 0)
    var move = s.p.narrow(s.p.matmul(inverse, off), 0, 0, n * d)
    var smooth = s.p.sub(c, s.p.transpose(s.p.reshape(move, [d, n])))
    return s.p.pick(s.p.reshape(reached, [1, 1]), smooth, plain)


# ------------------------------------------------------------------------------------------------ surfaces
def _surface(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """bisplrep: outputs tx, ty, c, .."""
    var x = s.arg(String("x"))
    var y = s.arg(String("y"))
    var z = s.arg(String("z"))
    var w = s.arg(String("w"))
    var tx = s.arg(String("tx"))
    var ty = s.arg(String("ty"))
    if x < 0 or y < 0 or z < 0 or call.output > 2:
        return -1
    x = s.p.line(x)
    y = s.p.line(y)
    var m = s.p.dim(x, 0)
    var kx = call.whole("kx", 3)
    var ky = call.whole("ky", 3)
    var on_knots = call.whole("task", 0) == -1
    if on_knots and (tx < 0 or ty < 0):
        return -1
    if not on_knots:
        if tx >= 0 or ty >= 0:
            return -1
        tx = _data_ends(call, s, x, String("xb"), String("xe"), kx)
        ty = _data_ends(call, s, y, String("yb"), String("ye"), ky)
    if call.output < 2:
        var knots = tx if call.output == 0 else ty
        if s.p.dim(knots, 0) != call.out_shape.count():
            return -1  # (knots of the smoothing's choice)
        stated_checked(s, knots, s.answer)
        return stated_beside(s, knots)
    var nx = s.p.dim(tx, 0) - kx - 1
    var ny = s.p.dim(ty, 0) - ky - 1
    if nx < 1 or ny < 1 or call.out_shape.count() != nx * ny or nx * ny > _MOST_COEFFICIENTS or m < nx * ny:
        return -1
    var by_x = _table(s, _basis(s, x, tx, kx, nx), nx)
    var by_y = _table(s, _basis(s, y, ty, ky, ny), ny)
    var both = s.p.reshape(s.p.mul(s.p.reshape(by_x, [m, nx, 1]), s.p.reshape(by_y, [m, 1, ny])), [m, nx * ny])
    if w >= 0:
        w = s.p.reshape(w, [m, 1])
    var c = s.hold(s.p.reshape(s.answer, [nx * ny, 1]))
    return stated_beside(s, s.shaped(_least_squares(s, both, s.p.reshape(z, [m, 1]), w, c), call.out_shape))


def _data_ends(call: RuleCall, mut s: RuleStatement, x: Int, low: String, high: String, k: Int) raises -> Int:
    """The knots of one polynomial over the data's range, or over the ends the call names."""
    var first: Int
    var last: Int
    if call.at(low) >= 0:
        first = s.p.full([1], Float32(call.real(low, 0.0)))
    else:
        first = s.p.scale(s.p.largest(s.p.scale(x, Float32(-1)), [0]), Float32(-1))
    if call.at(high) >= 0:
        last = s.p.full([1], Float32(call.real(high, 0.0)))
    else:
        last = s.p.largest(x, [0])
    return s.p.join([_spread(s.p, first, [k + 1]), _spread(s.p, last, [k + 1])], 0)


# ------------------------------------------------------------------------------------------------ roots
def _roots(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var t = s.arg(String("t"))
    var c = s.arg(String("c"))
    if t < 0 or c < 0 or s.p.rank(t) != 1 or s.p.rank(c) != 1 or call.output != 0 or call.out_shape.ndim != 1:
        return -1
    var k = 3
    var count = s.p.dim(t, 0) - k - 1
    if count <= k or s.p.dim(c, 0) < count:
        return -1
    var line = s.p.narrow(c, 0, 0, count)
    var r = s.hold(s.answer)
    var value = s.p.line(s.p.matmul(_table(s, _basis(s, r, t, k, count), count), s.p.reshape(line, [count, 1])))
    # the slope: a spline of one degree less on the same knots, coefficient i being 3 (c_i - c_(i - 1)) / (t_(i + 3) - t_i)
    var still_t = s.hold(t)
    var still_c = s.hold(line)
    var gap = s.p.sub(s.p.narrow(still_t, 0, 1 + k, count - 1), s.p.narrow(still_t, 0, 1, count - 1))
    var some = s.p.compare(RULE_NE, gap, s.p.full([1], Float32(0)))
    var steps = s.p.sub(s.p.narrow(still_c, 0, 1, count - 1), s.p.narrow(still_c, 0, 0, count - 1))
    var falls = s.p.scale(s.p.div(s.p.mul(steps, some), s.p.pick(some, gap, s.p.full([1], Float32(1)))), Float32(k))
    var shorter = s.p.narrow(still_t, 0, 1, count + k - 1)  # (the slope's knots: the first and the last taken off)
    var table = _table(s, _basis(s, r, shorter, k - 1, count - 1), count - 1)
    var slope = s.p.line(s.p.matmul(table, s.p.reshape(falls, [count - 1, 1])))
    var move = s.p.div(s.p.sub(value, s.hold(value)), slope)
    return s.p.sub(r, move)


# ------------------------------------------------------------------------------------------------ simplices
def _simplex_weights(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """linear_nd_weights: outputs corners, weights, slopes."""
    var points = s.arg(String("points"))
    if points < 0 or s.p.rank(points) != 2 or len(s.others) != 1:
        return -1
    var d = s.p.dim(points, 1)
    var corners = s.others[0]
    var rows = s.p.shapes[corners].count() // (d + 1)
    var parts = s.items(String("xi"))
    if rows < 1 or len(parts) == 0:
        return -1
    var q: Int
    if len(parts) == 1:
        if s.p.shapes[parts[0]].count() != rows * d:
            return -1
        q = s.p.reshape(parts[0], [rows, d])
    else:
        if len(parts) != d:
            return -1
        var lead = s.p.dims(corners)
        _ = lead.pop()
        var columns = List[Int]()
        for j in range(d):  # small-loop(the coordinates)
            columns.append(s.p.reshape(_spread(s.p, parts[j], lead), [rows, 1]))
        q = s.p.join(columns, 1)
    var which = s.p.reshape(corners, [rows, d + 1])
    var there = s.p.compare(RULE_GE, s.p.narrow(which, 1, 0, 1), s.p.full([1, 1], Float32(0)))  # (rows, 1): inside the hull
    var place = s.p.mul(which, there)
    var at = _index(s.p, points, [place], [rows, d + 1])  # (rows, d + 1, d)
    var ones = s.p.full([rows, 1, d + 1], Float32(1))
    var system = s.p.join([s.p.transpose(at), ones], 1)   # columns (p_j, 1)
    var here = s.p.reshape(there, [rows, 1, 1])
    var unit = s.p.reshape(s.p.pattern(d + 1, RULE_EQ), [1, d + 1, d + 1])
    var still = s.p.pick(here, s.hold(system), unit)
    var inverse = s.p.call(String("linalg.inv"), [still], rule_mark(String("a"), 0), [rows, d + 1, d + 1])
    if call.output == 2:
        # the slopes S = the first d columns of the inverse: dS = -inverse d(system) S
        var slopes = s.hold(s.p.reshape(s.answer, [rows, d + 1, d]))
        var moved = s.p.matmul(inverse, s.p.matmul(s.p.sub(system, s.hold(system)), slopes))
        return stated_beside(s, s.shaped(s.p.sub(slopes, s.p.mul(moved, here)), call.out_shape))
    var known = s.hold(s.p.reshape(s.answer, [rows, d + 1, 1]))
    var target = s.p.reshape(s.p.join([q, s.p.full([rows, 1], Float32(1))], 1), [rows, d + 1, 1])
    var off = s.p.sub(target, s.p.matmul(system, known))
    var move = s.p.matmul(inverse, s.p.sub(off, s.hold(off)))
    return s.shaped(s.p.add(known, s.p.mul(move, here)), call.out_shape)
