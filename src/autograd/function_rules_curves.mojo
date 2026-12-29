# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""FITS AND CALCULUS OF INTERPOLATE AS THEIR OWN FORMULAS (lane w1106, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (d),
T4): one statement each (autograd/function_rule_state.mojo), over the functions of interpolate that have a rule.

  splrep, make_splrep, univariate_spline_fit (s = 0), interpolated_univariate_spline_fit   c in y: make_interp_spline on the
                            knots the call answered;  with interior knots t, and lsq_univariate_spline_fit: make_lsq_spline on them
  rect_bivariate_spline_fit (s = 0)    c in z: the same along the first axis, then along the second
  spline_residual, bivariate_spline_residual, sphere_bivariate_spline_residual   the sum of (w (y - s(x)))^2
  sphere_bivariate_spline_evaluate     bivariate_spline_evaluate at (theta, phi)
  barycentric_derivatives, krogh_derivatives   the interpolate function's order j for each j; in x, the order after it
  aaa_evaluate              the sum of w f / (z - s) over the sum of w / (z - s)
  rbf                       phi(|x - x_j|) A^-1 y, A the nodes' own matrix less smooth on its diagonal
  pchip_interpolator        the cubics of slopes m: the weighted harmonic mean of two chords that agree in sign, else 0
  floater_hormann_weights   +- the sum over the windows of d + 1 nodes of 1 / prod |x_i - x_m|
  ppoly_extend, bpoly_extend   the pieces side by side;   piece_coefficients, spline_coefficients, spline_coeffs,
  bivariate_spline_coeffs, spline_knots, ndbspline_fit, ndppoly_fit   the array itself, in its new layout

KNOTS ARE HELD. A fit's knots are places among its data sites: c is linear in the values at those knots, and the derivative in
the sites, which would move the knots, is refused by name. A smoothing fit (s above 0) chooses knots and a multiplier from the
data: refused.
REFUSED in words too: a z that is a support point, an x at a node of rbf's function 'linear', complex arrays, akima's slopes.

CARE: once per node, output and set of shapes; the loops are over orders and a window's nodes. State: none. Unsafe memory
operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_LE
from autograd.function_rule_state import RuleStatement
from autograd.function_rules_expr import rule_row
from autograd.function_rules_maps import _counting
from autograd.function_rules_matrix_laws import _beside
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_INT

comptime CURVES_FIRST = 20800

comptime CURVE_NAMES: StaticString = """
interpolate.splrep,interpolate.make_splrep,interpolate.univariate_spline_fit,interpolate.interpolated_univariate_spline_fit
interpolate.lsq_univariate_spline_fit,interpolate.rect_bivariate_spline_fit
interpolate.spline_residual,interpolate.bivariate_spline_residual,interpolate.sphere_bivariate_spline_residual
interpolate.sphere_bivariate_spline_evaluate,interpolate.barycentric_derivatives,interpolate.krogh_derivatives
interpolate.aaa_evaluate,interpolate.rbf,interpolate.pchip_interpolator,interpolate.floater_hormann_weights
interpolate.ppoly_extend,interpolate.bpoly_extend,interpolate.piece_coefficients,interpolate.spline_coefficients
interpolate.spline_coeffs,interpolate.bivariate_spline_coeffs,interpolate.spline_knots
interpolate.ndbspline_fit,interpolate.ndppoly_fit
"""


def fn_curves_find(name: String) raises -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    var row = String("")
    return CURVES_FIRST if rule_row(CURVE_NAMES, name, row) >= 0 else -1


def fn_curves_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if fn_curves_find(name) < 0:
        return String("")
    if name.endswith("_fit") or name.endswith("splrep"):
        return String(". Its rule serves the coefficients in the values, through the data (s=0) or on given knots, not periodic; "
                      "the knots stand at the data's own sites")
    if name == "interpolate.rbf":
        return String(". Its rule serves Euclidean distances, one value a node, and an epsilon that is given")
    return String(". Its rule serves real arrays")


def fn_curves_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]):
    """The knots a fit answered, which its coefficients are read on."""
    if call.name == "interpolate.rect_bivariate_spline_fit" and call.output == 2:
        var x = call.array("x")
        var y = call.array("y")
        if x >= 0 and y >= 0:
            outputs.append(0)
            dims.append([call.in_shapes[x].count() + call.whole("kx", 3) + 1])
            outputs.append(1)
            dims.append([call.in_shapes[y].count() + call.whole("ky", 3) + 1])
        return
    if call.output != 1:
        return
    if call.name == "interpolate.make_splrep":
        outputs.append(0)
        dims.append([call.out_shape.count() + call.whole("k", 3) + 1])
    elif call.name == "interpolate.splrep" or call.name.endswith("univariate_spline_fit"):
        outputs.append(0)  # (the coefficients are padded to the knots' length)
        dims.append([call.out_shape.count()])


def fn_curves_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    if call.complex:
        return -1
    var name = String(call.name[byte=12:])
    if name == "rect_bivariate_spline_fit":
        return _surface_fit(call, s)
    if name == "splrep" or name == "make_splrep" or name.endswith("univariate_spline_fit"):
        return _curve_fit(call, s, name)
    if name == "spline_residual":
        return _residual(call, s)
    if name == "bivariate_spline_residual":
        return _surface_residual(call, s, String("x"), String("y"), String("z"))
    if name == "sphere_bivariate_spline_residual":
        return _surface_residual(call, s, String("theta"), String("phi"), String("r"))
    if name == "sphere_bivariate_spline_evaluate":
        if call.whole("dtheta", 0) != 0 or call.whole("dphi", 0) != 0:
            return -1
        return _on_surface(call, s, String("thetai"), String("phii"), call.truth("grid", True), call.out_shape.dims())
    if name == "barycentric_derivatives" or name == "krogh_derivatives":
        return _orders(call, s, name)
    if name == "aaa_evaluate":
        return _rational(call, s)
    if name == "rbf":
        return _radial(call, s)
    if name == "pchip_interpolator":
        return _monotone(call, s)
    if name == "floater_hormann_weights":
        return _blend_weights(call, s)
    if name == "ppoly_extend" or name == "bpoly_extend":
        return _extended(call, s, name == "bpoly_extend")
    return _laid_out(call, s, name)


# ================================================================================================ steps
def _whole_value(k: Int) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_INT, Float64(k), String(""))


def _truth_value(yes: Bool) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if yes else 0.0, String(""))


def _coefficients(mut s: RuleStatement, x: Int, y: Int, t: Int, k: Int) raises -> Int:
    """The coefficients of the spline of degree k through the columns of y (n, ...) at x on the knots t."""
    var keys: List[String] = [String("x"), String("y"), String("t")]
    var made = s.call_with(String("interpolate.make_interp_spline"), keys, [x, y, t], [String("k")], [_whole_value(k)], s.p.dims(t))
    return s.part(made, 1, s.p.dims(y))


# ================================================================================================ fits
def _curve_fit(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    var x = s.arg(String("x"))
    var y = s.arg(String("y"))
    var w = s.arg(String("w"))
    var inner = s.arg(String("t"))
    if call.output != 1 or x < 0 or y < 0 or s.p.rank(y) != 1 or len(s.others) != 1 or s.wants(String("x")):
        return -1
    if (call.truth("per", False) or call.whole("task", 0) > 0 or call.at("xb") >= 0 or call.at("xe") >= 0 or call.at("bc_type") >= 0):
        return -1
    var k = call.whole("k", 3)
    var t = s.hold(s.others[0])
    var length = s.p.dim(t, 0)
    if inner >= 0:
        if name != "splrep" and name != "lsq_univariate_spline_fit":
            return -1
        # least squares on the knots answered, the given ones between the ends
        var keys: List[String] = [String("x"), String("y"), String("t")]
        var args: List[Int] = [x, y, t]
        if w >= 0:
            keys.append(String("w"))
            args.append(w)
        var n = length - k - 1
        var made = s.call_with(String("interpolate.make_lsq_spline"), keys, args, [String("k")], [_whole_value(k)], [length])
        return s.p.pad(s.part(made, 1, [n]), 0, 0, k + 1)
    # through the data: s = 0, or a function whose s that is
    if call.at("s") >= 0:
        if call.is_text("s") or call.real("s", 0.0) != 0.0:
            return -1
    elif name == "univariate_spline_fit" or (name == "splrep" and w >= 0):
        return -1  # (no s is a smoothing one there)
    if length != s.p.dim(y, 0) + k + 1:
        return -1
    var c = s.p.fit(_coefficients(s, x, y, t, k), 0, call.out_shape.count())
    # (a curve through the data is the same at any weights)
    return c if w < 0 else s.p.add(c, s.total(s.p.scale(w, Float32(0))))


def _surface_fit(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("x"))
    var y = s.arg(String("y"))
    var z = s.arg(String("z"))
    if call.output != 2 or x < 0 or y < 0 or z < 0 or s.p.rank(z) != 2 or len(s.others) != 2 or s.arg(String("bbox")) >= 0:
        return -1
    if s.wants(String("x")) or s.wants(String("y")) or (call.at("s") >= 0 and call.real("s", 0.0) != 0.0):
        return -1
    var tx = s.hold(s.others[0])
    var ty = s.hold(s.others[1])
    var first = _coefficients(s, x, z, tx, call.whole("kx", 3))
    var turned = s.p.transpose(first)
    var second = _coefficients(s, y, turned, ty, call.whole("ky", 3))
    return s.p.line(s.p.transpose(second))


# ================================================================================================ residuals
def _squares(mut s: RuleStatement, y: Int, at: Int, w: Int) raises -> Int:
    var lost = s.p.sub(y, at)
    if w >= 0:
        lost = s.p.mul(lost, w)
    return s.total(s.p.mul(lost, lost))


def _residual(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("x"))
    var y = s.arg(String("y"))
    var t = s.arg(String("t"))
    var c = s.arg(String("c"))
    if x < 0 or y < 0 or t < 0 or c < 0 or s.p.rank(c) != 1 or s.p.rank(x) != 1:
        return -1
    var k = call.whole("k", 3)
    var n = s.p.dim(t, 0) - k - 1
    if n < 1 or n > s.p.dim(c, 0):
        return -1
    var keys: List[String] = [String("t"), String("c"), String("x")]
    var kept = s.p.narrow(c, 0, 0, n)
    var at = s.call_with(String("interpolate.bspline"), keys, [t, kept, x], [String("k")], [_whole_value(k)], s.p.dims(x))
    return _squares(s, y, at, s.arg(String("w")))


def _on_surface(call: RuleCall, mut s: RuleStatement, first: String, second: String, grid: Bool, dims: List[Int]) raises -> Int:
    var x = s.arg(first)
    var y = s.arg(second)
    var tx = s.arg(String("tx"))
    var ty = s.arg(String("ty"))
    var c = s.arg(String("c"))
    if x < 0 or y < 0 or tx < 0 or ty < 0 or c < 0:
        return -1
    var keys: List[String] = [String("xi"), String("yi"), String("tx"), String("ty"), String("c")]
    var named: List[String] = [String("kx"), String("ky"), String("grid")]
    var values: List[SchemaValue] = [_whole_value(call.whole("kx", 3)), _whole_value(call.whole("ky", 3)), _truth_value(grid)]
    return s.call_with(String("interpolate.bivariate_spline_evaluate"), keys, [x, y, tx, ty, c], named, values, dims)


def _surface_residual(call: RuleCall, mut s: RuleStatement, first: String, second: String, third: String) raises -> Int:
    var z = s.arg(third)
    var x = s.arg(first)
    if z < 0 or x < 0 or s.p.rank(x) != 1 or s.p.rank(z) != 1:
        return -1
    var at = _on_surface(call, s, first, second, False, s.p.dims(x))
    if at < 0:
        return -1
    return _squares(s, z, at, s.arg(String("w")))


# ================================================================================================ polynomials and rational functions
def _orders(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    var nodes = s.arg(String("xi"))
    var values = s.arg(String("yi"))
    var x = s.arg(String("x"))
    if nodes < 0 or values < 0 or x < 0 or s.arg(String("wi")) >= 0 or call.whole("axis", 0) != 0 or s.wants(String("xi")):
        return -1
    var orders = call.out_shape.d[0]
    var one = List[Int]()
    for k in range(1, call.out_shape.ndim):  # small-loop(the answer's axes: at most 8)
        one.append(call.out_shape.d[k])
    var path = String("interpolate.barycentric_interpolate")
    if name == "krogh_derivatives":
        path = String("interpolate.krogh_interpolate")
    var keys: List[String] = [String("xi"), String("yi"), String("x")]
    var still = s.hold(x)
    var made = List[Int]()
    var last = orders + (1 if s.wants(String("x")) else 0)
    for j in range(last):  # small-loop(the orders asked for: at most the nodes)
        made.append(s.call_with(path, keys, [nodes, values, still], [String("der")], [_whole_value(j)], one))
    var wide = s.p.dims(x)
    for _ in range(s.p.rank(values) - 1):  # small-loop(the values' other axes)
        wide.append(1)
    var rows = List[Int]()
    var piece: List[Int] = [1]
    piece.extend(one.copy())
    for j in range(orders):  # small-loop(as above)
        var y = made[j]
        if last > orders:
            var places = s.p.reshape(x, wide)
            y = s.along(y, places, made[j + 1])
        rows.append(s.p.reshape(y, piece))
    return s.p.join(rows, 0)


def _rational(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var z = s.arg(String("z"))
    var nodes = s.arg(String("support_points"))
    var values = s.arg(String("support_values"))
    var w = s.arg(String("weights"))
    if z < 0 or nodes < 0 or values < 0 or w < 0 or s.p.rank(nodes) != 1 or s.p.rank(values) != 1:
        return -1
    var n = s.p.dim(nodes, 0)
    var column = s.p.reshape(z, [s.p.shapes[z].count(), 1])
    var gaps = s.p.sub(column, s.p.reshape(nodes, [1, n]))
    var parts = s.p.div(s.p.reshape(w, [1, n]), gaps)
    var above = s.p.sum(s.p.mul(parts, s.p.reshape(values, [1, n])), [1])
    var below = s.p.sum(parts, [1])
    return s.p.div(above, below)


def _radial(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var given = s.items(String("args"))
    var asked = s.items(String("xi"))
    var axes = len(given) - 1
    if axes < 1 or len(asked) != axes or call.text("mode", String("1-D")) != "1-D":
        return -1
    if call.text("norm", String("euclidean")) != "euclidean" or call.output != 0:
        return -1
    var n = s.p.shapes[given[0]].count()
    var m = s.p.shapes[asked[0]].count()
    var word = call.text("function", String("multiquadric"))
    var safe = String("where(eq(q,0),0,sqrt(where(eq(q,0),1,q)))")  # (the distance of a node from itself: 0, of slope 0)
    var form: String
    if word == "multiquadric":
        form = String("sqrt(q/(e*e)+1)")
    elif word == "inverse":
        form = String("1/sqrt(q/(e*e)+1)")
    elif word == "gaussian":
        form = String("exp(-q/(e*e))")
    elif word == "linear":
        form = safe.copy()
    elif word == "cubic":
        form = String("q*") + safe
    elif word == "quintic":
        form = String("q*q*") + safe
    elif word == "thin_plate":
        form = String("where(eq(q,0),0,0.5*q*log(where(eq(q,0),1,q)))")
    else:
        return -1
    var epsilon = 1.0
    if word == "multiquadric" or word == "inverse" or word == "gaussian":
        if call.at("epsilon") < 0 or call.is_text("epsilon") or call.real("epsilon", 0.0) == 0.0:
            return -1
        epsilon = call.real("epsilon", 1.0)
    var e = s.constant(epsilon)
    var own = -1
    var far = -1
    for k in range(axes):  # small-loop(the coordinates)
        var nodes = s.p.reshape(given[k], [n, 1])
        var across = s.p.reshape(given[k], [1, n])
        var points = s.p.reshape(asked[k], [m, 1])
        var a = s.p.sub(nodes, across)
        var b = s.p.sub(points, across)
        var a2 = s.p.mul(a, a)
        var b2 = s.p.mul(b, b)
        own = a2 if k == 0 else s.p.add(own, a2)
        far = b2 if k == 0 else s.p.add(far, b2)
    var names: List[String] = [String("q"), String("e")]
    var system = s.formula(form, names, [own, e])
    var smooth = call.real("smooth", 0.0)
    if smooth != 0.0:
        system = s.p.sub(system, s.p.scale(s.p.pattern(n, RULE_EQ), Float32(smooth)))
    var right = s.p.reshape(given[axes], [n, 1])
    var weights = s.call(String("linalg.solve"), [String("a"), String("b")], [system, right], [n, 1])
    # (a point at a node: the cone of 'linear' has no slope there, and its square root says so)
    var reached = s.formula(String("sqrt(q)") if word == "linear" else form, names, [far, e])
    return s.p.matmul(reached, weights)


def _monotone(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("x"))
    var y = s.arg(String("y"))
    if x < 0 or y < 0 or s.p.rank(y) != 1 or call.output != 0:
        return -1
    var n = s.p.dim(x, 0)
    if n < 3:
        return -1
    var h = s.p.sub(s.p.narrow(x, 0, 1, n - 1), s.p.narrow(x, 0, 0, n - 1))
    var rise = s.p.sub(s.p.narrow(y, 0, 1, n - 1), s.p.narrow(y, 0, 0, n - 1))
    var chord = s.p.div(rise, h)
    var names: List[String] = [String("h"), String("k"), String("a"), String("b")]
    var h0 = s.p.narrow(h, 0, 0, n - 2)
    var h1 = s.p.narrow(h, 0, 1, n - 2)
    var a = s.p.narrow(chord, 0, 0, n - 2)
    var b = s.p.narrow(chord, 0, 1, n - 2)
    var middle = s.formula(String("where(gt(a*b,0),3*(h+k)/((2*k+h)/where(gt(a*b,0),a,1)+(k+2*h)/where(gt(a*b,0),b,1)),0)"), names,
                           [h0, h1, a, b])
    var end = String("Q=((2*h+k)*a-h*b)/(h+k); where(gt(Q*a,0),where(lt(a*b,0)*gt(abs(Q),3*abs(a)),3*a,Q),0)")
    var left = s.formula(end, names, [s.p.narrow(h, 0, 0, 1), s.p.narrow(h, 0, 1, 1), s.p.narrow(chord, 0, 0, 1),
                                      s.p.narrow(chord, 0, 1, 1)])
    var right = s.formula(end, names, [s.p.narrow(h, 0, n - 2, 1), s.p.narrow(h, 0, n - 3, 1), s.p.narrow(chord, 0, n - 2, 1),
                                       s.p.narrow(chord, 0, n - 3, 1)])
    # a chord that is flat stands between the two forms of a slope
    var none = s.p.number(chord, Float32(0))
    var flat = s.p.compare(RULE_EQ, chord, none)
    s.refuse(flat, String("two neighbouring values are equal, where the slopes switch"))
    var slopes = s.p.join([left, middle, right], 0)
    var m0 = s.p.narrow(slopes, 0, 0, n - 1)
    var m1 = s.p.narrow(slopes, 0, 1, n - 1)
    var cubic: List[String] = [String("p"), String("q"), String("d"), String("h")]
    var row: List[Int] = [1, n - 1]
    var c0 = s.p.reshape(s.formula(String("(p+q-2*d)/(h*h)"), cubic, [m0, m1, chord, h]), row)
    var c1 = s.p.reshape(s.formula(String("(3*d-2*p-q)/h"), cubic, [m0, m1, chord, h]), row)
    var c2 = s.p.reshape(m0, row)
    var c3 = s.p.reshape(s.p.narrow(y, 0, 0, n - 1), row)
    return s.p.join([c0, c1, c2, c3], 0)


def _blend_weights(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("points"))
    if x < 0 or s.p.rank(x) != 1:
        return -1
    var n = s.p.dim(x, 0)
    var d = call.whole("d", 3)
    if d < 0 or d >= n:
        return -1
    var windows = n - d
    var total = s.p.full([n], Float32(0))
    for a in range(d + 1):  # small-loop(a window's nodes: d + 1)
        var product = s.p.full([windows], Float32(1))
        var at = s.p.narrow(x, 0, a, windows)
        for m in range(d + 1):  # small-loop(as above)
            if m != a:
                var gap = s.p.abs(s.p.sub(at, s.p.narrow(x, 0, m, windows)))
                product = s.p.mul(product, gap)
        var part = s.p.reciprocal(product)
        total = s.p.add(total, s.p.pad(part, 0, a, d - a))
    var line = _counting(s.p, n)
    var side = s.formula(String("1-2*(i-2*floor(i/2))"), [String("i")], [line])
    if d % 2 == 1:
        side = s.p.scale(side, Float32(-1))
    return s.p.mul(total, side)


# ================================================================================================ arrays in another layout
def _extended(call: RuleCall, mut s: RuleStatement, bernstein: Bool) raises -> Int:
    var c = s.arg(String("c"))
    var x = s.arg(String("x"))
    var c_new = s.arg(String("c_new"))
    var x_new = s.arg(String("x_new"))
    if c < 0 or x < 0 or c_new < 0 or x_new < 0 or call.output > 1:
        return -1
    var a = x
    var b = x_new
    var axis = 0
    if call.output == 0:
        a = c
        b = c_new
        axis = 1
        var k = max(s.p.dim(a, 0), s.p.dim(b, 0))
        if s.p.dim(a, 0) != s.p.dim(b, 0) and bernstein:
            return -1  # (a piece raised to another degree is another sum of its coefficients)
        a = s.p.pad(a, 0, k - s.p.dim(a, 0), 0)
        b = s.p.pad(b, 0, k - s.p.dim(b, 0), 0)
    # the new pieces stand on the right where their first breakpoint is beyond the first one there is, in the order the
    # breakpoints run in (they may descend)
    var old = s.p.narrow(x, 0, 0, 1)
    var new = s.p.narrow(x_new, 0, 0, 1)
    var rising = s.p.compare(RULE_LE, old, s.p.narrow(x, 0, 1, 1))
    var starts = s.p.pick(rising, s.p.compare(RULE_LE, old, new), s.p.compare(RULE_LE, new, old))
    var one = s.p.reshape(s.hold(starts), List[Int](length=s.p.rank(a), fill=1))
    var after = s.p.join([a, b], axis)
    var before = s.p.join([b, a], axis)
    return _beside(s, s.p.pick(one, after, before))  # (the coefficients do not move with the breakpoints, nor these with those)


def _laid_out(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    if name == "spline_knots":
        var t = s.arg(String("t"))
        if t < 0 or s.p.rank(t) != 1:
            return -1
        return s.p.narrow(t, 0, call.whole("k", 3), call.out_shape.count())
    var c = s.arg(String("c"))
    if name == "spline_coeffs" or name == "bivariate_spline_coeffs":
        if c < 0 or s.p.rank(c) != call.out_shape.ndim:
            return -1
        return _beside(s, s.p.narrow(c, 0, 0, call.out_shape.d[0]))
    var of_c = 1 if name == "spline_coefficients" or name == "ndbspline_fit" else 0
    if call.output != of_c:
        # (the breakpoints of one curve come back as they are; several axes' as rows filled up with NaN)
        var kept = -1
        if name == "piece_coefficients" and call.output == 1:
            kept = s.arg(String("x"))
        elif name == "spline_coefficients" and call.output == 0:
            kept = s.arg(String("t"))
        return -1 if kept < 0 else _beside(s, kept)
    if c < 0:
        return -1
    if name == "ndbspline_fit" or name == "ndppoly_fit":
        return _beside(s, c)
    var axis = call.whole("axis", 0)
    var rank = s.p.rank(c)
    if axis < 0:
        axis += rank
    var moved = 2 if name == "piece_coefficients" else 1
    if axis < 0 or axis + moved > rank:
        return -1
    if axis == 0:
        return _beside(s, c)
    var order = List[Int]()
    for k in range(moved):  # small-loop(the axes that come first)
        order.append(axis + k)
    for k in range(rank):  # small-loop(the array's axes: at most 8)
        if k < axis or k >= axis + moved:
            order.append(k)
    return _beside(s, s.p.permute(c, order))
