# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SURFACES, THE FUNCTIONS (lane w806, 2026-12-23): bisplrep and bisplev, and what scipy.interpolate's bivariate classes and
their three spherical ones (_fitpack2.py) make and answer. Each checks its request in scipy's words
(interpolate/admit.mojo); the fits are interpolate/surface_run.mojo's, the values interpolate/tensor_run.mojo's.

A SURFACE is (tx, ty, c, kx, ky): the knots of both axes, the (len(tx) - kx - 1)(len(ty) - ky - 1) coefficients row by row,
the degrees. One on a sphere has the angle from the pole (theta, 0 .. pi) as its first axis and the longitude (phi) as its
second, whose knots go once around. Outside its domain a surface has the value at the nearest place of it, as FITPACK's.
No state."""
from core.d64_words import D64_ZERO, dadd, ddiv, dmul, dsqrt, dsub, dv, dw
from core.device_lent import LentAnswers
from core.fn_entry_kit import FN_F64, FN_I64, FnF64Ptr, FnIntPtr, FnResult
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_RUNTIME, MEMBER_NOTICE_CATEGORY_USER
from interpolate.admit import (
    Asked, Held, IP_P, InterpArray, Middle, ORDER_BROKEN, ORDER_FALLS, ORDER_RISES, ip_ends, ip_field, ip_fields, ip_finite, ip_line, ip_needed,
    ip_one, ip_order, ip_outside, ip_product, ip_ran_on_cpu, ip_write,
)
from interpolate.curve_run import close_ring, curves_through
from interpolate.places import Places, axes_lent, axes_words, ip_ended, ip_words_there, lay_axes
from interpolate.run import InterpRun
from interpolate.spline_entry import _put_int, places_differentiable
from interpolate.spline_run import not_a_knot, spline_through
from interpolate.surface_cells import POLE_FLAT, POLE_SMOOTH, POLE_VALUE, mean_rest, mean_step
from interpolate.surface_run import (
    Ball, Points, Surface, SurfaceFit, cosine_and_sine, least_surface, smooth_grid, smooth_surface,
)
from interpolate.tensor_run import spline_partial, tensor_miss, tensor_values
from interpolate.words import (
    IC_BALL_GRID, IC_FOLD, IC_KNOTS, KNOTS_BETWEEN, IC_MASS, IC_MASS_ROW, IC_MEAN_PART, IC_MEAN_REST, IP_RUN, InterpArgs, OUT_EDGE,
)

comptime _INF = Float64(1.7976931348623157e308)  # above it: infinite
comptime _PI = Float64(3.141592653589793)
comptime _TURN = Float64(6.283185307179586)

comptime _FULL = ": the required storage space exceeds the available storage space: nxest or nyest too small, or s too small. The weighted least-squares spline corresponds to the current set of knots."
comptime _MANY = ": no more knots can be added because the number of b-spline coefficients (nx-kx-1)*(ny-ky-1) already exceeds the number of data points m: either s or m too small. The weighted least-squares spline corresponds to the current set of knots."
comptime _NEAR = ": no more knots can be added because the additional knot would (quasi) coincide with an old one: s too small or too large a weight to an inaccurate data point. The weighted least-squares spline corresponds to the current set of knots."


comptime _LONG = ": the maximal number of iterations allowed for finding a smoothing spline with fp=s has been reached: s too small. Weighted sum of squared residuals does not satisfy abs(fp-s)/s < tol."


def _flag_text(flag: Int) -> String:
    """scipy's words for FITPACK's flag."""
    if flag == 1:
        return String(_FULL)
    if flag == 3:
        return String(_LONG)
    return String(_MANY) if flag == 4 else String(_NEAR)


def _undetermined(flag: Int, where: String) raises:
    if flag < 0:
        raise Error("LinAlgError: " + where + ": the normal equations of the surface could not be solved: the data or their "
                    + "weights leave the range of float64")


# ---------------------------------------------------------------- the data


def _checked(array: InterpArray, where: String, name: String) raises:
    ip_needed(array, where, name)
    ip_finite(array, "ValueError: " + where + ": " + name + " must be finite")


def _flat(array: InterpArray, where: String, name: String) raises -> List[Float64]:
    _checked(array, where, name)
    return array.numbers()


def _weights_of(array: InterpArray, m: Int, where: String, text: String) raises -> List[Float64]:
    if not array.given:
        return List[Float64](length=m, fill=1.0)
    if array.count() != m:
        raise Error(text)
    var w = _flat(array, where, String("w"))
    var some = False
    for j in range(m):  # admission: the weights
        if not (w[j] >= 0.0):
            raise Error("ValueError: w should be positive")
        some = some or w[j] > 0.0
    if not some:
        raise Error("ValueError: " + where + ": every weight is 0")
    return w^


def _range_of(x: List[Float64], mut low: Float64, mut high: Float64):
    low = x[0]
    high = x[0]
    for j in range(1, len(x)):  # admission: one pass over the points
        low = min(low, x[j])
        high = max(high, x[j])


def _box_checked(x: List[Float64], low: Float64, high: Float64, where: String, name: String) raises:
    var least = 0.0
    var most = 0.0
    _range_of(x, least, most)
    _box_holds(least, most, low, high, where, name)


def _box_holds(least: Float64, most: Float64, low: Float64, high: Float64, where: String, name: String) raises:
    if not (low <= least and high >= most and low < high and high - low <= _INF):
        raise Error("ValueError: " + where + ": the interval [" + String(low) + ", " + String(high) + "] of " + name
                    + " must hold every point and have a length")


def _ends(low: Float64, high: Float64, k: Int, inner: List[Float64]) -> List[Float64]:
    """The knots of an axis: the ends k + 1 times and those inside."""
    var t = List[Float64](length=k + 1, fill=low)
    t.extend(inner.copy())
    t.extend(List[Float64](length=k + 1, fill=high))
    return t^


def _inside(array: InterpArray, low: Float64, high: Float64, where: String, name: String) raises -> List[Float64]:
    """Interior knots, checked."""
    var t = ip_line(array, where, name)
    if (len(t) > 0 and not (t[0] > low and t[len(t) - 1] < high)) or ip_order(t) != ORDER_RISES:
        raise Error("ValueError: " + where + ": the interior knots " + name + " must ascend strictly between "
                    + String(low) + " and " + String(high))
    return t^


def _surface_fields(residual: Bool) -> FnResult:
    var names: List[String] = [String("tx"), String("ty"), String("c"), String("kx"), String("ky")]
    var kinds: List[Int] = [FN_F64, FN_F64, FN_F64, FN_I64, FN_I64]
    if residual:
        names.append(String("fp"))
        kinds.append(FN_F64)
    return FnResult(names^, kinds^)


def _answer[DEVICE: Bool](mut made: Surface[DEVICE], kx: Int, ky: Int, residual: Bool, stays: Bool) raises -> FnResult:
    """The surface's fields; `stays`: the coefficients on the device."""
    var fields = _surface_fields(residual)
    var kept = LentAnswers(stays)
    ip_write(fields, 0, made.tx, ip_one(len(made.tx)))
    ip_write(fields, 1, made.ty, ip_one(len(made.ty)))
    made.c.write(kept, fields, 2, ip_one(made.c.count))
    _put_int(fields, 3, kx)
    _put_int(fields, 4, ky)
    if residual:
        ip_write(fields, 5, List[Float64](length=1, fill=made.fp), List[Int]())
    kept.give(fields)
    return fields^


def _root_words(m: Float64) -> Int:
    """The whole part of a root."""
    return Int(dv(dsqrt(dw(m))))


def fn_bisplrep[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """bisplrep(x, y, z, w, xb, xe, yb, ye, kx, ky, task, s, eps, tx, ty, nxest, nyest). Arrays x, y, z, w, tx, ty. 0 kx, 1 ky, 2
    the task, 3 whether s is given, 4 .. 7 whether xb, xe, yb and ye are, 8 and 9 nxest, 10 and 11 nyest (given, value);
    floats s, xb, xe, yb, ye, eps."""
    var where = String("mojolearn.interpolate.bisplrep")
    var x = _flat(InterpArray(a, q, 0), where, String("x"))
    var y = _flat(InterpArray(a, q, 1), where, String("y"))
    var z = InterpArray(a, q, 2)
    _checked(z, where, String("z"))
    var m = len(x)
    if len(y) != m or z.count() != m:
        raise Error("TypeError: len(x)==len(y)==len(z) must hold.")
    var w = _weights_of(InterpArray(a, q, 3), m, where, "TypeError: len(w)=" + String(InterpArray(a, q, 3).count())
                        + " is not equal to m=" + String(m))
    var kx = q[unsafe_offset=IP_P]
    var ky = q[unsafe_offset=IP_P + 1]
    var task = q[unsafe_offset=IP_P + 2]
    if kx < 1 or kx > 5 or ky < 1 or ky > 5:
        raise Error("TypeError: Given degree of the spline (kx,ky=" + String(kx) + "," + String(ky)
                    + ") is not supported. (1<=k<=5)")
    if m < (kx + 1) * (ky + 1):
        raise Error("TypeError: m >= (kx+1)(ky+1) must hold")
    var eps = f[unsafe_offset=5]
    if not (eps > 0.0 and eps < 1.0):
        raise Error("ValueError: eps should be between (0, 1)")
    var low_x = 0.0
    var high_x = 0.0
    var low_y = 0.0
    var high_y = 0.0
    _range_of(x, low_x, high_x)
    _range_of(y, low_y, high_y)
    low_x = f[unsafe_offset=1] if q[unsafe_offset=IP_P + 4] != 0 else low_x
    high_x = f[unsafe_offset=2] if q[unsafe_offset=IP_P + 5] != 0 else high_x
    low_y = f[unsafe_offset=3] if q[unsafe_offset=IP_P + 6] != 0 else low_y
    high_y = f[unsafe_offset=4] if q[unsafe_offset=IP_P + 7] != 0 else high_y
    _box_checked(x, low_x, high_x, where, String("x"))
    _box_checked(y, low_y, high_y, where, String("y"))
    var s = f[unsafe_offset=0] if q[unsafe_offset=IP_P + 3] != 0 else Float64(m) - dv(dsqrt(dw(Float64(2 * m))))
    if not (s >= 0.0):
        raise Error("ValueError: s should be s >= 0.0")
    var given_x = InterpArray(a, q, 4)
    var given_y = InterpArray(a, q, 5)
    var tx = _ends(low_x, high_x, kx, List[Float64]())
    var ty = _ends(low_y, high_y, ky, List[Float64]())
    if task != 0:
        if not given_x.given:
            raise Error("TypeError: Knots_x must be given for task=" + String(task))
        if not given_y.given:
            raise Error("TypeError: Knots_y must be given for task=" + String(task))
        tx = _whole_knots(given_x, kx, low_x, high_x, where, String("tx"))
        ty = _whole_knots(given_y, ky, low_y, high_y, where, String("ty"))
    elif given_x.given or given_y.given:
        raise Error("ValueError: " + where + ": tx and ty go with task=-1 (the surface on these knots) or task=1 (the search goes "
                    + "on from them)")
    var points = Points(x^, y^, z, w^)
    var made: Surface[DEVICE]
    if task == -1:
        made = least_surface[DEVICE](points^, Ball(False), tx^, ty^, kx, ky, eps)
    else:
        var root = _root_words(Float64(m) / 2.0)
        if s == 0.0:
            root = _root_words(3.0 * Float64(m))
        var most_x = max(q[unsafe_offset=IP_P + 9] if q[unsafe_offset=IP_P + 8] != 0 else kx + root, 2 * kx + 3)
        var most_y = max(q[unsafe_offset=IP_P + 11] if q[unsafe_offset=IP_P + 10] != 0 else ky + root, 2 * ky + 3)
        var fit = SurfaceFit[DEVICE](points^, Ball(False), kx, ky, eps)
        made = smooth_surface(fit, tx^, ty^, s, most_x, most_y)
    _undetermined(made.flag, where)
    var fields = _answer(made, kx, ky, True, z.lent)
    if made.flag > 0:
        fields.notice(MEMBER_NOTICE_CATEGORY_RUNTIME, where + _flag_text(made.flag) + " kx,ky=" + String(kx) + "," + String(ky)
                      + " nx,ny=" + String(len(made.tx)) + "," + String(len(made.ty)) + " m=" + String(m) + " fp="
                      + String(made.fp) + " s=" + String(s))
    return fields^


def _whole_knots(array: InterpArray, k: Int, low: Float64, high: Float64, where: String, name: String) raises -> List[Float64]:
    """bisplrep's tx or ty: every knot of the axis, of which those inside count (the ends are the interval's)."""
    var t = ip_line(array, where, name)
    if len(t) < 2 * k + 2:
        raise Error("TypeError: There must be at least 2*k+2 knots " + name)
    var inner = List[Float64](capacity=len(t))
    for i in range(k + 1, len(t) - k - 1):  # admission: the knots inside
        if not (t[i] > (inner[len(inner) - 1] if len(inner) > 0 else low) and t[i] < high):
            raise Error("ValueError: " + where + ": the knots " + name + " must ascend strictly inside the interval")
        inner.append(t[i])
    return _ends(low, high, k, inner)


def _bbox(array: InterpArray, where: String, mut box: List[Float64]) raises:
    """scipy's bbox over the ends the data give: a NaN leaves one as it is."""
    if not array.given:
        return
    if array.count() != 4:
        raise Error("ValueError: bbox shape should be (4,)")
    var given = array.numbers()
    for e in range(4):  # small-loop(the four ends)
        if given[e] == given[e]:
            box[e] = given[e]


def _scattered(a: FnIntPtr, q: FnIntPtr, kx: Int, ky: Int, weights: Int, eps: Float64, where: String) raises -> Points:
    """scipy's checks of a bivariate class's x, y, z and w."""
    var x = _flat(InterpArray(a, q, 0), where, String("x"))
    var y = _flat(InterpArray(a, q, 1), where, String("y"))
    var z = InterpArray(a, q, 2)
    _checked(z, where, String("z"))
    if len(y) != len(x) or z.count() != len(x):
        raise Error("ValueError: x, y, and z should have a same length")
    if kx < 1 or kx > 5 or ky < 1 or ky > 5:
        raise Error("ValueError: " + where + ": kx and ky should be from 1 to 5")
    var w = _weights_of(InterpArray(a, q, weights), len(x), where, String("ValueError: x, y, z, and w should have a same length"))
    if not (eps > 0.0 and eps < 1.0):
        raise Error("ValueError: eps should be between (0, 1)")
    if len(x) < (kx + 1) * (ky + 1):
        raise Error("ValueError: The length of x, y and z should be at least (kx+1) * (ky+1)")
    return Points(x^, y^, z, w^)


def _warned(mut fields: FnResult, flag: Int, where: String):
    if flag > 0:
        fields.notice(MEMBER_NOTICE_CATEGORY_USER, where + _flag_text(flag))


def fn_smooth_bivariate[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """smooth_bivariate_spline_fit(x, y, z, w, bbox, kx, ky, s, eps). Arrays x, y, z, w, bbox; 0 kx, 1 ky, 2 whether s is given;
    floats s, eps."""
    var where = String("mojolearn.interpolate.SmoothBivariateSpline")
    var kx = q[unsafe_offset=IP_P]
    var ky = q[unsafe_offset=IP_P + 1]
    var points = _scattered(a, q, kx, ky, 3, f[unsafe_offset=1], where)
    var m = len(points.x)
    var s = f[unsafe_offset=0] if q[unsafe_offset=IP_P + 2] != 0 else Float64(m)
    if not (s >= 0.0):
        raise Error("ValueError: s should be s >= 0.0")
    var box = List[Float64](length=4, fill=0.0)
    var low = 0.0
    var high = 0.0
    _range_of(points.x, low, high)
    box[0] = low
    box[1] = high
    _range_of(points.y, low, high)
    box[2] = low
    box[3] = high
    _bbox(InterpArray(a, q, 4), where, box)
    _box_checked(points.x, box[0], box[1], where, String("x"))
    _box_checked(points.y, box[2], box[3], where, String("y"))
    var root = _root_words(Float64(m) / 2.0)
    var stays = points.there.lent
    var fit = SurfaceFit[DEVICE](points^, Ball(False), kx, ky, f[unsafe_offset=1])
    var none = List[Float64]()
    var made = smooth_surface(fit, _ends(box[0], box[1], kx, none), _ends(box[2], box[3], ky, none), s,
                              max(kx + 1 + root, 2 * (kx + 1)), max(ky + 1 + root, 2 * (ky + 1)))
    _undetermined(made.flag, where)
    var fields = _answer(made, kx, ky, False, stays)
    _warned(fields, made.flag, where)
    return fields^


def _data_end(end: Float64, knots: List[Float64], lower: Bool) -> Float64:
    """scipy's end of a least-squares surface's axis: the data's, or, where a knot stands there or beyond, a mean knot gap
    past that one."""
    var n = len(knots)
    if n == 0:
        return end
    var gap = dv(ddiv(dsub(dw(knots[n - 1]), dw(knots[0])), dw(Float64(n))))
    if lower:
        return end if knots[0] > end else knots[0] - gap
    return end if knots[n - 1] < end else knots[n - 1] + gap


def fn_lsq_bivariate[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """lsq_bivariate_spline_fit(x, y, z, tx, ty, w, bbox, kx, ky, eps). Arrays x, y, z, tx, ty, w, bbox; 0 kx, 1 ky; float 0
    eps."""
    var where = String("mojolearn.interpolate.LSQBivariateSpline")
    var kx = q[unsafe_offset=IP_P]
    var ky = q[unsafe_offset=IP_P + 1]
    var points = _scattered(a, q, kx, ky, 5, f[unsafe_offset=0], where)
    var inner_x = ip_line(InterpArray(a, q, 3), where, String("tx"))
    var inner_y = ip_line(InterpArray(a, q, 4), where, String("ty"))
    var box = List[Float64](length=4, fill=0.0)
    var low = 0.0
    var high = 0.0
    _range_of(points.x, low, high)
    box[0] = _data_end(low, inner_x, True)
    box[1] = _data_end(high, inner_x, False)
    _range_of(points.y, low, high)
    box[2] = _data_end(low, inner_y, True)
    box[3] = _data_end(high, inner_y, False)
    _bbox(InterpArray(a, q, 6), where, box)
    _box_checked(points.x, box[0], box[1], where, String("x"))
    _box_checked(points.y, box[2], box[3], where, String("y"))
    inner_x = _inside(InterpArray(a, q, 3), box[0], box[1], where, String("tx"))
    inner_y = _inside(InterpArray(a, q, 4), box[2], box[3], where, String("ty"))
    var stays = points.there.lent
    var made = least_surface[DEVICE](points^, Ball(False), _ends(box[0], box[1], kx, inner_x),
                                     _ends(box[2], box[3], ky, inner_y), kx, ky, f[unsafe_offset=0])
    _undetermined(made.flag, where)
    return _answer(made, kx, ky, False, stays)


def fn_rect_bivariate[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """rect_bivariate_spline_fit(x, y, z, bbox, kx, ky, s, maxit). Arrays x, y, z, bbox; 0 kx, 1 ky, 2 maxit; float 0 s."""
    var where = String("mojolearn.interpolate.RectBivariateSpline")
    var places = List[Places]()  # x and y
    for e in range(2):  # small-loop(the two axes)
        var given = InterpArray(a, q, e)
        var name = String("x") if e == 0 else String("y")
        ip_needed(given, where, name)
        places.append(Places(InterpArray(given.address, ip_one(given.count()), given.lent), where, name))
        if places[e].state == ORDER_BROKEN:
            raise Error("ValueError: " + where + ": " + name + " must be finite")
    var z = InterpArray(a, q, 2)
    ip_needed(z, where, String("z"))
    var kx = q[unsafe_offset=IP_P]
    var ky = q[unsafe_offset=IP_P + 1]
    if places[0].n == 0 or places[0].state != ORDER_RISES:
        raise Error("ValueError: x must be strictly increasing")
    if places[1].n == 0 or places[1].state != ORDER_RISES:
        raise Error("ValueError: y must be strictly increasing")
    if len(z.dims) != 2 or z.dims[0] != places[0].n:
        raise Error("ValueError: x dimension of z must have same number of elements as x")
    if z.dims[1] != places[1].n:
        raise Error("ValueError: y dimension of z must have same number of elements as y")
    if not (f[unsafe_offset=0] >= 0.0):
        raise Error("ValueError: s should be s >= 0.0")
    if kx < 1 or kx > 5 or ky < 1 or ky > 5 or places[0].n <= kx or places[1].n <= ky:
        raise Error("ValueError: " + where + ": kx and ky are from 1 to 5, and each axis needs more places than its degree")
    if q[unsafe_offset=IP_P + 2] < 1:
        raise Error("ValueError: " + where + ": maxit must be at least 1")
    _checked(z, where, String("z"))
    var box: List[Float64] = [places[0].low, places[0].high, places[1].low, places[1].high]
    _bbox(InterpArray(a, q, 3), where, box)
    _box_holds(places[0].low, places[0].high, box[0], box[1], where, String("x"))
    _box_holds(places[1].low, places[1].high, box[2], box[3], where, String("y"))
    if f[unsafe_offset=0] == 0.0 and (z.lent or axes_lent(places)):
        return _grid_there[DEVICE](places, z, kx, ky, box, where)
    var x = places[0].home()  # (the rounds of knots cut the axes one place after the other, on the host)
    var y = places[1].home()
    var made: Surface[DEVICE]
    if f[unsafe_offset=0] == 0.0:
        made = _grid_through[DEVICE](x, y, z, kx, ky, box)
    else:
        var none = List[Float64]()
        made = smooth_grid[DEVICE](x, y, z, kx, ky, f[unsafe_offset=0], _ends(box[0], box[1], kx, none), _ends(box[2], box[3], ky, none),
                                   q[unsafe_offset=IP_P + 2])
    _undetermined(made.flag, where)
    if made.flag > 0:
        raise Error("ValueError: " + where + _flag_text(made.flag) + (" Try increasing maxit by passing it as a keyword argument."
                    if made.flag == 3 else ""))
    var fields = _answer(made, kx, ky, False, z.lent)
    _add_field(fields, String("w"), List[Float64]())
    return fields^


def _add_field(mut fields: FnResult, name: String, values: List[Float64]) raises:
    """One more float64 field, a vector."""
    var which = fields.named(name.copy(), FN_F64)
    ip_write(fields, which, values, ip_one(len(values)))


def _grid_through[DEVICE: Bool](x: List[Float64], y: List[Float64], z: InterpArray, kx: Int, ky: Int,
                                box: List[Float64]) raises -> Surface[DEVICE]:
    """The tensor product of splines through a grid's data: through every column at once along the first axis, then through
    every row of those coefficients (interpn does the same for one degree)."""
    var mx = len(x)
    var my = len(y)
    var made = Surface[DEVICE](not_a_knot(x, kx, box[0], box[1]), not_a_knot(y, ky, box[2], box[3]))
    var tx_at = mx
    var y_at = tx_at + len(made.tx)
    var ty_at = y_at + my
    var z_at = ty_at + len(made.ty)
    var half_at = z_at + mx * my
    var c_at = half_at + mx * my
    var run = InterpRun[DEVICE](c_at + mx * my)
    run.put(0, x.copy())
    run.put(tx_at, made.tx.copy())
    run.put(y_at, y.copy())
    run.put(ty_at, made.ty.copy())
    run.load(z_at, z.address, mx * my, z.lent)
    if not (spline_through(run, 0, tx_at, z_at, half_at, kx, mx, 1, my)
            and spline_through(run, y_at, ty_at, half_at, c_at, ky, my, mx, 1)):
        raise Error("LinAlgError: Colocation matrix is singular.")
    made.c = Held[DEVICE](run^, c_at, mx * my)
    return made^


def _grid_there[DEVICE: Bool](places: List[Places], z: InterpArray, kx: Int, ky: Int, box: List[Float64],
                              where: String) raises -> FnResult:
    """`fn_rect_bivariate`'s answer at s = 0 where the data or an axis's places lie on the device: `_grid_through`'s launches,
    the knots made there too."""
    var mx = places[0].n
    var my = places[1].n
    var tx_at = mx
    var y_at = tx_at + mx + kx + 1
    var ty_at = y_at + my
    var ends_at = ty_at + my + ky + 1
    var z_at = ends_at + 4
    var half_at = z_at + mx * my
    var c_at = half_at + mx * my
    var run = InterpRun[DEVICE](c_at + mx * my)
    run.load(0, places[0].array().address, mx, places[0].lent)
    run.load(y_at, places[1].array().address, my, places[1].lent)
    run.put(ends_at, box.copy())
    run.run[IC_KNOTS](mx + kx + 1, 4, InterpArgs(0, tx_at, ends_at, ends_at + 1, mx, kx, KNOTS_BETWEEN))
    run.run[IC_KNOTS](my + ky + 1, 4, InterpArgs(y_at, ty_at, ends_at + 2, ends_at + 3, my, ky, KNOTS_BETWEEN))
    run.load(z_at, z.address, mx * my, z.lent)
    if not (spline_through(run, 0, tx_at, z_at, half_at, kx, mx, 1, my)
            and spline_through(run, y_at, ty_at, half_at, c_at, ky, my, mx, 1)):
        raise Error("LinAlgError: Colocation matrix is singular.")
    var fields = _surface_fields(False)
    var kept = LentAnswers(True)
    run.take(tx_at, mx + kx + 1, kept.alloc(fields, 0, ip_one(mx + kx + 1)), True)
    run.take(ty_at, my + ky + 1, kept.alloc(fields, 1, ip_one(my + ky + 1)), True)
    run.take(c_at, mx * my, kept.alloc(fields, 2, ip_one(mx * my)), True)
    run.finish()
    _ = len(places)  # read through its addresses above
    _put_int(fields, 3, kx)
    _put_int(fields, 4, ky)
    kept.give(fields)
    _add_field(fields, String("w"), List[Float64]())
    return fields^


# ---------------------------------------------------------------- on a sphere


def _on_sphere(a: FnIntPtr, q: FnIntPtr, weights: Int, eps: Float64, where: String) raises -> Points:
    """scipy's checks of theta, phi, r and w."""
    var theta = _flat(InterpArray(a, q, 0), where, String("theta"))
    var phi = _flat(InterpArray(a, q, 1), where, String("phi"))
    var r = InterpArray(a, q, 2)
    _checked(r, where, String("r"))
    var m = len(theta)
    if len(phi) != m or r.count() != m:
        raise Error("ValueError: " + where + ": theta, phi and r should have a same length")
    if m < 2:
        raise Error("ValueError: " + where + ": at least 2 points are needed")
    for j in range(m):  # admission: the points' places
        if theta[j] < 0.0 or theta[j] > _PI:
            raise Error("ValueError: theta should be between [0, pi]")
        if phi[j] < 0.0 or phi[j] > _TURN:
            raise Error("ValueError: phi should be between [0, 2pi]")
    var w = _weights_of(InterpArray(a, q, weights), m, where, String("ValueError: theta, phi, r, and w should have a same length"))
    if not (eps > 0.0 and eps < 1.0):
        raise Error("ValueError: eps should be between (0, 1)")
    return Points(theta^, phi^, r, w^)


def _around(low: Float64, inner: List[Float64]) -> List[Float64]:
    """The knots of the longitude from `low` once around, those inside given."""
    var t = _ends(low, low + _TURN, 3, inner)
    close_ring(t, 3, low, low + _TURN)
    return t^


def fn_smooth_sphere[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """smooth_sphere_bivariate_spline_fit(theta, phi, r, w, s, eps). Arrays theta, phi, r, w; floats s, eps."""
    var where = String("mojolearn.interpolate.SmoothSphereBivariateSpline")
    var s = f[unsafe_offset=0]
    if not (s >= 0.0):
        raise Error("ValueError: s should be positive")
    var points = _on_sphere(a, q, 3, f[unsafe_offset=1], where)
    var m = len(points.x)
    var stays = points.there.lent
    var made = _constant_sphere[DEVICE](points)
    if not (made.fp <= s):
        var root = 8 + _root_words(Float64(m) / 2.0)
        var fit = SurfaceFit[DEVICE](points^, Ball(True), 3, 3, f[unsafe_offset=1])
        var middle = List[Float64](length=1, fill=_PI)
        made = smooth_surface(fit, _ends(0.0, _PI, 3, List[Float64]()), _around(0.0, middle), s, root, max(root, 9))
    _undetermined(made.flag, where)
    if made.flag > 0:
        raise Error("ValueError: " + where + _flag_text(made.flag))
    return _answer(made, 3, 3, False, stays)


def _constant_sphere[DEVICE: Bool](points: Points) raises -> Surface[DEVICE]:
    """The weighted mean everywhere, and what it leaves: two passes over the data, each in blocks of IP_RUN points whose sums
    are then added in order, on every column (interpolate/surface_cells.mojo `mean_step`, `mean_rest`). Data on the host are
    summed there, lent data by a launch a pass, the blocks' sums coming home (lane w912a: r was unmarked and came home whole)."""
    var m = len(points.x)
    var blocks = (m + IP_RUN - 1) // IP_RUN
    var sums_at = 2 * m
    var left_at = sums_at + 2 * blocks
    var there = List[InterpRun[DEVICE]]()
    var sums: List[Float64]
    if points.there.lent:
        there.append(InterpRun[DEVICE](left_at + blocks + 1))
        there[0].load(0, points.there.address, m, True)
        there[0].put(m, points.w.copy())
        there[0].run[IC_MEAN_PART](blocks, 4 * IP_RUN, InterpArgs(0, m, sums_at, 0, m))
        sums = there[0].values(sums_at, 2 * blocks)
    else:
        sums = List[Float64](capacity=2 * blocks)
        for b in range(blocks):  # admission: one pass over the points
            var part_over = D64_ZERO
            var part_under = D64_ZERO
            for j in range(b * IP_RUN, min((b + 1) * IP_RUN, m)):
                mean_step(dw(points.z[j]), dw(points.w[j]), part_over, part_under)
            sums.append(dv(part_over))
            sums.append(dv(part_under))
    var over = 0.0
    var under = 0.0
    for b in range(blocks):  # small-loop(two words a block)
        over += sums[2 * b]
        under += sums[2 * b + 1]
    var mean = dv(ddiv(dw(over), dw(under)))
    var made = Surface[DEVICE](_ends(0.0, _PI, 3, List[Float64]()), _ends(0.0, _TURN, 3, List[Float64]()))
    if points.there.lent:
        there[0].put(left_at + blocks, List[Float64](length=1, fill=mean))
        there[0].run[IC_MEAN_REST](blocks, 4 * IP_RUN, InterpArgs(0, m, left_at, left_at + blocks, m))
        var left = there[0].values(left_at, blocks)
        for b in range(blocks):  # small-loop(a word a block)
            made.fp += left[b]
    else:
        for b in range(blocks):  # admission: one pass over the points
            var part = D64_ZERO
            for j in range(b * IP_RUN, min((b + 1) * IP_RUN, m)):
                part = dadd(part, mean_rest(dw(points.z[j]), dw(points.w[j]), dw(mean)))
            made.fp += dv(part)
    made.c = Held[DEVICE](List[Float64](length=16, fill=mean))
    return made^


def fn_lsq_sphere[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """lsq_sphere_bivariate_spline_fit(theta, phi, r, tt, tp, w, eps). Arrays theta, phi, r, tt, tp, w; float 0 eps."""
    var where = String("mojolearn.interpolate.LSQSphereBivariateSpline")
    var points = _on_sphere(a, q, 5, f[unsafe_offset=0], where)
    var tt = ip_line(InterpArray(a, q, 3), where, String("tt"))
    var tp = ip_line(InterpArray(a, q, 4), where, String("tp"))
    for i in range(len(tt)):  # admission: the knots
        if not (tt[i] > 0.0 and tt[i] < _PI):
            raise Error("ValueError: tt should be between (0, pi)")
    for i in range(len(tp)):  # admission: the knots
        if not (tp[i] > 0.0 and tp[i] < _TURN):
            raise Error("ValueError: tp should be between (0, 2pi)")
    if len(tp) == 0 or ip_order(tt) != ORDER_RISES or ip_order(tp) != ORDER_RISES:
        raise Error("ValueError: " + where + ": tt and tp must be strictly increasing, and tp hold one knot at least")
    var stays = points.there.lent
    var made = least_surface[DEVICE](points^, Ball(True), _ends(0.0, _PI, 3, tt), _around(0.0, tp), 3, 3, f[unsafe_offset=0])
    _undetermined(made.flag, where)
    return _answer(made, 3, 3, False, stays)


def fn_rect_sphere[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """rect_sphere_bivariate_spline_fit(u, v, r, s, pole_continuity, pole_values, pole_exact, pole_flat). Arrays u, v, r, then
    two numbers each (one stands for both poles; the values' NaN for none): 3 the continuity, 4 the values, 5 whether
    they are exact, 6 whether the poles are flat; float 0 s."""
    var where = String("mojolearn.interpolate.RectSphereBivariateSpline")
    var u = _flat(InterpArray(a, q, 0), where, String("u"))
    var v = _flat(InterpArray(a, q, 1), where, String("v"))
    var data = InterpArray(a, q, 2)
    ip_needed(data, where, String("r"))
    var s = f[unsafe_offset=0]
    var mu = len(u)
    var mv = len(v)
    if mu == 0 or not (u[0] > 0.0 and u[mu - 1] < _PI):
        raise Error("ValueError: u should be between (0, pi)")
    if mv == 0 or not (v[0] >= -_PI and v[0] < _PI):
        raise Error("ValueError: v[0] should be between [-pi, pi)")
    if not (v[mv - 1] <= v[0] + _TURN):
        raise Error("ValueError: v[-1] should be v[0] + 2pi or less ")
    if ip_order(u) != ORDER_RISES:
        raise Error("ValueError: u must be strictly increasing")
    if ip_order(v) != ORDER_RISES:
        raise Error("ValueError: v must be strictly increasing")
    if len(data.dims) != 2 or data.dims[0] != mu:
        raise Error("ValueError: u dimension of r must have same number of elements as u")
    if data.dims[1] != mv:
        raise Error("ValueError: v dimension of r must have same number of elements as v")
    if mv < 4 or v[mv - 1] >= v[0] + _TURN:
        raise Error("ValueError: " + where + ": v needs at least 4 places, the last one before v[0] + 2pi (that is v[0] again)")
    var smooth = _pair(InterpArray(a, q, 3), 0.0, where, String("pole_continuity"))
    var values = _pair(InterpArray(a, q, 4), dv(UInt64(0x7FF8000000000000)), where, String("pole_values"))
    var exact = _pair(InterpArray(a, q, 5), 0.0, where, String("pole_exact"))
    var flat = _pair(InterpArray(a, q, 6), 0.0, where, String("pole_flat"))
    var ball = Ball(True)
    var kinds = List[Int]()
    for e in range(2):  # small-loop(the two poles)
        if smooth[e] == 0.0 and flat[e] != 0.0:
            raise Error("ValueError: if pole_continuity is False, so must be pole_flat")
        kinds.append(POLE_VALUE if smooth[e] == 0.0 else (POLE_FLAT if flat[e] != 0.0 else POLE_SMOOTH))
    if not (s >= 0.0):
        raise Error("ValueError: s should be positive")
    ball.low = kinds[0]
    ball.high = kinds[1]
    _checked(data, where, String("r"))
    var made: Surface[DEVICE]
    if s == 0.0:
        made = _ball_through[DEVICE](u, v, data, kinds, values, where)
    else:
        # the data as points; lent ones stay there, and the poles' values are laid behind them below
        var points = Points(List[Float64](capacity=mu * mv + 2), List[Float64](capacity=mu * mv + 2), data,
                            List[Float64](length=mu * mv, fill=1.0))
        for i in range(mu):  # admission: the grid's places as points
            for j in range(mv):
                points.x.append(u[i])
                points.y.append(v[j])
        for e in range(2):  # small-loop(the two poles)
            if values[e] != values[e]:
                continue
            if exact[e] == 0.0:  # a datum like the others
                points.x.append(0.0 if e == 0 else _PI)
                points.y.append(v[0])
                points.z.append(values[e])
                points.w.append(1.0)
            elif e == 0:
                ball.low_fixed = True
                ball.low_value = values[e]
            else:
                ball.high_fixed = True
                ball.high_value = values[e]
        var over = 0
        for e in range(2):  # small-loop(the two poles)
            over += 1 if kinds[e] != POLE_VALUE else 0
        var most_u = max(mu + 6 + over, 8 + _root_words(Float64(mu) / 2.0))
        var joined = List[InterpRun[DEVICE]]()  # lent data and the poles' values (`points.z` holds those alone), one behind the other
        if data.lent and len(points.z) > 0:
            var size = len(points.x)
            joined.append(InterpRun[DEVICE](size))
            joined[0].load(0, data.address, mu * mv, True)
            joined[0].put(mu * mv, points.z.copy())
            points.there = InterpArray(joined[0].address(0), ip_one(size), True)
        var fit = SurfaceFit[DEVICE](points^, ball^, 3, 3, 1e-16)
        made = smooth_surface(fit, _ends(0.0, _PI, 3, List[Float64]()),
                              _around(v[0], List[Float64](length=1, fill=v[0] + _PI)), s, most_u, mv + 7)
        if len(joined) > 0:
            joined[0].finish()  # its words were read by the fit's launches
    _undetermined(made.flag, where)
    if made.flag > 0:
        raise Error("ValueError: " + where + _flag_text(made.flag))
    var fields = _answer(made, 3, 3, False, data.lent)
    _add_field(fields, String("theta"), u)
    _add_field(fields, String("phi"), v)
    _add_field(fields, String("w"), List[Float64]())
    return fields^


def _pair(array: InterpArray, none: Float64, where: String, name: String) raises -> List[Float64]:
    """A number for each pole, or one for both; `none` twice where nothing is given."""
    if not array.given:
        return List[Float64](length=2, fill=none)
    var numbers = array.numbers()
    if len(numbers) == 1:
        return List[Float64](length=2, fill=numbers[0])
    if len(numbers) != 2:
        raise Error("ValueError: " + where + ": " + name + " takes one value, or one for each pole")
    return numbers^


def _ring_value(ring: List[Float64], v: List[Float64], place: Float64, mut value: Float64, smooth: Bool,
                mut slope: List[Float64]):
    """What the grid's row nearest to a pole says of the pole where the caller does not: the value the row's mean (FITPACK's
    own first estimate), and (smooth) the gradient A, B for which value + place (A cos v + B sin v) is nearest to the row."""
    var n = len(ring)
    if value != value:
        var sum = 0.0
        for j in range(n):  # admission: one row of the grid
            sum += ring[j]
        value = dv(ddiv(dw(sum), dw(Float64(n))))
    if not smooth:
        return
    var cc = 0.0
    var cs = 0.0
    var ss = 0.0
    var rc = 0.0
    var rs = 0.0
    for j in range(n):  # admission: one row of the grid
        var wave = cosine_and_sine(v[j])
        var rest = dw(ring[j] - value)
        cc += dv(dmul(dw(wave[0]), dw(wave[0])))
        cs += dv(dmul(dw(wave[0]), dw(wave[1])))
        ss += dv(dmul(dw(wave[1]), dw(wave[1])))
        rc += dv(dmul(rest, dw(wave[0])))
        rs += dv(dmul(rest, dw(wave[1])))
    var over = dmul(dsub(dmul(dw(cc), dw(ss)), dmul(dw(cs), dw(cs))), dw(place))
    slope[0] = dv(ddiv(dsub(dmul(dw(rc), dw(ss)), dmul(dw(rs), dw(cs))), over))
    slope[1] = dv(ddiv(dsub(dmul(dw(rs), dw(cc)), dmul(dw(rc), dw(cs))), over))


def _ball_through[DEVICE: Bool](u: List[Float64], v: List[Float64], data: InterpArray, kinds: List[Int], given: List[Float64],
                                where: String) raises -> Surface[DEVICE]:
    """The surface through a sphere's grid: the periodic cubic spline of every row of the data, of the poles' values and (where
    they are smooth) of their gradients, then the cubic spline through each column of those coefficients with the
    gradients as its first derivatives at the ends (not-a-knot at an end without one)."""
    var mu = len(u)
    var mv = len(v)
    var sites = List[Float64](capacity=mu + 2)
    sites.append(0.0)
    sites.extend(u.copy())
    sites.append(_PI)
    var around = v.copy()
    around.append(v[0] + _TURN)
    var left = 0 if kinds[0] == POLE_VALUE else 1
    var right = 0 if kinds[1] == POLE_VALUE else 1
    # the curves of the first pass, a column each: the poles' rows and the data's in the sites' order, then the gradients
    var rows = mu + 2
    var all = rows + left + right
    # (of data on the device the poles' columns alone are made here, and their run puts the two together: IC_BALL_GRID)
    var held = 0 if data.lent else mu
    var each = all - mu + held
    var columns = List[Float64](length=(mv + 1) * each, fill=0.0)
    var ends = List[Float64]()  # lent data's first and last row
    var along = mu
    var r = ip_ends[DEVICE](data, Middle(data.dims, 0, where), ends, along)
    for j in range(mv + 1):  # admission: the grid turned, a longitude a row
        for i in range(held):
            columns[j * each + 1 + i] = r[unsafe_offset=i * mv + j % mv]
    var more = 2 + held
    for e in range(2):  # small-loop(the two poles)
        var ring = List[Float64](capacity=mv)
        var row = 0 if e == 0 else along - 1
        for j in range(mv):  # admission: the row nearest to the pole
            ring.append(r[unsafe_offset=row * mv + j])
        var value = given[e]
        var slope = List[Float64](length=2, fill=0.0)
        _ring_value(ring, v, u[0] if e == 0 else _PI - u[mu - 1], value, kinds[e] == POLE_SMOOTH, slope)
        for j in range(mv + 1):  # small-loop(the longitudes)
            columns[j * each + (0 if e == 0 else 1 + held)] = value
            if kinds[e] != POLE_VALUE:
                var wave = cosine_and_sine(v[j % mv])
                var steep = dv(dmul(dw(slope[0]), dw(wave[0]))) + dv(dmul(dw(slope[1]), dw(wave[1])))
                columns[j * each + more] = steep if e == 0 else -steep  # (theta runs into the second pole)
        more += 0 if kinds[e] == POLE_VALUE else 1
    _ = len(ends)  # read through r above
    var column_shape: List[Int] = [mv + 1, all]
    var grid = List[InterpRun[DEVICE]]()
    var curves = InterpArray(columns, column_shape.copy())
    if data.lent:
        var whole = (mv + 1) * all
        var poles_at = mu * mv
        var made_at = poles_at + (mv + 1) * each
        grid.append(InterpRun[DEVICE](made_at + whole))
        grid[0].load(0, data.address, mu * mv, True)
        grid[0].put(poles_at, columns.copy())
        grid[0].run[IC_BALL_GRID](whole, 4, InterpArgs(0, poles_at, made_at, 0, mu, all, mv, each))
        curves = InterpArray(grid[0].address(made_at), column_shape^, True)
    var ringed = curves_through[DEVICE](around, curves, 3, True, around[0], around[mv])
    _ = len(columns)  # read through its address above
    if len(grid) > 0:
        grid[0].finish()  # its words were read by the run above
    if not ringed.made:
        raise Error("LinAlgError: Colocation matrix is singular.")
    var wide = mv + 3
    # the knots: every site inside, but the first and the last one where that end has no derivative
    var inner = List[Float64](capacity=mu)
    for i in range(1 - left, mu - 1 + right):  # admission: the knots
        inner.append(u[i])
    if mu < 2 - left - right:
        raise Error("ValueError: " + where + ": u needs at least 2 places where neither pole is smooth")
    var made = Surface[DEVICE](_ends(0.0, _PI, 3, inner), ringed.t.copy())
    var order = rows + left + right
    ringed.c.turn(wide, all, DEVICE)  # the coefficients, a row a site (the run below reads them on the device)
    var t_at = rows
    var values_at = t_at + len(made.tx)
    var ones_at = values_at + all * wide
    var c_at = ones_at + 2
    var run = InterpRun[DEVICE](c_at + order * wide)
    run.put(0, sites^)
    run.put(t_at, made.tx.copy())
    ringed.c.lay(run, values_at)
    run.put(ones_at, List[Float64](length=2, fill=dv(UInt64(1))))  # the conditions' orders: first derivatives
    if not spline_through(run, 0, t_at, values_at, c_at, 3, rows, 1, wide, left, right, ones_at, values_at + rows * wide,
                          values_at + (rows + left) * wide):
        raise Error("LinAlgError: Colocation matrix is singular.")
    ringed.c.keep()  # its words were read by the run above
    made.c = Held[DEVICE](run^, c_at, order * wide)
    return made^


# ---------------------------------------------------------------- what a surface answers


struct SurfaceGiven(Movable):
    """The tx, ty, c, kx and ky of a request, checked: arrays first, first + 1, first + 2, words IP_P and IP_P + 1."""
    var knots: List[Places]
    var degrees: List[Int]
    var sizes: List[Int]
    var c: InterpArray

    def __init__(out self, a: FnIntPtr, q: FnIntPtr, first: Int, where: String) raises:
        self.knots = List[Places]()
        self.degrees = [q[unsafe_offset=IP_P], q[unsafe_offset=IP_P + 1]]
        self.sizes = List[Int]()
        self.c = InterpArray(a, q, first + 2)
        for e in range(2):  # small-loop(the two axes)
            var name = String("tx") if e == 0 else String("ty")
            var k = self.degrees[e]
            var t = Places(InterpArray(a, q, first + e), where, name, k)
            var n = t.n - k - 1
            if k < 0 or k > 5:
                raise Error("ValueError: " + where + ": a surface's degrees are from 0 to 5")
            if n < k + 1 or t.state == ORDER_FALLS or t.state == ORDER_BROKEN or not (t.low < t.high):
                raise Error("ValueError: " + where + ": " + name + " must hold at least " + String(2 * k + 2)
                            + " finite ascending knots around an interval")
            self.sizes.append(n)
            self.knots.append(t^)
        ip_needed(self.c, where, String("c"))
        if self.c.count() != self.sizes[0] * self.sizes[1]:
            raise Error("ValueError: " + where + ": the knots call for " + String(self.sizes[0] * self.sizes[1])
                        + " coefficients, c has " + String(self.c.count()))

    def lent(self) -> Bool:
        """Whether the knots of an axis or the coefficients lie on the device."""
        return self.c.lent or axes_lent(self.knots)


def _falls(places: InterpArray, where: String, name: String) raises -> Bool:
    """Whether the numbers of an array, one behind the other, do not ascend (scipy's test of a grid's places)."""
    return Places(InterpArray(places.address, ip_one(places.count()), places.lent), where, name).state == ORDER_FALLS


def _two_places(x: InterpArray, y: InterpArray, grid: Bool, mut shape: List[Int]) raises -> Asked:
    """The points x and y ask for: every pair of a grid's, or pairs that broadcast."""
    var asked = Asked(x)
    asked.parts.append(y.copy())
    if grid:
        var columns: List[Int] = [x.count(), 1]
        asked.parts[0].dims = columns^
        asked.parts[1].dims = ip_one(y.count())
    asked.settle(2)
    shape = asked.shape.copy()
    return asked^


def _values_at[DEVICE: Bool](g: SurfaceGiven, dx: Int, dy: Int, asked: Asked, shape: List[Int]) raises -> FnResult:
    """The field z of `shape`: the surface's values, or its derivatives', at the points."""
    var fields = ip_field(String("z"))
    var kept = LentAnswers(g.lent() or asked.lent())
    var dst = kept.alloc(fields, 0, shape)
    var orders: List[Int] = [dx, dy]
    tensor_values[DEVICE](g.knots, g.sizes, g.degrees, orders, List[Int](), g.c, 1, asked, OUT_EDGE, dst, kept.there)
    kept.give(fields)
    return fields^


def fn_bisplev[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """bisplev(x, y, tx, ty, c, kx, ky, dx, dy). Arrays x, y, tx, ty, c; 0 kx, 1 ky, 2 dx, 3 dy. scipy's shape: a grid's without
    an axis of one place."""
    var where = String("mojolearn.interpolate.bisplev")
    var g = SurfaceGiven(a, q, 2, where)
    var x = InterpArray(a, q, 0)
    var y = InterpArray(a, q, 1)
    ip_needed(x, where, String("x"))
    ip_needed(y, where, String("y"))
    var dx = q[unsafe_offset=IP_P + 2]
    var dy = q[unsafe_offset=IP_P + 3]
    if dx < 0 or dx >= g.degrees[0]:
        raise Error("ValueError: 0 <= dx = " + String(dx) + " < kx = " + String(g.degrees[0]) + " must hold")
    if dy < 0 or dy >= g.degrees[1]:
        raise Error("ValueError: 0 <= dy = " + String(dy) + " < ky = " + String(g.degrees[1]) + " must hold")
    if len(x.dims) > 1 or len(y.dims) > 1:
        raise Error("ValueError: First two entries should be rank-1 arrays.")
    if _falls(x, where, String("x")) or _falls(y, where, String("y")):
        raise Error("ValueError: Invalid input data")
    var whole = List[Int]()
    var asked = _two_places(x, y, True, whole)
    var shape = List[Int]()
    if x.count() != 1:
        shape = whole.copy()
    elif y.count() != 1:
        shape = ip_one(y.count())
    return _values_at[DEVICE](g, dx, dy, asked, shape)


def fn_surface_values[DEVICE: Bool](sphere: Bool, a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """bivariate_spline_evaluate(x, y, tx, ty, c, kx, ky, dx, dy, grid), or (sphere) sphere_bivariate_spline_evaluate(theta, phi,
    ..., dtheta, dphi, grid). 0 kx, 1 ky, 2 dx, 3 dy, 4 grid."""
    var where = String("mojolearn.interpolate.") + ("sphere_" if sphere else "") + "bivariate_spline_evaluate"
    var g = SurfaceGiven(a, q, 2, where)
    var first = String("theta") if sphere else String("x")
    var second = String("phi") if sphere else String("y")
    var x = InterpArray(a, q, 0)
    var y = InterpArray(a, q, 1)
    ip_needed(x, where, first)
    ip_needed(y, where, second)
    var dx = q[unsafe_offset=IP_P + 2]
    var dy = q[unsafe_offset=IP_P + 3]
    if dx < 0 or dy < 0 or ((dx > 0 or dy > 0) and (dx >= g.degrees[0] or dy >= g.degrees[1])):
        raise Error("ValueError: " + where + ": an order of derivative is from 0 to its degree less 1, got " + String(dx)
                    + " and " + String(dy))
    if sphere:
        if ip_outside(x, 0, 1, x.count(), 0.0, _PI):
            raise Error("ValueError: requested theta out of bounds.")
        if ip_outside(y, 0, 1, y.count(), g.knots[1].low, g.knots[1].high):  # (a sphere's degrees are 3)
            raise Error("ValueError: requested phi out of bounds.")
    var grid = q[unsafe_offset=IP_P + 4] != 0
    if grid:
        if _falls(x, where, first):
            raise Error("ValueError: " + first + " must be strictly increasing when `grid` is True")
        if _falls(y, where, second):
            raise Error("ValueError: " + second + " must be strictly increasing when `grid` is True")
    var shape = List[Int]()
    var asked = _two_places(x, y, grid, shape)
    return _values_at[DEVICE](g, dx, dy, asked, shape)


def fn_surface_derivative[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """bivariate_spline_derivative(tx, ty, c, kx, ky, dx, dy). 0 kx, 1 ky, 2 dx, 3 dy."""
    var where = String("mojolearn.interpolate.bivariate_spline_derivative")
    var g = SurfaceGiven(a, q, 0, where)
    var orders: List[Int] = [q[unsafe_offset=IP_P + 2], q[unsafe_offset=IP_P + 3]]
    if orders[0] < 0 or orders[1] < 0:
        raise Error("ValueError: order of derivative must be positive or zero")
    if (orders[0] > 0 or orders[1] > 0) and (orders[0] >= g.degrees[0] or orders[1] >= g.degrees[1]):
        raise Error("ValueError: order of derivative must be less than degree of spline")
    for e in range(2):  # small-loop(the two axes)
        places_differentiable(g.knots[e], g.degrees[e], g.sizes[e], orders[e])
    var knots = g.knots.copy()
    var sizes = g.sizes.copy()
    var degrees = g.degrees.copy()
    var c = spline_partial[DEVICE](g.c, sizes, 1, knots, degrees, orders)
    var fields = _surface_fields(False)
    var kept = LentAnswers(g.lent())
    knots[0].write(kept, fields, 0)
    knots[1].write(kept, fields, 1)
    c.write(kept, fields, 2, ip_one(c.count))  # (it waits)
    _put_int(fields, 3, degrees[0])
    _put_int(fields, 4, degrees[1])
    kept.give(fields)
    return fields^


def fn_surface_integral[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """bivariate_spline_integral(xa, xb, ya, yb, tx, ty, c, kx, ky). floats xa, xb, ya, yb. Outside its domain the surface counts
    as nothing (FITPACK's dblint)."""
    var where = String("mojolearn.interpolate.bivariate_spline_integral")
    var g = SurfaceGiven(a, q, 0, where)
    var nx = g.sizes[0]
    var ny = g.sizes[1]
    var ends = List[Float64](capacity=4)
    for e in range(2):  # small-loop(the two axes): the ends inside the domain
        for side in range(2):  # small-loop(the two ends)
            var end = f[unsafe_offset=2 * e + side]
            if end != end:
                raise Error("ValueError: " + where + ": the ends of the area must be numbers")
            ends.append(min(max(end, g.knots[e].low), g.knots[e].high))
    var second = g.knots[0].n
    var ends_at = axes_words(g.knots)
    var c_at = ends_at + 4
    var mass_at = c_at + nx * ny
    var out_at = mass_at + nx + ny
    var run = InterpRun[DEVICE](out_at + nx + 1)
    lay_axes(run, 0, g.knots)
    run.put(ends_at, ends^)
    run.load(c_at, g.c.address, nx * ny, g.c.lent)
    run.run[IC_MASS](nx, 900, InterpArgs(0, 0, ends_at, mass_at, nx, g.degrees[0]))
    run.run[IC_MASS](ny, 900, InterpArgs(second, 0, ends_at + 2, mass_at + nx, ny, g.degrees[1]))
    run.run[IC_MASS_ROW](nx, 2 * ny, InterpArgs(mass_at, c_at, mass_at + nx, out_at, nx, ny))
    run.run[IC_FOLD](1, nx, InterpArgs(out_at, out_at + nx, 0, 0, nx, 0, 1, 1))  # (one number a row of coefficients, in order)
    var fields = ip_field(String("integral"))
    var kept = LentAnswers(g.lent())
    run.take(out_at + nx, 1, kept.alloc(fields, 0, List[Int]()), kept.there)
    run.finish()
    kept.give(fields)
    return fields^


def fn_surface_residual[DEVICE: Bool](sphere: Bool, a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """bivariate_spline_residual(tx, ty, c, kx, ky, x, y, z, w), or (sphere) the same of theta, phi, r: the sum of (w (z - s))^2
    over points, or, for a z of two dimensions, over the grid of x and y. Arrays tx, ty, c, x, y, z, w."""
    var where = String("mojolearn.interpolate.") + ("sphere_" if sphere else "") + "bivariate_spline_residual"
    var g = SurfaceGiven(a, q, 0, where)
    var x = InterpArray(a, q, 3)
    var y = InterpArray(a, q, 4)
    var z = InterpArray(a, q, 5)
    var w = InterpArray(a, q, 6)
    if w.given and w.count() == 0:  # (a grid's data have none)
        w = InterpArray()
    if not (x.given and y.given and z.given):
        raise Error("AttributeError: " + where + ": the residual is that of the data a surface was fitted to; one made of knots and "
                    + "coefficients, a derivative too, has none")
    var grid = len(z.dims) == 2 and z.dims[0] == x.count() and z.dims[1] == y.count()
    var shape = List[Int]()
    var asked = _two_places(x, y, grid, shape)
    if ip_product(shape, 0, len(shape)) != z.count() or (w.given and w.count() != z.count()):
        raise Error("ValueError: x, y, z, and w should have a same length")
    var fields = ip_field(String("residual"))
    if asked.count == 0:
        ip_write(fields, 0, List[Float64](length=1, fill=0.0), List[Int]())
        return fields^
    var kept = LentAnswers(g.lent() or asked.lent() or z.lent or w.lent)
    var dst = kept.alloc(fields, 0, List[Int]())
    tensor_miss[DEVICE](g.knots, g.sizes, g.degrees, g.c, asked, OUT_EDGE, z, w, dst, kept.there)
    kept.give(fields)
    return fields^


def fn_surface_knots[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """bivariate_spline_knots(tx, ty): both axes' knots, all of them (scipy's get_knots). A copy, each on the side it is on."""
    var where = String("mojolearn.interpolate.bivariate_spline_knots")
    var names: List[String] = [String("tx"), String("ty")]
    var fields = ip_fields(names^)
    var there = InterpArray(a, q, 0).lent or InterpArray(a, q, 1).lent
    var kept = LentAnswers(there)
    for e in range(2):  # small-loop(the two axes)
        var given = InterpArray(a, q, e)
        var name = String("tx") if e == 0 else String("ty")
        if given.lent and len(given.dims) == 1:
            var count = given.count()
            ip_words_there(kept.alloc(fields, e, ip_one(count)), given.address, count, True)
            continue
        var t = ip_line(given, where, name)
        ip_write(fields, e, t, ip_one(len(t)))
    if there:
        ip_ended[DEVICE](kept, fields)
    else:
        ip_ran_on_cpu(fields, "both axes' knots are the caller's, checked and copied")
    return fields^


def fn_surface_coeffs[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """bivariate_spline_coeffs(tx, ty, c, kx, ky): the coefficients, checked against the knots (scipy's get_coeffs). Host ones
    are copied on the host, on every column; lent ones where they are."""
    var g = SurfaceGiven(a, q, 0, String("mojolearn.interpolate.bivariate_spline_coeffs"))
    var fields = ip_field(String("coeffs"))
    var count = g.c.count()
    if not g.c.lent:
        ip_write(fields, 0, g.c.numbers(), ip_one(count))
        return fields^
    var kept = LentAnswers(True)
    var same = InterpRun[DEVICE](count)
    same.load(0, g.c.address, count, True)
    same.take(0, count, kept.alloc(fields, 0, ip_one(count)), True)
    same.finish()
    kept.give(fields)
    return fields^
