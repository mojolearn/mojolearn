# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""LINES, CUBIC PIECES AND PIECEWISE POLYNOMIALS, THE FUNCTIONS (lane w764): interp1d, interp, cubic_spline,
pchip_interpolator, akima1d_interpolator, cubic_hermite_spline, pchip_interpolate and the calculus of a piecewise
polynomial. Each checks its request (interpolate/admit.mojo), lays out its words and launches cells of
interpolate/piece_cells.mojo on its own column (interpolate/run.mojo).

A FIT answers a piecewise polynomial (c, x): c (4, n - 1, ...) with the highest power first, the axes of y without the
interpolation axis after it, as SciPy's PPoly holds it; interpolate.ppoly evaluates it. No state."""
from core.d64_words import D64_ONE, dabs, dadd, dgt, dmul, dsub, dw
from core.device_lent import LentAnswers
from core.fn_entry_kit import FnF64Ptr, FnIntPtr, FnResult, fn_shape_text
from decomposition.structured_run import StWords
from interpolate.admit import (
    IP_LIST, IP_P, InterpArray, Middle, ORDER_BROKEN, ORDER_FALLS, ORDER_RISES, ip_field, ip_fields, ip_finite, ip_items,
    ip_ends, ip_axes_first, ip_axis_shape, ip_needed, ip_not_nan, ip_one, ip_outside, ip_outside_at,
    ip_alloc, ip_outside_given, ip_outside_words, ip_product, ip_replaced, ip_shape, ip_write,
)
from interpolate.piece_cells import PIECE_WIDE
from interpolate.places import Places, ip_ended, ip_line_there
from interpolate.run import InterpRun
from interpolate.spline_run import spline_through
from interpolate.words import (
    KNOTS_BETWEEN,
    END_CHORD, END_FIRST, END_NOT_A_KNOT, END_PARABOLA, END_PERIODIC, END_SECOND, IC_AKIMA, IC_AKIMA_SCALE, IC_AXIS,
    IC_BERNSTEIN, IC_BERNSTEIN_AT, IC_BERNSTEIN_SHIFT, IC_BSPLINE, IC_CUBIC_PIECE, IC_CUBIC_ROW, IC_CUBIC_SIDE, IC_CUBIC_WRAP, IC_EXTEND,
    IC_HERMITE, IC_HERMITE_AT, IC_HERMITE_ENDS,
    IC_LINE, IC_LINES, IC_PCHIP, IC_PERIOD, IC_PERIOD_ENDS, IC_PIECE_AREA, IC_PIECE_SHIFT, IC_ROOTS, IC_SCAN, IC_TAKE,
    IP_BLOCK, IP_RUN, InterpArgs, LINE_CUBIC, LINE_LINEAR, LINE_QUADRATIC, LINE_ZERO, OUT_EXTEND, OUT_PERIOD, OUT_WORDS, ROOT_HEAD,
    ip_blocks, ip_root_step,
)

#: interp1d's kind given as a degree
comptime _KIND_DEGREE = 100
comptime FIT_PCHIP = 0
comptime FIT_AKIMA = 1
comptime FIT_HERMITE = 2


# ---------------------------------------------------------------- interp1d, interp


def interpolate_1d[DEVICE: Bool](x: InterpArray, y: InterpArray, points: InterpArray, axis: Int, kind_word: Int,
                                 degree: Int, raises_outside: Int, extrapolate: Bool, var fills: List[Float64],
                                 assume_sorted: Bool, where: String) raises -> FnResult:
    """interp1d(x, y, kind, ...)(points). raises_outside: 0, 1, or 2 where it was not given; fills `ip_outside_words`'."""
    var places = Places(x, where, String("x"))
    ip_needed(y, where, String("y"))
    ip_needed(points, where, String("xnew"))
    if len(y.dims) == 0:
        raise Error("ValueError: the y array must have at least one dimension.")
    var at = Middle(y.dims, axis, where)
    var n = places.n
    if at.n != n:
        raise Error("ValueError: x and y arrays must be equal in length along interpolation axis.")
    var kind = kind_word
    var k = degree
    if kind == LINE_QUADRATIC:
        k = 2
    elif kind == LINE_CUBIC:
        k = 3
    elif kind == _KIND_DEGREE and k == 1:
        kind = LINE_LINEAR
    var spline = kind == LINE_QUADRATIC or kind == LINE_CUBIC or (kind == _KIND_DEGREE and k > 1)
    if kind == _KIND_DEGREE and k == 0:
        kind = LINE_ZERO
    if k < 0:
        raise Error("ValueError: Expect non-negative k.")
    var least = k + 1 if spline else 1
    if n < least:
        raise Error("ValueError: x and y arrays must have at least " + String(least) + " entries")
    var check = raises_outside != 0
    if extrapolate:
        if raises_outside == 1:
            raise Error("ValueError: Cannot extrapolate and raise at the same time.")
        check = False
    if places.state == ORDER_BROKEN:
        raise Error("ValueError: " + where + ": x must be finite")
    var there = x.lent or y.lent or points.lent  # the answer stays on the device
    var fields = ip_field(String("y"))
    var order = List[StWords[DType.int32, DEVICE]]()  # the places' numbers in ascending order, where they were not in it
    var sorted = List[InterpRun[DEVICE]]()  # the run that holds lent places in order
    if places.state == ORDER_FALLS:
        if assume_sorted:
            raise Error("ValueError: " + where + ": x must be ascending with assume_sorted=True")
        var sorter = InterpRun[DEVICE](2 * n)
        var lies = places.lent
        places.lay(sorter, 0)
        sorter.sort_places(0, n)
        sorter.run[IC_TAKE](n, 1, InterpArgs(0, n, 0, 0, n, n, 0, 0, 0, 1))
        if lies:
            places = Places(InterpArray(sorter.address(n), ip_one(n), True), where, String("x"))
        else:
            places = Places(sorter.values(n, n))
        order.append(StWords[DType.int32, DEVICE](1, 0, False))
        swap(order[0], sorter.mp)
        if lies:
            sorted.append(sorter^)
    if spline and places.state != ORDER_RISES:
        raise Error("ValueError: Expect x to not have duplicates")
    var count = points.count()
    # (lent points are asked where they lie; they come home where one is outside, for the refusal to name it)
    if check and (not points.lent or ip_outside(points, 0, 1, count, places.low, places.high)):
        var home = List[Float64]()
        var asked = points.f64()
        if points.lent:
            home = points.numbers()
            asked = InterpArray(home, ip_one(count)).f64()
        var out = ip_outside_at(asked, count, places.low, places.high)
        if out >= 0:
            var value = asked[unsafe_offset=out]
            _ = len(home)  # read through its address above
            if value < places.low:
                raise Error("ValueError: A value (" + String(value) + ") in x_new is below the interpolation range's minimum "
                            + "value (" + String(places.low) + ").")
            raise Error("ValueError: A value (" + String(value) + ") in x_new is above the interpolation range's maximum value ("
                        + String(places.high) + ").")
    var curves = at.curves()
    var shape = ip_replaced(y.dims, at.axis, points.dims)
    var kept = LentAnswers(there)
    var dst = ip_alloc(kept, fields, 0, shape^, y.pairs)
    if count * curves == 0:
        return fields^
    var held = n * curves
    var y_at = n
    var new_at = y_at + held
    var fill_at = new_at + count
    var out_at = fill_at + 4
    var c_at = out_at + count * curves
    var t_at = c_at + held
    var run = InterpRun[DEVICE](t_at + (n + k + 1 if spline or len(order) > 0 else 0) + 1)
    run.load(y_at, y.address, held, y.lent)
    run.load(new_at, points.address, count, points.lent)
    run.put(fill_at, fills^)
    if len(order) > 0:  # the values in the places' order, where the coefficients go
        swap(run.mp, order[0])
        run.old_places.append(order.pop())
        run.run[IC_TAKE](held, 1, InterpArgs(y_at, c_at, 0, 0, n, n, 0, 0, 0, at.after))
        y_at = c_at
    var outside = OUT_EXTEND if extrapolate else OUT_WORDS
    if spline:
        places.lay_with_knots(run, 0, t_at, k, KNOTS_BETWEEN)
        if not spline_through(run, 0, t_at, y_at, c_at, k, n, at.before, at.after):
            raise Error("LinAlgError: Colocation matrix is singular.")
        run.run_spline[IC_BSPLINE](count * ip_blocks(curves), 6 * (k + 1) * (k + 1) + IP_BLOCK * k,
                                   InterpArgs(t_at, c_at, new_at, out_at, n, k, 0, outside, at.before, at.after, count,
                                              1, fill_at), k)
    else:
        places.lay(run, 0)
        run.run[IC_LINE](count * ip_blocks(curves), 40 + 4 * IP_BLOCK,
                         InterpArgs(0, y_at, new_at, out_at, n, kind, outside, fill_at, at.before, at.after, count))
    run.take(out_at, count * curves, dst, kept.there)
    run.finish()
    _ = len(sorted)  # its words were copied to the run's
    kept.give(fields)
    return fields^


def fn_interp1d[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """0 the kind, 1 its degree, 2 the axis, 3 bounds_error (2: None), 4 fill_value: 0 a number, 1 'extrapolate', 2 an array
    (address 3, 7 its columns, 8 its words), 5 the value above: 0 none, 1 a number, 2 an array (address 4, 9, 10), 6
    assume_sorted; floats: the fill values below and above."""
    var where = String("mojolearn.interpolate.interp1d")
    var y = InterpArray(a, q, 1)
    var filled = q[unsafe_offset=IP_P + 4]
    var topped = q[unsafe_offset=IP_P + 5]
    var fills = ip_outside_words(f[unsafe_offset=0], f[unsafe_offset=1] if topped == 1 else f[unsafe_offset=0], y.pairs)
    if filled == 2:
        fills = ip_outside_given(a[unsafe_offset=3], q[unsafe_offset=IP_P + 8], q[unsafe_offset=IP_P + 7], y.pairs, "ValueError: " + where
                                 + ": fill_value takes a number, two of them (below, above) or 'extrapolate', complex only where y is")
        if topped == 1:
            fills[1] = f[unsafe_offset=1]
            fills[3] = 0.0 if y.pairs else f[unsafe_offset=1]
    if topped == 2:
        if q[unsafe_offset=IP_P + 10] > max(q[unsafe_offset=IP_P + 9], 1):
            raise Error("ValueError: " + where + ": fill_value_above takes one number")
        var upper = ip_outside_given(a[unsafe_offset=4], q[unsafe_offset=IP_P + 10], q[unsafe_offset=IP_P + 9], y.pairs, "ValueError: "
                                     + where + ": fill_value_above takes one number, complex only where y is")
        fills[1] = upper[1]
        fills[3] = upper[3]
    return interpolate_1d[DEVICE](InterpArray(a, q, 0), y, InterpArray(a, q, 2), q[unsafe_offset=IP_P + 2], q[unsafe_offset=IP_P],
                                  q[unsafe_offset=IP_P + 1], q[unsafe_offset=IP_P + 3], filled == 1, fills^, q[unsafe_offset=IP_P + 6] != 0, where)


def fn_interp[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """numpy.interp(x, xp, fp, left, right, period). 0, 1, 2 whether left, right and period (the floats) were given."""
    var where = String("mojolearn.interpolate.interp")
    var points = InterpArray(a, q, 0)
    ip_needed(points, where, String("x"))
    var values = InterpArray(a, q, 2)
    var places = Places(InterpArray(a, q, 1), where, String("xp"))
    ip_needed(values, where, String("fp"))
    if len(values.dims) != 1:
        raise Error("ValueError: " + where + ": fp must be 1-dimensional")
    var n = places.n
    if n != values.count():
        raise Error("ValueError: fp and xp are not of the same length.")
    if n == 0:
        raise Error("ValueError: array of sample points is empty")
    var fields = ip_field(String("y"))
    var periodic = q[unsafe_offset=IP_P + 2] != 0
    if places.state == ORDER_BROKEN:
        raise Error("ValueError: " + where + ": xp must be finite")
    var first = f[unsafe_offset=0]
    var last = f[unsafe_offset=1]
    if q[unsafe_offset=IP_P] == 0 or q[unsafe_offset=IP_P + 1] == 0:  # what a point outside takes: fp's own ends
        var held = List[Float64]()
        var along = n
        var ends = ip_ends[DEVICE](values, Middle(values.dims, 0, where), held, along)
        if q[unsafe_offset=IP_P] == 0:
            first = ends[unsafe_offset=0]
        if q[unsafe_offset=IP_P + 1] == 0:
            last = ends[unsafe_offset=along - 1]
        _ = len(held)  # read through its address above
    var words = ip_outside_words(first, last, False)
    if periodic:
        words[0] = abs(f[unsafe_offset=2])
        if not (words[0] > 0.0 and words[0] <= 1.7976931348623157e308):
            raise Error("ValueError: period must be a non-zero value")
    elif places.state == ORDER_FALLS:
        raise Error("ValueError: " + where + ": xp must be ascending")
    var count = points.count()
    var kept = LentAnswers(points.lent or places.lent or values.lent)
    var dst = kept.alloc(fields, 0, points.dims)
    if count == 0:
        return fields^
    var given = n
    if periodic:  # one place more at each end
        n += 2
    var own_at = 2 * n + 4 + 2 * count  # with a period: the places, the places in the first period, the values
    var run = InterpRun[DEVICE](own_at + (3 * given if periodic else 0))
    run.put(2 * n, words^)
    if periodic:
        places.lay(run, own_at)
        run.load(own_at + 2 * given, values.address, given, values.lent)
        run.run[IC_PERIOD](given, 4, InterpArgs(own_at, own_at + given, 2 * n))
        run.sort_places(own_at + given, given)
        run.run[IC_PERIOD_ENDS](n, 4, InterpArgs(own_at + given, own_at + 2 * given, 0, n, given, 0, 0, 2 * n))
    else:
        places.lay(run, 0)
        run.load(n, values.address, n, values.lent)
    run.load(2 * n + 4, points.address, count, points.lent)
    run.run[IC_LINE](count, 40, InterpArgs(0, n, 2 * n + 4, 2 * n + 4 + count, n, LINE_LINEAR,
                                           OUT_PERIOD if periodic else OUT_WORDS, 2 * n, 1, 1, count))
    run.take(2 * n + 4 + count, count, dst, kept.there)
    run.finish()
    kept.give(fields)
    return fields^


# ---------------------------------------------------------------- cubic pieces


def _rising(array: InterpArray, where: String, name: String) raises -> Places:
    """scipy's checks of the places of a cubic interpolator."""
    var places = Places(array, where, name)
    if places.n < 2:
        raise Error("ValueError: `x` must contain at least 2 elements.")
    if places.state == ORDER_BROKEN:
        raise Error("ValueError: `x` must contain only finite values.")
    if places.state != ORDER_RISES:
        raise Error("ValueError: `x` must be strictly increasing sequence.")
    return places^


def _along(y: InterpArray, axis: Int, n: Int, where: String, name: String) raises -> Middle:
    ip_needed(y, where, name)
    var at = Middle(y.dims, axis, where)
    if at.n != n:
        raise Error("ValueError: The length of `y` along `axis`=" + String(at.axis) + " doesn't match the length of `x`")
    ip_finite(y, String("ValueError: `y` must contain only finite values."))
    return at


def _piece_shape(y: InterpArray, at: Middle) -> List[Int]:
    var shape: List[Int] = [4, at.n - 1]
    for k in range(len(y.dims)):  # small-loop(the axes)
        if k != at.axis:
            shape.append(y.dims[k])
    return shape^


def _piece_fields() -> FnResult:
    var names: List[String] = [String("c"), String("x")]
    return ip_fields(names^)


def _end_checked(a: InterpArray, code: Int, at: Middle, where: String, name: String) raises:
    """The checks of the derivatives given at one end, one a curve."""
    var curves = at.curves()
    if not a.given:
        return
    if code != END_FIRST and code != END_SECOND:
        raise Error("ValueError: " + where + ": " + name + " goes with bc_type 'clamped' (the first derivative there) or "
                    + "'natural' (the second one)")
    if a.count() != curves:
        raise Error("ValueError: " + where + ": " + name + " holds " + String(a.count()) + " numbers; y without its axis "
                    + "holds " + String(curves))
    ip_finite(a, "ValueError: " + where + ": " + name + " must be finite")


def _lay_ends[DEVICE: Bool](mut run: InterpRun[DEVICE], at: Int, first: InterpArray, last: InterpArray, curves: Int) raises:
    """The derivatives at the first end, then those at the last, zeros where none were given, to the words from `at` on."""
    if not first.given and not last.given:
        run.put(at, List[Float64](length=2 * curves, fill=0.0))
        return
    if first.given:
        run.load(at, first.address, curves, first.lent)
    else:
        run.put(at, List[Float64](length=curves, fill=0.0))
    if last.given:
        run.load(at + curves, last.address, curves, last.lent)
    else:
        run.put(at + curves, List[Float64](length=curves, fill=0.0))


def fn_cubic_spline[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """0 the axis, 1 the condition at the start (END_*), 2 the one at the end (-1: the same)."""
    var where = String("mojolearn.interpolate.cubic_spline")
    var places = _rising(InterpArray(a, q, 0), where, String("x"))
    var n = places.n
    var y = InterpArray(a, q, 1)
    var at = _along(y, q[unsafe_offset=IP_P], n, where, String("y"))
    var start =q[unsafe_offset=IP_P + 1]
    var end = q[unsafe_offset=IP_P + 2] if q[unsafe_offset=IP_P + 2] >= 0 else start
    if start != end and (start == END_PERIODIC or end == END_PERIODIC):
        raise Error("ValueError: 'periodic' `bc_type` is defined for both curve ends and cannot be used with other boundary "
                    + "conditions.")
    var first_slopes = InterpArray(a, q, 2)
    var last_slopes = InterpArray(a, q, 3)
    _end_checked(first_slopes, start, at, where, String("bc_start"))
    _end_checked(last_slopes, end, at, where, String("bc_end"))
    var periodic = start == END_PERIODIC
    var curves = at.curves()
    if periodic:
        var held_ends = List[Float64]()
        var along = n
        var p = ip_ends[DEVICE](y, at, held_ends, along)
        for v in range(curves):  # admission: the first and last value of each curve
            var before = v // at.after
            var first = dw(p[unsafe_offset=before * along * at.after + v - before * at.after])
            var last = dw(p[unsafe_offset=(before * along + along - 1) * at.after + v - before * at.after])
            if dgt(dabs(dsub(first, last)), dmul(dw(1e-15), dadd(D64_ONE, dabs(last)))):
                raise Error("ValueError: The first and last `y` point along axis " + String(at.axis) + " must be identical "
                            + "(within machine precision) when bc_type='periodic'.")
        _ = len(held_ends)  # read through p above
    if n == 2:  # one piece: its chord's slope stands for a condition that two points cannot meet
        if start == END_NOT_A_KNOT or periodic:
            start = END_CHORD
        if end == END_NOT_A_KNOT or periodic:
            end = END_CHORD
        periodic = False
    elif n == 3 and start == END_NOT_A_KNOT and end == END_NOT_A_KNOT:
        start = END_PARABOLA
        end = END_PARABOLA
    var fields = _piece_fields()
    var kept = LentAnswers(y.lent or places.lent or first_slopes.lent or last_slopes.lent)
    var c = ip_alloc(kept, fields, 0, _piece_shape(y, at), y.pairs)
    places.write(kept, fields, 1)
    if curves == 0:
        ip_ended[DEVICE](kept, fields)
        return fields^
    var held = n * curves
    var y_at = n
    var ends_at = y_at + held
    var bends_at = ends_at + 2 * curves
    var c_at = bends_at + (held if periodic else 0)
    var size = 4 * (n - 1) * curves
    var run = InterpRun[DEVICE](c_at + size)
    places.lay(run, 0)
    run.load(y_at, y.address, held, y.lent)
    _lay_ends(run, ends_at, first_slopes, last_slopes, curves)
    var order = n - 2 if periodic else n
    var lines = curves + 1 if periodic else curves
    if n > 3 or not periodic:
        run.system(4 * order, lines * order)
        var words = InterpArgs(0, y_at, 0, 0, n, start, end, order, ends_at, at.after, curves)
        run.run[IC_CUBIC_ROW](order, 8, words)
        run.run[IC_CUBIC_SIDE](lines * order, 16, words)
        if not run.solve_general(1, order, 1, 1, lines):
            raise Error("LinAlgError: singular matrix")
    if periodic:
        run.run[IC_CUBIC_WRAP](held, 40, InterpArgs(0, y_at, bends_at, 0, n, start, end, order, ends_at, at.after,
                                                    curves))
    run.run[IC_CUBIC_PIECE]((n - 1) * curves, 16, InterpArgs(0, y_at, bends_at if periodic else -1, c_at, n, start, end, 0,
                                                             0, at.after, curves))
    run.take(c_at, size, c, kept.there)
    run.finish()
    kept.give(fields)
    return fields^


def _slopes[DEVICE: Bool](mut run: InterpRun[DEVICE], fit: Int, modified: Bool, y_at: Int, slopes_at: Int, scale_at: Int,
                          at: Middle) raises:
    """The slopes of a local fit at the n places (word 0 on) into the lines of y."""
    var n = at.n
    var held = n * at.curves()
    run.system(1, held)
    if fit == FIT_PCHIP:
        run.run[IC_PCHIP](held, 24, InterpArgs(0, y_at, 0, 0, n, 0, 0, 0, 0, at.after))
    elif fit == FIT_HERMITE:
        run.run[IC_LINES](held, 2, InterpArgs(0, slopes_at, 0, 0, n, n, 0, 0, 0, at.after, at.curves(), 0))
    else:
        if n > 2:
            var runs = (held + IP_RUN - 1) // IP_RUN
            run.run[IC_AKIMA_SCALE](runs, 60 * IP_RUN, InterpArgs(0, y_at, 0, 0, n, 1 if modified else 0, scale_at, held, 0,
                                                                  at.after))
            var most = run.values(scale_at, runs)
            for r in range(1, runs):  # small-loop(one number a run)
                most[0] = max(most[0], most[r])
            most.resize(1, 0.0)
            run.put(scale_at, most^)
        run.run[IC_AKIMA](held, 60, InterpArgs(0, y_at, 0, 0, n, 1 if modified else 0, scale_at, held, 0, at.after))


def fn_local_cubic[DEVICE: Bool](fit: Int, a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """pchip_interpolator, akima1d_interpolator and cubic_hermite_spline. 0 the axis, 1 whether the method is 'makima'."""
    var where = String("mojolearn.interpolate.") + ("pchip_interpolator" if fit == FIT_PCHIP else
        ("akima1d_interpolator" if fit == FIT_AKIMA else "cubic_hermite_spline"))
    var places = _rising(InterpArray(a, q, 0), where, String("x"))
    var n = places.n
    var y = InterpArray(a, q, 1)
    var at = _along(y, q[unsafe_offset=IP_P], n, where, String("y"))
    var given =InterpArray(a, q, 2)
    if fit == FIT_HERMITE:
        ip_needed(given, where, String("dydx"))
        if given.dims != y.dims:
            raise Error("ValueError: The shapes of `y` and `dydx` must be identical.")
        ip_finite(given, String("ValueError: `dydx` must contain only finite values."))
    var fields = _piece_fields()
    var kept = LentAnswers(y.lent or given.lent or places.lent)
    var c = kept.alloc(fields, 0, _piece_shape(y, at))
    places.write(kept, fields, 1)
    var curves = at.curves()
    if curves == 0:
        ip_ended[DEVICE](kept, fields)
        return fields^
    var held = n * curves
    var y_at = n
    var slopes_at = y_at + held
    var scale_at = slopes_at + (held if fit == FIT_HERMITE else 0)
    var c_at = scale_at + (held + IP_RUN - 1) // IP_RUN
    var size = 4 * (n - 1) * curves
    var run = InterpRun[DEVICE](c_at + size)
    places.lay(run, 0)
    run.load(y_at, y.address, held, y.lent)
    if fit == FIT_HERMITE:
        run.load(slopes_at, given.address, held, given.lent)
    _slopes(run, fit, q[unsafe_offset=IP_P + 1] != 0, y_at, slopes_at, scale_at, at)
    run.run[IC_HERMITE]((n - 1) * curves, 16, InterpArgs(0, y_at, -1, c_at, n, 0, 0, 0, 0, at.after, curves))
    run.take(c_at, size, c, kept.there)
    run.finish()
    kept.give(fields)
    return fields^


def fn_pchip_interpolate[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """0 the axis, 1 the derivative's order."""
    var where = String("mojolearn.interpolate.pchip_interpolate")
    var places = _rising(InterpArray(a, q, 0), where, String("xi"))
    var n = places.n
    var y = InterpArray(a, q, 1)
    var points = InterpArray(a, q, 2)
    ip_needed(points, where, String("x"))
    var at = _along(y, q[unsafe_offset=IP_P], n, where, String("yi"))
    var der = q[unsafe_offset=IP_P + 1]
    if der < 0:
        raise Error("ValueError: " + where + ": der must not be negative")
    var fields = ip_field(String("y"))
    var kept = LentAnswers(y.lent or points.lent or places.lent)
    var dst = kept.alloc(fields, 0, ip_replaced(y.dims, at.axis, points.dims))
    var curves = at.curves()
    var count = points.count()
    if curves * count == 0:
        return fields^
    var new_at = n + n * curves
    var out_at = new_at + count
    var run = InterpRun[DEVICE](out_at + count * curves)
    places.lay(run, 0)
    run.load(n, y.address, n * curves, y.lent)
    run.load(new_at, points.address, count, points.lent)
    _slopes(run, FIT_PCHIP, False, n, 0, 0, at)
    run.run[IC_HERMITE_AT](count * ip_blocks(curves), 30 + 24 * IP_BLOCK,
                           InterpArgs(0, n, new_at, out_at, n, 0, 0, der, at.before, at.after, count))
    run.take(out_at, count * curves, dst, kept.there)
    run.finish()
    kept.give(fields)
    return fields^


# ---------------------------------------------------------------- a piecewise polynomial


struct Pieces(Movable):
    """The c and x of a request: `powers` coefficients a piece, `m` pieces, `curves` values, c's axes after the second."""
    var c: InterpArray
    var x: Places
    var powers: Int
    var m: Int
    var curves: Int

    def __init__(out self, a: FnIntPtr, q: FnIntPtr, where: String, axis: Int = 0) raises:
        """Arrays 0 (c) and 1 (x), in scipy's words. axis: where the powers' axis stands in c as it was given, the pieces'
        after it; `c.dims` has the two in front."""
        self.c = InterpArray(a, q, 0)
        ip_needed(self.c, where, String("c"))
        if len(self.c.dims) < 2:
            raise Error("ValueError: Coefficients array must be at least 2-dimensional.")
        if axis != 0:
            if axis < 0 or axis > len(self.c.dims) - 2:
                raise Error("ValueError: axis=" + String(axis) + " must be between 0 and " + String(len(self.c.dims) - 2))
            self.c.dims = ip_axes_first(self.c.dims, axis, 2)
        self.x = Places(InterpArray(a, q, 1), where, String("x"))
        self.powers = self.c.dims[0]
        self.m = self.c.dims[1]
        self.curves = ip_product(self.c.dims, 2, len(self.c.dims))
        if self.x.n < 2:
            raise Error("ValueError: at least 2 breakpoints are needed")
        if self.powers == 0:
            raise Error("ValueError: polynomial must be at least of order 0")
        if self.m != self.x.n - 1:
            raise Error("ValueError: number of coefficients != len(x)-1")
        if self.x.state != ORDER_RISES:
            raise Error("ValueError: " + where + ": x must be finite and strictly increasing")

    def size(self) -> Int:
        return self.powers * self.m * self.curves

    def lent(self) -> Bool:
        """Whether the coefficients or the breakpoints lie on the device."""
        return self.c.lent or self.x.lent


def _most_powers(powers: Int, where: String) raises:
    if powers > PIECE_WIDE:
        raise Error("ValueError: " + where + ": a piece has at most " + String(PIECE_WIDE) + " coefficients here, got "
                    + String(powers))


def fn_bpoly[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """BPoly(c, x)(xnew, nu, extrapolate). 0 nu, 1 extrapolate (OUT_*), 2 the values' axes before the points'."""
    var where = String("mojolearn.interpolate.bpoly")
    var p = Pieces(a, q, where)
    _most_powers(p.powers, where)
    var points = InterpArray(a, q, 2)
    ip_needed(points, where, String("xnew"))
    if q[unsafe_offset=IP_P] < 0:
        raise Error("ValueError: Order of derivative cannot be negative")
    var fields = ip_field(String("y"))
    var before = 1
    var kept = LentAnswers(p.lent() or points.lent)
    var dst = kept.alloc(fields, 0, ip_axis_shape(points.dims, p.c.dims, 2, q[unsafe_offset=IP_P + 2], before))
    var count = points.count()
    var size = count * p.curves
    if size == 0:
        return fields^
    var c_at = p.m + 1
    var new_at = c_at + p.size()
    var run = InterpRun[DEVICE](new_at + count + (2 * size if before > 1 else size))
    p.x.lay(run, 0)
    run.load(c_at, p.c.address, p.size(), p.c.lent)
    run.load(new_at, points.address, count, points.lent)
    run.run[IC_BERNSTEIN_AT](size, 20 + 3 * p.powers * p.powers,
                             InterpArgs(0, c_at, new_at, new_at + count, p.m, 0, p.powers, q[unsafe_offset=IP_P], q[unsafe_offset=IP_P + 1], 0,
                                        p.curves))
    var at = axis_turned(run, new_at + count, count, before, p.curves // before)
    run.take(at, size, dst, kept.there)
    run.finish()
    kept.give(fields)
    return fields^


def axis_turned[DEVICE: Bool](run: InterpRun[DEVICE], at: Int, points: Int, before: Int, after: Int) raises -> Int:
    """Where the answer (before, points, after) stands, made from (points, before, after) at `at`: right after it, or, with
    nothing before the points, there."""
    if before <= 1:
        return at
    var size = points * before * after
    run.run[IC_AXIS](size, 4, InterpArgs(at, at + size, 0, 0, 0, 0, 0, 0, before, after, points))
    return at + size


def axes_to_front[DEVICE: Bool](address: Int, size: Int, front: Int, before: Int, dst: Int, lent: Bool, stays: Bool) raises:
    """The `size` numbers (before, front, after) at `address` as (front, before, after) at dst: the turn above with the two
    the other way round. lent: `address` is device memory; stays: `dst` is. Waits where there are any."""
    if size == 0:
        return
    var run = InterpRun[DEVICE](2 * size if before > 1 else size)
    run.load(0, address, size, lent)
    var at = axis_turned(run, 0, before, front, size // (before * front)) if before > 1 else 0
    run.take(at, size, dst, stays)
    run.finish()


def fn_piece_coefficients[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """The arrays of a PPoly or a BPoly made with `axis`, checked, the axes of the powers and the pieces in front. 0 the
    axis."""
    var p = Pieces(a, q, String("mojolearn.interpolate.piece_coefficients"), q[unsafe_offset=IP_P])
    var fields = _piece_fields()
    var kept = LentAnswers(p.lent())
    var dst = ip_alloc(kept, fields, 0, p.c.dims.copy(), p.c.pairs)
    p.x.write(kept, fields, 1)
    axes_to_front[DEVICE](p.c.address, p.size(), p.powers * p.m, ip_product(p.c.dims, 2, 2 + q[unsafe_offset=IP_P]), dst, p.c.lent,
                          kept.there)
    if p.size() == 0:
        ip_ended[DEVICE](kept, fields)
    kept.give(fields)
    return fields^


def _constants[DEVICE: Bool](mut run: InterpRun[DEVICE], at: Int, blocks_at: Int, n: Int, curves: Int, before: Bool) raises:
    """The running sums of `curves` sequences of n words at `at` (interpolate/piece_cells.mojo `ic_scan`)."""
    var blocks = (n + IP_RUN - 1) // IP_RUN
    var word = 1 if before else 0
    run.run[IC_SCAN](blocks * curves, 2 * IP_RUN, InterpArgs(at, blocks_at, 0, 0, n, word, 0, 0, 0, 0, curves))
    if blocks > 1:
        run.run[IC_SCAN](curves, 2 * blocks, InterpArgs(at, blocks_at, 0, 0, n, word, 1, 0, 0, 0, curves))
        run.run[IC_SCAN](n * curves, 2, InterpArgs(at, blocks_at, 0, 0, n, word, 2, 0, 0, 0, curves))


def fn_ppoly_shift[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, back_word: Bool, bernstein: Bool = False) raises -> FnResult:
    """ppoly_derivative, or (back) ppoly_antiderivative; bernstein: bpoly's. 0 nu; a negative one is the other one's."""
    var where = String("mojolearn.interpolate.") + ("b" if bernstein else "p") + (
        "poly_antiderivative" if back_word else "poly_derivative")
    var p = Pieces(a, q, where)
    var nu = q[unsafe_offset=IP_P]
    var back = back_word
    if nu < 0:
        nu = -nu
        back = not back
    if bernstein:
        _most_powers(p.powers + nu if back else p.powers, where)
    if back and nu > 64:
        raise Error("ValueError: " + where + ": nu must be at most 64, got " + String(nu))
    var made = p.powers + nu if back else max(p.powers - nu, 1)
    var shape: List[Int] = [made, p.m]
    var fields = _piece_fields()
    var kept = LentAnswers(p.lent())
    var dst = ip_alloc(kept, fields, 0, ip_shape(shape, p.c.dims, 2), p.c.pairs)
    p.x.write(kept, fields, 1)
    var layer = p.m * p.curves
    if layer == 0:
        ip_ended[DEVICE](kept, fields)
        return fields^
    var from_at = p.m + 1
    var steps = nu if back else min(nu, 1)  # (order 0: the polynomial itself)
    # each step's coefficients after the last one's, then the running sums' blocks
    var words = from_at + p.size()
    for j in range(1, steps + 1):  # small-loop(the orders)
        words += (p.powers + j if back else made) * layer
    var blocks = (p.m + IP_RUN - 1) // IP_RUN * p.curves
    var run = InterpRun[DEVICE](words + blocks)
    p.x.lay(run, 0)
    run.load(from_at, p.c.address, p.size(), p.c.lent)
    from_at = shift_pieces(run, 0, from_at, words, p.powers, p.m, p.curves, nu, back, bernstein)
    run.take(from_at, made * layer, dst, kept.there)
    run.finish()
    kept.give(fields)
    return fields^


def shift_pieces[DEVICE: Bool](mut run: InterpRun[DEVICE], x_at: Int, at: Int, blocks_at: Int, given_powers: Int, m: Int,
                               curves: Int, nu: Int, back: Bool, bernstein: Bool = False) raises -> Int:
    """Where the derivative of order nu, or (back) the antiderivative taken nu times, of the pieces (powers, m, curves) at `at`
    stands: each step's coefficients right behind the last one's. The breakpoints at x_at; the running sums' blocks at
    blocks_at."""
    var layer = m * curves
    var from_at = at
    var powers = given_powers
    for step in range(nu if back else min(nu, 1)):  # driver-loop: over the orders of the antiderivative
        var to_at = from_at + powers * layer
        var args = InterpArgs(x_at, from_at, to_at, 0, m, 0 if back else nu, powers, 0, 0, 0, curves)
        if bernstein:
            run.run[IC_BERNSTEIN_SHIFT](layer, powers * (4 + (0 if back else powers)), args)
        else:
            run.run[IC_PIECE_SHIFT](layer, powers * (4 + (0 if back else nu)), args)
        if back:
            _constants(run, to_at + powers * layer, blocks_at, m, curves, True)
            if bernstein:
                args.i5 = -1
                run.run[IC_BERNSTEIN_SHIFT](layer, 4 * powers, args)
            powers += 1
        from_at = to_at
    return from_at


def pieces_area[DEVICE: Bool](mut run: InterpRun[DEVICE], x_at: Int, c_at: Int, made_at: Int, ends_at: Int, out_at: Int,
                              blocks_at: Int, powers: Int, m: Int, curves: Int, outside: Int) raises:
    """The integrals between the two words at ends_at of the pieces (powers, m, curves) at c_at, a number a curve at out_at; their
    antiderivative at made_at, (powers + 1) m curves words."""
    run.run[IC_PIECE_SHIFT](m * curves, 4 * powers, InterpArgs(x_at, c_at, made_at, 0, m, 0, powers, 0, 0, 0, curves))
    _constants(run, made_at + powers * m * curves, blocks_at, m, curves, True)
    run.run[IC_PIECE_AREA](curves, 80 + 8 * powers,
                           InterpArgs(x_at, made_at, ends_at, out_at, m, 0, powers + 1, outside, 0, 0, curves))


def fn_ppoly_integrate[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, bernstein: Bool = False) raises -> FnResult:
    """ppoly_integrate, or (bernstein) bpoly_integrate, whose pieces are put in powers first. 0 extrapolate (OUT_*); floats:
    a and b."""
    var where = String("mojolearn.interpolate.") + ("bpoly_integrate" if bernstein else "ppoly_integrate")
    var p = Pieces(a, q, where)
    if bernstein:
        _most_powers(p.powers, where)
    var fields = ip_field(String("integral"))
    var kept = LentAnswers(p.lent())
    var dst = ip_alloc(kept, fields, 0, ip_shape(List[Int](), p.c.dims, 2), p.c.pairs)
    if p.curves == 0:
        return fields^
    var layer = p.m * p.curves
    var c_at = p.m + 1
    var made_at = c_at + p.size()
    var ends_at = made_at + p.size() + layer
    var out_at = ends_at + 2
    var blocks_at = out_at + p.curves
    var given_at = blocks_at + (p.m + IP_RUN - 1) // IP_RUN * p.curves  # the Bernstein coefficients
    var run = InterpRun[DEVICE](given_at + (p.size() if bernstein else 0))
    p.x.lay(run, 0)
    run.load(given_at if bernstein else c_at, p.c.address, p.size(), p.c.lent)
    var ends: List[Float64] = [f[unsafe_offset=0], f[unsafe_offset=1]]
    run.put(ends_at, ends^)
    if bernstein:
        run.run[IC_BERNSTEIN](layer, 4 * p.powers * p.powers * p.powers,
                              InterpArgs(0, given_at, c_at, 0, p.m, 0, p.powers, 0, 0, 0, p.curves))
    pieces_area(run, 0, c_at, made_at, ends_at, out_at, blocks_at, p.powers, p.m, p.curves, q[unsafe_offset=IP_P])
    run.take(out_at, p.curves, dst, kept.there)
    run.finish()
    kept.give(fields)
    return fields^


def ip_roots_of(heads: List[Float64], x: List[Float64], m: Int, width: Int, jumps: Bool) -> List[Float64]:
    """The roots of the pieces (interpolate/piece_cells.mojo `ic_roots`' words), ascending: one that two neighbouring pieces
    both have counts once, and with `jumps` a breakpoint where the sign changes is one."""
    var roots = List[Float64]()
    var fresh = 0  # the roots of this piece begin there
    for i in range(m):  # PACK: the pieces' answers side by side
        var at = i * width
        fresh = len(roots)
        if jumps and i > 0:
            var left = heads[at - width + 2]
            var right = heads[at + 1]
            if (left < 0.0 and right > 0.0) or (left > 0.0 and right < 0.0):
                if fresh == 0 or roots[fresh - 1] != x[i]:
                    roots.append(x[i])
                    fresh += 1
        var count = ip_word(heads[at])
        for e in range(count):  # small-loop(the roots of a piece)
            var r = heads[at + ROOT_HEAD + e]
            if fresh > 0 and len(roots) == fresh and abs(r - roots[fresh - 1]) <= 1.7763568394002505e-15 * abs(r):
                continue  # (2^-49 of its size away from the last piece's last root)
            roots.append(r)
    return roots^


def ip_word(value: Float64) -> Int:
    """An integer that a cell wrote as a word."""
    return Int(dw(value))


def fn_ppoly_roots[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """0 discontinuity, 1 extrapolate; float 0 the level y."""
    var where = String("mojolearn.interpolate.ppoly_roots")
    var p = Pieces(a, q, where)
    _most_powers(p.powers, where)
    if len(p.c.dims) != 2:
        raise Error("ValueError: " + where + ": c must be 2-dimensional, one curve a call: the curves of an array have "
                    + "different numbers of roots")
    ip_finite(p.c, "ValueError: " + where + ": c must be finite")
    _ = ip_not_nan(f[unsafe_offset=0], where, String("y"))
    var c_at = p.m + 1
    var level_at = c_at + p.size()
    var heads_at = level_at + 1
    var width = ip_root_step(p.powers)
    var run = InterpRun[DEVICE](heads_at + p.m * width)
    # (the roots are put side by side on the host: how many there are is known once they are found)
    var jumps = q[unsafe_offset=IP_P] != 0
    var breaks = p.x.home() if jumps else List[Float64]()
    p.x.lay(run, 0)
    run.load(c_at, p.c.address, p.size(), p.c.lent)
    run.put(level_at, List[Float64](length=1, fill=f[unsafe_offset=0]))
    run.run[IC_ROOTS](p.m, 400 * p.powers * p.powers,
                      InterpArgs(0, c_at, 0, heads_at, p.m, q[unsafe_offset=IP_P + 1], p.powers, level_at))
    var heads = run.values(heads_at, p.m * width)
    var roots = ip_roots_of(heads, breaks, p.m, width, jumps)
    var fields = ip_field(String("roots"))
    ip_write(fields, 0, roots, ip_one(len(roots)))
    return fields^


def fn_ppoly_extend[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, bernstein: Bool) raises -> FnResult:
    """ppoly_extend(c, x, c_new, x_new), or (bernstein) bpoly_extend: scipy's extend, as another polynomial. Arrays c, x, c_new,
    x_new: M more pieces with the M breakpoints they add on the right of the others, or on their left."""
    var where = String("mojolearn.interpolate.") + ("bpoly_extend" if bernstein else "ppoly_extend")
    var p = Pieces(a, q, where)
    var c = InterpArray(a, q, 2)
    ip_needed(c, where, String("c_new"))
    var x = Places(InterpArray(a, q, 3), where, String("x_new"))
    if len(c.dims) < 2:
        raise Error("ValueError: invalid dimensions for c")
    if x.n != c.dims[1]:
        raise Error("ValueError: Shapes of x (" + String(x.n) + ",) and c " + fn_shape_text(c.dims) + " are incompatible")
    var fits = len(c.dims) == len(p.c.dims)
    for e in range(2, min(len(c.dims), len(p.c.dims))):  # small-loop(the axes)
        fits = fits and c.dims[e] == p.c.dims[e]
    if not fits:
        raise Error("ValueError: Shapes of c " + fn_shape_text(c.dims) + " and self.c " + fn_shape_text(p.c.dims)
                    + " are incompatible")
    var more = c.dims[1] if c.count() > 0 else 0  # (nothing to add leaves the polynomial as it is)
    var powers = max(p.powers, c.dims[0]) if more > 0 else p.powers
    if bernstein:
        _most_powers(powers, where)
    var behind = True
    if more > 0:
        if x.state == ORDER_FALLS:
            raise Error("ValueError: `x` is not sorted.")
        behind = x.low >= p.x.high
        if not behind and not (x.high <= p.x.low):
            raise Error("ValueError: `x` is neither on the left or on the right from `self.x`.")
        if x.state != ORDER_RISES or (x.low == p.x.high if behind else x.high == p.x.low):
            raise Error("ValueError: " + where + ": the breakpoints together must be finite and strictly increasing")
    var shape = p.c.dims.copy()
    shape[0] = powers
    shape[1] = p.m + more
    var fields = _piece_fields()
    var kept = LentAnswers(p.lent() or c.lent or x.lent)
    var dst = kept.alloc(fields, 0, shape)
    # the breakpoints, the ones to add on their side
    if kept.there:
        var x_dst = kept.alloc(fields, 1, ip_one(p.x.n + more))
        ip_line_there(x_dst, 0 if behind else more, p.x)
        if more > 0:
            ip_line_there(x_dst, p.x.n if behind else 0, x)
    else:
        var whole = p.x.words.copy() if behind else x.words.copy()
        if not behind:
            whole.extend(p.x.words.copy())
        elif more > 0:
            whole.extend(x.words.copy())
        ip_write(fields, 1, whole, ip_one(len(whole)))
    var added = c.dims[0] * more * p.curves
    var held = p.size() + added
    var size = powers * (p.m + more) * p.curves
    if size == 0:
        ip_ended[DEVICE](kept, fields)
        x.keep()  # read by the copies above
        p.x.keep()
        return fields^
    var run = InterpRun[DEVICE](held + size)
    var first_at = 0 if behind else added  # (the pieces that stand on the left come first)
    var added_at = p.size() if behind else 0
    run.load(first_at, p.c.address, p.size(), p.c.lent)
    run.load(added_at, c.address, added, c.lent)
    var form = 1 if bernstein else 0
    var args = InterpArgs(0, p.size(), held, 0, p.m, more, p.powers, c.dims[0], form, powers, p.curves)
    if not behind:
        args = InterpArgs(0, added, held, 0, more, p.m, c.dims[0], p.powers, form, powers, p.curves)
    run.run[IC_EXTEND]((p.m + more) * p.curves, powers * (4 + powers * form), args)
    run.take(held, size, dst, kept.there)
    run.finish()
    x.keep()  # read by the copies of the breakpoints
    p.x.keep()
    kept.give(fields)
    return fields^


def fn_bpoly_from_derivatives[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """bpoly_from_derivatives(xi, yi, orders): arrays xi and orders (int64: one a piece, or one for all), the list yi: each
    point's value and first derivatives, as many as the caller has there."""
    var where = String("mojolearn.interpolate.bpoly_from_derivatives")
    var x = Places(InterpArray(a, q, 0), where, String("xi"))
    var ends = ip_items(a, IP_LIST)
    if len(ends) == 0:
        raise Error("TypeError: " + where + ": yi is required")
    if len(ends) != x.n:
        raise Error("ValueError: xi and yi need to have the same length")
    if x.n < 2:
        raise Error("ValueError: at least 2 breakpoints are needed")
    if x.state != ORDER_RISES:
        raise Error("ValueError: x coordinates are not in increasing order")
    var m = x.n - 1
    var rows = List[Int](capacity=m + 1)  # each point's first row among all the values
    var values = List[Float64]()
    var total = 0
    var lent = False  # one on the device: each then goes to its words by its own copy
    for j in range(m + 1):  # small-loop(the points)
        lent = lent or ends[j].lent
    for j in range(m + 1):  # PACK: the points' values, arrays of the caller's, one behind the other
        ref dims = ends[j].dims
        if len(dims) == 0:
            raise Error("ValueError: Using a 1-D array for y? Please .reshape(-1, 1).")
        var fits = len(dims) == len(ends[0].dims)
        for e in range(1, min(len(dims), len(ends[0].dims))):  # small-loop(the axes)
            fits = fits and dims[e] == ends[0].dims[e]
        if not fits:
            raise Error("ValueError: Shapes of ya " + fn_shape_text(ends[0].dims) + " and yb " + fn_shape_text(dims)
                        + " are incompatible")
        rows.append(total)
        total += dims[0]
        if not lent:
            values.extend(ends[j].numbers())
    var orders = InterpArray(a, q, 1)
    var given = orders.count() if orders.given else 0
    if orders.given and (len(orders.dims) > 1 or (given != 1 and given != m)):
        raise Error("ValueError: " + where + ": orders holds one order, or one for each of the " + String(m) + " pieces")
    var heads = List[Float64](capacity=4 * m)
    var powers = 1
    for i in range(m):  # admission: the pieces' ends
        var left = ends[i].dims[0]
        var right = ends[i + 1].dims[0]
        powers = max(powers, left + right)
        if given > 0:
            var order = orders.i64()[unsafe_offset=i if given > 1 else 0]
            if order <= 0:
                raise Error("ValueError: Orders must be positive.")
            var some = min((order + 1) // 2, left)
            var rest = min(order + 1 - some, right)
            some = min(order + 1 - rest, left)
            if some + rest != order + 1:
                var named = x.home()
                raise Error("ValueError: Point " + String(named[i]) + " has " + String(left) + " derivatives, point "
                            + String(named[i + 1]) + " has " + String(right) + " derivatives, but order " + String(order)
                            + " requested")
            left = some
            right = rest
        if left + right == 0:
            raise Error("ValueError: " + where + ": a piece needs a value at one of its ends")
        heads.append(Float64(rows[i]))
        heads.append(Float64(left))
        heads.append(Float64(rows[i + 1]))
        heads.append(Float64(right))
    _most_powers(powers, where)
    var curves = ip_product(ends[0].dims, 1, len(ends[0].dims))
    var shape: List[Int] = [powers, m]
    var fields = _piece_fields()
    var kept = LentAnswers(lent or x.lent)
    var dst = kept.alloc(fields, 0, ip_shape(shape, ends[0].dims, 1))
    x.write(kept, fields, 1)
    var size = powers * m * curves
    if size == 0:
        ip_ended[DEVICE](kept, fields)
        return fields^
    var heads_at = m + 1
    var values_at = heads_at + 4 * m
    var out_at = values_at + total * curves
    var run = InterpRun[DEVICE](out_at + size)
    x.lay(run, 0)
    run.put(heads_at, heads^)
    if lent:
        for j in range(m + 1):  # driver-loop: over the points' arrays
            run.load(values_at + rows[j] * curves, ends[j].address, ends[j].count(), ends[j].lent)
    else:
        run.put(values_at, values^)
    run.run[IC_HERMITE_ENDS](m * curves, 4 * powers * powers,
                             InterpArgs(0, values_at, out_at, heads_at, m, 0, 0, 0, 0, powers, curves))
    run.take(out_at, size, dst, kept.there)
    run.finish()
    kept.give(fields)
    return fields^


def fn_bernstein[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, back: Bool) raises -> FnResult:
    """ppoly_from_bernstein_basis, or (back) bpoly_from_power_basis."""
    var where = String("mojolearn.interpolate.") + ("bpoly_from_power_basis" if back else "ppoly_from_bernstein_basis")
    var p = Pieces(a, q, where)
    _most_powers(p.powers, where)
    var fields = _piece_fields()
    var kept = LentAnswers(p.lent())
    var dst = kept.alloc(fields, 0, p.c.dims)
    p.x.write(kept, fields, 1)
    if p.size() == 0:
        ip_ended[DEVICE](kept, fields)
        return fields^
    var c_at = p.m + 1
    var run = InterpRun[DEVICE](c_at + 2 * p.size())
    p.x.lay(run, 0)
    run.load(c_at, p.c.address, p.size(), p.c.lent)
    run.run[IC_BERNSTEIN](p.m * p.curves, 4 * p.powers * p.powers * p.powers,
                          InterpArgs(0, c_at, c_at + p.size(), 0, p.m, 1 if back else 0, p.powers, 0, 0, 0, p.curves))
    run.take(c_at + p.size(), p.size(), dst, kept.there)
    run.finish()
    kept.give(fields)
    return fields^
