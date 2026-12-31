# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SPLINES AND PIECEWISE POLYNOMIALS IN SEVERAL DIMENSIONS, THE FUNCTIONS (lane w806, 2026-12-23): scipy.interpolate's
NdBSpline (_ndbspline.py) and NdPPoly (_interpolate.py). Each checks its request in scipy's words (interpolate/admit.mojo) and
hands its numbers to interpolate/tensor_run.mojo.

THE KNOTS OF SEVERAL AXES (scipy's tuple t, NdPPoly's x) come as one array an axis, or as ONE array with a row an axis, the
shorter ones filled up with NaN: that is how scipy's NdBSpline holds them inside, and how an object here holds them, so
that a derivative can answer them as one array in every language. No state."""
from core.device_lent import LentAnswers
from core.fn_entry_kit import FN_F64, FN_I64, FnF64Ptr, FnIntPtr, FnResult
from core.spline_cells import SPLINE_WIDE
from interpolate.admit import (
    Asked, Held, IP_LIST, IP_P, InterpArray, ORDER_BROKEN, ORDER_FALLS, ORDER_REPEATS, ip_field, ip_fields, ip_finite,
    ip_items, ip_needed, ip_one, ip_outside, ip_product, ip_shape,
)
from interpolate.places import Places, axes_lent, axes_words, ip_ended, lay_axes, write_axes
from interpolate.run import InterpRun
from interpolate.spline_entry import places_differentiable
from interpolate.tensor_run import pieces_integral, pieces_partial, spline_partial, tensor_heads, tensor_values
from interpolate.words import GRID_AXES, IC_FILLED, IC_TENSOR_ROW, InterpArgs, OUT_EXTEND, OUT_NAN, TENSOR_HEAD


def _axes_given[DEVICE: Bool](a: FnIntPtr, where: String, name: String, degrees: List[Int]) raises -> List[Places]:
    """The places of each axis (module note); degrees: a spline's, or none: how far inside `Places.low` and `.high` stand."""
    var items = ip_items(a, IP_LIST)
    if len(items) == 0:
        raise Error("TypeError: " + where + ": " + name + " is required")
    var axes = List[Places]()
    if len(items) == 1 and len(items[0].dims) == 2 and items[0].lent:  # the rows' lengths alone come home
        var wide = items[0].dims[1]
        var rows = items[0].dims[0]
        var run = InterpRun[DEVICE](rows * wide + rows)
        run.load(0, items[0].address, rows * wide, True)
        run.run[IC_FILLED](rows, wide, InterpArgs(0, rows * wide, 0, 0, wide))
        var lengths = run.values(rows * wide, rows)
        for d in range(rows):  # small-loop(the axes)
            axes.append(Places(InterpArray(items[0].address + 8 * d * wide, ip_one(Int(lengths[d])), True), where, name,
                               _degree_of(degrees, d)))
    elif len(items) == 1 and len(items[0].dims) == 2:
        var numbers = items[0].numbers()
        var wide = items[0].dims[1]
        for d in range(items[0].dims[0]):  # small-loop(the axes)
            var length = wide
            while length > 0 and numbers[d * wide + length - 1] != numbers[d * wide + length - 1]:  # admission: the filling
                length -= 1
            var own = List[Float64](capacity=length)
            for i in range(length):  # admission: the axis's places
                own.append(numbers[d * wide + i])
            axes.append(Places(own^, _degree_of(degrees, d)))
    else:
        for d in range(len(items)):  # small-loop(the axes)
            if len(items[d].dims) != 1:
                raise Error("ValueError: " + where + ": " + name + " in dimension " + String(d) + " must be one-dimensional.")
            axes.append(Places(items[d], where, name, _degree_of(degrees, d)))
    if len(axes) < 1 or len(axes) > GRID_AXES:
        raise Error("ValueError: " + where + ": from 1 to " + String(GRID_AXES) + " dimensions, got " + String(len(axes)))
    return axes^


def _degree_of(degrees: List[Int], d: Int) -> Int:
    """Axis d's degree of those given, one an axis or one for all; 0 for none."""
    if len(degrees) == 0:
        return 0
    return degrees[d] if d < len(degrees) else degrees[0]


def _whole_numbers(array: InterpArray) -> List[Int]:
    """The integers of an array."""
    var made = List[Int]()
    for i in range(array.count()):  # small-loop(one an axis)
        made.append(array.i64()[unsafe_offset=i])
    return made^


struct TensorSpline(Movable):
    """The t, c and k of a request: the list at IP_LIST, arrays 0 (c) and 1 (k)."""
    var t: List[Places]
    var c: InterpArray
    var k: List[Int]
    var sizes: List[Int]
    var trail: Int

    def __init__(out self, var t: List[Places], a: FnIntPtr, q: FnIntPtr, where: String, held: Bool = True) raises:
        """t `_axes_given`'s; held False: there are no coefficients (design_matrix)."""
        self.t = t^
        self.c = InterpArray(a, q, 0)
        self.k = _whole_numbers(InterpArray(a, q, 1))
        self.sizes = List[Int]()
        self.trail = 1
        var d = len(self.t)
        if len(self.k) == 1 and len(InterpArray(a, q, 1).dims) == 0:
            var degree = self.k[0]
            self.k = List[Int](length=d, fill=degree)
        if len(self.k) != d:
            raise Error("ValueError: len(t) = " + String(d) + " != len(k) = " + String(len(self.k)) + ".")
        for e in range(d):  # small-loop(the axes)
            var k = self.k[e]
            var n = self.t[e].n - k - 1
            var at = " in dimension " + String(e)
            if k < 0:
                raise Error("ValueError: Spline degree" + at + " cannot be negative.")
            if n < k + 1:
                raise Error("ValueError: Need at least " + String(2 * k + 2) + " knots for degree " + String(k) + at + ".")
            if self.t[e].state == ORDER_BROKEN:
                raise Error("ValueError: Knots" + at + " should not have nans or infs.")
            if self.t[e].state == ORDER_FALLS:
                raise Error("ValueError: Knots" + at + " must be in a non-decreasing order.")
            if self.t[e].low == self.t[e].high:
                raise Error("ValueError: Need at least two internal knots" + at + ".")
            self.sizes.append(n)
        if not held:
            return
        ip_needed(self.c, where, String("c"))
        if len(self.c.dims) < d:
            raise Error("ValueError: Coefficients must be at least " + String(d) + "-dimensional.")
        for e in range(d):  # small-loop(the axes)
            if self.c.dims[e] != self.sizes[e]:
                raise Error("ValueError: Knots, coefficients and degree in dimension " + String(e) + " are inconsistent: got "
                            + String(self.c.dims[e]) + " coefficients for " + String(self.t[e].n) + " knots, need at least "
                            + String(self.sizes[e]) + " for k=" + String(self.k[e]) + ".")
        self.trail = ip_product(self.c.dims, d, len(self.c.dims))

    def lent(self) -> Bool:
        """Whether the knots of an axis or the coefficients lie on the device."""
        return self.c.lent or axes_lent(self.t)


def _spline_given[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, where: String, held: Bool = True) raises -> TensorSpline:
    return TensorSpline(_axes_given[DEVICE](a, where, String("t"), _whole_numbers(InterpArray(a, q, 1))), a, q, where, held)


def _spline_fields() -> FnResult:
    var names: List[String] = [String("t"), String("c"), String("k")]
    var kinds: List[Int] = [FN_F64, FN_F64, FN_I64]
    return FnResult(names^, kinds^)


def _write_ints(mut fields: FnResult, which: Int, values: List[Int]) raises:
    var dst = FnIntPtr(unsafe_from_address=fields.alloc(which, ip_one(len(values))))
    for i in range(len(values)):  # PACK: one an axis
        dst[unsafe_offset=i] = values[i]


def _copied[DEVICE: Bool](array: InterpArray, mut kept: LentAnswers, mut fields: FnResult, which: Int) raises:
    """Field `which`: the array. The call's last field: `kept` is handed over."""
    var dst = kept.alloc(fields, which, array.dims)
    var count = array.count()
    if count > 0:
        var run = InterpRun[DEVICE](count)
        run.load(0, array.address, count, array.lent)
        run.take(0, count, dst, kept.there)
        run.finish()
        kept.give(fields)
    else:
        ip_ended[DEVICE](kept, fields)


def fn_ndbspline_fit[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """ndbspline_fit(t, c, k): the arrays of an NdBSpline, checked."""
    var s = _spline_given[DEVICE](a, q, String("mojolearn.interpolate.ndbspline_fit"))
    var fields = _spline_fields()
    var kept = LentAnswers(s.lent())
    write_axes(kept, fields, 0, s.t)
    _copied[DEVICE](s.c, kept, fields, 1)
    _write_ints(fields, 2, s.k)
    _ = len(s.t)  # read by the axes' copies
    return fields^


def _orders_of(array: InterpArray, d: Int, where: String, words: String) raises -> List[Int]:
    """nu: one order an axis, zeros where it is not given."""
    if not array.given:
        return List[Int](length=d, fill=0)
    if len(array.dims) != 1 or array.count() != d:
        raise Error("ValueError: " + words)
    return _whole_numbers(array)


def _asked_points(a: FnIntPtr, d: Int, where: String) raises -> Asked:
    """The points asked for: (..., d), or d arrays that broadcast."""
    var asked = Asked(a, 2)
    asked.needed(where)
    if not asked.several():
        ref dims = asked.parts[0].dims
        if len(dims) == 0 or (dims[len(dims) - 1] != d and d > 1):
            raise Error("ValueError: Shapes: xi has " + String(dims[len(dims) - 1] if len(dims) > 0 else 0)
                        + " coordinates a point and ndim=" + String(d))
    asked.settle(d)
    return asked^


def fn_ndbspline[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """ndbspline(t, c, k, xi, nu, extrapolate). The list t, arrays c, k, the list xi at 2, nu (3); 0 extrapolate."""
    var where = String("mojolearn.interpolate.ndbspline")
    var s = _spline_given[DEVICE](a, q, where)
    var d = len(s.t)
    var orders = _orders_of(InterpArray(a, q, 3), d, where, "invalid number of derivative orders nu for ndim = " + String(d)
                            + ".")
    for e in range(d):  # small-loop(the axes)
        if orders[e] < 0:
            raise Error("ValueError: derivatives must be positive, got nu = " + String(orders[e]))
    var asked = _asked_points(a, d, where)
    var fields = ip_field(String("y"))
    var kept = LentAnswers(s.lent() or asked.lent())
    var dst = kept.alloc(fields, 0, ip_shape(asked.shape, s.c.dims, d))
    tensor_values[DEVICE](s.t, s.sizes, s.k, orders, List[Int](), s.c, s.trail, asked,
                          OUT_EXTEND if q[unsafe_offset=IP_P] != 0 else OUT_NAN, dst, kept.there)
    kept.give(fields)
    return fields^


def fn_ndbspline_derivative[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """ndbspline_derivative(t, c, k, nu). An axis differentiated more often than its degree makes the spline 0: scipy's answer
    has degree 0 on that axis's own knots."""
    var where = String("mojolearn.interpolate.ndbspline_derivative")
    var s = _spline_given[DEVICE](a, q, where)
    var d = len(s.t)
    var given = InterpArray(a, q, 3)
    ip_needed(given, where, String("nu"))
    var orders = _orders_of(given, d, where, "invalid number of derivative orders nu for ndim = " + String(d) + ".")
    var gone = False
    for e in range(d):  # small-loop(the axes)
        if orders[e] < 0:
            raise Error("ValueError: derivative orders must be positive, got nu = " + String(orders[e]))
        gone = gone or orders[e] > s.k[e]
        if orders[e] > 0 and orders[e] <= s.k[e]:
            places_differentiable(s.t[e], s.k[e], s.sizes[e], orders[e])
    var fields = _spline_fields()
    var knots = s.t.copy()
    var sizes = s.sizes.copy()
    var degrees = s.k.copy()
    var made: Held[DEVICE]
    var zeros = 0  # how many
    if gone:
        for e in range(d):  # small-loop(the axes)
            if orders[e] > degrees[e]:
                degrees[e] = 0
                sizes[e] = knots[e].n - 1
            elif orders[e] > 0:
                knots[e] = knots[e].inner(orders[e])
                degrees[e] -= orders[e]
                sizes[e] -= orders[e]
        zeros = ip_product(sizes, 0, d) * s.trail
        made = Held[DEVICE](InterpRun[DEVICE](1), 0, 0)
    else:
        made = spline_partial[DEVICE](s.c, sizes, s.trail, knots, degrees, orders)
    var kept = LentAnswers(s.lent())
    write_axes(kept, fields, 0, knots)
    made.write(kept, fields, 1, ip_shape(sizes, s.c.dims, d), zeros)  # (it waits)
    _write_ints(fields, 2, degrees)
    kept.give(fields)
    _ = len(knots)  # read by the axes' copies
    return fields^


def fn_ndbspline_design_matrix[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """ndbspline_design_matrix(xvals, t, k, extrapolate) as a CSR matrix's three arrays and its shape. Array 0 xvals, 1 k."""
    var where = String("mojolearn.interpolate.ndbspline_design_matrix")
    var s = _spline_given[DEVICE](a, q, where, False)
    var d = len(s.t)
    var points = InterpArray(a, q, 0)
    ip_needed(points, where, String("xvals"))
    if len(points.dims) != 2 or points.dims[1] != d:
        raise Error("ValueError: Data and knots are inconsistent: len(t) = " + String(d) + " for  ndim = "
                    + String(points.dims[len(points.dims) - 1] if len(points.dims) > 0 else 0) + ".")
    ip_finite(points, "ValueError: " + where + ": xvals must be finite")
    var count = points.dims[0]
    var wide = 1
    var columns = 1
    var need = 0  # the axes' B-splines at a point together, and whether a frame holds each
    var within = True
    for e in range(d):  # small-loop(the axes)
        need += s.k[e] + 1
        within = within and s.k[e] < SPLINE_WIDE
        wide *= s.k[e] + 1
        columns *= s.sizes[e]
        if q[unsafe_offset=IP_P] == 0 and ip_outside(points, e, d, count, s.t[e].low, s.t[e].high):
            raise Error("ValueError: Out of bounds")
    var names: List[String] = [String("data"), String("indices"), String("indptr"), String("shape")]
    var kinds: List[Int] = [FN_F64, FN_I64, FN_I64, FN_I64]
    var fields = FnResult(names^, kinds^)
    var entries = count * wide
    var kept = LentAnswers((points.lent or axes_lent(s.t)) and count > 0)
    var data = kept.alloc(fields, 0, ip_one(entries))
    var indices = kept.alloc(fields, 1, ip_one(entries))
    var starts = kept.alloc(fields, 2, ip_one(count + 1))
    var extents: List[Int] = [count, columns]
    _write_ints(fields, 3, extents)
    if count == 0:
        FnIntPtr(unsafe_from_address=starts)[unsafe_offset=0] = 0
        return fields^
    var points_at = axes_words(s.t)
    var heads_at = points_at + count * d
    var data_at = heads_at + TENSOR_HEAD * d
    var columns_at = data_at + entries
    var starts_at = columns_at + entries
    var run = InterpRun[DEVICE](starts_at + count + 1)
    lay_axes(run, 0, s.t)
    run.put(heads_at, tensor_heads(s.t, 0, s.sizes, s.k, List[Int](length=d, fill=0), List[Int]()))
    run.load(points_at, points.address, count * d, points.lent)
    var args = InterpArgs(0, 0, points_at, data_at, d, heads_at, wide, columns_at, starts_at)
    if within:
        run.run[IC_TENSOR_ROW](count, 60 * d + wide * (d + 4), args)
    else:
        run.run_lent[IC_TENSOR_ROW](count, 60 * d + wide * (d + 4), args, need)
    run.take(data_at, entries, data, kept.there)
    run.take(columns_at, entries, indices, kept.there, True)
    run.take(starts_at, count + 1, starts, kept.there, True)
    run.finish()
    kept.give(fields)
    return fields^


# ---------------------------------------------------------------- piecewise polynomials


struct TensorPieces(Movable):
    """The c and x of a request: array 0 and the list at IP_LIST."""
    var x: List[Places]
    var c: InterpArray
    var powers: List[Int]
    var pieces: List[Int]
    var trail: Int

    def __init__(out self, var x: List[Places], a: FnIntPtr, q: FnIntPtr, where: String) raises:
        """x `_axes_given`'s."""
        self.x = x^
        self.c = InterpArray(a, q, 0)
        self.powers = List[Int]()
        self.pieces = List[Int]()
        ip_needed(self.c, where, String("c"))
        var d = len(self.x)
        for e in range(d):  # small-loop(the axes)
            if self.x[e].n < 2:
                raise Error("ValueError: x arrays must all contain at least 2 points")
        if len(self.c.dims) < 2 * d:
            raise Error("ValueError: c must have at least 2*len(x) dimensions")
        for e in range(d):  # small-loop(the axes)
            if self.x[e].state > ORDER_REPEATS:  # (scipy's: a piece of no length is one that no point falls into)
                raise Error("ValueError: x-coordinates are not in increasing order")
            if self.c.dims[d + e] != self.x[e].n - 1:
                raise Error("ValueError: x and c do not agree on the number of intervals")
            if self.c.dims[e] < 1:
                raise Error("ValueError: " + where + ": a piece needs a coefficient along every axis")
            self.powers.append(self.c.dims[e])
            self.pieces.append(self.c.dims[d + e])
        self.trail = ip_product(self.c.dims, 2 * d, len(self.c.dims))

    def shape(self) -> List[Int]:
        """The extents of coefficients of these powers and pieces with c's own axes behind them."""
        var made = self.powers.copy()
        made.extend(self.pieces.copy())
        return ip_shape(made, self.c.dims, 2 * len(self.x))

    def lent(self) -> Bool:
        """Whether the breakpoints of an axis or the coefficients lie on the device."""
        return self.c.lent or axes_lent(self.x)


def _pieces_given[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, where: String) raises -> TensorPieces:
    return TensorPieces(_axes_given[DEVICE](a, where, String("x"), List[Int]()), a, q, where)


def _piece_fields() -> FnResult:
    var names: List[String] = [String("c"), String("x")]
    return ip_fields(names^)


def fn_ndppoly_fit[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """ndppoly_fit(c, x): the arrays of an NdPPoly, checked."""
    var p = _pieces_given[DEVICE](a, q, String("mojolearn.interpolate.ndppoly_fit"))
    var fields = _piece_fields()
    var kept = LentAnswers(p.lent())
    var made = Held[DEVICE]()
    if p.c.count() > 0:
        var run = InterpRun[DEVICE](p.c.count())
        run.load(0, p.c.address, p.c.count(), p.c.lent)
        made = Held[DEVICE](run^, 0, p.c.count())
    _write_pieces(made, kept, fields, p.c.dims, p.x)
    return fields^


def fn_ndppoly[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """ndppoly(c, x, xnew, nu, extrapolate). Array c, the list x, the list xnew at 2, nu (3); 0 extrapolate."""
    var where = String("mojolearn.interpolate.ndppoly")
    var p = _pieces_given[DEVICE](a, q, where)
    var d = len(p.x)
    var orders = _orders_of(InterpArray(a, q, 3), d, where, "invalid number of derivative orders nu")
    for e in range(d):  # small-loop(the axes)
        if orders[e] < 0:
            raise Error("ValueError: Order of derivative cannot be negative")
    var asked = _asked_points(a, d, where)
    var fields = ip_field(String("y"))
    var kept = LentAnswers(p.lent() or asked.lent())
    var dst = kept.alloc(fields, 0, ip_shape(asked.shape, p.c.dims, 2 * d))
    tensor_values[DEVICE](p.x, p.pieces, p.powers, orders, p.powers, p.c, p.trail, asked,
                          OUT_EXTEND if q[unsafe_offset=IP_P] != 0 else OUT_NAN, dst, kept.there)
    kept.give(fields)
    return fields^


def fn_ndppoly_shift[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, back: Bool) raises -> FnResult:
    """ndppoly_derivative(c, x, nu), or (back) ndppoly_antiderivative; a negative order is the other one's."""
    var where = String("mojolearn.interpolate.ndppoly_") + ("antiderivative" if back else "derivative")
    var p = _pieces_given[DEVICE](a, q, where)
    var d = len(p.x)
    var given = InterpArray(a, q, 3)
    ip_needed(given, where, String("nu"))
    var orders = _orders_of(given, d, where, "invalid number of derivative orders nu")
    for e in range(d):  # small-loop(the axes)
        if abs(orders[e]) > 64:
            raise Error("ValueError: " + where + ": an order is at most 64, got " + String(orders[e]))
        if back:
            orders[e] = -orders[e]
    var fields = _piece_fields()
    var powers = p.powers.copy()
    var made = Held[DEVICE]()
    if p.c.count() > 0:
        made = pieces_partial[DEVICE](p.c, powers, p.pieces, p.trail, p.x, orders)
    p.powers = powers^
    var kept = LentAnswers(p.lent())
    _write_pieces(made, kept, fields, p.shape(), p.x)
    return fields^


def _write_pieces[DEVICE: Bool](mut made: Held[DEVICE], mut kept: LentAnswers, mut fields: FnResult, shape: List[Int],
                                x: List[Places]) raises:
    """The two fields of a polynomial: the coefficients, and the breakpoints of its axes. The call's end."""
    made.write(kept, fields, 0, shape)
    write_axes(kept, fields, 1, x)
    if axes_lent(x):
        ip_ended[DEVICE](kept, fields)
    kept.give(fields)


def fn_ndppoly_integrate[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """ndppoly_integrate(c, x, ranges, extrapolate). Arrays c, ranges (1: (D, 2)), the list x; 0 extrapolate."""
    var where = String("mojolearn.interpolate.ndppoly_integrate")
    var p = _pieces_given[DEVICE](a, q, where)
    var d = len(p.x)
    var ranges = InterpArray(a, q, 1)
    ip_needed(ranges, where, String("ranges"))
    if len(ranges.dims) != 2 or ranges.dims[0] != d or ranges.dims[1] != 2:
        raise Error("ValueError: Range not a sequence of correct length")
    var fields = ip_field(String("integral"))
    var made = Held[DEVICE]()
    if p.trail > 0:
        made = pieces_integral[DEVICE](p.c, p.powers, p.pieces, p.trail, p.x, 0, d, ranges,
                                       OUT_EXTEND if q[unsafe_offset=IP_P] != 0 else OUT_NAN)
    var kept = LentAnswers(p.lent() or ranges.lent)
    made.write(kept, fields, 0, ip_shape(List[Int](), p.c.dims, 2 * d))
    kept.give(fields)
    return fields^


def fn_ndppoly_integrate_1d[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """ndppoly_integrate_1d(c, x, a, b, axis, extrapolate). 0 extrapolate, 1 the axis; floats a, b. The polynomial of the axes
    left; of one axis the integral itself and no breakpoints."""
    var where = String("mojolearn.interpolate.ndppoly_integrate_1d")
    var p = _pieces_given[DEVICE](a, q, where)
    var d = len(p.x)
    var axis = q[unsafe_offset=IP_P + 1] % d
    var made = Held[DEVICE]()
    var ends: List[Float64] = [f[unsafe_offset=0], f[unsafe_offset=1]]
    if p.trail > 0:
        made = pieces_integral[DEVICE](p.c, p.powers, p.pieces, p.trail, p.x, axis, axis + 1,
                                       InterpArray(ends, ip_one(2)), OUT_EXTEND if q[unsafe_offset=IP_P] != 0 else OUT_NAN)
        _ = len(ends)  # copied to the run's words
    var left = List[Places]()
    var powers = List[Int]()
    var pieces = List[Int]()
    for e in range(d):  # small-loop(the axes)
        if e != axis:
            left.append(p.x[e].copy())
            powers.append(p.powers[e])
            pieces.append(p.pieces[e])
    powers.extend(pieces^)
    var fields = _piece_fields()
    var kept = LentAnswers(p.lent())
    _write_pieces(made, kept, fields, ip_shape(powers, p.c.dims, 2 * d), left)
    return fields^
