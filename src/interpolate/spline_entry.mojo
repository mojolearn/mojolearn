# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""B-SPLINES, THE FUNCTIONS (lane w764): bspline and splev, spline_coefficients, splder, splantider, splint, sproot, spalde, insert,
bspline_design_matrix, ppoly_from_spline, bspline_from_power_basis, bspline_basis_element, spline_knots, spline_coeffs,
spline_residual, make_interp_spline, make_lsq_spline, make_smoothing_spline, splrep and univariate_spline_fit. Each checks its request (interpolate/admit.mojo), lays out its words and launches cells of
interpolate/spline_fit_cells.mojo and interpolate/spline_solve_cells.mojo on its own column (interpolate/run.mojo; the
fits: interpolate/spline_run.mojo).

A SPLINE is (t, c, k): the knots, the coefficients along c's first axis (more than the knots call for are not read:
FITPACK pads them with zeros, and the functions of its names answer them so) and the degree. No state."""
from core.d64_words import D64, ddiv, dexp, dfloor, dlog, dmul, dsqrt64, dsub, dv, dw
from core.device_lent import LentAnswers
from core.fn_entry_kit import FN_F64, FN_I64, FnF64Ptr, FnIntPtr, FnResult
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from interpolate.admit import (
    IP_P, InterpArray, Middle, ORDER_BROKEN, ORDER_FALLS, ORDER_REPEATS, ORDER_RISES, ip_alloc, ip_axes_first, ip_axis_shape,
    ip_ends, ip_field, ip_fields, ip_finite,
    ip_line, ip_needed, ip_not_nan, ip_one, ip_order, ip_outside, ip_product, ip_ran_on_cpu,
    ip_shape, ip_write,
)
from interpolate.curve_run import CurveJob, close_ring, curves_on_knots
from interpolate.knot_cells import ends_part, knot_count
from interpolate.lent_checks import cubics_fit, lent_cubics_part, lent_repeats
from interpolate.piece_entry import Pieces, _constants, axes_to_front, axis_turned, ip_roots_of
from interpolate.places import Places, ip_ended, ip_words_there, knots_laid, knots_of
from interpolate.run import InterpRun
from interpolate.spline_run import (
    LeastSquares, circle_words, not_a_knot, qr_solve, qr_words, sites_determine, sites_there, sites_there_words, smooth_by_knots,
    spline_around, spline_through,
)
from interpolate.words import (
    IC_ELEMENT, IC_ENDS_PART, IC_GAP_KEY, IC_KNOT_FIND, IC_KNOT_PUT, IC_KNOTS, KNOTS_BETWEEN, KNOTS_ENDS, KNOTS_RING, KNOTS_SITES,
    END_FIRST, END_NOT_A_KNOT, END_PERIODIC, END_SECOND, IC_BLOSSOM, IC_BSPLINE, IC_DESIGN_ROW, IC_GCV, IC_INSERT, IC_LINES,
    IC_MISS, IC_ROOTS, IC_SMOOTH_ROW,
    IC_SMOOTH_VALUE, IC_SPLINE_PIECE, IC_SPLINE_SHIFT, IC_TAKE, IP_BLOCK, IP_RUN, InterpArgs, OUT_EDGE, OUT_EXTEND,
    OUT_PERIOD, OUT_ZERO, ip_blocks, ip_root_step,
)

comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
#: The parameters whose cross-validation score one round computes, and the rounds (make_smoothing_spline).
comptime _GCV_TRIED = 32
comptime _GCV_ROUNDS = 8


struct Spline(Movable):
    """The t, c and k of a request (arrays 0 and 1, word `slot`): n the coefficients the knots call for, curves c's values a
    coefficient. t.low and t.high are the ends of its interval, t[k] and t[n]."""
    var t: Places
    var c: InterpArray
    var k: Int
    var n: Int
    var curves: Int

    def __init__(out self, t: InterpArray, var c: InterpArray, k: Int, where: String) raises:
        self.t = Places(t, where, String("t"), k)
        self.c = c^
        self.k = k
        self.n = self.t.n - self.k - 1
        self.curves = 1
        ip_needed(self.c, where, String("c"))
        if self.k < 0:
            raise Error("ValueError: Spline order cannot be negative.")
        if self.n < self.k + 1:
            raise Error("ValueError: Need at least " + String(2 * self.k + 2) + " knots for degree " + String(self.k))
        if self.t.state == ORDER_BROKEN:
            raise Error("ValueError: Knots should not have nans or infs.")
        if self.t.state == ORDER_FALLS:
            raise Error("ValueError: Knots must be in a non-decreasing order.")
        if self.t.low == self.t.high:
            raise Error("ValueError: Need at least two internal knots.")
        if len(self.c.dims) < 1:
            raise Error("ValueError: Coefficients must be at least 1-dimensional.")
        if self.c.dims[0] < self.n:
            raise Error("ValueError: Knots, coefficients and degree are inconsistent.")
        self.curves = ip_product(self.c.dims, 1, len(self.c.dims))

    def lent(self) -> Bool:
        """Whether the knots or the coefficients lie on the device."""
        return self.t.lent or self.c.lent


def _spline(a: FnIntPtr, q: FnIntPtr, slot: Int, where: String) raises -> Spline:
    return Spline(InterpArray(a, q, 0), InterpArray(a, q, 1), q[unsafe_offset=slot], where)


def _spline_fields(extra: List[String]) -> FnResult:
    """t, c and k, then further float64 fields."""
    var names: List[String] = [String("t"), String("c"), String("k")]
    var dtypes: List[Int] = [FN_F64, FN_F64, FN_I64]
    for i in range(len(extra)):  # small-loop(the further fields)
        names.append(extra[i].copy())
        dtypes.append(FN_F64)
    return FnResult(names^, dtypes^)


def _lay_knots_answered[DEVICE: Bool](mut run: InterpRun[DEVICE], mut kept: LentAnswers, mut fields: FnResult, mut x: Places,
                                      at: Int, knots_at: Int, k: Int, kind: Int) raises:
    """`Places.lay_with_knots`, the knots being the call's field 0 too: a copy of the run's words where lent places made them
    there, enqueued."""
    if x.lent:
        var total = knot_count(x.n, k, kind)
        var dst = kept.alloc(fields, 0, ip_one(total))
        x.lay_with_knots(run, at, knots_at, k, kind)
        run.take(knots_at, total, dst, True)
        return
    var t = knots_of(x.words, k, kind, x.low, x.high)
    ip_write(fields, 0, t, ip_one(len(t)))
    run.put(knots_at, t^)
    x.lay(run, at)


def _put_int(mut fields: FnResult, which: Int, value: Int) raises:
    _I64P(unsafe_from_address=fields.alloc(which, List[Int]()))[unsafe_offset=0] = Int64(value)


def _values[DEVICE: Bool](mut t: Places, c: InterpArray, k: Int, n: Int, before: Int, along: Int, after: Int,
                          points: InterpArray, nu: Int, outside: Int, dst: Int, stays: Bool, axis_before: Int = 1) raises:
    """The derivatives of order nu at the points of the splines (before, along >= n, after), as (before, points, after).
    axis_before: with before 1, the part of `after` whose axes come before the points'. `stays`: `dst` is the answer's
    device memory."""
    var count = points.count()
    var curves = before * after
    if count * curves == 0:
        return
    var c_at = t.n
    var new_at = c_at + curves * n
    var out_at = new_at + count
    var run = InterpRun[DEVICE](out_at + count * curves * (2 if axis_before > 1 else 1))
    t.lay(run, 0)
    if before == 1 or along == n:
        run.load(c_at, c.address, curves * n, c.lent)
    else:
        for b in range(before):  # driver-loop: over the curves of a parametric spline, one copy each without its padding
            run.load(c_at + b * n * after, c.address + 8 * b * along * after, n * after, c.lent)
    run.load(new_at, points.address, count, points.lent)
    run.run_spline[IC_BSPLINE](count * ip_blocks(curves), 6 * (k + 1) * (k + 1) + IP_BLOCK * (k + 1),
                               InterpArgs(0, c_at, new_at, out_at, n, k, nu, outside, before, after, count, 1), k)
    var at = axis_turned(run, out_at, count, axis_before, curves // axis_before)
    run.take(at, count * curves, dst, stays)
    run.finish()


def fn_bspline[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """BSpline(t, c, k)(x, nu, extrapolate). 0 k, 1 nu, 2 extrapolate (OUT_*), 3 the values' axes before the points'."""
    var where = String("mojolearn.interpolate.bspline")
    var s = _spline(a, q, IP_P, where)
    var points = InterpArray(a, q, 2)
    ip_needed(points, where, String("x"))
    if q[unsafe_offset=IP_P + 1] < 0:
        raise Error("ValueError: Cannot do derivative order " + String(q[unsafe_offset=IP_P + 1]) + ".")
    var fields = ip_field(String("y"))
    var before = 1
    var kept = LentAnswers(s.lent() or points.lent)
    var dst = ip_alloc(kept, fields, 0, ip_axis_shape(points.dims, s.c.dims, 1, q[unsafe_offset=IP_P + 3], before), s.c.pairs)
    _values[DEVICE](s.t, s.c, s.k, s.n, 1, s.n, s.curves, points, q[unsafe_offset=IP_P + 1], q[unsafe_offset=IP_P + 2], dst, kept.there, before)
    kept.give(fields)
    return fields^


def fn_spline_coefficients[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """The arrays of a BSpline made with `axis`, checked, the coefficients' own axis in front. 0 k, 1 the axis (a negative one
    from the end)."""
    var where = String("mojolearn.interpolate.spline_coefficients")
    var c = InterpArray(a, q, 1)
    ip_needed(c, where, String("c"))
    var rank = len(c.dims)
    if rank < 1:
        raise Error("ValueError: Coefficients must be at least 1-dimensional.")
    var axis = q[unsafe_offset=IP_P + 1] + rank if q[unsafe_offset=IP_P + 1] < 0 else q[unsafe_offset=IP_P + 1]
    if axis < 0 or axis >= rank:
        raise Error("ValueError: axis " + String(q[unsafe_offset=IP_P + 1]) + " is out of bounds for array of dimension " + String(rank))
    var before = ip_product(c.dims, 0, axis)
    c.dims = ip_axes_first(c.dims, axis, 1)
    var s = Spline(InterpArray(a, q, 0), c^, q[unsafe_offset=IP_P], where)
    var fields = _spline_fields(List[String]())
    var kept = LentAnswers(s.lent())
    s.t.write(kept, fields, 0)
    var dst = ip_alloc(kept, fields, 1, s.c.dims.copy(), s.c.pairs)
    _put_int(fields, 2, s.k)
    axes_to_front[DEVICE](s.c.address, s.c.count(), s.c.dims[0], before, dst, s.c.lent, kept.there)
    if s.c.count() == 0:
        ip_ended[DEVICE](kept, fields)
    kept.give(fields)
    return fields^


def fn_spline_knots[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """spline_knots(t, k): the knots of [t[k], t[n]], its ends once each. 0 k. A copy, on the side the knots are on."""
    var where = String("mojolearn.interpolate.spline_knots")
    var given = InterpArray(a, q, 0)
    ip_needed(given, where, String("t"))
    if len(given.dims) != 1:
        raise Error("ValueError: " + where + ": t must be 1-dimensional")
    var k = q[unsafe_offset=IP_P]
    if k < 0:
        raise Error("ValueError: Spline order cannot be negative.")
    if given.count() < 2 * k + 2:
        raise Error("ValueError: Need at least " + String(2 * k + 2) + " knots for degree " + String(k))
    if given.lent:
        var made = ip_field(String("knots"))
        var kept = LentAnswers(True)
        var count = given.count() - 2 * k
        ip_words_there(kept.alloc(made, 0, ip_one(count)), given.address + 8 * k, count, True)
        ip_ended[DEVICE](kept, made)
        return made^
    var t = given.numbers()
    var inner = List[Float64](capacity=len(t) - 2 * k)
    for i in range(k, len(t) - k):  # PACK: the knots
        inner.append(t[i])
    var fields = ip_field(String("knots"))
    ip_write(fields, 0, inner, ip_one(len(inner)))
    ip_ran_on_cpu(fields, "the knots are a slice of the caller's, copied")
    return fields^


def fn_spline_coeffs[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """spline_coeffs(t, c, k): the n coefficients that the knots call for, without the padding. 0 k."""
    var s = _spline(a, q, IP_P, String("mojolearn.interpolate.spline_coeffs"))
    var fields = ip_field(String("coeffs"))
    var kept = LentAnswers(s.lent())
    var dst = kept.alloc(fields, 0, ip_shape(ip_one(s.n), s.c.dims, 1))
    axes_to_front[DEVICE](s.c.address, s.n * s.curves, s.n, 1, dst, s.c.lent, kept.there)
    kept.give(fields)
    return fields^


def fn_spline_residual[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """spline_residual(x, y, t, c, k, w): the sum of (w (y - s(x)))^2 for one curve. Arrays t, c, x, y, w; 0 k."""
    var where = String("mojolearn.interpolate.spline_residual")
    var s = _spline(a, q, IP_P, where)
    var x = InterpArray(a, q, 2)
    var y = InterpArray(a, q, 3)
    var weights = InterpArray(a, q, 4)
    var fields = ip_field(String("residual"))
    var kept = LentAnswers(s.lent() or x.lent or y.lent or weights.lent)
    _residual[DEVICE](s, x, y, weights, where, kept, fields, 0)
    kept.give(fields)
    return fields^


def _residual[DEVICE: Bool](mut s: Spline, x: InterpArray, y: InterpArray, weights: InterpArray, where: String,
                            mut kept: LentAnswers, mut fields: FnResult, which: Int) raises:
    """The one number of `fn_spline_residual`, field `which`; the knots' last use."""
    ip_needed(x, where, String("x"))
    ip_needed(y, where, String("y"))
    var m = x.count()
    if len(s.c.dims) != 1 or len(x.dims) != 1 or y.dims != x.dims:
        raise Error("ValueError: " + where + ": x, y and c must be 1-dimensional, x and y of one length")
    _weights_checked(weights, m, where)
    if m == 0:
        ip_write(fields, which, List[Float64](length=1, fill=0.0), List[Int]())
    else:
        var dst = kept.alloc(fields, which, List[Int]())
        var c_at = s.t.n
        var x_at = c_at + s.n
        var y_at = x_at + m
        var w_at = y_at + m
        var fit_at = w_at + m
        var parts_at = fit_at + m
        var run = InterpRun[DEVICE](parts_at + m + (m + IP_RUN - 1) // IP_RUN)
        s.t.lay(run, 0)
        run.load(c_at, s.c.address, s.n, s.c.lent)
        run.load(x_at, x.address, m, x.lent)
        run.load(y_at, y.address, m, y.lent)
        _lay_weights(run, w_at, weights, m)
        run.run_spline[IC_BSPLINE](m, 6 * (s.k + 1) * (s.k + 1),
                                   InterpArgs(0, c_at, x_at, fit_at, s.n, s.k, 0, OUT_EXTEND, 1, 1, m, 1), s.k)
        run.run[IC_MISS](m, 4, InterpArgs(0, y_at, fit_at, w_at, parts_at))
        _constants(run, parts_at, parts_at + m, m, 1, False)
        run.take(parts_at + m - 1, 1, dst, kept.there)
        run.finish()


def fn_bspline_basis_element[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """bspline_basis_element(t): the B-spline over the knots t alone, of degree len(t) - 2, as a spline: k knots more on each
    side, one unit away (scipy's), and the coefficients 0 but for its own. A few numbers, written on the side the knots are
    on (interpolate/knot_cells.mojo `ic_element`)."""
    var where = String("mojolearn.interpolate.bspline_basis_element")
    var inner = Places(InterpArray(a, q, 0), where, String("t"))
    var k = inner.n - 2
    if k < 0:
        raise Error("ValueError: BSpline.basis_element requires at least 2 knots")
    if inner.state == ORDER_BROKEN:
        raise Error("ValueError: Knots should not have nans or infs.")
    if inner.state == ORDER_FALLS:
        raise Error("ValueError: Knots must be in a non-decreasing order.")
    if inner.lent:
        var total = inner.n + 2 * k
        var made = _spline_fields(List[String]())
        var kept = LentAnswers(True)
        var t_dst = kept.alloc(made, 0, ip_one(total))
        var c_dst = kept.alloc(made, 1, ip_one(total))
        _put_int(made, 2, k)
        var run = InterpRun[DEVICE](inner.n + 2 * total)
        inner.lay(run, 0)
        run.run[IC_ELEMENT](total, 4, InterpArgs(0, inner.n, inner.n + total, 0, inner.n, k))
        run.take(inner.n, total, t_dst, True)
        run.take(inner.n + total, total, c_dst, True)
        run.finish()
        kept.give(made)
        return made^
    var t = List[Float64](length=k, fill=inner.low - 1.0)
    t.extend(inner.words.copy())
    t.extend(List[Float64](length=k, fill=inner.high + 1.0))
    var c = List[Float64](length=len(t), fill=0.0)
    c[k] = 1.0
    var fields = _spline_fields(List[String]())
    ip_write(fields, 0, t, ip_one(len(t)))
    ip_write(fields, 1, c, ip_one(len(c)))
    _put_int(fields, 2, k)
    ip_ran_on_cpu(fields, "one basis function's knots and coefficients are written out, a few numbers")
    return fields^


def _cubics_part(p: Pieces, first: Int, end: Int, third: Bool) raises -> Bool:
    """Whether one of the pieces first .. end - 1 does not go over into the next one as one spline does
    (interpolate/lent_checks.mojo `cubics_fit`; third: with the third derivative too). One split over the cores, or, of lent
    coefficients, one launch."""
    var count = end - first
    if count <= 0 or p.curves == 0:
        return False
    var layer = p.m * p.curves
    var curves = p.curves
    if p.lent():
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            var breaks = p.x.array()
            var parted = lent_cubics_part(p.c.address, p.c.lent, breaks.address, breaks.lent, first, count, layer, curves, third)
            p.x.keep()  # read through its address above
            return parted
    var gaps = List[D64](capacity=count)
    for i in range(first, end):  # admission: the breakpoints
        gaps.append(dw(p.x.words[i + 1] - p.x.words[i]))
    var c = p.c.f64()
    var tasks = max(host_predict_task_count_work(count, 30 * count * curves), 1)
    var chunk = host_predict_chunk(count, tasks)
    var found = List[Int](length=tasks, fill=0)

    def part(t: Int) {mut found, imm c, imm gaps, imm first, imm count, imm layer, imm curves, imm third, imm chunk}:
        for g in range(t * chunk, min((t + 1) * chunk, count)):  # parallel: this task's breakpoints
            for v in range(curves):
                var at = (first + g) * curves + v
                var on = at + curves
                if not cubics_fit(dw(c[unsafe_offset=at]), dw(c[unsafe_offset=layer + at]), dw(c[unsafe_offset=2 * layer + at]), dw(c[unsafe_offset=3 * layer + at]), dw(c[unsafe_offset=on]),
                                  dw(c[unsafe_offset=layer + on]), dw(c[unsafe_offset=2 * layer + on]), dw(c[unsafe_offset=3 * layer + on]), gaps[g], third):
                    found[t] = 1
                    return

    host_parallelize(part, tasks, 30 * count * curves)
    for t in range(tasks):  # small-loop(one word a task)
        if found[t] != 0:
            return True
    return False


def fn_bspline_from_power_basis[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """bspline_from_power_basis(c, x, bc_type): a cubic spline given by its pieces as t, c and k. 0 the condition at the ends
    it was made with (END_*), which says which breakpoints are knots."""
    var where = String("mojolearn.interpolate.bspline_from_power_basis")
    var p = Pieces(a, q, where)
    var kind = q[unsafe_offset=IP_P]
    if p.powers != 4 or _cubics_part(p, 0, p.m - 1, False):
        raise Error("NotImplementedError: " + where + ": only cubic splines are accepted, pieces of four coefficients that "
                    + "meet with their first two derivatives")
    var form = KNOTS_ENDS
    if kind == END_NOT_A_KNOT:
        # (the first and the last breakpoint inside are no knots)
        if _cubics_part(p, 0, min(p.m - 1, 1), True) or _cubics_part(p, max(p.m - 2, 0), p.m - 1, True):
            raise Error("ValueError: " + where + ": bc_type='not-a-knot' takes a spline whose first two and last two pieces "
                        + "are one polynomial each; name the condition the spline was made with")
        form = KNOTS_BETWEEN
    elif kind == END_PERIODIC:
        form = KNOTS_RING
    var total = knot_count(p.m + 1, 3, form)
    var n = total - 4
    var fields = _spline_fields(List[String]())
    var kept = LentAnswers(p.lent())
    var x_at = total
    var c_at = x_at + p.m + 1
    var out_at = c_at + p.size()
    var run = InterpRun[DEVICE](out_at + n * p.curves)
    _lay_knots_answered(run, kept, fields, p.x, x_at, 0, 3, form)
    var dst = kept.alloc(fields, 1, ip_shape(ip_one(n), p.c.dims, 2))
    _put_int(fields, 2, 3)
    if p.curves == 0:
        run.finish()
        kept.give(fields)
        return fields^
    run.load(c_at, p.c.address, p.size(), p.c.lent)
    run.run[IC_BLOSSOM](n * p.curves, 40, InterpArgs(0, c_at, out_at, x_at, p.m, 3, 0, 0, 0, 0, p.curves))
    run.take(out_at, n * p.curves, dst, kept.there)
    run.finish()
    kept.give(fields)
    return fields^


def _rows_spline(a: FnIntPtr, q: FnIntPtr, slot: Int, where: String, mut rows: Int, mut along: Int) raises -> Spline:
    """The spline of a function that takes FITPACK's parametric form: c 1-D, or a curve a row."""
    var c = InterpArray(a, q, 1)
    rows = 1
    if len(c.dims) > 2:
        raise Error("ValueError: " + where + ": c must be 1-dimensional, or hold the coefficients of one curve a row")
    if len(c.dims) == 2:
        rows = c.dims[0]
        var row = ip_one(c.dims[1])
        c.dims = row^  # (one curve's coefficients: what the checks read)
    along = c.dims[0] if len(c.dims) == 1 else 0
    return Spline(InterpArray(a, q, 0), c^, q[unsafe_offset=slot], where)


def fn_splev[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """splev(x, tck, der, ext). 0 k, 1 der, 2 ext."""
    var where = String("mojolearn.interpolate.splev")
    var rows = 1
    var along = 0
    var s = _rows_spline(a, q, IP_P, where, rows, along)
    var points = InterpArray(a, q, 2)
    ip_needed(points, where, String("x"))
    var der = q[unsafe_offset=IP_P + 1]
    var ext = q[unsafe_offset=IP_P + 2]
    if der < 0 or der > s.k:
        raise Error("ValueError: 0<=der=" + String(der) + "<=k=" + String(s.k) + " must hold")
    if ext < 0 or ext > 3:
        raise Error("ValueError: ext = " + String(ext) + " not in (0, 1, 2, 3) ")
    if ext == 2 and ip_outside(points, 0, 1, points.count(), s.t.low, s.t.high):
        raise Error("ValueError: Found x value not in the domain")
    var shape = List[Int]()
    if len(InterpArray(a, q, 1).dims) == 2:
        shape.append(rows)
    var fields = ip_field(String("y"))
    var kept = LentAnswers(s.lent() or points.lent)
    var dst = kept.alloc(fields, 0, ip_shape(shape, points.dims, 0))
    var outside = OUT_ZERO if ext == 1 else (OUT_EDGE if ext == 3 else OUT_EXTEND)
    _values[DEVICE](s.t, s.c, s.k, s.n, rows, along, 1, points, der, outside, dst, kept.there)
    kept.give(fields)
    return fields^


def _check_differentiable(t: List[Float64], k: Int, n: Int, steps: Int) raises:
    """scipy's refusal of a derivative whose formula divides by a width of 0."""
    for j in range(steps):  # small-loop(the orders)
        for i in range(n - 1 - j):  # admission: the widths the formula divides by
            if t[j + i + k - j + 1] == t[j + i + 1]:
                raise Error(_not_differentiable(steps))


def _not_differentiable(steps: Int) -> String:
    return "ValueError: The spline has internal repeated knots and is not differentiable " + String(steps) + " times"


def places_differentiable(t: Places, k: Int, n: Int, steps: Int) raises:
    """`_check_differentiable`, of lent knots where they lie. They ascend, so a width of 0 at any order is one at the last,
    which reads the knots k + 1 - steps apart."""
    if not t.lent:
        _check_differentiable(t.words, k, n, steps)
        return
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if steps > 0 and lent_repeats(t.address, n - steps, steps, k + 1 - steps):
            raise Error(_not_differentiable(steps))


def fn_spline_shift[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, back_word: Bool) raises -> FnResult:
    """splder, or (back) splantider. 0 k, 1 n; a negative n is the other one."""
    var where = String("mojolearn.interpolate.") + ("splantider" if back_word else "splder")
    var s = _spline(a, q, IP_P, where)
    var steps = q[unsafe_offset=IP_P + 1]
    var back = back_word
    if steps < 0:
        steps = -steps
        back = not back
    var k = s.k
    var n = s.n
    if not back and steps > k:
        raise Error("ValueError: Order of derivative (n = " + String(steps) + ") must be <= order of spline (k = " + String(k)
                    + ")")
    if not back:
        places_differentiable(s.t, k, n, steps)
    # the knots with `steps` more at each end; a step reads them from its own place on
    var knots = s.t.n + 2 * steps if back else s.t.n
    var cut = 0 if back else steps
    var total = knots - 2 * cut
    var fields = _spline_fields(List[String]())
    var kept = LentAnswers(s.lent())
    var words = knots + n * s.curves
    for j in range(steps):  # small-loop(the orders)
        words += (n + j + 1 if back else n - j - 1) * s.curves
    var given_at = words + ((n + steps + IP_RUN) // IP_RUN + 1) * s.curves  # lent knots that get more at each end
    var run = InterpRun[DEVICE](given_at + (s.t.n if s.t.lent and back else 0))
    if s.t.lent:
        var knots_dst = kept.alloc(fields, 0, ip_one(total))
        s.t.lay(run, given_at if back else 0)
        if back:
            knots_laid(run, given_at, s.t.n, 0, steps, KNOTS_ENDS)
        run.take(cut, total, knots_dst, True)
    else:
        var wide = knots_of(s.t.words, steps, KNOTS_ENDS, 0.0, 0.0) if back else s.t.words.copy()
        var made = List[Float64](capacity=total)
        for i in range(cut, knots - cut):  # PACK: the knots
            made.append(wide[i])
        ip_write(fields, 0, made, ip_one(total))
        run.put(0, wide^)
    var dst = ip_alloc(kept, fields, 1, ip_shape(ip_one(total), s.c.dims, 1), s.c.pairs)
    _put_int(fields, 2, k + steps if back else k - steps)
    if s.curves == 0:
        run.finish()
        kept.give(fields)
        return fields^
    var from_at = knots
    run.load(from_at, s.c.address, n * s.curves, s.c.lent)
    for j in range(steps):  # driver-loop: over the orders
        var to_at = from_at + n * s.curves
        if back:
            run.put(to_at, List[Float64](length=s.curves, fill=0.0))
            run.run[IC_SPLINE_SHIFT](n * s.curves, 4, InterpArgs(steps - j, from_at, to_at + s.curves, 0, n, k, 1, 0, 0, 0,
                                                                 s.curves))
            _constants(run, to_at + s.curves, words, n, s.curves, False)
            n += 1
            k += 1
        else:
            n -= 1
            run.run[IC_SPLINE_SHIFT](n * s.curves, 4, InterpArgs(j, from_at, to_at, 0, n + 1, k, 0, 0, 0, 0, s.curves))
            k -= 1
        from_at = to_at
    run.take_rows(from_at, n, total, s.curves, dst, kept.there, back)
    kept.give(fields)
    return fields^


def _basis_integrals[DEVICE: Bool](s: Spline, ends: List[Float64], outside: Int, turns: Float64) raises -> List[Float64]:
    """The integral of each B-spline between ends[0] and ends[1] (and `turns` times that between ends[2] and ends[3]), then
    zeros up to the knots' length: scipy's wrk of splint. Up to x the i-th holds (t[i + k + 1] - t[i]) / (k + 1) times the
    sum of the B-splines of one degree more from the (i + 1)-th on, of which k + 2 are not zero at x: the design matrix's
    row there (de Boor, A Practical Guide to Splines, X.33). One launch, then a sum a B-spline."""
    var above = s.k + 1
    var held = above + 1
    var asked = len(ends)
    var t = s.t.home()  # (the sums below are the host's, on every column)
    var wide = knots_of(t, 1, KNOTS_ENDS, 0.0, 0.0)
    var ends_at = len(wide)
    var rows_at = ends_at + asked
    var run = InterpRun[DEVICE](rows_at + 2 * asked * held + asked + 1)
    run.put(0, wide^)
    run.put(ends_at, ends.copy())
    run.run_spline[IC_DESIGN_ROW](asked, 6 * held * held,
                                  InterpArgs(0, ends_at, rows_at, rows_at + asked * held, s.n + 1, above,
                                             rows_at + 2 * asked * held, outside), above)
    var words = run.values(rows_at, 2 * asked * held)
    var first = List[Int]()
    for e in range(asked):  # small-loop(the ends): the running sums from the last B-spline back
        first.append(Int(dw(words[(asked + e) * held])))  # (an int64 word)
        for j in range(held - 2, -1, -1):  # small-loop(one row)
            words[e * held + j] += words[e * held + j + 1]
    var parts = List[Float64](length=len(t), fill=0.0)
    var at = List[Float64](length=4, fill=0.0)
    for i in range(s.n):  # PACK: one number a B-spline
        for e in range(asked):  # small-loop(the ends)
            var j = i + 1 - first[e]
            at[e] = 1.0 if j <= 0 else (words[e * held + j] if j < held else 0.0)
        var width = (t[i + above] - t[i]) / Float64(above)
        parts[i] = width * (at[1] - at[0] + turns * (at[3] - at[2]))
    return parts^


def fn_splint[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """splint(a, b, tck), BSpline.integrate(a, b, extrapolate). 0 k, 1 what lies outside [t[k], t[n]]: 0 nothing, 1 the end
    pieces, 2 the spline a period away, 2 full_output: the B-splines' own integrals too; floats: a and b."""
    var where = String("mojolearn.interpolate.splint")
    var s = _spline(a, q, IP_P, where)
    var ends: List[Float64] = [ip_not_nan(f[unsafe_offset=0], where, String("a")), ip_not_nan(f[unsafe_offset=1], where, String("b"))]
    var full = q[unsafe_offset=IP_P + 2] != 0
    var names: List[String] = [String("integral")]
    if full:
        names.append(String("wrk"))
    var fields = ip_fields(names^)
    var shape = ip_shape(List[Int](), s.c.dims, 1)
    var outside = OUT_EXTEND if q[unsafe_offset=IP_P + 1] == 1 else OUT_EDGE
    var turns = dw(0.0)  # the whole periods between a and b
    if q[unsafe_offset=IP_P + 1] == 2:  # each end in the first period, then the period's own ends
        var low = dw(s.t.low)
        var span = dsub(dw(s.t.high), low)
        for e in range(2):  # small-loop(the two ends)
            var whole = dfloor(ddiv(dsub(dw(ends[e]), low), span))
            ends[e] = dv(dsub(dw(ends[e]), dmul(whole, span)))
            turns = dsub(whole, turns)
        ends.append(s.t.low)
        ends.append(s.t.high)
    var parts = List[Float64]()
    if full:
        parts = _basis_integrals[DEVICE](s, ends, outside, dv(turns))
    var kept = LentAnswers(s.lent())
    var dst = ip_alloc(kept, fields, 0, shape^, s.c.pairs)
    if full:
        ip_write(fields, 1, parts, ip_one(s.t.n))
    if s.curves == 0:
        return fields^
    var asked = len(ends)
    var c_at = s.t.n + 2
    var made_at = c_at + s.n * s.curves
    var ends_at = made_at + (s.n + 1) * s.curves
    var out_at = ends_at + asked
    var blocks_at = out_at + asked * s.curves
    var made_there = blocks_at + (s.n + IP_RUN - 1) // IP_RUN * s.curves  # of a lent spline: the answer, `turns`, the knots
    var run = InterpRun[DEVICE](made_there + (s.curves + 1 + s.t.n if kept.there else 0))
    s.t.lay_widened(run, 0, 1, made_there + s.curves + 1)
    run.load(c_at, s.c.address, s.n * s.curves, s.c.lent)
    run.put(ends_at, ends^)
    run.put(made_at, List[Float64](length=s.curves, fill=0.0))
    run.run[IC_SPLINE_SHIFT](s.n * s.curves, 4, InterpArgs(1, c_at, made_at + s.curves, 0, s.n, s.k, 1, 0, 0, 0, s.curves))
    _constants(run, made_at + s.curves, blocks_at, s.n, s.curves, False)
    run.run_spline[IC_BSPLINE](asked * ip_blocks(s.curves), 6 * (s.k + 2) * (s.k + 2) + IP_BLOCK * s.k,
                               InterpArgs(0, made_at, ends_at, out_at, s.n + 1, s.k + 1, 0, outside, 1, s.curves, asked, 1),
                               s.k + 1)
    if kept.there:
        run.put(made_there + s.curves, List[Float64](length=1, fill=dv(turns)))
        run.run[IC_ENDS_PART](s.curves, 4, InterpArgs(out_at, made_there, made_there + s.curves, 1 if asked > 2 else 0, s.curves))
        run.take(made_there, s.curves, dst, True)
        run.finish()
        kept.give(fields)
        return fields^
    var found = run.values(out_at, asked * s.curves)
    var answer = FnF64Ptr(unsafe_from_address=dst)
    var periodic = asked > 2
    for v in range(s.curves):  # PACK: one difference a curve
        var start = dw(found[2 * s.curves + v]) if periodic else dw(0.0)
        var end = dw(found[3 * s.curves + v]) if periodic else dw(0.0)
        answer[unsafe_offset=v] = dv(ends_part(dw(found[v]), dw(found[s.curves + v]), start, end, turns, periodic))
    return fields^


def _pieces_of(t: List[Float64], k: Int, n: Int, mut starts: List[Float64]) -> List[Int32]:
    """The knot intervals of [t[k], t[n]] that are not empty; `starts` their left ends and the last right one."""
    var places = List[Int32]()
    for ell in range(k, n):  # admission: the knots
        if t[ell] < t[ell + 1]:
            places.append(Int32(ell))
            starts.append(t[ell])
    starts.append(t[n])
    return places^


def _ppoly_there[DEVICE: Bool](mut s: Spline, var fields: FnResult) raises -> FnResult:
    """`fn_ppoly_from_spline` of knots that lie on the device: the intervals that are not empty stand first in a sort of a key
    an interval, and how many there are, the pieces of the answer, is the one number that comes home before it is made."""
    var most = s.n - s.k
    var c_at = s.t.n
    var keys_at = c_at + s.n * s.curves
    var blocks_at = keys_at + s.n
    var x_at = blocks_at + (s.n + IP_RUN - 1) // IP_RUN
    var out_at = x_at + most
    var run = InterpRun[DEVICE](out_at + (s.k + 1) * most * s.curves)
    s.t.lay(run, 0)
    run.run[IC_GAP_KEY](s.n, 2, InterpArgs(0, keys_at, 0, 0, 0, s.k))
    run.sort_places(keys_at, s.n)
    _constants(run, keys_at, blocks_at, s.n, 1, False)
    var m = s.n - Int(run.values(keys_at + s.n - 1, 1)[0])
    var kept = LentAnswers(True)
    var shape: List[Int] = [s.k + 1, m]
    var dst = ip_alloc(kept, fields, 0, ip_shape(shape, s.c.dims, 1), s.c.pairs)
    var x_dst = kept.alloc(fields, 1, ip_one(m + 1))
    run.run[IC_TAKE](m, 1, InterpArgs(0, x_at, 0, 0, s.t.n, m, 0, 0, 0, 1))
    run.take(x_at, m, x_dst, True)
    run.take(s.n, 1, x_dst + 8 * m, True)  # the interval's end
    if s.curves > 0:
        run.load(c_at, s.c.address, s.n * s.curves, s.c.lent)
        run.run_spline[IC_SPLINE_PIECE](m * s.curves, 6 * (s.k + 1) * (s.k + 1) * (s.k + 1),
                                        InterpArgs(0, c_at, out_at, 0, m, s.k, 0, 0, 0, 0, s.curves), s.k)
        run.take(out_at, (s.k + 1) * m * s.curves, dst, True)
    run.finish()
    kept.give(fields)
    return fields^


def fn_ppoly_from_spline[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """0 k."""
    var where = String("mojolearn.interpolate.ppoly_from_spline")
    var s = _spline(a, q, IP_P, where)
    var names: List[String] = [String("c"), String("x")]
    var fields = ip_fields(names^)
    if s.t.lent:
        return _ppoly_there[DEVICE](s, fields^)
    var x = List[Float64]()
    var places = _pieces_of(s.t.words, s.k, s.n, x)
    var m = len(places)
    var shape: List[Int] = [s.k + 1, m]
    var kept = LentAnswers(s.c.lent)
    var dst = ip_alloc(kept, fields, 0, ip_shape(shape, s.c.dims, 1), s.c.pairs)
    ip_write(fields, 1, x, ip_one(m + 1))
    var size = (s.k + 1) * m * s.curves
    if size == 0:
        return fields^
    var c_at = s.t.n
    var out_at = c_at + s.n * s.curves
    var run = InterpRun[DEVICE](out_at + size)
    s.t.lay(run, 0)
    run.load(c_at, s.c.address, s.n * s.curves, s.c.lent)
    run.lay_places(places^)
    run.run_spline[IC_SPLINE_PIECE](m * s.curves, 6 * (s.k + 1) * (s.k + 1) * (s.k + 1),
                                    InterpArgs(0, c_at, out_at, 0, m, s.k, 0, 0, 0, 0, s.curves), s.k)
    run.take(out_at, size, dst, kept.there)
    run.finish()
    kept.give(fields)
    return fields^


def fn_sproot[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """sproot(tck). 0 k."""
    var where = String("mojolearn.interpolate.sproot")
    if q[unsafe_offset=IP_P] != 3:
        raise Error("ValueError: sproot works only for cubic (k=3) splines")
    var s = _spline(a, q, IP_P, where)
    if len(s.c.dims) != 1:
        raise Error("ValueError: " + where + ": c must be 1-dimensional, one curve a call: the curves of an array have "
                    + "different numbers of roots")
    ip_finite(s.c, "ValueError: " + where + ": c must be finite")
    # (the roots are put side by side on the host, with the pieces' ends: how many there are is known once they are found)
    var x = List[Float64]()
    var places = _pieces_of(s.t.home(), 3, s.n, x)
    var m = len(places)
    var c_at = s.t.n
    var pieces_at = c_at + s.n
    var x_at = pieces_at + 4 * m
    var level_at = x_at + m + 1
    var heads_at = level_at + 1
    var width = ip_root_step(4)
    var run = InterpRun[DEVICE](heads_at + m * width)
    s.t.lay(run, 0)
    run.load(c_at, s.c.address, s.n, s.c.lent)
    run.put(x_at, x.copy())
    run.put(level_at, List[Float64](length=1, fill=0.0))
    run.lay_places(places^)
    run.run[IC_SPLINE_PIECE](m, 400, InterpArgs(0, c_at, pieces_at, 0, m, 3, 0, 0, 0, 0, 1))
    run.run[IC_ROOTS](m, 6400, InterpArgs(x_at, pieces_at, 0, heads_at, m, 0, 4, level_at))
    var roots = ip_roots_of(run.values(heads_at, m * width), x, m, width, False)
    var fields = ip_field(String("roots"))
    ip_write(fields, 0, roots, ip_one(len(roots)))
    return fields^


def fn_spalde[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """spalde(x, tck). 0 k."""
    var where = String("mojolearn.interpolate.spalde")
    var s = _spline(a, q, IP_P, where)
    if len(s.c.dims) != 1:
        raise Error("ValueError: " + where + ": c must be 1-dimensional")
    var points = InterpArray(a, q, 2)
    ip_needed(points, where, String("x"))
    var count = points.count()
    if ip_outside(points, 0, 1, count, s.t.low, s.t.high):
        raise Error("TypeError: Invalid input data. t(k)<=x<=t(n-k+1) must hold.")
    var fields = ip_field(String("d"))
    var kept = LentAnswers(s.lent() or points.lent)
    var dst = kept.alloc(fields, 0, ip_shape(points.dims, ip_one(s.k + 1), 0))
    if count == 0:
        return fields^
    var c_at = s.t.n
    var new_at = c_at + s.n
    var out_at = new_at + count
    var run = InterpRun[DEVICE](out_at + count * (s.k + 1))
    s.t.lay(run, 0)
    run.load(c_at, s.c.address, s.n, s.c.lent)
    run.load(new_at, points.address, count, points.lent)
    for nu in range(s.k + 1):  # driver-loop: over the orders of derivative
        run.run_spline[IC_BSPLINE](count, 6 * (s.k + 1) * (s.k + 1),
                                   InterpArgs(0, c_at, new_at, out_at + nu, s.n, s.k, nu, OUT_EXTEND, 1, 1, count, s.k + 1),
                                   s.k)
    run.take(out_at, count * (s.k + 1), dst, kept.there)
    run.finish()
    kept.give(fields)
    return fields^


def _knot_interval(t: List[Float64], k: Int, n: Int, x: Float64) -> Int:
    """The last interval of [t[k], t[n]] that is not empty and begins at or before x."""
    var ell = k
    for i in range(k, n):  # admission: the knots
        if t[i] <= x and t[i] < t[i + 1]:
            ell = i
    return ell


def _insert_there[DEVICE: Bool](mut s: Spline, times: Int, x: Float64) raises -> FnResult:
    """`fn_insert` of a spline that is not periodic and whose knots lie on the device. Two counts come home: how many of the
    knots up to t[n] are below x, and how many not above it. The interval x falls into ends behind the last of those (at the
    spline's own end, of these), and moves on by one with every knot put in before it."""
    var fields = _spline_fields(List[String]())
    var total = s.t.n + times
    var step = total + (s.n + times) * s.curves  # one round's knots and coefficients, as fn_insert's
    var x_at = 2 * step
    var given_at = x_at + 1
    var found_at = given_at + s.t.n
    var run = InterpRun[DEVICE](found_at + 2)
    run.put(x_at, List[Float64](length=1, fill=x))
    s.t.lay(run, given_at)
    run.run[IC_KNOT_FIND](2, 64, InterpArgs(given_at, x_at, found_at, 0, s.n + 1))
    var found = run.values(found_at, 2)
    var inside = x < s.t.high
    var first = Int(found[1 if inside else 0]) - 1
    run.load(total, s.c.address, s.n * s.curves, s.c.lent)
    var from_at = 0  # the round that holds the coefficients
    for turn in range(times):  # driver-loop: over the knots put in
        var to_at = step - from_at
        run.run[IC_KNOT_PUT](s.t.n + turn, 1, InterpArgs(given_at, from_at, x_at, 0, first + 1, turn))
        run.run[IC_INSERT]((s.n + turn + 1) * s.curves, 6,
                           InterpArgs(from_at, from_at + total, to_at + total, 0, s.n + turn, s.k,
                                      first + turn if inside else first, x_at, 0, 0, s.curves))
        from_at = to_at
    run.run[IC_KNOT_PUT](total, 1, InterpArgs(given_at, from_at, x_at, 0, first + 1, times))
    var kept = LentAnswers(True)
    run.take(from_at, total, kept.alloc(fields, 0, ip_one(total)), True)
    var dst = kept.alloc(fields, 1, ip_shape(ip_one(total), s.c.dims, 1))
    _put_int(fields, 2, s.k)
    run.take_rows(from_at + total, s.n + times, total, s.curves, dst, True)
    kept.give(fields)
    return fields^


def fn_insert[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """insert(x, tck, m, per), BSpline.insert_knot(x, m). 0 k, 1 m, 2 per, 3 the BSpline's extrapolate (2, 'periodic', is
    per); float 0 x. A periodic spline's knots and coefficients at each end are the other end's, a period away, after
    every knot put in (FITPACK's fpinst)."""
    var where = String("mojolearn.interpolate.insert")
    var s = _spline(a, q, IP_P, where)
    var times = q[unsafe_offset=IP_P + 1]
    var x = f[unsafe_offset=0]
    if times < 1:
        raise Error("ValueError: `m` must be positive, got m = " + String(times) + ".")
    if s.k < 1:
        raise Error("ValueError: " + where + ": a spline of degree 0 takes no further knot")
    if not (x >= s.t.low and x <= s.t.high):
        raise Error("ValueError: Cannot insert a knot at " + String(x) + ".")
    if times > 1024:
        raise Error("ValueError: " + where + ": m must be at most 1024, got " + String(times))
    var periodic = q[unsafe_offset=IP_P + 2] != 0 or q[unsafe_offset=IP_P + 3] == 2
    var k = s.k
    if s.t.lent and not periodic:
        return _insert_there[DEVICE](s, times, x)
    var t = s.t.home()  # (a periodic spline's knots are changed at both ends, one knot after the other, on the host)
    if periodic:  # (the first knot decides: each one more moves both sides of the test by one)
        var first = _knot_interval(t, k, s.n, x) + 1
        if first <= 2 * k and first >= s.t.n - 2 * k:  # fewer than k knots inside on either side of x
            raise Error("ValueError: Invalid input data")
    var fields = _spline_fields(List[String]())
    var knots = s.t.n + times  # the room of one round's knots
    var most = s.n + times
    # two rounds' knots and coefficients, met in turn, and x
    var step = knots + most * s.curves
    var run = InterpRun[DEVICE](2 * step + 1)
    run.put(2 * step, List[Float64](length=1, fill=x))
    var n = s.n
    run.load(knots, s.c.address, n * s.curves, s.c.lent)
    var from_at = 0  # the round that holds the coefficients
    for turn in range(times):  # driver-loop: over the knots put in
        var ell = _knot_interval(t, k, n, x)
        var to_at = step - from_at
        run.put(from_at, t.copy())
        run.run[IC_INSERT]((n + 1) * s.curves, 6,
                           InterpArgs(from_at, from_at + knots, to_at + knots, 0, n, k, ell, 2 * step, 0, 0, s.curves))
        t.insert(ell + 1, x)
        n += 1
        if periodic:
            var span = t[n] - t[k]
            var places = List[Int32](capacity=n)  # the coefficient that each one is
            for i in range(n):  # admission: the coefficients' numbers
                places.append(Int32(i))
            if ell >= n - k:
                for i in range(k):  # small-loop(the first end)
                    t[i] = t[n - k + i] - span
                    places[i] = Int32(n - k + i)
            if ell <= 2 * k - 1:
                for i in range(k):  # small-loop(the last end)
                    t[n + 1 + i] = t[k + 1 + i] + span
                    places[n - k + i] = places[i]
            run.lay_places(places^)
            if s.curves > 0:
                run.run[IC_TAKE](n * s.curves, 1, InterpArgs(to_at + knots, from_at + knots, 0, 0, n, n, 0, 0, 0, s.curves))
        else:
            from_at = to_at
    ip_write(fields, 0, t, ip_one(len(t)))
    var kept = LentAnswers(s.lent())
    var dst = kept.alloc(fields, 1, ip_shape(ip_one(len(t)), s.c.dims, 1))
    _put_int(fields, 2, s.k)
    run.take_rows(from_at + knots, n, len(t), s.curves, dst, kept.there)
    kept.give(fields)
    return fields^


def fn_design_matrix[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """BSpline.design_matrix(x, t, k, extrapolate) as a CSR matrix's three arrays. Arrays 0 x, 1 t; 0 k, 1 extrapolate (2:
    'periodic')."""
    var where = String("mojolearn.interpolate.bspline_design_matrix")
    var points = InterpArray(a, q, 0)
    ip_needed(points, where, String("x"))
    if len(points.dims) != 1:
        raise Error("ValueError: " + where + ": x must be 1-dimensional")
    var k = q[unsafe_offset=IP_P]
    var t = Places(InterpArray(a, q, 1), where, String("t"), k)
    if k < 0:
        raise Error("ValueError: Spline order cannot be negative.")
    if t.state == ORDER_FALLS or t.state == ORDER_BROKEN:
        raise Error("ValueError: Expect t to be a 1-D sorted array_like, but it is not.")
    if t.n < 2 * k + 2:
        raise Error("ValueError: Length t is not enough for k=" + String(k) + ".")
    var n = t.n - k - 1
    ip_finite(points, String("ValueError: Array must not contain infs or nans."))
    var count = points.count()
    if q[unsafe_offset=IP_P + 1] == 0 and ip_outside(points, 0, 1, count, t.low, t.high):
        raise Error("ValueError: Out of bounds w/ x.")
    var names: List[String] = [String("data"), String("indices"), String("indptr"), String("shape")]
    var dtypes: List[Int] = [FN_F64, FN_I64, FN_I64, FN_I64]
    var fields = FnResult(names^, dtypes^)
    var kept = LentAnswers((points.lent or t.lent) and count > 0)
    var data = kept.alloc(fields, 0, ip_one(count * (k + 1)))
    var indices = kept.alloc(fields, 1, ip_one(count * (k + 1)))
    var starts = kept.alloc(fields, 2, ip_one(count + 1))
    fields.alloc_ints(3, ip_one(2), [count, n])
    if count == 0:
        _I64P(unsafe_from_address=starts)[unsafe_offset=0] = Int64(0)
        return fields^
    var entries = count * (k + 1)
    var x_at = t.n
    var data_at = x_at + count
    var columns_at = data_at + entries
    var starts_at = columns_at + entries
    var run = InterpRun[DEVICE](starts_at + count + 1)
    t.lay(run, 0)
    run.load(x_at, points.address, count, points.lent)
    run.run_spline[IC_DESIGN_ROW](count, 6 * (k + 1) * (k + 1),
                                  InterpArgs(0, x_at, data_at, columns_at, n, k, starts_at,
                                             OUT_PERIOD if q[unsafe_offset=IP_P + 1] == 2 else OUT_EXTEND), k)
    run.take(data_at, entries, data, kept.there)
    run.take(columns_at, entries, indices, kept.there, True)
    run.take(starts_at, count + 1, starts, kept.there, True)
    run.finish()
    kept.give(fields)
    return fields^


# ---------------------------------------------------------------- splines through data


def _sites(array: InterpArray, where: String) raises -> Places:
    """scipy's checks of the data sites of a B-spline fit."""
    var x = Places(array, where, String("x"))
    if x.state == ORDER_BROKEN:
        raise Error("ValueError: Array must not contain infs or nans.")
    if x.state == ORDER_REPEATS:
        raise Error("ValueError: Expect x to not have duplicates")
    if x.state == ORDER_FALLS:
        raise Error("ValueError: Expect x to be a 1D strictly increasing sequence.")
    return x^


def _degree(k: Int) raises:
    if k < 0:
        raise Error("ValueError: Expect non-negative k.")


def _conditions(a: FnIntPtr, q: FnIntPtr, word: Int, first: Int, at: Middle, k: Int, site: Float64, where: String,
                side: String, mut orders: List[Float64]) raises -> Int:
    """The derivatives given at one end: those of arrays `first` (the orders) and `first` + 1 (the values, a row an order:
    `_lay_conditions`), or the one, zero, that the word 'clamped' or 'natural' names. How many."""
    var given = InterpArray(a, q, first)
    var heights = InterpArray(a, q, first + 1)
    if not given.given:
        if heights.given:
            raise Error("ValueError: " + where + ": deriv_" + side + "_vals goes with deriv_" + side + "_ords")
        if word != END_FIRST and word != END_SECOND:
            return 0
        if word > k:
            raise Error("ValueError: Bad boundary conditions at " + String(site) + ".")
        orders.append(dv(UInt64(word)))
        return 1
    if word == END_FIRST or word == END_SECOND:
        raise Error("ValueError: " + where + ": give bc_type or deriv_" + side + "_ords, not both")
    var numbers = ip_line(given, where, "deriv_" + side + "_ords")
    var count = len(numbers)
    if heights.count() != count * at.curves():
        raise Error("ValueError: " + where + ": deriv_" + side + "_vals must hold a value a curve for each order")
    for i in range(count):  # small-loop(the conditions at an end)
        var order = numbers[i]
        if not (order >= 0.0 and order <= Float64(k)) or Float64(Int(order)) != order:
            raise Error("ValueError: Bad boundary conditions at " + String(site) + ".")
        orders.append(dv(UInt64(Int(order))))
    ip_finite(heights, "ValueError: " + where + ": deriv_" + side + "_vals must be finite")
    return count


def _lay_conditions[DEVICE: Bool](mut run: InterpRun[DEVICE], at: Int, heights: InterpArray, words: Int) raises:
    """The values of the `words` conditions of one end, zeros where the caller gave none, to the words from `at` on."""
    if heights.given:
        run.load(at, heights.address, words, heights.lent)
    else:
        run.put(at, List[Float64](length=words, fill=0.0))


def _mint_spline(mut kept: LentAnswers, mut fields: FnResult, k: Int, n: Int, y: InterpArray, at: Middle) raises -> Int:
    """Behind t, the call's field 0: k written, and where the coefficients (n, then y's axes without the one interpolated)
    go."""
    var shape = ip_one(n)
    for d in range(len(y.dims)):  # small-loop(the axes)
        if d != at.axis:
            shape.append(y.dims[d])
    var dst = ip_alloc(kept, fields, 1, shape^, y.pairs)
    _put_int(fields, 2, k)
    return dst


def ends_meet[DEVICE: Bool](y: InterpArray, at: Middle) raises -> Bool:
    """Whether the first and last value of each curve agree as numpy.allclose(first, last, atol=1e-15) has it."""
    var held = List[Float64]()
    var along = at.n
    var p = ip_ends[DEVICE](y, at, held, along)
    var meet = True
    for v in range(at.curves()):  # admission: the two ends of each curve
        var before = v // at.after
        var first = p[unsafe_offset=before * along * at.after + v - before * at.after]
        var last = p[unsafe_offset=(before * along + along - 1) * at.after + v - before * at.after]
        if not (abs(first - last) <= 1e-15 + 1e-5 * abs(last)):
            meet = False
            break
    _ = len(held)  # read through p above
    return meet


def _around[DEVICE: Bool](mut x: Places, y: InterpArray, at: Middle, k: Int, padded: Int,
                          extra: List[String]) raises -> FnResult:
    """The periodic splines of degree k >= 2 (of one curve: k >= 1) through the values, t, c and k, then the fields `extra`
    (a residual of 0 each); `padded` rows of zeros after the coefficients. The last value of a curve is not read."""
    var n = x.n
    var order = n + k - 1
    var curves = at.curves()
    var fields = _spline_fields(extra)
    var t_at = n
    var y_at = t_at + knot_count(n, k, KNOTS_RING)
    var kept_at = y_at + n * curves
    var c_at = kept_at + circle_words(n, k, curves)
    var run = InterpRun[DEVICE](c_at + order * curves)
    var kept = LentAnswers(y.lent or x.lent)
    _lay_knots_answered(run, kept, fields, x, 0, t_at, k, KNOTS_RING)
    var shape = ip_one(order + padded)
    for d in range(len(y.dims)):  # small-loop(the axes)
        if d != at.axis:
            shape.append(y.dims[d])
    var dst = kept.alloc(fields, 1, shape)
    _put_int(fields, 2, k)
    for e in range(len(extra)):  # small-loop(the further fields)
        ip_write(fields, 3 + e, List[Float64](length=1, fill=0.0), List[Int]())
    if curves == 0:
        run.finish()
        kept.give(fields)
        return fields^
    run.load(y_at, y.address, n * curves, y.lent)
    if k == 1:  # (one curve, splrep's) each coefficient is a datum, the last one the first again
        var places = List[Int32](capacity=order)
        for j in range(order):  # admission: the data's numbers
            places.append(Int32(j % (n - 1)))
        run.lay_places(places^)
        run.run[IC_TAKE](order, 1, InterpArgs(y_at, c_at, 0, 0, n, order, 0, 0, 0, 1))
    elif not spline_around(run, 0, t_at, y_at, kept_at, c_at, k, n, at.before, at.after):
        raise Error("LinAlgError: Colocation matrix is singular.")
    run.take_rows(c_at, order, order + padded, curves, dst, kept.there)
    kept.give(fields)
    return fields^


def fn_make_interp_spline[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """Arrays x, y, t, then the orders and the values of the derivatives at the first site and at the last. 0 k, 1 the axis,
    2 bc_type at the start (-1 None), 3 at the end (-2: the same), 4 check_finite."""
    var where = String("mojolearn.interpolate.make_interp_spline")
    var x = _sites(InterpArray(a, q, 0), where)
    var y = InterpArray(a, q, 1)
    ip_needed(y, where, String("y"))
    var at = Middle(y.dims, q[unsafe_offset=IP_P + 1], where)
    var n = x.n
    var k = q[unsafe_offset=IP_P]
    if at.n != n:
        raise Error("ValueError: Shapes of x " + String(n) + " and y " + String(at.n) + " are incompatible")
    if n == 0:
        raise Error("ValueError: " + where + ": x is empty")
    _degree(k)
    if q[unsafe_offset=IP_P + 4] != 0:
        ip_finite(y, String("ValueError: Array must not contain infs or nans."))
    var start = q[unsafe_offset=IP_P + 2]
    var end = q[unsafe_offset=IP_P + 3] if q[unsafe_offset=IP_P + 3] > -2 else start
    var knots = InterpArray(a, q, 2)
    if start == END_PERIODIC or end == END_PERIODIC:
        if start != end:
            raise Error("ValueError: Unknown boundary condition : 'periodic' holds at both ends or at neither")
        for given in range(3, 7):  # small-loop(the four arrays of derivatives at the ends)
            if InterpArray(a, q, given).given:
                raise Error("ValueError: " + where + ": give bc_type or derivatives at the ends, not both")
        if knots.given:
            raise Error("NotImplementedError: For periodic case t is constructed automatically and can not be passed "
                        + "manually")
        if not ends_meet[DEVICE](y, at):
            raise Error("ValueError: First and last points does not match while periodic case expected")
        if k >= 2:
            if n < 2:
                raise Error("ValueError: " + where + ": a periodic spline needs at least 2 data points")
            return _around[DEVICE](x, y, at, k, 0, List[String]())
        start = -1  # (degrees 0 and 1 have no condition at an end)
        end = -1
    var orders = List[Float64]()
    var left = _conditions(a, q, start, 3, at, k, x.low, where, String("l"), orders)
    var right = _conditions(a, q, end, 5, at, k, x.high, where, String("r"), orders)
    var given_knots = List[Places]()  # the caller's knots, or none
    var form = KNOTS_BETWEEN
    if k == 0 and (knots.given or left + right > 0):
        raise Error("ValueError: Too much info for k=0: t and bc_type can only be None.")
    if k == 1 and not knots.given and left + right > 0:
        raise Error("ValueError: Too much info for k=1: bc_type can only be None.")
    if knots.given:
        var t = Places(knots, where, String("t"), k)
        if t.state == ORDER_FALLS or t.state == ORDER_BROKEN:
            raise Error("ValueError: Expect t to be a 1-D sorted array_like.")
        if t.n < n + k + 1:
            raise Error("ValueError: Got " + String(t.n) + " knots, need at least " + String(n + k + 1) + ".")
        if x.low < t.low or x.high > t.high:
            raise Error("ValueError: Out of bounds w/ x.")
        given_knots.append(t^)
    elif k == 0:
        form = KNOTS_SITES
    elif left + right > 0:
        form = KNOTS_ENDS
    elif n < k + 1:
        raise Error("ValueError: Got " + String(n) + " data points, a spline of degree " + String(k) + " needs at least "
                    + String(k + 1))
    var total = given_knots[0].n if knots.given else knot_count(n, k, form)
    var order = total - k - 1
    if order - n != left + right:
        raise Error("ValueError: The number of derivatives at boundaries does not match: expected " + String(order - n)
                    + ", got " + String(left) + "+" + String(right))
    var fields = _spline_fields(List[String]())
    var first_values = InterpArray(a, q, 4)
    var last_values = InterpArray(a, q, 6)
    var kept = LentAnswers(y.lent or x.lent or knots.lent or first_values.lent or last_values.lent)
    var curves = at.curves()
    var y_at = n
    var t_at = y_at + n * curves
    var orders_at = t_at + total
    var left_at = orders_at + left + right
    var right_at = left_at + left * curves
    var c_at = right_at + right * curves
    var out_at = c_at + order * curves
    var run = InterpRun[DEVICE](out_at)
    if knots.given:
        given_knots[0].write(kept, fields, 0)
        x.lay(run, 0)
        given_knots[0].lay(run, t_at)
    else:
        _lay_knots_answered(run, kept, fields, x, 0, t_at, k, form)
    var dst = _mint_spline(kept, fields, k, order, y, at)
    if curves == 0:
        run.finish()
        kept.give(fields)
        return fields^
    run.load(y_at, y.address, n * curves, y.lent)
    run.put(orders_at, orders^)
    if left > 0:
        _lay_conditions(run, left_at, first_values, left * curves)
    if right > 0:
        _lay_conditions(run, right_at, last_values, right * curves)
    if not spline_through(run, 0, t_at, y_at, -1, k, n, at.before, at.after, left, right, orders_at, left_at, right_at):
        raise Error("LinAlgError: Colocation matrix is singular.")
    _front(run, c_at, order, order, curves, dst, kept.there)
    kept.give(fields)
    return fields^


def _front[DEVICE: Bool](mut run: InterpRun[DEVICE], c_at: Int, order: Int, total: Int, curves: Int, dst: Int,
                         stays: Bool) raises:
    """The coefficients in the lines of y, with their axis in front, to dst, `total` rows with zeros after the `order` there are;
    `stays`: dst is the answer's device memory. Waits."""
    run.run[IC_LINES](curves * order, 2, InterpArgs(0, 0, 0, c_at, 0, order, 0, 0, 0, curves, curves, 1))
    run.take_rows(c_at, order, total, curves, dst, stays)


def _weights(array: InterpArray, m: Int, where: String) raises -> List[Float64]:
    """The weights, ones where none are given."""
    if not array.given:
        return List[Float64](length=m, fill=1.0)
    var w = ip_line(array, where, String("w"))
    if len(w) != m:
        raise Error("ValueError: Shapes of x " + String(m) + " and w " + String(len(w)) + " are incompatible")
    for i in range(m):  # admission: the weights
        if not (w[i] >= 0.0 and w[i] <= 1.7976931348623157e308):
            raise Error(_bad_weights(where))
    return w^


def _bad_weights(where: String) -> String:
    return "ValueError: " + where + ": the weights must be finite and not negative"


def _weights_checked(array: InterpArray, m: Int, where: String, least: Float64 = 0.0) raises:
    """`_weights`' checks of weights that a run reads where they lie (`_lay_weights`); least, the smallest number above 0: none
    may be 0 (scipy's refusal then)."""
    if not array.given:
        return
    if len(array.dims) != 1:
        raise Error("ValueError: " + where + ": w must be 1-dimensional")
    if array.count() != m:
        raise Error("ValueError: Shapes of x " + String(m) + " and w " + String(array.count()) + " are incompatible")
    ip_finite(array, _bad_weights(where))
    if ip_outside(array, 0, 1, m, 0.0, 1.7976931348623157e308):
        raise Error(_bad_weights(where))
    if least > 0.0 and ip_outside(array, 0, 1, m, least, 1.7976931348623157e308):
        raise Error("ValueError: Invalid vector of weights")


def _lay_weights[DEVICE: Bool](mut run: InterpRun[DEVICE], at: Int, array: InterpArray, m: Int) raises:
    """The m weights, ones where none are given, to the words from `at` on."""
    if array.given:
        run.load(at, array.address, m, array.lent)
    else:
        run.fill(at, m, 1.0)


comptime _NOT_WHITNEY = "ValueError: Interior knots t must satisfy Schoenberg-Whitney conditions"
comptime _UNDETERMINED = "LinAlgError: the data do not determine the spline: an interval between knots needs data sites of its own (Schoenberg and Whitney's condition)"


struct FitKnots(Movable):
    """The knots of a least-squares spline (lane w1281): the caller's, all of them, or those inside with the ends k + 1 times
    around them; on the host, or, where the caller's lie on the device, there."""
    var given: Places
    #: how often each end stands around the caller's (0: they hold the ends)
    var around: Int
    var low: Float64
    var high: Float64
    var n: Int

    def __init__(out self, var given: Places, around: Int, low: Float64, high: Float64):
        self.n = given.n + 2 * around
        self.given = given^
        self.around = around
        self.low = low
        self.high = high

    def numbers(self) -> List[Float64]:
        """The knots of a host array."""
        var t = List[Float64](length=self.around, fill=self.low)
        t.extend(self.given.words.copy())
        t.extend(List[Float64](length=self.around, fill=self.high))
        return t^

    def lay[DEVICE: Bool](self, mut run: InterpRun[DEVICE], at: Int) raises:
        """The knots to the words of the run from `at` on."""
        if not self.given.lent:
            run.put(at, self.numbers())
            return
        run.fill(at, self.around, self.low)
        run.load(at + self.around, self.given.address, self.given.n, True)
        run.fill(at + self.around + self.given.n, self.around, self.high)


def _least_squares[DEVICE: Bool](x: Places, y: InterpArray, at: Middle, weights: InterpArray, t: FitKnots, k: Int, t_dst: Int,
                                 dst: Int, stays: Bool, padded: Int, by_qr: Bool, mut fp: List[Float64], refusal: String) raises:
    """The least-squares spline on the knots t: its coefficients at dst (`padded` rows, zeros after the n; `stays`: device memory),
    and with one curve fp the sum of the squared weighted residuals; the knots at device t_dst (0: nowhere). by_qr: the QR of the
    observation matrix; else the normal equations. `refusal` where a B-spline has no site of its own, which is asked where the
    sites, the weights and the knots lie: on the host if all three do."""
    var n = t.n - k - 1
    var there = x.lent or weights.lent or t.given.lent
    if not there and not sites_determine(x.words, _weights(weights, x.n, refusal), t.numbers(), k):
        raise Error(refusal)
    var fit = LeastSquares(x.n, k, at.before, at.after, n, False)
    var curves = at.curves()
    var qr_at = fit.end + n * curves
    var own_at = qr_at + (qr_words(fit, n) if by_qr else 0)
    var run = InterpRun[DEVICE](own_at + (sites_there_words(x.n, n) if there else 0))
    if x.lent:
        run.load(fit.x_at, x.address, x.n, True)
    else:
        run.put(fit.x_at, x.words.copy())
    run.load(fit.y_at, y.address, x.n * curves, y.lent)
    _lay_weights(run, fit.w_at, weights, x.n)
    t.lay(run, fit.t_at)
    if there and not sites_there(run, fit, n, own_at):
        raise Error(refusal)
    if t_dst != 0:
        run.take(fit.t_at, t.n, t_dst, True)
    var solved: Bool
    if by_qr:
        solved = qr_solve(run, fit, n, qr_at)
    else:
        fit.table(run, n)
        solved = fit.solve(run, n, 0)
    if not solved:
        raise Error("LinAlgError: the B-splines at the data sites are not independent to working precision (method='qr' keeps "
                    + "twice the digits that method='norm-eq' keeps)")
    if len(fp) > 0:
        var parts = fit.residuals(run, n)
        for g in range(len(parts)):  # small-loop(one number an interval)
            fp[0] += parts[g]
    _front(run, fit.end, n, padded, curves, dst, stays)


def fn_make_lsq_spline[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """Arrays x, y, t, w. 0 k, 1 the axis, 2 check_finite, 3 the method (1 'qr', 0 'norm-eq')."""
    var where = String("mojolearn.interpolate.make_lsq_spline")
    var x = _sites(InterpArray(a, q, 0), where)
    var y = InterpArray(a, q, 1)
    ip_needed(y, where, String("y"))
    var at = Middle(y.dims, q[unsafe_offset=IP_P + 1], where)
    var k = q[unsafe_offset=IP_P]
    _degree(k)
    if x.n < k + 1:
        raise Error("ValueError: Need more x points.")
    var t = Places(InterpArray(a, q, 2), where, String("t"), k)
    if t.state == ORDER_FALLS or t.state == ORDER_BROKEN:
        raise Error("ValueError: Expect t to be a 1D strictly increasing sequence.")
    if at.n != x.n:
        raise Error("ValueError: Shapes of x " + String(x.n) + " and y " + String(at.n) + " are incompatible")
    if t.n < 2 * k + 2:
        raise Error("ValueError: Need at least " + String(2 * k + 2) + " knots for degree " + String(k))
    if x.low < t.low or x.high > t.high:
        raise Error("ValueError: Out of bounds w/ x.")
    if q[unsafe_offset=IP_P + 2] != 0:
        ip_finite(y, String("ValueError: Array must not contain infs or nans."))
    var weights = InterpArray(a, q, 3)
    _weights_checked(weights, x.n, where)
    var n = t.n - k - 1
    var fields = _spline_fields(List[String]())
    var kept = LentAnswers(y.lent or x.lent or weights.lent or t.lent)
    var t_dst = 0
    if t.lent:
        t_dst = kept.alloc(fields, 0, ip_one(t.n))
    else:
        ip_write(fields, 0, t.words, ip_one(t.n))
    var dst = _mint_spline(kept, fields, k, n, y, at)
    var knots = FitKnots(t^, 0, 0.0, 0.0)
    if at.curves() > 0:
        var none = List[Float64]()
        _least_squares[DEVICE](x, y, at, weights, knots, k, t_dst, dst, kept.there, n, q[unsafe_offset=IP_P + 3] != 0, none,
                               String(_UNDETERMINED))
    elif t_dst != 0:
        ip_words_there(t_dst, knots.given.address, knots.n, True)
        ip_ended[DEVICE](kept, fields)
        return fields^
    kept.give(fields)
    return fields^


# ---------------------------------------------------------------- smoothing


def fn_make_smoothing_spline[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """Arrays x, y, w. 0 the axis, 1 whether lam (float 0) is given."""
    var where = String("mojolearn.interpolate.make_smoothing_spline")
    var x = Places(InterpArray(a, q, 0), where, String("x"))
    if x.state != ORDER_RISES:
        raise Error("ValueError: ``x`` should be an ascending array")
    var y = InterpArray(a, q, 1)
    ip_needed(y, where, String("y"))
    var at = Middle(y.dims, q[unsafe_offset=IP_P], where)
    var n = x.n
    if at.n != n:
        raise Error("ValueError: ``x`` should be 1D and x.shape = (" + String(n) + ",) == y.shape along the axis ("
                    + String(at.n) + ")")
    ip_finite(y, "ValueError: " + where + ": y must be finite")
    var weights = InterpArray(a, q, 2)
    _weights_checked(weights, n, where, dv(UInt64(1)))
    if n <= 4:
        raise Error("ValueError: ``x`` and ``y`` length must be at least 5")
    var given = q[unsafe_offset=IP_P + 1] != 0
    if given and not (f[unsafe_offset=0] >= 0.0 and f[unsafe_offset=0] <= 1.7976931348623157e308):
        raise Error("ValueError: Regularization parameter should be non-negative")
    var curves = at.curves()
    var extra: List[String] = [String("lam")]
    var fields = _spline_fields(extra)
    var kept = LentAnswers(y.lent or x.lent or weights.lent)
    var systems = 1 if given else curves
    var order = n - 2
    var y_at = n
    var w_at = y_at + n * curves
    var lam_at = w_at + n
    var tried = curves * _GCV_TRIED
    var tried_at = lam_at + max(systems, 1)
    var scores_at = tried_at + tried
    var scratch_at = scores_at + tried
    var smooth_at = scratch_at + (0 if given else tried * 4 * order)
    var t_at = smooth_at + n * curves
    var orders_at = t_at + n + 6
    var ends_at = orders_at + 2
    var c_at = ends_at + 2 * curves
    var chosen = List[Float64](length=max(systems, 1), fill=f[unsafe_offset=0] if given else 0.0)
    var run = InterpRun[DEVICE](c_at + (n + 2) * curves)
    _lay_knots_answered(run, kept, fields, x, 0, t_at, 3, KNOTS_ENDS)
    var dst = _mint_spline(kept, fields, 3, n + 2, y, at)
    if curves == 0:
        run.finish()
    else:
        run.load(y_at, y.address, n * curves, y.lent)
        _lay_weights(run, w_at, weights, n)
        if not given:
            _cross_validate(run, chosen, n, curves, at.after, y_at, w_at, tried_at, scores_at, scratch_at)
        run.put(lam_at, chosen.copy())
        run.system(3 * order * systems, order * curves)
        run.run[IC_SMOOTH_ROW](3 * order * systems + order * curves, 40,
                               InterpArgs(0, y_at, 0, w_at, n, 0, lam_at, systems, 0, at.after, curves))
        if not run.solve_definite(systems, order, 2, curves):
            raise Error("ValueError: Seems like the problem is ill-posed")
        run.run[IC_SMOOTH_VALUE](n * curves, 16, InterpArgs(0, y_at, smooth_at, w_at, n, 0, lam_at, systems, 0, at.after,
                                                            curves))
        # the natural cubic spline through the smoothed values, whose second derivative is 0 at both ends
        var second: List[Float64] = [dv(UInt64(2)), dv(UInt64(2))]
        run.put(orders_at, second^)
        run.put(ends_at, List[Float64](length=2 * curves, fill=0.0))
        if not spline_through(run, 0, t_at, smooth_at, c_at, 3, n, 1, curves, 1, 1, orders_at, ends_at, ends_at + curves):
            raise Error("LinAlgError: Colocation matrix is singular.")
        run.take(c_at, (n + 2) * curves, dst, kept.there)
        run.finish()
    # the parameter used: one number, or one a curve
    var shape = List[Int]()
    if not given:
        for d in range(len(y.dims)):  # small-loop(the axes)
            if d != at.axis:
                shape.append(y.dims[d])
    if given or curves > 0:
        ip_write(fields, 3, chosen, shape)
    else:
        _ = fields.alloc(3, shape)
    kept.give(fields)
    return fields^


def _cross_validate[DEVICE: Bool](mut run: InterpRun[DEVICE], mut chosen: List[Float64], n: Int, curves: Int, after: Int,
                                  y_at: Int, w_at: Int, tried_at: Int, scores_at: Int, scratch_at: Int) raises:
    """Each curve's parameter of the least cross-validation score on (0, n]: _GCV_TRIED of them evenly in the logarithm from
    1e-12 n to n, then as many between the two neighbours of the best one, _GCV_ROUNDS rounds. The least of equal scores
    is the first. One launch a round: a thread a curve and parameter."""
    var low = List[Float64](length=curves, fill=dv(dlog(dw(1e-12 * Float64(n)))))
    var high = List[Float64](length=curves, fill=dv(dlog(dw(Float64(n)))))
    var last = dw(Float64(_GCV_TRIED - 1))
    for round_number in range(_GCV_ROUNDS):  # driver-loop: over the rounds of the search
        var tried = List[Float64](capacity=curves * _GCV_TRIED)
        var steps = List[Float64](capacity=curves)
        for v in range(curves):  # small-loop(the parameters tried)
            var step = dv(ddiv(dw(high[v] - low[v]), last))
            steps.append(step)
            for e in range(_GCV_TRIED):
                tried.append(dv(dexp(dw(low[v] + dv(dmul(dw(Float64(e)), dw(step)))))))
        run.put(tried_at, tried.copy())
        run.run[IC_GCV](curves * _GCV_TRIED, 200 * n, InterpArgs(0, y_at, 0, w_at, n, scratch_at, tried_at, _GCV_TRIED,
                                                                 scores_at, after))
        var scores = run.values(scores_at, curves * _GCV_TRIED)
        for v in range(curves):  # small-loop(the parameters tried)
            var best = 0
            for e in range(1, _GCV_TRIED):
                var own = scores[v * _GCV_TRIED + e]
                if own < scores[v * _GCV_TRIED + best] or scores[v * _GCV_TRIED + best] != scores[v * _GCV_TRIED + best]:
                    best = e
            chosen[v] = tried[v * _GCV_TRIED + best]
            var middle = low[v] + dv(dmul(dw(Float64(best)), dw(steps[v])))
            var top = high[v]
            var bottom = low[v]
            low[v] = max(middle - steps[v], bottom)
            high[v] = min(middle + steps[v], top)


def _inner_knots(array: InterpArray, low: Float64, high: Float64, where: String) raises -> List[Float64]:
    """The interior knots of a least-squares fit on [low, high], checked."""
    var inner = ip_line(array, where, String("t"))
    for i in range(len(inner)):  # admission: the knots
        if not (inner[i] > (inner[i - 1] if i > 0 else low) and inner[i] < high):
            raise Error(_NOT_WHITNEY)
    return inner^


def _held_knots(array: InterpArray, k: Int, m: Int, low: Float64, high: Float64, where: String) raises -> List[Float64]:
    """The knots of an earlier fit of the same m data on [low, high], checked: the ends k + 1 times, those inside ascending,
    no more than the spline through the data has."""
    var t = ip_line(array, where, String("t"))
    var n = len(t) - k - 1
    var fits = n >= k + 1 and n <= m
    if fits:
        for i in range(k + 1):  # small-loop(the ends' knots)
            fits = fits and t[i] == low and t[n + i] == high
        for i in range(k, n):  # admission: the knots
            fits = fits and t[i] < t[i + 1]
    if not fits:
        raise Error("ValueError: " + where + ": with task=1 t holds the knots of an earlier fit of the same data, degree and "
                    + "interval")
    return t^


def _kept_spline[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, where: String) raises -> FnResult:
    """The spline t, c, k of a fit on given knots as it is, with scipy's warning: no other smoothing factor changes it. Its
    residual is the data's. Arrays x, y, w, t, c; 0 k."""
    var s = Spline(InterpArray(a, q, 3), InterpArray(a, q, 4), q[unsafe_offset=IP_P], where)
    var names: List[String] = [String("residual")]
    var fields = _spline_fields(names)
    var kept = LentAnswers(s.lent())
    s.t.write(kept, fields, 0)
    var dst = kept.alloc(fields, 1, s.c.dims)
    axes_to_front[DEVICE](s.c.address, s.c.count(), s.c.dims[0], 1, dst, s.c.lent, kept.there)
    _put_int(fields, 2, s.k)
    _residual[DEVICE](s, InterpArray(a, q, 0), InterpArray(a, q, 1), InterpArray(a, q, 2), where, kept, fields, 3)
    kept.give(fields)
    fields.notice(MEMBER_NOTICE_CATEGORY_USER, String("smoothing factor unchanged for LSQ spline with fixed knots"))
    return fields^


def fn_smooth[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, name: String, meets: Bool = False) raises -> FnResult:
    """splrep, univariate_spline_fit, interpolated_univariate_spline_fit and lsq_univariate_spline_fit. Arrays x, y, w, t (the
    interior knots of a least-squares fit; univariate_spline_fit's t and c are a spline there is). 0 k, 1 the task (-1: t is
    needed; for univariate_spline_fit scipy's set_smoothing_factor: 1 the search goes on from the knots t, -1 the spline of
    given knots stays as it is), 2 whether s is given (2: it is len(w)), 3 and 4 whether xb and xe are, 5 splrep's per;
    floats s, xb, xe. meets: s is 0, the spline through the data."""
    var where = "mojolearn.interpolate." + name
    var again = name == "univariate_spline_fit"  # (a fit that takes a spline there is)
    if again and q[unsafe_offset=IP_P + 1] == -1:
        return _kept_spline[DEVICE](a, q, where)
    var x = Places(InterpArray(a, q, 0), where, String("x"))
    var y = InterpArray(a, q, 1)
    ip_needed(y, where, String("y"))
    var m = x.n
    if len(y.dims) != 1 or y.count() != m:
        raise Error("ValueError: x and y should have a same length")
    var k = q[unsafe_offset=IP_P]
    if k < 1 or k > 5:
        raise Error("ValueError: k should be 1 <= k <= 5")
    if m <= k:
        raise Error("TypeError: m > k must hold")
    if x.state != ORDER_RISES:
        raise Error("ValueError: " + where + ": x must be finite and strictly increasing")
    ip_finite(y, "ValueError: " + where + ": y must be finite")
    var weights = InterpArray(a, q, 2)
    _weights_checked(weights, m, where)
    var low = f[unsafe_offset=1] if q[unsafe_offset=IP_P + 3] != 0 else x.low
    var high = f[unsafe_offset=2] if q[unsafe_offset=IP_P + 4] != 0 else x.high
    if not (low <= x.low and high >= x.high) or not (high - low <= 1.7976931348623157e308):
        raise Error("ValueError: " + where + ": the interval [" + String(low) + ", " + String(high) + "] must hold every x")
    var s = f[unsafe_offset=0]
    if meets:
        s = 0.0
    elif q[unsafe_offset=IP_P + 2] == 2:
        s = Float64(m)
    elif q[unsafe_offset=IP_P + 2] == 0:
        s = Float64(m) - dsqrt64(Float64(2 * m)) if weights.given else 0.0
    if not (s >= 0.0):
        raise Error("ValueError: s should be s >= 0.0")
    var at = Middle(y.dims, 0, where)
    var interior = InterpArray(a, q, 3)
    var held = List[Float64]()
    if again:
        if q[unsafe_offset=IP_P + 1] == 1:
            held = _held_knots(interior, k, m, low, high, where)
        interior = InterpArray()
    if q[unsafe_offset=IP_P + 1] == -1 and not interior.given:
        raise Error("TypeError: Knots must be given for task=-1")
    var names: List[String] = [String("residual")]
    var kept = LentAnswers(y.lent or x.lent or weights.lent)
    if q[unsafe_offset=IP_P + 5] != 0:  # (splrep's per)
        if q[unsafe_offset=IP_P + 3] != 0 or q[unsafe_offset=IP_P + 4] != 0:
            raise Error("ValueError: " + where + ": with per=1 the period is x[-1] - x[0]; xb and xe are not taken")
        if not interior.given and s == 0.0:
            return _around[DEVICE](x, y, at, k, k + 1, names)
        var closed = List[Float64]()
        if interior.given:  # (the least-squares spline on them)
            closed = List[Float64](length=k + 1, fill=low)
            closed.extend(_inner_knots(interior, low, high, where))
            closed.extend(List[Float64](length=k + 1, fill=high))
            close_ring(closed, k, low, high)
        var job = CurveJob(x.home(), y.copy(), _weights(weights, m, where), k, 0.0 if interior.given else s, low, high, True)
        job.given = closed^
        var answer = curves_on_knots[DEVICE](job)
        if not answer.made:
            raise Error(_UNDETERMINED)
        var made = _spline_fields(names)
        ip_write(made, 0, answer.t, ip_one(len(answer.t)))
        # (FITPACK's zeros behind the coefficients)
        answer.c.write(kept, made, 1, ip_one(len(answer.t)), len(answer.t) - answer.c.count)
        _put_int(made, 2, k)
        ip_write(made, 3, List[Float64](length=1, fill=answer.fp), List[Int]())
        kept.give(made)
        return made^
    var fields = _spline_fields(names)
    var fp = List[Float64](length=1, fill=0.0)
    if interior.given:  # a least-squares spline on the caller's knots
        var inside = Places(interior, where, String("t"))
        if inside.n > 0 and not (inside.state == ORDER_RISES and inside.low > low and inside.high < high):
            raise Error(_NOT_WHITNEY)
        kept.there = kept.there or inside.lent
        var lent = inside.lent
        var t = FitKnots(inside^, k + 1, low, high)
        var total = t.n
        var t_dst = 0
        if lent:
            t_dst = kept.alloc(fields, 0, ip_one(total))
        else:
            ip_write(fields, 0, t.numbers(), ip_one(total))
        var c = kept.alloc(fields, 1, ip_one(total))
        _put_int(fields, 2, k)
        _least_squares[DEVICE](x, y, at, weights, t, k, t_dst, c, kept.there, total, True, fp, String(_NOT_WHITNEY))
        ip_write(fields, 3, fp, List[Int]())
        kept.give(fields)
        return fields^
    var fit = LeastSquares(m, k, 1, 1, m)
    var knots_at = fit.end + m
    var total = m + k + 1
    var run = InterpRun[DEVICE](knots_at + total + 2)
    run.load(fit.y_at, y.address, m, y.lent)
    _lay_weights(run, fit.w_at, weights, m)
    if s == 0.0 and x.lent:  # the spline through the data: its knots are made where the places lie
        var ends: List[Float64] = [low, high]
        run.put(knots_at + total, ends^)
        x.lay(run, fit.x_at)
        run.run[IC_KNOTS](total, 4, InterpArgs(fit.x_at, knots_at, knots_at + total, knots_at + total + 1, m, k, KNOTS_BETWEEN))
        run.take(knots_at, total, kept.alloc(fields, 0, ip_one(total)), True)
        if not spline_through(run, fit.x_at, knots_at, fit.y_at, -1, k, m, 1, 1):
            raise Error("LinAlgError: Colocation matrix is singular.")
    else:
        var sites = x.home()  # (the search for knots cuts the intervals at the sites one after the other, on the host)
        run.put(fit.x_at, sites.copy())
        var t = List[Float64]()
        var through = s == 0.0
        if not through:
            var smooth = smooth_by_knots(run, fit, sites, low, high, s, held^)
            if not smooth.made:
                raise Error(_UNDETERMINED)
            through = smooth.interpolates
            fp[0] = 0.0 if through else smooth.residual
            t = smooth.t.copy()
        if through:
            t = not_a_knot(sites, k, low, high)
            run.put(knots_at, t.copy())
            if not spline_through(run, fit.x_at, knots_at, fit.y_at, -1, k, m, 1, 1):
                raise Error("LinAlgError: Colocation matrix is singular.")
        total = len(t)
        ip_write(fields, 0, t, ip_one(total))
    var c = kept.alloc(fields, 1, ip_one(total))
    _put_int(fields, 2, k)
    _front(run, fit.end, total - k - 1, total, 1, c, kept.there)
    ip_write(fields, 3, fp, List[Int]())
    kept.give(fields)
    return fields^
