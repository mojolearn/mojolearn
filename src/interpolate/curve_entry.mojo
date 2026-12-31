# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SMOOTHING ON KNOTS CHOSEN BY SCIPY'S RULE, THE FUNCTIONS (lane w806, 2026-12-23): generate_knots, make_splrep, make_splprep
and splprep (the first two from lane w804's make_splrep). Each checks its request in scipy's words (interpolate/admit.mojo)
and hands the data to interpolate/curve_run.mojo, or, at s = 0, to make_interp_spline's own driver. No state.

A CURVE'S PARAMETER, where none is given, is the length of the chords up to each point over the whole: a running sum, made
once a call (`_Laid.places`) in the parts and the order of interpolate/piece_cells.mojo `ic_scan` on every column. A GPU call lays
the points and makes the parameter on the device, wherever the coordinates lie. At s = 0 lent places, and the parameter of a
lent curve, stay there and the knots are made there (`_through_there`); above it they come home, for the rounds choose the knots
among them one interval after the other."""
from core.d64_words import dsqrt, dv, dw
from core.device_lent import LentAnswers
from core.fn_entry_kit import FN_F64, FN_I64, FnF64Ptr, FnIntPtr, FnResult
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_RUNTIME
from interpolate.admit import (
    Held, IP_P, InterpArray, Middle, ORDER_BROKEN, ORDER_FALLS, ORDER_REPEATS, ip_finite, ip_items, ip_line, ip_needed, ip_one,
    ip_order, ip_write,
)
from interpolate.alias_entry import InterpRequest
from interpolate.curve_run import CurveJob, close_ring, curves_on_knots, curves_through, knots_of_rounds
from interpolate.knot_cells import knot_count
from interpolate.piece_entry import _constants, axis_turned
from interpolate.places import Places
from interpolate.run import InterpRun
from interpolate.spline_entry import _put_int, ends_meet, fn_make_interp_spline
from interpolate.spline_run import (
    circle_knots, circle_words, close_to, sites_determine, spline_around, spline_through, through_knots,
)
from interpolate.words import (
    IC_AXIS, IC_CHORD, IC_KNOTS, IC_PART, IC_TAKE, IP_RUN, InterpArgs, KNOTS_BETWEEN, KNOTS_RING, KNOTS_SITES,
)

comptime _INF = Float64(1.7976931348623157e308)  # above it: infinite


def _weights_of(array: InterpArray, m: Int, where: String) raises -> List[Float64]:
    """scipy's checks of the weights: ones where none are given."""
    if not array.given:
        return List[Float64](length=m, fill=1.0)
    var w = ip_line(array, where, String("w"))
    if len(w) != m:
        raise Error("ValueError: Weights is incompatible: w has " + String(len(w)) + " values, x " + String(m) + ".")
    var some = False
    for i in range(m):  # admission: the weights
        if not (abs(w[i]) <= _INF):
            raise Error("ValueError: " + where + ": the weights must be finite")
        if w[i] < 0.0:
            raise Error("ValueError: Weights must be non-negative")
        some = some or w[i] > 0.0
    if not some:
        raise Error("ValueError: All weights are zero.")
    return w^


def _degree_of(k: Int) raises:
    if k < 0:
        raise Error("ValueError: Expect non-negative k.")


def _rising(state: Int, where: String, name: String) raises:
    """scipy's refusals of places that stand as `state` says (ORDER_*)."""
    if state == ORDER_BROKEN:
        raise Error("ValueError: " + where + ": " + name + " must be finite")
    if state == ORDER_FALLS:
        raise Error("ValueError: Expect `x` to be an ordered 1D sequence.")
    if state == ORDER_REPEATS:
        raise Error("ValueError: " + where + ": two points have the same place " + name)


def _interval(x: Places, given_low: Bool, low_word: Float64, given_high: Bool, high_word: Float64, where: String,
              mut low: Float64, mut high: Float64) raises:
    low = low_word if given_low else x.low
    high = high_word if given_high else x.high
    if not (low <= x.low and high >= x.high) or not (high - low <= _INF):
        raise Error("ValueError: " + where + ": the interval [" + String(low) + ", " + String(high) + "] must hold every point")


def _interval_through(x: Places, ring: Bool, given_low: Bool, low_word: Float64, given_high: Bool, high_word: Float64,
                      where: String, mut low: Float64, mut high: Float64) raises:
    """`_interval` of a spline through the data (s = 0): an end given is the end's knot, as FITPACK's; SciPy's make_splrep and
    make_splprep pass over it there. A closed spline's period is the data's."""
    _interval(x, given_low, low_word, given_high, high_word, where, low, high)
    if ring and not (low == x.low and high == x.high):
        raise Error("ValueError: " + where + ": a periodic spline through data has their first and last place as its interval, "
                    + "got [" + String(low) + ", " + String(high) + "]")


def _ends_agree[DEVICE: Bool](values: InterpArray, where: String) raises:
    """scipy's numpy.allclose(first, last, atol=1e-15) of a periodic curve, its points along the first axis."""
    if not ends_meet[DEVICE](values, Middle(values.dims, 0, where)):
        raise Error("ValueError: First and last points does not match which is required for `bc_type='periodic'`.")


def _knots_wanted(mut job: CurveJob, nest_given: Bool, nest: Int, knots: InterpArray, where: String) raises:
    """scipy's nest and t: a limit of the knots the rule adds, or every knot of the spline."""
    var least = 2 * (job.k + 1)
    if nest_given:
        if nest < least:
            raise Error("ValueError: `nest` too small: nest = " + String(nest) + " < 2*(k+1) = " + String(least) + ".")
        if knots.given:
            raise Error("ValueError: Either supply `t` or `nest`.")
        job.nest = nest
    if not knots.given:
        return
    var t = ip_line(knots, where, String("t"))
    var n = len(t) - job.k - 1
    var most = len(job.x) + job.k - 1 if job.periodic else len(job.x)
    var fits = n >= job.k + 1 and n <= most and ip_order(t) != ORDER_BROKEN
    if fits:
        for i in range(job.k, n):  # admission: the knots
            fits = fits and t[i] < t[i + 1]
        fits = fits and t[job.k] <= job.x[0] and t[n] >= job.x[len(job.x) - 1]
    if fits and job.periodic:
        fits = t[job.k] == job.low and t[n] == job.high
        var closed = t.copy()
        close_ring(closed, job.k, job.low, job.high)
        for i in range(len(t)):  # admission: the knots of the other end, a period away
            fits = fits and abs(closed[i] - t[i]) <= 1e-9 * (job.high - job.low)
    if not fits:
        raise Error("ValueError: " + where + ": t must hold every knot of the spline, those of the interval ascending, the "
                    + "interval holding the data, from " + String(least) + " to " + String(most + job.k + 1) + " in all"
                    + (", those beyond its ends a period away" if job.periodic else ""))
    if not job.periodic and not sites_determine(job.x, job.w, t, job.k):
        raise Error("ValueError: Interior knots t must satisfy Schoenberg-Whitney conditions")
    job.given = t^


def _missed(mut fields: FnResult, fp: Float64, s: Float64):
    """scipy's warning where the knots do not reach s."""
    if fp > s + close_to(s):
        fields.notice(MEMBER_NOTICE_CATEGORY_RUNTIME, "the least-squares spline on these knots leaves a weighted sum of squared "
                      + "residuals of " + String(fp) + ", more than s = " + String(s) + ": it is the answer")


def _solved(made: Bool, where: String) raises:
    if not made:
        raise Error("LinAlgError: " + where + ": the data do not determine the spline: an interval between knots needs data "
                    + "sites of its own (Schoenberg and Whitney's condition)")


def _through_between[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, k: Int, periodic: Bool, where: String) raises -> FnResult:
    """make_splrep's spline through the data (s = 0) on the interval it is given (fn_generate_knots' words)."""
    var x = Places(InterpArray(a, q, 0), where, String("x"))
    var y = InterpArray(a, q, 1)
    var m = x.n
    _degree_of(k)
    ip_needed(y, where, String("y"))
    if len(y.dims) == 0 or y.dims[0] != m or y.count() == 0:
        raise Error("ValueError: Data is incompatible: x has " + String(m) + " places, y "
                    + String(y.dims[0] if len(y.dims) > 0 else 0) + ".")
    if m < k + 1 or (periodic and m < 2):
        raise Error("ValueError: " + where + ": a spline of degree " + String(k) + " needs at least " + String(max(k + 1, 2))
                    + " points, got " + String(m))
    _rising(x.state, where, String("x"))
    ip_finite(y, "ValueError: " + where + ": y must be finite")
    if periodic:
        _ends_agree[DEVICE](y, where)
    var low = 0.0
    var high = 0.0
    _interval_through(x, periodic and k > 1, q[unsafe_offset=IP_P + 3] != 0, f[unsafe_offset=1], q[unsafe_offset=IP_P + 4] != 0, f[unsafe_offset=2], where, low, high)
    if x.lent:
        var extents = y.dims.copy()
        extents[0] = knot_count(m, k, _knots_kind(k, periodic)) - k - 1
        return _through_there[DEVICE](x, y, k, periodic, low, high, extents, False, List[String]())
    var answer = curves_through[DEVICE](x.words, y, k, periodic, low, high)
    if not answer.made:
        raise Error("LinAlgError: Colocation matrix is singular.")
    var shape = y.dims.copy()
    shape[0] = len(answer.t) - k - 1
    return _spline_answer(answer.t, answer.c, shape, k, List[String](), y.lent)


def _knots_kind(k: Int, periodic: Bool) -> Int:
    """The knots of `curves_through`'s splines (KNOTS_*)."""
    if k == 0:
        return KNOTS_SITES
    return KNOTS_RING if periodic and k >= 2 else KNOTS_BETWEEN


def _through_there[DEVICE: Bool](mut u: Places, values: InterpArray, k: Int, periodic: Bool, low: Float64, high: Float64,
                                 shape: List[Int], turned: Bool, extra: List[String]) raises -> FnResult:
    """`curves_through` and `_spline_answer` of places that lie on the device, where t, c and, with a field more, u then stay;
    turned: the coefficients a curve a row. The caller writes the fields after that one."""
    var m = u.n
    var curves = values.count() // m
    var kind = _knots_kind(k, periodic)
    var ring = kind == KNOTS_RING
    var total = knot_count(m, k, kind)
    var n = total - k - 1
    var t_at = m
    var ends_at = t_at + total
    var y_at = ends_at + 2
    var kept_at = y_at + m * curves
    var c_at = kept_at + (circle_words(m, k, curves) if ring else 0)
    var turned_at = c_at + n * curves
    var run = InterpRun[DEVICE](turned_at + (n * curves if turned else 0))
    var ends: List[Float64] = [low, high]
    run.put(ends_at, ends^)
    run.load(0, u.address, m, u.lent)
    run.run[IC_KNOTS](total, 4 + 4 * k, InterpArgs(0, t_at, ends_at, ends_at + 1, m, k, kind))
    run.load(y_at, values.address, m * curves, values.lent)
    var made = True
    if k == 0:  # each value from its site to the next one
        run.load(c_at, values.address, m * curves, values.lent)
    elif ring:
        made = spline_around(run, 0, t_at, y_at, kept_at, c_at, k, m, 1, curves)
    else:
        made = spline_through(run, 0, t_at, y_at, c_at, k, m, 1, curves)
    if not made:
        raise Error("LinAlgError: Colocation matrix is singular.")
    if turned:
        run.run[IC_AXIS](n * curves, 4, InterpArgs(c_at, turned_at, 0, 0, 0, 0, 0, 0, curves, 1, n))
    var names: List[String] = [String("t"), String("c"), String("k")]
    var kinds: List[Int] = [FN_F64, FN_F64, FN_I64]
    for e in range(len(extra)):  # small-loop(the further fields)
        names.append(extra[e].copy())
        kinds.append(FN_F64)
    var fields = FnResult(names^, kinds^)
    var kept = LentAnswers(True)
    run.take(t_at, total, kept.alloc(fields, 0, ip_one(total)), True)
    run.take(turned_at if turned else c_at, n * curves, kept.alloc(fields, 1, shape), True)
    _put_int(fields, 2, k)
    if len(extra) > 0:
        u.write(kept, fields, 3)
    run.finish()
    kept.give(fields)
    return fields^


def _through[DEVICE: Bool](x: InterpArray, y: InterpArray, k: Int, axis: Int, periodic: Bool) raises -> FnResult:
    """make_interp_spline(x, y, k, axis=axis, bc_type=None or 'periodic')."""
    var call = InterpRequest()
    call.lend(0, x)
    call.lend(1, y)
    call.q[IP_P] = k
    call.q[IP_P + 1] = axis
    call.q[IP_P + 2] = 3 if periodic else 0
    call.q[IP_P + 3] = -2
    call.q[IP_P + 4] = 1
    var made = fn_make_interp_spline[DEVICE](call.addresses(), call.ints())
    call.keep()
    return made^


def _spline_answer[DEVICE: Bool](t: List[Float64], mut c: Held[DEVICE], shape: List[Int], k: Int, extra: List[String],
                                 stays: Bool) raises -> FnResult:
    """t, c and k written, then float64 fields of these names. `stays`: c on the device."""
    var names: List[String] = [String("t"), String("c"), String("k")]
    var kinds: List[Int] = [FN_F64, FN_F64, FN_I64]
    for e in range(len(extra)):  # small-loop(the further fields)
        names.append(extra[e].copy())
        kinds.append(FN_F64)
    var made = FnResult(names^, kinds^)
    ip_write(made, 0, t, ip_one(len(t)))
    var kept = LentAnswers(stays)
    c.write(kept, made, 1, shape)
    _put_int(made, 2, k)
    kept.give(made)
    return made^


def fn_generate_knots[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """generate_knots(x, y, w, xb, xe, k, s, nest, bc_type). Arrays x, y, w; 0 k, 1 whether nest is given, 2 nest, 3 and 4
    whether xb and xe are, 5 bc_type (0 not-a-knot, 1 periodic); floats s, xb, xe. One field a round, knots_<round>."""
    var where = String("mojolearn.interpolate.generate_knots")
    var places = Places(InterpArray(a, q, 0), where, String("x"))
    var x = places.home()  # (the rounds cut the intervals at the sites one after the other, on the host)
    var m = len(x)
    var k = q[unsafe_offset=IP_P]
    var s = f[unsafe_offset=0]
    var periodic = q[unsafe_offset=IP_P + 5] != 0
    var weights = InterpArray(a, q, 2)
    _degree_of(k)
    if m == 0:
        raise Error("ValueError: " + where + ": x is empty")
    _rising(places.state, where, String("x"))
    if m < k + 1 or (periodic and m < 2):
        raise Error("ValueError: " + where + ": a spline of degree " + String(k) + " needs at least " + String(max(k + 1, 2))
                    + " points, got " + String(m))
    var rounds = List[List[Float64]]()
    if s == 0.0:
        if weights.given or q[unsafe_offset=IP_P + 1] != 0:
            raise Error("ValueError: s == 0 is interpolation only")
        var low = 0.0
        var high = 0.0
        _interval_through(places, periodic and k > 1, q[unsafe_offset=IP_P + 3] != 0, f[unsafe_offset=1], q[unsafe_offset=IP_P + 4] != 0, f[unsafe_offset=2], where, low, high)
        rounds.append(circle_knots(x, k) if periodic and k > 1 else through_knots(x, k, low, high))
    else:
        if not (s > 0.0):
            raise Error("ValueError: `s` must be non-negative. Got s = " + String(s))
        var y = InterpArray(a, q, 1)
        ip_needed(y, where, String("y"))
        if len(y.dims) != 1 and len(y.dims) != 2:
            raise Error("ValueError: y.ndim = " + String(len(y.dims)) + " not supported (must be 1 or 2.)")
        if y.dims[0] != m or y.count() == 0:
            raise Error("ValueError: Data is incompatible: x has " + String(m) + " places, y " + String(y.dims[0]) + ".")
        ip_finite(y, "ValueError: " + where + ": y must be finite")
        if periodic:
            _ends_agree[DEVICE](y, where)
        var low = 0.0
        var high = 0.0
        _interval(places, q[unsafe_offset=IP_P + 3] != 0, f[unsafe_offset=1], q[unsafe_offset=IP_P + 4] != 0, f[unsafe_offset=2], where, low, high)
        var w = _weights_of(weights, m, where)
        var job = CurveJob(x^, y^, w^, k, s, low, high, periodic)
        _knots_wanted(job, q[unsafe_offset=IP_P + 1] != 0, q[unsafe_offset=IP_P + 2], InterpArray(), where)
        rounds = knots_of_rounds[DEVICE](job)
    var fields = FnResult(List[String](), List[Int]())
    for r in range(len(rounds)):  # PACK: the rounds' knots
        var which = fields.named("knots_" + String(r), FN_F64)
        ip_write(fields, which, rounds[r], ip_one(len(rounds[r])))
    return fields^


def fn_make_splrep[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """make_splrep(x, y, w, xb, xe, k, s, t, nest, bc_type). Arrays x, y, w, t; the words as fn_generate_knots'."""
    var where = String("mojolearn.interpolate.make_splrep")
    var s = f[unsafe_offset=0]
    if not (s >= 0.0):
        raise Error("ValueError: `s` must be non-negative. Got s = " + String(s))
    var weights = InterpArray(a, q, 2)
    var knots = InterpArray(a, q, 3)
    var k = q[unsafe_offset=IP_P]
    var periodic = q[unsafe_offset=IP_P + 5] != 0
    if s == 0.0:
        if knots.given or weights.given or q[unsafe_offset=IP_P + 1] != 0:
            raise Error("ValueError: s==0 is for interpolation only")
        if q[unsafe_offset=IP_P + 3] != 0 or q[unsafe_offset=IP_P + 4] != 0:
            return _through_between[DEVICE](a, q, f, k, periodic, where)
        return _through[DEVICE](InterpArray(a, q, 0), InterpArray(a, q, 1), k, 0, periodic)
    var places = Places(InterpArray(a, q, 0), where, String("x"))
    var x = places.home()  # (the search for knots cuts the intervals at the sites one after the other, on the host)
    var y = InterpArray(a, q, 1)
    ip_needed(y, where, String("y"))
    if len(y.dims) != 1:
        raise Error("ValueError: " + where + ": y must be 1-dimensional")
    var m = len(x)
    _degree_of(k)
    if y.count() != m:
        raise Error("ValueError: Data is incompatible: x has " + String(m) + " places, y " + String(y.count()) + ".")
    if m < k + 1 or m < 2:
        raise Error("ValueError: " + where + ": a spline of degree " + String(k) + " needs at least " + String(max(k + 1, 2))
                    + " points, got " + String(m))
    _rising(places.state, where, String("x"))
    ip_finite(y, "ValueError: " + where + ": y must be finite")
    if periodic:
        _ends_agree[DEVICE](y, where)
    var low = 0.0
    var high = 0.0
    _interval(places, q[unsafe_offset=IP_P + 3] != 0, f[unsafe_offset=1], q[unsafe_offset=IP_P + 4] != 0, f[unsafe_offset=2], where, low, high)
    var w = _weights_of(weights, m, where)
    var job = CurveJob(x^, y.copy(), w^, k, s, low, high, periodic)
    _knots_wanted(job, q[unsafe_offset=IP_P + 1] != 0, q[unsafe_offset=IP_P + 2], knots, where)
    var answer = curves_on_knots[DEVICE](job)
    _solved(answer.made, where)
    var made = _spline_answer(answer.t, answer.c, ip_one(answer.c.count), k, List[String](), y.lent)
    _missed(made, answer.fp, s)
    return made^


def _curve_checked(items: List[InterpArray], where: String, mut m: Int, mut curves: Int) raises:
    """scipy's checks of a curve's points: one array (D, m) or D arrays of m numbers."""
    if len(items) == 0:
        raise Error("TypeError: " + where + ": x is required")
    var whole = len(items) == 1 and len(items[0].dims) == 2
    curves = items[0].dims[0] if whole else len(items)
    m = items[0].dims[1] if whole else items[0].count()
    for e in range(len(items)):  # small-loop(the coordinates)
        if not whole and (len(items[e].dims) != 1 or items[e].count() != m):
            raise Error("ValueError: " + where + ": x holds one 1-dimensional array a coordinate, all of one length")
        ip_finite(items[e], "ValueError: " + where + ": x must be finite")
    if curves == 0 or m < 2:
        raise Error("ValueError: " + where + ": a curve needs at least two points and one coordinate")


struct _Laid[DEVICE: Bool](Movable):
    """The points of a curve as rows (m, D), at `at` of a run of the call's column that owns them. The parameter is the same
    cells in the same blocks on every column: the same words."""
    var run: InterpRun[Self.DEVICE]
    var at: Int
    #: the lengths along the curve; behind them their blocks and the parameters
    var along: Int
    var m: Int
    var curves: Int

    def __init__(out self, items: List[InterpArray], m: Int, curves: Int, closed: Bool) raises:
        """closed: the last point is the first one (FITPACK's periodic curve)."""
        self.m = m
        self.curves = curves
        var size = m * curves
        var lengths = 2 * m + (m + IP_RUN - 1) // IP_RUN
        comptime if Self.DEVICE:  # the coordinates' rows, the points, the points closed
            self.along = 3 * size
            self.run = InterpRun[Self.DEVICE](self.along + lengths)
            for e in range(len(items)):  # driver-loop: over the coordinates' arrays, or the one
                self.run.load(e * m, items[e].address, items[e].count(), items[e].lent)
            self.at = axis_turned(self.run, 0, curves, m, 1)
            if closed:
                var places = List[Int32](capacity=m)
                for i in range(m - 1):  # admission: the points' numbers
                    places.append(Int32(i))
                places.append(Int32(0))
                self.run.lay_places(places^)
                self.run.run[IC_TAKE](size, 1, InterpArgs(self.at, 2 * size, 0, 0, m, m, 0, 0, 0, curves))
                self.at = 2 * size
        else:
            self.along = size
            self.run = InterpRun[Self.DEVICE](self.along + lengths)
            self.at = 0
            for e in range(curves):  # small-loop(the coordinates)
                var from_at = items[0].f64().unsafe_offset(e * m) if len(items) == 1 else items[e].f64()
                for i in range(m):  # admission: the points laid as rows
                    self.run.w.host[i * curves + e] = dw(from_at[unsafe_offset=i])
                if closed:
                    self.run.w.host[(m - 1) * curves + e] = self.run.w.host[e]

    def points(self) -> InterpArray:
        """The points where they lie, for another run (on the same queue); this value is named after that run's end."""
        var dims: List[Int] = [self.m, self.curves]
        return InterpArray(self.run.address(self.at), dims^, Self.DEVICE)

    def places(mut self, where: String, stays: Bool) raises -> Places:
        """Each point's length along the chords from the first one, over the whole length: `stays`, in this run's words, which
        its holder names after the last read of them; else a host list. On the device it waits."""
        var along = self.along
        var blocks = along + self.m
        var part_at = blocks + (self.m + IP_RUN - 1) // IP_RUN
        self.run.run[IC_CHORD](self.m, 4 * self.curves + 20, InterpArgs(self.at, along, 0, 0, 0, 0, 0, 0, 0, 0, self.curves))
        _constants(self.run, along, blocks, self.m, 1, False)
        var whole = self.run.values(along + self.m - 1, 1)[0]
        if not (whole > 0.0 and whole <= _INF):
            raise Error("ValueError: " + where + ": the points are all one: a curve has a length")
        self.run.run[IC_PART](self.m, 4, InterpArgs(along, along + self.m - 1, part_at))
        if stays:
            return Places(InterpArray(self.run.address(part_at), ip_one(self.m), True), where, String("u"))
        return Places(self.run.values(part_at, self.m))

    def keep(mut self) raises:
        """Named after the last run that reads the points. Waits."""
        self.run.finish()


def fn_curve[DEVICE: Bool](fitpack: Bool, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """make_splprep(x, w, u, ub, ue, k, s, t, nest, bc_type), or (fitpack) splprep(x, w, u, ub, ue, k, task, s, t, nest, per).
    The list x (address 7), arrays w (0), u (1), t (2). 0 k, 1 whether nest is given, 2 nest, 3 and 4 whether ub and ue are,
    5 periodic, 6 the task, 7 whether s is given; floats s, ub, ue."""
    var where = String("mojolearn.interpolate.") + ("splprep" if fitpack else "make_splprep")
    var m = 0
    var curves = 0
    var items = ip_items(a, 7)
    _curve_checked(items, where, m, curves)
    var stays = False  # a coordinate on the device: the coefficients then stay there
    for e in range(len(items)):  # small-loop(the coordinates)
        stays = stays or items[e].lent
    var weights = InterpArray(a, q, 0)
    var given = InterpArray(a, q, 1)
    var knots = InterpArray(a, q, 2)
    var k = q[unsafe_offset=IP_P]
    var task = q[unsafe_offset=IP_P + 6]
    var s = f[unsafe_offset=0]
    if fitpack:
        if curves > 10:
            raise Error("TypeError: 0 < idim < 11 must hold")
        if k < 1 or k > 5:
            raise Error("TypeError: 1 <= k= " + String(k) + " <=5 must hold")
        if m <= k:
            raise Error("TypeError: m > k must hold")
        if task != 0 and not knots.given:
            raise Error("TypeError: Knots must be given for task=" + String(task))
        if task == 0 and knots.given:  # (as splrep's)
            task = -1
        if q[unsafe_offset=IP_P + 7] == 0:  # (scipy's: m - sqrt(2 m))
            s = Float64(m) - dv(dsqrt(dw(Float64(2 * m))))
    if not (s >= 0.0):
        raise Error("ValueError: `s` must be non-negative. Got s = " + String(s))
    _degree_of(k)
    if m < k + 1:
        raise Error("ValueError: " + where + ": a spline of degree " + String(k) + " needs at least " + String(k + 1)
                    + " points, got " + String(m))
    return _curve_through[DEVICE](fitpack, q, f, items, m, curves, s, task, weights, given, knots, stays, where)


def _curve_through[DEVICE: Bool](fitpack: Bool, q: FnIntPtr, f: FnF64Ptr, items: List[InterpArray], m: Int, curves: Int,
                                 s: Float64, task: Int, weights: InterpArray, given: InterpArray, knots: InterpArray,
                                 stays: Bool, where: String) raises -> FnResult:
    """`fn_curve` after its checks. stays: a coordinate lies on the device, where the coefficients then stay."""
    var k = q[unsafe_offset=IP_P]
    var periodic = q[unsafe_offset=IP_P + 5] != 0
    var nested = q[unsafe_offset=IP_P + 1] != 0
    var laid = _Laid[DEVICE](items, m, curves, fitpack and periodic)
    var points = laid.points()
    var through = s == 0.0 and task >= 0
    var places: Places
    if given.given:
        places = Places(given, where, String("u"))
        if places.n != m:
            if fitpack:
                raise Error("TypeError: Mismatch of input dimensions")
            raise Error("ValueError: Data is incompatible: u has " + String(places.n) + " values, x " + String(m) + " points.")
    else:
        places = laid.places(where, stays and through)
    _rising(places.state, where, String("u"))
    if periodic and not fitpack:
        _ends_agree[DEVICE](points, where)
    var fp = 0.0
    var extra: List[String] = [String("u")]
    if fitpack:
        extra.append(String("fp"))
    var made: FnResult
    if through:
        if not fitpack and (knots.given or weights.given or nested):
            raise Error("ValueError: s==0 is for interpolation only")
        if fitpack and nested and q[unsafe_offset=IP_P + 2] >= 0 and max(q[unsafe_offset=IP_P + 2], 2 * k + 3) < m + (2 * k if periodic else k + 1):
            raise Error("ValueError: Error on input data")  # (FITPACK's flag 10: nest holds no spline through the points)
        var low = 0.0
        var high = 0.0
        _interval_through(places, periodic and k > 1, q[unsafe_offset=IP_P + 3] != 0, f[unsafe_offset=1], q[unsafe_offset=IP_P + 4] != 0, f[unsafe_offset=2], where, low, high)
        if places.lent:
            var extents: List[Int] = [curves, knot_count(m, k, _knots_kind(k, periodic)) - k - 1]
            made = _through_there[DEVICE](places, points, k, periodic, low, high, extents, True, extra)
            laid.keep()  # the run above read its points and places where they lie
            if fitpack:
                ip_write(made, 4, List[Float64](length=1, fill=0.0), List[Int]())
            return made^
        var answer = curves_through[DEVICE](places.words, points, k, periodic, low, high)
        if not answer.made:
            raise Error("LinAlgError: Colocation matrix is singular.")
        var n = len(answer.t) - k - 1
        var rows: List[Int] = [curves, n]
        answer.c.turn(n, curves, stays)
        made = _spline_answer(answer.t, answer.c, rows, k, extra, stays)
    else:
        var low = 0.0
        var high = 0.0
        _interval(places, q[unsafe_offset=IP_P + 3] != 0, f[unsafe_offset=1], q[unsafe_offset=IP_P + 4] != 0, f[unsafe_offset=2], where, low, high)
        var w = _weights_of(weights, m, where)
        var job = CurveJob(places.home(), points^, w^, k, s, low, high, periodic)
        if fitpack:  # (FITPACK's nest: at least 2 k + 3, below 0 no limit, none where the knots are given)
            _knots_wanted(job, nested and q[unsafe_offset=IP_P + 2] >= 0 and not knots.given, max(q[unsafe_offset=IP_P + 2], 2 * k + 3), knots, where)
        else:
            _knots_wanted(job, nested, q[unsafe_offset=IP_P + 2], knots, where)
        job.given_last = task == 1
        if task == -1:  # the least-squares curve on the knots
            job.s = 0.0
        var answer = curves_on_knots[DEVICE](job)
        _solved(answer.made, where)
        fp = answer.fp
        var n = len(answer.t) - k - 1
        var rows: List[Int] = [curves, n]
        answer.c.turn(n, curves, stays)
        made = _spline_answer(answer.t, answer.c, rows, k, extra, stays)
        if task != -1:
            _missed(made, fp, s)
    laid.keep()  # the runs above read its points where they lie
    ip_write(made, 3, places.home(), ip_one(m))
    if fitpack:
        ip_write(made, 4, List[Float64](length=1, fill=fp), List[Int]())
    return made^
