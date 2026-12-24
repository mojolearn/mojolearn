# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DRIVERS OF signal/line_cells.mojo (lane w804, 2026-12-23): scipy.signal's spline filters (symiirorder1,
symiirorder2, cspline1d, qspline1d, cspline2d, qspline2d, spline_filter), their values at points, gauss_spline,
vectorstrength, whittaker_henderson and find_peaks_cwt, on the library's column (`DEVICE`). A call's words go up once in one
buffer (signal/design_run.mojo) and its answer comes back once.

The requests are signal/more_request.mojo's; each driver names its words. find_peaks_cwt's ridge lines are followed on the
host, row after row, each row's maxima joined to the lines of the rows before it; its transform, which is the work, is the
column's. CARE: once per call. No state."""
from std.builtin.sort import sort
from std.math import ceil
from core.d64_words import dv, dw
from core.fn_entry_kit import FN_F32, FN_F64, FnArray, FnF64Ptr, FnIntPtr, FnResult, fn_shape_text
from core.host_ran import HOST_RAN_REPORTS, host_ran_text
from core.special_elem_d64 import sx_sincos
from signal.design_cells import StepArgs
from signal.design_run import DesignRun
from signal.line_cells import (
    LC_BELL, LC_CUBIC_AT, LC_MIRROR_ONE, LC_MIRROR_TWO, LC_POLYNOMIAL, LC_QUADRATIC_AT, LC_RICKER, LC_SMOOTH, LC_STRENGTH,
    SMOOTH_WORDS,
)
from signal.more_request import mo_array, mo_list, mo_numbers, mo_one, mo_word
from signal.result_put import put_f64, put_i64, put_number, put_vector
from signal.samples_cells import EDGE_SYMMETRIC, SA_SAVGOL
from signal.samples_fn_entry import samples_of
from signal.samples_run import SampleTables, samples_list, window_table
from signal.sig_math import PI64, exp64, log64, m64, sqrt64


def _wide(words: List[UInt64]) -> List[Float64]:
    var v = List[Float64](capacity=len(words))
    for i in range(len(words)):  # small-loop(one answer's words, once per call)
        v.append(dv(words[i]))
    return v^


def _put_like(x: FnArray, words: List[UInt64], shape: List[Int]) raises -> FnResult:
    """The answer in x's dtype: float32 in, float32 out."""
    var made = mo_one(String("out"), FN_F32 if x.dtype == FN_F32 else FN_F64)
    if x.dtype != FN_F32:
        put_f64(made, 0, _wide(words), shape)
        return made^
    var dst = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=made.alloc(0, shape))
    for i in range(len(words)):  # small-loop(one answer's words, once per call)
        dst[i] = Float32(dv(words[i]))
    return made^


struct LineFilter(Copyable, Movable):
    """One of the two recursive pairs: `second` False c0 / ((1 - z / Z)(1 - z Z)), else that of r and omega."""
    var second: Bool
    var z: Float64
    var c0: Float64
    var a2: Float64
    var a3: Float64
    var cs: Float64
    var hs0: Float64
    var hs1: Float64

    def __init__(out self, z: Float64, c0: Float64):
        self.second = False
        self.z = z
        self.c0 = c0
        self.a2 = 0.0
        self.a3 = 0.0
        self.cs = 0.0
        self.hs0 = 0.0
        self.hs1 = 0.0

    def __init__(out self, r: Float64, cosine: Float64, sine: Float64):
        """r and omega's cosine and sine: the first two values of the whole response, from its closed form."""
        var rsq = m64(r, r)
        self.second = True
        self.z = r
        self.c0 = 0.0
        self.a2 = 2.0 * m64(r, cosine)
        self.a3 = -rsq
        self.cs = 1.0 - self.a2 + rsq
        # 1 - 2 r^2 cos(2 omega) + r^4
        var below = 1.0 - 2.0 * m64(rsq, 2.0 * m64(cosine, cosine) - 1.0) + m64(rsq, rsq)
        self.hs0 = m64(m64(self.cs, self.cs), (1.0 + rsq) / (1.0 - rsq)) / below
        # hs1 = hs0 r (cos + (1 - r^2) / (1 + r^2) cos / sin sin)
        self.hs1 = m64(self.hs0, m64(r, m64(cosine, 2.0 / (1.0 + rsq))))


def cubic_filter() -> LineFilter:
    var z = sqrt64(3.0) - 2.0
    return LineFilter(z, -6.0 * z)


def quadratic_filter() -> LineFilter:
    var z = 2.0 * sqrt64(2.0) - 3.0
    return LineFilter(z, -8.0 * z)


def smooth_filter(lamb: Float64) -> LineFilter:
    """The smoothing cubic spline's pair, lamb above 1 / 144 (SciPy's compute_root_from_lambda; the angle by its sides)."""
    var t = sqrt64(3.0 + 144.0 * lamb)
    var xi = 1.0 - 96.0 * lamb + 24.0 * m64(lamb, t)
    var side = sqrt64(144.0 * lamb - 1.0)
    var root = sqrt64(xi)
    var long = sqrt64(144.0 * lamb - 1.0 + xi)
    var r = m64((24.0 * lamb - 1.0 - root) / (24.0 * lamb), sqrt64(48.0 * lamb + 24.0 * m64(lamb, t)) / root)
    return LineFilter(r, root / long, side / long)


def _least_power(precision: Float64) -> Float64:
    """`precision` where it is one, else below a float64's last bit. SciPy stops a float32 sum at 1e-3 or 1e-6 and refuses a
    line that ends before it gets there; here the mirrored line goes on."""
    return precision if precision > 0.0 and precision < 1.0 else 1e-17


def filtered[DEVICE: Bool](var x: List[UInt64], rows: Int, cols: Int, by: LineFilter, axes: Int, least: Float64) raises -> List[UInt64]:
    """The rows of x (rows x cols) through the filter, and then (axes 2) the columns: rows x cols words."""
    var n = rows * cols
    var total = 3 * n + 2
    x.append(dw(by.hs0))
    x.append(dw(by.hs1))
    var run = DesignRun[DEVICE](x^, total)
    var at = 0
    for axis in range(axes):  # driver-loop: over the axes
        var to = n + 2 if axis == 0 else 2 * n + 2
        var units = rows if axis == 0 else cols
        var length = cols if axis == 0 else rows
        var step = 1 if axis == 0 else cols
        var apart = cols if axis == 0 else 1
        if by.second:
            run.run[LC_MIRROR_TWO](units, 60 * n, StepArgs(
                at, to, length, step, apart, n, d0=dw(by.a2), d1=dw(by.a3), d2=dw(by.cs), d3=dw(least), d4=dw(abs(by.z))))
        else:
            run.run[LC_MIRROR_ONE](units, 20 * n, StepArgs(at, to, length, step, apart, d0=dw(by.z), d1=dw(by.c0),
                                                           d2=dw(least)))
        at = to
    return run.take(at, n)


def mirror_filter[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, second: Bool) raises -> FnResult:
    """symiirorder1 (floats 0 c0, 1 z1) and symiirorder2 (0 r, 1 omega); 2 precision; array 0 the signal, 1-D or 2-D."""
    var x = mo_array(a, q, 0)
    if x.rank() > 2 or x.rank() == 0:
        raise Error("ValueError: Input must be 1D or 2D")
    var by = LineFilter(f[1], f[0])
    if second:
        if not (abs(f[0]) < 1.0) or f[1] - f[1] != 0.0:
            raise Error("ValueError: r must be less than 1.0")
        var sc = sx_sincos(dw(f[1]))
        by = LineFilter(f[0], dv(sc[1]), dv(sc[0]))
    elif not (abs(f[1]) < 1.0):
        raise Error("ValueError: |z1| must be less than 1.0")
    var cols = x.dims[x.rank() - 1]
    var rows = x.dims[0] if x.rank() == 2 else 1
    if rows * cols == 0:
        raise Error("ValueError: mojolearn.signal: the signal is empty")
    var least = _least_power(f[2])
    return _put_like(x, filtered[DEVICE](samples_of(x), rows, cols, by, 1, least), x.dims)


def spline_coefficients[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, quadratic: Bool, plane: Bool) raises -> FnResult:
    """cspline1d, qspline1d, cspline2d, qspline2d: array 0 the signal; floats 0 lamb, 1 precision."""
    var x = mo_array(a, q, 0)
    var want = 2 if plane else 1
    if x.rank() != want:
        raise Error("ValueError: mojolearn.signal: the signal must be " + String(want) + "-D, got shape "
                    + fn_shape_text(x.dims))
    var cols = x.dims[want - 1]
    var rows = x.dims[0] if plane else 1
    if rows * cols == 0:
        raise Error("ValueError: mojolearn.signal: the signal is empty")
    var lamb = f[0]
    var by = quadratic_filter() if quadratic else cubic_filter()
    if quadratic:
        if plane and lamb > 0.0:
            raise Error("ValueError: lambda must be negative or zero")
        if not plane and lamb != 0.0:
            raise Error("ValueError: Smoothing quadratic splines not supported yet.")
    elif lamb > 1.0 / 144.0:
        by = smooth_filter(lamb)
    elif not plane and lamb != 0.0:
        raise Error("ValueError: mojolearn.signal.cspline1d: lamb must be 0 (no smoothing) or above 1/144, got "
                    + String(lamb))
    var least = _least_power(f[1] if plane else 0.0)
    return _put_like(x, filtered[DEVICE](samples_of(x), rows, cols, by, want, least), x.dims)


def spline_smoothed[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """spline_filter: cspline2d's coefficients with lamb (float 0), then the spline's own values at the samples."""
    var x = mo_array(a, q, 0)
    if x.rank() != 2:
        raise Error("ValueError: mojolearn.signal.spline_filter: Iin must be 2-D, got shape " + fn_shape_text(x.dims))
    var rows = x.dims[0]
    var cols = x.dims[1]
    if rows * cols == 0:
        raise Error("ValueError: mojolearn.signal: the signal is empty")
    var by = smooth_filter(f[0]) if f[0] > 1.0 / 144.0 else cubic_filter()
    var c = filtered[DEVICE](samples_of(x), rows, cols, by, 2, _least_power(0.0))
    var taps = window_table([1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0])
    # the coefficients are those of a line whose end samples stand twice, so the window reads c(-1) = c(0), as sepfir2d's does
    var along: List[Int64] = [Int64(cols), 1, 3, Int64(EDGE_SYMMETRIC)]
    var first = SampleTables(c^, taps.copy(), List[UInt64](), along^)
    var middle = samples_list[SA_SAVGOL, 1, DEVICE](first, rows * cols, 24)
    var down: List[Int64] = [Int64(rows), Int64(cols), 3, Int64(EDGE_SYMMETRIC)]
    var second = SampleTables(middle^, taps^, List[UInt64](), down^)
    return _put_like(x, samples_list[SA_SAVGOL, 1, DEVICE](second, rows * cols, 24), x.dims)


def spline_values[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, quadratic: Bool) raises -> FnResult:
    """cspline1d_eval and qspline1d_eval: arrays 0 cj, 1 newx; floats 0 dx, 1 x0."""
    var c = mo_array(a, q, 0)
    var x = mo_array(a, q, 1)
    if c.rank() != 1:
        raise Error("ValueError: mojolearn.signal: cj must be 1-D, got shape " + fn_shape_text(c.dims))
    if c.count() == 0:
        raise Error("ValueError: Spline coefficients 'cj' must not be empty.")
    var n = c.count()
    var count = x.count()
    var words = samples_of(c)
    words.extend(samples_of(x))
    var made = List[UInt64]()
    if count > 0:
        var run = DesignRun[DEVICE](words^, n + 2 * count)
        var args = StepArgs(0, n, n, n + count, d0=dw(f[1]), d1=dw(f[0]))
        if quadratic:
            run.run[LC_QUADRATIC_AT](count, 60 * count, args)
        else:
            run.run[LC_CUBIC_AT](count, 80 * count, args)
        made = run.take(n + count, count)
    return _put_like(c, made, x.dims)


def bell_values[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """gauss_spline: array 0 x; word 0 n."""
    var x = mo_array(a, q, 0)
    var n = mo_word(q, 0)
    if n < 0:
        raise Error("ValueError: mojolearn.signal.gauss_spline: n must be non-negative, got " + String(n))
    var spread = Float64(n + 1) / 12.0
    var count = x.count()
    var made = List[UInt64]()
    if count > 0:
        var run = DesignRun[DEVICE](samples_of(x), 2 * count)
        run.run[LC_BELL](count, 60 * count, StepArgs(0, count, d0=dw(1.0 / sqrt64(2.0 * m64(PI64, spread))),
                                                     d1=dw(0.5 / spread)))
        made = run.take(count, count)
    return _put_like(x, made, x.dims)


def synchronies[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """vectorstrength: arrays 0 events, 1 period (a number, or 1-D)."""
    var events = mo_array(a, q, 0)
    var period = mo_array(a, q, 1)
    if events.rank() > 1:
        raise Error("ValueError: events cannot have dimensions more than 1")
    if period.rank() > 1:
        raise Error("ValueError: period cannot have dimensions more than 1")
    var n = events.count()
    var count = period.count()
    var given = mo_numbers(period, String("period"))
    for k in range(count):  # small-loop(the periods)
        if not (given[k] > 0.0):
            raise Error("ValueError: periods must be positive")
    if n == 0:
        raise Error("ValueError: mojolearn.signal.vectorstrength: events is empty")
    var names: List[String] = [String("strength"), String("phase")]
    var made = FnResult(names^, List[Int](length=2, fill=FN_F64))
    var strength = List[Float64](capacity=count)
    var phase = List[Float64](capacity=count)
    if count > 0:
        var words = samples_of(events)
        words.extend(samples_of(period))
        var run = DesignRun[DEVICE](words^, n + 3 * count)
        run.run[LC_STRENGTH](count, 120 * n * count, StepArgs(0, n, n, n + count))
        var got = run.take(n + count, 2 * count)
        for k in range(count):  # small-loop(two words a period)
            strength.append(dv(got[2 * k]))
            phase.append(dv(got[2 * k + 1]))
    put_f64(made, 0, strength, period.dims)
    put_f64(made, 1, phase, period.dims)
    return made^


# ---------------------------------------------------------------- whittaker_henderson

#: how many penalties one launch tries, side by side
comptime SMOOTH_TRIES = 16
#: the penalties looked at first: log(lamb) from -20 to 40, then the neighbourhood of the best, narrowed until no penalty in
#: it differs from the best by more than this in its logarithm
comptime SMOOTH_NEAR = 1e-7


def _differences(order: Int) -> List[Float64]:
    """The coefficients of the difference of `order`."""
    var c: List[Float64] = [1.0]
    for _ in range(order):  # small-loop(the order)
        var d = List[Float64](length=len(c) + 1, fill=0.0)
        for k in range(len(c)):
            d[k] -= c[k]
            d[k + 1] += c[k]
        c = d^
    return c^


struct Smoother[DEVICE: Bool](Movable):
    """The words of one signal's smoother: y, the weights, the difference's coefficients, SMOOTH_TRIES penalties, then a
    solve's words for each."""
    var run: DesignRun[Self.DEVICE]
    var n: Int
    var p: Int
    var weights: Int
    var lambs: Int
    var made: Int
    var each: Int
    var tries: Int
    var given: List[UInt64]

    def __init__(out self, y: List[Float64], w: List[Float64], order: Int, tries: Int) raises:
        self.n = len(y)
        self.p = order
        self.tries = tries
        self.given = List[UInt64]()
        for i in range(len(y)):  # small-loop(one word each, once per call)
            self.given.append(dw(y[i]))
        self.weights = self.n if len(w) > 0 else 0
        for i in range(len(w)):  # small-loop(one word each, once per call)
            self.given.append(dw(w[i]))
        var c = _differences(order)
        self.lambs = len(self.given) + len(c)
        for i in range(len(c)):  # small-loop(the order's coefficients)
            self.given.append(dw(c[i]))
        self.made = self.lambs + tries
        self.each = SMOOTH_WORDS + self.n * (order + 2)
        self.run = DesignRun[Self.DEVICE](List[UInt64](length=1, fill=0), 1)

    def solve(mut self, lambs: List[Float64]) raises:
        """A solve for each of the `tries` penalties, side by side."""
        var words = self.given.copy()
        for k in range(self.tries):  # small-loop(at most SMOOTH_TRIES)
            words.append(dw(lambs[k]))
        self.run = DesignRun[Self.DEVICE](words^, self.made + self.tries * self.each)
        self.run.run[LC_SMOOTH](self.tries, 20 * self.tries * self.n * (self.p + 1) * (self.p + 1), StepArgs(
            0, self.weights, self.lambs - self.p - 1, self.lambs, self.n, self.made, self.p))

    def criterion(mut self, k: Int) raises -> Float64:
        """Try k's; infinite where the solve broke down."""
        var got = self.run.take(self.made + k * self.each, SMOOTH_WORDS)
        var v = dv(got[1])
        return v if dv(got[0]) == 0.0 and v == v else Float64(1e308) * 10.0

    def answer(mut self, k: Int) raises -> List[UInt64]:
        return self.run.take(self.made + k * self.each + SMOOTH_WORDS, self.n)


def _likeliest[DEVICE: Bool](y: List[Float64], w: List[Float64], order: Int) raises -> Float64:
    """The penalty of the greatest restricted likelihood: SMOOTH_TRIES at a time, each round between the neighbours of the
    best of the round before."""
    var s = Smoother[DEVICE](y, w, order, SMOOTH_TRIES)
    var low = -20.0
    var high = 40.0
    var best = 0.0
    while high - low > SMOOTH_NEAR:  # driver-loop: over the rounds (about ten)
        var step = (high - low) / Float64(SMOOTH_TRIES - 1)
        var lambs = List[Float64](capacity=SMOOTH_TRIES)
        for k in range(SMOOTH_TRIES):  # small-loop(a round's penalties)
            lambs.append(exp64(low + m64(step, Float64(k))))
        s.solve(lambs)
        var at = 0
        var least = s.criterion(0)
        for k in range(1, SMOOTH_TRIES):  # small-loop(a round's penalties)
            var v = s.criterion(k)
            if v < least:
                least = v
                at = k
        best = low + m64(step, Float64(at))
        low = best - step
        high = best + step
    return exp64(best)


def whittaker[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """whittaker_henderson: arrays 0 signal, 1 weights; float 0 lamb; words 0 lamb's form (0 'reml', 1 a number), 1 order."""
    var order = mo_word(q, 1)
    if order < 1:
        raise Error("ValueError: `order` must be an integer not less than 1.")
    var x = mo_array(a, q, 0)
    if x.rank() != 1:
        raise Error("ValueError: Input array signal must be of shape (n,); got " + fn_shape_text(x.dims))
    var y = mo_numbers(x, String("signal"))
    var n = len(y)
    if n < order + 1:
        raise Error("ValueError: Input array signal must be at least of shape (" + String(order + 1) + ",); got "
                    + String(n) + ".")
    var w = List[Float64]()
    if a[1] != 0:
        var wx = mo_array(a, q, 1)
        if wx.rank() != 1 or wx.dims[0] != n:
            raise Error("ValueError: Input array weights must have the same shape as the signal array.")
        w = mo_numbers(wx, String("weights"))
    for i in range(n):  # small-loop(SciPy's checks of the values, once per call)
        if len(w) > 0 and w[i] - w[i] != 0.0:
            raise Error("ValueError: Input array weights must be finite.")
        if y[i] - y[i] != 0.0:
            if len(w) == 0:
                raise Error("ValueError: Input array signal must be finite.")
            if w[i] != 0.0:
                raise Error("ValueError: Input array weights must be zero for all non-finite elements of signal.")
            y[i] = 0.0
    var lamb = f[0]
    if mo_word(q, 0) == 0:
        lamb = _likeliest[DEVICE](y, w, order)
    if not (lamb >= 0.0):
        raise Error("ValueError: Parameter lamb must be string 'reml' or a non-negative float; got lamb=" + String(lamb)
                    + ".")
    var names: List[String] = [String("x"), String("lamb")]
    var made = FnResult(names^, List[Int](length=2, fill=FN_F64))
    if lamb == 0.0:
        put_vector(made, 0, y)
        put_number(made, 1, lamb)
        return made^
    # past eight times the reach of a float64 the penalty hides the data, and the answer is its limit, a polynomial
    var heaviest = 1.0
    for i in range(len(w)):  # small-loop(one compare each)
        heaviest = w[i] if i == 0 or w[i] > heaviest else heaviest
    var limit = m64(lamb, 2.220446049250313e-16) > 8.0 * heaviest
    var answer = List[UInt64]()
    if not limit:
        var s = Smoother[DEVICE](y, w, order, 1)
        s.solve([lamb])
        if s.criterion(0) > 1e308:
            limit = True
            made.notice(1, "The linear solver in Whittaker-Henderson smoothing detected a numerical instability. This is "
                        + "likely due to a very large value of lamb=" + String(lamb)
                        + (" or due to the weights" if len(w) > 0 else "") + ". As Whittaker-Henderson approaches a "
                        + "polynomial of degree 'order - 1' for large lamb, this polynomial (via least squares) is "
                        + "returned.")
        else:
            answer = s.answer(0)
    if limit:
        var words = List[UInt64](capacity=2 * n)
        for i in range(n):  # small-loop(one word each, once per call)
            words.append(dw(y[i]))
        for i in range(len(w)):  # small-loop(one word each, once per call)
            words.append(dw(w[i]))
        var held = len(words)
        var run = DesignRun[DEVICE](words^, held + n * (order + 1))
        run.run[LC_POLYNOMIAL](1, 20 * n * order * order, StepArgs(0, n if len(w) > 0 else 0, 0, held, n, held + n, order))
        answer = run.take(held, n)
    put_vector(made, 0, _wide(answer))
    put_number(made, 1, lamb)
    return made^


# ---------------------------------------------------------------- find_peaks_cwt


struct _Ridge(Copyable, Movable):
    """A line of maxima from the widest row down: its rows, columns and the rows passed since the last."""
    var rows: List[Int]
    var cols: List[Int]
    var gap: Int

    def __init__(out self, row: Int, col: Int):
        self.rows = [row]
        self.cols = [col]
        self.gap = 0


def _percentile(var v: List[Float64], per: Float64) -> Float64:
    """scoreatpercentile: linear between the ranks."""
    sort(v)
    var at = m64(per / 100.0, Float64(len(v) - 1))
    var k = min(Int(at), len(v) - 1)
    if Float64(k) == at or k + 1 >= len(v):
        return v[k]
    return v[k] + m64(v[k + 1] - v[k], at - Float64(k))


def _ridges(z: List[Float64], rows: Int, n: Int, reach: List[Float64], most_gap: Float64) -> List[_Ridge]:
    """SciPy's _identify_ridge_lines over the rows x n transform."""
    var made = List[_Ridge]()
    var live = List[_Ridge]()
    var start = -1
    for row in range(rows - 1, -1, -1):  # driver-loop: over the widths, from the widest
        var peaks = List[Int]()
        for c in range(1, n - 1):  # small-loop(a row's points: joined to the rows before it)
            if z[row * n + c] > z[row * n + c - 1] and z[row * n + c] > z[row * n + c + 1]:
                peaks.append(c)
        if start < 0:
            if len(peaks) > 0:
                start = row
                for k in range(len(peaks)):  # small-loop(a row's maxima)
                    live.append(_Ridge(row, peaks[k]))
            continue
        var before = List[Int](capacity=len(live))
        for k in range(len(live)):  # small-loop(the lines)
            live[k].gap += 1
            before.append(live[k].cols[len(live[k].cols) - 1])
        for k in range(len(peaks)):  # small-loop(a row's maxima)
            var near = -1
            for j in range(len(before)):  # small-loop(the lines that reached the row before)
                if near < 0 or abs(peaks[k] - before[j]) < abs(peaks[k] - before[near]):
                    near = j
            if near >= 0 and Float64(abs(peaks[k] - before[near])) <= reach[row]:
                live[near].rows.append(row)
                live[near].cols.append(peaks[k])
                live[near].gap = 0
            else:
                live.append(_Ridge(row, peaks[k]))
        var kept = List[_Ridge](capacity=len(live))
        for k in range(len(live)):  # small-loop(the lines)
            if Float64(live[k].gap) > most_gap:
                made.append(live[k].copy())
            else:
                kept.append(live[k].copy())
        live = kept^
    for k in range(len(live)):  # small-loop(the lines)
        made.append(live[k].copy())
    return made^


def ridge_peaks[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """find_peaks_cwt: array 0 vector; lists 0 widths, 1 max_distances; floats 0 gap_thresh, 1 min_length, 2 min_snr,
    3 noise_perc, 4 window_size; words 0 max_distances, 1 gap_thresh, 2 min_length, 3 window_size given."""
    var x = mo_array(a, q, 0)
    if x.rank() != 1:
        raise Error("ValueError: mojolearn.signal.find_peaks_cwt: vector must be 1-D, got shape " + fn_shape_text(x.dims))
    var n = x.count()
    var widths = mo_list(a, q, 0)
    var rows = len(widths)
    if rows == 0:
        raise Error("ValueError: mojolearn.signal.find_peaks_cwt: widths is empty")
    var points = List[Float64](capacity=rows)
    var work = 0
    for k in range(rows):  # small-loop(the widths)
        if not (widths[k] > 0.0 and widths[k] - widths[k] == 0.0):
            raise Error("ValueError: mojolearn.signal.find_peaks_cwt: widths must be positive, got " + String(widths[k]))
        points.append(min(10.0 * widths[k], Float64(n)))
        work += Int(points[k])
    var made = mo_one(String("peaks"), 3)
    if n == 0:
        put_i64(made, 0, List[Int](), [0])
        return made^
    var words = samples_of(x)
    for k in range(rows):  # small-loop(the widths)
        words.append(dw(widths[k]))
    for k in range(rows):  # small-loop(the widths)
        words.append(dw(points[k]))
    var at = n + 2 * rows
    var run = DesignRun[DEVICE](words^, at + rows * n)
    run.run[LC_RICKER](rows * n, 60 * n * work, StepArgs(0, n, n, n + rows, at))
    var z = _wide(run.take(at, rows * n))
    var reach = mo_list(a, q, 1)
    if mo_word(q, 0) == 0 and a[7] == 0:
        reach = List[Float64](capacity=rows)
        for k in range(rows):  # small-loop(the widths)
            reach.append(widths[k] / 4.0)
    if len(reach) < rows:
        raise Error("ValueError: Max_distances must have at least as many rows as matr")
    var lines = _ridges(z, rows, n, reach, f[0] if mo_word(q, 1) != 0 else ceil(widths[0]))
    var shortest = f[1] if mo_word(q, 2) != 0 else ceil(Float64(rows) / 4.0)
    var window = Int(f[4]) if mo_word(q, 3) != 0 else Int(ceil(Float64(n) / 20.0))
    var found = List[Int]()
    for k in range(len(lines)):  # small-loop(the ridge lines)
        var count = len(lines[k].rows)
        if Float64(count) < shortest:
            continue
        var last = count - 1  # its narrowest row, and the first maximum that joined it there
        while last > 0 and lines[k].rows[last - 1] == lines[k].rows[last]:  # small-loop(a row's maxima)
            last -= 1
        var col = lines[k].cols[last]
        var part = List[Float64]()
        for i in range(max(col - window // 2, 0), min(col + window // 2 + window % 2, n)):  # small-loop(its window)
            part.append(z[i])
        if len(part) == 0:
            raise Error("ValueError: mojolearn.signal.find_peaks_cwt: window_size must be at least 1")
        var noise = _percentile(part^, f[3])
        if abs(z[lines[k].rows[last] * n + col] / noise) < f[2]:
            continue
        found.append(col)
    sort(found)
    put_i64(made, 0, found, [len(found)])
    comptime if HOST_RAN_REPORTS:
        made.notice(1, host_ran_text(String("signal.find_peaks_cwt"), String("following the ridge lines"),
                                     String("each row's maxima join the lines of the rows before it")))
    return made^
