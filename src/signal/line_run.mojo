# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DRIVERS OF signal/line_cells.mojo (lane w804, 2026-12-23): scipy.signal's spline filters (symiirorder1,
symiirorder2, cspline1d, qspline1d, cspline2d, qspline2d, spline_filter), their values at points, gauss_spline,
vectorstrength, whittaker_henderson and find_peaks_cwt, and find_peaks' distance rule (signal/peak_cells.mojo: lane w842),
on the library's column (`DEVICE`). A call's words go up once in one buffer (signal/design_run.mojo) and its answer comes
back once.

The requests are signal/more_request.mojo's; each driver names its words. CARE: once per call. No state.

A SIGNAL LENT ON THE DEVICE (lane w890): the spline filters, their values and gauss_spline read it there and leave the
answer there: the same steps over a run whose first words are the lent ones (`_load`). So do vectorstrength, by its events
or its periods, and whittaker_henderson (lane
w910), whose checks of the values are a step of the run (LC_ADMITTED); find_peaks_cwt reads its signal there, and its places,
whose count the data decides, are a host field."""
from std.math import ceil
from core.d64_words import dv, dw
from core.device_lent import LentAnswers, on_device_array
from core.fn_entry_kit import FN_F32, FN_F64, FnArray, FnF64Ptr, FnIntPtr, FnResult, fn_shape_text
from core.special_elem_d64 import sx_sincos
from signal.design_cells import StepArgs
from signal.design_run import DesignRun
from signal.form_cells import FC_REAL
from signal.line_cells import (
    ADMITTED_RUN, ADMITTED_SAMPLE, ADMITTED_WEIGHED, ADMITTED_WEIGHT, LC_ADMITTED,
    LC_BELL, LC_CUBIC_AT, LC_MIRROR_ONE, LC_MIRROR_TWO, LC_POLYNOMIAL, LC_QUADRATIC_AT, LC_RICKER, LC_SMOOTH, LC_STRENGTH,
    SMOOTH_WORDS,
)
from signal.more_request import mo_array, mo_list, mo_one, mo_word
from signal.peak_cells import (
    APART_KEPT, APART_RUN, PK_APART, PK_BEGUN, PK_GATHER, PK_JOIN, PK_RIDGE, PK_SETTLE, PK_TALLY, Ridges,
)
from signal.result_put import put_f64, put_i64, put_number, put_vector
from signal.samples_cells import EDGE_SYMMETRIC, SA_SAVGOL
from signal.samples_fn_entry import samples_here, samples_of
from signal.samples_run import SampleTables, samples_list, samples_run, window_table
from signal.sig_math import PI64, exp64, log64, m64, sqrt64
from signal.system_cells import SC_ABOVE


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
        dst[unsafe_offset=i] = Float32(dv(words[i]))
    return made^


def _load[DEVICE: Bool](mut run: DesignRun[DEVICE], at: Int, x: FnArray, there: Bool) raises:
    """x as the run's words from `at` on: read where it lies, or uploaded."""
    if there:
        run.lend(at, x.address, x.count(), x.dtype)
    else:
        run.put(at, samples_of(x))


def _landed[DEVICE: Bool](mut run: DesignRun[DEVICE], at: Int, dtype: Int, shape: List[Int]) raises -> FnResult:
    """The run's words from `at` on as the answer "out" of `shape`, float32 or float64 (`dtype`), left on the device."""
    var made = mo_one(String("out"), dtype)
    var stay = LentAnswers(True)
    var dst = stay.alloc(made, 0, shape)
    var count = 1
    for d in range(len(shape)):  # small-loop(the answer's axes)
        count *= shape[d]
    if count > 0:
        run.land(at, count, dst, dtype)
    stay.give(made)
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
    x.append(dw(by.hs0))
    x.append(dw(by.hs1))
    var run = DesignRun[DEVICE](x^, 3 * n + 2)
    var at = _filter_steps(run, rows, cols, by, axes, least)
    return run.take(at, n)


def _filtered_there[DEVICE: Bool](x: FnArray, rows: Int, cols: Int, by: LineFilter, axes: Int, least: Float64, mut at: Int
                                  ) raises -> DesignRun[DEVICE]:
    """`filtered` of an x that lies on the device: the run that holds the answer, from word `at` on."""
    var n = rows * cols
    var run = DesignRun[DEVICE](3 * n + 2)
    run.lend(0, x.address, n, x.dtype)
    run.put(n, [dw(by.hs0), dw(by.hs1)])
    at = _filter_steps(run, rows, cols, by, axes, least)
    return run^


def _filter_steps[DEVICE: Bool](mut run: DesignRun[DEVICE], rows: Int, cols: Int, by: LineFilter, axes: Int, least: Float64
                                ) raises -> Int:
    """The filter's steps over a run that begins with the signal and the filter's two words; answers where the last one
    wrote."""
    var n = rows * cols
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
    return at


def mirror_filter[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, second: Bool) raises -> FnResult:
    """symiirorder1 (floats 0 c0, 1 z1) and symiirorder2 (0 r, 1 omega); 2 precision; array 0 the signal, 1-D or 2-D."""
    var x = mo_array(a, q, 0)
    var there = on_device_array(x)
    if x.rank() > 2 or x.rank() == 0:
        raise Error("ValueError: Input must be 1D or 2D")
    var by = LineFilter(f[unsafe_offset=1], f[unsafe_offset=0])
    if second:
        if not (abs(f[unsafe_offset=0]) < 1.0) or f[unsafe_offset=1] - f[unsafe_offset=1] != 0.0:
            raise Error("ValueError: r must be less than 1.0")
        var sc = sx_sincos(dw(f[unsafe_offset=1]))
        by = LineFilter(f[unsafe_offset=0], dv(sc[1]), dv(sc[0]))
    elif not (abs(f[unsafe_offset=1]) < 1.0):
        raise Error("ValueError: |z1| must be less than 1.0")
    var cols = x.dims[x.rank() - 1]
    var rows = x.dims[0] if x.rank() == 2 else 1
    if rows * cols == 0:
        raise Error("ValueError: mojolearn.signal: the signal is empty")
    var least = _least_power(f[unsafe_offset=2])
    if there:
        var at = 0
        var run = _filtered_there[DEVICE](x, rows, cols, by, 1, least, at)
        return _landed(run, at, x.dtype, x.dims)
    return _put_like(x, filtered[DEVICE](samples_of(x), rows, cols, by, 1, least), x.dims)


def spline_coefficients[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, quadratic: Bool, plane: Bool) raises -> FnResult:
    """cspline1d, qspline1d, cspline2d, qspline2d: array 0 the signal; floats 0 lamb, 1 precision."""
    var x = mo_array(a, q, 0)
    var there = on_device_array(x)
    var want = 2 if plane else 1
    if x.rank() != want:
        raise Error("ValueError: mojolearn.signal: the signal must be " + String(want) + "-D, got shape "
                    + fn_shape_text(x.dims))
    var cols = x.dims[want - 1]
    var rows = x.dims[0] if plane else 1
    if rows * cols == 0:
        raise Error("ValueError: mojolearn.signal: the signal is empty")
    var lamb = f[unsafe_offset=0]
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
    var least = _least_power(f[unsafe_offset=1] if plane else 0.0)
    if there:
        var at = 0
        var run = _filtered_there[DEVICE](x, rows, cols, by, want, least, at)
        return _landed(run, at, x.dtype, x.dims)
    return _put_like(x, filtered[DEVICE](samples_of(x), rows, cols, by, want, least), x.dims)


def spline_smoothed[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """spline_filter: cspline2d's coefficients with lamb (float 0), then the spline's own values at the samples."""
    var x = mo_array(a, q, 0)
    var there = on_device_array(x)
    if x.rank() != 2:
        raise Error("ValueError: mojolearn.signal.spline_filter: Iin must be 2-D, got shape " + fn_shape_text(x.dims))
    var rows = x.dims[0]
    var cols = x.dims[1]
    if rows * cols == 0:
        raise Error("ValueError: mojolearn.signal: the signal is empty")
    var by = smooth_filter(f[unsafe_offset=0]) if f[unsafe_offset=0] > 1.0 / 144.0 else cubic_filter()
    var taps = window_table([1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0])
    # the coefficients are those of a line whose end samples stand twice, so the window reads c(-1) = c(0), as sepfir2d's does
    var along: List[Int64] = [Int64(cols), 1, 3, Int64(EDGE_SYMMETRIC)]
    var down: List[Int64] = [Int64(rows), Int64(cols), 3, Int64(EDGE_SYMMETRIC)]
    if there:
        var made = mo_one(String("out"), x.dtype)
        var stay = LentAnswers(True)
        var dst = stay.alloc(made, 0, x.dims)
        var between = stay.room(2 * rows * cols)
        var at = 0
        var run = _filtered_there[DEVICE](x, rows, cols, by, 2, _least_power(0.0), at)
        var one = SampleTables(List[UInt64](), taps.copy(), List[UInt64](), along^)
        one.lend_a(run.address(at), rows * cols, FN_F64)
        one.there = True
        samples_run[SA_SAVGOL, DType.uint64, 1, DEVICE](one, rows * cols, 24, between)
        _ = run^  # its words were read by the launch above, which is done
        var two = SampleTables(List[UInt64](), taps^, List[UInt64](), down^)
        two.lend_a(between, rows * cols, FN_F64)
        two.there = True
        if x.dtype == FN_F32:
            samples_run[SA_SAVGOL, DType.uint32, 1, DEVICE](two, rows * cols, 24, dst)
        else:
            samples_run[SA_SAVGOL, DType.uint64, 1, DEVICE](two, rows * cols, 24, dst)
        stay.give(made)
        return made^
    var c = filtered[DEVICE](samples_of(x), rows, cols, by, 2, _least_power(0.0))
    var first = SampleTables(c^, taps.copy(), List[UInt64](), along^)
    var middle = samples_list[SA_SAVGOL, 1, DEVICE](first, rows * cols, 24)
    var second = SampleTables(middle^, taps^, List[UInt64](), down^)
    return _put_like(x, samples_list[SA_SAVGOL, 1, DEVICE](second, rows * cols, 24), x.dims)


def spline_values[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, quadratic: Bool) raises -> FnResult:
    """cspline1d_eval and qspline1d_eval: arrays 0 cj, 1 newx; floats 0 dx, 1 x0."""
    var c = mo_array(a, q, 0)
    var x = mo_array(a, q, 1)
    var c_there = on_device_array(c)
    var x_there = on_device_array(x)
    if c.rank() != 1:
        raise Error("ValueError: mojolearn.signal: cj must be 1-D, got shape " + fn_shape_text(c.dims))
    if c.count() == 0:
        raise Error("ValueError: Spline coefficients 'cj' must not be empty.")
    var n = c.count()
    var count = x.count()
    if count == 0:
        return _put_like(c, List[UInt64](), x.dims)
    var args = StepArgs(0, n, n, n + count, d0=dw(f[unsafe_offset=1]), d1=dw(f[unsafe_offset=0]))
    if c_there or x_there:
        var run = DesignRun[DEVICE](n + 2 * count)
        _load(run, 0, c, c_there)
        _load(run, n, x, x_there)
        _spline_at(run, quadratic, count, args)
        return _landed(run, n + count, FN_F32 if c.dtype == FN_F32 else FN_F64, x.dims)
    var words = samples_of(c)
    words.extend(samples_of(x))
    var run = DesignRun[DEVICE](words^, n + 2 * count)
    _spline_at(run, quadratic, count, args)
    return _put_like(c, run.take(n + count, count), x.dims)


def _spline_at[DEVICE: Bool](mut run: DesignRun[DEVICE], quadratic: Bool, count: Int, args: StepArgs) raises:
    if quadratic:
        run.run[LC_QUADRATIC_AT](count, 60 * count, args)
    else:
        run.run[LC_CUBIC_AT](count, 80 * count, args)


def bell_values[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """gauss_spline: array 0 x; word 0 n."""
    var x = mo_array(a, q, 0)
    var there = on_device_array(x)
    var n = mo_word(q, 0)
    if n < 0:
        raise Error("ValueError: mojolearn.signal.gauss_spline: n must be non-negative, got " + String(n))
    var spread = Float64(n + 1) / 12.0
    var count = x.count()
    var made = List[UInt64]()
    var args = StepArgs(0, count, d0=dw(1.0 / sqrt64(2.0 * m64(PI64, spread))), d1=dw(0.5 / spread))
    if there and count > 0:
        var run = DesignRun[DEVICE](2 * count)
        run.lend(0, x.address, count, x.dtype)
        run.run[LC_BELL](count, 60 * count, args)
        return _landed(run, count, x.dtype, x.dims)
    if count > 0:
        var run = DesignRun[DEVICE](samples_of(x), 2 * count)
        run.run[LC_BELL](count, 60 * count, args)
        made = run.take(count, count)
    return _put_like(x, made, x.dims)


def synchronies[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """vectorstrength: arrays 0 events, 1 period (a number, or 1-D). Of a call lent one of them on the device both answers stay
    there."""
    var events = mo_array(a, q, 0)
    var period = mo_array(a, q, 1)
    var there = on_device_array(events)
    var period_there = on_device_array(period)
    if events.rank() > 1:
        raise Error("ValueError: events cannot have dimensions more than 1")
    if period.rank() > 1:
        raise Error("ValueError: period cannot have dimensions more than 1")
    var n = events.count()
    var count = period.count()
    if not period_there:
        var given = _wide(samples_of(period))  # (float32 or float64, as the schema takes them)
        for k in range(count):  # small-loop(the periods)
            if not (given[k] > 0.0):
                raise Error("ValueError: periods must be positive")
    if n == 0:
        raise Error("ValueError: mojolearn.signal.vectorstrength: events is empty")
    var names: List[String] = [String("strength"), String("phase")]
    var made = FnResult(names^, List[Int](length=2, fill=FN_F64))
    if (there or period_there) and count > 0:
        # the words: the events, the periods, a pair for each, the two answers, whether every period is above 0
        var flag = n + 5 * count
        var run = DesignRun[DEVICE](flag + 1)
        _load(run, 0, events, there)
        _load(run, n, period, period_there)
        run.run[SC_ABOVE](1, count, StepArgs(n, count, flag))
        run.run[LC_STRENGTH](count, 120 * n * count, StepArgs(0, n, n, n + count))
        if run.take(flag, 1)[0] == 0:
            raise Error("ValueError: periods must be positive")
        var stay = LentAnswers(True)
        for part in range(2):  # small-loop(the strengths and the phases)
            var at = n + (3 + part) * count
            run.run[FC_REAL](count, count, StepArgs(n + count + part, at))
            run.land(at, count, stay.alloc(made, part, period.dims), FN_F64)
        stay.give(made)
        return made^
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


#: SciPy's refusals of the values
comptime _WEIGHTS_FINITE = "ValueError: Input array weights must be finite."
comptime _SIGNAL_FINITE = "ValueError: Input array signal must be finite."
comptime _SIGNAL_WEIGHED = "ValueError: Input array weights must be zero for all non-finite elements of signal."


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

    def __init__(out self, y: List[Float64], w: List[Float64], order: Int, tries: Int) raises:
        self.n = len(y)
        self.p = order
        self.tries = tries
        self.weights = self.n if len(w) > 0 else 0
        var c = _differences(order)
        self.lambs = self.n + self.weights + len(c)
        self.made = self.lambs + tries
        self.each = SMOOTH_WORDS + self.n * (order + 2)
        var given = List[UInt64](capacity=self.lambs)
        for i in range(len(y)):  # small-loop(one word each, once per call)
            given.append(dw(y[i]))
        for i in range(len(w)):  # small-loop(one word each, once per call)
            given.append(dw(w[i]))
        for i in range(len(c)):  # small-loop(the order's coefficients)
            given.append(dw(c[i]))
        self.run = DesignRun[Self.DEVICE](given^, self.made + tries * self.each)

    def __init__(out self, x: FnArray, x_there: Bool, w: FnArray, w_there: Bool, order: Int, tries: Int) raises:
        """The same words of a signal, or of weights, on the device (`x_there`, `w_there`; w.address 0: no weights)."""
        self.n = x.count()
        self.p = order
        self.tries = tries
        self.weights = self.n if w.address != 0 else 0
        var c = _differences(order)
        self.lambs = self.n + self.weights + len(c)
        self.made = self.lambs + tries
        self.each = SMOOTH_WORDS + self.n * (order + 2)
        self.run = DesignRun[Self.DEVICE](self.made + tries * self.each)
        _load(self.run, 0, x, x_there)
        if self.weights != 0:
            _load(self.run, self.n, w, w_there)
        var difference = List[UInt64](capacity=len(c))
        for i in range(len(c)):  # small-loop(the order's coefficients)
            difference.append(dw(c[i]))
        self.run.put(self.lambs - len(c), difference)

    def admitted(mut self) raises -> Float64:
        """SciPy's checks of the values, in its order, of a signal on the device; a sample whose weight is 0 becomes 0 where
        it has no bound. The greatest weight."""
        var runs = (self.n + ADMITTED_RUN - 1) // ADMITTED_RUN
        self.run.run[LC_ADMITTED](runs, 4 * self.n, StepArgs(0, self.weights, 0, 0, self.n, self.made))
        var said = self.run.take(self.made, 2 * runs)
        var heaviest = 1.0
        for r in range(runs):  # driver-loop: over the runs of samples
            if said[2 * r] == ADMITTED_WEIGHT:
                raise Error(_WEIGHTS_FINITE)
            if said[2 * r] == ADMITTED_SAMPLE:
                raise Error(_SIGNAL_FINITE)
            if said[2 * r] == ADMITTED_WEIGHED:
                raise Error(_SIGNAL_WEIGHED)
            var most = dv(said[2 * r + 1])
            heaviest = most if r == 0 or most > heaviest else heaviest
        return heaviest

    def solve(mut self, lambs: List[Float64]) raises:
        """A solve for each of the penalties, at most `tries`, side by side. The samples and the weights went up once."""
        var tries = len(lambs)
        var words = List[UInt64](capacity=tries)
        for k in range(tries):  # small-loop(at most SMOOTH_TRIES)
            words.append(dw(lambs[k]))
        self.run.put(self.lambs, words)
        self.run.run[LC_SMOOTH](tries, 20 * tries * self.n * (self.p + 1) * (self.p + 1), StepArgs(
            0, self.weights, self.lambs - self.p - 1, self.lambs, self.n, self.made, self.p))

    def polynomial(mut self) raises -> Int:
        """The smoother's limit, over the words of the solves: where its n words begin."""
        self.run.run[LC_POLYNOMIAL](1, 20 * self.n * self.p * self.p, StepArgs(
            0, self.weights, 0, self.made, self.n, self.made + self.n, self.p))
        return self.made

    def criterion(mut self, k: Int) raises -> Float64:
        """Try k's; infinite where the solve broke down."""
        var got = self.run.take(self.made + k * self.each, SMOOTH_WORDS)
        var v = dv(got[1])
        return v if dv(got[0]) == 0.0 and v == v else Float64(1e308) * 10.0


def _likeliest[DEVICE: Bool](mut s: Smoother[DEVICE]) raises -> Float64:
    """The penalty of the greatest restricted likelihood: SMOOTH_TRIES at a time, each round between the neighbours of the
    best of the round before."""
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
    var there = on_device_array(x)
    var n = x.count()
    if n < order + 1:
        raise Error("ValueError: Input array signal must be at least of shape (" + String(order + 1) + ",); got "
                    + String(n) + ".")
    var wx = mo_array(a, q, 1)
    var w_there = on_device_array(wx)
    var weighted = wx.address != 0
    if weighted and (wx.rank() != 1 or wx.dims[0] != n):
        raise Error("ValueError: Input array weights must have the same shape as the signal array.")
    var chosen = mo_word(q, 0) == 0
    var tries = SMOOTH_TRIES if chosen else 1
    var names: List[String] = [String("x"), String("lamb")]
    var made = FnResult(names^, List[Int](length=2, fill=FN_F64))
    if there or w_there:
        var s = Smoother[DEVICE](x, there, wx, w_there, order, tries)
        var heaviest = s.admitted()
        if not chosen and _no_penalty(f[unsafe_offset=0]):
            var stay = LentAnswers(True)
            s.run.land(0, n, stay.alloc(made, 0, [n]), FN_F64)
            put_number(made, 1, f[unsafe_offset=0])
            stay.give(made)
            return made^
        _smoothed[DEVICE](s, chosen, f[unsafe_offset=0], heaviest, True, made)
        return made^
    var y = _wide(samples_of(x))
    var w = _wide(samples_of(wx)) if weighted else List[Float64]()
    for i in range(n):  # small-loop(SciPy's checks of the values, once per call)
        if len(w) > 0 and w[i] - w[i] != 0.0:
            raise Error(_WEIGHTS_FINITE)
        if y[i] - y[i] != 0.0:
            if len(w) == 0:
                raise Error(_SIGNAL_FINITE)
            if w[i] != 0.0:
                raise Error(_SIGNAL_WEIGHED)
            y[i] = 0.0
    if not chosen and _no_penalty(f[unsafe_offset=0]):
        put_vector(made, 0, y)
        put_number(made, 1, f[unsafe_offset=0])
        return made^
    var heaviest = 1.0
    for i in range(len(w)):  # small-loop(one compare each)
        heaviest = w[i] if i == 0 or w[i] > heaviest else heaviest
    var s = Smoother[DEVICE](y, w, order, tries)
    _smoothed[DEVICE](s, chosen, f[unsafe_offset=0], heaviest, False, made)
    return made^


def _no_penalty(lamb: Float64) raises -> Bool:
    """Whether the penalty given is 0, the signal itself the answer; one below 0 is refused."""
    if not (lamb >= 0.0):
        raise Error("ValueError: Parameter lamb must be string 'reml' or a non-negative float; got lamb=" + String(lamb)
                    + ".")
    return lamb == 0.0


def _smoothed[DEVICE: Bool](mut s: Smoother[DEVICE], chosen: Bool, given: Float64, heaviest: Float64, there: Bool,
                            mut made: FnResult) raises:
    """The smoothed signal and its penalty into `made`: `given`, or the likeliest (`chosen`). `there`: the signal stays on
    the device."""
    var lamb = _likeliest[DEVICE](s) if chosen else given
    # past eight times the reach of a float64 the penalty hides the data, and the answer is its limit, a polynomial
    var limit = m64(lamb, 2.220446049250313e-16) > 8.0 * heaviest
    var at = s.made + SMOOTH_WORDS
    if not limit:
        s.solve([lamb])
        if s.criterion(0) > 1e308:
            limit = True
            made.notice(1, "The linear solver in Whittaker-Henderson smoothing detected a numerical instability. This is "
                        + "likely due to a very large value of lamb=" + String(lamb)
                        + (" or due to the weights" if s.weights != 0 else "") + ". As Whittaker-Henderson approaches a "
                        + "polynomial of degree 'order - 1' for large lamb, this polynomial (via least squares) is "
                        + "returned.")
    if limit:
        at = s.polynomial()
    if there:
        var stay = LentAnswers(True)
        s.run.land(at, s.n, stay.alloc(made, 0, [s.n]), FN_F64)
        stay.give(made)
    else:
        put_vector(made, 0, _wide(s.run.take(at, s.n)))
    put_number(made, 1, lamb)


# ---------------------------------------------------------------- find_peaks_cwt


def _with_samples[DEVICE: Bool](x: FnArray, there: Bool, var words: List[UInt64], total: Int) raises -> DesignRun[DEVICE]:
    """A run of `total` words whose first are x's samples, then the call's own `words` (x here: they hold its samples)."""
    if not there:
        return DesignRun[DEVICE](words^, total)
    var run = DesignRun[DEVICE](total)
    run.lend(0, x.address, x.count(), x.dtype)
    run.put(x.count(), words)
    return run^


def ridge_peaks[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """find_peaks_cwt: array 0 vector; lists 0 widths, 1 max_distances; floats 0 gap_thresh, 1 min_length, 2 min_snr,
    3 noise_perc, 4 window_size; words 0 max_distances, 1 gap_thresh, 2 min_length, 3 window_size given."""
    var x = mo_array(a, q, 0)
    if x.rank() != 1:
        raise Error("ValueError: mojolearn.signal.find_peaks_cwt: vector must be 1-D, got shape " + fn_shape_text(x.dims))
    var there = on_device_array(x)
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
    if not (f[unsafe_offset=3] >= 0.0 and f[unsafe_offset=3] <= 100.0):
        raise Error("ValueError: percentile must be in the range [0, 100]")
    var reach = mo_list(a, q, 1)
    if mo_word(q, 0) == 0 and a[unsafe_offset=7] == 0:
        reach = List[Float64](capacity=rows)
        for k in range(rows):  # small-loop(the widths)
            reach.append(widths[k] / 4.0)
    if len(reach) < rows:
        raise Error("ValueError: Max_distances must have at least as many rows as matr")
    var gap = f[unsafe_offset=0] if mo_word(q, 1) != 0 else ceil(widths[0])
    var shortest = f[unsafe_offset=1] if mo_word(q, 2) != 0 else ceil(Float64(rows) / 4.0)
    var window = Int(ceil(Float64(n) / 20.0))
    if mo_word(q, 3) != 0:  # (one past both ends of the signal is the signal)
        window = Int(max(f[unsafe_offset=4], 0.0)) if f[unsafe_offset=4] < Float64(2 * n + 2) else 2 * n + 2
    var at = Ridges(n, rows)
    var words = samples_here(x, there)
    for k in range(rows):  # small-loop(the widths)
        words.append(dw(widths[k]))
    for k in range(rows):  # small-loop(the widths)
        words.append(dw(points[k]))
    var joins = 0  # the columns the rows' reaches cover, for the host's split
    var apart = False
    for k in range(rows):  # small-loop(the widths)
        words.append(dw(reach[k]))
        apart = apart or not (reach[k] >= 0.0)
        joins = max(joins, Int(min(max(reach[k], 0.0), Float64(n))) if reach[k] == reach[k] else 0)
    var run = _with_samples[DEVICE](x, there, words^, at.total)
    run.clear(at.stands, n)  # no line stands at any column
    run.run[LC_RICKER](rows * n, 60 * n * work, StepArgs(0, n, at.widths, at.points, at.z))
    var start = -1
    if gap < 0.0:
        run.run[PK_BEGUN](rows, rows * n, StepArgs(n, rows))
        var begun = run.take(at.line, rows)
        for k in range(rows):  # small-loop(the widths)
            if begun[k] != 0:
                start = k
    var each = 4 * n * (joins + 4)
    for row in range(rows - 1, -1, -1):  # driver-loop: over the widths, from the widest
        var args = StepArgs(n, rows, row, start, 1 if apart else 0, d0=dw(gap))
        run.run[PK_JOIN](n, each, args)
        run.run[PK_GATHER](n, each, args)
        run.run[PK_SETTLE](n, 8 * n, args)
    run.run[PK_RIDGE](rows * n, 8 * rows * n, StepArgs(n, rows, window, d0=dw(shortest), d1=dw(f[unsafe_offset=2]), d2=dw(f[unsafe_offset=3] / 100.0)))
    run.run[PK_TALLY](n, rows * n, StepArgs(n, rows))
    var kept = run.take(at.found, n)
    var found = List[Int]()
    for col in range(n):  # small-loop(the answer: a column as often as lines end there)
        for _ in range(Int(kept[col])):
            found.append(col)
    if window < 1 and len(found) > 0:
        raise Error("ValueError: mojolearn.signal.find_peaks_cwt: window_size must be at least 1")
    put_i64(made, 0, found, [len(found)])
    return made^


# ---------------------------------------------------------------- find_peaks' distance rule


def far_enough[DEVICE: Bool](peaks: List[Int], heights: List[Float64], distance: Float64) raises -> List[Bool]:
    """Which peaks stay when, from the highest down, each one kept drops those nearer than the distance (1 or more); of two
    of one height the later counts as the higher (signal/peak_cells.mojo)."""
    var count = len(peaks)
    var keep = List[Bool](capacity=count)
    if count == 0:
        return keep^
    var runs = (count + APART_RUN - 1) // APART_RUN
    var words = List[UInt64](capacity=4 * count + runs)
    for i in range(count):  # small-loop(one word a peak, once per call)
        words.append(UInt64(peaks[i]))
    for i in range(count):  # small-loop(one word a peak, once per call)
        words.append(dw(heights[i]))
    words.resize(4 * count + runs, UInt64(0))  # every peak is undecided
    var run = DesignRun[DEVICE](words^, 4 * count + runs)
    var least = Int(min(ceil(distance), Float64(peaks[count - 1] + 1)))
    var now = 2 * count
    var next = 3 * count
    var rounds = 1
    var undecided = True
    while undecided:  # driver-loop: over the looks at the runs' words, twice as many rounds before each
        for _ in range(rounds):  # driver-loop: over the rounds
            run.run[PK_APART](runs, 16 * count, StepArgs(count, now, next, least))
            swap(now, next)
        rounds = min(2 * rounds, 64)
        var settled = run.take(4 * count, runs)
        undecided = False
        for r in range(runs):  # driver-loop: over the runs of peaks
            undecided = undecided or settled[r] == 0
    var states = run.take(now, count)
    for i in range(count):  # small-loop(one word a peak, once per call)
        keep.append(states[i] == APART_KEPT)
    return keep^
