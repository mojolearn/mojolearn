# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF scipy.signal's RESPONSES, 2-D CONVOLUTIONS, SMOOTHERS AND WAVEFORMS (lane w752, 2026-12-23): the
table "mojolearn.signal.samples.v1", one Python-free `NativeDescriptorCall` per column (`signal_samples_fn_v1[DEVICE]`:
DEVICE False the host column, True this library's GPU), whose work is signal/samples_run.mojo's over the one body
signal/samples_cells.mojo. core/schema/functions/signal_samples.json describes the public functions.

THE REQUEST (descriptor; borrowed until return):
  addresses (SM_ADDRESSES): 0 .. 2 the arrays in the row's order (0: not given), 3 and 4 the lists of numbers (float64)
  ints (SM_INTS): 9 k array k's rank, 9 k + 1 .. 9 k + 8 its extents (k = 0 .. 2), 27 + k its dtype; 30, 31 the counts of
    lists 3, 4; 32 .. 39 the operation's parameters, as its function names them
  floats (SM_FLOATS): 0 .. 5 the operation's
THE RESULT: a RESULT this entry mints. An answer made of the caller's samples is float32 when every array of samples is,
else float64; a response and a waveform are complex128 / float64. The arithmetic is float64 on every column.

ON THE HOST, on every column: the admission, the frequencies a response is taken at, a filter's own tables (its
coefficients, a smoother's weights), the one conversion of the samples to float64 words, split over the cores.

THE SAVITZKY-GOLAY WEIGHTS (`savgol_row`): the least-squares polynomial of the window, or a derivative of it, at one place.
The polynomials orthogonal over the window's places are made by their three-term recurrence, so no system is solved and a
long window or a high order loses no digits; SciPy solves the powers' normal problem by lstsq, the same weights.

CARE: once per call. No state."""
from std.math import floor
from core.d64_words import dw
from core.fn_entry_kit import (
    FN_C128, FN_F32, FN_F64, FN_I32, FN_I64, FnArray, FnIntPtr, FnResult, fn_array, fn_numbers, fn_shape_text,
)
from core.fn_words import fn_word_int
from core.host_parallel import host_parallelize
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from signal.poly_math import poly_real, poly_roots
from signal.samples_cells import (
    EDGE_FIT,SA_CHIRP_HYPERBOLIC, SA_CHIRP_LINEAR, SA_CHIRP_LOGARITHMIC, SA_CHIRP_QUADRATIC,
    SA_CHIRP_QUADRATIC_END, SA_CONVOLVE2D, SA_DELAY, SA_PULSE, SA_PULSE_ENVELOPE, SA_RANK, SA_RESPONSE_ANALOG,
    SA_RESPONSE_DIGITAL, SA_RESPONSE_ROOTS_ANALOG, SA_RESPONSE_ROOTS_DIGITAL, SA_RESPONSE_SECTIONS, SA_SAVGOL,
    SA_SAWTOOTH, SA_SQUARE, SA_SWEEP_POLY,
)
from signal.samples_run import SampleTables, samples_run
from signal.sig_math import C64, PI64, c64_abs, log64, m64, pow64

comptime SAMPLES_ABI = "mojolearn.signal.samples.v1"
comptime SM_OPERATION_COUNT = 19
comptime SM_OPERATIONS = "0 freqz -;1 freqz_sos -;2 freqz_zpk -;3 freqs -;4 freqs_zpk -;5 group_delay -;6 convolve2d -;7 correlate2d -;8 correlation_lags -;9 order_filter -;10 medfilt -;11 medfilt2d -;12 savgol_coeffs -;13 savgol_filter -;14 chirp -;15 gausspulse -;16 sawtooth -;17 square -;18 sweep_poly -"
comptime SM_ADDRESSES = 5
comptime SM_INTS = 40
comptime SM_FLOATS = 6

comptime SM_FREQZ = 0
comptime SM_FREQZ_SOS = 1
comptime SM_FREQZ_ZPK = 2
comptime SM_FREQS = 3
comptime SM_FREQS_ZPK = 4
comptime SM_GROUP_DELAY = 5
comptime SM_CONVOLVE2D = 6
comptime SM_CORRELATE2D = 7
comptime SM_CORRELATION_LAGS = 8
comptime SM_ORDER_FILTER = 9
comptime SM_MEDFILT = 10
comptime SM_MEDFILT2D = 11
comptime SM_SAVGOL_COEFFS = 12
comptime SM_SAVGOL_FILTER = 13
comptime SM_CHIRP = 14
comptime SM_GAUSSPULSE = 15
comptime SM_SAWTOOTH = 16
comptime SM_SQUARE = 17
comptime SM_SWEEP_POLY = 18

comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _U64P = MutPointer[UInt64, MutUntrackedOrigin]


# ---------------------------------------------------------------- the operands


def _array(a: FnIntPtr, q: FnIntPtr, k: Int) raises -> FnArray:
    return fn_array(a, q, k, 9 * k, 27 + k)


def _samples(x: FnArray) raises -> List[UInt64]:
    """x's words as float64 (float32, float64, int32, int64), over the host's cores."""
    var n = x.count()
    var out = List[UInt64](length=n, fill=0)
    if n == 0:
        return out^
    var dst = _U64P(unsafe_from_address=Int(out.unsafe_ptr()))
    var src = x.address
    var dtype = x.dtype
    if dtype != FN_F32 and dtype != FN_F64 and dtype != FN_I32 and dtype != FN_I64:
        raise Error("TypeError: mojolearn.signal: an array of dtype code " + String(dtype) + " is not a real array")
    var tasks = max(1, min(n // 65536, 64))
    var chunk = (n + tasks - 1) // tasks

    def part(t: Int) {imm dst, imm src, imm dtype, imm n, imm chunk}:
        for i in range(t * chunk, min((t + 1) * chunk, n)):  # parallel: this task's words
            if dtype == FN_F32:
                dst.unsafe_store(i, dw(Float64(_F32P(unsafe_from_address=src).unsafe_load(i))))
            elif dtype == FN_F64:
                dst.unsafe_store(i, _U64P(unsafe_from_address=src).unsafe_load(i))
            elif dtype == FN_I32:
                dst.unsafe_store(i, dw(Float64(_I32P(unsafe_from_address=src).unsafe_load(i))))
            else:
                dst.unsafe_store(i, dw(Float64(_I64P(unsafe_from_address=src).unsafe_load(i))))

    host_parallelize(part, tasks)
    return out^


def _numbers(x: FnArray, what: String) raises -> List[Float64]:
    """A filter's real coefficients, 1-D (a number is one of one)."""
    if x.rank() > 1:
        raise Error("ValueError: mojolearn.signal: " + what + " must be 1-D, got shape " + fn_shape_text(x.dims))
    return fn_numbers(x.address, x.count())


def _roots(x: FnArray, what: String) raises -> List[C64]:
    if x.rank() > 1:
        raise Error("ValueError: mojolearn.signal: " + what + " must be 1-D, got shape " + fn_shape_text(x.dims))
    var pair = x.dtype == FN_C128
    var words = fn_numbers(x.address, x.count() * (2 if pair else 1))
    var v = List[C64]()
    for i in range(x.count()):  # small-loop(a filter's roots)
        v.append(C64(words[2 * i], words[2 * i + 1]) if pair else C64(words[i], Float64(0)))
    return v^


def _as_words(values: List[Float64]) -> List[UInt64]:
    var w = List[UInt64](capacity=len(values))
    for i in range(len(values)):  # small-loop(a filter's or a waveform's few numbers, or the frequencies)
        w.append(dw(values[i]))
    return w^


def _root_words(roots: List[C64]) -> List[UInt64]:
    var w = List[UInt64]()
    for i in range(len(roots)):  # small-loop(a filter's roots)
        w.append(dw(roots[i].re))
        w.append(dw(roots[i].im))
    return w^


def _none() -> List[UInt64]:
    return List[UInt64]()


def _single(name: String, dtype: Int) -> FnResult:
    var names: List[String] = [name.copy()]
    var dtypes: List[Int] = [dtype]
    return FnResult(names^, dtypes^)


# ---------------------------------------------------------------- the responses


struct _Frequencies(Movable):
    """The caller's frequencies `f` and the radians `w` the response is taken at."""
    var f: List[Float64]
    var w: List[Float64]

    def __init__(out self):
        self.f = List[Float64]()
        self.w = List[Float64]()


def _digital(a: FnIntPtr, q: FnIntPtr, f: _F64P, nyquist: Bool) raises -> _Frequencies:
    """worN of a digital response: 32 its form (0 None, 1 a count, 2 frequencies), 33 the count, 34 whole; f[0] fs."""
    var fs = f[0]
    if not (fs > 0.0 and fs - fs == 0.0):
        raise Error("ValueError: Sampling frequency fs must be positive and finite, got " + String(fs))
    var form = fn_word_int(q, 32)
    var g = _Frequencies()
    if form == 2:
        g.f = fn_numbers(a[3], q[30])
        for i in range(len(g.f)):  # small-loop(the frequencies)
            g.w.append(m64(2.0 * PI64, g.f[i]) / fs)
        return g^
    var n = fn_word_int(q, 33) if form == 1 else 512
    if n < 0:
        raise Error("ValueError: worN must be nonnegative, got " + String(n))
    var whole = q[34] != 0
    var steps = n - 1 if nyquist and not whole else n
    for i in range(n):  # small-loop(the frequencies)
        # the share of the half circle (of the whole one, twice)
        var share = Float64(i) / Float64(max(steps, 1)) * (2.0 if whole else 1.0)
        g.f.append(m64(share, fs) * 0.5)
        g.w.append(m64(share, PI64))
    return g^


def _even(x: Float64) -> Float64:
    """To the nearest whole number, a tie to the even one."""
    var near = floor(x + 0.5)
    if near - x == 0.5 and floor(near * 0.5) * 2.0 != near:
        near -= 1.0
    return near


def _natural(num: List[C64], den: List[C64], count: Int) -> List[Float64]:
    """scipy.signal.findfreqs: `count` frequencies, equally spaced by their logarithms, around the filter's roots."""
    var most = Float64(0.0)
    var least = Float64(0.0)
    var seen = 0
    for k in range(len(den) + len(num) + (1 if len(den) == 0 else 0)):  # small-loop(a filter's roots)
        var r = C64(Float64(-1000), Float64(0))
        if len(den) > 0 or k > 0:
            var pole = k < len(den)
            r = den[k] if pole else num[k - max(len(den), 1)]
            if r.im < 0.0 or (not pole and c64_abs(r) >= 1e5):
                continue
        var zero = Float64(1.0) if c64_abs(r) < 1e-10 else Float64(0.0)
        var high = 3.0 * abs(r.re + zero) + 1.5 * r.im
        var low = abs(r.re + zero) + 2.0 * r.im
        most = high if seen == 0 else max(most, high)
        least = low if seen == 0 else min(least, low)
        seen += 1
    # powers of ten: a decade's edge is a matter of the logarithm's last digit, so it is taken from the exact decades
    var top = _even(_decades(most) + 0.5)
    var bottom = _even(_decades(0.1 * least) - 0.5)
    var w = List[Float64]()
    for i in range(count):  # small-loop(the frequencies)
        var share = Float64(i) / Float64(max(count - 1, 1))
        w.append(pow64(10.0, bottom + m64(top - bottom, share)))
    return w^


def _decades(x: Float64) -> Float64:
    """log10 x, exact at the powers of ten."""
    var v = log64(x) / Float64(2.302585092994046)
    var near = _even(v)
    if abs(v - near) < 1e-12:
        return near
    return v


def _analog(a: FnIntPtr, q: FnIntPtr, num: List[C64], den: List[C64]) raises -> _Frequencies:
    """worN of an analog response (32, 33 as `_digital`)."""
    var form = fn_word_int(q, 32)
    var g = _Frequencies()
    if form == 2:
        g.f = fn_numbers(a[3], q[30])
    else:
        var n = fn_word_int(q, 33) if form == 1 else 200
        if n < 0:
            raise Error("ValueError: Number of samples, " + String(n) + ", must be non-negative.")
        g.f = _natural(num, den, n)
    g.w = g.f.copy()
    return g^


def _response_fields(g: _Frequencies, mut at: Int) raises -> FnResult:
    var names: List[String] = [String("w"), String("h")]
    var dtypes: List[Int] = [FN_F64, FN_C128]
    var r = FnResult(names^, dtypes^)
    var shape: List[Int] = [len(g.f)]
    var w = _F64P(unsafe_from_address=r.alloc(0, shape))
    for i in range(len(g.f)):  # small-loop(the frequencies)
        w[i] = g.f[i]
    at = r.alloc(1, shape)
    return r^


def _response[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    var first = _array(a, q, 0)
    var second = _array(a, q, 1)
    var at = 0
    if operation == SM_FREQZ_SOS:
        var g = _digital(a, q, f, False)
        if first.rank() != 2:
            raise Error("ValueError: sos array must be 2D")
        if first.dims[1] != 6:
            raise Error("ValueError: sos array must be shape (n_sections, 6)")
        var sections = first.dims[0]
        var sos = fn_numbers(first.address, first.count())
        for s in range(sections):  # small-loop(the sections)
            if sos[6 * s + 3] != 1.0:
                raise Error("ValueError: sos[:, 3] should be all ones")
        if sections == 0:
            raise Error("ValueError: Cannot compute frequencies with no sections")
        var r = _response_fields(g, at)
        var t = SampleTables(_as_words(sos), _none(), _as_words(g.w), [Int64(sections)])
        samples_run[SA_RESPONSE_SECTIONS, DType.uint64, 2, DEVICE](t, len(g.w), 60 * sections, at)
        return r^
    if operation == SM_FREQZ or operation == SM_FREQS:
        var b = _numbers(first, String("b"))
        var av = _numbers(second, String("a")) if second.address != 0 else List[Float64](length=1, fill=Float64(1))
        if len(b) == 0 or len(av) == 0:
            raise Error("ValueError: mojolearn.signal: b and a must have at least one coefficient")
        var g: _Frequencies
        if operation == SM_FREQZ:
            g = _digital(a, q, f, q[35] != 0)
        else:
            g = _analog(a, q, poly_roots(poly_real(b)), poly_roots(poly_real(av)))
        var r = _response_fields(g, at)
        var work = 20 * (len(b) + len(av))
        var t = SampleTables(_as_words(b), _as_words(av), _as_words(g.w), [Int64(len(b)), Int64(len(av))])
        if operation == SM_FREQZ:
            samples_run[SA_RESPONSE_DIGITAL, DType.uint64, 2, DEVICE](t, len(g.w), work, at)
        else:
            samples_run[SA_RESPONSE_ANALOG, DType.uint64, 2, DEVICE](t, len(g.w), work, at)
        return r^
    var z = _roots(first, String("z"))
    var p = _roots(second, String("p"))
    var g = _digital(a, q, f, False) if operation == SM_FREQZ_ZPK else _analog(a, q, z, p)
    var r = _response_fields(g, at)
    var c = _as_words(g.w)
    c.append(dw(f[1]))
    var t = SampleTables(_root_words(z), _root_words(p), c^, [Int64(len(z)), Int64(len(p)), Int64(len(g.w))])
    var work = 20 * (len(z) + len(p) + 2)
    if operation == SM_FREQZ_ZPK:
        samples_run[SA_RESPONSE_ROOTS_DIGITAL, DType.uint64, 2, DEVICE](t, len(g.w), work, at)
    else:
        samples_run[SA_RESPONSE_ROOTS_ANALOG, DType.uint64, 2, DEVICE](t, len(g.w), work, at)
    return r^


def _group_delay[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    var b = _numbers(_array(a, q, 0), String("b"))
    var av = _numbers(_array(a, q, 1), String("a"))
    if len(b) == 0 or len(av) == 0:
        raise Error("ValueError: mojolearn.signal: b and a must have at least one coefficient")
    var g = _digital(a, q, f, False)
    var c = List[Float64](length=len(b) + len(av) - 1, fill=Float64(0))
    for i in range(len(b)):  # small-loop(the numerator's coefficients)
        for j in range(len(av)):  # small-loop(the denominator's coefficients)
            c[i + j] += m64(b[i], av[len(av) - 1 - j])
    var n = len(g.w)
    var pairs = List[Float64](length=2 * n, fill=Float64(0))
    var t = SampleTables(_as_words(c), _none(), _as_words(g.w), [Int64(len(c)), Int64(len(av) - 1)])
    samples_run[SA_DELAY, DType.uint64, 2, DEVICE](t, n, 30 * len(c), Int(pairs.unsafe_ptr()))
    var names: List[String] = [String("w"), String("gd")]
    var dtypes: List[Int] = [FN_F64, FN_F64]
    var r = FnResult(names^, dtypes^)
    var shape: List[Int] = [n]
    var w = _F64P(unsafe_from_address=r.alloc(0, shape))
    var gd = _F64P(unsafe_from_address=r.alloc(1, shape))
    var singular = 0
    var near = 0
    for i in range(n):  # small-loop(the frequencies)
        w[i] = g.f[i]
        gd[i] = pairs[2 * i]
        singular += 1 if pairs[2 * i + 1] == 1.0 else 0
        near += 1 if pairs[2 * i + 1] == 2.0 else 0
    if singular > 0:
        r.notice(1, "The group delay is singular at " + String(singular) + " of the frequencies, setting to 0")
    elif near > 0:
        r.notice(1, "The filter's denominator is extremely small at " + String(near)
            + " of the frequencies, around which a singularity may be present")
    return r^


# ---------------------------------------------------------------- the 2-D convolution


def _plane[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    """32 mode (0 full, 1 same, 2 valid), 33 boundary (EDGE_*); f[0] fillvalue."""
    var x = _array(a, q, 0)
    var h = _array(a, q, 1)
    var name = String("convolve2d") if operation == SM_CONVOLVE2D else String("correlate2d")
    if x.rank() != 2 or h.rank() != 2:
        raise Error("ValueError: " + name + " inputs must both be 2-D arrays")
    var mode = q[32]
    var flip = operation == SM_CONVOLVE2D
    var backwards = False
    if mode == 2:
        var first = x.dims[0] >= h.dims[0] and x.dims[1] >= h.dims[1]
        var other = h.dims[0] >= x.dims[0] and h.dims[1] >= x.dims[1]
        if not first and not other:
            raise Error("ValueError: For 'valid' mode, one must be at least as large as the other in every dimension")
        if not first:
            swap(x, h)
            backwards = not flip
    if x.count() == 0 or h.count() == 0:
        raise Error("ValueError: mojolearn.signal." + name + ": the inputs must not be empty")
    var r1 = x.dims[0]
    var c1 = x.dims[1]
    var r2 = h.dims[0]
    var c2 = h.dims[1]
    var rows = r1
    var cols = c1
    # the place in in1 of the kernel's first element at the answer's first
    var top = (r2 - 1) // 2
    var left = (c2 - 1) // 2
    if mode == 0:
        rows = r1 + r2 - 1
        cols = c1 + c2 - 1
        top = 0 if flip else r2 - 1
        left = 0 if flip else c2 - 1
    elif mode == 2:
        rows = r1 - r2 + 1
        cols = c1 - c2 + 1
        top = r2 - 1 if flip else 0
        left = c2 - 1 if flip else 0
    if not flip:
        top = -top
        left = -left
    var single = x.dtype == FN_F32 and h.dtype == FN_F32
    var r = _single(String("out"), FN_F32 if single else FN_F64)
    var shape: List[Int] = [rows, cols]
    var dst = r.alloc(0, shape)
    var words: List[Int64] = [
        Int64(r1), Int64(c1), Int64(r2), Int64(c2), Int64(rows), Int64(cols), Int64(top), Int64(left),
        Int64(1 if flip else 0), Int64(1 if backwards else 0), Int64(q[33]),
    ]
    var t = SampleTables(_samples(x), _samples(h), [dw(f[0])], words^)
    if single:
        samples_run[SA_CONVOLVE2D, DType.uint32, 1, DEVICE](t, rows * cols, 8 * r2 * c2, dst)
    else:
        samples_run[SA_CONVOLVE2D, DType.uint64, 1, DEVICE](t, rows * cols, 8 * r2 * c2, dst)
    return r^


def _lags(q: FnIntPtr) raises -> FnResult:
    """32 mode, 33 in1_len, 34 in2_len."""
    var mode = q[32]
    var n = q[33]
    var m = q[34]
    if n < 0 or m < 0:
        raise Error("ValueError: mojolearn.signal.correlation_lags: the lengths must not be negative")
    var first = 1 - m
    var count = max(n + m - 1, 0)
    if mode == 1:
        # SciPy takes n of the full lags around their middle one
        first += count // 2 - n // 2
        count = min(n, count)
    elif mode == 2:
        first = 0 if n >= m else n - m
        count = abs(n - m) + 1
    var r = _single(String("lags"), FN_I64)
    var shape: List[Int] = [count]
    var dst = _I64P(unsafe_from_address=r.alloc(0, shape))
    for i in range(count):  # small-loop(a run of whole numbers: no arithmetic on samples)
        dst[i] = Int64(first + i)
    return r^


# ---------------------------------------------------------------- the smoothers


def _rank_filter[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """order_filter (array 1 the footprint, 32 the rank), medfilt and medfilt2d (list 3 the window's sizes, None: 3)."""
    var x = _array(a, q, 0)
    var dims = x.dims.copy()
    if len(dims) == 0:
        dims.append(1)
    var nd = len(dims)
    if operation == SM_MEDFILT2D and nd != 2:
        raise Error("ValueError: mojolearn.signal.medfilt2d: input must be 2-D, got shape " + fn_shape_text(x.dims))
    var size = List[Int]()
    var mask = List[Float64]()
    var rank = q[32]
    var wide = False
    if operation == SM_ORDER_FILTER:
        var domain = _array(a, q, 1)
        for d in range(domain.rank()):  # small-loop(the footprint's axes)
            if domain.dims[d] % 2 != 1:
                raise Error("ValueError: Each dimension of domain argument should have an odd number of elements.")
            size.append(domain.dims[d])
        if domain.rank() != nd:
            raise Error("RuntimeError: footprint array has incorrect shape.")
        mask = fn_numbers(domain.address, domain.count())
    else:
        var given = List[Float64](length=1, fill=Float64(3))
        if a[3] != 0 and q[30] > 0:
            given = fn_numbers(a[3], q[30])
        if len(given) != 1 and len(given) != nd:
            raise Error("ValueError: mojolearn.signal: kernel_size must hold one size, or one an axis, got "
                + String(len(given)) + " for " + String(nd) + " axes")
        for d in range(nd):  # small-loop(the array's axes)
            var asked = given[d if len(given) > 1 else 0]
            var k = Int(asked)
            if k < 1 or k % 2 != 1 or Float64(k) != asked:
                raise Error("ValueError: Each element of kernel_size should be odd.")
            size.append(k)
            wide = wide or k > dims[d]
    var whole = 1
    for d in range(nd):  # small-loop(the array's axes)
        whole *= size[d]
    var words: List[Int64] = [Int64(nd), 0, 0]
    for d in range(nd):  # small-loop(the array's axes)
        words.append(Int64(dims[d]))
    var count = 0
    for k in range(whole):  # small-loop(the footprint)
        if len(mask) > 0 and mask[k] == 0.0:
            continue
        count += 1
        var at = len(words)
        for _ in range(nd):  # small-loop(the array's axes)
            words.append(0)
        var rest = k
        for d in range(nd - 1, -1, -1):  # small-loop(the array's axes)
            words[at + d] = Int64(rest % size[d] - size[d] // 2)
            rest = rest // size[d]
    if operation != SM_ORDER_FILTER:
        rank = count // 2
    elif rank < 0:
        rank += count
    if rank < 0 or rank >= count:
        raise Error("RuntimeError: rank not within filter footprint size")
    words[1] = Int64(count)
    words[2] = Int64(rank)
    var single = x.dtype == FN_F32
    var r = _single(String("out"), FN_F32 if single else FN_F64)
    var dst = r.alloc(0, dims)
    var total = x.count()
    var t = SampleTables(_samples(x), _none(), _none(), words^)
    if single:
        samples_run[SA_RANK, DType.uint32, 1, DEVICE](t, total, 8 * nd * count * count, dst)
    else:
        samples_run[SA_RANK, DType.uint64, 1, DEVICE](t, total, 8 * nd * count * count, dst)
    if wide and operation == SM_MEDFILT:
        r.notice(1, String("kernel_size exceeds volume extent: the volume will be zero-padded."))
    return r^


def savgol_row(window: Int, order: Int, deriv: Int, delta: Float64, pos: Float64) -> List[Float64]:
    """The weight of each place of the window in the deriv-th derivative at place `pos` of its polynomial (module note)."""
    var made = List[Float64](length=window, fill=Float64(0))
    if deriv > order:
        return made^
    # places scaled into [-1, 1] about the window's middle
    var middle = Float64(window - 1) * 0.5
    var scale = 2.0 / Float64(window)
    var x = List[Float64]()
    for j in range(window):  # small-loop(the window)
        x.append((Float64(j) - middle) * scale)
    var t = (pos - middle) * scale
    var p0 = List[Float64](length=window, fill=Float64(0))
    var p1 = List[Float64](length=window, fill=Float64(1))
    var d0 = List[Float64](length=deriv + 1, fill=Float64(0))
    var d1 = List[Float64](length=deriv + 1, fill=Float64(0))
    d1[0] = Float64(1)
    var norm0 = Float64(1.0)
    for k in range(order + 1):  # small-loop(the degrees)
        var norm = Float64(0.0)
        for j in range(window):  # small-loop(the window)
            norm += m64(p1[j], p1[j])
        var weight = d1[deriv] / norm
        for j in range(window):  # small-loop(the window)
            made[j] += m64(weight, p1[j])
        # p_{k+1} = x p_k - (|p_k|^2 / |p_{k-1}|^2) p_{k-1}, and the same relation differentiated
        var ratio = norm / norm0 if k > 0 else Float64(0.0)
        for j in range(window):  # small-loop(the window)
            var up = m64(x[j], p1[j]) - m64(ratio, p0[j])
            p0[j] = p1[j]
            p1[j] = up
        for m in range(deriv, -1, -1):  # small-loop(the derivatives, the highest first: each reads the one below)
            var up = m64(t, d1[m]) - m64(ratio, d0[m])
            if m > 0:
                up += m64(Float64(m), d1[m - 1])
            d0[m] = d1[m]
            d1[m] = up
        norm0 = norm
    var factor = Float64(1.0)
    for _ in range(deriv):  # small-loop(the derivatives)
        factor = m64(factor, scale / delta)
    for j in range(window):  # small-loop(the window)
        made[j] = m64(made[j], factor)
    return made^


def _savgol_admit(window: Int, order: Int, deriv: Int) raises:
    if order >= window:
        raise Error("ValueError: polyorder must be less than window_length.")
    if order < 0 or deriv < 0:
        raise Error("ValueError: mojolearn.signal: polyorder and deriv must not be negative")


def _savgol_coeffs(q: FnIntPtr, f: _F64P) raises -> FnResult:
    """32 window_length, 33 polyorder, 34 deriv, 35 pos given, 36 use (0 conv, 1 dot); f[0] delta, f[1] pos."""
    var window = q[32]
    _savgol_admit(window, q[33], q[34])
    var pos = f[1] if fn_word_int(q, 35) != 0 else Float64(window - 1) * 0.5
    if not (pos >= 0.0 and pos < Float64(window)):
        raise Error("ValueError: pos must be nonnegative and less than window_length.")
    var row = savgol_row(window, q[33], q[34], f[0], pos)
    var r = _single(String("c"), FN_F64)
    var shape: List[Int] = [window]
    var dst = _F64P(unsafe_from_address=r.alloc(0, shape))
    for j in range(window):  # small-loop(the window)
        dst[j] = row[j] if q[36] != 0 else row[window - 1 - j]
    return r^


def _savgol_filter[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    """32 window_length, 33 polyorder, 34 deriv, 35 axis, 36 mode (EDGE_*); f[0] delta, f[1] cval."""
    var x = _array(a, q, 0)
    var window = q[32]
    var edge = q[36]
    _savgol_admit(window, q[33], q[34])
    if x.rank() < 1:
        raise Error("ValueError: mojolearn.signal.savgol_filter: x must have at least one axis")
    var axis = q[35] + x.rank() if q[35] < 0 else q[35]
    if axis < 0 or axis >= x.rank():
        raise Error("ValueError: axis " + String(q[35]) + " is out of bounds for array of dimension " + String(x.rank()))
    var n = x.dims[axis]
    if edge == EDGE_FIT and window > n:
        raise Error("ValueError: If mode is 'interp', window_length must be less than or equal to the size of x.")
    var inner = 1
    for d in range(axis + 1, x.rank()):  # small-loop(the axes after it)
        inner *= x.dims[d]
    var single = x.dtype == FN_F32
    var r = _single(String("y"), FN_F32 if single else FN_F64)
    var dst = r.alloc(0, x.dims)
    var total = x.count()
    if total == 0:
        return r^
    # a row a place of the window (the edges' polynomials), then the middle's; only the rows the edges read are made
    var rows = List[UInt64](length=(window + 1) * window, fill=0)
    var half = window // 2
    if edge == EDGE_FIT:
        for pos in range(window):  # small-loop(the window's places)
            if pos < half or pos >= window - half:
                var row = savgol_row(window, q[33], q[34], f[0], Float64(pos))
                for j in range(window):  # small-loop(the window)
                    rows[pos * window + j] = dw(row[j])
    var middle = savgol_row(window, q[33], q[34], f[0], Float64(window - 1) * 0.5)
    for j in range(window):  # small-loop(the window)
        rows[window * window + j] = dw(middle[j])
    var words: List[Int64] = [Int64(n), Int64(inner), Int64(window), Int64(edge)]
    var t = SampleTables(_samples(x), rows^, [dw(f[1])], words^)
    if single:
        samples_run[SA_SAVGOL, DType.uint32, 1, DEVICE](t, total, 8 * window, dst)
    else:
        samples_run[SA_SAVGOL, DType.uint64, 1, DEVICE](t, total, 8 * window, dst)
    return r^


# ---------------------------------------------------------------- the waveforms


def _waveform[OP: Int, WORDS: Int, DEVICE: Bool](x: FnArray, b: List[Float64], c: List[Float64], dst: Int) raises:
    var t = SampleTables(_samples(x), _as_words(b), _as_words(c), [Int64(len(b))])
    samples_run[OP, DType.uint64, WORDS, DEVICE](t, x.count(), 200, dst)


def _chirp_run[WORDS: Int, DEVICE: Bool](x: FnArray, q: FnIntPtr, f: _F64P, dst: Int) raises:
    """32 method (0 linear, 1 quadratic, 2 logarithmic, 3 hyperbolic), 33 vertex_zero; f: f0, t1, f1, phi."""
    var method = q[32]
    var f0 = f[0]
    var t1 = f[1]
    var f1 = f[2]
    var none = List[Float64]()
    if method == 2 and m64(f0, f1) <= 0.0:
        raise Error("ValueError: For a logarithmic chirp, f0 and f1 must be nonzero and have the same sign.")
    if method == 3 and (f0 == 0.0 or f1 == 0.0):
        raise Error("ValueError: For a hyperbolic chirp, f0 and f1 must be nonzero.")
    var c: List[Float64] = [f[3] / 180.0, f0, t1, f1, Float64(0.0)]
    if method >= 2 and f0 == f1:
        method = 0  # one frequency throughout
        t1 = Float64(1.0)
    if t1 == 0.0:
        raise Error("ZeroDivisionError: float division by zero")
    if method == 0:
        c[4] = (f1 - f0) / t1
        _waveform[SA_CHIRP_LINEAR, WORDS, DEVICE](x, none, c, dst)
    elif method == 1:
        c[4] = (f1 - f0) / m64(t1, t1)
        if q[33] != 0:
            _waveform[SA_CHIRP_QUADRATIC, WORDS, DEVICE](x, none, c, dst)
        else:
            _waveform[SA_CHIRP_QUADRATIC_END, WORDS, DEVICE](x, none, c, dst)
    elif method == 2:
        c[4] = t1 / log64(f1 / f0)
        _waveform[SA_CHIRP_LOGARITHMIC, WORDS, DEVICE](x, none, c, dst)
    else:
        c[4] = -m64(f1, t1) / (f0 - f1)
        _waveform[SA_CHIRP_HYPERBOLIC, WORDS, DEVICE](x, none, c, dst)


def _pulse[DEVICE: Bool](x: FnArray, q: FnIntPtr, f: _F64P) raises -> FnResult:
    """32 retquad, 33 retenv; f: fc, bw, bwr."""
    if f[0] < 0.0:
        raise Error("ValueError: Center frequency (fc=" + String(f[0]) + ") must be >=0.")
    if f[1] <= 0.0:
        raise Error("ValueError: Fractional bandwidth (bw=" + String(f[1]) + ") must be > 0.")
    if f[2] >= 0.0:
        raise Error("ValueError: Reference level for bandwidth (bwr=" + String(f[2]) + ") must be < 0 dB")
    var width = m64(m64(PI64, f[0]), f[1])
    # exp(-a t^2) whose spectrum is down by bwr dB at half the bandwidth
    var c: List[Float64] = [-m64(width, width) / (4.0 * m64(f[2] / 20.0, Float64(2.302585092994046))), f[0]]
    var names: List[String] = [String("yI"), String("yQ"), String("yenv")]
    var dtypes: List[Int] = [FN_F64, FN_F64, FN_F64]
    var r = FnResult(names^, dtypes^)
    var n = x.count()
    var none = List[Float64]()
    if q[32] == 0:
        _waveform[SA_PULSE, 1, DEVICE](x, none, c, r.alloc(0, x.dims))
    else:
        var both = List[Float64](length=max(2 * n, 1), fill=Float64(0))
        _waveform[SA_PULSE, 2, DEVICE](x, none, c, Int(both.unsafe_ptr()))
        var i_at = _F64P(unsafe_from_address=r.alloc(0, x.dims))
        var q_at = _F64P(unsafe_from_address=r.alloc(1, x.dims))
        var from_ = _F64P(unsafe_from_address=Int(both.unsafe_ptr()))
        var tasks = max(1, min(n // 65536, 64))
        var chunk = (n + tasks - 1) // tasks

        def apart(t: Int) {imm i_at, imm q_at, imm from_, imm n, imm chunk}:
            for i in range(t * chunk, min((t + 1) * chunk, n)):  # parallel: this task's copies
                i_at.unsafe_store(i, from_.unsafe_load(2 * i))
                q_at.unsafe_store(i, from_.unsafe_load(2 * i + 1))

        host_parallelize(apart, tasks)
        _ = len(both)  # read through its pointer above
    if q[33] != 0:
        _waveform[SA_PULSE_ENVELOPE, 1, DEVICE](x, none, c, r.alloc(2, x.dims))
    return r^


def _waves[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    var x = _array(a, q, 0)
    if operation == SM_GAUSSPULSE:
        return _pulse[DEVICE](x, q, f)
    if operation == SM_CHIRP:
        var turning = q[34] != 0
        var r = _single(String("y"), FN_C128 if turning else FN_F64)
        var dst = r.alloc(0, x.dims)
        if turning:
            _chirp_run[2, DEVICE](x, q, f, dst)
        else:
            _chirp_run[1, DEVICE](x, q, f, dst)
        return r^
    var r = _single(String("y"), FN_F64)
    var dst = r.alloc(0, x.dims)
    var none = List[Float64]()
    if operation == SM_SAWTOOTH:
        _waveform[SA_SAWTOOTH, 1, DEVICE](x, none, [f[0]], dst)
    elif operation == SM_SQUARE:
        _waveform[SA_SQUARE, 1, DEVICE](x, none, [f[0]], dst)
    else:
        # the polynomial integrated from zero
        var poly = fn_numbers(a[3], q[30])
        var whole = List[Float64]()
        for i in range(len(poly)):  # small-loop(the coefficients)
            whole.append(poly[i] / Float64(len(poly) - i))
        whole.append(Float64(0))
        _waveform[SA_SWEEP_POLY, 1, DEVICE](x, whole, [f[0] / 180.0], dst)
    return r^


def _run[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    if operation <= SM_FREQS_ZPK:
        return _response[DEVICE](operation, a, q, f)
    if operation == SM_GROUP_DELAY:
        return _group_delay[DEVICE](a, q, f)
    if operation <= SM_CORRELATE2D:
        return _plane[DEVICE](operation, a, q, f)
    if operation == SM_CORRELATION_LAGS:
        return _lags(q)
    if operation <= SM_MEDFILT2D:
        return _rank_filter[DEVICE](operation, a, q)
    if operation == SM_SAVGOL_COEFFS:
        return _savgol_coeffs(q, f)
    if operation == SM_SAVGOL_FILTER:
        return _savgol_filter[DEVICE](a, q, f)
    return _waves[DEVICE](operation, a, q, f)


def signal_samples_fn_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                                       result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.signal.samples.v1" on the column DEVICE names (module note)."""
    try:
        if (na != SM_ADDRESSES or np != SM_INTS or nf != SM_FLOATS or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: mojolearn.signal samples entry: the request layout differs")
        if operation < 0 or operation >= SM_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn.signal samples entry: unknown operation " + String(operation))
        var fields = _run[DEVICE](operation, FnIntPtr(unsafe_from_address=aa), FnIntPtr(unsafe_from_address=pp),
                                  _F64P(unsafe_from_address=ff))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
