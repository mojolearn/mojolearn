# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""scipy.signal's FUNCTIONS OF A SPECTRUM (SciPy 1.18.1, _signaltools.py, _czt.py; lane w752b, 2026-12-23): fftconvolve,
oaconvolve, hilbert, hilbert2, envelope, resample, czt and zoom_fft. Each is a sequence of signal/spectral_work.mojo's
steps, written once for both columns: on the device for a device request, every element of every step. The answers are
float32 or complex64, as every transform of this library; the weights of a step are float64.

THE CONVOLUTIONS ARE ONE BODY. Every convolved axis is seen as blocks of a step: fftconvolve has one block, of a length
the transforms are fast at; oaconvolve cuts the longer input into blocks of the length whose transforms cost least a kept
point (SciPy's rule: N = K log(2 e N) for an overlap K, solved here by iteration for its Lambert W, then the next fast
length), transforms every block at once and adds their overlaps. When one block is best it is fftconvolve, as SciPy's.

A SPECTRUM'S STEPS ARE TABLES. hilbert keeps the positive frequencies twice; resample keeps the frequencies the two
lengths share, the unpaired one of an even length split or joined; envelope does both around its band; czt multiplies by
the chirp exp(-i pi k^2 / m), whose angles are reduced as whole numbers. A table has one line's length, whatever the
number of lines, and is made on the host as the FFT family makes its twiddles.

TWO SCIPY RESULTS NOT FOLLOWED (envelope): with a band that starts at 0 SciPy 1.18.1 answers a residual of zeros (its
slice Z[0:] is the whole spectrum), and a band that ends at 0 selects nothing; here a band is the frequencies it names.

CARE: once per call. No state."""
from std.math import ceil, floor
from core.d64_words import dv, dw
from core.fn_entry_kit import FN_C64, FN_F32, FN_F64, FnArray, FnF64Ptr, FnIntPtr, FnResult, fn_shape_text
from core.host_parallel import host_parallelize
from signal.fn_entry import _fast_len
from signal.more_request import (
    mo_array, mo_axis, mo_complex, mo_is_complex, mo_list, mo_one, mo_whole_list, mo_window, mo_window_form, mo_word,
)
from signal.result_put import put_vector
from signal.sig_math import C64, PI64, c64_abs, c64_div, c64_mul, cospi64, exp64, log64, m64, sinpi64
from signal.spectral_work import (
    SC_COMPLEX, SC_FOLD, SC_GATHER, SC_PRODUCT, SC_PRODUCT_REAL, SC_REAL, SC_SIZE, SpectralWork,
)
from x_fft.fft_plan import FFT_MAX_N, fft_cos_sin64
from x_fft.r2r_body import datan2_words


# ---------------------------------------------------------------- lines and tables


struct Lines(Movable):
    """An array along one axis: `outer` blocks of `n` x `inner` values."""
    var outer: Int
    var n: Int
    var inner: Int

    def __init__(out self, dims: List[Int], axis: Int):
        self.outer = 1
        self.inner = 1
        for d in range(len(dims)):  # driver-loop: over the array's axes
            if d < axis:
                self.outer *= dims[d]
            elif d > axis:
                self.inner *= dims[d]
        self.n = dims[axis]

    def dims(self, n: Int) -> List[Int]:
        var d: List[Int] = [self.outer, n, self.inner]
        return d^


struct Table(Movable):
    """SC_GATHER's table: for each element of a line two places of the source line (-1: none) and their weights."""
    var places: List[Int64]
    var weights: List[UInt64]

    def __init__(out self, length: Int):
        self.places = List[Int64](length=2 * length, fill=Int64(-1))
        self.weights = List[UInt64](length=4 * length, fill=0)

    def put(mut self, k: Int, side: Int, place: Int, weight: C64):
        self.places[2 * k + side] = Int64(place)
        self.weights[2 * (2 * k + side)] = dw(weight.re)
        self.weights[2 * (2 * k + side) + 1] = dw(weight.im)

    def real(mut self, k: Int, side: Int, place: Int, weight: Float64):
        self.put(k, side, place, C64(weight, Float64(0)))


def _gather[DEVICE: Bool](mut w: SpectralWork[DEVICE], x: Int, g: Lines, src_len: Int, length: Int, var t: Table) raises -> Int:
    """The complex array x (lines of src_len) through the table: lines of `length`."""
    var q: List[Int64] = [Int64(g.inner), Int64(src_len), Int64(length)]
    for i in range(len(t.places)):  # small-loop(the table)
        q.append(t.places[i])
    var weights = t.weights.copy()
    return w.cell[SC_GATHER](x, x, weights^, q^, g.outer * length * g.inner, 2)


def _made_complex[DEVICE: Bool](mut w: SpectralWork[DEVICE], x: Int, count: Int) raises -> Int:
    return w.cell[SC_COMPLEX](x, x, List[UInt64](), List[Int64](), count, 2)


def _count(dims: List[Int]) -> Int:
    var n = 1
    for d in range(len(dims)):  # driver-loop: over the array's axes
        n *= dims[d]
    return n


def _words(x: FnArray) -> Int:
    return x.count() * (2 if mo_is_complex(x) else 1)


def _given_axis(x: FnArray, axis: Int, name: String) raises -> Int:
    if x.rank() < 1:
        raise Error("ValueError: mojolearn.signal." + name + ": x must have at least one axis")
    return mo_axis(axis, x.rank())


def _length_check(n: Int) raises:
    if n > FFT_MAX_N:
        raise Error("ValueError: mojolearn.signal: the transform of a line is longer than 2**30 points")


# ---------------------------------------------------------------- the convolutions


struct _Axis(ImplicitlyCopyable, Movable):
    """One axis of a convolution: the inputs' lengths, whether it is convolved, the blocks and what is kept."""
    var s1: Int
    var s2: Int
    var convolved: Bool
    var block: Int
    var step: Int
    var blocks1: Int
    var blocks2: Int
    var piece1: Int
    var piece2: Int
    var full: Int
    var start: Int
    var kept: Int

    def __init__(out self, s1: Int, s2: Int, convolved: Bool):
        self.s1 = s1
        self.s2 = s2
        self.convolved = convolved
        self.full = s1 + s2 - 1 if convolved else max(s1, s2)
        self.block = _fast_len(self.full) if convolved else self.full
        self.step = 0
        self.blocks1 = 1
        self.blocks2 = 1
        self.piece1 = s1
        self.piece2 = s2
        self.start = 0
        self.kept = self.full

    def cut(mut self):
        """oaconvolve's blocks, where more than one is best."""
        var long = max(self.s1, self.s2)
        var short = min(self.s1, self.s2)
        if not self.convolved or long == short or short < 2 or 2 * short >= long:
            return
        var overlap = Float64(short - 1)
        var size = 4.0 * overlap + 4.0
        for _ in range(60):  # small-loop(each pass cuts the error by the overlap's share of the block)
            size = m64(overlap, log64(2.0 * size) + 1.0)
        var block = _fast_len(Int(ceil(size)))
        if block >= long:
            return
        self.block = block
        self.step = block - short + 1
        var count = (long + self.step - 1) // self.step
        if self.s1 >= self.s2:
            self.blocks1 = count
            self.piece1 = self.step
        else:
            self.blocks2 = count
            self.piece2 = self.step

    def blocks(self) -> Int:
        return max(self.blocks1, self.blocks2)


def _split[DEVICE: Bool](mut w: SpectralWork[DEVICE], x: Int, plan: List[_Axis], first: Bool, width: Int,
                         mut dims: List[Int]) raises -> Int:
    """An input with every axis as (blocks, piece), zeros past its end; `width` words a value."""
    var at = x
    dims = List[Int]()
    for d in range(len(plan)):  # driver-loop: over the axes
        dims.append(plan[d].s1 if first else plan[d].s2)
    for d in range(len(plan)):  # driver-loop: over the axes
        var blocks = plan[d].blocks1 if first else plan[d].blocks2
        if blocks == 1:
            continue
        var g = Lines(dims, d)
        var length = blocks * (plan[d].piece1 if first else plan[d].piece2)
        var q: List[Int64] = [Int64(g.inner * width), Int64(length), Int64(g.n), 1, 0, Int64(length)]
        at = w.cell[SC_FOLD](at, at, List[UInt64](), q^, g.outer * length * g.inner * width, 1)
        dims[d] = length
    var pairs = List[Int]()
    for d in range(len(plan)):  # driver-loop: over the axes
        var blocks = plan[d].blocks1 if first else plan[d].blocks2
        pairs.append(blocks)
        pairs.append(dims[d] // blocks)
    dims = pairs^
    return at


def _forward[DEVICE: Bool](mut w: SpectralWork[DEVICE], x: Int, plan: List[_Axis], real: Bool, mut dims: List[Int]
                           ) raises -> Int:
    """The transform along every convolved axis, the last of them first; of real input its half spectrum."""
    var at = x
    var first = True
    for d in range(len(plan) - 1, -1, -1):  # driver-loop: over the axes
        if not plan[d].convolved:
            continue
        var n = plan[d].block
        var half = real and first
        var keep = n // 2 + 1 if half else n
        at = w.fft(at, half, dims, 2 * d + 1, n, keep, False, False)
        dims[2 * d + 1] = keep
        first = False
    return at


def _steps(own: List[Int], whole: List[Int]) -> List[Int64]:
    """An operand's row-major steps, 0 along an axis it repeats."""
    var steps = List[Int64](length=len(own), fill=Int64(0))
    var stride = 1
    for d in range(len(own) - 1, -1, -1):  # driver-loop: over the axes
        if own[d] != 1 or whole[d] == 1:
            steps[d] = Int64(stride)
        stride *= own[d]
    return steps^


def convolve_spectra[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, overlap_add: Bool) raises -> FnResult:
    """fftconvolve, oaconvolve: arrays 0 and 1; word 0 mode (0 full, 1 same, 2 valid), 1 axes' form (0 None, 1 a list, 2
    one number, word 2); list 0 axes."""
    var x1 = mo_array(a, q, 0)
    var x2 = mo_array(a, q, 1)
    var mode = mo_word(q, 0)
    if x1.rank() != x2.rank():
        raise Error("ValueError: in1 and in2 should have the same dimensionality")
    var rank = x1.rank()
    var paired = mo_is_complex(x1) or mo_is_complex(x2)
    var out = mo_one(String("out"), FN_C64 if paired else FN_F32)
    if x1.count() == 0 or x2.count() == 0:
        _ = out.alloc(0, [0])
        return out^
    var form = mo_word(q, 1)
    var axes = List[Int]()
    if form == 1:
        axes = mo_whole_list(a, q, 0, String("axes"))
    elif form == 2:
        axes.append(mo_word(q, 2))
    if form != 0 and len(axes) == 0:
        raise Error("ValueError: when provided, axes cannot be empty")
    var chosen = List[Bool](length=rank, fill=form == 0)
    for i in range(len(axes)):  # driver-loop: over the caller's axes
        var k = axes[i] + rank if axes[i] < 0 else axes[i]
        if k < 0 or k >= rank:
            raise Error("ValueError: axes exceeds dimensionality of input")
        if chosen[k]:
            raise Error("ValueError: all axes must be unique")
        chosen[k] = True
    var ok1 = True
    var ok2 = True
    for d in range(rank):  # driver-loop: over the axes
        # an axis of length 1 is repeated: no transform is needed
        chosen[d] = chosen[d] and x1.dims[d] != 1 and x2.dims[d] != 1
        if chosen[d]:
            ok1 = ok1 and x1.dims[d] >= x2.dims[d]
            ok2 = ok2 and x2.dims[d] >= x1.dims[d]
        elif x1.dims[d] != x2.dims[d] and x1.dims[d] != 1 and x2.dims[d] != 1:
            raise Error("ValueError: incompatible shapes for in1 and in2: " + fn_shape_text(x1.dims) + " and "
                + fn_shape_text(x2.dims))
    if mode == 2 and not ok1:
        if not ok2:
            raise Error("ValueError: For 'valid' mode, one must be at least as large as the other in every dimension")
        swap(x1, x2)
    var plan = List[_Axis]()
    var kept = List[Int]()
    var any = False
    for d in range(rank):  # driver-loop: over the axes
        var one = _Axis(x1.dims[d], x2.dims[d], chosen[d])
        if overlap_add:
            one.cut()
        if mode == 1:
            one.kept = one.s1
        elif mode == 2 and one.convolved:
            one.kept = one.s1 - one.s2 + 1
        one.start = (one.full - one.kept) // 2
        any = any or one.convolved
        plan.append(one)
        kept.append(one.kept)
        _length_check(one.block)
    if rank == 0:
        plan.append(_Axis(1, 1, False))
    var dst = out.alloc(0, kept)
    var w = SpectralWork[DEVICE]()
    var pairs1 = mo_is_complex(x1)
    var pairs2 = mo_is_complex(x2)
    var d1 = List[Int]()
    var d2 = List[Int]()
    var p1 = w.upload(x1.address, _words(x1))
    var p2 = w.upload(x2.address, _words(x2))
    p1 = _split(w, p1, plan, True, 2 if pairs1 else 1, d1)
    p2 = _split(w, p2, plan, False, 2 if pairs2 else 1, d2)
    var made: Int
    if any or paired:
        # two real inputs: half spectra; a real one beside a complex one: made complex by its first transform
        p1 = _spectrum(w, p1, plan, pairs1, paired, d1)
        p2 = _spectrum(w, p2, plan, pairs2, paired, d2)
    var dims = List[Int]()
    for d in range(len(d1)):  # driver-loop: over the axes and their blocks
        dims.append(max(d1[d], d2[d]))
    var words: List[Int64] = [Int64(len(dims))]
    for d in range(len(dims)):  # driver-loop: over the axes and their blocks
        words.append(Int64(dims[d]))
    var s1 = _steps(d1, dims)
    var s2 = _steps(d2, dims)
    for d in range(len(dims)):  # driver-loop: over the axes and their blocks
        words.append(s1[d])
    for d in range(len(dims)):  # driver-loop: over the axes and their blocks
        words.append(s2[d])
    if any or paired:
        made = w.cell[SC_PRODUCT](p1, p2, List[UInt64](), words^, _count(dims), 2)
    else:
        made = w.cell[SC_PRODUCT_REAL](p1, p2, List[UInt64](), words^, _count(dims), 1)
    if any:
        # the inverses, the half spectrum's axis last
        var last = -1
        for d in range(len(plan)):  # driver-loop: over the axes
            if plan[d].convolved:
                last = d
        for d in range(len(plan)):  # driver-loop: over the axes
            if plan[d].convolved:
                var n = plan[d].block
                made = w.fft(made, False, dims, 2 * d + 1, n, n, True, d == last and not paired)
                dims[2 * d + 1] = n
    var width = 2 if paired else 1
    for d in range(len(plan)):  # driver-loop: over the axes
        var one = plan[d]
        if not one.convolved and one.kept == one.full:
            continue
        # the blocks of this axis are beside their elements: the lines are the two axes together
        var outer = 1
        var inner = width
        for i in range(2 * d):  # driver-loop: over the axes before it
            outer *= dims[i]
        for i in range(2 * d + 2, len(dims)):  # driver-loop: over the axes after it
            inner *= dims[i]
        var step = one.step if one.blocks() > 1 else dims[2 * d + 1] + one.full
        var fold: List[Int64] = [Int64(inner), Int64(step), Int64(dims[2 * d + 1]), Int64(one.blocks()), Int64(one.start),
                                 Int64(one.kept)]
        made = w.cell[SC_FOLD](made, made, List[UInt64](), fold^, outer * one.kept * inner, 1)
        dims[2 * d] = 1
        dims[2 * d + 1] = one.kept
    w.download(made, _count(kept) * width, dst)
    return out^


def _spectrum[DEVICE: Bool](mut w: SpectralWork[DEVICE], x: Int, plan: List[_Axis], pairs: Bool, paired: Bool,
                            mut dims: List[Int]) raises -> Int:
    """An input's spectrum: half of it when neither input is complex, else whole; with no axis to transform, a real input
    as complex values."""
    if not paired:
        return _forward(w, x, plan, True, dims)
    var at = x
    if not pairs:
        at = _made_complex(w, x, _count(dims))
    return _forward(w, at, plan, False, dims)


# ---------------------------------------------------------------- the analytic signals


def _analytic_table(n: Int, whole: Bool) -> Table:
    """hilbert's weights (whole: hilbert2's of one axis, which drop the unpaired frequency of an even length)."""
    var t = Table(n)
    var top = (n + 1) // 2
    for k in range(top):  # small-loop(one line's table)
        t.real(k, 0, k, Float64(1.0) if k == 0 else Float64(2.0))
    if n % 2 == 0 and not whole:
        t.real(n // 2, 0, n // 2, Float64(1.0))
    return t^


def hilbert_signal[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """hilbert: word 0 N given, 1 N, 2 axis."""
    var x = mo_array(a, q, 0)
    var axis = _given_axis(x, mo_word(q, 2), String("hilbert"))
    var n = mo_word(q, 1) if mo_word(q, 0) != 0 else x.dims[axis]
    if n <= 0:
        raise Error("ValueError: N must be positive.")
    _length_check(n)
    var g = Lines(x.dims, axis)
    var shape = x.dims.copy()
    shape[axis] = n
    var out = mo_one(String("xa"), FN_C64)
    var dst = out.alloc(0, shape)
    var w = SpectralWork[DEVICE]()
    if _count(shape) == 0 or x.count() == 0:
        if _count(shape) != 0:
            raise Error("ValueError: mojolearn.signal.hilbert: x has no elements")
        return out^
    var at = w.upload(x.address, x.count())
    at = w.fft(at, True, g.dims(g.n), 1, n, n, False, False)
    at = _gather(w, at, g, n, n, _analytic_table(n, False))
    at = w.fft(at, False, g.dims(n), 1, n, n, True, False)
    w.download(at, 2 * _count(shape), dst)
    return out^


def hilbert_plane[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """hilbert2: word 0 N's form (0 None, 1 a list, 2 one number, word 1); list 0 N, list 1 axes."""
    var x = mo_array(a, q, 0)
    var shape = x.dims.copy()
    while len(shape) < 2:  # driver-loop: np.atleast_nd(x, 2)
        shape.insert(0, 1)
    var given = mo_whole_list(a, q, 1, String("axes"))
    if len(given) != 2:
        raise Error("ValueError: axes must be a tuple of length 2")
    if given[0] == given[1]:
        raise Error("ValueError: axes must contain 2 distinct axes")
    var axes: List[Int] = [mo_axis(given[0], len(shape)), mo_axis(given[1], len(shape))]
    if axes[0] == axes[1]:
        raise Error("ValueError: axes must contain 2 distinct axes")
    var lengths: List[Int] = [shape[axes[0]], shape[axes[1]]]
    var form = mo_word(q, 0)
    if form == 2:
        if mo_word(q, 1) <= 0:
            raise Error("ValueError: N must be positive.")
        lengths = [mo_word(q, 1), mo_word(q, 1)]
    elif form == 1:
        lengths = mo_whole_list(a, q, 0, String("N"))
        if len(lengths) != 2 or lengths[0] <= 0 or lengths[1] <= 0:
            raise Error("ValueError: When given as a tuple, N must hold exactly two positive integers")
    if x.count() == 0:
        raise Error("ValueError: mojolearn.signal.hilbert2: x has no elements")
    var w = SpectralWork[DEVICE]()
    var at = w.upload(x.address, x.count())
    for i in range(2):  # driver-loop: over the two axes
        var g = Lines(shape, axes[i])
        _length_check(lengths[i])
        at = w.fft(at, i == 0, g.dims(g.n), 1, lengths[i], lengths[i], False, False)
        shape[axes[i]] = lengths[i]
        at = _gather(w, at, g, lengths[i], lengths[i], _analytic_table(lengths[i], True))
    for i in range(2):  # driver-loop: over the two axes
        var g = Lines(shape, axes[i])
        at = w.fft(at, False, g.dims(g.n), 1, g.n, g.n, True, False)
    var out = mo_one(String("xa"), FN_C64)
    w.download(at, 2 * _count(shape), out.alloc(0, shape))
    return out^


# ---------------------------------------------------------------- resampling


def _keeps(f: Int, lo: Int, hi: Int, lowpass: Bool, n: Int) -> Bool:
    """Whether envelope's residual keeps the frequency f (-n/2 <= f < n/2) outside its band [lo, hi)."""
    if f >= lo and f < hi:
        return False
    return not lowpass or f < lo


def _resample_table(n: Int, num: Int, real: Bool, window: List[Float64], band: List[Int], fade: Float64) -> Table:
    """The spectrum of num values from that of n (`band` empty, or lo, hi, lowpass: envelope's residual), each weight
    times `fade`. Of a real signal the answer's real part is read, so the positive frequencies alone are kept, twice."""
    var t = Table(num)
    var m = min(n, num)
    var paired = m % 2 == 0 and num != n
    for k in range(num):  # small-loop(one line's table)
        var f = k if k <= m // 2 else k - num
        if abs(f) > m // 2 or (f < 0 and (real or -f > (m - 1) // 2)):
            continue
        var weight = fade
        if real and f > 0:
            weight = 2.0 * fade
        if f > 0 and 2 * f == m:
            if real:
                # irfft reads the unpaired frequency once
                weight = 2.0 * fade if num < n else fade
            elif num > n:
                weight = 0.5 * fade
        var src = f if f >= 0 else n + f
        var own = f if 2 * f < n else f - n
        if len(band) == 3 and not _keeps(own, band[0], band[1], band[2] != 0, n):
            weight = 0.0
        if len(window) > 0:
            # the window's value at this frequency, a real signal's folded over the two signs
            var w = window[(src + (n + 1) // 2) % n]
            if real and f > 0:
                w = 0.5 * (w + window[(n - src + (n + 1) // 2) % n])
            weight = m64(weight, w)
        t.real(k, 0, src, weight)
        if not real and paired and num < n and 2 * f == m:
            # the pair of the shorter length's unpaired frequency joins it
            var other = weight if len(window) == 0 else m64(fade, window[(n - src + (n + 1) // 2) % n])
            if len(band) == 3 and not _keeps(-f, band[0], band[1], band[2] != 0, n):
                other = 0.0
            t.real(k, 1, n - src, other)
    if not real and m % 2 == 0 and num > n:
        # the longer length holds the unpaired frequency as a pair of halves
        var k = m // 2
        t.places[2 * (num - k)] = t.places[2 * k]
        for i in range(2):  # small-loop(a weight's two words)
            t.weights[4 * (num - k) + i] = t.weights[4 * k + i]
    return t^


def resample_signal[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """resample: word 0 num, 1 axis, 2 domain (0 time, 1 freq), 3 t given; list 0 t; the window. Fields resampled_x,
    resampled_t."""
    var x = mo_array(a, q, 0)
    var num = mo_word(q, 0)
    var spectral = mo_word(q, 2) != 0
    var axis = _given_axis(x, mo_word(q, 1), String("resample"))
    var n = x.dims[axis]
    if num < 1 or x.count() == 0:
        raise Error("ValueError: mojolearn.signal.resample: num must be positive and x not empty, got num=" + String(num)
            + " and shape " + fn_shape_text(x.dims))
    _length_check(max(n, num))
    var window = mo_window(a, q, f, n, False, String("resample"))
    if len(window) != 0:
        if len(window) != n:
            raise Error("ValueError: window.shape=(" + String(len(window)) + ",) != (" + String(n) + ",), i.e., window "
                + "length is not equal to number of frequency bins!")
        if mo_window_form(q) == 3:
            # values are at the transform's frequencies, a named window about its middle
            var turned = List[Float64](capacity=n)
            for i in range(n):  # small-loop(one line's table)
                turned.append(window[(i + n // 2) % n])
            window = turned^
    var pairs = mo_is_complex(x)
    var real = not pairs and not spectral
    var names: List[String] = [String("resampled_x"), String("resampled_t")]
    var dtypes: List[Int] = [FN_F32 if real else FN_C64, FN_F64]
    var out = FnResult(names^, dtypes^)
    var shape = x.dims.copy()
    shape[axis] = num
    var dst = out.alloc(0, shape)
    var g = Lines(x.dims, axis)
    var w = SpectralWork[DEVICE]()
    var at = w.upload(x.address, _words(x))
    if not spectral:
        at = w.fft(at, not pairs, g.dims(n), 1, n, n, False, False)
    elif not pairs:
        at = _made_complex(w, at, x.count())
    # the inverse divides by num and a sample keeps its size: times num / n
    var fade = Float64(num) / Float64(n)
    at = _gather(w, at, g, n, num, _resample_table(n, num, real, window, List[Int](), fade))
    at = w.fft(at, False, g.dims(num), 1, num, num, True, False)
    if real:
        at = w.cell[SC_REAL](at, at, List[UInt64](), List[Int64](), _count(shape), 1)
    w.download(at, _count(shape) * (1 if real else 2), dst)
    if mo_word(q, 3) != 0:
        var t = mo_list(a, q, 0)
        if len(t) < 2:
            raise Error("IndexError: index 1 is out of bounds for axis 0 with size " + String(len(t)))
        var step = m64(t[1] - t[0], Float64(n)) / Float64(num)
        var times = List[Float64](capacity=num)
        for i in range(num):  # small-loop(the sample times: an arithmetic run)
            times.append(t[0] + m64(step, Float64(i)))
        put_vector(out, 1, times)
    return out^


def envelope_signal[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """envelope: words 0, 1 bp_in[0] given and its value, 2, 3 bp_in[1]'s, 4 n_out given, 5 n_out, 6 squared, 7 residual
    (0 None, 1 lowpass, 2 all), 8 axis."""
    var x = mo_array(a, q, 0)
    if x.rank() < 1 or mo_word(q, 8) < -x.rank() or mo_word(q, 8) >= x.rank():
        raise Error("ValueError: Invalid parameter axis=" + String(mo_word(q, 8)) + " for z.shape=" + fn_shape_text(x.dims)
            + "!")
    var axis = mo_axis(mo_word(q, 8), x.rank())
    var n = x.dims[axis]
    if n < 1 or x.count() == 0:
        raise Error("ValueError: z.shape[axis] not > 0 for z.shape=" + fn_shape_text(x.dims) + ", axis=" + String(axis)
            + "!")
    var num = mo_word(q, 5) if mo_word(q, 4) != 0 else n
    if num < 1:
        raise Error("ValueError: n_out=" + String(num) + " is not a positive integer or None!")
    _length_check(max(n, num))
    var lo = mo_word(q, 1) if mo_word(q, 0) != 0 else -(n // 2)
    var hi = mo_word(q, 3) if mo_word(q, 2) != 0 else (n + 1) // 2
    if not (-((n + 1) // 2) <= lo and lo < hi and hi <= (n + 1) // 2):
        raise Error("ValueError: `-n//2 <= bp_in[0] < bp_in[1] <= (n+1)//2` does not hold for n=z.shape[axis]="
            + String(n) + " and bp_in=(" + String(lo) + ", " + String(hi) + ")!")
    var pairs = mo_is_complex(x)
    var residual = mo_word(q, 7)
    var fade = Float64(num) / Float64(n)
    var g = Lines(x.dims, axis)
    var w = SpectralWork[DEVICE]()
    var spectrum = w.upload(x.address, _words(x))
    spectrum = w.fft(spectrum, not pairs, g.dims(n), 1, n, n, False, False)
    # the band moved to begin at zero: the size of a signal does not depend on where its spectrum stands
    var t = Table(num)
    for j in range(min(hi - lo, num)):  # small-loop(one line's table)
        var freq = lo + j
        var place = freq if freq >= 0 else n + freq
        if place >= n:
            place -= n
        var weight = fade
        if not pairs:
            # a real signal's negative frequencies are left out and the band's positive ones doubled, but for the unpaired
            if 2 * place > n:
                weight = 0.0
            elif freq > 0:
                weight = 2.0 * fade
        t.real(j, 0, place, weight)
    var at = _gather(w, spectrum, g, n, num, t^)
    at = w.fft(at, False, g.dims(num), 1, num, num, True, False)
    var shape = x.dims.copy()
    shape[axis] = num
    var total = _count(shape)
    var squared: List[Int64] = [Int64(1 if mo_word(q, 6) != 0 else 0)]
    var size = w.cell[SC_SIZE](at, at, List[UInt64](), squared^, total, 1)
    if residual == 0:
        var out = mo_one(String("envelope"), FN_F32)
        w.download(size, total, out.alloc(0, shape))
        return out^
    var band: List[Int] = [lo, hi, 1 if residual == 1 else 0]
    var rest = _gather(w, spectrum, g, n, num, _resample_table(n, num, not pairs, List[Float64](), band, fade))
    rest = w.fft(rest, False, g.dims(num), 1, num, num, True, False)
    var both: List[Int] = [2]
    for d in range(len(shape)):  # driver-loop: over the array's axes
        both.append(shape[d])
    if pairs:
        # numpy stacks the real envelope with the complex residual as complex values
        var out = mo_one(String("envelope"), FN_C64)
        var dst = out.alloc(0, both)
        size = _made_complex(w, size, total)
        w.download(size, 2 * total, dst)
        w.download(rest, 2 * total, dst + 8 * total)
        return out^
    var out = mo_one(String("envelope"), FN_F32)
    var dst = out.alloc(0, both)
    rest = w.cell[SC_REAL](rest, rest, List[UInt64](), List[Int64](), total, 1)
    w.download(size, total, dst)
    w.download(rest, total, dst + 4 * total)
    return out^


# ---------------------------------------------------------------- the chirp transform


struct _Chirp(Movable):
    """w^(k^2 / 2) and a^-k of a transform along the spiral a w^-k, by their angles in turns and the logarithms of their
    sizes."""
    var m: Int
    var exact: Bool  # w = exp(-2 pi i / m): k^2 / (2 m) turns, reduced as whole numbers
    var turns: Float64  # else the turns of w^(1/2)
    var growth: Float64  # log |w^(1/2)|
    var a_turns: Float64
    var a_growth: Float64

    def __init__(out self, m: Int):
        self.m = m
        self.exact = True
        self.turns = 0.0
        self.growth = 0.0
        self.a_turns = 0.0
        self.a_growth = 0.0

    @staticmethod
    def spun(turns: Float64, growth: Float64) -> C64:
        var t = 2.0 * (turns - floor(turns))
        var size = Float64(1.0) if growth == 0.0 else exp64(growth)
        return C64(m64(size, cospi64(t)), m64(size, sinpi64(t)))

    def half(self, k: Int) -> C64:
        """w^(k^2 / 2)."""
        if self.exact:
            var cs = fft_cos_sin64((k * k) % (2 * self.m), 2 * self.m)
            return C64(cs[0], -cs[1])
        var square = Float64(k * k)
        return Self.spun(m64(self.turns, square), m64(self.growth, square))

    def start(self, k: Int) -> C64:
        """a^-k."""
        return Self.spun(-m64(self.a_turns, Float64(k)), -m64(self.a_growth, Float64(k)))


def _turns_of(z: C64) -> Float64:
    return dv(datan2_words(dw(z.im), dw(z.re))) / (2.0 * PI64)


def _chirp_run[DEVICE: Bool](x: FnArray, axis: Int, p: _Chirp) raises -> FnResult:
    """Bluestein's convolution (SciPy's CZT.__call__): x a^-k w^(k^2/2), convolved with w^(-k^2/2), times w^(k^2/2)."""
    var n = x.dims[axis]
    var m = p.m
    var g = Lines(x.dims, axis)
    var length = _fast_len(n + m - 1)
    _length_check(length)
    # one line's tables, over the host's cores
    var before = Table(n)

    def make_before(k: Int) {mut before, imm p}:
        before.put(k, 0, k, c64_mul(p.start(k), p.half(k)))

    host_parallelize(make_before, n, n * 200)
    var after = Table(m)

    def make_after(k: Int) {mut after, imm p, imm n}:
        after.put(k, 0, n - 1 + k, p.half(k))

    host_parallelize(make_after, m, m * 100)
    var chirp = List[Float32](length=2 * length, fill=Float32(0))

    def make_chirp(i: Int) {mut chirp, imm p, imm n}:
        var v = c64_div(C64(Float64(1), Float64(0)), p.half(abs(i - (n - 1))))
        chirp[2 * i] = Float32(v.re)
        chirp[2 * i + 1] = Float32(v.im)

    host_parallelize(make_chirp, n + m - 1, (n + m) * 100)
    var w = SpectralWork[DEVICE]()
    var at = w.upload(x.address, _words(x))
    if not mo_is_complex(x):
        at = _made_complex(w, at, x.count())
    at = _gather(w, at, g, n, n, before^)
    at = w.fft(at, False, g.dims(n), 1, length, length, False, False)
    var line: List[Int] = [1, length, 1]
    var kernel = w.upload_list(chirp)
    kernel = w.fft(kernel, False, line, 1, length, length, False, False)
    var dims = g.dims(length)
    var words: List[Int64] = [3, Int64(dims[0]), Int64(dims[1]), Int64(dims[2])]
    var s1 = _steps(dims, dims)
    var s2 = _steps(line, dims)
    for d in range(3):  # small-loop(three axes)
        words.append(s1[d])
    for d in range(3):  # small-loop(three axes)
        words.append(s2[d])
    at = w.cell[SC_PRODUCT](at, kernel, List[UInt64](), words^, _count(dims), 2)
    at = w.fft(at, False, dims, 1, length, length, True, False)
    at = _gather(w, at, g, length, m, after^)
    var shape = x.dims.copy()
    shape[axis] = m
    var out = mo_one(String("out"), FN_C64)
    w.download(at, 2 * _count(shape), out.alloc(0, shape))
    return out^


def _chirp_sizes(x: FnArray, axis: Int, q: FnIntPtr) raises -> Int:
    var n = x.dims[axis]
    if n < 1 or x.count() == 0:
        raise Error("ValueError: Invalid number of CZT data points (" + String(n)
            + ") specified. n must be positive and integer type.")
    var m = mo_word(q, 1) if mo_word(q, 0) != 0 else n
    if m < 1:
        raise Error("ValueError: Invalid number of CZT output points (" + String(m)
            + ") specified. m must be positive and integer type.")
    return m


def chirp_z[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """czt: word 0 m given, 1 m, 2 axis; arrays 1 w (None: exp(-2 pi i / m)) and 2 a (None: 1), one number each."""
    var x = mo_array(a, q, 0)
    var axis = _given_axis(x, mo_word(q, 2), String("czt"))
    var p = _Chirp(_chirp_sizes(x, axis, q))
    var wx = mo_array(a, q, 1)
    var ax = mo_array(a, q, 2)
    if (wx.address != 0 and wx.count() != 1) or (ax.address != 0 and ax.count() != 1):
        raise Error("ValueError: mojolearn.signal.czt: w and a must be one number each")
    if wx.address != 0:
        var w = mo_complex(wx, String("w"))[0]
        if c64_abs(w) == 0.0:
            raise Error("ValueError: mojolearn.signal.czt: w must not be zero")
        p.exact = False
        p.turns = 0.5 * _turns_of(w)
        var size = c64_abs(w)
        p.growth = 0.0 if abs(size - 1.0) <= 4.5e-16 else 0.5 * log64(size)
    if ax.address != 0:
        var start = mo_complex(ax, String("a"))[0]
        if c64_abs(start) == 0.0:
            raise Error("ValueError: mojolearn.signal.czt: a must not be zero")
        var size = c64_abs(start)
        p.a_turns = _turns_of(start)
        p.a_growth = 0.0 if abs(size - 1.0) <= 4.5e-16 else log64(size)
    return _chirp_run[DEVICE](x, axis, p)


def zoomed[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """zoom_fft: word 0 m given, 1 m, 2 axis, 3 endpoint; list 0 fn; float 0 fs."""
    var x = mo_array(a, q, 0)
    var axis = _given_axis(x, mo_word(q, 2), String("zoom_fft"))
    var m = _chirp_sizes(x, axis, q)
    var given = mo_list(a, q, 0)
    if len(given) != 1 and len(given) != 2:
        raise Error("ValueError: fn must be a scalar or 2-length sequence")
    var f1 = given[0] if len(given) == 2 else Float64(0)
    var f2 = given[len(given) - 1]
    var fs = f[0]
    if fs == 0.0 or (mo_word(q, 3) != 0 and m == 1):
        raise Error("ZeroDivisionError: division by zero")
    var scale = (f2 - f1) / fs
    if mo_word(q, 3) != 0:
        scale = m64(f2 - f1, Float64(m)) / m64(fs, Float64(m - 1))
    var p = _Chirp(m)
    if scale != 1.0:
        p.exact = False
        p.turns = -scale / Float64(2 * m)
    p.a_turns = f1 / fs
    return _chirp_run[DEVICE](x, axis, p)
