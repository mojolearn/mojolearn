# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SciPy's ShortTimeFFT ON THE CALL'S COLUMN (lane w813, 2026-12-24; scipy.signal 1.18.1, _short_time_fft.py): the
transform of every slice of a signal and the overlap-add that undoes it. One body a unit (`short_unit[UNIT]`), called by
the host's tasks and by the one kernel, so both columns make the same words; between them the transform is the FFT
family's own pass (x_fft: `fft_host_pass`, `fft_device_pass`), as signal.stft's is.

FORWARD   SU_TREND      a slice's mean and slope, one unit a slice and part (only with detr)
          SU_FRAME_*    a sample of a slice, less its trend, times conj(win), at its place after the phase's roll
          the FFT pass  SciPy's fft or rfft of mfft points
          SU_OUT*       the bins in the mode's order, 'onesided2X' scaled: S, |S|^2 or Sx conj(Sy)
INVERSE   SU_SPREAD     a slice's bins back in the FFT's order, 'onesided2X' unscaled
          the FFT pass  SciPy's ifft or irfft
          SU_ADD*       a sample of the signal: the slices over it, ascending, each times dual_win

float32, as the module's stft. ON THE GPU the operands go up once, the launches run in stream order and the answer comes
down once. LIFETIMES: `ShortRun` owns every buffer of the call and `take` waits before they go. CARE: once per call. No
state."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer
from checks.numerics import ftz, identical_div
from core.device_lent import device_answer_end, device_view  # lane w890: a signal and an answer on the device
from core.fn_entry_kit import FN_F32
from core.host_parallel import host_parallelize
from core.hostptr import f32_ptr
from core.neural_context import process_ctx
from core.transfer import transfer_download_f32_into, transfer_upload_list, transfer_upload_ptr
from signal.device.sig_device import _SIG_DEVCTX_SLOT
from signal.dual_window import ShortWindow
from signal.sig_body import SigPtr, sig_at, sig_mul
from x_fft.device.fft_device import fft_device_pass
from x_fft.fft_plan import FFT_MAX_WORDS, FftPass
from x_fft.host.fft_host import fft_host_pass

comptime SU_TREND = 0
comptime SU_FRAME_REAL = 1
comptime SU_FRAME_COMPLEX = 2
comptime SU_OUT = 3
comptime SU_OUT_POWER = 4
comptime SU_OUT_CROSS = 5
comptime SU_SPREAD = 6
comptime SU_ADD_REAL = 7
comptime SU_ADD_COMPLEX = 8

comptime SHORT_ZEROS = 0
comptime SHORT_EDGE = 1
comptime SHORT_EVEN = 2
comptime SHORT_ODD = 3

comptime SHORT_TWOSIDED = 0
comptime SHORT_CENTERED = 1
comptime SHORT_ONESIDED = 2
comptime SHORT_ONESIDED_2X = 3

# a transform's numbers, forward ("n" .. "keep") and inverse
comptime _N = 0  # the signal's samples along the axis
comptime _INNER = 1  # the elements behind the axis
comptime _M = 2  # the window's samples
comptime _MFFT = 3
comptime _HOP = 4
comptime _START = 5  # the first slice's first sample
comptime _SLICES = 6
comptime _ROLL = 7  # (phase_shift + m_num_mid) mod m_num; 0 without a phase shift
comptime _LOW = 8  # the samples the padding is made of: [low, high)
comptime _HIGH = 9
comptime _PAD = 10
comptime _DETREND = 11  # 0 none, 1 constant, 2 linear
comptime _PARTS = 12  # words of a sample: 1 real, 2 complex
comptime _KEEP = 13  # the bins of a slice
comptime _MODE = 14
comptime _MID = 15  # m_num_mid
comptime _OUTER_MID = 16  # inverse: the elements between S's two axes
comptime _F_FIRST = 17  # inverse: the frequencies' axis is the first of the two
comptime _GIVEN = 18  # inverse: the slices of S
comptime _SKIP = 19  # inverse: the first slice read
comptime _Q0 = 20  # inverse: its index, and the one after the last
comptime _Q1 = 21
comptime _K0 = 22  # inverse: the first sample made
comptime _N_OUT = 23
comptime _INNER_OUT = 24
comptime SHORT_WORDS = 25

comptime ShortTable = MutPointer[Int64, MutAnyOrigin]
comptime _TPB = 256
comptime _POOL = "MojolearnXShortFftDownloadV1"


# ---------------------------------------------------------------- the units


@always_inline
def _at(g: ShortTable, k: Int) -> Int:
    return Int(g[unsafe_offset=k])


@always_inline
def _raw(g: ShortTable, x: SigPtr, line: Int, t: Int, part: Int) -> Float32:
    return ftz(x[unsafe_offset=sig_at(line, _at(g, _LOW) + t, _at(g, _N), _at(g, _INNER)) * _at(g, _PARTS) + part])


@always_inline
def _sample(g: ShortTable, x: SigPtr, line: Int, k: Int, part: Int) -> Float32:
    """Sample k of the padded signal: numpy.pad's of the samples [low, high) that the slices touch."""
    var t = k - _at(g, _LOW)
    var count = _at(g, _HIGH) - _at(g, _LOW)
    if t >= 0 and t < count:
        return _raw(g, x, line, t, part)
    var pad = _at(g, _PAD)
    if pad == SHORT_ZEROS:
        return Float32(0)
    if pad == SHORT_EDGE or count == 1:
        return _raw(g, x, line, 0 if t < 0 else count - 1, part)
    # reflected about both ends: of period 2 (count - 1); 'odd' climbs by last - first with every (count - 1)
    var turn = count - 1
    var k_turn = t // turn
    var r = t - k_turn * turn
    var back = k_turn % 2 != 0
    var v = _raw(g, x, line, turn - r if back else r, part)
    if pad == SHORT_EVEN:
        return v
    var first = _raw(g, x, line, 0, part)
    var last = _raw(g, x, line, turn, part)
    var climb = ftz(last - first)
    if back:
        return ftz(ftz(ftz(last + last) - v) + sig_mul(Float32(k_turn - 1), climb))
    return ftz(v + sig_mul(Float32(k_turn), climb))


@always_inline
def _trend(e: Int, g: ShortTable, x: SigPtr, dst: SigPtr):
    """Slice and part e: the mean and the slope of its samples (`detrend`'s least squares line)."""
    var parts = _at(g, _PARTS)
    var u = e // parts
    var part = e - u * parts
    var line = u // _at(g, _SLICES)
    var from_ = _at(g, _START) + (u - line * _at(g, _SLICES)) * _at(g, _HOP)
    var m = _at(g, _M)
    var sum = Float32(0)
    for i in range(m):  # a slice's samples, ascending
        sum = ftz(sum + _sample(g, x, line, from_ + i, part))
    var mean = ftz(identical_div(sum, Float32(m)))
    var slope = Float32(0)
    if _at(g, _DETREND) == 2 and m > 1:
        var centre = sig_mul(Float32(m - 1), Float32(0.5))
        var moment = Float32(0)
        var spread = Float32(0)
        for i in range(m):  # a slice's samples, ascending
            var d = ftz(Float32(i) - centre)
            moment = ftz(moment + sig_mul(d, ftz(_sample(g, x, line, from_ + i, part) - mean)))
            spread = ftz(spread + sig_mul(d, d))
        slope = ftz(identical_div(moment, spread))
    dst[unsafe_offset=2 * e] = mean
    dst[unsafe_offset=2 * e + 1] = slope


@always_inline
def _frame[COMPLEX: Bool](e: Int, g: ShortTable, x: SigPtr, win: SigPtr, trend: SigPtr, dst: SigPtr):
    """Point e of the slices' padded, rolled samples: the FFT's input."""
    var mfft = _at(g, _MFFT)
    var u = e // mfft
    var i = e - u * mfft + _at(g, _ROLL)
    if i >= mfft:
        i -= mfft
    if i >= _at(g, _M):
        comptime if COMPLEX:
            dst[unsafe_offset=2 * e] = Float32(0)
            dst[unsafe_offset=2 * e + 1] = Float32(0)
        else:
            dst[unsafe_offset=e] = Float32(0)
        return
    var line = u // _at(g, _SLICES)
    var k = _at(g, _START) + (u - line * _at(g, _SLICES)) * _at(g, _HOP) + i
    var parts = _at(g, _PARTS)
    var d = Float32(0)
    var detrend = _at(g, _DETREND) != 0
    if detrend:
        d = ftz(Float32(i) - sig_mul(Float32(_at(g, _M) - 1), Float32(0.5)))
    var re = _sample(g, x, line, k, 0)
    if detrend:
        re = ftz(re - ftz(trend[unsafe_offset=2 * u * parts] + sig_mul(trend[unsafe_offset=2 * u * parts + 1], d)))
    var wr = win[unsafe_offset=2 * i]
    comptime if COMPLEX:
        var im = Float32(0)
        if parts == 2:
            im = _sample(g, x, line, k, 1)
            if detrend:
                im = ftz(im - ftz(trend[unsafe_offset=4 * u + 2] + sig_mul(trend[unsafe_offset=4 * u + 3], d)))
        var wi = win[unsafe_offset=2 * i + 1]
        dst[unsafe_offset=2 * e] = ftz(sig_mul(re, wr) + sig_mul(im, wi))
        dst[unsafe_offset=2 * e + 1] = ftz(sig_mul(im, wr) - sig_mul(re, wi))
    else:
        dst[unsafe_offset=e] = sig_mul(re, wr)


@always_inline
def _doubled(g: ShortTable, k: Int) -> Bool:
    """Whether bin k of a one-sided spectrum stands for two."""
    return _at(g, _MODE) == SHORT_ONESIDED_2X and k > 0 and not (_at(g, _MFFT) % 2 == 0 and k == _at(g, _KEEP) - 1)


@always_inline
def _out[FORM: Int](e: Int, g: ShortTable, spec: SigPtr, other: SigPtr, dst: SigPtr, factor: Float32):
    """Element e of S: the lead axes, the bins in the axis's place, the slices last."""
    var slices = _at(g, _SLICES)
    var keep = _at(g, _KEEP)
    var inner = _at(g, _INNER)
    var rest = e // slices
    var i = rest % inner
    var up = rest // inner
    var o = up // keep
    var k = up - o * keep
    var bin = k
    if _at(g, _MODE) == SHORT_CENTERED:  # fftshift
        bin = k + (keep + 1) // 2
        if bin >= keep:
            bin -= keep
    var at = 2 * (((o * inner + i) * slices + e - rest * slices) * keep + bin)
    var fac = factor if _doubled(g, k) else Float32(1)
    var re = sig_mul(ftz(spec[unsafe_offset=at]), fac)
    var im = sig_mul(ftz(spec[unsafe_offset=at + 1]), fac)
    comptime if FORM == SU_OUT_POWER:
        dst[unsafe_offset=e] = ftz(sig_mul(re, re) + sig_mul(im, im))
    elif FORM == SU_OUT_CROSS:
        var yr = sig_mul(ftz(other[unsafe_offset=at]), fac)
        var yi = sig_mul(ftz(other[unsafe_offset=at + 1]), fac)
        dst[unsafe_offset=2 * e] = ftz(sig_mul(re, yr) + sig_mul(im, yi))
        dst[unsafe_offset=2 * e + 1] = ftz(sig_mul(im, yr) - sig_mul(re, yi))
    else:
        dst[unsafe_offset=2 * e] = re
        dst[unsafe_offset=2 * e + 1] = im


@always_inline
def _spread(e: Int, g: ShortTable, s: SigPtr, dst: SigPtr, factor: Float32):
    """Bin e of the slices of an inverse: S's, in the FFT's order."""
    var keep = _at(g, _KEEP)
    var u = e // keep
    var bin = e - u * keep
    var k = bin
    if _at(g, _MODE) == SHORT_CENTERED:  # ifftshift
        k = bin + keep // 2
        if k >= keep:
            k -= keep
    var slices = _at(g, _SLICES)
    var line = u // slices
    var q = u - line * slices + _at(g, _SKIP)
    var inner = _at(g, _INNER)
    var i = line % inner
    var r = line // inner
    var mid = _at(g, _OUTER_MID)
    var o = r // mid
    var f_first = _at(g, _F_FIRST) != 0
    var first = k if f_first else q
    var second = q if f_first else k
    var firsts = keep if f_first else _at(g, _GIVEN)
    var seconds = _at(g, _GIVEN) if f_first else keep
    var at = 2 * ((((o * firsts + first) * mid + r - o * mid) * seconds + second) * inner + i)
    var fac = factor if _doubled(g, k) else Float32(1)
    dst[unsafe_offset=2 * e] = sig_mul(ftz(s[unsafe_offset=at]), fac)
    dst[unsafe_offset=2 * e + 1] = sig_mul(ftz(s[unsafe_offset=at + 1]), fac)


@always_inline
def _add[COMPLEX: Bool](e: Int, g: ShortTable, xs: SigPtr, dual: SigPtr, dst: SigPtr):
    """Sample e of the signal: the slices over it, each times the dual window's value there."""
    var inner = _at(g, _INNER_OUT)
    var n_out = _at(g, _N_OUT)
    var i = e % inner
    var r = e // inner
    var o = r // n_out
    var line = o * inner + i
    var place = r - o * n_out + _at(g, _K0) + _at(g, _MID)  # (of the slice of index 0, in its samples)
    var hop = _at(g, _HOP)
    var m = _at(g, _M)
    var mfft = _at(g, _MFFT)
    var roll = _at(g, _ROLL)
    var q0 = _at(g, _Q0)
    var first = max(q0, -((m - 1 - place) // hop))
    var last = min(_at(g, _Q1) - 1, place // hop)
    var re = Float32(0)
    var im = Float32(0)
    for q in range(first, last + 1):  # the slices over the sample, ascending
        var w = place - q * hop
        var j = w - roll
        if j < 0:
            j += mfft
        var at = (line * _at(g, _SLICES) + q - q0) * mfft + j
        var dr = dual[unsafe_offset=2 * w]
        comptime if COMPLEX:
            var di = dual[unsafe_offset=2 * w + 1]
            var xr = ftz(xs[unsafe_offset=2 * at])
            var xi = ftz(xs[unsafe_offset=2 * at + 1])
            re = ftz(re + ftz(sig_mul(xr, dr) - sig_mul(xi, di)))
            im = ftz(im + ftz(sig_mul(xr, di) + sig_mul(xi, dr)))
        else:
            re = ftz(re + sig_mul(ftz(xs[unsafe_offset=at]), dr))
    comptime if COMPLEX:
        dst[unsafe_offset=2 * e] = re
        dst[unsafe_offset=2 * e + 1] = im
    else:
        dst[unsafe_offset=e] = re


@always_inline
def short_unit[UNIT: Int](e: Int, g: ShortTable, a: SigPtr, b: SigPtr, c: SigPtr, dst: SigPtr, factor: Float32):
    """Unit e of the step UNIT (module note)."""
    comptime if UNIT == SU_TREND:
        _trend(e, g, a, dst)
    elif UNIT == SU_FRAME_REAL:
        _frame[False](e, g, a, b, c, dst)
    elif UNIT == SU_FRAME_COMPLEX:
        _frame[True](e, g, a, b, c, dst)
    elif UNIT == SU_SPREAD:
        _spread(e, g, a, dst, factor)
    elif UNIT == SU_ADD_REAL:
        _add[False](e, g, a, b, dst)
    elif UNIT == SU_ADD_COMPLEX:
        _add[True](e, g, a, b, dst)
    else:
        _out[UNIT](e, g, a, b, dst, factor)


def short_kernel[UNIT: Int](units: Int64, g: ShortTable, a: SigPtr, b: SigPtr, c: SigPtr, dst: SigPtr, factor: Float32):
    """Unit e on thread e."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e < Int(units):
        short_unit[UNIT](e, g, a, b, c, dst, factor)


# ---------------------------------------------------------------- the run


# the three places where a buffer that `ShortRun` owns, or the call lends, becomes the untracked pointer of the units
@always_inline
def _on_device[dt: DType, //](buffer: DeviceBuffer[dt]) -> MutPointer[Scalar[dt], MutAnyOrigin]:
    return buffer.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def _on_host[dt: DType, //](values: List[Scalar[dt]]) -> MutPointer[Scalar[dt], MutAnyOrigin]:
    return values.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def _lent(address: Int) raises -> SigPtr:
    return f32_ptr(address).unsafe_origin_cast[MutAnyOrigin]()


struct ShortRun[DEVICE: Bool](Movable):
    """The buffers of one call, on the device or on the host, and its steps over them."""

    var floats: List[DeviceBuffer[DType.float32]]
    var tables: List[DeviceBuffer[DType.int64]]
    var host_floats: List[List[Float32]]
    var host_tables: List[List[Int64]]
    #: lane w890: the answer's address is device memory
    var stays: Bool

    def __init__(out self, stays: Bool = False):
        self.stays = stays
        self.floats = List[DeviceBuffer[DType.float32]]()
        self.tables = List[DeviceBuffer[DType.int64]]()
        self.host_floats = List[List[Float32]]()
        self.host_tables = List[List[Int64]]()

    def words(mut self, count: Int) raises -> SigPtr:
        """A buffer of `count` words that a step writes."""
        if count > FFT_MAX_WORDS:
            raise Error("MemoryError: mojolearn.signal.ShortTimeFFT: the slices hold " + String(count)
                        + " float32 values; at most " + String(FFT_MAX_WORDS) + " are supported")
        comptime if Self.DEVICE:
            var ctx = process_ctx[_SIG_DEVCTX_SLOT]()
            self.floats.append(ctx.enqueue_create_buffer[DType.float32](max(count, 1)))
            return _on_device(self.floats[len(self.floats) - 1])
        else:
            self.host_floats.append(List[Float32](length=max(count, 1), fill=Float32(0)))
            return _on_host(self.host_floats[len(self.host_floats) - 1])

    def given(mut self, address: Int, count: Int, there: Bool) raises -> SigPtr:
        """The caller's `count` words, on the column; `there`: they lie on the device, and are read as they are."""
        comptime if Self.DEVICE:
            var ctx = process_ctx[_SIG_DEVCTX_SLOT]()
            if there:
                self.floats.append(device_view[DType.float32](ctx, address, count))
            else:
                self.floats.append(transfer_upload_ptr[DType.float32](ctx, f32_ptr(address), count, count))
            return _on_device(self.floats[len(self.floats) - 1])
        else:
            return _lent(address)

    def numbers(mut self, var values: List[Float32]) raises -> SigPtr:
        """A window's words."""
        comptime if Self.DEVICE:
            var ctx = process_ctx[_SIG_DEVCTX_SLOT]()
            self.floats.append(transfer_upload_list[DType.float32](ctx, values, len(values), len(values)))
            return _on_device(self.floats[len(self.floats) - 1])
        else:
            self.host_floats.append(values^)
            return _on_host(self.host_floats[len(self.host_floats) - 1])

    def window[THERE: Bool](mut self, mut win: ShortWindow[THERE]) raises -> SigPtr:
        """A window's float32 pairs, rounded where it lies (lane w1281)."""
        comptime if THERE:
            var at = self.words(2 * len(win))
            win.floats(Int(at))
            return at
        else:
            return self.numbers(win.floats())

    def table(mut self, var values: List[Int64]) raises -> ShortTable:
        """A transform's numbers (_N .. _INNER_OUT)."""
        comptime if Self.DEVICE:
            var ctx = process_ctx[_SIG_DEVCTX_SLOT]()
            self.tables.append(transfer_upload_list[DType.int64](ctx, values, len(values), len(values)))
            return _on_device(self.tables[len(self.tables) - 1])
        else:
            self.host_tables.append(values^)
            return _on_host(self.host_tables[len(self.host_tables) - 1])

    def each[UNIT: Int](self, units: Int, work: Int, g: ShortTable, a: SigPtr, b: SigPtr, c: SigPtr, dst: SigPtr,
                        factor: Float32) raises:
        """The step UNIT, one thread a unit or the units split over the host's cores."""
        comptime if Self.DEVICE:
            var ctx = process_ctx[_SIG_DEVCTX_SLOT]()
            ctx.enqueue_function[short_kernel[UNIT]](
                Int64(units), g, a, b, c, dst, factor, grid_dim=max((units + _TPB - 1) // _TPB, 1), block_dim=_TPB,
            )
        else:

            def task(e: Int) {imm g, imm a, imm b, imm c, imm dst, imm factor}:
                short_unit[UNIT](e, g, a, b, c, dst, factor)

            host_parallelize(task, units, work)

    def transform(mut self, src: SigPtr, real_in: Bool, rows: Int, length: Int, step: FftPass, real_out: Bool,
                  dst: SigPtr) raises:
        """The FFT family's pass over `rows` lines of `length` elements."""
        var dims: List[Int] = [rows, length]
        comptime if Self.DEVICE:
            var ctx = process_ctx[_SIG_DEVCTX_SLOT]()
            fft_device_pass(ctx, src, real_in, dims, step, False, False, real_out, dst, self.floats)
        else:
            fft_host_pass(src, real_in, dims, step, False, False, real_out, dst)

    def answer(mut self, address: Int, count: Int) raises -> SigPtr:
        """Where the last step writes: the call's output itself on the host, or where it stays on the device."""
        comptime if Self.DEVICE:
            if self.stays:
                self.floats.append(device_view[DType.float32](process_ctx[_SIG_DEVCTX_SLOT](), address, count))
                return _on_device(self.floats[len(self.floats) - 1])
            return self.words(count)
        else:
            return _lent(address)

    def take(mut self, address: Int, count: Int) raises:
        """The answer into the call's output; every launch is over when this returns. Its buffer is the last one made."""
        comptime if Self.DEVICE:
            var ctx = process_ctx[_SIG_DEVCTX_SLOT]()
            if self.stays:
                device_answer_end(ctx, address, count, FN_F32)
                return
            transfer_download_f32_into[_POOL](ctx, self.floats[len(self.floats) - 1], count, f32_ptr(address))


def short_spectra[DEVICE: Bool](mut run: ShortRun[DEVICE], words: List[Int64], address: Int, lines: Int, win: SigPtr,
                                complex_window: Bool, g: ShortTable, there: Bool) raises -> SigPtr:
    """The transforms of every slice of `lines` lines, slice by slice, mfft's kept bins in the FFT's order; `there`: the
    lines lie on the device."""
    var parts = Int(words[_PARTS])
    var rows = lines * Int(words[_SLICES])
    var mfft = Int(words[_MFFT])
    var keep = Int(words[_KEEP])
    var m = Int(words[_M])
    var x = run.given(address, lines * Int(words[_N]) * parts, there)
    var trend = win  # (not read without detr)
    if words[_DETREND] != 0:
        trend = run.words(2 * rows * parts)
        run.each[SU_TREND](rows * parts, 4 * rows * parts * m, g, x, win, win, trend, Float32(1))
    var pair = parts == 2 or complex_window
    var frames = run.words(rows * mfft * (2 if pair else 1))
    if pair:
        run.each[SU_FRAME_COMPLEX](rows * mfft, 8 * rows * mfft, g, x, win, trend, frames, Float32(1))
    else:
        run.each[SU_FRAME_REAL](rows * mfft, 4 * rows * mfft, g, x, win, trend, frames, Float32(1))
    var spec = run.words(2 * rows * keep)
    run.transform(frames, not pair, rows, mfft, FftPass(1, mfft, keep, False, False, Float32(1), False), False, spec)
    return spec


def short_signal[DEVICE: Bool, THERE: Bool](words: List[Int64], address: Int, lines: Int, mut dual: ShortWindow[THERE],
                                            factor: Float32, y: Int, there: Bool, stays: Bool) raises:
    """The inverse: S at `address`, the signal's samples into `y`; `there`, `stays`: S lies, the samples are left, on the
    device."""
    var run = ShortRun[DEVICE](stays)
    var rows = lines * Int(words[_SLICES])
    var mfft = Int(words[_MFFT])
    var keep = Int(words[_KEEP])
    var total = lines * Int(words[_N_OUT])
    var one_sided = words[_MODE] >= SHORT_ONESIDED
    var g = run.table(words.copy())
    var s = run.given(address, 2 * lines * keep * Int(words[_GIVEN]), there)
    var w = run.window(dual)
    var bins = run.words(2 * rows * keep)
    run.each[SU_SPREAD](rows * keep, 4 * rows * keep, g, s, w, w, bins, factor)
    var xs = run.words(rows * mfft * (1 if one_sided else 2))
    run.transform(bins, False, rows, keep,
                  FftPass(1, mfft, mfft, True, one_sided, Float32(1.0 / Float64(mfft)), True), one_sided, xs)
    var over = 4 * total * (Int(words[_M]) // Int(words[_HOP]) + 1)
    var dst = run.answer(y, total * (1 if one_sided else 2))
    if one_sided:
        run.each[SU_ADD_REAL](total, over, g, xs, w, w, dst, Float32(1))
    else:
        run.each[SU_ADD_COMPLEX](total, 2 * over, g, xs, w, w, dst, Float32(1))
    run.take(y, total * (1 if one_sided else 2))
    _ = run^  # (its buffers are read by the launches: named past the wait)
