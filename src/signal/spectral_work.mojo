# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""STEPS AROUND THE FFT PASS ON A COLUMN (lane w752b, 2026-12-23), for scipy.signal's functions that work on a spectrum:
fftconvolve, oaconvolve, hilbert, hilbert2, envelope, resample, czt and zoom_fft (signal/spectral_fn.mojo writes each
once, as a sequence of steps, for both columns). `SpectralWork[DEVICE]` holds the arrays of one call, on the device or
on the host; a step makes a new one:

  upload    the caller's float32 words
  fft       the FFT family's own pass (x_fft `fft_host_pass`, `fft_device_pass`) along one axis
  cell      one launch of one thread an element, or a split over the host's cores, of `spectral_cell[OP]`
  chirp     the float64 weights of a chirp transform (`chirp_weight`), made the same way and read by a cell
  download  a run of words into a RESULT's field

THE CELLS (float32 arrays, complex ones as pairs; each value is made in float64 words and rounded once):
  SC_ANALYTIC a line's positive frequencies twice, its negative ones zero (hilbert, hilbert2)
  SC_BAND     a band of a line's frequencies, moved to begin at zero (envelope)
  SC_RESAMPLED  a line's frequencies for another length: the ones both hold, the unpaired one of an even length split or
              joined; without a band, or times a window (resample, envelope's residual)
  SC_CHIRPED  a run of a line, each element times its own complex weight; SC_CHIRP the chirp a transform is convolved with
  SC_PRODUCT  the product of two complex arrays, an axis of one element repeated; SC_PRODUCT_REAL of two real ones
  SC_FOLD     a line from its blocks: the overlap of a block's end with the next one's start added (one block: a crop,
              zeros past its end)
  SC_SIZE     |z|, or its square; SC_REAL the real part; SC_COMPLEX a real value as a complex one

On the device every step is queued on the one in-order queue and only the downloads wait; the arrays live until the work
goes (`hold`). The bits are the host's: the same cells, the same pass. No state outside the call.

A CALL LENT AN ARRAY ON THE DEVICE (lane w890): `upload` takes the lent words as they lie, `field` makes the RESULT's field
there and `download` copies the last step's words into it, device to device. One Bool test at each for any other call."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer
from core.d64_math import dcospi, dsinpi
from core.d64_words import (
    D64, D64_HALF, D64_ONE, D64_TWO, D64_ZERO, dadd, dcanon, deq, dexp, dfloor, dfrom_f32, dfrom_int, dmul, dneg, dsub,
    dto_f32,
)
from core.device_lent import LentAnswers, device_view, device_words_copy
from core.fn_entry_kit import FnResult
from core.host_parallel import host_parallelize
from core.hostptr import f32_ptr
from core.neural_context import process_ctx
from core.transfer import transfer_download_f32_into, transfer_upload_list, transfer_upload_ptr
from signal.design import words_dw
from signal.design_words import CW, DW, cw_abs, cw_abs2, cw_add, cw_div, cw_get, cw_mul, cw_scale, dcos_sin
from signal.samples_cells import SIntPtr
from x_fft.device.fft_device import FFT_TPB, _FFT_DEVCTX_SLOT, _FFT_POOL, _grid, fft_device_pass
from x_fft.fft_body import FftPtr
from x_fft.fft_plan import FFT_HOST_CHUNK, FFT_MAX_WORDS, FftPass, fft_chunks
from x_fft.host.fft_host import fft_host_pass

comptime SC_ANALYTIC = 0
comptime SC_PRODUCT = 1
comptime SC_PRODUCT_REAL = 2
comptime SC_FOLD = 3
comptime SC_SIZE = 4
comptime SC_REAL = 5
comptime SC_COMPLEX = 6
comptime SC_BAND = 7
comptime SC_RESAMPLED = 8
comptime SC_CHIRPED = 9
comptime SC_CHIRP = 10


@always_inline
def _pair(p: FftPtr, i: Int) -> CW:
    return CW(dfrom_f32(p.unsafe_load(2 * i)), dfrom_f32(p.unsafe_load(2 * i + 1)))


@always_inline
def _window_at(c: DW, k: Int, n: Int) -> D64:
    """A window's value at place k of the transform (0: the constant), the window being about its middle; c: the fade, then
    the window."""
    return c.unsafe_load(1 + (k + (n + 1) // 2) % n)


@always_inline
def _resampled(k: Int, a: FftPtr, line: Int, inner: Int, n: Int, num: Int, c: DW, q: SIntPtr) -> CW:
    """Element k of the spectrum of num values from that of n. q[3] 1: a real signal, of whose answer the real part is
    read, so the positive frequencies alone are kept, twice; q[4] 1: without the frequencies q[5] .. q[6] - 1, or (q[7]
    1) with those below q[5] alone (envelope's residual); q[8] 1: times a window. c: the fade, then the window."""
    var real = q.unsafe_load(3) != 0
    var m = min(n, num)
    var even = m % 2 == 0
    var f = k if k <= m // 2 else k - num
    if not real and num > n and even and 2 * f == -m:
        f = -f  # the longer length holds the unpaired frequency as a pair of halves
    if abs(f) > m // 2 or (f < 0 and (real or -f > (m - 1) // 2)):
        return CW(D64_ZERO, D64_ZERO)
    var unpaired = even and 2 * f == m
    var fade = c.unsafe_load(0)
    var weight = fade
    if unpaired:
        if num > n and not real:
            weight = dmul(D64_HALF, fade)
        elif num < n and real:
            weight = dmul(D64_TWO, fade)  # the inverse to real values reads it once
    elif real and f > 0:
        weight = dmul(D64_TWO, fade)
    var src = f if f >= 0 else n + f
    var windowed = q.unsafe_load(8) != 0
    if windowed:
        var w = _window_at(c, src, n)
        if real and f > 0:
            # a real signal's window folded over the two signs
            w = dmul(D64_HALF, dadd(w, _window_at(c, n - src, n)))
        weight = dmul(weight, w)
    var v = CW(D64_ZERO, D64_ZERO)
    if _outside(f if 2 * f < n else f - n, q):
        v = cw_scale(_pair(a, line + src * inner), weight)
    if unpaired and not real and num < n and _outside(-f, q):
        # the pair of the shorter length's unpaired frequency joins it
        var other = dmul(fade, _window_at(c, n - src, n)) if windowed else fade
        v = cw_add(v, cw_scale(_pair(a, line + (n - src) * inner), other))
    return v


@always_inline
def _outside(f: Int, q: SIntPtr) -> Bool:
    """Whether the frequency f (-n / 2 <= f < n / 2) is kept (`_resampled`'s q[4] .. q[7])."""
    if q.unsafe_load(4) == 0:
        return True
    var low = Int(q.unsafe_load(5))
    return f < low or (q.unsafe_load(7) == 0 and f >= Int(q.unsafe_load(6)))


@always_inline
def _spun(turns: D64, growth: D64) -> CW:
    """exp(growth + 2 pi i turns), the angle's whole turns taken off first."""
    var t = dmul(D64_TWO, dsub(turns, dfloor(turns)))
    var v = CW(dcospi(t), dsinpi(t))
    return v if deq(growth, D64_ZERO) else cw_scale(v, dexp(growth))


@always_inline
def chirp_half(k: Int, c: DW, q: SIntPtr) -> CW:
    """w^(k^2 / 2). q[0] m; q[1] 1: w = exp(-2 pi i / m), its angle k^2 / (2 m) turns reduced as whole numbers; else c[0]
    the turns of w^(1/2) and c[1] log |w^(1/2)|."""
    if q.unsafe_load(1) != 0:
        var whole = 2 * Int(q.unsafe_load(0))
        var cs = dcos_sin((k * k) % whole, whole)
        return CW(cs.re, dneg(cs.im))
    var square = dmul(dfrom_int(k), dfrom_int(k))
    return _spun(dmul(c.unsafe_load(0), square), dmul(c.unsafe_load(1), square))


@always_inline
def chirp_weight[STARTED: Bool](k: Int, c: DW, q: SIntPtr, dst: DW):
    """Weight k of a chirp transform's table: w^(k^2 / 2), STARTED: times a^-k (c[2] the turns of a, c[3] log |a|)."""
    var v = chirp_half(k, c, q)
    comptime if STARTED:
        var at = dneg(dfrom_int(k))
        v = cw_mul(_spun(dmul(c.unsafe_load(2), at), dmul(c.unsafe_load(3), at)), v)
    dst.unsafe_store(2 * k, v.re)
    dst.unsafe_store(2 * k + 1, v.im)


@always_inline
def spectral_cell[OP: Int](e: Int, a: FftPtr, b: FftPtr, c: DW, q: SIntPtr, dst: FftPtr):
    """Element e of a step's array (module note)."""
    comptime if OP == SC_ANALYTIC or OP == SC_BAND or OP == SC_RESAMPLED or OP == SC_CHIRPED:
        # q: the values interleaved, the source line's length, the line's, then the operation's own words
        var inner = Int(q.unsafe_load(0))
        var src_len = Int(q.unsafe_load(1))
        var length = Int(q.unsafe_load(2))
        var r = e // inner
        var o = r // length
        var k = r - o * length
        var line = o * src_len * inner + (e - r * inner)  # the source line's first value
        var v = CW(D64_ZERO, D64_ZERO)
        comptime if OP == SC_ANALYTIC:
            # q[3] 1: the unpaired frequency of an even length is left out
            if 2 * k < length:
                v = _pair(a, line + k * inner)
                if k > 0:
                    v = cw_add(v, v)
            elif 2 * k == length and q.unsafe_load(3) == 0:
                v = _pair(a, line + k * inner)
        elif OP == SC_BAND:
            # q[3] .. q[5] the band's first frequency and the one past its last, and 1 for a complex signal; c[0] the fade
            var f = Int(q.unsafe_load(3)) + k
            if f < Int(q.unsafe_load(4)):
                # a real signal's negative frequencies are left out and the band's positive ones doubled, but for the
                # unpaired
                var place = f if f >= 0 else src_len + f
                place = place - src_len if place >= src_len else place
                if q.unsafe_load(5) != 0 or 2 * place <= src_len:
                    v = cw_scale(_pair(a, line + place * inner), c.unsafe_load(0))
                    if q.unsafe_load(5) == 0 and f > 0:
                        v = cw_add(v, v)
        elif OP == SC_RESAMPLED:
            v = _resampled(k, a, line, inner, src_len, length, c, q)
        else:
            # q[3] the source's place of element 0; c: a complex weight an element
            v = cw_mul(_pair(a, line + (k + Int(q.unsafe_load(3))) * inner), cw_get(c, k))
        dst.unsafe_store(2 * e, dto_f32(dcanon(v.re)))
        dst.unsafe_store(2 * e + 1, dto_f32(dcanon(v.im)))
    elif OP == SC_CHIRP:
        # c, q: `chirp_half`'s; q[2]: n. 1 / w^(k^2 / 2) at k = |e - (n - 1)|, zero past the chirp's n + m - 1 points
        var n = Int(q.unsafe_load(2))
        var v = CW(D64_ZERO, D64_ZERO)
        if e < n + Int(q.unsafe_load(0)) - 1:
            v = cw_div(CW(D64_ONE, D64_ZERO), chirp_half(abs(e - (n - 1)), c, q))
        dst.unsafe_store(2 * e, dto_f32(dcanon(v.re)))
        dst.unsafe_store(2 * e + 1, dto_f32(dcanon(v.im)))
    elif OP == SC_PRODUCT or OP == SC_PRODUCT_REAL:
        # q: the axes, their lengths, then each operand's steps along them (0: repeated)
        var axes = Int(q.unsafe_load(0))
        var rest = e
        var i = 0
        var j = 0
        for d in range(axes - 1, -1, -1):  # the axes, last first
            var n = Int(q.unsafe_load(1 + d))
            var at = rest % n
            rest = rest // n
            i += at * Int(q.unsafe_load(1 + axes + d))
            j += at * Int(q.unsafe_load(1 + 2 * axes + d))
        comptime if OP == SC_PRODUCT:
            var v = cw_mul(_pair(a, i), _pair(b, j))
            dst.unsafe_store(2 * e, dto_f32(dcanon(v.re)))
            dst.unsafe_store(2 * e + 1, dto_f32(dcanon(v.im)))
        else:
            dst.unsafe_store(e, dto_f32(dcanon(dmul(dfrom_f32(a.unsafe_load(i)), dfrom_f32(b.unsafe_load(j))))))
    elif OP == SC_FOLD:
        # q: the values interleaved, the blocks' step, their length, how many, the first place kept, the line's length
        var inner = Int(q.unsafe_load(0))
        var step = Int(q.unsafe_load(1))
        var block = Int(q.unsafe_load(2))
        var blocks = Int(q.unsafe_load(3))
        var length = Int(q.unsafe_load(5))
        var r = e // inner
        var o = r // length
        var k = r - o * length + Int(q.unsafe_load(4))
        var i = e - r * inner
        var s = k // step
        var at = k - s * step
        var v = D64_ZERO
        if s < blocks and at < block:
            v = dfrom_f32(a.unsafe_load(((o * blocks + s) * block + at) * inner + i))
        if s >= 1 and s - 1 < blocks and at + step < block:
            v = dadd(v, dfrom_f32(a.unsafe_load(((o * blocks + s - 1) * block + at + step) * inner + i)))
        dst.unsafe_store(e, dto_f32(dcanon(v)))
    elif OP == SC_SIZE:
        # q[0] 1: the square
        var z = _pair(a, e)
        dst.unsafe_store(e, dto_f32(dcanon(cw_abs2(z) if q.unsafe_load(0) != 0 else cw_abs(z))))
    elif OP == SC_COMPLEX:
        dst.unsafe_store(2 * e, a.unsafe_load(e))
        dst.unsafe_store(2 * e + 1, Float32(0))
    else:
        comptime assert OP == SC_REAL, "signal/spectral_work.mojo: unknown step"
        dst.unsafe_store(e, a.unsafe_load(2 * e))


def spectral_kernel[OP: Int](a: FftPtr, b: FftPtr, c: DW, q: SIntPtr, dst: FftPtr, total: Int64):
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e < Int(total):
        spectral_cell[OP](e, a, b, c, q, dst)


def chirp_kernel[STARTED: Bool](c: DW, q: SIntPtr, dst: DW, total: Int64):
    var k = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if k < Int(total):
        chirp_weight[STARTED](k, c, q, dst)


@always_inline
def _device_at(buf: DeviceBuffer[DType.float32]) -> FftPtr:
    return buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


struct SpectralWork[DEVICE: Bool](Movable):
    """The arrays of one call, named by the number each step answers (module note)."""
    var made: List[DeviceBuffer[DType.float32]]
    var held: List[List[Float32]]
    #: the work buffers of the passes and the tables of the cells, read by queued launches
    var hold: List[DeviceBuffer[DType.float32]]
    var tables: List[DeviceBuffer[DType.uint64]]
    var counts: List[DeviceBuffer[DType.int64]]
    #: the weights `chirp` made, on the device or on the host
    var chirps: List[DeviceBuffer[DType.uint64]]
    var held_chirps: List[List[UInt64]]
    #: lane w890: the RESULT's fields made on the device, of a call lent an array there
    var stay: LentAnswers

    def __init__(out self, lent: Bool = False):
        self.stay = LentAnswers(lent)
        self.chirps = List[DeviceBuffer[DType.uint64]]()
        self.held_chirps = List[List[UInt64]]()
        self.made = List[DeviceBuffer[DType.float32]]()
        self.held = List[List[Float32]]()
        self.hold = List[DeviceBuffer[DType.float32]]()
        self.tables = List[DeviceBuffer[DType.uint64]]()
        self.counts = List[DeviceBuffer[DType.int64]]()

    def _at(mut self, which: Int) -> FftPtr:
        comptime if Self.DEVICE:
            return _device_at(self.made[which])
        else:
            return self.held[which].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def _room(mut self, words: Int) raises -> Int:
        """A new array of `words` float32, not cleared."""
        if words > FFT_MAX_WORDS:
            raise Error("ValueError: mojolearn.signal: the transform needs more than 2**31 - 1 words of work storage")
        comptime if Self.DEVICE:
            var ctx = process_ctx[_FFT_DEVCTX_SLOT]()
            self.made.append(ctx.enqueue_create_buffer[DType.float32](max(words, 1)))
            return len(self.made) - 1
        else:
            self.held.append(List[Float32](length=max(words, 1), fill=Float32(0)))
            return len(self.held) - 1

    def field(mut self, mut fields: FnResult, which: Int, shape: List[Int]) raises -> Int:
        """`FnResult.alloc` of an answer `download` fills: on the device for a call lent an array there."""
        return self.stay.alloc(fields, which, shape)

    def finish(mut self, mut fields: FnResult):
        """The fields made on the device into the RESULT, after the last `download`'s wait; none for any other call."""
        self.stay.give(fields)

    def upload(mut self, address: Int, words: Int, there: Bool = False) raises -> Int:
        """The caller's words, borrowed until the call returns; `there`: they lie on the device, and no step writes its
        operands."""
        comptime if Self.DEVICE:
            var ctx = process_ctx[_FFT_DEVCTX_SLOT]()
            if there:
                self.made.append(device_view[DType.float32](ctx, address, words))
            else:
                self.made.append(transfer_upload_ptr[DType.float32](ctx, f32_ptr(address), words, words))
            return len(self.made) - 1
        else:
            var src = f32_ptr(address)
            var copied = List[Float32](length=max(words, 1), fill=Float32(0))

            def part(t: Int) {mut copied, imm src, imm words}:
                for i in range(t * FFT_HOST_CHUNK, min((t + 1) * FFT_HOST_CHUNK, words)):  # parallel: this task's words
                    copied[i] = src[unsafe_offset=i]

            host_parallelize(part, fft_chunks(words), 2 * words)
            self.held.append(copied^)
            return len(self.held) - 1

    def chirp[STARTED: Bool](mut self, var c: List[UInt64], var q: List[Int64], count: Int) raises -> Int:
        """`count` weights of a chirp transform (`chirp_weight`), for a cell's `chirp`."""
        comptime if Self.DEVICE:
            var ctx = process_ctx[_FFT_DEVCTX_SLOT]()
            var cb = transfer_upload_list[DType.uint64](ctx, c, len(c), len(c))
            var qb = transfer_upload_list[DType.int64](ctx, q, len(q), len(q))
            var made = ctx.enqueue_create_buffer[DType.uint64](2 * count)
            ctx.enqueue_function[chirp_kernel[STARTED]](
                cb.unsafe_ptr(), qb.unsafe_ptr(), made.unsafe_ptr(), Int64(count),
                grid_dim=(_grid(count), 1, 1), block_dim=(FFT_TPB, 1, 1),
            )
            self.tables.append(cb^)
            self.counts.append(qb^)
            self.chirps.append(made^)
            return len(self.chirps) - 1
        else:
            var made = List[UInt64](unsafe_uninit_length=2 * count)
            var cp = words_dw(c)
            var qp = q.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var dp = words_dw(made)

            def task(t: Int) {imm cp, imm qp, imm dp, imm count}:
                for k in range(t * FFT_HOST_CHUNK, min((t + 1) * FFT_HOST_CHUNK, count)):  # parallel: this task's weights
                    chirp_weight[STARTED](k, cp, qp, dp)

            host_parallelize(task, fft_chunks(count), 64 * count)
            _ = len(c)  # read through their pointers above
            _ = len(q)
            self.held_chirps.append(made^)
            return len(self.held_chirps) - 1

    def cell[OP: Int](mut self, a: Int, b: Int, var c: List[UInt64], var q: List[Int64], total: Int, words: Int,
                      chirp: Int = -1) raises -> Int:
        """`total` elements of `words` words each, from the arrays a and b; `chirp`: weights made before, in c's place."""
        var to = self._room(total * words)
        var ap = self._at(a)
        var bp = self._at(b)
        var dp = self._at(to)
        if total == 0:
            return to
        if len(c) == 0:
            c.append(0)
        if len(q) == 0:
            q.append(0)
        comptime if Self.DEVICE:
            var ctx = process_ctx[_FFT_DEVCTX_SLOT]()
            var cb = transfer_upload_list[DType.uint64](ctx, c, len(c), len(c))
            var qb = transfer_upload_list[DType.int64](ctx, q, len(q), len(q))
            var cp: DW = cb.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            if chirp >= 0:
                cp = self.chirps[chirp].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            ctx.enqueue_function[spectral_kernel[OP]](
                ap, bp, cp, qb.unsafe_ptr(), dp, Int64(total),
                grid_dim=(_grid(total), 1, 1), block_dim=(FFT_TPB, 1, 1),
            )
            self.tables.append(cb^)
            self.counts.append(qb^)
        else:
            var cp = words_dw(c)
            if chirp >= 0:
                cp = words_dw(self.held_chirps[chirp])
            var qp = q.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

            def task(t: Int) {imm ap, imm bp, imm cp, imm qp, imm dp, imm total}:
                for e in range(t * FFT_HOST_CHUNK, min((t + 1) * FFT_HOST_CHUNK, total)):  # parallel: this task's elements
                    spectral_cell[OP](e, ap, bp, cp, qp, dp)

            host_parallelize(task, fft_chunks(total), 16 * total)
            _ = len(c)  # read through their pointers above
            _ = len(q)
        return to

    def fft(mut self, a: Int, real_in: Bool, dims: List[Int], axis: Int, n: Int, keep: Int, inverse: Bool,
            real_out: Bool) raises -> Int:
        """The transform of length n along `axis` of an array of `dims` (cropped or zero-padded to n), its first `keep`
        terms; the inverse is divided by n; real_out: from the half spectrum to n real values."""
        var words = 1 if real_out else 2
        for d in range(len(dims)):  # driver-loop: over the array's axes
            words *= keep if d == axis else dims[d]
        var to = self._room(words)
        var src = self._at(a)
        var dst = self._at(to)
        var one = FftPass(axis, n, keep, inverse, real_out, Float32(Float64(1) / Float64(n)) if inverse else Float32(1),
                          inverse and n != 1)
        comptime if Self.DEVICE:
            var ctx = process_ctx[_FFT_DEVCTX_SLOT]()
            fft_device_pass(ctx, src, real_in, dims, one, False, False, real_out, dst, self.hold)
        else:
            fft_host_pass(src, real_in, dims, one, False, False, real_out, dst)
        return to

    def download(mut self, a: Int, words: Int, address: Int) raises:
        """The first `words` words into a field (`field`); waits for every step before it."""
        if words == 0:
            return
        comptime if Self.DEVICE:
            var ctx = process_ctx[_FFT_DEVCTX_SLOT]()
            if self.stay.there:
                device_words_copy(ctx, address, Int(self.made[a].unsafe_ptr()), words)
            else:
                transfer_download_f32_into[_FFT_POOL](ctx, self.made[a], words, f32_ptr(address))
        else:
            var dst = f32_ptr(address)
            var src = self._at(a)

            def part(t: Int) {imm dst, imm src, imm words}:
                for i in range(t * FFT_HOST_CHUNK, min((t + 1) * FFT_HOST_CHUNK, words)):  # parallel: this task's words
                    dst.unsafe_store(i, src.unsafe_load(i))

            host_parallelize(part, fft_chunks(words), 2 * words)
