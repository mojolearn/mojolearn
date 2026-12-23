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
  download  a run of words into a RESULT's field

THE CELLS (float32 arrays, complex ones as pairs; each value is made in float64 words and rounded once):
  SC_GATHER   element k of a line from at most two elements of the source line, each times a complex weight of a table
  SC_PRODUCT  the product of two complex arrays, an axis of one element repeated; SC_PRODUCT_REAL of two real ones
  SC_FOLD     a line from its blocks: the overlap of a block's end with the next one's start added (one block: a crop,
              zeros past its end)
  SC_SIZE     |z|, or its square; SC_REAL the real part; SC_COMPLEX a real value as a complex one

On the device every step is queued on the one in-order queue and only the downloads wait; the arrays live until the work
goes (`hold`). The bits are the host's: the same cells, the same pass. No state outside the call."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer
from core.d64_words import D64_ZERO, dcanon, dfrom_f32, dadd, dmul, dto_f32
from core.host_parallel import host_parallelize
from core.hostptr import f32_ptr
from core.neural_context import process_ctx
from core.transfer import transfer_download_f32_into, transfer_upload_list, transfer_upload_ptr
from signal.design import words_dw
from signal.design_words import CW, DW, cw_abs, cw_abs2, cw_add, cw_get, cw_mul
from signal.samples_cells import SIntPtr
from x_fft.device.fft_device import FFT_TPB, _FFT_DEVCTX_SLOT, _FFT_POOL, _grid, fft_device_pass
from x_fft.fft_body import FftPtr
from x_fft.fft_plan import FFT_HOST_CHUNK, FFT_MAX_WORDS, FftPass, fft_chunks
from x_fft.host.fft_host import fft_host_pass

comptime SC_GATHER = 0
comptime SC_PRODUCT = 1
comptime SC_PRODUCT_REAL = 2
comptime SC_FOLD = 3
comptime SC_SIZE = 4
comptime SC_REAL = 5
comptime SC_COMPLEX = 6


@always_inline
def _pair(p: FftPtr, i: Int) -> CW:
    return CW(dfrom_f32(p.unsafe_load(2 * i)), dfrom_f32(p.unsafe_load(2 * i + 1)))


@always_inline
def spectral_cell[OP: Int](e: Int, a: FftPtr, b: FftPtr, c: DW, q: SIntPtr, dst: FftPtr):
    """Element e of a step's array (module note)."""
    comptime if OP == SC_GATHER:
        # q: the values interleaved, the source line's length, the line's; from q[3] the two places of each element (-1:
        # none); c: its two weights
        var inner = Int(q.unsafe_load(0))
        var src_len = Int(q.unsafe_load(1))
        var length = Int(q.unsafe_load(2))
        var r = e // inner
        var o = r // length
        var k = r - o * length
        var i = e - r * inner
        var v = CW(D64_ZERO, D64_ZERO)
        for side in range(2):  # the two places
            var at = Int(q.unsafe_load(3 + 2 * k + side))
            if at >= 0:
                v = cw_add(v, cw_mul(_pair(a, (o * src_len + at) * inner + i), cw_get(c, 2 * k + side)))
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

    def __init__(out self):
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

    def upload(mut self, address: Int, words: Int) raises -> Int:
        """The caller's words, borrowed until the call returns."""
        comptime if Self.DEVICE:
            var ctx = process_ctx[_FFT_DEVCTX_SLOT]()
            self.made.append(transfer_upload_ptr[DType.float32](ctx, f32_ptr(address), words, words))
            return len(self.made) - 1
        else:
            var src = f32_ptr(address)
            var copied = List[Float32](length=max(words, 1), fill=Float32(0))

            def part(t: Int) {mut copied, imm src, imm words}:
                for i in range(t * FFT_HOST_CHUNK, min((t + 1) * FFT_HOST_CHUNK, words)):  # parallel: this task's words
                    copied[i] = src[i]

            host_parallelize(part, fft_chunks(words))
            self.held.append(copied^)
            return len(self.held) - 1

    def upload_list(mut self, values: List[Float32]) raises -> Int:
        """A table the host made."""
        comptime if Self.DEVICE:
            var ctx = process_ctx[_FFT_DEVCTX_SLOT]()
            self.made.append(transfer_upload_list[DType.float32](ctx, values, len(values), len(values)))
            return len(self.made) - 1
        else:
            self.held.append(values.copy())
            return len(self.held) - 1

    def cell[OP: Int](mut self, a: Int, b: Int, var c: List[UInt64], var q: List[Int64], total: Int, words: Int) raises -> Int:
        """`total` elements of `words` words each, from the arrays a and b."""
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
            ctx.enqueue_function[spectral_kernel[OP]](
                ap, bp, cb.unsafe_ptr(), qb.unsafe_ptr(), dp, Int64(total),
                grid_dim=(_grid(total), 1, 1), block_dim=(FFT_TPB, 1, 1),
            )
            self.tables.append(cb^)
            self.counts.append(qb^)
        else:
            var cp = words_dw(c)
            var qp = q.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

            def task(t: Int) {imm ap, imm bp, imm cp, imm qp, imm dp, imm total}:
                for e in range(t * FFT_HOST_CHUNK, min((t + 1) * FFT_HOST_CHUNK, total)):  # parallel: this task's elements
                    spectral_cell[OP](e, ap, bp, cp, qp, dp)

            host_parallelize(task, fft_chunks(total))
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
        """The first `words` words into a field; waits for every step before it."""
        if words == 0:
            return
        comptime if Self.DEVICE:
            var ctx = process_ctx[_FFT_DEVCTX_SLOT]()
            transfer_download_f32_into[_FFT_POOL](ctx, self.made[a], words, f32_ptr(address))
        else:
            var dst = f32_ptr(address)
            var src = self._at(a)

            def part(t: Int) {imm dst, imm src, imm words}:
                for i in range(t * FFT_HOST_CHUNK, min((t + 1) * FFT_HOST_CHUNK, words)):  # parallel: this task's words
                    dst.unsafe_store(i, src.unsafe_load(i))

            host_parallelize(part, fft_chunks(words))
