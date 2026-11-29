# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The FFT family on the device (lane fft-1, 2026-11-29); the arithmetic is `x_fft/fft_body.mojo`'s, the host
column is `x_fft/host/fft_host.mojo` (the same sequence, the same words).

ONE UPLOAD, ONE DOWNLOAD. The input words go up once; every pass of the program (one per transformed axis) runs on
the device; the output words come down once into the caller's array. Per pass, every launch covers ALL lines of the
pass at once (one thread per line element or per butterfly of every line):
  fft_gather_kernel     one thread per work element: crop / pad / Hermitian extension / conjugation / chirp
  fft_stage_kernel      one launch per radix stage, one thread per butterfly of every line (Stockham ping-pong)
  (Bluestein only)      fft_filter_kernel (the filter b, one line), its stages, fft_pointwise_kernel, the inverse
                        stages
  fft_scatter_kernel    one thread per output element: keep / 1/m and chirp / scale / conjugation / real part
The host does no arithmetic on values between the upload and the download: the twiddle and chirp tables are made
on the host before the upload (the one rule, `x_fft/fft_plan.mojo`) and uploaded with it. The loop over stages is
the driver loop over the plan's structure; the loop over passes is over the transformed axes.
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.memory import bitcast, unsafe_memcpy
from core.hostptr import f32_ptr
from core.neural_context import process_ctx
from core.transfer import transfer_upload_ptr, transfer_download_f32_into
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from x_fft.fft_body import (
    FftPtr, fft_stage_point, fft_gather_point, fft_scatter_point, fft_pointwise_point, fft_chirp_line_point,
    fft_shift_source, fft_freq_point, sht_forward_point, sht_inverse_point,
)
from x_fft.fft_plan import (
    FftProgram, FftPass, FftGeometry, FFT_OP_SHIFT, FFT_OP_FREQ, FFT_OP_SHT_FORWARD, FFT_OP_SHT_INVERSE, FFT_SCALE_ONE,
    fft_geometry, fft_radices, fft_twiddle_table,
    fft_chirp_table,
)

#: Threads per block of every launch.
comptime FFT_TPB = 256

#: This binding's process DeviceContext slot (one per tier, as every binding names its own).
comptime _FFT_DEVCTX_SLOT = (
    "MojolearnXFftContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnXFftContextFastV1"
)

#: The staging pool of the one download.
comptime _FFT_POOL = "MojolearnXFftDownloadV1"


def fft_gather_kernel(
    src: MutPointer[Float32, MutAnyOrigin],
    line_ptr: MutPointer[Float32, MutAnyOrigin],
    chirp: MutPointer[Float32, MutAnyOrigin],
    total: Int32,
    src_real: Int32,
    src_len: Int32,
    inner: Int32,
    n: Int32,
    line_len: Int32,
    herm: Int32,
    conj_pre: Int32,
    blue: Int32,
):
    """Work element e = line x line_len + i of every line (`fft_gather_point`). Writes only its own word pair."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(total):
        return
    var ll = Int(line_len)
    var line = e // ll
    fft_gather_point(src, src_real != 0, Int(src_len), Int(inner), line_ptr, chirp, line, e - line * ll, Int(n),
                     ll, herm != 0, conj_pre != 0, blue != 0)


def fft_stage_kernel(
    src: MutPointer[Float32, MutAnyOrigin],
    dst: MutPointer[Float32, MutAnyOrigin],
    tw: MutPointer[Float32, MutAnyOrigin],
    total: Int32,
    per_line: Int32,
    n: Int32,
    radix: Int32,
    ns: Int32,
    inverse: Int32,
):
    """Butterfly g = line x (n / radix) + j of every line (`fft_stage_point`)."""
    var g = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if g >= Int(total):
        return
    var pl = Int(per_line)
    var line = g // pl
    fft_stage_point(src, dst, tw, line, g - line * pl, Int(n), Int(radix), Int(ns), inverse != 0)


def fft_filter_kernel(
    chirp: MutPointer[Float32, MutAnyOrigin],
    dst: MutPointer[Float32, MutAnyOrigin],
    n: Int32,
    m: Int32,
):
    """Element i of Bluestein's filter b (`fft_chirp_line_point`), one line of m."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(m):
        return
    fft_chirp_line_point(chirp, dst, i, Int(n), Int(m))


def fft_pointwise_kernel(
    line_ptr: MutPointer[Float32, MutAnyOrigin],
    spectrum: MutPointer[Float32, MutAnyOrigin],
    total: Int32,
    line_len: Int32,
):
    """Work element e of every line times the filter's spectrum (`fft_pointwise_point`), in place."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(total):
        return
    var ll = Int(line_len)
    var line = e // ll
    fft_pointwise_point(line_ptr, spectrum, line, e - line * ll, ll)


def fft_scatter_kernel(
    line_ptr: MutPointer[Float32, MutAnyOrigin],
    dst: MutPointer[Float32, MutAnyOrigin],
    chirp: MutPointer[Float32, MutAnyOrigin],
    total: Int32,
    line_len: Int32,
    keep: Int32,
    inner: Int32,
    blue: Int32,
    inv_m: Float32,
    scale: Float32,
    scaled: Int32,
    conj_post: Int32,
    dst_real: Int32,
):
    """Output element e = line x keep + i of every line (`fft_scatter_point`). Writes only its own word(s)."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(total):
        return
    var kp = Int(keep)
    var line = e // kp
    fft_scatter_point(line_ptr, dst, chirp, line, e - line * kp, Int(line_len), kp, Int(inner), blue != 0, inv_m,
                      scale, scaled != 0, conj_post != 0, dst_real != 0)


def fft_shift_kernel(
    src: MutPointer[Float32, MutAnyOrigin],
    dst: MutPointer[Float32, MutAnyOrigin],
    dims: MutPointer[Int32, MutAnyOrigin],
    shifts: MutPointer[Int32, MutAnyOrigin],
    rank: Int32,
    total: Int32,
):
    """Output word `at` of fftshift / ifftshift (`fft_shift_source`)."""
    var at = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if at >= Int(total):
        return
    dst.unsafe_store(at, src.unsafe_load(fft_shift_source(dims, shifts, Int(rank), at)))


def fft_freq_kernel(
    dst: MutPointer[Float32, MutAnyOrigin],
    n: Int32,
    count: Int32,
    positive: Int32,
    val: Float32,
):
    """Frequency i of fftfreq / rfftfreq (`fft_freq_point`)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(count):
        return
    fft_freq_point(dst, i, Int(n), Int(positive), val)


def sht_forward_kernel(
    f: MutPointer[Float32, MutAnyOrigin],
    table: MutPointer[Float32, MutAnyOrigin],
    dst: MutPointer[Float32, MutAnyOrigin],
    total: Int32,
    nlat: Int32,
    fm: Int32,
    lmax: Int32,
    mmax: Int32,
):
    """Coefficient e = (b lmax + l) mmax + m of every field (`sht_forward_point`)."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(total):
        return
    var lm = Int(lmax) * Int(mmax)
    var b = e // lm
    var r = e - b * lm
    var l = r // Int(mmax)
    sht_forward_point(f, table, dst, b, l, r - l * Int(mmax), Int(nlat), Int(fm), Int(lmax), Int(mmax))


def sht_inverse_kernel(
    a: MutPointer[Float32, MutAnyOrigin],
    table: MutPointer[Float32, MutAnyOrigin],
    dst: MutPointer[Float32, MutAnyOrigin],
    total: Int32,
    nlat: Int32,
    lmax: Int32,
    mmax: Int32,
):
    """Value e = (b nlat + k) mmax + m of every field (`sht_inverse_point`)."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(total):
        return
    var km = Int(nlat) * Int(mmax)
    var b = e // km
    var r = e - b * km
    var k = r // Int(mmax)
    sht_inverse_point(a, table, dst, b, k, r - k * Int(mmax), Int(nlat), Int(lmax), Int(mmax))


@always_inline
def _grid(total: Int) -> Int:
    return (total + FFT_TPB - 1) // FFT_TPB


def _device_stages(ctx: DeviceContext, a: FftPtr, b: FftPtr, tw: FftPtr, batch: Int, n: Int, radices: List[Int],
                   inverse: Bool) raises -> Bool:
    """The Stockham stages of `batch` lines of length n, starting in `a`, one launch per stage; True when the
    result ends in `b`."""
    var ns = 1
    var in_a = True
    for s in range(len(radices)):  # driver-loop: over the plan's radix stages
        var r = radices[s]
        var src = a if in_a else b
        var dst = b if in_a else a
        var per_line = n // r
        var total = batch * per_line
        ctx.enqueue_function[fft_stage_kernel](
            src, dst, tw, Int32(total), Int32(per_line), Int32(n), Int32(r), Int32(ns), Int32(1 if inverse else 0),
            grid_dim=(_grid(total), 1, 1), block_dim=(FFT_TPB, 1, 1),
        )
        ns *= r
        in_a = not in_a
    return not in_a


def _upload_list(ctx: DeviceContext, values: List[Float32]) raises -> DeviceBuffer[DType.float32]:
    var n = len(values)
    var buf = transfer_upload_ptr[DType.float32](ctx, f32_ptr(Int(values.unsafe_ptr())), n, n)
    _ = len(values)  # read in place by the upload above (it waits inside)
    return buf^


def _device_shift(ctx: DeviceContext, p: FftProgram) raises:
    var rank = len(p.dims)
    var total = p.count()
    var dims = List[Int32](length=max(rank, 1), fill=Int32(1))
    var shifts = List[Int32](length=max(rank, 1), fill=Int32(0))
    for i in range(rank):  # driver-loop: over the array's axes
        dims[i] = Int32(p.dims[i])
        shifts[i] = Int32(p.shifts[i])
    var src = transfer_upload_ptr[DType.float32](ctx, f32_ptr(p.in_addr), total, total)
    var nd = len(dims)
    var dd = transfer_upload_ptr[DType.int32](
        ctx, MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(dims.unsafe_ptr())), nd, nd)
    var sd = transfer_upload_ptr[DType.int32](
        ctx, MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(shifts.unsafe_ptr())), nd, nd)
    var dst = ctx.enqueue_create_buffer[DType.float32](total)
    ctx.enqueue_function[fft_shift_kernel](
        src.unsafe_ptr(), dst.unsafe_ptr(), dd.unsafe_ptr(), sd.unsafe_ptr(), Int32(rank), Int32(total),
        grid_dim=(_grid(total), 1, 1), block_dim=(FFT_TPB, 1, 1),
    )
    ctx.synchronize()
    _ = len(dims)  # copied by the uploads above, drained by the synchronize
    _ = len(shifts)
    _ = src^
    _ = dd^
    _ = sd^
    transfer_download_f32_into[_FFT_POOL](ctx, dst, total, f32_ptr(p.out_addr))
    _ = dst^


def fft_device_pass(ctx: DeviceContext, src: FftPtr, src_real: Bool, dims: List[Int], ps: FftPass, conj_pre: Bool,
                    conj_post: Bool, dst_real: Bool, dst: FftPtr) raises:
    """One pass on the device: `src` (a device array of `dims`, real words or complex pairs) into `dst` (the same
    array with axis `ps.axis` of `ps.keep` elements; real words when `dst_real`), every line in one launch per step.
    Drains the queue before it returns (its work buffers and tables are released here)."""
    var g = fft_geometry(dims, ps)
    var rest = 1
    var radices = fft_radices(g.line_len, rest)
    var tw = _upload_list(ctx, fft_twiddle_table(g.line_len))
    var chirp = _upload_list(ctx, fft_chirp_table(ps.n, ps.inverse) if g.bluestein
                             else List[Float32](length=2, fill=Float32(0)))
    var words = 2 * g.batch * g.line_len
    var la = ctx.enqueue_create_buffer[DType.float32](words)
    var lb = ctx.enqueue_create_buffer[DType.float32](words)
    var gather_total = g.batch * g.line_len
    ctx.enqueue_function[fft_gather_kernel](
        src, la.unsafe_ptr(), chirp.unsafe_ptr(), Int32(gather_total), Int32(1 if src_real else 0),
        Int32(g.src_len), Int32(g.inner), Int32(ps.n), Int32(g.line_len), Int32(1 if ps.herm else 0),
        Int32(1 if conj_pre else 0), Int32(1 if g.bluestein else 0),
        grid_dim=(_grid(gather_total), 1, 1), block_dim=(FFT_TPB, 1, 1),
    )
    var lap = la.unsafe_ptr()
    var lbp = lb.unsafe_ptr()
    var result = lap
    var spare = lbp
    var spectrum = ctx.enqueue_create_buffer[DType.float32](2 * g.line_len if g.bluestein else 2)
    var scratch = ctx.enqueue_create_buffer[DType.float32](2 * g.line_len if g.bluestein else 2)
    if g.bluestein:
        var spp = spectrum.unsafe_ptr()
        var scp = scratch.unsafe_ptr()
        ctx.enqueue_function[fft_filter_kernel](
            chirp.unsafe_ptr(), spp, Int32(ps.n), Int32(g.line_len),
            grid_dim=(_grid(g.line_len), 1, 1), block_dim=(FFT_TPB, 1, 1),
        )
        var spec_ptr = scp if _device_stages(ctx, spp, scp, tw.unsafe_ptr(), 1, g.line_len, radices, False) else spp
        if _device_stages(ctx, lap, lbp, tw.unsafe_ptr(), g.batch, g.line_len, radices, False):
            result = lbp
            spare = lap
        ctx.enqueue_function[fft_pointwise_kernel](
            result, spec_ptr, Int32(gather_total), Int32(g.line_len),
            grid_dim=(_grid(gather_total), 1, 1), block_dim=(FFT_TPB, 1, 1),
        )
        if _device_stages(ctx, result, spare, tw.unsafe_ptr(), g.batch, g.line_len, radices, True):
            result = spare
    else:
        if _device_stages(ctx, lap, lbp, tw.unsafe_ptr(), g.batch, g.line_len, radices, ps.inverse):
            result = lbp
    var scatter_total = g.batch * ps.keep
    var inv_m = Float32(1.0) / Float32(g.line_len) if g.bluestein else Float32(1)
    ctx.enqueue_function[fft_scatter_kernel](
        result, dst, chirp.unsafe_ptr(), Int32(scatter_total), Int32(g.line_len), Int32(ps.keep),
        Int32(g.inner), Int32(1 if g.bluestein else 0), inv_m, ps.scale, Int32(1 if ps.scaled else 0),
        Int32(1 if conj_post else 0), Int32(1 if dst_real else 0),
        grid_dim=(_grid(scatter_total), 1, 1), block_dim=(FFT_TPB, 1, 1),
    )
    ctx.synchronize()
    # every buffer of this pass was read by the launches above, drained by the synchronize
    _ = tw^
    _ = chirp^
    _ = la^
    _ = lb^
    _ = spectrum^
    _ = scratch^


def _count_after(dims: List[Int], ps: FftPass) -> Int:
    var count = 1
    for i in range(len(dims)):  # driver-loop: over the array's axes
        count *= ps.keep if i == ps.axis else dims[i]
    return count


def fft_run_device(p: FftProgram) raises:
    """RUN on the device: the program's passes in order, one upload and one download."""
    var ctx = process_ctx[_FFT_DEVCTX_SLOT]()
    if p.op == FFT_OP_SHIFT:
        _device_shift(ctx, p)
        return
    if p.op == FFT_OP_FREQ:
        var freq = ctx.enqueue_create_buffer[DType.float32](p.freq_count)
        ctx.enqueue_function[fft_freq_kernel](
            freq.unsafe_ptr(), Int32(p.freq_n), Int32(p.freq_count), Int32(p.freq_positive), p.freq_val,
            grid_dim=(_grid(p.freq_count), 1, 1), block_dim=(FFT_TPB, 1, 1),
        )
        ctx.synchronize()
        transfer_download_f32_into[_FFT_POOL](ctx, freq, p.freq_count, f32_ptr(p.out_addr))
        _ = freq^
        return
    if p.op == FFT_OP_SHT_FORWARD or p.op == FFT_OP_SHT_INVERSE:
        sht_run_device(ctx, p)
        return
    var npass = len(p.passes)
    if npass == 0:
        # fftn over no axes: the complex input as it is (numpy returns it unchanged); no device work.
        unsafe_memcpy(dest=f32_ptr(p.out_addr), src=f32_ptr(p.in_addr), count=2 * p.count())
        return
    var dims = p.dims.copy()
    var in_words = p.count() * (1 if p.in_real else 2)
    var cur = transfer_upload_ptr[DType.float32](ctx, f32_ptr(p.in_addr), in_words, in_words)
    var src_real = p.in_real
    var out_words = 0
    for pi in range(npass):  # driver-loop: over the program's passes (one per transformed axis)
        var ps = p.passes[pi].copy()
        var last = pi == npass - 1
        var dst_real = p.out_real and last
        out_words = _count_after(dims, ps) * (1 if dst_real else 2)
        var dst = ctx.enqueue_create_buffer[DType.float32](out_words)
        fft_device_pass(ctx, cur.unsafe_ptr(), src_real, dims, ps, p.pre_conj and pi == 0, p.post_conj and last,
                        dst_real, dst.unsafe_ptr())
        dims[ps.axis] = ps.keep
        cur = dst^
        src_real = False
    transfer_download_f32_into[_FFT_POOL](ctx, cur, out_words, f32_ptr(p.out_addr))
    _ = cur^


def sht_run_device(ctx: DeviceContext, p: FftProgram) raises:
    """The spherical harmonic transforms on the device (the host column is x_fft/host/fft_host.mojo
    `sht_run_host`): one upload of the fields (or coefficients) and of the transform object's table, the longitude
    pass and the contraction (one thread per coefficient, or per latitude and order), one download."""
    var batch = p.sht_batch
    var nlat = p.sht_nlat
    var nlon = p.sht_nlon
    var lmax = p.sht_lmax
    var mmax = p.sht_mmax
    var fm = nlon // 2 + 1
    var scaled = Int(bitcast[DType.uint32](p.sht_scale)) != FFT_SCALE_ONE
    var table_words = mmax * lmax * nlat
    var table = transfer_upload_ptr[DType.float32](ctx, f32_ptr(p.sht_table), table_words, table_words)
    if p.op == FFT_OP_SHT_FORWARD:
        var in_words = batch * nlat * nlon
        var x = transfer_upload_ptr[DType.float32](ctx, f32_ptr(p.in_addr), in_words, in_words)
        var f = ctx.enqueue_create_buffer[DType.float32](2 * batch * nlat * fm)
        var dims: List[Int] = [batch * nlat, nlon]
        fft_device_pass(ctx, x.unsafe_ptr(), True, dims, FftPass(1, nlon, fm, False, False, p.sht_scale, scaled),
                        False, False, False, f.unsafe_ptr())
        var out_words = 2 * batch * lmax * mmax
        var coeffs = ctx.enqueue_create_buffer[DType.float32](out_words)
        var total = batch * lmax * mmax
        ctx.enqueue_function[sht_forward_kernel](
            f.unsafe_ptr(), table.unsafe_ptr(), coeffs.unsafe_ptr(), Int32(total), Int32(nlat), Int32(fm),
            Int32(lmax), Int32(mmax),
            grid_dim=(_grid(total), 1, 1), block_dim=(FFT_TPB, 1, 1),
        )
        ctx.synchronize()
        _ = x^  # read by the pass above
        _ = f^
        _ = table^
        transfer_download_f32_into[_FFT_POOL](ctx, coeffs, out_words, f32_ptr(p.out_addr))
        _ = coeffs^
        return
    var in_words = 2 * batch * lmax * mmax
    var a = transfer_upload_ptr[DType.float32](ctx, f32_ptr(p.in_addr), in_words, in_words)
    var g = ctx.enqueue_create_buffer[DType.float32](2 * batch * nlat * mmax)
    var total = batch * nlat * mmax
    ctx.enqueue_function[sht_inverse_kernel](
        a.unsafe_ptr(), table.unsafe_ptr(), g.unsafe_ptr(), Int32(total), Int32(nlat), Int32(lmax), Int32(mmax),
        grid_dim=(_grid(total), 1, 1), block_dim=(FFT_TPB, 1, 1),
    )
    var out_words = batch * nlat * nlon
    var y = ctx.enqueue_create_buffer[DType.float32](out_words)
    var dims: List[Int] = [batch * nlat, mmax]
    fft_device_pass(ctx, g.unsafe_ptr(), False, dims, FftPass(1, nlon, nlon, True, True, p.sht_scale, scaled),
                    False, False, True, y.unsafe_ptr())
    _ = a^  # read by the contraction above, drained by the pass's synchronize
    _ = g^
    _ = table^
    transfer_download_f32_into[_FFT_POOL](ctx, y, out_words, f32_ptr(p.out_addr))
    _ = y^
