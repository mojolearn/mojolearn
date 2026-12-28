# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The multitaper estimators on the device (lane new-signal, 2026-12-06); the arithmetic is signal/multitaper.mojo's
and signal/sig_body.mojo's, the host column is signal/host/mt_host.mojo (the same bodies, the same words).

ONE UPLOAD OF THE SIGNALS, THE STAGES IN STREAM ORDER, ONE DOWNLOAD OF EACH RESULT:
  the tapers           signal/device/dpss_device.mojo `dpss_device_into` (scipy's dpss with ratios, on the device);
                       the K concentration ratios come down ONCE (K words) because the low_bias choice decides the
                       output's taper count, which the caller's buffers need (a decision on the model's structure,
                       not on data words: the same download a door's plan makes); the kept tapers' indices go up
                       (K' ints) and mt_narrow_kernel gathers and narrows them (one thread per word)
  mt_mean_kernel       one thread per signal (`welch_stat_point`), skipped without remove_dc
  mt_row_kernel        one thread per (signal, taper, sample) word (`welch_seg_point`)
  the spectra          the FFT family's device pass over every row at once (`fft_device_pass`)
  mt_power_kernel      one thread per (signal, frequency); mt_complex_kernel one per output pair; mt_ftest_kernel
                       one per (signal, frequency); mt_adaptive_kernel one BLOCK per signal, its threads over the
                       frequencies, the iterations in step (a block max per iteration), its weights in a device
                       workspace the launch sizes, never the thread's frame
No module state beyond the signal binding's context."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.device_lent import device_view, device_words_copy
from core.hostptr import f32_ptr
from core.soft_f64 import sf64_to_f32
from core.d64_words import dw, dv, dadd, dsqrt64  # dsqrt64: the owned float64 sqrt (lane mathlint)
from core.transfer import transfer_upload_ptr, transfer_download_f32_into
from signal.design_words import DW
from signal.dpss import DPSS_NORM_L2
from signal.device.dpss_device import dpss_device_into
from signal.sig_body import SigPtr, SIG_DETREND_NONE, SIG_DETREND_CONSTANT, welch_stat_point, welch_seg_point
from core.signal_lengths import PAD_NONE
from signal.sig_plan import welch_centre, welch_sxx
from signal.multitaper import (
    MT_OUTPUT_COMPLEX, MT_WARN_NOT_CONVERGED, MT_ADAPTIVE_TOL, mt_adaptive_ws_words, mt_power_point, mt_complex_point,
    mt_start_scale, mt_adaptive_grid_point, mt_adaptive_sigma, mt_adaptive_start_point, mt_adaptive_weights_point,
    mt_adaptive_update_point, mt_adaptive_out_point, mt_ftest_point, mt_adaptive_d_point,
)
from std.memory import stack_allocation
from max.gpu.memory import AddressSpace
# (the adaptive block shares its words through the device's memory, which Metal's plain barrier does not order)
from core.block_barrier import team_barrier as barrier
from core.pinned_reduce import pinned_block_max
from signal.host.mt_host import MtRequest, MT_OUTPUT_FTEST, mt_select
from x_fft.fft_plan import FftPass
from x_fft.device.fft_device import fft_device_pass

comptime _TPB = 256
#: the adaptive kernel's block (a power of two: `pinned_block_max`); one block per signal
comptime _ADAPT_TPB = 256
comptime _IP = MutPointer[Int32, MutAnyOrigin]
comptime _POOL = "MojolearnXSignalDownloadV1"


@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _grid(total: Int) -> Int:
    return max((total + _TPB - 1) // _TPB, 1)


def mt_narrow_kernel(words: Int32, T: Int32, kept: _IP, tap: DW, t32: SigPtr):
    var e = _tid()
    if e < Int(words):
        var tt = Int(T)
        var i = e // tt
        t32[unsafe_offset=e] = sf64_to_f32(tap[unsafe_offset=Int(kept[unsafe_offset=i]) * tt + (e - i * tt)])


def mt_u0_kernel(kk: Int32, T: Int32, kept: _IP, tap: DW, u0: SigPtr):
    """U_k of the F-test: the taper's words added ascending in float64 words, rounded once (one thread per taper)."""
    var i = _tid()
    if i < Int(kk):
        var tt = Int(T)
        var row = tap.unsafe_offset(Int(kept[unsafe_offset=i]) * tt)
        var s = UInt64(0)
        for t in range(tt):  # the taper's words, ascending
            s = dadd(s, row[unsafe_offset=t])
        u0[unsafe_offset=i] = sf64_to_f32(s)


def mt_mean_kernel(x: SigPtr, stats: SigPtr, S: Int32, T: Int32, centre: Float32, sxx: Float32):
    var s = _tid()
    if s < Int(S):
        welch_stat_point(x, stats, s, 0, s, Int(T), 1, Int(T), Int(T), SIG_DETREND_CONSTANT, centre, sxx)


def mt_row_kernel(x: SigPtr, segs: SigPtr, t32: SigPtr, stats: SigPtr, total: Int32, kk: Int32, T: Int32,
                  detrend: Int32, centre: Float32):
    var e = _tid()
    if e < Int(total):
        var tt = Int(T)
        var k2 = Int(kk)
        var row = e // tt
        var s = row // k2
        welch_seg_point(x, segs.unsafe_offset((row - s) * tt), t32.unsafe_offset((row - s * k2) * tt), stats, s, 0, s, e - row * tt, tt, 1, tt,
                        tt, Int(detrend), centre, 0, PAD_NONE)


def mt_power_kernel(spec: SigPtr, y: SigPtr, outs: Int32, nf: Int32, f_lo: Int32, kk: Int32, keep: Int32, T: Int32,
                    lam: SigPtr, two_over: Float32, sd: Float32):
    var e = _tid()
    if e < Int(outs):
        var n = Int(nf)
        var s = e // n
        mt_power_point(spec, y, s, e - s * n, Int(f_lo), n, Int(kk), Int(keep), Int(T), lam, two_over, sd)


def mt_complex_kernel(spec: SigPtr, y: SigPtr, pairs: Int32, nf: Int32, kk: Int32, f_lo: Int32, keep: Int32,
                      T: Int32, inv_sqrt2: Float32, sd: Float32):
    var e = _tid()
    if e < Int(pairs):
        mt_complex_point(spec, y, e, Int(nf), Int(kk), Int(f_lo), Int(keep), Int(T), inv_sqrt2, sd)


def mt_ftest_kernel(spec: SigPtr, y: SigPtr, amp: SigPtr, outs: Int32, nf: Int32, f_lo: Int32, kk: Int32,
                    keep: Int32, u0: SigPtr):
    var e = _tid()
    if e < Int(outs):
        var n = Int(nf)
        var s = e // n
        mt_ftest_point(spec, y, amp, s, e - s * n, Int(f_lo), n, Int(kk), Int(keep), u0)


def mt_adaptive_kernel(spec: SigPtr, y: SigPtr, S: Int32, nf: Int32, f_lo: Int32, kk: Int32, keep: Int32, T: Int32,
                       lam: SigPtr, rt: SigPtr, two_over: Float32, two_over2: Float32, max_iter: Int32, ws: SigPtr,
                       per: Int32, sd: Float32, flags: _IP):
    """One BLOCK per signal (signal/multitaper.mojo THE ADAPTIVE UNITS; AUDIT FIX, audit-new-signal: was one thread
    per signal over every frequency of every iteration): the block's threads stride over the grid and the kept
    frequencies, sigma^2 is thread 0's ascending sum, an iteration's convergence test the block max
    (core/pinned_reduce.mojo `pinned_block_max`, exact) broadcast through threadgroup memory, so every thread of the
    block leaves the iterations together. A thread reads and writes only its own frequencies' words between the
    joins."""
    var s = Int(block_idx.x)
    if s >= Int(S):
        return
    var tid = Int(thread_idx.x)
    var n_f = Int(nf)
    var k2 = Int(kk)
    var kp = Int(keep)
    var tt = Int(T)
    var lo = Int(f_lo)
    var iters = Int(max_iter)
    var w = ws.unsafe_offset(s * Int(per))
    var f = tid
    while f < kp:  # this thread's grid frequencies (sigma^2's terms)
        mt_adaptive_grid_point(spec, w, s, f, k2, n_f, kp, tt, lam, two_over)
        f += _ADAPT_TPB
    var fo = tid
    while fo < n_f:  # this thread's kept frequencies: the start P, err = 0
        mt_adaptive_start_point(spec, w, s, fo, lo, k2, n_f, kp, tt, lam, two_over2)
        fo += _ADAPT_TPB
    # slab[0] sigma^2, slab[1] the iteration's max: written by thread 0, read by the block after a barrier (the next
    # write of slab[1] follows the next block max, whose barriers every thread passes after its read)
    var slab = stack_allocation[2, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    barrier()
    if tid == 0:
        slab[unsafe_offset=0] = mt_adaptive_sigma(w, k2, n_f, kp)
    barrier()
    var var2 = slab[unsafe_offset=0]
    var late = False
    for n in range(iters):  # the iterations (serial by nature), the block in step
        late = n == iters - 1
        var mine = Float32(0)
        fo = tid
        while fo < n_f:  # this thread's kept frequencies: d_k and the convergence terms
            var v = mt_adaptive_weights_point(w, fo, k2, n_f, lam, rt, var2)
            if v > mine:
                mine = v
            fo += _ADAPT_TPB
        var top = pinned_block_max[_ADAPT_TPB](mine)
        if tid == 0:
            slab[unsafe_offset=1] = top
        barrier()
        var worst = slab[unsafe_offset=1]
        if worst < MT_ADAPTIVE_TOL:
            break
        fo = tid
        while fo < n_f:  # this thread's kept frequencies: P from the weights, err = d
            mt_adaptive_update_point(spec, w, s, fo, lo, k2, n_f, kp, tt)
            fo += _ADAPT_TPB
    fo = tid
    while fo < n_f:  # the estimate
        mt_adaptive_out_point(w, y, s, fo, k2, n_f, sd)
        fo += _ADAPT_TPB
    if tid == 0:
        flags[unsafe_offset=s] = Int32(1 if late else 0)


def mt_d_kernel(ws: SigPtr, per: Int32, dk: SigPtr, words: Int32, kk: Int32, nf: Int32):
    """The adaptive weights handed out (signal/multitaper.mojo `mt_adaptive_d_point`), one thread a word."""
    var e = _tid()
    if e < Int(words):
        mt_adaptive_d_point(ws, Int(per), dk, e, Int(kk), Int(nf))


def _give(ctx: DeviceContext, var buf: DeviceBuffer[DType.float32], n: Int, dst_addr: Int, on_device: Bool,
          mut kept: List[DeviceBuffer[DType.float32]], stays: Bool = False) raises:
    """A result: down into the caller's words (`_down`), or kept on the device for the caller's next launches (the
    CSD / jackknife kernels read the spectra where they are: no round trip through the host)."""
    if on_device:
        kept.append(buf^)
    else:
        _down(ctx, buf, n, dst_addr, stays)
        _ = buf^


def _down(ctx: DeviceContext, buf: DeviceBuffer[DType.float32], n: Int, dst_addr: Int, stays: Bool = False) raises:
    """`n` words down into the caller's words at `dst_addr` (waits inside); nothing for an empty output (no kept
    frequency), whose address may be NULL (AUDIT FIX, audit-new-signal: the address was turned into a pointer by
    f32_ptr, which refuses NULL, before the count was read). `stays` (lane w910): `dst_addr` is the answer's own device
    memory, one device copy and the publishing pass."""
    if n > 0 and stays:
        device_words_copy(ctx, dst_addr, Int(buf.unsafe_ptr()), n)
    elif n > 0:
        transfer_download_f32_into[_POOL](ctx, buf, n, f32_ptr(dst_addr))
    else:
        ctx.synchronize()


def _signals(ctx: DeviceContext, address: Int, n: Int, lies: Bool) raises -> DeviceBuffer[DType.float32]:
    """The n signal words on the device: the lent words themselves (read, never written), or the one upload."""
    if lies:
        return device_view[DType.float32](ctx, address, n)
    return transfer_upload_ptr[DType.float32](ctx, f32_ptr(address), n, n)


def _up32(ctx: DeviceContext, values: List[Float32]) raises -> DeviceBuffer[DType.float32]:
    var n = max(len(values), 1)
    var buf = ctx.enqueue_create_buffer[DType.float32](n)
    if len(values) > 0:
        ctx.enqueue_copy(dst_buf=buf, src_ptr=values.unsafe_ptr())
    return buf^


def mt_run_device(ctx: DeviceContext, mut req: MtRequest) raises:
    """psd_array_multitaper (power / complex) and the F-test on the device (module note), into the caller's host
    words."""
    var none = List[DeviceBuffer[DType.float32]]()
    mt_run_device_kept(ctx, req, False, none)


def mt_run_device_kept(ctx: DeviceContext, mut req: MtRequest, on_device: Bool,
                       mut results: List[DeviceBuffer[DType.float32]]) raises:
    """The device run; with `on_device` the results stay on the device, appended to `results` in the order y, then
    psd (req.psd != 0), then the adaptive weights (req.dk != 0 and the run stayed adaptive), each the size the host
    form would have downloaded (audit-new-csp: the cross-spectral functions read the spectra in place)."""
    var S = req.signals
    var T = req.n_times
    var K = req.kmax
    var hold64 = List[DeviceBuffer[DType.uint64]]()
    var tap = ctx.enqueue_create_buffer[DType.uint64](max(K * T, 1))
    var rat = ctx.enqueue_create_buffer[DType.uint64](max(K, 1))
    dpss_device_into(ctx, T, dw(req.half_nbw), K, DPSS_NORM_L2, False, True, tap, rat, hold64)
    # the K ratios down once (module note): the low_bias choice decides the taper count
    var rat_host = List[UInt64](length=max(K, 1), fill=0)
    ctx.enqueue_copy(dst_ptr=rat_host.unsafe_ptr(), src_buf=rat)
    var x = _signals(ctx, req.x, S * T, req.there & 1 != 0)
    ctx.synchronize()
    var ratios = List[Float64]()
    for k in range(K):  # small-loop(the tapers)
        ratios.append(dv(rat_host[k]))
    var kept = List[Int]()
    var lam32 = List[Float32]()
    var rt32 = List[Float32]()
    var two_over = mt_select(req, ratios, kept, lam32, rt32)
    var kk = req.kk
    var kept32 = List[Int32]()
    for i in range(kk):  # small-loop(the kept tapers)
        kept32.append(Int32(kept[i]))
    var kept_d = ctx.enqueue_create_buffer[DType.int32](max(kk, 1))
    ctx.enqueue_copy(dst_buf=kept_d, src_ptr=kept32.unsafe_ptr())
    var tp: DW = tap.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var kd: _IP = kept_d.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var t32 = ctx.enqueue_create_buffer[DType.float32](max(kk * T, 1))
    ctx.enqueue_function[mt_narrow_kernel](Int32(kk * T), Int32(T), kd, tp, t32.unsafe_ptr(),
                                           grid_dim=_grid(kk * T), block_dim=_TPB)
    var stats = ctx.enqueue_create_buffer[DType.float32](max(2 * S, 1))
    var centre = welch_centre(T)
    if req.remove_dc:
        ctx.enqueue_function[mt_mean_kernel](x.unsafe_ptr(), stats.unsafe_ptr(), Int32(S), Int32(T), centre,
                                             welch_sxx(T), grid_dim=_grid(S), block_dim=_TPB)
    var rows = S * kk
    var segs = ctx.enqueue_create_buffer[DType.float32](max(rows * T, 1))
    var detrend = SIG_DETREND_CONSTANT if req.remove_dc else SIG_DETREND_NONE
    ctx.enqueue_function[mt_row_kernel](x.unsafe_ptr(), segs.unsafe_ptr(), t32.unsafe_ptr(), stats.unsafe_ptr(),
                                        Int32(rows * T), Int32(kk), Int32(T), Int32(detrend), centre,
                                        grid_dim=_grid(rows * T), block_dim=_TPB)
    # the FFT length (the spectra stage, audit-new-csp; signal/host/mt_host.mojo the same)
    var NF = req.nfft if req.nfft > 0 else T
    var keep = NF // 2 + 1
    var spec = ctx.enqueue_create_buffer[DType.float32](max(2 * rows * keep, 1))
    var hold = List[DeviceBuffer[DType.float32]]()
    if rows > 0:
        var dims = List[Int]()
        dims.append(rows)
        dims.append(T)
        fft_device_pass(ctx, segs.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), True, dims,
                        FftPass(1, NF, keep, False, False, Float32(1), False), False, False, False,
                        spec.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), hold)
    var nf = req.nf
    var sd = req.sfreq_div
    var lam = _up32(ctx, lam32)
    var rt = _up32(ctx, rt32)
    var complex_out = req.output == MT_OUTPUT_COMPLEX
    if complex_out:
        var pairs = rows * nf
        var y = ctx.enqueue_create_buffer[DType.float32](max(2 * pairs, 1))
        ctx.enqueue_function[mt_complex_kernel](spec.unsafe_ptr(), y.unsafe_ptr(), Int32(pairs), Int32(nf),
                                                Int32(kk), Int32(req.f_lo), Int32(keep), Int32(NF),
                                                Float32(1.0 / dsqrt64(2.0)), sd, grid_dim=_grid(pairs), block_dim=_TPB)
        _give(ctx, y^, 2 * pairs, req.y, on_device, results, req.there & 2 != 0)
        if req.psd != 0:
            var pouts = S * nf
            var py = ctx.enqueue_create_buffer[DType.float32](max(pouts, 1))
            ctx.enqueue_function[mt_power_kernel](spec.unsafe_ptr(), py.unsafe_ptr(), Int32(pouts), Int32(nf),
                                                  Int32(req.f_lo), Int32(kk), Int32(keep), Int32(NF),
                                                  lam.unsafe_ptr(), two_over, sd, grid_dim=_grid(pouts),
                                                  block_dim=_TPB)
            _give(ctx, py^, pouts, req.psd, on_device, results)
    if req.output == MT_OUTPUT_FTEST:
        var outs = S * nf
        var u0 = ctx.enqueue_create_buffer[DType.float32](max(kk, 1))
        ctx.enqueue_function[mt_u0_kernel](Int32(kk), Int32(T), kd, tp, u0.unsafe_ptr(), grid_dim=_grid(kk),
                                           block_dim=_TPB)
        var y = ctx.enqueue_create_buffer[DType.float32](max(outs, 1))
        var amp = ctx.enqueue_create_buffer[DType.float32](max(2 * outs, 1))
        ctx.enqueue_function[mt_ftest_kernel](spec.unsafe_ptr(), y.unsafe_ptr(), amp.unsafe_ptr(), Int32(outs),
                                              Int32(nf), Int32(req.f_lo), Int32(kk), Int32(keep), u0.unsafe_ptr(),
                                              grid_dim=_grid(outs), block_dim=_TPB)
        _give(ctx, y^, outs, req.y, on_device, results, req.there & 2 != 0)
        _down(ctx, amp, 2 * outs, req.amp, req.there & 4 != 0)
        _ = u0^
        _ = amp^
    elif req.adaptive and (not complex_out or req.dk != 0):
        var per = mt_adaptive_ws_words(kk, nf, keep)
        var ws = ctx.enqueue_create_buffer[DType.float32](max(S * per, 1))
        var flags = ctx.enqueue_create_buffer[DType.int32](max(S, 1))
        # with output complex the estimate is a scratch (the weights are the result)
        var y = ctx.enqueue_create_buffer[DType.float32](max(S * nf, 1))
        ctx.enqueue_function[mt_adaptive_kernel](spec.unsafe_ptr(), y.unsafe_ptr(), Int32(S), Int32(nf),
                                                 Int32(req.f_lo), Int32(kk), Int32(keep), Int32(NF), lam.unsafe_ptr(),
                                                 rt.unsafe_ptr(), two_over,
                                                 mt_start_scale(lam32.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()),
                                                 Int32(req.max_iter), ws.unsafe_ptr(), Int32(per), sd,
                                                 flags.unsafe_ptr(), grid_dim=max(S, 1), block_dim=_ADAPT_TPB)
        var fl = List[Int32](length=max(S, 1), fill=Int32(0))
        ctx.enqueue_copy(dst_ptr=fl.unsafe_ptr(), src_buf=flags)
        if complex_out:
            var dwords = S * kk * nf
            var dkb = ctx.enqueue_create_buffer[DType.float32](max(dwords, 1))
            ctx.enqueue_function[mt_d_kernel](ws.unsafe_ptr(), Int32(per), dkb.unsafe_ptr(), Int32(dwords),
                                              Int32(kk), Int32(nf), grid_dim=_grid(dwords), block_dim=_TPB)
            _give(ctx, dkb^, dwords, req.dk, on_device, results)
            ctx.synchronize()
            _ = y^  # the kernel's scratch estimate, named past the wait
        else:
            _give(ctx, y^, S * nf, req.y, on_device, results, req.there & 2 != 0)
        ctx.synchronize()
        for s in range(S):  # the signals' warning flags (one pass, after the wait)
            if fl[s] != 0:
                req.warn |= MT_WARN_NOT_CONVERGED
                break
        _ = ws^
        _ = flags^
    elif not complex_out:
        var outs = S * nf
        var y = ctx.enqueue_create_buffer[DType.float32](max(outs, 1))
        ctx.enqueue_function[mt_power_kernel](spec.unsafe_ptr(), y.unsafe_ptr(), Int32(outs), Int32(nf),
                                              Int32(req.f_lo), Int32(kk), Int32(keep), Int32(NF), lam.unsafe_ptr(),
                                              two_over, sd, grid_dim=_grid(outs), block_dim=_TPB)
        _give(ctx, y^, outs, req.y, on_device, results, req.there & 2 != 0)
    # every buffer below was read by launches the downloads' waits drained. With `on_device` no download waited on
    # the power / complex / F-test paths (care-signal: the stages' buffers, and the host words lam32 / rt32 / kept32
    # the uploads read, were released with their launches still queued): one wait per call, never per stage
    if on_device:
        ctx.synchronize()
    _ = hold^
    _ = hold64^
    _ = tap^
    _ = rat^
    _ = x^
    _ = kept_d^
    _ = t32^
    _ = stats^
    _ = segs^
    _ = spec^
    _ = lam^
    _ = rt^
    _ = kept32^
    _ = len(lam32)  # the uploads' host words, named past the wait
    _ = len(rt32)
