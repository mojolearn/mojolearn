# SPDX-License-Identifier: Apache-2.0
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
                       one per (signal, frequency); mt_adaptive_kernel one thread per signal (serial by nature over
                       its iterations), its weights in a device workspace the launch sizes, never the thread's frame
No module state beyond the signal binding's context."""
from std.math import sqrt
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.hostptr import f32_ptr
from core.soft_f64 import sf64_to_f32
from core.d64_words import dw, dv, dadd
from core.transfer import transfer_upload_ptr, transfer_download_f32_into
from signal.design_words import DW
from signal.dpss import DPSS_NORM_L2
from signal.device.dpss_device import dpss_device_into
from signal.sig_body import SigPtr, PAD_NONE, SIG_DETREND_NONE, SIG_DETREND_CONSTANT, welch_stat_point, welch_seg_point
from signal.sig_plan import welch_centre, welch_sxx
from signal.multitaper import (
    MT_OUTPUT_COMPLEX, MT_WARN_NOT_CONVERGED, mt_adaptive_ws_words, mt_power_point, mt_complex_point,
    mt_adaptive_line, mt_ftest_point,
)
from signal.host.mt_host import MtRequest, MT_OUTPUT_FTEST, mt_select
from x_fft.fft_plan import FftPass
from x_fft.device.fft_device import fft_device_pass

comptime _TPB = 256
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
        t32[e] = sf64_to_f32(tap[Int(kept[i]) * tt + (e - i * tt)])


def mt_u0_kernel(kk: Int32, T: Int32, kept: _IP, tap: DW, u0: SigPtr):
    """U_k of the F-test: the taper's words added ascending in float64 words, rounded once (one thread per taper)."""
    var i = _tid()
    if i < Int(kk):
        var tt = Int(T)
        var row = tap + Int(kept[i]) * tt
        var s = UInt64(0)
        for t in range(tt):  # the taper's words, ascending
            s = dadd(s, row[t])
        u0[i] = sf64_to_f32(s)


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
        welch_seg_point(x, segs + (row - s) * tt, t32 + (row - s * k2) * tt, stats, s, 0, s, e - row * tt, tt, 1, tt,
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
                       lam: SigPtr, rt: SigPtr, two_over: Float32, max_iter: Int32, ws: SigPtr, per: Int32, sd: Float32,
                       flags: _IP):
    var s = _tid()
    if s < Int(S):
        var late = mt_adaptive_line(spec, y, s, Int(nf), Int(f_lo), Int(kk), Int(keep), Int(T), lam, rt, two_over,
                                    Int(max_iter), ws + s * Int(per), sd)
        flags[s] = Int32(1 if late else 0)


def _down(ctx: DeviceContext, buf: DeviceBuffer[DType.float32], n: Int, dst: MutPointer[Float32, MutUntrackedOrigin]
          ) raises:
    """`n` words down into the caller's words (waits inside); nothing for an empty output (no kept frequency)."""
    if n > 0:
        transfer_download_f32_into[_POOL](ctx, buf, n, dst)
    else:
        ctx.synchronize()


def _up32(ctx: DeviceContext, values: List[Float32]) raises -> DeviceBuffer[DType.float32]:
    var n = max(len(values), 1)
    var buf = ctx.enqueue_create_buffer[DType.float32](n)
    if len(values) > 0:
        ctx.enqueue_copy(dst_buf=buf, src_ptr=values.unsafe_ptr())
    return buf^


def mt_run_device(ctx: DeviceContext, mut req: MtRequest) raises:
    """psd_array_multitaper (power / complex) and the F-test on the device (module note)."""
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
    var x = transfer_upload_ptr[DType.float32](ctx, f32_ptr(req.x), S * T, S * T)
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
    var keep = T // 2 + 1
    var spec = ctx.enqueue_create_buffer[DType.float32](max(2 * rows * keep, 1))
    var hold = List[DeviceBuffer[DType.float32]]()
    if rows > 0:
        var dims = List[Int]()
        dims.append(rows)
        dims.append(T)
        fft_device_pass(ctx, segs.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), True, dims,
                        FftPass(1, T, keep, False, False, Float32(1), False), False, False, False,
                        spec.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), hold)
    var nf = req.nf
    var sd = req.sfreq_div
    var lam = _up32(ctx, lam32)
    var rt = _up32(ctx, rt32)
    if req.output == MT_OUTPUT_COMPLEX:
        var pairs = rows * nf
        var y = ctx.enqueue_create_buffer[DType.float32](max(2 * pairs, 1))
        ctx.enqueue_function[mt_complex_kernel](spec.unsafe_ptr(), y.unsafe_ptr(), Int32(pairs), Int32(nf),
                                                Int32(kk), Int32(req.f_lo), Int32(keep), Int32(T),
                                                Float32(1.0 / sqrt(2.0)), sd, grid_dim=_grid(pairs), block_dim=_TPB)
        _down(ctx, y, 2 * pairs, f32_ptr(req.y))
        _ = y^
    elif req.output == MT_OUTPUT_FTEST:
        var outs = S * nf
        var u0 = ctx.enqueue_create_buffer[DType.float32](max(kk, 1))
        ctx.enqueue_function[mt_u0_kernel](Int32(kk), Int32(T), kd, tp, u0.unsafe_ptr(), grid_dim=_grid(kk),
                                           block_dim=_TPB)
        var y = ctx.enqueue_create_buffer[DType.float32](max(outs, 1))
        var amp = ctx.enqueue_create_buffer[DType.float32](max(2 * outs, 1))
        ctx.enqueue_function[mt_ftest_kernel](spec.unsafe_ptr(), y.unsafe_ptr(), amp.unsafe_ptr(), Int32(outs),
                                              Int32(nf), Int32(req.f_lo), Int32(kk), Int32(keep), u0.unsafe_ptr(),
                                              grid_dim=_grid(outs), block_dim=_TPB)
        _down(ctx, y, outs, f32_ptr(req.y))
        _down(ctx, amp, 2 * outs, f32_ptr(req.amp))
        _ = u0^
        _ = y^
        _ = amp^
    elif req.adaptive:
        var per = mt_adaptive_ws_words(kk, nf)
        var ws = ctx.enqueue_create_buffer[DType.float32](max(S * per, 1))
        var flags = ctx.enqueue_create_buffer[DType.int32](max(S, 1))
        var y = ctx.enqueue_create_buffer[DType.float32](max(S * nf, 1))
        ctx.enqueue_function[mt_adaptive_kernel](spec.unsafe_ptr(), y.unsafe_ptr(), Int32(S), Int32(nf),
                                                 Int32(req.f_lo), Int32(kk), Int32(keep), Int32(T), lam.unsafe_ptr(),
                                                 rt.unsafe_ptr(), two_over, Int32(req.max_iter), ws.unsafe_ptr(),
                                                 Int32(per), sd, flags.unsafe_ptr(), grid_dim=_grid(S),
                                                 block_dim=_TPB)
        var fl = List[Int32](length=max(S, 1), fill=Int32(0))
        ctx.enqueue_copy(dst_ptr=fl.unsafe_ptr(), src_buf=flags)
        _down(ctx, y, S * nf, f32_ptr(req.y))
        ctx.synchronize()
        for s in range(S):  # the signals' warning flags (one pass, after the wait)
            if fl[s] != 0:
                req.warn |= MT_WARN_NOT_CONVERGED
                break
        _ = ws^
        _ = flags^
        _ = y^
    else:
        var outs = S * nf
        var y = ctx.enqueue_create_buffer[DType.float32](max(outs, 1))
        ctx.enqueue_function[mt_power_kernel](spec.unsafe_ptr(), y.unsafe_ptr(), Int32(outs), Int32(nf),
                                              Int32(req.f_lo), Int32(kk), Int32(keep), Int32(T), lam.unsafe_ptr(),
                                              two_over, sd, grid_dim=_grid(outs), block_dim=_TPB)
        _down(ctx, y, outs, f32_ptr(req.y))
        _ = y^
    # every buffer below was read by launches the downloads' waits drained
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
