# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The cross-spectral, time-frequency, jackknife and covariance functions on a GPU column (lane new-csp, 2026-12-06):
the request of signal/cross_entry.mojo, decoded there; the tapered spectra and the PSD from NEW-SIGNAL's
`mt_run_device` (called, never copied); every unit of signal/mt_cross.mojo one device thread (the host column,
signal/host/cross_entry_host.mojo, runs the same units); the covariances from signal/device/csp_device.mojo. On the
signal family's process context, under the call's device-work lock (taken once per call by core/function_call.mojo).

WHAT CROSSES THE BUS: the multitaper runner keeps its spectra (and the PSD, the adaptive weights) on the device
(`mt_run_device_kept`, audit-new-csp: the lane's form brought them down and up again); the TFR's wavelets (designed
from the parameters only, signal/mt_cross.mojo `tfr_wavelets`) go up once; each result comes down once. No state of
its own."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.neural_context import process_ctx
from core.hostptr import f32_ptr
from core.transfer import transfer_upload_ptr
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from x_prep.common import FP
from core.tails64 import student_ppf  # lane w530-t2: the one tail body (was mcrisk/copula.mojo t_ppf's float32 bisection)
from statespace.arith import s_atan2
from signal.multitaper import MT_OUTPUT_POWER, MT_OUTPUT_COMPLEX
from signal.device.mt_device import mt_run_device_kept
from signal.mt_cross import (
    csd_cell, csd_cell_adaptive, coherence_cell, tfr_conv, tfr_power_cell, tfr_avg_cell, jackknife_cell, jackknife_ci, tfr_wavelets,
    TFR_COMPLEX, TFR_PHASE, TFR_POWER, TFR_AVG_POWER, TFR_ITC, TFR_AVG_POWER_ITC,
)
from signal.cross_entry import (
    CrossWords, CrossCall, cross_layout_check, cross_csd_decode, cross_tfr_decode, cross_jackknife_decode,
    cross_covariances_decode, cross_window, cross_mt_request, cross_lambdas, cross_finish, tfr_times_out,
    tfr_time_index, tfr_result_words, tfr_result_elements, cross_size, CROSS_SIZE_OP, CROSS_OP_CSD, CROSS_OP_COHERENCE, CROSS_OP_TFR, CROSS_OP_JACKKNIFE,
)
from signal.device.csp_device import csp_covariances_device

#: the signal binding's context slot (signal/device/sig_device.mojo `_SIG_DEVCTX_SLOT`, the same name)
comptime _CROSS_DEVCTX_SLOT = (
    "MojolearnXSignalContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnXSignalContextFastV1"
)
comptime _TPB = 256


@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _grid(total: Int) -> Int:
    return max((total + _TPB - 1) // _TPB, 1)


def csd_kernel(y: FP, lam: FP, dst: FP, cells: Int32, epochs: Int32, ch: Int32, kk: Int32, nf: Int32, scale: Float32):
    var w = _tid()
    if w < Int(cells):
        var c = Int(ch)
        var fo = w // (c * c)
        var ij = w - fo * c * c
        var i = ij // c
        var z = csd_cell(y, lam, Int(epochs), c, Int(kk), Int(nf), fo, i, ij - i * c, scale)
        dst[2 * w] = z[0]
        dst[2 * w + 1] = z[1]


def csd_adaptive_kernel(y: FP, dk: FP, dst: FP, cells: Int32, epochs: Int32, ch: Int32, kk: Int32, nf: Int32,
                        scale: Float32):
    var w = _tid()
    if w < Int(cells):
        var c = Int(ch)
        var fo = w // (c * c)
        var ij = w - fo * c * c
        var i = ij // c
        var z = csd_cell_adaptive(y, dk, Int(epochs), c, Int(kk), Int(nf), fo, i, ij - i * c, scale)
        dst[2 * w] = z[0]
        dst[2 * w + 1] = z[1]


def split_kernel(pairs: FP, re: FP, im: FP, cells: Int32):
    var w = _tid()
    if w < Int(cells):
        re[w] = pairs[2 * w]
        im[w] = pairs[2 * w + 1]


def coherence_kernel(csd: FP, dst: FP, cells: Int32, ch: Int32):
    var w = _tid()
    if w < Int(cells):
        var c = Int(ch)
        var fo = w // (c * c)
        var ij = w - fo * c * c
        var i = ij // c
        dst[w] = coherence_cell(csd, c, fo, i, ij - i * c)


def tfr_power_kernel(x: FP, dst: FP, wv: FP, wo: FP, wl: FP, cells: Int32, nf: Int32, t: Int32, tout: Int32,
                     decim: Int32, tapers: Int32):
    var w = _tid()
    if w < Int(cells):
        var per = Int(nf) * Int(tout)
        var s = w // per
        var ft = w - s * per
        var fo = ft // Int(tout)
        dst[w] = tfr_power_cell(x, s, Int(t), wv, wo, wl, Int(nf), Int(tapers), fo,
                                tfr_time_index(ft - fo * Int(tout), Int(t), Int(decim)))


def tfr_avg_kernel(x: FP, dst: FP, wv: FP, wo: FP, wl: FP, cells: Int32, nf: Int32, t: Int32, tout: Int32,
                   decim: Int32, tapers: Int32, ch: Int32, epochs: Int32, output: Int32):
    var w = _tid()
    if w < Int(cells):
        var per = Int(nf) * Int(tout)
        var cc = w // per
        var ft = w - cc * per
        var fo = ft // Int(tout)
        var z = tfr_avg_cell(x, cc, Int(ch), Int(epochs), Int(t), wv, wo, wl, Int(nf), Int(tapers), fo,
                             tfr_time_index(ft - fo * Int(tout), Int(t), Int(decim)), Int(output))
        if Int(output) == TFR_AVG_POWER:
            dst[w] = z[0]
        elif Int(output) == TFR_ITC:
            dst[w] = z[1]
        else:
            dst[2 * w] = z[0]
            dst[2 * w + 1] = z[1]


def tfr_cplx_kernel(x: FP, dst: FP, wv: FP, wo: FP, wl: FP, cells: Int32, nf: Int32, t: Int32, tout: Int32,
                    decim: Int32, tapers: Int32, output: Int32):
    var w = _tid()
    if w < Int(cells):
        var per = Int(tapers) * Int(nf) * Int(tout)
        var s = w // per
        var mft = w - s * per
        var m = mft // (Int(nf) * Int(tout))
        var ft = mft - m * Int(nf) * Int(tout)
        var fo = ft // Int(tout)
        var z = tfr_conv(x, s, Int(t), wv, Int(wo[m * Int(nf) + fo]), Int(wl[fo]),
                         tfr_time_index(ft - fo * Int(tout), Int(t), Int(decim)))
        if Int(output) == TFR_COMPLEX:
            dst[2 * w] = z[0]
            dst[2 * w + 1] = z[1]
        else:
            dst[w] = s_atan2(z[1], z[0])


def jackknife_kernel(y: FP, lam: FP, psd: FP, jv: FP, lo: FP, hi: FP, cells: Int32, kk: Int32, nf: Int32, q: Float32):
    var w = _tid()
    if w < Int(cells):
        var s = w // Int(nf)
        var v = jackknife_cell(y, lam, s, Int(kk), Int(nf), w - s * Int(nf))
        jv[w] = v
        lo[w] = jackknife_ci(psd[w], v, q, False)
        hi[w] = jackknife_ci(psd[w], v, q, True)


def _up(ctx: DeviceContext, values: List[Float32]) raises -> DeviceBuffer[DType.float32]:
    var buf = ctx.enqueue_create_buffer[DType.float32](max(len(values), 1))
    if len(values) > 0:
        ctx.enqueue_copy(dst_buf=buf, src_ptr=values.unsafe_ptr())
    return buf^


def _down(ctx: DeviceContext, buf: DeviceBuffer[DType.float32], n: Int, dst: Int) raises:
    if n > 0:
        ctx.enqueue_copy(dst_ptr=f32_ptr(dst), src_buf=buf)
    ctx.synchronize()


def cross_csd_device(ctx: DeviceContext, c: CrossCall, result: Int) raises:
    var held = List[Float32]()
    var x = cross_window(c, held)
    var signals = c.epochs * c.channels
    var kmax = c.plan.kmax
    var nf = c.plan.nf
    var rt = List[Float64](length=max(kmax, 1), fill=0.0)
    # the spectra (and the adaptive weights) stay on the device (AUDIT FIX, audit-new-csp: they came down and went up)
    var r = cross_mt_request(c, x, signals, MT_OUTPUT_COMPLEX, False, 0, Int(rt.unsafe_ptr()))
    if c.adaptive:
        r.dk = 1  # a marker: the weights are kept on the device (never read as an address)
    var kept = List[DeviceBuffer[DType.float32]]()
    mt_run_device_kept(ctx, r, True, kept)
    var kk = r.kk
    var adaptive = r.adaptive and len(kept) > 1
    var lam = List[Float32]()
    var total = cross_lambdas(rt, kk, lam)
    var scale = Float32(2.0 / (total * c.sfreq * Float64(c.epochs)))
    var ascale = Float32(1.0 / (c.sfreq * Float64(c.epochs)))
    var ch = c.channels
    var cells = nf * ch * ch
    var dl = _up(ctx, lam)
    var dcsd = ctx.enqueue_create_buffer[DType.float32](max(2 * cells, 1))
    if adaptive:
        # two elements of one list in one launch read as the same value to the aliasing check: addresses first
        var y_p = FP(unsafe_from_address=Int(kept[0].unsafe_ptr()))
        var dk_p = FP(unsafe_from_address=Int(kept[1].unsafe_ptr()))
        ctx.enqueue_function[csd_adaptive_kernel](y_p, dk_p, dcsd.unsafe_ptr(),
                                                  Int32(cells), Int32(c.epochs), Int32(ch), Int32(kk), Int32(nf),
                                                  ascale, grid_dim=_grid(cells), block_dim=_TPB)
    else:
        ctx.enqueue_function[csd_kernel](kept[0].unsafe_ptr(), dl.unsafe_ptr(), dcsd.unsafe_ptr(), Int32(cells),
                                         Int32(c.epochs), Int32(ch), Int32(kk), Int32(nf), scale,
                                         grid_dim=_grid(cells), block_dim=_TPB)
    if c.op == CROSS_OP_CSD:
        # the interleaved pairs split into the caller's real and imaginary words (one launch, one download each)
        var dre = ctx.enqueue_create_buffer[DType.float32](max(cells, 1))
        var dim = ctx.enqueue_create_buffer[DType.float32](max(cells, 1))
        ctx.enqueue_function[split_kernel](dcsd.unsafe_ptr(), dre.unsafe_ptr(), dim.unsafe_ptr(), Int32(cells),
                                           grid_dim=_grid(cells), block_dim=_TPB)
        _down(ctx, dre, cells, c.out)
        _down(ctx, dim, cells, c.out_im)
        _ = dre^
        _ = dim^
    else:
        var dcoh = ctx.enqueue_create_buffer[DType.float32](max(cells, 1))
        ctx.enqueue_function[coherence_kernel](dcsd.unsafe_ptr(), dcoh.unsafe_ptr(), Int32(cells), Int32(ch),
                                               grid_dim=_grid(cells), block_dim=_TPB)
        _down(ctx, dcoh, cells, c.out)
        _ = dcoh^
    cross_finish(c, kk, r.warn, result)
    _ = kept^
    _ = dl^
    _ = dcsd^
    _ = len(held)
    _ = len(rt)
    _ = len(lam)


def cross_tfr_device(ctx: DeviceContext, c: CrossCall) raises:
    var wv = tfr_wavelets(c.sfreq, c.freqs, c.n_cycles, c.time_bandwidth, c.zero_mean, c.n_times, c.use_fft)
    var words = tfr_result_words(c, wv.tapers)
    var elements = tfr_result_elements(c, wv.tapers)
    if c.capacity < elements:
        raise Error("RuntimeError: signal cross entry: the result needs " + String(elements) + " elements, the buffer "
                    + "holds " + String(c.capacity))
    var nf = len(c.freqs)
    var t = c.n_times
    var tout = tfr_times_out(t, c.decim)
    var signals = c.epochs * c.channels
    var dx = transfer_upload_ptr[DType.float32](ctx, f32_ptr(c.x), signals * t, signals * t)
    var dwv = _up(ctx, wv.words)
    var dwo = _up(ctx, wv.offset)
    var dwl = _up(ctx, wv.length)
    var dd = ctx.enqueue_create_buffer[DType.float32](max(words, 1))
    var output = c.output
    if output == TFR_POWER:
        var cells = signals * nf * tout
        ctx.enqueue_function[tfr_power_kernel](dx.unsafe_ptr(), dd.unsafe_ptr(), dwv.unsafe_ptr(), dwo.unsafe_ptr(),
                                               dwl.unsafe_ptr(), Int32(cells), Int32(nf), Int32(t), Int32(tout),
                                               Int32(c.decim), Int32(wv.tapers), grid_dim=_grid(cells),
                                               block_dim=_TPB)
    elif output == TFR_AVG_POWER or output == TFR_ITC or output == TFR_AVG_POWER_ITC:
        var cells = c.channels * nf * tout
        ctx.enqueue_function[tfr_avg_kernel](dx.unsafe_ptr(), dd.unsafe_ptr(), dwv.unsafe_ptr(), dwo.unsafe_ptr(),
                                             dwl.unsafe_ptr(), Int32(cells), Int32(nf), Int32(t), Int32(tout),
                                             Int32(c.decim), Int32(wv.tapers), Int32(c.channels), Int32(c.epochs),
                                             Int32(output), grid_dim=_grid(cells), block_dim=_TPB)
    else:
        var cells = signals * wv.tapers * nf * tout
        ctx.enqueue_function[tfr_cplx_kernel](dx.unsafe_ptr(), dd.unsafe_ptr(), dwv.unsafe_ptr(), dwo.unsafe_ptr(),
                                              dwl.unsafe_ptr(), Int32(cells), Int32(nf), Int32(t), Int32(tout),
                                              Int32(c.decim), Int32(wv.tapers), Int32(output), grid_dim=_grid(cells),
                                              block_dim=_TPB)
    _down(ctx, dd, words, c.out)
    _ = dx^
    _ = dwv^
    _ = dwo^
    _ = dwl^
    _ = dd^
    _ = len(wv.words)


def cross_jackknife_device(ctx: DeviceContext, c: CrossCall, result: Int) raises:
    var signals = c.epochs
    var kmax = c.plan.kmax
    var nf = c.plan.nf
    var rt = List[Float64](length=max(kmax, 1), fill=0.0)
    # ONE run, the spectra and the PSD kept on the device (AUDIT FIX, audit-new-csp: two runs, the spectra and the
    # PSD down and up again)
    var rp = cross_mt_request(c, c.x, signals, MT_OUTPUT_COMPLEX, False, 0, Int(rt.unsafe_ptr()))
    rp.psd = 1  # a marker: the PSD is kept on the device (never read as an address)
    rp.sfreq_div = Float32(c.sfreq) if c.full else Float32(0)
    var kept = List[DeviceBuffer[DType.float32]]()
    mt_run_device_kept(ctx, rp, True, kept)
    var kk = rp.kk
    if kk < 2:
        raise Error("ValueError: multitaper_jackknife: the jackknife needs at least two tapers, got " + String(kk)
                    + " (raise bandwidth or set low_bias=False)")
    var lam = List[Float32]()
    _ = cross_lambdas(rt, kk, lam)
    # the upper alpha/2 point as minus the lower one (Student is symmetric): the tail probability is never formed as
    # 1 - alpha/2; once per call, rounded once to float32
    var q = Float32(-student_ppf(c.alpha / 2.0, Float64(kk - 1)))
    var cells = signals * nf
    var dl = _up(ctx, lam)
    var djv = ctx.enqueue_create_buffer[DType.float32](max(cells, 1))
    var dlo = ctx.enqueue_create_buffer[DType.float32](max(cells, 1))
    var dhi = ctx.enqueue_create_buffer[DType.float32](max(cells, 1))
    # two elements of one list in one launch read as the same value to the aliasing check: addresses first
    var y_p = FP(unsafe_from_address=Int(kept[0].unsafe_ptr()))
    var psd_p = FP(unsafe_from_address=Int(kept[1].unsafe_ptr()))
    ctx.enqueue_function[jackknife_kernel](y_p, dl.unsafe_ptr(), psd_p,
                                           djv.unsafe_ptr(), dlo.unsafe_ptr(), dhi.unsafe_ptr(), Int32(cells),
                                           Int32(kk), Int32(nf), q, grid_dim=_grid(cells), block_dim=_TPB)
    _down(ctx, kept[1], cells, c.out)
    _down(ctx, djv, cells, c.out2)
    _down(ctx, dlo, cells, c.out3)
    _down(ctx, dhi, cells, c.out4)
    cross_finish(c, kk, rp.warn, result)
    _ = kept^
    _ = dl^
    _ = djv^
    _ = dlo^
    _ = dhi^
    _ = len(rt)
    _ = len(lam)


def signal_cross_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if operation >= CROSS_SIZE_OP:
            # the size call reads words only: no context, no device work
            cross_size(operation - CROSS_SIZE_OP, aa, na, pp, np, ff, nf)
            return 0
        cross_layout_check(operation, aa, na, pp, np, ff, nf, result)
        var w = CrossWords(aa, pp, ff)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        var ctx = process_ctx[_CROSS_DEVCTX_SLOT]()
        if operation == CROSS_OP_CSD or operation == CROSS_OP_COHERENCE:
            cross_csd_device(ctx, cross_csd_decode(operation, w), result)
        elif operation == CROSS_OP_TFR:
            cross_tfr_device(ctx, cross_tfr_decode(w))
        elif operation == CROSS_OP_JACKKNIFE:
            cross_jackknife_device(ctx, cross_jackknife_decode(w), result)
        else:
            var c = cross_covariances_decode(w)
            csp_covariances_device(ctx, c.x, c.epochs, c.channels, c.n_times, c.estimator, c.out)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
