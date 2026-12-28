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
from the parameters only, signal/mt_cross.mojo `tfr_wavelets`) go up once; each result comes down once. An X the caller
lent on the device (lane w910) is read where it lies and each result stays there, a field of the RESULT minted here
(signal/estimate_lent.mojo): nothing of the data crosses. No state of its own."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.neural_context import process_ctx
from core.device_lent import device_view, device_words_copy
from core.device_write import on_device
from core.fn_entry_kit import FN_C64, FN_F32
from core.hostptr import f32_ptr
from core.session_queue import SIGNAL_CTX_SLOT
from core.transfer import transfer_upload_ptr
from signal.estimate_lent import EstimateLent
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
    cross_covariances_decode, cross_covariances_told, cross_window, cross_mt_request, cross_lambdas, cross_finish, tfr_times_out,
    tfr_time_index, tfr_result_words, tfr_result_elements, cross_size, CROSS_SIZE_OP, CROSS_OP_CSD, CROSS_OP_COHERENCE, CROSS_OP_TFR, CROSS_OP_JACKKNIFE,
    CROSS_DTYPE,
)
from signal.device.csp_device import csp_covariances_device
from core.result_array import ResultArray
from core.result_store import result_mint

comptime _TPB = 256


from core.launch_words import launch_tid as _tid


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
        dst[unsafe_offset=2 * w] = z[0]
        dst[unsafe_offset=2 * w + 1] = z[1]


def csd_adaptive_kernel(y: FP, dk: FP, dst: FP, cells: Int32, epochs: Int32, ch: Int32, kk: Int32, nf: Int32,
                        scale: Float32):
    var w = _tid()
    if w < Int(cells):
        var c = Int(ch)
        var fo = w // (c * c)
        var ij = w - fo * c * c
        var i = ij // c
        var z = csd_cell_adaptive(y, dk, Int(epochs), c, Int(kk), Int(nf), fo, i, ij - i * c, scale)
        dst[unsafe_offset=2 * w] = z[0]
        dst[unsafe_offset=2 * w + 1] = z[1]


def split_kernel(pairs: FP, re: FP, im: FP, cells: Int32):
    var w = _tid()
    if w < Int(cells):
        re[unsafe_offset=w] = pairs[unsafe_offset=2 * w]
        im[unsafe_offset=w] = pairs[unsafe_offset=2 * w + 1]


def coherence_kernel(csd: FP, dst: FP, cells: Int32, ch: Int32):
    var w = _tid()
    if w < Int(cells):
        var c = Int(ch)
        var fo = w // (c * c)
        var ij = w - fo * c * c
        var i = ij // c
        dst[unsafe_offset=w] = coherence_cell(csd, c, fo, i, ij - i * c)


def tfr_power_kernel(x: FP, dst: FP, wv: FP, wo: FP, wl: FP, cells: Int32, nf: Int32, t: Int32, tout: Int32,
                     decim: Int32, tapers: Int32):
    var w = _tid()
    if w < Int(cells):
        var per = Int(nf) * Int(tout)
        var s = w // per
        var ft = w - s * per
        var fo = ft // Int(tout)
        dst[unsafe_offset=w] = tfr_power_cell(x, s, Int(t), wv, wo, wl, Int(nf), Int(tapers), fo,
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
            dst[unsafe_offset=w] = z[0]
        elif Int(output) == TFR_ITC:
            dst[unsafe_offset=w] = z[1]
        else:
            dst[unsafe_offset=2 * w] = z[0]
            dst[unsafe_offset=2 * w + 1] = z[1]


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
        var z = tfr_conv(x, s, Int(t), wv, Int(wo[unsafe_offset=m * Int(nf) + fo]), Int(wl[unsafe_offset=fo]),
                         tfr_time_index(ft - fo * Int(tout), Int(t), Int(decim)))
        if Int(output) == TFR_COMPLEX:
            dst[unsafe_offset=2 * w] = z[0]
            dst[unsafe_offset=2 * w + 1] = z[1]
        else:
            dst[unsafe_offset=w] = s_atan2(z[1], z[0])


def jackknife_kernel(y: FP, lam: FP, psd: FP, jv: FP, lo: FP, hi: FP, cells: Int32, kk: Int32, nf: Int32, q: Float32):
    var w = _tid()
    if w < Int(cells):
        var s = w // Int(nf)
        var v = jackknife_cell(y, lam, s, Int(kk), Int(nf), w - s * Int(nf))
        jv[unsafe_offset=w] = v
        lo[unsafe_offset=w] = jackknife_ci(psd[unsafe_offset=w], v, q, False)
        hi[unsafe_offset=w] = jackknife_ci(psd[unsafe_offset=w], v, q, True)


def _up(ctx: DeviceContext, values: List[Float32]) raises -> DeviceBuffer[DType.float32]:
    var buf = ctx.enqueue_create_buffer[DType.float32](max(len(values), 1))
    if len(values) > 0:
        ctx.enqueue_copy(dst_buf=buf, src_ptr=values.unsafe_ptr())
    return buf^


def _down(ctx: DeviceContext, buf: DeviceBuffer[DType.float32], n: Int, dst: Int, stays: Bool) raises:
    """A result's n words into the caller's, or (`stays`) into the answer's own device memory at `dst`, published. Waits."""
    if n > 0 and stays:
        device_words_copy(ctx, dst, Int(buf.unsafe_ptr()), n)
        return
    if n > 0:
        ctx.enqueue_copy(dst_ptr=f32_ptr(dst), src_buf=buf)
    ctx.synchronize()


def window_kernel(x: FP, dst: FP, words: Int32, t: Int32, stride: Int32, first: Int32):
    """`cross_window`'s copy of an X on the device: sample w mod t of signal w div t, one thread a word."""
    var w = _tid()
    if w < Int(words):
        var s = w // Int(t)
        dst[unsafe_offset=w] = x[unsafe_offset=s * Int(stride) + Int(first) + (w - s * Int(t))]


def _window_there(ctx: DeviceContext, c: CrossCall, mut held: List[DeviceBuffer[DType.float32]]) raises -> Int:
    """`cross_window` of an X on the device: its own address when the window is the whole record, else a device copy of each
    signal's kept run, which `held` keeps through the run."""
    if c.first == 0 and c.n_times == c.record_times:
        return c.x
    var words = c.epochs * c.channels * c.n_times
    var kept = ctx.enqueue_create_buffer[DType.float32](max(words, 1))
    ctx.enqueue_function[window_kernel](FP(unsafe_from_address=c.x), kept.unsafe_ptr(), Int32(words), Int32(c.n_times),
                                        Int32(c.record_times), Int32(c.first), grid_dim=_grid(words), block_dim=_TPB)
    var at = Int(kept.unsafe_ptr())
    held.append(kept^)
    return at


def cross_csd_device(ctx: DeviceContext, c: CrossCall, result: Int) raises:
    var held = List[Float32]()
    var held_there = List[DeviceBuffer[DType.float32]]()
    var x = _window_there(ctx, c, held_there) if c.there & 1 != 0 else cross_window(c, held)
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
        _down(ctx, dre, cells, c.out, c.there & 2 != 0)
        _down(ctx, dim, cells, c.out_im, c.there & 4 != 0)
        _ = dre^
        _ = dim^
    else:
        var dcoh = ctx.enqueue_create_buffer[DType.float32](max(cells, 1))
        ctx.enqueue_function[coherence_kernel](dcsd.unsafe_ptr(), dcoh.unsafe_ptr(), Int32(cells), Int32(ch),
                                               grid_dim=_grid(cells), block_dim=_TPB)
        _down(ctx, dcoh, cells, c.out, c.there & 2 != 0)
        _ = dcoh^
    cross_finish(c, kk, r.warn, result)
    _ = kept^
    _ = dl^
    _ = dcsd^
    _ = len(held)
    _ = held_there^
    _ = len(rt)
    _ = len(lam)


def _signals(ctx: DeviceContext, c: CrossCall, n: Int) raises -> DeviceBuffer[DType.float32]:
    """X's n words on the device: the lent words themselves (read, never written), or the one upload."""
    if c.there & 1 != 0:
        return device_view[DType.float32](ctx, c.x, n)
    return transfer_upload_ptr[DType.float32](ctx, f32_ptr(c.x), n, n)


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
    var dx = _signals(ctx, c, signals * t)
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
    _down(ctx, dd, words, c.out, c.there & 2 != 0)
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
    _down(ctx, kept[1], cells, c.out, c.there & 2 != 0)
    _down(ctx, djv, cells, c.out2, c.there & 4 != 0)
    _down(ctx, dlo, cells, c.out3, c.there & 8 != 0)
    _down(ctx, dhi, cells, c.out4, c.there & 16 != 0)
    cross_finish(c, kk, rp.warn, result)
    _ = kept^
    _ = dl^
    _ = djv^
    _ = dlo^
    _ = dhi^
    _ = len(rt)
    _ = len(lam)


def _tfr_answer(mut c: CrossCall, mut answers: EstimateLent) raises:
    """tfr_array_multitaper's one answer, under the name its output has (core/schema/functions/signal_cross.json)."""
    var nf = len(c.freqs)
    var tout = tfr_times_out(c.n_times, c.decim)
    if c.output == TFR_POWER:
        c.out = answers.stay(c.out, "power", FN_F32, [c.epochs, c.channels, nf, tout], 2, c.there)
        return
    var averaged: List[Int] = [c.channels, nf, tout]
    if c.output == TFR_AVG_POWER:
        c.out = answers.stay(c.out, "avg_power", FN_F32, averaged, 2, c.there)
    elif c.output == TFR_ITC:
        c.out = answers.stay(c.out, "itc", FN_F32, averaged, 2, c.there)
    elif c.output == TFR_AVG_POWER_ITC:
        c.out = answers.stay(c.out, "avg_power_itc", FN_C64, averaged, 2, c.there)
    else:
        var tapers = Int(c.time_bandwidth - 1.0)  # (the size call's m)
        var each: List[Int] = [c.epochs, c.channels, tapers, nf, tout]
        if c.output == TFR_COMPLEX:
            c.out = answers.stay(c.out, "complex", FN_C64, each, 2, c.there)
        else:
            c.out = answers.stay(c.out, "phase", FN_F32, each, 2, c.there)


def _cross_lent(ctx: DeviceContext, operation: Int, w: CrossWords, result: Int) raises -> Int:
    """One operation given X on the device: decoded as any call, its outputs without a buffer made on the device, the same
    run. The RESULT's handle."""
    var answers = EstimateLent()
    if operation == CROSS_OP_TFR:
        var c = cross_tfr_decode(w)
        c.there = 1
        _tfr_answer(c, answers)
        cross_tfr_device(ctx, c)
    elif operation == CROSS_OP_JACKKNIFE:
        var c = cross_jackknife_decode(w)
        c.there = 1
        var each: List[Int] = [c.epochs, c.plan.nf]
        c.out = answers.stay(c.out, "psd", FN_F32, each, 2, c.there)
        c.out2 = answers.stay(c.out2, "variance", FN_F32, each, 4, c.there)
        c.out3 = answers.stay(c.out3, "lower", FN_F32, each, 8, c.there)
        c.out4 = answers.stay(c.out4, "upper", FN_F32, each, 16, c.there)
        if c.freqs_out == 0:
            answers.values(0, "freqs", c.plan.freqs)
        cross_jackknife_device(ctx, c, result)
    elif operation == CROSS_OP_CSD or operation == CROSS_OP_COHERENCE:
        var c = cross_csd_decode(operation, w)
        c.there = 1
        var each: List[Int] = [c.plan.nf, c.channels, c.channels]
        if operation == CROSS_OP_CSD:
            c.out = answers.stay(c.out, "csd_real", FN_F32, each, 2, c.there)
            c.out_im = answers.stay(c.out_im, "csd_imag", FN_F32, each, 4, c.there)
        else:
            c.out = answers.stay(c.out, "coherence", FN_F32, each, 2, c.there)
        if c.freqs_out == 0:
            answers.values(0, "freqs", c.plan.freqs)
        cross_csd_device(ctx, c, result)
    else:
        var c = cross_covariances_decode(w)
        c.there = 1
        c.out = answers.stay(c.out, "covmats", FN_F32, [c.epochs, c.channels, c.channels], 2, c.there)
        cross_covariances_told(csp_covariances_device(ctx, c.x, c.epochs, c.channels, c.n_times, c.estimator, c.out, c.there),
                               answers.fields)
    return answers.mint()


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
        var ctx = process_ctx[SIGNAL_CTX_SLOT]()
        if on_device(w.q[unsafe_offset=CROSS_DTYPE]) and w.a[unsafe_offset=0] != 0:
            var handle = _cross_lent(ctx, operation, w, result)
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = handle
        elif operation == CROSS_OP_CSD or operation == CROSS_OP_COHERENCE:
            cross_csd_device(ctx, cross_csd_decode(operation, w), result)
        elif operation == CROSS_OP_TFR:
            cross_tfr_device(ctx, cross_tfr_decode(w))
        elif operation == CROSS_OP_JACKKNIFE:
            cross_jackknife_device(ctx, cross_jackknife_decode(w), result)
        else:
            var c = cross_covariances_decode(w)
            var fields = List[ResultArray]()
            cross_covariances_told(csp_covariances_device(ctx, c.x, c.epochs, c.channels, c.n_times, c.estimator, c.out),
                                   fields)
            if len(fields) > 0:
                MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = result_mint(-1, fields^)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
