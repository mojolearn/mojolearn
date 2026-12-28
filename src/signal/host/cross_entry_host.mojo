# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The cross-spectral, time-frequency, jackknife and covariance functions on the host column (lane new-csp,
2026-12-06): the request of signal/cross_entry.mojo, decoded there; the tapered spectra and the PSD from NEW-SIGNAL's
`mt_run_host` (called, never copied); the units of signal/mt_cross.mojo across the host cores (`host_parallelize`,
CROSS_HOST_CHUNK words a task), the same units the device launches (signal/device/cross_entry_device.mojo); the
covariances from signal/host/csp_host.mojo. No accelerator import; no state (the C library's CPU column compiles it:
core/function_rows_new_csp.mojo)."""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.host_parallel import host_parallelize
from x_prep.common import FP
from core.tails64 import student_ppf  # lane w530-t2: the one tail body (was mcrisk/copula.mojo t_ppf's float32 bisection)
from statespace.arith import s_atan2
from signal.multitaper import MT_OUTPUT_POWER, MT_OUTPUT_COMPLEX
from signal.host.mt_host import mt_run_host
from signal.mt_cross import (
    csd_cell, csd_cell_adaptive, coherence_cell, tfr_conv, tfr_power_cell, tfr_avg_cell, jackknife_cell, jackknife_ci, tfr_wavelets,
    TfrWavelets, TFR_COMPLEX, TFR_PHASE, TFR_POWER, TFR_AVG_POWER, TFR_ITC, TFR_AVG_POWER_ITC,
)
from signal.cross_entry import (
    CrossWords, CrossCall, cross_layout_check, cross_csd_decode, cross_tfr_decode, cross_jackknife_decode,
    cross_covariances_decode, cross_covariances_told, cross_window, cross_mt_request, cross_lambdas, cross_finish, tfr_times_out, tfr_time_index,
    tfr_result_words, tfr_result_elements, cross_size, CROSS_SIZE_OP, CROSS_OP_CSD, CROSS_OP_COHERENCE, CROSS_OP_TFR, CROSS_OP_JACKKNIFE, CROSS_OP_COVARIANCES,
)
from signal.host.csp_host import csp_covariances_host
from core.result_array import ResultArray
from core.result_store import result_mint

#: output words per host task
comptime CROSS_HOST_CHUNK = 256


@always_inline
def _tasks(units: Int) -> Int:
    return max((units + CROSS_HOST_CHUNK - 1) // CROSS_HOST_CHUNK, 0)


@always_inline
def _fp(values: List[Float32]) -> FP:
    return FP(unsafe_from_address=Int(values.unsafe_ptr()))


def cross_csd_host(c: CrossCall, result: Int) raises:
    """csd_array_multitaper / coherence_multitaper (signal/mt_cross.mojo module note)."""
    var held = List[Float32]()
    var x = cross_window(c, held)
    var signals = c.epochs * c.channels
    var kmax = c.plan.kmax
    var nf = c.plan.nf
    var spec = List[Float32](length=max(2 * signals * kmax * nf, 1), fill=Float32(0))
    var rt = List[Float64](length=max(kmax, 1), fill=0.0)
    var dkw = List[Float32](length=max(signals * kmax * nf, 1) if c.adaptive else 1, fill=Float32(0))
    var r = cross_mt_request(c, x, signals, MT_OUTPUT_COMPLEX, False, Int(spec.unsafe_ptr()), Int(rt.unsafe_ptr()))
    if c.adaptive:
        r.dk = Int(dkw.unsafe_ptr())
    mt_run_host(r)
    var kk = r.kk
    # the runner keeps adaptive only with 3 tapers or more (MNE's rule, with its warning bit)
    var adaptive = r.adaptive
    var lam = List[Float32]()
    var total = cross_lambdas(rt, kk, lam)
    var scale = Float32(2.0 / (total * c.sfreq * Float64(c.epochs)))
    var ascale = Float32(1.0 / (c.sfreq * Float64(c.epochs)))
    var dp = _fp(dkw)
    var ch = c.channels
    var cells = nf * ch * ch
    # the CSD straight into the caller's real and imaginary words; the coherence reads it (interleaved) from a
    # scratch of its own
    var csd = List[Float32](length=max(2 * cells, 1) if c.op == CROSS_OP_COHERENCE else 1, fill=Float32(0))
    var yp = _fp(spec)
    var lp = _fp(lam)
    var into_caller = c.op == CROSS_OP_CSD
    var re_p = FP(unsafe_from_address=c.out) if into_caller else _fp(csd)
    var im_p = FP(unsafe_from_address=c.out_im) if into_caller else _fp(csd)
    var epochs = c.epochs

    def csd_task(q: Int) {imm yp, imm lp, imm dp, imm re_p, imm im_p, imm into_caller, imm epochs, imm ch, imm kk,
                          imm nf, imm scale, imm ascale, imm adaptive, imm cells}:
        for w in range(q * CROSS_HOST_CHUNK, min((q + 1) * CROSS_HOST_CHUNK, cells)):  # the task's (f, i, j)
            var fo = w // (ch * ch)
            var ij = w - fo * ch * ch
            var i = ij // ch
            var z = (csd_cell_adaptive(yp, dp, epochs, ch, kk, nf, fo, i, ij - i * ch, ascale) if adaptive
                     else csd_cell(yp, lp, epochs, ch, kk, nf, fo, i, ij - i * ch, scale))
            if into_caller:
                re_p[unsafe_offset=w] = z[0]
                im_p[unsafe_offset=w] = z[1]
            else:
                re_p[unsafe_offset=2 * w] = z[0]
                re_p[unsafe_offset=2 * w + 1] = z[1]

    host_parallelize(csd_task, _tasks(cells), 16 * cells * epochs * kk)
    var cp = _fp(csd)
    var dst = FP(unsafe_from_address=c.out)
    if c.op == CROSS_OP_COHERENCE:

        def coh_task(q: Int) {imm cp, imm dst, imm ch, imm cells}:
            for w in range(q * CROSS_HOST_CHUNK, min((q + 1) * CROSS_HOST_CHUNK, cells)):  # the task's (f, i, j)
                var fo = w // (ch * ch)
                var ij = w - fo * ch * ch
                var i = ij // ch
                dst[unsafe_offset=w] = coherence_cell(cp, ch, fo, i, ij - i * ch)

        host_parallelize(coh_task, _tasks(cells), 32 * cells)
    cross_finish(c, kk, r.warn, result)
    _ = len(held)
    _ = len(spec)
    _ = len(rt)
    _ = len(lam)
    _ = len(csd)
    _ = len(dkw)


def cross_tfr_host(c: CrossCall) raises:
    """tfr_array_multitaper (signal/mt_cross.mojo module note): one unit per output word."""
    var wv = tfr_wavelets(c.sfreq, c.freqs, c.n_cycles, c.time_bandwidth, c.zero_mean, c.n_times, c.use_fft)
    var elements = tfr_result_elements(c, wv.tapers)
    if c.capacity < elements:
        raise Error("RuntimeError: signal cross entry: the result needs " + String(elements) + " elements, the buffer "
                    + "holds " + String(c.capacity))
    var x = FP(unsafe_from_address=c.x)
    var dst = FP(unsafe_from_address=c.out)
    var wp = _fp(wv.words)
    var op = _fp(wv.offset)
    var lp = _fp(wv.length)
    var nf = len(c.freqs)
    var t = c.n_times
    var tout = tfr_times_out(t, c.decim)
    var decim = c.decim
    var tapers = wv.tapers
    var ch = c.channels
    var epochs = c.epochs
    var output = c.output
    if output == TFR_POWER:
        var cells = epochs * ch * nf * tout

        def power_task(q: Int) {imm x, imm dst, imm wp, imm op, imm lp, imm nf, imm t, imm tout, imm decim,
                                imm tapers, imm cells}:
            for w in range(q * CROSS_HOST_CHUNK, min((q + 1) * CROSS_HOST_CHUNK, cells)):  # (signal, f, t')
                var s = w // (nf * tout)
                var ft = w - s * nf * tout
                var fo = ft // tout
                dst[unsafe_offset=w] = tfr_power_cell(x, s, t, wp, op, lp, nf, tapers, fo, tfr_time_index(ft - fo * tout, t, decim))

        host_parallelize(power_task, _tasks(cells), 64 * cells * t)
    elif output == TFR_AVG_POWER or output == TFR_ITC or output == TFR_AVG_POWER_ITC:
        var cells = ch * nf * tout

        def avg_task(q: Int) {imm x, imm dst, imm wp, imm op, imm lp, imm nf, imm t, imm tout, imm decim, imm tapers,
                              imm ch, imm epochs, imm output, imm cells}:
            for w in range(q * CROSS_HOST_CHUNK, min((q + 1) * CROSS_HOST_CHUNK, cells)):  # (channel, f, t')
                var cc = w // (nf * tout)
                var ft = w - cc * nf * tout
                var fo = ft // tout
                var z = tfr_avg_cell(x, cc, ch, epochs, t, wp, op, lp, nf, tapers, fo,
                                     tfr_time_index(ft - fo * tout, t, decim), output)
                if output == TFR_AVG_POWER:
                    dst[unsafe_offset=w] = z[0]
                elif output == TFR_ITC:
                    dst[unsafe_offset=w] = z[1]
                else:
                    dst[unsafe_offset=2 * w] = z[0]
                    dst[unsafe_offset=2 * w + 1] = z[1]

        host_parallelize(avg_task, _tasks(cells), 64 * cells * t)
    else:
        # 'complex' (complex64: (re, im) pairs) / 'phase': per (epoch, channel, taper, f, t'), MNE's (n_epochs,
        # n_chans, n_tapers, n_freqs, n_times) (served through C with the taper axis a DIM of the size call)
        var cells = epochs * ch * tapers * nf * tout

        def cplx_task(q: Int) {imm x, imm dst, imm wp, imm op, imm lp, imm nf, imm t, imm tout, imm decim,
                               imm tapers, imm output, imm cells}:
            for w in range(q * CROSS_HOST_CHUNK, min((q + 1) * CROSS_HOST_CHUNK, cells)):  # (signal, m, f, t')
                var per = tapers * nf * tout
                var s = w // per
                var mft = w - s * per
                var m = mft // (nf * tout)
                var ft = mft - m * nf * tout
                var fo = ft // tout
                var z = tfr_conv(x, s, t, wp, Int(op[unsafe_offset=m * nf + fo]), Int(lp[unsafe_offset=fo]), tfr_time_index(ft - fo * tout, t, decim))
                if output == TFR_COMPLEX:
                    dst[unsafe_offset=2 * w] = z[0]
                    dst[unsafe_offset=2 * w + 1] = z[1]
                else:
                    dst[unsafe_offset=w] = s_atan2(z[1], z[0])

        host_parallelize(cplx_task, _tasks(cells), 64 * cells * t)
    _ = len(wv.words)
    _ = len(wv.offset)
    _ = len(wv.length)


def cross_jackknife_host(c: CrossCall, result: Int) raises:
    """multitaper_jackknife (signal/mt_cross.mojo module note): the PSD by psd_array_multitaper's runner into the
    caller's psd words, the tapered spectra by the same runner, then one unit per (signal, frequency)."""
    var signals = c.epochs
    var kmax = c.plan.kmax
    var nf = c.plan.nf
    var rt = List[Float64](length=max(kmax, 1), fill=0.0)
    # ONE run (AUDIT FIX, audit-new-csp: two runs tapered and transformed every signal twice): the tapered spectra
    # ('length' scaling) and, from the same spectra, the PSD in the call's normalization into the caller's words
    var spec = List[Float32](length=max(2 * signals * kmax * nf, 1), fill=Float32(0))
    var rp = cross_mt_request(c, c.x, signals, MT_OUTPUT_COMPLEX, False, Int(spec.unsafe_ptr()), Int(rt.unsafe_ptr()))
    rp.psd = c.out
    rp.sfreq_div = Float32(c.sfreq) if c.full else Float32(0)
    mt_run_host(rp)
    var kk = rp.kk
    if kk < 2:
        raise Error("ValueError: multitaper_jackknife: the jackknife needs at least two tapers, got " + String(kk)
                    + " (raise bandwidth or set low_bias=False)")
    var lam = List[Float32]()
    _ = cross_lambdas(rt, kk, lam)
    # the upper alpha/2 point as minus the lower one (Student is symmetric): the tail probability is never formed as
    # 1 - alpha/2; once per call, rounded once to float32
    var q = Float32(-student_ppf(c.alpha / 2.0, Float64(kk - 1)))
    var yp = _fp(spec)
    var lp = _fp(lam)
    var psd = FP(unsafe_from_address=c.out)
    var jv = FP(unsafe_from_address=c.out2)
    var lo = FP(unsafe_from_address=c.out3)
    var hi = FP(unsafe_from_address=c.out4)
    var cells = signals * nf

    def task(w0: Int) {imm yp, imm lp, imm psd, imm jv, imm lo, imm hi, imm kk, imm nf, imm q, imm cells}:
        for w in range(w0 * CROSS_HOST_CHUNK, min((w0 + 1) * CROSS_HOST_CHUNK, cells)):  # the task's (signal, f)
            var s = w // nf
            var v = jackknife_cell(yp, lp, s, kk, nf, w - s * nf)
            jv[unsafe_offset=w] = v
            lo[unsafe_offset=w] = jackknife_ci(psd[unsafe_offset=w], v, q, False)
            hi[unsafe_offset=w] = jackknife_ci(psd[unsafe_offset=w], v, q, True)

    host_parallelize(task, _tasks(cells), 32 * cells * kk * kk)
    cross_finish(c, kk, rp.warn, result)
    _ = len(spec)
    _ = len(rt)
    _ = len(lam)


def signal_cross_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if operation >= CROSS_SIZE_OP:
            cross_size(operation - CROSS_SIZE_OP, aa, na, pp, np, ff, nf)
            return 0
        cross_layout_check(operation, aa, na, pp, np, ff, nf, result)
        var w = CrossWords(aa, pp, ff)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        if operation == CROSS_OP_CSD or operation == CROSS_OP_COHERENCE:
            cross_csd_host(cross_csd_decode(operation, w), result)
        elif operation == CROSS_OP_TFR:
            cross_tfr_host(cross_tfr_decode(w))
        elif operation == CROSS_OP_JACKKNIFE:
            cross_jackknife_host(cross_jackknife_decode(w), result)
        else:
            var c = cross_covariances_decode(w)
            var fields = List[ResultArray]()
            cross_covariances_told(csp_covariances_host(c.x, c.epochs, c.channels, c.n_times, c.estimator, c.out), fields)
            if len(fields) > 0:
                MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = result_mint(-1, fields^)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
