# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The signal family on the host column (lane nf-signal, 2026-12-01): the bodies of signal/sig_body.mojo over the
caller's words, split across the host's cores in the units the device launches use (an output word for the FIR and
upfirdn forms, a line for the recurrences), so every word is the device's. The task count depends only on the
sizes, never on the machine; no word depends on it.

THE SABOTAGE ARM of the host gate (-D MOJOLEARN_HOST_SABOTAGE=1, the family manifest's `sabotage_define`): the
first output word negated, the host binding only.
"""
from std.sys.compile import is_defined
from core.host_parallel import host_parallelize
from core.hostptr import f32_ptr
from std.memory import bitcast
from core.signal_lengths import PAD_NONE
from signal.sig_body import (
    SigPtr, SIG_DETREND_NONE, stft_out_point, csd_point, istft_point, dwt_point, idwt_point, cwt_point,
    cusum_line, fir_point, fir_zf_point, iir_line, sos_line, filtfilt_line, sosfiltfilt_line, upfirdn_point,
    welch_stat_point, welch_seg_point, welch_power_point, gust_line, csd_src_line, welch_median_point,
    idwt_point_periodic, wave_more,
    csd_median_point, every_point,
)
from signal.sig_plan import (
    SigProgram, SIG_OP_FIR, SIG_OP_IIR, SIG_OP_SOS, SIG_OP_FILTFILT, SIG_OP_SOSFILTFILT, SIG_OP_UPFIRDN, SIG_OP_WELCH,
    SIG_OP_STFT, SIG_OP_CSD, SIG_OP_ISTFT, SIG_OP_DWT, SIG_OP_IDWT, SIG_OP_CWT, SIG_OP_CUSUM, SIG_OP_PELT,
    SIG_OP_BOCPD, SIG_WORDS, welch_centre, welch_sxx, sig_program_read, sig_program_count, SIG_AVG_MEDIAN,
)
from signal.changepoint import pelt_run, bocpd_run
from signal.sig_plan import SIG_OP_DESIGN, SIG_OP_DETREND, SIG_OP_CONV, SIG_OP_FFTCONV, SIG_OP_INTEGRATE
from signal.sig_body import (
    SigIPtr, SigLPtr, SIG_DETREND_LINEAR, detrend_run_point, detrend_meet_point, detrend_point, conv_point,
    fftconv_mul_point, fftconv_crop_point, conv_point_t, conv_int_store, CONV_OUT_F32,
)
from signal.integ_body import (
    IntegPtr, IntegGeo, INTEG_REC, INTEG_TRAPEZOID, INTEG_SIMPSON, INTEG_CUMULATIVE_SIMPSON, INTEG_ROMB, integ_runs,
    integ_run_point, integ_final_point, integ_prefix_point, integ_cumulative_point,
)
from signal.host.design_host import design_run_host
from signal.host.ntt_host import ntt_conv_host
from signal.host.window_host import (
    axes_host, istft_tables_host, window_points_host, window_scale_host, window_words_host,
)
from signal.window_units import window_word
from signal.gust import GustPtr
from signal.host.gust_host import gust_tables_host
from x_fft.fft_plan import FftPass
from x_fft.host.fft_host import fft_host_pass

comptime X_SIGNAL_HOST_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()

#: Output words per host task of the word-parallel forms.
comptime SIG_HOST_CHUNK = 4096
#: Lines per host task of the recurrences.
comptime SIG_LINE_CHUNK = 16


@always_inline
def _chunks(total: Int, per: Int) -> Int:
    if total <= 0:
        return 0
    return (total + per - 1) // per


@always_inline
def _ptr(addr: Int) raises -> SigPtr:
    return f32_ptr(addr).unsafe_origin_cast[MutAnyOrigin]()


def sig_run_host(p: SigProgram) raises:
    """RUN on the host column: the program's operation, into the caller's output words."""
    _run_host(p)
    comptime if X_SIGNAL_HOST_SABOTAGE:
        var out = _ptr(p.y)
        out.unsafe_store(0, -out.unsafe_load(0))


def _run_host(p: SigProgram) raises:
    if p.op == SIG_OP_DESIGN:
        # lane gpu-owed-2 (2026-12-02): the designs (signal/host/design_host.mojo, the device kernels' units)
        design_run_host(p)
        return
    # lane w530-t15: detrend, the convolutions and the integrals (their own geometry; module docstrings of
    # signal/sig_body.mojo and signal/integ_body.mojo)
    if p.op == SIG_OP_DETREND:
        _detrend_host(p)
        return
    if p.op == SIG_OP_CONV:
        _conv_host(p)
        return
    if p.op == SIG_OP_FFTCONV:
        _fftconv_host(p)
        return
    if p.op == SIG_OP_INTEGRATE:
        _integrate_host(p)
        return
    var lines = p.lines()
    var n = p.n
    var n_out = p.n_out
    var inner = p.inner
    var nc = p.nc
    var x = _ptr(p.x)
    var y = _ptr(p.y)
    var every = p.every()
    var whole = List[Float32]()
    if every > 1:
        # lane w778 (decimate): the filtered lines whole, the samples kept after the pass
        whole = List[Float32](unsafe_uninit_length=lines * n)
        y = whole.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    # an absent operand reads a one-word placeholder the bodies never index (their has_* flag is False)
    var spare = List[Float32](length=1, fill=Float32(0))
    var none_ptr: SigPtr = spare.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    # the address is chosen (a scalar), then one pointer is made: no conditional expression between two pointers
    # (lane nf-integrate-1, the Metal pointer-select defect; the host column takes the device bodies' form)
    var none_addr = Int(none_ptr)
    var b = _ptr(p.b if p.b != 0 else none_addr)
    var has_zi = p.zi != 0
    var has_zf = p.zf != 0
    var zi = _ptr(p.zi if has_zi else none_addr)
    var zf = _ptr(p.zf if has_zf else none_addr)
    var a = _ptr(p.a if p.a != 0 else none_addr)
    var zic = _ptr(p.c if p.c != 0 else none_addr)
    var line_tasks = _chunks(lines, SIG_LINE_CHUNK)

    if p.op == SIG_OP_FIR:
        var total = lines * n

        def fir_task(c: Int) {imm x, imm y, imm b, imm nc, imm zi, imm has_zi, imm n, imm inner, imm total}:
            var hi = min(total, (c + 1) * SIG_HOST_CHUNK)
            for e in range(c * SIG_HOST_CHUNK, hi):  # the task's output words
                var line = e // n
                fir_point(x, y, b, nc, zi, has_zi, line, e - line * n, n, inner)

        host_parallelize(fir_task, _chunks(total, SIG_HOST_CHUNK), 2 * total * nc)
        if has_zf and nc > 1:
            var zt = lines * (nc - 1)

            def zf_task(c: Int) {imm x, imm zf, imm b, imm nc, imm zi, imm has_zi, imm n, imm inner, imm zt}:
                var hi = min(zt, (c + 1) * SIG_HOST_CHUNK)
                for e in range(c * SIG_HOST_CHUNK, hi):  # the task's state words
                    var line = e // (nc - 1)
                    fir_zf_point(x, zf, b, nc, zi, has_zi, line, e - line * (nc - 1), n, inner)

            host_parallelize(zf_task, _chunks(zt, SIG_HOST_CHUNK), 2 * zt * nc)
    elif p.op == SIG_OP_UPFIRDN:
        var total = lines * n_out
        var up = p.p0
        var down = p.p1
        var r = p.p2
        var pre = p.p3

        def up_task(c: Int) {imm x, imm y, imm b, imm nc, imm up, imm down, imm r, imm pre, imm n, imm n_out,
                             imm inner, imm total}:
            var hi = min(total, (c + 1) * SIG_HOST_CHUNK)
            for e in range(c * SIG_HOST_CHUNK, hi):  # the task's output words
                var line = e // n_out
                upfirdn_point(x, y, b, nc, up, down, r, pre, line, e - line * n_out, n, n_out, inner)

        host_parallelize(up_task, _chunks(total, SIG_HOST_CHUNK), 2 * total * (nc // max(up, 1) + 8))
    elif p.op == SIG_OP_WELCH or p.op == SIG_OP_STFT or p.op == SIG_OP_CSD:
        _segments_host(p)
    elif p.op == SIG_OP_ISTFT:
        _istft_host(p)
    elif p.op == SIG_OP_DWT or p.op == SIG_OP_IDWT or p.op == SIG_OP_CWT or p.op == SIG_OP_CUSUM:
        _wavelet_host(p)
    elif p.op == SIG_OP_PELT:
        pelt_run(p.x, p.n, p.nc, p.p0, p.p1, bitcast[DType.float64](UInt64(p.w19)), p.y)
    elif p.op == SIG_OP_BOCPD:
        bocpd_run(p.x, p.n, bitcast[DType.float64](UInt64(p.w19)), bitcast[DType.float64](UInt64(p.w20)),
                  bitcast[DType.float64](UInt64(p.w21)), bitcast[DType.float64](UInt64(p.w22)),
                  bitcast[DType.float64](UInt64(p.w23)), p.y, p.zf)
    else:
        # the recurrences: a state workspace per line (and the forward pass of the filtfilt forms)
        var state = List[Float32](length=max(lines * p.states(), 1), fill=Float32(0))
        var st: SigPtr = state.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var e_len = p.ext_len()
        var work = List[Float32](length=1, fill=Float32(0))
        if p.op == SIG_OP_FILTFILT or p.op == SIG_OP_SOSFILTFILT:
            work = List[Float32](length=max(lines * e_len, 1), fill=Float32(0))
        var wk: SigPtr = work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var op = p.op
        var edge = p.p0
        var padtype = p.p1
        if op == SIG_OP_FILTFILT and p.p2 != 0:
            # lane w671: filtfilt(method='gust'), one task unit per line (`gust_line`); w21 = m, and P and W are made
            # here, once per program, from the filter's float64 words at w22 (lane w705b)
            var m = p.w21
            var p_words = List[Float32]()
            var w_words = List[Float32]()
            gust_tables_host(GustPtr(unsafe_from_address=p.w22), nc, n, m, p_words, w_words)
            var pt: SigPtr = p_words.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var wt: SigPtr = w_words.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

            def gust_task(c: Int) {imm x, imm y, imm b, imm a, imm nc, imm pt, imm wt, imm m, imm wk, imm st,
                                   imm lines, imm n, imm inner}:
                var hi = min(lines, (c + 1) * SIG_LINE_CHUNK)
                for line in range(c * SIG_LINE_CHUNK, hi):  # the task's lines
                    gust_line(x, y, b, a, nc, pt, wt, m, wk, st, line, n, inner)

            host_parallelize(gust_task, line_tasks, 32 * lines * n * max(nc, 1))
            _ = len(p_words)  # read by the tasks above
            _ = len(w_words)
            _ = len(state)
            _ = len(work)
            _ = len(spare)
            return

        def line_task(c: Int) {imm op, imm x, imm y, imm b, imm a, imm nc, imm st, imm zi, imm has_zi, imm zf,
                               imm has_zf, imm zic, imm wk, imm lines, imm n, imm inner, imm edge, imm padtype}:
            var hi = min(lines, (c + 1) * SIG_LINE_CHUNK)
            for line in range(c * SIG_LINE_CHUNK, hi):  # the task's lines
                if op == SIG_OP_IIR:
                    iir_line(x, y, b, a, nc, st, zi, has_zi, zf, has_zf, line, n, inner)
                elif op == SIG_OP_SOS:
                    sos_line(x, y, b, nc, st, zi, has_zi, zf, has_zf, line, lines, n, inner)
                elif op == SIG_OP_FILTFILT:
                    filtfilt_line(x, y, b, a, nc, zic, wk, st, line, n, inner, edge, padtype)
                else:
                    sosfiltfilt_line(x, y, b, nc, zic, wk, st, line, n, inner, edge, padtype)

        host_parallelize(line_task, line_tasks, 32 * lines * n * max(nc, 1))
        _ = len(state)  # read by the tasks above
        _ = len(work)
        if every > 1:
            var kept = _ptr(p.y)
            var total = lines * n_out

            def keep_task(c: Int) {imm y, imm kept, imm n, imm n_out, imm inner, imm every, imm total}:
                for e in range(c * SIG_HOST_CHUNK, min(total, (c + 1) * SIG_HOST_CHUNK)):  # the task's output words
                    every_point(y, kept, e, n, n_out, inner, every)

            host_parallelize(keep_task, _chunks(total, SIG_HOST_CHUNK), 4 * total)
    _ = len(whole)
    _ = len(spare)


def _segments_host(p: SigProgram) raises:
    """welch, periodogram, csd, stft and spectrogram on the host column: the segments' trends (one task unit per
    segment; skipped without detrending), the detrended and windowed segments (one per word; stft reads its
    boundary extension and padding through `virt_value`), the FFT family's real pass over every segment at once
    (x_fft/host/fft_host.mojo `fft_host_pass`, zero-padded to nfft), then the operation's output words. csd runs the
    segments of both inputs as one set of rows (x's first).
    Lane w678, each choice made once per program, outside every loop: csd of x and y of different shapes (w21 = 1)
    makes each input's rows from its own lines (its n and inner from the geometry table at `a`; zeros past its n:
    `welch_stat_point[PAD=True]`, `virt_value`) and maps each output line to its x and y lines (`csd_src_line`);
    average='median' (w19) takes each bin's median over a workspace made only for it. One shape and the mean keep
    their words and work: the same units, the same calls (x's and y's lengths and strides are then n and inner)."""
    var lines = p.lines()
    var n = p.n
    var inner = p.inner
    var nseg = p.nc
    var nperseg = p.p0
    var step = p.p1
    var nfft = p.p2
    var detrend = p.p3
    var keep = p.n_out
    var onesided = p.onesided
    var scale = p.scale
    var op = p.op
    var edge = p.w20 if op == SIG_OP_STFT else 0
    var padtype = p.w21 if op == SIG_OP_STFT else PAD_NONE
    var centre = welch_centre(nperseg)
    var sxx = welch_sxx(nperseg)
    # lane w678: each input's own line geometry (the output's for one shape)
    var shapes = op == SIG_OP_CSD and p.w21 == 1
    var nx = n
    var ix = inner
    var lx = lines
    var ny = n
    var iy = inner
    var ly = lines
    if shapes:
        var g = _lptr(p.a)
        nx = Int(g.unsafe_load(0))
        ix = Int(g.unsafe_load(1))
        lx = Int(g.unsafe_load(2))
        ny = Int(g.unsafe_load(3))
        iy = Int(g.unsafe_load(4))
        ly = Int(g.unsafe_load(5))
    var units = lx * nseg
    var rows = units + ly * nseg if op == SIG_OP_CSD else units
    var x = _ptr(p.x)
    var x2 = _ptr(p.w22 if op == SIG_OP_CSD else p.x)  # the address is chosen, not the pointer (lane nf-integrate-1)
    var y = _ptr(p.y)
    # lane w778: the window and the scale made here from the request at word 16 (signal/host/window_host.mojo); a program
    # without one brings both
    var win: SigPtr
    var made = List[Float32]()
    if not p.window:
        win = _ptr(p.b)
    else:
        var rq = p.window.value()
        var points = List[UInt64]()
        var wide = window_points_host(rq, nperseg, points)
        scale = window_word(window_scale_host(rq, nperseg, wide))
        made = List[Float32](length=nperseg, fill=Float32(0))
        win = made.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        window_words_host(wide, nperseg, win)
        _ = len(points)  # read through `wide` above
        axes_host(rq)
    var stats = List[Float32](length=2 * rows, fill=Float32(0))
    var segs = List[Float32](length=rows * nperseg, fill=Float32(0))
    # lane w992: the spectra are an answer of a call that keeps them (word 6), else a workspace
    var spec = List[Float32](length=2 * rows * keep if p.zf == 0 else 0, fill=Float32(0))
    var stp: SigPtr = stats.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var sgp: SigPtr = segs.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var spp: SigPtr = spec.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    if p.zf != 0:
        spp = _ptr(p.zf)
    if detrend != SIG_DETREND_NONE:
        if shapes:
            _stat_host[True](x, x2, stp, rows, units, nseg, nx, ix, ny, iy, nperseg, step, detrend, centre, sxx)
        else:
            _stat_host[False](x, x2, stp, rows, units, nseg, nx, ix, ny, iy, nperseg, step, detrend, centre, sxx)
    var words = rows * nperseg

    def seg_task(c: Int) {imm x, imm x2, imm sgp, imm win, imm stp, imm nseg, imm nx, imm ix, imm ny, imm iy,
                          imm nperseg, imm step, imm detrend, imm centre, imm words, imm units, imm edge, imm padtype}:
        var hi = min(words, (c + 1) * SIG_HOST_CHUNK)
        for e in range(c * SIG_HOST_CHUNK, hi):  # the task's segment words
            var u = e // nperseg
            var r = u - units if u >= units else u
            var line = r // nseg
            # two calls, not a pointer chosen by a conditional expression (sig_device.mojo's form)
            if u >= units:
                welch_seg_point(x2, sgp, win, stp, line, r - line * nseg, u, e - u * nperseg, ny, iy, nperseg, step,
                                detrend, centre, edge, padtype)
            else:
                welch_seg_point(x, sgp, win, stp, line, r - line * nseg, u, e - u * nperseg, nx, ix, nperseg, step,
                                detrend, centre, edge, padtype)

    host_parallelize(seg_task, _chunks(words, SIG_HOST_CHUNK), 16 * words)
    var dims = List[Int]()
    dims.append(rows)
    dims.append(nperseg)
    fft_host_pass(sgp, True, dims, FftPass(1, nfft, keep, False, False, Float32(1), False), False, False, False, spp)
    if op == SIG_OP_STFT:
        var total = lines * keep * nseg
        var mode = p.w19

        def stft_task(c: Int) {imm spp, imm y, imm nseg, imm keep, imm inner, imm nfft, imm onesided, imm scale,
                               imm mode, imm total}:
            var hi = min(total, (c + 1) * SIG_HOST_CHUNK)
            for e in range(c * SIG_HOST_CHUNK, hi):  # the task's output words, (line, k, s) order
                var line = e // (keep * nseg)
                var rest = e - line * keep * nseg
                var k = rest // nseg
                stft_out_point(spp, y, line, k, rest - k * nseg, nseg, keep, inner, nfft, onesided, scale, mode)

        host_parallelize(stft_task, _chunks(total, SIG_HOST_CHUNK), 16 * total)
    elif p.w19 == SIG_AVG_MEDIAN:
        # lane w678: average='median', one task unit per bin. Audit w678a: the bins' values are written in place over
        # the segment spectra (signal/sig_body.mojo "ONE COPY"); only csd of broadcast shapes makes a workspace
        # (2 nseg words a bin of the output), here, for itself only
        var total = lines * keep
        var bias = bitcast[DType.float32](UInt32(p.w20))
        if op == SIG_OP_CSD and shapes:
            var work = List[Float32](length=max(total * 2 * nseg, 1), fill=Float32(0))
            var wk: SigPtr = work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            _csd_median_host[True](spp, y, wk, p.a, total, nseg, units, keep, inner, nfft, onesided, scale, bias)
            _ = len(work)  # read by the tasks above
        elif op == SIG_OP_CSD:
            _csd_median_host[False](spp, y, spp, 0, total, nseg, units, keep, inner, nfft, onesided, scale, bias)
        else:

            def median_task(c: Int) {imm spp, imm y, imm nseg, imm keep, imm inner, imm nfft, imm onesided, imm scale,
                                     imm bias, imm total}:
                var hi = min(total, (c + 1) * SIG_LINE_CHUNK)
                for e in range(c * SIG_LINE_CHUNK, hi):  # the task's bins
                    var line = e // keep
                    welch_median_point(spp, y, line, e - line * keep, nseg, keep, inner, nfft, onesided, scale, bias)

            host_parallelize(median_task, _chunks(total, SIG_LINE_CHUNK), 64 * total * nseg)
    elif shapes:
        # lane w678: csd (mean) of x and y of different shapes: each output line's x and y lines by the broadcast
        var total = lines * keep
        var geo = p.a

        def bc_task(c: Int) {imm spp, imm y, imm geo, imm nseg, imm keep, imm inner, imm nfft, imm onesided,
                             imm scale, imm total, imm units}:
            var g = _lptr(geo)
            var hi = min(total, (c + 1) * SIG_HOST_CHUNK)
            for e in range(c * SIG_HOST_CHUNK, hi):  # the task's output words
                var line = e // keep
                csd_point(spp, y, line, csd_src_line(g, line, 0), csd_src_line(g, line, 1), e - line * keep, nseg,
                          units, keep, inner, nfft, onesided, scale)

        host_parallelize(bc_task, _chunks(total, SIG_HOST_CHUNK), 16 * total * nseg)
    else:
        var total = lines * keep

        def power_task(c: Int) {imm op, imm spp, imm y, imm nseg, imm keep, imm inner, imm nfft, imm onesided,
                                imm scale, imm total, imm units}:
            var hi = min(total, (c + 1) * SIG_HOST_CHUNK)
            for e in range(c * SIG_HOST_CHUNK, hi):  # the task's output words
                var line = e // keep
                if op == SIG_OP_CSD:
                    csd_point(spp, y, line, line, line, e - line * keep, nseg, units, keep, inner, nfft, onesided,
                              scale)
                else:
                    welch_power_point(spp, y, line, e - line * keep, nseg, keep, inner, nfft, onesided, scale)

        host_parallelize(power_task, _chunks(total, SIG_HOST_CHUNK), 16 * total * nseg)
    _ = len(stats)  # read by the tasks above
    _ = len(segs)
    _ = len(spec)
    _ = len(made)


def _stat_host[PAD: Bool](x: SigPtr, x2: SigPtr, stp: SigPtr, rows: Int, units: Int, nseg: Int, nx: Int, ix: Int,
                          ny: Int, iy: Int, nperseg: Int, step: Int, detrend: Int, centre: Float32, sxx: Float32):
    """The segments' trends (one task unit per segment row; rows from `units` on are y's): `welch_stat_point[PAD]`,
    x's rows over (nx, ix) and y's over (ny, iy). PAD (lane w678, csd of different lengths): zeros past a line's n."""

    def stat_task(c: Int) {imm x, imm x2, imm stp, imm nseg, imm nx, imm ix, imm ny, imm iy, imm nperseg, imm step,
                           imm detrend, imm centre, imm sxx, imm units, imm rows}:
        var hi = min(rows, (c + 1) * SIG_LINE_CHUNK)
        for u in range(c * SIG_LINE_CHUNK, hi):  # the task's segments
            var r = u - units if u >= units else u
            var line = r // nseg
            # two calls, not a pointer chosen by a conditional expression (sig_device.mojo's form)
            if u >= units:
                welch_stat_point[PAD](x2, stp, line, r - line * nseg, u, ny, iy, nperseg, step, detrend, centre, sxx)
            else:
                welch_stat_point[PAD](x, stp, line, r - line * nseg, u, nx, ix, nperseg, step, detrend, centre, sxx)

    host_parallelize(stat_task, _chunks(rows, SIG_LINE_CHUNK), 4 * rows * nperseg)


def _csd_median_host[BC: Bool](spp: SigPtr, y: SigPtr, wk: SigPtr, geo: Int, total: Int, nseg: Int, units: Int,
                               keep: Int, inner: Int, nfft: Int, onesided: Bool, scale: Float32, bias: Float32):
    """csd(average='median') on the host column, one task unit per bin (`csd_median_point[BC]`); BC (lane w678): x and
    y of different shapes, each output line's x and y lines by `csd_src_line` (the geometry table at `geo`), over the
    workspace `wk`; BC False: `wk` is the spectra `spp` themselves (in place, audit w678a)."""

    def task(c: Int) {imm spp, imm y, imm wk, imm geo, imm nseg, imm units, imm keep, imm inner, imm nfft,
                      imm onesided, imm scale, imm bias, imm total}:
        var hi = min(total, (c + 1) * SIG_LINE_CHUNK)
        for e in range(c * SIG_LINE_CHUNK, hi):  # the task's bins
            var line = e // keep
            var xl = line
            var yl = line
            comptime if BC:  # (the table's address is made a pointer only here: BC False passes 0, never a pointer)
                xl = csd_src_line(_lptr(geo), line, 0)
                yl = csd_src_line(_lptr(geo), line, 1)
            csd_median_point[BC](spp, y, wk, line, xl, yl, e - line * keep, nseg, units, keep, inner, nfft, onesided,
                                 scale, bias)

    host_parallelize(task, _chunks(total, SIG_LINE_CHUNK), 64 * total * nseg)


def _istft_host(p: SigProgram) raises:
    """istft on the host column: the FFT family's inverse real pass along the frequency axis of every segment
    (x_fft `fft_host_pass`, herm, 1 / nfft), then the overlap-add (one task unit per output word)."""
    var lines = p.lines()
    var nfreq = p.n
    var nseg = p.nc
    var nfft = p.p2
    var nperseg = p.p0
    var step = p.p1
    var crop = p.w20
    var n_out = p.n_out
    # lane w671: w21 = 1 for a two-sided input (input_onesided=False): SciPy's ifft (complex, the same scale) and a
    # complex output, one task unit per (output word, part); w21 = 0 the one-sided irfft, unchanged
    var two_sided = p.w21 != 0
    var xsub = List[Float32](length=(2 if two_sided else 1) * lines * nfft * nseg, fill=Float32(0))
    var xp: SigPtr = xsub.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var dims = List[Int]()
    dims.append(lines)
    dims.append(nfreq)
    dims.append(nseg)
    fft_host_pass(_ptr(p.x), False, dims,
                  FftPass(1, nfft, nfft, True, not two_sided, Float32(1.0 / Float64(nfft)), True), False, False,
                  not two_sided, xp)
    var y = _ptr(p.y)
    # lane w778: the factors and the norm made here from the request at word 22; a program without one brings both
    var fac: SigPtr
    var norm: SigPtr
    var tables = List[Float32]()
    if not p.window:
        fac = _ptr(p.b)
        norm = _ptr(p.c)
    else:
        tables = List[Float32](length=nperseg + n_out, fill=Float32(0))
        fac = tables.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        norm = fac.unsafe_offset(nperseg)
        istft_tables_host(p.window.value(), nperseg, nseg, step, crop, n_out, fac, norm)
        axes_host(p.window.value())
    var total = lines * n_out
    if two_sided:
        var words = 2 * total

        def ola2_task(c: Int) {imm xp, imm y, imm fac, imm norm, imm nseg, imm nperseg, imm step, imm nfft, imm crop,
                               imm n_out, imm words}:
            var hi = min(words, (c + 1) * SIG_HOST_CHUNK)
            for u in range(c * SIG_HOST_CHUNK, hi):  # the task's (output word, part) units
                var e = u // 2
                var line = e // n_out
                if u - 2 * e == 0:
                    istft_point[2, 0](xp, y, fac, norm, line, e - line * n_out, nseg, nperseg, step, nfft, crop, n_out)
                else:
                    istft_point[2, 1](xp, y, fac, norm, line, e - line * n_out, nseg, nperseg, step, nfft, crop, n_out)

        host_parallelize(ola2_task, _chunks(words, SIG_HOST_CHUNK), 8 * words * (nperseg // max(step, 1) + 1))
        _ = len(xsub)
        _ = len(tables)
        return

    def ola_task(c: Int) {imm xp, imm y, imm fac, imm norm, imm nseg, imm nperseg, imm step, imm nfft, imm crop,
                          imm n_out, imm total}:
        var hi = min(total, (c + 1) * SIG_HOST_CHUNK)
        for e in range(c * SIG_HOST_CHUNK, hi):  # the task's output words
            var line = e // n_out
            istft_point(xp, y, fac, norm, line, e - line * n_out, nseg, nperseg, step, nfft, crop, n_out)

    host_parallelize(ola_task, _chunks(total, SIG_HOST_CHUNK), 16 * total * (nperseg // max(step, 1) + 1))
    _ = len(xsub)
    _ = len(tables)


def _wavelet_host(p: SigProgram) raises:
    """dwt, idwt, cwt (one scale) and cusum on the host column: one task unit per output word (cusum: per line)."""
    var lines = p.lines()
    var n = p.n
    var n_out = p.n_out
    var inner = p.inner
    var nc = p.nc
    var op = p.op
    var x = _ptr(p.x)
    var y = _ptr(p.y)
    # the address is chosen (a scalar), then one pointer is made (lane nf-integrate-1, no pointer select)
    var b_addr = p.b if p.b != 0 else p.y
    var b = _ptr(b_addr)
    var a = _ptr(p.a if p.a != 0 else b_addr)
    var second = y
    if p.zf != 0:
        second = _ptr(p.zf)
    elif p.zi != 0:
        second = _ptr(p.zi)
    var mode = p.p0
    var na = p.p1
    var negsq = p.scale
    var k = bitcast[DType.float32](UInt32(p.w19))
    if op == SIG_OP_CUSUM:

        def cusum_task(c: Int) {imm x, imm y, imm second, imm n, imm inner, imm negsq, imm k, imm lines}:
            var hi = min(lines, (c + 1) * SIG_LINE_CHUNK)
            for line in range(c * SIG_LINE_CHUNK, hi):  # the task's lines
                cusum_line(x, y, second, line, n, inner, negsq, k)

        host_parallelize(cusum_task, _chunks(lines, SIG_LINE_CHUNK), 8 * lines * n)
        return
    var total = lines * n_out
    if (op == SIG_OP_DWT or op == SIG_OP_IDWT) and wave_more(mode):  # once per program (lane w768a)

        def more_task(c: Int) {imm op, imm x, imm y, imm b, imm a, imm second, imm nc, imm n, imm n_out, imm inner,
                               imm mode, imm na, imm total}:
            var hi = min(total, (c + 1) * SIG_HOST_CHUNK)
            for e in range(c * SIG_HOST_CHUNK, hi):  # the task's output words
                var line = e // n_out
                var o = e - line * n_out
                if op == SIG_OP_DWT:
                    dwt_point[True](x, y, second, b, a, nc, line, o, n, n_out, inner, mode)
                else:
                    idwt_point_periodic(x, second, b, a, nc, line, o, na, n, n_out, inner, y)

        host_parallelize(more_task, _chunks(total, SIG_HOST_CHUNK), 4 * total * nc)
        return

    def task(c: Int) {imm op, imm x, imm y, imm b, imm a, imm second, imm nc, imm n, imm n_out, imm inner, imm mode,
                      imm na, imm negsq, imm total}:
        var hi = min(total, (c + 1) * SIG_HOST_CHUNK)
        for e in range(c * SIG_HOST_CHUNK, hi):  # the task's output words
            var line = e // n_out
            var o = e - line * n_out
            if op == SIG_OP_DWT:
                dwt_point(x, y, second, b, a, nc, line, o, n, n_out, inner, mode)
            elif op == SIG_OP_IDWT:
                idwt_point(x, second, b, a, nc, line, o, na, n, n_out, inner, y)
            else:
                cwt_point(x, y, b, nc, mode, negsq, line, o, n, inner)

    host_parallelize(task, _chunks(total, SIG_HOST_CHUNK), 4 * total * nc)


# ---------------------------------------------------------------- lane w530-t15: detrend, convolve, integrate


@always_inline
def _iptr(addr: Int) -> SigIPtr:
    return MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=addr).unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def _lptr(addr: Int) -> SigLPtr:
    return MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=addr).unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def _uptr(addr: Int) -> IntegPtr:
    return MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=addr).unsafe_origin_cast[MutAnyOrigin]()


def _detrend_host(p: SigProgram) raises:
    """scipy.signal.detrend on the host column: the runs' partial sums (one task unit per run), the pieces' trends
    (one per piece), the output words (one per word): the device launches' units (signal/sig_body.mojo detrend_*)."""
    var lines = p.lines()
    var n = p.n
    var inner = p.inner
    var pieces = p.nc
    var total_runs = p.p1
    var linear = p.p0 == SIG_DETREND_LINEAR
    var x = _ptr(p.x)
    var y = _ptr(p.y)
    var cs = _ptr(p.b)
    var starts = _iptr(p.a)
    var runs = _iptr(p.a + 4 * (pieces + 1))
    var part = List[Float32](length=max(2 * lines * total_runs, 1), fill=Float32(0))
    var stats = List[Float32](length=max(2 * lines * pieces, 1), fill=Float32(0))
    var pp: SigPtr = part.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var sp: SigPtr = stats.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var units = lines * total_runs

    def run_task(c: Int) {imm x, imm pp, imm starts, imm runs, imm cs, imm pieces, imm total_runs, imm linear,
                          imm n, imm inner, imm units}:
        for u in range(c * SIG_LINE_CHUNK, min(units, (c + 1) * SIG_LINE_CHUNK)):  # the task's runs
            var line = u // total_runs
            detrend_run_point(x, pp, starts, runs, cs, pieces, total_runs, linear, line, u - line * total_runs, n,
                              inner)

    host_parallelize(run_task, _chunks(units, SIG_LINE_CHUNK), 8 * lines * n)
    var trends = lines * pieces

    def meet_task(c: Int) {imm pp, imm sp, imm starts, imm runs, imm cs, imm pieces, imm total_runs, imm linear,
                           imm trends}:
        for u in range(c * SIG_HOST_CHUNK, min(trends, (c + 1) * SIG_HOST_CHUNK)):  # the task's pieces
            var line = u // pieces
            detrend_meet_point(pp, sp, starts, runs, cs, pieces, total_runs, linear, line, u - line * pieces)

    host_parallelize(meet_task, _chunks(trends, SIG_HOST_CHUNK), 64 * trends)
    var total = lines * n

    def point_task(c: Int) {imm x, imm y, imm sp, imm starts, imm cs, imm pieces, imm linear, imm n, imm inner,
                            imm total}:
        for e in range(c * SIG_HOST_CHUNK, min(total, (c + 1) * SIG_HOST_CHUNK)):  # the task's output words
            var line = e // n
            detrend_point(x, y, sp, starts, cs, pieces, linear, line, e - line * n, n, inner)

    host_parallelize(point_task, _chunks(total, SIG_HOST_CHUNK), 16 * total)
    _ = len(part)  # read by the tasks above
    _ = len(stats)


def _conv_work(g: SigLPtr, total: Int) -> Int:
    """The scalar operations of a direct convolution's `total` output words (signal/sig_body.mojo `conv_point_t`'s geometry
    words): each a chain over the kernel, its two places formed axis by axis. Once a call."""
    var rank = Int(g.unsafe_load(0))
    var terms = 1
    for d in range(rank):  # small-loop(the axes, at most 8)
        terms *= Int(g.unsafe_load(1 + rank + d))
    return total * (16 + 4 * max(rank, 1) * terms)


def _conv_host(p: SigProgram) raises:
    """convolve / correlate, method 'direct', on the host column: one task unit per output word (`conv_point`)."""
    var a = _ptr(p.x)
    var k = _ptr(p.w22)
    var y = _ptr(p.y)
    var g = _lptr(p.b)
    var flip = p.p0 != 0
    var total = p.n_out
    var kind = p.p3
    if kind != CONV_OUT_F32 and p.p2 != 0:
        ntt_conv_host(p)  # lane w705b: the same exact integers by transform (signal/ntt_body.mojo)
        return
    if kind != CONV_OUT_F32:
        # lane w671: two integer or bool inputs, the exact int64 sums (the same geometry and order) stored in the
        # reference's dtype; chosen once per program, so the float path below is unchanged
        var ai = MutPointer[Int64, MutAnyOrigin](unsafe_from_address=p.x)
        var ki = MutPointer[Int64, MutAnyOrigin](unsafe_from_address=p.w22)
        var yb = MutPointer[UInt8, MutAnyOrigin](unsafe_from_address=p.y)

        def itask(c: Int) {imm ai, imm ki, imm yb, imm g, imm flip, imm total, imm kind}:
            for o in range(c * SIG_HOST_CHUNK, min(total, (c + 1) * SIG_HOST_CHUNK)):  # the task's output words
                conv_int_store(yb, kind, o, conv_point_t[DType.int64](ai, ki, g, flip, o))

        host_parallelize(itask, _chunks(total, SIG_HOST_CHUNK), _conv_work(g, total))
        return

    def task(c: Int) {imm a, imm k, imm y, imm g, imm flip, imm total}:
        for o in range(c * SIG_HOST_CHUNK, min(total, (c + 1) * SIG_HOST_CHUNK)):  # the task's output words
            y.unsafe_store(o, conv_point(a, k, g, flip, o))

    host_parallelize(task, _chunks(total, SIG_HOST_CHUNK), _conv_work(g, total))


def _geo_dims(g: SigLPtr, block: Int) -> List[Int]:
    """Block `block` of THE GEOMETRY (0 s1, 1 s2, 2 the output, 3 the starts, 4 f) as a list of r extents."""
    var r = Int(g.unsafe_load(0))
    var out = List[Int](capacity=max(r, 1))
    for d in range(r):  # small-loop(the axes: at most 8)
        out.append(Int(g.unsafe_load(1 + block * r + d)))
    return out^


def _words(dims: List[Int]) -> Int:
    var c = 1
    for d in range(len(dims)):  # small-loop(the axes: at most 8)
        c *= dims[d]
    return c


def _rfftn_host(src: SigPtr, var dims: List[Int], f: List[Int]) raises -> List[Float32]:
    """The forward transform of fftconvolve on the host column: the real pass along the last axis (zero-padded to
    f), then the complex passes along the others, last to first (each zero-padding its axis to f): the spectrum,
    extents f with the last one f // 2 + 1, complex pairs."""
    var r = len(dims)
    var keep = f[r - 1] // 2 + 1
    var out_dims = dims.copy()
    out_dims[r - 1] = keep
    var cur = List[Float32](length=2 * _words(out_dims), fill=Float32(0))
    fft_host_pass(src, True, dims, FftPass(r - 1, f[r - 1], keep, False, False, Float32(1), False), False, False,
                  False, cur.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]())
    dims = out_dims^
    var d = r - 2
    while d >= 0:  # driver-loop: over the other axes, last to first
        var next_dims = dims.copy()
        next_dims[d] = f[d]
        var nxt = List[Float32](length=2 * _words(next_dims), fill=Float32(0))
        fft_host_pass(cur.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), False, dims,
                      FftPass(d, f[d], f[d], False, False, Float32(1), False), False, False, False,
                      nxt.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]())
        cur = nxt^
        dims = next_dims^
        d -= 1
    return cur^


def _fftconv_host(p: SigProgram) raises:
    """convolve / correlate, method 'fft', on the host column (signal/sig_body.mojo's convolve note): both spectra,
    their product (one task unit per word), the inverse passes, the mode's window (one unit per output word)."""
    var g = _lptr(p.b)
    var r = p.nc
    var s1 = _geo_dims(g, 0)
    var s2 = _geo_dims(g, 1)
    var f = _geo_dims(g, 4)
    var k_addr = p.w22
    var rev = List[Float32]()
    if p.p0 != 0:
        # correlate: in2 reversed on every axis (in C order: its words reversed), one task unit per word
        var m = p.p1
        rev = List[Float32](length=m, fill=Float32(0))
        var src = _ptr(p.w22)
        var dst: SigPtr = rev.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

        def rev_task(c: Int) {imm src, imm dst, imm m}:
            for j in range(c * SIG_HOST_CHUNK, min(m, (c + 1) * SIG_HOST_CHUNK)):  # the task's words
                dst.unsafe_store(j, src.unsafe_load(m - 1 - j))

        host_parallelize(rev_task, _chunks(m, SIG_HOST_CHUNK), 2 * m)
        k_addr = Int(rev.unsafe_ptr())
    var sa = _rfftn_host(_ptr(p.x), s1^, f)
    var sb = _rfftn_host(_ptr(k_addr), s2^, f)
    var spa: SigPtr = sa.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var spb: SigPtr = sb.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var words = len(sa) // 2

    def mul_task(c: Int) {imm spa, imm spb, imm words}:
        for i in range(c * SIG_HOST_CHUNK, min(words, (c + 1) * SIG_HOST_CHUNK)):  # the task's spectrum words
            fftconv_mul_point(spa, spb, spa, i)

    host_parallelize(mul_task, _chunks(words, SIG_HOST_CHUNK), 16 * words)
    # the inverse: the complex passes along the axes before the last, first to last, then the complex-to-real pass
    # along the last axis times 1 / prod(f)
    var dims = f.copy()
    dims[r - 1] = f[r - 1] // 2 + 1
    var cur = sa^
    for d in range(r - 1):  # driver-loop: over the axes before the last
        var nxt = List[Float32](length=len(cur), fill=Float32(0))
        fft_host_pass(cur.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), False, dims,
                      FftPass(d, f[d], f[d], True, False, Float32(1), False), False, False, False,
                      nxt.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]())
        cur = nxt^
    var full = List[Float32](length=_words(f), fill=Float32(0))
    fft_host_pass(cur.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), False, dims,
                  FftPass(r - 1, f[r - 1], f[r - 1], True, True, Float32(1.0 / Float64(_words(f))), True), False,
                  False, True, full.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]())
    var fp: SigPtr = full.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var y = _ptr(p.y)
    var total = p.n_out

    def crop_task(c: Int) {imm fp, imm y, imm g, imm total}:
        for o in range(c * SIG_HOST_CHUNK, min(total, (c + 1) * SIG_HOST_CHUNK)):  # the task's output words
            fftconv_crop_point(fp, y, g, o)

    host_parallelize(crop_task, _chunks(total, SIG_HOST_CHUNK), 4 * total)
    _ = len(rev)  # read by the reversed spectrum above
    _ = len(sb)
    _ = len(cur)
    _ = len(full)


def _integrate_host(p: SigProgram) raises:
    """scipy.integrate on the host column: the rule chosen once per program, a compile-time parameter of its loops."""
    if p.nc == INTEG_SIMPSON:
        _integrate_rule[INTEG_SIMPSON](p)
    elif p.nc == INTEG_CUMULATIVE_SIMPSON:
        _integrate_rule[INTEG_CUMULATIVE_SIMPSON](p)
    elif p.nc == INTEG_ROMB:
        _integrate_rule[INTEG_ROMB](p)
    else:
        _integrate_rule[INTEG_TRAPEZOID](p)


def _integrate_rule[kind: Int](p: SigProgram) raises:
    """The rule's stages (signal/integ_body.mojo): the runs (one task unit per run), then the lines'
    answers (one per line), or cumulative_trapezoid's prefixes (one per line) and its outputs (one per run)."""
    var lines = p.lines()
    var n = p.n
    var inner = p.inner
    var cumulative = p.p0 != 0
    var initial = p.p1 != 0
    var has_x = p.p2 != 0
    var spare = List[UInt64](length=1, fill=UInt64(0))
    var spare_addr = Int(spare.unsafe_ptr())
    var y = _uptr(p.x if p.x != 0 else spare_addr)
    var x = _uptr(p.w22 if has_x else spare_addr)
    var g = _lptr(p.b)
    var dx = UInt64(p.w19)
    var dst = _uptr(p.y)
    var runs = integ_runs(kind, n)
    var rec = List[UInt64](length=INTEG_REC * lines * runs, fill=UInt64(0))
    var rp = _uptr(Int(rec.unsafe_ptr()))
    var units = lines * runs

    def run_task(c: Int) {imm y, imm x, imm has_x, imm dx, imm g, imm rp, imm runs, imm n, imm inner,
                          imm units}:
        for u in range(c * SIG_LINE_CHUNK, min(units, (c + 1) * SIG_LINE_CHUNK)):  # the task's runs
            var line = u // runs
            integ_run_point(kind, y, x, has_x, dx, g, rp, line, u - line * runs, runs, n, inner)

    host_parallelize(run_task, _chunks(units, SIG_LINE_CHUNK), 8 * lines * n)
    if not cumulative:

        def final_task(c: Int) {imm y, imm x, imm has_x, imm dx, imm g, imm rp, imm dst, imm runs, imm n,
                                imm inner, imm lines}:
            for line in range(c * SIG_LINE_CHUNK, min(lines, (c + 1) * SIG_LINE_CHUNK)):  # the task's lines
                integ_final_point(kind, y, x, has_x, dx, g, rp, dst, line, runs, n, inner)

        host_parallelize(final_task, _chunks(lines, SIG_LINE_CHUNK), 32 * lines * runs)
    else:
        var pre = List[UInt64](length=INTEG_REC * lines * runs, fill=UInt64(0))
        var pr = _uptr(Int(pre.unsafe_ptr()))

        def prefix_task(c: Int) {imm rp, imm pr, imm runs, imm lines}:
            for line in range(c * SIG_LINE_CHUNK, min(lines, (c + 1) * SIG_LINE_CHUNK)):  # the task's lines
                integ_prefix_point(rp, pr, line, runs)

        host_parallelize(prefix_task, _chunks(lines, SIG_LINE_CHUNK), 8 * lines * runs)

        def cum_task(c: Int) {imm y, imm x, imm has_x, imm dx, imm g, imm pr, imm dst, imm runs, imm n, imm inner,
                              imm units, imm initial}:
            for u in range(c * SIG_LINE_CHUNK, min(units, (c + 1) * SIG_LINE_CHUNK)):  # the task's runs
                var line = u // runs
                integ_cumulative_point(kind, y, x, has_x, dx, g, pr, dst, line, u - line * runs, runs, n, inner,
                                       initial)

        host_parallelize(cum_task, _chunks(units, SIG_LINE_CHUNK), 16 * lines * n)
        _ = len(pre)  # read by the tasks above
    _ = len(rec)
    _ = len(spare)


def sig_run_host_words(addr: Int, length: Int) raises:
    """Every program of a job, in order (a driver loop over a transform's levels or scales)."""
    var count = sig_program_count(length)
    for i in range(count):  # driver-loop: over the job's programs (levels, scales, nodes)
        sig_run_host(sig_program_read(addr + 8 * SIG_WORDS * i, SIG_WORDS))
