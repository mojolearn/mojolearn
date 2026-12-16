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
from signal.sig_body import (
    SigPtr, PAD_NONE, SIG_DETREND_NONE, stft_out_point, csd_point, istft_point, dwt_point, idwt_point, cwt_point,
    cusum_line, fir_point, fir_zf_point, iir_line, sos_line, filtfilt_line, sosfiltfilt_line, upfirdn_point,
    welch_stat_point, welch_seg_point, welch_power_point,
)
from signal.sig_plan import (
    SigProgram, SIG_OP_FIR, SIG_OP_IIR, SIG_OP_SOS, SIG_OP_FILTFILT, SIG_OP_SOSFILTFILT, SIG_OP_UPFIRDN, SIG_OP_WELCH,
    SIG_OP_STFT, SIG_OP_CSD, SIG_OP_ISTFT, SIG_OP_DWT, SIG_OP_IDWT, SIG_OP_CWT, SIG_OP_CUSUM, SIG_OP_PELT,
    SIG_OP_BOCPD, SIG_WORDS, welch_centre, welch_sxx, sig_program_read, sig_program_count,
)
from signal.changepoint import pelt_run, bocpd_run
from signal.sig_plan import SIG_OP_DESIGN
from signal.host.design_host import design_run_host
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
    var lines = p.lines()
    var n = p.n
    var n_out = p.n_out
    var inner = p.inner
    var nc = p.nc
    var x = _ptr(p.x)
    var y = _ptr(p.y)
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

        host_parallelize(fir_task, _chunks(total, SIG_HOST_CHUNK))
        if has_zf and nc > 1:
            var zt = lines * (nc - 1)

            def zf_task(c: Int) {imm x, imm zf, imm b, imm nc, imm zi, imm has_zi, imm n, imm inner, imm zt}:
                var hi = min(zt, (c + 1) * SIG_HOST_CHUNK)
                for e in range(c * SIG_HOST_CHUNK, hi):  # the task's state words
                    var line = e // (nc - 1)
                    fir_zf_point(x, zf, b, nc, zi, has_zi, line, e - line * (nc - 1), n, inner)

            host_parallelize(zf_task, _chunks(zt, SIG_HOST_CHUNK))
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

        host_parallelize(up_task, _chunks(total, SIG_HOST_CHUNK))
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

        host_parallelize(line_task, line_tasks)
        _ = len(state)  # read by the tasks above
        _ = len(work)
    _ = len(spare)


def _segments_host(p: SigProgram) raises:
    """welch, periodogram, csd, stft and spectrogram on the host column: the segments' trends (one task unit per
    segment; skipped without detrending), the detrended and windowed segments (one per word; stft reads its
    boundary extension and padding through `virt_value`), the FFT family's real pass over every segment at once
    (x_fft/host/fft_host.mojo `fft_host_pass`, zero-padded to nfft), then the operation's output words. csd runs the
    segments of both inputs as one set of rows (x's first)."""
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
    var units = lines * nseg
    var rows = 2 * units if op == SIG_OP_CSD else units
    var x = _ptr(p.x)
    var x2 = _ptr(p.w22 if op == SIG_OP_CSD else p.x)  # the address is chosen, not the pointer (lane nf-integrate-1)
    var y = _ptr(p.y)
    var win = _ptr(p.b)
    var stats = List[Float32](length=2 * rows, fill=Float32(0))
    var segs = List[Float32](length=rows * nperseg, fill=Float32(0))
    var spec = List[Float32](length=2 * rows * keep, fill=Float32(0))
    var stp: SigPtr = stats.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var sgp: SigPtr = segs.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var spp: SigPtr = spec.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    if detrend != SIG_DETREND_NONE:

        def stat_task(c: Int) {imm x, imm x2, imm stp, imm nseg, imm n, imm inner, imm nperseg, imm step, imm detrend,
                               imm centre, imm sxx, imm units, imm rows}:
            var hi = min(rows, (c + 1) * SIG_LINE_CHUNK)
            for u in range(c * SIG_LINE_CHUNK, hi):  # the task's segments
                var r = u - units if u >= units else u
                var line = r // nseg
                # two calls, not a pointer chosen by a conditional expression (sig_device.mojo's form)
                if u >= units:
                    welch_stat_point(x2, stp, line, r - line * nseg, u, n, inner, nperseg, step, detrend, centre, sxx)
                else:
                    welch_stat_point(x, stp, line, r - line * nseg, u, n, inner, nperseg, step, detrend, centre, sxx)

        host_parallelize(stat_task, _chunks(rows, SIG_LINE_CHUNK))
    var words = rows * nperseg

    def seg_task(c: Int) {imm x, imm x2, imm sgp, imm win, imm stp, imm nseg, imm n, imm inner, imm nperseg, imm step,
                          imm detrend, imm centre, imm words, imm units, imm edge, imm padtype}:
        var hi = min(words, (c + 1) * SIG_HOST_CHUNK)
        for e in range(c * SIG_HOST_CHUNK, hi):  # the task's segment words
            var u = e // nperseg
            var r = u - units if u >= units else u
            var line = r // nseg
            # two calls, not a pointer chosen by a conditional expression (sig_device.mojo's form)
            if u >= units:
                welch_seg_point(x2, sgp, win, stp, line, r - line * nseg, u, e - u * nperseg, n, inner, nperseg, step,
                                detrend, centre, edge, padtype)
            else:
                welch_seg_point(x, sgp, win, stp, line, r - line * nseg, u, e - u * nperseg, n, inner, nperseg, step,
                                detrend, centre, edge, padtype)

    host_parallelize(seg_task, _chunks(words, SIG_HOST_CHUNK))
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

        host_parallelize(stft_task, _chunks(total, SIG_HOST_CHUNK))
    else:
        var total = lines * keep

        def power_task(c: Int) {imm op, imm spp, imm y, imm nseg, imm keep, imm inner, imm nfft, imm onesided,
                                imm scale, imm total, imm units}:
            var hi = min(total, (c + 1) * SIG_HOST_CHUNK)
            for e in range(c * SIG_HOST_CHUNK, hi):  # the task's output words
                var line = e // keep
                if op == SIG_OP_CSD:
                    csd_point(spp, y, line, e - line * keep, nseg, units, keep, inner, nfft, onesided, scale)
                else:
                    welch_power_point(spp, y, line, e - line * keep, nseg, keep, inner, nfft, onesided, scale)

        host_parallelize(power_task, _chunks(total, SIG_HOST_CHUNK))
    _ = len(stats)  # read by the tasks above
    _ = len(segs)
    _ = len(spec)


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
    var xsub = List[Float32](length=lines * nfft * nseg, fill=Float32(0))
    var xp: SigPtr = xsub.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var dims = List[Int]()
    dims.append(lines)
    dims.append(nfreq)
    dims.append(nseg)
    fft_host_pass(_ptr(p.x), False, dims, FftPass(1, nfft, nfft, True, True, Float32(1.0 / Float64(nfft)), True),
                  False, False, True, xp)
    var y = _ptr(p.y)
    var fac = _ptr(p.b)
    var norm = _ptr(p.c)
    var total = lines * n_out

    def ola_task(c: Int) {imm xp, imm y, imm fac, imm norm, imm nseg, imm nperseg, imm step, imm nfft, imm crop,
                          imm n_out, imm total}:
        var hi = min(total, (c + 1) * SIG_HOST_CHUNK)
        for e in range(c * SIG_HOST_CHUNK, hi):  # the task's output words
            var line = e // n_out
            istft_point(xp, y, fac, norm, line, e - line * n_out, nseg, nperseg, step, nfft, crop, n_out)

    host_parallelize(ola_task, _chunks(total, SIG_HOST_CHUNK))
    _ = len(xsub)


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

        host_parallelize(cusum_task, _chunks(lines, SIG_LINE_CHUNK))
        return
    var total = lines * n_out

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

    host_parallelize(task, _chunks(total, SIG_HOST_CHUNK))


def sig_run_host_words(addr: Int, length: Int) raises:
    """Every program of a job, in order (a driver loop over a transform's levels or scales)."""
    var count = sig_program_count(length)
    for i in range(count):  # driver-loop: over the job's programs (levels, scales, nodes)
        sig_run_host(sig_program_read(addr + 8 * SIG_WORDS * i, SIG_WORDS))
