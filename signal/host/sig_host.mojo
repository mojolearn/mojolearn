# SPDX-License-Identifier: Apache-2.0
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
from signal.sig_body import (
    SigPtr, fir_point, fir_zf_point, iir_line, sos_line, filtfilt_line, sosfiltfilt_line, upfirdn_point,
    welch_stat_point, welch_seg_point, welch_power_point,
)
from signal.sig_plan import (
    SigProgram, SIG_OP_FIR, SIG_OP_IIR, SIG_OP_SOS, SIG_OP_FILTFILT, SIG_OP_SOSFILTFILT, SIG_OP_UPFIRDN, SIG_OP_WELCH,
    welch_centre, welch_sxx,
)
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
    var lines = p.lines()
    var n = p.n
    var n_out = p.n_out
    var inner = p.inner
    var nc = p.nc
    var x = _ptr(p.x)
    var y = _ptr(p.y)
    var b = _ptr(p.b)
    # an absent operand reads a one-word placeholder the bodies never index (their has_* flag is False)
    var spare = List[Float32](length=1, fill=Float32(0))
    var none_ptr: SigPtr = spare.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var has_zi = p.zi != 0
    var has_zf = p.zf != 0
    var zi = _ptr(p.zi) if has_zi else none_ptr
    var zf = _ptr(p.zf) if has_zf else none_ptr
    var a = _ptr(p.a) if p.a != 0 else none_ptr
    var zic = _ptr(p.c) if p.c != 0 else none_ptr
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
    elif p.op == SIG_OP_WELCH:
        _welch_host(p)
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


def _welch_host(p: SigProgram) raises:
    """welch / periodogram on the host column: the segments' trends (one task unit per segment), the detrended and
    windowed segments (one per word), the FFT family's real pass over every segment at once (x_fft/host/fft_host.mojo
    `fft_host_pass`, zero-padded to nfft), the average (one per output word)."""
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
    var centre = welch_centre(nperseg)
    var sxx = welch_sxx(nperseg)
    var units = lines * nseg
    var x = _ptr(p.x)
    var y = _ptr(p.y)
    var win = _ptr(p.b)
    var stats = List[Float32](length=2 * units, fill=Float32(0))
    var segs = List[Float32](length=units * nperseg, fill=Float32(0))
    var spec = List[Float32](length=2 * units * keep, fill=Float32(0))
    var stp: SigPtr = stats.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var sgp: SigPtr = segs.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var spp: SigPtr = spec.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def stat_task(c: Int) {imm x, imm stp, imm nseg, imm n, imm inner, imm nperseg, imm step, imm detrend, imm centre,
                           imm sxx, imm units}:
        var hi = min(units, (c + 1) * SIG_LINE_CHUNK)
        for u in range(c * SIG_LINE_CHUNK, hi):  # the task's segments
            var line = u // nseg
            welch_stat_point(x, stp, line, u - line * nseg, u, n, inner, nperseg, step, detrend, centre, sxx)

    host_parallelize(stat_task, _chunks(units, SIG_LINE_CHUNK))
    var words = units * nperseg

    def seg_task(c: Int) {imm x, imm sgp, imm win, imm stp, imm nseg, imm n, imm inner, imm nperseg, imm step,
                          imm detrend, imm centre, imm words}:
        var hi = min(words, (c + 1) * SIG_HOST_CHUNK)
        for e in range(c * SIG_HOST_CHUNK, hi):  # the task's segment words
            var u = e // nperseg
            var line = u // nseg
            welch_seg_point(x, sgp, win, stp, line, u - line * nseg, u, e - u * nperseg, n, inner, nperseg, step,
                            detrend, centre)

    host_parallelize(seg_task, _chunks(words, SIG_HOST_CHUNK))
    var dims = List[Int]()
    dims.append(units)
    dims.append(nperseg)
    fft_host_pass(sgp, True, dims, FftPass(1, nfft, keep, False, False, Float32(1), False), False, False, False, spp)
    var total = lines * keep

    def power_task(c: Int) {imm spp, imm y, imm nseg, imm keep, imm inner, imm nfft, imm onesided, imm scale,
                            imm total}:
        var hi = min(total, (c + 1) * SIG_HOST_CHUNK)
        for e in range(c * SIG_HOST_CHUNK, hi):  # the task's output words
            var line = e // keep
            welch_power_point(spp, y, line, e - line * keep, nseg, keep, inner, nfft, onesided, scale)

    host_parallelize(power_task, _chunks(total, SIG_HOST_CHUNK))
    _ = len(stats)  # read by the tasks above
    _ = len(segs)
    _ = len(spec)
