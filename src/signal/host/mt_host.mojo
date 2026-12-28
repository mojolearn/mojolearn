# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The multitaper estimators on the host column (lane new-signal, 2026-12-06): signal/multitaper.mojo's bodies and
the welch bodies they share (signal/sig_body.mojo), across the host cores in the units the device launches use, so
every word is the device's (signal/device/mt_device.mojo).

  tapers      signal/host/dpss_host.mojo (scipy's dpss with ratios); the low_bias choice (host, once per call:
              it decides the output's taper count); the kept tapers narrowed to float32 (one task per word chunk)
  means       one task unit per signal (`welch_stat_point`, constant detrend), skipped without remove_dc
  rows        one unit per (signal, taper, sample) word (`welch_seg_point`: the demeaned, tapered sample)
  spectra     the FFT family's real pass over every row at once (x_fft/host/fft_host.mojo `fft_host_pass`)
  output      power: one unit per (signal, frequency); adaptive: one unit per (signal, kept frequency) per stage,
              the iterations a driver loop (serial by nature) joined once per stage, the convergence test a max
              (multitaper.mojo THE ADAPTIVE UNITS); complex: one per (signal, taper, frequency); F-test: one per
              (signal, frequency)
No accelerator import. No module state."""
from core.host_parallel import host_parallelize
from core.soft_f64 import sf64_to_f32
from core.d64_words import dw, dv, dsqrt64  # dsqrt64: the owned float64 sqrt (lane mathlint)
from signal.design_words import DW
from signal.dpss import DPSS_NORM_L2
from signal.host.dpss_host import dpss_host
from signal.sig_body import SigPtr, SIG_DETREND_NONE, SIG_DETREND_CONSTANT, welch_stat_point, welch_seg_point
from core.signal_lengths import PAD_NONE
from signal.sig_plan import welch_centre, welch_sxx
from signal.multitaper import (
    MT_OUTPUT_POWER, MT_OUTPUT_COMPLEX, MT_WARN_ADAPTIVE_FEW_TAPERS, MT_WARN_NOT_CONVERGED, MT_ADAPTIVE_TOL,
    mt_adaptive_ws_words, mt_power_point, mt_complex_point, mt_start_scale, mt_adaptive_grid_point, mt_adaptive_sigma,
    mt_adaptive_start_point, mt_adaptive_weights_point, mt_adaptive_update_point, mt_adaptive_out_point,
    mt_ftest_point, mt_low_bias, mt_weights, mt_adaptive_d_point,
)
from x_fft.fft_plan import FftPass
from x_fft.host.fft_host import fft_host_pass

#: words per host task of the word-parallel stages
comptime MT_CHUNK = 4096
#: signals per host task of the per-signal stages
comptime MT_LINE_CHUNK = 4
#: kept frequencies per host task of an adaptive iteration's stages
comptime MT_FREQ_CHUNK = 256
#: output='ftest' (lane new-signal's addition: Thomson's harmonic F-test)
comptime MT_OUTPUT_FTEST = 2


@always_inline
def _chunks(total: Int, per: Int) -> Int:
    return max((total + per - 1) // per, 0)


@always_inline
def _sp(addr: Int) -> SigPtr:
    """An output's words (written only for a positive count: an empty output's NULL is never read; AUDIT FIX,
    audit-new-signal: f32_ptr refused NULL before the count was known)."""
    return SigPtr(unsafe_from_address=addr)


struct MtRequest(Copyable, Movable):
    """One multitaper call, decided (signal/spectral_entry.mojo): x (S x T float32 words), the plan's numbers, and
    the output addresses (power / complex pairs / F statistics float32; weights float64; amplitudes float32 pairs).
    `kk` and `warn` are written back by the run."""
    var x: Int
    var signals: Int
    var n_times: Int
    var half_nbw: Float64
    var kmax: Int
    var low_bias: Bool
    var remove_dc: Bool
    var adaptive: Bool
    var output: Int
    var max_iter: Int
    var sfreq_div: Float32
    var f_lo: Int
    var nf: Int
    var y: Int
    var weights: Int
    var amp: Int
    var kk: Int
    var warn: Int
    #: THE SPECTRA STAGE (audit-new-csp, for MNE's CSD): the FFT length (0: n_times; MNE's n_fft zero-pads or crops
    #: the tapered rows, the grid is rfftfreq(nfft)); with output complex, `psd` (0: none) also receives the fixed-
    #: weight power estimate from the same spectra (one taper / FFT pass for both), and with `adaptive`, `dk` (0:
    #: none) the final adaptive weights d_k (S x K' x nf float32, MNE `_psd_from_mt_adaptive(return_weights=True)`)
    var nfft: Int
    var psd: Int
    var dk: Int
    #: output complex: the caller's estimate capacity in complex elements and its weights capacity (-1: not checked;
    #: checked in `mt_select` once the kept taper count K' is known)
    var y_capacity: Int
    var weights_capacity: Int
    #: lane w910, the device column alone: bit 0, x lies on the device; bits 1 and 2, y and the amplitudes stay there
    var there: Int

    def __init__(out self):
        self.there = 0
        self.y_capacity = -1
        self.weights_capacity = -1
        self.x = 0
        self.signals = 0
        self.n_times = 0
        self.half_nbw = 4.0
        self.kmax = 1
        self.low_bias = True
        self.remove_dc = True
        self.adaptive = False
        self.output = MT_OUTPUT_POWER
        self.max_iter = 150
        self.sfreq_div = Float32(0)
        self.f_lo = 0
        self.nf = 0
        self.y = 0
        self.weights = 0
        self.amp = 0
        self.kk = 0
        self.warn = 0
        self.nfft = 0
        self.psd = 0
        self.dk = 0


def mt_select(mut req: MtRequest, ratios: List[Float64], mut kept: List[Int], mut lam32: List[Float32],
              mut rt32: List[Float32]) raises -> Float32:
    """The low_bias choice, MNE's adaptive rule (fewer than 3 tapers: not adaptive, with its warning), the weights
    output; 2 / sum lambda. Once per call, both columns. The F-test needs two tapers (its F(2, 2K' - 2) statistic
    has no degrees of freedom with one: AUDIT FIX, audit-new-signal, was a silent 0 / residual)."""
    req.warn |= mt_low_bias(ratios, req.low_bias, kept)
    req.kk = len(kept)
    if req.y_capacity >= 0 and req.y_capacity < req.signals * req.kk * req.nf:
        raise Error("RuntimeError: signal spectral entry: the estimate needs " + String(req.signals * req.kk * req.nf)
                    + " elements, the buffer holds " + String(req.y_capacity))
    if req.weights_capacity >= 0 and req.weights_capacity < req.kk:
        raise Error("RuntimeError: signal spectral entry: weights needs " + String(req.kk) + " elements, the buffer "
                    + "holds " + String(req.weights_capacity))
    if req.output == MT_OUTPUT_FTEST and req.kk < 2:
        raise Error("ValueError: multitaper_ftest: the F-test needs at least 2 tapers (its statistic has 2 and "
                    + "2K-2 degrees of freedom), got " + String(req.kk) + "; use a wider bandwidth or low_bias=False")
    if req.adaptive and req.kk < 3:
        req.warn |= MT_WARN_ADAPTIVE_FEW_TAPERS
        req.adaptive = False
    var rt64 = List[Float64]()
    var two_over = mt_weights(ratios, kept, lam32, rt32, rt64)
    if req.weights != 0:
        var wd = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=req.weights)
        for i in range(req.kk):  # small-loop(the kept tapers)
            wd[unsafe_offset=i] = rt64[i]
    return two_over


def mt_run_host(mut req: MtRequest) raises:
    """psd_array_multitaper (output power / complex) and the F-test on the host column (module note)."""
    var S = req.signals
    var T = req.n_times
    var K = req.kmax
    var tap = List[UInt64](length=max(K * T, 1), fill=0)
    var rat = List[UInt64](length=max(K, 1), fill=0)
    dpss_host(T, dw(req.half_nbw), K, DPSS_NORM_L2, False, True, DW(unsafe_from_address=Int(tap.unsafe_ptr())),
              DW(unsafe_from_address=Int(rat.unsafe_ptr())))
    var ratios = List[Float64]()
    for k in range(K):  # small-loop(the tapers)
        ratios.append(dv(rat[k]))
    var kept = List[Int]()
    var lam32 = List[Float32]()
    var rt32 = List[Float32]()
    var two_over = mt_select(req, ratios, kept, lam32, rt32)
    var kk = req.kk
    # the kept tapers, float32 (the tapered rows' window words), and their DC sums for the F-test
    var t32 = List[Float32](length=max(kk * T, 1), fill=Float32(0))
    var tp = t32.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var kp = kept.copy()
    var kpp = kp.unsafe_ptr()
    var tw = tap.unsafe_ptr()
    var words = kk * T

    def narrow(c: Int) {imm tp, imm tw, imm kpp, imm T, imm words}:
        for e in range(c * MT_CHUNK, min((c + 1) * MT_CHUNK, words)):  # the task's taper words
            var i = e // T
            tp[unsafe_offset=e] = sf64_to_f32(tw[unsafe_offset=kpp[unsafe_offset=i] * T + (e - i * T)])

    host_parallelize(narrow, _chunks(words, MT_CHUNK), 8 * words)
    var x = _sp(req.x)
    var detrend = SIG_DETREND_CONSTANT if req.remove_dc else SIG_DETREND_NONE
    var centre = welch_centre(T)
    var sxx = welch_sxx(T)
    var stats = List[Float32](length=max(2 * S, 1), fill=Float32(0))
    var stp = stats.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    if req.remove_dc:

        def mean_task(c: Int) {imm x, imm stp, imm S, imm T, imm detrend, imm centre, imm sxx}:
            for s in range(c * MT_LINE_CHUNK, min((c + 1) * MT_LINE_CHUNK, S)):  # the task's signals
                welch_stat_point(x, stp, s, 0, s, T, 1, T, T, detrend, centre, sxx)

        host_parallelize(mean_task, _chunks(S, MT_LINE_CHUNK), 4 * S * T)
    var rows = S * kk
    var segs = List[Float32](length=max(rows * T, 1), fill=Float32(0))
    var sgp = segs.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var total = rows * T

    def row_task(c: Int) {imm x, imm sgp, imm tp, imm stp, imm kk, imm T, imm detrend, imm centre, imm total}:
        for e in range(c * MT_CHUNK, min((c + 1) * MT_CHUNK, total)):  # the task's row words
            var row = e // T
            var s = row // kk
            # welch's segment word with unit u = s (its mean) written at row `row`: the segment pointer is moved so
            # that u T + i lands on row T + i (one body: welch_seg_point)
            welch_seg_point(x, sgp.unsafe_offset((row - s) * T), tp.unsafe_offset((row - s * kk) * T), stp, s, 0, s, e - row * T, T, 1, T, T,
                            detrend, centre, 0, PAD_NONE)

    host_parallelize(row_task, _chunks(total, MT_CHUNK), 8 * total)
    # the FFT length (the spectra stage, audit-new-csp): MNE's n_fft crops or zero-pads the tapered rows (FftPass's
    # own crop / pad); every stage after the FFT reads NF where it read T (the grid, DC / Nyquist, sigma^2's grid)
    var NF = req.nfft if req.nfft > 0 else T
    var keep = NF // 2 + 1
    var spec = List[Float32](length=max(2 * rows * keep, 1), fill=Float32(0))
    var spp = spec.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    if rows > 0:
        var dims = List[Int]()
        dims.append(rows)
        dims.append(T)
        fft_host_pass(sgp, True, dims, FftPass(1, NF, keep, False, False, Float32(1), False), False, False, False, spp)
    var y = _sp(req.y)
    var nf = req.nf
    var f_lo = req.f_lo
    var sd = req.sfreq_div
    var lam_l = lam32.copy()
    var rt_l = rt32.copy()
    var lam = lam_l.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var rt = rt_l.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var complex_out = req.output == MT_OUTPUT_COMPLEX
    if complex_out:
        var pairs = rows * nf
        var inv_sqrt2 = Float32(1.0 / dsqrt64(2.0))

        def cplx_task(c: Int) {imm spp, imm y, imm nf, imm kk, imm f_lo, imm keep, imm NF, imm inv_sqrt2, imm sd,
                               imm pairs}:
            for e in range(c * MT_CHUNK, min((c + 1) * MT_CHUNK, pairs)):  # the task's output pairs
                mt_complex_point(spp, y, e, nf, kk, f_lo, keep, NF, inv_sqrt2, sd)

        host_parallelize(cplx_task, _chunks(pairs, MT_CHUNK), 16 * pairs)
        if req.psd != 0:
            # the fixed-weight power from the same spectra (multitaper_jackknife's PSD: one run, not two)
            var py = _sp(req.psd)
            var pouts = S * nf

            def psd_task(c: Int) {imm spp, imm py, imm nf, imm f_lo, imm kk, imm keep, imm NF, imm lam, imm two_over,
                                  imm sd, imm pouts}:
                for e in range(c * MT_CHUNK, min((c + 1) * MT_CHUNK, pouts)):  # the task's output words
                    var s = e // nf
                    mt_power_point(spp, py, s, e - s * nf, f_lo, nf, kk, keep, NF, lam, two_over, sd)

            host_parallelize(psd_task, _chunks(pouts, MT_CHUNK), 16 * pouts * kk)
    if req.output == MT_OUTPUT_FTEST:
        var u0l = List[Float32](length=max(kk, 1), fill=Float32(0))
        for i in range(kk):  # small-loop(the kept tapers): U_k, the float64 sum of the taper's words, rounded once
            var s64 = Float64(0)
            for t in range(T):  # the taper's words, ascending (once per call)
                s64 += dv(tap[kept[i] * T + t])
            u0l[i] = Float32(s64)
        var u0 = u0l.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var amp = _sp(req.amp)
        var outs = S * nf

        def f_task(c: Int) {imm spp, imm y, imm amp, imm nf, imm f_lo, imm kk, imm keep, imm u0, imm outs}:
            for e in range(c * MT_CHUNK, min((c + 1) * MT_CHUNK, outs)):  # the task's (signal, frequency) words
                var s = e // nf
                mt_ftest_point(spp, y, amp, s, e - s * nf, f_lo, nf, kk, keep, u0)

        host_parallelize(f_task, _chunks(outs, MT_CHUNK), 16 * outs * kk)
        _ = len(u0l)
    elif req.adaptive and (not complex_out or req.dk != 0):
        # THE ADAPTIVE UNITS (signal/multitaper.mojo): (signal, frequency) units joined once per iteration; the
        # device runs the same units in one block per signal. With output complex the estimate is not written:
        # the final weights d_k go to req.dk (the adaptive CSD's weights)
        var per = mt_adaptive_ws_words(kk, nf, keep)
        var ws = List[Float32](length=max(S * per, 1), fill=Float32(0))
        var wsp = ws.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var two_over2 = mt_start_scale(lam)
        var grid_units = S * keep

        def grid_task(c: Int) {imm spp, imm wsp, imm per, imm kk, imm nf, imm keep, imm NF, imm lam, imm two_over,
                               imm grid_units}:
            for e in range(c * MT_CHUNK, min((c + 1) * MT_CHUNK, grid_units)):  # the task's (signal, grid f) units
                var s = e // keep
                mt_adaptive_grid_point(spp, wsp.unsafe_offset(s * per), s, e - s * keep, kk, nf, keep, NF, lam, two_over)

        host_parallelize(grid_task, _chunks(grid_units, MT_CHUNK), 16 * grid_units * kk)
        var sig2 = List[Float32](length=max(S, 1), fill=Float32(0))
        var sgv = sig2.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

        def sigma_task(c: Int) {imm wsp, imm per, imm kk, imm nf, imm keep, imm sgv, imm S}:
            for s in range(c * MT_LINE_CHUNK, min((c + 1) * MT_LINE_CHUNK, S)):  # the task's signals
                sgv[unsafe_offset=s] = mt_adaptive_sigma(wsp.unsafe_offset(s * per), kk, nf, keep)

        host_parallelize(sigma_task, _chunks(S, MT_LINE_CHUNK), 8 * S * kk * keep)
        var outs = S * nf

        def start_task(c: Int) {imm spp, imm wsp, imm per, imm f_lo, imm kk, imm nf, imm keep, imm NF, imm lam,
                                imm two_over2, imm outs}:
            for e in range(c * MT_CHUNK, min((c + 1) * MT_CHUNK, outs)):  # the task's (signal, kept f) units
                var s = e // nf
                mt_adaptive_start_point(spp, wsp.unsafe_offset(s * per), s, e - s * nf, f_lo, kk, nf, keep, NF, lam, two_over2)

        host_parallelize(start_task, _chunks(outs, MT_CHUNK), 16 * outs * kk)
        # per signal: live (still iterating) and late (entered the last iteration: MNE's warning); per (signal,
        # frequency chunk): the chunk's largest convergence term
        var nch = _chunks(nf, MT_FREQ_CHUNK)
        var live = List[Int](length=max(S, 1), fill=1)
        var late = List[Int](length=max(S, 1), fill=0)
        var cmax = List[Float32](length=max(S * nch, 1), fill=Float32(0))
        var lvp = live.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var cmp = cmax.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

        def w_task(c: Int) {imm wsp, imm per, imm kk, imm nf, imm nch, imm lam, imm rt, imm sgv, imm lvp, imm cmp}:
            var s = c // nch
            if lvp[unsafe_offset=s] == 0:
                return
            var lo = (c - s * nch) * MT_FREQ_CHUNK
            var worst = Float32(0)
            for fo in range(lo, min(lo + MT_FREQ_CHUNK, nf)):  # the chunk's kept frequencies
                var v = mt_adaptive_weights_point(wsp.unsafe_offset(s * per), fo, kk, nf, lam, rt, sgv[unsafe_offset=s])
                if v > worst:
                    worst = v
            cmp[unsafe_offset=c] = worst

        def u_task(c: Int) {imm spp, imm wsp, imm per, imm f_lo, imm kk, imm nf, imm keep, imm NF, imm nch, imm lvp}:
            var s = c // nch
            if lvp[unsafe_offset=s] == 0:
                return
            var lo = (c - s * nch) * MT_FREQ_CHUNK
            for fo in range(lo, min(lo + MT_FREQ_CHUNK, nf)):  # the chunk's kept frequencies
                mt_adaptive_update_point(spp, wsp.unsafe_offset(s * per), s, fo, f_lo, kk, nf, keep, NF)

        var max_iter = req.max_iter
        for n in range(max_iter):  # driver-loop: over the adaptive iterations (serial by nature: each reads the last P)
            var any_live = False
            for s in range(S):  # the signals' state, one pass per iteration
                if live[s] != 0:
                    any_live = True
                    if n == max_iter - 1:
                        late[s] = 1
            if not any_live:
                break
            host_parallelize(w_task, S * nch, 32 * S * keep * kk)
            for s in range(S):  # the convergence tests: each signal's max over its chunks (exact in any order)
                if live[s] != 0:
                    var worst = Float32(0)
                    for ch in range(nch):  # small-loop(the signal's frequency chunks)
                        if cmax[s * nch + ch] > worst:
                            worst = cmax[s * nch + ch]
                    if worst < MT_ADAPTIVE_TOL:
                        live[s] = 0
            host_parallelize(u_task, S * nch, 8 * S * keep * kk)

        if complex_out:
            var dk = _sp(req.dk)
            var dwords = S * kk * nf

            def d_task(c: Int) {imm wsp, imm per, imm dk, imm kk, imm nf, imm dwords}:
                for e in range(c * MT_CHUNK, min((c + 1) * MT_CHUNK, dwords)):  # the task's weight words
                    mt_adaptive_d_point(wsp, per, dk, e, kk, nf)

            host_parallelize(d_task, _chunks(dwords, MT_CHUNK), 16 * dwords)
        else:

            def o_task(c: Int) {imm wsp, imm per, imm y, imm kk, imm nf, imm sd, imm outs}:
                for e in range(c * MT_CHUNK, min((c + 1) * MT_CHUNK, outs)):  # the task's output words
                    var s = e // nf
                    mt_adaptive_out_point(wsp.unsafe_offset(s * per), y, s, e - s * nf, kk, nf, sd)

            host_parallelize(o_task, _chunks(outs, MT_CHUNK), 16 * outs * kk)
        for s in range(S):  # the signals' warning flags (one pass, after the join)
            if late[s] != 0:
                req.warn |= MT_WARN_NOT_CONVERGED
                break
        _ = len(ws)  # read by the tasks above
        _ = len(sig2)
        _ = len(live)
        _ = len(cmax)
    elif not complex_out:
        var outs = S * nf

        def p_task(c: Int) {imm spp, imm y, imm nf, imm f_lo, imm kk, imm keep, imm NF, imm lam, imm two_over, imm sd,
                            imm outs}:
            for e in range(c * MT_CHUNK, min((c + 1) * MT_CHUNK, outs)):  # the task's output words
                var s = e // nf
                mt_power_point(spp, y, s, e - s * nf, f_lo, nf, kk, keep, NF, lam, two_over, sd)

        host_parallelize(p_task, _chunks(outs, MT_CHUNK), 16 * outs * kk)
    # every buffer below was read by the joined tasks above
    _ = len(tap)
    _ = len(rat)
    _ = len(t32)
    _ = len(kp)
    _ = len(stats)
    _ = len(segs)
    _ = len(spec)
    _ = len(lam_l)
    _ = len(rt_l)
