# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""MULTITAPER SPECTRAL ESTIMATION (lane new-signal, 2026-12-06): mne.time_frequency.psd_array_multitaper's
estimator, its names, defaults and arithmetic, over float32 words like the rest of the signal family, written ONCE
and run by the host column (signal/host/mt_host.mojo) and every device (signal/device/mt_device.mojo).

THE ESTIMATE (MNE's `_compute_mt_params`, `_mt_spectra`, `_psd_from_mt`, `_psd_from_mt_adaptive`). For S signals of
T samples (the leading axes of the caller's array flattened; epochs x channels in an EEG call):
  half-bandwidth  NW = bandwidth T / (2 sfreq) (bandwidth None: NW = 4); NW < 0.5 refused in MNE's words;
  tapers          K = int(2 NW) Slepian tapers, scipy's dpss(T, NW, K, sym=False, norm=2, return_ratios=True)
                  (signal/dpss.mojo); low_bias keeps those with a concentration ratio > 0.9 (none: the most
                  concentrated one, with MNE's warning); K' kept;
  spectra         X_k(f) = rfft((x - mean(x)) w_k)[f] (remove_dc: the mean of the signal, added ascending, as welch's
                  constant detrend: signal/sig_body.mojo `welch_stat_point` / `welch_seg_point`, the SAME bodies),
                  the FFT family's real pass over every (signal, taper) row at once; the DC word and, for even T, the
                  Nyquist word divided by sqrt(2) (MNE), which in |X|^2 is the halving below;
  power           P(f) = 2 sum_k lambda_k |X_k(f)|^2 / sum_k lambda_k   (k ascending; `mt_power_point`)
                  adaptive=True: Thomson's iterative weights per signal (THE ADAPTIVE UNITS, below);
  normalization   'length' as above, 'full' divided by sfreq;
  frequencies     numpy's rfftfreq(T, 1 / sfreq) = i x (1 / (T x (1 / sfreq))), kept where fmin <= f <= fmax (a
                  contiguous range of the one-sided grid; decided on the host in float64, once per call).
output='complex' returns the kept frequencies of the tapered spectra X_k(f) (the DC / Nyquist words divided by
sqrt(2), then by sfreq for 'full') and the weights sqrt(lambda_k).

ADAPTIVE (MNE `_psd_from_mt_adaptive`, max_iter 150 by default): per signal, sigma^2 = the trapezoid of the fixed-
weight estimate over the WHOLE one-sided grid (dx = pi / F, divided by 2 pi: (sum - (first + last) / 2) / (2 F));
the start is the estimate of the first two tapers; then, until max_f mean_k (d_k - d_k')^2 < 1e-10 or max_iter:
  d_k(f) = sqrt(lambda_k) P(f) / (lambda_k P(f) + (1 - lambda_k) sigma^2),  P(f) = 2 sum_k d_k^2 |X_k|^2 / sum_k d_k^2.
The iterations of a signal are serial by nature (each reads the last one's P); within one, the frequencies are
independent units and the convergence test is a max over them (exact in any order), so the stages run one unit per
(signal, kept frequency): the host column joins the units per iteration, the device runs one block per signal with
its threads over the frequencies and a block max (THE ADAPTIVE UNITS below). A signal that ran all max_iter
iterations raises MNE's RuntimeWarning (the result word's bit).

EVERY OPERATION IN ONE ORDER (signal/sig_body.mojo's rules): every product the pinned product `sig_mul`, every sum
flushed (`ftz`), sums over tapers ascending, divisions `identical_div`. Float32 words: MNE computes in float64; the
fixtures' tolerance says so.
"""
from checks.numerics import ftz, identical_div
from core.d64_words import dsqrt64  # the owned float64 sqrt (lane mathlint, 2026-12-09)
from signal.sig_body import SigPtr, sig_mul

#: MNE's adaptive convergence threshold on max_f mean_k err^2
comptime MT_ADAPTIVE_TOL = Float32(1e-10)
#: the result word's bits
comptime MT_WARN_ADAPTIVE_FEW_TAPERS = 1
comptime MT_WARN_LOW_BIAS_NONE = 2
comptime MT_WARN_NOT_CONVERGED = 4
comptime MT_OUTPUT_POWER = 0
comptime MT_OUTPUT_COMPLEX = 1


@always_inline
def mt_adaptive_ws_words(kk: Int, nf: Int, keep: Int) -> Int:
    """Per-signal workspace words of the adaptive estimate: d (K' x F), err (K' x F), P (F), the grid terms (keep)."""
    return 2 * kk * nf + nf + keep


@always_inline
def mt_edge(f: Int, nfft: Int, keep: Int) -> Bool:
    """The DC word, or the Nyquist word of an even transform (MNE divides both by sqrt(2))."""
    return f == 0 or (nfft % 2 == 0 and f == keep - 1)


@always_inline
def mt_abs2(spec: SigPtr, row: Int, f: Int, keep: Int, nfft: Int) -> Float32:
    """|X|^2 of row `row` at frequency f, halved at the DC / Nyquist word ((X / sqrt 2)^2 = X^2 / 2, exact)."""
    var at = 2 * (row * keep + f)
    var re = ftz(spec.unsafe_load(at))
    var im = ftz(spec.unsafe_load(at + 1))
    var p = ftz(sig_mul(re, re) + sig_mul(im, im))
    if mt_edge(f, nfft, keep):
        p = sig_mul(p, Float32(0.5))
    return p


@always_inline
def mt_fixed_power(spec: SigPtr, s: Int, f: Int, kk: Int, keep: Int, nfft: Int, lam: SigPtr, two_over: Float32
                   ) -> Float32:
    """MNE `_psd_from_mt` with weights sqrt(lambda): (sum_k lambda_k |X_k|^2, k ascending) x (2 / sum lambda)."""
    var acc = Float32(0)
    for k in range(kk):  # the tapers, ascending
        acc = ftz(acc + sig_mul(lam.unsafe_load(k), mt_abs2(spec, s * kk + k, f, keep, nfft)))
    return sig_mul(acc, two_over)


@always_inline
def mt_power_point(spec: SigPtr, y: SigPtr, s: Int, fo: Int, f_lo: Int, nf: Int, kk: Int, keep: Int, nfft: Int,
                   lam: SigPtr, two_over: Float32, sfreq_div: Float32):
    """Output word (s, fo) of output='power', adaptive=False: the fixed-weight estimate at grid frequency f_lo + fo,
    divided by sfreq for 'full' (sfreq_div 0: 'length')."""
    var p = mt_fixed_power(spec, s, f_lo + fo, kk, keep, nfft, lam, two_over)
    if sfreq_div != Float32(0):
        p = ftz(identical_div(p, sfreq_div))
    y.unsafe_store(s * nf + fo, p)


@always_inline
def mt_complex_point(spec: SigPtr, y: SigPtr, e: Int, nf: Int, kk: Int, f_lo: Int, keep: Int, nfft: Int,
                     inv_sqrt2: Float32, sfreq_div: Float32):
    """Output pair e = (s kk + k) nf + fo of output='complex': X_k at grid frequency f_lo + fo (the DC / Nyquist word
    times 1 / sqrt(2), MNE's division), divided by sfreq for 'full'; (re, im) at y[2 e], y[2 e + 1]."""
    var row = e // nf
    var fo = e - row * nf
    var f = f_lo + fo
    var at = 2 * (row * keep + f)
    var re = ftz(spec.unsafe_load(at))
    var im = ftz(spec.unsafe_load(at + 1))
    if mt_edge(f, nfft, keep):
        re = sig_mul(re, inv_sqrt2)
        im = sig_mul(im, inv_sqrt2)
    if sfreq_div != Float32(0):
        re = ftz(identical_div(re, sfreq_div))
        im = ftz(identical_div(im, sfreq_div))
    y.unsafe_store(2 * e, re)
    y.unsafe_store(2 * e + 1, im)


# THE ADAPTIVE UNITS (AUDIT FIX, audit-new-signal 2026-12-06: was one serial unit per signal, `mt_adaptive_line`, so
# a call with few signals ran every frequency of every iteration on one core / one GPU thread). An iteration's
# frequencies are independent except for the convergence test, a MAX over them (exact in any order); so each stage
# below is one unit per (signal, kept frequency), the max is the only join, and the words are the serial form's
# words (the same statements per frequency; `mean > worst` from worst = 0, so a NaN mean never wins, as before).
# Per signal workspace (`mt_adaptive_ws_words`): d (K' x F), err (K' x F), P (F), the grid's fixed-weight terms
# (keep words: sigma^2's).


@always_inline
def mt_adaptive_ws_d(ws: SigPtr) -> SigPtr:
    return ws


@always_inline
def mt_adaptive_ws_err(ws: SigPtr, kk: Int, nf: Int) -> SigPtr:
    return ws.unsafe_offset(kk * nf)


@always_inline
def mt_adaptive_ws_p(ws: SigPtr, kk: Int, nf: Int) -> SigPtr:
    return ws.unsafe_offset(2 * kk * nf)


@always_inline
def mt_adaptive_ws_grid(ws: SigPtr, kk: Int, nf: Int) -> SigPtr:
    return ws.unsafe_offset(2 * kk * nf).unsafe_offset(nf)


def mt_start_scale(lam: SigPtr) -> Float32:
    """2 / (lambda_0 + lambda_1): MNE's start estimate's scale (the first two tapers), once per call."""
    return ftz(identical_div(Float32(2), ftz(lam.unsafe_load(0) + lam.unsafe_load(1))))


@always_inline
def mt_adaptive_grid_point(spec: SigPtr, ws: SigPtr, s: Int, f: Int, kk: Int, nf: Int, keep: Int, nfft: Int,
                           lam: SigPtr, two_over: Float32):
    """Signal s's fixed-weight estimate at grid frequency f (0 <= f < keep: the WHOLE one-sided grid) into its
    workspace: sigma^2's terms."""
    mt_adaptive_ws_grid(ws, kk, nf).unsafe_store(f, mt_fixed_power(spec, s, f, kk, keep, nfft, lam, two_over))


def mt_adaptive_sigma(ws: SigPtr, kk: Int, nf: Int, keep: Int) -> Float32:
    """sigma^2 of one signal: the trapezoid of its grid terms, (sum - (first + last) / 2) / (2 keep), the sum
    ascending. Serial by nature (one fixed-order sum of `keep` words, against the iterations' O(K' F) per step)."""
    var grid = mt_adaptive_ws_grid(ws, kk, nf)
    var total = Float32(0)
    for f in range(keep):  # the grid, ascending
        total = ftz(total + grid.unsafe_load(f))
    var trap = ftz(total - sig_mul(ftz(grid.unsafe_load(0) + grid.unsafe_load(keep - 1)), Float32(0.5)))
    return ftz(identical_div(trap, Float32(2 * keep)))


@always_inline
def mt_adaptive_start_point(spec: SigPtr, ws: SigPtr, s: Int, fo: Int, f_lo: Int, kk: Int, nf: Int, keep: Int,
                            nfft: Int, lam: SigPtr, two_over2: Float32):
    """Kept frequency fo of signal s: the start P (the first two tapers' fixed-weight estimate) and err = 0 (MNE's
    zeros_like)."""
    var f = f_lo + fo
    var acc = ftz(sig_mul(lam.unsafe_load(0), mt_abs2(spec, s * kk, f, keep, nfft))
                  + sig_mul(lam.unsafe_load(1), mt_abs2(spec, s * kk + 1, f, keep, nfft)))
    mt_adaptive_ws_p(ws, kk, nf).unsafe_store(fo, sig_mul(acc, two_over2))
    var err = mt_adaptive_ws_err(ws, kk, nf)
    for k in range(kk):  # the tapers
        err.unsafe_store(k * nf + fo, Float32(0))


@always_inline
def mt_adaptive_weights_point(ws: SigPtr, fo: Int, kk: Int, nf: Int, lam: SigPtr, rt: SigPtr, var2: Float32
                              ) -> Float32:
    """An iteration's first stage at kept frequency fo: d_k from P, and the mean over the tapers of (err - d_k)^2
    (the convergence test's term; the caller takes the max over the frequencies)."""
    var d = mt_adaptive_ws_d(ws)
    var err = mt_adaptive_ws_err(ws, kk, nf)
    var p = mt_adaptive_ws_p(ws, kk, nf).unsafe_load(fo)
    var msum = Float32(0)
    for k in range(kk):  # the tapers, ascending
        var lk = lam.unsafe_load(k)
        var den = ftz(sig_mul(lk, p) + sig_mul(ftz(Float32(1) - lk), var2))
        var dk = sig_mul(ftz(identical_div(p, den)), rt.unsafe_load(k))
        var e = ftz(err.unsafe_load(k * nf + fo) - dk)
        msum = ftz(msum + sig_mul(e, e))
        d.unsafe_store(k * nf + fo, dk)
    return ftz(identical_div(msum, Float32(kk)))


@always_inline
def mt_adaptive_update_point(spec: SigPtr, ws: SigPtr, s: Int, fo: Int, f_lo: Int, kk: Int, nf: Int, keep: Int,
                             nfft: Int):
    """An iteration's second stage at kept frequency fo (the signal did not converge): P from these weights,
    err = d."""
    var d = mt_adaptive_ws_d(ws)
    var err = mt_adaptive_ws_err(ws, kk, nf)
    var f = f_lo + fo
    var num = Float32(0)
    var den = Float32(0)
    for k in range(kk):  # the tapers, ascending
        var dk = d.unsafe_load(k * nf + fo)
        var d2 = sig_mul(dk, dk)
        num = ftz(num + sig_mul(d2, mt_abs2(spec, s * kk + k, f, keep, nfft)))
        den = ftz(den + d2)
        err.unsafe_store(k * nf + fo, dk)
    mt_adaptive_ws_p(ws, kk, nf).unsafe_store(fo, sig_mul(ftz(identical_div(num, den)), Float32(2)))


@always_inline
def mt_adaptive_out_point(ws: SigPtr, y: SigPtr, s: Int, fo: Int, kk: Int, nf: Int, sfreq_div: Float32):
    """Output word (s, fo) of the adaptive estimate, divided by sfreq for 'full'."""
    var p = mt_adaptive_ws_p(ws, kk, nf).unsafe_load(fo)
    if sfreq_div != Float32(0):
        p = ftz(identical_div(p, sfreq_div))
    y.unsafe_store(s * nf + fo, p)


# ---------------------------------------------------------------- the Thomson F-test for line components


@always_inline
def mt_ftest_point(spec: SigPtr, fstat: SigPtr, amp: SigPtr, s: Int, fo: Int, f_lo: Int, nf: Int, kk: Int, keep: Int,
                   u0: SigPtr):
    """Thomson's harmonic F-test at grid frequency f = f_lo + fo of signal s (Thomson 1982; nitime / Prieto's
    `ftest`): with U_k = sum_t w_k(t) (the taper's DC value: zero for the odd tapers),
        mu = sum_k U_k X_k / sum_k U_k^2                  (the line's complex amplitude)
        F  = (K' - 1) |mu|^2 sum_k U_k^2 / sum_k |X_k - mu U_k|^2
    an F(2, 2K' - 2) statistic under the null of no line. The raw tapered spectra (no DC / Nyquist halving: the test
    is a ratio). amp[2 (s nf + fo)] = (re, im) of mu."""
    var f = f_lo + fo
    var u2 = Float32(0)
    var nr = Float32(0)
    var ni = Float32(0)
    for k in range(kk):  # the tapers, ascending
        var u = u0.unsafe_load(k)
        var at = 2 * ((s * kk + k) * keep + f)
        u2 = ftz(u2 + sig_mul(u, u))
        nr = ftz(nr + sig_mul(u, ftz(spec.unsafe_load(at))))
        ni = ftz(ni + sig_mul(u, ftz(spec.unsafe_load(at + 1))))
    var mr = ftz(identical_div(nr, u2))
    var mi = ftz(identical_div(ni, u2))
    var resid = Float32(0)
    for k in range(kk):  # the residual power, tapers ascending
        var u = u0.unsafe_load(k)
        var at = 2 * ((s * kk + k) * keep + f)
        var rr = ftz(ftz(spec.unsafe_load(at)) - sig_mul(mr, u))
        var ri = ftz(ftz(spec.unsafe_load(at + 1)) - sig_mul(mi, u))
        resid = ftz(resid + ftz(sig_mul(rr, rr) + sig_mul(ri, ri)))
    var m2 = ftz(sig_mul(mr, mr) + sig_mul(mi, mi))
    var num = sig_mul(sig_mul(Float32(kk - 1), m2), u2)
    var o = s * nf + fo
    fstat.unsafe_store(o, ftz(identical_div(num, resid)))
    amp.unsafe_store(2 * o, mr)
    amp.unsafe_store(2 * o + 1, mi)


@always_inline
def mt_adaptive_d_point(ws: SigPtr, per: Int, dk: SigPtr, e: Int, kk: Int, nf: Int):
    """Word e = (s K' + k) nf + fo of the adaptive weights handed out (audit-new-csp, MNE `_psd_from_mt_adaptive(...,
    return_weights=True)`: the last d_k of the iterations, the one the convergence test read): signal s's d_k at its
    kept frequency fo, from its workspace (`per` words a signal)."""
    var s = e // (kk * nf)
    var kf = e - s * kk * nf
    dk.unsafe_store(e, mt_adaptive_ws_d(ws.unsafe_offset(s * per)).unsafe_load(kf))


# ---------------------------------------------------------------- the host decisions (once per call)


struct MtPlan(Movable):
    """What a multitaper call decides before any signal word is read (once per call, float64 on the host): the
    half-bandwidth, the taper count, the kept frequency range and the frequencies."""
    var half_nbw: Float64
    var kmax: Int
    var nfft: Int
    var keep: Int
    var f_lo: Int
    var nf: Int
    var freqs: List[Float64]

    def __init__(out self):
        self.half_nbw = 4.0
        self.kmax = 8
        self.nfft = 0
        self.keep = 0
        self.f_lo = 0
        self.nf = 0
        self.freqs = List[Float64]()


def _py_float(v: Float64) -> String:
    """A float as the refusal prints it (Python's repr for the values these texts show)."""
    return String(v)


def mt_plan(n_times: Int, sfreq: Float64, has_bandwidth: Bool, bandwidth: Float64, fmin: Float64, fmax: Float64,
            n_fft: Int = 0) raises -> MtPlan:
    """MNE `_compute_mt_params` and psd_array_multitaper's frequency mask, in MNE's order and words. n_fft > 0 (the
    CSD's, audit-new-csp): the tapers stay n_times long, the grid is rfftfreq(n_fft) (MtRequest.nfft)."""
    var p = MtPlan()
    if has_bandwidth:
        p.half_nbw = bandwidth * Float64(n_times) / (2.0 * sfreq)
    if p.half_nbw < 0.5:
        raise Error("ValueError: bandwidth value " + _py_float(bandwidth) + " yields a normalized half-bandwidth of "
                    + _py_float(p.half_nbw) + " < 0.5, use a value of at least " + _py_float(sfreq / Float64(n_times)))
    if n_times <= 1:
        # MNE's dpss_windows: N <= 1 is ONE taper of ones with ratio 1, before scipy's checks (AUDIT FIX,
        # audit-new-signal: was scipy's Kmax refusal, and with it int(2 NW) tapers of ones)
        p.kmax = 1
    else:
        p.kmax = Int(2.0 * p.half_nbw)
        # scipy's dpss refusals (MNE passes them through): Kmax <= M, NW < M / 2
        if not (0 < p.kmax and p.kmax <= n_times):
            raise Error("ValueError: Kmax must be greater than 0 and less than M")
        if p.half_nbw >= Float64(n_times) / 2.0:
            raise Error("ValueError: NW must be less than M/2.")
    p.nfft = n_fft if n_fft > 0 else n_times
    p.keep = p.nfft // 2 + 1
    # numpy rfftfreq(n, d): val = 1.0 / (n * d); results = arange(N) * val
    var val = 1.0 / (Float64(p.nfft) * (1.0 / sfreq))
    var lo = -1
    for i in range(p.keep):  # the grid (once per call; the mask is a contiguous range)
        var f = Float64(i) * val
        if f >= fmin and f <= fmax:
            if lo < 0:
                lo = i
            p.freqs.append(f)
    p.f_lo = max(lo, 0)
    p.nf = len(p.freqs)
    return p^


def mt_low_bias(ratios: List[Float64], low_bias: Bool, mut kept: List[Int]) -> Int:
    """MNE `dpss_windows`' low_bias: the tapers with a ratio > 0.9, in order; none: the most concentrated (argmax,
    first of ties) and MT_WARN_LOW_BIAS_NONE. Without low_bias every taper. Returns the warning bits."""
    kept.clear()
    if not low_bias:
        for k in range(len(ratios)):  # small-loop(the tapers)
            kept.append(k)
        return 0
    for k in range(len(ratios)):  # small-loop(the tapers)
        if ratios[k] > 0.9:
            kept.append(k)
    if len(kept) > 0:
        return 0
    var best = 0
    for k in range(1, len(ratios)):  # small-loop(the tapers)
        if ratios[k] > ratios[best]:
            best = k
    kept.append(best)
    return MT_WARN_LOW_BIAS_NONE


def mt_weights(ratios: List[Float64], kept: List[Int], mut lam32: List[Float32], mut rt32: List[Float32],
               mut rt64: List[Float64]) -> Float32:
    """The kept tapers' lambda (float32), sqrt(lambda) (float32 and the float64 `weights` output) and 2 / sum lambda
    (the float64 sum of the kept ratios ascending, rounded once)."""
    var s = Float64(0)
    lam32.clear()
    rt32.clear()
    rt64.clear()
    for i in range(len(kept)):  # small-loop(the kept tapers)
        var l = ratios[kept[i]]
        s += l
        lam32.append(Float32(l))
        var r = dsqrt64(l)
        rt64.append(r)
        rt32.append(Float32(r))
    return Float32(2.0 / s)
