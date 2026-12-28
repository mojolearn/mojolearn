# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE MULTITAPER CROSS-SPECTRA, TIME-FREQUENCY AND JACKKNIFE (lane new-csp, 2026-12-06), on NEW-SIGNAL's multitaper
estimator (signal/multitaper.mojo, signal/host/mt_host.mojo, signal/device/mt_device.mojo: CALLED, never copied):

  csd_array_multitaper   MNE's cross-spectral density of epochs: the tapered spectra X_{e,c,k}(f) are
                         psd_array_multitaper's output='complex' (its tapers, low_bias, remove_dc, the DC / Nyquist
                         words divided by sqrt 2) for every (epoch, channel) signal; then (MNE `_csd_from_mt`,
                         `_csd_multitaper`, averaged over epochs)
                             S_ij(f) = 2 / (sum_k lambda_k) sum_e sum_k lambda_k X_{e,i,k}(f) conj(X_{e,j,k}(f)) / (sfreq E)
                         (`csd_cell`: epochs then tapers ascending), the frequencies f > 0 with fmin <= f <= fmax.
  coherence_multitaper   |S_ij(f)| / sqrt(S_ii(f) S_jj(f)) of that CSD (mne-connectivity's 'coh' over epochs).
  tfr_array_multitaper   MNE's multitaper time-frequency transform: for each frequency f the tapered complex
                         wavelets W_{m,f}(t) = exp(2 pi i f (t - t_win / 2)) w_m(t), t = 0, 1 / sfreq, ... < t_win =
                         n_cycles / f, w_m the DPSS of half-bandwidth time_bandwidth / 2 (floor(time_bandwidth - 1)
                         tapers, low_bias), less their mean (zero_mean), divided by sqrt(0.5) |W|; each signal
                         convolved with each wavelet, centred ('same'), decimated; output 'power' (the multitaper
                         estimate, Thomson 1982: sum over tapers of lambda_m |.|^2, each taper's spectrum weighted by
                         its concentration, over sum lambda, times 2 for the one-sided spectrum when M > 1; one taper
                         is lambda_1 |.|^2, as MNE writes it: each tfr times sqrt(lambda_m) before the square), 'avg_power' (and over epochs),
                         'itc' (|mean over epochs of tfr / |tfr||, SUMMED over the tapers), 'avg_power_itc' (power + i
                         itc / M). The wavelets read no data word: they are designed
                         ONCE per call on the host in float64 WORDS (core/d64_words.mojo, core/d64_math.mojo `dsinpi`
                         / `dcospi`, signal/host/dpss_host.mojo: the same bits on every host CPU) and narrowed to
                         float32 pairs; the convolutions run as one unit per output word on the host cores or the
                         device (`tfr_conv`: the wavelet's taps ascending).
  multitaper_jackknife   Thomson's jackknife over the tapers (nitime `jackknifed_sdf_variance`, non-adaptive): the K
                         leave-one-out estimates 2 sum_{k != i} lambda_k^2 |X_k|^2 / sum_{k != i} lambda_k^2 (nitime's
                         weights, the eigenvalues themselves), their logs' squared deviations from their mean summed
                         times (K - 1)^2 / (K (K - 0.5)): the variance of log PSD; the confidence interval PSD
                         exp(-+ q sqrt(var)), q Student's t quantile at 1 - alpha / 2 with K - 1 degrees of freedom
                         (core/tails64.mojo `student_ppf`, the one tail body, computed once per call in float64 and rounded once to float32; lane w530-t2, bits change), PSD psd_array_multitaper's own words.

EVERY OPERATION IN ONE ORDER: the x_prep primitives (flushed, the product rounded before the add), sums ascending; the
same bodies on the host column and every device.
"""
from core.d64_words import D64, D64_ZERO, dw, dv, dadd, dsub, dmul, ddiv, dsqrt
from core.d64_math import dsinpi, dcospi
from core.soft_f64 import sf64_to_f32
from core.host_parallel import host_parallelize
from x_prep.common import FP
from x_prep.prims import add, sub, mul, div, sqrtf, logf, expf
from signal.design_words import DW
from signal.dpss import DPSS_NORM_L2
from signal.host.dpss_host import dpss_host

#: tfr_array_multitaper's outputs (MNE's names)
comptime TFR_COMPLEX = 0
comptime TFR_PHASE = 1
comptime TFR_POWER = 2
comptime TFR_AVG_POWER = 3
comptime TFR_ITC = 4
comptime TFR_AVG_POWER_ITC = 5
comptime TFR_OUTPUTS = 6


# ---------------------------------------------------------------- the bodies


@always_inline
def csd_cell(y: FP, lam: FP, epochs: Int, c: Int, kk: Int, nf: Int, fo: Int, i: Int, j: Int, scale: Float32
             ) -> Tuple[Float32, Float32]:
    """S_ij at kept frequency fo from the tapered spectra y (psd_array_multitaper's output='complex': pair
    ((s kk + k) nf + fo) of signal s = e c + channel): sum_e sum_k lambda_k a conj(b), times `scale` = 2 /
    (sum lambda sfreq E). Epochs then tapers ascending."""
    var re = Float32(0)
    var im = Float32(0)
    for e in range(epochs):  # the epochs, ascending
        for k in range(kk):  # the tapers, ascending
            var a = 2 * (((e * c + i) * kk + k) * nf + fo)
            var b = 2 * (((e * c + j) * kk + k) * nf + fo)
            var ar = y.unsafe_load(a)
            var ai = y.unsafe_load(a + 1)
            var br = y.unsafe_load(b)
            var bi = y.unsafe_load(b + 1)
            var l = lam.unsafe_load(k)
            re = add(re, mul(l, add(mul(ar, br), mul(ai, bi))))
            im = add(im, mul(l, sub(mul(ai, br), mul(ar, bi))))
    return (mul(re, scale), mul(im, scale))


@always_inline
def csd_cell_adaptive(y: FP, dk: FP, epochs: Int, c: Int, kk: Int, nf: Int, fo: Int, i: Int, j: Int, scale: Float32
                      ) -> Tuple[Float32, Float32]:
    """S_ij at kept frequency fo with the adaptive weights (MNE `_csd_multitaper(adaptive=True)` through
    `_csd_from_mt`: each epoch's 2 sum_k w_ik w_jk X_ik conj(X_jk) / (sqrt(sum_k w_ik^2) sqrt(sum_k w_jk^2)), the
    epochs summed, times `scale` = 1 / (sfreq E)); w the runner's d_k at ((s kk + k) nf + fo) for signal s = e c +
    channel. Epochs then tapers ascending (audit-new-csp)."""
    var re = Float32(0)
    var im = Float32(0)
    for e in range(epochs):  # the epochs, ascending
        var sr = Float32(0)
        var si = Float32(0)
        var wi2 = Float32(0)
        var wj2 = Float32(0)
        for k in range(kk):  # the tapers, ascending
            var a = 2 * (((e * c + i) * kk + k) * nf + fo)
            var b = 2 * (((e * c + j) * kk + k) * nf + fo)
            var wi = dk.unsafe_load(((e * c + i) * kk + k) * nf + fo)
            var wj = dk.unsafe_load(((e * c + j) * kk + k) * nf + fo)
            var ar = y.unsafe_load(a)
            var ai = y.unsafe_load(a + 1)
            var br = y.unsafe_load(b)
            var bi = y.unsafe_load(b + 1)
            var ww = mul(wi, wj)
            sr = add(sr, mul(ww, add(mul(ar, br), mul(ai, bi))))
            si = add(si, mul(ww, sub(mul(ai, br), mul(ar, bi))))
            wi2 = add(wi2, mul(wi, wi))
            wj2 = add(wj2, mul(wj, wj))
        var g = div(Float32(2), mul(sqrtf(wi2), sqrtf(wj2)))
        re = add(re, mul(sr, g))
        im = add(im, mul(si, g))
    return (mul(re, scale), mul(im, scale))


@always_inline
def coherence_cell(csd: FP, c: Int, fo: Int, i: Int, j: Int) -> Float32:
    """|S_ij| / sqrt(S_ii S_jj) at frequency fo (csd: [f, c, c, 2]; the diagonal is real)."""
    var at = 2 * ((fo * c + i) * c + j)
    var re = csd.unsafe_load(at)
    var im = csd.unsafe_load(at + 1)
    var ii = csd.unsafe_load(2 * ((fo * c + i) * c + i))
    var jj = csd.unsafe_load(2 * ((fo * c + j) * c + j))
    return div(sqrtf(add(mul(re, re), mul(im, im))), sqrtf(mul(ii, jj)))


@always_inline
def tfr_conv(x: FP, s: Int, t: Int, wv: FP, wo: Int, length: Int, tt: Int) -> Tuple[Float32, Float32]:
    """np.convolve(x_s, W, 'same')[tt] (MNE `_cwt_gen`, mode 'same': the full convolution from (L - 1) // 2): sum over
    the taps j ascending of W[j] x[tt + (L - 1) // 2 - j] where that sample exists. W at wo: L (re, im) pairs."""
    var re = Float32(0)
    var im = Float32(0)
    var centre = tt + (length - 1) // 2
    for j in range(length):  # the wavelet's taps, ascending
        var k = centre - j
        if k < 0 or k >= t:
            continue
        var v = x.unsafe_load(s * t + k)
        re = add(re, mul(wv.unsafe_load(wo + 2 * j), v))
        im = add(im, mul(wv.unsafe_load(wo + 2 * j + 1), v))
    return (re, im)


@always_inline
def tfr_power_cell(x: FP, s: Int, t: Int, wv: FP, wo: FP, wl: FP, nf: Int, tapers: Int, fo: Int, tt: Int
                   ) -> Float32:
    """output='power' of signal s at frequency fo, time tt: sum over the tapers of g_{m,fo} |conv|^2, g the taper
    weight of `TfrWavelets` (MNE 1.13 `_time_frequency_loop`: each taper's tfr times sqrt(lambda_m), then the sum
    times 2 / sum lambda when the tapers exceed 1). Wavelet (m, fo) at wv + wo[m nf + fo], its weight
    wo[tapers nf + m nf + fo], its length wl[fo]."""
    var p = Float32(0)
    var length = Int(wl.unsafe_load(fo))
    for m in range(tapers):  # the tapers, ascending
        var z = tfr_conv(x, s, t, wv, Int(wo.unsafe_load(m * nf + fo)), length, tt)
        p = add(p, mul(wo.unsafe_load(tapers * nf + m * nf + fo), add(mul(z[0], z[0]), mul(z[1], z[1]))))
    return p


@always_inline
def tfr_avg_cell(x: FP, ch: Int, c: Int, epochs: Int, t: Int, wv: FP, wo: FP, wl: FP, nf: Int, tapers: Int, fo: Int,
                 tt: Int, output: Int) -> Tuple[Float32, Float32]:
    """output 'avg_power' / 'itc' / 'avg_power_itc' of channel ch at (fo, tt) (MNE `_time_frequency_loop`): per taper
    the power summed over the epochs and |sum over the epochs of tfr / |tfr|| (the ITC), each over the epochs, then
    over the tapers: the power weighted by g_{m,fo} (`tfr_power_cell`), the ITC summed over the tapers (MNE 1.13
    divides it by the taper count only for 'avg_power_itc'; a taper weight does not change tfr / |tfr|). Returns
    (power, itc)."""
    var length = Int(wl.unsafe_load(fo))
    var pw = Float32(0)
    var itc = Float32(0)
    for m in range(tapers):  # the tapers, ascending
        var wo_m = Int(wo.unsafe_load(m * nf + fo))
        var g = wo.unsafe_load(tapers * nf + m * nf + fo)
        var pm = Float32(0)
        var pr = Float32(0)
        var pi = Float32(0)
        for e in range(epochs):  # the epochs, ascending
            var z = tfr_conv(x, e * c + ch, t, wv, wo_m, length, tt)
            var a2 = add(mul(z[0], z[0]), mul(z[1], z[1]))
            if output != TFR_ITC:
                pm = add(pm, a2)
            if output != TFR_AVG_POWER:
                var a = sqrtf(a2)
                pr = add(pr, div(z[0], a))
                pi = add(pi, div(z[1], a))
        pw = add(pw, mul(g, pm))
        if output != TFR_AVG_POWER:
            itc = add(itc, sqrtf(add(mul(pr, pr), mul(pi, pi))))
    var fe = Float32(epochs)
    pw = div(pw, fe)
    itc = div(itc, fe)
    if tapers > 1 and output == TFR_AVG_POWER_ITC:
        itc = div(itc, Float32(tapers))
    return (pw, itc)


@always_inline
def jackknife_cell(y: FP, lam: FP, s: Int, kk: Int, nf: Int, fo: Int) -> Float32:
    """nitime's jackknifed variance of log PSD of signal s at fo (module note), from the tapered spectra y
    (output='complex' pairs) and lambda: every leave-one-out estimate's log, then their squared deviations."""
    var mean = Float32(0)
    for i in range(kk):  # the left-out taper
        mean = add(mean, logf(_leave_one_out(y, lam, s, kk, nf, fo, i)))
    mean = div(mean, Float32(kk))
    var v = Float32(0)
    for i in range(kk):  # the left-out taper
        var d = sub(logf(_leave_one_out(y, lam, s, kk, nf, fo, i)), mean)
        v = add(v, mul(d, d))
    var fk = Float32(kk)
    var factor = div(mul(sub(fk, Float32(1)), sub(fk, Float32(1))), mul(fk, sub(fk, Float32(0.5))))
    return mul(v, factor)


@always_inline
def _leave_one_out(y: FP, lam: FP, s: Int, kk: Int, nf: Int, fo: Int, out_k: Int) -> Float32:
    """2 sum_{k != out_k} lambda_k^2 |X_k|^2 / sum_{k != out_k} lambda_k^2, tapers ascending."""
    var num = Float32(0)
    var den = Float32(0)
    for k in range(kk):  # the tapers, ascending
        if k == out_k:
            continue
        var at = 2 * ((s * kk + k) * nf + fo)
        var re = y.unsafe_load(at)
        var im = y.unsafe_load(at + 1)
        var l = lam.unsafe_load(k)
        var l2 = mul(l, l)
        num = add(num, mul(l2, add(mul(re, re), mul(im, im))))
        den = add(den, l2)
    return mul(Float32(2), div(num, den))


@always_inline
def jackknife_ci(psd: Float32, var_: Float32, q: Float32, upper: Bool) -> Float32:
    """PSD exp(+- q sqrt(var)) (the interval on the log scale)."""
    var half = mul(q, sqrtf(var_))
    return mul(psd, expf(half if upper else sub(Float32(0), half)))


# ---------------------------------------------------------------- the wavelet plan (host, once per call, no data)


struct TfrWavelets(Movable):
    """The tapered wavelets of a call: `words` (re, im) float32 pairs end to end, `offset[m nf + f]` the first WORD
    of wavelet (m, f) (as float32 words: exact up to 2^24), then at `offset[M nf + m nf + f]` the power weight
    g_{m,f} of taper m at frequency f (MNE 1.13 `_make_dpss(return_weights=True)` sqrt(lambda_m) on each tfr and
    `_time_frequency_loop`'s 2 / sum lambda: g = 2 lambda_m / sum_k lambda_k for M > 1, lambda_0 for M = 1; one list,
    so the columns read the weights through the offsets they already hold), `length[f]` its taps, `tapers` M."""
    var words: List[Float32]
    var offset: List[Float32]
    var length: List[Float32]
    var tapers: Int
    var longest: Int

    def __init__(out self):
        self.words = List[Float32]()
        self.offset = List[Float32]()
        self.length = List[Float32]()
        self.tapers = 0
        self.longest = 0


def tfr_wavelet_length(sfreq: Float64, freq: Float64, n_cycles: Float64) -> Int:
    """len(np.arange(0.0, t_win, 1.0 / sfreq)) with t_win = n_cycles / freq: ceil(t_win / (1 / sfreq))."""
    var step = 1.0 / sfreq
    var t_win = n_cycles / freq
    var q = t_win / step
    var n = Int(q)
    if Float64(n) < q:
        n += 1
    return max(n, 0)


def tfr_wavelets(sfreq: Float64, freqs: List[Float64], n_cycles: List[Float64], time_bandwidth: Float64,
                 zero_mean: Bool, n_times: Int, use_fft: Bool) raises -> TfrWavelets:
    """MNE `_make_dpss` (module note) in its order and words: the refusals, then every (taper, frequency) wavelet.
    Once per call, no data word: the frequencies' tapers one design after another (each split across the host cores
    by dpss_host), then the M F wavelets as independent units across the host cores."""
    for i in range(len(freqs)):  # small-loop(the frequencies)
        if not (freqs[i] > 0.0):
            raise Error("ValueError: all frequencies in 'freqs' must be greater than 0.")
    if time_bandwidth < 2.0:
        raise Error("ValueError: time_bandwidth should be >= 2.0 for good tapers")
    var n_taps = Int(time_bandwidth - 1.0)  # floor of a value >= 1
    if len(n_cycles) != 1 and len(n_cycles) != len(freqs):
        raise Error("ValueError: n_cycles should be fixed or defined for each frequency.")
    var nf = len(freqs)
    var w = TfrWavelets()
    w.tapers = n_taps
    w.offset = List[Float32](length=2 * n_taps * nf, fill=Float32(0))  # the offsets, then the power weights
    w.length = List[Float32](length=nf, fill=Float32(0))
    var half_nbw = time_bandwidth / 2.0
    var short = -1
    # PHASE 1, per frequency: its length, its tapers (dpss_host splits each design across the host cores) and the
    # places of its wavelets' words (frequency-major, then the tapers: the order they were appended in before).
    # PHASE 2: every (frequency, taper) wavelet is an independent unit across the host cores (care-signal: was a
    # serial loop over them; the same words, each unit's arithmetic unchanged).
    var held = List[List[UInt64]]()          # each kept frequency's tapers (n_taps x length words)
    var tap_addr = List[Int](length=max(nf, 1), fill=0)
    var lengths = List[Int](length=max(nf, 1), fill=0)
    var t_wins = List[D64](length=max(nf, 1), fill=D64_ZERO)
    var two_fs = List[D64](length=max(nf, 1), fill=D64_ZERO)
    var unit_at = List[Int](length=max(n_taps * nf, 1), fill=-1)   # unit f n_taps + m: its first word, -1 none
    var total = 0
    for f in range(nf):  # driver-loop: over the frequencies (one design each, split across the cores inside)
        var nc = n_cycles[f] if len(n_cycles) > 1 else n_cycles[0]
        var length = tfr_wavelet_length(sfreq, freqs[f], nc)
        w.length[f] = Float32(length)
        w.longest = max(w.longest, length)
        var taps = List[UInt64](length=max(n_taps * length, 1), fill=0)
        var ratios = List[UInt64](length=max(n_taps, 1), fill=0)
        if length > 0:
            dpss_host(length, dw(half_nbw), n_taps, DPSS_NORM_L2, False, True,
                      DW(unsafe_from_address=Int(taps.unsafe_ptr())), DW(unsafe_from_address=Int(ratios.unsafe_ptr())))
        # MNE's dpss_windows(low_bias=True): the tapers above 0.9; none: the most concentrated (MNE then indexes
        # tapers[m] for m < floor(tb - 1), so fewer kept tapers is its IndexError)
        var kept = List[Int]()
        for k in range(n_taps):  # small-loop(the tapers)
            if dv(ratios[k]) > 0.9:
                kept.append(k)
        if len(kept) == 0:
            var best = 0
            for k in range(1, n_taps):  # small-loop(the tapers)
                if dv(ratios[k]) > dv(ratios[best]):
                    best = k
            kept.append(best)
        if len(kept) < n_taps:
            # MNE's loops are taper-major: the first failure is at taper m = the smallest kept count over the
            # frequencies, at the first frequency keeping that few (raised after this loop; no wavelet is built)
            if short < 0 or len(kept) < short:
                short = len(kept)
            continue
        # every taper kept: kept[m] == m, taper m's words at m length
        lengths[f] = length
        t_wins[f] = dw(nc / freqs[f])
        two_fs[f] = dw(2.0 * freqs[f])
        held.append(taps^)
        tap_addr[f] = Int(held[len(held) - 1].unsafe_ptr())  # the list's words do not move with the outer list
        var lam_sum = D64_ZERO
        for m in range(n_taps):  # small-loop(the tapers): sum lambda, ascending
            lam_sum = dadd(lam_sum, ratios[m])
        for m in range(n_taps):  # small-loop(the tapers): each wavelet's place and power weight
            w.offset[m * nf + f] = Float32(total)
            var g = ratios[m] if n_taps == 1 else ddiv(dmul(dw(2.0), ratios[m]), lam_sum)
            w.offset[n_taps * nf + m * nf + f] = sf64_to_f32(g)
            unit_at[f * n_taps + m] = total
            total += 2 * length
    if short >= 0:
        raise Error("IndexError: index " + String(short) + " is out of bounds for axis 0 with size " + String(short))
    w.words = List[Float32](length=total, fill=Float32(0))
    var wp = FP(unsafe_from_address=Int(w.words.unsafe_ptr()))
    var tap_p = MutPointer[Int, MutAnyOrigin](unsafe_from_address=Int(tap_addr.unsafe_ptr()))
    var len_p = MutPointer[Int, MutAnyOrigin](unsafe_from_address=Int(lengths.unsafe_ptr()))
    var at_p = MutPointer[Int, MutAnyOrigin](unsafe_from_address=Int(unit_at.unsafe_ptr()))
    var tw_p = DW(unsafe_from_address=Int(t_wins.unsafe_ptr()))
    var tf_p = DW(unsafe_from_address=Int(two_fs.unsafe_ptr()))
    var step = dw(1.0 / sfreq)

    def wavelet(u: Int) {imm wp, imm tap_p, imm len_p, imm at_p, imm tw_p, imm tf_p, imm step, imm n_taps,
                         imm zero_mean}:
        var at = at_p[unsafe_offset=u]
        var f = u // n_taps
        var length = len_p[unsafe_offset=f]
        if at < 0 or length <= 0:
            return  # no wavelet (a zero-length one writes no word)
        var m = u - f * n_taps
        var taps = DW(unsafe_from_address=tap_p[unsafe_offset=f])
        var two_f = tf_p[unsafe_offset=f]
        var half_win = ddiv(tw_p[unsafe_offset=f], dw(2.0))
        var re = List[D64](length=length, fill=D64_ZERO)   # this unit's own words
        var im = List[D64](length=length, fill=D64_ZERO)
        var sr = D64_ZERO
        var si = D64_ZERO
        for k in range(length):  # the taps
            var tk = dmul(dw(Float64(k)), step)
            var ang = dmul(two_f, dsub(tk, half_win))  # 2 f (t - t_win / 2): the angle over pi
            var tap = taps[unsafe_offset=m * length + k]
            re[k] = dmul(dcospi(ang), tap)
            im[k] = dmul(dsinpi(ang), tap)
            sr = dadd(sr, re[k])
            si = dadd(si, im[k])
        if zero_mean:
            var mr = ddiv(sr, dw(Float64(length)))
            var mi = ddiv(si, dw(Float64(length)))
            for k in range(length):  # the taps
                re[k] = dsub(re[k], mr)
                im[k] = dsub(im[k], mi)
        var nn = D64_ZERO
        for k in range(length):  # the taps: |W|^2
            nn = dadd(nn, dadd(dmul(re[k], re[k]), dmul(im[k], im[k])))
        var scale = dmul(dsqrt(dw(0.5)), dsqrt(nn))
        for k in range(length):  # the taps, narrowed once
            wp[unsafe_offset=at + 2 * k] = sf64_to_f32(ddiv(re[k], scale))
            wp[unsafe_offset=at + 2 * k + 1] = sf64_to_f32(ddiv(im[k], scale))

    if total > 0:
        host_parallelize(wavelet, n_taps * nf, 48 * total)  # two words a tap: a sine and a cosine, two divisions
    _ = len(held)  # the tapers are read through their addresses above
    _ = len(tap_addr)
    _ = len(lengths)
    _ = len(unit_at)
    _ = len(t_wins)
    _ = len(two_fs)
    # MNE `_compute_tfr`: the FIRST frequency's wavelet against the signal (its words); then `_get_nfft`: any longer
    # wavelet is only a UserWarning with use_fft (the FFT convolution's 'same' centre of the full convolution, which
    # `tfr_conv` computes for any length), a refusal without it. AUDIT FIX (audit-new-csp): refused every long
    # wavelet in `_get_nfft`'s use_fft=False words, so MNE's default use_fft=True calls it accepts were refused.
    if nf > 0 and Int(w.length[0]) > n_times:
        raise Error("ValueError: At least one of the wavelets is longer than the signal. Use a longer signal or "
                    + "shorter wavelets.")
    if w.longest > n_times and not use_fft:
        raise Error("ValueError: At least one of the wavelets (" + String(w.longest) + ") is longer than the signal ("
                    + String(n_times) + "). Consider using a longer signal or shorter wavelets.")
    return w^
