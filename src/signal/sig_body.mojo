# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The arithmetic of the signal family's filters (lane nf-signal, 2026-12-01), written ONCE and called by the device
kernels (signal/device/sig_device.mojo) and the host column (signal/host/sig_host.mojo), so the two agree bit for
bit (AGENTS.md "One body per operation"). No GPU import: the host binding compiles this file. Float32 words only.

LINES. A filtered axis of length n in a C-order array is `outer` blocks of n x `inner` words; line b = o inner + q
reads sample t at (o n + t) inner + q (`sig_at`): the same geometry as the FFT family's, so no transposing copy.

EVERY OPERATION IN ONE ORDER, every product the pinned product (`identical_mul`, never fused into a neighbouring
add on any vendor), every sum and product flushed (`ftz`, the denormal policy of every IDENTICAL kernel):

  DF2T (lfilter, sosfilt, filtfilt; scipy's direct form II transposed), one sample x with L = nc - 1 states z:
      y   = (b0 x) + z0
      z_k = ((b_{k+1} x) + z_{k+1}) - (a_{k+1} y)      k = 0 .. L - 2, ascending (z_{k+1} is the previous step's)
      z_{L-1} = (b_L x) - (a_L y)
  FIR (lfilter when a has one coefficient), one output word: the SAME nested sum the DF2T recurrence forms with
      a = [1], written out so every output word is independent (one GPU thread each):
      y_t = b0 x_t + (b1 x_{t-1} + (b2 x_{t-2} + ( ... )))
      innermost: b_{nc-1} x_{t-nc+1} when that sample exists, else the initial state zi_t (or +0), exactly where
      the recurrence would have read it. `fir_chain` with an offset c gives the final states zf the same way.
  UPFIRDN (upfirdn, resample_poly): y_m = sum over the taps k ascending (k = base mod up, base mod up + up, ...)
      of h_k x_{(base - k) / up}, base = (m + r) down - pre; acc starts at +0.

The recurrences (DF2T over the samples of a line) are sequential BY NATURE: a line's sample t needs sample t - 1's
states. The device runs every line at once (one thread per line, states in a device workspace); the FIR and
upfirdn forms run one thread per output word.
"""
from checks.numerics import ftz, identical_mul, identical_div

#: One float32 word of a signal, a coefficient table or a workspace (the same type on the device and the host).
comptime SigPtr = MutPointer[Float32, MutAnyOrigin]

comptime PAD_NONE = 0
comptime PAD_ODD = 1
comptime PAD_EVEN = 2
comptime PAD_CONSTANT = 3
#: stft's boundary='zeros': zeros on both sides (not a filtfilt padtype)
comptime PAD_ZEROS = 4


@always_inline
def sig_at(line: Int, i: Int, length: Int, inner: Int) -> Int:
    """Word of sample i of line `line` along an axis of `length` samples (module note: LINES)."""
    var o = line // inner
    var q = line - o * inner
    return (o * length + i) * inner + q


@always_inline
def every_point(full: SigPtr, y: SigPtr, e: Int, n: Int, n_out: Int, inner: Int, every: Int):
    """Output word e = line x n_out + k of a filter that keeps every `every`-th sample (decimate, lane w778)."""
    var line = e // n_out
    var k = e - line * n_out
    y.unsafe_store(sig_at(line, k, n_out, inner), full.unsafe_load(sig_at(line, k * every, n, inner)))


@always_inline
def sig_mul(a: Float32, b: Float32) -> Float32:
    """The pinned product, flushed."""
    return ftz(identical_mul(a, b))


@always_inline
def sig_x(x: SigPtr, line: Int, t: Int, n: Int, inner: Int) -> Float32:
    """Sample t of line `line` of the input, flushed (the first seam)."""
    return ftz(x.unsafe_load(sig_at(line, t, n, inner)))


# ---------------------------------------------------------------- FIR


@always_inline
def fir_chain(x: SigPtr, b: SigPtr, nc: Int, zi: SigPtr, has_zi: Bool, line: Int, n: Int, inner: Int, t: Int,
              c: Int) -> Float32:
    """The nested sum sum_j b_{c+j} x_{t-j} of the module note (c = 0: output t; c = i + 1: final state i at
    t = n - 1), innermost term first, with the initial state zi_{c+t} where the samples run out first."""
    var big_l = nc - 1
    var acc: Float32
    var start: Int
    if nc - 1 - c <= t:
        var j0 = nc - 1 - c
        acc = sig_mul(b.unsafe_load(nc - 1), sig_x(x, line, t - j0, n, inner))
        start = j0 - 1
    else:
        acc = Float32(0)
        if has_zi:
            acc = ftz(zi.unsafe_load(sig_at(line, c + t, big_l, inner)))
        start = t
    for j in range(start, -1, -1):  # the nested sum, innermost first (one fixed order)
        acc = ftz(sig_mul(b.unsafe_load(c + j), sig_x(x, line, t - j, n, inner)) + acc)
    return acc


@always_inline
def fir_point(x: SigPtr, y: SigPtr, b: SigPtr, nc: Int, zi: SigPtr, has_zi: Bool, line: Int, t: Int, n: Int,
              inner: Int):
    """Output word t of line `line` of lfilter(b, [1], x)."""
    y.unsafe_store(sig_at(line, t, n, inner), fir_chain(x, b, nc, zi, has_zi, line, n, inner, t, 0))


@always_inline
def fir_zf_point(x: SigPtr, zf: SigPtr, b: SigPtr, nc: Int, zi: SigPtr, has_zi: Bool, line: Int, i: Int, n: Int,
                 inner: Int):
    """Final state i (0 <= i < nc - 1) of line `line`: the DF2T state z_i after the last sample."""
    zf.unsafe_store(sig_at(line, i, nc - 1, inner), fir_chain(x, b, nc, zi, has_zi, line, n, inner, n - 1, i + 1))


# ---------------------------------------------------------------- DF2T


@always_inline
def df2t_step(b: SigPtr, boff: Int, a: SigPtr, aoff: Int, nc: Int, st: SigPtr, soff: Int, xv: Float32) -> Float32:
    """One sample through the DF2T recurrence of the module note: coefficients b[boff ..], a[aoff ..] (a0 = 1, nc
    words each), states st[soff .. soff + nc - 2] updated in place; returns y."""
    var big_l = nc - 1
    if big_l == 0:
        return sig_mul(b.unsafe_load(boff), xv)
    var yv = ftz(sig_mul(b.unsafe_load(boff), xv) + st.unsafe_load(soff))
    for k in range(big_l - 1):  # the states, ascending (each reads its successor's previous value)
        var t = ftz(sig_mul(b.unsafe_load(boff + k + 1), xv) + st.unsafe_load(soff + k + 1))
        st.unsafe_store(soff + k, ftz(t - sig_mul(a.unsafe_load(aoff + k + 1), yv)))
    st.unsafe_store(soff + big_l - 1, ftz(sig_mul(b.unsafe_load(boff + big_l), xv)
                                           - sig_mul(a.unsafe_load(aoff + big_l), yv)))
    return yv


@always_inline
def sos_step(sos: SigPtr, nsec: Int, st: SigPtr, soff: Int, xv: Float32) -> Float32:
    """One sample through the cascade: section s (b = sos[6 s ..], a = sos[6 s + 3 ..], states st[soff + 2 s ..])
    in order, each section's output the next one's input."""
    var v = xv
    for s in range(nsec):  # the cascade, in section order
        v = df2t_step(sos, 6 * s, sos, 6 * s + 3, 3, st, soff + 2 * s, v)
    return v


@always_inline
def iir_line(x: SigPtr, y: SigPtr, b: SigPtr, a: SigPtr, nc: Int, st: SigPtr, zi: SigPtr, has_zi: Bool, zf: SigPtr,
             has_zf: Bool, line: Int, n: Int, inner: Int):
    """lfilter(b, a, x, zi) along one line: the initial states (zi, or zeros), every sample in order, the final
    states."""
    var big_l = nc - 1
    var soff = line * big_l
    for k in range(big_l):  # driver-loop: over the line's states
        var v = Float32(0)
        if has_zi:
            v = ftz(zi.unsafe_load(sig_at(line, k, big_l, inner)))
        st.unsafe_store(soff + k, v)
    for t in range(n):  # the recurrence over the line's samples (sequential by nature)
        y.unsafe_store(sig_at(line, t, n, inner), df2t_step(b, 0, a, 0, nc, st, soff, sig_x(x, line, t, n, inner)))
    if has_zf:
        for k in range(big_l):  # driver-loop: over the line's states
            zf.unsafe_store(sig_at(line, k, big_l, inner), st.unsafe_load(soff + k))


@always_inline
def sos_zi_at(s: Int, line: Int, k: Int, lines: Int, inner: Int) -> Int:
    """Word of state k of section s of line `line` in sosfilt's zi / zf array, shape (n_sections, ..., 2, ...)."""
    return s * lines * 2 + sig_at(line, k, 2, inner)


@always_inline
def sos_line(x: SigPtr, y: SigPtr, sos: SigPtr, nsec: Int, st: SigPtr, zi: SigPtr, has_zi: Bool, zf: SigPtr,
             has_zf: Bool, line: Int, lines: Int, n: Int, inner: Int):
    """sosfilt(sos, x, zi) along one line."""
    var soff = line * nsec * 2
    for s in range(nsec):  # driver-loop: over the sections
        for k in range(2):
            var v = Float32(0)
            if has_zi:
                v = ftz(zi.unsafe_load(sos_zi_at(s, line, k, lines, inner)))
            st.unsafe_store(soff + 2 * s + k, v)
    for t in range(n):  # the recurrence over the line's samples (sequential by nature)
        y.unsafe_store(sig_at(line, t, n, inner), sos_step(sos, nsec, st, soff, sig_x(x, line, t, n, inner)))
    if has_zf:
        for s in range(nsec):  # driver-loop: over the sections
            for k in range(2):
                zf.unsafe_store(sos_zi_at(s, line, k, lines, inner), st.unsafe_load(soff + 2 * s + k))


# ---------------------------------------------------------------- filtfilt


@always_inline
def ext_value(x: SigPtr, line: Int, n: Int, inner: Int, edge: Int, padtype: Int, k: Int) -> Float32:
    """Sample k (0 <= k < n + 2 edge) of the padded line (scipy's odd_ext / even_ext / const_ext): odd reflects
    through the end value (2 x_0 - x_{edge-k}, with 2 x_0 = x_0 + x_0 exact), even mirrors, constant repeats."""
    if k < edge:
        if padtype == PAD_ODD:
            var x0 = sig_x(x, line, 0, n, inner)
            return ftz(ftz(x0 + x0) - sig_x(x, line, edge - k, n, inner))
        if padtype == PAD_EVEN:
            return sig_x(x, line, edge - k, n, inner)
        return sig_x(x, line, 0, n, inner)
    if k >= edge + n:
        var m = k - edge - n
        if padtype == PAD_ODD:
            var xl = sig_x(x, line, n - 1, n, inner)
            return ftz(ftz(xl + xl) - sig_x(x, line, n - 2 - m, n, inner))
        if padtype == PAD_EVEN:
            return sig_x(x, line, n - 2 - m, n, inner)
        return sig_x(x, line, n - 1, n, inner)
    return sig_x(x, line, k - edge, n, inner)


@always_inline
def _zero_states(st: SigPtr, soff: Int, big_l: Int):
    for k in range(big_l):  # driver-loop: over the line's states
        st.unsafe_store(soff + k, Float32(0))


@always_inline
def gust_row(t: Int, n: Int, m: Int) -> Int:
    """The row of the Gustafsson tables of sample t: t (m == n), the first m samples and the last m (rows m ..
    2 m - 1), -1 for a sample between them (no correction)."""
    if m == n or t < m:
        return t
    if t >= n - m:
        return m + t - (n - m)
    return -1


@always_inline
def gust_line(x: SigPtr, y: SigPtr, b: SigPtr, a: SigPtr, nc: Int, pt: SigPtr, wt: SigPtr, m: Int, work: SigPtr,
              st: SigPtr, line: Int, n: Int, inner: Int):
    """scipy.signal.filtfilt(method='gust') along one line (lane w671; signal/gust.mojo's module note): y_f and y_fb
    (forward, then backward over it), y_b (backward over x) and y_bf (forward over it), each a DF2T pass of the
    lfilter body from zero states; the correction ic = P (y_bf - y_fb) accumulated in the sample order as y_bf is
    made; y = y_fb + W ic. `pt` is P (2 order x rows), `wt` W (rows x 2 order), float32; `work` holds 2 n + 2 order
    words per line."""
    var big_l = nc - 1
    var c = 2 * big_l
    var rows = n if m == n else 2 * m
    var woff = line * (2 * n + c)
    var fb = woff + n  # y_fb's words
    var ic = woff + 2 * n  # the correction's 2 order words
    var soff = line * big_l
    _zero_states(st, soff, big_l)
    for t in range(n):  # y_f (sequential by nature)
        work.unsafe_store(woff + t, df2t_step(b, 0, a, 0, nc, st, soff, sig_x(x, line, t, n, inner)))
    _zero_states(st, soff, big_l)
    for t in range(n - 1, -1, -1):  # y_fb: the reverse of y_f filtered (sequential by nature)
        work.unsafe_store(fb + t, df2t_step(b, 0, a, 0, nc, st, soff, work.unsafe_load(woff + t)))
    _zero_states(st, soff, big_l)
    for t in range(n - 1, -1, -1):  # y_b: the reverse of x filtered, into y_f's words (sequential by nature)
        work.unsafe_store(woff + t, df2t_step(b, 0, a, 0, nc, st, soff, sig_x(x, line, t, n, inner)))
    for j in range(c):  # driver-loop: the correction's words
        work.unsafe_store(ic + j, Float32(0))
    _zero_states(st, soff, big_l)
    for t in range(n):  # y_bf and ic += P[:, row] (y_bf - y_fb), samples ascending (sequential by nature)
        var d = ftz(df2t_step(b, 0, a, 0, nc, st, soff, work.unsafe_load(woff + t)) - work.unsafe_load(fb + t))
        var r = gust_row(t, n, m)
        if r >= 0:
            for j in range(c):  # the correction's words
                work.unsafe_store(ic + j, ftz(work.unsafe_load(ic + j) + sig_mul(ftz(pt.unsafe_load(j * rows + r)),
                                                                                 d)))
    for t in range(n):  # y = y_fb + W[row] ic, each word's terms in the correction's order
        var v = work.unsafe_load(fb + t)
        var r = gust_row(t, n, m)
        if r >= 0:
            for j in range(c):  # the correction's words
                v = ftz(v + sig_mul(ftz(wt.unsafe_load(r * c + j)), work.unsafe_load(ic + j)))
        y.unsafe_store(sig_at(line, t, n, inner), v)


@always_inline
def filtfilt_line(x: SigPtr, y: SigPtr, b: SigPtr, a: SigPtr, nc: Int, zic: SigPtr, work: SigPtr, st: SigPtr,
                  line: Int, n: Int, inner: Int, edge: Int, padtype: Int):
    """scipy.signal.filtfilt(method='pad') along one line: pad, filter forward from zi x_0, filter the reverse from
    zi y_last, keep the middle. `zic` is lfilter_zi's float32 words; `work` holds the forward pass."""
    var big_l = nc - 1
    var e = n + 2 * edge
    var woff = line * e
    var soff = line * big_l
    var x0 = ext_value(x, line, n, inner, edge, padtype, 0)
    for k in range(big_l):  # driver-loop: over the line's states
        st.unsafe_store(soff + k, sig_mul(ftz(zic.unsafe_load(k)), x0))
    for k in range(e):  # the forward recurrence (sequential by nature)
        work.unsafe_store(woff + k, df2t_step(b, 0, a, 0, nc, st, soff,
                                              ext_value(x, line, n, inner, edge, padtype, k)))
    var y0 = work.unsafe_load(woff + e - 1)
    for k in range(big_l):  # driver-loop: over the line's states
        st.unsafe_store(soff + k, sig_mul(ftz(zic.unsafe_load(k)), y0))
    for k in range(e - 1, -1, -1):  # the backward recurrence (sequential by nature)
        var v = df2t_step(b, 0, a, 0, nc, st, soff, work.unsafe_load(woff + k))
        if k >= edge and k < edge + n:
            y.unsafe_store(sig_at(line, k - edge, n, inner), v)


@always_inline
def sosfiltfilt_line(x: SigPtr, y: SigPtr, sos: SigPtr, nsec: Int, zic: SigPtr, work: SigPtr, st: SigPtr,
                     line: Int, n: Int, inner: Int, edge: Int, padtype: Int):
    """scipy.signal.sosfiltfilt along one line (`zic` is sosfilt_zi's n_sections x 2 float32 words)."""
    var e = n + 2 * edge
    var woff = line * e
    var soff = line * nsec * 2
    var x0 = ext_value(x, line, n, inner, edge, padtype, 0)
    for k in range(2 * nsec):  # driver-loop: over the line's states
        st.unsafe_store(soff + k, sig_mul(ftz(zic.unsafe_load(k)), x0))
    for k in range(e):  # the forward recurrence (sequential by nature)
        work.unsafe_store(woff + k, sos_step(sos, nsec, st, soff, ext_value(x, line, n, inner, edge, padtype, k)))
    var y0 = work.unsafe_load(woff + e - 1)
    for k in range(2 * nsec):  # driver-loop: over the line's states
        st.unsafe_store(soff + k, sig_mul(ftz(zic.unsafe_load(k)), y0))
    for k in range(e - 1, -1, -1):  # the backward recurrence (sequential by nature)
        var v = sos_step(sos, nsec, st, soff, work.unsafe_load(woff + k))
        if k >= edge and k < edge + n:
            y.unsafe_store(sig_at(line, k - edge, n, inner), v)


# ---------------------------------------------------------------- upfirdn


@always_inline
def upfirdn_point(x: SigPtr, y: SigPtr, h: SigPtr, nh: Int, up: Int, down: Int, r: Int, pre: Int, line: Int, m: Int,
                  n_in: Int, n_out: Int, inner: Int):
    """Output word m of line `line` of upfirdn(h, x, up, down) after `pre` leading zero taps, the first `r` outputs
    skipped (resample_poly's crop): the module note's sum, taps ascending, only taps that meet a sample."""
    var base = (m + r) * down - pre
    var acc = Float32(0)
    if base >= 0:
        var k = base % up
        # the first tap whose sample index (base - k) / up is below n_in
        var lo = base - (n_in - 1) * up
        if k < lo:
            k += ((lo - k + up - 1) // up) * up
        while k < nh and k <= base:  # the taps that meet a sample, ascending
            acc = ftz(sig_mul(h.unsafe_load(k), sig_x(x, line, (base - k) // up, n_in, inner)) + acc)
            k += up
    y.unsafe_store(sig_at(line, m, n_out, inner), acc)


# ---------------------------------------------------------------- spectral density (welch, periodogram)
# scipy.signal.welch's sequence for a real signal: segment s of a line is samples s step .. s step + nperseg - 1;
# detrended (none, its mean, or its least-squares line), times the window, transformed (the FFT family's real pass,
# zero-padded to nfft), |X_k|^2 averaged over the segments, times the scale (doubled for the one-sided spectrum
# except at 0 and, for even nfft, at the Nyquist frequency).
#   stats of a segment (one unit each): mean = (sum_i x_i, ascending) / nperseg;
#     linear: slope = (sum_i (i - c) x_i, ascending) / S with c = (nperseg - 1) / 2 and S = sum_i (i - c)^2 (the
#     float32 rounding of nperseg (nperseg^2 - 1) / 12, made on the host: sig_plan welch_sxx); trend_i = mean + slope (i - c)
#   segment word: (x_i - trend_i) w_i (constant: x_i - mean; none: x_i)
#   power word k: acc = sum_s (re^2 + im^2), segments ascending; P_k = (acc / nseg) (scale, or 2 scale)

comptime SIG_DETREND_NONE = 0
comptime SIG_DETREND_CONSTANT = 1
comptime SIG_DETREND_LINEAR = 2

# ---------------------------------------------------------------- the trend of a piece (detrend, welch's segments)
# ONE BODY for scipy.signal.detrend and the detrend inside welch, periodogram, csd, spectrogram, stft and the
# multitaper means (lane w530-t15, 2026-12-20; before, welch_stat_point summed a segment in one ascending loop and
# there was no public detrend). A piece of `count` samples (a whole line, a part between two breakpoints, a segment):
#   runs: samples [r TREND_CHUNK, min(count, (r + 1) TREND_CHUNK)), each summed ascending from +0 (`trend_run`):
#         total_r = sum v_i, tilt_r = sum (i - c) v_i (linear only; i counts from the piece's first sample)
#   meet: total = ((+0 + total_0) + total_1) + ..., tilt the same, runs ascending (`trend_meet` / welch's loop)
#   mean = total / count, slope = tilt / S (0 when count < 2: one point is its own line, as SciPy's least squares)
#   with c = (count - 1) / 2 (exact in float32) and S = count (count^2 - 1) / 12 (sig_plan.mojo welch_sxx, float64
#   rounded once on the host); value_i = v_i - (mean + slope (i - c)) (`trend_value`).
# The order is a function of count and TREND_CHUNK only: a GPU sums the runs in parallel and meets them in the same
# order a host task does, so every column gives the same words; welch's one thread per segment walks the same runs.

#: Samples per run of a trend's sums (the fixed order of every column; module note above).
comptime TREND_CHUNK = 1024


@always_inline
def trend_run[PAD: Bool = False](x: SigPtr, line: Int, n: Int, inner: Int, base: Int, lo: Int, hi: Int, linear: Bool,
                                 centre: Float32, mut total: Float32, mut tilt: Float32):
    """The run of samples lo .. hi - 1 of the piece whose first sample is `base` of line `line`, ascending from +0:
    total = sum v_i, tilt = sum (i - centre) v_i (linear only, else +0). PAD (lane w678, csd of x and y of different
    lengths only): a sample at or past the line's n is a zero of SciPy's zero padding (scipy/signal/_spectral_py.py
    csd :916-923), read as +0 and summed in the same order; compile-time, so every other caller's instantiation reads
    the samples as before."""
    total = Float32(0)
    tilt = Float32(0)
    for i in range(lo, hi):  # the run's samples, ascending (one fixed order)
        var v = Float32(0)
        comptime if PAD:
            if base + i < n:
                v = sig_x(x, line, base + i, n, inner)
        else:
            v = sig_x(x, line, base + i, n, inner)
        total = ftz(total + v)
        if linear:
            tilt = ftz(tilt + sig_mul(ftz(Float32(i) - centre), v))


@always_inline
def trend_finish(total: Float32, tilt: Float32, count: Int, linear: Bool, sxx: Float32, mut mean: Float32,
                 mut slope: Float32):
    """The piece's mean and slope from its met sums (slope +0 unless linear with at least two samples)."""
    mean = ftz(identical_div(total, Float32(count)))
    slope = Float32(0)
    if linear and count > 1:
        slope = ftz(identical_div(tilt, sxx))


@always_inline
def trend_value(v: Float32, mean: Float32, slope: Float32, i: Int, centre: Float32, linear: Bool) -> Float32:
    """Sample i of a piece less its trend: v - (mean + slope (i - centre)) (constant: v - mean)."""
    var trend = mean
    if linear:
        trend = ftz(trend + sig_mul(slope, ftz(Float32(i) - centre)))
    return ftz(v - trend)


@always_inline
def trend_whole[PAD: Bool = False](x: SigPtr, line: Int, n: Int, inner: Int, base: Int, count: Int, linear: Bool,
                                   centre: Float32, sxx: Float32, mut mean: Float32, mut slope: Float32):
    """A piece's mean and slope by one walker: its runs in order, met ascending (the order the parallel stages of
    `detrend_run_point` / `detrend_meet_point` make). PAD: `trend_run`'s (zeros past n)."""
    var total = Float32(0)
    var tilt = Float32(0)
    var lo = 0
    while lo < count:  # the runs, ascending
        var hi = min(count, lo + TREND_CHUNK)
        var rt = Float32(0)
        var rl = Float32(0)
        trend_run[PAD](x, line, n, inner, base, lo, hi, linear, centre, rt, rl)
        total = ftz(total + rt)
        tilt = ftz(tilt + rl)
        lo = hi
    trend_finish(total, tilt, count, linear, sxx, mean, slope)


@always_inline
def welch_stat_point[PAD: Bool = False](x: SigPtr, stats: SigPtr, line: Int, s: Int, u: Int, n: Int, inner: Int,
                                        nperseg: Int, step: Int, detrend: Int, centre: Float32, sxx: Float32):
    """The trend of segment s of line `line` (unit u = line nseg + s): stats[2 u] = mean, stats[2 u + 1] = slope
    (0 unless linear). `trend_whole` over the segment: the public detrend's words for the same samples. PAD (lane
    w678): the segment may run past the line's n (csd's shorter input, zero-padded)."""
    var mean = Float32(0)
    var slope = Float32(0)
    trend_whole[PAD](x, line, n, inner, s * step, nperseg, detrend == SIG_DETREND_LINEAR, centre, sxx, mean, slope)
    stats.unsafe_store(2 * u, mean)
    stats.unsafe_store(2 * u + 1, slope)


# ---------------------------------------------------------------- scipy.signal.detrend (lane w530-t15)
# The pieces of a line: [start_p, start_{p+1}) for p < P, from the breakpoints (one piece, the whole line, for
# type='constant' or no breakpoint). Tables the host makes once per call: `starts` (P + 1 Int32 words, the last n),
# `runs` (P + 1 Int32 words: the first run of each piece in the line's run list, the last T, the runs per line),
# `cs` (2 P float32 words: the centre and S of each piece). Three stages, each one unit per word it writes:
#   detrend_run_point    unit (line, run)    the run's partial sums into part[2 (line T + run)]
#   detrend_meet_point   unit (line, piece)  the piece's runs met ascending -> its mean and slope
#   detrend_point        unit (line, t)      sample t less the trend of its piece


comptime SigIPtr = MutPointer[Int32, MutAnyOrigin]


@always_inline
def detrend_piece_of(starts: SigIPtr, pieces: Int, t: Int) -> Int:
    """The piece holding sample t: the last p with starts[p] <= t (binary search; pieces are not empty)."""
    var lo = 0
    var hi = pieces - 1
    while lo < hi:  # the halvings (log2 of the piece count)
        var mid = (lo + hi + 1) // 2
        if Int(starts.unsafe_load(mid)) <= t:
            lo = mid
        else:
            hi = mid - 1
    return lo


@always_inline
def detrend_run_point(x: SigPtr, part: SigPtr, starts: SigIPtr, runs: SigIPtr, cs: SigPtr, pieces: Int,
                      total_runs: Int, linear: Bool, line: Int, r: Int, n: Int, inner: Int):
    """Run r (0 <= r < total_runs, the runs of every piece in order) of line `line`: its partial sums."""
    var p = detrend_piece_of(runs, pieces, r)
    var base = Int(starts.unsafe_load(p))
    var count = Int(starts.unsafe_load(p + 1)) - base
    var lo = (r - Int(runs.unsafe_load(p))) * TREND_CHUNK
    var rt = Float32(0)
    var rl = Float32(0)
    trend_run(x, line, n, inner, base, lo, min(count, lo + TREND_CHUNK), linear, ftz(cs.unsafe_load(2 * p)), rt, rl)
    var at = 2 * (line * total_runs + r)
    part.unsafe_store(at, rt)
    part.unsafe_store(at + 1, rl)


@always_inline
def detrend_meet_point(part: SigPtr, stats: SigPtr, starts: SigIPtr, runs: SigIPtr, cs: SigPtr, pieces: Int,
                       total_runs: Int, linear: Bool, line: Int, p: Int):
    """Piece p of line `line`: its runs' sums met ascending from +0, then its mean and slope into
    stats[2 (line P + p)] (`trend_finish`)."""
    var total = Float32(0)
    var tilt = Float32(0)
    for r in range(Int(runs.unsafe_load(p)), Int(runs.unsafe_load(p + 1))):  # the piece's runs, ascending
        var at = 2 * (line * total_runs + r)
        total = ftz(total + part.unsafe_load(at))
        tilt = ftz(tilt + part.unsafe_load(at + 1))
    var mean = Float32(0)
    var slope = Float32(0)
    var count = Int(starts.unsafe_load(p + 1)) - Int(starts.unsafe_load(p))
    trend_finish(total, tilt, count, linear, ftz(cs.unsafe_load(2 * p + 1)), mean, slope)
    stats.unsafe_store(2 * (line * pieces + p), mean)
    stats.unsafe_store(2 * (line * pieces + p) + 1, slope)


@always_inline
def detrend_point(x: SigPtr, y: SigPtr, stats: SigPtr, starts: SigIPtr, cs: SigPtr, pieces: Int, linear: Bool,
                  line: Int, t: Int, n: Int, inner: Int):
    """Sample t of line `line` less the trend of its piece (`trend_value`)."""
    var p = detrend_piece_of(starts, pieces, t)
    var at = 2 * (line * pieces + p)
    var v = trend_value(sig_x(x, line, t, n, inner), stats.unsafe_load(at), stats.unsafe_load(at + 1),
                        t - Int(starts.unsafe_load(p)), ftz(cs.unsafe_load(2 * p)), linear)
    y.unsafe_store(sig_at(line, t, n, inner), v)


@always_inline
def virt_value(x: SigPtr, line: Int, n: Int, inner: Int, edge: Int, padtype: Int, k: Int) -> Float32:
    """Sample k of the signal as stft reads it: `edge` samples of boundary extension on each side (`ext_value`;
    PAD_ZEROS: zeros), then zeros (the padding) past n + 2 edge. edge 0: the signal itself."""
    if k >= n + 2 * edge:
        return Float32(0)
    if padtype == PAD_ZEROS and (k < edge or k >= edge + n):
        return Float32(0)
    return ext_value(x, line, n, inner, edge, padtype, k)


@always_inline
def welch_seg_point(x: SigPtr, segs: SigPtr, win: SigPtr, stats: SigPtr, line: Int, s: Int, u: Int, i: Int, n: Int,
                    inner: Int, nperseg: Int, step: Int, detrend: Int, centre: Float32, edge: Int, padtype: Int):
    """Word i of segment s of line `line` (unit u), detrended and windowed, into segs[u nperseg + i]; the segment
    reads the extended signal (`virt_value`; edge 0 for welch, csd and spectrogram)."""
    var v = virt_value(x, line, n, inner, edge, padtype, s * step + i)
    if detrend != SIG_DETREND_NONE:
        # `trend_value`: the public detrend's word for this sample (one body)
        v = trend_value(v, stats.unsafe_load(2 * u), stats.unsafe_load(2 * u + 1), i, centre,
                        detrend == SIG_DETREND_LINEAR)
    segs.unsafe_store(u * nperseg + i, sig_mul(v, ftz(win.unsafe_load(i))))


@always_inline
def welch_power_point(spec: SigPtr, y: SigPtr, line: Int, k: Int, nseg: Int, keep: Int, inner: Int, nfft: Int,
                      onesided: Bool, scale: Float32):
    """Frequency k of line `line`: |X_k|^2 averaged over the segments (ascending), times the scale, doubled for the
    one-sided spectrum except at k = 0 and the even-nfft Nyquist point. `spec` holds each segment's transform,
    (line nseg + s) x keep complex pairs."""
    var acc = Float32(0)
    for s in range(nseg):  # the average over the segments, ascending
        var at = 2 * ((line * nseg + s) * keep + k)
        var re = ftz(spec.unsafe_load(at))
        var im = ftz(spec.unsafe_load(at + 1))
        acc = ftz(acc + ftz(sig_mul(re, re) + sig_mul(im, im)))
    var mean = ftz(identical_div(acc, Float32(nseg)))
    var f = scale
    if onesided and k >= 1 and (nfft % 2 == 1 or k < keep - 1):
        f = ftz(scale + scale)
    y.unsafe_store(sig_at(line, k, keep, inner), sig_mul(mean, f))



# ---------------------------------------------------------------- stft, spectrogram, csd, istft


@always_inline
def stft_out_point(spec: SigPtr, y: SigPtr, line: Int, k: Int, s: Int, nseg: Int, keep: Int, inner: Int, nfft: Int,
                   onesided: Bool, scale: Float32, mode: Int):
    """Word (k, s) of line `line`, scipy's layout (the frequency axis where the signal's axis was, the segments
    last): complex X_k of segment s times the scale (stft), or |X_k|^2 times the scale, doubled as welch's
    one-sided words (spectrogram)."""
    var at = 2 * ((line * nseg + s) * keep + k)
    var re = ftz(spec.unsafe_load(at))
    var im = ftz(spec.unsafe_load(at + 1))
    var o = line // inner
    var q = line - o * inner
    var dst = ((o * keep + k) * inner + q) * nseg + s
    if mode == 0:
        y.unsafe_store(2 * dst, sig_mul(re, scale))
        y.unsafe_store(2 * dst + 1, sig_mul(im, scale))
        return
    var f = scale
    if onesided and k >= 1 and (nfft % 2 == 1 or k < keep - 1):
        f = ftz(scale + scale)
    y.unsafe_store(dst, sig_mul(ftz(sig_mul(re, re) + sig_mul(im, im)), f))


@always_inline
def csd_point(spec: SigPtr, y: SigPtr, line: Int, xline: Int, yline: Int, k: Int, nseg: Int, units: Int, keep: Int,
              inner: Int, nfft: Int, onesided: Bool, scale: Float32):
    """Frequency k of output line `line` of csd: conj(X_k) Y_k summed over the segments ascending (X rows first, Y
    rows `units` later in `spec`), / nseg, times the scale (doubled as welch's). conj(X) X is exactly welch's word.
    `xline` / `yline` (lane w678): the lines of x and y the output line reads: `line` itself for x and y of one
    shape; `csd_src_line` of the broadcast for x and y of different shapes (the caller's compile-time choice)."""
    var acc_re = Float32(0)
    var acc_im = Float32(0)
    for s in range(nseg):  # the average over the segments, ascending
        var ax = 2 * ((xline * nseg + s) * keep + k)
        var ay = 2 * ((units + yline * nseg + s) * keep + k)
        var xr = ftz(spec.unsafe_load(ax))
        var xi = ftz(-spec.unsafe_load(ax + 1))
        var yr = ftz(spec.unsafe_load(ay))
        var yi = ftz(spec.unsafe_load(ay + 1))
        acc_re = ftz(acc_re + ftz(sig_mul(xr, yr) - sig_mul(xi, yi)))
        acc_im = ftz(acc_im + ftz(sig_mul(xr, yi) + sig_mul(xi, yr)))
    var f = scale
    if onesided and k >= 1 and (nfft % 2 == 1 or k < keep - 1):
        f = ftz(scale + scale)
    var at = 2 * sig_at(line, k, keep, inner)
    y.unsafe_store(at, sig_mul(ftz(identical_div(acc_re, Float32(nseg))), f))
    y.unsafe_store(at + 1, sig_mul(ftz(identical_div(acc_im, Float32(nseg))), f))


# ---------------------------------------------------------------- csd of x and y of different shapes (lane w678)
# SciPy's csd (scipy/signal/_spectral_py.py :872-923, SciPy 1.18.1): the axes other than `axis` broadcast
# (np.broadcast_shapes), and the shorter signal is zero-padded along the axis to the longer's length. Nothing is
# copied: x's and y's segment rows are made from their own lines (their own n and inner; past its n a line reads zeros,
# `virt_value` and `trend_run[PAD]`), and each output line reads the rows of the x line and the y line the broadcast
# maps it to. THE GEOMETRY TABLE (Int64 words, made once per call by the entry: signal/fn_entry.mojo `_csd`):
#   0 nx, 1 x's inner, 2 x's lines, 3 ny, 4 y's inner, 5 y's lines, 6 nd (the output's line axes: its rank - 1),
#   7 .. 7 + nd - 1 the output's extents of those axes (C order), then nd strides of x's line index per axis (0 on an
#   axis x is broadcast along), then nd of y's.


@always_inline
def csd_src_line(geo: MutPointer[Int64, MutAnyOrigin], line: Int, which: Int) -> Int:
    """The line of x (which 0) or y (which 1) that output line `line` reads: its index over the output's line axes,
    last axis fastest, times the input's strides (GEOMETRY TABLE above)."""
    var nd = Int(geo.unsafe_load(6))
    var rem = line
    var src = 0
    for j in range(nd):  # the output's line axes, last first (at most 7: structure, not data)
        var d = nd - 1 - j
        var e = Int(geo.unsafe_load(7 + d))
        var i = rem % e
        rem = rem // e
        src += i * Int(geo.unsafe_load(7 + nd * (1 + which) + d))
    return src


# ---------------------------------------------------------------- average='median' (welch, csd; lane w678)
# SciPy's median average (scipy/signal/_spectral_py.py csd :951-959, `_median_bias` :2464-2489, SciPy 1.18.1): for
# each frequency bin the median over the segments (NumPy's median: the middle value, or the mean of the two middle
# values for an even count; NaN when a value is NaN), of the real and the imaginary parts separately for csd,
# divided by the bias 1 + sum_{i=1}^{(nseg-1)//2} (1 / (2 i + 1) - 1 / (2 i)) (made once per call on the host, rounded
# once to float32: signal/fn_entry.mojo `_median_bias`). A bin is one unit: its nseg values written into words of
# its own, heap-selected there in one fixed order (a function of the values only), so every column picks the same
# words. Then (median / bias) times the scale, doubled as welch's one-sided words: the mean path's order with the
# bias for nseg.
# ONE COPY (audit w678a): the values are written IN PLACE over the segment spectra the call already holds (`spec`,
# which nothing reads after the bins): a bin's segment s word is the (re) word of its own X_k, stride 2 keep across
# the segments, and no other bin reads it (welch; csd of x and y of one shape, whose output line reads its own x line:
# the real parts over X_k's re words, the imaginary ones over its im words). Only csd of broadcast shapes takes a
# workspace (2 nseg words a bin of the OUTPUT, made for it only): there an x or y line feeds several output lines, so
# its spectrum is still read by other bins, and the output can hold more bins than x and y together.


@always_inline
def _heap_sift(buf: SigPtr, base: Int, stride: Int, root0: Int, end: Int):
    """Sift heap item root0 down the max-heap of items 0 .. end - 1, item i at buf[base + i stride]."""
    var root = root0
    while 2 * root + 1 < end:  # one level of the heap a step (log2 of the count)
        var child = 2 * root + 1
        if child + 1 < end and buf.unsafe_load(base + child * stride) < buf.unsafe_load(base + (child + 1) * stride):
            child += 1
        var r = buf.unsafe_load(base + root * stride)
        var c = buf.unsafe_load(base + child * stride)
        if not (r < c):
            return
        buf.unsafe_store(base + root * stride, c)
        buf.unsafe_store(base + child * stride, r)
        root = child


@always_inline
def median_sorted(buf: SigPtr, base: Int, stride: Int, count: Int) -> Float32:
    """NumPy's median of the count items buf[base + i stride] (count >= 1, no NaN): a selection by a partial heap sort
    in place (no recursion, no frame): a max-heap, then the largest items popped to the tail only down to the middle,
    so item count // 2 is the one of sorted rank count // 2 and, for an even count, the heap's top the one of rank
    count // 2 - 1; then the middle item or the mean of the two middle ones ((a + b) / 2: the halving is exact).
    O(count log count) compares, no allocation; one fixed order of compares and swaps, a function of the values
    only."""
    var mid = count // 2
    var start = count // 2 - 1
    while start >= 0:  # the heap's inner nodes, last first
        _heap_sift(buf, base, stride, start, count)
        start -= 1
    var end = count - 1
    while end >= mid and end > 0:  # the largest left moves to the tail, down to the middle rank
        var top = buf.unsafe_load(base)
        buf.unsafe_store(base, buf.unsafe_load(base + end * stride))
        buf.unsafe_store(base + end * stride, top)
        _heap_sift(buf, base, stride, 0, end)
        end -= 1
    if count % 2 == 1:
        return buf.unsafe_load(base + mid * stride)
    return sig_mul(ftz(buf.unsafe_load(base) + buf.unsafe_load(base + mid * stride)), Float32(0.5))


@always_inline
def _median_or_nan(buf: SigPtr, base: Int, stride: Int, count: Int, has_nan: Bool, nan_value: Float32) -> Float32:
    """`median_sorted`, or the NaN met while the items were written (NumPy's median of values holding a NaN)."""
    if has_nan:
        return nan_value
    return median_sorted(buf, base, stride, count)


@always_inline
def welch_median_point(spec: SigPtr, y: SigPtr, line: Int, k: Int, nseg: Int, keep: Int, inner: Int, nfft: Int,
                       onesided: Bool, scale: Float32, bias: Float32):
    """Frequency k of line `line` of welch(average='median'): the median over the segments of |X_k|^2 (each word
    `welch_power_point`'s), / bias, times the scale (doubled as welch's). Each power is written over its own X_k's re
    word in `spec` (ONE COPY above): the bin's items at 2 ((line nseg) keep + k), stride 2 keep."""
    var base = 2 * (line * nseg * keep + k)
    var stride = 2 * keep
    var has_nan = False
    var nan_value = Float32(0)
    for s in range(nseg):  # the bin's powers over its own words, segments ascending
        var at = base + s * stride
        var re = ftz(spec.unsafe_load(at))
        var im = ftz(spec.unsafe_load(at + 1))
        var v = ftz(sig_mul(re, re) + sig_mul(im, im))
        if v != v:
            has_nan = True
            nan_value = v
        spec.unsafe_store(at, v)
    var med = _median_or_nan(spec, base, stride, nseg, has_nan, nan_value)
    var f = scale
    if onesided and k >= 1 and (nfft % 2 == 1 or k < keep - 1):
        f = ftz(scale + scale)
    y.unsafe_store(sig_at(line, k, keep, inner), sig_mul(ftz(identical_div(med, bias)), f))


@always_inline
def csd_median_point[BC: Bool](spec: SigPtr, y: SigPtr, work: SigPtr, line: Int, xline: Int, yline: Int, k: Int,
                               nseg: Int, units: Int, keep: Int, inner: Int, nfft: Int, onesided: Bool, scale: Float32,
                               bias: Float32):
    """Frequency k of output line `line` of csd(average='median'): the medians over the segments of the real and the
    imaginary parts of conj(X_k) Y_k (each product `csd_point`'s), each / bias, times the scale (doubled as welch's).
    BC False (x and y of one shape; `work` is `spec`): each product is written over its own X_k (re, im) in place
    (ONE COPY above), the real parts at 2 ((xline nseg) keep + k), stride 2 keep, the imaginary ones one word on.
    BC True (broadcast shapes): `work` is the workspace, the bin's 2 nseg words at 2 (line keep + k) nseg, the real
    parts then the imaginary ones. Compile-time: each caller's instantiation does only its own addressing."""
    var base = 2 * (xline * nseg * keep + k)
    var stride = 2 * keep
    var base_im = base + 1
    comptime if BC:
        base = 2 * (line * keep + k) * nseg
        stride = 1
        base_im = base + nseg
    var nan_re = False
    var nan_im = False
    var nre = Float32(0)
    var nim = Float32(0)
    for s in range(nseg):  # the bin's products into its own words, segments ascending
        var ax = 2 * ((xline * nseg + s) * keep + k)
        var ay = 2 * ((units + yline * nseg + s) * keep + k)
        var xr = ftz(spec.unsafe_load(ax))
        var xi = ftz(-spec.unsafe_load(ax + 1))
        var yr = ftz(spec.unsafe_load(ay))
        var yi = ftz(spec.unsafe_load(ay + 1))
        var pr = ftz(sig_mul(xr, yr) - sig_mul(xi, yi))
        var pm = ftz(sig_mul(xr, yi) + sig_mul(xi, yr))
        if pr != pr:
            nan_re = True
            nre = pr
        if pm != pm:
            nan_im = True
            nim = pm
        work.unsafe_store(base + s * stride, pr)  # (BC False: over X_k's re word, read above)
        work.unsafe_store(base_im + s * stride, pm)
    var med_re = _median_or_nan(work, base, stride, nseg, nan_re, nre)
    var med_im = _median_or_nan(work, base_im, stride, nseg, nan_im, nim)
    var f = scale
    if onesided and k >= 1 and (nfft % 2 == 1 or k < keep - 1):
        f = ftz(scale + scale)
    var at = 2 * sig_at(line, k, keep, inner)
    y.unsafe_store(at, sig_mul(ftz(identical_div(med_re, bias)), f))
    y.unsafe_store(at + 1, sig_mul(ftz(identical_div(med_im, bias)), f))


@always_inline
def istft_point[W: Int = 1, PART: Int = 0](xsub: SigPtr, y: SigPtr, fac: SigPtr, norm: SigPtr, line: Int, j: Int,
                                           nseg: Int, nperseg: Int, step: Int, nfft: Int, crop: Int, n_out: Int):
    """Output word j of line `line` of istft: the overlap-add at position p = j + crop of every segment s with
    s step <= p < s step + nperseg (s ascending) of xsub[line, p - s step, s] fac[p - s step] (`fac` = window x
    scaling), divided by the host-made norm word (sum of the squared window there, 1 where it is below 1e-10).
    W = 1: real words (a one-sided input's irfft). W = 2 (lane w671, input_onesided=False): complex pairs, PART 0 the
    real and 1 the imaginary word of each (SciPy's ifft and complex output); W and PART are compile-time, so the
    one-sided path's words and arithmetic are as before."""
    var p = j + crop
    var s_hi = min(nseg - 1, p // step)
    var s_lo = 0
    if p - nperseg + 1 > 0:
        s_lo = (p - nperseg + 1 + step - 1) // step
    var acc = Float32(0)
    for s in range(s_lo, s_hi + 1):  # the overlap-add, segments ascending
        var i = p - s * step
        acc = ftz(acc + sig_mul(ftz(xsub.unsafe_load(W * ((line * nfft + i) * nseg + s) + PART)),
                                ftz(fac.unsafe_load(i))))
    y.unsafe_store(W * (line * n_out + j) + PART, ftz(identical_div(acc, ftz(norm.unsafe_load(j)))))


# ---------------------------------------------------------------- convolve, correlate (scipy.signal; lane w530-t15)
# ONE BODY for the N-d convolution of the public convolve / correlate (method 'direct') and cwt's numpy.convolve
# (`_cwt_conv`, the 1-D line form, the same term in the same order). The full result of in1 (extents s1) and in2 (s2)
# has extents s1 + s2 - 1; word k of it is
#     sum over the kernel positions m with 0 <= m <= s2 - 1 and 0 <= k - m <= s1 - 1 of in1[k - m] g[m]
# taken in g's C order ascending (`conv_term` from +0), g = in2 (convolve) or in2 reversed on every axis
# (correlate: g[m] = in2[s2 - 1 - m], so correlate(a, b) is convolve(a, b reversed) word for word). A mode is a
# window of the full result: per axis the output's extent and the full index of its first word (signal/fn_entry.mojo
# `_conv_geometry`: full 0; same (s2 - 1) // 2; valid min(s1, s2) - 1). THE GEOMETRY (Int64 words, made once per call):
#   [0] r (0 .. 8), [1 ..] s1, [1 + r ..] s2, [1 + 2 r ..] the output's extents, [1 + 3 r ..] the starts,
#   [1 + 4 r ..] the FFT method's padded extents f (method 'fft' only)
# METHOD 'fft' (scipy.signal.fftconvolve's sequence over the FFT family's passes, x_fft/fft_body.mojo): both inputs
# zero-padded to f (each extent the smallest 2^a 3^b 5^c >= s1 + s2 - 1), the real pass along the last axis then the
# complex passes along the others, the spectra multiplied word by word (`fftconv_mul_point`), the inverse passes (the
# last one complex-to-real, times 1 / prod(f)), the window of the mode cut out (`fftconv_crop_point`). Its words differ
# from 'direct' in rounding only, and are the same on every column. Float inputs only (lane w671, below).
# INTEGERS (lane w671, task T6 of docs/plans/SCIPY_NUMPY_ALIGNMENT_2026-12-21.md): two integer or bool inputs are
# summed EXACTLY in int64 by the same geometry and term order (`conv_point_t[DType.int64]`; an integer sum is
# order-free, so identity needs no float32), whatever the method (SciPy's own FFT rounds back to these integers while
# they stay within float64's exact range), and stored in the reference's dtype (`conv_int_store`): int64 (either input
# int64), int32 (wrapped modulo 2**32, as numpy's int32 sum wraps), bool (two bools: True where the sum is nonzero).
# Before, they were summed in float32 and rounded above 2**24 (and FFT answers rounded half to even).

#: The largest rank of a convolution (the C interface's array rank bound).
comptime CONV_RANK_MAX = 8
comptime SigLPtr = MutPointer[Int64, MutAnyOrigin]


@always_inline
def conv_term(acc: Float32, xv: Float32, gv: Float32) -> Float32:
    """One term of a convolution sum: acc + x g, the product pinned, both flushed."""
    return ftz(acc + sig_mul(xv, gv))


#: lane w671: the integer convolution's output dtype (CONV program word p3; 0, every float program, is float32)
comptime CONV_OUT_F32 = 0
comptime CONV_OUT_I64 = 1
comptime CONV_OUT_I32 = 2
comptime CONV_OUT_BOOL = 3


@always_inline
def _conv_term_t[dt: DType](acc: Scalar[dt], xv: Scalar[dt], gv: Scalar[dt]) -> Scalar[dt]:
    """One term of either sum: float32 `conv_term` (pinned, flushed), or the integer acc + x g (exact; int64
    arithmetic wraps modulo 2**64 as numpy's does)."""
    comptime if dt == DType.float32:
        return rebind[Scalar[dt]](conv_term(rebind[Float32](acc), ftz(rebind[Float32](xv)), ftz(rebind[Float32](gv))))
    else:
        return acc + xv * gv


@always_inline
def conv_point(a: SigPtr, k: SigPtr, g: SigLPtr, flip: Bool, o: Int) -> Float32:
    """Output word o of the float32 convolution (`conv_point_t`)."""
    return conv_point_t[DType.float32](a, k, g, flip, o)


@always_inline
def conv_int_store(y: MutPointer[UInt8, MutAnyOrigin], kind: Int, o: Int, s: Int64):
    """Output word o of the integer convolution in its dtype (`kind`: CONV_OUT_I64, _I32 wrapped, _BOOL nonzero)."""
    # (audit w671a: the typed stores in the form randstreams/draws.mojo `rsd_gather_unit` compiles today,
    # `ptr.bitcast[T]()[i] = v`, on the host and in a device kernel)
    if kind == CONV_OUT_I64:
        y.bitcast[Int64]()[o] = s
    elif kind == CONV_OUT_I32:
        y.bitcast[Int32]()[o] = s.cast[DType.int32]()  # the low 32 bits: numpy's int32 wrap
    else:
        y[o] = UInt8(1) if s != Int64(0) else UInt8(0)


@always_inline
def conv_point_t[dt: DType](a: MutPointer[Scalar[dt], MutAnyOrigin], k: MutPointer[Scalar[dt], MutAnyOrigin],
                            g: SigLPtr, flip: Bool, o: Int) -> Scalar[dt]:
    """Output word o (C order over the output's extents) of the convolution of the module note: the kernel positions
    that meet a sample, ascending in g's C order, from 0. Rank 0 is the product a[0] k[0]. ONE geometry for the
    float32 words and (lane w671) the exact int64 sums."""
    var r = Int(g.unsafe_load(0))
    var lo = Array[Int, CONV_RANK_MAX](fill=0)
    var hi = Array[Int, CONV_RANK_MAX](fill=0)
    var full = Array[Int, CONV_RANK_MAX](fill=0)
    var m = Array[Int, CONV_RANK_MAX](fill=0)
    var rest = o
    var d = r - 1
    while d >= 0:  # driver-loop: over the axes (at most 8), the last one fastest
        var od = Int(g.unsafe_load(1 + 2 * r + d))
        var q = rest % od
        rest = rest // od
        var kd = q + Int(g.unsafe_load(1 + 3 * r + d))
        var s1 = Int(g.unsafe_load(1 + d))
        var s2 = Int(g.unsafe_load(1 + r + d))
        lo[d] = max(0, kd - s1 + 1)
        hi[d] = min(s2 - 1, kd)
        if lo[d] > hi[d]:
            return Scalar[dt](0)
        full[d] = kd
        m[d] = lo[d]
        d -= 1
    var acc = Scalar[dt](0)
    while True:  # the kernel positions of the box, g's C order ascending
        var ia = 0
        var ik = 0
        var sa = 1
        var sk = 1
        var e = r - 1
        while e >= 0:  # driver-loop: over the axes (at most 8)
            var s1 = Int(g.unsafe_load(1 + e))
            var s2 = Int(g.unsafe_load(1 + r + e))
            ia += (full[e] - m[e]) * sa
            ik += ((s2 - 1 - m[e]) if flip else m[e]) * sk
            sa *= s1
            sk *= s2
            e -= 1
        acc = _conv_term_t[dt](acc, a.unsafe_load(ia), k.unsafe_load(ik))
        var c = r - 1
        while c >= 0:  # the odometer's carry, last axis fastest
            m[c] += 1
            if m[c] <= hi[c]:
                break
            m[c] = lo[c]
            c -= 1
        if c < 0:
            break
    return acc


@always_inline
def fftconv_mul_point(sa: SigPtr, sb: SigPtr, dst: SigPtr, i: Int):
    """Spectrum word i of fftconvolve: (ar + i ai)(br + i bi) = (ar br - ai bi) + i (ar bi + ai br), every product
    pinned."""
    var ar = ftz(sa.unsafe_load(2 * i))
    var ai = ftz(sa.unsafe_load(2 * i + 1))
    var br = ftz(sb.unsafe_load(2 * i))
    var bi = ftz(sb.unsafe_load(2 * i + 1))
    dst.unsafe_store(2 * i, ftz(sig_mul(ar, br) - sig_mul(ai, bi)))
    dst.unsafe_store(2 * i + 1, ftz(sig_mul(ar, bi) + sig_mul(ai, br)))


# TOMBSTONE: round_half_even and fftconv_crop_point's `rounded` (the FFT method's rounding of integer inputs) deleted
# 2026-12-23 by lane w671: integer inputs are summed exactly by the direct body (module note "INTEGERS"), so no FFT
# answer is rounded any more; code recoverable at 583bd0b0d7. Restore: git show 583bd0b0d7:src/signal/sig_body.mojo.
@always_inline
def fftconv_crop_point(src: SigPtr, dst: SigPtr, g: SigLPtr, o: Int):
    """Output word o of fftconvolve's mode: the full result's word at the output's position plus the starts, read in
    the padded array of extents f (C order)."""
    var r = Int(g.unsafe_load(0))
    var rest = o
    var at = 0
    var stride = 1
    var d = r - 1
    while d >= 0:  # driver-loop: over the axes (at most 8), the last one fastest
        var od = Int(g.unsafe_load(1 + 2 * r + d))
        var q = rest % od
        rest = rest // od
        at += (q + Int(g.unsafe_load(1 + 3 * r + d))) * stride
        stride *= Int(g.unsafe_load(1 + 4 * r + d))
        d -= 1
    dst.unsafe_store(o, ftz(src.unsafe_load(at)))


# ---------------------------------------------------------------- wavelets (pywt's dwt / idwt / cwt)

comptime SIG_EXT_ZERO = 0
comptime SIG_EXT_CONSTANT = 1
comptime SIG_EXT_SYMMETRIC = 2
comptime SIG_EXT_REFLECT = 3
comptime SIG_EXT_PERIODIC = 4
comptime SIG_EXT_ANTISYMMETRIC = 5
#: the modes of the second body (lane w768a; `wave_more`): pywt's smooth (sp1), antireflect and periodization (per)
comptime SIG_EXT_SMOOTH = 6
comptime SIG_EXT_ANTIREFLECT = 7
comptime SIG_EXT_PERIODIZATION = 8


@always_inline
def wave_more(mode: Int) -> Bool:
    """Whether a DWT or IDWT program's mode word asks for the bodies compiled with MORE True: read once per program, so a
    program of the other modes runs the statements it ran before."""
    return mode >= SIG_EXT_SMOOTH


@always_inline
def dwt_length(n: Int, flen: Int, mode: Int) -> Int:
    """The outputs of one dwt of n samples (pywt.dwt_coeff_len)."""
    if mode == SIG_EXT_PERIODIZATION:
        return (n + 1) // 2
    return (n + flen - 1) // 2


@always_inline
def idwt_length(n: Int, flen: Int, mode: Int) -> Int:
    """The samples of one idwt of n coefficients (pywt.idwt)."""
    if mode == SIG_EXT_PERIODIZATION:
        return 2 * n
    return 2 * n - flen + 2


@always_inline
def _wrap(t: Int, period: Int) -> Int:
    var m = t % period
    if m < 0:
        m += period
    return m


@always_inline
def dwt_ext(x: SigPtr, line: Int, n: Int, inner: Int, mode: Int, t: Int) -> Float32:
    """Sample t (any integer) of the line extended by pywt's mode, repeated to any distance: zero; constant (the
    end value); symmetric (half-sample, period 2n); reflect (whole-sample, period 2n - 2); periodic (period n);
    antisymmetric (half-sample with the sign flipped, period 2n)."""
    if t >= 0 and t < n:
        return sig_x(x, line, t, n, inner)
    if mode == SIG_EXT_ZERO:
        return Float32(0)
    if mode == SIG_EXT_CONSTANT:
        return sig_x(x, line, 0 if t < 0 else n - 1, n, inner)
    if mode == SIG_EXT_PERIODIC:
        return sig_x(x, line, _wrap(t, n), n, inner)
    if mode == SIG_EXT_REFLECT:
        if n == 1:
            return sig_x(x, line, 0, n, inner)
        var m = _wrap(t, 2 * n - 2)
        return sig_x(x, line, m if m < n else 2 * n - 2 - m, n, inner)
    var m = _wrap(t, 2 * n)
    if m < n:
        return sig_x(x, line, m, n, inner)
    var v = sig_x(x, line, 2 * n - 1 - m, n, inner)
    if mode == SIG_EXT_ANTISYMMETRIC:
        return -v
    return v


@always_inline
def dwt_ext_more(x: SigPtr, line: Int, n: Int, inner: Int, mode: Int, t: Int) -> Float32:
    """`dwt_ext` for the modes of `wave_more`, to any distance:
      smooth         the straight line through the last two samples, e + s (e - i) at distance s past the end sample e
                     with neighbour i
      antireflect    odd about the end sample: 2 e - x(s inside the end); past the other end the same rule again, so a
                     whole span of n - 1 samples adds e less the far end each time
      periodization  period n, or n + 1 with the last sample twice when n is odd
    One sample is repeated."""
    if t >= 0 and t < n:
        return sig_x(x, line, t, n, inner)
    if n == 1:
        return sig_x(x, line, 0, n, inner)
    if mode == SIG_EXT_PERIODIZATION:
        return sig_x(x, line, min(_wrap(t, n + (n & 1)), n - 1), n, inner)
    var left = t < 0
    var s = -t if left else t - (n - 1)
    var edge = sig_x(x, line, 0 if left else n - 1, n, inner)
    if mode == SIG_EXT_SMOOTH:
        var near = sig_x(x, line, 1 if left else n - 2, n, inner)
        return ftz(edge + sig_mul(Float32(s), ftz(edge - near)))
    var span = n - 1
    var k = s // span
    var r = s - k * span
    var inside = r if (k & 1) == 0 else span - r
    var v = sig_x(x, line, inside if left else n - 1 - inside, n, inner)
    var turns = k + 1
    if (k & 1) == 0:
        v = ftz(ftz(edge - v) + edge)
        turns = k
    if turns == 0:
        return v
    var far = sig_x(x, line, n - 1 if left else 0, n, inner)
    return ftz(v + sig_mul(Float32(turns), ftz(edge - far)))


@always_inline
def dwt_point[MORE: Bool = False](x: SigPtr, ca: SigPtr, cd: SigPtr, lo: SigPtr, hi: SigPtr, flen: Int, line: Int,
                                  o: Int, n: Int, n_out: Int, inner: Int, mode: Int):
    """Output o of line `line` of pywt.dwt: cA_o = sum_j lo_j x(2 o + 1 - j), cD_o the same with hi, j ascending
    (pywt's downsampling convolution), x extended by `mode`. MORE (`wave_more`, chosen at compile time for a whole
    program): the other three modes; periodization is centred, x(2 o + flen / 2 - j)."""
    var acc_a = Float32(0)
    var acc_d = Float32(0)
    var newest = 2 * o + 1
    comptime if MORE:
        if mode == SIG_EXT_PERIODIZATION:
            newest = 2 * o + flen // 2
    for j in range(flen):  # the taps, ascending
        var v: Float32
        comptime if MORE:
            v = dwt_ext_more(x, line, n, inner, mode, newest - j)
        else:
            v = dwt_ext(x, line, n, inner, mode, newest - j)
        acc_a = ftz(acc_a + sig_mul(ftz(lo.unsafe_load(j)), v))
        acc_d = ftz(acc_d + sig_mul(ftz(hi.unsafe_load(j)), v))
    var at = sig_at(line, o, n_out, inner)
    ca.unsafe_store(at, acc_a)
    cd.unsafe_store(at, acc_d)


@always_inline
def idwt_point(ca: SigPtr, cd: SigPtr, rlo: SigPtr, rhi: SigPtr, flen: Int, line: Int, o: Int, na: Int, n: Int,
               n_out: Int, inner: Int, y: SigPtr):
    """Output o of line `line` of pywt.idwt: the full upsampled convolution at t = o + flen - 2,
    sum_k (rlo_k up(cA)(t - k) + rhi_k up(cD)(t - k)), k ascending (the low term, then the high term); up(c)(2 m) =
    c_m for 0 <= m < n, zero elsewhere. cA has `na` >= n words (waverec reads its first n)."""
    var t = o + flen - 2
    var acc = Float32(0)
    for k in range(flen):  # the taps, ascending
        var u = t - k
        if u >= 0 and (u & 1) == 0 and u // 2 < n:
            var m = u // 2
            acc = ftz(acc + sig_mul(ftz(rlo.unsafe_load(k)), sig_x(ca, line, m, na, inner)))
            acc = ftz(acc + sig_mul(ftz(rhi.unsafe_load(k)), sig_x(cd, line, m, n, inner)))
    y.unsafe_store(sig_at(line, o, n_out, inner), acc)


@always_inline
def idwt_point_periodic(ca: SigPtr, cd: SigPtr, rlo: SigPtr, rhi: SigPtr, flen: Int, line: Int, o: Int, na: Int, n: Int,
                        n_out: Int, inner: Int, y: SigPtr):
    """`idwt_point` of pywt's periodization (lane w768a): the upsampled coefficients repeat with period 2 n and the
    convolution is read at t = o + flen / 2 - 1, which is where pywt's upsampling_convolution_valid_sf_periodization puts
    output o, so a dwt of an even length comes back sample for sample."""
    var t = o + flen // 2 - 1
    var acc = Float32(0)
    for k in range(flen):  # the taps, ascending
        var u = _wrap(t - k, 2 * n)
        if (u & 1) == 0:
            var m = u // 2
            acc = ftz(acc + sig_mul(ftz(rlo.unsafe_load(k)), sig_x(ca, line, m, na, inner)))
            acc = ftz(acc + sig_mul(ftz(rhi.unsafe_load(k)), sig_x(cd, line, m, n, inner)))
    y.unsafe_store(sig_at(line, o, n_out, inner), acc)


@always_inline
def _cwt_conv(x: SigPtr, f: SigPtr, m_len: Int, line: Int, m: Int, n: Int, inner: Int) -> Float32:
    """numpy.convolve(x, f) at m: sum_k x_{m-k} f_k over the overlap, k ascending: `conv_term` in the order of
    `conv_point` (the public convolve's 1-D words; lane w530-t15 folded the copy of its term that lived here)."""
    var acc = Float32(0)
    var k_lo = max(0, m - n + 1)
    var k_hi = min(m_len - 1, m)
    for k in range(k_lo, k_hi + 1):  # the overlap, ascending
        acc = conv_term(acc, sig_x(x, line, m - k, n, inner), ftz(f.unsafe_load(k)))
    return acc


@always_inline
def cwt_point(x: SigPtr, y: SigPtr, f: SigPtr, m_len: Int, c0: Int, negsq: Float32, line: Int, t: Int, n: Int,
              inner: Int):
    """Output t of line `line` at one scale (pywt.cwt, method 'conv'): -sqrt(scale) (conv_{t+c0+1} - conv_{t+c0})."""
    var a = _cwt_conv(x, f, m_len, line, t + c0, n, inner)
    var b = _cwt_conv(x, f, m_len, line, t + c0 + 1, n, inner)
    y.unsafe_store(sig_at(line, t, n, inner), sig_mul(negsq, ftz(b - a)))


# ---------------------------------------------------------------- change points: CUSUM


@always_inline
def cusum_line(x: SigPtr, sp: SigPtr, sn: SigPtr, line: Int, n: Int, inner: Int, target: Float32, k: Float32):
    """Page's two-sided tabular CUSUM along one line (sequential by nature):
    S+_t = max(0, S+_{t-1} + ((x_t - target) - k)), S-_t = max(0, S-_{t-1} + ((target - x_t) - k)), from 0.
    DECISION: max(0, v) is v when v > 0, else +0 (a tie at 0 gives +0)."""
    var up = Float32(0)
    var dn = Float32(0)
    for t in range(n):  # the recursion over the line's samples
        var v = sig_x(x, line, t, n, inner)
        var a = ftz(up + ftz(ftz(v - target) - k))
        var b = ftz(dn + ftz(ftz(target - v) - k))
        up = a if a > Float32(0) else Float32(0)
        dn = b if b > Float32(0) else Float32(0)
        var at = sig_at(line, t, n, inner)
        sp.unsafe_store(at, up)
        sn.unsafe_store(at, dn)
