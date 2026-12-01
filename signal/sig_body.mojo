# SPDX-License-Identifier: Apache-2.0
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


@always_inline
def sig_at(line: Int, i: Int, length: Int, inner: Int) -> Int:
    """Word of sample i of line `line` along an axis of `length` samples (module note: LINES)."""
    var o = line // inner
    var q = line - o * inner
    return (o * length + i) * inner + q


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


@always_inline
def welch_stat_point(x: SigPtr, stats: SigPtr, line: Int, s: Int, u: Int, n: Int, inner: Int, nperseg: Int,
                     step: Int, detrend: Int, centre: Float32, sxx: Float32):
    """The trend of segment s of line `line` (unit u = line nseg + s): stats[2 u] = mean, stats[2 u + 1] = slope
    (0 unless linear)."""
    var base = s * step
    var total = Float32(0)
    var tilt = Float32(0)
    for i in range(nperseg):  # the segment's sums, ascending
        var v = sig_x(x, line, base + i, n, inner)
        total = ftz(total + v)
        if detrend == SIG_DETREND_LINEAR:
            tilt = ftz(tilt + sig_mul(ftz(Float32(i) - centre), v))
    stats.unsafe_store(2 * u, ftz(identical_div(total, Float32(nperseg))))
    var slope = Float32(0)
    if detrend == SIG_DETREND_LINEAR:
        slope = ftz(identical_div(tilt, sxx))
    stats.unsafe_store(2 * u + 1, slope)


@always_inline
def welch_seg_point(x: SigPtr, segs: SigPtr, win: SigPtr, stats: SigPtr, line: Int, s: Int, u: Int, i: Int, n: Int,
                    inner: Int, nperseg: Int, step: Int, detrend: Int, centre: Float32):
    """Word i of segment s of line `line` (unit u), detrended and windowed, into segs[u nperseg + i]."""
    var v = sig_x(x, line, s * step + i, n, inner)
    if detrend != SIG_DETREND_NONE:
        var trend = stats.unsafe_load(2 * u)
        if detrend == SIG_DETREND_LINEAR:
            trend = ftz(trend + sig_mul(stats.unsafe_load(2 * u + 1), ftz(Float32(i) - centre)))
        v = ftz(v - trend)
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
