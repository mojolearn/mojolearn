# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The filter designs of `mojolearn.signal` (lane nf-signal, 2026-12-01): FIR by the window method (`firwin`), IIR
Butterworth and Chebyshev types I and II (`butter`, `cheby1`, `cheby2` through scipy.signal.iirfilter's sequence:
analog prototype, frequency transform, bilinear transform), the conversions to transfer-function (`ba`) and
second-order-section (`sos`) form, and the initial-state tables `lfilter_zi` / `sosfilt_zi`. scipy.signal's names,
parameters and definitions; float64 on the host (signal/sig_math.mojo), the same words on every host.

PINNED DECISIONS (the family's hazard rows; every tie has one stated rule):
  * zpk2sos pairing ('nearest', scipy's default for digital filters). The next pole is the one closest to the unit
    circle: argmin |1 - |p||, TIE -> the lowest index in the pole list. A zero is paired by
    argsort(|z - p1|), STABLE (TIE -> the lowest index), then the first real / complex / any one as scipy's
    `_nearest_real_complex_idx` asks.
  * _cplxreal: a value is real when |im| <= 100 eps |z|; the conjugate halves are ordered by a STABLE sort on
    (real part, |imaginary part|) (ties keep the input order), as numpy.lexsort.
  * lfilter_zi solves (I - A^T) zi = B by its closed form (sum the rows: zi_0 = sum(B) / sum(a); then
    zi_{i+1} = (a_{i+1} zi_0 + zi_i) - B_i), with no pivot and so no pivot decision; sum(a) == 0 (a pole at z = 1) is
    refused in words, where scipy's solver raises LinAlgError.
  * the Kaiser I0 series stops on a pinned word (signal/sig_math.mojo `bessel_i0_64`).
"""
from x_fft.fft_plan import fft_cos_sin64
from signal.sig_math import (
    C64, m64, sinpi64, cospi64, tanpi64, sqrt64, pow64, pow10_64, sinh64, cosh64, asinh64, PI64, c64_add, c64_sub,
    c64_mul, c64_div, c64_neg, c64_conj, c64_scale, c64_abs, c64_sqrt, c64_is_real,
)
from signal.windows import WinSpec, window_values

comptime FT_BUTTER = 0
comptime FT_CHEBY1 = 1
comptime FT_CHEBY2 = 2

comptime BT_LOWPASS = 0
comptime BT_HIGHPASS = 1
comptime BT_BANDPASS = 2
comptime BT_BANDSTOP = 3

comptime _EPS64: Float64 = 2.220446049250313e-16


# ---------------------------------------------------------------- firwin


def _sinc(x: Float64) -> Float64:
    """numpy.sinc: sin(pi x) / (pi x), 1 at 0."""
    if x == Float64(0):
        return Float64(1)
    return sinpi64(x) / m64(PI64, x)


def kaiser_beta(a: Float64) -> Float64:
    """scipy.signal.kaiser_beta."""
    if a > Float64(50):
        return m64(Float64(0.1102), a - Float64(8.7))
    if a > Float64(21):
        return m64(Float64(0.5842), pow64(a - Float64(21), Float64(0.4))) + m64(Float64(0.07886), a - Float64(21))
    return Float64(0)


def kaiser_atten(numtaps: Int, width: Float64) -> Float64:
    """scipy.signal.kaiser_atten: 2.285 (numtaps - 1) pi width + 7.95."""
    return m64(m64(m64(Float64(2.285), Float64(numtaps - 1)), PI64), width) + Float64(7.95)


def firwin_design(numtaps: Int, cut: List[Float64], var spec: WinSpec, pass_zero: Bool, scale: Bool) raises -> List[Float64]:
    """scipy.signal.firwin with the cutoffs already divided by the Nyquist frequency (`cut`). The band sums are
    added in band order (each band: + right sinc(right m), then - left sinc(left m)), as scipy's loop."""
    if numtaps < 1:
        raise Error("ValueError: numtaps must be a positive integer, got " + String(numtaps))
    var nc = len(cut)
    if nc == 0:
        raise Error("ValueError: At least one cutoff frequency must be given.")
    for i in range(nc):  # driver-loop: over the cutoffs
        if cut[i] <= Float64(0) or cut[i] >= Float64(1):
            raise Error("ValueError: Invalid cutoff frequency: frequencies must be greater than 0 and less than fs/2.")
        if i > 0 and cut[i] <= cut[i - 1]:
            raise Error("ValueError: Invalid cutoff frequencies: the frequencies must be strictly increasing.")
    var pass_nyquist = ((nc & 1) == 1) != pass_zero
    if pass_nyquist and numtaps % 2 == 0:
        raise Error("ValueError: A filter with an even number of coefficients must have zero response at the "
                    + "Nyquist frequency.")
    var edges = List[Float64]()
    if pass_zero:
        edges.append(Float64(0))
    for i in range(nc):  # driver-loop: over the cutoffs
        edges.append(cut[i])
    if pass_nyquist:
        edges.append(Float64(1))
    var alpha = m64(Float64(0.5), Float64(numtaps - 1))
    var h = List[Float64](length=numtaps, fill=Float64(0))
    var nb = len(edges) // 2
    for i in range(numtaps):  # driver-loop: over the taps (a design table)
        var m = Float64(i) - alpha
        var v = Float64(0)
        for b in range(nb):  # driver-loop: over the bands, in order
            var left = edges[2 * b]
            var right = edges[2 * b + 1]
            v = v + m64(right, _sinc(m64(right, m)))
            v = v - m64(left, _sinc(m64(left, m)))
        h[i] = v
    var win = window_values(spec, numtaps, True)
    for i in range(numtaps):  # driver-loop: over the taps
        h[i] = m64(h[i], win[i])
    if scale:
        var left = edges[0]
        var right = edges[1]
        var sf: Float64
        if left == Float64(0):
            sf = Float64(0)
        elif right == Float64(1):
            sf = Float64(1)
        else:
            sf = m64(Float64(0.5), left + right)
        var s = Float64(0)
        for i in range(numtaps):  # the gain sum, ascending
            var m = Float64(i) - alpha
            s = s + m64(h[i], cospi64(m64(m, sf)))
        for i in range(numtaps):  # driver-loop: over the taps
            h[i] = h[i] / s
    return h^


# ---------------------------------------------------------------- zpk


struct Zpk(Movable):
    """Zeros, poles and gain of a design (complex float64)."""

    var z: List[C64]
    var p: List[C64]
    var k: Float64

    def __init__(out self):
        self.z = List[C64]()
        self.p = List[C64]()
        self.k = Float64(1)


def _prod_neg(v: List[C64]) -> C64:
    """prod(-v), ascending."""
    var acc = C64(Float64(1), Float64(0))
    for i in range(len(v)):  # driver-loop: over the roots
        acc = c64_mul(acc, c64_neg(v[i]))
    return acc


def _angle_m(m: Int, n: Int) -> SIMD[DType.float64, 2]:
    """(cos, sin) of pi m / (2 n) for an integer m (possibly negative), by the FFT family's twiddle rule at
    t = m mod 4 n of 4 n points."""
    var four = 4 * n
    var t = m % four
    if t < 0:
        t += four
    return fft_cos_sin64(t, four)


def _buttap(n: Int) -> Zpk:
    """scipy.signal.buttap: no zeros, p = -exp(i pi m / (2 n)) for m = -n + 1, -n + 3, ..., n - 1, k = 1."""
    var out = Zpk()
    var m = -n + 1
    while m < n:  # driver-loop: over the poles
        var cs = _angle_m(m, n)
        out.p.append(C64(-cs[0], -cs[1]))
        m += 2
    return out^


def _cheb1ap(n: Int, rp: Float64) -> Zpk:
    """scipy.signal.cheb1ap: eps = sqrt(10^(rp / 10) - 1), mu = arcsinh(1 / eps) / n,
    p = -sinh(mu + i theta) with theta = pi m / (2 n); k = prod(-p).real, / sqrt(1 + eps^2) for even n."""
    var out = Zpk()
    var eps = sqrt64(pow10_64(m64(Float64(0.1), rp)) - Float64(1))
    var mu = m64(Float64(1) / Float64(n), asinh64(Float64(1) / eps))
    var sh = sinh64(mu)
    var ch = cosh64(mu)
    var m = -n + 1
    while m < n:  # driver-loop: over the poles
        var cs = _angle_m(m, n)
        out.p.append(C64(-m64(sh, cs[0]), -m64(ch, cs[1])))
        m += 2
    var k = _prod_neg(out.p).re
    if n % 2 == 0:
        k = k / sqrt64(Float64(1) + m64(eps, eps))
    out.k = k
    return out^


def _cheb2ap(n: Int, rs: Float64) -> Zpk:
    """scipy.signal.cheb2ap: de = 1 / sqrt(10^(rs / 10) - 1), mu = arcsinh(1 / de) / n; zeros i / sin(pi m / (2 n))
    (m = 0 skipped for odd n); Butterworth poles warped (sinh(mu) re, cosh(mu) im) and inverted;
    k = (prod(-p) / prod(-z)).real."""
    var out = Zpk()
    var de = Float64(1) / sqrt64(pow10_64(m64(Float64(0.1), rs)) - Float64(1))
    var mu = asinh64(Float64(1) / de) / Float64(n)
    var m = -n + 1
    while m < n:  # driver-loop: over the zeros
        if m != 0:
            var s = _angle_m(m, n)[1]
            out.z.append(C64(Float64(0), Float64(1) / s))
        m += 2
    var sh = sinh64(mu)
    var ch = cosh64(mu)
    m = -n + 1
    while m < n:  # driver-loop: over the poles
        var cs = _angle_m(m, n)
        var w = C64(m64(sh, -cs[0]), m64(ch, -cs[1]))
        out.p.append(c64_div(C64(Float64(1), Float64(0)), w))
        m += 2
    out.k = c64_div(_prod_neg(out.p), _prod_neg(out.z)).re
    return out^


def _pow_int(x: Float64, d: Int) -> Float64:
    """x^d for an integer d >= 0, by d pinned products in order."""
    var r = Float64(1)
    for _ in range(d):  # driver-loop: over the degree
        r = m64(r, x)
    return r


def _lp2lp(var f: Zpk, wo: Float64) -> Zpk:
    var degree = len(f.p) - len(f.z)
    for i in range(len(f.z)):  # driver-loop: over the zeros
        f.z[i] = c64_scale(f.z[i], wo)
    for i in range(len(f.p)):  # driver-loop: over the poles
        f.p[i] = c64_scale(f.p[i], wo)
    f.k = m64(f.k, _pow_int(wo, degree))
    return f^


def _lp2hp(var f: Zpk, wo: Float64) -> Zpk:
    var degree = len(f.p) - len(f.z)
    var gain = c64_div(_prod_neg(f.z), _prod_neg(f.p)).re
    var w = C64(wo, Float64(0))
    for i in range(len(f.z)):  # driver-loop: over the zeros
        f.z[i] = c64_div(w, f.z[i])
    for i in range(len(f.p)):  # driver-loop: over the poles
        f.p[i] = c64_div(w, f.p[i])
    for _ in range(degree):  # driver-loop: over the added zeros at the origin
        f.z.append(C64(Float64(0), Float64(0)))
    f.k = m64(f.k, gain)
    return f^


def _band_roots(src: List[C64], wo: Float64) -> List[C64]:
    """[r + sqrt(r^2 - wo^2) for r] followed by [r - sqrt(r^2 - wo^2) for r] (scipy's concatenate order)."""
    var out = List[C64]()
    var w2 = C64(m64(wo, wo), Float64(0))
    var roots = List[C64]()
    for i in range(len(src)):  # driver-loop: over the roots
        roots.append(c64_sqrt(c64_sub(c64_mul(src[i], src[i]), w2)))
    for i in range(len(src)):  # driver-loop: over the roots
        out.append(c64_add(src[i], roots[i]))
    for i in range(len(src)):  # driver-loop: over the roots
        out.append(c64_sub(src[i], roots[i]))
    return out^


def _lp2bp(var f: Zpk, wo: Float64, bw: Float64) -> Zpk:
    var degree = len(f.p) - len(f.z)
    var zl = List[C64]()
    for i in range(len(f.z)):  # driver-loop: over the zeros
        zl.append(c64_scale(c64_scale(f.z[i], bw), Float64(0.5)))
    var pl = List[C64]()
    for i in range(len(f.p)):  # driver-loop: over the poles
        pl.append(c64_scale(c64_scale(f.p[i], bw), Float64(0.5)))
    var out = Zpk()
    out.z = _band_roots(zl, wo)
    out.p = _band_roots(pl, wo)
    for _ in range(degree):  # driver-loop: over the added zeros at the origin
        out.z.append(C64(Float64(0), Float64(0)))
    out.k = m64(f.k, _pow_int(bw, degree))
    return out^


def _lp2bs(var f: Zpk, wo: Float64, bw: Float64) -> Zpk:
    var degree = len(f.p) - len(f.z)
    var half = C64(m64(bw, Float64(0.5)), Float64(0))
    var zh = List[C64]()
    for i in range(len(f.z)):  # driver-loop: over the zeros
        zh.append(c64_div(half, f.z[i]))
    var ph = List[C64]()
    for i in range(len(f.p)):  # driver-loop: over the poles
        ph.append(c64_div(half, f.p[i]))
    var out = Zpk()
    out.z = _band_roots(zh, wo)
    out.p = _band_roots(ph, wo)
    for _ in range(degree):  # driver-loop: over the added zeros at +i wo
        out.z.append(C64(Float64(0), wo))
    for _ in range(degree):  # driver-loop: over the added zeros at -i wo
        out.z.append(C64(Float64(0), -wo))
    out.k = m64(f.k, c64_div(_prod_neg(f.z), _prod_neg(f.p)).re)
    return out^


def _bilinear(var f: Zpk, fs: Float64) -> Zpk:
    """scipy.signal.bilinear_zpk: (fs2 + r) / (fs2 - r), fs2 = 2 fs; degree zeros at -1;
    k prod(fs2 - z) / prod(fs2 - p)."""
    var degree = len(f.p) - len(f.z)
    var fs2 = C64(m64(Float64(2), fs), Float64(0))
    var num = C64(Float64(1), Float64(0))
    var den = C64(Float64(1), Float64(0))
    for i in range(len(f.z)):  # driver-loop: over the zeros
        num = c64_mul(num, c64_sub(fs2, f.z[i]))
        f.z[i] = c64_div(c64_add(fs2, f.z[i]), c64_sub(fs2, f.z[i]))
    for i in range(len(f.p)):  # driver-loop: over the poles
        den = c64_mul(den, c64_sub(fs2, f.p[i]))
        f.p[i] = c64_div(c64_add(fs2, f.p[i]), c64_sub(fs2, f.p[i]))
    for _ in range(degree):  # driver-loop: over the added zeros at -1
        f.z.append(C64(Float64(-1), Float64(0)))
    f.k = m64(f.k, c64_div(num, den).re)
    return f^


def iir_design(order: Int, wn_in: List[Float64], rp: Float64, rs: Float64, btype: Int, analog: Bool, ftype: Int,
               fs: Float64, has_fs: Bool) raises -> Zpk:
    """scipy.signal.iirfilter for ftype butter / cheby1 / cheby2: the zeros, poles and gain."""
    if order < 1:
        raise Error("ValueError: mojolearn.signal: the filter order N must be a positive integer, got " + String(order))
    var wn = wn_in.copy()
    if has_fs:
        if analog:
            raise Error("ValueError: fs cannot be specified for an analog filter")
        for i in range(len(wn)):  # driver-loop: over the critical frequencies
            wn[i] = wn[i] / (fs * Float64(0.5))
    for i in range(len(wn)):  # driver-loop: over the critical frequencies
        if not (wn[i] > Float64(0)):
            raise Error("ValueError: filter critical frequencies must be greater than 0")
    if len(wn) > 1 and not (wn[0] < wn[1]):
        raise Error("ValueError: Wn[0] must be less than Wn[1]")
    if ftype == FT_CHEBY1 and rp < Float64(0):
        raise Error("ValueError: passband ripple (rp) must be positive")
    if ftype == FT_CHEBY2 and rs < Float64(0):
        raise Error("ValueError: stopband attenuation (rs) must be positive")
    var f: Zpk
    if ftype == FT_BUTTER:
        f = _buttap(order)
    elif ftype == FT_CHEBY1:
        f = _cheb1ap(order, rp)
    else:
        f = _cheb2ap(order, rs)
    var warped = List[Float64]()
    if not analog:
        for i in range(len(wn)):  # driver-loop: over the critical frequencies
            if wn[i] >= Float64(1):
                if has_fs:
                    raise Error("ValueError: Digital filter critical frequencies must be 0 < Wn < fs/2 (fs="
                                + String(fs) + " -> fs/2=" + String(fs * Float64(0.5)) + ")")
                raise Error("ValueError: Digital filter critical frequencies must be 0 < Wn < 1")
            # 2 fs tan(pi Wn / fs) with fs = 2: 4 tan(pi Wn / 2)
            warped.append(m64(Float64(4), tanpi64(m64(wn[i], Float64(0.5)))))
    else:
        warped = wn.copy()
    if btype == BT_LOWPASS or btype == BT_HIGHPASS:
        if len(wn) != 1:
            raise Error("ValueError: Must specify a single critical frequency Wn for lowpass or highpass filter")
        if btype == BT_LOWPASS:
            f = _lp2lp(f^, warped[0])
        else:
            f = _lp2hp(f^, warped[0])
    else:
        if len(wn) != 2:
            raise Error("ValueError: Wn must specify start and stop frequencies for bandpass or bandstop filter")
        var bw = warped[1] - warped[0]
        var wo = sqrt64(m64(warped[0], warped[1]))
        if btype == BT_BANDPASS:
            f = _lp2bp(f^, wo, bw)
        else:
            f = _lp2bs(f^, wo, bw)
    if not analog:
        f = _bilinear(f^, Float64(2))
    return f^


# ---------------------------------------------------------------- ba and sos


def poly_real(roots: List[C64]) -> List[Float64]:
    """numpy.poly's coefficients (leading 1) as real words: a = [1]; for each root r in order,
    a = convolve(a, [1, -r]) (new_i = a_i + (-r) a_{i-1}); the real parts (the designs' roots are conjugate-closed)."""
    var a = List[C64]()
    a.append(C64(Float64(1), Float64(0)))
    for j in range(len(roots)):  # driver-loop: over the roots
        var nr = c64_neg(roots[j])
        var nxt = List[C64]()
        nxt.append(a[0])
        for i in range(1, len(a)):  # driver-loop: over the coefficients
            nxt.append(c64_add(a[i], c64_mul(nr, a[i - 1])))
        nxt.append(c64_mul(nr, a[len(a) - 1]))
        a = nxt^
    var out = List[Float64]()
    for i in range(len(a)):  # driver-loop: over the coefficients
        out.append(a[i].re)
    return out^


def zpk2tf_b(f: Zpk) -> List[Float64]:
    """b = k poly(z)."""
    var b = poly_real(f.z)
    for i in range(len(b)):  # driver-loop: over the coefficients
        b[i] = m64(f.k, b[i])
    return b^


def zpk2tf_a(f: Zpk) -> List[Float64]:
    return poly_real(f.p)


def _stable_sort_by(mut v: List[C64], key_re: Bool):
    """Insertion sort (STABLE: ties keep the input order) by (re, |im|) when `key_re`, else by |im| only."""
    for i in range(1, len(v)):  # driver-loop: over the roots (a design has a few dozen at most)
        var x = v[i]
        var j = i - 1
        while j >= 0:  # driver-loop: the insertion walk
            var y = v[j]
            var greater: Bool
            if key_re:
                greater = y.re > x.re or (y.re == x.re and abs(y.im) > abs(x.im))
            else:
                greater = abs(y.im) > abs(x.im)
            if not greater:
                break
            v[j + 1] = y
            j -= 1
        v[j + 1] = x


def cplxreal(z_in: List[C64]) raises -> List[C64]:
    """scipy.signal._cplxreal, returned concatenated (the conjugate pairs' positive halves, then the reals as
    values with im = +0), as zpk2sos uses it."""
    var tol = m64(Float64(100), _EPS64)
    var z = z_in.copy()
    _stable_sort_by(z, True)
    var zr = List[C64]()
    var zp = List[C64]()
    var zn = List[C64]()
    for i in range(len(z)):  # driver-loop: over the roots
        if abs(z[i].im) <= m64(tol, c64_abs(z[i])):
            zr.append(C64(z[i].re, Float64(0)))
        elif z[i].im > Float64(0):
            zp.append(z[i])
        else:
            zn.append(z[i])
    if len(zp) != len(zn):
        raise Error("ValueError: Array contains complex value with no matching conjugate.")
    # runs of (approximately) the same real part, each sorted by |imaginary part| (stable)
    var start = 0
    while start < len(zp):  # driver-loop: over the runs
        var stop = start + 1
        while stop < len(zp) and zp[stop].re - zp[stop - 1].re <= m64(tol, c64_abs(zp[stop - 1])):  # driver-loop
            stop += 1
        if stop - start > 1:
            var rp = List[C64]()
            var rn = List[C64]()
            for i in range(start, stop):  # driver-loop: over the run
                rp.append(zp[i])
                rn.append(zn[i])
            _stable_sort_by(rp, False)
            _stable_sort_by(rn, False)
            for i in range(start, stop):  # driver-loop: over the run
                zp[i] = rp[i - start]
                zn[i] = rn[i - start]
        start = stop
    var out = List[C64]()
    for i in range(len(zp)):  # driver-loop: over the pairs
        if c64_abs(c64_sub(zp[i], c64_conj(zn[i]))) > m64(tol, c64_abs(zn[i])):
            raise Error("ValueError: Array contains complex value with no matching conjugate.")
        out.append(c64_scale(c64_add(zp[i], c64_conj(zn[i])), Float64(0.5)))
    for i in range(len(zr)):  # driver-loop: over the reals
        out.append(zr[i])
    return out^


def _idx_worst(p: List[C64]) -> Int:
    """argmin |1 - |p_i|| (the pole closest to the unit circle); TIE -> the lowest index."""
    var best = 0
    var bv = abs(Float64(1) - c64_abs(p[0]))
    for i in range(1, len(p)):  # driver-loop: over the poles
        var v = abs(Float64(1) - c64_abs(p[i]))
        if v < bv:
            bv = v
            best = i
    return best


comptime _NEAR_ANY = 0
comptime _NEAR_REAL = 1
comptime _NEAR_COMPLEX = 2


def _nearest(fro: List[C64], to: C64, which: Int) raises -> Int:
    """scipy's _nearest_real_complex_idx with a STABLE order: the smallest |fro_i - to| among the admissible
    entries; TIE -> the lowest index."""
    var best = -1
    var bv = Float64(0)
    for i in range(len(fro)):  # driver-loop: over the zeros
        var real = c64_is_real(fro[i])
        if which == _NEAR_REAL and not real:
            continue
        if which == _NEAR_COMPLEX and real:
            continue
        var d = c64_abs(c64_sub(fro[i], to))
        if best < 0 or d < bv:
            best = i
            bv = d
    if best < 0:
        raise Error("RuntimeError: mojolearn.signal: zpk2sos found no zero to pair")
    return best


def _count_real(v: List[C64]) -> Int:
    var c = 0
    for i in range(len(v)):  # driver-loop: over the roots
        if c64_is_real(v[i]):
            c += 1
    return c


def _section(mut sos: List[Float64], si: Int, z: List[C64], p: List[C64]):
    """scipy's _single_zpksos(z, p, 1) into row si: b right-aligned in words 0..2, a in 3..5."""
    var b = poly_real(z)
    var a = poly_real(p)
    for i in range(len(b)):  # driver-loop: over the numerator
        sos[si * 6 + 3 - len(b) + i] = b[i]
    for i in range(len(a)):  # driver-loop: over the denominator
        sos[si * 6 + 6 - len(a) + i] = a[i]


def zpk2sos(f: Zpk) raises -> List[Float64]:
    """scipy.signal.zpk2sos(z, p, k, pairing='nearest') of a digital design: n_sections x 6 words, row-major."""
    var z = f.z.copy()
    var p = f.p.copy()
    if len(z) == 0 and len(p) == 0:
        var one: List[Float64] = [f.k, Float64(0), Float64(0), Float64(1), Float64(0), Float64(0)]
        return one^
    while len(p) < len(z):  # driver-loop: pad the poles with zeros at the origin
        p.append(C64(Float64(0), Float64(0)))
    while len(z) < len(p):  # driver-loop: pad the zeros with zeros at the origin
        z.append(C64(Float64(0), Float64(0)))
    var n_sections = (len(p) + 1) // 2
    if len(p) % 2 == 1:
        p.append(C64(Float64(0), Float64(0)))
        z.append(C64(Float64(0), Float64(0)))
    z = cplxreal(z)
    p = cplxreal(p)
    var sos = List[Float64](length=6 * n_sections, fill=Float64(0))
    var origin = C64(Float64(0), Float64(0))
    for si in range(n_sections - 1, -1, -1):  # driver-loop: over the sections, the "worst" poles last
        var i1 = _idx_worst(p)
        var p1 = p.pop(i1)
        if c64_is_real(p1) and _count_real(p) == 0:
            # special case (1): the last remaining real pole
            var zi = _nearest(z, p1, _NEAR_REAL)
            var z1 = z.pop(zi)
            var zz: List[C64] = [z1, origin]
            var pp: List[C64] = [p1, origin]
            _section(sos, si, zz, pp)
        elif (len(p) + 1 == len(z) and not c64_is_real(p1) and _count_real(p) == 1 and _count_real(z) == 1):
            # special case (2): one real pole and one real zero left; pair with a complex zero
            var zi = _nearest(z, p1, _NEAR_COMPLEX)
            var z1 = z.pop(zi)
            var zz: List[C64] = [z1, c64_conj(z1)]
            var pp: List[C64] = [p1, c64_conj(p1)]
            _section(sos, si, zz, pp)
        else:
            var p2: C64
            if c64_is_real(p1):
                # the worst remaining REAL pole (TIE -> the lowest index among the reals)
                var best = -1
                var bv = Float64(0)
                for i in range(len(p)):  # driver-loop: over the poles
                    if c64_is_real(p[i]):
                        var v = abs(Float64(1) - c64_abs(p[i]))
                        if best < 0 or v < bv:
                            best = i
                            bv = v
                p2 = p.pop(best)
            else:
                p2 = c64_conj(p1)
            if len(z) > 0:
                var zi = _nearest(z, p1, _NEAR_ANY)
                var z1 = z.pop(zi)
                if not c64_is_real(z1):
                    var zz: List[C64] = [z1, c64_conj(z1)]
                    var pp: List[C64] = [p1, p2]
                    _section(sos, si, zz, pp)
                elif len(z) > 0:
                    var zj = _nearest(z, p1, _NEAR_REAL)
                    var z2 = z.pop(zj)
                    var zz: List[C64] = [z1, z2]
                    var pp: List[C64] = [p1, p2]
                    _section(sos, si, zz, pp)
                else:
                    var zz: List[C64] = [z1]
                    var pp: List[C64] = [p1, p2]
                    _section(sos, si, zz, pp)
            else:
                var zz = List[C64]()
                var pp: List[C64] = [p1, p2]
                _section(sos, si, zz, pp)
    for i in range(3):  # the gain in the first section
        sos[i] = m64(sos[i], f.k)
    return sos^


# ---------------------------------------------------------------- lfilter_zi, sosfilt_zi


def normalize_ba(b_in: List[Float64], a_in: List[Float64], mut b: List[Float64], mut a: List[Float64]) raises:
    """scipy's preparation: leading zeros of `a` stripped, both divided by a[0] when it is not 1, both padded with
    zeros to max(len(a), len(b))."""
    var start = 0
    while start < len(a_in) - 1 and a_in[start] == Float64(0):  # driver-loop: over a's leading zeros
        start += 1
    if len(a_in) == 0 or a_in[start] == Float64(0):
        raise Error("ValueError: There must be at least one nonzero `a` coefficient.")
    var a0 = a_in[start]
    a = List[Float64]()
    b = List[Float64]()
    for i in range(start, len(a_in)):  # driver-loop: over the coefficients
        a.append(a_in[i] / a0 if a0 != Float64(1) else a_in[i])
    for i in range(len(b_in)):  # driver-loop: over the coefficients
        b.append(b_in[i] / a0 if a0 != Float64(1) else b_in[i])
    while len(a) < len(b):  # driver-loop: pad
        a.append(Float64(0))
    while len(b) < len(a):  # driver-loop: pad
        b.append(Float64(0))


def lfilter_zi_design(b_in: List[Float64], a_in: List[Float64]) raises -> List[Float64]:
    """scipy.signal.lfilter_zi by the closed form in the module note: L = max(len(a), len(b)) - 1 words."""
    var b = List[Float64]()
    var a = List[Float64]()
    normalize_ba(b_in, a_in, b, a)
    var n = len(a)
    var big_l = n - 1
    var out = List[Float64]()
    if big_l == 0:
        return out^
    var bv = List[Float64]()
    var sb = Float64(0)
    for i in range(big_l):  # driver-loop: over the states; sum(B) ascending
        var v = b[i + 1] - m64(a[i + 1], b[0])
        bv.append(v)
        sb = sb + v
    var sa = Float64(0)
    for i in range(n):  # sum(a) ascending
        sa = sa + a[i]
    if sa == Float64(0):
        raise Error("ValueError: mojolearn.signal.lfilter_zi: the denominator has a root at z = 1 (sum(a) == 0); "
                    + "the steady state does not exist")
    var z0 = sb / sa
    out.append(z0)
    var cur = z0
    for i in range(big_l - 1):  # driver-loop: over the states
        cur = (m64(a[i + 1], z0) + cur) - bv[i]
        out.append(cur)
    return out^


def sosfilt_zi_design(sos: List[Float64], n_sections: Int) raises -> List[Float64]:
    """scipy.signal.sosfilt_zi: n_sections x 2 words; section s is scale_s lfilter_zi(b_s, a_s) with
    scale_s = prod_{r < s} sum(b_r) / sum(a_r)."""
    var out = List[Float64]()
    var scale = Float64(1)
    for s in range(n_sections):  # driver-loop: over the sections
        var b = List[Float64]()
        var a = List[Float64]()
        for i in range(3):
            b.append(sos[6 * s + i])
            a.append(sos[6 * s + 3 + i])
        var zi = lfilter_zi_design(b, a)
        for i in range(2):
            out.append(m64(scale, zi[i]) if i < len(zi) else Float64(0))
        var sb = (b[0] + b[1]) + b[2]
        var sa = (a[0] + a[1]) + a[2]
        scale = m64(scale, sb / sa)
    return out^
