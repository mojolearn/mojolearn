# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SIGNAL DESIGNS OVER FLOAT64 WORDS, one body for the host cores and every GPU kernel (lane gpu-owed-2,
2026-12-02): get_window, firwin, butter / cheby1 / cheby2, lfilter_zi and sosfilt_zi on the device. Before (lanes
nf-signal, cov-nf-a), the designs were float64 host code (signal/design.mojo, signal/windows.mojo over
signal/sig_math.mojo) run by the door for every `device=`.

Every value is a float64 WORD (core/d64_words.mojo: the native double on the host, soft binary64 in an Apple kernel,
the same IEEE word for add, sub, mul, div, sqrt; core/d64_math.mojo's sin(pi x), cos(pi x), tan(pi x), 10^x, the
hyperbolic functions and I0 are signal/sig_math.mojo's statement for statement). The bodies below are the float64
designs' statement for statement, every pinned product `m64` a `dmul`, so the host column keeps the words the float64
code made and every device column equals them. `dcos_sin` is x_fft/fft_plan.mojo `fft_cos_sin64` (the FFT family's
twiddle rule) over words; the complex helpers `cw_*` are sig_math's `c64_*`.

THE UNITS (signal/host/design_host.mojo runs them across the cores, signal/device/design_device.mojo one per thread):
  win_value_unit     one window point (get_window; firwin's window)
  fir_tap_unit       one firwin tap: the band sum times the window point
  fir_gain_unit      one tap's gain term h_i cos(pi m_i f) (scale=True)
  fir_gain_sum       the gain: the terms added in ascending tap order (one unit: a pass over the taps' words)
  iir_unit           one whole butter / cheby1 / cheby2 design (prototype, frequency transform, bilinear, then the
                     zpk, ba or sos form): one unit per design, serial by nature (zpk2sos pairs the roots one section
                     at a time, each choice reading the roots the last one left)
  lzi_unit           lfilter_zi: the closed form's recurrence (serial by nature: z_{i+1} reads z_i)
  szi_section_unit   sosfilt_zi: one section's lfilter_zi and its DC gain ratio
  szi_scales         the sections' running gain product (one unit: a pass over the sections)
  szi_scale_unit     one section's states times its scale
Nothing here allocates, launches or reads Python; each unit writes only its own words.
"""
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_TWO, dadd, dsub, dmul, ddiv, dsqrt, dexp, dlt, dle, dgt, dge, deq, dneg,
    dabs, dfloor, dto_int, dfrom_int,
)
from core.d64_math import D64_PI, dsinpi, dcospi, dtanpi, dpow, dsinh, dcosh, dasinh, dbessel_i0
from core.special_d64 import sd_expm1
from signal.windows import (
    WIN_BOXCAR, WIN_TRIANG, WIN_PARZEN, WIN_BOHMAN, WIN_BLACKMAN, WIN_NUTTALL, WIN_BLACKMANHARRIS, WIN_FLATTOP,
    WIN_BARTLETT, WIN_HANN, WIN_BARTHANN, WIN_HAMMING, WIN_COSINE, WIN_KAISER, WIN_GAUSSIAN, WIN_GENERAL_GAUSSIAN,
    WIN_TUKEY, WIN_EXPONENTIAL, WIN_LANCZOS, WIN_GENERAL_HAMMING,
)

comptime DW = MutPointer[UInt64, MutAnyOrigin]

comptime FT_BUTTER = 0
comptime FT_CHEBY1 = 1
comptime FT_CHEBY2 = 2

comptime BT_LOWPASS = 0
comptime BT_HIGHPASS = 1
comptime BT_BANDPASS = 2
comptime BT_BANDSTOP = 3

#: iir_unit's output forms
comptime IIR_ZPK = 0
comptime IIR_BA = 1
comptime IIR_SOS = 2

#: a design's status word
comptime DS_OK = 0
#: cplxreal: "Array contains complex value with no matching conjugate."
comptime DS_NO_CONJUGATE = 1
#: zpk2sos found no zero to pair
comptime DS_NO_PAIR = 2
#: lfilter_zi: sum(a) == 0 (a pole at z = 1)
comptime DS_POLE_AT_ONE = 3
#: lfilter_zi: no nonzero `a` coefficient
comptime DS_NO_A = 4

# float64 constants as their bit patterns (a kernel holds no Float64)
comptime _W054 = UInt64(0x3FE147AE147AE148)  # 0.54
comptime _W046 = UInt64(0x3FDD70A3D70A3D71)  # 0.46
comptime _W042 = UInt64(0x3FDAE147AE147AE1)  # 0.42
comptime _W008 = UInt64(0x3FB47AE147AE147B)  # 0.08
comptime _W_NUT0 = UInt64(0x3FD744ED047AB904)  # 0.3635819
comptime _W_NUT1 = UInt64(0x3FDF4EAF251C193B)  # 0.4891775
comptime _W_NUT2 = UInt64(0x3FC17C17A89331A1)  # 0.1365995
comptime _W_NUT3 = UInt64(0x3F85CB0043F29E18)  # 0.0106411
comptime _W_BH0 = UInt64(0x3FD6F5C28F5C28F6)  # 0.35875
comptime _W_BH1 = UInt64(0x3FDF4024B33DAF8E)  # 0.48829
comptime _W_BH2 = UInt64(0x3FC2157689CA18BD)  # 0.14128
comptime _W_BH3 = UInt64(0x3F87EBAF102363B2)  # 0.01168
comptime _W_FT0 = UInt64(0x3FCB98174DFA5ED6)  # 0.21557895
comptime _W_FT1 = UInt64(0x3FDAAA1780A52BF4)  # 0.41663158
comptime _W_FT2 = UInt64(0x3FD1BEADF8FFB93C)  # 0.277263158
comptime _W_FT3 = UInt64(0x3FB5656E0BFFC627)  # 0.083578947
comptime _W_FT4 = UInt64(0x3F7C74D7E5A705B5)  # 0.006947368
comptime _W062 = UInt64(0x3FE3D70A3D70A3D7)  # 0.62
comptime _W048 = UInt64(0x3FDEB851EB851EB8)  # 0.48
comptime _W038 = UInt64(0x3FD851EB851EB852)  # 0.38
comptime _W_SIX = UInt64(0x4018000000000000)  # 6.0
comptime _W_FOUR = UInt64(0x4010000000000000)  # 4.0
comptime _W_NEG_ONE = UInt64(0xBFF0000000000000)  # -1.0
comptime _W_NEG_TWO = UInt64(0xC000000000000000)  # -2.0
comptime _W_NEG_HALF = UInt64(0xBFE0000000000000)  # -0.5
comptime _W_TENTH = UInt64(0x3FB999999999999A)  # 0.1
comptime _W_LN10 = UInt64(0x40026BB1BBB55516)  # log(10)
comptime _W_HUNDRED = UInt64(0x4059000000000000)  # 100.0
comptime _W_EPS = UInt64(0x3CB0000000000000)  # 2.220446049250313e-16
comptime _W_HALF_PI = UInt64(0x3FF921FB54442D18)  # 1.5707963267948966
comptime _W_QUARTER = UInt64(0x3FD0000000000000)  # 0.25
# the twiddle rule's Taylor coefficients (x_fft/fft_plan.mojo _S*, _C*; core/d64_math.mojo's words)
comptime _S1 = UInt64(0xBFC5555555555555)
comptime _S2 = UInt64(0x3F81111111111111)
comptime _S3 = UInt64(0xBF2A01A01A01A01A)
comptime _S4 = UInt64(0x3EC71DE3A556C734)
comptime _S5 = UInt64(0xBE5AE64567F544E4)
comptime _S6 = UInt64(0x3DE6124613A86D09)
comptime _S7 = UInt64(0xBD6AE7F3E733B81F)
comptime _S8 = UInt64(0x3CE952C77030AD4A)
comptime _C1 = UInt64(0xBFE0000000000000)
comptime _C2 = UInt64(0x3FA5555555555555)
comptime _C3 = UInt64(0xBF56C16C16C16C17)
comptime _C4 = UInt64(0x3EFA01A01A01A01A)
comptime _C5 = UInt64(0xBE927E4FB7789F5C)
comptime _C6 = UInt64(0x3E21EED8EFF8D898)
comptime _C7 = UInt64(0xBDA93974A8C07C9D)
comptime _C8 = UInt64(0x3D2AE7F3E733B81F)
comptime _C9 = UInt64(0xBCA6827863B97D97)


# ---------------------------------------------------------------- complex words (sig_math's c64_*)


@fieldwise_init
struct CW(ImplicitlyCopyable, Movable):
    """A complex float64 value as two words."""

    var re: D64
    var im: D64


@always_inline
def cw_add(a: CW, b: CW) -> CW:
    return CW(dadd(a.re, b.re), dadd(a.im, b.im))


@always_inline
def cw_sub(a: CW, b: CW) -> CW:
    return CW(dsub(a.re, b.re), dsub(a.im, b.im))


@always_inline
def cw_neg(a: CW) -> CW:
    return CW(dneg(a.re), dneg(a.im))


@always_inline
def cw_conj(a: CW) -> CW:
    return CW(a.re, dneg(a.im))


@always_inline
def cw_scale(a: CW, s: D64) -> CW:
    return CW(dmul(a.re, s), dmul(a.im, s))


@always_inline
def cw_mul(a: CW, b: CW) -> CW:
    var rr = dmul(a.re, b.re)
    var ii = dmul(a.im, b.im)
    var ri = dmul(a.re, b.im)
    var ir = dmul(a.im, b.re)
    return CW(dsub(rr, ii), dadd(ri, ir))


@always_inline
def cw_abs2(a: CW) -> D64:
    return dadd(dmul(a.re, a.re), dmul(a.im, a.im))


@always_inline
def cw_abs(a: CW) -> D64:
    return dsqrt(cw_abs2(a))


@always_inline
def cw_div(a: CW, b: CW) -> CW:
    var d = cw_abs2(b)
    var n = cw_mul(a, cw_conj(b))
    return CW(ddiv(n.re, d), ddiv(n.im, d))


@always_inline
def cw_sqrt(a: CW) -> CW:
    """The principal square root (sig_math `c64_sqrt`: numpy's branch cut, -0 imaginary counts as negative)."""
    if deq(a.re, D64_ZERO) and deq(a.im, D64_ZERO):
        return CW(D64_ZERO, a.im)
    var m = cw_abs(a)
    var t = dsqrt(dmul(dadd(m, dabs(a.re)), D64_HALF))
    var u = ddiv(dabs(a.im), dmul(D64_TWO, t))
    if dge(a.re, D64_ZERO):
        return CW(t, dneg(u) if dlt(a.im, D64_ZERO) else u)
    var neg = dlt(a.im, D64_ZERO) or (deq(a.im, D64_ZERO) and a.im != D64_ZERO)
    return CW(u, dneg(t) if neg else t)


@always_inline
def cw_is_real(a: CW) -> Bool:
    return deq(a.im, D64_ZERO)


@always_inline
def cw_get(v: DW, i: Int) -> CW:
    return CW(v[unsafe_offset=2 * i], v[unsafe_offset=2 * i + 1])


@always_inline
def cw_set(v: DW, i: Int, c: CW):
    v[unsafe_offset=2 * i] = c.re
    v[unsafe_offset=2 * i + 1] = c.im


# ---------------------------------------------------------------- the twiddle rule (x_fft/fft_plan.mojo)


@always_inline
def _horner(p: D64, x2: D64, c: D64) -> D64:
    return dadd(dmul(p, x2), c)


@always_inline
def _sin_cos_reduced(a: Int, n: Int) -> CW:
    """(sin x, cos x) as (re, im) for x = (a / n) (pi / 2), 0 <= a <= n / 2 (fft_plan `_sin_cos_reduced`)."""
    var x = dmul(ddiv(dfrom_int(a), dfrom_int(n)), _W_HALF_PI)
    var x2 = dmul(x, x)
    var ps = _horner(_S8, x2, _S7)
    ps = _horner(ps, x2, _S6)
    ps = _horner(ps, x2, _S5)
    ps = _horner(ps, x2, _S4)
    ps = _horner(ps, x2, _S3)
    ps = _horner(ps, x2, _S2)
    ps = _horner(ps, x2, _S1)
    ps = _horner(ps, x2, D64_ONE)
    var pc = _horner(_C9, x2, _C8)
    pc = _horner(pc, x2, _C7)
    pc = _horner(pc, x2, _C6)
    pc = _horner(pc, x2, _C5)
    pc = _horner(pc, x2, _C4)
    pc = _horner(pc, x2, _C3)
    pc = _horner(pc, x2, _C2)
    pc = _horner(pc, x2, _C1)
    pc = _horner(pc, x2, D64_ONE)
    return CW(dmul(x, ps), pc)


@always_inline
def dcos_sin(t: Int, n: Int) -> CW:
    """(cos, sin) of 2 pi t / n as (re, im), 0 <= t < n (fft_plan `fft_cos_sin64`)."""
    var q = (4 * t) // n
    var r = 4 * t - q * n
    var c: D64
    var s: D64
    if 2 * r <= n:
        var sc = _sin_cos_reduced(r, n)
        s = sc.re
        c = sc.im
    else:
        var sc = _sin_cos_reduced(n - r, n)
        c = sc.re
        s = sc.im
    if q == 0:
        return CW(c, s)
    if q == 1:
        return CW(dneg(s), c)
    if q == 2:
        return CW(dneg(c), dneg(s))
    return CW(s, dneg(c))


# ---------------------------------------------------------------- windows (signal/windows.mojo's definitions)


@always_inline
def _cos_terms(code: Int) -> Int:
    if code == WIN_BLACKMAN:
        return 3
    if code == WIN_NUTTALL or code == WIN_BLACKMANHARRIS:
        return 4
    if code == WIN_FLATTOP:
        return 5
    return 2


@always_inline
def _cos_coef(code: Int, k: Int, p0: D64) -> D64:
    """The cosine-sum windows' coefficient k (scipy.signal.windows)."""
    if code == WIN_HANN:
        return D64_HALF
    if code == WIN_HAMMING:
        return _W054 if k == 0 else _W046
    if code == WIN_GENERAL_HAMMING:
        return p0 if k == 0 else dsub(D64_ONE, p0)
    if code == WIN_BLACKMAN:
        return _W042 if k == 0 else (D64_HALF if k == 1 else _W008)
    if code == WIN_NUTTALL:
        return _W_NUT0 if k == 0 else (_W_NUT1 if k == 1 else (_W_NUT2 if k == 2 else _W_NUT3))
    if code == WIN_BLACKMANHARRIS:
        return _W_BH0 if k == 0 else (_W_BH1 if k == 1 else (_W_BH2 if k == 2 else _W_BH3))
    return _W_FT0 if k == 0 else (_W_FT1 if k == 1 else (_W_FT2 if k == 2 else (_W_FT3 if k == 3 else _W_FT4)))


@always_inline
def _cos_sum(n: Int, m: Int, code: Int, p0: D64) -> D64:
    """scipy's general_cosine at point n of m: sum_k (-1)^k a_k cos(2 pi k n / (m - 1)), k ascending."""
    var d = m - 1
    var w = _cos_coef(code, 0, p0)
    for k in range(1, _cos_terms(code)):  # the cosine sum's terms (at most five)
        var c = dcos_sin((k * n) % d, d).re
        var term = dmul(_cos_coef(code, k, p0), c)
        if k % 2 == 1:
            w = dsub(w, term)
        else:
            w = dadd(w, term)
    return w


def win_point(code: Int, p0: D64, p1: D64, count: Int, center_none: Bool, n: Int, m: Int) -> D64:
    """Point n of the SYMMETRIC window of m >= 2 points (signal/windows.mojo's former `_point`)."""
    var mf = dfrom_int(m)
    var d = dfrom_int(m - 1)
    var nf = dfrom_int(n)
    if code == WIN_BOXCAR:
        return D64_ONE
    if (code == WIN_HANN or code == WIN_HAMMING or code == WIN_GENERAL_HAMMING or code == WIN_BLACKMAN
            or code == WIN_NUTTALL or code == WIN_BLACKMANHARRIS or code == WIN_FLATTOP):
        return _cos_sum(n, m, code, p0)
    if code == WIN_TRIANG:
        var j = n if n < (m + 1) // 2 else m - 1 - n
        var k = dfrom_int(j + 1)
        if m % 2 == 0:
            return ddiv(dsub(dmul(D64_TWO, k), D64_ONE), mf)
        return ddiv(dmul(D64_TWO, k), dadd(mf, D64_ONE))
    if code == WIN_BARTLETT:
        var r = ddiv(dmul(D64_TWO, nf), d)
        if dle(nf, dmul(d, D64_HALF)):
            return r
        return dsub(D64_TWO, r)
    if code == WIN_PARZEN:
        var a = dabs(dsub(nf, dmul(d, D64_HALF)))
        var x = ddiv(a, dmul(mf, D64_HALF))
        if dle(a, dmul(d, _W_QUARTER)):
            var x2 = dmul(x, x)
            return dadd(dsub(D64_ONE, dmul(_W_SIX, x2)), dmul(_W_SIX, dmul(x2, x)))
        var u = dsub(D64_ONE, x)
        return dmul(D64_TWO, dmul(dmul(u, u), u))
    if code == WIN_BOHMAN:
        if n == 0 or n == m - 1:
            return D64_ZERO
        var t = abs(2 * n - (m - 1))
        var fac = ddiv(dfrom_int(t), d)
        var cs = dcos_sin(t, 2 * (m - 1))
        return dadd(dmul(dsub(D64_ONE, fac), cs.re), dmul(ddiv(D64_ONE, D64_PI), cs.im))
    if code == WIN_BARTHANN:
        var t = abs(2 * n - (m - 1))
        var fac = ddiv(dfrom_int(t), dmul(D64_TWO, d))
        var c = dcos_sin(t, 2 * (m - 1)).re
        return dadd(dsub(_W062, dmul(_W048, fac)), dmul(_W038, c))
    if code == WIN_COSINE:
        return dcos_sin(2 * n + 1, 4 * m).im
    if code == WIN_LANCZOS:
        var t = abs(2 * n - (m - 1))
        if t == 0:
            return D64_ONE
        var s = dcos_sin(t, 2 * (m - 1)).im
        return ddiv(s, dmul(D64_PI, ddiv(dfrom_int(t), d)))
    if code == WIN_KAISER:
        var alpha = dmul(d, D64_HALF)
        var r = ddiv(dsub(nf, alpha), alpha)
        var arg = dsub(D64_ONE, dmul(r, r))
        if dlt(arg, D64_ZERO):
            arg = D64_ZERO
        return ddiv(dbessel_i0(dmul(p0, dsqrt(arg))), dbessel_i0(p0))
    if code == WIN_GAUSSIAN:
        var c = dsub(nf, dmul(d, D64_HALF))
        return dexp(dneg(ddiv(dmul(c, c), dmul(D64_TWO, dmul(p0, p0)))))
    if code == WIN_GENERAL_GAUSSIAN:
        var c = dabs(ddiv(dsub(nf, dmul(d, D64_HALF)), p1))
        return dexp(dmul(_W_NEG_HALF, dpow(c, dmul(D64_TWO, p0))))
    if code == WIN_EXPONENTIAL:
        var center = dmul(d, D64_HALF)
        var tau = D64_ONE
        if count >= 1 and not center_none:
            center = p0
        if count >= 2:
            tau = p1
        return dexp(dneg(ddiv(dabs(dsub(nf, center)), tau)))
    if code == WIN_TUKEY:
        var alpha = p0 if count >= 1 else D64_HALF
        var width = dto_int(dfloor(dmul(dmul(alpha, d), D64_HALF)))
        if n <= width:
            var x = dadd(_W_NEG_ONE, ddiv(ddiv(dmul(D64_TWO, nf), alpha), d))
            return dmul(D64_HALF, dadd(D64_ONE, dcospi(x)))
        if n >= m - width - 1:
            var x = dadd(dadd(ddiv(_W_NEG_TWO, alpha), D64_ONE), ddiv(ddiv(dmul(D64_TWO, nf), alpha), d))
            return dmul(D64_HALF, dadd(D64_ONE, dcospi(x)))
        return D64_ONE
    return D64_ZERO  # the door admits only the codes above


@always_inline
def win_value_unit(i: Int, code: Int, p0: D64, p1: D64, count: Int, center_none: Bool, length: Int,
                   sym: Bool) -> D64:
    """Point i of scipy.signal.windows.<name>(length, *params, sym=sym): sym=False is the symmetric window of
    length + 1 points without its last; Tukey's alpha <= 0 is the boxcar and alpha >= 1 the Hann window."""
    if length <= 1:
        return D64_ONE
    var m = length if sym else length + 1
    if code == WIN_TUKEY:
        var alpha = p0 if count >= 1 else D64_HALF
        if dle(alpha, D64_ZERO):
            return D64_ONE
        if dge(alpha, D64_ONE):
            return win_point(WIN_HANN, D64_ZERO, D64_ZERO, 0, False, i, m)
    return win_point(code, p0, p1, count, center_none, i, m)


# ---------------------------------------------------------------- firwin


@always_inline
def _dsinc(x: D64) -> D64:
    """numpy.sinc: sin(pi x) / (pi x), 1 at 0."""
    if deq(x, D64_ZERO):
        return D64_ONE
    return ddiv(dsinpi(x), dmul(D64_PI, x))


@always_inline
def fir_tap_unit(i: Int, numtaps: Int, edges: DW, ne: Int, code: Int, p0: D64, p1: D64, count: Int,
                 center_none: Bool, sym: Bool) -> D64:
    """Tap i of firwin before the scale: the bands' sums in band order (+ right sinc(right m), - left sinc(left m)),
    times the window's point i: symmetric (SciPy's fftbins=False), periodic (`sym` False) only for a '_periodic'
    window name (lane w671)."""
    var alpha = dmul(D64_HALF, dfrom_int(numtaps - 1))
    var m = dsub(dfrom_int(i), alpha)
    var v = D64_ZERO
    for b in range(ne // 2):  # the bands, in order
        var left = edges[unsafe_offset=2 * b]
        var right = edges[unsafe_offset=2 * b + 1]
        v = dadd(v, dmul(right, _dsinc(dmul(right, m))))
        v = dsub(v, dmul(left, _dsinc(dmul(left, m))))
    return dmul(v, win_value_unit(i, code, p0, p1, count, center_none, numtaps, sym))


@always_inline
def fir_scale_frequency(edges: DW) -> D64:
    """The frequency firwin's scale holds at unity gain: 0 for a lowpass first band, 1 (Nyquist) for a band reaching
    it, else the first band's centre."""
    var left = edges[unsafe_offset=0]
    var right = edges[unsafe_offset=1]
    if deq(left, D64_ZERO):
        return D64_ZERO
    if deq(right, D64_ONE):
        return D64_ONE
    return dmul(D64_HALF, dadd(left, right))


@always_inline
def fir_gain_unit(i: Int, numtaps: Int, h: DW, sf: D64) -> D64:
    var alpha = dmul(D64_HALF, dfrom_int(numtaps - 1))
    var m = dsub(dfrom_int(i), alpha)
    return dmul(h[unsafe_offset=i], dcospi(dmul(m, sf)))


def fir_gain_sum(g: DW, numtaps: Int) -> D64:
    """The gain: the terms added in ascending tap order (one unit: a pass over the numtaps words)."""
    var s = D64_ZERO
    for i in range(numtaps):  # the gain sum, ascending
        s = dadd(s, g[unsafe_offset=i])
    return s


# ---------------------------------------------------------------- butter, cheby1, cheby2 (scipy.signal.iirfilter)


@always_inline
def iir_roots(order: Int) -> Int:
    """The most roots a design of `order` holds at any step (band transforms double them; zpk2sos pads by one)."""
    return 2 * order + 2


@always_inline
def iir_out_words(order: Int, form: Int) -> Int:
    """Words of iir_unit's output: [status, ...]. ZPK: nz, np, k, then the zeros and the poles as (re, im) pairs;
    BA: len(b), len(a), b, a; SOS: the section count, then the sections' six words each."""
    var r = iir_roots(order)
    if form == IIR_ZPK:
        return 4 + 4 * r
    if form == IIR_BA:
        return 3 + 2 * (r + 1)
    return 2 + 6 * r


@always_inline
def iir_ws_words(order: Int) -> Int:
    """Workspace words of one iir_unit: six complex root tables, the polynomial table and the section scratch."""
    var r = iir_roots(order)
    return 12 * r + 2 * (r + 1) + 32


@always_inline
def _prod_neg(v: DW, n: Int) -> CW:
    """prod(-v), ascending."""
    var acc = CW(D64_ONE, D64_ZERO)
    for i in range(n):  # the roots
        acc = cw_mul(acc, cw_neg(cw_get(v, i)))
    return acc


@always_inline
def _angle_m(m: Int, n: Int) -> CW:
    """(cos, sin) of pi m / (2 n) for an integer m (possibly negative): the twiddle rule at t = m mod 4 n."""
    var four = 4 * n
    var t = m % four
    if t < 0:
        t += four
    return dcos_sin(t, four)


@always_inline
def _pow_int(x: D64, d: Int) -> D64:
    var r = D64_ONE
    for _ in range(d):  # the degree
        r = dmul(r, x)
    return r


def _band_roots(src: DW, n: Int, wo: D64, dst: DW, tmp: DW):
    """dst = [r + sqrt(r^2 - wo^2) for r in src] then [r - sqrt(r^2 - wo^2) for r in src] (scipy's order); tmp
    holds the n square roots. Their product is wo^2: where one is less than half of the other, a difference that cancels, it is
    wo^2 over the other (lane w831: the lower edge of a band many times wider than its centre lost its digits)."""
    var w2 = CW(dmul(wo, wo), D64_ZERO)
    for i in range(n):  # the roots
        var s = cw_get(src, i)
        cw_set(tmp, i, cw_sqrt(cw_sub(cw_mul(s, s), w2)))
    for i in range(n):  # the roots
        var up = cw_add(cw_get(src, i), cw_get(tmp, i))
        var down = cw_sub(cw_get(src, i), cw_get(tmp, i))
        var up_size = cw_abs(up)
        var down_size = cw_abs(down)
        if dlt(dmul(D64_TWO, down_size), up_size):
            down = cw_div(w2, up)
        elif dlt(dmul(D64_TWO, up_size), down_size):
            up = cw_div(w2, down)
        cw_set(dst, i, up)
        cw_set(dst, n + i, down)


@always_inline
def poly_build(roots: DW, n: Int, a: DW):
    """numpy.poly's complex coefficients (leading 1) into a (n + 1 complex words): a = [1]; for each root r in order,
    a = convolve(a, [1, -r]) in place from the top (new_i = a_i + (-r) a_{i-1})."""
    cw_set(a, 0, CW(D64_ONE, D64_ZERO))
    var length = 1
    for j in range(n):  # the roots
        var nr = cw_neg(cw_get(roots, j))
        cw_set(a, length, cw_mul(nr, cw_get(a, length - 1)))
        var i = length - 1
        while i >= 1:  # the coefficients, from the top
            cw_set(a, i, cw_add(cw_get(a, i), cw_mul(nr, cw_get(a, i - 1))))
            i -= 1
        length += 1


@always_inline
def poly_into(roots: DW, n: Int, a: DW, dst: DW, scale: D64, scaled: Bool):
    """numpy.poly's coefficients (leading 1) as the real parts (`poly_build`): dst[i] = re(a_i), times `scale` when
    `scaled`."""
    poly_build(roots, n, a)
    for i in range(n + 1):  # the coefficients
        dst[unsafe_offset=i] = dmul(scale, a[unsafe_offset=2 * i]) if scaled else a[unsafe_offset=2 * i]


@always_inline
def _greater(y: CW, x: CW, key_re: Bool) -> Bool:
    if key_re:
        return dgt(y.re, x.re) or (deq(y.re, x.re) and dgt(dabs(y.im), dabs(x.im)))
    return dgt(dabs(y.im), dabs(x.im))


def _stable_sort(v: DW, lo: Int, hi: Int, key_re: Bool):
    """Insertion sort of v[lo:hi] (STABLE: ties keep the input order) by (re, |im|) or by |im|."""
    for i in range(lo + 1, hi):  # the roots (a design has a few dozen at most)
        var x = cw_get(v, i)
        var j = i - 1
        while j >= lo:  # the insertion walk
            var y = cw_get(v, j)
            if not _greater(y, x, key_re):
                break
            cw_set(v, j + 1, y)
            j -= 1
        cw_set(v, j + 1, x)


def _cplxreal(v: DW, n: Int, w: DW, zr: DW, zp: DW, zn: DW, mut count: Int) -> Int:
    """scipy.signal._cplxreal of v[0:n] back into v (the conjugate pairs' positive halves, then the reals with
    im = +0), as zpk2sos uses it; `count` receives the new length. w, zr, zp, zn: n complex words of scratch each.
    Returns DS_OK or DS_NO_CONJUGATE."""
    var tol = dmul(_W_HUNDRED, _W_EPS)
    for i in range(n):  # the copy
        cw_set(w, i, cw_get(v, i))
    _stable_sort(w, 0, n, True)
    var nr = 0
    var npos = 0
    var nneg = 0
    for i in range(n):  # the roots
        var z = cw_get(w, i)
        if dle(dabs(z.im), dmul(tol, cw_abs(z))):
            cw_set(zr, nr, CW(z.re, D64_ZERO))
            nr += 1
        elif dgt(z.im, D64_ZERO):
            cw_set(zp, npos, z)
            npos += 1
        else:
            cw_set(zn, nneg, z)
            nneg += 1
    if npos != nneg:
        return DS_NO_CONJUGATE
    var start = 0
    while start < npos:  # the runs of (approximately) the same real part
        var stop = start + 1
        while stop < npos and dle(dsub(zp[unsafe_offset=2 * stop], zp[unsafe_offset=2 * (stop - 1)]), dmul(tol, cw_abs(cw_get(zp, stop - 1)))):
            stop += 1
        if stop - start > 1:
            _stable_sort(zp, start, stop, False)
            _stable_sort(zn, start, stop, False)
        start = stop
    for i in range(npos):  # the pairs
        var a = cw_get(zp, i)
        var b = cw_get(zn, i)
        if dgt(cw_abs(cw_sub(a, cw_conj(b))), dmul(tol, cw_abs(b))):
            return DS_NO_CONJUGATE
        cw_set(v, i, cw_scale(cw_add(a, cw_conj(b)), D64_HALF))
    for i in range(nr):  # the reals
        cw_set(v, npos + i, cw_get(zr, i))
    count = npos + nr
    return DS_OK


@always_inline
def _pop(v: DW, mut n: Int, i: Int) -> CW:
    var x = cw_get(v, i)
    for j in range(i, n - 1):  # the roots after it
        cw_set(v, j, cw_get(v, j + 1))
    n -= 1
    return x


@always_inline
def _count_real(v: DW, n: Int) -> Int:
    var c = 0
    for i in range(n):  # the roots
        if cw_is_real(cw_get(v, i)):
            c += 1
    return c


@always_inline
def _dist_worst(c: CW) -> D64:
    return dabs(dsub(D64_ONE, cw_abs(c)))


def _idx_worst(p: DW, n: Int) -> Int:
    """argmin |1 - |p_i|| (the pole closest to the unit circle); TIE -> the lowest index."""
    var best = 0
    var bv = _dist_worst(cw_get(p, 0))
    for i in range(1, n):  # the poles
        var v = _dist_worst(cw_get(p, i))
        if dlt(v, bv):
            bv = v
            best = i
    return best


@always_inline
def _worst_key(c: CW, analog: Bool) -> D64:
    """The "worst" key of a pole: |1 - |p|| (digital: the closest to the unit circle) or |re p| (analog: the closest
    to the imaginary axis), as scipy.signal.zpk2sos's idx_worst."""
    if analog:
        return dabs(c.re)
    return _dist_worst(c)


def _idx_worst_of(p: DW, n: Int, analog: Bool) -> Int:
    """argmin of the worst key over the poles; TIE -> the lowest index (digital: `_idx_worst`)."""
    if not analog:
        return _idx_worst(p, n)
    var best = 0
    var bv = _worst_key(cw_get(p, 0), True)
    for i in range(1, n):  # the poles
        var v = _worst_key(cw_get(p, i), True)
        if dlt(v, bv):
            bv = v
            best = i
    return best


#: zpk2sos's pairings (scipy.signal.zpk2sos `pairing`; None is 'nearest' for a digital filter, 'minimal' for an analog
#: one, decided by the entry)
comptime ZP_NEAREST = 0
comptime ZP_KEEP_ODD = 1
comptime ZP_MINIMAL = 2

comptime _NEAR_ANY = 0
comptime _NEAR_REAL = 1
comptime _NEAR_COMPLEX = 2


def _nearest(fro: DW, n: Int, to: CW, which: Int) -> Int:
    """The smallest |fro_i - to| among the admissible entries; TIE -> the lowest index; -1 when none."""
    var best = -1
    var bv = D64_ZERO
    for i in range(n):  # the zeros
        var c = cw_get(fro, i)
        var real = cw_is_real(c)
        if which == _NEAR_REAL and not real:
            continue
        if which == _NEAR_COMPLEX and real:
            continue
        var d = cw_abs(cw_sub(c, to))
        if best < 0 or dlt(d, bv):
            best = i
            bv = d
    return best


def _section(sos: DW, si: Int, zz: DW, nzz: Int, pp: DW, npp: Int, a: DW, coef: DW):
    """scipy's _single_zpksos(z, p, 1) into row si: b right-aligned in words 0..2, a in 3..5."""
    poly_into(zz, nzz, a, coef, D64_ONE, False)
    for i in range(nzz + 1):  # the numerator
        sos[unsafe_offset=si * 6 + 3 - (nzz + 1) + i] = coef[unsafe_offset=i]
    poly_into(pp, npp, a, coef, D64_ONE, False)
    for i in range(npp + 1):  # the denominator
        sos[unsafe_offset=si * 6 + 6 - (npp + 1) + i] = coef[unsafe_offset=i]


def zpk2sos_words(z: DW, nz_in: Int, p: DW, np_in: Int, k: D64, sos: DW, r: Int, ws: DW, mut nsec: Int,
                  pairing: Int = ZP_NEAREST, analog: Bool = False) -> Int:
    """scipy.signal.zpk2sos(z, p, k, pairing, analog=analog) into sos (nsec x 6 words); z and p are consumed (each
    `r` complex slots: max(len(z), len(p)) + 2). ws: the scratch of `_cplxreal` (4 r complex words) and of
    `_section`. pairing ZP_NEAREST / ZP_KEEP_ODD pad the shorter list with zeros at the origin (ZP_NEAREST also an odd
    count to even); ZP_MINIMAL pads nothing (len(p) >= len(z), the entry's refusal). The designs call it digital and
    'nearest' (the public zpk2sos: lane w530-t15 added the other pairings and the analog form, scipy's branches)."""
    var nz = nz_in
    var np = np_in
    var w = ws
    var t1 = ws.unsafe_offset(2 * r)
    var t2 = ws.unsafe_offset(4 * r)
    var t3 = ws.unsafe_offset(6 * r)
    var poly = ws.unsafe_offset(8 * r)
    var sz = poly.unsafe_offset(2 * (r + 1))
    var sp = sz.unsafe_offset(4)
    var coef = sp.unsafe_offset(4)
    if nz == 0 and np == 0:
        nsec = 1
        for i in range(6):  # the one section's words
            sos[unsafe_offset=i] = D64_ZERO
        if analog:
            sos[unsafe_offset=2] = k
            sos[unsafe_offset=5] = D64_ONE
        else:
            sos[unsafe_offset=0] = k
            sos[unsafe_offset=3] = D64_ONE
        return DS_OK
    var minimal = pairing == ZP_MINIMAL
    if minimal and np < nz:
        return DS_NO_PAIR
    var origin = CW(D64_ZERO, D64_ZERO)
    if minimal:
        nsec = (np + 1) // 2
    else:
        while np < nz:  # pad the poles with zeros at the origin
            cw_set(p, np, origin)
            np += 1
        while nz < np:  # pad the zeros with zeros at the origin
            cw_set(z, nz, origin)
            nz += 1
        nsec = (np + 1) // 2
        if np % 2 == 1 and pairing == ZP_NEAREST:
            cw_set(p, np, origin)
            np += 1
            cw_set(z, nz, origin)
            nz += 1
    var cz = 0
    var st = _cplxreal(z, nz, w, t1, t2, t3, cz)
    if st != DS_OK:
        return st
    nz = cz
    var cp = 0
    st = _cplxreal(p, np, w, t1, t2, t3, cp)
    if st != DS_OK:
        return st
    np = cp
    for i in range(6 * nsec):  # the table's words
        sos[unsafe_offset=i] = D64_ZERO
    var si = nsec - 1
    while si >= 0:  # the sections, the "worst" poles last (serial by nature: each pairing reads what the last left)
        var worst = _idx_worst_of(p, np, analog)
        var p1 = _pop(p, np, worst)
        if cw_is_real(p1) and _count_real(p, np) == 0:
            # special case (1): the last remaining real pole
            if not minimal:
                var zi = _nearest(z, nz, p1, _NEAR_REAL)
                if zi < 0:
                    return DS_NO_PAIR
                var z1 = _pop(z, nz, zi)
                cw_set(sz, 0, z1)
                cw_set(sz, 1, origin)
                cw_set(sp, 0, p1)
                cw_set(sp, 1, origin)
                _section(sos, si, sz, 2, sp, 2, poly, coef)
            elif nz > 0:
                # 'minimal': one real zero over the one real pole
                var zi = _nearest(z, nz, p1, _NEAR_REAL)
                if zi < 0:
                    return DS_NO_PAIR
                cw_set(sz, 0, _pop(z, nz, zi))
                cw_set(sp, 0, p1)
                _section(sos, si, sz, 1, sp, 1, poly, coef)
            else:
                cw_set(sp, 0, p1)
                _section(sos, si, sz, 0, sp, 1, poly, coef)
        elif np + 1 == nz and not cw_is_real(p1) and _count_real(p, np) == 1 and _count_real(z, nz) == 1:
            # special case (2): one real pole and one real zero left; pair with a complex zero
            var zi = _nearest(z, nz, p1, _NEAR_COMPLEX)
            if zi < 0:
                return DS_NO_PAIR
            var z1 = _pop(z, nz, zi)
            cw_set(sz, 0, z1)
            cw_set(sz, 1, cw_conj(z1))
            cw_set(sp, 0, p1)
            cw_set(sp, 1, cw_conj(p1))
            _section(sos, si, sz, 2, sp, 2, poly, coef)
        else:
            var p2: CW
            if cw_is_real(p1):
                # the worst remaining REAL pole (TIE -> the lowest index among the reals)
                var best = -1
                var bv = D64_ZERO
                for i in range(np):  # the poles
                    var c = cw_get(p, i)
                    if cw_is_real(c):
                        var v = _worst_key(c, analog)
                        if best < 0 or dlt(v, bv):
                            best = i
                            bv = v
                p2 = _pop(p, np, best)
            else:
                p2 = cw_conj(p1)
            cw_set(sp, 0, p1)
            cw_set(sp, 1, p2)
            if nz > 0:
                var zi = _nearest(z, nz, p1, _NEAR_ANY)
                if zi < 0:
                    return DS_NO_PAIR
                var z1 = _pop(z, nz, zi)
                if not cw_is_real(z1):
                    cw_set(sz, 0, z1)
                    cw_set(sz, 1, cw_conj(z1))
                    _section(sos, si, sz, 2, sp, 2, poly, coef)
                elif nz > 0:
                    var zj = _nearest(z, nz, p1, _NEAR_REAL)
                    if zj < 0:
                        return DS_NO_PAIR
                    var z2 = _pop(z, nz, zj)
                    cw_set(sz, 0, z1)
                    cw_set(sz, 1, z2)
                    _section(sos, si, sz, 2, sp, 2, poly, coef)
                else:
                    cw_set(sz, 0, z1)
                    _section(sos, si, sz, 1, sp, 2, poly, coef)
            else:
                _section(sos, si, sz, 0, sp, 2, poly, coef)
        si -= 1
    for i in range(3):  # the gain in the first section
        sos[unsafe_offset=i] = dmul(sos[unsafe_offset=i], k)
    return DS_OK


# ---------------------------------------------------------------- zpk2tf, sos2tf (the public conversions, lane w530-t15)
# zpk2tf: one unit per numerator row and one for the denominator (`zpk2tf_unit`), each numpy.poly of its roots
# (`poly_build`, the designs' own polynomial), real when the roots come in conjugate pairs (numpy.poly's test:
# the sorted imaginary parts equal the sorted imaginary parts of the conjugates, compared exactly), the numerator
# times k. THE WORDS: input x = z (rows x nz complex), p (np complex), k (nk real: 1, or one per row); output
# y = [rows + 1 complex flags (the rows', then the denominator's)], then b (rows x (nz + 1) complex), a (np + 1
# complex); scratch per unit `zpk2tf_ws_words(nz, np)`.
# sos2tf: one unit for b (each section's words 0 .. 2) and one for a (3 .. 5) (`sos2tf_unit`): numpy.polymul of the
# sections in order, each factor first stripped of its leading zeros (scipy's _poly1d; all zeros -> [0]), the product
# formed in place from the top, each word the sum over the factor's taps ascending. Output y = [len(b), len(a)], then
# b and a, each 2 n_sections + 1 words reserved.


@always_inline
def zpk2sos_slots(nz: Int, np: Int) -> Int:
    """r, the complex slots of each root list zpk2sos pads into."""
    return max(nz, np) + 2


@always_inline
def zpk2sos_ws_words(nz: Int, np: Int) -> Int:
    """Scratch words of the public zpk2sos unit: z and p copied (r complex each: `zpk2sos_words` consumes them),
    then `zpk2sos_words`' own."""
    var r = zpk2sos_slots(nz, np)
    return 4 * r + 8 * r + 2 * (r + 1) + 16


def zpk2sos_unit(x: DW, nz: Int, np: Int, pairing: Int, analog: Bool, dst: DW, ws: DW) -> Int:
    """The public zpk2sos (one unit: serial by nature, each pairing reads the roots the last one left): x = z (nz
    complex), p (np complex), k; dst = [n_sections], then n_sections x 6 words (6 r reserved). The status."""
    var r = zpk2sos_slots(nz, np)
    var z = ws
    var p = ws.unsafe_offset(2 * r)
    for i in range(2 * r):  # the copies, zero-filled past the roots
        z[unsafe_offset=i] = x[unsafe_offset=i] if i < 2 * nz else D64_ZERO
        p[unsafe_offset=i] = x[unsafe_offset=2 * nz + i] if i < 2 * np else D64_ZERO
    var nsec = 0
    var st = zpk2sos_words(z, nz, p, np, x[unsafe_offset=2 * nz + 2 * np], dst.unsafe_offset(1), r, ws.unsafe_offset(4 * r), nsec, pairing, analog)
    dst[unsafe_offset=0] = UInt64(nsec)
    return st


@always_inline
def zpk2tf_ws_words(nz: Int, np: Int) -> Int:
    """Scratch words of one zpk2tf unit: the polynomial (m + 1 complex) and the sorted imaginary parts (m)."""
    var m = max(nz, np)
    return 3 * m + 2


@always_inline
def roots_conjugate(v: DW, n: Int, tmp: DW) -> Bool:
    """numpy.poly's test that roots v[0:n] come in conjugate pairs (module note); tmp: n words."""
    for i in range(n):  # the imaginary parts
        tmp[unsafe_offset=i] = v[unsafe_offset=2 * i + 1]
    for i in range(1, n):  # insertion sort, ascending (a filter has a few dozen roots at most)
        var x = tmp[unsafe_offset=i]
        var j = i - 1
        while j >= 0 and dgt(tmp[unsafe_offset=j], x):  # the insertion walk
            tmp[unsafe_offset=j + 1] = tmp[unsafe_offset=j]
            j -= 1
        tmp[unsafe_offset=j + 1] = x
    for i in range(n):  # sort(im) == sort(-im), i.e. reversed and negated
        if not deq(tmp[unsafe_offset=i], dneg(tmp[unsafe_offset=n - 1 - i])):
            return False
    return True


@always_inline
def zpk2tf_unit(u: Int, x: DW, rows: Int, nz: Int, np: Int, nk: Int, dst: DW, ws: DW):
    """Unit u < rows: numerator row u (k_u numpy.poly(z_u)); unit rows: the denominator numpy.poly(p). Its complex
    flag and its coefficients into dst (module note); a real result has +0 imaginary words."""
    var w = ws.unsafe_offset(u * zpk2tf_ws_words(nz, np))
    var m = max(nz, np)
    var tmp = w.unsafe_offset(2 * (m + 1))
    var den = u == rows
    var n = np if den else nz
    # the offset is chosen (a scalar), then one pointer is made: no conditional expression between two pointers (lane
    # nf-integrate-1, the Metal pointer-select defect)
    var roots = x.unsafe_offset(2 * rows * nz if den else 2 * u * nz)
    poly_build(roots, n, w)
    var cplx = not roots_conjugate(roots, n, tmp)
    dst[unsafe_offset=u] = UInt64(1 if cplx else 0)
    var at = (rows + 1) + (2 * rows * (nz + 1) if den else 2 * u * (nz + 1))
    var k = D64_ONE
    if not den:
        k = x[unsafe_offset=2 * rows * nz + 2 * np + (u if nk > 1 else 0)]
    for i in range(n + 1):  # the coefficients
        var re = w[unsafe_offset=2 * i]
        var im = w[unsafe_offset=2 * i + 1]
        if den:
            dst[unsafe_offset=at + 2 * i] = re
            dst[unsafe_offset=at + 2 * i + 1] = im if cplx else D64_ZERO
        elif cplx:
            dst[unsafe_offset=at + 2 * i] = dmul(re, k)
            dst[unsafe_offset=at + 2 * i + 1] = dmul(im, k)
        else:
            dst[unsafe_offset=at + 2 * i] = dmul(k, re)
            dst[unsafe_offset=at + 2 * i + 1] = D64_ZERO


@always_inline
def sos2tf_unit(which: Int, sos: DW, nsec: Int, dst: DW):
    """Unit 0: b, unit 1: a (module note) into dst[2 + which (2 nsec + 1) ..], its length into dst[which]."""
    var acc = dst.unsafe_offset(2).unsafe_offset(which * (2 * nsec + 1))
    acc[unsafe_offset=0] = D64_ONE
    var length = 1
    for s in range(nsec):  # driver-loop: over the sections, in order
        # the accumulated factor stripped of its leading zeros (scipy's _poly1d of a1)
        var lead = 0
        while lead < length - 1 and deq(acc[unsafe_offset=lead], D64_ZERO):  # the leading zeros
            lead += 1
        if lead > 0:
            for i in range(length - lead):  # the shift down
                acc[unsafe_offset=i] = acc[unsafe_offset=i + lead]
            length -= lead
        # the section's factor, stripped the same way (all zeros: [0])
        var c0 = sos[unsafe_offset=6 * s + 3 * which]
        var c1 = sos[unsafe_offset=6 * s + 3 * which + 1]
        var c2 = sos[unsafe_offset=6 * s + 3 * which + 2]
        var lc = 3
        if deq(c0, D64_ZERO):
            c0 = c1
            c1 = c2
            lc = 2
            if deq(c0, D64_ZERO):
                c0 = c1
                lc = 1
        var new_len = length + lc - 1
        var i = new_len - 1
        while i >= 0:  # the product's words, from the top (in place: each reads only words at or below it)
            var v = D64_ZERO
            for mm in range(lc):  # the factor's taps, ascending
                var j = i - mm
                if j >= 0 and j < length:
                    var c = c0 if mm == 0 else (c1 if mm == 1 else c2)
                    v = dadd(v, dmul(acc[unsafe_offset=j], c))
            acc[unsafe_offset=i] = v
            i -= 1
        length = new_len
    dst[unsafe_offset=which] = UInt64(length)


# Lane w752 (2026-12-23): the three steps of `iir_unit` (the analog prototype, the change of band, the bilinear transform)
# are functions of their own, the same operations in the same order, so that the public prototypes, lp2*_zpk and
# bilinear_zpk and the elliptic and Bessel designs (signal/analog_design.mojo) run them too.


@always_inline
def iir_prototype(ftype: Int, n: Int, rp: D64, rs: D64, z: DW, p: DW, mut nz: Int, mut np: Int, mut k: D64):
    """The analog lowpass prototype of order n >= 1 (scipy's buttap, cheb1ap, cheb2ap) into z and p."""
    if ftype == FT_BUTTER:
        var m = -n + 1
        while m < n:  # the poles
            var cs = _angle_m(m, n)
            cw_set(p, np, CW(dneg(cs.re), dneg(cs.im)))
            np += 1
            m += 2
    elif ftype == FT_CHEBY1:
        # (10^(rp / 10) - 1 by expm1, as analog_design.mojo's pow10m1: a ripple of 1e-3 dB lost four digits; lane w831)
        var eps = dsqrt(sd_expm1(dmul(_W_LN10, dmul(_W_TENTH, rp))))
        var mu = dmul(ddiv(D64_ONE, dfrom_int(n)), dasinh(ddiv(D64_ONE, eps)))
        var sh = dsinh(mu)
        var ch = dcosh(mu)
        var m = -n + 1
        while m < n:  # the poles
            var cs = _angle_m(m, n)
            cw_set(p, np, CW(dneg(dmul(sh, cs.re)), dneg(dmul(ch, cs.im))))
            np += 1
            m += 2
        k = _prod_neg(p, np).re
        if n % 2 == 0:
            k = ddiv(k, dsqrt(dadd(D64_ONE, dmul(eps, eps))))
    else:
        var de = ddiv(D64_ONE, dsqrt(sd_expm1(dmul(_W_LN10, dmul(_W_TENTH, rs)))))
        var mu = ddiv(dasinh(ddiv(D64_ONE, de)), dfrom_int(n))
        var m = -n + 1
        while m < n:  # the zeros
            if m != 0:
                var s = _angle_m(m, n).im
                cw_set(z, nz, CW(D64_ZERO, ddiv(D64_ONE, s)))
                nz += 1
            m += 2
        var sh = dsinh(mu)
        var ch = dcosh(mu)
        m = -n + 1
        while m < n:  # the poles
            var cs = _angle_m(m, n)
            var w = CW(dmul(sh, dneg(cs.re)), dmul(ch, dneg(cs.im)))
            cw_set(p, np, cw_div(CW(D64_ONE, D64_ZERO), w))
            np += 1
            m += 2
        k = cw_div(_prod_neg(p, np), _prod_neg(z, nz)).re


@always_inline
def iir_change_band(btype: Int, wo: D64, bw: D64, z: DW, p: DW, t1: DW, t2: DW, mut nz: Int, mut np: Int, mut k: D64):
    """A lowpass prototype of cutoff 1 (np >= nz) to `btype`: the cutoff wo, or the centre wo and width bw of a band
    (scipy's lp2lp_zpk, lp2hp_zpk, lp2bp_zpk, lp2bs_zpk). z and p hold the answer's 2 np roots; t1, t2: np complex."""
    var degree = np - nz
    if btype == BT_LOWPASS:
        for i in range(nz):  # the zeros
            cw_set(z, i, cw_scale(cw_get(z, i), wo))
        for i in range(np):  # the poles
            cw_set(p, i, cw_scale(cw_get(p, i), wo))
        k = dmul(k, _pow_int(wo, degree))
    elif btype == BT_HIGHPASS:
        var gain = cw_div(_prod_neg(z, nz), _prod_neg(p, np)).re
        var wc = CW(wo, D64_ZERO)
        for i in range(nz):  # the zeros
            cw_set(z, i, cw_div(wc, cw_get(z, i)))
        for i in range(np):  # the poles
            cw_set(p, i, cw_div(wc, cw_get(p, i)))
        for _ in range(degree):  # the added zeros at the origin
            cw_set(z, nz, CW(D64_ZERO, D64_ZERO))
            nz += 1
        k = dmul(k, gain)
    elif btype == BT_BANDPASS:
        for i in range(nz):  # the zeros, scaled
            cw_set(t1, i, cw_scale(cw_scale(cw_get(z, i), bw), D64_HALF))
        _band_roots(t1, nz, wo, z, t2)
        nz = 2 * nz
        for i in range(np):  # the poles, scaled
            cw_set(t1, i, cw_scale(cw_scale(cw_get(p, i), bw), D64_HALF))
        _band_roots(t1, np, wo, p, t2)
        np = 2 * np
        for _ in range(degree):  # the added zeros at the origin
            cw_set(z, nz, CW(D64_ZERO, D64_ZERO))
            nz += 1
        k = dmul(k, _pow_int(bw, degree))
    else:
        var gain = cw_div(_prod_neg(z, nz), _prod_neg(p, np)).re
        var half = CW(dmul(bw, D64_HALF), D64_ZERO)
        for i in range(nz):  # the zeros, inverted
            cw_set(t1, i, cw_div(half, cw_get(z, i)))
        _band_roots(t1, nz, wo, z, t2)
        nz = 2 * nz
        for i in range(np):  # the poles, inverted
            cw_set(t1, i, cw_div(half, cw_get(p, i)))
        _band_roots(t1, np, wo, p, t2)
        np = 2 * np
        for _ in range(degree):  # the added zeros at +i wo
            cw_set(z, nz, CW(D64_ZERO, wo))
            nz += 1
        for _ in range(degree):  # the added zeros at -i wo
            cw_set(z, nz, CW(D64_ZERO, dneg(wo)))
            nz += 1
        k = dmul(k, gain)


@always_inline
def iir_to_digital(fs: D64, z: DW, p: DW, mut nz: Int, np: Int, mut k: D64):
    """The bilinear transform at the sampling frequency fs (scipy's bilinear_zpk); np >= nz."""
    var deg = np - nz
    var fs2 = CW(dmul(D64_TWO, fs), D64_ZERO)
    var num = CW(D64_ONE, D64_ZERO)
    var den = CW(D64_ONE, D64_ZERO)
    for i in range(nz):  # the zeros
        var zi = cw_get(z, i)
        num = cw_mul(num, cw_sub(fs2, zi))
        cw_set(z, i, cw_div(cw_add(fs2, zi), cw_sub(fs2, zi)))
    for i in range(np):  # the poles
        var pi = cw_get(p, i)
        den = cw_mul(den, cw_sub(fs2, pi))
        cw_set(p, i, cw_div(cw_add(fs2, pi), cw_sub(fs2, pi)))
    for _ in range(deg):  # the added zeros at -1
        cw_set(z, nz, CW(_W_NEG_ONE, D64_ZERO))
        nz += 1
    k = dmul(k, cw_div(num, den).re)


def iir_unit(order: Int, wn0: D64, wn1: D64, nwn: Int, rp: D64, rs: D64, btype: Int, analog: Bool, ftype: Int,
             form: Int, dst: DW, ws: DW):
    """scipy.signal.iirfilter (butter / cheby1 / cheby2) of an admitted request (the door checked the order, the
    critical frequencies, already divided by fs / 2, and the ripples): the zeros, poles and gain, then the `form`
    into dst (`iir_out_words`; dst[0] the status). ws: `iir_ws_words(order)` words. One unit per design."""
    var r = iir_roots(order)
    # Every word of the output is defined, on every column (lane w70-signal, 2026-12-14). A form writes fewer words
    # than `iir_out_words` reserves (sos: 2 + 6 nsec of 2 + 6 r; ba: 3 + 2 (n + 1); zpk: 4 + 2 (nz + np); an error
    # status leaves its form unwritten), and the rest used to be whatever the destination held: the caller's fill
    # on the host column, an uninitialized device buffer on a GPU column, so the columns' words differed past the
    # form (nvc1-0001 signal_check, design kind 3). One pass of at most 4 + 4 r words, once per design; no loop
    # over designs reaches it.
    for i in range(iir_out_words(order, form)):  # the output words, once per design
        dst[unsafe_offset=i] = D64_ZERO
    var z = ws
    var p = ws.unsafe_offset(2 * r)
    var scratch = ws.unsafe_offset(4 * r)
    var t1 = scratch
    var t2 = scratch.unsafe_offset(2 * r)
    var nz = 0
    var np = 0
    var k = D64_ONE
    iir_prototype(ftype, order, rp, rs, z, p, nz, np, k)
    # the frequency transform (on the prewarped frequencies of a digital design)
    var w0 = wn0
    var w1 = wn1
    if not analog:
        w0 = dmul(_W_FOUR, dtanpi(dmul(wn0, D64_HALF)))
        if nwn > 1:
            w1 = dmul(_W_FOUR, dtanpi(dmul(wn1, D64_HALF)))
    if btype == BT_BANDPASS or btype == BT_BANDSTOP:
        iir_change_band(btype, dsqrt(dmul(w0, w1)), dsub(w1, w0), z, p, t1, t2, nz, np, k)
    else:
        iir_change_band(btype, w0, D64_ZERO, z, p, t1, t2, nz, np, k)
    # the bilinear transform (fs = 2)
    if not analog:
        iir_to_digital(D64_TWO, z, p, nz, np, k)
    dst[unsafe_offset=0] = UInt64(DS_OK)
    if form == IIR_ZPK:
        dst[unsafe_offset=1] = UInt64(nz)
        dst[unsafe_offset=2] = UInt64(np)
        dst[unsafe_offset=3] = k
        for i in range(2 * nz):  # the zeros' words
            dst[unsafe_offset=4 + i] = z[unsafe_offset=i]
        for i in range(2 * np):  # the poles' words
            dst[unsafe_offset=4 + 2 * nz + i] = p[unsafe_offset=i]
        return
    if form == IIR_BA:
        dst[unsafe_offset=1] = UInt64(nz + 1)
        dst[unsafe_offset=2] = UInt64(np + 1)
        poly_into(z, nz, scratch, dst.unsafe_offset(3), k, True)
        poly_into(p, np, scratch, dst.unsafe_offset(3).unsafe_offset(nz).unsafe_offset(1), D64_ONE, False)
        return
    var nsec = 0
    var st = zpk2sos_words(z, nz, p, np, k, dst.unsafe_offset(2), r, scratch, nsec)
    dst[unsafe_offset=0] = UInt64(st)
    dst[unsafe_offset=1] = UInt64(nsec)


# ---------------------------------------------------------------- lfilter_zi, sosfilt_zi


@always_inline
def dnorm(v: D64, a0: D64) -> D64:
    """scipy's division by a[0] when it is not 1 (signal/design.mojo `normalize_ba`)."""
    return ddiv(v, a0) if not deq(a0, D64_ONE) else v


@always_inline
def lzi_start(a: DW, la: Int) -> Int:
    """The first nonzero `a` coefficient (the last one if all are zero): scipy strips a's leading zeros."""
    var start = 0
    while start < la - 1 and deq(a[unsafe_offset=start], D64_ZERO):  # a's leading zeros
        start += 1
    return start


def lzi_unit(b: DW, lb: Int, a: DW, la: Int, dst: DW) -> Int:
    """scipy.signal.lfilter_zi by the closed form (signal/design.mojo module note): b, a normalized by the first
    nonzero a and padded to n = max(len(a), len(b)); dst receives L = n - 1 words. Returns DS_OK, DS_NO_A or
    DS_POLE_AT_ONE. One unit (serial by nature: each state reads the last)."""
    var start = lzi_start(a, la)
    if la == 0 or deq(a[unsafe_offset=start], D64_ZERO):
        return DS_NO_A
    var a0 = a[unsafe_offset=start]
    var na = la - start
    var n = max(na, lb)
    var big_l = n - 1
    if big_l == 0:
        return DS_OK
    var b0 = dnorm(b[unsafe_offset=0], a0) if lb > 0 else D64_ZERO
    var sb = D64_ZERO
    for i in range(big_l):  # the states; sum(B) ascending
        var bi = dnorm(b[unsafe_offset=i + 1], a0) if i + 1 < lb else D64_ZERO
        var ai = dnorm(a[unsafe_offset=start + i + 1], a0) if i + 1 < na else D64_ZERO
        sb = dadd(sb, dsub(bi, dmul(ai, b0)))
    var sa = D64_ZERO
    for i in range(n):  # sum(a) ascending
        sa = dadd(sa, dnorm(a[unsafe_offset=start + i], a0) if i < na else D64_ZERO)
    if deq(sa, D64_ZERO):
        return DS_POLE_AT_ONE
    var z0 = ddiv(sb, sa)
    dst[unsafe_offset=0] = z0
    var cur = z0
    for i in range(big_l - 1):  # the states (serial by nature)
        var bi = dnorm(b[unsafe_offset=i + 1], a0) if i + 1 < lb else D64_ZERO
        var ai = dnorm(a[unsafe_offset=start + i + 1], a0) if i + 1 < na else D64_ZERO
        cur = dsub(dadd(dmul(ai, z0), cur), dsub(bi, dmul(ai, b0)))
        dst[unsafe_offset=i + 1] = cur
    return DS_OK


@always_inline
def szi_section_unit(s: Int, sos: DW, dst: DW, ratio: DW, status: DW):
    """Section s of sosfilt_zi: its lfilter_zi (two words, unscaled) and sum(b) / sum(a) of its raw words."""
    var b = sos.unsafe_offset(6 * s)
    var a = sos.unsafe_offset(6 * s).unsafe_offset(3)
    dst[unsafe_offset=2 * s] = D64_ZERO
    dst[unsafe_offset=2 * s + 1] = D64_ZERO
    status[unsafe_offset=s] = UInt64(lzi_unit(b, 3, a, 3, dst.unsafe_offset(2 * s)))
    ratio[unsafe_offset=s] = ddiv(dadd(dadd(b[unsafe_offset=0], b[unsafe_offset=1]), b[unsafe_offset=2]), dadd(dadd(a[unsafe_offset=0], a[unsafe_offset=1]), a[unsafe_offset=2]))


def szi_scales(nsec: Int, ratio: DW, status: DW, scale: DW) -> Int:
    """Each section's scale prod_{r < s} ratio_r (one unit: a pass over the sections) and the first section's
    failing status."""
    var acc = D64_ONE
    for s in range(nsec):  # the sections
        if status[unsafe_offset=s] != UInt64(DS_OK):
            return Int(status[unsafe_offset=s])
        scale[unsafe_offset=s] = acc
        acc = dmul(acc, ratio[unsafe_offset=s])
    return DS_OK


@always_inline
def szi_scale_unit(s: Int, scale: DW, dst: DW):
    dst[unsafe_offset=2 * s] = dmul(scale[unsafe_offset=s], dst[unsafe_offset=2 * s])
    dst[unsafe_offset=2 * s + 1] = dmul(scale[unsafe_offset=s], dst[unsafe_offset=2 * s + 1])


#: Lomb-Scargle's false-alarm probability: its methods, and the normalizations of a power (astropy's names); here because
#: the admission (signal/spectral_admit.mojo) and the bodies (signal/lombscargle.mojo, signal/ls_bootstrap.mojo) both read them
comptime LS_FAP_BALUEV = 0
comptime LS_FAP_DAVIES = 1
comptime LS_FAP_NAIVE = 2
comptime LS_FAP_SINGLE = 3
comptime LS_FAP_BOOTSTRAP = 4
comptime LS_NORM_FAP_STANDARD = 0
comptime LS_NORM_FAP_MODEL = 1
comptime LS_NORM_FAP_LOG = 2
comptime LS_NORM_FAP_PSD = 3
