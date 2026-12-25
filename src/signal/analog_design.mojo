# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""IIR designs on the host (lane w752, 2026-12-23): scipy.signal 1.18.1's analog prototypes (buttap, cheb1ap, cheb2ap,
ellipap, besselap), the changes of band and the bilinear transform of zeros, poles and gain (lp2lp_zpk, lp2hp_zpk,
lp2bp_zpk, lp2bs_zpk, bilinear_zpk) and of coefficients (lp2lp, lp2hp, lp2bp, lp2bs, bilinear), iirfilter, and the order
selections (buttord, cheb1ord, cheb2ord, ellipord).

A design is a few dozen float64 operations on a filter's own numbers, never on a signal: it runs on the host whatever
device is given (no array of data is involved), every product pinned (signal/sig_math.mojo), so every machine makes the same words. The steps the
butter / cheby designs already have are signal/design_words.mojo's (`iir_prototype`, `iir_change_band`,
`iir_to_digital`), called here.

THE ELLIPTIC PROTOTYPE is SciPy's (Orfanidis, "Lecture notes on elliptic filter design"): the degree equation by nomes,
the zeros and poles by Jacobi's functions, the inverse sc by the Landen transformation, which at an imaginary argument is
real arithmetic. K(m) is pi / 2 over the arithmetic-geometric mean, sn, cn and dn the descending Landen transformation.
THE BESSEL POLES are the zeros of the reverse Bessel polynomial, evaluated by its own three-term recurrence on the side where
that is stable (`_bessel_newton`; SciPy goes through exp(z) K_{n+1/2}(z), the same function), by the Aberth-Ehrlich iteration from the fits of Campos and Calderon.
THE EDGES OF A BANDSTOP DESIGN'S PASSBAND minimize the order over an interval, by golden sections to float64's
resolution: the order is a piecewise smooth function with one minimum there. (SciPy stops its minimizer at 1e-5, so the
frequencies agree with SciPy's to about that; the product's other minimizer, optimize/scalar_body.mojo, is float32 and
another family's.)

No state."""
from std.math import ceil, floor
from core.atan_d64 import datan_pos
from core.d64_math import dcosh, dpow10, dtanpi
from core.d64_words import D64, dv, dw
from core.special_d64 import sd_expm1
from core.special_elem_d64 import sx_sincos
from core.special_ellip_d64 import sx_ellipkm1, sx_jacobi
from core.tails64 import log1p64
from signal.design import FT_BUTTER, FT_CHEBY1, FT_CHEBY2, Zpk, _root_words, words_dw
from signal.design_words import (
    BT_BANDPASS, BT_BANDSTOP, BT_HIGHPASS, BT_LOWPASS, iir_change_band, iir_prototype, iir_to_digital,
)
from signal.poly_math import c64_scale
from signal.sig_math import (
    C64, PI64, c64_abs, c64_add, c64_conj, c64_div, c64_mul, c64_neg, c64_sub, exp64, log64, m64, pow64,
    sqrt64,
)

#: the filter types beside signal/design_words.mojo's
comptime FT_ELLIP = 3
comptime FT_BESSEL_PHASE = 4
comptime FT_BESSEL_DELAY = 5
comptime FT_BESSEL_MAG = 6

comptime _LN10 = Float64(2.302585092994046)


# ---------------------------------------------------------------- elementary functions


def tan_half(w: Float64) -> Float64:
    """tan(pi w / 2)."""
    return dv(dtanpi(dw(w * 0.5)))


def atan64(x: Float64) -> Float64:
    var a = dv(datan_pos(dw(abs(x))))
    return -a if x < 0.0 else a


def pow10m1(x: Float64) -> Float64:
    """10^x - 1, right for a small x."""
    return dv(sd_expm1(dw(m64(_LN10, x))))


def acosh64(x: Float64) -> Float64:
    """log(x + sqrt(x^2 - 1)), x >= 1, by log1p of what is above 1 (lane w831: an x next to 1 lost half its digits)."""
    var past = x - 1.0
    return log1p64(past + sqrt64(m64(past, x + 1.0)))


def asinh64(x: Float64) -> Float64:
    """x >= 0; by log1p's argument below 1, where the plain form loses digits."""
    var root = sqrt64(m64(x, x) + 1.0)
    if x < 1.0:
        var u = x + m64(x, x) / (1.0 + root)
        # log(1 + u) with the rounding of 1 + u put back
        var one = 1.0 + u
        if one == 1.0:
            return u
        return m64(log64(one), u / (one - 1.0))
    return log64(x + root)


def _ellipk(complement: Float64) -> Float64:
    """K(m) for 1 - m = `complement`: special.ellipkm1's body."""
    return dv(sx_ellipkm1(dw(complement)))


struct Jacobi(ImplicitlyCopyable, Movable):
    """sn, cn and dn of u with 1 - m = `complement`: special.ellipj's body."""
    var sn: Float64
    var cn: Float64
    var dn: Float64

    def __init__(out self, u: Float64, complement: Float64):
        var words = sx_jacobi(dw(u), dw(complement))
        self.sn = dv(words[0])
        self.cn = dv(words[1])
        self.dn = dv(words[2])


def _inverse_sc(w: Float64, m: Float64) raises -> Float64:
    """z with sc(z, 1 - m) = w (SciPy's _arc_jac_sc1): the Landen steps of sn^-1 at i w, whose values stay imaginary."""
    var k = sqrt64(m)
    var scale = Float64(1.0)
    var t = w
    var steps = 0
    while k != 0.0:  # small-loop(at most 10 steps)
        var kp = sqrt64(m64(1.0 - k, 1.0 + k))
        var part = k / (1.0 + kp)
        var next = m64(part, part)  # (1 - kp) / (1 + kp), kp^2 = 1 - k^2
        var kt = m64(k, t)
        t = 2.0 * t / m64(1.0 + next, 1.0 + sqrt64(1.0 + m64(kt, kt)))
        scale = m64(scale, 1.0 + next)
        k = next
        steps += 1
        if steps > 10:
            raise Error("ValueError: Landen transformation not converging")
    return m64(scale, asinh64(t))


# ---------------------------------------------------------------- the prototypes


def _order(n: Int) raises:
    if n < 0:
        raise Error("ValueError: Filter order must be a nonnegative integer")


def _product_neg(roots: List[C64]) -> C64:
    var acc = C64(Float64(1), Float64(0))
    for i in range(len(roots)):  # small-loop(the roots)
        acc = c64_mul(acc, c64_neg(roots[i]))
    return acc


struct _Tables(Movable):
    """z and p of a design as the word tables of signal/design_words.mojo, with the room a band's change needs."""
    var z: List[UInt64]
    var p: List[UInt64]

    def __init__(out self, f: Zpk, slots: Int):
        self.z = _root_words(f.z, slots)
        self.p = _root_words(f.p, slots)

    def design(self, nz: Int, np: Int, k: D64) -> Zpk:
        """The design the units left: nz zeros, np poles."""
        var f = Zpk()
        f.k = dv(k)
        for i in range(nz):  # small-loop(the zeros)
            f.z.append(C64(dv(self.z[2 * i]), dv(self.z[2 * i + 1])))
        for i in range(np):  # small-loop(the poles)
            f.p.append(C64(dv(self.p[2 * i]), dv(self.p[2 * i + 1])))
        return f^


def _shared_prototype(ftype: Int, n: Int, rp: Float64, rs: Float64) -> Zpk:
    """buttap, cheb1ap, cheb2ap of order n >= 1 (signal/design_words.mojo)."""
    var t = _Tables(Zpk(), n + 1)
    var k = dw(1.0)
    # the counts are locals: the units write them while the tables' pointers are out
    var nz = 0
    var np = 0
    iir_prototype(ftype, n, dw(rp), dw(rs), words_dw(t.z), words_dw(t.p), nz, np, k)
    return t.design(nz, np, k)


def ellipap(n: Int, rp: Float64, rs: Float64) raises -> Zpk:
    """scipy.signal.ellipap, n >= 1."""
    var f = Zpk()
    if n == 1:
        var p = -sqrt64(1.0 / pow10m1(0.1 * rp))
        f.p.append(C64(p, Float64(0)))
        f.k = -p
        return f^
    var eps_sq = pow10m1(0.1 * rp)
    var eps = sqrt64(eps_sq)
    var ck1_sq = eps_sq / pow10m1(0.1 * rs)
    if not (ck1_sq > 0.0 and ck1_sq < 1.0):
        raise Error("ValueError: Cannot design a filter with given rp and rs specifications.")
    var k1 = _ellipk(1.0 - ck1_sq)
    var k1p = _ellipk(ck1_sq)
    # the degree equation: n K(m) / K'(m) = K(m1) / K'(m1), by nomes
    # the nome of m, or, above e^-pi, that of 1 - m, whose logarithm is pi^2 over the other's: at a high order m is next to 1,
    # and its own series (SciPy's too, with these eight terms) has neither converged nor kept 1 - m (lane w831)
    var log_q = -PI64 * k1p / (k1 * Float64(n))
    var direct = log_q <= -PI64
    var q = exp64(log_q if direct else PI64 * PI64 / log_q)
    var num = Float64(0.0)
    var den = Float64(0.0)
    for i in range(8):  # small-loop(the theta series: q < 0.05 to the square of the term)
        num += pow64(q, Float64(i * (i + 1)))
        den += pow64(q, Float64((i + 1) * (i + 1)))
    var ratio = num / (1.0 + 2.0 * den)
    var ratio2 = m64(ratio, ratio)
    var made = m64(16.0 * q, m64(ratio2, ratio2))
    var m = made if direct else 1.0 - made
    var rest = 1.0 - made if direct else made  # 1 - m
    var capk = _ellipk(rest)
    var r = _inverse_sc(1.0 / eps, ck1_sq)
    var v0 = m64(capk, r) / m64(Float64(n), k1)
    var v = Jacobi(v0, m)
    var root_m = sqrt64(m)
    var points = List[Jacobi]()
    for j in range(1 - n % 2, n, 2):  # small-loop(half the order)
        points.append(Jacobi(m64(Float64(j), capk) / Float64(n), rest))
    for i in range(len(points)):  # small-loop(half the order)
        if abs(points[i].sn) > 2e-16:
            f.z.append(C64(Float64(0), 1.0 / m64(root_m, points[i].sn)))
    var half = len(f.z)
    for i in range(half):  # small-loop(the conjugates)
        f.z.append(c64_conj(f.z[i]))
    for i in range(len(points)):  # small-loop(half the order)
        var s = points[i]
        # 1 - (dn sn')^2 = cn'^2 + m (sn sn')^2
        var both = m64(s.sn, v.sn)
        var below = m64(v.cn, v.cn) + m64(m, m64(both, both))
        var re = -m64(m64(s.cn, s.dn), m64(v.sn, v.cn)) / below
        var im = -m64(s.sn, v.dn) / below
        f.p.append(C64(re, im if n % 2 == 0 or i > 0 else Float64(0)))
    half = len(f.p)
    for i in range(n % 2, half):  # small-loop(the conjugates; an odd order's first pole is real)
        f.p.append(c64_conj(f.p[i]))
    f.k = c64_div(_product_neg(f.p), _product_neg(f.z)).re
    if n % 2 == 0:
        f.k = f.k / sqrt64(1.0 + eps_sq)
    return f^


def _fit(n: Float64, coefs: List[Float64]) -> Float64:
    """A polynomial, lowest power first (numpy.polynomial.polyval)."""
    var v = Float64(0.0)
    for i in range(len(coefs) - 1, -1, -1):  # small-loop(the fit's coefficients)
        v = m64(v, n) + coefs[i]
    return v


def _bessel_newton(n: Int, z: C64) -> C64:
    """theta_n / theta_n' at z, Re z < 0, theta_n the reverse Bessel polynomial (theta_j = (2 j - 1) theta_{j-1} + z^2 theta_{j-2}).

    The recurrence at z itself loses e^(2 |Re z|) of its rounding, theta_n(-z)'s size over theta_n(z)'s: at order 25, whose first pole is
    near -17, every digit (lane w869: the gain of the order 25 was 4 % off). So it is run at q = -z, where theta_n(q) is the solution
    that grows, and theta_n(-q) = e^(-2 q) theta_n(q) (1 + t), t = (-1)^n pi I(q) / K(q) of order n + 1/2: with g_j = theta_j(q) / q^j,
    r = I_{n+3/2} / I_{n+1/2} by its continued fraction and the Wronskian, t = (-1)^n 2 e^(2 q) / (g_n (g_{n+1} + r g_n)). At a zero
    t is -1 and 1 + t has t's own error. The slopes: (log t)' = (g_{n+1} + r g_n) / g_n, (log(e^(-2 q) theta_n(q)))' =
    (2 n + 1) / q - 1 - g_{n+1} / g_n."""
    var one = C64(Float64(1), Float64(0))
    var q = c64_neg(z)
    var over = c64_div(one, q)
    var low = one
    var high = c64_add(one, over)
    for j in range(2, n + 2):  # small-loop(the order)
        var next = c64_add(c64_scale(c64_mul(over, high), Float64(2 * j - 1)), low)
        low = high
        high = next
    var r = C64(Float64(0), Float64(0))
    for j in range(n + 80, n, -1):  # small-loop(the fraction's terms: |q| is below the order, so eighty are past enough)
        r = c64_div(one, c64_add(c64_scale(over, Float64(2 * j + 1)), r))
    var joined = c64_add(high, c64_mul(r, low))
    var turn = sx_sincos(dw(q.im))
    var grow = exp64(q.re)
    var e = C64(m64(grow, dv(turn[1])), m64(grow, dv(turn[0])))
    var t = c64_scale(c64_mul(c64_div(e, low), c64_div(e, joined)), 2.0 if n % 2 == 0 else -2.0)
    var level = c64_add(one, t)
    var slope = c64_sub(c64_sub(c64_scale(over, Float64(2 * n + 1)), one), c64_div(high, low))
    slope = c64_add(c64_mul(level, slope), c64_mul(t, c64_div(joined, low)))
    return c64_neg(c64_div(level, slope))


def _bessel_poles(n: Int) raises -> List[C64]:
    """The zeros of the reverse Bessel polynomial theta_n (`_bessel_newton`), in the order of SciPy's (by ascending k of the starting
    fits), exactly conjugate."""
    var x = List[C64]()
    var one = C64(Float64(1), Float64(0))
    if n == 1:
        x.append(C64(Float64(-1), Float64(0)))
        return x^
    var nf = Float64(n)
    var s = _fit(nf, [0.0, 0.0, 2.0, 0.0, -3.0, 1.0])
    var b3 = _fit(nf, [16.0, -8.0]) / s
    var b2 = _fit(nf, [-24.0, -12.0, 12.0]) / s
    var b1 = _fit(nf, [8.0, 24.0, -12.0, -2.0]) / s
    var b0 = _fit(nf, [0.0, -6.0, 0.0, 5.0, -1.0]) / s
    var r = _fit(nf, [0.0, 0.0, 2.0, 1.0])
    var a1 = _fit(nf, [-6.0, -6.0]) / r
    var a2 = 6.0 / r
    for i in range(1, n + 1):  # small-loop(the order)
        var k = Float64(i)
        var fit = C64(_fit(k, [0.0, a1, a2]), _fit(k, [b0, b1, b2, b3]))
        x.append(c64_div(one, fit))
    for _ in range(100):  # small-loop(a few dozen corrections)
        var worst = Float64(0.0)
        for k in range(n):  # small-loop(the order)
            var z = x[k]
            var newton = _bessel_newton(n, z)
            var push = C64(Float64(0), Float64(0))
            for j in range(n):  # small-loop(the other zeros)
                if j != k:
                    push = c64_add(push, c64_div(one, c64_sub(z, x[j])))
            var move = c64_div(newton, c64_sub(one, c64_mul(newton, push)))
            x[k] = c64_sub(z, move)
            worst = max(worst, c64_abs(move) / c64_abs(z))
        if worst != worst:
            raise Error("RuntimeError: Root-finding calculation failed")
        if worst <= 1e-9:  # the next correction would be its square, or less
            break
    var poles = List[C64]()
    for k in range(n):  # small-loop(the order)
        var other = c64_conj(x[n - 1 - k])
        poles.append(C64(0.5 * (x[k].re + other.re), 0.5 * (x[k].im + other.im)))
    return poles^


def besselap(n: Int, ftype: Int) raises -> Zpk:
    """scipy.signal.besselap, n >= 1, norm by `ftype` (FT_BESSEL_*)."""
    var f = Zpk()
    f.p = _bessel_poles(n)
    # a = (2 n)! / (2^n n!), the last coefficient, by its logarithm where only a root of it is asked
    var a_last = Float64(1.0)
    var log_a = Float64(0.0)
    for j in range(1, n + 1):  # small-loop(the order)
        a_last = m64(a_last, Float64(2 * j - 1))
        log_a += log64(Float64(2 * j - 1))
    if ftype == FT_BESSEL_PHASE:
        var by = exp64(-log_a / Float64(n))
        for i in range(n):  # small-loop(the poles)
            f.p[i] = c64_scale(f.p[i], by)
        f.k = 1.0
        return f^
    if not (a_last - a_last == 0.0):
        raise Error("OverflowError: mojolearn.signal.besselap: the gain of order " + String(n) + " is past float64; use "
            + "norm='phase'")
    f.k = a_last
    if ftype == FT_BESSEL_MAG:
        # the frequency at which |H| = 1 / sqrt 2: log |H| falls with w^2, by Newton's method on it
        var w = Float64(1.5)
        for _ in range(100):  # small-loop(a few corrections)
            var value = log_a + 0.34657359027997264
            var slope = Float64(0.0)
            for i in range(n):  # small-loop(the poles)
                var up = w - f.p[i].im
                var size = m64(f.p[i].re, f.p[i].re) + m64(up, up)
                value -= 0.5 * log64(size)
                slope -= up / size
            var next = w - value / slope
            var done = abs(next - w) <= m64(4.440892098500626e-16, next)
            w = next
            if done:
                break
        for i in range(n):  # small-loop(the poles)
            f.p[i] = C64(f.p[i].re / w, f.p[i].im / w)
        f.k = exp64(log_a - m64(Float64(n), log64(w)))
    return f^


def iir_analog_prototype(ftype: Int, n: Int, rp: Float64, rs: Float64) raises -> Zpk:
    """The prototype of a type; order 0 has no root, and the gain of an even order at zero."""
    _order(n)
    if n == 0:
        var f = Zpk()
        if ftype == FT_CHEBY1 or ftype == FT_ELLIP:
            f.k = dv(dpow10(dw(-rp / 20.0)))
        return f^
    if ftype == FT_ELLIP:
        return ellipap(n, rp, rs)
    if ftype >= FT_BESSEL_PHASE:
        return besselap(n, ftype)
    return _shared_prototype(ftype, n, rp, rs)


# ---------------------------------------------------------------- zeros, poles and gain


def _proper(f: Zpk) raises:
    if len(f.p) < len(f.z):
        raise Error("ValueError: Improper transfer function. Must have at least as many poles as zeros.")


def zpk_change_band(f: Zpk, btype: Int, wo: Float64, bw: Float64) raises -> Zpk:
    """lp2lp_zpk, lp2hp_zpk, lp2bp_zpk, lp2bs_zpk."""
    _proper(f)
    var t = _Tables(f, 2 * len(f.p) + 2)
    var first = List[UInt64](length=2 * len(f.p) + 2, fill=0)
    var second = List[UInt64](length=2 * len(f.p) + 2, fill=0)
    var k = dw(f.k)
    var nz = len(f.z)
    var np = len(f.p)
    iir_change_band(btype, dw(wo), dw(bw), words_dw(t.z), words_dw(t.p), words_dw(first), words_dw(second), nz, np, k)
    _ = len(first)  # written through their pointers above
    _ = len(second)
    return t.design(nz, np, k)


def zpk_to_digital(f: Zpk, fs: Float64) raises -> Zpk:
    """bilinear_zpk."""
    _proper(f)
    var t = _Tables(f, len(f.p) + 1)
    var k = dw(f.k)
    var nz = len(f.z)
    iir_to_digital(dw(fs), words_dw(t.z), words_dw(t.p), nz, len(f.p), k)
    return t.design(nz, len(f.p), k)


def iir_zpk(ftype: Int, n: Int, wn: List[Float64], rp: Float64, rs: Float64, btype: Int, analog: Bool) raises -> Zpk:
    """scipy.signal.iirfilter of an admitted request (signal/design.mojo `iir_check`: wn over fs / 2)."""
    var f = iir_analog_prototype(ftype, n, rp, rs)
    var w = List[Float64]()
    for i in range(len(wn)):  # small-loop(one or two frequencies)
        w.append(wn[i] if analog else 4.0 * tan_half(wn[i]))
    if btype == BT_LOWPASS or btype == BT_HIGHPASS:
        f = zpk_change_band(f, btype, w[0], Float64(0))
    else:
        f = zpk_change_band(f, btype, sqrt64(m64(w[0], w[1])), w[1] - w[0])
    if not analog:
        f = zpk_to_digital(f, 2.0)
    return f^


# ---------------------------------------------------------------- coefficients


struct TfForm(Movable):
    """A transfer function's real coefficients, highest power first."""
    var b: List[Float64]
    var a: List[Float64]

    def __init__(out self, var b: List[Float64], var a: List[Float64]):
        self.b = b^
        self.a = a^


def _powers(x: Float64, n: Int) -> List[Float64]:
    """x^0 .. x^n, each the one before times x."""
    var made = List[Float64](capacity=n + 1)
    var v = Float64(1.0)
    made.append(v)
    for _ in range(n):  # small-loop(the powers: at most the order)
        v = m64(v, x)
        made.append(v)
    return made^


def tf_lowpass(b: List[Float64], a: List[Float64], wo: Float64) -> TfForm:
    """lp2lp before its normalize: the coefficient of s^k over wo^k, times wo to the denominator's degree."""
    var d = len(a)
    var n = len(b)
    var power = _powers(wo, max(n, d))
    var top = power[d - 1]
    var nb = List[Float64]()
    var na = List[Float64]()
    for i in range(n):  # small-loop(the coefficients)
        nb.append(m64(b[i], top) / power[n - 1 - i])
    for i in range(d):  # small-loop(the coefficients)
        na.append(m64(a[i], top) / power[d - 1 - i])
    return TfForm(nb^, na^)


def tf_highpass(b: List[Float64], a: List[Float64], wo: Float64) -> TfForm:
    """lp2hp before its normalize: s becomes wo / s."""
    var m = max(len(a), len(b))
    var nb = List[Float64](length=m, fill=Float64(0))
    var na = List[Float64](length=m, fill=Float64(0))
    var power = _powers(wo, m)
    for i in range(len(b)):  # small-loop(the coefficients)
        nb[i] = m64(b[len(b) - 1 - i], power[i])
    for i in range(len(a)):  # small-loop(the coefficients)
        na[i] = m64(a[len(a) - 1 - i], power[i])
    return TfForm(nb^, na^)


def _band_side(c: List[Float64], m: Int, wo: Float64, bw: Float64, stop: Bool) -> List[Float64]:
    """One side of lp2bp (s becomes (s^2 + wo^2) / (bw s)) or lp2bs (its inverse), times s^m, m the larger degree."""
    var degree = len(c) - 1
    var length = 2 * m if stop else degree + m
    var made = List[Float64](length=length + 1, fill=Float64(0))
    var square = _powers(m64(wo, wo), m)
    var width = _powers(bw, m)
    for i in range(degree + 1):  # small-loop(the coefficients)
        var powers = m - i if stop else i
        var choose = Float64(1.0)  # powers over k: exact while below 2^53
        for k in range(powers + 1):  # small-loop(a power's binomial terms)
            var j = i + 2 * k if stop else m - i + 2 * k
            var term = m64(m64(choose, c[degree - i]), square[powers - k])
            term = m64(term, width[i]) if stop else term / width[i]
            made[length - j] += term
            choose = floor(m64(choose, Float64(powers - k)) / Float64(k + 1) + 0.5)
    return made^


def tf_band(b: List[Float64], a: List[Float64], wo: Float64, bw: Float64, stop: Bool) -> TfForm:
    """lp2bp and lp2bs before their normalize."""
    var m = max(len(a), len(b)) - 1
    return TfForm(_band_side(b, m, wo, bw, stop), _band_side(a, m, wo, bw, stop))


def _bilinear_side(c: List[Float64], n: Int, fac: Float64) -> List[Float64]:
    """sum_q c_q ((z + 1) / fac)^(n - q) ((z - 1) fac)^q over the powers q of s, highest power first."""
    var made = List[Float64](length=n + 1, fill=Float64(0))
    for q in range(len(c)):  # small-loop(the coefficients)
        var term = List[Float64](length=n + 1, fill=Float64(0))
        term[0] = c[len(c) - 1 - q]
        var length = 1
        for i in range(n):  # small-loop(the factors)
            var minus = i >= n - q
            var lead = fac if minus else 1.0 / fac
            var j = length
            while j >= 1:  # small-loop(the product's coefficients, from the last)
                var before = m64(term[j - 1], lead)
                term[j] = m64(term[j], lead) + (-before if minus else before)
                j -= 1
            term[0] = m64(term[0], lead)
            length += 1
        for j in range(n + 1):  # small-loop(the sum's coefficients)
            made[j] += term[j]
    return made^


def _without_lead(c: List[Float64]) -> List[Float64]:
    var start = 0
    while start < len(c) and c[start] == 0.0:  # small-loop(the coefficients)
        start += 1
    var kept = List[Float64]()
    for i in range(start, len(c)):  # small-loop(the coefficients)
        kept.append(c[i])
    return kept^


def tf_bilinear(b_in: List[Float64], a_in: List[Float64], fs: Float64) -> TfForm:
    """bilinear before its normalize."""
    var b = _without_lead(b_in)
    var a = _without_lead(a_in)
    var n = max(max(len(a), len(b)) - 1, 0)
    var fac = sqrt64(fs * 2.0)
    return TfForm(_bilinear_side(b, n, fac), _bilinear_side(a, n, fac))


# ---------------------------------------------------------------- the order selections


struct OrderChoice(Movable):
    var order: Int
    var wn: List[Float64]
    var zero_order: Bool

    def __init__(out self):
        self.order = 0
        self.wn = List[Float64]()
        self.zero_order = False


struct _Losses(ImplicitlyCopyable, Movable):
    """What the order takes from the two losses alone, made once for a search over frequencies."""
    var kind: Int
    var above: Float64
    var below: Float64

    def __init__(out self, kind: Int, gpass: Float64, gstop: Float64):
        var loss = pow10m1(0.1 * gpass)
        var stop = pow10m1(0.1 * gstop)
        self.kind = kind
        self.below = Float64(1)
        if kind == FT_BUTTER:
            self.above = log64(stop / loss)
        elif kind == FT_ELLIP:
            self.above = _ellipk(loss / stop)
            self.below = _ellipk(1.0 - loss / stop)
        else:
            self.above = acosh64(sqrt64(stop / loss))


def _order_real(g: _Losses, nat: Float64) -> Float64:
    """The order, before it is rounded up, for the stopband's nearest prototype frequency `nat`."""
    if g.kind == FT_BUTTER:
        return g.above / (2.0 * log64(nat))
    if g.kind == FT_ELLIP:
        var arg0 = 1.0 / m64(nat, nat)
        return m64(_ellipk(1.0 - arg0), g.above) / m64(_ellipk(arg0), g.below)
    return g.above / acosh64(nat)


def _stop_nat(p0: Float64, p1: Float64, stop: List[Float64]) -> Float64:
    var worst = Float64(0.0)
    for i in range(2):  # small-loop(two edges)
        var v = abs(m64(stop[i], p0 - p1) / (m64(stop[i], stop[i]) - m64(p0, p1)))
        worst = v if i == 0 else min(worst, v)
    return worst


def _stop_edge(g: _Losses, which: Int, lo_in: Float64, hi_in: Float64, passb: List[Float64],
               stop: List[Float64]) -> Float64:
    """The passband edge of least order in [lo, hi] (module note)."""
    comptime golden = Float64(0.6180339887498949)
    var lo = lo_in
    var hi = hi_in
    var x1 = hi - m64(golden, hi - lo)
    var x2 = lo + m64(golden, hi - lo)

    def order_at(x: Float64) {imm g, imm which, imm passb, imm stop} -> Float64:
        return _order_real(g, _stop_nat(x, passb[1], stop) if which == 0 else _stop_nat(passb[0], x, stop))

    var f1 = order_at(x1)
    var f2 = order_at(x2)
    for _ in range(80):  # small-loop(golden sections: 0.618^80 of the interval)
        if f1 < f2:
            hi = x2
            x2 = x1
            f2 = f1
            x1 = hi - m64(golden, hi - lo)
            f1 = order_at(x1)
        else:
            lo = x1
            x1 = x2
            f1 = f2
            x2 = lo + m64(golden, hi - lo)
            f2 = order_at(x2)
    return 0.5 * (lo + hi)


def iir_order(kind: Int, wp_in: List[Float64], ws_in: List[Float64], gpass: Float64, gstop: Float64, analog: Bool,
              fs: Float64, has_fs: Bool) raises -> OrderChoice:
    """buttord, cheb1ord, cheb2ord, ellipord (kind FT_BUTTER, FT_CHEBY1, FT_CHEBY2, FT_ELLIP) of one or two edges each."""
    if gpass <= 0.0:
        raise Error("ValueError: gpass should be larger than 0.0")
    if gstop <= 0.0:
        raise Error("ValueError: gstop should be larger than 0.0")
    if gpass > gstop:
        raise Error("ValueError: gpass should be smaller than gstop")
    if has_fs and analog:
        raise Error("ValueError: fs cannot be specified for an analog filter")
    if len(wp_in) != len(ws_in) or len(wp_in) < 1 or len(wp_in) > 2:
        raise Error("ValueError: wp and ws must have one or two elements each, and the same shape, got ("
            + String(len(wp_in)) + ",) and (" + String(len(ws_in)) + ",)")
    var passb = List[Float64]()
    var stop = List[Float64]()
    for i in range(len(wp_in)):  # small-loop(one or two edges)
        var p = 2.0 * wp_in[i] / fs if has_fs else wp_in[i]
        var s = 2.0 * ws_in[i] / fs if has_fs else ws_in[i]
        passb.append(p if analog else tan_half(p))
        stop.append(s if analog else tan_half(s))
    var losses = _Losses(kind, gpass, gstop)
    var form = 2 * (len(wp_in) - 1) + 1 + (1 if wp_in[0] >= ws_in[0] else 0)
    var nat: Float64
    if form == 1:
        nat = abs(stop[0] / passb[0])
    elif form == 2:
        nat = abs(passb[0] / stop[0])
    elif form == 3:
        var e0 = _stop_edge(losses, 0, passb[0], stop[0] - 1e-12, passb, stop)
        # each edge is chosen beside the other one given, as SciPy does
        var e1 = _stop_edge(losses, 1, stop[1] + 1e-12, passb[1], passb, stop)
        passb = [e0, e1]
        nat = _stop_nat(e0, e1, stop)
    else:
        nat = Float64(0.0)
        for i in range(2):  # small-loop(two edges)
            var v = abs((m64(stop[i], stop[i]) - m64(passb[0], passb[1])) / m64(stop[i], passb[0] - passb[1]))
            nat = v if i == 0 else min(nat, v)
    var found = OrderChoice()
    var real = _order_real(losses, nat)
    if real != real or real > 1e9:
        raise Error("ValueError: mojolearn.signal: no filter order meets the given wp, ws, gpass and gstop")
    found.order = Int(ceil(real))
    var w = passb.copy()
    if kind == FT_BUTTER:
        var w0 = Float64(1.0)
        if found.order == 0:
            found.zero_order = True
        else:
            w0 = pow64(pow10m1(0.1 * gpass), -1.0 / Float64(2 * found.order))
        if form == 1:
            w[0] = m64(w0, passb[0])
        elif form == 2:
            w[0] = passb[0] / w0
        else:
            var wide = passb[1] - passb[0]
            var both = m64(passb[0], passb[1])
            var x0: Float64
            var x1: Float64
            if form == 3:
                var root = sqrt64(m64(wide, wide) + 4.0 * m64(m64(w0, w0), both))
                x0 = abs((wide + root) / (2.0 * w0))
            else:
                var arm = m64(w0, wide) * 0.5
                x0 = abs(arm + sqrt64(m64(arm, arm) + both))
            x1 = both / x0  # (the two edges' product; as a difference a wide band's lower one lost its digits, lane w831)
            w = [min(x0, x1), max(x0, x1)]
    elif kind == FT_CHEBY2:
        var v = acosh64(sqrt64(pow10m1(0.1 * gstop) / pow10m1(0.1 * gpass)))
        var shrink = 1.0 / dv(dcosh(dw(v / Float64(found.order))))
        if form == 1:
            w[0] = passb[0] / shrink
        elif form == 2:
            w[0] = m64(passb[0], shrink)
        else:
            var by = shrink if form == 3 else 1.0 / shrink
            var arm = m64(by, passb[0] - passb[1]) * 0.5
            var both = m64(passb[0], passb[1])
            var x0 = arm + sqrt64(m64(arm, arm) + both)
            w = [x0, both / x0]
    for i in range(len(w)):  # small-loop(one or two frequencies)
        var x = w[i] if analog else 2.0 * atan64(w[i]) / PI64
        found.wn.append(x * fs / 2.0 if has_fs else x)
    return found^
