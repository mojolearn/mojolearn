# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The signal family's float64 host arithmetic (lane nf-signal, 2026-12-01): the pinned functions every DESIGN of the
family is made from (windows, FIR and IIR designs, the initial-state tables of filtfilt). Host code only: no GPU
import, no float64 in any kernel (the kernels read the designs as float32 words made here, once per call).

WHY THESE ARE NOT THE PLATFORM'S `sin`, `cos`, `tan`, `exp`. A design is a table of float64 words that every column
reads; it must be the same words on every host (x86-64 and arm64 libm differ in the last bits of `sin`, `exp` and
`pow`, and a compiler may fuse `a * b + c`). So:
  * every product that feeds a sum is the pinned product `identical_mul64` (no fused multiply-add on any host);
  * add, subtract, divide and `sqrt` are IEEE-754 correctly rounded operations, the same on every host;
  * `exp`, `log` and `pow` are the tree's portable float64 seams (`checks/numerics.mojo` identical_exp64 /
    identical_log64 / identical_pow64);
  * `sinpi64(x)` = sin(pi x) and `cospi64(x)` = cos(pi x) are defined here. The reduction is exact (module note at
    `_reduce`), so the argument enters the polynomial with no reduction error; the polynomials are the Taylor series
    through x^17 / x^18 on [0, pi/4] (truncation below 1e-19), evaluated by Horner in x^2 with the pinned product.
    The FFT family's twiddle rule (x_fft/fft_plan.mojo `fft_cos_sin64`) serves angles 2 pi t / n with integer t, n;
    `sinpi64` / `cospi64` serve any real argument (a cutoff frequency, a Tukey taper). Where a window's angle IS a
    rational 2 pi t / n the windows call the FFT family's rule (signal/windows.mojo).
"""
from std.math import floor, sqrt
from checks.numerics import identical_mul64, identical_exp64, identical_log64, identical_pow64

comptime PI64: Float64 = 3.141592653589793
comptime LN10_64: Float64 = 2.302585092994046

# Taylor coefficients (exact rationals rounded once to float64 at compile time).
comptime _S1: Float64 = -1.0 / 6.0
comptime _S2: Float64 = 1.0 / 120.0
comptime _S3: Float64 = -1.0 / 5040.0
comptime _S4: Float64 = 1.0 / 362880.0
comptime _S5: Float64 = -1.0 / 39916800.0
comptime _S6: Float64 = 1.0 / 6227020800.0
comptime _S7: Float64 = -1.0 / 1307674368000.0
comptime _S8: Float64 = 1.0 / 355687428096000.0
comptime _C1: Float64 = -1.0 / 2.0
comptime _C2: Float64 = 1.0 / 24.0
comptime _C3: Float64 = -1.0 / 720.0
comptime _C4: Float64 = 1.0 / 40320.0
comptime _C5: Float64 = -1.0 / 3628800.0
comptime _C6: Float64 = 1.0 / 479001600.0
comptime _C7: Float64 = -1.0 / 87178291200.0
comptime _C8: Float64 = 1.0 / 20922789888000.0
comptime _C9: Float64 = -1.0 / 6402373705728000.0


@always_inline
def m64(a: Float64, b: Float64) -> Float64:
    """The pinned float64 product (never fused into a neighbouring add)."""
    return identical_mul64(a, b)


@always_inline
def _horner(p: Float64, x2: Float64, c: Float64) -> Float64:
    return m64(p, x2) + c


def _sin_poly(r: Float64) -> Float64:
    """sin(pi r) for 0 <= r <= 1/4."""
    var x = m64(r, PI64)
    var x2 = m64(x, x)
    var ps = _horner(_S8, x2, _S7)
    ps = _horner(ps, x2, _S6)
    ps = _horner(ps, x2, _S5)
    ps = _horner(ps, x2, _S4)
    ps = _horner(ps, x2, _S3)
    ps = _horner(ps, x2, _S2)
    ps = _horner(ps, x2, _S1)
    ps = _horner(ps, x2, Float64(1))
    return m64(x, ps)


def _cos_poly(r: Float64) -> Float64:
    """cos(pi r) for 0 <= r <= 1/4."""
    var x = m64(r, PI64)
    var x2 = m64(x, x)
    var pc = _horner(_C9, x2, _C8)
    pc = _horner(pc, x2, _C7)
    pc = _horner(pc, x2, _C6)
    pc = _horner(pc, x2, _C5)
    pc = _horner(pc, x2, _C4)
    pc = _horner(pc, x2, _C3)
    pc = _horner(pc, x2, _C2)
    pc = _horner(pc, x2, _C1)
    return _horner(pc, x2, Float64(1))


def _reduce(x: Float64) -> Float64:
    """|x| mod 2, in [0, 2). EXACT: with a = |x| and f = floor(a / 2) (a / 2 and floor are exact), a - 2 f is a
    difference of two floats within a factor of two of each other (a >= 2 f >= a - 2 and, for a >= 2, 2 f >= a / 2),
    so Sterbenz's lemma makes it exact; for a < 2 it is a itself."""
    var a = abs(x)
    if a < Float64(2):
        return a
    return a - Float64(2) * floor(a * Float64(0.5))


def sinpi64(x: Float64) -> Float64:
    """sin(pi x) for any finite x: sin(pi x) = -sin(-pi x); r = |x| mod 2 (exact); r >= 1 flips the sign (r - 1 exact
    by Sterbenz); r > 1/2 folds to 1 - r (exact); r <= 1/4 the sine polynomial, else the cosine one at 1/2 - r
    (exact). Integers give +-0 exactly."""
    var sign = Float64(-1) if x < Float64(0) else Float64(1)
    var r = _reduce(x)
    if r >= Float64(1):
        sign = -sign
        r = r - Float64(1)
    if r > Float64(0.5):
        r = Float64(1) - r
    var v: Float64
    if r <= Float64(0.25):
        v = _sin_poly(r)
    else:
        v = _cos_poly(Float64(0.5) - r)
    return sign * v


def cospi64(x: Float64) -> Float64:
    """cos(pi x) for any finite x: even in x; r = |x| mod 2 (exact); r >= 1 folds to 2 - r (exact); r > 1/2 flips
    the sign and folds to 1 - r (exact); r <= 1/4 the cosine polynomial, else the sine one at 1/2 - r."""
    var r = _reduce(x)
    if r >= Float64(1):
        r = Float64(2) - r
    var sign = Float64(1)
    if r > Float64(0.5):
        sign = Float64(-1)
        r = Float64(1) - r
    var v: Float64
    if r <= Float64(0.25):
        v = _cos_poly(r)
    else:
        v = _sin_poly(Float64(0.5) - r)
    return sign * v


def tanpi64(x: Float64) -> Float64:
    """tan(pi x) = sinpi64(x) / cospi64(x) (one correctly rounded division)."""
    return sinpi64(x) / cospi64(x)


def exp64(x: Float64) -> Float64:
    return identical_exp64(x)


def log64(x: Float64) -> Float64:
    return identical_log64(x)


def pow64(x: Float64, p: Float64) -> Float64:
    return identical_pow64(x, p)


def pow10_64(x: Float64) -> Float64:
    """10 ** x as exp(x ln 10) through the portable exp (one pinned product)."""
    return exp64(m64(x, LN10_64))


def sqrt64(x: Float64) -> Float64:
    """IEEE-754 square root (correctly rounded on every host)."""
    return sqrt(x)


def sinh64(x: Float64) -> Float64:
    var e = exp64(x)
    return (e - Float64(1) / e) * Float64(0.5)


def cosh64(x: Float64) -> Float64:
    var e = exp64(x)
    return (e + Float64(1) / e) * Float64(0.5)


def asinh64(y: Float64) -> Float64:
    """arcsinh(y) = sign(y) log(|y| + sqrt(y^2 + 1))."""
    var a = abs(y)
    var v = log64(a + sqrt64(m64(a, a) + Float64(1)))
    return -v if y < Float64(0) else v


def acosh64(y: Float64) -> Float64:
    """arccosh(y) = log(y + sqrt(y^2 - 1)), y >= 1."""
    return log64(y + sqrt64(m64(y, y) - Float64(1)))


def bessel_i0_64(x: Float64) -> Float64:
    """The modified Bessel function I0(x) by its power series sum_k ((x/2)^2k / (k!)^2), terms added in ascending k
    (all positive: no cancellation). STOPPING RULE (a decision on a float64 word): stop after the first term t with
    t <= sum * 2^-54 (ties stop), or after 1000 terms. The same words on every host."""
    var q = m64(Float64(0.25), m64(x, x))  # (x/2)^2
    var term = Float64(1)
    var total = Float64(1)
    for k in range(1, 1001):  # driver-loop: over the series' terms (bounded, stops on the pinned test above)
        var kk = Float64(k)
        term = m64(term, q) / m64(kk, kk)
        total = total + term
        if term <= m64(total, Float64(5.551115123125783e-17)):
            break
    return total


# ---------------------------------------------------------------- complex float64 (the IIR designs)


@fieldwise_init
struct C64(ImplicitlyCopyable, Movable):
    """A complex float64 value; every product pinned, every operation in one stated order."""

    var re: Float64
    var im: Float64


@always_inline
def c64(re: Float64, im: Float64) -> C64:
    return C64(re, im)


@always_inline
def c64_add(a: C64, b: C64) -> C64:
    return C64(a.re + b.re, a.im + b.im)


@always_inline
def c64_sub(a: C64, b: C64) -> C64:
    return C64(a.re - b.re, a.im - b.im)


@always_inline
def c64_neg(a: C64) -> C64:
    return C64(-a.re, -a.im)


@always_inline
def c64_conj(a: C64) -> C64:
    return C64(a.re, -a.im)


@always_inline
def c64_scale(a: C64, s: Float64) -> C64:
    return C64(m64(a.re, s), m64(a.im, s))


@always_inline
def c64_mul(a: C64, b: C64) -> C64:
    """(a.re b.re - a.im b.im, a.re b.im + a.im b.re): four pinned products, one difference, one sum."""
    var rr = m64(a.re, b.re)
    var ii = m64(a.im, b.im)
    var ri = m64(a.re, b.im)
    var ir = m64(a.im, b.re)
    return C64(rr - ii, ri + ir)


@always_inline
def c64_abs2(a: C64) -> Float64:
    return m64(a.re, a.re) + m64(a.im, a.im)


@always_inline
def c64_abs(a: C64) -> Float64:
    return sqrt64(c64_abs2(a))


def c64_div(a: C64, b: C64) -> C64:
    """a / b = (a conj(b)) / |b|^2: the products pinned, two correctly rounded divisions."""
    var d = c64_abs2(b)
    var n = c64_mul(a, c64_conj(b))
    return C64(n.re / d, n.im / d)


def c64_sqrt(a: C64) -> C64:
    """The principal square root (non-negative real part; on the negative real axis the sign of the imaginary part
    follows the sign of a.im, as numpy's): t = sqrt((|a| + |re|) / 2), the other part |im| / (2 t)."""
    if a.re == Float64(0) and a.im == Float64(0):
        return C64(Float64(0), a.im)
    var m = c64_abs(a)
    var t = sqrt64((m + abs(a.re)) * Float64(0.5))
    var u = abs(a.im) / (Float64(2) * t)
    if a.re >= Float64(0):
        return C64(t, -u if a.im < Float64(0) else u)
    # a.im == -0.0 counts as negative (1 / -0.0 is -inf), numpy's branch cut
    var neg = a.im < Float64(0) or (a.im == Float64(0) and Float64(1) / a.im < Float64(0))
    return C64(u, -t if neg else t)


def c64_is_real(a: C64) -> Bool:
    """numpy.isreal: the imaginary part is exactly zero."""
    return a.im == Float64(0)
