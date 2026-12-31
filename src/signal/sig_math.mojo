# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The signal family's float64 host arithmetic (lane nf-signal, 2026-12-01): the pinned functions of the wavelet tables
and the spectral estimates' frequency grids. The DESIGNS (windows, FIR and IIR designs, the initial-state tables) moved
to float64 words in lane gpu-owed-2 (2026-12-02: signal/design_words.mojo over core/d64_math.mojo, this file's
functions statement for statement); tan(pi x), 10^x, the hyperbolic functions and the complex scale / is-real helpers
left with them. Host code only: no GPU
import, no float64 in any kernel.

WHY THESE ARE NOT THE PLATFORM'S `sin`, `cos`, `tan`, `exp`. A design is a table of float64 words that every column
reads; it must be the same words on every host (x86-64 and arm64 libm differ in the last bits of `sin`, `exp` and
`pow`, and a compiler may fuse `a * b + c`). So:
  * every product that feeds a sum is the pinned product `identical_mul64` (no fused multiply-add on any host);
  * add, subtract, divide and `sqrt` are IEEE-754 correctly rounded operations, the same on every host;
  * `exp`, `log` and `pow` are the tree's portable float64 seams (`checks/numerics.mojo` identical_exp64 /
    identical_log64 / identical_pow64);
  * `sinpi64(x)` = sin(pi x) and `cospi64(x)` = cos(pi x) are core/d64_math.mojo's `dsinpi` / `dcospi`. The reduction is exact (at
    d64_math's `_reduce`), so the argument enters the polynomial with no reduction error; the polynomials are the Taylor series
    through x^17 / x^18 on [0, pi/4] (truncation below 1e-19), evaluated by Horner in x^2 with the pinned product.
    The FFT family's twiddle rule (x_fft/fft_plan.mojo `fft_cos_sin64`) serves angles 2 pi t / n with integer t, n;
    `sinpi64` / `cospi64` serve any real argument (a cutoff frequency, a Tukey taper). Where a window's angle IS a
    rational 2 pi t / n the windows call the FFT family's rule (signal/windows.mojo).
"""
from std.math import floor, sqrt
from checks.numerics import identical_mul64, identical_exp64, identical_log64, identical_pow64
from core.d64_words import dw, dv
from core.d64_math import dsinpi, dcospi

comptime PI64: Float64 = 3.141592653589793


@always_inline
def m64(a: Float64, b: Float64) -> Float64:
    """The pinned float64 product (never fused into a neighbouring add)."""
    return identical_mul64(a, b)


# Lane w530-t1 (2026-12-20): sin(pi x), cos(pi x) and I0 are the product's ONE bodies over binary64 words
# (core/d64_math.mojo `dsinpi`, `dcospi`, `dbessel_i0`: the public `special.sinpi` / `special.cospi` / `special.i0`
# and the device designs'), which were this file's functions statement for statement; this file's own host copies
# (the reduction `_reduce`, the polynomials `_sin_poly` / `_cos_poly`, their Taylor coefficients and `bessel_i0_64`)
# are deleted, and `sinpi64` / `cospi64` call the bodies on the double's word (a bitcast each way). The words are
# the copies' words: the same IEEE operations in the same order (the reduction's floor is exact either way).


def sinpi64(x: Float64) -> Float64:
    """sin(pi x) for any finite x, the exact reduction (core/d64_math.mojo `dsinpi`). Integers give +-0 exactly."""
    return dv(dsinpi(dw(x)))


def cospi64(x: Float64) -> Float64:
    """cos(pi x) for any finite x, the exact reduction (core/d64_math.mojo `dcospi`)."""
    return dv(dcospi(dw(x)))


def exp64(x: Float64) -> Float64:
    return identical_exp64(x)


def log64(x: Float64) -> Float64:
    return identical_log64(x)


def pow64(x: Float64, p: Float64) -> Float64:
    return identical_pow64(x, p)


def sqrt64(x: Float64) -> Float64:
    """IEEE-754 square root (correctly rounded on every host)."""
    return sqrt(x)


# ---------------------------------------------------------------- complex float64 (the IIR designs)


@fieldwise_init
struct C64(ImplicitlyCopyable, Movable):
    """A complex float64 value; every product pinned, every operation in one stated order."""

    var re: Float64
    var im: Float64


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
