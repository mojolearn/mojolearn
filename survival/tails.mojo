# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Float64 tails of the survival tests (lane survival-2, 2026-11-29).

survival-1 reused the float32 regularized incomplete gamma of the univariate scores (x_prep/stats.mojo `gammaincc`),
so every survival p-value carried float32 precision and the survival family compiled a preprocessing module. These
are float64 and the survival family's own; x_prep/stats.mojo and its callers are untouched.

    upper_gamma_q(a, x)   Q(a, x) = Gamma(a, x) / Gamma(a), the regularized upper incomplete gamma
    chi2_sf(stat, dof)    P(chi2_dof > stat) = Q(dof / 2, stat / 2)
    normal_sf2(z)         P(|N(0, 1)| > |z|) = Q(1 / 2, z^2 / 2)

Q is the power series of P for x < a + 1 (then Q = 1 - P) and the modified Lentz continued fraction otherwise
(Numerical Recipes 6.2), each stopped at relative step 1e-16 or 1000 terms; log Gamma is Lanczos (g = 7, nine
coefficients, Godfrey's set), relative error about 1e-15. Products through `identical_mul64`, logarithms and
exponentials through the portable `identical_log64` / `identical_exp64`: the same words on every machine. The loops
are over series terms of one scalar, never over data.
"""
from checks.numerics import identical_mul64, identical_exp64, identical_log64

comptime _EPS = 1.0e-16
comptime _TINY = 1.0e-300
comptime _TERMS = 1000
comptime _LOG_SQRT_2PI = 0.91893853320467274178


@always_inline
def _mul(a: Float64, b: Float64) -> Float64:
    return identical_mul64(a, b)


def log_gamma(a: Float64) -> Float64:
    """log Gamma(a) for a > 0 (Lanczos, g = 7)."""
    var c: List[Float64] = [
        0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059,
        12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
    ]
    var x = a - 1.0
    var s = c[0]
    for k in range(1, 9):  # small-loop(the nine Lanczos coefficients)
        s += c[k] / (x + Float64(k))
    var t = x + 7.5
    return _LOG_SQRT_2PI + _mul(x + 0.5, identical_log64(t)) - t + identical_log64(s)


def upper_gamma_q(a: Float64, x: Float64) -> Float64:
    """Q(a, x) for a > 0, x >= 0."""
    if not (x > 0.0):
        return 1.0
    var front = _mul(a, identical_log64(x)) - x - log_gamma(a)
    if x < a + 1.0:
        # P by its series; Q = 1 - P
        var term = 1.0 / a
        var total = term
        var ap = a
        for _ in range(_TERMS):  # small-loop(series terms of one scalar)
            ap += 1.0
            term = _mul(term, x / ap)
            total += term
            if abs(term) < _mul(abs(total), _EPS):
                break
        var p = _mul(total, identical_exp64(front))
        return 1.0 - p if p < 1.0 else 0.0
    # Q by its continued fraction (modified Lentz)
    var b = x + 1.0 - a
    var c = 1.0 / _TINY
    var d = 1.0 / b
    var h = d
    for i in range(1, _TERMS + 1):  # small-loop(continued-fraction terms of one scalar)
        var an = -_mul(Float64(i), Float64(i) - a)
        b += 2.0
        d = _mul(an, d) + b
        if abs(d) < _TINY:
            d = _TINY
        c = b + an / c
        if abs(c) < _TINY:
            c = _TINY
        d = 1.0 / d
        var delta = _mul(d, c)
        h = _mul(h, delta)
        if abs(delta - 1.0) < _EPS:
            break
    return _mul(identical_exp64(front), h)


def chi2_sf(stat: Float64, dof: Int) -> Float64:
    """P(chi2_dof > stat); 1 for a statistic that is not positive (or NaN)."""
    if not (stat > 0.0) or dof < 1:
        return 1.0
    return upper_gamma_q(0.5 * Float64(dof), 0.5 * stat)


def normal_sf2(z: Float64) -> Float64:
    """P(|N(0, 1)| > |z|)."""
    var x = _mul(z, z)
    if not (x > 0.0):
        return 1.0
    return upper_gamma_q(0.5, 0.5 * x)
