# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The conditional sum of squares of one ARIMA series (lane w777): ONE BODY for the device kernel
(arima/impl/css_device.mojo `css_loglike_kernel`) and the host column (arima/host/arima_oracle.mojo `_css_at`).
No GPU import: the CPU library imports this file.

THE OBJECTIVE (Box and Jenkins; statsmodels' `loglike_css`, cuML's `conditional_sum_of_squares` with truncate = 0). With
w the differenced series less its regressors, phi* and theta* the products of the plain and the seasonal polynomials
and p* = p + s P the length of phi*, the first p* values are taken as given and the innovations before the
recursion's start as 0:

    e_t = w_t - mu - sum_i phi*_i w_(t - i) - sum_j theta*_j e_(t - j)      t = p* .. n - 1  (e_t = 0 before)
    S = sum_t e_t^2,  m = n - p*,  sigma2 = S / m
    log L = -(m / 2) (log(2 pi) + log(sigma2)) - S / (2 sigma2)

sigma2 is concentrated out, so the optimizer's own sigma2 word moves nothing (a zero gradient) and the fitted sigma2
is this one, held to the fit's floor 1e-6 as the exact likelihood's is (a series the model fits without error).

THE ORDER OF THE ARITHMETIC. One thread (device) or one task's turn (host) per series; the recursion over t is serial
by its definition where there is a moving-average part. Every product is one fused `identical_mul_add`, i then j
ascending, S from t = p* on, each result flushed. validate_order holds p* and q* = q + s Q to 5 and 4, so the last
values of w and e live in two rings of 8.
"""
from std.math import inf

from arima.impl.kalman_init_body import param_to_poly, reduced_poly_indices, reduced_polynomial
from checks.numerics import ftz, identical_div, identical_log, identical_mul_add

# The method codes (cuML's `LoglikeMethod` and the three words `arima.pyx:944` accepts, in the schema's order).
comptime ARIMA_METHOD_MLE = 0
comptime ARIMA_METHOD_CSS = 1
comptime ARIMA_METHOD_CSS_ML = 2
#: AutoARIMA's search(method='css') (lane w782; no public word of ARIMA): the "css" fit, its likelihood and criteria the
#: exact ones at the conditional optimum, as cuML's `information_criterion` reads them. The conditional likelihood counts
#: n - p* values, so it does not compare candidates of different p*; the exact one counts the same n for all of them.
comptime ARIMA_METHOD_CSS_RANKED = 3


def arima_method_check(method: Int) raises:
    """A method code of the table, on both columns."""
    if method < ARIMA_METHOD_MLE or method > ARIMA_METHOD_CSS_RANKED:
        raise Error("ARIMA: method code " + String(method)
                    + " is not one of MLE (0), CSS (1), CSS-ML (2) or a search's CSS (3)")


comptime CSS_RING = 8
comptime CSS_LOG_2PI = Float32(1.8378770664093453)
#: `MIN_SIGMA2` (arima/impl/timeSeries/arima_helpers.mojo:48)
comptime CSS_MIN_SIGMA2 = Float32(1e-6)

comptime _FP = MutPointer[Float32, MutAnyOrigin]


@always_inline
def _reduced(is_ar: Bool, plain: _FP, seasonal: _FP, bid: Int, lag: Int, n: Int, N: Int, s: Int) -> Float32:
    """Coefficient `lag` of a reduced polynomial of series `bid`: the statement of `init_kalman_matrices_body`'s R (MA)
    and T (AR) entries, on the same helpers."""
    var ix = reduced_poly_indices(lag, s)
    var c0 = param_to_poly(is_ar, plain.unsafe_load(bid * n + ix[0] - 1) if (ix[0] != 0 and ix[0] <= n) else Float32(0.0), ix[0], n)
    var c1 = param_to_poly(is_ar, seasonal.unsafe_load(bid * N + ix[1] - 1) if (ix[1] != 0 and ix[1] <= N) else Float32(0.0), ix[1], N)
    return reduced_polynomial(is_ar, c0, c1)


@always_inline
def css_body(
    bid: Int, y: _FP, exog: _FP, mu: _FP, beta: _FP, ar: _FP, ma: _FP, sar: _FP, sma: _FP,
    n: Int, p: Int, q: Int, P: Int, Q: Int, s: Int, k: Int, n_exog: Int,
) -> Tuple[Float32, Float32]:
    """(log L, sigma2) of series `bid` at transformed parameters (module note). `y` is `[bid * n + t]`, `exog` the
    filter's layout `[(bid * n_exog + i) * n + t]`."""
    var n_phi = p + s * P
    var n_theta = q + s * Q
    var phi = Array[Float32, CSS_RING](fill=Float32(0.0))
    var theta = Array[Float32, CSS_RING](fill=Float32(0.0))
    for i in range(n_phi):
        phi[i] = ftz(_reduced(True, ar, sar, bid, i + 1, p, P, s))
    for j in range(n_theta):
        theta[j] = ftz(_reduced(False, ma, sma, bid, j + 1, q, Q, s))
    var level = ftz(mu.unsafe_load(bid)) if k != 0 else Float32(0.0)
    var held_w = Array[Float32, CSS_RING](fill=Float32(0.0))
    var held_e = Array[Float32, CSS_RING](fill=Float32(0.0))
    var ssr = Float32(0.0)
    for t in range(n):
        var w = ftz(y.unsafe_load(bid * n + t))
        if n_exog != 0:
            var acc = Float32(0.0)
            for i in range(n_exog):
                acc = ftz(identical_mul_add(ftz(exog.unsafe_load((bid * n_exog + i) * n + t)),
                                            ftz(beta.unsafe_load(bid * n_exog + i)), acc))
            w = ftz(w - acc)
        var e = Float32(0.0)
        if t >= n_phi:
            e = ftz(w - level)
            for i in range(n_phi):
                e = ftz(identical_mul_add(-phi[i], held_w[(t - 1 - i) & (CSS_RING - 1)], e))
            # (t - 1 - j below 0 reads a cell not written yet: the innovation 0)
            for j in range(n_theta):
                e = ftz(identical_mul_add(-theta[j], held_e[(t - 1 - j) & (CSS_RING - 1)], e))
            ssr = ftz(identical_mul_add(e, e, ssr))
        held_w[t & (CSS_RING - 1)] = w
        held_e[t & (CSS_RING - 1)] = e
    # a point whose innovations leave float32 is infeasible, as a refused filter pass is: the solver steps back from it
    if not (ssr <= Float32.MAX_FINITE):
        return (-inf[DType.float32](), CSS_MIN_SIGMA2)
    var m = Float32(n - n_phi)
    var sigma2 = max(ftz(identical_div(ssr, m)), CSS_MIN_SIGMA2)
    var inner = ftz(ftz(identical_log(sigma2)) + CSS_LOG_2PI)
    var tot = ftz(identical_mul_add(m, inner, ftz(identical_div(ssr, sigma2))))
    return (ftz(Float32(-0.5) * tot), sigma2)


def css_refuse_short(n: Int, p: Int, P: Int, s: Int) raises:
    """The conditional likelihood needs at least two values past the ones it is given."""
    if n - (p + s * P) < 2:
        raise Error("ValueError: ARIMA: method='css' takes the first p + s * P = " + String(p + s * P)
                    + " values of the differenced series as given and needs at least 2 after them; it has "
                    + String(n) + " in all")
