# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The survx family's float64 special functions over binary64 words (lane cov-nf-b, GPU-gap round, 2026-12-01).

ONE SPELLING FOR BOTH COLUMNS. Every function here is the float64 function the host column ran before this round,
rewritten statement for statement over core/d64_words.mojo: on the host each operation is the native IEEE double
operation, in a kernel the correctly rounded soft binary64 of core/soft_f64.mojo, so every device column writes the
host column's words.

  d_softplus, d_aft_expectation: survx/aft.mojo `softplus`, `aft_expectation`

ONE BODY (lane w530-t2, 2026-12-20): the tails this file held as copies of core/tails64.mojo (`d_log_gamma`,
`d_upper_gamma_q`, `d_normal_sf2`, `d_log1p`) and AFT's Mills series and log-normal tail (`d_mills_series`, `d_log_q`)
are THE ONE BODY of core/tails_d64.mojo, which the public `special.log_ndtr` and every statistics test call too:
log Q(w) is `d_log_ndtr(-w)` there (the same operations, so the same words). Imported from there; the copies deleted.

Constants are binary64 words (a kernel never holds a Float64; tools/metal_float64_lint.py). No module state, no GPU
import: the host column compiles this file unchanged.
"""
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_INF, dadd, dsub, dmul, dexp, dlt, dgt, dneg,
)
from core.tails_d64 import d_log_gamma, d_log1p

# the model kinds of survx/aft.mojo (AFT_*), spelled again so this file imports nothing of the host-only module
comptime _EXPONENTIAL = 1
comptime _LOGNORMAL = 2
comptime _LOGLOGISTIC = 3


@always_inline
def d_softplus(w: D64) -> D64:
    """log(1 + e^w), stable: survx/aft.mojo `softplus`."""
    if dgt(w, D64_ZERO):
        return dadd(w, d_log1p(dexp(dneg(w))))
    return d_log1p(dexp(w))


@always_inline
def d_aft_expectation(kind: Int, eta: D64, log_scale: D64) -> D64:
    """E[T] for location eta: survx/aft.mojo `aft_expectation` (Weibull exp(eta) Gamma(1 + sigma); exponential
    exp(eta); log-normal exp(eta + sigma^2 / 2); log-logistic exp(eta) Gamma(1 + sigma) Gamma(1 - sigma) for
    sigma < 1, else inf)."""
    if kind == _EXPONENTIAL:
        return dexp(eta)
    var sigma = dexp(log_scale)
    if kind == _LOGNORMAL:
        return dexp(dadd(eta, dmul(D64_HALF, dmul(sigma, sigma))))
    if kind == _LOGLOGISTIC:
        if not dlt(sigma, D64_ONE):
            return D64_INF
        return dexp(dadd(dadd(eta, d_log_gamma(dadd(D64_ONE, sigma))), d_log_gamma(dsub(D64_ONE, sigma))))
    return dexp(dadd(eta, d_log_gamma(dadd(D64_ONE, sigma))))
