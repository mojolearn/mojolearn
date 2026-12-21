# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The survx family's float64 special functions over binary64 words (lane cov-nf-b, GPU-gap round, 2026-12-01).

ONE SPELLING FOR BOTH COLUMNS. Every function here is the float64 function the host column ran before this round,
rewritten statement for statement over core/d64_words.mojo: on the host each operation is the native IEEE double
operation, in a kernel the correctly rounded soft binary64 of core/soft_f64.mojo, so every device column writes the
host column's words.

  d_aft_expectation: survx/aft.mojo `aft_expectation`

ONE BODY (lanes w530-t1 and w530-t2, 2026-12-20). This file's ports of core/tails64.mojo's and survx/aft.mojo's
functions are deleted: log Gamma, log1p and softplus are the special functions' one bodies (core/d64_math.mojo,
core/special_d64.mojo: `dlgamma`, `sd_log1p_core`, `sd_softplus_core`, the unchecked forms, so a row pays what the
deleted ports paid), and the normal two-sided tail, AFT's Mills series and the log-normal tail
log Q(w) are the distribution tails' one body, core/tails_d64.mojo (`d_normal_sf2`, `d_mills_series`, and
`d_log_ndtr(-w)`, the public `special.log_ndtr`), which survx/reads.mojo and survx/aft_body.mojo import directly.
log1p and softplus keep their words; log Gamma, Q and the normal tail change bits on every column together.

Constants are binary64 words (a kernel never holds a Float64; tools/metal_float64_lint.py). No module state, no GPU
import: the host column compiles this file unchanged.
"""
from core.d64_words import D64, D64_ONE, D64_HALF, D64_INF, dadd, dsub, dmul, dexp, dlt
from core.d64_math import dlgamma

# the model kinds of survx/aft.mojo (AFT_*), spelled again so this file imports nothing of the host-only module
comptime _EXPONENTIAL = 1
comptime _LOGNORMAL = 2
comptime _LOGLOGISTIC = 3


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
        return dexp(dadd(dadd(eta, dlgamma(dadd(D64_ONE, sigma))), dlgamma(dsub(D64_ONE, sigma))))
    return dexp(dadd(eta, dlgamma(dadd(D64_ONE, sigma))))
