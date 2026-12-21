# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The survx family's float64 special functions over binary64 words (lane cov-nf-b, GPU-gap round, 2026-12-01).

ONE SPELLING FOR BOTH COLUMNS. Every function here is the float64 function the host column ran before this round,
rewritten statement for statement over core/d64_words.mojo: on the host each operation is the native IEEE double
operation (products pinned through `identical_mul64`, exp and log through `identical_exp64` / `identical_log64`), in a
kernel the correctly rounded soft binary64 of core/soft_f64.mojo. Same operations in the same order, so the host
column keeps the words it had and every device column writes the same words.

  d_normal_sf2     core/tails64.mojo `normal_sf2`
  d_mills_series, d_log_q, d_aft_expectation: survx/aft.mojo `_mills_series`, `log_q`, `aft_expectation`

Lane w530-t1 (2026-12-20): `d_log_gamma` (Lanczos), `d_upper_gamma_q`, `d_log1p` and `d_softplus`, this file's ports
of core/tails64.mojo's and survx/aft.mojo's, are deleted: they are the one float64 bodies of core/special_d64.mojo
(`sd_gammaln`, `sd_gamma_q_core`, `sd_log1p`, `sd_softplus`: the public `special` functions'), called here and by
survx/reads.mojo and survx/aft_body.mojo. log1p and softplus keep their words; log Gamma and Q change bits on every
column together (the one log-gamma is the shift to 15 and Stirling's series). Lane w530-t1a: the per-row callers take
the bodies' unchecked forms (`sd_log1p_core`, `sd_softplus_core`, and log Gamma `dlgamma` itself for the positive
1 +- sigma), the same formulas with no edge test, so a row pays exactly what the deleted ports paid.

Constants are binary64 words (a kernel never holds a Float64; tools/metal_float64_lint.py). No module state, no GPU
import: the host column compiles this file unchanged.
"""
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_INF, dadd, dsub, dmul, ddiv, dexp, dlog, dlt, dgt, dge, deq, dneg,
)
from core.special_d64 import sd_gamma_q_core, sd_log1p_core
from core.d64_math import dlgamma

# survx/aft.mojo's constants, as words
comptime _INV_SQRT_2PI = UInt64(0x3FD9884533D43651)  # 0.3989422804014327
comptime _HALF_LOG_2PI = UInt64(0x3FED67F1C864BEB5)  # 0.9189385332046728
comptime _TAIL_SWITCH = UInt64(0x403E000000000000)  # AFT_TAIL_SWITCH = 30.0
comptime _C105 = UInt64(0x405A400000000000)  # 105.0
comptime _C15 = UInt64(0x402E000000000000)  # 15.0
comptime _C3 = UInt64(0x4008000000000000)  # 3.0

# the model kinds of survx/aft.mojo (AFT_*), spelled again so this file imports nothing of the host-only module
comptime _EXPONENTIAL = 1
comptime _LOGNORMAL = 2
comptime _LOGLOGISTIC = 3


@always_inline
def d_normal_sf2(z: D64) -> D64:
    """P(|N(0, 1)| > |z|): core/tails64.mojo `normal_sf2`."""
    var x = dmul(z, z)
    if not dgt(x, D64_ZERO):
        return D64_ONE
    if deq(x, D64_INF):
        return D64_ZERO
    return sd_gamma_q_core(D64_HALF, dmul(D64_HALF, x))


@always_inline
def d_mills_series(w: D64) -> D64:
    """1 - 1/w^2 + 3/w^4 - 15/w^6 + 105/w^8, Horner in 1/w^2: survx/aft.mojo `_mills_series`."""
    var r = ddiv(D64_ONE, dmul(w, w))
    var acc = _C105
    acc = dsub(dmul(acc, r), _C15)
    acc = dadd(dmul(acc, r), _C3)
    acc = dsub(dmul(acc, r), D64_ONE)
    acc = dadd(dmul(acc, r), D64_ONE)
    return acc


@always_inline
def d_log_q(w: D64) -> D64:
    """log Q(w), Q(w) = P(N(0, 1) > w): survx/aft.mojo `log_q`."""
    if dgt(w, _TAIL_SWITCH):
        var head = dsub(dneg(dmul(D64_HALF, dmul(w, w))), _HALF_LOG_2PI)
        return dsub(dadd(head, dlog(d_mills_series(w))), dlog(w))
    if dge(w, D64_ZERO):
        return dlog(dmul(D64_HALF, d_normal_sf2(w)))
    return sd_log1p_core(dneg(dmul(D64_HALF, d_normal_sf2(dneg(w)))))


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
