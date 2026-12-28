# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The summary of one portfolio, written ONCE (lane nf-portfolio-rsf, 2026-12-01): the quadratic-program methods
(portfolio/qp_form.mojo) and risk parity (portfolio/rp_body.mojo) both end with `pf_stats`, on the device thread and
on the host task alike, so every column writes the same words.

    Cov w             row j of the symmetric covariance (read from its UPPER triangle) against w, ascending
    variance          w'(Cov w), ascending
    volatility        sqrt(variance) (the certified seam of checks/numerics.mojo; a negative rounding of a
                      near-singular covariance gives the seam's NaN, never a clamp)
    risk shares       w_i (Cov w)_i / variance, each one division (they sum to 1 up to rounding)
    expected return   mu'w, ascending (NaN when the call has no mu)
    Sharpe ratio      (mu'w - risk_free_rate) / volatility (NaN when the call has no mu)

Every product is the pinned `_nd_mul` (never fused into the following add), every sum an ascending fold from +0.0
(optimize/linalg_body.mojo "THE FOLDS"). Float32 only.

ONE NaN WORD (lane w70-portfolio, 2026-12-14; GPU job nvc1-0001, portfolio_check "risk shares: device vs host
column: 2 of 2 words differ (got nan, want nan)"): a NaN weight (P1's refusal, P3's degenerate Sharpe, R5) makes
every figure here a COMPUTED NaN, and a computed NaN carries the vendor's payload (NVIDIA 0x7fffffff, an x86 host
0xffc00000 or the input's payload, Apple 0x7fc00000; core/canonical_nan.mojo). Every word `pf_stats` writes (the
weights it is given, the shares, return, variance, volatility and Sharpe ratio) passes `canonicalize_nan`, so a NaN
is the one word 0x7fc00000 on every column. A compare per output word, once per portfolio after its solve: no bit
of a finite or infinite value moves.
"""
from checks.numerics import _nd_add, _nd_sub, _nd_mul, _nd_div, _nd_nan
from core.canonical_nan import canonicalize_nan
from optimize.linalg_body import PF, opt_sqrt, opt_dot
from portfolio.words import PI_RETURN, PI_VARIANCE, PI_VOLATILITY, PI_SHARPE


@always_inline
def pf_cov_at(c: PF, n: Int, j: Int, k: Int) -> Float32:
    """Entry (j, k) of the symmetric n x n covariance at `c`, read from its upper triangle (as OSQP reads P)."""
    return c[unsafe_offset=j * n + k] if j <= k else c[unsafe_offset=k * n + j]


@always_inline
def pf_stats(n: Int, cov: PF, mu: PF, has_mu: Bool, rf: Float32, w: PF, rc: PF, ib: PF, sw: PF):
    """The portfolio's risk shares into `rc` (n words) and its return, variance, volatility and Sharpe ratio into
    the info row `ib`; `sw` is n words of scratch (Cov w). A NaN weight makes every figure NaN, each the one
    canonical NaN word (module note)."""
    for j in range(n):  # small-loop(over the assets): a solver's or a division's NaN weight is the one NaN word
        w[unsafe_offset=j] = canonicalize_nan(w[unsafe_offset=j])
    for j in range(n):  # small-loop(over the assets): row j of Cov against w, ascending
        var acc = Float32(0)
        for k in range(n):  # small-loop(over row j of the covariance)
            acc = _nd_add(acc, _nd_mul(pf_cov_at(cov, n, j, k), w[unsafe_offset=k]))
        sw[unsafe_offset=j] = acc
    var variance = opt_dot(w, sw, n)
    var vol = opt_sqrt(variance)
    for j in range(n):  # small-loop(over the assets): each asset's share of the variance
        rc[unsafe_offset=j] = canonicalize_nan(_nd_div(_nd_mul(w[unsafe_offset=j], sw[unsafe_offset=j]), variance))
    var ret = _nd_nan()
    var sharpe = _nd_nan()
    if has_mu:
        ret = opt_dot(mu, w, n)
        sharpe = _nd_div(_nd_sub(ret, rf), vol)
    ib[unsafe_offset=PI_RETURN] = canonicalize_nan(ret)
    ib[unsafe_offset=PI_VARIANCE] = canonicalize_nan(variance)
    ib[unsafe_offset=PI_VOLATILITY] = canonicalize_nan(vol)
    ib[unsafe_offset=PI_SHARPE] = canonicalize_nan(sharpe)
