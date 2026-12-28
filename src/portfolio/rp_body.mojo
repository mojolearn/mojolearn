# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Risk parity (risk budgeting) portfolios (lane nf-portfolio-rsf, 2026-12-01), written ONCE: the device kernel
(portfolio/device.mojo, one thread per portfolio) and the host task (portfolio/host/host.mojo) both call
`pf_rp_problem`.

THE METHOD. Spinu's convex formulation ("An algorithm for computing risk parity weights", 2013): with the risk
budgets b normalized to sum 1,

    minimize 1/2 x'Cov x - sum_i b_i log x_i   over x > 0,      then w = x / 1'x,

whose optimality conditions are x_i (Cov x)_i = b_i: each asset's share of the variance of w is its budget. Solved
by cyclical coordinate descent (Griveau-Billion, Richard and Roncalli, "A fast algorithm for computing high-
dimensional risk parity portfolios", 2013; the "cyclical-spinu" method of the riskParityPortfolio package): the
exact minimizer along coordinate i is the positive root of Cov_ii x_i^2 + c_i x_i - b_i = 0 with
c_i = sum_{j != i} Cov_ij x_j. Not a second quadratic-program solver: the problem is not a quadratic program (the
log barrier), and the coordinate update is closed form.

THE PINNED DECISIONS (the family's hazard rows; docs/families/portfolio.md):
  R1 the sweep order: i ascending, each update reading the already-updated x_j (Gauss-Seidel); c_i folded over j
     ascending, skipping j = i.
  R2 the root's form: when c_i >= 0, x_i = 2 b_i / (c_i + sqrt(c_i^2 + 4 Cov_ii b_i)) (no cancellation); when
     c_i < 0, x_i = (sqrt(c_i^2 + 4 Cov_ii b_i) - c_i) / (2 Cov_ii). The branch is taken on the word c_i.
  R3 the stopping test, after each sweep: max_i |x_i (Cov x)_i - b_i| <= tol (the max is exact in any order; a NaN
     never passes); at max_iter the last sweep's weights are returned with status -2.
  R4 the start: x_i = b_i / sqrt(Cov_ii) (the inverse-volatility portfolio scaled by the budgets).
  R5 admission: a covariance diagonal or a risk budget that is not > 0 (a NaN fails) leaves the portfolio unsolved:
     status PS_INVALID (-9), weights NaN.
Every product is `_nd_mul`, every sum an ascending fold from +0.0, the square root the certified seam. Float32 only.
"""
from checks.numerics import _nd_add, _nd_sub, _nd_mul, _nd_div, _nd_nan
from optimize.linalg_body import PF, PI, opt_abs, opt_is_nan, opt_sqrt
from portfolio.words import (
    RW_N, RW_HAS_MU, RW_SCOV, RW_SMU, RW_SB, RW_MAX_ITER, RF_TOL, RF_RF,
    PI_STATUS, PI_ITER, PI_LEN, PS_SOLVED, PS_MAX_ITER, PS_INVALID,
)
from portfolio.stats_body import pf_cov_at, pf_stats


@always_inline
def pf_rp_scratch(n: Int) -> Int:
    """Float32 words of one portfolio's scratch: x, Cov x and the normalized budgets."""
    return 3 * n


@always_inline
def pf_rp_update(c: Float32, cii: Float32, bi: Float32) -> Float32:
    """R2: the positive root of cii x^2 + c x - bi = 0 (cii > 0, bi > 0), in the form chosen by the sign of c."""
    var r = opt_sqrt(_nd_add(_nd_mul(c, c), _nd_mul(_nd_mul(Float32(4), cii), bi)))
    if c >= Float32(0):
        return _nd_div(_nd_mul(Float32(2), bi), _nd_add(c, r))
    return _nd_div(_nd_sub(r, c), _nd_mul(Float32(2), cii))


@always_inline
def pf_rp_problem(b: Int, cov: PF, mu: PF, bud: PF, wo: PF, rco: PF, info: PF, pi: PI, pf: PF, ws: PF):
    """Portfolio `b` of the batch: its inputs at b times each stride, its scratch at `ws` (`pf_rp_scratch` words),
    its outputs w_out[b], rc_out[b] and info[b]."""
    var n = Int(pi[unsafe_offset=RW_N])
    var has_mu = Int(pi[unsafe_offset=RW_HAS_MU]) != 0
    var max_iter = Int(pi[unsafe_offset=RW_MAX_ITER])
    var covb = cov.unsafe_offset(b * Int(pi[unsafe_offset=RW_SCOV]))
    var mub = mu.unsafe_offset(b * Int(pi[unsafe_offset=RW_SMU]))
    var bb = bud.unsafe_offset(b * Int(pi[unsafe_offset=RW_SB]))
    var wb = wo.unsafe_offset(b * n)
    var rcb = rco.unsafe_offset(b * n)
    var ib = info.unsafe_offset(b * PI_LEN)
    var tol = pf[unsafe_offset=RF_TOL]
    var rf = pf[unsafe_offset=RF_RF]
    var x = ws
    var sx = ws.unsafe_offset(n)
    var bn = ws.unsafe_offset(2 * n)
    var nan = _nd_nan()
    # R5: admission
    var valid = True
    for i in range(n):  # small-loop(over the assets)
        if not (pf_cov_at(covb, n, i, i) > Float32(0)) or not (bb[unsafe_offset=i] > Float32(0)):
            valid = False
    if not valid:
        for j in range(n):  # small-loop(over the assets)
            wb[unsafe_offset=j] = nan
        ib[unsafe_offset=PI_STATUS] = Float32(PS_INVALID)
        ib[unsafe_offset=PI_ITER] = Float32(0)
        pf_stats(n, covb, mub, has_mu, rf, wb, rcb, ib, sx)
        return
    # the budgets normalized to sum 1 (ascending sum, one division each), then R4's start
    var total = Float32(0)
    for i in range(n):  # small-loop(over the assets)
        total = _nd_add(total, bb[unsafe_offset=i])
    for i in range(n):  # small-loop(over the assets)
        bn[unsafe_offset=i] = _nd_div(bb[unsafe_offset=i], total)
        x[unsafe_offset=i] = _nd_div(bn[unsafe_offset=i], opt_sqrt(pf_cov_at(covb, n, i, i)))
    var status = 0
    var k = 0
    while status == 0 and k < max_iter:  # small-loop(over the sweeps, at most max_iter: a setting)
        k += 1
        for i in range(n):  # small-loop(over the coordinates, ascending: R1)
            var c = Float32(0)
            for j in range(n):  # small-loop(over row i of the covariance, ascending, j != i)
                if j != i:
                    c = _nd_add(c, _nd_mul(pf_cov_at(covb, n, i, j), x[unsafe_offset=j]))
            x[unsafe_offset=i] = pf_rp_update(c, pf_cov_at(covb, n, i, i), bn[unsafe_offset=i])
        # R3: the residual of the optimality conditions
        var err = Float32(0)
        for i in range(n):  # small-loop(over the assets): (Cov x)_i, ascending
            var acc = Float32(0)
            for j in range(n):  # small-loop(over row i of the covariance)
                acc = _nd_add(acc, _nd_mul(pf_cov_at(covb, n, i, j), x[unsafe_offset=j]))
            sx[unsafe_offset=i] = acc
            var e = opt_abs(_nd_sub(_nd_mul(x[unsafe_offset=i], acc), bn[unsafe_offset=i]))
            if opt_is_nan(e):
                err = nan
            elif not opt_is_nan(err) and e > err:
                err = e
        if err <= tol:
            status = PS_SOLVED
    if status == 0:
        status = PS_MAX_ITER
    var sum_x = Float32(0)
    for i in range(n):  # small-loop(over the assets)
        sum_x = _nd_add(sum_x, x[unsafe_offset=i])
    for i in range(n):  # small-loop(over the assets): w = x / 1'x
        wb[unsafe_offset=i] = _nd_div(x[unsafe_offset=i], sum_x)
    ib[unsafe_offset=PI_STATUS] = Float32(status)
    ib[unsafe_offset=PI_ITER] = Float32(k)
    pf_stats(n, covb, mub, has_mu, rf, wb, rcb, ib, sx)
