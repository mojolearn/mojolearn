# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# LANE nf-portfolio-rsf's IDENTITY LANES (2026-12-01): mojolearn.portfolio (portfolio/qp_form.mojo, which forms each
# portfolio's quadratic program and solves it with optimize/qp_body.mojo; portfolio/rp_body.mojo; the summary
# portfolio/stats_body.mojo; the device column portfolio/device.mojo, the host column portfolio/host/host.mojo, through
# the table "mojolearn.portfolio.v1").
#
# Verify through `device=` (docs/plans/VERIFY_THROUGH_DEVICE.md): the lanes are device-agnostic; they call the
# functions with no `device=` and the harness's view gives the side, so the same lane runs the host column and the
# device column and the two digests are compared with the reference. The inputs are this file's own small problems
# (hand-written, or from the hashed stream `_hw`), not the fixture matrix: a light dedicated fixture (AGENTS.md
# "Verification has light fixtures"), every code path once at the smallest size that reaches it (at most 5 assets,
# at most 8 portfolios a call). Host inputs only (form "scalar"). Reference OWED (recorded once, at the release's one
# verification).
#
# Loaded by tools/identity_break.py `_load_lane_fragments` in the harness namespace after `functions`, whose
# `_functions_resident` and `_functions_d` this file calls; helpers here are prefixed `_portfolio_`.


def _portfolio_cov(n, seed, batch=None):
    """A float32 covariance (or a batch of them) from the hashed stream: G G' / n + 0.01 I, symmetric positive
    definite, entries of the size of yearly return covariances."""
    shape = (n, n) if batch is None else (batch, n, n)
    g = _hw(shape, seed, -0.4, 0.4).astype(np.float64)
    if batch is None:
        c = g @ g.T / n + 0.01 * np.eye(n)
    else:
        c = np.einsum("bij,bkj->bik", g, g) / n + 0.01 * np.eye(n)[None]
    return np.ascontiguousarray(c.astype(np.float32))


def _portfolio_info(r):
    return (r.weights, r.risk_contributions, r.status_val, r.iterations, r.expected_return, r.variance,
            r.volatility, r.sharpe_ratio)


def _portfolio_qp_parts(ml):
    """{part: digest}, one part per code path, so a fault names the path it moves."""
    pf = ml.portfolio
    d = _functions_d
    cov = _portfolio_cov(5, "pf-qp:cov")
    mus = _hw((6, 5), "pf-qp:mu", 0.02, 0.15)
    covs = _portfolio_cov(4, "pf-qp:covs", batch=3)
    mub = _hw((3, 4), "pf-qp:mub", 0.02, 0.15)
    hi = _hw((5,), "pf-qp:hi", 0.3, 0.6)
    diag = np.diag([1.0, 4.0]).astype(np.float32)
    return dict(
        # the closed form of the native checks: (0.8, 0.2)
        minvar_doc=d(*_portfolio_info(pf.min_variance(diag))),
        # long-short, mu given (return and Sharpe reported), a batch of covariances
        minvar_batch=d(*_portfolio_info(pf.min_variance(covs, mub, weight_bounds=(-0.5, 1.0)))),
        # per-asset upper bounds that bind
        minvar_box=d(*_portfolio_info(pf.min_variance(cov, weight_bounds=(0.0, hi)))),
        # quadratic utility, no bounds, six expected-return scenarios over one covariance
        utility=d(*_portfolio_info(pf.mean_variance(mus, cov, risk_aversion=3.0, weight_bounds=(None, None)))),
        # an efficient frontier: eight targets over one problem (the target row)
        frontier=d(*_portfolio_info(pf.mean_variance(mus[0], cov,
                                                     target_return=np.linspace(0.05, 0.12, 8).astype(np.float32)))),
        # the homogenized program over six scenarios; long only, then a box with a budget of 2
        sharpe=d(*_portfolio_info(pf.max_sharpe(mus, cov, risk_free_rate=0.02))),
        sharpe_box=d(*_portfolio_info(pf.max_sharpe(mus[:2], cov, weight_bounds=(0.05, hi), budget=2.0))),
        # a free (infinite) bound row in the homogenized program (P2)
        sharpe_short=d(*_portfolio_info(pf.max_sharpe(mus[2], cov, weight_bounds=(None, 1.0)))),
        # every excess return negative: not solved (P3 or the solver's infeasibility), NaN weights
        sharpe_negative=d(*_portfolio_info(pf.max_sharpe(-mus[3], cov))),
        # lo > hi on one asset: status -9 (P1)
        invalid=d(*_portfolio_info(pf.min_variance(diag, weight_bounds=([0.0, 0.5], [1.0, 0.2])))),
        # the iteration limit: status -2 with the last iterate
        limit=d(*_portfolio_info(pf.min_variance(cov, max_iter=30))),
    )


def _portfolio_rp_parts(ml):
    pf = ml.portfolio
    d = _functions_d
    cov = _portfolio_cov(5, "pf-rp:cov")
    covs = _portfolio_cov(4, "pf-rp:covs", batch=4)
    buds = _hw((4, 4), "pf-rp:b", 0.5, 3.0)
    mu = _hw((5,), "pf-rp:mu", 0.02, 0.15)
    diag = np.diag([1.0, 4.0]).astype(np.float32)
    return dict(
        doc=d(*_portfolio_info(ml.portfolio.risk_parity(diag))),
        equal=d(*_portfolio_info(pf.risk_parity(cov, mu=mu, risk_free_rate=0.01))),
        budgets_batch=d(*_portfolio_info(pf.risk_parity(covs, buds))),
        shared_budget=d(*_portfolio_info(pf.risk_parity(covs, buds[0]))),
        # a zero variance: status -9 (R5)
        invalid=d(*_portfolio_info(pf.risk_parity(np.diag([1.0, 0.0]).astype(np.float32)))),
        # three sweeps: status -2
        limit=d(*_portfolio_info(pf.risk_parity(cov, max_iter=3))),
    )


@lane("fn-portfolio-qp")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.portfolio.min_variance / mean_variance / max_sharpe (lane nf-portfolio-rsf, 2026-12-01): each
    portfolio's quadratic program formed on the device (or host task) and solved by optimize's ADMM body. Parts:
    minvar_doc, minvar_batch (a batch of covariances, long-short), minvar_box (binding upper bounds), utility (six
    scenarios, no bounds), frontier (eight target returns), sharpe (six scenarios), sharpe_box (bounds and a budget
    of 2), sharpe_short (a free bound row), sharpe_negative (not solved), invalid (lo > hi), limit (30 iterations).
    Sabotage arms coverage-portfolio-qp-p00-gpu (asset 0's variance raised, device only: every solved part moves)
    and coverage-portfolio-qp-budget-cpu (the budget row's upper bound raised, host only: the minimum variance and
    mean-variance parts move); optimize's QP arms (coverage-optimize-qp-*) move these parts too."""
    return _functions_resident(ml, "portfolio-qp", lambda put: _portfolio_qp_parts(ml), form="scalar")


@lane("fn-portfolio-risk-parity")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.portfolio.risk_parity (lane nf-portfolio-rsf, 2026-12-01): Spinu's formulation by cyclical
    coordinate descent. Parts: doc (diag(1, 4): (2/3, 1/3)), equal (five assets, mu reported), budgets_batch (four
    covariances, four budgets), shared_budget (one budget for the batch), invalid (a zero variance), limit (three
    sweeps). Sabotage arms coverage-portfolio-rp-start-cpu (the start without the volatility, host only) and
    coverage-portfolio-rp-tol-gpu (the stopping test ten times looser, device only): every solved part's iteration
    count and weights move."""
    return _functions_resident(ml, "portfolio-rp", lambda put: _portfolio_rp_parts(ml), form="scalar")
