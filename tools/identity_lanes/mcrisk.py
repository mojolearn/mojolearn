# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE MONTE CARLO PRICING AND RISK LANES (release family `mcrisk`; lane nf-montecarlo, 2026-12-01; RECORD OWED: the
# next release record): mojolearn.mcrisk. tools/identity_break.py executes this file in its own namespace after
# functions.py (fragments load in id order), so the `_functions_*` helpers and `_hw` are defined. Helpers carry the
# `_mcrisk_` prefix.
#
# LIGHT, DEDICATED FIXTURES (AGENTS.md "Verification has light fixtures"): every input is generated here from the
# hashed stream `_hw` with a fixed seed string, or is a literal; nothing is read from the harness fixture X. Each lane
# reaches each code path it exists for once, at the smallest size: 48 options, a few hundred paths of a few steps, a
# few thousand scenarios. The device-agnostic contract of functions.py holds: no `device=`, `form="scalar"` (the
# functions read host inputs; there is no resident form). Every lane loads the mcrisk bindings and nothing of another
# family (bindings/lane_tests/mcrisk.json). Fault arms: mcrisk/REGISTRATION.md "Sabotage rows" (`coverage-mcrisk-*`).


def _mcrisk_options(n, tag):
    """n options around S = 100: strikes in [70, 130], expiries in [0.05, 2], rates in [0, 0.06], volatilities in
    [0.08, 0.7], dividend yields in [0, 0.04]; alternating call / put flags."""
    K = _hw((n,), tag + ":K", 70.0, 130.0)
    t = _hw((n,), tag + ":t", 0.05, 2.0)
    r = _hw((n,), tag + ":r", 0.0, 0.06)
    sig = _hw((n,), tag + ":sigma", 0.08, 0.7)
    q = _hw((n,), tag + ":q", 0.0, 0.04)
    flags = ["c" if i % 2 == 0 else "p" for i in range(n)]
    return K, t, r, sig, q, flags


@lane("fn-mcrisk-bs")
def _(ml, X, yc, yr, Xh=None):
    """mcrisk.black_scholes, black_scholes_merton and the five Greeks: 48 options (mixed calls and puts, arrays and a
    broadcast spot), and one all-scalar call (the float answer). Fault arms added by lane cov-nf-b (2026-12-01;
    mcrisk/REGISTRATION.md "Coverage round"): coverage-mcrisk-bs-theta."""
    K, t, r, sig, q, flags = _mcrisk_options(48, "fn-mcrisk-bs")
    m = ml.mcrisk
    return _functions_resident(ml, "mcrisk.black_scholes", lambda p: dict(
        bs=_functions_d(m.black_scholes(flags, 100.0, p(K), p(t), p(r), p(sig))),
        bsm=_functions_d(m.black_scholes_merton(flags, 100.0, p(K), p(t), p(r), p(sig), p(q))),
        delta=_functions_d(m.delta(flags, 100.0, p(K), p(t), p(r), p(sig), p(q))),
        gamma=_functions_d(m.gamma(flags, 100.0, p(K), p(t), p(r), p(sig), p(q))),
        vega=_functions_d(m.vega(flags, 100.0, p(K), p(t), p(r), p(sig), p(q))),
        theta=_functions_d(m.theta(flags, 100.0, p(K), p(t), p(r), p(sig), p(q))),
        rho=_functions_d(m.rho(flags, 100.0, p(K), p(t), p(r), p(sig), p(q))),
        scalar=_functions_d(float(m.black_scholes("c", 100.0, 100.0, 1.0, 0.05, 0.2)))), form="scalar")


@lane("fn-mcrisk-iv")
def _(ml, X, yc, yr, Xh=None):
    """mcrisk.implied_volatility: the 48 options' own prices (Newton and bisection steps of the pinned root finder),
    a price below intrinsic and one above the upper bound (the NaN statuses), and a tight maxiter (non-convergence).
    Fault arms added by lane cov-nf-b (2026-12-01; mcrisk/REGISTRATION.md "Coverage round"):
    coverage-mcrisk-iv-stop."""
    K, t, r, sig, q, flags = _mcrisk_options(48, "fn-mcrisk-iv")
    m = ml.mcrisk
    prices = np.ascontiguousarray(np.asarray(m.black_scholes_merton(flags, 100.0, K, t, r, sig, q), dtype=np.float32))
    return _functions_resident(ml, "mcrisk.implied_volatility", lambda p: dict(
        round_trip=_functions_d(m.implied_volatility(p(prices), 100.0, p(K), p(t), p(r), flags, p(q))),
        bounds=_functions_d(m.implied_volatility([0.5, 200.0, 4.0], 100.0, 80.0, 1.0, 0.05, ["c", "c", "p"])),
        tight=_functions_d(m.implied_volatility(p(prices), 100.0, p(K), p(t), p(r), flags, p(q), tol=1e-9,
                                                maxiter=3))), form="scalar")


@lane("fn-mcrisk-sde")
def _(ml, X, yc, yr, Xh=None):
    """mcrisk.simulate_gbm (euler, milstein, exact), simulate_ou (euler, exact) and simulate_heston (euler, milstein):
    64 paths of 7 steps each (an odd step count: the last step reads the first half of a fresh normal pair). Fault
    arms added by lane cov-nf-b (2026-12-01; mcrisk/REGISTRATION.md "Coverage round"):
    coverage-mcrisk-sde-params-drift, coverage-mcrisk-sde-ou-exact, coverage-mcrisk-sde-heston-corr."""
    m = ml.mcrisk
    return _functions_resident(ml, "mcrisk.simulate_gbm", lambda p: dict(
        gbm_euler=_functions_d(m.simulate_gbm(100.0, 0.05, 0.25, 1.0, 7, 64, random_state=101)),
        gbm_milstein=_functions_d(m.simulate_gbm(100.0, 0.05, 0.25, 1.0, 7, 64, method="milstein",
                                                 random_state=101)),
        gbm_exact=_functions_d(m.simulate_gbm(100.0, 0.05, 0.25, 1.0, 7, 64, method="exact", random_state=101)),
        ou_euler=_functions_d(m.simulate_ou(0.1, 1.5, 0.04, 0.02, 2.0, 7, 64, random_state=102)),
        ou_exact=_functions_d(m.simulate_ou(0.1, 1.5, 0.04, 0.02, 2.0, 7, 64, method="exact", random_state=102)),
        heston_euler=_functions_d(m.simulate_heston(100.0, 0.04, 0.03, 2.0, 0.04, 0.6, -0.7, 1.0, 7, 64,
                                                    random_state=103)),
        heston_milstein=_functions_d(m.simulate_heston(100.0, 0.04, 0.03, 2.0, 0.04, 0.6, -0.7, 1.0, 7, 64,
                                                       method="milstein", random_state=103))), form="scalar")


def _mcrisk_price_d(res):
    return _functions_d(float(res.price), float(res.stderr), int(res.n_paths))


@lane("fn-mcrisk-price")
def _(ml, X, yc, yr, Xh=None):
    """mcrisk.mc_european (plain and antithetic), mc_asian (arithmetic, geometric) and mc_barrier (the four kinds,
    a rebate): 512 paths (the fixed-order tree over 256 or 512 unit payoffs), 6 monitoring dates. Fault arms added
    by lane cov-nf-b (2026-12-01; mcrisk/REGISTRATION.md "Coverage round"): coverage-mcrisk-price-params-drift,
    coverage-mcrisk-price-hit, coverage-mcrisk-price-asian, coverage-mcrisk-price-antithetic,
    coverage-mcrisk-price-stderr."""
    m = ml.mcrisk
    kw = dict(n_paths=512, random_state=201)
    akw = dict(n_steps=6, n_paths=512, random_state=202)
    return _functions_resident(ml, "mcrisk.mc_european", lambda p: dict(
        euro=_mcrisk_price_d(m.mc_european("c", 100.0, 105.0, 1.0, 0.04, 0.3, **kw)),
        euro_anti=_mcrisk_price_d(m.mc_european("p", 100.0, 105.0, 1.0, 0.04, 0.3, 0.01, antithetic=True, **kw)),
        asian=_mcrisk_price_d(m.mc_asian("c", 100.0, 100.0, 1.0, 0.05, 0.2, **akw)),
        asian_geo=_mcrisk_price_d(m.mc_asian("p", 100.0, 100.0, 1.0, 0.05, 0.2, average="geometric", **akw)),
        up_out=_mcrisk_price_d(m.mc_barrier("c", 100.0, 100.0, 1.0, 0.05, 0.2, 115.0, "up-and-out", rebate=1.5,
                                            **akw)),
        up_in=_mcrisk_price_d(m.mc_barrier("c", 100.0, 100.0, 1.0, 0.05, 0.2, 115.0, "up-and-in", **akw)),
        down_out=_mcrisk_price_d(m.mc_barrier("p", 100.0, 100.0, 1.0, 0.05, 0.2, 88.0, "down-and-out", **akw)),
        down_in=_mcrisk_price_d(m.mc_barrier("p", 100.0, 100.0, 1.0, 0.05, 0.2, 88.0, "down-and-in", rebate=0.5,
                                             **akw))), form="scalar")


@lane("fn-mcrisk-american")
def _(ml, X, yc, yr, Xh=None):
    """mcrisk.mc_american: the Longstaff-Schwartz put (S 36, K 40) on 512 antithetic paths of 8 exercise dates (the
    regression, its tree sums and the strict exercise test at every date), and a deep in-the-money put whose
    immediate exercise beats the estimate (the pinned t_0 rule). Fault arms added by lane cov-nf-b (2026-12-01;
    mcrisk/REGISTRATION.md "Coverage round"): coverage-mcrisk-price-params-drift, coverage-mcrisk-price-stderr,
    coverage-mcrisk-lsm-path, coverage-mcrisk-lsm-basis, coverage-mcrisk-lsm-solve, coverage-mcrisk-lsm-final,
    coverage-mcrisk-american-now."""
    m = ml.mcrisk
    return _functions_resident(ml, "mcrisk.mc_american", lambda p: dict(
        put=_mcrisk_price_d(m.mc_american("p", 36.0, 40.0, 1.0, 0.06, 0.2, n_steps=8, n_paths=512, antithetic=True,
                                          random_state=301)),
        call=_mcrisk_price_d(m.mc_american("c", 40.0, 36.0, 0.5, 0.02, 0.3, 0.03, n_steps=8, n_paths=512,
                                           random_state=302)),
        deep=_mcrisk_price_d(m.mc_american("p", 20.0, 40.0, 1.0, 0.1, 0.1, n_steps=8, n_paths=512,
                                           random_state=303))), form="scalar")


def _mcrisk_var_d(res):
    return _functions_d(np.asarray(res.value_at_risk), np.asarray(res.expected_shortfall), int(res.k))


@lane("fn-mcrisk-var")
def _(ml, X, yc, yr, Xh=None):
    """mcrisk.var_es, value_at_risk and expected_shortfall: 9000 scenarios of three portfolios (more than two
    selection chunks of 4096, so the chunk histograms merge), one column with ties at the quantile, a 1-D sample (the
    float answers); and stress_test on 40 scenarios of 6 positions. Fault arms added by lane cov-nf-b (2026-12-01;
    mcrisk/REGISTRATION.md "Coverage round"): coverage-mcrisk-stress, coverage-mcrisk-select-init,
    coverage-mcrisk-select-hist, coverage-mcrisk-select-merge, coverage-mcrisk-select-tail."""
    m = ml.mcrisk
    pnl = np.ascontiguousarray(_hw((9000, 3), "fn-mcrisk-var:pnl", -50.0, 50.0))
    pnl[:, 2] = np.round(pnl[:, 2])  # integer P&L: ties at the quantile
    one = np.ascontiguousarray(pnl[:, 0])
    pos = _hw((6,), "fn-mcrisk-var:pos", -2.0, 2.0)
    shocks = np.ascontiguousarray(_hw((40, 6), "fn-mcrisk-var:shocks", -0.3, 0.3))
    return _functions_resident(ml, "mcrisk.var_es", lambda p: dict(
        both=_mcrisk_var_d(m.var_es(p(pnl), 0.99)),
        var1=_functions_d(float(m.value_at_risk(p(one), 0.975))),
        es1=_functions_d(float(m.expected_shortfall(p(one), 0.9))),
        stress=_functions_d(m.stress_test(p(pos), p(shocks)))), form="scalar")


@lane("fn-mcrisk-mcvar")
def _(ml, X, yc, yr, Xh=None):
    """mcrisk.monte_carlo_var: 4096 normal scenarios and 4096 Student t scenarios (df 4: the chi-square's gamma
    rejection sampler) of a three-factor portfolio, with the simulated P&L returned. Fault arms added by lane
    cov-nf-b (2026-12-01; mcrisk/REGISTRATION.md "Coverage round"): coverage-mcrisk-mcvar-cholesky,
    coverage-mcrisk-mcvar-scenario, coverage-mcrisk-select-init, coverage-mcrisk-select-hist,
    coverage-mcrisk-select-merge, coverage-mcrisk-select-tail."""
    m = ml.mcrisk
    w = np.array([1.0, -0.5, 0.25], dtype=np.float32)
    mu = np.array([0.001, 0.0, -0.002], dtype=np.float32)
    cov = np.array([[0.04, 0.01, 0.0], [0.01, 0.09, 0.02], [0.0, 0.02, 0.0625]], dtype=np.float32)

    def parts(r):
        return _functions_d(float(r.value_at_risk), float(r.expected_shortfall), int(r.k), np.asarray(r.pnl))

    return _functions_resident(ml, "mcrisk.monte_carlo_var", lambda p: dict(
        normal=parts(m.monte_carlo_var(p(w), p(mu), p(cov), 0.99, n_scenarios=4096, random_state=401,
                                       return_pnl=True)),
        t=parts(m.monte_carlo_var(p(w), p(mu), p(cov), 0.99, n_scenarios=4096, distribution="t", df=4.0,
                                  random_state=402, return_pnl=True))), form="scalar")


@lane("fn-mcrisk-copula")
def _(ml, X, yc, yr, Xh=None):
    """mcrisk.GaussianCopula, StudentTCopula (3-D), ClaytonCopula (3-D), GumbelCopula and FrankCopula: rvs (256
    samples: the Cholesky product, the chi-square, gamma, positive stable and logarithmic mixing draws), logpdf / pdf
    at 64 points (the t quantile's pinned bracket and bisection), cdf of the Archimedean three, and fit_corr_param on
    256 rows (Kendall's tau-b counts, the elliptical sine and the Frank root). Fault arms added by lane cov-nf-b
    (2026-12-01; mcrisk/REGISTRATION.md "Coverage round"): coverage-mcrisk-exponential, coverage-mcrisk-gamma-boost,
    coverage-mcrisk-cop-cholesky, coverage-mcrisk-cop-t-ppf, coverage-mcrisk-cop-frank-series,
    coverage-mcrisk-cop-gumbel-stable, coverage-mcrisk-cop-rvs-margin, coverage-mcrisk-cop-gauss-density,
    coverage-mcrisk-cop-archimedean-cdf, coverage-mcrisk-cop-frank-density, coverage-mcrisk-cop-gumbel-cdf,
    coverage-mcrisk-kt-chunk, coverage-mcrisk-kt-total, coverage-mcrisk-tau-param, coverage-mcrisk-tau-b,
    coverage-mcrisk-debye."""
    m = ml.mcrisk
    u2 = np.ascontiguousarray(_hw((64, 2), "fn-mcrisk-copula:u2", 0.02, 0.98))
    u3 = np.ascontiguousarray(_hw((64, 3), "fn-mcrisk-copula:u3", 0.02, 0.98))
    corr3 = np.array([[1.0, 0.5, 0.2], [0.5, 1.0, 0.3], [0.2, 0.3, 1.0]], dtype=np.float32)
    g = m.GaussianCopula(corr=0.6)
    t = m.StudentTCopula(corr=corr3, df=5.0, k_dim=3)
    c = m.ClaytonCopula(theta=2.0, k_dim=3)
    c2 = m.ClaytonCopula(theta=2.0)
    gu = m.GumbelCopula(theta=1.8)
    fr = m.FrankCopula(theta=4.0)
    return _functions_resident(ml, "mcrisk.GaussianCopula", lambda p: dict(
        gauss=_functions_d(g.rvs(256, random_state=501), g.logpdf(p(u2)), g.fit_corr_param(g.rvs(256, random_state=502))),
        t=_functions_d(t.rvs(256, random_state=503), t.logpdf(p(u3)), t.fit_corr_param(t.rvs(256, random_state=504))),
        clayton=_functions_d(c.rvs(256, random_state=505), c.pdf(p(u3)), c.cdf(p(u3)),
                             c2.fit_corr_param(c2.rvs(256, random_state=506))),
        gumbel=_functions_d(gu.rvs(256, random_state=507), gu.logpdf(p(u2)), gu.cdf(p(u2)),
                            gu.fit_corr_param(gu.rvs(256, random_state=508))),
        frank=_functions_d(fr.rvs(256, random_state=509), fr.logpdf(p(u2)), fr.cdf(p(u2)),
                           fr.fit_corr_param(fr.rvs(256, random_state=510)))), form="scalar")
