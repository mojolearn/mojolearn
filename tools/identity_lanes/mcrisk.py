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
    broadcast spot), and one all-scalar call (the float answer)."""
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
    a price below intrinsic and one above the upper bound (the NaN statuses), and a tight maxiter (non-convergence)."""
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
    64 paths of 7 steps each (an odd step count: the last step reads the first half of a fresh normal pair)."""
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
    a rebate): 512 paths (the fixed-order tree over 256 or 512 unit payoffs), 6 monitoring dates."""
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
    immediate exercise beats the estimate (the pinned t_0 rule)."""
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
    float answers); and stress_test on 40 scenarios of 6 positions."""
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
    rejection sampler) of a three-factor portfolio, with the simulated P&L returned."""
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
