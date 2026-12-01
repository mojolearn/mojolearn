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
