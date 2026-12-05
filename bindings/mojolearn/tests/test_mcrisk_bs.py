# SPDX-License-Identifier: Apache-2.0
"""mojolearn.mcrisk closed form (lane nf-montecarlo, 2026-12-01) at the Python API boundary: black_scholes,
black_scholes_merton, the Greeks and implied_volatility; their admission (broadcasting, flags, shapes), refusals by
name and the returned objects, against the closed form written here in float64 with math.erf. No SciPy, no
py_vollib. The bodies' exact checks are native (mcrisk/checks/bs_check.mojo)."""
import math

import numpy as np
import pytest

from mojolearn import mcrisk


def _n(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _bsm(flag, S, K, t, r, sigma, q=0.0):
    cp = 1.0 if flag == "c" else -1.0
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * t) / (sigma * math.sqrt(t))
    d2 = d1 - sigma * math.sqrt(t)
    return cp * (S * math.exp(-q * t) * _n(cp * d1) - K * math.exp(-r * t) * _n(cp * d2))


def test_textbook_values_are_python_floats():
    c = mcrisk.black_scholes("c", 100.0, 100.0, 1.0, 0.05, 0.2)
    p = mcrisk.black_scholes("p", 100.0, 100.0, 1.0, 0.05, 0.2)
    assert isinstance(c, float) and isinstance(p, float)
    assert abs(c - 10.450583572185565) < 2e-3
    assert abs(p - 5.573526022256971) < 2e-3
    assert abs(mcrisk.delta("c", 100.0, 100.0, 1.0, 0.05, 0.2) - 0.6368306511756191) < 1e-5
    assert abs(mcrisk.gamma("c", 100.0, 100.0, 1.0, 0.05, 0.2) - 0.018762017345846895) < 1e-6
    assert abs(mcrisk.vega("c", 100.0, 100.0, 1.0, 0.05, 0.2) - 0.3752403469169379) < 1e-5
    assert abs(mcrisk.theta("c", 100.0, 100.0, 1.0, 0.05, 0.2) + 6.414027546438197 / 365.0) < 1e-5
    assert abs(mcrisk.rho("c", 100.0, 100.0, 1.0, 0.05, 0.2) - 0.5323248154537634) < 1e-5


def test_arrays_broadcast_and_match_the_closed_form():
    K = np.linspace(80.0, 120.0, 9, dtype=np.float32)
    got = np.asarray(mcrisk.black_scholes_merton("p", 100.0, K, 0.5, 0.03, 0.25, 0.01))
    assert got.shape == (9,) and got.dtype == np.float32
    want = np.array([_bsm("p", 100.0, float(k), 0.5, 0.03, 0.25, 0.01) for k in K])
    np.testing.assert_allclose(got, want, rtol=0, atol=5e-4)


def test_flag_sequence_and_shape():
    S = np.full((2, 3), 100.0, dtype=np.float32)
    flags = ["c", "p", "c", "p", "c", "p"]
    with pytest.raises(ValueError, match="does not match"):
        mcrisk.black_scholes(flags, S, 100.0, 1.0, 0.05, 0.2)
    got = np.asarray(mcrisk.black_scholes(flags, S.ravel(), 100.0, 1.0, 0.05, 0.2))
    assert got.shape == (6,)
    assert got[0] == got[2] and got[1] == got[3]


def test_refusals_by_name():
    with pytest.raises(ValueError, match="flag"):
        mcrisk.black_scholes("x", 100.0, 100.0, 1.0, 0.05, 0.2)
    with pytest.raises(ValueError, match="K"):
        mcrisk.black_scholes("c", np.ones(3, np.float32), np.ones(4, np.float32), 1.0, 0.05, 0.2)
    with pytest.raises(ValueError, match="tol"):
        mcrisk.implied_volatility(10.0, 100.0, 100.0, 1.0, 0.05, "c", tol=0.0)
    with pytest.raises(ValueError, match="maxiter"):
        mcrisk.implied_volatility(10.0, 100.0, 100.0, 1.0, 0.05, "c", maxiter=0)


def test_implied_volatility_round_trip_and_bounds():
    sig = np.array([0.1, 0.2, 0.35, 0.6], dtype=np.float32)
    prices = np.asarray(mcrisk.black_scholes("c", 100.0, 105.0, 1.0, 0.02, sig))
    back = np.asarray(mcrisk.implied_volatility(prices, 100.0, 105.0, 1.0, 0.02, "c"))
    np.testing.assert_allclose(back, sig, rtol=0, atol=2e-4)
    out = np.asarray(mcrisk.implied_volatility([0.5, 200.0], 100.0, 80.0, 1.0, 0.05, "c"))
    assert np.isnan(out).all()  # below intrinsic, above the spot


def test_device_cpu_gives_the_same_words():
    K = np.linspace(60.0, 140.0, 33, dtype=np.float32)
    a = np.asarray(mcrisk.vega("c", 100.0, K, 0.8, 0.01, 0.3, numeric_mode="identical"))
    b = np.asarray(mcrisk.vega("c", 100.0, K, 0.8, 0.01, 0.3, numeric_mode="identical", device="cpu"))
    assert a.tobytes() == b.tobytes()
