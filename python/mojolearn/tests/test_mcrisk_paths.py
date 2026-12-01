# SPDX-License-Identifier: Apache-2.0
"""mojolearn.mcrisk SDE paths and Monte Carlo prices (lane nf-montecarlo, 2026-12-01) at the Python API boundary:
simulate_gbm / simulate_ou / simulate_heston and mc_european / mc_asian / mc_barrier / mc_american; their admission
(methods, counts, seeds), refusals by name, the returned objects and their reproducibility, with closed forms written
here in float64. The bodies' exact checks are native (mcrisk/checks/paths_check.mojo)."""
import math

import numpy as np
import pytest

from mojolearn import mcrisk


def _bs(flag, S, K, t, r, sigma):
    n = lambda x: 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))  # noqa: E731
    cp = 1.0 if flag == "c" else -1.0
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * t) / (sigma * math.sqrt(t))
    d2 = d1 - sigma * math.sqrt(t)
    return cp * (S * n(cp * d1) - K * math.exp(-r * t) * n(cp * d2))


def test_paths_shapes_and_reproducibility():
    a = np.asarray(mcrisk.simulate_gbm(100.0, 0.05, 0.2, 1.0, 10, 64, random_state=3))
    b = np.asarray(mcrisk.simulate_gbm(100.0, 0.05, 0.2, 1.0, 10, 64, random_state=3))
    c = np.asarray(mcrisk.simulate_gbm(100.0, 0.05, 0.2, 1.0, 10, 64, random_state=4))
    assert a.shape == (64, 11) and a.dtype == np.float32
    assert a.tobytes() == b.tobytes() and a.tobytes() != c.tobytes()
    assert (a[:, 0] == np.float32(100.0)).all()
    h = np.asarray(mcrisk.simulate_heston(100.0, 0.04, 0.0, 2.0, 0.04, 0.3, -0.5, 1.0, 5, 8, method="milstein"))
    assert h.shape == (8, 6, 2)
    o = np.asarray(mcrisk.simulate_ou(0.1, 1.0, 0.0, 0.0, 1.0, 4, 3, method="exact"))
    np.testing.assert_allclose(o[:, -1], 0.1 * math.exp(-1.0), rtol=1e-5)  # no noise: the mean path


def test_a_path_does_not_depend_on_the_path_count():
    few = np.asarray(mcrisk.simulate_gbm(100.0, 0.0, 0.3, 1.0, 6, 5, method="exact", random_state=9))
    many = np.asarray(mcrisk.simulate_gbm(100.0, 0.0, 0.3, 1.0, 6, 500, method="exact", random_state=9))
    assert few.tobytes() == many[:5].tobytes()


def test_sde_refusals():
    with pytest.raises(ValueError, match="method"):
        mcrisk.simulate_gbm(100.0, 0.05, 0.2, 1.0, 10, 4, method="rk4")
    with pytest.raises(ValueError, match="method"):
        mcrisk.simulate_heston(100.0, 0.04, 0.0, 2.0, 0.04, 0.3, -0.5, 1.0, 5, 8, method="exact")
    with pytest.raises(ValueError, match="rho"):
        mcrisk.simulate_heston(100.0, 0.04, 0.0, 2.0, 0.04, 0.3, -1.5, 1.0, 5, 8)
    with pytest.raises(ValueError, match="n_steps"):
        mcrisk.simulate_ou(0.0, 1.0, 0.0, 0.1, 1.0, 0, 8)
    with pytest.raises(ValueError, match="T"):
        mcrisk.simulate_gbm(100.0, 0.05, 0.2, 0.0, 10, 4)
    with pytest.raises(TypeError, match="random_state"):
        mcrisk.simulate_gbm(100.0, 0.05, 0.2, 1.0, 10, 4, random_state=1.5)


def test_european_against_black_scholes():
    res = mcrisk.mc_european("c", 100.0, 105.0, 1.0, 0.04, 0.3, n_paths=40000, random_state=1)
    assert isinstance(res.price, float) and res.n_paths == 40000
    assert abs(res.price - _bs("c", 100.0, 105.0, 1.0, 0.04, 0.3)) < 4 * res.stderr
    anti = mcrisk.mc_european("p", 100.0, 105.0, 1.0, 0.04, 0.3, n_paths=40000, antithetic=True, random_state=1)
    assert abs(anti.price - _bs("p", 100.0, 105.0, 1.0, 0.04, 0.3)) < 4 * anti.stderr
    with pytest.raises(ValueError, match="even"):
        mcrisk.mc_european("c", 100.0, 105.0, 1.0, 0.04, 0.3, n_paths=101, antithetic=True)


def test_asian_barrier_american():
    a = mcrisk.mc_asian("c", 100.0, 100.0, 1.0, 0.05, 0.2, n_steps=12, n_paths=20000, random_state=2)
    g = mcrisk.mc_asian("c", 100.0, 100.0, 1.0, 0.05, 0.2, average="geometric", n_steps=12, n_paths=20000,
                        random_state=2)
    assert a.price >= g.price
    with pytest.raises(ValueError, match="average"):
        mcrisk.mc_asian("c", 100.0, 100.0, 1.0, 0.05, 0.2, average="harmonic")
    out = mcrisk.mc_barrier("c", 100.0, 100.0, 1.0, 0.05, 0.2, 125.0, "up-and-out", n_steps=12, n_paths=20000,
                            random_state=3)
    inn = mcrisk.mc_barrier("c", 100.0, 100.0, 1.0, 0.05, 0.2, 125.0, "up-and-in", n_steps=12, n_paths=20000,
                            random_state=3)
    van = mcrisk.mc_barrier("c", 100.0, 100.0, 1.0, 0.05, 0.2, 1e30, "up-and-out", n_steps=12, n_paths=20000,
                            random_state=3)
    assert abs(out.price + inn.price - van.price) < 1e-3
    with pytest.raises(ValueError, match="barrier_type"):
        mcrisk.mc_barrier("c", 100.0, 100.0, 1.0, 0.05, 0.2, 125.0, "sideways")
    am = mcrisk.mc_american("p", 36.0, 40.0, 1.0, 0.06, 0.2, n_steps=50, n_paths=20000, antithetic=True,
                            random_state=4)
    assert abs(am.price - 4.478) < 0.08
    with pytest.raises(ValueError, match="n_steps"):
        mcrisk.mc_american("p", 36.0, 40.0, 1.0, 0.06, 0.2, n_steps=1)
