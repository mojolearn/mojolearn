# SPDX-License-Identifier: Apache-2.0
"""mojolearn.optimize.UserObjective at the Python API boundary (lane nf-usermodels, 2026-12-01): admission of the
program forms, refusals (a Python callable, x0 of the wrong size, data in args), and the OptimizeResult returned.
The arithmetic is checked natively (optimize/checks/usermodel_checks.mojo); no reference is computed here."""
import numpy as np
import pytest

from mojolearn import optimize

# 1/2 sum((x - c)^2), x (2,), c (2,) a parameter (the record words of mojolearn.ops Program.save)
BOWL_INTS = [1, 1, 1, 2, 1, 1, 2, 4,
             3, 2, 0, -1, 0, 0,
             4, 2, 1, 1, 0, 0,
             15, 1, 2, 1, -1, 0,
             12, 1, 3, 0, 1,
             1, 4, 2, 1, 1]


def _bowl():
    return optimize.UserObjective((np.array(BOWL_INTS, np.int64), np.array([0.5], np.float32),
                                   np.array([1.0, -2.0], np.float32)))


def test_lbfgs_and_nelder_mead_reach_the_minimum():
    r = optimize.minimize(_bowl(), np.zeros(2, np.float32))
    assert r.success and r.x.shape == (2,) and r.jac.shape == (2,)
    np.testing.assert_allclose(r.x, [1.0, -2.0], atol=1e-3)
    s = optimize.minimize(_bowl(), np.zeros(2, np.float32), method="Nelder-Mead")
    np.testing.assert_allclose(s.x, [1.0, -2.0], atol=1e-2)


def test_batch_of_starts():
    r = optimize.minimize(_bowl(), np.array([[0.0, 0.0], [3.0, 3.0], [-1.0, 2.0]], np.float32))
    assert r.x.shape == (3, 2) and r.fun.shape == (3,)


def test_refusals():
    with pytest.raises(TypeError, match="never called"):
        optimize.minimize(lambda x: float((x * x).sum()), np.zeros(2, np.float32))
    with pytest.raises(ValueError, match="variables"):
        optimize.minimize(_bowl(), np.zeros(3, np.float32))
    with pytest.raises(ValueError, match="data arrays"):
        optimize.minimize(_bowl(), np.zeros(2, np.float32), args=(np.zeros(2, np.float32),))
    with pytest.raises(TypeError, match="never run"):
        optimize.minimize(optimize.UserObjective(lambda x: x), np.zeros(2, np.float32))
