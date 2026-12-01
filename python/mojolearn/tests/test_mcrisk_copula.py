# SPDX-License-Identifier: Apache-2.0
"""mojolearn.mcrisk copulas (lane nf-montecarlo, 2026-12-01) at the Python API boundary: the five statsmodels-named
classes, rvs / pdf / logpdf / cdf / fit_corr_param, statsmodels' `args` override, refusals by name and the returned
objects, with closed forms written here in float64. The bodies' exact checks are native
(mcrisk/checks/copula_check.mojo)."""
import math

import numpy as np
import pytest

from mojolearn import mcrisk


def test_rvs_shapes_reproducible_and_uniform_margins():
    c = mcrisk.ClaytonCopula(theta=2.0, k_dim=3)
    a = np.asarray(c.rvs(2000, random_state=1))
    b = np.asarray(c.rvs(2000, random_state=1))
    assert a.shape == (2000, 3) and a.dtype == np.float32 and a.tobytes() == b.tobytes()
    assert ((a > 0) & (a < 1)).all()
    np.testing.assert_allclose(a.mean(axis=0), 0.5, atol=0.03)


@pytest.mark.parametrize("cop, want, tol", [
    (mcrisk.GaussianCopula(corr=0.6), 0.6, 0.05),
    (mcrisk.StudentTCopula(corr=0.6, df=4.0), 0.6, 0.05),
    (mcrisk.ClaytonCopula(theta=2.0), 2.0, 0.3),
    (mcrisk.GumbelCopula(theta=2.0), 2.0, 0.25),
    (mcrisk.FrankCopula(theta=5.0), 5.0, 0.7),
])
def test_fit_recovers_the_parameter(cop, want, tol):
    got = cop.fit_corr_param(cop.rvs(3000, random_state=7))
    assert isinstance(got, float) and abs(got - want) < tol


def test_densities_and_cdf_against_closed_forms():
    assert abs(mcrisk.GaussianCopula(corr=0.6).logpdf([0.5, 0.5]) + 0.5 * math.log(1 - 0.36)) < 2e-4
    u, v, th = 0.3, 0.6, 2.0
    clayton = (1 + th) * (u * v) ** (-1 - th) * (u ** -th + v ** -th - 1) ** (-2 - 1 / th)
    assert abs(mcrisk.ClaytonCopula(theta=th).pdf([u, v]) - clayton) < 1e-3 * clayton
    assert abs(mcrisk.ClaytonCopula(theta=th).cdf([u, v]) - (u ** -th + v ** -th - 1) ** (-1 / th)) < 2e-4
    out = np.asarray(mcrisk.FrankCopula(theta=5.0).pdf([[0.2, 0.25], [0.8, 0.1]]))
    assert out.shape == (2,)
    # statsmodels' args: the parameter of this call only
    g = mcrisk.GumbelCopula(theta=1.5)
    assert g.cdf([0.4, 0.7], args=(1.0,)) == pytest.approx(0.28, abs=1e-5)  # theta 1: independence


def test_refusals():
    with pytest.raises(ValueError, match="theta"):
        mcrisk.ClaytonCopula().rvs(5)
    with pytest.raises(ValueError, match="at least 1"):
        mcrisk.GumbelCopula(theta=0.5).rvs(5)
    with pytest.raises(ValueError, match="df"):
        mcrisk.StudentTCopula(corr=0.3).rvs(5)
    with pytest.raises(ValueError, match="positive definite"):
        mcrisk.GaussianCopula(corr=[[1.0, 1.5], [1.5, 1.0]]).rvs(5)
    with pytest.raises(ValueError, match="bivariate"):
        mcrisk.FrankCopula(theta=2.0, k_dim=3).pdf(np.full((2, 3), 0.5, np.float32))
    assert not hasattr(mcrisk.GaussianCopula(corr=0.2), "cdf")  # the distribution function is Archimedean only
    with pytest.raises(ValueError, match="k_dim"):
        mcrisk.GaussianCopula(corr=0.2).logpdf(np.full((2, 3), 0.5, np.float32))
