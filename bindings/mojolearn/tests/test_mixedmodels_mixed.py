# SPDX-License-Identifier: Apache-2.0
"""mojolearn.mixedmodels.MixedLM and MixedGLM at the Python API boundary (lane nf-mixed, 2026-12-01): admission and
refusals, the reference parameters this family fixes, the result objects and their shapes. The one number checked is
a hand-derived closed form (the balanced one-way design: the intercept is the grand mean); the kernels are checked by
mixedmodels/checks/mixedmodels_cases.mojo."""
import numpy as np
import pytest

from mojolearn import mixedmodels as mm

GROUPS = np.repeat([0, 1, 2, 3, 4], 4)
X = np.tile([0.0, 1.0, 2.0, 3.0], 5)
EXOG = np.column_stack([np.ones(20), X])
EFFECT = np.repeat([0.6, -0.4, 0.2, -0.7, 0.3], 4)
WOBBLE = np.tile([0.1, -0.15, 0.05, 0.0], 5) + np.repeat([0.0, 0.02, -0.03, 0.01, 0.0], 4)
Y = 1.0 + 0.5 * X + EFFECT + WOBBLE
BINARY = np.array([0, 1, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 1], dtype=float)
COUNTS = np.array([1, 2, 2, 4, 0, 1, 1, 3, 2, 2, 3, 5, 0, 0, 1, 2, 1, 3, 2, 4], dtype=float)


def test_mixedlm_result_object():
    res = mm.MixedLM(Y, EXOG, GROUPS).fit()
    assert type(res).__name__ == "MixedLMResults"
    for name in ("fe_params", "params", "bse", "bse_fe", "tvalues", "pvalues"):
        assert np.asarray(getattr(res, name)).shape == (2,)
    assert np.asarray(res.cov_params()).shape == (2, 2)
    assert np.asarray(res.cov_re).shape == (1, 1)
    assert np.asarray(res.random_effects).shape == (5, 1)
    assert np.asarray(res.fittedvalues).shape == (20,) and np.asarray(res.resid).shape == (20,)
    assert res.method == "REML" and res.reml is True
    assert isinstance(res.llf, float) and np.isnan(res.aic) and np.isnan(res.bic)
    assert res.scale > 0.0 and isinstance(res.converged, bool)
    assert res.k_fe == 2 and res.k_re == 1 and res.nobs == 20 and res.n_groups == 5
    assert list(res.groups_) == [0, 1, 2, 3, 4]
    assert np.asarray(res.conf_int(0.1)).shape == (2, 2)
    assert np.asarray(res.predict(EXOG[:4])).shape == (4,)
    ml = mm.MixedLM(Y, EXOG, GROUPS).fit(reml=False)
    assert ml.method == "ML" and np.isfinite(ml.aic) and np.isfinite(ml.bic)


def test_mixedlm_balanced_intercept():
    ones = np.ones((20, 1))
    res = mm.MixedLM(Y, ones, GROUPS).fit()
    assert abs(float(np.asarray(res.fe_params)[0]) - float(np.mean(Y))) < 1e-8


def test_mixedlm_random_slope():
    res = mm.MixedLM(Y, EXOG, GROUPS, exog_re=EXOG).fit(maxiter=300)
    assert np.asarray(res.cov_re).shape == (2, 2)
    assert np.asarray(res.random_effects).shape == (5, 2)
    assert np.asarray(res.theta_).shape == (3,)


def test_mixedglm_result_object():
    res = mm.MixedGLM(BINARY, EXOG, GROUPS, family=mm.Binomial()).fit(maxiter=200)
    assert type(res).__name__ == "MixedGLMResults"
    assert np.asarray(res.params).shape == (2,)
    assert np.asarray(res.random_effects).shape == (5, 1)
    mu = np.asarray(res.fittedvalues)
    assert mu.shape == (20,) and np.all((mu > 0.0) & (mu < 1.0))
    assert res.approximation == "laplace" and isinstance(res.deviance, float)
    pois = mm.MixedGLM(COUNTS, EXOG, GROUPS, family="poisson").fit(maxiter=200)
    assert np.all(np.asarray(pois.fittedvalues) > 0.0)
    assert np.asarray(pois.predict()).shape == (20,)


def test_refusals():
    with pytest.raises(ValueError, match="device"):
        mm.MixedLM(Y, EXOG, GROUPS, device="tpu").fit()
    with pytest.raises(ValueError, match="exog_vc"):
        mm.MixedLM(Y, EXOG, GROUPS, exog_vc=np.ones(20)).fit()
    with pytest.raises(ValueError, match="start_params"):
        mm.MixedLM(Y, EXOG, GROUPS).fit(start_params=[0.0, 0.0])
    with pytest.raises(ValueError, match="method"):
        mm.MixedLM(Y, EXOG, GROUPS).fit(method="bfgs")
    with pytest.raises(ValueError, match="niter_sa"):
        mm.MixedLM(Y, EXOG, GROUPS).fit(niter_sa=3)
    with pytest.raises(ValueError, match="pen"):
        mm.MixedLM(Y, EXOG, GROUPS).fit(fe_pen=1.0)
    with pytest.raises(ValueError, match="exog_re"):
        mm.MixedLM(Y, EXOG, GROUPS, exog_re=EXOG[:5]).fit()
    with pytest.raises(ValueError, match="finite"):
        mm.MixedLM(np.where(X > 2.5, np.inf, Y), EXOG, GROUPS).fit()
    with pytest.raises(ValueError, match="singular"):
        mm.MixedLM(Y, np.column_stack([np.ones(20), np.ones(20)]), GROUPS).fit()
    with pytest.raises(ValueError, match="family"):
        mm.MixedGLM(BINARY, EXOG, GROUPS).fit()
    with pytest.raises(ValueError, match="endog"):
        mm.MixedGLM(Y, EXOG, GROUPS, family=mm.Binomial()).fit()
    with pytest.raises(ValueError, match="endog"):
        mm.MixedGLM(COUNTS + 0.5, EXOG, GROUPS, family=mm.Poisson()).fit()
    with pytest.raises(ValueError, match="device"):
        mm.MixedGLM(BINARY, EXOG, GROUPS, family="binomial", device="tpu").fit()
