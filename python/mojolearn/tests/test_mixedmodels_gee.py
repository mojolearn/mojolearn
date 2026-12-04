# SPDX-License-Identifier: Apache-2.0
"""mojolearn.mixedmodels.GEE at the Python API boundary (lane nf-mixed, 2026-12-01): admission and refusals, the
family and working-correlation words (strings, this module's classes, foreign objects by class name), the result
object and its reads. The expected numbers are hand-computed closed forms (an exact line is fitted exactly by every
working correlation); the kernels are checked by mixedmodels/checks/mixedmodels_cases.mojo."""
import numpy as np
import pytest

from mojolearn import mixedmodels as mm

X1 = np.array([0.0, 1.0, 2.0, 3.0, 0.5, 1.5, 2.5, 3.5, 1.0, 2.0, 0.0, 3.0])
EXOG = np.column_stack([np.ones(12), X1])
LINE = 1.0 + 2.0 * X1
GROUPS = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])
NOISY = LINE + np.array([0.1, -0.2, 0.05, 0.3, -0.1, 0.2, -0.05, 0.0, 0.15, -0.25, 0.1, -0.1])
BINARY = np.array([0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1], dtype=float)


@pytest.mark.parametrize("cov", [None, mm.Exchangeable(), mm.Autoregressive(), "independence", "exchangeable"])
def test_exact_line(cov):
    res = mm.GEE(LINE, EXOG, GROUPS, cov_struct=cov).fit()
    assert type(res).__name__ == "GEEResults"
    assert np.allclose(np.asarray(res.params), [1.0, 2.0], rtol=0, atol=1e-10)
    assert np.allclose(np.asarray(res.fittedvalues), LINE, rtol=0, atol=1e-10)


def test_result_shapes_and_reads():
    res = mm.GEE(NOISY, EXOG, GROUPS, cov_struct=mm.Exchangeable()).fit()
    for name in ("params", "bse", "tvalues", "pvalues"):
        assert np.asarray(getattr(res, name)).shape == (2,)
    for name in ("cov_params_default", "cov_robust", "cov_naive"):
        assert np.asarray(getattr(res, name)).shape == (2, 2)
    assert np.asarray(res.cov_params()).shape == (2, 2)
    assert np.asarray(res.fittedvalues).shape == (12,) and np.asarray(res.resid).shape == (12,)
    assert isinstance(res.scale, float) and isinstance(res.dep_params, float)
    assert isinstance(res.converged, bool) and isinstance(res.n_iter, int)
    assert res.nobs == 12 and res.n_groups == 3 and list(res.groups_) == [0, 1, 2]
    assert res.cov_type == "robust" and res.model is not None
    ci = np.asarray(res.conf_int())
    assert ci.shape == (2, 2) and np.all(ci[:, 0] < ci[:, 1])
    assert np.asarray(res.predict()).shape == (12,)
    assert np.asarray(res.predict(EXOG[:3])).shape == (3,)
    naive = mm.GEE(NOISY, EXOG, GROUPS).fit(cov_type="naive")
    assert naive.cov_type == "naive"


def test_family_words():
    for fam in (mm.Binomial(), mm.families.Binomial(), "binomial"):
        res = mm.GEE(BINARY, EXOG, GROUPS, family=fam).fit()
        assert res.scale == 1.0
        mu = np.asarray(res.fittedvalues)
        assert np.all((mu > 0.0) & (mu < 1.0))
    pois = mm.GEE(np.array([0, 1, 2, 3, 1, 1, 2, 4, 0, 2, 1, 3], dtype=float), EXOG, GROUPS, family=mm.Poisson(),
                  exposure=np.full(12, 2.0)).fit()
    assert np.all(np.asarray(pois.fittedvalues) > 0.0)


def test_string_labels_for_groups():
    labels = np.array(["a", "a", "a", "a", "b", "b", "b", "b", "c", "c", "c", "c"])
    res = mm.GEE(LINE, EXOG, labels).fit()
    assert list(res.groups_) == ["a", "b", "c"]


def test_refusals():
    with pytest.raises(ValueError, match="device"):
        mm.GEE(LINE, EXOG, GROUPS, device="tpu").fit()
    with pytest.raises(ValueError, match="rows"):
        mm.GEE(LINE[:5], EXOG, GROUPS).fit()
    with pytest.raises(ValueError, match="groups"):
        mm.GEE(LINE, EXOG, GROUPS[:5]).fit()
    with pytest.raises(ValueError, match="finite"):
        mm.GEE(np.where(X1 > 2.5, np.nan, LINE), EXOG, GROUPS).fit()
    with pytest.raises(ValueError, match="family"):
        mm.GEE(LINE, EXOG, GROUPS, family="gamma").fit()
    with pytest.raises(ValueError, match="canonical"):
        mm.GEE(BINARY, EXOG, GROUPS, family=mm.Binomial(link="probit")).fit()
    with pytest.raises(ValueError, match="cov_struct"):
        mm.GEE(LINE, EXOG, GROUPS, cov_struct="nested").fit()
    with pytest.raises(ValueError, match="grid"):
        mm.GEE(LINE, EXOG, GROUPS, cov_struct=mm.Autoregressive(grid=False)).fit()
    with pytest.raises(ValueError, match="binomial"):
        mm.GEE(LINE, EXOG, GROUPS, family=mm.Binomial()).fit()
    with pytest.raises(ValueError, match="bias_reduced"):
        mm.GEE(LINE, EXOG, GROUPS).fit(cov_type="bias_reduced")
    with pytest.raises(ValueError, match="weights"):
        mm.GEE(LINE, EXOG, GROUPS, weights=np.ones(12)).fit()
    with pytest.raises(ValueError, match="missing"):
        mm.GEE(LINE, EXOG, GROUPS, missing="drop").fit()
    with pytest.raises(ValueError, match="exposure"):
        mm.GEE(LINE, EXOG, GROUPS, exposure=np.zeros(12)).fit()
    with pytest.raises(ValueError, match="start_params"):
        mm.GEE(LINE, EXOG, GROUPS).fit(start_params=[0.0])
    with pytest.raises(ValueError, match="singular"):
        mm.GEE(LINE, np.column_stack([np.ones(12), np.ones(12)]), GROUPS).fit()
    with pytest.raises(TypeError, match="maxiter"):
        mm.GEE(LINE, EXOG, GROUPS).fit(maxiter=2.5)
    with pytest.raises(ValueError, match="scale"):
        mm.GEE(LINE, EXOG, GROUPS).fit(scale=1.0)
