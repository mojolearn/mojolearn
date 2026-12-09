# SPDX-License-Identifier: Apache-2.0
"""GEE, MixedLM and MixedGLM at the Python boundary (audit parity-tests E, chunk 4): what the old package's
test_mixedmodels_gee.py and test_mixedmodels_mixed.py (git e8b04101e1^:bindings/mojolearn/tests/) asserted at the API,
on the package under test. The fit returns the estimator (the core's result reads are its attributes).

The expected numbers are the old tests' hand-derived closed forms: an exact line is fitted exactly by every working
correlation; the balanced one-way design's intercept is the grand mean, stated here as the literal mean of Y. The
kernels are checked by src/mixedmodels/checks/mixedmodels_cases.mojo (src/checks/native_tests/mixedmodels_check.mojo).

PARALLEL PLAN: every test is independent (its own estimators, no shared state): `pytest -n <cores>`."""
import math

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

mm = ml.mixedmodels

# ---- the GEE data (test_mixedmodels_gee.py)
X1 = np.array([0.0, 1.0, 2.0, 3.0, 0.5, 1.5, 2.5, 3.5, 1.0, 2.0, 0.0, 3.0])
EXOG = np.column_stack([np.ones(12), X1])
LINE = 1.0 + 2.0 * X1
GROUPS = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])
NOISY = LINE + np.array([0.1, -0.2, 0.05, 0.3, -0.1, 0.2, -0.05, 0.0, 0.15, -0.25, 0.1, -0.1])
BINARY = np.array([0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1], dtype=float)


@pytest.mark.parametrize("cov", [None, "independence", "exchangeable", "exchangeable_object",
                                 "autoregressive_object"])
def test_gee_exact_line_under_every_working_correlation(cov):
    spec = {"exchangeable_object": lambda: mm.Exchangeable(),
            "autoregressive_object": lambda: mm.Autoregressive()}.get(cov, lambda: cov)()
    res = mm.GEE(LINE, EXOG, GROUPS, cov_struct=spec).fit()
    assert np.allclose(np.asarray(res.params), [1.0, 2.0], rtol=0, atol=1e-10)
    assert np.allclose(np.asarray(res.fittedvalues), LINE, rtol=0, atol=1e-10)


def test_gee_result_shapes_and_reads():
    res = mm.GEE(NOISY, EXOG, GROUPS, cov_struct=mm.Exchangeable()).fit()
    for name in ("params", "bse", "tvalues", "pvalues"):
        assert np.asarray(getattr(res, name)).shape == (2,), name
    for name in ("cov_params_default", "cov_robust", "cov_naive"):
        assert np.asarray(getattr(res, name)).shape == (2, 2), name
    assert np.asarray(res.cov_params()).shape == (2, 2)
    assert np.asarray(res.fittedvalues).shape == (12,) and np.asarray(res.resid).shape == (12,)
    assert isinstance(float(res.scale), float) and isinstance(float(res.dep_params), float)
    assert bool(res.converged) in (True, False) and int(res.n_iter) >= 1
    assert int(res.nobs) == 12 and int(res.n_groups) == 3 and list(res.groups_) == [0, 1, 2]
    assert res.cov_type == "robust" and res.model is not None
    ci = np.asarray(res.conf_int())
    assert ci.shape == (2, 2) and np.all(ci[:, 0] < ci[:, 1])
    assert np.asarray(res.predict()).shape == (12,)
    assert np.asarray(res.predict(EXOG[:3])).shape == (3,)
    naive = mm.GEE(NOISY, EXOG, GROUPS).fit(cov_type="naive")
    assert naive.cov_type == "naive"


@pytest.mark.parametrize("family", ["object", "word"])
def test_gee_binomial_family_words(family):
    fam = mm.Binomial() if family == "object" else "binomial"
    res = mm.GEE(BINARY, EXOG, GROUPS, family=fam).fit()
    assert float(res.scale) == 1.0
    mu = np.asarray(res.fittedvalues)
    assert np.all((mu > 0.0) & (mu < 1.0))


def test_gee_poisson_with_exposure():
    counts = np.array([0, 1, 2, 3, 1, 1, 2, 4, 0, 2, 1, 3], dtype=float)
    pois = mm.GEE(counts, EXOG, GROUPS, family=mm.Poisson(), exposure=np.full(12, 2.0)).fit()
    assert np.all(np.asarray(pois.fittedvalues) > 0.0)


def test_gee_string_group_labels():
    labels = np.array(["a", "a", "a", "a", "b", "b", "b", "b", "c", "c", "c", "c"])
    res = mm.GEE(LINE, EXOG, labels).fit()
    assert list(res.groups_) == ["a", "b", "c"]


GEE_REFUSALS = [
    ("device", ValueError, lambda: mm.GEE(LINE, EXOG, GROUPS, device="tpu").fit()),
    ("rows", ValueError, lambda: mm.GEE(LINE[:5], EXOG, GROUPS).fit()),
    ("groups", ValueError, lambda: mm.GEE(LINE, EXOG, GROUPS[:5]).fit()),
    ("finite", ValueError, lambda: mm.GEE(np.where(X1 > 2.5, np.nan, LINE), EXOG, GROUPS).fit()),
    ("family", ValueError, lambda: mm.GEE(LINE, EXOG, GROUPS, family="gamma").fit()),
    ("canonical", ValueError, lambda: mm.GEE(BINARY, EXOG, GROUPS, family=mm.Binomial(link="probit")).fit()),
    ("cov_struct", ValueError, lambda: mm.GEE(LINE, EXOG, GROUPS, cov_struct="nested").fit()),
    ("grid", ValueError, lambda: mm.GEE(LINE, EXOG, GROUPS, cov_struct=mm.Autoregressive(grid=False)).fit()),
    ("binomial", ValueError, lambda: mm.GEE(LINE, EXOG, GROUPS, family=mm.Binomial()).fit()),
    ("cov_type", ValueError, lambda: mm.GEE(LINE, EXOG, GROUPS).fit(cov_type="bias_reduced")),
    ("weights", ValueError, lambda: mm.GEE(LINE, EXOG, GROUPS, weights=np.ones(12)).fit()),
    ("missing", ValueError, lambda: mm.GEE(LINE, EXOG, GROUPS, missing="drop").fit()),
    ("exposure", ValueError, lambda: mm.GEE(LINE, EXOG, GROUPS, exposure=np.zeros(12)).fit()),
    ("start_params", ValueError, lambda: mm.GEE(LINE, EXOG, GROUPS).fit(start_params=[0.0])),
    ("singular", ValueError, lambda: mm.GEE(LINE, np.column_stack([np.ones(12), np.ones(12)]), GROUPS).fit()),
    ("maxiter", TypeError, lambda: mm.GEE(LINE, EXOG, GROUPS).fit(maxiter=2.5)),
    ("scale", ValueError, lambda: mm.GEE(LINE, EXOG, GROUPS).fit(scale=1.0)),
]


@pytest.mark.parametrize("needle,kind,call", GEE_REFUSALS, ids=[r[0] for r in GEE_REFUSALS])
def test_gee_refusals_name_what_they_refuse(needle, kind, call):
    with pytest.raises(kind, match=needle):
        call()


# ---- the MixedLM / MixedGLM data (test_mixedmodels_mixed.py)
MGROUPS = np.repeat([0, 1, 2, 3, 4], 4)
MX = np.tile([0.0, 1.0, 2.0, 3.0], 5)
MEXOG = np.column_stack([np.ones(20), MX])
EFFECT = np.repeat([0.6, -0.4, 0.2, -0.7, 0.3], 4)
WOBBLE = np.tile([0.1, -0.15, 0.05, 0.0], 5) + np.repeat([0.0, 0.02, -0.03, 0.01, 0.0], 4)
Y = 1.0 + 0.5 * MX + EFFECT + WOBBLE
# the grand mean of Y, by hand: 1 + 0.5 * 1.5 + mean(EFFECT) 0 + mean(WOBBLE) (0 + 0.02 - 0.03 + 0.01 + 0) / 5 = 0
GRAND_MEAN = 1.75
MBINARY = np.array([0, 1, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 1], dtype=float)
MCOUNTS = np.array([1, 2, 2, 4, 0, 1, 1, 3, 2, 2, 3, 5, 0, 0, 1, 2, 1, 3, 2, 4], dtype=float)


def test_mixedlm_result_reads():
    res = mm.MixedLM(Y, MEXOG, MGROUPS).fit()
    for name in ("fe_params", "params", "bse", "bse_fe", "tvalues", "pvalues"):
        assert np.asarray(getattr(res, name)).shape == (2,), name
    assert np.asarray(res.cov_params()).shape == (2, 2)
    assert np.asarray(res.cov_re).shape == (1, 1)
    assert np.asarray(res.random_effects).shape == (5, 1)
    assert np.asarray(res.fittedvalues).shape == (20,) and np.asarray(res.resid).shape == (20,)
    assert res.method == "REML" and bool(res.reml) is True
    assert math.isfinite(float(res.llf)) and math.isnan(float(res.aic)) and math.isnan(float(res.bic))
    assert float(res.scale) > 0.0 and bool(res.converged) in (True, False)
    assert int(res.k_fe) == 2 and int(res.k_re) == 1 and int(res.nobs) == 20 and int(res.n_groups) == 5
    assert list(res.groups_) == [0, 1, 2, 3, 4]
    assert np.asarray(res.conf_int(0.1)).shape == (2, 2)
    assert np.asarray(res.predict(MEXOG[:4])).shape == (4,)
    ml_fit = mm.MixedLM(Y, MEXOG, MGROUPS).fit(reml=False)
    assert ml_fit.method == "ML" and math.isfinite(float(ml_fit.aic)) and math.isfinite(float(ml_fit.bic))


def test_mixedlm_balanced_intercept_is_the_grand_mean():
    res = mm.MixedLM(Y, np.ones((20, 1)), MGROUPS).fit()
    assert abs(float(np.asarray(res.fe_params)[0]) - GRAND_MEAN) < 1e-8


def test_mixedlm_random_slope_shapes():
    res = mm.MixedLM(Y, MEXOG, MGROUPS, exog_re=MEXOG).fit(maxiter=300)
    assert np.asarray(res.cov_re).shape == (2, 2)
    assert np.asarray(res.random_effects).shape == (5, 2)
    assert np.asarray(res.theta_).shape == (3,)


def test_mixedglm_result_reads():
    res = mm.MixedGLM(MBINARY, MEXOG, MGROUPS, family=mm.Binomial()).fit(maxiter=200)
    assert np.asarray(res.params).shape == (2,)
    assert np.asarray(res.random_effects).shape == (5, 1)
    mu = np.asarray(res.fittedvalues)
    assert mu.shape == (20,) and np.all((mu > 0.0) & (mu < 1.0))
    assert res.approximation == "laplace" and math.isfinite(float(res.deviance))
    pois = mm.MixedGLM(MCOUNTS, MEXOG, MGROUPS, family="poisson").fit(maxiter=200)
    assert np.all(np.asarray(pois.fittedvalues) > 0.0)
    assert np.asarray(pois.predict()).shape == (20,)


MIXED_REFUSALS = [
    ("device", lambda: mm.MixedLM(Y, MEXOG, MGROUPS, device="tpu").fit()),
    ("exog_vc", lambda: mm.MixedLM(Y, MEXOG, MGROUPS, exog_vc=np.ones(20)).fit()),
    ("start_params", lambda: mm.MixedLM(Y, MEXOG, MGROUPS).fit(start_params=[0.0, 0.0])),
    ("method", lambda: mm.MixedLM(Y, MEXOG, MGROUPS).fit(method="bfgs")),
    ("niter_sa", lambda: mm.MixedLM(Y, MEXOG, MGROUPS).fit(niter_sa=3)),
    ("pen", lambda: mm.MixedLM(Y, MEXOG, MGROUPS).fit(fe_pen=1.0)),
    ("exog_re", lambda: mm.MixedLM(Y, MEXOG, MGROUPS, exog_re=MEXOG[:5]).fit()),
    ("finite", lambda: mm.MixedLM(np.where(MX > 2.5, np.inf, Y), MEXOG, MGROUPS).fit()),
    ("singular", lambda: mm.MixedLM(Y, np.column_stack([np.ones(20), np.ones(20)]), MGROUPS).fit()),
    ("family", lambda: mm.MixedGLM(MBINARY, MEXOG, MGROUPS).fit()),
    ("endog", lambda: mm.MixedGLM(Y, MEXOG, MGROUPS, family=mm.Binomial()).fit()),
    ("endog", lambda: mm.MixedGLM(MCOUNTS + 0.5, MEXOG, MGROUPS, family=mm.Poisson()).fit()),
    ("device", lambda: mm.MixedGLM(MBINARY, MEXOG, MGROUPS, family="binomial", device="tpu").fit()),
]


@pytest.mark.parametrize("needle,call", MIXED_REFUSALS, ids=["%d-%s" % (i, r[0]) for i, r in enumerate(MIXED_REFUSALS)])
def test_mixed_refusals_name_what_they_refuse(needle, call):
    with pytest.raises(ValueError, match=needle):
        call()
