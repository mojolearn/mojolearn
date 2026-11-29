# SPDX-License-Identifier: Apache-2.0
"""The public boundary of what lane pmx-gaps-2 (2026-11-29) added to `mojolearn.NonlinearMixedEffects`: THETA bounds
and fixed parameters (theta_bounds, theta_fixed, covariate_bounds, covariate_fixed, omega_fixed, sigma_fixed): their
admission, refusals by name and the fitted attributes they change. The numerical cases live in
checks/native_tests/nlme_gaps2_check.mojo. NOT RUN by the lane (lanes do not run tests)."""
import numpy as np
import pytest

import mojolearn as ml


def _design(n_sub=6):
    ids = np.repeat(np.arange(1, n_sub + 1), 5).astype(np.float32)
    t = np.tile(np.array([0, 1, 2, 4, 8], np.float32), n_sub)
    amt = np.where(t == 0, 100, 0).astype(np.float32)
    wt = np.repeat(np.linspace(50, 90, n_sub), 5).astype(np.float32).reshape(-1, 1)
    return ids, t, amt, wt


def _model(**kw):
    args = dict(theta=[2.0, 20.0], omega=[0.09, 0.04], sigma=[0.01], max_iter=8)
    args.update(kw)
    return ml.NonlinearMixedEffects(**args)


def _data(**kw):
    ids, t, amt, wt = _design()
    m = _model(**kw)
    return ids, t, amt, wt, m.simulate(ids, t, AMT=amt, COV=wt, seed=3)


def test_defaults_are_none():
    m = _model()
    for name in ("theta_bounds", "theta_fixed", "covariate_bounds", "covariate_fixed", "omega_fixed", "sigma_fixed"):
        assert getattr(m, name) is None, name


def test_fixed_theta_held_with_nan_se_and_counts():
    ids, t, amt, wt, dv = _data()
    m = _model(theta_fixed=[False, True]).fit(ids, t, dv, AMT=amt)
    assert m.theta_[1] == pytest.approx(20.0, rel=1e-12, abs=0)
    assert np.isnan(m.theta_se_[1])
    assert np.asarray(m.covariance_eigenvalues_).shape == (4,)
    m2ll = m.ofv_ + m.n_observations_ * np.log(2 * np.pi)
    assert np.isclose(m.aic_, m2ll + 2 * 4, rtol=0, atol=1e-9)
    assert np.asarray(m.gradient_).shape == (5,) and m.gradient_[1] == 0.0


def test_fixed_allometric_exponent():
    ids, t, amt, wt, dv = _data(covariates=[("CL", 0, "power", 70.0, 0.75)])
    m = _model(covariates=[("CL", 0, "power", 70.0, 0.75)], covariate_fixed=[True]).fit(ids, t, dv, AMT=amt, COV=wt)
    assert m.covariate_theta_[0] == 0.75 and np.isnan(m.covariate_theta_se_[0])


def test_bounds_hold_the_estimate():
    ids, t, amt, wt, dv = _data()
    m = _model(theta=[2.0, 15.0], theta_bounds=[None, (None, 16.0)]).fit(ids, t, dv, AMT=amt)
    assert 0.0 < m.theta_[1] < 16.0


def test_omega_and_sigma_fixed():
    ids, t, amt, wt, dv = _data()
    m = _model(omega_fixed=[True, False], sigma_fixed=True).fit(ids, t, dv, AMT=amt)
    assert m.omega_[0, 0] == pytest.approx(0.09, rel=1e-12, abs=0)
    assert m.sigma_[0] == pytest.approx(0.01, rel=1e-12, abs=0)
    assert np.isnan(m.omega_se_[0, 0]) and np.isnan(m.sigma_se_[0])
    full = _model(omega=[[0.09, 0.01], [0.01, 0.04]], omega_fixed=True).fit(ids, t, dv, AMT=amt)
    assert np.allclose(full.omega_, [[0.09, 0.01], [0.01, 0.04]], rtol=1e-12, atol=0)


def test_parameterization_names_and_fit():
    ids, t, amt, wt, dv = _data()
    assert _model().parameterization == "clearance"
    m = _model(parameterization="rate", theta=[0.1, 20.0], eta=["K", "V"]).fit(ids, t, dv, AMT=amt)
    assert np.asarray(m.theta_).shape == (2,) and np.isfinite(m.ofv_)
    # the same model as (CL, V) at K = CL / V: the same predictions at the initial estimates
    a = _model(theta=[2.0, 20.0], eta=["CL"], omega=[0.09])
    b = _model(parameterization="rate", theta=[0.1, 20.0], eta=["K"], omega=[0.09])
    pa = a.simulate(ids, t, AMT=amt, seed=5)
    pb = b.simulate(ids, t, AMT=amt, seed=5)
    assert np.allclose(pa[t > 0], pb[t > 0], rtol=1e-5, atol=0)
    k = _model(model="one_compartment_oral", parameterization="rate_clearance", theta=[1.2, 0.1, 2.0],
               omega=[0.1, 0.1, 0.1])
    assert np.asarray(k.simulate(ids, t, AMT=amt, seed=1)).shape == ids.shape


def test_shrinkage_forms():
    ids, t, amt, wt, dv = _data()
    m = _model().fit(ids, t, dv, AMT=amt)
    for name in ("eta_shrinkage_vr_", "ebv_shrinkage_", "ebv_shrinkage_vr_"):
        v = np.asarray(getattr(m, name))
        assert v.shape == (2,) and v.dtype == np.float64, name
    assert isinstance(m.eps_shrinkage_vr_, float)
    assert np.allclose(m.eta_shrinkage_vr_, 1 - (1 - np.asarray(m.eta_shrinkage_)) ** 2, rtol=0, atol=1e-12)
    assert np.allclose(m.ebv_shrinkage_, 1 - np.sqrt(1 - np.asarray(m.ebv_shrinkage_vr_)), rtol=0, atol=1e-12)


def test_combined_error_forms():
    ids, t, amt, wt, dv = _data()
    a = _model(error="combined", sigma=[0.04, 0.01]).fit(ids, t, dv, AMT=amt)
    b = _model(error="combined2", sigma=[0.04, 0.01]).fit(ids, t, dv, AMT=amt)
    assert a.ofv_ == b.ofv_ and np.array_equal(a.theta_, b.theta_)  # 'combined2' is the same form
    c = _model(error="combined1", sigma=[0.04, 0.01]).fit(ids, t, dv, AMT=amt)
    assert np.asarray(c.sigma_).shape == (2,) and np.isfinite(c.ofv_) and c.ofv_ != a.ofv_


def test_dose_parameters():
    ids, t, amt, wt, dv = _data()
    m = _model(model="one_compartment_oral", theta=[1.2, 2.0, 20.0, 0.3, 0.8], omega=[0.09, 0.04],
               eta=["CL", "ALAG1"], dose_parameters=["ALAG1", "F1"], theta_bounds=[None, None, None, None, (0, 1)])
    sim = m.simulate(ids, t, AMT=amt, CMT=np.where(amt > 0, 1, 0).astype(np.float32), seed=2)
    assert np.isnan(sim[t == 0]).all() and np.isfinite(sim[t > 0]).all()
    m.fit(ids, t, sim, AMT=amt, CMT=np.where(amt > 0, 1, 0).astype(np.float32))
    assert np.asarray(m.theta_).shape == (5,) and 0.0 < m.theta_[4] < 1.0
    with pytest.raises(ValueError, match="bolus without SS"):
        _model(model="one_compartment_oral", theta=[1.2, 2.0, 20.0, 0.8], omega=[0.09, 0.04], eta=["CL", "V"],
               dose_parameters=["F1"]).fit(ids, t, sim, AMT=amt, RATE=np.where(amt > 0, 50, 0).astype(np.float32))


@pytest.mark.parametrize("kw, error, text", [
    (dict(error="combined3"), ValueError, "'combined1'"),
    (dict(dose_parameters="ALAG1"), TypeError, "sequence of names"),
    (dict(dose_parameters=["TLAG"]), ValueError, "'ALAG1' and 'F1'"),
    (dict(dose_parameters=["F1", "f1"]), ValueError, "F1 twice"),
    (dict(dose_parameters=["F1"]), ValueError, "theta must have 3 values"),
    (dict(parameterization="trans3"), ValueError, "parameterization must be"),
    (dict(parameterization=2), TypeError, "must be a string"),
    (dict(model="two_compartment", theta=[2.0, 10.0, 3.0, 30.0], omega=[0.1, 0.1],
          parameterization="rate_clearance"), ValueError, "one-compartment"),
    (dict(parameterization="rate", eta=["CL", "V"]), ValueError, "not a parameter of this model (K, V)"),
    (dict(theta_fixed=[True]), ValueError, "2 booleans"),
    (dict(theta_fixed="CL"), TypeError, "booleans"),
    (dict(theta_fixed=[1, 0]), TypeError, "True or False"),
    (dict(theta_bounds=[(0, 1, 2), None]), ValueError, "(lower, upper) pair"),
    (dict(theta_bounds=[(3.0, None), None]), ValueError, "above its lower bound"),
    (dict(theta_bounds=[(-1.0, None), None]), ValueError, "at least 0"),
    (dict(theta_bounds=[(5.0, 1.0), None]), ValueError, "below its upper bound"),
    (dict(omega=[[0.09, 0.01], [0.01, 0.04]], omega_fixed=[True, False]), ValueError, "fixed whole"),
    (dict(sigma_fixed=[True, True]), ValueError, "1 booleans"),
    (dict(method="saem", theta_fixed=[True, False]), ValueError, "method='saem'"),
])
def test_refusals(kw, error, text):
    ids, t, amt, wt, dv = _data()
    with pytest.raises(error, match=None) as info:
        _model(**kw).fit(ids, t, dv, AMT=amt)
    assert text in str(info.value)
