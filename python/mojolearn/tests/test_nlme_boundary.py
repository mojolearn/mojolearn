# SPDX-License-Identifier: Apache-2.0
"""The public boundary of the population nonlinear mixed-effects estimator (lane nlme-1, 2026-11-29):
`mojolearn.NonlinearMixedEffects`. Record admission (lists, float64, missing optional columns), refusals by name,
returned objects and their shapes, the fitted attributes, predict before fit, the seed of simulate; lane nlme-2:
the covariance forms and their attributes, device=; lane laplace-defer-1: method='laplace' refused by name (deferred,
built only with -D MOJOLEARN_NLME_LAPLACE; docs/plans/NLME_LAPLACE_DEFERRED_2026-11-30.md). The numerical
cases (closed forms, exact gradients, recovery of known parameters, method identities) live in
checks/native_tests/nlme_check.mojo and nlme_device_check.mojo. NOT RUN by the lane (lanes do not run tests)."""
import pickle

import numpy as np
import pytest

import mojolearn as ml


def _design(n_sub=5):
    ids = np.repeat(np.arange(1, n_sub + 1), 5).astype(np.float32)
    t = np.tile(np.array([0, 1, 2, 4, 8], np.float32), n_sub)
    amt = np.where(t == 0, 100, 0).astype(np.float32)
    return ids, t, amt


def _model(**kw):
    args = dict(theta=[2.0, 20.0], omega=[0.09, 0.04], sigma=[0.01], max_iter=5)
    args.update(kw)
    return ml.NonlinearMixedEffects(**args)


def test_one_native_call_per_method():
    import inspect
    from mojolearn import pharmacometrics  # lane pkpd-unify-1: the one home (was mojolearn.nlme)
    for name in ("__init__", "fit", "predict", "simulate"):
        src = inspect.getsource(getattr(pharmacometrics.NonlinearMixedEffects, name))
        body = [ln for ln in src.splitlines() if ln.strip().startswith("return ")]
        assert len(body) == 1 and "_NLME(" in body[0], name


def test_fit_attributes_shapes_and_types():
    ids, t, amt = _design()
    m = _model()
    dv = m.simulate(ids, t, AMT=amt, seed=1)
    assert np.asarray(dv).shape == ids.shape
    assert np.isnan(np.asarray(dv)[t == 0]).all() and np.isfinite(np.asarray(dv)[t > 0]).all()
    assert m.fit(ids, t, dv, AMT=amt) is m
    assert np.asarray(m.theta_).shape == (2,) and np.asarray(m.theta_).dtype == np.float64
    assert np.asarray(m.omega_).shape == (2, 2)
    assert np.asarray(m.sigma_).shape == (1,)
    assert np.asarray(m.eta_).shape == (5, 2)
    assert np.asarray(m.subject_ids_).tolist() == [1, 2, 3, 4, 5]
    for name in ("pred_", "ipred_", "iwres_", "cwres_"):
        assert np.asarray(getattr(m, name)).shape == ids.shape, name
    assert np.isnan(np.asarray(m.cwres_)[t == 0]).all()
    assert isinstance(m.ofv_, float) and isinstance(m.converged_, bool) and m.n_subjects_ == 5
    assert m.n_observations_ == 20
    # lane pmx-e2e-1: logLik / AIC / BIC as nlmixr2 prints them beside OBJF (p = 5 estimated parameters here)
    m2ll = m.ofv_ + 20 * np.log(2 * np.pi)
    assert all(isinstance(v, float) for v in (m.loglik_, m.aic_, m.bic_))
    assert np.isclose(m.loglik_, -0.5 * m2ll, rtol=0, atol=1e-9)
    assert np.isclose(m.aic_, m2ll + 2 * 5, rtol=0, atol=1e-9)
    assert np.isclose(m.bic_, m2ll + 5 * np.log(20), rtol=0, atol=1e-9)
    assert np.asarray(m.covariance_).shape == (5, 5)
    assert np.asarray(m.predict(ids, t, AMT=amt)).shape == ids.shape


def test_lists_float64_and_input_order():
    ids, t, amt = _design()
    m = _model()
    dv = np.asarray(m.simulate(ids, t, AMT=amt, seed=2), np.float64)
    order = np.arange(len(ids))[::-1]
    a = _model().fit(ids.tolist(), t.tolist(), dv.tolist(), AMT=amt.tolist())
    b = _model().fit(ids[order], t[order], dv[order], AMT=amt[order])
    assert np.asarray(a.theta_).tobytes() == np.asarray(b.theta_).tobytes()
    # per-record outputs come back in the caller's record order
    assert np.array_equal(np.asarray(a.ipred_)[order], np.asarray(b.ipred_), equal_nan=True)


def test_simulate_seed():
    ids, t, amt = _design()
    m = _model()
    a, b, c = (np.asarray(m.simulate(ids, t, AMT=amt, seed=s)) for s in (4, 4, 5))
    assert np.array_equal(a, b, equal_nan=True) and not np.array_equal(a, c, equal_nan=True)


@pytest.mark.parametrize("kw, words", [
    (dict(theta=None), "theta"),
    (dict(theta=[2.0]), "theta"),
    (dict(theta=[-1.0, 20.0]), "positive"),
    (dict(model="three_compartment"), "model"),
    (dict(method="imp"), "method"),  # merge-wave-5: 'saem' is a method now (lane saem-1)
    (dict(covariance_matrix="RS"), "covariance_matrix"),
    (dict(device="tpu"), "device"),
    (dict(error="exponential"), "error"),
    (dict(eta=["KA"]), "KA"),
    (dict(omega=[[0.1, 0.2], [0.2, 0.1]]), "positive definite"),
    (dict(sigma=[0.01, 0.01]), "sigma"),
    (dict(covariates=[("CL", 0, "logistic", 70.0, 0.75)]), "kind"),
])
def test_refusals_by_name(kw, words):
    ids, t, amt = _design()
    dv = np.where(t > 0, 1.0, np.nan).astype(np.float32)
    with pytest.raises((ValueError, TypeError), match=words):
        _model(**kw).fit(ids, t, dv, AMT=amt, COV=np.ones((len(ids), 1), np.float32))


def test_record_refusals():
    ids, t, amt = _design()
    dv = np.where(t > 0, 1.0, np.nan).astype(np.float32)
    rate = np.where(t == 0, -1.0, 0.0).astype(np.float32)
    with pytest.raises(ValueError, match="modelled"):
        _model().fit(ids, t, dv, AMT=amt, RATE=rate)
    with pytest.raises(ValueError, match="DV"):
        _model().fit(ids, t, np.full(len(ids), np.nan, np.float32), AMT=amt)
    with pytest.raises(ValueError, match="TIME"):
        _model().fit(ids, t[:-1], dv, AMT=amt)
    with pytest.raises(ValueError, match="COV"):
        _model(covariates=[("CL", 1, "power", 70.0, 0.75)]).fit(ids, t, dv, AMT=amt,
                                                                COV=np.ones((len(ids), 1), np.float32))


def test_predict_before_fit_and_kind():
    from mojolearn.exceptions import NotFittedError
    ids, t, amt = _design()
    with pytest.raises(NotFittedError):
        _model().predict(ids, t, AMT=amt)
    m = _model()
    m.fit(ids, t, m.simulate(ids, t, AMT=amt, seed=1), AMT=amt)
    with pytest.raises(ValueError, match="kind"):
        m.predict(ids, t, AMT=amt, kind="cwres")
    # a subject not in the fit predicts at eta = 0: its IPRED is its PRED
    new = np.full_like(ids, 99.0)
    assert np.array_equal(np.asarray(m.predict(new, t, AMT=amt)), np.asarray(m.predict(new, t, AMT=amt, kind="pred")))


def test_pickle_round_trip():
    ids, t, amt = _design()
    m = _model()
    m.fit(ids, t, m.simulate(ids, t, AMT=amt, seed=1), AMT=amt)
    r = pickle.loads(pickle.dumps(m))
    assert np.asarray(r.predict(ids, t, AMT=amt)).tobytes() == np.asarray(m.predict(ids, t, AMT=amt)).tobytes()


def test_laplace_refused_by_name():
    # lane laplace-defer-1 (2026-11-30): Laplace is deferred (nlme/layout.mojo NLME_LAPLACE_BUILT); the door refuses
    # method='laplace' by name on every column, before any record is read
    ids, t, amt = _design()
    dv = _model().simulate(ids, t, AMT=amt, seed=3)
    for device in (None, "cpu"):
        with pytest.raises(ValueError, match="method='laplace' is not available in this release; use 'focei'"):
            _model(method="laplace", device=device).fit(ids, t, dv, AMT=amt)


def test_covariance_forms():
    # lane nlme-2: NONMEM's covariance forms (sandwich default, 'R', 'S', nlmixr2's 'r,s')
    ids, t, amt = _design(8)
    dv = _model().simulate(ids, t, AMT=amt, seed=3)
    m = _model(max_iter=20).fit(ids, t, dv, AMT=amt)
    assert np.isfinite(m.ofv_)
    p = np.asarray(m.covariance_).shape[0]
    for form in ("sandwich", "R", "S", "r,s"):
        f = _model(max_iter=20, covariance_matrix=form).fit(ids, t, dv, AMT=amt)
        assert isinstance(f.covariance_message_, str)
        assert np.asarray(f.correlation_).shape == (p, p)
        assert np.asarray(f.covariance_eigenvalues_).shape == (p,)
        assert isinstance(f.condition_number_, float)
        if f.covariance_ok_:
            assert f.covariance_message_ == ""
            assert np.allclose(np.diag(np.asarray(f.correlation_)), 1.0)
            assert np.all(np.diff(np.asarray(f.covariance_eigenvalues_)) >= 0)
        else:
            assert "COVARIANCE STEP ABORTED" in f.covariance_message_
            assert np.isnan(np.asarray(f.theta_se_)).all()
    off = _model(covariance=False).fit(ids, t, dv, AMT=amt)
    assert off.covariance_message_ == "" and np.isnan(np.asarray(off.correlation_)).all()
    # 'r,s' is the sandwich's alias: the same numbers
    a = _model(max_iter=20, covariance_matrix="sandwich").fit(ids, t, dv, AMT=amt)
    b = _model(max_iter=20, covariance_matrix="r,s").fit(ids, t, dv, AMT=amt)
    assert np.asarray(a.covariance_).tobytes() == np.asarray(b.covariance_).tobytes()


def test_device_parameter():
    # lane nlme-2: device=None / 'cpu' / 'gpu'; the CPU and the installation's device give the same bits
    ids, t, amt = _design()
    dv = _model().simulate(ids, t, AMT=amt, seed=1)
    a = _model().fit(ids, t, dv, AMT=amt)
    c = _model(device="cpu").fit(ids, t, dv, AMT=amt)
    assert np.asarray(a.theta_).tobytes() == np.asarray(c.theta_).tobytes()
    assert np.asarray(a.ipred_).tobytes() == np.asarray(c.ipred_).tobytes()
    assert np.asarray(_model(device="cpu").simulate(ids, t, AMT=amt, seed=1)).tobytes() == np.asarray(dv).tobytes()
    assert np.asarray(c.predict(ids, t, AMT=amt)).tobytes() == np.asarray(a.predict(ids, t, AMT=amt)).tobytes()
    from mojolearn import _backend
    if _backend.binding("_mojolearn_nlme", "identical").nlme_vendor() == "cpu":
        with pytest.raises(ValueError, match="device='gpu'"):
            _model(device="gpu").fit(ids, t, dv, AMT=amt)
    else:
        g = _model(device="gpu").fit(ids, t, dv, AMT=amt)
        assert np.asarray(g.theta_).tobytes() == np.asarray(a.theta_).tobytes()


def test_three_compartment_models():
    # lane pmx-gaps-1: the three-compartment models (NONMEM ADVAN11 / ADVAN12 names), the theta count by model,
    # parameter names in eta=, the 30-parameter refusal, and the same bits on the CPU and the installation's device
    ids, t, amt = _design()
    th3 = [2.0, 10.0, 3.0, 30.0, 0.5, 50.0]
    m = _model(model="three_compartment", theta=th3, eta=["CL", "V1"])
    dv = m.simulate(ids, t, AMT=amt, seed=3)
    assert m.fit(ids, t, dv, AMT=amt) is m
    assert np.asarray(m.theta_).shape == (6,) and np.asarray(m.eta_).shape == (5, 2)
    c = _model(model="three_compartment", theta=th3, eta=["CL", "V1"], device="cpu").fit(ids, t, dv, AMT=amt)
    assert np.asarray(c.theta_).tobytes() == np.asarray(m.theta_).tobytes()
    cmt = np.where(t == 0, 1, 0).astype(np.float32)
    o = _model(model="three_compartment_oral", theta=[1.5] + th3, eta=["KA", "Q3"], method="focei", covariance=False)
    dvo = o.simulate(ids, t, AMT=amt, CMT=cmt, seed=4)
    assert np.asarray(o.fit(ids, t, dvo, AMT=amt, CMT=cmt).theta_).shape == (7,)
    s = _model(model="three_compartment", theta=th3, eta=["CL", "V1"], method="saem", n_burn=2, n_exploratory=10,
               n_smoothing=5, n_fim_iter=10, n_is_samples=200).fit(ids, t, dv, AMT=amt)
    assert np.asarray(s.theta_).shape == (6,) and np.isfinite(np.asarray(s.theta_)).all()
    with pytest.raises(ValueError, match="theta must have 6 values"):
        _model(model="three_compartment", theta=[2.0, 20.0]).fit(ids, t, dv, AMT=amt)
    with pytest.raises(ValueError, match="not a parameter of this model"):
        _model(model="three_compartment", theta=th3, eta=["Q"]).fit(ids, t, dv, AMT=amt)
    with pytest.raises(ValueError, match="three_compartment_oral"):
        _model(model="four_compartment").fit(ids, t, dv, AMT=amt)
    full = np.eye(5) * 0.1
    covs = [(p, 0, "exponential", 60.0, 0.0) for p in ("KA", "CL", "V1", "Q2", "V2", "Q3", "V3", "CL")]
    with pytest.raises(ValueError, match="at most 30"):
        _model(model="three_compartment_oral", theta=[1.5] + th3, eta=["KA", "CL", "V1", "Q2", "V2"], omega=full,
               sigma=[0.01, 0.01], error="combined", covariates=covs).fit(ids, t, dv, AMT=amt,
                                                                           COV=np.full((ids.size, 1), 60.0, np.float32))
