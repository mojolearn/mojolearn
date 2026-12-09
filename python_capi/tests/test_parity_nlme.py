# SPDX-License-Identifier: Apache-2.0
"""NonlinearMixedEffects at the Python boundary: what the old package's bindings/mojolearn/tests/test_nlme_boundary.py,
test_nlme_gaps2_boundary.py and test_nlme_saem_boundary.py (last at e8b04101e1^) checked there and no current file did
(audit parity-tests E, chunk 5): record admission (lists, float64, input order), the returned objects, their shapes,
types and the identities between them (logLik, AIC, BIC; the shrinkage forms), refusals by name with their exception
class, predict before fit, pickling, the covariance forms and their attributes, the three-compartment models, fixed and
bounded parameters, the parameterizations, the combined error forms, and the SAEM constructor, attributes and refusals.
The numerical cases (exact gradients, recovery, method identities, the fixed-parameter map, SAEM's derivatives and
determinism) are the native checks src/checks/native_tests/nlme_check.mojo, nlme_gaps2_check.mojo and
nlme_saem_check.mojo. No reference answer is computed: NumPy lays out inputs only; `math` states the identities the
old tests asserted. Lists of names and covariate effects go in the C forms the class documents (names joined by the
unit separator U+001F, effects by the record separator U+001E). PARALLEL PLAN: every test is independent and builds
its own estimators (`pytest -n <cores>`)."""
import inspect
import math
import pickle

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

COLUMN = ml.column()
US = "\x1f"
RS = "\x1e"
IDENTICAL = COLUMN["numeric_mode"] != "fast"


def _names(*names):
    return US.join(names)


def _effect(param, column, kind, reference, initial):
    return US.join((param, str(column), kind, repr(float(reference)), repr(float(initial))))


def _design(n_sub=5):
    ids = np.repeat(np.arange(1, n_sub + 1), 5).astype(np.float32)
    t = np.tile(np.array([0, 1, 2, 4, 8], np.float32), n_sub)
    amt = np.where(t == 0, 100, 0).astype(np.float32)
    return ids, t, amt


def _model(**kw):
    args = dict(theta=[2.0, 20.0], omega=[0.09, 0.04], sigma=[0.01], max_iter=5)
    args.update(kw)
    return ml.NonlinearMixedEffects(**args)


def _a(x):
    return np.asarray(x)


# ---- test_nlme_boundary.py ---------------------------------------------------------------------------------------


def test_fit_attributes_shapes_and_types():
    ids, t, amt = _design()
    m = _model()
    dv = m.simulate(ids, t, AMT=amt, seed=1)
    assert _a(dv).shape == ids.shape
    assert np.isnan(_a(dv)[t == 0]).all() and np.isfinite(_a(dv)[t > 0]).all()
    assert m.fit(ids, t, dv, AMT=amt) is m
    assert _a(m.theta_).shape == (2,) and _a(m.theta_).dtype == np.float64
    assert _a(m.omega_).shape == (2, 2)
    assert _a(m.sigma_).shape == (1,)
    assert _a(m.eta_).shape == (5, 2)
    assert _a(m.subject_ids_).tolist() == [1, 2, 3, 4, 5]
    for name in ("pred_", "ipred_", "iwres_", "cwres_"):
        assert _a(getattr(m, name)).shape == ids.shape, name
    assert np.isnan(_a(m.cwres_)[t == 0]).all()
    assert isinstance(m.ofv_, float) and isinstance(m.converged_, bool) and m.n_subjects_ == 5
    assert m.n_observations_ == 20
    # logLik / AIC / BIC as nlmixr2 prints them beside OBJF (p = 5 estimated parameters here)
    m2ll = m.ofv_ + 20 * math.log(2 * math.pi)
    assert all(isinstance(v, float) for v in (m.loglik_, m.aic_, m.bic_))
    assert abs(m.loglik_ - (-0.5 * m2ll)) <= 1e-9
    assert abs(m.aic_ - (m2ll + 2 * 5)) <= 1e-9
    assert abs(m.bic_ - (m2ll + 5 * math.log(20))) <= 1e-9
    assert _a(m.covariance_).shape == (5, 5)
    assert _a(m.predict(ids, t, AMT=amt)).shape == ids.shape


@pytest.mark.skipif(not IDENTICAL, reason="the same bits from two record orders is the identical mode's promise")
def test_lists_float64_and_input_order():
    ids, t, amt = _design()
    dv = np.asarray(_model().simulate(ids, t, AMT=amt, seed=2), np.float64)
    order = np.arange(len(ids))[::-1].copy()
    a = _model().fit(ids.tolist(), t.tolist(), dv.tolist(), AMT=amt.tolist())
    b = _model().fit(ids[order], t[order], dv[order], AMT=amt[order])
    assert _a(a.theta_).tobytes() == _a(b.theta_).tobytes()
    # per-record outputs come back in the caller's record order
    assert np.array_equal(_a(a.ipred_)[order], _a(b.ipred_), equal_nan=True)


def test_simulate_seed():
    ids, t, amt = _design()
    m = _model()
    a, b, c = (_a(m.simulate(ids, t, AMT=amt, seed=s)) for s in (4, 4, 5))
    assert np.array_equal(a, b, equal_nan=True) and not np.array_equal(a, c, equal_nan=True)


@pytest.mark.parametrize("kw, words", [
    (dict(theta=None), "theta"),
    (dict(theta=[2.0]), "theta"),
    (dict(theta=[-1.0, 20.0]), "positive"),
    (dict(model="three_compartment"), "model"),
    (dict(method="imp"), "method"),
    (dict(covariance_matrix="RS"), "covariance_matrix"),
    (dict(device="tpu"), "device"),
    (dict(error="exponential"), "error"),
    (dict(eta="KA"), "KA"),
    (dict(omega=[[0.1, 0.2], [0.2, 0.1]]), "positive definite"),
    (dict(sigma=[0.01, 0.01]), "sigma"),
    (dict(covariates=_effect("CL", 0, "logistic", 70.0, 0.75)), "kind"),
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
        _model(covariates=_effect("CL", 1, "power", 70.0, 0.75)).fit(ids, t, dv, AMT=amt,
                                                                     COV=np.ones((len(ids), 1), np.float32))


def test_predict_before_fit_and_kind():
    ids, t, amt = _design()
    with pytest.raises(ml.NotFittedError):
        _model().predict(ids, t, AMT=amt)
    m = _model()
    m.fit(ids, t, m.simulate(ids, t, AMT=amt, seed=1), AMT=amt)
    with pytest.raises(ValueError, match="kind"):
        m.predict(ids, t, AMT=amt, kind="cwres")
    # a subject not in the fit predicts at eta = 0: its IPRED is its PRED
    new = np.full_like(ids, 99.0)
    assert np.array_equal(_a(m.predict(new, t, AMT=amt)), _a(m.predict(new, t, AMT=amt, kind="pred")))


def test_pickle_round_trip():
    ids, t, amt = _design()
    m = _model()
    m.fit(ids, t, m.simulate(ids, t, AMT=amt, seed=1), AMT=amt)
    r = pickle.loads(pickle.dumps(m))
    assert _a(r.predict(ids, t, AMT=amt)).tobytes() == _a(m.predict(ids, t, AMT=amt)).tobytes()


def test_laplace_and_covariance_forms():
    # method='laplace'; NONMEM's covariance forms (sandwich default, 'R', 'S', nlmixr2's 'r,s')
    ids, t, amt = _design(8)
    dv = _model().simulate(ids, t, AMT=amt, seed=3)
    m = _model(method="laplace", max_iter=20).fit(ids, t, dv, AMT=amt)
    assert math.isfinite(m.ofv_)
    p = _a(m.covariance_).shape[0]
    for form in ("sandwich", "R", "S", "r,s"):
        f = _model(max_iter=20, covariance_matrix=form).fit(ids, t, dv, AMT=amt)
        assert isinstance(f.covariance_message_, str)
        assert _a(f.correlation_).shape == (p, p)
        assert _a(f.covariance_eigenvalues_).shape == (p,)
        assert isinstance(f.condition_number_, float)
        if f.covariance_ok_:
            assert f.covariance_message_ == ""
            assert np.all(np.abs(np.diag(_a(f.correlation_)) - 1.0) <= 1e-8)
            assert np.all(np.diff(_a(f.covariance_eigenvalues_)) >= 0)
        else:
            assert "COVARIANCE STEP ABORTED" in f.covariance_message_
            assert np.isnan(_a(f.theta_se_)).all()
    off = _model(covariance=False).fit(ids, t, dv, AMT=amt)
    assert off.covariance_message_ == "" and np.isnan(_a(off.correlation_)).all()
    # 'r,s' is the sandwich's alias: the same numbers
    a = _model(max_iter=20, covariance_matrix="sandwich").fit(ids, t, dv, AMT=amt)
    b = _model(max_iter=20, covariance_matrix="r,s").fit(ids, t, dv, AMT=amt)
    assert _a(a.covariance_).tobytes() == _a(b.covariance_).tobytes()


def test_three_compartment_models():
    # the three-compartment models (ADVAN11 / ADVAN12), the theta count by model, parameter names in eta=, the
    # unknown-model refusal naming the catalogue
    ids, t, amt = _design()
    th3 = [2.0, 10.0, 3.0, 30.0, 0.5, 50.0]
    m = _model(model="three_compartment", theta=th3, eta=_names("CL", "V1"))
    dv = m.simulate(ids, t, AMT=amt, seed=3)
    assert m.fit(ids, t, dv, AMT=amt) is m
    assert _a(m.theta_).shape == (6,) and _a(m.eta_).shape == (5, 2)
    cmt = np.where(t == 0, 1, 0).astype(np.float32)
    o = _model(model="three_compartment_oral", theta=[1.5] + th3, eta=_names("KA", "Q3"), method="laplace",
               covariance=False)
    dvo = o.simulate(ids, t, AMT=amt, CMT=cmt, seed=4)
    assert _a(o.fit(ids, t, dvo, AMT=amt, CMT=cmt).theta_).shape == (7,)
    s = _model(model="three_compartment", theta=th3, eta=_names("CL", "V1"), method="saem", n_burn=2,
               n_exploratory=10, n_smoothing=5, n_fim_iter=10, n_is_samples=200).fit(ids, t, dv, AMT=amt)
    assert _a(s.theta_).shape == (6,) and np.isfinite(_a(s.theta_)).all()
    with pytest.raises(ValueError, match="theta must have 6 values"):
        _model(model="three_compartment", theta=[2.0, 20.0]).fit(ids, t, dv, AMT=amt)
    with pytest.raises(ValueError, match="not a parameter of this model"):
        _model(model="three_compartment", theta=th3, eta="Q").fit(ids, t, dv, AMT=amt)
    with pytest.raises(ValueError, match="three_compartment_oral"):
        _model(model="four_compartment").fit(ids, t, dv, AMT=amt)


# ---- test_nlme_gaps2_boundary.py ---------------------------------------------------------------------------------


def _design_cov(n_sub=6):
    ids = np.repeat(np.arange(1, n_sub + 1), 5).astype(np.float32)
    t = np.tile(np.array([0, 1, 2, 4, 8], np.float32), n_sub)
    amt = np.where(t == 0, 100, 0).astype(np.float32)
    wt = np.repeat(np.linspace(50, 90, n_sub), 5).astype(np.float32).reshape(-1, 1)
    return ids, t, amt, wt


def _gaps_model(**kw):
    kw.setdefault("max_iter", 8)
    return _model(**kw)


def _gaps_data(**kw):
    ids, t, amt, wt = _design_cov()
    m = _gaps_model(**kw)
    return ids, t, amt, wt, m.simulate(ids, t, AMT=amt, COV=wt, seed=3)


def test_defaults_are_none():
    m = _gaps_model()
    for name in ("theta_bounds", "theta_fixed", "covariate_bounds", "covariate_fixed", "omega_fixed", "sigma_fixed"):
        assert getattr(m, name) is None, name
    assert m.parameterization == "clearance"


def test_fixed_theta_counts_aic_and_gradient():
    ids, t, amt, wt, dv = _gaps_data()
    m = _gaps_model(theta_fixed=[False, True]).fit(ids, t, dv, AMT=amt)
    assert abs(float(_a(m.theta_)[1]) - 20.0) <= 20.0 * 1e-12
    assert math.isnan(float(_a(m.theta_se_)[1]))
    assert _a(m.covariance_eigenvalues_).shape == (4,)
    m2ll = m.ofv_ + m.n_observations_ * math.log(2 * math.pi)
    assert abs(m.aic_ - (m2ll + 2 * 4)) <= 1e-9
    assert _a(m.gradient_).shape == (5,) and float(_a(m.gradient_)[1]) == 0.0


def test_sigma_fixed_and_full_omega_fixed():
    ids, t, amt, wt, dv = _gaps_data()
    m = _gaps_model(omega_fixed=[True, False], sigma_fixed=True).fit(ids, t, dv, AMT=amt)
    assert abs(float(_a(m.omega_)[0, 0]) - 0.09) <= 0.09 * 1e-12
    assert abs(float(_a(m.sigma_)[0]) - 0.01) <= 0.01 * 1e-12
    assert math.isnan(float(_a(m.omega_se_)[0, 0])) and math.isnan(float(_a(m.sigma_se_)[0]))
    full = _gaps_model(omega=np.array([[0.09, 0.01], [0.01, 0.04]]), omega_fixed=True).fit(ids, t, dv, AMT=amt)
    want = [[0.09, 0.01], [0.01, 0.04]]
    got = _a(full.omega_)
    assert all(abs(float(got[i, j]) - want[i][j]) <= want[i][j] * 1e-12 for i in range(2) for j in range(2))


def test_parameterization_fits():
    ids, t, amt, wt, dv = _gaps_data()
    m = _gaps_model(parameterization="rate", theta=[0.1, 20.0], eta=_names("K", "V")).fit(ids, t, dv, AMT=amt)
    assert _a(m.theta_).shape == (2,) and math.isfinite(m.ofv_)
    k = _gaps_model(model="one_compartment_oral", parameterization="rate_clearance", theta=[1.2, 0.1, 2.0],
                    omega=[0.1, 0.1, 0.1])
    assert _a(k.simulate(ids, t, AMT=amt, seed=1)).shape == ids.shape


def test_shrinkage_attributes_shapes_and_types():
    ids, t, amt, wt, dv = _gaps_data()
    m = _gaps_model().fit(ids, t, dv, AMT=amt)
    for name in ("eta_shrinkage_vr_", "ebv_shrinkage_", "ebv_shrinkage_vr_"):
        v = _a(getattr(m, name))
        assert v.shape == (2,) and v.dtype == np.float64, name
    assert isinstance(m.eps_shrinkage_vr_, float)


@pytest.mark.skipif(not IDENTICAL, reason="'combined2' giving the very same fit is an identical-mode equality")
def test_combined_error_forms():
    ids, t, amt, wt, dv = _gaps_data()
    a = _gaps_model(error="combined", sigma=[0.04, 0.01]).fit(ids, t, dv, AMT=amt)
    b = _gaps_model(error="combined2", sigma=[0.04, 0.01]).fit(ids, t, dv, AMT=amt)
    assert a.ofv_ == b.ofv_ and _a(a.theta_).tobytes() == _a(b.theta_).tobytes()  # 'combined2' is the same form
    c = _gaps_model(error="combined1", sigma=[0.04, 0.01]).fit(ids, t, dv, AMT=amt)
    assert _a(c.sigma_).shape == (2,) and math.isfinite(c.ofv_) and c.ofv_ != a.ofv_


_NAN = float("nan")


@pytest.mark.parametrize("kw, error, text", [
    (dict(error="combined3"), ValueError, "'combined1'"),
    (dict(dose_parameters="TLAG"), ValueError, "'ALAG1' and 'F1'"),
    (dict(dose_parameters=_names("F1", "f1")), ValueError, "F1 twice"),
    (dict(dose_parameters="F1"), ValueError, "theta must have 3 values"),
    (dict(parameterization="trans3"), ValueError, "parameterization must be"),
    (dict(parameterization=2), TypeError, "must be a string"),
    (dict(model="two_compartment", theta=[2.0, 10.0, 3.0, 30.0], omega=[0.1, 0.1],
          parameterization="rate_clearance"), ValueError, "one-compartment"),
    (dict(parameterization="rate", eta=_names("CL", "V")), ValueError, "not a parameter of this model (K, V)"),
    (dict(theta_fixed=[True]), ValueError, "2 booleans"),
    (dict(theta_bounds=np.array([[3.0, _NAN], [_NAN, _NAN]])), ValueError, "above its lower bound"),
    (dict(theta_bounds=np.array([[-1.0, _NAN], [_NAN, _NAN]])), ValueError, "at least 0"),
    (dict(theta_bounds=np.array([[5.0, 1.0], [_NAN, _NAN]])), ValueError, "below its upper bound"),
    (dict(omega=np.array([[0.09, 0.01], [0.01, 0.04]]), omega_fixed=[True, False]), ValueError, "fixed whole"),
    (dict(sigma_fixed=[True, True]), ValueError, "1 booleans"),
    (dict(method="saem", theta_fixed=[True, False]), ValueError, "method='saem'"),
])
def test_fixed_bounds_and_form_refusals(kw, error, text):
    ids, t, amt, wt, dv = _gaps_data()
    with pytest.raises(error) as info:
        _gaps_model(**kw).fit(ids, t, dv, AMT=amt)
    assert text in str(info.value)


# ---- test_nlme_saem_boundary.py ----------------------------------------------------------------------------------

_SAEM_DEFAULTS = dict(n_burn=5, n_exploratory=300, n_smoothing=100, exploratory_alpha=0.0, smoothing_alpha=1.0,
                      simulated_annealing=True, n_annealing=None, annealing_factor=0.97, n_chains=1,
                      n_kernel_iter=(2, 2, 2), target_acceptance=0.4, rw_step=0.4, rw_init=0.5, optimization_iter=20,
                      optimization_tol=1e-4, n_fim_iter=200, n_is_samples=5000, is_df=4, seed=23456)


def _saem(**kw):
    args = dict(method="saem", theta=[2.0, 20.0], omega=[0.09, 0.04], sigma=[0.01], n_burn=2, n_exploratory=10,
                n_smoothing=5, n_fim_iter=3, n_is_samples=100, optimization_iter=3)
    args.update(kw)
    return ml.NonlinearMixedEffects(**args)


def _saem_data(m):
    ids, t, amt = _design(6)
    return ids, t, amt, m.simulate(ids, t, AMT=amt, seed=1)


def test_saem_signature_names_and_defaults():
    params = inspect.signature(ml.NonlinearMixedEffects.__init__).parameters
    for name, default in _SAEM_DEFAULTS.items():
        assert name in params, name
        got = params[name].default
        assert (tuple(got) if isinstance(got, (list, tuple)) else got) == default, name
        assert params[name].kind is inspect.Parameter.KEYWORD_ONLY, name


def test_saem_fit_attributes():
    m = _saem()
    ids, t, amt, dv = _saem_data(m)
    assert m.fit(ids, t, dv, AMT=amt) is m
    p = 2 + 2 + 1  # log CL, log V, two OMEGA variances, one SIGMA
    for name in ("ofv_", "ofv_lin_", "loglik_is_", "loglik_lin_"):
        assert isinstance(getattr(m, name), float), name
    assert math.isfinite(m.ofv_) and math.isfinite(m.loglik_is_)
    # loglik_ is the importance-sampling log-likelihood, the same formula and operations
    assert m.loglik_ == m.loglik_is_
    assert abs(m.aic_ - (-2 * m.loglik_ + 2 * p)) <= 1e-9
    assert _a(m.history_).shape == (2 + 10 + 5, p)
    assert _a(m.covariance_).shape == (p, p) and _a(m.covariance_lin_).shape == (p, p)
    assert _a(m.se_lin_).shape == (p,)
    assert isinstance(m.covariance_lin_ok_, bool)
    assert _a(m.cond_mean_eta_).shape == (6, 2) and _a(m.cond_var_eta_).shape == (6, 2)
    assert (_a(m.cond_var_eta_) >= 0).all()
    assert _a(m.eta_).shape == (6, 2)
    assert m.n_iter_ == 17 and m.converged_ is True
    for name in ("pred_", "ipred_", "iwres_", "cwres_"):
        assert _a(getattr(m, name)).shape == ids.shape, name
    assert _a(m.predict(ids, t, AMT=amt)).shape == ids.shape


def test_saem_numerical_m_step_without_covariance():
    # V without a random effect and a combined error: the numerical M-step; two chains; covariance=False
    m = _saem(eta="CL", omega=[0.09], sigma=[0.01, 0.01], error="combined", n_chains=2, covariance=False)
    ids, t, amt, dv = _saem_data(m)
    m.fit(ids, t, dv, AMT=amt)
    assert _a(m.cond_mean_eta_).shape == (6, 1)
    assert np.isnan(_a(m.theta_se_)).all() and np.isnan(_a(m.se_lin_)).all()


@pytest.mark.parametrize("kw, words", [
    (dict(n_chains=0), "n_chains"),
    (dict(n_chains=True), "n_chains"),
    (dict(n_exploratory=2.5), "n_exploratory"),
    (dict(n_exploratory=0, n_smoothing=0), "iteration"),
    (dict(n_kernel_iter=(1, 2)), "n_kernel_iter"),
    (dict(n_kernel_iter=(0, 0, 0)), "n_kernel_iter"),
    (dict(target_acceptance=1.5), "target_acceptance"),
    (dict(smoothing_alpha=0.0), "smoothing_alpha"),
    (dict(annealing_factor=1.5), "annealing_factor"),
    (dict(rw_init=0.0), "rw_init"),
    (dict(is_df=0), "is_df"),
    (dict(n_is_samples=0), "n_is_samples"),
    (dict(n_fim_iter=0), "n_fim_iter"),
    (dict(seed=-1), "seed"),
    (dict(method="imp"), "saem"),
])
def test_saem_refusals_by_name(kw, words):
    ids, t, amt = _design(6)
    dv = np.where(t > 0, 1.0, np.nan).astype(np.float32)
    with pytest.raises((ValueError, TypeError), match=words):
        _saem(**kw).fit(ids, t, dv, AMT=amt)


def test_focei_ignores_the_saem_settings():
    # the SAEM settings are read only for method='saem': a FOCEI fit with an out-of-range SAEM value still runs
    ids, t, amt = _design(6)
    m = ml.NonlinearMixedEffects(theta=[2.0, 20.0], omega=[0.09, 0.04], sigma=[0.01], max_iter=3, n_chains=0)
    dv = m.simulate(ids, t, AMT=amt, seed=1)
    assert m.fit(ids, t, dv, AMT=amt) is m
    assert not hasattr(m, "history_")
