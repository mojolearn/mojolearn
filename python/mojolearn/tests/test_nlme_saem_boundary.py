# SPDX-License-Identifier: Apache-2.0
"""The public boundary of `NonlinearMixedEffects(method='saem')` (lane saem-1, 2026-11-29): the constructor's SAEM
parameters and their defaults, admission and refusals by name, the fitted attributes SAEM adds and their shapes,
determinism of the seed, predict after a SAEM fit. The numerical cases (exact complete-data derivatives, recovery of
known parameters, agreement with FOCEI, device == host) live in checks/native_tests/nlme_saem_check.mojo and
nlme_saem_device_check.mojo. NOT RUN by the lane (lanes do not run tests)."""
import inspect

import numpy as np
import pytest

import mojolearn as ml

_SAEM_DEFAULTS = dict(n_burn=5, n_exploratory=300, n_smoothing=100, exploratory_alpha=0.0, smoothing_alpha=1.0,
                      simulated_annealing=True, n_annealing=None, annealing_factor=0.97, n_chains=1,
                      n_kernel_iter=(2, 2, 2), target_acceptance=0.4, rw_step=0.4, rw_init=0.5, optimization_iter=20,
                      optimization_tol=1e-4, n_fim_iter=200, n_is_samples=5000, is_df=4, seed=23456)


def _design(n_sub=6):
    ids = np.repeat(np.arange(1, n_sub + 1), 5).astype(np.float32)
    t = np.tile(np.array([0, 1, 2, 4, 8], np.float32), n_sub)
    amt = np.where(t == 0, 100, 0).astype(np.float32)
    return ids, t, amt


def _saem(**kw):
    args = dict(method="saem", theta=[2.0, 20.0], omega=[0.09, 0.04], sigma=[0.01], n_burn=2, n_exploratory=10,
                n_smoothing=5, n_fim_iter=3, n_is_samples=100, optimization_iter=3)
    args.update(kw)
    return ml.NonlinearMixedEffects(**args)


def _data(m):
    ids, t, amt = _design()
    return ids, t, amt, m.simulate(ids, t, AMT=amt, seed=1)


def test_signature_names_and_defaults():
    params = inspect.signature(ml.NonlinearMixedEffects.__init__).parameters
    for name, default in _SAEM_DEFAULTS.items():
        assert name in params, name
        assert params[name].default == default, name
        assert params[name].kind is inspect.Parameter.KEYWORD_ONLY, name


def test_saem_fit_attributes():
    m = _saem()
    ids, t, amt, dv = _data(m)
    assert m.fit(ids, t, dv, AMT=amt) is m
    p = 2 + 2 + 1  # log CL, log V, two OMEGA variances, one SIGMA
    for name in ("ofv_", "ofv_lin_", "loglik_is_", "loglik_lin_"):
        assert isinstance(getattr(m, name), float), name
    assert np.isfinite(m.ofv_) and np.isfinite(m.loglik_is_)
    # lane pmx-e2e-1: loglik_ is the importance-sampling log-likelihood, the same formula and operations
    assert m.loglik_ == m.loglik_is_
    assert np.isclose(m.aic_, -2 * m.loglik_ + 2 * p, rtol=0, atol=1e-9)
    assert np.asarray(m.history_).shape == (2 + 10 + 5, p)
    assert np.asarray(m.covariance_).shape == (p, p) and np.asarray(m.covariance_lin_).shape == (p, p)
    assert np.asarray(m.se_lin_).shape == (p,)
    assert isinstance(m.covariance_lin_ok_, bool)
    assert np.asarray(m.cond_mean_eta_).shape == (6, 2) and np.asarray(m.cond_var_eta_).shape == (6, 2)
    assert (np.asarray(m.cond_var_eta_) >= 0).all()
    assert np.asarray(m.eta_).shape == (6, 2)
    assert m.n_iter_ == 17 and m.converged_ is True
    for name in ("pred_", "ipred_", "iwres_", "cwres_"):
        assert np.asarray(getattr(m, name)).shape == ids.shape, name
    assert np.asarray(m.predict(ids, t, AMT=amt)).shape == ids.shape


def test_saem_seed_determinism():
    m = _saem()
    ids, t, amt, dv = _data(m)
    a = _saem().fit(ids, t, dv, AMT=amt)
    b = _saem().fit(ids, t, dv, AMT=amt)
    c = _saem(seed=7).fit(ids, t, dv, AMT=amt)
    assert np.asarray(a.theta_).tobytes() == np.asarray(b.theta_).tobytes() and a.ofv_ == b.ofv_
    assert np.asarray(a.history_).tobytes() != np.asarray(c.history_).tobytes()


def test_saem_numerical_m_step_and_chains():
    # V without a random effect and a combined error: the numerical M-step; two chains
    m = _saem(eta=["CL"], omega=[0.09], sigma=[0.01, 0.01], error="combined", n_chains=2, covariance=False)
    ids, t, amt, dv = _data(m)
    m.fit(ids, t, dv, AMT=amt)
    assert np.asarray(m.cond_mean_eta_).shape == (6, 1)
    assert np.isnan(np.asarray(m.theta_se_)).all() and np.isnan(np.asarray(m.se_lin_)).all()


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
])
def test_saem_refusals_by_name(kw, words):
    ids, t, amt = _design()
    dv = np.where(t > 0, 1.0, np.nan).astype(np.float32)
    with pytest.raises((ValueError, TypeError), match=words):
        _saem(**kw).fit(ids, t, dv, AMT=amt)


def test_unknown_method_names_saem():
    ids, t, amt = _design()
    dv = np.where(t > 0, 1.0, np.nan).astype(np.float32)
    with pytest.raises(ValueError, match="saem"):
        ml.NonlinearMixedEffects(method="imp", theta=[2.0, 20.0], omega=[0.09, 0.04], sigma=[0.01]).fit(
            ids, t, dv, AMT=amt)


def test_focei_ignores_the_saem_settings():
    # the SAEM settings are read only for method='saem': a FOCEI fit with an out-of-range SAEM value still runs
    ids, t, amt = _design()
    m = ml.NonlinearMixedEffects(theta=[2.0, 20.0], omega=[0.09, 0.04], sigma=[0.01], max_iter=3, n_chains=0)
    dv = m.simulate(ids, t, AMT=amt, seed=1)
    assert m.fit(ids, t, dv, AMT=amt) is m
    assert not hasattr(m, "history_")
