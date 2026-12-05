# SPDX-License-Identifier: Apache-2.0
"""mojolearn.survx.RandomSurvivalForest at the Python API boundary (lane nf-portfolio-rsf, 2026-12-01): what fit and the
predictions admit, refuse and return. The numerical checks are native (survx/checks/rsf_suite.mojo); the comparison
with scikit-survival is run outside the package (no such dependency here)."""
import numpy as np
import pytest

import mojolearn
from mojolearn._survx_rsf import RandomSurvivalForest


def _data(n=80, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 3)).astype(np.float32)
    y = np.zeros(n, dtype=[("event", "?"), ("time", "<f8")])
    y["time"] = np.round(1.0 + 9.0 * rng.random(n) / (1.5 + X[:, 0]), 1).clip(0.1)
    y["event"] = rng.random(n) < 0.7
    return X, y


def _a(x):
    return np.asarray(x)


def test_fit_predict_shapes_and_types():
    X, y = _data()
    rsf = RandomSurvivalForest(n_estimators=5, max_depth=4, n_bins=16, random_state=1).fit(X, y)
    assert rsf.n_features_in_ == 3
    times = _a(rsf.unique_times_)
    assert times.dtype == np.float32 and np.all(np.diff(times) > 0)
    np.testing.assert_array_equal(times, np.unique(y["time"][y["event"]]).astype(np.float32))
    chf = rsf.predict_cumulative_hazard_function(X[:7])
    surv = rsf.predict_survival_function(X[:7])
    risk = rsf.predict(X[:7])
    assert isinstance(chf, mojolearn.Array) and chf.shape == (7, len(times))
    assert surv.shape == (7, len(times)) and risk.shape == (7,)
    s = _a(surv)
    assert np.all((s >= 0) & (s <= 1)) and np.all(np.diff(s, axis=1) <= 0)
    np.testing.assert_allclose(_a(risk), _a(chf).sum(axis=1), rtol=1e-4)


def test_refit_is_reproducible_and_cpu_matches():
    X, y = _data()
    a = RandomSurvivalForest(n_estimators=4, n_bins=16, random_state=3).fit(X, y)
    b = RandomSurvivalForest(n_estimators=4, n_bins=16, random_state=3).fit(X, y)
    assert _a(a.predict(X)).tobytes() == _a(b.predict(X)).tobytes()
    c = RandomSurvivalForest(n_estimators=4, n_bins=16, random_state=3, device="cpu").fit(X, y)
    assert _a(a.predict(X)).tobytes() == _a(c.predict(X)).tobytes()
    assert a.digest_ == c.digest_


def test_resident_model_follows_refit_and_copies():
    # lane care-2-trees (2026-12-02): the device image keeps the fitted model resident between predictions; a
    # repeated call, a refit with other settings and a copy (its own record) each predict what a fresh model does
    import copy
    X, y = _data()
    a = RandomSurvivalForest(n_estimators=4, n_bins=16, random_state=3).fit(X, y)
    first = _a(a.predict_survival_function(X)).tobytes()
    assert _a(a.predict_survival_function(X)).tobytes() == first
    a.set_params(random_state=5).fit(X, y)
    fresh = RandomSurvivalForest(n_estimators=4, n_bins=16, random_state=5).fit(X, y)
    assert _a(a.predict(X)).tobytes() == _a(fresh.predict(X)).tobytes()
    b = copy.copy(a)
    assert _a(b.predict(X)).tobytes() == _a(a.predict(X)).tobytes()
    del a
    assert _a(b.predict(X)).tobytes() == _a(fresh.predict(X)).tobytes()


def test_params_roundtrip():
    rsf = RandomSurvivalForest(n_estimators=3, min_samples_leaf=4)
    params = rsf.get_params()
    assert params["n_estimators"] == 3 and params["min_samples_leaf"] == 4 and params["max_features"] == "sqrt"
    rsf.set_params(max_depth=3)
    assert rsf.max_depth == 3
    with pytest.raises(ValueError):
        rsf.set_params(nonsense=1)


@pytest.mark.parametrize("kwargs", [
    dict(n_estimators=0), dict(min_samples_split=1), dict(min_samples_leaf=0), dict(n_bins=1),
    dict(max_features="cube"), dict(max_features=1.5), dict(max_samples=0.0), dict(random_state=-1),
])
def test_refused_settings(kwargs):
    X, y = _data(40)
    with pytest.raises(ValueError):
        RandomSurvivalForest(**kwargs).fit(X, y)


def test_refused_data():
    X, y = _data(40)
    with pytest.raises(ValueError):
        RandomSurvivalForest().fit(X, np.ones(40))             # not a structured array
    bad = y.copy()
    bad["time"][0] = np.nan
    with pytest.raises(ValueError):
        RandomSurvivalForest().fit(X, bad)
    none = y.copy()
    none["event"] = False
    with pytest.raises(ValueError):
        RandomSurvivalForest().fit(X, none)                    # all censored
    with pytest.raises(ValueError):
        RandomSurvivalForest().predict(X)                      # not fitted
    rsf = RandomSurvivalForest(n_estimators=2, n_bins=8).fit(X, y)
    with pytest.raises(ValueError):
        rsf.predict(X[:, :2])                                  # feature count
    with pytest.raises(NotImplementedError):
        rsf.predict_survival_function(X, return_array=False)
