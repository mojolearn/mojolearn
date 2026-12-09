# SPDX-License-Identifier: Apache-2.0
"""mojolearn.survx.RandomSurvivalForest at the Python boundary: what the old package's bindings/mojolearn/tests/
test_survx_rsf_boundary.py (last at e8b04101e1^) checked there and no current file did (audit parity-tests E,
chunk 7): what fit and the predictions admit, refuse and return (types, shapes, dtypes, the event-time grid), refits
reproducible and the CPU column's words, a model following its refit and copies, get_params / set_params, and the
refused settings and data.

The numerics (log-rank closed form, leaf curves, survival in [0, 1] and non-increasing, the cumulative hazard
non-decreasing, the risk the sum of the hazards, host words == device words) are the native check
src/checks/native_tests/survx_rsf_check.mojo (src/survx/checks/rsf_suite.mojo). No expected value is computed with
NumPy: NumPy only draws the inputs. PARALLEL PLAN: every test is independent (`pytest -n <cores>`)."""
import copy

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

RandomSurvivalForest = ml.survx.RandomSurvivalForest


def _data(n=80, seed=0):
    """Rows and a structured (event, time) target (input layout only)."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 3)).astype(np.float32)
    y = np.zeros(n, dtype=[("event", "?"), ("time", "<f8")])
    y["time"] = np.round(1.0 + 9.0 * rng.random(n) / (1.5 + X[:, 0]), 1).clip(0.1)
    y["event"] = rng.random(n) < 0.7
    return X, y


def _a(x):
    return np.asarray(x)


def test_public_name():
    assert RandomSurvivalForest is ml.RandomSurvivalForest


def test_fit_predict_shapes_and_types():
    X, y = _data()
    rsf = RandomSurvivalForest(n_estimators=5, max_depth=4, n_bins=16, random_state=1).fit(X, y)
    assert rsf.n_features_in_ == 3
    times = _a(rsf.unique_times_)
    assert times.dtype == np.float32
    grid = times.tolist()
    assert all(grid[i + 1] > grid[i] for i in range(len(grid) - 1))
    # the grid is the distinct event times (selection, no arithmetic)
    events = sorted({float(np.float32(t)) for t, e in zip(y["time"].tolist(), y["event"].tolist()) if e})
    assert grid == events
    chf = rsf.predict_cumulative_hazard_function(X[:7])
    surv = rsf.predict_survival_function(X[:7])
    risk = rsf.predict(X[:7])
    assert isinstance(chf, ml.Array) and tuple(chf.shape) == (7, len(grid))
    assert tuple(_a(surv).shape) == (7, len(grid)) and tuple(_a(risk).shape) == (7,)


def test_refit_is_reproducible_and_cpu_matches():
    X, y = _data()
    a = RandomSurvivalForest(n_estimators=4, n_bins=16, random_state=3).fit(X, y)
    b = RandomSurvivalForest(n_estimators=4, n_bins=16, random_state=3).fit(X, y)
    assert _a(a.predict(X)).tobytes() == _a(b.predict(X)).tobytes()
    c = RandomSurvivalForest(n_estimators=4, n_bins=16, random_state=3, device="cpu").fit(X, y)
    assert _a(a.predict(X)).tobytes() == _a(c.predict(X)).tobytes()
    assert _a(a.predict_survival_function(X)).tobytes() == _a(c.predict_survival_function(X)).tobytes()


def test_resident_model_follows_refit_and_copies():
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
