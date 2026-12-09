# SPDX-License-Identifier: Apache-2.0
"""IterativeImputer at the Python boundary: what the old package's tests asserted and no current test does (audit
parity-tests E, chunk 4, 2026-12-09; from e8b04101e1^ bindings/mojolearn/tests/test_native_prep_iterimp_door.py and
test_native_prep_no_callbacks.py).

The refusals keep the old package's exception classes and words; a supplied estimator's fit with n_nearest_features and
add_indicator, the ARD posterior with bounds, a deep copy's transform and the steps' fitted estimators are checked by
exact invariants (no reference computed here: the observed cells are the input's words, the indicator columns are 1.0
exactly where X is missing, two runs of one seed give the same words, the draws stay inside the bounds).

Independent tests, no shared state (pytest -n <cores>)."""
import copy

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402


def _data(seed, n=200, d=5):
    """A correlated (n, d) float32 block with 15% NaN (the old tests' `_data`)."""
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n, 2))
    X = (Z @ rng.standard_normal((2, d)) + 0.1 * rng.standard_normal((n, d))).astype(np.float32)
    X[rng.random((n, d)) < 0.15] = np.nan
    return X


def _observed_kept(X, out, width=None):
    out = np.asarray(out)
    n, d = X.shape
    assert out.shape == (n, width if width is not None else d)
    assert not np.isnan(out).any()
    seen = ~np.isnan(X)
    assert out[:, :d][seen].tobytes() == X[seen].astype(out.dtype).tobytes()


class _PlainRegressor:
    """Not a Mojolearn estimator: its methods record any call."""

    def __init__(self):
        self.calls = []

    def get_params(self, deep=True):
        self.calls.append("get_params")
        return {}

    def fit(self, X, y):
        self.calls.append("fit")
        return self

    def predict(self, X):
        self.calls.append("predict")
        return np.zeros(len(X), dtype=np.float32)


def test_refuses_an_estimator_that_is_not_mojolearns_without_calling_it():
    plain = _PlainRegressor()
    with pytest.raises(TypeError, match="_PlainRegressor"):
        ml.IterativeImputer(estimator=plain).fit(_data(0))
    assert plain.calls == []


def test_sample_posterior_needs_return_std():
    with pytest.raises(ValueError, match="return_std"):
        ml.IterativeImputer(estimator=ml.Ridge(), sample_posterior=True).fit(_data(0))


@pytest.mark.parametrize("kw, words", [
    (dict(max_iter=-1), "'max_iter' parameter of IterativeImputer must be an int in the range"),
    (dict(imputation_order="sideways"), "invalid imputation_order 'sideways'"),
    (dict(n_nearest_features=0), "n_nearest_features must be an int >= 1"),
])
def test_parameter_refusals(kw, words):
    with pytest.raises(ValueError, match=words):
        ml.IterativeImputer(**kw).fit(_data(0))


def test_transform_before_fit_is_not_fitted():
    with pytest.raises(ml.NotFittedError, match="not fitted"):
        ml.IterativeImputer().transform(_data(0))


def test_transform_of_another_width_is_refused():
    X = _data(0)
    with pytest.raises(ValueError, match="features"):
        ml.IterativeImputer(max_iter=1).fit(X).transform(X[:, :2])


def test_infinity_is_refused():
    X = _data(0)
    X[0, 0] = np.inf
    with pytest.raises(ValueError, match="infinity"):
        ml.IterativeImputer().fit(X)


@pytest.mark.parametrize("kw", [dict(max_iter=3), dict(max_iter=2, add_indicator=True, n_nearest_features=3,
                                                       random_state=2)])
def test_supplied_ridge_member(kw):
    X, Xh = _data(2), _data(3)
    imp = ml.IterativeImputer(estimator=ml.Ridge(alpha=2.0), **kw)
    out = imp.fit_transform(X)
    missing = [j for j in range(X.shape[1]) if np.isnan(X[:, j]).any()]
    width = X.shape[1] + (len(missing) if kw.get("add_indicator") else 0)
    _observed_kept(X, out, width)
    if kw.get("add_indicator"):
        ind = np.asarray(out)[:, X.shape[1]:]
        assert ind.tobytes() == np.isnan(X[:, missing]).astype(ind.dtype).tobytes()
    assert 1 <= imp.n_iter_ <= kw["max_iter"]
    again = ml.IterativeImputer(estimator=ml.Ridge(alpha=2.0), **kw).fit_transform(X)
    assert np.asarray(again).tobytes() == np.asarray(out).tobytes()
    assert ml.IterativeImputer(estimator=ml.Ridge(alpha=2.0), **kw).fit(X).n_iter_ == imp.n_iter_
    first = np.asarray(imp.transform(Xh))
    _observed_kept(Xh, first, width)
    assert np.asarray(imp.transform(Xh)).tobytes() == first.tobytes()


def test_steps_hold_the_supplied_estimators_class():
    imp = ml.IterativeImputer(estimator=ml.Ridge(alpha=2.0), max_iter=2, n_nearest_features=3, random_state=2)
    out = imp.fit_transform(_data(3))
    assert np.isfinite(np.asarray(out)).all()
    steps = imp.imputation_sequence_
    assert len(steps) > 0
    for est in steps:
        assert type(est).__name__ == "Ridge"


@pytest.mark.parametrize("make", ["bayes", "ard"])
def test_member_posterior_draws_stay_in_bounds_and_repeat(make):
    X, Xh = _data(2), _data(3)
    est = (lambda: ml.BayesianRidge()) if make == "bayes" else (lambda: ml.ARDRegression())
    kw = dict(sample_posterior=True, random_state=5, max_iter=2, min_value=-0.5, max_value=0.5)
    imp = ml.IterativeImputer(estimator=est(), **kw)
    out = np.asarray(imp.fit_transform(X))
    _observed_kept(X, out)
    drawn = out[np.isnan(X)]
    assert (drawn >= -0.5).all() and (drawn <= 0.5).all()
    twin = np.asarray(ml.IterativeImputer(estimator=est(), **kw).fit_transform(X))
    assert twin.tobytes() == out.tobytes()
    _observed_kept(Xh, imp.transform(Xh))


@pytest.mark.parametrize("make", ["ridge", "bayes", "gpr"])
def test_deep_copy_transforms_as_the_fit(make):
    X, Xh = _data(2), _data(3)
    est = {"ridge": lambda: ml.Ridge(alpha=2.0), "bayes": lambda: ml.BayesianRidge(),
           "gpr": lambda: ml.GaussianProcessRegressor(random_state=0)}[make]
    m = ml.IterativeImputer(estimator=est(), max_iter=2).fit(X)
    c = copy.deepcopy(m)
    first = np.asarray(m.transform(Xh))
    assert np.asarray(c.transform(Xh)).tobytes() == first.tobytes()
    assert np.asarray(c.transform(Xh)).tobytes() == first.tobytes()
    assert np.asarray(m.transform(Xh)).tobytes() == first.tobytes()


def test_gaussian_process_member_posterior_repeats():
    X = _data(41, n=24, d=3)
    kw = dict(sample_posterior=True, max_iter=2, random_state=7, min_value=-10, max_value=10)
    imp = ml.IterativeImputer(estimator=ml.GaussianProcessRegressor(optimizer=None), **kw)
    out = np.asarray(imp.fit_transform(X))
    _observed_kept(X, out)
    assert np.isfinite(np.asarray(imp.transform(X))).all()
    twin = ml.IterativeImputer(estimator=ml.GaussianProcessRegressor(optimizer=None), **kw)
    assert np.asarray(twin.fit_transform(X)).tobytes() == out.tobytes()
