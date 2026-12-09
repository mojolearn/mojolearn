# SPDX-License-Identifier: Apache-2.0
"""The Gaussian process estimators at the Python boundary: refusals in words, the types, shapes and dtypes the methods
return, the failed-fit result, and the `device=` rows on this library's column (audit parity-tests E, chunk 1,
2026-12-09; from e8b04101e1^ bindings/mojolearn/tests/test_gp_boundary.py, test_gp_device_boundary.py and
test_gp_surface.py's `main` arms).

The numerical answers are the native GP checks (checks/native_tests/gp_native.mojo, gpr_score.mojo, ...); what stays
here is what a digest cannot see. The old package ran `device="cpu"` beside the GPU binaries in one process; the C
path runs a device on its own column's library (a GPU column refuses `device="cpu"` in the conformance case's words,
test_conformance.py), so the device rows use this column's own device. Expected values are invariants (equal bytes,
shapes, dtypes, a refusal's words), never computed with NumPy.

PARALLEL PLAN: every test is independent (its own estimators and files); pytest -n <cores> spreads them.
"""
import pickle
import sys

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402
from mojolearn_capi import _runtime as rt  # noqa: E402

COLUMN = ml.column()
IDENTICAL = COLUMN["numeric_mode"] == "identical"
CLASSES = [ml.GaussianProcessRegressor, ml.GaussianProcessClassifier]


def _kernel(base=None):
    """ConstantKernel(1.0) * base + WhiteKernel(0.1), the old tests' composition."""
    return ml.Sum(ml.Product(ml.ConstantKernel(1.0), base if base is not None else ml.RBF(1.0)), ml.WhiteKernel(0.1))


def _refused(fn, needle, cls=Exception):
    with pytest.raises(cls) as info:
        fn()
    assert needle in rt.core_text(info.value), rt.core_text(info.value)


def data(cls, rows=48, cols=3, seed=5):
    rng = np.random.default_rng(seed)
    x = rng.random((rows, cols), dtype=np.float32)
    target = x @ np.arange(1, cols + 1, dtype=np.float32)  # the input's target, not an expected value
    if cls is ml.GaussianProcessClassifier:
        return x, (target > np.median(target)).astype(np.int64)
    return x, target.astype(np.float32)


def answer(model, x):
    return np.asarray(model.predict(x))


# ---------------------------------------------------------------- return_cov and normalize_y (test_gp_boundary.py)

def _return_cov_fit(normalize_y=False):
    rng = np.random.default_rng(2)
    x = rng.normal(size=(60, 3)).astype(np.float32)
    y = (np.sin(x[:, 0]) + 0.1 * rng.normal(size=60) + (5.0 if normalize_y else 0.0)).astype(np.float32)
    return ml.GaussianProcessRegressor(kernel=_kernel(), normalize_y=normalize_y).fit(x, y), x


def test_both_flags_are_refused():
    m, x = _return_cov_fit()
    with pytest.raises(RuntimeError, match="at most one"):
        m.predict(x, return_std=True, return_cov=True)


@pytest.mark.parametrize("normalize_y", [False, True])
def test_covariance_public_arrays_and_mean_interface(normalize_y):
    m, x = _return_cov_fit(normalize_y)
    q = x[:20] + np.float32(0.25)
    mean, cov = m.predict(q, return_cov=True)
    mean, cov = np.asarray(mean), np.asarray(cov)
    assert cov.shape == (20, 20) and cov.dtype == np.float32
    assert mean.tobytes() == np.asarray(m.predict(q)).tobytes()
    again = np.asarray(m.predict(q, return_cov=True)[1])
    assert again.tobytes() == cov.tobytes()


def test_non_bool_normalize_y_is_refused_by_name():
    with pytest.raises(TypeError, match="normalize_y must be a bool"):
        ml.GaussianProcessRegressor(normalize_y="yes").fit(np.asarray([[0.0], [1.0]], np.float32),
                                                           np.asarray([0.0, 1.0], np.float32))


def test_constant_target_publishes_scalar_metadata_and_array():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(96, 3)).astype(np.float32)
    q = rng.normal(size=(24, 3)).astype(np.float32)
    y = np.full(x.shape[0], 7.0, np.float32)
    m = ml.GaussianProcessRegressor(kernel=_kernel(), normalize_y=True).fit(x, y)
    assert isinstance(m._y_train_std, float) and isinstance(m._y_train_mean, float)
    mean = np.asarray(m.predict(q))
    assert mean.shape == (24,) and mean.dtype == np.float32


@pytest.mark.parametrize("labels", [[1, 1], [1], []])
def test_classifier_invalid_targets_are_refused(labels):
    with pytest.raises(ValueError):
        ml.GaussianProcessClassifier().fit(np.ones((2, 3), np.float32), np.asarray(labels, np.int64))


def test_classifier_predict_before_fit_is_refused():
    with pytest.raises(ValueError, match="fit"):
        ml.GaussianProcessClassifier().predict(np.ones((2, 3), np.float32))


# ---------------------------------------------------------------- device= on this column (test_gp_device_boundary.py)

@pytest.mark.parametrize("cls", CLASSES)
def test_default_device_is_this_installations_device(cls):
    x, y = data(cls)
    model = cls().fit(x, y)
    assert model.vendor_used() == COLUMN["vendor"]
    assert model.get_params()["device"] is None
    assert answer(model, x).shape == (len(x),)


@pytest.mark.parametrize("cls", CLASSES)
def test_this_columns_device_runs_here_and_scores(cls):
    x, y = data(cls)
    model = cls(device=COLUMN["device"]).fit(x, y)
    assert model.vendor_used() == COLUMN["vendor"]
    assert answer(model, x).shape == (len(x),)
    assert isinstance(model.score(x, y), float)


@pytest.mark.parametrize("cls", CLASSES)
def test_set_params_carries_the_device(cls):
    x, y = data(cls)
    model = cls().fit(x, y)
    expected = answer(model, x).copy()
    assert model.set_params(device=COLUMN["device"]) is model
    assert model.get_params()["device"] == COLUMN["device"]
    model.fit(x, y)
    assert model.vendor_used() == COLUMN["vendor"]
    np.testing.assert_array_equal(answer(model, x), expected)
    model.set_params(device=None).fit(x, y)
    assert model.get_params()["device"] is None
    assert model.vendor_used() == COLUMN["vendor"]


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("device", [None, "here"])
def test_clone_and_pickle_carry_the_device(cls, device):
    device = COLUMN["device"] if device == "here" else None
    x, y = data(cls)
    model = cls(device=device).fit(x, y)
    expected = answer(model, x).copy()
    used = model.vendor_used()
    rebuilt = cls(**model.get_params())
    assert rebuilt.get_params()["device"] == device  # None stays None
    assert rebuilt.fit(x, y).vendor_used() == used
    cloned = model.__sklearn_clone__()
    assert cloned.get_params()["device"] == device
    assert cloned.fit(x, y).vendor_used() == used
    restored = pickle.loads(pickle.dumps(model))
    assert restored.get_params()["device"] == device
    np.testing.assert_array_equal(answer(restored, x), expected)
    assert restored.vendor_used() == used


@pytest.mark.parametrize("cls", CLASSES)
def test_a_changed_numeric_mode_resolves_the_route_again(cls):
    x, y = data(cls)
    model = cls(device=COLUMN["device"]).fit(x, y)
    model.numeric_mode = COLUMN["numeric_mode"]
    assert model.numeric_mode_used() == COLUMN["numeric_mode"]
    assert model.vendor_used() == COLUMN["vendor"]
    assert answer(model, x).shape == (len(x),)


@pytest.mark.parametrize("cls", CLASSES)
def test_a_saved_model_loads_on_this_installations_device(cls, tmp_path):
    x, y = data(cls)
    model = cls(device=COLUMN["device"]).fit(x, y)
    path = tmp_path / "model.mojolearn"
    model.save(path)  # the device is a constructor parameter, not model state
    loaded = cls.load(path)
    assert loaded.get_params()["device"] is None
    assert loaded.vendor_used() == COLUMN["vendor"]
    np.testing.assert_array_equal(answer(loaded, x), answer(model, x))


@pytest.mark.parametrize("cls", CLASSES)
def test_check_compares_the_columns_and_leaves_the_estimator_untouched(cls):
    x, y = data(cls)
    model = cls().fit(x, y)
    result = model.check(x)
    assert result["format"] == "mojolearn.check-both.v1"
    if result["ran"]:
        gpu, cpu = result["sides"]["gpu"], result["sides"]["cpu"]
        if IDENTICAL:
            assert result["verdict"]["match"], result["verdict"]
            assert gpu["digest"] == cpu["digest"]
    assert model.get_params()["device"] is None and model.vendor_used() == COLUMN["vendor"]


def _python_events(call):
    """Python-level events while `call` runs: every Python function call and every C function called from a Python
    frame."""
    counts = {"call": 0, "c_call": 0}

    def profile(frame, event, arg):
        if event in counts:
            counts[event] += 1

    sys.setprofile(profile)
    try:
        call()
    finally:
        sys.setprofile(None)
    return counts


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("device", [None, "here"])
def test_python_operations_per_call_do_not_grow_with_rows(cls, device):
    device = COLUMN["device"] if device == "here" else None
    counts = {}
    for name, rows in (("small", 24), ("large", 96)):
        x, y = data(cls, rows=rows)
        model = cls(device=device).fit(x, y)
        model.predict(x)  # the route and the fitted-state record are resolved
        counts[name] = _python_events(lambda: model.predict(x))
    assert counts["small"] == counts["large"]


# ---------------------------------------------------------------- the surface gate's arms (test_gp_surface.py main)

N, D = 32, 2


def _surface_xy():
    rng = np.random.default_rng(0x6770)
    return rng.random((N, D), dtype=np.float32), rng.random(N, dtype=np.float32)


@pytest.mark.parametrize("kwargs, needle, cls", [
    (dict(optimizer=lambda f, t, bounds: (t, f(t))), "optimizer", Exception),
    (dict(optimizer="fmin_l_bfgs_b", n_restarts_optimizer=3), "random_state", Exception),
    (dict(normalize_y="yes"), "normalize_y must be a bool", TypeError),
    (dict(copy_X_train=False), "copy_X_train", NotImplementedError),
    (dict(random_state=-1), "random_state", Exception),
    (dict(kernel="rbf"), "composition", TypeError),
    ("matern_nu_0.7", "nu", Exception),
    (dict(alpha=float("nan")), "alpha", Exception),
])
def test_surface_refusals(kwargs, needle, cls):
    x, y = _surface_xy()
    if kwargs == "matern_nu_0.7":  # made inside the test: a refusal at the kernel's construction is the refusal too
        _refused(lambda: ml.GaussianProcessRegressor(kernel=ml.Matern(1.0, nu=0.7)).fit(x, y), needle, cls)
        return
    _refused(lambda: ml.GaussianProcessRegressor(**kwargs).fit(x, y), needle, cls)


def test_a_two_dimensional_y_is_refused():
    x, y = _surface_xy()
    with pytest.raises(ValueError):
        ml.GaussianProcessRegressor().fit(x, y.reshape(N, 1))


def test_unfitted_covariance_and_sample_y_are_refused():
    x, _ = _surface_xy()
    gp = ml.GaussianProcessRegressor(kernel=ml.RBF(1.0))
    _refused(lambda: gp.predict(x, return_cov=True), "fit")
    _refused(lambda: gp.sample_y(x), "fit")


def test_posterior_public_arrays_and_stored_likelihood():
    x, y = _surface_xy()
    k = ml.Sum(ml.Product(ml.ConstantKernel(1.0), ml.RBF([0.25, 0.25])), ml.WhiteKernel(0.0))
    model = ml.GaussianProcessRegressor(kernel=k).fit(x, y)
    assert model.info_ == 0
    assert np.asarray(model.L_).shape == (N, N) and np.asarray(model.alpha_).shape == (N,)
    mean, std = model.predict(x, return_std=True)
    assert np.asarray(mean).shape == (N,) and np.asarray(std).shape == (N,)
    assert np.asarray(model.clamped_).shape == (N,)
    cov_mean, covariance = model.predict(x, return_cov=True)
    if IDENTICAL:
        assert np.asarray(cov_mean).tobytes() == np.asarray(mean).tobytes()
    assert np.asarray(covariance).shape == (N, N)
    with pytest.raises(RuntimeError, match="at most one"):
        model.predict(x, return_std=True, return_cov=True)
    assert model.log_marginal_likelihood() == model.log_marginal_likelihood_value_


@pytest.mark.skipif(not IDENTICAL, reason="the row-alone bit equality is asserted in identical mode only")
def test_one_row_alone_equals_that_row_in_the_batch():
    x, y = _surface_xy()
    model = ml.GaussianProcessRegressor(kernel=_kernel(ml.RBF([0.25, 0.25]))).fit(x, y)
    assert np.asarray(model.predict(x[:1])).tobytes() == np.asarray(model.predict(x))[:1].tobytes()


def test_a_failed_factorization_is_a_result_and_refuses_downstream():
    x, y = _surface_xy()
    xdup = x.copy()
    xdup[1] = xdup[0]
    failed = ml.GaussianProcessRegressor(kernel=ml.RBF(1.0), alpha=0.0).fit(xdup, y)
    assert failed.info_ != 0  # reported, not raised (DEVIATION 1634)
    _refused(lambda: failed.predict(x), "FAILED fit")
    with pytest.raises(RuntimeError) as info:
        failed.log_marginal_likelihood()
    assert "factorization failed" in rt.core_text(info.value)
