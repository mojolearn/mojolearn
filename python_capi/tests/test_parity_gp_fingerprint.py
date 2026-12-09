# SPDX-License-Identifier: Apache-2.0
"""Parity audit E (chunk 3): the Gaussian-process fingerprint kernels (TanimotoKernel, MinMaxKernel) in the public
GaussianProcessRegressor / GaussianProcessClassifier, as the old test_gp_fingerprint.py checked them
(bindings/mojolearn/tests/test_gp_fingerprint.py at e8b04101e1^): the posterior against a stored reference
(src/checks/native_tests/fixtures/parity_gp_fingerprint/posterior.json, written by
tools/oracle/gen_parity_gp_fingerprint.py), the input forms (0/1 floats, booleans, packed bytes, uint64 words),
the hyperparameter view, the optimizer and likelihood gradient, save / load, the classifier and the refusals.
The cell values are checked natively by src/checks/native_tests/gp_fingerprint_kernels.mojo.

Composition is the Sum / Product kernel classes (this package has no kernel operators).

PARALLEL PLAN: independent tests (own estimators, the one fixture read per test): `pytest -n <cores>`."""
import json
import os

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

_FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir, "src", "checks",
                        "native_tests", "fixtures", "parity_gp_fingerprint", "posterior.json")


def _case(name):
    if not os.path.exists(_FIXTURE):
        pytest.skip("run tools/oracle/gen_parity_gp_fingerprint.py --write first")
    with open(_FIXTURE) as f:
        return json.load(f)[name]


def _bits(n, d=128, rate=0.1, seed=0):
    bits = (np.random.default_rng(seed).random((n, d)) < rate).astype(np.float32)
    bits[1] = 0.0
    return bits


def test_tanimoto_regressor_matches_the_stored_posterior():
    c = _case("tanimoto")
    X, y, Q = (np.asarray(c[k], np.float32) for k in ("X", "y", "Q"))
    m = ml.GaussianProcessRegressor(ml.TanimotoKernel(c["variance"]), alpha=c["alpha"]).fit(X, y)
    assert m.info_ == 0
    mean, std = m.predict(Q, return_std=True)
    np.testing.assert_allclose(np.asarray(mean), c["mean"], rtol=2e-3, atol=2e-3)
    np.testing.assert_allclose(np.asarray(std), c["std"], rtol=0, atol=5e-3)
    np.testing.assert_array_equal(np.asarray(m.X_train_), X)


def test_boolean_rows_are_the_same_kernel():
    X = _bits(32)
    y = np.arange(32, dtype=np.float32) / 8
    a = ml.GaussianProcessRegressor(ml.TanimotoKernel()).fit(X, y).predict(X[:5])
    b = ml.GaussianProcessRegressor(ml.TanimotoKernel()).fit(X.astype(bool), y).predict(X[:5].astype(bool))
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_packed_words_are_their_bits():
    X = _bits(32)
    y = np.arange(32, dtype=np.float32) / 8
    packed = np.packbits(X.astype(np.uint8), axis=1)
    kernel = ml.Sum(ml.TanimotoKernel(1.5), ml.WhiteKernel(0.01))
    a = ml.GaussianProcessRegressor(kernel).fit(X, y)
    b = ml.GaussianProcessRegressor(ml.Sum(ml.TanimotoKernel(1.5), ml.WhiteKernel(0.01))).fit(packed, y)
    assert b.n_features_in_ == X.shape[1]
    np.testing.assert_array_equal(np.asarray(b.X_train_), X)
    np.testing.assert_array_equal(np.asarray(a.predict(X[:5])), np.asarray(b.predict(packed[:5])))
    np.testing.assert_array_equal(np.asarray(a.sample_y(X[:3], random_state=0)),
                                  np.asarray(b.sample_y(packed[:3], random_state=0)))
    np.testing.assert_array_equal(np.asarray(b.predict(packed[:5].view(np.uint64))), np.asarray(b.predict(packed[:5])))
    c = ml.GaussianProcessClassifier(ml.TanimotoKernel()).fit(packed, (np.arange(32) % 2).astype(np.int64))
    assert c.n_features_in_ == X.shape[1]
    mixed = ml.GaussianProcessRegressor(ml.Sum(ml.TanimotoKernel(), ml.RBF(1.0))).fit(packed, y)
    assert mixed.n_features_in_ == packed.shape[1]
    signed = ml.GaussianProcessRegressor(ml.TanimotoKernel()).fit(packed.astype(np.int16), y)
    assert signed.n_features_in_ == packed.shape[1]


def test_minmax_composed_matches_the_stored_posterior():
    c = _case("minmax")
    X, y, Q = (np.asarray(c[k], np.float32) for k in ("X", "y", "Q"))
    kernel = ml.Sum(ml.Product(ml.ConstantKernel(c["constant"]), ml.MinMaxKernel(c["variance"])),
                    ml.WhiteKernel(c["white"]))
    m = ml.GaussianProcessRegressor(kernel, alpha=c["alpha"]).fit(X, y)
    assert m.info_ == 0
    np.testing.assert_allclose(np.asarray(m.predict(Q)), c["mean"], rtol=2e-3, atol=2e-3)


def test_hyperparameters_and_optimizer():
    k = ml.Sum(ml.TanimotoKernel(0.5, variance_bounds=(1e-2, 1e2)), ml.WhiteKernel(0.2))
    assert k.n_dims == 2
    np.testing.assert_allclose(np.asarray(k.theta), [np.log(0.5), np.log(0.2)], rtol=1e-6)
    np.testing.assert_allclose(np.asarray(k.bounds), np.log([[1e-2, 1e2], [1e-5, 1e5]]), rtol=1e-6)
    assert ml.TanimotoKernel(variance_bounds="fixed").n_dims == 0
    assert repr(ml.TanimotoKernel(2.0)) == "TanimotoKernel(2.0)"
    X = _bits(40)
    y = np.arange(40, dtype=np.float32) / 10
    m = ml.GaussianProcessRegressor(k, optimizer="fmin_l_bfgs_b").fit(X, y)
    assert m.info_ == 0 and len(m.optimizer_runs_) == 1
    theta = np.asarray(m.kernel_.theta)
    assert theta.shape == (2,)
    lml, grad = m.log_marginal_likelihood(theta.tolist(), eval_gradient=True)
    assert np.isfinite(lml) and len(grad) == 2
    h = 1e-2  # the variance gradient against a central difference of the likelihood (float32 likelihood: loose)
    up = m.log_marginal_likelihood((theta + [h, 0.0]).tolist())
    dn = m.log_marginal_likelihood((theta - [h, 0.0]).tolist())
    assert abs(float(grad[0]) - (float(up) - float(dn)) / (2 * h)) <= 0.05 + 0.05 * abs(float(grad[0]))


def test_save_load_and_classifier(tmp_path):
    X = _bits(36)
    y = np.arange(36, dtype=np.float32) / 9
    m = ml.GaussianProcessRegressor(ml.TanimotoKernel(1.5)).fit(X, y)
    path = tmp_path / "gp_tanimoto"
    m.save(path)
    back = ml.GaussianProcessRegressor.load(path)
    np.testing.assert_array_equal(np.asarray(back.predict(X[:6])), np.asarray(m.predict(X[:6])))
    c = ml.GaussianProcessClassifier(ml.TanimotoKernel(2.0)).fit(X, (np.arange(36) % 2).astype(np.int64))
    p = np.asarray(c.predict_proba(X[:6]))
    assert p.shape == (6, 2)
    np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-6)


def test_refusals():
    X = _bits(16)
    y = np.arange(16, dtype=np.float32)
    with pytest.raises(Exception, match="variance must be non-negative"):
        ml.GaussianProcessRegressor(ml.TanimotoKernel(-1.0)).fit(X, y)
    with pytest.raises(Exception, match="variance is NaN"):
        ml.GaussianProcessRegressor(ml.MinMaxKernel(float("nan"))).fit(X, y)
    with pytest.raises(ValueError):
        ml.TanimotoKernel(1.0, variance_bounds=(0.0, 1.0))
    with pytest.raises(ValueError):
        ml.MinMaxKernel(1.0, variance_bounds="free")
