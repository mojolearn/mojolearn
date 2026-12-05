# SPDX-License-Identifier: Apache-2.0
"""The Gaussian-process fingerprint kernels at the Python API boundary (lane chem-graph-4, 2026-11-29):
mojolearn.TanimotoKernel and MinMaxKernel, alone and composed with the other kernels, in
GaussianProcessRegressor (fit, predict with std, the optimizer, log_marginal_likelihood with its gradient,
save and load) and GaussianProcessClassifier; their hyperparameter view (theta, bounds, n_dims, repr) and their
refusals. NumPy serves as the independent external oracle of the kernel matrix (float64, compared within float32
rounding). The kernels' numerical checks are native (checks/native_tests/gp_fingerprint_kernels.mojo)."""
import numpy as np
import pytest

import mojolearn


def _bits(n, d=128, rate=0.1, seed=0):
    bits = (np.random.default_rng(seed).random((n, d)) < rate).astype(np.float32)
    bits[1] = 0.0
    return bits


def _counts(n, d=64, seed=1):
    c = np.random.default_rng(seed).poisson(0.5, size=(n, d)).astype(np.float32)
    c[2] = 0.0
    return c


def _tanimoto(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    xy = a @ b.T
    den = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - xy
    return np.where(den > 0, xy / np.where(den > 0, den, 1.0), 1.0)


def _minmax(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    lo = np.minimum(a[:, None, :], b[None, :, :]).sum(-1)
    hi = np.maximum(a[:, None, :], b[None, :, :]).sum(-1)
    return np.where(hi > 0, lo / np.where(hi > 0, hi, 1.0), 1.0)


def _posterior_mean(K, Ks, y, alpha):
    return Ks @ np.linalg.solve(K + alpha * np.eye(len(K)), y)


def test_tanimoto_regressor_matches_numpy():
    X = _bits(48)
    y = X[:, :12].sum(1).astype(np.float32)
    Q = _bits(10, seed=3)
    alpha = 0.05
    m = mojolearn.GaussianProcessRegressor(mojolearn.TanimotoKernel(2.0), alpha=alpha).fit(X, y)
    assert m.info_ == 0
    mean, std = m.predict(Q, return_std=True)
    K = 2.0 * _tanimoto(X, X)
    Ks = 2.0 * _tanimoto(Q, X)
    np.testing.assert_allclose(mean, _posterior_mean(K, Ks, y, alpha), rtol=2e-3, atol=2e-3)
    var = 2.0 - np.einsum("ij,ji->i", Ks, np.linalg.solve(K + alpha * np.eye(len(K)), Ks.T))
    np.testing.assert_allclose(std, np.sqrt(np.maximum(var, 0.0)), rtol=0, atol=5e-3)
    np.testing.assert_array_equal(m.X_train_, X)


def test_boolean_rows_are_the_same_kernel():
    X = _bits(32)
    y = X[:, :8].sum(1).astype(np.float32)
    a = mojolearn.GaussianProcessRegressor(mojolearn.TanimotoKernel()).fit(X, y).predict(X[:5])
    b = mojolearn.GaussianProcessRegressor(mojolearn.TanimotoKernel()).fit(X.astype(bool), y).predict(X[:5].astype(bool))
    np.testing.assert_array_equal(a, b)


def test_packed_words_are_their_bits():
    # lane api-gaps-nn: a Tanimoto-only kernel reads unsigned words as packed bits, as tanimoto_similarity does
    X = _bits(32)
    y = X[:, :8].sum(1).astype(np.float32)
    packed = np.packbits(X.astype(np.uint8), axis=1)
    kernel = mojolearn.TanimotoKernel(1.5) + mojolearn.WhiteKernel(0.01)
    a = mojolearn.GaussianProcessRegressor(kernel).fit(X, y)
    b = mojolearn.GaussianProcessRegressor(kernel).fit(packed, y)
    assert b.n_features_in_ == X.shape[1]
    np.testing.assert_array_equal(np.asarray(b.X_train_), X)
    np.testing.assert_array_equal(a.predict(X[:5]), b.predict(packed[:5]))
    np.testing.assert_array_equal(a.sample_y(X[:3], random_state=0), b.sample_y(packed[:3], random_state=0))
    # uint64 words of the same bytes give the same columns
    np.testing.assert_array_equal(b.predict(packed[:5].view(np.uint64)), b.predict(packed[:5]))
    c = mojolearn.GaussianProcessClassifier(mojolearn.TanimotoKernel()).fit(packed, (y > 1).astype(int))
    assert c.n_features_in_ == X.shape[1]
    # a mixed tree and signed words keep reading the values as counts
    mixed = mojolearn.GaussianProcessRegressor(mojolearn.TanimotoKernel() + mojolearn.RBF(1.0)).fit(packed, y)
    assert mixed.n_features_in_ == packed.shape[1]
    signed = mojolearn.GaussianProcessRegressor(mojolearn.TanimotoKernel()).fit(packed.astype(np.int16), y)
    assert signed.n_features_in_ == packed.shape[1]


def test_minmax_composed_matches_numpy():
    X = _counts(40)
    y = X[:, :6].sum(1).astype(np.float32)
    Q = _counts(8, seed=5)
    kernel = mojolearn.ConstantKernel(1.5) * mojolearn.MinMaxKernel(2.0) + mojolearn.WhiteKernel(0.1)
    m = mojolearn.GaussianProcessRegressor(kernel, alpha=2.0 ** -20).fit(X, y)
    assert m.info_ == 0
    K = 3.0 * _minmax(X, X) + 0.1 * np.eye(len(X))
    Ks = 3.0 * _minmax(Q, X)
    np.testing.assert_allclose(m.predict(Q), _posterior_mean(K, Ks, y, 2.0 ** -20), rtol=2e-3, atol=2e-3)


def test_hyperparameters_and_optimizer():
    k = mojolearn.TanimotoKernel(0.5, variance_bounds=(1e-2, 1e2)) + mojolearn.WhiteKernel(0.2)
    assert k.n_dims == 2
    np.testing.assert_allclose(k.theta, np.log([0.5, 0.2]))
    np.testing.assert_allclose(k.bounds, np.log([[1e-2, 1e2], [1e-5, 1e5]]))
    assert mojolearn.TanimotoKernel(variance_bounds="fixed").n_dims == 0
    assert repr(mojolearn.TanimotoKernel(2.0)) == "TanimotoKernel(2.0)"
    assert repr(mojolearn.MinMaxKernel(3.0) * mojolearn.RBF(1.0)) == "(MinMaxKernel(3.0) * RBF([1.0]))"
    X = _bits(40)
    y = (X[:, :10].sum(1) * 0.5).astype(np.float32)
    m = mojolearn.GaussianProcessRegressor(k, optimizer="fmin_l_bfgs_b").fit(X, y)
    assert m.info_ == 0 and len(m.optimizer_runs_) == 1
    theta = np.asarray(m.kernel_.theta)
    assert theta.shape == (2,)
    lml, grad = m.log_marginal_likelihood(theta.tolist(), eval_gradient=True)
    assert np.isfinite(lml) and len(grad) == 2
    # the variance gradient against a central difference of the likelihood (float32 likelihood: loose)
    h = 1e-2
    up = m.log_marginal_likelihood((theta + [h, 0.0]).tolist())
    dn = m.log_marginal_likelihood((theta - [h, 0.0]).tolist())
    np.testing.assert_allclose(grad[0], (up - dn) / (2 * h), rtol=0.05, atol=0.05)


def test_save_load_and_classifier(tmp_path):
    X = _bits(36)
    y = X[:, :10].sum(1).astype(np.float32)
    m = mojolearn.GaussianProcessRegressor(mojolearn.TanimotoKernel(1.5)).fit(X, y)
    path = tmp_path / "gp_tanimoto.npz"
    m.save(path)
    back = mojolearn.GaussianProcessRegressor.load(path)
    np.testing.assert_array_equal(back.predict(X[:6]), m.predict(X[:6]))
    labels = (X[:, :10].sum(1) > 1).astype(np.int64)
    c = mojolearn.GaussianProcessClassifier(mojolearn.TanimotoKernel(2.0)).fit(X, labels)
    p = c.predict_proba(X[:6])
    assert p.shape == (6, 2)
    np.testing.assert_allclose(np.asarray(p).sum(1), 1.0, atol=1e-6)  # an Array (NUMPY_FREE_CONTRACT.md)


def test_refusals():
    X = _bits(16)
    y = X[:, :4].sum(1).astype(np.float32)
    with pytest.raises(Exception, match="variance must be non-negative"):
        mojolearn.GaussianProcessRegressor(mojolearn.TanimotoKernel(-1.0)).fit(X, y)
    with pytest.raises(Exception, match="variance is NaN"):
        mojolearn.GaussianProcessRegressor(mojolearn.MinMaxKernel(float("nan"))).fit(X, y)
    with pytest.raises(ValueError):
        mojolearn.TanimotoKernel(1.0, variance_bounds=(0.0, 1.0))
    with pytest.raises(ValueError):
        mojolearn.MinMaxKernel(1.0, variance_bounds="free")
    with pytest.raises(TypeError):
        mojolearn.TanimotoKernel(1.0) + 1.0
