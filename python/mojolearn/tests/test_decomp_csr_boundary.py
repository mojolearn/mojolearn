# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The sparse (CSR) route of PCA and TruncatedSVD at the public boundary (lane sc-sparse-pca-1, 2026-11-28):
which inputs take it, the returned objects, the refusals, and the inputs that keep the densified route (their
results are the dense fit's bytes). The sparse solvers' arithmetic is checked in Mojo
(checks/native_tests/csr_pca_check.mojo); here a CSR fit is only compared with the dense fit of the same matrix
to the solvers' tolerance. Skips, saying so, without SciPy or a binding."""

import numpy as np
import pytest

import mojolearn as ml

sp = pytest.importorskip("scipy.sparse")


def _data(n=400, d=12, seed=3):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d)).astype(np.float32) * (1 + np.arange(d, dtype=np.float32) % 4)
    x[rng.random(size=(n, d)) < 0.6] = 0.0
    return x


def _fit(make, x):
    try:
        return make().fit(x)
    except (ImportError, NotImplementedError) as exc:
        pytest.skip(f"no decomposition binding on this install: {exc}")


def _same(a, b):
    return np.asarray(a).tobytes() == np.asarray(b).tobytes()


def _close_rows(a, b, tol):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    for u, v in zip(a, b):
        assert abs(abs(u @ v) - np.linalg.norm(u) * np.linalg.norm(v)) <= tol * max(np.linalg.norm(v) ** 2, 1e-12)


@pytest.mark.parametrize("solver, tol", [("auto", 2e-4), ("covariance_eigh", 2e-4), ("jacobi", 2e-4),
                                          ("randomized", 2e-3)])
def test_pca_csr_fit_matches_the_dense_fit_and_returns_the_dense_attributes(solver, tol):
    x = _data()
    kw = dict(n_components=4, svd_solver=solver, random_state=1)
    dense = _fit(lambda: ml.PCA(**kw), x)
    sparse = ml.PCA(**kw).fit(sp.csr_matrix(x))
    for name in ("components_", "mean_", "explained_variance_", "explained_variance_ratio_", "singular_values_"):
        assert np.asarray(getattr(sparse, name)).dtype == np.float32
        assert np.asarray(getattr(sparse, name)).shape == np.asarray(getattr(dense, name)).shape
    assert sparse.n_components_ == 4 and sparse.n_features_in_ == 12 and sparse.n_samples_ == 400
    assert isinstance(sparse.noise_variance_, float)
    _close_rows(sparse.components_, dense.components_, tol)
    np.testing.assert_allclose(sparse.explained_variance_, dense.explained_variance_, rtol=tol)
    np.testing.assert_allclose(sparse.mean_, dense.mean_, rtol=1e-5, atol=1e-6)
    assert sparse.input_copied_ is False


def test_pca_csr_transform_and_fit_transform_are_dense_arrays():
    x = _data()
    m = _fit(lambda: ml.PCA(n_components=3), sp.csr_matrix(x))
    z = m.transform(sp.csr_matrix(x[:50]))
    assert isinstance(z, np.ndarray) and z.dtype == np.float32 and z.shape == (50, 3)
    np.testing.assert_allclose(z, m.transform(x[:50]), rtol=1e-4, atol=1e-5)
    f = ml.PCA(n_components=3).fit_transform(sp.csr_matrix(x))
    assert f.shape == (400, 3)
    np.testing.assert_allclose(f, m.transform(x), rtol=1e-4, atol=1e-5)


def test_auto_none_keeps_the_dense_count_on_the_covariance_solver():
    x = _data(n=60, d=8)
    m = _fit(lambda: ml.PCA(), sp.csr_matrix(x))
    assert m.n_components_ == 8


@pytest.mark.parametrize("make", [lambda: ml.PCA(n_components=3, whiten=True),
                                  lambda: ml.PCA(n_components=0.8),
                                  lambda: ml.PCA(n_components=3, svd_solver="full")])
@pytest.mark.parametrize("fmt", ["csr", "csc", "coo"])
def test_inputs_outside_the_sparse_rule_keep_the_densified_fit(make, fmt):
    x = _data()
    dense = _fit(make, x)
    sparse = make().fit(getattr(sp, fmt + "_matrix")(x))
    assert _same(sparse.components_, dense.components_)
    assert _same(sparse.explained_variance_, dense.explained_variance_)


@pytest.mark.parametrize("fmt", ["csc", "coo"])
def test_other_sparse_layouts_are_densified_as_before(fmt):
    x = _data()
    dense = _fit(lambda: ml.PCA(n_components=3), x)
    sparse = ml.PCA(n_components=3).fit(getattr(sp, fmt + "_matrix")(x))
    assert _same(sparse.components_, dense.components_)


def test_tsvd_randomized_csr_and_its_sparse_transform():
    x = np.abs(_data())
    dense = _fit(lambda: ml.TruncatedSVD(n_components=4, algorithm="randomized", random_state=2), x)
    sparse = ml.TruncatedSVD(n_components=4, algorithm="randomized", random_state=2).fit(sp.csr_matrix(x))
    _close_rows(sparse.components_, dense.components_, 2e-3)
    np.testing.assert_allclose(sparse.singular_values_, dense.singular_values_, rtol=2e-3)
    z = sparse.transform(sp.csr_matrix(x[:20]))
    assert np.asarray(z).shape == (20, 4)
    np.testing.assert_allclose(np.asarray(z), np.asarray(sparse.transform(x[:20])), rtol=1e-4, atol=1e-5)
    f = ml.TruncatedSVD(n_components=4, algorithm="randomized", random_state=2).fit_transform(sp.csr_matrix(x))
    assert np.asarray(f).shape == (400, 4)


def test_tsvd_exact_csr_is_densified_as_before():
    x = np.abs(_data())
    dense = _fit(lambda: ml.TruncatedSVD(n_components=3), x)
    sparse = ml.TruncatedSVD(n_components=3).fit(sp.csr_matrix(x))
    assert _same(sparse.components_, dense.components_)


def test_csr_refusals():
    x = _data()
    bad = sp.csr_matrix(x)
    bad.data[0] = np.nan
    with pytest.raises(ValueError):
        _fit(lambda: ml.PCA(n_components=3), bad)
    with pytest.raises(ValueError):
        ml.PCA(n_components=3, svd_solver="randomized").fit(bad)
    broken = sp.csr_matrix(x)
    broken.indices = broken.indices.copy()
    broken.indices[0] = 99
    with pytest.raises(ValueError, match="column index"):
        ml.PCA(n_components=3).fit(broken)
    with pytest.raises(ValueError, match="randomized"):
        ml.PCA(n_components=12, svd_solver="randomized").fit(sp.csr_matrix(x))
    with pytest.raises(NotImplementedError):
        ml.PCA(n_components=3, svd_solver="arpack").fit(sp.csr_matrix(x))


def test_converted_csr_buffers_report_a_copy():
    x = _data()
    m64 = sp.csr_matrix(x.astype(np.float64))
    m64.indices = m64.indices.astype(np.int64)
    m64.indptr = m64.indptr.astype(np.int64)
    a = _fit(lambda: ml.PCA(n_components=3), m64)
    b = ml.PCA(n_components=3).fit(sp.csr_matrix(x))
    assert a.input_copied_ is True and b.input_copied_ is False
    assert _same(a.components_, b.components_)
