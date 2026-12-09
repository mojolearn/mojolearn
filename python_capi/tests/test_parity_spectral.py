# SPDX-License-Identifier: Apache-2.0
"""SpectralEmbedding, manifold.spectral_embedding and SpectralClustering.predict at the Python boundary: what the old
package's bindings/mojolearn/tests/test_spectral_embedding.py, test_spectral_predict.py and
test_spectral_no_dependencies.py (last at e8b04101e1^) checked there and no current file did (audit parity-tests E,
chunk 7): the parameter refusals by name with their classes, the public names, the shape, dtype and repeatability of
fit_transform, n_neighbors_, the eigen_tol words, prediction data stored only on request, predict's dtype and shape, a
float64 query, save and load, and the predict refusals; a duck-typed object offering tocoo() is refused without that
method being called.

The numerics (the embedding equal to the clustering embedding without its trivial column, the diagonal of a
precomputed affinity dropped, the unnormalized Laplacian, a loose eigen_tol finite, prediction data moving no fit
byte, the eigenvalue threshold, far and duplicated queries, the precomputed refusals) are the native checks
src/checks/native_tests/spectral_native.mojo and spectral_prediction.mojo. No expected value is computed with NumPy:
NumPy only lays out the inputs (blobs and a thresholded affinity); expected values are literals or equalities of two
calls. PARALLEL PLAN: every test is independent (`pytest -n <cores>`)."""
import array

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402


def _blobs(n):
    """Three separated 2-D blobs, blob order interleaved (input layout only)."""
    rng = np.random.default_rng(20260920)
    centers = np.asarray([[0.0, 0.0], [8.0, 0.0], [0.0, 8.0]])
    rows = [centers[i % 3] + rng.normal(0.0, 0.7, 2) for i in range(n)]
    return np.ascontiguousarray(np.asarray(rows, dtype=np.float32))


def _affinity(Q, P):
    """The input affinity 1 / (1 + d2) under the median of P's own squared distances, else 0 (input layout only)."""
    Pd, Qd = P.astype(np.float64), Q.astype(np.float64)
    d2 = ((Pd[:, None, :] - Pd[None, :, :]) ** 2).sum(axis=2)
    c2 = ((Qd[:, None, :] - Pd[None, :, :]) ** 2).sum(axis=2)
    t = float(np.median(d2))
    return np.ascontiguousarray(np.where(c2 < t, 1.0 / (1.0 + c2), 0.0).astype(np.float32))


def _bytes(a):
    return np.ascontiguousarray(np.asarray(a)).tobytes()


def _absent(model, name):
    try:
        return getattr(model, name) is None
    except AttributeError:
        return True


# ---------------------------------------------------------------- a duck-typed sparse object

def test_a_duck_typed_sparse_affinity_is_refused_without_calling_tocoo():
    called = []

    class COO:
        shape = (2, 2)
        row = array.array("i", [0, 1])
        col = array.array("i", [1, 0])
        data = array.array("f", [2, 3])

        def tocoo(self):
            called.append(True)
            return self

    with pytest.raises((TypeError, ValueError)):
        ml.SpectralEmbedding(n_components=1, affinity="precomputed").fit(COO())
    with pytest.raises((TypeError, ValueError)):
        ml.SpectralClustering(n_clusters=2, affinity="precomputed").fit(COO())
    assert called == []


# ---------------------------------------------------------------- SpectralEmbedding

@pytest.mark.parametrize("kwargs, exc", [
    (dict(affinity="cosine"), ValueError),
    (dict(gamma=1.0), NotImplementedError),
    (dict(eigen_solver="dense"), NotImplementedError),
    (dict(eigen_solver="arpack"), NotImplementedError),
    (dict(eigen_solver="lobpcg"), NotImplementedError),
    (dict(eigen_solver="amg"), NotImplementedError),
    (dict(eigen_tol=0.0), ValueError),
    (dict(eigen_tol=-1e-3), ValueError),
    (dict(eigen_tol="tight"), ValueError),
    (dict(n_components=0), ValueError),
    (dict(n_neighbors=0), ValueError),
    (dict(random_state=-1), ValueError),
])
def test_embedding_unsupported_options_are_refused_by_name(kwargs, exc):
    with pytest.raises(exc, match="mojolearn SpectralEmbedding"):
        ml.SpectralEmbedding(**kwargs).fit([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]])


def test_embedding_public_names():
    assert ml.SpectralEmbedding is ml.manifold.SpectralEmbedding
    assert "SpectralEmbedding" in ml.__all__ and "manifold" in ml.__all__
    assert callable(ml.manifold.spectral_embedding)
    assert "SpectralClustering" in ml.__all__


def test_embedding_fit_transform_shape_and_repeatability():
    X = _blobs(150)
    m = ml.SpectralEmbedding(n_components=2, random_state=5)
    out = np.asarray(m.fit_transform(X))
    assert _bytes(out) == _bytes(m.embedding_)
    assert out.shape == (150, 2) and out.dtype == np.float32
    assert np.isfinite(out).all()
    assert m.n_neighbors_ == 15
    again = ml.SpectralEmbedding(n_components=2, random_state=5).fit_transform(X)
    assert _bytes(again) == _bytes(out)


def test_embedding_too_many_components_is_refused():
    with pytest.raises(ValueError, match="n_samples"):
        ml.SpectralEmbedding(n_components=150).fit(_blobs(150))


def test_embedding_eigen_tol_words():
    X = _blobs(150)
    base = ml.SpectralEmbedding(n_components=2, random_state=5).fit_transform(X)
    same = ml.SpectralEmbedding(n_components=2, random_state=5, eigen_tol=1e-5).fit_transform(X)
    auto = ml.SpectralEmbedding(n_components=2, random_state=5, eigen_tol="auto").fit_transform(X)
    assert _bytes(same) == _bytes(base) and _bytes(auto) == _bytes(base)
    A = _affinity(X[:80], X[:80])
    g = ml.SpectralEmbedding(n_components=2, affinity="precomputed", random_state=5).fit_transform(A)
    g5 = ml.SpectralEmbedding(n_components=2, affinity="precomputed", random_state=5, eigen_tol=1e-5).fit_transform(A)
    assert _bytes(g5) == _bytes(g)


# ---------------------------------------------------------------- SpectralClustering.predict

_KW = dict(n_clusters=3, n_neighbors=8, random_state=3)


def test_predict_nearest_neighbors_boundary(tmp_path):
    x = _blobs(120)
    plain = ml.SpectralClustering(**_KW).fit(x)
    assert _absent(plain, "eigenvalues_"), "the default fit stores no prediction data"
    m = ml.SpectralClustering(prediction_data=True, **_KW).fit(x)
    assert np.asarray(m.eigenvalues_).shape == (3,)
    assert np.asarray(m.eigenvectors_).shape == (120, 3)
    assert np.asarray(m.degrees_).shape == (120,)
    assert np.asarray(m.centroids_).shape == (3, 3)
    p = np.asarray(m.predict(x))
    assert p.dtype == np.int32 and p.shape == (120,)
    assert _bytes(m.predict(x)) == _bytes(p)
    q64 = x[:9].astype(np.float64)
    assert _bytes(np.asarray(m.predict(q64))) == _bytes(p[:9])
    path = str(tmp_path / "spectral.model")
    m.save(path)
    back = ml.SpectralClustering.load(path)
    assert _bytes(np.asarray(back.predict(x))) == _bytes(p)
    assert _absent(back, "embedding_"), "the model file holds no embedding_"


def test_predict_refusals_by_name(tmp_path):
    x = _blobs(120)
    plain = ml.SpectralClustering(**_KW).fit(x)
    m = ml.SpectralClustering(prediction_data=True, **_KW).fit(x)
    with pytest.raises(ValueError, match="prediction_data=True"):
        plain.predict(x)
    with pytest.raises(ValueError, match="prediction_data=True"):
        plain.save(str(tmp_path / "never_spectral.model"))
    with pytest.raises(ValueError, match="not fitted"):
        ml.SpectralClustering().predict(x)
    with pytest.raises(ValueError, match="features"):
        m.predict(x[:, :1])
    nanq = x[:3].copy()
    nanq[1, 0] = np.float32("nan")
    with pytest.raises(ValueError, match="NaN"):
        m.predict(nanq)
    with pytest.raises(TypeError, match="prediction_data"):
        ml.SpectralClustering(prediction_data=1).fit(x)
    assert ml.SpectralClustering(affinity="rbf").affinity == "rbf"
    with pytest.raises(ValueError, match="refused"):
        ml.SpectralClustering(affinity="unknown").fit(x)
    odd = ml.SpectralClustering(prediction_data=True, **_KW).fit(x)
    odd.affinity = "rbf"
    # an affinity with no out-of-sample rule is refused at predict, never answered with the old fit's rule
    with pytest.raises(Exception):
        odd.predict(x)


def test_predict_precomputed_boundary(tmp_path):
    x = _blobs(120)
    A = _affinity(x, x)
    m = ml.SpectralClustering(prediction_data=True, n_clusters=3, affinity="precomputed", random_state=3).fit(A)
    p = np.asarray(m.predict(A))
    assert p.dtype == np.int32 and p.shape == (120,)
    path = str(tmp_path / "spectral_pre.model")
    m.save(path)
    back = ml.SpectralClustering.load(path)
    assert _bytes(np.asarray(back.predict(A))) == _bytes(p)
    with pytest.raises(ValueError, match=r"shape \(n_new, 120\)"):
        m.predict(A[:, :50])
    neg = A[:2].copy()
    neg[0, 3] = np.float32(-0.5)
    with pytest.raises(ValueError, match="negative"):
        m.predict(neg)
    inf = A[:2].copy()
    inf[1, 0] = np.float32("inf")
    with pytest.raises(ValueError, match="(non-finite|NaN or infinity|infinity)"):
        m.predict(inf)
