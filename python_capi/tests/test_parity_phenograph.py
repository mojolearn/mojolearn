# SPDX-License-Identifier: Apache-2.0
"""PhenoGraph at the Python boundary: what the old package's bindings/mojolearn/tests/test_phenograph.py (last at
e8b04101e1^) checked there and no current file did (audit parity-tests E, chunk 8): the graph_ record (CSR, shape,
symmetric, the sparse-record input equal to the tuple input), the returned labels' type and order, fit_predict, the
size cut, the Leiden forms, and the refusals in the core's words. The Jaccard weights themselves (hand-checked), the
size cut's numbering and the two-blob fit are the native check src/checks/native_tests/x_neighbors_phenograph_check.mojo.

No expected value is computed with NumPy: NumPy lays out inputs (random points, their brute-force neighbor lists).
PARALLEL PLAN: every test is independent (`pytest -n <cores>`)."""
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402


def _dense(g):
    indptr, indices, data = (np.asarray(g.indptr), np.asarray(g.indices), np.asarray(g.data))
    out = np.zeros(tuple(g.shape), np.float64)
    out[np.repeat(np.arange(g.shape[0]), np.diff(indptr)), indices] = data
    return out


def _knn(n=60, k=8, seed=0):
    """An (n, k) neighbor-index array of random points, the point itself left out (input layout only)."""
    x = np.random.default_rng(seed).normal(size=(n, 4))
    d = ((x[:, None, :] - x[None, :, :]) ** 2).sum(-1)
    d[np.arange(n), np.arange(n)] = np.inf
    return np.argsort(d, axis=1, kind="stable")[:, :k].astype(np.int32)


def _tuple(knn):
    n, k = knn.shape
    return (np.arange(0, n * k + 1, k, dtype=np.int32), knn.ravel().astype(np.int32), n)


@pytest.mark.parametrize("prune", [False, True])
def test_graph_record_and_input_forms(prune):
    knn = _knn()
    m = ml.PhenoGraph(prune=prune, min_cluster_size=0).fit(_tuple(knn))
    g = m.graph_
    assert g.format == "csr" and tuple(g.shape) == (60, 60)
    got = _dense(g)
    assert np.array_equal(got, got.T)
    assert np.all(got >= 0.0) and np.all(got <= 1.0)
    indptr, indices, _n = _tuple(knn)
    rec = SimpleNamespace(indptr=indptr, indices=indices, data=np.ones(knn.size, np.float32), shape=(60, 60),
                          format="csr", nnz=int(knn.size))
    assert np.array_equal(_dense(ml.PhenoGraph(prune=prune, min_cluster_size=0).fit(rec).graph_), got)


def test_data_matrix_labels_and_cut():
    rng = np.random.default_rng(1)
    X = np.vstack([rng.normal(c, 0.3, size=(40, 3)) for c in (0.0, 10.0)]).astype(np.float32)
    m = ml.PhenoGraph(k=8, min_cluster_size=0)
    labels = np.asarray(m.fit_predict(X))
    assert labels.dtype == np.int32 and labels.shape == (80,)
    assert np.array_equal(labels, np.asarray(m.labels_))
    assert not set(labels[:40].tolist()) & set(labels[40:].tolist())
    assert m.n_communities_ == labels.max() + 1 and isinstance(m.Q_, float)
    sizes = np.bincount(labels)
    assert np.all(np.diff(sizes) <= 0)  # numbered by size, the largest 0
    cut = ml.PhenoGraph(k=8, min_cluster_size=1000).fit(X)
    assert np.all(np.asarray(cut.labels_) == -1) and cut.n_communities_ == 0


def test_leiden_forms():
    knn = _knn()
    for pt in (None, "RBConfigurationVertexPartition", "CPMVertexPartition"):
        m = ml.PhenoGraph(clustering_algo="leiden", partition_type=pt,
                          resolution_parameter=0.05 if pt == "CPMVertexPartition" else 1.0, seed=3,
                          min_cluster_size=0).fit(_tuple(knn))
        assert np.asarray(m.labels_).min() >= 0
    u = ml.PhenoGraph(clustering_algo="leiden", use_weights=False, min_cluster_size=0).fit(_tuple(knn))
    assert np.asarray(u.labels_).shape == (60,)


@pytest.mark.parametrize("kwargs, match", [
    (dict(directed=True), "directed"),
    (dict(jaccard=False), "jaccard"),
    (dict(primary_metric="cosine"), "NearestNeighbors"),
    (dict(clustering_algo="spectral"), "clustering_algo"),
    (dict(nn_method="annoy"), "nn_method"),
    (dict(k=200), "smaller than the number of samples"),
    (dict(min_cluster_size=-1), "min_cluster_size"),
    (dict(clustering_algo="leiden", n_iterations=0), "n_iterations"),
    (dict(clustering_algo="leiden", partition_type="SignificanceVertexPartition"), "unweighted"),
    (dict(clustering_algo="leiden", partition_type="SurpriseVertexPartition", resolution_parameter=0.5),
     "no resolution"),
])
def test_refusals(kwargs, match):
    X = np.random.default_rng(2).normal(size=(50, 3)).astype(np.float32)
    with pytest.raises(ValueError, match=match):
        ml.PhenoGraph(**{"k": 5, **kwargs}).fit(X)


def test_non_finite_and_bad_lists_refused():
    X = np.random.default_rng(3).normal(size=(30, 3)).astype(np.float32)
    X[4, 1] = np.nan
    with pytest.raises(ValueError):
        ml.PhenoGraph(k=5).fit(X)
    knn = _knn(n=10, k=3)
    knn[0, 1] = knn[0, 0]
    with pytest.raises(ValueError, match="appears twice"):
        ml.PhenoGraph().fit(_tuple(knn))
