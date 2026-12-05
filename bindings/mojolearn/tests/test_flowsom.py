# SPDX-License-Identifier: Apache-2.0
"""mojolearn.SelfOrganizingMap and mojolearn.FlowSOM at the Python API boundary (lane flowsom-1, 2026-11-29): the
reference parameters and defaults, the refusals, the attributes fit publishes and their shapes, predict against a
NumPy oracle of the nearest code, the metaclustering of planted populations, and determinism by the seed. The
kernels' exact checks are native (checks/native_tests/x_cluster_flowsom_check.mojo)."""
import numpy as np
import pytest

import mojolearn


def _blobs(n=600, d=4, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(scale=6.0, size=(3, d))
    cell = np.arange(n) % 3
    return (centers[cell] + rng.normal(scale=0.3, size=(n, d))).astype(np.float32), cell


def test_defaults_are_the_references():
    p = mojolearn.SelfOrganizingMap().get_params()
    assert (p["xdim"], p["ydim"], p["rlen"], p["mst"]) == (10, 10, 10, 1)
    assert tuple(p["alpha"]) == (0.05, 0.01) and p["radius"] is None and p["distf"] == 2
    assert p["init"] is False and p["initf"] is None and p["map"] is True and p["seed"] is None
    f = mojolearn.FlowSOM().get_params()
    assert f["n_clusters"] == 10 and f["K"] is None and f["H"] == 100
    assert f["resample_proportion"] == 0.9 and f["linkage"] == "average"


def test_som_attributes_and_predict_oracle():
    X, _ = _blobs()
    m = mojolearn.SelfOrganizingMap(xdim=4, ydim=3, rlen=5, seed=1).fit(X)
    codes = np.asarray(m.codes_)
    assert codes.shape == (12, 4) and codes.dtype == np.float32
    labels = np.asarray(m.cluster_labels_)
    assert labels.shape == (600,) and labels.dtype == np.int32
    assert np.array_equal(labels, np.asarray(m.labels_))
    d2 = ((X[:, None, :].astype(np.float64) - codes[None, :, :].astype(np.float64)) ** 2).sum(axis=2)
    oracle = d2.argmin(axis=1)
    # float32 distances can only disagree with the float64 oracle on near ties
    gap = np.sort(d2, axis=1)
    sure = (gap[:, 1] - gap[:, 0]) > 1e-3
    assert np.array_equal(labels[sure], oracle[sure])
    np.testing.assert_allclose(np.asarray(m.distances_), np.sqrt(d2.min(axis=1)), rtol=1e-4, atol=1e-5)
    pred = np.asarray(m.predict(X[:50]))
    assert np.array_equal(pred, labels[:50])
    assert np.array_equal(np.asarray(m.fit_predict(X)), labels)


def test_som_options_run():
    X, _ = _blobs(n=300)
    for kw in (dict(training="online", neighborhood="gaussian", distf="manhattan", mst=2),
               dict(init="pca", distf=3, radius=(2.0, 0.0)),
               dict(init=True, initf="pca", distf="cosine"),
               dict(codes=X[:12], importance=np.array([1, 2, 1, 0.5], np.float32))):
        m = mojolearn.SelfOrganizingMap(xdim=4, ydim=3, rlen=2, seed=2, **kw).fit(X)
        assert np.asarray(m.codes_).shape == (12, 4)
        assert np.all(np.isfinite(np.asarray(m.codes_)))
    m = mojolearn.SelfOrganizingMap(xdim=4, ydim=3, rlen=2, map=False).fit(X)
    assert m.cluster_labels_ is None and m.labels_ is None


def test_som_seed_determinism():
    X, _ = _blobs(n=300)
    a = mojolearn.SelfOrganizingMap(xdim=3, ydim=3, rlen=3, training="online", seed=5).fit(X)
    b = mojolearn.SelfOrganizingMap(xdim=3, ydim=3, rlen=3, training="online", random_state=5).fit(X)
    assert np.asarray(a.codes_).tobytes() == np.asarray(b.codes_).tobytes()


def test_som_refusals():
    X, _ = _blobs(n=50)
    with pytest.raises(ValueError, match="xdim"):
        mojolearn.SelfOrganizingMap(xdim=10, ydim=10).fit(X)  # 100 codes from 50 rows
    with pytest.raises(ValueError, match="distf"):
        mojolearn.SelfOrganizingMap(xdim=2, ydim=2, distf=7).fit(X)
    with pytest.raises(ValueError, match="neighborhood"):
        mojolearn.SelfOrganizingMap(xdim=2, ydim=2, neighborhood="mexican").fit(X)
    with pytest.raises(ValueError, match="training"):
        mojolearn.SelfOrganizingMap(xdim=2, ydim=2, training="stochastic").fit(X)
    with pytest.raises(ValueError, match="initf"):
        mojolearn.SelfOrganizingMap(xdim=2, ydim=2, init=True).fit(X)
    with pytest.raises(ValueError, match="alpha"):
        mojolearn.SelfOrganizingMap(xdim=2, ydim=2, alpha=0.05).fit(X)
    with pytest.raises(ValueError, match="importance"):
        mojolearn.SelfOrganizingMap(xdim=2, ydim=2, importance=np.array([1, 0, 1, 1], np.float32)).fit(X)
    with pytest.raises(ValueError, match="codes"):
        mojolearn.SelfOrganizingMap(xdim=2, ydim=2, codes=np.zeros((3, 4), np.float32)).fit(X)
    with pytest.raises(ValueError, match="seed or random_state"):
        mojolearn.SelfOrganizingMap(xdim=2, ydim=2, seed=1, random_state=1).fit(X)
    with pytest.raises((TypeError, ValueError)):
        mojolearn.SelfOrganizingMap(xdim=2, ydim=2, init=True, initf=lambda *a: None).fit(X)


def test_flowsom_metaclusters_planted_populations():
    X, cell = _blobs()
    m = mojolearn.FlowSOM(n_clusters=3, xdim=4, ydim=4, rlen=5, H=30, seed=3).fit(X)
    meta = np.asarray(m.metacluster_labels_)
    assert meta.shape == (600,) and np.array_equal(meta, np.asarray(m.labels_))
    # every planted population is one metacluster, and the three are different
    owner = [np.unique(meta[cell == c]) for c in range(3)]
    assert all(len(o) == 1 for o in owner) and len({int(o[0]) for o in owner}) == 3
    per_code = np.asarray(m.metaclustering_)
    assert per_code.shape == (16,)
    assert np.array_equal(meta, per_code[np.asarray(m.cluster_labels_)])
    cons = np.asarray(m.consensus_matrix_)
    assert cons.shape == (16, 16) and np.allclose(cons, cons.T) and np.all(np.diag(cons) == 1)
    assert np.all((cons >= 0) & (cons <= 1))
    edges = np.asarray(m.mst_edges_)
    assert edges.shape == (15, 2) and np.asarray(m.mst_lengths_).shape == (15,)
    assert set(edges[:, 1].tolist()) == set(range(1, 16))   # every code but the root joins once
    assert m.n_clusters_ == 3
    assert np.array_equal(np.asarray(m.predict(X[:40])), meta[:40])
    assert np.array_equal(np.asarray(m.fit_predict(X)), meta)


def test_flowsom_options_and_refusals():
    X, _ = _blobs(n=300)
    m = mojolearn.FlowSOM(n_clusters=2, K=4, H=8, resample_proportion=0.75, linkage="ward", xdim=3, ydim=3,
                          rlen=2, training="online", seed=1).fit(X)
    assert set(np.unique(np.asarray(m.metaclustering_)).tolist()) <= {0, 1}
    with pytest.raises(ValueError, match="n_clusters"):
        mojolearn.FlowSOM(n_clusters=20, xdim=3, ydim=3).fit(X)
    with pytest.raises(ValueError, match="linkage"):
        mojolearn.FlowSOM(n_clusters=2, xdim=3, ydim=3, linkage="median").fit(X)
    with pytest.raises(ValueError, match="resample_proportion"):
        mojolearn.FlowSOM(n_clusters=2, xdim=3, ydim=3, resample_proportion=0.0).fit(X)
    with pytest.raises(ValueError, match="K"):
        mojolearn.FlowSOM(n_clusters=2, K=9, xdim=3, ydim=3).fit(X)   # int(9 * 0.9) = 8 codes drawn
