# SPDX-License-Identifier: Apache-2.0
"""UMAP from a supplied neighbor graph (`UMAP.fit(X, graph=...)`): the Python
boundary (inputs, refusals, returned objects). The kernels' row body and the
host/device agreement are the Mojo check umap/checks/supplied_graph_check.mojo."""

import os

import numpy as np
import pytest

import mojolearn
from mojolearn import UMAP


MODE = os.environ.get("MOJOLEARN_NUMERIC_MODE", "identical")


def _rows(n=60, d=5, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 3, (3, d))
    return (centers[np.arange(n) % 3] + rng.normal(0, 1, (n, d))).astype(np.float32)


def _same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def _umap(**kwargs):
    return UMAP(n_neighbors=8, n_epochs=20, random_state=5, numeric_mode=MODE, **kwargs)


def test_connectivities_graph_gives_the_fit_from_x():
    # A fit's own fuzzy graph laid out again: the layout stage of the fit from X, so the same embedding bits.
    x = _rows()
    direct = _umap().fit(x)
    again = _umap().fit(None, graph=direct.graph_)
    assert _same(again.embedding_, direct.embedding_)
    assert again.n_features_in_ == x.shape[0]
    assert again.a_ == direct.a_ and again.b_ == direct.b_
    for got, want in zip(again.graph_, direct.graph_):
        assert _same(got, want)


def test_precomputed_distances_give_the_fit_from_x():
    # The k-NN distances of the same exact search: the fuzzy set and the layout of the fit from X.
    x = _rows()
    distances, connectivities = mojolearn.neighbors_graph(x, n_neighbors=8, numeric_mode=MODE)
    direct = _umap().fit(x)
    model = _umap(metric="precomputed")
    z = model.fit_transform(None, graph=distances)
    assert _same(z, direct.embedding_)
    for got, want in zip(model.graph_, connectivities):
        assert _same(got, want)


def test_scipy_csr_graph_and_x_for_transform():
    sp = pytest.importorskip("scipy.sparse")
    x = _rows()
    _, (indptr, indices, data) = mojolearn.neighbors_graph(x, n_neighbors=8, numeric_mode=MODE)
    n = x.shape[0]
    graph = sp.csr_matrix((np.asarray(data), np.asarray(indices), np.asarray(indptr)), shape=(n, n))
    model = _umap().fit(x, graph=graph)
    assert model.embedding_.shape == (n, 2) and model.n_features_in_ == x.shape[1]
    assert np.asarray(model.transform(x[:4])).shape == (4, 2)


def test_transform_without_x_is_refused_by_name():
    model = _umap().fit(None, graph=_umap().fit(_rows()).graph_)
    with pytest.raises(ValueError, match="fitted from a graph without X"):
        model.transform(_rows()[:3])


def test_refusals():
    x = _rows()
    graph = _umap().fit(x).graph_
    distances, _ = mojolearn.neighbors_graph(x, n_neighbors=8, numeric_mode=MODE)
    with pytest.raises(TypeError, match="SciPy CSR matrix"):
        _umap().fit(None, graph=np.eye(4, dtype=np.float32))
    with pytest.raises(ValueError, match="rows but the graph has"):
        _umap().fit(x[:10], graph=graph)
    with pytest.raises(ValueError, match="takes no target y"):
        _umap().fit(None, np.zeros(x.shape[0], dtype=np.int64), graph=graph)
    with pytest.raises(ValueError, match="init='pca' needs the rows X"):
        _umap(init="pca").fit(None, graph=graph)
    with pytest.raises(ValueError, match="no X"):
        _umap(metric="precomputed").fit(x, graph=distances)
    # the refusals below are raised inside the kernels' entry (their class is the native error's)
    with pytest.raises(Exception, match="needs at least n_neighbors - 1"):
        UMAP(n_neighbors=12, n_epochs=5, metric="precomputed", numeric_mode=MODE).fit(None, graph=distances)
    with pytest.raises(Exception, match="takes its distances from graph="):
        _umap(metric="precomputed").fit(x)
    indptr, indices, data = (np.asarray(a) for a in distances)
    bad = data.copy()
    bad[3] = -1.0
    with pytest.raises(Exception, match="negative or not finite"):
        _umap(metric="precomputed").fit(None, graph=(indptr, indices, bad))
    # an asymmetric connectivities graph: the layout's own refusal
    gi, gj, gw = (np.asarray(a).copy() for a in graph)
    gw[0] = gw[0] + np.float32(0.25)
    with pytest.raises(Exception, match="symmetric"):
        _umap().fit(None, graph=(gi, gj, gw))


def test_fit_from_x_is_unchanged_by_the_keyword():
    x = _rows()
    assert _same(_umap().fit(x).embedding_, _umap().fit(x, graph=None).embedding_)
