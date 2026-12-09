# SPDX-License-Identifier: Apache-2.0
"""Parity audit E (chunk 3): AgglomerativeClustering's public boundary as the old test_hierarchy_attribute_connection.py
and test_hierarchy_sparse_boundary.py checked it (bindings/mojolearn/tests/ at e8b04101e1^): the fitted fields after a
fit (none before it), and a sparse connectivity matrix admitted in every SciPy format. SciPy only prepares the input
storage before the public call. The old module-connection context and the Python scalar-hook admission of DOK / LIL
containers were mechanisms of the old package and are gone with it.

PARALLEL PLAN: independent tests (the formats are separate cases): `pytest -n <cores>`."""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402


def test_fit_publishes_fitted_fields():
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1], [8, 8], [8, 9], [9, 8], [9, 9]], dtype=np.float32)
    model = ml.AgglomerativeClustering(n_clusters=2)
    with pytest.raises(AttributeError):
        _ = model.labels_
    assert model.fit(x) is model
    labels = np.asarray(model.labels_)
    assert labels.shape == (8,) and set(labels.tolist()) == {0, 1}
    assert np.asarray(model.children_).shape == (7, 2)
    assert model.n_leaves_ == 8


@pytest.mark.parametrize("format", ["csr", "csc", "bsr", "coo", "dia", "dok", "lil"])
def test_sparse_connectivity_in_every_format(format):
    sparse = pytest.importorskip("scipy.sparse")
    dense = np.array([[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]], dtype=np.float32)
    graph = sparse.csr_matrix(dense).asformat(format)
    x = np.array([[0, 0], [1, 0], [5, 0], [6, 0]], dtype=np.float32)
    model = ml.AgglomerativeClustering(n_clusters=2, linkage="single", connectivity=graph)
    assert model.fit(x) is model
    assert np.asarray(model.children_).shape == (3, 2)
    assert np.asarray(model.labels_).shape == (4,)
