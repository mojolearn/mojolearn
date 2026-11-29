# SPDX-License-Identifier: Apache-2.0
"""mojolearn.Leiden at the Python API boundary (lane leiden-umap-1, 2026-11-28): the input forms it admits, its
refusals, its parameters and the labels and attributes it returns. The kernels' numerical checks are native
(checks/native_tests/x_neighbors_leiden_check.mojo)."""
import numpy as np
import pytest

import mojolearn


def _two_triangles():
    a = np.zeros((6, 6), np.float32)
    for i, j in [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5), (2, 3)]:
        a[i, j] = a[j, i] = 1.0
    return a


def _blocks(n=60, k=3, seed=0):
    """k dense blocks with a few edges between them, weights 1..3."""
    rng = np.random.default_rng(seed)
    block = np.arange(n) * k // n
    p = np.where(block[:, None] == block[None, :], 0.5, 0.02)
    m = np.triu(rng.random((n, n)) < p, 1)
    w = (1 + rng.integers(0, 3, (n, n))).astype(np.float32)
    a = np.where(m, w, 0).astype(np.float32)
    return a + a.T


def _Csr(x):
    """CSR buffers as plain attributes (what the door reads), built with NumPy only: no SciPy, ever (Andrew,
    2026-11-28). Entries in row order, ascending column. An exact `types.SimpleNamespace`, the CSR record the graph
    admission reads by exact type (providers/python/family_public_lifecycle_pyapi_door.mojo `_graph_duck_shape`):
    a user-defined class is refused before any attribute read, because reading it could run its Python hooks
    (AGENTS.md "No calls back into Python"). A Python class here made every case refuse (verify smoke 681314a2cc)."""
    from types import SimpleNamespace
    nz = x != 0
    return SimpleNamespace(indptr=np.concatenate([[0], np.cumsum(nz.sum(axis=1))]).astype(np.int32),
                           indices=np.nonzero(nz)[1].astype(np.int32), data=x[nz].astype(np.float32),
                           shape=tuple(int(s) for s in x.shape), format="csr")


def _connected(a, labels):
    for c in np.unique(labels):
        members = np.flatnonzero(labels == c)
        seen, stack = {members[0]}, [members[0]]
        while stack:
            u = stack.pop()
            for v in members:
                if v not in seen and a[u, v] != 0:
                    seen.add(v)
                    stack.append(v)
        if len(seen) != len(members):
            return False
    return True


def test_defaults_and_params():
    m = mojolearn.Leiden()
    assert m.get_params()["resolution"] == 1.0
    assert m.get_params()["objective_function"] == "modularity"
    assert m.get_params()["n_iterations"] == -1
    assert m.get_params()["random_state"] == 0
    assert "Leiden" in mojolearn.__all__ or hasattr(mojolearn, "Leiden")


def test_two_triangles_labels_and_attributes():
    m = mojolearn.Leiden().fit(_two_triangles())
    labels = np.asarray(m.labels_)
    assert labels.dtype == np.int32 and labels.shape == (6,)
    assert labels.tolist() == [0, 0, 0, 1, 1, 1]
    assert m.n_communities_ == 2
    assert isinstance(m.quality_, float)
    assert abs(m.quality_ - 2 * (3 / 7 - 0.25)) < 1e-5
    assert isinstance(m.n_iterations_, int) and m.n_iterations_ >= 1


def test_fit_predict_returns_labels():
    a = _blocks()
    m = mojolearn.Leiden(random_state=3)
    got = np.asarray(m.fit_predict(a))
    assert np.array_equal(got, np.asarray(m.labels_))
    assert got.min() == 0 and got.max() == m.n_communities_ - 1
    assert _connected(a, got)


@pytest.mark.parametrize("objective", ["modularity", "CPM", "cpm"])
def test_input_forms_agree(objective):
    a = _blocks()
    params = dict(resolution=0.5 if objective != "modularity" else 1.0, objective_function=objective)
    dense = np.asarray(mojolearn.Leiden(**params).fit_predict(a))
    sparse = np.asarray(mojolearn.Leiden(**params).fit_predict(_Csr(a)))
    assert np.array_equal(dense, sparse)
    assert _connected(a, dense)
    # the (indptr, indices, n) tuple: every edge weighs 1
    b = (a != 0).astype(np.float32)
    csr = _Csr(b)
    from_tuple = np.asarray(mojolearn.Leiden(**params).fit_predict(
        (csr.indptr.astype(np.int32), csr.indices.astype(np.int32), b.shape[0])))
    assert np.array_equal(from_tuple, np.asarray(mojolearn.Leiden(**params).fit_predict(b)))


def test_reproducible_for_a_random_state():
    a = _blocks(seed=4)
    one = np.asarray(mojolearn.Leiden(random_state=11).fit_predict(a))
    two = np.asarray(mojolearn.Leiden(random_state=11).fit_predict(a))
    assert np.array_equal(one, two)


def test_n_iterations_bounds_the_run():
    m = mojolearn.Leiden(n_iterations=1).fit(_blocks())
    assert m.n_iterations_ == 1
    stable = mojolearn.Leiden(n_iterations=-1).fit(_blocks())
    assert stable.quality_ >= m.quality_


def test_cpm_resolution_splits():
    a = _blocks()
    coarse = mojolearn.Leiden(resolution=0.05, objective_function="CPM").fit(a)
    fine = mojolearn.Leiden(resolution=2.0, objective_function="CPM").fit(a)
    assert fine.n_communities_ >= coarse.n_communities_


@pytest.mark.parametrize("params, message", [
    (dict(objective_function="potts"), "objective_function must be 'modularity', 'CPM', 'RBER'"),
    (dict(n_iterations=0), "n_iterations must be a positive integer"),
])
def test_parameter_refusals(params, message):
    with pytest.raises(ValueError, match=message):
        mojolearn.Leiden(**params).fit(_two_triangles())


def test_graph_refusals():
    a = _two_triangles()
    a[0, 1] = 2.0
    with pytest.raises(ValueError, match="symmetric"):
        mojolearn.Leiden().fit(a)
    with pytest.raises(ValueError, match="no edges"):
        mojolearn.Leiden().fit(np.zeros((4, 4), np.float32))
    with pytest.raises(ValueError):
        mojolearn.Leiden().fit(np.zeros((3, 4), np.float32))



@pytest.mark.parametrize("name, word", [
    ("RBConfigurationVertexPartition", "modularity"), ("rbconfiguration", "modularity"),
    ("ModularityVertexPartition", "modularity"), ("CPMVertexPartition", "CPM"),
])
def test_partition_type_names(name, word):
    # lane sc-cyto-1: Scanpy's `partition_type` names select the same quality as the word they stand for
    a = _blocks()
    named = mojolearn.Leiden(resolution=0.5, objective_function=name).fit(a)
    plain = mojolearn.Leiden(resolution=0.5, objective_function=word).fit(a)
    assert np.array_equal(np.asarray(named.labels_), np.asarray(plain.labels_))
    assert named.quality_ == plain.quality_


@pytest.mark.parametrize("name, use_weights", [
    ("SignificanceVertexPartition", False), ("significance", False), ("Significance", False),
    ("SurpriseVertexPartition", True), ("surprise", True), ("Surprise", False),
])
def test_kl_partition_types_two_triangles(name, use_weights):
    """Lane ref-gaps-3: leidenalg's Significance and Surprise split two triangles joined by one edge into the
    triangles. Their qualities there (n = 6, m = 7, C(6, 2) = 15): Significance 2 C(3, 2) D(1 || 7/15) =
    6 ln(15/7); Surprise 7 D(6/7 || 6/15). resolution=None is admitted (Scanpy's form)."""
    got = mojolearn.Leiden(resolution=None, objective_function=name, use_weights=use_weights).fit(_two_triangles())
    assert got.n_communities_ == 2
    assert list(np.asarray(got.labels_)) == [0, 0, 0, 1, 1, 1]
    # stored values (hand-derived from the formulas above, ten digits): 6 ln(15/7); 7 [(6/7) ln(15/7) + (1/7) ln(5/21)]
    expected = 4.5728403144 if "ignific" in name else 3.1377557897
    assert abs(got.quality_ - expected) < 1e-4 * expected


def test_kl_partition_types_on_blocks():
    a = _blocks()
    sig = mojolearn.Leiden(objective_function="Significance", use_weights=False).fit(a)
    sur = mojolearn.Leiden(objective_function="Surprise").fit(a)
    for m in (sig, sur):
        labels = np.asarray(m.labels_)
        assert labels.shape == (a.shape[0],) and labels.dtype == np.int32
        assert m.n_communities_ == int(labels.max()) + 1
        assert m.quality_ > 0.0 and m.n_iterations_ >= 1
    # the unweighted CSR tuple is admitted for Significance at the default use_weights
    nz = a != 0
    indptr = np.concatenate([[0], np.cumsum(nz.sum(axis=1))]).astype(np.int32)
    indices = np.nonzero(nz)[1].astype(np.int32)
    tup = mojolearn.Leiden(objective_function="Significance").fit((indptr, indices, a.shape[0]))
    assert np.array_equal(np.asarray(tup.labels_), np.asarray(sig.labels_))
    assert tup.quality_ == sig.quality_


@pytest.mark.parametrize("params, message", [
    (dict(objective_function="Significance", use_weights=False, resolution=0.5), "has no resolution"),
    (dict(objective_function="Surprise", resolution=2.0), "has no resolution"),
    (dict(objective_function="SignificanceVertexPartition"), "unweighted graphs"),
])
def test_kl_partition_type_refusals(params, message):
    with pytest.raises(ValueError, match=message):
        mojolearn.Leiden(**params).fit(_two_triangles())


def test_resolution_none_is_one():
    a = _blocks()
    none = mojolearn.Leiden(resolution=None).fit(a)
    one = mojolearn.Leiden(resolution=1.0).fit(a)
    assert np.array_equal(np.asarray(none.labels_), np.asarray(one.labels_))
    assert none.quality_ == one.quality_


def test_rber_is_cpm_at_the_density_scaled_resolution():
    """Lane ref-gaps-1: leidenalg's RBERVertexPartition is CPM with resolution * density, density = the total
    edge weight over n (n - 1) / 2 (C(N_c, 2) and N_c^2 / 2 differ by a constant over the partition)."""
    a = _blocks()
    n = a.shape[0]
    density = np.float64(np.triu(np.asarray(a, np.float64)).sum()) / (n * (n - 1) / 2.0)
    for name in ("RBER", "RBERVertexPartition", "rber"):
        rber = mojolearn.Leiden(resolution=0.5, objective_function=name).fit(a)
        cpm = mojolearn.Leiden(resolution=float(np.float32(0.5 * density)), objective_function="CPM").fit(a)
        assert np.array_equal(np.asarray(rber.labels_), np.asarray(cpm.labels_))
        assert rber.quality_ == cpm.quality_


def test_use_weights_and_directed():
    """Lane sc-cyto-2: use_weights=False equals the fit of the same edges at weight 1 (dense and CSR forms);
    directed admits None, True and False with the same partition (the graph is symmetric); other values refused."""
    rng = np.random.default_rng(5)
    M = rng.random((80, 80)) < 0.08
    B = (M | M.T).astype(np.float32)
    np.fill_diagonal(B, 0)
    W = B * (1 + rng.integers(0, 4, size=(80, 80))).astype(np.float32)
    W = np.triu(W, 1)
    W = W + W.T
    edges = (np.concatenate([[0], np.cumsum((W != 0).sum(1))]).astype(np.int32), np.nonzero(W)[1].astype(np.int32),
             80)
    ones = mojolearn.Leiden().fit(edges)  # the tuple form: every edge weighs 1
    for form in (W, edges):
        unw = mojolearn.Leiden(use_weights=False).fit(form)
        assert np.array_equal(np.asarray(unw.labels_), np.asarray(ones.labels_))
    base = np.asarray(mojolearn.Leiden().fit(W).labels_)
    for directed in (None, True, False):
        assert np.array_equal(np.asarray(mojolearn.Leiden(directed=directed).fit(W).labels_), base)
    with pytest.raises(ValueError, match="directed"):
        mojolearn.Leiden(directed="yes").fit(W)
