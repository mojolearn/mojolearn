# SPDX-License-Identifier: Apache-2.0
"""Leiden at the Python boundary: what the old package's bindings/mojolearn/tests/test_leiden.py (last at e8b04101e1^)
checked there and no current file did (audit parity-tests E, chunk 8): the defaults get_params returns, the returned
attributes' types, fit_predict, the input forms (dense, CSR record, the (indptr, indices, n) tuple), reproducibility,
the leidenalg partition-type names, resolution=None, use_weights and directed, and the refusals in the core's words.
The numerics (quality_ of the labels, connected communities, CSR equal to dense, RBER as CPM, the KL qualities) are
the native check src/checks/native_tests/x_neighbors_leiden_check.mojo.

No expected value is computed with NumPy: NumPy only lays out the input graphs; expected values are the literals the
old test asserted or equalities of two calls. PARALLEL PLAN: every test is independent (`pytest -n <cores>`)."""
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402


def _two_triangles():
    a = np.zeros((6, 6), np.float32)
    for i, j in [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5), (2, 3)]:
        a[i, j] = a[j, i] = 1.0
    return a


def _blocks(n=60, k=3, seed=0):
    """k dense blocks with a few edges between them, weights 1..3 (input layout only)."""
    rng = np.random.default_rng(seed)
    block = np.arange(n) * k // n
    p = np.where(block[:, None] == block[None, :], 0.5, 0.02)
    m = np.triu(rng.random((n, n)) < p, 1)
    w = (1 + rng.integers(0, 3, (n, n))).astype(np.float32)
    a = np.where(m, w, 0).astype(np.float32)
    return a + a.T


def _csr(x):
    """The CSR record (indptr, indices, data, shape, format, nnz) of a dense matrix, rows ascending, columns ascending."""
    nz = x != 0
    data = x[nz].astype(np.float32)
    return SimpleNamespace(indptr=np.concatenate([[0], np.cumsum(nz.sum(axis=1))]).astype(np.int32),
                           indices=np.nonzero(nz)[1].astype(np.int32), data=data,
                           shape=tuple(int(s) for s in x.shape), format="csr", nnz=int(data.shape[0]))


def _tuple(x):
    """The (indptr, indices, n) CSR tuple: every edge weighs 1."""
    c = _csr(x)
    return (c.indptr, c.indices, x.shape[0])


def _connected(a, labels):
    for c in set(labels.tolist()):
        members = [i for i in range(len(labels)) if labels[i] == c]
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
    p = ml.Leiden().get_params()
    assert p["resolution"] == 1.0
    assert p["objective_function"] == "modularity"
    assert p["n_iterations"] == -1
    assert p["random_state"] == 0
    assert hasattr(ml, "Leiden")


def test_two_triangles_labels_and_attribute_types():
    m = ml.Leiden().fit(_two_triangles())
    labels = np.asarray(m.labels_)
    assert labels.dtype == np.int32 and labels.shape == (6,)
    assert labels.tolist() == [0, 0, 0, 1, 1, 1]
    assert m.n_communities_ == 2
    assert isinstance(m.quality_, float)
    assert abs(m.quality_ - 2 * (3 / 7 - 0.25)) < 1e-5
    assert isinstance(m.n_iterations_, int) and m.n_iterations_ >= 1


def test_fit_predict_returns_labels():
    a = _blocks()
    m = ml.Leiden(random_state=3)
    got = np.asarray(m.fit_predict(a))
    assert np.array_equal(got, np.asarray(m.labels_))
    assert got.min() == 0 and got.max() == m.n_communities_ - 1
    assert _connected(a, got)


@pytest.mark.parametrize("objective", ["modularity", "CPM", "cpm"])
def test_input_forms_agree(objective):
    a = _blocks()
    params = dict(resolution=0.5 if objective != "modularity" else 1.0, objective_function=objective)
    dense = np.asarray(ml.Leiden(**params).fit_predict(a))
    sparse = np.asarray(ml.Leiden(**params).fit_predict(_csr(a)))
    assert np.array_equal(dense, sparse)
    assert _connected(a, dense)
    b = (a != 0).astype(np.float32)
    from_tuple = np.asarray(ml.Leiden(**params).fit_predict(_tuple(b)))
    assert np.array_equal(from_tuple, np.asarray(ml.Leiden(**params).fit_predict(b)))


def test_reproducible_for_a_random_state():
    a = _blocks(seed=4)
    one = np.asarray(ml.Leiden(random_state=11).fit_predict(a))
    two = np.asarray(ml.Leiden(random_state=11).fit_predict(a))
    assert np.array_equal(one, two)


def test_cpm_resolution_splits():
    a = _blocks()
    coarse = ml.Leiden(resolution=0.05, objective_function="CPM").fit(a)
    fine = ml.Leiden(resolution=2.0, objective_function="CPM").fit(a)
    assert fine.n_communities_ >= coarse.n_communities_


@pytest.mark.parametrize("params, message", [
    (dict(objective_function="potts"), "objective_function must be 'modularity', 'CPM', 'RBER'"),
    (dict(n_iterations=0), "n_iterations must be a positive integer"),
])
def test_parameter_refusals(params, message):
    with pytest.raises(ValueError, match=message):
        ml.Leiden(**params).fit(_two_triangles())


def test_graph_refusals():
    a = _two_triangles()
    a[0, 1] = 2.0
    with pytest.raises(ValueError, match="symmetric"):
        ml.Leiden().fit(a)
    with pytest.raises(ValueError, match="no edges"):
        ml.Leiden().fit(np.zeros((4, 4), np.float32))
    with pytest.raises(ValueError):
        ml.Leiden().fit(np.zeros((3, 4), np.float32))


@pytest.mark.parametrize("name, word", [
    ("RBConfigurationVertexPartition", "modularity"), ("rbconfiguration", "modularity"),
    ("ModularityVertexPartition", "modularity"), ("CPMVertexPartition", "CPM"),
    ("RBERVertexPartition", "RBER"), ("rber", "RBER"),
])
def test_partition_type_names(name, word):
    a = _blocks()
    named = ml.Leiden(resolution=0.5, objective_function=name).fit(a)
    plain = ml.Leiden(resolution=0.5, objective_function=word).fit(a)
    assert np.array_equal(np.asarray(named.labels_), np.asarray(plain.labels_))
    assert named.quality_ == plain.quality_


@pytest.mark.parametrize("name, use_weights", [
    ("SignificanceVertexPartition", False), ("significance", False), ("Significance", False),
    ("SurpriseVertexPartition", True), ("surprise", True), ("Surprise", False),
])
def test_kl_partition_types_two_triangles(name, use_weights):
    """Significance 6 ln(15/7) and Surprise 7 D(6/7 || 6/15) on two triangles joined by one edge; resolution=None
    admitted (the stored hand values the old test asserted)."""
    got = ml.Leiden(resolution=None, objective_function=name, use_weights=use_weights).fit(_two_triangles())
    assert got.n_communities_ == 2
    assert list(np.asarray(got.labels_)) == [0, 0, 0, 1, 1, 1]
    expected = 4.5728403144 if "ignific" in name else 3.1377557897
    assert abs(got.quality_ - expected) < 1e-4 * expected


def test_kl_partition_types_on_blocks_and_the_tuple_form():
    a = _blocks()
    sig = ml.Leiden(objective_function="Significance", use_weights=False).fit(a)
    sur = ml.Leiden(objective_function="Surprise").fit(a)
    for m in (sig, sur):
        labels = np.asarray(m.labels_)
        assert labels.shape == (a.shape[0],) and labels.dtype == np.int32
        assert m.n_communities_ == int(labels.max()) + 1
        assert m.quality_ > 0.0 and m.n_iterations_ >= 1
    tup = ml.Leiden(objective_function="Significance").fit(_tuple(a))
    assert np.array_equal(np.asarray(tup.labels_), np.asarray(sig.labels_))
    assert tup.quality_ == sig.quality_


@pytest.mark.parametrize("params, message", [
    (dict(objective_function="Significance", use_weights=False, resolution=0.5), "has no resolution"),
    (dict(objective_function="Surprise", resolution=2.0), "has no resolution"),
    (dict(objective_function="SignificanceVertexPartition"), "unweighted graphs"),
])
def test_kl_partition_type_refusals(params, message):
    with pytest.raises(ValueError, match=message):
        ml.Leiden(**params).fit(_two_triangles())


def test_resolution_none_is_one():
    a = _blocks()
    none = ml.Leiden(resolution=None).fit(a)
    one = ml.Leiden(resolution=1.0).fit(a)
    assert np.array_equal(np.asarray(none.labels_), np.asarray(one.labels_))
    assert none.quality_ == one.quality_


def test_use_weights_and_directed():
    rng = np.random.default_rng(5)
    m = rng.random((80, 80)) < 0.08
    b = (m | m.T).astype(np.float32)
    np.fill_diagonal(b, 0)
    w = b * (1 + rng.integers(0, 4, size=(80, 80))).astype(np.float32)
    w = np.triu(w, 1)
    w = w + w.T
    edges = _tuple(w)
    ones = ml.Leiden().fit(edges)
    for form in (w, edges):
        unweighted = ml.Leiden(use_weights=False).fit(form)
        assert np.array_equal(np.asarray(unweighted.labels_), np.asarray(ones.labels_))
    base = np.asarray(ml.Leiden().fit(w).labels_)
    for directed in (None, True, False):
        assert np.array_equal(np.asarray(ml.Leiden(directed=directed).fit(w).labels_), base)
    with pytest.raises(ValueError, match="directed"):
        ml.Leiden(directed="yes").fit(w)
