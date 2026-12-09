# SPDX-License-Identifier: Apache-2.0
"""Parity audit E (chunk 3): a saved IVF-Flat index and a saved embedding table, as the old
test_ivf_embedding_cpu_inference.py checked them (bindings/mojolearn/tests/ at e8b04101e1^): save / load round trips
every array and parameter; a cast, a short member or an unordered list in the file is refused; a changed metric is
refused at search and extend; extend before a fit and at another width is refused; a copy does not alias; one extend
equals two; a saved index and a saved table answer the same bytes on the CPU through host_model, which has no
training entry. The old hand-assembled index (attribute assignment on the Python owner) is replaced by a fitted one.
The brute-force and list-layout numerics are src/checks/native_tests/ivf_host_brute_force.mojo and
ann_ivf_surface.mojo; python_capi/tests/test_parity_ivf.py is the search surface.

IVFIndex has GPU kernels only: its tests skip by name on a CPU column. Files are edited with NumPy's own .npz reader
and writer (storage only).

PARALLEL PLAN: independent tests (each writes only under its own tmp_path): `pytest -n <cores>`."""
import copy

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

ARRAYS = ("centers_", "center_norms_", "list_offsets_", "list_indices_", "list_data_")


def _gpu():
    if ml.column().get("device") != "gpu":
        pytest.skip("IVFIndex has GPU kernels only; this column is %r" % ml.column().get("device"))


def _index(n=512, dim=8, seed=2, **kw):
    x = np.random.default_rng(seed).standard_normal((n, dim)).astype(np.float32)
    settings = dict(n_lists=8, n_probes=3, n_neighbors=5, random_state=1)
    settings.update(kw)
    return ml.IVFIndex(**settings).fit(x), x


def _members(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def test_ivf_save_load_round_trips_every_array(tmp_path):
    _gpu()
    m, _ = _index(metric="euclidean", random_state=5)
    path = tmp_path / "ivf.npz"
    m.save(path)
    back = ml.IVFIndex.load(path)
    for name in ARRAYS:
        assert np.asarray(getattr(back, name)).tobytes() == np.asarray(getattr(m, name)).tobytes(), name
    p = back.get_params()
    assert (p["n_lists"], p["n_probes"], p["n_neighbors"], p["metric"], p["random_state"]) == (8, 3, 5, "euclidean", 5)
    assert back.metric_code_ == 1


def test_ivf_load_refuses_a_cast_and_a_shape(tmp_path):
    _gpu()
    m, _ = _index()
    path = tmp_path / "ivf.npz"
    m.save(path)
    members = _members(path)
    cast = dict(members, list_indices=members["list_indices"].astype(np.int64))
    np.savez(tmp_path / "cast.npz", **cast)
    with pytest.raises(ValueError, match="refusing to cast"):
        ml.IVFIndex.load(tmp_path / "cast.npz")
    short = dict(members, list_indices=members["list_indices"][:-1])
    np.savez(tmp_path / "short.npz", **short)
    with pytest.raises(ValueError, match="not"):
        ml.IVFIndex.load(tmp_path / "short.npz")


def test_ivf_search_refuses_an_unordered_or_repeated_list(tmp_path):
    _gpu()
    m, x = _index()
    path = tmp_path / "ivf.npz"
    m.save(path)
    members = _members(path)
    offsets = members["list_offsets"]
    first = int(np.argmax(np.diff(offsets) >= 2))  # a list holding at least two rows
    lo = int(offsets[first])
    swapped = members["list_indices"].copy()
    swapped[lo], swapped[lo + 1] = swapped[lo + 1], swapped[lo]
    np.savez(tmp_path / "swapped.npz", **dict(members, list_indices=swapped))
    with pytest.raises(Exception, match="ascending"):
        ml.host_model(str(tmp_path / "swapped.npz")).search(x[:2])
    twice = members["list_indices"].copy()
    twice[lo + 1] = twice[lo]
    np.savez(tmp_path / "twice.npz", **dict(members, list_indices=twice))
    with pytest.raises(Exception, match="stored twice|ascending"):
        ml.host_model(str(tmp_path / "twice.npz")).search(x[:2])


def test_ivf_search_refuses_a_metric_the_index_was_not_built_under():
    _gpu()
    m, x = _index(metric="euclidean")
    m.set_params(metric="sqeuclidean")
    with pytest.raises(ValueError, match="metric differs from the fitted index"):
        m.search(x[:1])


def test_embedding_save_load_round_trips(tmp_path):
    w = np.random.default_rng(1).standard_normal((8, 3)).astype(np.float32)
    e = ml.Embedding(8, 3, padding_idx=2, weight=w, plan="sort", numeric_mode="identical")
    path = tmp_path / "emb"
    e.save(path)
    back = ml.Embedding.load(path)
    assert np.asarray(back.weight).tobytes() == w.tobytes()
    p = back.get_params()
    assert (back.padding_idx, p["plan"], p["numeric_mode"]) == (2, "sort", "identical")
    ml.Embedding(8, 3, weight=w, numeric_mode="identical").save(path)
    assert ml.Embedding.load(path).padding_idx is None


def test_a_saved_host_index_searches_the_same_bytes(tmp_path):
    _gpu()
    m, _ = _index()
    q = np.random.default_rng(3).standard_normal((16, 8)).astype(np.float32)
    d0, i0 = m.search(q)
    path = tmp_path / "ivf"
    m.save(path)
    h = ml.host_model(str(path))
    assert h.vendor_used() == "cpu"
    d1, i1 = h.search(q)
    assert np.asarray(d1).tobytes() == np.asarray(d0).tobytes()
    assert np.asarray(i1).tobytes() == np.asarray(i0).tobytes()
    assert np.asarray(h.n_candidates_).tobytes() == np.asarray(m.n_candidates_).tobytes()


def test_a_saved_table_looks_up_on_the_cpu_and_has_no_training_entry(tmp_path):
    w = np.random.default_rng(4).standard_normal((16, 4)).astype(np.float32)
    ids = np.array([3, 0, 15, 3, 7], np.int32)
    path = tmp_path / "emb"
    ml.Embedding(16, 4, weight=w, numeric_mode="identical").save(path)
    h = ml.host_model(str(path))
    assert np.asarray(h.forward(ids)).tobytes() == w[ids].tobytes()  # a gather: the rows themselves
    with pytest.raises(Exception, match="no training entry"):
        h.backward(ids, np.zeros((5, 4), np.float32))


def test_extend_refuses_without_an_index_on_another_width_and_on_a_changed_metric():
    with pytest.raises(ValueError, match="before extend"):
        ml.IVFIndex(n_lists=2, n_probes=1).extend(np.zeros((2, 3), np.float32))
    _gpu()
    m, _ = _index(dim=3)
    with pytest.raises(ValueError, match="features"):
        m.extend(np.zeros((2, 4), np.float32))
    m.set_params(metric="euclidean")
    with pytest.raises(ValueError, match="metric does not name the metric this index was built under"):
        m.extend(np.zeros((2, 3), np.float32))


def test_a_copy_copies_and_does_not_alias():
    _gpu()
    m, _ = _index()
    c = copy.deepcopy(m)
    for name in ARRAYS:
        assert np.asarray(getattr(c, name)).tobytes() == np.asarray(getattr(m, name)).tobytes()
        assert getattr(c, name) is not getattr(m, name)
    assert c._handle != m._handle


def test_extend_one_call_equals_two_calls_and_the_host_index(tmp_path):
    _gpu()
    x = np.random.default_rng(6).standard_normal((600, 6)).astype(np.float32)
    base = ml.IVFIndex(n_lists=8, n_probes=3, n_neighbors=5, random_state=2).fit(x[:400])
    one = copy.deepcopy(base).extend(x[400:600])
    two = copy.deepcopy(base).extend(x[400:480])
    first = np.asarray(two.extend_labels_).copy()
    two.extend(x[480:600])
    for name in ("list_offsets_", "list_indices_", "list_data_"):
        assert np.asarray(getattr(one, name)).tobytes() == np.asarray(getattr(two, name)).tobytes(), name
    assert np.concatenate([first, np.asarray(two.extend_labels_)]).tobytes() == np.asarray(one.extend_labels_).tobytes()
    ids, offs = np.asarray(one.list_indices_), np.asarray(one.list_offsets_)
    for l in range(8):
        assert np.all(np.diff(ids[offs[l]:offs[l + 1]]) > 0), l
    assert sorted(ids.tolist()) == list(range(600))
    base.save(tmp_path / "ivf")
    hx = ml.host_model(str(tmp_path / "ivf")).extend(x[400:600])
    for name in ("list_offsets_", "list_indices_", "list_data_"):
        assert np.asarray(getattr(hx, name)).tobytes() == np.asarray(getattr(one, name)).tobytes(), name
    d0, i0 = one.search(x[:16])
    d1, i1 = hx.search(x[:16])
    assert np.asarray(d0).tobytes() == np.asarray(d1).tobytes()
    assert np.asarray(i0).tobytes() == np.asarray(i1).tobytes()
