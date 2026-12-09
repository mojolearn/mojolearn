# SPDX-License-Identifier: Apache-2.0
"""The neighbors, cluster, kernel and ANN estimators at the Python boundary: what the old package's
bindings/mojolearn/tests/ test_neighbors_cluster_device_boundary.py, test_neighbors_sparse_input.py,
test_neighbors_graph.py and test_peer1_provider_boundary.py (last at e8b04101e1^) checked there and no current file did
(audit parity-tests E, chunk 5).

- `device`: a constructor parameter whose default is None (get_params answers what was passed), an unknown value
  refused in the core's words at construction and at set_params, None running on this library's column, this column's
  own device accepted and the other column's refused in words, get_params / clone / pickle carrying it, a loaded model
  on the default device, `check` leaving the estimator as it was, and the Python work of one call not growing with the
  rows. (The old package ran a second column's binaries in the same process; the C library runs one column, so those
  rows are the core verify's, src/core/verify_table_cluster.mojo.)
- a sparse X (CSR and CSC) answers its dense twin's bytes;
- `neighbors_graph`'s CSR outputs and refusals, UMAP's `graph_`;
- the precomputed KernelRidge's multi-output answer, IVFIndex.extend of strided rows and its refusal leaving the index
  as it was, the ignored-but-checked y of Nystroem / RBFSampler, KernelRidge's column-vector y warning, the ANN indexes'
  repeated and filtered searches, and the returned arrays' types.

No expected value is computed with NumPy: NumPy lays out inputs (random points, a CSR of a dense array) and compares
answers with each other. Expected numbers are the old tests' literals. PARALLEL PLAN: every test is independent
(`pytest -n <cores>`)."""
import pickle
import sys
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

COLUMN = ml.column()
OTHER_DEVICE = "gpu" if COLUMN["device"] == "cpu" else "cpu"
OTHER_DEVICE_TEXT = ("device='gpu' needs a GPU build of mojolearn" if COLUMN["device"] == "cpu"
                     else "device='cpu' runs on the CPU column")


def blobs(rows=240, cols=5, centers=3, seed=7):
    rng = np.random.default_rng(seed)
    means = rng.normal(0.0, 6.0, size=(centers, cols)).astype(np.float32)
    x = means[np.arange(rows) % centers] + rng.normal(0.0, 1.0, size=(rows, cols)).astype(np.float32)
    return np.ascontiguousarray(x, dtype=np.float32)


class Case:
    def __init__(self, name, build, methods):
        self.name, self.build, self.methods = name, build, methods

    def __repr__(self):
        return self.name


CASES = [
    Case("GaussianMixture", lambda **kw: ml.GaussianMixture(n_components=3, random_state=0, **kw),
         ("predict", "predict_proba", "score_samples")),
    Case("GaussianMixture-diag",
         lambda **kw: ml.GaussianMixture(n_components=3, covariance_type="diag", random_state=0, **kw),
         ("predict", "predict_proba", "score_samples")),
    Case("BayesianGaussianMixture", lambda **kw: ml.BayesianGaussianMixture(n_components=3, random_state=0, **kw),
         ("predict", "predict_proba", "score_samples")),
    Case("MiniBatchKMeans", lambda **kw: ml.MiniBatchKMeans(n_clusters=3, random_state=0, **kw), ("predict", "transform")),
    Case("BisectingKMeans", lambda **kw: ml.BisectingKMeans(n_clusters=3, random_state=0, **kw), ("predict",)),
    Case("MeanShift", lambda **kw: ml.MeanShift(bandwidth=4.0, **kw), ("predict",)),
    Case("OPTICS", lambda **kw: ml.OPTICS(min_samples=5, **kw), ("fit_predict",)),
    Case("AffinityPropagation", lambda **kw: ml.AffinityPropagation(random_state=0, **kw), ("predict",)),
    Case("DBSCAN", lambda **kw: ml.DBSCAN(eps=2.5, min_samples=4, **kw), ("fit_predict",)),
    Case("DBSCAN-prediction-data", lambda **kw: ml.DBSCAN(eps=2.5, min_samples=4, prediction_data=True, **kw),
         ("predict",)),
    Case("KernelDensity", lambda **kw: ml.KernelDensity(bandwidth=1.5, **kw), ("score_samples",)),
    Case("HDBSCAN", lambda **kw: ml.HDBSCAN(min_cluster_size=8, **kw), ("fit_predict",)),
    Case("KMeans", lambda **kw: ml.KMeans(n_clusters=3, random_state=0, **kw), ("predict", "transform")),
]
IDS = [case.name for case in CASES]


def answers(model, case, x):
    return [np.asarray(getattr(model, method)(x)) for method in case.methods]


# ---- device (test_neighbors_cluster_device_boundary.py)


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_device_is_a_constructor_parameter_with_default_none(case):
    assert case.build().get_params()["device"] is None
    assert case.build(device=None).get_params()["device"] is None
    assert case.build(device=COLUMN["device"]).get_params()["device"] == COLUMN["device"]
    names = type(case.build())._get_param_names()
    assert "device" in names and sorted(names) == list(names)


@pytest.mark.parametrize("case", CASES, ids=IDS)
@pytest.mark.parametrize("bad", ["tpu", "GPU", " cpu", "", "None", 0, False, b"cpu"])
def test_unknown_device_is_refused_in_words_at_construction_and_set_params(case, bad):
    with pytest.raises(ValueError, match="device must be 'gpu', 'cpu' or None, got"):
        case.build(device=bad)
    model = case.build()
    with pytest.raises(ValueError, match="device must be 'gpu', 'cpu' or None, got"):
        model.set_params(device=bad)
    assert model.get_params()["device"] is None


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_default_device_is_this_librarys_column(case):
    x = blobs()
    model = case.build().fit(x)
    assert model.vendor_used() == COLUMN["vendor"]
    assert model.get_params()["device"] is None  # what was passed, not what it resolved to
    assert answers(model, case, x)[0].shape[0] == len(x)


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_this_columns_device_runs_and_the_other_is_refused_in_words(case):
    x = blobs()
    model = case.build(device=COLUMN["device"]).fit(x)
    assert model.vendor_used() == COLUMN["vendor"] and model.get_params()["device"] == COLUMN["device"]
    assert answers(model, case, x)[0].shape[0] == len(x)
    with pytest.raises(ValueError, match=OTHER_DEVICE_TEXT):
        case.build(device=OTHER_DEVICE)


@pytest.mark.parametrize("case", CASES, ids=IDS)
@pytest.mark.parametrize("given", ["none", "column"])
def test_clone_and_pickle_carry_the_device(case, given):
    device = None if given == "none" else COLUMN["device"]
    x = blobs()
    model = case.build(device=device).fit(x)
    expected = answers(model, case, x)
    rebuilt = type(model)(**model.get_params())
    assert rebuilt.get_params() == model.get_params()
    assert rebuilt.get_params()["device"] == device  # None stays None
    assert rebuilt.fit(x).vendor_used() == COLUMN["vendor"]
    try:
        from sklearn.base import clone
    except ImportError:
        clone = None
    if clone is not None:
        cloned = clone(model)
        assert cloned.get_params()["device"] == device
        assert cloned.fit(x).vendor_used() == COLUMN["vendor"]
    restored = pickle.loads(pickle.dumps(model))
    assert restored.get_params()["device"] == device
    for got, want in zip(answers(restored, case, x), expected):
        assert np.array_equal(got, want)
    assert restored.vendor_used() == COLUMN["vendor"]


def test_a_saved_model_loads_on_the_default_device(tmp_path):
    case = CASES[0]  # GaussianMixture writes a model file
    x = blobs()
    model = case.build(device=COLUMN["device"]).fit(x)
    path = str(tmp_path / "model.mojolearn")
    model.save(path)
    loaded = type(model).load(path)
    assert loaded.get_params()["device"] is None
    assert loaded.vendor_used() == COLUMN["vendor"]
    assert answers(loaded, case, x)[0].shape[0] == len(x)


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_check_leaves_the_estimator_as_it_was(case):
    x = blobs()
    model = case.build().fit(x)
    before = answers(model, case, x)[0]
    result = model.check(x, method=case.methods[0])
    assert isinstance(result, dict) and isinstance(result["ran"], bool)
    if result["ran"]:
        assert result["verdict"]["match"]
    assert model.get_params()["device"] is None and model.vendor_used() == COLUMN["vendor"]
    assert np.array_equal(answers(model, case, x)[0], before)


def _python_events(call):
    """Python-level events while `call` runs: every Python function call and every C function called from a Python
    frame."""
    counts = {"call": 0, "c_call": 0}

    def profile(frame, event, arg):
        if event in counts:
            counts[event] += 1

    sys.setprofile(profile)
    try:
        call()
    finally:
        sys.setprofile(None)
    return counts


@pytest.mark.parametrize("case", CASES, ids=IDS)
@pytest.mark.parametrize("given", ["none", "column"])
def test_python_work_per_call_does_not_grow_with_rows(case, given):
    device = None if given == "none" else COLUMN["device"]
    counts = {}
    for name, x in (("small", blobs(rows=96)), ("large", blobs(rows=8192))):
        model = case.build(device=device)
        model.fit(x)  # the first operation resolves everything resolved once
        counts[name] = (_python_events(lambda: model.fit(x)),
                        _python_events(lambda: getattr(model, case.methods[0])(x)))
    assert counts["small"] == counts["large"]


# ---- sparse X (test_neighbors_sparse_input.py)


def _sparse(x, fmt):
    """A CSR or CSC record of the dense array `x` (layout only; the runtime reads any object with these fields)."""
    major = x if fmt == "csr" else x.T
    rows, cols = np.nonzero(major)
    indptr = np.zeros(major.shape[0] + 1, dtype=np.int32)
    indptr[1:] = np.cumsum(np.bincount(rows, minlength=major.shape[0]))
    data = np.ascontiguousarray(major[rows, cols], dtype=np.float32)
    return SimpleNamespace(data=data, indices=cols.astype(np.int32), indptr=indptr, shape=x.shape, format=fmt,
                           nnz=int(data.size))


def _sparse_data(n=120, d=6, seed=8):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d)).astype(np.float32)
    x[rng.random(size=(n, d)) < 0.5] = 0.0
    return x, (x[:, 0] > 0).astype(np.int64), (x[:, 1] + 0.5 * x[:, 2]).astype(np.float32)


def _same(a, b):
    if isinstance(a, tuple):
        return all(_same(u, v) for u, v in zip(a, b))
    return np.asarray(a).tobytes() == np.asarray(b).tobytes()


SPARSE_CASES = [
    ("SVC", lambda: ml.SVC(C=0.5), "yc", lambda m, q: (m.decision_function(q), m.predict(q))),
    ("SVR", lambda: ml.SVR(C=0.5), "yr", lambda m, q: m.predict(q)),
    ("KernelRidge", lambda: ml.KernelRidge(alpha=1.0, kernel="rbf", gamma=0.2), "yr", lambda m, q: m.predict(q)),
    ("Nystroem", lambda: ml.Nystroem(n_components=16, random_state=1), None, lambda m, q: m.transform(q)),
    ("RBFSampler", lambda: ml.RBFSampler(n_components=16, random_state=1), None, lambda m, q: m.transform(q)),
    ("KNeighborsClassifier", lambda: ml.KNeighborsClassifier(n_neighbors=5), "yc", lambda m, q: m.predict(q)),
    ("KNeighborsRegressor", lambda: ml.KNeighborsRegressor(n_neighbors=5), "yr", lambda m, q: m.predict(q)),
    ("NearestNeighbors", lambda: ml.NearestNeighbors(n_neighbors=4), None, lambda m, q: tuple(m.kneighbors(q))),
    ("KernelDensity", lambda: ml.KernelDensity(bandwidth=0.8), None, lambda m, q: m.score_samples(q)),
]


@pytest.mark.parametrize("name, make, target, probe", SPARSE_CASES, ids=[c[0] for c in SPARSE_CASES])
def test_sparse_is_its_dense_twin(name, make, target, probe):
    x, yc, yr = _sparse_data()
    y = {"yc": yc, "yr": yr, None: None}[target]
    args = () if y is None else (y,)
    dense = make().fit(x, *args)
    sparse = make().fit(_sparse(x, "csr"), *args)
    q = np.ascontiguousarray(x[:40])
    assert _same(probe(dense, q), probe(sparse, _sparse(q, "csr")))
    assert _same(probe(dense, q), probe(sparse, _sparse(q, "csc")))


# ---- neighbors_graph and UMAP.graph_ (test_neighbors_graph.py)

_GX = np.random.default_rng(5).standard_normal((300, 6)).astype(np.float32)


def _dense_of(indptr, indices, data, n):
    out = np.zeros((n, n), dtype=np.float32)
    out[np.repeat(np.arange(n), np.diff(indptr)), indices] = data
    return out


def test_neighbors_graph_csr_forms():
    dist, conn = ml.neighbors_graph(_GX, 8)
    ip, ix, dv = np.asarray(dist.indptr), np.asarray(dist.indices), np.asarray(dist.data)
    # the core's documented forms: indptr int64, indices int32, data float32 (src/core/schema/functions/ann.json)
    assert ip.dtype == np.int64 and ix.dtype == np.int32 and dv.dtype == np.float32
    assert tuple(dist.shape) == (300, 300)
    assert ip.shape == (301,) and ip[-1] == 300 * 7 and ix.shape == dv.shape == (300 * 7,)
    rows = np.repeat(np.arange(300), np.diff(ip))
    assert not (ix == rows).any()  # no self edge
    cp, cx, cv = np.asarray(conn.indptr), np.asarray(conn.indices), np.asarray(conn.data)
    assert cp.dtype == np.int64 and cx.dtype == np.int32 and cv.dtype == np.float32
    assert cp.shape == (301,) and cx.shape == cv.shape == (int(cp[-1]),)
    dense = _dense_of(cp, cx, cv, 300)
    assert np.array_equal(dense, dense.T)


def test_umap_graph_attribute_lifecycle():
    model = ml.UMAP(n_neighbors=8, n_epochs=4, random_state=3)
    with pytest.raises(AttributeError):
        model.graph_
    model.fit(_GX)
    first = model.graph_
    assert len(first) == 3
    assert model.graph_ is first  # kept after the first read
    _, conn = ml.neighbors_graph(_GX, 8)
    for a, b in zip(first, (conn.indptr, conn.indices, conn.data)):
        assert np.array_equal(np.asarray(a), np.asarray(b))
    model.fit(_GX[:200])
    again = model.graph_
    assert again is not first and np.asarray(again[0]).shape == (201,)


def test_neighbors_graph_refusals():
    with pytest.raises(ValueError, match="method must be 'exact' or 'ivf'"):
        ml.neighbors_graph(_GX, 8, method="hnsw")
    with pytest.raises(ValueError, match="n_neighbors must be in"):
        ml.neighbors_graph(_GX, 1)
    with pytest.raises(TypeError, match="n_neighbors must be an int"):
        ml.neighbors_graph(_GX, 8.5)


# ---- the kernel and ANN estimators (test_peer1_provider_boundary.py)

_PX = np.array([[0., 0.], [1., 0.], [0., 2.], [3., 1.], [4., 3.], [6., 2.]], dtype=np.float32)
_PY = np.array([0, 0, 1, 1, 1, 0], dtype=np.int64)


def _ivf():
    return ml.IVFIndex(n_lists=2, n_probes=2, n_neighbors=2, kmeans_n_iters=2)


def test_precomputed_kernel_ridge_returns_a_float32_multioutput_answer():
    gram = np.diag(np.array([1., 2., 3.], dtype=np.float32))
    targets = np.array([[2., 4.], [3., 6.], [4., 8.]], dtype=np.float32)
    model = ml.KernelRidge(alpha=1.0, kernel="precomputed")
    assert model.fit(gram, targets) is model
    result = np.asarray(model.predict(gram))
    assert result.dtype == np.float32 and result.shape == (3, 2)
    want = [[1., 2.], [2., 4.], [3., 6.]]
    assert all(abs(g - w) <= 2e-6 + 2e-6 * abs(w) for gr, wr in zip(result.tolist(), want) for g, w in zip(gr, wr))


def test_query_results_are_arrays():
    lof = ml.LocalOutlierFactor(n_neighbors=2, novelty=True).fit(_PX)
    samples = lof.score_samples(_PX[:2])
    decision = lof.decision_function(_PX[:2])
    assert type(samples) is np.ndarray and type(decision) is np.ndarray
    assert samples.shape == decision.shape == (2,) and samples.dtype == decision.dtype
    assert np.isfinite(samples).all()
    centroid = ml.NearestCentroid().fit(_PX, _PY)
    log_proba = centroid.predict_log_proba(_PX[:2])
    assert type(log_proba) is np.ndarray and log_proba.shape == (2, 2)


def test_ivf_extend_takes_strided_rows_and_searches_the_appended_ids():
    model = _ivf()
    assert model.fit(_PX) is model
    backing = np.array([[9., -100., 1., -100.], [11., -100., 4., -100.]], dtype=np.float64)
    appended = backing[:, ::2]
    assert not appended.flags.c_contiguous
    assert model.extend(appended) is model
    assert model.n_rows_ == _PX.shape[0] + appended.shape[0]
    distances, indices = model.search(appended)
    assert np.asarray(indices)[:, 0].tolist() == [6, 7]
    assert all(abs(d) <= 1e-6 for d in np.asarray(distances)[:, 0].tolist())
    assert np.asarray(model.n_candidates_).tolist() == [8, 8]
    assert np.asarray(model.extend_labels_).shape == (2,)


def test_ivf_extend_refusal_leaves_the_index_as_it_was():
    model = _ivf().fit(_PX)
    names = ("centers_", "center_norms_", "list_offsets_", "list_indices_", "list_data_")
    copies = {name: np.asarray(getattr(model, name)).copy() for name in names}
    n_rows = model.n_rows_
    before = [np.asarray(a).copy() for a in model.search(_PX)]
    with pytest.raises(ValueError):
        model.extend(np.ones((1, 3), dtype=np.float32))
    assert model.n_rows_ == n_rows
    for name in names:
        assert np.array_equal(np.asarray(getattr(model, name)), copies[name])
    for got, want in zip(model.search(_PX), before):
        assert np.array_equal(np.asarray(got), want)


@pytest.mark.parametrize("name", ("Nystroem", "RBFSampler"))
@pytest.mark.parametrize("bad_y", ("length", "nonfinite"))
def test_kernel_features_check_the_ignored_target(name, bad_y):
    make = {"Nystroem": lambda: ml.Nystroem(n_components=2, random_state=0),
            "RBFSampler": lambda: ml.RBFSampler(n_components=2, random_state=0)}[name]
    model = make()
    target = _PY[:2] if bad_y == "length" else _PY.astype(np.float64)
    if bad_y == "nonfinite":
        target[0] = np.nan
    with pytest.raises(ValueError):
        model.fit(_PX, target)
    assert model.fit(_PX, _PY) is model
    transformed = model.transform(_PX[:2])
    assert type(transformed) is np.ndarray
    assert transformed.shape == (2, 2) and transformed.dtype == np.float32


def test_kernel_ridge_column_target_warns_and_predicts_flat():
    model = ml.KernelRidge(alpha=1.0, kernel="rbf", gamma=0.5)
    with pytest.warns(UserWarning, match="column-vector y"):
        assert model.fit(_PX, _PY.astype(np.float32)[:, None]) is model
    prediction = model.predict(_PX[:2])
    assert type(prediction) is np.ndarray
    assert prediction.shape == (2,) and prediction.dtype == np.float32


@pytest.mark.parametrize("name", ("IVFPQIndex", "IVFSQIndex", "IVFRaBitQIndex", "CagraIndex"))
def test_ann_search_is_stable_and_takes_a_strided_filter(name):
    x = np.random.default_rng(108).normal(size=(12, 5)).astype(np.float32)
    options = {"n_lists": 2, "n_probes": 2, "n_neighbors": 2, "kmeans_n_iters": 2, "random_state": 0}
    if name == "IVFPQIndex":
        options.update(pq_dim=2, pq_bits=1, pq_kmeans_n_iters=2)
    elif name == "CagraIndex":
        options = {"graph_degree": 2, "intermediate_graph_degree": 4, "n_neighbors": 2, "itopk_size": 4,
                   "search_width": 1, "random_state": 0}
    model = getattr(ml, name)(**options)
    assert model.fit(x) is model
    query = x[::3]
    first = model.search(query)
    repeated = model.search(query)
    for a, b in zip(first, repeated):
        assert type(a) is type(b) is np.ndarray
        assert a.shape == b.shape == (4, 2)
        assert np.array_equal(a, b)
    assert first[0].dtype == np.float32 and first[1].dtype == np.int32
    backing = np.ones(24, dtype=np.bool_)
    backing[::4] = False
    mask = backing[::2]
    assert not mask.flags.c_contiguous
    distances, indices = model.search(query, filter=mask)
    assert type(distances) is type(indices) is np.ndarray
    valid = indices >= 0
    assert np.all(indices[valid] < x.shape[0])
    assert np.all(mask[indices[valid]])
    assert np.isinf(distances[~valid]).all()
    if name != "CagraIndex":
        assert np.asarray(model.n_candidates_).tolist() == [6, 6, 6, 6]
    if name == "IVFPQIndex":
        assert np.asarray(model.codes_).shape == (12, 2)
        for a, b in zip(first, model.search(query)):
            assert np.array_equal(a, b)
