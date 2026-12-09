# SPDX-License-Identifier: Apache-2.0
"""The decomposition family at the Python boundary through the C library: input admission (dtype casts give the
same answer, NaN and infinity refused), the sparse (CSR / CSC / COO) route of PCA and TruncatedSVD (returned
attributes, the densified-route bytes, refusals, `input_copied_`), `device=` on PCA, TruncatedSVD, IncrementalPCA,
NMF, the other decomposition classes, Cholesky and the robust covariance, the fitted state across repeated queries
(read-only fitted arrays, a replaced array keeps the bits, IncrementalPCA's partial_fit chain), and MinCovDet /
EllipticEnvelope on one feature.

Moved from the old package's tests (audit parity-tests E, 2026-12-09), at e8b04101e1^:
bindings/mojolearn/tests/test_decomp_boundary.py, test_decomp_csr_boundary.py, test_decomp_device_boundary.py,
test_decomp_resident_lifecycle.py. Expected values are the old tests' literals or relations between two calls of
the product (never a NumPy or scikit-learn computation). The sparse matrices are duck-typed objects with SciPy's
attributes (SciPy is never imported, as python_capi/tests/test_runtime.py `_FakeCSR`). The sparse solvers'
arithmetic is the native check src/checks/native_tests/csr_pca_check.mojo; this file holds the public surface.

Not moved: the old door/provider internals (the shared full-reset constructor door's plans, the x_decomp host
facade, the resident pool and lease counters `x_decomp_dev_live` / `tsvd_resident_stats`); the lease state itself is
src/checks/native_tests/tsvd_lease_state.mojo and ipca_state.mojo.

Two-device rows (a CPU estimator beside a GPU one in one process) run where this library is a GPU column and
`device="cpu"` constructs (the CPU column's library loaded beside it); elsewhere they are skipped by name.

PARALLEL PLAN: every test is independent (its own estimators, no shared state; files only under tmp_path), so
`pytest -n <cores>` splits the cases over every core.
"""
import pickle
import sys

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

COLUMN = ml.column()
CLASSES = [ml.PCA, ml.TruncatedSVD, ml.IncrementalPCA, ml.NMF]
DEVICE_WORDS = "device must be 'gpu', 'cpu' or None, got"


def _cpu_beside():
    """True on a GPU column whose process can also run `device='cpu'` (the CPU column's library beside it)."""
    if COLUMN["device"] == "cpu":
        return False
    try:
        ml.PCA(n_components=2, device="cpu")
    except Exception:
        return False
    return True


TWO_DEVICES = _cpu_beside()
two_devices = pytest.mark.skipif(not TWO_DEVICES, reason="one device in this process (a CPU column, or a GPU "
                                                         "column without the CPU column's library beside it)")
cpu_runs = pytest.mark.skipif(COLUMN["device"] != "cpu" and not TWO_DEVICES,
                              reason="device='cpu' runs on the CPU column or beside it")


def _ne2g_data(rows=64, cols=6, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((rows, cols)).astype(np.float32)


# ---------------------------------------------------------------- input admission (test_decomp_boundary.py)


def test_decomp_input_cast_and_scan_in_one_pass():
    x = _ne2g_data(20, 4, 10)
    model = ml.TruncatedSVD(n_components=2).fit(x)
    np.testing.assert_array_equal(np.asarray(model.transform(x.astype(np.float64))), np.asarray(model.transform(x)))
    ints = np.arange(80, dtype=np.int64).reshape(20, 4)
    np.testing.assert_array_equal(np.asarray(model.transform(ints)),
                                  np.asarray(model.transform(ints.astype(np.float32))))
    bad = x.astype(np.float64)
    bad[3, 1] = np.nan
    with pytest.raises(ValueError):
        model.transform(bad)
    bad[3, 1] = np.inf
    with pytest.raises(ValueError):
        model.transform(bad)


def test_pca_input_cast_and_scan_in_one_pass():
    x = _ne2g_data(20, 4, 11)
    model = ml.PCA(n_components=2).fit(x)
    np.testing.assert_array_equal(np.asarray(model.transform(x.astype(np.float64))), np.asarray(model.transform(x)))
    bad = x.astype(np.float64)
    bad[0, 0] = np.inf
    with pytest.raises(ValueError, match="NaN or infinity"):
        model.transform(bad)


# ---------------------------------------------------------------- the sparse route (test_decomp_csr_boundary.py)


class _Sparse:
    """The attributes a scipy.sparse CSR / CSC / COO matrix has, built from a dense array (SciPy is never imported)."""

    def __init__(self, x, fmt="csr", data_dtype=None, index_dtype=np.int32):
        x = np.asarray(x)
        self.format = fmt
        self.shape = x.shape
        self.has_canonical_format = True
        data_dtype = data_dtype or x.dtype
        if fmt == "coo":
            r, c = np.nonzero(x)
            self.row, self.col = r.astype(index_dtype), c.astype(index_dtype)
            self.data = x[r, c].astype(data_dtype)
        else:
            m = x if fmt == "csr" else x.T
            r, c = np.nonzero(m)
            self.data = m[r, c].astype(data_dtype)
            self.indices = c.astype(index_dtype)
            ptr = np.zeros(m.shape[0] + 1, dtype=np.int64)
            np.add.at(ptr, r + 1, 1)
            self.indptr = np.cumsum(ptr).astype(index_dtype)
        self.nnz = int(self.data.size)


def _csr_data(n=400, d=12, seed=3):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d)).astype(np.float32) * (1 + np.arange(d, dtype=np.float32) % 4)
    x[rng.random(size=(n, d)) < 0.6] = 0.0
    return x


def _same(a, b):
    return np.asarray(a).tobytes() == np.asarray(b).tobytes()


def _close_rows(a, b, tol):
    """Each row of a is parallel to the same row of b (the sign may differ) within tol (the old test's rule)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    for u, v in zip(a, b):
        assert abs(abs(u @ v) - np.linalg.norm(u) * np.linalg.norm(v)) <= tol * max(np.linalg.norm(v) ** 2, 1e-12)


@pytest.mark.parametrize("solver, tol", [("auto", 2e-4), ("covariance_eigh", 2e-4), ("jacobi", 2e-4),
                                          ("randomized", 2e-3)])
def test_pca_csr_fit_matches_the_dense_fit_and_returns_the_dense_attributes(solver, tol):
    x = _csr_data()
    kw = dict(n_components=4, svd_solver=solver, random_state=1)
    dense = ml.PCA(**kw).fit(x)
    sparse = ml.PCA(**kw).fit(_Sparse(x))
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
    x = _csr_data()
    m = ml.PCA(n_components=3).fit(_Sparse(x))
    z = m.transform(_Sparse(x[:50]))
    assert isinstance(z, np.ndarray) and z.dtype == np.float32 and z.shape == (50, 3)
    np.testing.assert_allclose(z, m.transform(x[:50]), rtol=1e-4, atol=1e-5)
    f = ml.PCA(n_components=3).fit_transform(_Sparse(x))
    assert f.shape == (400, 3)
    np.testing.assert_allclose(f, m.transform(x), rtol=1e-4, atol=1e-5)


def test_auto_none_keeps_the_dense_count_on_the_covariance_solver():
    x = _csr_data(n=60, d=8)
    assert ml.PCA().fit(_Sparse(x)).n_components_ == 8


@pytest.mark.parametrize("kw", [dict(n_components=3, whiten=True), dict(n_components=0.8),
                                dict(n_components=3, svd_solver="full")], ids=["whiten", "fraction", "full"])
@pytest.mark.parametrize("fmt", ["csr", "csc", "coo"])
def test_inputs_outside_the_sparse_rule_keep_the_densified_fit(kw, fmt):
    x = _csr_data()
    dense = ml.PCA(**kw).fit(x)
    sparse = ml.PCA(**kw).fit(_Sparse(x, fmt))
    assert _same(sparse.components_, dense.components_)
    assert _same(sparse.explained_variance_, dense.explained_variance_)


@pytest.mark.parametrize("fmt", ["csc", "coo"])
def test_other_sparse_layouts_are_densified_as_before(fmt):
    x = _csr_data()
    dense = ml.PCA(n_components=3).fit(x)
    sparse = ml.PCA(n_components=3).fit(_Sparse(x, fmt))
    assert _same(sparse.components_, dense.components_)


def test_tsvd_randomized_csr_and_its_sparse_transform():
    x = np.abs(_csr_data())
    kw = dict(n_components=4, algorithm="randomized", random_state=2)
    dense = ml.TruncatedSVD(**kw).fit(x)
    sparse = ml.TruncatedSVD(**kw).fit(_Sparse(x))
    _close_rows(sparse.components_, dense.components_, 2e-3)
    np.testing.assert_allclose(sparse.singular_values_, dense.singular_values_, rtol=2e-3)
    z = sparse.transform(_Sparse(x[:20]))
    assert np.asarray(z).shape == (20, 4)
    np.testing.assert_allclose(np.asarray(z), np.asarray(sparse.transform(x[:20])), rtol=1e-4, atol=1e-5)
    assert np.asarray(ml.TruncatedSVD(**kw).fit_transform(_Sparse(x))).shape == (400, 4)


def test_tsvd_exact_csr_is_densified_as_before():
    x = np.abs(_csr_data())
    dense = ml.TruncatedSVD(n_components=3).fit(x)
    sparse = ml.TruncatedSVD(n_components=3).fit(_Sparse(x))
    assert _same(sparse.components_, dense.components_)


def test_csr_refusals():
    x = _csr_data()
    bad = _Sparse(x)
    bad.data[0] = np.nan
    with pytest.raises(ValueError):
        ml.PCA(n_components=3).fit(bad)
    with pytest.raises(ValueError):
        ml.PCA(n_components=3, svd_solver="randomized").fit(bad)
    broken = _Sparse(x)
    broken.indices = broken.indices.copy()
    broken.indices[0] = 99
    with pytest.raises(ValueError, match="column index"):
        ml.PCA(n_components=3).fit(broken)
    with pytest.raises(ValueError, match="randomized"):
        ml.PCA(n_components=12, svd_solver="randomized").fit(_Sparse(x))
    with pytest.raises(NotImplementedError):
        ml.PCA(n_components=3, svd_solver="arpack").fit(_Sparse(x))


def test_converted_csr_buffers_report_a_copy():
    x = _csr_data()
    a = ml.PCA(n_components=3).fit(_Sparse(x, data_dtype=np.float64, index_dtype=np.int64))
    b = ml.PCA(n_components=3).fit(_Sparse(x))
    assert a.input_copied_ is True and b.input_copied_ is False
    assert _same(a.components_, b.components_)


# ---------------------------------------------------------------- device= (test_decomp_device_boundary.py)


def data(rows=240, cols=8, seed=5):
    # non-negative (NMF), well conditioned, more rows than columns
    return np.random.default_rng(seed).random((rows, cols), dtype=np.float32) + np.float32(0.25)


def build(cls, **params):
    params.setdefault("n_components", 3)
    if cls is ml.NMF:
        params.setdefault("random_state", 0)
        params.setdefault("init", "random")
    return cls(**params)


@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_device_is_a_constructor_parameter_with_default_none(cls):
    assert cls().get_params()["device"] is None
    assert cls(device=None).get_params()["device"] is None
    assert cls(device=COLUMN["device"]).get_params()["device"] == COLUMN["device"]


@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
@pytest.mark.parametrize("bad", ["tpu", "GPU", " cpu", "", "None", 0, False, b"cpu"])
def test_unknown_device_is_refused_in_words_at_construction_and_by_set_params(cls, bad):
    with pytest.raises(ValueError, match=DEVICE_WORDS):
        build(cls, device=bad)
    model = build(cls)
    with pytest.raises(ValueError, match=DEVICE_WORDS):
        model.set_params(device=bad)
    assert model.get_params()["device"] is None  # refused before anything changed


@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_a_carried_bad_device_is_refused(cls):
    # an attribute set of the device is refused by the core's words, at the set or at the next fit
    model = build(cls)
    with pytest.raises(ValueError, match=DEVICE_WORDS):
        model.device = "tpu"
        model.fit(data())


@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_default_device_is_this_installations_device(cls):
    x = data()
    model = build(cls).fit(x)
    assert model.vendor_used() == ml.vendor()
    assert model.get_params()["device"] is None  # what was passed, not what it resolved to
    assert np.asarray(model.transform(x)).shape == (len(x), 3)


@cpu_runs
@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_explicit_cpu_always_runs(cls):
    x = data()
    model = build(cls, device="cpu").fit(x)
    assert model.vendor_used() == "cpu"
    assert np.asarray(model.transform(x)).shape == (len(x), 3)


@two_devices
@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_two_estimators_on_two_devices_interleave_in_one_process(cls):
    x = data()
    gpu, cpu = build(cls, device="gpu"), build(cls, device="cpu")
    for _ in range(3):
        gpu.fit(x), cpu.fit(x)
        assert gpu.vendor_used() != "cpu" and cpu.vendor_used() == "cpu"
        assert np.asarray(gpu.transform(x)).tobytes() == np.asarray(cpu.transform(x)).tobytes()


@two_devices
@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_a_changed_device_resolves_again(cls):
    x = data()
    model = build(cls).fit(x)
    assert model.vendor_used() != "cpu"
    first = np.asarray(model.transform(x)).tobytes()
    model.set_params(device="cpu")
    assert model.get_params()["device"] == "cpu"
    assert model.vendor_used() == "cpu"  # the fitted model now answers on the CPU column
    assert np.asarray(model.transform(x)).tobytes() == first
    model.set_params(device=None)
    assert model.vendor_used() == ml.vendor()


@two_devices
@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_cpu_device_refuses_fast_in_words(cls):
    model = build(cls, device="cpu", numeric_mode="fast")
    try:
        model.fit(data())
    except ValueError as refusal:
        assert "device='cpu' runs in identical mode only" in str(refusal)
    else:
        assert model.vendor_used() == "cpu"


@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_clone_and_pickle_carry_the_device(cls):
    x = data()
    device = COLUMN["device"]
    model = build(cls, device=device).fit(x)
    clone = cls(**model.get_params(deep=False))
    assert clone.get_params(deep=False) == model.get_params(deep=False)
    assert clone.get_params()["device"] == device
    assert clone.fit(x).vendor_used() == ml.vendor()
    loaded = pickle.loads(pickle.dumps(model))
    assert loaded.get_params()["device"] == device and loaded.vendor_used() == ml.vendor()
    assert np.asarray(loaded.transform(x)).tobytes() == np.asarray(model.transform(x)).tobytes()


@pytest.mark.parametrize("cls", [ml.PCA, ml.TruncatedSVD], ids=lambda c: c.__name__)
def test_a_loaded_model_runs_this_installations_device(cls, tmp_path):
    x = data()
    model = build(cls, device=COLUMN["device"]).fit(x)
    path = str(tmp_path / "model.mojolearn")
    model.save(path)
    loaded = cls.load(path)
    assert loaded.get_params()["device"] is None  # a constructor parameter, not model state
    assert loaded.vendor_used() == ml.vendor()
    assert np.asarray(loaded.transform(x)).tobytes() == np.asarray(model.transform(x)).tobytes()


@two_devices
@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_check_runs_the_same_estimator_on_both_devices(cls):
    x = data()
    model = build(cls, numeric_mode="identical").fit(x)
    result = model.check(x)
    assert isinstance(result, dict) and result["ran"]
    assert set(result["sides"]) == {"gpu", "cpu"}
    verdict = result["verdict"]
    assert (verdict.get("match") if isinstance(verdict, dict) else "MATCH" in str(verdict) and
            "MISMATCH" not in str(verdict))


@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_python_events_per_call_do_not_grow_with_rows(cls):
    # a transform of 8,192 rows runs the same number of Python-level events as a transform of 64 rows
    counts = []
    for rows in (64, 8192):
        x = data(rows=rows)
        model = build(cls).fit(x)
        model.transform(x)  # anything resolved once is resolved before the count
        events = [0]

        def tick(frame, event, arg, events=events):
            events[0] += 1

        sys.setprofile(tick)
        try:
            model.transform(x)
        finally:
            sys.setprofile(None)
        counts.append(events[0])
    assert counts[0] == counts[1], counts


def _fit_rows():
    atoms = np.random.default_rng(11).random((5, 8), dtype=np.float32)
    transform = lambda model, x: model.transform(x)  # noqa: E731
    return [
        ("FastICA", lambda **kw: ml.FastICA(n_components=3, random_state=0, max_iter=50, **kw),
         ("components_", "mixing_", "mean_", "whitening_"), transform),
        ("FactorAnalysis", lambda **kw: ml.FactorAnalysis(n_components=3, max_iter=20, **kw),
         ("components_", "noise_variance_", "mean_"), transform),
        ("LatentDirichletAllocation", lambda **kw: ml.LatentDirichletAllocation(n_components=3, max_iter=3,
                                                                                 random_state=0, **kw),
         ("components_", "exp_dirichlet_component_"), transform),
        ("GaussianRandomProjection", lambda **kw: ml.GaussianRandomProjection(n_components=3, random_state=0, **kw),
         ("components_",), transform),
        ("SparseRandomProjection", lambda **kw: ml.SparseRandomProjection(n_components=3, random_state=0, **kw),
         ("components_",), transform),
        ("MinCovDet", lambda **kw: ml.MinCovDet(random_state=0, **kw),
         ("location_", "covariance_", "support_", "dist_"), lambda model, x: model.mahalanobis(x)),
        ("EllipticEnvelope", lambda **kw: ml.EllipticEnvelope(random_state=0, **kw),
         ("location_", "covariance_", "support_", "dist_"), lambda model, x: model.decision_function(x)),
        ("DictionaryLearning", lambda **kw: ml.DictionaryLearning(n_components=3, max_iter=5, random_state=0, **kw),
         ("components_",), transform),
        ("MiniBatchDictionaryLearning", lambda **kw: ml.MiniBatchDictionaryLearning(n_components=3, max_iter=3,
                                                                                     random_state=0, **kw),
         ("components_",), transform),
        ("SparsePCA", lambda **kw: ml.SparsePCA(n_components=3, max_iter=5, random_state=0, **kw),
         ("components_", "mean_"), transform),
        ("MiniBatchSparsePCA", lambda **kw: ml.MiniBatchSparsePCA(n_components=3, max_iter=3, random_state=0, **kw),
         ("components_", "mean_"), transform),
        ("SparseCoder", lambda **kw: ml.SparseCoder(atoms, transform_n_nonzero_coefs=2, **kw), (), transform),
        # the old package took device= on these two; the generated classes do not (a gap this row shows)
        ("KernelPCA", lambda **kw: ml.KernelPCA(n_components=3, kernel="rbf", **kw),
         ("eigenvalues_", "eigenvectors_"), transform),
        ("PolynomialCountSketch", lambda **kw: ml.PolynomialCountSketch(n_components=16, random_state=0, **kw),
         (), transform),
    ]


FIT_ROWS = _fit_rows()
FIT_IDS = [row[0] for row in FIT_ROWS]


def _fit_outputs(row, x, **device):
    _, factory, names, query = row
    model = factory(**device).fit(x)
    arrays = {name: np.asarray(getattr(model, name)).tobytes() for name in names}
    arrays["query"] = np.asarray(query(model, x)).tobytes()
    return model, arrays


@pytest.mark.parametrize("row", FIT_ROWS, ids=FIT_IDS)
def test_fit_row_default_device_is_this_installations_device(row):
    model, arrays = _fit_outputs(row, data())
    assert model.get_params()["device"] is None
    assert model.vendor_used() == ml.vendor()
    assert len(arrays["query"]) > 0


@cpu_runs
@pytest.mark.parametrize("row", FIT_ROWS, ids=FIT_IDS)
def test_fit_row_explicit_cpu_always_runs(row):
    model, arrays = _fit_outputs(row, data(), device="cpu")
    assert model.get_params()["device"] == "cpu" and model.vendor_used() == "cpu"
    assert len(arrays["query"]) > 0


BITS_ROWS = [row for row in FIT_ROWS if row[0] in ("MiniBatchDictionaryLearning", "SparseCoder")]


@two_devices
@pytest.mark.parametrize("row", BITS_ROWS, ids=[row[0] for row in BITS_ROWS])
def test_fit_row_cpu_device_returns_the_gpu_bits_in_identical_mode(row):
    x = data()
    gpu, left = _fit_outputs(row, x, device="gpu", numeric_mode="identical")
    cpu, right = _fit_outputs(row, x, device="cpu", numeric_mode="identical")
    assert gpu.vendor_used() != "cpu" and cpu.vendor_used() == "cpu"
    assert left.keys() == right.keys()
    for name in left:
        assert left[name] == right[name], (row[0], name)


@two_devices
@pytest.mark.parametrize("row", FIT_ROWS, ids=FIT_IDS)
def test_fit_row_a_changed_device_resolves_again(row):
    x = data()
    model, first = _fit_outputs(row, x)
    assert model.vendor_used() != "cpu"
    model.set_params(device="cpu")
    assert model.vendor_used() == "cpu"
    assert np.asarray(row[3](model, x)).tobytes() == first["query"]
    model.set_params(device=None)
    assert model.vendor_used() == ml.vendor()


def _spd(n=48, seed=3):
    m = np.random.default_rng(seed).random((n, n), dtype=np.float32)
    return (m @ m.T + n * np.eye(n, dtype=np.float32)).astype(np.float32)  # an input, not an expected value


def test_cholesky_default_and_explicit_devices():
    a, b = _spd(), np.ones(48, dtype=np.float32)
    model = ml.Cholesky(jitter=0.0).fit(a)
    assert model.get_params()["device"] is None and model.vendor_used() == ml.vendor()
    if COLUMN["device"] == "cpu" or TWO_DEVICES:
        cpu = ml.Cholesky(jitter=0.0, device="cpu").fit(a)
        assert cpu.get_params()["device"] == "cpu" and cpu.vendor_used() == "cpu"
        assert np.asarray(cpu.solve(b)).shape == (48,)
    with pytest.raises(ValueError, match=DEVICE_WORDS):
        ml.Cholesky(device="tpu")
    with pytest.raises(ValueError, match=DEVICE_WORDS):
        model.set_params(device="tpu")


@two_devices
def test_cholesky_set_params_drops_the_route():
    gpu = ml.Cholesky(jitter=0.0, numeric_mode="identical", device="gpu").fit(_spd())
    assert gpu.vendor_used() != "cpu"
    gpu.set_params(device="cpu")
    assert gpu.vendor_used() == "cpu"


@pytest.mark.parametrize("device", ["cpu", None])
@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("name", ["MinCovDet", "EllipticEnvelope"])
def test_mcd_one_feature_queries(name, order, device):
    if device == "cpu" and COLUMN["device"] != "cpu" and not TWO_DEVICES:
        pytest.skip("device='cpu' runs on the CPU column or beside it")
    cls = getattr(ml, name)
    x = np.asarray(np.random.default_rng(3).normal(size=(48, 1)), dtype=np.float32, order=order)
    kw = {} if device is None else {"device": device}
    model = cls(random_state=0, **kw).fit(x)
    assert np.asarray(model.precision_).shape == (1, 1)
    assert np.asarray(model.get_precision()).shape == (1, 1)
    dist = np.asarray(model.mahalanobis(x))
    assert dist.shape == (48,) and np.isfinite(dist).all()
    one = np.asarray(model.mahalanobis(x[:1]))
    assert one.shape == (1,) and one[0] == dist[0]
    if name == "EllipticEnvelope":
        assert np.asarray(model.predict(x)).shape == (48,)
        assert np.isfinite(np.asarray(model.decision_function(x))).all()


# ---------------------------------------------------------------- fitted state (test_decomp_resident_lifecycle.py)


def _life_data(n=96, d=8, seed=0):
    return np.random.default_rng(seed).standard_normal((n, d)).astype(np.float32)


def _ipca():
    model = ml.IncrementalPCA(n_components=3, whiten=True).fit(_life_data())
    X = _life_data(seed=1)
    return model, "components_", lambda m: (m.transform(X), m.inverse_transform(m.transform(X)))


def _als():
    rng = np.random.default_rng(0)
    model = ml.AlternatingLeastSquares(factors=4, iterations=3, random_state=0).fit(
        (rng.random((24, 16)) > 0.7).astype(np.float32))
    return model, "item_factors", lambda m: tuple(m.recommend(1, None, N=5)) + tuple(m.similar_items(2, N=5))


def _grp():
    model = ml.GaussianRandomProjection(n_components=4, random_state=0).fit(_life_data())
    return model, "components_", lambda m: (m.transform(_life_data(seed=2)),)


def _tsvd():
    X = _life_data()
    model = ml.TruncatedSVD(n_components=3, algorithm="covariance_eigh").fit(X)
    return model, "components_", lambda m: (m.transform(X), m.inverse_transform(m.transform(X)))


@pytest.mark.parametrize("make", [_ipca, _als, _grp, _tsvd], ids=["IncrementalPCA", "AlternatingLeastSquares",
                                                                  "GaussianRandomProjection", "TruncatedSVD"])
def test_fitted_state_across_queries(make):
    model, array, query = make()
    first = query(model)
    second = query(model)
    for a, b in zip(first, second):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    # in place: the fitted array is read-only (NumPy's error), the state never diverges
    with pytest.raises(ValueError):
        np.asarray(getattr(model, array))[...] = 0
    # replaced by a caller array of the same values: the same bits
    setattr(model, array, np.array(getattr(model, array), copy=True))
    for a, b in zip(first, query(model)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_ipca_partial_fit_chain_same_bits():
    batches = [_life_data(32, 8, seed) for seed in range(4)]
    chained = ml.IncrementalPCA(n_components=3)
    reference = ml.IncrementalPCA(n_components=3)
    for b in batches:
        chained.partial_fit(b)
        chained.transform(b)  # a query between batches
    names = ("components_", "singular_values_", "mean_", "var_", "explained_variance_")
    for b in batches:
        reference.partial_fit(b)
        for name in names:
            setattr(reference, name, np.array(getattr(reference, name), copy=True))
    for name in names:
        np.testing.assert_array_equal(np.asarray(getattr(chained, name)), np.asarray(getattr(reference, name)))
