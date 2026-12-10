# SPDX-License-Identifier: Apache-2.0
"""The Python objects a call returns (lane mrun-py, 2026-12-09; AGENTS.md part 5: returned objects and dtypes are
Python's): a fit returns the estimator itself, set_params returns it, get_params a dict; a query an ndarray of the
documented dtype and shape (not a list, not the package's Array when NumPy is installed); a score a Python float; a
fitted record a tuple of a Python int and float; a run that numpyro's MCMC answers None answers None; dictionaries of
samples keyed by their sites; a fitted attribute that does not exist before fit raises AttributeError, as every other
fitted attribute does.

Successor rows: checks-a 1, 8, 29, 32, 33, 36, 39, 62, 64, 157, 164, 165, 184, 229, 234; checks-c 230 (dict / Python
types); checks-fn 355 (Python float / int types). Literals (shapes, dtypes, counts) are the old tests'.

PARALLEL PLAN: every test is independent (`pytest -n <cores>`)."""
import gc
import pickle

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

from _boundary_models import as_bytes  # noqa: E402


def _a(x):
    return np.asarray(x)


# ---- module functions (astro, chem: checks-a 1, 29, 32, 33)


def test_astro_returns_float32_arrays_of_the_item_shape():
    astro = ml.astro
    q = np.tile(np.array([0.0, 0.0, 0.70710678, 0.70710678], np.float32), (5, 1))
    out = astro.quaternion_multiply(q, q)
    assert type(out) is np.ndarray
    assert _a(out).shape == (5, 4) and _a(out).dtype == np.float32
    assert _a(astro.quaternion_to_matrix(q)).shape == (5, 3, 3)
    assert _a(astro.matrix_to_quaternion(np.eye(3))).shape == (4,)
    assert _a(astro.quaternion_to_euler(q, "xyz")).shape == (5, 3)
    assert _a(astro.euler_to_quaternion("x", np.zeros(7))).shape == (7, 4)
    # one rotation for many vectors, one vector for many rotations
    assert _a(astro.quaternion_rotate(q[0], np.ones((6, 3)))).shape == (6, 3)
    assert _a(astro.quaternion_rotate(q, [1.0, 0.0, 0.0])).shape == (5, 3)


def test_astro_frames_return_tuples():
    lat = np.linspace(-60, 60, 9)
    x, y, z = ml.astro.geodetic2ecef(lat, 10.0, 0.0)
    assert _a(x).shape == _a(y).shape == _a(z).shape == (9,)
    assert len(ml.astro.vincenty_inverse(lat, 0.0, 0.0, 10.0)) == 3
    assert len(ml.astro.state_to_kepler([7.0e6, 0.0, 0.0], [0.0, 7546.0, 100.0])) == 6


def test_chem_fingerprints_and_descriptors_return_their_dtypes():
    chem = ml.chem
    fps = _a(chem.morgan_fingerprint(["CCO", "CCN", "c1ccccc1O"], radius=2, fp_size=1024))
    assert fps.shape == (3, 128) and fps.dtype == np.uint8
    c = _a(chem.morgan_fingerprint(["CCO", "OCC"], radius=2, fp_size=1024, count=True))
    assert c.shape == (2, 1024) and c.dtype == np.uint32
    assert int(c[0].sum()) == 6 and (c[0] == c[1]).all()
    redundant = _a(chem.morgan_fingerprint(["CCO"], fp_size=1024, count=True, include_redundant_environments=True))
    assert int(redundant.sum()) == 9
    p = _a(chem.path_fingerprint(["CCC", "c1ccccc1"], fp_size=512, count=True))
    assert p.shape == (2, 512) and p.dtype == np.uint32
    assert int(p[0].sum()) == 3 and int(p[1].sum()) == 30
    d = _a(chem.molecular_descriptors(["CCO", "CC(N)=O"]))
    assert d.shape == (2, len(chem.DESCRIPTOR_NAMES)) and d.dtype == np.float32
    sel = _a(chem.molecular_descriptors(["CCO", "CC(N)=O"], names=["NumHDonors", "HeavyAtomCount"]))
    assert sel.tolist() == [[1.0, 3.0], [1.0, 4.0]]
    with pytest.raises(TypeError):
        chem.molecular_descriptors(["CC"], names="TPSA")  # a str where a list of str is taken


# ---- MCMC (checks-a 8)


def test_mcmc_run_returns_none_and_samples_by_site():
    bayes = ml.bayes
    model = bayes.MultivariateNormalModel(np.array([1.0, -1.0], dtype=np.float32),
                                          np.array([[1.0, 0.5], [0.5, 2.0]], dtype=np.float32))
    m = bayes.MCMC(bayes.NUTS(model), num_warmup=50, num_samples=40, num_chains=3)
    assert m.run(0) is None  # numpyro's MCMC.run returns None
    s = m.get_samples()
    assert list(s) == ["x"]
    x = _a(s["x"])
    assert x.shape == (120, 2) and x.dtype == np.float32
    g = _a(m.get_samples(group_by_chain=True)["x"])
    assert g.shape == (3, 40, 2)
    assert as_bytes(g.reshape(120, 2)) == as_bytes(x)
    e = m.get_extra_fields()
    assert list(e) == ["diverging"] and _a(e["diverging"]).shape == (120,)
    assert _a(m.last_state["z"]).shape == (3, 2)
    assert _a(m.last_state["step_size"]).shape == (3,)
    assert _a(m.last_state["inverse_mass_matrix"]).shape == (3, 2)


# ---- estimators: what fit, set_params, get_params, a query and a score return (checks-a 39, 62, 64, 157, 229, 234)


def test_a_cluster_fit_returns_the_model_and_predict_an_int32_ndarray():
    model = ml.MiniBatchKMeans(n_clusters=2, max_iter=2, batch_size=4, n_init=1, random_state=7,
                               numeric_mode="identical")
    x = np.asarray([[0, 0], [0, 1], [8, 8], [8, 9]], dtype=np.float32)
    assert model.fit(x) is model
    result = model.predict(x)
    assert type(result) is np.ndarray and result.dtype == np.dtype("int32") and result.shape == (4,)


def test_dbscan_returns_the_model_labels_and_int32_core_indices():
    x = np.array([[0, 0], [0.1, 0], [2, 2], [2.1, 2], [10, 10]], dtype=np.float32)
    model = ml.DBSCAN(eps=0.25, min_samples=2, algorithm="brute", prediction_data=True)
    assert model.fit(x) is model
    assert _a(model.predict(x[:2])).shape == (2,)
    assert _a(model.fit_predict(x)).shape == (5,)
    assert _a(model.core_sample_indices_).dtype == np.dtype("int32")
    assert _a(model.components_).shape[1] == 2


@pytest.mark.parametrize("name", ["Ridge", "LinearRegression"])
def test_a_score_is_a_python_float(name):
    X = np.array([[((3 * i + j) % 7) / 7.0 for j in range(3)] for i in range(20)], dtype=np.float32)
    y = np.array([sum((j + 1) * float(X[i, j]) for j in range(3)) for i in range(20)], dtype=np.float32)
    value = getattr(ml, name)().fit(X, y).score(X, y)
    assert type(value) is float and 0.0 < value <= 1.0


def test_kernel_density_score_is_a_python_float():
    x = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float32)
    model = ml.KernelDensity(bandwidth=0.75).fit(x, sample_weight=np.array([1, 2, 1], dtype=np.float32))
    assert _a(model.score_samples(x)).shape == (3,)
    assert isinstance(model.score(x), float)
    assert model.fit(x) is model


def test_linear_svr_scalar_attributes_are_python_numbers():
    points = np.array([[-2, 1], [-1, 2], [0, 0], [1, 0], [2, 1], [3, 0], [4, 2], [5, 1]], dtype=np.float32)
    model = ml.LinearSVR(fit_intercept=False, max_iter=200, random_state=0).fit(points, [-1, 1] * 4)
    assert isinstance(model.objective_, float) and isinstance(model.retcode_, int)
    n_iter = _a(model.n_iter_)
    assert n_iter.dtype == np.dtype("int64") and n_iter.shape == (1,)
    assert model.n_features_in_ == 2
    coefficients = as_bytes(model.coef_)
    restored = pickle.loads(pickle.dumps(model))
    model.close()
    del model
    gc.collect()
    assert as_bytes(restored.coef_) == coefficients


_MANIFOLDS = [("ClassicalMDS", {}), ("Isomap", {"n_neighbors": 2}), ("LocallyLinearEmbedding", {"n_neighbors": 3}),
              ("MDS", {"max_iter": 2, "n_init": 1}), ("TSNE", {"perplexity": 2, "max_iter": 2, "init": "random"})]


def _float32_rows(result):
    result = _a(result)
    assert result.shape == (8, 2) and result.dtype == np.float32
    assert np.isfinite(result).all()


@pytest.mark.parametrize("name,settings", _MANIFOLDS, ids=[m[0] for m in _MANIFOLDS])
def test_a_manifold_returns_itself_and_float32_arrays(name, settings):
    cls = getattr(ml, name)
    x = np.array([[((5 * i + 3 * j) % 13) / 6.5 - 1.0 for j in range(4)] for i in range(8)], dtype=np.float32)
    model = cls(**settings)
    assert model.fit(x) is model
    assert type(model.get_params()) is dict
    assert model.set_params(n_components=2) is model
    _float32_rows(model.fit_transform(x))
    _float32_rows(model.embedding_)
    if name in ("Isomap", "LocallyLinearEmbedding"):
        _float32_rows(model.transform(x))
    if name == "Isomap":
        assert type(model.reconstruction_error()) is float

    class Passive(cls):
        pass

    _float32_rows(Passive(**settings).fit_transform(x))


# ---- fitted records and fitted attributes before fit (checks-a 36, 164, 165, 184)

_ROWS = np.array([[-1, 0], [0, 0], [1, 0], [9, 0], [10, 0], [11, 0]], dtype=np.float32)


def _kmeans():
    return ml.KMeans(n_clusters=2, init="random", n_init=2, max_iter=3, tol=1e30, random_state=7)


def _minibatch():
    return ml.MiniBatchKMeans(n_clusters=2, max_iter=3, batch_size=6, tol=0.0, max_no_improvement=None,
                              random_state=7)


@pytest.mark.parametrize("make", [_kmeans, _minibatch], ids=["KMeans", "MiniBatchKMeans"])
def test_fit_loop_is_a_tuple_of_a_python_int_and_float(make):
    loop = make().fit(_ROWS).fit_loop_
    assert type(loop) is tuple and len(loop) == 2
    iterations, milliseconds = loop
    assert type(iterations) is int and type(milliseconds) is float
    assert iterations > 0 and milliseconds >= 0.0


@pytest.mark.parametrize("make", [_kmeans, _minibatch], ids=["KMeans", "MiniBatchKMeans"])
def test_fit_loop_before_fit_raises_as_the_other_fitted_attributes(make):
    model = make()
    with pytest.raises(AttributeError):
        model.n_iter_
    with pytest.raises(AttributeError):
        model.fit_loop_


def test_fit_loop_is_the_last_fits():
    X = np.array([[((7 * i + 3 * j) % 10) / 10.0 + 0.1 for j in range(5)] for i in range(30)], dtype=np.float32)
    model = ml.NMF(n_components=2, solver="mu", max_iter=4, tol=0.0, random_state=0).fit(X)
    assert model.fit_loop_[0] == 4
    model.set_params(max_iter=6).fit(X)
    assert model.fit_loop_[0] == 6 == model.n_iter_


def test_unfitted_causal_objects_have_no_digest():
    causal = ml.causal
    for obj in (causal.LogisticRegressionPropensityModel(), causal.IPWEstimator(), causal.DRLearner(),
                causal.NearestNeighborMatch(), causal.SLearner(), causal.TLearner(), causal.XLearner()):
        assert not hasattr(obj, "digest_"), type(obj).__name__


# ---- lane api-fix (2026-12-09): the returned objects and call forms the final API comparison found lost
# (api-parity2-a / -b / -c), each as the old package answered it (git 216b2387dc bindings/mojolearn/...)


def test_array_made_from_a_shape_is_zero_filled():
    # old _array.py:240 `Array(shape, dtype="<f4")`
    a = ml.Array((2, 3))
    assert a.shape == (2, 3) and a.dtype == "<f4" and a.tolist() == [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    b = ml.Array(4, "<i4")
    assert b.shape == (4,) and b.dtype == "<i4" and b.tolist() == [0, 0, 0, 0]


def test_array_layout_attributes():
    # old _array.py:215-217, :533
    a = ml.Array((2, 3), "<f8")
    assert (a.itemsize, a.nbytes, a.strides, a.order) == (8, 48, (24, 8), "C")
    assert a.flags == {"C_CONTIGUOUS": True, "F_CONTIGUOUS": False, "WRITEABLE": True}
    assert ml.Array(5).flags["F_CONTIGUOUS"] is True


def test_array_truth_is_its_one_elements():
    # old bindings/array_native_door.mojo `_bool`
    assert bool(ml.Array.from_list([0.0], "<f4")) is False
    assert bool(ml.Array.from_list([2.0], "<f4")) is True
    with pytest.raises(ValueError):
        bool(ml.Array.from_list([1.0, 2.0], "<f4"))


def test_lowbit_weights_are_classes():
    # old lowbit.py:38-89: classes with a class attribute `format` and a repr
    lowbit = ml.lowbit
    assert isinstance(lowbit.BF16Weight, type) and isinstance(lowbit.Int8Weight, type)
    assert lowbit.BF16Weight.format == "bfloat16" and lowbit.Int8Weight.format == "int8"
    w = lowbit.BF16Weight(np.zeros((2, 3), dtype=np.int32))
    assert isinstance(w, lowbit.BF16Weight) and w.format == "bfloat16"
    assert repr(w) == "BF16Weight(shape=(2, 3))"
    q = lowbit.Int8Weight(np.zeros((2, 3), dtype=np.int8), np.zeros(2, dtype=np.int32))
    assert isinstance(q, lowbit.Int8Weight) and repr(q) == "Int8Weight(shape=(2, 3))"


def test_a_scorer_is_called_with_an_estimator():
    # old model_selection.py:1220 `_Scorer.__call__(estimator, X, y, sample_weight=None)`
    X = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32)
    y = np.array([0, 0, 1, 1])
    est = ml.LogisticRegression().fit(X, y)
    scorer = ml.model_selection.make_scorer(ml.metrics.accuracy_score)
    assert scorer(est, X, y) == 1.0


def test_gpu_plugins_writes_the_install_commands():
    # old gpu_plugins.py:232-241, today's Linux packages
    gp = ml.gpu_plugins
    assert gp.vendors() == ("cuda", "hip")
    assert gp.plugin("cuda")["distribution"] == "mojolearn-nvidia" and gp.by_profile("amd") == "hip"
    assert gp.install_command("mojolearn-nvidia", "1.0.0") == 'pip install "mojolearn-nvidia==1.0.0"'
    assert gp.reinstall_command("1.0.0") == 'pip install --force-reinstall "mojolearn-core==1.0.0"'
    assert gp.meta_requirements("1.0.0") == ["mojolearn-core==1.0.0", "mojolearn-nvidia==1.0.0",
                                             "mojolearn-amd==1.0.0"]
    assert gp.core_requirements("1.0.0") == []


def test_multilabel_binarizer_takes_label_sets():
    # scikit-learn's fit(y): y an iterable of label collections (lane mlb-fix's FOR api-fix)
    mlb = ml.MultiLabelBinarizer()
    assert np.asarray(mlb.fit_transform([[1, 2], [3], [2, 3]])).tolist() == [[1, 1, 0], [0, 0, 1], [0, 1, 1]]
    assert mlb.fit([[1, 2], [3], [2, 3]]) is mlb
    assert np.asarray(mlb.transform([[4, 1]])).tolist() == [[1, 0, 0]]
    texts = ml.MultiLabelBinarizer().fit_transform([["a", "b"], ["c"], ["b", "c"]])
    assert np.asarray(texts).tolist() == [[1, 1, 0], [0, 0, 1], [0, 1, 1]]
    # lane last-py (core11 R3 / R6): a Python set or tuple sample is listed, an empty sample has no label (its dtype
    # never read), a numpy sample of another int dtype is described and converted by the core
    mixed = ml.MultiLabelBinarizer().fit_transform([{1, 2}, set(), (3,), np.asarray([2], dtype=np.int16)])
    assert np.asarray(mixed).tolist() == [[1, 1, 0], [0, 0, 0], [0, 0, 1], [0, 1, 0]]


def test_sequential_add_with_arguments_is_the_layer_method():
    # old _x_sequence_model.py:247: add("linear", 8) is linear(8)
    assert ml.Sequential().add("linear", 8).add("relu").layers == ml.Sequential().linear(8).relu().layers


def test_kernel_pca_fit_transform_ignores_fit_params():
    # old _decomp_kernel_pca.py:159: params "Ignored"
    X = np.array([[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]], dtype=np.float32)
    plain = np.asarray(ml.KernelPCA(n_components=1).fit_transform(X))
    assert as_bytes(np.asarray(ml.KernelPCA(n_components=1).fit_transform(X, sample_weight=None))) == as_bytes(plain)


def test_vendor_used_answers_the_same_for_either_mode():
    # old _survx_rsf.py:148
    rsf = ml.RandomSurvivalForest()
    assert rsf.vendor_used(numeric_mode="fast") == rsf.vendor_used() == rsf.vendor_used(numeric_mode="identical")


def test_assigned_fitted_arrays_are_the_models():
    # old setters: _neighbors_chi2_samplers.py:237 (random_weights_), _cnn_layers.py:461-489 (running stats)
    X = np.abs(np.arange(12, dtype=np.float32).reshape(6, 2)) + 0.5
    sampler = ml.SkewedChi2Sampler(n_components=3, random_state=0).fit(X)
    w = np.full(np.asarray(sampler.random_weights_).shape, 0.25, dtype=np.float32)
    sampler.random_weights_ = w
    assert np.asarray(sampler.random_weights_).tolist() == w.tolist()
    bn = ml.BatchNorm1d(2)
    bn.running_mean_ = np.array([1.0, 2.0], dtype=np.float32)
    assert np.asarray(bn.running_mean_).reshape(-1).tolist() == [1.0, 2.0]


def test_an_assigned_projection_answers_the_next_transform():
    # old _decomp_owner.py:41 `_RandomProjection.components_` setter
    X = np.arange(12, dtype=np.float32).reshape(3, 4)
    model = ml.GaussianRandomProjection(n_components=2, random_state=0).fit(X)
    model.components_ = np.zeros((2, 4), dtype=np.float32)
    assert np.asarray(model.transform(X)).tolist() == [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
