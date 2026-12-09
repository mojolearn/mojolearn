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
