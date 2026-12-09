# SPDX-License-Identifier: Apache-2.0
"""The cluster family at the Python boundary: what the old package's bindings/mojolearn/tests/
test_cluster_fit_loop.py, test_cluster_input_refusals.py and test_cluster_native_boundary.py (last at e8b04101e1^)
checked there and no current file did (audit parity-tests E, chunk 2).

`fit_loop_`: the step counts are native (src/checks/native_tests/kmeans_native.mojo `test_fit_loop`,
kmeans_variants_native.mojo `fit_loop_case`); here its Python type, its absence before a fit and on a loaded model.
Refusals: the non-finite input words of KMeans, DBSCAN and KernelDensity (exact text), Embedding's float ids (the C
smoke src/capi/tests/smoke_p3nngraph.h holds the forward's text; here a list, an array and backward), a 1-D X, a
query before fit, a callable initializer and parameter objects whose conversion hooks must never run. The old tests'
wrapper, descriptor, module-hook and Python-side learned-state seams were mechanisms of the old package (gone with it).
Expected values are literals. PARALLEL PLAN: every test is independent (`pytest -n <cores>`)."""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

NotFittedError = ml.exceptions.NotFittedError


# ---------------------------------------------------------------- fit_loop_ (test_cluster_fit_loop.py)


def _rows():
    return np.array([[-1, 0], [0, 0], [1, 0], [9, 0], [10, 0], [11, 0]], dtype=np.float32)


def _kmeans():
    return ml.KMeans(n_clusters=2, init="random", n_init=2, max_iter=3, tol=1e30, random_state=7)


def _minibatch():
    return ml.MiniBatchKMeans(n_clusters=2, max_iter=3, batch_size=6, tol=0.0, max_no_improvement=None,
                              random_state=7)


@pytest.mark.parametrize("make", [_kmeans, _minibatch], ids=["KMeans", "MiniBatchKMeans"])
def test_fit_loop_is_a_tuple_of_int_and_float_after_fit(make):
    loop = make().fit(_rows()).fit_loop_
    assert type(loop) is tuple and len(loop) == 2
    iterations, milliseconds = loop
    assert type(iterations) is int and type(milliseconds) is float
    assert iterations > 0 and milliseconds >= 0.0


def test_minibatch_fit_loop_counts_the_steps():
    model = _minibatch().fit(_rows())
    assert model.fit_loop_[0] == model.n_steps_ == 3


@pytest.mark.parametrize("make", [_kmeans, _minibatch], ids=["KMeans", "MiniBatchKMeans"])
def test_fit_loop_raises_before_fit_like_the_other_fitted_attributes(make):
    model = make()
    with pytest.raises(AttributeError):
        model.n_iter_
    with pytest.raises(AttributeError):
        model.fit_loop_


def test_loaded_kmeans_has_no_fit_loop(tmp_path):
    model = _kmeans().fit(_rows())
    path = str(tmp_path / "model.npz")
    model.save(path)
    back = ml.KMeans.load(path)
    assert back.n_iter_ == model.n_iter_
    with pytest.raises(AttributeError):
        back.fit_loop_


# ---------------------------------------------------------------- non-finite refusals (test_cluster_input_refusals.py)


def _x():
    return np.random.default_rng(0).normal(size=(64, 3)).astype(np.float32)


def _raises(exc, needle, fn, *a, **kw):
    with pytest.raises(exc) as refused:
        fn(*a, **kw)
    assert needle in str(refused.value), str(refused.value)


def test_kmeans_refuses_non_finite():
    x = _x()
    xn = x.copy()
    xn[5, 1] = np.nan
    xi = x.copy()
    xi[7, 0] = np.inf
    _raises(ValueError, "Input X contains NaN or infinity (KMeans).", ml.KMeans(3).fit, xn)
    _raises(ValueError, "Input X contains NaN or infinity (KMeans).", ml.KMeans(3).fit, xi)
    _raises(ValueError, "Input init_centroids contains NaN or infinity (KMeans).",
            ml.KMeans(3, init="array", init_centroids=xn[4:7]).fit, x)
    w = np.ones(64)
    w[0] = np.nan
    _raises(ValueError, "Input sample_weight contains NaN", ml.KMeans(3).fit, x, sample_weight=w)
    m = ml.KMeans(3, random_state=0).fit(x)
    _raises(ValueError, "Input X contains NaN or infinity (KMeans).", m.predict, xn)
    _raises(ValueError, "Input X contains NaN or infinity (KMeans).", m.transform, xi)
    # the finite path is untouched
    assert np.isfinite(float(m.inertia_))
    assert np.array_equal(np.asarray(m.predict(x)), np.asarray(m.labels_))


def test_dbscan_refuses_non_finite():
    x = _x()
    for bad in (np.nan, -np.inf):
        xb = x.copy()
        xb[3, 2] = bad
        _raises(ValueError, "Input X contains NaN or infinity (DBSCAN).", ml.DBSCAN(eps=1.0).fit, xb)
    assert np.asarray(ml.DBSCAN(eps=1.0).fit(x).labels_).shape == (64,)


def test_kde_refuses_non_finite_at_fit():
    x = _x()
    xn = x.copy()
    xn[0, 0] = np.nan
    _raises(ValueError, "Input X contains NaN or infinity (KernelDensity).", ml.KernelDensity().fit, xn)
    assert np.isfinite(np.asarray(ml.KernelDensity().fit(x).score_samples(x))).all()


def test_embedding_refuses_float_ids():
    w = np.arange(20 * 4, dtype=np.float32).reshape(20, 4)
    e = ml.Embedding(20, 4, weight=w)
    _raises(TypeError, "ids must be integers", e.forward, [1.5])
    _raises(TypeError, "ids must be integers", e.forward, np.array([1.0, 2.0]))
    _raises(TypeError, "ids must be integers", e.backward, np.array([1.0]), np.ones((1, 4), np.float32))
    assert np.array_equal(np.asarray(e.forward([1, 2])), w[[1, 2]])
    assert np.array_equal(np.asarray(e.forward(np.array([3], np.int64))), w[[3]])


# ---------------------------------------------------------------- the boundary (test_cluster_native_boundary.py)


def _poison(calls):
    def fail(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("Python callback executed")
    return fail


@pytest.mark.parametrize("name", ["MiniBatchKMeans", "BisectingKMeans", "MeanShift", "OPTICS",
                                  "AffinityPropagation", "BayesianGaussianMixture"])
def test_a_one_dimensional_x_is_refused(name):
    model = getattr(ml, name)(numeric_mode="identical")
    with pytest.raises(ValueError, match="Expected 2D array"):
        model.fit(np.ones(3, dtype=np.float32))


@pytest.mark.parametrize("name", ["MiniBatchKMeans", "BisectingKMeans", "MeanShift", "AffinityPropagation",
                                  "BayesianGaussianMixture"])
def test_a_query_before_fit_is_not_fitted_error(name):
    model = getattr(ml, name)(numeric_mode="identical")
    with pytest.raises(NotFittedError):
        model.predict(np.ones((3, 2), dtype=np.float32))


@pytest.mark.parametrize("name", ["MiniBatchKMeans", "KMeans"])
def test_a_callback_initializer_is_refused_without_calling_it(name):
    calls = []
    with pytest.raises(TypeError, match="explicit initial centers"):
        getattr(ml, name)(n_clusters=2, init=_poison(calls), numeric_mode="identical").fit(
            np.ones((4, 2), dtype=np.float32))
    assert calls == []


@pytest.mark.parametrize("field,base,hook", [("damping", float, "__float__"), ("max_iter", int, "__int__"),
                                             ("random_state", int, "__lt__")])
def test_affinity_parameter_protocols_are_refused_without_execution(field, base, hook):
    calls = []
    hostile = type("Hostile", (base,), {hook: _poison(calls)})
    with pytest.raises(TypeError):
        ml.AffinityPropagation(numeric_mode="identical", **{field: hostile(1)}).fit(np.ones((4, 2), dtype=np.float32))
    assert calls == []


def test_cluster_fit_returns_the_model_and_a_label_array():
    model = ml.MiniBatchKMeans(n_clusters=2, max_iter=2, batch_size=4, n_init=1, random_state=7,
                               numeric_mode="identical")
    x = np.asarray([[0, 0], [0, 1], [8, 8], [8, 9]], dtype=np.float32)
    assert model.fit(x) is model
    result = model.predict(x)
    assert type(result) is np.ndarray and result.dtype == np.dtype("int32")
    assert result.shape == (4,)
