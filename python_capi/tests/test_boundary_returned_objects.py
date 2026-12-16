# SPDX-License-Identifier: Apache-2.0
"""The Python objects a call returns (lane mrun-py, 2026-12-09; AGENTS.md part 5: returned objects and dtypes are
Python's): a run that numpyro's MCMC answers None answers None; dictionaries of samples keyed by their sites; a fitted
record a tuple of a Python int and float; the result classes and call forms the old package had.

Only the tests whose rows have no other home yet stay here (~/mojolearn-evidence/briefs-20261215/w380-map.tsv names the
reason of each); the rest are cases of the Python forms test over the stand-in library
(python_capi/tests/test_stub_forms.py), member cases the C program replays
(src/capi/tests/member_cases_old_python.json, function_conformance_old_python.json) or the Mojo check
tests/native/boundary_models_lifetime_check.mojo.

Successor rows: checks-a 8, 36, 164, 184; the api-fix rows below. Literals (shapes, dtypes, counts) are the old tests'.

PARALLEL PLAN: every test is independent (`pytest -n <cores>`)."""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

from _boundary_models import as_bytes  # noqa: E402


def _a(x):
    return np.asarray(x)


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


# ---- fitted records (checks-a 36)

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


def test_unfitted_causal_objects_have_no_digest():
    causal = ml.causal
    for obj in (causal.LogisticRegressionPropensityModel(), causal.IPWEstimator(), causal.DRLearner(),
                causal.NearestNeighborMatch(), causal.SLearner(), causal.TLearner(), causal.XLearner()):
        assert not hasattr(obj, "digest_"), type(obj).__name__


# ---- lane api-fix (2026-12-09): the returned objects and call forms the final API comparison found lost
# (api-parity2-a / -b / -c), each as the old package answered it (git 216b2387dc bindings/mojolearn/...)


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
