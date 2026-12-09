# SPDX-License-Identifier: Apache-2.0
"""OneClassSVM at the Python boundary: what the old package's bindings/mojolearn/tests/
test_ocsvm_native_transport_boundary.py (last at e8b04101e1^) checked there and no current file did (audit parity-tests
E, chunk 5): gamma and the numeric options given as NumPy scalars and 0-d arrays, the resolved `_gamma`, the fitted
attributes' dtypes and shapes, returned arrays that outlive the model, pickling, the refusals that publish nothing,
a path-like or multi-element value refused without calling its Python hooks, and kernel='precomputed' as a 0-d
array. The solver and kernel numerics are src/checks/native_tests/ocsvm_native.mojo.

Expected values are literals: on the two training rows [-1, 0] and [1, 0] (nu 0.5) the dual coefficients are 1/2 each,
the score of a query x is (exp(-g (x - 1)^2) + exp(-g (x + 1)^2)) / 2, written out below for g = 0.5 and g = 1.0,
and rho is (1 + exp(-2)) / 2 for g = 0.5. PARALLEL PLAN: every test is independent (`pytest -n <cores>`)."""
import gc
import pathlib
import pickle

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

# score_samples on the queries x = -2, -0.5, 0.5, 2 (second feature 0)
_SCORES = {
    0.5: [0.308819828125438, 0.603574684971473, 0.603574684971473, 0.308819828125438],
    1.0: [0.184001425487765, 0.442100003816635, 0.442100003816635, 0.184001425487765],
}
_RHO = 0.567667641618306  # (1 + exp(-2)) / 2, gamma 0.5
_DECISION = [0.308819828125438 - _RHO, 0.603574684971473 - _RHO, 0.603574684971473 - _RHO,
             0.308819828125438 - _RHO]


def _train():
    return np.array([[-1, 0], [1, 0]], dtype=np.float32)


def _query():
    return np.array([[-2, 0], [-0.5, 0], [0.5, 0], [2, 0]], dtype=np.float32)


def _model(**options):
    return ml.OneClassSVM(nu=0.5, tol=1e-6, **options)


def _close(got, want, atol=2e-4):
    got = np.asarray(got).tolist()
    return len(got) == len(want) and all(abs(g - w) <= atol for g, w in zip(got, want))


@pytest.mark.parametrize("gamma,resolved", [
    (np.array("auto"), 0.5),
    (np.array("scale"), 1.0),
    (np.array(0.5), 0.5),
    (np.array(0.5, dtype=object), 0.5),
])
def test_gamma_as_a_0d_array(gamma, resolved):
    model = _model(gamma=gamma).fit(_train())
    assert model._gamma == resolved
    assert _close(model.score_samples(_query()), _SCORES[resolved])


def test_fitted_attributes_outlive_the_model_and_pickle_keeps_the_fit():
    model = _model(gamma=0.5).fit(_train())
    dual = np.asarray(model.dual_coef_)
    support = np.asarray(model.support_)
    vectors = np.asarray(model.support_vectors_)
    assert dual.dtype == np.float32 and dual.shape == (1, 2)
    assert support.dtype == np.int32 and support.shape == (2,)
    assert model.n_features_in_ == 2 and model.fit_status_ == 0
    assert isinstance(model.n_iter_, int)
    restored = pickle.loads(pickle.dumps(model))
    del model
    gc.collect()
    assert _close(dual.ravel(), [0.5, 0.5])
    assert support.tolist() == [0, 1]
    assert vectors.tolist() == _train().tolist()
    assert _close(restored.score_samples(_query()), _SCORES[0.5])
    assert _close(restored.decision_function(_query()), _DECISION)
    labels = np.asarray(restored.predict(_query()))
    assert labels.dtype == np.int64
    assert labels.tolist() == [-1, 1, 1, -1]


@pytest.mark.parametrize("boxed", [False, True])
def test_a_path_gamma_is_refused_without_its_comparison_hook(boxed):
    calls = []

    class HookedPath(pathlib.PurePosixPath):
        def __eq__(self, other):
            calls.append((self, other))
            raise AssertionError("Python parameter comparison invoked")

        __hash__ = pathlib.PurePosixPath.__hash__

    value = HookedPath("not-a-gamma")
    value = np.array(value, dtype=object) if boxed else value
    with pytest.raises((TypeError, ValueError)):
        _model(gamma=value).fit(_train())
    assert calls == []


def test_an_unknown_kernel_array_is_refused_without_the_numpy_formatter():
    calls = []

    def hook(value):
        calls.append(value)
        raise AssertionError("NumPy formatter invoked")

    with np.printoptions(formatter={"all": hook}):
        with pytest.raises((NotImplementedError, ValueError, TypeError)):
            _model(kernel=np.array("unsupported")).fit(_train())
    assert calls == []


def test_refused_fits_publish_nothing():
    negative = _model(gamma="auto")
    # the core's text (cluster/xneighbors_admit.mojo) carries no class word of its own
    with pytest.raises((ValueError, RuntimeError), match="negative sample_weight"):
        negative.fit(_train(), sample_weight=np.array([1.0, -1.0], dtype=np.float32))
    assert not hasattr(negative, "support_")
    assert not hasattr(negative, "_gamma")
    iterations = _model(gamma="auto", max_iter="invalid")
    with pytest.raises(ValueError, match="invalid literal"):
        iterations.fit(_train())
    assert not hasattr(iterations, "support_")
    assert not hasattr(iterations, "_gamma")


@pytest.mark.parametrize("rank", [0, 1, 2])
def test_precomputed_kernel_as_an_array(rank):
    kernel = np.array("precomputed").reshape((1,) * rank)
    gram = np.eye(2, dtype=np.float32)
    query = np.array([[0.2, 0.2], [1.2, 0], [1, 1]], dtype=np.float32)
    model = _model(kernel=kernel)
    if rank == 0:
        model.fit(gram)
        assert _close(model.score_samples(query), [0.2, 0.6, 1.0])
        assert np.asarray(model.predict(query)).tolist() == [-1, 1, 1]
        return
    with pytest.raises((TypeError, ValueError, NotImplementedError)):
        model.fit(gram)
    assert not hasattr(model, "support_")


@pytest.mark.parametrize("storage", ["scalar", "array", "object_array"])
def test_numeric_options_as_numpy_values(storage):
    def scalar(value):
        if storage == "scalar":
            return np.int64(value) if isinstance(value, int) else np.float64(value)
        return np.array(value, dtype=object if storage == "object_array" else None)

    model = ml.OneClassSVM(nu=scalar(0.5), degree=scalar(3), coef0=scalar(0.0), max_iter=scalar(1000),
                           tol=scalar(1e-6), gamma=scalar(0.5)).fit(_train())
    assert _close(model.score_samples(_query()), _SCORES[0.5])
    assert np.asarray(model.predict(_query())).tolist() == [-1, 1, 1, -1]


@pytest.mark.parametrize("field", ["nu", "degree", "coef0", "max_iter", "tol", "gamma"])
def test_a_multielement_option_is_refused_without_converting_its_items(field):
    calls = []

    class ConversionHook:
        def __float__(self):
            calls.append("float")
            raise AssertionError("object element conversion invoked")

        def __int__(self):
            calls.append("int")
            raise AssertionError("object element conversion invoked")

    values = np.empty(2, dtype=object)
    values[:] = [ConversionHook(), ConversionHook()] if field != "gamma" else ["auto", "scale"]
    options = {"nu": 0.5, "tol": 1e-6, "gamma": "auto"}
    options[field] = values
    with pytest.raises((TypeError, ValueError)):
        ml.OneClassSVM(**options).fit(_train())
    assert calls == []
