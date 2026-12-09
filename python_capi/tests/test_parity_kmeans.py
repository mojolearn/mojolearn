# SPDX-License-Identifier: Apache-2.0
"""KMeans at the Python boundary: what the old package's bindings/mojolearn/tests/test_kmeans_native_boundary.py (last
at e8b04101e1^) checked there and no current file did (audit parity-tests E, chunk 2). The fit and query arithmetic is
native (src/checks/native_tests/kmeans_native.mojo); here the public answers on the old six-row fixture, the
non-finite query refusal that leaves the model as it was, copies, replaced centers, the refusal of a callable init and
of parameter objects whose conversion hooks must never run, the order of the parameter refusals, the numeric and text
scalar forms admitted, and the forms that are not widened.

Parameters are given at construction (the core reads them there); the old tests' `vars(model)[...]` rebinding, the
provider and legacy-entry seams, the `_resident_holder` field and `__setstate__`'s dictionary admission were mechanisms
of the old package (gone with it). Expected values are the old test's literals. PARALLEL PLAN: every test is
independent (`pytest -n <cores>`)."""
import copy
import gc
import weakref

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

LABELS = [0, 0, 0, 1, 1, 1]


def _data():
    return np.array([[-1, 0], [0, 0], [1, 0], [9, 0], [10, 0], [11, 0]], dtype=np.float32)


def _settings(**over):
    kw = dict(n_clusters=2, init="array", init_centroids=np.array([[0, 0], [10, 0]], dtype=np.float32), n_init=1,
              max_iter=10, random_state=7, numeric_mode="identical")
    kw.update(over)
    return kw


def _model(**over):
    return ml.KMeans(**_settings(**over))


@pytest.mark.parametrize("method", ["fit", "fit_predict", "fit_transform"])
def test_public_answers_and_release(method):
    model = _model()
    result = getattr(model, method)(_data())
    if method == "fit":
        assert result is model
    else:
        assert np.asarray(result).shape == ((6,) if method == "fit_predict" else (6, 2))
    np.testing.assert_array_equal(np.asarray(model.predict(_data())), LABELS)
    np.testing.assert_allclose(np.asarray(model.transform(_data()))[0], [1, 121], rtol=0, atol=1e-5)
    reference = weakref.ref(model)
    if result is model:
        result = None
    del model
    gc.collect()
    assert reference() is None


def test_replaced_centers_answer_the_next_query_and_are_detached():
    model = _model().fit(_data())
    query = np.array([[1, 0]], dtype=np.float32)
    np.testing.assert_array_equal(np.asarray(model.predict(query)), [0])
    replacement = np.array([[100, 0], [10, 0]], dtype=np.float32)
    model.cluster_centers_ = replacement
    np.testing.assert_array_equal(np.asarray(model.predict(query)), [1])
    np.testing.assert_array_equal(np.asarray(model.cluster_centers_), [[100, 0], [10, 0]])
    replacement[0, 0] = 0
    np.testing.assert_array_equal(np.asarray(model.predict(query)), [1])


@pytest.mark.parametrize("method", ["predict", "transform"])
def test_nonfinite_query_is_refused_before_public_output(method):
    model = _model().fit(_data())
    before = np.asarray(model.cluster_centers_).copy()
    query = _data()
    query[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or infinity"):
        getattr(model, method)(query)
    np.testing.assert_array_equal(np.asarray(model.cluster_centers_), before)


@pytest.mark.parametrize("copier", [copy.copy, copy.deepcopy])
def test_a_copy_predicts_as_the_model(copier):
    model = _model().fit(_data())
    model.predict(_data())
    restored = copier(model)
    np.testing.assert_array_equal(np.asarray(restored.predict(_data())), LABELS)


def _hooked_scalar(kind, calls):
    def forbidden(self, *args, **kwargs):
        calls.append(kind)
        raise AssertionError("Python scalar hook executed")

    hooks = dict.fromkeys(("__int__", "__index__", "__float__", "__gt__", "__eq__", "__hash__", "__repr__"),
                          forbidden)
    hooks["__class__"] = property(forbidden)
    if kind == "metaclass":
        meta = type("HookedMeta", (type,), {"__name__": property(forbidden)})
        return meta("HookedObject", (), hooks)()
    if kind == "object_array":
        value = np.empty((), dtype=object)
        value[()] = type("HookedObject", (), hooks)()
        return value
    base, value = {"object": (object, None), "int": (int, 2), "float": (float, 0.01), "str": (str, "array"),
                   "np_str": (np.str_, "array")}[kind]
    cls = type("HookedScalar", (base,), hooks)
    return cls() if base is object else cls(value)


@pytest.mark.parametrize("field,kind", [
    ("n_clusters", "object"), ("n_clusters", "int"),
    ("metric", "object"), ("metric", "str"), ("metric", "np_str"), ("metric", "int"),
    ("init", "str"), ("init", "np_str"), ("init", "int"), ("init", "object"),
    ("oversampling_factor", "object"), ("oversampling_factor", "int"),
    ("oversampling_factor", "float"), ("oversampling_factor", "metaclass"),
    ("tol", "object"), ("tol", "float"), ("tol", "object_array"),
    ("random_state", "object"), ("random_state", "int"), ("random_state", "object_array"),
    ("max_iter", "object"), ("n_init", "object"),
])
def test_a_hooked_parameter_is_refused_before_python_hooks(field, kind):
    calls = []
    with pytest.raises((TypeError, ValueError)):
        _model(**{field: _hooked_scalar(kind, calls)}).fit(_data())
    assert calls == []


def test_callable_init_is_refused_without_calling_it():
    calls = []

    def init(*args, **kwargs):
        calls.append(True)
        raise AssertionError("Python init executed")

    with pytest.raises(TypeError, match="Python init callbacks are not accepted"):
        _model(init=init).fit(_data())
    assert calls == []


@pytest.mark.parametrize("stage,late_field,message", [
    ("init", "metric", "init must be one of"),
    ("metric", "oversampling_factor", "metric must be one of"),
    ("factor", "tol", "oversampling_factor must be a float"),
    ("X", "n_clusters", "2-D"),
    ("clusters", "tol", "exceeds n_samples"),
    ("centers", "tol", "init_centroids must be"),
    ("weights", "tol", "sample_weight"),
    ("tol", "random_state", "could not convert string to float"),
    ("tol", "max_iter", "could not convert string to float"),
])
def test_an_earlier_refusal_precedes_a_later_parameter(stage, late_field, message):
    calls = []
    over = {}
    source, weights = _data(), None
    if stage in ("init", "metric"):
        over[stage] = "unknown"
    elif stage == "factor":
        over["oversampling_factor"] = "invalid"
    elif stage == "X":
        source = source[:, 0]
    elif stage == "clusters":
        over["n_clusters"] = 7
    elif stage == "centers":
        over["init_centroids"] = np.zeros((1, 2), dtype=np.float32)
    elif stage == "weights":
        weights = np.ones(5, dtype=np.float32)
    elif stage == "tol":
        over["tol"] = "invalid"
    over[late_field] = _hooked_scalar("object", calls)
    with pytest.raises((TypeError, ValueError), match=message):
        _model(**over).fit(source, sample_weight=weights)
    assert calls == []


@pytest.mark.parametrize("variant", ["numeric", "text", "bytes", "extended_real", "zero_dimensional", "init_code",
                                     "centers"])
def test_exact_scalar_forms_and_explicit_centers_remain_supported(variant):
    over = {}
    if variant == "numeric":
        over = dict(n_clusters=np.int64(2), max_iter=np.int32(10), n_init=np.int64(1), tol=np.float32(0.0001),
                    random_state=np.uint32(7), oversampling_factor=np.float64(2))
    elif variant == "text":
        over = dict(init=np.str_("array"), metric=np.str_("euclidean"), tol=np.str_("0.0001"),
                    random_state=np.str_("7"))
    elif variant == "bytes":
        over = dict(tol=np.bytes_("0.0001"), random_state=np.bytes_("7"))
    elif variant == "extended_real":
        over = dict(tol=np.longdouble(0.0001), random_state=np.longlong(7))
    elif variant == "zero_dimensional":
        over = dict(tol=np.array(0.0001), random_state=np.array(7))
    elif variant == "init_code":
        over = dict(init=2)
    elif variant == "centers":
        over = dict(init=np.array([[0, 0], [10, 0]], dtype=np.float32), init_centroids=None)
    model = _model(**over).fit(_data())
    np.testing.assert_array_equal(np.asarray(model.predict(_data())), LABELS)


@pytest.mark.parametrize("field,value,message", [
    ("init", np.int64(2), "2-D"),
    ("oversampling_factor", np.float32(2), "oversampling_factor must be a float"),
    ("oversampling_factor", True, "oversampling_factor must be a float"),
])
def test_scalar_admission_does_not_widen_existing_parameter_routes(field, value, message):
    with pytest.raises((TypeError, ValueError), match=message):
        _model(**{field: value}).fit(_data())
