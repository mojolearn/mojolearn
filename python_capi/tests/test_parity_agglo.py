# SPDX-License-Identifier: Apache-2.0
"""AgglomerativeClustering at the Python boundary of the generated adapter: the default linkage, the returned label
and tree arrays, predict's fitted snapshot, deepcopy and lifetime, the refusals' classes and words (prediction data
without a predict rule, the dense-matrix row bound, `c`, a connectivity callable, a non-bool prediction_data, a
protocol object), none of which calls back into the caller's Python.

Moved from the old package's test (audit parity-tests E, 2026-12-09):
bindings/mojolearn/tests/test_agglo_native_boundary.py at e8b04101e1^, inputs and expected words as they were. The
core's wording of these refusals is also checked natively (src/checks/native_tests/cfb_agglo_run.mojo units 7 and
the prediction-data unit); the typed request layout is src/checks/native_tests/agglo_contract.mojo. Not moved (the
old package's mechanisms): the legacy `_backend` compute entries and descriptor factories, the `_fit_X` / `labels_`
re-pointing of the old Python-side owner, the internal `_hierarchy_impl._NATIVE` predict leaf.

PARALLEL PLAN: every test fits its own 8-row model (the bound test refuses before allocating); nothing is shared, so
`pytest -n <cores>` splits them.
"""
import copy
import gc
import inspect
import weakref

import pytest

import mojolearn_capi as ml
from mojolearn_capi import core_text

np = pytest.importorskip("numpy")


def _x():
    return np.array([[0, 0], [0.1, 0], [0, 0.1], [0.1, 0.1],
                     [4, 4], [4.1, 4], [4, 4.1], [4.1, 4.1]], dtype=np.float32)


def _model(**options):
    settings = dict(n_clusters=2, linkage="single", metric="euclidean", prediction_data=True)
    settings.update(options)
    return ml.AgglomerativeClustering(**settings)


def _not_fitted(model):
    with pytest.raises(Exception):
        model.labels_


_PREDICTION_DATA_RULE = ("prediction_data=True needs linkage='single' with metric='euclidean' or 'l2', the only "
                         "settings with a predict rule")


def test_agglo_default_linkage_is_ward():
    assert inspect.signature(ml.AgglomerativeClustering).parameters["linkage"].default == "ward"
    model = ml.AgglomerativeClustering()
    assert model.linkage == "ward"
    assert model.get_params()["linkage"] == "ward"
    labels = np.asarray(model.fit_predict(_x())).tolist()
    assert len(set(labels[:4])) == 1 and len(set(labels[4:])) == 1 and labels[0] != labels[4]
    assert int(model.n_boruvka_rounds_) == -1


def test_agglo_fit_predict_returns_the_labels_and_tree():
    model = _model(compute_distances=True)
    labels = np.asarray(model.fit_predict(_x()))
    assert labels.tolist() == np.asarray(model.labels_).tolist()
    assert np.asarray(model.children_).shape == (7, 2)
    assert np.asarray(model.distances_).shape == (7,)


def test_agglo_predict_keeps_the_fitted_snapshot():
    x = _x()
    model = _model().fit(x)
    expected = np.asarray(model.predict(_x())).tolist()
    x[:] = 100
    assert np.asarray(model.predict(_x())).tolist() == expected


def test_agglo_deepcopy_predicts_and_refits():
    model = _model().fit(_x())
    expected = np.asarray(model.predict(_x())).tolist()
    restored = copy.deepcopy(model)
    assert np.asarray(restored.predict(_x())).tolist() == expected
    assert restored.fit(_x()) is restored
    assert model.fit(_x()) is model


def test_agglo_fitted_model_does_not_keep_itself_alive():
    model = _model().fit(_x())
    model.predict(_x())
    reference = weakref.ref(model)
    del model
    gc.collect()
    assert reference() is None


@pytest.mark.parametrize("options", [{}, {"linkage": "complete"}, {"linkage": "average"},
                                     {"linkage": "single", "metric": "cosine"}])
def test_agglo_prediction_data_without_predict_rule_is_refused_at_fit(options):
    model = ml.AgglomerativeClustering(n_clusters=2, prediction_data=True, **options)
    with pytest.raises(NotImplementedError, match=_PREDICTION_DATA_RULE):
        model.fit(_x())
    _not_fitted(model)
    with pytest.raises(NotImplementedError, match=_PREDICTION_DATA_RULE):
        ml.AgglomerativeClustering(n_clusters=2, prediction_data=True, **options).fit_predict(_x())
    assert ml.AgglomerativeClustering(n_clusters=2, **options).fit(_x() + 1.0).labels_ is not None


def test_agglo_default_linkage_predict_is_refused_in_words():
    model = ml.AgglomerativeClustering(n_clusters=2).fit(_x())
    model.set_params(prediction_data=True)
    with pytest.raises(NotImplementedError,
                       match="only linkage='single' with metric='euclidean' or 'l2' has a predict rule"):
        model.predict(_x())


@pytest.mark.parametrize("options", [{}, {"linkage": "average"}, {"linkage": "single", "compute_distances": True}])
def test_agglo_tree_route_dense_bound_is_refused_before_allocation(options):
    linkage = options.get("linkage", "ward")
    x = np.zeros((46341, 1), dtype=np.float32)
    with pytest.raises(ValueError, match=r"n_rows=46341 > 46340; linkage='%s' builds its tree from the dense n x n "
                                         r"float32 dissimilarity matrix \(8\.0 GiB at this n\)" % linkage):
        ml.AgglomerativeClustering(n_clusters=2, **options).fit(x)


def test_agglo_prediction_data_must_be_an_exact_bool():
    model = _model(prediction_data=1)
    with pytest.raises(TypeError, match="prediction_data must be a bool"):
        model.fit(_x())
    _not_fitted(model)


def test_agglo_connectivity_callable_is_refused_without_call():
    calls = []

    def connectivity(x):
        calls.append(True)
        return np.eye(len(x), dtype=np.float32)

    with pytest.raises(TypeError) as info:
        _model(connectivity=connectivity).fit(_x())
    assert "connectivity" in core_text(info.value)
    assert calls == []


@pytest.mark.parametrize("value", [np.array(7), np.array([7])])
def test_agglo_c_refusal_does_not_call_numpy_formatters(value):
    calls = []

    def forbidden(v):
        calls.append(True)
        raise AssertionError("array formatter was called")

    with np.printoptions(formatter={"all": forbidden}):
        with pytest.raises(NotImplementedError, match="c=.*refused"):
            _model(c=value).fit(_x())
    assert calls == []


@pytest.mark.parametrize("field", ["n_clusters", "linkage", "metric", "c", "compute_full_tree",
                                   "distance_threshold", "compute_distances", "prediction_data"])
def test_agglo_protocol_objects_are_refused_without_hooks(field):
    calls = []

    class Protocol:
        @property
        def __class__(self):
            calls.append("class")
            return int

        def __int__(self):
            calls.append("int")
            return 2

        def __float__(self):
            calls.append("float")
            return 0.5

        def __bool__(self):
            calls.append("bool")
            return True

        def __eq__(self, other):
            calls.append("eq")
            return False

        def __hash__(self):
            calls.append("hash")
            return 0

        def __repr__(self):
            calls.append("repr")
            return "native"

    model = _model()
    with pytest.raises(TypeError):
        setattr(model, field, Protocol())
        model.fit(_x())
    assert calls == []
