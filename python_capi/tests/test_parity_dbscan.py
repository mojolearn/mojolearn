# SPDX-License-Identifier: Apache-2.0
"""DBSCAN at the Python boundary (audit parity-tests E, chunk 2, 2026-12-09): the public half of the old package's
bindings/mojolearn/tests/test_dbscan_native_boundary.py (last at e8b04101e1^). Its legacy-entry, descriptor-factory,
resident-holder, publication-order and rebound-fitted-array seams are gone with the old Python owner; the door's
checks and refusal words are native (src/checks/native_tests/dbscan_door_run.mojo, dbscan_options.mojo,
dbscan_contract.mojo); copies and collection are the shared runtime's (python_capi/tests/test_runtime.py).

Ported: fit returns the estimator and predict / fit_predict answer one label per row; the fitted attributes' dtype and
width; a parameter rebound to an object with numeric, string and hash hooks is refused (TypeError) without running a
hook; predict leaves the estimator's public namespace as it was; the fit does not read the caller's X after it
returns; prediction_data=True with metric='precomputed' is refused before eps is validated; a sample_weight of the
wrong length is refused and leaves the estimator unfitted; an array-valued metric is refused without calling NumPy's
formatters.

Names called: python_capi/mojolearn_capi/_generated_estimators.py DBSCAN (fit, fit_predict, predict, labels_,
core_sample_indices_, components_); _runtime.py `_Estimator.__setattr__` (set_params of a parameter),
`__sklearn_is_fitted__`.

PARALLEL PLAN: independent tests: `pytest -n <cores>`.
"""
import pytest

import mojolearn_capi as ml

np = pytest.importorskip("numpy")
IDENTICAL = ml.column()["numeric_mode"] == "identical"


def _x():
    return np.array([[0, 0], [0.1, 0], [2, 2], [2.1, 2], [10, 10]], dtype=np.float32)


def _model(**options):
    settings = dict(eps=0.25, min_samples=2, algorithm="brute", prediction_data=True)
    if IDENTICAL:
        settings["numeric_mode"] = "identical"
    settings.update(options)
    return ml.DBSCAN(**settings)


def test_fit_returns_the_estimator_and_one_label_per_row():
    model = _model()
    assert model.fit(_x()) is model
    assert np.asarray(model.predict(_x()[:2])).shape == (2,)
    assert np.asarray(model.fit_predict(_x())).shape == (5,)


def test_fitted_attribute_forms():
    model = _model()
    model.fit_predict(_x())
    assert np.asarray(model.core_sample_indices_).dtype == np.dtype("int32")
    assert np.asarray(model.components_).shape[1] == 2


@pytest.mark.parametrize("field", ["eps", "min_samples", "metric", "algorithm", "max_mbytes_per_batch",
                                   "max_iterations", "prediction_data"])
def test_rebound_parameter_protocols_are_refused_without_hooks(field):
    model = _model().fit(_x())
    calls = []

    class Protocol:
        @property
        def __class__(self):
            calls.append("class")
            return float

        def __float__(self):
            calls.append("float")
            return 0.25

        def __int__(self):
            calls.append("int")
            return 2

        def __index__(self):
            calls.append("index")
            return 2

        def __bool__(self):
            calls.append("bool")
            return True

        def __hash__(self):
            calls.append("hash")
            return 0

        def __str__(self):
            calls.append("str")
            return "euclidean"

        def __repr__(self):
            calls.append("repr")
            return "native"

    with pytest.raises(TypeError):
        setattr(model, field, Protocol())
        model.fit(_x())
    assert calls == []


def test_predict_keeps_the_public_namespace_unchanged():
    model = _model().fit(_x())
    before = dict(vars(model))
    model.predict(_x()[:2])
    after = vars(model)
    assert before.keys() == after.keys()
    assert all(after[name] is value for name, value in before.items())
    model.predict(_x()[2:4])
    assert all(vars(model)[name] is value for name, value in before.items())


def test_fit_is_independent_of_caller_mutation():
    x = _x()
    model = _model().fit(x)
    expected = np.asarray(model.predict(_x())).copy()
    x[:] = 100
    np.testing.assert_array_equal(np.asarray(model.predict(_x())), expected)


def test_precomputed_prediction_refusal_precedes_eps_validation():
    with pytest.raises(ValueError, match="prediction_data=True.*precomputed"):
        _model(metric="precomputed", algorithm="rbc", eps=-1).fit(np.zeros((5, 5), dtype=np.float32))


def test_invalid_weight_is_refused_and_leaves_the_estimator_unfitted():
    model = _model()
    with pytest.raises(ValueError):
        model.fit(_x(), sample_weight=np.ones(4, dtype=np.float32))
    assert not model.__sklearn_is_fitted__()


def test_invalid_array_metric_does_not_invoke_numpy_formatters():
    calls = []

    def forbidden(value):
        calls.append(True)
        raise AssertionError("NumPy formatter was called")

    with np.printoptions(formatter={"all": forbidden}):
        with pytest.raises(ValueError, match="metric=.*refused"):
            _model(metric=np.array(1.0)).fit(_x())
    assert calls == []
