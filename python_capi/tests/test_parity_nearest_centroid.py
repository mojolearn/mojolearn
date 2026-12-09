# SPDX-License-Identifier: Apache-2.0
"""NearestCentroid at the Python boundary: what the old package's bindings/mojolearn/tests/
test_nearest_centroid_native_state.py (last at e8b04101e1^) checked there and no current file did (audit parity-tests
E, chunk 5): an empty query refused by every query method in the core's words, a returned array that keeps its values
after the input, the model and the priors change, and a refused fit that publishes nothing. The plan's numerics are
the native checks (src/checks/native_tests/nearest_centroid_native.mojo, parity_nearest_centroid.mojo).

No expected value is computed with NumPy: NumPy lays out inputs and copies an answer to compare it later.
PARALLEL PLAN: every test is independent (`pytest -n <cores>`)."""
import gc

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

_X = np.array([[-2, -1], [-2, 1], [2, -1], [2, 1]], dtype=np.float32)
_Y = [0, 0, 1, 1]


@pytest.mark.parametrize("method", ["predict", "decision_function", "predict_proba", "predict_log_proba"])
def test_empty_query_is_refused(method):
    model = ml.NearestCentroid().fit(_X, _Y)
    # admission refuses the empty query before any kernel runs (core/admitted_f32_plan.mojo admitted_empty_refuse)
    with pytest.raises((ValueError, RuntimeError), match="X is empty"):
        getattr(model, method)(np.empty((0, 2), dtype=np.float32))


def test_query_outputs_detach_from_inputs_model_and_priors():
    model = ml.NearestCentroid(priors=np.array([0.1, 0.9])).fit(_X, _Y)
    query = np.array([[-2, 0], [0, 0], [2, 0]], dtype=np.float32)
    output = model.predict_proba(query)
    expected = np.asarray(output).copy()
    query[:] = 100
    model.set_params(priors=np.array([0.9, 0.1]))
    del model, query
    gc.collect()
    assert np.array_equal(np.asarray(output), expected)


def test_variance_refusal_publishes_nothing():
    model = ml.NearestCentroid(priors=np.array([2.0, 1.0]))
    # the core's text (neighbors/neighbors_local_run.mojo nc_check_variance) carries no class word of its own
    with pytest.raises((ValueError, RuntimeError), match="All features have zero variance"):
        model.fit(np.ones((4, 2), dtype=np.float32), _Y)
    assert not hasattr(model, "class_prior_")
    assert not hasattr(model, "centroids_")
