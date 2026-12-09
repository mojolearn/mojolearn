# SPDX-License-Identifier: Apache-2.0
"""Parity audit E (chunk 3): the public HDBSCAN behaviours of the old test_hdbscan_host_lifetime.py and
test_hdbscan_native_boundary.py (bindings/mojolearn/tests/ at e8b04101e1^) that no current file checks: a fit over a
strided view of a large sample completes with finite core distances (the freed row-norm buffer regression), the
prediction answers survive pickling and the original's teardown, and the fit keeps its own copy of the caller's
rows. The old Python owner's dict identity, rebound counts, foreign keys and query-factory replacement were
mechanisms of the old package and are gone with it.

PARALLEL PLAN: independent tests (own estimators and inputs): `pytest -n <cores>`."""
import gc
import pickle

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402


def _points():
    return np.array([[0], [1], [2], [10], [11], [12]], dtype=np.float32)


def _model():
    return ml.HDBSCAN(min_samples=2, min_cluster_size=2, prediction_data=True, numeric_mode="identical").fit(_points())


@pytest.mark.parametrize("rows, options", [
    (2000, dict(min_cluster_size=8, min_samples=3, cluster_selection_method="leaf", allow_single_cluster=True)),
    (4000, dict(min_cluster_size=5)),
])
def test_hdbscan_row_norm_owner_survives_distance_tasks(rows, options):
    x = np.random.default_rng(0).standard_normal((4000, 16)).astype(np.float32)
    model = ml.HDBSCAN(prediction_data=True, **options).fit(x[:rows, :4])  # a strided view
    assert np.all(np.isfinite(np.asarray(model.core_distances_)))
    assert int(model.n_clusters_) > 0
    assert np.asarray(model.labels_).shape == (rows,)


def test_prediction_answers_survive_pickle_and_teardown():
    model = _model()
    labels = np.asarray(model.labels_).copy()
    restored = pickle.loads(pickle.dumps(model))
    model.close()
    del model
    gc.collect()
    predicted, strength = restored.approximate_predict(_points()[[1, 4]])
    np.testing.assert_array_equal(np.asarray(predicted), labels[[1, 4]])
    np.testing.assert_allclose(np.asarray(strength), 1, rtol=0, atol=1e-6)


def test_prediction_training_storage_retains_copy_on_borrow():
    points = _points()
    model = ml.HDBSCAN(min_samples=2, min_cluster_size=2, prediction_data=True, numeric_mode="identical").fit(points)
    points[:] = -100
    np.testing.assert_array_equal(np.asarray(model._raw_data), _points())
    predicted, _ = model.approximate_predict(_points()[[1, 4]])
    np.testing.assert_array_equal(np.asarray(predicted), np.asarray(model.labels_)[[1, 4]])
