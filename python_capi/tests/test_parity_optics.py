# SPDX-License-Identifier: Apache-2.0
"""OPTICS at the Python boundary: what the old package's bindings/mojolearn/tests/test_optics_native_boundary.py (last
at e8b04101e1^) checked there and no current file did (audit parity-tests E, chunk 5): `min_samples` admitted as an
int, an integral float and a NumPy float32 / float64 fraction with the same labels; the `min_samples` refusal ahead of
the later float conversions, publishing nothing; a refit after `cluster_method='dbscan'` is set; returned arrays that
outlive the model, and pickling. The graph and extraction numerics are src/checks/native_tests/optics_native.mojo.

Expected values are the old test's literals (two groups of three points one apart). PARALLEL PLAN: every test is
independent (`pytest -n <cores>`)."""
import gc
import pickle

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

_LABELS = [0, 0, 0, 1, 1, 1]


def _points():
    return np.array([[0], [1], [2], [10], [11], [12]], dtype=np.float32)


@pytest.mark.parametrize("size", [2, 2.0, np.float32(0.4), np.float64(0.4)])
def test_min_samples_as_a_count_or_a_fraction(size):
    model = ml.OPTICS(min_samples=size, cluster_method="dbscan", max_eps=2, eps=1.1).fit(_points())
    assert np.asarray(model.labels_).tolist() == _LABELS
    assert np.asarray(model.core_distances_).tolist() == [1.0] * 6


def test_min_samples_refusal_precedes_the_later_float_conversion():
    model = ml.OPTICS(min_samples=7, max_eps="bad", xi="bad")
    with pytest.raises(ValueError, match="min_samples must be no greater"):
        model.fit(_points())
    assert not hasattr(model, "ordering_")
    assert not hasattr(model, "labels_")


def test_dbscan_refit_after_set_params():
    model = ml.OPTICS(min_samples=2, min_cluster_size=2, max_eps=2).fit(_points())
    model.set_params(cluster_method="dbscan", eps=1.1)
    model.fit(_points())
    assert np.asarray(model.labels_).tolist() == _LABELS


def test_returned_arrays_outlive_the_model_and_pickle_keeps_the_fit():
    model = ml.OPTICS(min_samples=2, cluster_method="dbscan", max_eps=2, eps=1.1).fit(_points())
    labels = np.asarray(model.labels_)
    core = np.asarray(model.core_distances_)
    restored = pickle.loads(pickle.dumps(model))
    del model
    gc.collect()
    assert labels.tolist() == _LABELS
    assert core.tolist() == [1.0] * 6
    assert np.asarray(restored.labels_).tolist() == _LABELS
