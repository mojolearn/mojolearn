# SPDX-License-Identifier: Apache-2.0
"""MeanShift and AffinityPropagation at the Python boundary: what the old package's
bindings/mojolearn/tests/test_centroid_fit_native_boundary.py (last at e8b04101e1^) checked there and no current file
did (audit parity-tests E, chunk 2). The fits' arithmetic is native (src/checks/native_tests/centroid_fit_native.mojo);
here the refusal order and words, no fitted attribute after a refusal, the predict refusal of a precomputed fit, the
public arrays surviving the model and a pickle round trip, and the two exported diagnostic arrays.

The old test's identity of the Python-side owner field (`vars(model)["cluster_centers_"] is owner`) was a mechanism
of the old package (gone with it). Expected values are literals or the fit's own outputs. PARALLEL PLAN: every test is
independent (`pytest -n <cores>`)."""
import gc
import pickle

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

X = np.array([[0.0], [2.0], [6.0]], dtype=np.float32)


def _affinity(**kw):
    return ml.AffinityPropagation(preference=-1.0, damping=0.5, max_iter=1, convergence_iter=1, random_state=13,
                                  numeric_mode="identical", **kw)


def test_meanshift_seed_shape_refusal_precedes_bad_bandwidth():
    model = ml.MeanShift(seeds=np.ones((1, 2), dtype=np.float32), bandwidth="bad-bandwidth",
                         numeric_mode="identical")
    with pytest.raises(ValueError, match="seeds have 2 features, X has 1"):
        model.fit(np.array([[0.0], [10.0]], dtype=np.float32))
    assert not hasattr(model, "cluster_centers_")
    assert not hasattr(model, "labels_")


def test_affinity_precomputed_shape_refusal_precedes_preference_length():
    model = ml.AffinityPropagation(affinity="precomputed", preference=[1.0], numeric_mode="identical")
    with pytest.raises(ValueError, match="matrix of similarities must be a square array"):
        model.fit(np.ones((3, 2), dtype=np.float32))
    assert not hasattr(model, "cluster_centers_indices_")
    assert not hasattr(model, "affinity_matrix_")


def test_affinity_precomputed_refit_returns_the_model_and_refuses_predict():
    model = _affinity().fit(X)
    model.set_params(affinity="precomputed")
    similarities = np.array([[0.0, -4.0, -36.0], [-4.0, 0.0, -16.0], [-36.0, -16.0, 0.0]], dtype=np.float32)
    assert model.fit(similarities) is model
    with pytest.raises(ValueError, match="Predict method is not supported"):
        model.predict(similarities)


@pytest.mark.parametrize("name", ["MeanShift", "AffinityPropagation"])
def test_centroid_public_arrays_survive_the_model_and_a_pickle(name):
    x = X.copy()
    model = ml.MeanShift(bandwidth=0.5, numeric_mode="identical").fit(x) if name == "MeanShift" else _affinity().fit(x)
    centers = np.asarray(model.cluster_centers_)
    labels = np.asarray(model.labels_)
    expected_centers = centers.copy()
    expected_labels = labels.copy()
    restored = pickle.loads(pickle.dumps(model))
    del model, x
    gc.collect()
    np.testing.assert_array_equal(centers, expected_centers)
    np.testing.assert_array_equal(labels, expected_labels)
    np.testing.assert_array_equal(np.asarray(restored.cluster_centers_), expected_centers)
    np.testing.assert_array_equal(np.asarray(restored.labels_), expected_labels)


def test_affinity_diagnostic_and_similarity_exports_are_separate_storage():
    model = _affinity().fit(X)
    affinity = np.asarray(model.affinity_matrix_)
    diagnostic = np.asarray(model.message_diag_)
    assert affinity.shape == (3, 3) and affinity.dtype == np.dtype("float32")
    assert diagnostic.shape == (6,) and diagnostic.dtype == np.dtype("float32")
    before = diagnostic.copy()
    assert not np.shares_memory(affinity, diagnostic)
    del model
    gc.collect()
    np.testing.assert_array_equal(diagnostic, before)
