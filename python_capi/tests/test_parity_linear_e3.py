# SPDX-License-Identifier: Apache-2.0
"""Parity audit E (chunk 3): Ridge / LinearRegression, LinearSVC.score and LinearSVR at the Python boundary, as the old
test_linear_entry_table_boundary.py, test_linear_serialization_reads.py, test_linear_svc_score_native_boundary.py and
test_linear_svr_native_fit_boundary.py checked them (bindings/mojolearn/tests/ at e8b04101e1^): predict's float32
words and score's float; assigned coef_ / intercept_ read by the next predict (the literal products of the old
inputs); a saved Ridge loading its exact state; LinearSVC.score over reassigned classes_ (duplicate, huge-free,
bool labels), an unknown truth counted as a miss, the truth-type and row-count refusals; LinearSVR's fitted metadata
types, pickling after the original is released, and the sample-count refusal leaving no fit. The solver optima are
native (src/checks/native_tests/linear_svr_native.mojo, linear_svc_native.mojo); the archive reader is
archive_linear.mojo. The old connection table, legacy capsule factories, metrics program context and transfer-route
seams, and the private `_w` edits, were mechanisms of the old package and are gone with them.
(test_parity_linear.py is another audit's file: the device rows of Ridge / LinearRegression.)

PARALLEL PLAN: independent tests (own estimators; the save test writes only under its own tmp_path):
`pytest -n <cores>`."""
import gc
import pickle

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

X5 = np.array([[0, 1], [1, 0], [1, 2], [2, -1], [3, 2]], dtype="f4")
Y5 = np.array([1, 2, 4, 3, 8], dtype="f4")


# ---- test_linear_entry_table_boundary.py


@pytest.mark.parametrize("cls", ["Ridge", "LinearRegression"])
def test_predict_is_float32_words_and_score_a_float(cls):
    model = getattr(ml, cls)().fit(X5, Y5)
    prediction = np.asarray(model.predict(X5))
    assert prediction.shape == (5,) and prediction.dtype == np.dtype("f4")
    assert isinstance(model.score(X5, Y5), float)


@pytest.mark.parametrize("cls", ["Ridge", "LinearRegression"])
def test_assigned_coefficients_reach_the_next_predict(cls):
    model = getattr(ml, cls)().fit(X5, Y5)
    model.coef_ = np.array([2, -3], dtype="f4")
    model.intercept_ = 0.5
    # 2 x0 - 3 x1 + 0.5 over the five rows
    np.testing.assert_allclose(np.asarray(model.predict(X5)), [-2.5, 2.5, -3.5, 7.5, 0.5], rtol=1e-6, atol=1e-6)


# ---- test_linear_serialization_reads.py


def test_ridge_load_restores_exact_state(tmp_path):
    model = ml.Ridge(alpha=0.25, fit_intercept=True).fit(X5[:, :2], Y5)
    path = tmp_path / "ridge"
    model.save(path)
    restored = ml.Ridge.load(path)
    assert restored.get_params()["alpha"] == 0.25 and restored.get_params()["fit_intercept"] is True
    assert restored.intercept_ == model.intercept_ and restored.n_features_in_ == model.n_features_in_
    assert np.array_equal(np.asarray(restored.coef_).view(np.uint32), np.asarray(model.coef_).view(np.uint32))


# ---- test_linear_svc_score_native_boundary.py


def _svc():
    return ml.LinearSVC(numeric_mode="identical").fit(np.array([[-1], [1]] * 4, dtype=np.float32), [-5, 9] * 4)


def _query():
    return np.array([[-1], [1]], dtype=np.float32)


@pytest.mark.parametrize("label", [7, "\U0001f642"])
def test_svc_score_duplicate_reassigned_classes_compare_label_values(label):
    model = _svc()
    model.classes_ = [label, label]
    assert model.score(_query(), [label, label]) == 1.0


def test_svc_score_keeps_unknown_truth_as_miss():
    assert _svc().score(_query(), [-5, 999]) == 0.5


def test_svc_score_bool_labels_keep_integer_equality():
    model = _svc()
    model.classes_ = [False, True]
    assert model.score(_query(), [0, 1]) == 1.0


@pytest.mark.parametrize("truth,name", [([0.5, 0.5], "y_true"), ([0, 0], "y_pred")])
def test_svc_score_truth_type_refusal_precedes_decoded_float_prediction(truth, name):
    model = _svc()
    model.classes_ = [-5, 9.0]
    with pytest.raises(TypeError, match=name + " must contain only strings or only integers"):
        model.score(_query(), truth)


def test_svc_score_row_count_refusal_precedes_label_refusal():
    model = _svc()
    model.classes_ = [-5, 9.0]
    with pytest.raises(ValueError, match="y must be 1-D with one entry per row of X"):
        model.score(_query(), [0.5])


# ---- test_linear_svr_native_fit_boundary.py


def _points():
    return np.array([[-1, 0], [1, 0]] * 4, dtype=np.float32)


def _svr(**options):
    return ml.LinearSVR(C=2, epsilon=0.1, penalty="l2", loss="squared_epsilon_insensitive", tol=1e-6, max_iter=200,
                        numeric_mode="identical", **options)


def test_linear_svr_metadata_types_and_pickle_after_release():
    model = _svr(fit_intercept=False).fit(_points(), [-1, 1] * 4)
    assert isinstance(model.objective_, float) and isinstance(model.retcode_, int)
    n_iter = np.asarray(model.n_iter_)
    assert n_iter.dtype == np.dtype("int64") and n_iter.shape == (1,)
    assert model.n_features_in_ == 2
    coefficients = np.asarray(model.coef_).copy()
    predictions = np.asarray(model.predict(_points())).copy()
    restored = pickle.loads(pickle.dumps(model))
    model.close()
    del model
    gc.collect()
    np.testing.assert_array_equal(np.asarray(restored.coef_), coefficients)
    np.testing.assert_array_equal(np.asarray(restored.predict(_points())), predictions)


def test_linear_svr_target_refusal_leaves_no_fit():
    model = _svr()
    with pytest.raises(ValueError, match=r"inconsistent numbers of samples: \[8, 1\]"):
        model.fit(_points(), [1])
    with pytest.raises(AttributeError):
        _ = model.coef_
