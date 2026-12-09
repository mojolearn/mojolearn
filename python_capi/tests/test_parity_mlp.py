# SPDX-License-Identifier: Apache-2.0
"""MLPClassifier / MLPRegressor partial_fit at the Python boundary (audit parity-tests E, chunk 1, 2026-12-09; from
e8b04101e1^ bindings/mojolearn/tests/test_mlp_partial_fit_boundary.py): declared classes, the resume of a full fit,
refused calls that leave the fit unchanged, the class vocabulary, the DataFrame column contract and overlapping
calls. The checkpoint counters' refusal is native (checks/native_tests/parity_mlp.mojo, xseq_neural_run.mojo); the
old tests that edited the Python-held checkpoint tuple (`_optimizer_state_`) have no Python object to edit now.

"Unchanged" is the training digest (identical mode); on a `fast` column those tests compare the fitted arrays
instead. Expected values are invariants (equal arrays, counters, refusals), never computed with NumPy.

PARALLEL PLAN: every test is independent (its own estimators); pytest -n <cores> spreads them.
"""
import pickle

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

COLUMN = ml.column()
HERE = COLUMN["device"]
IDENTICAL = COLUMN["numeric_mode"] == "identical"


def state(model):
    """What a refused call must leave unchanged: the training digest, else the fitted arrays' bytes."""
    if IDENTICAL:
        return model.training_digest_
    return tuple(np.asarray(a).tobytes() for a in list(model.coefs_) + list(model.intercepts_))


def test_classifier_can_start_without_observing_all_declared_classes():
    x = np.array([[0, 1], [1, -1]], np.float32)
    estimator = ml.MLPClassifier(hidden_layer_sizes=(2,), batch_size=1, random_state=13, device=HERE)
    assert estimator.partial_fit(x, ["cat", "cat"], classes=["owl", "cat", "dog"]) is estimator
    assert list(estimator.classes_) == ["cat", "dog", "owl"]
    assert np.asarray(estimator.predict_proba(x)).shape == (2, 3)
    assert estimator.partial_fit(x[:1], ["owl"], classes=["dog", "owl", "cat"]) is estimator
    assert (estimator.n_iter_, estimator.t_) == (2, 3)
    before = state(estimator)
    for labels, classes in [(["new"], None), (["owl"], ["cat", "owl"])]:
        with pytest.raises(ValueError):
            estimator.partial_fit(x[:1], labels, classes=classes)
        assert state(estimator) == before


def test_first_incremental_call_requires_declared_classes():
    x = np.ones((2, 2), np.float32)
    with pytest.raises(ValueError, match="classes"):
        ml.MLPClassifier(device=HERE).partial_fit(x, [0, 1])


@pytest.mark.parametrize("solver", ["adam", "sgd"])
def test_full_fit_checkpoint_resumes_one_epoch_without_restarting(solver):
    x = np.array([[0, .5], [1, -1], [.25, 1]], np.float32)
    y = np.array([[1, -1], [.25, 0], [-.5, 1]], np.float32)
    settings = dict(hidden_layer_sizes=(3,), activation="tanh", batch_size=2, solver=solver,
                    learning_rate="invscaling", random_state=7, device=HERE)
    first = ml.MLPRegressor(**settings, max_iter=1).fit(x, y)
    resumed = pickle.loads(pickle.dumps(first))
    if IDENTICAL:
        assert (first.digest_, first.training_digest_) == (resumed.digest_, resumed.training_digest_)
    full = ml.MLPRegressor(**settings, max_iter=2).fit(x, y)
    for model in (first, resumed):
        assert model.partial_fit(x, y) is model
        assert (model.n_iter_, model.t_) == (2, 6)
        np.testing.assert_array_equal(np.asarray(model.predict(x)), np.asarray(full.predict(x)))
        for a, b in zip(list(model.coefs_) + list(model.intercepts_), list(full.coefs_) + list(full.intercepts_)):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
        np.testing.assert_array_equal(np.asarray(model.loss_curve_), np.asarray(full.loss_curve_))
    assert state(first) == state(resumed)


def test_invalid_regression_output_and_feature_widths_preserve_fit():
    x = np.array([[1., 0.], [-1., 1.]], np.float32)
    model = ml.MLPRegressor(hidden_layer_sizes=(2,), device=HERE, random_state=1)
    model.partial_fit(x, np.array([1., 2.], np.float32))
    before = state(model)
    for source, target in [(x, x), (x[:, :1], x[:, 0])]:
        with pytest.raises(ValueError):
            model.partial_fit(source, target)
        assert state(model) == before


def test_a_refit_then_partial_fit_continues_its_counters():
    x = np.array([[0, 1], [1, 0]], np.float32)
    y = np.array([0, 1], np.float32)
    model = ml.MLPRegressor(hidden_layer_sizes=(2,), max_iter=1, random_state=1, device=HERE).fit(x, y)
    model.fit(x, y).partial_fit(x[:1], y[:1])
    assert (model.n_iter_, model.t_) == (2, 3)


def test_class_vocabulary_keeps_large_integers_distinct_from_rounded_float_labels():
    x = np.ones((2, 2), np.float32)
    classes = np.array([2**53 + 3, 2**53 + 12], np.int64)
    model = ml.MLPClassifier(hidden_layer_sizes=(2,), device=HERE, random_state=1)
    model.partial_fit(x, classes, classes=classes)
    before = state(model)
    with pytest.raises(ValueError, match="not one of the fitted classes"):
        model.partial_fit(x[:1], np.array([2**53 + 4], np.float64))
    with pytest.raises(ValueError, match="classes must match"):
        model.partial_fit(x, classes, classes=classes.astype(np.float64))
    assert state(model) == before


@pytest.mark.parametrize("classes", [[[0], [1]], [0., 1., 1.5]])
def test_class_declaration_uses_the_classifier_target_contract(classes):
    model = ml.MLPClassifier(hidden_layer_sizes=(2,), device=HERE, random_state=1)
    x = np.ones((2, 2), np.float32)
    with pytest.raises(ValueError):
        model.partial_fit(x, [0, 1], classes=np.asarray(classes))
    assert not hasattr(model, "coefs_")  # NotFittedError is an AttributeError: the refused call fitted nothing


def test_partial_fit_preserves_the_original_dataframe_column_contract():
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(np.eye(2, dtype=np.float32), columns=["left", "right"])
    model = ml.MLPRegressor(hidden_layer_sizes=(2,), random_state=2, device=HERE)
    model.partial_fit(frame, [0., 1.])
    with pytest.warns(UserWarning, match="feature names"):
        model.partial_fit(frame.to_numpy(), [0., 1.])
    assert list(model.feature_names_in_) == ["left", "right"]
    with pytest.raises(ValueError, match="feature names"):
        model.partial_fit(frame[["right", "left"]], [0., 1.])


def test_overlapping_partial_fit_preserves_every_accepted_epoch():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    x = np.arange(32, dtype=np.float32).reshape(16, 2) / 16
    y = x[:, 0].copy()
    options = dict(hidden_layer_sizes=(3,), batch_size=2, random_state=7, device=HERE)
    model = ml.MLPRegressor(**options).partial_fit(x, y)
    start = Barrier(2)

    def update():
        start.wait()
        try:
            model.partial_fit(x, y)
        except RuntimeError as error:
            assert "already training" in str(error)
            return 0
        return 1

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(update) for _ in range(2)]
        accepted = sum(f.result() for f in futures)
    assert accepted >= 1
    serial = ml.MLPRegressor(**options)
    for _ in range(accepted + 1):
        serial.partial_fit(x, y)
    assert state(model) == state(serial)
    assert (model.n_iter_, model.t_) == (serial.n_iter_, serial.t_)
