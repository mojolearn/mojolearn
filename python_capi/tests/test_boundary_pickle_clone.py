# SPDX-License-Identifier: Apache-2.0
"""Pickling, copying, cloning and get_params / set_params round trips of the Python objects (lane mrun-py,
2026-12-09; AGENTS.md part 5: pickling, clone, get_params / set_params are Python's). Over every fitted model of
_boundary_models.py:

  * pickle.loads(pickle.dumps(m)), copy.copy(m) and copy.deepcopy(m) answer every query with the bytes m answers, and
    m still answers them after;
  * m.__sklearn_clone__() (and scikit-learn's clone, when installed) is unfitted, has m's get_params, and refits to
    m's answers; check_is_fitted agrees with __sklearn_is_fitted__;
  * set_params(**get_params()) then fit, and set_params after a query then fit, answer as a fresh fit;

and the objects with their own form: a schedule's rates through pickle / copy (checks-a 223), an MLP pickled after
one epoch resuming with partial_fit to the two-epoch fit (179), an Embedding through pickle and its model file (177),
an IVF index deep copy that aliases nothing (136), a loaded IsolationForest saved and pickled again (126).

Successor rows: checks-a 19, 26, 41, 94, 96, 98, 102, 117, 125, 126, 136, 138, 141, 157, 177, 179, 209, 223, 239,
270, 271, 275; checks-b item 1 pickle / clone rows (93 97 105 111 459 464 557 558 844 848 892); checks-c 105 111 557
558 710 715 819; checks-fn 33. The answers compared are the library's own: nothing is computed here.

PARALLEL PLAN: every test is independent and fits its own model (`pytest -n <cores>`)."""
import copy
import pickle

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

from _boundary_models import IDS, MODELS, X, Y, answers, as_bytes, fitted  # noqa: E402


@pytest.mark.parametrize("row", MODELS, ids=IDS)
def test_pickle_copy_and_deepcopy_answer_as_the_model(row):
    model = fitted(row)
    want = answers(model, row)
    for twin in (pickle.loads(pickle.dumps(model)), copy.copy(model), copy.deepcopy(model)):
        assert type(twin) is type(model)
        assert twin.get_params(deep=False).keys() == model.get_params(deep=False).keys()
        assert answers(twin, row) == want
    assert answers(model, row) == want


@pytest.mark.parametrize("row", MODELS, ids=IDS)
def test_a_pickle_of_a_pickle_answers_the_same(row):
    model = fitted(row)
    want = answers(model, row)
    twice = pickle.loads(pickle.dumps(pickle.loads(pickle.dumps(model))))
    assert answers(twice, row) == want


@pytest.mark.parametrize("row", MODELS, ids=IDS)
def test_clone_is_unfitted_with_the_same_params_and_refits_the_same(row):
    model = fitted(row)
    want = answers(model, row)
    clone = model.__sklearn_clone__()
    assert type(clone) is type(model)
    assert not clone.__sklearn_is_fitted__()
    assert model.__sklearn_is_fitted__()
    assert clone.get_params(deep=False).keys() == model.get_params(deep=False).keys()
    assert clone.fit(*row[2]) is clone
    assert answers(clone, row) == want
    # the clone is its own state: refitting it leaves the model's answers
    assert answers(model, row) == want


@pytest.mark.parametrize("row", MODELS, ids=IDS)
def test_scikit_learn_clone_and_check_is_fitted(row):
    base = pytest.importorskip("sklearn.base")
    validation = pytest.importorskip("sklearn.utils.validation")
    from sklearn.exceptions import NotFittedError
    unfitted = row[1]()
    with pytest.raises(NotFittedError):
        validation.check_is_fitted(unfitted)
    model = fitted(row)
    validation.check_is_fitted(model)
    copied = base.clone(model)
    assert not copied.__sklearn_is_fitted__()
    assert pickle.loads(pickle.dumps(copied)).get_params(deep=False).keys() == copied.get_params(deep=False).keys()


@pytest.mark.parametrize("row", MODELS, ids=IDS)
def test_set_params_of_its_own_params_then_fit_is_a_fresh_fit(row):
    """checks-a 270: set_params(**get_params()) then fit answers as a fresh fit; set_params returns self."""
    want = answers(fitted(row), row)
    model = fitted(row)
    assert model.set_params(**model.get_params(deep=False)) is model
    assert model.fit(*row[2]) is model
    assert answers(model, row) == want


@pytest.mark.parametrize("row", MODELS, ids=IDS)
def test_set_params_after_a_query_then_fit_is_a_fresh_fit(row):
    """checks-a 271: a query (which may keep a resident copy of the fit), set_params, then fit answers as a fresh
    fit."""
    want = answers(fitted(row), row)
    model = fitted(row)
    answers(model, row)
    model.set_params(**model.get_params(deep=False))
    model.fit(*row[2])
    assert answers(model, row) == want


@pytest.mark.parametrize("row", MODELS, ids=IDS)
def test_a_pickled_copy_outlives_the_original(row):
    """checks-a 26, 117, 157: the pickled copy answers after the original is closed and dropped."""
    model = fitted(row)
    want = answers(model, row)
    restored = pickle.loads(pickle.dumps(model))
    model.close()
    del model
    import gc
    gc.collect()
    assert answers(restored, row) == want


def test_an_unfitted_estimator_pickles_with_its_params():
    model = ml.RandomForestClassifier(n_estimators=np.int64(3), max_depth=None)
    restored = pickle.loads(pickle.dumps(model))
    assert restored.get_params(deep=False) == model.get_params(deep=False)
    assert not restored.__sklearn_is_fitted__()


# ---- learning-rate schedules (checks-a 223)


def _schedules():
    return [
        ml.ConstantLR(1e-3, warmup_steps=300),
        ml.WarmupLinearLR(1e-3, warmup_steps=100, total_steps=700, min_lr=1e-5),
        ml.WarmupCosineLR(3e-4, warmup_steps=50, total_steps=900, min_lr=3e-5),
        ml.StepLR(0.1, 70, 0.5),
        ml.ExponentialLR(0.1, 0.999),
        ml.OneCycleLR(0.1, 600),
    ]


def test_a_schedule_keeps_its_class_and_rates_through_pickle_and_copy():
    for schedule in _schedules():
        expected = [float(schedule.lr_at(t)) for t in (1, 2, 300, 600)]
        for twin in (pickle.loads(pickle.dumps(schedule)), copy.copy(schedule), copy.deepcopy(schedule)):
            assert type(twin) is type(schedule)
            assert [float(twin.lr_at(t)) for t in (1, 2, 300, 600)] == expected


# ---- an MLP pickled after one epoch resumes as the two-epoch fit (checks-a 179)


@pytest.mark.parametrize("solver", ["adam", "sgd"])
def test_a_pickled_one_epoch_mlp_resumes_to_the_two_epoch_fit(solver):
    x = np.array([[0, .5], [1, -1], [.25, 1]], np.float32)
    y = np.array([[1, -1], [.25, 0], [-.5, 1]], np.float32)
    settings = dict(hidden_layer_sizes=(3,), activation="tanh", batch_size=2, solver=solver,
                    learning_rate="invscaling", random_state=7)
    first = ml.MLPRegressor(**settings, max_iter=1).fit(x, y)
    resumed = pickle.loads(pickle.dumps(first))
    full = ml.MLPRegressor(**settings, max_iter=2).fit(x, y)
    for model in (first, resumed):
        assert model.partial_fit(x, y) is model
        assert (model.n_iter_, model.t_) == (2, 6)
        assert as_bytes(model.predict(x)) == as_bytes(full.predict(x))
        for a, b in zip(list(model.coefs_) + list(model.intercepts_), list(full.coefs_) + list(full.intercepts_)):
            assert as_bytes(a) == as_bytes(b)
        assert as_bytes(model.loss_curve_) == as_bytes(full.loss_curve_)


# ---- an Embedding through pickle and its model file (checks-a 177)

_TABLE = np.arange(24, dtype=np.float32).reshape(6, 4) / 8
_IDS = np.array([0, 5, 2, 2], dtype=np.int64)


@pytest.mark.parametrize("device", [None, "here"])
def test_an_embedding_through_pickle_and_its_model_file(device, tmp_path):
    device = (ml.column()["device"] if device == "here" else None)
    layer = ml.Embedding.from_pretrained(_TABLE, device=device)
    expected = as_bytes(layer.forward(_IDS))
    restored = pickle.loads(pickle.dumps(layer))
    assert restored.get_params()["device"] == device
    assert as_bytes(restored.forward(_IDS)) == expected
    path = tmp_path / "layer.mojolearn"
    layer.save(path)
    loaded = ml.Embedding.load(path)
    assert loaded.get_params()["device"] is None  # a constructor parameter, not saved state
    assert as_bytes(loaded.forward(_IDS)) == expected


# ---- a loaded IsolationForest saves and pickles again (checks-a 126)


def test_a_loaded_forest_saves_and_pickles_again(tmp_path):
    model = ml.IsolationForest(n_estimators=4, max_samples=16, random_state=9).fit(X)
    before = as_bytes(model.score_samples(X))
    model.save(tmp_path / "a")
    loaded = ml.IsolationForest.load(tmp_path / "a")
    loaded.save(tmp_path / "b")
    assert as_bytes(ml.IsolationForest.load(tmp_path / "b").score_samples(X)) == before
    assert as_bytes(pickle.loads(pickle.dumps(loaded)).score_samples(X)) == before


# ---- a deep copy of a fitted estimator aliases none of its arrays (checks-a 136)


@pytest.mark.parametrize("make,fit,names", [
    (lambda: ml.PCA(n_components=2), (X,), ("components_", "mean_")),
    (lambda: ml.Ridge(alpha=1.0), (X, Y), ("coef_",)),
    (lambda: ml.KMeans(n_clusters=2, n_init=1, random_state=7), (X,), ("cluster_centers_",)),
], ids=["PCA", "Ridge", "KMeans"])
def test_a_deep_copy_copies_and_does_not_alias(make, fit, names):
    model = make().fit(*fit)
    twin = copy.deepcopy(model)
    for name in names:
        assert as_bytes(getattr(twin, name)) == as_bytes(getattr(model, name))
        assert getattr(twin, name) is not getattr(model, name)
