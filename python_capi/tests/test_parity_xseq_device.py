# SPDX-License-Identifier: Apache-2.0
"""`device` on the multi-layer perceptrons and the recurrent estimators at the Python boundary, and the MLP's
returned shapes: what the old package's bindings/mojolearn/tests/test_xseq_device_boundary.py (last at e8b04101e1^)
checked there and no current file did (audit parity-tests E, chunk 8). The conformance replay (test_conformance.py)
already checks, for these estimators, that the column's own device word is admitted and the other column's word is
refused in words at construction.

Today one library is one column (ml.column()): the old package's two compiled sets in one process (device='cpu'
beside a GPU set, set_params moving a fitted estimator across them, check across both, Croston's interleaved routes)
are gone with it (audit report chunk8-REPORT.tsv). PARALLEL PLAN: every test is independent (`pytest -n <cores>`)."""
import pickle

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

COLUMN = ml.column()
HERE = COLUMN["device"]
UNKNOWN_WORDS = "device must be 'gpu', 'cpu' or None"


def table(rows=96, cols=6, seed=3):
    rng = np.random.default_rng(seed)
    x = rng.random((rows, cols), dtype=np.float32)
    return x, (x @ np.arange(1, cols + 1, dtype=np.float32)).astype(np.float32)


def table_labels(rows=96, cols=6, seed=3):
    x, y = table(rows, cols, seed)
    return x, (y > np.median(y)).astype(np.int64)


def table_three(rows=96, cols=6, seed=3):
    x, y = table(rows, cols, seed)
    return x, np.digitize(y, np.quantile(y, [1 / 3, 2 / 3])).astype(np.int64)


def series(rows=48, steps=5, cols=3, seed=5):
    x = np.random.default_rng(seed).random((rows, steps, cols), dtype=np.float32)
    return x, x.sum(axis=(1, 2)).astype(np.float32)


def series_labels(rows=48, steps=5, cols=3, seed=5):
    x, y = series(rows, steps, cols, seed)
    return x, (y > np.median(y)).astype(np.int64)


MLP = dict(hidden_layer_sizes=(8,), max_iter=6, random_state=7)
RNN = dict(hidden_size=6, max_epochs=3, batch_size=16, random_state=7)

# (id, class name, constructor keywords, data)
CASES = [
    ("mlp-regressor", "MLPRegressor", MLP, table),
    ("mlp-binary", "MLPClassifier", MLP, table_labels),
    ("mlp-three-classes", "MLPClassifier", MLP, table_three),
    ("lstm-regressor", "LSTMRegressor", RNN, series),
    ("gru-classifier", "GRUClassifier", RNN, series_labels),
]
case = pytest.mark.parametrize("spec", CASES, ids=[spec[0] for spec in CASES])


def build(spec, **extra):
    return getattr(ml, spec[1])(**dict(spec[2], **extra))


@case
def test_device_is_a_constructor_parameter_with_default_none(spec):
    assert build(spec).get_params()["device"] is None
    assert build(spec, device=HERE).get_params()["device"] == HERE


@case
@pytest.mark.parametrize("value", ["GPU", "cuda", "", 0, True, b"cpu"])
def test_unknown_device_is_refused_in_words_at_construction_and_at_set_params(spec, value):
    with pytest.raises(ValueError, match=UNKNOWN_WORDS):
        build(spec, device=value)
    model = build(spec)
    with pytest.raises(ValueError, match=UNKNOWN_WORDS):
        model.set_params(device=value)
    assert model.get_params()["device"] is None  # a refused set_params leaves the estimator whole


@case
def test_default_device_is_this_installations_device(spec):
    x, y = spec[3]()
    model = build(spec).fit(x, y)
    assert model.vendor_used() == ml.vendor()
    assert model.get_params()["device"] is None  # what was passed, not what it resolved to
    assert np.asarray(model.predict(x)).shape[0] == len(x)


@case
def test_this_columns_device_fits_predicts_and_scores(spec):
    x, y = spec[3]()
    model = build(spec, device=HERE).fit(x, y)
    assert model.vendor_used() == ml.vendor()
    assert np.asarray(model.predict(x)).shape[0] == len(x)
    assert isinstance(model.score(x, y), float)


def test_multi_output_regressor_predicts_and_scores():
    x, y = table()
    both = np.stack([y, -y], axis=1)
    model = ml.MLPRegressor(**MLP).fit(x, both)
    assert np.asarray(model.predict(x)).shape == both.shape
    assert isinstance(model.score(x, both), float)


@case
def test_pickle_and_clone_carry_the_device(spec):
    x, y = spec[3]()
    model = build(spec, device=HERE).fit(x, y)
    again = pickle.loads(pickle.dumps(model))
    assert again.get_params()["device"] == HERE
    assert np.asarray(again.predict(x)).tobytes() == np.asarray(model.predict(x)).tobytes()
    assert again.vendor_used() == model.vendor_used()
    fresh = type(model)(**model.get_params())
    assert fresh.get_params()["device"] == HERE


def _smlp_data():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, 5)).astype(np.float32)
    yr = (X[:, 0] * 2 - X[:, 1]).astype(np.float32)
    y3 = (X[:, 0] > 0).astype(int) + (X[:, 1] > 0.5)
    return X, yr, y3


def test_shapes_and_proba():
    X, yr, y3 = _smlp_data()
    c = ml.MLPClassifier(hidden_layer_sizes=(5,), max_iter=5, random_state=0).fit(X, y3)
    p = np.asarray(c.predict_proba(X))
    assert p.shape == (200, 3)
    assert np.all(np.abs(p.sum(axis=1) - 1.0) <= 1e-5)  # each row a distribution
    b = ml.MLPClassifier(hidden_layer_sizes=(5,), max_iter=5, random_state=0).fit(X, y3 > 0)
    assert np.asarray(b.predict_proba(X)).shape == (200, 2)
    r = ml.MLPRegressor(hidden_layer_sizes=(5,), max_iter=5, random_state=0).fit(X, yr)
    assert np.asarray(r.predict(X)).shape == (200,) and r.n_iter_ == 5
