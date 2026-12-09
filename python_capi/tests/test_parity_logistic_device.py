# SPDX-License-Identifier: Apache-2.0
"""`device` on LogisticRegression at the Python boundary of the generated adapter, two classes and four, as the old
test_logistic_device_boundary.py checked it (bindings/mojolearn/tests/ at e8b04101e1^, inputs and expected words as
they were): a constructor parameter whose default is None (this library's device), returned by get_params as passed,
refused in words when unknown (at construction and by set_params, which leaves the estimator unchanged), answered
before a fit, carried by get_params / clone / pickle, a saved model loading on the default device and on the CPU
through host_model, the output shapes of every query, a bad numeric mode refused, check() leaving the estimator
untouched, and Python work per call that does not grow with the rows. The other column's device refusal is the
conformance replay (python_capi/tests/test_conformance.py test_digest_device_and_numeric_mode). One library is one
column: the old cases that ran device='cpu' beside the GPU in one process, compared their bits in-process or read a
pre-`device` pickle are not moved (see the audit report). The pattern is python_capi/tests/test_parity_linear.py's.

PARALLEL PLAN: every test fits its own small model; nothing is shared, so `pytest -n <cores>` splits them."""
import pickle
import sys

import pytest

import mojolearn_capi as ml

np = pytest.importorskip("numpy")

COLUMN = ml.column()
QUERIES = ("predict", "decision_function", "predict_proba", "predict_log_proba")
PROBLEMS = ("binary", "multiclass")


def data(problem="binary", rows=240, cols=6, seed=5):
    """Labels a threshold (two classes) or a band (four classes) of a fixed linear score: input construction."""
    rng = np.random.default_rng(seed)
    x = rng.random((rows, cols), dtype=np.float32)
    score = x @ np.linspace(-1.0, 1.5, cols, dtype=np.float32) + rng.normal(0.0, 0.2, rows).astype(np.float32)
    if problem == "binary":
        y = (score > np.median(score)).astype(np.int64)
    else:
        y = np.digitize(score, np.quantile(score, [0.25, 0.5, 0.75])).astype(np.int64)
    return x, y


def test_device_is_a_constructor_parameter_with_default_none():
    cls = ml.LogisticRegression
    assert cls().get_params()["device"] is None
    assert cls(device=None).get_params()["device"] is None
    assert cls(device=COLUMN["device"]).get_params()["device"] == COLUMN["device"]
    names = list(cls().get_params())
    assert "device" in names and names == sorted(names)
    assert {"penalty", "tol", "C", "fit_intercept", "class_weight", "max_iter", "l1_ratio", "solver",
            "numeric_mode"} <= set(names)


@pytest.mark.parametrize("bad", ["tpu", "GPU", " cpu", "", "None", 0, False, b"cpu"])
def test_unknown_device_is_refused_in_words_at_construction(bad):
    with pytest.raises(ValueError, match="device must be 'gpu', 'cpu' or None, got"):
        ml.LogisticRegression(device=bad)


@pytest.mark.parametrize("problem", PROBLEMS)
def test_default_device_is_this_librarys_device(problem):
    x, y = data(problem)
    model = ml.LogisticRegression().fit(x, y)
    assert model.vendor_used() == COLUMN["vendor"]
    assert model.get_params()["device"] is None
    assert np.asarray(model.predict(x)).shape == (len(x),)


def test_the_route_answers_before_fit():
    model = ml.LogisticRegression(device=COLUMN["device"])
    assert model.vendor_used() == COLUMN["vendor"]
    assert model.numeric_mode_used() in ("identical", "fast")
    assert ml.LogisticRegression().vendor_used() == COLUMN["vendor"]


def test_set_params_to_the_other_device_is_refused_and_leaves_the_device():
    x, y = data()
    other = "gpu" if COLUMN["device"] == "cpu" else "cpu"
    model = ml.LogisticRegression().fit(x, y)
    with pytest.raises(ValueError, match="device='%s'" % other):
        model.set_params(device=other)
    assert model.get_params()["device"] is None


def test_set_params_refuses_an_unknown_device_and_leaves_the_estimator_unchanged():
    x, y = data()
    model = ml.LogisticRegression().fit(x, y)
    before = np.asarray(model.predict_proba(x)).copy()
    with pytest.raises(ValueError, match="device must be 'gpu', 'cpu' or None, got 'tpu'"):
        model.set_params(device="tpu")
    assert model.get_params()["device"] is None
    assert np.asarray(model.predict_proba(x)).tobytes() == before.tobytes()


@pytest.mark.parametrize("problem", PROBLEMS)
def test_explicit_column_device_answers_every_query(problem):
    x, y = data(problem)
    classes = 2 if problem == "binary" else 4
    model = ml.LogisticRegression(device=COLUMN["device"]).fit(x, y)
    assert model.vendor_used() == COLUMN["vendor"]
    got = {name: np.asarray(getattr(model, name)(x)) for name in QUERIES}
    assert got["predict"].shape == (len(x),)
    assert got["decision_function"].shape == ((len(x),) if classes == 2 else (len(x), classes))
    assert got["predict_proba"].shape == got["predict_log_proba"].shape == (len(x), classes)
    assert set(np.unique(got["predict"]).tolist()) <= set(np.asarray(model.classes_).tolist())
    assert isinstance(model.score(x, y), float)


@pytest.mark.parametrize("problem", PROBLEMS)
def test_set_params_device_round_trip_refits_on_this_device(problem):
    x, y = data(problem)
    model = ml.LogisticRegression().fit(x, y)
    assert model.set_params(device=COLUMN["device"]) is model
    assert model.get_params()["device"] == COLUMN["device"]
    assert model.fit(x, y).vendor_used() == COLUMN["vendor"]
    model.set_params(device=None).fit(x, y)
    assert model.get_params()["device"] is None and model.vendor_used() == COLUMN["vendor"]


@pytest.mark.parametrize("explicit", [False, True])
def test_clone_and_pickle_carry_the_device(explicit):
    device = COLUMN["device"] if explicit else None
    x, y = data("multiclass")
    model = ml.LogisticRegression(device=device, class_weight="balanced").fit(x, y)
    expected = np.asarray(model.predict_proba(x)).copy()
    used = model.vendor_used()
    rebuilt = ml.LogisticRegression(**model.get_params())
    assert rebuilt.get_params() == model.get_params() and rebuilt.get_params()["device"] == device
    assert rebuilt.fit(x, y).vendor_used() == used
    try:
        from sklearn.base import clone
    except ImportError:
        clone = None
    if clone is not None:
        cloned = clone(model)
        assert cloned.get_params()["device"] == device
        assert cloned.fit(x, y).vendor_used() == used
    restored = pickle.loads(pickle.dumps(model))
    assert restored.get_params()["device"] == device
    assert np.asarray(restored.predict_proba(x)).tobytes() == expected.tobytes()
    assert restored.vendor_used() == used


def test_a_bad_numeric_mode_is_refused():
    x, y = data()
    model = ml.LogisticRegression(device=COLUMN["device"]).fit(x, y)
    with pytest.raises(ValueError):
        model.set_params(numeric_mode="no such mode")
        model.predict(x)


@pytest.mark.parametrize("problem", PROBLEMS)
def test_a_saved_model_loads_on_the_default_device(problem, tmp_path):
    x, y = data(problem)
    model = ml.LogisticRegression(device=COLUMN["device"]).fit(x, y)
    path = str(tmp_path / "model")
    model.save(path)
    loaded = ml.LogisticRegression.load(path)
    assert loaded.get_params()["device"] is None and loaded.vendor_used() == COLUMN["vendor"]
    np.testing.assert_array_equal(np.asarray(loaded.predict(x)), np.asarray(model.predict(x)))
    host = ml.host_model(path)
    assert host.vendor_used() == "cpu"
    np.testing.assert_array_equal(np.asarray(host.predict(x)), np.asarray(model.predict(x)))


@pytest.mark.parametrize("method", [None, "predict_proba", "decision_function", "predict_log_proba"])
def test_check_leaves_the_estimator_untouched(method):
    x, y = data("multiclass")
    model = ml.LogisticRegression().fit(x, y)
    result = model.check(x) if method is None else model.check(x, method=method)
    assert isinstance(result, dict)
    assert model.get_params()["device"] is None and model.vendor_used() == COLUMN["vendor"]


def _python_events(call):
    counts = {"call": 0, "c_call": 0}

    def profile(frame, event, arg):
        if event in counts:
            counts[event] += 1

    sys.setprofile(profile)
    try:
        call()
    finally:
        sys.setprofile(None)
    return counts


@pytest.mark.parametrize("problem", PROBLEMS)
@pytest.mark.parametrize("explicit", [False, True])
def test_python_operations_per_call_do_not_grow_with_rows(problem, explicit):
    device = COLUMN["device"] if explicit else None
    counts = {}
    for name, rows in (("small", 64), ("large", 8192)):
        x, y = data(problem, rows=rows)
        model = ml.LogisticRegression(device=device, max_iter=20)
        model.fit(x, y)
        counts[name] = (_python_events(lambda: model.fit(x, y)), _python_events(lambda: model.predict(x)),
                        _python_events(lambda: model.predict_proba(x)), _python_events(lambda: model.score(x, y)))
    assert counts["small"] == counts["large"]
