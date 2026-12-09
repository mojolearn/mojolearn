# SPDX-License-Identifier: Apache-2.0
"""`device` on Ridge and LinearRegression at the Python boundary of the generated adapter: a constructor parameter
whose default is None (this library's device), returned by get_params as passed, refused in words when unknown (at
construction and by set_params, which leaves the estimator unchanged), carried by get_params / clone / pickle, and a
saved model loading on the default device; the numeric mode read back; Python work per call that does not grow
with the rows.

Moved from the old package's test (audit parity-tests E, 2026-12-09):
bindings/mojolearn/tests/test_linear_device_boundary.py at e8b04101e1^, inputs and expected words as they were.
The refusal of the other column's device (device='gpu' on the CPU column, device='cpu' on a GPU column) is the
conformance replay (python_capi/tests/test_conformance.py test_digest_device_and_numeric_mode). One library is one
column in this package: the old tests that ran device='cpu' beside the GPU in one process are not moved here (see
the audit report).

PARALLEL PLAN: every test fits its own small model; nothing is shared, so `pytest -n <cores>` splits them.
"""
import pickle
import sys

import pytest

import mojolearn_capi as ml

np = pytest.importorskip("numpy")

CLASSES = [ml.Ridge, ml.LinearRegression]
COLUMN = ml.column()


def data(rows=200, cols=6, seed=3):
    rng = np.random.default_rng(seed)
    x = rng.random((rows, cols), dtype=np.float32)
    y = (x @ np.arange(1, cols + 1, dtype=np.float32) + np.float32(0.5)).astype(np.float32)  # the input targets
    return x, y


@pytest.mark.parametrize("cls", CLASSES)
def test_device_is_a_constructor_parameter_with_default_none(cls):
    assert cls().get_params()["device"] is None
    assert cls(device=None).get_params()["device"] is None
    assert cls(device=COLUMN["device"]).get_params()["device"] == COLUMN["device"]
    assert "device" in cls._get_param_names()
    assert sorted(cls._get_param_names()) == list(cls._get_param_names())


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("bad", ["tpu", "GPU", " cpu", "", "None", 0, False, b"cpu"])
def test_unknown_device_is_refused_in_words_at_construction(cls, bad):
    with pytest.raises(ValueError, match="device must be 'gpu', 'cpu' or None, got"):
        cls(device=bad)


@pytest.mark.parametrize("cls", CLASSES)
def test_default_device_is_this_librarys_device(cls):
    x, y = data()
    model = cls().fit(x, y)
    assert model.vendor_used() == COLUMN["vendor"]
    assert model.get_params()["device"] is None
    assert np.asarray(model.predict(x)).shape == (len(x),)


@pytest.mark.parametrize("cls", CLASSES)
def test_set_params_to_the_other_device_is_refused_and_leaves_the_device(cls):
    x, y = data()
    other = "gpu" if COLUMN["device"] == "cpu" else "cpu"
    model = cls().fit(x, y)
    with pytest.raises(ValueError, match="device='%s'" % other):
        model.set_params(device=other)
    assert model.get_params()["device"] is None
    carried = cls()
    with pytest.raises(ValueError, match="device='%s'" % other):
        carried.device = other
        carried.fit(x, y)


@pytest.mark.parametrize("cls", CLASSES)
def test_set_params_refuses_an_unknown_device_and_leaves_the_estimator_unchanged(cls):
    x, y = data()
    model = cls().fit(x, y)
    before = np.asarray(model.predict(x)).copy()
    with pytest.raises(ValueError, match="device must be 'gpu', 'cpu' or None, got 'tpu'"):
        model.set_params(device="tpu")
    assert model.get_params()["device"] is None
    assert np.asarray(model.predict(x)).tobytes() == before.tobytes()


@pytest.mark.parametrize("cls", CLASSES)
def test_explicit_column_device_runs_there(cls):
    x, y = data()
    model = cls(device=COLUMN["device"]).fit(x, y)
    assert model.vendor_used() == COLUMN["vendor"]
    assert np.asarray(model.predict(x)).shape == (len(x),)
    assert isinstance(model.score(x, y), float)


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("explicit", [False, True])
def test_clone_and_pickle_carry_the_device(cls, explicit):
    device = COLUMN["device"] if explicit else None
    x, y = data()
    model = cls(device=device).fit(x, y)
    expected = np.asarray(model.predict(x)).copy()
    used = model.vendor_used()
    rebuilt = cls(**model.get_params())
    assert rebuilt.get_params() == model.get_params()
    assert rebuilt.get_params()["device"] == device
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
    assert np.asarray(restored.predict(x)).tobytes() == expected.tobytes()
    assert restored.vendor_used() == used


@pytest.mark.parametrize("cls", CLASSES)
def test_a_changed_numeric_mode_is_read_back(cls):
    if COLUMN["numeric_mode"] != "identical":
        pytest.skip("this column is the fast set")
    x, y = data()
    model = cls().fit(x, y)
    model.numeric_mode = "identical"
    assert model.numeric_mode_used() == "identical"
    assert model.vendor_used() == COLUMN["vendor"]
    np.asarray(model.predict(x))


@pytest.mark.parametrize("cls", CLASSES)
def test_a_saved_model_loads_on_the_default_device(cls, tmp_path):
    x, y = data()
    model = cls(device=COLUMN["device"]).fit(x, y)
    path = str(tmp_path / "model.npz")
    model.save(path)
    loaded = cls.load(path)
    assert loaded.get_params()["device"] is None
    assert loaded.vendor_used() == COLUMN["vendor"]
    assert np.asarray(loaded.predict(x)).shape == (len(x),)
    assert ml.host_model(path).vendor_used() == "cpu"


@pytest.mark.parametrize("cls", CLASSES)
def test_check_leaves_the_estimator_untouched(cls):
    x, y = data()
    model = cls().fit(x, y)
    result = model.check(x)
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


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("explicit", [False, True])
def test_python_operations_per_call_do_not_grow_with_rows(cls, explicit):
    device = COLUMN["device"] if explicit else None
    counts = {}
    for name, rows in (("small", 64), ("large", 8192)):
        x, y = data(rows=rows)
        model = cls(device=device)
        model.fit(x, y)
        counts[name] = (_python_events(lambda: model.fit(x, y)),
                        _python_events(lambda: model.predict(x)),
                        _python_events(lambda: model.score(x, y)))
    assert counts["small"] == counts["large"]
