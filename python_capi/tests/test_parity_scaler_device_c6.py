# SPDX-License-Identifier: Apache-2.0
"""`device` on StandardScaler, MinMaxScaler, MaxAbsScaler and RobustScaler at the Python boundary of the generated
adapter (audit parity-tests E, chunk 6, 2026-12-09): a constructor parameter whose default is None (this library's
device), returned by get_params as passed, refused in words when unknown (at construction and by set_params, which
leaves the estimator unchanged), carried by get_params / clone / pickle, set_params moving it between None and this
column's device, a saved scaler loading on the default device, check leaving the scaler untouched, and Python work
per call that does not grow with the rows.

Moved from the old package's bindings/mojolearn/tests/test_scaler_device_boundary.py (last held at e8b04101e1^), inputs
and expected words as they were, in the form python_capi/tests/test_parity_linear.py gives the same rule for Ridge and
LinearRegression. The refusal of the other column's device (device='gpu' on the CPU column, device='cpu' on a GPU
column) is the conformance replay (python_capi/tests/test_conformance.py test_digest_device_and_numeric_mode, the four
scalers' rows of src/capi/tests/conformance.json). One library is one column in this package: the old tests that ran
device='cpu' beside the GPU in one process are not moved (see the audit report).

PARALLEL PLAN: every test fits its own small scaler; nothing is shared, so `pytest -n <cores>` splits them.
"""
import pickle
import sys

import pytest

import mojolearn_capi as ml

np = pytest.importorskip("numpy")

CLASSES = [ml.StandardScaler, ml.MinMaxScaler, ml.MaxAbsScaler, ml.RobustScaler]
SAVED = [ml.StandardScaler, ml.MinMaxScaler]
COLUMN = ml.column()


def data(rows=200, cols=6, seed=3):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((rows, cols)) * np.arange(1, cols + 1)).astype(np.float32)


@pytest.mark.parametrize("cls", CLASSES)
def test_device_is_a_constructor_parameter_with_default_none(cls):
    assert cls().get_params()["device"] is None
    assert cls(device=None).get_params()["device"] is None
    assert cls(device=COLUMN["device"]).get_params()["device"] == COLUMN["device"]
    assert cls(device=COLUMN["device"]).get_params(deep=False)["device"] == COLUMN["device"]


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("bad", ["tpu", "GPU", " cpu", "", "None", 0, False, b"cpu"])
def test_unknown_device_is_refused_in_words_at_construction(cls, bad):
    with pytest.raises(ValueError, match="device must be 'gpu', 'cpu' or None, got"):
        cls(device=bad)


@pytest.mark.parametrize("cls", CLASSES)
def test_default_device_is_this_librarys_device(cls):
    x = data()
    model = cls().fit(x)
    assert model.vendor_used() == COLUMN["vendor"]
    assert model.get_params()["device"] is None
    assert np.asarray(model.transform(x)).shape == x.shape


@pytest.mark.parametrize("cls", CLASSES)
def test_set_params_to_the_other_device_is_refused_and_leaves_the_device(cls):
    x = data()
    other = "gpu" if COLUMN["device"] == "cpu" else "cpu"
    model = cls().fit(x)
    with pytest.raises(ValueError, match="device='%s'" % other):
        model.set_params(device=other)
    assert model.get_params()["device"] is None
    carried = cls()
    with pytest.raises(ValueError, match="device='%s'" % other):
        carried.device = other
        carried.fit(x)


@pytest.mark.parametrize("cls", CLASSES)
def test_set_params_refuses_an_unknown_device_and_leaves_the_estimator_unchanged(cls):
    x = data()
    model = cls().fit(x)
    before = np.asarray(model.transform(x)).copy()
    with pytest.raises(ValueError, match="device must be 'gpu', 'cpu' or None, got 'tpu'"):
        model.set_params(device="tpu")
    assert model.get_params()["device"] is None
    assert np.asarray(model.transform(x)).tobytes() == before.tobytes()


@pytest.mark.parametrize("cls", CLASSES)
def test_explicit_column_device_runs_there(cls):
    x = data()
    model = cls(device=COLUMN["device"]).fit(x)
    assert model.vendor_used() == COLUMN["vendor"]
    assert np.asarray(model.transform(x)).shape == x.shape
    assert np.asarray(cls(device=COLUMN["device"]).fit_transform(x)).shape == x.shape


@pytest.mark.parametrize("cls", CLASSES)
def test_set_params_moves_the_device_and_back(cls):
    x = data()
    model = cls().fit(x)
    assert model.set_params(device=COLUMN["device"]) is model
    assert model.get_params()["device"] == COLUMN["device"]
    model.fit(x)
    assert model.vendor_used() == COLUMN["vendor"]
    model.set_params(device=None).fit(x)
    assert model.get_params()["device"] is None
    assert model.vendor_used() == COLUMN["vendor"]


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("explicit", [False, True])
def test_clone_and_pickle_carry_the_device(cls, explicit):
    device = COLUMN["device"] if explicit else None
    x = data()
    model = cls(device=device).fit(x)
    expected = np.asarray(model.transform(x)).copy()
    used = model.vendor_used()
    rebuilt = cls(**model.get_params())
    assert rebuilt.get_params() == model.get_params()
    assert rebuilt.get_params()["device"] == device
    assert rebuilt.fit(x).vendor_used() == used
    try:
        from sklearn.base import clone
    except ImportError:
        clone = None
    if clone is not None:
        cloned = clone(model)
        assert cloned.get_params()["device"] == device
        assert cloned.fit(x).vendor_used() == used
    restored = pickle.loads(pickle.dumps(model))
    assert restored.get_params()["device"] == device
    assert np.asarray(restored.transform(x)).tobytes() == expected.tobytes()
    assert restored.vendor_used() == used


@pytest.mark.parametrize("cls", SAVED)
def test_a_saved_scaler_loads_on_the_default_device(cls, tmp_path):
    x = data()
    model = cls(device=COLUMN["device"]).fit(x)
    path = str(tmp_path / "scaler.npz")
    model.save(path)
    loaded = cls.load(path)
    assert loaded.get_params()["device"] is None
    assert loaded.vendor_used() == COLUMN["vendor"]
    assert np.asarray(loaded.transform(x)).tobytes() == np.asarray(model.transform(x)).tobytes()
    assert np.asarray(ml.host_model(path).transform(x)).shape == x.shape


@pytest.mark.parametrize("cls", CLASSES)
def test_check_leaves_the_scaler_untouched(cls):
    x = data()
    model = cls().fit(x)
    result = model.check(x)
    assert isinstance(result, dict) and "ran" in result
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
def test_python_operations_per_call_do_not_grow_with_rows_or_with_the_device(cls, explicit):
    device = COLUMN["device"] if explicit else None
    counts = {}
    for name, rows in (("small", 64), ("large", 8192)):
        x = data(rows=rows)
        model = cls(device=device)
        model.fit(x)  # the first data operation resolves the route
        counts[name] = (_python_events(lambda: model.fit(x)), _python_events(lambda: model.transform(x)))
    assert counts["small"] == counts["large"]
    if device is None:
        return
    x = data(rows=64)
    default = cls()
    default.fit(x)
    assert (_python_events(lambda: default.fit(x)), _python_events(lambda: default.transform(x))) == counts["small"]
