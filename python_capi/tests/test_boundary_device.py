# SPDX-License-Identifier: Apache-2.0
"""`device` and device-held input at the Python boundary (lane mrun-py, 2026-12-09: the successors of the old
package's test_device_array_refusal.py, test_device_parameter.py, test_device_lock_threads.py and the device rows of
the per-family *_device_boundary.py files, as lane parity-tests wrote them against this adapter in
test_parity_device.py, archive/python-tests-disaster-20261209). Only what is Python's:

  * an array that lives on a device and has no host buffer (`__cuda_array_interface__`, DLPack on CUDA) is refused in
    words naming the argument and the device, never read as a nested list; a host buffer is read by its address (no
    copy); a host exporter's Python `__dlpack__` is never called;
  * over EVERY estimator class whose constructor takes `device` (default None) and needs no other argument: the
    signature's default None and get_params' value; every unknown value refused at construction and by set_params,
    a refused set_params leaving get_params as it was; set_params returns self; `type(est)(**get_params())`,
    `__sklearn_clone__` and pickle carry the device; `__init__` run again keeps the rule;
  * two Python threads on one GPU each get the answers of the same call made alone.

What every language has (the construct-stage device words, the other column refused) is the native device suite
(checks-b parity_b_device_suite) and test_conformance.py `test_digest_device_and_numeric_mode`. No expected value here
is computed: the answers compared are the library's own, before and after.

PARALLEL PLAN: every test is independent (`pytest -n <cores>`); the thread test starts two threads per case."""
import array
import inspect
import pickle
import threading

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402
from mojolearn_capi import _runtime as rt  # noqa: E402

GPU_COLUMN = ml.column()["device"] != "cpu"
OWN = "gpu" if GPU_COLUMN else "cpu"

# ---- device-held input (old test_device_array_refusal.py; rows checks-a 195, 196)


class _CupyLike:
    """Exports `__cuda_array_interface__`, no host buffer (cupy's form)."""

    def __init__(self):
        self.__cuda_array_interface__ = {"shape": (4, 3), "typestr": "<f4", "data": (140234567890, False),
                                         "version": 3}


class _DlpackCudaLike:
    """Exports DLPack reporting kDLCUDA (2), no host buffer; its pointer must never be read. (lane owed-py: a class
    that is no array library's own is never asked its device either: `asked` counts the calls of its Python
    `__dlpack_device__`, which must stay 0)"""
    asked = 0

    def __dlpack__(self, *args, **kwargs):
        raise RuntimeError("not called: a refusal reads no device pointer")

    def __dlpack_device__(self):
        type(self).asked += 1
        return (2, 0)


class _PosingAsPandas:
    """lane owed-py (audit fix-py): a caller's class that declares pandas' module and DataFrame's name; numpy would call
    its `__array__`, which must never run (`called` stays 0): admission is by exact type identity, not by a module
    string."""
    __module__ = "pandas.core.frame"
    __qualname__ = "DataFrame"
    called = 0

    def __array__(self, *args, **kwargs):
        type(self).called += 1
        return np.ones((4, 3), dtype=np.float32)


class _HostWithPythonDlpack(array.array):
    """A host array with a C-exported buffer AND a Python `__dlpack__` that must never be called."""

    def __new__(cls):
        return super().__new__(cls, "f", [1.0, 2.0, 3.0, 4.0])

    def __dlpack__(self, *args, **kwargs):
        raise RuntimeError("not called: a host array is read through its buffer")

    def __dlpack_device__(self):
        return (1, 0)


_Y4 = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)


@pytest.mark.parametrize("make", [_CupyLike, _DlpackCudaLike], ids=["cuda-array-interface", "dlpack-cuda"])
def test_a_device_array_given_to_an_estimator_is_refused_naming_the_device(make):
    with pytest.raises(TypeError) as caught:
        ml.Ridge().fit(make(), _Y4)
    message = str(caught.value)
    assert "X" in message and "device" in message.lower(), message
    assert "not a number" not in message, message
    assert _DlpackCudaLike.asked == 0  # (lane owed-py: a caller's protocol method is never called)


def test_a_class_posing_as_an_array_library_is_refused_without_its_hooks():
    # lane owed-py (audit fix-py): `_library_of` admits a library's own class by identity; the poser's `__array__`
    # never runs and the refusal names the argument and the native alternatives
    with pytest.raises(TypeError) as caught:
        ml.Ridge().fit(_PosingAsPandas(), _Y4)
    assert "X" in str(caught.value) and "numpy" in str(caught.value), str(caught.value)
    assert _PosingAsPandas.called == 0
    assert rt._library_of(_PosingAsPandas) is None and not rt._library_array(_PosingAsPandas)
    assert rt._library_of(np.ndarray) == "numpy"


def test_the_refusal_names_the_argument():
    X = np.ones((4, 3), dtype=np.float32)
    with pytest.raises(TypeError, match="sample_weight"):
        ml.Ridge().fit(X, _Y4, sample_weight=_CupyLike())


# (lane fix-py: `_vector_in` was deleted when every array argument became a strided descriptor (lane py-thin, core10
# M3: `_array_in` -> `_strided_in`); the rule is unchanged: the descriptor's data word is the host buffer's own
# address, nothing copied)
def _data_address(found):
    return rt._descriptor(found).data


def test_a_host_buffer_is_read_by_its_address():
    store = array.array("f", [1.0, 2.0])
    got = rt._array_in(store, "X")
    assert not got.copied and _data_address(got) == store.buffer_info()[0]


def test_a_host_exporters_python_dlpack_is_never_called():
    host = _HostWithPythonDlpack()
    got = rt._array_in(host, "X")
    assert not got.copied and _data_address(got) == host.buffer_info()[0]
    assert rt._device_array(host) is None


# ---- device= over every estimator class (old test_device_parameter.py and the families' device_boundary files: rows
# checks-a 17-20, 58, 77-80, 83, 85, 127-130, 170-172, 175, 198-200, 215-217, 219, 228, 256-258; checks-c 551)


# Classes whose constructor needs data its signature cannot name (every keyword defaults to None, yet one must be
# given): the old test_device_parameter.py skipped them by name (`_ONE_OF_REQUIRED`, e8b04101e1^: ImportedTreeModel
# "takes exactly one of model_file and model_str"); the tokenizers refuse a construction with no vocabulary in the old
# package's words ("BpeTokenizer needs a vocabulary; mojolearn ships none", old test_tokenizer_surface.py:361). Their
# device word is read by the same construction as every other class's (lane fix-py, round5: 12 failures were this).
_NEEDS_DATA = frozenset(("ImportedTreeModel", "BpeTokenizer", "GPT2Tokenizer"))


def _device_classes():
    rows = []
    for name in sorted(set(ml.estimator_names())):
        cls = getattr(ml, name, None)
        if not isinstance(cls, type) or "device" not in getattr(cls, "_PARAMS", ()) or name in _NEEDS_DATA:
            continue
        try:
            parameters = inspect.signature(cls.__init__).parameters
        except (TypeError, ValueError):
            continue
        if "device" not in parameters:
            continue
        required = [p.name for p in list(parameters.values())[1:]
                    if p.default is p.empty and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
        if not required:
            rows.append(pytest.param(cls, id=name))
    return rows


CLASSES = _device_classes()
BAD = ["tpu", "GPU", " cpu", "", "None", 0, False, b"cpu"]


def test_the_device_table_is_not_empty():
    assert CLASSES, "no estimator class takes device="


@pytest.mark.parametrize("cls", CLASSES)
def test_the_signature_default_is_none_and_get_params_returns_it(cls):
    assert inspect.signature(cls.__init__).parameters["device"].default is None
    assert cls().get_params(deep=False)["device"] is None


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("bad", BAD, ids=[repr(b) for b in BAD])
def test_unknown_device_is_refused_in_words(cls, bad):
    with pytest.raises((ValueError, TypeError), match="device"):
        cls(device=bad)


@pytest.mark.parametrize("cls", CLASSES)
def test_a_refused_set_params_leaves_the_estimator(cls):
    est = cls()
    if not hasattr(est, "set_params"):
        pytest.skip("%s has no set_params (a cross-validator)" % cls.__name__)
    before = dict(est.get_params(deep=False))
    with pytest.raises((ValueError, TypeError), match="device"):
        est.set_params(device="tpu")
    assert est.get_params(deep=False) == before
    assert est.set_params(device=OWN) is est
    assert est.get_params(deep=False)["device"] == OWN
    assert est.set_params(device=None).get_params(deep=False)["device"] is None


@pytest.mark.parametrize("cls", CLASSES)
def test_clone_and_pickle_carry_the_device(cls):
    for device in (None, OWN):
        est = cls(device=device)
        twin = type(est)(**est.get_params(deep=False))
        assert twin.get_params(deep=False)["device"] == device
        clone = getattr(est, "__sklearn_clone__", None)
        if clone is not None:
            assert clone().get_params(deep=False)["device"] == device
        assert pickle.loads(pickle.dumps(est)).get_params(deep=False)["device"] == device


@pytest.mark.parametrize("cls", CLASSES)
def test_a_constructor_run_again_keeps_the_rule(cls):
    est = cls()
    with pytest.raises((ValueError, TypeError), match="device"):
        est.__init__(device="tpu")
    est.__init__()
    assert est.get_params(deep=False)["device"] is None


# ---- a fitted model's device and answers through clone, get_params and pickle (the families' rows 19, 83, 130, 172,
# 219: the answers compared are the model's own before and after)

_FX = np.array([[((3 * i + j) % 11) / 5.0 - 1.0 for j in range(4)] for i in range(24)], dtype=np.float32)
_FY = np.array([float(i % 3) for i in range(24)], dtype=np.float32)
_FL = np.array([i % 2 for i in range(24)], dtype=np.int64)

FITTED = [
    ("Ridge", lambda d: ml.Ridge(alpha=1.0, device=d), (_FX, _FY), "predict"),
    ("LogisticRegression", lambda d: ml.LogisticRegression(max_iter=50, device=d), (_FX, _FL), "predict_proba"),
    ("DecisionTreeRegressor", lambda d: ml.DecisionTreeRegressor(max_depth=3, device=d), (_FX, _FY), "predict"),
    ("RandomForestClassifier", lambda d: ml.RandomForestClassifier(n_estimators=3, max_depth=3, random_state=0,
                                                                   device=d), (_FX, _FL), "predict_proba"),
    ("PCA", lambda d: ml.PCA(n_components=2, device=d), (_FX,), "transform"),
    ("TruncatedSVD", lambda d: ml.TruncatedSVD(n_components=2, device=d), (_FX,), "transform"),
    ("GaussianProcessRegressor", lambda d: ml.GaussianProcessRegressor(device=d), (_FX, _FY), "predict"),
]


@pytest.mark.parametrize("name,make,data,method", FITTED, ids=[f[0] for f in FITTED])
def test_a_fitted_models_device_and_answers_survive_clone_and_pickle(name, make, data, method):
    for device in (None, OWN):
        model = make(device).fit(*data)
        want = np.asarray(getattr(model, method)(_FX))
        again = pickle.loads(pickle.dumps(model))
        assert again.get_params(deep=False)["device"] == device
        assert np.asarray(getattr(again, method)(_FX)).tobytes() == want.tobytes()
        assert again.vendor_used() == model.vendor_used() == ml.column()["vendor"]
        rebuilt = type(model)(**model.get_params(deep=False)).fit(*data)
        assert np.asarray(getattr(rebuilt, method)(_FX)).tobytes() == want.tobytes()
        clone = model.__sklearn_clone__()
        assert clone.get_params(deep=False)["device"] == device
        assert np.asarray(getattr(clone.fit(*data), method)(_FX)).tobytes() == want.tobytes()


@pytest.mark.parametrize("name,make,data,method", FITTED, ids=[f[0] for f in FITTED])
def test_set_params_device_round_trip_refits_with_the_same_answers(name, make, data, method):
    """Rows 21, 82, 84, 86, 129, 171, 176: set_params(device=<this column>) then None returns self each time and the
    next fit answers the same bytes (the move to another column within one process is not offered: one library is one
    column)."""
    model = make(None).fit(*data)
    want = np.asarray(getattr(model, method)(_FX)).tobytes()
    assert model.set_params(device=OWN) is model
    assert model.get_params(deep=False)["device"] == OWN
    assert np.asarray(getattr(model.fit(*data), method)(_FX)).tobytes() == want
    assert model.set_params(device=None) is model
    assert model.get_params(deep=False)["device"] is None
    assert np.asarray(getattr(model.fit(*data), method)(_FX)).tobytes() == want


# ---- two threads on one GPU (old test_device_lock_threads.py; row checks-a 197)

_ROUNDS = 6
_X = np.array([[((7 * i + 3 * j) % 97) / 97.0 for j in range(16)] for i in range(4096)], dtype=np.float32)
_W = np.linspace(-1.0, 1.0, 16).astype(np.float32)
_YR = (_X @ _W + 1.0).astype(np.float32)  # fixture data, not an expected value
_LABELS = (_X[:, 0] + _X[:, 1] > 1.0).astype(np.int32)


def _ridge():
    return np.asarray(ml.Ridge(alpha=1.0).fit(_X, _YR).predict(_X))


def _logistic():
    return np.asarray(ml.LogisticRegression(max_iter=50).fit(_X, _LABELS).predict_proba(_X))


def _kmeans():
    return np.asarray(ml.KMeans(n_clusters=3, n_init=1, random_state=0).fit(_X).predict(_X))


PAIRS = [(_ridge, _kmeans), (_logistic, _ridge), (_ridge, _ridge), (_kmeans, _logistic)]


@pytest.mark.skipif(not GPU_COLUMN, reason="needs a GPU column")
@pytest.mark.parametrize("pair", PAIRS, ids=["%s+%s" % (a.__name__, b.__name__) for a, b in PAIRS])
def test_two_threads_on_one_gpu_give_one_calls_answers(pair):
    alone = [call() for call in pair]
    barrier = threading.Barrier(len(pair))
    results = [None] * len(pair)
    errors = []

    def worker(i):
        try:
            barrier.wait()
            results[i] = [pair[i]() for _ in range(_ROUNDS)]
        except BaseException as error:  # re-raised below
            errors.append(error)

    workers = [threading.Thread(target=worker, args=(i,)) for i in range(len(pair))]
    for t in workers:
        t.start()
    for t in workers:
        t.join(timeout=300)
        assert not t.is_alive(), "a thread did not finish within 300 s (deadlock on the device lock?)"
    if errors:
        raise errors[0]
    for i, rows in enumerate(results):
        for r, got in enumerate(rows):
            assert got.tobytes() == alone[i].tobytes(), (pair[i].__name__, r)
