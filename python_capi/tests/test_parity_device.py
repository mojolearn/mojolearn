# SPDX-License-Identifier: Apache-2.0
"""`device` and device-held input at the Python boundary: what the old package's bindings/mojolearn/tests/
test_device_array_refusal.py, test_device_parameter.py, test_device_lock_threads.py and test_device_rows_door_cv.py
(last at e8b04101e1^) checked there and no current file did (audit parity-tests E, chunk 1):

  * an array that lives on a device and has no host buffer (`__cuda_array_interface__`, or DLPack on CUDA) given to an
    estimator is refused in words that name the argument and the device, never read as a nested list; a host buffer is
    read by its address (no copy) and a host exporter's Python `__dlpack__` is never called;
  * over every estimator class that takes `device` and needs no constructor argument: the default None in get_params,
    every unknown value refused at construction, a refused set_params leaving the estimator as it was, clone and pickle
    carrying the device, and a constructor run again keeping the rule;
  * two threads fitting on one GPU each get the answers of the same call made alone;
  * a fold holding NaN refused in the admission's words (cross_val_score, cross_val_predict), and cross_val_predict's
    method='transform' refused in scikit-learn's words.

The device column's refusal of the other column's device is test_conformance.py `test_digest_device_and_numeric_mode`;
the DLPack layout of a device array is test_device_arrays.py. PARALLEL PLAN: every test is independent
(`pytest -n <cores>`); the thread test is the only one that starts threads, two per case."""
import array
import inspect
import pickle
import threading

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402
from mojolearn_capi import _runtime as rt  # noqa: E402

GPU_COLUMN = ml.column()["device"] != "cpu"

# ---- device-held input (old test_device_array_refusal.py)


class _CupyLike:
    """Exports `__cuda_array_interface__`, no host buffer (cupy's form)."""

    def __init__(self):
        self.__cuda_array_interface__ = {"shape": (4, 3), "typestr": "<f4", "data": (140234567890, False),
                                         "version": 3}


class _DlpackCudaLike:
    """Exports DLPack reporting kDLCUDA (2), no host buffer; its pointer must never be read."""

    def __dlpack__(self, *args, **kwargs):
        raise RuntimeError("not called: a refusal reads no device pointer")

    def __dlpack_device__(self):
        return (2, 0)


class _HostWithPythonDlpack(array.array):
    """A host array with a C-exported buffer AND a Python `__dlpack__` that must never be called."""

    def __new__(cls):
        return super().__new__(cls, "f", [1.0, 2.0, 3.0, 4.0])

    def __dlpack__(self, *args, **kwargs):
        raise RuntimeError("not called: a host array is read through its buffer")

    def __dlpack_device__(self):
        return (1, 0)


_Y4 = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)


@pytest.mark.parametrize("make,kind", [(_CupyLike, "__cuda_array_interface__"), (_DlpackCudaLike, "__dlpack__")],
                         ids=["cuda-array-interface", "dlpack-cuda"])
def test_a_device_array_given_to_an_estimator_is_refused_naming_the_device(make, kind):
    with pytest.raises(TypeError) as caught:
        ml.Ridge().fit(make(), _Y4)
    message = str(caught.exception)
    assert "X" in message and "device" in message.lower(), message
    assert "not a number" not in message, message


def test_the_refusal_names_the_argument():
    X = np.ones((4, 3), dtype=np.float32)
    with pytest.raises(TypeError, match="sample_weight"):
        ml.Ridge().fit(X, _Y4, sample_weight=_CupyLike())


def test_a_host_buffer_is_read_by_its_address():
    store = array.array("f", [1.0, 2.0])
    got = rt._vector_in(store, "X", (rt.DTYPE_F32,))
    assert not got.copied and got.addr == store.buffer_info()[0]


def test_a_host_exporters_python_dlpack_is_never_called():
    host = _HostWithPythonDlpack()
    got = rt._vector_in(host, "X", (rt.DTYPE_F32,))
    assert not got.copied and got.addr == host.buffer_info()[0]
    assert rt._device_array(host) is None


# ---- device= over every estimator class (old test_device_parameter.py)


def _device_classes():
    rows = []
    for name in sorted(set(ml.estimator_names())):
        cls = getattr(ml, name, None)
        if not isinstance(cls, type) or "device" not in getattr(cls, "_PARAMS", ()):
            continue
        try:
            parameters = inspect.signature(cls.__init__).parameters
        except (TypeError, ValueError):
            continue
        if "device" not in parameters or parameters["device"].default is not None:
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
def test_default_is_none_and_get_params_returns_it(cls):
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
    own = "gpu" if GPU_COLUMN else "cpu"
    assert est.set_params(device=own) is est
    assert est.get_params(deep=False)["device"] == own
    assert est.set_params(device=None).get_params(deep=False)["device"] is None


@pytest.mark.parametrize("cls", CLASSES)
def test_clone_and_pickle_carry_the_device(cls):
    for device in (None, "gpu" if GPU_COLUMN else "cpu"):
        est = cls(device=device)
        twin = type(est)(**est.get_params(deep=False))
        assert twin.get_params(deep=False)["device"] == device
        try:
            data = pickle.dumps(est)
        except Exception as error:  # a class that does not pickle is not this test's subject
            pytest.skip("%s does not pickle: %s" % (cls.__name__, type(error).__name__))
        assert pickle.loads(data).get_params(deep=False)["device"] == device


@pytest.mark.parametrize("cls", CLASSES)
def test_a_constructor_run_again_keeps_the_rule(cls):
    est = cls()
    with pytest.raises((ValueError, TypeError), match="device"):
        est.__init__(device="tpu")
    est.__init__()
    assert est.get_params(deep=False)["device"] is None


# the classes whose constructor needs data (old test_device_parameter.py `_CONSTRUCTOR_DATA`; the conformance runner
# leaves AutoARIMA and ImportedTreeModel): a two-tree XGBoost JSON model and two random-walk series
_XGB_MODEL = ('{"learner":{"learner_model_param":{"base_score":"5E-1","num_class":"0","num_feature":"2"},'
              '"objective":{"name":"binary:logistic"},"gradient_booster":{"name":"gbtree","model":{'
              '"gbtree_model_param":{"num_parallel_tree":"1","num_trees":"2"},"tree_info":[0,0],"trees":['
              '{"left_children":[1,-1,-1],"right_children":[2,-1,-1],"split_indices":[0,0,0],'
              '"split_conditions":[5E-1,1E0,-1E0],"default_left":[1,0,0],"split_type":[0,0,0]},'
              '{"left_children":[1,-1,-1],"right_children":[2,-1,-1],"split_indices":[1,0,0],'
              '"split_conditions":[0E0,2.5E-1,-2.5E-1],"default_left":[0,0,0],"split_type":[0,0,0]}]}}},'
              '"version":[2,0,3]}')


def _series():
    steps = [[((5 * i + 3 * r) % 9) / 4.0 - 1.0 for i in range(40)] for r in range(2)]
    walk = [[sum(row[:i + 1]) for i in range(40)] for row in steps]
    return np.array(walk, dtype=np.float32)


_CONSTRUCTOR_DATA = {"AutoARIMA": lambda: {"endog": _series()},
                     "ImportedTreeModel": lambda: {"model_str": _XGB_MODEL}}


@pytest.mark.parametrize("name", sorted(_CONSTRUCTOR_DATA))
def test_a_class_with_constructor_data_takes_every_device(name):
    cls, data = getattr(ml, name), _CONSTRUCTOR_DATA[name]
    assert cls(**data()).get_params(deep=False)["device"] is None
    own = "gpu" if GPU_COLUMN else "cpu"
    assert cls(device=own, **data()).get_params(deep=False)["device"] == own
    with pytest.raises(ValueError, match="device='cpu'"):
        cls(device="cpu" if GPU_COLUMN else "gpu", **data())
    with pytest.raises((ValueError, TypeError), match="device"):
        cls(device="tpu", **data())


# ---- an explainer's own device (old test_device_write_key_object.py; the conformance runner skips the explainers)

_EX = np.array([[((i * 4 + j) % 7) / 7.0 for j in range(4)] for i in range(24)], dtype=np.float32)
_EY = np.array([sum((j + 1) * float(_EX[i, j]) for j in range(4)) for i in range(24)], dtype=np.float32)


@pytest.mark.parametrize("make", [
    lambda m, d: ml.KernelExplainer(m, _EX[:6], device=d),
    lambda m, d: ml.PermutationExplainer(m, _EX[:6], device=d),
    lambda m, d: ml.TreeExplainer(m, _EX[:6], device=d),
], ids=["KernelExplainer", "PermutationExplainer", "TreeExplainer"])
def test_an_explainer_runs_on_the_device_it_names(make):
    own = "gpu" if GPU_COLUMN else "cpu"
    model = ml.RandomForestRegressor(n_estimators=3, max_depth=4, device=own).fit(_EX, _EY)
    explainer = make(model, own)
    explainer.shap_values(_EX[:2])
    assert explainer.get_params(deep=False)["device"] == own
    assert (explainer.vendor_used() == "cpu") == (not GPU_COLUMN)
    with pytest.raises(ValueError, match="device"):
        make(model, "cpu" if GPU_COLUMN else "gpu").shap_values(_EX[:2])


# ---- two threads on one GPU (old test_device_lock_threads.py)

_ROUNDS = 6
_RNG = np.random.RandomState(0)
_X = _RNG.rand(4096, 16).astype(np.float32)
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


# ---- folds holding NaN and cross_val_predict's method (old test_device_rows_door_cv.py)


def _fold_data():
    x = np.array([[((3 * i + j) % 11) / 5.0 - 1.0 for j in range(5)] for i in range(60)], dtype=np.float32)
    y = np.array([2.0 * float(x[i, 0]) - float(x[i, 1]) for i in range(60)], dtype=np.float32)
    return x, y


def test_a_nan_fold_is_refused_in_the_admissions_words():
    x, y = _fold_data()
    x[4, 1] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        ml.cross_val_score(ml.Ridge(alpha=1.0), x, y, cv=3, error_score="raise")


def test_a_kmeans_nan_fold_is_refused():
    x, _ = _fold_data()
    x[7, 2] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        ml.model_selection.cross_val_predict(ml.KMeans(n_clusters=3, n_init=1, max_iter=20, random_state=0), x, cv=3)


def test_cross_val_predict_transform_is_sklearns_refusal():
    x, _ = _fold_data()
    words = ("The 'method' parameter of cross_val_predict must be a str among "
             "\\{'decision_function', 'predict', 'predict_log_proba', 'predict_proba'\\}. Got 'transform' instead.")
    with pytest.raises(ValueError, match=words):
        ml.model_selection.cross_val_predict(ml.KMeans(n_clusters=3, n_init=1, max_iter=20, random_state=0), x, cv=5,
                                             method="transform")
