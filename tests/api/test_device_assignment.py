# SPDX-License-Identifier: Apache-2.0
"""Python boundary tests of a direct `model.device = ...` on a live estimator, through the shipped adapter
(`mojolearn_capi`, the C library).

A direct assignment of a parameter is set_params of it (the adapter's `__setattr__`): after the first operation it
must reach the next operation, which runs on the new device, or the value is refused in words (at the assignment or
at the next operation). One case per estimator family. The fits are small and independent; pytest-xdist splits the
tests across cores when it is installed.
"""
import numpy as np
import pytest

mojolearn = pytest.importorskip("mojolearn_capi")

COLUMN = mojolearn.column()
VENDOR = COLUMN["vendor"]

RNG = np.random.default_rng(0)
X = RNG.random((300, 5), dtype=np.float32)
Y = X @ np.arange(1, 6, dtype=np.float32)
C = (Y > np.median(Y)).astype(np.int32)

#: (class name, parameters, target, the operation that follows the assignment)
CASES = [
    ("Ridge", dict(alpha=1.0), "r", "predict"),
    ("LinearRegression", {}, "r", "predict"),
    ("LogisticRegression", {}, "c", "predict"),
    ("QNRegressor", {}, "r", "predict"),
    ("KMeans", dict(n_clusters=3, random_state=0), None, "predict"),
    ("PCA", dict(n_components=2), None, "transform"),
    ("TruncatedSVD", dict(n_components=2), None, "transform"),
    ("StandardScaler", {}, None, "transform"),
    ("MinMaxScaler", {}, None, "transform"),
    ("RandomForestRegressor", dict(n_estimators=5, random_state=0), "r", "predict"),
    ("GradientBoosting", dict(n_estimators=5), "r", "predict"),
    ("GaussianNB", {}, "c", "predict"),
]

BAD_DEVICE = "device must be 'gpu', 'cpu' or None"

pytestmark = pytest.mark.skipif(COLUMN["numeric_mode"] != "identical", reason="device='cpu' runs in identical mode")


def _build(name, params, **more):
    cls = getattr(mojolearn, name, None)
    if cls is None:
        pytest.skip(name + " is not in this installation")
    return cls(**params, **more)


def _fit(est, target):
    return est.fit(X) if target is None else est.fit(X, Y if target == "r" else C)


def _cpu_twin(name, params, target):
    """The same estimator constructed with device='cpu'; skipped where the class does not run there."""
    try:
        return _fit(_build(name, params, device="cpu"), target)
    except (ValueError, mojolearn.MojolearnError) as error:
        if "device='cpu'" in str(error):
            pytest.skip(str(error))
        raise


@pytest.mark.parametrize("name,params,target,operation", CASES)
def test_assigned_cpu_runs_the_next_operation_on_the_cpu(name, params, target, operation):
    twin = _cpu_twin(name, params, target)
    expected = np.asarray(getattr(twin, operation)(X))
    model = _fit(_build(name, params), target)
    before = np.asarray(getattr(model, operation)(X))
    model.device = "cpu"
    after = np.asarray(getattr(model, operation)(X))
    assert model.vendor_used() == "cpu"
    assert model.get_params()["device"] == "cpu"
    # identical mode: the same bits on every device, so the fitted state carries over
    assert np.array_equal(before, after) and np.array_equal(after, expected)


@pytest.mark.parametrize("name,params,target,operation", CASES)
def test_assigned_none_returns_to_the_installation_device(name, params, target, operation):
    model = _cpu_twin(name, params, target)
    getattr(model, operation)(X)
    assert model.vendor_used() == "cpu"
    model.device = None
    getattr(model, operation)(X)
    assert model.vendor_used() == VENDOR


@pytest.mark.parametrize("name,params,target,operation", CASES)
def test_a_bad_value_is_refused_in_words(name, params, target, operation):
    model = _fit(_build(name, params), target)
    expected = np.asarray(getattr(model, operation)(X))
    for bad in ("cuda", "CPU", 0, b"cpu"):
        # refused at the assignment (set_params) or at the next operation
        with pytest.raises(ValueError, match=BAD_DEVICE):
            model.device = bad
            getattr(model, operation)(X)
    # nothing was changed by the refusals: the estimator runs again once the value is one of the three
    model.device = None
    assert np.array_equal(np.asarray(getattr(model, operation)(X)), expected)


def test_explicit_gpu_is_refused_in_words_on_a_cpu_only_installation():
    model = _fit(_build("Ridge", dict(alpha=1.0)), "r")
    model.predict(X)
    if VENDOR == "cpu":
        with pytest.raises(ValueError, match="needs a GPU build"):
            model.device = "gpu"
            model.predict(X)
    else:
        model.device = "gpu"
        model.predict(X)
        assert model.vendor_used() == VENDOR


def test_setattr_reaches_the_route():
    _cpu_twin("Ridge", dict(alpha=1.0), "r")
    model = _fit(_build("Ridge", dict(alpha=1.0)), "r")
    model.predict(X)
    setattr(model, "device", "cpu")
    model.predict(X)
    assert model.vendor_used() == "cpu"


@pytest.mark.skip(reason="GAP: the adapter routes only attribute assignment (set_params); a write into vars(model) "
                         "or `del model.device` does not reach the core")
def test_vars_writes_and_delete_reach_the_route():
    pass


def test_an_assignment_on_one_estimator_leaves_the_others_on_their_device():
    _cpu_twin("Ridge", dict(alpha=1.0), "r")
    first = _fit(_build("Ridge", dict(alpha=1.0)), "r")
    second = _fit(_build("Ridge", dict(alpha=2.0)), "r")
    first.predict(X)
    second.predict(X)
    first.device = "cpu"
    second.predict(X)
    first.predict(X)
    assert second.vendor_used() == VENDOR and first.vendor_used() == "cpu"
    # the same value assigned again keeps the route
    first.device = first.device
    first.predict(X)
    assert first.vendor_used() == "cpu"


def test_assignment_before_the_first_operation_is_the_constructor_value():
    _cpu_twin("Ridge", dict(alpha=1.0), "r")
    model = _build("Ridge", dict(alpha=1.0))
    model.device = "cpu"
    _fit(model, "r").predict(X)
    assert model.vendor_used() == "cpu"


# ---- neural blocks: the old package's tests of the GPU block classes built from a CausalLM checkpoint read its
# private fixture writer (`_causal_lm_fixtures`) and the block internals (`_native_route`, `_w`); they are not
# reachable through the adapter. GAP: a checkpoint fixture writer and the block route readback.


# ---- CNN containers: an assignment on the container reaches its layers at the next operation (the answer is the
# device='cpu' answer). The children are held by the core and are not Python objects of the adapter (GAP: the
# per-child `device` readback).

def _images(rows=4, channels=3, side=8, seed=3):
    return np.random.default_rng(seed).random((rows, channels, side, side), dtype=np.float32)


def _labeled(rows=48, side=8, seed=7):
    x = np.random.default_rng(seed).random((rows, 1, side, side), dtype=np.float32)
    return x, (x.mean(axis=(1, 2, 3)) > np.float32(0.5)).astype(np.int64)


CNN_CLASSIFIER = dict(conv_channels=(4,), kernel_size=3, pool_size=2, batch_size=16, max_iter=2, random_state=3)


def test_a_basic_block_assignment_reaches_its_children():
    expected = np.asarray(mojolearn.BasicBlock(3, 4, stride=2, random_state=1, device="cpu").forward(_images()))
    block = mojolearn.BasicBlock(3, 4, stride=2, random_state=1)
    block.forward(_images())
    block.device = "cpu"
    after = np.asarray(block.forward(_images()))
    assert block.vendor_used() == "cpu"
    assert after.tobytes() == expected.tobytes()


def test_a_basic_block_assigned_before_its_first_forward_runs_on_the_cpu():
    block = mojolearn.BasicBlock(3, 4, random_state=1)
    block.device = "cpu"
    block.forward(_images())
    assert block.vendor_used() == "cpu"


def test_a_classifier_assignment_reaches_its_layers():
    x, y = _labeled()
    expected = np.asarray(mojolearn.CNNClassifier((1, 8, 8), device="cpu", **CNN_CLASSIFIER).fit(x, y).predict(x))
    model = mojolearn.CNNClassifier((1, 8, 8), **CNN_CLASSIFIER).fit(x, y)
    model.predict(x)
    model.device = "cpu"
    after = np.asarray(model.predict(x))
    assert model.vendor_used() == "cpu"
    assert after.tobytes() == expected.tobytes()


def test_a_bad_classifier_device_is_refused_and_the_model_runs_again():
    x, y = _labeled()
    model = mojolearn.CNNClassifier((1, 8, 8), device="cpu", **CNN_CLASSIFIER).fit(x, y)
    expected = np.asarray(model.predict(x))
    with pytest.raises(ValueError, match=BAD_DEVICE):
        model.device = "tpu"
        model.predict(x)
    model.device = "cpu"
    assert np.asarray(model.predict(x)).tobytes() == expected.tobytes()


def test_an_adaptive_pool_assignment_reaches_its_inner_pool():
    pool = mojolearn.AdaptiveAvgPool2d(2)
    expected = np.asarray(mojolearn.AdaptiveAvgPool2d(2, device="cpu").forward(_images()))
    pool.forward(_images())
    pool.device = "cpu"
    assert np.asarray(pool.forward(_images())).tobytes() == expected.tobytes()
