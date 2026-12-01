# SPDX-License-Identifier: Apache-2.0
"""A write of `device` is seen whatever str object carries the key.

On CPython 3.12 and later an estimator's device route is held across operations and dropped when the instance
dictionary's `device` entry is written (a dictionary watcher counts those writes). CPython reports the key object the
writer passed, not the stored one, so a write made with a str that is equal to "device" but not the interned object
(a native writer's freshly built str, or `vars(model)[name]` with a computed name) must still drop the route. Before
the fix only the interned object was recognised and the estimator kept running on the device it had resolved first.
Python 3.10 / 3.11 re-read `device` at every operation and pass either way; the tests are meaningful on 3.12+ and on
a GPU installation (two devices).
"""
import numpy as np
import pytest

import mojolearn
from mojolearn import KernelExplainer, PermutationExplainer, RandomForestRegressor, TreeExplainer

TWO_DEVICES = mojolearn.vendor() != "cpu"
two_devices = pytest.mark.skipif(not TWO_DEVICES, reason="a CPU-only installation has one device")

_X = (np.arange(96, dtype=np.float32).reshape(24, 4) % 7) / 7.0
_Y = (_X @ np.arange(1, 5, dtype=np.float32)).astype(np.float32)


def _forest(**params):
    return RandomForestRegressor(n_estimators=3, max_depth=4, **params).fit(_X, _Y)


def _fresh_device_key():
    # Equal to "device", never the interned object: built at run time from two halves.
    key = "".join(["dev", "ice"])
    assert key == "device"
    return key


@two_devices
def test_estimator_device_written_with_fresh_key_is_seen():
    model = _forest()
    model.predict(_X)                                   # the GPU route is resolved and held
    assert model.vendor_used() != "cpu"
    expected = np.asarray(model.predict(_X))
    object.__getattribute__(model, "__dict__")[_fresh_device_key()] = "cpu"
    got = np.asarray(model.predict(_X))                # no refit: only the watcher can drop the held route
    assert model.vendor_used() == "cpu"
    assert got.shape == expected.shape


@two_devices
def test_set_params_device_round_trip():
    model = _forest()
    model.predict(_X)
    gpu = model.vendor_used()
    assert gpu != "cpu"
    model.set_params(device="cpu").fit(_X, _Y).predict(_X)
    assert model.vendor_used() == "cpu"
    model.set_params(device="gpu").fit(_X, _Y).predict(_X)
    assert model.vendor_used() == gpu
    model.set_params(device="cpu").fit(_X, _Y).predict(_X)
    assert model.vendor_used() == "cpu"


@two_devices
@pytest.mark.parametrize("make", [
    lambda m: KernelExplainer(m, _X[:6], device="cpu"),
    lambda m: PermutationExplainer(m, _X[:6], device="cpu"),
    lambda m: TreeExplainer(m, _X[:6], device="cpu"),
], ids=["KernelExplainer", "PermutationExplainer", "TreeExplainer"])
def test_explainer_device_cpu_runs_on_cpu(make):
    model = _forest(device="cpu")
    model.predict(_X)
    assert model.vendor_used() == "cpu"
    explainer = make(model)
    explainer.shap_values(_X[:2])
    assert explainer.vendor_used() == "cpu"
