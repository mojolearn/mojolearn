# SPDX-License-Identifier: Apache-2.0
"""AlternatingLeastSquares and its `device=` at the Python boundary (audit parity-tests E, chunk 2, 2026-12-09): the
old package's bindings/mojolearn/tests/test_als_device_boundary.py (last at e8b04101e1^). The old package ran a CPU
binary beside the GPU one in one process (its two-device tests and their activity record are gone with it); the C
adapter runs one column per process and refuses the other device in the core's words (the conformance replay,
python_capi/tests/test_conformance.py test_digest_device_and_numeric_mode). What stays public and is ported here: the
default device is None and the estimator runs on the loaded library's vendor; on the CPU column device="cpu" fits there;
the factors have the (users, factors) and (items, factors) shapes.

Names called (python_capi/mojolearn_capi/_generated_estimators.py AlternatingLeastSquares: fit, recommend,
similar_items, user_factors, item_factors; _runtime.py `_Estimator.vendor_used`, `get_params`, `column`;
_generated_functions.py `vendor`).

PARALLEL PLAN: independent tests: `pytest -n <cores>`.
"""
import pytest

import mojolearn_capi as ml

np = pytest.importorskip("numpy")
COLUMN = ml.column()


def interactions(users=30, items=18, seed=6):
    rng = np.random.default_rng(seed)
    return (rng.random((users, items), dtype=np.float32) > np.float32(0.7)).astype(np.float32)


def build(**extra):
    return ml.AlternatingLeastSquares(**dict(dict(factors=4, iterations=4, random_state=1), **extra))


def test_default_device_is_this_installations_device():
    r = interactions()
    model = build().fit(r)
    assert model.get_params()["device"] is None
    assert model.vendor_used() == ml.vendor()
    assert np.asarray(model.user_factors).shape == (30, 4)
    model.recommend(3, r, N=5)  # the old test's answers(): both queries answer on the fitted model
    model.similar_items(2, N=4)


@pytest.mark.skipif(COLUMN["device"] != "cpu", reason="device='cpu' runs on the CPU column only")
def test_cpu_device_runs_on_the_cpu():
    r = interactions()
    model = build(device="cpu").fit(r)
    assert model.vendor_used() == "cpu"
    assert np.asarray(model.item_factors).shape == (18, 4)
