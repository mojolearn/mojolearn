# SPDX-License-Identifier: Apache-2.0
"""SVR publication, retained storage and exact compiled-provider boundaries."""
import gc
import pickle

import numpy as np
import pytest

from mojolearn import SVR, _backend
from mojolearn._array import Array
from mojolearn._buffer import frombytes

__mojolearn_user_boundary__ = True


def _points():
    return np.array([[-1, 0], [1, 0]], dtype=np.float32)


def _model():
    return SVR(kernel="linear", C=2, epsilon=0.1, tol=1e-6,
               max_iter=10000, numeric_mode="identical")


def test_svr_public_prefixes_survive_native_fit_plan_release_and_pickle():
    model = _model().fit(_points(), [-1, 1])
    assert model.n_support_ == 2
    assert model.n_features_in_ == 2
    assert isinstance(model.n_iter_, int) and model.n_iter_ > 0
    support = np.asarray(model.support_)
    dual = np.asarray(model.dual_coef_)
    vectors = np.asarray(model.support_vectors_)
    assert support.dtype == np.dtype("int32") and support.shape == (2,)
    assert dual.dtype == np.dtype("float32") and dual.shape == (1, 2)
    assert vectors.dtype == np.dtype("float32") and vectors.shape == (2, 2)
    restored = pickle.loads(pickle.dumps(model))
    del model
    gc.collect()
    np.testing.assert_array_equal(support, [0, 1])
    np.testing.assert_array_equal(vectors, _points())
    np.testing.assert_allclose(dual, [[-0.45, 0.45]], rtol=0, atol=2e-4)
    np.testing.assert_allclose(restored.predict(_points()), [-0.9, 0.9], rtol=0, atol=2e-4)


def test_svr_replaced_public_mirror_invalidates_prepared_lease():
    model = _model().fit(_points(), [-1, 1])
    first = np.asarray(model.predict(_points())).copy()
    replacement = np.asarray(model.dual_coef_).copy() * np.float32(0.5)
    model.dual_coef_ = frombytes(replacement.tobytes(), "<f4", replacement.shape)
    gc.collect()
    np.testing.assert_allclose(model.predict(_points()), first * 0.5, rtol=0, atol=2e-4)
    np.testing.assert_allclose(model.predict(_points()), first * 0.5, rtol=0, atol=2e-4)


def test_svr_refit_drops_previous_prepared_generation():
    model = _model().fit(_points(), [-1, 1])
    old = np.asarray(model.predict(_points())).copy()
    model.fit(_points(), [-2, 2])
    np.testing.assert_allclose(old, [-0.9, 0.9], rtol=0, atol=2e-4)
    np.testing.assert_allclose(model.predict(_points()), [-1.9, 1.9], rtol=0, atol=2e-4)


def test_svr_bad_target_publishes_no_fit_fields():
    # The fitted fields are published together after RUN; a failed fit leaves
    # the estimator as it was, `input_copied_` included (15f2d6be58).
    model = _model()
    with pytest.raises(ValueError, match="y|length|rows"):
        model.fit(_points(), [1])
    assert "input_copied_" not in vars(model)
    assert "dual_coef_" not in vars(model)
    assert "support_" not in vars(model)
    assert "n_support_" not in vars(model)


@pytest.mark.parametrize("operation", ["fit", "predict-import"])
def test_svr_rebound_native_factory_is_refused_without_python_call(monkeypatch, operation):
    # The factory is read where the route is resolved: at fit, and at a query's hold import (an unpickled model
    # holds no state yet). A held model's predict reads no module entry at all (the next test).
    model = _model()
    if operation == "predict-import":
        model = pickle.loads(pickle.dumps(_model().fit(_points(), [-1, 1])))
    calls = []

    def hook():
        calls.append(True)
        raise AssertionError("Python SVR factory invoked")

    # The operation reads the exact compiled module connected at import
    # (`_backend.exact_host_module`: the host extension on a CPU-only install,
    # never its `_HostBinding` facade), so the replacement goes there.
    monkeypatch.setattr(_backend.exact_host_module(model._bind()), "svr_native_api_v1", hook)
    with pytest.raises(TypeError, match="requires compiled entry svr_native_api_v1"):
        if operation == "fit":
            model.fit(_points(), [-1, 1])
        else:
            model.predict(_points())
    assert calls == []


def test_svr_held_predict_reads_no_rebound_factory(monkeypatch):
    # Resolve once (AGENTS.md "No refactor adds cost on a hot path"; TESTS_TO_UPDATE row 7, the decision for an entry
    # nothing reads any more): the fitted model's held state carries the route resolved at fit, so predict reads
    # no module entry, never calls the replacement and answers natively with the same words. (Before the KernelSvm
    # member, f2ed0dbf1e bindings/svc_kernel_svr_unpack.mojo :253 connected the factory on every predict and so
    # refused a replacement; lane audit-t2misc.)
    model = _model().fit(_points(), [-1, 1])
    before = np.asarray(model.predict(_points())).copy()
    calls = []

    def hook():
        calls.append(True)
        raise AssertionError("Python SVR factory invoked")

    monkeypatch.setattr(_backend.exact_host_module(model._bind()), "svr_native_api_v1", hook)
    after = np.asarray(model.predict(_points()))
    assert calls == []
    np.testing.assert_array_equal(after, before)


@pytest.mark.parametrize("name", ["_base", "_readonly", "__setattr__"])
def test_svr_storage_protocol_rebinding_never_invokes_python_hook(monkeypatch, name):
    model = _model().fit(_points(), [-1, 1])
    calls = []

    def hook(*args):
        calls.append(args)
        raise AssertionError("Python Array storage hook invoked")

    monkeypatch.setattr(Array, name, hook if name == "__setattr__" else property(hook, hook))
    with pytest.raises(Exception, match="native|storage|layout|descriptor"):
        model.predict(_points())
    assert calls == []
