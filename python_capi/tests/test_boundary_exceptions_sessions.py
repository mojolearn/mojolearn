# SPDX-License-Identifier: Apache-2.0
"""Exceptions and their fields, and the Python objects of the autograd Session and of a decode state (lane mrun-py,
2026-12-09; AGENTS.md part 5: exceptions and their fields, returned objects, hooks refused, pickling are Python's).

  * a core refusal is raised as the Python class its word names, `"<Class>: <message>"` is the core's text, and
    `core_text` / `mojolearn_text` give it back whole; NotFittedError is both a ValueError and an AttributeError; a
    KeyError prints its message, not a repr; a word with no Python class is a MojolearnError with its `kind`;
  * GradcheckError carries `.mismatches` naming only the bad input (difference above its tolerance), and
    raise_exception=False answers False;
  * a Session's optimizer is a Python int, learning_rate a Python float before and after a scheduler step,
    numpy() an ndarray, optimizer_state a dict with an int step;
  * a TransformerState refuses a buffer or scalar hook before running it, and pickles with its cache layout.

Successor rows: checks-c 62, 229, 230 (dict / Python types), 231, 818, 819, 820. Literals are the old tests'.

PARALLEL PLAN: independent tests (`pytest -n <cores>`)."""
import array
import pickle

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402
from mojolearn_capi import _runtime as rt  # noqa: E402

ops = ml.ops

# ---- refusals as Python exceptions


def test_a_core_refusal_is_its_class_with_the_cores_text():
    with pytest.raises(ValueError) as caught:
        ml.Ridge(alpha=-1.0).fit(np.ones((4, 2), np.float32), np.ones(4, np.float32))
    error = caught.value
    assert ml.core_text(error) == "%s: %s" % (type(error).__name__, error)
    assert getattr(error, "mojolearn_text", ml.core_text(error)) == ml.core_text(error)


def test_not_fitted_is_a_value_error_and_an_attribute_error():
    assert issubclass(ml.NotFittedError, ValueError) and issubclass(ml.NotFittedError, AttributeError)
    with pytest.raises(ml.NotFittedError):
        ml.Ridge().predict(np.ones((2, 2), np.float32))


def test_the_exception_text_rules_of_the_adapter():
    e = rt._exception("KeyError: no such key 'x'")
    assert isinstance(e, KeyError) and str(e) == "no such key 'x'"
    e = rt._exception("LinAlgError: the matrix is singular")
    assert isinstance(e, ml.MojolearnError) and e.kind == "LinAlgError"
    assert ml.core_text(e) == "LinAlgError: the matrix is singular"
    # lane adopt-py (core-forms B8): a core refusal arrives in its PARTS (mojolearn_core_last_error_result: kind,
    # message, text, its "@<name>" fields, its problems); the adapter parses no field line
    e = rt._exception(rt._Refusal("ValueError", "bad file", "ValueError: bad file",
                                  "ValueError: bad file\n@source: /tmp/m.onnx", {"source": "/tmp/m.onnx"}))
    assert isinstance(e, ValueError) and str(e) == "bad file" and e.source == "/tmp/m.onnx"
    assert ml.core_text(e) == "ValueError: bad file\n@source: /tmp/m.onnx"
    words = "2 nodes of m.onnx cannot be imported:\n  n1 (Foo): no rule\n  n2: no shape"
    e = rt._exception(rt._Refusal("UnsupportedModel", words, "UnsupportedModel: " + words, "UnsupportedModel: " + words,
                                  {}, (("n1", "Foo", "no rule"), ("n2", None, "no shape"))))
    assert isinstance(e, rt.UnsupportedModel) and isinstance(e, ValueError)
    assert e.problems == (("n1", "Foo", "no rule"), ("n2", None, "no shape"))
    assert str(e) == words


def test_a_core_refusal_is_read_in_its_parts():
    # lane adopt-py (core-forms B8 / B8b): a real refusal (a closed estimator's words, asked as a refusal) comes from
    # the core's RESULT: its class, message and text
    m = ml.Ridge()
    m.close()
    with pytest.raises(RuntimeError) as info:
        m.fit(np.ones((3, 2), np.float32), np.ones(3, np.float32))
    assert ml.core_text(info.value) == "%s: %s" % (type(info.value).__name__, info.value)
    assert "closed" in str(info.value)


# ---- GradcheckError (checks-c 62)


def _x(shape, seed):
    return np.array([[(((seed + 3) * 7 + 5 * i + 3 * j) % 17) / 8.5 - 1.0 for j in range(shape[1])]
                     for i in range(shape[0])], dtype=np.float32)


def _two_inputs(cap, shape, rule):
    zeros = np.zeros(shape, np.float32)
    a, b = cap.tensor(zeros), cap.tensor(zeros)
    t = cap.tanh(a)
    forward = cap.capture(inputs=[a, b], outputs=[cap.add(t, cap.mul(a, b)), t, a, b])
    st, sa, sb, g = (cap.tensor(zeros) for _ in range(4))
    tanh_path = cap.mul(g, cap.sub(cap.full((1, 1), 1.0), cap.mul(st, st)))
    da = cap.add(tanh_path, cap.scale(cap.mul(g, sb), 0.0 if rule == "drop_path" else 1.0))
    db = cap.mul(cap.full((1, 1), 1.0), sa) if rule == "upstream_one" else cap.mul(g, sa)
    backward = cap.capture(inputs=[st, sa, sb, g], outputs=[da, db])
    return forward, backward


@pytest.mark.parametrize("rule, bad", [("drop_path", 0), ("upstream_one", 1)])
def test_gradcheck_error_names_the_input_and_raise_exception_false(rule, bad):
    # fix-py audit: gradcheck takes its inputs as ONE positional list (the old package's signature, e8b04101e1^
    # bindings/mojolearn/_gradcheck.py:30 `gradcheck(forward, backward, inputs, *, ...)`, kept by f691618fc0); this
    # test spread them as *inputs (round5: 2 failures)
    inputs = [_x((5, 4), 1), _x((5, 4), 2)]
    with ops.Session() as cap:
        forward, backward = _two_inputs(cap, (5, 4), rule)
        with pytest.raises(ops.GradcheckError, match=f"for input {bad}\\n") as caught:
            ops.gradcheck(forward, backward, inputs, saved=[1, 2, 3], outputs=1)
        assert isinstance(caught.value, RuntimeError)
        assert [m["input"] for m in caught.value.mismatches] == [bad]
        m = caught.value.mismatches[0]
        assert m["difference"] > m["tolerance"]
        assert ops.gradcheck(forward, backward, inputs, saved=[1, 2, 3], outputs=1, raise_exception=False) is False


# ---- the Session's Python types (checks-c 229, 230, 231)

_OPTIMIZERS = {
    "sgd_step_schedule": ("sgd", dict(lr=0.05, schedule="step", step_size=2, gamma=0.5)),
    "sgd_nesterov": ("sgd", dict(lr=0.05, momentum=0.9, nesterov=True, weight_decay=0.01)),
    "adam": ("adam", dict(lr=0.01)),
    "adam_exponential": ("adam", dict(lr=0.02, schedule="exponential", gamma=0.9, weight_decay=0.001)),
    "adamw": ("adamw", dict(lr=0.01, weight_decay=0.05, beta1=0.8, beta2=0.99)),
}


def _tensors(s):
    w = s.tensor(np.array([[0.25, -0.125], [0.5, 0.25]], dtype=np.float32), requires_grad=True)
    x = s.tensor(np.array([[1.0, 0.5], [-0.5, 1.0]], dtype=np.float32))
    y = s.tensor(np.zeros((2, 2), dtype=np.float32))
    return w, x, y


def test_learning_rate_is_a_python_float_before_and_after_a_scheduler_step():
    with ops.Session(record=True) as s:
        opt = s.optimizer("sgd", lr=0.1, schedule="step", step_size=2, gamma=0.5)
        assert type(s.learning_rate(opt)) is float
        s.scheduler_step(opt)
        assert type(s.learning_rate(opt)) is float


@pytest.mark.parametrize("case", sorted(_OPTIMIZERS))
def test_optimizer_ids_arrays_and_state_are_python_objects(case):
    kind, options = _OPTIMIZERS[case]
    with ops.Session(record=True) as s:
        w, x, y = _tensors(s)
        opt = s.optimizer(kind, **options)
        assert type(opt) is int
        s.backward(s.mse(s.matmul(x, w), y))
        s.step(opt, [w])
        result = s.numpy(w)
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.float32 and result.shape == (2, 2)
        state = s.optimizer_state(opt, w)
        assert type(state) is dict and type(state["step"]) is int
        assert state["step"] == 1


def test_an_exported_parameter_outlives_its_session():
    with ops.Session(record=True) as s:
        w, x, y = _tensors(s)
        opt = s.optimizer("adam", lr=0.01)
        s.backward(s.mse(s.matmul(x, w), y))
        s.step(opt, [w])
        held = s.numpy(w)
        want = held.tobytes()
    assert held.tobytes() == want


# ---- a decode state's Python admission and pickling (checks-c 818, 819, 820)


def _cache_state(*, window=0, cached=0, batch=2, kv=2, hd=2, capacity=8):
    slots = window or capacity
    keys = array.array("f", range(batch * kv * slots * hd))
    values = array.array("f", (100 + i for i in range(len(keys))))
    return ml.TransformerState(batch, kv, hd, capacity, keys, values, cached, window)


def test_a_state_never_runs_a_buffer_hook():
    calls = []

    class BufferHook:
        def __buffer__(self, flags):
            calls.append("buffer")
            return memoryview(array.array("f", [0]))

    with pytest.raises(TypeError):
        ml.TransformerState(1, 1, 1, 1, BufferHook(), array.array("f", [0]))
    assert calls == []


def test_a_state_refuses_scalar_hooks_before_converting_them():
    calls = []

    class Hook:
        def __int__(self):
            calls.append("int")
            return 1

        def __index__(self):
            calls.append("index")
            return 1

    with pytest.raises(TypeError):
        ml.TransformerState(Hook(), 1, 1, 1, array.array("f", [0]), array.array("f", [0]))
    assert calls == []
    state = _cache_state()
    # (w10-python: cached_tokens is a SETTABLE attribute, set on the live state by the core at the assignment
    # (cb4bca3e0f, core/member_host_params.mojo _set_live), so the hook is refused there, never converted; the old
    # state stored the object and refused it at its next use, state.keys())
    with pytest.raises(TypeError, match="cached_tokens"):
        state.cached_tokens = Hook()
    assert calls == []


def test_a_pickled_state_keeps_its_cache_layout():
    state = _cache_state(window=3, cached=5)
    restored = pickle.loads(pickle.dumps(state))
    assert np.asarray(restored.keys()).tobytes() == np.asarray(state.keys()).tobytes()
    assert restored.cached_tokens == 5 and restored.capacity == 3
