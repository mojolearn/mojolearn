# SPDX-License-Identifier: Apache-2.0
"""A decode state's Python admission and pickling (lane mrun-py, 2026-12-09; AGENTS.md part 5: hooks refused, pickling
are Python's): a TransformerState refuses a buffer or scalar hook before running it, and pickles with its cache layout.

(Moved, 2026-12-16: the refusals as Python exceptions, GradcheckError and the autograd Session's Python types are
test_stub_forms.py's over the stand-in library, which now answers the Session's own methods and ops.gradcheck: its
test_the_exception_text_rules_of_the_adapter, test_error_kinds_keep_the_core_text, test_a_closed_estimator_refuses_in_the_
cores_words, test_learning_rate_is_a_python_float_before_and_after_a_scheduler_step,
test_optimizer_ids_arrays_and_state_are_python_objects, test_an_exported_parameter_outlives_its_session,
test_gradcheck_error_names_the_input_and_raise_exception_false; their library halves the member case
py_a_negative_ridge_alpha_is_refused_at_its_fit_as_a_value_error and the native checks ops_optimizer.mojo and
parity_a_gradcheck_check.mojo. What stays here waits on a case of TransformerState: the C program's case runner has
made none, neither an OBJECT for one of its array or scalar settings nor its state blob.)

Successor rows: checks-c 818, 819, 820. Literals are the old tests'.

PARALLEL PLAN: independent tests (`pytest -n <cores>`)."""
import array
import pickle

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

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
