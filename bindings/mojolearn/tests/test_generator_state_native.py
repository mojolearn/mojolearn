# SPDX-License-Identifier: Apache-2.0
"""Native Generator state boundaries, including the last usable stream."""
from collections import OrderedDict, defaultdict

import pytest

from mojolearn import _training_impl as training
from mojolearn._verify_native_runtime import audit_native_call


def test_generator_last_stream_and_exhausted_restore_are_native():
    # The training binding is connected on the process's first Generator (the package's one-time loader in
    # _backend, Python by design: lane tfix2-misc saw its frames when this test ran first in its process). One
    # construction connects it; every call audited below must then be native.
    training.Generator(0)
    gen = training.Generator.__new__(training.Generator)
    audit_native_call(gen.__init__, (1 << 64) - 1).assert_native()
    audit_native_call(gen.load_state_dict,
                      {"seed": 7, "counter": (1 << 32) - 1}).assert_native()
    assert audit_native_call(gen.next_stream).assert_native() == (1 << 32) - 1
    exhausted = audit_native_call(gen.state_dict).assert_native()
    assert exhausted == {"seed": 7, "counter": 1 << 32}
    restored = training.Generator(1)
    audit_native_call(restored.load_state_dict, exhausted).assert_native()
    for value in (gen, restored):
        result = audit_native_call(value.next_stream)
        assert isinstance(result.exception, RuntimeError), result.report()
        assert "exhausted" in str(result.exception)
        for key in ("python_frames", "forbidden_native_calls", "wrapper_work",
                    "unobserved_existing_threads"):
            assert not result.report()[key], result.report()
        assert value.state_dict() == exhausted


@pytest.mark.parametrize("state", [
    {"seed": -1, "counter": 0},
    {"seed": 1 << 64, "counter": 0},
    {"seed": 3, "counter": -1},
    {"seed": 3, "counter": (1 << 32) + 1},
])
def test_generator_invalid_restore_preserves_existing_state(state):
    gen = training.Generator(123)
    gen.next_stream()
    before = gen.state_dict()
    result = audit_native_call(gen.load_state_dict, state)
    assert isinstance(result.exception, ValueError), result.report()
    for key in ("python_frames", "forbidden_native_calls", "wrapper_work",
                "unobserved_existing_threads"):
        assert not result.report()[key], result.report()
    assert gen.state_dict() == before


@pytest.mark.parametrize("make", [
    dict,
    OrderedDict,
    lambda pairs: defaultdict(None, pairs),
    lambda pairs: defaultdict(int, pairs),
    lambda pairs: defaultdict(list, pairs),
], ids=["dict", "OrderedDict", "defaultdict-none", "defaultdict-int", "defaultdict-list"])
def test_generator_restore_admits_dict_ordereddict_and_defaultdict(make):
    gen = training.Generator(5)
    state = make([("seed", 11), ("counter", 3)])
    audit_native_call(gen.load_state_dict, state).assert_native()
    assert gen.state_dict() == {"seed": 11, "counter": 3}
    assert audit_native_call(gen.next_stream).assert_native() == 3


def test_generator_restore_refuses_a_python_default_factory_without_calling_it():
    calls = []

    def factory():
        calls.append("factory")
        return 0

    gen = training.Generator(9)
    before = gen.state_dict()
    result = audit_native_call(gen.load_state_dict, defaultdict(factory, seed=1))
    assert isinstance(result.exception, TypeError), result.report()
    assert "default" in str(result.exception)
    assert calls == []
    assert gen.state_dict() == before


def test_generator_restore_refuses_a_mapping_subclass():
    class State(dict):
        pass

    gen = training.Generator(9)
    before = gen.state_dict()
    result = audit_native_call(gen.load_state_dict, State(seed=1, counter=0))
    assert isinstance(result.exception, TypeError), result.report()
    assert gen.state_dict() == before
