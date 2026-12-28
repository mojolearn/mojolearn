# SPDX-License-Identifier: Apache-2.0
"""Two or four threads calling ONE CausalLM model (lanes causal-lease, causal-doors; moved onto mojolearn_capi by lane
old-python-core r3 PF): every concurrent caller completes with the output of the same call made alone, for the same
seed; none is refused. A session shared by two callers at once would mix their caches and change their tokens.

The model is the tiny llama checkpoint the test writes (_causal_checkpoint.py), loaded on this library's column. The
old file also read the old package's private lease words (`_resident_busy`, `_resident_sessions`,
`_parameters_exposed`); the core serves no such observable (transformer/causal_member.mojo holds each model's state
under its slot lock; core/schema/lm_causal.json names no lease attribute or method), so only the behaviour through the
public API is checked here. The take itself (never two holders inside) is checked natively,
checks/native_tests/causal_owner.mojo. Bounded fixtures; not a performance measurement.
"""
import threading

import numpy as np
import pytest

from _causal_checkpoint import write_family
from _proving import mojolearn

ROUNDS = 200
# One prompt per caller: callers that shared a session would show the other's tokens.
PROMPTS = [
    np.array([[1, 3], [2, 4]], dtype="i4"),
    np.array([[5, 7], [6, 8]], dtype="i4"),
    np.array([[9, 2], [3, 1]], dtype="i4"),
    np.array([[4, 4], [7, 5]], dtype="i4"),
]
TOKENS = 5


def _model(tmp_path):
    return mojolearn.CausalLM.load(write_family(str(tmp_path), "llama"))


def _generate(model, index):
    return np.asarray(model.generate(PROMPTS[index], TOKENS, resident=True)).copy()


def _read(model, index):
    return np.asarray(model.stream(PROMPTS[index], TOKENS).read(TOKENS)).copy()


def _sampled_read(model, index):
    stream = model.stream(PROMPTS[index], TOKENS, do_sample=True, seed=123 + index, top_k=4)
    return np.asarray(stream.read(TOKENS)).copy()


def _forward(model, index):
    prompt = PROMPTS[index]
    state = model.allocate_state(prompt.shape[0], prompt.shape[1] + TOKENS)
    return np.asarray(model.forward(prompt, state)).copy()


def _round(call, model, callers):
    start = threading.Barrier(callers)
    results = [None] * callers
    errors = [None] * callers

    def run(index):
        start.wait()
        try:
            results[index] = call(model, index)
        except Exception as error:  # reported by the assertion below
            errors[index] = error

    threads = [threading.Thread(target=run, args=(index,)) for index in range(callers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return results, errors


@pytest.mark.parametrize("callers", [2, 4])
@pytest.mark.parametrize("call", [_generate, _read, _sampled_read, _forward],
                         ids=["generate", "stream-read", "sampled-read", "forward"])
def test_every_concurrent_caller_completes_with_its_single_thread_output(tmp_path, call, callers):
    model = _model(tmp_path)
    references = [call(model, index) for index in range(callers)]
    for _ in range(ROUNDS):
        results, errors = _round(call, model, callers)
        assert errors == [None] * callers, [str(error) for error in errors]
        for index in range(callers):
            np.testing.assert_array_equal(results[index], references[index])
    # The model answers as before, alone.
    for index in range(callers):
        np.testing.assert_array_equal(call(model, index), references[index])


def test_callers_after_a_parameters_read_complete_with_their_outputs(tmp_path):
    # The old package marked a model "exposed" after parameters() and ran its callers on private sessions; the C
    # library hands copies, so a read changes nothing: the callers still complete with their single-thread outputs.
    model = _model(tmp_path)
    references = [_generate(model, index) for index in range(2)]
    assert list(model.parameters())
    for _ in range(ROUNDS):
        results, errors = _round(_generate, model, 2)
        assert errors == [None, None], [str(error) for error in errors]
        for index in range(2):
            np.testing.assert_array_equal(results[index], references[index])


def test_load_state_dict_of_its_own_weights_keeps_the_output(tmp_path):
    # A model that is not generating loads its own weights back; the next call gives the same tokens.
    model = _model(tmp_path)
    reference = _generate(model, 0)
    model.load_state_dict(model.state_dict())
    np.testing.assert_array_equal(_generate(model, 0), reference)
