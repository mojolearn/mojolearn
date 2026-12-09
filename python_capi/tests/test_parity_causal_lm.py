# SPDX-License-Identifier: Apache-2.0
"""Two or four threads generating on ONE CausalLM: every caller completes with the output of the same call made alone.
What the old package's bindings/mojolearn/tests/test_causal_lease_two_threads.py (last at e8b04101e1^) checked at the
Python boundary and no current file did (audit parity-tests E, chunk 1). The model keeps one set of resident sessions
and one lease on them (src/transformer/causal_owner.mojo `causal_lease_*`; the take itself is the native check
src/checks/native_tests/causal_owner.mojo `test_lease`): a caller that finds the lease held runs on private sessions,
so two holders never share a cache. Checked for generate (resident on a GPU column), a sampled generate with a seed,
a stream read and forward on a fresh state; after parameters() (an exposed model: private sessions only); and after
load_state_dict(state_dict()) (the kept sessions go with the replaced weights, the answer stays).

The model is the tiny llama of src/checks/native_tests/causal_lm_core_check.mojo (hidden 8, two heads, one layer,
vocabulary 260; the planner's plan for its config; weights ((k * 7 + t * 3) % 13 - 6) / 16, norms 1). Bounded rounds;
not a performance measurement. PARALLEL PLAN: the cases are independent (`pytest -n <cores>`); each case starts its
own 2 or 4 caller threads, which is the subject."""
import json
import threading

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

GPU_COLUMN = ml.column()["device"] != "cpu"
ROUNDS = 50
TOKENS = 5
_D, _V = 8, 260
_CONFIG = json.dumps({"model_type": "llama", "hidden_size": 8, "num_attention_heads": 2, "num_key_value_heads": 2,
                      "intermediate_size": 16, "num_hidden_layers": 1, "vocab_size": 260, "rms_norm_eps": 1e-06,
                      "max_position_embeddings": 64, "tie_word_embeddings": False})
PROMPTS = [np.array([[1, 3], [2, 4]], dtype="i4"), np.array([[5, 7], [6, 8]], dtype="i4"),
           np.array([[9, 2], [3, 1]], dtype="i4"), np.array([[4, 4], [7, 5]], dtype="i4")]


def _shape(name):
    if name in ("model.embed_tokens.weight", "lm_head.weight"):
        return (_V, _D)
    if name.endswith("layernorm.weight") or name == "model.norm.weight":
        return (_D,)
    if name.endswith("gate_proj.weight") or name.endswith("up_proj.weight"):
        return (16, _D)
    if name.endswith("down_proj.weight"):
        return (_D, 16)
    return (_D, _D)


def _names(plan):
    names = plan.checkpoint_names()
    if isinstance(names, (bytes, bytearray)):
        return [n.decode("utf-8") for n in bytes(names).split(b"\0") if n]
    return [str(n) for n in names]


def _model():
    plan = ml.models.plan_for(_CONFIG)
    weights = {}
    for t, name in enumerate(_names(plan)):
        shape = _shape(name)
        n = int(np.prod(shape))
        if len(shape) == 1:
            weights[name] = np.ones(shape, dtype=np.float32)
        else:
            weights[name] = np.array([((k * 7 + t * 3) % 13 - 6) / 16.0 for k in range(n)],
                                     dtype=np.float32).reshape(shape)
    return ml.CausalLM(plan, weights)


def _generate(model, index):
    return np.asarray(model.generate(PROMPTS[index], TOKENS, resident=GPU_COLUMN)).copy()


def _sampled(model, index):
    return np.asarray(model.generate(PROMPTS[index], TOKENS, greedy=False, seed=123 + index, top_k=4)).copy()


def _read(model, index):
    return np.asarray(model.stream(PROMPTS[index], TOKENS).read(TOKENS)).copy()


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
        thread.join(timeout=300)
        assert not thread.is_alive(), "a caller did not finish within 300 s"
    return results, errors


CALLS = [_generate, _sampled, _read, _forward]


@pytest.mark.parametrize("callers", [2, 4])
@pytest.mark.parametrize("call", CALLS, ids=["generate", "sampled-generate", "stream-read", "forward"])
def test_every_concurrent_caller_completes_with_its_single_thread_output(call, callers):
    model = _model()
    references = [call(model, index) for index in range(callers)]
    for _ in range(ROUNDS):
        results, errors = _round(call, model, callers)
        assert errors == [None] * callers, [str(error) for error in errors]
        for index in range(callers):
            assert results[index].tobytes() == references[index].tobytes(), index
    for index in range(callers):
        assert call(model, index).tobytes() == references[index].tobytes()


def test_an_exposed_model_runs_both_callers_with_their_outputs():
    model = _model()
    references = [_generate(model, index) for index in range(2)]
    assert model.parameters()
    for _ in range(ROUNDS):
        results, errors = _round(_generate, model, 2)
        assert errors == [None, None], [str(error) for error in errors]
        for index in range(2):
            assert results[index].tobytes() == references[index].tobytes()


def test_load_state_dict_keeps_the_answer():
    model = _model()
    reference = _generate(model, 0)
    model.load_state_dict(model.state_dict())
    assert _generate(model, 0).tobytes() == reference.tobytes()
