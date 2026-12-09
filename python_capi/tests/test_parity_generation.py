# SPDX-License-Identifier: Apache-2.0
"""CausalLM generation at the Python boundary: what the old package's bindings/mojolearn/tests/
test_generation_engine_admission.py, test_generation_metadata_snapshot.py and test_generation_route_controls.py (last
at e8b04101e1^) checked there and no current file did (audit parity-tests E, chunk 8): forward fills the state's
positions and a stream counts its tokens (info()); a stream read in pieces gives generate's ids, its state_dict pickles
and resumes to the same ids, and info() says usable; a stream keeps its model after the caller drops it; a second
stream does not overwrite the tokens the first returned; a sampled checkpoint carries the core's sampling policy
(src/transformer/causal_lm_core.mojo CAUSAL_SAMPLING_POLICY_V2) and resumes to the uninterrupted ids. The native
check src/checks/native_tests/causal_lm_core_check.mojo holds the same properties on the core's types.

The model is the tiny llama of causal_lm_core_check.mojo (hidden 8, two heads, one layer, vocabulary 260; the
planner's plan for its config; weights ((k * 7 + t * 3) % 13 - 6) / 16, norms 1), built here as
test_parity_causal_lm.py builds it. The old files' private-owner probes (_head, block._w, _native_public_busy,
_resident_busy) and build-define route traces are gone with the old package (audit report chunk8-REPORT.tsv).
PARALLEL PLAN: every test is independent and builds its own model (`pytest -n <cores>`)."""
import gc
import json
import pickle

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

_D, _V = 8, 260
_CONFIG = json.dumps({"model_type": "llama", "hidden_size": 8, "num_attention_heads": 2, "num_key_value_heads": 2,
                      "intermediate_size": 16, "num_hidden_layers": 1, "vocab_size": 260, "rms_norm_eps": 1e-06,
                      "max_position_embeddings": 64, "tie_word_embeddings": False})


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


def test_forward_fills_the_state_and_a_stream_counts_its_tokens():
    model = _model()
    prompt = np.array([[1, 3]], dtype="i4")
    state = model.allocate_state(1, 5)
    model.forward(prompt, state)
    assert state.positions == 2
    model.step(np.ones((1,), dtype="i4"), state)
    assert state.positions == 3
    stream = model.stream(prompt, 2)
    assert np.asarray(stream.read(2)).shape == (1, 2)
    assert stream.info()["generated_tokens"] == 2


def test_stream_reads_equal_generate_and_a_pickled_checkpoint_resumes():
    model = _model()
    prompt = np.array([[1, 3], [2, 4]], dtype="i4")
    options = dict(greedy=False, seed=17, top_k=5)
    whole = np.asarray(model.generate(prompt, 5, **options))[:, 2:]
    stream = model.stream(prompt, 5, **options)
    first = np.asarray(stream.read(2)).copy()
    saved = pickle.loads(pickle.dumps(stream.state_dict()))
    rest = np.asarray(stream.read(3)).copy()
    resumed = np.asarray(model.resume_generation(saved).read(3))
    assert np.array_equal(rest, resumed)
    assert np.array_equal(np.concatenate((first, rest), axis=1), whole)
    assert stream.info()["usable"] is True
    assert stream.info()["generated_tokens"] == 5


def test_stream_keeps_its_model_after_the_caller_releases_it():
    model = _model()
    prompt = np.array([[1, 3]], dtype="i4")
    expected = np.asarray(model.generate(prompt, 4))[:, 2:].copy()
    stream = model.stream(prompt, 4)
    del model, prompt
    gc.collect()
    assert np.array_equal(np.asarray(stream.read(4)), expected)


@pytest.mark.parametrize("greedy", [True, False])
def test_a_second_stream_does_not_overwrite_the_first_streams_tokens(greedy):
    model = _model()
    prompt = np.array([[33, 34], [35, 36]], dtype="i4")
    options = {} if greedy else dict(greedy=False, seed=123, top_k=4)
    stream = model.stream(prompt, 4, **options)
    output = np.asarray(stream.read(4))
    saved = output.copy()
    assert stream.info()["generated_tokens"] == 4
    another = model.stream(prompt, 4, **options)
    assert np.array_equal(np.asarray(another.read(4)), saved)
    assert np.array_equal(output, saved)


def test_checkpoint_sampling_policy_and_resume():
    model = _model()
    prompt = np.array([[1, 3], [2, 4]], dtype="i4")
    options = dict(greedy=False, seed=41, temperature=0.8, top_k=17, top_p=0.83)
    expected = np.asarray(model.stream(prompt, 6, **options).read(6)).copy()
    stream = model.stream(prompt, 6, **options)
    prefix = np.asarray(stream.read(2))
    saved_prefix = prefix.copy()
    checkpoint = stream.state_dict()
    assert checkpoint["sampling_policy"] == "mojolearn.sampling.fp32-compensated.v1"
    tail = np.asarray(model.resume_generation(checkpoint).read(4)).copy()
    assert np.array_equal(np.concatenate((prefix, tail), axis=1), expected)
    assert np.array_equal(prefix, saved_prefix)
