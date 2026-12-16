# SPDX-License-Identifier: Apache-2.0
# oracle-invariant: mojolearn.ParallelByteLanguageModelTrainer
"""ParallelByteLanguageModelTrainer through the shipped adapter over the C library: every admitted shard layout,
the corpus-fed step and the device's refusal of a non-finite gradient commit (or refuse) exactly what the plain
contiguous `train_step` does.

Moved from the old package's tests (bindings/mojolearn/tests/test_parallel_byte_borrowed_inputs.py, last held at
838ad63a2e) by lane leftovers-tools, 2026-12-09: the three invariants old-python-core r4 F left uncovered
(tools/oracle/invariant_checks.tsv, ParallelByteLanguageModelTrainer). The old tests built their state from the old
package's private fixture and corpus helpers; here the state is the C smoke's light LanguageModelTrainer
(capi/tests/smoke_p3lm2.h lm2_config / lm2_trainer: the same shape and the same cycled parameters) and the corpus a
token directory written to the manifest form the core reads (tokenizer/lm_corpus_prepare_run.mojo
tokens_manifest_read / _payload / _range). The construction refusals and the two-shard step / checkpoint are the C
smoke's (smoke_p1c2.h); the cooperative replay is byte_lm_parallel_byte_native.mojo's.

The cooperative session lives in the GPU library (the CPU library refuses it by design, smoke_p1c2.h): on a CPU
column every test here skips and says so. One device, a tiny model, no timing. Independent tests, no shared state
(pytest -n <cores>).
"""
import hashlib
import json

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

pytestmark = pytest.mark.skipif(ml.column()["device"] != "gpu",
                                reason="the cooperative byte-LM session lives in the GPU library; the CPU library "
                                       "refuses it by design")

#: the light shape of capi/tests/smoke_p3lm2.h (LM2_B, LM2_L, LM2_V, LM2_N)
B, L, V, N = 1, 4, 8, 168
CYCLE = np.array([0.125, -0.0625, 0.03125, -0.25, 0.1875, -0.125, 0.0625, -0.03125], np.float32)
#: two logical shards of int32[B, L + 1] ids
SHARDS = np.array([[[0, 1, 2, 3, 4]], [[4, 3, 2, 1, 0]]], np.int32)
FIELDS = ("_parameters", "_m", "_v", "_flags")
TOKENS_SCHEMA = "mojolearn.byte-lm.tokens.v1"
VOCABULARY_SCHEMA = "mojolearn.bpe-vocabulary.v1"


def _make():
    shape = ml.ByteLanguageModelConfig(batch=B, length=L, d_model=4, n_heads=2, n_kv=1, head_dim=2, intermediate=4,
                                       n_layers=1, vocab_size=V)
    state = ml.SmallByteLanguageModelTrainer(np.resize(CYCLE, N), data_schedule='{"corpus": "mojolearn-smoke"}',
                                             shape=shape)
    return ml.ParallelByteLanguageModelTrainer(state, devices=[0], logical_shards=2, pool_optimizer=False)


def _raw(owner):
    return int(owner.step_), [np.asarray(getattr(owner, f)).tobytes() for f in FIELDS]


def _losses(result):
    # train_step / train_step_from return (losses, completed_steps, logical_shards, reduction): a tuple
    return np.asarray(result[0]).tobytes()


def _batches(tmp_path, count=64):
    # ids 0..4 only (the light vocabulary is 8); the manifest pins the token file's bytes and sha256
    directory = tmp_path / "tokens"
    directory.mkdir(parents=True)
    payload = np.array([i % 5 for i in range(count)], "<i4").tobytes()
    (directory / "tokens.i32").write_bytes(payload)
    manifest = dict(schema=TOKENS_SCHEMA, source=dict(sha256="c" * 64),
                    vocabulary=dict(schema=VOCABULARY_SCHEMA, sha256="v" * 64, n_vocab=V),
                    sha256=hashlib.sha256(payload).hexdigest(), bytes=len(payload), tokens=count,
                    train_range=[3, count - 2])
    (directory / "manifest.json").write_text(json.dumps(manifest) + "\n")
    return ml.TokenBatches(str(directory), B, L)


# (Moved, 2026-12-16: test_strided_shards_commit_the_bits_of_contiguous_shards and
# test_each_layout_commits_the_bits_of_its_contiguous_copy [fortran, shared] are the C program's member case
# member_cases_old_python.json py_parallel_byte_every_shard_layout_commits_the_bits_of_its_contiguous_copy (the case
# runner's strides word); [readonly] and the strided descriptor are the Python adapter's, test_stub_forms.py
# test_every_array_is_one_descriptor_of_the_callers_memory; test_a_nonfinite_gradient_is_refused_without_committing is
# py_parallel_byte_a_nonfinite_gradient_is_refused_without_committing. This file keeps the one row no case can state:
# shards stacked from two earlier answers, TokenBatches.ids of two steps.)


def test_train_step_from_a_corpus_commits_the_bits_of_train_step_on_its_ids(tmp_path):
    batches = _batches(tmp_path)
    reference, owner = _make(), _make()
    try:
        for steps in ([0, 1], [5, 3]):
            expected = reference.train_step(np.stack([np.asarray(batches.ids(s)) for s in steps]).astype(np.int32))
            got = owner.train_step_from(batches, steps)
            assert _losses(got) == _losses(expected)
            assert _raw(owner) == _raw(reference)
    finally:
        reference.close()
        owner.close()
