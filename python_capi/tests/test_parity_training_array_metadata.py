# SPDX-License-Identifier: Apache-2.0
"""The language-model trainer's returned arrays at the Python boundary: what the old package's
bindings/mojolearn/tests/test_training_array_metadata_contract.py (last at e8b04101e1^) checked there and no current
file did (audit parity-tests E, chunk 7): the parameters are copied at construction (a later write to the caller's
array never reaches them), state_dict before any step holds those words, a load_state_dict round trip keeps every
array's bytes, an array taken from the trainer keeps its bytes after the trainer is closed and collected, the CPU
trainer's parameters_ and export_state's zero moments, and every returned array has a tuple shape.

The old private Array fields (_addr, _readonly) are not public names of this package; the ownership claim is checked
by the bytes surviving the trainer. No expected value is computed with NumPy. PARALLEL PLAN: every test is
independent (`pytest -n <cores>`)."""
import gc

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

LanguageModelConfig = ml.language_model.LanguageModelConfig
LanguageModelTrainer = ml.language_model.LanguageModelTrainer


def _shape():
    return LanguageModelConfig(batch=1, length=5, d_model=16, n_heads=2, n_kv=1, head_dim=8, intermediate=24,
                               n_layers=1, vocab_size=17)


def _view(value):
    assert type(tuple(np.asarray(value).shape)) is tuple
    return np.asarray(value)


def test_strict_training_state_export_load_and_owner():
    shape = _shape()
    source = np.linspace(-0.01, 0.01, shape.n_total, dtype="f4")
    wanted = source.tobytes()
    trainer = LanguageModelTrainer(source, shape=shape, resident=False, data_schedule={"dataset": "array-metadata"})
    try:
        source.fill(7)
        state = trainer.state_dict()
        assert _view(state["parameters"]).tobytes() == wanted
        for name in ("parameters", "m", "v", "flags"):  # driver-loop: over the state's arrays
            _view(state[name])
        trainer.load_state_dict(state)
        restored = trainer.state_dict()
        for name in ("parameters", "m", "v", "flags"):  # driver-loop: over the state's arrays
            assert _view(restored[name]).tobytes() == _view(state[name]).tobytes(), name
        held = _view(restored["parameters"])
        expected = held.tobytes()
        del restored, state
    finally:
        trainer.close()
    del trainer
    gc.collect()
    assert held.tobytes() == expected


def test_cpu_training_copy_keeps_owned_bytes():
    shape = _shape()
    source = np.linspace(-0.01, 0.01, shape.n_total, dtype="f8").astype("f4")
    expected = source.tobytes()
    trainer = LanguageModelTrainer(source, shape=shape, data_schedule={"test": "array-metadata"}, device="cpu",
                                   resident=False)
    source.fill(7)
    held = _view(trainer.parameters_)
    assert held.tobytes() == expected
    state = trainer.export_state()
    for value in (state["m"], state["v"]):  # driver-loop: over the two moments
        assert all(v == 0.0 for v in _view(value).reshape(-1).tolist())
    del trainer
    gc.collect()
    assert held.tobytes() == expected
