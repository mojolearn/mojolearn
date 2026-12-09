# SPDX-License-Identifier: Apache-2.0
"""The byte language model at the Python boundary (audit parity-tests E, chunk 2, 2026-12-09), as the old package's
tests held it (bindings/mojolearn/tests/test_byte_lm_checkpoint_binary.py, test_byte_lm_device_boundary.py,
test_byte_lm_host_context_contract.py, test_byte_lm_host_native_provider.py and
test_byte_lm_logits_pooled_output_admission.py at e8b04101e1^): the binary checkpoint's round trip word for word, the
device parameter, the caller's buffers copied at construction, fresh logits per call, ragged lengths, the loss bits,
resident and call-scoped sessions agreeing, a refused step leaving the state whole. The old frame audits
(audit_native_call), the binding handles (model._binding) and the pooled-store internals (_PooledLogits, _store) are
mechanisms of the old package and are not ported; the behaviours they guarded are.

The JSON codec's round trip is native (src/training/checks/byte_lm_codec_check.mojo); the trainer table is
src/checks/native_tests/byte_lm_entry.mojo.

Names used, all in python_capi/mojolearn_capi/_generated_estimators.py: SmallByteLanguageModelTrainer (train_step,
state_dict, export_state, export_checkpoint, export_checkpoint_binary, from_checkpoint, from_checkpoint_binary,
logits, run_metadata, close, step_, parameters_, device), LanguageModelTrainer and LanguageModelConfig (the aliases,
_generated_estimators.py:66811-66813), ByteLanguageModelConfig (n_total, n_tensors), LanguageModelInference
(parameters_sha256, logits, next_bytes, loss, loss_bits); vendor.

Expected values are the inputs themselves, literal bit patterns, or relations between two outputs (equal bytes, the
argmax of the returned logits).

PARALLEL PLAN: every test is independent (its own trainers, its own tmp_path): `pytest -n <cores>`.
"""
import hashlib
import struct

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml

SCHEDULE = {'corpus_sha256': '1' * 64, 'token_schedule_sha256': '2' * 64,
            'batch_offsets': [0, 32], 'planned_steps': 4}
#: the JSON envelope's bound and the binary header's (the old _byte_lm_checkpoint.HEADER_LIMIT: 1 MiB)
HEADER_LIMIT = 1024 * 1024
TWO_DEVICES = ml.vendor() != "cpu"
two_devices = pytest.mark.skipif(not TWO_DEVICES, reason="a CPU-only installation has one device")


def ids():
    return (np.arange(66, dtype=np.int32) % 256).reshape(2, 33)


def _small(**options):
    values = (np.random.default_rng(23).standard_normal(34944) * .02).astype(np.float32)
    return ml.SmallByteLanguageModelTrainer(values, data_schedule=dict(SCHEDULE), **options)


# ---------------------------------------------------------------- the binary checkpoint


def _large_shape():
    """A shape whose hex envelope exceeds 2 MiB (12 bytes per parameter in binary, 24 in the envelope)."""
    return ml.ByteLanguageModelConfig(batch=1, length=8, d_model=64, n_heads=4, n_kv=2, head_dim=16,
                                      intermediate=128, n_layers=2, vocab_size=512)


def _large_trainer():
    """Deliberately non-uniform parameters (an all-zero vector hides every single-cell corruption): an LCG."""
    shape = _large_shape()
    values = np.empty(shape.n_total, dtype=np.float32)
    state = 0x2545F491
    for index in range(shape.n_total):
        state = (1103515245 * state + 12345) & 0xFFFFFFFF
        values[index] = float(state % 2003) * 9.765625e-4 - 1.0
    return ml.SmallByteLanguageModelTrainer(values, data_schedule=SCHEDULE, shape=shape), shape


def _arrays(state):
    return {key: np.asarray(state[key]).tobytes() for key in ('parameters', 'm', 'v', 'flags')}


def _metadata(state):
    return {key: value for key, value in state.items() if key not in ('parameters', 'm', 'v', 'flags')}


def test_round_trip_is_byte_for_byte_at_a_shape_the_json_envelope_refuses(tmp_path):
    model, shape = _large_trainer()
    assert shape.n_total * 24 > 2 * 1024 * 1024, 'the shape must exceed the JSON bound'
    with pytest.raises(ValueError, match='2 MiB'):
        model.export_checkpoint(str(tmp_path / 'refused.json'))
    path = tmp_path / 'state.byte-lm.bin'
    digest = model.export_checkpoint_binary(str(path))
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    payload = 12 * shape.n_total + 4 * shape.n_tensors
    assert payload < path.stat().st_size <= payload + HEADER_LIMIT
    restored = ml.SmallByteLanguageModelTrainer.from_checkpoint_binary(str(path))
    before, after = model.state_dict(), restored.state_dict()
    assert _arrays(after) == _arrays(before)
    assert _metadata(after) == _metadata(before)


def test_the_moments_and_the_step_cursor_cross_the_file_not_just_the_parameters(tmp_path):
    model = ml.SmallByteLanguageModelTrainer(
        (np.random.default_rng(5).standard_normal(34944) * .02).astype(np.float32), data_schedule=SCHEDULE)
    model.train_step(ids())
    state = model.state_dict()
    assert state['completed_steps'] == 1
    assert any(np.asarray(state['m']).tobytes())
    assert any(np.asarray(state['v']).tobytes())
    path = tmp_path / 'after-one-step.bin'
    model.export_checkpoint_binary(str(path))
    after = ml.SmallByteLanguageModelTrainer.from_checkpoint_binary(str(path)).state_dict()
    for key in ('m', 'v', 'flags'):
        assert np.asarray(after[key]).tobytes() == np.asarray(state[key]).tobytes(), key
    assert after['completed_steps'] == after['next_batch_index'] == 1


HOSTILE_WORDS = (0x80000000, 0x00000001, 0x80000001, 0x00800000, 0x3F7FFFFF, 0xBF800000, 0x007FFFFF, 0x33D6BF95)


def test_hostile_float_bit_patterns_survive_the_file(tmp_path):
    values = np.zeros(34944, dtype=np.float32)
    values.view(np.uint32)[:8] = HOSTILE_WORDS
    model = ml.SmallByteLanguageModelTrainer(values, data_schedule=SCHEDULE)
    path = tmp_path / 'hostile.bin'
    model.export_checkpoint_binary(str(path))
    restored = ml.SmallByteLanguageModelTrainer.from_checkpoint_binary(str(path))
    saved = np.asarray(model.state_dict()['parameters']).tobytes()
    assert np.asarray(restored.state_dict()['parameters']).tobytes() == saved
    assert saved[:32] == struct.pack('<8I', *HOSTILE_WORDS)


def test_two_saves_of_one_state_are_identical_files(tmp_path):
    model = ml.SmallByteLanguageModelTrainer(np.zeros(34944, dtype=np.float32), data_schedule=SCHEDULE)
    first, second = tmp_path / 'a.bin', tmp_path / 'b.bin'
    assert model.export_checkpoint_binary(str(first)) == model.export_checkpoint_binary(str(second))
    assert first.read_bytes() == second.read_bytes()


# ---------------------------------------------------------------- device=


def test_default_device_is_none_and_trains():
    model = _small()
    assert model.device is None
    assert np.isfinite(model.train_step(ids())["loss"])


@pytest.mark.parametrize("value", ["CPU", "cuda", 0, True, b"cpu"])
def test_unknown_device_is_refused_at_construction(value):
    with pytest.raises(ValueError, match="device must be 'gpu', 'cpu' or None"):
        _small(device=value)


def test_unknown_device_is_refused_at_restore(tmp_path):
    path = tmp_path / "state.json"
    _small().export_checkpoint(str(path))
    with pytest.raises(ValueError, match="device must be 'gpu', 'cpu' or None"):
        ml.SmallByteLanguageModelTrainer.from_checkpoint(str(path), device="metal")
    assert ml.SmallByteLanguageModelTrainer.from_checkpoint(str(path)).device is None


def test_explicit_gpu_follows_the_installation():
    if TWO_DEVICES:
        assert _small(device="gpu").device == "gpu"
    else:
        with pytest.raises(ValueError, match="device='gpu' needs a GPU build"):
            _small(device="gpu")


def _cpu_reachable():
    try:
        _small(device="cpu")
    except ValueError:
        return False
    return True


def test_cpu_device_trains_and_reports_the_cpu_image():
    if not _cpu_reachable():
        pytest.skip("the CPU column is not loaded beside this GPU column")
    model = _small(device="cpu")
    assert model.device == "cpu"
    assert np.isfinite(model.train_step(ids())["loss"])
    assert model.run_metadata()["native_vendor"] == "cpu"


@two_devices
def test_default_device_reports_the_gpu_image():
    model = _small()
    model.train_step(ids())
    assert model.run_metadata()["native_vendor"] == ml.vendor()


@two_devices
def test_cpu_state_restores_on_the_cpu_device(tmp_path):
    if not _cpu_reachable():
        pytest.skip("the CPU column is not loaded beside this GPU column")
    model = _small(device="cpu")
    model.train_step(ids())
    path = tmp_path / "state.bin"
    model.export_checkpoint_binary(str(path))
    restored = ml.SmallByteLanguageModelTrainer.from_checkpoint_binary(str(path), device="cpu")
    assert restored.device == "cpu" and restored.step_ == 1
    assert restored.train_step(ids())["step"] == 2


# ---------------------------------------------------------------- owned inputs, fresh outputs


def _tiny_shape(batch=1):
    return ml.ByteLanguageModelConfig(batch=batch, length=4, d_model=32, n_heads=4, n_kv=2, head_dim=8,
                                      intermediate=64, n_layers=1, vocab_size=32)


@pytest.mark.parametrize('threaded', [False, True], ids=['serial', 'threaded'])
def test_inference_owned_parameters_and_fresh_logits(threaded):
    shape = _tiny_shape()
    source = np.zeros(shape.n_total, dtype='f4')
    expected = hashlib.sha256(source.tobytes()).hexdigest()
    model = ml.LanguageModelInference(source, shape=shape, threaded=threaded, threads=2)
    assert model.parameters_sha256() == expected
    source.fill(7)
    assert model.parameters_sha256() == expected
    tokens = np.array([[1, 3, 5, 7]], dtype='i4')
    first = model.logits(tokens)
    second = model.logits(tokens)
    assert first is not second
    for result in (first, second):
        values = np.asarray(result)
        assert values.shape == (1, 4, 32) and values.dtype == np.float32
        assert np.isfinite(values).all()
    assert np.asarray(first).tobytes() == np.asarray(second).tobytes()


def test_host_training_owns_its_parameters():
    shape = _tiny_shape()
    source = np.zeros(shape.n_total, dtype='f4')
    if not _cpu_reachable():
        pytest.skip("the CPU column is not loaded beside this GPU column")
    trainer = ml.LanguageModelTrainer(source, shape=shape, data_schedule={'test': 'host-context'},
                                      device='cpu', resident=False, step_result='full')
    source.fill(7)
    assert not np.asarray(trainer.parameters_).any()
    result = trainer.train_step(np.array([[1, 3, 5, 7, 9]], dtype='i4'))
    assert np.isfinite(float(result['loss']))
    assert trainer.step_ == 1
    state = trainer.export_state()
    for value in (trainer.parameters_, state['m'], state['v'], result['flat_gradients']):
        assert np.asarray(value).shape == (shape.n_total,)
        assert np.isfinite(np.asarray(value)).all()


def _parameters(shape, seed=91):
    return (np.random.default_rng(seed).standard_normal(shape.n_total) * .02).astype('f4')


def test_inference_ragged_lengths_next_bytes_and_loss_bits():
    shape = _tiny_shape()
    model = ml.LanguageModelInference(_parameters(shape), shape=shape, threaded=False, threads=1)
    tokens = np.array([[1, 3, 5, 7], [2, 4, 6, 8]], dtype='i4')
    full = np.asarray(model.logits(tokens))
    assert full.shape == (2, 4, shape.vocab_size)
    last = [int(np.argmax(full[r, -1])) for r in range(2)]
    assert list(model.next_bytes(tokens)) == last
    assert list(model.next_bytes(tokens, threaded=True, threads=1)) == last
    padded = tokens.copy()
    padded[0, 2:] = 999
    ragged = np.asarray(model.logits(padded, lengths=[np.int64(2), np.int64(4)]))
    assert ragged[0, :2].tobytes() == full[0, :2].tobytes()
    assert not ragged[0, 2:].any()
    assert ragged[1].tobytes() == full[1].tobytes()
    assert list(model.next_bytes(padded, lengths=[2, 4])) == [int(np.argmax(full[0, 1])), int(np.argmax(full[1, 3]))]
    # an int64, reversed (negative-stride) view is admitted
    fresh = np.asarray(model.logits(tokens[:, :2].astype('i8')[:, ::-1]))
    assert fresh.shape == (2, 2, shape.vocab_size)
    train = np.array([[1, 3, 5, 7, -100]], dtype='i4')
    bits = model.loss_bits(train)
    assert struct.pack('<f', model.loss(train)) == struct.pack('<I', int(bits))


@pytest.mark.parametrize('resident', [False, True])
def test_trainer_sessions_match_the_call_scoped_step_and_a_refused_step_changes_nothing(tmp_path, resident):
    shape = _tiny_shape()
    params = _parameters(shape)
    tokens = np.array([[1, 3, 5, 7, 9]], dtype='i4')
    trainer = ml.SmallByteLanguageModelTrainer(params, data_schedule={'corpus': 'host-provider-test'}, shape=shape,
                                               resident=resident)
    baseline = ml.SmallByteLanguageModelTrainer(params, data_schedule={'corpus': 'host-provider-test'}, shape=shape,
                                                resident=False, step_result='full')
    baseline_loss = baseline.train_step(tokens)['loss']
    reference = baseline.state_dict()
    actual = trainer.train_step(tokens)
    assert struct.pack('<f', actual['loss']) == struct.pack('<f', baseline_loss)
    state = trainer.state_dict()
    for name in ('parameters', 'm', 'v'):
        assert np.asarray(state[name]).tobytes() == np.asarray(reference[name]).tobytes(), name
    snapshot = tuple(np.asarray(state[k]).tobytes() for k in ('parameters', 'm', 'v'))
    invalid = tokens.copy()
    invalid[0, 0] = shape.vocab_size
    with pytest.raises(ValueError):
        trainer.train_step(invalid)
    after = trainer.state_dict()
    assert after['completed_steps'] == 1
    assert tuple(np.asarray(after[k]).tobytes() for k in ('parameters', 'm', 'v')) == snapshot
    assert np.asarray(trainer.logits(tokens[:, :-1])).shape == (1, 4, shape.vocab_size)
    path = tmp_path / 'cpu.json'
    trainer.export_checkpoint(str(path))
    restored = ml.SmallByteLanguageModelTrainer.from_checkpoint(str(path), resident=resident)
    assert np.asarray(restored.state_dict()['parameters']).tobytes() == snapshot[0]
    restored.close()
    trainer.close()


# ---------------------------------------------------------------- resident logits


def _resident():
    shape = ml.LanguageModelConfig(batch=2, length=4, d_model=32, n_heads=4, n_kv=2, head_dim=8, intermediate=64,
                                   n_layers=1, vocab_size=32)
    return ml.LanguageModelTrainer(_parameters(shape, seed=7), shape=shape, resident=True, step_result='lean',
                                   data_schedule={'batch_size': 2})


def test_resident_logits_return_a_float32_array_and_repeat():
    model = _resident()
    tokens = np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=np.int32)
    first = np.asarray(model.logits(tokens))
    assert first.shape == (2, 4, 32) and first.dtype == np.float32
    values = first.copy()
    assert np.isfinite(values).all()
    del first
    assert np.asarray(model.logits(tokens)).tobytes() == values.tobytes()
    model.close()


def test_resident_logits_hold_only_computed_bytes_while_earlier_results_are_held():
    """Freed blocks of the output's size are refilled with 0xFF (NaN patterns) between calls while the previous
    result is held: every later result still equals the first, byte for byte (no unfilled storage leaks out)."""
    model = _resident()
    tokens = np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=np.int32)
    first = model.logits(tokens)
    want = np.asarray(first).tobytes()
    held = first
    for _ in range(3):
        junk = [bytearray(b'\xff' * len(want)) for _ in range(4)]
        del junk
        got = model.logits(tokens)
        assert np.asarray(got).shape == (2, 4, 32)
        assert np.asarray(got).tobytes() == want
        held = got
    del first, held
    assert np.asarray(model.logits(tokens)).tobytes() == want
    model.close()
