# SPDX-License-Identifier: Apache-2.0
"""mojolearn.models, the generation stream and the captured program's options at the Python boundary (audit
parity-tests E, chunk 4): what the old package's test_model_exception_ownership.py, test_model_native_lifetime.py and
test_models_coverage.py (git e8b04101e1^:bindings/mojolearn/tests/) asserted at the API, on the package under test.

The checkpoints are written here by hand in the safetensors layout (an 8-byte little-endian header length, the JSON
header, the data section): a one-layer llama of the shape src/checks/native_tests/causal_lm_core_check.mojo uses
(hidden 8, two heads, intermediate 16, vocabulary 260), every weight zero and every norm weight one. Every expected
value is a literal or a refusal's words; the Huber loss of the first epoch is hand-computed (the weights start at
zero, so the residuals are the targets).

PARALLEL PLAN: every test is independent (its own files under pytest's tmp_path, its own states): `pytest -n <cores>`.
"""
import array
import gc
import json
import math
import struct
import sys

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402
from mojolearn_capi import _generated_estimators as gen  # noqa: E402

UnsupportedModel = ml.UnsupportedModel

V, D, F = 260, 8, 16


def llama_config(vocab=V):
    return {"model_type": "llama", "hidden_size": D, "num_attention_heads": 2, "num_key_value_heads": 2,
            "intermediate_size": F, "num_hidden_layers": 1, "vocab_size": vocab, "rms_norm_eps": 1e-06,
            "max_position_embeddings": 64, "tie_word_embeddings": False}


def llama_shapes():
    p = "model.layers.0."
    return {"model.embed_tokens.weight": (V, D), p + "input_layernorm.weight": (D,),
            p + "self_attn.q_proj.weight": (D, D), p + "self_attn.k_proj.weight": (D, D),
            p + "self_attn.v_proj.weight": (D, D), p + "self_attn.o_proj.weight": (D, D),
            p + "post_attention_layernorm.weight": (D,), p + "mlp.gate_proj.weight": (F, D),
            p + "mlp.up_proj.weight": (F, D), p + "mlp.down_proj.weight": (D, F),
            "model.norm.weight": (D,), "lm_head.weight": (V, D)}


def write_safetensors(path, tensors):
    """tensors: name -> (dtype word, shape, raw bytes), written in the safetensors layout."""
    header, data, offset = {}, b"", 0
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + len(raw)]}
        data += raw
        offset += len(raw)
    text = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text)) + text + data)


def f32_bytes(shape, fill):
    n = 1
    for s in shape:
        n *= s
    return array.array("f", [fill] * n).tobytes()


def write_llama(root, *, drop=None, vocab=V):
    tensors = {}
    for name, shape in llama_shapes().items():
        if name == drop:
            continue
        tensors[name] = ("F32", shape, f32_bytes(shape, 1.0 if len(shape) == 1 else 0.0))
    write_safetensors(root / "model.safetensors", tensors)
    (root / "config.json").write_text(json.dumps(llama_config(vocab)))
    return root


# ---- test_model_exception_ownership: the refusal class survives repeated refusals


def _refusal_case(case, tmp_path):
    if case == "plan":
        return (lambda: ml.models.plan_for(json.dumps({"model_type": "unknown"}))), "unknown"
    if case == "config":
        cfg = gen.HFConfig({})
        return (lambda: cfg.model_type), "model_type"
    if case == "missing_tensor":
        name = "model.layers.0.mlp.up_proj.weight"
        root = write_llama(tmp_path, drop=name)
        return (lambda: gen.CausalLM.load(str(root), device="cpu")), name
    root = write_llama(tmp_path, vocab=65)
    return (lambda: gen.CausalLM.load(str(root), device="cpu")), "vocab_size=65"


@pytest.mark.parametrize("case", ["plan", "config", "missing_tensor", "bad_vocab"])
def test_unsupported_model_refusal_keeps_its_class_and_reference_count(tmp_path, case):
    operation, fragment = _refusal_case(case, tmp_path)
    gc.collect()
    before = sys.getrefcount(UnsupportedModel)
    for _ in range(8):
        with pytest.raises(UnsupportedModel) as info:
            operation()
        assert fragment in str(info.value)
        del info
        gc.collect()
        assert sys.getrefcount(UnsupportedModel) == before


# ---- test_model_native_lifetime: a dropped model and its state free their core states


def test_dropped_causal_lm_and_state_are_freed(tmp_path):
    root = write_llama(tmp_path)

    def allocate_and_drop():
        model = gen.CausalLM.load(str(root), device="cpu", numeric_profile="fp32_v1")
        state = model.allocate_state(1, 4)
        output = model.forward(np.array([[1, 2]], dtype="i4"), state)
        assert np.asarray(output).shape[-1] == V
        return [obj._finalizer for obj in (model, state) if getattr(obj, "_finalizer", None) is not None]

    finalizers = allocate_and_drop()
    gc.collect()
    assert finalizers and [f for f in finalizers if f.alive] == []


# ---- test_models_coverage


@pytest.fixture
def small_checkpoint(tmp_path):
    write_safetensors(tmp_path / "model.safetensors",
                      {"w": ("F32", (2, 3), array.array("f", range(6)).tobytes()),
                       "b": ("BF16", (2,), array.array("H", [0x3F80, 0x4000]).tobytes())})
    return tmp_path


def test_safetensors_file_info_close_twice_reopen_and_refusals(small_checkpoint):
    file = ml.models.SafetensorsFile(str(small_checkpoint / "model.safetensors"))
    info = file.info("w")
    assert (info.name, info.dtype, tuple(info.shape), int(info.size), int(info.nbytes)) == ("w", "F32", (2, 3), 6, 24)
    assert int(file.info("b").nbytes) == 4 and int(file.info("b").size) == 2
    first = np.asarray(file.read("w")).copy()
    assert file.close() is None
    assert file.close() is None  # closing twice is a no-op
    reopened = ml.models.SafetensorsFile(str(small_checkpoint / "model.safetensors"))
    np.testing.assert_array_equal(np.asarray(reopened.read("w")), first)
    with pytest.raises(KeyError, match="safetensors holds no tensor missing"):
        reopened.info("missing")
    with pytest.raises(ValueError, match="bf16 must be widen or bits"):
        reopened.read("b", bf16="round")


def test_checkpoint_info_close_and_refusals(small_checkpoint):
    ck = ml.models.Checkpoint.open(str(small_checkpoint))
    info = ck.info("w")
    assert (tuple(info.shape), int(info.nbytes), int(info.size)) == ((2, 3), 24, 6)
    np.testing.assert_array_equal(np.asarray(ck.read("w")).reshape(2, 3),
                                  np.array([[0, 1, 2], [3, 4, 5]], dtype=np.float32))
    with pytest.raises(KeyError, match="checkpoint holds no tensor missing"):
        ck.info("missing")
    assert ck.close() is None
    with pytest.raises(FileNotFoundError, match="checkpoint path does not exist"):
        ml.models.Checkpoint.open(str(small_checkpoint / "absent"))


def test_tensor_info_size_and_nbytes():
    info = gen.TensorInfo("w", "F32", (2, 3), 8, 32, "model.safetensors")
    assert (int(info.size), int(info.nbytes), tuple(info.shape)) == (6, 24, (2, 3))
    scalar = gen.TensorInfo("s", "I64", (), 0, 8, "model.safetensors")
    assert (int(scalar.size), int(scalar.nbytes)) == (1, 8)


@pytest.mark.parametrize("fields,error,match", [
    ((5, "F32", (2, 3), 0, 24, "f"), TypeError, "name"),
    (("w", "F32", (-2, 3), 0, 24, "f"), ValueError, "non-negative dimensions"),
    (("w", "F32", (2, 3), 24, 0, "f"), ValueError, r"0 <= begin <= end"),
    (("w", "F32", (2, 3), 0, 20, "f"), ValueError, "bytes differ from dtype/shape"),
])
def test_tensor_info_refuses_what_the_header_parser_refuses(fields, error, match):
    with pytest.raises(error, match=match):
        gen.TensorInfo(*fields)


def test_pattern_name_names_every_known_spelling_and_is_total():
    patterns = ml.models.PATTERNS
    for name, spellings in patterns.items():
        assert [ml.models.tokenizer.pattern_name(s) for s in spellings] == [name] * len(spellings)
    for unknown in (r"\w+", "", 5, b"\\s+", None):
        assert ml.models.tokenizer.pattern_name(unknown) is None


def test_generation_stream_read_keyword_info_and_refusals(tmp_path):
    model = gen.CausalLM.load(str(write_llama(tmp_path)), device="cpu", numeric_profile="fp32_v1")
    stream = model.stream(np.array([[33], [34]], dtype="i4"), 4)
    assert np.asarray(stream.read(max_tokens=2)).shape == (2, 2)
    assert stream.info()["generated_tokens"] == 2
    for bad in (0, -1):
        with pytest.raises(Exception, match="read count must be positive"):  # the core's "generation:" words
            stream.read(max_tokens=bad)
    for bad in ("2", True, 1.5):
        with pytest.raises(TypeError, match="max_tokens must be an integer"):
            stream.read(max_tokens=bad)
    assert np.asarray(stream.read(np.int64(5))).shape == (2, 2)
    assert stream.info()["done"] is True
    with pytest.raises(ValueError, match="unsupported checkpoint schema"):
        model.resume_generation({"schema": "not-a-stream"})


def test_parallel_causal_lm_refuses_after_close(tmp_path):
    if ml.vendor() == "cpu":
        pytest.skip("ParallelCausalLM places layers on GPUs; a CPU-only installation has none")
    split = gen.ParallelCausalLM.load(str(write_llama(tmp_path)), layer_devices=[0], numeric_profile="fp32_v1")
    try:
        params = dict(split.named_parameters())
        assert params and all(np.asarray(v).size for v in params.values())
    finally:
        split.close()
    with pytest.raises((RuntimeError, ValueError), match="closed"):
        split.parameters()


# the Huber loss of the first epoch, by hand: the weights start at zero, so the residuals are the targets
# y = X @ [1, -2, 0.5] over rows [1,0,0], [0,1,0], [0,0,1], [0,0,0] (four times): |r| = 1, 2, 0.5, 0;
# delta 0.5: 0.5 * (1 - 0.25) = 0.375, 0.5 * (2 - 0.25) = 0.875, 0.5 * 0.5 ** 2 = 0.125, 0; mean 1.375 / 4
HUBER_FIRST_EPOCH = 0.34375


def test_program_fit_huber_delta_and_refusal():
    X = np.tile(np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]], np.float32), (4, 1))
    y = (X @ np.array([[1.0], [-2.0], [0.5]], np.float32)).astype(np.float32)
    s = ml.ops.Session()
    try:
        x, w = s.tensor(X), s.tensor(np.zeros((3, 1), np.float32), requires_grad=True)
        program = s.capture([x], [s.matmul(x, w)])
        opt = s.optimizer("sgd", lr=0.05)
        fitted = program.fit(X, y, optimizer=opt, loss="huber", huber_delta=0.5, epochs=2, batch_size=16,
                             shuffle=False)
        assert fitted is program and len(program.loss_curve_) == 2
        assert math.isclose(float(program.loss_curve_[0]), HUBER_FIRST_EPOCH, rel_tol=1e-5)
        assert float(program.loss_curve_[1]) < float(program.loss_curve_[0])
        for bad in (0.0, -1.0, float("nan")):
            with pytest.raises(Exception, match="Huber delta must be positive"):
                program.fit(X, y, optimizer=opt, loss="huber", huber_delta=bad, epochs=1)
    finally:
        s.close()


def test_program_run_dynamic_optimize_and_profile():
    a = np.arange(6, dtype=np.float32).reshape(2, 3) - 2
    # relu(a * a) by hand: a = [[-2, -1, 0], [1, 2, 3]]
    expected = np.array([[4, 1, 0], [1, 4, 9]], dtype=np.float32)
    s = ml.ops.Session()
    try:
        x = s.tensor(np.ones((2, 3), np.float32))
        program = s.capture([x], [s.relu(s.mul(x, x))])
        np.testing.assert_array_equal(np.asarray(program.run_dynamic(a)).reshape(2, 3), expected)
        np.testing.assert_array_equal(np.asarray(program.run_dynamic(a, optimize=True)).reshape(2, 3), expected)
        profiled = program.run_dynamic(a, profile=True)
        np.testing.assert_array_equal(np.asarray(profiled["outputs"]).reshape(2, 3), expected)
        assert profiled["profile"]["executor"]["format"] == "mojolearn-execution-profile/1"
        with pytest.raises(ValueError, match="rank"):
            program.run_dynamic(np.ones((1,) * 9, np.float32), profile=True)
    finally:
        s.close()
