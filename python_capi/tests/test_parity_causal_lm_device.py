# SPDX-License-Identifier: Apache-2.0
"""`device` on `models.CausalLM` at the Python boundary: what the old package's
bindings/mojolearn/tests/test_causal_lm_device_boundary.py (last at e8b04101e1^) checked there and no current file did
(audit parity-tests E, chunk 2). The core's words for every device value are the native check
src/checks/native_tests/parity_causal_lm.mojo; here what Python adds: the signatures' defaults, the exception classes,
a value that is not a name refused as a TypeError, and the loaded model's `device` attribute.

Today one library is one column (ml.column()): None and "auto" are this column's device, the column's own word runs,
the other column's word is refused. The old package's device twin (`_check_both`, `_mojolearn_device_twin`) and the
two compiled sets in one process are gone with it (audit report chunk2-REPORT.part2.tsv).

The checkpoint is written here: the tiny llama of src/checks/native_tests/causal_lm_core_check.mojo (hidden 8, two
heads, one layer, vocabulary 260) as config.json and one model.safetensors (the format's header: an 8-byte little-
endian length, the JSON of each tensor's dtype, shape and byte span, then the bytes). PARALLEL PLAN: every test is
independent (`pytest -n <cores>`), each writes its own checkpoint in its own tmp_path."""
import inspect
import json
import struct

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

COLUMN = ml.column()
HERE = COLUMN["device"]
OTHER = "gpu" if HERE == "cpu" else "cpu"
UNKNOWN_WORDS = "device must be 'gpu', 'cpu' or None"
CausalLM = ml.models.CausalLM

_V, _D, _F = 260, 8, 16
CONFIG = {"model_type": "llama", "hidden_size": _D, "num_attention_heads": 2, "num_key_value_heads": 2,
          "intermediate_size": _F, "num_hidden_layers": 1, "vocab_size": _V, "rms_norm_eps": 1e-06,
          "max_position_embeddings": 64, "tie_word_embeddings": False}
_LAYER = "model.layers.0."
SHAPES = {
    "model.embed_tokens.weight": (_V, _D),
    _LAYER + "input_layernorm.weight": (_D,),
    _LAYER + "self_attn.q_proj.weight": (_D, _D),
    _LAYER + "self_attn.k_proj.weight": (_D, _D),
    _LAYER + "self_attn.v_proj.weight": (_D, _D),
    _LAYER + "self_attn.o_proj.weight": (_D, _D),
    _LAYER + "post_attention_layernorm.weight": (_D,),
    _LAYER + "mlp.gate_proj.weight": (_F, _D),
    _LAYER + "mlp.up_proj.weight": (_F, _D),
    _LAYER + "mlp.down_proj.weight": (_D, _F),
    "model.norm.weight": (_D,),
    "lm_head.weight": (_V, _D),
}


def checkpoint(directory):
    """config.json and model.safetensors of the tiny llama in `directory` (a norm weight is 1, every other weight
    ((k * 7 + t * 3) % 13 - 6) / 16, t the tensor's index), returned as a str path."""
    header, blobs, offset = {}, [], 0
    for t, (name, shape) in enumerate(SHAPES.items()):
        n = 1
        for s in shape:
            n *= s
        k = np.arange(n)
        data = (np.ones(n) if len(shape) == 1 else ((k * 7 + t * 3) % 13 - 6) / 16.0).astype("<f4").tobytes()
        header[name] = {"dtype": "F32", "shape": list(shape), "data_offsets": [offset, offset + len(data)]}
        blobs.append(data)
        offset += len(data)
    text = json.dumps(header).encode("utf-8")
    text += b" " * ((8 - len(text) % 8) % 8)
    (directory / "model.safetensors").write_bytes(struct.pack("<Q", len(text)) + text + b"".join(blobs))
    (directory / "config.json").write_text(json.dumps(CONFIG))
    return str(directory)


def test_device_defaults_to_none_on_both_constructors():
    assert inspect.signature(CausalLM.__init__).parameters["device"].default is None
    assert inspect.signature(CausalLM.load).parameters["device"].default is None


@pytest.mark.parametrize("given", [None, "auto"])
def test_none_and_auto_are_this_columns_device(tmp_path, given):
    path = checkpoint(tmp_path)
    assert CausalLM.load(path, device=given).device == HERE
    assert CausalLM.load(path).device == HERE


def test_this_columns_device_runs(tmp_path):
    model = CausalLM.load(checkpoint(tmp_path), device=HERE)
    assert model.device == HERE
    ids = np.array([[1, 7, 3, 11, 5], [2, 9, 2, 4, 8]], dtype="<i4")
    first = np.asarray(model.forward(ids)).tobytes()
    assert first == np.asarray(model.forward(ids)).tobytes()


@pytest.mark.parametrize("bad", ["tpu", "GPU", " cpu", "", "None"])
def test_unknown_device_is_refused_at_load(tmp_path, bad):
    with pytest.raises(ValueError, match=UNKNOWN_WORDS):
        CausalLM.load(checkpoint(tmp_path), device=bad)


@pytest.mark.parametrize("bad", [0, False, b"cpu"])
def test_a_device_that_is_not_a_name_is_refused_at_load(tmp_path, bad):
    with pytest.raises(TypeError):
        CausalLM.load(checkpoint(tmp_path), device=bad)


def test_the_other_columns_device_is_refused_in_words(tmp_path):
    with pytest.raises(ValueError, match="device='%s'" % OTHER):
        CausalLM.load(checkpoint(tmp_path), device=OTHER)
