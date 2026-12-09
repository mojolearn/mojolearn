# SPDX-License-Identifier: Apache-2.0
"""A tiny Hugging Face checkpoint directory (config.json plus safetensors shards) for the CausalLM tests over the
shipped adapter (`mojolearn_capi`). Test fixture code, not a checkpoint saver.

The writer and the three families are the old package's `_causal_lm_fixtures` (bindings/mojolearn/_causal_lm_fixtures.py,
moved here by lane old-python-core r3 PF so the tests no longer import the old package), byte for byte: every weight is
a 64-bit LCG value (hashed, not random: the same bytes on every machine), every norm weight 1. No NumPy, no arithmetic
on model outputs: the tests compare the model with itself (a second load, a round trip), never with a computed value.
"""
import array
import json
import math
import os
import struct

SINGLE_NAME = "model.safetensors"
INDEX_NAME = "model.safetensors.index.json"


def write_safetensors(path, tensors, metadata=None):
    """A `.safetensors` file from `{name: (dtype, shape, bytes)}` (the safetensors spelling of the dtype, the
    row-major little-endian payload), its names sorted, its header padded to 8 bytes."""
    header = {}
    if metadata is not None:
        header["__metadata__"] = dict(metadata)
    offset = 0
    payload = []
    for name in sorted(tensors):
        dtype, shape, raw = tensors[name]
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + len(raw)]}
        payload.append(raw)
        offset += len(raw)
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * ((8 - len(encoded) % 8) % 8)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(encoded)))
        fh.write(encoded)
        for raw in payload:
            fh.write(raw)
    return path


def _lcg_floats(n, seed, lo=-0.125, hi=0.125):
    x = (seed * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
    out = array.array("f")
    for _ in range(n):  # fixture bytes, once per test
        x = (x * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        out.append(lo + (hi - lo) * ((x >> 11) / float(1 << 53)))
    return out


def _count(shape):
    n = 1
    for s in shape:
        n *= s
    return n


def _f32(shape, seed, lo=-0.125, hi=0.125):
    return ("F32", shape, _lcg_floats(_count(shape), seed, lo, hi).tobytes())


def _ones(shape):
    return ("F32", shape, array.array("f", [1.0] * _count(shape)).tobytes())


def _llama_config(**over):
    cfg = {"model_type": "llama", "architectures": ["LlamaForCausalLM"], "hidden_size": 32,
           "num_attention_heads": 2, "num_key_value_heads": 1, "intermediate_size": 64,
           "num_hidden_layers": 2, "vocab_size": 64, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
           "max_position_embeddings": 128, "tie_word_embeddings": False, "hidden_act": "silu",
           "attention_bias": False, "mlp_bias": False, "torch_dtype": "float32"}
    cfg.update(over)
    return cfg


def _llama_tensors(cfg, seed=1):
    dm, nh, nkv = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"]
    hd = dm // nh
    it, v = cfg["intermediate_size"], cfg["vocab_size"]
    t = {"model.embed_tokens.weight": _f32((v, dm), seed + 1, -0.5, 0.5),
         "model.norm.weight": _ones((dm,))}
    if not cfg.get("tie_word_embeddings", False):
        t["lm_head.weight"] = _f32((v, dm), seed + 2, -0.5, 0.5)
    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}."
        s = seed + 10 * (i + 1)
        t[p + "input_layernorm.weight"] = _ones((dm,))
        t[p + "post_attention_layernorm.weight"] = _ones((dm,))
        t[p + "self_attn.q_proj.weight"] = _f32((nh * hd, dm), s + 1)
        t[p + "self_attn.k_proj.weight"] = _f32((nkv * hd, dm), s + 2)
        t[p + "self_attn.v_proj.weight"] = _f32((nkv * hd, dm), s + 3)
        t[p + "self_attn.o_proj.weight"] = _f32((dm, nh * hd), s + 4)
        t[p + "mlp.gate_proj.weight"] = _f32((it, dm), s + 5)
        t[p + "mlp.up_proj.weight"] = _f32((it, dm), s + 6)
        t[p + "mlp.down_proj.weight"] = _f32((dm, it), s + 7)
    return t


def _mamba_config():
    return {"model_type": "mamba", "hidden_size": 32, "num_hidden_layers": 2, "vocab_size": 64,
            "state_size": 16, "conv_kernel": 4, "expand": 2, "time_step_rank": "auto",
            "layer_norm_epsilon": 1e-5, "use_bias": False, "use_conv_bias": True,
            "tie_word_embeddings": True, "hidden_act": "silu"}


def _mamba_tensors(cfg, seed=5):
    dm, v = cfg["hidden_size"], cfg["vocab_size"]
    di, r = 2 * dm, int(math.ceil(dm / 16.0))
    t = {"backbone.embeddings.weight": _f32((v, dm), seed + 1, -0.5, 0.5),
         "backbone.norm_f.weight": _ones((dm,))}
    for i in range(cfg["num_hidden_layers"]):
        p = f"backbone.layers.{i}."
        s = seed + 10 * (i + 1)
        t[p + "norm.weight"] = _ones((dm,))
        t[p + "mixer.in_proj.weight"] = _f32((2 * di, dm), s + 1)
        t[p + "mixer.conv1d.weight"] = _f32((di, 1, 4), s + 2)
        t[p + "mixer.conv1d.bias"] = _f32((di,), s + 3)
        t[p + "mixer.x_proj.weight"] = _f32((r + 32, di), s + 4)
        t[p + "mixer.dt_proj.weight"] = _f32((di, r), s + 5)
        t[p + "mixer.dt_proj.bias"] = _f32((di,), s + 6)
        t[p + "mixer.A_log"] = _f32((di, 16), s + 7, 0.0, 1.0)
        t[p + "mixer.D"] = _f32((di,), s + 8)
        t[p + "mixer.out_proj.weight"] = _f32((dm, di), s + 9)
    return t


def _mamba2_fixture():
    cfg = {"model_type": "mamba2", "hidden_size": 32, "num_hidden_layers": 2, "vocab_size": 64,
           "tie_word_embeddings": True, "time_step_limit": [0.0, 1.5]}
    t = {"backbone.embeddings.weight": _f32((64, 32), 6, -0.5, 0.5),
         "backbone.norm_f.weight": _ones((32,))}
    for i in range(2):
        p = f"backbone.layers.{i}."
        seed = 20 + 10 * i
        t[p + "norm.weight"] = _ones((32,))
        for name, shape in [("in_proj.weight", (385, 32)), ("conv1d.weight", (320, 1, 4)), ("conv1d.bias", (320,)),
                            ("dt_bias", (1,)), ("A_log", (1,)), ("D", (1,)), ("out_proj.weight", (32, 64))]:
            t[p + "mixer." + name] = _f32(shape, seed)
            seed += 1
        t[p + "mixer.norm.weight"] = _ones((64,))
    return cfg, t


def family_fixture(architecture, tied=False):
    """(config, tensors) of a tiny checkpoint: 'llama' (its lm_head tied when `tied`), 'mamba' or 'mamba2'."""
    if architecture == "mamba":
        cfg = _mamba_config()
        return cfg, _mamba_tensors(cfg)
    if architecture == "mamba2":
        return _mamba2_fixture()
    if architecture != "llama":
        raise ValueError(f"no tiny fixture for {architecture!r}")
    cfg = _llama_config(tie_word_embeddings=tied)
    return cfg, _llama_tensors(cfg)


def write_checkpoint(root, cfg, tensors, *, shards=2):
    """`config.json` plus either one `model.safetensors` (shards <= 1) or `shards` files and
    `model.safetensors.index.json`; returns `root`."""
    root = str(root)
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, "config.json"), "w", encoding="utf-8") as fh:
        json.dump(cfg, fh)
    names = sorted(tensors)
    if shards <= 1:
        write_safetensors(os.path.join(root, SINGLE_NAME), tensors)
        return root
    weight_map = {}
    per = int(math.ceil(len(names) / shards))
    for k in range(shards):
        part = names[k * per:(k + 1) * per]
        if not part:
            continue
        fname = f"model-{k + 1:05d}-of-{shards:05d}.safetensors"
        write_safetensors(os.path.join(root, fname), {n: tensors[n] for n in part})
        for n in part:
            weight_map[n] = fname
    with open(os.path.join(root, INDEX_NAME), "w", encoding="utf-8") as fh:
        json.dump({"metadata": {"total_size": 0}, "weight_map": weight_map}, fh)
    return root


def write_family(root, architecture, tied=False):
    """The tiny checkpoint of `architecture` written under `root`; returns `root`."""
    cfg, tensors = family_fixture(architecture, tied)
    return write_checkpoint(root, cfg, tensors)
