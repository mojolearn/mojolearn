# SPDX-License-Identifier: Apache-2.0
"""Checkpoint-to-model operations contain no package constructor callbacks."""
import json
import os
import warnings

import numpy as np
import pytest

from mojolearn import Array
from mojolearn._causal_lm_fixtures import family_fixture, _write_checkpoint
from mojolearn._verify_native_runtime import audit_native_call
from mojolearn.models import CausalLM, Checkpoint, HFConfig, plan_for
from mojolearn.models import causal_lm
from mojolearn.models import config as model_config
from mojolearn import _backend, _buffer, _linalg_impl
from mojolearn._mode import PublicOutputsMixin
from mojolearn._numeric_profile import NumericProfileSpeedWarning

DEVICE = os.environ.get("MOJOLEARN_GENERATION_DEVICE", "cpu")


def _parameter_fixture(family):
    if family != "byte_lm":
        return family_fixture(family, False)
    old, original = family_fixture("llama", False)
    cfg = dict(format="mojolearn.byte-lm", n_layers=old["num_hidden_layers"],
               d_model=old["hidden_size"], n_heads=old["num_attention_heads"],
               n_kv=old["num_key_value_heads"], head_dim=16, intermediate=64,
               vocab_size=old["vocab_size"], max_position_embeddings=128,
               rope_theta=10000.0, rms_norm_eps=1e-6,
               positional_encoding="rotary", rope_pairing="rotate_half", norm="rmsnorm",
               norm_placement="pre-norm, no final norm", mlp="swiglu", bias=False,
               tie_word_embeddings=False)
    tensors = {"embed": original["model.embed_tokens.weight"],
               "lm_head": original["lm_head.weight"]}
    previous = {key: name for key, name, _ in model_config._LLAMA_LAYER}
    for i in range(cfg["n_layers"]):
        for key, name, _ in model_config._BYTE_LM_LAYER:
            tensors[name.format(i=i)] = original[previous[key].format(i=i)]
    return cfg, tensors


def _forbidden(*args, **kwargs):
    raise AssertionError("Python model-loading callback executed")


def _poison(patch):
    for name in ("__init__", "copy", "from_buffer", "from_list", "reshape"):
        patch.setattr(Array, name, _forbidden)
    patch.setattr(PublicOutputsMixin, "__getattribute__", _forbidden)
    for cls in causal_lm._NATIVE_CONTEXT["block_classes"].values():
        patch.setattr(cls, "__init__", _forbidden)
    # `_route`, `_block_classes` and `_float_weight` were deleted from
    # models/causal_lm.py by 0e718fef73 (their native owners are
    # bindings/causal_lm_public_door.mojo); nothing is left there to poison.
    for name in ("_route", "_block_classes", "_float_weight"):
        assert not hasattr(causal_lm, name), name
    for name in ("binding", "load_host_module", "default_mode", "vendor"):
        patch.setattr(_backend, name, _forbidden)
    for name in ("quantize_int8", "dequantize_int8", "quantize_int15", "to_bf16", "from_bf16"):
        patch.setattr(_linalg_impl, name, _forbidden)
    for name in ("empty", "addr", "addr_ro", "all_finite"):
        patch.setattr(_buffer, name, _forbidden)
    patch.setattr(json, "loads", _forbidden)
    patch.setattr(np, "empty", _forbidden)
    patch.setattr(np, "array", _forbidden)


@pytest.mark.parametrize("family", ["qwen2", "qwen3", "phi3", "byte_lm"])
def test_named_parameters_returns_every_checkpoint_tensor_by_name(tmp_path, monkeypatch, family):
    config, tensors = _parameter_fixture(family)
    _write_checkpoint(str(tmp_path), config, tensors)
    model = CausalLM.load(tmp_path, device=DEVICE, numeric_profile="fp32_v1")
    with monkeypatch.context() as patch:
        _poison(patch)
        # parameters() is torch's iterator of arrays since 4304dc89be; the by-name
        # mapping is dict(named_parameters()).
        parameters = dict(audit_native_call(model.named_parameters).assert_native())
    assert set(parameters) == set(tensors)
    assert None not in parameters
    for name, (_, shape, raw) in tensors.items():
        assert parameters[name].shape == tuple(shape)
        assert parameters[name].tobytes() == raw


@pytest.mark.parametrize("family", ["llama", "mistral", "qwen2", "qwen3", "phi3", "mamba", "mamba2"])
def test_native_load_all_mappings_against_checkpoint_bytes(tmp_path, monkeypatch, family):
    config, tensors = family_fixture(family, False)
    _write_checkpoint(str(tmp_path), config, tensors)
    # Independent byte oracle, including fused projection row slicing.
    plan = plan_for(HFConfig(config))
    expected = []
    for layer in range(plan.n_layers):
        values = {}
        for key, name, rows in plan.layer_weights(layer):
            dtype, shape, raw = tensors[name]
            assert dtype == "F32"
            if rows is not None:
                raw = raw[rows[0] * shape[1] * 4:rows[1] * shape[1] * 4]
            values[key] = raw
        expected.append(values)
    with monkeypatch.context() as patch:
        _poison(patch)
        model = audit_native_call(CausalLM.load, tmp_path, device=DEVICE,
                                  numeric_profile="fp32_v1").assert_native()
    assert model._native_vendor in ({"cpu"} if DEVICE == "cpu" else {"metal", "cuda", "hip"})
    assert model._native_numeric_mode == 1
    assert model.unused_names == []
    assert model._embed.tobytes() == tensors[plan.embed_name][2]
    for block, weights in zip(model.blocks, expected):
        for name, value in zip(block._W_NAMES, block._w):
            assert value.tobytes() == weights[name]
        if model.kind == "transformer":
            for name, value in zip(causal_lm._NATIVE_CONTEXT["optional_names"], block._wopt):
                assert (value is None) == (name not in weights)
                if value is not None:
                    assert value.tobytes() == weights[name]
    if plan.head_name is None:
        assert model._head is model._embed


@pytest.mark.parametrize("family", ["llama", "mamba", "mamba2"])
@pytest.mark.parametrize("format", ["bfloat16", "int8"])
def test_native_packed_constructor_matches_established_block_reference(tmp_path, monkeypatch, family, format):
    config, tensors = family_fixture(family, False)
    _write_checkpoint(str(tmp_path), config, tensors)
    with monkeypatch.context() as patch:
        _poison(patch)
        model = audit_native_call(CausalLM.load, tmp_path, device=DEVICE,
                                  weight_format=format, numeric_profile="fp32_v1").assert_native()
    assert all(block.weight_format == format for block in model.blocks)
    from mojolearn.tests.test_generation_native import block_reference
    ids = Array.from_list([[1, 4, 7]], "<i4")
    expected = block_reference(model, ids)
    actual = audit_native_call(model.forward, ids).assert_native()
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("profile", ["fp32_v1", "fixed15_v1"])
def test_direct_native_constructor_preserves_weights_and_fixed15(tmp_path, monkeypatch, profile):
    config, tensors = family_fixture("llama", True)
    _write_checkpoint(str(tmp_path), config, tensors)
    plan = plan_for(HFConfig(config))
    with Checkpoint.open(tmp_path) as checkpoint:
        weights = CausalLM._read_weights(checkpoint, plan, "float32")
    # An independent old quantizer provides the exact expected planes. CPU
    # tests use the retained CPU kernel directly, preventing a GPU head leak.
    context = causal_lm._NATIVE_CONTEXT
    mode = "identical"
    binding = context["bindings"][f"{DEVICE}:{mode}"]["linalg"]
    source = weights["embed"]
    rows, cols = source.shape
    hi = _buffer.empty((rows, cols), "<i1")
    lo = _buffer.empty((rows, cols), "<i1")
    exponents = _buffer.empty((rows,), "<i4")
    binding.quantize_int15([_buffer.addr(hi, name="hi"), _buffer.addr(lo, name="lo"), _buffer.addr(exponents, name="exponents"),
                           _buffer.addr_ro(source, name="source")], [rows, cols])
    # A profile measured slower than fp32_v1 on this vendor (fixed15_v1 on Apple) warns ONCE per (profile, vendor)
    # per process (bindings/numeric_profile_native_door.mojo _warn_if_slow), and pytest's warning capture shows it
    # through Python frames. Lane tfix2-misc: the first construction of the process takes the warning here, so the
    # audited one below is the steady call.
    warm = CausalLM.__new__(CausalLM)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NumericProfileSpeedWarning)
        CausalLM.__init__(warm, plan, weights, device=DEVICE, numeric_profile=profile)
    del warm
    model = CausalLM.__new__(CausalLM)
    with monkeypatch.context() as patch:
        _poison(patch)
        audit_native_call(CausalLM.__init__, model, plan, weights, device=DEVICE,
                          numeric_profile=profile).assert_native()
    # The constructor copies the caller's array (no aliasing of a buffer the
    # caller may still write); the stored weights keep the exact bytes.
    assert model._embed is not source and model._head is not source
    assert model._embed.tobytes() == source.tobytes() and model._head.tobytes() == source.tobytes()
    if profile == "fixed15_v1":
        assert tuple(v.tobytes() for v in model._head_int15) == tuple(v.tobytes() for v in (hi, lo, exponents))
    else:
        assert model._head_int15 is None
