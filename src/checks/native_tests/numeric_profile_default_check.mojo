# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The process default numeric profile selects what a CausalLM made with numeric_profile=None computes (audit of lane
fault-arms, 2026-12-09, property row 28: `numeric_profile` / `set_numeric_profile`). Every expectation is the old
package's documented rule (bindings/numeric_profile_native_door.mojo `_resolve` at 216b2387dc: None is the process's
inference default; a family the default does not compute, or is not the default for, takes the baseline 'fp32_v1'),
never this code's output:

  - under the default 'fp32_v1' a transformer model made with None is 'fp32_v1' and has no fixed15 parts;
  - under the default 'fixed15_v1' the same model is 'fixed15_v1' and its layer has fixed15 parts;
  - a named profile wins over the default;
  - set_numeric_profile returns the previous default, and setting it back restores it (the caller's default is
    restored before any expectation is checked, so a failing check leaves the process as it found it).

Serial by nature: the default is ONE process slot (core/numeric_profile_table.mojo), so the steps cannot be split
across workers (a second worker would read the default this one set). A few tiny model builds.
The fault arm (tools/identity_lanes/native_faults.checks): transformer/sabotage/fa_profile_default_ignored.patch (a
transformer's None hard-coded to 'fixed15_v1' again: the 'fp32_v1' expectations fail).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from transformer.hf_config_plan import hf_plan_for
from transformer.causal_lm_core import (
    CausalCoreModel, CausalTensor, causal_plan_view, causal_plan_checkpoint_names, causal_core_build,
)
from core.numeric_profile_table import np_default, np_set_default, NP_USE_INFERENCE

comptime _V = 260
comptime _D = 8
comptime _CONFIG = ('{"model_type": "llama", "hidden_size": 8, "num_attention_heads": 2, "num_key_value_heads": 2, '
                    '"intermediate_size": 16, "num_hidden_layers": 1, "vocab_size": 260, "rms_norm_eps": 1e-06, '
                    '"max_position_embeddings": 64, "tie_word_embeddings": false}')


def _shape_of(name: String) -> List[Int]:
    """The llama tensors of the tiny config (as checks/native_tests/causal_lm_core_check.mojo)."""
    if name == "model.embed_tokens.weight" or name == "lm_head.weight":
        return [_V, _D]
    if name.endswith("layernorm.weight") or name == "model.norm.weight":
        return [_D]
    if name.endswith("gate_proj.weight") or name.endswith("up_proj.weight"):
        return [16, _D]
    if name.endswith("down_proj.weight"):
        return [_D, 16]
    return [_D, _D]


def _model(profile: String, given: Bool) raises -> CausalCoreModel:
    """The tiny model of causal_lm_core_check (norm weights 1, every other weight ((k * 7 + t * 3) % 13 - 6) / 16),
    made with `profile` when `given`, else with numeric_profile=None."""
    var bytes = hf_plan_for(String(_CONFIG))
    var plan = String(StringSlice(unsafe_from_utf8=Span(bytes)))
    var p = causal_plan_view(plan)
    var names = causal_plan_checkpoint_names(p)
    var tensors = Dict[String, CausalTensor]()
    for t in range(len(names)):  # small-loop(the tiny model's twelve tensors)
        var shape = _shape_of(names[t])
        var n = 1
        for a in range(len(shape)):  # small-loop(a tensor's rank)
            n *= shape[a]
        var data = List[Float32](capacity=n)
        var ones = len(shape) == 1
        for k in range(n):  # small-loop(one tiny tensor's words)
            data.append(Float32(1.0) if ones else Float32(((k * 7 + t * 3) % 13) - 6) / Float32(16.0))
        tensors[names[t]] = CausalTensor(shape^, data^)
    var m = causal_core_build(p, tensors^, String("float32"), False, 0, String(""), profile, given,
                              List[String](), plan, -1)
    m.model_id = 1
    return m^


def test_default_selects_the_profile() raises:
    var before = np_default(NP_USE_INFERENCE)
    var to_fp32 = String("<not run>")
    var fp32_profile = String("<not run>")
    var fp32_parts = -1
    var fixed_profile = String("<not run>")
    var fixed_parts = 0
    var named_profile = String("<not run>")
    var restored = String("<not run>")
    var failure = String("")
    try:
        to_fp32 = np_set_default(String("fp32_v1"), NP_USE_INFERENCE)
        var a = _model(String(""), False)
        fp32_profile = a.profile.copy()
        fp32_parts = a.layers[0].parts
        _ = np_set_default(String("fixed15_v1"), NP_USE_INFERENCE)
        var b = _model(String(""), False)
        fixed_profile = b.profile.copy()
        fixed_parts = b.layers[0].parts
        var c = _model(String("fp32_v1"), True)
        named_profile = c.profile.copy()
    except error:
        failure = String(error)
    # the caller's default back before anything is checked
    _ = np_set_default(before, NP_USE_INFERENCE)
    restored = np_default(NP_USE_INFERENCE)
    require(failure.byte_length() == 0, "numeric_profile_default: " + failure)
    require(to_fp32 == before, "set_numeric_profile returned '" + to_fp32 + "', the default was '" + before + "'")
    require(fp32_profile == "fp32_v1" and fp32_parts == 0,
            "under the default 'fp32_v1' a None model is '" + fp32_profile + "' with parts " + String(fp32_parts))
    require(fixed_profile == "fixed15_v1" and fixed_parts != 0,
            "under the default 'fixed15_v1' a None model is '" + fixed_profile + "' with parts " + String(fixed_parts))
    require(named_profile == "fp32_v1", "a named 'fp32_v1' under the default 'fixed15_v1' is '" + named_profile + "'")
    require(restored == before, "the default was not restored: '" + restored + "', was '" + before + "'")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
