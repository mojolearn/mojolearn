# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""CausalLM's `device` at build (audit parity-tests E, chunk 2): what the old package's
bindings/mojolearn/tests/test_causal_lm_device_boundary.py (last at e8b04101e1^) checked and no current check did,
through the core's one build (transformer/causal_lm_core.mojo `causal_core_build`, which CausalLM.load and the
CausalLM constructor of the C interface call) on the tiny llama model of causal_lm_core_check.mojo (hidden 8, two
heads, one layer, vocabulary 260; its plan is the core planner's answer, transformer/hf_config_plan.mojo).

  0, 1  None (the empty word) and "auto" (the old spelling of None) are this column's device: the model's route
        word is "cpu" on the host column, "gpu" on a device column
  2     this column's own word builds, and the model's route word is it
  3     the other column's word is refused in the core's words, naming the library that serves it
  4-7   "tpu", "GPU", " cpu", "None" are refused: "ValueError: device must be 'gpu', 'cpu' or None, got '<word>'"

The old test's three families (llama, mamba, mamba2) share the one admission, which runs before the layer kind is
read; llama stands for them. The cases are independent (each builds its own model) and run across the host cores.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require, CPU_COLUMN_BUILD
from transformer.hf_config_plan import hf_plan_for
from transformer.causal_lm_core import (
    CausalCoreModel, CausalTensor, causal_plan_view, causal_plan_checkpoint_names, causal_core_build,
)

comptime _V = 260
comptime _D = 8
comptime _CONFIG = ('{"model_type": "llama", "hidden_size": 8, "num_attention_heads": 2, "num_key_value_heads": 2, '
                    '"intermediate_size": 16, "num_hidden_layers": 1, "vocab_size": 260, "rms_norm_eps": 1e-06, '
                    '"max_position_embeddings": 64, "tie_word_embeddings": false}')
comptime DEVICE_CASES = 8


def _here() -> String:
    comptime if CPU_COLUMN_BUILD:
        return String("cpu")
    return String("gpu")


def _plan_text() raises -> String:
    var bytes = hf_plan_for(String(_CONFIG))
    return String(StringSlice(unsafe_from_utf8=Span(bytes)))


def _shape_of(name: String) -> List[Int]:
    """The llama tensors of the tiny config (causal_lm_core_check.mojo `_shape_of`)."""
    if name == "model.embed_tokens.weight" or name == "lm_head.weight":
        return [_V, _D]
    if name.endswith("layernorm.weight") or name == "model.norm.weight":
        return [_D]
    if name.endswith("gate_proj.weight") or name.endswith("up_proj.weight"):
        return [16, _D]
    if name.endswith("down_proj.weight"):
        return [_D, 16]
    return [_D, _D]


def _build(device: String) raises -> CausalCoreModel:
    """The tiny model built with `device` (a norm weight 1, every other weight ((k * 7 + t * 3) % 13 - 6) / 16)."""
    var plan = _plan_text()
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
    return causal_core_build(p, tensors^, String("float32"), False, 0, device, String("fp32_v1"), True,
                             List[String](), plan)


def _refusal(device: String) -> String:
    """The words the build raised for `device`, or "" when it built."""
    try:
        _ = _build(device)
    except problem:
        return String(problem)
    return String("")


def device_case(unit: Int) raises:
    if unit <= 2:
        var words: List[String] = ["", "auto", _here()]
        var m = _build(words[unit])
        require(m.device == _here(), "device '" + words[unit] + "' built a model on '" + m.device
                + "', expected this column's '" + _here() + "'")
        return
    if unit == 3:
        var other = String("gpu") if CPU_COLUMN_BUILD else String("cpu")
        var text = _refusal(other)
        var want = String("device='gpu' is served by a GPU library") if CPU_COLUMN_BUILD else String(
            "device='cpu' is served by the CPU library")
        require(text.startswith("ValueError: ") and want in text,
                "the other column's device '" + other + "': got '" + text + "'")
        return
    var bad: List[String] = ["tpu", "GPU", " cpu", "None"]
    var word = bad[unit - 4]
    var text = _refusal(word)
    require(text == "ValueError: device must be 'gpu', 'cpu' or None, got '" + word + "'",
            "device '" + word + "': got '" + text + "'")


def test_causal_lm_device() raises:
    check_cases("causal_lm_device", DEVICE_CASES, device_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
