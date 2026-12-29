# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`models.plan_for` in core (lane LM3, 2026-12-07): transformer/hf_config_plan.mojo `hf_plan_for`, the C form of the
door's planner (the JSON UNPACK, the planner body the Python door also runs, the refusal by name in Python's repr,
the JSON PACK), on light configurations whose answers are read from the planner's source:

  0 llama    hidden 8, 2 heads, 1 layer, untied: transformer, head_dim 4, n_kv_heads 2, block_options head_dim and
             n_kv_heads null (the interface defaults), 12 checkpoint names (embed, norm, head, 9 per layer)
  1 mamba    hidden 16, 1 layer, tied by default: mamba1, head_name null, 12 checkpoint names (embed, norm, 10)
  2 qwen2    attention_bias defaults True: 12 layer-map entries (9 + the three biases), qkv_bias true
  3 phi3     hidden 8, 2 heads, 1 kv head: the fused rows (q [0, 8], k [8, 12], v [12, 16], gate [0, 16],
             up [16, 32]) of `_config_phi3`
  4 byte-LM  format mojolearn.byte-lm: model_type 'mojolearn-byte-lm', embed 'embed', no final norm, head 'lm_head'
  5 mamba2   hidden 32: block_kwargs dt_limit [0.0, Infinity] (Python's (0.0, inf))
  6 refusal  a rope_scaling type that is not served, by name, the value in Python's repr
  7 refusal  gemma: hidden_act=None (the door's words for an absent field)
  8 refusal  a model_type outside the option matrix
  9 refusal  a config with no string model_type
 10 llama    rope_parameters, the newer files' dict: dynamic, trained for max_position_embeddings 4, factor 3: 12
             positions, its rope_theta the block's
 11 phi3     rope_scaling 'su' (longrope's older name): the trained length is the config's own 16, the factor 64 / 16,
             three quarters of a head's 8 columns rotated

The cases are independent and run across the host cores. Host column only: planning is host work by nature (no
kernel); the GPU library runs the same body.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from core.native_json_value import (
    JsonDoc, JSON_NULL, JSON_TRUE, JSON_ARRAY, json_parse, json_member, json_count, json_item, json_number_int,
)
from transformer.hf_config_plan import hf_plan_for


comptime HF_PLAN_CASES = 12


def _config(index: Int) -> String:
    if index == 0:
        return String('{"model_type": "llama", "hidden_size": 8, "num_attention_heads": 2, "intermediate_size": 16, '
                      '"num_hidden_layers": 1, "vocab_size": 32}')
    if index == 1:
        return String('{"model_type": "mamba", "hidden_size": 16, "num_hidden_layers": 1, "vocab_size": 32}')
    if index == 2:
        return String('{"model_type": "qwen2", "hidden_size": 8, "num_attention_heads": 2, "intermediate_size": 16, '
                      '"num_hidden_layers": 1, "vocab_size": 32}')
    if index == 3:
        return String('{"model_type": "phi3", "hidden_size": 8, "num_attention_heads": 2, "num_key_value_heads": 1, '
                      '"intermediate_size": 16, "num_hidden_layers": 1, "vocab_size": 32}')
    if index == 4:
        return String('{"format": "mojolearn.byte-lm", "d_model": 8, "n_heads": 2, "intermediate": 16, "n_layers": 1, '
                      '"vocab_size": 256}')
    if index == 5:
        return String('{"model_type": "mamba2", "hidden_size": 32, "num_hidden_layers": 1, "vocab_size": 32}')
    if index == 6:
        return String('{"model_type": "llama", "hidden_size": 8, "num_attention_heads": 2, "intermediate_size": 16, '
                      '"num_hidden_layers": 1, "vocab_size": 32, "rope_scaling": {"type": "ntk", "factor": 2.0}}')
    if index == 10:
        return String('{"model_type": "llama", "hidden_size": 8, "num_attention_heads": 2, "intermediate_size": 16, '
                      '"num_hidden_layers": 1, "vocab_size": 32, "max_position_embeddings": 4, '
                      '"rope_parameters": {"rope_type": "dynamic", "factor": 3.0, "rope_theta": 500.0}}')
    if index == 11:
        return String('{"model_type": "phi3", "hidden_size": 16, "num_attention_heads": 2, "num_key_value_heads": 1, '
                      '"intermediate_size": 16, "num_hidden_layers": 1, "vocab_size": 32, "max_position_embeddings": 64, '
                      '"original_max_position_embeddings": 16, "partial_rotary_factor": 0.75, "rope_scaling": '
                      '{"type": "su", "short_factor": [1.0, 1.5, 2.0], "long_factor": [2.0, 3.0, 4.0]}}')
    if index == 7:
        return String('{"model_type": "gemma"}')
    if index == 8:
        return String('{"model_type": "gpt_neox"}')
    return String('{"hidden_size": 8}')


def _refusal(index: Int) -> String:
    if index == 6:
        return String("UnsupportedModel: model_type 'llama': rope_scaling={'type': 'ntk', 'factor': 2.0} is not "
                      "honored: the rotary scalings served are 'linear', 'llama3', 'dynamic', 'yarn' and 'longrope'")
    if index == 7:
        return String("UnsupportedModel: model_type 'gemma': hidden_act=None is not honored: unsupported GeGLU, "
                      "RMSNorm offset and embedding scale")
    if index == 8:
        return String("UnsupportedModel: model_type 'gpt_neox' is not in the option matrix")
    return String("UnsupportedModel: model config has no string model_type")


def _int(doc: JsonDoc, node: Int, name: String) raises -> Int:
    var v = json_member(doc, node, name)
    require(v >= 0, "no field " + name)
    return json_number_int(doc, v)


def _text(doc: JsonDoc, node: Int, name: String) -> String:
    var v = json_member(doc, node, name)
    if v < 0 or doc.kind[v] == JSON_NULL:
        return String("<null>")
    return doc.text[v].copy()


def _rows(doc: JsonDoc, plan: Int, key: String) raises -> String:
    """The '[begin, end]' of a layer-map entry (or 'null')."""
    var layer_map = json_member(doc, plan, "layer_map")
    for k in range(json_count(doc, layer_map)):  # small-loop(one plan's layer-map entries)
        var entry = json_item(doc, layer_map, k)
        if doc.text[json_item(doc, entry, 0)] == key:
            var rows = json_item(doc, entry, 2)
            if doc.kind[rows] != JSON_ARRAY:
                return String("null")
            return ("[" + String(json_number_int(doc, json_item(doc, rows, 0))) + ", "
                    + String(json_number_int(doc, json_item(doc, rows, 1))) + "]")
    raise Error("no layer-map entry " + key)


def run_case(index: Int) raises:
    var label = "plan_for case " + String(index)
    var text = _config(index)
    if index >= 6 and index <= 9:
        var got = String("<no refusal>")
        try:
            _ = hf_plan_for(text)
        except error:
            got = String(error)
        require(got == _refusal(index), label + ": refused with '" + got + "', want '" + _refusal(index) + "'")
        return
    var bytes = hf_plan_for(text)
    var doc = JsonDoc()
    var plan = json_parse(doc, bytes)
    var names = json_count(doc, json_member(doc, plan, "checkpoint_names"))
    var layer_map = json_count(doc, json_member(doc, plan, "layer_map"))
    if index == 0:
        require(_text(doc, plan, "kind") == "transformer", label + ": kind " + _text(doc, plan, "kind"))
        require(_int(doc, plan, "head_dim") == 4, label + ": head_dim " + String(_int(doc, plan, "head_dim")))
        require(_int(doc, plan, "n_kv_heads") == 2, label + ": n_kv_heads")
        var options = json_member(doc, plan, "block_options")
        require(_text(doc, options, "head_dim") == "<null>", label + ": block_options head_dim is not None")
        require(_text(doc, options, "n_kv_heads") == "<null>", label + ": block_options n_kv_heads is not None")
        require(names == 12, label + ": " + String(names) + " checkpoint names, want 12")
        require(_text(doc, plan, "head_name") == "lm_head.weight", label + ": head_name")
    elif index == 1:
        require(_text(doc, plan, "kind") == "mamba1", label + ": kind " + _text(doc, plan, "kind"))
        require(_text(doc, plan, "head_name") == "<null>", label + ": a tied Mamba has no head")
        require(names == 12, label + ": " + String(names) + " checkpoint names, want 12")
    elif index == 2:
        require(layer_map == 12, label + ": " + String(layer_map) + " layer-map entries, want 12")
        var options = json_member(doc, plan, "block_options")
        var bias = json_member(doc, options, "qkv_bias")
        require(bias >= 0 and doc.kind[bias] == JSON_TRUE, label + ": qkv_bias is not True")
    elif index == 3:
        require(_rows(doc, plan, "q_proj.weight") == "[0, 8]", label + ": q rows " + _rows(doc, plan, "q_proj.weight"))
        require(_rows(doc, plan, "k_proj.weight") == "[8, 12]", label + ": k rows " + _rows(doc, plan, "k_proj.weight"))
        require(_rows(doc, plan, "v_proj.weight") == "[12, 16]", label + ": v rows")
        require(_rows(doc, plan, "gate_proj.weight") == "[0, 16]", label + ": gate rows")
        require(_rows(doc, plan, "up_proj.weight") == "[16, 32]", label + ": up rows")
        require(_rows(doc, plan, "down_proj.weight") == "null", label + ": down rows")
    elif index == 4:
        require(_text(doc, plan, "model_type") == "mojolearn-byte-lm", label + ": model_type")
        require(_text(doc, plan, "embed_name") == "embed", label + ": embed_name")
        require(_text(doc, plan, "norm_name") == "<null>", label + ": the byte-LM format has no final norm")
        require(_text(doc, plan, "head_name") == "lm_head", label + ": head_name")
    elif index == 10 or index == 11:
        var options = json_member(doc, plan, "block_options")
        var rope = json_member(doc, options, "rope_scaling")
        var dynamic = index == 10
        require(_text(doc, rope, "rope_type") == ("dynamic" if dynamic else "longrope"), label + ": rope_type")
        require(_int(doc, rope, "original_max_position_embeddings") == (4 if dynamic else 16), label + ": the trained length")
        require(_int(doc, plan, "max_position_embeddings") == (12 if dynamic else 64), label + ": the longest sequence")
        if dynamic:
            require(_text(doc, options, "rope_theta") == "500.0", label + ": rope_theta " + _text(doc, options, "rope_theta"))
            require(json_member(doc, rope, "rope_theta") < 0, label + ": the base is the block's own option")
        else:
            require(_text(doc, rope, "factor") == "4.0", label + ": factor " + _text(doc, rope, "factor"))
            require(_int(doc, options, "rope_dim") == 6, label + ": rope_dim")
            require(json_count(doc, json_member(doc, rope, "long_factor")) == 3, label + ": long_factor")
    else:
        var kwargs = json_member(doc, plan, "block_kwargs")
        var limit = json_member(doc, kwargs, "dt_limit")
        require(limit >= 0 and json_count(doc, limit) == 2, label + ": no dt_limit")
        require(doc.text[json_item(doc, limit, 0)] == "0.0", label + ": dt_limit low " + doc.text[json_item(doc, limit, 0)])
        require(doc.text[json_item(doc, limit, 1)] == "Infinity", label + ": dt_limit high")
        require(_text(doc, plan, "kind") == "mamba2", label + ": kind")


def _host_fixture(unit: Int) raises:
    run_case(unit)


def test_hf_plan_for() raises:
    check_cases("hf_plan_for", HF_PLAN_CASES, _host_fixture)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
