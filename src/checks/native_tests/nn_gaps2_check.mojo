# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NN GAPS, SECOND RUN (lane nn-gaps2, 2026-12-09; checks-c PRODUCT GAPS 5-8, 10 and row 116): what the old package
did that the core had lost, pinned in the old package's own words (e8b04101e1^ bindings/: causal_lm_public_door.mojo,
nn_pg / optimizer_native_router_door.mojo, optimizer_public_door.mojo, optimizer_schedule_native_door.mojo,
generator_draw_native_door.mojo; old test tests/test_resident_profile_contract.py). No model, no kernel: the decode
state's layer records, the admission helpers and the schema table.

  1  a CausalLMState's layers (row 449): cached_tokens and arithmetic_profile read and set; a forward refuses a layer
     whose profile is not the model's ("CausalLM: state arithmetic profile differs") and, when the binary's profile
     changed, a layer with cached tokens and no profile ("... cached state requires arithmetic profile metadata"),
     then publishes the model's profile on every transformer layer
  2  ParamGroup keeps a key it has no param for and its receivers refuse it in the old words (gap 5)
  3  SGD / Adam(dropout=, distributed=, ...) and cross_entropy(size_average=, reduce=), clip_grad_norm_(foreach=) in
     the old door's words (gap 6)
  4  a grouped optimizer's short gradient list: "parameters across the groups" (gap 7)
  5  a schedule's from_config admits and keeps cfg['device'] (gap 8)
  6  dropout_backward's key['p'] / key['scale'] checked (row 116)

Host column; each case independent of the others.
"""
from std.testing import TestSuite
from std.memory import bitcast
from checks.native_tests.testsuite_cases import require
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_DICT, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_FLOAT
from core.member_schema_cache import schema_find_cached, schema_estimator_ref
from core.function_route import function_find
from core.function_schema_table import function_schema_params
from core.schedule_words import SCHEMA_NONE_NAN_BITS
from mamba.nn_block_member import NNBlockSlot, NNB_STATE, NNB_TRANSFORMER, NNB_MAMBA2
from transformer.experiments.profile import transformer_arithmetic_profile, transformer_arithmetic_profile_changed
from transformer.causal_lm_core import (
    CausalCoreState, causal_state_profile_admit, causal_state_profile_publish, causal_state_layer_profile,
    causal_state_layer_counters, causal_state_layer_set,
)
from transformer.causal_member import causal_layer_state_json
from autograd.nn_pg import pg_admit_key
from autograd.sequential_compile_admit import _pg_put
from sequence.ops import OPT_SGD, OPT_ADAM
from training.optimizer_config import optimizer_keyword_refusal
from training.optim_member import optim_grad_count_text, OPTIM_SGD, OPTIM_ADAMW, Q_STEP
from training.schedule_schema import schedule_config_device_put
from training.generator_schema import gen_key_real


def _state(kinds: List[Int], capacity: Int) -> CausalCoreState:
    """A decode state of these layer kinds (no model: the layer records alone), as allocate_state leaves it."""
    var st = CausalCoreState()
    st.batch = 1
    st.capacity = capacity
    for i in range(len(kinds)):  # small-loop(a few layers)
        var layer = NNBlockSlot()
        layer.kind = NNB_STATE + kinds[i]
        layer.max_tokens = capacity
        st.layers.append(layer^)
    st.layer_profiles = List[String](length=len(kinds), fill=String(""))
    return st^


def _admit_said(st: CausalCoreState) -> String:
    try:
        causal_state_profile_admit(st)
    except error:
        return String(error)
    return String("")


def _set_said(mut st: CausalCoreState, i: Int, cached_given: Bool, cached: Int, profile_given: Bool,
              var profile: String) -> String:
    try:
        causal_state_layer_set(st, i, cached_given, cached, profile_given, profile^)
    except error:
        return String(error)
    return String("")


def _text(bytes: List[UInt8]) -> String:
    var s = String("")
    for j in range(len(bytes)):  # small-loop(one short JSON document)
        s += chr(Int(bytes[j]))
    return s^


def test_state_layers_profile_and_counters() raises:
    var t: List[Int] = [NNB_TRANSFORMER, NNB_TRANSFORMER]
    var st = _state(t, 5)
    var names = List[String]()
    var values = List[Int]()
    causal_state_layer_counters(st, 0, names, values)
    require(len(names) == 1 and names[0] == "cached_tokens" and values[0] == 0, "layer 0: cached_tokens 0")
    require(causal_state_layer_profile(st, 1).byte_length() == 0, "a fresh layer's profile is None")
    require(_text(causal_layer_state_json(st, 0)) == '{"cached_tokens":0,"arithmetic_profile":null}',
            "layer_state(0) fresh: " + _text(causal_layer_state_json(st, 0)))
    # the first forward publishes the model's profile on every layer (old test_default_profile_publishes...)
    require(_admit_said(st).byte_length() == 0, "fresh state admitted: " + _admit_said(st))
    causal_state_profile_publish(st)
    var profile = transformer_arithmetic_profile()
    for i in range(2):  # small-loop(two layers)
        require(causal_state_layer_profile(st, i) == profile, "layer " + String(i) + " published the model's profile")
    require(_text(causal_layer_state_json(st, 1)) == '{"cached_tokens":0,"arithmetic_profile":"' + profile + '"}',
            "layer_state(1) published: " + _text(causal_layer_state_json(st, 1)))
    # old test_resident_profile_mismatch_keeps_legacy_diagnostic
    require(_set_said(st, 0, False, 0, True, String("incompatible-profile")).byte_length() == 0, "set profile")
    require(_admit_said(st) == "CausalLM: state arithmetic profile differs", "mismatch: " + _admit_said(st))
    # back to None with cached tokens: refused only when the binary's profile changed (old
    # test_changed_profile_unlabelled_cache_keeps_legacy_diagnostic)
    require(_set_said(st, 0, True, 1, True, String("")).byte_length() == 0, "set cached 1, profile None")
    names = List[String]()
    values = List[Int]()
    causal_state_layer_counters(st, 0, names, values)
    require(values[0] == 1, "cached_tokens set to 1")
    if transformer_arithmetic_profile_changed():
        require(_admit_said(st) == "CausalLM: cached state requires arithmetic profile metadata",
                "unlabelled cache: " + _admit_said(st))
    else:
        require(_admit_said(st).byte_length() == 0, "unlabelled cache, unchanged profile: " + _admit_said(st))
    # the counter stays inside the cache; an index outside the layers; a Mamba layer has neither field
    require(_set_said(st, 0, True, 6, False, String("")).find("must be in [0, 5]") >= 0, "cached 6 > max_tokens 5")
    require(_set_said(st, 2, True, 0, False, String("")).startswith("IndexError: "), "layer 2 of 2")
    var m: List[Int] = [NNB_MAMBA2]
    var ms = _state(m, 5)
    require(_set_said(ms, 0, False, 0, True, String("x")).find("is a Mamba layer state") >= 0, "Mamba layer set")
    require(_text(causal_layer_state_json(ms, 0)) == '{"buffered_tokens":0}', "Mamba-2 layer_state")
    require(_admit_said(ms).byte_length() == 0, "a Mamba state has no profile check")


def _pg_said(kind: Int, key: String) -> String:
    try:
        pg_admit_key(kind, key, 0)
    except error:
        return String(error)
    return String("")


def test_param_group_keys_in_the_old_words() raises:
    var index = schema_find_cached("ParamGroup")
    require(index >= 0, "ParamGroup in the schema table")
    require(schema_estimator_ref(index)[].unknown_kept, "ParamGroup keeps a key it has no param for")
    require(_pg_said(OPT_SGD, "lrr") == "ValueError: param_groups[0]: unknown parameter group key 'lrr'",
            "lrr: " + _pg_said(OPT_SGD, "lrr"))
    require(_pg_said(OPT_ADAM, "colour") == "ValueError: param_groups[0]: unknown parameter group key 'colour'",
            "colour: " + _pg_said(OPT_ADAM, "colour"))
    require(_pg_said(OPT_SGD, "schedule").startswith("ValueError: param_groups[0]: 'schedule' is optimizer-wide"),
            "schedule: " + _pg_said(OPT_SGD, "schedule"))
    require(_pg_said(OPT_ADAM, "clip_grad_norm").startswith(
        "ValueError: param_groups[0]: 'clip_grad_norm' is optimizer-wide"), "clip_grad_norm")
    var said = String("")
    var opts = List[SchemaValue]()
    try:
        _pg_put(opts, 0, "max_grad_norm", SchemaValue(SCHEMA_VALUE_FLOAT, 1.0, String("")), "adam", OPT_ADAM)
    except error:
        said = String(error)
    require(said.find("'max_grad_norm' is optimizer-wide") >= 0, "Sequential max_grad_norm: " + said)


def _refusal_of(key: String, where: String) -> String:
    try:
        optimizer_keyword_refusal(key, where)
    except error:
        return String(error)
    return String("")


def _param_text(index: Int, name: String) raises -> String:
    ref e = schema_estimator_ref(index)[]
    for j in range(len(e.params)):  # small-loop(the class's params)
        if e.params[j].name == name:
            return e.params[j].refuse_text.copy()
    return String("<no param ") + name + ">"


def test_optimizer_keywords_in_the_old_words() raises:
    var keys: List[String] = ["dropout", "distributed", "world_size", "rank", "params_groups", "param_groups", "dtype"]
    var classes: List[String] = ["SGD", "Adam"]
    for c in range(len(classes)):  # small-loop(two classes)
        var index = schema_find_cached(classes[c])
        require(index >= 0, classes[c] + " in the schema table")
        for k in range(len(keys)):  # small-loop(the refused keywords)
            var want = _refusal_of(keys[k], classes[c])
            var got = _param_text(index, keys[k])
            require(got == want, classes[c] + "(" + keys[k] + "=): " + got + " | want " + want)
    var ce = function_schema_params(function_find("cross_entropy"))
    var ce_keys: List[String] = ["size_average", "reduce"]
    for k in range(len(ce_keys)):  # small-loop(two keywords)
        var got = String("")
        for j in range(len(ce.params)):  # small-loop(cross_entropy's params)
            if ce.params[j].name == ce_keys[k]:
                got = ce.params[j].refuse_text.copy()
        require(got == _refusal_of(ce_keys[k], "cross_entropy"), "cross_entropy(" + ce_keys[k] + "=): " + got)
    var clip = function_schema_params(function_find("clip_grad_norm_"))
    var got = String("")
    for j in range(len(clip.params)):  # small-loop(clip_grad_norm_'s params)
        if clip.params[j].name == "foreach":
            got = clip.params[j].refuse_text.copy()
    require(got == _refusal_of("foreach", "clip_grad_norm_"), "clip_grad_norm_(foreach=): " + got)


def test_grouped_short_gradient_list() raises:
    require(optim_grad_count_text(OPTIM_ADAMW, Q_STEP, True, 1, 2)
            == "ValueError: mojolearn.AdamW.step: 1 gradients for 2 parameters across the groups",
            optim_grad_count_text(OPTIM_ADAMW, Q_STEP, True, 1, 2))
    require(optim_grad_count_text(OPTIM_SGD, Q_STEP, False, 1, 2)
            == "ValueError: mojolearn.SGD.step: 1 gradients for 2 parameter tensors",
            optim_grad_count_text(OPTIM_SGD, Q_STEP, False, 1, 2))


def _config(device: String, none: Bool) -> SchemaValue:
    """A schedule config() dict in the C DICT layout (text keys; a TEXT value in texts, None the NONE NaN)."""
    var v = SchemaValue(SCHEMA_VALUE_DICT, 0.0, String(""))
    var keys: List[String] = ["kind", "peak_lr", "warmup_steps", "total_steps", "min_lr", "device"]
    var none_nan = bitcast[DType.float64](SCHEMA_NONE_NAN_BITS)
    var numbers: List[Float64] = [none_nan, 0.25, 2.0, none_nan, 0.0, none_nan]
    var texts: List[String] = ["constant", "", "", "", ""]
    if none:
        texts.append(String(""))
    else:
        texts.append(device.copy())
    v.keys = keys^
    v.numbers = numbers^
    v.texts = texts^
    return v^


def _device_put(cfg: SchemaValue, mut keys: List[String], mut values: List[SchemaValue]) -> String:
    var given_keys: List[String] = ["cfg"]
    var given_values = List[SchemaValue]()
    given_values.append(cfg.copy())
    try:
        schedule_config_device_put(given_keys, given_values, keys, values)
    except error:
        return String(error)
    return String("")


def test_schedule_from_config_device() raises:
    var keys = List[String]()
    var values = List[SchemaValue]()
    require(_device_put(_config("cpu", False), keys, values).byte_length() == 0, "cfg device 'cpu' admitted")
    require(len(keys) == 1 and keys[0] == "device" and values[0].kind == SCHEMA_VALUE_TEXT and values[0].text == "cpu",
            "from_config(cfg).device == cfg['device']")
    keys = List[String]()
    values = List[SchemaValue]()
    require(_device_put(_config("", True), keys, values).byte_length() == 0 and len(keys) == 0,
            "cfg device None: the state's device None")
    var said = _device_put(_config("tpu", False), keys, values)
    require(said == "ValueError: device must be 'gpu', 'cpu' or None, got 'tpu'", "cfg device 'tpu': " + said)


def test_dropout_key_p_and_scale() raises:
    var key = SchemaValue(SCHEMA_VALUE_DICT, 0.0, String(""))
    var keys: List[String] = ["seed", "stream", "p", "scale", "offset"]
    var numbers: List[Float64] = [7.0, 0.0, 0.5, 2.0, 0.0]
    key.keys = keys^
    key.numbers = numbers^
    require(gen_key_real(key, 2, "p", True), "key['p'] a float is admitted")
    var texts: List[String] = ["", "", "half", "", ""]
    key.texts = texts^
    var said = String("")
    try:
        _ = gen_key_real(key, 2, "TypeError: Generator.dropout_backward: key['p'] must be a float", True)
    except error:
        said = String(error)
    require(said == "TypeError: Generator.dropout_backward: key['p'] must be a float", "key['p'] text: " + said)
    key.texts = List[String]()
    key.numbers[3] = bitcast[DType.float64](SCHEMA_NONE_NAN_BITS)
    said = String("")
    try:
        _ = gen_key_real(key, 3, "TypeError: Generator.dropout_backward: key['scale'] must be a float", True)
    except error:
        said = String(error)
    require(said == "TypeError: Generator.dropout_backward: key['scale'] must be a float", "key['scale'] None: " + said)
    require(not gen_key_real(key, 3, "x", False), "packing: a refused field packs nothing")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
