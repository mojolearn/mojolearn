# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Parity of the old `bindings/mojolearn/tests/test_numeric_profile.py` (last held at e8b04101e1^): the numeric
profile registry, its refusals, the process defaults, the speed warning and the transformer and Mamba families'
profile resolution, on the core's own functions (core/numeric_profile_table.mojo, the bodies the C function surface
`numeric_profile`, `set_numeric_profile`, `numeric_profiles` and `numeric_profile_measured` call through
core/runtime_fn_entry.mojo; transformer/causal_lm_core.mojo `_profile_code` and `causal_core_build`, the bodies
CausalLM.load calls; training/byte_lm_checkpoint_codec.mojo `byte_state_fields_check`, the trainer state reader).
Audit parity-tests E, chunk 1 (2026-12-09).

Every expected value is a literal the old test asserted or an invariant it asserted (an equality of two routes, a
refusal's words, a membership); nothing is computed by a reference library.

Three suites:
  test_parity_numeric_profile_registry   the registry's rows and refusals (pure functions): independent cases
                                         across the host cores (`check_cases`)
  test_parity_numeric_profile_models     the tiny llama model's bits under the default, decode == prefill and batch
                                         invariance under the default, the Mamba families' resolution: independent
                                         cases across the host cores (each builds its own model)
  test_parity_numeric_profile_process    the process defaults and the once-per-process speed warning: ONE named
                                         process slot each (core/numeric_profile_table.mojo `_DEFAULTS`,
                                         `_WARNED`), so these cases read and write shared state and run in order
                                         (`check_cases_serial`; serial by nature, a handful of compares)
"""
from std.os import getenv
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, check_cases_serial, require, assert_same_words
from core.numeric_profile_table import (
    NP_BASELINE, NP_DEFAULT, NP_TRAINING_DEFAULT, NP_ENV, NP_USE_INFERENCE, NP_USE_TRAINING, NP_N_PROFILES,
    NP_N_FAMILIES, NP_N_MEASURED_VENDORS, NP_FAMILY_TRANSFORMER, NP_FAMILY_MAMBA1, NP_FAMILY_MAMBA2,
    NP_FAMILY_TRANSFORMER_BLOCK, np_profile_name, np_profile_index, np_registered, np_rejected_reason, np_row_status,
    np_row_product, np_row_quality_note, np_row_quality_count, np_row_quality_text, np_row_quality_value, np_row_use,
    np_family_name, np_row_computes, np_row_computes_all, np_row_default_for, np_measured, np_measured_vendor,
    np_canonical, np_use, np_family, np_available, np_default, np_set_default, np_speed_notices, np_speed_text,
    np_measured_json, np_profiles_json, np_strip,
)
from core.native_json_value import JsonDoc, json_parse
from training.byte_lm_checkpoint_codec import byte_state_fields_check
from transformer.hf_config_plan import hf_plan_for
from transformer.causal_lm_core import (
    CausalCoreModel, CausalTensor, causal_plan_view, causal_plan_checkpoint_names, causal_core_build,
    causal_core_allocate, causal_core_forward, _profile_code,
)

comptime _REJECTED_N = 2
comptime _V = 260
comptime _D = 8
# the tiny llama model of checks/native_tests/causal_lm_core_check.mojo (a TestSuite file with main(), so its helpers
# are restated here, not imported: AGENTS.md part 6)
comptime _CONFIG = ('{"model_type": "llama", "hidden_size": 8, "num_attention_heads": 2, "num_key_value_heads": 2, '
                    '"intermediate_size": 16, "num_hidden_layers": 1, "vocab_size": 260, "rms_norm_eps": 1e-06, '
                    '"max_position_embeddings": 64, "tie_word_embeddings": false}')


def _rejected(i: Int) -> String:
    """The old REJECTED's names (dropped 2026-09-29)."""
    return String("int8_v1") if i == 0 else String("fixed15_int8_attention_v1")


def _versioned(name: String) -> Bool:
    """`stem, _, version = name.rpartition("_v")`: a stem and an all-digit version."""
    var at = name.rfind("_v")
    if at <= 0:
        return False
    var tail = String(name[byte=at + 2:name.byte_length()])
    if tail.byte_length() == 0:
        return False
    var bytes = tail.as_bytes()
    for i in range(len(bytes)):  # small-loop(the digits of one short name)
        if bytes[i] < 48 or bytes[i] > 57:
            return False
    return True


def _canonical_refusal(name: String) -> String:
    var got = String("<no refusal>")
    try:
        _ = np_canonical(name, String("numeric_profile"))
    except error:
        got = String(error)
    return got^


# ---- the registry (pure functions; old test functions named in each case)


def _registry_case(index: Int) raises:
    var label = "numeric profile registry case " + String(index)
    if index == 0:
        # test_the_defaults_per_use_and_family, test_the_chosen_names_are_registered
        require(String(NP_BASELINE) == "fp32_v1" and String(NP_TRAINING_DEFAULT) == "fp32_v1", label + ": baseline")
        require(String(NP_DEFAULT) == "fixed15_v1", label + ": the inference default is " + String(NP_DEFAULT))
        require(NP_N_PROFILES == 2 and np_profile_name(0) == "fp32_v1" and np_profile_name(1) == "fixed15_v1",
                label + ": the registered names are not [fp32_v1, fixed15_v1] in that order")
        require(np_registered() == "fp32_v1, fixed15_v1", label + ": registered '" + np_registered() + "'")
        require(np_row_status(0) == "baseline" and np_row_status(1) == "experimental", label + ": status")
        require(np_row_use(1, NP_USE_INFERENCE) and not np_row_use(1, NP_USE_TRAINING),
                label + ": fixed15_v1 must infer and not train")
        require(np_row_use(0, NP_USE_INFERENCE) and np_row_use(0, NP_USE_TRAINING), label + ": fp32_v1 must do both")
        for i in range(NP_N_PROFILES):  # small-loop(the two rows)
            require(np_row_use(i, NP_USE_INFERENCE) or not np_row_use(i, NP_USE_TRAINING),
                    label + ": a row trains that cannot infer")
        var profiles = np_profiles_json()
        require('"name": "fixed15_v1", "default": true, "training_default": false' in profiles,
                label + ": fixed15_v1 is not the one default record")
        require('"name": "fp32_v1", "default": false, "training_default": true' in profiles,
                label + ": fp32_v1 is not the one training-default record")
    elif index == 1:
        # test_the_defaults_per_use_and_family: the default reaches the transformer models only; training never
        # sees the inference default
        var d = np_profile_index(String(NP_DEFAULT))
        for f in range(NP_N_FAMILIES):  # small-loop(the four families)
            var resolved = String(NP_DEFAULT) if np_row_default_for(d, f) else String(NP_BASELINE)
            var want = String("fixed15_v1") if f == NP_FAMILY_TRANSFORMER else String("fp32_v1")
            require(resolved == want, label + ": family " + np_family_name(f) + " resolves " + resolved)
            var t = np_profile_index(String(NP_TRAINING_DEFAULT))
            require(np_row_use(t, NP_USE_TRAINING) and np_profile_name(t) == "fp32_v1",
                    label + ": the training default of " + np_family_name(f))
        # the default_for families are a subset of the computes families
        for i in range(NP_N_PROFILES):  # small-loop(the two rows)
            for f in range(NP_N_FAMILIES):  # small-loop(the four families)
                require(not np_row_default_for(i, f) or np_row_computes(i, f),
                        label + ": a row is the default of a family it does not compute")
    elif index == 2:
        # test_the_defaults_per_use_and_family: an unknown family is a ValueError naming the families
        var got = String("<no refusal>")
        try:
            _ = np_family(String("gru"))
        except error:
            got = String(error)
        require(got == "ValueError: mojolearn: family must be one of ('transformer', 'mamba1', 'mamba2', "
                + "'transformer_block') or None, got 'gru'", label + ": '" + got + "'")
        require(np_family(String("mamba2")) == NP_FAMILY_MAMBA2, label + ": mamba2")
    elif index == 3:
        # test_a_named_profile_is_honored_or_refused_by_family (the row's computes; the refusal is the model's)
        require(np_row_computes_all(0), label + ": fp32_v1 computes every family")
        require(np_row_computes(1, NP_FAMILY_TRANSFORMER) and np_row_computes(1, NP_FAMILY_TRANSFORMER_BLOCK),
                label + ": fixed15_v1 must compute the transformer and transformer_block families")
        require(not np_row_computes(1, NP_FAMILY_MAMBA1) and not np_row_computes(1, NP_FAMILY_MAMBA2),
                label + ": fixed15_v1 must not compute the Mamba families")
    elif index == 4:
        # test_every_name_carries_a_version_and_there_is_no_unversioned_alias
        for i in range(NP_N_PROFILES):  # small-loop(the two rows)
            require(_versioned(np_profile_name(i)), label + ": " + np_profile_name(i) + " has no version")
        for i in range(_REJECTED_N):  # small-loop(the two rejected names)
            require(_versioned(_rejected(i)), label + ": " + _rejected(i) + " has no version")
        var bare: List[String] = [String("fp32"), String("fixed15"), String("fixed15_int8_attention"),
                                  String("int8"), String("fp32.v1"), String("FP32_V1")]
        for i in range(len(bare)):  # small-loop(six bare names)
            var got = _canonical_refusal(bare[i])
            require(got.startswith("ValueError: mojolearn: numeric_profile="), label + ": " + bare[i] + " gave '"
                    + got + "'")
        require(np_canonical(String("  fp32_v1 "), String("numeric_profile")) == "fp32_v1",
                label + ": a padded name is not stripped")
    elif index == 5:
        # test_an_unregistered_name_is_refused_with_the_registered_names
        var bad: List[String] = [String("fp32"), String("fp32_v2"), String("bf16"), String("fast"), String(""),
                                 String("identical")]
        for i in range(len(bad)):  # small-loop(six unregistered names)
            var got = _canonical_refusal(bad[i])
            require(got.startswith("ValueError:") and "fp32_v1" in got and "fixed15_v1" in got,
                    label + ": '" + bad[i] + "' gave '" + got + "'")
    elif index == 6:
        # test_what_failed_quality_is_not_offered_and_says_why
        for i in range(_REJECTED_N):  # small-loop(the two rejected names)
            var name = _rejected(i)
            var reason = np_rejected_reason(name)
            require(reason.startswith("MEASURED") or reason.startswith("DROPPED"), label + ": " + name + " reason '"
                    + reason + "'")
            require(np_profile_index(name) < 0, label + ": " + name + " is both offered and rejected")
            require(not ('"name": "' + name + '"') in np_profiles_json(), label + ": " + name + " is listed")
            var got = _canonical_refusal(name)
            require(got.startswith("ValueError:") and "not offered" in got and reason in got,
                    label + ": " + name + " gave '" + got + "'")
        require("32.2 percent" in _canonical_refusal(String("int8_v1")), label + ": the int8 measurement is not named")
    elif index == 7:
        # test_a_profile_says_which_gemm_each_product_family_runs
        var profiles = np_profiles_json()
        for i in range(NP_N_PROFILES):  # small-loop(the two rows)
            var gemm = np_row_product(i)
            require(gemm.startswith("mojolearn.identical.gemm."), label + ": " + gemm)
            var at = gemm.rfind(".v")
            require(at > 0 and _versioned(String(gemm[byte=0:at]) + "_v" + String(gemm[byte=at + 2:gemm.byte_length()])),
                    label + ": " + gemm + " has no version")
            require(not ("int8" in gemm), label + ": " + np_profile_name(i) + " runs an int8 GEMM")
            require(('"products": {"projections": "' + gemm + '", "attention": "' + gemm + '"}') in profiles,
                    label + ": the record of " + np_profile_name(i) + " does not name both product families")
        require('"name": "fp32_v1", "default": false, "training_default": true, "status": "baseline", "products": '
                + '{"projections": "mojolearn.identical.gemm.fp32.v1", "attention": '
                + '"mojolearn.identical.gemm.fp32.v1"}, "inference": true, "training": true, "computes": null'
                in profiles, label + ": the fp32_v1 record")
    elif index == 8:
        # test_a_measured_quality_is_a_number_per_text_and_under_the_bar
        for i in range(NP_N_PROFILES):  # small-loop(the two rows)
            require(np_row_quality_note(i).byte_length() > 0, label + ": no quality note for " + np_profile_name(i))
            for k in range(np_row_quality_count(i)):  # small-loop(a row's measured texts)
                require(np_row_quality_text(i, k).byte_length() > 0 and abs(np_row_quality_value(i, k)) < 0.01,
                        label + ": quality " + String(k) + " of " + np_profile_name(i))
        require(np_row_quality_count(1) == 2 and np_row_quality_text(1, 0) == "enwik8, last 1 MB"
                and np_row_quality_value(1, 0) == 0.000006 and np_row_quality_text(1, 1) == "pile_github"
                and np_row_quality_value(1, 1) == 0.000033, label + ": fixed15_v1's quality")
    elif index == 9:
        # test_training_is_its_own_gate (the core's `_available`), the use refusal
        var got = String("<no refusal>")
        try:
            _ = np_available(String("fixed15_v1"), String("a trainer"), NP_USE_TRAINING)
        except error:
            got = String(error)
        require(got.startswith("NotImplementedError:") and "a trainer" in got and "fixed15_v1" in got
                and "refused for training" in got and "available for inference" in got, label + ": '" + got + "'")
        require(np_available(String("fixed15_v1"), String("x"), NP_USE_INFERENCE) == "fixed15_v1",
                label + ": fixed15_v1 for inference")
        require(np_available(String("fp32_v1"), String("x"), NP_USE_TRAINING) == "fp32_v1", label + ": fp32_v1 trains")
        got = String("<no refusal>")
        try:
            _ = np_use(String("fine-tuning"))
        except error:
            got = String(error)
        require(got == "ValueError: mojolearn: use must be one of ('inference', 'training'), got 'fine-tuning'",
                label + ": '" + got + "'")
    elif index == 10:
        # test_measured_rows_are_only_what_was_measured
        for k in range(NP_N_MEASURED_VENDORS):  # small-loop(three vendors)
            var vendor = np_measured_vendor(k)
            require(not np_measured(0, vendor).found, label + ": fp32_v1 has a measured row on " + vendor)
            var row = np_measured(1, vendor)
            require(row.found and row.over_low > 0.0 and row.over_low <= row.over_high, label + ": " + vendor)
            require(row.box.byte_length() > 0 and row.what.byte_length() > 0 and row.source.byte_length() > 0,
                    label + ": an empty field on " + vendor)
        require(np_measured(1, String("cuda")).over_high < 1.0, label + ": quicker on NVIDIA")
        require(np_measured(1, String("hip")).over_high < 1.0, label + ": quicker on AMD")
        require(np_measured(1, String("metal")).over_low > 1.0, label + ": slower on Apple")
        require(np_measured_json(String("fp32_v1"), False, String("")) == "{}", label + ": fp32_v1's rows")
        require(np_measured_json(String("fixed15_v1"), True, String("no-such-vendor")) == "null",
                label + ": a vendor not measured")
        require('"name": "fp32_v1"' in np_profiles_json() and '"measured": {}}' in np_profiles_json(),
                label + ": fp32_v1's record has measured rows")
    elif index == 11:
        # test_the_shipped_apple_row_warns_on_apple (the warning's words; once-per-process: the process suite)
        var text = np_speed_text(1 * NP_N_MEASURED_VENDORS + 2)
        require("'fixed15_v1'" in text and "numeric_profile='fp32_v1'" in text and "M3 Ultra" in text
                and "MOJOLEARN_NUMERIC_PROFILE=fp32_v1" in text, label + ": '" + text + "'")
    else:
        # test_a_trainer_state_with_no_field_loads_under_the_new_default: a trainer state carrying fixed15_v1 is
        # refused by name, naming the arithmetic training computes under; the same keys without it pass the field
        # check (the C form: the four arrays beside the text)
        var keys = String('"schema": 0, "profile": 0, "numeric_mode": 0, "parameter_names": 0, "parameter_shapes": 0, '
                          + '"parameter_offsets": 0, "completed_steps": 0, "next_batch_index": 0, "config": 0, '
                          + '"data_schedule": 0')
        for carried in range(2):  # small-loop(without, then with the field)
            var text = "{" + keys + (String(', "numeric_profile": "fixed15_v1"}') if carried == 1 else String("}"))
            var raw = List[UInt8]()
            var bytes = text.as_bytes()
            for i in range(len(bytes)):  # small-loop(one short JSON text)
                raw.append(bytes[i])
            var doc = JsonDoc()
            var root = json_parse(doc, raw)
            var got = String("<no refusal>")
            try:
                byte_state_fields_check(doc, root, False)
            except error:
                got = String(error)
            if carried == 0:
                require(got == "<no refusal>", label + ": a state with no field was refused: '" + got + "'")
            else:
                require(got.startswith("ValueError:") and "fixed15_v1" in got and "fp32_v1" in got,
                        label + ": '" + got + "'")


def test_parity_numeric_profile_registry() raises:
    check_cases("parity numeric profile registry", 13, _registry_case)


# ---- the models (each case builds its own tiny model)


def _plan_text() raises -> String:
    var bytes = hf_plan_for(String(_CONFIG))
    return String(StringSlice(unsafe_from_utf8=Span(bytes)))


def _shape_of(name: String) -> List[Int]:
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
    """The tiny llama model (a norm weight 1, every other weight ((k * 7 + t * 3) % 13 - 6) / 16), under `profile`
    when `given`, else naming nothing (the default)."""
    var plan = _plan_text()
    var p = causal_plan_view(plan)
    var names = causal_plan_checkpoint_names(p)
    var tensors = Dict[String, CausalTensor]()
    for t in range(len(names)):  # small-loop(the tiny model's tensors)
        var shape = _shape_of(names[t])
        var n = 1
        for a in range(len(shape)):  # small-loop(a tensor's rank)
            n *= shape[a]
        var data = List[Float32](capacity=n)
        var ones = len(shape) == 1
        for k in range(n):  # small-loop(one tiny tensor's words)
            data.append(Float32(1.0) if ones else Float32(((k * 7 + t * 3) % 13) - 6) / Float32(16.0))
        tensors[names[t]] = CausalTensor(shape^, data^)
    var m = causal_core_build(p, tensors^, String("float32"), False, 0, String(""), profile, given, List[String](),
                              plan, -1)
    m.model_id = 1
    return m^


def _forward(mut m: CausalCoreModel, ids: List[Int32], b: Int, l: Int) raises -> List[Float32]:
    """Logits of a fresh state (b x l x vocabulary)."""
    var st = causal_core_allocate(m, b, l)
    var logits = List[Float32](length=b * l * _V, fill=Float32(0))
    causal_core_forward(m, st, ids, b, l, Int(logits.unsafe_ptr()))
    _ = st.positions  # kept past the forward that wrote through the logits' address (AGENTS.md part 6)
    return logits^


def _rows(src: List[Float32], first: Int, count: Int) -> List[Float32]:
    var out = List[Float32](capacity=count * _V)
    for i in range(first * _V, (first + count) * _V):  # small-loop(a few rows of logits)
        out.append(src[i])
    return out^


def _model_case(index: Int) raises:
    var label = "numeric profile model case " + String(index)
    var five: List[Int32] = [1, 7, 3, 11, 5]
    if index == 0:
        # test_every_family_under_the_default (transformer): naming nothing computes fixed15_v1 exactly as naming it,
        # reports it, and differs from fp32_v1
        var unnamed = _model(String(""), False)
        var named = _model(String("fixed15_v1"), True)
        var ref32 = _model(String("fp32_v1"), True)
        require(unnamed.profile == "fixed15_v1", label + ": an unnamed transformer reports " + unnamed.profile)
        require(named.profile == "fixed15_v1" and ref32.profile == "fp32_v1", label + ": named profiles")
        var a = _forward(unnamed, five, 1, 5)
        var b = _forward(named, five, 1, 5)
        var c = _forward(ref32, five, 1, 5)
        assert_same_words[DType.float32](a, b, label + ": the default against fixed15_v1 named")
        var differ = False
        for i in range(len(a)):  # small-loop(the logits of one tiny forward)
            if a[i] != c[i]:
                differ = True
        require(differ, label + ": the default computed fp32_v1's bits")
    elif index == 1:
        # test_every_family_under_the_default: decode == prefill under the default, bit for bit
        var m = _model(String(""), False)
        var whole = _forward(m, five, 1, 5)
        var st = causal_core_allocate(m, 1, 8)
        var prefix: List[Int32] = [1, 7, 3]
        var pre = List[Float32](length=3 * _V, fill=Float32(0))
        causal_core_forward(m, st, prefix, 1, 3, Int(pre.unsafe_ptr()))
        var s3: List[Int32] = [11]
        var s4: List[Int32] = [5]
        var step3 = List[Float32](length=_V, fill=Float32(0))
        var step4 = List[Float32](length=_V, fill=Float32(0))
        causal_core_forward(m, st, s3, 1, 1, Int(step3.unsafe_ptr()))
        causal_core_forward(m, st, s4, 1, 1, Int(step4.unsafe_ptr()))
        _ = st.positions
        assert_same_words[DType.float32](pre, _rows(whole, 0, 3), label + ": prefill rows")
        assert_same_words[DType.float32](step3, _rows(whole, 3, 1), label + ": decode step 3")
        assert_same_words[DType.float32](step4, _rows(whole, 4, 1), label + ": decode step 4")
    elif index == 2:
        # test_every_family_under_the_default: the batch invariant under the default
        var m = _model(String(""), False)
        var batch: List[Int32] = [1, 7, 3, 11, 5, 2, 9, 2, 4, 8]
        var both = _forward(m, batch, 2, 5)
        var second: List[Int32] = [2, 9, 2, 4, 8]
        assert_same_words[DType.float32](_forward(m, five, 1, 5), _rows(both, 0, 5), label + ": row 0 alone")
        assert_same_words[DType.float32](_forward(m, second, 1, 5), _rows(both, 5, 5), label + ": row 1 alone")
    else:
        # test_the_defaults_per_use_and_family, test_a_named_profile_is_honored_or_refused_by_family (the Mamba
        # families): naming nothing is fp32_v1, fp32_v1 named is honoured, fixed15_v1 named is refused by name
        require(_profile_code(String("transformer"), String(""), False, -1) == "fixed15_v1", label + ": transformer")
        var families: List[String] = [String("mamba1"), String("mamba2")]
        for i in range(len(families)):  # small-loop(the two Mamba families)
            var fam = families[i]
            require(_profile_code(fam, String(""), False, -1) == "fp32_v1", label + ": " + fam + " default")
            require(_profile_code(fam, String("fp32_v1"), True, -1) == "fp32_v1", label + ": " + fam + " fp32_v1")
            var got = String("<no refusal>")
            try:
                _ = _profile_code(fam, String("fixed15_v1"), True, -1)
            except error:
                got = String(error)
            require(got.startswith("NotImplementedError:") and "fixed15_v1" in got and fam in got,
                    label + ": " + fam + " gave '" + got + "'")


def test_parity_numeric_profile_models() raises:
    check_cases("parity numeric profile models", 4, _model_case)


# ---- the process defaults and the once-per-process warning (one process slot each: in order)


def _process_case(index: Int) raises:
    var label = "numeric profile process case " + String(index)
    if index == 0:
        # test_the_package_exports_the_selector_and_it_is_not_the_mode, test_an_unavailable_profile_is_refused_by_
        # name_and_never_widened, test_training_is_its_own_gate: the defaults, a set returns the previous, a refused
        # set leaves the default where it was
        if np_strip(getenv(String(NP_ENV))).byte_length() == 0:
            require(np_default(NP_USE_INFERENCE) == "fixed15_v1", label + ": the inference default")
        require(np_default(NP_USE_TRAINING) == "fp32_v1", label + ": the training default")
        var before = np_default(NP_USE_INFERENCE)
        require(np_set_default(String("fp32_v1"), NP_USE_INFERENCE) == before, label + ": set returns the previous")
        require(np_default(NP_USE_INFERENCE) == "fp32_v1", label + ": the set did not read back")
        var got = String("<no refusal>")
        try:
            _ = np_set_default(String("fixed15_v1"), NP_USE_TRAINING)
        except error:
            got = String(error)
        require(got.startswith("NotImplementedError:") and "fixed15_v1" in got, label + ": '" + got + "'")
        require(np_default(NP_USE_TRAINING) == "fp32_v1", label + ": a refused set moved the training default")
        got = String("<no refusal>")
        try:
            _ = np_set_default(String("int8_v1"), NP_USE_INFERENCE)
        except error:
            got = String(error)
        require(got.startswith("ValueError:") and "not offered" in got, label + ": '" + got + "'")
        require(np_default(NP_USE_INFERENCE) == "fp32_v1", label + ": a refused set moved the inference default")
        require(np_set_default(before, NP_USE_INFERENCE) == "fp32_v1", label + ": restoring returns the previous")
    elif index == 1:
        # test_the_escape_hatch_gives_fp32_v1_everywhere: the process default set to fp32_v1 reaches a transformer
        # model that names nothing (its bits are fp32_v1's)
        var before = np_default(NP_USE_INFERENCE)
        _ = np_set_default(String("fp32_v1"), NP_USE_INFERENCE)
        var profile = String("<not built>")
        var same = False
        try:
            var unnamed = _model(String(""), False)
            var ref32 = _model(String("fp32_v1"), True)
            profile = unnamed.profile.copy()
            var ids: List[Int32] = [1, 7, 3, 11, 5]
            var a = _forward(unnamed, ids, 1, 5)
            var c = _forward(ref32, ids, 1, 5)
            same = len(a) == len(c)
            for i in range(len(a)):  # small-loop(the logits of one tiny forward)
                if a[i] != c[i]:
                    same = False
        finally:
            _ = np_set_default(before, NP_USE_INFERENCE)
        require(profile == "fp32_v1" and same, label + ": under the process default fp32_v1 an unnamed transformer "
                + "model reports '" + profile + "' and its bits equal fp32_v1's: " + String(same))
    else:
        # test_a_profile_measured_slower_here_warns_once_and_still_resolves, test_the_shipped_apple_row_warns_on_apple:
        # once per (profile, vendor) per process, only where the low end of the measured range is above 1, never for
        # the baseline (this suite is the only caller of the warning slot in this binary)
        var first = np_speed_notices(String("fixed15_v1"), String("metal"))
        require(len(first) == 1 and first[0] == 1 * NP_N_MEASURED_VENDORS + 2, label + ": the first Apple model")
        require(len(np_speed_notices(String("fixed15_v1"), String("metal"))) == 0, label + ": warned twice")
        var silent: List[String] = [String("cuda"), String("hip"), String("no-such-vendor"), String("cpu")]
        for i in range(len(silent)):  # small-loop(four vendors that are not slower)
            require(len(np_speed_notices(String("fixed15_v1"), silent[i])) == 0, label + ": warned on " + silent[i])
        require(len(np_speed_notices(String("fp32_v1"), String("metal"))) == 0, label + ": the baseline warned")


def test_parity_numeric_profile_process() raises:
    check_cases_serial("parity numeric profile process", 3, _process_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
