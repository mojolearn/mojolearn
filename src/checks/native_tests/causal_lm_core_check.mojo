# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The CausalLM in core (lane lm3b, 2026-12-07): transformer/causal_lm_core.mojo on a tiny in-memory llama model (hidden
8, two heads, one layer, vocabulary 260, integer-arithmetic weights exact in float32; its plan is the core planner's
answer for its config, transformer/hf_config_plan.mojo `hf_plan_for`). Every expectation is a property the Python
class documents (bindings/mojolearn/models/causal_lm.py), never this code's output:

  0  greedy generate keeps the prompt and its first new id is the argmax of forward's last logits row (lowest id on
     a tie: the generate docstring)
  1  a stream read in pieces gives the ids generate gives ("Read size does not change sampled ids"), and also with
     sampling and a seed
  2  forward of the prompt on a state then step of the next id equals forward of the longer sequence at its last row
     (the state carries the sequence; to 1e-4)
  3  digest_ is the same for two builds of the same weights and moves when one weight moves
  4  a checkpoint of a stream taken after one read, resumed, reads the ids the uninterrupted stream reads; it holds
     the Python dict's keys; a moved count is refused by the checksum (lane lm3c)
  5  the position rule: a state of capacity 3 refuses a forward of 4 tokens in the door's words
  6  CausalLMState from named arrays steps as the state whose arrays it took; a wrong shape is refused (lane lm3c)
  7  the per-part numeric_profile dict: canonical form, mask, the block family's parts, the model's parts (lane lm3c)
  8  the state's kept forward plan (lane causal-routes): two steps after a forward (the second runs on the plan the
     first built) equal forward of the whole sequence at its last row (to 1e-4); the CPU column's route is the local
     walk (the door's rule: no resident session image on a CPU column)

The cases are independent (each builds its own model) and run across the host cores.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from transformer.hf_config_plan import hf_plan_for
from transformer.causal_lm_core import (
    CausalCoreModel, CausalCoreState, CausalCoreStream, CausalOptions, CausalTensor, causal_plan_view,
    causal_plan_checkpoint_names, causal_core_build, causal_core_allocate, causal_core_forward, causal_core_read_ids,
    causal_core_generate, causal_stream_new, causal_core_digest, causal_stream_snapshot, causal_stream_resume,
    CausalCkField, CausalNamedArray, causal_core_state_from_named,
)
from core.member_dtypes import MEMBER_F32, MEMBER_I64
from transformer.numeric_profile_spec import np_spec_resolve, NP_FAMILY_TRANSFORMER, NP_FAMILY_BLOCK
from transformer.causal_route_core import CAUSAL_CORE_ROUTE_LOCAL

comptime CAUSAL_CASES = 9
comptime _V = 260
comptime _D = 8
comptime _CONFIG = ('{"model_type": "llama", "hidden_size": 8, "num_attention_heads": 2, "num_key_value_heads": 2, '
                    '"intermediate_size": 16, "num_hidden_layers": 1, "vocab_size": 260, "rms_norm_eps": 1e-06, '
                    '"max_position_embeddings": 64, "tie_word_embeddings": false}')


def _plan_text() raises -> String:
    var bytes = hf_plan_for(String(_CONFIG))
    return String(StringSlice(unsafe_from_utf8=Span(bytes)))


def _shape_of(name: String) -> List[Int]:
    """The llama tensors of the tiny config (the smoke part's model, capi/tests/smoke_p3lm3.h)."""
    if name == "model.embed_tokens.weight" or name == "lm_head.weight":
        return [_V, _D]
    if name.endswith("layernorm.weight") or name == "model.norm.weight":
        return [_D]
    if name.endswith("gate_proj.weight") or name.endswith("up_proj.weight"):
        return [16, _D]
    if name.endswith("down_proj.weight"):
        return [_D, 16]
    return [_D, _D]


def _model(nudge: Bool) raises -> CausalCoreModel:
    return _model_with(nudge, String("fp32_v1"), -1)


def _model_profile(profile: String, mask: Int) raises -> CausalCoreModel:
    return _model_with(False, profile, mask)


def _views(fields: List[CausalCkField]) -> List[CausalNamedArray]:
    """The checkpoint's fields as the caller's named arrays (views)."""
    var out = List[CausalNamedArray]()
    for ref f in fields:  # small-loop(the checkpoint's fields)
        out.append(CausalNamedArray(f.name.copy(), Int(f.data.unsafe_ptr()), f.shape.copy(), f.dtype))
    return out^


def _model_with(nudge: Bool, profile: String, mask: Int) raises -> CausalCoreModel:
    """The tiny model: a norm weight is 1, every other weight ((k * 7 + t * 3) % 13 - 6) / 16 (t the tensor's index in
    checkpoint order); `nudge` adds 1/16 to the embedding's first word."""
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
        if nudge and t == 0:
            data[0] += Float32(0.0625)
        tensors[names[t]] = CausalTensor(shape^, data^)
    var m = causal_core_build(p, tensors^, String("float32"), False, 0, String(""), profile, True,
                              List[String](), plan, mask)
    m.model_id = 1
    return m^


def _prompt() -> List[Int32]:
    var p: List[Int32] = [1, 2, 3]
    return p^


def run_case(index: Int) raises:
    var label = "causal_lm_core case " + String(index)
    var m = _model(False)
    var o = CausalOptions()
    if index == 0:
        var fresh = causal_core_allocate(m, 1, 3)
        var logits = List[Float32](length=3 * _V, fill=Float32(0))
        causal_core_forward(m, fresh, _prompt(), 1, 3, Int(logits.unsafe_ptr()))
        var best = 0
        for k in range(1, _V):  # small-loop(one row of logits)
            if logits[2 * _V + k] > logits[2 * _V + best]:
                best = k
        var wrote = 0
        var ids = causal_core_generate(m, _prompt(), 1, 3, 4, o, wrote)
        require(wrote == 4 and len(ids) == 7, label + ": generate wrote " + String(wrote))
        require(ids[0] == 1 and ids[1] == 2 and ids[2] == 3, label + ": the prompt changed")
        require(Int(ids[3]) == best, label + ": first new id " + String(ids[3]) + ", argmax " + String(best))
    elif index == 1:
        for sampled in range(3):  # small-loop(greedy, sampling with a seed, sampling under rules)
            if sampled == 2:
                o.rules.penalty = 1.5
                o.rules.ngram = 2
                o.rules.typical = 0.6
            if sampled == 1:
                o.greedy = False
                o.seed_given = True
                o.seed = UInt64(1234)
                o.temperature = 0.8
                o.top_k = 20
            var wrote = 0
            var whole = causal_core_generate(m, _prompt(), 1, 3, 6, o, wrote)
            var s = causal_stream_new(m, _prompt(), 1, 3, 6, o)
            var parts = List[Int32]()
            for _ in range(3):  # small-loop(three reads of two)
                parts.extend(causal_core_read_ids(m, s, 2))
            require(len(parts) == wrote, label + ": the stream read " + String(len(parts)) + " ids")
            for k in range(len(parts)):  # small-loop(the continuation's ids)
                require(parts[k] == whole[3 + k], label + ": read in pieces differs at " + String(k)
                        + (String(" (sampled)") if sampled > 0 else String("")))
    elif index == 2:
        var st = causal_core_allocate(m, 1, 8)
        var logits = List[Float32](length=3 * _V, fill=Float32(0))
        causal_core_forward(m, st, _prompt(), 1, 3, Int(logits.unsafe_ptr()))
        var next: List[Int32] = [7]
        var stepped = List[Float32](length=_V, fill=Float32(0))
        causal_core_forward(m, st, next, 1, 1, Int(stepped.unsafe_ptr()))
        var longer: List[Int32] = [1, 2, 3, 7]
        var fresh = causal_core_allocate(m, 1, 4)
        var whole = List[Float32](length=4 * _V, fill=Float32(0))
        causal_core_forward(m, fresh, longer, 1, 4, Int(whole.unsafe_ptr()))
        var worst = Float32(0)
        for k in range(_V):  # small-loop(one row of logits)
            worst = max(worst, abs(stepped[k] - whole[3 * _V + k]))
        require(worst < Float32(1e-4), label + ": step after forward differs by " + String(worst))
        require(st.positions == 4, label + ": positions " + String(st.positions))
        _ = len(logits)  # lane fix-neural: kept past the forward that wrote through its address (AGENTS.md part 6)
    elif index == 3:
        var again = _model(False)
        var moved = _model(True)
        var d0 = causal_core_digest(m)
        require(d0.byte_length() == 64, label + ": digest '" + d0 + "'")
        require(causal_core_digest(again) == d0, label + ": two builds of the same weights differ")
        require(causal_core_digest(moved) != d0, label + ": a moved weight leaves the digest")
    elif index == 4:
        # an n-gram size of 1: no id twice, so the resumed stream has to know the ids made before its checkpoint
        o.rules.ngram = 1
        var s = causal_stream_new(m, _prompt(), 1, 3, 6, o)
        var first = causal_core_read_ids(m, s, 2)
        var fields = causal_stream_snapshot(m, s)
        var rest = causal_core_read_ids(m, s, 4)
        var resumed = causal_stream_resume(m, _views(fields), 0, String(""))
        var again = causal_core_read_ids(m, resumed, 4)
        require(len(first) == 2 and len(again) == len(rest), label + ": resumed read " + String(len(again)) + " ids")
        for k in range(len(rest)):  # small-loop(the continuation's ids)
            require(again[k] == rest[k], label + ": resumed stream differs at " + String(k))
            require(again[k] != first[0] and again[k] != first[1] and (again[k] < 1 or again[k] > 3),
                    label + ": resumed stream repeats id " + String(again[k]))
        # the Python form's keys (GenerationStream.state_dict's dict) and a moved count refused by the checksum
        var want: List[String] = [String("schema"), String("sampling_policy"), String("model"), String("maximum"),
                                  String("produced"),
                                  String("positions"), String("prompt"), String("current"), String("lengths"),
                                  String("finished"), String("text"), String("pending_bytes"), String("options"),
                                  String("generated"),
                                  String("layers.0.k_cache"), String("layers.0.v_cache"),
                                  String("layers.0.cached_tokens"), String("checksum")]
        for ref name in want:  # small-loop(the dict's keys)
            var found = False
            for ref f in fields:  # small-loop(the checkpoint's fields)
                if f.name == name:
                    found = True
            require(found, label + ": the checkpoint lacks key " + name)
        for i in range(len(fields)):  # small-loop(the checkpoint's fields)
            if fields[i].name == "maximum":
                fields[i].data[0] = UInt8(5)
        var got = String("<no refusal>")
        try:
            _ = causal_stream_resume(m, _views(fields), 0, String(""))
        except error:
            got = String(error)
        # lane native-fix (2026-12-08): `_views` hands the core Int addresses into `fields`; named again here so the
        # fields outlive the resume that reads them (freed at their last named use, the refusal read freed bytes:
        # 'unsupported checkpoint schema' at de88929710)
        _ = len(fields)
        require(got == "generation: checkpoint checksum differs", label + ": a moved maximum gave '" + got + "'")
        # an earlier version's checkpoint (schema v1: its sampler is gone) is refused in words that name the schema
        for i in range(len(fields)):  # small-loop(the checkpoint's fields)
            if fields[i].name == "schema":
                fields[i].data[len(fields[i].data) - 1] = UInt8(0x31)  # '1': "mojolearn.generation.v1"
        var old = String("<no refusal>")
        try:
            _ = causal_stream_resume(m, _views(fields), 0, String(""))
        except error:
            old = String(error)
        _ = len(fields)
        require(old.startswith("generation: unsupported checkpoint schema 'mojolearn.generation.v1'"),
                label + ": a v1 checkpoint gave '" + old + "'")
    elif index == 6:
        # CausalLMState(batch_size, max_tokens, layers, owner) from named arrays: a state built from another state's
        # arrays and counters steps as that state steps (models/causal_lm.py:108: the layers ARE the state)
        var st = causal_core_allocate(m, 1, 8)
        var logits = List[Float32](length=3 * _V, fill=Float32(0))
        causal_core_forward(m, st, _prompt(), 1, 3, Int(logits.unsafe_ptr()))
        var counter = List[Int64](length=1, fill=Int64(st.layers[0].cached))
        var arrays = List[CausalNamedArray]()
        arrays.append(CausalNamedArray(String("0.k_cache"), Int(st.layers[0].pieces[0].unsafe_ptr()),
                                       [len(st.layers[0].pieces[0])], MEMBER_F32))
        arrays.append(CausalNamedArray(String("0.v_cache"), Int(st.layers[0].pieces[1].unsafe_ptr()),
                                       [len(st.layers[0].pieces[1])], MEMBER_F32))
        arrays.append(CausalNamedArray(String("0.cached_tokens"), Int(counter.unsafe_ptr()), List[Int](), MEMBER_I64))
        var made = causal_core_state_from_named(m, 1, 8, arrays)
        made.positions = 3  # Python's constructor starts at 0; the caller sets the positions its caches hold
        var next: List[Int32] = [7]
        var a = List[Float32](length=_V, fill=Float32(0))
        var b = List[Float32](length=_V, fill=Float32(0))
        causal_core_forward(m, st, next, 1, 1, Int(a.unsafe_ptr()))
        causal_core_forward(m, made, next, 1, 1, Int(b.unsafe_ptr()))
        for k in range(_V):  # small-loop(one row of logits)
            require(a[k] == b[k], label + ": the constructed state steps differently at " + String(k))
        _ = len(counter)
        var bad = List[CausalNamedArray]()
        bad.append(CausalNamedArray(String("0.k_cache"), Int(st.layers[0].pieces[0].unsafe_ptr()), [3], MEMBER_F32))
        var got = String("<no refusal>")
        try:
            _ = causal_core_state_from_named(m, 1, 8, bad)
        except error:
            got = String(error)
        require(got.startswith("TypeError: CausalLMState: layers[0].k_cache must be a float32 array"),
                label + ": a wrong shape gave '" + got + "'")
        _ = len(logits)  # lane fix-neural: kept past the forward that wrote through its address (AGENTS.md part 6)
        _ = st.positions  # lane fix-neural: `bad` views st's k_cache; st is kept past the refused construction
    elif index == 7:
        # the per-part numeric_profile dict (models/causal_lm.py load docstring; python/_numeric_profile.py resolve):
        # the canonical form drops overrides equal to the preset's, lm_head is not a TransformerBlock part
        var keys: List[String] = [String("preset"), String("lm_head"), String("q_proj")]
        var values: List[String] = [String("fixed15_v1"), String("fp32_v1"), String("fixed15_v1")]
        var spec = np_spec_resolve(keys, values, String("numeric_profile"), NP_FAMILY_TRANSFORMER)
        require(spec.canonical == "{'preset': 'fixed15_v1', 'lm_head': 'fp32_v1'}", label + ": '" + spec.canonical + "'")
        require(spec.mask == 511 - 128, label + ": mask " + String(spec.mask))
        var same: List[String] = [String("fp32_v1"), String("fp32_v1"), String("fp32_v1")]
        require(np_spec_resolve(keys, same, String("numeric_profile"), NP_FAMILY_TRANSFORMER).canonical == "fp32_v1",
                label + ": an all-preset dict is not the preset name")
        var got = String("<no refusal>")
        try:
            _ = np_spec_resolve(keys, values, String("numeric_profile"), NP_FAMILY_BLOCK)
        except error:
            got = String(error)
        require(got.startswith("ValueError: mojolearn: numeric_profile part 'lm_head' is not a part of the "
                               + "'transformer_block' family"), label + ": '" + got + "'")
        # a model built with the dict: the head computes in float32 (no head planes), the layers in fixed15
        var dict_model = _model_profile(String("{'preset': 'fixed15_v1', 'lm_head': 'fp32_v1'}"), spec.mask)
        require(not dict_model.head_packed and dict_model.layers[0].parts != 0,
                label + ": the dict's parts did not reach the model")
    elif index == 8:
        require(m.route == CAUSAL_CORE_ROUTE_LOCAL, label + ": the CPU column's route is " + String(m.route))
        var st = causal_core_allocate(m, 1, 8)
        var logits = List[Float32](length=3 * _V, fill=Float32(0))
        causal_core_forward(m, st, _prompt(), 1, 3, Int(logits.unsafe_ptr()))
        var first: List[Int32] = [7]
        var second: List[Int32] = [9]
        var stepped = List[Float32](length=_V, fill=Float32(0))
        causal_core_forward(m, st, first, 1, 1, Int(stepped.unsafe_ptr()))
        causal_core_forward(m, st, second, 1, 1, Int(stepped.unsafe_ptr()))
        var longer: List[Int32] = [1, 2, 3, 7, 9]
        var fresh = causal_core_allocate(m, 1, 5)
        var whole = List[Float32](length=5 * _V, fill=Float32(0))
        causal_core_forward(m, fresh, longer, 1, 5, Int(whole.unsafe_ptr()))
        var worst = Float32(0)
        for k in range(_V):  # small-loop(one row of logits)
            worst = max(worst, abs(stepped[k] - whole[4 * _V + k]))
        require(worst < Float32(1e-4), label + ": the second step on the kept plan differs by " + String(worst))
        require(st.positions == 5, label + ": positions " + String(st.positions))
        _ = len(logits)  # lane fix-neural: kept past the forward that wrote through its address (AGENTS.md part 6)
    else:
        var st = causal_core_allocate(m, 1, 3)
        var longer: List[Int32] = [1, 2, 3, 4]
        var logits = List[Float32](length=4 * _V, fill=Float32(0))
        var got = String("<no refusal>")
        try:
            causal_core_forward(m, st, longer, 1, 4, Int(logits.unsafe_ptr()))
        except error:
            got = String(error)
        require(got == "CausalLM: sequence exceeds allocated state capacity", label + ": '" + got + "'")
        _ = len(logits)  # lane fix-neural: kept past the refused forward that read its address (AGENTS.md part 6)


def _host_fixture(unit: Int) raises:
    run_case(unit)


def test_causal_lm_core() raises:
    check_cases("causal_lm_core", CAUSAL_CASES, _host_fixture)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
