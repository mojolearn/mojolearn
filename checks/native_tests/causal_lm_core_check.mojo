# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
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
  4  a checkpoint of a stream taken after one read, resumed, reads the ids the uninterrupted stream reads
  5  the position rule: a state of capacity 3 refuses a forward of 4 tokens in the door's words

The cases are independent (each builds its own model) and run across the host cores.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from transformer.hf_config_plan import hf_plan_for
from transformer.causal_lm_core import (
    CausalCoreModel, CausalCoreState, CausalCoreStream, CausalOptions, CausalTensor, causal_plan_view,
    causal_plan_checkpoint_names, causal_core_build, causal_core_allocate, causal_core_forward, causal_core_read_ids,
    causal_core_generate, causal_stream_new, causal_core_digest, causal_stream_snapshot, causal_stream_resume,
)

comptime CAUSAL_CASES = 6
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
    var m = causal_core_build(p, tensors^, String("float32"), False, 0, String(""), String("fp32_v1"), True,
                              List[String](), plan)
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
        for sampled in range(2):  # small-loop(greedy, then sampling with a seed)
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
                        + (String(" (sampled)") if sampled == 1 else String("")))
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
    elif index == 3:
        var again = _model(False)
        var moved = _model(True)
        var d0 = causal_core_digest(m)
        require(d0.byte_length() == 64, label + ": digest '" + d0 + "'")
        require(causal_core_digest(again) == d0, label + ": two builds of the same weights differ")
        require(causal_core_digest(moved) != d0, label + ": a moved weight leaves the digest")
    elif index == 4:
        var s = causal_stream_new(m, _prompt(), 1, 3, 6, o)
        var first = causal_core_read_ids(m, s, 2)
        var blob = causal_stream_snapshot(m, s)
        var rest = causal_core_read_ids(m, s, 4)
        var resumed = causal_stream_resume(m, blob, 0, String(""))
        var again = causal_core_read_ids(m, resumed, 4)
        require(len(first) == 2 and len(again) == len(rest), label + ": resumed read " + String(len(again)) + " ids")
        for k in range(len(rest)):  # small-loop(the continuation's ids)
            require(again[k] == rest[k], label + ": resumed stream differs at " + String(k))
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


def _host_fixture(unit: Int) raises:
    run_case(unit)


def test_causal_lm_core() raises:
    check_cases("causal_lm_core", CAUSAL_CASES, _host_fixture)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
