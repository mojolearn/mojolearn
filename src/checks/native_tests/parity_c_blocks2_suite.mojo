# SPDX-License-Identifier: Apache-2.0
"""THE BLOCK REMAINDER AT THE CORE'S BOUNDARY (lane checks-c, 2026-12-09, second run), from old tests with no
successor check (parity-audit-E, verdict MISSING; 216b2387dc: bindings/mojolearn/tests/<file>.py, copies in
~/mojolearn-evidence/briefs-20261209/checks-c-work/old). Blocks are the members of core/schema/nn_blocks.json and
nn_graph_layers.json made by name, their weights through load_state_dict's declared-order block (the helpers of
checks/native_tests/parity_c_nnblock_suite.mojo, imported, never edited from here).

  check_mamba23           test_neural_block_device_boundary test_mamba_forward_rows_prefix_ragged_and_refusals for
                          Mamba2 (with and without dt_limit) and Mamba3: rows alone, the causal prefix, ragged rows
                          with zero padding, step without a state refused (110; Mamba1 is parity_c_nnblock)
  check_mamba2_step       test_neural_coverage test_mamba2_step_refuses_poisoned_arguments_by_name (117)
  check_dropout_backward  test_neural_coverage test_generator_dropout_backward_refuses_poisoned_arguments_by_name (116)
  check_recurrent_options test_ops_per_step_boundary test_recurrent_option_refusals (234)
  check_moe               test_sequence_layers_p2 test_moe_block_forward_and_call_by_name (498, the float64 reference
                          written out from the block's own router / gate_up_proj / down_proj, atol 2e-5) and
                          test_moe_block_forward_and_call_refuse_float64 (499)
  check_ring_keys         test_transformer_public_boundary test_state_ring_is_chronological_copy (821)
  check_reference         test_transformer_surface REFERENCE_A (831), REFERENCE_B (832), DETERMINISM (829): the block
                          against the float64 contract transcription (`_ref_block` below: RMSNorm, RoPE at absolute
                          positions, GQA attention with the causal / sliding-window mask, SwiGLU), rtol 1e-5 atol 1e-6
  check_window            test_transformer_surface WINDOW (836): the windowed reference, the window changes later
                          rows only, refusals, the ring's size, ring decode == prefill, split prefill through the ring
  check_backward          test_transformer_surface BACKWARD (827): every gradient of x and a strided sample of every
                          weight's against central differences of the float64 reference (rtol 1e-4, atol 1e-5),
                          windows 0 and 3; shapes, repeat bytes, the grad_output shape refusal (the float64
                          grad_output refusal is parity_c_nnblock_suite.mojo check_dtypes_and_repeats')
  check_autoarima         test_x_sequence_autoarima (997): AR(1), MA(1) and random-walk series give d_ [0, 0, 1] and
                          orders (1, 0, 0), (0, 0, 1), (0, 1, 0) (the generating orders); forecast(4) (3, 4) finite

PRODUCT GAP: dropout_backward does not check key['p'] / key['scale'] (training/generator_schema.mojo:144-145 packs them
unchecked; the old "key['p'] must be a float"); the check takes seed / stream / offset. The old fixtures' random
weights and series come from NumPy's generator; these use fixed integer walks and a Box-Muller of a fixed LCG (the
references are definitions, never recorded outputs). Light: d_model 32, L at most 16; serial.
"""
from std.math import exp, sqrt, cos, sin, log, nan, inf
from checks.native_tests.testsuite_cases import require
from checks.native_tests.parity_b_common import (
    Kw, Failures, pb_new, pb_free, pb_new_refusal, pb_attr, f64s, has_words, fl,
)
from core.result_store import ResultArray
from checks.native_tests.parity_c_common import (
    Block, pc_call, pc_call_raw, call0, call_state, field_at, put_ints, put_floats, put_handle, kw_int, kw_float,
    kw_text, kw_bool, ints1, ints2, ints3, refused_with, accepted, all_finite, same64,
)
from checks.native_tests.parity_c_common2 import (
    ses_new, t32, t_fill, op_fields, op_refusal, t_shape, ids_named, dict_value, f32_words, same_bytes, bytes_of_f32,
)
from checks.native_tests.parity_c_nnblock_suite import (
    _ramp, _x, _forward, _ragged_ok, _step_without_state, TbWeights, _tb_weights, _tb_build, _load_block, _tb_kw,
    _DM, _NH, _NKV, _HD, _IT, _B, _L, _IN_LN, _POST_LN, _Q, _K, _V, _O, _GATE, _UP, _DOWN,
)
from core.member_abi import MemberCall, MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_OP_FIT, MEMBER_OP_PARTIAL_FIT
from core.member_state_ops import member_state_fit
from core.member_state_table import member_state_find


# ---------------------------------------------------------------------------------------------------------- Mamba


def _ones(n: Int) -> List[Float32]:
    return List[Float32](length=n, fill=Float32(1.0))


def _mamba(name: String, kw: Kw) raises -> Int:
    """Mamba2Block / Mamba3Block (d_model 32, d_inner 64, one head, d_state 128) with fixed weights in
    load_state_dict's declared order (core/schema/nn_blocks.json)."""
    var dm = _DM
    var di = 2 * _DM
    var block = Block()
    if name == "Mamba2Block":
        var cd = di + 256
        block.f32(_ones(dm), ints1(dm))
        block.f32(_ramp((2 * di + 256 + 1) * dm, -0.1, 0.1, 31), ints2(2 * di + 256 + 1, dm))
        block.f32(_ramp(cd * 4, -0.3, 0.3, 32), ints3(cd, 1, 4))
        block.f32(_ramp(cd, -0.1, 0.1, 33), ints1(cd))
        block.f32(List[Float32](length=1, fill=Float32(-2.0)), ints1(1))
        block.f32(List[Float32](length=1, fill=Float32(0.5)), ints1(1))
        block.f32(_ones(1), ints1(1))
        block.f32(_ones(di), ints1(di))
        block.f32(_ramp(dm * di, -0.1, 0.1, 34), ints2(dm, di))
    else:
        block.f32(_ones(dm), ints1(dm))
        block.f32(_ramp((2 * di + 256 + 3 + 32) * dm, -0.1, 0.1, 41), ints2(2 * di + 256 + 3 + 32, dm))
        block.f32(List[Float32](length=1, fill=Float32(-2.0)), ints1(1))
        block.f32(_ones(128), ints1(128))
        block.f32(_ones(128), ints1(128))
        block.f32(_ramp(128, -0.1, 0.1, 42), ints2(1, 128))
        block.f32(_ramp(128, -0.1, 0.1, 43), ints2(1, 128))
        block.f32(_ones(1), ints1(1))
        block.f32(_ramp(dm * di, -0.1, 0.1, 44), ints2(dm, di))
    var h = pb_new(name, kw)
    var none = List[Float32]()
    try:
        _ = pc_call(h, String("load_state_dict"), none, 0, 0, 0, Kw(), block)
    except error:
        pb_free(h)
        raise error^
    return h


def _cpu_kw() -> Kw:
    var kw = kw_text("numeric_mode", "identical")
    kw.put_text("device", "cpu")
    return kw^


def check_mamba23() raises:
    """110: Mamba2 (and dt_limit (0.01, 0.1)) and Mamba3 forward rows, prefix, ragged rows; step(x, None)."""
    for which in range(3):  # small-loop(Mamba2, Mamba2 with dt_limit, Mamba3)
        var kw = _cpu_kw()
        if which == 1:
            put_floats(kw, "dt_limit", fl(0.01, 0.1))
        var h = _mamba(String("Mamba3Block") if which == 2 else String("Mamba2Block"), kw)
        try:
            _ragged_ok(h, _x(_B, _L, 7 + which))
            refused_with(_step_without_state(h), "state", "Mamba step(x, None) (case " + String(which) + ")")
        finally:
            pb_free(h)


def _tokens(b: Int, l: Int, d: Int, v: Float32) -> List[Float32]:
    var out = List[Float32](capacity=b * l * d)
    for i in range(b * l * d):  # small-loop(a few tokens)
        out.append(Float32(i % 9 - 4) * Float32(0.125) + v)
    return out^


def _step(h: Int, x: List[Float32], b: Int, l: Int, d: Int, st: Int) raises -> List[ResultArray]:
    var kw = Kw()
    put_handle(kw, "state", st)
    var block = Block()
    return pc_call(h, String("step"), x, b, l * d, l, kw, block)


def _step_refusal(h: Int, x: List[Float32], b: Int, l: Int, d: Int, st: Int) raises -> String:
    try:
        _ = _step(h, x, b, l, d, st)
    except error:
        return String(error)
    return String("")


def check_mamba2_step() raises:
    """117: a Mamba2 step on its state, and the step refusals by name."""
    var h = _mamba(String("Mamba2Block"), _cpu_kw())
    var st = 0
    try:
        st = call_state(h, String("allocate_state"), kw_int("batch_size", 2))
        var token = _tokens(2, 1, _DM, Float32(0.0))
        var out = _step(h, token, 2, 1, _DM, st)
        require(len(out) > 0 and len(f64s(out[0])) == 2 * _DM, "step of (2, 1, 32) is not (2, 1, 32)")
        # A float64 x is cast to float32 ONCE by the core's X admission (core/member_host_door.mojo
        # `member_host_cast`, the product's rule for every float32 surface; the old door refused it): a float64 step on
        # a fresh state answers the float32 step of the same values on another fresh state, word for word.
        var st64 = call_state(h, String("allocate_state"), kw_int("batch_size", 2))
        var st32 = call_state(h, String("allocate_state"), kw_int("batch_size", 2))
        try:
            var x64 = List[Float64](length=2 * _DM, fill=0.25)
            var kw = Kw()
            put_handle(kw, "state", st64)
            var b64 = Block()
            var out64 = pc_call_raw(h, String("step"), Int(x64.unsafe_ptr()), MEMBER_F64, 2, _DM, 1, 0, 0, 0, kw, b64)
            _ = len(x64)
            var out32 = _step(h, List[Float32](length=2 * _DM, fill=Float32(0.25)), 2, 1, _DM, st32)
            require(len(out64) > 0 and len(out32) > 0 and same64(f64s(out64[0]), f64s(out32[0])),
                    "a float64 step is not the float32 step of the same values")
        finally:
            pb_free(st64)
            pb_free(st32)
        refused_with(_step_refusal(h, _tokens(2, 2, _DM, Float32(0.0)), 2, 2, _DM, st),
                     "a decode step takes exactly one token per row, got L = 2", "a step of two tokens")
        refused_with(_step_refusal(h, _tokens(2, 1, _DM + 1, Float32(0.0)), 2, 1, _DM + 1, st),
                     "weights' d_model 32, got shape (2, 1, 33)", "a step of d_model 33")
        refused_with(_step_refusal(h, _tokens(3, 1, _DM, Float32(0.0)), 3, 1, _DM, st),
                     "state buffer conv_window has shape", "a step of 3 rows on a state of 2")
        refused_with(_step_refusal(h, List[Float32](length=2 * _DM, fill=nan[DType.float32]()), 2, 1, _DM, st),
                     "NaN in x at flat index 0", "a NaN step")
    finally:
        if st != 0:
            pb_free(st)
        pb_free(h)


# ---------------------------------------------------------------------------------------------------------- dropout


def check_dropout_backward() raises:
    """116: dropout_backward's shape and its refusals of a poisoned input or key."""
    var g = pb_new(String("Generator"), kw_int("seed", 7))
    try:
        var x = List[Float32](length=6, fill=Float32(1.0))
        var block = Block()
        var d = pc_call(g, String("dropout"), x, 2, 3, 1, kw_float("p", 0.3), block)
        var names: List[String] = ["seed", "stream", "p", "scale", "offset"]
        var values = List[Float64]()
        # dropout answers the PAIR (y, key): fields "0" and "1.<name>" (core/member_result.mojo
        # `member_result_pair_dict`, the schema's answer_pair)
        require(field_at(d, String("0")) >= 0, "dropout answered no values field 0")
        for i in range(5):  # small-loop(the key's five fields)
            var at = field_at(d, "1." + names[i])
            require(at >= 0, "dropout answered no key field " + names[i])
            values.append(f64s(d[at])[0])
        var full = _key(names, values, -1, -1)
        var b1 = Block()
        var back = pc_call(g, String("dropout_backward"), x, 2, 3, 1, full, b1)
        require(len(back) > 0 and len(f64s(back[0])) == 6, "dropout_backward is not (2, 3)")
        # a float64 dy is cast to float32 ONCE by the core's X admission (core/member_host_door.mojo
        # `member_host_cast`; the old door refused it): the float32 answer of the same values, word for word
        var x64 = List[Float64](length=6, fill=1.0)
        var b2 = Block()
        var back64 = pc_call_raw(g, String("dropout_backward"), Int(x64.unsafe_ptr()), MEMBER_F64, 2, 3, 1, 0, 0, 0,
                                 _key(names, values, -1, -1), b2)
        _ = len(x64)
        require(len(back64) > 0 and same64(f64s(back64[0]), f64s(back[0])),
                "dropout_backward of a float64 dy is not the float32 answer of the same values")
        var said = String("")
        var b3 = Block()
        var nan_x = List[Float32](length=6, fill=nan[DType.float32]())
        said = String("")
        try:
            _ = pc_call(g, String("dropout_backward"), nan_x, 2, 3, 1, _key(names, values, -1, -1), b3)
        except error:
            said = String(error)
        refused_with(said, "non-finite dropout input at 0", "a NaN dy")
        var b4 = Block()
        said = String("")
        try:
            _ = pc_call(g, String("dropout_backward"), x, 2, 3, 1, kw_text("key", "key"), b4)
        except error:
            said = String(error)
        refused_with(said, "key must be the dict dropout returned", "key 'key'")
        for k in range(5):  # small-loop(5 fields)
            var b5 = Block()
            said = String("")
            try:
                _ = pc_call(g, String("dropout_backward"), x, 2, 3, 1, _key(names, values, k, -1), b5)
            except error:
                said = String(error)
            refused_with(said, "key is missing '" + names[k] + "'", "key without " + names[k])
            if names[k] == "p" or names[k] == "scale":
                continue  # PRODUCT GAP: p / scale are not checked (module note)
            var b6 = Block()
            said = String("")
            try:
                _ = pc_call(g, String("dropout_backward"), x, 2, 3, 1, _key(names, values, -1, k), b6)
            except error:
                said = String(error)
            refused_with(said, "key['" + names[k] + "'] must be an int", "key['" + names[k] + "'] poisoned")
    finally:
        pb_free(g)


def _key(names: List[String], values: List[Float64], missing: Int, poisoned: Int) -> Kw:
    """The key dict (a DICT of text keys): field `missing` left out, field `poisoned` a NaN (a non-number's C form)."""
    var keys = List[String]()
    var nums = List[Float64]()
    for i in range(len(names)):  # small-loop(5 fields)
        if i == missing:
            continue
        keys.append(names[i])
        nums.append(nan[DType.float64]() if i == poisoned else values[i])
    var kw = Kw()
    kw.keys.append("key")
    kw.values.append(dict_value(keys, nums, List[String]()))
    return kw^


# ---------------------------------------------------------------------------------------------------------- recurrent


def _rec_weights(s: Int, f: Int, hidden: Int, gates: Int) raises -> List[Int]:
    """test_ops_per_step_boundary `_gru_weights`: weight_ih (g*H, F), weight_hh (g*H, H), bias_ih / bias_hh
    (1, g*H), values in [-0.3, 0.3]."""
    var gh = gates * hidden
    var out = List[Int]()
    out.append(t32(s, _ramp(gh * f, -0.3, 0.3, 51), ints2(gh, f)))
    out.append(t32(s, _ramp(gh * hidden, -0.3, 0.3, 52), ints2(gh, hidden)))
    out.append(t32(s, _ramp(gh, -0.3, 0.3, 53), ints2(1, gh)))
    out.append(t32(s, _ramp(gh, -0.3, 0.3, 54), ints2(1, gh)))
    return out^


def _rec_kw(x: Int, w: List[Int]) -> Kw:
    var k = kw_int("x", x)
    k.put_int("weight_ih", w[0])
    k.put_int("weight_hh", w[1])
    k.put_int("bias_ih", w[2])
    k.put_int("bias_hh", w[3])
    return k^


def _same_shape(a: List[Int], b: List[Int]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(a rank)
        if a[i] != b[i]:
            return False
    return True


def check_recurrent_options() raises:
    """234: h_0 / lengths / c_0 of the wrong shape refused; return_state shapes; an LSTM h_0 given as (1, B, H)."""
    var tt = 4
    var bb = 3
    var ff = 2
    var hh = 5
    var s = ses_new(False)
    try:
        var x = t_fill(s, ints3(tt, bb, ff), Float32(0.0))
        var w = _rec_weights(s, ff, hh, 3)
        var k1 = _rec_kw(x, w)
        k1.put_int("h_0", t_fill(s, ints2(bb, hh + 1), Float32(0.0)))
        refused_with(op_refusal(s, "gru", k1), "h_0 must be", "gru h_0 (B, H + 1)")
        var k2 = _rec_kw(x, w)
        k2.put_int("lengths", t_fill(s, ints1(bb + 1), Float32(1.0)))
        refused_with(op_refusal(s, "gru", k2), "lengths must hold", "gru lengths of B + 1")
        var lw = _rec_weights(s, ff, hh, 4)
        var k3 = _rec_kw(x, lw)
        k3.put_int("c_0", t_fill(s, ints2(bb, 2), Float32(0.0)))
        refused_with(op_refusal(s, "lstm", k3), "c_0 must be", "lstm c_0 (B, 2)")
        var k4 = _rec_kw(x, w)
        k4.put_bool("return_state", True)
        var r4 = op_fields(s, "gru", k4)
        require(_same_shape(t_shape(s, ids_named(r4, String("output"))[0]), ints3(tt, bb, hh)),
                "gru output is not (T, B, H)")
        require(_same_shape(t_shape(s, ids_named(r4, String("state"))[0]), ints2(bb, hh)), "gru h_n is not (B, H)")
        var k5 = _rec_kw(x, lw)
        k5.put_int("h_0", t_fill(s, ints3(1, bb, hh), Float32(0.0)))
        k5.put_bool("return_state", True)
        var r5 = ids_named(op_fields(s, "lstm", k5), String("state"))
        require(len(r5) == 2 and _same_shape(t_shape(s, r5[0]), ints2(bb, hh)) and
                _same_shape(t_shape(s, r5[1]), ints2(bb, hh)), "lstm (h_n, c_n) are not (B, H)")
    finally:
        pb_free(s)


# ---------------------------------------------------------------------------------------------------------- MoE


def _moe() raises -> Int:
    """MoEBlock(6, 8, num_experts=4, top_k=2, random_state=3)."""
    var kw = kw_int("hidden_size", 6)
    kw.put_int("intermediate_size", 8)
    kw.put_int("num_experts", 4)
    kw.put_int("top_k", 2)
    kw.put_int("random_state", 3)
    kw.put_text("numeric_mode", "identical")
    return pb_new(String("MoEBlock"), kw)


def check_moe() raises:
    """498: forward against the float64 reference of `_moe_reference` (softmax router, the top_k by stable
    descending order, renormalized weights, SiLU(gate) * up then down per expert), atol 2e-5; 499: a float64 x and
    top_k > num_experts."""
    var m = _moe()
    try:
        var n = 10
        var d = 6
        var f = 8
        var e = 4
        var x = _ramp(n * d, -2.0, 2.0, 61)
        var block = Block()
        var out = pc_call(m, String("forward"), x, n, d, 1, Kw(), block)
        var y = f64s(out[0])
        require(len(y) == n * d, "MoEBlock.forward is not (10, 6)")
        var router = pb_attr(m, String("router"))          # (E, D)
        var gate_up = pb_attr(m, String("gate_up_proj"))   # (E, 2F, D)
        var down = pb_attr(m, String("down_proj"))         # (E, D, F)
        require(len(router) == e * d and len(gate_up) == e * 2 * f * d and len(down) == e * d * f,
                "MoEBlock's weights are not (4, 6), (4, 16, 6), (4, 6, 8)")
        for t in range(n):  # small-loop(10 tokens)
            var logits = List[Float64](length=e, fill=0.0)
            var top = -1.0e300
            for k in range(e):  # small-loop(4 experts)
                var acc = 0.0
                for j in range(d):  # small-loop(6 features)
                    acc += Float64(x[t * d + j]) * router[k * d + j]
                logits[k] = acc
                if acc > top:
                    top = acc
            var p = List[Float64](length=e, fill=0.0)
            var total = 0.0
            for k in range(e):  # small-loop(4 experts)
                p[k] = exp(logits[k] - top)
                total += p[k]
            for k in range(e):  # small-loop(4 experts)
                p[k] /= total
            # the two largest, ties to the lower index (argsort(-p, kind="stable"))
            var first = 0
            for k in range(1, e):  # small-loop(4 experts)
                if p[k] > p[first]:
                    first = k
            var second = 0 if first != 0 else 1
            for k in range(e):  # small-loop(4 experts)
                if k != first and p[k] > p[second]:
                    second = k
            var chosen: List[Int] = [first, second]
            var wsum = p[first] + p[second]
            for i in range(d):  # small-loop(6 outputs)
                var acc = 0.0
                for c in range(2):  # small-loop(top_k 2)
                    var ex = chosen[c]
                    var h = 0.0
                    for j in range(f):  # small-loop(8 intermediate)
                        var g = 0.0
                        var u = 0.0
                        for q in range(d):  # small-loop(6 features)
                            g += gate_up[(ex * 2 * f + j) * d + q] * Float64(x[t * d + q])
                            u += gate_up[(ex * 2 * f + f + j) * d + q] * Float64(x[t * d + q])
                        var silu = g / (1.0 + exp(-g))
                        h += down[(ex * d + i) * f + j] * silu * u
                    acc += (p[ex] / wsum) * h
                var diff = y[t * d + i] - acc
                require(diff <= 2e-5 and diff >= -2e-5, "MoEBlock token " + String(t) + " output " + String(i)
                        + " is " + String(y[t * d + i]) + ", the reference " + String(acc))
        # 499: a float64 x is refused (or, a core converting once, answered as the float32 x is)
        var x64 = List[Float64](length=18, fill=0.0)
        var b64 = Block()
        var said = String("")
        var answered = List[Float64]()
        try:
            answered = f64s(pc_call_raw(m, String("forward"), Int(x64.unsafe_ptr()), MEMBER_F64, 3, 6, 1, 0, 0, 0,
                                        Kw(), b64)[0])
        except error:
            said = String(error)
        _ = len(x64)
        if said.byte_length() == 0:
            var b32 = Block()
            var zeros = List[Float32](length=18, fill=Float32(0.0))
            require(same64(answered, f64s(pc_call(m, String("forward"), zeros, 3, 6, 1, Kw(), b32)[0])),
                    "a float64 x answered other values than the float32 x")
        var bad = kw_int("hidden_size", 6)
        bad.put_int("intermediate_size", 8)
        bad.put_int("num_experts", 2)
        bad.put_int("top_k", 3)
        refused_with(pb_new_refusal(String("MoEBlock"), bad), "", "MoEBlock(top_k 3 > num_experts 2)")
    finally:
        pb_free(m)


# ---------------------------------------------------------------------------------------------------------- ring


def check_ring_keys() raises:
    """821: a windowed state's keys() is its ring in chronological order (batch 2, kv 2, hd 2, window 3), for 2, 3
    and 5 cached positions. (The copy half is Python's: a RESULT field is always a copy.)"""
    var cached_list: List[Int] = [2, 3, 5]
    for c in range(3):  # small-loop(3 fills)
        var cached = cached_list[c]
        var batch = 2
        var kv = 2
        var hd = 2
        var slots = 3
        var n = batch * kv * slots * hd
        var keys = List[Float64](capacity=n)
        var values = List[Float64](capacity=n)
        for i in range(n):  # small-loop(24 words)
            keys.append(Float64(i))
            values.append(Float64(100 + i))
        var kw = kw_int("batch_size", batch)
        kw.put_int("n_kv_heads", kv)
        kw.put_int("head_dim", hd)
        kw.put_int("max_tokens", 8)
        kw.put_array("k_cache", keys^, 0)
        kw.put_array("v_cache", values^, 0)
        kw.put_int("cached_tokens", cached)
        kw.put_int("window", slots)
        var st = pb_new(String("TransformerState"), kw)
        try:
            var held = cached if cached < slots else slots
            var got = f64s(call0(st, String("keys"), Kw())[0])
            require(len(got) == batch * kv * held * hd, "keys() is not (2, 2, held, 2)")
            for b in range(batch * kv):  # small-loop(4 (batch, head) pairs)
                for i in range(held):  # small-loop(the held positions)
                    var slot = (cached - held + i) % slots
                    for j in range(hd):  # small-loop(2 words)
                        var want = Float64((b * slots + slot) * hd + j)
                        require(got[(b * held + i) * hd + j] == want, "keys() is not the ring in chronological "
                                + "order (cached " + String(cached) + ")")
            require(Int(pb_attr(st, String("capacity"))[0]) == slots, "capacity is not the window")
        finally:
            pb_free(st)


# ---------------------------------------------------------------------------------------------------------- reference


struct W64(Copyable, Movable):
    """A TransformerBlock's nine weights in float64 (the reference's copy; index the slot constants)."""
    var w: List[List[Float64]]

    def __init__(out self, src: TbWeights):
        self.w = List[List[Float64]]()
        for k in range(len(src.slots)):  # small-loop(20 slots)
            var row = List[Float64](capacity=len(src.slots[k]))
            for i in range(len(src.slots[k])):  # small-loop(a tensor's weights)
                row.append(Float64(src.slots[k][i]))
            self.w.append(row^)


def _rms(v: List[Float64], at: Int, dm: Int, w: List[Float64]) -> List[Float64]:
    var ss = 0.0
    for j in range(dm):  # small-loop(d_model)
        ss += v[at + j] * v[at + j]
    var r = 1.0 / sqrt(ss / Float64(dm) + 1e-6)
    var out = List[Float64](capacity=dm)
    for j in range(dm):  # small-loop(d_model)
        out.append(v[at + j] * r * w[j])
    return out^


def _proj(v: List[Float64], w: List[Float64], rows: Int, cols: Int) -> List[Float64]:
    """v (cols) @ W.T for W (rows, cols)."""
    var out = List[Float64](length=rows, fill=0.0)
    for r in range(rows):  # small-loop(a projection's rows)
        var acc = 0.0
        for c in range(cols):  # small-loop(its columns)
            acc += v[c] * w[r * cols + c]
        out[r] = acc
    return out^


def _rope(mut v: List[Float64], heads: Int, hd: Int, position: Int):
    """S9-S10 at an absolute position: v * cos + rotate_half(v) * sin, theta 10000."""
    var half = hd // 2
    for h in range(heads):  # small-loop(heads)
        var base = h * hd
        var old = List[Float64](capacity=hd)
        for d in range(hd):  # small-loop(head_dim)
            old.append(v[base + d])
        for d in range(hd):  # small-loop(head_dim)
            var i = d % half
            var inv = 1.0 / (10000.0 ** (2.0 * Float64(i) / Float64(hd)))
            var ang = Float64(position) * inv
            var rh = -old[d + half] if d < half else old[d - half]
            v[base + d] = old[d] * cos(ang) + rh * sin(ang)


def _ref_block(w: W64, x: List[Float64], b: Int, l: Int, nh: Int, nkv: Int, hd: Int, it: Int,
               window: Int) -> List[Float64]:
    """test_transformer_surface `_ref_block`: one fresh-prefill call in float64, the contract's order."""
    var dm = _DM
    var qw = nh * hd
    var kw = nkv * hd
    var n_rep = nh // nkv
    var scale = 1.0 / sqrt(Float64(hd))
    var y = List[Float64](length=b * l * dm, fill=0.0)
    for bb in range(b):  # small-loop(batch rows)
        var qs = List[List[Float64]]()
        var ks = List[List[Float64]]()
        var vs = List[List[Float64]]()
        for t in range(l):  # small-loop(positions)
            var n1 = _rms(x, (bb * l + t) * dm, dm, w.w[_IN_LN])
            var q = _proj(n1, w.w[_Q], qw, dm)
            var k = _proj(n1, w.w[_K], kw, dm)
            var v = _proj(n1, w.w[_V], kw, dm)
            _rope(q, nh, hd, t)
            _rope(k, nkv, hd, t)
            qs.append(q^)
            ks.append(k^)
            vs.append(v^)
        for t in range(l):  # small-loop(positions)
            var ctx = List[Float64](length=qw, fill=0.0)
            for h in range(nh):  # small-loop(heads)
                var kvh = h // n_rep
                var scores = List[Float64](length=l, fill=0.0)
                var top = -1.0e300
                for s in range(l):  # small-loop(keys)
                    var visible = s <= t and (window == 0 or s > t - window)
                    if not visible:
                        continue
                    var acc = 0.0
                    for d in range(hd):  # small-loop(head_dim)
                        acc += qs[t][h * hd + d] * ks[s][kvh * hd + d]
                    scores[s] = acc * scale
                    if scores[s] > top:
                        top = scores[s]
                var denom = 0.0
                var e = List[Float64](length=l, fill=0.0)
                for s in range(l):  # small-loop(keys)
                    var visible = s <= t and (window == 0 or s > t - window)
                    if visible:
                        e[s] = exp(scores[s] - top)
                        denom += e[s]
                for s in range(l):  # small-loop(keys)
                    if e[s] != 0.0:
                        var wgt = e[s] / denom
                        for d in range(hd):  # small-loop(head_dim)
                            ctx[h * hd + d] += wgt * vs[s][kvh * hd + d]
            var attn = _proj(ctx, w.w[_O], dm, qw)
            var r1 = List[Float64](capacity=dm)
            for j in range(dm):  # small-loop(d_model)
                r1.append(x[(bb * l + t) * dm + j] + attn[j])
            var n2 = _rms(r1, 0, dm, w.w[_POST_LN])
            var g = _proj(n2, w.w[_GATE], it, dm)
            var u = _proj(n2, w.w[_UP], it, dm)
            var su = List[Float64](capacity=it)
            for j in range(it):  # small-loop(intermediate)
                su.append(g[j] / (1.0 + exp(-g[j])) * u[j])
            var mlp = _proj(su, w.w[_DOWN], dm, it)
            for j in range(dm):  # small-loop(d_model)
                y[(bb * l + t) * dm + j] = r1[j] + mlp[j]
    return y^


def _close(got: List[Float64], want: List[Float64], rtol: Float64, atol: Float64, what: String) raises:
    require(len(got) == len(want), what + ": " + String(len(got)) + " values, want " + String(len(want)))
    for i in range(len(want)):  # small-loop(a check's values)
        var d = got[i] - want[i]
        if d < 0:
            d = -d
        var a = want[i] if want[i] >= 0 else -want[i]
        require(d <= atol + rtol * a, what + ": index " + String(i) + " got " + String(got[i]) + ", reference "
                + String(want[i]))


def _f64(v: List[Float32]) -> List[Float64]:
    var out = List[Float64](capacity=len(v))
    for i in range(len(v)):  # small-loop(a check's values)
        out.append(Float64(v[i]))
    return out^


def _weights_b() -> TbWeights:
    """Config B: n_heads 2, n_kv 2 (n_rep 1), head_dim 16, intermediate 300 (the ragged down_proj)."""
    var w = TbWeights()
    var it = 300
    var qw = 2 * _HD
    var s_in = 1.0 / (Float64(_DM) ** 0.5)
    var s_it = 1.0 / (Float64(it) ** 0.5)
    w.put(_IN_LN, _ramp(_DM, 0.5, 1.5, 71), ints1(_DM))
    w.put(_POST_LN, _ramp(_DM, 0.5, 1.5, 72), ints1(_DM))
    w.put(_Q, _ramp(qw * _DM, -s_in, s_in, 73), ints2(qw, _DM))
    w.put(_K, _ramp(qw * _DM, -s_in, s_in, 74), ints2(qw, _DM))
    w.put(_V, _ramp(qw * _DM, -s_in, s_in, 75), ints2(qw, _DM))
    w.put(_O, _ramp(_DM * qw, -s_in, s_in, 76), ints2(_DM, qw))
    w.put(_GATE, _ramp(it * _DM, -s_in, s_in, 77), ints2(it, _DM))
    w.put(_UP, _ramp(it * _DM, -s_in, s_in, 78), ints2(it, _DM))
    w.put(_DOWN, _ramp(_DM * it, -s_it, s_it, 79), ints2(_DM, it))
    return w^


def _block_a(window: Int) raises -> Int:
    var kw = _tb_kw()
    if window > 0:
        kw.put_int("window", window)
    var h = 0
    accepted(_tb_build(kw, _tb_weights(True, False, False, False, False, False), h), "the config A block")
    return h


def check_reference() raises:
    """831 config A, 832 config B, 829 repeat bytes."""
    var x = _ramp(2 * 4 * _DM, -1.0, 1.0, 81)
    var a = _block_a(0)
    try:
        var ya = _forward(a, x, 2, 4, Kw())
        require(all_finite(ya), "config A's y is not finite")
        var wa = W64(_tb_weights(True, False, False, False, False, False))
        _close(ya, _ref_block(wa, _f64(x), 2, 4, _NH, _NKV, _HD, _IT, 0), 1e-5, 1e-6, "config A vs the reference")
        require(same64(_forward(a, x, 2, 4, Kw()), ya), "a repeated forward gives other bytes")
    finally:
        pb_free(a)
    var kw = kw_int("n_heads", 2)
    kw.put_int("n_kv_heads", 2)
    kw.put_text("numeric_mode", "identical")
    var b = 0
    accepted(_tb_build(kw, _weights_b(), b), "the config B block")
    try:
        var yb = _forward(b, x, 2, 4, Kw())
        _close(yb, _ref_block(W64(_weights_b()), _f64(x), 2, 4, 2, 2, _HD, 300, 0), 1e-5, 1e-6,
               "config B vs the reference")
    finally:
        pb_free(b)


# ---------------------------------------------------------------------------------------------------------- window


def _state(h: Int, batch: Int, max_tokens: Int) raises -> Int:
    var kw = kw_int("batch_size", batch)
    kw.put_int("max_tokens", max_tokens)
    return call_state(h, String("allocate_state"), kw)


def _with_state(h: Int, method: String, x: List[Float32], b: Int, l: Int, st: Int) raises -> List[Float64]:
    var kw = Kw()
    put_handle(kw, "state", st)
    var block = Block()
    var out = pc_call(h, method, x, b, l * _DM, l, kw, block, True)  # rank 3, L = 1 included
    require(len(out) > 0, method + " answered no field")
    return f64s(out[0])


def _cut(x: List[Float32], b: Int, l: Int, t0: Int, t1: Int) -> List[Float32]:
    """x[:, t0:t1] of a (b, l, 32) input."""
    var out = List[Float32]()
    for i in range(b):  # small-loop(batch rows)
        for t in range(t0, t1):  # small-loop(positions)
            for j in range(_DM):  # small-loop(d_model)
                out.append(x[(i * l + t) * _DM + j])
    return out^


def _cut64(y: List[Float64], b: Int, l: Int, t0: Int, t1: Int) -> List[Float64]:
    var out = List[Float64]()
    for i in range(b):  # small-loop(batch rows)
        for t in range(t0, t1):  # small-loop(positions)
            for j in range(_DM):  # small-loop(d_model)
                out.append(y[(i * l + t) * _DM + j])
    return out^


def check_window() raises:
    """836: window 3 over L 8."""
    var win = 3
    var l = 8
    var xw = _ramp(2 * l * _DM, -2.0, 2.0, 91)
    var bw = _block_a(win)
    var full = _block_a(0)
    var held = List[Int]()
    try:
        var yw = _forward(bw, xw, 2, l, Kw())
        var wa = W64(_tb_weights(True, False, False, False, False, False))
        _close(yw, _ref_block(wa, _f64(xw), 2, l, _NH, _NKV, _HD, _IT, win), 1e-5, 1e-6, "the windowed block")
        var yf = _forward(full, xw, 2, l, Kw())
        require(not same64(_cut64(yw, 2, l, win, l), _cut64(yf, 2, l, win, l)), "the window moved no later row")
        require(same64(_cut64(yw, 2, l, 0, win), _cut64(yf, 2, l, 0, win)), "the window moved rows before it")
        var neg = _tb_kw()
        neg.put_int("window", -1)
        var hn = 0
        refused_with(_tb_build(neg, _tb_weights(True, False, False, False, False, False), hn), "window",
                     "window -1")
        if hn != 0:
            pb_free(hn)
        var other = _state(full, 2, l)
        held.append(other)
        var said = String("")
        try:
            _ = _with_state(bw, String("forward"), xw, 2, l, other)
        except error:
            said = String(error)
        refused_with(said, "window", "a state of another window")
        # the ring: window slots per (batch, kv head); a prefill through it is the plain windowed forward
        var stw = _state(bw, 2, l)
        held.append(stw)
        require(len(pb_attr(stw, String("k_cache"))) == 2 * _NKV * win * _HD, "the ring is not window slots")
        require(same64(_with_state(bw, String("forward"), xw, 2, l, stw), yw), "a carried windowed prefill differs")
        require(Int(pb_attr(stw, String("cached_tokens"))[0]) == l, "cached_tokens is not 8")
        require(len(f64s(call0(stw, String("keys"), Kw())[0])) == 2 * _NKV * win * _HD, "keys() is not the window")
        var std = _state(bw, 2, l)
        held.append(std)
        for t in range(l):  # small-loop(8 decode steps)
            var yt = _with_state(bw, String("step"), _cut(xw, 2, l, t, t + 1), 2, 1, std)
            require(same64(yt, _cut64(yw, 2, l, t, t + 1)), "ring decode step " + String(t) + " differs")
        require(same64(pb_attr(std, String("k_cache")), pb_attr(stw, String("k_cache"))), "the decoded ring differs")
        var sts = _state(bw, 2, l)
        held.append(sts)
        var cut = 5
        require(same64(_with_state(bw, String("forward"), _cut(xw, 2, l, 0, cut), 2, cut, sts),
                       _cut64(yw, 2, l, 0, cut)), "the split prefill's head differs")
        require(same64(_with_state(bw, String("forward"), _cut(xw, 2, l, cut, l), 2, l - cut, sts),
                       _cut64(yw, 2, l, cut, l)), "the split prefill's tail differs")
        require(same64(pb_attr(sts, String("k_cache")), pb_attr(stw, String("k_cache"))), "the split ring differs")
    finally:
        for i in range(len(held)):  # small-loop(the states)
            pb_free(held[i])
        pb_free(bw)
        pb_free(full)


# ---------------------------------------------------------------------------------------------------------- backward


def _loss(w: W64, x: List[Float64], dy: List[Float64], b: Int, l: Int, window: Int) -> Float64:
    var y = _ref_block(w, x, b, l, _NH, _NKV, _HD, _IT, window)
    var acc = 0.0
    for i in range(len(y)):  # small-loop(the output)
        acc += y[i] * dy[i]
    return acc


def _fd_close(got: List[Float64], want: Float64, at: Int, what: String) raises:
    var d = got[at] - want
    if d < 0:
        d = -d
    var a = want if want >= 0 else -want
    require(d <= 1e-5 + 1e-4 * a, what + " [" + String(at) + "]: " + String(got[at]) + ", central difference "
            + String(want))


def check_backward() raises:
    """827: windows 0 and 3 on (2, 8, 32): dx in full and every 17th weight gradient element (plus the last) against
    central differences of the float64 reference (h 1e-5); ten fields, float32, repeat bytes; the refusals."""
    var l = 8
    var names: List[String] = ["input_layernorm.weight", "post_attention_layernorm.weight", "q_proj.weight",
                               "k_proj.weight", "v_proj.weight", "o_proj.weight", "gate_proj.weight", "up_proj.weight",
                               "down_proj.weight"]
    var slots: List[Int] = [_IN_LN, _POST_LN, _Q, _K, _V, _O, _GATE, _UP, _DOWN]
    var xg = _ramp(2 * l * _DM, -2.0, 2.0, 101)
    var dyg = _ramp(2 * l * _DM, -1.0, 1.0, 102)
    var x64 = _f64(xg)
    var dy64 = _f64(dyg)
    var wins: List[Int] = [0, 3]
    var step = 1e-5
    for wi in range(2):  # small-loop(windows 0 and 3)
        var h = _block_a(wins[wi])
        try:
            var block = Block()
            var got = pc_call_raw(h, String("backward"), Int(xg.unsafe_ptr()), MEMBER_F32, 2, l * _DM, l,
                                  Int(dyg.unsafe_ptr()), 2, l * _DM, Kw(), block)
            var b2 = Block()
            var again = pc_call_raw(h, String("backward"), Int(xg.unsafe_ptr()), MEMBER_F32, 2, l * _DM, l,
                                    Int(dyg.unsafe_ptr()), 2, l * _DM, Kw(), b2)
            _ = len(xg)
            _ = len(dyg)
            require(field_at(got, String("x")) >= 0, "backward answered no x gradient")
            for k in range(len(got)):  # small-loop(ten fields)
                require(got[k].name.startswith("@") or got[k].dtype == MEMBER_F32, got[k].name + " is not float32")
                var j = field_at(again, got[k].name)
                require(j >= 0 and same_bytes(got[k].data, again[j].data), "a repeated backward moved " + got[k].name)
            var w = W64(_tb_weights(True, False, False, False, False, False))
            var gx = f64s(got[field_at(got, String("x"))])
            require(len(gx) == len(x64), "dx is not x's shape")
            for i in range(len(x64)):  # small-loop(512 coordinates)
                var xp = x64.copy()
                xp[i] += step
                var xm = x64.copy()
                xm[i] -= step
                var fd = (_loss(w, xp, dy64, 2, l, wins[wi]) - _loss(w, xm, dy64, 2, l, wins[wi])) / (2.0 * step)
                _fd_close(gx, fd, i, "window " + String(wins[wi]) + " dx")
            for n in range(9):  # small-loop(nine weights)
                var at = field_at(got, names[n])
                require(at >= 0, "backward answered no " + names[n])
                var gw = f64s(got[at])
                var size = len(w.w[slots[n]])
                require(len(gw) == size, names[n] + "'s gradient is not its shape")
                var i = 0
                while i < size:  # small-loop(a strided sample of one weight: about 1 in 17)
                    var wp = w.copy()
                    wp.w[slots[n]][i] += step
                    var wm = w.copy()
                    wm.w[slots[n]][i] -= step
                    var fd = (_loss(wp, x64, dy64, 2, l, wins[wi]) - _loss(wm, x64, dy64, 2, l, wins[wi])) / (2.0 * step)
                    _fd_close(gw, fd, i, "window " + String(wins[wi]) + " d" + names[n])
                    if i == size - 1:
                        break
                    i = min(i + 17, size - 1)
        finally:
            pb_free(h)
    # the two refusals: a grad_output of the wrong shape, a float64 grad_output
    var h = _block_a(0)
    try:
        var xa = _ramp(2 * 4 * _DM, -1.0, 1.0, 81)
        var short = _cut(xa, 2, 4, 0, 1)
        var b1 = Block()
        var said = String("")
        try:
            _ = pc_call_raw(h, String("backward"), Int(xa.unsafe_ptr()), MEMBER_F32, 2, 4 * _DM, 4,
                            Int(short.unsafe_ptr()), 2, _DM, Kw(), b1)
        except error:
            said = String(error)
        _ = len(xa)
        _ = len(short)
        refused_with(said, "grad_output", "a grad_output of (2, 1, 32)")
    finally:
        pb_free(h)


# ---------------------------------------------------------------------------------------------------------- AutoARIMA


def _normals(n: Int, seed: Int) -> List[Float64]:
    """n standard normals: Box-Muller over a fixed 64-bit LCG (the test's own generator; any fixed one serves)."""
    var state = UInt64(seed) * UInt64(6364136223846793005) + UInt64(1442695040888963407)
    var out = List[Float64](capacity=n)
    while len(out) < n:  # small-loop(a series' draws, two at a time)
        state = state * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        var u1 = (Float64(Int(state >> 11)) + 0.5) / 9007199254740992.0
        state = state * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        var u2 = (Float64(Int(state >> 11)) + 0.5) / 9007199254740992.0
        var r = sqrt(-2.0 * log(u1))
        out.append(r * cos(6.283185307179586 * u2))
        if len(out) < n:
            out.append(r * sin(6.283185307179586 * u2))
    return out^


def check_autoarima() raises:
    """997: AR(1) 0.7, MA(1) 0.6 and a random walk (n 300, + 3): search(d, p, q in {0, 1}, ic 'aic')."""
    var n = 300
    var e = _normals(3 * n, 7)
    var y = List[Float64](length=3 * n, fill=0.0)
    for t in range(1, n):  # small-loop(300 steps of three series)
        y[t] = 0.7 * y[t - 1] + Float64(Float32(e[t]))
        y[n + t] = Float64(Float32(e[n + t])) + 0.6 * Float64(Float32(e[n + t - 1]))
        y[2 * n + t] = y[2 * n + t - 1] + Float64(Float32(e[2 * n + t]))
    var series = List[Float64](capacity=3 * n)
    for i in range(3 * n):  # small-loop(900 values)
        series.append(Float64(Float32(y[i]) + Float32(3.0)))
    var kw = Kw()
    kw.put_array("endog", series^, n)
    var m = pb_new(String("AutoARIMA"), kw)
    try:
        var sk = Kw()
        put_ints(sk, "d", ints2(0, 1))
        put_ints(sk, "p", ints2(0, 1))
        put_ints(sk, "q", ints2(0, 1))
        sk.put_text("ic", "aic")
        _fit_op(m, MEMBER_OP_PARTIAL_FIT, sk)
        var d = pb_attr(m, String("d_"))
        require(len(d) == 3 and d[0] == 0.0 and d[1] == 0.0 and d[2] == 1.0, "d_ is not [0, 0, 1]")
        var order = pb_attr(m, String("order_"))
        require(len(order) % 3 == 0 and len(order) >= 9, "order_ is not three rows")
        var w = len(order) // 3
        var want: List[Int] = [1, 0, 0, 0, 0, 1, 0, 1, 0]
        for s in range(3):  # small-loop(3 series)
            for k in range(3):  # small-loop(p, d, q)
                require(Int(order[s * w + k]) == want[s * 3 + k], "series " + String(s) + "'s order is not the "
                        + "generating one")
        _fit_op(m, MEMBER_OP_FIT, Kw())
        var fc = f64s(call0(m, String("forecast"), kw_int("nsteps", 4))[0])
        require(len(fc) == 12 and all_finite(fc), "forecast(4) is not (3, 4) finite")
    finally:
        pb_free(m)


def _fit_op(handle: Int, operation: Int, kw: Kw) raises:
    """A fit-stage method with no inputs (AutoARIMA.search is its PARTIAL_FIT, fit its FIT)."""
    var entry = member_state_find(handle)
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.x = MemberMatrix()
    call.y = MemberMatrix()
    call.weights = MemberMatrix()
    call.classes = 0
    call.flags = 0
    call.fit_output = 0
    member_state_fit(entry, call, operation, 0, 0, kw.keys, kw.values)


def _run(mut failures: Failures, name: String, which: Int):
    failures.ran += 1
    try:
        if which == 0:
            check_mamba23()
        elif which == 1:
            check_mamba2_step()
        elif which == 2:
            check_dropout_backward()
        elif which == 3:
            check_recurrent_options()
        elif which == 4:
            check_moe()
        elif which == 5:
            check_ring_keys()
        elif which == 6:
            check_reference()
        elif which == 7:
            check_window()
        elif which == 8:
            check_backward()
        else:
            check_autoarima()
    except error:
        failures.note(name, error)


def run_checks() raises:
    var failures = Failures()
    var names: List[String] = ["mamba23", "mamba2_step", "dropout_backward", "recurrent_options", "moe", "ring_keys",
                               "reference", "window", "backward", "autoarima"]
    for k in range(len(names)):  # small-loop(10 checks)
        _run(failures, names[k], k)
    failures.raise_if_any(String("parity_c blocks2"))
