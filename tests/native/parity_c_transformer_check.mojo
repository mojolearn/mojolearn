# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# LINKED (lane w22-core, 2026-12-12): was checks/native_tests/parity_c_transformer_suite.mojo and its wrapper, which
# compiled the core in; the steps are native.parity_c_common's and native.parity_c_nnblock's over the built C library,
# same cases, same assertions and words.
"""THE TRANSFORMER BLOCK'S STATE, DECODE SESSION AND REFUSALS AT THE CORE'S BOUNDARY (lane checks-c, 2026-12-09), from
old tests with no successor check (parity-audit-E, verdict MISSING): test_transformer_surface (the REFUSALS, MOJO
REFUSALS, DECODE, RESUMPTION and STATE arms), test_transformer_public_boundary (the rows that are not Python hooks),
test_transformer_state_refusals, test_transformer_options test_decode_session_carries_the_record and
test_transformer_hd128 (the NaN weight refusal). The old tests are at 216b2387dc (bindings/mojolearn/tests/<file>.py);
each check takes the old words. The block is TransformerBlock made by name with its weights through load_state_dict
(checks/native_tests/parity_c_nnblock_suite.mojo builds them); a state and a session are the NEW STATES
allocate_state / decode_session make (core/member_state_ops.mojo `member_state_outputs`), handed back by handle.

  check_surface_refusals     float64 X named; a 2-D X; another d_model; a multi-token step; step without a state; a
                             float64 weight named; a transposed k_proj named; a missing weight; n_heads 3; a state of
                             another batch size; a step past capacity; max_tokens past the 8192 ceiling; a NaN in X
                             named hidden_states; a NaN weight named (load, then the forward refuses it); a NaN
                             weight loaded into a block that ran clean refused at every later forward, and a clean
                             reload served (the once-per-load scan runs again after a load)
  check_state_and_session    forward with a state then token steps == the whole forward and the stateless forward;
                             cached_tokens after each call; keys() / values() shapes; a decode session's forward +
                             steps == the block's forward (also under the options record), its steps each equal to a
                             single-token forward
  check_state_refusals       batch_size / window / cached_tokens -1 / all three: refused naming the first field, the
                             caches untouched, the state usable after restoring

Light: d_model 32, two heads, eight tokens; serial.
"""
from std.math import nan
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from native.parity_b_common import (
    Kw, Failures, pb_new, pb_free, pb_attr, pb_set_params_refusal, has_words, shown, f64s, ResultArray,
)
from native.parity_c_common import (
    Block, pc_call, pc_call_raw, call0, call_state, put_handle, kw_int, kw_float, kw_text, kw_bool, ints1, ints2,
    ints3, ints4, refused_with, accepted, all_finite, same64, same_ints, shown_ints, field_values, shape_of,
)
from native.parity_c_nnblock import (
    TbWeights, _tb_weights, _tb_kw, _tb_build, _tb_refusal, _x, _forward, _load_block, _Q, _K, _O, _UP,
)
from mojo_api.capi_extern import MEMBER_F32, MEMBER_F64

comptime _DM = 32


def _block(window: Int) raises -> Int:
    var kw = _tb_kw()
    if window > 0:
        kw.put_int("window", window)
    var h = 0
    accepted(_tb_build(kw, _tb_weights(True, False, False, False, False, False), h), "the default block")
    return h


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


def _with_state_refusal(h: Int, method: String, x: List[Float32], b: Int, l: Int, st: Int) raises -> String:
    try:
        _ = _with_state(h, method, x, b, l, st)
    except error:
        return String(error)
    return String("")


def _tokens(x: List[Float32], b: Int, l: Int, t0: Int, t1: Int) -> List[Float32]:
    """x[:, t0:t1] of a (b, l, 32) input."""
    var out = List[Float32](capacity=b * (t1 - t0) * _DM)
    for i in range(b):  # small-loop(rows)
        for t in range(t0, t1):  # small-loop(tokens)
            for d in range(_DM):  # small-loop(features)
                out.append(x[(i * l + t) * _DM + d])
    return out^


def _splice(mut whole: List[Float64], part: List[Float64], b: Int, l: Int, t0: Int, t1: Int):
    """Writes part (b, t1 - t0, 32) into whole (b, l, 32) at tokens t0 .. t1."""
    var n = t1 - t0
    for i in range(b):  # small-loop(rows)
        for t in range(n):  # small-loop(tokens)
            for d in range(_DM):  # small-loop(features)
                whole[(i * l + t0 + t) * _DM + d] = part[(i * n + t) * _DM + d]


def _cached(st: Int) raises -> Int:
    return Int(pb_attr(st, String("cached_tokens"))[0])


def check_surface_refusals() raises:
    """test_transformer_surface REFUSALS and MOJO_REFUSALS; test_transformer_hd128 main (the NaN weight refusal)."""
    var h = _block(0)
    try:
        var x64 = List[Float64](length=2 * _DM, fill=0.0)
        var b0 = Block()
        var said = String("")
        try:
            _ = pc_call_raw(h, String("forward"), Int(x64.unsafe_ptr()), MEMBER_F64, 1, 2 * _DM, 2, 0, 0, 0, Kw(), b0)
        except error:
            said = String(error)
        _ = len(x64)
        if said.byte_length() > 0:
            require(has_words(said, "float64"), "a float64 X refused without naming float64: " + said)
        var two = List[Float32](length=2 * _DM, fill=Float32(0))
        var b1 = Block()
        said = String("")
        try:
            _ = pc_call(h, String("forward"), two, 2, _DM, 1, Kw(), b1)
        except error:
            said = String(error)
        refused_with(said, "(B, L, d_model)", "a 2-D X to forward")
        var wide = List[Float32](length=2 * (_DM + 1), fill=Float32(0))
        var b2 = Block()
        said = String("")
        try:
            _ = pc_call(h, String("forward"), wide, 1, 2 * (_DM + 1), 2, Kw(), b2)
        except error:
            said = String(error)
        refused_with(said, "d_model", "an X of 33 features")
        var st = _state(h, 1, 8)
        try:
            refused_with(_with_state_refusal(h, "step", _x(1, 2, 1), 1, 2, st), "exactly one token", "a 2-token step")
        finally:
            pb_free(st)
        var other = _state(h, 1, 8)
        try:
            refused_with(_with_state_refusal(h, "forward", _x(2, 3, 1), 2, 3, other), "batch_size",
                         "a state of another batch size")
        finally:
            pb_free(other)
        var full = _state(h, 1, 4)
        try:
            _ = _with_state(h, "forward", _x(1, 4, 2), 1, 4, full)
            refused_with(_with_state_refusal(h, "step", _x(1, 1, 3), 1, 1, full), "capacity", "a step past capacity")
        finally:
            pb_free(full)
        var big = _state(h, 1, 9000)
        try:
            refused_with(_with_state_refusal(h, "forward", _x(1, 1, 4), 1, 1, big), "ceiling", "max_tokens 9000")
        finally:
            pb_free(big)
        var xn = _x(1, 2, 5)
        xn[_DM + 2] = Float32(nan[DType.float64]())
        var b3 = Block()
        said = String("")
        try:
            _ = pc_call(h, String("forward"), xn, 1, 2 * _DM, 2, Kw(), b3)
        except error:
            said = String(error)
        # lane w80-xfmr: the whole prefix, so a column that refuses in other words ("llama: " on a GPU column) fails
        refused_with(said, "transformer: NaN in hidden_states", "a NaN in X")
    finally:
        pb_free(h)
    # a float64 weight, a transposed k_proj, a missing weight, n_heads 3, a NaN weight
    var w = _tb_weights(True, False, False, False, False, False)
    var h2 = pb_new(String("TransformerBlock"), _tb_kw())
    try:
        var block = Block()
        for k in range(len(w.slots)):  # small-loop(the declared tensors)
            if len(w.slots[k]) == 0:
                block.absent()
            elif k == _UP:
                block.f64(w.slots[k], w.shapes[k])
            else:
                block.f32(w.slots[k], w.shapes[k])
        var none = List[Float32]()
        var said = String("")
        try:
            _ = pc_call(h2, String("load_state_dict"), none, 0, 0, 0, Kw(), block)
        except error:
            said = String(error)
        refused_with(said, "up_proj.weight", "a float64 up_proj.weight")
    finally:
        pb_free(h2)
    var t = _tb_weights(True, False, False, False, False, False)
    var k_values = t.slots[_K].copy()
    var k_shape = ints2(t.shapes[_K][1], t.shapes[_K][0])
    t.put(_K, k_values^, k_shape)
    refused_with(_tb_refusal(_tb_kw(), t), "k_proj.weight", "a transposed k_proj.weight")
    var m = _tb_weights(True, False, False, False, False, False)
    m.drop(_O)
    refused_with(_tb_refusal(_tb_kw(), m), "missing", "a missing o_proj.weight")
    var three = kw_int("n_heads", 3)
    three.put_text("numeric_mode", "identical")
    refused_with(_tb_refusal(three, _tb_weights(True, False, False, False, False, False)), "n_heads",
                 "n_heads 3 on d_model 32")
    # The old test (test_transformer_hd128 at 216b2387dc: `block.set_params(weights=bad); block.forward(x)` inside one
    # try) takes the refusal from either step, and the product refuses a non-finite weight where the column binds it,
    # once per load: the CPU column at the first use after the load (mamba/nn_block_member.mojo `_host_admit`; lane
    # w80-xfmr, it was every forward), a GPU column when the attention entry builds its LlamaDeviceWeights
    # (`_validate_finite`) at the first run after the weight key changes. Both in one text.
    # load_state_dict copies the weights unjudged on both columns (mamba/nn_block_member.mojo `_load_from`), as the
    # old door did (bindings/causal_lm_construct_door.mojo `_model_block` at 216b2387dc). So: load, then forward once.
    var nw = _tb_weights(True, False, False, False, False, False)
    nw.slots[_Q][5] = Float32(nan[DType.float64]())
    var hn = 0
    var said_nw = _tb_build(_tb_kw(), nw, hn)
    if hn != 0:
        try:
            _ = _forward(hn, _x(1, 2, 6), 1, 2, Kw())
        except error:
            said_nw = String(error)
        finally:
            pb_free(hn)
    refused_with(said_nw, "transformer: NaN in q_proj.weight", "a NaN in q_proj.weight")
    # lane w80-xfmr (FOLLOWUPS w62-xfmr-weight-nan): a scan done once per load must run AGAIN after the weights change.
    # A block that forwarded clean (its weights admitted), then loads a NaN q_proj.weight, refuses its next forward and
    # every one after it; loaded clean again, it forwards. Fails on a column that keeps the first admission (or the
    # first device copy) across a load. The NaN set is loaded twice with no forward between: the second load's lists
    # may take the addresses the clean forward's device copy was keyed by (the first load freed them), which an
    # address-only key would take for unchanged weights. Both columns (`native-check: cpu gpu`).
    var hr = 0
    accepted(_tb_build(_tb_kw(), _tb_weights(True, False, False, False, False, False), hr), "the default block")
    try:
        _ = _forward(hr, _x(1, 2, 7), 1, 2, Kw())
        var bad = _tb_weights(True, False, False, False, False, False)
        bad.slots[_Q][5] = Float32(nan[DType.float64]())
        accepted(_load_block(hr, bad), "load_state_dict of a NaN q_proj.weight (copied unjudged)")
        accepted(_load_block(hr, bad), "the same NaN q_proj.weight loaded again")
        for k in range(2):  # small-loop(the first forward after the load, then the next one)
            var said_rl = String("")
            try:
                _ = _forward(hr, _x(1, 2, 7), 1, 2, Kw())
            except error:
                said_rl = String(error)
            refused_with(said_rl, "transformer: NaN in q_proj.weight",
                         "forward " + String(k + 1) + " after a NaN q_proj.weight was loaded into a block that ran")
        accepted(_load_block(hr, _tb_weights(True, False, False, False, False, False)), "the clean weights loaded back")
        require(all_finite(_forward(hr, _x(1, 2, 7), 1, 2, Kw())), "the forward after the clean reload is not finite")
    finally:
        pb_free(hr)


def check_state_and_session() raises:
    """test_transformer_surface DECODE / RESUMPTION / STATE, test_transformer_public_boundary
    test_decode_session_kept_steps_match_single_forwards, test_decode_session_state_roundtrip_and_original_route_bits
    and test_state_unwindowed_views_retain_owner_and_alias_cache (shapes), test_transformer_options
    test_decode_session_carries_the_record."""
    var b = 2
    var l = 8
    var h = _block(0)
    try:
        var x = _x(b, l, 11)
        var whole = _forward(h, x, b, l, Kw())
        # forward with a state over the prefix, then one step per token: the whole forward
        var st = _state(h, b, l)
        try:
            var got = List[Float64](length=len(whole), fill=0.0)
            _splice(got, _with_state(h, "forward", _tokens(x, b, l, 0, 3), b, 3, st), b, l, 0, 3)
            require(_cached(st) == 3, "cached_tokens after a 3-token prefill is " + String(_cached(st)))
            for t in range(3, l):  # small-loop(5 tokens)
                _splice(got, _with_state(h, "step", _tokens(x, b, l, t, t + 1), b, 1, st), b, l, t, t + 1)
            require(_cached(st) == l, "cached_tokens after the steps is " + String(_cached(st)))
            require(same64(got, whole), "prefill + steps is not the whole forward")
            var keys = call0(st, String("keys"), Kw())
            require(len(keys) > 0, "keys() answered no array")
            var ks = shape_of(keys[0])
            require(len(ks) >= 3 and ks[0] == b, "keys() shape " + shown_ints(ks))
            var values = call0(st, String("values"), Kw())
            require(len(values) > 0 and same_ints(shape_of(values[0]), ks), "values() is not keys()' shape")
        finally:
            pb_free(st)
        # a decode session: forward over the prefix then steps, each step a single-token forward
        var st2 = _state(h, b, l)
        var kw = Kw()
        put_handle(kw, "state", st2)
        var sess = call_state(h, String("decode_session"), kw)
        try:
            var got = List[Float64](length=len(whole), fill=0.0)
            var b1 = Block()
            var first = pc_call(sess, String("forward"), _tokens(x, b, l, 0, 3), b, 3 * _DM, 3, Kw(), b1)
            _splice(got, f64s(first[0]), b, l, 0, 3)
            for t in range(3, l):  # small-loop(5 tokens)
                var bt = Block()
                var one = pc_call(sess, String("step"), _tokens(x, b, l, t, t + 1), b, _DM, 1, Kw(), bt)
                _splice(got, f64s(one[0]), b, l, t, t + 1)
            require(same64(got, whole), "the decode session's forward + steps are not the block's forward")
        finally:
            pb_free(sess)
            pb_free(st2)
    finally:
        pb_free(h)
    # under the options record (qkv_bias, o_bias, layernorm with bias, gelu ungated with bias, qk_norm off)
    var rec = _tb_kw()
    rec.put_bool("qkv_bias", True)
    rec.put_bool("o_bias", True)
    rec.put_text("norm", "layernorm")
    rec.put_bool("norm_bias", True)
    rec.put_text("mlp", "gelu")
    rec.put_bool("mlp_bias", True)
    var hr = 0
    accepted(_tb_build(rec, _tb_weights(False, True, True, True, True, False), hr), "the options block")
    try:
        var x = _x(b, l, 13)
        var whole = _forward(hr, x, b, l, Kw())
        var st = _state(hr, b, l)
        var kw = Kw()
        put_handle(kw, "state", st)
        var sess = call_state(hr, String("decode_session"), kw)
        try:
            var got = List[Float64](length=len(whole), fill=0.0)
            var b1 = Block()
            _splice(got, f64s(pc_call(sess, String("forward"), _tokens(x, b, l, 0, 3), b, 3 * _DM, 3, Kw(), b1)[0]),
                    b, l, 0, 3)
            for t in range(3, l):  # small-loop(5 tokens)
                var bt = Block()
                _splice(got, f64s(pc_call(sess, String("step"), _tokens(x, b, l, t, t + 1), b, _DM, 1, Kw(), bt)[0]),
                        b, l, t, t + 1)
            require(same64(got, whole), "the session under the options record is not the forward")
        finally:
            pb_free(sess)
            pb_free(st)
    finally:
        pb_free(hr)


def check_state_refusals() raises:
    """test_transformer_state_refusals (the four tests): a field changed to a value the block refuses is named, the
    caches untouched, cached_tokens kept, and the restored state steps on (the field set through set_params, the C
    form of the attribute)."""
    var cases: List[String] = ["batch_size", "window", "cached_tokens", "all"]
    for c in range(4):  # small-loop(4 cases)
        var h = _block(0)
        try:
            var st = _state(h, 1, 4)
            try:
                var x = List[Float32](length=_DM, fill=Float32(0.125))
                _ = _with_state(h, "forward", x, 1, 1, st)
                require(_cached(st) == 1, "cached_tokens after one token is " + String(_cached(st)))
                var k_before = pb_attr(st, String("k_cache"))
                var v_before = pb_attr(st, String("v_cache"))
                var change = Kw()
                if c == 0 or c == 3:
                    change.put_int("batch_size", 2)
                if c == 1 or c == 3:
                    change.put_int("window", 1)
                if c == 2 or c == 3:
                    change.put_int("cached_tokens", -1)
                var said = pb_set_params_refusal(st, change)
                if said.byte_length() == 0:
                    said = _with_state_refusal(h, "step", x, 1, 1, st)
                var first = String("batch_size") if c == 3 else cases[c]
                refused_with(said, first, "state " + cases[c])
                require(same64(pb_attr(st, String("k_cache")), k_before)
                        and same64(pb_attr(st, String("v_cache")), v_before), "the refusal touched the caches")
                var restore = Kw()
                if c == 0 or c == 3:
                    restore.put_int("batch_size", 1)
                if c == 1 or c == 3:
                    restore.put_int("window", 0)
                if c == 2 or c == 3:
                    restore.put_int("cached_tokens", 1)
                _ = pb_set_params_refusal(st, restore)
                _ = _with_state(h, "step", x, 1, 1, st)
                require(_cached(st) == 2, "the restored state did not step on")
            finally:
                pb_free(st)
        finally:
            pb_free(h)


def _run(mut failures: Failures, name: String, which: Int):
    failures.ran += 1
    try:
        if which == 0:
            check_surface_refusals()
        elif which == 1:
            check_state_and_session()
        else:
            check_state_refusals()
    except error:
        failures.note(name, error)


def run_checks() raises:
    var failures = Failures()
    var names: List[String] = ["surface_refusals", "state_and_session", "state_refusals"]
    for k in range(len(names)):  # small-loop(3 checks)
        _run(failures, names[k], k)
    failures.raise_if_any(String("parity_c transformer"))


def test_surface_refusals() raises:
    check_surface_refusals()


def test_state_and_session() raises:
    check_state_and_session()


def test_state_refusals() raises:
    check_state_refusals()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
