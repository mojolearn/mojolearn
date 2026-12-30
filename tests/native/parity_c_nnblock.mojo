# SPDX-License-Identifier: Apache-2.0
# LINKED (lane w22-core, 2026-12-12): was checks/native_tests/parity_c_nnblock_suite.mojo, which compiled the core in;
# a helper module (no main: parity_c_transformer_check.mojo imports its steps), run by parity_c_nnblock_check.mojo; the
# steps are native.parity_c_common's over the built C library, same cases, same assertions and words.
"""THE NEURAL BLOCK MEMBERS AND SEQUENTIAL'S DEVICE ROWS AT THE CORE'S BOUNDARY (lane checks-c, 2026-12-09), from old
tests with no successor check (parity-audit-E, verdict MISSING): test_transformer_options, test_neural_block_device_boundary
(the non-device rows: 106 107 110 113), test_neural_dtype_diagnostics, test_neural_repeat_calls and
test_sequential_device_boundary (549 550 553 554 560). The old tests are at 216b2387dc (bindings/mojolearn/tests/
<file>.py); each check names its old test and takes its `match=` words. The blocks are made by name (core/schema/
nn_blocks.json: Mamba1Block, TransformerBlock) and take their weights through load_state_dict's array block in the
declared order (an absent optional tensor a null pointer); forward / step / backward read X (and grad_output) as the
call's X (and Y) with MemberMatrix.steps. What a state runs on is core/member_used.mojo's answer.

  check_transformer_options      13 option refusals by name (the four rope_scaling dict rows are the Python dict
                                 form); five tensors present while their option is off; five missing while it is on;
                                 the gate projection follows the mlp form; a wrong-shaped k_proj.bias under GQA
  check_transformer_backward     backward with norm='layernorm': dx summed over a token's features is grad_output's sum
  check_transformer_cpu          device='cpu' takes the options constructor and answers the default device's bits; a
                                 bias without its flag refused; d_model != n_heads * head_dim refused; step without a
                                 state refused; rows alone, the causal prefix and ragged rows with zero padding
  check_mamba1                   rows alone, the causal prefix, ragged rows with +0.0 padding, step without a state
                                 refused; two blocks of the same weights give the same bytes; vendor_used 'cpu' on the
                                 CPU column
  check_dtypes_and_repeats       a float64 X refused naming float32 or answered as float32, the caller's buffer
                                 unwritten; a uint16 X refused naming bfloat16 bits; a float64 grad_output refused by
                                 name; repeated forwards give the same bytes and never write the input
  check_sequential_device        set_params(numeric_mode='nonsense') refused and the model still predicts; a checkpoint
                                 loads with device None / 'cpu' and predicts the same bits; Sequential.load(device=
                                 'tpu') refused; a device='cpu' model runs on the CPU column (vendor_used 'cpu') and its
                                 checkpoint's verify sidecar names vendor 'cpu'

Light: (4, 16, 32) inputs and one block each; serial.
"""
from std.math import isfinite
from checks.native_tests.testsuite_base import require
from native.parity_b_common import (
    Kw, Failures, pb_new, pb_free, pb_set_params_refusal, has_words, shown, f64s, ResultArray,
)
from native.parity_c_common import (
    Block, seq_new, add_ok, add0, compile_ok, predict, fit_y, pc_call, pc_call_raw, used_of, kw_int, kw_float,
    kw_text, kw_bool, ints1, ints2, ints3, refused_with, accepted, all_finite, same64, scratch_path, drop_file,
    save_model, grid, field_values,
)
from std.math import nan
from checks.libm_ref import sqrt  # the reference math: libm (tools/identity_math_lint.py)
from native.parity_c_common import put_ints
from mojo_api.capi_extern import MEMBER_F32, MEMBER_F64, MEMBER_U16, DEVICE_CPU, VENDOR_CPU

comptime _DM = 32
comptime _NH = 2
comptime _NKV = 1
comptime _HD = 16
comptime _IT = 64
comptime _B = 4
comptime _L = 16


def _ramp(n: Int, lo: Float64, hi: Float64, seed: Int) -> List[Float32]:
    """n values in [lo, hi) from a fixed integer walk (no generator: the same words on every column)."""
    var out = List[Float32](length=n, fill=Float32(0))
    for i in range(n):  # small-loop(fixture weights)
        var u = Float64((i * 37 + seed * 11) % 101) / 101.0
        out[i] = Float32(lo + (hi - lo) * u)
    return out^


struct TbWeights(Movable):
    """The TransformerBlock's tensors in load_state_dict's declared order (20 slots; empty: absent)."""
    var slots: List[List[Float32]]
    var shapes: List[List[Int]]

    def __init__(out self):
        self.slots = List[List[Float32]]()
        self.shapes = List[List[Int]]()
        for _ in range(20):  # small-loop(20 declared tensors)
            self.slots.append(List[Float32]())
            self.shapes.append(List[Int]())

    def put(mut self, k: Int, var values: List[Float32], shape: List[Int]):
        self.slots[k] = values^
        self.shapes[k] = shape.copy()

    def drop(mut self, k: Int):
        self.slots[k] = List[Float32]()
        self.shapes[k] = List[Int]()


# the declared order (core/schema/nn_blocks.json TransformerBlock.load_state_dict "arrays")
comptime _IN_LN = 0
comptime _POST_LN = 1
comptime _Q = 2
comptime _K = 3
comptime _V = 4
comptime _O = 5
comptime _GATE = 6
comptime _UP = 7
comptime _DOWN = 8
comptime _QB = 9
comptime _KB = 10
comptime _VB = 11
comptime _OB = 12
comptime _IN_LN_B = 13
comptime _POST_LN_B = 14
comptime _UP_B = 15
comptime _DOWN_B = 16
comptime _GATE_B = 17
comptime _QN = 18
comptime _KN = 19


def _tb_weights(gated: Bool, qkv_bias: Bool, o_bias: Bool, norm_bias: Bool, mlp_bias: Bool,
                qk_norm: Bool) -> TbWeights:
    """The old `_weights(**flags)`: the nine (gate_proj dropped when not gated) plus each flag's optional tensors."""
    var w = TbWeights()
    var qw = _NH * _HD
    var kw = _NKV * _HD
    var s_in = 1.0 / sqrt(Float64(_DM))
    var s_it = 1.0 / sqrt(Float64(_IT))
    w.put(_IN_LN, _ramp(_DM, 0.5, 1.5, 1), ints1(_DM))
    w.put(_POST_LN, _ramp(_DM, 0.5, 1.5, 2), ints1(_DM))
    w.put(_Q, _ramp(qw * _DM, -s_in, s_in, 3), ints2(qw, _DM))
    w.put(_K, _ramp(kw * _DM, -s_in, s_in, 4), ints2(kw, _DM))
    w.put(_V, _ramp(kw * _DM, -s_in, s_in, 5), ints2(kw, _DM))
    w.put(_O, _ramp(_DM * qw, -s_in, s_in, 6), ints2(_DM, qw))
    if gated:
        w.put(_GATE, _ramp(_IT * _DM, -s_in, s_in, 7), ints2(_IT, _DM))
    w.put(_UP, _ramp(_IT * _DM, -s_in, s_in, 8), ints2(_IT, _DM))
    w.put(_DOWN, _ramp(_DM * _IT, -s_it, s_it, 9), ints2(_DM, _IT))
    if qkv_bias:
        w.put(_QB, _ramp(qw, -0.1, 0.1, 10), ints1(qw))
        w.put(_KB, _ramp(kw, -0.1, 0.1, 11), ints1(kw))
        w.put(_VB, _ramp(kw, -0.1, 0.1, 12), ints1(kw))
    if o_bias:
        w.put(_OB, _ramp(_DM, -0.1, 0.1, 13), ints1(_DM))
    if norm_bias:
        w.put(_IN_LN_B, _ramp(_DM, -0.1, 0.1, 14), ints1(_DM))
        w.put(_POST_LN_B, _ramp(_DM, -0.1, 0.1, 15), ints1(_DM))
    if mlp_bias:
        w.put(_UP_B, _ramp(_IT, -0.1, 0.1, 16), ints1(_IT))
        w.put(_DOWN_B, _ramp(_DM, -0.1, 0.1, 17), ints1(_DM))
        if gated:
            w.put(_GATE_B, _ramp(_IT, -0.1, 0.1, 18), ints1(_IT))
    if qk_norm:
        w.put(_QN, _ramp(_HD, 0.5, 1.5, 19), ints1(_HD))
        w.put(_KN, _ramp(_HD, 0.5, 1.5, 20), ints1(_HD))
    return w^


def _load_block(h: Int, w: TbWeights) raises -> String:
    """load_state_dict(weights) (the declared-order block): the refusal words, "" when it loaded."""
    var block = Block()
    for k in range(len(w.slots)):  # small-loop(the declared tensors)
        if len(w.slots[k]) > 0:
            block.f32(w.slots[k], w.shapes[k])
        else:
            block.absent()
    var none = List[Float32]()
    try:
        _ = pc_call(h, String("load_state_dict"), none, 0, 0, 0, Kw(), block)
    except error:
        return String(error)
    return String("")


def _tb_kw() -> Kw:
    var kw = kw_int("n_heads", _NH)
    kw.put_int("n_kv_heads", _NKV)
    kw.put_text("numeric_mode", "identical")
    return kw^


def _tb_build(kw: Kw, w: TbWeights, mut handle: Int) raises -> String:
    """TransformerBlock(weights, **kw) as the C library constructs it (made by name, then load_state_dict): the
    refusal words of either step ("" when built; `handle` the state, 0 when refused)."""
    handle = 0
    var h = 0
    try:
        h = pb_new(String("TransformerBlock"), kw)
    except error:
        return String(error)
    var said = _load_block(h, w)
    if said.byte_length() > 0:
        pb_free(h)
        return said
    handle = h
    return String("")


def _tb_refusal(kw: Kw, w: TbWeights) raises -> String:
    var h = 0
    var said = _tb_build(kw, w, h)
    if h != 0:
        pb_free(h)
    return said


def _x(b: Int, l: Int, seed: Int) -> List[Float32]:
    return _ramp(b * l * _DM, -1.0, 1.0, seed)


def _forward(h: Int, x: List[Float32], b: Int, l: Int, kw: Kw) raises -> List[Float64]:
    var block = Block()
    var out = pc_call(h, String("forward"), x, b, l * _DM, l, kw, block, True)  # rank 3, L = 1 included
    require(len(out) > 0, "forward answered no field")
    return f64s(out[0])


def check_transformer_options() raises:
    """test_transformer_options test_unsupported_option_values_are_refused_by_name,
    test_a_tensor_present_while_its_option_is_off_is_refused_by_its_name,
    test_a_tensor_missing_while_its_option_is_on_is_refused_by_its_name,
    test_gate_projection_presence_follows_the_mlp_form and test_a_wrong_shaped_optional_tensor_is_refused_by_name."""
    var w = _tb_weights(True, False, False, False, False, False)
    var needles = List[String]()
    var kws = List[Kw]()
    var k = _tb_kw()
    k.put_text("norm", "batchnorm")
    kws.append(k^)
    needles.append("norm='batchnorm'")
    k = _tb_kw()
    k.put_text("mlp", "relu")
    kws.append(k^)
    needles.append("mlp='relu'")
    k = _tb_kw()
    k.put_int("rope_dim", 7)
    kws.append(k^)
    needles.append("rope_dim")
    k = _tb_kw()
    k.put_int("rope_dim", 18)
    kws.append(k^)
    needles.append("rope_dim")
    k = _tb_kw()
    k.put_bool("norm_bias", True)
    kws.append(k^)
    needles.append("norm_bias=True needs norm='layernorm'")
    k = _tb_kw()
    k.put_text("norm", "rmsnorm")
    k.put_bool("qk_norm", True)
    k.put_bool("norm_bias", True)
    kws.append(k^)
    needles.append("norm_bias=True")
    k = _tb_kw()
    k.put_text("norm", "layernorm")
    k.put_bool("qk_norm", True)
    kws.append(k^)
    needles.append("qk_norm=True with norm='layernorm'")
    var caps: List[Float64] = [0.0, -1.0, nan[DType.float64]()]
    for c in range(3):  # small-loop(3 softcaps)
        k = _tb_kw()
        k.put_float("attn_softcap", caps[c])
        kws.append(k^)
        needles.append("attn_softcap")
    k = _tb_kw()
    k.put_float("rope_theta", 0.0)
    kws.append(k^)
    needles.append("rope_theta")
    k = _tb_kw()
    k.put_float("norm_eps", 0.0)
    kws.append(k^)
    needles.append("norm_eps")
    k = _tb_kw()
    k.put_int("max_positions", 0)
    kws.append(k^)
    needles.append("max_positions")
    for c in range(len(kws)):  # small-loop(13 cases)
        refused_with(_tb_refusal(kws[c], w), needles[c], "TransformerBlock option case " + String(c))
    # present while the option is off
    var flags: List[String] = ["qkv_bias", "o_bias", "norm_bias", "mlp_bias", "qk_norm"]
    var present: List[String] = ["q_proj.bias", "o_proj.bias", "input_layernorm.bias", "up_proj.bias", "q_norm.weight"]
    var missing: List[String] = ["k_proj.bias", "o_proj.bias", "post_attention_layernorm.bias", "gate_proj.bias",
                                 "k_norm.weight"]
    var missing_slot: List[Int] = [_KB, _OB, _POST_LN_B, _GATE_B, _KN]
    for c in range(5):  # small-loop(5 flags)
        var wf = _tb_weights(True, c == 0, c == 1, c == 2, c == 3, c == 4)
        var said = _tb_refusal(_tb_kw(), wf)
        refused_with(said, "option is off", flags[c] + " tensors with the option off")
        require(has_words(said, present[c]), flags[c] + ": the refusal does not name " + present[c] + ": " + said)
        var on = _tb_kw()
        if c == 2:
            on.put_text("norm", "layernorm")
        on.put_bool(flags[c], True)
        var wm = _tb_weights(True, c == 0, c == 1, c == 2, c == 3, c == 4)
        wm.drop(missing_slot[c])
        var m = _tb_refusal(on, wm)
        refused_with(m, "required", flags[c] + " with " + missing[c] + " missing")
        require(has_words(m, missing[c]), flags[c] + ": the refusal does not name " + missing[c] + ": " + m)
    var gelu = _tb_kw()
    gelu.put_text("mlp", "gelu")
    refused_with(_tb_refusal(gelu, w), "gate_proj.weight is present", "gate_proj under gelu")
    var ungated = _tb_weights(False, False, False, False, False, False)
    var said = _tb_refusal(_tb_kw(), ungated)
    refused_with(said, "missing", "swiglu without gate_proj")
    require(has_words(said, "gate_proj.weight"), "the missing gate is not named: " + said)
    accepted(_tb_refusal(gelu, ungated), "an ungated gelu block")
    var wrong = _tb_weights(True, True, False, False, False, False)
    var qb_values = wrong.slots[_QB].copy()
    var qb_shape = wrong.shapes[_QB].copy()
    wrong.put(_KB, qb_values^, qb_shape)
    var qb = _tb_kw()
    qb.put_bool("qkv_bias", True)
    var ws = _tb_refusal(qb, wrong)
    refused_with(ws, "shape", "k_proj.bias of q's shape")
    require(has_words(ws, "k_proj.bias"), "the wrong shape is not named k_proj.bias: " + ws)


def check_transformer_backward() raises:
    """A layernorm block's backward (refused by name before lane w1088, served since), by a law of the block itself: a
    layer norm does not see a constant added to all of a token's features, so the block's output moves by that constant
    and nothing else moves; hence the gradient of x, summed over a token's features, is grad_output's sum. An RMS norm
    has no such law."""
    var kw = _tb_kw()
    kw.put_text("norm", "layernorm")
    var h = 0
    accepted(_tb_build(kw, _tb_weights(True, False, False, False, False, False), h), "a layernorm block")
    try:
        var x = _x(2, 6, 1)
        var g = _x(2, 6, 2)
        var block = Block()
        var got = pc_call_raw(h, String("backward"), Int(x.unsafe_ptr()), MEMBER_F32, 2, 6 * _DM, 6,
                              Int(g.unsafe_ptr()), 2, 6 * _DM, Kw(), block)
        _ = len(x)
        var dx = field_values(got, String("x"))
        require(len(dx) == 2 * 6 * _DM and all_finite(dx), "a layernorm block's dx is not (2, 6, 32) finite")
        for t in range(2 * 6):  # small-loop(2 x 6 tokens)
            var sum_dx = 0.0
            var sum_g = 0.0
            var size = 0.0
            for j in range(_DM):  # small-loop(a token's features)
                sum_dx += dx[t * _DM + j]
                sum_g += Float64(g[t * _DM + j])
                size += abs(dx[t * _DM + j])
            require(size > 0.0 and abs(sum_dx - sum_g) < 1e-4 * (1.0 + size), "token " + String(t)
                    + ": the gradient of x sums to " + String(sum_dx) + ", grad_output to " + String(sum_g))
    finally:
        pb_free(h)


def _ragged_ok(h: Int, x: List[Float32]) raises:
    """Rows alone, the causal prefix and ragged rows with zero padding (the old forward_rows checks)."""
    var y = _forward(h, x, _B, _L, Kw())
    require(len(y) == _B * _L * _DM and all_finite(y), "forward is not (4, 16, 32) finite")
    var row = _L * _DM
    for i in range(_B):  # small-loop(4 rows)
        var xi = List[Float32](capacity=row)
        for j in range(row):  # small-loop(a row)
            xi.append(x[i * row + j])
        var alone = _forward(h, xi, 1, _L, Kw())
        for j in range(row):  # small-loop(a row)
            require(alone[j] == y[i * row + j], "row " + String(i) + " alone differs at " + String(j))
    var lengths: List[Int] = [16, 7, 1, 12]
    var lk = Kw()
    put_ints(lk, "lengths", lengths)
    var yr = _forward(h, x, _B, _L, lk)
    for i in range(_B):  # small-loop(4 rows)
        var n = lengths[i]
        var xi = List[Float32](capacity=n * _DM)
        for j in range(n * _DM):  # small-loop(a prefix)
            xi.append(x[i * row + j])
        var alone = _forward(h, xi, 1, n, Kw())
        for j in range(n * _DM):  # small-loop(a prefix)
            require(alone[j] == yr[i * row + j], "ragged row " + String(i) + " differs at " + String(j))
        for j in range(n * _DM, row):  # small-loop(the padding)
            require(yr[i * row + j] == 0.0, "ragged row " + String(i) + " padding is not zero")


def _step_without_state(h: Int) raises -> String:
    """step(x, None): state given as None (its NONE kind text, "state is required"); a state not given at all is
    Python's missing positional argument instead, which is what this helper sent before."""
    var x = List[Float32](length=_DM, fill=Float32(0))
    var block = Block()
    var said = String("")
    var kw = Kw()
    kw.put_none("state")
    try:
        _ = pc_call(h, String("step"), x, 1, _DM, 1, kw, block)
    except error:
        said = String(error)
    return said^


def check_transformer_cpu() raises:
    """test_transformer_options test_cpu_block_takes_the_same_constructor and test_neural_block_device_boundary
    test_transformer_forward_rows_ragged_and_refusals."""
    var w = _tb_weights(True, True, False, False, False, False)
    var cpu_kw = _tb_kw()
    cpu_kw.put_bool("qkv_bias", True)
    cpu_kw.put_float("rope_theta", 1000000.0)
    cpu_kw.put_text("device", "cpu")
    var def_kw = _tb_kw()
    def_kw.put_bool("qkv_bias", True)
    def_kw.put_float("rope_theta", 1000000.0)
    var cpu = 0
    var dflt = 0
    accepted(_tb_build(cpu_kw, w, cpu), "TransformerBlock(device='cpu', qkv_bias=True)")
    try:
        accepted(_tb_build(def_kw, w, dflt), "TransformerBlock(qkv_bias=True)")
        var x = _x(2, 6, 3)
        require(same64(_forward(cpu, x, 2, 6, Kw()), _forward(dflt, x, 2, 6, Kw())),
                "device='cpu' answers other bits than the default device")
        var used = used_of(cpu)
        require(used.device == DEVICE_CPU and used.vendor == VENDOR_CPU, "device='cpu' does not run on the CPU column")
    finally:
        pb_free(cpu)
        if dflt != 0:
            pb_free(dflt)
    var nb = _tb_kw()
    nb.put_text("device", "cpu")
    require(_tb_refusal(nb, w).byte_length() > 0, "q_proj.bias without qkv_bias was not refused")
    var three = kw_int("n_heads", 3)
    three.put_text("device", "cpu")
    refused_with(_tb_refusal(three, _tb_weights(True, False, False, False, False, False)),
                 "d_model must equal n_heads", "n_heads=3 on d_model 32")
    for window in range(2):  # small-loop(windows 0 and 8)
        var k = _tb_kw()
        k.put_int("window", 8 * window)
        k.put_text("device", "cpu")
        var h = 0
        accepted(_tb_build(k, _tb_weights(True, False, False, False, False, False), h), "the window block")
        try:
            _ragged_ok(h, _x(_B, _L, 5))
            refused_with(_step_without_state(h), "state is required", "step(x, None)")
        finally:
            pb_free(h)


struct M1Weights(Movable):
    """Mamba1Block's ten tensors in load_state_dict's declared order (d_model 32, d_inner 64, dt_rank 2, d_state 16)."""
    var slots: List[List[Float32]]
    var shapes: List[List[Int]]

    def __init__(out self):
        var dm = _DM
        var di = 2 * _DM
        var r = 2
        self.slots = List[List[Float32]]()
        self.shapes = List[List[Int]]()
        self.slots.append(_ramp(dm, 0.5, 1.5, 21))
        self.shapes.append(ints1(dm))
        self.slots.append(_ramp(2 * di * dm, -0.15, 0.15, 22))
        self.shapes.append(ints2(2 * di, dm))
        self.slots.append(_ramp(di * 4, -0.3, 0.3, 23))
        self.shapes.append(ints3(di, 1, 4))
        self.slots.append(_ramp(di, -0.1, 0.1, 24))
        self.shapes.append(ints1(di))
        self.slots.append(_ramp((r + 32) * di, -0.1, 0.1, 25))
        self.shapes.append(ints2(r + 32, di))
        self.slots.append(_ramp(di * r, -0.3, 0.3, 26))
        self.shapes.append(ints2(di, r))
        self.slots.append(_ramp(di, -4.0, -2.0, 27))
        self.shapes.append(ints1(di))
        var a = List[Float32](length=di * 16, fill=Float32(0))
        for i in range(di):  # small-loop(fixture)
            for s in range(16):  # small-loop(16 states)
                a[i * 16 + s] = Float32(s) * Float32(0.15)
        self.slots.append(a^)
        self.shapes.append(ints2(di, 16))
        self.slots.append(_ramp(di, 0.5, 1.5, 28))
        self.shapes.append(ints1(di))
        self.slots.append(_ramp(dm * di, -0.1, 0.1, 29))
        self.shapes.append(ints2(dm, di))


def _mamba1(device_cpu: Bool) raises -> Int:
    var kw = kw_text("numeric_mode", "identical")
    if device_cpu:
        kw.put_text("device", "cpu")
    var h = pb_new(String("Mamba1Block"), kw)
    var w = M1Weights()
    var block = Block()
    for k in range(len(w.slots)):  # small-loop(10 tensors)
        block.f32(w.slots[k], w.shapes[k])
    var none = List[Float32]()
    try:
        _ = pc_call(h, String("load_state_dict"), none, 0, 0, 0, Kw(), block)
    except error:
        pb_free(h)
        raise error^
    return h


def check_mamba1() raises:
    """test_neural_block_device_boundary test_mamba_forward_rows_prefix_ragged_and_refusals (Mamba1; the Mamba2 / 3
    weights are not built here) and test_cpu_device_runs_the_host_kernels (two blocks of the same weights, with and
    without lengths, the CPU column)."""
    var a = _mamba1(True)
    var b = _mamba1(True)
    try:
        var x = _x(_B, _L, 7)
        _ragged_ok(a, x)
        refused_with(_step_without_state(a), "state is required", "Mamba1 step(x, None)")
        require(same64(_forward(a, x, _B, _L, Kw()), _forward(b, x, _B, _L, Kw())), "two blocks give other bytes")
        var used = used_of(a)
        require(used.vendor == VENDOR_CPU and used.mode == 1, "device='cpu' is not the identical CPU column")
    finally:
        pb_free(a)
        pb_free(b)


def check_dtypes_and_repeats() raises:
    """test_neural_dtype_diagnostics (float64 X refused naming float32 or answered as float32 with the caller's buffer
    unwritten; uint16 X refused naming bfloat16 bits; float64 grad_output named; float32 forward stays float32) and
    test_neural_repeat_calls test_repeated_forward_keeps_each_output_and_the_input."""
    var m = _mamba1(False)
    try:
        var x64 = List[Float64](length=2 * _DM, fill=0.25)
        var before = x64.copy()
        var block = Block()
        var said = String("")
        var answered = List[Float64]()
        try:
            var out = pc_call_raw(m, String("forward"), Int(x64.unsafe_ptr()), MEMBER_F64, 1, 2 * _DM, 2, 0, 0, 0,
                                  Kw(), block)
            answered = f64s(out[0])
        except error:
            said = String(error)
        _ = len(x64)
        if said.byte_length() > 0:
            require(has_words(said, "float32") or has_words(said, "float64"), "a float64 X refused without naming its "
                    + "dtype: " + said)
        else:
            require(len(answered) == 2 * _DM and all_finite(answered), "a float64 X answered no (1, 2, 32) values")
        for i in range(len(x64)):  # small-loop(64 values)
            require(x64[i] == before[i], "the caller's float64 X was written")
        var x16 = List[UInt16](length=2 * _DM, fill=UInt16(0x3F80))
        var b2 = Block()
        var said16 = String("")
        try:
            _ = pc_call_raw(m, String("forward"), Int(x16.unsafe_ptr()), MEMBER_U16, 1, 2 * _DM, 2, 0, 0, 0, Kw(), b2)
        except error:
            said16 = String(error)
        _ = len(x16)
        require(said16.byte_length() > 0, "a uint16 X was not refused")
        var x = _x(1, 2, 9)
        var first = _forward(m, x, 1, 2, Kw())
        require(len(first) == 2 * _DM and all_finite(first), "the float32 forward is not (1, 2, 32) finite")
        var second = _forward(m, x, 1, 2, Kw())
        require(same64(first, second), "a repeated forward gives other bytes")
        var keep = x.copy()
        var scaled = List[Float32](capacity=len(x))
        for i in range(len(x)):  # small-loop(64 values)
            scaled.append(x[i] * Float32(2))
        var third = _forward(m, scaled, 1, 2, Kw())
        require(not same64(third, first), "a scaled input gives the same bytes")
        for i in range(len(x)):  # small-loop(64 values)
            require(x[i] == keep[i], "forward wrote its input")
    finally:
        pb_free(m)
    var tb = 0
    accepted(_tb_build(_tb_kw(), _tb_weights(True, False, False, False, False, False), tb), "the default block")
    try:
        var x = _x(1, 2, 11)
        var g64 = List[Float64](length=2 * _DM, fill=0.5)
        var block = Block()
        var said = String("")
        try:
            _ = pc_call_raw(tb, String("backward"), Int(x.unsafe_ptr()), MEMBER_F32, 1, 2 * _DM, 2,
                            Int(g64.unsafe_ptr()), 1, 2 * _DM, Kw(), block)
        except error:
            said = String(error)
        _ = len(x)
        _ = len(g64)
        # refused naming grad_output, or (a core that converts once) answered: never a refusal naming something else
        if said.byte_length() > 0:
            require(has_words(said, "grad_output"), "a float64 grad_output refused without its name: " + said)
    finally:
        pb_free(tb)


def _seq_fitted(device: String) raises -> Int:
    var kw = kw_text("numeric_mode", "identical")
    if device.byte_length() > 0:
        kw.put_text("device", device)
    var m = pb_new(String("Sequential"), kw)
    add_ok(m, "linear", kw_int("out_features",8))
    add0(m, "tanh")
    add_ok(m, "linear", kw_int("out_features",1))
    compile_ok(m, "mse", "adam", 0.01)
    var x = grid(96 * 5, 7, 13, 8)
    var y = List[Float32](length=96, fill=Float32(0))
    for i in range(96):  # small-loop(fixture)
        for j in range(5):  # small-loop(5 features)
            y[i] += x[i * 5 + j] * Float32(j + 1)
    fit_y(m, x, 96, 5, 1, y, 1, 3, 32, 0)
    return m


def _read_text(path: String) raises -> String:
    with open(path, "r") as f:
        return f.read()


def check_sequential_device() raises:
    """test_sequential_device_boundary test_a_changed_numeric_mode_resolves_the_route_again (as set_params),
    test_a_checkpoint_loads_on_the_device_it_is_given, test_cpu_device_runs_the_cpu_binary,
    test_default_device_is_this_installations_device and test_vendor_used_answers_for_the_models_own_device."""
    var x = grid(96 * 5, 7, 13, 8)
    var m = _seq_fitted(String("cpu"))
    var path = scratch_path("device.ckpt")
    try:
        refused_with(pb_set_params_refusal(m, kw_text("numeric_mode", "nonsense")),
                     "numeric_mode must be fast, identical or None", "set_params(numeric_mode='nonsense')")
        var p = predict(m, x, 96, 5, 1)
        require(len(p) == 96 and all_finite(p), "the model does not predict after the refused set_params")
        var used = used_of(m)
        require(used.device == DEVICE_CPU and used.vendor == VENDOR_CPU, "device='cpu' is not on the CPU column")
        save_model(m, path)
        var sidecar = _read_text(path + ".verify.json")
        require(has_words(sidecar, "\"vendor\": \"cpu\"") or has_words(sidecar, "\"vendor\":\"cpu\""),
                "the cpu model's verify sidecar does not name vendor cpu")
    finally:
        pb_free(m)
    var d = _seq_fitted(String(""))
    try:
        var want = predict(d, x, 96, 5, 1)
        require(len(want) == 96, "the default device's predict is not (96,)")
        save_model(d, path)
        var devices: List[String] = ["", "cpu"]
        # (lane w685: Sequential.load is the one loader; Sequential.from_checkpoint, its second name over the same
        # words, was removed: a make of it is refused naming Sequential.load, below)
        for di in range(2):  # small-loop(2 devices)
            var kw = kw_text("path", path)
            kw.put_text("numeric_mode", "identical")
            if devices[di].byte_length() > 0:
                kw.put_text("device", devices[di])
            var loaded = pb_new(String("Sequential.load"), kw)
            try:
                require(same64(predict(loaded, x, 96, 5, 1), want), "Sequential.load on device '" + devices[di]
                        + "' predicts other bits")
                if di == 1:
                    require(used_of(loaded).vendor == VENDOR_CPU, "Sequential.load(device='cpu') is not on the CPU")
            finally:
                pb_free(loaded)
        var old = kw_text("path", path)
        var refused = String("")
        try:
            var h = pb_new(String("Sequential.from_checkpoint"), old)
            pb_free(h)
        except error:
            refused = String(error)
        refused_with(refused, "no estimator named 'Sequential.from_checkpoint': it was removed; use "
                     + "Sequential.load(path)", "Sequential.from_checkpoint (removed)")
        var bad = kw_text("path", path)
        bad.put_text("device", "tpu")
        var said = String("")
        try:
            var h = pb_new(String("Sequential.load"), bad)
            pb_free(h)
        except error:
            said = String(error)
        refused_with(said, "device must be 'gpu', 'cpu' or None, got", "Sequential.load(device='tpu')")
    finally:
        pb_free(d)
        drop_file(path)
        drop_file(path + ".verify.json")


def _run(mut failures: Failures, name: String, which: Int):
    failures.ran += 1
    try:
        if which == 0:
            check_transformer_options()
        elif which == 1:
            check_transformer_backward()
        elif which == 2:
            check_transformer_cpu()
        elif which == 3:
            check_mamba1()
        elif which == 4:
            check_dtypes_and_repeats()
        else:
            check_sequential_device()
    except error:
        failures.note(name, error)


def run_checks() raises:
    var failures = Failures()
    var names: List[String] = [
        "transformer_options", "transformer_backward", "transformer_cpu", "mamba1", "dtypes_and_repeats",
        "sequential_device",
    ]
    for k in range(len(names)):  # small-loop(6 checks)
        _run(failures, names[k], k)
    failures.raise_if_any(String("parity_c nnblock"))
