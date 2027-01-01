# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Parity of the nn layer families with the deleted Python boundary tests (audit parity-tests E, chunk 5): the
behaviours those tests pinned that nn_cbw.mojo, nn_ckpt.mojo, nn_conv3d.mojo and nn_qkv.mojo do not check.

The old tests were bindings/mojolearn/tests/test_nn_cbw_boundary.py, test_nn_ckpt_boundary.py,
test_nn_conv3d_boundary.py and test_nn_qkv_boundary.py (git show e8b04101e1^:...). Each case cites the old test.

Cases (independent; the CPU column runs them across host cores on HostExec, the device column one after another on
DeviceExec, whose sessions share one device context):
  0  custom op (test_my_tanh_equals_builtin_tanh_bit_for_bit): MyTanh's forward VALUES equal the built-in tanh's word
     for word (nn_cbw.mojo checks the gradient words only);
  1  custom op (test_several_outputs_and_saved_extras): forward (tanh(x), x * x, x), outputs=2, saved [0, 2]: two
     outputs of x's shape, and the gradient of 3 sum(a) + 0.5 sum(b) is 3 (1 - tanh(x)^2) + x (float64, 1e-5);
  2  custom op refusals (test_signature_mismatches_are_refused_by_name, test_dropout_inside_a_custom_program_is_
     refused_by_name, test_call_refusals_and_first_order_only): a gradient of the wrong shape, a forward reading a
     session tensor as a parameter, a dropout in either program, an unknown operation id, a call with two inputs,
     an input of another rank, and hvp through the rule;
  3  checkpoint refusals (test_refusals_name_the_mismatch, test_create_graph_through_a_checkpoint_is_refused): the
     input count, an input shape, the parameter count, a negative counter, and backward(create_graph=True);
  4  Sequential 3-D layer words (test_layers_describe_their_arguments, test_valid_padding_is_zero): conv3d,
     max_pool3d, avg_pool3d and adaptive_avg_pool3d write the packed words the old layers held;
  5  Sequential 3-D layer refusals at add (test_refusals_at_add): the twelve rows, each refused naming its argument;
  6  attention refusals (test_refusals_name_the_problem, the two rows nn_qkv.mojo does not have): ids q, scale inf;
  7  attention masks (test_mask_kinds_and_a_fully_masked_row): the boolean (ids) mask and the additive (0 / -inf)
     mask give the same words, the fully masked row is +0.0, every word finite;
  8  attention in a captured program (test_captured_program_save_load_round_trip): the program, and the program
     read back from its words, give the eager words.
"""
from std.math import tanh as tanh64, isfinite
from std.memory import bitcast
from std.testing import TestSuite
from autograd.ops_api import OpsSession
from autograd.program import OpsProgram, program_words, program_from_words
from autograd.nn_ckpt_frontend import checkpoint_session
from autograd.nn_qkv import OPS_ATTENTION_QKV
from autograd.rankn import ShapeN
from autograd.sequential_admit import seq_layer_words
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT
from core.member_schema_types import SCHEMA_VALUE_NONE, SCHEMA_VALUE_NUMBERS
from core.cast_in import CastIn, CAST_KIND_SIGNED
from core.hostptr import f32_ptr
from sequence.ops import FP
from sequence.exec_trait import Exec
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from checks.native_tests.ops_higher_common import tensor, op1, op2, total, scale, values, gradient, same_words
from checks.native_tests.core_ops_common import normal
from checks.native_tests.testsuite_cases import check_cases, check_cases_serial, CPU_COLUMN_BUILD, require


comptime PARITY_NN_LAYERS_CASES = 9

comptime _MATMUL = 1
comptime _ADD = 2
comptime _SUB = 3
comptime _MUL = 4
comptime _TANH = 8
comptime _DROPOUT = 21
comptime _FULL = 30

comptime _ROWS = 4
comptime _COLS = 3


def _dims() -> List[Int]:
    var d: List[Int] = [_ROWS, _COLS]
    return d^


def _said_has(said: String, words: String, what: String) raises:
    require(said.find(words) >= 0, what + ": expected '" + words + "', got '" + said + "'")


def _full[E: Exec & Movable & Deinitable](mut s: OpsSession[E], value: Float32) raises -> Int:
    var ints: List[Int] = [1, 1]
    var fs: List[Float32] = [value]
    return s.op(_FULL, List[Int](), ints, fs)


def _drop[E: Exec & Movable & Deinitable](mut s: OpsSession[E], a: Int) raises -> Int:
    """Session.dropout(a, 0.5, seed=7)."""
    var hs: List[Int] = [a]
    var di: List[Int] = [7, 0, 0]
    var df: List[Float32] = [Float32(0.5)]
    return s.op(_DROPOUT, hs, di, df)


def _tanh_forward[E: Exec & Movable & Deinitable](mut cap: OpsSession[E]) raises -> Int:
    """MyTanh's forward program id: x -> tanh(x)."""
    var zeros = List[Float32](length=_ROWS * _COLS, fill=0)
    var x = tensor(cap, zeros, _dims())
    return cap.capture([x], [op1(cap, _TANH, x)])


def _tanh_backward[E: Exec & Movable & Deinitable](mut cap: OpsSession[E]) raises -> Int:
    """MyTanh's backward program id: (y, g) -> g (1 - y y)."""
    var zeros = List[Float32](length=_ROWS * _COLS, fill=0)
    var y = tensor(cap, zeros, _dims())
    var g = tensor(cap, zeros, _dims())
    var one = _full(cap, 1)
    var dx = op2(cap, _MUL, g, op2(cap, _SUB, one, op2(cap, _MUL, y, y)))
    return cap.capture([y, g], [dx])


def _my_tanh[E: Exec & Movable & Deinitable](mut cap: OpsSession[E], mut s: OpsSession[E]) raises -> Int:
    var fid = _tanh_forward(cap)
    var bid = _tanh_backward(cap)
    var saved: List[Int] = [0]
    return s.cbw_define(cap.program(fid), cap.program(bid), saved, 1)


def _call1[E: Exec & Movable & Deinitable](mut s: OpsSession[E], op_id: Int, x: Int) raises -> Int:
    var outs = s.cbw_call(op_id, [x])
    require(len(outs) == 1, "MyTanh returns one output")
    return outs[0]


def _same_shape(got: ShapeN, want: List[Int], what: String) raises:
    require(got.ndim == len(want), what + ": rank " + String(got.ndim) + ", want " + String(len(want)))
    for k in range(len(want)):  # small-loop(rank)
        require(got.d[k] == want[k], what + ": axis " + String(k) + " is " + String(got.d[k]) + ", want "
                + String(want[k]))


# ---------------------------------------------------------------- case 0: forward values against the built-in tanh
def run_tanh_values[E: Exec & Movable & Deinitable](
    mut cap: OpsSession[E], mut s: OpsSession[E], mut r: OpsSession[E],
) raises:
    var w0 = normal(_ROWS * _COLS, 70)
    var op_id = _my_tanh(cap, s)
    var w = tensor(s, w0, _dims(), True)
    var got = values(s, _call1(s, op_id, w), _dims())
    var wr = tensor(r, w0, _dims(), True)
    var want = values(r, op1(r, _TANH, wr), _dims())
    same_words(got, want, "MyTanh's forward values against the built-in tanh's")


# ---------------------------------------------------------------- case 1: several outputs and saved extras
def run_several_outputs[E: Exec & Movable & Deinitable](mut cap: OpsSession[E], mut s: OpsSession[E]) raises:
    var zeros = List[Float32](length=_ROWS * _COLS, fill=0)
    var x = tensor(cap, zeros, _dims())
    # outputs (tanh(x), x * x); x itself is a saved extra (output 2)
    var fid = cap.capture([x], [op1(cap, _TANH, x), op2(cap, _MUL, x, x), x])
    var y = tensor(cap, zeros, _dims())
    var xs = tensor(cap, zeros, _dims())
    var g0 = tensor(cap, zeros, _dims())
    var g1 = tensor(cap, zeros, _dims())
    var one = _full(cap, 1)
    var two = _full(cap, 2)
    var tanh_part = op2(cap, _MUL, g0, op2(cap, _SUB, one, op2(cap, _MUL, y, y)))
    var square_part = op2(cap, _MUL, g1, op2(cap, _MUL, two, xs))
    var bid = cap.capture([y, xs, g0, g1], [op2(cap, _ADD, tanh_part, square_part)])
    var saved: List[Int] = [0, 2]
    var op_id = s.cbw_define(cap.program(fid), cap.program(bid), saved, 2)
    var x0 = normal(_ROWS * _COLS, 72)
    var w = tensor(s, x0, _dims(), True)
    var outs = s.cbw_call(op_id, [w])
    require(len(outs) == 2, "outputs=2: the call returns " + String(len(outs)) + " outputs")
    _same_shape(s.shape_nd(outs[0]), _dims(), "output 0")
    _same_shape(s.shape_nd(outs[1]), _dims(), "output 1")
    var loss = op2(s, _ADD, scale(s, total(s, outs[0]), 3), scale(s, total(s, outs[1]), 0.5))
    s.backward(loss, False)
    var got = gradient(s, w, _dims())
    for i in range(len(got)):  # small-loop(check elements)
        var t = tanh64(Float64(x0[i]))
        var want = 3.0 * (1.0 - t * t) + Float64(x0[i])
        require(abs(Float64(got[i]) - want) <= 1e-5 + 1e-5 * abs(want),
                "several outputs: the gradient at " + String(i) + " is " + String(got[i]) + ", float64 "
                + String(want))


# ---------------------------------------------------------------- case 2: custom op refusals
def _define_refused[E: Exec & Movable & Deinitable](
    mut cap: OpsSession[E], mut s: OpsSession[E], fid: Int, bid: Int, words: String,
) raises:
    var said = String("")
    var saved: List[Int] = [0]
    try:
        _ = s.cbw_define(cap.program(fid), cap.program(bid), saved, 1)
    except e:
        said = String(e)
    _said_has(said, words, "custom_op")


def run_custom_refusals[E: Exec & Movable & Deinitable](mut cap: OpsSession[E], mut s: OpsSession[E]) raises:
    var zeros = List[Float32](length=_ROWS * _COLS, fill=0)
    var fwd = _tanh_forward(cap)
    var bwd = _tanh_backward(cap)
    # a backward whose gradient is (1, 1), not the input's (4, 3)
    var y2 = tensor(cap, zeros, _dims())
    var g2 = tensor(cap, zeros, _dims())
    var wrong_out = cap.capture([y2, g2], [total(cap, g2)])
    _define_refused(cap, s, fwd, wrong_out, "gradient 0 has shape")
    # a forward that reads a session tensor that is not one of its inputs
    var x = tensor(cap, zeros, _dims())
    var weight = tensor(cap, List[Float32](length=_ROWS * _COLS, fill=1), _dims())
    var reads_param = cap.capture([x], [op2(cap, _MUL, x, weight)])
    _define_refused(cap, s, reads_param, bwd, "reads 1 session tensors as parameters")
    # a dropout in either program (its captured key would repeat every call)
    var xd = tensor(cap, zeros, _dims())
    var drop_forward = cap.capture([xd], [op1(cap, _TANH, _drop(cap, xd))])
    _define_refused(cap, s, drop_forward, bwd, "the forward program holds a dropout (node 0)")
    var yd = tensor(cap, zeros, _dims())
    var gd = tensor(cap, zeros, _dims())
    var drop_backward = cap.capture([yd, gd], [_drop(cap, gd)])
    _define_refused(cap, s, fwd, drop_backward, "the backward program holds a dropout (node 0)")
    # call refusals
    var said = String("")
    try:
        _ = s.cbw_call(99, [tensor(s, zeros, _dims())])
    except e:
        said = String(e)
    _said_has(said, "is not a custom operation of this session", "custom(99, ...)")
    var op_id = _my_tanh(cap, s)
    said = String("")
    try:
        _ = s.cbw_call(op_id, [tensor(s, zeros, _dims()), tensor(s, zeros, _dims())])
    except e:
        said = String(e)
    _said_has(said, "takes 1 inputs, got 2", "custom with two inputs")
    said = String("")
    try:
        var d3: List[Int] = [2, _ROWS, _COLS]
        _ = s.cbw_call(op_id, [tensor(s, List[Float32](length=2 * _ROWS * _COLS, fill=0), d3)])
    except e:
        said = String(e)
    _said_has(said, "the rank must match", "custom with a rank-3 input")
    var w = tensor(s, zeros, _dims(), True)
    var loss = total(s, _call1(s, op_id, w))
    var v = tensor(s, List[Float32](length=_ROWS * _COLS, fill=1), _dims())
    said = String("")
    try:
        _ = s.hvp(loss, [w], [v])
    except e:
        said = String(e)
    _said_has(said, "first order only", "hvp through a custom rule")


# ---------------------------------------------------------------- case 3: checkpoint refusals
comptime _B = 2
comptime _F = 3
comptime _H = 4


def _segment[E: Exec & Movable & Deinitable](mut c: OpsSession[E]) raises -> Int:
    """x (2, 3) -> tanh(tanh(x W1) W2), W1 = 0.2, W2 = -0.1 (the old test's _segment)."""
    var x = tensor(c, List[Float32](length=_B * _F, fill=0), [_B, _F])
    var w1 = tensor(c, List[Float32](length=_F * _H, fill=0.2), [_F, _H])
    var w2 = tensor(c, List[Float32](length=_H * _F, fill=-0.1), [_H, _F])
    var h = op1(c, _TANH, op2(c, _MATMUL, x, w1))
    var y = op1(c, _TANH, op2(c, _MATMUL, h, w2))
    return c.capture([x], [y])


def _x_values() -> List[Float32]:
    """np.arange(6).reshape(2, 3) / 10."""
    var v = List[Float32](length=_B * _F, fill=0)
    for i in range(_B * _F):  # small-loop(check data)
        v[i] = Float32(i) / Float32(10)
    return v^


def _checkpoint_refused[E: Exec & Movable & Deinitable](
    mut c: OpsSession[E], seg: OpsProgram, inputs: List[Int], params: List[Int], counter: Int, words: String,
) raises:
    var said = String("")
    try:
        _ = checkpoint_session(c, seg, inputs, params, counter, True)
    except e:
        said = String(e)
    _said_has(said, words, "checkpoint")


def run_checkpoint_refusals[E: Exec & Movable & Deinitable](mut c: OpsSession[E], mut s: OpsSession[E]) raises:
    var seg = c.program(_segment(c))
    var x = tensor(c, _x_values(), [_B, _F])
    _checkpoint_refused(c, seg, [x, x], seg.params, 0, "the segment takes 1 inputs")
    var wide = tensor(c, List[Float32](length=_B * 5, fill=0), [_B, 5])
    _checkpoint_refused(c, seg, [wide], seg.params, 0, "input 0 is (2, 5) but the segment's input 0 is (2, 3)")
    var one: List[Int] = [seg.params[0]]
    _checkpoint_refused(c, seg, [x], one, 0, "the segment reads 2 parameters; params names 1")
    _checkpoint_refused(c, seg, [x], seg.params, -1, "counter must be >= 0")
    # backward(create_graph=True) through a checkpointed segment
    var w1 = tensor(s, List[Float32](length=_F * _H, fill=0.2), [_F, _H], True)
    var w2 = tensor(s, List[Float32](length=_H * _F, fill=-0.1), [_H, _F], True)
    var xs = tensor(s, _x_values(), [_B, _F])
    var y = checkpoint_session(s, seg, [xs], [w1, w2], 0, True)
    var said = String("")
    try:
        s.backward_graph(total(s, y[0]))
    except e:
        said = String(e)
    _said_has(said, "first order only", "backward(create_graph=True) through a checkpoint")


# ---------------------------------------------------------------- cases 4, 5: Sequential 3-D layer words
def _pack(d: Int, h: Int, w: Int) -> Int:
    return d | (h << 10) | (w << 20)


def _int(x: Int) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_INT, Float64(x), String(""))


def _bool(x: Bool) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if x else 0.0, String(""))


def _text(x: String) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, x.copy())


def _none() -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))


def _ints(values: List[Int]) -> SchemaValue:
    """A tuple of ints (MOJOLEARN_VALUE_INTEGERS: `exact` holds the elements, autograd/sequential_admit.mojo _items)."""
    var v = SchemaValue(SCHEMA_VALUE_NUMBERS, 0.0, String(""))
    for k in range(len(values)):  # small-loop(tuple elements)
        v.numbers.append(Float64(values[k]))
        v.exact.append(Int64(values[k]))
    return v^


def _args(name: String, o: List[SchemaValue], want: List[Int]) raises:
    """The six argument words of a record (words 5 .. 10) against the old Sequential.layers[i][1]."""
    var w = seq_layer_words(name, o)
    require(len(w) >= 11, name + ": " + String(len(w)) + " words")
    for k in range(6):  # small-loop(the six argument words)
        require(Int(w[5 + k]) == want[k], name + " argument word " + String(k) + ": " + String(Int(w[5 + k]))
                + ", want " + String(want[k]))


def run_layer_words() raises:
    # conv3d(4, (3, 1, 3), stride=(1, 2, 1), padding=(1, 0, 1), dilation=(2, 1, 1), groups=2, bias=False)
    var conv: List[SchemaValue] = [_int(4), _ints([3, 1, 3]), _ints([1, 2, 1]), _ints([1, 0, 1]), _ints([2, 1, 1]),
                                   _int(2), _bool(False), _text("zeros")]
    _args("conv3d", conv, [4, _pack(3, 1, 3), _pack(1, 2, 1), _pack(1, 0, 1), 0 + 2 * 2, _pack(2, 1, 1)])
    # max_pool3d(2, padding=1, ceil_mode=True)
    var mp: List[SchemaValue] = [_int(2), _none(), _int(1), _int(1), _bool(False), _bool(True)]
    _args("max_pool3d", mp, [_pack(2, 2, 2), _pack(2, 2, 2), _pack(1, 1, 1), _pack(1, 1, 1), 1, 0])
    # avg_pool3d(3, stride=1, padding=1, count_include_pad=False, divisor_override=7)
    var ap: List[SchemaValue] = [_int(3), _int(1), _int(1), _bool(False), _bool(False), _int(7)]
    _args("avg_pool3d", ap, [_pack(3, 3, 3), _pack(1, 1, 1), _pack(1, 1, 1), 0, 0, 7])
    # adaptive_avg_pool3d((1, 2, 1))
    var ad: List[SchemaValue] = [_ints([1, 2, 1])]
    _args("adaptive_avg_pool3d", ad, [_pack(1, 2, 1), 0, 0, 0, 0, 0])
    # padding='valid' is zero
    var valid: List[SchemaValue] = [_int(2), _int(3), _int(1), _text("valid"), _int(1), _int(1), _bool(True),
                                    _text("zeros")]
    var w = seq_layer_words("conv3d", valid)
    require(Int(w[8]) == 0, "conv3d padding='valid': " + String(Int(w[8])) + ", want 0")


def _conv(oc: SchemaValue, kernel: SchemaValue, stride: SchemaValue, padding: SchemaValue) -> List[SchemaValue]:
    var o: List[SchemaValue] = [oc.copy(), kernel.copy(), stride.copy(), padding.copy(), _int(1), _int(1), _bool(True),
                                _text("zeros")]
    return o^


def _add_refused(name: String, o: List[SchemaValue], words: String) raises:
    var said = String("")
    try:
        _ = seq_layer_words(name, o)
    except e:
        said = String(e)
    _said_has(said, words, name)


def run_layer_refusals() raises:
    _add_refused("conv3d", _conv(_int(2), _ints([3, 3]), _int(1), _int(0)), "tuple of three")
    _add_refused("conv3d", _conv(_int(2), _int(3), _int(1), _text("full")), "'valid' or 'same'")
    _add_refused("conv3d", _conv(_int(2), _int(3), _int(2), _text("same")), "strided")
    _add_refused("conv3d", _conv(_int(2), _int(2), _int(1), _text("same")), "even on every axis")
    _add_refused("conv3d", _conv(_int(0), _int(3), _int(1), _int(0)), "out_channels")
    _add_refused("conv3d", _conv(_int(2), _int(3), _int(0), _int(0)), "stride")
    _add_refused("conv3d", _conv(_int(2), _int(2048), _int(1), _int(0)), "1023")
    var mp_indices: List[SchemaValue] = [_int(2), _none(), _int(0), _int(1), _bool(True), _bool(False)]
    _add_refused("max_pool3d", mp_indices, "return_indices")
    var mp_pad: List[SchemaValue] = [_int(2), _none(), _int(2), _int(1), _bool(False), _bool(False)]
    _add_refused("max_pool3d", mp_pad, "half of kernel_size")
    var ap_pad: List[SchemaValue] = [_ints([3, 3, 2]), _none(), _ints([1, 1, 2]), _bool(False), _bool(True), _none()]
    _add_refused("avg_pool3d", ap_pad, "half of kernel_size")
    var ap_div: List[SchemaValue] = [_int(2), _none(), _int(0), _bool(False), _bool(True), _int(0)]
    _add_refused("avg_pool3d", ap_div, "divisor_override")
    var ad: List[SchemaValue] = [_int(0)]
    _add_refused("adaptive_avg_pool3d", ad, "output_size")


# ---------------------------------------------------------------- cases 6, 7, 8: attention
def _attention[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], hs: List[Int], causal: Bool, scale_given: Bool, kind: Int, scale_value: Float32,
) raises -> Int:
    var ints: List[Int] = [1 if causal else 0, 1 if scale_given else 0, kind]
    var fs: List[Float32] = [scale_value]
    return s.op(OPS_ATTENTION_QKV, hs, ints, fs)


def _ids[E: Exec & Movable & Deinitable](mut s: OpsSession[E], words: List[Int32], dims: List[Int]) raises -> Int:
    var cols = dims[len(dims) - 1]
    var src = CastIn(Int(words.unsafe_ptr()), CAST_KIND_SIGNED, 4, len(words) // cols, cols, cols * 4, 4)
    var h = s.upload_ids(src, ShapeN.of(dims))
    _ = len(words)  # keep-alive past the upload
    return h


def run_attention_refusals[E: Exec & Movable & Deinitable](mut s: OpsSession[E]) raises:
    var d: List[Int] = [1, 2, 4, 3]
    var q = tensor(s, normal(24, 1), d)
    var k = tensor(s, normal(24, 2), d)
    var qi = _ids(s, List[Int32](length=24, fill=0), d)
    var said = String("")
    try:
        _ = _attention(s, [qi, k, k], False, False, 0, Float32(0))
    except e:
        said = String(e)
    _said_has(said, "floating-point", "attention with an ids q")
    said = String("")
    try:
        _ = _attention(s, [q, k, k], False, True, 0, bitcast[DType.float32](UInt32(0x7F800000)))
    except e:
        said = String(e)
    _said_has(said, "scale must be a finite number", "attention with scale=inf")


def run_attention_masks[E: Exec & Movable & Deinitable](mut s: OpsSession[E]) raises:
    var q = tensor(s, normal(8, 11), [1, 1, 2, 4])
    var k = tensor(s, normal(12, 12), [1, 1, 3, 4])
    var v = tensor(s, normal(6, 13), [1, 1, 3, 2])
    var keep: List[Int32] = [1, 0, 1, 0, 0, 0]
    var md: List[Int] = [2, 3]
    var boolean_mask = _ids(s, keep, md)
    var minus_inf = bitcast[DType.float32](UInt32(0xFF800000))
    var additive_values: List[Float32] = [0, minus_inf, 0, minus_inf, minus_inf, minus_inf]
    var additive_mask = tensor(s, additive_values, md)
    var od: List[Int] = [1, 1, 2, 2]
    var boolean = values(s, _attention(s, [q, k, v, boolean_mask], False, False, 1, Float32(0)), od)
    var additive = values(s, _attention(s, [q, k, v, additive_mask], False, False, 2, Float32(0)), od)
    same_words(boolean, additive, "the boolean and the additive spelling of one mask")
    for u in range(2):  # small-loop(the fully masked row's two values)
        require(bitcast[DType.uint32](boolean[2 + u]) == UInt32(0), "the fully masked row is not +0.0")
    for i in range(len(boolean)):  # small-loop(check values)
        require(isfinite(boolean[i]), "attention output non-finite at " + String(i))


def run_attention_program[E: Exec & Movable & Deinitable](mut c: OpsSession[E]) raises:
    var qd: List[Int] = [2, 2, 3, 4]
    var kd: List[Int] = [2, 1, 5, 4]
    var md: List[Int] = [2, 1, 1, 5]
    var od: List[Int] = [2, 2, 3, 4]
    var qv = normal(48, 21)
    var kv = normal(40, 22)
    var vv = normal(40, 23)
    var keep = List[Int32](length=10, fill=1)
    keep[8] = 0
    keep[9] = 0
    var hq = tensor(c, qv, qd)
    var hk = tensor(c, kv, kd)
    var hv = tensor(c, vv, kd)
    var hm = _ids(c, keep, md)
    var out = _attention(c, [hq, hk, hv, hm], False, False, 1, Float32(0))
    var eager = values(c, out, od)
    var pid = c.capture([hq, hk, hv, hm], [out])
    var p = c.program(pid)
    for round in range(2):  # small-loop(the captured program, then the program read back from its words)
        var run_id = pid
        if round == 1:
            var words = program_words(p)
            var back = program_from_words(words[0], words[1], "parity_nn_layers attention")
            for j in range(len(back.params)):  # small-loop(the program's parameters)
                back.params[j] = p.params[j]
            run_id = c.add_program(back^)
        var srcs = List[CastIn]()
        srcs.append(CastIn.f32_c(Int(qv.unsafe_ptr()), 12, 4))
        srcs.append(CastIn.f32_c(Int(kv.unsafe_ptr()), 10, 4))
        srcs.append(CastIn.f32_c(Int(vv.unsafe_ptr()), 10, 4))
        srcs.append(CastIn(Int(keep.unsafe_ptr()), CAST_KIND_SIGNED, 4, 2, 5, 20, 4))
        var yo = List[Float32](length=48, fill=0)
        var dsts = List[FP]()
        dsts.append(f32_ptr(Int(yo.unsafe_ptr())))
        c.run_program(run_id, srcs, dsts)
        _ = len(qv)
        _ = len(kv)
        _ = len(vv)
        _ = len(keep)
        same_words(yo, eager, "attention program" + (" read back from its words" if round == 1 else ""))


# ---------------------------------------------------------------- the cases
def run_parity_nn_layers_case[E: Exec & Movable & Deinitable](
    mut cap: OpsSession[E], mut s: OpsSession[E], mut r: OpsSession[E], case_id: Int,
) raises:
    if case_id == 0:
        run_tanh_values(cap, s, r)
    elif case_id == 1:
        run_several_outputs(cap, s)
    elif case_id == 2:
        run_custom_refusals(cap, s)
    elif case_id == 3:
        run_checkpoint_refusals(cap, s)
    elif case_id == 4:
        run_layer_words()
    elif case_id == 5:
        run_layer_refusals()
    elif case_id == 6:
        run_attention_refusals(cap)
    elif case_id == 7:
        run_attention_masks(cap)
    elif case_id == 8:
        run_attention_program(cap)
    else:
        raise Error("unknown parity_nn_layers case")


def test_parity_nn_layers() raises:
    comptime if CPU_COLUMN_BUILD:
        def host_case(case_id: Int) raises:
            var cap = OpsSession[HostExec](HostExec(), False)
            var s = OpsSession[HostExec](HostExec(), True)
            var r = OpsSession[HostExec](HostExec(), True)
            try:
                run_parity_nn_layers_case(cap, s, r, case_id)
            except error:
                cap.close()
                s.close()
                r.close()
                raise error
            cap.close()
            s.close()
            r.close()
        check_cases("parity_nn_layers", PARITY_NN_LAYERS_CASES, host_case)
    else:
        def device_case(case_id: Int) raises:
            var cap = OpsSession[DeviceExec](DeviceExec(), False)
            var s = OpsSession[DeviceExec](DeviceExec(), True)
            var r = OpsSession[DeviceExec](DeviceExec(), True)
            try:
                run_parity_nn_layers_case(cap, s, r, case_id)
            except error:
                cap.close()
                s.close()
                r.close()
                raise error
            cap.close()
            s.close()
            r.close()
        check_cases_serial("parity_nn_layers", PARITY_NN_LAYERS_CASES, device_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
