# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# fast-check: compile only: its device words must be the host column's, bit for bit
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""FP8 OPERANDS IN THE MULTI-LAYER PERCEPTRON'S LAYER PRODUCTS (lane w951, 2026-12-26; sequence/operand_mlp_step.mojo
has THE SCALING RULE and THE CONTRACT; docs/plans/OPEN_WORK_0.9.2.md section E1c, phase 2). The step is
`MLPStepOperands[OPERAND_FORMAT_FP8]` (lane w970: one step body for every operand format; the other formats' checks
are checks/native_tests/operand_formats_check.mojo).

  the layer contract      forward_fp8(x) == forward_f32(decode(pack(W)), decode(pack(x))) bit for bit, layer by layer:
                          the step's `forward` on this column's host executor against a chain built here from the host
                          conversions (gemm/host/operand_host.mojo `operand_pack_native`, `operand_unpack_native`), the float32
                          profile's product of the decoded operands (gemm/host/linalg_native.mojo `gemm_native`) and
                          the family's own float32 followers. Four networks: an inner extent of 130 (past the
                          profile's leaf of 128 steps, core/gemm_contract_leaf.mojo:19) with a softmax output, a relu
                          net, a net with no hidden layer and a logistic output, and identity hidden layers
  the backward            every parameter's gradient of one batch against the same kind of chain: the weight gradient
                          (A8^T . G8 + alpha W) / rows with the activations read transposed (131 rows: an inner extent
                          past one leaf), the intercept gradient the column mean of the float32 gradient, the gradient
                          below (G8 . W8^T) act'(A) with the weights read transposed; activations and weights E4M3, the
                          gradient E5M2 (THE STRAIGHT-THROUGH FORM)
  the weights' codes      one step value packs the weights when they changed: a second forward of other rows, a forward of
                          more rows than its buffers held, and a forward after a backward and a change of the
                          parameters each give the words a fresh step value gives
  a fit by hand           one input 1, one target 1380, one weight 0.5 and one intercept 0.25, SGD at rate 1, alpha 1,
                          three epochs (the numbers are worked out in `test_fit_by_hand`): the FP8 form ends at the
                          weight 2560 and the intercept 2660 exactly and predicts 5220, because the gradient -1379.25 is
                          the E5M2 element -1280; the float32 form of the same request, through the same seam
                          (sequence/mlp_fit.mojo `MLPStepF32`), ends at 2758 and 2758.75 and predicts 5516.75
  a device is the host    on a GPU column: the forward, the gradients and two short fits (a three-class Adam fit with
                          shuffling and a short last batch; an early-stopped regressor whose held-out chunk is larger
                          than its batch, so the step's buffers are taken twice) on the device executor give the host
                          executor's words, bit for bit: every step's weights are a function of the words before it, so
                          equal final weights, moments' effects and loss curves are the same trajectory
  the refusals            a layer past phase 1's 2^30 elements; a model operation with no FP8 form

Small fixtures: a few hundred thousand scalar steps on the host, some tens of launches on a device. No file. This
file holds no kernel; a two-column file names its tests."""
from std.memory import bitcast
from std.testing import TestSuite
from autograd.tape import Tape, Tensor
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, require
from gemm.contract import OP_NN, OP_NT, OP_TN
from gemm.host.operand_host import operand_pack_native as fp8_pack_native, operand_unpack_native as fp8_unpack_native
from gemm.host.linalg_native import gemm_native
from gemm.mx_cells import MX_E4M3, MX_E5M2
from sequence.act_values import ACT_IDENTITY, ACT_SOFTMAX
from sequence.exec import Exec, HostExec
from sequence.exec_device import DeviceExec
from sequence.operand_model_run import operand_model_refusal, operand_model_served
from sequence.mlp import EPI_ACT_BWD, EPI_BIAS_ACT, EPI_L2GRAD
from sequence.mlp_fit import MLPNet, MLPStep, MLPStepF32
from sequence.neural_model_ops import MLP_FIT, MLP_PREDICT, RNN_FIT
from sequence.operand_mlp_step import MLPStepOperands

#: the word of 'fp8' in the formats' one table (core/operand_formats.mojo, lane w972: the product names no format;
#: checks/native_tests/operand_formats_check.mojo `test_the_formats_table` holds the word to its spelling and kinds)
comptime OPERAND_FORMAT_FP8 = 1
from sequence.ops import FP, Args, OP_COLSUM_DIV, OP_GEMM_EPI_TAIL, OP_SOFTMAX, dummy_ptr
from sequence.ops_impl import mlp_fit_impl_step, mlp_predict_impl_step


def _next(mut state: UInt32) -> UInt32:
    state = state * 1664525 + 1013904223
    return state ^ (state >> 13)


def _values(count: Int, mut state: UInt32, size: Float32) -> List[Float32]:
    """`count` float32 numbers in [-size, size), every seventh one 0."""
    var v = List[Float32](length=max(count, 1), fill=Float32(0.0))
    for i in range(count):  # small-loop(a fixture)
        var unit = Float32(Int(_next(state) >> 8)) / Float32(8388608.0) - Float32(1.0)
        if i % 7 != 3:
            v[i] = unit * size
    return v^


def _ptr(v: List[Float32]) -> FP:
    return FP(unsafe_from_address=Int(v.unsafe_ptr()))


def _is_nan(x: Float32) -> Bool:
    return (bitcast[DType.uint32](x) & 0x7FFFFFFF) > 0x7F800000


def _same(what: String, got: List[Float32], want: List[Float32]) raises:
    """The same words (two NaNs count as the same: a NaN's sign and payload are the processor's)."""
    require(len(got) == len(want), what + ": " + String(len(got)) + " words against " + String(len(want)))
    for i in range(len(got)):  # small-loop(a fixture's answer)
        require(bitcast[DType.uint32](got[i]) == bitcast[DType.uint32](want[i]) or (_is_nan(got[i]) and _is_nan(want[i])),
                what + ": word " + String(i) + " is " + String(got[i]) + ", expected " + String(want[i]))


def _net(which: Int) -> MLPNet:
    """The four networks (module note): sizes, hidden activation, output activation."""
    if which == 0:
        var wide: List[Int] = [130, 5, 3]
        return MLPNet(wide^, 2, ACT_SOFTMAX)
    if which == 1:
        var relu: List[Int] = [3, 4, 2]
        return MLPNet(relu^, 3, ACT_IDENTITY)
    if which == 2:
        var flat: List[Int] = [4, 1]
        return MLPNet(flat^, 3, 1)
    var deep: List[Int] = [3, 2, 2, 1]
    return MLPNet(deep^, ACT_IDENTITY, ACT_IDENTITY)


def _rows(which: Int) -> Int:
    return 131 if which == 0 else (2 if which == 1 else 5)


comptime _NETS = 4


# ---- the step on an executor

def _step_forward[E: Exec](mut ex: E, net: MLPNet, x: List[Float32], p: List[Float32], B: Int) raises -> List[Float32]:
    """The FP8 step's `forward` of B rows: the layers' outputs acts[1 .. L], one after the other."""
    var L = net.n_layers()
    var acts = List[FP]()
    var dx = ex.alloc(B * net.sizes[0])
    ex.upload(dx, _ptr(x), B * net.sizes[0])
    acts.append(dx)
    var total = 0
    for j in range(L):  # driver-loop: over layers
        acts.append(ex.alloc(B * net.sizes[j + 1]))
        total += B * net.sizes[j + 1]
    var dp = ex.alloc(net.n_params())
    ex.upload(dp, _ptr(p), net.n_params())
    var step = MLPStepOperands[OPERAND_FORMAT_FP8]()
    step.forward(ex, net, dp, acts, B)
    ex.sync()
    var got = List[Float32](length=total, fill=Float32(0.0))
    var at = 0
    for j in range(L):  # driver-loop: over layers
        ex.download(_ptr(got) + at, acts[j + 1], B * net.sizes[j + 1])
        at += B * net.sizes[j + 1]
    _ = len(x)  # read through their addresses above
    _ = len(p)
    return got^


def _step_gradients[E: Exec](
    mut ex: E, net: MLPNet, x: List[Float32], p: List[Float32], delta: List[Float32], B: Int, alpha: Float32,
) raises -> List[Float32]:
    """One training batch of the FP8 step (forward, then backward from `delta` at the output's pre-activation): every
    parameter's gradient, in the parameters' layout."""
    var L = net.n_layers()
    var count = net.n_params()
    var acts = List[FP]()
    var dx = ex.alloc(B * net.sizes[0])
    ex.upload(dx, _ptr(x), B * net.sizes[0])
    acts.append(dx)
    for j in range(L):  # driver-loop: over layers
        acts.append(ex.alloc(B * net.sizes[j + 1]))
    var dp = ex.alloc(count)
    ex.upload(dp, _ptr(p), count)
    var gr = ex.alloc(count)
    var dd = ex.alloc(B * net.sizes[L])
    ex.upload(dd, _ptr(delta), B * net.sizes[L])
    var step = MLPStepOperands[OPERAND_FORMAT_FP8]()
    var tape = Tape()
    var logits = step.train_forward(tape, ex, net, dp, gr, acts, B, alpha)
    step.train_backward(tape, ex, net, logits, dd, dp, gr, acts, B, alpha)
    ex.sync()
    var got = List[Float32](length=count, fill=Float32(0.0))
    ex.download(_ptr(got), gr, count)
    _ = len(x)  # read through their addresses above
    _ = len(p)
    _ = len(delta)
    return got^


# ---- the chain built here: decode(pack(.)), the float32 profile's product, the family's float32 followers

def _decode_packed(x_at: Int, count: Int, element: Int) raises -> List[Float32]:
    """decode(pack(x)) of the `count` float32 words at `x_at`: the host column's to_fp8 (the tensor's one scale, the
    rounding) and from_fp8 at that scale."""
    var codes = List[UInt8](length=max(count, 1), fill=UInt8(0))
    var scale = List[UInt32](length=1, fill=UInt32(0))
    _ = fp8_pack_native([Int(codes.unsafe_ptr()), Int(scale.unsafe_ptr()), x_at], [count, element, 1])
    var values = List[Float32](length=max(count, 1), fill=Float32(0.0))
    _ = fp8_unpack_native([Int(values.unsafe_ptr()), Int(codes.unsafe_ptr())], [count, element, Int(scale[0])])
    _ = len(codes)  # read through its address above
    return values^


def _chain_acts(net: MLPNet, x: List[Float32], p: List[Float32], B: Int) raises -> List[List[Float32]]:
    """[x, a_1, .., a_L]: a_{j+1} = act(matmul(decode(pack(a_j)), decode(pack(W_j))) + b_j), the product the float32
    profile's on the host, the intercept, the activation and the softmax the family's own launches on host words."""
    var host = HostExec()
    var L = net.n_layers()
    var acts = List[List[Float32]]()
    acts.append(x.copy())
    for j in range(L):  # driver-loop: over layers
        var fi = net.sizes[j]
        var fo = net.sizes[j + 1]
        var da = _decode_packed(Int(acts[j].unsafe_ptr()), B * fi, MX_E4M3)
        var dw = _decode_packed(Int(p.unsafe_ptr()) + 4 * net.w_off(j), fi * fo, MX_E4M3)
        var z = List[Float32](length=B * fo, fill=Float32(0.0))
        _ = gemm_native(Int(z.unsafe_ptr()), Int(da.unsafe_ptr()), Int(dw.unsafe_ptr()), [B, fo, fi, OP_NN])
        var act = net.out_act if j == L - 1 else net.act
        var a = Args()
        a.p2 = _ptr(z)
        a.p3 = _ptr(p) + net.b_off(j)
        a.i1 = fo
        a.i8 = fo
        a.i9 = EPI_BIAS_ACT
        a.i10 = 0 if act == ACT_SOFTMAX else act
        host.launch[OP_GEMM_EPI_TAIL](a, B * fo)
        if act == ACT_SOFTMAX:
            var s = Args()
            s.p0 = _ptr(z)
            s.p1 = _ptr(z)
            s.i0 = act
            s.i1 = fo
            host.launch[OP_SOFTMAX](s, B)
        _ = len(da)  # read through their addresses above
        _ = len(dw)
        acts.append(z^)
    _ = len(p)
    return acts^


def _chain_gradients(
    net: MLPNet, x: List[Float32], p: List[Float32], delta: List[Float32], B: Int, alpha: Float32,
) raises -> List[Float32]:
    """Every parameter's gradient by the chain (module note, the backward), the output layer first."""
    var host = HostExec()
    var L = net.n_layers()
    var acts = _chain_acts(net, x, p, B)
    var gr = List[Float32](length=net.n_params(), fill=Float32(0.0))
    var g = delta.copy()
    var j = L - 1
    while j >= 0:  # driver-loop: over layers, the output layer first
        var fi = net.sizes[j]
        var fo = net.sizes[j + 1]
        var dg = _decode_packed(Int(g.unsafe_ptr()), B * fo, MX_E5M2)
        var da = _decode_packed(Int(acts[j].unsafe_ptr()), B * fi, MX_E4M3)
        var dw = _decode_packed(Int(p.unsafe_ptr()) + 4 * net.w_off(j), fi * fo, MX_E4M3)
        # dW = (A^T . G + alpha W) / B: OP_TN reads the left operand, stored (B, fi), transposed
        _ = gemm_native(Int(gr.unsafe_ptr()) + 4 * net.w_off(j), Int(da.unsafe_ptr()), Int(dg.unsafe_ptr()),
                        [fi, fo, B, OP_TN])
        var w = Args()
        w.p2 = _ptr(gr) + net.w_off(j)
        w.p3 = _ptr(p) + net.w_off(j)
        w.i1 = fo
        w.i8 = fo
        w.i9 = EPI_L2GRAD
        w.f0 = alpha
        w.f1 = Float32(B)
        host.launch[OP_GEMM_EPI_TAIL](w, fi * fo)
        # db = the column sums of the float32 gradient / B
        var c = Args()
        c.p0 = _ptr(g)
        c.p1 = _ptr(gr) + net.b_off(j)
        c.i0 = B
        c.i2 = fo
        c.f0 = Float32(B)
        host.launch[OP_COLSUM_DIV](c, fo)
        if j > 0:
            # the gradient below = (G . W^T) act'(a_j): OP_NT reads the right operand, stored (fi, fo), transposed
            var below = List[Float32](length=B * fi, fill=Float32(0.0))
            _ = gemm_native(Int(below.unsafe_ptr()), Int(dg.unsafe_ptr()), Int(dw.unsafe_ptr()), [B, fi, fo, OP_NT])
            if net.act != ACT_IDENTITY:
                var e = Args()
                e.p2 = _ptr(below)
                e.p3 = _ptr(acts[j])
                e.i1 = fi
                e.i8 = fi
                e.i9 = EPI_ACT_BWD
                e.i10 = net.act
                host.launch[OP_GEMM_EPI_TAIL](e, B * fi)
            g = below^
        _ = len(dg)  # read through their addresses above
        _ = len(da)
        _ = len(dw)
        j -= 1
    _ = len(p)
    _ = len(acts)
    return gr^


def _flat(acts: List[List[Float32]]) -> List[Float32]:
    """a_1 .. a_L one after the other (`_step_forward`'s order)."""
    var v = List[Float32]()
    for j in range(1, len(acts)):  # driver-loop: over layers
        for i in range(len(acts[j])):  # small-loop(a fixture's layer)
            v.append(acts[j][i])
    return v^


comptime _PART_X = 0
comptime _PART_PARAMS = 1
comptime _PART_DELTA = 2


def _fixture(which: Int, part: Int) -> List[Float32]:
    """Network `which`'s rows x (in [-1, 1)), parameters (in [-0.5, 0.5)) or gradient at the output's pre-activation
    (in [-0.25, 0.25)): one stream a network, drawn in that order."""
    var net = _net(which)
    var B = _rows(which)
    var state = UInt32(951 + which)
    var x = _values(B * net.sizes[0], state, Float32(1.0))
    if part == _PART_X:
        return x^
    var p = _values(net.n_params(), state, Float32(0.5))
    if part == _PART_PARAMS:
        return p^
    return _values(B * net.sizes[net.n_layers()], state, Float32(0.25))


def test_layer_contract() raises:
    """THE CONTRACT (1) and the backward, on this binary's host executor."""
    for which in range(_NETS):  # driver-loop: over the networks
        var net = _net(which)
        var B = _rows(which)
        var alpha = Float32(0.125)
        var x = _fixture(which, _PART_X)
        var p = _fixture(which, _PART_PARAMS)
        var delta = _fixture(which, _PART_DELTA)
        var host = HostExec()
        var label = "network " + String(which)
        _same(label + ", forward_fp8 against forward_f32 of the decoded operands",
              _step_forward(host, net, x, p, B), _flat(_chain_acts(net, x, p, B)))
        _same(label + ", the gradients against the chain",
              _step_gradients(host, net, x, p, delta, B, alpha), _chain_gradients(net, x, p, delta, B, alpha))


def _weights_codes[E: Exec](mut ex: E, column: String) raises:
    """One step value over network 3 (three layers, one output): the prediction of each forward against a fresh step
    value's on the same rows and parameters."""
    var net = _net(3)
    var L = net.n_layers()
    var B = _rows(3)
    var D = net.sizes[0]
    var count = net.n_params()
    var x = _fixture(3, _PART_X)
    var p = _fixture(3, _PART_PARAMS)
    var delta = _fixture(3, _PART_DELTA)
    # the parameters after "a step": the first ones in reverse
    var moved = List[Float32]()
    for i in range(count):  # small-loop(a fixture's parameters)
        moved.append(p[count - 1 - i])
    var acts = List[FP]()
    for j in range(L + 1):  # driver-loop: over layers
        acts.append(ex.alloc(B * net.sizes[j]))
    var dp = ex.alloc(count)
    var gr = ex.alloc(count)
    var dd = ex.alloc(B)
    ex.upload(dp, _ptr(p), count)
    ex.upload(dd, _ptr(delta), B)
    var step = MLPStepOperands[OPERAND_FORMAT_FP8]()
    var tape = Tape()
    # (rows of the forward, the first row it reads, whether the parameters moved before it)
    var rows: List[Int] = [2, 2, B, B]
    var first: List[Int] = [0, 2, 0, 0]
    for k in range(4):  # small-loop(the four forwards)
        if k == 3:
            step.train_backward(tape, ex, net, Tensor(0, 0, -1), dd, dp, gr, acts, B, Float32(0.0))
            ex.sync()
            ex.upload(dp, _ptr(moved), count)
        var part = List[Float32]()
        for i in range(rows[k] * D):  # small-loop(a fixture's rows)
            part.append(x[first[k] * D + i])
        ex.upload(acts[0], _ptr(part), rows[k] * D)
        step.forward(ex, net, dp, acts, rows[k])
        ex.sync()
        var got = List[Float32](length=rows[k], fill=Float32(0.0))
        ex.download(_ptr(got), acts[L], rows[k])
        var now = p.copy()
        if k == 3:
            now = moved.copy()
        var every = _step_forward(ex, net, part, now, rows[k])
        var want = List[Float32]()
        for i in range(len(every) - rows[k], len(every)):  # small-loop(the output layer's words, the last ones)
            want.append(every[i])
        _same(column + ", forward " + String(k) + " of one step value against a fresh one's", got, want)
        _ = len(part)  # read through its address above
    _ = len(p)  # read through their addresses above
    _ = len(delta)
    _ = len(moved)


def test_weights_codes() raises:
    var host = HostExec()
    _weights_codes(host, "the host")
    comptime if not CPU_COLUMN_BUILD:
        var device = DeviceExec()
        _weights_codes(device, "the device")


# ---- a fit by hand

@fieldwise_init
struct _Fitted(Movable):
    var params: List[Float32]
    var curve: List[Float32]
    var n_iter: Int


def _fit_one_row[E: Exec, S: MLPStep](mut ex: E, mut step: S) raises -> _Fitted:
    """The request of `test_fit_by_hand`: a net of one weight and one intercept (no hidden layer, identity output,
    squared loss), SGD, constant rate 1, momentum 0, alpha 1, one row a batch, three epochs, no shuffling."""
    var x: List[Float32] = [1.0]
    var y: List[Float32] = [1380.0]
    var params: List[Float32] = [0.5, 0.25]
    var curve = List[Float32](length=3, fill=Float32(0.0))
    var ip: List[Int] = [1, 1, 1, 0, 0, 0, 1, 0, 0, 1, 3, 0, 0, 64, 0]
    var fp: List[Float64] = [1.0, 0.9, 0.999, 1e-8, 0.0, 0.5, 1.0, 0.0]
    var addrs: List[Int] = [Int(x.unsafe_ptr()), Int(y.unsafe_ptr()), Int(params.unsafe_ptr()),
                            Int(curve.unsafe_ptr())]
    var n_iter = mlp_fit_impl_step(ex, step, addrs, ip, fp)
    _ = len(x)  # read and written through their addresses above
    _ = len(y)
    _ = len(params)
    _ = len(curve)
    return _Fitted(params^, curve^, n_iter)


def _predict_one_row[E: Exec, S: MLPStep](mut ex: E, mut step: S, params: List[Float32]) raises -> Float32:
    var x: List[Float32] = [1.0]
    var y: List[Float32] = [0.0]
    var ip: List[Int] = [1, 1, 1, 0, 0, 256, 0]
    var addrs: List[Int] = [Int(x.unsafe_ptr()), Int(params.unsafe_ptr()), Int(y.unsafe_ptr())]
    _ = mlp_predict_impl_step(ex, step, addrs, ip)
    _ = len(x)
    _ = len(params)
    return y[0]


def _fit_by_hand[E: Exec](mut ex: E) raises:
    """BY HAND, with none of the library's code. x = 1 packs to the E4M3 element 1 exactly, at every step.
    FP8, w = 0.5, b = 0.25, target 1380:
      step 1  prediction 0.5 + 0.25 = 0.75; gradient g = 0.75 - 1380 = -1379.25 = -1.3469 * 2^10, which E5M2 (the
              mantissas 1, 1.25, 1.5, 1.75 of the tensor's one element) rounds to -1.25 * 2^10 = -1280.
              dW = (1 * -1280 + alpha w) / 1 = -1279.5: w = 0.5 + 1279.5 = 1280. db = g (float32): b = 0.25 + 1379.25
              = 1379.5
      step 2  E4M3 holds 1280 = 1.25 * 2^10 exactly: prediction 1280 + 1379.5 = 2659.5; g = 1279.5 -> 1280.
              dW = 1280 + 1280 = 2560: w = -1280. b = 1379.5 - 1279.5 = 100
      step 3  prediction -1280 + 100 = -1180; g = -2560 = -1.25 * 2^11, exact. dW = -2560 - 1280 = -3840: w = 2560.
              b = 100 + 2560 = 2660
      predict(1) = 2560 + 2660 = 5220. Every number above is a float32 exactly.
    float32, the same request:
      step 1  g = -1379.25; dW = -1379.25 + 0.5 = -1378.75: w = 1379.25, b = 1379.5
      step 2  prediction 2758.75; g = 1378.75; dW = 1378.75 + 1379.25 = 2758: w = -1378.75, b = 0.75
      step 3  prediction -1378; g = -2758; dW = -2758 - 1378.75 = -4136.75: w = 2758, b = 2758.75
      predict(1) = 5516.75."""
    var fp8 = MLPStepOperands[OPERAND_FORMAT_FP8]()
    var fitted = _fit_one_row(ex, fp8)
    require(fitted.n_iter == 3, "the FP8 fit ran " + String(fitted.n_iter) + " epochs, asked 3")
    require(fitted.params[0] == Float32(2560.0) and fitted.params[1] == Float32(2660.0),
            "the FP8 fit ends at the weight " + String(fitted.params[0]) + " and the intercept "
            + String(fitted.params[1]) + ", by hand 2560 and 2660")
    var again = MLPStepOperands[OPERAND_FORMAT_FP8]()
    var predicted = _predict_one_row(ex, again, fitted.params)
    require(predicted == Float32(5220.0), "the FP8 predict is " + String(predicted) + ", by hand 5220")
    var f32 = MLPStepF32()
    var plain = _fit_one_row(ex, f32)
    require(plain.params[0] == Float32(2758.0) and plain.params[1] == Float32(2758.75),
            "the float32 fit ends at the weight " + String(plain.params[0]) + " and the intercept "
            + String(plain.params[1]) + ", by hand 2758 and 2758.75")
    var f32_again = MLPStepF32()
    var plain_predicted = _predict_one_row(ex, f32_again, plain.params)
    require(plain_predicted == Float32(5516.75),
            "the float32 predict is " + String(plain_predicted) + ", by hand 5516.75")


def test_fit_by_hand() raises:
    var host = HostExec()
    _fit_by_hand(host)
    comptime if not CPU_COLUMN_BUILD:
        var device = DeviceExec()
        _fit_by_hand(device)


# ---- a device is the host

def _fit_classes[E: Exec](mut ex: E) raises -> _Fitted:
    """A three-class fit: 23 rows of 5 features, hidden layers 6 and 4 (tanh), softmax, Adam at 0.01, alpha 1e-4,
    batches of 8 (the last of 7), 4 epochs, shuffling by seed 3."""
    var state = UInt32(9510)
    var x = _values(23 * 5, state, Float32(1.0))
    var y = List[Int32](length=23, fill=Int32(0))
    for i in range(23):  # small-loop(a fixture's labels)
        y[i] = Int32((i * 7) % 3)
    var params = _values(5 * 6 + 6 + 6 * 4 + 4 + 4 * 3 + 3, state, Float32(0.5))
    var curve = List[Float32](length=4, fill=Float32(0.0))
    var ip: List[Int] = [23, 5, 3, 2, 4, 2, 0, 0, 1, 8, 4, 1, 3, 10, 2, 6, 4, 1]
    var fp: List[Float64] = [1e-2, 0.9, 0.999, 1e-8, 0.9, 0.5, 1e-4, 0.0]
    var addrs: List[Int] = [Int(x.unsafe_ptr()), Int(y.unsafe_ptr()), Int(params.unsafe_ptr()),
                            Int(curve.unsafe_ptr())]
    var step = MLPStepOperands[OPERAND_FORMAT_FP8]()
    var n_iter = mlp_fit_impl_step(ex, step, addrs, ip, fp)
    _ = len(x)  # read and written through their addresses above
    _ = len(y)
    _ = len(params)
    _ = len(curve)
    return _Fitted(params^, curve^, n_iter)


def _fit_early[E: Exec](mut ex: E) raises -> _Fitted:
    """An early-stopped regressor: 20 rows of 3 features, one hidden layer of 4 (relu), SGD at 0.01 with momentum,
    batches of 4 of the 8 training rows, 12 held-out rows (one chunk, larger than a batch: the step takes its buffers
    a second time), 3 epochs."""
    var state = UInt32(9511)
    var x = _values(20 * 3, state, Float32(1.0))
    var y = _values(20, state, Float32(2.0))
    var params = _values(3 * 4 + 4 + 4 * 1 + 1, state, Float32(0.5))
    var curve = List[Float32](length=3, fill=Float32(0.0))
    var scores = List[Float64](length=3, fill=Float64(0.0))
    var order = List[Float32](length=20, fill=Float32(0.0))
    for i in range(20):  # small-loop(a fixture's rows)
        order[i] = Float32(i)
    var ip: List[Int] = [20, 3, 1, 3, 0, 0, 1, 0, 1, 4, 3, 0, 0, 10, 1, 4, 0, 12]
    var fp: List[Float64] = [1e-2, 0.9, 0.999, 1e-8, 0.9, 0.5, 1e-4, 0.0]
    var addrs: List[Int] = [Int(x.unsafe_ptr()), Int(y.unsafe_ptr()), Int(params.unsafe_ptr()),
                            Int(curve.unsafe_ptr()), 0, 0, 0, 0, 0, 0, Int(order.unsafe_ptr()),
                            Int(scores.unsafe_ptr())]
    var step = MLPStepOperands[OPERAND_FORMAT_FP8]()
    var n_iter = mlp_fit_impl_step(ex, step, addrs, ip, fp)
    for i in range(3):  # small-loop(the epochs' scores, kept with the curve for the comparison)
        curve.append(Float32(scores[i]))
    _ = len(x)  # read and written through their addresses above
    _ = len(y)
    _ = len(params)
    _ = len(order)
    _ = len(scores)
    return _Fitted(params^, curve^, n_iter)


def _finite(what: String, v: List[Float32]) raises:
    for i in range(len(v)):  # small-loop(a fixture's answer)
        require(not _is_nan(v[i]) and abs(v[i]) < Float32(1.0e30), what + ": word " + String(i) + " is " + String(v[i]))


def test_fits_run() raises:
    """The two short fits on this binary's host executor: the epochs asked, finite weights that moved."""
    var host = HostExec()
    var classes = _fit_classes(host)
    require(classes.n_iter == 4, "the three-class fit ran " + String(classes.n_iter) + " epochs, asked 4")
    _finite("the three-class fit's weights", classes.params)
    _finite("the three-class fit's loss curve", classes.curve)
    var start_state = UInt32(9510)
    _ = _values(23 * 5, start_state, Float32(1.0))
    var start = _values(5 * 6 + 6 + 6 * 4 + 4 + 4 * 3 + 3, start_state, Float32(0.5))
    var moved = 0
    for i in range(len(start)):  # small-loop(the parameters)
        if start[i] != classes.params[i]:
            moved += 1
    require(moved > len(start) // 2, "the three-class fit moved " + String(moved) + " of " + String(len(start))
            + " parameters")
    var host2 = HostExec()
    var early = _fit_early(host2)
    require(early.n_iter >= 1 and early.n_iter <= 3, "the early-stopped fit ran " + String(early.n_iter) + " epochs")
    _finite("the early-stopped fit's weights", early.params)


def test_device_is_the_host() raises:
    """On a GPU column: the device executor's words are the host executor's (module note)."""
    comptime if not CPU_COLUMN_BUILD:
        for which in range(_NETS):  # driver-loop: over the networks, on the one device
            var net = _net(which)
            var B = _rows(which)
            var alpha = Float32(0.125)
            var x = _fixture(which, _PART_X)
            var p = _fixture(which, _PART_PARAMS)
            var delta = _fixture(which, _PART_DELTA)
            var host = HostExec()
            var device = DeviceExec()
            var label = "network " + String(which)
            _same(label + ", the forward on the device against the host",
                  _step_forward(device, net, x, p, B), _step_forward(host, net, x, p, B))
            _same(label + ", the gradients on the device against the host",
                  _step_gradients(device, net, x, p, delta, B, alpha),
                  _step_gradients(host, net, x, p, delta, B, alpha))
        var host_a = HostExec()
        var device_a = DeviceExec()
        var want = _fit_classes(host_a)
        var got = _fit_classes(device_a)
        require(got.n_iter == want.n_iter, "the three-class fit ran " + String(got.n_iter) + " epochs on the device, "
                + String(want.n_iter) + " on the host")
        _same("the three-class fit's weights on the device against the host", got.params, want.params)
        _same("the three-class fit's loss curve on the device against the host", got.curve, want.curve)
        var host_b = HostExec()
        var device_b = DeviceExec()
        var want_early = _fit_early(host_b)
        var got_early = _fit_early(device_b)
        require(got_early.n_iter == want_early.n_iter, "the early-stopped fit ran " + String(got_early.n_iter)
                + " epochs on the device, " + String(want_early.n_iter) + " on the host")
        _same("the early-stopped fit's weights on the device against the host", got_early.params, want_early.params)
        _same("the early-stopped fit's losses and scores on the device against the host", got_early.curve,
              want_early.curve)


# ---- the refusals

def test_refusals() raises:
    # a layer of 65536 x 32768 weights is 2^31 elements: refused before any buffer is taken or read
    var sizes: List[Int] = [65536, 32768]
    var net = MLPNet(sizes^, 3, ACT_IDENTITY)
    var acts: List[FP] = [dummy_ptr(), dummy_ptr()]
    var host = HostExec()
    var step = MLPStepOperands[OPERAND_FORMAT_FP8]()
    var refused = False
    try:
        step.forward(host, net, dummy_ptr(), acts, 1)
    except problem:
        var text = String(problem)
        refused = "2^30" in text and "operand_format='float32'" in text
    require(refused, "a layer of 2^31 weights is refused in words that name the bound and the float32 form")
    require(operand_model_served(MLP_FIT) and operand_model_served(MLP_PREDICT), "the FP8 table serves MLP_FIT and MLP_PREDICT")
    require(not operand_model_served(RNN_FIT), "the FP8 table serves no recurrent fit")
    var words = String(operand_model_refusal(RNN_FIT, OPERAND_FORMAT_FP8))
    require("has no 'fp8' operand form" in words and "not run in float32" in words,
            "a model operation with no FP8 form is refused in words: " + words)


def main() raises:
    # A two-column file names its tests (discovery elaborates the device helpers in the host build).
    var suite = TestSuite()
    suite.test[test_layer_contract]()
    suite.test[test_weights_codes]()
    suite.test[test_fit_by_hand]()
    suite.test[test_fits_run]()
    suite.test[test_refusals]()
    comptime if not CPU_COLUMN_BUILD:
        suite.test[test_device_is_the_host]()
    suite^.run()
