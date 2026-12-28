# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# fast-check: compile only: its device words must be the host column's, bit for bit
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""operand_format='float64' OF THE MULTI-LAYER PERCEPTRON (lane w972, 2026-12-27): the binary64 form
sequence/mlp_f64_step.mojo `MLPStepF64` in the family's one loop (sequence/mlp_fit.mojo), its element bodies
(sequence/mlp_d64_ops.mojo) and its products (gemm/f64_cells.mojo, linalg.matmul_fp64's cell).

  products by hand         a predict whose answer the chain's order decides (a float32 x near 1e16, then 1 and 1: the
                           ascending chain keeps x, the other order adds 2) and one whose answer the fused step
                           decides (x w - x w is -2^-75, the first product's rounding; 0 when each product is rounded)
  the layer contract       the step's forward and one batch's gradients against a chain written here: the public
                           binary64 product (gemm/host/f64_host.mojo `f64_gemm_native`: linalg.matmul_fp64), then the
                           intercept, the activation, the L2 term, the column mean and the derivative in the host's
                           IEEE doubles, statement by statement, for tanh / softmax, logistic and relu networks
  fits by hand             one weight, one intercept, one row, SGD: target 1380 ends at 1379.25 and 1379.5 with the loss
                           951165.40625; target 2^30 ends at 2^30 - 0.75 and 2^30 - 0.5 (no float32 holds either: a float32
                           fit of this request ends at 2^30 and 2^30) with the loss 2^59 - 3 2^28
  Adam by hand             beta_1 = 0.5, beta_2 = 0.75, epsilon = 0, a gradient of 4: one step moves each parameter by
                           the rate exactly
  the losses by hand       a logistic output at logit 0 (p = 0.5, loss ln 2, the intercept moves by 0.5) and a softmax
                           of three zero logits (p = 1/3 each, loss ln 3, the intercepts move by 1/3, 1/3 and -(1 - 1/3))
  a fit continues          one epoch, then one more from its checkpoint (the rate, Adam's powers, the moments), is the
                           two-epoch fit, bit for bit
  the fits run             a three-class fit and an early-stopped fit end with finite float64 words
  a device is the host     on a GPU column: the forward, the gradients and three short fits give the host executor's
                           words, bit for bit
  the refusals             a layer past 2^30 elements, and a model operation with no float64 form, in words

Small fixtures: some ten thousand binary64 steps on the host, some hundreds of launches on a device (software doubles
on the Apple column). No file. This file holds no kernel; a two-column file names its tests."""
from std.memory import bitcast
from std.testing import TestSuite
from autograd.tape import Tape, Tensor
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, require
from checks.numerics import identical_exp64, identical_mul64
from core.tails64 import tanh64
from gemm.contract import OP_NN, OP_NT, OP_TN
from gemm.host.f64_host import f64_gemm_native
from sequence.act_values import ACT_IDENTITY, ACT_LOGISTIC, ACT_RELU, ACT_SOFTMAX, ACT_TANH
from sequence.exec import Exec, HostExec
from sequence.exec_device import DeviceExec
from sequence.mlp_f64_step import MLPStepF64
from sequence.mlp_fit import MLPNet
from sequence.neural_model_ops import MLP_FIT, MLP_PREDICT, RNN_FIT
from sequence.operand_model_run import operand_model_refusal, operand_model_served
from sequence.ops import FP, dummy_ptr
from sequence.ops_impl import mlp_fit_impl_step, mlp_predict_impl_step

#: the word of 'float64' in the formats' one table (core/operand_formats.mojo;
#: checks/native_tests/operand_formats_check.mojo `test_the_formats_table` holds the word to its spelling)
comptime OPERAND_FORMAT_F64 = 7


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


def _doubles(count: Int, mut state: UInt32, size: Float64) -> List[Float64]:
    """`count` float64 numbers in [-size, size) that are no float32 (53 significant bits from two draws)."""
    var v = List[Float64](length=max(count, 1), fill=0.0)
    for i in range(count):  # small-loop(a fixture)
        var high = Float64(Int(_next(state) >> 6)) / 67108864.0
        var low = Float64(Int(_next(state) >> 5)) / 9007199254740992.0
        v[i] = (high + low - 0.5) * 2.0 * size
    return v^


def _widened(x: List[Float32]) -> List[Float64]:
    var v = List[Float64](length=max(len(x), 1), fill=0.0)
    for i in range(len(x)):  # small-loop(a fixture)
        v[i] = Float64(x[i])
    return v^


def _fp(v: List[Float64]) -> FP:
    """A list of float64 words as the executor's word pointer (two float32 words an element)."""
    return FP(unsafe_from_address=Int(v.unsafe_ptr()))


def _f32p(v: List[Float32]) -> FP:
    return FP(unsafe_from_address=Int(v.unsafe_ptr()))


def _is_nan(x: Float64) -> Bool:
    return x != x


def _same(what: String, got: List[Float64], want: List[Float64]) raises:
    """The same words (a NaN is one canonical word in this form, so two NaNs are compared as words too)."""
    require(len(got) == len(want), what + ": " + String(len(got)) + " words against " + String(len(want)))
    for i in range(len(got)):  # small-loop(a fixture's answer)
        require(bitcast[DType.uint64](got[i]) == bitcast[DType.uint64](want[i]),
                what + ": word " + String(i) + " is " + String(got[i]) + ", expected " + String(want[i]))


def _finite(what: String, v: List[Float64]) raises:
    for i in range(len(v)):  # small-loop(a fixture's answer)
        require(not _is_nan(v[i]) and abs(v[i]) < 1.0e30, what + ": word " + String(i) + " is " + String(v[i]))


# ---- products by hand

def _predict_row[E: Exec](mut ex: E, x: List[Float32], params: List[Float64], d: Int) raises -> Float64:
    """predict of ONE row of `d` float32 inputs by a net of one output and no hidden layer (identity): the chain over
    the inputs of x[p] * w[p], then the intercept."""
    var answer = List[Float64](length=1, fill=0.0)
    var ip: List[Int] = [1, d, 1, 0, 0, 4096, 0]
    var addrs: List[Int] = [Int(x.unsafe_ptr()), Int(params.unsafe_ptr()), Int(answer.unsafe_ptr())]
    var step = MLPStepF64()
    _ = mlp_predict_impl_step(ex, step, addrs, ip)
    _ = len(x)  # read through their addresses above
    _ = len(params)
    return answer[0]


def _products_by_hand[E: Exec](mut ex: E, column: String) raises:
    """BY HAND. (1) THE CHAIN'S ORDER. x = [1e16 as a float32, 1, 1], every weight 1, intercept 0. The float32 nearest
    1e16 is X = 10000000272564224 = 9313226 * 2^30 (float32's last place there is 2^30), between 2^53 and 2^54, where a
    double's last place is 2. The chain from +0.0 in the order of the inputs: 0 + X = X; X + 1 lies exactly between X
    and X + 2 and ties to the even word, X (its last kept bit is 0: X is a multiple of 4); X + 1 again is X. The other
    order adds 1 + 1 = 2 first and ends at X + 2. (2) A PRODUCT IS ADDED EXACTLY, ONE ROUNDING A STEP. x = [a, -a] with
    a = 1 + 2^-23 (a float32), both weights w = 1 + 2^-52. a w = 1 + 2^-23 + 2^-52 + 2^-75 exactly. The chain: 0 + a w
    rounds to r = 1 + 2^-23 + 2^-52; the second step is r - a w exactly, -2^-75, a double: the word with the sign bit and
    the exponent 1023 - 75 = 948 = 0x3B4, 0xBB40000000000000. With each product rounded first it would be r - r = 0."""
    var big: List[Float32] = [1.0e16, 1.0, 1.0]
    var ones: List[Float64] = [1.0, 1.0, 1.0, 0.0]
    var kept = _predict_row(ex, big, ones, 3)
    require(kept == 10000000272564224.0,
            column + ": 1e16f + 1 + 1 in the chain's order is 10000000272564224, got " + String(kept))
    var a = Float32(1.0) + Float32(1.1920928955078125e-07)
    var pair: List[Float32] = [a, -a]
    var w = 1.0 + 2.220446049250313e-16
    var weights: List[Float64] = [w, w, 0.0]
    var left_over = _predict_row(ex, pair, weights, 2)
    require(bitcast[DType.uint64](left_over) == UInt64(0xBB40000000000000),
            column + ": r - a w, r the double nearest a w, is -2^-75, got " + String(left_over))


def test_products_by_hand() raises:
    var host = HostExec()
    _products_by_hand(host, "the host")
    comptime if not CPU_COLUMN_BUILD:
        var device = DeviceExec()
        _products_by_hand(device, "the device")


# ---- the layer contract

def _net(which: Int) -> MLPNet:
    """Three networks: tanh with a softmax output, logistic with an identity output, relu with a logistic output."""
    if which == 0:
        var a: List[Int] = [7, 5, 3]
        return MLPNet(a^, ACT_TANH, ACT_SOFTMAX)
    if which == 1:
        var b: List[Int] = [3, 4, 2]
        return MLPNet(b^, ACT_LOGISTIC, ACT_IDENTITY)
    var c: List[Int] = [4, 6, 3, 1]
    return MLPNet(c^, ACT_RELU, ACT_LOGISTIC)


def _rows(which: Int) -> Int:
    return 9 if which == 0 else (2 if which == 1 else 5)


def _product(a: List[Float64], b: List[Float64], m: Int, n: Int, k: Int, op: Int) raises -> List[Float64]:
    """The public binary64 product of host words (linalg.matmul_fp64's host entry)."""
    var c = List[Float64](length=m * n, fill=0.0)
    _ = f64_gemm_native([Int(c.unsafe_ptr()), Int(a.unsafe_ptr()), Int(b.unsafe_ptr())], [m, n, k, op])
    _ = len(a)  # read through their addresses above
    _ = len(b)
    return c^


def _slice(v: List[Float64], first: Int, count: Int) -> List[Float64]:
    var part = List[Float64](length=max(count, 1), fill=0.0)
    for i in range(count):  # small-loop(a fixture's block)
        part[i] = v[first + i]
    return part^


def _act_here(z: Float64, act: Int) -> Float64:
    """The activation in the host's IEEE doubles, written here: the logistic 1 / (1 + exp(-z)), tanh, the rectifier."""
    if act == ACT_LOGISTIC:
        return 1.0 / (1.0 + identical_exp64(-z))
    if act == ACT_TANH:
        return tanh64(z)
    if act == ACT_RELU:
        return z if z > 0.0 else 0.0
    return z


def _chain_acts(net: MLPNet, x: List[Float64], p: List[Float64], B: Int) raises -> List[List[Float64]]:
    """acts[0 .. L] by the contract: the public product, then z + b and the activation, each a separate IEEE operation."""
    var acts = List[List[Float64]]()
    acts.append(x.copy())
    var L = net.n_layers()
    for j in range(L):  # driver-loop: over layers
        var fi = net.sizes[j]
        var fo = net.sizes[j + 1]
        var act = net.out_act if j == L - 1 else net.act
        var z = _product(acts[j], _slice(p, net.w_off(j), fi * fo), B, fo, fi, OP_NN)
        for r in range(B):  # small-loop(a fixture's rows)
            for c in range(fo):
                z[r * fo + c] = z[r * fo + c] + p[net.b_off(j) + c]
            if act == ACT_SOFTMAX:
                var top = z[r * fo]
                for c in range(1, fo):
                    if top < z[r * fo + c]:
                        top = z[r * fo + c]
                var total = 0.0
                for c in range(fo):
                    z[r * fo + c] = identical_exp64(z[r * fo + c] - top)
                    total = total + z[r * fo + c]
                for c in range(fo):
                    z[r * fo + c] = z[r * fo + c] / total
            else:
                for c in range(fo):
                    z[r * fo + c] = _act_here(z[r * fo + c], act)
        acts.append(z^)
    return acts^


def _chain_gradients(
    net: MLPNet, x: List[Float64], p: List[Float64], delta: List[Float64], B: Int, alpha: Float64,
) raises -> List[Float64]:
    """Every parameter's gradient by the contract: dW = (A^T . G + alpha W) / B, db = the column mean of G, and the
    gradient below (G . W^T) act'(A): the public product with its operand read transposed, then separate IEEE
    operations (the product alpha W rounded before it is added)."""
    var acts = _chain_acts(net, x, p, B)
    var grads = List[Float64](length=net.n_params(), fill=0.0)
    var L = net.n_layers()
    var g = delta.copy()
    var j = L - 1
    while j >= 0:  # driver-loop: over layers, the output layer first
        var fi = net.sizes[j]
        var fo = net.sizes[j + 1]
        var w = _slice(p, net.w_off(j), fi * fo)
        var dw = _product(acts[j], g, fi, fo, B, OP_TN)
        for i in range(fi * fo):  # small-loop(a fixture's weights)
            grads[net.w_off(j) + i] = (dw[i] + identical_mul64(alpha, w[i])) / Float64(B)
        for c in range(fo):  # small-loop(a fixture's outputs)
            var sum = 0.0
            for r in range(B):
                sum = sum + g[r * fo + c]
            grads[net.b_off(j) + c] = sum / Float64(B)
        if j > 0:
            var below = _product(g, w, B, fi, fo, OP_NT)
            for i in range(B * fi):  # small-loop(a fixture's cells)
                var a = acts[j][i]
                if net.act == ACT_LOGISTIC:
                    below[i] = identical_mul64(identical_mul64(below[i], a), 1.0 - a)
                elif net.act == ACT_TANH:
                    below[i] = identical_mul64(below[i], 1.0 - identical_mul64(a, a))
                elif net.act == ACT_RELU:
                    if a == 0.0:
                        below[i] = 0.0
            g = below^
        j -= 1
    return grads^


def _step_forward[E: Exec](mut ex: E, net: MLPNet, x: List[Float64], p: List[Float64], B: Int) raises -> List[Float64]:
    """The step's forward of B rows: the layers' outputs acts[1 .. L], one after the other."""
    var L = net.n_layers()
    var acts = List[FP]()
    var dx = ex.alloc(2 * B * net.sizes[0])
    ex.upload(dx, _fp(x), 2 * B * net.sizes[0])
    acts.append(dx)
    var total = 0
    for j in range(L):  # driver-loop: over layers
        acts.append(ex.alloc(2 * B * net.sizes[j + 1]))
        total += B * net.sizes[j + 1]
    var dp = ex.alloc(2 * net.n_params())
    ex.upload(dp, _fp(p), 2 * net.n_params())
    var step = MLPStepF64()
    step.forward(ex, net, dp, acts, B)
    ex.sync()
    var got = List[Float64](length=total, fill=0.0)
    var at = 0
    for j in range(L):  # driver-loop: over layers
        ex.download(_fp(got) + 2 * at, acts[j + 1], 2 * B * net.sizes[j + 1])
        at += B * net.sizes[j + 1]
    _ = len(x)  # read through their addresses above
    _ = len(p)
    return got^


def _step_gradients[E: Exec](
    mut ex: E, net: MLPNet, x: List[Float64], p: List[Float64], delta: List[Float64], B: Int, alpha: Float64,
) raises -> List[Float64]:
    """One training batch of the step (forward, then backward from `delta`): every parameter's gradient."""
    var L = net.n_layers()
    var count = net.n_params()
    var acts = List[FP]()
    var dx = ex.alloc(2 * B * net.sizes[0])
    ex.upload(dx, _fp(x), 2 * B * net.sizes[0])
    acts.append(dx)
    for j in range(L):  # driver-loop: over layers
        acts.append(ex.alloc(2 * B * net.sizes[j + 1]))
    var dp = ex.alloc(2 * count)
    ex.upload(dp, _fp(p), 2 * count)
    var gr = ex.alloc(2 * count)
    var dd = ex.alloc(2 * B * net.sizes[L])
    ex.upload(dd, _fp(delta), 2 * B * net.sizes[L])
    var step = MLPStepF64()
    var reals: List[Float64] = [1e-2, 0.9, 0.999, 1e-8, 0.9, 0.5, alpha, 0.0]
    step.wide_reals(reals)
    var tape = Tape()
    var logits = step.train_forward(tape, ex, net, dp, gr, acts, B, Float32(0.0))
    step.train_backward(tape, ex, net, logits, dd, dp, gr, acts, B, Float32(0.0))
    ex.sync()
    var got = List[Float64](length=count, fill=0.0)
    ex.download(_fp(got), gr, 2 * count)
    _ = len(x)  # read through their addresses above
    _ = len(p)
    _ = len(delta)
    return got^


comptime _PART_X = 0
comptime _PART_PARAMS = 1
comptime _PART_DELTA = 2
comptime _NETS = 3


def _fixture(which: Int, part: Int) -> List[Float64]:
    """Network `which`'s rows (float32 numbers, widened: what the door gives), parameters and output gradient (doubles
    that are no float32), from one seed a network."""
    var net = _net(which)
    var B = _rows(which)
    var state = UInt32(97201 + which)
    var x = _widened(_values(B * net.sizes[0], state, Float32(2.0)))
    var p = _doubles(net.n_params(), state, 0.75)
    var delta = _doubles(B * net.sizes[net.n_layers()], state, 1.5)
    if part == _PART_X:
        return x^
    if part == _PART_PARAMS:
        return p^
    return delta^


def _flat(acts: List[List[Float64]]) -> List[Float64]:
    var out = List[Float64]()
    for j in range(1, len(acts)):  # driver-loop: over layers
        for i in range(len(acts[j])):
            out.append(acts[j][i])
    return out^


def test_layer_contract() raises:
    """forward(x) == the public binary64 product, then the intercept and the activation; the gradients likewise: bit
    for bit, on the host executor (the device executor against the host's: `test_device_is_the_host`)."""
    for which in range(_NETS):  # driver-loop: over the networks
        var net = _net(which)
        var B = _rows(which)
        var x = _fixture(which, _PART_X)
        var p = _fixture(which, _PART_PARAMS)
        var delta = _fixture(which, _PART_DELTA)
        var host = HostExec()
        var label = "network " + String(which)
        _same(label + ": the forward against the public product and the followers written here",
              _step_forward(host, net, x, p, B), _flat(_chain_acts(net, x, p, B)))
        _same(label + ": the gradients against the public product and the followers written here",
              _step_gradients(host, net, x, p, delta, B, 0.125), _chain_gradients(net, x, p, delta, B, 0.125))


# ---- fits by hand

@fieldwise_init
struct _Fitted(Movable):
    var params: List[Float64]
    var curve: List[Float64]
    var n_iter: Int


def _fit_one_row[E: Exec](
    mut ex: E, target: Float32, solver: Int, fp: List[Float64], x_value: Float32, out_act: Int, loss: Int,
    classes: Int,
) raises -> _Fitted:
    """A net of one input and no hidden layer, the one row x = `x_value`, one epoch of one batch, no shuffling.
    `classes` 0: one output, a float target `target` (squared loss), weight 0.5 and intercept 0.25. `classes` 2: one
    logistic output, the class code 1. `classes` 3: three softmax outputs, the class code 2; every weight 0.5, every
    intercept 0."""
    var outputs = 3 if classes == 3 else 1
    var x: List[Float32] = [x_value]
    var y: List[Float32] = [target]
    var codes: List[Int32] = [Int32(1 if classes == 2 else 2)]
    var params = List[Float64](length=2 * outputs, fill=0.5)
    for c in range(outputs):  # small-loop(the outputs)
        params[outputs + c] = 0.25 if classes == 0 else 0.0
    var curve = List[Float64](length=1, fill=0.0)
    var ip: List[Int] = [1, 1, outputs, 0, out_act, loss, solver, 0, 0, 1, 1, 0, 0, 64, 0]
    if classes == 2:
        ip.append(2)  # the code itself is the 0 / 1 target of the one logistic output
    elif classes == 3:
        ip.append(1)  # the int32 class codes, expanded on the executor
    var y_at = Int(y.unsafe_ptr()) if classes == 0 else Int(codes.unsafe_ptr())
    var addrs: List[Int] = [Int(x.unsafe_ptr()), y_at, Int(params.unsafe_ptr()), Int(curve.unsafe_ptr())]
    var step = MLPStepF64()
    var n_iter = mlp_fit_impl_step(ex, step, addrs, ip, fp)
    _ = len(x)  # read and written through their addresses above
    _ = len(y)
    _ = len(codes)
    return _Fitted(params^, curve^, n_iter)


def _fit_by_hand[E: Exec](mut ex: E, column: String) raises:
    """BY HAND, with none of the library's code. x = 1, w = 0.5, b = 0.25, SGD at the rate 1, no momentum, alpha 1, ONE
    step: the prediction is 0.75, the gradient g = 0.75 - target, dW = (1 g + 1 * 0.5) / 1, so w = 0.5 - g - 0.5 = -g
    and b = 0.25 - g. The loss is g^2 / 2 + 0.5 * 1 * w^2 / 1 = g^2 / 2 + 0.125.
      target 1380: g = -1379.25: w = 1379.25, b = 1379.5; g^2 = 1902330.5625, loss 951165.40625 (all exact doubles)
      target 2^30: g = -(2^30 - 0.75), a double and no float32 (float32's last place there is 64): w = 2^30 - 0.75,
        b = 2^30 - 0.5. g^2 = 2^60 - 3 * 2^29 + 0.5625 exactly, which a double (last place 128 below 2^60) rounds to
        2^60 - 3 * 2^29; halved, 2^59 - 3 * 2^28 = 576460751498117120; + 0.125 does not move it.
    A float32 fit of the second request has g = -2^30 and ends at w = b = 2^30."""
    var fp: List[Float64] = [1.0, 0.9, 0.999, 1e-8, 0.0, 0.5, 1.0, 0.0]
    var small = _fit_one_row(ex, Float32(1380.0), 1, fp, Float32(1.0), ACT_IDENTITY, 0, 0)
    require(small.n_iter == 1 and small.params[0] == 1379.25 and small.params[1] == 1379.5,
            column + ": the fit to 1380 ends at " + String(small.params[0]) + " and " + String(small.params[1])
            + ", by hand 1379.25 and 1379.5")
    require(small.curve[0] == 951165.40625,
            column + ": its loss is " + String(small.curve[0]) + ", by hand 951165.40625")
    var large = _fit_one_row(ex, Float32(1073741824.0), 1, fp, Float32(1.0), ACT_IDENTITY, 0, 0)
    require(large.params[0] == 1073741823.25 and large.params[1] == 1073741823.5,
            column + ": the fit to 2^30 ends at " + String(large.params[0]) + " and " + String(large.params[1])
            + ", by hand 1073741823.25 and 1073741823.5 (a float32 fit ends at 1073741824 and 1073741824)")
    require(large.curve[0] == 576460751498117120.0,
            column + ": its loss is " + String(large.curve[0]) + ", by hand 576460751498117120")


def test_fit_by_hand() raises:
    var host = HostExec()
    _fit_by_hand(host, "the host")
    comptime if not CPU_COLUMN_BUILD:
        var device = DeviceExec()
        _fit_by_hand(device, "the device")


def _adam_by_hand[E: Exec](mut ex: E, column: String) raises:
    """BY HAND. x = 1, w = 0.5, b = 0.25, alpha 0, the target -3.25: the prediction 0.75, the gradient g = 4 for the
    weight and for the intercept. scikit-learn's Adam with beta_1 = 0.5, beta_2 = 0.75, epsilon = 0 at the rate 0.25,
    step 1: m = 0.5 * 0 + 0.5 * 4 = 2; v = 0.75 * 0 + 0.25 * 16 = 4; the step size 0.25 * sqrt(1 - 0.75) / (1 - 0.5) =
    0.25 * 0.5 / 0.5 = 0.25; the update -0.25 * 2 / (sqrt(4) + 0) = -0.25. So w = 0.25 and b = 0, every number an exact
    double. The loss is 16 / 2 = 8."""
    var fp: List[Float64] = [0.25, 0.5, 0.75, 0.0, 0.0, 0.5, 0.0, 0.0]
    var fit = _fit_one_row(ex, Float32(-3.25), 0, fp, Float32(1.0), ACT_IDENTITY, 0, 0)
    require(fit.params[0] == 0.25 and fit.params[1] == 0.0,
            column + ": one Adam step ends at " + String(fit.params[0]) + " and " + String(fit.params[1])
            + ", by hand 0.25 and 0")
    require(fit.curve[0] == 8.0, column + ": its loss is " + String(fit.curve[0]) + ", by hand 8")


def test_adam_by_hand() raises:
    var host = HostExec()
    _adam_by_hand(host, "the host")
    comptime if not CPU_COLUMN_BUILD:
        var device = DeviceExec()
        _adam_by_hand(device, "the device")


def _losses_by_hand[E: Exec](mut ex: E, column: String) raises:
    """BY HAND. x = 0, so every logit is its intercept, 0, and no weight's gradient is anything but 0 (alpha 0): the
    weights stay 0.5. SGD at the rate 1, one step.
      one logistic output, class 1: p = 1 / (1 + exp(0)) = 0.5; the loss -log(0.5) = ln 2; the gradient at the logit
        p - 1 = -0.5; the intercept becomes 0.5.
      three softmax outputs, class 2: each exp(0 - 0) is 1, their sum 3, p = 1 / 3 (the double nearest); the loss
        -log(1 / 3) = ln 3; the gradients 1/3, 1/3 and 1/3 - 1, which a double rounds to -(1 - 1/3) = -0.6666666666666667;
        the intercepts become -1/3, -1/3 and that number without its sign."""
    var fp: List[Float64] = [1.0, 0.9, 0.999, 1e-8, 0.0, 0.5, 0.0, 0.0]
    var two = _fit_one_row(ex, Float32(0.0), 1, fp, Float32(0.0), ACT_LOGISTIC, 1, 2)
    require(two.params[0] == 0.5 and two.params[1] == 0.5,
            column + ": the logistic fit ends at " + String(two.params[0]) + " and " + String(two.params[1])
            + ", by hand 0.5 and 0.5")
    require(abs(two.curve[0] - 0.6931471805599453) < 1.0e-15,
            column + ": its loss is " + String(two.curve[0]) + ", by hand ln 2 = 0.6931471805599453")
    var three = _fit_one_row(ex, Float32(0.0), 1, fp, Float32(0.0), ACT_SOFTMAX, 2, 3)
    var third = 1.0 / 3.0
    var rest = -(third - 1.0)
    require(three.params[0] == 0.5 and three.params[1] == 0.5 and three.params[2] == 0.5,
            column + ": the softmax fit's weights stay 0.5")
    require(three.params[3] == -third and three.params[4] == -third and three.params[5] == rest,
            column + ": the softmax fit's intercepts are " + String(three.params[3]) + ", " + String(three.params[4])
            + " and " + String(three.params[5]) + ", by hand -1/3, -1/3 and 0.6666666666666667")
    require(abs(three.curve[0] - 1.0986122886681098) < 1.0e-15,
            column + ": its loss is " + String(three.curve[0]) + ", by hand ln 3 = 1.0986122886681098")


def test_losses_by_hand() raises:
    var host = HostExec()
    _losses_by_hand(host, "the host")
    comptime if not CPU_COLUMN_BUILD:
        var device = DeviceExec()
        _losses_by_hand(device, "the device")


# ---- short fits

def _fit_regressor[E: Exec](mut ex: E, epochs: Int, mut progress: List[Int64], previous: List[Float64],
                            start: List[Float64]) raises -> _Fitted:
    """A two-output regressor: 23 rows of 5 features, hidden layers 6 and 4 (tanh), Adam at 0.01, alpha 1e-4, batches
    of 8 (the last of 7), shuffling by seed 3, with its checkpoint: `progress` the nine progress words (zeros: a fresh
    fit), `previous` the moments to continue from (empty: none), `start` the parameters to start from (empty: the
    fixture's). The answer's curve holds the epochs' losses, then the next moments (the checkpoint, for the test that
    continues)."""
    var state = UInt32(9703)
    var x = _values(23 * 5, state, Float32(1.0))
    var y = _values(23 * 2, state, Float32(2.0))
    var count = 5 * 6 + 6 + 6 * 4 + 4 + 4 * 2 + 2
    var params = _doubles(count, state, 0.5)
    if len(start) > 0:
        params = start.copy()
    var curve = List[Float64](length=epochs, fill=0.0)
    var moments = List[Float64](length=2 * count, fill=0.0)
    var ip: List[Int] = [23, 5, 2, ACT_TANH, ACT_IDENTITY, 0, 0, 0, 1, 8, epochs, 1, 3, 10, 2, 6, 4]
    var fp: List[Float64] = [1e-2, 0.9, 0.999, 1e-8, 0.9, 0.5, 1e-4, 0.0]
    var addrs: List[Int] = [Int(x.unsafe_ptr()), Int(y.unsafe_ptr()), Int(params.unsafe_ptr()),
                            Int(curve.unsafe_ptr()), 0, Int(progress.unsafe_ptr()),
                            Int(previous.unsafe_ptr()) if len(previous) > 0 else 0, Int(moments.unsafe_ptr()), 0, 0]
    var step = MLPStepF64()
    var n_iter = mlp_fit_impl_step(ex, step, addrs, ip, fp)
    for i in range(2 * count):  # small-loop(the checkpoint's moments, kept with the curve for the comparison)
        curve.append(moments[i])
    _ = len(x)  # read and written through their addresses above
    _ = len(y)
    _ = len(params)
    _ = len(progress)
    _ = len(previous)
    return _Fitted(params^, curve^, n_iter)


def _fit_classes[E: Exec](mut ex: E) raises -> _Fitted:
    """A three-class fit: 23 rows of 5 features, one hidden layer of 6 (relu), softmax, SGD at 0.05 with Nesterov's
    momentum and the adaptive schedule, alpha 1e-4, batches of 8, 4 epochs, shuffling by seed 3."""
    var state = UInt32(9704)
    var x = _values(23 * 5, state, Float32(1.0))
    var y = List[Int32](length=23, fill=Int32(0))
    for i in range(23):  # small-loop(a fixture's labels)
        y[i] = Int32((i * 7) % 3)
    var params = _doubles(5 * 6 + 6 + 6 * 3 + 3, state, 0.5)
    var curve = List[Float64](length=4, fill=0.0)
    var ip: List[Int] = [23, 5, 3, ACT_RELU, ACT_SOFTMAX, 2, 1, 2, 1, 8, 4, 1, 3, 10, 1, 6, 1]
    var fp: List[Float64] = [5e-2, 0.9, 0.999, 1e-8, 0.9, 0.5, 1e-4, 0.0]
    var addrs: List[Int] = [Int(x.unsafe_ptr()), Int(y.unsafe_ptr()), Int(params.unsafe_ptr()),
                            Int(curve.unsafe_ptr())]
    var step = MLPStepF64()
    var n_iter = mlp_fit_impl_step(ex, step, addrs, ip, fp)
    _ = len(x)  # read and written through their addresses above
    _ = len(y)
    return _Fitted(params^, curve^, n_iter)


def _fit_early[E: Exec](mut ex: E) raises -> _Fitted:
    """An early-stopped regressor: 20 rows of 3 features, one hidden layer of 4 (relu), SGD at 0.01 with momentum,
    batches of 4 of the 8 training rows, 12 held-out rows (one chunk, larger than a batch), 3 epochs. The answer's
    curve holds the epochs' losses, then their held-out scores."""
    var state = UInt32(9705)
    var x = _values(20 * 3, state, Float32(1.0))
    var y = _values(20, state, Float32(2.0))
    var params = _doubles(3 * 4 + 4 + 4 * 1 + 1, state, 0.5)
    var curve = List[Float64](length=3, fill=0.0)
    var scores = List[Float64](length=3, fill=0.0)
    var order = List[Float32](length=20, fill=Float32(0.0))
    for i in range(20):  # small-loop(a fixture's rows)
        order[i] = Float32(i)
    var ip: List[Int] = [20, 3, 1, ACT_RELU, ACT_IDENTITY, 0, 1, 0, 1, 4, 3, 0, 0, 10, 1, 4, 0, 12]
    var fp: List[Float64] = [1e-2, 0.9, 0.999, 1e-8, 0.9, 0.5, 1e-4, 0.0]
    var addrs: List[Int] = [Int(x.unsafe_ptr()), Int(y.unsafe_ptr()), Int(params.unsafe_ptr()),
                            Int(curve.unsafe_ptr()), 0, 0, 0, 0, 0, 0, Int(order.unsafe_ptr()),
                            Int(scores.unsafe_ptr())]
    var step = MLPStepF64()
    var n_iter = mlp_fit_impl_step(ex, step, addrs, ip, fp)
    for i in range(3):  # small-loop(the epochs' scores, kept with the curve for the comparison)
        curve.append(scores[i])
    _ = len(x)  # read and written through their addresses above
    _ = len(y)
    _ = len(order)
    return _Fitted(params^, curve^, n_iter)


def test_a_fit_continues_from_its_checkpoint() raises:
    """One epoch, then one more from the first's checkpoint (its parameters, the moments, the nine progress words: the
    epochs and samples seen, the rate, Adam's running powers of beta_1 and beta_2), is the two-epoch fit: the same
    parameters and the same moments, bit for bit, and its loss is the two-epoch fit's second."""
    var none = List[Float64]()
    var host = HostExec()
    var whole_progress = List[Int64](length=9, fill=Int64(0))
    var whole = _fit_regressor(host, 2, whole_progress, none, none)
    var first_host = HostExec()
    var progress = List[Int64](length=9, fill=Int64(0))
    var first = _fit_regressor(first_host, 1, progress, none, none)
    require(first.n_iter == 1 and progress[0] == Int64(1), "the first epoch's checkpoint counts one epoch")
    var first_moments = _slice(first.curve, 1, len(first.curve) - 1)
    var second_host = HostExec()
    var second = _fit_regressor(second_host, 1, progress, first_moments, first.params)
    require(progress[0] == Int64(2), "the continued fit's checkpoint counts two epochs")
    _same("a fit continued from its checkpoint, the parameters against the two-epoch fit's", second.params,
          whole.params)
    _same("a fit continued from its checkpoint, the moments against the two-epoch fit's",
          _slice(second.curve, 1, len(second.curve) - 1), _slice(whole.curve, 2, len(whole.curve) - 2))
    require(bitcast[DType.uint64](second.curve[0]) == bitcast[DType.uint64](whole.curve[1]),
            "the continued epoch's loss is the two-epoch fit's second: " + String(second.curve[0]) + " against "
            + String(whole.curve[1]))


def test_fits_run() raises:
    """The classifier's and the early-stopped fits end with finite float64 words and the epochs asked for."""
    var host = HostExec()
    var classes = _fit_classes(host)
    require(classes.n_iter >= 1 and classes.n_iter <= 4, "the three-class fit ran " + String(classes.n_iter) + " epochs")
    _finite("the three-class fit's weights", classes.params)
    _finite("the three-class fit's losses", _slice(classes.curve, 0, classes.n_iter))
    var early_host = HostExec()
    var early = _fit_early(early_host)
    require(early.n_iter >= 1 and early.n_iter <= 3, "the early-stopped fit ran " + String(early.n_iter) + " epochs")
    _finite("the early-stopped fit's weights", early.params)
    for i in range(early.n_iter):  # small-loop(the epochs run)
        require(not _is_nan(early.curve[3 + i]) and early.curve[3 + i] <= 1.0,
                "the early-stopped fit's held-out R^2 of epoch " + String(i) + " is " + String(early.curve[3 + i]))


def test_device_is_the_host() raises:
    """On a GPU column: the device executor's words are the host executor's (on the Apple column the software doubles
    against the host's hardware doubles): the forward and the gradients of the three networks, and three short fits."""
    comptime if not CPU_COLUMN_BUILD:
        for which in range(_NETS):  # driver-loop: over the networks, on the one device
            var net = _net(which)
            var B = _rows(which)
            var x = _fixture(which, _PART_X)
            var p = _fixture(which, _PART_PARAMS)
            var delta = _fixture(which, _PART_DELTA)
            var host = HostExec()
            var device = DeviceExec()
            var label = "network " + String(which)
            _same(label + ", the forward on the device against the host",
                  _step_forward(device, net, x, p, B), _step_forward(host, net, x, p, B))
            _same(label + ", the gradients on the device against the host",
                  _step_gradients(device, net, x, p, delta, B, 0.125),
                  _step_gradients(host, net, x, p, delta, B, 0.125))
        var none = List[Float64]()
        var host_a = HostExec()
        var device_a = DeviceExec()
        var host_progress = List[Int64](length=9, fill=Int64(0))
        var device_progress = List[Int64](length=9, fill=Int64(0))
        var want = _fit_regressor(host_a, 3, host_progress, none, none)
        var got = _fit_regressor(device_a, 3, device_progress, none, none)
        require(got.n_iter == want.n_iter, "the regressor's fit ran " + String(got.n_iter) + " epochs on the device, "
                + String(want.n_iter) + " on the host")
        _same("the regressor's weights on the device against the host", got.params, want.params)
        _same("the regressor's losses and moments on the device against the host", got.curve, want.curve)
        var host_b = HostExec()
        var device_b = DeviceExec()
        var want_b = _fit_classes(host_b)
        var got_b = _fit_classes(device_b)
        require(got_b.n_iter == want_b.n_iter, "the three-class fit's epochs on the device against the host")
        _same("the three-class fit's weights on the device against the host", got_b.params, want_b.params)
        _same("the three-class fit's losses on the device against the host", got_b.curve, want_b.curve)
        var host_c = HostExec()
        var device_c = DeviceExec()
        var want_c = _fit_early(host_c)
        var got_c = _fit_early(device_c)
        require(got_c.n_iter == want_c.n_iter, "the early-stopped fit's epochs on the device against the host")
        _same("the early-stopped fit's weights on the device against the host", got_c.params, want_c.params)
        _same("the early-stopped fit's losses and scores on the device against the host", got_c.curve, want_c.curve)


def test_refusals() raises:
    # a layer of 65536 x 32768 weights is 2^31 elements: refused before any buffer is taken or read
    var sizes: List[Int] = [65536, 32768]
    var net = MLPNet(sizes^, ACT_RELU, ACT_IDENTITY)
    var acts: List[FP] = [dummy_ptr(), dummy_ptr()]
    var host = HostExec()
    var step = MLPStepF64()
    var refused = False
    try:
        step.forward(host, net, dummy_ptr(), acts, 1)
    except problem:
        var text = String(problem)
        refused = "2^30" in text and "operand_format='float64'" in text
    require(refused, "a layer of 2^31 weights is refused in words that name the bound and the format")
    require(operand_model_served(MLP_FIT) and operand_model_served(MLP_PREDICT),
            "the binary64 table serves MLP_FIT and MLP_PREDICT")
    var words = String(operand_model_refusal(RNN_FIT, OPERAND_FORMAT_F64))
    require("has no 'float64' operand form" in words and "not run in float32" in words,
            "a model operation with no float64 form is refused in words: " + words)


def main() raises:
    # A two-column file names its tests (discovery elaborates the device helpers in the host build).
    var suite = TestSuite()
    suite.test[test_products_by_hand]()
    suite.test[test_layer_contract]()
    suite.test[test_fit_by_hand]()
    suite.test[test_adam_by_hand]()
    suite.test[test_losses_by_hand]()
    suite.test[test_a_fit_continues_from_its_checkpoint]()
    suite.test[test_fits_run]()
    suite.test[test_refusals]()
    comptime if not CPU_COLUMN_BUILD:
        suite.test[test_device_is_the_host]()
    suite^.run()
