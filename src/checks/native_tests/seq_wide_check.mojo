# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Sequential in float64 and float16 (lane seq-dtypes, 2026-12-07; sequence/seq_wide.mojo), on the column the driver
is built for (the CPU column's host split, or the GPU column's one-thread-per-element launches of the same bodies).

  - test_seq_wide_predict_by_hand: a linear(3 -> 1) model with the parameters w = (0.5, -0.25, 2), b = 0.125 predicts
    the rows (1, 2, 3) and (-1, 0.5, 4) as 0.5 - 0.5 + 6 + 0.125 = 6.125 and -0.5 - 0.125 + 8 + 0.125 = 7.5, exactly,
    in float64 and in float16 (every product and partial sum is exact in both: derived by hand).
  - test_seq_wide_tanh64: the portable binary64 tanh at 0.5, 1, -2 and 0 against the correctly rounded values
    0.46211715726000974, 0.7615941559557649, -0.9640275800758169 (math tables) within 2 ulp, tanh(0) = 0 exactly.
  - test_seq_wide_fit_descends: an mse fit of y = x0 + 2 x1 - x2 by plain sgd (lr 0.05, 10 epochs of 3 batches) in
    float64 lowers its loss (the last epoch's mean loss below the first's), runs 30 optimizer steps and leaves finite
    parameters; the same fit in float16 lowers its loss too.
Sabotage (tools/identity_lanes/native_faults.checks): seq_wide/sabotage/bias_sub.patch (the linear body subtracts the
bias: 5.875 and 7.25 by hand) fails the first; seq_wide/sabotage/sgd_ascent.patch (sgd climbs the gradient) fails the
third.
lane seq-dtypes2: test_seq_wide_next_layers_by_hand (every next layer's float64 predict derived by hand, the table
below), test_seq_wide_gru_by_hand, test_seq_wide_rmsprop_huber_descends, test_seq_wide_conv_fit_descends; their fault
patches sequence/sabotage/seq_wide_{conv_bias,pool_min,bn_eps,gru_z,att_denominator,emb_row,mul_add,rmsprop_ascent}
.patch each fail one of them.
lane w524 (2026-12-20): every float64 test runs on every column, the Apple GPU's included (software binary64 there:
sequence/seq_wide.mojo W64); test_seq_wide_ties_by_hand pins two exact ties of nearest-even, which the Apple-only fault
core/sabotage/soft_f64_truncate.patch (tools/identity_lanes/native_faults_apple.checks) fails.
"""
from std.memory import bitcast, unsafe_memcpy
from std.testing import TestSuite, assert_true, assert_equal
from core.cast_in import CastIn
from gemm.contract import OP_NN
from gemm.host.f64_host import f64_gemm_native  # linalg.matmul_fp64's host entry (the one float64 product rule)
from autograd.model_description import parse_model, LAYER_LINEAR
from sequence.seq_wide import (
    WidePlan, WideConfig, seq_wide_plan, seq_wide_fit, seq_wide_predict, WIDE_F64, WIDE_F16, WIDE_OUT_RAW,
    WIDE_OUT_PROBA2, WIDE_LOSS_MSE, WIDE_OPT_SGD, WideData, WideState,
)
from core.tails64 import tanh64  # moved from sequence/seq_wide.mojo word for word (lane mathlint, 2026-12-09)
# lane audit-wide: the embedding backward's runs, the binary64 schedules, the momentum's decimal, the session
from sequence.seq_wide import (
    seq_wide_step, WIDE_PART_GRADS, WIDE_PART_STEP, _base_epoch_lr, _step_rate64, _dec64, seq_wide_session_open,
    seq_wide_session_unpin, seq_wide_session_settle, wide_item,
)
from autograd.nn_optim import NN_SCHED_COSINE, NN_SCHED_LINEAR_WARMUP, NN_SCHED_ONE_CYCLE
from checks.libm_ref import exp as libm_exp, tanh as libm_tanh


# ---------------------------------------------------------------- lane seq-dtypes2: the next layers by hand
#
#   conv1d      x (1, 4) = 1 2 3 4, w (1, 1, 2) = 0.5 -1, b 0.25: 0.5 x_j - x_j+1 + 0.25 = -1.25 -1.75 -2.25;
#               flatten, linear(3 -> 1) w 1 2 4, b 0: -1.25 - 3.5 - 9 = -13.75
#   conv2d      x (1, 2, 2) = 1 2 3 4, w (1, 1, 2, 2) = 1 0.5 0.25 2, no bias: 1 + 1 + 0.75 + 8 = 10.75; flatten,
#               linear(1 -> 1) w 1: 10.75
#   max_pool1d  x (1, 4) = 1 5 3 2, kernel 2 stride 2: 5 3; flatten, linear(2 -> 1) w 1 10: 35
#   avg_pool1d  the same windows: 3 2.5; 3 + 25 = 28
#   batch_norm  (eval: running statistics) x (2,) = 3 1, weight 2 1, bias 0.5 0, running mean 1 -1, var 3 0, eps 1:
#               (3 - 1) / 2 * 2 + 0.5 = 2.5, (1 + 1) / 1 * 1 = 2; linear(2 -> 1) w 1 1: 4.5
#   embedding   ids (2,) = 1 0 of the table (3, 2) = 0 0 / 1 2 / 3 4: 1 2 0 0; flatten, linear(4 -> 1) w 1 2 4 8: 5
#   leaky_relu  x (2,) = -2 3, slope 0.5: -1 3; linear(2 -> 1) w 1 1: 2
#   attention   one head, embed 1, x (2, 1) = 1 3, in_proj [wq wk wv] = 1 0 2 (every key 0: the weights are 1/2
#               exactly), out_proj 0.5, no bias: ctx = (2 + 6) / 2 = 4, out 2 2; flatten, linear(2 -> 1) w 1 1: 4
#   concat      x (1,) = 3, linear(1 -> 1) w 2 (6), concat(input, layer 0) = 3 6, linear(2 -> 1) w 1 10: 63
#   multiply    x (1,) = 3, linear(1 -> 1) w 2 (6), multiply(input) = 18, linear(1 -> 1) w 1: 18
#   gru         final state of x (2, 1) = 1 -0.5 by PyTorch's GRU equations, written out below in float64; the (1, hidden)
#               final state is flattened before linear(1 -> 1) w 1


def _v2(dims: List[Int], rows: List[List[Int]], floats: List[Float32], dtype: Int) raises -> WidePlan:
    """A version-2 description: [2, ndim, d0 .. d7, layer count, (code, a0 .. a5, 0) a layer]; one float a layer."""
    var prog: List[Int] = [2, len(dims)]
    for k in range(8):  # the eight dims slots
        prog.append(dims[k] if k < len(dims) else 1)
    prog.append(len(rows))
    for r in range(len(rows)):  # the layers
        for q in range(7):  # code and six arguments
            prog.append(rows[r][q] if q < len(rows[r]) else 0)
        prog.append(0)
    var scal = List[Float64]()
    for k in range(len(floats)):
        scal.append(Float64(floats[k]))
    return seq_wide_plan(parse_model(prog, floats), scal, dtype)


def _pred64(plan: WidePlan, params: List[Float64], x: List[Float32], cols: Int) raises -> Float64:
    var p = List[UInt8](length=8 * len(params), fill=0)
    unsafe_memcpy(dest=p.unsafe_ptr(), src=params.unsafe_ptr().unsafe_bitcast[UInt8](), count=8 * len(params))
    var out = List[Float64](length=1, fill=0.0)
    seq_wide_predict(WIDE_F64, plan, p, CastIn.f32_c(Int(x.unsafe_ptr()), 1, cols), WIDE_OUT_RAW, List[UInt8](), 0,
                     Int(out.unsafe_ptr()), List[Int32]())
    _ = x.unsafe_ptr()
    _ = params.unsafe_ptr()
    return out[0]


def test_seq_wide_next_layers_by_hand() raises:
    var lin3: List[Int] = [1, 1, 1]
    # conv1d (15: out 1, kernel 2, stride 1, padding 0, bias 1, groups 1), flatten (11), linear (1)
    var c1: List[List[Int]] = [[15, 1, 2, 1, 0, 1, 1], [11], lin3.copy()]
    var c1p: List[Float64] = [0.5, -1.0, 0.25, 1.0, 2.0, 4.0, 0.0]
    var x4: List[Float32] = [1.0, 2.0, 3.0, 4.0]
    assert_equal(_pred64(_v2([1, 4], c1, [0.0, 0.0, 0.0], WIDE_F64), c1p, x4, 4), -13.75)
    # conv2d (12: out 1, kernel 2, stride 1, padding 0, no bias)
    var c2: List[List[Int]] = [[12, 1, 2, 1, 0, 0, 1], [11], lin3.copy()]
    var c2p: List[Float64] = [1.0, 0.5, 0.25, 2.0, 1.0, 0.0]
    assert_equal(_pred64(_v2([1, 2, 2], c2, [0.0, 0.0, 0.0], WIDE_F64), c2p, x4, 4), 10.75)
    # max_pool1d (16) / avg_pool1d (17): kernel 2, stride 2, padding 0
    var xp: List[Float32] = [1.0, 5.0, 3.0, 2.0]
    var pw: List[Float64] = [1.0, 10.0, 0.0]
    var mp: List[List[Int]] = [[16, 2, 2, 0], [11], lin3.copy()]
    assert_equal(_pred64(_v2([1, 4], mp, [0.0, 0.0, 0.0], WIDE_F64), pw, xp, 4), 35.0)
    var ap: List[List[Int]] = [[17, 2, 2, 0], [11], lin3.copy()]
    assert_equal(_pred64(_v2([1, 4], ap, [0.0, 0.0, 0.0], WIDE_F64), pw, xp, 4), 28.0)
    # batch_norm (46: channels 2, momentum 0.1's bits, dims 1; eps 1) in eval, then linear
    var mom = Int(bitcast[DType.int32](Float32(0.1)))
    var bn: List[List[Int]] = [[46, 2, mom, 1], lin3.copy()]
    var bnp: List[Float64] = [2.0, 1.0, 0.5, 0.0, 1.0, -1.0, 3.0, 0.0, 1.0, 1.0, 0.0]
    var xb: List[Float32] = [3.0, 1.0]
    assert_equal(_pred64(_v2([2], bn, [1.0, 0.0], WIDE_F64), bnp, xb, 2), 4.5)
    # embedding (39: 3 rows of 2), flatten, linear
    var em: List[List[Int]] = [[39, 3, 2], [11], lin3.copy()]
    var emp: List[Float64] = [0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 4.0, 8.0, 0.0]
    var ids: List[Float32] = [1.0, 0.0]
    assert_equal(_pred64(_v2([2], em, [0.0, 0.0, 0.0], WIDE_F64), emp, ids, 2), 5.0)
    # leaky_relu (48, slope 0.5), linear
    var lr: List[List[Int]] = [[48], lin3.copy()]
    var lrp: List[Float64] = [1.0, 1.0, 0.0]
    var xl: List[Float32] = [-2.0, 3.0]
    assert_equal(_pred64(_v2([2], lr, [0.5, 0.0], WIDE_F64), lrp, xl, 2), 2.0)
    # multihead_attention (67: one head, flags 0, self -2, embed 1, kdim 0), flatten, linear
    var mh: List[List[Int]] = [[67, 1, 0, -2, 1, 0], [11], lin3.copy()]
    var mhp: List[Float64] = [1.0, 0.0, 2.0, 0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0]
    var xm: List[Float32] = [1.0, 3.0]
    assert_equal(_pred64(_v2([2, 1], mh, [0.0, 0.0, 0.0], WIDE_F64), mhp, xm, 2), 4.0)
    # concat (20: sources -1 and 0, the rest unused) after linear(1 -> 1)
    var cc: List[List[Int]] = [lin3.copy(), [20, -1, 0, -2, -2, -2, -2], lin3.copy()]
    var ccp: List[Float64] = [2.0, 0.0, 1.0, 10.0, 0.0]
    var x1: List[Float32] = [3.0]
    assert_equal(_pred64(_v2([1], cc, [0.0, 0.0, 0.0], WIDE_F64), ccp, x1, 1), 63.0)
    # multiply (37: source -1) after linear(1 -> 1)
    var mu: List[List[Int]] = [lin3.copy(), [37, -1], lin3.copy()]
    var mup: List[Float64] = [2.0, 0.0, 1.0, 0.0]
    assert_equal(_pred64(_v2([1], mu, [0.0, 0.0, 0.0], WIDE_F64), mup, x1, 1), 18.0)


def _sig(v: Float64) -> Float64:
    # cpc1-0083 ("gru final state 0.13910051198732382 != 0.1391005119874269", 7e-13 apart): std.math's exp and tanh
    # are not accurate to the 64 ulps this case allows, so the hand computation uses the C library's
    # (checks/libm_ref.mojo). Never the product's own identical_exp64 / tanh64: the GRU kernel uses them, and the
    # case would compare the product with itself
    return 1.0 / (1.0 + libm_exp(-v))


def test_seq_wide_gru_by_hand() raises:
    # recurrent (41: hidden 1, cell gru (2), forward, final state), flatten (11), linear(1 -> 1) w 1.
    # native-fix3 (2026-12-09): the final state is (1, hidden) per sample, PyTorch's h_n for one layer
    # (autograd/nn_recurrent.mojo a3; autograd/model_blocks.mojo block_shape), so the description flattens it
    # before the head, as Sequential's own final-state models do (checks/native_tests/stream_fits.mojo GRU);
    # without it parse_model_v2 refuses the (1, 1) output, rightly. Flatten has no parameters: p is unchanged.
    var rows: List[List[Int]] = [[41, 1, 2, 0, 1], [11], [1, 1, 1]]
    var p: List[Float64] = [0.5, -0.5, 1.0, 0.25, 0.5, -1.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.2, 1.0, 0.0]
    var x: List[Float32] = [1.0, -0.5]
    var got = _pred64(_v2([2, 1], rows, [0.0, 0.0, 0.0], WIDE_F64), p, x, 2)
    var r1 = _sig(0.5)
    var z1 = _sig(-0.5)
    var n1 = libm_tanh(1.0 + 0.1 + r1 * 0.2)
    var h1 = n1 + z1 * (0.0 - n1)
    var r2 = _sig(-0.25 + 0.25 * h1)
    var z2 = _sig(0.25 + 0.5 * h1)
    var n2 = libm_tanh(-0.5 + 0.1 + r2 * (-h1 + 0.2))
    var h2 = n2 + z2 * (h1 - n2)
    assert_true(_near(got, h2, 64.0), "gru final state " + String(got) + " != " + String(h2))


def test_seq_wide_rmsprop_huber_descends() raises:
    """The first fixture (y = x0 + 2 x1 - x2) under huber (delta 1) by rmsprop (alpha 0.99, eps 1e-8, lr 0.01),
    float64 and float16: the last epoch's loss below the first's (the remaining losses' and optimizers' bodies)."""
    var n = 12
    var x = List[Float32](length=n * 3, fill=0.0)
    var y = List[Float32](length=n, fill=0.0)
    for r in range(n):  # fixture rows (12)
        x[3 * r] = Float32(r % 3)
        x[3 * r + 1] = Float32(r % 4) * 0.5
        x[3 * r + 2] = Float32(r % 5) - 2.0
        y[r] = x[3 * r] + 2.0 * x[3 * r + 1] - x[3 * r + 2]
    var cfg = WideConfig()
    cfg.loss = 3      # huber
    cfg.loss_k = 1.0  # delta
    cfg.opt = 3       # rmsprop
    cfg.f2 = 0.99     # alpha
    cfg.eps = 1e-8
    cfg.lr = 0.01
    cfg.batch = 4
    cfg.epochs = 10
    cfg.shuffle = False
    cfg.seed = 5
    var data = WideData(CastIn.f32_c(Int(x.unsafe_ptr()), n, 3), CastIn.f32_c(Int(y.unsafe_ptr()), n, 1), False,
                        0)
    var st = WideState()
    _ = seq_wide_fit(WIDE_F64, _plan(WIDE_F64), cfg, data, st)
    assert_true(st.curve[9] < st.curve[0], "float64 rmsprop / huber did not lower the loss")
    var data16 = WideData(CastIn.f32_c(Int(x.unsafe_ptr()), n, 3), CastIn.f32_c(Int(y.unsafe_ptr()), n, 1), False, 0)
    var st16 = WideState()
    _ = seq_wide_fit(WIDE_F16, _plan(WIDE_F16), cfg, data16, st16)
    assert_true(st16.curve[9] < st16.curve[0], "float16 rmsprop / huber did not lower the loss")
    _ = x.unsafe_ptr()
    _ = y.unsafe_ptr()


def test_seq_wide_conv_fit_descends() raises:
    # conv1d(1 -> 2, kernel 2, bias), relu, flatten, linear(6 -> 1): mse by sgd, float64, 8 epochs of 2 batches
    var rows: List[List[Int]] = [[15, 2, 2, 1, 0, 1, 1], [2], [11], [1, 1, 1]]
    var plan = _v2([1, 4], rows, [0.0, 0.0, 0.0, 0.0], WIDE_F64)
    var n = 8
    var x = List[Float32](length=n * 4, fill=0.0)
    var y = List[Float32](length=n, fill=0.0)
    for r in range(n):  # fixture rows
        for j in range(4):
            x[4 * r + j] = Float32((r + j) % 5) * 0.25
        y[r] = x[4 * r] - x[4 * r + 3]
    var cfg = WideConfig()
    cfg.loss = WIDE_LOSS_MSE
    cfg.opt = WIDE_OPT_SGD
    cfg.lr = 0.05
    cfg.batch = 4
    cfg.epochs = 8
    cfg.shuffle = False
    cfg.seed = 3
    var data = WideData(CastIn.f32_c(Int(x.unsafe_ptr()), n, 4), CastIn.f32_c(Int(y.unsafe_ptr()), n, 1), False, 0)
    var st = WideState()
    _ = seq_wide_fit(WIDE_F64, plan, cfg, data, st)
    assert_equal(len(st.curve), 8)
    assert_equal(st.steps, 16)
    assert_true(st.curve[7] < st.curve[0], "float64 conv1d sgd did not lower the loss")
    _ = x.unsafe_ptr()
    _ = y.unsafe_ptr()


def _plan(dtype: Int) raises -> WidePlan:
    # version-1 description: [1, 3 inputs, 1 layer, (linear, 1 unit, bias, 0)], one float a layer
    var prog: List[Int] = [1, 3, 1, LAYER_LINEAR, 1, 1, 0]
    var table: List[Float32] = [0.0]
    var scal: List[Float64] = [0.0]
    return seq_wide_plan(parse_model(prog, table), scal, dtype)


def test_seq_wide_predict_by_hand() raises:
    var x: List[Float32] = [1.0, 2.0, 3.0, -1.0, 0.5, 4.0]
    var src = CastIn.f32_c(Int(x.unsafe_ptr()), 2, 3)
    # float64 (every column; the Apple GPU in software binary64, sequence/seq_wide.mojo W64)
    var w64: List[Float64] = [0.5, -0.25, 2.0, 0.125]
    var p64 = List[UInt8](length=32, fill=0)
    unsafe_memcpy(dest=p64.unsafe_ptr(), src=w64.unsafe_ptr().unsafe_bitcast[UInt8](), count=32)
    var out64 = List[Float64](length=2, fill=0.0)
    seq_wide_predict(WIDE_F64, _plan(WIDE_F64), p64, src, WIDE_OUT_RAW, List[UInt8](), 0,
                     Int(out64.unsafe_ptr()), List[Int32]())
    assert_equal(out64[0], 6.125)
    assert_equal(out64[1], 7.5)
    # float16 (the parameters' binary16 words; float32 accumulation)
    var w16: List[Float16] = [0.5, -0.25, 2.0, 0.125]
    var p16 = List[UInt8](length=8, fill=0)
    unsafe_memcpy(dest=p16.unsafe_ptr(), src=w16.unsafe_ptr().unsafe_bitcast[UInt8](), count=8)
    var out16 = List[Float16](length=2, fill=0.0)
    seq_wide_predict(WIDE_F16, _plan(WIDE_F16), p16, src, WIDE_OUT_RAW, List[UInt8](), 0, Int(out16.unsafe_ptr()),
                     List[Int32]())
    assert_equal(bitcast[DType.uint16](out16[0]), bitcast[DType.uint16](Float16(6.125)))
    assert_equal(bitcast[DType.uint16](out16[1]), bitcast[DType.uint16](Float16(7.5)))
    _ = x.unsafe_ptr()
    _ = w64.unsafe_ptr()
    _ = w16.unsafe_ptr()


def test_seq_wide_linear_is_the_public_product() raises:
    """ONE FLOAT64 PRODUCT RULE (audit w972a; gemm/f64_cells.mojo): a float64 linear layer without a bias term's effect
    (b = 0) is linalg.matmul_fp64 of the row and the weights, bit for bit. By hand, x = (a, -a, 0) with a = 1 + 2^-23
    and w = (1 + 2^-52, 1 + 2^-52, 1): the first step rounds a w to r = a w - 2^-75, the second is r - a w = -2^-75
    exactly (the word 0xBB40000000000000), the third adds 0; a product rounded before it is added would give 0."""
    var a = Float32(1.0) + Float32(1.1920928955078125e-07)
    var one = Float64(1.0) + Float64(2.220446049250313e-16)
    var rows: List[Float32] = [a, -a, 0.0, 0.1, 0.7, -0.3]
    var params: List[Float64] = [one, one, 1.0, 0.0, 0.1, -0.7, 1.0 / 3.0, 0.0]
    for k in range(2):  # the two rows, each with its own weights
        var x = List[Float32](length=3, fill=0.0)
        var wide = List[Float64](length=3, fill=0.0)
        var w = List[Float64](length=3, fill=0.0)
        var p = List[Float64](length=4, fill=0.0)
        for j in range(3):
            x[j] = rows[3 * k + j]
            wide[j] = Float64(x[j])
            w[j] = params[4 * k + j]
            p[j] = w[j]
        var want = List[Float64](length=1, fill=0.0)
        _ = f64_gemm_native([Int(want.unsafe_ptr()), Int(wide.unsafe_ptr()), Int(w.unsafe_ptr())], [1, 1, 3, OP_NN])
        _ = len(wide)  # read through their addresses above
        _ = len(w)
        var got = _pred64(_plan(WIDE_F64), p, x, 3)
        assert_equal(bitcast[DType.uint64](got), bitcast[DType.uint64](want[0]))
        if k == 0:
            assert_equal(bitcast[DType.uint64](got), UInt64(0xBB40000000000000))


def _plan1() raises -> WidePlan:
    # version-1 description: [1, 1 input, 1 layer, (linear, 1 unit, bias, 0)]: the parameters are (w, b)
    var prog: List[Int] = [1, 1, 1, LAYER_LINEAR, 1, 1, 0]
    var table: List[Float32] = [0.0]
    var scal: List[Float64] = [0.0]
    return seq_wide_plan(parse_model(prog, table), scal, WIDE_F64)


def test_seq_wide_ties_by_hand() raises:
    """Two float64 predicts whose last rounding is an exact tie, derived by hand (lane w524; the fault arm of the Apple
    GPU's software binary64, tools/identity_lanes/native_faults_apple.checks, fails the first):
      w = 0x3FD5555555555555 = (2^54 - 1) / (3 2^54) (1/3 rounded down), b = 0, x = 3: the linear body's fma(3, w, 0)
      is the exact 1 - 2^-54, halfway between 1 - 2^-53 and 1: nearest-even gives 1 (truncation gives 1 - 2^-53);
      w = 2^-53, b = 1, x = 1: fma(1, 2^-53, 0) is 2^-53 exactly, and the bias add 1 + 2^-53 is halfway between 1 and
      1 + 2^-52: nearest-even gives 1 (rounding a tie away from zero gives 1 + 2^-52).
    Each column computes these words with its own correctly rounded operations, so the words are the same on all."""
    var w1: List[Float64] = [bitcast[DType.float64](UInt64(0x3FD5555555555555)), 0.0]
    var x1: List[Float32] = [3.0]
    assert_equal(bitcast[DType.uint64](_pred64(_plan1(), w1, x1, 1)), UInt64(0x3FF0000000000000))
    var w2: List[Float64] = [bitcast[DType.float64](UInt64(0x3CA0000000000000)), 1.0]
    var x2: List[Float32] = [1.0]
    assert_equal(bitcast[DType.uint64](_pred64(_plan1(), w2, x2, 1)), UInt64(0x3FF0000000000000))


def test_seq_wide_binary_proba_by_hand() raises:
    """lane w703e: [1 - p, p] of one logit z = x (w 1, b 0) at x = 1, 0, -2: p = sigmoid(1) = 0.7310585786300049, 1/2
    exactly, sigmoid(-2) = 0.1192029220221176 (math tables), each pair within 1e-15, in float64."""
    var w: List[Float64] = [1.0, 0.0]
    var p = List[UInt8](length=16, fill=0)
    unsafe_memcpy(dest=p.unsafe_ptr(), src=w.unsafe_ptr().unsafe_bitcast[UInt8](), count=16)
    var x: List[Float32] = [1.0, 0.0, -2.0]
    var out = List[Float64](length=6, fill=-1.0)
    seq_wide_predict(WIDE_F64, _plan1(), p, CastIn.f32_c(Int(x.unsafe_ptr()), 3, 1), WIDE_OUT_PROBA2, List[UInt8](),
                     0, Int(out.unsafe_ptr()), List[Int32]())
    _ = x.unsafe_ptr()
    _ = w.unsafe_ptr()
    var want: List[Float64] = [0.2689414213699951, 0.7310585786300049, 0.5, 0.5, 0.8807970779778824,
                               0.1192029220221176]
    for k in range(6):  # the three pairs
        assert_true(abs(out[k] - want[k]) <= 1.0e-15, "value " + String(k) + ": " + String(out[k]))


def _near(got: Float64, want: Float64, ulps: Float64) -> Bool:
    var d = got - want if got >= want else want - got
    var a = want if want >= 0.0 else -want
    return d <= ulps * a * 2.220446049250313e-16


def test_seq_wide_tanh64() raises:
    assert_true(_near(tanh64(0.5), 0.46211715726000974, 2.0), "tanh64(0.5)")
    assert_true(_near(tanh64(1.0), 0.7615941559557649, 2.0), "tanh64(1)")
    assert_true(_near(tanh64(-2.0), -0.9640275800758169, 2.0), "tanh64(-2)")
    assert_equal(tanh64(0.0), 0.0)


def _fit_curve(dtype: Int, mut curve: List[Float64], mut steps: Int) raises -> List[UInt8]:
    var n = 12
    var x = List[Float32](length=n * 3, fill=0.0)
    var y = List[Float32](length=n, fill=0.0)
    for r in range(n):  # fixture rows (12)
        var a = Float32(r % 3)
        var b = Float32(r % 4) * 0.5
        var c = Float32(r % 5) - 2.0
        x[3 * r] = a
        x[3 * r + 1] = b
        x[3 * r + 2] = c
        y[r] = a + 2.0 * b - c
    var cfg = WideConfig()
    cfg.loss = WIDE_LOSS_MSE
    cfg.opt = WIDE_OPT_SGD
    cfg.lr = 0.05
    cfg.batch = 4
    cfg.epochs = 10
    cfg.shuffle = False
    cfg.seed = 7
    var data = WideData(CastIn.f32_c(Int(x.unsafe_ptr()), n, 3), CastIn.f32_c(Int(y.unsafe_ptr()), n, 1), False, 0)
    var st = WideState()
    _ = seq_wide_fit(dtype, _plan(dtype), cfg, data, st)
    curve = st.curve.copy()
    steps = st.steps
    _ = x.unsafe_ptr()
    _ = y.unsafe_ptr()
    # the owned field leaves by swap with an empty list, so `st` stays whole for its destructor (AGENTS.md part 6;
    # `st.params^` was "field 'st.params._storage._alloc' destroyed out of the middle of a value")
    var params = List[UInt8]()
    swap(params, st.params)
    return params^


def test_seq_wide_fit_descends() raises:
    var curve = List[Float64]()
    var steps = 0
    var params = _fit_curve(WIDE_F64, curve, steps)
    assert_equal(len(curve), 10)
    assert_equal(steps, 30)
    assert_true(curve[9] < curve[0], "float64 sgd did not lower the loss: " + String(curve[0]) + " -> "
                + String(curve[9]))
    var p = params.unsafe_ptr().unsafe_bitcast[Float64]()
    for k in range(4):
        assert_true(p[k] == p[k] and p[k] < 1.0e300 and p[k] > -1.0e300, "float64 parameter not finite")
    _ = params.unsafe_ptr()
    var curve16 = List[Float64]()
    var steps16 = 0
    _ = _fit_curve(WIDE_F16, curve16, steps16)
    assert_equal(len(curve16), 10)
    assert_true(curve16[9] < curve16[0], "float16 sgd did not lower the loss: " + String(curve16[0]) + " -> "
                + String(curve16[9]))


# ---------------------------------------------------------------- lane audit-wide
#
#   embedding gradient  embedding(3 rows of 1), flatten, linear(2 -> 1) w (1, 2), b 0; table (0, 0.5, 0); ids (1, 1),
#                       y 0, mse: out = 0.5 + 1 = 1.5, dL/dout = 2 * 1.5 = 3; the table's row 1 gathers both positions'
#                       gradients 3 * 1 + 3 * 2 = 9 (rows 0 and 2: 0), dW = 3 * (0.5, 0.5) = (1.5, 1.5), db = 3: the
#                       gradient vector (0, 9, 0, 1.5, 1.5, 3), exact in float64
#   schedules (binary64) cosine T_max 2, eta 0, lr 1: epoch 1 is 0 + 1 (1 + cos(pi / 2)) / 2 = 0.5 (cos(pi / 2) is
#                       below half an ulp of 1), epoch 2 is 0 (cos(pi) = -1 exactly); linear_warmup (warmup 4, total
#                       10) of lr 0.1 at step 2 is 0.1 * 2 / 4 = 0.05 (a power-of-two scaling of 0.1's word), 0 from
#                       step 10 on; one_cycle (cosine) total 10, pct 0.3: torch step 2 ends phase 1 (3 - 1 = 2): pct 1,
#                       the rate is max_lr = 1 exactly (cos(pi) + 1 = 0)
#   momentum's decimal  the float32 words of 0.1 and 0.01 give the binary64 0.1 and 0.01
#   session             two sgd steps on a held session give the parameter words two steps without one give


def test_seq_wide_embedding_grads_by_hand() raises:
    var lin3: List[Int] = [1, 1, 1]
    var rows: List[List[Int]] = [[39, 3, 1], [11], lin3.copy()]
    var plan = _v2([2], rows, [0.0, 0.0, 0.0], WIDE_F64)
    var p: List[Float64] = [0.0, 0.5, 0.0, 1.0, 2.0, 0.0]
    var ids: List[Float32] = [1.0, 1.0]
    var y: List[Float32] = [0.0]
    var st = WideState()
    st.params = List[UInt8](length=8 * len(p), fill=0)
    unsafe_memcpy(dest=st.params.unsafe_ptr(), src=p.unsafe_ptr().unsafe_bitcast[UInt8](), count=8 * len(p))
    var cfg = WideConfig()
    cfg.given_params = True
    var g = List[UInt8]()
    var losses = List[Float64]()
    seq_wide_step(WIDE_F64, plan, cfg, WIDE_PART_GRADS, CastIn.f32_c(Int(ids.unsafe_ptr()), 1, 2),
                  CastIn.f32_c(Int(y.unsafe_ptr()), 1, 1), List[Int32](), 1, 1, st, 0, g, losses, 0)
    assert_equal(losses[0], 2.25)
    var gp = g.unsafe_ptr().unsafe_bitcast[Float64]()
    var want: List[Float64] = [0.0, 9.0, 0.0, 1.5, 1.5, 3.0]
    for k in range(len(want)):
        assert_equal(gp[k], want[k])
    _ = g.unsafe_ptr()
    _ = ids.unsafe_ptr()
    _ = y.unsafe_ptr()
    _ = p.unsafe_ptr()


def test_seq_wide_schedules64() raises:
    var cfg = WideConfig()
    cfg.sched = NN_SCHED_COSINE
    cfg.sched_args[0] = 2.0  # T_max
    cfg.sched_args[1] = 0.0  # eta_min
    assert_equal(_base_epoch_lr(cfg, 1.0, 0), 1.0)
    assert_equal(_base_epoch_lr(cfg, 1.0, 1), 0.5)
    assert_equal(_base_epoch_lr(cfg, 1.0, 2), 0.0)
    var warm = List[Float64](length=8, fill=0.0)
    warm[0] = 4.0   # warmup
    warm[1] = 10.0  # total
    assert_equal(_step_rate64(NN_SCHED_LINEAR_WARMUP, 0.1, warm, 2), 0.05)
    assert_equal(_step_rate64(NN_SCHED_LINEAR_WARMUP, 0.1, warm, 10), 0.0)
    var oc = List[Float64](length=8, fill=0.0)
    oc[0] = 10.0     # total_steps
    oc[1] = 0.3      # pct_start
    oc[2] = 25.0     # div_factor
    oc[3] = 10000.0  # final_div_factor
    assert_equal(_step_rate64(NN_SCHED_ONE_CYCLE, 1.0, oc, 3), 1.0)
    assert_equal(_dec64(Float32(0.1)), 0.1)
    assert_equal(_dec64(Float32(0.01)), 0.01)


def _session_steps(dtype: Int, held: Bool) raises -> List[UInt8]:
    """Two sgd steps (train_steps of 2 batches of 2) of the linear(3 -> 1) model from w (0.5, -0.25, 2), b 0.125, on
    a held session (`held`) or on the call's own buffers; the parameter words after."""
    var x: List[Float32] = [1.0, 2.0, 3.0, -1.0, 0.5, 4.0, 0.0, 1.0, -2.0, 2.0, 0.0, 1.0]
    var y: List[Float32] = [1.0, -1.0, 0.5, 2.0]
    var w: List[Float64] = [0.5, -0.25, 2.0, 0.125]
    var item = wide_item(dtype)
    var p = List[UInt8](length=4 * item, fill=0)
    if dtype == WIDE_F64:
        unsafe_memcpy(dest=p.unsafe_ptr(), src=w.unsafe_ptr().unsafe_bitcast[UInt8](), count=32)
    else:
        var h: List[Float16] = [0.5, -0.25, 2.0, 0.125]
        unsafe_memcpy(dest=p.unsafe_ptr(), src=h.unsafe_ptr().unsafe_bitcast[UInt8](), count=8)
        _ = h.unsafe_ptr()  # read by the copy above; freed at its last named use otherwise (AGENTS.md part 6)
    var cfg = WideConfig()
    cfg.loss = WIDE_LOSS_MSE
    cfg.opt = WIDE_OPT_SGD
    cfg.lr = 0.05
    cfg.given_params = True
    var st = WideState()
    var g = List[UInt8]()
    var losses = List[Float64]()
    var owner = 7340033
    var out = List[UInt8](length=4 * item, fill=0)
    if held:
        var zeros = List[UInt8](length=4 * item, fill=0)
        var r = seq_wide_session_open(owner, 4, dtype, Int(p.unsafe_ptr()), Int(zeros.unsafe_ptr()),
                                      Int(zeros.unsafe_ptr()), Int(zeros.unsafe_ptr()), List[Float32]())
        assert_true(r[1] != 0, "the session store refused a four-word session")
        seq_wide_step(dtype, _plan(dtype), cfg, WIDE_PART_STEP, CastIn.f32_c(Int(x.unsafe_ptr()), 4, 3),
                      CastIn.f32_c(Int(y.unsafe_ptr()), 4, 1), List[Int32](), 2, 2, st, 0, g, losses, 0, r[1])
        seq_wide_session_unpin(owner)
        var m = List[UInt8](length=4 * item, fill=0)
        seq_wide_session_settle(owner, r[0], 4, dtype, Int(out.unsafe_ptr()), Int(m.unsafe_ptr()), Int(m.unsafe_ptr()),
                                Int(m.unsafe_ptr()))
        _ = zeros.unsafe_ptr()
        _ = m.unsafe_ptr()
    else:
        st.params = p.copy()
        seq_wide_step(dtype, _plan(dtype), cfg, WIDE_PART_STEP, CastIn.f32_c(Int(x.unsafe_ptr()), 4, 3),
                      CastIn.f32_c(Int(y.unsafe_ptr()), 4, 1), List[Int32](), 2, 2, st, 0, g, losses, 0)
        out = st.params.copy()
    assert_equal(len(losses), 2)
    assert_equal(st.steps, 2)
    _ = x.unsafe_ptr()
    _ = y.unsafe_ptr()
    _ = w.unsafe_ptr()
    _ = p.unsafe_ptr()
    return out^


def test_seq_wide_session_same_words() raises:
    var a = _session_steps(WIDE_F64, False)
    var b = _session_steps(WIDE_F64, True)
    for k in range(len(a)):
        assert_equal(a[k], b[k])
    var a16 = _session_steps(WIDE_F16, False)
    var b16 = _session_steps(WIDE_F16, True)
    for k in range(len(a16)):
        assert_equal(a16[k], b16[k])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
