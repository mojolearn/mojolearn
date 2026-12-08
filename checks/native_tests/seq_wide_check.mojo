# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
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
"""
from std.memory import bitcast, unsafe_memcpy
from std.testing import TestSuite, assert_true, assert_equal
from core.cast_in import CastIn
from checks.kernel_matrix import TARGET_COLUMN, COLUMN_APPLE
from autograd.model import parse_model, LAYER_LINEAR
from sequence.seq_wide import (
    WidePlan, WideConfig, seq_wide_plan, seq_wide_fit, seq_wide_predict, tanh64, WIDE_F64, WIDE_F16, WIDE_OUT_RAW,
    WIDE_LOSS_MSE, WIDE_OPT_SGD,
)


def _plan(dtype: Int) raises -> WidePlan:
    # version-1 description: [1, 3 inputs, 1 layer, (linear, 1 unit, bias, 0)], one float a layer
    var prog: List[Int] = [1, 3, 1, LAYER_LINEAR, 1, 1, 0]
    var table: List[Float32] = [0.0]
    var scal: List[Float64] = [0.0]
    return seq_wide_plan(parse_model(prog, table), scal, dtype)


def test_seq_wide_predict_by_hand() raises:
    var x: List[Float32] = [1.0, 2.0, 3.0, -1.0, 0.5, 4.0]
    var src = CastIn.f32_c(Int(x.unsafe_ptr()), 2, 3)
    # float64 (not on the Apple GPU column: Metal has no float64, the model is refused there)
    var w64: List[Float64] = [0.5, -0.25, 2.0, 0.125]
    comptime if TARGET_COLUMN != COLUMN_APPLE:
        var p64 = List[UInt8](length=32, fill=0)
        unsafe_memcpy(dest=p64.unsafe_ptr(), src=w64.unsafe_ptr().bitcast[UInt8](), count=32)
        var out64 = List[Float64](length=2, fill=0.0)
        seq_wide_predict(WIDE_F64, _plan(WIDE_F64), p64, src, WIDE_OUT_RAW, List[UInt8](), 0,
                         Int(out64.unsafe_ptr()))
        assert_equal(out64[0], 6.125)
        assert_equal(out64[1], 7.5)
    # float16 (the parameters' binary16 words; float32 accumulation)
    var w16: List[Float16] = [0.5, -0.25, 2.0, 0.125]
    var p16 = List[UInt8](length=8, fill=0)
    unsafe_memcpy(dest=p16.unsafe_ptr(), src=w16.unsafe_ptr().bitcast[UInt8](), count=8)
    var out16 = List[Float16](length=2, fill=0.0)
    seq_wide_predict(WIDE_F16, _plan(WIDE_F16), p16, src, WIDE_OUT_RAW, List[UInt8](), 0, Int(out16.unsafe_ptr()))
    assert_equal(bitcast[DType.uint16](out16[0]), bitcast[DType.uint16](Float16(6.125)))
    assert_equal(bitcast[DType.uint16](out16[1]), bitcast[DType.uint16](Float16(7.5)))
    _ = x.unsafe_ptr()
    _ = w64.unsafe_ptr()
    _ = w16.unsafe_ptr()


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
    var params = List[UInt8]()
    var m = List[UInt8]()
    var v = List[UInt8]()
    _ = seq_wide_fit(dtype, _plan(dtype), cfg, CastIn.f32_c(Int(x.unsafe_ptr()), n, 3),
                     CastIn.f32_c(Int(y.unsafe_ptr()), n, 1), False, 0, params, m, v, curve, steps)
    _ = x.unsafe_ptr()
    _ = y.unsafe_ptr()
    return params^


def test_seq_wide_fit_descends() raises:
    comptime if TARGET_COLUMN != COLUMN_APPLE:
        var curve = List[Float64]()
        var steps = 0
        var params = _fit_curve(WIDE_F64, curve, steps)
        assert_equal(len(curve), 10)
        assert_equal(steps, 30)
        assert_true(curve[9] < curve[0], "float64 sgd did not lower the loss: " + String(curve[0]) + " -> "
                    + String(curve[9]))
        var p = params.unsafe_ptr().bitcast[Float64]()
        for k in range(4):
            assert_true(p[k] == p[k] and p[k] < 1.0e300 and p[k] > -1.0e300, "float64 parameter not finite")
        _ = params.unsafe_ptr()
    var curve16 = List[Float64]()
    var steps16 = 0
    _ = _fit_curve(WIDE_F16, curve16, steps16)
    assert_equal(len(curve16), 10)
    assert_true(curve16[9] < curve16[0], "float16 sgd did not lower the loss: " + String(curve16[0]) + " -> "
                + String(curve16[9]))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
