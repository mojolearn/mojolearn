# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native device checks of lane fast-kernels2 (2026-12-07): the float64 GEMM, the weighted cross-entropy and the
covariance form of the multi-device fast coordinate descent, each on one GPU (the bodies are plain functions, so an
identical build of this driver runs them too; the routes that reach them are fast-only).

Every expectation is derived by hand from the reference's formula:
- float64 GEMM: [[1, 2], [3, 4]] . [[5, 6], [7, 8]] = [[19, 22], [43, 50]] (OP_NN), the same with b stored
  transposed (OP_NT). On Apple (no float64 in a Metal kernel) gemm_f64_host refuses; that refusal is checked, and the
  same two products are computed over the binary64 words (core/d64_words.mojo) in a kernel, to the same cells.
- torch cross_entropy with weight = [1, 2, 3] over zero logits (log_softmax = -log 3 everywhere), targets [0, 2]:
  'mean' (1 + 3) log 3 / (1 + 3) = log 3, 'sum' 4 log 3; with targets [0, 0] and label_smoothing 0.5: each row
  0.5 * 1 * log 3 + 0.5 * (1 + 2 + 3) log 3 / 3 = 1.5 log 3, 'mean' over the target weights' sum 2 gives 1.5 log 3;
  the 'mean' gradient at targets [0, 2]: row 0 (1/4) [1/3 - 1, 1/3, 1/3], row 1 (3/4) [1/3, 1/3, 1/3 - 1].
- Lasso by coordinate descent over centered orthogonal columns x1 = [1, 1, -1, -1], x2 = [1, -1, 1, -1] and y = [3,
  1, -1, -3] at alpha = 0.5, l1_ratio = 1 (cuML's l1_alpha = alpha n = 2, squared = x_j . x_j = 4): coef_j =
  soft(x_j . y, 2) / 4 = soft(8, 2) / 4 = 1.5 and soft(4, 2) / 4 = 0.5, reached in the first sweep; the second
  sweep moves nothing, so two epochs.

Light fixtures; a few single calls each: nothing to split.
The fault arms (tools/identity_lanes/native_faults.checks): gemm/sabotage/fk2_f64_accumulate.patch (test_gemm_f64
fails), training/sabotage/fk2_ce_weight_denominator.patch (test_ce_weighted fails), solver/sabotage/fk2_cd_fast_soft
.patch (test_cd_covariance_form fails).
"""
from std.math import log
from std.testing import TestSuite
from checks.native_tests.kit import upload
from max.gpu.host import DeviceContext
from checks.native_tests.testsuite_cases import require
from max.gpu import thread_idx
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.d64_words import D64_ZERO, dadd, dmul, dv, dw
from gemm.gemm_f64_fast import gemm_f64_host
from gemm.contract import OP_NN, OP_NT
from training.ce_weighted_fast import ce_weighted_fast
from solver.impl.cd import cd_fast_multi_device_fit
from core.device_plan import device_plan_current


def _near(a: Float64, b: Float64, tol: Float64) -> Bool:
    return abs(a - b) <= tol


comptime _W64P = MutPointer[UInt64, MutAnyOrigin]


def _gemm_words_2x2(c: _W64P, a: _W64P, b: _W64P, transposed_b: Int32):
    """One thread per cell of the 2 x 2 product over binary64 words (core/d64_words.mojo: on Apple the soft double,
    the arithmetic the product's float64 bodies run in a Metal kernel); b row-major, or stored transposed."""
    var cell = Int(thread_idx.x)
    if cell < 4:
        var i = cell // 2
        var j = cell % 2
        var acc = D64_ZERO
        for p in range(2):  # small-loop(the contracted extent, 2)
            var bw = b[j * 2 + p] if transposed_b != 0 else b[p * 2 + j]
            acc = dadd(acc, dmul(a[i * 2 + p], bw))
        c[cell] = acc


def _words(values: List[Float64]) -> List[UInt64]:
    var w = List[UInt64]()
    for i in range(len(values)):  # small-loop(the four fixture cells)
        w.append(dw(values[i]))
    return w^


def test_gemm_f64() raises:
    var a: List[Float64] = [1.0, 2.0, 3.0, 4.0]
    var b: List[Float64] = [5.0, 6.0, 7.0, 8.0]
    var bt: List[Float64] = [5.0, 7.0, 6.0, 8.0]
    var c = List[Float64](length=4, fill=0.0)
    var want: List[Float64] = [19.0, 22.0, 43.0, 50.0]
    comptime if TARGET_HAS_APPLE_GPU:
        # Apple (audit lane cxb-checks, 2026-12-11): Metal has no float64 type, so gemm_f64_host refuses before any
        # launch (gemm/gemm_f64_fast.mojo; the product's matmul keeps its float64 route closed there,
        # LINALG_FN_F64_OPEN). This column checks that refusal, then the same two products over the binary64 words
        # the product's float64 bodies use on Apple, in a kernel: the same cells, exactly.
        var refused = False
        try:
            gemm_f64_host(Int(c.unsafe_ptr()), Int(a.unsafe_ptr()), Int(b.unsafe_ptr()), 2, 2, 2, OP_NN)
        except problem:
            refused = "native float64" in String(problem)
        require(refused, "float64 GEMM on Apple did not refuse with its native float64 message")
        var ctx = DeviceContext()
        var da = upload[DType.uint64](ctx, _words(a))
        var db = upload[DType.uint64](ctx, _words(b))
        var dbt = upload[DType.uint64](ctx, _words(bt))
        var dc = ctx.enqueue_create_buffer[DType.uint64](4)
        var got = List[UInt64](length=4, fill=UInt64(0))
        for which in range(2):  # driver-loop: over the two operand layouts (NN, NT)
            var src = dbt.unsafe_ptr() if which == 1 else db.unsafe_ptr()
            ctx.enqueue_function[_gemm_words_2x2](dc.unsafe_ptr(), da.unsafe_ptr(), src, Int32(which),
                grid_dim=1, block_dim=32)
            ctx.enqueue_copy(dst_ptr=got.unsafe_ptr(), src_buf=dc)
            ctx.synchronize()
            var form = String("NT") if which == 1 else String("NN")
            for i in range(4):
                require(dv(got[i]) == want[i], "binary64-word GEMM " + form + " cell " + String(i) + " is "
                        + String(dv(got[i])))
        _ = da^
        _ = db^
        _ = dbt^
        _ = dc^
        _ = got^
        _ = ctx^
    else:
        gemm_f64_host(Int(c.unsafe_ptr()), Int(a.unsafe_ptr()), Int(b.unsafe_ptr()), 2, 2, 2, OP_NN)
        for i in range(4):
            require(c[i] == want[i], "float64 GEMM NN cell " + String(i) + " is " + String(c[i]))
        gemm_f64_host(Int(c.unsafe_ptr()), Int(a.unsafe_ptr()), Int(bt.unsafe_ptr()), 2, 2, 2, OP_NT)
        for i in range(4):
            require(c[i] == want[i], "float64 GEMM NT cell " + String(i) + " is " + String(c[i]))
    _ = a^
    _ = b^
    _ = bt^
    _ = c^


def test_ce_weighted() raises:
    var log3 = log(3.0)
    var logits = List[Float32](length=6, fill=Float32(0.0))
    var targets: List[Int32] = [0, 2]
    var weight: List[Float32] = [1.0, 2.0, 3.0]
    var rows = List[Float32](length=2, fill=Float32(0.0))
    var grad = List[Float32](length=6, fill=Float32(0.0))
    var mean = ce_weighted_fast(Int(logits.unsafe_ptr()), Int(targets.unsafe_ptr()), Int(weight.unsafe_ptr()), 2, 3,
                                -100, 2, 0, 0.0, True, 0, Int(grad.unsafe_ptr()))
    require(_near(Float64(mean), log3, 1e-6), "weighted mean " + String(mean) + ", want log 3")
    var want_g: List[Float64] = [-1.0 / 6.0, 1.0 / 12.0, 1.0 / 12.0, 0.25, 0.25, -0.5]
    for i in range(6):
        require(_near(Float64(grad[i]), want_g[i], 1e-6), "weighted gradient " + String(i) + " is " + String(grad[i]))
    var total = ce_weighted_fast(Int(logits.unsafe_ptr()), Int(targets.unsafe_ptr()), Int(weight.unsafe_ptr()), 2,
                                 3, -100, 1, 0, 0.0, False, 0, 0)
    require(_near(Float64(total), 4.0 * log3, 1e-5), "weighted sum " + String(total) + ", want 4 log 3")
    var zero_targets: List[Int32] = [0, 0]
    var smooth = ce_weighted_fast(Int(logits.unsafe_ptr()), Int(zero_targets.unsafe_ptr()), Int(weight.unsafe_ptr()),
                                  2, 3, -100, 2, 0, 0.5, False, 0, 0)
    require(_near(Float64(smooth), 1.5 * log3, 1e-6), "smoothed weighted mean " + String(smooth) + ", want 1.5 log 3")
    _ = ce_weighted_fast(Int(logits.unsafe_ptr()), Int(targets.unsafe_ptr()), Int(weight.unsafe_ptr()), 2, 3, -100,
                         0, 0, 0.0, False, Int(rows.unsafe_ptr()), 0)
    require(_near(Float64(rows[0]), log3, 1e-6) and _near(Float64(rows[1]), 3.0 * log3, 1e-6),
            "weighted rows " + String(rows[0]) + ", " + String(rows[1]))
    _ = logits^
    _ = targets^
    _ = zero_targets^
    _ = weight^
    _ = rows^
    _ = grad^


def test_cd_covariance_form() raises:
    var ctx = DeviceContext()
    var plan = device_plan_current("MOJOLEARN_SOLVER_DEVICE_COUNT")
    # column-major 4 x 2
    var hx: List[Float32] = [1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0]
    var hy: List[Float32] = [3.0, 1.0, -1.0, -3.0]
    var hs: List[Float32] = [4.0, 4.0]
    var x = upload[DType.float32](ctx, hx)
    var y = upload[DType.float32](ctx, hy)
    var coef = ctx.enqueue_create_buffer[DType.float32](2)
    var squared = upload[DType.float32](ctx, hs)
    ctx.enqueue_memset(coef, Float32(0.0))
    # (lane w520-s1a: the fit takes l2_alpha and returns (epochs run, the duality gap of its last check))
    var fit = cd_fast_multi_device_fit(plan, ctx, x, 4, 2, y, coef, squared, 10, Float32(2.0), Float32(1e-4),
                                       Float32(0.0))
    var n_iter = fit[0]
    var got = List[Float32](length=2, fill=Float32(0.0))
    ctx.enqueue_copy(dst_ptr=got.unsafe_ptr(), src_buf=coef)
    ctx.synchronize()
    require(got[0] == Float32(1.5) and got[1] == Float32(0.5), "covariance-form Lasso coef " + String(got[0]) + ", "
            + String(got[1]) + ", want 1.5, 0.5")
    require(n_iter == 2, "covariance-form Lasso took " + String(n_iter) + " epochs, want 2")
    _ = x^
    _ = y^
    _ = coef^
    _ = squared^
    _ = got^


def main() raises:
    # The tests by name: discovery reflects over every function of the module and would build the kernel
    # `_gemm_words_2x2` for the host, which does not compile.
    var suite = TestSuite()
    suite.test[test_gemm_f64]()
    suite.test[test_ce_weighted]()
    suite.test[test_cd_covariance_form]()
    suite^.run()
