# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""MLPRegressor (Adam) and MLPClassifier (SGD) loss curves against scikit-learn's from the same initial weights
(lane py2mojo-A, 2026-11-22; ported from python/mojolearn/tests/test_x_sequence_mlp.py `test_against_sklearn`).

X (200 x 5) and the two targets are the original `_data()` draws; the initial weights (Glorot-uniform bounds, w then
b of each layer, the packed order the fit trains) and scikit-learn's `loss_curve_` from those same weights
(`shuffle=False`, `batch_size=50`, `_init_coef` replaced) are stored in `fixtures/xseq_mlp_sklearn/` by
`tools/py2mojo_native_fixtures_b8.py` (scikit-learn 1.9.1). The original handed scikit-learn our seeded init draws;
the init stream is not what the test asserts (the curves compare the optimisation alone), so here both fits start
from NumPy draws instead.

The fit is `sequence/ops_impl.mojo` `mlp_fit_impl`, the MLP_FIT body of the sequence image's neural entry
(`sequence/neural_model_dispatch.mojo`), on the column's executor, with the words the door sends
(bindings/xseq_neural_native_door.mojo `_mlp_fit`, `xseq_mlp`; sequence/xseq_neural_run.mojo `xseq_run_mlp_fit`):

    unit 0  MLPRegressor(hidden_layer_sizes=(8, 4), activation="tanh", max_iter=15): act 2, out_act 0 identity,
            loss 0, solver 0 adam, the (200, 1) float target
    unit 1  MLPClassifier(hidden_layer_sizes=(6,), solver="sgd", max_iter=15): act 3 relu, out_act 4 softmax, loss 2,
            solver 1 sgd, nesterov momentum 0.9, three classes as int32 codes (target-codes word 1)
    unit 2  early stopping and the checkpoint it keeps (`run_early`: a 1-1-1 network, answers worked by hand)

units 0 and 1 with the estimators' defaults learning_rate "constant", learning_rate_init 1e-3, beta 0.9 / 0.999, epsilon 1e-8,
power_t 0.5, alpha 1e-4, tol 1e-4, n_iter_no_change 10. The shuffle seed word is 0 (shuffle is off). Checks: the
same epoch count as scikit-learn's curve and every loss to rtol 1e-4, atol 1e-5.

The public estimators, their seeded init stream, labels and shapes stay in the Python file.
"""
from std.math import isnan
from std.sys.compile import is_defined
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, CPU_COLUMN_BUILD, require, fixture_f32, fixture_i32
from checks.native_tests.py2mojo_fixture_words import fixture_f64
from sequence.exec import Exec, HostExec
from sequence.exec_device import DeviceExec
from sequence.mlp_progress import MLP_PROGRESS_WORDS
from sequence.ops_impl import mlp_fit_impl

comptime MLP_DIR = "src/checks/native_tests/fixtures/xseq_mlp_sklearn/"
comptime MLP_N = 200
comptime MLP_D = 5
comptime MLP_MAX_ITER = 15
comptime MLP_UNITS = 3


def run_mlp[E: Exec](mut ex: E, unit: Int) raises:
    var label = String("MLPRegressor adam") if unit == 0 else String("MLPClassifier sgd")
    var x = fixture_f32(MLP_DIR + "x.f32", MLP_N * MLP_D)
    var yr = fixture_f32(MLP_DIR + "yr.f32", MLP_N)
    var y3 = fixture_i32(MLP_DIR + "y3.i32", MLP_N)
    var count = 89 if unit == 0 else 57  # 5*8+8 + 8*4+4 + 4*1+1; 5*6+6 + 6*3+3
    var params = fixture_f32(MLP_DIR + "init" + String(unit) + ".f32", count)
    var curve = List[Float32](length=MLP_MAX_ITER, fill=0)
    var ip: List[Int]
    if unit == 0:
        ip = [MLP_N, MLP_D, 1, 2, 0, 0, 0, 0, 1, 50, MLP_MAX_ITER, 0, 0, 10, 2, 8, 4]
    else:
        ip = [MLP_N, MLP_D, 3, 3, 4, 2, 1, 0, 1, 50, MLP_MAX_ITER, 0, 0, 10, 1, 6, 1]
    var fp: List[Float64] = [1e-3, 0.9, 0.999, 1e-8, 0.9, 0.5, 1e-4, 1e-4]
    var target = Int(yr.unsafe_ptr()) if unit == 0 else Int(y3.unsafe_ptr())
    var addrs: List[Int] = [Int(x.unsafe_ptr()), target, Int(params.unsafe_ptr()), Int(curve.unsafe_ptr())]
    var n_iter = mlp_fit_impl(ex, addrs, ip, fp)
    var want = fixture_f64(MLP_DIR + "curve" + String(unit) + ".f64", MLP_MAX_ITER)
    require(n_iter == MLP_MAX_ITER, label + ": " + String(n_iter) + " epochs, scikit-learn ran " + String(MLP_MAX_ITER))
    for i in range(MLP_MAX_ITER):  # small-loop(oracle: one loss curve)
        var got = Float64(curve[i])
        require(not isnan(got) and abs(got - want[i]) <= 1e-5 + 1e-4 * abs(want[i]),
                label + ": loss of epoch " + String(i) + " is " + String(curve[i]) + ", scikit-learn " + String(want[i]))
    _ = x^
    _ = yr^
    _ = y3^
    _ = params^
    _ = curve^


@fieldwise_init
struct _Early(Movable):
    """One small fit's words back: the parameters, the Adam moments, the progress words, the scores, the epochs run."""
    var params: List[Float32]
    var moments: List[Float32]
    var progress: List[Int64]
    var scores: List[Float64]
    var n_iter: Int


def _fit_small[E: Exec](mut ex: E, x: List[Float32], y: List[Float32], n_val: Int, max_iter: Int,
                        patience: Int) raises -> _Early:
    """A 1-1-1 identity network (w1, b1, w2, b2) trained by Adam on one batch of the first len(x) - n_val rows, the
    optimizer checkpoint kept; n_val > 0: early stopping on the last n_val rows (their order words given here)."""
    var n = len(x)
    var params: List[Float32] = [0.5, 0.25, 0.5, 0.25]
    var moments = List[Float32](length=8, fill=0)
    var progress = List[Int64](length=MLP_PROGRESS_WORDS, fill=Int64(0))
    var curve = List[Float32](length=max_iter, fill=0)
    var scores = List[Float64](length=max_iter, fill=0)
    var order = List[Float32](length=n, fill=0)
    for i in range(n):  # small-loop(four rows)
        order[i] = Float32(i)
    var ip: List[Int] = [n, 1, 1, 0, 0, 0, 0, 0, 0, n - n_val, max_iter, 0, 0, patience, 1, 1]
    var fp: List[Float64] = [1e-2, 0.9, 0.999, 1e-8, 0.9, 0.5, 0.0, 0.0]
    var addrs: List[Int] = [Int(x.unsafe_ptr()), Int(y.unsafe_ptr()), Int(params.unsafe_ptr()),
                            Int(curve.unsafe_ptr()), 0, Int(progress.unsafe_ptr()), 0, Int(moments.unsafe_ptr()), 0, 0]
    if n_val > 0:
        ip.append(0)
        ip.append(n_val)
        addrs.append(Int(order.unsafe_ptr()))
        addrs.append(Int(scores.unsafe_ptr()))
    var n_iter = mlp_fit_impl(ex, addrs, ip, fp)
    _ = len(curve)  # the words the fit read and wrote through their addresses
    _ = len(order)
    _ = len(x)
    _ = len(y)
    _ = len(params)
    _ = len(moments)
    _ = len(progress)
    _ = len(scores)
    return _Early(params^, moments^, progress^, scores^, n_iter)


def run_early[E: Exec](mut ex: E) raises:
    """Early stopping (lane w698c), from scikit-learn's `_fit_stochastic` rules, no reference numbers of ours:
    (a) one epoch is the best epoch, so an early-stopped fit of 2 + 2 rows IS the plain fit of the two training rows:
        the same parameters, moments and counters, word for word; its score is R^2 of the held-out rows, computed here
        in float64 from those parameters;
    (b) every x is 0, the training targets are above every prediction and the held-out ones below, so each Adam step
        raises the prediction and lowers the held-out R^2: epoch 1 is the best, epochs 2, 3, 4 count 1, 2, 3, past
        n_iter_no_change = 2: four epochs run, the parameters are the one-epoch fit's and the optimizer's words the
        four-epoch fit's (its best weights are restored, its optimizer is not)."""
    var x: List[Float32] = [1.0, -1.0, 0.5, 2.0]
    var y: List[Float32] = [3.0, -2.0, 1.0, 4.0]
    var x2: List[Float32] = [1.0, -1.0]
    var y2: List[Float32] = [3.0, -2.0]
    var early = _fit_small(ex, x, y, 2, 1, 10)
    var plain = _fit_small(ex, x2, y2, 0, 1, 10)
    for i in range(4):  # small-loop(the four parameters)
        require(early.params[i] == plain.params[i], "early stopping, one epoch: parameter " + String(i))
    for i in range(8):  # small-loop(the eight moments)
        require(early.moments[i] == plain.moments[i], "early stopping, one epoch: moment " + String(i))
        require(plain.moments[i] != 0, "the plain fit's moment " + String(i) + " is 0")
    for i in range(MLP_PROGRESS_WORDS):  # small-loop(the nine progress words)
        require(early.progress[i] == plain.progress[i], "early stopping, one epoch: progress word " + String(i))
    var num = Float64(0)
    for i in range(2, 4):  # small-loop(the two held-out rows)
        var hidden = Float64(early.params[0]) * Float64(x[i]) + Float64(early.params[1])
        var p = Float64(early.params[2]) * hidden + Float64(early.params[3])
        num += (Float64(y[i]) - p) * (Float64(y[i]) - p)
    # the held-out targets 1 and 4: mean 2.5, squared deviations 2.25 + 2.25
    require(abs(early.scores[0] - (1.0 - num / 4.5)) <= 1e-5, "the held-out R^2 is " + String(early.scores[0])
            + ", by hand " + String(1.0 - num / 4.5))
    var x0: List[Float32] = [0.0, 0.0, 0.0, 0.0]
    var y0: List[Float32] = [10.0, 12.0, -10.0, -12.0]
    var x02: List[Float32] = [0.0, 0.0]
    var y02: List[Float32] = [10.0, 12.0]
    var worse = _fit_small(ex, x0, y0, 2, 20, 2)
    var one = _fit_small(ex, x02, y02, 0, 1, 10)
    var four = _fit_small(ex, x02, y02, 0, 4, 10)
    require(worse.n_iter == 4, "early stopping ran " + String(worse.n_iter) + " epochs, by hand 4")
    for e in range(1, 4):  # small-loop(the epochs)
        require(worse.scores[e] < worse.scores[e - 1], "the held-out R^2 of epoch " + String(e + 1) + " did not fall")
    for i in range(4):  # small-loop(the four parameters)
        require(worse.params[i] == one.params[i], "the best epoch's parameter " + String(i) + " is not restored")
    for i in range(8):  # small-loop(the eight moments)
        require(worse.moments[i] == four.moments[i], "the last epoch's moment " + String(i) + " is not kept")
    require(worse.progress[0] == 4 and worse.progress[1] == 8, "the checkpoint counts 4 epochs of 2 training rows")


def _host_unit(unit: Int) raises:
    var ex = HostExec()
    if unit == 2:
        run_early(ex)
    else:
        run_mlp(ex, unit)


def test_host_against_sklearn() raises:
    comptime if CPU_COLUMN_BUILD:
        check_cases("xseq_mlp_fit host", MLP_UNITS, _host_unit)


# The device column: the two fits in order on one DeviceExec (one device, one queue).
def test_device_against_sklearn() raises:
    comptime if not CPU_COLUMN_BUILD:
        var ex = DeviceExec()
        var failed = String("")
        for unit in range(MLP_UNITS):  # driver-loop: over the fits on the one device
            try:
                if unit == 2:
                    run_early(ex)
                else:
                    run_mlp(ex, unit)
            except problem:
                failed += "\n      xseq_mlp_fit device row " + String(unit) + ": " + String(problem)
        if failed.byte_length() > 0:
            raise Error("xseq_mlp_fit device: cases failed" + failed)


def main() raises:
    # A two-column file names its tests (discovery elaborates the device helpers in the host build).
    var suite = TestSuite()
    comptime if CPU_COLUMN_BUILD:
        suite.test[test_host_against_sklearn]()
    else:
        suite.test[test_device_against_sklearn]()
    suite^.run()
