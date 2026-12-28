# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# fast-check: compile only: its device words must be the host column's, bit for bit
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FULL BATCH OF solver='lbfgs' IN ROW BLOCKS (sequence/mlp_lbfgs.mojo `FullBatch`, `lbfgs_row_block`).

  the loss and the gradient by hand    160 rows in blocks of 64, 64 and 32, and the same rows as one block, in the
                                       float32, the int8 and the binary64 form: the numbers are worked out in
                                       `_line_case` (unweighted and weighted, with the L2 term, which must count once)
  the classes by hand                  three classes whose codes are expanded a block at a time (`_classes_case`)
  the blocks' order                    a sum whose answer the order of the blocks decides (`_order_case`)
  a weight that is not finite          an 'lbfgs' fit that ends with one is refused, in both widths
  the block rule                       the rows of a block for a wide network, for the same in binary64 and for a small one
  a device is the host                 on a GPU column every word above is the host executor's, bit for bit

Small fixtures: some thousands of scalar steps on the host, some tens of launches on a device. No file. This file holds no
kernel; a two-column file names its tests."""
from std.math import inf
from std.testing import TestSuite
from autograd.tape import Tape
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, require
from sequence.act_values import ACT_IDENTITY, ACT_SOFTMAX
from sequence.exec import Exec, HostExec
from sequence.exec_device import DeviceExec
from sequence.mlp import LOSS_LOG, LOSS_SQUARED
from sequence.mlp_f64_step import MLPStepF64
from sequence.mlp_fit import HomeReals, MLPNet, MLPStep, MLPStepF32, load_reals
from sequence.mlp_lbfgs import FullBatch, lbfgs_row_block
from sequence.operand_mlp_step import MLPStepOperands
from sequence.ops import FP
from sequence.ops_impl import mlp_fit_impl_step

#: the word of 'int8' in the formats' one table (core/operand_formats.mojo)
comptime OPERAND_FORMAT_INT8 = 5


def _held(label: String, got: List[Float64], want: List[Float64]) raises:
    """Every word within 4e-6: the sums' terms are whole numbers and exact, and what is left is a handful of quotients and
    products of numbers under 10, each rounded to at most half of float32's unit there, 4.8e-7."""
    require(len(got) == len(want), label + ": the number of words")
    for k in range(len(want)):  # small-loop(the words of one case)
        require(abs(got[k] - want[k]) <= 4e-6,
                label + ", word " + String(k) + ": " + String(got[k]) + " for " + String(want[k]))


def _evaluate[E: Exec, S: MLPStep](
    mut ex: E, mut step: S, net: MLPNet, mut x: List[Float32], y: FP, rows: Int, loss_kind: Int,
    alpha: Float64, y_codes: Int, weights: Optional[FP], mut theta: List[Float32], most: Int,
) raises -> List[Float64]:
    """[the loss, the gradient] of the full batch at `theta`, `most` rows a block."""
    var p = net.n_params()
    comptime if S.WIDE:
        var reals: List[Float64] = [0.001, 0.9, 0.999, 1e-8, 0.0, 0.5, alpha, 0.0]
        step.wide_reals(reals)
    var xs = load_reals(ex, step, x.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), rows, False)
    var at = load_reals(ex, step, theta.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), p, False)
    var gradient = ex.alloc(p * S.WORDS)
    var loss = ex.alloc(S.WORDS)
    var batch = FullBatch(ex, step, net, xs, y, rows, loss_kind, Float32(alpha), y_codes, weights, most)
    var tape = Tape()
    batch.evaluate(ex, step, tape, net, at, gradient, loss)
    ex.sync()
    var home = HomeReals(1)
    home.read[S.WIDE](ex, loss)
    var words: List[Float64] = [home.values[0]]
    var slopes = HomeReals(p)
    slopes.read[S.WIDE](ex, gradient)
    for k in range(p):  # small-loop(the parameters of a fixture)
        words.append(slopes.values[k])
    tape.release(ex)
    _ = len(x)  # read through their addresses above
    _ = len(theta)
    return words^


def _line_case[E: Exec, S: MLPStep](mut ex: E, mut step: S, weighted: Bool, most: Int) raises -> List[Float64]:
    """One weight 1 and one intercept 1 (no hidden layer, identity output, squared loss, alpha 16) on 160 rows x = 1, so
    every prediction is 2. The targets are 0 on rows 0 .. 63, 4 on 64 .. 127 and 8 on 128 .. 159: the residuals are 2, -2
    and -6. UNWEIGHTED: the intercept's slope is (64 2 - 64 2 - 32 6) / 160 = -1.2, the weight's that plus
    alpha w / 160 = 0.1: -1.1; the loss is (64 4 + 64 4 + 32 36) / 160 / 2 + 16 / 2 / 160 = 5.2 + 0.05 = 5.25.
    WEIGHTED by 1, 2 and 4 on the three parts (the sum 64 + 128 + 128 = 320): the slope is
    (64 2 - 128 2 - 128 6) / 320 = -2.8, the weight's -2.8 + 16 / 320 = -2.75, the loss
    (64 4 + 128 4 + 128 36) / 320 / 2 + 8 / 320 = 8.4 + 0.025 = 8.425. Every operand here is one or two tensors of
    whole numbers of at most three bits, so the int8 form rounds nothing."""
    var sizes: List[Int] = [1, 1]
    var net = MLPNet(sizes^, ACT_IDENTITY, ACT_IDENTITY)
    var x = List[Float32](length=160, fill=Float32(1.0))
    var y = List[Float32](length=160, fill=Float32(0.0))
    var w = List[Float32](length=160, fill=Float32(1.0))
    for r in range(64, 160):  # small-loop(a fixture)
        y[r] = Float32(4.0) if r < 128 else Float32(8.0)
        w[r] = Float32(2.0) if r < 128 else Float32(4.0)
    var theta: List[Float32] = [1.0, 1.0]
    var weights = Optional[FP](None)
    if weighted:
        weights = Optional[FP](w.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]())
    var targets = y.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var words = _evaluate(ex, step, net, x, targets, 160, LOSS_SQUARED, 16.0, 0, weights, theta, most)
    _ = len(y)  # read through their addresses above
    _ = len(w)
    return words^


def _classes_case[E: Exec, S: MLPStep](mut ex: E, mut step: S, most: Int) raises -> List[Float64]:
    """Three classes, weights and intercepts 0 (alpha 0), x = 1 on 160 rows: every probability is 1/3. The int32 codes
    are 0 on 64 rows, 1 on 64 and 2 on 32, so the slope of class k's intercept, and of its weight, is 1/3 less its share
    0.4, 0.4, 0.2: -1/15, -1/15, 2/15; the loss is log 3."""
    var sizes: List[Int] = [1, 3]
    var net = MLPNet(sizes^, ACT_IDENTITY, ACT_SOFTMAX)
    var x = List[Float32](length=160, fill=Float32(1.0))
    var codes = List[Int32](length=160, fill=Int32(0))
    for r in range(64, 160):  # small-loop(a fixture)
        codes[r] = Int32(1) if r < 128 else Int32(2)
    var theta = List[Float32](length=6, fill=Float32(0.0))
    var targets = codes.unsafe_ptr().unsafe_bitcast[Float32]().unsafe_origin_cast[MutUntrackedOrigin]()
    var words = _evaluate(ex, step, net, x, targets, 160, LOSS_LOG, 0.0, 1, Optional[FP](None), theta, most)
    _ = len(codes)  # read through its address above
    return words^


def _order_case[E: Exec, S: MLPStep](mut ex: E, mut step: S, big: Float32) raises -> Float64:
    """The intercept's slope of 256 rows x = 1 in four blocks of 64, at weight 0 and intercept 0 (alpha 0): a block's share
    of the rows is 1/4. The targets are -4 T on the first block (T = big), -4 on the second and the third and 0 on the
    last, so the blocks' slopes are 4 T, 4, 4 and 0, exact, and what is added is T, 1, 1, 0. T is 2^p of a word of p
    significant bits, whose neighbour above is T + 2: ASCENDING, T + 1 is a tie that goes to the even T, twice: T.
    From the last block to the first it is 0 + 1 + 1 + T = T + 2, exact. So the order is the answer."""
    var sizes: List[Int] = [1, 1]
    var net = MLPNet(sizes^, ACT_IDENTITY, ACT_IDENTITY)
    var x = List[Float32](length=256, fill=Float32(1.0))
    var y = List[Float32](length=256, fill=Float32(0.0))
    for r in range(192):  # small-loop(a fixture)
        y[r] = Float32(-4.0) * big if r < 64 else Float32(-4.0)
    var theta: List[Float32] = [0.0, 0.0]
    var targets = y.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var words = _evaluate(ex, step, net, x, targets, 256, LOSS_SQUARED, 0.0, 0, Optional[FP](None), theta, 64)
    _ = len(y)  # read through its address above
    return words[2]


def _refused_words(params_at: Int, wide: Bool) raises -> String:
    """solver='lbfgs' from the two parameters at `params_at` (float32, or `wide` float64 words) on one row x = 1, y = 1:
    the refusal's words, or none. The request: sequence/ops_impl.mojo `mlp_fit_impl_step`, THE EXTENDED REQUEST."""
    var x: List[Float32] = [1.0]
    var y: List[Float32] = [1.0]
    var curve: List[Float64] = [0.0, 0.0]
    var ip: List[Int] = [1, 1, 1, 0, 0, 0, 2, 0, 0, 1, 2, 0, 0, 10, 0, 0, 0, 10]
    var fp: List[Float64] = [0.001, 0.9, 0.999, 1e-8, 0.0, 0.5, 0.0, 1e-4]
    var addrs: List[Int] = [Int(x.unsafe_ptr()), Int(y.unsafe_ptr()), params_at, Int(curve.unsafe_ptr()), 0, 0, 0, 0, 0, 0,
                            0, 0, 0]
    var words = String("")
    var host = HostExec()
    try:
        if wide:
            var step = MLPStepF64()
            _ = mlp_fit_impl_step(host, step, addrs, ip, fp)
        else:
            var step = MLPStepF32()
            _ = mlp_fit_impl_step(host, step, addrs, ip, fp)
    except problem:
        words = String(problem)
    _ = len(x)  # read and written through their addresses above
    _ = len(y)
    _ = len(curve)
    return words^


def _hold_the_form[E: Exec, //, S: MLPStep & Defaultable & Deinitable](mut ex: E, form: String) raises:
    """Every case of the form S, in three blocks and in one."""
    for turn in range(2):  # small-loop(the two cuts)
        var most = 64 if turn == 0 else 160
        var label = form + (", three blocks" if turn == 0 else ", one block")
        var plain_step = S()
        var plain: List[Float64] = [5.25, -1.1, -1.2]
        _held(label + ", unweighted", _line_case(ex, plain_step, False, most), plain)
        var weighted_step = S()
        var weighted: List[Float64] = [8.425, -2.75, -2.8]
        _held(label + ", weighted", _line_case(ex, weighted_step, True, most), weighted)


def _hold_the_classes[E: Exec, //, S: MLPStep & Defaultable & Deinitable](mut ex: E, form: String) raises:
    for turn in range(2):  # small-loop(the two cuts)
        var step = S()
        var want: List[Float64] = [1.0986122886681098, -1.0 / 15.0, -1.0 / 15.0, 2.0 / 15.0, -1.0 / 15.0, -1.0 / 15.0,
                                   2.0 / 15.0]
        _held(form + (", three blocks" if turn == 0 else ", one block") + ", classes",
              _classes_case(ex, step, 64 if turn == 0 else 160), want)


def test_by_hand() raises:
    var host = HostExec()
    var f32 = MLPStepF32()
    var plain: List[Float64] = [5.25, -1.1, -1.2]
    var weighted: List[Float64] = [8.425, -2.75, -2.8]
    _held("float32, three blocks, unweighted", _line_case(host, f32, False, 64), plain)
    _held("float32, one block, unweighted", _line_case(host, f32, False, 160), plain)
    _held("float32, three blocks, weighted", _line_case(host, f32, True, 64), weighted)
    _held("float32, one block, weighted", _line_case(host, f32, True, 160), weighted)
    var want: List[Float64] = [1.0986122886681098, -1.0 / 15.0, -1.0 / 15.0, 2.0 / 15.0, -1.0 / 15.0, -1.0 / 15.0,
                               2.0 / 15.0]
    _held("float32, three blocks, classes", _classes_case(host, f32, 64), want)
    _held("float32, one block, classes", _classes_case(host, f32, 160), want)
    _hold_the_form[MLPStepOperands[OPERAND_FORMAT_INT8]](host, "int8")
    _hold_the_form[MLPStepF64](host, "float64")
    _hold_the_classes[MLPStepF64](host, "float64")


def test_block_order() raises:
    # 2^24 in float32 words (24 significant bits), 2^53 in binary64 ones; -4 times either is a float32
    var host = HostExec()
    var f32 = MLPStepF32()
    var narrow = _order_case(host, f32, Float32(16777216.0))
    require(narrow == 16777216.0, "float32: the blocks' slopes are added in ascending order: " + String(narrow))
    var int8 = MLPStepOperands[OPERAND_FORMAT_INT8]()
    var packed = _order_case(host, int8, Float32(16777216.0))
    require(packed == 16777216.0, "int8: the blocks' slopes are added in ascending order: " + String(packed))
    var f64 = MLPStepF64()
    var wide = _order_case(host, f64, Float32(9007199254740992.0))
    require(wide == 9007199254740992.0, "float64: the blocks' slopes are added in ascending order: " + String(wide))


def test_nonfinite_refused() raises:
    """A fit that ends with a weight that is not finite is refused in scikit-learn's words: 'lbfgs' takes no step from a
    start whose loss is not a number, so it ends with the infinite weight it was given."""
    var narrow: List[Float32] = [inf[DType.float32](), 0.0]
    var said = _refused_words(Int(narrow.unsafe_ptr()), False)
    require("Solver produced non-finite parameter weights." in said, "float32 'lbfgs': " + said)
    var wide: List[Float64] = [inf[DType.float64](), 0.0]
    said = _refused_words(Int(wide.unsafe_ptr()), True)
    require("Solver produced non-finite parameter weights." in said, "float64 'lbfgs': " + said)
    var good: List[Float32] = [0.25, 0.5]
    said = _refused_words(Int(good.unsafe_ptr()), False)
    require(said.byte_length() == 0, "a finite 'lbfgs' fit is served: " + said)
    _ = len(narrow)  # read and written through their addresses above
    _ = len(wide)
    _ = len(good)


def test_block_rule() raises:
    # 1000 + 4096 + 4096 + 10 = 9202 elements a row, held twice (activations and gradients): 2^30 bytes hold 14585 rows of
    # float32 words, so the block is 8192; in binary64 7292, so 4096
    var wide: List[Int] = [1000, 4096, 4096, 10]
    var wide_net = MLPNet(wide^, ACT_IDENTITY, ACT_IDENTITY)
    require(lbfgs_row_block(wide_net, 1) == 8192, "a wide network's block is 8192 rows")
    require(lbfgs_row_block(wide_net, 2) == 4096, "a wide network's binary64 block is 4096 rows")
    var small: List[Int] = [10, 100, 1]
    var small_net = MLPNet(small^, ACT_IDENTITY, ACT_IDENTITY)
    require(lbfgs_row_block(small_net, 1) == 65536, "a small network's block is the most every format sums exactly")


def _same(label: String, got: List[Float64], want: List[Float64]) raises:
    for k in range(len(want)):  # small-loop(the words of one case)
        require(got[k] == want[k], label + ", word " + String(k) + ": " + String(got[k]) + " on the device, "
                + String(want[k]) + " on the host")


def test_device_is_the_host() raises:
    comptime if not CPU_COLUMN_BUILD:
        var host = HostExec()
        var device = DeviceExec()
        for turn in range(2):  # small-loop(unweighted, weighted)
            var a = MLPStepF32()
            var b = MLPStepF32()
            _same("float32", _line_case(device, a, turn == 1, 64), _line_case(host, b, turn == 1, 64))
            var c = MLPStepOperands[OPERAND_FORMAT_INT8]()
            var d = MLPStepOperands[OPERAND_FORMAT_INT8]()
            _same("int8", _line_case(device, c, turn == 1, 64), _line_case(host, d, turn == 1, 64))
            var e = MLPStepF64()
            var f = MLPStepF64()
            _same("float64", _line_case(device, e, turn == 1, 64), _line_case(host, f, turn == 1, 64))
        var g = MLPStepF32()
        var h = MLPStepF32()
        var i = MLPStepF32()
        require(_order_case(device, i, Float32(16777216.0)) == 16777216.0, "float32: the blocks' order on the device")
        var j = MLPStepF64()
        require(_order_case(device, j, Float32(9007199254740992.0)) == 9007199254740992.0,
                "float64: the blocks' order on the device")
        _same("float32, classes",_classes_case(device, g, 64), _classes_case(host, h, 64))


def main() raises:
    # A two-column file names its tests (discovery elaborates the device helpers in the host build).
    var suite = TestSuite()
    suite.test[test_by_hand]()
    suite.test[test_block_order]()
    suite.test[test_nonfinite_refused]()
    suite.test[test_block_rule]()
    comptime if not CPU_COLUMN_BUILD:
        suite.test[test_device_is_the_host]()
    suite^.run()
