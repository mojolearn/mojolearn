# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The standalone optimizers over float16 and bfloat16 parameters (lane w1065, sequence/half_optim.mojo), on the column
the driver is built for. Every value is worked by hand from torch.optim's single-tensor formulas:

  sgd        w = 1, g = 0.5, lr 0.5: 0.75, in bfloat16 (0x3F40), float16 (0x3A00) and float32 side by side in one
             group; maximize gives 1.25 (0x3FA0, 0x3D00).
  momentum   0.5, the same gradient twice: buffers 0.5 and 0.75, w = 0.75 then 0.75 - 0.375 = 0.375. The state then
             read into the host's float32 words is 0.75 for every tensor.
  rmsprop    alpha 0.75, eps 0, lr 0.25, g = 2 twice, bfloat16 w = 1: the average is 1, w = 0.5; then the average is
             1.75, whose root 1.3228757 is 1.3203125 in bfloat16 (169 / 128), and w = 0.5 - 0.25 * 2 / 1.3203125 =
             0.1213018, which is 0.12109375 (248 / 2048: 0x3DF8). Rounding only the last result gives 250 / 2048.
Fault arms: sequence/sabotage/w1065_half_kept_wide.patch (rmsprop), w1065_half_state_lost.patch (momentum),
w1065_half_nan_word.patch (the NaN)."""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.member_dtypes import MEMBER_F32, MEMBER_F16, MEMBER_BF16
from core.nan_canon import NAN_CANON_ON
from sequence.half_adafactor import (
    half_adafactor_open, half_adafactor_step, half_adafactor_down, half_lamb_open, half_lamb_begin, half_lamb_cell,
    half_lamb_norms, half_lamb_clip, half_lamb_step,
)
from sequence.half_optim import HalfOptim, half_optim_open, half_optim_step, half_optim_down
from sequence.ops import OPT_ADAM, OPT_SGD, OPT_RMSPROP


def _three(mut h: HalfOptim, mut b: List[UInt16], mut f: List[UInt16], mut w: List[Float32], mut gb: List[UInt16],
           mut gf: List[UInt16], mut gw: List[Float32]) raises:
    """One group of a bfloat16, a float16 and a float32 tensor of one value each."""
    h.p_addr = [Int(b.unsafe_ptr()), Int(f.unsafe_ptr()), Int(w.unsafe_ptr())]
    h.g_addr = [Int(gb.unsafe_ptr()), Int(gf.unsafe_ptr()), Int(gw.unsafe_ptr())]
    h.now = [MEMBER_BF16, MEMBER_F16, MEMBER_F32]
    var sizes: List[Int] = [1, 1, 1]
    half_optim_open(h, sizes, 1)


def _sgd(momentum: Float64, maximize: Bool, steps: Int, bf: UInt16, half: UInt16, word: Float32) raises:
    var b: List[UInt16] = [0x3F80]
    var f: List[UInt16] = [0x3C00]
    var w: List[Float32] = [1.0]
    var gb: List[UInt16] = [0x3F00]
    var gf: List[UInt16] = [0x3800]
    var gw: List[Float32] = [0.5]
    var h = HalfOptim()
    _three(h, b, f, w, gb, gf, gw)
    var m = List[Float32](length=3, fill=Float32(0))
    var state: List[Int] = [Int(m.unsafe_ptr())]
    for t in range(1, steps + 1):  # small-loop(one or two steps)
        var started = List[Int32](length=3, fill=Int32(0 if t == 1 else 1))
        half_optim_step(h, OPT_SGD, 0.5, momentum, 0.0, 0.0, 0.0, 0.0, 0, maximize, t, started, state)
    require(b[0] == bf, "bfloat16 " + String(b[0]))
    require(f[0] == half, "float16 " + String(f[0]))
    require(w[0] == word, "float32 " + String(w[0]))
    require(gb[0] == 0x3F00 and gf[0] == 0x3800 and gw[0] == Float32(0.5), "a gradient was written")
    if momentum != 0.0:
        half_optim_down(h, state)
        for i in range(3):  # small-loop(three tensors)
            require(m[i] == Float32(0.75), "momentum " + String(i) + ": " + String(m[i]))
    _ = len(gb) + len(gf) + len(gw) + len(b) + len(f) + len(w) + len(m)


def test_sgd() raises:
    _sgd(0.0, False, 1, 0x3F40, 0x3A00, 0.75)


def test_sgd_maximize() raises:
    _sgd(0.0, True, 1, 0x3FA0, 0x3D00, 1.25)


def test_sgd_momentum() raises:
    _sgd(0.5, False, 2, 0x3EC0, 0x3600, 0.375)


def test_rmsprop_rounds_each_operation() raises:
    var b: List[UInt16] = [0x3F80]
    var g: List[UInt16] = [0x4000]
    var h = HalfOptim()
    h.p_addr = [Int(b.unsafe_ptr())]
    h.g_addr = [Int(g.unsafe_ptr())]
    h.now = [MEMBER_BF16]
    var sizes: List[Int] = [1]
    half_optim_open(h, sizes, 3)
    var s = List[Float32](length=3, fill=Float32(0))
    var at = Int(s.unsafe_ptr())
    var state: List[Int] = [at, at + 4, at + 8]
    var none = List[Int32]()
    half_optim_step(h, OPT_RMSPROP, 0.25, 0.0, 0.75, 0.0, 0.0, 0.0, 0, False, 1, none, state)
    require(b[0] == 0x3F00, "rmsprop's first step " + String(b[0]))
    half_optim_step(h, OPT_RMSPROP, 0.25, 0.0, 0.75, 0.0, 0.0, 0.0, 0, False, 2, none, state)
    require(b[0] == 0x3DF8, "rmsprop's second step " + String(b[0]))
    _ = len(b) + len(g) + len(s)


def test_adafactor() raises:
    # one group: a bfloat16 2 x 2 matrix, a float16 vector of one value and a float32 one, lr 0.25, eps (None, 1e-3), d 1.
    # Step 1: t^-0.8 = 1, so every factor is this gradient's; rho = min(0.25, 1).
    # THE MATRIX, ones with the identity as gradient: ||p|| / 2 = 1, alpha 0.25; the rows' and columns' factors are 1 / 2,
    # their mean 1 / 2, the estimate 0.25 / 0.5 = 0.5; its rsqrt 1.4142136 is 181 / 128 in bfloat16; the update's norm
    # sqrt(2 (181 / 128)^2) = 1.99979 is 2 there, over 2 no clip; 1 - 0.25 x 181 / 128 = 165.5 / 256, a tie to the even
    # 166 / 256 (0x3F26). Off the diagonal the update is 0.
    # FLOAT16: 1 with the gradient 2^-14: its square 2^-28 is 0 in float16, the floor eps^2 = 2^-20, the update 2^10 2^-14 =
    # 1 / 16, 1 - 1 / 64 (0x3BE0). FLOAT32: 1 with the gradient 2: the variance 4, the update 1, 0.75.
    # Step 2 of the float32 value: its RMS 0.75 x 0.25, the variance still 4: 0.75 - 0.1875 = 0.5625.
    var b: List[UInt16] = [0x3F80, 0x3F80, 0x3F80, 0x3F80]
    var gb: List[UInt16] = [0x3F80, 0, 0, 0x3F80]
    var f: List[UInt16] = [0x3C00]
    var gf: List[UInt16] = [0x0400]
    var w: List[Float32] = [1.0]
    var gw: List[Float32] = [2.0]
    var h = HalfOptim()
    h.p_addr = [Int(b.unsafe_ptr()), Int(f.unsafe_ptr()), Int(w.unsafe_ptr())]
    h.g_addr = [Int(gb.unsafe_ptr()), Int(gf.unsafe_ptr()), Int(gw.unsafe_ptr())]
    h.now = [MEMBER_BF16, MEMBER_F16, MEMBER_F32]
    var sizes: List[Int] = [4, 1, 1]
    var rows: List[Int] = [2, 1, 1]
    var columns: List[Int] = [2, 0, 0]
    half_adafactor_open(h, sizes, columns)
    var s = List[Float32](length=6, fill=Float32(0))  # the matrix's rows and columns, then the two variances
    var at = Int(s.unsafe_ptr())
    var state: List[Int] = [at, at + 8, at + 16, 0, at + 20, 0]
    half_adafactor_step(h, 0.25, -0.8, 1.1920928955078125e-7, True, 1e-3, 1.0, 0.0, False, 1, rows, columns, state)
    require(b[0] == 0x3F26 and b[3] == 0x3F26, "adafactor's bfloat16 diagonal " + String(b[0]) + " " + String(b[3]))
    require(b[1] == 0x3F80 and b[2] == 0x3F80, "adafactor moved a value whose gradient is 0")
    require(f[0] == 0x3BE0, "adafactor's float16 value " + String(f[0]))
    require(w[0] == Float32(0.75), "adafactor's float32 value " + String(w[0]))
    half_adafactor_down(h, state, rows, columns)
    for i in range(4):  # small-loop(the matrix's four factor words)
        require(s[i] == Float32(0.5), "adafactor's factor " + String(i) + ": " + String(s[i]))
    require(s[4] == Float32(0) and s[5] == Float32(4), "adafactor's variances " + String(s[4]) + " " + String(s[5]))
    half_adafactor_step(h, 0.25, -0.8, 1.1920928955078125e-7, True, 1e-3, 1.0, 0.0, False, 2, rows, columns, state)
    require(w[0] == Float32(0.5625), "adafactor's second float32 step " + String(w[0]))
    half_adafactor_down(h, state, rows, columns)
    require(s[5] == Float32(4), "adafactor's variance was lost between two steps: " + String(s[5]))
    _ = len(b) + len(gb) + len(f) + len(gf) + len(w) + len(gw) + len(s)


def _lamb(clip: Bool, start: Float32, half_start: UInt16, half_g: UInt16, g: Float32, half: UInt16, word: Float32) raises:
    """One LAMB step (lr 0.5, betas 0.5 and 0.5, eps 1, no weight decay) of a float16 and a float32 value in one group."""
    var f: List[UInt16] = [half_start]
    var w: List[Float32] = [start]
    var gf: List[UInt16] = [half_g]
    var gw: List[Float32] = [g]
    var h = HalfOptim()
    h.p_addr = [Int(f.unsafe_ptr()), Int(w.unsafe_ptr())]
    h.g_addr = [Int(gf.unsafe_ptr()), Int(gw.unsafe_ptr())]
    h.now = [MEMBER_F16, MEMBER_F32]
    var sizes: List[Int] = [1, 1]
    half_lamb_open(h, sizes)
    var s = List[Float32](length=4, fill=Float32(0))  # the first moments, then the second
    var at = Int(s.unsafe_ptr())
    var state: List[Int] = [at, at + 8, 0]
    half_lamb_begin(h, state)
    var cell = half_lamb_cell(h)
    if clip:
        half_lamb_norms(h, cell, True)
        half_lamb_clip(h, MEMBER_F32, cell, 1.0)
    half_lamb_step(h, cell, clip, 0.5, 0.5, 0.5, 1.0, 0.0, 4 | 8, 1)
    require(f[0] == half, "lamb's float16 value " + String(f[0]))
    require(abs(w[0] - word) < Float32(1e-6), "lamb's float32 value " + String(w[0]))
    require(gf[0] == half_g and gw[0] == g, "lamb wrote a gradient")
    if not clip:
        half_optim_down(h, state)
        require(s[0] == Float32(1) and s[1] == Float32(1) and s[2] == Float32(2) and s[3] == Float32(2),
                "lamb's moments " + String(s[0]) + " " + String(s[1]) + " " + String(s[2]) + " " + String(s[3]))
    _ = len(f) + len(w) + len(gf) + len(gw) + len(s)


def test_lamb() raises:
    # both values 1 with the gradient 2: m = 1, v = 2, the denominator sqrt(2) / sqrt(0.5) + 1 = 3, the update 2 / 3.
    # FLOAT16: sqrt(2) is 1448 / 1024, over 0.7071068 it is 2 there; 2 / 3 is 1365 / 2048; 1 - 1365 / 4096 = 1365.5 / 2048, a
    # tie to the even 1366 / 2048 (0x3956). FLOAT32: 2 / 3.
    _lamb(False, 1.0, 0x3C00, 0x4000, 2.0, 0x3956, 0.6666667)


def test_lamb_one_clip_over_dtypes() raises:
    # both values 2, the gradients 3 (float16) and 4 (float32): the norm of both, 5, divides both.
    # FLOAT16: 3 / 5 is 1229 / 2048, m 1229 / 4096, v 1475 / 8192, its root 1738 / 4096, over 0.7071068 it is 1229 / 2048, plus
    # 1 a tie to 1638 / 1024, the update 1537 / 4096, 2 - 1537 / 8192 = 1855.8 / 1024: 1856 / 1024 = 1.8125 (0x3F40).
    # FLOAT32: 0.8 / 1.8 = 0.4444444, 2 - 0.2222222 = 1.7777778.
    _lamb(True, 2.0, 0x4000, 0x4200, 4.0, 0x3F40, 1.7777778)


comptime _NAN_ADAFACTOR = -1
comptime _NAN_LAMB = -2


def _nan_step(opt: Int) raises:
    """One step of the optimizer `opt` (OPT_*, or the two above) of a float16 and a float32 value, both inf with the
    gradient inf, whose parameter is a NaN; `identical` gives the caller the one word of the dtype."""
    var f: List[UInt16] = [0x7C00]
    var w: List[Float32] = [bitcast[DType.float32](UInt32(0x7F800000))]
    var gf: List[UInt16] = [0x7C00]
    var gw: List[Float32] = [bitcast[DType.float32](UInt32(0x7F800000))]
    var h = HalfOptim()
    h.p_addr = [Int(f.unsafe_ptr()), Int(w.unsafe_ptr())]
    h.g_addr = [Int(gf.unsafe_ptr()), Int(gw.unsafe_ptr())]
    h.now = [MEMBER_F16, MEMBER_F32]
    var sizes: List[Int] = [1, 1]
    var m = List[Float32](length=6, fill=Float32(0))  # three buffers of the two values
    var at = Int(m.unsafe_ptr())
    var state: List[Int] = [at, at + 8, at + 16]
    if opt == _NAN_ADAFACTOR:
        var rows: List[Int] = [1, 1]
        var columns: List[Int] = [0, 0]
        var factors: List[Int] = [at, 0, at + 4, 0]
        half_adafactor_open(h, sizes, columns)
        half_adafactor_step(h, 0.25, -0.8, 1.1920928955078125e-7, True, 1e-3, 1.0, 0.0, False, 1, rows, columns, factors)
    elif opt == _NAN_LAMB:
        state[2] = 0
        half_lamb_open(h, sizes)
        half_lamb_begin(h, state)
        half_lamb_step(h, half_lamb_cell(h), False, 0.5, 0.5, 0.5, 1.0, 0.0, 4 | 8, 1)
    else:
        half_optim_open(h, sizes, 3)
        var started = List[Int32](length=2 if opt == OPT_SGD else 0, fill=0)
        half_optim_step(h, opt, 0.5, 0.0 if opt == OPT_SGD else 0.5, 0.5, 0.0, 0.0, 0.0, 0, False, 1, started, state)
    var who = "optimizer " + String(opt) + ": "
    comptime if NAN_CANON_ON:
        var word = bitcast[DType.uint32](w[0])
        require(f[0] == 0x7E00, who + "a float16 NaN is the word " + String(f[0]))
        require(word == UInt32(0x7FC00000), who + "a float32 NaN is the word " + String(word))
    else:
        require(w[0] != w[0], who + "the NaN is " + String(w[0]))
    _ = len(f) + len(w) + len(gf) + len(gw) + len(m)


def test_a_computed_nan_is_one_word() raises:
    # A NaN a processor computes is a word it chooses (0xFFC00000 on x86, 0x7FC00000 on Arm). One optimizer for each store of a
    # parameter that is a statement of its own: SGD inf - 0.5 inf; Adam and RMSprop inf / sqrt(inf); Adafactor and LAMB the
    # same quotient through their update.
    _nan_step(OPT_SGD)
    _nan_step(OPT_ADAM)
    _nan_step(OPT_RMSPROP)
    _nan_step(_NAN_ADAFACTOR)
    _nan_step(_NAN_LAMB)


def test_a_subnormal_scalar_is_zero_on_every_column() raises:
    # lr 1e-40 is a float32 subnormal: read as 0 (`identical`'s rule for every word), w = 1 stays 1. A CPU that multiplied
    # it as it is would give 1 - 1e-40 x 1e38 = 0.99 where a GPU that flushes a product's inputs gives 1.
    comptime if NAN_CANON_ON:  # (an `identical` build)
        var w: List[Float32] = [1.0]
        var g: List[Float32] = [1e38]
        var h = HalfOptim()
        h.p_addr = [Int(w.unsafe_ptr())]
        h.g_addr = [Int(g.unsafe_ptr())]
        h.now = [MEMBER_F32]
        var sizes: List[Int] = [1]
        half_optim_open(h, sizes, 1)
        var m = List[Float32](length=1, fill=Float32(0))
        var state: List[Int] = [Int(m.unsafe_ptr())]
        var started = List[Int32](length=1, fill=0)
        half_optim_step(h, OPT_SGD, 1e-40, 0.0, 0.0, 0.0, 0.0, 0.0, 0, False, 1, started, state)
        require(w[0] == Float32(1.0), "a subnormal rate moved the weight to " + String(w[0]))
        _ = len(w) + len(g) + len(m)


def main() raises:
    var suite = TestSuite()
    suite.test[test_a_subnormal_scalar_is_zero_on_every_column]()
    suite.test[test_lamb]()
    suite.test[test_lamb_one_clip_over_dtypes]()
    suite.test[test_a_computed_nan_is_one_word]()
    suite.test[test_adafactor]()
    suite.test[test_sgd]()
    suite.test[test_sgd_maximize]()
    suite.test[test_sgd_momentum]()
    suite.test[test_rmsprop_rounds_each_operation]()
    suite^.run()
