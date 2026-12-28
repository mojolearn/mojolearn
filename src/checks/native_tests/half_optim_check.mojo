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
Fault arms: sequence/sabotage/w1065_half_kept_wide.patch (rmsprop), w1065_half_state_lost.patch (momentum)."""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.member_dtypes import MEMBER_F32, MEMBER_F16, MEMBER_BF16
from sequence.half_optim import HalfOptim, half_optim_open, half_optim_step, half_optim_down
from sequence.ops import OPT_SGD, OPT_RMSPROP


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


def main() raises:
    var suite = TestSuite()
    suite.test[test_sgd]()
    suite.test[test_sgd_maximize]()
    suite.test[test_sgd_momentum]()
    suite.test[test_rmsprop_rounds_each_operation]()
    suite^.run()
