# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""The segmentation losses of lane nn-unet-2 (2026-11-28): seg_dice_loss and seg_dice_ce_loss
(autograd/nn_seg_losses.mojo), the losses of `Sequential.compile(loss="dice")` and `loss="dice_ce"`.

One test, test_nn_seg_losses, runs seven independent units across host cores (each on its own HostExec):
  - unit 0, the hand case: B 1, C 2, S 2, every logit 0 (so every softmax probability is 1/2), masks
    [[1, 0], [0, 1]] (pixel 0 class 0, pixel 1 class 1). Each class has I = 1/2, P = 1, Y = 1, so
    term = 1 - (2 * 1/2 + 1e-5) / (1 + 1 + 1e-5) = 1 / 2.00001 = 0.4999975000125 for both classes and dice
    'mean' is that number; the cross-entropy is -log(1/2) = 0.6931471805599453 at each pixel, so dice_ce
    'mean' is 1.1931446805724453. Both values are checked to 2e-7 relative, and the logits' gradient of dice to
    be the closed form of this case: with D = P + Y + e and g[c, s] = dL/dp[c, s] = -(2 y D - (2 I + e)) / D^2 / C,
    the softmax backward at p = 1/2 gives dL/dz[c, s] = (g[c, s] - g[c', s]) / 4 = -1 / (4 D) = -0.124999375 at a
    pixel of the class and +0.124999375 at a pixel of the other class.
  - units 1-6, random logits (a fixed LCG) against a float64 oracle (the MONAI definitions written out: softmax or
    sigmoid, the per-(b, c) sums, the terms, the reduction; the channel cross-entropy or the binary cross-entropy
    with logits for one class): the loss value to 3e-5 relative and every logit's gradient against central
    differences of the oracle's loss. Cases: C 3 dice mean, C 3 dice_ce mean, C 3 dice sum, C 3 dice_ce sum,
    C 1 dice mean, C 1 dice_ce mean (B 2, S 4 each).
  - one `NN_SEG <case> digest` line over the value and gradient words of each case.

Columns: the CPU column runs on HostExec. The device column runs each case on DeviceExec AND HostExec and requires
the same words.
Sabotage: autograd/checks/sabotage/coverage_nn_seg_dice_double_{cpu,gpu}.patch drop the numerator's factor 2: the
hand case and every oracle case must FAIL under it.
"""
from std.math import exp, log
from std.memory import bitcast
from std.testing import TestSuite
from std.time import perf_counter_ns
from core.host_parallel import host_parallelize
from autograd.tape import Tape, Tensor
from autograd.losses import REDUCTION_MEAN, REDUCTION_SUM
from autograd.model_blocks import ModelRules
from autograd.nn_seg_losses import seg_dice_loss, seg_dice_ce_loss
from sequence.exec_trait import Exec
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD


def _fail(message: String) raises:
    print("FAIL NN_SEG", message)
    raise Error(message)


def _require(ok: Bool, message: String) raises:
    if not ok:
        _fail(message)


def _digest(words: List[Float32]) -> UInt64:
    var d = UInt64(1469598103934665603)
    for i in range(len(words)):  # small-loop(check digest): fixture-sized, no product work
        d = (d ^ UInt64(bitcast[DType.uint32](words[i]))) * UInt64(1099511628211)
    return d


def _same_words(name: String, a: List[Float32], b: List[Float32]) raises:
    if len(a) != len(b):
        _fail(name + ": host and device word counts differ")
    for i in range(len(a)):  # small-loop(check comparison): fixture-sized
        if bitcast[DType.uint32](a[i]) != bitcast[DType.uint32](b[i]):
            _fail(name + ": host and device words differ at " + String(i) + " (" + String(a[i]) + " vs "
                  + String(b[i]) + ")")


def _lcg(mut state: UInt64) -> Float64:
    """A uniform value in [-1, 1) of the fixture generator."""
    state = state * UInt64(6364136223846793005) + UInt64(1442695040888963407)
    return Float64(Int((state >> 33) % UInt64(2000)) - 1000) * 0.001


struct SegCase(Copyable, Movable):
    var name: String
    var B: Int
    var C: Int
    var S: Int
    var ce: Bool
    var reduction: Int

    def __init__(out self, name: String, B: Int, C: Int, S: Int, ce: Bool, reduction: Int):
        self.name = name
        self.B = B
        self.C = C
        self.S = S
        self.ce = ce
        self.reduction = reduction


def _cases() -> List[SegCase]:
    var cases = List[SegCase]()
    cases.append(SegCase("c3_dice_mean", 2, 3, 4, False, REDUCTION_MEAN))
    cases.append(SegCase("c3_dice_ce_mean", 2, 3, 4, True, REDUCTION_MEAN))
    cases.append(SegCase("c3_dice_sum", 2, 3, 4, False, REDUCTION_SUM))
    cases.append(SegCase("c3_dice_ce_sum", 2, 3, 4, True, REDUCTION_SUM))
    cases.append(SegCase("c1_dice_mean", 2, 1, 4, False, REDUCTION_MEAN))
    cases.append(SegCase("c1_dice_ce_mean", 2, 1, 4, True, REDUCTION_MEAN))
    return cases^


def _oracle64(z: List[Float64], y: List[Float64], B: Int, C: Int, S: Int, ce: Bool, reduction: Int) -> Float64:
    """MONAI's DiceLoss(softmax=True | sigmoid=True for one class) [+ the cross-entropy, DiceCELoss], in float64,
    on (B, C, S) row-major logits and masks."""
    var e = 1.0e-5
    var dice = 0.0
    var ce_total = 0.0
    for b in range(B):  # small-loop(oracle): fixture-sized
        # the probabilities of this sample, (C, S)
        var p = List[Float64](length=C * S, fill=0.0)
        for s in range(S):  # small-loop(oracle)
            if C == 1:
                var v = z[b * S + s]
                p[s] = 1.0 / (1.0 + exp(-v))
                if ce:
                    var yy = y[b * S + s]
                    ce_total += max(v, 0.0) - v * yy + log(1.0 + exp(-abs(v)))
            else:
                var mx = z[b * C * S + s]
                for c in range(C):  # small-loop(oracle)
                    mx = max(mx, z[b * C * S + c * S + s])
                var tot = 0.0
                for c in range(C):  # small-loop(oracle)
                    tot += exp(z[b * C * S + c * S + s] - mx)
                for c in range(C):  # small-loop(oracle)
                    var zc = z[b * C * S + c * S + s] - mx
                    p[c * S + s] = exp(zc) / tot
                    if ce:
                        ce_total += -y[b * C * S + c * S + s] * (zc - log(tot))
        for c in range(C):  # small-loop(oracle)
            var inter = 0.0
            var ps = 0.0
            var ys = 0.0
            for s in range(S):  # small-loop(oracle)
                var yy = y[b * C * S + c * S + s]
                inter += p[c * S + s] * yy
                ps += p[c * S + s]
                ys += yy
            dice += 1.0 - (2.0 * inter + e) / (ys + ps + e)
    if reduction == REDUCTION_MEAN:
        dice /= Float64(B * C)
        ce_total /= Float64(B * S)
    return dice + ce_total if ce else dice


def _seg_tape[E: Exec](
    mut ex: E, z32: List[Float32], y32: List[Float32], B: Int, C: Int, S: Int, ce: Bool, reduction: Int,
) raises -> Tuple[Float32, List[Float32]]:
    """(the loss, its gradient in the logits) of one tape seg_dice_loss / seg_dice_ce_loss call on (B, C * S)."""
    var tape = Tape()
    var zt = tape.tensor(ex, z32, B, C * S, True)
    var yt = tape.tensor(ex, y32, B, C * S, False)
    var loss: Tensor
    if ce:
        loss = seg_dice_ce_loss(tape, ex, zt, yt, C, S, reduction)
    else:
        loss = seg_dice_loss(tape, ex, zt, yt, C, S, reduction)
    tape.backward_scalar_with_rules(ex, loss, ModelRules())
    var value = tape.values(ex, loss)[0]
    var g = tape.gradients(ex, zt)
    tape.release(ex)
    return (value, g^)


def run_hand_case[E: Exec](mut ex: E) raises -> List[Float32]:
    var z: List[Float32] = [0.0, 0.0, 0.0, 0.0]
    var y: List[Float32] = [1.0, 0.0, 0.0, 1.0]
    var d = _seg_tape(ex, z, y, 1, 2, 2, False, REDUCTION_MEAN)
    var want = 1.0 / 2.00001
    _require(abs(Float64(d[0]) - want) <= 2.0e-7 * want, "hand dice: " + String(d[0]) + ", by hand " + String(want))
    var dc = _seg_tape(ex, z, y, 1, 2, 2, True, REDUCTION_MEAN)
    var want_ce = want + log(2.0)
    _require(abs(Float64(dc[0]) - want_ce) <= 2.0e-7 * want_ce,
             "hand dice_ce: " + String(dc[0]) + ", by hand " + String(want_ce))
    # the closed form of this case. With p = 1/2 everywhere, I = 1/2, P = Y = 1, D = P + Y + e:
    # dterm[c]/dp[c, s] = -(2 y[c, s] D - (2 I + e)) / D^2, the mean divides by C = 2, and the softmax backward at
    # p = 1/2 maps g to dz[c, s] = p (g[c, s] - sum_c' p g[c', s]) = (g[c, s] - g[c', s]) / 4
    var e = 1.0e-5
    var D = 2.0 + e
    var hot = -(2.0 * D - (1.0 + e)) / (D * D) / 2.0   # a pixel of the class (y = 1)
    var cold = (1.0 + e) / (D * D) / 2.0               # a pixel of the other class (y = 0)
    var dz_hot = (hot - cold) / 4.0
    var expect: List[Float64] = [dz_hot, -dz_hot, -dz_hot, dz_hot]
    for i in range(4):  # small-loop(check): four logits
        _require(abs(Float64(d[1][i]) - expect[i]) <= 1.0e-6 + 1.0e-5 * abs(expect[i]),
                 "hand dice gradient " + String(i) + ": " + String(d[1][i]) + ", by hand " + String(expect[i]))
    var words = d[1].copy()
    words.append(d[0])
    words.append(dc[0])
    for i in range(len(dc[1])):  # small-loop(fixture)
        words.append(dc[1][i])
    print("NN_SEG hand dice", d[0], "dice_ce", dc[0], "digest", _digest(words))
    return words^


def run_oracle_case[E: Exec](mut ex: E, c: SegCase) raises -> List[Float32]:
    var n = c.B * c.C * c.S
    var state = UInt64(20261128) + UInt64(c.C * 10 + c.reduction * 2 + (1 if c.ce else 0))
    var z32 = List[Float32]()
    var y32 = List[Float32]()
    for _ in range(n):  # small-loop(fixture)
        z32.append(Float32(2.0 * _lcg(state)))
    if c.C == 1:
        for _ in range(n):  # small-loop(fixture)
            y32.append(Float32(1.0) if _lcg(state) > 0.0 else Float32(0.0))
    else:
        for _ in range(n):  # small-loop(fixture): filled below, one class a pixel
            y32.append(Float32(0.0))
        for b in range(c.B):  # small-loop(fixture)
            for s in range(c.S):  # small-loop(fixture)
                var k = Int((_lcg(state) + 1.0) * 0.5 * Float64(c.C)) % c.C
                y32[b * c.C * c.S + k * c.S + s] = Float32(1.0)
    var z = List[Float64]()
    var y = List[Float64]()
    for i in range(n):  # small-loop(fixture)
        z.append(Float64(z32[i]))
        y.append(Float64(y32[i]))
    var r = _seg_tape(ex, z32, y32, c.B, c.C, c.S, c.ce, c.reduction)
    var want = _oracle64(z, y, c.B, c.C, c.S, c.ce, c.reduction)
    _require(abs(Float64(r[0]) - want) <= 3.0e-6 + 3.0e-5 * abs(want),
             c.name + ": loss " + String(r[0]) + ", the float64 oracle " + String(want))
    var h = 1.0e-6
    for i in range(n):  # small-loop(check): fixture-sized
        var zp = z.copy()
        var zm = z.copy()
        zp[i] += h
        zm[i] -= h
        var fd = (_oracle64(zp, y, c.B, c.C, c.S, c.ce, c.reduction)
                  - _oracle64(zm, y, c.B, c.C, c.S, c.ce, c.reduction)) / (2.0 * h)
        _require(abs(Float64(r[1][i]) - fd) <= 2.0e-5 + 3.0e-4 * abs(fd),
                 c.name + ": gradient " + String(r[1][i]) + " vs the oracle's central difference " + String(fd)
                 + " at " + String(i))
    var words = r[1].copy()
    words.append(r[0])
    print("NN_SEG " + c.name, "loss", r[0], "digest", _digest(words))
    return words^


# ---------------------------------------------------------------- tests
comptime _UNITS = 7


def _run_unit[E: Exec](mut ex: E, unit: Int) raises -> List[Float32]:
    """Units: 0 the hand case, 1-6 the oracle cases."""
    var t0 = perf_counter_ns()
    var words: List[Float32]
    if unit == 0:
        words = run_hand_case(ex)
    else:
        words = run_oracle_case(ex, _cases()[unit - 1])
    print("NN_SEG unit", unit, "seconds", Float64(perf_counter_ns() - t0) * 1.0e-9)
    return words^


def test_nn_seg_losses() raises:
    # Independent units: on the host column each runs on its own HostExec across host cores; the device column
    # then runs them in order on the one device and requires the host words.
    var failed = List[Int](length=_UNITS, fill=0)
    var host_words = List[List[Float32]](length=_UNITS, fill=List[Float32]())
    var fp = failed.unsafe_ptr()
    var wp = host_words.unsafe_ptr()
    def task(unit: Int) {imm fp, imm wp}:
        try:
            var host = HostExec()
            wp[unit] = _run_unit(host, unit)
        except error:
            print("FAIL NN_SEG unit", unit, error)
            fp[unit] = 1
    host_parallelize(task, _UNITS)
    for u in range(_UNITS):  # small-loop(_UNITS: failure flags)
        if failed[u] != 0:
            _fail("unit " + String(u) + " failed on the host column")
    comptime if not CPU_COLUMN_BUILD:
        for unit in range(_UNITS):  # driver-loop: over the units on the one device
            var dev = DeviceExec()
            var dw = _run_unit(dev, unit)
            _same_words("unit " + String(unit) + " host vs device", host_words[unit], dw)
    _ = failed^
    _ = host_words^
    print("PASS NN_SEG units", _UNITS)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
