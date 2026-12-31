# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RECORDED SECOND ORDER OF THE ACTIVATIONS THAT NO SESSION METHOD REACHES (lane w1341, 2026-12-31): the import family's
kinds 23 to 31 (autograd/import_ops.mojo IMP_HARDTANH .. IMP_THRESHOLD), whose slopes autograd/higher_import.mojo
`_activation_slope` writes as recorded operations. For each kind phi, f(x) = the sum of phi(x) x, differentiated once with the
graph recorded and once more: phi is elementwise, so the answer is f''(x) = 2 phi'(x) + x phi''(x) at each element.

BY HAND (phi' at a kink is the first-order rule's, a constant of its side):
  hardtanh(-1, 1)   phi' is 1 strictly between the bounds, 0 at them and outside: x = (1, 0.5, 2, -1): 0, 2, 0, 0
  selu              S = 1.0507010 above 0, S alpha e^x below, S alpha = 1.7580993: at 2: 2 S = 2.1014020; at -1:
                    (2 - 1) 1.7580993 e^-1 = 0.6467686
  celu(2)           1 above 0, e^(x/2) below: at 2: 2; at -1: (2 - 1/2) e^(-1/2) = 0.9097960
  softsign          1 / (1 + |x|)^2, its slope -2 sign(x) / (1 + |x|)^3: at 1 and -1: 1/2 - 1/4 = 0.25; at 3: 1/8 - 3/32 =
                    0.03125
  tanhshrink        tanh^2, its slope 2 tanh (1 - tanh^2): at 0: 0; at 1: 2 x 0.5800257 + 0.6397000 = 1.7997513
  logsigmoid        s(-x), its slope -s(x) s(-x): at 0: 1; at 1: 2 x 0.2689414 - 0.1966119 = 0.3412709
  hardshrink(1/2), softshrink(1/2)   1 where |x| > 1/2: x = (0.5, 1, -1, 0.25): 0, 2, 2, 0
  threshold(1, 0)   1 where x > 1: x = (1, 3, 0.5): 0, 2, 0
THE DIFFERENCE CHECK: at every element farther than 1/64 from a kink, the central difference over 1/64 of the first-order
gradient (the kernels' own rule, imp_unary_vjp_value) is the same number to 2e-3.

Planted fault: w1341-hardtanh-upper-open (the slope of hardtanh does not end at its upper bound): 2 for 0 at x = 1: FAILS.
The host column runs the kinds across the host's cores; the device column is one context, serial by nature."""
from std.testing import TestSuite
from autograd.higher import backward_scalar_recorded
from autograd.import_api import imp_unary
from autograd.import_ops import (
    IMP_CELU, IMP_HARDSHRINK, IMP_HARDTANH, IMP_LOGSIGMOID, IMP_SELU, IMP_SOFTSHRINK, IMP_SOFTSIGN, IMP_TANHSHRINK,
    IMP_THRESHOLD,
)
from autograd.import_rules import ImportRules
from autograd.tape import Tape
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, require
from core.host_parallel import host_parallelize
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from sequence.exec_trait import Exec

comptime _KINDS = IMP_THRESHOLD - IMP_HARDTANH + 1
comptime _STEP = Float32(0.015625)


def _parameters(kind: Int) -> List[Float32]:
    """The kind's two numbers (f0, f1)."""
    if kind == IMP_HARDTANH:
        return [Float32(-1.0), Float32(1.0)]
    if kind == IMP_CELU:
        return [Float32(2.0), Float32(0.0)]
    if kind == IMP_HARDSHRINK or kind == IMP_SOFTSHRINK:
        return [Float32(0.5), Float32(0.0)]
    if kind == IMP_THRESHOLD:
        return [Float32(1.0), Float32(0.0)]
    return [Float32(0.0), Float32(0.0)]


def _points(kind: Int) -> List[Float32]:
    if kind == IMP_HARDTANH:
        return [Float32(1.0), Float32(0.5), Float32(2.0), Float32(-1.0)]
    if kind == IMP_SELU or kind == IMP_CELU:
        return [Float32(2.0), Float32(-1.0)]
    if kind == IMP_SOFTSIGN:
        return [Float32(1.0), Float32(-1.0), Float32(3.0)]
    if kind == IMP_TANHSHRINK or kind == IMP_LOGSIGMOID:
        return [Float32(0.0), Float32(1.0)]
    if kind == IMP_THRESHOLD:
        return [Float32(1.0), Float32(3.0), Float32(0.5)]
    return [Float32(0.5), Float32(1.0), Float32(-1.0), Float32(0.25)]


def _by_hand(kind: Int) -> List[Float32]:
    if kind == IMP_HARDTANH:
        return [Float32(0.0), Float32(2.0), Float32(0.0), Float32(0.0)]
    if kind == IMP_SELU:
        return [Float32(2.1014020), Float32(0.6467686)]
    if kind == IMP_CELU:
        return [Float32(2.0), Float32(0.9097960)]
    if kind == IMP_SOFTSIGN:
        return [Float32(0.25), Float32(0.25), Float32(0.03125)]
    if kind == IMP_TANHSHRINK:
        return [Float32(0.0), Float32(1.7997513)]
    if kind == IMP_LOGSIGMOID:
        return [Float32(1.0), Float32(0.3412709)]
    if kind == IMP_THRESHOLD:
        return [Float32(0.0), Float32(2.0), Float32(0.0)]
    return [Float32(0.0), Float32(2.0), Float32(2.0), Float32(0.0)]


def _at_a_kink(kind: Int, x: Float32) -> Bool:
    if kind == IMP_HARDTANH:
        return x == Float32(1.0) or x == Float32(-1.0)
    if kind == IMP_HARDSHRINK or kind == IMP_SOFTSHRINK:
        return x == Float32(0.5) or x == Float32(-0.5)
    if kind == IMP_THRESHOLD:
        return x == Float32(1.0)
    return False


def _gradient[E: Exec](mut ex: E, kind: Int, x: List[Float32], twice: Bool) raises -> List[Float32]:
    """The gradient of the sum of phi(x) x, or (`twice`) the gradient of the sum of that gradient, the first backward
    recorded."""
    var tape = Tape()
    var f = _parameters(kind)
    var leaf = tape.tensor(ex, x, 1, len(x), True)
    var made = imp_unary(tape, ex, leaf, kind, f[0], f[1])
    var total = tape.sum(ex, tape.multiply(ex, made, leaf))
    if not twice:
        tape.backward_scalar_with_rules(ex, total, ImportRules())
        return tape.gradients(ex, leaf)
    backward_scalar_recorded(tape, ex, total)
    var once = tape.sum(ex, tape.grad_of(leaf))
    tape.backward_scalar_with_rules(ex, once, ImportRules())
    return tape.gradients(ex, leaf)


def _kind_checked[E: Exec](mut ex: E, kind: Int) raises:
    var x = _points(kind)
    var hand = _by_hand(kind)
    var second = _gradient(ex, kind, x, True)
    var up = x.copy()
    var down = x.copy()
    for i in range(len(x)):  # small-loop(fixture)
        up[i] = x[i] + _STEP
        down[i] = x[i] - _STEP
    var above = _gradient(ex, kind, up, False)
    var below = _gradient(ex, kind, down, False)
    var name = String("kind ") + String(kind)
    require(len(second) == len(hand), name + ": the count of words")
    for i in range(len(hand)):  # small-loop(fixture)
        var place = name + " at " + String(x[i]) + ": "
        require(abs(second[i] - hand[i]) <= Float32(2e-6) * (Float32(1.0) + abs(hand[i])),
                place + String(second[i]) + ", by hand " + String(hand[i]))
        if not _at_a_kink(kind, x[i]):
            var difference = (above[i] - below[i]) / (Float32(2.0) * _STEP)
            require(abs(second[i] - difference) <= Float32(2e-3), place + String(second[i]) + ", by a difference "
                    + String(difference))


def test_recorded_unary_kinds() raises:
    var failed = List[Int](length=_KINDS, fill=0)
    var fp = failed.unsafe_ptr()
    def task(unit: Int) {imm fp}:
        try:
            var host = HostExec()
            _kind_checked(host, IMP_HARDTANH + unit)
        except error:
            print("FAIL RECORDED_UNARY_KINDS", error)
            fp[unit] = 1
    host_parallelize(task, _KINDS)
    for unit in range(_KINDS):  # small-loop(failure flags)
        require(failed[unit] == 0, "kind " + String(IMP_HARDTANH + unit) + " failed on the host column")
    comptime if not CPU_COLUMN_BUILD:
        for unit in range(_KINDS):  # driver-loop: over the kinds on the one device
            var device = DeviceExec()
            _kind_checked(device, IMP_HARDTANH + unit)
    _ = failed^
    print("PASS RECORDED_UNARY_KINDS", _KINDS, "kinds")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
