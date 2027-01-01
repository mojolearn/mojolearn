# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The most a program holds, known before it runs (autograd/program_memory.mojo, lane w1377), and the refusal of one that the
device does not hold.

THE PROGRAM: three layers of a product and relu over (1, 2), y the sum of the last: m1 = x w1, h1 = relu(m1), m2 = h1 w2,
h2 = relu(m2), m3 = h2 w3, h3 = relu(m3), y = sum(h3): operations 0 to 6. Every value is 8 bytes, y 4; the three
parameters 24 together. BY HAND:
  a run     x and m1, 16, at operation 0; then one value is read while one is written, 16 again. 16, and 24: 40
  a step    the gradients of the three parameters are there from the start, 24. The forward keeps h1, h2, h3 (relu's own
            backward reads them) and hands each product back after its relu: x, h1, h2, m3 and h3, 40, at operation 5,
            with 24: 64; then y and its gradient, 36 and 28. Backward: the sum's writes h3's gradient, 36; relu's writes
            m3's while h3's is read, 44: with the values' 36, 80, the most, at operation 5; every later one has two such
            gradients too. 36, 44 and 24: 104
  refused   the run on a device of 39 bytes, in words that give the 40, the 39 and the largest value; not on one of 40, and
            not where the device does not say its size (0). A step's words say "up to": its figure is a bound.

VALUES WITH MORE READERS THAN ONE (lane w1383): m = x w, a = relu(m), b = relu(a), c = a b, d = c a, y = sum(d): operations
0 to 5, every value 8 bytes but y, 4; one parameter, 8. a is read by 2, 3 and 4. BY HAND:
  a run     x and m, 16; m and a, 16; a and b, 16, for a is read again; a, b and c, 24, at operation 3, which reads b last;
            a, c and d, 24; d and y, 12. 24, and 8: 32
  a step    the forward keeps x, a, b and c (a product's backward reads its operands) and hands m and d back: 16, 24, 24, 32,
            40, then y and its gradient, 44 and 12. Backward, over the 36 left: the sum's writes d's gradient: 8 of w, 4 of y
            and 8, 20; the product's (operation 4) writes those of c and a while d's is read, 36: 72, the most; d's goes,
            28; operation 3 writes b's, and a's AGAIN INTO THE BUFFER IT HAS, 36; then 28 and less. 36, 36 and 8: 80"""
from std.testing import TestSuite
from autograd.ops_api import OpsSession
from autograd.program_memory import peak_refusal, run_peak, step_peak, ProgramPeak
from autograd.program_validate import ProgramValidation, read_shapes
from checks.native_tests.core_ops_common import dims2
from checks.native_tests.ops_higher_common import op1, op2, tensor, total
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, require
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from sequence.exec_trait import Exec

comptime _MUL = 4
comptime _RELU = 6


def _expect(got: ProgramPeak, values: Int, gradients: Int, parameters: Int, node: Int, what: String) raises:
    require(got.known, what + ": a shape is not known")
    require(got.values == values and got.gradients == gradients and got.parameters == parameters and got.node == node,
            what + ": " + String(got.values) + " and " + String(got.gradients) + " bytes, parameters " + String(got.parameters)
            + ", at operation " + String(got.node) + "; expected " + String(values) + ", " + String(gradients) + ", "
            + String(parameters) + ", at " + String(node))


def _check_readers[E: Exec & Movable & Deinitable](mut s: OpsSession[E]) raises:
    """The module note's VALUES WITH MORE READERS THAN ONE."""
    var data: List[Float32] = [1.0, 2.0]
    var x = tensor(s, data, dims2(1, 2))
    var w = tensor(s, data, dims2(1, 2))
    var m = op2(s, _MUL, x, w)
    var a = op1(s, _RELU, m)
    var b = op1(s, _RELU, a)
    var c = op2(s, _MUL, a, b)
    var d = op2(s, _MUL, c, a)
    var y = total(s, d)
    var ins: List[Int] = [x]
    var outs: List[Int] = [y]
    var pid = s.capture(ins, outs)
    var p = s.program(pid)
    var r = ProgramValidation(p)
    r.read_values(p)
    read_shapes(p, r)
    _expect(run_peak(p, r.shapes, r.known), 24, 0, 8, 3, "a run whose values are read again")
    _expect(step_peak(p, r.shapes, r.known, List[Bool](length=1, fill=True)), 36, 36, 8, 4, "a step whose values are read again")


def _check[E: Exec & Movable & Deinitable](mut s: OpsSession[E]) raises:
    var data: List[Float32] = [1.0, 2.0]
    var x = tensor(s, data, dims2(1, 2))
    var h = x
    for _ in range(3):  # small-loop(the program's layers)
        var w = tensor(s, data, dims2(1, 2))
        var m = op2(s, _MUL, h, w)
        h = op1(s, _RELU, m)
    var y = total(s, h)
    var ins: List[Int] = [x]
    var outs: List[Int] = [y]
    var pid = s.capture(ins, outs)
    var p = s.program(pid)
    var r = ProgramValidation(p)
    r.read_values(p)
    read_shapes(p, r)
    var run = run_peak(p, r.shapes, r.known)
    var step = step_peak(p, r.shapes, r.known, List[Bool](length=3, fill=True))
    _expect(run, 16, 0, 24, 0, "a run")
    _expect(step, 36, 44, 24, 5, "a step")
    require("a training step of this program holds up to 104 bytes" in peak_refusal(step, 103, "input0", True),
            "a step that does not fit is refused in other words")
    require(peak_refusal(run, 40, "input0", False).byte_length() == 0, "a run that fits is refused")
    require(peak_refusal(run, 0, "input0", False).byte_length() == 0, "a device that does not say its size refuses")
    var said = peak_refusal(run, 39, "input0", False)
    require("a run of this program holds 40 bytes" in said and "the device has 39" in said and "8 bytes, is input0" in said,
            "a run that does not fit is refused in other words: '" + said + "'")


def test_peak_known_before_the_run() raises:
    comptime if CPU_COLUMN_BUILD:
        var s = OpsSession[HostExec](HostExec(), False)
        try:
            _check(s)
            _check_readers(s)
        finally:
            s.close()
    else:
        var s = OpsSession[DeviceExec](DeviceExec(), False)
        try:
            _check(s)
            _check_readers(s)
        finally:
            s.close()


def main() raises:
    var suite = TestSuite()
    suite.test[test_peak_known_before_the_run]()
    suite^.run()
