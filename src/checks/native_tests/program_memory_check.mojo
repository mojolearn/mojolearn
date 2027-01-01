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
            not where the device does not say its size (0)."""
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


def _expect(got: ProgramPeak, values: Int, gradients: Int, node: Int, what: String) raises:
    require(got.known, what + ": a shape is not known")
    require(got.values == values and got.gradients == gradients and got.parameters == 24 and got.node == node,
            what + ": " + String(got.values) + " and " + String(got.gradients) + " bytes, parameters " + String(got.parameters)
            + ", at operation " + String(got.node) + "; expected " + String(values) + ", " + String(gradients) + ", 24, at "
            + String(node))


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
    _expect(run, 16, 0, 0, "a run")
    _expect(step_peak(p, r.shapes, r.known, List[Bool](length=3, fill=True)), 36, 44, 5, "a step")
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
        finally:
            s.close()
    else:
        var s = OpsSession[DeviceExec](DeviceExec(), False)
        try:
            _check(s)
        finally:
            s.close()


def main() raises:
    var suite = TestSuite()
    suite.test[test_peak_known_before_the_run]()
    suite^.run()
