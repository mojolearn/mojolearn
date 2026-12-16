# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Parity of `ops.gradcheck` with the deleted Python boundary test (audit parity-tests E, chunk 5): what
bindings/mojolearn/tests/test_gradcheck_boundary.py pinned that nn_gradcheck.mojo does not check
(git show e8b04101e1^:bindings/mojolearn/tests/test_gradcheck_boundary.py).

Units (independent; the CPU column runs them across host cores on HostExec, the device column one after another on
DeviceExec):
  0  test_wrong_rule_fails_and_names_the_input: the disagreeing input's difference exceeds its tolerance (both rules:
     a's a b path dropped, and the incoming gradient taken as 1);
  1  test_expected_rule_reports_the_worst_element: the message of a rule failing its expected rule says
     "worst at element";
  2  test_refusals: an input whose rank is not the forward program's is refused naming the rank.
"""
from std.testing import TestSuite
from sequence.exec_trait import Exec
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from autograd.ops_api import OpsSession
from autograd.program import OpsProgram
from autograd.nn_gradcheck import GradcheckResult, gradcheck_session
from checks.native_tests.ops_higher_common import tensor, op1, op2, scale
from checks.native_tests.testsuite_cases import check_cases, check_cases_serial, CPU_COLUMN_BUILD, require

comptime PARITY_GRADCHECK_UNITS = 3

comptime _ADD = 2
comptime _SUB = 3
comptime _MUL = 4
comptime _TANH = 8
comptime _FULL = 30
comptime _ROUND = 60

comptime _EPS = Float64(5e-3)
comptime _ATOL = Float64(1e-5)
comptime _RTOL = Float64(1e-2)


def _values(n: Int, salt: Int) -> List[Float32]:
    """n fixed values in [-1, 1) (a fixed integer pattern, as nn_gradcheck.mojo)."""
    var out = List[Float32](capacity=n)
    for k in range(n):  # small-loop(fixture elements)
        out.append(Float32(((k * 37 + salt * 11) % 17) - 8) * Float32(0.125))
    return out^


def _one[E: Exec & Movable & Deinitable](mut c: OpsSession[E]) raises -> Int:
    var dims: List[Int] = [1, 1]
    var value: List[Float32] = [1.0]
    return c.op(_FULL, List[Int](), dims, value)


def _two_inputs[E: Exec & Movable & Deinitable](
    mut c: OpsSession[E], rule: Int, mut fwd: OpsProgram, mut bwd: OpsProgram,
) raises:
    """forward(a, b) = (tanh(a) + a b, tanh(a), a, b); rule 1 drops a's a b path, 2 takes g as 1 for b."""
    var zeros = List[Float32](length=20, fill=0)
    var a = tensor(c, zeros, [5, 4])
    var b = tensor(c, zeros, [5, 4])
    var t = op1(c, _TANH, a)
    var y = op2(c, _ADD, t, op2(c, _MUL, a, b))
    fwd = c.program(c.capture([a, b], [y, t, a, b]))
    var st = tensor(c, zeros, [5, 4])
    var sa = tensor(c, zeros, [5, 4])
    var sb = tensor(c, zeros, [5, 4])
    var g = tensor(c, zeros, [5, 4])
    var one = _one(c)
    var tanh_path = op2(c, _MUL, g, op2(c, _SUB, one, op2(c, _MUL, st, st)))
    var kept = scale(c, op2(c, _MUL, g, sb), Float32(0.0) if rule == 1 else Float32(1.0))
    var da = op2(c, _ADD, tanh_path, kept)
    var db: Int
    if rule == 2:
        db = op2(c, _MUL, one, sa)
    else:
        db = op2(c, _MUL, g, sa)
    bwd = c.program(c.capture([st, sa, sb, g], [da, db]))


def run_difference_unit[E: Exec & Movable & Deinitable](mut c: OpsSession[E], mut s: OpsSession[E]) raises:
    var saved: List[Int] = [1, 2, 3]
    var a = tensor(s, _values(20, 1), [5, 4], True)
    var b = tensor(s, _values(20, 2), [5, 4], True)
    for rule in range(1, 3):  # small-loop(the two wrong rules)
        s.reset()
        var fwd = OpsProgram()
        var bwd = OpsProgram()
        _two_inputs(c, rule, fwd, bwd)
        var r = gradcheck_session(s, fwd^, bwd^, saved, 1, OpsProgram(), False, [a, b], _EPS, _ATOL, _RTOL, UInt64(0))
        var bad = 0 if rule == 1 else 1
        require(not r.passed, "rule " + String(rule) + ": the wrong rule passed")
        var found = False
        for k in range(len(r.entries)):  # small-loop(the checked inputs)
            if r.entries[k].input_index == bad:
                found = True
                require(r.entries[k].difference > r.entries[k].tolerance,
                        "rule " + String(rule) + ": the disagreeing input's difference " + String(r.entries[k].difference)
                        + " does not exceed its tolerance " + String(r.entries[k].tolerance))
        require(found, "rule " + String(rule) + ": no entry for input " + String(bad))


def run_worst_unit[E: Exec & Movable & Deinitable](mut c: OpsSession[E], mut s: OpsSession[E]) raises:
    var xv = List[Float32](capacity=12)
    for k in range(12):  # small-loop(fixture elements): k + 0.2
        xv.append(Float32((k * 5) % 7 - 3) + Float32(0.2))
    var x = tensor(s, xv, [4, 3], True)
    var zeros = List[Float32](length=12, fill=0)
    var xf = tensor(c, zeros, [4, 3])
    var fwd = c.program(c.capture([xf], [op1(c, _ROUND, xf)]))
    var g = tensor(c, zeros, [4, 3])
    var bwd = c.program(c.capture([g], [scale(c, g, Float32(2.0))]))
    var ex = tensor(c, zeros, [4, 3])
    var eg = tensor(c, zeros, [4, 3])
    var want = c.program(c.capture([ex, eg], [op2(c, _ADD, eg, scale(c, ex, Float32(0.0)))]))
    var r = gradcheck_session(s, fwd^, bwd^, List[Int](), 1, want^, True, [x], _EPS, _ATOL, _RTOL, UInt64(0))
    require(not r.passed, "a rule of twice the expected passed")
    require("worst at element" in r.message, "the message does not name the worst element: " + r.message)


def run_rank_unit[E: Exec & Movable & Deinitable](mut c: OpsSession[E], mut s: OpsSession[E]) raises:
    var zeros = List[Float32](length=12, fill=0)
    var xf = tensor(c, zeros, [4, 3])
    var fwd = c.program(c.capture([xf], [op1(c, _TANH, xf)]))
    var sy = tensor(c, zeros, [4, 3])
    var g = tensor(c, zeros, [4, 3])
    var bwd = c.program(c.capture([sy, g], [op2(c, _MUL, g, op2(c, _SUB, _one(c), op2(c, _MUL, sy, sy)))]))
    var x3 = tensor(s, _values(12, 5), [2, 2, 3], True)
    var saved: List[Int] = [0]
    var said = String("")
    try:
        _ = gradcheck_session(s, fwd^, bwd^, saved, 1, OpsProgram(), False, [x3], _EPS, _ATOL, _RTOL, UInt64(0))
    except err:
        said = String(err)
    require("rank" in said, "a rank-3 input for a rank-2 forward: refusal does not name the rank: '" + said + "'")


def _unit[E: Exec & Movable & Deinitable](mut c: OpsSession[E], mut s: OpsSession[E], unit: Int) raises:
    if unit == 0:
        run_difference_unit(c, s)
    elif unit == 1:
        run_worst_unit(c, s)
    else:
        run_rank_unit(c, s)


def test_parity_gradcheck() raises:
    comptime if CPU_COLUMN_BUILD:
        def host_unit(unit: Int) raises:
            var c = OpsSession[HostExec](HostExec(), False)
            var s = OpsSession[HostExec](HostExec(), True)
            try:
                _unit(c, s, unit)
            except error:
                c.close()
                s.close()
                raise error
            c.close()
            s.close()
        check_cases("parity_gradcheck", PARITY_GRADCHECK_UNITS, host_unit)
    else:
        def device_unit(unit: Int) raises:
            var c = OpsSession[DeviceExec](DeviceExec(), False)
            var s = OpsSession[DeviceExec](DeviceExec(), True)
            try:
                _unit(c, s, unit)
            except error:
                c.close()
                s.close()
                raise error
            c.close()
            s.close()
        check_cases_serial("parity_gradcheck", PARITY_GRADCHECK_UNITS, device_unit)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
