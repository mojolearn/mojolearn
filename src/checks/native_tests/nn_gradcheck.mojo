# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`mojolearn.ops.gradcheck` in Mojo (sub-lane p090n-gradcheck, 2026-12-01): autograd/nn_gradcheck.mojo
`gradcheck_session` on the host column and the device column. The programs are captured in an inference session and
checked in a recording one, as the Python wrapper does.

Units (each independent: the CPU column runs them across host cores on HostExec; the device column runs them one
after another on DeviceExec, which shares one device context):
  0  MyTanh (forward y = tanh(x) saving y, backward g (1 - y y)) on (6, 4): passes the finite difference; its one
     entry has finite analytical and numerical values within the tolerance; the same check in a second session
     gives the same analytical and numerical words (the upstream gradient and the direction are seeded on the
     executor);
  1  forward(a, b) = tanh(a) + a b, saving tanh(a), a, b, on (5, 4): the right rule passes; the rule that drops a's
     a b path fails on input 0 only, and the rule that takes the incoming gradient as 1 fails on input 1 only, each
     named in the message;
  2  a straight-through surrogate (forward round(x) at k + 0.2, backward g): fails the finite difference; against
     the expected rule (x, g) -> g it passes; with backward 2 g it fails against the expected rule on input 0, with
     the worst element inside the tensor and the largest |expected| positive;
  3  refusals: eps = 0, the wrong input count, an expected program of the wrong input count.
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

comptime NN_GRADCHECK_UNITS = 4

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
    """n fixed values in [-1, 1) (no NumPy draw: a fixed integer pattern)."""
    var out = List[Float32](capacity=n)
    for k in range(n):  # small-loop(fixture elements)
        out.append(Float32(((k * 37 + salt * 11) % 17) - 8) * Float32(0.125))
    return out^


def _one[E: Exec & Movable & Deinitable](mut c: OpsSession[E]) raises -> Int:
    var dims: List[Int] = [1, 1]
    var value: List[Float32] = [1.0]
    return c.op(_FULL, List[Int](), dims, value)


def _my_tanh[E: Exec & Movable & Deinitable](
    mut c: OpsSession[E], rows: Int, cols: Int, mut fwd: OpsProgram, mut bwd: OpsProgram,
) raises:
    var zeros = List[Float32](length=rows * cols, fill=0)
    var x = tensor(c, zeros, [rows, cols])
    var y = op1(c, _TANH, x)
    var pid_1 = c.capture([x], [y])
    fwd = c.program(pid_1)
    var sy = tensor(c, zeros, [rows, cols])
    var g = tensor(c, zeros, [rows, cols])
    var one = _one(c)
    var yy = op2(c, _MUL, sy, sy)
    var slope = op2(c, _SUB, one, yy)
    var dx = op2(c, _MUL, g, slope)
    var pid_2 = c.capture([sy, g], [dx])
    bwd = c.program(pid_2)


def _two_inputs[E: Exec & Movable & Deinitable](
    mut c: OpsSession[E], rule: Int, mut fwd: OpsProgram, mut bwd: OpsProgram,
) raises:
    """forward(a, b) = (tanh(a) + a b, tanh(a), a, b); rule 0 right, 1 drops a's a b path, 2 takes g as 1 for b."""
    var zeros = List[Float32](length=20, fill=0)
    var a = tensor(c, zeros, [5, 4])
    var b = tensor(c, zeros, [5, 4])
    var t = op1(c, _TANH, a)
    var ab = op2(c, _MUL, a, b)
    var y = op2(c, _ADD, t, ab)
    var pid_3 = c.capture([a, b], [y, t, a, b])
    fwd = c.program(pid_3)
    var st = tensor(c, zeros, [5, 4])
    var sa = tensor(c, zeros, [5, 4])
    var sb = tensor(c, zeros, [5, 4])
    var g = tensor(c, zeros, [5, 4])
    var one = _one(c)
    var tt = op2(c, _MUL, st, st)
    var slope = op2(c, _SUB, one, tt)
    var tanh_path = op2(c, _MUL, g, slope)
    var gb = op2(c, _MUL, g, sb)
    var kept = scale(c, gb, Float32(0.0) if rule == 1 else Float32(1.0))
    var da = op2(c, _ADD, tanh_path, kept)
    var db: Int
    if rule == 2:
        db = op2(c, _MUL, one, sa)
    else:
        db = op2(c, _MUL, g, sa)
    var pid_4 = c.capture([st, sa, sb, g], [da, db])
    bwd = c.program(pid_4)


def _straight_through[E: Exec & Movable & Deinitable](
    mut c: OpsSession[E], factor: Float32, mut fwd: OpsProgram, mut bwd: OpsProgram, mut want: OpsProgram,
) raises:
    var zeros = List[Float32](length=12, fill=0)
    var x = tensor(c, zeros, [4, 3])
    var r = op1(c, _ROUND, x)
    var pid_5 = c.capture([x], [r])
    fwd = c.program(pid_5)
    var g = tensor(c, zeros, [4, 3])
    var gs = scale(c, g, factor)
    var pid_6 = c.capture([g], [gs])
    bwd = c.program(pid_6)
    var ex = tensor(c, zeros, [4, 3])
    var eg = tensor(c, zeros, [4, 3])
    var zero_x = scale(c, ex, Float32(0.0))
    var e = op2(c, _ADD, eg, zero_x)
    var pid_7 = c.capture([ex, eg], [e])
    want = c.program(pid_7)


def _check[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], var fwd: OpsProgram, var bwd: OpsProgram, saved: List[Int], n_out: Int,
    var want: OpsProgram, has_expected: Bool, inputs: List[Int],
) raises -> GradcheckResult:
    return gradcheck_session(s, fwd^, bwd^, saved, n_out, want^, has_expected, inputs, _EPS, _ATOL, _RTOL, UInt64(0))


def _fails_only(r: GradcheckResult, bad: Int, what: String) raises:
    require(not r.passed, what + ": the wrong rule passed")
    for k in range(len(r.entries)):  # small-loop(the checked inputs)
        var expect = r.entries[k].input_index != bad
        require(r.entries[k].agrees == expect, what + ": input " + String(r.entries[k].input_index)
                + (" disagrees" if expect else " agrees"))
    require(("for input " + String(bad) + "\n") in r.message, what + ": the message does not name input "
            + String(bad) + ": " + r.message)


def run_my_tanh_unit[E: Exec & Movable & Deinitable](
    mut c: OpsSession[E], mut s: OpsSession[E], mut s2: OpsSession[E],
) raises:
    var fwd = OpsProgram()
    var bwd = OpsProgram()
    _my_tanh(c, 6, 4, fwd, bwd)
    var saved: List[Int] = [0]
    var x = tensor(s, _values(24, 0), [6, 4], True)
    var r = _check(s, fwd.copy(), bwd.copy(), saved, 1, OpsProgram(), False, [x])
    require(r.passed, "MyTanh: the right rule failed: " + r.message)
    require(len(r.entries) == 1, "MyTanh: one entry per float input")
    var e = r.entries[0].copy()
    require(e.difference <= e.tolerance, "MyTanh: the difference exceeds the tolerance")
    require(e.analytical - e.analytical == Float32(0) and e.numerical - e.numerical == Float32(0),
            "MyTanh: a non-finite value")
    var x2 = tensor(s2, _values(24, 0), [6, 4], True)
    var again = _check(s2, fwd^, bwd^, saved, 1, OpsProgram(), False, [x2])
    require(again.entries[0].analytical == e.analytical and again.entries[0].numerical == e.numerical,
            "MyTanh: a second session gave other words for the same seed")


def run_two_input_unit[E: Exec & Movable & Deinitable](mut c: OpsSession[E], mut s: OpsSession[E]) raises:
    var saved: List[Int] = [1, 2, 3]
    var a = tensor(s, _values(20, 1), [5, 4], True)
    var b = tensor(s, _values(20, 2), [5, 4], True)
    for rule in range(3):  # small-loop(the three rules)
        s.reset()  # a fresh graph per check (the Python wrapper opens a fresh session); the uploads stay
        var fwd = OpsProgram()
        var bwd = OpsProgram()
        _two_inputs(c, rule, fwd, bwd)
        var r = _check(s, fwd^, bwd^, saved, 1, OpsProgram(), False, [a, b])
        if rule == 0:
            require(r.passed, "two inputs: the right rule failed: " + r.message)
        elif rule == 1:
            _fails_only(r, 0, "two inputs, a's path dropped")
        else:
            _fails_only(r, 1, "two inputs, an incoming gradient of 1")


def run_surrogate_unit[E: Exec & Movable & Deinitable](mut c: OpsSession[E], mut s: OpsSession[E]) raises:
    var xv = List[Float32](capacity=12)
    for k in range(12):  # small-loop(fixture elements): k + 0.2, so a step of eps never crosses a rounding boundary
        xv.append(Float32((k * 5) % 7 - 3) + Float32(0.2))
    var x = tensor(s, xv, [4, 3], True)
    var no_saved = List[Int]()
    var fwd = OpsProgram()
    var bwd = OpsProgram()
    var want = OpsProgram()
    _straight_through(c, Float32(1.0), fwd, bwd, want)
    s.reset()
    var fd = _check(s, fwd.copy(), bwd.copy(), no_saved, 1, OpsProgram(), False, [x])
    require(not fd.passed and "finite difference" in fd.message, "surrogate: passed the finite difference")
    s.reset()
    var ok = _check(s, fwd^, bwd^, no_saved, 1, want^, True, [x])
    require(ok.passed, "surrogate: failed against its expected rule: " + ok.message)
    var fwd2 = OpsProgram()
    var bwd2 = OpsProgram()
    var want2 = OpsProgram()
    _straight_through(c, Float32(2.0), fwd2, bwd2, want2)
    s.reset()
    var bad = _check(s, fwd2^, bwd2^, no_saved, 1, want2^, True, [x])
    _fails_only(bad, 0, "surrogate, twice the expected rule")
    require(bad.entries[0].worst >= 0 and bad.entries[0].worst < 12, "surrogate: the worst element is outside")
    require(bad.entries[0].expected_max > Float32(0), "surrogate: the largest |expected| is not positive")


def _refused[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], var fwd: OpsProgram, var bwd: OpsProgram, var want: OpsProgram, has_expected: Bool,
    inputs: List[Int], eps: Float64, words: String,
) raises:
    var saved: List[Int] = [0]
    var refused = String("")
    try:
        _ = gradcheck_session(s, fwd^, bwd^, saved, 1, want^, has_expected, inputs, eps, _ATOL, _RTOL, UInt64(0))
    except err:
        refused = String(err)
    require(words in refused, "refusal '" + words + "' not given; got '" + refused + "'")


def run_refusal_unit[E: Exec & Movable & Deinitable](mut c: OpsSession[E], mut s: OpsSession[E]) raises:
    var fwd = OpsProgram()
    var bwd = OpsProgram()
    _my_tanh(c, 4, 3, fwd, bwd)
    var x = tensor(s, _values(12, 3), [4, 3], True)
    var y = tensor(s, _values(12, 4), [4, 3], True)
    _refused(s, fwd.copy(), bwd.copy(), OpsProgram(), False, [x], Float64(0), "eps must be a positive finite number")
    _refused(s, fwd.copy(), bwd.copy(), OpsProgram(), False, [x, y], _EPS, "takes 1 inputs, got 2")
    _refused(s, fwd.copy(), bwd.copy(), fwd.copy(), True, [x], _EPS, "the expected program takes 1 inputs")


def _unit[E: Exec & Movable & Deinitable](
    mut c: OpsSession[E], mut s: OpsSession[E], mut s2: OpsSession[E], unit: Int,
) raises:
    if unit == 0:
        run_my_tanh_unit(c, s, s2)
    elif unit == 1:
        run_two_input_unit(c, s)
    elif unit == 2:
        run_surrogate_unit(c, s)
    else:
        run_refusal_unit(c, s)


def test_nn_gradcheck() raises:
    comptime if CPU_COLUMN_BUILD:
        def host_unit(unit: Int) raises:
            var c = OpsSession[HostExec](HostExec(), False)
            var s = OpsSession[HostExec](HostExec(), True)
            var s2 = OpsSession[HostExec](HostExec(), True)
            try:
                _unit(c, s, s2, unit)
            except error:
                c.close()
                s.close()
                s2.close()
                raise error
            c.close()
            s.close()
            s2.close()
        check_cases("nn_gradcheck", NN_GRADCHECK_UNITS, host_unit)
    else:
        def device_unit(unit: Int) raises:
            var c = OpsSession[DeviceExec](DeviceExec(), False)
            var s = OpsSession[DeviceExec](DeviceExec(), True)
            var s2 = OpsSession[DeviceExec](DeviceExec(), True)
            try:
                _unit(c, s, s2, unit)
            except error:
                c.close()
                s.close()
                s2.close()
                raise error
            c.close()
            s.close()
            s2.close()
        check_cases_serial("nn_gradcheck", NN_GRADCHECK_UNITS, device_unit)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
