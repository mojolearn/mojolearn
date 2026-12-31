# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""PROGRAM.VALIDATE HELD AGAINST WHAT RUNS (lane w1213; autograd/program_validate.mojo, autograd/op_facts.mojo). The verify
tests (validate_w1213.json) state its answers by hand; this holds its statements about derivatives, which nothing that runs
reads, against real backwards through the C functions.

  test_statements_hold     thirteen operations of one operand at x = (0.5, 1.25): where validate says 'yes' the backward of the
                           sum of y y leaves a gradient that is not zero (none of them has a zero there), where it says
                           'zero' the gradient is all zeros (floor, ceil, round and sign are constant around both numbers)
  test_a_refusal_holds     special.jv(v, z) with v requiring a gradient: the backward is refused, and validate says 'no' of v,
                           naming the function; with z requiring one the backward runs, and validate says 'yes'
  test_nothing_is_changed  a program answers the same bytes before and after it was validated in every way
  test_what_is_refused     a device and a mode that are none; a parameter freed after the capture is a problem of the report,
                           INVALID_ARGUMENT
Light: two numbers an operation; serial (one session after another)."""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from native.parity_b_common import Kw, f64s, has_words, pb_free, texts_of
from native.parity_c_common import Block, call0, call0_refusal, field_at, ints1, ints2, kw_text, put_ints
from native.parity_c_common2 import (
    backward, backward_refusal, count_text, f32_words, free_all, grad_bytes, kab, kx, op, prog_capture, prog_out, prog_run,
    same_bytes, ses_new, t32, t32g, t_sum,
)


def _validate(p: Int, kw: Kw) raises -> String:
    """Program.validate's report, as its text."""
    var fields = call0(p, String("validate"), kw)
    var at = field_at(fields, String("report"))
    require(at >= 0, "validate answered no report")
    var texts = texts_of(fields[at])
    require(len(texts) > 0, "validate answered no text")
    return texts[0].copy()


def _wrt(name: String) -> Kw:
    var names: List[String] = [name.copy()]
    var kw = Kw()
    kw.put_texts("wrt", names)
    return kw^


def _numbers() -> List[Float32]:
    var x: List[Float32] = [0.5, 1.25]
    return x^


def _function(s: Int, v: Int, z: Int) raises -> Int:
    """special.jv(v, z) as a node of the session: its answer's tensor."""
    var kw = kw_text("function", String("special.jv"))
    kw.put_text("arguments", String("{\"v\": {\"@input\": 0}, \"z\": {\"@input\": 1}}"))
    put_ints(kw, "inputs", ints2(v, z))
    var fields = call0(s, String("function"), kw)
    var at = field_at(fields, String("outputs"))
    require(at >= 0, "special.jv answered no outputs")
    return Int(f64s(fields[at])[0])


def _said(name: String) raises -> String:
    """validate's word for the gradient of x through operation `name`: "yes", "zero" or another."""
    var s = ses_new(False)
    var p = 0
    try:
        var x = t32(s, _numbers(), ints2(1, 2))
        p = prog_capture(s, ints1(x), ints1(op(s, name, kx("input", x))))
        var report = _validate(p, _wrt(String("input0")))
        if count_text(report, "\"status\": \"yes\"") == 1:
            return String("yes")
        if count_text(report, "\"status\": \"zero\"") == 1:
            return String("zero")
        return String("another word")
    finally:
        if p != 0:
            pb_free(p)
        pb_free(s)


def _gradient(name: String) raises -> List[Float32]:
    """The gradient of the sum of y y, y = `name`(x), in x."""
    var s = ses_new(True)
    try:
        var x = t32g(s, _numbers(), ints2(1, 2))
        var y = op(s, name, kx("input", x))
        backward(s, t_sum(s, op(s, "mul", kab(y, y))), False)
        return f32_words(grad_bytes(s, x))
    finally:
        pb_free(s)


def test_statements_hold() raises:
    var names: List[String] = [
        String("relu"), String("sigmoid"), String("tanh"), String("exp"), String("log"), String("sqrt"), String("abs"),
        String("sin"), String("reciprocal"), String("floor"), String("ceil"), String("round"), String("sign"),
    ]
    for k in range(len(names)):  # small-loop(thirteen operations of two numbers)
        var said = _said(names[k])
        var g = _gradient(names[k])
        require(len(g) == 2, names[k] + ": the gradient has not two values")
        var none = g[0] == Float32(0) and g[1] == Float32(0)
        var every = g[0] != Float32(0) and g[1] != Float32(0)
        require(said == "zero" if k >= 9 else said == "yes", names[k] + ": validate says " + said)
        require(none if k >= 9 else every, names[k] + ": the backward gives (" + String(g[0]) + ", " + String(g[1]) + ")")


def test_a_refusal_holds() raises:
    var s = ses_new(False)
    var p = 0
    try:
        var v = t32(s, _numbers(), ints2(1, 2))
        var z = t32(s, _numbers(), ints2(1, 2))
        p = prog_capture(s, ints2(v, z), ints1(t_sum(s, _function(s, v, z))))
        var order = _validate(p, _wrt(String("input0")))
        require(count_text(order, "\"status\": \"no\"") == 1, "validate does not refuse the order's gradient")
        require(count_text(order, "\"error\": \"UNSUPPORTED_GRADIENT\"") == 1, "no problem names the refused gradient")
        require(count_text(order, "\"valid\": false") == 1, "a refused gradient leaves the request valid")
        var argument = _validate(p, _wrt(String("input1")))
        require(count_text(argument, "\"status\": \"yes\"") == 1, "validate does not know the argument's rule")
        require(count_text(argument, "\"valid\": true") == 1, "a gradient that has a rule is not valid")
    finally:
        if p != 0:
            pb_free(p)
        pb_free(s)
    var r = ses_new(True)
    try:
        var loss = t_sum(r, _function(r, t32g(r, _numbers(), ints2(1, 2)), t32(r, _numbers(), ints2(1, 2))))
        require(has_words(backward_refusal(r, loss, False), "special.jv"), "the backward through the order is not refused by name")
        var z = t32g(r, _numbers(), ints2(1, 2))
        backward(r, t_sum(r, _function(r, t32(r, _numbers(), ints2(1, 2)), z)), False)
        require(len(f32_words(grad_bytes(r, z))) == 2, "the backward through the argument leaves no gradient")
    finally:
        pb_free(r)


def _answer(p: Int) raises -> List[UInt8]:
    var block = Block()
    block.f32(_numbers(), ints2(1, 2))
    return prog_out(prog_run(p, block), 0)


def test_nothing_is_changed() raises:
    var s = ses_new(False)
    var p = 0
    try:
        var x = t32(s, _numbers(), ints2(1, 2))
        var w = t32(s, _numbers(), ints2(1, 2))
        var j = _function(s, w, x)
        p = prog_capture(s, ints1(x), ints1(op(s, "add", kab(op(s, "relu", kx("input", x)), j))))
        var before = _answer(p)
        _ = _validate(p, Kw())
        var training = Kw()
        training.put_bool("training", True)
        _ = _validate(p, training)
        _ = _validate(p, kw_text("device", String("gpu")))
        _ = _validate(p, kw_text("mode", String("fast")))
        require(same_bytes(before, _answer(p)), "a validated program answers other bytes")
    finally:
        if p != 0:
            pb_free(p)
        pb_free(s)


def test_what_is_refused() raises:
    var s = ses_new(False)
    var p = 0
    try:
        var x = t32(s, _numbers(), ints2(1, 2))
        var w = t32(s, _numbers(), ints2(1, 2))
        p = prog_capture(s, ints1(x), ints1(op(s, "add", kab(x, w))))
        require(has_words(call0_refusal(p, String("validate"), kw_text("device", String("tpu"))), "device must be 'gpu', 'cpu' or None"),
                "a device that is none is not refused")
        require(has_words(call0_refusal(p, String("validate"), kw_text("mode", String("exact"))), "mode must be 'identical', 'fast' or None"),
                "a mode that is none is not refused")
        require(count_text(_validate(p, Kw()), "\"valid\": true") == 1, "the program is not valid as captured")
        _ = call0(s, String("free"), kx("h", w))
        var report = _validate(p, Kw())
        require(count_text(report, "\"valid\": false") == 1, "a program whose parameter was freed is valid")
        require(count_text(report, "\"error\": \"INVALID_ARGUMENT\"") == 1, "no problem names the freed parameter")
    finally:
        var held = ints2(p, s)
        free_all(held)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
