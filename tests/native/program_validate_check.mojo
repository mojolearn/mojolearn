# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""PROGRAM.VALIDATE HELD AGAINST WHAT RUNS, through the C functions (lane w1213; autograd/program_validate.mojo): a program
it calls valid runs, and one it calls invalid is refused by the run in the same words. What a backward does with each
operand of every session operation is held in the core, operation by operation: checks/native_tests/op_facts_rows.mojo.

  test_a_gradient_refused  special.jv(v, z), a gradient asked of v: validate says 'no' of v, naming the function, in the words
                           the backward through the order is refused with; of z it says 'yes', and that backward runs
  test_a_session_refused   x w, and whether a generation goes on (lm_alive), which a recording session refuses: the program is
                           valid and runs; its training is not valid, in the words the operation is refused with there
  test_a_call_on_the_cpu   special.jv(1, z, device='cpu'): valid, runs, and a run on a GPU is said to leave it for the CPU
  test_nothing_is_changed  a program answers the same bytes before and after it was validated in every way
  test_what_is_refused     a device and a mode that are none; a parameter freed after the capture is a problem of the report,
                           INVALID_ARGUMENT, in the words the run of the program is refused with
Light: two numbers an operation; serial (one session after another)."""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from native.parity_b_common import Kw, f64s, has_words, pb_free, texts_of
from native.parity_c_common import Block, call0, call0_refusal, field_at, ints1, ints2, kw_text, put_ints
from native.parity_c_common2 import (
    backward, backward_refusal, count_text, f32_words, free_all, grad_bytes, kab, kx, op, op_refusal, prog_capture, prog_out,
    prog_run, same_bytes, ses_new, t32, t32g, t_ids, t_sum,
)


#: what each refusal says, read in the report and in the run's own refusal
comptime _NO_RULE_FOR_V = "the function 'special.jv' has no derivative rule that holds at this input: the rule gives no gradient with respect to 'v', which requires one"
comptime _SESSION_WORDS = "lm_alive runs in an inference session (Session(record=False))"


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


def _training() -> Kw:
    var kw = Kw()
    kw.put_bool("training", True)
    return kw^


def _numbers() -> List[Float32]:
    var x: List[Float32] = [0.5, 1.25]
    return x^


def _call(s: Int, arguments: String, inputs: List[Int]) raises -> Int:
    """special.jv as a node of the session: its answer's tensor."""
    var kw = kw_text("function", String("special.jv"))
    kw.put_text("arguments", arguments)
    put_ints(kw, "inputs", inputs)
    var fields = call0(s, String("function"), kw)
    var at = field_at(fields, String("outputs"))
    require(at >= 0, "special.jv answered no outputs")
    return Int(f64s(fields[at])[0])


def _function(s: Int, v: Int, z: Int) raises -> Int:
    return _call(s, String("{\"v\": {\"@input\": 0}, \"z\": {\"@input\": 1}}"), ints2(v, z))


def test_a_gradient_refused() raises:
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
        require(has_words(order, _NO_RULE_FOR_V), "the report does not say why")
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
        require(has_words(backward_refusal(r, loss, False), _NO_RULE_FOR_V),
                "the backward through the order is not refused in the report's words")
        var z = t32g(r, _numbers(), ints2(1, 2))
        backward(r, t_sum(r, _function(r, t32(r, _numbers(), ints2(1, 2)), z)), False)
        require(len(f32_words(grad_bytes(r, z))) == 2, "the backward through the argument leaves no gradient")
    finally:
        pb_free(r)


def _alive(s: Int) raises -> Kw:
    """lm_alive's arguments in session `s`: one token of one sequence whose generation has just begun."""
    var rows = op(s, "lm_rows", kx("batch_size", 1))
    var kw = kx("ids", t_ids(s, ints1(0), ints2(1, 1)))
    kw.put_int("rows", rows)
    return kw^


def test_a_session_refused() raises:
    var s = ses_new(False)
    var p = 0
    try:
        var x = t32(s, _numbers(), ints2(1, 2))
        var w = t32(s, _numbers(), ints2(1, 2))
        p = prog_capture(s, ints1(x), ints1(op(s, "mul", kab(op(s, "mul", kab(x, w)), op(s, "lm_alive", _alive(s))))))
        require(count_text(_validate(p, Kw()), "\"valid\": true") == 1, "a program that runs is not valid")
        var y = f32_words(_answer(p))
        # by hand: (0.5, 1.25) squared, times 1 (the sequence goes on)
        require(len(y) == 2 and y[0] == Float32(0.25) and y[1] == Float32(1.5625), "the program does not run")
        var report = _validate(p, _training())
        require(count_text(report, "\"valid\": false") == 1, "a training that a session refuses is valid")
        require(has_words(report, _SESSION_WORDS), "the report does not say that the operation runs in an inference session")
        require(count_text(report, "\"error\": \"UNSUPPORTED_OPERATION\"") == 1, "no problem names the operation")
    finally:
        if p != 0:
            pb_free(p)
        pb_free(s)
    var r = ses_new(True)
    try:
        require(has_words(op_refusal(r, "lm_alive", _alive(r)), _SESSION_WORDS),
                "a recording session does not refuse the operation in the report's words")
    finally:
        pb_free(r)


def test_a_call_on_the_cpu() raises:
    var s = ses_new(False)
    var p = 0
    try:
        var z = t32(s, _numbers(), ints2(1, 2))
        p = prog_capture(s, ints1(z), ints1(_call(
            s, String("{\"v\": 1.0, \"z\": {\"@input\": 0}, \"device\": \"cpu\"}"), ints1(z))))
        var there = _validate(p, kw_text("device", String("gpu")))
        require(count_text(there, "\"kind\": \"call\"") == 1, "a run on a GPU is not said to leave the call for the CPU")
        require(has_words(there, "the call asks for device='cpu'"), "the report does not say why the call runs on the CPU")
        require(count_text(_validate(p, Kw()), "\"valid\": true") == 1, "the program is not valid")
        var y = f32_words(_answer(p))
        # by hand, J_1(1/2): z / 2 - z^3 / 16 + z^5 / 384 = 0.2422684
        require(len(y) == 2 and abs(y[0] - Float32(0.2422684)) < Float32(1e-6), "the program does not run")
    finally:
        if p != 0:
            pb_free(p)
        pb_free(s)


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
        _ = _validate(p, _training())
        _ = _validate(p, kw_text("device", String("gpu")))
        _ = _validate(p, kw_text("mode", String("fast")))
        require(same_bytes(before, _answer(p)), "a validated program answers other bytes")
    finally:
        if p != 0:
            pb_free(p)
        pb_free(s)


def test_validated_before_its_first_run() raises:
    """The default run's description is made by validate where no run made it before: the run answers what it did."""
    var s = ses_new(False)
    var p = 0
    var q = 0
    try:
        var x = t32(s, _numbers(), ints2(1, 2))
        var y = op(s, "add", kab(op(s, "relu", kx("input", x)), op(s, "relu", kx("input", x))))
        p = prog_capture(s, ints1(x), ints1(y))
        q = prog_capture(s, ints1(x), ints1(y))
        _ = _validate(p, Kw())
        require(same_bytes(_answer(p), _answer(q)), "a program validated before its first run answers other bytes")
    finally:
        var held = ints2(p, q)
        free_all(held)
        pb_free(s)


def _run_refusal(p: Int) raises -> String:
    try:
        _ = _answer(p)
    except error:
        return String(error)
    return String("")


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
        require(has_words(report, "parameter0: ") and has_words(report, "freed"), "the report does not say which parameter")
        require(has_words(_run_refusal(p), "freed"), "the run does not refuse the freed parameter")
    finally:
        var held = ints2(p, s)
        free_all(held)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
