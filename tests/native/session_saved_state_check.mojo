# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""A FITTED ESTIMATOR CARRIED FROM ONE SESSION TO ANOTHER AS WORDS (lane w887, 2026-12-25; autograd/member_node.mojo, "a
SAVED state"): what no verify test can state, because the words are the library's and go back into the text of the next
call's arguments. A StandardScaler is fitted on (0, 4) as nodes of one session (mean 2, deviation 2); Session.
function_value of its state answers the saved state; a second session makes a node of those words. By hand:
  - it transforms 8 to (8 - 2) / 2 = 3;
  - a fit on (0, 16) through it works on a state of its own: that one transforms 8 to (8 - 8) / 8 = 0, and the saved
    state still transforms 8 to 3;
  - the words end the session's reset: the same node called after Session.reset answers 3 again.
Refused in words: a count that is not the words', and a method of another class on the state.
Fail-proof: drop `target.changes and held.shared` in autograd/member_node.mojo `member_call`: the saved state is the one
the second fit changed, and its transform answers 0 where 3 is stated.
Light: two rows of one column; serial (the sessions of one check follow each other)."""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from native.parity_b_common import Kw, pb_free, has_words, f64s, ResultArray
from native.parity_c_common import call0, call0_refusal, field_at, kw_int, kw_text, put_ints, ints1, ints2
from native.parity_c_session import s_new, s_tensor, s_numpy
from mojo_api.capi_extern import MEMBER_F32  # a LINKED check: tools/ops/native_testsuite.sh `is_linked`

comptime ON_X = "{\"@state\": {\"@input\": 0}, \"X\": {\"@input\": 1}}"


def _function(s: Int, name: String, arguments: String, inputs: List[Int]) raises -> List[Int]:
    """Session.function's outputs, as tensor ids."""
    var fields = call0(s, String("function"), _keywords(name, arguments, inputs))
    var at = field_at(fields, String("outputs"))
    require(at >= 0, name + " answered no outputs")
    var ids = List[Int]()
    for v in f64s(fields[at]):  # small-loop(one call's outputs)
        ids.append(Int(v))
    return ids^


def _keywords(name: String, arguments: String, inputs: List[Int]) -> Kw:
    var kw = kw_text("function", name)
    kw.put_text("arguments", arguments)
    if len(inputs) > 0:
        put_ints(kw, "inputs", inputs)
    return kw^


def _column(s: Int, a: Float32, b: Float32) raises -> Int:
    var values: List[Float32] = [a, b]
    return s_tensor(s, values, ints2(2, 1))


def _state_text(s: Int, state: Int) raises -> String:
    """The arguments text of a node that is the saved state: function_value's int64 words, exactly."""
    var fields = call0(s, String("function_value"), kw_int("h", state))
    var at = field_at(fields, String("array"))
    require(at >= 0, "function_value of a state answered no array")
    ref data = fields[at].data
    var text = String("{\"@state\": [")
    var words = len(data) // 8
    for w in range(words):  # small-loop(a small state's words)
        var word = 0
        for b in range(8):  # small-loop(one word's bytes)
            word |= Int(data[8 * w + b]) << (8 * b)
        if w > 0:
            text += ", "
        text += String(word)
    text += "]}"
    return text^


def _transformed(s: Int, state: Int, x: Int) raises -> Float64:
    var y = _function(s, String("StandardScaler.transform"), String(ON_X), ints2(state, x))
    return s_numpy(s, y[0])[0]


def _is(got: Float64, want: Float64, what: String) raises:
    var off = got - want if got >= want else want - got
    require(off <= 1e-6, what + ": got " + String(got) + ", want " + String(want))


def check_saved_state() raises:
    var none = List[Int]()
    var text = String("")
    var one = s_new()
    try:
        var made = _function(one, String("StandardScaler"), String("{\"@new\": {}}"), none)
        var fitted = _function(one, String("StandardScaler.fit"), String(ON_X), ints2(made[0], _column(one, 0, 4)))
        text = _state_text(one, fitted[0])
    finally:
        pb_free(one)
    var s = s_new()
    try:
        var eight: List[Float32] = [8.0]
        var x = s_tensor(s, eight, ints2(1, 1))
        var saved = _function(s, String("StandardScaler"), text, none)
        _is(_transformed(s, saved[0], x), 3.0, "the saved state's transform")
        var again = _function(s, String("StandardScaler.fit"), String(ON_X), ints2(saved[0], _column(s, 0, 16)))
        _is(_transformed(s, again[0], x), 0.0, "the transform after a fit through the saved state")
        _is(_transformed(s, saved[0], x), 3.0, "the saved state after that fit")
        var other = call0_refusal(s, String("function"),
                                  _keywords(String("MinMaxScaler.transform"), String(ON_X), ints2(saved[0], x)))
        require(has_words(other, "of another class"), "a method of another class: " + other)
        var short = call0_refusal(s, String("function"),
                                  _keywords(String("StandardScaler"), String("{\"@state\": [100, 1]}"), none))
        require(has_words(short, "the words of a saved state"), "a count that is not the words': " + short)
        _ = call0(s, String("reset"), Kw())
        var after = _function(s, String("StandardScaler"), text, none)
        _is(_transformed(s, after[0], x), 3.0, "the saved state after reset")
    finally:
        pb_free(s)


def test_saved_state() raises:
    check_saved_state()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
