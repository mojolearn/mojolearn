# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""A SAVED PROGRAM CARRIES THE ESTIMATORS ITS NODES NAME (lane w1098; autograd/program_states.mojo): what no verify test can
state, because a verify table frees nothing between its calls. Each check saves a program through the C functions, frees or
changes what the program named, and loads the file into a session of its own.

  test_the_originals_are_freed        StandardScaler -> PCA -> LogisticRegression.decision_function, three fitted
                                      estimators of the caller's own. By hand: the rows (0, 0), (2, 0) have mean (1, 0) and
                                      deviation (1, 1 for the constant column), so they scale to (-1, 0), (1, 0); the one
                                      component is (1, 0), the scores -1, 1. With C = (1 + e) / 2 the weight w of the
                                      symmetric fit solves w = 2 C / (1 + e^w), which is 1, and the intercept is 0: the
                                      decisions are the scores. The row (4, 0) scales to 3 and decides 3.
  test_a_later_refit_does_not_reach   the same scaler fitted again, on (0, 20), between the save and the load: the loaded
                                      program answers the snapshot: (4 - 1) / 1 = 3
  test_an_object_the_program_changes  partial_fit called on the caller's own scaler (mean only) on (0, 2): mean 1. The save's
                                      report runs on made-up inputs, and leaves the caller's scaler at mean 1. The loaded
                                      program goes on from the snapshot: on (4, 4) the mean of (0, 2, 4, 4) is 2.5 and the
                                      answers are 1.5; its next run, on (4, 4) again, has mean 18 / 6 = 3 and answers 1. The
                                      caller's scaler is freed before the load
  test_a_pipeline_is_one_node         a fitted Pipeline(StandardScaler, MinMaxScaler) as a node by its saved words: the
                                      column (0, 4) scales to (-1, 1) and then to (0, 1); 8 scales to 3, and to (3 + 1) / 2 = 2
  test_a_program_names_a_program      optimize.least_squares over the saved program f(x) = x - 3, whose file is removed
                                      before the load: the solution is 3
  test_a_program_calls_a_program      q(x) = x + x with x's own weight beside it: q(x) = 2 x + 1; p(x) = q(x) + x = 3 x + 1 and
                                      r(x) = p(x) + x = 4 x + 1, each a call of "Program.run" on the caller's own Program. r is
                                      saved, every program and the session are freed, the file is loaded: (1, -2) answers
                                      (5, -7), and so does the program saved from the loaded one. Freeing the loaded program
                                      before its session frees what it carried, once
  test_programs_nested_too_deeply     programs that each call the one before: the call that would nest past the cap is refused
                                      in words
  test_the_two_columns_agree          a program saved by a session of the CPU and loaded by one of the library's own column,
                                      and the reverse: the same bytes
  test_refusals                       an estimator freed before the save; a state the library does not save (a Session that
                                      holds a tensor: Session.reset keeps the tensors its caller gave)
Light: two rows; serial (the sessions of one check follow each other)."""
from std.testing import TestSuite
from std.os import remove
from checks.native_tests.testsuite_base import require
from mojo_api.capi_extern import SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_TREE, TREE_LIST
from mojo_api.values import SchemaValue
from native.parity_a_files import drop_dir, scratch_dir
from native.parity_b_common import Kw, f64s, has_words, pb_call, pb_fit, pb_fit_labels, pb_free, pb_new
from native.parity_c_common import Block, call0, call0_refusal, field_at, ints1, ints2, kw_bool, kw_int, kw_text, put_ints
from native.parity_c_common2 import (
    f32_words, first_int, free_all, kab, op, prog_capture, prog_load, prog_out, prog_run, prog_save, same_bytes, t32,
)


def _session(device: String) raises -> Int:
    """An inference session; `device` "": the library's own column."""
    var kw = kw_bool("record", False)
    if device.byte_length() > 0:
        kw.put_text("device", device)
    return pb_new(String("Session"), kw)


def _listed(handle: Int) -> SchemaValue:
    """The list [the estimator] as one TREE (tests/native/session_fitted_object_check.mojo's)."""
    var v = SchemaValue(SCHEMA_VALUE_TREE, 0.0, String(""))
    var words: List[Int64] = [Int64(TREE_LIST | (1 << 8)), Int64(0), Int64(SCHEMA_VALUE_ESTIMATOR), Int64(handle)]
    v.exact = words^
    v.numbers = List[Float64](length=2, fill=0.0)
    var texts: List[String] = [String(""), String("")]
    v.texts = texts^
    return v^


def _node(s: Int, name: String, arguments: String, inputs: List[Int], own: Int = 0) raises -> List[Int]:
    """Session.function's outputs, as tensor ids; `own`: the caller's estimator the method is called on."""
    var kw = kw_text("function", name)
    if own != 0:
        kw.put_value("positional", _listed(own))
    kw.put_text("arguments", arguments)
    if len(inputs) > 0:
        put_ints(kw, "inputs", inputs)
    var fields = call0(s, String("function"), kw)
    var at = field_at(fields, String("outputs"))
    require(at >= 0, name + " answered no outputs")
    var ids = List[Int]()
    for v in f64s(fields[at]):  # small-loop(one call's outputs)
        ids.append(Int(v))
    return ids^


def _run(p: Int, values: List[Float32], rows: Int, cols: Int) raises -> List[UInt8]:
    var block = Block()
    block.f32(values, ints2(rows, cols))
    return prog_out(prog_run(p, block), 0)


def _is(got: List[UInt8], want: List[Float64], atol: Float64, what: String) raises:
    var values = f32_words(got)
    require(len(values) == len(want), what + ": " + String(len(values)) + " values, want " + String(len(want)))
    for i in range(len(want)):  # small-loop(a check's few values)
        var off = abs(Float64(values[i]) - want[i])
        require(off <= atol, what + ": value " + String(i) + " is " + String(values[i]) + ", want " + String(want[i]))


comptime ON_X = "{\"X\": {\"@input\": 0}}"
comptime STATE_AND_X = "{\"@state\": {\"@input\": 0}, \"X\": {\"@input\": 1}}"


def _two_rows() -> List[Float32]:
    var x: List[Float32] = [0.0, 0.0, 2.0, 0.0]
    return x^


def _chain(s: Int, scaler: Int, pca: Int, model: Int) raises -> Int:
    """The captured program x -> scaler -> PCA -> decision function, over two rows."""
    var x = t32(s, _two_rows(), ints2(2, 2))
    var scaled = _node(s, String("StandardScaler.transform"), String(ON_X), ints1(x), scaler)[0]
    var scores = _node(s, String("PCA.transform"), String(ON_X), ints1(scaled), pca)[0]
    var decided = _node(s, String("LogisticRegression.decision_function"), String(ON_X), ints1(scores), model)[0]
    return prog_capture(s, ints1(x), ints1(decided))


def _on(device: String) -> Kw:
    """The settings that put an estimator on `device` ("": the library's own column)."""
    var kw = Kw()
    if device.byte_length() > 0:
        kw.put_text("device", device)
    return kw^


def _fitted_chain(device: String) raises -> List[Int]:
    """The three estimators, fitted one after another on the two rows."""
    var made = List[Int]()
    made.append(pb_new(String("StandardScaler"), _on(device)))
    pb_fit(made[0], _two_rows(), 2, 2, List[Float32]())
    var one = _on(device)
    one.put_int("n_components", 1)
    made.append(pb_new(String("PCA"), one))
    var scaled: List[Float32] = [-1.0, 0.0, 1.0, 0.0]
    pb_fit(made[1], scaled, 2, 2, List[Float32]())
    var kw = _on(device)
    kw.put_float("C", 1.8591409142295225)  # (1 + e) / 2
    kw.put_float("tol", 1e-8)
    made.append(pb_new(String("LogisticRegression"), kw))
    var scores: List[Float32] = [-1.0, 1.0]
    var y: List[Float32] = [0.0, 1.0]
    pb_fit_labels(made[2], scores, 2, 1, y, 1)
    return made^


def test_the_originals_are_freed() raises:
    var directory = scratch_dir(String("w1098-freed"))
    var path = directory + "/chain.program"
    try:
        var made = _fitted_chain(String(""))
        var s = _session(String(""))
        var p = _chain(s, made[0], made[1], made[2])
        var before = _run(p, _two_rows(), 2, 2)
        prog_save(p, path, False)
        var gone: List[Int] = [p, s, made[0], made[1], made[2]]
        free_all(gone)
        var t = _session(String(""))
        var q = prog_load(t, path)
        var after = _run(q, _two_rows(), 2, 2)
        var far: List[Float32] = [4.0, 0.0, 1.0, 0.0]
        var asked = _run(q, far, 2, 2)
        # a loaded program is saved again from the states it rebuilt
        var second = directory + "/again.program"
        prog_save(q, second, False)
        var held: List[Int] = [q, t]
        free_all(held)
        var u = _session(String(""))
        var r = prog_load(u, second)
        var again = _run(r, _two_rows(), 2, 2)
        var last: List[Int] = [r, u]
        free_all(last)
        var want: List[Float64] = [-1.0, 1.0]
        _is(before, want, 1e-3, String("the captured program"))
        require(same_bytes(before, after), "the loaded program answers other bytes than the one that was saved")
        require(same_bytes(before, again), "the program saved from a loaded one answers other bytes")
        var want_far: List[Float64] = [3.0, 0.0]
        _is(asked, want_far, 3e-3, String("the loaded program on (4, 0), (1, 0)"))
    finally:
        drop_dir(directory)


def test_a_later_refit_does_not_reach_the_file() raises:
    var directory = scratch_dir(String("w1098-refit"))
    var path = directory + "/scaler.program"
    try:
        var scaler = pb_new(String("StandardScaler"), Kw())
        var x: List[Float32] = [0.0, 2.0]
        pb_fit(scaler, x, 2, 1, List[Float32]())
        var s = _session(String(""))
        var h = t32(s, x, ints2(2, 1))
        var p = prog_capture(s, ints1(h), _node(s, String("StandardScaler.transform"), String(ON_X), ints1(h), scaler))
        prog_save(p, path, False)
        var other: List[Float32] = [0.0, 20.0]
        pb_fit(scaler, other, 2, 1, List[Float32]())
        var t = _session(String(""))
        var q = prog_load(t, path)
        var asked: List[Float32] = [4.0, 1.0]
        var got = _run(q, asked, 2, 1)
        var held: List[Int] = [q, t, p, s, scaler]
        free_all(held)
        var want: List[Float64] = [3.0, 0.0]
        _is(got, want, 1e-6, String("the snapshot's transform"))
    finally:
        drop_dir(directory)


def test_an_object_the_program_changes() raises:
    var directory = scratch_dir(String("w1098-own"))
    var path = directory + "/own.program"
    try:
        var scaler = pb_new(String("StandardScaler"), kw_bool("with_std", False))
        var x: List[Float32] = [0.0, 2.0]
        var s = _session(String(""))
        var h = t32(s, x, ints2(2, 1))
        var changed = _node(s, String("StandardScaler.partial_fit"), String(ON_X), ints1(h), scaler)[0]
        var y = _node(s, String("StandardScaler.transform"), String(STATE_AND_X), ints2(changed, h))
        var p = prog_capture(s, ints1(h), y)
        prog_save(p, path, True)  # (with the report, whose run is on made-up inputs)
        var kept = f64s(pb_call(scaler, String("transform"), x, 2, 1)[0])
        var gone: List[Int] = [p, s, scaler]
        free_all(gone)
        var t = _session(String(""))
        var q = prog_load(t, path)
        var fours: List[Float32] = [4.0, 4.0]
        var first = _run(q, fours, 2, 1)
        var second = _run(q, fours, 2, 1)
        var held: List[Int] = [q, t]
        free_all(held)
        require(abs(kept[0] + 1.0) <= 1e-6 and abs(kept[1] - 1.0) <= 1e-6,
                "the save changed the caller's own scaler: it transforms (0, 2) to " + String(kept[0]) + ", "
                + String(kept[1]))
        var want: List[Float64] = [1.5, 1.5]
        _is(first, want, 1e-6, String("the loaded program's first run"))
        var want_next: List[Float64] = [1.0, 1.0]
        _is(second, want_next, 1e-6, String("the loaded program's second run"))
    finally:
        drop_dir(directory)


def _state_words(s: Int, state: Int) raises -> String:
    """The list a node takes a saved state by: Session.function_value's int64 words, exactly."""
    var fields = call0(s, String("function_value"), kw_int("h", state))
    var at = field_at(fields, String("array"))
    require(at >= 0, "function_value of a state answered no array")
    ref data = fields[at].data
    var text = String("[")
    for w in range(len(data) // 8):  # small-loop(a small state's words)
        var word = 0
        for b in range(8):  # small-loop(one word's bytes)
            word |= Int(data[8 * w + b]) << (8 * b)
        text += (", " if w > 0 else "") + String(word)
    return text + "]"


def test_a_pipeline_is_one_node() raises:
    var directory = scratch_dir(String("w1098-pipeline"))
    var path = directory + "/pipeline.program"
    try:
        var s = _session(String(""))
        var x: List[Float32] = [0.0, 4.0]
        var h = t32(s, x, ints2(2, 1))
        var made = _node(s, String("Pipeline"), String("{\"@new\": {\"steps\": [[\"scale\", {\"@make\": \"StandardScaler\"}], "
                         + "[\"unit\", {\"@make\": \"MinMaxScaler\"}]]}}"), List[Int]())[0]
        var fitted = _node(s, String("Pipeline.fit"), String(STATE_AND_X), ints2(made, h))[0]
        var words = _state_words(s, fitted)
        var by_words = String("{\"@state\": {\"@make\": \"Pipeline\", \"@state\": ") + words + "}, \"X\": {\"@input\": 0}}"
        # two nodes that name one state, joined: the file holds it once
        var a = _node(s, String("Pipeline.transform"), by_words, ints1(h))[0]
        var b = _node(s, String("Pipeline.transform"), by_words, ints1(h))[0]
        var p = prog_capture(s, ints1(h), ints1(op(s, "add", kab(a, b))))
        prog_save(p, path, False)
        var gone: List[Int] = [p, s]
        free_all(gone)
        var t = _session(String(""))
        var q = prog_load(t, path)
        var asked: List[Float32] = [0.0, 8.0]
        var got = _run(q, asked, 2, 1)
        var held: List[Int] = [q, t]
        free_all(held)
        var want: List[Float64] = [0.0, 4.0]  # (twice 0 and twice 2)
        _is(got, want, 1e-6, String("the loaded Pipeline"))
    finally:
        drop_dir(directory)


def test_a_program_names_a_program() raises:
    var directory = scratch_dir(String("w1098-program"))
    var model = directory + "/model.program"
    var path = directory + "/solve.program"
    try:
        var s = _session(String(""))
        var x = t32(s, List[Float32](length=1, fill=Float32(0.0)), ints2(1, 1))
        var three = t32(s, List[Float32](length=1, fill=Float32(3.0)), ints2(1, 1))
        var f = prog_capture(s, ints1(x), ints1(op(s, "sub", kab(x, three))))
        prog_save(f, model, False)
        var start = t32(s, List[Float32](length=1, fill=Float32(1.0)), ints2(1, 1))
        var flat_kw = kw_int("input", start)
        put_ints(flat_kw, "shape", ints1(1))
        var flat = op(s, "reshape", flat_kw)
        var solved = _node(s, String("optimize.least_squares"), String("{\"fun\": {\"@make\": \"UserObjective\", \"program\": \"")
                           + model + "\"}, \"x0\": {\"@input\": 0}}", ints1(flat))[0]
        var p = prog_capture(s, ints1(start), ints1(solved))
        var one = List[Float32](length=1, fill=Float32(1.0))
        var before = _run(p, one, 1, 1)
        prog_save(p, path, False)
        var gone: List[Int] = [p, f, s]
        free_all(gone)
        remove(model)
        var t = _session(String(""))
        var q = prog_load(t, path)
        var after = _run(q, one, 1, 1)
        var held: List[Int] = [q, t]
        free_all(held)
        var want: List[Float64] = [3.0]
        _is(after, want, 1e-4, String("the root of x - 3"))
        require(same_bytes(before, after), "the loaded solve answers other bytes than the one that was saved")
    finally:
        drop_dir(directory)


comptime ON_ARRAYS = "{\"arrays\": {\"@input\": 0}}"


def _calls(s: Int, inner: Int, x: Int) raises -> Int:
    """The captured program x -> inner(x) + x, `inner` a Program of the caller's own."""
    var y = _node(s, String("Program.run"), String(ON_ARRAYS), ints1(x), inner)[0]
    return prog_capture(s, ints1(x), ints1(op(s, "add", kab(y, x))))


def test_a_program_calls_a_program() raises:
    var directory = scratch_dir(String("w1098a-calls"))
    var path = directory + "/calls.program"
    var second = directory + "/again.program"
    try:
        var s = _session(String(""))
        var given: List[Float32] = [1.0, -2.0]
        var x = t32(s, given, ints2(2, 1))
        var one = t32(s, List[Float32](length=2, fill=Float32(1.0)), ints2(2, 1))
        var twice = op(s, "add", kab(x, x))
        var q = prog_capture(s, ints1(x), ints1(op(s, "add", kab(twice, one))))
        var p = _calls(s, q, x)
        var r = _calls(s, p, x)
        var before = _run(r, given, 2, 1)
        prog_save(r, path, True)
        var gone: List[Int] = [r, p, q, s]
        free_all(gone)
        var t = _session(String(""))
        var loaded = prog_load(t, path)
        var after = _run(loaded, given, 2, 1)
        prog_save(loaded, second, False)
        pb_free(loaded)
        var once_more = prog_load(t, second)
        var again = _run(once_more, given, 2, 1)
        var held: List[Int] = [once_more, t]
        free_all(held)
        var want: List[Float64] = [5.0, -7.0]
        _is(before, want, 0.0, String("the captured program"))
        _is(after, want, 0.0, String("the loaded program"))
        _is(again, want, 0.0, String("the program saved from the loaded one"))
    finally:
        drop_dir(directory)


def test_programs_nested_too_deeply() raises:
    var s = _session(String("cpu"))
    var given: List[Float32] = [1.0]
    var x = t32(s, given, ints2(1, 1))
    var programs = List[Int]()
    programs.append(prog_capture(s, ints1(x), ints1(op(s, "add", kab(x, x)))))
    var said = String("")
    while len(programs) < 40 and said.byte_length() == 0:  # small-loop(programs of one node each, up to the cap)
        try:
            programs.append(_calls(s, programs[len(programs) - 1], x))
        except error:
            said = String(error)
    var depth = len(programs)
    programs.append(s)
    free_all(programs)
    require(depth > 8, "only " + String(depth) + " programs could call one another: " + said)
    require(has_words(said, "nest too deeply"), "40 programs that call one another were not refused: " + said)


def _carried_over(first: String, second: String, word: String) raises -> List[UInt8]:
    """The chain saved by a session on device `first` and run by one on `second`."""
    var directory = scratch_dir(word)
    try:
        var made = _fitted_chain(first)
        var s = _session(first)
        var p = _chain(s, made[0], made[1], made[2])
        prog_save(p, directory + "/chain.program", False)
        var gone: List[Int] = [p, s, made[0], made[1], made[2]]
        free_all(gone)
        var t = _session(second)
        var q = prog_load(t, directory + "/chain.program")
        var got = _run(q, _two_rows(), 2, 2)
        var held: List[Int] = [q, t]
        free_all(held)
        return got^
    finally:
        drop_dir(directory)


def test_the_two_columns_agree() raises:
    var from_cpu = _carried_over(String("cpu"), String(""), String("w1098-from-cpu"))
    var to_cpu = _carried_over(String(""), String("cpu"), String("w1098-to-cpu"))
    var want: List[Float64] = [-1.0, 1.0]
    _is(from_cpu, want, 1e-3, String("a program saved on the CPU"))
    require(same_bytes(from_cpu, to_cpu), "the two columns answer other bytes for one saved program")


def test_refusals() raises:
    var directory = scratch_dir(String("w1098-refusals"))
    var path = directory + "/refused.program"
    try:
        var scaler = pb_new(String("StandardScaler"), Kw())
        var s = _session(String(""))
        var x: List[Float32] = [0.0, 2.0]
        var h = t32(s, x, ints2(2, 1))
        var changed = _node(s, String("StandardScaler.fit"), String(ON_X), ints1(h), scaler)[0]
        var p = prog_capture(s, ints1(h), _node(s, String("StandardScaler.transform"), String(STATE_AND_X), ints2(changed, h)))
        pb_free(scaler)
        var kw = kw_text("path", path)
        kw.put_bool("verify", False)
        var freed = call0_refusal(p, String("save"), kw)
        require(has_words(freed, "StandardScaler.fit is made on no longer exists"), "an estimator freed before the save: "
                + freed)
        # a Session that holds a tensor is no state a file can carry
        var other = _session(String(""))
        _ = t32(other, x, ints2(2, 1))
        var token = _node(s, String("Session.reset"), String("{}"), List[Int](), other)
        var g = prog_capture(s, ints1(h), token)
        var unsaved = call0_refusal(g, String("save"), kw)
        require(has_words(unsaved, "is made on a Session whose state has no saved form"), "a state without a saved form: "
                + unsaved)
        var held: List[Int] = [g, p, s, other]
        free_all(held)
    finally:
        drop_dir(directory)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
