# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SLOPES OF A SAVED PROGRAM AS A PROGRAM (lane w1248, 2026-12-31), for the derivative rules of the functions that call a
user's program many times (the quadratures: optimize/rules_quadrature.mojo; ndimage's functions of a window: optimize/rules_program_windows.mojo).
The derivative of an integral, or of a filter, in a number its program reads is the same function of the program's own derivative; so
a rule asks THE SAME FUNCTION, over a program that answers the derivative and takes what the saved one takes.

For a program f of m values over N numbers v (its inputs one behind another, each row by row) `ProgramSlopes` writes
  slopes(i, first, count)     d f_i / d v_j, j = first .. first + count - 1: `count` values
  slopes_weighed(first, count)   sum_i u_i d f_i / d v_j, u one more input of m values behind the others
  moment(i, j)                (v_j - c) d f_i / d v_j, one value; c one more input of one value behind the others
  moments_weighed(first, count)  sum_i u_i (v_j - c_j) d f_i / d v_j, u and then c, `count` values, behind the others
(a j past the last number: 0), each as the JSON of a UserObjective's `program`: the three lists of its words (autograd/program_states.mojo), a value the session's
nodes, the saved programs and the library's functions take as they take a path.

THE REVERSE PASS IS usermodel/lower.mojo'S OWN, unchanged: the 'adjoint' form of a record, which answers [f | -(df/dy)' a | -(df/dq)' a]
for f(t, y, q). f is given a time t and a state y of m values that it does not read, so every number of its own is a q; the form's
input [y | a | q] is then a constant, a = -e_i, or made of -u, and the part of its answer that is asked is cut out by a matrix of 0 and
1, as the form itself cuts. No operation's calculus is written here. THE PASS ON THE RECORD'S WORDS is optimize/record_slopes.mojo's, a leaf that the
libraries' entries compile too (lane w1354); here are the JSON of it and the questions the rules ask.

A PROGRAM THAT CALLS FUNCTIONS OF THE LIBRARY (lane w1265; `called`) has no adjoint form: each of the six is then the list [form, path] of
optimize/points_form.mojo, which the functions that evaluate a program at many points answer by pulls of the saved one. The functions of
ndimage take no such program, so a rule that wants its values or slopes at a few places asks `ProgramQuestion`.

CARE: once per binding of a rule: a few passes over a small program's words. State: none. Unsafe memory operations: none."""
from core.json_schema_value import json_schema_value
from core.native_json_value import JSON_STRING, JsonDoc, json_count, json_float_text, json_item, json_kind, json_parse, json_string
from autograd.function_rule_kit import RuleProgram, rule_mark
from autograd.program_literals import ProgramLiterals
from core.verify_c import verify_c_function_describe, verify_c_function_find, verify_c_function_output
from optimize.points_form import ABOUT_CENTRE, ABOUT_NONE, ABOUT_ZERO, points_form_word
from optimize.record_slopes import REC_CALL, REC_RESHAPE_N, ProgramRecord, RecordSlopes, record_count
from optimize.rule_arguments import rule_objective
from usermodel.lower import UmRecord, um_record_file


def program_loaded(program: String) raises -> UmRecord:
    """The record of `program`, the JSON of a path or of the three lists (optimize/rule_arguments.mojo `rule_program_of`)."""
    var doc = JsonDoc()
    var root = json_parse(doc, List[UInt8](program.as_bytes()))
    if json_kind(doc, root) == JSON_STRING:
        return um_record_file(json_string(doc, root))
    var ints = List[Int64]()
    var floats = List[Float32]()
    var params = List[Float32]()
    var who = String("Session.function")
    for part in range(3):  # small-loop(the three lists)
        var words = json_item(doc, root, part)
        for k in range(json_count(doc, words)):  # driver-loop: over a small program's words, once per binding
            var value = json_schema_value(doc, json_item(doc, words, k), who, String("program"))
            if part == 0:
                ints.append(value.integer)
            elif part == 1:
                floats.append(Float32(value.number))
            else:
                params.append(Float32(value.number))
    return UmRecord(ints^, floats^, params^, ProgramLiterals(), String("the program given"))


def program_words(record: UmRecord) raises -> String:
    """A record as the JSON `program_loaded` reads, for a rule that made it."""
    return _text(record.ints, record.floats, record.params)


def program_sized(program: String, lengths: List[Int]) raises -> String:
    """`program` over vectors of `lengths` numbers, one an input, whatever it was captured with: the record with its inputs' extents changed,
    from which every other shape follows as in the lowering (usermodel/lower.mojo `um_lower_record_sized`). The program itself where the
    counts are its own; "" of one with other inputs, with a matrix of another count, or that calls functions of the library."""
    var base = program_loaded(program)
    var r = ProgramRecord(base.ints)
    if len(r.inputs) != len(lengths):
        return String("")
    var same = True
    var lines = True
    for k in range(len(lengths)):  # small-loop(the program's inputs)
        same = same and record_count(r.inputs[k]) == lengths[k]
        lines = lines and len(r.inputs[k]) == 1 and lengths[k] > 0
    if same:
        return program.copy()
    for k in range(len(r.nodes)):  # driver-loop: over a small program's nodes, once per binding
        lines = lines and r.nodes[k].code != REC_CALL
    if not lines:
        return String("")
    for k in range(len(lengths)):  # small-loop(as above)
        r.inputs[k] = [lengths[k]]
    return _text(r.words(), base.floats, base.params)


struct ProgramSlopes(Movable):
    """The derived programs of one saved program (module note)."""
    #: the numbers the program takes, over all its inputs, and how many it answers
    var numbers: Int
    var values: Int
    var _own: RecordSlopes
    #: lane w1265: the program calls functions of the library (module note): the JSON of its path; else empty
    var called: String

    def __init__(out self, program: String) raises:
        var base = program_loaded(program)
        self._own = RecordSlopes(base)
        self.numbers = self._own.numbers
        self.values = self._own.values
        self.called = String("")
        if self._own.calls:
            if not program.startswith("\""):
                raise Error("ValueError: " + base.what + " calls functions of the library, and it is held here by its words (a "
                            + "program loaded from a file holds the programs it solves so): its derivative is taken from the file "
                            + "it was saved to, so give the UserObjective that path in the session that differentiates")
            self.called = program.copy()

    def slopes(self, i: Int, first: Int, count: Int) raises -> String:
        return self._derived(i, first, count, False, False)

    def slopes_weighed(self, first: Int, count: Int) raises -> String:
        return self._derived(-1, first, count, False, False)

    def moment(self, i: Int, j: Int) raises -> String:
        return self._derived(i, j, 1, True, True)

    def moment_about_zero(self, i: Int, j: Int) raises -> String:
        """v_j d f_i / d v_j, of a program that takes nothing more."""
        return self._derived(i, j, 1, True, False)

    def moments_weighed(self, first: Int, count: Int) raises -> String:
        return self._derived(-1, first, count, True, True)

    def _derived(self, i: Int, first: Int, count: Int, about: Bool, centred: Bool) raises -> String:
        """The program of the module note: seeded with e_i, or (i -1) with an input u; times (v_j - c_j) with `about`, c an input where
        `centred`."""
        if self.called.byte_length() > 0:
            return (String("[\"") + points_form_word(i, first, count, ABOUT_NONE if not about else (ABOUT_CENTRE if centred else ABOUT_ZERO))
                    + "\", " + self.called + "]")
        return program_words(self._own.derived(i, first, count, about, centred))


def same_numbers(n: Int) -> String:
    """The program of one vector of n numbers that answers them: what a window reads, asked of the filter itself."""
    var size = String(n)
    return (String("[[1, 1, 1, ") + size + ", 0, 1, " + String(REC_RESHAPE_N) + ", 1, 0, 2, 0, " + size + ", 0, 1, 1, 1, " + size
            + "], [], [0.0]]")


def program_at_rows(mut p: RuleProgram, text: String, rows: Int, values: Int) raises -> Int:
    """The answers (rows, values) of the program `text` (a JSON value as above) at each row of `rows` (count, numbers), the numbers
    it takes: one window a row of ndimage.vectorized_filter, which evaluates a program at many places side by side, in 64-bit
    arithmetic."""
    var count = p.dim(rows, 0)
    var members = rule_mark(String("input"), 0) + ", \"function\": " + rule_objective(String(""), text) + ", \"size\": [1, "
    members += String(p.dim(rows, 1)) + "], \"mode\": \"valid\""
    var dims: List[Int] = [count, 1]
    if values > 1:
        dims.append(values)
    var made = p.call(String("ndimage.vectorized_filter"), [rows], members, dims)
    return p.reshape(made, [count, values])


def program_calls(program: String) raises -> Bool:
    """Whether the saved program (the JSON of its path) calls functions of the library, so that it is asked by `ProgramQuestion`."""
    if not program.startswith("\""):
        return False  # (held by its words: `program_at_rows` runs it, or refuses it in the lowering's words)
    var record = ProgramRecord(program_loaded(program).ints)
    for k in range(len(record.nodes)):  # driver-loop: over a small program's nodes, once per binding
        if record.nodes[k].code == REC_CALL:
            return True
    return False


struct ProgramQuestion(Movable):
    """What a program that calls the library answers at each row of numbers, and its slopes there (lane w1265): the question of the solvers'
    rules (optimize/rules_solvers.mojo THE QUESTIONS), optimize.least_squares at the row with max_nfev 1, which evaluates the program and its
    exact derivative and takes no step: a call a row, a replay and `values` pulls each."""
    var values: Int  # (rows, values)
    var slopes: Int  # (rows, values, numbers)

    def __init__(out self, mut p: RuleProgram, program: String, rows: Int, values: Int) raises:
        var count = p.dim(rows, 0)
        var numbers = p.dim(rows, 1)
        var function = verify_c_function_find(String("optimize.least_squares"))
        var devices = 0
        var fun = -1
        var jac = -1
        for k in range(verify_c_function_describe(function, devices)):  # small-loop(the function's visible outputs)
            var kind = 0
            var name = verify_c_function_output(function, k, kind)
            if name == "fun":
                fun = k
            elif name == "jac":
                jac = k
        var members = String("\"fun\": ") + rule_objective(String(""), program) + ", " + rule_mark(String("x0"), 0) + ", \"max_nfev\": 1"
        var answered = List[Int]()
        var sloped = List[Int]()
        for t in range(count):  # driver-loop: over the places of the rule, once per binding
            var row = p.reshape(p.narrow(rows, 0, t, 1), [numbers])
            var asked = p.call(String("optimize.least_squares"), [row], members, [numbers])
            answered.append(p.reshape(p.output(asked, fun, [values]), [1, values]))
            sloped.append(p.reshape(p.output(asked, jac, [values, numbers]), [1, values, numbers]))
        self.values = p.join(answered, 0)
        self.slopes = p.join(sloped, 0)


def _text(xi: List[Int64], floats: List[Float32], params: List[Float32]) -> String:
    """The JSON of the three lists."""
    var text = String("[[")
    for k in range(len(xi)):  # driver-loop: over a small program's words, once per binding
        text += (", " if k > 0 else "") + String(xi[k])
    text += "], ["
    for k in range(len(floats)):  # driver-loop: as above
        text += (", " if k > 0 else "") + json_float_text(Float64(floats[k]))
    text += "], ["
    for k in range(len(params)):  # driver-loop: as above
        text += (", " if k > 0 else "") + json_float_text(Float64(params[k]))
    return text + "]]"
