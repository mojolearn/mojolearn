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
1, as the form itself cuts. No operation's calculus is written here.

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
from optimize.rule_arguments import rule_objective
from usermodel.lower import UmRecord, um_derived_record, um_record_file

# the record's operation codes (usermodel/lower.mojo _OPS_*)
comptime _SUB = 3
comptime _MUL = 4
comptime _RESHAPE = 14
comptime _RESHAPE_N = 33
comptime _MATMUL = 1
comptime _CALL = 310  # a call of a function of the library (Session.function)


struct ProgramNode(Copyable, Movable):
    """One node of a record: its code, its references, its whole numbers, the count of its float words."""
    var code: Int
    var refs: List[Int]
    var ints: List[Int]
    var floats: Int

    def __init__(out self, code: Int, var refs: List[Int], var ints: List[Int], floats: Int):
        self.code = code
        self.refs = refs^
        self.ints = ints^
        self.floats = floats


struct ProgramRecord(Movable):
    """A record's words apart (usermodel/lower.mojo THE RECORD)."""
    var version: Int
    var inputs: List[List[Int]]      # each input's extents
    var kinds: List[Int]
    var params: List[List[Int]]      # each parameter's extents
    var param_kinds: List[Int]
    var nodes: List[ProgramNode]
    var answer: Int
    var answer_dims: List[Int]
    var tail: List[Int64]            # the numbers float32 rounded
    var at: Int

    def __init__(out self, xi: List[Int64]) raises:
        self.version = 0
        self.inputs = List[List[Int]]()
        self.kinds = List[Int]()
        self.params = List[List[Int]]()
        self.param_kinds = List[Int]()
        self.nodes = List[ProgramNode]()
        self.answer = 0
        self.answer_dims = List[Int]()
        self.tail = List[Int64]()
        self.at = 0
        self.version = self._word(xi)
        var n_in = self._word(xi)
        for _ in range(n_in):  # small-loop(the program's inputs)
            var dims = self._list(xi)
            self.inputs.append(dims^)
        if self.version != 1:
            for _ in range(n_in):  # small-loop(as above)
                var kind = self._word(xi)
                self.kinds.append(kind)
        var n_p = self._word(xi)
        for _ in range(n_p):  # small-loop(the program's parameters)
            var dims = self._list(xi)
            self.params.append(dims^)
        if self.version == 3:
            for _ in range(n_p):  # small-loop(as above)
                var kind = self._word(xi)
                self.param_kinds.append(kind)
        var count = self._word(xi)
        for _ in range(count):  # driver-loop: over a small program's nodes, once per binding
            var code = self._word(xi)
            var refs = self._list(xi)
            var ints = self._list(xi)
            var floats = self._word(xi)
            self.nodes.append(ProgramNode(code, refs^, ints^, floats))
        if self._word(xi) != 1:
            raise Error("ValueError: a program of one answer is differentiated here")
        self.answer = self._word(xi)
        self.answer_dims = self._list(xi)
        for k in range(self.at, len(xi)):  # small-loop(the numbers float32 rounded)
            self.tail.append(xi[k])

    def _word(mut self, xi: List[Int64]) raises -> Int:
        if self.at >= len(xi):
            raise Error("ValueError: a program's record ends early")
        var w = Int(xi[self.at])
        self.at += 1
        return w

    def _list(mut self, xi: List[Int64]) raises -> List[Int]:
        """A count, then so many words."""
        var made = List[Int]()
        var count = self._word(xi)
        for _ in range(count):  # small-loop(a node's operands or whole numbers)
            made.append(self._word(xi))
        return made^

    def words(self) -> List[Int64]:
        var xi = List[Int64]()
        xi.append(Int64(self.version))
        xi.append(Int64(len(self.inputs)))
        for k in range(len(self.inputs)):  # small-loop(the program's inputs)
            _put(xi, self.inputs[k])
        for k in range(len(self.kinds)):  # small-loop(as above)
            xi.append(Int64(self.kinds[k]))
        xi.append(Int64(len(self.params)))
        for k in range(len(self.params)):  # small-loop(the program's parameters)
            _put(xi, self.params[k])
        for k in range(len(self.param_kinds)):  # small-loop(as above)
            xi.append(Int64(self.param_kinds[k]))
        xi.append(Int64(len(self.nodes)))
        for k in range(len(self.nodes)):  # driver-loop: over a small program's nodes, once per binding
            xi.append(Int64(self.nodes[k].code))
            _put(xi, self.nodes[k].refs)
            _put(xi, self.nodes[k].ints)
            xi.append(Int64(self.nodes[k].floats))
        xi.append(Int64(1))
        xi.append(Int64(self.answer))
        _put(xi, self.answer_dims)
        for k in range(len(self.tail)):  # small-loop(the numbers float32 rounded)
            xi.append(self.tail[k])
        return xi^

    def give_input(mut self, var dims: List[Int]):
        """One more input behind the others. (No reference is moved: before any node reads one.)"""
        self.inputs.append(dims^)
        if self.version != 1:
            self.kinds.append(0)

    def give_param(mut self, var dims: List[Int]) -> Int:
        """One more parameter; its reference."""
        self.params.append(dims^)
        if self.version == 3:
            self.param_kinds.append(0)
        return -len(self.params)


def _put(mut xi: List[Int64], values: List[Int]):
    xi.append(Int64(len(values)))
    for k in range(len(values)):  # small-loop(a node's or a shape's words)
        xi.append(Int64(values[k]))


def _count(dims: List[Int]) -> Int:
    var n = 1
    for k in range(len(dims)):  # small-loop(a shape's axes)
        n *= dims[k]
    return n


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
    """A record as the JSON `program_loaded` reads, for a caller that holds it and no path."""
    return _text(ProgramRecord(record.ints), record.floats, record.params)


def program_arranged(program: String, order: List[Int], still: Int) raises -> UmRecord:
    """The record of `program` with its inputs in another order, input order[k] its k-th; input `still` (-1: none), which `order` leaves out, is
    0 at every number (a parameter in its place)."""
    var base = program_loaded(program)
    var r = ProgramRecord(base.ints)
    var before = len(r.inputs)
    var place = List[Int](length=before, fill=0)
    var inputs = List[List[Int]]()
    var kinds = List[Int]()
    for k in range(len(order)):  # small-loop(the program's inputs)
        place[order[k]] = k
        inputs.append(r.inputs[order[k]].copy())
        if r.version != 1:
            kinds.append(r.kinds[order[k]])
    if still >= 0:
        place[still] = r.give_param(r.inputs[still].copy())
        for _ in range(_count(r.inputs[still])):  # small-loop(one input's numbers)
            base.params.append(Float32(0))
    for k in range(len(r.nodes)):  # driver-loop: over a small program's nodes, once per call
        for j in range(len(r.nodes[k].refs)):  # small-loop(a node's operands)
            var rf = r.nodes[k].refs[j]
            if rf >= 0:
                r.nodes[k].refs[j] = place[rf] if rf < before else rf - before + len(order)
    if r.answer >= 0:
        r.answer = place[r.answer] if r.answer < before else r.answer - before + len(order)
    r.inputs = inputs^
    r.kinds = kinds^
    return UmRecord(r.words(), base.floats.copy(), base.params.copy(), ProgramLiterals(), base.what.copy())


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
        same = same and _count(r.inputs[k]) == lengths[k]
        lines = lines and len(r.inputs[k]) == 1 and lengths[k] > 0
    if same:
        return program.copy()
    for k in range(len(r.nodes)):  # driver-loop: over a small program's nodes, once per binding
        lines = lines and r.nodes[k].code != _CALL
    if not lines:
        return String("")
    for k in range(len(lengths)):  # small-loop(as above)
        r.inputs[k] = [lengths[k]]
    return _text(r, base.floats, base.params)


struct ProgramSlopes(Movable):
    """The derived programs of one saved program (module note)."""
    #: the numbers the program takes, over all its inputs, and how many it answers
    var numbers: Int
    var values: Int
    var _base: UmRecord
    var _adjoint: UmRecord
    var _sizes: List[Int]  # by input
    #: lane w1265: the program calls functions of the library (module note): the JSON of its path; else empty
    var called: String

    def __init__(out self, program: String) raises:
        self._base = program_loaded(program)
        var plain = ProgramRecord(self._base.ints)
        self.values = _count(plain.answer_dims)
        self._sizes = List[Int]()
        self.numbers = 0
        self.called = String("")
        for k in range(len(plain.inputs)):  # small-loop(the program's inputs)
            self._sizes.append(_count(plain.inputs[k]))
            self.numbers += self._sizes[k]
        for k in range(len(plain.nodes)):  # driver-loop: over a small program's nodes, once per binding
            if plain.nodes[k].code == _CALL:
                if not program.startswith("\""):
                    raise Error("ValueError: " + self._base.what + " calls functions of the library, and it is held here by its words (a "
                                + "program loaded from a file holds the programs it solves so): its derivative is taken from the file "
                                + "it was saved to, so give the UserObjective that path in the session that differentiates")
                self.called = program.copy()
                self._adjoint = UmRecord(List[Int64](), List[Float32](), List[Float32](), ProgramLiterals(), self._base.what.copy())
                return
        # f(t, y, v): two inputs before its own that nothing reads
        var wide = ProgramRecord(self._base.ints)
        wide.inputs = List[List[Int]]()
        wide.inputs.append([1])
        wide.inputs.append([self.values])
        for k in range(len(plain.inputs)):  # small-loop(as above)
            wide.inputs.append(plain.inputs[k].copy())
        if wide.version != 1:
            var kinds: List[Int] = [0, 0]
            for k in range(len(plain.kinds)):  # small-loop(as above)
                kinds.append(plain.kinds[k])
            wide.kinds = kinds^
        for k in range(len(wide.nodes)):  # driver-loop: over a small program's nodes, once per binding
            for j in range(len(wide.nodes[k].refs)):  # small-loop(a node's operands)
                if wide.nodes[k].refs[j] >= 0:
                    wide.nodes[k].refs[j] += 2
        if wide.answer >= 0:
            wide.answer += 2
        self._adjoint = um_derived_record(
            UmRecord(wide.words(), self._base.floats.copy(), self._base.params.copy(), ProgramLiterals(), self._base.what.copy()),
            String("adjoint"))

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

    def _read(self, mut r: ProgramRecord, mut params: List[Float32], mut nodes: List[ProgramNode], n: Int, first: Int,
              count: Int) raises -> Int:
        """v_first .. as a row (1, count), 0 for a number past the last, put together from the inputs that hold them: nodes behind
        `nodes` of a record of `n` inputs. Its reference."""
        var line = -1
        var at = 0
        for k in range(len(self._sizes)):  # small-loop(the program's inputs)
            var size = self._sizes[k]
            if at < first + count and first < at + size:
                var lay = r.give_param([size, count])
                for e in range(size):  # small-loop(one input's numbers, by what is asked)
                    for j in range(count):  # small-loop(as above)
                        params.append(Float32(1) if at + e == first + j else Float32(0))
                nodes.append(ProgramNode(_RESHAPE, [k], [1, size], 0))
                nodes.append(ProgramNode(_MATMUL, [n + len(nodes) - 1, lay], List[Int](), 0))
                var here = n + len(nodes) - 1
                if line >= 0:
                    nodes.append(ProgramNode(_ADD, [line, here], List[Int](), 0))
                    here += 1
                line = here
            at += size
        if line < 0:
            raise Error("ValueError: a program's numbers are asked past its last")
        return line

    def _derived(self, i: Int, first: Int, count: Int, about: Bool, centred: Bool) raises -> String:
        """The program of the module note: seeded with e_i, or (i -1) with an input u; times (v_j - c_j) with `about`, c an input where
        `centred`."""
        if self.called.byte_length() > 0:
            return (String("[\"") + points_form_word(i, first, count, ABOUT_NONE if not about else (ABOUT_CENTRE if centred else ABOUT_ZERO))
                    + "\", " + self.called + "]")
        var r = ProgramRecord(self._adjoint.ints)
        var params = self._adjoint.params.copy()
        var m = self.values
        var big = 2 * m + self.numbers
        var before = len(r.inputs)  # t, [y | a | q], then the program's own
        var own = before - 2
        var inputs = List[List[Int]]()
        var kinds = List[Int]()
        for k in range(own):  # small-loop(the program's inputs)
            inputs.append(r.inputs[k + 2].copy())
            if r.version != 1:
                kinds.append(r.kinds[k + 2])
        r.inputs = inputs^
        r.kinds = kinds^
        var u_at = -1
        var c_at = -1
        if i < 0:
            u_at = len(r.inputs)
            r.give_input([m])
        if centred:
            c_at = len(r.inputs)
            r.give_input([count])
        var n = len(r.inputs)
        # the time, 0, and the form's state: -e_i or -u in the place of a
        var time = r.give_param([1])
        params.append(Float32(0))
        var nodes = List[ProgramNode]()
        var state: Int
        if i >= 0:
            state = r.give_param([big])
            for e in range(big):  # small-loop(the state's numbers)
                params.append(Float32(-1) if e == m + i else Float32(0))
        else:
            var lay = r.give_param([m, big])
            for row in range(m):  # small-loop(the answer's values, by the state's numbers)
                for e in range(big):  # small-loop(as above)
                    params.append(Float32(-1) if e == m + row else Float32(0))
            nodes.append(ProgramNode(_RESHAPE, [u_at], [1, m], 0))
            nodes.append(ProgramNode(_MATMUL, [n, lay], List[Int](), 0))
            state = n + 1
        var prefix = len(nodes)
        for k in range(len(r.nodes)):  # driver-loop: over a small program's nodes, once per binding
            var node = r.nodes[k].copy()
            for j in range(len(node.refs)):  # small-loop(a node's operands)
                node.refs[j] = _moved(node.refs[j], before, n, prefix, time, state)
            nodes.append(node^)
        var whole = _moved(r.answer, before, n, prefix, time, state)
        # the part that is asked: d f / d v_j stands at 2 m + j
        var cut = r.give_param([big, count])
        for row in range(big):  # small-loop(the form's answer, by what is asked)
            for e in range(count):  # small-loop(as above)
                params.append(Float32(1) if row == 2 * m + first + e else Float32(0))
        nodes.append(ProgramNode(_RESHAPE, [whole], [1, big], 0))
        nodes.append(ProgramNode(_MATMUL, [n + len(nodes) - 1, cut], List[Int](), 0))
        var made = n + len(nodes) - 1
        if about:
            var line = self._read(r, params, nodes, n, first, count)
            if centred:
                nodes.append(ProgramNode(_RESHAPE, [c_at], [1, count], 0))
                nodes.append(ProgramNode(_SUB, [line, n + len(nodes) - 1], List[Int](), 0))
                line = n + len(nodes) - 1
            nodes.append(ProgramNode(_MUL, [made, line], List[Int](), 0))
            made = n + len(nodes) - 1
        nodes.append(ProgramNode(_RESHAPE_N, [made], [0, count], 0))
        r.nodes = nodes^
        r.answer = n + len(r.nodes) - 1
        r.answer_dims = [count]
        return _text(r, self._adjoint.floats, params)


comptime _ADD = 2


def _moved(rf: Int, before: Int, n: Int, prefix: Int, time: Int, state: Int) -> Int:
    """Reference rf of the adjoint form (`before` inputs: the time, the state, the program's own) in the derived program, whose `n`
    inputs begin with the program's own and whose nodes stand behind `prefix` new ones."""
    if rf < 0:
        return rf
    if rf == 0:
        return time
    if rf == 1:
        return state
    if rf < before:
        return rf - 2
    return rf - before + n + prefix


def same_numbers(n: Int) -> String:
    """The program of one vector of n numbers that answers them: what a window reads, asked of the filter itself."""
    var size = String(n)
    return (String("[[1, 1, 1, ") + size + ", 0, 1, " + String(_RESHAPE_N) + ", 1, 0, 2, 0, " + size + ", 0, 1, 1, 1, " + size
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
        if record.nodes[k].code == _CALL:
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


def _text(r: ProgramRecord, floats: List[Float32], params: List[Float32]) -> String:
    """The JSON of the three lists."""
    var xi = r.words()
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
