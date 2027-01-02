# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SLOPES OF A SAVED PROGRAM AS A PROGRAM, ON ITS RECORD (lane w1354; the algebra is lane w1248's, moved here from optimize/program_slopes.mojo, which
keeps the JSON form the derivative rules hand on and the questions they ask). For the entries that derive a program from a caller's: the Jacobian as an
operator (operators/of_program.mojo), the sensitivity equation and the problems over scenarios (optimize/sensitivity_program.mojo, robust_program.mojo).

A LEAF: it imports the lowering's record (usermodel/lower.mojo) and the literals' list that record holds, and nothing of the rules, of a session or of the
verification, so a library that compiles it is not rebuilt with those.

THE REVERSE PASS IS usermodel/lower.mojo'S OWN, unchanged (optimize/program_slopes.mojo THE REVERSE PASS): the 'adjoint' form of f given a time and a state it
does not read. No operation's calculus is written here.

THE NUMBERS FLOAT32 ROUNDED (lane w1453; lane S18's task 1). A record's float64 numbers stand behind its words (`ProgramRecord.tail`) or beside it
(`UmRecord.given`). Every record made here keeps both: the adjoint form writes a node's NUMBER into its derivative and leaves all of them behind the derived
record (usermodel/lower.mojo `_adjoint_record`); the nodes `derived` and `record_arranged` add take no float word, so every float word keeps its index. A
derived record differentiated again (a second, a third derivative) therefore has the constants the program has, where it had their float32 words.

CARE: once per call, or per binding of a rule: a few passes over a small program's words. State: none. Unsafe memory operations: none."""
from autograd.program_literals import ProgramLiterals
from usermodel.lower import UmRecord, um_derived_record

# the record's operation codes (usermodel/lower.mojo _OPS_*)
comptime REC_MATMUL = 1
comptime REC_ADD = 2
comptime REC_SUB = 3
comptime REC_MUL = 4
comptime REC_RESHAPE = 14
comptime REC_RESHAPE_N = 33
comptime REC_CONCAT = 39
comptime REC_NARROW = 40
comptime REC_CALL = 310  # a call of a function of the library (Session.function)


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


def record_count(dims: List[Int]) -> Int:
    var n = 1
    for k in range(len(dims)):  # small-loop(a shape's axes)
        n *= dims[k]
    return n


def record_arranged(record: UmRecord, order: List[Int], still: Int) raises -> UmRecord:
    """`record` with its inputs in another order, input order[k] its k-th; input `still` (-1: none), which `order` leaves out, is 0 at every number (a
    parameter in its place)."""
    var r = ProgramRecord(record.ints)
    var params = record.params.copy()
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
        var dims = r.inputs[still].copy()
        var count = record_count(dims)
        place[still] = r.give_param(dims^)
        for _ in range(count):  # small-loop(one input's numbers)
            params.append(Float32(0))
    for k in range(len(r.nodes)):  # driver-loop: over a small program's nodes, once per call
        for j in range(len(r.nodes[k].refs)):  # small-loop(a node's operands)
            var rf = r.nodes[k].refs[j]
            if rf >= 0:
                r.nodes[k].refs[j] = place[rf] if rf < before else rf - before + len(order)
    if r.answer >= 0:
        r.answer = place[r.answer] if r.answer < before else r.answer - before + len(order)
    r.inputs = inputs^
    r.kinds = kinds^
    return UmRecord(r.words(), record.floats.copy(), params^, record.given.copy(), record.what.copy())


struct RecordSlopes(Movable):
    """The derived programs of one program (optimize/program_slopes.mojo's module note names them), each a record."""
    #: the numbers the program takes, over all its inputs, and how many it answers
    var numbers: Int
    var values: Int
    #: it calls functions of the library: it has no adjoint form, and `derived` is not asked
    var calls: Bool
    var _adjoint: UmRecord
    var _sizes: List[Int]  # by input

    def __init__(out self, base: UmRecord) raises:
        var plain = ProgramRecord(base.ints)
        self.values = record_count(plain.answer_dims)
        self._sizes = List[Int]()
        self.numbers = 0
        self.calls = False
        for k in range(len(plain.inputs)):  # small-loop(the program's inputs)
            self._sizes.append(record_count(plain.inputs[k]))
            self.numbers += self._sizes[k]
        for k in range(len(plain.nodes)):  # driver-loop: over a small program's nodes, once per binding
            if plain.nodes[k].code == REC_CALL:
                self.calls = True
        if self.calls:
            self._adjoint = UmRecord(List[Int64](), List[Float32](), List[Float32](), ProgramLiterals(), base.what.copy())
            return
        # f(t, y, v): two inputs before its own that nothing reads
        var wide = ProgramRecord(base.ints)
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
            UmRecord(wide.words(), base.floats.copy(), base.params.copy(), base.given.copy(), base.what.copy()), String("adjoint"))

    def weighed(self, first: Int, count: Int) raises -> UmRecord:
        """sum_i u_i d f_i / d v_j, j = first .. first + count - 1; u one more input behind the program's own."""
        return self.derived(-1, first, count, False, False)

    def _read(self, mut r: ProgramRecord, mut params: List[Float32], mut nodes: List[ProgramNode], n: Int, first: Int,
              count: Int) raises -> Int:
        """v_first .. as a row (1, count), 0 for a number past the last, put together from the inputs that hold them: nodes behind
        `nodes` of a record of `n` inputs. Its reference."""
        var pieces = List[Int]()
        var at = 0
        for k in range(len(self._sizes)):  # small-loop(the program's inputs)
            var size = self._sizes[k]
            if at < first + count and first < at + size:
                var begin = max(first - at, 0)
                var end = min(first + count - at, size)
                nodes.append(ProgramNode(REC_RESHAPE, [k], [1, size], 0))
                nodes.append(ProgramNode(REC_NARROW, [n + len(nodes) - 1], [1, 0, 2, begin, end - begin, 1], 0))
                pieces.append(n + len(nodes) - 1)
            at += size
        if len(pieces) == 0:
            raise Error("ValueError: a program's numbers are asked past its last")
        if first + count > at:
            var past = r.give_param([1, first + count - at])
            for _ in range(first + count - at):  # small-loop(the numbers past the last)
                params.append(Float32(0))
            pieces.append(past)
        nodes.append(ProgramNode(REC_CONCAT, pieces^, [1], 0))
        return n + len(nodes) - 1

    def derived(self, i: Int, first: Int, count: Int, about: Bool, centred: Bool) raises -> UmRecord:
        """Seeded with e_i, or (i -1) with an input u; times (v_j - c_j) with `about`, c an input where `centred`."""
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
            # [0 | -u | 0], the parts before and behind a slice of the longer one; no node here takes a float word
            var none = r.give_param([max(m, self.numbers)])
            for _ in range(max(m, self.numbers)):  # small-loop(the state's numbers)
                params.append(Float32(0))
            nodes.append(ProgramNode(REC_NARROW, [none], [0, 0, 2, 0, m, 1], 0))
            nodes.append(ProgramNode(REC_NARROW, [none], [0, 0, 2, 0, self.numbers, 1], 0))
            nodes.append(ProgramNode(REC_SUB, [n, u_at], List[Int](), 0))
            nodes.append(ProgramNode(REC_CONCAT, [n, n + 2, n + 1], [0], 0))
            state = n + 3
        var prefix = len(nodes)
        for k in range(len(r.nodes)):  # driver-loop: over a small program's nodes, once per binding
            var node = r.nodes[k].copy()
            for j in range(len(node.refs)):  # small-loop(a node's operands)
                node.refs[j] = _moved(node.refs[j], before, n, prefix, time, state)
            nodes.append(node^)
        var whole = _moved(r.answer, before, n, prefix, time, state)
        # the part that is asked: d f / d v_j stands at 2 m + j
        nodes.append(ProgramNode(REC_RESHAPE, [whole], [1, big], 0))
        var held = min(count, self.numbers - first)
        nodes.append(ProgramNode(REC_NARROW, [n + len(nodes) - 1], [1, 0, 2, 2 * m + first, held, 1], 0))
        if held < count:  # (0 for a number past the last)
            var past = r.give_param([1, count - held])
            for _ in range(count - held):  # small-loop(the numbers past the last)
                params.append(Float32(0))
            nodes.append(ProgramNode(REC_CONCAT, [n + len(nodes) - 1, past], [1], 0))
        var made = n + len(nodes) - 1
        if about:
            var line = self._read(r, params, nodes, n, first, count)
            if centred:
                nodes.append(ProgramNode(REC_RESHAPE, [c_at], [1, count], 0))
                nodes.append(ProgramNode(REC_SUB, [line, n + len(nodes) - 1], List[Int](), 0))
                line = n + len(nodes) - 1
            nodes.append(ProgramNode(REC_MUL, [made, line], List[Int](), 0))
            made = n + len(nodes) - 1
        nodes.append(ProgramNode(REC_RESHAPE_N, [made], [0, count], 0))
        r.nodes = nodes^
        r.answer = n + len(r.nodes) - 1
        r.answer_dims = [count]
        return UmRecord(r.words(), self._adjoint.floats.copy(), params^, self._adjoint.given.copy(), self._adjoint.what.copy())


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
