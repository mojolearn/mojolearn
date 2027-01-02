# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A PROGRAM BEING WRITTEN (usermodel/lower.mojo THE RECORD), for the method of lines: its inputs, its constants, its operations with their
numbers, each number's float64 kept beside its float32 word (autograd/program_literals.mojo), and a caller's program set inside it. Values
are matrices (rows, cols) but where a shape is named. Host, once a call, over a program's nodes; no state.

WIDE (lane S10c: dtype='float64'): the constants' float64 numbers are kept too, each that float32 does not hold, for an integrator that runs the
program in float64. They are two words of the record each, which every lowering reads: of a program for float32 they are not written."""
from autograd.program_literals import ProgramLiterals, program_literals_read
from core.d64_words import D64, dto_f32, dv
from core.host_column import host_items
from optimize.record_slopes import ProgramNode, ProgramRecord, record_count
from usermodel.lower import UmRecord

# the record's operation codes (usermodel/lower.mojo _OPS_*)
comptime _MATMUL = 1
comptime _ADD = 2
comptime _SUB = 3
comptime _MUL = 4
comptime _DIV = 5
comptime _SCALE = 12
comptime _TRANSPOSE = 13
comptime _RESHAPE = 14
comptime _FULL = 30
comptime _RESHAPE_N = 33
comptime _CONCAT = 39
comptime _NARROW = 40
comptime _RECIPROCAL = 64


struct MolGiven(Copyable, Movable):
    """A caller's program: its record's words (usermodel/lower.mojo `UmRecord`)."""

    var ints: List[Int64]
    var floats: List[Float32]
    var params: List[Float32]
    var given: ProgramLiterals
    var what: String

    def __init__(out self, record: UmRecord):
        self.ints = record.ints.copy()
        self.floats = record.floats.copy()
        self.params = record.params.copy()
        self.given = record.given.copy()
        self.what = record.what.copy()


struct MolRecord(Movable):
    """The record. A reference r >= 0 names input r or node r - inputs, r < 0 constant -r - 1. Every input is named before the first node."""

    var r: ProgramRecord
    var floats: List[Float32]
    var literals: ProgramLiterals
    var params: List[Float32]
    var wide: Bool
    var constants: ProgramLiterals  # of `params`, by their own index

    def __init__(out self, wide: Bool = False) raises:
        # (an empty record: version 1, no input, no constant, no node, one answer)
        var words: List[Int64] = [Int64(1), Int64(0), Int64(0), Int64(0), Int64(1), Int64(0), Int64(0)]
        self.r = ProgramRecord(words)
        self.floats = List[Float32]()
        self.literals = ProgramLiterals()
        self.params = List[Float32]()
        self.wide = wide
        self.constants = ProgramLiterals()

    # ---------------------------------------------------------------- the operations

    def node(mut self, code: Int, var refs: List[Int], var ints: List[Int]) -> Int:
        self.r.nodes.append(ProgramNode(code, refs^, ints^, 0))
        return len(self.r.inputs) + len(self.r.nodes) - 1

    def scaled(mut self, a: Int, factor: Float64) -> Int:
        """a times a number."""
        if factor == 1.0:
            return a
        self.literals.keep(len(self.floats), Float32(factor), factor)
        self.floats.append(Float32(factor))
        self.r.nodes.append(ProgramNode(_SCALE, [a], List[Int](), 1))
        return len(self.r.inputs) + len(self.r.nodes) - 1

    def filled(mut self, rows: Int, cols: Int, value: Float64) -> Int:
        self.literals.keep(len(self.floats), Float32(value), value)
        self.floats.append(Float32(value))
        self.r.nodes.append(ProgramNode(_FULL, List[Int](), [rows, cols], 1))
        return len(self.r.inputs) + len(self.r.nodes) - 1

    def plus(mut self, a: Int, b: Int) -> Int:
        return self.node(_ADD, [a, b], List[Int]())

    def less(mut self, a: Int, b: Int) -> Int:
        return self.node(_SUB, [a, b], List[Int]())

    def times(mut self, a: Int, b: Int) -> Int:
        return self.node(_MUL, [a, b], List[Int]())

    def over(mut self, a: Int, b: Int) -> Int:
        return self.node(_DIV, [a, b], List[Int]())

    def inverted(mut self, a: Int) -> Int:
        return self.node(_RECIPROCAL, [a], List[Int]())

    def product(mut self, a: Int, b: Int) -> Int:
        return self.node(_MATMUL, [a, b], List[Int]())

    def turned(mut self, a: Int) -> Int:
        return self.node(_TRANSPOSE, [a], List[Int]())

    def laid(mut self, a: Int, rows: Int, cols: Int) -> Int:
        """The same numbers as a matrix."""
        return self.node(_RESHAPE, [a], [rows, cols])

    def shaped(mut self, a: Int, dims: List[Int]) -> Int:
        """The same numbers in a program's own shape of them (of no axis: a vector of one)."""
        var ints: List[Int] = [0]
        if len(dims) == 0:
            ints.append(1)
        ints.extend(dims.copy())
        return self.node(_RESHAPE_N, [a], ints^)

    def rows_of(mut self, a: Int, first: Int, count: Int) -> Int:
        """Rows first .. first + count - 1 of a matrix."""
        return self.node(_NARROW, [a], [0, 0, 2, first, count, 1])

    def stacked(mut self, var parts: List[Int]) -> Int:
        """Matrices below one another."""
        return self.node(_CONCAT, parts^, [0])

    def summed(mut self, parts: List[Int]) -> Int:
        """The sum of values, in their order."""
        var total = parts[0]
        for k in range(1, len(parts)):  # small-loop(a stencil's or a scheme's terms)
            total = self.plus(total, parts[k])
        return total

    def constant(mut self, rows: Int, cols: Int, values: List[D64]) -> Int:
        """A matrix of numbers, row by row."""
        for k in range(len(values)):  # admission: a grid's or a stencil's numbers, once a call
            self.params.append(dto_f32(values[k]))
        if self.wide:
            var first = len(self.params) - len(values)
            for k in range(len(values)):  # admission: as above
                self.constants.keep(first + k, self.params[first + k], dv(values[k]))
        return self.r.give_param([rows, cols])

    def spread(mut self, rows: Int, cols: Int, values: List[D64], each: Int) -> Int:
        """A matrix whose number k, counted by rows, is values[(k // each) % len(values)]: an axis' numbers at every node of a grid, whose
        nodes behind the axis are `each`. Written across the host's cores."""
        var count = rows * cols
        var few = len(values)
        var words = List[Float32](capacity=few)
        for k in range(few):  # admission: an axis' numbers, once a call
            words.append(dto_f32(values[k]))
        var first = len(self.params)
        self.params.resize(first + count, Float32(0))
        var into = self.params.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

        def one(k: Int) {imm words, imm into, imm first, imm each, imm few}:
            into[unsafe_offset=first + k] = words[(k // each) % few]

        host_items(one, count, count)
        _ = len(self.params)  # written through its pointer above
        if self.wide:
            for k in range(count):  # admission: a number a node, once a call (a list that grows by what float32 does not hold)
                self.constants.keep(first + k, self.params[first + k], dv(values[(k // each) % few]))
        return self.r.give_param([rows, cols])

    # ---------------------------------------------------------------- a caller's program

    def constants_of(mut self, given: MolGiven, source: ProgramRecord) raises -> Int:
        """The constants of the program `given` behind those held here: where they begin."""
        var constants = len(self.r.params)
        var before = len(self.params)
        var held = 0
        for k in range(len(source.params)):  # small-loop(the program's constants)
            held += record_count(source.params[k])
            _ = self.r.give_param(source.params[k].copy())
        for k in range(held):  # admission: their numbers, once a call
            self.params.append(given.params[k])
        if self.wide:
            var numbers = _numbers_of(given, source)
            var k = len(numbers.at) - 1
            while k >= 0:  # admission: their float64 numbers, which stand from the last one on
                if numbers.at[k] < 0:
                    self.constants.at.append(before - 1 - numbers.at[k])
                    self.constants.value.append(numbers.value[k])
                k -= 1
        return constants

    def inlined(mut self, given: MolGiven, source: ProgramRecord, values: List[Int], asked: List[Int], held_at: Int = -1) raises -> List[Int]:
        """The program `given`, whose words apart are `source`, set here with its input k the value values[k]: where its values `asked`, references
        of `source`, stand. Only the nodes they are made of are written. `held_at`: where its constants stand (`constants_of`), of a program set
        here more than once; -1: they are put here now."""
        var constants = held_at if held_at >= 0 else self.constants_of(given, source)
        var inputs = len(source.inputs)
        var count = len(source.nodes)
        var read_by = List[Bool](length=count, fill=False)
        for k in range(len(asked)):  # small-loop(the values asked)
            if asked[k] >= inputs:
                read_by[asked[k] - inputs] = True
        for back in range(count):  # driver-loop: over the program's nodes, the last first, once a call
            var k = count - 1 - back
            if read_by[k]:
                for j in range(len(source.nodes[k].refs)):  # small-loop(a node's operands)
                    if source.nodes[k].refs[j] >= inputs:
                        read_by[source.nodes[k].refs[j] - inputs] = True
        var place = List[Int](length=count, fill=0)
        var floats_at = List[Int](length=len(given.floats), fill=-1)  # by float word of the program, where it stands here
        var word = 0
        for k in range(count):  # driver-loop: over the program's nodes, once a call
            var own = source.nodes[k].floats
            if read_by[k]:
                var one = source.nodes[k].copy()
                for j in range(len(one.refs)):  # small-loop(a node's operands)
                    one.refs[j] = _moved(one.refs[j], constants, values, place)
                for e in range(own):  # small-loop(a node's float words)
                    floats_at[word + e] = len(self.floats)
                    self.floats.append(given.floats[word + e])
                self.r.nodes.append(one^)
                place[k] = len(self.r.inputs) + len(self.r.nodes) - 1
            word += own
        var numbers = _numbers_of(given, source)
        for k in range(len(numbers.at)):  # small-loop(the program's numbers that float32 rounded)
            if numbers.at[k] < 0:
                continue
            if floats_at[numbers.at[k]] >= 0:
                self.literals.at.append(floats_at[numbers.at[k]])
                self.literals.value.append(numbers.value[k])
        var found = List[Int]()
        for k in range(len(asked)):  # small-loop(the values asked)
            found.append(_moved(asked[k], constants, values, place))
        return found^

    def finished(mut self, answer: Int, count: Int, var what: String) -> UmRecord:
        """The record, whose one answer is `count` numbers in a line."""
        var line = self.node(_RESHAPE_N, [answer], [0, count])
        self.r.answer = line
        self.r.answer_dims = [count]
        var tail = List[Int64]()
        var all = ProgramLiterals()
        var k = len(self.constants.at) - 1
        while k >= 0:  # admission: the constants' numbers, the last first (autograd/program_literals.mojo)
            all.at.append(-1 - self.constants.at[k])
            all.value.append(self.constants.value[k])
            k -= 1
        all.at.extend(self.literals.at.copy())
        all.value.extend(self.literals.value.copy())
        all.put(tail)
        self.r.tail = tail^
        return UmRecord(self.r.words(), self.floats.copy(), self.params.copy(), ProgramLiterals(), what^)


def _numbers_of(given: MolGiven, source: ProgramRecord) raises -> ProgramLiterals:
    """The float64 numbers that a program's record keeps beside its float32 words: those of its record's tail, or those it came with."""
    var numbers = program_literals_read(source.tail, 0, given.floats, len(given.params), "ValueError: " + given.what)
    if len(numbers.at) == 0:
        numbers = given.given.copy()
    return numbers^


def _moved(rf: Int, constants: Int, values: List[Int], place: List[Int]) -> Int:
    """Reference rf of a program set inside another, behind `constants` constants: its inputs the values `values`, its node k at place[k]."""
    if rf < 0:
        return rf - constants
    return values[rf] if rf < len(values) else place[rf - len(values)]


def mol_pieces(source: ProgramRecord) -> List[Int]:
    """What the answer of a program is joined of along its first axis, in order: the references behind its reshapes and concatenations."""
    var found = List[Int]()
    var waiting: List[Int] = [source.answer]
    while len(waiting) > 0:  # small-loop(the values that are joined)
        var rf = waiting.pop()
        var k = rf - len(source.inputs)
        if k >= 0:
            var code = source.nodes[k].code
            if code == _RESHAPE or code == _RESHAPE_N:
                waiting.append(source.nodes[k].refs[0])
                continue
            if code == _CONCAT and source.nodes[k].ints[0] == 0:
                var many = len(source.nodes[k].refs)
                for j in range(many):  # small-loop(the joined, the last first)
                    waiting.append(source.nodes[k].refs[many - 1 - j])
                continue
        found.append(rf)
    return found^
