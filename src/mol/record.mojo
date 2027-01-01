# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A PROGRAM BEING WRITTEN (usermodel/lower.mojo THE RECORD), for the method of lines: its inputs, its constants, its operations with their
numbers, each number's float64 kept beside its float32 word (autograd/program_literals.mojo), and a caller's program set inside it. Values
are matrices (rows, cols) but where a shape is named. Host, once a call, over a program's nodes; no state."""
from autograd.program_literals import ProgramLiterals, program_literals_read
from core.d64_words import D64, dto_f32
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

    def __init__(out self) raises:
        # (an empty record: version 1, no input, no constant, no node, one answer)
        var words: List[Int64] = [Int64(1), Int64(0), Int64(0), Int64(0), Int64(1), Int64(0), Int64(0)]
        self.r = ProgramRecord(words)
        self.floats = List[Float32]()
        self.literals = ProgramLiterals()
        self.params = List[Float32]()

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
        return self.r.give_param([rows, cols])

    # ---------------------------------------------------------------- a caller's program

    def inlined(mut self, given: MolGiven, source: ProgramRecord, values: List[Int]) raises -> Int:
        """The nodes of the program `given`, whose words apart are `source`, its input k the value values[k]; its answer."""
        var constants = len(self.r.params)
        var held = 0
        for k in range(len(source.params)):  # small-loop(the program's constants)
            held += record_count(source.params[k])
            _ = self.r.give_param(source.params[k].copy())
        for k in range(held):  # admission: their numbers, once a call
            self.params.append(given.params[k])
        var numbers = program_literals_read(source.tail, 0, given.floats, "ValueError: " + given.what)
        if len(numbers.at) == 0:
            numbers = given.given.copy()
        for k in range(len(numbers.at)):  # small-loop(the program's numbers that float32 rounded)
            self.literals.at.append(len(self.floats) + numbers.at[k])
            self.literals.value.append(numbers.value[k])
        self.floats.extend(given.floats.copy())
        var inputs = len(source.inputs)
        var base = len(self.r.inputs) + len(self.r.nodes)
        for k in range(len(source.nodes)):  # driver-loop: over the program's nodes, once a call
            var one = source.nodes[k].copy()
            for j in range(len(one.refs)):  # small-loop(a node's operands)
                one.refs[j] = _moved(one.refs[j], constants, values, inputs, base)
            self.r.nodes.append(one^)
        return _moved(source.answer, constants, values, inputs, base)

    def finished(mut self, answer: Int, count: Int, var what: String) -> UmRecord:
        """The record, whose one answer is `count` numbers in a line."""
        var line = self.node(_RESHAPE_N, [answer], [0, count])
        self.r.answer = line
        self.r.answer_dims = [count]
        var tail = List[Int64]()
        self.literals.put(tail)
        self.r.tail = tail^
        return UmRecord(self.r.words(), self.floats.copy(), self.params.copy(), ProgramLiterals(), what^)


def _moved(rf: Int, constants: Int, values: List[Int], inputs: Int, base: Int) -> Int:
    """Reference rf of a program set inside another, behind `constants` constants, its first node there being `base`."""
    if rf < 0:
        return rf - constants
    return values[rf] if rf < inputs else rf - inputs + base
