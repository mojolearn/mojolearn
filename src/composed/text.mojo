# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A STORED PROGRAM AS TEXT, and the steps the runner makes of it (lane w1474; composed/run.mojo). Host, once a program and process.

THE TEXT, a line a statement, words apart by spaces; a line that begins with # says nothing to the reader:

    arrays x q                the arrays of a call, in the order the entry gives them (at most COMPOSED_ARRAYS)
    numbers loc scale         the numbers of a call, likewise (at most COMPOSED_NUMBERS)
    z = sub x loc             a value: an operation and its operands, each a name given before or a number
    p = where z 1.5 z
    answer p                  the values answered, in the entry's order (at most COMPOSED_ANSWERS)

Every value is one number an element. THE OPERATIONS are the record's own (usermodel/lower.mojo THE LANGUAGE), under these names: of two
values add sub mul div pow minimum maximum, lt le eq ne gt ge (1 where it holds, else 0; a NaN is equal to nothing); of one exp log sqrt
sigmoid tanh softplus abs sin cos reciprocal relu erf log1p expm1 arctan arcsin tan; `where c a b` (a where c is not 0, else b). A sum or a
matrix product is not among them: a composed function treats each element by itself.

WHAT IS MADE. The text becomes a program's record, the record is lowered as a caller's saved program is (`UmRecord.lowered`,
`um_widen_plan`), and the plan's instructions become steps (core/composed_ask.mojo HeldProgram): so an operation means here what it means in
every solver, and a new one is written once. A plan's values have a word each; a step writes a register, which another value takes when the
last step that reads the first has run. A number in the text keeps its float64 in the float64 word.

tools/ops reads the same text (the operations a program uses, and its depth), so the form is kept to what a line-by-line reader takes."""
from autograd.program_literals import ProgramLiterals
from core.composed_ask import (
    COMPOSED_ANSWERS, COMPOSED_ARRAYS, COMPOSED_NUMBERS, COMPOSED_REGISTERS, COMPOSED_STEP_WORDS, HeldProgram,
)
from core.float_text import decimal_float64
from usermodel.arith import word_int
from usermodel.elementary import OPS_ARCSIN, OPS_ARCTAN, OPS_EXPM1, OPS_LOG1P, OPS_TAN
from usermodel.lower import UmRecord, um_plan_header, um_widen_plan
from usermodel.words import (
    UH_CONST, UH_INST, UH_NCONST, UH_NINST, UH_OUT, UH_OUTN, UH_SLOTS, UI_A, UI_B, UI_C, UI_DST, UI_F, UI_OP, UI_R, UI_WORDS, UO_COPY, UO_POWF,
    UO_SCALE, um_is_binary, um_is_unary,
)

#: the record's codes of what is no function of one or two values here
comptime _FULL = 30
comptime _CONCAT = 39
comptime _WHERE = 68
comptime _COMPARE = 69


def _names() -> List[String]:
    """The operations that take their operands and nothing else."""
    var names: List[String] = ["add", "sub", "mul", "div", "pow", "minimum", "maximum", "exp", "log", "sqrt", "sigmoid", "tanh", "softplus", "abs",
                               "sin", "cos", "reciprocal", "relu", "erf", "log1p", "expm1", "arctan", "arcsin", "tan"]
    return names^


def _codes() -> List[Int]:
    """Their codes in a record (autograd/ops_api.mojo OPS_*, usermodel/elementary.mojo)."""
    var codes: List[Int] = [2, 3, 4, 5, 65, 66, 67, 9, 10, 11, 7, 8, 50, 57, 61, 62, 64, 6, 48, OPS_LOG1P, OPS_EXPM1, OPS_ARCTAN, OPS_ARCSIN, OPS_TAN]
    return codes^


#: the first so many of `_names` take two values
comptime _OF_TWO = 7


def _compared(name: String) -> Int:
    """A comparison's kind in a record (autograd/ops_api.mojo OPS_COMPARE), -1 for no comparison."""
    var names: List[String] = ["eq", "gt", "lt", "ge", "le", "ne"]
    for k in range(len(names)):  # small-loop(the six)
        if names[k] == name:
            return k
    return -1


def _wrong(line: Int, why: String) -> Error:
    return Error("RuntimeError: mojolearn core: line " + String(line + 1) + " of a function's stored program " + why
                 + " (an internal error; please report it)")


def _words_of(line: String) raises -> List[String]:
    """A line's words."""
    var found = List[String]()
    var bytes = line.as_bytes()
    var one = List[UInt8]()
    for k in range(len(bytes) + 1):  # small-loop(a line's bytes)
        if k < len(bytes) and bytes[k] != UInt8(32):
            one.append(bytes[k])
        elif len(one) > 0:
            found.append(String(from_utf8=Span(one)))
            one.clear()
    return found^


def _lines_of(text: String) raises -> List[String]:
    var found = List[String]()
    var bytes = text.as_bytes()
    var one = List[UInt8]()
    for k in range(len(bytes) + 1):  # small-loop(a program's bytes)
        if k < len(bytes) and bytes[k] != UInt8(10):
            one.append(bytes[k])
        else:
            found.append(String(from_utf8=Span(one)))
            one.clear()
    return found^


struct _Reader(Movable):
    """A text as it is read into a record. A reference r < `inputs` is input r, else node r - inputs."""
    var names: List[String]
    var refs: List[Int]
    var inputs: Int
    var arrays: Int
    var nodes: List[Int64]
    var count: Int
    var floats: List[Float32]
    var given: ProgramLiterals
    var answers: List[Int]

    def __init__(out self):
        self.names = List[String]()
        self.refs = List[Int]()
        self.inputs = 0
        self.arrays = 0
        self.nodes = List[Int64]()
        self.count = 0
        self.floats = List[Float32]()
        self.given = ProgramLiterals()
        self.answers = List[Int]()

    def named(mut self, name: String, ref_: Int):
        self.names.append(name.copy())
        self.refs.append(ref_)

    def node(mut self, code: Int, refs: List[Int], ints: List[Int], floats: Int = 0) -> Int:
        """One more operation; its reference. Its `floats` float words are in the list already."""
        self.nodes.append(Int64(code))
        self.nodes.append(Int64(len(refs)))
        for k in range(len(refs)):  # small-loop(a node's operands)
            self.nodes.append(Int64(refs[k]))
        self.nodes.append(Int64(len(ints)))
        for k in range(len(ints)):  # small-loop(its whole numbers)
            self.nodes.append(Int64(ints[k]))
        self.nodes.append(Int64(floats))
        self.count += 1
        return self.inputs + self.count - 1

    def operand(mut self, word: String, line: Int) raises -> Int:
        """What a word of a statement names: the value last given that name, or a number, which is a constant of the program."""
        for back in range(len(self.names)):  # small-loop(the program's names, the last first)
            var k = len(self.names) - 1 - back
            if self.names[k] == word:
                return self.refs[k]
        var bytes = word.as_bytes()
        var first = Int(bytes[0])
        if not (first == ord("-") or first == ord(".") or (first >= ord("0") and first <= ord("9"))):
            raise _wrong(line, "names '" + word + "', which nothing before it is")
        var value = decimal_float64(word)
        var single = Float32(value)
        self.given.keep(len(self.floats), single, value)
        self.floats.append(single)
        var extent: List[Int] = [1]
        var made = self.node(_FULL, List[Int](), extent, 1)
        self.named(word, made)  # (the same number again is the same constant)
        return made

    def statement(mut self, words: List[String], line: Int) raises:
        """`name = operation operand ..`."""
        if len(words) < 4 or words[1] != "=":
            raise _wrong(line, "is no statement")
        var refs = List[Int]()
        for k in range(3, len(words)):  # small-loop(a statement's operands)
            refs.append(self.operand(words[k], line))
        var ints = List[Int]()
        var code = -1
        var takes = 2
        var kind = _compared(words[2])
        if kind >= 0:
            code = _COMPARE
            ints.append(kind)
        elif words[2] == "where":
            code = _WHERE
            takes = 3
        else:
            var names = _names()
            var codes = _codes()
            for k in range(len(names)):  # small-loop(the operations)
                if names[k] == words[2]:
                    code = codes[k]
                    takes = 2 if k < _OF_TWO else 1
        if code < 0:
            raise _wrong(line, "asks for '" + words[2] + "', which is no operation of a composed function")
        if len(refs) != takes:
            raise _wrong(line, "gives '" + words[2] + "' " + String(len(refs)) + " operands")
        var made = self.node(code, refs, ints)
        self.named(words[0], made)

    def record(mut self) raises -> UmRecord:
        """The record of what was read. Several answers are one vector, which the lowering copies together and `_steps_of` reads through."""
        var outputs = len(self.answers)
        var answer = self.answers[0]
        if outputs > 1:
            var axis: List[Int] = [0]
            var parts = self.answers.copy()
            answer = self.node(_CONCAT, parts, axis)
        var ints: List[Int64] = [Int64(1), Int64(self.inputs)]
        for _ in range(self.inputs):  # small-loop(the inputs: a number each)
            ints.append(Int64(1))
            ints.append(Int64(1))
        ints.append(Int64(0))
        ints.append(Int64(self.count))
        ints.extend(self.nodes.copy())
        ints.append(Int64(1))
        ints.append(Int64(answer))
        ints.append(Int64(1))
        ints.append(Int64(outputs))
        return UmRecord(ints^, self.floats.copy(), List[Float32](), self.given.copy(), String("a function's stored program"))


def composed_read(text: String) raises -> _Reader:
    """The program a text says."""
    var r = _Reader()
    var lines = _lines_of(text)
    for k in range(len(lines)):  # driver-loop: over the program's lines
        var words = _words_of(lines[k])
        if len(words) == 0 or words[0] == "#":
            continue
        if words[0] == "arrays" or words[0] == "numbers":
            if r.count > 0 or (words[0] == "arrays" and r.inputs > 0):
                raise _wrong(k, "names an input behind a value, or arrays behind numbers")
            for e in range(1, len(words)):  # small-loop(the inputs)
                r.named(words[e], r.inputs)
                r.inputs += 1
            if words[0] == "arrays":
                r.arrays = r.inputs
        elif words[0] == "answer":
            for e in range(1, len(words)):  # small-loop(the answers)
                r.answers.append(r.operand(words[e], k))
        else:
            r.statement(words, k)
    if r.arrays < 1 or r.arrays > COMPOSED_ARRAYS or r.inputs - r.arrays > COMPOSED_NUMBERS or len(r.answers) < 1 or len(r.answers) > COMPOSED_ANSWERS:
        raise _wrong(len(lines) - 1, "leaves it with " + String(r.arrays) + " arrays, " + String(r.inputs - r.arrays) + " numbers and "
                     + String(len(r.answers)) + " answers")
    return r^


# ---------------------------------------------------------------- the steps


struct _Registers(Movable):
    """Who stands in which register: a value's register is free again behind the last step that reads it."""
    var at: List[Int]      # by value, its register
    var last: List[Int]    # by value, the last step that reads it (-1: none)
    var taken: List[Bool]
    var held: Int          # the registers in use, the most at one time

    def __init__(out self, values: Int):
        self.at = List[Int](length=values, fill=-1)
        self.last = List[Int](length=values, fill=-1)
        self.taken = List[Bool]()
        self.held = 0

    def give(mut self, value: Int) raises:
        """A register for `value`: the first free one."""
        var found = -1
        for k in range(len(self.taken)):  # small-loop(the registers)
            if not self.taken[k]:
                found = k
                break
        if found < 0:
            found = len(self.taken)
            self.taken.append(False)
        if found >= COMPOSED_REGISTERS:
            raise Error("RuntimeError: mojolearn core: a function's stored program keeps more than " + String(COMPOSED_REGISTERS)
                        + " values at one time (an internal error; please report it)")
        self.taken[found] = True
        self.at[value] = found
        self.held = len(self.taken)

    def free(mut self, value: Int, step: Int):
        """`value`'s register back where `step` was the last to read it."""
        if value >= 0 and self.last[value] == step:
            self.taken[self.at[value]] = False


comptime _FOREVER = 1 << 30


def composed_make(mut held: HeldProgram) raises:
    """The steps of `held.text` into `held` (module note WHAT IS MADE). Under `held`'s lock, once a process."""
    var read_ = composed_read(held.text)
    var record = read_.record()
    var exact = ProgramLiterals()
    var plan = record.lowered(List[Int](), exact)
    var wide = um_widen_plan(plan, exact)
    var at = um_plan_header(plan, UH_INST)
    var consts = um_plan_header(plan, UH_CONST)
    var count = um_plan_header(plan, UH_NINST)
    var inputs = read_.inputs
    # a scratch word of the plan -> the value in it: input k is value k, instruction s value inputs + s; a copy is what it copies. A constant c
    # is value -c - 1, as the plan's own references are
    var value_of = List[Int](length=um_plan_header(plan, UH_SLOTS), fill=0)
    for k in range(inputs):  # small-loop(the inputs: the plan's first words)
        value_of[k] = k
    var constants = um_plan_header(plan, UH_NCONST)
    held.wide = List[UInt64]()
    held.narrow = List[Float32]()
    for c in range(constants):  # small-loop(the program's constants)
        held.wide.append(wide[consts + c])
        held.narrow.append(plan[consts + c])
    var ops = List[Int]()
    var firsts = List[Int]()
    var seconds = List[Int]()
    var makes = List[Int]()  # of each step kept, the value it makes
    for s in range(count):  # driver-loop: over the plan's instructions
        var w = at + s * UI_WORDS
        var op = word_int(plan[w + UI_OP])
        if not (um_is_binary(op) or um_is_unary(op)) or um_plan_header(plan, w + UI_R) != 1 or um_plan_header(plan, w + UI_C) != 1:
            raise Error("RuntimeError: mojolearn core: a function's stored program holds a value that is no single number (an internal error; "
                        + "please report it)")
        var a = um_plan_header(plan, w + UI_A)
        var first = value_of[a] if a >= 0 else a
        var into = um_plan_header(plan, w + UI_DST)
        if op == UO_COPY:
            value_of[into] = first
            continue
        var second = first
        if um_is_binary(op):
            var b = um_plan_header(plan, w + UI_B)
            second = value_of[b] if b >= 0 else b
        elif op == UO_SCALE or op == UO_POWF:  # (the instruction's own number is a constant here)
            held.wide.append(wide[w + UI_F])
            held.narrow.append(plan[w + UI_F])
            second = -len(held.wide)
        value_of[into] = inputs + s
        ops.append(op)
        firsts.append(first)
        seconds.append(second)
        makes.append(inputs + s)
    var regs = _Registers(inputs + count)
    for s in range(len(ops)):  # small-loop(the steps)
        if firsts[s] >= 0:
            regs.last[firsts[s]] = s
        if seconds[s] >= 0:
            regs.last[seconds[s]] = s
    var answers = List[Int]()
    var out_at = um_plan_header(plan, UH_OUT)
    for e in range(um_plan_header(plan, UH_OUTN)):  # small-loop(the answers)
        var value = value_of[out_at + e] if out_at >= 0 else out_at - e
        answers.append(value)
        if value >= 0:
            regs.last[value] = _FOREVER
    var numbers = inputs - read_.arrays
    for k in range(read_.arrays, inputs):  # small-loop(the call's numbers: registers 0 on, and kept, since they are loaded once for all elements)
        regs.last[k] = _FOREVER
        regs.give(k)
    for k in range(read_.arrays):  # small-loop(the arrays: loaded together, before the first step)
        regs.give(k)
    held.array_at = List[Int32]()
    for k in range(read_.arrays):  # small-loop(as above)
        held.array_at.append(Int32(regs.at[k]))
        if regs.last[k] < 0:  # (an array no step reads)
            regs.free(k, -1)
    var operands = List[Int]()  # a register, or a constant as -c - 1 until the registers are counted
    for s in range(len(ops)):  # small-loop(the steps)
        operands.append(regs.at[firsts[s]] if firsts[s] >= 0 else firsts[s])
        operands.append(regs.at[seconds[s]] if seconds[s] >= 0 else seconds[s])
        regs.free(firsts[s], s)
        if seconds[s] != firsts[s]:
            regs.free(seconds[s], s)
        regs.give(makes[s])
        operands.append(regs.at[makes[s]])
        if regs.last[makes[s]] < 0:  # (a value nobody reads: its register is the next one's)
            regs.free(makes[s], -1)
    held.registers = regs.held
    held.arrays = read_.arrays
    held.numbers = numbers
    held.steps = List[Int32](capacity=COMPOSED_STEP_WORDS * len(ops))
    for s in range(len(ops)):  # small-loop(the steps)
        held.steps.append(Int32(ops[s]))
        held.steps.append(Int32(operands[3 * s + 2]))
        held.steps.append(_operand(operands[3 * s], held.registers))
        held.steps.append(_operand(operands[3 * s + 1], held.registers))
    held.answer_at = List[Int32]()
    for e in range(len(answers)):  # small-loop(the answers)
        held.answer_at.append(_operand(regs.at[answers[e]] if answers[e] >= 0 else answers[e], held.registers))


def _operand(place: Int, registers: Int) -> Int32:
    """A step's operand word: a register, or the constant -place - 1 behind the registers."""
    return Int32(place if place >= 0 else registers - place - 1)
