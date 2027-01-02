# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The runner of a stored program (composed/run.mojo, composed/text.mojo; lane w1474), on this library's column, in both words: a program of every
operation beside the same operations by the evaluator's cells, element by element and bit for bit, over more elements than a block holds; arrays
that NumPy's rule repeats along an axis, and one of one element; several answers, one of them an array as it came and one a constant; the
registers a program keeps; what the text refuses. The entry is checks/native_tests/composed_check.mojo.

The answers wanted are made here by `um_binary` and `um_unary`, whose own numbers are usermodel/checks/'s to judge: what is judged here is that the
runner gives each step its operands, in order, for every element."""
from std.memory import bitcast
from checks.native_tests.testsuite_cases import require
from composed.run import composed_run
from composed.text import composed_make
from core.composed_ask import COMPOSED_STEP_WORDS, ComposedAsk, HeldPointer, HeldProgram
from core.d64_words import dw
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from usermodel.eval import um_binary, um_unary
from usermodel.words import (
    UO_ADD, UO_ARCTAN, UO_DIV, UO_EXP, UO_EXPM1, UO_LOG1P, UO_LT, UO_MUL, UO_PICK, UO_SKIP, UO_SUB, UO_TAN, UO_TANH,
)

#: two arrays, a number and ten operations; the last value reads the first ones, so a register that is given away too early shows
comptime MIXED: StaticString = """
# z = (x - c) q, then a branch and functions of it
arrays x q
numbers c
z = sub x c
z = mul z q
e = expm1 z
l = lt x q
p = where l e z
t = tan p
u = log1p 0.1
a = arctan t
w = add a u
y = div w q
v = mul y z
answer v x 2.5
"""


def _word[W: DType](x: Float64) -> Scalar[W]:
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dw(x))
    else:
        return rebind[Scalar[W]](Float32(x))


def _same[W: DType](a: Scalar[W], b: Scalar[W]) -> Bool:
    comptime if W == DType.uint64:
        return rebind[UInt64](a) == rebind[UInt64](b)
    else:
        return bitcast[DType.uint32](rebind[Float32](a)) == bitcast[DType.uint32](rebind[Float32](b))


def _mixed[W: DType](x: Scalar[W], q: Scalar[W], c: Scalar[W]) -> Scalar[W]:
    """The first answer of MIXED at one element, by the cells."""
    var none = _word[W](0.0)
    var z = um_binary(UO_MUL, um_binary(UO_SUB, x, c), q)
    var e = um_unary(UO_EXPM1, z, none)
    var l = um_binary(UO_LT, x, q)
    var p = um_binary(UO_ADD, um_binary(UO_PICK, l, e), um_binary(UO_SKIP, l, z))
    var t = um_unary(UO_TAN, p, none)
    var u = um_unary(UO_LOG1P, _word[W](0.1), none)
    var w = um_binary(UO_ADD, um_unary(UO_ARCTAN, t, none), u)
    return um_binary(UO_MUL, um_binary(UO_DIV, w, q), z)


def _held(mut program: HeldProgram) -> HeldPointer:
    return Pointer(to=program).unsafe_origin_cast[MutUntrackedOrigin]()


def _runs[W: DType]() raises:
    """MIXED over 3 rows of 67: x of the answer's shape, q a column repeated along the rows' 67 places; 201 elements, so a row ends inside a block
    and the last block is not full."""
    var rows = 3
    var cols = 67
    var n = rows * cols
    var x = List[Scalar[W]]()
    for i in range(n):  # small-loop(the case's elements)
        x.append(_word[W](-1.0 + 0.0078125 * Float64(i)))
    var q: List[Scalar[W]] = [_word[W](0.5), _word[W](-0.75), _word[W](1.25)]
    var y = List[Scalar[W]](length=n, fill=_word[W](0.0))
    var same = List[Scalar[W]](length=n, fill=_word[W](0.0))
    var number = List[Scalar[W]](length=n, fill=_word[W](0.0))
    var program = HeldProgram(String(MIXED))
    for turn in range(2):  # small-loop(a second call runs the steps the first one made)
        var ask = ComposedAsk(_held(program), W == DType.uint64, n, False)
        ask.shape = [rows, cols]
        ask.array(Int(x.unsafe_ptr()), False, n)
        ask.spread(Int(q.unsafe_ptr()), False, [rows, 1])
        ask.numbers.append(0.125)
        ask.answers.append(Int(y.unsafe_ptr()))
        ask.answers.append(Int(same.unsafe_ptr()))
        ask.answers.append(Int(number.unsafe_ptr()))
        composed_run[not MEMBER_ROUTE_COLUMN_HOST](ask)
        for i in range(n):  # small-loop(the case's elements)
            var want = _mixed[W](x[i], q[i // cols], _word[W](0.125))
            require(_same[W](y[i], want), "composed: element " + String(i) + " of call " + String(turn))
            require(_same[W](same[i], x[i]), "composed: an array answered as it came, element " + String(i))
            require(_same[W](number[i], _word[W](2.5)), "composed: a constant answered, element " + String(i))
            y[i] = _word[W](0.0)
    _ = len(q)
    _ = program.registers


def _one_element() raises:
    """An array of one element beside one of four, in float64: y = tanh(x) exp(s)."""
    var program = HeldProgram(String("arrays x s\na = tanh x\nb = exp s\ny = mul a b\nanswer y"))
    var x: List[UInt64] = [dw(-2.0), dw(0.0), dw(0.25), dw(3.0)]
    var s: List[UInt64] = [dw(0.5)]
    var y = List[UInt64](length=4, fill=UInt64(0))
    var ask = ComposedAsk(_held(program), True, 4, False)
    ask.array(Int(x.unsafe_ptr()), False, 4)
    ask.array(Int(s.unsafe_ptr()), False, 1)
    ask.answers.append(Int(y.unsafe_ptr()))
    composed_run[not MEMBER_ROUTE_COLUMN_HOST](ask)
    for i in range(4):  # small-loop(the elements)
        var want = um_binary(UO_MUL, um_unary(UO_TANH, x[i], dw(0.0)), um_unary(UO_EXP, s[0], dw(0.0)))
        require(y[i] == want, "composed: an array of one element, element " + String(i))
    _ = program.registers


def _registers() raises:
    """A chain of twelve sums keeps one value and the array it reads again: two registers, and the number's."""
    var text = String("arrays x\nnumbers c\nz = add x c\n")
    for _ in range(11):  # small-loop(the chain)
        text += "z = add z x\n"
    var program = HeldProgram(text + "answer z")
    composed_make(program)
    require(program.count() == 12 and program.registers == 3, "composed: " + String(program.count()) + " steps in " + String(program.registers)
            + " registers")
    for s in range(program.count()):  # small-loop(the steps)
        require(program.steps[s * COMPOSED_STEP_WORDS] == Int32(UO_ADD) and program.steps[s * COMPOSED_STEP_WORDS + 1] != Int32(0),
                "composed: the register of a call's number is no step's")


def _refused(text: String, words: String) raises:
    var program = HeldProgram(text)
    try:
        composed_make(program)
    except problem:
        require(String(problem).find(words) >= 0, "composed: refused in other words: " + String(problem))
        return
    raise Error("composed: taken, where the words wanted are " + words)


def run_composed_checks() raises:
    _runs[DType.float32]()
    _runs[DType.uint64]()
    _one_element()
    _registers()
    _refused("arrays x\ny = sum x x\nanswer y", "no operation of a composed function")
    _refused("arrays x\ny = add x z\nanswer y", "which nothing before it is")
    _refused("arrays x\ny = exp x x\nanswer y", "2 operands")
    _refused("y = add 1 2\nanswer y", "0 arrays")
    print("composed programs: all checks passed")
