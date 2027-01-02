# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A DERIVATIVE RULE OF A FUNCTION NODE IS WRITTEN WITH (lane w882, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md
part (d), T4). A rule (autograd/function_rules.mojo) is a program of the session's own operations. This module holds
  RuleProgram   a program under construction that knows the shape of every value, so that a rule states each operation
                once (`mul`, `matmul`, `narrow`, `call` of a public function, ...) and no rule counts extents by hand;
  RuleCall      what a rule reads of the node: its named values, which input each array argument names, the shapes, the
                output it is asked for and which inputs need a gradient;
  RuleBuild     the three programs of one rule: what the forward keeps (`keep_input`, `keep_answer`, `keep_output`), the
                backward (`gradient`, then operations, then `give` per input) and the GUARD.

THE GUARD. An adjoint exists under a condition (a nonsingular matrix, eigenvalues that differ, a deviation that is not 0).
Where the condition can only be read from the numbers, the rule's guard is a third program over (the node's inputs, the
function's output) that answers one value, not 0 where the condition fails, with the words of the refusal. The session
computes it when it records the node and reads it when a backward would need the derivative, BEFORE any gradient is written
(autograd/ops_api.mojo `_function_refuse`): the caller is told in words, and never handed a NaN or an infinity for it.

A public function inside a rule (`RuleProgram.call`) is a function node (autograd/function_node.mojo OPS_FUNCTION): the
library's own body, on the device the node itself asked for, with its record. There is no second body of a factorization,
a filter or a transform here.

CARE: everything here runs when a rule is bound, once per node, output and set of shapes; the loops are over axes,
arguments and program nodes. Nothing runs per call or per element. State: none. Unsafe memory operations: none."""
from autograd.program import OpsProgram, same_shape
from autograd.function_rules_build import rule_node, rule_input, rule_output, rule_prune
from std.memory import bitcast  # (lane w1456: a number's float64 word, for a wide constant)
from autograd.rankn import ShapeN, RN_MAX_RANK, rn_broadcast
from autograd.function_node_words import OPS_FUNCTION, OPS_FUNCTION_OUTPUT, FN_KEPT_NUMBER, FnGuard, fn_node_words
# lane w1456: the wide operation's words (numbers a node carries; no line of the tape: autograd/rule_op_words.mojo)
from autograd.rule_op_words import (
    OPS_WIDE, WIDE_WIDEN, WIDE_NARROW, WIDE_CONST, WIDE_BINARY, WIDE_UNARY, WIDE_WHERE, WIDE_ADD, WIDE_SUB, WIDE_MUL,
    WIDE_DIV, WIDE_POW, WIDE_COMPARE, WIDE_SQRT, WIDE_ABS, WIDE_SIGN, WIDE_VIEW, WIDE_TAKE, WIDE_JOIN, WIDE_SUM,
    WIDE_MATMUL, WIDE_EXP, WIDE_LOG, WIDE_FLOOR,
)
from autograd.rule_op_words import WIDE_COS, WIDE_SIN, WIDE_TANH  # lane w1478
# lane w1110: what every unit's rule rows finish a rule with (`rule_built`, `rule_constants_of`: moved here from the one
# table of rules there was, so that a family's rows in its own unit call the same statements)
from autograd.nn_cbw import _split_nodes
from autograd.rule_text import rule_cut, rule_row
from core.native_json_value import (
    JsonDoc, JSON_OBJECT, json_count, json_float_text, json_kind, json_member, json_number_int, json_parse,
)
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_NUMBERS,
)

# the session operation codes (autograd/ops_api.mojo OPS_*, autograd/session_ops_extra.mojo OPS_FLIP; not imported:
# ops_api imports the rules)
comptime _MATMUL = 1
comptime _ADD = 2
comptime _SUB = 3
comptime _MUL = 4
comptime _DIV = 5
comptime _SQRT = 11
comptime _SCALE = 12
comptime _FULL = 30
comptime _RESHAPE = 33
comptime _PERMUTE = 34
comptime _SUM = 35
comptime _MAX = 37
comptime _CONCAT = 39
comptime _NARROW = 40
comptime _CONV2D = 44
comptime _ABS = 57
comptime _SIGN = 63
comptime _RECIPROCAL = 64
comptime _POW = 65
comptime _MINIMUM = 66  # (lane w1456: the lesser and the greater of two values, which a wide program writes by a comparison)
comptime _MAXIMUM = 67
comptime _WHERE = 68
comptime _COMPARE = 69
comptime _PAD = 73
comptime _CUMSUM = 75
comptime _FLIP = 189
# lane w1463: the session's codes of the functions of one value a statement writes through `_unary` (autograd/
# function_rule_state.mojo `exp`, `log`; an expression's floor), which a float64 program writes as the wide operation's
comptime _EXP_CODE = 9
comptime _LOG_CODE = 10
comptime _FLOOR_CODE = 58
comptime _TANH_CODE = 8   # (lane w1478: the three the wide operation's second range serves)
comptime _SIN_CODE = 61
comptime _COS_CODE = 62
#: lane w1463: a function of one value that the wide operation has not, as a float64 program writes it: this plus the
#: session's code (`RuleProgram._unary`): no function of the wide operation, refused when the rule is bound
comptime RULE_WIDE_NO_FUNCTION = 1000

#: the comparisons (autograd/ops_api.mojo OPS_COMPARE): each answers 1.0 or 0.0
comptime RULE_EQ = 0
comptime RULE_GT = 1
comptime RULE_LT = 2
comptime RULE_GE = 3
comptime RULE_LE = 4
comptime RULE_NE = 5

#: float32's machine epsilon
comptime RULE_EPS = Float32(1.1920929e-07)
#: a gradient the rule did not give (`RuleBuild.forgotten`)
comptime _NOT_GIVEN = -1


def rule_mark(name: String, i: Int, pairs: Bool = False) -> String:
    """The JSON member that names input `i` for array argument `name` (autograd/function_node.mojo's marker). `pairs`
    (lane w1026): the value holds float pairs whose last axis is 2, which the function reads as complex numbers without
    that axis (autograd/function_args.mojo FN_COMPLEX_MARK): a value inside a rule's program has no field of an earlier
    function beside it to say so."""
    if pairs:
        return String("\"") + name + "\": {\"@input\": " + String(i) + ", \"@complex\": true}"
    return String("\"") + name + "\": {\"@input\": " + String(i) + "}"


def rule_axes_text(axes: List[Int]) -> String:
    """A JSON list of whole numbers."""
    var text = String("[")
    for k in range(len(axes)):  # small-loop(axes: at most 8)
        if k > 0:
            text += ", "
        text += String(axes[k])
    text += "]"
    return text^


def rule_number_text(v: SchemaValue) -> String:
    """A number the caller gave, as JSON (a float64 by `json_float_text`, as every float64 a rule hands on is written: the
    text is read back as that float64)."""
    if v.kind == SCHEMA_VALUE_FLOAT:
        return json_float_text(v.number)
    return String(v.integer)


struct RuleProgram(Movable):
    """A program of session operations with the shape of every value. Inputs first (`input`), then operations; every
    method answers the new value's number."""
    var p: OpsProgram
    var shapes: List[ShapeN]
    #: what every function called here is given besides its own arguments: the device the node asked for, or nothing
    var tail: String
    #: lane w1110: the rule door's address (autograd/rule_door.mojo THE DOOR IS AN ADDRESS), through which a statement
    #: written into this program asks for the rule of a function of another family; 0: none was handed on
    var door: Int
    #: lane w1456 (~/mojolearn-evidence/w1456/design.md section 3): THE FLOAT64 WIDTH OF A WHOLE PROGRAM, for the gradient
    #: of a float64 call. `wide`: every method below writes the WIDE form of its operation (autograd/wide.mojo: float64
    #: numbers, two float32 words each), so a rule's text is the same in both widths: ONE BODY OVER THE WORD, at the
    #: level of the rule. `wides`: by value, whether it holds float64 numbers (kept from `open_wide` on; empty in every
    #: other program, which appends nothing to it). `shapes` are the ARRAYS' in both widths (a wide tensor's last axis
    #: is twice its array's; no rule counts words). A float32 value met by a wide operation is widened there (exact);
    #: what is not written in float64 (a convolution, a cumulative sum) says so in words when the rule is bound.
    var wide: Bool
    var wides: List[Bool]
    var tracks: Bool

    def __init__(out self):
        self.p = OpsProgram()
        self.shapes = List[ShapeN]()
        self.tail = String("")
        self.door = 0
        self.wide = False
        self.wides = List[Bool]()
        self.tracks = False

    # ------------------------------------------------------------ the float64 width (lane w1456)
    def open_wide(mut self):
        """From here the program is written in float64 (the field's note). Before its first node; its inputs so far
        hold float32 numbers until `set_wide` says otherwise."""
        self.wide = True
        self.tracks = True
        while len(self.wides) < len(self.shapes):  # small-loop(the program's inputs so far)
            self.wides.append(False)

    def _flag(mut self, holds_wide: Bool):
        """The mark of the value whose shape was just appended. (A value a helper appended by the program's own lists,
        without a method of this struct, holds float32 numbers: its mark is filled in here, False.)"""
        while len(self.wides) + 1 < len(self.shapes):  # small-loop(values written past the methods: none for most)
            self.wides.append(False)
        self.wides.append(holds_wide)

    def set_wide(mut self, v: Int):
        """Value v (an input) holds float64 numbers."""
        if self.tracks and v < len(self.wides):
            self.wides[v] = True

    def is_wide(self, v: Int) -> Bool:
        """Whether value v holds float64 numbers (never, in a program that was not opened wide)."""
        return self.tracks and v < len(self.wides) and self.wides[v]

    def float32_on(mut self) -> Bool:
        """Lane w1463: from here the methods write their FLOAT32 operations again, in a program of either width, until
        `float32_off` is given what this answers (whether the program was being written in float64). For the part of
        a rule that is float32's in both widths: a call of a function of the library that computes in float32 on
        values the rule has rounded itself (`narrowed`), and the arithmetic on its float32 answer. In a float32
        program: nothing changes. Program building, once per binding."""
        var was = self.wide
        self.wide = False
        return was

    def float32_off(mut self, was: Bool):
        """The end of the part `float32_on` opened."""
        self.wide = was

    def _wide(mut self, args: List[Int], ints: List[Int], shape: ShapeN) -> Int:
        """One node of the wide operation whose answer holds float64 numbers."""
        self.shapes.append(shape)
        self._flag(True)
        return rule_node(self.p, OPS_WIDE, args, ints, List[Float32]())

    def widened(mut self, v: Int) -> Int:
        """Value v as float64 numbers: itself where it holds them, else each float32 number's float64 (exact)."""
        if not self.tracks or self.is_wide(v):
            return v
        var shape = self.shapes[v]
        return self._wide([v], [WIDE_WIDEN], shape)

    def narrowed(mut self, v: Int) -> Int:
        """Value v as float32 numbers: itself where it holds them, else the float32 nearest to each float64 number:
        THE ONE ROUNDING of a gradient that leaves a float64 program for a float32 tensor."""
        if not self.is_wide(v):
            return v
        var shape = self.shapes[v]
        return self.node(OPS_WIDE, [v], [WIDE_NARROW], List[Float32](), shape)

    def constant(mut self, value: Float64) -> Int:
        """One float64 number (its word in two int32), which broadcasts against any value: shape (1,). A wide program's."""
        var word = Int(bitcast[DType.int64](value))
        var low = word & 4294967295
        var high = (word >> 32) & 4294967295
        if low >= 2147483648:
            low -= 4294967296
        if high >= 2147483648:
            high -= 4294967296
        var d = Array[Int, RN_MAX_RANK](fill=1)
        return self._wide(List[Int](), [WIDE_CONST, low, high], ShapeN(1, d^))

    def _wide_pair(mut self, which: Int, a: Int, b: Int, shape: ShapeN) -> Int:
        """The wide operation `which` (WIDE_ADD ..) of two values, each widened where it holds float32 numbers."""
        var left = self.widened(a)
        var right = self.widened(b)
        return self._wide([left, right], [WIDE_BINARY, which], shape)

    def _take(mut self, a: Int, extents: List[Int], strides: List[Int], offset: Int, shape: ShapeN) -> Int:
        """WIDE_TAKE of the wide value a (autograd/wide.mojo `_wide_layout`): the array of `extents` whose number at
        coordinates c is a's number offset + sum c_k strides[k]."""
        var ints: List[Int] = [WIDE_TAKE, len(extents)]
        for k in range(len(extents)):  # small-loop(the tensor's axes: at most 8)
            ints.append(extents[k])
        for k in range(len(strides)):  # small-loop(as above)
            ints.append(strides[k])
        ints.append(offset)
        return self._wide([a], ints, shape)

    def _steps(self, v: Int) -> List[Int]:
        """The row-major stride, in numbers, of each axis of value v's array."""
        var steps = List[Int]()
        var run = 1
        var r = self.shapes[v].ndim
        for k in range(r):  # small-loop(as above)
            steps.append(1)
        for back in range(r):  # small-loop(as above)
            var k = r - 1 - back
            steps[k] = run
            run *= self.shapes[v].d[k]
        return steps^

    # ------------------------------------------------------------ shapes
    def dims(self, v: Int) -> List[Int]:
        return self.shapes[v].dims()

    def rank(self, v: Int) -> Int:
        return self.shapes[v].ndim

    def dim(self, v: Int, axis: Int) -> Int:
        """The extent of `axis` (negative: from the end)."""
        return self.shapes[v].d[axis if axis >= 0 else axis + self.shapes[v].ndim]

    # ------------------------------------------------------------ the program's words
    def input(mut self, shape: ShapeN, ids: Bool) -> Int:
        """One more input of the program (before any operation)."""
        rule_input(self.p, shape, ids)
        self.shapes.append(shape)
        if self.tracks:  # (lane w1456: one Bool a value, when a rule is bound)
            self._flag(False)
        return self.p.n_in - 1

    def answer(mut self, v: Int):
        """Value `v` is the program's next output."""
        rule_output(self.p, v, self.shapes[v])

    def node(mut self, code: Int, args: List[Int], ints: List[Int], fs: List[Float32], shape: ShapeN) -> Int:
        """One node of session operation `code`, whose answer holds float32 numbers (or ids)."""
        self.shapes.append(shape)
        if self.tracks:  # (lane w1456: as above)
            self._flag(False)
        return rule_node(self.p, code, args, ints, fs)

    # ------------------------------------------------------------ elementwise
    def _unary(mut self, code: Int, a: Int) -> Int:
        var shape = self.shapes[a]
        if self.wide:
            # lane w1456: the function of one value in float64; the reciprocal as 1 / a
            var given = self.widened(a)
            if code == _RECIPROCAL:
                var one = self.constant(1.0)
                return self._wide([one, given], [WIDE_BINARY, WIDE_DIV], shape)
            # lane w1463 (the statement kit in float64): every function of one value the wide operation has, by the
            # session's own code; one it has not (any other session code of one value; the sine, the cosine and the
            # hyperbolic tangent it has since lane w1478) is written as the function
            # RULE_WIDE_NO_FUNCTION + code, which the deriver refuses in words when the rule is bound
            # (autograd/function_rule_state.mojo `rule_pull`) and the wide operation when it runs.
            # Before, every code but three was written as the SIGN
            var which = RULE_WIDE_NO_FUNCTION + code
            if code == _SQRT:
                which = WIDE_SQRT
            elif code == _ABS:
                which = WIDE_ABS
            elif code == _SIGN:
                which = WIDE_SIGN
            elif code == _EXP_CODE:
                which = WIDE_EXP
            elif code == _LOG_CODE:
                which = WIDE_LOG
            elif code == _FLOOR_CODE:
                which = WIDE_FLOOR
            elif code == _SIN_CODE:  # lane w1478: the wide operation has the three since (autograd/wide_ops.mojo OP_WIDE_MORE_FIRST)
                which = WIDE_SIN
            elif code == _COS_CODE:
                which = WIDE_COS
            elif code == _TANH_CODE:
                which = WIDE_TANH
            return self._wide([given], [WIDE_UNARY, which], shape)
        return self.node(code, [a], List[Int](), List[Float32](), shape)

    def _binary(mut self, code: Int, a: Int, b: Int) raises -> Int:
        var shape = rn_broadcast(self.shapes[a], self.shapes[b])
        if self.wide:
            # lane w1456: the four operations in float64; the lesser and the greater of two values by a comparison
            if code == _ADD or code == _SUB or code == _MUL or code == _DIV:
                var which = WIDE_DIV
                if code == _ADD:
                    which = WIDE_ADD
                elif code == _SUB:
                    which = WIDE_SUB
                elif code == _MUL:
                    which = WIDE_MUL
                return self._wide_pair(which, a, b, shape)
            if code == _MINIMUM or code == _MAXIMUM:
                var first_wins = self.compare(RULE_LE if code == _MINIMUM else RULE_GE, a, b)
                # (audit w1463a: `pick`'s own node with one int behind its kind, which the wide operation does not read: 1
                # the lesser, 2 the greater. The deriver tells it from a choice a rule wrote: two equal values share the
                # gradient, as in float32: autograd/function_rule_state.mojo `_pull_wide`)
                var left = self.widened(a)
                var right = self.widened(b)
                var said: List[Int] = [WIDE_WHERE, 1]
                if code == _MAXIMUM:
                    said[1] = 2
                return self._wide([first_wins, left, right], said, shape)
            if code == _POW:  # lane w1463: a power whose exponent is a value (a statement's, an expression's)
                return self._wide_pair(WIDE_POW, a, b, shape)
            raise Error("ValueError: a derivative rule's operation " + String(code) + " of two values is not written in "
                        + "float64: the gradient of this float64 call is not served")
        return self.node(code, [a, b], List[Int](), List[Float32](), shape)

    def add(mut self, a: Int, b: Int) raises -> Int:
        return self._binary(_ADD, a, b)

    def sub(mut self, a: Int, b: Int) raises -> Int:
        return self._binary(_SUB, a, b)

    def mul(mut self, a: Int, b: Int) raises -> Int:
        return self._binary(_MUL, a, b)

    def div(mut self, a: Int, b: Int) raises -> Int:
        return self._binary(_DIV, a, b)

    def scale(mut self, a: Int, factor: Float32) -> Int:
        """a times a number (a itself for 1)."""
        if factor == Float32(1):
            return a
        var shape = self.shapes[a]
        if self.wide:  # lane w1456: the float64 of the number times a (exact for the number a rule writes as a float32)
            var by = self.constant(Float64(factor))
            return self._wide_pair(WIDE_MUL, a, by, shape)
        return self.node(_SCALE, [a], List[Int](), [factor], shape)

    def scale_exact(mut self, a: Int, factor: Float32, exact: Float64) -> Int:
        """a times a number a rule holds in both widths (lane w1457: a tableau's coefficient): `factor` in a float32
        program, `scale`'s own node; in a float64 one `exact`, the float64 number `factor` was rounded from (a itself
        for 1). A float32 program reads `factor` alone."""
        if not self.wide:
            return self.scale(a, factor)
        if exact == 1.0:
            return a
        var shape = self.shapes[a]
        var by = self.constant(exact)
        return self._wide_pair(WIDE_MUL, a, by, shape)

    def full_exact(mut self, dims: List[Int], value: Float32, exact: Float64) raises -> Int:
        """A tensor of one value a rule holds in both widths: `full` of `value` in a float32 program; in a float64 one
        every number is `exact` (ones times the number, a float64 product by 1: exact)."""
        if not self.wide:
            return self.full(dims, value)
        var ones = self.full(dims, Float32(1))
        var shape = self.shapes[ones]
        var by = self.constant(exact)
        return self._wide_pair(WIDE_MUL, ones, by, shape)

    def sqrt(mut self, a: Int) -> Int:
        return self._unary(_SQRT, a)

    def abs(mut self, a: Int) -> Int:
        return self._unary(_ABS, a)

    def sign(mut self, a: Int) -> Int:
        return self._unary(_SIGN, a)

    def reciprocal(mut self, a: Int) -> Int:
        return self._unary(_RECIPROCAL, a)

    def power(mut self, a: Int, exponent: Float32) -> Int:
        """a ** exponent, a not negative."""
        var shape = self.shapes[a]
        if self.wide:  # lane w1456
            var to = self.constant(Float64(exponent))
            return self._wide_pair(WIDE_POW, a, to, shape)
        return self.node(_POW, [a], List[Int](), [exponent], shape)

    def whole_power(mut self, a: Int, k: Int) raises -> Int:
        """a ** k for a whole k >= 1, by repeated squaring (any sign of a)."""
        var result = -1
        var square = a
        var left = k
        while left > 0:  # small-loop(the bits of a small whole exponent)
            if left % 2 == 1:
                result = square if result < 0 else self.mul(result, square)
            left //= 2
            if left > 0:
                square = self.mul(square, square)
        return result

    def compare(mut self, kind: Int, a: Int, b: Int) raises -> Int:
        """1.0 where the comparison RULE_* holds, else 0.0."""
        var shape = rn_broadcast(self.shapes[a], self.shapes[b])
        if self.wide:  # lane w1456: 1.0 or 0.0 as float64 numbers
            var left = self.widened(a)
            var right = self.widened(b)
            return self._wide([left, right], [WIDE_BINARY, WIDE_COMPARE, kind], shape)
        return self.node(_COMPARE, [a, b], [kind], List[Float32](), shape)

    def pick(mut self, condition: Int, a: Int, b: Int) raises -> Int:
        """a where `condition` is not 0, else b."""
        var shape = rn_broadcast(rn_broadcast(self.shapes[condition], self.shapes[a]), self.shapes[b])
        if self.wide:  # lane w1456
            var asked = self.widened(condition)
            var first = self.widened(a)
            var second = self.widened(b)
            return self._wide([asked, first, second], [WIDE_WHERE], shape)
        return self.node(_WHERE, [condition, a, b], List[Int](), List[Float32](), shape)

    # ------------------------------------------------------------ constants
    def full(mut self, dims: List[Int], value: Float32) raises -> Int:
        """A tensor of one value. (A wide program's: the float32 fill, widened: exact for the value a rule writes.)"""
        if len(dims) == 0:  # (the fill takes at least one axis)
            var line: List[Int] = [1]
            var one = self.node(_FULL, List[Int](), line, [value], ShapeN.of(line))
            if self.wide:
                one = self.widened(one)
            return self.reshape(one, dims)
        var filled = self.node(_FULL, List[Int](), dims, [value], ShapeN.of(dims))
        if self.wide:
            filled = self.widened(filled)
        return filled

    def number(mut self, like: Int, value: Float32) raises -> Int:
        """One number that broadcasts against value `like` without changing its rank."""
        return self.full(List[Int](length=self.rank(like), fill=1), value)

    def values(mut self, v: Int, ids: Bool) raises -> Int:
        """Value v as floating-point numbers: an integer (ids) tensor is read as its values (the session's `where` of a
        condition that holds everywhere converts it). After the program's last input. (Moved here from
        autograd/function_rules_linalg.mojo `rule_values`, which two rule modules used: lane w895's needs, lane w898.)"""
        if not ids:
            return v
        # (lane w1456: whole numbers are read as float32 numbers in both widths; a wide program widens them where it
        # computes with them. `wide` is put back before anything else is written)
        var was_wide = self.wide
        self.wide = False
        var ones = self.full(self.dims(v), Float32(1))
        var zeros = self.full(self.dims(v), Float32(0))
        var read_as = self.pick(ones, v, zeros)
        self.wide = was_wide
        return read_as

    def _places(mut self, n: Int, axis: Int) raises -> Int:
        """An (n, n) matrix of row numbers (axis 0) or column numbers (axis 1), counted from 1: float32 numbers in both
        widths (small whole numbers: a wide program widens them where it computes with them)."""
        var was_wide = self.wide
        self.wide = False
        var ones = self.full([n, n], Float32(1))
        self.wide = was_wide
        var shape = self.shapes[ones]
        return self.node(_CUMSUM, [ones], [axis, 0, 0], List[Float32](), shape)

    def pattern(mut self, n: Int, kind: Int) raises -> Int:
        """An (n, n) matrix of 1.0 where (row RULE_* column) holds: RULE_EQ the identity, RULE_NE what is off the
        diagonal, RULE_GE the lower triangle, RULE_LE the upper one (both with the diagonal)."""
        var row = self._places(n, 0)
        var column = self._places(n, 1)
        return self.compare(kind, row, column)

    def band(mut self, n: Int, width: Int) raises -> Int:
        """An (n, n) matrix of 1.0 where |row - column| <= width."""
        var row = self._places(n, 0)
        var column = self._places(n, 1)
        var difference = self.sub(row, column)
        var distance = self.abs(difference)
        var most = self.number(distance, Float32(width))
        return self.compare(RULE_LE, distance, most)

    # ------------------------------------------------------------ layout
    def reshape(mut self, a: Int, dims: List[Int]) raises -> Int:
        var shape = ShapeN.of(dims)
        if same_shape(shape, self.shapes[a]):
            return a
        if self.is_wide(a):  # lane w1456: the same float64 numbers in another shape (the tape's own view)
            var to: List[Int] = [WIDE_VIEW]
            for k in range(len(dims)):  # small-loop(the tensor's axes: at most 8)
                to.append(dims[k])
            return self._wide([a], to, shape)
        var ints: List[Int] = [0]
        for k in range(len(dims)):  # small-loop(the tensor's axes: at most 8)
            ints.append(dims[k])
        return self.node(_RESHAPE, [a], ints, List[Float32](), shape)

    def line(mut self, a: Int) raises -> Int:
        """a as one axis of all its values."""
        var dims: List[Int] = [self.shapes[a].count()]
        return self.reshape(a, dims)

    def permute(mut self, a: Int, axes: List[Int]) raises -> Int:
        """a with axis axes[k] in place k."""
        var ints: List[Int] = [0]
        var dims = List[Int]()
        var moved = False
        for k in range(len(axes)):  # small-loop(the tensor's axes: at most 8)
            ints.append(axes[k])
            dims.append(self.dim(a, axes[k]))
            if axes[k] != k:
                moved = True
        if not moved:
            return a
        if self.is_wide(a):  # lane w1456: the float64 numbers read in the axes' new order
            var steps = self._steps(a)
            var strides = List[Int]()
            for k in range(len(axes)):  # small-loop(the tensor's axes: at most 8)
                strides.append(steps[axes[k]])
            return self._take(a, dims, strides, 0, ShapeN.of(dims))
        return self.node(_PERMUTE, [a], ints, List[Float32](), ShapeN.of(dims))

    def transpose(mut self, a: Int) raises -> Int:
        """a with its last two axes swapped."""
        var axes = List[Int]()
        var r = self.rank(a)
        for k in range(r):  # small-loop(the tensor's axes: at most 8)
            axes.append(k)
        axes[r - 2] = r - 1
        axes[r - 1] = r - 2
        return self.permute(a, axes)

    def narrow(mut self, a: Int, axis: Int, start: Int, length: Int) raises -> Int:
        """`length` places of `axis` from `start`."""
        var dims = self.dims(a)
        var k = axis if axis >= 0 else axis + len(dims)
        var whole = dims[k]
        if start == 0 and length == whole:
            return a
        if self.is_wide(a):  # lane w1456: a run of float64 numbers along the axis
            var steps = self._steps(a)
            dims[k] = length
            return self._take(a, dims, steps, start * steps[k], ShapeN.of(dims))
        var ints: List[Int] = [k, 1 if start > 0 else 0, 0]
        if start > 0:
            ints.append(start)
        ints.append(length)
        if start + length < whole:
            ints.append(whole - start - length)
        dims[k] = length
        return self.node(_NARROW, [a], ints, List[Float32](), ShapeN.of(dims))

    def join(mut self, parts: List[Int], axis: Int) raises -> Int:
        """The parts one after another along `axis`."""
        if len(parts) == 1:
            return parts[0]
        var dims = self.dims(parts[0])
        var k = axis if axis >= 0 else axis + len(dims)
        var some_wide = False
        for i in range(len(parts)):  # small-loop(the joined parts)
            some_wide = some_wide or self.is_wide(parts[i])
        if some_wide:
            # lane w1456: float64 numbers one array after the other, two at a time (WIDE_JOIN takes two); a part that
            # holds float32 numbers is widened
            var behind = 1
            for j in range(k + 1, len(dims)):  # small-loop(the axes behind the joined one)
                behind *= dims[j]
            var joined = self.widened(parts[0])
            for i in range(1, len(parts)):  # small-loop(the joined parts)
                var next_part = self.widened(parts[i])
                var run_a = dims[k] * behind
                var run_b = self.dim(parts[i], k) * behind
                dims[k] += self.dim(parts[i], k)
                var ints: List[Int] = [WIDE_JOIN, run_a, run_b]
                for j in range(len(dims)):  # small-loop(the tensor's axes: at most 8)
                    ints.append(dims[j])
                joined = self._wide([joined, next_part], ints, ShapeN.of(dims))
            return joined
        for i in range(1, len(parts)):  # small-loop(the joined parts)
            dims[k] += self.dim(parts[i], k)
        return self.node(_CONCAT, parts, [k], List[Float32](), ShapeN.of(dims))

    def pad(mut self, a: Int, axis: Int, before: Int, after: Int) raises -> Int:
        """`before` and `after` zeros around `axis`; a negative count crops."""
        if before == 0 and after == 0:
            return a
        var dims = self.dims(a)
        var r = len(dims)
        var k = axis if axis >= 0 else axis + r
        if self.is_wide(a):
            # lane w1456: float64 zeros joined around the axis; a negative count is a run of it
            var kept = a
            if before < 0:
                kept = self.narrow(kept, k, -before, self.dim(kept, k) + before)
            if after < 0:
                kept = self.narrow(kept, k, 0, self.dim(kept, k) + after)
            var parts = List[Int]()
            if before > 0:
                var ahead = dims.copy()
                ahead[k] = before
                parts.append(self.full(ahead, Float32(0)))
            parts.append(kept)
            if after > 0:
                var behind = dims.copy()
                behind[k] = after
                parts.append(self.full(behind, Float32(0)))
            return self.join(parts, k)
        var ints = List[Int](length=2 * r, fill=0)
        ints[k] = before
        ints[r + k] = after
        dims[k] += before + after
        return self.node(_PAD, [a], ints, [Float32(0)], ShapeN.of(dims))

    def fit(mut self, a: Int, axis: Int, length: Int) raises -> Int:
        """`axis` cropped or padded with zeros at its end to `length`."""
        return self.pad(a, axis, 0, length - self.dim(a, axis))

    def flip(mut self, a: Int, axes: List[Int]) -> Int:
        """a read backwards along `axes`."""
        var shape = self.shapes[a]
        if self.is_wide(a):  # lane w1456: float64 numbers read from each flipped axis' last place, a negative stride
            var steps = self._steps(a)
            var extents = shape.dims()
            var offset = 0
            for j in range(len(axes)):  # small-loop(the flipped axes)
                var k = axes[j] if axes[j] >= 0 else axes[j] + shape.ndim
                if steps[k] > 0:  # (an axis named twice is flipped once)
                    offset += (extents[k] - 1) * steps[k]
                    steps[k] = -steps[k]
            return self._take(a, extents, steps, offset, shape)
        return self.node(_FLIP, [a], axes, List[Float32](), shape)

    def ends(mut self, a: Int, axis: Int, first: Float32, middle: Float32, last: Float32) raises -> Int:
        """a with the first place of `axis` times `first`, the last one times `last` and those between times `middle`;
        an axis of one place takes `first` where it differs from `middle`, else `last`."""
        if first == middle and middle == last:
            return self.scale(a, middle)
        var n = self.dim(a, axis)
        if n == 1:
            return self.scale(a, first if first != middle else last)
        var parts = List[Int]()
        var head = self.narrow(a, axis, 0, 1)
        parts.append(self.scale(head, first))
        if n > 2:
            var body = self.narrow(a, axis, 1, n - 2)
            parts.append(self.scale(body, middle))
        var tail = self.narrow(a, axis, n - 1, 1)
        parts.append(self.scale(tail, last))
        return self.join(parts, axis)

    # ------------------------------------------------------------ sums and products
    def _reduce(mut self, code: Int, a: Int, axes: List[Int]) raises -> Int:
        if len(axes) == 0:
            return a
        var ints: List[Int] = [1]
        var dims = self.dims(a)
        var operand = a
        if self.is_wide(a) and code != _SUM:
            # lane w1456: the largest of float64 numbers is asked by a guard alone, of flags (1.0, 0.0): their float32
            # nearest (exact for a flag), then the session's own reduction, below
            operand = self.narrowed(a)
        elif self.is_wide(a):
            # lane w1456: the sum of float64 numbers along each axis in turn (WIDE_SUM: one axis, in the float32 sums' fixed order)
            var summed = a
            for j in range(len(axes)):  # small-loop(the reduced axes: at most 8)
                var k = axes[j]
                var apart = 1
                for back in range(k + 1, len(dims)):  # small-loop(the axes behind the summed one)
                    apart *= dims[back]
                var words: List[Int] = [WIDE_SUM, dims[k], apart]
                dims[k] = 1
                for back in range(len(dims)):  # small-loop(the tensor's axes: at most 8)
                    words.append(dims[back])
                summed = self._wide([summed], words, ShapeN.of(dims))
            return summed
        for k in range(len(axes)):  # small-loop(the reduced axes: at most 8)
            ints.append(axes[k])
            dims[axes[k]] = 1
        return self.node(code, [operand], ints, List[Float32](), ShapeN.of(dims))

    def sum(mut self, a: Int, axes: List[Int]) raises -> Int:
        """The sum over `axes` (counted from 0; none: a itself), each kept with length 1."""
        return self._reduce(_SUM, a, axes)

    def largest(mut self, a: Int, axes: List[Int]) raises -> Int:
        """The largest value over `axes`, each kept with length 1."""
        return self._reduce(_MAX, a, axes)

    def worst(mut self, a: Int) raises -> Int:
        """The largest value of all of `a`, one value: what a guard answers."""
        var flat = self.line(a)
        return self._reduce(_MAX, flat, [0])

    def matmul(mut self, a: Int, b: Int) raises -> Int:
        """The matrix product of the last two axes; the leading ones broadcast."""
        var lead_a = self.lead(a, 2)
        var lead_b = self.lead(b, 2)
        var dims = rn_broadcast(ShapeN.of(lead_a), ShapeN.of(lead_b)).dims()
        dims.append(self.dim(a, -2))
        dims.append(self.dim(b, -1))
        if self.wide:
            return self._wide_matmul(a, b, dims)
        return self.node(_MATMUL, [a, b], List[Int](), List[Float32](), ShapeN.of(dims))

    def _wide_matmul(mut self, a: Int, b: Int, dims: List[Int]) raises -> Int:
        """Lane w1456: the matrix product of float64 numbers, a (.., M, K) times b (.., K, N): each product rounded once,
        a number's K products added in the float32 sums' fixed order (runs of 64 ascending from +0.0, then runs of 64
        partials): the order every column adds in. The leading extents of the two must be the same (a stack is not
        repeated here). Lane w1463: the wide operation's one node (below)."""
        var left = self.widened(a)
        var right = self.widened(b)
        var r = self.rank(left)
        var m = self.dim(left, -2)
        var inner = self.dim(left, -1)
        var n = self.dim(right, -1)
        if self.rank(right) != r or self.dim(right, -2) != inner:
            raise Error("ValueError: a derivative rule's matrix product of these shapes is not written in float64: the "
                        + "gradient of this float64 call is not served")
        for k in range(r - 2):  # small-loop(the stack's axes)
            if self.dim(left, k) != self.dim(right, k):
                raise Error("ValueError: a derivative rule's matrix product of stacks of different extents is not "
                            + "written in float64: the gradient of this float64 call is not served")
        # lane w1463 (audit w1457a): ONE node, the wide operation's own matrix product (autograd/wide.mojo WIDE_MATMUL):
        # the products are made where they are added, in the order they had here as two repeated arrays, their product
        # and its sum along K (the statements that stood here), so no number changes and no table of M x K x N products
        # is held (three were: some 2 GB for the discrete adjoint of 50 states over 100 steps)
        var words: List[Int] = [WIDE_MATMUL, m, inner, n]
        for k in range(len(dims)):  # small-loop(the tensor's axes: at most 8)
            words.append(dims[k])
        return self._wide([left, right], words, ShapeN.of(dims))

    def lead(self, v: Int, core: Int) -> List[Int]:
        """The extents before the last `core` axes: a stack's."""
        var dims = List[Int]()
        for k in range(self.rank(v) - core):  # small-loop(the tensor's axes: at most 8)
            dims.append(self.shapes[v].d[k])
        return dims^

    def sum_to(mut self, a: Int, target: ShapeN) raises -> Int:
        """a summed over the axes along which an input of shape `target` was repeated to a's shape: the adjoint of
        NumPy's broadcast."""
        var extra = self.rank(a) - target.ndim
        var axes = List[Int]()
        for k in range(self.rank(a)):  # small-loop(the tensor's axes: at most 8)
            if k < extra or (target.d[k - extra] == 1 and self.shapes[a].d[k] != 1):
                axes.append(k)
        var total = self.sum(a, axes)
        return self.reshape(total, target.dims())

    def conv2d(mut self, x: Int, weight: Int) raises -> Int:
        """The cross-correlation of x (N, C, H, W) with weight (O, C, h, w), step 1, no pad."""
        var dims: List[Int] = [self.dim(x, 0), self.dim(weight, 0), self.dim(x, 2) - self.dim(weight, 2) + 1,
                               self.dim(x, 3) - self.dim(weight, 3) + 1]
        if self.wide:  # lane w1456
            raise Error("ValueError: a derivative rule's convolution is not written in float64: the gradient of this "
                        + "float64 call is not served")
        return self.node(_CONV2D, [x, weight], [1, 0], List[Float32](), ShapeN.of(dims))

    # ------------------------------------------------------------ complex numbers as pairs (lane w1026)
    # A complex tensor of a session is float32 words with a last axis of 2, the real and the imaginary parts
    # (autograd/function_node.mojo `fn_tensor_shape`), and the gradient of a complex value z is dL/d re z + i dL/d im z,
    # PyTorch's convention. With it the adjoint of a holomorphic matrix map is the real one's with every ' read as the
    # CONJUGATE transpose and every product as the complex one: the four steps below. Each is session operations on the
    # two parts; nothing here is a kernel.
    def pair_part(mut self, a: Int, which: Int) raises -> Int:
        """The real (0) or the imaginary (1) parts of the pairs a (..., 2), as (...)."""
        var dims = self.dims(a)
        _ = dims.pop()
        var one = self.narrow(a, -1, which, 1)
        return self.reshape(one, dims)

    def pair_of(mut self, re: Int, im: Int) raises -> Int:
        """re + i im as pairs: (..., 2)."""
        var dims = self.dims(re)
        dims.append(1)
        var first = self.reshape(re, dims)
        var second = self.reshape(im, dims)
        var parts: List[Int] = [first, second]
        return self.join(parts, -1)

    def conjugate(mut self, a: Int) raises -> Int:
        """The conjugates of the pairs a (..., 2): the imaginary parts with the other sign."""
        return self.ends(a, self.rank(a) - 1, Float32(1), Float32(1), Float32(-1))

    def adjoint(mut self, a: Int, pairs: Bool) raises -> Int:
        """a' of a real stack (..., M, N); of pairs (..., M, N, 2) the conjugate transpose, the two axes before the last
        exchanged."""
        if not pairs:
            return self.transpose(a)
        var axes = List[Int]()
        var r = self.rank(a)
        for k in range(r):  # small-loop(the tensor's axes: at most 8)
            axes.append(k)
        axes[r - 3] = r - 2
        axes[r - 2] = r - 3
        var turned = self.permute(a, axes)
        return self.conjugate(turned)

    def pair_matmul(mut self, a: Int, b: Int) raises -> Int:
        """The matrix product of the pairs a (..., M, K, 2) and b (..., K, N, 2): (re re - im im) + i (re im + im re), four
        real products of the parts."""
        var ar = self.pair_part(a, 0)
        var ai = self.pair_part(a, 1)
        var br = self.pair_part(b, 0)
        var bi = self.pair_part(b, 1)
        var rr = self.matmul(ar, br)
        var ii = self.matmul(ai, bi)
        var ri = self.matmul(ar, bi)
        var ir = self.matmul(ai, br)
        var re = self.sub(rr, ii)
        var im = self.add(ri, ir)
        return self.pair_of(re, im)

    # ------------------------------------------------------------ the library's own functions
    def call(mut self, name: String, args: List[Int], members: String, dims: List[Int]) raises -> Int:
        """Public function `name` on values `args`; `members` the members of its JSON arguments (`rule_mark` names an
        array argument), `dims` the shape of the output the node answers (its first array of numbers)."""
        var text = String("{") + members + self.tail + "}"
        var called = self.node(OPS_FUNCTION, args, fn_node_words(name, text), List[Float32](), ShapeN.of(dims))
        if self.wide:
            # lane w1456: A FLOAT64 CALL ANSWERS FLOAT64 NUMBERS (autograd/ops_api.mojo `_function_tensor`): one of its
            # operands holds them (a function node lends a float64 tensor as the float64 array it is; the rule writes
            # the function's own dtype='float64' among `members` where the function computes by that word). `dims` are
            # the answer's array's in both widths
            var float64_call = False
            for k in range(len(args)):  # small-loop(the call's operands)
                float64_call = float64_call or self.is_wide(args[k])
            if float64_call:
                self.set_wide(called)
        return called

    def output(mut self, called: Int, k: Int, dims: List[Int]) raises -> Int:
        """Visible output `k` of the call that made value `called` (no second run). (Of a float64 call in a wide program:
        float64 numbers, as the call's own answer; an output of whole numbers is read with `node`.)"""
        var further = self.node(OPS_FUNCTION_OUTPUT, [called], [k], List[Float32](), ShapeN.of(dims))
        if self.is_wide(called):
            self.set_wide(further)
        return further

    def whole_output(mut self, called: Int, k: Int, dims: List[Int]) raises -> Int:
        """Visible output `k` of the call that made value `called`, which holds WHOLE numbers (int32 words: places,
        pivots, a mask, a count): `output`'s node, never marked as float64 numbers, whatever the call's width (lane
        w1463: the forward program of a float64 call is written in float64 too, and an output of whole numbers is
        none)."""
        return self.node(OPS_FUNCTION_OUTPUT, [called], [k], List[Float32](), ShapeN.of(dims))


struct RuleCall(Movable):
    """What a rule reads of the function node it differentiates."""
    var name: String
    var keys: List[String]
    var values: List[SchemaValue]
    var array_keys: List[String]
    var array_inputs: List[Int]
    var in_shapes: List[ShapeN]
    var in_ids: List[Bool]
    #: the shape of the output asked for, its number among the function's visible outputs, and whether the function
    #: answered it as complex numbers (then the last axis of its tensor, of 2, holds the parts)
    var out_shape: ShapeN
    var output: Int
    var complex: Bool
    #: the node's arguments as their JSON text, for a rule that hands an argument on as it was written (lane w937: whole
    #: numbers, which reach a rule as float tensors). Set by autograd/function_rules.mojo `fn_rule_programs`
    var arguments: String
    #: lane w1026: the call kept its function's kept output (core/function_call.mojo FUNCTION_KEEPS_OUTPUT: welch's spectra of
    #: the segments), so the rule reads it (`RuleBuild.keep_kept`) and makes it no second time. Set by `fn_rule_programs`
    #: for a rule that reads one; False for a call that kept none (a median of three segments or more)
    var kept: Bool
    #: what the binding depends on that no shape holds, as the rule's family read it from the call's record (autograd/
    #: rule_record.mojo): how many groups a test told apart, how many evaluations a search made; 0 for every other rule
    var extent: Int
    #: lane w1026 (lane w916a's need 7c): by input, whether its tensor holds COMPLEX numbers as pairs, a last axis of 2: a
    #: tensor an earlier function answered as complex, or one the node's argument marks "@complex". A shape cannot say
    #: it ((N, N, 2) is also a stack of N real matrices). Filled by `fn_rule_programs` for a rule that serves complex
    #: arrays (autograd/function_rules.mojo `fn_rule_pairs`); False for every input of every other rule, which refuses a
    #: complex answer as before
    var in_complex: List[Bool]
    #: lane w1110: the rule door's address (autograd/rule_door.mojo `RuleAsk.door`), set by the unit's rows that make this
    #: call and kept by a call a rule makes from it (`own.door = call.door`): `RuleBuild` hands it to its programs
    var door: Int
    #: lane w1456 (~/mojolearn-evidence/w1456/design.md section 3): THE CALL IS FLOAT64. `wide`: the output asked for is a
    #: float64 tensor of the session (a float64 call's float64 answer), so its gradient is float64 numbers and the rule's
    #: backward program is written in float64 (`RuleBuild`, by itself); `in_wide`: by input, whether its tensor holds
    #: float64 numbers (its gradient is then float64 too; a float32 input's is rounded once, where it leaves the
    #: program). `in_shapes` and `out_shape` are the ARRAYS' in both widths. False, and False for every input, for every
    #: call in float32. Set by autograd/rule_family.mojo `family_call` from the question; a rule is asked about a
    #: float64 call only when its family says it serves one (autograd/rule_door.mojo RULE_T_WIDE)
    var wide: Bool
    var in_wide: List[Bool]

    def __init__(out self, name: String, keys: List[String], values: List[SchemaValue], array_keys: List[String],
                 array_inputs: List[Int], in_shapes: List[ShapeN], in_ids: List[Bool], out_shape: ShapeN, output: Int,
                 complex: Bool):
        self.wide = False
        self.in_wide = List[Bool](length=len(in_shapes), fill=False)
        self.name = name.copy()
        self.keys = keys.copy()
        self.values = values.copy()
        self.array_keys = array_keys.copy()
        self.array_inputs = array_inputs.copy()
        self.in_shapes = in_shapes.copy()
        self.in_ids = in_ids.copy()
        self.out_shape = out_shape
        self.output = output
        self.complex = complex
        self.arguments = String("")
        self.kept = False
        self.extent = 0
        self.in_complex = List[Bool](length=len(in_shapes), fill=False)
        self.door = 0

    def at(self, name: String) -> Int:
        """The place of named value `name`, -1 when it was not given or is None."""
        for k in range(len(self.keys)):  # small-loop(the node's named values)
            if self.keys[k] == name:
                return k if self.values[k].kind != SCHEMA_VALUE_NONE else -1
        return -1

    def named(self, name: String) -> Bool:
        """The caller named value `name`, None included (an axis of None is not the default axis)."""
        for k in range(len(self.keys)):  # small-loop(the node's named values)
            if self.keys[k] == name:
                return True
        return False

    def truth(self, name: String, default: Bool) -> Bool:
        var k = self.at(name)
        if k < 0:
            return default
        if self.values[k].kind == SCHEMA_VALUE_TEXT:
            return self.values[k].text.byte_length() > 0
        return self.values[k].number != 0.0

    def whole(self, name: String, default: Int) -> Int:
        var k = self.at(name)
        return default if k < 0 else Int(self.values[k].number)

    def real(self, name: String, default: Float64) -> Float64:
        var k = self.at(name)
        return default if k < 0 else self.values[k].number

    def text(self, name: String, default: String) -> String:
        var k = self.at(name)
        if k < 0 or self.values[k].kind != SCHEMA_VALUE_TEXT:
            return default.copy()
        return self.values[k].text.copy()

    def is_text(self, name: String) -> Bool:
        var k = self.at(name)
        return k >= 0 and self.values[k].kind == SCHEMA_VALUE_TEXT

    def has_empty_list(self, read_empty: StaticString = "") -> Bool:
        """An argument is a list of nothing (axes=[]): what it means is each function's own, and no rule reads it, but for the one
        named `read_empty`, which the family's rule does (autograd/rule_family.mojo `RuleFamily.reads_empty`)."""
        for k in range(len(self.values)):  # small-loop(the node's named values)
            if (self.values[k].kind == SCHEMA_VALUE_NUMBERS and len(self.values[k].numbers) == 0
                    and self.keys[k] != read_empty):
                return True
        return False

    def whole_list(self, name: String) -> List[Int]:
        """A whole number or a list of them as a list (empty: not given)."""
        var found = List[Int]()
        var k = self.at(name)
        if k < 0:
            return found^
        if len(self.values[k].numbers) == 0:
            found.append(Int(self.values[k].number))
            return found^
        for i in range(len(self.values[k].numbers)):  # small-loop(a list argument's items: axes, extents, orders)
            found.append(Int(self.values[k].numbers[i]))
        return found^

    def array(self, name: String) -> Int:
        """The input array argument `name` names, -1 when it was not given."""
        for k in range(len(self.array_keys)):  # small-loop(the node's array arguments)
            if self.array_keys[k] == name:
                return self.array_inputs[k]
        return -1

    def device_text(self) -> String:
        """The member that hands the node's own device to a function a rule calls (nothing when it named none)."""
        var k = self.at("device")
        if k < 0 or self.values[k].kind != SCHEMA_VALUE_TEXT:
            return String("")
        return String(", \"device\": \"") + self.values[k].text + "\""


struct RuleBuild(Movable):
    """The programs of one rule. Its order: what the backward reads (`keep_*`), `gradient`, then operations of
    `backward`, `give` per input; the guard at any time."""
    #: inputs: the node's inputs in order, then the function's output (value `n`)
    var forward: RuleProgram
    var backward: RuleProgram
    var guard: RuleProgram
    var guard_text: String
    var saved: List[Int]
    var n: Int
    var needs: List[Bool]
    var in_ids: List[Bool]
    var given: List[Int]
    #: audit w1100b: what an error of the BACKWARD program means in the function's own terms, "" for a rule whose backward
    #: has no step that can fail on numbers the guard passed (autograd/nn_cbw.mojo `CbwOp.failed`)
    var failed: String
    #: lane w1106: `finish` drops the backward's steps that no gradient reads (a rule written as its function's own formula,
    #: autograd/function_rule_state.mojo, states all of it)
    var pruned: Bool
    #: lane w1456: the call is float64 (`RuleCall.wide`): the backward and the guard are written in float64
    #: (`RuleProgram.open_wide`), what the forward keeps is marked as the session holds it (`in_wide`; the answer and
    #: the function's other float outputs hold float64 numbers), and a gradient leaves the program in its input's
    #: width (`finish`). False: every statement below is what it was.
    #: lane w1463: THE FORWARD PROGRAM OF A FLOAT64 CALL IS WRITTEN IN FLOAT64 TOO (`__init__`): its inputs are marked as
    #: the session holds them and the function's output as float64 numbers, so every operation a rule writes into it
    #: on a float64 value is the wide one and NO FLOAT64 OUTPUT PASSES THROUGH A FLOAT32 OPERATION of a rule's forward
    #: (lane w1457's first doubt, settled by construction; what the forward answers unchanged was already moved word
    #: for word: autograd/ops_api.mojo `_cbw_run_forward` copies it with OPS_COPY, whose branch for a float64 tensor
    #: is `_wide_copy`, and a further output of a float64 call is its float64 field where it lies, `_function_tensor`).
    #: A value the forward computed is kept for the backward with its width (`keep_value`)
    var wide: Bool
    var in_wide: List[Bool]

    def __init__(out self, call: RuleCall, needs: List[Bool]):
        self.failed = String("")
        self.pruned = False
        self.wide = call.wide
        self.in_wide = call.in_wide.copy()
        self.forward = RuleProgram()
        self.backward = RuleProgram()
        self.guard = RuleProgram()
        self.guard_text = String("")
        self.saved = List[Int]()
        self.n = len(call.in_shapes)
        self.needs = needs.copy()
        self.in_ids = call.in_ids.copy()
        self.given = List[Int](length=self.n, fill=_NOT_GIVEN)
        for i in range(self.n):  # small-loop(the node's inputs)
            _ = self.forward.input(call.in_shapes[i], call.in_ids[i])
            _ = self.guard.input(call.in_shapes[i], call.in_ids[i])
        _ = self.forward.input(call.out_shape, False)
        _ = self.guard.input(call.out_shape, False)
        self.forward.answer(self.n)
        self.backward.tail = call.device_text()
        self.guard.tail = self.backward.tail.copy()
        self.forward.door = call.door  # lane w1110: a statement written into any of the three asks through it
        self.backward.door = call.door
        self.guard.door = call.door
        if call.wide:
            # lane w1456: the float64 width (the fields' note). The guard's inputs are the node's own tensors: marked as
            # the session holds them, and the function's output holds float64 numbers. Lane w1463: the forward's are the
            # same tensors, and it is written in float64 as the other two are (the field's note)
            self.forward.open_wide()
            self.backward.open_wide()
            self.guard.open_wide()
            for i in range(self.n):  # small-loop(the node's inputs)
                if call.in_wide[i]:
                    self.forward.set_wide(i)
                    self.guard.set_wide(i)
            self.forward.set_wide(self.n)
            self.guard.set_wide(self.n)

    def keep_input(mut self, i: Int) -> Int:
        """Input i of the node, for the backward."""
        self.forward.answer(i)
        self.saved.append(len(self.forward.p.outs) - 1)
        var kept = self.backward.input(self.forward.shapes[i], self.in_ids[i])
        if self.wide and self.in_wide[i]:  # (lane w1456: one Bool a kept value, when a rule is bound)
            self.backward.set_wide(kept)
        return kept

    def keep_answer(mut self) -> Int:
        """The function's output, for the backward."""
        self.saved.append(0)
        var kept = self.backward.input(self.forward.shapes[self.n], False)
        if self.wide:
            self.backward.set_wide(kept)
        return kept

    def keep_output(mut self, k: Int, dims: List[Int]) raises -> Int:
        """Another visible output of the same call (float values, of shape `dims`), for the backward. (Of a float64
        call: float64 numbers, as the call answered them.)"""
        var v = self.forward.output(self.n, k, dims)
        self.forward.answer(v)
        self.saved.append(len(self.forward.p.outs) - 1)
        var kept = self.backward.input(self.forward.shapes[v], False)
        if self.wide:
            self.backward.set_wide(kept)
        return kept

    def keep_ids(mut self, k: Int, dims: List[Int]) raises -> Int:
        """Another visible output of the same call that holds WHOLE numbers (int32: places, neighbours, pivots), as they are, for a function the
        backward calls with them (`keep_whole_output` answers their float values)."""
        var v = self.forward.whole_output(self.n, k, dims)
        self.forward.answer(v)
        self.saved.append(len(self.forward.p.outs) - 1)
        return self.backward.input(self.forward.shapes[v], True)

    def keep_whole_output(mut self, k: Int, dims: List[Int]) raises -> Int:
        """Another visible output of the same call that holds WHOLE numbers (int32 words: a mask, a status, a count), as
        their float values, for the backward (audit w1106a: a solver's own record of its active set). Converted in the
        forward's program, once, so the backward's input is a float tensor like every other."""
        var v = self.forward.whole_output(self.n, k, dims)
        var numbers = self.forward.values(v, True)
        self.forward.answer(numbers)
        self.saved.append(len(self.forward.p.outs) - 1)
        return self.backward.input(self.forward.shapes[numbers], False)

    def keep_value(mut self, v: Int) -> Int:
        """Value `v` that the rule's FORWARD program computed, for the backward (before `gradient`), in the width the
        forward made it in (lane w1463: a float64 call's forward computes float64 numbers, and the backward reads them
        as such; in a float32 call: the forward's answer, the saved place and the backward's input, as
        optimize/rules_solvers.mojo `_keep` wrote them, which is this now)."""
        self.forward.answer(v)
        self.saved.append(len(self.forward.p.outs) - 1)
        var kept = self.backward.input(self.forward.shapes[v], False)
        if self.wide and self.forward.is_wide(v):  # (one Bool a kept value, when a rule is bound)
            self.backward.set_wide(kept)
        return kept

    def keep_kept(mut self, dims: List[Int]) raises -> Int:
        """The function's kept output (lane w1026: an array the function made on its way and answered to this recording
        call alone, `RuleCall.kept`), of shape `dims`, for the backward: no second run of what made it."""
        return self.keep_output(FN_KEPT_NUMBER, dims)

    def gradient(mut self) -> Int:
        """The gradient of the loss in the function's output: the backward's last input."""
        var upstream = self.backward.input(self.forward.shapes[self.n], False)
        if self.wide:  # (lane w1456: the gradient of a float64 output is float64 numbers)
            self.backward.set_wide(upstream)
        return upstream

    def wants(self, i: Int) -> Bool:
        """Input i (-1: an argument not given) needs a gradient."""
        return i >= 0 and self.needs[i]

    def give(mut self, i: Int, v: Int) raises:
        """Value v is (one term of) the gradient of input i, whose shape it has or was repeated to."""
        if not self.wants(i):
            return
        var g = self.backward.sum_to(v, self.forward.shapes[i])
        self.given[i] = g if self.given[i] == _NOT_GIVEN else self.backward.add(self.given[i], g)

    def give_zero(mut self, i: Int) raises:
        """Input i (-1: an argument not given) has the gradient 0 for these arguments, and the rule SAYS so by this call: an
        explicit 0 of the input's shape, where it requires a gradient and has none yet. A rule calls this only where the
        answer does not depend on that input (a derivative of an order above the pieces' degree, a nearest value's place):
        an argument a rule leaves out by mistake is refused by its name (`forgotten`). Takes the incoming gradient first
        when the rule read none, so the backward's inputs stay before its nodes. Once per binding of such a rule."""
        if i < 0 or self.in_ids[i] or not self.needs[i] or self.given[i] != _NOT_GIVEN:
            return
        if self.backward.p.n_in == len(self.saved):
            _ = self.gradient()
        self.given[i] = self.backward.full(self.forward.shapes[i].dims(), Float32(0))

    def zero_rest(mut self) raises:
        """`give_zero` of every input the rule has given no gradient: only where the answer depends on NONE of what is left
        (an output the values do not enter). A rule that leaves one argument at 0 names it (`give_zero`), so that another
        one it forgets is still refused by name (lanes w927, w927a)."""
        for i in range(self.n):  # small-loop(the node's inputs)
            self.give_zero(i)

    def refuse_if(mut self, flag: Int, words: String) raises:
        """The rule has no derivative where value `flag` of the guard program is not 0 anywhere."""
        var one = self.guard.worst(flag)
        self.guard.answer(one)
        self.guard_text = words.copy()

    def bad_answer(mut self, zero: Bool) raises -> Int:
        """A line of the guard: 1.0 for each value of the function's output that is not finite, or (`zero`) is 0."""
        var y = self.guard.line(self.n)
        var none = self.guard.number(y, Float32(0))
        var itself = self.guard.sub(y, y)  # 0, and not a number for an infinity or a NaN
        var flag = self.guard.compare(RULE_NE, itself, none)
        if zero:
            var at = self.guard.compare(RULE_EQ, y, none)
            flag = self.guard.add(flag, at)
        return flag

    def refuse_answer(mut self, zero: Bool, words: String) raises:
        """No derivative where a value of the function's output is not finite, or (`zero`) is 0."""
        var flag = self.bad_answer(zero)
        self.refuse_if(flag, words)

    def forgotten(self, call: RuleCall, constants: List[String], mut name: String) -> Int:
        """The first input that requires a gradient and that the rule gave none, -1 when there is none; `name`: the array
        argument that names it ("" when none does). `constants`: the arguments the answer does not depend on, whose
        gradient is 0 and need not be given. Asked before `finish`, which would answer zeros for it (lane w906: a rule
        that left an argument out answered 0 for it, and nothing said so)."""
        name = String("")
        for i in range(self.n):  # small-loop(the node's inputs)
            if self.in_ids[i] or not self.needs[i] or self.given[i] != _NOT_GIVEN:
                continue
            var listed = False
            for k in range(len(call.array_keys)):  # small-loop(the node's array arguments)
                if call.array_inputs[k] != i:
                    continue
                listed = True
                if call.array_keys[k] not in constants:
                    name = call.array_keys[k].copy()
                    return i
            if not listed and "@fit" not in constants:  # (a tensor the estimator was fitted on has no argument's name)
                return i
        return -1

    def gives_nothing(self) -> Bool:
        """The rule gave no gradient at all: every argument that requires one is a constant of the answer, or the rule
        refuses these arguments whatever the numbers (its guard's words say why)."""
        for i in range(self.n):  # small-loop(the node's inputs)
            if self.given[i] != _NOT_GIVEN:
                return False
        return True

    def finish(mut self) raises:
        """The backward's outputs: one per input that holds float values, zeros for one that needs no gradient or whose
        gradient is 0 (`forgotten` has refused every other), and zeros for the function's output itself (it is a constant
        of the custom operation that carries the rule)."""
        if self.backward.p.n_in == len(self.saved) and self.backward.p.n_nodes() == 0:
            # a rule that gives nothing (a solve whose start alone requires a gradient) read no incoming gradient; the
            # custom operation gives its backward one all the same (lane w906: the node was refused when it ran, "the
            # backward program takes 0 inputs; it must take 1")
            _ = self.gradient()
        for i in range(self.n):  # small-loop(the node's inputs)
            if self.in_ids[i]:
                continue
            var g = self.given[i]
            if g == _NOT_GIVEN:
                g = self.backward.full(self.forward.shapes[i].dims(), Float32(0))
            if self.wide:
                # lane w1456: a gradient leaves the program in its input's width: float64 numbers for a float64 tensor,
                # and for a float32 one the float32 nearest, THE ONE ROUNDING of this gradient
                if self.in_wide[i]:
                    g = self.backward.widened(g)
                else:
                    g = self.backward.narrowed(g)
            self.backward.answer(g)
        var none = self.backward.full(self.forward.shapes[self.n].dims(), Float32(0))
        self.backward.answer(none)
        if self.pruned:
            rule_prune(self.backward.p)


# ================================================================================================ finishing a rule
# (lane w1110: moved here, unchanged in what they do, from the one table of rules there was,
# so that the rows of every unit that holds rules finish a rule with the same statements)
#: autograd/function_args.mojo FN_VALUE_MARK, restated (this module compiles nothing of the session's arguments)
comptime _VALUE_MARK = "@value"


def rule_constants_of(table: StaticString, call: RuleCall) raises -> List[String]:
    """The arguments of `call` that its answer does not depend on, by the line of `table` that names the function
    ("path#k" for its output k | the arguments): a family's own table of THE ARGUMENTS AN ANSWER DOES NOT DEPEND ON
    (decomposition/rule_rows_linalg.mojo LINALG_CONSTANTS is the form); none for most functions."""
    var path = call.name.copy()
    if call.output != 0:
        path += "#" + String(call.output)
    var row = String("")
    if rule_row(table, path, row) < 0:
        return List[String]()
    var columns = rule_cut(row, ord("|"))
    return rule_cut(columns[1], ord(","))


def _unnamed_words(arguments: String, which: Int) raises -> String:
    """The refusal of a rule that left out input `which`, which no array argument names: a tensor given where the function
    takes a value ({"@value": i}), by its argument's name, or one an estimator was fitted on."""
    if arguments.byte_length() > 0:
        var doc = JsonDoc()
        var raw = List[UInt8](capacity=arguments.byte_length())
        raw.extend(arguments.as_bytes())
        var root = json_parse(doc, raw)
        for k in range(json_count(doc, root)):  # small-loop(the function's arguments, on the way to a refusal)
            var node = doc.kids[root][k]
            if (json_kind(doc, node) == JSON_OBJECT and json_member(doc, node, String(_VALUE_MARK)) >= 0
                    and json_number_int(doc, json_member(doc, node, String(_VALUE_MARK))) == which):
                return String("the rule gives no gradient with respect to '") + doc.names[root][k] + "', which requires one"
    return String("the rule gives no gradient with respect to a tensor the estimator was fitted on, which requires one")


def rule_built(call: RuleCall, mut build: RuleBuild, constants: List[String], arguments: String,
               mut forward: OpsProgram, mut backward: OpsProgram, mut saved: List[Int], mut guard: FnGuard) raises -> Bool:
    """A rule a family has written into `build`, finished: its three programs into `forward`, `backward`, `saved` and
    `guard`. EVERY GRADIENT THAT IS ASKED IS GIVEN, OR THE BACKWARD IS REFUSED BY NAME (lane w906): an argument a rule left
    out had the gradient 0, and nothing said so; `constants`: the arguments the answer does not depend on
    (`rule_constants_of`). False: an argument that requires a gradient got none; `guard.text` says which, the programs
    keep what they held. Once per binding."""
    var left_out = String("")
    var which = build.forgotten(call, constants, left_out)
    if which >= 0:
        if build.gives_nothing() and build.guard_text.byte_length() > 0:
            guard.text = build.guard_text.copy()  # (a rule that refuses these arguments whatever the numbers says why)
        elif left_out.byte_length() > 0:
            guard.text = String("the rule gives no gradient with respect to '") + left_out + "', which requires one"
        else:
            guard.text = _unnamed_words(arguments, which)
        return False
    build.finish()
    swap(forward, build.forward.p)
    swap(backward, build.backward.p)
    swap(saved, build.saved)
    guard = FnGuard()
    guard.failed = build.failed.copy()
    if build.guard_text.byte_length() > 0:
        guard.text = build.guard_text.copy()
        swap(guard.program, build.guard.p)
        _split_nodes(guard.program, guard.ints, guard.fs)
    return True


def rule_inline_made(call: RuleCall, mut build: RuleBuild, mut forward: OpsProgram, mut backward: OpsProgram,
                     mut saved: List[Int], mut condition: OpsProgram, mut condition_words: String,
                     mut left_out: String) raises -> Bool:
    """A rule a family has written into `build` for a function that a STATEMENT of another rule calls
    (autograd/rule_door.mojo RULE_OP_INLINE; the statements autograd/function_rule_state.mojo `_pull_call` held): finished
    as `rule_built` does, with no argument held constant, and its guard handed on as the program and the words it is
    (the deriver writes it into the statement's own guard). False: an array that moves got no gradient; `left_out` names
    it. Once per call of a statement per binding."""
    var nothing = List[String]()
    if build.forgotten(call, nothing, left_out) >= 0:
        return False
    build.finish()
    swap(forward, build.forward.p)
    swap(backward, build.backward.p)
    swap(saved, build.saved)
    if build.guard_text.byte_length() > 0:
        condition_words = build.guard_text.copy()
        swap(condition, build.guard.p)
    return True
