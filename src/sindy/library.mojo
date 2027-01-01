# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FEATURE LIBRARY: the array its object holds (sindy/words.mojo PK_*, LB_*), the features it has over so many inputs, each a product of
factors with its name, and the table a column evaluates them from (FT_*). Host, once a call, over a library's features and never over
samples; no state.

A library is a list of operations in postfix order, so a library made of libraries is their operations one behind another and an operation
that joins or multiplies the lists they leave: nothing here calls itself."""
from std.memory import bitcast
from autograd.program_literals import ProgramLiterals
from core.d64_words import dw
from sindy.weak import SindyBoxes
from sindy.words import (
    DF_FINITE, DF_SMOOTHED, DF_SPECTRAL, DF_SPLINE, DF_TREND, OF_COLS, OF_ROWS, OP_CONSTRAINED, OP_FIELDS, OP_MIOSR, OP_STLSQ, PK_DERIVATIVE, PK_OPTIMIZER,
    FA_POWER, FA_PROGRAM, FA_UNARY, FT_FACTOR, FT_FACTOR_AT, FT_FEATURES, FT_INPUTS, FT_LEN, FT_OUTPUTS, FT_PROGRAMS, FT_PROGRAM_AT, FT_SLOTS,
    LB_CONCAT, LB_FOURIER, LB_FUNCTIONS, LB_IDENTITY, LB_PDE, LB_POLYNOMIAL, LB_PROGRAM, LB_TENSOR, LB_WEAK, PK_LEN, PK_LIBRARY, PK_MAGIC, PK_OPS,
    PK_WORDS, PR_COUNT, PR_FIRST, PR_INPUTS, PR_INPUTS_AT, PR_LEN, PR_PLAN, SINDY_MOST_FEATURES,
)
from usermodel.lower import UmRecord, um_plan_header, um_widen_plan
from usermodel.packing import number_at
from usermodel.words import (
    UH_D, UH_OUTN, UH_SLOTS, UO_ABS, UO_COS, UO_ERF, UO_EXP, UO_LOG, UO_RECIP, UO_RELU, UO_SIGMOID, UO_SIN, UO_SOFTPLUS, UO_SQRT, UO_TANH,
)

comptime _W32 = MutPointer[UInt32, MutUntrackedOrigin]


# ---------------------------------------------------------------- a packed object


def pack_open(magic: Int) -> List[UInt32]:
    """An object without operations."""
    var words = List[UInt32](length=PK_LEN, fill=UInt32(0))
    words[PK_MAGIC] = UInt32(magic)
    words[PK_WORDS] = UInt32(PK_LEN)
    return words^


def pack_op(mut words: List[UInt32], code: Int, fields: List[UInt32]):
    """One more operation."""
    words.append(UInt32(code))
    words.append(UInt32(2 + len(fields)))
    words.extend(Span(fields))
    words[PK_OPS] += 1
    words[PK_WORDS] = UInt32(len(words))


def pack_whole(mut fields: List[UInt32], value: Int):
    """A whole number of any sign, two words."""
    var bits = bitcast[DType.uint64](Int64(value))
    fields.append((bits & UInt64(0xFFFFFFFF)).cast[DType.uint32]())
    fields.append((bits >> UInt64(32)).cast[DType.uint32]())


def unpack_whole(words: List[UInt32], at: Int) -> Int:
    return Int(bitcast[DType.int64](words[at].cast[DType.uint64]() | (words[at + 1].cast[DType.uint64]() << UInt64(32))))


def pack_text(mut fields: List[UInt32], text: String):
    """The bytes of a text, a word each, behind their count."""
    var bytes = text.as_bytes()
    fields.append(UInt32(len(bytes)))
    for k in range(len(bytes)):  # small-loop(one name's bytes)
        fields.append(UInt32(bytes[k]))


def unpack_text(words: List[UInt32], mut at: Int) raises -> String:
    var count = Int(words[at])
    at += 1
    var bytes = List[UInt8](capacity=count)
    for k in range(count):  # small-loop(one name's bytes)
        bytes.append(words[at + k].cast[DType.uint8]())
    at += count
    return String(from_utf8=Span(bytes))


def packed_of(address: Int, count: Int, magic: Int, wrong: String) raises -> List[UInt32]:
    """The words of an object an array holds; `wrong` refuses any other array."""
    var words = List[UInt32]()
    if address != 0 and count >= PK_LEN:
        words.extend(Span(unsafe_ptr=_W32(unsafe_from_address=address), length=count))
    return packed_checked(words^, magic, wrong)


def _texts_end(words: List[UInt32], first: Int, count: Int, end: Int) -> Int:
    """Where `count` texts from `first` on end; -1: behind `end`."""
    var at = first
    for _ in range(count):  # small-loop(the names; it stops at `end`)
        if at >= end:
            return -1
        at += 1 + Int(words[at])
    return at


def _op_end(words: List[UInt32], magic: Int, at: Int, end: Int) -> Int:
    """Where the operation at `at` ends by its own counts (sindy/words.mojo LB_*, DF_*, OP_*), read below `end` alone; -1: none has them."""
    var code = Int(words[at])
    var f = at + 2
    if magic == PK_DERIVATIVE:
        if code == DF_FINITE:
            return f + 6
        if code == DF_SPLINE or code == DF_TREND:
            return f + 6
        if code == DF_SMOOTHED:
            return f + 8
        return f + 3 if code == DF_SPECTRAL else -1
    if magic == PK_OPTIMIZER:
        var settled = f + 2 * OP_FIELDS
        if code < OP_STLSQ or code > OP_MIOSR or settled > end:
            return -1
        var rows = number_at[DType.uint32](words, f + 2 * OF_ROWS)
        var cols = number_at[DType.uint32](words, f + 2 * OF_COLS)
        if code == OP_MIOSR:
            return settled + 2 * Int(rows) if rows >= 0.0 and rows < 1.0e9 and cols == 0.0 else -1
        if code != OP_CONSTRAINED:
            return settled if rows == 0.0 else -1
        if not (rows >= 1.0 and rows < 1.0e9 and cols >= 1.0 and cols < 1.0e9):
            return -1
        return settled + 2 * Int(rows) * (Int(cols) + 1)
    if code == LB_CONCAT or code == LB_TENSOR:
        return f + 1
    if code == LB_PDE:
        if f + 5 > end:
            return -1
        var line = f + 5
        for _ in range(Int(words[f + 4])):  # small-loop(the axes; it stops at `end`)
            if line >= end:
                return -1
            line += 1 + 2 * Int(words[line])
        return line
    if code == LB_WEAK:
        return -1 if f + 6 > end else f + 6 + 2 * (Int(words[f + 4]) + Int(words[f + 5]))
    if code < LB_POLYNOMIAL or code > LB_PROGRAM or f >= end:
        return -1
    var own = f + 1 + Int(words[f])  # (behind the chosen inputs)
    if code == LB_POLYNOMIAL:
        return own + 4
    if code == LB_FOURIER:
        return own + 3
    if code == LB_IDENTITY:
        return own
    if code == LB_FUNCTIONS:
        if own + 2 > end:
            return -1
        var many = Int(words[own + 1])
        return _texts_end(words, own + 2 + many, many, end)
    if own + 6 > end:
        return -1
    var texts = _texts_end(words, own + 6, Int(words[own + 1]), end)
    return -1 if texts < 0 else texts + 2 * Int(words[own + 2]) + Int(words[own + 3]) + Int(words[own + 4]) + 3 * Int(words[own + 5])


def packed_checked(var words: List[UInt32], magic: Int, wrong: String) raises -> List[UInt32]:
    """Such words, whole: every operation lies inside them and has the words its counts say, so what reads one stays inside it."""
    var whole = len(words) >= PK_LEN and Int(words[PK_MAGIC]) == magic and Int(words[PK_WORDS]) == len(words)
    if whole:
        var at = PK_LEN
        for _ in range(Int(words[PK_OPS])):  # small-loop(the operations)
            var end = at + 2
            if end <= len(words):
                end = at + Int(words[at + 1])
            if end < at + 2 or end > len(words) or _op_end(words, magic, at, end) != end:
                whole = False
                break
            at = end
        whole = whole and at == len(words) and (magic == PK_LIBRARY or Int(words[PK_OPS]) == 1)
    if not whole:
        raise Error("TypeError: " + wrong)
    return words^


# ---------------------------------------------------------------- the functions a custom library names


def function_code(name: String) -> Int:
    """The factor of a function by its name: a whole power as -(the power), else FA_UNARY and an operation; 0: none has it."""
    var names: List[String] = ["exp", "log", "sqrt", "sigmoid", "expit", "tanh", "softplus", "abs", "sin", "cos", "reciprocal", "relu", "erf"]
    var codes: List[Int] = [UO_EXP, UO_LOG, UO_SQRT, UO_SIGMOID, UO_SIGMOID, UO_TANH, UO_SOFTPLUS, UO_ABS, UO_SIN, UO_COS, UO_RECIP, UO_RELU,
                            UO_ERF]
    for k in range(len(names)):  # small-loop(the few names)
        if names[k] == name:
            return FA_UNARY + codes[k]
    if name == "identity":
        return -1
    if name == "square":
        return -2
    if name == "cube":
        return -3
    return 0


comptime FUNCTION_WORDS = "'identity', 'square', 'cube', 'exp', 'log', 'sqrt', 'sin', 'cos', 'tanh', 'sigmoid', 'softplus', 'abs', 'reciprocal', 'relu' and 'erf'"


# ---------------------------------------------------------------- libraries made of libraries


def library_joined(mut words: List[UInt32], other: List[UInt32], chosen: List[Int], where: String) raises:
    """`other`'s operations behind `words`' own. `chosen` (empty: all) are the inputs `other` sees: its input k is input chosen[k]."""
    var at = PK_LEN
    for _ in range(Int(other[PK_OPS])):  # small-loop(the operations)
        var code = Int(other[at])
        var many = Int(other[at + 1])
        var fields = List[UInt32]()
        var first = at + 2
        if code < LB_CONCAT and len(chosen) > 0:
            var own = Int(other[first])
            if own == 0:
                fields.append(UInt32(len(chosen)))
                for k in range(len(chosen)):  # small-loop(the inputs)
                    fields.append(UInt32(chosen[k]))
            else:
                fields.append(UInt32(own))
                for k in range(own):  # small-loop(the inputs)
                    var which = Int(other[first + 1 + k])
                    if which >= len(chosen):
                        raise Error("ValueError: " + where + ": a library inside takes input " + String(which) + " of the "
                                    + String(len(chosen)) + " it is given")
                    fields.append(UInt32(chosen[which]))
            first += 1 + own
        if code == LB_PDE and len(chosen) > 0:
            raise Error("ValueError: " + where + ": a PDELibrary takes every input: leave inputs_per_library None for it")
        for k in range(first, at + many):  # admission: one operation's words
            fields.append(other[k])
        pack_op(words, code, fields)
        at += many


def library_join(mut words: List[UInt32], code: Int, lists: Int):
    """The operation that joins (LB_CONCAT) or multiplies (LB_TENSOR) the last `lists` lists."""
    var fields: List[UInt32] = [UInt32(lists)]
    pack_op(words, code, fields)


# ---------------------------------------------------------------- the features


@fieldwise_init
struct SindyFactor(ImplicitlyCopyable, Movable):
    """A factor (FA_*): its input, its number, or its whole number: a power, or a place among the programs' numbers."""

    var code: Int
    var input: Int
    var number: Float64
    var whole: Int


struct SindyFeature(Copyable, Movable):
    var name: String
    var factors: List[SindyFactor]

    def __init__(out self, var name: String, var factors: List[SindyFactor]):
        self.name = name^
        self.factors = factors^


struct SindyProgram(Movable):
    """A program of a library: its record, the inputs its own stand for, and where its numbers begin among all programs'."""

    var record: UmRecord
    var inputs: List[Int]
    var first: Int
    var count: Int

    def __init__(out self, var record: UmRecord, var inputs: List[Int], first: Int, count: Int):
        self.record = record^
        self.inputs = inputs^
        self.first = first
        self.count = count


def times(a: SindyFeature, b: SindyFeature) -> SindyFeature:
    """The product of two features, powers of one input joined."""
    var factors = a.factors.copy()
    for k in range(len(b.factors)):  # small-loop(a feature's factors)
        var f = b.factors[k]
        var met = False
        if f.code == FA_POWER:
            for e in range(len(factors)):  # small-loop(as above)
                if factors[e].code == FA_POWER and factors[e].input == f.input:
                    factors[e] = SindyFactor(FA_POWER, f.input, 0.0, factors[e].whole + f.whole)
                    met = True
                    break
        if not met:
            factors.append(f)
    var name = a.name.copy()
    if a.name == "1":
        name = b.name.copy()
    elif b.name != "1":
        name = a.name + " " + b.name
    return SindyFeature(name^, factors^)


struct SindyLibrary(Movable):
    """A library over the inputs of one call: `states` numbers of the state, then `controls`, then, of a PDELibrary, each state's spatial
    derivatives, a multi-index after another."""

    var features: List[SindyFeature]
    var programs: List[SindyProgram]
    var outputs: Int
    var names: List[String]           # the inputs'
    var states: Int
    var controls: Int
    var orders: List[List[Int]]       # a PDELibrary's multi-indices, an order an axis
    var grids: List[List[Float64]]    # its axes' places
    var spatial: Bool
    var weak: List[SindyBoxes]        # a WeakPDELibrary's boxes: one, or none
    var kinds: List[Int]              # its features': the multi-index (its number + 1) whose derivative of a state the feature is, 0: no such
    var differences: Bool             # whether a feature reads a derivative in space

    def __init__(out self, var names: List[String], states: Int, controls: Int):
        self.features = List[SindyFeature]()
        self.programs = List[SindyProgram]()
        self.outputs = 0
        self.names = names^
        self.states = states
        self.controls = controls
        self.orders = List[List[Int]]()
        self.grids = List[List[Float64]]()
        self.spatial = False
        self.weak = List[SindyBoxes]()
        self.kinds = List[Int]()
        self.differences = True

    def weakened(mut self):
        """Of a weak library: a feature that is a state's derivative becomes the state, its derivative the test function's (`kinds`)."""
        var first = self.states + self.controls
        var used = False
        for f in range(len(self.features)):  # small-loop(the features)
            var kind = 0
            for k in range(len(self.features[f].factors)):  # small-loop(a feature's factors)
                var one = self.features[f].factors[k]
                if one.code == FA_PROGRAM or one.input < first:
                    continue
                if len(self.features[f].factors) == 1 and one.code == FA_POWER and one.whole == 1:
                    kind = 1 + (one.input - first) // self.states
                    self.features[f].factors[0] = SindyFactor(FA_POWER, (one.input - first) % self.states, 0.0, 1)
                else:
                    used = True
            self.kinds.append(kind)
        self.differences = used
        self.spatial = len(self.grids) > 0

    def inputs(self) -> Int:
        """The columns of the table of inputs."""
        return self.states + self.controls + len(self.orders) * self.states


def _one() -> SindyFeature:
    return SindyFeature(String("1"), List[SindyFactor]())


def _raised(name: String, input: Int, power: Int) -> SindyFeature:
    var text = name.copy() if power == 1 else name + "^" + String(power)
    var factors: List[SindyFactor] = [SindyFactor(FA_POWER, input, 0.0, power)]
    return SindyFeature(text^, factors^)


def _called(name: String, code: Int, input: Int, number: Float64) -> SindyFeature:
    var factors: List[SindyFactor] = [SindyFactor(code, input, number, 0)]
    return SindyFeature(name.copy(), factors^)


def _too_many(where: String) -> Error:
    return Error("ValueError: " + where + ": the library has more than " + String(SINDY_MOST_FEATURES) + " features over these inputs: lower "
                 + "its degree, or choose its inputs with GeneralizedLibrary")


def _polynomial(names: List[String], inputs: List[Int], degree: Int, interaction: Bool, only: Bool, bias: Bool,
                where: String) raises -> List[SindyFeature]:
    """1, then the products by degree in scikit-learn's order; without interaction the powers of one input after another."""
    var made = List[SindyFeature]()
    if bias:
        made.append(_one())
    var many = len(inputs)
    if not interaction:
        for k in range(many):  # small-loop(the inputs)
            for power in range(1, degree + 1):  # small-loop(the degree)
                if len(made) > SINDY_MOST_FEATURES:
                    raise _too_many(where)
                made.append(_raised(names[inputs[k]], inputs[k], power))
        return made^
    for power in range(1, degree + 1):  # small-loop(the degree)
        if only and power > many:
            break
        var picked = List[Int]()
        for e in range(power):  # small-loop(the first product of the degree)
            picked.append(e if only else 0)
        while True:  # driver-loop: over the products of one degree
            if len(made) > SINDY_MOST_FEATURES:
                raise _too_many(where)
            var product = _one()
            var e = 0
            while e < power:  # small-loop(the picked inputs, equal ones together)
                var same = 1
                while e + same < power and picked[e + same] == picked[e]:  # small-loop(as above)
                    same += 1
                product = times(product, _raised(names[inputs[picked[e]]], inputs[picked[e]], same))
                e += same
            made.append(product^)
            var last = power - 1  # the last place that can still rise
            while last >= 0 and picked[last] == (many - power + last if only else many - 1):  # small-loop(as above)
                last -= 1
            if last < 0:
                break
            var value = picked[last] + 1
            for k in range(last, power):  # small-loop(as above)
                picked[k] = value + (k - last if only else 0)
    return made^


def _multi_indices(axes: Int, order: Int) -> List[List[Int]]:
    """Every multi-index of 1 to `order` derivatives over the axes, the last axis' order the fastest."""
    var made = List[List[Int]]()
    var one = List[Int](length=axes, fill=0)
    while True:  # driver-loop: over the multi-indices
        var k = axes - 1
        while k >= 0 and one[k] == order:  # small-loop(the axes)
            one[k] = 0
            k -= 1
        if k < 0:
            return made^
        one[k] += 1
        var whole = 0
        for e in range(axes):  # small-loop(the axes)
            whole += one[e]
        if whole <= order:
            made.append(one.copy())


def library_expand(words: List[UInt32], names: List[String], states: Int, controls: Int, where: String) raises -> SindyLibrary:
    """The features of a packed library over `states` + `controls` inputs of those names."""
    var lib = SindyLibrary(names.copy(), states, controls)
    var stack = List[List[SindyFeature]]()
    var at = PK_LEN
    for _ in range(Int(words[PK_OPS])):  # driver-loop: over the library's operations
        var code = Int(words[at])
        var next_at = at + Int(words[at + 1])
        var f = at + 2
        if code < LB_CONCAT:
            var inputs = List[Int]()
            var many = Int(words[f])
            f += 1
            for k in range(many):  # small-loop(the chosen inputs)
                inputs.append(Int(words[f + k]))
                if inputs[k] >= states + controls:
                    raise Error("ValueError: " + where + ": the library takes input " + String(inputs[k]) + " of " + String(states + controls))
            f += many
            if many == 0:
                for k in range(states + controls):  # small-loop(the inputs)
                    inputs.append(k)
            stack.append(_listed(lib, words, code, f, inputs^, where))
        elif code == LB_PDE:
            _spatial(lib, words, f, stack, where)
        elif code == LB_WEAK:
            _boxes(lib, words, f, where)
        else:
            var lists = Int(words[f])
            if lists < 1 or lists > len(stack):
                raise Error("RuntimeError: " + where + ": a damaged library")
            var made = stack[len(stack) - lists].copy()
            for k in range(len(stack) - lists + 1, len(stack)):  # small-loop(the lists)
                if code == LB_CONCAT:
                    if len(made) + len(stack[k]) > SINDY_MOST_FEATURES:
                        raise _too_many(where)
                    made.extend(stack[k].copy())
                    continue
                if len(made) * len(stack[k]) > SINDY_MOST_FEATURES:
                    raise _too_many(where)
                var products = List[SindyFeature]()
                for a in range(len(made)):  # driver-loop: over the features of one list
                    for b in range(len(stack[k])):  # and of the next
                        var both = times(made[a], stack[k][b])
                        both.name = made[a].name + " " + stack[k][b].name  # (the constant's "1" is a name like another here: "1 x0")
                        products.append(both^)
                made = products^
            for _ in range(lists):  # small-loop(the lists)
                _ = stack.pop()
            stack.append(made^)
        at = next_at
    if len(stack) != 1:
        raise Error("RuntimeError: " + where + ": a damaged library")
    lib.features = stack.pop()
    if len(lib.features) < 1:
        raise Error("ValueError: " + where + ": the library has no feature")
    if len(lib.features) > SINDY_MOST_FEATURES:
        raise _too_many(where)
    if len(lib.weak) > 0:
        lib.weakened()
    return lib^


def _boxes(mut lib: SindyLibrary, words: List[UInt32], first: Int, where: String) raises:
    """A weak library's boxes, behind its PDELibrary."""
    var many = Int(words[first + 4])
    var axes = Int(words[first + 5])
    if not lib.spatial or len(lib.weak) > 0 or axes != len(lib.grids) + 1 or many < 2:
        raise Error("RuntimeError: " + where + ": a damaged library")
    var numbers = List[Float64](capacity=many + axes)
    for k in range(many + axes):  # admission: the times, then half a box' lengths
        numbers.append(number_at[DType.uint32](words, first + 6 + 2 * k))
    var times = List[Float64](capacity=many)
    times.extend(Span(numbers)[0:many])
    var half = List[Float64](capacity=axes)
    half.extend(Span(numbers)[many : many + axes])
    lib.weak.append(SindyBoxes(Int(words[first]), Int(words[first + 1]), unpack_whole(words, first + 2), times^, half^))


def _listed(mut lib: SindyLibrary, words: List[UInt32], code: Int, first: Int, var inputs: List[Int], where: String) raises -> List[SindyFeature]:
    """The features of one of the first operations."""
    var f = first
    if code == LB_POLYNOMIAL:
        return _polynomial(lib.names, inputs, Int(words[f]), words[f + 1] != 0, words[f + 2] != 0, words[f + 3] != 0, where)
    var made = List[SindyFeature]()
    if code == LB_IDENTITY:
        for k in range(len(inputs)):  # small-loop(the inputs)
            made.append(_raised(lib.names[inputs[k]], inputs[k], 1))
        return made^
    if code == LB_FOURIER:
        for n in range(1, Int(words[f]) + 1):  # small-loop(the frequencies)
            for k in range(len(inputs)):  # small-loop(the inputs)
                if len(made) > SINDY_MOST_FEATURES:
                    raise _too_many(where)
                var inner = "(" + String(n) + " " + lib.names[inputs[k]] + ")"
                if words[f + 1] != 0:
                    made.append(_called("sin" + inner, FA_UNARY + UO_SIN, inputs[k], Float64(n)))
                if words[f + 2] != 0:
                    made.append(_called("cos" + inner, FA_UNARY + UO_COS, inputs[k], Float64(n)))
        return made^
    if words[f] != 0:
        made.append(_one())
    if code == LB_FUNCTIONS:
        var many = Int(words[f + 1])
        var text = f + 2 + many
        for e in range(many):  # small-loop(the functions)
            var name = unpack_text(words, text)
            var which = Int(words[f + 2 + e])
            for k in range(len(inputs)):  # small-loop(the inputs)
                if len(made) > SINDY_MOST_FEATURES:
                    raise _too_many(where)
                if which < FA_UNARY:  # (a whole power)
                    var one = _raised(lib.names[inputs[k]], inputs[k], which)
                    if name.byte_length() > 0:
                        one.name = name + "(" + lib.names[inputs[k]] + ")"
                    made.append(one^)
                else:
                    made.append(_called(name + "(" + lib.names[inputs[k]] + ")", which, inputs[k], 1.0))
        return made^
    # LB_PROGRAM
    var count = Int(words[f + 1])
    var n_ints = Int(words[f + 2])
    var n_floats = Int(words[f + 3])
    var n_params = Int(words[f + 4])
    var n_given = Int(words[f + 5])
    var at = f + 6
    for e in range(count):  # small-loop(the numbers it answers)
        var name = unpack_text(words, at)
        var factors: List[SindyFactor] = [SindyFactor(FA_PROGRAM, 0, 0.0, lib.outputs + e)]
        made.append(SindyFeature(name^, factors^))
    var ints = List[Int64](capacity=n_ints)
    for k in range(n_ints):  # admission: the program's nodes
        ints.append(Int64(unpack_whole(words, at + 2 * k)))
    at += 2 * n_ints
    var floats = List[Float32](capacity=n_floats)
    for k in range(n_floats):  # small-loop(the program's float arguments)
        floats.append(bitcast[DType.float32](words[at + k]))
    at += n_floats
    var params = List[Float32](capacity=n_params)
    for k in range(n_params):  # admission: the program's numbers
        params.append(bitcast[DType.float32](words[at + k]))
    at += n_params
    var given = ProgramLiterals()
    for k in range(n_given):  # small-loop(the numbers float32 rounded)
        given.at.append(Int(words[at + 3 * k]))
        given.value.append(number_at[DType.uint32](words, at + 3 * k + 1))
    var record = UmRecord(ints^, floats^, params^, given^, where + ": library_functions")
    lib.programs.append(SindyProgram(record^, inputs^, lib.outputs, count))
    lib.outputs += count
    return made^


def _spatial(mut lib: SindyLibrary, words: List[UInt32], first: Int, mut stack: List[List[SindyFeature]], where: String) raises:
    """A PDELibrary's features: 1, those of its functions of the state, the state's spatial derivatives, and products of the two."""
    if lib.spatial:
        raise Error("ValueError: " + where + ": a library holds one PDELibrary")
    lib.spatial = True
    var axes = Int(words[first + 4])
    var at = first + 5
    for _ in range(axes):  # small-loop(the axes)
        var count = Int(words[at])
        var line = List[Float64](capacity=count)
        for k in range(count):  # admission: an axis' places
            line.append(number_at[DType.uint32](words, at + 1 + 2 * k))
        lib.grids.append(line^)
        at += 1 + 2 * count
    lib.orders = _multi_indices(axes, Int(words[first])) if axes > 0 else List[List[Int]]()
    var functions = List[SindyFeature]()
    if words[first + 3] != 0:
        if len(stack) < 1:
            raise Error("RuntimeError: " + where + ": a damaged library")
        functions = stack.pop()
    var slopes = List[SindyFeature]()
    for a in range(len(lib.orders)):  # small-loop(the multi-indices)
        var mark = String("_")
        for e in range(axes):  # small-loop(the axes)
            for _ in range(lib.orders[a][e]):  # small-loop(the order)
                mark += String(e + 1)
        for j in range(lib.states):  # small-loop(the state)
            slopes.append(_raised(lib.names[j] + mark, lib.states + lib.controls + a * lib.states + j, 1))
    var made = List[SindyFeature]()
    if words[first + 1] != 0:
        made.append(_one())
    made.extend(functions.copy())
    made.extend(slopes.copy())
    if words[first + 2] != 0:
        if len(made) + len(functions) * len(slopes) > SINDY_MOST_FEATURES:
            raise _too_many(where)
        for a in range(len(functions)):  # driver-loop: over the functions
            if len(functions[a].factors) == 0:
                continue  # (1 times a derivative stands there already)
            for b in range(len(slopes)):  # and over the derivatives
                made.append(times(functions[a], slopes[b]))
    stack.append(made^)


# ---------------------------------------------------------------- the table


struct SindyTable(Movable):
    """A library as a column reads it: the table's words, the programs' plans, and what an evaluation costs."""

    var words: List[UInt64]
    var plans: List[UInt64]
    var features: Int
    var outputs: Int
    var slots: Int      # a program's values and adjoints
    var factors: Int    # the most factors of a feature
    var work: Int       # the operations of one sample

    def __init__(out self, lib: SindyLibrary) raises:
        """Each program is lowered here, once a call."""
        self.features = len(lib.features)
        self.outputs = lib.outputs
        self.slots = 0
        self.factors = 0
        self.work = 0
        self.plans = List[UInt64]()
        self.words = List[UInt64](length=FT_LEN + self.features + 1, fill=UInt64(0))
        var factors = List[UInt64]()
        var count = 0
        for f in range(self.features):  # admission: the features
            self.words[FT_LEN + f] = UInt64(count)
            self.factors = max(self.factors, len(lib.features[f].factors))
            for k in range(len(lib.features[f].factors)):  # small-loop(a feature's factors)
                var one = lib.features[f].factors[k]
                factors.append(UInt64(one.code))
                factors.append(UInt64(one.input))
                if one.code == FA_POWER or one.code == FA_PROGRAM:
                    factors.append(UInt64(one.whole))
                    self.work += 2 + one.whole if one.code == FA_POWER else 2
                else:
                    factors.append(dw(one.number))
                    self.work += 40
                count += 1
        self.words[FT_LEN + self.features] = UInt64(count)
        self.words[FT_FACTOR_AT] = UInt64(len(self.words))
        self.words.extend(factors^)
        var programs = List[UInt64]()
        var chosen = List[UInt64]()
        var program_at = len(self.words)
        for k in range(len(lib.programs)):  # small-loop(the library's programs)
            ref one = lib.programs[k]
            var wide = ProgramLiterals()
            var plan = one.record.lowered(List[Int](), wide)
            var taken = um_plan_header(plan, UH_D)
            if taken != len(one.inputs):
                raise Error("ValueError: mojolearn.sindy.CustomLibrary: the program of library_functions takes " + String(taken)
                            + " numbers, and the library is given " + String(len(one.inputs)) + " inputs")
            if um_plan_header(plan, UH_OUTN) != one.count:
                raise Error("RuntimeError: mojolearn.sindy.CustomLibrary: a damaged library")
            self.slots = max(self.slots, 2 * um_plan_header(plan, UH_SLOTS))
            self.work += 8 * len(plan)
            programs.append(UInt64(len(self.plans)))
            programs.append(UInt64(one.first))
            programs.append(UInt64(one.count))
            programs.append(UInt64(len(one.inputs)))
            programs.append(UInt64(program_at + PR_LEN * len(lib.programs) + len(chosen)))
            for e in range(len(one.inputs)):  # small-loop(its inputs)
                chosen.append(UInt64(one.inputs[e]))
            self.plans.extend(um_widen_plan(plan, wide))
        self.words.extend(programs^)
        self.words.extend(chosen^)
        self.words[FT_FEATURES] = UInt64(self.features)
        self.words[FT_INPUTS] = UInt64(lib.inputs())
        self.words[FT_PROGRAMS] = UInt64(len(lib.programs))
        self.words[FT_OUTPUTS] = UInt64(self.outputs)
        self.words[FT_SLOTS] = UInt64(self.slots)
        self.words[FT_PROGRAM_AT] = UInt64(program_at)
        comptime assert PR_PLAN == 0 and PR_FIRST == 1 and PR_COUNT == 2 and PR_INPUTS == 3 and PR_INPUTS_AT == 4 and FT_FACTOR == 3, "the order written above"


# ---------------------------------------------------------------- the equations as text


def fixed_text(value: Float64, precision: Int) -> String:
    """A number with `precision` decimals, a half away from 0; one too large for that as it is."""
    var size = abs(value)
    var scale = 1.0
    for _ in range(precision):  # small-loop(the decimals)
        scale *= 10.0
    if not (size * scale < 9.0e15):
        return String(value)
    var whole = Int(size * scale + 0.5)
    var unit = Int(scale)
    var text = String(whole // unit)
    if precision > 0:
        var tail = String(whole % unit)
        text += "."
        for _ in range(precision - tail.byte_length()):  # small-loop(the decimals)
            text += "0"
        text += tail
    return ("-" if value < 0.0 and whole > 0 else "") + text


def equation_text(row: List[Float32], lib: SindyLibrary, precision: Int) -> String:
    """The right-hand side of one equation: its terms whose coefficient is not 0."""
    var text = String("")
    for f in range(len(row)):  # small-loop(the features)
        if row[f] != 0.0:
            text += (" + " if text.byte_length() > 0 else "") + fixed_text(Float64(row[f]), precision) + " " + lib.features[f].name
    return text if text.byte_length() > 0 else fixed_text(0.0, precision)
