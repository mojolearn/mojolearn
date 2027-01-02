# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A RULE WRITTEN AS ITS FUNCTION'S OWN FORMULA (lane w1106, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4). A
rule of autograd/function_rule_kit.mojo states the backward by hand. Most functions of samples, matrices and options are a
short composition of steps whose adjoints are known, so here a rule states the FUNCTION, once, as a program of session
operations, elementwise expressions and calls of the library's functions, and `rule_pull` writes the backward: the
vector-Jacobian product of that program, step by step from its answer. No finite difference, no kernel, no second derivative table:

  a session operation        its adjoint, one branch of `_pull_node`
  an expression              autograd/function_rules_expr.mojo's own differentiation (`_formula`)
  a special function         its row of SPECIAL_RULES
  a function of a law        the law's own rule                    } asked through the rule door of the unit that holds
  a function of linalg       its own rule; logm,                   } the function (lane w1110: autograd/rule_door.mojo
                             fractional_matrix_power:              } RULE_OP_INLINE; this module imports no family's
                             `_pull_matrix_function`               } rules)
  a filter, a transform,     their own                             }
  a map of the maps' table
  linalg.solve of two        its adjoint, one more solve with the transpose, written as a step of `_pull_node` (lane w1106d):
  matrices, written by       the one call whose adjoint is made of forms of this module alone, so that a statement with it
  `RuleProgram.call`         can be differentiated twice (the second derivatives of a fit's objective)

HOW A FAMILY USES IT.
    for side in range(2):                       # the backward, then the guard's
        var s = stated_open(call, r, side, outputs, dims)
        var y = <the family's statement>(call, s)   # the answer `call.output` asks for, -1: no rule for these arguments
        if y < 0:
            return False
        stated_close(call, r, s, y)
    return True
`s.arg("x")` is an array argument (its values, an integer array's as floating-point numbers), `s.p` the program the statement
adds its steps to.

THE GUARD is the derivative itself: the same program with an incoming gradient of 1, computed when the node is recorded, and the
backward is refused in words where a gradient, or the answer, is not a finite number (a deviation of 0, a singular matrix,
equal eigenvalues). `s.refuse(flag, words)` adds a condition the numbers do not show (two values tied where the answer jumps).
A RULE A STATEMENT CALLS KEEPS ITS OWN GUARD (audit w1106a): `_pull_call` writes the called rule's condition (a kit rule's guard
program, a quantile's, a special function's line of SPECIAL_GUARDS) into the guard's program over the call's own values, and it
refuses with that rule's words: a singular case whose gradient is a finite wrong number does not pass.

THE SINGULAR POINTS (PyTorch's conventions where it has one; every other is refused in words by the guard):
  abs at 0                       slope 0 (sign(0) is 0)                           torch.abs
  sign, floor, a comparison,     constants: no gradient passes                    torch.sign, torch.floor
  an argmax, the places of a sort
  minimum, maximum of two equal  half to each                                     torch.minimum, torch.maximum
  the greatest of a slice, ties  an equal share to each                           torch.amax
  a ** 0                         slope 0, at a = 0 too                            torch.pow
  a ** b in b at a = 0, b >= 0   slope 0                                          torch.pow
  a ** b in b at a < 0           refused (log(a) is no number)
  log at 0, sqrt at 0, 1 / 0,    refused: the slope is infinite (PyTorch answers inf or NaN; here the caller is told in
  a quotient by 0                words before any gradient is written)
A FORM WITHOUT AN ADJOINT HERE (an operation `_pull_node` has no branch for, a slice with a step, a called function without a
rule in what moves) raises STATED_NO_RULE: the node then has no rule and is refused in words; never 0, never a partial sum.
BROADCASTING. `_meet` sums a gradient over the axes its value was repeated along (`RuleProgram.sum_to`: one session sum over
those axes in ascending order, the session's own fixed fold on every column).

A TIE. The greatest or least of a slice is shared equally by the values equal to it, as metricsfn/rules_stats.mojo's;
minimum and maximum of two equal values give each half, as the session's own operations do.

THE FLOAT64 WIDTH (lane w1463, 2027-01-02). A statement of a FLOAT64 call (`RuleCall.wide`: the frame's programs are the
kit's float64 ones, autograd/function_rule_kit.mojo `RuleBuild`) is the SAME TEXT: every step a family writes through
`s.p` and through this struct is then a step of the wide operation (autograd/wide.mojo) on float64 numbers, a number the
statement or an expression holds is the number itself (`constant`, `full_exact`, `scale_exact`), `hold` is the wide
operation's view, and `rule_pull` carries the gradient back through those steps by `_pull_wide`: the same adjoints, read
by the wide operation's kind. A sine, a cosine and a hyperbolic tangent are the wide operation's own since lane w1478
(autograd/wide_ops.mojo OP_WIDE_MORE_FIRST: the functions a float64 program's evaluator computes), with `_pull_node`'s
adjoints. What float64 has not is refused when the rule is bound, in words: any other session function of one value,
the places of a sort and a read at places (whole-number steps of
float32 tensors), a cumulative sum, and a call of a function of the library on the gradient's way (`_pull_call`: the
called function's rule is written in float32). A float32 statement writes and pulls what it did.

IDENTITY. Session operations and the library's functions in one order, float32 between them: the same bits on every column.
THE COST. The backward computes the function's inner values again from its inputs (a statement is a few operations) and drops
every step no gradient reads (`rule_prune`). An ordinary call, and a node without a gradient, pay nothing: everything here runs
when a rule is bound, once per node, output and set of shapes; the loops are over program nodes, axes and arguments.
State: none. Unsafe memory operations: none."""
from autograd.program import OpsProgram
from autograd.rankn import ShapeN, rn_broadcast
from autograd.function_rules_build import rule_input, rule_output, rule_prune
from autograd.function_rule_kit import (
    RuleBuild, RuleCall, RuleProgram, rule_mark, RULE_EQ, RULE_GE, RULE_LT, RULE_NE,
)
# lane w1463: the float64 width of a statement (the module note THE FLOAT64 WIDTH): the wide operation's words
from autograd.function_rule_kit import RULE_WIDE_NO_FUNCTION
from autograd.rule_op_words import (
    OPS_WIDE, WIDE_WIDEN, WIDE_NARROW, WIDE_CONST, WIDE_BINARY, WIDE_UNARY, WIDE_WHERE, WIDE_ADD, WIDE_SUB, WIDE_MUL,
    WIDE_DIV, WIDE_POW, WIDE_COMPARE, WIDE_EXP, WIDE_LOG, WIDE_SQRT, WIDE_ABS, WIDE_SIGN, WIDE_FLOOR, WIDE_VIEW,
    WIDE_TAKE, WIDE_JOIN, WIDE_SUM, WIDE_MATMUL,
)
from autograd.rule_op_words import WIDE_COS, WIDE_SIN, WIDE_TANH  # lane w1478
from autograd.rule_text import rule_array_names, rule_cut, rule_row, rule_value_text as _value_text
# lane w1110: THE DERIVER IMPORTS NO FAMILY'S RULES. The steps it writes are the kit's (autograd/function_rule_steps.mojo,
# moved out of the maps' module); the rule of a function a statement calls (linear algebra, a filter, a map, a law's
# function, a quantile) is asked through the rule door (`_pull_call`, autograd/rule_door.mojo RULE_OP_INLINE), answered
# by the unit that holds that function. The special functions' two tables are the expression differentiator's own
# vocabulary (autograd/function_rules_expr.mojo imports them for every formula): data, read here as the expressions read it
from autograd.function_rule_steps import _add_at, _counting, _formula, _index, _spread
from autograd.function_rules_special import SPECIAL_RULES, SPECIAL_GUARDS
from autograd.function_node_words import OPS_FUNCTION, FN_KEPT_NUMBER
from autograd.function_rule_parts import STATED_LINEAR
from autograd.rule_door import RuleAsk, RULE_OP_INLINE, rule_door_call
from core.json_schema_value import json_number_value  # `stated_number`
from core.native_json_value import JsonDoc, JSON_NUMBER, json_kind, json_member, json_parse
from core.member_dtypes import MEMBER_F32
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_NUMBERS
from core.verify_c import verify_c_function_find, verify_c_function_signature  # `stated_reads_all`

# the session's operation codes (autograd/ops_api.mojo OPS_*, session_ops_extra.mojo; not imported: ops_api imports the rules)
comptime _MATMUL = 1
comptime _ADD = 2
comptime _SUB = 3
comptime _MUL = 4
comptime _DIV = 5
comptime _TANH = 8
comptime _EXP = 9
comptime _LOG = 10
comptime _SQRT = 11
comptime _SCALE = 12
comptime _FULL = 30
comptime _RESHAPE = 33
comptime _PERMUTE = 34
comptime _SUM = 35
comptime _MAX = 37
comptime _CONCAT = 39
comptime _NARROW = 40
comptime _ABS = 57
comptime _FLOOR = 58
comptime _SIN = 61
comptime _COS = 62
comptime _SIGN = 63
comptime _RECIPROCAL = 64
comptime _POW = 65
comptime _MINIMUM = 66
comptime _MAXIMUM = 67
comptime _WHERE = 68
comptime _COMPARE = 69
comptime _ARGMAX = 72
comptime _PAD = 73
comptime _CUMSUM = 75
comptime _INDEX = 76
comptime _SCATTER_ND = 117
comptime _TOPK = 181
comptime _FLIP = 189

#: how the error of `_pull_call` begins where a function a statement calls has no derivative in what moves: the rule then
#: answers "no rule", and the node is refused in words (autograd/rule_family.mojo)
comptime STATED_NO_RULE = "no derivative rule of "
#: added to the number of an output `stated_open` is asked for: the output holds WHOLE numbers (int32 words: a solver's mask of
#: active bounds, a status), read as their float values (audit w1106a). Below FN_TOKEN_NUMBER, above every output's number
comptime STATED_WHOLE = 536870912


struct StatedCall(Copyable, Movable):
    """One call a statement makes: value `at` is output `output` of function `name` on the values `args`, array argument k
    being `array_keys[k]`, with the named values `keys`; or, `name` empty, the expression `text` over them."""
    var at: Int
    var name: String
    var text: String
    var array_keys: List[String]
    var args: List[Int]
    var keys: List[String]
    var values: List[SchemaValue]
    var output: Int
    #: of a call that is linear in its last array: the arrays its ADJOINT is given before the gradient, where they are not the
    #: call's own (a dense matrix and its transpose are two arrays; lane w1106g). Empty: the call's own
    var turned: List[Int]

    def __init__(out self, at: Int, name: String, text: String, array_keys: List[String], args: List[Int],
                 keys: List[String], values: List[SchemaValue], output: Int):
        self.at = at
        self.name = name.copy()
        self.text = text.copy()
        self.array_keys = array_keys.copy()
        self.args = args.copy()
        self.keys = keys.copy()
        self.values = values.copy()
        self.output = output
        self.turned = List[Int]()


struct RuleStatement(Movable):
    """A function's formula under construction: the program (`p`), the calls it makes, and the node's arguments."""
    var p: RuleProgram
    var calls: List[StatedCall]
    #: by array argument of the node, its value here (an integer array: as floating-point numbers)
    var given: List[Int]
    #: by array argument, the value a gradient is taken in: the input itself (`given` of an integer array differs)
    var array_keys: List[String]
    #: the incoming gradient (in the guard's program: 1 everywhere)
    var g: Int
    #: this is the guard's program (0: the backward's)
    var side: Int
    #: the conditions `refuse` added, each one value that is not 0 where it fails, and their words
    var flags: List[Int]
    var words: String
    #: by array argument, whether a gradient is asked in it
    var needs: List[Bool]
    #: the function's answer, and the other outputs `stated_open` was asked for: numbers no gradient passes
    var answer: Int
    var others: List[Int]
    #: the values `hold` made
    var held: List[Int]
    #: by array argument, the input as the node holds it (lane w1106e: whole numbers as whole numbers, for a call that takes
    #: indices); the frames that do not fill it leave it empty
    var raw: List[Int]
    #: the answer may hold infinities (lane w1106e: a node no path reaches): the guard reads the gradients alone
    var loose: Bool

    def __init__(out self, call: RuleCall, side: Int):
        self.raw = List[Int]()
        self.loose = False
        self.needs = List[Bool]()
        self.answer = -1
        self.others = List[Int]()
        self.held = List[Int]()
        self.p = RuleProgram()
        self.p.door = call.door  # lane w1110 (a frame that swaps in a RuleBuild's program takes that program's)
        self.calls = List[StatedCall]()
        self.given = List[Int]()
        self.array_keys = call.array_keys.copy()
        self.g = -1
        self.side = side
        self.flags = List[Int]()
        self.words = String("")

    # ------------------------------------------------------------ the arguments
    def arg(self, name: String) -> Int:
        """Array argument `name`, -1 when the node gave none."""
        for k in range(len(self.array_keys)):  # small-loop(the node's array arguments)
            if self.array_keys[k] == name:
                return self.given[k]
        return -1

    def wants(self, name: String) -> Bool:
        """A gradient is asked in array argument `name` (in one of them, for a list)."""
        for k in range(len(self.array_keys)):  # small-loop(the node's array arguments)
            if self.array_keys[k] == name and self.needs[k]:
                return True
        return False

    def hold(mut self, a: Int) -> Int:
        """a as a number no gradient passes."""
        var shape = self.p.shapes[a]
        if self.p.is_wide(a):
            # lane w1463 (THE FLOAT64 WIDTH, the module note): the same float64 numbers as a value of its own, the wide
            # operation's view (no launch, no rounding: a float32 scale by 1 would read the halves)
            var to: List[Int] = [WIDE_VIEW]
            for k in range(shape.ndim):  # small-loop(the tensor's axes: at most 8)
                to.append(shape.d[k])
            var viewed = self.p._wide([a], to, shape)
            self.held.append(viewed)
            return viewed
        var made = self.p.node(_SCALE, [a], List[Int](), [Float32(1)], shape)
        self.held.append(made)
        return made

    def along(mut self, y: Int, a: Int, slope: Int) raises -> Int:
        """y, whose derivative in a is `slope`, element by element, beside what y itself moves with: y + (a - a) slope, the
        derivative of an answer that has no formula here but whose derivative has one."""
        var still = self.hold(a)
        var step = self.p.sub(a, still)
        var weight = self.hold(slope)
        var part = self.p.mul(step, weight)
        return self.p.add(y, part)

    def items(self, name: String) -> List[Int]:
        """Every array of the list argument `name`, in order."""
        var found = List[Int]()
        for k in range(len(self.array_keys)):  # small-loop(the node's array arguments)
            if self.array_keys[k] == name:
                found.append(self.given[k])
        return found^

    def number_or(mut self, call: RuleCall, name: String, default: Float64) raises -> Int:
        """Argument `name`: its array, or the number it was given as (`default` where it was not) as an array of one."""
        var v = self.arg(name)
        if v >= 0:
            return v
        return self.constant(call.real(name, default))

    def constant(mut self, value: Float64) raises -> Int:
        """One number, an array of extent 1. (In a float64 program: the number itself, lane w1463.)"""
        return self.p.full_exact([1], Float32(value), value)

    # ------------------------------------------------------------ steps the kit's program has no method for
    def exp(mut self, a: Int) -> Int:
        return self.p._unary(_EXP, a)

    def log(mut self, a: Int) -> Int:
        return self.p._unary(_LOG, a)

    def sin(mut self, a: Int) -> Int:
        return self.p._unary(_SIN, a)

    def cos(mut self, a: Int) -> Int:
        return self.p._unary(_COS, a)

    def least_of(mut self, a: Int, b: Int) raises -> Int:
        return self.p._binary(_MINIMUM, a, b)

    def most_of(mut self, a: Int, b: Int) raises -> Int:
        return self.p._binary(_MAXIMUM, a, b)

    def mean(mut self, a: Int, axes: List[Int]) raises -> Int:
        """The mean over `axes`, each kept with length 1."""
        var n = 1
        for k in range(len(axes)):  # small-loop(the reduced axes: at most 8)
            n *= self.p.dim(a, axes[k])
        var total = self.p.sum(a, axes)
        return self.p.scale_exact(total, Float32(1.0 / Float64(n)), 1.0 / Float64(n))

    def total(mut self, a: Int) raises -> Int:
        """The sum of every element, an array of extent 1."""
        var flat = self.p.line(a)
        return self.p.sum(flat, [0])

    def greatest(mut self, a: Int) raises -> Int:
        """The greatest of every element of a, an array of extent 1, as a number of the formula (a step's length by the
        greatest speed): the values equal to it share its gradient equally (the module note A TIE). A float32 value:
        the kit's `worst`, the session's own reduction, the one statement every caller wrote. A FLOAT64 value (lane
        w1478; THE FLOAT64 WIDTH): `worst` would round it to float32 first (it is a guard's reduction, of flags), so the
        greatest is found in float64 by halving: the two halves compared and the greater taken, some log2(n) steps of
        three operations, on numbers no gradient passes; then, with `at` 1 where a value is the greatest,
        greatest + sum((a - hold(a)) at) / sum(at): the number itself (the second term is 0) and `_pull_node`'s shares."""
        if not self.p.is_wide(a):
            return self.p.worst(a)
        var line = self.p.line(a)
        var held = self.hold(line)
        var count = self.p.dim(held, 0)
        var best = held
        while count > 1:  # small-loop(the halvings: log2 of the elements, when a rule is bound)
            var half = count // 2
            var first = self.p.narrow(best, 0, 0, half)
            var second = self.p.narrow(best, 0, half, half)
            var wins = self.p.compare(RULE_GE, first, second)
            var taken = self.p.pick(wins, first, second)
            if count % 2 == 1:
                var last = self.p.narrow(best, 0, 2 * half, 1)
                var parts: List[Int] = [taken, last]
                taken = self.p.join(parts, 0)
            best = taken
            count = half + count % 2
        var at = self.p.compare(RULE_EQ, held, best)
        var ties = self.p.sum(at, [0])
        var moved = self.p.sub(line, held)
        var weighed = self.p.mul(moved, at)
        var shared = self.p.sum(weighed, [0])
        var part = self.p.div(shared, ties)
        return self.p.add(best, part)

    def shaped(mut self, a: Int, shape: ShapeN) raises -> Int:
        """a, whose elements are the answer's in order, in the answer's shape."""
        return self.p.reshape(a, shape.dims())

    def places(mut self, a: Int, largest: Bool) raises -> Int:
        """By row of a (rows, n): the places of its values in ascending order (`largest`: descending), as float values that no
        gradient passes: which value is where is constant between ties."""
        var n = self.p.dim(a, 1)
        var shape = self.p.shapes[a]
        var ids = self.p.node(_TOPK, [a], [n, 1, 1 if largest else 0], List[Float32](), shape)
        return self.p.values(ids, True)

    def picked(mut self, a: Int, places: Int) raises -> Int:
        """Row by row, the values of a (rows, n) at `places` (rows, m)."""
        var rows = self.p.dim(a, 0)
        var m = self.p.dim(places, 1)
        var lines = _counting(self.p, rows)
        var column = self.p.reshape(lines, [rows, 1])
        var wide = _spread(self.p, column, [rows, m])
        return _index(self.p, a, [wide, places], [rows, m])

    def sorted(mut self, a: Int) raises -> Int:
        """The rows of a (rows, n), each ascending."""
        var at = self.places(a, False)
        return self.picked(a, at)

    # ------------------------------------------------------------ expressions and calls
    def formula(mut self, text: String, names: List[String], args: List[Int]) raises -> Int:
        """The elementwise expression `text` (autograd/function_rules_expr.mojo THE EXPRESSIONS) over the values `args`."""
        var none = List[String]()
        var before = len(self.p.shapes)
        var made = _formula(self.p, text, names, args, none)[0]
        if made < before:
            # the expression is one of its own operands (a bare name): that value itself, which `rule_pull` carries on as it
            # is. Listed as a call it would be its own operand, and its gradient would be counted twice (audit w1106a)
            return made
        self.calls.append(StatedCall(made, String(""), text, names, args, List[String](), List[SchemaValue](), 0))
        return made

    def special(mut self, name: String, args: List[Int]) raises -> Int:
        """Elementwise function special.`name` of the values `args`, its arrays in the order of its row."""
        var row = String("")
        if rule_row(SPECIAL_RULES, name, row) < 0:
            raise Error("RuntimeError: mojolearn: internal error in a derivative rule: no function '" + name + "'")
        var names = rule_array_names(rule_cut(row, ord("|"))[1])
        var keys = List[String]()
        var shape = self.p.shapes[args[0]]
        for k in range(len(args)):  # small-loop(the function's arrays: at most five)
            keys.append(names[k].copy())
            shape = rn_broadcast(shape, self.p.shapes[args[k]])
        return self.call(String("special.") + name, keys, args, shape.dims())

    def call(mut self, name: String, keys: List[String], args: List[Int], dims: List[Int]) raises -> Int:
        """Function `name` of the library, array argument keys[k] being value args[k]; `dims`: its first output's extents."""
        var none = List[String]()
        var nothing = List[SchemaValue]()
        return self.call_with(name, keys, args, none, nothing, dims)

    def call_with(mut self, name: String, keys: List[String], args: List[Int], named: List[String],
                  values: List[SchemaValue], dims: List[Int]) raises -> Int:
        """`call` with the named values `named`."""
        var members = String("")
        for k in range(len(keys)):  # small-loop(the function's arrays)
            if k > 0:
                members += ", "
            members += rule_mark(keys[k], k)
        for k in range(len(named)):  # small-loop(the function's named values)
            var fine = True
            members += String(", \"") + named[k] + "\": " + _value_text(values[k], fine)
        var made = self.p.call(name, args, members, dims)
        self.calls.append(StatedCall(made, name, String(""), keys, args, named, values, 0))
        return made

    def linear(mut self, name: String, args: List[Int], members: String, adjoint: String, dims: List[Int]) raises -> Int:
        """Function `name` on the values `args` (`members`: its JSON members), LINEAR in the last of them and constant in the
        others, which no gradient passes. Its adjoint is the same function on the same values with the gradient in the last
        one's place, by the members `adjoint`: a solve with a matrix and the solve with its transpose (lane w1106e)."""
        var made = self.p.call(name, args, members, dims)
        self.calls.append(StatedCall(made, name, adjoint, List[String](), args, List[String](), List[SchemaValue](),
                                     STATED_LINEAR))
        return made

    def linear_by(mut self, name: String, args: List[Int], members: String, turned: List[Int], adjoint: String,
                  dims: List[Int]) raises -> Int:
        """`linear` whose adjoint is given the constant arrays `turned` before the gradient, not the call's own (lane w1106g)."""
        var made = self.linear(name, args, members, adjoint, dims)
        self.calls[len(self.calls) - 1].turned = turned.copy()
        return made

    def part(mut self, called: Int, k: Int, dims: List[Int]) raises -> Int:
        """Output `k` of the call that made value `called`."""
        var made = self.p.output(called, k, dims)
        for j in range(len(self.calls)):  # small-loop(the statement's calls)
            if self.calls[j].at == called:
                var again = self.calls[j].copy()
                again.at = made
                again.output = k
                self.calls.append(again^)
                break
        return made

    # ------------------------------------------------------------ conditions
    def refuse(mut self, flag: Int, words: String) raises:
        """No derivative where an element of `flag` is not 0; read in the guard's program alone."""
        if self.side == 0:
            return
        var one = self.p.worst(flag)
        self.flags.append(one)
        if self.words.byte_length() > 0:
            self.words += ", or "
        self.words += words


# ================================================================================================ the frame of a rule
def stated_open(call: RuleCall, mut r: RuleBuild, side: Int, outputs: List[Int], dims: List[List[Int]]) raises -> RuleStatement:
    """The statement of the backward (`side` 0: what it reads is saved, the incoming gradient follows) or of the guard (1),
    whose program it takes from `r` until `stated_close`. `outputs`: the function's other outputs the statement reads
    (`others`), of the extents `dims` (none: a number, a tensor of rank 0); a number plus STATED_WHOLE: an output of whole
    numbers, read as their float values; FN_KEPT_NUMBER: the function's kept output (lane w1310: dmd.cdmd_fit's matrix)."""
    var s = RuleStatement(call, side)
    for k in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        s.needs.append(r.wants(call.array_inputs[k]))
    if side == 0:
        for k in range(len(call.array_keys)):  # small-loop(the node's array arguments)
            s.given.append(r.keep_input(call.array_inputs[k]))
        s.answer = r.keep_answer()
        for k in range(len(outputs)):  # small-loop(the function's other outputs)
            if outputs[k] >= STATED_WHOLE and outputs[k] != FN_KEPT_NUMBER:
                s.others.append(r.keep_whole_output(outputs[k] - STATED_WHOLE, dims[k]))
            else:
                s.others.append(r.keep_output(outputs[k], dims[k]))
        s.g = r.gradient()
        swap(s.p, r.backward)
    else:
        for k in range(len(call.array_keys)):  # small-loop(the node's array arguments)
            s.given.append(call.array_inputs[k])
        s.answer = r.n
        for k in range(len(outputs)):  # small-loop(the function's other outputs)
            if outputs[k] >= STATED_WHOLE and outputs[k] != FN_KEPT_NUMBER:
                var words = r.guard.output(r.n, outputs[k] - STATED_WHOLE, dims[k])
                s.others.append(r.guard.values(words, True))
            else:
                s.others.append(r.guard.output(r.n, outputs[k], dims[k]))
        swap(s.p, r.guard)
        s.g = s.p.full(call.out_shape.dims(), Float32(1))
    s.raw = s.given.copy()
    for k in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        if call.in_ids[call.array_inputs[k]]:
            s.given[k] = s.p.values(s.given[k], True)
    return s^


def _takes_array(signature: String, name: String) raises -> Bool:
    """Argument `name` is an array of the function whose signature this is (autograd/function_bind.mojo THE SIGNATURE: "@"
    before its name, with "+", "|", "*" or "&" between them)."""
    var entries = rule_cut(rule_cut(signature, ord(";"))[0], ord(","))
    for k in range(len(entries)):  # small-loop(the function's arguments)
        var words = rule_cut(entries[k], ord(":"))
        for j in range(len(words)):  # small-loop(one argument's C names)
            var at = words[j].rfind("@")
            if at < 0:
                continue
            var said = String(words[j][byte=at + 1:])
            while said.startswith("+") or said.startswith("|") or said.startswith("*") or said.startswith("&"):  # small-loop(marks)
                var less = String(said[byte=1:])
                said = less^
            if said == name:
                return True
    return False


def stated_reads_all(call: RuleCall, settled: Bool) raises -> Bool:
    """Every argument stands where a statement reads it. Two do not: an ARRAY the call wrote as a plain JSON list (a named value:
    `RuleStatement.arg` answers -1 for it, as for one that was not given, and the formula would take the default in its place), and
    a tensor given for a SETTING ({"@value": i}: its number is this call's alone, and the rule is bound once for a set of shapes).
    `settled`: the family reads no setting that is a tensor. Once per binding; the signature is asked only where a value is a
    list. (Lane w1110: the frame's own check, which every family's rows make.)"""
    if settled:
        for i in range(len(call.in_shapes)):  # small-loop(the node's inputs)
            if i not in call.array_inputs:
                return False
    var signature = String("")
    for k in range(len(call.values)):  # small-loop(the node's named values)
        if call.values[k].kind != SCHEMA_VALUE_NUMBERS and call.values[k].kind != SCHEMA_VALUE_ARRAY:
            continue
        if signature.byte_length() == 0:
            signature = verify_c_function_signature(verify_c_function_find(call.name))
        if _takes_array(signature, call.keys[k]):
            return False
    return True


def stated_number(call: RuleCall, name: String, mut value: Float64) raises -> Bool:
    """Argument `name` where the call gives it as one number, a named value or {"@array": number} (a number of an array argument
    reaches a rule as a tensor, whose value it cannot read). (Moved here unchanged from the likelihoods' module, lane w1110b:
    five families read a number so.)"""
    if call.at(name) >= 0:
        value = call.real(name, 0.0)
        return not call.is_text(name)
    if call.arguments.byte_length() == 0:
        return False
    var doc = JsonDoc()
    var raw = List[UInt8](capacity=call.arguments.byte_length())
    raw.extend(call.arguments.as_bytes())
    var root = json_parse(doc, raw)
    var at = json_member(doc, root, name)
    if at < 0:
        return False
    if json_kind(doc, at) != JSON_NUMBER:
        at = json_member(doc, at, String("@array"))
        if at < 0 or json_kind(doc, at) != JSON_NUMBER:
            return False
    value = json_number_value(doc.text[at].copy())
    return True


def stated_beside(mut s: RuleStatement, y: Int) raises -> Int:
    """y, and 0 times every argument: one the answer does not move with has the gradient 0, and it is said to be. (Moved here
    unchanged from the laws of vectors and matrices' module, lane w1110b: four families' statements write it.)"""
    var made = y
    for k in range(len(s.given)):  # small-loop(the node's array arguments)
        var none = s.total(s.p.scale(s.given[k], Float32(0)))
        made = s.p.add(made, s.p.reshape(none, List[Int](length=s.p.rank(made), fill=1)))
    return made


def stated_checked(mut s: RuleStatement, made: Int, known: Int, floor: StaticString = "0.00001") raises:
    """Refuses where `made`, the function written again, is not its own answer `known` to 0.002 of each value and `floor`. (One
    body since lane w1110b, for the simulations, the summaries, the fits and the embeddings, which held one each.) It asks
    whether the two are near and not whether they are apart: a NaN the formula makes where the function skipped one is neither
    (audit w1106k: it passed, with the gradient of the wrong count)."""
    var a = s.hold(s.p.line(made))
    var b = s.p.line(known)
    var off = s.formula(String("1-le(abs(a-b),0.002*abs(b)+") + String(floor) + ")", [String("a"), String("b")], [a, b])
    s.refuse(off, String("the formula does not give the function's answer in float32"))


def stated_checked_by_size(mut s: RuleStatement, made: Int, known: Int) raises:
    """`stated_checked` by the size of the greatest value, for a field whose smallest values are what the greatest leave."""
    var a = s.hold(s.p.line(made))
    var b = s.p.line(known)
    var most = s.p.worst(s.p.abs(b))
    var off = s.formula(String("1-le(abs(a-b),0.002*m+0.00001)"), [String("a"), String("b"), String("m")], [a, b, most])
    s.refuse(off, String("the steps written again do not give the function's answer in float32"))


def stated_close(call: RuleCall, mut r: RuleBuild, mut s: RuleStatement, y: Int) raises:
    """The gradient of every argument that needs one, by `rule_pull` of the statement's answer `y`; an argument the answer does
    not move with is left out, and refused by its name (autograd/function_rules.mojo `_built`)."""
    var by = List[Int]()
    var to = List[Int]()
    for k in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        if r.wants(call.array_inputs[k]):
            by.append(s.given[k])
            to.append(call.array_inputs[k])
    var answer = s.p.reshape(y, call.out_shape.dims())
    var grads = rule_pull(s, answer, s.g, by)
    if s.side == 0:
        swap(s.p, r.backward)
        for k in range(len(by)):  # small-loop(the arguments that need a gradient)
            if grads[k] >= 0:
                r.give(to[k], grads[k])
        r.pruned = True
        return
    var flags = List[Int]()
    for k in range(len(by)):  # small-loop(as above)
        if grads[k] >= 0:
            var line = s.p.line(grads[k])
            var itself = s.p.sub(line, line)  # 0, and not a number for an infinity or a NaN
            var none = s.p.number(itself, Float32(0))
            var bad = s.p.compare(RULE_NE, itself, none)
            flags.append(s.p.worst(bad))
    for k in range(len(s.flags)):  # small-loop(the statement's own conditions)
        flags.append(s.flags[k])
    swap(s.p, r.guard)
    if not s.loose:
        var bad_answers = r.bad_answer(False)
        flags.append(r.guard.worst(bad_answers))
    if len(flags) == 0:
        return  # (no argument moves and nothing is asked: every one that needs a gradient is refused by its name)
    var all = r.guard.join(flags, 0)
    var words = String("the answer or its derivative is not a finite number there")
    if s.words.byte_length() > 0:
        words += String(", or ") + s.words
    r.refuse_if(all, words)
    rule_prune(r.guard.p)


# ================================================================================================ the pull
def rule_pull(mut s: RuleStatement, y: Int, g: Int, by: List[Int]) raises -> List[Int]:
    """The gradient of each value of `by`, -1 where `y` does not move with it: `g`, the gradient of y, carried back through
    every node between them. A value's terms are added from the last node that reads it to the first: one order on every
    column."""
    var first = s.p.p.n_in
    var moves = List[Bool](length=y + 1, fill=False)
    var is_by = List[Bool](length=y + 1, fill=False)
    for k in range(len(by)):  # small-loop(the arguments that need a gradient)
        if by[k] <= y:
            moves[by[k]] = True
            is_by[by[k]] = True
    # which call made a value, -1 for a session operation; the nodes an expression wrote before its answer are passed over:
    # they stand on the expression's operands, and no gradient reaches them
    var made_by = List[Int](length=y + 1, fill=-1)
    for k in range(len(s.calls)):  # small-loop(the statement's calls)
        if s.calls[k].at <= y:
            made_by[s.calls[k].at] = k
    var still = List[Bool](length=y + 1, fill=False)
    for k in range(len(s.held)):  # small-loop(the values `hold` made)
        if s.held[k] <= y:
            still[s.held[k]] = True
    for v in range(first, y + 1):  # small-loop(the program's nodes)
        if is_by[v] or still[v]:
            continue
        if made_by[v] >= 0:
            ref c = s.calls[made_by[v]]
            for j in range(len(c.args)):  # small-loop(one call's arrays)
                moves[v] = moves[v] or moves[c.args[j]]
            continue
        var node = v - first
        var code = s.p.p.code[node]
        if code == _SIGN or code == _COMPARE or code == _FLOOR or code == _ARGMAX or code == _TOPK:
            continue  # (constant between its steps)
        if code == OPS_WIDE and _wide_still(s.p, node):  # lane w1463: the same steps of a float64 program
            continue
        for j in range(s.p.p.a_at[node], s.p.p.a_at[node + 1]):  # small-loop(one node's operands)
            moves[v] = moves[v] or moves[s.p.p.args[j]]
    var grads = List[Int](length=y + 1, fill=-1)
    if moves[y]:
        grads[y] = g
    # THE GUARDS OF THE RULES A STATEMENT CALLS (audit w1106a): in the guard's program each called rule's own condition is
    # written beside its adjoint, over the same values, and joins the statement's conditions with its words
    var flags = List[Int]()
    var words = String("")
    var guarded = s.side == 1
    for back in range(y + 1 - first):  # small-loop(the program's nodes, the last first)
        var v = y - back
        if grads[v] < 0 or not moves[v] or is_by[v]:
            continue
        var here = grads[v]
        if made_by[v] >= 0:
            var c = s.calls[made_by[v]].copy()
            _pull_call(s.p, c, v, here, moves, grads, guarded, flags, words)
        else:
            _pull_node(s.p, v, here, moves, grads)
    for k in range(len(flags)):  # small-loop(the called rules' conditions)
        s.flags.append(flags[k])
    if words.byte_length() > 0:
        if s.words.byte_length() > 0:
            s.words += ", or "
        s.words += words
    var answers = List[Int]()
    for k in range(len(by)):  # small-loop(as above)
        answers.append(grads[by[k]] if by[k] <= y else -1)
    return answers^


def _meet(mut p: RuleProgram, moves: List[Bool], mut grads: List[Int], a: Int, d: Int) raises:
    """`d` added to the gradient of value a, summed over the axes a was repeated along."""
    if not moves[a]:
        return
    var target = p.shapes[a]
    var part = p.sum_to(d, target)
    grads[a] = part if grads[a] < 0 else p.add(grads[a], part)


def _pull_node(mut p: RuleProgram, v: Int, g: Int, moves: List[Bool], mut grads: List[Int]) raises:
    """The adjoint of one session operation: value v's gradient g to its operands."""
    var node = v - p.p.n_in
    var code = p.p.code[node]
    var args = List[Int]()
    for j in range(p.p.a_at[node], p.p.a_at[node + 1]):  # small-loop(one node's operands)
        args.append(p.p.args[j])
    var ints = List[Int]()
    for j in range(p.p.i_at[node], p.p.i_at[node + 1]):  # small-loop(one node's words)
        ints.append(p.p.ints[j])
    var number = Float32(0)
    var numbers = p.p.f_at[node + 1] - p.p.f_at[node]
    if numbers > 0:
        number = p.p.fs[p.p.f_at[node]]
    if code == _FULL:
        return
    if code == OPS_WIDE:
        # lane w1463: a step of a float64 program (THE FLOAT64 WIDTH, the module note)
        _pull_wide(p, v, g, args, ints, moves, grads)
        return
    if p.wide and (code == _CUMSUM or code == _INDEX or code == _SCATTER_ND or (code == _PERMUTE and ints[0] == 1)):
        # lane w1463: a float32 step of a float64 program (on a float32 value) whose adjoint below is written as a float32
        # step of the gradient itself, which holds float64 numbers there: refused in words, as every step float64 has not
        raise Error(STATED_NO_RULE + "the session's operation " + String(code) + " inside a formula of a float64 call")
    var a = args[0]
    if code == _ADD or code == _SUB:
        _meet(p, moves, grads, a, g)
        if moves[args[1]]:
            var other = g if code == _ADD else p.scale(g, Float32(-1))
            _meet(p, moves, grads, args[1], other)
    elif code == _MUL:
        if moves[a]:
            var first = p.mul(g, args[1])
            _meet(p, moves, grads, a, first)
        if moves[args[1]]:
            var second = p.mul(g, a)
            _meet(p, moves, grads, args[1], second)
    elif code == _DIV:
        var over = p.div(g, args[1])
        _meet(p, moves, grads, a, over)
        if moves[args[1]]:
            var turned = p.mul(over, v)
            var less = p.scale(turned, Float32(-1))
            _meet(p, moves, grads, args[1], less)
    elif code == _MATMUL:
        if moves[a]:
            var right = p.transpose(args[1])
            var first = p.matmul(g, right)
            _meet(p, moves, grads, a, first)
        if moves[args[1]]:
            var left = p.transpose(a)
            var second = p.matmul(left, g)
            _meet(p, moves, grads, args[1], second)
    elif code == _SCALE:
        var d = p.scale(g, number)
        _meet(p, moves, grads, a, d)
    elif code == _SQRT:
        var half = p.scale(g, Float32(0.5))
        var d = p.div(half, v)
        _meet(p, moves, grads, a, d)
    elif code == _EXP:
        var d = p.mul(g, v)
        _meet(p, moves, grads, a, d)
    elif code == _LOG:
        var d = p.div(g, a)
        _meet(p, moves, grads, a, d)
    elif code == _TANH:
        var square = p.mul(v, v)
        var lost = p.mul(g, square)
        var d = p.sub(g, lost)
        _meet(p, moves, grads, a, d)
    elif code == _SIN:
        var slope = p._unary(_COS, a)
        var d = p.mul(g, slope)
        _meet(p, moves, grads, a, d)
    elif code == _COS:
        var slope = p._unary(_SIN, a)
        var pulled = p.mul(g, slope)
        var d = p.scale(pulled, Float32(-1))
        _meet(p, moves, grads, a, d)
    elif code == _ABS:
        var side = p.sign(a)
        var d = p.mul(g, side)
        _meet(p, moves, grads, a, d)
    elif code == _RECIPROCAL:
        var square = p.mul(v, v)
        var pulled = p.mul(g, square)
        var d = p.scale(pulled, Float32(-1))
        _meet(p, moves, grads, a, d)
    elif code == _POW and len(args) == 1 and numbers == 1:
        if number == Float32(0):
            # a ** 0 is 1 at every a, 0 included: the slope is 0 (PyTorch's pow answers 0 there, where 0 * a ** -1 is no number)
            var d = p.full(p.dims(v), Float32(0))
            _meet(p, moves, grads, a, d)
        else:
            var under = p.power(a, number - Float32(1))
            var slope = p.scale(under, number)
            var d = p.mul(g, slope)
            _meet(p, moves, grads, a, d)
    elif code == _POW and len(args) == 2:
        # a ** b with an exponent that is a value (audit w1106a). PyTorch's convention at the edges: in a the slope
        # b a ** (b - 1) is 0 where b is 0; in b the slope a ** b log(a) is 0 where a is 0 and b is not below 0. A base
        # below 0 has no derivative in b (log(a) is no number), and the guard refuses it in words
        var b = args[1]
        if moves[a]:
            var one = p.number(b, Float32(1))
            var lower = p.sub(b, one)
            var under = p._binary(_POW, a, lower)
            var slope = p.mul(b, under)
            var none = p.number(slope, Float32(0))
            var flat = p.compare(RULE_EQ, b, none)
            var held = p.pick(flat, none, slope)
            var d = p.mul(g, held)
            _meet(p, moves, grads, a, d)
        if moves[b]:
            var ln = p._unary(_LOG, a)
            var slope = p.mul(v, ln)
            var none = p.number(slope, Float32(0))
            var empty = p.compare(RULE_EQ, a, none)
            var up = p.compare(RULE_GE, b, none)
            var both = p.mul(empty, up)
            var held = p.pick(both, none, slope)
            var d = p.mul(g, held)
            _meet(p, moves, grads, b, d)
    elif code == _WHERE:
        var none = p.number(g, Float32(0))
        if moves[args[1]]:
            var taken = p.pick(a, g, none)
            _meet(p, moves, grads, args[1], taken)
        if moves[args[2]]:
            var taken = p.pick(a, none, g)
            _meet(p, moves, grads, args[2], taken)
    elif code == _MINIMUM or code == _MAXIMUM:
        # the operand that is taken; two equal ones half each
        var wins = p.compare(RULE_LT, a, args[1]) if code == _MINIMUM else p.compare(RULE_LT, args[1], a)
        var ties = p.compare(RULE_EQ, a, args[1])
        var half = p.scale(ties, Float32(0.5))
        var share = p.add(wins, half)
        var first = p.mul(g, share)
        _meet(p, moves, grads, a, first)
        if moves[args[1]]:
            var rest = p.sub(g, first)
            _meet(p, moves, grads, args[1], rest)
    elif code == _SUM:
        # (g with the reduced axes kept at length 1, whatever the node's keepdims word says, then repeated along them)
        var axes = _reduced_axes(p, a, ints)
        var back = p.reshape(g, _kept_dims(p, a, axes))
        var d = _spread(p, back, p.dims(a))
        _meet(p, moves, grads, a, d)
    elif code == _MAX:
        # the values equal to the greatest share its gradient equally (PyTorch's amax; module note A TIE)
        var axes = _reduced_axes(p, a, ints)
        var kept = _kept_dims(p, a, axes)
        var top = p.reshape(v, kept)
        var back = p.reshape(g, kept)
        var at = p.compare(RULE_EQ, a, top)
        var ties = p.sum(at, axes)
        var share = p.div(back, ties)
        var d = p.mul(at, share)
        _meet(p, moves, grads, a, d)
    elif code == _RESHAPE:
        var d = p.reshape(g, p.dims(a))
        _meet(p, moves, grads, a, d)
    elif code == _PERMUTE:
        if ints[0] == 1:
            # (two axes exchanged: the same exchange again)
            var shape = p.shapes[a]
            var d = p.node(_PERMUTE, [g], ints, List[Float32](), shape)
            _meet(p, moves, grads, a, d)
        else:
            var home = List[Int](length=len(ints) - 1, fill=0)
            for k in range(1, len(ints)):  # small-loop(the tensor's axes: at most 8)
                home[ints[k]] = k - 1
            var d = p.permute(g, home)
            _meet(p, moves, grads, a, d)
    elif code == _CONCAT:
        var start = 0
        for j in range(len(args)):  # small-loop(the joined parts)
            var length = p.dim(args[j], ints[0])
            if moves[args[j]]:
                var piece = p.narrow(g, ints[0], start, length)
                _meet(p, moves, grads, args[j], piece)
            start += length
    elif code == _NARROW:
        # (the words of OPS_NARROW, mode 0, as RuleProgram.narrow writes them: the axis, which piece, the mode, then the
        # pieces' lengths; a piece of sections or of a step is no step of a statement, and is refused)
        if ints[2] != 0:
            raise Error(STATED_NO_RULE + "a slice by sections or with a step inside a formula")
        var before = 0
        for k in range(ints[1]):  # small-loop(the pieces before this one)
            before += ints[3 + k]
        var d = p.pad(g, ints[0], before, p.dim(a, ints[0]) - before - p.dim(v, ints[0]))
        _meet(p, moves, grads, a, d)
    elif code == _PAD:
        var axes = p.rank(a)
        var d = g
        for k in range(axes):  # small-loop(the tensor's axes: at most 8)
            d = p.pad(d, k, -ints[k], -ints[axes + k])
        _meet(p, moves, grads, a, d)
    elif code == _CUMSUM:
        var shape = p.shapes[g]
        var d = p.node(_CUMSUM, [g], [ints[0], ints[1], 1 - ints[2]], List[Float32](), shape)
        _meet(p, moves, grads, a, d)
    elif code == _FLIP:
        var d = p.flip(g, ints)
        _meet(p, moves, grads, a, d)
    elif code == _INDEX:
        # (the first axes are indexed, in their order: autograd/function_rule_steps.mojo `_index`)
        var places = List[Int]()
        var shape = p.shapes[args[1]]
        for j in range(1, len(args)):  # small-loop(the indexed axes)
            if ints[j - 1] != j - 1:
                raise Error(STATED_NO_RULE + "a read at places of other than the first axes inside a formula")
            places.append(args[j])
            shape = rn_broadcast(shape, p.shapes[args[j]])
        var d = _add_at(p, p.dims(a), places, shape.dims(), g)
        _meet(p, moves, grads, a, d)
    elif code == OPS_FUNCTION and _plain_solve(p, ints, args):
        # THE LIBRARY'S SOLVE AS A STEP (lane w1106d): X = solve(A, B) of two matrices, written by `RuleProgram.call`
        # itself (a call a statement lists is `_pull_call`'s, as before). dX = A^-1 dB - A^-1 dA X, so the gradient of B
        # is A^-T g, one more solve with the transpose, and the gradient of A is minus that times X'. Every step written
        # here is a form of this function, so a statement with a solve can be differentiated twice (the second
        # derivatives of an objective: tsa/rules_series.mojo, kernel_methods/rules_process.mojo)
        var turned = p.transpose(a)
        var members = rule_mark(String("a"), 0) + ", " + rule_mark(String("b"), 1)
        var right = p.call(String("linalg.solve"), [turned, g], members, p.dims(args[1]))
        _meet(p, moves, grads, args[1], right)
        if moves[a]:
            var across = p.transpose(v)
            var product = p.matmul(right, across)
            var less = p.scale(product, Float32(-1))
            _meet(p, moves, grads, a, less)
    elif code == _SCATTER_ND and ints[0] == 1:
        # (rows added at places, autograd/function_rule_steps.mojo `_add_at`: what is added to moves as it is, and each row
        # reads the gradient of its place; lane w1106e)
        _meet(p, moves, grads, a, g)
        if moves[args[2]]:
            var place = p.lead(args[1], 1)
            var places = List[Int]()
            for j in range(p.dim(args[1], -1)):  # small-loop(the indexed axes)
                var column = p.narrow(args[1], -1, j, 1)
                places.append(p.reshape(column, place))
            var d = p.reshape(_index(p, g, places, place), p.dims(args[2]))
            _meet(p, moves, grads, args[2], d)
    else:
        # a step this module has no adjoint of: the node has NO RULE (it is refused in words when a backward needs it),
        # never a gradient of 0 and never an error of the call that records it (audit w1106a)
        raise Error(STATED_NO_RULE + "the session's operation " + String(code) + " inside a formula")


def _wide_still(p: RuleProgram, node: Int) raises -> Bool:
    """Lane w1463: whether node `node` of a float64 program, a step of the wide operation, is constant between its
    steps (a comparison, a sign, a floor, a number: no gradient passes), as `rule_pull` asks of the float32 codes.
    Raises STATED_NO_RULE for a function of one value the wide operation has not (`RuleProgram._unary` wrote
    RULE_WIDE_NO_FUNCTION + its code; not a sine, a cosine or a hyperbolic tangent, which it has since lane w1478): the node then has no rule in float64 and
    is refused in words, whether or not a gradient passes the step."""
    var first = p.p.i_at[node]
    if p.p.i_at[node + 1] == first:
        return False
    var kind = p.p.ints[first]
    if kind == WIDE_CONST:
        return True
    if kind == WIDE_BINARY:
        return p.p.ints[first + 1] == WIDE_COMPARE
    if kind == WIDE_UNARY:
        var which = p.p.ints[first + 1]
        if which >= RULE_WIDE_NO_FUNCTION:
            raise Error(STATED_NO_RULE + "the session's operation " + String(which - RULE_WIDE_NO_FUNCTION)
                        + " inside a formula of a float64 call: the wide operation has no such function")
        return which == WIDE_SIGN or which == WIDE_FLOOR
    return False


def _pull_wide(mut p: RuleProgram, v: Int, g: Int, args: List[Int], ints: List[Int], moves: List[Bool],
               mut grads: List[Int]) raises:
    """Lane w1463: THE ADJOINT OF ONE STEP OF A FLOAT64 PROGRAM (autograd/wide.mojo: the wide operation, whose kinds a
    program writes where it is opened in float64, autograd/function_rule_kit.mojo `RuleProgram.wide`). The same
    adjoints as `_pull_node`'s, each written with the kit's own methods, which write float64 steps in such a program:
    ONE TABLE OF ADJOINTS IN THE MATHEMATICS, read by the float32 code or by the wide operation's kind.
      a widening, a narrowing      the gradient itself (the kit widens it where it is added to a float64 one)
      + - * / and a power          `_pull_node`'s, with its conventions at the edges
      exp, log, sqrt, abs,         `_pull_node`'s
      sin, cos, tanh (lane w1478)
      a choice                     `_pull_node`'s
      a view                       the gradient in the operand's shape
      a take                       the three the kit writes: a run of one axis (zeros around it), axes read backwards
                                   (read backwards again), the axes in another order (the order back); any other is
                                   refused (STATED_NO_RULE)
      a join                       the gradient's two runs
      a sum along an axis          the gradient repeated along it
      a matrix product             g b', a' g
    A comparison, a sign, a floor and a number pass nothing (`_wide_still`)."""
    var kind = ints[0]
    if kind == WIDE_CONST:
        return
    var a = args[0]
    if kind == WIDE_WIDEN or kind == WIDE_NARROW:
        _meet(p, moves, grads, a, g)
    elif kind == WIDE_BINARY:
        var which = ints[1]
        var b = args[1]
        if which == WIDE_ADD or which == WIDE_SUB:
            _meet(p, moves, grads, a, g)
            if moves[b]:
                var other = g if which == WIDE_ADD else p.scale(g, Float32(-1))
                _meet(p, moves, grads, b, other)
        elif which == WIDE_MUL:
            if moves[a]:
                var first = p.mul(g, b)
                _meet(p, moves, grads, a, first)
            if moves[b]:
                var second = p.mul(g, a)
                _meet(p, moves, grads, b, second)
        elif which == WIDE_DIV:
            var over = p.div(g, b)
            _meet(p, moves, grads, a, over)
            if moves[b]:
                var turned = p.mul(over, v)
                var less = p.scale(turned, Float32(-1))
                _meet(p, moves, grads, b, less)
        elif which == WIDE_POW:
            # (`_pull_node`'s a ** b with an exponent that is a value: PyTorch's convention at the edges)
            if moves[a]:
                var one = p.number(b, Float32(1))
                var lower = p.sub(b, one)
                var under = p._binary(_POW, a, lower)
                var slope = p.mul(b, under)
                var none = p.number(slope, Float32(0))
                var flat = p.compare(RULE_EQ, b, none)
                var held = p.pick(flat, none, slope)
                var d = p.mul(g, held)
                _meet(p, moves, grads, a, d)
            if moves[b]:
                var ln = p._unary(_LOG, a)
                var slope = p.mul(v, ln)
                var none = p.number(slope, Float32(0))
                var empty = p.compare(RULE_EQ, a, none)
                var up = p.compare(RULE_GE, b, none)
                var both = p.mul(empty, up)
                var held = p.pick(both, none, slope)
                var d = p.mul(g, held)
                _meet(p, moves, grads, b, d)
        # (a comparison: nothing passes)
    elif kind == WIDE_UNARY:
        var which = ints[1]
        if which == WIDE_EXP:
            var d = p.mul(g, v)
            _meet(p, moves, grads, a, d)
        elif which == WIDE_LOG:
            var d = p.div(g, a)
            _meet(p, moves, grads, a, d)
        elif which == WIDE_SQRT:
            var half = p.scale(g, Float32(0.5))
            var d = p.div(half, v)
            _meet(p, moves, grads, a, d)
        elif which == WIDE_ABS:
            var side = p.sign(a)
            var d = p.mul(g, side)
            _meet(p, moves, grads, a, d)
        elif which == WIDE_TANH:
            # lane w1478: `_pull_node`'s three, by the wide operation's own sine, cosine and hyperbolic tangent
            # (autograd/wide_ops.mojo OP_WIDE_MORE_FIRST: a float64 program's evaluator's functions)
            var square = p.mul(v, v)
            var lost = p.mul(g, square)
            var d = p.sub(g, lost)
            _meet(p, moves, grads, a, d)
        elif which == WIDE_SIN:
            var slope = p._unary(_COS, a)
            var d = p.mul(g, slope)
            _meet(p, moves, grads, a, d)
        elif which == WIDE_COS:
            var slope = p._unary(_SIN, a)
            var pulled = p.mul(g, slope)
            var d = p.scale(pulled, Float32(-1))
            _meet(p, moves, grads, a, d)
        # (a sign, a floor: nothing passes)
    elif kind == WIDE_WHERE and len(ints) > 1:
        # audit w1463a: the lesser (1) or the greater (2) of two values (`RuleProgram._binary`): the operand that is taken,
        # two equal ones half each, `_pull_node`'s statements (module note A TIE). Before, a tie's whole gradient went to
        # the first operand in float64 and was shared in float32
        var x = args[1]
        var y = args[2]
        var wins = p.compare(RULE_LT, x, y) if ints[1] == 1 else p.compare(RULE_LT, y, x)
        var ties = p.compare(RULE_EQ, x, y)
        var half = p.scale(ties, Float32(0.5))
        var share = p.add(wins, half)
        var first = p.mul(g, share)
        _meet(p, moves, grads, x, first)
        if moves[y]:
            var rest = p.sub(g, first)
            _meet(p, moves, grads, y, rest)
    elif kind == WIDE_WHERE:
        var none = p.number(g, Float32(0))
        if moves[args[1]]:
            var taken = p.pick(a, g, none)
            _meet(p, moves, grads, args[1], taken)
        if moves[args[2]]:
            var taken = p.pick(a, none, g)
            _meet(p, moves, grads, args[2], taken)
    elif kind == WIDE_VIEW:
        var d = p.reshape(g, p.dims(a))
        _meet(p, moves, grads, a, d)
    elif kind == WIDE_TAKE:
        # ints [kind, r, the answer's extents, a stride an axis, the offset], counted in numbers of the operand's array
        var r = ints[1]
        var had = p.dims(a)
        var steps = p._steps(a)
        if r != len(had):
            raise Error(STATED_NO_RULE + "a float64 take that changes the count of axes inside a formula")
        var natural = True   # every stride is the operand's own: a run of its axes
        var backwards = List[Int]()
        var turned = True    # every stride is the operand's own or its opposite: axes read backwards
        for k in range(r):  # small-loop(the tensor's axes: at most 8)
            var stride = ints[2 + r + k]
            natural = natural and stride == steps[k]
            if stride == -steps[k] and ints[2 + k] == had[k]:
                backwards.append(k)
            elif stride != steps[k] or ints[2 + k] != had[k]:
                turned = False
        if natural:
            # a run of each axis: its start is the offset's part of that axis (the offset is sum start_k steps_k with
            # start_k below the axis' extent: its digits in the operand's own strides)
            var left = ints[2 + 2 * r]
            var d = g
            for k in range(r):  # small-loop(as above)
                var start = left // steps[k]
                left -= start * steps[k]
                d = p.pad(d, k, start, had[k] - start - ints[2 + k])
            _meet(p, moves, grads, a, d)
        elif turned:
            var d = p.flip(g, backwards)
            _meet(p, moves, grads, a, d)
        else:
            # the axes in another order: answer axis j is the operand's axis home[j], found by its stride and extent
            # among the axes not yet taken (axes of one stride differ by extents of 1 alone: either order is the array)
            var taken = List[Bool](length=r, fill=False)
            var back = List[Int](length=r, fill=0)
            if ints[2 + 2 * r] != 0:
                raise Error(STATED_NO_RULE + "a float64 take of this form inside a formula")
            for j in range(r):  # small-loop(as above)
                var found = -1
                for k in range(r):  # small-loop(as above)
                    if found < 0 and not taken[k] and steps[k] == ints[2 + r + j] and had[k] == ints[2 + j]:
                        found = k
                if found < 0:
                    raise Error(STATED_NO_RULE + "a float64 take of this form inside a formula")
                taken[found] = True
                back[found] = j
            var d = p.permute(g, back)
            _meet(p, moves, grads, a, d)
    elif kind == WIDE_JOIN:
        # ints [kind, run_a, run_b, the answer's extents]: a then b along the one axis whose extent a does not fill
        var b = args[1]
        var had = p.dims(a)
        var axis = -1
        for k in range(len(had)):  # small-loop(as above)
            if axis < 0 and had[k] != ints[3 + k]:
                axis = k
        if axis < 0 or len(ints) != 3 + len(had):
            raise Error(STATED_NO_RULE + "a float64 join of this form inside a formula")
        if moves[a]:
            var piece = p.narrow(g, axis, 0, had[axis])
            _meet(p, moves, grads, a, piece)
        if moves[b]:
            var piece = p.narrow(g, axis, had[axis], ints[3 + axis] - had[axis])
            _meet(p, moves, grads, b, piece)
    elif kind == WIDE_SUM:
        # ints [kind, terms, apart, the answer's extents (the summed axis kept with length 1)]: the gradient repeated
        # along the summed axis, a take of stride 0 there
        var had = p.dims(a)
        var axis = -1
        if len(ints) == 3 + len(had):
            for k in range(len(had)):  # small-loop(as above)
                if axis < 0 and had[k] == ints[1] and ints[3 + k] == 1 and p._steps(a)[k] == ints[2]:
                    axis = k
        if axis < 0:
            raise Error(STATED_NO_RULE + "a float64 sum of this form inside a formula")
        var kept = List[Int]()
        for k in range(len(had)):  # small-loop(as above)
            kept.append(ints[3 + k])
        var shaped = p.reshape(g, kept)
        var given = p.widened(shaped)
        var strides = p._steps(given)
        strides[axis] = 0
        var d = p._take(given, had, strides, 0, p.shapes[a].copy())
        _meet(p, moves, grads, a, d)
    elif kind == WIDE_MATMUL:
        var b = args[1]
        if moves[a]:
            var right = p.transpose(b)
            var first = p.matmul(g, right)
            _meet(p, moves, grads, a, first)
        if moves[b]:
            var left = p.transpose(a)
            var second = p.matmul(left, g)
            _meet(p, moves, grads, b, second)
    else:
        raise Error(STATED_NO_RULE + "the wide operation's kind " + String(kind) + " inside a formula")


def _plain_solve(p: RuleProgram, ints: List[Int], args: List[Int]) -> Bool:
    """Whether a function node's words (autograd/function_node.mojo `fn_words_of`: a format word, two words of its key,
    the path's byte count and bytes, then the arguments' the same way) are linalg.solve of exactly the arrays a and b, in
    that order, with nothing else but the device a rule's calls carry, and both are matrices: the one form of a solve
    `_pull_node` has the adjoint of (lane w1106d). Read when a rule is bound; a few dozen byte compares."""
    if len(args) != 2 or p.rank(args[0]) != 2 or p.rank(args[1]) != 2:
        return False
    var path = String("linalg.solve")
    var n = path.byte_length()
    if len(ints) < 5 + n or ints[3] != n or not _words_are(ints, 4, path):
        return False
    var marks = String("{") + rule_mark(String("a"), 0) + ", " + rule_mark(String("b"), 1)
    var m = marks.byte_length()
    var at = 4 + n
    if ints[at] < m + 1 or not _words_are(ints, at + 1, marks):
        return False
    # (what follows the two arrays: the closing brace, or the device member `RuleProgram.tail` adds and nothing else)
    if ints[at] == m + 1:
        return _words_are(ints, at + 1 + m, String("}"))
    return _words_are(ints, at + 1 + m, String(", \"device\": \""))


def _words_are(ints: List[Int], at: Int, text: String) -> Bool:
    """Whether the words from `at` on are the bytes of `text`, one a word."""
    var view = text.as_bytes()
    if at < 0 or len(ints) < at + len(view):
        return False
    for i in range(len(view)):  # small-loop(a few bytes of a node's description)
        if ints[at + i] != Int(view[i]):
            return False
    return True


def _reduced_axes(p: RuleProgram, a: Int, ints: List[Int]) -> List[Int]:
    """The axes a reduction of value a runs over, counted from 0 (the words of OPS_SUM_N and OPS_MAX: keepdims, then the
    axes; none: every axis)."""
    var r = p.rank(a)
    var axes = List[Int]()
    if len(ints) <= 1:
        for k in range(r):  # small-loop(the tensor's axes: at most 8)
            axes.append(k)
        return axes^
    for k in range(1, len(ints)):  # small-loop(the reduced axes: at most 8)
        axes.append(ints[k] if ints[k] >= 0 else ints[k] + r)
    return axes^


def _kept_dims(p: RuleProgram, a: Int, axes: List[Int]) -> List[Int]:
    """The extents of value a with each of `axes` at length 1."""
    var dims = p.dims(a)
    for k in range(len(axes)):  # small-loop(the reduced axes: at most 8)
        dims[axes[k]] = 1
    return dims^


def _flagged(mut p: RuleProgram, flag: Int, name: String, text: String, mut flags: List[Int], mut words: String) raises:
    """One more condition of the statement's guard: `flag`, one value that is not 0 where the rule of `name` has no derivative,
    as an array of extent 1 (a called guard may answer a tensor of rank 0), and its words, said once."""
    var one: List[Int] = [0, 1]
    var line: List[Int] = [1]
    flags.append(p.node(_RESHAPE, [flag], one, List[Float32](), ShapeN.of(line)))
    var said = String("in ") + name + ": " + text
    if words.find(said) >= 0:
        return
    if words.byte_length() > 0:
        words += ", or "
    words += said


def _pull_call(mut p: RuleProgram, c: StatedCall, v: Int, g: Int, moves: List[Bool], mut grads: List[Int],
               guarded: Bool, mut flags: List[Int], mut words: String) raises:
    """The gradients of one call's arrays, by the rule of what it calls (module note). `guarded` (the guard's program): the
    called rule's own condition on the numbers is written here too, over the call's arrays and its answer, and added to
    `flags` with its words: a rule used inside a statement keeps its guard (audit w1106a; before it a singular case whose
    gradient was a finite wrong number passed). Decided here, when the rule is composed: one more reduction of the guard's
    program, which runs once when the node is recorded; nothing per element and nothing in the backward."""
    if c.name.byte_length() == 0:
        var by = List[String]()
        var to = List[Int]()
        for j in range(len(c.args)):  # small-loop(the expression's names)
            if moves[c.args[j]]:
                by.append(c.array_keys[j].copy())
                to.append(c.args[j])
        var slopes = _formula(p, c.text, c.array_keys, c.args, by)
        for j in range(len(to)):  # small-loop(as above)
            var d = p.mul(g, slopes[j])
            _meet(p, moves, grads, to[j], d)
        return
    if p.wide:
        # lane w1463 (THE FLOAT64 WIDTH): the rule of a function a statement calls is written in float32 (its programs
        # come through the rule door as float32 steps, a special function's slopes call float32 functions, a linear
        # call's adjoint is the float32 function again): none is carried into a float64 program. The node has no rule
        # in float64 and is refused in words
        raise Error(STATED_NO_RULE + c.name + " inside a formula of a float64 call (the rule of a called function is "
                    + "written in float32)")
    if c.output == STATED_LINEAR:  # (lane w1106e: `RuleStatement.linear`; its adjoint's members are its text)
        var last = len(c.args) - 1
        for j in range(last):  # small-loop(the call's arrays before the last)
            if moves[c.args[j]]:
                raise Error(STATED_NO_RULE + c.name + " in what it is linear by")
        var over = c.turned.copy()
        if len(over) == 0:
            for j in range(last):  # small-loop(as above)
                over.append(c.args[j])
        over.append(g)
        var d = p.call(c.name, over, c.text, p.dims(c.args[last]))
        if c.name == "sparse.linalg.lsqr" or c.name == "sparse.linalg.lsmr":
            # (lane w1106g: the adjoint is an iterative solve, and one that stops short is no gradient. Its own word says so: 3 and
            # 6 the condition's limit, 7 the iterations'. The guard refuses it in words when the node is recorded; the
            # backward's own solve that stops short answers no number, never a wrong one)
            var status = p.output(d, 1, List[Int]())
            var word = p.reshape(p.values(status, True), [1])
            var bad = _formula(p, String("eq(i,3)+eq(i,6)+eq(i,7)"), [String("i")], [word], List[String]())[0]
            if guarded:
                var worst = p.worst(bad)
                _flagged(p, worst, c.name, String("the backward's own solve stopped before a solution"), flags, words)
            var one = p.number(bad, Float32(1))
            var good = p.sub(one, bad)
            d = p.div(d, good)
        _meet(p, moves, grads, c.args[last], d)
        return
    if c.name.startswith("special."):
        var base = String(c.name[byte=8:])
        if c.output > 0:
            base += "#" + String(c.output)
        var row = String("")
        if rule_row(SPECIAL_RULES, base, row) < 0:
            raise Error(STATED_NO_RULE + c.name)
        if row.find("!!") >= 0:
            # jvp and its kin (autograd/function_rules_expr.mojo `fn_special_programs`): the derivative of the n-th
            # derivative is the next one; n as the call names it, 1 where it names none
            var order = 1
            for k in range(len(c.keys)):  # small-loop(the call's named values)
                if c.keys[k] == "n":
                    order = Int(c.values[k].integer)
            row = row.replace("!!", String("!") + String(order + 1))
        var columns = rule_cut(row, ord("|"))
        var names = c.array_keys.copy()
        names.append(String("R"))
        var values = c.args.copy()
        values.append(v)
        var none = List[String]()
        for j in range(len(c.args)):  # small-loop(the function's arrays: at most five)
            if not moves[c.args[j]]:
                continue
            if columns[2 + j] == "-":
                raise Error(STATED_NO_RULE + c.name)
            var slope = _formula(p, columns[2 + j], names, values, none)[0]
            var d = p.mul(g, slope)
            _meet(p, moves, grads, c.args[j], d)
            if guarded:
                # where a finite value has no derivative in this argument (SPECIAL_GUARDS, as `fn_special_programs` reads it)
                var edge = String("")
                if rule_row(SPECIAL_GUARDS, base + "." + c.array_keys[j], edge) >= 0:
                    var parts = rule_cut(edge, ord("|"))
                    var fails = _formula(p, parts[1], names, values, none)[0]
                    var worst = p.worst(fails)
                    _flagged(p, worst, c.name, parts[2], flags, words)
        return
    if c.name == "linalg.logm" or c.name == "linalg.fractional_matrix_power":
        _pull_matrix_function(p, c, g, moves, grads)
        return
    # a function with a rule of its own: that rule's programs, written into this one
    var n = len(c.args)
    var shapes = List[ShapeN]()
    var ids = List[Bool](length=n, fill=False)
    var needs = List[Bool]()
    var inputs = List[Int]()
    for j in range(n):  # small-loop(the call's arrays)
        shapes.append(p.shapes[c.args[j]])
        needs.append(moves[c.args[j]])
        inputs.append(j)
    # lane w1110: THROUGH THE RULE DOOR (autograd/rule_door.mojo RULE_OP_INLINE). The unit that holds the function writes its
    # rule's three programs and its guard (autograd/function_rule_kit.mojo `rule_inline_made`: the statements this function
    # held, moved there whole): the quantiles' and the laws' for a function of stats, linear algebra's, the filters',
    # convolutions' and transforms', the maps'. Once per call of a statement per binding; before, the same programs were
    # made by a direct call of the four families' modules, which this module imported
    var ask = RuleAsk(p.door, c.name)
    ask.keys = c.keys.copy()
    ask.values = c.values.copy()
    ask.array_keys = c.array_keys.copy()
    ask.array_inputs = inputs.copy()
    ask.in_shapes = shapes.copy()
    ask.in_ids = ids.copy()
    ask.needs = needs.copy()
    ask.output = c.output
    ask.out_dtype = MEMBER_F32
    ask.out_shape = p.shapes[v]
    ask.tail = p.tail.copy()
    var made = rule_door_call(RULE_OP_INLINE, ask^)
    if not made.ruled:
        # (`made.text`: " in '<argument>'" where the rule gave an array that moves no gradient, as before)
        raise Error(STATED_NO_RULE + c.name + made.text)
    var forward = OpsProgram()
    var backward = OpsProgram()
    var saved = List[Int]()
    # the called rule's guard: its program over (the call's arrays, its answer) and its words; no words: it has none
    var condition = OpsProgram()
    var condition_words = made.guard.text.copy()
    swap(forward, made.forward)
    swap(backward, made.backward)
    swap(saved, made.saved)
    swap(condition, made.guard.program)
    var over = c.args.copy()
    over.append(v)
    if guarded and condition_words.byte_length() > 0 and len(condition.outs) > 0:
        var failing = _written(p, condition, over)
        _flagged(p, failing[0], c.name, condition_words, flags, words)
    var kept = _written(p, forward, over)
    var reads = List[Int]()
    for j in range(len(saved)):  # small-loop(what the backward reads)
        reads.append(kept[saved[j]])
    reads.append(g)
    var back = _written(p, backward, reads)
    for j in range(n):  # small-loop(the call's arrays)
        if moves[c.args[j]]:
            _meet(p, moves, grads, c.args[j], back[j])


def _pull_matrix_function(mut p: RuleProgram, c: StatedCall, g: Int, moves: List[Bool], mut grads: List[Int]) raises:
    """The adjoint of a matrix function f of one real matrix a: its derivative at a' along g, which is the upper right quarter of
    f([[a', g], [0, a']]). One call of f of twice the extent; each matrix of a stack by itself."""
    var a = c.args[0]
    var n = p.dim(a, -1)
    var turned = p.transpose(a)
    var none = p.full(p.dims(a), Float32(0))
    var above = p.join([turned, g], -1)
    var below = p.join([none, turned], -1)
    var both = p.join([above, below], -2)
    var members = rule_mark(c.array_keys[0], 0)
    for k in range(len(c.keys)):  # small-loop(the function's named values)
        var fine = True
        members += String(", \"") + c.keys[k] + "\": " + _value_text(c.values[k], fine)
    var dims = p.dims(both)
    var made = p.call(c.name, [both], members, dims)
    var rows = p.narrow(made, -2, 0, n)
    var d = p.narrow(rows, -1, n, n)
    _meet(p, moves, grads, a, d)


def _written(mut p: RuleProgram, q: OpsProgram, inputs: List[Int]) raises -> List[Int]:
    """The nodes of `q` written into `p` with q's inputs being the values `inputs`; by output of q, its value in p. A value
    between keeps no shape of its own there (nothing asks for it: only an output is read again)."""
    var at = inputs.copy()
    for k in range(q.n_nodes()):  # small-loop(one rule's nodes)
        var args = List[Int]()
        for j in range(q.a_at[k], q.a_at[k + 1]):  # small-loop(one node's operands)
            args.append(at[q.args[j]])
        var ints = List[Int]()
        for j in range(q.i_at[k], q.i_at[k + 1]):  # small-loop(one node's words)
            ints.append(q.ints[j])
        var fs = List[Float32]()
        for j in range(q.f_at[k], q.f_at[k + 1]):  # small-loop(one node's words)
            fs.append(q.fs[j])
        at.append(p.node(q.code[k], args, ints, fs, ShapeN.of([1])))
    var made = List[Int]()
    for k in range(len(q.outs)):  # small-loop(one rule's outputs)
        made.append(at[q.outs[k]])
        if q.outs[k] >= q.n_in:
            p.shapes[at[q.outs[k]]] = q.out_shapes[k]
    return made^

