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
  a function of a law        the law's own rule (fn_law_programs, fn_quantile_programs)
  a function of linalg       its own rule (fn_linalg_rule, fn_linalg2_rule); logm, fractional_matrix_power: `_pull_matrix_function`
  a filter, a transform,     their own (fn_linear_rule, fn_maps_rule)
  a map of the maps' table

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

A TIE. The greatest or least of a slice is shared equally by the values equal to it, as autograd/function_rules_stats.mojo's;
minimum and maximum of two equal values give each half, as the session's own operations do.

IDENTITY. Session operations and the library's functions in one order, float32 between them: the same bits on every column.
THE COST. The backward computes the function's inner values again from its inputs (a statement is a few operations) and drops
every step no gradient reads (`rule_prune`). An ordinary call, and a node without a gradient, pay nothing: everything here runs
when a rule is bound, once per node, output and set of shapes; the loops are over program nodes, axes and arguments.
State: none. Unsafe memory operations: none."""
from autograd.program import OpsProgram
from autograd.rankn import ShapeN, rn_broadcast
from autograd.function_rules_build import rule_input, rule_output, rule_prune
from autograd.function_rule_kit import (
    RuleBuild, RuleCall, RuleProgram, rule_mark, RULE_EQ, RULE_LT, RULE_NE,
)
from autograd.function_rules_expr import fn_law_programs, rule_array_names, rule_cut, rule_row
from autograd.function_rules_linalg import fn_linalg_find, fn_linalg_rule
from autograd.function_rules_linalg2 import fn_linalg2_find, fn_linalg2_rule
from autograd.function_rules_linear import fn_linear_find, fn_linear_rule
from autograd.function_rules_maps import (
    _add_at, _counting, _formula, _index, _spread, _value_text, fn_maps_find, fn_maps_rule,
)
from autograd.function_rules_quantiles import fn_quantile_find, fn_quantile_programs
from autograd.function_rules_special import SPECIAL_RULES
from autograd.function_node import FnGuard
from core.member_schema_types import SchemaValue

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
comptime _TOPK = 181
comptime _FLIP = 189

#: how the error of `_pull_call` begins where a function a statement calls has no derivative in what moves: the rule then
#: answers "no rule", and the node is refused in words (autograd/function_rules_stated.mojo)
comptime STATED_NO_RULE = "no derivative rule of "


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

    def __init__(out self, call: RuleCall, side: Int):
        self.needs = List[Bool]()
        self.answer = -1
        self.others = List[Int]()
        self.held = List[Int]()
        self.p = RuleProgram()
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
        """One number, an array of extent 1."""
        return self.p.full([1], Float32(value))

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
        return self.p.scale(total, Float32(1.0 / Float64(n)))

    def total(mut self, a: Int) raises -> Int:
        """The sum of every element, an array of extent 1."""
        var flat = self.p.line(a)
        return self.p.sum(flat, [0])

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
        var made = _formula(self.p, text, names, args, none)[0]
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
    (`others`), of the extents `dims` (none: a number, a tensor of rank 0)."""
    var s = RuleStatement(call, side)
    for k in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        s.needs.append(r.wants(call.array_inputs[k]))
    if side == 0:
        for k in range(len(call.array_keys)):  # small-loop(the node's array arguments)
            s.given.append(r.keep_input(call.array_inputs[k]))
        s.answer = r.keep_answer()
        for k in range(len(outputs)):  # small-loop(the function's other outputs)
            s.others.append(r.keep_output(outputs[k], dims[k]))
        s.g = r.gradient()
        swap(s.p, r.backward)
    else:
        for k in range(len(call.array_keys)):  # small-loop(the node's array arguments)
            s.given.append(call.array_inputs[k])
        s.answer = r.n
        for k in range(len(outputs)):  # small-loop(the function's other outputs)
            s.others.append(r.guard.output(r.n, outputs[k], dims[k]))
        swap(s.p, r.guard)
        s.g = s.p.full(call.out_shape.dims(), Float32(1))
    for k in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        if call.in_ids[call.array_inputs[k]]:
            s.given[k] = s.p.values(s.given[k], True)
    return s^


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
    var bad_answers = r.bad_answer(False)
    flags.append(r.guard.worst(bad_answers))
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
        for j in range(s.p.p.a_at[node], s.p.p.a_at[node + 1]):  # small-loop(one node's operands)
            moves[v] = moves[v] or moves[s.p.p.args[j]]
    var grads = List[Int](length=y + 1, fill=-1)
    if moves[y]:
        grads[y] = g
    for back in range(y + 1 - first):  # small-loop(the program's nodes, the last first)
        var v = y - back
        if grads[v] < 0 or not moves[v] or is_by[v]:
            continue
        var here = grads[v]
        if made_by[v] >= 0:
            var c = s.calls[made_by[v]].copy()
            _pull_call(s.p, c, v, here, moves, grads)
        else:
            _pull_node(s.p, v, here, moves, grads)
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
        var under = p.power(a, number - Float32(1))
        var slope = p.scale(under, number)
        var d = p.mul(g, slope)
        _meet(p, moves, grads, a, d)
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
        var d = _spread(p, g, p.dims(a))
        _meet(p, moves, grads, a, d)
    elif code == _MAX:
        var axes = List[Int]()
        for k in range(1, len(ints)):  # small-loop(the reduced axes: at most 8)
            axes.append(ints[k])
        var at = p.compare(RULE_EQ, a, v)
        var ties = p.sum(at, axes)
        var share = p.div(g, ties)
        var d = p.mul(at, share)
        _meet(p, moves, grads, a, d)
    elif code == _RESHAPE:
        var d = p.reshape(g, p.dims(a))
        _meet(p, moves, grads, a, d)
    elif code == _PERMUTE:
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
        # (the words of RuleProgram.narrow: the axis, whether a piece stands before, the mode, then the pieces' lengths)
        var before = ints[3] if ints[1] == 1 else 0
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
        # (the first axes are indexed, in their order: autograd/function_rules_maps.mojo `_index`)
        var places = List[Int]()
        var shape = p.shapes[args[1]]
        for j in range(1, len(args)):  # small-loop(the indexed axes)
            places.append(args[j])
            shape = rn_broadcast(shape, p.shapes[args[j]])
        var d = _add_at(p, p.dims(a), places, shape.dims(), g)
        _meet(p, moves, grads, a, d)
    else:
        raise Error("RuntimeError: mojolearn: internal error in a derivative rule: no adjoint of operation " + String(code))


def _pull_call(mut p: RuleProgram, c: StatedCall, v: Int, g: Int, moves: List[Bool], mut grads: List[Int]) raises:
    """The gradients of one call's arrays, by the rule of what it calls (module note)."""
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
    if c.name.startswith("special."):
        var base = String(c.name[byte=8:])
        if c.output > 0:
            base += "#" + String(c.output)
        var row = String("")
        if rule_row(SPECIAL_RULES, base, row) < 0:
            raise Error("RuntimeError: mojolearn: internal error in a derivative rule: no derivative of " + c.name)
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
    var call = RuleCall(c.name, c.keys, c.values, c.array_keys, inputs, shapes, ids, p.shapes[v], c.output, False)
    var forward = OpsProgram()
    var backward = OpsProgram()
    var saved = List[Int]()
    var ruled = False
    if c.name.startswith("stats."):
        for j in range(n):  # small-loop(the call's arrays)
            rule_input(forward, shapes[j], False)
        rule_input(forward, p.shapes[v], False)
        rule_output(forward, n, p.shapes[v])
        var quantile = fn_quantile_find(c.name)
        if quantile >= 0:
            var condition = FnGuard()
            ruled = fn_quantile_programs(quantile, call, needs, forward, backward, saved, condition)
        else:
            ruled = fn_law_programs(c.name, c.keys, c.values, c.array_keys, inputs, shapes, ids, needs, p.shapes[v],
                                    forward, backward, saved)
    else:
        var build = RuleBuild(call, needs)
        build.backward.tail = p.tail.copy()
        if c.name.startswith("linalg."):
            var rule = fn_linalg_find(c.name)
            if rule >= 0:
                ruled = fn_linalg_rule(rule, call, build)
            else:
                rule = fn_linalg2_find(c.name)
                if rule >= 0:
                    ruled = fn_linalg2_rule(rule, call, build)
        else:
            var rule = fn_linear_find(c.name)  # (the filters, convolutions and transforms)
            if rule >= 0:
                ruled = fn_linear_rule(rule, call, build)
            else:
                rule = fn_maps_find(c.name)
                if rule >= 0:
                    ruled = fn_maps_rule(rule, call, build)
        if ruled:
            # an array that moves and that the rule gave no gradient has none here either: `finish` would answer zeros for it
            var nothing = List[String]()
            var left_out = String("")
            if build.forgotten(call, nothing, left_out) >= 0:
                raise Error(STATED_NO_RULE + c.name + " in '" + left_out + "'")
            build.finish()
            swap(forward, build.forward.p)
            swap(backward, build.backward.p)
            swap(saved, build.saved)
    if not ruled:
        raise Error(STATED_NO_RULE + c.name)
    var over = c.args.copy()
    over.append(v)
    var kept = _written(p, forward, over)
    var reads = List[Int]()
    for j in range(len(saved)):  # small-loop(what the backward reads)
        reads.append(kept[saved[j]])
    reads.append(g)
    var made = _written(p, backward, reads)
    for j in range(n):  # small-loop(the call's arrays)
        if moves[c.args[j]]:
            _meet(p, moves, grads, c.args[j], made[j])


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

