# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF THE CONVEX LAYERS inside a recorded program, and their rows of the rule door (autograd/rule_door.mojo THE RULE INTERFACE).

THE PROGRAMS (22640): cone_program, quadratic_program, linear_program, constrained_least_squares, project_polytope. A solution x, its multipliers
and its slacks: ONE call of cvxlayers.cone_program_vjp, the implicit rule at the solution (cvxlayers/adjoint_body.mojo), on the program as one of
cones: the equations' rows, then the others, with the solution the forward answered. What the caller's own data are of P and c is a product or
two more: with l = -grad c
    C and d of least squares, P = C'C and c = -C'd:   grad C = -(C l x' + (C x - d) l'),   grad d = C l
    v of a nearest point, c = -v:                     grad v = l
The objective's value moves with the data as if the solution stood still (the envelope theorem): grad P = x x' / 2, grad c = x, grad A = y x',
grad b = -y, and no system is solved.

THE GUARD, when the node is recorded: the forward's word `differentiable` (cvxlayers/cone_body.mojo: a row active with a multiplier of 0, or no
solution), and the backward's own status for one gradient (a solution that is not unique). Each is refused in words; a backward whose own gradient
meets a system without a solution all the same answers NaN, never a wrong number.

THE PROJECTIONS (22641): project_simplex, sparsemax and project_box by their own formula with the places above 0, or between the bounds, held:
x = (v - (sum of v there - radius) / count) there and 0 elsewhere. The formula is differentiated, so its derivative can be too. At a tie (a
number exactly at the threshold or at a bound) the slope is that of the side the answer is on, 0, as torch.relu's at 0.

THE COST. A backward of a program factors one matrix of its variables and rows once a problem; a solve factors a smaller one at each of its
iterations. The solver's iterations are not read. CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall, RuleProgram, RULE_EQ, RULE_GE, RULE_GT, RULE_LE, rule_mark
from autograd.function_rule_state import RuleStatement, stated_reads_all
from autograd.function_rule_steps import _counting, _spread
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from core.native_json_value import JSON_OBJECT, JsonDoc, json_kind, json_member, json_write
from optimize.rule_arguments import rule_absent, rule_opened

comptime CVX_PROGRAM_RULE = 22640
comptime CVX_NEAREST_RULE = 22641

comptime _CONE = "cvxlayers.cone_program"
comptime _QUADRATIC = "cvxlayers.quadratic_program"
comptime _LINEAR = "cvxlayers.linear_program"
comptime _SQUARES = "cvxlayers.constrained_least_squares"
comptime _POLYTOPE = "cvxlayers.project_polytope"

# the programs' data as this rule numbers them
comptime V_P = 0      # P, Q or C
comptime V_C = 1      # c, q, d or v
comptime V_A = 2
comptime V_B = 3
comptime V_G = 4
comptime V_H = 5
comptime V_COUNT = 6

# the places of cone_program_vjp's answers
comptime _GRAD_B = 1
comptime _GRAD_C = 2
comptime _GRAD_P = 3
comptime _STATUS = 4


def _is_program(name: String) -> Bool:
    return name == _CONE or name == _QUADRATIC or name == _LINEAR or name == _SQUARES or name == _POLYTOPE


def _data_name(name: String, k: Int) -> String:
    """The argument that datum k is of function `name`, "" for none."""
    if k == V_P:
        if name == _CONE:
            return String("P")
        return String("Q") if name == _QUADRATIC else (String("C") if name == _SQUARES else String(""))
    if k == V_C:
        if name == _QUADRATIC:
            return String("q")
        return String("d") if name == _SQUARES else (String("v") if name == _POLYTOPE else String("c"))
    if k == V_A:
        return String("A")
    if k == V_B:
        return String("b")
    if name == _CONE:
        return String("")
    return String("G") if k == V_G else String("h")


struct _Parts(Movable):
    """The values one of the rule's programs works with: the data, the solution, and the incoming gradient."""
    var data: List[Int]
    var x: Int
    var y: Int        # the equations' multipliers, or (cone_program) every row's
    var lam: Int
    var slack: Int    # cone_program: every row's
    var g: Int
    var vjp: Int      # the call, -1: none was made

    def __init__(out self):
        self.data = List[Int](length=V_COUNT, fill=-1)
        self.x = -1
        self.y = -1
        self.lam = -1
        self.slack = -1
        self.g = -1
        self.vjp = -1


struct _Sizes(Movable):
    """The program's sizes as the node's shapes give them."""
    var lead: List[Int]  # the batch, or nothing
    var n: Int
    var z: Int           # cone_program: every row
    var l: Int
    var cone: Bool

    def __init__(out self):
        self.lead = List[Int]()
        self.n = 0
        self.z = 0
        self.l = 0
        self.cone = False

    def dims(self, last: List[Int]) -> List[Int]:
        var dims = self.lead.copy()
        for k in range(len(last)):  # small-loop(one or two axes)
            dims.append(last[k])
        return dims^


def _sized(call: RuleCall) raises -> _Sizes:
    var s = _Sizes()
    s.cone = call.name == _CONE
    for k in range(V_COUNT):  # small-loop(the program's data)
        var i = call.array(_data_name(call.name, k))
        if i < 0:
            continue
        var shape = call.in_shapes[i]
        var axes = 1 if k == V_C or k == V_B or k == V_H else 2
        if shape.ndim > axes and len(s.lead) == 0:
            s.lead.append(shape.d[0])
        if k == V_A:
            s.z = shape.d[shape.ndim - 2]
        elif k == V_G:
            s.l = shape.d[shape.ndim - 2]
        if k == V_P or k == V_A or k == V_G or (k == V_C and call.name != _SQUARES):
            s.n = shape.d[shape.ndim - 1]
    return s^


def _column(mut p: RuleProgram, v: Int) raises -> Int:
    var dims = p.dims(v)
    dims.append(1)
    return p.reshape(v, dims)


def _across(mut p: RuleProgram, v: Int) raises -> Int:
    var dims = p.dims(v)
    var last = dims.pop()
    dims.append(1)
    dims.append(last)
    return p.reshape(v, dims)


def _outer(mut p: RuleProgram, a: Int, b: Int) raises -> Int:
    """a b' of two vectors, each problem's by itself."""
    var left = _column(p, a)
    var right = _across(p, b)
    return p.matmul(left, right)


def _times(mut p: RuleProgram, matrix: Int, v: Int) raises -> Int:
    """The matrix times the vector, each problem's by itself."""
    var column = _column(p, v)
    var made = p.matmul(matrix, column)
    var dims = p.dims(made)
    _ = dims.pop()
    return p.reshape(made, dims)


def _joined(mut p: RuleProgram, s: _Sizes, first: Int, second: Int, core: Int) raises -> Int:
    """The equations' part of an array of the rows and then the others' (-1: none, or no rows), `core` its axes without the batch's."""
    if first < 0 or s.z == 0:
        return second
    if second < 0 or s.l == 0:
        return first
    var parts: List[Int] = [first, second]
    if len(s.lead) > 0 and p.rank(first) != p.rank(second):
        for k in range(2):  # small-loop(the two parts)
            if p.rank(parts[k]) == core:
                var dims = s.lead.copy()
                var own = p.dims(parts[k])
                for j in range(core):  # small-loop(its axes)
                    dims.append(own[j])
                parts[k] = _spread(p, parts[k], dims)
    return p.join(parts, 0 - core)


def _rows_text(call: RuleCall, s: _Sizes, arguments: String) raises -> String:
    """The cones as the members of cone_program_vjp's arguments; "" where they cannot be read (q is a tensor)."""
    if not s.cone:
        if s.z + s.l == 0:
            return String(", \"z\": 0, \"l\": 1")  # (`_pulled`'s row for a program without one)
        return String(", \"z\": ") + String(s.z) + ", \"l\": " + String(s.l)
    var text = String(", \"z\": ") + String(call.whole("z", 0))
    if call.at("l") >= 0:
        text += String(", \"l\": ") + String(call.whole("l", 0))
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0:
        return String("")
    if rule_absent(doc, root, String("q")):
        return text^
    var at = json_member(doc, root, "q")
    if json_kind(doc, at) == JSON_OBJECT and json_member(doc, at, "@input") >= 0:
        return String("")
    var bytes = List[UInt8]()
    json_write(doc, at, bytes)
    return text + ", \"q\": " + String(from_utf8=Span(bytes))


def _quadratic_term(mut p: RuleProgram, call: RuleCall, s: _Sizes, v: _Parts) raises -> Int:
    """P, or -1 where it is 0."""
    if call.name == _SQUARES:
        var turned = p.transpose(v.data[V_P])
        return p.matmul(turned, v.data[V_P])
    if call.name == _POLYTOPE:
        return p.pattern(s.n, RULE_EQ)
    if call.name == _LINEAR:
        var weight = call.real("regularization", 0.01)
        if weight == 0.0:
            return -1
        var unit = p.pattern(s.n, RULE_EQ)
        return p.scale(unit, Float32(weight))
    return v.data[V_P]


def _pulled(mut p: RuleProgram, call: RuleCall, s: _Sizes, cones: String, mut v: _Parts) raises:
    """The call of cone_program_vjp for the answer `call.output`, whose incoming gradient is `v.g`."""
    var rows: Int
    var y: Int
    var slack: Int
    var given = String("")
    var g = v.g
    if s.cone:
        rows = v.data[V_A]
        y = v.y
        slack = v.slack
        given = String("grad_x") if call.output == 0 else (String("grad_y") if call.output == 1 else String("grad_s"))
    elif s.z + s.l == 0:
        # no row at all: one that never binds, 0 x <= 1
        rows = p.full([1, s.n], Float32(0))
        y = p.full([1], Float32(0))
        slack = p.full([1], Float32(1))
        given = String("grad_x")
    else:
        rows = _joined(p, s, v.data[V_A], v.data[V_G], 2)
        y = _joined(p, s, v.y, v.lam, 1)
        var free = p.full(s.dims([s.z]), Float32(0)) if s.z > 0 else -1
        slack = _joined(p, s, free, v.slack, 1)
        given = String("grad_x") if call.output == 0 else (String("grad_s") if call.output == 3 else String("grad_y"))
        if call.output == 1 and s.l > 0:
            var rest = p.full(s.dims([s.l]), Float32(0))
            g = _joined(p, s, g, rest, 1)
        elif call.output > 1:
            g = _joined(p, s, free, g, 1)
    var args: List[Int] = [rows, v.x, y, slack, g]
    var members = (rule_mark(String("A"), 0) + ", " + rule_mark(String("x"), 1) + ", " + rule_mark(String("y"), 2) + ", "
                   + rule_mark(String("s"), 3) + ", " + rule_mark(given, 4))
    var square = _quadratic_term(p, call, s, v)
    if square >= 0:
        members += ", " + rule_mark(String("P"), 5)
        args.append(square)
    var m = p.dim(rows, -2)
    v.vjp = p.call(String("cvxlayers.cone_program_vjp"), args, members + cones, s.dims([m, s.n]))


def _of_data(mut p: RuleProgram, call: RuleCall, s: _Sizes, v: _Parts, k: Int) raises -> Int:
    """The gradient in datum k, out of the call `_pulled` made."""
    if k == V_A or k == V_G:
        var skip = 0 if k == V_A else s.z
        return p.narrow(v.vjp, -2, skip, s.z if k == V_A else s.l)
    if k == V_B or k == V_H:
        var m = max(s.z + s.l, 1)
        var whole = p.output(v.vjp, _GRAD_B, s.dims([m]))
        return p.narrow(whole, -1, 0 if k == V_B else s.z, s.z if k == V_B else s.l)
    if call.name == _QUADRATIC or call.name == _CONE:
        return p.output(v.vjp, _GRAD_P if k == V_P else _GRAD_C, s.dims([s.n, s.n]) if k == V_P else s.dims([s.n]))
    var slope = p.output(v.vjp, _GRAD_C, s.dims([s.n]))
    if call.name == _LINEAR:
        return slope
    if call.name == _POLYTOPE:
        return p.scale(slope, Float32(-1))
    var moved = _times(p, v.data[V_P], slope)  # C grad c, that is -C l
    if k == V_C:
        return p.scale(moved, Float32(-1))
    var fitted = _times(p, v.data[V_P], v.x)
    var lost = p.sub(fitted, v.data[V_C])
    var first = _outer(p, moved, v.x)
    var second = _outer(p, lost, slope)
    var both = p.add(first, second)
    return both


def _of_objective(mut p: RuleProgram, call: RuleCall, s: _Sizes, v: _Parts, k: Int) raises -> Int:
    """The gradient of the objective's value in datum k (the envelope theorem), before the incoming gradient multiplies it."""
    if k == V_A or k == V_G:
        return _outer(p, v.y if k == V_A else v.lam, v.x)
    if k == V_B or k == V_H:
        return p.scale(v.y if k == V_B else v.lam, Float32(-1))
    if call.name == _QUADRATIC or call.name == _CONE or call.name == _LINEAR:
        if k == V_C:
            return v.x
        var square = _outer(p, v.x, v.x)
        return p.scale(square, Float32(0.5))
    if call.name == _POLYTOPE:
        return p.sub(v.data[V_C], v.x)
    var fitted = _times(p, v.data[V_P], v.x)
    var lost = p.sub(fitted, v.data[V_C])
    return p.scale(lost, Float32(-1)) if k == V_C else _outer(p, lost, v.x)


def _program_rule(call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """The programs of 22640 (module note). False: none for these arguments."""
    var s = _sized(call)
    var objective = 3 if s.cone else 4
    if call.output > objective or not stated_reads_all(call, True):
        return False
    var extents: List[Int] = [s.n, s.z, s.z if s.cone else s.l, s.l]
    if (s.cone and s.z == 0) or (call.output < objective and extents[call.output] == 0):
        return False  # (an answer of no numbers)
    var cones = String("")
    if call.output != objective:
        cones = _rows_text(call, s, arguments)
        if cones.byte_length() == 0:
            return False
    # what the backward reads: the data, then the solution
    var v = _Parts()
    var w = _Parts()  # the guard's
    for k in range(V_COUNT):  # small-loop(the program's data)
        var i = call.array(_data_name(call.name, k))
        if i >= 0:
            v.data[k] = r.keep_input(i)
            w.data[k] = i
    for k in range(objective):  # small-loop(x, the multipliers and the slacks)
        if extents[k] == 0:
            continue
        var kept: Int
        var seen: Int
        if k == call.output:
            kept = r.keep_answer()
            seen = r.n
        else:
            var dims = s.dims([extents[k]])
            kept = r.keep_output(k, dims)
            seen = r.guard.output(r.n, k, dims)
        if k == 0:
            v.x = kept
            w.x = seen
        elif k == 1:
            v.y = kept
            w.y = seen
        elif k == objective - 1:
            v.slack = kept
            w.slack = seen
        else:
            v.lam = kept
            w.lam = seen
    v.g = r.gradient()
    if call.output == objective:
        for k in range(V_COUNT):  # small-loop(the program's data)
            var i = call.array(_data_name(call.name, k))
            if not r.wants(i):
                continue
            var slope = _of_objective(r.backward, call, s, v, k)
            var dims = r.backward.dims(v.g)
            for _ in range(r.backward.rank(slope) - len(dims)):  # small-loop(the datum's axes)
                dims.append(1)
            var weight = r.backward.reshape(v.g, dims)
            var part = r.backward.mul(slope, weight)
            r.give(i, part)
        r.refuse_answer(False, String("the program has no solution, or no least value, and no derivative"))
        return True
    _pulled(r.backward, call, s, cones, v)
    for k in range(V_COUNT):  # small-loop(as above)
        var i = call.array(_data_name(call.name, k))
        if r.wants(i):
            var part = _of_data(r.backward, call, s, v, k)
            r.give(i, part)
    # the guard: 1 less the forward's word, and the backward's status for a gradient of numbers that differ, 1 and 0.618 more a place: a
    # direction the solution is free in, a difference of two places most often, is seen by it where a gradient of ones is blind to it
    var ones = r.guard.full(call.out_shape.dims(), Float32(1))
    var places = _counting(r.guard, extents[call.output])
    var ramp = r.guard.scale(places, Float32(0.618))
    w.g = r.guard.add(ones, ramp)
    _pulled(r.guard, call, s, cones, w)
    var none = List[Int]()
    var status = r.guard.output(w.vjp, _STATUS, s.dims(none))
    var status_number = r.guard.values(status, True)
    var singular = r.guard.line(status_number)
    var word = r.guard.output(r.n, objective + 3, s.dims(none))
    var word_number = r.guard.values(word, True)
    var strict = r.guard.line(word_number)
    var one = r.guard.number(strict, Float32(1))
    var loose = r.guard.sub(one, strict)
    var flags: List[Int] = [loose, singular]
    var both = r.guard.join(flags, 0)
    r.refuse_if(both, String("the program's solution has no derivative there: a row holds as an equation with a multiplier of 0, the solution is not "
                             + "unique, or the program was not solved (its answers `differentiable` and `status` say which problem of a batch)"))
    return True


# ================================================================================================ the projections


def _nearest_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The projections' own formulas (module note)."""
    if call.output != 0:
        return -1
    if call.name == "cvxlayers.project_box":
        var v = s.arg(String("v"))
        var lower = s.arg(String("lower"))
        var upper = s.arg(String("upper"))
        if v < 0 or lower < 0 or upper < 0:
            return -1
        if s.p.rank(lower) > s.p.rank(v):
            lower = s.p.line(lower)
        if s.p.rank(upper) > s.p.rank(v):
            upper = s.p.line(upper)
        # (a number at a bound is on the bound's side: slope 0 in v and 1 in the bound; the lower bound is taken first, as the body does)
        var low = s.p.compare(RULE_LE, v, lower)
        var high = s.p.compare(RULE_GE, v, upper)
        var under = s.p.pick(high, upper, v)
        return s.p.pick(low, lower, under)
    var named = call.name == "cvxlayers.sparsemax"
    var v = s.arg(String("input") if named else String("v"))
    if v < 0 or s.p.rank(v) < 1:
        return -1
    var rank = s.p.rank(v)
    var dim = call.whole("dim", -1) if named else rank - 1
    if dim < 0:
        dim += rank
    var radius = 1.0 if named else call.real("radius", 1.0)
    var x = s.hold(s.answer)
    var none = s.p.number(x, Float32(0))
    var on = s.p.compare(RULE_GT, x, none)
    var count = s.p.sum(on, [dim])
    var there = s.p.mul(on, v)
    var total = s.p.sum(there, [dim])
    var asked = s.p.number(total, Float32(radius))
    var over = s.p.sub(total, asked)
    var threshold = s.p.div(over, count)
    var moved = s.p.sub(v, threshold)
    return s.p.mul(on, moved)


# ================================================================================================ the rows


struct CvxRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if _is_program(name):
            return CVX_PROGRAM_RULE
        if name == "cvxlayers.project_simplex" or name == "cvxlayers.sparsemax" or name == "cvxlayers.project_box":
            return CVX_NEAREST_RULE
        return -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == CVX_PROGRAM_RULE or rule == CVX_NEAREST_RULE

    @staticmethod
    def words(name: String) raises -> String:
        # (tools/ops/rule_readers.py reads the arguments a rule serves out of these sentences)
        if _is_program(name):
            var served = String("Q, q, A, b, G and h")
            if name == _CONE:
                served = String("A, b, c and P")
            elif name == _LINEAR:
                served = String("c, A, b, G and h")
            elif name == _SQUARES:
                served = String("C, d, A, b, G and h")
            elif name == _POLYTOPE:
                served = String("v, A, b, G and h")
            return String(". Its rule serves the solution, its multipliers, its slacks and the objective, with respect to whichever of ") + served + " it takes"
        if name == "cvxlayers.cone_program_vjp":
            return String(". It is itself a gradient, and a second derivative of a solution is not offered")
        if name == "cvxlayers.project_simplex":
            return String(". Its rule is the projection's own formula, with respect to v")
        if name == "cvxlayers.sparsemax":
            return String(". Its rule is the projection's own formula, with respect to input")
        if name == "cvxlayers.project_box":
            return String(". Its rule is the projection's own formula, with respect to whichever of v, lower and upper it takes")
        return String("")

    @staticmethod
    def inlines(rule: Int) -> Bool:
        return rule == CVX_NEAREST_RULE

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        return _program_rule(call, r, arguments)

    @staticmethod
    def stated(rule: Int) -> Bool:
        return rule == CVX_NEAREST_RULE

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        return _nearest_state(call, s)


def rule_rows_cvxlayers(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the convex layers' rules to one question of the rule door. The unit `cvxlayers` compiles it, beside the table
    mojolearn.cvxlayers.functions.v1; the single library calls it from autograd/rule_rows.mojo."""
    return rule_rows_of[CvxRules](operation, ask, made)
