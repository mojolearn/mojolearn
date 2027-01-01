# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT OF optimize.minimize_robust's `fun` (22873), in args and in the scenarios, by the envelope theorem (Danskin; Rockafellar and Uryasev for the
tail): at the solution x* the value moves with the data as the Lagrangian does with x* held,

    d fun = sum_s lambda_s d f(x*, u_s, args) - sum_s mu_s d g(x*, u_s, args)

  'expectation'  lambda_s = 1 / S: the mean of the scenarios' gradients
  'worst'        lambda on the scenarios whose value is the largest, adding up to 1: one such scenario: its own gradient. SEVERAL: the weights with which
                 their gradients in x balance, sum lambda_s df_s/dx = 0
  'cvar'         lambda_s = c = 1 / ((1 - level) S) above the value at risk t, 0 below it, and at it the weights in [0, c] that balance and bring the sum to 1
  constraint     mu_s >= 0 on the scenarios where g is 0; with a chance, one mu on the tail of -g, whose weights are those of 'cvar' at 1 - chance

The weights are the library's bounded least squares of the balance (optimize.lsq_linear), its rows the variables of x that no bound holds and the sum.
TIES WITH MORE THAN ONE ANSWER (more scenarios at the largest value than the variables can tell apart, or scenarios that are equal): fun has no one
derivative in each of them, and the weights of least size are taken, which share the gradient equally among equal scenarios; what all of them move together
with is right whatever the share. A value counts as the largest, or as 0, to a thousandth of 1 and its size.

REFUSED IN WORDS: where the weights do not balance (the solve did not settle, or ended on a corner of f), and a chance constraint whose tail ends on
scenarios with one value, where its own weights are not determined. `x` has no rule here.

CARE: once per node, output and set of shapes; the solve of the weights once in the guard and once in the backward. State: none. Unsafe memory operations: none."""
from std.math import ceil
from autograd.function_rule_kit import RULE_EQ, RULE_GE, RULE_GT, RULE_LT, RULE_NE, RuleCall, rule_mark
from autograd.function_rule_state import RuleStatement, stated_beside, stated_checked
from autograd.function_rule_steps import _spread
from checks.numerics import _nd_inf
from core.native_json_value import JsonDoc
from optimize.rule_arguments import rule_absent, rule_opened, rule_program_of
from optimize.rule_program_at import ProgramAt

comptime ROBUST_RULE = 22873
comptime _NEAR = Float32(0.001)
comptime _LEAST = Float32(0.001)
comptime _UNBALANCED = "the scenarios' gradients do not balance at the solution: the solve did not settle there, or it ended on a corner of the program"
comptime _TAIL_TIED = "the tail of the chance constraint ends on scenarios of one value, where its weights, and the gradient, are not determined"


def robust_find(name: String) -> Int:
    return ROBUST_RULE if name == "optimize.minimize_robust" else -1


def robust_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name != "optimize.minimize_robust":
        return String("")
    return String(". Its rule serves fun, in args and in the scenarios, with x held as the envelope theorem has it, where x0, the scenarios, args and the "
                  + "bounds are tensors; x itself has no rule, nor have the bounds")


def robust_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The solution, which the statement reads (its extents are those of x0)."""
    var start = call.array("x0")
    if call.output != 1 or start < 0:
        return
    outputs.append(0)
    dims.append(call.in_shapes[start].dims())


def _margin(mut s: RuleStatement, value: Int) raises -> Int:
    """A thousandth of 1 and the value's size."""
    return s.p.scale(s.p.add(s.p.abs(value), s.p.number(value, Float32(1))), _NEAR)


struct _Tail(Movable):
    """The weights of a conditional value at risk over `values` (S, 1), as they stand: `sure` those above the value at risk, `tied` 1 for the scenarios
    at it, `rest` (1, 1) what those share, and `cap` the most of one."""
    var sure: Int
    var tied: Int
    var rest: Int
    var cap: Float32

    def __init__(out self, mut s: RuleStatement, values: Int, count: Int, mass: Float64) raises:
        """`mass`: the scenarios the tail holds, (1 - level) S, not always a whole number."""
        var place = max(Int(ceil(mass - 1e-9)), 1)  # the value at risk is the place-th largest
        var risen = s.sorted(s.p.reshape(values, [1, count]))
        var at = s.p.narrow(risen, 1, count - place, 1)
        var near = _margin(s, at)
        var above = s.p.compare(RULE_GT, values, s.p.add(at, near))
        var below = s.p.compare(RULE_LT, values, s.p.sub(at, near))
        var one = s.p.full([count, 1], Float32(1))
        self.cap = Float32(1.0 / mass)
        self.tied = s.p.sub(s.p.sub(one, above), below)
        self.sure = s.p.scale(above, self.cap)
        self.rest = s.p.sub(s.p.full([1, 1], Float32(1)), s.p.sum(self.sure, [0]))


def robust_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """`fun` (module note); -1: no rule for these arguments."""
    var doc = JsonDoc()
    var root = rule_opened(call.arguments, doc)
    var scenarios = s.arg(String("scenarios"))
    if root < 0 or call.output != 1 or len(s.others) != 1 or scenarios < 0 or s.p.rank(scenarios) != 2:
        return -1
    var program = rule_program_of(doc, root, String("fun"))
    var bounded = rule_program_of(doc, root, String("constraint"))
    var ruled = bounded.byte_length() > 0
    if program.byte_length() == 0 or (not ruled and not rule_absent(doc, root, String("constraint"))):
        return -1
    var args = s.arg(String("args"))
    if (args < 0 and not rule_absent(doc, root, String("args"))) or s.wants(String("bounds_lower")) or s.wants(String("bounds_upper")):
        return -1
    var count = s.p.dim(scenarios, 0)
    var found = s.hold(s.others[0])
    var n = s.p.shapes[found].count()
    var points = s.p.join([_spread(s.p, s.p.reshape(found, [1, n]), [count, n]), scenarios], 1)
    var at = ProgramAt(s, program, points, args)
    if at.slopes.called.byte_length() > 0:
        return -1  # (a program that calls the library is asked one point at a time)
    var value = 0
    var slope = 0
    at.one(s, value, slope)
    var moving = at.moved(s, value, slope)
    var steep = s.p.narrow(slope, 1, 0, n)  # (S, n): df_s / dx
    # lambda: what is known of it, and which scenarios share the rest
    var measure = call.text("measure", "worst")
    var sure = s.p.full([count, 1], Float32(1.0 / Float64(count)))
    var tied = -1
    var rest = -1
    var cap = Float32(1)
    if measure == "cvar":
        var tail = _Tail(s, value, count, (1.0 - call.real("level", 0.9)) * Float64(count))
        sure = tail.sure
        tied = tail.tied
        rest = tail.rest
        cap = tail.cap
    elif measure == "worst":
        var most = s.p.largest(value, [0])
        var near = _margin(s, most)
        tied = s.p.compare(RULE_GE, value, s.p.sub(most, near))
        sure = s.p.full([count, 1], Float32(0))
        rest = s.p.full([1, 1], Float32(1))
    # the balance: a column an unknown weight, a row a variable of x and, for lambda, the sum
    var columns = List[Int]()  # (n, .) each
    var sums = List[Int]()     # (1, .)
    var tops = List[Int]()
    if tied >= 0:
        columns.append(s.p.transpose(s.p.mul(steep, tied)))
        sums.append(s.p.transpose(tied))
        tops.append(s.p.full([count], cap))
    var held_g = -1
    var chance = call.real("chance", 0.0)
    var tail_g = -1
    var moving_g = -1
    if ruled:
        var at_g = ProgramAt(s, bounded, points, args)
        if at_g.slopes.called.byte_length() > 0:
            return -1
        var g = 0
        var slope_g = 0
        at_g.one(s, g, slope_g)
        moving_g = at_g.moved(s, g, slope_g)
        var steep_g = s.p.narrow(slope_g, 1, 0, n)
        if chance > 0.0:
            var short = s.p.scale(g, Float32(-1))
            var tail = _Tail(s, short, count, chance * Float64(count))
            var ties = s.p.sum(tail.tied, [0])
            tail_g = s.p.add(tail.sure, s.p.mul(tail.tied, tail.rest))
            var risk = s.p.sum(s.p.mul(tail_g, short), [0])
            var near = _margin(s, risk)
            held_g = s.p.compare(RULE_GE, risk, s.p.scale(near, Float32(-1)))  # (1, 1): it holds the solution
            s.refuse(s.p.mul(held_g, s.p.compare(RULE_NE, ties, s.p.full([1, 1], Float32(1)))), String(_TAIL_TIED))
            var along = s.p.matmul(s.p.transpose(steep_g), tail_g)
            columns.append(s.p.mul(s.p.scale(along, Float32(-1)), held_g))
            sums.append(s.p.full([1, 1], Float32(0)))
            tops.append(s.p.full([1], _nd_inf()))
        else:
            var near = _margin(s, g)
            held_g = s.p.compare(RULE_LT, g, near)  # (S, 1)
            columns.append(s.p.transpose(s.p.scale(s.p.mul(steep_g, held_g), Float32(-1))))
            sums.append(s.p.full([1, count], Float32(0)))
            tops.append(s.p.full([count], _nd_inf()))
    var weights = sure
    var dual = -1
    # the rows of variables that a bound holds are 0: the bound's own multiplier balances them
    var free = s.p.full([n, 1], Float32(1))
    var side = s.p.reshape(found, [n, 1])
    for which in range(2):  # small-loop(the two bounds)
        var bound = s.arg(String("bounds_lower") if which == 0 else String("bounds_upper"))
        if bound >= 0:
            var still = s.hold(bound)
            var each = s.p.reshape(still, [s.p.shapes[bound].count(), 1])
            var gap = s.p.abs(s.p.sub(side, each))
            var near = _margin(s, side)
            free = s.p.mul(free, s.p.compare(RULE_GE, gap, near))
    var size = s.p.add(s.p.reshape(s.p.worst(s.p.abs(steep)), [1, 1]), s.p.full([1, 1], Float32(1)))
    var known = s.p.matmul(s.p.transpose(steep), sure)
    var right = s.p.div(s.p.mul(s.p.scale(known, Float32(-1)), free), size)
    var off = s.p.worst(s.p.abs(right))  # (the mean without a constraint: its own slope is what must be 0)
    if len(columns) > 0:
        var matrix = s.p.div(s.p.mul(s.p.join(columns, 1), free), size)
        if rest >= 0:
            matrix = s.p.join([matrix, s.p.join(sums, 1)], 0)
            right = s.p.join([right, rest], 0)
        var total = s.p.dim(matrix, 1)
        # (weights that the balance does not tell apart: a thousandth of each, squared, beside it makes the least ones the answer, and the matrix one of
        # full rank)
        var members = rule_mark(String("A"), 0) + ", " + rule_mark(String("b"), 1) + ", " + rule_mark(String("bounds_lower"), 2) + ", "
        members += rule_mark(String("bounds_upper"), 3) + ", \"method\": \"bvls\""
        var small = s.p.scale(s.p.pattern(total, RULE_EQ), _LEAST)
        var left = s.p.join([matrix, small], 0)
        var b = s.p.join([s.p.reshape(right, [s.p.dim(right, 0)]), s.p.full([total], Float32(0))], 0)
        var lows = s.p.full([total], Float32(0))
        var highs = s.p.join(tops, 0)
        var solved = s.p.call(String("optimize.lsq_linear"), [left, b, lows, highs], members, [total])
        var z = s.p.reshape(solved, [total, 1])
        off = s.p.worst(s.p.abs(s.p.sub(s.p.matmul(matrix, z), right)))
        var behind = 0
        if tied >= 0:
            weights = s.p.add(sure, s.p.mul(s.p.narrow(z, 0, 0, count), tied))
            behind = count
        if ruled:
            dual = s.p.narrow(z, 0, behind, total - behind)
            dual = s.p.mul(tail_g, s.p.mul(dual, held_g)) if chance > 0.0 else s.p.mul(dual, held_g)
    s.refuse(s.p.compare(RULE_GT, off, s.p.number(off, Float32(0.01))), String(_UNBALANCED))
    var held_weights = s.hold(weights)
    var made = s.p.sum(s.p.mul(held_weights, moving), [0])
    if ruled:
        var held_dual = s.hold(dual)
        made = s.p.sub(made, s.p.sum(s.p.mul(held_dual, moving_g), [0]))
    stated_checked(s, made, s.answer, "0.003")
    return stated_beside(s, s.shaped(made, call.out_shape))
