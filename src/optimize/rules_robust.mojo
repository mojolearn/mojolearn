# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF optimize.minimize_robust (22873), of `fun` and of `x`, in the scenarios, in args and in the bounds.

`fun`, by the envelope theorem (Danskin; Rockafellar and Uryasev for the tail): at the solution x* the value moves with the data as the Lagrangian does
with x* held,

    d fun = sum_s lambda_s d f(x*, u_s, args) - sum_s mu_s d g(x*, u_s, args) + sum_j nu_j d bound_j

  'expectation'  lambda_s = 1 / S: the mean of the scenarios' gradients
  'worst'        lambda on the scenarios whose value is the largest, adding up to 1: one such scenario: its own gradient. SEVERAL: the weights with which
                 their gradients in x balance, sum lambda_s df_s/dx = 0
  'cvar'         lambda_s = c = 1 / ((1 - level) S) above the value at risk t, 0 below it, and at it the weights in [0, c] that balance and bring the sum to 1
  constraint     mu_s >= 0 on the scenarios where g is 0; with a chance, one mu on the tail of -g, whose weights are those of 'cvar' at 1 - chance
  a bound        nu_j, what is left of the slopes in an x_j that a bound holds: not below 0 at a lower bound, not above 0 at an upper one

The weights are the library's bounded least squares of the balance (optimize.lsq_linear), its rows the variables of x that no bound holds and the sum.

`x`, by the implicit function theorem (autograd/function_rule_implicit.mojo, whose solve and whose test of a system are called) on the conditions that hold at
the solution, with the scenarios that tie, the constraints that hold x and the bounds as they stand there (so the solution is one of this system, whatever made it). The unknowns w = (x, lambda of the scenarios that
tie, t, mu), the conditions F(w, data) = 0:

    x_j                   sum_s lambda_s df_s/dx_j - sum_s mu_s dg_s/dx_j = 0, or x_j = its bound
    a scenario that ties  f_s = t, and sum lambda_s = 1            one that does not: its lambda stands
    a g that holds x      g_s = 0 (with a chance: the tail's sum)  one that does not: its mu is 0

so x moves by the first rows of -(dF/dw)^-1 dF. The second derivatives are the program's own (`ProgramAt.bent`): one derived program, asked a direction a variable.

WHICH VALUES TIE, WHICH CONSTRAINTS AND BOUNDS HOLD (`_near`). SLSQP stops where sum_s lambda_s (t - f_s), the multipliers times what is left of each row, is
below tol, and a value is its float32 rounding and that of x away from the exact one. With r the sum of the two, a row whose gap is more than m has a
multiplier below r / m, and one whose gap is less is an error of m in the value: the two are of one size, as shares of the value's own size z, at m = sqrt(r z),
the distance that finds the rows that hold near a solution (Facchinei, Fischer and Kanzow, On the accurate identification of active constraints, 1998).
No constant of it is chosen: tol is the call's, and the rounding is the last place of each value and of each x_j times its slope.

TIES WITH MORE THAN ONE ANSWER (more scenarios at the largest value than the variables can tell apart, or scenarios that are equal): fun has no one
derivative in each of them, and the weights of least size are taken, which share the gradient equally among equal scenarios; what all of them move together
with is right whatever the share. The same operations in the same order decide it on every column. x has no derivative there, and is refused.

MORE THAN 256 SCENARIOS (lane w1432; `_bearing`): the weights are found among the 256 whose value of f is largest and the 256 whose g is least, as the solve's
own rows were; the mean of 'expectation' is that of all.
A TAIL OF MORE (`_Head`): the 256 are those about the value at risk, in the order of their values, and every scenario above them has the weight 1 / mass. The tail of
a chance constraint is taken whole: its scenarios have one weight together.

REFUSED IN WORDS: where the weights do not balance (the solve did not settle, or ended on a corner of f), and a chance constraint whose tail ends on
scenarios with one value, where its own weights are not determined; of x, where the conditions do not determine it, or a scenario, a constraint or a bound is
met and does not press (x moves one way and not the other).

CARE: once per node, output and set of shapes; the solve of the weights once in the guard and once in the backward. State: none. Unsafe memory operations: none."""
from std.math import ceil
from std.memory import ArcPointer
from autograd.function_rule_implicit import implicit_finite, implicit_scaled, implicit_solve, implicit_unsolved
from autograd.function_rule_kit import RULE_EPS, RULE_EQ, RULE_GE, RULE_GT, RULE_LE, RULE_LT, RULE_NE, RuleCall, rule_mark
from autograd.function_rule_state import RuleStatement, stated_checked
from autograd.function_rule_steps import _index, _spread
from checks.numerics import _nd_inf, identical_sqrt
from core.native_json_value import JsonDoc
from optimize.rule_arguments import rule_absent, rule_opened, rule_program_of
from optimize.program_slopes import program_at_rows
from optimize.rule_program_at import ProgramAt

comptime ROBUST_RULE = 22873
#: what stands beside the balance, times each weight: the square root of float32's spacing. Its square, which is what it adds to the normal equations, is one
#: unit in the last place of 1: it moves a weight the balance determines by no more than rounding does, and makes the least ones of those it does not
comptime _LEAST = Float32(3.4526698e-4)
#: the balance, in shares of the largest slope, that a gradient is still given for: a hundredth, ten times what a solve to the default tol leaves
#: (a value within tol of the least has a slope of sqrt(2 tol H), 1.4e-3 at 1e-6)
comptime _BALANCED = Float32(0.01)
#: the scenarios of f, and of g, that the weights are found among where there are more: as many as a solve has rows (optimize/robust_program.mojo ROBUST_MOST)
comptime _BEARING = 256
#: the order of the largest matrix whose numbers a 32-bit whole number counts: 46340 squared is below 2^31
comptime _MOST_UNKNOWNS = 46340
comptime _CROWDED = "more than 256 scenarios tie at the solution, and the weights that balance their gradients are not found among so many"
comptime _UNBALANCED = "the scenarios' gradients do not balance at the solution: the solve did not settle there, or it ended on a corner of the program"
comptime _TAIL_TIED = "the tail of the chance constraint ends on scenarios of one value, where its weights, and the gradient, are not determined"
comptime _UNPRESSED = "a scenario, a constraint or a bound is met at the solution and does not press it there, so x moves one way and not the other"
comptime _UNDETERMINED = "the conditions at the solution do not determine x: several scenarios are equal there, or the program is flat in a direction"


def robust_find(name: String) -> Int:
    return ROBUST_RULE if name == "optimize.minimize_robust" else -1


def robust_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name != "optimize.minimize_robust":
        return String("")
    return String(". Its rule serves fun and x, in args, in the scenarios and in the bounds, where x0, the scenarios, args and the bounds are tensors; x for "
                  + "at most 45000 variables (its system is a matrix of their order), where the scenarios that tie and the constraints that hold x determine it")


def robust_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """Of `fun`: the solution, which the statement reads (its extents are those of x0)."""
    var start = call.array("x0")
    if call.output != 1 or start < 0:
        return
    outputs.append(0)
    dims.append(call.in_shapes[start].dims())


def _near(mut s: RuleStatement, values: Int, steep: Int, side: Int, tol: Float32, about: Int) raises -> Int:
    """How far from `about` (k, 1) a value may lie and be it (module note WHICH VALUES TIE), for the `values` (S, 1) with the slopes `steep` (S, n) at x =
    `side` (n, 1)."""
    var moved = s.p.matmul(s.p.abs(steep), s.p.abs(side))
    var most = s.p.reshape(s.p.worst(s.p.add(s.p.abs(values), moved)), [1, 1])
    var left = s.p.add(s.p.scale(most, RULE_EPS), s.p.full([1, 1], tol))
    var size = s.p.add(s.p.abs(about), s.p.number(about, Float32(1)))
    return s.p.sqrt(s.p.mul(size, left))


struct _Tail(Movable):
    """The weights of a conditional value at risk over `values` (S, 1), as they stand: `sure` those above the value at risk, `tied` 1 for the scenarios
    at it, `rest` (1, 1) what those share, and `cap` the most of one."""
    var sure: Int
    var tied: Int
    var rest: Int
    var cap: Float32

    def __init__(out self, mut s: RuleStatement, values: Int, steep: Int, side: Int, tol: Float32, count: Int, mass: Float64, head: Int) raises:
        """`mass`: the scenarios the tail holds, (1 - level) S, not always a whole number; `head` of them lie above all of `values`."""
        var place = robust_place(mass) - head  # the value at risk is the place-th largest
        var risen = s.sorted(s.p.reshape(values, [1, count]))
        var at = s.p.narrow(risen, 1, count - place, 1)
        var near = _near(s, values, steep, side, tol, at)
        var above = s.p.compare(RULE_GT, values, s.p.add(at, near))
        var below = s.p.compare(RULE_LT, values, s.p.sub(at, near))
        var one = s.p.full([count, 1], Float32(1))
        self.cap = Float32(1.0 / mass)
        self.tied = s.p.sub(s.p.sub(one, above), below)
        self.sure = s.p.scale(above, self.cap)
        self.rest = s.p.sub(s.p.full([1, 1], Float32(1.0 - Float64(head) / mass)), s.p.sum(self.sure, [0]))


def robust_place(mass: Float64) -> Int:
    """Which value, counted from the largest, is the value at risk of a tail of `mass` scenarios (as optimize/robust_sets.mojo's, whose launches this rule's
    library does not link)."""
    return max(Int(ceil(mass - 1e-9)), 1)


struct _Bounds(Movable):
    """The bounds of x as they stand: 1 for a variable on the lower (`low`) or on the upper one (`high`), (n, 1) each, and how far that bound moves from
    there, `low_step` and `high_step`, 0 where it holds nothing."""
    var low: Int
    var high: Int
    var low_step: Int
    var high_step: Int
    var given: Bool

    def __init__(out self, mut s: RuleStatement, side: Int, n: Int, share: Float32) raises:
        var none = s.p.full([n, 1], Float32(0))
        var one = s.p.full([n, 1], Float32(1))
        self.low = none
        self.high = none
        self.low_step = none
        self.high_step = none
        self.given = False
        var near = s.p.scale(s.p.add(s.p.abs(side), one), share)
        for which in range(2):  # small-loop(the two bounds)
            var bound = s.arg(String("bounds_lower") if which == 0 else String("bounds_upper"))
            if bound < 0:
                continue
            self.given = True
            var each = s.p.reshape(bound, [s.p.shapes[bound].count(), 1])
            var still = s.hold(each)
            var here = s.p.mul(s.p.compare(RULE_LE, s.p.abs(s.p.sub(side, still)), near), one)
            # (an infinite bound holds nothing, and its step, inf - inf, is no number: 0 is taken)
            var step = s.p.pick(here, s.p.sub(each, still), none)
            if which == 0:
                self.low = here
                self.low_step = step
            else:
                self.high = here
                self.high_step = step


@fieldwise_init
struct _Side(Copyable, Movable):
    """One program over the scenarios at the solution: its `value` (S, 1), the same as it moves, its slopes in x `steep` (S, n), `on` 1 for the scenarios
    that tie (of f) or that hold x (of g; (1, 1) with a chance), -1 where the measure has none, and each scenario's weight (S, 1), which stands."""
    var value: Int
    var moving: Int
    var steep: Int
    var on: Int
    var weights: Int


def _bearing(mut s: RuleStatement, at: ProgramAt, count: Int, sign: Float32) raises -> Int:
    """The places (1, count) of the program's values, times `sign`, the largest first. Which ones they are is constant between ties."""
    var value = s.p.scale(program_at_rows(s.p, at.program, at.held, 1), sign)
    var order = s.places(s.p.reshape(value, [1, count]), True)
    return order


def _taken_rows(mut s: RuleStatement, points: Int, order: Int, first: Int, count: Int) raises -> Int:
    """The rows of `points` at the places `first` .. `first` + `count` - 1 of `order`."""
    var places = s.p.reshape(s.p.narrow(order, 1, first, count), [count])
    return _index(s.p, points, [places], [count])


struct _Head(Movable):
    """The scenarios of a tail that lie above the ones its weights are found among (module note A TAIL OF MORE): each has the whole weight 1 / mass."""
    var at: List[ArcPointer[ProgramAt]]  # none, or the program at them
    var weights: Int                     # (h, 1)
    var moving: Int                      # their values, and their slopes in x, (h, n)
    var steep: Int

    def __init__(out self):
        self.at = List[ArcPointer[ProgramAt]]()
        self.weights = -1
        self.moving = -1
        self.steep = -1

    def begin(mut self, mut s: RuleStatement, program: String, points: Int, args: Int, count: Int, n: Int, mass: Float64) raises:
        self.at.append(ArcPointer(ProgramAt(s, program, points, args)))
        var value = 0
        var slope = 0
        self.at[0][].one(s, value, slope)
        self.moving = self.at[0][].moved(s, value, slope)
        self.steep = s.p.narrow(slope, 1, 0, n)
        self.weights = s.p.full([count, 1], Float32(1.0 / mass))

    def pushed(self, mut s: RuleStatement, push: Int) raises -> Int:
        """`push` (n, 1) with their weighed slopes."""
        if len(self.at) == 0:
            return push
        return s.p.add(push, s.p.matmul(s.p.transpose(self.steep), self.weights))


def robust_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """`fun` or `x` (module note); -1: no rule for these arguments."""
    var doc = JsonDoc()
    var root = rule_opened(call.arguments, doc)
    var of_x = call.output == 0
    var scenarios = s.arg(String("scenarios"))
    if root < 0 or call.output > 1 or (not of_x and len(s.others) != 1) or scenarios < 0 or s.p.rank(scenarios) != 2:
        return -1
    var program = rule_program_of(doc, root, String("fun"))
    var bounded = rule_program_of(doc, root, String("constraint"))
    var ruled = bounded.byte_length() > 0
    if program.byte_length() == 0 or (not ruled and not rule_absent(doc, root, String("constraint"))):
        return -1
    var args = s.arg(String("args"))
    var loose: List[String] = [String("args"), String("bounds_lower"), String("bounds_upper")]
    for k in range(len(loose)):  # small-loop(the arrays that may be left out)
        if s.arg(loose[k]) < 0 and not rule_absent(doc, root, loose[k]):
            return -1  # (given as plain numbers, which a statement does not read)
    var count = s.p.dim(scenarios, 0)
    var found = s.hold(s.answer if of_x else s.others[0])
    var n = s.p.shapes[found].count()
    var tol = Float32(call.real("tol", 1e-06))
    var share = identical_sqrt(tol + RULE_EPS)  # (`_near` of a number of size 1)
    var side = s.p.reshape(found, [n, 1])
    var points = s.p.join([_spread(s.p, s.p.reshape(found, [1, n]), [count, n]), scenarios], 1)
    var at = ProgramAt(s, program, points, args)
    if at.slopes.called.byte_length() > 0:
        return -1  # (a program that calls the library is asked one point at a time)
    var every = count  # all scenarios; `count`, from here on, the ones f's weights are found among
    var measure = call.text("measure", "worst")
    var mass = (1.0 - call.real("level", 0.9)) * Float64(every)
    var head = _Head()
    var ahead = 0  # the scenarios above those f's weights are found among
    if every > _BEARING and measure != "expectation":
        count = _BEARING
        if measure == "cvar":
            ahead = min(max(robust_place(mass) - _BEARING // 2, 0), every - _BEARING)
        var order = _bearing(s, at, every, Float32(1))
        if ahead > 0:
            head.begin(s, program, _taken_rows(s, points, order, 0, ahead), args, ahead, n, mass)
        at = ProgramAt(s, program, _taken_rows(s, points, order, ahead, count), args)
    var value = 0
    var slope = 0
    at.one(s, value, slope)
    var moving = at.moved(s, value, slope)
    var steep = s.p.narrow(slope, 1, 0, n)  # (S, n): df_s / dx
    # lambda: what is known of it, and which scenarios share the rest
    var sure = s.p.full([count, 1], Float32(1.0 / Float64(count)))
    var tied = -1
    var rest = -1
    var cap = Float32(1)
    if measure == "cvar":
        var tail = _Tail(s, value, steep, side, tol, count, mass, ahead)
        sure = tail.sure
        tied = tail.tied
        rest = tail.rest
        cap = tail.cap
    elif measure == "worst":
        var most = s.p.largest(value, [0])
        var near = _near(s, value, steep, side, tol, most)
        tied = s.p.compare(RULE_GE, value, s.p.sub(most, near))
        sure = s.p.full([count, 1], Float32(0))
        rest = s.p.full([1, 1], Float32(1))
    if ahead + count < every:
        s.refuse(s.p.narrow(tied, 0, count - 1, 1), String(_CROWDED))  # (they stand in order: the last one ties only where more may)
    if ahead > 0:
        s.refuse(s.p.narrow(tied, 0, 0, 1), String(_CROWDED))
    # the balance: a column an unknown weight, a row a variable of x and, for lambda, the sum
    var columns = List[Int]()  # (n, .) each
    var sums = List[Int]()     # (1, .)
    var tops = List[Int]()
    if tied >= 0:
        columns.append(s.p.transpose(s.p.mul(steep, tied)))
        sums.append(s.p.transpose(tied))
        tops.append(s.p.full([count], cap))
    var chance = call.real("chance", 0.0)
    var tail_g = -1
    var g_side = _Side(-1, -1, -1, -1, -1)
    var at_g = List[ArcPointer[ProgramAt]]()
    if ruled:
        at_g.append(ArcPointer(ProgramAt(s, bounded, points, args)))
        if at_g[0][].slopes.called.byte_length() > 0:
            return -1
        var held_g = every
        if every > _BEARING:
            held_g = _BEARING
            if chance > 0.0:  # (the whole tail, and as many below it as say where it ends: they have one weight together)
                held_g = min(every, max(_BEARING, robust_place(chance * Float64(every)) + _BEARING // 2))
            var least = _bearing(s, at_g[0][], every, Float32(-1))
            at_g[0] = ArcPointer(ProgramAt(s, bounded, _taken_rows(s, points, least, 0, held_g), args))
        var g = 0
        var slope_g = 0
        at_g[0][].one(s, g, slope_g)
        g_side.value = g
        g_side.moving = at_g[0][].moved(s, g, slope_g)
        g_side.steep = s.p.narrow(slope_g, 1, 0, n)
        if chance > 0.0:
            var short = s.p.scale(g, Float32(-1))
            var tail = _Tail(s, short, g_side.steep, side, tol, held_g, chance * Float64(every), 0)
            var ties = s.p.sum(tail.tied, [0])
            tail_g = s.p.add(tail.sure, s.p.mul(tail.tied, tail.rest))
            var risk = s.p.sum(s.p.mul(tail_g, short), [0])
            var near = _near(s, short, g_side.steep, side, tol, risk)
            g_side.on = s.p.compare(RULE_GE, risk, s.p.scale(near, Float32(-1)))  # (1, 1): it holds the solution
            s.refuse(s.p.mul(g_side.on, s.p.compare(RULE_NE, ties, s.p.full([1, 1], Float32(1)))), String(_TAIL_TIED))
            var along = s.p.matmul(s.p.transpose(g_side.steep), tail_g)
            columns.append(s.p.mul(s.p.scale(along, Float32(-1)), g_side.on))
            sums.append(s.p.full([1, 1], Float32(0)))
            tops.append(s.p.full([1], _nd_inf()))
        else:
            # (g is held against 0: what is left of it is measured by the numbers it is made of)
            var near = _near(s, g, g_side.steep, side, tol, s.p.full([1, 1], Float32(0)))
            g_side.on = s.p.compare(RULE_LT, g, near)  # (S, 1)
            columns.append(s.p.transpose(s.p.scale(s.p.mul(g_side.steep, g_side.on), Float32(-1))))
            sums.append(s.p.full([1, held_g], Float32(0)))
            tops.append(s.p.full([held_g], _nd_inf()))
            if held_g < every:
                s.refuse(s.p.compare(RULE_GE, s.p.sum(g_side.on, [0]), s.p.full([1, 1], Float32(held_g))), String(_CROWDED))
    var weights = sure
    var dual = -1
    # the rows of variables that a bound holds are 0: the bound's own multiplier balances them
    var bounds = _Bounds(s, side, n, share)
    var nothing = s.p.full([1, 1], Float32(0))
    var on_bound = s.p.compare(RULE_GT, s.p.add(bounds.low, bounds.high), nothing)
    var free = s.p.sub(s.p.full([n, 1], Float32(1)), on_bound)
    var size = s.p.add(s.p.reshape(s.p.worst(s.p.abs(steep)), [1, 1]), s.p.full([1, 1], Float32(1)))
    var known = head.pushed(s, s.p.matmul(s.p.transpose(steep), sure))
    var right = s.p.div(s.p.mul(s.p.scale(known, Float32(-1)), free), size)
    var off = s.p.worst(s.p.abs(right))  # (the mean without a constraint: its own slope is what must be 0)
    if len(columns) > 0:
        var matrix = s.p.div(s.p.mul(s.p.join(columns, 1), free), size)
        if rest >= 0:
            matrix = s.p.join([matrix, s.p.join(sums, 1)], 0)
            right = s.p.join([right, rest], 0)
        var total = s.p.dim(matrix, 1)
        # (_LEAST beside it: the least of the weights that the balance does not tell apart, and a matrix of full rank)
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
            dual = s.hold(s.p.mul(s.p.narrow(z, 0, behind, total - behind), g_side.on))  # mu: (1, 1) with a chance, else (S, 1)
            g_side.weights = s.hold(s.p.mul(tail_g, dual)) if chance > 0.0 else dual
    var f_side = _Side(value, moving, steep, tied, s.hold(weights))
    var push = head.pushed(s, s.p.matmul(s.p.transpose(steep), f_side.weights))  # (n, 1): the Lagrangian's slopes in x
    if ruled:
        push = s.p.sub(push, s.p.matmul(s.p.transpose(g_side.steep), g_side.weights))
    push = s.hold(push)
    var drift = s.p.compare(RULE_GT, off, s.p.number(off, _BALANCED))
    if bounds.given:
        # (a lower bound holds x against a slope above 0, an upper one against one below: the other way the solve had further to go)
        var away = s.p.div(s.p.mul(s.p.sub(bounds.high, bounds.low), push), size)
        drift = s.p.add(drift, s.p.worst(s.p.compare(RULE_GT, away, s.p.full([1, 1], _BALANCED))))
    s.refuse(drift, String(_UNBALANCED))
    if of_x:
        var moved = _solution(s, at, head, f_side, at_g, g_side, tail_g, dual, bounds, on_bound, side, push, size, cap, share)
        return moved if moved < 0 else s.shaped(moved, call.out_shape)
    var made = s.p.sum(s.p.mul(f_side.weights, moving), [0])
    if ahead > 0:
        made = s.p.add(made, s.p.sum(s.p.mul(head.weights, head.moving), [0]))
    if ruled:
        made = s.p.sub(made, s.p.sum(s.p.mul(g_side.weights, g_side.moving), [0]))
    if bounds.given:
        var up = s.p.mul(s.p.compare(RULE_GT, push, nothing), push)
        var by_low = s.p.mul(s.hold(up), bounds.low_step)
        var by_high = s.p.mul(s.hold(s.p.sub(push, up)), bounds.high_step)
        made = s.p.add(made, s.p.sum(s.p.add(by_low, by_high), [0]))
    stated_checked(s, made, s.answer, "0.003")
    return s.shaped(made, call.out_shape)  # (every argument but the start is among its steps, an infinite bound with a step of 0)


def _solution(mut s: RuleStatement, at: ProgramAt, head: _Head, f: _Side, at_g: List[ArcPointer[ProgramAt]], g: _Side, tail_g: Int, dual: Int, bounds: _Bounds,
              on_bound: Int, side: Int, push: Int, size: Int, cap: Float32, share: Float32) raises -> Int:
    """x as it moves, (n, 1) (module note); -1: too many unknowns."""
    var n = s.p.dim(side, 0)
    var count = s.p.dim(f.value, 0)
    var ties = f.on >= 0
    var priced = s.p.dim(g.on, 0) if len(at_g) > 0 else 0
    var total = n + (count + 1 if ties else 0) + priced
    if total > _MOST_UNKNOWNS:
        return -1
    var one = s.p.full([1, 1], Float32(1))
    var free = s.p.sub(s.p.full([n, 1], Float32(1)), on_bound)
    var curve = 0
    var turned = 0
    at.bent(s, f.weights, n, curve, turned)
    if len(head.at) > 0:
        var curve_h = 0
        var turned_h = 0
        head.at[0][].bent(s, head.weights, n, curve_h, turned_h)
        curve = s.p.add(curve, curve_h)
        turned = s.p.add(turned, turned_h)
    var own = -1  # the slopes of what holds x, (priced, n)
    if priced > 0:
        var curve_g = 0
        var turned_g = 0
        at_g[0][].bent(s, g.weights, n, curve_g, turned_g)
        curve = s.p.sub(curve, curve_g)
        turned = s.p.sub(turned, turned_g)
        own = s.p.mul(s.p.matmul(s.p.transpose(tail_g), g.steep) if tail_g >= 0 else g.steep, g.on)
    var rows = List[Int]()   # dF/dw, a block of rows each
    var moves = List[Int]()  # F as the data move it, (., 1) each: 0 here
    # x
    var line = List[Int]()
    line.append(s.p.add(s.p.mul(curve, free), s.p.mul(s.p.pattern(n, RULE_EQ), on_bound)))
    if ties:
        line.append(s.p.mul(s.p.transpose(s.p.mul(f.steep, f.on)), free))
        line.append(s.p.full([n, 1], Float32(0)))
    if priced > 0:
        line.append(s.p.mul(s.p.scale(s.p.transpose(own), Float32(-1)), free))
    rows.append(s.p.join(line, 1))
    var upper_alone = s.p.mul(bounds.high_step, s.p.sub(one, bounds.low))  # (two bounds that are one number: the lower one is followed)
    moves.append(s.p.sub(s.p.mul(free, turned), s.p.add(bounds.low_step, upper_alone)))
    if ties:
        # the scenarios' values, then the sum of their weights
        line = List[Int]()
        line.append(s.p.mul(f.steep, f.on))
        line.append(s.p.mul(s.p.pattern(count, RULE_EQ), s.p.sub(one, f.on)))
        line.append(s.p.scale(f.on, Float32(-1)))
        if priced > 0:
            line.append(s.p.full([count, priced], Float32(0)))
        rows.append(s.p.join(line, 1))
        moves.append(s.p.mul(f.on, s.p.sub(f.moving, s.hold(f.value))))
        line = List[Int]()
        line.append(s.p.full([1, n], Float32(0)))
        line.append(s.p.transpose(f.on))
        line.append(s.p.full([1, 1 + priced], Float32(0)))
        rows.append(s.p.join(line, 1))
        moves.append(s.p.full([1, 1], Float32(0)))
    if priced > 0:
        line = List[Int]()
        line.append(own)
        if ties:
            line.append(s.p.full([priced, count + 1], Float32(0)))
        line.append(s.p.mul(s.p.pattern(priced, RULE_EQ), s.p.sub(one, g.on)))
        rows.append(s.p.join(line, 1))
        var step = s.p.sub(g.moving, s.hold(g.value))
        if tail_g >= 0:
            step = s.p.matmul(s.p.transpose(s.hold(tail_g)), step)
        moves.append(s.p.mul(g.on, step))
    var system = s.hold(s.p.join(rows, 0))
    var lost = 0
    if s.side == 1:
        system = implicit_finite(s.p, system, lost)
    var root = 0
    var even = implicit_scaled(s, system, total, root)
    if s.side == 1:
        # (a system that cannot be solved is refused in words, and the guard's own solve is given the identity: no factorization raises on it)
        var unsolved = s.p.add(implicit_unsolved(s.p, even, total, total), s.p.worst(lost))
        s.refuse(unsolved, String(_UNDETERMINED))
        even = s.p.pick(s.p.reshape(unsolved, [1, 1]), s.p.pattern(total, RULE_EQ), even)
        var least = s.p.scale(size, share)
        var apart = s.p.sub(one, s.p.mul(bounds.low, bounds.high))
        var slack = s.p.worst(s.p.mul(s.p.mul(on_bound, apart), s.p.compare(RULE_LE, s.p.abs(push), least)))
        if ties:
            # (one scenario alone has all of its weight: with others beside it, one at 0 or at the most is on the edge of not being there)
            var crowded = s.p.compare(RULE_GT, s.p.sum(f.on, [0]), s.p.full([1, 1], Float32(1.5)))
            var bare = s.p.compare(RULE_LE, f.weights, s.p.full([1, 1], share * cap))
            var full = s.p.compare(RULE_GE, f.weights, s.p.full([1, 1], (Float32(1) - share) * cap))
            slack = s.p.add(slack, s.p.worst(s.p.mul(s.p.mul(f.on, s.p.add(bare, full)), crowded)))
        if priced > 0:
            var price = s.p.scale(s.p.add(s.p.reshape(s.p.worst(dual), [1, 1]), one), share)
            slack = s.p.add(slack, s.p.worst(s.p.mul(g.on, s.p.compare(RULE_LE, dual, price))))
        s.refuse(slack, String(_UNPRESSED))
    var solved = implicit_solve(s.p, even, s.p.div(s.p.join(moves, 0), root), total, 1)
    return s.p.sub(side, s.p.narrow(s.p.div(solved, root), 0, 0, n))
