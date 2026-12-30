# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""PORTFOLIOS OF THE LEAST TAIL LOSS BY THEIR BINDING SCENARIOS (lane w1106g, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4;
beside the functions since lane w1110d, answered by portfolio/rule_rows_portfolio.mojo), over autograd/function_rule_state.mojo:
portfolio.min_cvar, cvar_efficient_return, cvar_efficient_risk, cvar_efficient_frontier: a linear program, solved once more by
linprog, whose vertex names its binding scenarios exactly, then the equations that hold there.

WHICH SCENARIOS BIND: linprog's exact record (lower_residual 0, a price that is not 0), as optimize.linprog's own rule
(optimize/rules_optima.mojo). REFUSED in words: a portfolio whose program has more solutions than one, or whose vertex is not the
weights answered to 0.01; an unbounded weight.

CARE: once per node, output and set of shapes; the loops are over a call's assets and a frontier's portfolios. State: none. Unsafe
memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_NE
from autograd.function_rule_parts import FITS_FIRST
from autograd.function_rule_state import RuleStatement, stated_beside
from autograd.function_rule_steps import _index
from autograd.function_rule_support import _solve

comptime CVAR_PORTFOLIOS = FITS_FIRST + 2

comptime _MOST_VALUES = 67108864
comptime _MOST_PROGRAM = 1024
comptime _FAR = 1e30


def cvar_find(name: String) -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    var found = (name == "portfolio.min_cvar" or name == "portfolio.cvar_efficient_return"
                 or name == "portfolio.cvar_efficient_risk" or name == "portfolio.cvar_efficient_frontier")
    return CVAR_PORTFOLIOS if found else -1


def cvar_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if cvar_find(name) < 0:
        return String("")
    return String(". Its rule serves the scenarios, the expected returns and the targets, for finite lower bounds and at most 1024 "
                  + "scenarios and assets together")


def cvar_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The other output the statement reads: the weights."""
    if call.output < 1 or call.output > 3:
        return
    var r = call.array("returns")
    if r < 0 or call.in_shapes[r].ndim != 2:
        return
    outputs = [0]
    if call.name.endswith("_frontier"):
        dims = [[call.out_shape.count(), call.in_shapes[r].d[1]]]
    else:
        dims = [[call.in_shapes[r].d[1]]]


def cvar_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    var r = s.arg(String("returns"))
    if call.complex or r < 0 or s.p.rank(r) != 2 or call.output > 3:
        return -1
    var t = s.p.dim(r, 0)
    var n = s.p.dim(r, 1)
    if t + n + 2 > _MOST_PROGRAM:
        return -1
    var mu = s.arg(String("mu"))
    if mu >= 0:
        if s.p.shapes[mu].count() != n:
            return -1
        mu = s.p.reshape(mu, [1, n])
    elif call.output == 1:
        return -1
    var many = 1
    var targets = -1
    var by_risk = call.name.endswith("_risk")
    if call.name.endswith("_frontier"):
        targets = s.arg(String("target_returns"))
        if targets < 0:
            var at = call.at("target_returns")
            if at < 0 or len(call.values[at].numbers) == 0:
                return -1
            var numbers = List[Int]()
            for k in range(len(call.values[at].numbers)):  # small-loop(the frontier's targets)
                numbers.append(s.constant(call.values[at].numbers[k]))
            targets = s.p.join(numbers, 0)
        targets = s.p.line(targets)
        many = s.p.dim(targets, 0)
        if many > 32:
            return -1
    elif not call.name.endswith(".min_cvar"):
        targets = s.p.reshape(s.number_or(call, String("target_cvar") if by_risk else String("target_return"), 0.0), [1])
    if targets >= 0 and mu < 0:
        return -1
    if call.output > 0 and len(s.others) != 1:
        return -1
    var known = s.p.reshape(s.answer if call.output == 0 else s.others[0], [many, n])
    var made = List[Int]()
    for k in range(many):  # driver-loop: over a frontier's portfolios, a program each
        var target = s.p.reshape(s.p.narrow(targets, 0, k, 1), [1, 1]) if targets >= 0 else -1
        var one = _vertex(call, s, r, mu, target, by_risk, s.p.narrow(known, 0, k, 1))
        if one < 0:
            return -1
        made.append(one)
    # (the returns do not move the weights of the least tail loss: the gradient 0)
    return stated_beside(s, s.p.reshape(s.p.join(made, 0), call.out_shape.dims()))


def _vertex(call: RuleCall, mut s: RuleStatement, r: Int, mu: Int, target: Int, by_risk: Bool, known: Int) raises -> Int:
    """The output asked for of one portfolio: z = (w - the lower bounds, a+, a-, u), all at least 0, a the value at risk and u_t the
    loss of scenario t beyond it; -r_t w - a - u_t <= 0, sum w = the budget."""
    var t = s.p.dim(r, 0)
    var n = s.p.dim(r, 1)
    var size = n + 2 + t
    var beta = call.real("beta", 0.95)
    var share = Float32(1.0 / ((1.0 - beta) * Float64(t)))
    var lower = List[Float64](length=n, fill=0.0)
    var upper = List[Float64](length=n, fill=1.0)
    var at = call.at("weight_bounds")
    if at >= 0:
        ref given = call.values[at].numbers
        if len(given) != 2 and len(given) != 2 * n:
            return -1
        for j in range(n):  # small-loop(the assets' bounds)
            lower[j] = given[0] if len(given) == 2 else given[2 * j]
            upper[j] = given[1] if len(given) == 2 else given[2 * j + 1]
    var low = List[Int]()
    var room = List[Int]()
    var tops = List[Int]()
    var unit = s.p.pattern(n, RULE_EQ)
    var held_low = 0.0
    for j in range(n):  # small-loop(as above)
        if not (abs(lower[j]) < _FAR):
            return -1
        held_low += lower[j]
        low.append(s.p.full([1, 1], Float32(lower[j])))
        if upper[j] < _FAR:
            tops.append(s.p.narrow(unit, 0, j, 1))
            room.append(s.p.full([1, 1], Float32(upper[j] - lower[j])))
    var floor = s.p.join(low, 0)  # (n, 1)
    # the rows of A_ub z <= b_ub, and the one equation
    var ones = s.p.full([t, 1], Float32(1))
    var less = s.p.scale(ones, Float32(-1))
    var beyond = s.p.scale(s.p.pattern(t, RULE_EQ), Float32(-1))
    var rows: List[Int] = [s.p.join([s.p.scale(r, Float32(-1)), less, ones, beyond], 1)]
    var sides: List[Int] = [s.p.matmul(r, floor)]
    if len(tops) > 0:
        rows.append(s.p.pad(s.p.join(tops, 0), 1, 0, t + 2))
        sides.append(s.p.join(room, 0))
    var extra = s.arg(String("A_ub"))
    if extra >= 0:
        var limit = s.arg(String("b_ub"))
        if limit < 0 or s.p.rank(extra) != 2 or s.p.dim(extra, 1) != n:
            return -1
        rows.append(s.p.pad(extra, 1, 0, t + 2))
        sides.append(s.p.sub(s.p.reshape(limit, [s.p.dim(extra, 0), 1]), s.p.matmul(extra, floor)))
    var tail = s.p.join([s.p.full([1, n], Float32(0)), s.p.full([1, 1], Float32(1)), s.p.full([1, 1], Float32(-1)), s.p.full([1, t], share)], 1)
    var cost = tail
    if target >= 0:
        if by_risk:
            cost = s.p.pad(s.p.scale(mu, Float32(-1)), 1, 0, t + 2)
            rows.append(tail)
            sides.append(target)
        else:
            rows.append(s.p.pad(s.p.scale(mu, Float32(-1)), 1, 0, t + 2))
            sides.append(s.p.sub(s.p.matmul(mu, floor), target))
    var budget = 0.0 if call.truth("market_neutral", False) else call.real("budget", 1.0)
    var equal = s.p.pad(s.p.full([1, n], Float32(1)), 1, 0, t + 2)
    var table = s.p.join(rows, 0)
    var limits = s.p.join(sides, 0)
    var count = s.p.dim(table, 0)
    var full = s.p.full([1], Float32(budget - held_low))
    if (size + count) * size > _MOST_VALUES:
        return -1
    var words = String("\"c\": {\"@input\": 0}, \"A_ub\": {\"@input\": 1}, \"b_ub\": {\"@input\": 2}, \"A_eq\": {\"@input\": 3}, ")
    words += "\"b_eq\": {\"@input\": 4}"
    var asked = s.p.call(String("optimize.linprog"), [s.hold(s.p.line(cost)), s.hold(table), s.hold(s.p.line(limits)), equal, full], words, [size])
    # linprog's record of its vertex (optimize/rules_optima.mojo): a variable at 0 exactly, a row with a price
    var at_zero = s.p.line(s.p.output(asked, 10, [size]))
    var price = s.p.line(s.p.output(asked, 8, [count]))
    var on = s.p.join([s.p.compare(RULE_EQ, at_zero, s.p.number(at_zero, Float32(0))),
                       s.p.compare(RULE_NE, price, s.p.number(price, Float32(0))), s.p.full([1], Float32(1))], 0)
    var met = s.total(on)
    s.refuse(s.p.compare(RULE_NE, met, s.p.number(met, Float32(size))),
             String("the least tail loss is met by more portfolios than one, or by one that more scenarios than needed bind"))
    var places = s.hold(s.p.narrow(s.places(s.p.reshape(on, [1, size + count + 1]), True), 1, 0, size))
    var every = s.p.join([s.p.pattern(size, RULE_EQ), table, equal], 0)
    var right = s.p.join([s.p.full([size, 1], Float32(0)), limits, s.p.reshape(full, [1, 1])], 0)
    var line = s.p.line(places)
    var z = _solve(s, _index(s.p, every, [line], [size]), _index(s.p, right, [line], [size]))
    var w = s.p.add(s.p.narrow(z, 0, 0, n), floor)
    s.refuse(s.formula(String("gt(abs(a-b),0.01)"), [String("a"), String("b")], [s.hold(s.p.line(w)), s.p.line(known)]),
             String("the program's vertex is not the weights answered: more portfolios than one have the least tail loss"))
    if call.output == 0:
        return s.p.transpose(w)
    if call.output == 1:
        return s.p.matmul(mu, w)
    if call.output == 2:
        return s.p.matmul(tail, z)
    var losses = s.p.scale(s.p.transpose(s.p.matmul(r, w)), Float32(-1))  # (1, t)
    var level = beta * Float64(t) - 1e-6  # (portfolio/cvar_body.mojo PF_VAR_RANK_TOL_BITS: 0.55 of 100 is the 55th, not the 56th)
    var rank = Int(level)
    if Float64(rank) < level:
        rank += 1
    if rank < 1 or rank > t:
        return -1
    return s.p.narrow(s.sorted(losses), 1, rank - 1, 1)
