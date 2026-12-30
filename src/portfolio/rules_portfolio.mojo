# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""PORTFOLIOS AS THEIR OWN FORMULAS (lane w1106e, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4; beside the functions since
lane w1110d, answered by portfolio/rule_rows_portfolio.mojo), over autograd/function_rule_state.mojo.

  portfolio.min_variance, mean_variance,   the weights by the implicit rule of their optimality conditions at the weights answered: on
  max_sharpe                               the free assets the objective's gradient is a combination of the constraints, the others stand
                                           on their bound; one linear system of n + 1 (n + 2 with a target) unknowns. Then the shares
                                           of risk, the return, the variance, the volatility and the ratio by their formulas
  portfolio.risk_parity                    Sigma x = b / x, w = x / sum x: the same rule, no constraint

WHICH ASSETS ARE FREE. No tolerance: the solver's weights are near a bound, not on it, so asset i is taken for bound where the step its
own multiplier asks, w_i - r_i / H_ii, leaves the bounds (the projected Newton test: one of the slack and the multiplier is 0 at the
solution, and the larger tells which). The set is then CHECKED: where the conditions on it do not give the weights answered back to
0.002, the backward is refused in words.

REFUSED in words: batches of portfolios, a target the return passes. (The CVaR portfolios are a fit of their own.)

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GT, RULE_LT
from autograd.function_rule_parts import STUDIES_FIRST
from autograd.function_rule_state import RuleStatement, stated_beside
from autograd.function_rule_steps import _spread

comptime PORTFOLIOS_FIRST = STUDIES_FIRST

comptime _MOST_ASSETS = 2048


def portfolios_find(name: String) -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    var found = (name == "portfolio.min_variance" or name == "portfolio.mean_variance" or name == "portfolio.max_sharpe"
                 or name == "portfolio.risk_parity")
    return PORTFOLIOS_FIRST if found else -1


def portfolios_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if portfolios_find(name) < 0:
        return String("")
    return String(". Its rule serves one portfolio, in the covariance, the returns, the bounds and the risk budget")


def portfolios_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The other outputs of the call its statement reads, and their extents: the weights."""
    var cov = call.array("cov")
    if call.output != 0 and cov >= 0 and call.in_shapes[cov].ndim == 2:
        outputs = [0]
        dims = [[call.in_shapes[cov].d[0]]]


def _column_of(mut s: RuleStatement, call: RuleCall, name: String, n: Int, default: Float64) raises -> Int:
    """Argument `name`, one number for every asset or one for each, as (n, 1)."""
    var v = s.number_or(call, name, default)
    var count = s.p.shapes[v].count()
    if count != 1 and count != n:
        return -1
    return _spread(s.p, s.p.reshape(v, [count, 1]), [n, 1])


def portfolios_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here; an argument it does not move with
    (the returns, in the weights of least variance) has the gradient 0."""
    var made = _portfolio(call, s)
    return stated_beside(s, made) if made >= 0 else -1


def _portfolio(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var cov = s.arg(String("cov"))
    if (call.complex or cov < 0 or s.p.rank(cov) != 2 or s.p.dim(cov, 0) != s.p.dim(cov, 1)
            or s.p.dim(cov, 0) > _MOST_ASSETS):
        return -1
    var n = s.p.dim(cov, 0)
    var known = s.answer
    if call.output != 0:
        if len(s.others) != 1 or call.output == 2 or call.output == 3 or call.output == 4 or call.output > 8:
            return -1
        known = s.others[0]
    if s.p.shapes[known].count() != n:
        return -1
    known = s.p.reshape(known, [n, 1])
    var mu = s.arg(String("mu"))
    if mu >= 0:
        if s.p.shapes[mu].count() != n:
            return -1
        mu = s.p.reshape(mu, [n, 1])
    var w = _risk_parity(call, s, cov, known) if call.name.endswith(".risk_parity") else _program(call, s, cov, mu, known)
    if w < 0 or call.output == 0:
        return w
    var risk = s.p.mul(w, s.p.matmul(cov, w))
    var variance = s.p.sum(risk, [0])
    if call.output == 1:
        return s.p.div(risk, variance)
    if call.output == 6:
        return variance
    var volatility = s.p.sqrt(variance)
    if call.output == 7:
        return volatility
    if mu < 0:
        return -1
    var earned = s.p.sum(s.p.mul(mu, w), [0])
    if call.output == 5:
        return earned
    return s.p.div(s.p.sub(earned, s.p.reshape(s.constant(call.real("risk_free_rate", 0.0)), [1, 1])), volatility)


def _risk_parity(call: RuleCall, mut s: RuleStatement, cov: Int, known: Int) raises -> Int:
    var n = s.p.dim(cov, 0)
    var budget = _column_of(s, call, String("risk_budget"), n, 1.0 / Float64(n))
    if budget < 0:
        return -1
    var spent = s.p.sum(s.p.mul(known, s.p.matmul(cov, known)), [0])
    var x = s.hold(s.p.mul(known, s.p.sqrt(s.p.div(s.p.sum(budget, [0]), spent))))
    var rest = s.p.sub(s.p.div(budget, x), s.p.matmul(cov, x))
    var bend = s.p.mul(s.p.pattern(n, RULE_EQ), s.p.div(budget, s.p.mul(x, x)))
    var system = s.hold(s.p.add(cov, bend))
    var moved = s.p.add(x, s.call(String("linalg.solve"), [String("a"), String("b")], [system, rest], [n, 1]))
    return s.p.div(moved, s.p.sum(moved, [0]))


def _program(call: RuleCall, mut s: RuleStatement, cov: Int, mu: Int, known: Int) raises -> Int:
    var n = s.p.dim(cov, 0)
    var lower = _column_of(s, call, String("weight_bounds_lower"), n, 0.0)
    var upper = _column_of(s, call, String("weight_bounds_upper"), n, 1.0)
    if lower < 0 or upper < 0 or (mu < 0 and not call.name.endswith(".min_variance")):
        return -1
    var ones = s.p.full([1, n], Float32(1))
    var rows = ones
    var level = s.p.reshape(s.constant(call.real("budget", 1.0)), [1, 1])
    var slope: Int  # the objective's gradient at the weights, moving with the data alone
    var bend: Int   # and its second derivative there, held
    var pulled = s.p.matmul(cov, known)
    if call.name.endswith(".max_sharpe"):
        # minus the ratio, times its positive scale: R Sigma w - V m, R = m'w, V = w'Sigma w, m the returns over the riskless one
        var over = s.p.sub(mu, s.p.reshape(s.constant(call.real("risk_free_rate", 0.0)), [1, 1]))
        var gain = s.p.sum(s.p.mul(over, known), [0])
        var variance = s.p.sum(s.p.mul(known, pulled), [0])
        slope = s.p.sub(s.p.mul(gain, pulled), s.p.mul(variance, over))
        var first = s.p.matmul(pulled, s.p.transpose(over))
        bend = s.hold(s.p.sub(s.p.add(s.p.mul(gain, cov), first), s.p.scale(s.p.transpose(first), Float32(2))))
    else:
        slope = pulled
        bend = s.hold(cov)
        var target = s.arg(String("target_return"))
        if call.name.endswith(".mean_variance") and (target >= 0 or call.at("target_return") >= 0):
            var goal = s.p.reshape(s.number_or(call, String("target_return"), 0.0), [1, 1])
            rows = s.p.join([ones, s.p.transpose(mu)], 0)
            level = s.p.join([level, goal], 0)
            var earned = s.p.sum(s.p.mul(s.hold(mu), known), [0])
            s.refuse(s.formula(String("gt(abs(r-g),0.001*(abs(g)+0.001))"), [String("r"), String("g")], [earned, s.hold(goal)]),
                     String("the return passes its target, which then does not bind"))
        elif call.name.endswith(".mean_variance"):
            var averse = Float32(call.real("risk_aversion", 1.0))
            slope = s.p.sub(s.p.scale(pulled, averse), mu)
            bend = s.p.scale(bend, averse)
    var m = s.p.dim(rows, 0)
    # the constraints' multipliers, from the assets inside their bounds, each by its distance from them
    var room = s.hold(s.formula(String("D=where(lt(w-l,u-w),w-l,u-w); where(gt(D,0),D,0)"), [String("w"), String("l"), String("u")],
                                [known, lower, upper]))
    var held_rows = s.hold(rows)
    var held_slope = s.hold(slope)
    var weighted = s.p.mul(held_rows, s.p.transpose(room))
    var prices = s.hold(s.call(String("linalg.solve"), [String("a"), String("b")],
                               [s.p.matmul(weighted, s.p.transpose(held_rows)), s.p.matmul(weighted, held_slope)], [m, 1]))
    var left = s.p.sub(slope, s.p.matmul(s.p.transpose(rows), prices))
    var own = s.p.sum(s.p.mul(bend, s.p.pattern(n, RULE_EQ)), [1])
    var step = s.hold(s.p.sub(known, s.p.div(s.hold(left), s.p.abs(own))))
    var under = s.p.compare(RULE_LT, step, s.hold(lower))
    var above = s.p.compare(RULE_GT, step, s.hold(upper))
    var bound = s.hold(s.p.add(under, above))
    var free = s.p.sub(s.p.number(bound, Float32(1)), bound)
    var stand = s.p.add(s.p.mul(under, _finite(s, lower)), s.p.mul(above, _finite(s, upper)))
    var rest = s.p.sub(s.p.mul(bound, s.p.sub(stand, known)), s.p.mul(free, left))
    var short = s.p.sub(level, s.p.matmul(rows, known))
    var core = s.p.add(s.p.mul(free, bend), s.p.mul(s.p.pattern(n, RULE_EQ), bound))
    var side = s.p.scale(s.p.mul(free, s.p.transpose(held_rows)), Float32(-1))
    var system = s.hold(s.p.join([s.p.join([core, side], 1), s.p.pad(held_rows, 1, 0, m)], 0))
    var moved = s.call(String("linalg.solve"), [String("a"), String("b")], [system, s.p.join([rest, short], 0)], [n + m, 1])
    var change = s.p.narrow(moved, 0, 0, n)
    s.refuse(s.formula(String("gt(abs(d),0.002)"), [String("d")], [s.hold(change)]),
             String("the assets taken to stand on their bounds do not give these weights"))
    return s.p.add(known, change)


def _finite(mut s: RuleStatement, bound: Int) raises -> Int:
    """A bound where it is one: 0 in the place of an infinite one, which no asset stands on."""
    return s.formula(String("where(lt(abs(b),1e26),b,0)"), [String("b")], [bound])
