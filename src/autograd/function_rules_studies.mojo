# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""PORTFOLIOS, DRUG STUDIES AND MARKER GENES AS THEIR OWN FORMULAS (lane w1106e, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (d),
T4), over autograd/function_rule_state.mojo.

  portfolio.min_variance, mean_variance,   the weights by the implicit rule of their optimality conditions at the weights answered: on
  max_sharpe                               the free assets the objective's gradient is a combination of the constraints, the others stand
                                           on their bound; one linear system of n + 1 (n + 2 with a target) unknowns. Then the shares
                                           of risk, the return, the variance, the volatility and the ratio by their formulas
  portfolio.risk_parity                    Sigma x = b / x, w = x / sum x: the same rule, no constraint
  pharmadev.nca                            every parameter by its definition, the samples it is made of (the peak, the last measurable
                                           one, the points of the terminal fit) held
  pharmadev.bioequivalence                 the estimate, its error, the limits and the p-values of the three designs
  rank_genes_groups                        scores, p-values and fold changes of the t-tests against the rest, each at the gene its row
                                           names; a p-value moves with Welch's degrees of freedom too

WHICH ASSETS ARE FREE. No tolerance: the solver's weights are near a bound, not on it, so asset i is taken for bound where the step its
own multiplier asks, w_i - r_i / H_ii, leaves the bounds (the projected Newton test: one of the slack and the multiplier is 0 at the
solution, and the larger tells which). The set is then CHECKED: where the conditions on it do not give the weights answered back to
0.002, the backward is refused in words.

REFUSED in words: batches of portfolios, a target the return passes. The CVaR portfolios, the dose-response fits and the percentiles of
a visual predictive check: autograd/function_rules_fits.mojo. npde's errors are ranks of the observation among the simulated ones:
constant between two of them.

CARE: once per node, output and set of shapes; the loops are over a call's arguments. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GE, RULE_GT, RULE_LE, RULE_LT, RULE_NE
from autograd.function_rule_parts import STUDIES_FIRST
from autograd.function_rule_state import RuleStatement, STATED_WHOLE
from autograd.function_rules_expr import rule_row
from autograd.function_rule_steps import _counting, _index, _spread

comptime STUDY_NAMES: StaticString = """
portfolio.min_variance,portfolio.mean_variance,portfolio.max_sharpe,portfolio.risk_parity
pharmadev.nca,pharmadev.bioequivalence,rank_genes_groups
"""

comptime _MOST_VALUES = 67108864
comptime _MOST_ASSETS = 2048


def studies_find(name: String) raises -> Int:
    var row = String("")
    return STUDIES_FIRST if rule_row(STUDY_NAMES, name, row) >= 0 else -1


def studies_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name == "pharmacometrics.npde":
        return String(". Its errors are the rank of each observation among its simulations: constant between two of them, with a jump there")
    if name == "pharmacometrics.simulate" or name == "pharmadev.pbpk_simulate":  # audit w1100b
        return String(". The call answers concentrations and no sensitivities of its parameters, which its engine of doses "
                      + "reads as numbers; a model written as a saved program has them through integrate.solve_ivp, one call "
                      + "between two doses")
    if studies_find(name) < 0:
        return String("")
    if name.startswith("portfolio."):
        return String(". Its rule serves one portfolio, in the covariance, the returns, the bounds and the risk budget")
    if name.startswith("pharmadev."):
        return String(". Its rule serves the concentrations, the times and the doses, or the two products' metrics")
    return String(". Its rule serves the scores, the p-values and the fold changes of method 't-test' and 't-test_overestim_var' against "
                  + "'rest', in a dense X; the ranks of 'wilcoxon' are constant between two values")


def studies_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The other outputs of the call its statement reads, and their extents."""
    if call.name.startswith("portfolio."):
        var cov = call.array("cov")
        if call.output != 0 and cov >= 0 and call.in_shapes[cov].ndim == 2:
            outputs = [0]
            dims = [[call.in_shapes[cov].d[0]]]
        return
    var rows = call.out_shape.count()
    if call.name == "pharmadev.nca":
        var reads = _nca_reads()
        for k in range(len(reads)):  # small-loop(the times that say which samples a parameter is made of)
            if reads[k] != call.output:
                outputs.append(reads[k])
                dims.append([rows])
        if call.array("subject") >= 0:
            outputs.append(STATED_WHOLE + 25)
            dims.append([rows])
    elif call.name == "rank_genes_groups" and call.out_shape.ndim == 2:
        outputs = [STATED_WHOLE, STATED_WHOLE + 1]
        dims.append([call.out_shape.d[0]])
        dims.append(call.out_shape.dims())


def studies_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    if call.complex:
        return -1
    if call.name.startswith("portfolio."):
        return _portfolio(call, s)
    if call.name == "pharmadev.nca":
        return _profile(call, s)
    if call.name == "pharmadev.bioequivalence":
        return _equivalence(call, s)
    return _markers(call, s)


# ================================================================================================ portfolios
def _column(mut s: RuleStatement, call: RuleCall, name: String, n: Int, default: Float64) raises -> Int:
    """Argument `name`, one number for every asset or one for each, as (n, 1)."""
    var v = s.number_or(call, name, default)
    var count = s.p.shapes[v].count()
    if count != 1 and count != n:
        return -1
    return _spread(s.p, s.p.reshape(v, [count, 1]), [n, 1])


def _portfolio(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var cov = s.arg(String("cov"))
    if cov < 0 or s.p.rank(cov) != 2 or s.p.dim(cov, 0) != s.p.dim(cov, 1) or s.p.dim(cov, 0) > _MOST_ASSETS:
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
    var budget = _column(s, call, String("risk_budget"), n, 1.0 / Float64(n))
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
    var lower = _column(s, call, String("weight_bounds_lower"), n, 0.0)
    var upper = _column(s, call, String("weight_bounds_upper"), n, 1.0)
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


# ================================================================================================ one profile a subject
def _nca_reads() -> List[Int]:
    """The outputs tmax, tlast and lambda_z_time_first."""
    return [1, 2, 10]


def _nca_held(call: RuleCall, s: RuleStatement, which: Int) -> Int:
    if call.output == which:
        return s.answer
    var reads = _nca_reads()
    var at = 0
    for k in range(len(reads)):  # small-loop(three times)
        if reads[k] == call.output:
            continue
        if reads[k] == which:
            return s.others[at]
        at += 1
    return -1


def _of_each(mut s: RuleStatement, member: Int, v: Int) raises -> Int:
    """(subjects, 1): the sum of v (samples) over each subject's samples."""
    return s.p.matmul(member, s.p.reshape(v, [s.p.shapes[v].count(), 1]))


def _at_each(mut s: RuleStatement, member: Int, v: Int) raises -> Int:
    """(samples): each sample's subject's value of v (subjects, 1)."""
    return s.p.line(s.p.matmul(s.p.transpose(member), v))


def _profile(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var c = s.arg(String("conc"))
    var t = s.arg(String("time"))
    if c < 0 or t < 0 or s.p.rank(c) != 1 or s.p.rank(t) != 1 or call.output > 23:
        return -1
    var n = s.p.dim(c, 0)
    var subjects = call.out_shape.count()
    if s.p.dim(t, 0) != n or n < 2 or subjects * n > _MOST_VALUES:
        return -1
    var who = s.arg(String("subject"))
    var member = s.p.full([1, n], Float32(1))
    if who >= 0:
        member = s.p.compare(RULE_EQ, s.p.reshape(s.others[len(s.others) - 1], [subjects, 1]), s.p.reshape(who, [1, n]))
    elif subjects != 1:
        return -1
    member = s.hold(member)
    var peak = _at_each(s, member, s.p.reshape(_nca_held(call, s, 1), [subjects, 1]))
    var last = _at_each(s, member, s.p.reshape(_nca_held(call, s, 2), [subjects, 1]))
    var still = s.hold(t)
    var at_peak = s.p.compare(RULE_EQ, still, peak)
    var at_last = s.p.compare(RULE_EQ, still, last)
    if call.output == 0:
        return _of_each(s, member, s.p.mul(c, at_peak))
    if call.output == 1:
        return _of_each(s, member, s.p.mul(t, at_peak))
    var t_last = _of_each(s, member, s.p.mul(t, at_last))
    var c_last = _of_each(s, member, s.p.mul(c, at_last))
    if call.output == 2:
        return t_last
    if call.output == 3:
        return c_last
    # the areas, an interval of two samples of one subject up to the last measurable one
    var heads = s.p.narrow(member, 1, 0, n - 1)
    var both = s.p.line(s.p.sum(s.p.mul(heads, s.p.narrow(member, 1, 1, n - 1)), [0]))
    var parts: List[Int] = [s.p.narrow(t, 0, 0, n - 1), s.p.narrow(t, 0, 1, n - 1), s.p.narrow(c, 0, 0, n - 1), s.p.narrow(c, 0, 1, n - 1)]
    var inside = s.p.mul(both, s.p.compare(RULE_LE, s.p.narrow(still, 0, 1, n - 1), s.p.narrow(last, 0, 0, n - 1)))
    var first = s.hold(parts[2])
    var second = s.hold(parts[3])
    var none = s.p.number(first, Float32(0))
    var falls: Int
    var method = call.text("auc_method", String("lin up/log down"))
    if method == "linear":
        falls = s.p.full([n - 1], Float32(0))
    elif method == "lin up/log down":
        falls = s.p.mul(s.p.compare(RULE_LT, second, first), s.p.compare(RULE_GT, second, none))
    else:
        falls = s.p.mul(s.p.compare(RULE_GE, s.p.narrow(still, 0, 0, n - 1), s.p.narrow(peak, 0, 0, n - 1)),
                        s.p.mul(s.p.compare(RULE_GT, first, none),
                                s.p.mul(s.p.compare(RULE_GT, second, none), s.p.compare(RULE_NE, first, second))))
    parts.append(s.hold(falls))
    var names: List[String] = [String("a"), String("b"), String("c"), String("d"), String("m")]
    var area = s.formula(String("D=b-a; L=log(where(m,c/where(m,d,1),2)); where(m,D*(c-d)/L,0.5*D*(c+d))"), names, parts)
    var moment = s.formula(String("D=b-a; L=log(where(m,c/where(m,d,1),2)); where(m,D*(a*c-b*d)/L+D*D*(c-d)/(L*L),0.5*D*(a*c+b*d))"),
                           names, parts)
    var auc = _of_each(s, heads, s.p.mul(area, inside))
    var aumc = _of_each(s, heads, s.p.mul(moment, inside))
    if call.output == 4:
        return auc
    if call.output == 5:
        return aumc
    # the terminal fit: log c on t over its points
    var from_time = _at_each(s, member, s.p.reshape(_nca_held(call, s, 10), [subjects, 1]))
    var taken = s.p.mul(s.p.compare(RULE_GT, s.hold(c), s.p.number(c, Float32(0))),
                        s.p.mul(s.p.compare(RULE_GE, still, from_time), s.p.compare(RULE_LE, still, last)))
    taken = s.hold(taken)
    var t_first = _of_each(s, member, s.p.mul(t, s.p.compare(RULE_EQ, still, from_time)))
    if call.output == 10:
        return t_first
    var logs = s.formula(String("where(m,log(where(m,c,1)),0)"), [String("m"), String("c")], [taken, c])
    var points = _of_each(s, member, taken)
    var t_mean = s.p.div(_of_each(s, member, s.p.mul(t, taken)), points)
    var y_mean = s.p.div(_of_each(s, member, logs), points)
    var dt = s.p.mul(taken, s.p.sub(t, _at_each(s, member, t_mean)))
    var dy = s.p.mul(taken, s.p.sub(logs, _at_each(s, member, y_mean)))
    var sxx = _of_each(s, member, s.p.mul(dt, dt))
    var sxy = _of_each(s, member, s.p.mul(dt, dy))
    var syy = _of_each(s, member, s.p.mul(dy, dy))
    var rate = s.p.scale(s.p.div(sxy, sxx), Float32(-1))
    var constant = s.p.add(y_mean, s.p.mul(rate, t_mean))
    if call.output == 6:
        return rate
    if call.output == 7 or call.output == 8:
        var share = s.p.div(s.p.mul(sxy, sxy), s.p.mul(sxx, syy))
        if call.output == 7:
            return share
        return s.formula(String("1-(1-r)*(n-1)/(n-2)"), [String("r"), String("n")], [share, points])
    if call.output == 9:
        return constant
    var half = s.formula(String("0.6931471805599453/z"), [String("z")], [rate])
    if call.output == 12:
        return half
    if call.output == 11:
        return s.p.div(s.p.sub(t_last, t_first), half)
    var told = s.exp(s.p.sub(constant, s.p.mul(rate, t_last)))
    if call.output == 13:
        return told
    var predicted = call.output == 15 or call.output == 17 or call.output == 19
    var end = told if predicted else c_last
    var whole = s.p.add(auc, s.p.div(end, rate))
    if call.output == 14 or call.output == 15:
        return whole
    if call.output == 16 or call.output == 17:
        return s.formula(String("100*(1-a/w)"), [String("a"), String("w")], [auc, whole])
    var moments = s.formula(String("a+e*t/z+e/(z*z)"), [String("a"), String("e"), String("t"), String("z")], [aumc, end, t_last, rate])
    if call.output == 18 or call.output == 19:
        return moments
    var stay = s.p.div(moments, whole)
    var vessel = call.text("route", String("extravascular")) == "intravascular"
    var duration = s.arg(String("duration"))
    if vessel and duration >= 0:
        stay = s.p.sub(stay, s.p.scale(s.p.reshape(duration, [s.p.shapes[duration].count(), 1]), Float32(0.5)))
    if call.output == 20:
        return stay
    var dose = s.arg(String("dose"))
    if dose < 0:
        return -1
    var clearance = s.p.div(s.p.reshape(dose, [s.p.shapes[dose].count(), 1]), whole)
    if call.output == 21:
        return clearance
    if call.output == 22:
        return s.p.div(clearance, rate)
    return s.p.mul(clearance, stay) if vessel else -1


# ================================================================================================ two products
def _spread_about(mut s: RuleStatement, v: Int, weight: Int, mut middle: Int, mut count: Int) raises -> Int:
    """The squares of v (n, metrics) about its mean over the rows `weight` (n, 1) marks, summed: (1, metrics)."""
    count = s.p.sum(weight, [0])
    middle = s.p.div(s.p.sum(s.p.mul(v, weight), [0]), count)
    var apart = s.p.mul(s.p.sub(v, middle), weight)
    return s.p.sum(s.p.mul(apart, apart), [0])


def _equivalence(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var test = s.arg(String("test"))
    var reference = s.arg(String("reference"))
    if test < 0 or reference < 0 or call.output == 8 or call.output > 10:
        return -1
    var n = s.p.dim(test, 0)
    var k = s.p.shapes[test].count() // n
    var other = s.p.dim(reference, 0)
    var a = s.log(s.p.reshape(test, [n, k]))
    var b = s.log(s.p.reshape(reference, [other, k]))
    var design = call.text("design", String("2x2"))
    var middle = -1
    var count = -1
    var estimate: Int
    var square: Int  # the residual variance
    var part: Int  # the estimate's variance over it
    var freedom: Int
    if design == "parallel":
        freedom = n + other - 2
        var first = _spread_about(s, a, s.p.full([n, 1], Float32(1)), middle, count)
        var top = middle
        var second = _spread_about(s, b, s.p.full([other, 1], Float32(1)), middle, count)
        estimate = s.p.sub(top, middle)
        square = s.p.scale(s.p.add(first, second), Float32(1.0 / Float64(freedom)))
        part = s.p.full([1, 1], Float32(1.0 / Float64(n) + 1.0 / Float64(other)))
    else:
        if other != n:
            return -1
        var delta = s.p.sub(a, b)
        if design == "paired":
            freedom = n - 1
            square = s.p.scale(_spread_about(s, delta, s.p.full([n, 1], Float32(1)), middle, count), Float32(1.0 / Float64(freedom)))
            estimate = middle
            part = s.p.full([1, 1], Float32(1.0 / Float64(n)))
        else:
            var sequence = s.arg(String("sequence"))
            if sequence < 0 or s.p.shapes[sequence].count() != n:
                return -1
            freedom = n - 2
            var later = s.p.compare(RULE_EQ, s.p.reshape(sequence, [n, 1]), s.p.full([1, 1], Float32(1)))
            var earlier = s.p.sub(s.p.full([n, 1], Float32(1)), later)
            var first = _spread_about(s, delta, earlier, middle, count)
            var top = middle
            var size = count
            var second = _spread_about(s, delta, later, middle, count)
            estimate = s.p.scale(s.p.add(top, middle), Float32(0.5))
            square = s.p.scale(s.p.add(first, second), Float32(1.0 / Float64(freedom)))
            part = s.p.scale(s.p.add(s.p.reciprocal(size), s.p.reciprocal(count)), Float32(0.25))
    var error = s.p.sqrt(s.p.mul(square, part))
    if call.output == 0:
        return s.exp(estimate)
    if call.output == 6:
        return estimate
    if call.output == 7:
        return error
    if call.output == 9 or call.output == 10:
        var residual = square if design == "parallel" else s.p.scale(square, Float32(0.5))
        return residual if call.output == 9 else s.formula(String("sqrt(exp(v)-1)"), [String("v")], [residual])
    var df = s.p.full([1, 1], Float32(freedom))
    if call.output == 1 or call.output == 2:
        var reach = s.special(String("stdtrit"), [df, s.p.full([1, 1], Float32(1.0 - call.real("alpha", 0.05)))])
        var half = s.p.mul(error, reach)
        return s.exp(s.p.sub(estimate, half) if call.output == 1 else s.p.add(estimate, half))
    var low = s.formula(String("(log(t)-e)/s"), [String("t"), String("e"), String("s")],
                        [s.p.full([1, 1], Float32(call.real("theta1", 0.8))), estimate, error])
    var high = s.formula(String("(e-log(t))/s"), [String("t"), String("e"), String("s")],
                         [s.p.full([1, 1], Float32(call.real("theta2", 1.25))), estimate, error])
    if call.output == 3:
        return s.special(String("stdtr"), [df, low])
    if call.output == 4:
        return s.special(String("stdtr"), [df, high])
    return s.most_of(s.special(String("stdtr"), [df, low]), s.special(String("stdtr"), [df, high]))


# ================================================================================================ marker genes
def _markers(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("X"))
    var labels = s.arg(String("groupby"))
    var method = call.text("method", String("t-test"))
    if (x < 0 or labels < 0 or s.p.rank(x) != 2 or len(s.others) != 2 or (method != "t-test" and method != "t-test_overestim_var")
            or call.text("reference", String("rest")) != "rest" or (call.at("reference") >= 0 and not call.is_text("reference"))):
        return -1
    if call.output != 2 and call.output != 3 and call.output != 5:
        return -1  # (the corrected p-values are an order's: the p-values themselves have the rule)
    var n = s.p.dim(x, 0)
    var genes = s.p.dim(x, 1)
    var rows = call.out_shape.d[0]
    var shown = call.out_shape.d[1]
    if s.p.shapes[labels].count() != n or rows * max(n, genes) > _MOST_VALUES:
        return -1
    var mine = s.hold(s.p.compare(RULE_EQ, s.p.reshape(s.others[0], [rows, 1]), s.p.reshape(labels, [1, n])))
    var rest = s.p.sub(s.p.full([rows, n], Float32(1)), mine)
    var squares = s.p.mul(x, x)
    var sizes = List[Int]()
    var means = List[Int]()
    var spreads = List[Int]()
    for side in range(2):  # small-loop(the group, then the rest)
        var member = mine if side == 0 else rest
        var size = s.p.sum(member, [1])
        var mean = s.p.div(s.p.matmul(member, x), size)
        var second = s.p.div(s.p.matmul(member, squares), size)
        sizes.append(size)
        means.append(mean)
        spreads.append(s.formula(String("(q-m*m)*n/(n-1)"), [String("q"), String("m"), String("n")], [second, mean, size]))
    var line = _spread(s.p, s.p.reshape(_counting(s.p, rows), [rows, 1]), [rows, shown])
    var places = s.p.reshape(s.others[1], [rows, shown])
    if call.output == 5:
        var fold = s.formula(String("1.4426950408889634*log((exp(a)-1+1e-9)/(exp(b)-1+1e-9))"), [String("a"), String("b")], means)
        return _index(s.p, fold, [line, places], [rows, shown])
    var others = sizes[0] if method == "t-test_overestim_var" else sizes[1]
    var names: List[String] = [String("a"), String("b"), String("v"), String("w"), String("n"), String("k")]
    var values: List[Int] = [means[0], means[1], spreads[0], spreads[1], sizes[0], others]
    # (a gene that varies in neither has the score 0)
    var score = s.formula(String("Q=v/n+w/k; where(gt(Q,0),(a-b)/sqrt(where(gt(Q,0),Q,1)),0)"), names, values)
    var shown_score = _index(s.p, score, [line, places], [rows, shown])
    if call.output == 2:
        return shown_score
    # Welch's degrees of freedom, 1 for a gene that varies in neither
    var freedom = s.formula(String("A=v/n; B=w/k; D=A*A/(n-1)+B*B/(k-1); where(gt(D,0),(A+B)*(A+B)/where(gt(D,0),D,1),1)"), names, values)
    return _two_sided(s, s.p.reshape(s.answer, [rows, shown]), shown_score, _index(s.p, freedom, [line, places], [rows, shown]))


def _two_sided(mut s: RuleStatement, known: Int, t: Int, freedom: Int) raises -> Int:
    """The p-value `known` = 2 P(T > |t|) of Student's law, moving with t (its density) and with the degrees of freedom d: under the
    integral, d/dd of the density f is f times the derivative of its logarithm, h(u) = (digamma((d + 1) / 2) - digamma(d / 2) - 1 / d
    - log(1 + u^2 / d) + (d + 1) u^2 / (d (d + u^2))) / 2, integrated from |t| on by the trapezoid rule after the substitution
    u = |t| + exp(pi / 2 sinh(z)), 65 places of z from -3.2 to 3.2: exact to float32's digits for a tail that falls."""
    var shape = s.p.dims(known)
    var from_t = s.hold(s.p.reshape(t, [s.p.shapes[t].count(), 1]))
    var d = s.hold(s.p.reshape(freedom, [s.p.shapes[t].count(), 1]))
    var place = s.p.reshape(_counting(s.p, 65), [1, 65])
    var density = s.formula(String("t.pdf(t,d)"), [String("t"), String("d")], [from_t, d])
    var names: List[String] = [String("i"), String("t"), String("d"), String("f")]
    var text = String("Z=0.1*(i-32); E=exp(Z); H=0.5*(E-1/E); C=0.5*(E+1/E); G=exp(1.5707963267948966*H); T=abs(t); U=T+G; R=U*U/d; ")
    text += "L=log1p(R); F=f*exp(0.5*(d+1)*(log1p(T*T/d)-L)); "
    text += "0.1*1.5707963267948966*C*G*F*0.5*(digamma(0.5*(d+1))-digamma(0.5*d)-1/d-L+(d+1)*R/(d*(1+R)))"
    var parts = s.formula(text, names, [place, from_t, d, density])
    var by_freedom = s.p.reshape(s.p.scale(s.p.sum(parts, [1]), Float32(2)), shape)
    var by_t = s.p.reshape(s.formula(String("-2*f*sign(t)"), [String("f"), String("t")], [density, from_t]), shape)
    return s.along(s.along(known, t, by_t), freedom, by_freedom)
