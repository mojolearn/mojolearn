# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""GARCH THROUGH ITS FIT (lane w1106h, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (f.c)): the statement the
frame of autograd/member_rules_series.mojo differentiates, for GARCH.forecast (the variance, the mean, the residuals'
variance) in the series of fit(y).

WHAT THE FIT MINIMISES (sequence/garch.mojo `op_garch`, `GarchObj`, `garch_nll`, `garch_recursion`): minus the Gaussian
log-likelihood of the residuals r = y - mu under the variance recursion

    s2_t = omega + sum_j alpha_j r^2_(t-1-j) + sum_j gamma_j [r_(t-1-j) < 0] r^2_(t-1-j) + sum_j beta_j s2_(t-1-j)

with every value before the series' start the backcast (half of it under a gamma), in (mu, omega, alpha, gamma, beta),
by Nelder-Mead inside arch's box (alpha, beta in [0, 1]; gamma in [-1 or 0, 2]; omega and mu in wide bounds made of
the series). STATED HERE as session operations, one row a series:

  the backcast   sum_(i < tau) 0.94^i r0_i^2 / sum 0.94^i, tau = min(75, n), r0 the residuals at the search's STARTING
                 mean (the series' own mean, or 0): a number of the series, not of the fitted mean (`_backcast`)
  the objective  1/2 sum_t (log s2_t + r_t^2 / s2_t), less its constant
  the forecast   the recursion run on past the series (`op_garch`'s analytic forecast): a future squared residual is
                 its variance, a future negative one half of it; output 'mean' answers the fitted mu at every step

A PARAMETER ON ITS BOUND. Nelder-Mead clamps a vertex to the box (sequence/nm.mojo `_clamp`), so a parameter the fit
left on a bound holds that bound's number exactly: an alpha, a gamma or a beta equal bit for bit to 0, 1, 2 or -1 is
ON it (`SeriesMade.held`), and the frame takes the rule in the others (a fitted GARCH often has alpha or beta 0). omega's
and mu's bounds are made of the series by float32 operations no rule replays bit for bit; a fit that ends on one has a
slope that is not 0 there and the frame's guard refuses it.

REFUSED: a variance the recursion clipped to arch's variance bounds (`_var_bounds`: the guard computes them and refuses,
the clipped recursion being another objective); in words (`why`) a density other than the normal (its shapes' second
derivatives are not stated), a power other than 2, a mean with lags or regressors, hold_back, rescale=True, and a
forecast by simulation. fit(y, horizon) with horizon given is no fit(y) alone and keeps the class's refusal.

IDENTITY: session operations, one order, float32. THE COST: about 12 small operations an observation and term, pulled
k + 2 times, paid by a recorded forecast through a fit on a tensor that requires a gradient. Everything here runs when
the rule is bound. State: none. Unsafe memory operations: none."""
from checks.numerics import identical_log64
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GT, RULE_LT
from autograd.function_rule_state import RuleStatement
from autograd.member_rules_series_kit import (
    SeriesMade, SeriesPars, series_free_place, series_num, series_par, series_text_word,
)

# the session's operation code the kit has no method for (autograd/ops_api.mojo OPS_CUMSUM)
comptime _CUMSUM = 75
#: a hundred times the deviation of the simplex's values at which GARCH's Nelder-Mead stops (sequence/garch.mojo
#: `op_garch`: tol_std 1e-6)
comptime _STOP = Float32(1.0e-4)


struct _Spec(Copyable, Movable):
    """The model a call's state holds: its orders, whether it has a constant mean, and what the forecast answers
    (0 the variance, 1 the mean)."""
    var p: Int
    var o: Int
    var q: Int
    var mean: Bool
    var answers: Int
    var served: Bool

    def __init__(out self):
        self.p = 1
        self.o = 0
        self.q = 1
        self.mean = True
        self.answers = 0
        self.served = False


def garch_words(owner: String) -> String:
    """What the refusal of a backward through GARCH's method adds ("" for another class). Error path only."""
    if owner != "GARCH":
        return String("")
    return String(". The rule of forecast (the variance, the mean and the residuals' variance, method 'analytic') gives the "
                  + "gradient in the series of fit(y), by the implicit function theorem at the fitted parameters, the ones "
                  + "the fit left on a bound of its box held there, for normal errors, power 2 and a constant or zero mean "
                  + "without lags, regressors, hold_back or rescale. Fit any other on a detached series")


def _spec(call: RuleCall, mut why: String) raises -> _Spec:
    """The model of the call's state; `served` False without a rule, in the words `why` where it has some."""
    var spec = _Spec()
    spec.p = call.whole("p", 1)
    spec.o = call.whole("o", 0)
    spec.q = call.whole("q", 1)
    if spec.p < 0 or spec.o < 0 or spec.q < 0 or spec.p + spec.o + spec.q < 1:
        return spec
    var mean = call.text("mean", String("constant")).lower()
    if mean != "constant" and mean != "zero":
        why = String("a mean with lags or regressors is a regression fitted with the variance, which the rule does not ")
        why += "state: fit on a detached series"
        return spec
    spec.mean = mean == "constant"
    var dist = call.text("dist", String("normal")).lower()
    if dist != "normal" and dist != "gaussian":
        why = String("the errors' density has shapes the fit estimates (nu, eta, lambda), whose second derivatives the ")
        why += "rule does not state: fit with dist='normal', or on a detached series"
        return spec
    if call.real("power", 2.0) != 2.0:
        why = String("a power other than 2 runs the recursion in another scale, which the rule does not state: fit on a ")
        why += "detached series"
        return spec
    if call.at("lags") >= 0 and (call.is_text("lags") or call.real("lags", 0.0) != 0.0
                                 or len(call.values[call.at("lags")].numbers) > 0):
        why = String("a mean with lags is a regression fitted with the variance, which the rule does not state: fit on a ")
        why += "detached series"
        return spec
    if call.at("x") >= 0 or call.at("hold_back") >= 0 or call.truth("rescale", False):
        why = String("regressors, hold_back and rescale=True change the series the fit reads, which the rule does not ")
        why += "state: fit on a detached series"
        return spec
    var method = series_text_word(call, String("method"), String("analytic")).lower()
    if method != "analytic":
        why = String("a forecast by simulation is a mean over random paths: method='analytic' has the rule")
        return spec
    var output = series_text_word(call, String("output"), String("variance")).lower()
    spec.answers = 1 if output == "mean" else 0
    if spec.answers == 1 and not spec.mean:
        return spec  # (the mean of a zero-mean model is the constant 0)
    spec.served = True
    return spec


def garch_layout(call: RuleCall, n: Int, mut names: List[String], mut widths: List[Int], mut free_at: List[Int],
                 mut why: String) raises -> Bool:
    """params_ (sequence/garch.mojo `op_garch`: mu, omega, alpha, gamma, beta; mu's column 0 for a zero mean), every
    one of which the simplex moved but a zero mean's."""
    var spec = _spec(call, why)
    if not spec.served or n < 10:
        return False
    names.append(String("params_"))
    var width = 2 + spec.p + spec.o + spec.q
    widths.append(width)
    for j in range(0 if spec.mean else 1, width):  # small-loop(the model's parameters)
        free_at.append(j)
    return True


def _mark(mut s: RuleStatement, pars: SeriesPars, column: Int, value: Int, low: Float32, high: Float32,
          mut marks: List[Int]) raises:
    """Parameter `column`'s place among the free ones takes its mark (`SeriesMade.held`): +1.0 where it equals its lower
    bound `low`, -1.0 where it equals its upper bound `high`, bit for bit."""
    var place = series_free_place(pars, 0, column)
    if place < 0:
        return
    var least = s.p.number(value, low)
    var most = s.p.number(value, high)
    var at_low = s.p.compare(RULE_EQ, value, least)
    var at_high = s.p.compare(RULE_EQ, value, most)
    marks[place] = s.p.sub(at_low, at_high)


def garch_series(call: RuleCall, mut s: RuleStatement, rows: Int, pars: SeriesPars, n: Int, h: Int) raises -> SeriesMade:
    """The statement (module note): the objective of the series `rows` (S, n) at the parameters `pars`, and the
    forecast the call asks for, (S, h)."""
    var made = SeriesMade()
    var why = String("")
    var spec = _spec(call, why)
    if not spec.served or call.output != 0:
        return made
    var series = s.p.dim(rows, 0)
    var p = spec.p
    var o = spec.o
    var q = spec.q
    var omega = series_par(s, pars, 0, 1)
    var alpha = List[Int]()
    var gamma = List[Int]()
    var beta = List[Int]()
    var k = len(pars.free_at)
    var marks = List[Int](length=k, fill=-1)
    for j in range(p):  # small-loop(the model's lags)
        alpha.append(series_par(s, pars, 0, 2 + j))
        _mark(s, pars, 2 + j, alpha[j], Float32(0), Float32(1), marks)
    for j in range(o):  # small-loop(as above)
        gamma.append(series_par(s, pars, 0, 2 + p + j))
        _mark(s, pars, 2 + p + j, gamma[j], Float32(-1) if j < p else Float32(0), Float32(2), marks)
    for j in range(q):  # small-loop(as above)
        beta.append(series_par(s, pars, 0, 2 + p + o + j))
        _mark(s, pars, 2 + p + o + j, beta[j], Float32(0), Float32(1), marks)
    var free_zero = s.p.full([series, 1], Float32(0))
    var columns = List[Int]()
    for j in range(k):  # small-loop(the free parameters)
        columns.append(marks[j] if marks[j] >= 0 else free_zero)
    made.held = s.p.join(columns, 1)
    # the residuals at the fitted mean, and at the search's starting mean (the backcast's)
    var r = rows
    var r0 = rows
    var mu = -1
    if spec.mean:
        mu = series_par(s, pars, 0, 0)
        r = s.p.sub(rows, mu)
        var total = s.p.sum(rows, [1])
        var start = s.p.scale(total, Float32(1.0 / Float64(n)))
        r0 = s.p.sub(rows, start)
    var rsq = s.p.mul(r, r)
    var none = s.p.number(r, Float32(0))
    var below = s.p.compare(RULE_LT, r, none)
    var asym = s.p.mul(rsq, below)
    # the backcast: the first tau squares under the weights 0.94^i (constants: exp of (i ln 0.94))
    var tau = min(75, n)
    var ones = s.p.full([1, tau], Float32(1))
    var shape = s.p.shapes[ones]
    var places = s.p.node(_CUMSUM, [ones], [1, 0, 0], List[Float32](), shape)  # 1, 2, .., tau
    var one = series_num(s, 1.0)
    var from_zero = s.p.sub(places, one)
    var logs = s.p.scale(from_zero, Float32(identical_log64(0.94)))  # (the same number on every column)
    var weights = s.exp(logs)
    var weight_sum = Float64(0.0)
    var w = Float64(1.0)
    for _ in range(tau):  # small-loop(the backcast's weights, at most 75)
        weight_sum += w
        w *= 0.94
    var r0sq = s.p.mul(r0, r0)
    var head = s.p.narrow(r0sq, 1, 0, tau)
    var weighed = s.p.mul(head, weights)
    var summed = s.p.sum(weighed, [1])
    var backcast = s.p.scale(summed, Float32(1.0 / weight_sum))
    var half_back = s.p.scale(backcast, Float32(0.5))
    # the recursion and the objective
    var variances = List[Int]()
    var logged = -1
    var ratios = -1
    for t in range(n):  # driver-loop: over the observations, each variance on the ones before
        var v = omega
        for j in range(p):  # small-loop(the model's lags)
            var at = t - 1 - j
            var shock = s.p.narrow(rsq, 1, at, 1) if at >= 0 else backcast
            var term = s.p.mul(alpha[j], shock)
            v = s.p.add(v, term)
        for j in range(o):  # small-loop(as above)
            var at = t - 1 - j
            var shock = s.p.narrow(asym, 1, at, 1) if at >= 0 else half_back
            var term = s.p.mul(gamma[j], shock)
            v = s.p.add(v, term)
        for j in range(q):  # small-loop(as above)
            var at = t - 1 - j
            var term = s.p.mul(beta[j], variances[at] if at >= 0 else backcast)
            v = s.p.add(v, term)
        variances.append(v)
        var lg = s.log(v)
        logged = lg if logged < 0 else s.p.add(logged, lg)
        var square = s.p.narrow(rsq, 1, t, 1)
        var ratio = s.p.div(square, v)
        ratios = ratio if ratios < 0 else s.p.add(ratios, ratio)
    var both = s.p.add(logged, ratios)
    made.loss = s.p.scale(both, Float32(0.5))
    made.size = s.p.full([1, 1], Float32(n))
    made.stop = _STOP
    if s.side == 1:
        # arch's variance bounds (sequence/garch.mojo `_var_bounds`), of the residuals at the starting mean: the
        # recursion clips a variance outside them, which is another objective than the one stated
        var centre = s.mean(r0, [1])
        var off = s.p.sub(r0, centre)
        var off_sq = s.p.mul(off, off)
        var spread = s.mean(off_sq, [1])
        var least_var = s.p.scale(spread, Float32(1.0e-8))
        var most_sq = s.p.largest(r0sq, [1])
        var up_min = s.p.add(most_sq, one)
        var up_max = s.p.scale(up_min, Float32(1.0e7))
        var e = backcast
        var clipped = -1
        for t in range(n):  # driver-loop: over the observations, the moving average on the one before
            if t > 0:
                var last = s.p.narrow(r0sq, 1, t - 1, 1)
                var fresh = s.p.scale(last, Float32(0.06))
                var kept = s.p.scale(e, Float32(0.94))
                e = s.p.add(fresh, kept)
            var low_e = s.p.scale(e, Float32(1.0e-6))
            var low = s.most_of(low_e, least_var)
            var high_e = s.p.scale(e, Float32(1.0e6))
            var raised = s.most_of(high_e, up_min)
            var high = s.least_of(raised, up_max)
            var under = s.p.compare(RULE_LT, variances[t], low)
            var over = s.p.compare(RULE_GT, variances[t], high)
            var out_of = s.p.add(under, over)
            clipped = out_of if clipped < 0 else s.p.add(clipped, out_of)
        s.refuse(clipped, String("a conditional variance of the fit lies on arch's variance bounds, where the fit's recursion "
                                 + "is clipped"))
    # the forecast
    var steps = List[Int]()
    if spec.answers == 1:
        for _ in range(h):  # small-loop(the forecast's steps)
            steps.append(mu)
        made.answer = s.p.join(steps, 1)
        return made
    var m = max(p, max(o, q))
    var squares = List[Int]()
    var negatives = List[Int]()
    var levels = List[Int]()
    for j in range(m):  # small-loop(the model's lags)
        var i = n - m + j
        squares.append(s.p.narrow(rsq, 1, i, 1) if i >= 0 else backcast)
        negatives.append(s.p.narrow(asym, 1, i, 1) if i >= 0 else half_back)
        levels.append(variances[i] if i >= 0 else backcast)
    for hh in range(h):  # driver-loop: over the forecast's steps, each on the ones before
        var v = omega
        var at = hh + m - 1
        for j in range(p):  # small-loop(as above)
            var term = s.p.mul(alpha[j], squares[at - j])
            v = s.p.add(v, term)
        for j in range(o):  # small-loop(as above)
            var term = s.p.mul(gamma[j], negatives[at - j])
            v = s.p.add(v, term)
        for j in range(q):  # small-loop(as above)
            var term = s.p.mul(beta[j], levels[at - j])
            v = s.p.add(v, term)
        squares.append(v)
        negatives.append(s.p.scale(v, Float32(0.5)))
        levels.append(v)
        steps.append(v)
    made.answer = s.p.join(steps, 1)
    return made
