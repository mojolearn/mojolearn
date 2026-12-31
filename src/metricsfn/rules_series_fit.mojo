# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FIT OF A DENSITY THAT IS ITSELF A SUM OR AN INTEGRAL, AS IT MOVES WITH THE SAMPLE (lane w1268): fit of landau, levy_stable, ksone,
kstwo and studentized_range by maximum likelihood, by the implicit function theorem of metricsfn/rules_fitted.mojo. Their rows of LAW_RULES
hold no density to differentiate, so the two derivatives come from the statements of metricsfn/rules_series.mojo, over the sample:

  l(theta) = sum_i L(X_i, shapes) - n log scale, X_i = (x_i - loc) / scale
  landau, levy_stable, ksone, kstwo   `rule_pull` of l in the free parameters, and `rule_pull` once more of each slope it wrote, in the free
                       parameters and in x (as tsa/rules_series.mojo does of a forecaster's objective)
  studentized_range    its slopes hold the normal distribution function, whose nodes have no second adjoint there; so the slopes are stated.
                       With E the logarithm of a term of the integral over y and log s, and <.> the mean under exp(E):
                         dL/dX = <dE/dX>     dL/dk = (2 k - 1) / (k (k - 1)) + <log A>     dL/df = <m> - <m>_0,  m = x - expm1(2 x) / 2,
                       <.>_0 the mean under the chi-square variable's terms alone; dE/dX = e^x ((k - 2) A'(b) / A - b / 2), b = X e^x

THE POINTS of an integral stand still, as for the density. THE GUARD is `fitted_steps`': the library's estimate has to be a stationary point
of the likelihood as it is written here, to 0.001 of the parameter and the scale.

A WHOLE NUMBER n (ksone, kstwo) is how many terms the density has: the fit's own number, f0. REFUSED in words where the fit chooses n.

CARE: once per node, output and set of shapes; the loops are over a law's parameters. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement, rule_pull
from metricsfn.rules_chi_places import series_log_sum
from metricsfn.rules_fitted import fitted_steps
from metricsfn.rules_series import (
    _kolmogorov, _smirnov, _stable, _unit_stable, _wide, range_points, range_terms, stable_variable, RANGE_INNER,
)

#: the most terms of the sample's integrals: the values of a rule's widest array
comptime _MOST_TERMS = 16777216


def series_law(law: String) -> Bool:
    """Whether the density of `law` is one of metricsfn/rules_series.mojo's with a fit."""
    return law == "landau" or law == "levy_stable" or law == "ksone" or law == "kstwo" or law == "studentized_range"


def series_fitted(call: RuleCall, mut s: RuleStatement, law: String, x: Int, theta: List[Int], free: List[Int]) raises -> List[Int]:
    """The parameters `theta` (the shapes, loc, scale) of the largest likelihood of the sample x (n), each of `free` as it moves with x, in
    `free`'s order; empty where these arguments have no rule."""
    var nothing_found = List[Int]()
    var count = len(theta)
    var n = s.p.dim(x, 0)
    var loc = theta[count - 2]
    var scale = theta[count - 1]
    var z = s.formula(String("(x-l)/c"), [String("x"), String("l"), String("c")], [x, loc, scale])
    var by = List[Int]()
    for k in range(len(free)):  # small-loop(the free parameters: at most four)
        by.append(theta[free[k]])
    var one = s.p.full([1], Float32(1))
    var slopes = List[Int]()
    if law == "studentized_range":
        if n * 2496 > _MOST_TERMS:
            return nothing_found^
        var every = _range_slopes(s, z, theta, n)
        for k in range(len(free)):  # small-loop(as above)
            slopes.append(every[free[k]])
    else:
        var logs = _logs(call, s, law, z, theta)
        if logs < 0:
            return nothing_found^
        var level = s.p.scale(s.log(scale), Float32(n))
        slopes = rule_pull(s, s.p.sub(s.total(logs), level), one, by)
    by.append(x)
    var m = len(free)
    var none = s.p.full([1], Float32(0))
    var first = List[Int]()
    var second = List[Int]()
    var across = List[Int]()
    for k in range(m):  # small-loop(the free parameters)
        if slopes[k] < 0:
            return nothing_found^
        first.append(s.p.line(slopes[k]))
        var row = rule_pull(s, first[k], one, by)
        for j in range(m):  # small-loop(as above)
            second.append(s.p.line(row[j]) if row[j] >= 0 else none)
        if row[m] < 0:
            return nothing_found^
        across.append(s.p.reshape(row[m], [1, n]))
    return fitted_steps(s, s.p.reshape(s.p.join(first, 0), [m, 1]), s.p.reshape(s.p.join(second, 0), [m, m]), s.p.join(across, 0), x,
                        theta, free, -1)


def _logs(call: RuleCall, mut s: RuleStatement, law: String, z: Int, theta: List[Int]) raises -> Int:
    """The log density of the standard law at every z; -1: none for these arguments."""
    if law == "landau":
        return _unit_stable(s, z, s.constant(1.0))
    if law == "levy_stable":
        var unit = call.at("f0") >= 0 and call.real("f0", 0.0) == 1.0
        var shapes: List[Int] = [theta[0], theta[1]]
        var moved = stable_variable(s, z, shapes, theta[3], unit, call.text("parameterization", String("S1")) == "S0")
        if not unit:
            return _stable(s, moved, theta[0], theta[1])
        if call.at("f1") >= 0 and call.real("f1", 1.0) == 0.0:  # (Cauchy's law)
            return s.formula(String("-1.1447298858494002-log1p(z*z)"), [String("z")], [moved])
        return _unit_stable(s, moved, theta[1])
    var whole = call.real("f0", 0.0)
    if call.at("f0") < 0 or whole != Float64(Int(whole)) or whole < 1.0:
        return -1
    if law == "ksone":
        return _smirnov(s, z, Int(whole))
    if whole > 1000.0:
        return -1
    return _kolmogorov(s, z, Int(whole))


def _mean_of(mut s: RuleStatement, share: Int, value: Int) raises -> Int:
    """The sum of share * value over the last two axes, without them."""
    var each = s.p.mul(share, value)
    var rank = s.p.rank(each)
    var total = s.p.sum(each, [rank - 2, rank - 1])
    return s.p.reshape(total, s.p.lead(total, 2))


def _range_slopes(mut s: RuleStatement, z: Int, theta: List[Int], n: Int) raises -> List[Int]:
    """The slopes of the sample's log likelihood in k, df, loc and scale (module note), each an array of extent 1."""
    var counted = -1
    var at = range_points(s, z, theta[0], theta[1], counted)
    var both = range_terms(s, at)
    var top = _wide(s, series_log_sum(s, both[0], counted, 2), 2)
    var share = s.p.mul(s.exp(s.p.sub(both[0], top)), counted)
    var under = _wide(s, series_log_sum(s, both[1], -1, 2), 2)
    var alone = s.exp(s.p.sub(both[1], under))
    var names: List[String] = [String("q"), String("k"), String("v"), String("x"), String("d"), String("y")]
    var bend = String("B=where(lt(b,0.02),0.3989422804014327*exp(-0.5*y*y)*(1+b*b*(y*y-1)*0.125),")
    bend += "0.19947114020071635*(exp(-0.5*(c-y)*(c-y))+exp(-0.5*(c+y)*(c+y))));exp(x)*((k-2)*B/(A+1e-37)-0.5*b)"
    var by_place = _mean_of(s, share, s.formula(String(RANGE_INNER) + bend, names, at))
    var by_count = _mean_of(s, share, s.formula(String(RANGE_INNER) + "log(A+1e-37)", names, at))
    var middle = s.formula(String("x-0.5*expm1(2*x)"), [String("x")], [at[3]])
    var by_df = s.p.sub(_mean_of(s, share, middle), _mean_of(s, alone, middle))
    var size = s.constant(Float64(n))
    var of_k = s.formula(String("s+n*(2*k-1)/(k*(k-1))"), [String("s"), String("n"), String("k")], [s.total(by_count), size, theta[0]])
    var of_loc = s.p.scale(s.p.div(s.total(by_place), theta[3]), Float32(-1))
    var of_scale = s.formula(String("0-(n+s)/c"), [String("n"), String("s"), String("c")],
                             [size, s.total(s.p.mul(z, by_place)), theta[3]])
    return [of_k, s.total(by_df), of_loc, of_scale]
