# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""STEPS OF A STATEMENT THAT IS AN INTEGRAL OVER FIXED POINTS: a value no gradient passes, the logarithm of a sum of exponentials, the
places of the root of a chi-square variable over its degrees, and the probability that the range of k normal variables over such a root
is below q. A leaf that two units read: the densities that are integrals (metricsfn/rules_series.mojo, unit statfit) and the comparisons of
several means (Dunnett's in metricsfn/rules_samples_last.mojo, Tukey's in metricsfn/rules_samples_further.mojo, unit statfn), so an edit of
the densities rebuilds no statistic of a sample.

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_state import RuleStatement
from autograd.function_rule_steps import _counting, _formula

comptime RANGE_PLACES = 96  # log s


def still_value(mut s: RuleStatement, text: String, names: List[String], values: List[Int]) raises -> Int:
    """The value of one expression that no gradient passes: a point, a side, a condition."""
    var made = _formula(s.p, text, names, values, List[String]())[0]
    return s.hold(made)


def series_log_sum(mut s: RuleStatement, each: Int, weights: Int, more: Int) raises -> Int:
    """The logarithm of the sum of weights * exp(each) (`weights` -1: 1) over the last `more` axes, without them; the greatest
    term is taken out first, so nothing leaves the float32 range."""
    var axes = List[Int]()
    for k in range(more):  # small-loop(one axis or two)
        axes.append(s.p.rank(each) - more + k)
    var top = s.hold(s.p.largest(each, axes))
    var terms = s.exp(s.p.sub(each, top))
    if weights >= 0:
        terms = s.p.mul(terms, weights)
    var total = s.p.sum(terms, axes)
    var logs = s.p.add(s.log(total), top)
    return s.p.reshape(logs, s.p.lead(logs, more))


def chi_places(mut s: RuleStatement, df: Int, mut steps: Int) raises -> Int:
    """Ninety-six places x of log s, s the root of a chi-square variable over its `df` degrees (df's axes, an axis of the places
    before its last one), and `steps` the logarithms of dx / dw there: x = w + 1 - e^-w. The density of x is proportional to
    exp(df (x - expm1(2 x) / 2))."""
    var column = s.p.reshape(_counting(s.p, RANGE_PLACES), [RANGE_PLACES, 1])
    var places = String("T=10/sqrt(2*v);L=-(40/v+T);H=where(lt(T,2.3),T,2.3);A=0.5*L;B=-log(1-L);F=where(gt(A,B),A,B);w=F+(H-F)*i/")
    places += String(RANGE_PLACES - 1) + ";E=exp(-w);"
    var by: List[String] = [String("v"), String("i")]
    var at: List[Int] = [df, column]
    steps = still_value(s, places + "log(1+E)", by, at)
    return still_value(s, places + "w+1-E", by, at)


def range_above(mut s: RuleStatement, q: Int, k: Int, df: Int) raises -> Int:
    """The probability that the studentized range of k means over df degrees exceeds q (k, k; at least 0), `df` of q's extents and moving:
    1 - E_s W(q s), W(b) = k int phi(z) (Phi(z) - Phi(z - b))^(k - 1) dz the distribution function of the range of k normal variables. The
    points z stand 0.177 apart from -8.5 to 8.5; at b = 0 W is 0 and so is its slope for k > 2."""
    var nz = 97
    var wide = s.p.reshape(df, [k, k, 1, 1])
    var steps = -1
    var logs = chi_places(s, wide, steps)
    var z = still_value(s, String("17*i/96-8.5"), [String("i")], [_counting(s.p, nz)])
    var over = s.formula(String("v*(x-0.5*expm1(2*x))+d"), [String("v"), String("x"), String("d")], [wide, logs, steps])
    # (Phi(z) - Phi(z - b) from the side where both are small)
    var text = String("b=q*exp(x);D=where(lt(z,0.5*b),ndtr(z)-ndtr(z-b),ndtr(b-z)-ndtr(-z));")
    text += "-0.5*z*z+" + String(k - 1) + "*log(where(gt(D,0),D,0)+1e-30)"
    var each = s.formula(text, [String("q"), String("x"), String("z")], [s.p.reshape(q, [k, k, 1, 1]), logs, z])
    var top = series_log_sum(s, s.p.add(each, over), -1, 2)
    var under = series_log_sum(s, over, -1, 2)
    # (k / sqrt(2 pi) times the points' distance)
    var scale = s.constant(Float64(k) * 0.3989422804014327 * 17.0 / 96.0)
    return s.formula(String("1-exp(t-u)*c"), [String("t"), String("u"), String("c")], [top, under, scale])
