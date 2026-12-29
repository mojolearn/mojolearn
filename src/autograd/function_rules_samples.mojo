# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STATISTICS OF SAMPLES AS THEIR OWN FORMULAS (lane w1106, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (d) T4): the
functions of scipy.stats and the quantiles of arrays that are no moment of one sample (autograd/function_rules_stats.mojo has
those). Each statement (autograd/function_rule_state.mojo) is the function's definition, over the last axis of its samples once
the reduced axes are moved there and merged (`_lines`); the backward is derived from it.

  tests            t (one sample, paired, two samples Student's and Welch's, from summaries, its interval), F (f_oneway, Welch's
                   too), Levene, Bartlett, Alexander and Govern, O'Brien's transform, chi-square and power divergence,
                   contingency tables, Pearson's r and its interval, linregress, D'Agostino's and Anscombe and Glynn's transforms,
                   Jarque and Bera, Anderson and Darling (normal, exponential), Cramer and von Mises, combined p-values
                   A statistic, an estimate and a standard error have their own derivative; a p-value has the tail's: the density
                   of the test's law at the statistic. A number of degrees of freedom made of the data (Welch's) enters the p-value
                   as a shape of an incomplete beta function, which has no derivative in the library's functions: refused there.
  summaries        k-statistics, geometric deviation and scores, circular mean, variance and deviation, directional
                   statistics, entropy, differential entropy, L-moments, expectiles, the Bayesian estimates
  order statistics tmin, tmax, trimmed means and samples, median absolute deviation, iqr, quantiles and medians, the
                   Wasserstein and energy distances in one dimension, Theil's and Sen's line: which value stands where is constant
                   between ties, so the derivative goes to the values that are picked. A quantile between two values divides
                   its derivative as it divides them; where two values are equal either order gives one answer, and the
                   derivative is that of the order the session's sort takes.
  transforms       Box-Cox and Yeo-Johnson at a given lambda, their log likelihood, and at the lambda of the largest
                   likelihood by the implicit function theorem: with F(lambda, x) the likelihood's derivative in lambda,
                   dlambda / dx = -F_x / F_lambda (`RuleStatement` derives both from F's formula)

EXPECTILE t   sum v_i (x_i - t) = 0, v_i = w_i alpha above t and w_i (1 - alpha) below: dt = v dx / sum v, dt / dw_i = (v_i / w_i)
(x_i - t) / sum v. CIRCULAR MEAN with C and S the sums of cosines and sines: da_i = (cos_i C + sin_i S) / (C^2 + S^2).

REFUSED in words: nan_policy='omit', a p-value by resampling (`method`), trimmed t tests, a quantile's method that is not a fixed
pair of order statistics, distributions fitted by a search (anderson of the other families), windows of Correa's estimator.

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from core.d64_words import dsqrt64  # the owned float64 sqrt: the window of an entropy is a whole number made of it
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GE, RULE_GT, RULE_LE, RULE_LT, RULE_NE
from autograd.function_rule_state import RuleStatement, rule_pull
from autograd.function_rules_expr import rule_array_names, rule_cut, rule_row
from autograd.function_rules_laws import LAW_RULES
from autograd.function_rules_likelihood import stated_number
from autograd.function_rules_maps import _counting, _from_last, _spread

comptime SAMPLES_FIRST = 20200

#: the functions, a line a group (the names of `_state_of`'s branches)
comptime SAMPLE_NAMES: StaticString = """
stats.ttest_1samp,stats.ttest_rel,stats.ttest_ind,stats.ttest_ind_from_stats,stats.ttest_confidence_interval
stats.pearsonr,stats.pointbiserialr,stats.pearsonr_confidence_interval,stats.linregress
stats.f_oneway,stats.levene,stats.bartlett,stats.alexandergovern,stats.obrientransform
stats.chisquare,stats.power_divergence,stats.chi2_contingency,stats.contingency.expected_freq,stats.contingency.margins
stats.combine_pvalues,stats.skewtest,stats.kurtosistest,stats.normaltest,stats.jarque_bera,stats.anderson,stats.cramervonmises
stats.gstd,stats.kstat,stats.kstatvar,stats.gzscore,stats.zmap
stats.circmean,stats.circvar,stats.circstd,stats.directional_stats
stats.tmin,stats.tmax,stats.trim_mean,stats.trimboth,stats.trim1,stats.median_abs_deviation,stats.iqr,stats.scoreatpercentile
quantile,percentile,median,nanquantile,nanpercentile,nanmedian,stats.quantile
stats.lmoment,stats.expectile,stats.entropy,stats.differential_entropy,stats.wasserstein_distance,stats.energy_distance
stats.bayes_mvs,stats.mvsdist,stats.theilslopes
stats.boxcox,stats.boxcox_llf,stats.boxcox_normmax,stats.yeojohnson,stats.yeojohnson_llf,stats.yeojohnson_normmax
stats.gaussian_kde_evaluate,stats.gaussian_kde_logpdf,stats.gaussian_kde_inv_cov,stats.gaussian_kde_covariance_factor
stats.gaussian_kde_scotts_factor,stats.gaussian_kde_silverman_factor
"""


def fn_samples_find(name: String) raises -> Int:
    """The rule of statistic `name`, -1 for a function without one here."""
    var row = String("")
    return SAMPLES_FIRST if rule_row(SAMPLE_NAMES, name, row) >= 0 else -1


def fn_samples_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if fn_samples_find(name) < 0:
        return String("")
    if name == "stats.ttest_ind" or name == "stats.f_oneway" or name == "stats.alexandergovern":
        return (String(". Its rule serves the samples with nan_policy='propagate' and no trimming or resampling; the p-value where its ")
                + "degrees of freedom are not made of the data")
    if name.endswith("quantile") or name.endswith("percentile") or name.endswith("median") or name == "stats.iqr":
        return (String(". Its rule serves the values at one quantile given as a number, with method 'linear', 'lower', 'higher' or ")
                + "'midpoint', no weights and no NaN")
    if name == "stats.boxcox_normmax":
        return String(". Its rule serves method='mle'")
    if name == "stats.anderson":
        return String(". Its rule serves the statistic of dist='norm' and 'expon'")
    if name == "stats.differential_entropy":
        return String(". Its rule serves the methods 'vasicek', 'van es', 'ebrahimi' and 'auto'")
    return String(". Its rule serves real samples with nan_policy='propagate' and no resampling")


# ================================================================================================ the samples
def _axes(call: RuleCall, rank: Int, default: Int) -> List[Int]:
    """The reduced axes, counted from 0 and ascending: `axis` as given, None every one, `default` where it is not named (-1:
    every one). Empty: an axis the array has not."""
    var axes = call.whole_list("axis")
    if len(axes) == 0:
        if call.named("axis") or default < 0:
            for k in range(rank):  # small-loop(the array's axes: at most 8)
                axes.append(k)
        else:
            axes.append(default)
    var marked = List[Bool](length=rank, fill=False)
    for k in range(len(axes)):  # small-loop(the reduced axes)
        var a = axes[k] + rank if axes[k] < 0 else axes[k]
        if a < 0 or a >= rank:
            return List[Int]()
        marked[a] = True
    var sorted_axes = List[Int]()
    for k in range(rank):  # small-loop(the array's axes)
        if marked[k]:
            sorted_axes.append(k)
    return sorted_axes^


def _lines(call: RuleCall, mut s: RuleStatement, v: Int, default: Int) raises -> Int:
    """v with the reduced axes merged into its last one: (the others in order, n); -1 for an axis it has not."""
    var rank = s.p.rank(v)
    if rank < 1:
        return -1
    var axes = _axes(call, rank, default)
    if len(axes) == 0:
        return -1
    var order = List[Int]()
    var dims = List[Int]()
    var n = 1
    var at = 0
    for k in range(rank):  # small-loop(the array's axes)
        if at < len(axes) and axes[at] == k:
            at += 1
            n *= s.p.dim(v, k)
        else:
            order.append(k)
            dims.append(s.p.dim(v, k))
    for k in range(len(axes)):  # small-loop(the reduced axes)
        order.append(axes[k])
    dims.append(n)
    var moved = s.p.permute(v, order)
    return s.p.reshape(moved, dims)


def _end(s: RuleStatement, v: Int) -> List[Int]:
    """v's last axis, as the list a sum takes."""
    var one: List[Int] = [s.p.rank(v) - 1]
    return one^


def _total(mut s: RuleStatement, v: Int) raises -> Int:
    var last = _end(s, v)
    return s.p.sum(v, last)


def _average(mut s: RuleStatement, v: Int) raises -> Int:
    var last = _end(s, v)
    return s.mean(v, last)


def _centred(mut s: RuleStatement, v: Int) raises -> Int:
    var middle = _average(s, v)
    return s.p.sub(v, middle)


def _squares(mut s: RuleStatement, v: Int) raises -> Int:
    """The sum of the squared deviations."""
    var d = _centred(s, v)
    var each = s.p.mul(d, d)
    return _total(s, each)


def _extent(s: RuleStatement, v: Int) -> Int:
    return s.p.dim(v, -1)


def _ranked(mut s: RuleStatement, v: Int) raises -> Int:
    """v with every line in ascending order."""
    var dims = s.p.dims(v)
    var n = dims[len(dims) - 1]
    var rows = s.p.reshape(v, [s.p.shapes[v].count() // n, n])
    var ordered = s.sorted(rows)
    return s.p.reshape(ordered, dims)


def _still(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """An output no argument moves (a number of observations): its gradient is 0 in each, and said to be."""
    var y = s.p.line(s.answer)
    for k in range(len(s.given)):  # small-loop(the node's array arguments)
        var none = s.p.scale(s.given[k], Float32(0))
        y = s.p.add(y, s.total(none))
    return y


def _plain(call: RuleCall) -> Bool:
    """No NaN is left out and nothing is resampled."""
    return call.text("nan_policy", String("propagate")) != "omit"


def _side(call: RuleCall) -> String:
    return call.text("alternative", String("two-sided")).lower()


def _tail_of(call: RuleCall, mut s: RuleStatement, statistic: Int, law: String, df: Int) raises -> Int:
    """The p-value of a statistic whose law is symmetric about 0, for the test's alternative: `law` 'stdtr' (Student's t with
    `df` degrees of freedom) or 'ndtr' (the normal law, `df` -1)."""
    var side = _side(call)
    var at = statistic
    if side == "greater":
        at = s.p.scale(statistic, Float32(-1))
    elif side != "less":
        at = s.p.scale(s.p.abs(statistic), Float32(-1))
    var args = List[Int]()
    if df >= 0:
        args.append(df)
    args.append(at)
    var tail = s.special(law, args)
    return s.p.scale(tail, Float32(2)) if side != "greater" and side != "less" else tail


# ================================================================================================ the statements
def fn_samples_state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula (module note); -1: no rule for these arguments."""
    var name = call.name.copy()
    if not _plain(call):
        return -1
    if name.startswith("stats.ttest"):
        return _t_tests(call, s, name)
    if (name == "stats.pearsonr" or name == "stats.pointbiserialr" or name == "stats.linregress"
            or name == "stats.pearsonr_confidence_interval"):
        return _pairs(call, s, name)
    if (name == "stats.f_oneway" or name == "stats.levene" or name == "stats.bartlett" or name == "stats.alexandergovern"
            or name == "stats.obrientransform"):
        return _groups(call, s, name)
    if (name == "stats.chisquare" or name == "stats.power_divergence" or name == "stats.chi2_contingency"
            or name.startswith("stats.contingency.")):
        return _tables(call, s, name)
    if name == "stats.combine_pvalues":
        return _combined(call, s)
    if (name == "stats.skewtest" or name == "stats.kurtosistest" or name == "stats.normaltest" or name == "stats.jarque_bera"):
        return _shape_tests(call, s, name)
    if name == "stats.anderson" or name == "stats.cramervonmises":
        return _against_a_law(call, s, name)
    if name == "stats.gstd" or name == "stats.gzscore" or name == "stats.zmap" or name.startswith("stats.kstat"):
        return _cumulants(call, s, name)
    if name.startswith("stats.circ") or name == "stats.directional_stats":
        return _directions(call, s, name)
    if name.startswith("stats.boxcox") or name.startswith("stats.yeojohnson"):
        return _power_transforms(call, s, name)
    if name.startswith("stats.gaussian_kde_"):
        return _kernels(call, s, name)
    if name == "stats.bayes_mvs" or name == "stats.mvsdist":
        return _posteriors(call, s, name)
    if name == "stats.entropy" or name == "stats.differential_entropy":
        return _entropies(call, s, name)
    if name == "stats.expectile":
        return _expectile(call, s)
    if name == "stats.wasserstein_distance" or name == "stats.energy_distance":
        return _distances(call, s, name == "stats.energy_distance")
    if name == "stats.theilslopes":
        return _median_slope(call, s)
    if name == "stats.lmoment":
        return _l_moments(call, s)
    return _ordered(call, s, name)


# ------------------------------------------------------------------------------------------------ t tests
def _t_tests(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    if name == "stats.ttest_ind_from_stats":
        var names: List[String] = [String("m"), String("s"), String("n"), String("u"), String("v"), String("w")]
        var given: List[String] = [String("mean1"), String("std1"), String("nobs1"), String("mean2"), String("std2"), String("nobs2")]
        var values = List[Int]()
        for k in range(6):  # small-loop(the six summaries)
            values.append(s.number_or(call, given[k], 0.0))
        var equal = call.truth("equal_var", True)
        var spread = (String("sqrt(((n-1)*s*s+(w-1)*v*v)/(n+w-2)*(1/n+1/w))") if equal
                      else String("sqrt(s*s/n+v*v/w)"))
        var t = s.formula(String("(m-u)/") + spread, names, values)
        if call.output == 0:
            return t
        if call.output != 1:
            return -1
        var free = s.formula(String("n+w-2") if equal else
                             String("P=s*s/n;Q=v*v/w;(P+Q)*(P+Q)/(P*P/(n-1)+Q*Q/(w-1))"), names, values)
        return _tail_of(call, s, t, String("stdtr"), free)
    if name == "stats.ttest_confidence_interval":
        var df = s.arg(String("df"))
        var error = s.arg(String("standard_error"))
        var middle = s.arg(String("estimate"))
        if df < 0 or error < 0 or middle < 0:
            return -1
        var level = call.real("confidence_level", 0.95)
        var side = _side(call)
        var one = side == "less" or side == "greater"
        if (side == "less" and call.output == 0) or (side == "greater" and call.output == 1):
            return -1  # (an infinite end)
        var q = s.special(String("stdtrit"), [df, s.constant(level if one else 0.5 + 0.5 * level)])
        var width = s.p.mul(q, error)
        return s.p.sub(middle, width) if call.output == 0 else s.p.add(middle, width)
    if name == "stats.ttest_ind":
        return _two_samples(call, s)
    var a = s.arg(String("a"))
    if a < 0:
        return -1
    var expected = -1
    if name == "stats.ttest_rel":
        var b = s.arg(String("b"))
        if b < 0 or s.p.rank(b) != s.p.rank(a):
            return -1
        a = s.p.sub(a, b)
    var x = _lines(call, s, a, 0)
    if x < 0:
        return -1
    var n = _extent(s, x)
    if n < 2:
        return -1
    var middle = _average(s, x)
    if name == "stats.ttest_1samp":
        expected = s.number_or(call, String("popmean"), 0.0)
        if s.p.shapes[expected].count() != 1:
            if s.p.shapes[expected].count() != s.p.shapes[middle].count():
                return -1
            expected = s.p.reshape(expected, s.p.dims(middle))
        else:
            expected = s.p.reshape(expected, [1])
    if call.output == 2:
        return _still(call, s)
    if call.output == 4:
        return middle if expected < 0 else s.p.add(middle, s.p.scale(expected, Float32(0)))
    var variance = s.p.scale(_squares(s, x), Float32(1.0 / (Float64(n - 1) * Float64(n))))
    var error = s.p.sqrt(variance)
    if call.output == 3:
        return error if expected < 0 else s.p.add(error, s.p.scale(expected, Float32(0)))
    var above = middle if expected < 0 else s.p.sub(middle, expected)
    var t = s.p.div(above, error)
    if call.output == 0:
        return t
    return _tail_of(call, s, t, String("stdtr"), s.constant(Float64(n - 1)))


def _two_samples(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var a = s.arg(String("a"))
    var b = s.arg(String("b"))
    if a < 0 or b < 0 or call.at("method") >= 0 or call.real("trim", 0.0) != 0.0 or s.p.rank(a) != s.p.rank(b):
        return -1
    var x = _lines(call, s, a, 0)
    var y = _lines(call, s, b, 0)
    if x < 0 or y < 0:
        return -1
    var n = Float64(_extent(s, x))
    var m = Float64(_extent(s, y))
    var middle_x = _average(s, x)
    var middle_y = _average(s, y)
    var apart = s.p.sub(middle_x, middle_y)
    if call.output == 4:
        return apart
    var sx = _squares(s, x)
    var sy = _squares(s, y)
    var squared: Int
    var df: Int
    if call.truth("equal_var", True):
        if call.output == 2:
            return _still(call, s)
        var both = s.p.add(sx, sy)
        squared = s.p.scale(both, Float32((1.0 / n + 1.0 / m) / (n + m - 2.0)))
        df = s.constant(n + m - 2.0)
    else:
        var vx = s.p.scale(sx, Float32(1.0 / (n * (n - 1.0))))
        var vy = s.p.scale(sy, Float32(1.0 / (m * (m - 1.0))))
        squared = s.p.add(vx, vy)
        var under_x = s.p.scale(s.p.mul(vx, vx), Float32(1.0 / (n - 1.0)))
        var under_y = s.p.scale(s.p.mul(vy, vy), Float32(1.0 / (m - 1.0)))
        df = s.p.div(s.p.mul(squared, squared), s.p.add(under_x, under_y))
        if call.output == 2:
            return df
    var error = s.p.sqrt(squared)
    if call.output == 3:
        return error
    var t = s.p.div(apart, error)
    if call.output == 0:
        return t
    return _tail_of(call, s, t, String("stdtr"), df)


# ------------------------------------------------------------------------------------------------ pairs
def _pairs(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    if call.at("method") >= 0:
        return -1
    if name == "stats.pearsonr_confidence_interval":
        var r = s.number_or(call, String("statistic"), 0.0)
        var n = s.number_or(call, String("n"), 0.0)
        var side = _side(call)
        var one = side == "less" or side == "greater"
        if (side == "less" and call.output == 0) or (side == "greater" and call.output == 1):
            return _still(call, s)  # (the end -1 or 1)
        var level = call.real("confidence_level", 0.95)
        var share = s.constant(level if one else 0.5 + 0.5 * level)
        var sign = String("-") if call.output == 0 else String("+")
        return s.formula(String("tanh(0.5*log((1+r)/(1-r))") + sign + "ndtri(c)/sqrt(n-3))",
                         [String("r"), String("n"), String("c")], [r, n, share])
    var a = s.arg(String("x"))
    var b = s.arg(String("y"))
    if a < 0 or b < 0 or s.p.rank(a) != s.p.rank(b):
        return -1
    if name == "stats.pearsonr" and call.output == 2:
        return _still(call, s)
    var x = _lines(call, s, a, 0)
    var y = _lines(call, s, b, 0)
    if x < 0 or y < 0 or _extent(s, x) != _extent(s, y):
        return -1
    var n = Float64(_extent(s, x))
    var dx = _centred(s, x)
    var dy = _centred(s, y)
    var sxx = _total(s, s.p.mul(dx, dx))
    var syy = _total(s, s.p.mul(dy, dy))
    var sxy = _total(s, s.p.mul(dx, dy))
    var r = s.formula(String("b/(sqrt(a)*sqrt(c))"), [String("a"), String("b"), String("c")], [sxx, sxy, syy])
    if name != "stats.linregress":
        if call.output == 0:
            return r
        # r's tail under the beta law of shape n / 2 - 1 on (-1, 1)
        var side = _side(call) if name == "stats.pearsonr" else String("two-sided")
        var shape = s.constant(0.5 * n - 1.0)
        var text = String("0.5*(1-abs(r))")
        if side == "greater":
            text = String("0.5*(1-r)")
        elif side == "less":
            text = String("0.5*(1+r)")
        var at = s.formula(text, [String("r")], [r])
        var tail = s.special(String("betainc"), [shape, shape, at])
        return tail if side == "greater" or side == "less" else s.p.scale(tail, Float32(2))
    var slope = s.p.div(sxy, sxx)
    if call.output == 0:
        return slope
    var middle_x = _average(s, x)
    if call.output == 1:
        return s.p.sub(_average(s, y), s.p.mul(slope, middle_x))
    if call.output == 2:
        return r
    if call.output == 3:
        var t = s.formula(String("r*sqrt(d)/sqrt((1-r)*(1+r))"), [String("r"), String("d")], [r, s.constant(n - 2.0)])
        return _tail_of(call, s, t, String("stdtr"), s.constant(n - 2.0))
    var error = s.formula(String("sqrt((c-b*b/a)/a/d)"), [String("a"), String("b"), String("c"), String("d")],
                          [sxx, sxy, syy, s.constant(n - 2.0)])
    if call.output == 4:
        return error
    if call.output != 5:
        return -1
    return s.formula(String("e*sqrt(a/n+m*m)"), [String("e"), String("a"), String("m"), String("n")],
                     [error, sxx, middle_x, s.constant(n)])


# ------------------------------------------------------------------------------------------------ groups
def _groups(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    var samples = s.items(String("samples"))
    var k = len(samples)
    if k < 1:
        return -1
    if name == "stats.obrientransform":
        var own = call.output - 1  # (the list's item j is number j + 1: autograd/function_node.mojo `fn_outputs`)
        if own < 0 or own >= k:
            return -1
        var line = s.p.line(samples[own])
        var n = Float64(_extent(s, line))
        var d = _centred(s, line)
        var squares = s.p.mul(d, d)
        var total = _total(s, squares)
        var first = s.p.scale(squares, Float32((n - 1.5) * n / ((n - 1.0) * (n - 2.0))))
        var second = s.p.scale(total, Float32(0.5 / ((n - 1.0) * (n - 2.0))))
        var y = s.p.sub(first, second)
        for j in range(k):  # small-loop(the samples: another one does not move this one's transform)
            if j != own:
                y = s.p.add(y, s.total(s.p.scale(samples[j], Float32(0))))
        return y
    if k < 2 or call.output > 1:
        return -1
    var groups = List[Int]()
    var sizes = List[Float64]()
    var whole = 0.0
    for j in range(k):  # small-loop(the samples)
        if s.p.rank(samples[j]) != s.p.rank(samples[0]):
            return -1
        var x = _lines(call, s, samples[j], 0)
        if x < 0:
            return -1
        if name == "stats.levene":
            x = _from_centre(call, s, x)
            if x < 0:
                return -1
        groups.append(x)
        sizes.append(Float64(_extent(s, x)))
        whole += sizes[j]
    var many = Float64(k)
    var means = List[Int]()
    var squares = List[Int]()
    for j in range(k):  # small-loop(the samples)
        means.append(_average(s, groups[j]))
        squares.append(_squares(s, groups[j]))
    if name == "stats.bartlett":
        return _bartlett(call, s, squares, sizes, whole)
    if name == "stats.alexandergovern" or (name == "stats.f_oneway" and not call.truth("equal_var", True)):
        return _unequal(call, s, means, squares, sizes, name == "stats.f_oneway")
    # the sums between and within the groups
    var middle = s.p.scale(means[0], Float32(sizes[0] / whole))
    var within = squares[0]
    for j in range(1, k):  # small-loop(the samples)
        middle = s.p.add(middle, s.p.scale(means[j], Float32(sizes[j] / whole)))
        within = s.p.add(within, squares[j])
    var between = -1
    for j in range(k):  # small-loop(the samples)
        var d = s.p.sub(means[j], middle)
        var part = s.p.scale(s.p.mul(d, d), Float32(sizes[j]))
        between = part if between < 0 else s.p.add(between, part)
    var ratio = s.p.div(between, within)
    var statistic = s.p.scale(ratio, Float32((whole - many) / (many - 1.0)))
    if call.output == 0:
        return statistic
    return s.special(String("fdtrc"), [s.constant(many - 1.0), s.constant(whole - many), statistic])


def _from_centre(call: RuleCall, mut s: RuleStatement, x: Int) raises -> Int:
    """Levene's distances: each value from its sample's median, mean or trimmed mean."""
    var word = call.text("center", String("median"))
    var centre: Int
    if word == "mean":
        centre = _average(s, x)
    else:
        var n = _extent(s, x)
        var ordered = _ranked(s, x)
        if word == "median":
            centre = _between(s, ordered, n // 2, (n - 1) // 2, 0.5)
        elif word == "trimmed":
            var cut = Int(call.real("proportiontocut", 0.05) * Float64(n))
            if n - 2 * cut < 1:
                return -1
            centre = _average(s, s.p.narrow(ordered, -1, cut, n - 2 * cut))
        else:
            return -1
    return s.p.abs(s.p.sub(x, centre))


def _bartlett(call: RuleCall, mut s: RuleStatement, squares: List[Int], sizes: List[Float64], whole: Float64) raises -> Int:
    var k = Float64(len(sizes))
    var total = squares[0]
    var logs = -1
    var inverse = 0.0
    for j in range(len(sizes)):  # small-loop(the samples)
        if j > 0:
            total = s.p.add(total, squares[j])
        var free = sizes[j] - 1.0
        inverse += 1.0 / free
        var part = s.p.scale(s.log(s.p.scale(squares[j], Float32(1.0 / free))), Float32(free))
        logs = part if logs < 0 else s.p.add(logs, part)
    var pooled = s.p.scale(s.log(s.p.scale(total, Float32(1.0 / (whole - k)))), Float32(whole - k))
    var correction = 1.0 + (inverse - 1.0 / (whole - k)) / (3.0 * (k - 1.0))
    var statistic = s.p.scale(s.p.sub(pooled, logs), Float32(1.0 / correction))
    if call.output == 0:
        return statistic
    return s.special(String("chdtrc"), [s.constant(k - 1.0), statistic])


def _unequal(call: RuleCall, mut s: RuleStatement, means: List[Int], squares: List[Int], sizes: List[Float64],
             welch: Bool) raises -> Int:
    """Welch's analysis of variance and Alexander and Govern's test: means weighted by the inverse of their variances."""
    var k = len(sizes)
    var many = Float64(k)
    var weights = List[Int]()
    var total = -1
    var sums = -1
    for j in range(k):  # small-loop(the samples)
        var one = s.p.number(squares[j], Float32(sizes[j] * (sizes[j] - 1.0)))
        weights.append(s.p.div(one, squares[j]))
        var part = s.p.mul(weights[j], means[j])
        total = weights[j] if total < 0 else s.p.add(total, weights[j])
        sums = part if sums < 0 else s.p.add(sums, part)
    var middle = s.p.div(sums, total)
    var statistic = -1
    var lost = -1
    for j in range(k):  # small-loop(the samples)
        var d = s.p.sub(means[j], middle)
        var t2 = s.p.mul(weights[j], s.p.mul(d, d))  # the square of the sample's t
        if welch:
            statistic = t2 if statistic < 0 else s.p.add(statistic, t2)
            var share = s.formula(String("(1-w/t)*(1-w/t)/n"), [String("w"), String("t"), String("n")],
                                  [weights[j], total, s.constant(sizes[j] - 1.0)])
            lost = share if lost < 0 else s.p.add(lost, share)
        else:
            # z^2 of the normalizing transform, a polynomial of C = a log(1 + t^2 / v), a = v - 1/2, b = 48 a^2
            var z2 = s.formula(String("A=v-0.5;B=48*A*A;C=A*log1p(t/v);Q=1+(C+3)/B-(((4*C+33)*C+240)*C+855)/(10*B*B+8*B*C*C+1000*B);C*Q*Q"),
                               [String("t"), String("v")], [t2, s.constant(sizes[j] - 1.0)])
            statistic = z2 if statistic < 0 else s.p.add(statistic, z2)
    if not welch:
        if call.output == 0:
            return statistic
        return s.special(String("chdtrc"), [s.constant(many - 1.0), statistic])
    var under = s.formula(String("(k-1)*(1+2*(k-2)/(k*k-1)*l)"), [String("k"), String("l")], [s.constant(many), lost])
    var f = s.p.div(statistic, under)
    if call.output == 0:
        return f
    var df = s.formula(String("(k*k-1)/(3*l)"), [String("k"), String("l")], [s.constant(many), lost])
    return s.special(String("fdtrc"), [s.constant(many - 1.0), df, f])


# ------------------------------------------------------------------------------------------------ frequencies
def _divergence_power(call: RuleCall, mut power: Float64) -> Bool:
    """lambda_ as a number: the names of the Cressie-Read family."""
    power = 1.0
    if call.at("lambda_") < 0:
        return True
    if not call.is_text("lambda_"):
        power = call.real("lambda_", 1.0)
        return True
    var word = call.text("lambda_", String(""))
    if word == "pearson":
        return True
    if word == "log-likelihood":
        power = 0.0
    elif word == "freeman-tukey":
        power = -0.5
    elif word == "mod-log-likelihood":
        power = -1.0
    elif word == "neyman":
        power = -2.0
    elif word == "cressie-read":
        power = 2.0 / 3.0
    else:
        return False
    return True


def _divergence_terms(mut s: RuleStatement, observed: Int, expected: Int, power: Float64) raises -> Int:
    var names: List[String] = [String("o"), String("e"), String("l")]
    var values: List[Int] = [observed, expected, s.constant(power)]
    if power == 1.0:
        return s.formula(String("(o-e)*(o-e)/e"), names, values)
    if power == 0.0:
        if s.wants(String("f_obs")) or s.wants(String("observed")):
            # (o log o is 0 at 0, and its slope there is infinite; in e the term stands still)
            s.refuse(s.p.compare(RULE_EQ, observed, s.p.number(observed, Float32(0))),
                     String("a count is 0, where the slope of o log(o / e) is infinite"))
        return s.formula(String("where(eq(o,0),0,2*o*log(o/e))"), names, values)
    if power == -1.0:
        return s.formula(String("2*e*log(e/o)"), names, values)
    # (o (o / e)^l written as e (o / e)^(l + 1): at a count of 0 no factor is 0 times an infinity)
    return s.formula(String("2/(l*(l+1))*(e*pow(o/e,l+1)-o)"), names, values)


def _expected_table(mut s: RuleStatement, observed: Int) raises -> Int:
    """The product of the margins over the total to the power ndim - 1."""
    var rank = s.p.rank(observed)
    var every = List[Int]()
    for k in range(rank):  # small-loop(the table's axes)
        every.append(k)
    var total = s.p.sum(observed, every)
    var made = -1
    for k in range(rank):  # small-loop(the table's axes)
        var others = List[Int]()
        for j in range(rank):  # small-loop(as above)
            if j != k:
                others.append(j)
        var margin = s.p.sum(observed, others)
        made = margin if made < 0 else s.p.div(s.p.mul(made, margin), total)
    return _spread(s.p, made, s.p.dims(observed))


def _tables(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    var power = 1.0
    if name == "stats.contingency.margins":
        var a = s.arg(String("a"))
        var own = call.output - 1  # (the list's item j is number j + 1: autograd/function_node.mojo `fn_outputs`)
        if a < 0 or own < 0 or own >= s.p.rank(a):
            return -1
        var others = List[Int]()
        for j in range(s.p.rank(a)):  # small-loop(the table's axes)
            if j != own:
                others.append(j)
        return s.p.sum(a, others)
    if name == "stats.chi2_contingency" or name == "stats.contingency.expected_freq":
        var observed = s.arg(String("observed"))
        if observed < 0 or s.p.rank(observed) < 1 or not _divergence_power(call, power) or call.at("method") >= 0:
            return -1
        var expected = _expected_table(s, observed)
        if name == "stats.contingency.expected_freq" or call.output == 3:
            return expected
        var rank = s.p.rank(observed)
        var dof = s.p.shapes[observed].count() + rank - 1
        for k in range(rank):  # small-loop(the table's axes)
            dof -= s.p.dim(observed, k)
        if call.output > 1 or dof == 0:
            return -1
        if dof == 1 and call.truth("correction", True):
            # Yates: each count up to 1/2 towards the expected one
            observed = s.formula(String("D=e-o;o+where(lt(abs(D),0.5),D,0.5*sign(D))"), [String("o"), String("e")],
                                 [observed, expected])
        var statistic = s.total(_divergence_terms(s, observed, expected, power))
        if call.output == 0:
            return statistic
        return s.special(String("chdtrc"), [s.constant(Float64(dof)), statistic])
    var o = s.arg(String("f_obs"))
    if o < 0 or call.output > 1 or not _divergence_power(call, power):
        return -1
    var x = _lines(call, s, o, 0)
    if x < 0:
        return -1
    var e = s.arg(String("f_exp"))
    if e >= 0:
        if s.p.rank(e) != s.p.rank(o):
            return -1
        e = _lines(call, s, e, 0)
        if e < 0:
            return -1
    else:
        e = _average(s, x)
    var terms = _divergence_terms(s, x, e, power)
    var statistic = _total(s, terms)
    if call.output == 0:
        return statistic
    var df = Float64(_extent(s, terms)) - 1.0 - call.real("ddof", 0.0)
    return s.special(String("chdtrc"), [s.constant(df), statistic])


def _combined(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var given = s.arg(String("pvalues"))
    if given < 0 or call.output > 1:
        return -1
    var x = _lines(call, s, given, 0)
    if x < 0:
        return -1
    var k = Float64(_extent(s, x))
    var how = call.text("method", String("fisher"))
    var one: List[String] = [String("p")]
    if how == "fisher":
        var statistic = s.p.scale(_total(s, s.log(x)), Float32(-2))
        if call.output == 0:
            return statistic
        return s.special(String("chdtrc"), [s.constant(2.0 * k), statistic])
    if how == "pearson":
        var statistic = s.p.scale(_total(s, s.formula(String("log1p(-p)"), one, [x])), Float32(2))
        if call.output == 0:
            return statistic
        return s.special(String("chdtr"), [s.constant(2.0 * k), s.p.scale(statistic, Float32(-1))])
    if how == "mudholkar_george":
        var statistic = _total(s, s.formula(String("log1p(-p)-log(p)"), one, [x]))
        if call.output == 0:
            return statistic
        var at = s.formula(String("-t*0.3183098861837907*sqrt(3/k*(5*k+4)/(5*k+2))"), [String("t"), String("k")],
                           [statistic, s.constant(k)])
        return s.special(String("stdtr"), [s.constant(5.0 * k + 4.0), at])
    if how == "tippett":
        var last = _end(s, x)
        var least = s.p.scale(s.p.largest(s.p.scale(x, Float32(-1)), last), Float32(-1))
        if call.output == 0:
            return least
        return s.formula(String("-expm1(k*log1p(-t))"), [String("t"), String("k")], [least, s.constant(k)])
    if how != "stouffer":
        return -1
    var z = s.p.scale(s.special(String("ndtri"), [x]), Float32(-1))
    var w = s.arg(String("weights"))
    var statistic: Int
    if w < 0:
        statistic = s.formula(String("t/sqrt(k)"), [String("t"), String("k")], [_total(s, z), s.constant(k)])
    else:
        if s.p.rank(w) != s.p.rank(given):
            return -1
        var weights = _lines(call, s, w, 0)
        if weights < 0:
            return -1
        var size = s.p.sqrt(_total(s, s.p.mul(weights, weights)))
        statistic = s.p.div(_total(s, s.p.mul(weights, z)), size)
    if call.output == 0:
        return statistic
    return s.special(String("ndtr"), [s.p.scale(statistic, Float32(-1))])


# ------------------------------------------------------------------------------------------------ the tests of a shape
def _standard_moment(mut s: RuleStatement, x: Int, order: Int) raises -> Int:
    """The third or fourth moment about the mean over the variance's power."""
    var d = _centred(s, x)
    var second = _average(s, s.p.mul(d, d))
    var high = _average(s, s.p.whole_power(d, order))
    var under = s.p.mul(second, second) if order == 4 else s.p.mul(second, s.p.sqrt(second))
    return s.p.div(high, under)


def _shape_tests(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    var bera = name == "stats.jarque_bera"
    var a = s.arg(String("x") if bera else String("a"))
    if a < 0 or call.output > 1:
        return -1
    var x = _lines(call, s, a, -1 if bera else 0)
    if x < 0:
        return -1
    var n = s.constant(Float64(_extent(s, x)))
    if bera:
        var g = _standard_moment(s, x, 3)
        var b = _standard_moment(s, x, 4)
        var statistic = s.formula(String("n/6*(g*g+0.25*(b-3)*(b-3))"), [String("g"), String("b"), String("n")], [g, b, n])
        return statistic if call.output == 0 else s.special(String("chdtrc"), [s.constant(2.0), statistic])
    var statistic = -1
    if name != "stats.kurtosistest":
        # D'Agostino (1970): the skewness g as a normal score, delta asinh(y / alpha)
        var g = _standard_moment(s, x, 3)
        statistic = s.formula(
            String("B=3*(n*n+27*n-70)*(n+1)*(n+3)/((n-2)*(n+5)*(n+7)*(n+9));W=sqrt(2*(B-1))-1;")
            + "Y=g*sqrt((n+1)*(n+3)/(6*(n-2)));asinh(Y*sqrt(0.5*(W-1)))/sqrt(0.5*log(W))",
            [String("g"), String("n")], [g, n])
        var level = s.p.compare(RULE_EQ, g, s.p.number(g, Float32(0)))
        s.refuse(level, String("the skewness is exactly 0, where the function takes a transformed value of 1"))
    if name != "stats.skewtest":
        # Anscombe and Glynn (1983)
        var b = _standard_moment(s, x, 4)
        var z = s.formula(
            String("E=3*(n-1)/(n+1);V=24*n*(n-2)*(n-3)/((n+1)*(n+1)*(n+3)*(n+5));X=(b-E)/sqrt(V);")
            + "S=6*(n*n-5*n+2)/((n+7)*(n+9))*sqrt(6*(n+3)*(n+5)/(n*(n-2)*(n-3)));"
            + "A=6+8/S*(2/S+sqrt(1+4/(S*S)));D=1+X*sqrt(2/(A-4));"
            + "(1-2/(9*A)-sign(D)*pow((1-2/A)/abs(D),0.3333333333333333))/sqrt(2/(9*A))",
            [String("b"), String("n")], [b, n])
        statistic = z if statistic < 0 else s.p.add(s.p.mul(statistic, statistic), s.p.mul(z, z))
    if call.output == 0:
        return statistic
    if name == "stats.normaltest":
        return s.special(String("chdtrc"), [s.constant(2.0), statistic])
    return _tail_of(call, s, statistic, String("ndtr"), -1)


def _against_a_law(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    if call.output != 0:
        return -1  # (a p-value read from a table or a series)
    if name == "stats.anderson":
        var x = s.arg(String("x"))
        var dist = call.text("dist", String("norm"))
        if x < 0 or (dist != "norm" and dist != "expon"):
            return -1
        var line = s.p.line(x)
        var n = _extent(s, line)
        var ordered = _ranked(s, line)
        var middle = _average(s, line)
        var standard: Int
        var logs_below: Int
        var logs_above: Int
        if dist == "norm":
            var deviation = s.p.sqrt(s.p.scale(_squares(s, line), Float32(1.0 / Float64(n - 1))))
            standard = s.p.div(s.p.sub(ordered, middle), deviation)
            logs_below = s.special(String("log_ndtr"), [standard])
            logs_above = s.special(String("log_ndtr"), [s.p.scale(standard, Float32(-1))])
        else:
            standard = s.p.div(ordered, middle)
            logs_below = s.formula(String("log(-expm1(-z))"), [String("z")], [standard])
            logs_above = s.p.scale(standard, Float32(-1))
        var turned = s.p.flip(logs_above, [0])
        var places = _counting(s.p, n)
        var weights = s.p.scale(s.p.add(s.p.scale(places, Float32(2)), s.p.number(places, Float32(1))), Float32(-1.0 / Float64(n)))
        return s.total(s.p.mul(s.p.add(logs_below, turned), weights))
    # Cramer and von Mises: 1 / (12 n) + sum ((2 i - 1) / (2 n) - F(x_i))^2 over the sorted sample
    var given = s.arg(String("rvs"))
    var law = call.text("cdf", String(""))
    var row = String("")
    if given < 0 or rule_row(LAW_RULES, law, row) < 0 or s.arg(String("args")) >= 0:
        return -1
    var x = _lines(call, s, given, 0)
    if x < 0:
        return -1
    var n = _extent(s, x)
    var ordered = _ranked(s, x)
    var names = rule_array_names(rule_cut(row, ord("|"))[1])
    names.append(String("loc"))
    names.append(String("scale"))
    var at = call.at("args")
    var count = 0 if at < 0 else len(call.values[at].numbers)
    if count > len(names) or count < len(names) - 2:
        return -1
    var keys: List[String] = [String("x")]
    var args: List[Int] = [ordered]
    for j in range(count):  # small-loop(the law's parameters)
        keys.append(names[j].copy())
        args.append(s.constant(call.values[at].numbers[j]))
    var below = s.call(String("stats.") + law + ".cdf", keys, args, s.p.dims(ordered))
    var places = _counting(s.p, n)
    var middle = s.p.scale(s.p.add(places, s.p.number(places, Float32(0.5))), Float32(1.0 / Float64(n)))
    var off = s.p.sub(below, middle)
    return _total(s, s.p.mul(off, off))


# ------------------------------------------------------------------------------------------------ cumulants and scores
def _cumulants(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    if name == "stats.zmap" or name == "stats.gzscore":
        # each value keeps its place: the reduced axis keeps length 1
        var from_these = s.arg(String("compare") if name == "stats.zmap" else String("a"))
        if from_these < 0:
            return -1
        if name == "stats.gzscore":
            from_these = s.log(from_these)
        var axes = _axes(call, s.p.rank(from_these), 0)
        if len(axes) == 0:
            return -1
        var n = 1
        for k in range(len(axes)):  # small-loop(the reduced axes)
            n *= s.p.dim(from_these, axes[k])
        var middle = s.mean(from_these, axes)
        var d = s.p.sub(from_these, middle)
        var total = s.p.sum(s.p.mul(d, d), axes)
        var deviation = s.p.sqrt(s.p.scale(total, Float32(1.0 / (Float64(n) - call.real("ddof", 0.0)))))
        var scores = from_these
        if name == "stats.zmap":
            scores = s.arg(String("scores"))
            if scores < 0:
                return -1
            if s.p.rank(scores) != s.p.rank(from_these):
                if len(axes) != s.p.rank(from_these):
                    return -1
                middle = s.p.line(middle)
                deviation = s.p.line(deviation)
        return s.p.div(s.p.sub(scores, middle), deviation)
    var a = s.arg(String("a") if name == "stats.gstd" else String("data"))
    if a < 0 or call.output != 0:
        return -1
    var x = _lines(call, s, a, 0 if name == "stats.gstd" else -1)
    if x < 0:
        return -1
    var n = Float64(_extent(s, x))
    if name == "stats.gstd":
        var logs = s.log(x)
        var variance = s.p.scale(_squares(s, logs), Float32(1.0 / (n - call.real("ddof", 1.0))))
        return s.exp(s.p.sqrt(variance))
    var order = call.whole("n", 2)
    var variance_of = name == "stats.kstatvar"
    if order < 1 or order > (2 if variance_of else 4):
        return -1
    if order == 1 and not variance_of:
        return _average(s, x)
    var d = _centred(s, x)
    var names: List[String] = [String("n"), String("A"), String("B"), String("C")]
    var second = _total(s, s.p.mul(d, d))
    var third = _total(s, s.p.whole_power(d, 3))
    var fourth = _total(s, s.p.whole_power(d, 4))
    var values: List[Int] = [s.constant(n), second, third, fourth]
    var k4 = String("(n*(n+1)*C-3*(n-1)*A*A)/((n-1)*(n-2)*(n-3))")
    if variance_of:
        if order == 1:
            return s.formula(String("A/(n*(n-1))"), names, values)
        return s.formula(String("K=A/(n-1);(2*n*K*K+(n-1)*") + k4 + ")/(n*(n+1))", names, values)
    if order == 2:
        return s.formula(String("A/(n-1)"), names, values)
    if order == 3:
        return s.formula(String("n*B/((n-1)*(n-2))"), names, values)
    return s.formula(k4, names, values)


# ------------------------------------------------------------------------------------------------ directions
def _directions(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    var given = s.arg(String("samples"))
    if given < 0:
        return -1
    if name == "stats.directional_stats":
        var rank = s.p.rank(given)
        if rank < 2:
            return -1
        var axis = call.whole("axis", 0)
        if axis < 0:
            axis += rank
        if axis < 0 or axis >= rank:
            return -1
        var order: List[Int] = [axis]
        for k in range(rank):  # small-loop(the array's axes)
            if k != axis:
                order.append(k)
        var x = s.p.permute(given, order)
        if call.truth("normalize", True):
            x = s.p.div(x, s.p.sqrt(_total(s, s.p.mul(x, x))))
        var middle = s.mean(x, [0])
        var length = s.p.sqrt(_total(s, s.p.mul(middle, middle)))
        return s.p.div(middle, length) if call.output == 0 else length
    var x = _lines(call, s, given, -1)
    if x < 0 or call.output != 0:
        return -1
    var low = call.real("low", 0.0)
    var turn = (call.real("high", 6.283185307179586) - low) / 6.283185307179586
    var angles = s.p.scale(s.p.sub(x, s.p.number(x, Float32(low))), Float32(1.0 / turn))
    if name == "stats.circmean":
        # (the mean angle moves with each angle by the share its unit vector has along the sum's direction)
        angles = s.p.scale(x, Float32(1.0 / turn))
    var cosines = s.cos(angles)
    var sines = s.sin(angles)
    var c = _total(s, cosines)
    var t = _total(s, sines)
    if name == "stats.circmean":
        var slope = s.formula(String("(a*c+b*t)/(c*c+t*t)"), [String("a"), String("b"), String("c"), String("t")],
                              [cosines, sines, c, t])
        var steps = s.p.mul(s.p.sub(x, s.hold(x)), s.hold(slope))
        var moved = _total(s, steps)
        return s.p.add(s.p.reshape(s.answer, s.p.dims(moved)), moved)
    var n = Float64(_extent(s, x))
    var length = s.p.scale(s.p.sqrt(s.p.add(s.p.mul(c, c), s.p.mul(t, t))), Float32(1.0 / n))
    if name == "stats.circvar":
        return s.p.scale(length, Float32(-1))  # (1 less it: the constant moves nothing)
    var spread = s.p.sqrt(s.p.scale(s.log(length), Float32(-2)))
    return spread if call.truth("normalize", False) else s.p.scale(spread, Float32(turn))


# ------------------------------------------------------------------------------------------------ order statistics
def _between(mut s: RuleStatement, ordered: Int, low: Int, high: Int, share: Float64) raises -> Int:
    """(1 - share) times the value at place `low` of each sorted line and share times that at `high`."""
    var first = s.p.narrow(ordered, -1, low, 1)
    if low == high or share == 0.0:
        return first
    var second = s.p.narrow(ordered, -1, high, 1)
    return s.p.add(s.p.scale(first, Float32(1.0 - share)), s.p.scale(second, Float32(share)))


def _at_quantile(mut s: RuleStatement, ordered: Int, q: Float64, how: String) raises -> Int:
    """The quantile q of each sorted line by numpy's method `how` ('fraction': scoreatpercentile's word for 'linear'); -1 for a
    method that is not served."""
    var n = _extent(s, ordered)
    if q < 0.0 or q > 1.0:
        return -1
    var place = q * Float64(n - 1)
    var low = Int(place)
    var share = place - Float64(low)
    var high = low if share == 0.0 or low + 1 >= n else low + 1
    if how == "linear" or how == "fraction":
        return _between(s, ordered, low, high, share)
    if how == "lower":
        return _between(s, ordered, low, low, 0.0)
    if how == "higher":
        return _between(s, ordered, high, high, 0.0)
    if how == "midpoint":
        return _between(s, ordered, low, high, 0.5)
    return -1


def _ordered(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    if call.output != 0 or s.arg(String("weights")) >= 0 or s.arg(String("out")) >= 0:
        return -1
    var by_x = name == "stats.median_abs_deviation" or name == "stats.iqr" or name == "stats.quantile"
    var a = s.arg(String("x") if by_x else String("a"))
    if a < 0:
        return -1
    if name == "stats.trimboth" or name == "stats.trim1":
        var axes = _axes(call, s.p.rank(a), 0)
        if len(axes) == 0:
            return -1
        var x = _lines(call, s, a, 0)
        var n = _extent(s, x)
        var cut = Int(call.real("proportiontocut", 0.0) * Float64(n))
        var both = name == "stats.trimboth"
        var from_left = both or call.text("tail", String("right")) == "left"
        var kept = n - (2 * cut if both else cut)
        if kept < 1:
            return -1
        var part = s.p.narrow(_ranked(s, x), -1, cut if from_left else 0, kept)
        return part if len(axes) > 1 else _from_last(s.p, part, axes[0])
    var none_is_all = name == "stats.iqr" or name == "stats.scoreatpercentile" or not name.startswith("stats.")
    var x = _lines(call, s, a, -1 if none_is_all else 0)
    if x < 0:
        return -1
    var last = _end(s, x)
    var n = _extent(s, x)
    if name == "stats.tmin" or name == "stats.tmax":
        var least = name == "stats.tmin"
        var word = String("lowerlimit") if least else String("upperlimit")
        var turned = s.p.scale(x, Float32(-1)) if least else x
        if call.at(word) >= 0:
            var limit = s.p.number(x, Float32(call.real(word, 0.0)))
            var inclusive = call.truth("inclusive", True)
            var kind = (RULE_GE if inclusive else RULE_GT) if least else (RULE_LE if inclusive else RULE_LT)
            var inside = s.p.compare(kind, x, limit)
            turned = s.p.pick(inside, turned, s.p.number(turned, Float32(-3.4028234e38)))
        var most = s.p.largest(turned, last)
        return s.p.scale(most, Float32(-1)) if least else most
    var itself = s.p.compare(RULE_NE, x, x)
    s.refuse(itself, String("a value is a NaN"))
    var ordered = _ranked(s, x)
    if name == "stats.trim_mean":
        var cut = Int(call.real("proportiontocut", 0.0) * Float64(n))
        if n - 2 * cut < 1:
            return -1
        return _average(s, s.p.narrow(ordered, -1, cut, n - 2 * cut))
    if name == "median" or name == "nanmedian":
        return _between(s, ordered, (n - 1) // 2, n // 2, 0.5)
    if name == "stats.median_abs_deviation":
        var word = call.text("center", String("median"))
        if word != "median" and word != "mean":
            return -1
        var centre = _average(s, x) if word == "mean" else _between(s, ordered, (n - 1) // 2, n // 2, 0.5)
        var away = _ranked(s, s.p.abs(s.p.sub(x, centre)))
        var middle = _between(s, away, (n - 1) // 2, n // 2, 0.5)
        var scale = 0.6744897501960817 if call.is_text("scale") else call.real("scale", 1.0)
        return s.p.scale(middle, Float32(1.0 / scale))
    if name == "stats.iqr":
        var low = 25.0
        var high = 75.0
        if s.arg(String("rng")) >= 0:
            return -1
        var at = call.at("rng")
        if at >= 0:
            if len(call.values[at].numbers) != 2:
                return -1
            low = min(call.values[at].numbers[0], call.values[at].numbers[1])
            high = max(call.values[at].numbers[0], call.values[at].numbers[1])
        var how = call.text("interpolation", String("linear"))
        var first = _at_quantile(s, ordered, low / 100.0, how)
        var second = _at_quantile(s, ordered, high / 100.0, how)
        if first < 0 or second < 0:
            return -1
        var scale = 1.3489795003921634 if call.is_text("scale") else call.real("scale", 1.0)
        return s.p.scale(s.p.sub(second, first), Float32(1.0 / scale))
    # quantile, percentile and their kin, at one q given as a number
    var q = 0.0
    var word = String("q")
    if name == "stats.quantile":
        word = String("p")
    elif name == "stats.scoreatpercentile":
        word = String("per")
        if call.at("limit") >= 0:
            return -1
    if not stated_number(call, word, q) or s.wants(word):
        return -1
    if name.endswith("percentile"):
        q /= 100.0
    var how = call.text("interpolation_method" if name == "stats.scoreatpercentile" else "method", String("linear"))
    return _at_quantile(s, ordered, q, how)


def _l_moments(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """l_(r+1) = sum_k (-1)^(r-k) C(r, k) C(r + k, k) b_k, b_k the mean of the sorted values weighted by C(j, k) / C(n - 1, k)."""
    var a = s.arg(String("sample"))
    if a < 0 or s.arg(String("order")) >= 0:
        return -1
    var x = _lines(call, s, a, 0)
    if x < 0:
        return -1
    var orders = call.whole_list("order")
    if len(orders) == 0:
        orders = [1, 2, 3, 4]
    var most = 2
    for k in range(len(orders)):  # small-loop(the orders asked for)
        if orders[k] < 1:
            return -1
        most = max(most, orders[k])
    var n = _extent(s, x)
    if most > n or most > 16:
        return -1  # (an order above the sample's size answers NaN; float32 holds the weights' cancellation up to here)
    var ordered = x if call.truth("sorted", False) else _ranked(s, x)
    var places = _counting(s.p, n)
    var weight = s.p.full([n], Float32(1.0 / Float64(n)))
    var b = List[Int]()
    for k in range(most):  # small-loop(the orders)
        if k > 0:
            var step = s.p.sub(places, s.p.number(places, Float32(k - 1)))
            weight = s.p.scale(s.p.mul(weight, step), Float32(1.0 / Float64(n - k)))
        b.append(_total(s, s.p.mul(ordered, weight)))
    var second = s.p.sub(s.p.scale(b[1], Float32(2)), b[0])
    var parts = List[Int]()
    for at in range(len(orders)):  # small-loop(the orders asked for)
        var r = orders[at] - 1
        var made = -1
        var factor = 1.0 if r % 2 == 0 else -1.0  # (-1)^(r-k) C(r, k) C(r + k, k) at k = 0
        for k in range(r + 1):  # small-loop(the order's terms)
            var term = s.p.scale(b[k], Float32(factor))
            made = term if made < 0 else s.p.add(made, term)
            factor = -factor * Float64(r - k) * Float64(r + k + 1) / (Float64(k + 1) * Float64(k + 1))
        if r >= 2 and call.truth("standardize", True):
            made = s.p.div(made, second)
        var dims: List[Int] = [1, s.p.shapes[made].count()]
        parts.append(s.p.reshape(made, dims))
    return s.p.join(parts, 0)


def _expectile(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var a = s.arg(String("a"))
    if a < 0:
        return -1
    var x = _lines(call, s, a, -1)
    if x < 0:
        return -1
    var w = s.arg(String("weights"))
    if w >= 0:
        w = _lines(call, s, _spread(s.p, w, s.p.dims(a)) if s.p.rank(w) <= s.p.rank(a) else w, -1)
        if w < 0 or s.p.rank(w) != s.p.rank(x):
            return -1
    var alpha = s.constant(call.real("alpha", 0.5))
    var dims = s.p.lead(x, 1)
    dims.append(1)
    var t = s.p.reshape(s.answer, dims)
    var share = s.formula(String("where(gt(x,t),a,1-a)"), [String("x"), String("t"), String("a")], [x, t, alpha])
    var weighed = share if w < 0 else s.p.mul(share, w)
    var total = _total(s, weighed)
    var y = s.p.add(t, _total(s, s.p.mul(s.p.sub(x, s.hold(x)), s.hold(s.p.div(weighed, total)))))
    if w >= 0:
        var over = s.p.div(s.p.mul(share, s.p.sub(x, t)), total)
        y = s.p.add(y, _total(s, s.p.mul(s.p.sub(w, s.hold(w)), s.hold(over))))
    return y


def _distances(call: RuleCall, mut s: RuleStatement, energy: Bool) raises -> Int:
    """The integral of |U - V|, or the root of twice that of (U - V)^2, between the sorted values of both samples: the
    distribution functions' difference is constant in each gap."""
    var u = s.arg(String("u_values"))
    var v = s.arg(String("v_values"))
    if u < 0 or v < 0 or s.p.rank(u) != 1 or s.p.rank(v) != 1:
        return -1
    var n = s.p.dim(u, 0)
    var m = s.p.dim(v, 0)
    var masses = List[Int]()
    var names: List[String] = [String("u_weights"), String("v_weights")]
    var sizes: List[Int] = [n, m]
    for k in range(2):  # small-loop(the two samples)
        var w = s.arg(names[k])
        if w < 0:
            masses.append(s.p.full([sizes[k]], Float32(1.0 / Float64(sizes[k]))))
        else:
            masses.append(s.p.div(w, s.total(w)))
    var all = s.p.reshape(s.p.join([u, v], 0), [1, n + m])
    var steps = s.p.reshape(s.p.join([masses[0], s.p.scale(masses[1], Float32(-1))], 0), [1, n + m])
    var at = s.places(all, False)
    var ordered = s.p.line(s.picked(all, at))
    var in_order = s.p.line(s.picked(steps, at))
    var shape = s.p.shapes[in_order]
    var apart = s.p.node(75, [in_order], [0, 0, 0], List[Float32](), shape)  # (OPS_CUMSUM)
    var gaps = s.p.sub(s.p.narrow(ordered, 0, 1, n + m - 1), s.p.narrow(ordered, 0, 0, n + m - 1))
    var heights = s.p.narrow(apart, 0, 0, n + m - 1)
    if not energy:
        return s.total(s.p.mul(s.p.abs(heights), gaps))
    var total = s.total(s.p.mul(s.p.mul(heights, heights), gaps))
    return s.p.sqrt(s.p.scale(total, Float32(2)))


def _median_slope(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """Theil's and Sen's line over one sample: the median of the slopes of the pairs whose x differ, and its intercept."""
    var y = s.arg(String("y"))
    if y < 0 or call.output > 1 or s.p.rank(y) != 1:
        return -1
    var n = s.p.dim(y, 0)
    if n < 2 or n > 2048:
        return -1
    var x = s.arg(String("x"))
    if x < 0:
        x = _counting(s.p, n)
    elif s.p.rank(x) != 1:
        return -1
    var dy = s.p.sub(s.p.reshape(y, [n, 1]), s.p.reshape(y, [1, n]))
    var dx = s.p.sub(s.p.reshape(x, [n, 1]), s.p.reshape(x, [1, n]))
    # the pairs below the diagonal, each once; the others stand past every slope
    var below = s.p.pattern(n, RULE_GT)
    var one = s.p.number(dx, Float32(1))
    var slopes = s.p.div(dy, s.p.pick(below, dx, one))
    var largest = s.p.number(slopes, Float32(3.4028234e38))
    var line = s.p.reshape(s.p.pick(below, slopes, largest), [1, n * n])
    var pairs = n * (n - 1) // 2
    var ordered = _ranked(s, line)
    var middle = s.p.line(_between(s, ordered, (pairs - 1) // 2, pairs // 2, 0.5))
    var equal = s.p.mul(s.p.compare(RULE_EQ, dx, s.p.number(dx, Float32(0))), below)
    s.refuse(equal, String("two of x are equal, so the number of slopes is not n (n - 1) / 2"))
    if call.output == 0:
        return middle
    if call.text("method", String("separate")) == "joint":
        var rest = s.p.reshape(s.p.sub(y, s.p.mul(middle, x)), [1, n])
        return _between(s, _ranked(s, rest), (n - 1) // 2, n // 2, 0.5)
    var middle_y = s.p.line(_between(s, _ranked(s, s.p.reshape(y, [1, n])), (n - 1) // 2, n // 2, 0.5))
    var middle_x = s.p.line(_between(s, _ranked(s, s.p.reshape(x, [1, n])), (n - 1) // 2, n // 2, 0.5))
    return s.p.sub(middle_y, s.p.mul(middle, middle_x))


# ------------------------------------------------------------------------------------------------ entropies, posteriors
def _over_base(call: RuleCall, mut s: RuleStatement, y: Int) raises -> Int:
    """y in the logarithm's base."""
    if call.at("base") < 0:
        return y
    var base = s.constant(call.real("base", 2.0))
    return s.p.div(y, s.log(base))


def _entropies(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    if name == "stats.entropy":
        var pk = s.arg(String("pk"))
        var qk = s.arg(String("qk"))
        if pk < 0 or (qk >= 0 and s.p.rank(qk) != s.p.rank(pk)):
            return -1
        var x = _lines(call, s, pk, 0)
        if x < 0:
            return -1
        var p = s.p.div(x, _total(s, x))
        if qk < 0:
            return _over_base(call, s, _total(s, s.formula(String("-p*log(p)"), [String("p")], [p])))
        var z = _lines(call, s, qk, 0)
        var q = s.p.div(z, _total(s, z))
        return _over_base(call, s, _total(s, s.formula(String("p*log(p/q)"), [String("p"), String("q")], [p, q])))
    var values = s.arg(String("values"))
    if values < 0:
        return -1
    var x = _lines(call, s, values, 0)
    if x < 0:
        return -1
    var n = _extent(s, x)
    var how = call.text("method", String("auto"))
    if how == "auto":
        how = String("van es") if n <= 10 else (String("ebrahimi") if n <= 1000 else String("vasicek"))
    var m = call.whole("window_length", Int(dsqrt64(Float64(n)) + 0.5))
    if m < 1 or 2 * m >= n or (how != "vasicek" and how != "ebrahimi" and how != "van es"):
        return -1
    # (each estimator is a mean of the spacings' logarithms and a number of n and m, which moves nothing)
    var ordered = _ranked(s, x)
    if how == "van es":
        var gaps = s.p.sub(s.p.narrow(ordered, -1, m, n - m), s.p.narrow(ordered, -1, 0, n - m))
        return _over_base(call, s, _average(s, s.log(gaps)))
    # the spacing 2 m wide about each value, the ends held at the first and the last one
    var axis = s.p.rank(ordered) - 1
    var wide = s.p.dims(ordered)
    wide[axis] = m
    var first = _spread(s.p, s.p.narrow(ordered, axis, 0, 1), wide)
    var last = _spread(s.p, s.p.narrow(ordered, axis, n - 1, 1), wide)
    var above = s.p.join([s.p.narrow(ordered, axis, m, n - m), last], axis)
    var below = s.p.join([first, s.p.narrow(ordered, axis, 0, n - m)], axis)
    return _over_base(call, s, _average(s, s.log(s.p.sub(above, below))))


def _posteriors(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    """The posterior laws of a normal sample's mean, variance and deviation: with S the sum of squared deviations each number is
    the mean m plus a multiple of sqrt(S), a multiple of S, or one of sqrt(S), the multiple a number of n and alpha."""
    var data = s.arg(String("data"))
    # (bayes_mvs answers each law as a pair, the mean and the two ends of its interval: part j of law k is number k + 3 (j + 1),
    # autograd/function_node.mojo `fn_outputs`)
    var law = call.output
    if name == "stats.bayes_mvs":
        if law < 3 or law > 8:
            return -1
        law %= 3
    if data < 0 or law > 2:
        return -1
    var x = s.p.line(data)
    var n = Float64(_extent(s, x))
    var total = _squares(s, x)
    var root = s.p.sqrt(total)
    var middle = _average(s, x)
    var answer = s.p.line(s.answer)
    if name == "stats.bayes_mvs":
        if law == 0:
            var share = s.p.div(s.p.sub(answer, middle), root)
            return s.p.add(middle, s.p.mul(s.hold(share), root))
        var by = total if law == 1 else root
        var share = s.p.div(answer, by)
        return s.p.mul(s.hold(share), by)
    var none = s.p.scale(middle, Float32(0))
    if law == 0:
        return s.p.join([none, middle, s.p.scale(root, Float32(1.0 / dsqrt64(n * (n - 1.0))))], 0)
    if law == 1:
        return s.p.join([none, none, s.p.scale(total, Float32(0.5))], 0)
    return s.p.join([none, none, none, s.p.scale(root, Float32(0.7071067811865476))], 0)


# ------------------------------------------------------------------------------------------------ power transforms
def _transformed(mut s: RuleStatement, x: Int, lam: Int, johnson: Bool) raises -> Int:
    if not johnson:
        return s.special(String("boxcox"), [x, lam])
    return s.formula(String("where(ge(x,0),boxcox1p(where(ge(x,0),x,0),l),-boxcox1p(where(ge(x,0),0,-x),2-l))"),
                     [String("x"), String("l")], [x, lam])


def _transform_slope(mut s: RuleStatement, x: Int, lam: Int, johnson: Bool) raises -> Int:
    """The transform's derivative in lambda, L^2 / 2 1F1(2; 3; lambda L) with L = log x (autograd/function_rules_special.mojo)."""
    if not johnson:
        return s.formula(String("L=log(x);0.5*L*L*hyp1f1(2,3,l*L)"), [String("x"), String("l")], [x, lam])
    return s.formula(String("L=log1p(abs(x));P=where(ge(x,0),l,2-l);0.5*L*L*hyp1f1(2,3,P*L)"), [String("x"), String("l")], [x, lam])


def _jacobian(mut s: RuleStatement, x: Int, johnson: Bool) raises -> Int:
    """The sum of log dy/dx over lambda - 1."""
    var logs = (s.formula(String("where(ge(x,0),log1p(where(ge(x,0),x,0)),-log1p(where(ge(x,0),0,-x)))"), [String("x")], [x])
                if johnson else s.log(x))
    return _total(s, logs)


def _best_lambda(mut s: RuleStatement, x: Int, answer: Int, johnson: Bool) raises -> Int:
    """The lambda of the largest log likelihood as a function of the sample: F = sum log dy/dx' - n sum c t / sum c^2 = 0, c the
    centred transform, t its derivative in lambda (centred with it); dlambda = -F_x dx / F_lambda."""
    var lam = s.hold(s.p.reshape(answer, [1]))
    var n = Float64(_extent(s, x))
    var from_x = s.hold(x)
    var c = _centred(s, _transformed(s, from_x, lam, johnson))
    var t = _transform_slope(s, from_x, lam, johnson)
    var ratio = s.p.div(_total(s, s.p.mul(c, t)), _total(s, s.p.mul(c, c)))
    var f = s.p.sub(_jacobian(s, from_x, johnson), s.p.scale(ratio, Float32(n)))
    var one = s.p.full(s.p.dims(f), Float32(1))
    var slopes = rule_pull(s, f, one, [from_x, lam])
    var by_x = s.p.scale(s.p.div(slopes[0], slopes[1]), Float32(-1))
    var steps = s.p.mul(s.p.sub(x, from_x), s.hold(by_x))
    return s.p.add(lam, _total(s, steps))


def _power_transforms(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    var johnson = name.startswith("stats.yeojohnson")
    if name.endswith("_llf"):
        var data = s.arg(String("data"))
        if data < 0:
            return -1
        var x = _lines(call, s, data, 0)
        if x < 0:
            return -1
        var lam = s.constant(call.real("lmb", 1.0))
        var n = Float64(_extent(s, x))
        var variance = _squares(s, _transformed(s, x, lam, johnson))  # (its divisor n is a constant of the logarithm)
        var first = s.p.mul(_jacobian(s, x, johnson), s.p.sub(lam, s.constant(1.0)))
        return s.p.sub(first, s.p.scale(s.log(variance), Float32(0.5 * n)))
    var x = s.arg(String("x"))
    if x < 0:
        return -1
    if name.endswith("_normmax"):
        if not johnson and call.text("method", String("pearsonr")) != "mle":
            return -1
        return _best_lambda(s, s.p.line(x), s.answer, johnson)
    if call.at("lmbda") >= 0:
        return _transformed(s, x, s.constant(call.real("lmbda", 1.0)), johnson) if call.output == 0 else -1
    if s.p.rank(x) != 1 or call.output > 1:
        return -1
    if call.output == 1:
        return _best_lambda(s, x, s.answer, johnson)
    # the transformed values at the best lambda: they move with it too. The lambda is the function's own second answer
    var best = _best_lambda(s, x, s.others[0], johnson)
    return _transformed(s, x, best, johnson)


# ------------------------------------------------------------------------------------------------ a kernel density
def _kernels(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    if name == "stats.gaussian_kde_inv_cov":
        var cov = s.arg(String("covariance"))
        if cov < 0 or s.p.rank(cov) != 2:
            return -1
        return s.call(String("linalg.inv"), [String("a")], [cov], s.p.dims(cov))
    if name == "stats.gaussian_kde_covariance_factor":
        var factor = s.arg(String("factor"))
        return -1 if factor < 0 else s.p.add(factor, s.p.number(factor, Float32(0)))
    if name == "stats.gaussian_kde_scotts_factor" or name == "stats.gaussian_kde_silverman_factor":
        var n = s.number_or(call, String("neff"), 1.0)
        var d = s.number_or(call, String("d"), 1.0)
        var text = String("exp(-log(n)/(d+4))")
        if name == "stats.gaussian_kde_silverman_factor":
            text = String("exp(-log(n*(d+2)/4)/(d+4))")
        return s.formula(text, [String("n"), String("d")], [n, d])
    var points = s.arg(String("points"))
    var dataset = s.arg(String("dataset"))
    var weights = s.arg(String("weights"))
    var cov = s.arg(String("covariance"))
    if points < 0 or dataset < 0 or weights < 0 or cov < 0 or s.p.rank(dataset) != 2 or s.p.rank(cov) != 2:
        return -1
    var d = s.p.dim(dataset, 0)
    var n = s.p.dim(dataset, 1)
    if s.p.rank(points) != 2:
        if s.p.rank(points) != 1 or (d != 1 and s.p.dim(points, 0) != d):
            return -1
        points = s.p.reshape(points, [d, s.p.shapes[points].count() // d])
    if s.p.dim(points, 0) != d:
        return -1
    var m = s.p.dim(points, 1)
    # the differences (m, n, d) through the inverse, and the volume by the determinant
    var at = s.p.reshape(s.p.transpose(points), [m, 1, d])
    var rows = s.p.reshape(s.p.transpose(dataset), [1, n, d])
    var apart = s.p.sub(at, rows)
    var flat = s.p.reshape(apart, [m * n, d])
    var inverse = s.call(String("linalg.inv"), [String("a")], [cov], [d, d])
    var turned = s.p.matmul(flat, inverse)
    var distance = s.p.reshape(_total(s, s.p.mul(turned, flat)), [m, n])
    var logs = s.call(String("linalg.slogdet"), [String("a")], [cov], List[Int]())
    var volume = s.p.reshape(s.part(logs, 1, List[Int]()), [1])
    var level = s.formula(String("log(w)-0.5*(q+v)-0.9189385332046727*d"),
                          [String("w"), String("q"), String("v"), String("d")],
                          [s.p.reshape(weights, [1, n]), distance, volume, s.constant(Float64(d))])
    # the sum of the kernels in logarithms: past the largest term nothing underflows
    var most = s.p.largest(s.hold(level), [1])
    var total = _total(s, s.exp(s.p.sub(level, most)))
    var y = s.p.add(s.log(total), most)
    return y if name == "stats.gaussian_kde_logpdf" else s.exp(y)
