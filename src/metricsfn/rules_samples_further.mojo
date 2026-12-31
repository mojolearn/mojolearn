# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""MORE STATISTICS OF SAMPLES AS THEIR OWN FORMULAS (lane w1247, 2026-12-31): probability plots and their correlations, Shapiro and
Wilk's test, Siegel's line, Tukey's comparisons, the one-sample Kolmogorov-Smirnov test, statistics by bins, frequencies, a clipped
sample's limits and the reading of an empirical distribution function (autograd/function_rule_state.mojo). A value's place in the
sorted sample, its bin and whether it is kept are constant between ties, so the gradient goes to the values that are picked.

  probplot        the sorted sample; the least-squares line of it on the quantiles Q of Filliben's medians, and r
  ppcc_plot, boxcox_normplot, yeojohnson_normplot   r of the sorted sample, or of its transform at each lambda, with Q
  ppcc_max        the shape s with dr/ds = 0. With q, q', q'' the centred Q and its derivatives in s and y the sorted sample, N = <q, y>
                  and A = <q, q>: G = <q', y> A - N <q, q'> = 0, so ds = -sum (A q' - <q, q'> q) dy / G_s, G_s = <q'', y> A + <q', y>
                  <q, q'> - N (<q', q'> + <q, q''>). Served for Tukey's lambda distribution, the default, whose Q = (p^s - (1 - p)^s) / s has
                  both derivatives in Kummer's function: d/ds expm1(s u) / s = u^2 1F1(2; 3; s u) / 2, d2/ds2 = u^3 1F1(3; 4; s u) / 3
  shapiro         W = (sum a_i y_(i))^2 / sum (y - mean)^2 with Royston's weights a, numbers of the sample's size alone; the p-value of
                  Royston's normal score of log(1 - W), or of three values 1 - 6 / pi acos(sqrt(W))
  siegelslopes    the median over i of the medians over j of the slopes (y_j - y_i) / (x_j - x_i); the intercept likewise ('separate'), or
                  the median of y - slope x
  tukey_hsd       the means' differences, their standard errors and degrees of freedom; the p-value is the studentized range's tail,
                  with equal_var=False in its degrees of freedom too, which the data make (metricsfn/rules_chi_places.mojo `range_above`:
                  at most 42 samples)
  ks_1samp, kstest   the largest of i / n - F(x_i) and F(x_i) - (i - 1) / n, by the law's own density at the value where it is; the
                  p-value by the density of the statistic's law
  binned_statistic, _2d, _dd   mean, sum, std, min, max and median of the values in each bin, whose numbers the function answers; in the
                  VALUES alone: in the points' places and in the edges every answer jumps when a point leaves its bin
  cumfreq, relfreq   the counts in the weights; the lowest limit and the bins' width in the sample's least and greatest values
  sigmaclip       the values kept; the limits, their mean less and more some deviations of them
  ecdf_evaluate   the probability at the place of x: a gather

REFUSED in words: nan_policy='omit', a second sample for kstest's distribution (its statistic is an order), ppcc_max of other laws (G_s
reads the second derivative of the quantile function in the shape, which no function of the library is), samples of more than one axis
where a statement says so; and an argument an answer is a STEP function of (a point's place among the bins, the sample of a
count, the quantiles and x of ecdf_evaluate): its derivative is 0 beside the jumps that are all it does, so a 0 would say it does nothing.

CARE: once per node, output and set of shapes; a slope's or a bin's table holds a value a pair, and is refused above 16 million.
State: none. Unsafe memory operations: none."""
from core.d64_words import dsqrt64  # the owned float64 sqrt: Royston's weights are numbers of the sample's size
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GE, RULE_LE, RULE_NE
from autograd.function_rule_state import RuleStatement, STATED_WHOLE, stated_beside, stated_checked
from autograd.function_rule_steps import _counting, _formula
from autograd.rule_text import rule_array_names, rule_cut, rule_row
from metricsfn.rules_chi_places import RANGE_PLACES, range_above
from metricsfn.rules_laws_table import LAW_RULES
from metricsfn.rules_power_transform import (
    lines_centred as _centred, lines_end as _end, lines_extent as _extent, lines_total as _total,
    power_transformed as _transformed,
)
from metricsfn.rules_samples import _average, _between, _law_below, _lines, _plain, _ranked, _side, _squares, _still

comptime FURTHER_RULE = 22350

#: function | the arguments it is served in
comptime FURTHER_NAMES: StaticString = """
stats.probplot,stats.ppcc_plot,stats.ppcc_max,stats.boxcox_normplot,stats.yeojohnson_normplot,stats.shapiro,stats.ks_1samp|x
stats.siegelslopes|y, x
stats.tukey_hsd|samples
stats.kstest|rvs
stats.binned_statistic,stats.binned_statistic_2d,stats.binned_statistic_dd|values
stats.cumfreq,stats.relfreq|a, weights
stats.sigmaclip|a
stats.ecdf_evaluate|probabilities
"""

#: the most entries of a table of pairs
comptime _MOST_PAIRS = 16777216
comptime _GREAT = Float32(3.4028234e38)


def fn_further_find(name: String) raises -> Int:
    """The rule of statistic `name`, -1 for a function without one here."""
    var row = String("")
    return FURTHER_RULE if rule_row(FURTHER_NAMES, name, row) >= 0 else -1


def fn_further_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    var row = String("")
    if rule_row(FURTHER_NAMES, name, row) < 0:
        return String("")
    var text = String(". Its rule serves real samples with nan_policy='propagate'")
    if name == "stats.ppcc_max":
        text += " and dist='tukeylambda'"
    if name == "stats.kstest":
        text += " and a distribution's name for cdf"
    if name == "stats.tukey_hsd":
        text += ", the p-values with equal_var=False of at most 42 samples"
    if name.startswith("stats.binned") or name.endswith("freq") or name == "stats.ecdf_evaluate":
        text += ", not the places that decide which bin or step a value falls in"
    return text + ": gradients with respect to " + rule_cut(row, ord("|"))[1]


def fn_further_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The function's other answers a statement reads: a plot's quantiles or lambdas, the points' bins, a clip's limits."""
    var count = call.in_shapes[0].count()
    if call.name == "stats.probplot" and call.output == 1:
        outputs.append(0)
        dims.append([2, count])
    elif (call.name == "stats.ppcc_plot" or call.name.endswith("_normplot")) and call.output == 1:
        outputs.append(0)
        dims.append(call.out_shape.dims())
    elif call.name.startswith("stats.binned_statistic") and call.output == 0:
        var at = call.array("values")
        if at >= 0:
            var two = call.name == "stats.binned_statistic_2d"
            outputs.append((3 if two else 2) + STATED_WHOLE)
            dims.append([call.in_shapes[at].d[call.in_shapes[at].ndim - 1]])
    elif call.name == "stats.sigmaclip":
        for k in range(1, 3):  # small-loop(the two limits)
            outputs.append(k)
            dims.append(List[Int]())


def fn_further_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula (module note); -1: no rule for these arguments."""
    if not _plain(call):
        return -1
    var name = call.name.copy()
    if name == "stats.probplot" or name.startswith("stats.ppcc") or name.endswith("_normplot"):
        return _plots(call, s, name)
    if name == "stats.shapiro":
        return _shapiro(call, s)
    if name == "stats.siegelslopes":
        return _repeated_medians(call, s)
    if name == "stats.tukey_hsd":
        return _all_pairs(call, s)
    if name == "stats.ks_1samp" or name == "stats.kstest":
        return _greatest_distance(call, s, String("x") if name == "stats.ks_1samp" else String("rvs"))
    if name.startswith("stats.binned"):
        return _by_bins(call, s)
    if name == "stats.sigmaclip":
        return _clipped(call, s)
    if name == "stats.ecdf_evaluate":
        return _step_function(call, s)
    return _frequencies(call, s, name == "stats.relfreq")


# ------------------------------------------------------------------------------------------------ plots
def _medians(mut s: RuleStatement, n: Int) raises -> Int:
    """Filliben's medians of n uniform order statistics, (n)."""
    var text = String("where(eq(i,n-1),exp(-0.6931471805599453/n),where(eq(i,0),-expm1(-0.6931471805599453/n),(i+0.6825)/(n+0.365)))")
    return _formula(s.p, text, [String("i"), String("n")], [_counting(s.p, n), s.constant(Float64(n))], List[String]())[0]


def _line_of(mut s: RuleStatement, along: Int, y: Int) raises -> List[Int]:
    """Of the last axes of `along` (which nothing moves) and y: the sums of squares and of products about the means, xx, xy, yy."""
    var a = _centred(s, along)
    var b = _centred(s, y)
    return [_total(s, s.p.mul(a, a)), _total(s, s.p.mul(a, b)), _total(s, s.p.mul(b, b))]


def _correlation(mut s: RuleStatement, sums: List[Int]) raises -> Int:
    return s.formula(String("b/(sqrt(a)*sqrt(c))"), [String("a"), String("b"), String("c")], sums)


def _plots(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    var x = s.arg(String("x"))
    if x < 0:
        return -1
    x = s.p.line(x)
    var n = _extent(s, x)
    if n < 2:
        return -1
    var y = _ranked(s, x)
    if name == "stats.probplot":
        if call.output == 0:
            var table = s.p.reshape(s.answer, [2, n])
            var first = s.p.line(s.p.narrow(table, 0, 0, 1))
            return s.p.join([first, y], 0)
        if call.output != 1:
            return -1
        var quantiles = s.p.line(s.p.narrow(s.others[0], 0, 0, 1))
        var sums = _line_of(s, quantiles, y)
        var slope = s.p.div(sums[1], sums[0])
        var intercept = s.p.sub(_average(s, y), s.p.mul(slope, _average(s, quantiles)))
        return s.p.join([slope, intercept, _correlation(s, sums)], 0)
    if name == "stats.ppcc_max":
        return _best_shape(call, s, y, n) if call.output == 0 else -1
    if call.output == 0:
        return _still(call, s)
    if call.output != 1:
        return -1
    var points = call.out_shape.count()
    var column = s.p.reshape(s.others[0], [points, 1])
    var line = s.p.reshape(y, [1, n])
    var quantiles: Int
    if name == "stats.ppcc_plot":
        var law = call.text("dist", String("tukeylambda"))
        var row = String("")
        if rule_row(LAW_RULES, law, row) < 0:
            return -1
        var shapes = rule_array_names(rule_cut(row, ord("|"))[1])
        if len(shapes) > 1:
            return -1
        var word = shapes[0].copy() if len(shapes) == 1 else String("loc")
        var levels = s.p.reshape(_medians(s, n), [1, n])
        quantiles = s.call(String("stats.") + law + ".ppf", [String("q"), word], [levels, column], [points, n])
    else:
        quantiles = _formula(s.p, String("ndtri(p)"), [String("p")], [_medians(s, n)], List[String]())[0]
        # (each transform rises with its value: the sorted sample's transform is the transform sorted)
        line = _transformed(s, line, column, name == "stats.yeojohnson_normplot")
    return _correlation(s, _line_of(s, quantiles, line))


def _best_shape(call: RuleCall, mut s: RuleStatement, y: Int, n: Int) raises -> Int:
    """ppcc_max (module note)."""
    if call.text("dist", String("tukeylambda")) != "tukeylambda":
        return -1
    var shape = s.p.reshape(s.answer, [1])
    var text = String("u=log(p);v=log1p(-p);u*exprel(l*u)-v*exprel(l*v)&0.5*(u*u*hyp1f1(2,3,l*u)-v*v*hyp1f1(2,3,l*v))")
    text += "&0.3333333333333333*(u*u*u*hyp1f1(3,4,l*u)-v*v*v*hyp1f1(3,4,l*v))"
    var turns = _formula(s.p, text, [String("p"), String("l")], [_medians(s, n), shape], List[String]())
    var lines = List[Int]()
    for k in range(3):  # small-loop(the quantiles and their two derivatives)
        lines.append(_centred(s, turns[k]))
    var still = s.hold(y)
    var firsts: List[Int] = [0, 1, 2, 0, 0, 1, 0]
    var names: List[String] = [String("N"), String("a"), String("b"), String("A"), String("B"), String("C"), String("D")]
    var sums = List[Int]()
    for k in range(7):  # small-loop(<q, y>, <q', y>, <q'', y>, <q, q>, <q, q'>, <q', q'>, <q, q''>)
        var other = still
        if k == 3:
            other = lines[0]
        elif k == 4 or k == 5:
            other = lines[1]
        elif k == 6:
            other = lines[2]
        sums.append(_total(s, s.p.mul(lines[firsts[k]], other)))
    var curve = _formula(s.p, String("b*A+a*B-N*(C+D)&a*A-N*B"), names, sums, List[String]())
    var off = _formula(s.p, String("gt(abs(g/h),0.001*(1+abs(l)))"), [String("g"), String("h"), String("l")],
                       [curve[1], curve[0], shape], List[String]())[0]
    s.refuse(off, String("the shape is not where the correlation is largest"))
    var each = _formula(s.p, String("-(A*d-B*q)/h"), [String("A"), String("B"), String("d"), String("q"), String("h")],
                        [sums[3], sums[4], lines[1], lines[0], curve[0]], List[String]())[0]
    var steps = s.p.mul(s.p.sub(y, still), s.hold(each))
    return s.p.add(shape, _total(s, steps))


# ------------------------------------------------------------------------------------------------ Shapiro and Wilk
def _polynomial(u: Float64, start: Float64, a: Float64, b: Float64, c: Float64, d: Float64, e: Float64) -> Float64:
    return start + u * (a + u * (b + u * (c + u * (d + u * e))))


def _shapiro(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var given = s.arg(String("x"))
    if given < 0 or call.output > 1:
        return -1
    var x = _lines(call, s, given, -1)
    if x < 0:
        return -1
    var n = _extent(s, x)
    if n < 3:
        return -1
    var places = _counting(s.p, n)
    var weights: Int
    if n == 3:
        weights = s.p.scale(s.p.sub(places, s.p.number(places, Float32(1))), Float32(0.7071067811865476))
    else:
        var scores = _formula(s.p, String("ndtri((i+0.625)/(n+0.25))"), [String("i"), String("n")],
                              [places, s.constant(Float64(n))], List[String]())[0]
        var u = 1.0 / dsqrt64(Float64(n))
        var names: List[String] = [String("m"), String("s"), String("e"), String("f"), String("i"), String("g"), String("h"),
                                   String("n")]
        var sums: List[Int] = [scores, s.p.sum(s.p.mul(scores, scores), [0]), s.p.narrow(scores, 0, n - 1, 1),
                               s.p.narrow(scores, 0, n - 2, 1), places,
                               s.constant(_polynomial(u, 0.0, 0.221157, -0.147981, -2.07119, 4.434685, -2.706056)),
                               s.constant(_polynomial(u, 0.0, 0.042981, -0.293762, -1.752461, 5.682633, -3.582633)),
                               s.constant(Float64(n))]
        # a: the weight of the last value; b that of the one before it, where there are more than five
        var text = String("a=e/sqrt(s)+g;")
        if n > 5:
            text += "b=f/sqrt(s)+h;c=sqrt((1-2*a*a-2*b*b)/(s-2*e*e-2*f*f));"
            text += "where(eq(i,n-1),a,where(eq(i,0),-a,where(eq(i,n-2),b,where(eq(i,1),-b,c*m))))"
        else:
            text += "c=sqrt((1-2*a*a)/(s-2*e*e));where(eq(i,n-1),a,where(eq(i,0),-a,c*m))"
        weights = _formula(s.p, text, names, sums, List[String]())[0]
    var d = _centred(s, _ranked(s, x))
    var top = _total(s, s.p.mul(d, weights))
    var w = s.p.div(s.p.mul(top, top), _total(s, s.p.mul(d, d)))
    if call.output == 0:
        return w
    var dims = s.p.dims(w)
    var known = s.p.reshape(s.answer, dims)
    if n == 3:
        var slope = _formula(s.p, String("0.954929658551372/sqrt(w*(1-w))"), [String("w")], [w], List[String]())[0]
        return s.along(known, w, slope)
    var size = Float64(n)
    var score: Int
    if n <= 11:
        score = s.formula(String("-(-log(0.459*n-2.273-log(1-w))-(0.544+n*(-0.39978+n*(0.025054-n*0.0006714))))")
                          + "/exp(1.3822+n*(-0.77857+n*(0.062767-n*0.0020322)))", [String("w"), String("n")], [w, s.constant(size)])
    else:
        score = s.formula(String("l=log(n);-(log(1-w)-(-1.5861+l*(-0.31082+l*(-0.083751+l*0.0038915))))")
                          + "/exp(-0.4803+l*(-0.082676+l*0.0030302))", [String("w"), String("n")], [w, s.constant(size)])
    return s.special(String("ndtr"), [score])


# ------------------------------------------------------------------------------------------------ lines and pairs
def _row_median(mut s: RuleStatement, rows: Int, n: Int) raises -> Int:
    """By row of (n, n), the median of the n - 1 values off the diagonal, whose own entry stands past every value: (1, n)."""
    var middle = _between(s, _ranked(s, rows), (n - 2) // 2, (n - 1) // 2, 0.5)
    return s.p.reshape(middle, [1, n])


def _repeated_medians(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var y = s.arg(String("y"))
    if y < 0 or call.output > 1 or s.p.rank(y) != 1:
        return -1
    var n = s.p.dim(y, 0)
    if n < 2 or n * n > _MOST_PAIRS:
        return -1
    var x = s.arg(String("x"))
    if x < 0:
        x = _counting(s.p, n)
    elif s.p.rank(x) != 1 or s.p.dim(x, 0) != n:
        return -1
    var row_x = s.p.reshape(x, [n, 1])
    var row_y = s.p.reshape(y, [n, 1])
    var apart_x = s.p.sub(s.p.reshape(x, [1, n]), row_x)
    var apart_y = s.p.sub(s.p.reshape(y, [1, n]), row_y)
    var beside = s.p.pattern(n, RULE_NE)
    var zero = s.p.number(apart_x, Float32(0))
    s.refuse(s.p.mul(s.p.compare(RULE_EQ, apart_x, zero), beside),
             String("two of x are equal, so a point has fewer slopes than n - 1"))
    var divisor = s.p.pick(beside, apart_x, s.p.number(apart_x, Float32(1)))
    var slopes = s.p.div(apart_y, divisor)
    var great = s.p.number(slopes, _GREAT)
    var each = _row_median(s, s.p.pick(beside, slopes, great), n)
    var slope = s.p.line(_between(s, _ranked(s, each), (n - 1) // 2, n // 2, 0.5))
    if call.output == 0:
        return slope
    if call.text("method", String("hierarchical")) == "separate":
        var ends = s.p.sub(row_y, s.p.mul(slopes, row_x))
        var own = _row_median(s, s.p.pick(beside, ends, great), n)
        return _between(s, _ranked(s, own), (n - 1) // 2, n // 2, 0.5)
    var rest = s.p.reshape(s.p.sub(y, s.p.mul(slope, x)), [1, n])
    return _between(s, _ranked(s, rest), (n - 1) // 2, n // 2, 0.5)


def _all_pairs(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var samples = s.items(String("samples"))
    var k = len(samples)
    if k < 2 or call.output > 3:
        return -1
    var equal = call.truth("equal_var", True)
    var means = List[Int]()
    var spreads = List[Int]()  # the sum of squares, or a mean's own variance
    var shares = List[Int]()
    var whole = 0.0
    for j in range(k):  # small-loop(the samples)
        var line = s.p.line(samples[j])
        var n = Float64(_extent(s, line))
        if n < 2.0:
            return -1
        whole += n
        means.append(_average(s, line))
        spreads.append(s.p.scale(_squares(s, line), Float32(1.0 if equal else 1.0 / (n * (n - 1.0)))))
        shares.append(s.constant(1.0 / n if equal else 1.0 / (n - 1.0)))
    var mean = s.p.join(means, 0)
    var share = s.p.join(shares, 0)
    var gap = s.p.sub(s.p.reshape(mean, [k, 1]), s.p.reshape(mean, [1, k]))
    if call.output == 0:
        return stated_beside(s, gap)
    var error: Int
    var free = -1  # each pair's degrees of freedom, where the data make them
    var df = whole - Float64(k)
    if equal:
        if call.output == 3:
            return _still(call, s)
        var sizes = s.p.add(s.p.reshape(share, [k, 1]), s.p.reshape(share, [1, k]))
        var pooled = s.p.scale(s.total(s.p.join(spreads, 0)), Float32(0.5 / df))
        error = s.p.sqrt(s.p.mul(sizes, pooled))
    else:
        var spread = s.p.join(spreads, 0)
        var both = s.p.add(s.p.reshape(spread, [k, 1]), s.p.reshape(spread, [1, k]))
        var part = s.p.mul(s.p.mul(spread, spread), share)
        var under = s.p.add(s.p.reshape(part, [k, 1]), s.p.reshape(part, [1, k]))
        free = s.p.div(s.p.mul(both, both), under)
        if call.output == 3:
            return free
        error = s.p.sqrt(s.p.scale(both, Float32(0.5)))
    if call.output == 2:
        return error
    var ranges = s.p.div(s.p.abs(gap), error)
    if not equal:
        # Games' and Howell's: the tail moves with the degrees of freedom too, by the range's own double integral
        if k * k * RANGE_PLACES * 97 > _MOST_PAIRS:
            return -1
        var beyond = range_above(s, ranges, k, free)
        stated_checked(s, beyond, s.answer)
        return beyond
    return s.call(String("stats.studentized_range.sf"), [String("x"), String("k"), String("df")],
                  [ranges, s.constant(Float64(k)), s.constant(df)], [k, k])


def _greatest_distance(call: RuleCall, mut s: RuleStatement, word: String) raises -> Int:
    var given = s.arg(word)
    if given < 0 or call.output > 2:
        return -1
    var x = _lines(call, s, given, 0)
    if x < 0:
        return -1
    var n = _extent(s, x)
    var ordered = _ranked(s, x)
    var below = _law_below(call, s, call.text("cdf", String("")), ordered)
    if below < 0:
        return -1
    var places = _counting(s.p, n)
    var share = Float32(1.0 / Float64(n))
    var up = s.p.sub(s.p.scale(s.p.add(places, s.p.number(places, Float32(1))), share), below)
    var down = s.p.sub(below, s.p.scale(places, share))
    var side = _side(call)
    var last = _end(s, x)
    var apart = up
    if side == "less":
        apart = down
    elif side != "greater":
        apart = s.p.join([up, down], s.p.rank(up) - 1)
    var statistic = s.p.largest(apart, last)
    if call.output == 0:
        return statistic
    if call.output == 2:  # the value where the statistic is reached
        var reached = s.hold(s.p.compare(RULE_GE, apart, statistic))
        var values = ordered if side == "less" or side == "greater" else s.p.join([ordered, ordered], s.p.rank(up) - 1)
        return s.p.div(_total(s, s.p.mul(reached, values)), _total(s, reached))
    return distance_tail(s, statistic, s.constant(Float64(n)), side, call.text("method", String("auto")))


def distance_tail(mut s: RuleStatement, statistic: Int, size: Int, side: String, how: String) raises -> Int:
    """The p-value of a sample's largest distance from a law, `size` its number of values: a number, or a masked sample's own count
    (metricsfn/rules_mstats.mojo; audit w1241a named it)."""
    var dims = s.p.dims(statistic)
    if side == "less" or side == "greater":
        return s.call(String("stats.ksone.sf"), [String("x"), String("n")], [statistic, size], dims)
    if how == "asymp":
        var far = s.p.reshape(s.p.mul(statistic, s.hold(s.p.sqrt(size))), dims)
        return s.call(String("stats.kstwobign.sf"), [String("x")], [far], dims)
    if how == "approx":
        var tail = s.p.scale(s.call(String("stats.ksone.sf"), [String("x"), String("n")], [statistic, size], dims), Float32(2))
        return s.formula(String("where(gt(t,1),1,t)"), [String("t")], [tail])
    return s.call(String("stats.kstwo.sf"), [String("x"), String("n")], [statistic, size], dims)


# ------------------------------------------------------------------------------------------------ bins
def _by_bins(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """One statistic of the values in each bin. The function's own numbers of the points' bins count the outer ones too."""
    var v = s.arg(String("values"))
    var how = call.text("statistic", String("mean"))
    if v < 0 or call.output != 0 or call.truth("expand_binnumbers", False) or s.p.rank(v) > 2 or len(s.others) != 1:
        return -1
    if (s.wants(String("x")) or s.wants(String("y")) or s.wants(String("sample")) or s.wants(String("bin_edges"))
            or s.wants(String("binned_statistic_result"))):
        return -1  # (every answer is a step function of the points' places and of the edges: refused by `fn_further_words`)
    var n = s.p.dim(v, -1)
    var sets = s.p.shapes[v].count() // max(n, 1)
    var lead = s.p.rank(v) - 1
    var cells = call.out_shape.count() // max(sets, 1)
    if n < 1 or sets * cells * n > _MOST_PAIRS:
        return -1
    if how == "count":
        # (a number of points: no value moves it)
        return s.p.add(s.answer, s.total(s.p.scale(v, Float32(0))))
    # each inner bin's number: its place along every dimension, from 1, in C order over the bins and two outer ones
    var numbers = _counting(s.p, cells)
    var place = -1
    var under = 1
    var outer = 1
    for back in range(call.out_shape.ndim - lead):  # small-loop(the dimensions: at most seven)
        var bins = call.out_shape.d[call.out_shape.ndim - 1 - back]
        var own = _formula(s.p, String("(1+floor(k/u)-b*floor(floor(k/u)/b))*w"),
                           [String("k"), String("u"), String("b"), String("w")],
                           [numbers, s.constant(Float64(under)), s.constant(Float64(bins)), s.constant(Float64(outer))],
                           List[String]())[0]
        place = own if place < 0 else s.p.add(place, own)
        under *= bins
        outer *= bins + 2
    var inside = s.hold(s.p.compare(RULE_EQ, s.p.reshape(place, [1, cells, 1]), s.p.reshape(s.others[0], [1, 1, n])))
    var count = s.p.sum(inside, [2])
    var lines = s.p.reshape(v, [sets, 1, n])
    var y: Int
    if how == "min" or how == "max" or how == "median":
        s.loose = True  # (a bin without a point answers NaN, which no value moves)
        var turned = s.p.scale(lines, Float32(-1)) if how == "min" else lines
        if how == "median":
            var kept = s.p.pick(inside, turned, s.p.number(turned, _GREAT))
            var ordered = _ranked(s, kept)
            var shares = _formula(s.p, String("0.5*eq(k,floor(0.5*(c-1)))+0.5*eq(k,floor(0.5*c))"), [String("k"), String("c")],
                                  [_counting(s.p, n), count], List[String]())[0]
            var chosen = s.p.pick(shares, ordered, s.p.number(ordered, Float32(0)))
            y = s.p.sum(s.p.mul(chosen, s.hold(shares)), [2])
        else:
            y = s.p.largest(s.p.pick(inside, turned, s.p.number(turned, -_GREAT)), [2])
            if how == "min":
                y = s.p.scale(y, Float32(-1))
        # (an empty bin's greatest value is no value's: it moves nothing)
        var some = s.p.compare(RULE_GE, count, s.p.number(count, Float32(1)))
        y = s.p.mul(y, s.hold(some))
    else:
        var total = s.p.sum(s.p.mul(inside, lines), [2])
        if how == "sum":
            y = total
        else:
            s.loose = True
            var size = _formula(s.p, String("where(gt(c,1),c,1)"), [String("c")], [count], List[String]())[0]
            var mean = s.p.div(total, size)
            y = mean
            if how == "std":
                var d = s.p.mul(inside, s.p.sub(lines, mean))
                var variance = s.p.div(s.p.sum(s.p.mul(d, d), [2]), size)
                y = s.formula(String("where(le(c,1),0,sqrt(v))"), [String("c"), String("v")], [count, variance])
            elif how != "mean":
                return -1
    return s.p.reshape(y, call.out_shape.dims())


def _frequencies(call: RuleCall, mut s: RuleStatement, relative: Bool) raises -> Int:
    var a = s.arg(String("a"))
    if a < 0 or call.output > 2:
        return -1
    var x = s.p.line(a)
    var n = _extent(s, x)
    var bins = call.whole("numbins", 10)
    if bins < 1 or n < 1 or bins * n > _MOST_PAIRS:
        return -1
    var low: Int
    var width: Int
    var limits = call.at("defaultreallimits")
    if limits >= 0:
        if len(call.values[limits].numbers) != 2:
            return -1
        var first = call.values[limits].numbers[0]
        low = s.constant(first)
        width = s.constant((call.values[limits].numbers[1] - first) / Float64(bins))
    else:
        if bins < 2:
            return -1
        # the sample's range, half a step of bins - 1 wider at both ends
        var least = s.p.scale(s.p.largest(s.p.scale(x, Float32(-1)), [0]), Float32(-1))
        var most = s.p.largest(x, [0])
        var names: List[String] = [String("a"), String("b"), String("k")]
        var ends: List[Int] = [least, most, s.constant(Float64(bins))]
        low = s.formula(String("a-0.5*(b-a)/(k-1)"), names, ends)
        width = s.formula(String("(b-a)/(k-1)"), names, ends)
    if call.output > 0:
        return stated_beside(s, low if call.output == 1 else width)
    # the counts: linear in the weights, and step functions of the sample, refused in it (`fn_further_words`)
    var w = s.arg(String("weights"))
    if w < 0 or s.wants(String("a")) or s.p.shapes[w].count() != n:
        return -1
    var last = s.constant(Float64(bins))
    var bin = _formula(s.p, String("i=floor((x-l)/h);where(eq(x,l+h*k),k-1,i)"),
                       [String("x"), String("l"), String("h"), String("k")], [x, low, width, last], List[String]())[0]
    var column = s.p.reshape(_counting(s.p, bins), [bins, 1])
    var row = s.p.reshape(bin, [1, n])
    # (a cumulative count holds every bin up to its own, and none below the lowest limit)
    var held = s.p.compare(RULE_EQ if relative else RULE_LE, row, column)
    if not relative:
        held = s.p.mul(held, s.p.compare(RULE_GE, row, s.p.number(row, Float32(0))))
    var counts = s.p.line(s.p.matmul(s.hold(held), s.p.reshape(w, [n, 1])))
    if relative:
        counts = s.p.scale(counts, Float32(1.0 / Float64(n)))
    stated_checked(s, counts, s.answer)
    return counts


def _clipped(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The values kept are those between the function's own two limits."""
    var a = s.arg(String("a"))
    if a < 0 or call.output > 2:
        return -1
    var x = s.p.line(a)
    var n = _extent(s, x)
    var low = s.p.reshape(s.others[0], [1])
    var high = s.p.reshape(s.others[1], [1])
    var kept = s.hold(s.p.mul(s.p.compare(RULE_GE, x, low), s.p.compare(RULE_LE, x, high)))
    var count = s.p.sum(kept, [0])
    if call.output == 0:
        # the k-th value kept is the one with k kept before it
        var m = call.out_shape.count()
        if m < 1 or m * n > _MOST_PAIRS:
            return -1
        var ones = s.p.pattern(n, RULE_LE)  # (row <= column: the sum along the rows counts the kept up to a value)
        var before = s.p.sub(s.p.line(s.p.matmul(s.p.reshape(kept, [1, n]), ones)), s.p.number(kept, Float32(1)))
        var chosen = s.p.compare(RULE_EQ, s.p.reshape(before, [1, n]), s.p.reshape(_counting(s.p, m), [m, 1]))
        var table = s.hold(s.p.mul(chosen, s.p.reshape(kept, [1, n])))
        return s.p.line(s.p.matmul(table, s.p.reshape(x, [n, 1])))
    var mean = s.p.div(s.p.sum(s.p.mul(kept, x), [0]), count)
    var d = s.p.mul(kept, s.p.sub(x, mean))
    var deviation = s.p.sqrt(s.p.div(s.p.sum(s.p.mul(d, d), [0]), count))
    var reach = -call.real("low", 4.0) if call.output == 1 else call.real("high", 4.0)
    var limit = s.p.add(mean, s.p.scale(deviation, Float32(reach)))
    stated_checked(s, limit, s.answer)
    return limit


def _step_function(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The probability of the last quantile not above x; below every one 0, or 1 of the survival function."""
    var quantiles = s.arg(String("quantiles"))
    var probabilities = s.arg(String("probabilities"))
    var x = s.number_or(call, String("x"), 0.0)
    if quantiles < 0 or probabilities < 0 or call.output != 0 or s.wants(String("quantiles")) or s.wants(String("x")):
        return -1  # (a step function of x and of the quantiles)
    var n = s.p.shapes[quantiles].count()
    var m = s.p.shapes[x].count()
    if n < 1 or s.p.shapes[probabilities].count() != n or m * n > _MOST_PAIRS:
        return -1
    var up_to = s.p.compare(RULE_LE, s.p.reshape(quantiles, [1, n]), s.p.reshape(x, [m, 1]))
    var count = s.p.sum(up_to, [1])
    var own = s.p.add(_counting(s.p, n), s.p.full([n], Float32(1)))
    var table = s.hold(s.p.compare(RULE_EQ, count, s.p.reshape(own, [1, n])))
    var made = s.p.line(s.p.matmul(table, s.p.reshape(probabilities, [n, 1])))
    if call.truth("sf", False):
        var none = s.p.compare(RULE_EQ, count, s.p.number(count, Float32(0)))
        made = s.p.add(made, s.p.line(none))
    return made
