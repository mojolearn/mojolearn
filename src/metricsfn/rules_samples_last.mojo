# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""TESTS, CORRECTIONS AND SEARCHES OF SAMPLES AS THEIR OWN FORMULAS (lane w1247, 2026-12-31), one statement each
(autograd/function_rule_state.mojo). A place in a sorted sample, a rejection, a count and a drawn sample stand still between their
jumps: the gradient goes to the values that are picked. Every statement is held to the function's own answer (`stated_checked`).

  dunnett               means, their standard errors and the statistic; the p-value 1 - E_s E_z prod_i Phi((c s - l_i z) / r_i) (two-sided the
                        difference of two Phi), l_i^2 = n_i / (n_0 + n_i), r_i^2 = 1 - l_i^2: 96 places of log s, 97 or more of z
  false_discovery_control, multipletests   of the sorted p: the least from the top of m p_(j) / j (times 1 + 1/2 + .. for 'by'), the greatest
                        from the bottom of (m - j + 1) p_(j) or of Sidak's 1 - (1 - p)^k, held to 1; Hommel's by its table; the two-stage
                        methods the first times a number that a count of rejections sets; the local rate (p_b - p_a) m / (b - a) over a
                        segment of Grenander's hull, whose ends are where the answer changes. The order of the p-values stands still between
                        ties: where one of two EQUAL p-values carries an answer below 1 (the least of m p_(j) / j is that of the greater of
                        the two) the answer has a corner, and the backward is refused; two different p-values with one m p_(j) / j share the
                        gradient, as the greatest of a slice does everywhere in the library
  epps_singleton_2samp  W = n g' C^-1 g of the cosines and sines at t over half the pooled interquartile range, and its chi-square tail
  wasserstein_distance_nd   the envelope theorem: with the plan gamma and the multipliers y of its linear program (optimize.linprog),
                        dD = sum gamma_ij d|u_i - v_j| + sum y_k db_k, b the shares of the weights: the derivative of a linear program's
                        least value is its solution (in the costs) and its multipliers (in the right side), so the backward solves the one
                        program the function solves, with no search of its own. In the weights only where the multipliers are unique (a plan of
                        m + n - 1 moves), refused elsewhere; in the points at the plan found, where several cost the same
  ecdf_confidence_interval   Greenwood's variance S^2 sum d / (n (n - d)), or its 'log-log' form
  estimated_cdf         between two neighbours a <= y < b of the sample (k - alpha + (y - a) / (b - a)) / (n + 1 - alpha - beta)
  quantile_test, binomtest   binomial tails in p, by the beta density; the two-sided binomial test the sum of the masses no more likely
  poisson_means_test    the statistic; the p-value the sum of the products of two Poisson masses over the pairs at least as extreme
  quantile_test_confidence_interval   its ends are observations
  sobol_indices         Saltelli's ratios of the values f_A, f_B and f_AB
  goodness_of_fit       the statistic at the fitted parameters, which move with the data: in closed form for norm, expon, uniform and
                        laplace, else by the implicit function theorem (metricsfn/rules_fitted.mojo)
  monte_carlo_test      the statistic (autograd/function_rule_statistics.mojo)
  fit                   the implicit function theorem; a parameter at an end of its bounds stands still
  covariance_from_*, covariance_whiten, _colorize, _matrix, _log_pdet   the parts (x_prep/stats_covariance.mojo THE PARTS) of a diagonal, a
                        precision, a Cholesky factor or eigenvalues, and what the methods of stats.Covariance make of them

A P-VALUE THAT COUNTS DRAWN SAMPLES has no gradient, and is refused.

CARE: once per node, output and set of shapes; a table holds a value a pair and is refused above 16 million. State: none. Unsafe memory
operations: none."""
from core.d64_words import dsqrt64
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GE, RULE_LE, RULE_LT
from autograd.function_rule_rows import _running as running_sum
from autograd.function_rule_state import RuleStatement, stated_beside, stated_checked, stated_number
from autograd.function_rule_statistics import named_statistic
from autograd.function_rule_steps import _counting, _formula
from autograd.rule_text import rule_array_names, rule_cut, rule_row
from metricsfn.rules_chi_places import chi_places, series_log_sum
from metricsfn.rules_fitted import fitted_parameters
from metricsfn.rules_law_rows import law_named
from metricsfn.rules_laws_table import LAW_RULES
from metricsfn.rules_power_transform import (
    lines_centred as _centred, lines_extent as _extent, lines_total as _total,
)
from metricsfn.rules_samples import _at_quantile, _average, _lines, _plain, _ranked, _side, _squares, _still

comptime LAST_RULE = 22351
#: the functions of which a SETTING may be a tensor (RULE_T_VALUES)
comptime LAST_SETTINGS_RULE = 22352

#: function | the arguments it is served in | what the refusal adds
comptime LAST_NAMES: StaticString = """
stats.dunnett|samples, control|
stats.false_discovery_control|ps|
stats.multipletests|pvals|, of the corrected values
stats.epps_singleton_2samp|x, y|, of samples of one dimension
stats.wasserstein_distance_nd|u_values, v_values, u_weights, v_weights|
stats.ecdf_confidence_interval|probabilities, sf, n, d|
stats.estimated_cdf|x, y|, of a sample of one dimension by a method that draws a line between two observations
stats.quantile_test_confidence_interval|x|
stats.sobol_indices|f_A, f_B, f_AB|
stats.goodness_of_fit|data|, of the statistic and the fitted parameters: the p-value counts drawn samples
stats.monte_carlo_test|data|, of the statistic: the p-value counts drawn samples
stats.fit|data|, with method='mle', a continuous distribution and bounds for each parameter that is searched
stats.binomtest|p|, with n given as a number of at most 4096 for the two-sided test
stats.covariance_from_diagonal|diagonal|
stats.covariance_from_precision|precision, covariance|
stats.covariance_from_cholesky|cholesky|
stats.covariance_from_eigendecomposition|eigenvalues, eigenvectors|
stats.covariance_whiten,stats.covariance_colorize|parts, x|
stats.covariance_matrix,stats.covariance_log_pdet|parts|
"""
comptime LAST_SETTINGS: StaticString = """
stats.quantile_test|p|, of the p-value: x and q it counts by
stats.poisson_means_test|n1, n2, diff|
"""

comptime _MOST_PAIRS = 16777216
comptime _GREAT = Float32(3.4028234e38)


def fn_last_find(name: String) raises -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    var row = String("")
    if rule_row(LAST_NAMES, name, row) >= 0:
        return LAST_RULE
    return LAST_SETTINGS_RULE if rule_row(LAST_SETTINGS, name, row) >= 0 else -1


def fn_last_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    var row = String("")
    if rule_row(LAST_NAMES, name, row) < 0 and rule_row(LAST_SETTINGS, name, row) < 0:
        return String("")
    var columns = rule_cut(row, ord("|"))
    return String(". Its rule gives gradients with respect to ") + columns[1] + columns[2]


def fn_last_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The function's other answers a statement reads: the parameters goodness_of_fit found."""
    if call.name != "stats.goodness_of_fit":
        return
    var row = String("")
    if rule_row(LAW_RULES, call.text("dist", String("")), row) < 0:
        return
    for k in range(3, 5):  # small-loop(loc and scale)
        outputs.append(k)
        dims.append(List[Int]())
    var shapes = len(rule_array_names(rule_cut(row, ord("|"))[1]))
    if shapes > 0:
        outputs.append(5)
        dims.append([shapes])


def fn_last_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula (module note); -1: no rule for these arguments."""
    if not _plain(call):
        return -1
    var name = String(call.name[byte=6:])
    if name == "dunnett":
        return _dunnett(call, s)
    if name == "false_discovery_control" or name == "multipletests":
        return _corrected(call, s, name == "multipletests")
    if name == "epps_singleton_2samp":
        return _waves(call, s)
    if name == "wasserstein_distance_nd":
        return _transport(call, s)
    if name == "ecdf_confidence_interval":
        return _greenwood(call, s)
    if name == "estimated_cdf":
        return _on_a_line(call, s)
    if name == "quantile_test":
        return _quantile_tail(call, s)
    if name == "binomtest":
        return _binomial_tail(call, s)
    if name == "poisson_means_test":
        return _two_rates(call, s)
    if name == "quantile_test_confidence_interval":
        return _observations(call, s)
    if name == "sobol_indices":
        return _shares_of_variance(call, s)
    if name == "goodness_of_fit":
        return _goodness(call, s)
    if name == "monte_carlo_test":
        return _named(call, s)
    if name == "fit":
        return _searched(call, s)
    if name.startswith("covariance_from_"):
        return _parts_made(call, s, String(name[byte=16:]))
    return _parts_read(call, s, String(name[byte=11:]))


def _plus(mut s: RuleStatement, known: Int, moves: Int) raises -> Int:
    """`known`, a number no gradient passes, moving as `moves` does."""
    return s.p.add(known, s.p.sub(moves, s.hold(moves)))


# ------------------------------------------------------------------------------------------------ Dunnett
def _dunnett(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var samples = s.items(String("samples"))
    var control = s.arg(String("control"))
    var k = len(samples)
    if control < 0 or k < 1 or call.output > 6:
        return -1
    if call.output > 3:
        return _still(call, s)
    samples.append(control)
    var means = List[Int]()
    var spreads = -1
    var sizes = List[Float64]()
    var whole = 0.0
    for j in range(k + 1):  # small-loop(the samples and the control)
        var line = s.p.line(samples[j])
        means.append(_average(s, line))
        var own = _squares(s, line)
        spreads = own if spreads < 0 else s.p.add(spreads, own)
        sizes.append(Float64(_extent(s, line)))
        whole += sizes[j]
    var df = whole - Float64(k + 1)
    if df < 1.0:
        return -1
    var last = means.pop()
    var gap = s.p.sub(s.p.join(means, 0), last)
    if call.output == 2:
        return gap
    var roots = List[Int]()
    var loads = List[Int]()
    var rests = List[Int]()
    var steepest = 1.0
    for j in range(k):  # small-loop(the samples)
        roots.append(s.constant(dsqrt64(1.0 / sizes[j] + 1.0 / sizes[k])))
        loads.append(s.constant(dsqrt64(sizes[j] / (sizes[k] + sizes[j]))))
        rests.append(s.constant(dsqrt64(sizes[k] / (sizes[k] + sizes[j]))))
        steepest = max(steepest, dsqrt64(sizes[j] / sizes[k]))
    var error = s.p.mul(s.p.sqrt(s.p.scale(spreads, Float32(1.0 / df))), s.p.join(roots, 0))
    if call.output == 3:
        return error
    var statistic = s.p.div(gap, error)
    if call.output == 0:
        return statistic
    var side = _side(call)
    var bound = statistic
    if side == "less":
        bound = s.p.scale(statistic, Float32(-1))
    elif side != "greater":
        bound = s.p.abs(statistic)
    # the places of z: 0.177 apart, or a sixth of the length over which the sharpest factor turns
    var nz = 96 * max(1, Int(steepest + 0.999)) + 1
    if k * k * 96 * nz > _MOST_PAIRS:
        return -1
    var degrees = s.p.full([1, 1], Float32(df))
    var steps = -1
    var logs = chi_places(s, degrees, steps)
    var z = _formula(s.p, String("17*i/m-8.5"), [String("i"), String("m")], [_counting(s.p, nz), s.constant(Float64(nz - 1))],
                     List[String]())[0]
    var over = _formula(s.p, String("v*(x-0.5*expm1(2*x))+d-0.5*z*z"), [String("v"), String("x"), String("d"), String("z")],
                        [degrees, logs, steps, z], List[String]())[0]
    var text = String("log(ndtr((c*exp(x)-l*z)/r)")
    if side != "less" and side != "greater":
        text += "-ndtr((-c*exp(x)-l*z)/r)"
    var each = s.formula(text + "+1e-30)", [String("c"), String("x"), String("z"), String("l"), String("r")],
                         [s.p.reshape(bound, [k, 1, 1, 1]), s.p.reshape(logs, [96, 1, 1]), s.p.reshape(z, [nz, 1]),
                          s.p.join(loads, 0), s.p.join(rests, 0)])
    var all = s.p.reshape(s.p.sum(each, [3]), [k, 96, nz])
    var top = series_log_sum(s, s.p.add(all, over), -1, 2)
    var under = s.hold(series_log_sum(s, s.p.reshape(over, [1, 96, nz]), -1, 2))
    var beyond = s.formula(String("1-exp(t-u)"), [String("t"), String("u")], [top, under])
    stated_checked(s, beyond, s.answer)
    return _plus(s, s.p.line(s.answer), beyond)


# ------------------------------------------------------------------------------------------------ corrected p-values
def _held_to_one(mut s: RuleStatement, v: Int) raises -> Int:
    return s.formula(String("where(gt(v,1),1,v)"), [String("v")], [v])


def _tied(mut s: RuleStatement, p: Int, m: Int) raises -> Int:
    """(rows, 1, m): 1 where a value of the sorted p equals a neighbour."""
    var rows = s.p.dim(p, 0)
    var none = s.p.full([rows, 1], Float32(0))
    if m < 2:
        return s.p.reshape(none, [rows, 1, 1])
    var pairs = s.p.compare(RULE_EQ, s.p.narrow(p, 1, 1, m - 1), s.p.narrow(p, 1, 0, m - 1))
    var both = s.p.add(s.p.join([none, pairs], 1), s.p.join([pairs, none], 1))
    return s.p.reshape(both, [rows, 1, m])


def _no_corner(mut s: RuleStatement, carries: Int, tied: Int, answer: Int) raises:
    """Refuses where a tied p-value is among those that carry (`carries`) an `answer` below 1."""
    var bad = _formula(s.p, String("w*t*lt(a,1)"), [String("w"), String("t"), String("a")], [carries, tied, answer], List[String]())[0]
    s.refuse(bad, String("two equal p-values carry an answer, which moves with the greater or the less of them"))


def _running(mut s: RuleStatement, v: Int, m: Int, least: Bool, p: Int) raises -> Int:
    """By row of v (rows, m), made of the sorted p one by one: the least value from each place to the top (`least`), or the greatest from
    the bottom up to it."""
    var rows = s.p.dim(v, 0)
    var turned = s.p.scale(v, Float32(-1)) if least else v
    var beside = s.p.pattern(m, RULE_LE if least else RULE_GE)
    var table = s.p.pick(beside, s.p.reshape(turned, [rows, 1, m]), s.p.full([1, 1, 1], -_GREAT))
    var greatest = s.p.largest(table, [2])
    var top = s.p.reshape(greatest, [rows, m])
    var made = s.p.scale(top, Float32(-1)) if least else top
    _no_corner(s, s.p.compare(RULE_EQ, table, greatest), _tied(s, p, m), s.p.reshape(made, [rows, m, 1]))
    return made


def _corrected(call: RuleCall, mut s: RuleStatement, several: Bool) raises -> Int:
    var p = s.arg(String("pvals") if several else String("ps"))
    if p < 0 or call.output != (1 if several else 0) or s.p.rank(p) < 1 or s.p.rank(p) > 2:
        return -1
    # one set a row
    var turned = False
    var rows = s.p.reshape(p, [1, s.p.shapes[p].count()])
    if not several and s.p.rank(p) == 2 and not (call.named("axis") and call.at("axis") < 0):
        var axis = call.whole("axis", 0)
        turned = axis == 0 or axis == -2
        rows = s.p.transpose(p) if turned else p
    var m = s.p.dim(rows, 1)
    if m < 1 or s.p.dim(rows, 0) * m * m > _MOST_PAIRS:
        return -1
    var order = s.places(rows, False)
    var ordered = s.picked(rows, order)
    var how = call.text("method", String("hs") if several else String("bh")).lower()
    var known = s.p.reshape(s.answer, call.out_shape.dims())
    known = s.p.transpose(known) if turned else s.p.reshape(known, s.p.dims(rows))
    var sorted_answer = several and call.whole("returnsorted", 0) != 0
    var known_sorted = known if sorted_answer else s.picked(known, order)
    var made = _by_method(s, how, ordered, m, known_sorted)
    if made < 0:
        return -1
    if not sorted_answer:
        made = s.picked(made, s.places(order, False))
    stated_checked(s, made, known)
    return s.p.transpose(made) if turned else made


def _by_method(mut s: RuleStatement, how: String, p: Int, m: Int, known: Int) raises -> Int:
    """The corrected values of the sorted p (rows, m), sorted; `known`: the function's own."""
    var names: List[String] = [String("p"), String("i"), String("m")]
    var values: List[Int] = [p, _counting(s.p, m), s.constant(Float64(m))]
    if how == "b" or how.startswith("bonf"):
        return _held_to_one(s, s.formula(String("p*m"), names, values))
    if how == "s" or how == "sidak":
        return s.formula(String("-expm1(m*log1p(-p))"), names, values)
    if how == "h" or how == "holm":
        return _held_to_one(s, _running(s, s.formula(String("p*(m-i)"), names, values), m, False, p))
    if how == "hs" or how == "holm-sidak":
        return _held_to_one(s, _running(s, s.formula(String("-expm1((m-i)*log1p(-p))"), names, values), m, False, p))
    if how == "sh" or how == "simes-hochberg":
        return _held_to_one(s, _running(s, s.formula(String("p*(m-i)"), names, values), m, True, p))
    if how == "fdr_gbs":
        return _held_to_one(s, _running(s, s.formula(String("(m-i)/(i+1)*p/(1-p)"), names, values), m, False, p))
    if how == "ho" or how == "hommel":
        return _hommel(s, p, m)
    if how == "lfdr" or how == "lfdr_sl":
        return _local_rate(s, p, m, known)
    var step_up = s.formula(String("p*m/(i+1)"), names, values)
    if how == "by" or how == "fdr_by" or how == "fdr_n" or how == "fdr_c" or how == "fdrn" or how == "fdrcorr":
        var harmonic = 0.0
        for j in range(m):  # small-loop(the harmonic number)
            harmonic += 1.0 / Float64(j + 1)
        step_up = s.p.scale(step_up, Float32(harmonic))
    var made = _held_to_one(s, _running(s, step_up, m, True, p))
    if how.startswith("fdr_ts") or how.startswith("fdr_2s") or how == "fdr_twostage":
        # (the share of true hypotheses the first stage counted: a number of rejections)
        var share = _formula(s.p, String("k/where(gt(v,0),v,1)"), [String("k"), String("v")], [known, made], List[String]())[0]
        return _held_to_one(s, s.p.mul(made, s.hold(share)))
    return made


def _hommel(mut s: RuleStatement, p: Int, m: Int) raises -> Int:
    """Over the sizes k = 2 .. m of a set of the greatest values: c_k = min_j k p_(m - k + j) / j; each value the greatest of itself and, over
    k, of c_k where it is in the set, of min(k p, c_k) where it is not."""
    if m < 2:
        return p
    var rows = s.p.dim(p, 0)
    var sizes = s.p.reshape(s.p.add(_counting(s.p, m - 1), s.constant(2.0)), [m - 1, 1])
    var names: List[String] = [String("p"), String("i"), String("m"), String("k")]
    var values: List[Int] = [s.p.reshape(p, [rows, 1, m]), _counting(s.p, m), s.constant(Float64(m)), sizes]
    var each = s.formula(String("j=i-m+k+1;where(ge(j,1),-k*p/where(ge(j,1),j,1),-3.4e38)"), names, values)
    var top = s.p.largest(each, [2])
    var least = s.p.scale(top, Float32(-1))
    names.append(String("c"))
    values.append(least)
    var one = s.formula(String("where(ge(i,m-k),c,where(lt(k*p,c),k*p,c))"), names, values)
    var greatest = s.p.largest(one, [1])
    var most = s.p.reshape(greatest, [rows, m])
    # the sizes k whose c_k a tied p-value carries, where that c_k is the answer
    var held = s.p.largest(s.p.mul(s.p.compare(RULE_EQ, each, top), _tied(s, p, m)), [2])
    var reads = _formula(s.p, String("where(ge(i,m-k),1,le(c,k*p))"), names, values, List[String]())[0]
    _no_corner(s, s.p.mul(s.p.compare(RULE_EQ, one, greatest), reads), held, greatest)
    return _held_to_one(s, s.most_of(p, most))


def _local_rate(mut s: RuleStatement, p: Int, m: Int, known: Int) raises -> Int:
    """The segments of the hull are the runs of one answer (an answer of 1, held there, stands still)."""
    var rows = s.p.dim(p, 0)
    var tall = s.p.reshape(known, [rows, m, 1])
    var wide = s.p.reshape(known, [rows, 1, m])
    var line = s.p.reshape(p, [rows, 1, m])
    var least = s.p.full([1, 1, 1], -_GREAT)
    var own = s.p.compare(RULE_EQ, wide, tall)
    var count = s.p.sum(own, [2])
    var end = s.p.largest(s.p.pick(own, line, least), [2])
    # (0 before the first segment)
    var below = s.p.compare(RULE_LT, wide, tall)
    var start = s.p.largest(s.p.pick(below, line, s.p.full([1, 1, 1], Float32(0))), [2])
    # (the points at the two ends of each segment)
    var ends = s.p.add(s.p.mul(own, s.p.compare(RULE_EQ, line, end)), s.p.mul(below, s.p.compare(RULE_EQ, line, start)))
    _no_corner(s, ends, _tied(s, p, m), tall)
    var made = s.formula(String("where(ge(q,1),1,m*(b-a)/c)"), [String("q"), String("m"), String("b"), String("a"), String("c")],
                         [tall, s.constant(Float64(m)), end, start, count])
    return s.p.reshape(made, [rows, m])


# ------------------------------------------------------------------------------------------------ Epps and Singleton
def _waves(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("x"))
    var y = s.arg(String("y"))
    if x < 0 or y < 0 or s.p.rank(x) != 1 or s.p.rank(y) != 1 or call.output > 1:
        return -1
    var nx = _extent(s, x)
    var ny = _extent(s, y)
    if nx < 5 or ny < 5:
        return -1
    var points: List[Float64] = [0.4, 0.8]
    var at = call.at("t")
    if at >= 0:
        points = call.values[at].numbers.copy()
    var count = len(points)
    if count < 1 or count > 16:
        return -1
    var column = List[Int]()
    for k in range(count):  # small-loop(the points: at most sixteen)
        column.append(s.constant(points[k]))
    var ordered = _ranked(s, s.p.join([x, y], 0))
    var lower = _at_quantile(s, ordered, 0.25, String("linear"))
    var upper = _at_quantile(s, ordered, 0.75, String("linear"))
    var scale = s.p.scale(s.p.sub(upper, lower), Float32(0.5))
    var turned = s.p.reshape(s.p.div(s.p.join(column, 0), scale), [count, 1])
    var both = Float64(nx + ny)
    var given: List[Int] = [x, y]
    var means = List[Int]()
    var spread = -1
    for j in range(2):  # small-loop(the two samples)
        var n = _extent(s, given[j])
        var angle = s.p.mul(turned, s.p.reshape(given[j], [1, n]))
        var wave = s.p.join([s.cos(angle), s.sin(angle)], 0)
        means.append(_average(s, wave))
        var d = _centred(s, wave)
        # (the covariance has the divisor n, and counts n_x + n_y times over n)
        var own = s.p.scale(s.p.matmul(d, s.p.transpose(d)), Float32(both / (Float64(n) * Float64(n))))
        spread = own if spread < 0 else s.p.add(spread, own)
    var gap = s.p.sub(means[0], means[1])
    var inverse = s.call(String("linalg.inv"), [String("a")], [spread], s.p.dims(spread))
    var statistic = s.p.scale(s.p.line(s.p.matmul(s.p.transpose(gap), s.p.matmul(inverse, gap))), Float32(both))
    if max(nx, ny) < 25:
        var least = s.formula(String("w/(1+pow(n,-0.45)+10.1*(pow(a,-1.7)+pow(b,-1.7)))"),
                              [String("w"), String("n"), String("a"), String("b")],
                              [statistic, s.constant(both), s.constant(Float64(nx)), s.constant(Float64(ny))])
        statistic = least
    if call.output == 1:
        statistic = s.special(String("chdtrc"), [s.constant(Float64(2 * count)), statistic])
    stated_checked(s, statistic, s.answer)
    return statistic


# ------------------------------------------------------------------------------------------------ the cheapest transport
def _transport(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var u = s.arg(String("u_values"))
    var v = s.arg(String("v_values"))
    if u < 0 or v < 0 or s.p.rank(u) < 1 or s.p.rank(u) > 2 or s.p.rank(u) != s.p.rank(v):
        return -1
    var m = s.p.dim(u, 0)
    var n = s.p.dim(v, 0)
    var d = s.p.dim(u, 1) if s.p.rank(u) == 2 else 1
    if m * n * (m + n) > _MOST_PAIRS or m * n * d > _MOST_PAIRS or s.p.shapes[v].count() != n * d:
        return -1
    var apart = s.p.sub(s.p.reshape(u, [m, 1, d]), s.p.reshape(v, [1, n, d]))
    var squares = s.p.reshape(s.p.sum(s.p.mul(apart, apart), [2]), [m * n])
    # (two points in one place: their distance has a corner there, and stands still)
    var distances = s.formula(String("where(gt(q,0),sqrt(where(gt(q,0),q,1)),0)"), [String("q")], [squares])
    # what leaves each point and what comes to each but the last, whose equation is the others'
    var shares = List[Int]()
    var rows = List[Int]()
    for side in range(2):  # small-loop(the two distributions)
        var own = m if side == 0 else n
        var weights = s.arg(String("u_weights") if side == 0 else String("v_weights"))
        var share: Int
        if weights < 0:
            share = s.p.full([own], Float32(1.0 / Float64(own)))
        else:
            share = s.p.div(s.p.line(weights), s.total(weights))
        var unit = s.p.pattern(own, RULE_EQ)
        var ones = s.p.full([1, m, n], Float32(1))
        var beside: List[Int] = [m, m, 1]
        if side == 1:
            beside = [n, 1, n]
        var row = s.p.reshape(s.p.mul(ones, s.p.reshape(unit, beside)), [own, m * n])
        if side == 1:
            if n == 1:
                continue
            share = s.p.narrow(share, 0, 0, n - 1)
            row = s.p.narrow(row, 0, 0, n - 1)
        shares.append(share)
        rows.append(row)
    var share = s.p.join(shares, 0)
    var equations = s.p.join(rows, 0)
    var plan = s.p.call(String("optimize.linprog"), [s.hold(distances), equations, s.hold(share)],
                        String("\"c\": {\"@input\": 0}, \"A_eq\": {\"@input\": 1}, \"b_eq\": {\"@input\": 2}"), [m * n])
    var prices = s.p.output(plan, 9, [m + n - 1])  # (eqlin_marginals: what a unit more of each equation costs)
    var cost = s.total(s.p.mul(s.hold(plan), distances))
    stated_checked(s, cost, s.answer)
    if not s.wants(String("u_weights")) and not s.wants(String("v_weights")):
        return cost
    # the prices are the slopes in the shares only where they are the one solution of the dual program: at a plan of m + n - 1 moves. With
    # fewer (two sets of points of equal weights: some shares are met exactly) one more grain at a point costs another price than one less
    var moves = _formula(s.p, String("gt(x,0.000001)"), [String("x")], [s.p.reshape(plan, [m * n])], List[String]())[0]
    s.refuse(_formula(s.p, String("lt(c,k-0.5)"), [String("c"), String("k")], [s.p.sum(moves, [0]), s.constant(Float64(m + n - 1))],
                      List[String]())[0],
             String("the cheapest transport meets some weights exactly, so the distance has a corner in the weights there"))
    var moved = s.total(s.p.mul(s.p.sub(share, s.hold(share)), s.hold(prices)))
    return s.p.add(cost, moved)  # (a price each share: what a unit more of it costs)


# ------------------------------------------------------------------------------------------------ empirical distribution functions
def _greenwood(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var given = List[Int]()
    var names: List[String] = [String("probabilities"), String("sf"), String("n"), String("d")]
    for k in range(4):  # small-loop(the result's fields)
        var v = s.arg(names[k])
        if v < 0:
            return -1
        given.append(s.p.line(v))
    var level = call.real("confidence_level", 0.95)
    var each = s.formula(String("where(gt(n-d,0),d/(n*where(gt(n-d,0),n-d,1)),0)"), [String("n"), String("d")], [given[2], given[3]])
    var known = s.p.line(s.answer)
    var inside = _formula(s.p, String("eq(r,r)"), [String("r")], [known], List[String]())[0]
    s.loose = True  # (the last place has no variance: its answer is NaN, and moves with nothing)
    var upper = call.output == 1
    if call.output > 1:
        return -1
    var by: List[String] = [String("P"), String("S"), String("V"), String("z"), String("i")]
    var spread = running_sum(s, each, 0, False)
    var values: List[Int] = [given[0], given[1], spread, s.formula(String("ndtri(p)"), [String("p")], [s.constant(0.5 + 0.5 * level)]),
                             s.hold(inside)]
    # the root of a variance of 0, before the first death, stands still
    var text = String("E=where(gt(V,0),sqrt(where(gt(V,0),V,1)),0);")
    if call.text("method", String("linear")).lower() == "linear":
        text += String("Y=where(i,P+z*S*E,0);") if upper else String("Y=where(i,P-z*S*E,0);")
    else:
        # log(-log S) and its deviation E / |log S|; the distribution function's interval is 1 less the survival function's
        var turned = call.truth("cdf", True)
        text += "L=log(where(i,S,0.5));"
        text += String("C=exp(L*exp(-z*E/L));") if upper == turned else String("C=exp(L*exp(z*E/L));")
        text += String("Y=where(i,1-C,0);") if turned else String("Y=where(i,C,0);")
    var made = s.formula(text + "where(lt(Y,0),0,where(gt(Y,1),1,Y))", by, values)
    stated_checked(s, made, s.p.pick(s.hold(inside), known, s.p.number(known, Float32(0))))
    return stated_beside(s, s.p.pick(s.hold(inside), made, known))


def _on_a_line(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("x"))
    var y = s.arg(String("y"))
    if x < 0 or y < 0 or s.p.rank(x) != 1 or s.p.rank(y) > 1:
        return -1
    var how = call.text("method", String("linear"))
    var alpha = 0.0
    var beta = 0.0
    if how == "interpolated_inverted_cdf":
        beta = 1.0
    elif how == "hazen":
        alpha = 0.5
    elif how == "linear":
        alpha = 1.0
    elif how == "median_unbiased":
        alpha = 1.0 / 3.0
    elif how == "normal_unbiased":
        alpha = 0.375
    elif how != "weibull":
        return -1  # (a share of the sample: a step)
    if how != "interpolated_inverted_cdf":
        beta = alpha
    var n = s.p.dim(x, 0)
    var m = s.p.shapes[y].count()
    if n * m > _MOST_PAIRS:
        return -1
    var row = s.p.reshape(x, [1, n])
    var column = s.p.reshape(y, [m, 1])
    var up_to = s.p.compare(RULE_LE, row, column)
    var count = s.p.sum(up_to, [1])
    var inside = _formula(s.p, String("ge(k,1)*le(k,n-1)"), [String("k"), String("n")], [count, s.constant(Float64(n))],
                          List[String]())[0]
    inside = s.hold(inside)
    var least = s.p.full([1, 1], -_GREAT)
    var below = s.p.largest(s.p.pick(up_to, row, least), [1])
    var above = s.p.scale(s.p.largest(s.p.pick(up_to, least, s.p.scale(row, Float32(-1))), [1]), Float32(-1))
    below = s.p.pick(inside, below, s.p.full([1, 1], Float32(0)))
    above = s.p.pick(inside, above, s.p.full([1, 1], Float32(1)))
    var known = s.p.reshape(s.answer, [m, 1])
    s.refuse(_formula(s.p, String("i*eq(y,l)"), [String("i"), String("y"), String("l")], [inside, column, below], List[String]())[0],
             String("y is one of the observations, where the line turns"))
    var made = s.formula(String("where(i,(k-a+(y-l)/(h-l))*u,r)"),
                         [String("i"), String("k"), String("a"), String("y"), String("l"), String("h"), String("u"), String("r")],
                         [inside, count, s.constant(alpha), column, below, above,
                          s.constant(1.0 / (Float64(n) + 1.0 - alpha - beta)), known])
    stated_checked(s, made, known)
    return made


def _observations(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var given = s.arg(String("x"))
    if given < 0 or call.output > 1:
        return -1
    var x = _lines(call, s, given, 0)
    if x < 0:
        return -1
    var dims = s.p.lead(x, 1)
    dims.append(1)
    var known = s.p.reshape(s.answer, dims)
    s.loose = True  # (the open end of a one-sided interval is infinite, and stands still)
    s.refuse(_formula(s.p, String("1-eq(r,r)"), [String("r")], [known], List[String]())[0],
             String("the sample is too short for the bound"))
    var own = s.p.compare(RULE_EQ, x, known)
    var many = _formula(s.p, String("where(gt(c,0),c,1)"), [String("c")], [_total(s, own)], List[String]())[0]
    return s.p.div(_total(s, s.p.mul(own, x)), s.hold(many))


# ------------------------------------------------------------------------------------------------ tails in a probability or a rate
def _tail_of_sides(mut s: RuleStatement, side: String, upper: Int, lower: Int) raises -> Int:
    if side == "less" or side == "greater":
        return upper if upper >= 0 else lower
    return s.formula(String("t=2*where(lt(a,b),a,b);where(gt(t,1),1,t)"), [String("a"), String("b")], [upper, lower])


def _quantile_tail(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """With T1 of the n observations at most q and T2 below it: P(B >= T1), P(B <= T2), or twice the less of the two."""
    var given = s.arg(String("x"))
    if given < 0 or call.output > 2 or s.wants(String("x")) or s.wants(String("q")):
        return -1  # (every answer counts the observations about q: a step function of both)
    if call.output < 2:
        # (counts, which do not move with p)
        var by_p = s.arg(String("p"))
        return s.answer if by_p < 0 else s.p.add(s.answer, s.total(s.p.scale(by_p, Float32(0))))
    var x = _lines(call, s, given, 0)
    if x < 0:
        return -1
    var n = s.constant(Float64(_extent(s, x)))
    var q = s.number_or(call, String("q"), 0.0)
    var p = s.number_or(call, String("p"), 0.5)
    var side = _side(call)
    var upper = -1
    var lower = -1
    if side != "greater":
        var below = s.p.sub(_total(s, s.p.compare(RULE_LE, x, q)), s.constant(1.0))
        upper = s.special(String("bdtrc"), [s.hold(below), n, p])
    if side != "less":
        var below = _total(s, s.p.compare(RULE_LT, x, q))
        lower = s.special(String("bdtr"), [s.hold(below), n, p])
    var made = _tail_of_sides(s, side, upper, lower)
    stated_checked(s, made, s.answer)
    return made  # (in p alone: x and q are counted)


def _binomial_tail(call: RuleCall, mut s: RuleStatement) raises -> Int:
    if call.output > 1 or s.wants(String("k")) or s.wants(String("n")):
        return -1
    if call.output == 0:
        return stated_beside(s, s.answer if s.p.rank(s.answer) > 0 else s.p.line(s.answer))
    var k = s.number_or(call, String("k"), 0.0)
    var n = s.number_or(call, String("n"), 1.0)
    var p = s.number_or(call, String("p"), 0.5)
    var side = _side(call)
    var made: Int
    if side == "less":
        made = s.special(String("bdtr"), [k, n, p])
    elif side == "greater":
        made = s.special(String("bdtrc"), [s.p.sub(k, s.constant(1.0)), n, p])
    else:
        # the masses of the counts 0 .. n that are no more likely than k's
        var most = 0.0
        if not stated_number(call, String("n"), most) or most < 1.0 or most > 4096.0:
            return -1
        var wide = s.p.dims(p)
        wide.append(1)
        var keys: List[String] = [String("k"), String("n"), String("p")]
        var size = s.constant(most)
        var tall = s.p.reshape(p, wide)
        wide[len(wide) - 1] = Int(most) + 1
        var masses = s.call(String("stats.binom.pmf"), keys, [_counting(s.p, Int(most) + 1), size, tall], wide)
        var own = s.call(String("stats.binom.pmf"), keys, [k, size, p], call.out_shape.dims())
        var dims = call.out_shape.dims()
        dims.append(1)
        var held = _formula(s.p, String("le(m,1.00001*o)"), [String("m"), String("o")], [masses, s.p.reshape(own, dims)],
                            List[String]())[0]
        var sum = _total(s, s.p.mul(masses, s.hold(held)))
        made = _held_to_one(s, s.p.reshape(sum, s.p.lead(sum, 1)))
    if s.p.shapes[made].count() != call.out_shape.count():
        made = s.p.add(made, s.p.full(call.out_shape.dims(), Float32(0)))
    stated_checked(s, made, s.answer)
    return made


def _two_rates(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The two counts of the null hypothesis have the means n1 (L + d) and n2 L, L = (k1 + k2) / (n1 + n2) - d n1 / (n1 + n2), at most k1 + k2 in
    all: 10 deviations and 30 past it no count is left."""
    if call.output > 1:
        return -1
    var first = call.real("k1", 0.0)
    var second = call.real("k2", 0.0)
    var names: List[String] = [String("n"), String("m"), String("d"), String("a"), String("b")]
    var values: List[Int] = [s.number_or(call, String("n1"), 1.0), s.number_or(call, String("n2"), 1.0),
                             s.number_or(call, String("diff"), 0.0), s.constant(first), s.constant(second)]
    var rate = s.formula(String("(a+b-d*n)/(n+m)"), names, values)
    s.refuse(s.p.compare(RULE_LE, rate, s.p.number(rate, Float32(0))), String("the null hypothesis' rate is not above 0"))
    var statistic = s.formula(String("(a/n-b/m-d)/sqrt(a/(n*n)+b/(m*m))"), names, values)
    if call.output == 0:
        stated_checked(s, statistic, s.answer)
        return statistic
    var all = first + second
    var top = Int(all + 10.0 * dsqrt64(all)) + 31
    if top * top > _MOST_PAIRS:
        return -1
    var places = _counting(s.p, top)
    names.append(String("L"))
    values.append(rate)
    var keys: List[String] = [String("k"), String("mu")]
    var one = s.call(String("stats.poisson.pmf"), keys, [places, s.formula(String("n*(L+d)"), names, values)], [top])
    var two = s.call(String("stats.poisson.pmf"), keys, [places, s.formula(String("m*L"), names, values)], [top])
    var pairs: List[String] = [String("n"), String("m"), String("d"), String("i"), String("j"), String("t")]
    var at: List[Int] = [values[0], values[1], values[2], s.p.reshape(places, [top, 1]), places, statistic]
    var side = _side(call)
    # (a pair with no count and no variance is no number, and is left out where d is 0)
    var text = String("u=i/n-j/m-d;V=i/(n*n)+j/(m*m);z=where(gt(V,0),u/sqrt(where(gt(V,0),V,1)),1e30*u);(1-eq(V,0)*eq(u,0))*")
    if side == "less":
        text += "le(z,t+0.000002*abs(t))"
    elif side == "greater":
        text += "ge(z,t-0.000002*abs(t))"
    else:
        text += "ge(abs(z),0.999998*abs(t))"
    var beyond = s.hold(_formula(s.p, text, pairs, at, List[String]())[0])
    var masses = s.p.matmul(s.p.reshape(one, [top, 1]), s.p.reshape(two, [1, top]))
    # another pair of counts exactly at the statistic (with n1 = n2 and diff 0 the two counts exchanged) enters or leaves the sum when n1,
    # n2 or diff moves: the p-value jumps there
    pairs.append(String("a"))
    pairs.append(String("b"))
    pairs.append(String("P"))
    at.append(values[3])
    at.append(values[4])
    at.append(masses)
    var at_edge = String("u=i/n-j/m-d;V=i/(n*n)+j/(m*m);z=where(gt(V,0),u/sqrt(where(gt(V,0),V,1)),1e30*u);(1-eq(i,a)*eq(j,b))*gt(P,0.0000001)*")
    at_edge += String("le(abs(z-t),0.000002*abs(t))") if side == "less" or side == "greater" else String("le(abs(abs(z)-abs(t)),0.000002*abs(t))")
    s.refuse(_formula(s.p, at_edge, pairs, at, List[String]())[0],
             String("another pair of counts is exactly as extreme as the one observed, so the p-value jumps there"))
    var made = _held_to_one(s, s.total(s.p.mul(masses, beyond)))
    stated_checked(s, made, s.answer)
    return made


# ------------------------------------------------------------------------------------------------ Sobol' indices
def _shares_of_variance(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var a = s.arg(String("f_A"))
    var b = s.arg(String("f_B"))
    var ab = s.arg(String("f_AB"))
    if a < 0 or b < 0 or ab < 0 or call.output > 1 or s.p.rank(a) < 1 or s.p.rank(a) > 2:
        return -1
    var n = s.p.dim(a, -1)
    var outputs = s.p.shapes[a].count() // n
    var d = s.p.dim(ab, 0)
    if s.p.shapes[ab].count() != d * outputs * n:
        return -1
    a = s.p.reshape(a, [outputs, n])
    b = s.p.reshape(b, [outputs, n])
    ab = s.p.reshape(ab, [d, outputs, n])
    var both = s.p.join([a, b], 1)
    var mean = _average(s, both)
    var spread = s.p.scale(_squares(s, both), Float32(1.0 / Float64(2 * n)))
    var gap = s.p.sub(ab, a)
    var each = s.p.mul(gap, s.p.sub(b, mean)) if call.output == 0 else s.p.scale(s.p.mul(gap, gap), Float32(0.5))
    var made = s.p.reshape(s.p.div(_average(s, each), spread), [d, outputs])
    made = s.p.transpose(made)
    stated_checked(s, made, s.answer)
    return made


# ------------------------------------------------------------------------------------------------ fits and distances from them
def _named(call: RuleCall, mut s: RuleStatement) raises -> Int:
    if call.output != 0:
        return -1
    var given = s.items(String("data"))
    var lines = List[Int]()
    for k in range(len(given)):  # small-loop(one sample or two)
        var line = _lines(call, s, given[k], 0)
        if line < 0:
            return -1
        lines.append(line)
    var made = named_statistic(s, call.text("statistic", String("")), lines, 0.0, 0)
    if made >= 0:
        stated_checked(s, made, s.answer)
    return made


def _searched(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var data = s.arg(String("data"))
    var bounds = s.arg(String("bounds"))
    var row = String("")
    if data < 0 or call.output > 1:
        return -1
    var x = s.p.line(data)
    if call.output == 1:
        return stated_beside(s, x)
    if (bounds < 0 or s.p.rank(bounds) != 2 or s.p.dim(bounds, 1) != 2 or s.wants(String("bounds"))
            or call.text("method", String("mle")).lower() != "mle" or rule_row(LAW_RULES, call.text("dist", String("")), row) < 0):
        return -1
    var columns = rule_cut(law_named(row), ord("|"))
    var shapes = rule_array_names(columns[1])
    var count = len(shapes) + 2
    var known = s.p.line(s.answer)
    if s.p.dim(known, 0) != count:
        return -1
    var searched = min(s.p.dim(bounds, 0), count)
    var theta = List[Int]()
    var free = List[Int]()
    for k in range(count):  # small-loop(the parameters: at most six)
        theta.append(s.p.narrow(known, 0, k, 1))
        if k < searched:
            free.append(k)
    var ends = s.p.narrow(bounds, 0, 0, searched)
    var low = s.p.line(s.p.narrow(ends, 1, 0, 1))
    var high = s.p.line(s.p.narrow(ends, 1, 1, 1))
    var stands = _formula(s.p, String("e=0.0001*(h-l)+0.000001*abs(t);1-gt(t-l,e)*gt(h-t,e)"), [String("t"), String("l"), String("h")],
                          [s.p.narrow(known, 0, 0, searched), low, high], List[String]())[0]
    var moved = fitted_parameters(s, columns, shapes, x, theta, free, s.hold(stands))
    if len(moved) == 0:
        return -1
    for k in range(searched, count):  # small-loop(the parameters past the bounds: loc 0, scale 1)
        moved.append(theta[k])
    return stated_beside(s, s.p.join(moved, 0))


def _goodness(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var data = s.arg(String("data"))
    var law = call.text("dist", String(""))
    var row = String("")
    if data < 0 or call.output == 1 or call.output == 2 or call.output > 5 or rule_row(LAW_RULES, law, row) < 0:
        return -1
    var columns = rule_cut(law_named(row), ord("|"))
    var shapes = rule_array_names(columns[1])
    var count = len(shapes)
    var x = s.p.line(data)
    var n = s.p.dim(x, 0)
    var known_loc = call.at("known_loc") >= 0
    var known_scale = call.at("known_scale") >= 0
    var at = call.at("known_shapes")
    var known_shapes = count == 0 or (at >= 0 and len(call.values[at].numbers) == count)
    var ordered = _ranked(s, x)
    var theta = List[Int]()
    for k in range(count):  # small-loop(the law's shapes)
        theta.append(s.p.narrow(s.p.line(s.others[2]), 0, k, 1))
    theta.append(s.p.line(s.others[0]))
    theta.append(s.p.line(s.others[1]))
    if law == "norm" or law == "expon" or law == "uniform" or law == "laplace":
        var least = s.p.narrow(ordered, 0, 0, 1)
        var most = s.p.narrow(ordered, 0, n - 1, 1)
        var mean = _average(s, x)
        if not known_loc:
            theta[0] = mean
            if law == "expon" or law == "uniform":
                theta[0] = least
                if law == "uniform" and known_scale:  # (an interval of a known length stands about the sample's middle)
                    theta[0] = s.formula(String("a-0.5*(c-(b-a))"), [String("a"), String("b"), String("c")], [least, most, theta[1]])
            elif law == "laplace":
                theta[0] = _at_quantile(s, ordered, 0.5, String("linear"))
        if not known_scale:
            if law == "expon":
                theta[1] = s.p.sub(mean, theta[0])
            elif law == "uniform":
                theta[1] = s.p.sub(most, theta[0])
            else:
                var away = s.p.sub(x, theta[0])
                if law == "laplace":
                    theta[1] = _average(s, s.p.abs(away))
                else:
                    var divisor = Float64(n if known_loc else n - 1)
                    theta[1] = s.p.sqrt(s.p.scale(_total(s, s.p.mul(away, away)), Float32(1.0 / divisor)))
    else:
        var free = List[Int]()
        for k in range(count + 2):  # small-loop(the parameters)
            if (k < count and not known_shapes) or (k == count and not known_loc) or (k == count + 1 and not known_scale):
                free.append(k)
        if len(free) > 0:
            var moved = fitted_parameters(s, columns, shapes, x, theta, free, -1)
            if len(moved) == 0:
                return -1
            for k in range(len(free)):  # small-loop(as above)
                theta[free[k]] = moved[k]
    if call.output == 5:
        var parts = List[Int]()
        for k in range(count):  # small-loop(the law's shapes)
            parts.append(theta[k])
        return stated_beside(s, s.p.join(parts, 0)) if count > 0 else -1
    if call.output > 2:
        stated_checked(s, theta[count + call.output - 3], s.answer)  # (the closed forms are the function's own fit)
        return stated_beside(s, theta[count + call.output - 3])
    var keys = shapes.copy()
    keys.append(String("loc"))
    keys.append(String("scale"))
    keys.append(String("x"))
    var args = theta.copy()
    args.append(ordered)
    var path = String("stats.") + law
    var places = _counting(s.p, n)
    var size = s.constant(Float64(n))
    var how = call.text("statistic", String("ad"))
    var made: Int
    if how == "ad":
        var below = s.call(path + ".logcdf", keys, args, [n])
        var above = s.call(path + ".logsf", keys, args, [n])
        var each = s.formula(String("-((2*i+1)*b+(2*(n-i)-1)*a)/n"), [String("i"), String("n"), String("b"), String("a")],
                             [places, size, below, above])
        made = s.p.sub(_total(s, each), size)
    elif how == "filliben":
        var levels = _formula(s.p, String("betaincinv(i+1,n-i,0.5)"), [String("i"), String("n")], [places, size], List[String]())[0]
        keys = shapes.copy()
        keys.append(String("q"))
        args = List[Int]()
        for k in range(count):  # small-loop(the law's shapes)
            args.append(theta[k])
        args.append(s.hold(levels))
        var d = _centred(s, s.call(path + ".ppf", keys, args, [n]))
        var e = _centred(s, ordered)
        made = s.formula(String("b/(sqrt(a)*sqrt(c))"), [String("a"), String("b"), String("c")],
                         [_total(s, s.p.mul(d, d)), _total(s, s.p.mul(d, e)), _total(s, s.p.mul(e, e))])
    else:
        var below = s.call(path + ".cdf", keys, args, [n])
        var names: List[String] = [String("i"), String("n"), String("c")]
        var values: List[Int] = [places, size, below]
        if how == "ks":
            var up = s.formula(String("(i+1)/n-c"), names, values)
            var down = s.formula(String("c-i/n"), names, values)
            made = s.p.largest(s.p.join([up, down], 0), [0])
        else:
            made = s.p.add(_total(s, s.formula(String("e=(i+0.5)/n-c;e*e"), names, values)), s.constant(1.0 / Float64(12 * n)))
    stated_checked(s, made, s.answer)
    return made


# ------------------------------------------------------------------------------------------------ a covariance by its parts
def _parts_made(call: RuleCall, mut s: RuleStatement, form: String) raises -> Int:
    """W, C and N, the logarithm of the determinant, the values (x_prep/stats_covariance.mojo THE PARTS): N and the numbers of the form are the
    answer's own."""
    var words: List[String] = [String("diagonal"), String("precision"), String("cholesky"), String("eigenvalues")]
    var which = 3
    for k in range(3):  # small-loop(the forms)
        if form == words[k]:
            which = k
    var a = s.arg(words[which])
    if a < 0:
        return -1
    var n = s.p.dim(a, 0) if s.p.rank(a) > 0 else 1
    var known = s.p.line(s.answer)
    var square = n * n
    var whiten = s.p.full([n, n], Float32(0))
    var colorize = whiten
    var values = s.p.full([n], Float32(0))
    var volume: Int
    if which == 0 or which == 3:
        values = s.p.line(a)
        var back = s.formula(String("where(gt(w,0),1/sqrt(where(gt(w,0),w,1)),0)"), [String("w")], [values])
        var root = s.formula(String("where(gt(w,0),sqrt(where(gt(w,0),w,1)),0)"), [String("w")], [values])
        var vectors = s.p.pattern(n, RULE_EQ)
        if which == 3:
            vectors = s.arg(String("eigenvectors"))
            if vectors < 0 or s.p.rank(vectors) != 2:
                return -1
        whiten = s.p.mul(vectors, s.p.reshape(back, [1, n]))
        colorize = s.p.transpose(s.p.mul(vectors, s.p.reshape(root, [1, n])))
        volume = s.total(s.formula(String("where(gt(w,0),log(where(gt(w,0),w,1)),0)"), [String("w")], [values]))
    else:
        if s.p.rank(a) != 2:
            return -1
        var factor = a
        if which == 1:
            factor = s.p.transpose(s.call(String("linalg.cholesky"), [String("a")], [a], s.p.dims(a)))
            whiten = factor
        else:
            colorize = s.p.transpose(a)
        var own = _total(s, s.p.mul(factor, s.p.pattern(n, RULE_EQ)))
        volume = s.p.scale(s.total(s.log(own)), Float32(-2.0 if which == 1 else 2.0))
    # the numbers' four rows: the determinant's logarithm is the second
    var numbers = s.p.narrow(known, 0, 3 * square, 4 * n)
    var second = _formula(s.p, String("eq(i,1)"), [String("i")], [_counting(s.p, 4 * n)], List[String]())[0]
    numbers = s.p.add(numbers, s.p.mul(second, s.p.sub(volume, s.hold(volume))))
    var parts: List[Int] = [s.p.line(whiten), s.p.line(colorize), s.p.narrow(known, 0, 2 * square, square), numbers, values]
    var held = 3 * square + 5 * n
    if s.p.dim(known, 0) > held:  # (the covariance from_precision was given)
        var given = s.arg(String("covariance"))
        if given < 0:
            return -1
        parts.append(s.p.line(given))
    var made = s.p.join(parts, 0)
    if s.p.dim(made, 0) != s.p.dim(known, 0):
        return -1
    stated_checked(s, made, known)
    return stated_beside(s, made)


def _parts_read(call: RuleCall, mut s: RuleStatement, what: String) raises -> Int:
    var parts = s.arg(String("parts"))
    if parts < 0 or s.p.rank(parts) != 3 or call.output != 0:
        return -1
    var n = s.p.dim(parts, 2)
    var square = n * n
    var line = s.p.line(parts)
    if what == "log_pdet":
        return s.p.narrow(line, 0, 3 * square + 1, 1)
    if what == "matrix" and s.p.dim(line, 0) > 3 * square + 5 * n:
        return s.p.reshape(s.p.narrow(line, 0, 3 * square + 5 * n, square), [n, n])
    # the two factors, each the other's inverse where the form holds one of them (1: a precision's, 2: a Cholesky factor's)
    var form = s.p.reshape(s.hold(s.p.narrow(line, 0, 3 * square, 1)), [1, 1])
    var whitens = what == "whiten"
    var own = s.p.reshape(s.p.narrow(line, 0, 0 if whitens else square, square), [n, n])
    var other = s.p.reshape(s.p.narrow(line, 0, square if whitens else 0, square), [n, n])
    var solved = s.p.compare(RULE_EQ, form, s.p.full([1, 1], Float32(2 if whitens else 1)))
    var turned = s.p.pick(solved, other, s.p.pattern(n, RULE_EQ))
    var inverse = s.call(String("linalg.inv"), [String("a")], [turned], [n, n])
    var factor = s.p.pick(solved, inverse, own)
    if what == "matrix":
        var made = s.p.matmul(s.p.transpose(factor), factor)
        stated_checked(s, made, s.answer)
        return made
    var x = s.arg(String("x"))
    if x < 0 or s.p.shapes[x].count() % n != 0:
        return -1
    var made = s.p.matmul(s.p.reshape(x, [s.p.shapes[x].count() // n, n]), factor)
    stated_checked(s, made, s.answer)
    return made
