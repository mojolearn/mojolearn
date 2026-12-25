# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE RULES OF THE SUMMARY STATISTICS (lane w882, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (d),
T4 group r5): the functions of scipy.stats that reduce the slices of one array `a` along `axis`. For a slice of n values
with mean m, deviations d = a - m, second central moment m2 and u = d / sqrt(m2), G the gradient of the statistic:

  tmean (and describe's mean)       da = G / n
  tvar (describe's variance)        da = G 2 d / (n - ddof)
  tstd                              da = G d / ((n - ddof) y)
  tsem, sem                         da = G d / ((n - ddof) n y)
  zscore                            da = (G - mean(G) - z sum(G z) / (n - ddof)) / s
  moment, order k                   da = G k / n (d^(k-1) - mean(d^(k-1))); about a given center: G k / n (a - center)^(k-1)
  skew (describe's skewness)        da = G 3 / (n sqrt(m2)) (u^2 - 1 - g1 u), g1 = mean(u^3)
  kurtosis (describe's)             da = G 4 / (n sqrt(m2)) (u^3 - g1 - b2 u), b2 = mean(u^4)
  variation                         da = G (d / ((n - ddof) s m) - y / (n m))
  gmean, hmean, pmean of power p    da = G / n (a / y)^(q - 1), q = 0, -1, p
The bias corrections of skew and kurtosis are constant factors of n. With limits only the values within them count, and
one outside has gradient 0 (the limits themselves are numbers, not tensors).

REFUSED, before a gradient is written: a statistic that is not a finite number (a constant slice of zscore, skew or
kurtosis, a NaN given, too few values), and a value of 0 where the derivative divides by it (tstd, tsem, sem and variation
of a constant slice; gmean, hmean and pmean of a zero, pmean with p < 1 at any 0). NO RULE: nan_policy='omit' and weights.

CARE: once per node and set of shapes; the loops are over axes and orders. State: none. Unsafe memory operations: none."""
from core.d64_words import dsqrt64  # the owned float64 sqrt: a host number that enters the gradient's bits
from autograd.function_rule_kit import RuleProgram, RuleCall, RuleBuild, RULE_GE, RULE_GT, RULE_LE, RULE_LT

#: the rules' numbers in the table of autograd/function_rules.mojo: 8860 .. 8879
comptime FN_RULE_STATS_FIRST = 8860
comptime _MEAN = 8860
comptime _VAR = 8861
comptime _STD = 8862
comptime _SEM = 8863
comptime _ZSCORE = 8864
comptime _MOMENT = 8865
comptime _SKEW = 8866
comptime _KURTOSIS = 8867
comptime _VARIATION = 8868
comptime _GMEAN = 8869
comptime _HMEAN = 8870
comptime _PMEAN = 8871
comptime _DESCRIBE = 8872
comptime FN_RULE_STATS_LAST = 8879


def fn_stats_find(name: String) -> Int:
    """The rule of statistic `name`, -1 for none. Once per function node per session."""
    if not name.startswith("stats."):
        return -1
    if name == "stats.tmean":
        return _MEAN
    if name == "stats.tvar":
        return _VAR
    if name == "stats.tstd":
        return _STD
    if name == "stats.tsem" or name == "stats.sem":
        return _SEM
    if name == "stats.zscore":
        return _ZSCORE
    if name == "stats.moment":
        return _MOMENT
    if name == "stats.skew":
        return _SKEW
    if name == "stats.kurtosis":
        return _KURTOSIS
    if name == "stats.variation":
        return _VARIATION
    if name == "stats.gmean":
        return _GMEAN
    if name == "stats.hmean":
        return _HMEAN
    if name == "stats.pmean":
        return _PMEAN
    if name == "stats.describe":
        return _DESCRIBE
    return -1


def fn_stats_rule(rule: Int, call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of `rule` for this node into `r`; False: no rule for these arguments (module note)."""
    if len(call.array_keys) != 1 or call.array("a") != 0 or call.in_ids[0] or call.in_shapes[0].ndim < 1:
        return False
    if call.text("nan_policy", String("propagate")) == "omit":
        return False
    var what = rule
    if rule == _DESCRIBE:
        # nobs 0, minmax 1, mean 2, variance 3, skewness 4, kurtosis 5
        if call.output == 2:
            what = _MEAN
        elif call.output == 3:
            what = _VAR
        elif call.output == 4:
            what = _SKEW
        elif call.output == 5:
            what = _KURTOSIS
        else:
            return False
    elif call.output != 0:
        return False
    # the reduced axes: `axis` as given, None every axis, and each function's own default
    var rank = call.in_shapes[0].ndim
    var axes = call.whole_list("axis")
    if len(axes) == 0:
        if call.named("axis") or rule == _MEAN:
            for k in range(rank):  # small-loop(the array's axes: at most 8)
                axes.append(k)
        else:
            axes.append(0)
    var kept = call.in_shapes[0].dims()
    var n = 1
    for k in range(len(axes)):  # small-loop(the reduced axes: at most 8)
        if axes[k] < 0:
            axes[k] += rank
        if axes[k] < 0 or axes[k] >= rank or (kept[axes[k]] == 1 and call.in_shapes[0].d[axes[k]] != 1):
            return False
        n *= kept[axes[k]]
        kept[axes[k]] = 1
    if what == _GMEAN or what == _HMEAN or what == _PMEAN:
        return _power_mean(call, r, what, axes, kept, n)
    if what == _MOMENT:
        return _moment(call, r, axes, kept, n)
    if what == _ZSCORE:
        return _zscore(call, r, axes, kept, n)
    if what == _SKEW or what == _KURTOSIS:
        return _shape_statistic(call, r, what == _KURTOSIS, axes, kept, n)
    return _spread(call, r, what, axes, kept, n)


def _inside(call: RuleCall, mut p: RuleProgram, a: Int) raises -> Int:
    """1.0 for the values of a within the limits, -1 when none was given."""
    var kept = -1
    if call.at("limits_low") >= 0:
        var low = p.number(a, Float32(call.real("limits_low", 0.0)))
        kept = p.compare(RULE_GE if call.truth("inclusive_low", True) else RULE_GT, a, low)
    if call.at("limits_high") >= 0:
        var high = p.number(a, Float32(call.real("limits_high", 0.0)))
        var below = p.compare(RULE_LE if call.truth("inclusive_high", True) else RULE_LT, a, high)
        kept = below if kept < 0 else p.mul(kept, below)
    return kept


def _centred(mut p: RuleProgram, a: Int, axes: List[Int], n: Int) raises -> Int:
    """Each value less its slice's mean."""
    var total = p.sum(a, axes)
    var mean = p.scale(total, Float32(1.0 / Float64(n)))
    return p.sub(a, mean)


def _spread(call: RuleCall, mut r: RuleBuild, what: Int, axes: List[Int], kept: List[Int], n: Int) raises -> Bool:
    """The mean, the variance, the deviation, the standard error and the coefficient of variation: one body, over the
    values within the limits."""
    var ddof = Float32(call.real("ddof", 0.0 if what == _VARIATION else 1.0))
    var a = r.keep_input(0)
    var y = r.keep_answer() if what != _MEAN and what != _VAR else -1
    var g = r.gradient()
    var per = r.backward.reshape(g, kept)
    var inside = _inside(call, r.backward, a)
    var values = a
    var count: Int
    if inside < 0:
        count = r.backward.full(kept, Float32(n))
    else:
        var zero = r.backward.number(a, Float32(0))
        values = r.backward.pick(inside, a, zero)
        count = r.backward.sum(inside, axes)
    if what == _MEAN:
        var each = r.backward.div(per, count)
        var ones = inside
        if inside < 0:
            var shape = r.backward.dims(a)
            ones = r.backward.full(shape, Float32(1))
        var da = r.backward.mul(each, ones)
        r.give(0, da)
        r.refuse_answer(False, String("the mean of a slice is not a finite number"))
        return True
    var total = r.backward.sum(values, axes)
    var mean = r.backward.div(total, count)
    var d = r.backward.sub(values, mean)
    if inside >= 0:
        d = r.backward.mul(d, inside)
    var less = r.backward.number(count, ddof)
    var free = r.backward.sub(count, less)
    if what == _VAR:
        var twice = r.backward.scale(per, Float32(2))
        var weight = r.backward.div(twice, free)
        var da = r.backward.mul(d, weight)
        r.give(0, da)
        r.refuse_answer(False, String("the variance of a slice is not a finite number"))
        return True
    var statistic = r.backward.reshape(y, kept)
    if what == _VARIATION:
        # s = y m, so d / ((n - ddof) s m) = d / ((n - ddof) y m^2)
        var squared = r.backward.mul(mean, mean)
        var divisor = r.backward.mul(r.backward.mul(free, statistic), squared)
        var first = r.backward.div(d, divisor)
        var second = r.backward.div(statistic, r.backward.mul(count, mean))
        var slope = r.backward.sub(first, second)
        var da = r.backward.mul(slope, per)
        r.give(0, da)
    else:
        var divisor = r.backward.mul(free, statistic)
        if what == _SEM:
            divisor = r.backward.mul(divisor, count)
        var weight = r.backward.div(per, divisor)
        var da = r.backward.mul(d, weight)
        r.give(0, da)
    r.refuse_answer(True, String("the values of a slice are all equal (or too few, or not finite), where its deviation ")
                    + "has no derivative")
    return True


def _zscore(call: RuleCall, mut r: RuleBuild, axes: List[Int], kept: List[Int], n: Int) raises -> Bool:
    var free = Float64(n) - call.real("ddof", 0.0)
    var a = r.keep_input(0)
    var z = r.keep_answer()
    var g = r.gradient()
    var d = _centred(r.backward, a, axes, n)
    var squares = r.backward.mul(d, d)
    var total = r.backward.sum(squares, axes)
    var variance = r.backward.scale(total, Float32(1.0 / free))
    var deviation = r.backward.sqrt(variance)
    var centred = _centred(r.backward, g, axes, n)
    var products = r.backward.mul(g, z)
    var along = r.backward.sum(products, axes)
    var share = r.backward.scale(along, Float32(1.0 / free))
    var turned = r.backward.mul(z, share)
    var difference = r.backward.sub(centred, turned)
    var da = r.backward.div(difference, deviation)
    r.give(0, da)
    r.refuse_answer(False, String("the values of a slice are all equal (or not finite), where its z scores have no ")
                    + "derivative")
    return True


def _moment(call: RuleCall, mut r: RuleBuild, axes: List[Int], kept: List[Int], n: Int) raises -> Bool:
    var orders = call.whole_list("order")
    var listed = False
    if len(orders) == 0:
        orders.append(1)
    else:
        listed = len(call.values[call.at("order")].numbers) > 0
    for k in range(len(orders)):  # small-loop(the orders asked for)
        if orders[k] < 0:
            return False
    var about = call.at("center") >= 0
    var a = r.keep_input(0)
    var g = r.gradient()
    var d: Int
    if about:
        var center = r.backward.number(a, Float32(call.real("center", 0.0)))
        d = r.backward.sub(a, center)
    else:
        d = _centred(r.backward, a, axes, n)
    for k in range(len(orders)):  # small-loop(the orders asked for: a leading axis of the answer)
        var order = orders[k]
        if order == 0 or (order == 1 and not about):
            continue  # the constants 1 and 0
        var piece = r.backward.narrow(g, 0, k, 1) if listed else g
        var per = r.backward.reshape(piece, kept)
        var weight = r.backward.scale(per, Float32(Float64(order) / Float64(n)))
        var slope: Int
        if order == 1:
            var shape = r.backward.dims(a)
            slope = r.backward.full(shape, Float32(1))
        else:
            slope = r.backward.whole_power(d, order - 1)
            if not about:
                slope = _centred(r.backward, slope, axes, n)
        var da = r.backward.mul(slope, weight)
        r.give(0, da)
    return True


def _shape_statistic(
    call: RuleCall, mut r: RuleBuild, fourth: Bool, axes: List[Int], kept: List[Int], n: Int
) raises -> Bool:
    """skew (the third standardized moment) and kurtosis (the fourth)."""
    var size = Float64(n)
    # the correction for bias, a factor of n (SciPy applies it from 3 values on, 4 for the kurtosis)
    var factor = 1.0
    if not call.truth("bias", True):
        if fourth and n > 3:
            factor = (size * size - 1.0) / ((size - 2.0) * (size - 3.0))
        elif not fourth and n > 2:
            factor = dsqrt64(size * (size - 1.0)) / (size - 2.0)
    var a = r.keep_input(0)
    var g = r.gradient()
    var per = r.backward.reshape(g, kept)
    var d = _centred(r.backward, a, axes, n)
    var squares = r.backward.mul(d, d)
    var total = r.backward.sum(squares, axes)
    var variance = r.backward.scale(total, Float32(1.0 / size))
    var deviation = r.backward.sqrt(variance)
    var u = r.backward.div(d, deviation)
    var u2 = r.backward.mul(u, u)
    var u3 = r.backward.mul(u2, u)
    var third = r.backward.scale(r.backward.sum(u3, axes), Float32(1.0 / size))
    var slope: Int
    if fourth:
        var u4 = r.backward.mul(u2, u2)
        var b2 = r.backward.scale(r.backward.sum(u4, axes), Float32(1.0 / size))
        slope = r.backward.sub(r.backward.sub(u3, third), r.backward.mul(b2, u))
    else:
        var one = r.backward.number(u2, Float32(1))
        slope = r.backward.sub(r.backward.sub(u2, one), r.backward.mul(third, u))
    var scaled = r.backward.scale(per, Float32(factor * (4.0 if fourth else 3.0) / size))
    var weight = r.backward.div(scaled, deviation)
    var da = r.backward.mul(slope, weight)
    r.give(0, da)
    r.refuse_answer(False, String("the values of a slice are all equal (or not finite), where the statistic has no ")
                    + "derivative")
    return True


def _power_mean(
    call: RuleCall, mut r: RuleBuild, what: Int, axes: List[Int], kept: List[Int], n: Int
) raises -> Bool:
    """The geometric (q = 0), harmonic (-1) and power means: da = G / n (a / y)^(q - 1)."""
    var q = 0.0
    if what == _HMEAN:
        q = -1.0
    elif what == _PMEAN:
        q = call.real("p", 1.0)
        if abs(q) < 2e-6:
            q = 0.0  # (the function's own rule: its linearization at the geometric mean)
    var a = r.keep_input(0)
    var y = r.keep_answer()
    var g = r.gradient()
    var per = r.backward.scale(r.backward.reshape(g, kept), Float32(1.0 / Float64(n)))
    var statistic = r.backward.reshape(y, kept)
    var slope: Int
    if q == 1.0:
        var shape = r.backward.dims(a)
        slope = r.backward.full(shape, Float32(1))
    elif q > 1.0:
        var ratio = r.backward.div(a, statistic)
        slope = r.backward.power(ratio, Float32(q - 1.0))
    else:
        var ratio = r.backward.div(statistic, a)
        slope = ratio if q == 0.0 else r.backward.power(ratio, Float32(1.0 - q))
    var da = r.backward.mul(slope, per)
    r.give(0, da)
    if q > 0.0 and q < 1.0:
        # a zero among positive values: the mean is positive and its slope there is infinite
        var none = r.guard.number(0, Float32(0))
        var low = r.guard.compare(RULE_LE, 0, none)
        var zeros = r.guard.line(low)
        var others = r.bad_answer(True)
        var flag = r.guard.join([zeros, others], 0)
        r.refuse_if(flag, String("a value is 0 (or negative, or not finite), where a power mean of a power below 1 has ")
                    + "no derivative")
        return True
    r.refuse_answer(True, String("the mean of a slice is 0, or not a finite number, where it has no derivative"))
    return True
