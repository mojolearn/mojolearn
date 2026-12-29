# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE RULES OF THE SUMMARY STATISTICS (lanes w882 and w894, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md
part (d), T4 group r5): the functions of scipy.stats that reduce the slices of one array `a` along `axis`. For a slice of
n values with mean m, deviations d = a - m, second central moment m2 and u = d / sqrt(m2), G the gradient of the statistic:

  tmean (and describe's mean)       da = G / n
  tvar (describe's variance)        da = G 2 d / (n - ddof)
  tstd                              da = G d / ((n - ddof) y)
  tsem, sem                         da = G d / ((n - ddof) n y)
  zscore                            da = (G - mean(G) - z sum(G z) / (n - ddof)) / s
  moment, order k                   da = G k / n (d^(k-1) - mean(d^(k-1))); about a given center: G k / n (a - center)^(k-1)
  skew (describe's skewness)        da = G 3 / (n sqrt(m2)) (u^2 - 1 - g1 u), g1 = mean(u^3)
  kurtosis (describe's)             da = G 4 / (n sqrt(m2)) (u^3 - g1 - b2 u), b2 = mean(u^4)
  variation                         da = G (d / ((n - ddof) s m) - y / (n m))
  gmean, hmean, pmean of power p    da = G w / W (a / y)^(q - 1), q = 0, -1, p; W the sum of the weights w (1 and n without)
                                    dw = G y / W ((a / y)^q - 1) / q, log(a / y) at q = 0
  describe's minmax                 the values equal to the extreme share its gradient equally
The bias corrections of skew and kurtosis are factors of n alone.

WHICH VALUES COUNT. With limits only the values within them, one equal to a limit when that limit is inclusive (the
comparison is float32, the function's own); with nan_policy='omit' only those that are no NaN (nor have a NaN weight).
n is their number, and a value left out has gradient 0. The limits are numbers, not tensors: a statistic jumps where a
value crosses one, and the derivative is that of the side the value is on.

REFUSED, before a gradient is written: a statistic that is not a finite number (a constant slice of zscore, skew or
kurtosis, a NaN given, too few values), and a value of 0 where the derivative divides by it (tstd, tsem, sem and variation
of a constant slice; gmean, hmean and pmean of a zero, pmean with p < 1 at any 0). sem of a constant slice is known by its
least and greatest value: its float32 mean may be one place off them, and its answer then is not 0.

THE POISSON BINOMIAL LAW's mass (stats.poisson_binom.pmf and logpmf in p) is here because p has an axis of its own. The mass
is linear in each p_i, so its derivative is the mass at p_i = 1 less that at p_i = 0: two calls of the function. So are its cdf and
sf, sums of masses (lane w1106).

PRECISION. Float32, the session's width. The deviations are taken from a float32 mean, so where |m| is far above the
deviation s the gradients of tvar, tstd, sem, zscore, skew, kurtosis and moment carry a relative error of the order of
1e-7 |m| / s, which is what the float32 values themselves carry.

CARE: once per node and set of shapes; the loops are over axes and orders. State: none. Unsafe memory operations: none."""
from core.d64_words import dsqrt64  # the owned float64 sqrt: a host number that enters the gradient's bits
from autograd.function_rule_kit import (
    RuleProgram, RuleCall, RuleBuild, RULE_EQ, RULE_GE, RULE_GT, RULE_LE, RULE_LT, RULE_NE, rule_mark,
)
from autograd.rankn import rn_broadcast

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
comptime _POISSON_BINOM = 8873
comptime _MINMAX = 8874

# two session operations the kit has no method for (autograd/ops_api.mojo OPS_EXP, OPS_LOG)
comptime _EXP = 9
comptime _LOG = 10

#: the least finite float32: only -inf is below it
comptime _LEAST = Float32(-3.4028234e38)
#: up to this |p| pmean is the function's own linearization about the geometric mean (x_prep/stats_summary_entry.mojo
#: _LINEAR_POWER)
comptime _LINEAR_POWER = 2e-6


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
    if (name == "stats.poisson_binom.pmf" or name == "stats.poisson_binom.logpmf" or name == "stats.poisson_binom.cdf"
            or name == "stats.poisson_binom.sf"):
        return _POISSON_BINOM
    return -1


def fn_stats_rule(rule: Int, call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of `rule` for this node into `r`; False: no rule for these arguments (module note)."""
    if rule == _POISSON_BINOM:
        return _poisson_binom(call, r)
    var given = call.array("a")
    if given < 0 or call.in_ids[given] or call.in_shapes[given].ndim < 1:
        return False
    var powers = rule == _GMEAN or rule == _HMEAN or rule == _PMEAN
    var weights = call.array("weights") if powers else -1
    if len(call.array_keys) != (2 if weights >= 0 else 1) or (given != 0 and weights < 0):
        return False
    var what = rule
    if rule == _DESCRIBE:
        # nobs 0, minmax 1, mean 2, variance 3, skewness 4, kurtosis 5
        if call.output == 1:
            what = _MINMAX
        elif call.output == 2:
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
    # the array whose axes are reduced: a, broadcast with its weights
    var whole = call.in_shapes[given].dims()
    if weights >= 0:
        whole = rn_broadcast(call.in_shapes[given], call.in_shapes[weights]).dims()
    # the reduced axes: `axis` as given, None every axis, and each function's own default
    var rank = len(whole)
    var axes = call.whole_list("axis")
    if len(axes) == 0:
        if call.named("axis") or rule == _MEAN:
            for k in range(rank):  # small-loop(the array's axes: at most 8)
                axes.append(k)
        else:
            axes.append(0)
    var kept = whole.copy()
    var n = 1
    for k in range(len(axes)):  # small-loop(the reduced axes: at most 8)
        if axes[k] < 0:
            axes[k] += rank
        if axes[k] < 0 or axes[k] >= rank or (kept[axes[k]] == 1 and whole[axes[k]] != 1):
            return False
        n *= kept[axes[k]]
        kept[axes[k]] = 1
    if powers:
        return _power_mean(call, r, what, axes, kept, n, whole, given, weights)
    if what == _MOMENT:
        return _moment(call, r, axes, kept, n)
    if what == _ZSCORE:
        return _zscore(call, r, axes, kept, n)
    if what == _SKEW or what == _KURTOSIS:
        return _shape_statistic(call, r, what == _KURTOSIS, axes, kept, n)
    if what == _MINMAX:
        return _extremes(call, r, axes, kept)
    return _spread(call, r, what, axes, kept, n)


def _omits(call: RuleCall) -> Bool:
    return call.text("nan_policy", String("propagate")) == "omit"


def _inside(call: RuleCall, mut p: RuleProgram, a: Int) raises -> Int:
    """1.0 for the values of a that count (WHICH VALUES COUNT), -1 when every one does."""
    var kept = -1
    if _omits(call):
        kept = p.compare(RULE_EQ, a, a)  # (a NaN equals nothing)
    if call.at("limits_low") >= 0:
        var low = p.number(a, Float32(call.real("limits_low", 0.0)))
        var above = p.compare(RULE_GE if call.truth("inclusive_low", True) else RULE_GT, a, low)
        kept = above if kept < 0 else p.mul(kept, above)
    if call.at("limits_high") >= 0:
        var high = p.number(a, Float32(call.real("limits_high", 0.0)))
        var below = p.compare(RULE_LE if call.truth("inclusive_high", True) else RULE_LT, a, high)
        kept = below if kept < 0 else p.mul(kept, below)
    return kept


struct _Slices(Movable):
    """The slices of `a` in a backward program: which values count (`inside`, -1 every one), how many a slice (`count`, a
    value; -1 where it is the number `n`), and a with 0 for the others."""
    var axes: List[Int]
    var n: Int
    var inside: Int
    var count: Int
    var values: Int

    def __init__(out self, call: RuleCall, mut p: RuleProgram, a: Int, axes: List[Int], n: Int) raises:
        self.axes = axes.copy()
        self.n = n
        self.inside = _inside(call, p, a)
        self.count = -1
        self.values = a
        if self.inside >= 0:
            self.count = p.sum(self.inside, axes)
            self.values = self.only(p, a)

    def only(self, mut p: RuleProgram, v: Int) raises -> Int:
        """v with 0 for the values that do not count (a NaN among them)."""
        if self.inside < 0:
            return v
        var zero = p.number(v, Float32(0))
        return p.pick(self.inside, v, zero)

    def mean(self, mut p: RuleProgram, v: Int) raises -> Int:
        """The mean of v, which is 0 where a value does not count, over each slice."""
        var total = p.sum(v, self.axes)
        if self.inside < 0:
            return p.scale(total, Float32(1.0 / Float64(self.n)))
        return p.div(total, self.count)

    def centred(self, mut p: RuleProgram, v: Int) raises -> Int:
        """Each value less its slice's mean, 0 where it does not count."""
        var middle = self.mean(p, v)
        var difference = p.sub(v, middle)
        return difference if self.inside < 0 else p.mul(difference, self.inside)


def _spread(call: RuleCall, mut r: RuleBuild, what: Int, axes: List[Int], kept: List[Int], n: Int) raises -> Bool:
    """The mean, the variance, the deviation, the standard error and the coefficient of variation: one body, over the
    values that count."""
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
        if inside >= 0:
            da = r.backward.mul(da, inside)
        r.give(0, da)
    else:
        var divisor = r.backward.mul(free, statistic)
        if what == _SEM:
            divisor = r.backward.mul(divisor, count)
        var weight = r.backward.div(per, divisor)
        var da = r.backward.mul(d, weight)
        r.give(0, da)
    var words = (String("the values of a slice are all equal (or too few, or not finite), where its deviation ")
                 + "has no derivative")
    if call.name == "stats.sem":
        _refuse_constant(call, r, axes, words)
    else:
        r.refuse_answer(True, words)
    return True


def _refuse_constant(call: RuleCall, mut r: RuleBuild, axes: List[Int], words: String) raises:
    """No derivative where the values of a slice that count are all equal, or its answer is 0 or not finite."""
    var inside = _inside(call, r.guard, 0)
    var up = 0
    var down = r.guard.scale(0, Float32(-1))
    if inside >= 0:
        var least = r.guard.number(0, _LEAST)
        up = r.guard.pick(inside, up, least)
        down = r.guard.pick(inside, down, least)
    var greatest = r.guard.largest(up, axes)
    var smallest = r.guard.largest(down, axes)  # (with the other sign)
    var width = r.guard.add(greatest, smallest)
    var none = r.guard.number(width, Float32(0))
    var equal = r.guard.compare(RULE_EQ, width, none)
    var constant = r.guard.line(equal)
    var others = r.bad_answer(True)
    var flag = r.guard.join([constant, others], 0)
    r.refuse_if(flag, words)


def _zscore(call: RuleCall, mut r: RuleBuild, axes: List[Int], kept: List[Int], n: Int) raises -> Bool:
    var ddof = call.real("ddof", 0.0)
    var a = r.keep_input(0)
    var z = r.keep_answer()
    var g = r.gradient()
    var s = _Slices(call, r.backward, a, axes, n)
    var room = -1  # the free values of a slice, where that is no number
    if s.inside >= 0:
        var less = r.backward.number(s.count, Float32(ddof))
        room = r.backward.sub(s.count, less)
        z = s.only(r.backward, z)
        g = s.only(r.backward, g)
    var d = s.centred(r.backward, s.values)
    var squares = r.backward.mul(d, d)
    var total = r.backward.sum(squares, axes)
    var variance = _over(r.backward, total, room, Float64(n) - ddof)
    var deviation = r.backward.sqrt(variance)
    var centred = s.centred(r.backward, g)
    var products = r.backward.mul(g, z)
    var along = r.backward.sum(products, axes)
    var share = _over(r.backward, along, room, Float64(n) - ddof)
    var turned = r.backward.mul(z, share)
    var difference = r.backward.sub(centred, turned)
    var da = r.backward.div(difference, deviation)
    r.give(0, da)
    var words = (String("the values of a slice are all equal (or not finite), where its z scores have no ")
                 + "derivative")
    if s.inside < 0:
        r.refuse_answer(False, words)
        return True
    # (with 'omit' a NaN keeps its place in the answer: only the score of a value that counts must be finite)
    var flag = r.bad_answer(False)
    var counts = r.guard.compare(RULE_EQ, 0, 0)
    var row = r.guard.line(counts)
    var bad = r.guard.mul(flag, row)
    r.refuse_if(bad, words)
    return True


def _over(mut p: RuleProgram, v: Int, divisor: Int, number: Float64) raises -> Int:
    """v over value `divisor`, or over `number` where that is -1."""
    return p.div(v, divisor) if divisor >= 0 else p.scale(v, Float32(1.0 / number))


def _moment(call: RuleCall, mut r: RuleBuild, axes: List[Int], kept: List[Int], n: Int) raises -> Bool:
    var orders = call.whole_list("order")
    var listed = False
    if len(orders) == 0:
        orders.append(1)
    else:
        listed = len(call.values[call.at("order")].numbers) > 0
    var about = call.at("center") >= 0
    var a = r.keep_input(0)
    var g = r.gradient()
    var s = _Slices(call, r.backward, a, axes, n)
    var d: Int
    if about:
        var center = r.backward.number(a, Float32(call.real("center", 0.0)))
        d = r.backward.sub(s.values, center)
    else:
        d = s.centred(r.backward, s.values)
    for k in range(len(orders)):  # small-loop(the orders asked for: a leading axis of the answer)
        var order = orders[k]
        if order == 0 or (order == 1 and not about):
            continue  # the constants 1 and 0
        var piece = r.backward.narrow(g, 0, k, 1) if listed else g
        var per = r.backward.reshape(piece, kept)
        var weight: Int
        if s.count < 0:
            weight = r.backward.scale(per, Float32(Float64(order) / Float64(n)))
        else:
            var times = r.backward.scale(per, Float32(order))
            weight = r.backward.div(times, s.count)
        var slope: Int
        if order == 1:
            var shape = r.backward.dims(a)
            slope = r.backward.full(shape, Float32(1))
        elif order > 1:
            slope = r.backward.whole_power(d, order - 1)
        else:
            var under = r.backward.whole_power(d, 1 - order)
            slope = r.backward.reciprocal(under)
        if s.inside >= 0:
            slope = s.only(r.backward, slope)
        if not about:
            slope = s.centred(r.backward, slope)
        var da = r.backward.mul(slope, weight)
        r.give(0, da)
    r.refuse_answer(False, String("a moment of a slice is not a finite number"))
    return True


def _shape_statistic(
    call: RuleCall, mut r: RuleBuild, fourth: Bool, axes: List[Int], kept: List[Int], n: Int
) raises -> Bool:
    """skew (the third standardized moment) and kurtosis (the fourth)."""
    var size = Float64(n)
    # the correction for bias, a factor of n (SciPy applies it from 3 values on, 4 for the kurtosis)
    var corrected = not call.truth("bias", True)
    var factor = 1.0
    if corrected and not _omits(call):
        if fourth and n > 3:
            factor = (size * size - 1.0) / ((size - 2.0) * (size - 3.0))
        elif not fourth and n > 2:
            factor = dsqrt64(size * (size - 1.0)) / (size - 2.0)
    var a = r.keep_input(0)
    var g = r.gradient()
    var per = r.backward.reshape(g, kept)
    var s = _Slices(call, r.backward, a, axes, n)
    var d = s.centred(r.backward, s.values)
    var squares = r.backward.mul(d, d)
    var variance = s.mean(r.backward, squares)
    var deviation = r.backward.sqrt(variance)
    var u = r.backward.div(d, deviation)
    var u2 = r.backward.mul(u, u)
    var u3 = r.backward.mul(u2, u)
    var third = s.mean(r.backward, u3)
    var slope: Int
    if fourth:
        var u4 = r.backward.mul(u2, u2)
        var b2 = s.mean(r.backward, u4)
        slope = r.backward.sub(r.backward.sub(u3, third), r.backward.mul(b2, u))
    else:
        var one = r.backward.number(u2, Float32(1))
        slope = r.backward.sub(r.backward.sub(u2, one), r.backward.mul(third, u))
    var lead = 4.0 if fourth else 3.0
    var scaled: Int
    if s.inside < 0:
        scaled = r.backward.scale(per, Float32(factor * lead / size))
    else:
        slope = r.backward.mul(slope, s.inside)
        var times = r.backward.scale(per, Float32(lead))
        if corrected:
            var correction = _bias_factor(r.backward, s.count, fourth)
            times = r.backward.mul(times, correction)
        scaled = r.backward.div(times, s.count)
    var weight = r.backward.div(scaled, deviation)
    var da = r.backward.mul(slope, weight)
    r.give(0, da)
    r.refuse_answer(False, String("the values of a slice are all equal (or not finite), where the statistic has no ")
                    + "derivative")
    return True


def _bias_factor(mut p: RuleProgram, count: Int, fourth: Bool) raises -> Int:
    """The correction for bias where the number of values is itself a value: 1 for too few of them."""
    var one = p.number(count, Float32(1))
    var two = p.number(count, Float32(2))
    var less = p.sub(count, two)
    var top: Int
    var bottom = less
    var fewest = two
    if fourth:
        fewest = p.number(count, Float32(3))
        var least = p.sub(count, fewest)
        bottom = p.mul(less, least)
        var square = p.mul(count, count)
        top = p.sub(square, one)
    else:
        var rest = p.sub(count, one)
        var product = p.mul(count, rest)
        top = p.sqrt(product)
    var ratio = p.div(top, bottom)
    var enough = p.compare(RULE_GT, count, fewest)
    return p.pick(enough, ratio, one)


def _extremes(call: RuleCall, mut r: RuleBuild, axes: List[Int], kept: List[Int]) raises -> Bool:
    """describe's minmax, row 0 the least value and row 1 the greatest: those equal to it share its gradient equally."""
    var a = r.keep_input(0)
    var y = r.keep_answer()
    var g = r.gradient()
    for k in range(2):  # small-loop(the two rows)
        var row = r.backward.narrow(y, 0, k, 1)
        var extreme = r.backward.reshape(row, kept)
        var piece = r.backward.narrow(g, 0, k, 1)
        var per = r.backward.reshape(piece, kept)
        var at = r.backward.compare(RULE_EQ, a, extreme)
        var count = r.backward.sum(at, axes)
        var share = r.backward.div(per, count)
        var da = r.backward.mul(at, share)
        r.give(0, da)
    r.refuse_answer(False, String("an extreme of a slice is not a finite number"))
    return True


def _numbers(mut p: RuleProgram, v: Int) raises -> Int:
    """An integer tensor's values (where's promotion: the taken side is every element)."""
    var one = p.number(v, Float32(1))
    var none = p.number(v, Float32(0))
    return p.pick(one, v, none)


def _power_mean(
    call: RuleCall, mut r: RuleBuild, what: Int, axes: List[Int], kept: List[Int], n: Int, whole: List[Int], given: Int,
    weights: Int
) raises -> Bool:
    """The geometric (q = 0), harmonic (-1) and power means of the values, each counted w times: with W = sum(w),
    da = G w / W (a / y)^(q - 1) and dw = G y / W ((a / y)^q - 1) / q, whose limit at q = 0 is log(a / y). `given`,
    `weights`: the inputs a and w are (-1: no weights)."""
    var q = 0.0
    if what == _HMEAN:
        q = -1.0
    elif what == _PMEAN:
        q = call.real("p", 1.0)
        if abs(q) <= _LINEAR_POWER:
            q = 0.0  # (the function's own rule: its linearization at the geometric mean)
    var a = r.keep_input(given)
    var w = r.keep_input(weights) if weights >= 0 else -1
    var y = r.keep_answer()
    var g = r.gradient()
    if weights >= 0 and call.in_ids[weights]:
        w = _numbers(r.backward, w)
    var per = r.backward.reshape(g, kept)
    var statistic = r.backward.reshape(y, kept)
    var inside = -1
    if _omits(call):
        inside = r.backward.compare(RULE_EQ, a, a)
        if w >= 0:
            var weighted = r.backward.compare(RULE_EQ, w, w)
            inside = r.backward.mul(inside, weighted)
    # each: w of every value (-1: 1 for all); share: G / W
    var each = inside
    var values = a
    var share: Int
    if w >= 0:
        var ones = r.backward.full(whole, Float32(1))
        each = r.backward.mul(w, ones)
        if inside >= 0:
            var zero = r.backward.number(each, Float32(0))
            each = r.backward.pick(inside, each, zero)
    if each < 0:
        share = r.backward.scale(per, Float32(1.0 / Float64(n)))
    else:
        var total = r.backward.sum(each, axes)
        share = r.backward.div(per, total)
    if inside >= 0:
        var one = r.backward.number(a, Float32(1))
        values = r.backward.pick(inside, a, one)
    # a over the mean, or for q < 1 the mean over a
    var ratio = -1
    if q > 1.0 or (q == 1.0 and r.wants(weights)):
        ratio = r.backward.div(values, statistic)
    elif q < 1.0:
        ratio = r.backward.div(statistic, values)
    if r.wants(given):
        var slope: Int
        if q == 1.0:
            var shape = r.backward.dims(a)
            slope = r.backward.full(shape, Float32(1))
        elif q > 1.0:
            slope = r.backward.power(ratio, Float32(q - 1.0))
        else:
            slope = ratio if q == 0.0 else r.backward.power(ratio, Float32(1.0 - q))
        var da = r.backward.mul(slope, share)
        if each >= 0:
            da = r.backward.mul(da, each)
        r.give(given, da)
    if r.wants(weights):
        var change: Int
        if q == 0.0:
            var log_of = r.backward._unary(_LOG, ratio)
            change = r.backward.scale(log_of, Float32(-1))
        else:
            var raised = ratio
            if q != 1.0:
                raised = r.backward.power(ratio, Float32(q if q >= 1.0 else -q))
            var one = r.backward.number(raised, Float32(1))
            var over = r.backward.sub(raised, one)
            change = r.backward.scale(over, Float32(1.0 / q))
        var part = r.backward.mul(change, statistic)
        var dw = r.backward.mul(part, share)
        if inside >= 0:
            dw = r.backward.mul(dw, inside)
        r.give(weights, dw)
    if q > 0.0 and q < 1.0 and r.wants(given):
        # a zero among positive values: the mean is positive and its slope there is infinite
        var none = r.guard.number(given, Float32(0))
        var low = r.guard.compare(RULE_LE, given, none)
        var zeros = r.guard.line(low)
        var others = r.bad_answer(True)
        var flag = r.guard.join([zeros, others], 0)
        r.refuse_if(flag, String("a value is 0 (or negative, or not finite), where a power mean of a power below 1 has ")
                    + "no derivative")
        return True
    r.refuse_answer(True, String("the mean of a slice is 0, or not a finite number, where it has no derivative"))
    return True


def _poisson_binom(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """stats.poisson_binom.pmf, logpmf, cdf and sf in p, whose last axis is the trials: the mass at p_i = 1 less that at p_i = 0,
    over the mass for logpmf (0 where the mass is 0, as every law's). k and loc are whole numbers: no derivative."""
    var ki = call.array("k")
    var pi = call.array("p")
    var li = call.array("loc")
    if ki < 0 or pi < 0 or call.output != 0 or call.in_ids[pi] or r.wants(ki) or r.wants(li):
        return False
    if len(call.array_keys) != (3 if li >= 0 else 2) or call.in_shapes[pi].ndim < 1:
        return False
    var logarithm = call.name.endswith(".logpmf")
    var k = r.keep_input(ki)
    var probability = r.keep_input(pi)
    var loc = r.keep_input(li) if li >= 0 else -1
    var y = r.keep_answer() if logarithm else -1
    var g = r.gradient()
    var n = r.backward.dim(probability, -1)
    # one row a trial: p with that trial's own probability 0, then 1
    var dims = r.backward.lead(probability, 1)
    dims.append(1)
    dims.append(n)
    var line = r.backward.reshape(probability, dims)
    var others = r.backward.pattern(n, RULE_NE)
    var own = r.backward.pattern(n, RULE_EQ)
    var failed = r.backward.mul(line, others)
    var passed = r.backward.add(failed, own)
    var args: List[Int] = [_beside(r.backward, k, call.in_ids[ki]), failed]
    var members = rule_mark(String("k"), 0) + ", " + rule_mark(String("p"), 1)
    if li >= 0:
        args.append(_beside(r.backward, loc, call.in_ids[li]))
        members += ", " + rule_mark(String("loc"), 2)
    var each = call.out_shape.dims()
    each.append(n)
    var without = r.backward.call(call.name, args, members, each)
    args[1] = passed
    var with_it = r.backward.call(call.name, args, members, each)
    var last = call.out_shape.dims()
    last.append(1)
    var slope: Int
    if logarithm:
        var log_mass = r.backward.reshape(y, last)
        var gained = r.backward.sub(with_it, log_mass)
        var lost = r.backward.sub(without, log_mass)
        var more = r.backward._unary(_EXP, gained)
        var fewer = r.backward._unary(_EXP, lost)
        var change = r.backward.sub(more, fewer)
        var least = r.backward.number(log_mass, _LEAST)
        var outside = r.backward.compare(RULE_LE, log_mass, least)
        var none = r.backward.number(change, Float32(0))
        slope = r.backward.pick(outside, none, change)
    else:
        slope = r.backward.sub(with_it, without)
    var per = r.backward.reshape(g, last)
    var dp = r.backward.mul(slope, per)
    r.give(pi, dp)
    return True


def _beside(mut p: RuleProgram, v: Int, ids: Bool) raises -> Int:
    """v with one more axis of length 1 at its end."""
    var values = _numbers(p, v) if ids else v
    var dims = p.dims(v)
    dims.append(1)
    return p.reshape(values, dims)
