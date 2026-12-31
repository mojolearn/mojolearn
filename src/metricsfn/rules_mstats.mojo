# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STATISTICS OF MASKED ARRAYS AS THEIR OWN FORMULAS (lane w1241, 2026-12-31): the derivatives of stats.mstats
(x_prep/stats_masked_entry.mojo), stated as metricsfn/rules_samples.mojo states those of stats (autograd/function_rule_state.mojo
derives the backward).

A MASK IS WEIGHTS. `_held` reads an array as its lines, 0 in the place of a value that does not count, beside the weights 1 and 0;
how many count is the weights' sum. The masks are data, so a count is a value of the program, not an extent, and every formula takes
it as one. A masked value moves nothing: its gradient is 0. A NaN that is not masked makes the answer a NaN, whose derivative the
guard refuses; where the function leaves NaNs out (nan_policy='omit', pointbiserialr) the weights leave them out too.

  moments          gmean, hmean, moment, skew, kurtosis, variation, tmean, tvar, tsem, sem, describe, zmap, zscore
  tests            t (three), Pearson's and the point biserial r, linregress, f_oneway, chi-square, skewness, kurtosis, normality,
                   the comparison of two medians, the distance of a sample from a law (ks_1samp, kstest)
  order statistics tmin, tmax, the quantiles (interpolated, Harrell and Davis', and their standard errors), the ideal fourths, the
                   interval of the median, the slopes of Theil and Sen, by season too, and of Siegel. The sorted places are constant between ties;
                   which place is read depends on how many values count and is computed from it
  trims            trim and its kin answer the data and a mask: the data move one to one. winsorize sends what it replaces to the value
                   it takes. The trimmed means and deviations are weighted by the mask the function itself answers (stats.mstats.trimr
                   and trima, called by the statement), so that the count cut is never rounded a second time in float32

REFUSED in words (`fn_mstats_words`): what is made of ranks, signs or counts alone, whose derivative is 0 between ties and does not
exist at one; a p-value whose degrees of freedom are made of the data (Welch's).

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GE, RULE_GT, RULE_LE, RULE_LT, RULE_NE
from autograd.function_rule_state import RuleStatement, stated_beside, stated_checked, stated_number
from autograd.function_rule_steps import _counting, _from_last, _spread
from autograd.program import same_shape
from autograd.rule_text import rule_row
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_NUMBERS
from metricsfn.rules_power_transform import lines_extent as _extent, lines_total as _total
from metricsfn.rules_samples import _axes, _law_below, _lines, _pair_answer, _shape_score, _still, _tail_of

comptime MSTATS_RULE = 21270

#: the functions with a rule, a line a group
comptime MSTATS_NAMES: StaticString = """
stats.mstats.gmean,stats.mstats.hmean,stats.mstats.moment,stats.mstats.skew,stats.mstats.kurtosis,stats.mstats.variation
stats.mstats.tmean,stats.mstats.tvar,stats.mstats.tsem,stats.mstats.sem,stats.mstats.describe,stats.mstats.zmap,stats.mstats.zscore
stats.mstats.tmin,stats.mstats.tmax
stats.mstats.ttest_1samp,stats.mstats.ttest_onesamp,stats.mstats.ttest_rel,stats.mstats.ttest_ind
stats.mstats.pearsonr,stats.mstats.pointbiserialr,stats.mstats.linregress,stats.mstats.theilslopes,stats.mstats.siegelslopes
stats.mstats.f_oneway,stats.mstats.obrientransform,stats.mstats.argstoarray,stats.mstats.chisquare
stats.mstats.skewtest,stats.mstats.kurtosistest,stats.mstats.normaltest,stats.mstats.ks_1samp,stats.mstats.kstest
stats.mstats.trim,stats.mstats.trima,stats.mstats.trimr,stats.mstats.trimboth,stats.mstats.trimtail,stats.mstats.winsorize
stats.mstats.trimmed_mean,stats.mstats.trimmed_var,stats.mstats.trimmed_std,stats.mstats.trimmed_stde,stats.mstats.trimmed_mean_ci
stats.mstats.mquantiles,stats.mstats.scoreatpercentile,stats.mstats.mjci,stats.mstats.mquantiles_cimj
stats.mstats.hdquantiles,stats.mstats.hdmedian,stats.mstats.hdquantiles_sd
stats.mstats.idealfourths,stats.mstats.median_cihs,stats.mstats.stde_median,stats.mstats.compare_medians_ms,stats.mstats.rsh,stats.mstats.sen_seasonal_slopes
"""

#: what stands in the place of a value that does not count when a line is sorted: past every number
comptime _PAST = Float32(3.4028234e38)
comptime _Z995 = 2.5758293035489004


def fn_mstats_find(name: String) raises -> Int:
    """The rule of statistic `name`, -1 for a function without one here."""
    if not name.startswith("stats.mstats."):
        return -1
    var row = String("")
    return MSTATS_RULE if rule_row(MSTATS_NAMES, name, row) >= 0 else -1


def fn_mstats_words(name: String) raises -> String:
    """What a refusal adds for a function of this module, one without a rule too. Error path only."""
    if not name.startswith("stats.mstats."):
        return String("")
    if fn_mstats_find(name) < 0:
        if name == "stats.mstats.mode" or name == "stats.mstats.find_repeats" or name == "stats.mstats.count_tied_groups":
            return String(". It counts equal values: moving a value by any amount changes which are equal, so it has no derivative")
        return String(". It is made of ranks and signs alone: it does not move with the values between ties and jumps at one")
    if name == "stats.mstats.ks_1samp" or name == "stats.mstats.kstest":
        return (String(". Its rule serves a sample against a law of stats by its name whose distribution function has a rule, args given as ")
                + "numbers; the distance between two samples is made of ranks alone: it does not move with the values between ties")
    if name == "stats.mstats.ttest_ind":
        return String(". Its rule serves the p-value where its degrees of freedom are not made of the data (equal_var=True)")
    if name == "stats.mstats.winsorize":
        return String(". Its rule serves nan_policy='propagate'")
    if name.startswith("stats.mstats.hd"):
        return String(". Its rule serves probabilities strictly between 0 and 1")
    if name == "stats.mstats.theilslopes" or name == "stats.mstats.siegelslopes":
        return String(". Its rule serves the slope and the intercept of at most 2048 values")
    return String(". Its rule serves real arrays whose masks, given as tensors, have the arrays' own shapes")


# ================================================================================================ a masked array
@fieldwise_init
struct _Held(Copyable, Movable):
    """An array's lines: the values, 0 where one does not count (x), the weights 1 and 0 (w), and how many count a line (n)."""
    var x: Int
    var w: Int
    var n: Int

    def none(self) -> Bool:
        return self.x < 0


def _nothing() -> _Held:
    return _Held(-1, -1, -1)


def _masked_lines(call: RuleCall, mut s: RuleStatement, v: Int, mask: Int, default: Int, omit: Bool) raises -> _Held:
    """The lines of v (metricsfn/rules_samples.mojo `_lines`) and of its mask (-1: every value counts)."""
    if v < 0:
        return _nothing()
    var x = _lines(call, s, v, default)
    if x < 0:
        return _nothing()
    return _weighed(call, s, x, _mask_lines(call, s, v, mask, default), omit)


def _mask_lines(call: RuleCall, mut s: RuleStatement, v: Int, mask: Int, default: Int) raises -> Int:
    """The lines of the mask of v; -1: none. A mask of another shape is refused by the function itself, before any rule."""
    if mask < 0:
        return -1
    var own = s.p.reshape(mask, s.p.dims(v))
    return _lines(call, s, own, default)


def _weighed(call: RuleCall, mut s: RuleStatement, x: Int, mask: Int, omit: Bool) raises -> _Held:
    """Lines and their mask as `_Held`. `omit`: a NaN does not count."""
    var w: Int
    if mask >= 0:
        w = s.p.compare(RULE_EQ, mask, s.p.number(mask, Float32(0)))
    else:
        w = s.p.full(s.p.dims(x), Float32(1))
    if omit:
        w = s.p.mul(w, s.p.compare(RULE_EQ, x, x))
    return _with(s, x, w)


def _with(mut s: RuleStatement, x: Int, w: Int) raises -> _Held:
    """Lines with their weights."""
    var held = s.p.pick(w, x, s.p.number(x, Float32(0)))
    return _Held(held, w, _total(s, w))


def _array(call: RuleCall, mut s: RuleStatement, name: String, default: Int) raises -> _Held:
    """Array argument `name` with its mask."""
    return _masked_lines(call, s, s.arg(name), s.arg(name + "_mask"), default, _omits(call))


def _omits(call: RuleCall) -> Bool:
    return call.text("nan_policy", String("propagate")) == "omit"


def _middle(mut s: RuleStatement, h: _Held) raises -> Int:
    """The mean of what counts."""
    return s.p.div(_total(s, h.x), h.n)


def _apart(mut s: RuleStatement, h: _Held, middle: Int) raises -> Int:
    """Each value's distance from `middle`, 0 where it does not count."""
    return s.p.mul(h.w, s.p.sub(h.x, middle))


def _squares(mut s: RuleStatement, h: _Held, middle: Int) raises -> Int:
    var d = _apart(s, h, middle)
    return _total(s, s.p.mul(d, d))


def _held_as(mut s: RuleStatement, h: _Held, value: Float32) raises -> Int:
    """The values with `value` where one does not count."""
    return s.p.pick(h.w, h.x, s.p.number(h.x, value))


def _known(mut s: RuleStatement, y: Int) raises -> Int:
    """y, refused where it is not the function's own answer: every statement that finds a place from a count is held to it."""
    if not s.loose:
        stated_checked(s, y, s.answer)
    return y


# ================================================================================================ the statements
def fn_mstats_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula (module note); -1: no rule for these arguments."""
    var name = String(call.name[byte=13:])  # (past "stats.mstats.")
    if call.output == 1 and (
            name == "moment" or name == "skew" or name == "kurtosis" or name == "variation" or name == "sem" or name == "tmean"
            or name == "tvar" or name == "tsem" or name == "tmin" or name == "tmax" or name == "trimmed_mean" or name == "trimmed_var"
            or name == "trimmed_std" or name == "mquantiles" or name == "scoreatpercentile" or name == "hdquantiles" or name == "hdmedian"):
        return _still(call, s)  # (the answer's mask)
    if name == "ttest_onesamp":
        name = String("ttest_1samp")  # (SciPy's second name)
    if name == "zmap" or name == "zscore":
        return _scores(call, s, name == "zmap")
    if name.startswith("ttest"):
        return _t_tests(call, s, name)
    if name == "pearsonr" or name == "pointbiserialr" or name == "linregress":
        return _pairs(call, s, name)
    if name == "f_oneway" or name == "obrientransform" or name == "argstoarray":
        return _samples(call, s, name)
    if name == "chisquare":
        return _frequencies(call, s)
    if name == "ks_1samp" or name == "kstest":
        return _distance_from_law(call, s, name)
    if name.endswith("test"):
        return _shape_tests(call, s, name)
    if name.startswith("trimmed_"):
        return _trimmed(call, s, name)
    if name.startswith("trim"):
        return _data_moves(call, s, String("data") if name == "trimboth" or name == "trimtail" else String("a"))
    if name == "winsorize":
        return _winsorized(call, s)
    if name == "theilslopes" or name == "siegelslopes":
        return _median_slope(call, s)
    if name == "sen_seasonal_slopes":
        return _seasons(call, s)
    if name == "compare_medians_ms":
        return _two_medians(call, s)
    if name == "rsh":
        return _histogram(call, s)
    if name == "tmin" or name == "tmax":
        return _extreme(call, s, name == "tmin")
    if (name == "mquantiles" or name == "scoreatpercentile" or name == "mjci" or name == "mquantiles_cimj" or name.startswith("hd")
            or name == "idealfourths" or name == "median_cihs" or name == "stde_median"):
        return _ordered(call, s, name)
    return _moments(call, s, name)


def _moments(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    var limited = name == "tmean" or name == "tvar" or name == "tsem"
    var flat = name == "tvar" or name == "tsem"  # (they flatten the array, whatever axis says)
    var every = -1 if name == "tmean" else 0
    var h: _Held
    if flat:
        var a = s.arg(String("a"))
        var mask = s.arg(String("a_mask"))
        h = _nothing() if a < 0 else _weighed(call, s, s.p.line(a), -1 if mask < 0 else s.p.line(mask), False)
    else:
        h = _array(call, s, String("a"), every)
    if h.none():
        return -1
    if name == "gmean" or name == "hmean":
        return _weighted_mean(call, s, h, name == "gmean")
    if limited:
        if call.at("limits_low") >= 0 or call.at("limits_high") >= 0:
            var kept = _function_mask(call, s, String("a"), False, -1.0)
            if flat:
                kept = s.p.line(kept)
                h = _with(s, h.x, s.p.compare(RULE_EQ, kept, s.p.number(kept, Float32(0))))
            else:
                h = _with(s, h.x, _mask_weights(call, s, String("a"), kept, every))
        if name == "tmean":
            return _middle(s, h)
    if name == "moment":
        return _central_moments(call, s, h)
    if name == "describe":
        if call.output == 0:
            return _still(call, s)
        if call.output == 1:
            var last: List[Int] = [s.p.rank(h.x) - 1]
            var least = s.p.scale(s.p.largest(s.p.pick(h.w, s.p.scale(h.x, Float32(-1)), s.p.number(h.x, -_PAST)), last), Float32(-1))
            var most = s.p.largest(_held_as(s, h, -_PAST), last)
            var count = s.p.shapes[most].count()
            return s.p.join([s.p.reshape(least, [1, count]), s.p.reshape(most, [1, count])], 0)
    var middle = _middle(s, h)
    if name == "describe" and call.output == 2:
        return middle
    var third = name == "skew" or (name == "describe" and call.output == 4)
    if third or name == "kurtosis" or (name == "describe" and call.output == 5):
        return _standard_moment(call, s, h, middle, third)
    var spread = s.formula(String("a/(n-d)"), [String("a"), String("n"), String("d")],
                           [_squares(s, h, middle), h.n, s.constant(call.real("ddof", 0.0 if name == "variation" or name == "describe" else 1.0))])
    if name == "variation":
        return s.p.div(s.p.sqrt(spread), middle)
    if name == "tsem" or name == "sem":
        return s.p.sqrt(s.p.div(spread, h.n))
    return spread


def _weighted_mean(call: RuleCall, mut s: RuleStatement, h: _Held, geometric: Bool) raises -> Int:
    """The exponential of the logarithms' mean, or the inverse of the inverses': weighted by `weights` where they are given."""
    var each = h.w
    var given = s.arg(String("weights"))
    var x = _held_as(s, h, Float32(1))
    if given >= 0:
        var dims = s.p.dims(s.arg(String("a")))
        if s.p.rank(given) > len(dims):
            return -1
        var mask = s.arg(String("weights_mask"))
        if mask >= 0:
            mask = _spread(s.p, s.p.reshape(mask, s.p.dims(given)), dims)
        var v = _masked_lines(call, s, _spread(s.p, given, dims), mask, 0, _omits(call))
        if v.none() or not same_shape(s.p.shapes[v.x], s.p.shapes[h.x]):
            return -1
        each = s.p.mul(s.p.mul(h.w, v.w), v.x)
    var total = _total(s, each)
    if geometric:
        return s.exp(s.p.div(_total(s, s.p.mul(each, s.log(x))), total))
    return s.p.div(total, _total(s, s.p.div(each, x)))


def _central_moments(call: RuleCall, mut s: RuleStatement, h: _Held) raises -> Int:
    """The moments about the mean, a row an order (in the lines' order, which the answer's shape is made of)."""
    var orders = call.whole_list("moment")
    if len(orders) == 0:
        orders.append(1)
    var d = _apart(s, h, _middle(s, h))
    var parts = List[Int]()
    for k in range(len(orders)):  # small-loop(the orders asked for)
        if orders[k] < 0 or orders[k] > 64:
            return -1
        var made: Int
        if orders[k] < 2:
            # 1 for the order 0 and 0 for the order 1, whatever the values
            made = s.p.add(s.p.scale(_total(s, h.x), Float32(0)), s.p.number(h.n, Float32(1 - orders[k])))
        else:
            made = s.p.div(_total(s, s.p.whole_power(d, orders[k])), h.n)
        parts.append(s.p.reshape(made, [1, s.p.shapes[made].count()]))
    return s.p.join(parts, 0)


def _standard_moment(call: RuleCall, mut s: RuleStatement, h: _Held, middle: Int, third: Bool) raises -> Int:
    """The third moment over the variance's root cubed, or the fourth over its square, corrected for bias where that is asked for."""
    var made = _shape_moment(s, h, middle, 3 if third else 4)
    var names: List[String] = [String("g"), String("n")]
    if call.truth("bias", True):
        if third or not call.truth("fisher", True):
            return made
        return s.formula(String("g-3+0*n"), names, [made, h.n])
    if third:
        return s.formula(String("g*sqrt(n*(n-1))/(n-2)"), names, [made, h.n])
    var text = String("((n*n-1)*g-3*(n-1)*(n-1))/((n-2)*(n-3))")
    if not call.truth("fisher", True):
        text += "+3"
    return s.formula(text, names, [made, h.n])


def _shape_moment(mut s: RuleStatement, h: _Held, middle: Int, order: Int) raises -> Int:
    var d = _apart(s, h, middle)
    var second = s.p.div(_total(s, s.p.mul(d, d)), h.n)
    var high = s.p.div(_total(s, s.p.whole_power(d, order)), h.n)
    return s.p.div(high, s.p.mul(second, second if order == 4 else s.p.sqrt(second)))


def _scores(call: RuleCall, mut s: RuleStatement, two: Bool) raises -> Int:
    """(scores - mean) / deviation, each value in its place: the reduced axes keep length 1. A masked score answers NaN and moves
    nothing."""
    var own = String("compare") if two else String("a")
    var from_these = s.arg(own)
    if from_these < 0:
        return -1
    var axes = _axes(call, s.p.rank(from_these), 0)
    if len(axes) == 0:
        return -1
    var mask = s.arg(own + "_mask")
    var h = _weighed(call, s, from_these, -1 if mask < 0 else s.p.reshape(mask, s.p.dims(from_these)), _omits(call))
    var n = s.p.sum(h.w, axes)
    var middle = s.p.div(s.p.sum(h.x, axes), n)
    var d = _apart(s, h, middle)
    var squares = s.p.sum(s.p.mul(d, d), axes)
    var deviation = s.formula(String("sqrt(a/(n-d))"), [String("a"), String("n"), String("d")],
                              [squares, n, s.constant(call.real("ddof", 0.0))])
    var scores = h.copy()
    if two:
        var given = s.arg(String("scores"))
        if given < 0:
            return -1
        var hidden = s.arg(String("scores_mask"))
        scores = _weighed(call, s, given, -1 if hidden < 0 else s.p.reshape(hidden, s.p.dims(given)), _omits(call))
        mask = hidden
        if s.p.rank(given) != s.p.rank(from_these):
            if len(axes) != s.p.rank(from_these):
                return -1
            middle = s.p.line(middle)
            deviation = s.p.line(deviation)
    if mask >= 0 or _omits(call):
        s.loose = True
    return s.p.mul(scores.w, s.p.div(s.p.sub(scores.x, middle), deviation))


# ------------------------------------------------------------------------------------------------ tests
def _t_tests(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    var x = _array(call, s, String("a"), 0)
    if x.none() or call.output > 4:
        return -1
    var one = s.constant(1.0)
    var expected = -1
    var estimate: Int
    var error: Int
    var free: Int
    if name == "ttest_ind":
        var y = _array(call, s, String("b"), 0)
        if y.none():
            return -1
        var mx = _middle(s, x)
        var my = _middle(s, y)
        estimate = s.p.sub(mx, my)
        var names: List[String] = [String("a"), String("b"), String("n"), String("m")]
        var values: List[Int] = [_squares(s, x, mx), _squares(s, y, my), x.n, y.n]
        if call.truth("equal_var", True):
            free = s.formula(String("n+m-2"), names, values)
            error = s.formula(String("sqrt((a+b)*(1/n+1/m)/(n+m-2))"), names, values)
        else:
            free = s.formula(String("P=a/(n*(n-1));Q=b/(m*(m-1));(P+Q)*(P+Q)/(P*P/(n-1)+Q*Q/(m-1))"), names, values)
            error = s.formula(String("sqrt(a/(n*(n-1))+b/(m*(m-1)))"), names, values)
    else:
        if name == "ttest_rel":
            var y = _array(call, s, String("b"), 0)
            if y.none() or not same_shape(s.p.shapes[x.x], s.p.shapes[y.x]):
                return -1
            x = _with(s, s.p.sub(x.x, y.x), s.p.mul(x.w, y.w))
        estimate = _middle(s, x)
        free = s.p.sub(x.n, one)
        error = s.formula(String("sqrt(a/(n*(n-1)))"), [String("a"), String("n")], [_squares(s, x, estimate), x.n])
        if name == "ttest_1samp":
            expected = s.number_or(call, String("popmean"), 0.0)
            if s.p.shapes[expected].count() == 1:
                expected = s.p.reshape(expected, [1])
            elif s.p.shapes[expected].count() == s.p.shapes[estimate].count():
                expected = s.p.reshape(expected, s.p.dims(estimate))
            else:
                return -1
    if call.output == 2 or call.output == 3 or call.output == 4:
        # (an argument that this answer does not move with has the gradient 0)
        var y = free if call.output == 2 else (error if call.output == 3 else estimate)
        return stated_beside(s, s.p.line(y))
    var t = s.p.div(estimate if expected < 0 else s.p.sub(estimate, expected), error)
    if call.output == 0:
        return t
    return _tail_of(call, s, t, String("stdtr"), free)


def _pairs(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    """Pearson's r and the least-squares line over the pairs neither of whose values is masked."""
    var a = s.arg(String("x"))
    var b = s.arg(String("y"))
    var ma = s.arg(String("x_mask"))
    var mb = s.arg(String("y_mask"))
    if a < 0:
        return -1
    if b < 0:
        # linregress of one array of two rows, or of two columns
        if s.p.rank(a) != 2:
            return -1
        var axis = 0 if s.p.dim(a, 0) == 2 else 1
        if s.p.dim(a, axis) != 2:
            return -1
        if ma >= 0:
            ma = s.p.reshape(ma, s.p.dims(a))
            mb = s.p.narrow(ma, axis, 1, 1)
            ma = s.p.narrow(ma, axis, 0, 1)
        b = s.p.narrow(a, axis, 1, 1)
        a = s.p.narrow(a, axis, 0, 1)
    if s.p.shapes[a].count() != s.p.shapes[b].count():
        return -1
    var omit = name == "pointbiserialr"
    var x = _weighed(call, s, s.p.line(a), -1 if ma < 0 else s.p.line(ma), omit)
    var y = _weighed(call, s, s.p.line(b), -1 if mb < 0 else s.p.line(mb), omit)
    var w = s.p.mul(x.w, y.w)
    x = _with(s, x.x, w)
    y = _with(s, y.x, w)
    var mx = _middle(s, x)
    var my = _middle(s, y)
    var dx = _apart(s, x, mx)
    var dy = _apart(s, y, my)
    var sums: List[Int] = [_total(s, s.p.mul(dx, dx)), _total(s, s.p.mul(dx, dy)), _total(s, s.p.mul(dy, dy))]
    var counts: List[Int] = [x.n, s.p.sub(x.n, s.constant(2.0)), s.p.sub(s.p.scale(x.n, Float32(0.5)), s.constant(1.0))]
    return _pair_answer(call, s, name == "linregress", String("two-sided"), sums, [mx, my], counts)


def _samples(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    var samples = s.items(String("args"))
    var masks = s.items(String("masks"))
    var k = len(samples)
    if k < 1 or (len(masks) != 0 and len(masks) != k) or call.output > 1:
        return -1
    if name != "f_oneway" and call.output == 1:
        return _still(call, s)
    var groups = List[_Held]()
    var longest = 0
    for j in range(k):  # small-loop(the samples)
        groups.append(_weighed(call, s, s.p.line(samples[j]), s.p.line(masks[j]) if len(masks) > 0 else -1, False))
        longest = max(longest, _extent(s, groups[j].x))
    if name == "argstoarray":
        s.loose = True  # (a value that is no finite number is masked, and stands as it was)
        var rows = List[Int]()
        for j in range(k):  # small-loop(the samples: a row each)
            var line = s.p.line(samples[j])
            rows.append(s.p.reshape(s.p.pad(line, 0, 0, longest - _extent(s, line)), [1, longest]))
        return s.p.join(rows, 0)
    if name == "obrientransform":
        var columns = List[Int]()
        for j in range(k):  # small-loop(the samples: a column each)
            var d = _apart(s, groups[j], _middle(s, groups[j]))
            var squares = s.p.mul(d, d)
            var line = s.formula(String("w*((n-1.5)*n*q-0.5*a)/((n-1)*(n-2))"), [String("w"), String("n"), String("q"), String("a")],
                                 [groups[j].w, groups[j].n, squares, _total(s, squares)])
            columns.append(s.p.reshape(s.p.pad(line, 0, 0, longest - _extent(s, line)), [longest, 1]))
        if len(masks) > 0:
            s.loose = True  # (a masked place of the answer holds a NaN)
        return s.p.join(columns, 1)
    if k < 2:
        return -1
    # the analysis of variance: the sums between and within the samples
    var whole = groups[0].n
    var sums = _total(s, groups[0].x)
    for j in range(1, k):  # small-loop(the samples)
        whole = s.p.add(whole, groups[j].n)
        sums = s.p.add(sums, _total(s, groups[j].x))
    var middle = s.p.div(sums, whole)
    var between = -1
    var within = -1
    for j in range(k):  # small-loop(the samples)
        var mean = _middle(s, groups[j])
        var part = s.formula(String("n*(m-c)*(m-c)"), [String("n"), String("m"), String("c")], [groups[j].n, mean, middle])
        var own = _squares(s, groups[j], mean)
        between = part if between < 0 else s.p.add(between, part)
        within = own if within < 0 else s.p.add(within, own)
    var over = s.constant(Float64(k - 1))
    var under = s.p.sub(whole, s.constant(Float64(k)))
    var statistic = s.formula(String("b*v/(w*u)"), [String("b"), String("w"), String("u"), String("v")], [between, within, over, under])
    return statistic if call.output == 0 else s.special(String("fdtrc"), [over, under, statistic])


def _frequencies(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var o = _array(call, s, String("f_obs"), 0)
    if o.none() or call.output > 1:
        return -1
    var w = o.w
    var e: Int
    var given = s.arg(String("f_exp"))
    if given >= 0:
        var dims = s.p.dims(s.arg(String("f_obs")))
        if s.p.rank(given) > len(dims):
            return -1
        var mask = s.arg(String("f_exp_mask"))
        if mask >= 0:
            mask = _spread(s.p, s.p.reshape(mask, s.p.dims(given)), dims)
        var other = _masked_lines(call, s, _spread(s.p, given, dims), mask, 0, _omits(call))
        if other.none() or not same_shape(s.p.shapes[other.x], s.p.shapes[o.x]):
            return -1
        w = s.p.mul(w, other.w)
        e = _held_as(s, other, Float32(1))
    else:
        e = _middle(s, o)
    var terms = s.formula(String("w*(o-e)*(o-e)/e"), [String("w"), String("o"), String("e")], [w, o.x, e])
    var statistic = _total(s, terms)
    if call.output == 0:
        return statistic
    var df = s.p.sub(_total(s, w), s.constant(1.0 + call.real("ddof", 0.0)))
    return s.special(String("chdtrc"), [df, statistic])


def _shape_tests(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    var h = _array(call, s, String("a"), 0)
    if h.none() or call.output > 1:
        return -1
    var middle = _middle(s, h)
    var third = _shape_moment(s, h, middle, 3) if name != "kurtosistest" else -1
    var fourth = _shape_moment(s, h, middle, 4) if name != "skewtest" else -1
    return _shape_score(call, s, third, fourth, h.n)


def _distance_from_law(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    """ks_1samp, and kstest against a named law: the largest distance between the law's distribution function F and the sample's steps,
    max of (i + 1) / n - F(x_i) and F(x_i) - i / n over the n sorted values. Which step is the farthest is constant between ties, so the
    statistic moves with that one value, by the law's density; its p-value moves with the statistic, and n is a count."""
    var own = String("data1") if name == "kstest" else String("x")
    var given = s.arg(own)
    if given < 0 or call.output > 3:
        return -1
    if call.output == 3:
        return _still(call, s)
    var mask = s.arg(own + "_mask")
    var h = _weighed(call, s, s.p.line(given), -1 if mask < 0 else s.p.line(mask), False)
    var r = _sorted_rows(s, h)
    # (a place without a value takes the first one's, where the law's function is defined; it is out of the largest below)
    var first = s.hold(_at(s, r, s.p.number(r.n, Float32(0))))
    var x = s.p.pick(r.w, r.x, first)
    var below = _law_below(call, s, call.text(String("data2") if name == "kstest" else String("cdf"), String("")), x)
    if below < 0:
        return -1
    var n = _extent(s, x)
    var places = s.p.reshape(_counting(s.p, n), [1, n])
    var side = call.text("alternative", String("two-sided"))
    var names: List[String] = [String("w"), String("i"), String("n"), String("f")]
    var values: List[Int] = [r.w, places, r.n, below]
    var above = s.formula(String("w*((i+1)/n-f)-(1-w)"), names, values)
    var under = s.formula(String("w*(f-i/n)-(1-w)"), names, values)
    var each = above if side == "greater" else (under if side == "less" else s.p.join([above, under], 1))
    var most = s.p.largest(each, [1])
    if call.output == 2:
        # the value the farthest step stands at
        var there = s.p.compare(RULE_EQ, each, s.hold(most))
        var where_from = x if side == "greater" or side == "less" else s.p.join([x, x], 1)
        return _known(s, s.p.div(_total(s, s.p.mul(there, where_from)), _total(s, there)))
    if call.output == 0:
        return _known(s, most)
    var method = call.text("method", String("auto"))
    var one = side == "greater" or side == "less"
    if method == "asymp" and not one:
        var far = s.formula(String("d*sqrt(n)"), [String("d"), String("n")], [most, r.n])
        return _known(s, s.call(String("stats.kstwobign.sf"), [String("x")], [far], s.p.dims(far)))
    var law = String("stats.ksone.sf") if one or method == "approx" else String("stats.kstwo.sf")
    var tail = s.call(law, [String("x"), String("n")], [most, r.n], s.p.dims(most))
    return _known(s, tail if one or method != "approx" else s.p.scale(tail, Float32(2)))


# ------------------------------------------------------------------------------------------------ trims
def _function_mask(call: RuleCall, mut s: RuleStatement, name: String, shares: Bool, default: Float64) raises -> Int:
    """The mask the call's limits make, as stats.mstats.trimr (`shares`) or trima answers it, in the array's shape. `default`: the
    limit of an end the caller did not name (below 0: none)."""
    var a = s.arg(name)
    var keys: List[String] = [String("a")]
    var args: List[Int] = [a]
    var mask = s.arg(name + "_mask")
    if mask >= 0:
        keys.append(String("a_mask"))
        args.append(mask)
    var named = List[String]()
    var values = List[SchemaValue]()
    var words: List[String] = [String("limits_low"), String("limits_high"), String("inclusive_low"), String("inclusive_high"), String("axis")]
    for k in range(5 if shares else 4):  # small-loop(the trim's settings)
        for j in range(len(call.keys)):  # small-loop(the node's named values)
            if call.keys[j] == words[k]:
                named.append(words[k].copy())
                values.append(call.values[j].copy())
        if k < 2 and default >= 0.0 and not call.named(words[k]):
            named.append(words[k].copy())
            values.append(SchemaValue(SCHEMA_VALUE_FLOAT, default, String("")))
    var dims = s.p.dims(a)
    var called = s.call_with(String("stats.mstats.trimr") if shares else String("stats.mstats.trima"), keys, args, named, values, dims)
    return s.hold(s.part(called, 1, dims))


def _mask_weights(call: RuleCall, mut s: RuleStatement, name: String, mask: Int, default: Int) raises -> Int:
    """The weights of a mask in array `name`'s shape, as its lines."""
    var lines = _mask_lines(call, s, s.arg(name), mask, default)
    return s.p.compare(RULE_EQ, lines, s.p.number(lines, Float32(0)))


def _data_moves(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    """trim and its kin: the data as they were, beside a mask."""
    if call.output != 0:
        return _still(call, s)
    var a = s.arg(name)
    if a < 0:
        return -1
    if s.arg(name + "_mask") >= 0:
        s.loose = True  # (what a masked place holds is no number of the answer)
    return s.p.add(a, s.p.number(a, Float32(0)))


def _replaced(mut s: RuleStatement, h: _Held, kept: Int) raises -> Int:
    """The lines with what `kept` leaves out set to the nearest value it keeps."""
    var last: List[Int] = [s.p.rank(h.x) - 1]
    var some = s.p.number(h.x, -_PAST)
    var most = s.p.largest(s.p.pick(kept, h.x, some), last)
    var least = s.p.scale(s.p.largest(s.p.pick(kept, s.p.scale(h.x, Float32(-1)), some), last), Float32(-1))
    var below = s.p.compare(RULE_LT, h.x, least)
    var above = s.p.compare(RULE_GT, h.x, most)
    return s.p.pick(below, least, s.p.pick(above, most, h.x))


def _winsorized(call: RuleCall, mut s: RuleStatement) raises -> Int:
    if call.output != 0:
        return _still(call, s)
    var a = s.arg(String("a"))
    if a < 0 or _omits(call):
        return -1
    var h = _array(call, s, String("a"), -1)
    if h.none():
        return -1
    var x = _lines(call, s, a, -1)
    var kept = _mask_weights(call, s, String("a"), _function_mask(call, s, String("a"), True, -1.0), -1)
    if s.arg(String("a_mask")) >= 0:
        s.loose = True  # (what a masked place holds is no number of the answer)
    var y = s.p.pick(h.w, _replaced(s, h, kept), x)
    var axes = _axes(call, s.p.rank(a), -1)
    return _known(s, y if len(axes) == s.p.rank(a) else _from_last(s.p, y, axes[0]))


def _trimmed(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    var interval = name == "trimmed_mean_ci"
    var own = String("data") if interval else String("a")
    var default = 0.2 if interval else 0.1
    var h = _array(call, s, own, -1)
    if h.none():
        return -1
    var error = name == "trimmed_stde" or interval
    var shares = error or call.truth("relative", True)
    var kept = _mask_weights(call, s, own, _function_mask(call, s, own, shares, default), -1)
    if error:
        # the deviation of the winsorized values over the share kept times the root of the line's length
        var low_none = call.named("limits_low") and call.at("limits_low") < 0
        var high_none = call.named("limits_high") and call.at("limits_high") < 0
        var whole = _with(s, _replaced(s, h, kept), h.w)
        var spread = s.formula(String("a/(n-1)"), [String("a"), String("n")], [_squares(s, whole, _middle(s, whole)), whole.n])
        var width: Int
        if low_none and high_none:
            width = s.p.sqrt(s.p.div(spread, whole.n))
        else:
            var share = 1.0 - (0.0 if low_none else call.real("limits_low", default)) - (0.0 if high_none else call.real("limits_high", default))
            width = s.formula(String("sqrt(v/n)/c"), [String("v"), String("n"), String("c")],
                              [spread, s.constant(Float64(_extent(s, h.x))), s.constant(share)])
        if not interval:
            return _known(s, width)
        # the trimmed mean less and plus Student's quantile, a number of the count left, times that error
        var left = _with(s, h.x, kept)
        var free = s.p.sub(left.n, s.constant(1.0))
        var times = s.hold(s.special(String("stdtrit"), [free, s.constant(1.0 - 0.5 * call.real("alpha", 0.05))]))
        var reach = s.p.mul(times, width)
        var centre = _middle(s, left)
        var count = s.p.shapes[centre].count()
        return _known(s, s.p.join([s.p.reshape(s.p.sub(centre, reach), [1, count]), s.p.reshape(s.p.add(centre, reach), [1, count])], 0))
    var part = _with(s, h.x, kept)
    var middle = _middle(s, part)
    if name == "trimmed_mean":
        return _known(s, middle)
    var spread = s.formula(String("a/(n-d)"), [String("a"), String("n"), String("d")],
                           [_squares(s, part, middle), part.n, s.constant(call.real("ddof", 0.0))])
    return _known(s, spread if name == "trimmed_var" else s.p.sqrt(spread))


def _extreme(call: RuleCall, mut s: RuleStatement, least: Bool) raises -> Int:
    """The smallest or the largest value that counts and is within the limit; equal ones share the derivative."""
    var h = _array(call, s, String("a"), 0)
    if h.none():
        return -1
    var word = String("lowerlimit") if least else String("upperlimit")
    var w = h.w
    if call.at(word) >= 0:
        var limit = s.p.number(h.x, Float32(call.real(word, 0.0)))
        var closed = call.truth("inclusive", True)
        w = s.p.mul(w, s.p.compare((RULE_GE if closed else RULE_GT) if least else (RULE_LE if closed else RULE_LT), h.x, limit))
    var turned = s.p.scale(h.x, Float32(-1)) if least else h.x
    var most = s.p.largest(s.p.pick(w, turned, s.p.number(turned, -_PAST)), [s.p.rank(h.x) - 1])
    return _known(s, s.p.scale(most, Float32(-1)) if least else most)


# ------------------------------------------------------------------------------------------------ order statistics
def _sorted_rows(mut s: RuleStatement, h: _Held) raises -> _Held:
    """The lines as the rows of a matrix, ascending, what does not count last and 0; w: 1 at the places of what counts."""
    var n = _extent(s, h.x)
    var rows = s.p.shapes[h.x].count() // n
    var ordered = s.sorted(s.p.reshape(_held_as(s, h, _PAST), [rows, n]))
    var many = s.hold(s.p.reshape(h.n, [rows, 1]))
    var places = s.p.reshape(_counting(s.p, n), [1, n])
    var inside = _spread(s.p, s.p.compare(RULE_LT, places, many), [rows, n])
    return _Held(s.p.pick(inside, ordered, s.p.number(ordered, Float32(0))), inside, many)


def _at(mut s: RuleStatement, r: _Held, place: Int) raises -> Int:
    """Each row's value at the place the (rows, 1) numbers `place` give, held inside the row."""
    var last = s.p.number(place, Float32(_extent(s, r.x) - 1))
    var inside = s.least_of(s.most_of(place, s.p.number(place, Float32(0))), last)
    return s.picked(r.x, s.hold(inside))


def _place(mut s: RuleStatement, text: String, n: Int) raises -> Int:
    """A whole number made of the counts n."""
    return s.hold(s.formula(text, [String("n")], [n]))


def _median(mut s: RuleStatement, r: _Held) raises -> Int:
    var low = _at(s, r, _place(s, String("floor(0.5*(n-1))"), r.n))
    var high = _at(s, r, _place(s, String("floor(0.5*n)"), r.n))
    return s.p.scale(s.p.add(low, high), Float32(0.5))


def _interpolated(mut s: RuleStatement, r: _Held, p: Float64, alphap: Float64, betap: Float64) raises -> Int:
    """mquantiles' value at probability p: at n p + m it lies between two sorted values."""
    var names: List[String] = [String("n"), String("p"), String("m")]
    var values: List[Int] = [r.n, s.constant(p), s.constant(alphap + p * (1.0 - alphap - betap))]
    var where_at = String("A=n*p+m;L=where(gt(n,2),n-1,1);K=floor(where(lt(A,1),1,where(gt(A,L),L,A)));")
    var k = s.hold(s.formula(where_at + "K", names, values))
    var share = s.hold(s.formula(where_at + "G=A-K;where(gt(n,1),where(lt(G,0),0,where(gt(G,1),1,G)),0)", names, values))
    var low = _at(s, r, s.p.sub(k, s.p.number(k, Float32(1))))
    var high = _at(s, r, k)
    return s.formula(String("(1-g)*a+g*b"), [String("g"), String("a"), String("b")], [share, low, high])


def _parts_law(mut s: RuleStatement, r: _Held, first: String, second: String, p: Int) raises -> Int:
    """The beta law of the shapes `first` and `second` (expressions of n and p) over each of the n equal parts of [0, 1]: the weight of
    every sorted value, a number of the counts alone."""
    var n = _extent(s, r.x)
    var rows = s.p.dim(r.x, 0)
    var ends = s.p.reshape(_counting(s.p, n + 1), [1, n + 1])
    var names: List[String] = [String("n"), String("p"), String("i")]
    var at = s.formula(String("where(lt(i,n),i/n,1)"), names, [r.n, p, ends])
    var law = s.special(String("betainc"), [s.formula(first, names, [r.n, p, ends]), s.formula(second, names, [r.n, p, ends]), at])
    var wide = _spread(s.p, law, [rows, n + 1])
    return s.hold(s.p.sub(s.p.narrow(wide, 1, 1, n), s.p.narrow(wide, 1, 0, n)))


def _jarrett(mut s: RuleStatement, r: _Held, p: Float64) raises -> Int:
    """Maritz and Jarrett's standard error of a quantile."""
    var at = s.constant(p)
    var w = _parts_law(s, r, String("floor(p*n+0.5)-1+0*i"), String("n-floor(p*n+0.5)+0*i"), at)
    var one = _total(s, s.p.mul(w, r.x))
    var two = _total(s, s.p.mul(w, s.p.mul(r.x, r.x)))
    return s.formula(String("sqrt(b-a*a)"), [String("a"), String("b")], [one, two])


def _davis(mut s: RuleStatement, r: _Held, p: Float64, mut spread: Int) raises -> Int:
    """Harrell and Davis' quantile, and the weighted squares about it."""
    var w = _parts_law(s, r, String("(n+1)*p+0*i"), String("(n+1)*(1-p)+0*i"), s.constant(p))
    var mean = _total(s, s.p.mul(w, r.x))
    var d = s.p.sub(r.x, mean)
    spread = _total(s, s.p.mul(w, s.p.mul(d, d)))
    return mean


def _left_out(mut s: RuleStatement, r: _Held, p: Float64) raises -> Int:
    """hdquantiles_sd: the jackknife's error of the quantile. The quantile without value j weighs the values before it by one less
    place than those after it: two running sums (x_prep/stats_masked.mojo MA_LEAVE_TERMS, MA_LEAVE_MIX)."""
    var n = _extent(s, r.x)
    var rows = s.p.dim(r.x, 0)
    if n < 2:
        return -1
    var names: List[String] = [String("n"), String("p"), String("i")]
    var values: List[Int] = [r.n, s.constant(p), s.p.reshape(_counting(s.p, n), [1, n])]
    var at = s.formula(String("where(lt(i,n-1),i/(n-1),1)"), names, values)
    var law = _spread(s.p, s.special(String("betainc"), [s.formula(String("n*p+0*i"), names, values),
                                                         s.formula(String("n*(1-p)+0*i"), names, values), at]), [rows, n])
    var w = s.hold(s.p.sub(s.p.narrow(law, 1, 1, n - 1), s.p.narrow(law, 1, 0, n - 1)))
    var one = s.p.pad(s.p.mul(w, s.p.narrow(r.x, 1, 0, n - 1)), 1, 0, 1)
    var two = s.p.pad(s.p.mul(w, s.p.narrow(r.x, 1, 1, n - 1)), 1, 0, 1)
    var shape = s.p.shapes[one]
    var before = s.p.node(75, [one], [1, 1, 0], List[Float32](), shape)  # (OPS_CUMSUM, without the place itself)
    var past = s.p.node(75, [two], [1, 1, 0], List[Float32](), shape)
    var each = s.p.add(before, s.p.sub(_total(s, two), past))
    var left = _with(s, each, r.w)
    return s.formula(String("sqrt(a*(n-1)/n)"), [String("a"), String("n")], [_squares(s, left, _middle(s, left)), r.n])


def _fourths(mut s: RuleStatement, r: _Held, upper: Bool) raises -> Int:
    var text = String("floor(n/4+0.4166666666666667)")
    var j = _place(s, text, r.n)
    var share = _place(s, String("n/4+0.4166666666666667-") + text, r.n)
    var one = s.p.number(j, Float32(1))
    var near = s.p.sub(r.n, j) if upper else s.p.sub(j, one)
    var far = s.p.sub(near, one) if upper else j
    return s.formula(String("(1-g)*a+g*b"), [String("g"), String("a"), String("b")], [share, _at(s, r, near), _at(s, r, far)])


def _median_ends(call: RuleCall, mut s: RuleStatement, r: _Held, upper: Bool) raises -> Int:
    """Hettmansperger and Sheather's interval: each end between two sorted values, by a share made of the binomial law of n fair draws."""
    var n = _extent(s, r.x)
    var rows = s.p.dim(r.x, 0)
    var alpha = call.real("alpha", 0.05)
    alpha = min(alpha, 1.0 - alpha)
    var ends = s.p.reshape(_counting(s.p, n + 1), [1, n + 1])
    var names: List[String] = [String("n"), String("i")]
    var law = s.special(String("betainc"), [s.formula(String("where(lt(i,n),n-i,1)"), names, [r.n, ends]),
                                            s.formula(String("i+1+0*n"), names, [r.n, ends]), s.constant(0.5)])
    law = s.formula(String("where(lt(i,n),v,1)"), [String("n"), String("i"), String("v")], [r.n, ends, law])
    var below = s.hold(_spread(s.p, law, [rows, n + 1]))
    var few = s.p.compare(RULE_LT, below, s.p.number(below, Float32(0.5 * alpha)))
    var k = s.hold(_total(s, few))
    # the law's value at place i stands at i + 1, after a 0 for what is below every draw
    var table = _Held(s.p.pad(below, 1, 1, 0), -1, r.n)
    var level = s.constant(1.0 - alpha)
    var words: List[String] = [String("n"), String("k"), String("c")]
    var inner = s.p.sub(_at(s, table, s.formula(String("n-k+1"), words, [r.n, k, level])), _at(s, table, k))
    k = s.hold(s.p.sub(k, s.p.compare(RULE_LT, inner, s.p.number(inner, Float32(1.0 - alpha)))))
    var wide = s.p.sub(_at(s, table, s.formula(String("n-k+1"), words, [r.n, k, level])), _at(s, table, k))
    var tight = s.p.sub(_at(s, table, s.p.sub(r.n, k)), _at(s, table, s.p.add(k, s.p.number(k, Float32(1)))))
    var share = s.hold(s.formula(String("I=(w-c)/(w-t);(n-k)*I/(k+(n-2*k)*I)"),
                                 [String("n"), String("k"), String("c"), String("w"), String("t")], [r.n, k, level, wide, tight]))
    var one = s.p.number(k, Float32(1))
    var inside = s.p.sub(s.p.sub(r.n, k), one) if upper else k
    var outside = s.p.sub(r.n, k) if upper else s.p.sub(k, one)
    return s.formula(String("g*a+(1-g)*b"), [String("g"), String("a"), String("b")], [share, _at(s, r, inside), _at(s, r, outside)])


def _in_place(call: RuleCall, mut s: RuleStatement, parts: List[Int], rank: Int, default: Int, lead: Int) raises -> Int:
    """The (rows, 1) numbers `parts`, `lead` groups of one length, laid as the answer lays them: their own axes in the place of the
    reduced one."""
    var joined = s.p.join(parts, 1)
    var rows = s.p.dim(joined, 0)
    var many = len(parts) // lead
    var axes = _axes(call, rank, default)
    if len(axes) == rank or axes[0] != 0:
        return _known(s, s.p.reshape(joined, [rows, lead, many]))
    return _known(s, s.p.permute(joined, [1, 0]))


def _ordered(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    var own = String("a") if name == "mquantiles" else String("data")
    var a = s.arg(own)
    if a < 0:
        return -1
    var rank = s.p.rank(a)
    if rank < 1 or rank > 2:
        return -1
    var default = rank - 1 if name == "hdmedian" else -1
    var h = _array(call, s, own, default)
    if h.none():
        return -1
    if call.at("limit_low") >= 0:
        h = _with(s, h.x, s.p.mul(h.w, s.p.compare(RULE_GT, h.x, s.p.number(h.x, Float32(call.real("limit_low", 0.0))))))
    if call.at("limit_high") >= 0:
        h = _with(s, h.x, s.p.mul(h.w, s.p.compare(RULE_LT, h.x, s.p.number(h.x, Float32(call.real("limit_high", 0.0))))))
    var r = _sorted_rows(s, h)
    var parts = List[Int]()
    if name == "idealfourths" or name == "median_cihs":
        for k in range(2):  # small-loop(the lower number, then the upper)
            parts.append(_fourths(s, r, k == 1) if name == "idealfourths" else _median_ends(call, s, r, k == 1))
        return _in_place(call, s, parts, rank, default, 1)
    if name == "stde_median":
        parts.append(_median_error(s, r))
        return _in_place(call, s, parts, rank, default, 1)
    var probs: List[Float64] = [0.25, 0.5, 0.75]
    if name == "hdmedian":
        probs = [0.5]
    elif name == "scoreatpercentile":
        var per = 0.0
        if not stated_number(call, String("per"), per):
            return -1
        probs = [per / 100.0]
    elif call.at("prob") >= 0:
        if call.values[call.at("prob")].kind == SCHEMA_VALUE_NUMBERS:
            probs = call.values[call.at("prob")].numbers.copy()
        else:
            probs = [call.real("prob", 0.5)]  # (one number)
    if len(probs) == 0:
        return -1
    var squares = List[Int]()
    for k in range(len(probs)):  # small-loop(the probabilities)
        var p = probs[k]
        if name.startswith("hd"):
            if not (p > 0.0 and p < 1.0):
                return -1
            if name == "hdquantiles_sd":
                var error = _left_out(s, r, p)
                if error < 0:
                    return -1
                parts.append(error)
            else:
                var spread = -1
                parts.append(_davis(s, r, p, spread))
                squares.append(spread)
        elif name == "mjci":
            parts.append(_jarrett(s, r, p))
        elif name == "mquantiles_cimj":
            var alpha = call.real("alpha", 0.05)
            var z = s.special(String("ndtri"), [s.constant(1.0 - 0.5 * min(alpha, 1.0 - alpha))])
            var width = s.p.mul(z, _jarrett(s, r, p))
            var middle = _interpolated(s, r, p, 0.0, 0.0)
            parts.append(s.p.sub(middle, width) if call.output == 0 else s.p.add(middle, width))
        else:
            parts.append(_interpolated(s, r, p, call.real("alphap", 0.4), call.real("betap", 0.4)))
    var lead = 1
    if name.startswith("hd") and call.truth("var", False):
        lead = 2
        for k in range(len(squares)):  # small-loop(the probabilities)
            parts.append(squares[k])
    return _in_place(call, s, parts, rank, default, lead)


def _median_error(mut s: RuleStatement, r: _Held) raises -> Int:
    """McKean and Schrader's standard error of the median: two order statistics' distance over 2 z."""
    var place = s.formula(String("floor(0.5*(n+1)-0.5*z*sqrt(n)+0.5)"), [String("n"), String("z")], [r.n, s.constant(_Z995)])
    var low = _at(s, r, s.p.sub(place, s.p.number(place, Float32(1))))
    var high = _at(s, r, s.p.sub(r.n, place))
    return s.p.scale(s.p.sub(high, low), Float32(0.5 / _Z995))


def _two_medians(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """compare_medians_ms: the normal tail at the medians' distance over McKean and Schrader's error of it."""
    var middles = List[Int]()
    var errors = List[Int]()
    for k in range(2):  # small-loop(the two groups)
        var h = _array(call, s, String("group_1") if k == 0 else String("group_2"), -1)
        if h.none():
            return -1
        var r = _sorted_rows(s, h)
        middles.append(_median(s, r))
        errors.append(_median_error(s, r))
    var w = s.formula(String("-abs(a-b)/sqrt(u*u+v*v)"), [String("a"), String("b"), String("u"), String("v")],
                      [middles[0], middles[1], errors[0], errors[1]])
    return _known(s, s.special(String("ndtr"), [w]))


def _histogram(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """rsh: how many values stand in each window is constant between steps, so the estimate moves with the window's width alone, which
    the ideal fourths make."""
    if call.output != 0:
        return _still(call, s)
    var h = _array(call, s, String("data"), -1)
    if h.none():
        return -1
    var r = _sorted_rows(s, h)
    var width = s.p.line(s.p.sub(_fourths(s, r, True), _fourths(s, r, False)))
    var points = s.arg(String("points"))
    var mask = s.arg(String("points_mask")) if points >= 0 else s.arg(String("data_mask"))
    var answer = s.p.line(s.answer)
    if mask >= 0:
        s.loose = True  # (the estimate at a masked point is a NaN)
        answer = s.p.pick(s.p.line(mask), s.p.number(answer, Float32(0)), answer)
    var y = s.p.mul(answer, s.p.div(s.hold(width), width))
    return y if points < 0 else s.p.add(y, s.total(s.p.scale(points, Float32(0))))


def _slopes(mut s: RuleStatement, y: Int, w: Int, x: Int) raises -> _Held:
    """The slopes of every two of a line's values, later over earlier, as lines of n x n places: y and its weights w (lines, n), x (1 or
    lines, n). What is no pair of two values that count has the weight 0."""
    var n = _extent(s, y)
    var lines = s.p.dim(y, 0)
    var many = s.p.dim(x, 0)
    var dy = s.p.sub(s.p.reshape(y, [lines, n, 1]), s.p.reshape(y, [lines, 1, n]))
    var dx = s.p.sub(s.p.reshape(x, [many, n, 1]), s.p.reshape(x, [many, 1, n]))
    var both = s.p.mul(s.p.reshape(w, [lines, n, 1]), s.p.reshape(w, [lines, 1, n]))
    var below = s.p.mul(both, s.p.reshape(s.p.pattern(n, RULE_GT), [1, n, n]))
    below = s.p.mul(below, s.p.compare(RULE_NE, dx, s.p.number(dx, Float32(0))))  # (two equal x have no slope)
    var slopes = s.p.div(dy, s.p.pick(below, dx, s.p.number(dx, Float32(1))))
    return _with(s, s.p.reshape(slopes, [lines, n * n]), s.p.reshape(below, [lines, n * n]))


def _repeated_medians(mut s: RuleStatement, y: Int, w: Int, x: Int, crossing: Bool) raises -> Int:
    """Siegel's: the median, over the points, of the median of a point's slopes to every other one, or (`crossing`) of the values at 0 of
    the lines through both. y, w and x: (1, n)."""
    var n = _extent(s, y)
    var yi = s.p.reshape(y, [n, 1])
    var xi = s.p.reshape(x, [n, 1])
    var dx = s.p.sub(xi, x)
    var pairs = s.p.mul(s.p.mul(s.p.reshape(w, [n, 1]), w), s.p.compare(RULE_NE, dx, s.p.number(dx, Float32(0))))
    var over = s.p.sub(s.p.mul(xi, y), s.p.mul(yi, x)) if crossing else s.p.sub(yi, y)
    var each = s.p.div(over, s.p.pick(pairs, dx, s.p.number(dx, Float32(1))))
    var by_point = _median(s, _sorted_rows(s, _with(s, each, pairs)))
    var some = s.p.compare(RULE_GT, _total(s, pairs), s.p.number(by_point, Float32(0)))
    return _median(s, _sorted_rows(s, _with(s, s.p.reshape(by_point, [1, n]), s.p.reshape(some, [1, n]))))


def _median_slope(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """Theil's and Sen's line, or Siegel's, through the points neither of whose values is masked."""
    var given = s.arg(String("y"))
    if given < 0 or call.output > 1:
        return -1
    var n = s.p.shapes[given].count()
    if n < 2 or n > 2048:
        return -1
    var mask = s.arg(String("y_mask"))
    var y = _weighed(call, s, s.p.reshape(given, [1, n]), -1 if mask < 0 else s.p.reshape(mask, [1, n]), False)
    var w = y.w
    var beside = s.arg(String("x"))
    var x: Int
    if beside < 0:
        x = s.p.reshape(_counting(s.p, n), [1, n])
    else:
        if s.p.shapes[beside].count() != n:
            return -1
        var hidden = s.arg(String("x_mask"))
        var other = _weighed(call, s, s.p.reshape(beside, [1, n]), -1 if hidden < 0 else s.p.reshape(hidden, [1, n]), False)
        x = other.x
        w = s.p.mul(w, other.w)
    var siegel = call.name.endswith("siegelslopes")
    var how = call.text("method", String("hierarchical") if siegel else String("separate"))
    if siegel and how == "separate" and call.output == 1:
        return _known(s, _repeated_medians(s, y.x, w, x, True))
    var slope = _repeated_medians(s, y.x, w, x, False) if siegel else _median(s, _sorted_rows(s, _slopes(s, y.x, w, x)))
    if call.output == 0:
        return _known(s, slope)
    if siegel or how == "joint":
        return _known(s, _median(s, _sorted_rows(s, _with(s, s.p.sub(y.x, s.p.mul(slope, x)), w))))
    var middle_y = _median(s, _sorted_rows(s, _with(s, y.x, w)))
    var middle_x = _median(s, _sorted_rows(s, _with(s, x, w)))
    return _known(s, s.p.sub(middle_y, s.p.mul(slope, middle_x)))


def _seasons(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """sen_seasonal_slopes: a season a column."""
    var given = s.arg(String("x"))
    if given < 0 or s.p.rank(given) != 2 or call.output > 1:
        return -1
    var n = s.p.dim(given, 0)
    var m = s.p.dim(given, 1)
    if n < 2 or n > 2048:
        return -1
    var mask = s.arg(String("x_mask"))
    var x = _weighed(call, s, s.p.transpose(given), -1 if mask < 0 else s.p.transpose(s.p.reshape(mask, [n, m])), False)
    var slopes = _slopes(s, x.x, x.w, s.p.reshape(_counting(s.p, n), [1, n]))
    if call.output == 1:
        slopes = _with(s, s.p.reshape(slopes.x, [1, m * n * n]), s.p.reshape(slopes.w, [1, m * n * n]))
    return _known(s, _median(s, _sorted_rows(s, slopes)))
