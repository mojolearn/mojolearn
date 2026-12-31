# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE BOOTSTRAP AND THE PERMUTATION TEST AS THEIR OWN FORMULAS (lane w1247, 2026-12-31; autograd/function_rule_state.mojo), over the named
statistics of autograd/function_rule_statistics.mojo. The places drawn stand still.

  bootstrap         HOW OFTEN EACH OBSERVATION WAS DRAWN is asked of the function itself: the draws are of places and depend on neither the
                    data nor the statistic, so the bootstrap of the columns of the identity with the statistic 'mean' answers, column by column,
                    each observation's count over the sample's size (two samples: of (I, 0) and (0, I) with 'diff_means'). A resample's
                    statistic is then a function of the counts and the data. From the distribution D: its deviation; its quantiles at a
                    and 1 - a ('percentile'), twice the estimate less those ('basic'), or at a_1 = Phi(z0 + (z0 + z) / (1 - A (z0 + z))) ('BCa'),
                    whose acceleration A = sum U^3 / (6 (sum U^2)^(3/2)), U the jackknife's values about their mean (over n each), moves with
                    the data too; z0 counts, and stands still
  permutation_test  the statistic of the data; the p-value and the counts of rearrangements have no gradient and are refused
  monte_carlo_test  the same (lane w1287: from metricsfn/rules_samples_last.mojo, so that one unit answers whichever way it is given)

REFUSED in words: samples of more than one axis and bootstrap_result (bootstrap), 'pearson' of samples drawn apart.

CARE: once per node, output and set of shapes; a table of counts holds a value a resample and observation, refused above 16 million.
State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_NE
from autograd.function_rule_state import RuleStatement, stated_checked
from autograd.function_rule_statistics import counted_statistic, named_statistic
from autograd.function_rule_steps import _counting, _formula
from autograd.rule_text import rule_value_text as _value_text

comptime RESAMPLED_RULE = 21116
comptime _MOST_PAIRS = 16777216


def fn_resampled_find(name: String) -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    return RESAMPLED_RULE if name == "stats.bootstrap" or name == "stats.permutation_test" or name == "stats.monte_carlo_test" else -1


def fn_resampled_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula (module note); -1: no rule for these arguments."""
    var samples = s.items(String("data"))
    var what = call.text("statistic", String(""))
    var share = call.real("q_or_prop", 0.5)
    if call.name != "stats.bootstrap":
        if call.output != 0 or len(samples) == 0:
            return -1
        var less = 1 if call.name == "stats.permutation_test" else 0  # (monte_carlo_test's 'var' and 'std' divide by n)
        if less == 1 and what != "diff_means" and what != "pearson":
            samples = [samples[0]]  # (a statistic of the first sample)
        var lines = List[Int]()
        for k in range(len(samples)):  # small-loop(one sample or two)
            var rank = s.p.rank(samples[k])
            var axis = call.whole("axis", 0)
            axis = axis + rank if axis < 0 else axis
            if rank < 1 or axis < 0 or axis >= rank:
                return -1
            var order = List[Int]()
            for j in range(rank):  # small-loop(the array's axes)
                if j != axis:
                    order.append(j)
            order.append(axis)
            lines.append(s.p.permute(samples[k], order))
        var made = named_statistic(s, what, lines, share, less)
        if made >= 0:
            stated_checked(s, made, s.answer)
        return made
    return _bootstrap(call, s, samples, what, share)


def _drawn_counts(call: RuleCall, mut s: RuleStatement, sizes: List[Int], drawn: Int) raises -> List[Int]:
    """By sample, the (R, n) counts of its observations in each resample (module note); one table for a pair."""
    var two = len(sizes) == 2
    var paired = two and call.truth("paired", False)
    var columns = sizes[0] + (sizes[1] if two and not paired else 0)
    var args = List[Int]()
    for k in range(len(sizes)):  # small-loop(one sample or two)
        var unit = s.p.pattern(sizes[k], RULE_EQ)
        if paired and k == 1:
            unit = s.p.full([sizes[1], sizes[1]], Float32(0))
        elif two and not paired:
            unit = s.p.pad(unit, 1, 0 if k == 0 else sizes[0], sizes[1] if k == 0 else 0)
        args.append(unit)
    var words = String("\"data\": [{\"@input\": 0}")
    if two:
        words += ", {\"@input\": 1}"
    words += "], \"method\": \"percentile\", \"axis\": 0, \"statistic\": "
    words += String("\"diff_means\"") if two else String("\"mean\"")
    var kept: List[String] = [String("n_resamples"), String("paired"), String("rng"), String("random_state"), String("r_first")]
    for k in range(len(call.keys)):  # small-loop(the call's named values)
        if call.keys[k] in kept:
            var fine = True
            words += String(", \"") + call.keys[k] + "\": " + _value_text(call.values[k], fine)
    var called = s.p.call(call.name, args, words, [columns, 2])
    var shares = s.p.output(called, 1, [columns, drawn])
    var counts = List[Int]()
    var start = 0
    for k in range(1 if paired else len(sizes)):  # small-loop(as above)
        var own = s.p.transpose(s.p.narrow(shares, 0, start, sizes[k]))
        var whole = _formula(s.p, String("floor(n*x+0.5)"), [String("n"), String("x")],
                             [s.constant(Float64(sizes[k] if k == 0 else -sizes[k])), own], List[String]())[0]
        counts.append(s.hold(whole))
        start += sizes[k]
    return counts^


def _bootstrap(call: RuleCall, mut s: RuleStatement, samples: List[Int], what: String, share: Float64) raises -> Int:
    var two = len(samples) == 2
    var drawn = call.whole("n_resamples", 9999)
    if len(samples) < 1 or len(samples) > 2 or call.output > 4 or s.arg(String("bootstrap_result")) >= 0 or drawn < 2:
        return -1
    var sizes = List[Int]()
    for k in range(len(samples)):  # small-loop(one sample or two)
        if s.p.rank(samples[k]) != 1:
            return -1
        sizes.append(s.p.dim(samples[k], 0))
    if call.output == 3:
        var estimate = named_statistic(s, what, samples, share, 1)
        if estimate >= 0:
            stated_checked(s, estimate, s.answer)
        return estimate
    var paired = two and call.truth("paired", False)
    var all = sizes[0] + (sizes[1] if two else 0)
    if drawn * all > _MOST_PAIRS or all * all > _MOST_PAIRS or (what == "pearson" and not paired):
        return -1
    var counts = _drawn_counts(call, s, sizes, drawn)
    if paired and what != "pearson":
        counts.append(counts[0])
    var values = counted_statistic(s, what, samples, counts, share)
    if values < 0:
        return -1
    var line = s.p.reshape(values, [1, drawn])
    if call.output == 1:
        stated_checked(s, line, s.answer)
        return line
    if call.output == 2:
        var made = named_statistic(s, String("std"), [line], 0.0, 1)
        stated_checked(s, made, s.answer)
        return made
    var ordered = s.sorted(line)
    if call.output == 4:
        stated_checked(s, ordered, s.answer)
        return ordered
    return _interval(call, s, samples, sizes, what, share, line, ordered, drawn, paired)


def _interval(call: RuleCall, mut s: RuleStatement, samples: List[Int], sizes: List[Int], what: String, share: Float64, line: Int,
              ordered: Int, drawn: Int, paired: Bool) raises -> Int:
    var how = call.text("method", String("BCa")).lower()
    var estimate = named_statistic(s, what, samples, share, 1)
    if estimate < 0 or (how != "percentile" and how != "basic" and how != "bca"):
        return -1
    var turn = -1
    var middle = -1
    if how == "bca":
        middle = bca_middle(s, line, estimate, drawn)
        # the jackknife: each observation (each pair) left out in its turn
        var lefts = List[Int]()
        for k in range(1 if paired else len(sizes)):  # small-loop(one sample or two)
            var n = sizes[k]
            var tables = List[Int]()
            for j in range(1 if what == "pearson" else len(sizes)):  # small-loop(as above)
                tables.append(s.p.pattern(n, RULE_NE) if j == k or paired else s.p.full([n, sizes[j]], Float32(1)))
            lefts.append(s.p.reshape(counted_statistic(s, what, samples, tables, share), [n]))
        turn = bca_turn(s, lefts)
    return interval_ends(call, s, estimate, ordered, drawn, how, middle, turn)


def bca_middle(mut s: RuleStatement, line: Int, estimate: Int, drawn: Int) raises -> Int:
    """z0, held: the share of the distribution `line` (1, drawn) below the estimate, half of what equals it, as a normal quantile."""
    var below = _formula(s.p, String("0.5*(lt(d,t)+le(d,t))"), [String("d"), String("t")],
                         [line, s.p.reshape(estimate, [1, 1])], List[String]())[0]
    return s.hold(_formula(s.p, String("ndtri(p/n)"), [String("p"), String("n")],
                           [s.p.reshape(s.p.sum(below, [1]), [1]), s.constant(Float64(drawn))], List[String]())[0])


def bca_turn(mut s: RuleStatement, lefts: List[Int]) raises -> Int:
    """The acceleration of the jackknives `lefts`, a line of the statistic a sample, each observation left out in its turn."""
    var cubes = -1
    var squares = -1
    for k in range(len(lefts)):  # small-loop(the samples)
        var n = s.p.dim(lefts[k], 0)
        var apart = s.p.scale(s.p.sub(s.mean(lefts[k], [0]), lefts[k]), Float32(Float64(n - 1) / Float64(n)))
        var square = s.p.mul(apart, apart)
        var third = s.total(s.p.mul(square, apart))
        var second = s.total(square)
        cubes = third if cubes < 0 else s.p.add(cubes, third)
        squares = second if squares < 0 else s.p.add(squares, second)
    return s.formula(String("a/(6*b*sqrt(b))"), [String("a"), String("b")], [cubes, squares])


def interval_ends(call: RuleCall, mut s: RuleStatement, estimate: Int, ordered: Int, drawn: Int, how: String, middle: Int, turn: Int) raises -> Int:
    """The two ends of the interval `how` (a method's word in lower case) from the ordered distribution: of 'bca', `middle` is z0 and `turn`
    the acceleration. The statistic is whatever formed the distribution, a named one or a saved program (optimize/rules_resampled_program.mojo)."""
    var side = call.text("alternative", String("two-sided"))
    var tail = (1.0 - call.real("confidence_level", 0.95)) * (0.5 if side == "two-sided" else 1.0)
    var ends = List[Int]()
    var places = _counting(s.p, drawn)
    var known = s.p.line(s.answer)
    s.loose = True  # (a one-sided interval's open end is infinite, and stands still)
    s.refuse(_formula(s.p, String("1-eq(r,r)"), [String("r")], [known], List[String]())[0], String("the interval is not a number"))
    for upper in range(2):  # small-loop(the two ends)
        var own = s.p.narrow(known, 0, upper, 1)
        if (upper == 0 and side == "less") or (upper == 1 and side == "greater"):
            ends.append(own)
            continue
        var level = 1.0 - tail if (upper == 1) != (how == "basic") else tail
        var at = s.constant(level)
        if how == "bca":
            at = s.formula(String("z=m+ndtri(a);ndtr(m+z/(1-t*z))"), [String("m"), String("a"), String("t")], [middle, at, turn])
        # numpy's linear quantile: between the values at floor(P) and the next
        var weights = s.formula(String("P=a*(n-1);L=floor(P);eq(r,L)*(1-P+L)+eq(r,L+1)*(P-L)"),
                                [String("a"), String("n"), String("r")], [at, s.constant(Float64(drawn)), places])
        var end = s.total(s.p.mul(weights, s.p.line(ordered)))
        if how == "basic":
            end = s.p.sub(s.p.scale(s.p.line(estimate), Float32(2)), end)
        stated_checked(s, end, own)
        ends.append(end)
    return s.p.join(ends, 0)
