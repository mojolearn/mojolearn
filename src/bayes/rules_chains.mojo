# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DIAGNOSTICS OF CHAINS OF DRAWS AS THEIR OWN FORMULAS (lane w1106g, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4;
beside the functions since lane w1110d, answered by bayes/rule_rows_bayes.mojo), over autograd/function_rule_state.mojo.

  bayes.rhat, ess, mcse, summary          the variances between and within chains; Geyer's sums of the autocorrelations, which lags they
                                          take held. The methods made of ranks or of indicators are constant between two orders

THE CHECK: where a formula does not give the function's own answer to 0.002 of its size, the backward is refused in words.
A pair table holds at most 67,108,864 numbers.

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GE, RULE_LE
from autograd.function_rule_parts import RECORDS_FIRST
from autograd.function_rule_rows import _least, _running
from autograd.function_rule_state import RuleStatement, stated_checked
from autograd.function_rule_steps import _counting, _index, _spread

comptime CHAINS_FIRST = RECORDS_FIRST

comptime _MOST_VALUES = 67108864
comptime _FAR = 1e30


def chains_find(name: String) -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    return CHAINS_FIRST if name == "bayes.rhat" or name == "bayes.ess" or name == "bayes.mcse" or name == "bayes.summary" else -1


def chains_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if chains_find(name) < 0:
        return String("")
    return String(". Its rule serves the methods 'split' and 'identity' of rhat, 'mean', 'sd' and 'identity' of ess, 'mean' and 'sd' of "
                  + "mcse, and summary's mean, sd and their two errors; the others are made of ranks or of indicators of a quantile")


def _split_halves(mut s: RuleStatement, x: Int) raises -> Int:
    """(k, 2 m, n / 2): the first halves of the chains, then the last ones."""
    var n = s.p.dim(x, 2)
    var half = n // 2
    return s.p.join([s.p.narrow(x, 2, 0, half), s.p.narrow(x, 2, n - half, half)], 1)


def _variance(mut s: RuleStatement, x: Int, axis: Int) raises -> Int:
    """The variance (ddof 1) along `axis`."""
    var apart = s.p.sub(x, s.mean(x, [axis]))
    return s.p.scale(s.p.sum(s.p.mul(apart, apart), [axis]), Float32(1.0 / Float64(s.p.dim(x, axis) - 1)))


def _reduction(mut s: RuleStatement, x: Int) raises -> Int:
    """(k, 1): sqrt((B / W + n - 1) / n) of the chains x (k, m, n)."""
    var k = s.p.dim(x, 0)
    var n = s.p.dim(x, 2)
    var within = s.p.reshape(s.mean(_variance(s, x, 2), [1]), [k, 1])
    var between = s.p.reshape(_variance(s, s.mean(x, [2]), 1), [k, 1])
    return s.formula(String("sqrt((n*b/w+n-1)/n)"), [String("b"), String("w"), String("n")], [between, within, s.constant(Float64(n))])


def _effective(mut s: RuleStatement, x: Int, relative: Bool) raises -> Int:
    """(k, 1): the effective size of the chains x (k, m, n) (bayes/diagnostics.mojo `ess_of`): the autocorrelations' pairs up to the
    first that is not above 0, each at most the one before it; which pairs those are is held. -1: too many lags."""
    var k = s.p.dim(x, 0)
    var m = s.p.dim(x, 1)
    var n = s.p.dim(x, 2)
    if n < 4:
        return -1
    var last = (n - 3) // 2  # the last pair the walk may read
    var lags = 2 * last + 2
    if k * m * n * lags > _MOST_VALUES:
        return -1
    var apart = s.p.reshape(s.p.sub(x, s.mean(x, [2])), [k * m, n])
    var by_draw = s.p.transpose(apart)  # (n, k m)
    var place = s.formula(String("where(lt(i+t,n),i+t,0)"), [String("i"), String("t"), String("n")],
                          [s.p.reshape(_counting(s.p, n), [n, 1]), s.p.reshape(_counting(s.p, lags), [1, lags]), s.constant(Float64(n))])
    var inside = s.formula(String("lt(i+t,n)"), [String("i"), String("t"), String("n")],
                           [s.p.reshape(_counting(s.p, n), [n, 1]), s.p.reshape(_counting(s.p, lags), [1, lags]), s.constant(Float64(n))])
    var later = _index(s.p, by_draw, [s.p.line(place)], [n * lags])
    var products = s.p.mul(s.p.reshape(later, [n, lags, k * m]), s.p.reshape(by_draw, [n, 1, k * m]))
    products = s.p.mul(products, s.p.reshape(inside, [n, lags, 1]))
    var sums = s.p.scale(s.p.sum(products, [0]), Float32(1.0 / Float64(n)))  # (1, lags, k m)
    var by_lag = s.p.scale(s.p.sum(s.p.reshape(sums, [lags, k, m]), [2]), Float32(1.0 / Float64(m)))  # (lags, k, 1)
    var together = s.p.transpose(s.p.reshape(by_lag, [lags, k]))  # (k, lags)
    var first = s.p.scale(s.p.narrow(together, 1, 0, 1), Float32(Float64(n) / Float64(n - 1)))
    var whole = s.p.scale(first, Float32(Float64(n - 1) / Float64(n)))
    if m > 1:
        whole = s.p.add(whole, s.p.reshape(_variance(s, s.mean(x, [2]), 1), [k, 1]))
    var rho = s.formula(String("1-(w-a)/v"), [String("w"), String("a"), String("v")], [first, together, whole])
    # (the lag 0 is 1 by definition)
    var unit = s.hold(s.p.pad(s.p.full([1, 1], Float32(1)), 1, 0, lags - 1))
    rho = s.p.add(s.p.mul(rho, s.p.sub(s.p.number(unit, Float32(1)), unit)), unit)
    var pairs = s.p.reshape(rho, [k, last + 1, 2])
    var even = s.p.reshape(s.p.narrow(pairs, 2, 0, 1), [k, last + 1])
    var joined = s.p.reshape(s.p.sum(pairs, [2]), [k, last + 1])
    var stops = s.hold(s.p.compare(RULE_LE, joined, s.p.number(joined, Float32(0))))
    var stopped = _running(s, stops, 1, True)  # (the stops before each pair)
    var reads = s.hold(s.p.compare(RULE_EQ, stopped, s.p.number(stopped, Float32(0))))
    var full = s.p.full([k, 1], Float32(0))
    var next_reads = full
    if last > 0:
        next_reads = s.p.join([s.p.narrow(reads, 1, 1, last), full], 1)
    var whole_pairs = s.hold(next_reads)  # the pairs before the last one read
    var ends = s.hold(s.p.sub(reads, whole_pairs))
    # each pair at most the ones before it: the least up to it
    var wide = _spread(s.p, s.p.reshape(joined, [k, 1, last + 1]), [k, last + 1, last + 1])
    var earlier = s.p.reshape(s.p.pattern(last + 1, RULE_GE), [1, last + 1, last + 1])
    var least = s.p.reshape(_least(s, s.p.pick(earlier, wide, s.p.full([1, 1, 1], Float32(_FAR))), [2]), [k, last + 1])
    var taken = s.p.sum(s.p.mul(least, whole_pairs), [1])
    var extra = s.p.pick(s.hold(s.formula(String("where(gt(e,0),1,ge(p,0))"), [String("e"), String("p")], [even, joined])), even,
                         s.p.full([1, 1], Float32(0)))
    var tail = s.p.sum(s.p.mul(extra, ends), [1])
    var tau = s.formula(String("T=2*a+e-1; F=2.302585092994046/log(n); where(gt(T,F),T,F)"), [String("a"), String("e"), String("n")],
                        [taken, tail, s.constant(Float64(m * n))])
    var size = s.constant(1.0 if relative else Float64(m * n))
    return s.p.div(size, tau)


def chains_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    var data = s.arg(String("data"))
    if call.complex or data < 0 or s.p.rank(data) < 2:
        return -1
    var m = s.p.dim(data, 0)
    var n = s.p.dim(data, 1)
    var k = s.p.shapes[data].count() // (m * n)
    var x = s.p.permute(s.p.reshape(data, [m, n, k]), [2, 0, 1])  # (k, chains, draws)
    var all = s.p.reshape(x, [k, m * n])
    var middle = s.mean(all, [1])
    var spread = s.p.sqrt(_variance(s, all, 1))
    var made = -1
    if call.name == "bayes.rhat":
        var method = call.text("method", String("rank"))
        if call.output != 0 or m < 2 or (method != "split" and method != "identity"):
            return -1
        made = _reduction(s, _split_halves(s, x) if method == "split" else x)
    elif call.name == "bayes.ess":
        var method = call.text("method", String("bulk"))
        if call.output != 0 or (method != "mean" and method != "sd" and method != "identity"):
            return -1
        var relative = call.truth("relative", False)
        if method == "identity":
            made = _effective(s, x, relative)
        elif method == "mean":
            made = _effective(s, _split_halves(s, x), relative)
        else:
            made = _effective(s, _squared(s, x, middle), relative)
    else:
        var which = call.output
        if call.name == "bayes.mcse":
            var method = call.text("method", String("mean"))
            if call.output != 0 or (method != "mean" and method != "sd"):
                return -1
            which = 2 if method == "mean" else 3
        if which == 0:
            made = middle
        elif which == 1:
            made = spread
        elif which == 2:
            var size = _effective(s, _split_halves(s, x), False)
            if size < 0:
                return -1
            made = s.p.div(spread, s.p.sqrt(size))
        elif which == 3:
            var size = _effective(s, _squared(s, x, middle), False)
            if size < 0:
                return -1
            var apart = s.p.sub(all, middle)
            var squares = s.p.mul(apart, apart)
            made = s.formula(String("sqrt((q-e*e)/n/e/4)"), [String("q"), String("e"), String("n")],
                             [s.mean(s.p.mul(squares, squares), [1]), s.mean(squares, [1]), size])
        else:
            return -1
    if made < 0:
        return -1
    stated_checked(s, made, s.answer)
    return made


def _squared(mut s: RuleStatement, x: Int, middle: Int) raises -> Int:
    """The split chains of (x - mean)^2."""
    var apart = s.p.sub(x, s.p.reshape(middle, [s.p.dim(x, 0), 1, 1]))
    return _split_halves(s, s.p.mul(apart, apart))
