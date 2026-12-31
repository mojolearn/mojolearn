# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NAMED STATISTICS OF A SAMPLE, AS STEPS OF A STATEMENT (lane w1247, 2026-12-31; autograd/function_rule_state.mojo): the ones the
resampling functions take by name (stats.bootstrap, stats.permutation_test, stats.monte_carlo_test), of the sample itself
(`named_statistic`) and of a resample known by HOW OFTEN each observation was drawn (`counted_statistic`). A statistic that does not
read the observations' order is a function of those counts, so a resample's gradient needs no list of the places drawn. Two families
read them (metricsfn/rules_samples_last.mojo, resample/rules_resampled.mojo), so they are a leaf of the rule kit and in neither: this
module imports no family's rules. The sums along a last axis (`lines_*`) are the statistics' own steps, moved here unchanged from
metricsfn/rules_power_transform.mojo, which reads them here.

  mean, std, var, skew, kurtosis (0 for the normal law), min, max, quantile (linear), trimmed_mean   of one sample
  diff_means, pearson                                                                              of two

CARE: when a rule is bound. State: none. Unsafe memory operations: none."""
from autograd.function_rule_rows import _running
from autograd.function_rule_state import RuleStatement
from autograd.function_rule_steps import _counting, _formula, _index


def lines_end(s: RuleStatement, v: Int) -> List[Int]:
    """v's last axis, as the list a sum takes."""
    var one: List[Int] = [s.p.rank(v) - 1]
    return one^


def lines_total(mut s: RuleStatement, v: Int) raises -> Int:
    var last = lines_end(s, v)
    return s.p.sum(v, last)


def lines_centred(mut s: RuleStatement, v: Int) raises -> Int:
    var last = lines_end(s, v)
    var middle = s.mean(v, last)
    return s.p.sub(v, middle)


def lines_extent(s: RuleStatement, v: Int) -> Int:
    return s.p.dim(v, -1)


def _mean(mut s: RuleStatement, v: Int) raises -> Int:
    return s.mean(v, lines_end(s, v))


def _correlated(mut s: RuleStatement, xx: Int, xy: Int, yy: Int) raises -> Int:
    return s.formula(String("b/(sqrt(a)*sqrt(c))"), [String("a"), String("b"), String("c")], [xx, xy, yy])


def named_statistic(mut s: RuleStatement, what: String, lines: List[Int], share: Float64, less: Int) raises -> Int:
    """Statistic `what` along the last axis of `lines` (one sample, or two), kept with length 1; `share`: the quantile's
    probability or the part trimmed from each end; `less`: what the divisor of 'std' and 'var' is below the number of values.
    -1: not one of the names, or not that many samples."""
    var two = what == "diff_means" or what == "pearson"
    if len(lines) != (2 if two else 1):
        return -1
    var x = lines[0]
    var n = lines_extent(s, x)
    if what == "mean":
        return _mean(s, x)
    if what == "diff_means":
        return s.p.sub(_mean(s, x), _mean(s, lines[1]))
    if what == "max":
        return s.p.largest(x, lines_end(s, x))
    if what == "min":
        return s.p.scale(s.p.largest(s.p.scale(x, Float32(-1)), lines_end(s, x)), Float32(-1))
    if what == "quantile" or what == "trimmed_mean":
        var rows = s.p.reshape(x, [s.p.shapes[x].count() // n, n])
        var ordered = s.p.reshape(s.sorted(rows), s.p.dims(x))
        if what == "trimmed_mean":
            var cut = Int(share * Float64(n) + 1.0e-4)
            if n - 2 * cut < 1:
                return -1
            return _mean(s, s.p.narrow(ordered, -1, cut, n - 2 * cut))
        var place = share * Float64(n - 1)
        var low = min(max(Int(place), 0), n - 1)
        var high = min(low + 1, n - 1)
        var first = s.p.narrow(ordered, -1, low, 1)
        var second = s.p.narrow(ordered, -1, high, 1)
        return s.p.add(s.p.scale(first, Float32(1.0 - (place - Float64(low)))), s.p.scale(second, Float32(place - Float64(low))))
    var d = lines_centred(s, x)
    var square = s.p.mul(d, d)
    if what == "pearson":
        var e = lines_centred(s, lines[1])
        return _correlated(s, lines_total(s, square), lines_total(s, s.p.mul(d, e)), lines_total(s, s.p.mul(e, e)))
    if what == "std" or what == "var":
        if n <= less:
            return -1
        var spread = s.p.scale(lines_total(s, square), Float32(1.0 / Float64(n - less)))
        return spread if what == "var" else s.p.sqrt(spread)
    if what != "skew" and what != "kurtosis":
        return -1
    var second = _mean(s, square)
    var third = _mean(s, s.p.mul(square, d if what == "skew" else square))
    return s.formula(String("b/(a*sqrt(a))") if what == "skew" else String("b/(a*a)-3"), [String("a"), String("b")], [second, third])


def counted_statistic(mut s: RuleStatement, what: String, lines: List[Int], counts: List[Int], share: Float64) raises -> Int:
    """Statistic `what` of each of R resamples of `lines` (each of n values), an (R, 1) matrix: counts[k], (R, n) numbers no gradient
    passes, says how often each value of lines[k] is drawn; a pair's two samples have the first's. 'std' has the divisor of the
    resample's size less 1. -1 as `named_statistic`."""
    var two = what == "diff_means" or what == "pearson"
    if len(lines) != (2 if two else 1):
        return -1
    var means = List[Int]()
    var sizes = List[Int]()
    for k in range(len(lines)):  # small-loop(one sample or two)
        var own = counts[0 if what == "pearson" else k]
        sizes.append(s.p.sum(own, [1]))
        var total = s.p.matmul(own, s.p.reshape(lines[k], [lines_extent(s, lines[k]), 1]))
        means.append(s.p.div(total, sizes[k]))
    if what == "mean":
        return means[0]
    if what == "diff_means":
        return s.p.sub(means[0], means[1])
    var c = counts[0]
    var n = lines_extent(s, lines[0])
    var row = s.p.reshape(lines[0], [1, n])
    if what == "std" or what == "pearson":
        var d = s.p.sub(row, means[0])
        var square = s.p.sum(s.p.mul(c, s.p.mul(d, d)), [1])
        if what == "std":
            return s.formula(String("sqrt(a/(n-1))"), [String("a"), String("n")], [square, sizes[0]])
        var e = s.p.sub(s.p.reshape(lines[1], [1, n]), means[1])
        var both = s.p.sum(s.p.mul(c, s.p.mul(d, e)), [1])
        return _correlated(s, square, both, s.p.sum(s.p.mul(c, s.p.mul(e, e)), [1]))
    if what != "quantile" and what != "trimmed_mean":
        return -1
    # the sorted values, and how many of the resample's stand up to each
    var order = s.places(row, False)
    var ordered = s.p.reshape(s.picked(row, order), [n, 1])
    var columns = s.p.transpose(c)
    var drawn = s.p.transpose(_index(s.p, columns, [s.p.line(order)], [n]))
    var up_to = _running(s, drawn, 1, False)
    var before = s.p.sub(up_to, drawn)
    var taken: Int
    if what == "trimmed_mean":
        taken = _formula(s.p, String("t=floor(s*n+0.0001);a=where(gt(b,t),b,t);e=where(lt(u,n-t),u,n-t);where(gt(e,a),e-a,0)/(n-2*t)"),
                         [String("s"), String("n"), String("b"), String("u")], [s.constant(share), sizes[0], before, up_to],
                         List[String]())[0]
    else:
        # (the value at place p has at most p before it and more than p up to it)
        var text = String("P=s*(n-1);L=floor(P);H=where(lt(L+1,n),L+1,L);ge(L,b)*lt(L,u)*(1-P+L)+ge(H,b)*lt(H,u)*(P-L)")
        taken = _formula(s.p, text, [String("s"), String("n"), String("b"), String("u")],
                         [s.constant(share), sizes[0], before, up_to], List[String]())[0]
    return s.p.matmul(s.hold(taken), ordered)
