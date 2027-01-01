# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A POLICY WOULD HAVE EARNED, from rounds another one chose in, and the regret of choices: one function a launch (bandits/cells.mojo; the driver:
bandits/value.mojo). Of round i let r be the reward, A the arm taken, p the probability with which it was, pi the new policy's probabilities, h the
rewards a model expects of the arms, and o = min(pi_A / p, clip). Every estimator is V = sum y / sum c over the rounds, with
    inverse propensity scoring   y = o r                            c = 1       (D. Horvitz and D. Thompson, 1952)
    self-normalized              y = o r                            c = o       (A. Swaminathan and T. Joachims, 2015)
    direct method                y = sum_a pi_a h_a                 c = 1
    doubly robust                y = sum_a pi_a h_a + o (r - h_A)   c = 1       (M. Dudik, J. Langford and L. Li, 2011)
and the standard error sqrt(n / (n - 1) sum (y - c V)^2) / sum c: that of a mean, and for the self-normalized one the delta method's.

THE SUMS are in runs of BD_RUN rounds and then over the runs, in their order. No allocation, no state."""
from cholesky.trsm_cell import trsm_term_d64
from core.d64_words import D64, D64_NAN, D64_ONE, D64_ZERO, dadd, ddiv, dfma, dfrom_int, dgt, dmul, dneg, dsqrt, dsub
from optimize.quad_words import QuadArgs
from bandits.words import BD_RUN, BW, F_ARM, F_K, F_N, F_P0, F_PROP, F_REW, OPE_DM, OPE_DR, OPE_SNIPS, fw


@always_inline
def _ratio(w: BW, i: Int, arm: Int, pi: BW) -> D64:
    """pi_A / p, before the bound."""
    return ddiv(pi[unsafe_offset=arm], w[unsafe_offset=fw(w, F_PROP) + i])


@always_inline
def _bounded(w: BW, ratio: D64) -> D64:
    """The bound is the frame's first parameter, infinity where there is none."""
    return w[unsafe_offset=F_P0] if dgt(ratio, w[unsafe_offset=F_P0]) else ratio


@always_inline
def bd_term[KIND: Int](i: Int, a: QuadArgs, w: BW):
    """BC_TERM. Round i's y and c, to i2 + 2 i: the policy's probabilities at i0, the model's rewards at i1 (read by the direct method and the doubly
    robust one)."""
    var k = fw(w, F_K)
    var pi = w.unsafe_offset(a.i0 + i * k)
    var y = D64_ZERO
    var c = D64_ONE
    comptime if KIND == OPE_DM or KIND == OPE_DR:
        var h = w.unsafe_offset(a.i1 + i * k)
        for b in range(k):  # the arms
            y = dfma(pi[unsafe_offset=b], h[unsafe_offset=b], y)
    comptime if KIND != OPE_DM:
        var arm = fw(w, fw(w, F_ARM) + i)
        var o = _bounded(w, _ratio(w, i, arm, pi))
        var r = w[unsafe_offset=fw(w, F_REW) + i]
        comptime if KIND == OPE_DR:
            r = dsub(r, w[unsafe_offset=a.i1 + i * k + arm])
        y = dfma(o, r, y)
        comptime if KIND == OPE_SNIPS:
            c = o
    w[unsafe_offset=a.i2 + 2 * i] = y
    w[unsafe_offset=a.i2 + 2 * i + 1] = c


@always_inline
def bd_pairs(r: Int, a: QuadArgs, w: BW):
    """BC_PAIRS. The sums of run r of the pairs at i0, to i1 + r and i1 + i2 + r, i2 the runs."""
    var first = D64_ZERO
    var second = D64_ZERO
    for i in range(r * BD_RUN, min((r + 1) * BD_RUN, fw(w, F_N))):  # the run
        first = dadd(first, w[unsafe_offset=a.i0 + 2 * i])
        second = dadd(second, w[unsafe_offset=a.i0 + 2 * i + 1])
    w[unsafe_offset=a.i1 + r] = first
    w[unsafe_offset=a.i1 + a.i2 + r] = second


@always_inline
def bd_value(a: QuadArgs, w: BW):
    """BC_VALUE. V, to i1, of the two sums at i0; 0 / 0 is not a number: no round's arm is one the policy takes."""
    w[unsafe_offset=a.i1] = ddiv(w[unsafe_offset=a.i0], w[unsafe_offset=a.i0 + 1])


@always_inline
def bd_residual(r: Int, a: QuadArgs, w: BW):
    """BC_RESIDUAL. The sum of (y - c V)^2 over run r, to i1 + r; V at i2."""
    var total = D64_ZERO
    for i in range(r * BD_RUN, min((r + 1) * BD_RUN, fw(w, F_N))):  # the run
        var e = trsm_term_d64(w[unsafe_offset=a.i0 + 2 * i + 1], w[unsafe_offset=a.i2], w[unsafe_offset=a.i0 + 2 * i])
        total = dfma(e, e, total)
    w[unsafe_offset=a.i1 + r] = total


@always_inline
def bd_error(a: QuadArgs, w: BW):
    """BC_ERROR. The standard error, to i2, of the squares' sum at i0 and the sum of c at i1; not a number for one round."""
    var n = fw(w, F_N)
    if n < 2:
        w[unsafe_offset=a.i2] = D64_NAN
        return
    var spread = dmul(w[unsafe_offset=a.i0], ddiv(dfrom_int(n), dfrom_int(n - 1)))
    w[unsafe_offset=a.i2] = ddiv(dsqrt(spread), w[unsafe_offset=a.i1])


@always_inline
def bd_term_back[KIND: Int](i: Int, a: QuadArgs, w: BW):
    """BC_TERM_BACK. Of g at i3, the gradient in V (V at i4, the sum of c at i5), those in round i: in its reward, to i6 + i, in its propensity, to
    i7 + i, in the policy's probabilities, to i8 + i K, and in the model's rewards, to i9 + i K (i9 0: none). A ratio at its bound moves with neither."""
    var k = fw(w, F_K)
    var pi = w.unsafe_offset(a.i0 + i * k)
    var of_pi = w.unsafe_offset(a.i8 + i * k)
    var of_y = ddiv(w[unsafe_offset=a.i3], w[unsafe_offset=a.i5])
    for b in range(k):  # the arms
        comptime if KIND == OPE_DM or KIND == OPE_DR:
            of_pi[unsafe_offset=b] = dmul(of_y, w[unsafe_offset=a.i1 + i * k + b])
            w[unsafe_offset=a.i9 + i * k + b] = dmul(of_y, pi[unsafe_offset=b])
        else:
            of_pi[unsafe_offset=b] = D64_ZERO
            if a.i9 != 0:
                w[unsafe_offset=a.i9 + i * k + b] = D64_ZERO
    var of_r = D64_ZERO
    var of_p = D64_ZERO
    comptime if KIND != OPE_DM:
        var arm = fw(w, fw(w, F_ARM) + i)
        var ratio = _ratio(w, i, arm, pi)
        var o = _bounded(w, ratio)
        var r = w[unsafe_offset=fw(w, F_REW) + i]
        of_r = dmul(of_y, o)
        comptime if KIND == OPE_DR:
            r = dsub(r, w[unsafe_offset=a.i1 + i * k + arm])
            var at = a.i9 + i * k + arm
            w[unsafe_offset=at] = dsub(w[unsafe_offset=at], of_r)
        elif KIND == OPE_SNIPS:
            r = dsub(r, w[unsafe_offset=a.i4])  # (d V / d o = (r - V) / sum c)
        if not dgt(ratio, w[unsafe_offset=F_P0]):
            var of_o = ddiv(dmul(of_y, r), w[unsafe_offset=fw(w, F_PROP) + i])
            of_pi[unsafe_offset=arm] = dadd(of_pi[unsafe_offset=arm], of_o)
            of_p = dneg(dmul(of_o, ratio))
    w[unsafe_offset=a.i6 + i] = of_r
    w[unsafe_offset=a.i7 + i] = of_p


# ---------------------------------------------------------------- regret


@always_inline
def _best_mean(means: BW, k: Int) -> Int:
    """The arm of the largest mean, the first of equal ones."""
    var best = 0
    for b in range(1, k):  # the arms
        if dgt(means[unsafe_offset=b], means[unsafe_offset=best]):
            best = b
    return best


@always_inline
def bd_gap(i: Int, a: QuadArgs, w: BW):
    """BC_GAP. What round i's arm earns less than the best one in the mean, to i1 + i: the means at i0, a row a round (i2 1) or one row."""
    var k = fw(w, F_K)
    var means = w.unsafe_offset(a.i0 + (i * k if a.i2 == 1 else 0))
    var best = _best_mean(means, k)
    w[unsafe_offset=a.i1 + i] = dsub(means[unsafe_offset=best], means[unsafe_offset=fw(w, fw(w, F_ARM) + i)])


@always_inline
def _place(w: BW, a: QuadArgs, i: Int) -> Int:
    """Number i of the n at i0, or with i3 1 of them from the last one."""
    return a.i0 + (fw(w, F_N) - 1 - i if a.i3 == 1 else i)


@always_inline
def bd_runsum(r: Int, a: QuadArgs, w: BW):
    """BC_RUNSUM. The sum of run r of the numbers at i0 (i3 1: from the last one), to i1 + r."""
    var total = D64_ZERO
    for i in range(r * BD_RUN, min((r + 1) * BD_RUN, fw(w, F_N))):  # the run
        total = dadd(total, w[unsafe_offset=_place(w, a, i)])
    w[unsafe_offset=a.i1 + r] = total


@always_inline
def bd_before(r: Int, a: QuadArgs, w: BW):
    """BC_BEFORE. The sum of the r runs before run r, whose sums stand at i1, to i2 + r."""
    var total = D64_ZERO
    for b in range(r):  # the runs before
        total = dadd(total, w[unsafe_offset=a.i1 + b])
    w[unsafe_offset=a.i2 + r] = total


@always_inline
def bd_running(r: Int, a: QuadArgs, w: BW):
    """BC_RUNNING. The sums of the numbers at i0 up to and with each number of run r (i3 1: from the last one), to the numbers' places at i4: the sum of
    the runs before, at i2, and one pass over the run."""
    var total = w[unsafe_offset=a.i2 + r]
    for e in range(r * BD_RUN, min((r + 1) * BD_RUN, fw(w, F_N))):  # the run
        var at = _place(w, a, e)
        total = dadd(total, w[unsafe_offset=at])
        w[unsafe_offset=a.i4 + at - a.i0] = total


@always_inline
def bd_gap_back(u: Int, a: QuadArgs, w: BW):
    """BC_GAP_BACK. Of the gradients at i1 in the rounds' gaps that in mean u % K of round u // K, to i2 + u: + at the best arm, - at the one taken."""
    var k = fw(w, F_K)
    var i = u // k
    var b = u - i * k
    w[unsafe_offset=a.i2 + u] = _gap_share(w, a.i0 + i * k, i, b, k, w[unsafe_offset=a.i1 + i])


@always_inline
def _gap_share(w: BW, means: Int, i: Int, b: Int, k: Int, g: D64) -> D64:
    var total = D64_ZERO
    if _best_mean(w.unsafe_offset(means), k) == b:
        total = g
    if fw(w, fw(w, F_ARM) + i) == b:
        total = dsub(total, g)
    return total


@always_inline
def bd_gap_part(r: Int, a: QuadArgs, w: BW):
    """BC_GAP_PART. The same in the one row of means at i0, over run r of the rounds, of i3 runs, read once: arm b's part to i2 + b i3 + r."""
    var k = fw(w, F_K)
    var to = w.unsafe_offset(a.i2 + r)
    for b in range(k):  # the arms
        to[unsafe_offset=b * a.i3] = D64_ZERO
    var best = _best_mean(w.unsafe_offset(a.i0), k) * a.i3
    var arms = w.unsafe_offset(fw(w, F_ARM))
    for i in range(r * BD_RUN, min((r + 1) * BD_RUN, fw(w, F_N))):  # the run
        var g = w[unsafe_offset=a.i1 + i]
        var taken = fw(arms, i) * a.i3
        to[unsafe_offset=best] = dadd(to[unsafe_offset=best], g)
        to[unsafe_offset=taken] = dsub(to[unsafe_offset=taken], g)
