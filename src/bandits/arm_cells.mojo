# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ARMS' NUMBERS, one function a launch; a host task's turn and a device thread run the same ones (bandits/cells.mojo). With n the rounds an arm was
taken, S and Q the sums of its rewards and of their squares, m = S / n (0 before the first), t the rounds told and g = alpha:

  UCB1       m + g sqrt(2 ln t / n)                                       (P. Auer, N. Cesa-Bianchi and P. Fischer, 2002)
  tuned      m + g sqrt(min(1/4, Q / n - m^2 + sqrt(2 ln t / n)) ln t / n)
  kl         the largest q with n kl(m, q) <= g ln t, kl of two Bernoulli laws  (A. Garivier and O. Cappe, 2011)
  Beta       a draw of Beta(a + S, b + n - S)                             (W. R. Thompson, 1933)
  normal     a draw of N(M / P, 1 / P), P = 1 / v0 + n / v, M = m0 / v0 + S / v
  softmax    probabilities e^(m / tau) over their sum
  EXP3       p = (1 - gamma) w / sum w + gamma / K, and log w += eta r / p of the arm taken  (P. Auer and others, 2002)
  EXP3-IX    p = w / sum w, and log w -= eta (1 - r) / (p + gamma)        (G. Neu, 2015)
  EXP4       the same two over experts, p their advice's mean, an expert's gain its advice's probability of the arm taken times that of EXP3
  gradient   p = softmax(H), and H += alpha (r - R) (1 at the arm taken - p), R the mean reward before

THE DRAWS are randstreams/stream.mojo's, of stream 0 of the policy's seed: round t of a policy that draws an arm takes the uniforms 2 t (is it a round
of exploration) and 2 t + 1 (which arm); a Thompson sampler takes draw t K + a for arm a. So a round's choice is a function of the record, the seed and
the round's number: no device, batch or order of work has a part in it. No allocation, no state."""
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_NEG_INF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dexp, dfma, dfrom_f32, dfrom_int, dge, dgt, dle, dlog, dlt,
    dmax, dmin, dmul, dneg, dpow, dsqrt, dsub, dto_f32, dto_int, dfloor,
)
from optimize.quad_words import QuadArgs
from randstreams.stream import rs_beta_at, rs_gamma_consts, rs_normal_at, rs_stream, rs_uniform_at
from bandits.words import (
    BD_RUN, BK_BETA, BK_EXP3, BK_KL, BK_NORMAL, BK_SOFTMAX, BK_TUNED, BK_UCB1, BW, F_ADV, F_AN, F_AQ, F_ARM, F_AS, F_AW, F_K, F_N, F_P0, F_P1, F_P2, F_PROP, F_REW,
    F_ROUND, F_SEED, F_TOLD, F_WAIT, fw,
)

comptime _QUARTER = UInt64(0x3FD0000000000000)
comptime _THOUSANDTH = UInt64(0x3F50624DD2F1A9FC)  # 0.001
#: halvings of [m, 1]: past 53 the interval is of neighbouring numbers
comptime _HALVINGS = 60


@always_inline
def bd_mean(w: BW, a: Int) -> D64:
    """Arm a's mean reward; 0 before its first round."""
    var n = w[unsafe_offset=fw(w, F_AN) + a]
    return ddiv(w[unsafe_offset=fw(w, F_AS) + a], n) if dgt(n, D64_ZERO) else D64_ZERO


@always_inline
def _kl_part(p: D64, q: D64) -> D64:
    """p log(p / q), 0 at p = 0."""
    return dmul(p, dlog(ddiv(p, q))) if dgt(p, D64_ZERO) else D64_ZERO


@always_inline
def _kl_bound(mean: D64, limit: D64) -> D64:
    """The largest q in [mean, 1] with kl(mean, q) <= limit, by halving."""
    if not dlt(mean, D64_ONE):
        return D64_ONE
    var low = mean
    var high = D64_ONE
    var rest = dsub(D64_ONE, mean)
    for _ in range(_HALVINGS):  # (a fixed count: every column halves alike)
        var q = dmul(D64_HALF, dadd(low, high))
        var far = dadd(_kl_part(mean, q), _kl_part(rest, dsub(D64_ONE, q)))
        if dle(far, limit):
            low = q
        else:
            high = q
    return low


@always_inline
def bd_score[KIND: Int](u: Int, a: QuadArgs, w: BW):
    """BC_SCORE. What arm u % K is judged by in row u // K, to i0 + u (KIND: a policy without contexts; any other one: the mean). The rows are the rounds
    of a Thompson sampler; every other policy has one row."""
    var k = fw(w, F_K)
    var row = u // k
    var arm = u - row * k
    var n = w[unsafe_offset=fw(w, F_AN) + arm]
    var found = bd_mean(w, arm)
    comptime if KIND == BK_UCB1 or KIND == BK_TUNED or KIND == BK_KL:
        if dgt(n, D64_ZERO):
            var per = ddiv(dlog(dfrom_int(fw(w, F_TOLD))), n)
            var alpha = w[unsafe_offset=F_P0]
            comptime if KIND == BK_UCB1:
                found = dfma(alpha, dsqrt(dmul(D64_TWO, per)), found)
            elif KIND == BK_TUNED:
                var spread = dmax(dsub(ddiv(w[unsafe_offset=fw(w, F_AQ) + arm], n), dmul(found, found)), D64_ZERO)
                var bound = dmin(_QUARTER, dadd(spread, dsqrt(dmul(D64_TWO, per))))
                found = dfma(alpha, dsqrt(dmul(bound, per)), found)
            else:
                found = _kl_bound(found, dmul(alpha, per))
        else:
            found = D64_INF
    elif KIND == BK_SOFTMAX:
        found = ddiv(found, w[unsafe_offset=F_P0])
    elif KIND == BK_EXP3:  # (and the gradient policy: the logarithm of the arm's weight)
        found = w[unsafe_offset=fw(w, F_AW) + arm]
    elif KIND == BK_BETA:
        var sum = w[unsafe_offset=fw(w, F_AS) + arm]
        var first = dto_f32(dadd(w[unsafe_offset=F_P0], sum))
        var second = dto_f32(dadd(w[unsafe_offset=F_P1], dsub(n, sum)))
        var of_first = rs_gamma_consts(first)
        var of_second = rs_gamma_consts(second)
        var place = UInt64((fw(w, F_ROUND) + row) * k + arm)
        found = dfrom_f32(rs_beta_at(rs_stream(w[unsafe_offset=F_SEED], UInt64(0)), place, first, second, of_first[0], of_first[1], of_second[0],
                                     of_second[1]))
    elif KIND == BK_NORMAL:
        var prior = w[unsafe_offset=F_P1]
        var noise = w[unsafe_offset=F_P2]
        var precision = dadd(ddiv(D64_ONE, prior), ddiv(n, noise))
        var middle = ddiv(dadd(ddiv(w[unsafe_offset=F_P0], prior), ddiv(w[unsafe_offset=fw(w, F_AS) + arm], noise)), precision)
        var z = bd_normal(w, UInt64((fw(w, F_ROUND) + row) * k + arm))
        found = dadd(middle, ddiv(z, dsqrt(precision)))
    w[unsafe_offset=a.i0 + u] = found


@always_inline
def bd_normal(w: BW, place: UInt64) -> D64:
    """The standard normal draw `place` of the policy's stream."""
    return dfrom_f32(rs_normal_at(rs_stream(w[unsafe_offset=F_SEED], UInt64(0)), place, Float32(0), Float32(1)))


@always_inline
def _uniform(w: BW, place: Int) -> D64:
    return dfrom_f32(rs_uniform_at(rs_stream(w[unsafe_offset=F_SEED], UInt64(0)), UInt64(place), Float32(0), Float32(1)))


# ---------------------------------------------------------------- probabilities


@always_inline
def bd_weigh(r: Int, a: QuadArgs, w: BW):
    """BC_WEIGH. The softmax of the i2 numbers at i0 + r i2, each over i3 (a float64 word's place; 0: as they are), to i1 + r i2."""
    var src = w.unsafe_offset(a.i0 + r * a.i2)
    var to = w.unsafe_offset(a.i1 + r * a.i2)
    var over = w[unsafe_offset=a.i3] if a.i3 != 0 else D64_ONE
    var most = D64_NEG_INF
    for m in range(a.i2):  # the arms, or the experts
        most = dmax(most, src[unsafe_offset=m])
    var total = D64_ZERO
    for m in range(a.i2):
        var e = dexp(ddiv(dsub(src[unsafe_offset=m], most), over))
        to[unsafe_offset=m] = e
        total = dadd(total, e)
    for m in range(a.i2):
        to[unsafe_offset=m] = ddiv(to[unsafe_offset=m], total)


@always_inline
def bd_mix(u: Int, a: QuadArgs, w: BW):
    """BC_MIX. The probability of arm u % K in row u // K, to i1 + u: of the weights at i0 (the arms', or of i2 experts, whose advice of the row
    counts), and, i3 being 1, a share gamma of it even over the arms."""
    var k = fw(w, F_K)
    var p: D64
    if a.i2 > 0:
        var row = u // k
        var arm = u - row * k
        var advice = w.unsafe_offset(fw(w, F_ADV) + row * a.i2 * k + arm)
        p = D64_ZERO
        for e in range(a.i2):  # the experts
            p = dfma(w[unsafe_offset=a.i0 + e], advice[unsafe_offset=e * k], p)
    else:
        p = w[unsafe_offset=a.i0 + u % k]
    if a.i3 == 1:
        var gamma = w[unsafe_offset=F_P0]
        p = dfma(dsub(D64_ONE, gamma), p, ddiv(gamma, dfrom_int(k)))
    w[unsafe_offset=a.i1 + u] = p


@always_inline
def _rate(w: BW, round: Int) -> D64:
    """The share of exploration of a round: epsilon decay^t."""
    return dmul(w[unsafe_offset=F_P0], dpow(w[unsafe_offset=F_P2], dfrom_int(round)))


@always_inline
def bd_spike[EXPLORES: Bool](u: Int, a: QuadArgs, w: BW):
    """BC_SPIKE. The probability of arm u % K in row u // K, to i1 + u, where the arm at i0 + row is the best one: all of it, or (EXPLORES) all but the
    round's share of exploration, which is even over the arms."""
    var k = fw(w, F_K)
    var row = u // k
    var best = fw(w, a.i0 + row) == u - row * k
    var p = D64_ONE if best else D64_ZERO
    comptime if EXPLORES:
        var rate = _rate(w, fw(w, F_ROUND) + row)
        var even = ddiv(rate, dfrom_int(k))
        p = dadd(even, dsub(D64_ONE, rate)) if best else even
    w[unsafe_offset=a.i1 + u] = p


# ---------------------------------------------------------------- the choice


@always_inline
def bd_largest(i: Int, a: QuadArgs, w: BW):
    """BC_LARGEST. The arm of the largest number in round i's row of the i1 rows at i0 (the one row where i1 is 1), the first of equal ones, to i2 + i.
    i3 being 1, arms that were never taken come first, in their order: the rounds that wait for an answer take one after another of them. Its
    probability, 1, to i4 + i (i4 0: not asked)."""
    var k = fw(w, F_K)
    if a.i4 != 0:
        w[unsafe_offset=a.i4 + i] = D64_ONE
    if a.i3 == 1:
        var counts = w.unsafe_offset(fw(w, F_AN))
        var never = 0
        for arm in range(k):  # the arms
            if not dgt(counts[unsafe_offset=arm], D64_ZERO):
                never += 1
        if never > 0:
            var turn = (fw(w, F_WAIT) + i) % never
            for arm in range(k):
                if not dgt(counts[unsafe_offset=arm], D64_ZERO):
                    if turn == 0:
                        w[unsafe_offset=a.i2 + i] = UInt64(arm)
                        return
                    turn -= 1
    var row = w.unsafe_offset(a.i0 + (i * k if a.i1 > 1 else 0))
    var best = 0
    for arm in range(1, k):
        if dgt(row[unsafe_offset=arm], row[unsafe_offset=best]):
            best = arm
    w[unsafe_offset=a.i2 + i] = UInt64(best)


@always_inline
def bd_explore(i: Int, a: QuadArgs, w: BW):
    """BC_EXPLORE. Round i's arm in the place of the best one at i0 + i: that one, or in a round of exploration any, each as likely. Its probability to
    i1 + i."""
    var k = fw(w, F_K)
    var round = fw(w, F_ROUND) + i
    var best = fw(w, a.i0 + i)
    var arm = best
    var rate = _rate(w, round)
    if dlt(_uniform(w, 2 * round), rate):
        arm = min(dto_int(dfloor(dmul(_uniform(w, 2 * round + 1), dfrom_int(k)))), k - 1)
    var even = ddiv(rate, dfrom_int(k))
    w[unsafe_offset=a.i0 + i] = UInt64(arm)
    w[unsafe_offset=a.i1 + i] = dadd(even, dsub(D64_ONE, rate)) if arm == best else even


@always_inline
def bd_draw(i: Int, a: QuadArgs, w: BW):
    """BC_DRAW. Round i's arm, to i2 + i, drawn from the probabilities in its row of the i1 rows at i0: the first arm whose running sum is above the
    round's uniform. Its probability to i3 + i."""
    var k = fw(w, F_K)
    var row = w.unsafe_offset(a.i0 + (i * k if a.i1 > 1 else 0))
    var u = _uniform(w, 2 * (fw(w, F_ROUND) + i) + 1)
    var running = D64_ZERO
    var arm = k - 1
    for b in range(k):  # the arms
        running = dadd(running, row[unsafe_offset=b])
        if dlt(u, running):
            arm = b
            break
    w[unsafe_offset=a.i2 + i] = UInt64(arm)
    w[unsafe_offset=a.i3 + i] = row[unsafe_offset=arm]


@always_inline
def bd_means(arm: Int, a: QuadArgs, w: BW):
    """BC_MEANS. Arm `arm`'s mean reward, to i0 + arm."""
    w[unsafe_offset=a.i0 + arm] = bd_mean(w, arm)


@always_inline
def bd_top(a: QuadArgs, w: BW):
    """BC_TOP. The arm with the largest mean reward of those that were taken, the first of equal ones, its mean and its rounds, to i0; -1 where none
    was."""
    var counts = w.unsafe_offset(fw(w, F_AN))
    var best = -1
    var top = D64_ZERO
    for arm in range(fw(w, F_K)):  # the arms
        if not dgt(counts[unsafe_offset=arm], D64_ZERO):
            continue
        var mean = bd_mean(w, arm)
        if best < 0 or dgt(mean, top):
            best = arm
            top = mean
    w[unsafe_offset=a.i0] = dfrom_int(best)
    w[unsafe_offset=a.i0 + 1] = top
    w[unsafe_offset=a.i0 + 2] = counts[unsafe_offset=best] if best >= 0 else D64_ZERO


# ---------------------------------------------------------------- what rounds teach


@always_inline
def bd_wrong(r: Int, a: QuadArgs, w: BW):
    """BC_WRONG. Of run r of the rounds, of i1 runs: how many arms are none of the policy's, rewards not finite or (i2 being 1) outside [0, 1], and
    propensities outside (0, 1], to i0 + r, i0 + i1 + r and i0 + 2 i1 + r."""
    var n = fw(w, F_N)
    var k = UInt64(fw(w, F_K))
    var arms = w.unsafe_offset(fw(w, F_ARM))
    var rewards = fw(w, F_REW)
    var chances = fw(w, F_PROP)
    var of_arms = 0
    var of_rewards = 0
    var of_chances = 0
    for i in range(r * BD_RUN, min((r + 1) * BD_RUN, n)):  # the run
        if arms[unsafe_offset=i] >= k:
            of_arms += 1
        if rewards != 0:
            var v = w[unsafe_offset=rewards + i]
            var fine = dlt(v, D64_INF) and dgt(v, D64_NEG_INF)
            if a.i2 == 1:
                fine = dge(v, D64_ZERO) and dle(v, D64_ONE)
            if not fine:
                of_rewards += 1
        if chances != 0:
            var p = w[unsafe_offset=chances + i]
            if not (dgt(p, D64_ZERO) and dle(p, D64_ONE)):
                of_chances += 1
    w[unsafe_offset=a.i0 + r] = dfrom_int(of_arms)
    w[unsafe_offset=a.i0 + a.i1 + r] = dfrom_int(of_rewards)
    w[unsafe_offset=a.i0 + 2 * a.i1 + r] = dfrom_int(of_chances)


@always_inline
def bd_unsure(r: Int, a: QuadArgs, w: BW):
    """BC_UNSURE. How many of run r of the i2 vectors of K numbers at i1 are no probabilities, all at least 0 with the sum 1 to a thousandth, to
    i0 + r."""
    var k = fw(w, F_K)
    var bad = 0
    for v in range(r * BD_RUN, min((r + 1) * BD_RUN, a.i2)):  # the run
        var total = D64_ZERO
        var fine = True
        for arm in range(k):  # the arms
            var p = w[unsafe_offset=a.i1 + v * k + arm]
            fine = fine and dge(p, D64_ZERO)
            total = dadd(total, p)
        if not (fine and dlt(dabs(dsub(total, D64_ONE)), _THOUSANDTH)):
            bad += 1
    w[unsafe_offset=a.i0 + r] = dfrom_int(bad)


@always_inline
def bd_fold(j: Int, a: QuadArgs, w: BW):
    """BC_FOLD. The sum of the i2 numbers at i1 + j i2, in their order, after the one at i3 + j (i3 0: 0), to i0 + j."""
    var total = w[unsafe_offset=a.i3 + j] if a.i3 != 0 else D64_ZERO
    for r in range(a.i2):  # the runs
        total = dadd(total, w[unsafe_offset=a.i1 + j * a.i2 + r])
    w[unsafe_offset=a.i0 + j] = total


@always_inline
def bd_tally(u: Int, a: QuadArgs, w: BW):
    """BC_TALLY. Of run u % i1 of the rounds: how many took arm u // i1, their rewards' sum and that of their squares, to i0 + u, and K i1 and 2 K i1
    places behind."""
    var arm = u // a.i1
    var r = u - arm * a.i1
    var arms = w.unsafe_offset(fw(w, F_ARM))
    var rewards = w.unsafe_offset(fw(w, F_REW))
    var count = 0
    var sum = D64_ZERO
    var squares = D64_ZERO
    for i in range(r * BD_RUN, min((r + 1) * BD_RUN, fw(w, F_N))):  # the run
        if fw(arms, i) != arm:
            continue
        var v = rewards[unsafe_offset=i]
        count += 1
        sum = dadd(sum, v)
        squares = dfma(v, v, squares)
    var apart = fw(w, F_K) * a.i1
    w[unsafe_offset=a.i0 + u] = dfrom_int(count)
    w[unsafe_offset=a.i0 + apart + u] = sum
    w[unsafe_offset=a.i0 + 2 * apart + u] = squares


@always_inline
def bd_usual(a: QuadArgs, w: BW):
    """BC_USUAL. The mean reward of every round told so far, to i0: what the gradient policy counts a reward from; 0 before the first round and where
    its baseline is off."""
    var n = D64_ZERO
    var total = D64_ZERO
    var counts = w.unsafe_offset(fw(w, F_AN))
    var sums = w.unsafe_offset(fw(w, F_AS))
    for arm in range(fw(w, F_K)):  # the arms
        n = dadd(n, counts[unsafe_offset=arm])
        total = dadd(total, sums[unsafe_offset=arm])
    w[unsafe_offset=a.i0] = ddiv(total, n) if dgt(n, D64_ZERO) and deq(w[unsafe_offset=F_P1], D64_ONE) else D64_ZERO


@always_inline
def bd_gain[FORM: Int](u: Int, a: QuadArgs, w: BW):
    """BC_GAIN. What run u % i1 of the rounds adds to the logarithm of weight u // i1, to i0 + u: FORM 0 eta r / p, 1 -eta (1 - r) / (p + gamma),
    2 alpha (r - R) (1 or 0 - p of the weight itself), R at i4. p: the round's own propensity, or its arm's in its row of the i3 rows of probabilities at
    i2. The gain of one of i5 experts counts by its advice of the arm taken."""
    var m = u // a.i1
    var r = u - m * a.i1
    var k = fw(w, F_K)
    var arms = w.unsafe_offset(fw(w, F_ARM))
    var rewards = w.unsafe_offset(fw(w, F_REW))
    var chances = fw(w, F_PROP)
    var advice = fw(w, F_ADV)
    var experts = a.i5
    var rate = w[unsafe_offset=F_P1]
    comptime if FORM == 2:
        rate = w[unsafe_offset=F_P0]
    var total = D64_ZERO
    for i in range(r * BD_RUN, min((r + 1) * BD_RUN, fw(w, F_N))):  # the run
        var arm = fw(arms, i)
        comptime if FORM == 2:
            var own = D64_ONE if arm == m else D64_ZERO
            var over = dsub(rewards[unsafe_offset=i], w[unsafe_offset=a.i4])
            total = dfma(over, dsub(own, w[unsafe_offset=a.i2 + m]), total)
        else:
            var share: D64
            if advice != 0:
                share = w[unsafe_offset=advice + (i * experts + m) * k + arm]
            elif arm == m:
                share = D64_ONE
            else:
                continue
            var p = w[unsafe_offset=chances + i] if chances != 0 else w[unsafe_offset=a.i2 + (i * k if a.i3 > 1 else 0) + arm]
            var v = rewards[unsafe_offset=i]
            comptime if FORM == 0:
                total = dfma(share, ddiv(v, p), total)
            else:
                total = dfma(share, dneg(ddiv(dsub(D64_ONE, v), dadd(p, w[unsafe_offset=F_P0]))), total)
    w[unsafe_offset=a.i0 + u] = dmul(rate, total)


# ---------------------------------------------------------------- gradients


@always_inline
def bd_soft_back(u: Int, a: QuadArgs, w: BW):
    """BC_SOFT_BACK. Of g = the number at i1 + row, the gradient in the probability of the arm taken in row u // K, the softmax at i0 of scores over tau:
    its gradient in score u % K, g p (1 or 0 - p') / tau, to i2 + u."""
    var k = fw(w, F_K)
    var row = u // k
    var b = u - row * k
    var arm = fw(w, fw(w, F_ARM) + row)
    var p = w.unsafe_offset(a.i0 + row * k)
    var own = D64_ONE if arm == b else D64_ZERO
    var slope = ddiv(dmul(p[unsafe_offset=arm], dsub(own, p[unsafe_offset=b])), w[unsafe_offset=F_P0])
    w[unsafe_offset=a.i2 + u] = dmul(w[unsafe_offset=a.i1 + row], slope)


@always_inline
def bd_prob_part(u: Int, a: QuadArgs, w: BW):
    """BC_PROB_PART. Of the gradients in every round's probabilities at i0 what run u % i1 of the rounds sends to weight u // i1, to i2 + u: the arm's
    own, or for one of i3 experts the gradients times its advice."""
    var m = u // a.i1
    var r = u - m * a.i1
    var k = fw(w, F_K)
    var total = D64_ZERO
    for i in range(r * BD_RUN, min((r + 1) * BD_RUN, fw(w, F_N))):  # the run
        var g = w.unsafe_offset(a.i0 + i * k)
        if a.i3 == 0:
            total = dadd(total, g[unsafe_offset=m])
            continue
        var advice = w.unsafe_offset(fw(w, F_ADV) + (i * a.i3 + m) * k)
        for arm in range(k):  # the arms
            total = dfma(advice[unsafe_offset=arm], g[unsafe_offset=arm], total)
    w[unsafe_offset=a.i2 + u] = total


@always_inline
def bd_prob_back(a: QuadArgs, w: BW):
    """BC_PROB_BACK. Of the gradients at i0 in the i2 weights' shares at i1 the gradient in what the shares are the softmax of, to i3: share (own less
    the shares' mean of them), times 1 less gamma (i4 1), or (i5 1) over tau and the arm's rounds, which makes it the gradient in the sum of its
    rewards."""
    var mean = D64_ZERO
    for m in range(a.i2):  # the weights
        mean = dfma(w[unsafe_offset=a.i1 + m], w[unsafe_offset=a.i0 + m], mean)
    var setting = w[unsafe_offset=F_P0]
    var kept = dsub(D64_ONE, setting)
    var counts = w.unsafe_offset(fw(w, F_AN))
    for m in range(a.i2):
        var g = dmul(w[unsafe_offset=a.i1 + m], dsub(w[unsafe_offset=a.i0 + m], mean))
        if a.i4 == 1:
            g = dmul(g, kept)
        if a.i5 == 1:
            var n = counts[unsafe_offset=m]
            g = ddiv(g, dmul(setting, n)) if dgt(n, D64_ZERO) else D64_ZERO
        w[unsafe_offset=a.i3 + m] = g
