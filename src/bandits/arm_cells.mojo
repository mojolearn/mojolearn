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
from core.special_d64 import sd_digamma
from optimize.quad_words import QuadArgs
from randstreams.stream import rs_beta_at, rs_gamma_consts, rs_gamma_parts, rs_normal_at, rs_stream, rs_uniform_at
from bandits.words import (
    BD_RUN, BK_BETA, BK_EXP3, BK_KL, BK_NORMAL, BK_SOFTMAX, BK_TUNED, BK_UCB1, BW, F_ADV, F_AN, F_AQ, F_ARM, F_AS, F_AW, F_HELD, F_K, F_LEN, F_N, F_P0, F_P1,
    F_P2, F_PROP, F_REW, F_ROUND, F_SEED, F_TOLD, F_WAIT, GF_GIVEN, GF_SHARE, fw,
)

comptime _QUARTER = UInt64(0x3FD0000000000000)
comptime _THOUSANDTH = UInt64(0x3F50624DD2F1A9FC)  # 0.001
comptime _LAST_TERM = UInt64(0x3C70000000000000)  # 2^-56: below it a term moves no digit of its sum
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
        var moved = D64_ZERO
        var sum = bd_held_sum(w, arm, moved)
        var first = dto_f32(dadd(w[unsafe_offset=F_P0], sum))
        var second = dto_f32(dadd(w[unsafe_offset=F_P1], dsub(n, sum)))
        var of_first = rs_gamma_consts(first)
        var of_second = rs_gamma_consts(second)
        var place = UInt64((fw(w, F_ROUND) + row) * k + arm)
        found = dfrom_f32(rs_beta_at(rs_stream(w[unsafe_offset=F_SEED], UInt64(0)), place, first, second, of_first[0], of_first[1], of_second[0],
                                     of_second[1]))
        if fw(w, F_HELD) != 0:
            # (the draw of the record held, moved with the sum along its level: `bd_held_sum`)
            var l = _beta_lean(w, place, first, second)
            found = dfma(_beta_slope(dfrom_f32(first), dfrom_f32(second), l), moved, found)
    elif KIND == BK_NORMAL:
        var precision = D64_ZERO
        var middle = bd_posterior(w, arm, precision)
        var z = bd_normal(w, UInt64((fw(w, F_ROUND) + row) * k + arm))
        found = dadd(middle, ddiv(z, dsqrt(precision)))
    w[unsafe_offset=a.i0 + u] = found


@always_inline
def bd_held_sum(w: BW, arm: Int, mut moved: D64) -> D64:
    """The sum of the arm's rewards that a Beta draw is made by, and how far the record's own lies from it: 0 but in a call that moves the record by a little
    (bandits/along.mojo). The stream draws by float32 shapes and by acceptance, so the draw of a sum moved a little is another draw: the one of the
    record held is made, and goes along its level with the sum (`_beta_slope`)."""
    var sum = w[unsafe_offset=fw(w, F_AS) + arm]
    var held = fw(w, F_HELD)
    if held == 0:
        moved = D64_ZERO
        return sum
    var own = w[unsafe_offset=fw(w, F_AS) - F_LEN + held + arm]
    moved = dsub(sum, own)
    return own


@always_inline
def _beta_lean(w: BW, place: UInt64, first: Float32, second: Float32) -> D64:
    """log((1 - X) / X) of the Beta draw `place` with these shapes, from its two gamma draws: log Gb - log Ga."""
    var of_first = rs_gamma_consts(first)
    var of_second = rs_gamma_consts(second)
    var stream = rs_stream(w[unsafe_offset=F_SEED], UInt64(0))
    var one = rs_gamma_parts(stream, place << 1, first, of_first[0], of_first[1])
    var other = rs_gamma_parts(stream, (place << 1) | 1, second, of_second[0], of_second[1])
    return dsub(dadd(dlog(dfrom_f32(other[0])), dfrom_f32(other[1])), dadd(dlog(dfrom_f32(one[0])), dfrom_f32(one[1])))


@always_inline
def bd_posterior(w: BW, arm: Int, mut precision: D64) -> D64:
    """The mean M / P of what GaussianTS believes of an arm's mean reward, and its precision P (module note)."""
    var prior = w[unsafe_offset=F_P1]
    var noise = w[unsafe_offset=F_P2]
    precision = dadd(ddiv(D64_ONE, prior), ddiv(w[unsafe_offset=fw(w, F_AN) + arm], noise))
    return ddiv(dadd(ddiv(w[unsafe_offset=F_P0], prior), ddiv(w[unsafe_offset=fw(w, F_AS) + arm], noise)), precision)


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
def bd_tally(r: Int, a: QuadArgs, w: BW):
    """BC_TALLY. Of run r of the rounds, of i1 runs, read once: how many took each arm, their rewards' sum and that of their squares, to i0 + arm i1 + r,
    and K i1 and 2 K i1 places behind."""
    var k = fw(w, F_K)
    var counts = w.unsafe_offset(a.i0 + r)
    var sums = counts.unsafe_offset(k * a.i1)
    var squares = sums.unsafe_offset(k * a.i1)
    for arm in range(k):  # the arms
        counts[unsafe_offset=arm * a.i1] = D64_ZERO
        sums[unsafe_offset=arm * a.i1] = D64_ZERO
        squares[unsafe_offset=arm * a.i1] = D64_ZERO
    var arms = w.unsafe_offset(fw(w, F_ARM))
    var rewards = w.unsafe_offset(fw(w, F_REW))
    for i in range(r * BD_RUN, min((r + 1) * BD_RUN, fw(w, F_N))):  # the run
        var at = fw(arms, i) * a.i1
        var v = rewards[unsafe_offset=i]
        counts[unsafe_offset=at] = dadd(counts[unsafe_offset=at], D64_ONE)
        sums[unsafe_offset=at] = dadd(sums[unsafe_offset=at], v)
        squares[unsafe_offset=at] = dfma(v, v, squares[unsafe_offset=at])


@always_inline
def bd_usual(a: QuadArgs, w: BW):
    """BC_USUAL. R, the mean reward of every round told so far, to i0: what the gradient policy counts a reward from; 0 before the first round and where
    its baseline is off. And what the batch earned above it, sum (r - R), to i0 + 1, of the batch's rounds of each arm at i1 and their rewards' sums
    at i2."""
    var n = D64_ZERO
    var total = D64_ZERO
    var k = fw(w, F_K)
    var counts = w.unsafe_offset(fw(w, F_AN))
    var sums = w.unsafe_offset(fw(w, F_AS))
    for arm in range(k):  # the arms
        n = dadd(n, counts[unsafe_offset=arm])
        total = dadd(total, sums[unsafe_offset=arm])
    var usual = ddiv(total, n) if dgt(n, D64_ZERO) and deq(w[unsafe_offset=F_P1], D64_ONE) else D64_ZERO
    var above = D64_ZERO
    for arm in range(k):
        above = dadd(above, _above(w, usual, a.i1 + arm, a.i2 + arm))
    w[unsafe_offset=a.i0] = usual
    w[unsafe_offset=a.i0 + 1] = above


@always_inline
def _above(w: BW, usual: D64, count: Int, sum: Int) -> D64:
    """What an arm's rounds of the batch earned above R each: their sum less R times their count."""
    return dfma(dneg(usual), w[unsafe_offset=count], w[unsafe_offset=sum])


@always_inline
def bd_lean(m: Int, a: QuadArgs, w: BW):
    """BC_LEAN. The gradient policy's preference m, at i0 + m, moved by the batch: alpha (the sum over the arm's own rounds of r - R, less p_m times that
    over all of them). p at i3; the rest as BC_USUAL has it (i4: its two numbers)."""
    var own = _above(w, w[unsafe_offset=a.i4], a.i1 + m, a.i2 + m)
    var moved = dfma(dneg(w[unsafe_offset=a.i3 + m]), w[unsafe_offset=a.i4 + 1], own)
    w[unsafe_offset=a.i0 + m] = dfma(w[unsafe_offset=F_P0], moved, w[unsafe_offset=a.i0 + m])


@always_inline
def bd_taken_odds(w: BW, i: Int, arm: Int, odds: Int, rows: Int) -> D64:
    """The probability with which round i's arm was taken: its own propensity, or the arm's in its row of the `rows` rows of probabilities at `odds`."""
    var chances = fw(w, F_PROP)
    return w[unsafe_offset=chances + i] if chances != 0 else w[unsafe_offset=odds + (i * fw(w, F_K) if rows > 1 else 0) + arm]


@always_inline
def _told[FORM: Int](i: Int, arm: Int, a: QuadArgs, w: BW) -> D64:
    """What round i adds to the weights it counts for, before eta."""
    comptime if FORM == GF_GIVEN:
        return w[unsafe_offset=a.i4 + i]
    else:
        var v = w[unsafe_offset=fw(w, F_REW) + i]
        var p = bd_taken_odds(w, i, arm, a.i2, a.i3)
        comptime if FORM == GF_SHARE:
            return ddiv(v, p)
        else:
            p = dadd(p, w[unsafe_offset=F_P0])
            return dneg(ddiv(dsub(D64_ONE, v), p))


@always_inline
def bd_gain[FORM: Int](r: Int, a: QuadArgs, w: BW):
    """BC_GAIN. What run r of the rounds, of i1 runs, adds to the logarithm of each arm's weight, to i0 + arm i1 + r, the rounds read once: eta r / p, or
    GF_IMPLICIT -eta (1 - r) / (p + gamma); p by the i3 rows of probabilities at i2 (`bd_taken_odds`). GF_GIVEN: the sums of the rounds' numbers at
    i4 as they are."""
    var k = fw(w, F_K)
    var to = w.unsafe_offset(a.i0 + r)
    for arm in range(k):  # the arms
        to[unsafe_offset=arm * a.i1] = D64_ZERO
    var arms = w.unsafe_offset(fw(w, F_ARM))
    for i in range(r * BD_RUN, min((r + 1) * BD_RUN, fw(w, F_N))):  # the run
        var arm = fw(arms, i)
        to[unsafe_offset=arm * a.i1] = dadd(to[unsafe_offset=arm * a.i1], _told[FORM](i, arm, a, w))
    comptime if FORM != GF_GIVEN:
        for arm in range(k):
            to[unsafe_offset=arm * a.i1] = dmul(w[unsafe_offset=F_P1], to[unsafe_offset=arm * a.i1])


@always_inline
def bd_advise[FORM: Int](u: Int, a: QuadArgs, w: BW):
    """BC_ADVISE. The same of weight u // i1, one of i5 experts', and run u % i1, to i0 + u: each round counts by the expert's advice of the arm taken, so
    every expert reads every round."""
    var m = u // a.i1
    var r = u - m * a.i1
    var k = fw(w, F_K)
    var arms = w.unsafe_offset(fw(w, F_ARM))
    var advice = w.unsafe_offset(fw(w, F_ADV) + m * k)
    var total = D64_ZERO
    for i in range(r * BD_RUN, min((r + 1) * BD_RUN, fw(w, F_N))):  # the run
        var arm = fw(arms, i)
        var share = advice[unsafe_offset=i * a.i5 * k + arm]
        total = dfma(share, _told[FORM](i, arm, a, w), total)
    comptime if FORM != GF_GIVEN:
        total = dmul(w[unsafe_offset=F_P1], total)
    w[unsafe_offset=a.i0 + u] = total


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
    rewards. Each is added to the number at i6 + m (i6 0: to 0)."""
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
        w[unsafe_offset=a.i3 + m] = dadd(w[unsafe_offset=a.i6 + m], g) if a.i6 != 0 else g


@always_inline
def bd_arm_back[KIND: Int](arm: Int, a: QuadArgs, w: BW):
    """BC_ARM_BACK. Of g at i0 + arm, the gradient in the number the arm is judged by (BC_SCORE's KIND), that in the record, whose first place is i1 and
    which holds 0 before: in the sum of its rewards, of UCB1-Tuned in that of their squares too, and of a policy with weights in the logarithm. An arm
    without a round has the number it has whatever its sums are. KL-UCB: n kl(m, q) is held, so dq / dm = log(q (1 - m) / (m (1 - q))) q (1 - q) / (q - m),
    which has no bound as m falls to 0, and is 0 at q = 1. A normal draw: the sum moves the posterior's middle alone."""
    var g = w[unsafe_offset=a.i0 + arm]
    var apart = a.i1 - F_LEN  # (the record itself stands at F_LEN)
    comptime if KIND == BK_EXP3:
        w[unsafe_offset=fw(w, F_AW) + apart + arm] = g
    else:
        var n = w[unsafe_offset=fw(w, F_AN) + arm]
        if not dgt(n, D64_ZERO) or deq(g, D64_ZERO):
            return
        var slope = ddiv(D64_ONE, n)
        comptime if KIND == BK_TUNED or KIND == BK_KL:
            var mean = bd_mean(w, arm)
            var per = ddiv(dlog(dfrom_int(fw(w, F_TOLD))), n)
            comptime if KIND == BK_TUNED:
                var spread = dsub(ddiv(w[unsafe_offset=fw(w, F_AQ) + arm], n), dmul(mean, mean))
                var bound = dadd(dmax(spread, D64_ZERO), dsqrt(dmul(D64_TWO, per)))
                if dgt(spread, D64_ZERO) and dlt(bound, _QUARTER):
                    var in_bound = dmul(dmul(D64_HALF, w[unsafe_offset=F_P0]), dsqrt(ddiv(per, bound)))
                    w[unsafe_offset=fw(w, F_AQ) + apart + arm] = dmul(g, ddiv(in_bound, n))
                    slope = ddiv(dsub(D64_ONE, dmul(dmul(D64_TWO, mean), in_bound)), n)
            else:
                var q = _kl_bound(mean, dmul(w[unsafe_offset=F_P0], per))
                if not dlt(q, D64_ONE):
                    slope = D64_ZERO
                elif not dgt(mean, D64_ZERO) and dgt(q, mean):
                    slope = D64_INF
                elif dgt(q, mean):
                    var rest = dsub(D64_ONE, q)
                    var odds = ddiv(dmul(q, dsub(D64_ONE, mean)), dmul(mean, rest))
                    slope = ddiv(ddiv(dmul(dlog(odds), dmul(q, rest)), dsub(q, mean)), n)
        elif KIND == BK_SOFTMAX:
            slope = ddiv(slope, w[unsafe_offset=F_P0])
        elif KIND == BK_NORMAL:
            # (1 / noise) / (1 / prior + n / noise)
            slope = ddiv(D64_ONE, dadd(ddiv(w[unsafe_offset=F_P2], w[unsafe_offset=F_P1]), n))
        w[unsafe_offset=fw(w, F_AS) + apart + arm] = dmul(g, slope)


@always_inline
def _beta_slope(a: D64, b: D64, l: D64) -> D64:
    """The slope of a Beta(a, b) draw X in s, the shapes being a + s and b - s, with the LEVEL of the draw held: F(X(s); a + s, b - s) = u for the one
    u, so dX / ds = -(dF / ds) / f at the draw (implicit reparameterization: M. Figurnov, S. Mohamed and A. Mnih, 2018). `l` is log((1 - X) / X).

    The mathematics. F / (X (1 - X) f) = sum_k t_k, t_0 = 1 / a, t_(k+1) = t_k X (a + b + k) / (a + k + 1) (the series of the incomplete beta function).
    a + b does not move with s, and d log(X^a (1 - X)^b / B(a, b)) / ds = logit X - psi(a) + psi(b), d log t_k / ds = psi(a) - psi(a + k + 1); so

        dX / ds = X (1 - X) sum_k t_k (psi(a + k + 1) - psi(b) - logit X).

    At a = b = 1 it is the entropy -X log X - (1 - X) log(1 - X). With X and 1 - X, a and b exchanged the sum is another one of the same value: the
    one in the number that is at most 1/2 is taken, whose terms end by falling as fast as 2^-k, after about 9 sqrt(min(a, b)) of them. Below that
    number's middle every bracket is above 0 and nothing cancels; above it the sum loses the digits of the tail's probability beyond the draw (at
    1e-8 eight of sixteen), and the draw is one of this law."""
    var turned = dlt(l, D64_ZERO)  # X above 1/2: the sum in 1 - X
    var own = b if turned else a
    var other = a if turned else b
    var e = dexp(dneg(dabs(l)))  # the odds of the side's number: at most 1
    var beside = dadd(D64_ONE, e)
    var side = ddiv(e, beside)
    var down = dadd(own, D64_ONE)
    var up = dadd(own, other)
    var bend = dadd(dsub(sd_digamma(down), sd_digamma(other)), dabs(l))
    var term = ddiv(D64_ONE, own)
    var weight = term
    var total = dmul(term, bend)
    while dgt(term, dmul(_LAST_TERM, weight)):  # the terms
        var each = ddiv(D64_ONE, down)
        term = dmul(term, dmul(dmul(up, each), side))
        bend = dadd(bend, each)
        weight = dadd(weight, term)
        total = dfma(term, bend, total)
        down = dadd(down, D64_ONE)
        up = dadd(up, D64_ONE)
    return dmul(ddiv(side, beside), total)


@always_inline
def bd_beta_back(arm: Int, a: QuadArgs, w: BW):
    """BC_BETA_BACK. Of the gradients at i0 in a Thompson sampler's Beta draws, (i2 rounds, K), that in the sum of the arm's rewards, into the record
    whose first place is i1 and which holds 0 before: `_beta_slope` of the draw of the shapes a + S and b + n - S, made again from its two gamma
    draws (BC_SCORE's), with l = log Gb - log Ga. The count n is a count, and has none.

    Why not the slope of the accepted attempt: the stream draws a gamma by acceptance and rejection, and which attempt it accepts steps with the
    shape, so the attempt's own slope leaves out the steps and its mean is not the slope of a mean. The level's has the mean d E g(X) / dS for every
    smooth g."""
    var k = fw(w, F_K)
    var moved = D64_ZERO
    var sum = bd_held_sum(w, arm, moved)
    var first = dto_f32(dadd(w[unsafe_offset=F_P0], sum))
    var second = dto_f32(dadd(w[unsafe_offset=F_P1], dsub(w[unsafe_offset=fw(w, F_AN) + arm], sum)))
    var a_shape = dfrom_f32(first)
    var b_shape = dfrom_f32(second)
    var total = D64_ZERO
    for row in range(a.i2):  # the rounds
        var g = w[unsafe_offset=a.i0 + row * k + arm]
        if deq(g, D64_ZERO):
            continue
        var place = UInt64((fw(w, F_ROUND) + row) * k + arm)
        var l = _beta_lean(w, place, first, second)
        var slope = _beta_slope(a_shape, b_shape, l)
        if fw(w, F_HELD) != 0:
            # (the slope of the record moved: its shapes, and the draw along its level; logit X moves by X' / (X (1 - X)))
            var e = dexp(dneg(dabs(l)))
            var beside = dadd(D64_ONE, e)
            l = dfma(dneg(ddiv(dmul(slope, dmul(beside, beside)), e)), moved, l)
            slope = _beta_slope(dadd(a_shape, moved), dsub(b_shape, moved), l)
        total = dfma(g, slope, total)
    w[unsafe_offset=fw(w, F_AS) + a.i1 - F_LEN + arm] = total


@always_inline
def bd_advice_back(u: Int, a: QuadArgs, w: BW):
    """BC_ADVICE_BACK. Of the gradients in the arms' probabilities that in number u of the experts' advice, (rounds, i2 experts, K), to i1 + u: the
    expert's share at i0 times the gradient in the arm's probability, less gamma's part of it (i4 1). The gradients: a table at i3, or (i5 1) one a round
    at i3, in the arm taken."""
    var k = fw(w, F_K)
    var row = u // k
    var arm = u - row * k
    var i = row // a.i2
    var g: D64
    if a.i5 == 1:
        g = w[unsafe_offset=a.i3 + i] if fw(w, fw(w, F_ARM) + i) == arm else D64_ZERO
    else:
        g = w[unsafe_offset=a.i3 + i * k + arm]
    if a.i4 == 1:
        g = dmul(g, dsub(D64_ONE, w[unsafe_offset=F_P0]))
    w[unsafe_offset=a.i1 + u] = dmul(w[unsafe_offset=a.i0 + row - i * a.i2], g)


# ---------------------------------------------------------------- the gradients of what rounds teach


@always_inline
def bd_weight_told(w: BW, i: Int, arm: Int, weights: Int, experts: Int) -> D64:
    """Of the gradients at `weights` in the logarithms of the weights what reaches the number round i adds to them: that of the arm taken, or the
    experts' by their advice of it."""
    if experts == 0:
        return w[unsafe_offset=weights + arm]
    var k = fw(w, F_K)
    var advice = w.unsafe_offset(fw(w, F_ADV) + i * experts * k + arm)
    var g = D64_ZERO
    for e in range(experts):  # the experts
        g = dfma(advice[unsafe_offset=e * k], w[unsafe_offset=weights + e], g)
    return g


@always_inline
def _odds_slope[FORM: Int](w: BW, i: Int, arm: Int, a: QuadArgs) -> D64:
    """The slope of eta r / p, or of -eta (1 - r) / (p + gamma), in p."""
    var v = w[unsafe_offset=fw(w, F_REW) + i]
    var p = bd_taken_odds(w, i, arm, a.i2, a.i3)
    var over: D64
    comptime if FORM == GF_SHARE:
        over = dneg(v)
    else:
        over = dsub(D64_ONE, v)
        p = dadd(p, w[unsafe_offset=F_P0])
    var slope = ddiv(ddiv(over, p), p)
    return dmul(w[unsafe_offset=F_P1], slope)


@always_inline
def bd_odds_back[FORM: Int](i: Int, a: QuadArgs, w: BW):
    """BC_ODDS_BACK. Of the gradients at i0 in the logarithms of the weights that in the probability with which round i's arm was taken, to i1 + i; the
    probabilities as BC_GAIN has them, i4 experts (0: the weights are the arms')."""
    var arm = fw(w, fw(w, F_ARM) + i)
    w[unsafe_offset=a.i1 + i] = dmul(_odds_slope[FORM](w, i, arm, a), bd_weight_told(w, i, arm, a.i0, a.i4))


@always_inline
def bd_told_back[FORM: Int](u: Int, a: QuadArgs, w: BW):
    """BC_TOLD_BACK. Of the gradients at i0 in the logarithms of i4 experts' weights those in what expert u % i4 advised in round u // i4, K numbers to
    i1 + u K, 0 but for the arm taken: by what the round adds to the expert's weight, and, where the round brought no propensity, by the probability
    (its gradient at i5 + round, the experts' shares at i6; i7 1: less gamma's part)."""
    var k = fw(w, F_K)
    var i = u // a.i4
    var e = u - i * a.i4
    var arm = fw(w, fw(w, F_ARM) + i)
    var to = w.unsafe_offset(a.i1 + u * k)
    for b in range(k):  # the arms
        to[unsafe_offset=b] = D64_ZERO
    var g = dmul(dmul(w[unsafe_offset=F_P1], _told[FORM](i, arm, a, w)), w[unsafe_offset=a.i0 + e])
    if fw(w, F_PROP) == 0:
        var by_odds = dmul(w[unsafe_offset=a.i5 + i], w[unsafe_offset=a.i6 + e])
        if a.i7 == 1:
            by_odds = dmul(by_odds, dsub(D64_ONE, w[unsafe_offset=F_P0]))
        g = dadd(g, by_odds)
    to[unsafe_offset=arm] = g


@always_inline
def bd_lean_back(a: QuadArgs, w: BW):
    """BC_LEAN_BACK. Of the gradients at i0 in the gradient policy's preferences those in its probabilities, to i5 + m: -alpha g_m sum (r - R); and that
    in R, -alpha sum_m g_m (the batch's rounds of m less p_m times all of them), over the rounds told before, added to the K gradients in the sums of
    the rewards at i6. The batch's counts at i1 and sums at i2, p at i3, BC_USUAL's numbers at i4."""
    var k = fw(w, F_K)
    var alpha = dneg(w[unsafe_offset=F_P0])
    var counts = w.unsafe_offset(fw(w, F_AN))
    var rounds = D64_ZERO
    for m in range(k):  # the arms
        rounds = dadd(rounds, counts[unsafe_offset=m])
    var batch = dfrom_int(fw(w, F_N))
    var in_usual = D64_ZERO
    for m in range(k):
        var g = dmul(alpha, w[unsafe_offset=a.i0 + m])
        w[unsafe_offset=a.i5 + m] = dmul(g, w[unsafe_offset=a.i4 + 1])
        in_usual = dfma(g, dfma(dneg(w[unsafe_offset=a.i3 + m]), batch, w[unsafe_offset=a.i1 + m]), in_usual)
    if dgt(rounds, D64_ZERO) and deq(w[unsafe_offset=F_P1], D64_ONE):
        var each = ddiv(in_usual, rounds)
        for m in range(k):
            w[unsafe_offset=a.i6 + m] = dadd(w[unsafe_offset=a.i6 + m], each)
