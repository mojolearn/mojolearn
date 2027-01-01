# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LINEAR AND LOGISTIC POLICIES' ARITHMETIC, one function a launch (bandits/cells.mojo; the drivers: bandits/decide.mojo, learn.mojo).

THE MODEL (L. Li, W. Chu, J. Langford and R. Schapire, 2010). The reward of arm a in a round with the context x (d numbers, the round's) and the arm's own
features z (s numbers, the round's and the arm's) has the mean x' theta_a + z' beta: theta_a the arm's, beta shared by the arms. With s = 0 it is the
disjoint model, with d = 0 one regression over the arms' features. A ridge lambda on all of them. Of arm a's rounds let
    A_a = lambda I + sum x x',   B_a = sum x z',   b_a = sum r x,   and over all rounds  Z = lambda I + sum z z',   g = sum r z.
Eliminating the thetas leaves  A0 = Z - sum_a B_a' A_a^-1 B_a  and  b0 = g - sum_a B_a' A_a^-1 b_a, beta = A0^-1 b0, theta_a = A_a^-1 (b_a - B_a beta).
It is the paper's algorithm 2, whose updates round by round these sums are the end of. With V_a = L_a^-1, A_a = L_a L_a', C_a = V_a B_a and V0 = L0^-1:
    w = V_a x,   v = z - C_a' w,   q = V0 v,   variance of the mean  s^2 = |w|^2 + |q|^2.
LinUCB's bound is the mean + alpha s. A Thompson draw of (beta, thetas) from N(mean, alpha^2 A^-1) moves the means by alpha (q' e0 + |w| e_a), e0 the
round's s normals, e_a the arm's one: the law of x' theta_a + z' beta over the arms together, in s + K normals a round and not d K + s. Round t takes the
normals t (s + K) .., the shared ones first.

LOGISTIC REWARDS (O. Chapelle and L. Li, 2011, with the whole covariance): the log-odds are x' theta_a. What the rounds before taught is the normal law
N(theta_a, P_a^-1); a batch moves it to the largest value of that law times the batch's likelihood, by Newton's steps, and P_a to the curvature there
(Laplace's approximation). A step D is shortened by log(1 + c) / c, c = |D| times the longest context of the arm: with it every step lowers the
objective (the logistic loss bends by no more than its own curvature times that length: F. Bach, 2010), and near the end it is a whole Newton step.

THE ROUNDS OF AN ARM are listed first (BC_START, BC_PLACE), so a sum over them is over no other arm's. No allocation, no state."""
from cholesky.chol_cell import chol_forward_d64, chol_rest_d64
from cholesky.trsm_cell import trsm_pivot_d64, trsm_term_d64
from core.d64_words import (
    D64, D64_NAN, D64_ONE, D64_TWO, D64_ZERO, dadd, ddiv, dexp, dfma, dgt, dlog, dmax, dmul, dneg, dsqrt, dsub, dto_int,
)
from optimize.quad_words import QuadArgs
from bandits.arm_cells import bd_normal
from bandits.words import (
    BD_RUN, BW, F_A0, F_AB, F_AC, F_ADV, F_AG, F_AH, F_AQ, F_ARM, F_AS, F_AT, F_AV, F_AW, F_COUNT, F_D, F_K, F_LEN, F_ORDER, F_P0, F_P1, F_PROP, F_REW,
    F_ROUND, F_S, F_START, F_X, F_Z, RB_IMPLICIT, RB_LINEAR, RB_LOGISTIC, RB_SHARE, RB_STEP, fw,
)

comptime _TINY = UInt64(0x3EB0C6F7A0B5ED8D)  # 1e-6: below it log(1 + c) / c is 1 to what a step is worth


# ---------------------------------------------------------------- the rounds of each arm


@always_inline
def bd_start(arm: Int, a: QuadArgs, w: BW):
    """BC_START. Where the arm's rounds of each of the i1 runs begin in the list: after those of the arms before (their counts at F_COUNT) and of the
    runs before (the runs' counts at i0), to F_START + arm i1 + run, whole numbers."""
    var at = 0
    var counts = w.unsafe_offset(fw(w, F_COUNT))
    for b in range(arm):  # the arms before
        at += dto_int(counts[unsafe_offset=b])
    var starts = w.unsafe_offset(fw(w, F_START) + arm * a.i1)
    var parts = w.unsafe_offset(a.i0 + arm * a.i1)
    for r in range(a.i1):  # the runs
        starts[unsafe_offset=r] = UInt64(at)
        at += dto_int(parts[unsafe_offset=r])


@always_inline
def bd_place(i: Int, a: QuadArgs, w: BW):
    """BC_PLACE. Round i into its place of the list."""
    var arms = w.unsafe_offset(fw(w, F_ARM))
    var arm = arms[unsafe_offset=i]
    var r = i // BD_RUN
    var at = fw(w, fw(w, F_START) + Int(arm) * a.i1 + r)
    for e in range(r * BD_RUN, i):  # the run's rounds before
        if arms[unsafe_offset=e] == arm:
            at += 1
    w[unsafe_offset=fw(w, F_ORDER) + at] = UInt64(i)


@always_inline
def _first(w: BW, arm: Int, runs: Int) -> Int:
    return fw(w, fw(w, F_START) + arm * runs)


@always_inline
def _feature(w: BW, arm: Int, p: Int, mut stride: Int) -> Int:
    """The place of number p of (x, z) in round 0 for the arm; a round's is `stride` places behind the one before it."""
    var d = fw(w, F_D)
    if p < d:
        stride = d
        return fw(w, F_X) + p
    var s = fw(w, F_S)
    stride = fw(w, F_K) * s
    return fw(w, F_Z) + arm * s + p - d


@always_inline
def bd_gram[WEIGHTED: Bool](u: Int, a: QuadArgs, w: BW):
    """BC_GRAM. Entry (p, q) of arm a's sum of products of (x, z), q <= p, to both its places of i0, after the one at i2; or, q = D, its sum of (x, z)
    times the numbers at i4 (a round's each), to i1, after the one at i3 (0: after 0). WEIGHTED: each product times its round's number at i5. i6: the
    runs."""
    var d = fw(w, F_D) + fw(w, F_S)
    var arm = u // (d * (d + 1))
    var e = u - arm * d * (d + 1)
    var p = e // (d + 1)
    var q = e - p * (d + 1)
    if q > p and q < d:
        return
    var first = _first(w, arm, a.i6)
    var count = dto_int(w[unsafe_offset=fw(w, F_COUNT) + arm])
    var order = w.unsafe_offset(fw(w, F_ORDER) + first)
    var stride = 0
    var left = w.unsafe_offset(_feature(w, arm, p, stride))
    if q == d:
        var slope = w[unsafe_offset=a.i3 + arm * d + p] if a.i3 != 0 else D64_ZERO
        for t in range(count):  # the arm's rounds
            var i = fw(order, t)
            slope = dfma(w[unsafe_offset=a.i4 + i], left[unsafe_offset=i * stride], slope)
        w[unsafe_offset=a.i1 + arm * d + p] = slope
        return
    var other = 0
    var right = w.unsafe_offset(_feature(w, arm, q, other))
    var total = w[unsafe_offset=a.i2 + (arm * d + p) * d + q]
    for t in range(count):  # the arm's rounds
        var i = fw(order, t)
        var x = left[unsafe_offset=i * stride]
        comptime if WEIGHTED:
            x = dmul(x, w[unsafe_offset=a.i5 + i])
        total = dfma(x, right[unsafe_offset=i * other], total)
    w[unsafe_offset=a.i0 + (arm * d + p) * d + q] = total
    w[unsafe_offset=a.i0 + (arm * d + q) * d + p] = total


# ---------------------------------------------------------------- the factor and what is made of it


@always_inline
def bd_factor(u: Int, a: QuadArgs, w: BW):
    """BC_FACTOR. Column i0 of the factors L, i3 x i3 each, at i2 of the matrices at i1, whose rows are i4 numbers apart and which are i5 apart; a row a
    unit, which works the pivot out as well as its own entry, so that no launch waits for the diagonal. A pivot not above 0 is NaN from there on."""
    var j = a.i0
    var n = a.i3
    var left = n - j
    var which = u // left
    var i = j + u - which * left
    var src = w.unsafe_offset(a.i1 + which * a.i5)
    var at = a.i2 + which * n * n
    var pivot = chol_rest_d64(w, at + j * n, at + j * n, j, src[unsafe_offset=j * a.i4 + j])
    var root = dsqrt(pivot) if dgt(pivot, D64_ZERO) else D64_NAN
    if i == j:
        w[unsafe_offset=at + j * n + j] = root
    else:
        w[unsafe_offset=at + i * n + j] = trsm_pivot_d64(chol_rest_d64(w, at + i * n, at + j * n, j, src[unsafe_offset=i * a.i4 + j]), root)


@always_inline
def bd_inverse(u: Int, a: QuadArgs, w: BW):
    """BC_INVERSE. Column u % i2 of L^-1 of matrix u // i2 of those at i0, i2 x i2 each, to its column at i1."""
    var n = a.i2
    var which = u // n
    var c = u - which * n
    var to = a.i1 + which * n * n + c
    for i in range(n):  # the unit vector
        w[unsafe_offset=to + i * n] = D64_ONE if i == c else D64_ZERO
    chol_forward_d64(w, a.i0 + which * n * n, n, w, to, n, to, n)


@always_inline
def bd_cross(u: Int, a: QuadArgs, w: BW):
    """BC_CROSS. Entry (i, j) of C_a = V_a B_a, to the record; or, j = s, entry i of V_a b_a, to i0 + a d + i."""
    var d = fw(w, F_D)
    var s = fw(w, F_S)
    var arm = u // (d * (s + 1))
    var e = u - arm * d * (s + 1)
    var i = e // (s + 1)
    var j = e - i * (s + 1)
    var wide = d + s
    var v = w.unsafe_offset(fw(w, F_AV) + (arm * d + i) * d)
    # (B_a's column j, a row of G apart, or the sums h)
    var b = w.unsafe_offset(fw(w, F_AG) + arm * wide * wide + d + j if j < s else fw(w, F_AH) + arm * wide)
    var stride = wide if j < s else 1
    var total = D64_ZERO
    for q in range(i + 1):  # V's row
        total = dfma(v[unsafe_offset=q], b[unsafe_offset=q * stride], total)
    if j < s:
        w[unsafe_offset=fw(w, F_AC) + (arm * d + i) * s + j] = total
    else:
        w[unsafe_offset=a.i0 + arm * d + i] = total


@always_inline
def bd_schur(u: Int, a: QuadArgs, w: BW):
    """BC_SCHUR. Entry (p, q) of A0, to i1; or, q = s, entry p of b0, to i2. V_a b_a at i0."""
    var d = fw(w, F_D)
    var s = fw(w, F_S)
    var wide = d + s
    var p = u // (s + 1)
    var q = u - p * (s + 1)
    var total = w[unsafe_offset=F_P1] if p == q else D64_ZERO
    var k = fw(w, F_K)
    var cross = w.unsafe_offset(fw(w, F_AC))
    if q < s:
        var gram = w.unsafe_offset(fw(w, F_AG) + (d + p) * wide + d + q)
        for arm in range(k):  # the arms
            var c = cross.unsafe_offset(arm * d * s)
            total = dadd(total, gram[unsafe_offset=arm * wide * wide])
            for i in range(d):  # the context's numbers
                total = trsm_term_d64(c[unsafe_offset=i * s + p], c[unsafe_offset=i * s + q], total)
    else:
        var slopes = w.unsafe_offset(fw(w, F_AH) + d + p)
        for arm in range(k):
            var c = cross.unsafe_offset(arm * d * s)
            total = dadd(total, slopes[unsafe_offset=arm * wide])
            for i in range(d):
                total = trsm_term_d64(c[unsafe_offset=i * s + p], w[unsafe_offset=a.i0 + arm * d + i], total)
    w[unsafe_offset=(a.i1 + p * s + q) if q < s else (a.i2 + p)] = total


@always_inline
def bd_lower(u: Int, a: QuadArgs, w: BW):
    """BC_LOWER. Number u % i3 of V b, V the lower triangle u // i3 at i1 and b its i3 numbers at i2, to i0 + u."""
    var n = a.i3
    var which = u // n
    var i = u - which * n
    var total = D64_ZERO
    for q in range(i + 1):  # the row
        total = dfma(w[unsafe_offset=a.i1 + (which * n + i) * n + q], w[unsafe_offset=a.i2 + which * n + q], total)
    w[unsafe_offset=a.i0 + u] = total


@always_inline
def bd_upper(u: Int, a: QuadArgs, w: BW):
    """BC_UPPER. The same of V' b."""
    var n = a.i3
    var which = u // n
    var i = u - which * n
    var total = D64_ZERO
    for p in range(i, n):  # the column
        total = dfma(w[unsafe_offset=a.i1 + (which * n + p) * n + i], w[unsafe_offset=a.i2 + which * n + p], total)
    w[unsafe_offset=a.i0 + u] = total


@always_inline
def bd_less(u: Int, a: QuadArgs, w: BW):
    """BC_LESS. Number u of V_a b_a at i0 less that of C_a beta, in its place."""
    var s = fw(w, F_S)
    var cross = w.unsafe_offset(fw(w, F_AC) + u * s)
    var beta = w.unsafe_offset(fw(w, F_AB))
    var total = w[unsafe_offset=a.i0 + u]
    for j in range(s):  # the arms' own features
        total = trsm_term_d64(cross[unsafe_offset=j], beta[unsafe_offset=j], total)
    w[unsafe_offset=a.i0 + u] = total


# ---------------------------------------------------------------- logistic rewards


@always_inline
def bd_logit(i: Int, a: QuadArgs, w: BW):
    """BC_LOGIT. At the thetas at i0, of round i the loss' curvature p (1 - p), to i1 + i, and the reward less p, to i2 + i."""
    var d = fw(w, F_D)
    var arm = fw(w, fw(w, F_ARM) + i)
    var x = w.unsafe_offset(fw(w, F_X) + i * d)
    var theta = w.unsafe_offset(a.i0 + arm * d)
    var t = D64_ZERO
    for p in range(d):  # the context's numbers
        t = dfma(x[unsafe_offset=p], theta[unsafe_offset=p], t)
    # (the smaller of p and 1 - p first, so that neither is lost beside 1)
    var e = dexp(dneg(t) if dgt(t, D64_ZERO) else t)
    var small = ddiv(e, dadd(D64_ONE, e))
    var large = ddiv(D64_ONE, dadd(D64_ONE, e))
    w[unsafe_offset=a.i1 + i] = dmul(small, large)
    w[unsafe_offset=a.i2 + i] = dsub(w[unsafe_offset=fw(w, F_REW) + i], large if dgt(t, D64_ZERO) else small)


@always_inline
def bd_radius(arm: Int, a: QuadArgs, w: BW):
    """BC_RADIUS. The length of the longest context among the arm's rounds, to i0 + arm."""
    var d = fw(w, F_D)
    var order = w.unsafe_offset(fw(w, F_ORDER) + _first(w, arm, a.i1))
    var contexts = w.unsafe_offset(fw(w, F_X))
    var most = D64_ZERO
    for t in range(dto_int(w[unsafe_offset=fw(w, F_COUNT) + arm])):  # the arm's rounds
        var x = contexts.unsafe_offset(fw(order, t) * d)
        var square = D64_ZERO
        for p in range(d):
            square = dfma(x[unsafe_offset=p], x[unsafe_offset=p], square)
        most = dmax(most, square)
    w[unsafe_offset=a.i0 + arm] = dsqrt(most)


@always_inline
def bd_pull(u: Int, a: QuadArgs, w: BW):
    """BC_PULL. Number u of the slopes at i0 less that of P_a (theta - theta_a), theta at i1, theta_a and P_a the record's."""
    var d = fw(w, F_D)
    var arm = u // d
    var row = w.unsafe_offset(fw(w, F_AG) + u * d)
    var here = w.unsafe_offset(a.i1 + arm * d)
    var before = w.unsafe_offset(fw(w, F_AT) + arm * d)
    var total = w[unsafe_offset=a.i0 + u]
    for q in range(d):  # the context's numbers
        var moved = dsub(here[unsafe_offset=q], before[unsafe_offset=q])
        total = trsm_term_d64(row[unsafe_offset=q], moved, total)
    w[unsafe_offset=a.i0 + u] = total


@always_inline
def bd_step(arm: Int, a: QuadArgs, w: BW):
    """BC_STEP. Arm's theta at i1 moved by the step at i0, shortened (module note); the longest contexts at i2."""
    var d = fw(w, F_D)
    var step = w.unsafe_offset(a.i0 + arm * d)
    var theta = w.unsafe_offset(a.i1 + arm * d)
    var square = D64_ZERO
    for p in range(d):  # the context's numbers
        square = dfma(step[unsafe_offset=p], step[unsafe_offset=p], square)
    var c = dmul(dsqrt(square), w[unsafe_offset=a.i2 + arm])
    var share = ddiv(dlog(dadd(D64_ONE, c)), c) if dgt(c, _TINY) else D64_ONE
    for p in range(d):
        theta[unsafe_offset=p] = dfma(share, step[unsafe_offset=p], theta[unsafe_offset=p])


# ---------------------------------------------------------------- the gradient in the rewards


@always_inline
def bd_right(u: Int, a: QuadArgs, w: BW):
    """BC_RIGHT. Of a record of gradients at i1 those in the coefficients, as the sums h that a regression would be made of, to i0 + u: the thetas' of
    each arm, and the shared ones' once, with arm 0. The coefficients are linear in h and the system is symmetric, so solving it for these gives the
    gradients in h."""
    var d = fw(w, F_D)
    var wide = d + fw(w, F_S)
    var arm = u // wide
    var p = u - arm * wide
    var apart = a.i1 - F_LEN  # (the record itself stands at F_LEN)
    var g = D64_ZERO
    if p < d:
        g = w[unsafe_offset=fw(w, F_AT) + apart + arm * d + p]
    elif arm == 0:
        g = w[unsafe_offset=fw(w, F_AB) + apart + p - d]
    w[unsafe_offset=a.i0 + u] = g


@always_inline
def bd_reward_back[FORM: Int](i: Int, a: QuadArgs, w: BW):
    """BC_REWARD_BACK. Of a record of gradients at i0 that in round i's reward, to i1 + i. The probabilities of the i3 rows at i2, i4 experts, as
    BC_GAIN's. RB_LINEAR: the gradients in h are those at i5 plus what BC_RIGHT's were solved to, in the record's own thetas and beta. RB_LOGISTIC:
    x' lambda, the arms' lambdas at i5 (bandits/pull_cells.mojo)."""
    var k = fw(w, F_K)
    var arm = fw(w, fw(w, F_ARM) + i)
    var r = w[unsafe_offset=fw(w, F_REW) + i]
    var apart = a.i0 - F_LEN
    var total = w[unsafe_offset=fw(w, F_AS) + apart + arm]
    total = dfma(dmul(D64_TWO, r), w[unsafe_offset=fw(w, F_AQ) + apart + arm], total)
    var weights = w.unsafe_offset(fw(w, F_AW) + apart)
    comptime if FORM == RB_SHARE or FORM == RB_IMPLICIT:
        var chances = fw(w, F_PROP)
        var p = w[unsafe_offset=chances + i] if chances != 0 else w[unsafe_offset=a.i2 + (i * k if a.i3 > 1 else 0) + arm]
        comptime if FORM == RB_IMPLICIT:
            p = dadd(p, w[unsafe_offset=F_P0])
        var g = D64_ZERO
        if a.i4 > 0:
            var advice = w.unsafe_offset(fw(w, F_ADV) + i * a.i4 * k + arm)
            for e in range(a.i4):  # the experts
                g = dfma(advice[unsafe_offset=e * k], weights[unsafe_offset=e], g)
        else:
            g = weights[unsafe_offset=arm]
        total = dfma(ddiv(w[unsafe_offset=F_P1], p), g, total)
    elif FORM == RB_STEP:
        var g = weights[unsafe_offset=arm]
        for m in range(k):  # the arms
            g = trsm_term_d64(w[unsafe_offset=a.i2 + m], weights[unsafe_offset=m], g)
        total = dfma(w[unsafe_offset=F_P0], g, total)
    elif FORM == RB_LINEAR:
        var d = fw(w, F_D)
        var s = fw(w, F_S)
        var given = w.unsafe_offset(a.i5 + arm * (d + s))
        var x = w.unsafe_offset(fw(w, F_X) + i * d)
        var theta = w.unsafe_offset(fw(w, F_AT) + arm * d)
        for p in range(d):  # the context's numbers
            total = dfma(x[unsafe_offset=p], dadd(given[unsafe_offset=p], theta[unsafe_offset=p]), total)
        var z = w.unsafe_offset(fw(w, F_Z) + (i * k + arm) * s)
        var beta = w.unsafe_offset(fw(w, F_AB))
        for j in range(s):  # the arm's own
            total = dfma(z[unsafe_offset=j], dadd(given[unsafe_offset=d + j], beta[unsafe_offset=j]), total)
    elif FORM == RB_LOGISTIC:
        var d = fw(w, F_D)
        var solved = w.unsafe_offset(a.i5 + arm * d)
        var x = w.unsafe_offset(fw(w, F_X) + i * d)
        for p in range(d):  # the context's numbers
            total = dfma(x[unsafe_offset=p], solved[unsafe_offset=p], total)
    w[unsafe_offset=a.i1 + i] = total


# ---------------------------------------------------------------- an arm's number in a round, and its gradient


@always_inline
def bd_linear[FORM: Int](u: Int, a: QuadArgs, w: BW, own: BW):
    """BC_LINEAR. What arm u % K is judged by in round u // K, to i0 + u: FORM 0 its mean, 1 the mean + alpha s, 2 a Thompson draw (module note).
    `own`: d + s words."""
    var k = fw(w, F_K)
    var d = fw(w, F_D)
    var s = fw(w, F_S)
    var i = u // k
    var arm = u - i * k
    var x = w.unsafe_offset(fw(w, F_X) + i * d)
    var z = w.unsafe_offset(fw(w, F_Z) + u * s)
    var theta = w.unsafe_offset(fw(w, F_AT) + arm * d)
    var mean = D64_ZERO
    for p in range(d):  # the context's numbers
        mean = dfma(x[unsafe_offset=p], theta[unsafe_offset=p], mean)
    var beta = w.unsafe_offset(fw(w, F_AB))
    for j in range(s):  # the arm's own
        mean = dfma(z[unsafe_offset=j], beta[unsafe_offset=j], mean)
    comptime if FORM != 0:
        var square = bd_whitened(w, i, arm, own, own.unsafe_offset(d))
        var alpha = w[unsafe_offset=F_P0]
        comptime if FORM == 1:
            for j in range(s):
                var q = bd_shared_row(w, own.unsafe_offset(d), j)
                square = dfma(q, q, square)
            mean = dfma(alpha, dsqrt(square), mean)
        else:
            var first = (fw(w, F_ROUND) + i) * (s + k)
            var moved = dmul(dsqrt(square), bd_normal(w, UInt64(first + s + arm)))
            for j in range(s):
                moved = dfma(bd_shared_row(w, own.unsafe_offset(d), j), bd_normal(w, UInt64(first + j)), moved)
            mean = dfma(alpha, moved, mean)
    w[unsafe_offset=a.i0 + u] = mean


@always_inline
def bd_whitened(w: BW, i: Int, arm: Int, white: BW, rest: BW) -> D64:
    """w = V_a x, to `white`, v = z - C_a' w, to `rest`; |w|^2."""
    var k = fw(w, F_K)
    var d = fw(w, F_D)
    var s = fw(w, F_S)
    var x = w.unsafe_offset(fw(w, F_X) + i * d)
    var inverse = w.unsafe_offset(fw(w, F_AV) + arm * d * d)
    var cross = w.unsafe_offset(fw(w, F_AC) + arm * d * s)
    var z = w.unsafe_offset(fw(w, F_Z) + (i * k + arm) * s)
    var square = D64_ZERO
    for j in range(s):  # the arm's own features
        rest[unsafe_offset=j] = z[unsafe_offset=j]
    for p in range(d):  # the context's numbers
        var t = D64_ZERO
        for q in range(p + 1):
            t = dfma(inverse[unsafe_offset=p * d + q], x[unsafe_offset=q], t)
        white[unsafe_offset=p] = t
        square = dfma(t, t, square)
        for j in range(s):
            rest[unsafe_offset=j] = trsm_term_d64(cross[unsafe_offset=p * s + j], t, rest[unsafe_offset=j])
    return square


@always_inline
def bd_shared_row(w: BW, rest: BW, j: Int) -> D64:
    """Number j of q = V0 v."""
    var row = w.unsafe_offset(fw(w, F_A0) + j * fw(w, F_S))
    var t = D64_ZERO
    for l in range(j + 1):  # the row
        t = dfma(row[unsafe_offset=l], rest[unsafe_offset=l], t)
    return t


@always_inline
def bd_linear_back[FORM: Int](i: Int, a: QuadArgs, w: BW, own: BW):
    """BC_LINEAR_BACK. Of the gradients at i0 in round i's K numbers of BC_LINEAR those in its context, to i1 + i d, and in its arms' features, to
    i2 + i K s. FORM 3: of an arm without features of its own the gradients at i0 are in its mean and those at i3 in alpha |w|, the two numbers of a
    Thompson sampler's law (bandits/thompson_cells.mojo). FORM 4: of arms that share draws those at i0 in its mean and, at i3, BC_CHANCE_HELD_BACK's s + 2 numbers
    an arm. With e = alpha q / s of a bound and alpha e0 of a draw, m = V0' e, and c = alpha / s of a bound and alpha e_a / |w| of a draw: a number's
    slope in z is beta + m, and in x theta + V_a' (c w - C_a m). Where s or |w| is 0 its part is 0. `own`: 2 d + 2 s words."""
    var k = fw(w, F_K)
    var d = fw(w, F_D)
    var s = fw(w, F_S)
    var white = own
    var rest = own.unsafe_offset(d)
    var back = own.unsafe_offset(d + s)
    var into = own.unsafe_offset(d + 2 * s)
    var inverses = w.unsafe_offset(fw(w, F_AV))
    var beta = w.unsafe_offset(fw(w, F_AB))
    var to_x = w.unsafe_offset(a.i1 + i * d)
    for p in range(d):  # the context's numbers
        to_x[unsafe_offset=p] = D64_ZERO
    for arm in range(k):  # the arms
        var g = w[unsafe_offset=a.i0 + i * k + arm]
        var to_z = w.unsafe_offset(a.i2 + (i * k + arm) * s)
        var theta = w.unsafe_offset(fw(w, F_AT) + arm * d)
        comptime if FORM == 3:
            bd_width_slopes[1, False](w, i, arm, white, rest, back, into, back, back)
        elif FORM == 4:
            bd_width_slopes[4, False](w, i, arm, white, rest, back, into, back, w.unsafe_offset(a.i3 + (i * k + arm) * (s + 2) + 1))
        elif FORM != 0:
            bd_width_slopes[FORM, False](w, i, arm, white, rest, back, into, back, back)
        else:
            for j in range(s):  # the arm's own features
                back[unsafe_offset=j] = D64_ZERO
        var inverse = inverses.unsafe_offset(arm * d * d)
        for p in range(d):
            var slope = theta[unsafe_offset=p]
            comptime if FORM == 4:
                for q in range(p, d):  # V_a's column: the gradients are in `into` already
                    to_x[unsafe_offset=p] = dfma(inverse[unsafe_offset=q * d + p], into[unsafe_offset=q], to_x[unsafe_offset=p])
            elif FORM == 3:
                var turned = D64_ZERO
                for q in range(p, d):  # V_a's column
                    turned = dfma(inverse[unsafe_offset=q * d + p], into[unsafe_offset=q], turned)
                to_x[unsafe_offset=p] = dfma(w[unsafe_offset=a.i3 + i * k + arm], turned, to_x[unsafe_offset=p])
            elif FORM != 0:
                for q in range(p, d):  # V_a's column
                    slope = dfma(inverse[unsafe_offset=q * d + p], into[unsafe_offset=q], slope)
            to_x[unsafe_offset=p] = dfma(g, slope, to_x[unsafe_offset=p])
        for j in range(s):
            comptime if FORM == 4:
                to_z[unsafe_offset=j] = dfma(g, beta[unsafe_offset=j], back[unsafe_offset=j])
            else:
                to_z[unsafe_offset=j] = dmul(g, dadd(beta[unsafe_offset=j], back[unsafe_offset=j]))


@always_inline
def bd_width_slopes[FORM: Int, KEEPS: Bool](w: BW, i: Int, arm: Int, white: BW, rest: BW, back: BW, into: BW, bent: BW, told: BW):
    """Of a bound's or a draw's width (BC_LINEAR's FORM 1 or 2) of the arm in round i, with the letters of BC_LINEAR_BACK: w to `white`, v to `rest`,
    m = V0' e to `back`, c w - C_a m to `into`, and (KEEPS) e to `bent`. FORM 4: of the sum of |w| and of q, each times alpha and a number of `told`, 1 + s of
    them (what BC_CHANCE_HELD_BACK answers); no other form reads it."""
    var k = fw(w, F_K)
    var d = fw(w, F_D)
    var s = fw(w, F_S)
    for j in range(s):  # the arm's own features
        back[unsafe_offset=j] = D64_ZERO
    var alpha = w[unsafe_offset=F_P0]
    var square = bd_whitened(w, i, arm, white, rest)
    var c: D64
    comptime if FORM == 1:
        for j in range(s):
            var q = bd_shared_row(w, rest, j)
            square = dfma(q, q, square)
        c = ddiv(alpha, dsqrt(square)) if dgt(square, D64_ZERO) else D64_ZERO
    elif FORM == 4:
        c = ddiv(dmul(alpha, told[unsafe_offset=0]), dsqrt(square)) if dgt(square, D64_ZERO) else D64_ZERO
    else:
        var place = UInt64((fw(w, F_ROUND) + i) * (s + k) + s + arm)
        c = ddiv(dmul(alpha, bd_normal(w, place)), dsqrt(square)) if dgt(square, D64_ZERO) else D64_ZERO
    for j in range(s):
        var e: D64
        comptime if FORM == 1:
            e = dmul(c, bd_shared_row(w, rest, j))
        elif FORM == 4:
            e = dmul(alpha, told[unsafe_offset=1 + j])
        else:
            e = dmul(alpha, bd_normal(w, UInt64((fw(w, F_ROUND) + i) * (s + k) + j)))
        comptime if KEEPS:
            bent[unsafe_offset=j] = e
        var row = w.unsafe_offset(fw(w, F_A0) + j * s)
        for l in range(j + 1):  # V0's row
            back[unsafe_offset=l] = dfma(row[unsafe_offset=l], e, back[unsafe_offset=l])
    var cross = w.unsafe_offset(fw(w, F_AC) + arm * d * s)
    for p in range(d):  # the context's numbers
        var t = dmul(c, white[unsafe_offset=p])
        for j in range(s):
            t = trsm_term_d64(cross[unsafe_offset=p * s + j], back[unsafe_offset=j], t)
        into[unsafe_offset=p] = t
