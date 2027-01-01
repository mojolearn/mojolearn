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
    D64, D64_NAN, D64_ONE, D64_ZERO, dadd, ddiv, dexp, dfma, dgt, dlog, dmax, dmul, dneg, dsqrt, dsub, dto_int,
)
from optimize.quad_words import QuadArgs
from bandits.arm_cells import bd_normal
from bandits.words import (
    BD_RUN, BW, F_A0, F_AB, F_AC, F_AG, F_AH, F_ARM, F_AT, F_AV, F_COUNT, F_D, F_K, F_ORDER, F_P0, F_P1, F_REW, F_ROUND, F_S, F_START, F_X, F_Z, fw,
)

comptime _TINY = UInt64(0x3EB0C6F7A0B5ED8D)  # 1e-6: below it log(1 + c) / c is 1 to what a step is worth


# ---------------------------------------------------------------- the rounds of each arm


@always_inline
def bd_start(u: Int, a: QuadArgs, w: BW):
    """BC_START. Where the rounds of arm u // i1 in run u % i1 begin in the list: after those of the arms before (their counts at F_COUNT) and of the
    runs before (the runs' counts at i0), to F_START + u, a whole number."""
    var arm = u // a.i1
    var at = 0
    for b in range(arm):  # the arms before
        at += dto_int(w[unsafe_offset=fw(w, F_COUNT) + b])
    for r in range(arm * a.i1, u):  # the runs before
        at += dto_int(w[unsafe_offset=a.i0 + r])
    w[unsafe_offset=fw(w, F_START) + u] = UInt64(at)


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
def _feature(w: BW, i: Int, arm: Int, p: Int) -> D64:
    """Number p of (x, z) of round i and the arm."""
    var d = fw(w, F_D)
    if p < d:
        return w[unsafe_offset=fw(w, F_X) + i * d + p]
    var s = fw(w, F_S)
    return w[unsafe_offset=fw(w, F_Z) + (i * fw(w, F_K) + arm) * s + p - d]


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
    if q == d:
        var slope = w[unsafe_offset=a.i3 + arm * d + p] if a.i3 != 0 else D64_ZERO
        for t in range(count):  # the arm's rounds
            var i = fw(order, t)
            slope = dfma(w[unsafe_offset=a.i4 + i], _feature(w, i, arm, p), slope)
        w[unsafe_offset=a.i1 + arm * d + p] = slope
        return
    var total = w[unsafe_offset=a.i2 + (arm * d + p) * d + q]
    for t in range(count):  # the arm's rounds
        var i = fw(order, t)
        var x = _feature(w, i, arm, p)
        comptime if WEIGHTED:
            x = dmul(x, w[unsafe_offset=a.i5 + i])
        total = dfma(x, _feature(w, i, arm, q), total)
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
    var total = D64_ZERO
    for q in range(i + 1):  # V's row
        var b = w[unsafe_offset=fw(w, F_AG) + (arm * wide + q) * wide + d + j] if j < s else w[unsafe_offset=fw(w, F_AH) + arm * wide + q]
        total = dfma(v[unsafe_offset=q], b, total)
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
    for arm in range(fw(w, F_K)):  # the arms
        var c = w.unsafe_offset(fw(w, F_AC) + arm * d * s)
        if q < s:
            total = dadd(total, w[unsafe_offset=fw(w, F_AG) + (arm * wide + d + p) * wide + d + q])
            for i in range(d):  # the context's numbers
                total = trsm_term_d64(c[unsafe_offset=i * s + p], c[unsafe_offset=i * s + q], total)
        else:
            total = dadd(total, w[unsafe_offset=fw(w, F_AH) + arm * wide + d + p])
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
    var total = w[unsafe_offset=a.i0 + u]
    for j in range(s):  # the arms' own features
        total = trsm_term_d64(w[unsafe_offset=fw(w, F_AC) + u * s + j], w[unsafe_offset=fw(w, F_AB) + j], total)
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
    var first = _first(w, arm, a.i1)
    var most = D64_ZERO
    for t in range(dto_int(w[unsafe_offset=fw(w, F_COUNT) + arm])):  # the arm's rounds
        var x = w.unsafe_offset(fw(w, F_X) + fw(w, fw(w, F_ORDER) + first + t) * d)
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
    var total = w[unsafe_offset=a.i0 + u]
    for q in range(d):  # the context's numbers
        var moved = dsub(w[unsafe_offset=a.i1 + arm * d + q], w[unsafe_offset=fw(w, F_AT) + arm * d + q])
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
    for j in range(s):  # the arm's own
        mean = dfma(z[unsafe_offset=j], w[unsafe_offset=fw(w, F_AB) + j], mean)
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
    i2 + i K s. With e = alpha q / s of a bound and alpha e0 of a draw, m = V0' e, and c = alpha / s of a bound and alpha e_a / |w| of a draw: a number's
    slope in z is beta + m, and in x theta + V_a' (c w - C_a m). Where s or |w| is 0 its part is 0. `own`: 2 d + 2 s words."""
    var k = fw(w, F_K)
    var d = fw(w, F_D)
    var s = fw(w, F_S)
    var white = own
    var rest = own.unsafe_offset(d)
    var back = own.unsafe_offset(d + s)
    var into = own.unsafe_offset(d + 2 * s)
    var to_x = w.unsafe_offset(a.i1 + i * d)
    for p in range(d):  # the context's numbers
        to_x[unsafe_offset=p] = D64_ZERO
    for arm in range(k):  # the arms
        var g = w[unsafe_offset=a.i0 + i * k + arm]
        var to_z = w.unsafe_offset(a.i2 + (i * k + arm) * s)
        var theta = w.unsafe_offset(fw(w, F_AT) + arm * d)
        for j in range(s):  # the arm's own features
            back[unsafe_offset=j] = D64_ZERO
        var c = D64_ZERO
        comptime if FORM != 0:
            var alpha = w[unsafe_offset=F_P0]
            var square = bd_whitened(w, i, arm, white, rest)
            comptime if FORM == 1:
                for j in range(s):
                    var q = bd_shared_row(w, rest, j)
                    square = dfma(q, q, square)
                c = ddiv(alpha, dsqrt(square)) if dgt(square, D64_ZERO) else D64_ZERO
            else:
                var place = UInt64((fw(w, F_ROUND) + i) * (s + k) + s + arm)
                c = ddiv(dmul(alpha, bd_normal(w, place)), dsqrt(square)) if dgt(square, D64_ZERO) else D64_ZERO
            for j in range(s):
                var e: D64
                comptime if FORM == 1:
                    e = dmul(c, bd_shared_row(w, rest, j))
                else:
                    e = dmul(alpha, bd_normal(w, UInt64((fw(w, F_ROUND) + i) * (s + k) + j)))
                var row = w.unsafe_offset(fw(w, F_A0) + j * s)
                for l in range(j + 1):  # V0's row
                    back[unsafe_offset=l] = dfma(row[unsafe_offset=l], e, back[unsafe_offset=l])
            var cross = w.unsafe_offset(fw(w, F_AC) + arm * d * s)
            for p in range(d):
                var t = dmul(c, white[unsafe_offset=p])
                for j in range(s):
                    t = trsm_term_d64(cross[unsafe_offset=p * s + j], back[unsafe_offset=j], t)
                into[unsafe_offset=p] = t
        for p in range(d):
            var slope = theta[unsafe_offset=p]
            comptime if FORM != 0:
                var inverse = w.unsafe_offset(fw(w, F_AV) + arm * d * d)
                for q in range(p, d):  # V_a's column
                    slope = dfma(inverse[unsafe_offset=q * d + p], into[unsafe_offset=q], slope)
            to_x[unsafe_offset=p] = dfma(g, slope, to_x[unsafe_offset=p])
        for j in range(s):
            to_z[unsafe_offset=j] = dmul(g, dadd(w[unsafe_offset=fw(w, F_AB) + j], back[unsafe_offset=j]))
