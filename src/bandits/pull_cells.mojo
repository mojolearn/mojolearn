# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF THE REGRESSIONS: of an arm's number in the record it is made from, and of the record a batch leaves in the batch and in the record
before it, one function a launch (bandits/cells.mojo; the drivers: bandits/pull.mojo). The letters are bandits/linear_cells.mojo's.

THE NUMBER. An arm's is x' theta_a + z' beta + its width's part. With w = V_a x, v = z - C_a' w, q = V0 v, e the slope in q, m = V0' e and the slope
u = c w - C_a m in w, a gradient g in it is  g x in theta_a, g z in beta, g e v' in V0, -g w m' in C_a and g u x' in V_a.

THE RECORD. Let X' be the gradient in a part X. The thetas and beta solve one symmetric system K c = h, so with l = K^-1 c' (l_a beside theta_a, l_0
beside beta) their gradient is l in h and -(l c' + c l') / 2 in K. What is made of the factors is pulled back in the order it was made in, reversed:
    V0 = chol(A0)^-1:             A0' = -sym(V0' N V0),   N = low(V0' V0^T) with half its diagonal
    A0 = lambda I + sum (G_zz - C_a' C_a):   G_zz' = A0',   C_a' -= 2 C_a A0'
    C_a = V_a B_a:                B_a' = V_a^T C_a',      V_a' += C_a' B_a^T
    V_a = chol(G_xx)^-1:          G_xx' = -sym(V_a^T N_a V_a),   N_a = low(V_a' V_a^T) with half its diagonal
(^T the transpose where ' is taken). T_a, symmetric, is the sum of these and of the record's own gradient in G; then a round of arm a has the gradient
2 T_a (x, z) + r h_a' in its (x, z). Of a record's G only the lower triangle is read, so the gradient in the record before is 2 T there and T on the
diagonal.

LOGISTIC REWARDS. The coefficients c are where sum (r - p) x = P (c - c0), so the gradient is that of the solution and not of the Newton steps, which
end there. The precision is P1 = P + sum w x x', w = p (1 - p). With T the gradient in P1, a round's log-odds have the gradient s = x' T x w (1 - 2 p),
and l = P1^-1 (c' + sum s x): r has l' x, x has 2 w T x + s c + (r - p) l - w (l' x) c, P has T - sym(l (c - c0)'), and c0 has P l.

No allocation, no state."""
from cholesky.trsm_cell import trsm_term_d64
from core.d64_words import D64, D64_HALF, D64_ONE, D64_TWO, D64_ZERO, dadd, dfma, dmul, dneg, dsub, dto_int
from optimize.quad_words import QuadArgs
from bandits.linear_cells import _first, bd_width_slopes
from bandits.words import BW, F_A0, F_AB, F_AC, F_AG, F_AT, F_AV, F_ARM, F_AS, F_COUNT, F_D, F_K, F_LEN, F_N, F_ORDER, F_REW, F_S, F_X, F_Z, fw


# ---------------------------------------------------------------- an arm's number in the record


@always_inline
def bd_width_parts(d: Int, s: Int) -> Int:
    """The words BC_WIDTH_BACK writes of an arm in a round."""
    return 2 * d + 3 * s


@always_inline
def bd_width_back[FORM: Int](u: Int, a: QuadArgs, w: BW):
    """BC_WIDTH_BACK. Of arm u % K in round u // K, with the gradient at i0 + u in its number: g u (d words), w (d), v (s), g e (s) and m (s), to its
    words from i1 on. FORM 4 (arms that share draws): BC_CHANCE_HELD_BACK's s + 2 numbers of it stand at i4, which hold the gradient, and i0 holds ones."""
    var k = fw(w, F_K)
    var d = fw(w, F_D)
    var s = fw(w, F_S)
    var i = u // k
    var into = w.unsafe_offset(a.i1 + u * bd_width_parts(d, s))
    var white = into.unsafe_offset(d)
    var rest = white.unsafe_offset(d)
    var bent = rest.unsafe_offset(s)
    var back = bent.unsafe_offset(s)
    bd_width_slopes[FORM, True](w, i, u - i * k, white, rest, back, into, bent, w.unsafe_offset(a.i4 + u * (s + 2) + 1))
    var g = w[unsafe_offset=a.i0 + u]
    for p in range(d):  # the context's numbers
        into[unsafe_offset=p] = dmul(g, into[unsafe_offset=p])
    for j in range(s):  # the arm's own features
        bent[unsafe_offset=j] = dmul(g, bent[unsafe_offset=j])


@always_inline
def bd_record_back[FORM: Int](u: Int, a: QuadArgs, w: BW):
    """BC_RECORD_BACK. The gradient in the record's number at i3 + u, of those from the V_a up to the shared part, to i2 + u: in an entry of V_a, of C_a or
    of theta_a the sum over the rounds, in their order, of what BC_WIDTH_BACK left at i1 (FORM 0: a mean alone, which has thetas only) and of the
    gradients at i0."""
    var k = fw(w, F_K)
    var d = fw(w, F_D)
    var s = fw(w, F_S)
    var n = fw(w, F_N)
    var at = a.i3 + u
    var total = D64_ZERO
    var contexts = w.unsafe_offset(fw(w, F_X))
    if at >= fw(w, F_AT):
        var e = at - fw(w, F_AT)
        var arm = e // d
        var p = e - arm * d
        for i in range(n):  # the rounds
            total = dfma(w[unsafe_offset=a.i0 + i * k + arm], contexts[unsafe_offset=i * d + p], total)
    else:
        comptime if FORM != 0:
            var each = bd_width_parts(d, s)
            if at >= fw(w, F_AC):
                var e = at - fw(w, F_AC)
                var arm = e // (d * s)
                var p = (e - arm * d * s) // s
                var j = e - (arm * d + p) * s
                for i in range(n):
                    var part = w.unsafe_offset(a.i1 + (i * k + arm) * each + d)
                    # (g w m': BC_WIDTH_BACK left g on neither)
                    var turned = dmul(w[unsafe_offset=a.i0 + i * k + arm], part[unsafe_offset=p])
                    total = trsm_term_d64(turned, part[unsafe_offset=d + 2 * s + j], total)
            elif at >= fw(w, F_AV):
                var e = at - fw(w, F_AV)
                var arm = e // (d * d)
                var p = (e - arm * d * d) // d
                var q = e - (arm * d + p) * d
                if q <= p:  # (V is a lower triangle)
                    for i in range(n):
                        total = dfma(w[unsafe_offset=a.i1 + (i * k + arm) * each + p], contexts[unsafe_offset=i * d + q], total)
    w[unsafe_offset=a.i2 + u] = total


@always_inline
def bd_shared_back[FORM: Int](u: Int, a: QuadArgs, w: BW):
    """BC_SHARED_BACK. Arm u % K's part of number u // K of the gradient in V0 and then beta, over the rounds, to i2 + u; the arms' parts are added
    after."""
    var k = fw(w, F_K)
    var d = fw(w, F_D)
    var s = fw(w, F_S)
    var e = u // k
    var arm = u - e * k
    var total = D64_ZERO
    if e >= s * s:
        var j = e - s * s
        var features = w.unsafe_offset(fw(w, F_Z) + arm * s + j)
        for i in range(fw(w, F_N)):  # the rounds
            total = dfma(w[unsafe_offset=a.i0 + i * k + arm], features[unsafe_offset=i * k * s], total)
    else:
        comptime if FORM != 0:
            var p = e // s
            var q = e - p * s
            if q <= p:
                var each = bd_width_parts(d, s)
                var rest = w.unsafe_offset(a.i1 + arm * each + 2 * d)
                for i in range(fw(w, F_N)):
                    total = dfma(rest[unsafe_offset=i * k * each + s + p], rest[unsafe_offset=i * k * each + q], total)
    w[unsafe_offset=a.i2 + u] = total


# ---------------------------------------------------------------- the factors, pulled back


@always_inline
def bd_half(u: Int, a: QuadArgs, w: BW):
    """BC_HALF. N of matrix u // n^2, n = i3: the lower triangle, its diagonal halved, of X V^T, X at i0 and the lower triangle V at i1, to i2 + u."""
    var n = a.i3
    var which = u // (n * n)
    var e = u - which * n * n
    var i = e // n
    var j = e - i * n
    var total = D64_ZERO
    if j <= i:
        var x = w.unsafe_offset(a.i0 + (which * n + i) * n)
        var v = w.unsafe_offset(a.i1 + (which * n + j) * n)
        for q in range(j + 1):  # V's row
            total = dfma(x[unsafe_offset=q], v[unsafe_offset=q], total)
        if i == j:
            total = dmul(D64_HALF, total)
    w[unsafe_offset=a.i2 + u] = total


@always_inline
def bd_times(u: Int, a: QuadArgs, w: BW):
    """BC_TIMES. Entry u of N V, both lower triangles, at i0 and i1, to i2."""
    var n = a.i3
    var which = u // (n * n)
    var e = u - which * n * n
    var i = e // n
    var q = e - i * n
    var total = D64_ZERO
    for j in range(q, i + 1):  # the columns both have
        total = dfma(w[unsafe_offset=a.i0 + (which * n + i) * n + j], w[unsafe_offset=a.i1 + (which * n + j) * n + q], total)
    w[unsafe_offset=a.i2 + u] = total


@always_inline
def bd_bent(u: Int, a: QuadArgs, w: BW):
    """BC_BENT. Entry u of -(V^T Y + Y^T V) / 2, the lower triangles Y at i0 and V at i1, to i2: the same number for (p, q) and (q, p)."""
    var n = a.i3
    var which = u // (n * n)
    var e = u - which * n * n
    var p = max(e // n, e % n)
    var q = min(e // n, e % n)
    var total = D64_ZERO
    for i in range(p, n):  # the rows both have
        var y = w.unsafe_offset(a.i0 + (which * n + i) * n)
        var v = w.unsafe_offset(a.i1 + (which * n + i) * n)
        total = trsm_term_d64(v[unsafe_offset=p], y[unsafe_offset=q], total)
        total = trsm_term_d64(v[unsafe_offset=q], y[unsafe_offset=p], total)
    w[unsafe_offset=a.i2 + u] = dmul(D64_HALF, total)


@always_inline
def bd_cross_back(u: Int, a: QuadArgs, w: BW):
    """BC_CROSS_BACK. Entry u of the gradient in the C_a: that at i0 less twice C_a times the one in A0, at i1, to i2."""
    var s = fw(w, F_S)
    var row = u // s
    var j = u - row * s
    var cross = w.unsafe_offset(fw(w, F_AC) + row * s)
    var total = D64_ZERO
    for l in range(s):  # the arms' own features
        total = dfma(cross[unsafe_offset=l], w[unsafe_offset=a.i1 + l * s + j], total)
    w[unsafe_offset=a.i2 + u] = trsm_term_d64(D64_TWO, total, w[unsafe_offset=a.i0 + u])


@always_inline
def bd_inverse_back(u: Int, a: QuadArgs, w: BW):
    """BC_INVERSE_BACK. Entry u of the gradient in the V_a, lower triangles: that at i0 and what comes of the one in C_a, at i1, to i2."""
    var d = fw(w, F_D)
    var s = fw(w, F_S)
    var wide = d + s
    var arm = u // (d * d)
    var e = u - arm * d * d
    var p = e // d
    var q = e - p * d
    var total = D64_ZERO
    if q <= p:
        total = w[unsafe_offset=a.i0 + u]
        var shared = w.unsafe_offset(fw(w, F_AG) + (arm * wide + d) * wide + q)  # (B_a's row q, a column of G)
        for j in range(s):  # the arm's own features
            total = dfma(w[unsafe_offset=a.i1 + (arm * d + p) * s + j], shared[unsafe_offset=j * wide], total)
    w[unsafe_offset=a.i2 + u] = total


@always_inline
def _joined(w: BW, arms: Int, shared: Int, arm: Int, p: Int, d: Int) -> D64:
    """Number p of an arm's d numbers at `arms` and the shared ones at `shared`."""
    return w[unsafe_offset=arms + arm * d + p] if p < d else w[unsafe_offset=shared + p - d]


@always_inline
def bd_gram_back(u: Int, a: QuadArgs, w: BW):
    """BC_GRAM_BACK. Entry u of the T_a (module note), to i4: of the record of gradients at i0 that in G, BC_BENT's of the V_a at i1, the gradient in C_a
    at i2 and that in A0 at i3; and with i5, l_a at i5 and l_0 at i6, the thetas at i7 and beta at i8."""
    var d = fw(w, F_D)
    var wide = d + fw(w, F_S)
    var arm = u // (wide * wide)
    var e = u - arm * wide * wide
    var p = max(e // wide, e % wide)
    var q = min(e // wide, e % wide)
    var own = w.unsafe_offset(fw(w, F_AG) + a.i0 - F_LEN + arm * wide * wide)
    var total = dmul(D64_HALF, dadd(own[unsafe_offset=p * wide + q], own[unsafe_offset=q * wide + p]))
    if p < d:
        total = dadd(total, w[unsafe_offset=a.i1 + (arm * d + p) * d + q])
    elif q < d:
        var s = wide - d
        var inverse = w.unsafe_offset(fw(w, F_AV) + arm * d * d + q)
        var cross = w.unsafe_offset(a.i2 + arm * d * s + p - d)
        var sum = D64_ZERO
        for i in range(q, d):  # V's column
            sum = dfma(inverse[unsafe_offset=i * d], cross[unsafe_offset=i * s], sum)
        total = dfma(D64_HALF, sum, total)  # (B_a stands in G twice)
    else:
        total = dadd(total, w[unsafe_offset=a.i3 + (p - d) * (wide - d) + q - d])
    if a.i5 != 0:
        var twice = dmul(_joined(w, a.i5, a.i6, arm, p, d), _joined(w, a.i7, a.i8, arm, q, d))
        twice = dfma(_joined(w, a.i5, a.i6, arm, q, d), _joined(w, a.i7, a.i8, arm, p, d), twice)
        total = trsm_term_d64(D64_HALF, twice, total)
    w[unsafe_offset=a.i4 + u] = total


# ---------------------------------------------------------------- a batch's rounds


@always_inline
def _seen(w: BW, i: Int, arm: Int, p: Int, d: Int, s: Int, k: Int) -> D64:
    """Number p of round i's (x, z), z the arm's."""
    return w[unsafe_offset=fw(w, F_X) + i * d + p] if p < d else w[unsafe_offset=fw(w, F_Z) + (i * k + arm) * s + p - d]


@always_inline
def bd_round_back(i: Int, a: QuadArgs, w: BW):
    """BC_ROUND_BACK. Of a linear policy's observe the gradient in round i's context, to i2 + i d, and in its arms' features, to i3 + i K s, which are
    the arm taken's alone: 2 T (x, z) + r h', T at i0, h' the record of gradients' at i1 and l, in the record's own thetas and beta."""
    var k = fw(w, F_K)
    var d = fw(w, F_D)
    var s = fw(w, F_S)
    var wide = d + s
    var arm = fw(w, fw(w, F_ARM) + i)
    var r = w[unsafe_offset=fw(w, F_REW) + i]
    var sums = w.unsafe_offset(fw(w, F_AG) + a.i1 - F_LEN + k * wide * wide + arm * wide)  # (behind the matrices)
    var to_x = w.unsafe_offset(a.i2 + i * d)
    var to_z = w.unsafe_offset(a.i3 + i * k * s)
    for e in range(k * s):  # the arms' features
        to_z[unsafe_offset=e] = D64_ZERO
    for p in range(wide):  # the numbers of (x, z)
        var row = w.unsafe_offset(a.i0 + (arm * wide + p) * wide)
        var total = D64_ZERO
        for q in range(wide):
            total = dfma(row[unsafe_offset=q], _seen(w, i, arm, q, d, s, k), total)
        var slope = dadd(sums[unsafe_offset=p], _joined(w, fw(w, F_AT), fw(w, F_AB), arm, p, d))
        total = dfma(r, slope, dmul(D64_TWO, total))
        if p < d:
            to_x[unsafe_offset=p] = total
        else:
            to_z[unsafe_offset=arm * s + p - d] = total


@always_inline
def bd_curve_back(i: Int, a: QuadArgs, w: BW):
    """BC_CURVE_BACK. s = x' T x w (1 - 2 p) of round i, to i3 + i: T at i0, w at i1 and r - p at i2."""
    var d = fw(w, F_D)
    var arm = fw(w, fw(w, F_ARM) + i)
    var x = w.unsafe_offset(fw(w, F_X) + i * d)
    var square = D64_ZERO
    for p in range(d):  # the context's numbers
        var row = w.unsafe_offset(a.i0 + (arm * d + p) * d)
        var t = D64_ZERO
        for q in range(d):
            t = dfma(row[unsafe_offset=q], x[unsafe_offset=q], t)
        square = dfma(t, x[unsafe_offset=p], square)
    var chance = dsub(w[unsafe_offset=fw(w, F_REW) + i], w[unsafe_offset=a.i2 + i])
    var slope = dmul(w[unsafe_offset=a.i1 + i], dfma(dneg(D64_TWO), chance, D64_ONE))
    w[unsafe_offset=a.i3 + i] = dmul(square, slope)


@always_inline
def bd_slopes(u: Int, a: QuadArgs, w: BW):
    """BC_SLOPES. Number u % d of arm u // d's sum of its rounds' contexts times their numbers at i2, after the one at i1 + u, to i0 + u; i3 runs."""
    var d = fw(w, F_D)
    var arm = u // d
    var order = w.unsafe_offset(fw(w, F_ORDER) + _first(w, arm, a.i3))
    var x = w.unsafe_offset(fw(w, F_X) + u - arm * d)
    var total = w[unsafe_offset=a.i1 + u]
    for t in range(dto_int(w[unsafe_offset=fw(w, F_COUNT) + arm])):  # the arm's rounds
        var i = fw(order, t)
        total = dfma(w[unsafe_offset=a.i2 + i], x[unsafe_offset=i * d], total)
    w[unsafe_offset=a.i0 + u] = total


@always_inline
def bd_logit_back(i: Int, a: QuadArgs, w: BW):
    """BC_LOGIT_BACK. Of a logistic policy's observe the gradient in round i's context, to i5 + i d: T at i0, w at i1, r - p at i2, s at i3, the l_a at
    i4, the coefficients the record's."""
    var d = fw(w, F_D)
    var arm = fw(w, fw(w, F_ARM) + i)
    var x = w.unsafe_offset(fw(w, F_X) + i * d)
    var solved = w.unsafe_offset(a.i4 + arm * d)
    var theta = w.unsafe_offset(fw(w, F_AT) + arm * d)
    var along = D64_ZERO
    for p in range(d):  # the context's numbers
        along = dfma(solved[unsafe_offset=p], x[unsafe_offset=p], along)
    var weight = w[unsafe_offset=a.i1 + i]
    var by_theta = trsm_term_d64(weight, along, w[unsafe_offset=a.i3 + i])
    var twice = dmul(D64_TWO, weight)
    for p in range(d):
        var row = w.unsafe_offset(a.i0 + (arm * d + p) * d)
        var t = D64_ZERO
        for q in range(d):
            t = dfma(row[unsafe_offset=q], x[unsafe_offset=q], t)
        var total = dfma(by_theta, theta[unsafe_offset=p], dmul(twice, t))
        w[unsafe_offset=a.i5 + i * d + p] = dfma(w[unsafe_offset=a.i2 + i], solved[unsafe_offset=p], total)


@always_inline
def bd_state_back[LOGISTIC: Bool](u: Int, a: QuadArgs, w: BW):
    """BC_STATE_BACK. Number u of the gradient in the record before a batch, to i2 + u, of the record of gradients at i0 and the T_a at i1. The sums of
    the rewards and their squares pass theirs on; of G the lower triangle is read; h passes its own on, and l (a linear policy's, in the record's own
    thetas and beta). LOGISTIC: l at i3 and the record before at i4, whose precision and coefficients are read. The settings, the counts and what an
    observe makes anew have 0."""
    var d = fw(w, F_D)
    var wide = d + fw(w, F_S)
    var at = u + F_LEN
    var gram = fw(w, F_AG)
    var sums = gram + fw(w, F_K) * wide * wide
    var total = D64_ZERO
    if at < fw(w, F_AS):
        pass
    elif at < gram:
        total = w[unsafe_offset=a.i0 + u]
    elif at < sums:
        var e = at - gram
        var arm = e // (wide * wide)
        var p = (e - arm * wide * wide) // wide
        var q = e - (arm * wide + p) * wide
        if q <= p:
            total = w[unsafe_offset=a.i1 + e]
            comptime if LOGISTIC:
                var solved = w.unsafe_offset(a.i3 + arm * d)
                var twice = dmul(solved[unsafe_offset=p], _moved(w, a.i4, arm * d + q))
                twice = dfma(solved[unsafe_offset=q], _moved(w, a.i4, arm * d + p), twice)
                total = trsm_term_d64(D64_HALF, twice, total)
            if q < p:
                total = dmul(D64_TWO, total)
    elif at < fw(w, F_AV):
        total = w[unsafe_offset=a.i0 + u]
        comptime if not LOGISTIC:
            var e = at - sums
            total = dadd(total, _joined(w, fw(w, F_AT), fw(w, F_AB), e // wide, e % wide, d))
    else:
        comptime if LOGISTIC:
            if at >= fw(w, F_AT):
                var e = at - fw(w, F_AT)
                var arm = e // d
                # (P's row by its lower triangle, as the batch reads it)
                var p = e - arm * d
                var before = w.unsafe_offset(a.i4 + gram - F_LEN + arm * d * d)
                for q in range(d):  # the context's numbers
                    var entry = before[unsafe_offset=p * d + q] if q <= p else before[unsafe_offset=q * d + p]
                    total = dfma(entry, w[unsafe_offset=a.i3 + arm * d + q], total)
    w[unsafe_offset=a.i2 + u] = total


@always_inline
def _moved(w: BW, before: Int, place: Int) -> D64:
    """How far a batch moved a logistic policy's coefficient."""
    var at = fw(w, F_AT) + place
    return dsub(w[unsafe_offset=at], w[unsafe_offset=before + at - F_LEN])
