# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""scipy.optimize's `quadratic_assignment` (lane w750, 2026-12-23; scipy/optimize/_qap.py), one body per unit on both
columns (optimize/search_cells.mojo). Float32. It looks for the permutation p of least (or greatest)
sum_ij A[i, j] B[p_i, p_j].

'faq', Vogelstein and others' Frank-Wolfe method over the doubly stochastic matrices P: a matrix product is one unit an
entry, a sum one unit a row. The matrices are held permuted, the matched nodes first (`seeds` of them, u the others), so
with F = diag(I, P) the gradient is the free block of A F B^T + A^T F B:
    fq_spread_unit     T1 = F B^T and T2 = F B, entry t of n x n
    fq_gradient_unit   the gradient, entry t of u x u
    (the caller takes the linear assignment Q of the gradient: optimize/lsa_body.mojo, a host function on every column)
    fq_step_spread_unit, fq_step_row_unit, fq_step_unit   the exact step along Q - P: f is a quadratic of it, with
                       a = <R, A^T R B> and b = <gradient, R> - 2 a, R = P - Q
    fq_move_unit       P = alpha P + (1 - alpha) Q, entry t
`fq_random_unit` is scipy's randomized start (the mean of the barycenter and a random doubly stochastic matrix), one
Sinkhorn scaling. `fq_score_unit` is row t of the objective.
'2opt', `two_opt_unit`: the exchanges of pairs, in scipy's order, each taken as soon as it is better; one chain. An
exchange's gain is summed directly (4 n products), not as the difference of two objectives.

THE PINNED DECISIONS:
  A1 every sum is an ascending fold; a sum over the matrix is the rows' folds, in order.
  A2 an exchange counts as better when its gain passes 2^-20 of the size of its own terms, or n 2^-24 of it for more
     than 16 nodes: a smaller one is rounding (the fold of n terms is within that of the true sum), and a search that
     took it could come back to an assignment it left and never end."""
from checks.numerics import _nd_add, _nd_sub, _nd_mul, _nd_div
from optimize.linalg_body import PF, PI, opt_abs, opt_dot, opt_max, opt_sqrt
from randstreams.stream import rs_block, rs_stream_words, rs_unit, rs_word

comptime QAP_STREAM = UInt32(0xD4000000)
# (A2: reasoned, not measured; they change which exchanges are taken, the same way on every column)
comptime QAP_NOISE = Float32(9.5367431640625e-07)      # 2^-20
comptime QAP_ROUNDING = Float32(5.9604644775390625e-08)  # 2^-24, half a float32 spacing of 1

# ---- the ints
comptime AQ_N = 0
comptime AQ_SEEDS = 1
comptime AQ_MAXIMIZE = 2
comptime AQ_SEED_LO = 3
comptime AQ_SEED_HI = 4
comptime AQ_FREE = 5       # '2opt': the nodes that may move, their count, then the nodes
comptime AQ_LEN = 6
# ---- `a`: tol, A (n x n), B (n x n)
# ---- `s`: these words, the assignment (n), P (u x u), the gradient (u x u), T1 (n x n), T2 (n x n), the rows' sums
comptime AI_ALPHA = 0
comptime AI_SETTLED = 1
comptime AI_COUNT_LO = 2   # '2opt': the pairs tried, in base 2^20
comptime AI_COUNT_HI = 3
comptime AI_LEN = 4
comptime AS_ROWS = 3       # a row's words: its parts of a, of <gradient, R> and of |R|^2


@always_inline
def qap_p(n: Int) -> Int:
    return AI_LEN + n


@always_inline
def qap_gradient(n: Int, u: Int) -> Int:
    return qap_p(n) + u * u


@always_inline
def qap_t1(n: Int, u: Int) -> Int:
    return qap_gradient(n, u) + u * u


@always_inline
def qap_rows(n: Int, u: Int) -> Int:
    return qap_t1(n, u) + 2 * n * n


@always_inline
def qap_state(n: Int, u: Int) -> Int:
    return qap_rows(n, u) + AS_ROWS * n


@always_inline
def fq_spread_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    var n = Int(q[AQ_N])
    var seeds = Int(q[AQ_SEEDS])
    var u = n - seeds
    var B = a + 1 + n * n
    var i = t // n
    var j = t - i * n
    var T1 = s + qap_t1(n, u)
    if i < seeds:
        T1[t] = B[j * n + i]
        T1[n * n + t] = B[i * n + j]
        return
    var row = s + qap_p(n) + (i - seeds) * u
    T1[t] = opt_dot(row, B + j * n + seeds, u)
    var acc = Float32(0)
    for k in range(u):  # native data loop (over the free nodes, ascending)
        acc = _nd_add(acc, _nd_mul(row[k], B[(seeds + k) * n + j]))
    T1[n * n + t] = acc


@always_inline
def fq_gradient_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    var n = Int(q[AQ_N])
    var seeds = Int(q[AQ_SEEDS])
    var u = n - seeds
    var A = a + 1
    var i = t // u
    var j = t - i * u + seeds
    var T1 = s + qap_t1(n, u)
    var T2 = T1 + n * n
    var first = Float32(0)
    var second = Float32(0)
    for k in range(n):  # native data loop (over the nodes, ascending)
        first = _nd_add(first, _nd_mul(A[(seeds + i) * n + k], T1[k * n + j]))
        second = _nd_add(second, _nd_mul(A[k * n + seeds + i], T2[k * n + j]))
    s[qap_gradient(n, u) + t] = _nd_add(first, second)


@always_inline
def _change(s: PF, n: Int, u: Int, i: Int, j: Int) -> Float32:
    """R = P - Q at (i, j), Q the assignment."""
    var p = s[qap_p(n) + i * u + j]
    return _nd_sub(p, Float32(1)) if Int(s[AI_LEN + i]) == j else p


@always_inline
def fq_step_spread_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Entry t of R B over the free nodes, into T1's first u x u words."""
    var n = Int(q[AQ_N])
    var seeds = Int(q[AQ_SEEDS])
    var u = n - seeds
    var B = a + 1 + n * n
    var i = t // u
    var j = t - i * u + seeds
    var acc = Float32(0)
    for k in range(u):  # native data loop (over the free nodes, ascending)
        acc = _nd_add(acc, _nd_mul(_change(s, n, u, i, k), B[(seeds + k) * n + j]))
    s[qap_t1(n, u) + t] = acc


@always_inline
def fq_step_row_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Row t's parts of a, <gradient, R> and |R|^2."""
    var n = Int(q[AQ_N])
    var seeds = Int(q[AQ_SEEDS])
    var u = n - seeds
    var A = a + 1
    var W = s + qap_t1(n, u)
    var G = s + qap_gradient(n, u) + t * u
    var curve = Float32(0)
    var slope = Float32(0)
    var size = Float32(0)
    for j in range(u):  # native data loop (over the free nodes, ascending)
        var r = _change(s, n, u, t, j)
        slope = _nd_add(slope, _nd_mul(G[j], r))
        size = _nd_add(size, _nd_mul(r, r))
        if r == Float32(0):
            continue
        var acc = Float32(0)
        for k in range(u):  # native data loop (over the free nodes, ascending)
            acc = _nd_add(acc, _nd_mul(A[(seeds + k) * n + seeds + t], W[k * u + j]))
        curve = _nd_add(curve, _nd_mul(r, acc))
    var row = s + qap_rows(n, u) + t * AS_ROWS
    row[0] = curve
    row[1] = slope
    row[2] = size


@always_inline
def fq_step_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """scipy's step size and its test of the move: |P - P_new|_F / sqrt(u) < tol."""
    var n = Int(q[AQ_N])
    var u = n - Int(q[AQ_SEEDS])
    var rows = s + qap_rows(n, u)
    var curve = Float32(0)
    var slope = Float32(0)
    var size = Float32(0)
    for i in range(u):  # native data loop (over the rows, ascending)
        curve = _nd_add(curve, rows[i * AS_ROWS])
        slope = _nd_add(slope, rows[i * AS_ROWS + 1])
        size = _nd_add(size, rows[i * AS_ROWS + 2])
    var b = _nd_sub(slope, _nd_mul(Float32(2), curve))
    var sign = Float32(-1) if q[AQ_MAXIMIZE] != Int32(0) else Float32(1)
    var alpha = Float32(1) if _nd_mul(sign, _nd_add(b, curve)) < Float32(0) else Float32(0)
    if _nd_mul(sign, curve) > Float32(0):
        var best = -_nd_div(b, _nd_mul(Float32(2), curve))
        if best >= Float32(0) and best <= Float32(1):
            alpha = best
    var moved = _nd_mul(_nd_sub(Float32(1), alpha), opt_sqrt(_nd_div(size, Float32(u))))
    s[AI_ALPHA] = alpha
    s[AI_SETTLED] = Float32(1 if moved < a[0] else 0)


@always_inline
def fq_move_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    var n = Int(q[AQ_N])
    var u = n - Int(q[AQ_SEEDS])
    var i = t // u
    var p = s + qap_p(n) + t
    var alpha = s[AI_ALPHA]
    var next = _nd_mul(alpha, p[0])
    if Int(s[AI_LEN + i]) == t - i * u:
        next = _nd_add(next, _nd_sub(Float32(1), alpha))
    p[0] = next


@always_inline
def fq_random_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """scipy's 'randomized' P0 into P (`_doubly_stochastic` with its tolerance 1e-3 and at most 1000 rounds)."""
    var n = Int(q[AQ_N])
    var u = n - Int(q[AQ_SEEDS])
    var K = s + qap_p(n)
    var c = ws
    var r = ws + u
    var rand = rs_stream_words(q[AQ_SEED_LO].cast[DType.uint32](), q[AQ_SEED_HI].cast[DType.uint32](), UInt32(0),
                               QAP_STREAM)
    for block in range((u * u + 3) // 4):  # native data loop (over the entries: the generator makes four at a time)
        var four = rs_block(rand, UInt64(block))
        for e in range(4 * block, min(4 * block + 4, u * u)):  # small-loop(one block's entries)
            K[e] = rs_unit(rs_word(four, e & 3))
    for i in range(u):  # native data loop (over the rows)
        r[i] = Float32(1)
    for _ in range(1001):  # small-loop(over the scalings)
        for j in range(u):  # native data loop (over the columns)
            c[j] = Float32(0)
        for i in range(u):  # native data loop (over the rows, ascending: every column's fold, a row at a time)
            var ri = r[i]
            for j in range(u):  # native data loop (over the columns)
                c[j] = _nd_add(c[j], _nd_mul(ri, K[i * u + j]))
        for j in range(u):  # native data loop (over the columns)
            c[j] = _nd_div(Float32(1), c[j])
        var settled = True
        for i in range(u):  # native data loop (over the rows)
            var acc = opt_dot(K + i * u, c, u)
            settled = settled and opt_abs(_nd_sub(_nd_mul(r[i], acc), Float32(1))) < Float32(1.0e-3)
            r[i] = _nd_div(Float32(1), acc)
        if settled:
            break
    var even = _nd_div(Float32(1), Float32(u))
    for i in range(u):  # native data loop (over the rows)
        for j in range(u):  # native data loop (over the columns)
            var k = _nd_mul(_nd_mul(r[i], K[i * u + j]), c[j])
            K[i * u + j] = _nd_mul(Float32(0.5), _nd_add(even, k))


@always_inline
def fq_score_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Row t of sum_ij A[i, j] B[p_i, p_j], into the rows' words."""
    var n = Int(q[AQ_N])
    var u = n - Int(q[AQ_SEEDS])
    var A = a + 1 + t * n
    var B = a + 1 + n * n + Int(s[AI_LEN + t]) * n
    var acc = Float32(0)
    for j in range(n):  # native data loop (over the nodes, ascending)
        acc = _nd_add(acc, _nd_mul(A[j], B[Int(s[AI_LEN + j])]))
    s[qap_rows(n, u) + t] = acc


@always_inline
def _exchange(A: PF, B: PF, p: PF, n: Int, i: Int, j: Int, mut size: Float32) -> Float32:
    """The objective's change when p_i and p_j change places; `size` the sum of its terms' magnitudes."""
    var pi = Int(p[i])
    var pj = Int(p[j])
    var total = Float32(0)
    size = Float32(0)
    for k in range(n):  # native data loop (over the nodes, ascending)
        var pk = Int(p[k])
        var to = pj if k == i else (pi if k == j else pk)
        # row i against column k, row j against column k, then row k's entries i and j (k itself neither)
        var d = _nd_mul(A[i * n + k], _nd_sub(B[pj * n + to], B[pi * n + pk]))
        d = _nd_add(d, _nd_mul(A[j * n + k], _nd_sub(B[pi * n + to], B[pj * n + pk])))
        if k != i and k != j:
            d = _nd_add(d, _nd_mul(A[k * n + i], _nd_sub(B[pk * n + pj], B[pk * n + pi])))
            d = _nd_add(d, _nd_mul(A[k * n + j], _nd_sub(B[pk * n + pi], B[pk * n + pj])))
        total = _nd_add(total, d)
        size = _nd_add(size, opt_abs(d))
    return total


@always_inline
def two_opt_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """scipy's '2opt' from the assignment in `s`: the pairs (i, j >= i) in order, from the first again after each
    exchange, until none is better."""
    var n = Int(q[AQ_N])
    var A = a + 1
    var B = A + n * n
    var p = s + AI_LEN
    var free = Int(q[AQ_FREE])
    var maximize = q[AQ_MAXIMIZE] != Int32(0)
    var noise = opt_max(QAP_NOISE, _nd_mul(Float32(n), QAP_ROUNDING))  # A2
    var low = 0
    var high = 0
    var going = True
    while going:  # small-loop(over the exchanges: each lowers the objective)
        going = False
        for e in range(free):  # native data loop (over the free nodes)
            var i = Int(q[AQ_FREE + 1 + e])
            for h in range(e, free):  # native data loop (over the free nodes from it)
                low += 1
                if low == 1048576:
                    low = 0
                    high += 1
                if h == e:
                    continue  # scipy tries the pair (i, i) too: no change
                var j = Int(q[AQ_FREE + 1 + h])
                var size = Float32(0)
                var gain = _exchange(A, B, p, n, i, j, size)
                if maximize:
                    gain = -gain
                if gain < -_nd_mul(noise, size):
                    var held = p[i]
                    p[i] = p[j]
                    p[j] = held
                    going = True
                    break
            if going:
                break
    s[AI_COUNT_LO] = Float32(low)
    s[AI_COUNT_HI] = Float32(high)
