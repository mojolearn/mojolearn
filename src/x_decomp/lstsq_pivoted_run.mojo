# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""linalg.lstsq's lapack_driver='gelsy' (lane w844, 2026-12-24): LAPACK's xGELSY, the complete orthogonal factorization, in
float32 on the x_decomp kit (one body on the host column and on this library's GPU).

  a P = Q R        the column-pivoted QR (x_decomp/pivot_order.mojo's order, then the kit's geqrf)
  the rank         the largest r whose leading triangle R11 has an estimated condition number of at most 1 / cond: xLAIC1's
                   estimate of its largest and smallest singular value, a column of R at a time
  r = N            R11 y = Q1^T b
  r < N            [R11 R12]^T = Z T (a second QR), T^T u = Q1^T b, y = Z u: the solution of least norm
  x = P y

The estimate reads the k (k + 1) / 2 words of R on the host, one column after another: each uses the vectors the one before
left (LAPACK's own recurrence), a dot product of at most k words. State: none."""
from core.fn_entry_kit import fn_lent
from x_decomp.descriptor_schema import XD_PIVOT_ORDER
from x_decomp.eigh_tridiag_cells import tf_add, tf_div, tf_fma, tf_mul, tf_sqrt, tf_sub
from x_decomp.linalg_ops_kit_run import F32_INDEX_MAX, LinKit

comptime _EPS = Float32(5.9604644775390625e-08)  # slamch('Epsilon'): half of float32's spacing at 1
comptime _ZERO = Float32(0.0)
comptime _ONE = Float32(1.0)


def linalg_pivot_order(mut kit: LinKit, x: Int, rows: Int, cols: Int, pairs: Bool) raises -> List[Int32]:
    """LAPACK geqp3's column order of the rows x cols matrix at address x (pairs: complex64), by the column's own table
    (x_decomp/pivot_order.mojo)."""
    var order = List[Int32](length=cols + 1, fill=Int32(0))
    if rows > 0 and cols > 0:
        _ = kit.call(XD_PIVOT_ORDER, [x, Int(order.unsafe_ptr())], [rows, cols, 2 if pairs else 1, min(rows, cols)], [0.0])
    _ = order.pop()  # (how many were taken: every column's place is asked)
    return order^


def linalg_order_row(mut kit: LinKit, order: List[Int32], cols: Int) raises -> Int:
    """The order as the kit's index row."""
    if cols >= F32_INDEX_MAX:
        raise Error("ValueError: mojolearn.linalg: a pivoted factorization takes a matrix of fewer than 16777216 columns")
    var words = List[Float32](capacity=cols)
    for c in range(cols):  # driver-loop: over the matrix's columns, one index each
        words.append(Float32(order[c]))
    var row = kit.zeros(1, cols)
    swap(kit.stores[kit.matrices[row].store].words, words)
    return row


struct _Estimate(Copyable, Movable):
    """xLAIC1's answer: the next singular value's estimate and the sine and cosine that extend its vector."""
    var value: Float32
    var s: Float32
    var c: Float32

    def __init__(out self, value: Float32, s: Float32, c: Float32):
        self.value = value
        self.s = s
        self.c = c


def _sign(x: Float32) -> Float32:
    return -_ONE if x < _ZERO else _ONE


def _length(a: Float32, b: Float32) -> Float32:
    return tf_sqrt(tf_fma(a, a, tf_mul(b, b)))


def _unit(value: Float32, s: Float32, c: Float32) -> _Estimate:
    var size = _length(s, c)
    return _Estimate(value, tf_div(s, size), tf_div(c, size))


def _largest(sest: Float32, alpha: Float32, gamma: Float32) -> _Estimate:
    """xLAIC1 with JOB = 1."""
    var a = abs(alpha)
    var g = abs(gamma)
    if sest == _ZERO:
        var top = max(g, a)
        if top == _ZERO:
            return _Estimate(_ZERO, _ZERO, _ONE)
        var s = tf_div(alpha, top)
        var c = tf_div(gamma, top)
        return _unit(tf_mul(top, _length(s, c)), s, c)
    if g <= tf_mul(_EPS, sest):
        var top = max(sest, a)
        return _Estimate(tf_mul(top, _length(tf_div(sest, top), tf_div(a, top))), _ONE, _ZERO)
    if a <= tf_mul(_EPS, sest):
        return _Estimate(sest, _ONE, _ZERO) if g <= sest else _Estimate(g, _ZERO, _ONE)
    if sest <= tf_mul(_EPS, a) or sest <= tf_mul(_EPS, g):
        if g <= a:
            var t = tf_div(g, a)
            var s = tf_sqrt(tf_fma(t, t, _ONE))
            return _Estimate(tf_mul(a, s), tf_div(_sign(alpha), s), tf_div(tf_div(gamma, a), s))
        var t = tf_div(a, g)
        var c = tf_sqrt(tf_fma(t, t, _ONE))
        return _Estimate(tf_mul(g, c), tf_div(tf_div(alpha, g), c), tf_div(_sign(gamma), c))
    var z1 = tf_div(alpha, sest)
    var z2 = tf_div(gamma, sest)
    var b = tf_mul(tf_sub(tf_sub(_ONE, tf_mul(z1, z1)), tf_mul(z2, z2)), Float32(0.5))
    var c = tf_mul(z1, z1)
    var root = tf_sqrt(tf_fma(b, b, c))
    var t = tf_div(c, tf_add(b, root)) if b > _ZERO else tf_sub(root, b)
    return _unit(tf_mul(tf_sqrt(tf_add(t, _ONE)), sest), tf_div(-z1, t), tf_div(-z2, tf_add(_ONE, t)))


def _smallest(sest: Float32, alpha: Float32, gamma: Float32) -> _Estimate:
    """xLAIC1 with JOB = 2."""
    var a = abs(alpha)
    var g = abs(gamma)
    if sest == _ZERO:
        var top = max(g, a)
        if top == _ZERO:
            return _Estimate(_ZERO, _ONE, _ZERO)
        return _unit(_ZERO, tf_div(-gamma, top), tf_div(alpha, top))
    if g <= tf_mul(_EPS, sest):
        return _Estimate(g, _ZERO, _ONE)
    if a <= tf_mul(_EPS, sest):
        return _Estimate(g, _ZERO, _ONE) if g <= sest else _Estimate(sest, _ONE, _ZERO)
    if sest <= tf_mul(_EPS, a) or sest <= tf_mul(_EPS, g):
        if g <= a:
            var t = tf_div(g, a)
            var c = tf_sqrt(tf_fma(t, t, _ONE))
            return _Estimate(tf_mul(sest, tf_div(t, c)), -tf_div(tf_div(gamma, a), c), tf_div(_sign(alpha), c))
        var t = tf_div(a, g)
        var s = tf_sqrt(tf_fma(t, t, _ONE))
        return _Estimate(tf_div(sest, s), -tf_div(_sign(gamma), s), tf_div(tf_div(alpha, g), s))
    var z1 = tf_div(alpha, sest)
    var z2 = tf_div(gamma, sest)
    var q1 = tf_mul(z1, z1)
    var q2 = tf_mul(z2, z2)
    var cross = abs(tf_mul(z1, z2))
    var norma = max(tf_add(tf_add(_ONE, q1), cross), tf_add(cross, q2))
    var guard = tf_mul(tf_mul(Float32(4.0), tf_mul(_EPS, _EPS)), norma)
    if tf_fma(tf_mul(Float32(2.0), tf_sub(z1, z2)), tf_add(z1, z2), _ONE) >= _ZERO:
        var b = tf_mul(tf_add(tf_add(q1, q2), _ONE), Float32(0.5))
        var t = tf_div(q2, tf_add(b, tf_sqrt(abs(tf_fma(b, b, -q2)))))
        return _unit(tf_mul(tf_sqrt(tf_add(t, guard)), sest), tf_div(z1, tf_sub(_ONE, t)), tf_div(-z2, t))
    var b = tf_mul(tf_sub(tf_add(q2, q1), _ONE), Float32(0.5))
    var root = tf_sqrt(tf_fma(b, b, q1))
    var t = tf_div(-q1, tf_add(b, root)) if b >= _ZERO else tf_sub(b, root)
    return _unit(tf_mul(tf_sqrt(tf_add(tf_add(_ONE, t), guard)), sest), tf_div(-z1, t), tf_div(-z2, tf_add(_ONE, t)))


def _rank(r: Span[Float32, MutUntrackedOrigin], k: Int, cols: Int, cond: Float32) -> Int:
    """xGELSY's rank of the k x cols upper trapezoid r, row-major."""
    if k == 0 or r[0] == _ZERO:
        return 0
    var most = abs(r[0])
    var least = most
    var x = List[Float32](length=k, fill=_ONE)  # the vector of the largest value's estimate
    var y = List[Float32](length=k, fill=_ONE)  # and of the smallest's
    for j in range(1, k):  # driver-loop: over R's columns, each from the estimates the one before left
        var for_least = _ZERO
        var for_most = _ZERO
        for i in range(j):  # small-loop(one column of R above its diagonal)
            var w = r[i * cols + j]
            for_least = tf_fma(y[i], w, for_least)
            for_most = tf_fma(x[i], w, for_most)
        var gamma = r[j * cols + j]
        var low = _smallest(least, for_least, gamma)
        var high = _largest(most, for_most, gamma)
        if not (tf_mul(high.value, cond) <= low.value) or low.value == _ZERO:
            return j
        for i in range(j):  # small-loop(the vectors' j words)
            y[i] = tf_mul(low.s, y[i])
            x[i] = tf_mul(high.s, x[i])
        y[j] = low.c
        x[j] = high.c
        least = low.value
        most = high.value
    return k


def _solved(mut kit: LinKit, triangle: Int, right: Int) raises -> Int:
    var singular = False
    var y = kit.gesv(triangle, right, singular)
    if singular:
        raise Error("LinAlgError: mojolearn.linalg.lstsq: the triangle of the pivoted factorization is singular")
    return y


def lstsq_pivoted(mut kit: LinKit, a: Int, b: Int, m: Int, n: Int, nrhs: Int, cond: Float32, mut rank: Int) raises -> Int:
    """x (n x nrhs) of the m x n matrix at address a and the m x nrhs right sides at b, and the rank (module note)."""
    var order = linalg_pivot_order(kit, a, m, n, False)
    var given = kit.borrow(a, m, n)
    var right = kit.borrow(b, m, nrhs)
    return lstsq_pivoted_on(kit, given, right, order, m, n, nrhs, cond, rank)


def lstsq_pivoted_on(
    mut kit: LinKit, given: Int, right: Int, order: List[Int32], m: Int, n: Int, nrhs: Int, cond: Float32, mut rank: Int
) raises -> Int:
    """`lstsq_pivoted` of the kit's matrices `given` and `right`, the column order found. R's words come to the host, where
    the rank is estimated, on every call."""
    var k = min(m, n)
    var index = linalg_order_row(kit, order, n)
    var turned = kit.take_cols_m(given, index, n)
    var tau = 0
    var h = kit.geqrf(turned, tau)
    var r = kit.triu(h, k)
    rank = _rank(fn_lent[DType.float32](kit.addr(r), k * n), k, n, cond)
    if rank == 0:
        return kit.zeros(n, nrhs)
    var q = kit.orgqr(h, tau, rank)
    var c = kit.mm(q, right, ta=True)
    var top = kit.triu(h, rank)
    var y: Int
    if rank == n:
        y = _solved(kit, top, c)
    else:
        var tall = kit.transpose(top)
        var tau2 = 0
        var h2 = kit.geqrf(tall, tau2)
        var t = kit.triu(h2, rank)
        var z = kit.orgqr(h2, tau2, rank)
        var lower = kit.transpose(t)
        var u = _solved(kit, lower, c)
        y = kit.mm(z, u)
    var back = List[Int32](length=n, fill=Int32(0))
    for j in range(n):  # driver-loop: over the matrix's columns, one index each
        back[Int(order[j])] = Int32(j)
    var place = linalg_order_row(kit, back, n)
    return kit.take_rows(y, place)
