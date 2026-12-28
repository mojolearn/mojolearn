# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""FACTORIZATIONS OF COMPLEX MATRICES (lane w797, 2026-12-23): complex Householder QR, the Hessenberg reduction, the
single-shift QR iteration to the Schur form, the QZ iteration of a complex pencil, the order of either form, and the
singular value decomposition by one-sided Jacobi rotations, float32, one matrix (or one pencil) at a time, the same
functions on the host's cores and on the GPU (run by decomposition/cplx_run.mojo). Searched before adding:
decomposition/eig_general_cells.mojo, qz_cells.mojo and qz_form_cells.mojo hold the REAL problem's bodies (double shifts, 2 x
2 blocks, orthogonal factors); a complex matrix has none of its blocks and other arithmetic, so it has its own kernels and the
real ones do not change.

Matrices are row major, a word a (re, im) pair. A LINE is words `stride` pairs apart: a column (stride n) or a row (1).

  reflector  H = I - tau v v^H, tau REAL, so H is its own inverse: H x = beta e_1 with beta = -(x_0 / |x_0|) ||x||. (LAPACK
             larfg takes a complex tau to make beta real; here the diagonal's phase is taken out once, at the end.)
  rotation   [[c, s], [-conj(s), c]], c real and not negative (LAPACK lartg)
  STEP       one entry of an iteration's list: a rotation of rows k, k + 1 (from the left) and one of columns k, k + 1 (from
             the right). The Schur form's right rotation is its left one's inverse; the pencil has two of its own.
  schur      A = Z T Z^H: n - 2 reflectors from both sides, then sweeps of steps: the first rotation is that of the first
             column of T - shift, each next one takes the entry the last one left below the subdiagonal (LAPACK lahqr)
  pencil     A = Q S Z^H, B = Q P Z^H: B = Q P by reflectors, A made Hessenberg by rotations of rows found from one column and
             the rotations of columns that keep P triangular (qz_cells.mojo's `reduce`), then sweeps; an eigenvalue whose P
             entry is negligible is split off at the top or at the bottom of its block (EISPACK qzit)
  order      a wanted eigenvalue moved up past its neighbours, one step each (LAPACK trexc, tgex2)
  svd        the columns of A turned in pairs until every two are orthogonal (Hestenes); their lengths are the singular
             values, the turns' product V

A SWEEP IN BATCHES, and what each line still owes after it, are eig_general_cells.mojo's: a step touches two rows and two
columns instead of three, so a batch's window ends one column earlier. The shifts and deflation tests are LAPACK's
(lahqr, hgeqz); an exceptional shift on every 10th sweep without a deflation, at most 30 max(10, n) sweeps an eigenvalue. A
sweep starts at its block's top: lahqr's search for two small entries in a row, which only shortens a sweep, is not made.
A HERMITIAN matrix has its own algorithm (cplx_eigh_run.mojo) on this file's reflector.
Every arithmetic step is a flushed, pinned operation (`tf_*`) in one order. No launch, no allocation and no state here."""
from decomposition.eig_general_cells import (
    CF, GE_CONVERGED, GE_EPS, GE_FAILED, GE_NONE, GE_SMALL, GE_STEPS, GE_ST_BOTTOM, GE_ST_DEFL, GE_ST_DONE, GE_ST_ITS,
    GE_ST_KIND, GE_ST_START, GE_ST_TOP, GE_ST_WIN, GE_SWEEP, QF, ge_first_owed, ge_hypot, _abs1, _ge_cdiv, _ge_mulsub,
)
from decomposition.qz_cells import GQ_BOTTOM, GQ_TOP
from decomposition.schur_order_cells import (
    SO_ACCEPT, SO_AT, SO_COUNT, SO_CURSOR, SO_DEST, SO_DONE, SO_FINISHED, SO_IUC, SO_LHP, SO_REFUSED, SO_RHP, SO_SDIM,
    SO_SWAPS, SO_WINDOW,
)
from decomposition.tri_wave_cells import tw_csqrt, _cadd, _csub
from x_decomp.cells import F32Ptr, I32Ptr
from x_decomp.eigh_tridiag_cells import tf_add, tf_sub, tf_mul, tf_fma, tf_div, tf_sqrt, tf_ldexp
from core.block_barrier import team_barrier as dev_barrier

#: float32 words of a step: the row rotation (c, re s, im s), then the column rotation
comptime CX_STEP = 6

#: `cx_lead_of`: 1 - 2^-18
comptime CX_LEAD_NEAR = Float32(0.99999618530273438)
#: `cx_house`: a column below 2^-40 is lifted by 2^84. Above it the squares that underflow are 2^-46 of the sum each; lifted,
#: the smallest normal number squares to 2^-84 and the largest column's words to 2^88
comptime CX_LOW = Float32(9.094947017729282e-13)
comptime CX_LIFT = 84

#: two columns are orthogonal when |x^H y| is at most this times ||x|| ||y|| (2^-20, the real Jacobi's)
comptime CX_SVD_TOL = Float32(9.5367431640625e-07)
#: sweeps of the Jacobi iteration at most (it converges quadratically: some ten at any order that fits)
comptime CX_SVD_SWEEPS = 60

#: the order's state words: schur_order_cells.mojo's SO_* up to SO_SDIM, then the row the last round's eigenvalue ended at
comptime CX_ORDER_FIRST = SO_SDIM + 1
comptime CX_ORDER_STATE = CX_ORDER_FIRST + 1


@always_inline
def cx_work_words(n: Int) -> Int:
    """The float32 work words of one problem of order n: a sweep's steps, the start pair (4 words), the pencil's two
    thresholds; the reduction keeps its reflector and tau, and the pencil's its rotations, there."""
    return CX_STEP * n + 8


@always_inline
def cx_at(x: F32Ptr, i: Int) -> CF:
    return CF(x.unsafe_load(2 * i), x.unsafe_load(2 * i + 1))


@always_inline
def cx_put(x: F32Ptr, i: Int, z: CF):
    x.unsafe_store(2 * i, z[0])
    x.unsafe_store(2 * i + 1, z[1])


@always_inline
def cx_conj(z: CF) -> CF:
    return CF(z[0], -z[1])


@always_inline
def cx_scale(c: Float32, z: CF) -> CF:
    return CF(tf_mul(c, z[0]), tf_mul(c, z[1]))


@always_inline
def cx_mul(a: CF, b: CF) -> CF:
    return CF(tf_fma(-a[1], b[1], tf_mul(a[0], b[0])), tf_fma(a[1], b[0], tf_mul(a[0], b[1])))


@always_inline
def cx_over(z: CF, r: Float32) -> CF:
    return CF(tf_div(z[0], r), tf_div(z[1], r))


@always_inline
def cx_size(z: CF) -> Float32:
    return ge_hypot(z[0], z[1])


@always_inline
def cx_phase(z: CF) -> CF:
    """z / |z|, 1 for a zero."""
    var r = cx_size(z)
    if r == Float32(0.0):
        return CF(Float32(1.0), Float32(0.0))
    return cx_over(z, r)


@always_inline
def cx_lead_of(x: F32Ptr, stride: Int, count: Int) -> Int:
    """Which of `count` numbers leads: the first one whose size is within CX_LEAD_NEAR of the largest, so that two entries
    equal up to rounding do not trade places. 0 for zeros."""
    var most = Float32(0.0)
    for i in range(count):
        most = max(most, cx_size(cx_at(x, i * stride)))
    var least = tf_mul(most, CX_LEAD_NEAR)
    for i in range(count):
        if cx_size(cx_at(x, i * stride)) >= least:
            return i
    return 0


# ---------------------------------------------------------------- reflectors


@always_inline
def cx_house(h: F32Ptr, n: Int, rows: Int, col: Int, top: Int, v: F32Ptr, tau: F32Ptr):
    """The reflector that zeroes column `col` of the rows x n matrix h below row `top`: v[top] = 1, v[top + 1 ..], tau[0];
    the column's own answer (beta, then zeros) is written here. tau 0: nothing to zero. A column whose sum of squares would
    lose bits to underflow is found times 2^CX_LIFT, as larfg rescales one (v and tau do not depend on the scale)."""
    var xn2 = Float32(0.0)
    var most = Float32(0.0)
    for i in range(top + 1, rows):
        var x = cx_at(h, i * n + col)
        most = max(most, max(abs(x[0]), abs(x[1])))
        xn2 = tf_fma(x[1], x[1], tf_fma(x[0], x[0], xn2))
    var zero = CF(Float32(0.0), Float32(0.0))
    cx_put(v, top, CF(Float32(1.0), Float32(0.0)))
    if most == Float32(0.0):
        tau.unsafe_store(0, Float32(0.0))
        for i in range(top + 1, rows):
            cx_put(v, i, zero)
            cx_put(h, i * n + col, zero)
        return
    var a = cx_at(h, top * n + col)
    var lift = 0
    if most < CX_LOW and _abs1(a) < CX_LOW:
        lift = CX_LIFT
        a = CF(tf_ldexp(a[0], lift), tf_ldexp(a[1], lift))
        xn2 = Float32(0.0)
        for i in range(top + 1, rows):
            var x = cx_at(h, i * n + col)
            var re = tf_ldexp(x[0], lift)
            var im = tf_ldexp(x[1], lift)
            xn2 = tf_fma(im, im, tf_fma(re, re, xn2))
    var size = cx_size(a)
    var turn = cx_phase(a)
    var norm = tf_sqrt(tf_fma(size, size, xn2))
    var sum = tf_add(size, norm)
    tau.unsafe_store(0, tf_div(sum, norm))
    var by = cx_over(cx_conj(turn), sum)
    for i in range(top + 1, rows):
        var x = cx_at(h, i * n + col)
        if lift != 0:
            x = CF(tf_ldexp(x[0], lift), tf_ldexp(x[1], lift))
        cx_put(v, i, cx_mul(by, x))
        cx_put(h, i * n + col, zero)
    cx_put(h, top * n + col, cx_scale(tf_ldexp(-norm, -lift), turn))


@always_inline
def cx_house_line[ROW: Bool](x: F32Ptr, stride: Int, v: F32Ptr, tau: Float32, rows: Int, top: Int):
    """A column's words top .. rows - 1 become (I - tau v v^H) x; ROW: a row's become x (I - tau v v^H)."""
    var re = Float32(0.0)
    var im = Float32(0.0)
    for i in range(top, rows):
        var a = cx_at(v, i)
        var b = cx_at(x, i * stride)
        comptime if ROW:
            re = tf_fma(-a[1], b[1], tf_fma(a[0], b[0], re))
            im = tf_fma(a[1], b[0], tf_fma(a[0], b[1], im))
        else:
            re = tf_fma(a[1], b[1], tf_fma(a[0], b[0], re))
            im = tf_fma(-a[1], b[0], tf_fma(a[0], b[1], im))
    var s = CF(tf_mul(tau, re), tf_mul(tau, im))
    for i in range(top, rows):
        var a = cx_at(v, i)
        comptime if ROW:
            a = cx_conj(a)
        cx_put(x, i * stride, _ge_mulsub(cx_at(x, i * stride), s, a))


@always_inline
def cx_house_columns(h: F32Ptr, n: Int, v: F32Ptr, tau: Float32, rows: Int, top: Int, lo: Int, hi: Int, w: F32Ptr):
    """`cx_house_line[False]` of the columns lo .. hi - 1 together, one row at a time: the same operations on every word in
    the same order, read along the rows (the host's form). w: the running sums, a pair a column."""
    for c in range(2 * lo, 2 * hi):
        w.unsafe_store(c, Float32(0.0))
    for i in range(top, rows):
        var a = cx_at(v, i)
        var line = h.unsafe_offset(2 * i * n)
        for c in range(lo, hi):
            var b = cx_at(line, c)
            var s = cx_at(w, c)
            cx_put(w, c, CF(tf_fma(a[1], b[1], tf_fma(a[0], b[0], s[0])), tf_fma(-a[1], b[0], tf_fma(a[0], b[1], s[1]))))
    for c in range(lo, hi):
        cx_put(w, c, cx_scale(tau, cx_at(w, c)))
    for i in range(top, rows):
        var a = cx_at(v, i)
        var line = h.unsafe_offset(2 * i * n)
        for c in range(lo, hi):
            cx_put(line, c, _ge_mulsub(cx_at(line, c), cx_at(w, c), a))


@always_inline
def cx_r_unit(i: Int, n: Int, r: F32Ptr, turn: F32Ptr):
    """Row i of the triangular factor times the conjugate phase of its diagonal entry, which becomes real and not
    negative; the phase is kept for `cx_q_unit`."""
    var line = r.unsafe_offset(2 * i * n)
    var own = cx_at(line, i)
    var by = cx_phase(own)
    cx_put(turn, i, by)
    by = cx_conj(by)
    cx_put(line, i, CF(cx_size(own), Float32(0.0)))
    for c in range(i + 1, n):
        cx_put(line, c, cx_mul(by, cx_at(line, c)))


@always_inline
def cx_q_unit(i: Int, width: Int, count: Int, q: F32Ptr, turn: F32Ptr):
    """Row i of the unitary factor, its first `count` columns times their phases."""
    var line = q.unsafe_offset(2 * i * width)
    for c in range(count):
        cx_put(line, c, cx_mul(cx_at(turn, c), cx_at(line, c)))


# ---------------------------------------------------------------- rotations and steps


@always_inline
def cx_givens(f: CF, g: CF) -> QF:
    """(c, re s, im s, 0) with -conj(s) f + c g = 0 and c >= 0."""
    var ag = cx_size(g)
    if ag == Float32(0.0):
        return QF(Float32(1.0), Float32(0.0), Float32(0.0), Float32(0.0))
    var af = cx_size(f)
    if af == Float32(0.0):
        var u = cx_over(cx_conj(g), ag)
        return QF(Float32(0.0), u[0], u[1], Float32(0.0))
    var norm = ge_hypot(af, ag)
    var s = cx_mul(cx_over(f, af), cx_over(cx_conj(g), norm))
    return QF(tf_div(af, norm), s[0], s[1], Float32(0.0))


@always_inline
def cx_rot_line(x: F32Ptr, stride: Int, c: Float32, s: CF):
    """A line's first two words (a, b) become (c a + s b, c b - conj(s) a)."""
    var a = cx_at(x, 0)
    var b = cx_at(x, stride)
    cx_put(x, 0, CF(tf_fma(-s[1], b[1], tf_fma(s[0], b[0], tf_mul(c, a[0]))),
                    tf_fma(s[1], b[0], tf_fma(s[0], b[1], tf_mul(c, a[1])))))
    cx_put(x, stride, CF(tf_fma(-s[1], a[1], tf_fma(-s[0], a[0], tf_mul(c, b[0]))),
                         tf_fma(s[1], a[0], tf_fma(-s[0], a[1], tf_mul(c, b[1])))))


@always_inline
def _cx_keep(rec: F32Ptr, side: Int, c: Float32, s: CF):
    """A rotation into its step's record: side 0 the rows', 3 the columns'."""
    rec.unsafe_store(side, c)
    rec.unsafe_store(side + 1, s[0])
    rec.unsafe_store(side + 2, s[1])


@always_inline
def cx_rows_steps(x: F32Ptr, stride: Int, lo: Int, hi: Int, rf: F32Ptr):
    """The row rotations of steps lo .. hi - 1 on a column, in order."""
    for k in range(lo, hi):
        var rec = rf.unsafe_offset(CX_STEP * k)
        cx_rot_line(x.unsafe_offset(2 * k * stride), stride, rec.unsafe_load(0), CF(rec.unsafe_load(1), rec.unsafe_load(2)))


@always_inline
def cx_factor_steps(x: F32Ptr, lo: Int, hi: Int, rf: F32Ptr):
    """The inverses of the row rotations of steps lo .. hi - 1 on a row of Q, in order."""
    for k in range(lo, hi):
        var rec = rf.unsafe_offset(CX_STEP * k)
        cx_rot_line(x.unsafe_offset(2 * k), 1, rec.unsafe_load(0), CF(rec.unsafe_load(1), -rec.unsafe_load(2)))


@always_inline
def cx_columns_steps(x: F32Ptr, lo: Int, hi: Int, rf: F32Ptr):
    """The column rotations of steps lo .. hi - 1 on a row, in order."""
    for k in range(lo, hi):
        var rec = rf.unsafe_offset(CX_STEP * k)
        cx_rot_line(x.unsafe_offset(2 * k), 1, rec.unsafe_load(3), CF(rec.unsafe_load(4), rec.unsafe_load(5)))


@always_inline
def cx_rows_together(x: F32Ptr, n: Int, k0: Int, k1: Int, lo: Int, hi: Int, rf: F32Ptr):
    """`cx_rows_steps` of the columns lo .. hi - 1 together, one step at a time (the host's form)."""
    for k in range(k0, k1):
        var rec = rf.unsafe_offset(CX_STEP * k)
        var c = rec.unsafe_load(0)
        var s = CF(rec.unsafe_load(1), rec.unsafe_load(2))
        for j in range(lo, hi):
            cx_rot_line(x.unsafe_offset(2 * (k * n + j)), n, c, s)


@always_inline
def _cx_zeroing_columns(d: CF, e: CF) -> QF:
    """The column rotation of (k, k + 1) that makes the row's words (e, d) (0, r)."""
    var made = cx_givens(d, e)
    return QF(made[0], -made[1], made[2], Float32(0.0))


# ---------------------------------------------------------------- the pencil's reduction


@always_inline
def cx_left_chain(h: F32Ptr, n: Int, j: Int, rf: F32Ptr):
    """The rotations of rows i - 1, i, i = n - 1 .. j + 2, that zero H's column j below row j + 1, at steps i - 1. The
    column's own answer is written here."""
    var i = n - 1
    while i > j + 1:
        var f = cx_at(h, (i - 1) * n + j)
        var g = cx_at(h, i * n + j)
        var made = cx_givens(f, g)
        var s = CF(made[1], made[2])
        _cx_keep(rf.unsafe_offset(CX_STEP * (i - 1)), 0, made[0], s)
        cx_rot_line(h.unsafe_offset(2 * ((i - 1) * n + j)), n, made[0], s)
        cx_put(h, i * n + j, CF(Float32(0.0), Float32(0.0)))
        i -= 1


@always_inline
def cx_right_chain(t: F32Ptr, n: Int, j: Int, rf: F32Ptr):
    """The rotations of columns i - 1, i that zero T's entries (i, i - 1), i = n - 1 .. j + 2, at steps i - 1. Row i's
    diagonal entry is first taken through the rotation before, as `cx_reduce_right_unit` will."""
    var i = n - 1
    while i > j + 1:
        var d = cx_at(t, i * n + i)
        if i + 1 < n:
            # columns i, i + 1: the first word, c a + s b
            var rec = rf.unsafe_offset(CX_STEP * i)
            var s = CF(rec.unsafe_load(4), rec.unsafe_load(5))
            var b = cx_at(t, i * n + i + 1)
            var c = rec.unsafe_load(3)
            d = CF(tf_fma(-s[1], b[1], tf_fma(s[0], b[0], tf_mul(c, d[0]))),
                   tf_fma(s[1], b[0], tf_fma(s[0], b[1], tf_mul(c, d[1]))))
        var made = _cx_zeroing_columns(d, cx_at(t, i * n + i - 1))
        _cx_keep(rf.unsafe_offset(CX_STEP * (i - 1)), 3, made[0], CF(made[1], made[2]))
        i -= 1


@always_inline
def cx_reduce_left_unit(u: Int, n: Int, j: Int, h: F32Ptr, t: F32Ptr, q: F32Ptr, rf: F32Ptr):
    """Line u of the 3 n lines of a column's row rotations: column u of H, u - n of T, row u - 2 n of Q."""
    var row = u >= 2 * n
    var x = h.unsafe_offset(2 * u)
    var k = n - 2
    if row:
        x = q.unsafe_offset(2 * (u - 2 * n) * n)
    elif u >= n:
        # (a column of T is 0 below its diagonal)
        x = t.unsafe_offset(2 * (u - n))
        k = min(k, u - n)
    elif u <= j:
        return
    var stride = 1 if row else n
    while k > j:
        var rec = rf.unsafe_offset(CX_STEP * k)
        var im = rec.unsafe_load(2)
        cx_rot_line(x.unsafe_offset(2 * k * stride), stride, rec.unsafe_load(0), CF(rec.unsafe_load(1), -im if row else im))
        k -= 1


@always_inline
def cx_reduce_right_unit(u: Int, n: Int, j: Int, h: F32Ptr, t: F32Ptr, z: F32Ptr, rf: F32Ptr):
    """Line u of the 3 n lines of a column's column rotations: row u of H, u - n of T, u - 2 n of Z."""
    var x = h.unsafe_offset(2 * u * n)
    var last = j + 1
    if u >= 2 * n:
        x = z.unsafe_offset(2 * (u - 2 * n) * n)
    elif u >= n:
        x = t.unsafe_offset(2 * (u - n) * n)
        last = max(j + 1, u - n - 1)
    var k = n - 2
    while k >= last:
        var rec = rf.unsafe_offset(CX_STEP * k)
        cx_rot_line(x.unsafe_offset(2 * k), 1, rec.unsafe_load(3), CF(rec.unsafe_load(4), rec.unsafe_load(5)))
        k -= 1
    if u >= n and u < 2 * n and u - n > j + 1:
        cx_put(x, u - n - 1, CF(Float32(0.0), Float32(0.0)))


@always_inline
def cx_thresholds(hs: F32Ptr, ts: F32Ptr, n: Int, rf: F32Ptr):
    """eps times the Frobenius norms of H and T, from their rows' sums of squares."""
    var a = Float32(0.0)
    var b = Float32(0.0)
    for r in range(n):
        a = tf_add(a, hs.unsafe_load(r))
        b = tf_add(b, ts.unsafe_load(r))
    rf.unsafe_store(CX_STEP * n + 4, tf_mul(GE_EPS, tf_sqrt(a)))
    rf.unsafe_store(CX_STEP * n + 5, tf_mul(GE_EPS, tf_sqrt(b)))


# ---------------------------------------------------------------- the iteration


@always_inline
def cx_shift(a: CF, b: CF, c: CF, d: CF) -> CF:
    """The eigenvalue of [[a, b], [c, d]] nearer d (LAPACK lahqr's Wilkinson shift)."""
    var u = cx_mul(tw_csqrt(b), tw_csqrt(c))
    var s = _abs1(u)
    if s == Float32(0.0):
        return d
    var x = cx_scale(Float32(0.5), _csub(a, d))
    var sx = _abs1(x)
    s = max(s, sx)
    var xs = cx_over(x, s)
    var us = cx_over(u, s)
    var y = cx_scale(s, tw_csqrt(_cadd(cx_mul(xs, xs), cx_mul(us, us))))
    if sx > Float32(0.0) and tf_fma(x[0], y[0], tf_mul(x[1], y[1])) < Float32(0.0):
        y = CF(-y[0], -y[1])
    return _ge_mulsub(d, u, _ge_cdiv(u, _cadd(x, y)))


@always_inline
def _cx_deflate(h: F32Ptr, n: Int, bottom: Int) -> Int:
    """The top row of the unreduced block that ends at row `bottom` (LAPACK lahqr's small subdiagonal test); the entry
    beside it is set to zero."""
    var k = bottom
    while k > 0:
        var sub = _abs1(cx_at(h, k * n + k - 1))
        if sub <= GE_SMALL:
            break
        var hkk = cx_at(h, k * n + k)
        var hll = cx_at(h, (k - 1) * n + k - 1)
        var tst = tf_add(_abs1(hll), _abs1(hkk))
        if tst == Float32(0.0):
            if k >= 2:
                tst = tf_add(tst, _abs1(cx_at(h, (k - 1) * n + k - 2)))
            if k + 1 < n:
                tst = tf_add(tst, _abs1(cx_at(h, (k + 1) * n + k)))
        if sub <= tf_mul(GE_EPS, tst):
            var sup = _abs1(cx_at(h, (k - 1) * n + k))
            var ab = max(sub, sup)
            var ba = min(sub, sup)
            var gap = _abs1(_csub(hll, hkk))
            var aa = max(_abs1(hkk), gap)
            var bb = min(_abs1(hkk), gap)
            var s = tf_add(aa, ab)
            if tf_mul(ba, tf_div(ab, s)) <= max(GE_SMALL, tf_mul(GE_EPS, tf_mul(bb, tf_div(aa, s)))):
                break
        k -= 1
    if k > 0:
        cx_put(h, k * n + k - 1, CF(Float32(0.0), Float32(0.0)))
    return k


@always_inline
def _cx_diagonal(t: F32Ptr, n: Int, i: Int, btol: Float32) -> CF:
    """T's diagonal entry i, a negligible one raised to the threshold (only the shift and the start divide by it)."""
    var d = cx_at(t, i * n + i)
    var least = max(btol, GE_SMALL)
    return CF(least, Float32(0.0)) if cx_size(d) < least else d


@always_inline
def cx_start[PENCIL: Bool](h: F32Ptr, t: F32Ptr, n: Int, top: Int, bottom: Int, defl: Int, btol: Float32, start: F32Ptr):
    """The pair the sweep's first rotation is made of: the first column of T - shift (of H T^-1 - shift for a pencil), up
    to a factor, at `start`."""
    var p = bottom - 1
    var a = cx_at(h, p * n + p)
    var b = cx_at(h, p * n + bottom)
    var c = cx_at(h, bottom * n + p)
    var d = cx_at(h, bottom * n + bottom)
    var first = cx_at(h, top * n + top)
    var below = cx_at(h, (top + 1) * n + top)
    comptime if PENCIL:
        var t1 = _cx_diagonal(t, n, p, btol)
        var t2 = _cx_diagonal(t, n, bottom, btol)
        var beside = cx_at(t, p * n + bottom)
        a = _ge_cdiv(a, t1)
        c = _ge_cdiv(c, t1)
        b = _ge_cdiv(_ge_mulsub(b, a, beside), t2)
        d = _ge_cdiv(_ge_mulsub(d, c, beside), t2)
        var lead = _cx_diagonal(t, n, top, btol)
        first = _ge_cdiv(first, lead)
        below = _ge_cdiv(below, lead)
    var shift: CF
    if defl % 20 == 0:
        # exceptional, from the bottom
        shift = CF(tf_fma(Float32(0.75), _abs1(c), d[0]), d[1])
    elif defl % 10 == 0:
        # exceptional, from the top
        shift = CF(tf_fma(Float32(0.75), _abs1(below), first[0]), first[1])
    else:
        shift = cx_shift(a, b, c, d)
    cx_put(start, 0, _csub(first, shift))
    cx_put(start, 1, below)


@always_inline
def cx_advance[PENCIL: Bool](h: F32Ptr, t: F32Ptr, n: Int, st: I32Ptr, rf: F32Ptr):
    """One decision of the iteration, by one thread: every eigenvalue that stands alone at the bottom split off, then the
    next sweep (GE_SWEEP), an infinite eigenvalue of a pencil split off (GQ_TOP, GQ_BOTTOM), or the end."""
    var bottom = Int(st.unsafe_load(GE_ST_BOTTOM))
    var defl = Int(st.unsafe_load(GE_ST_DEFL))
    var its = Int(st.unsafe_load(GE_ST_ITS))
    var atol = Float32(0.0)
    var btol = Float32(0.0)
    comptime if PENCIL:
        atol = max(rf.unsafe_load(CX_STEP * n + 4), GE_SMALL)
        btol = rf.unsafe_load(CX_STEP * n + 5)
    var zero = CF(Float32(0.0), Float32(0.0))
    var kind = GE_NONE
    while True:
        if bottom < 0:
            st.unsafe_store(GE_ST_DONE, Int32(GE_CONVERGED))
            break
        var top = bottom
        comptime if PENCIL:
            while top > 0:
                if cx_size(cx_at(h, top * n + top - 1)) <= atol:
                    cx_put(h, top * n + top - 1, zero)
                    break
                top -= 1
        else:
            top = _cx_deflate(h, n, bottom)
        if top == bottom:
            comptime if PENCIL:
                if cx_size(cx_at(t, bottom * n + bottom)) <= btol:
                    cx_put(t, bottom * n + bottom, zero)
            bottom -= 1
            defl = 0
            its = 0
            continue
        st.unsafe_store(GE_ST_TOP, Int32(top))
        st.unsafe_store(GE_ST_WIN, Int32(bottom))
        st.unsafe_store(GE_ST_START, Int32(top))
        comptime if PENCIL:
            if cx_size(cx_at(t, top * n + top)) <= btol:
                # rows top, top + 1: H's entry below the diagonal becomes 0, T's column top stays 0
                var made = cx_givens(cx_at(h, top * n + top), cx_at(h, (top + 1) * n + top))
                var s = CF(made[1], made[2])
                _cx_keep(rf.unsafe_offset(CX_STEP * top), 0, made[0], s)
                cx_rot_line(h.unsafe_offset(2 * (top * n + top)), n, made[0], s)
                cx_put(h, (top + 1) * n + top, zero)
                cx_put(t, top * n + top, zero)
                kind = GQ_TOP
                break
            if cx_size(cx_at(t, bottom * n + bottom)) <= btol:
                # columns bottom - 1, bottom: H's entry left of the diagonal becomes 0, T's row bottom stays 0
                var made = _cx_zeroing_columns(cx_at(h, bottom * n + bottom), cx_at(h, bottom * n + bottom - 1))
                var s = CF(made[1], made[2])
                _cx_keep(rf.unsafe_offset(CX_STEP * (bottom - 1)), 3, made[0], s)
                cx_rot_line(h.unsafe_offset(2 * (bottom * n + bottom - 1)), 1, made[0], s)
                cx_put(h, bottom * n + bottom - 1, zero)
                cx_put(t, bottom * n + bottom, zero)
                kind = GQ_BOTTOM
                break
        if its >= 30 * max(10, n):
            st.unsafe_store(GE_ST_DONE, Int32(GE_FAILED))
            break
        its += 1
        defl += 1
        cx_start[PENCIL](h, t, n, top, bottom, defl, btol, rf.unsafe_offset(CX_STEP * n))
        kind = GE_SWEEP
        break
    st.unsafe_store(GE_ST_BOTTOM, Int32(bottom))
    st.unsafe_store(GE_ST_DEFL, Int32(defl))
    st.unsafe_store(GE_ST_ITS, Int32(its))
    st.unsafe_store(GE_ST_KIND, Int32(kind))


@always_inline
def cx_chase[PENCIL: Bool](h: F32Ptr, t: F32Ptr, n: Int, k0: Int, k1: Int, top: Int, bottom: Int, rf: F32Ptr):
    """One batch of a sweep, by one thread: steps k0 .. k1 - 1 (k1 <= bottom), each applied to the columns up to k1 and to
    the rows from k0 down, which are all the words the batch's own steps read."""
    var zero = CF(Float32(0.0), Float32(0.0))
    for k in range(k0, k1):
        var f = cx_at(rf.unsafe_offset(CX_STEP * n), 0)
        var g = cx_at(rf.unsafe_offset(CX_STEP * n), 1)
        if k > top:
            f = cx_at(h, k * n + k - 1)
            g = cx_at(h, (k + 1) * n + k - 1)
        var made = cx_givens(f, g)
        var c = made[0]
        var s = CF(made[1], made[2])
        var rec = rf.unsafe_offset(CX_STEP * k)
        _cx_keep(rec, 0, c, s)
        if k > top:
            cx_rot_line(h.unsafe_offset(2 * (k * n + k - 1)), n, c, s)
            cx_put(h, (k + 1) * n + k - 1, zero)
        for j in range(k, k1 + 1):
            cx_rot_line(h.unsafe_offset(2 * (k * n + j)), n, c, s)
            comptime if PENCIL:
                cx_rot_line(t.unsafe_offset(2 * (k * n + j)), n, c, s)
        s = cx_conj(s)
        comptime if PENCIL:
            made = _cx_zeroing_columns(cx_at(t, (k + 1) * n + k + 1), cx_at(t, (k + 1) * n + k))
            c = made[0]
            s = CF(made[1], made[2])
            for r in range(k0, k + 2):
                cx_rot_line(t.unsafe_offset(2 * (r * n + k)), 1, c, s)
            cx_put(t, (k + 1) * n + k, zero)
        _cx_keep(rec, 3, c, s)
        for r in range(k0, min(k + 2, bottom) + 1):
            cx_rot_line(h.unsafe_offset(2 * (r * n + k)), 1, c, s)


@always_inline
def cx_round[PENCIL: Bool](tid: Int, nt: Int, h: F32Ptr, t: F32Ptr, n: Int, st: I32Ptr, rf: F32Ptr):
    """One round, run by the `nt` threads of one GPU block (the host runs the same functions: cplx_run.mojo
    `_host_iterate`): the lead's decision, then, for a sweep, its batches on the active window's columns, two barriers
    each. `cx_far_unit` applies the rest."""
    if st.unsafe_load(GE_ST_DONE) != Int32(0):
        return
    dev_barrier()
    if tid == 0:
        cx_advance[PENCIL](h, t, n, st, rf)
    dev_barrier()
    if st.unsafe_load(GE_ST_KIND) != Int32(GE_SWEEP):
        return
    var top = Int(st.unsafe_load(GE_ST_TOP))
    var bottom = Int(st.unsafe_load(GE_ST_WIN))
    var k0 = top
    while k0 < bottom:
        var k1 = min(k0 + GE_STEPS, bottom)
        if tid == 0:
            cx_chase[PENCIL](h, t, n, k0, k1, top, bottom, rf)
        dev_barrier()
        var c = k1 + 1 + tid
        while c <= bottom:
            cx_rows_steps(h.unsafe_offset(2 * c), n, k0, k1, rf)
            comptime if PENCIL:
                cx_rows_steps(t.unsafe_offset(2 * c), n, k0, k1, rf)
            c += nt
        dev_barrier()
        k0 = k1


@always_inline
def cx_lines[PENCIL: Bool](n: Int) -> Int:
    """The lines `cx_far_unit` counts: columns, rows, the rows of Z, and a pencil's rows of Q."""
    comptime if PENCIL:
        return 4 * n
    else:
        return 3 * n


@always_inline
def cx_far_unit[PENCIL: Bool, K: Int](u: Int, n: Int, h: F32Ptr, t: F32Ptr, z: F32Ptr, q: F32Ptr, st: I32Ptr, rf: F32Ptr):
    """Line u of the lines a round still owes: column u of H (and T), row u - n of them, row u - 2 n of Z, row u - 3 n of
    Q. K: the steps of the sweep's batches."""
    var kind = Int(st.unsafe_load(GE_ST_KIND))
    if kind == GE_NONE:
        return
    var top = Int(st.unsafe_load(GE_ST_TOP))
    var bottom = Int(st.unsafe_load(GE_ST_WIN))
    if u < n:
        if kind == GE_SWEEP and u > bottom:
            cx_rows_steps(h.unsafe_offset(2 * u), n, top, bottom, rf)
            comptime if PENCIL:
                cx_rows_steps(t.unsafe_offset(2 * u), n, top, bottom, rf)
        elif kind == GQ_TOP and u > top:
            cx_rows_steps(h.unsafe_offset(2 * u), n, top, top + 1, rf)
            cx_rows_steps(t.unsafe_offset(2 * u), n, top, top + 1, rf)
    elif u < 2 * n:
        var r = u - n
        if kind == GE_SWEEP and r <= bottom:
            var lo = ge_first_owed[K](r, top)
            cx_columns_steps(h.unsafe_offset(2 * r * n), lo, bottom, rf)
            comptime if PENCIL:
                cx_columns_steps(t.unsafe_offset(2 * r * n), lo, bottom, rf)
        elif kind == GQ_BOTTOM and r < bottom:
            cx_columns_steps(h.unsafe_offset(2 * r * n), bottom - 1, bottom, rf)
            cx_columns_steps(t.unsafe_offset(2 * r * n), bottom - 1, bottom, rf)
    elif u < 3 * n:
        var x = z.unsafe_offset(2 * (u - 2 * n) * n)
        if kind == GE_SWEEP:
            cx_columns_steps(x, top, bottom, rf)
        elif kind == GQ_BOTTOM:
            cx_columns_steps(x, bottom - 1, bottom, rf)
    else:
        var x = q.unsafe_offset(2 * (u - 3 * n) * n)
        if kind == GE_SWEEP:
            cx_factor_steps(x, top, bottom, rf)
        elif kind == GQ_TOP:
            cx_factor_steps(x, top, top + 1, rf)


# ---------------------------------------------------------------- the order


@always_inline
def cx_wanted[PENCIL: Bool](h: F32Ptr, t: F32Ptr, n: Int, k: Int, sort: Int, shift: Int) -> Bool:
    """Whether eigenvalue k meets the condition. A pencil's is alpha / beta times 2^shift, with SciPy's rules (ordqz's
    _lhp, _rhp, _iuc, _ouc): beta 0 meets none but 'ouc', and that one unless alpha is 0 too."""
    var a = cx_at(h, k * n + k)
    var re = a[0]
    var size = tf_ldexp(cx_size(a), shift)
    var unit = Float32(1.0)
    comptime if PENCIL:
        var b = cx_at(t, k * n + k)
        unit = cx_size(b)
        if unit == Float32(0.0):
            return sort != SO_LHP and sort != SO_RHP and sort != SO_IUC and size > Float32(0.0)
        re = tf_fma(a[0], b[0], tf_mul(a[1], b[1]))
        if sort == SO_RHP:
            return re > Float32(0.0)
        if sort == SO_IUC:
            return size < unit
    if sort == SO_LHP:
        return re < Float32(0.0)
    if sort == SO_RHP:
        return re >= Float32(0.0)
    return size <= unit if sort == SO_IUC else size > unit


@always_inline
def cx_swap[PENCIL: Bool](h: F32Ptr, t: F32Ptr, n: Int, k: Int, rec: F32Ptr) -> Bool:
    """The step that exchanges the eigenvalues at k and k + 1, from their 2 x 2 blocks alone; False when a pencil's
    exchange would leave more than SO_ACCEPT eps of the block below its diagonal."""
    var a11 = cx_at(h, k * n + k)
    var a12 = cx_at(h, k * n + k + 1)
    var a22 = cx_at(h, (k + 1) * n + k + 1)
    # the null vector (-m12, m11) of the first row of beta A - alpha B, (alpha, beta) the lower eigenvalue
    var m11 = _csub(a11, a22)
    var m12 = a12
    comptime if PENCIL:
        var b11 = cx_at(t, k * n + k)
        var b12 = cx_at(t, k * n + k + 1)
        var b22 = cx_at(t, (k + 1) * n + k + 1)
        m11 = _ge_mulsub(cx_mul(b22, a11), a22, b11)
        m12 = _ge_mulsub(cx_mul(b22, a12), a22, b12)
    var made = cx_givens(CF(-m12[0], -m12[1]), m11)
    var c = made[0]
    var s = CF(made[1], -made[2])
    if _abs1(m11) == Float32(0.0) and _abs1(m12) == Float32(0.0):
        # the same eigenvalue twice, and no coupling: the columns exchanged
        c = Float32(0.0)
        s = CF(Float32(1.0), Float32(0.0))
    _cx_keep(rec, 3, c, s)
    comptime if PENCIL:
        var b11 = cx_at(t, k * n + k)
        var b12 = cx_at(t, k * n + k + 1)
        var b22 = cx_at(t, (k + 1) * n + k + 1)
        # the first columns after the rotation: (c x11 + s x12, s x22)
        var f = _cadd(cx_scale(c, a11), cx_mul(s, a12))
        var g = cx_mul(s, a22)
        var p = _cadd(cx_scale(c, b11), cx_mul(s, b12))
        var r = cx_mul(s, b22)
        var by_a = tf_add(_abs1(f), _abs1(g)) >= tf_add(_abs1(p), _abs1(r))
        var left = cx_givens(f, g) if by_a else cx_givens(p, r)
        var ls = CF(left[1], left[2])
        _cx_keep(rec, 0, left[0], ls)
        # what the other matrix keeps below the diagonal: c y - conj(s) x
        var x = p if by_a else f
        var y = r if by_a else g
        var rest = _abs1(_ge_mulsub(cx_scale(left[0], y), cx_conj(ls), x))
        var most = max(max(_abs1(b11), _abs1(b12)), _abs1(b22))
        if not by_a:
            most = max(max(_abs1(a11), _abs1(a12)), _abs1(a22))
        return rest <= tf_mul(SO_ACCEPT * GE_EPS, most)
    else:
        _cx_keep(rec, 0, c, cx_conj(s))
        return True


@always_inline
def cx_order_advance[PENCIL: Bool](h: F32Ptr, t: F32Ptr, n: Int, sort: Int, shift: Int, st: I32Ptr, rf: F32Ptr):
    """One round of the order, by one thread: the next wanted eigenvalue that is not in its place (or the one on its way)
    moved up past at most SO_SWAPS neighbours, on the rows and columns from the highest one reached to where it stood
    (SO_WINDOW, SO_AT + SO_COUNT afterwards)."""
    st.unsafe_store(SO_COUNT, Int32(0))
    if st.unsafe_load(SO_DONE) != Int32(0):
        return
    var dest = Int(st.unsafe_load(SO_DEST))
    var cursor = Int(st.unsafe_load(SO_CURSOR))
    var at = Int(st.unsafe_load(SO_AT))
    if at < 0:
        while cursor < n:
            if cx_wanted[PENCIL](h, t, n, cursor, sort, shift):
                if cursor != dest:
                    at = cursor
                    break
                dest += 1
            cursor += 1
        if at < 0:
            st.unsafe_store(SO_SDIM, Int32(dest))
            st.unsafe_store(SO_DONE, Int32(SO_FINISHED))
            return
    var from_row = at
    var window = max(dest, at - SO_SWAPS)
    var zero = CF(Float32(0.0), Float32(0.0))
    while at > window:
        var k = at - 1
        var rec = rf.unsafe_offset(CX_STEP * k)
        if not cx_swap[PENCIL](h, t, n, k, rec):
            st.unsafe_store(SO_DONE, Int32(SO_REFUSED))
            break
        for j in range(k, from_row + 1):
            cx_rows_steps(h.unsafe_offset(2 * j), n, k, k + 1, rf)
            comptime if PENCIL:
                cx_rows_steps(t.unsafe_offset(2 * j), n, k, k + 1, rf)
        for r in range(window, k + 2):
            cx_columns_steps(h.unsafe_offset(2 * r * n), k, k + 1, rf)
            comptime if PENCIL:
                cx_columns_steps(t.unsafe_offset(2 * r * n), k, k + 1, rf)
        cx_put(h, (k + 1) * n + k, zero)
        comptime if PENCIL:
            cx_put(t, (k + 1) * n + k, zero)
        at = k
    st.unsafe_store(SO_COUNT, Int32(from_row - at))
    st.unsafe_store(SO_WINDOW, Int32(window))
    st.unsafe_store(CX_ORDER_FIRST, Int32(at))
    if at == dest:
        dest += 1
        cursor += 1
        at = -1
    st.unsafe_store(SO_DEST, Int32(dest))
    st.unsafe_store(SO_CURSOR, Int32(cursor))
    st.unsafe_store(SO_AT, Int32(at))


@always_inline
def cx_order_far_unit[PENCIL: Bool](u: Int, n: Int, h: F32Ptr, t: F32Ptr, z: F32Ptr, q: F32Ptr, st: I32Ptr, rf: F32Ptr):
    """Line u (`cx_far_unit`'s numbering) of what an order's round owes: its steps from the bottom up."""
    var count = Int(st.unsafe_load(SO_COUNT))
    if count == 0:
        return
    var first = Int(st.unsafe_load(CX_ORDER_FIRST))
    var k = first + count - 1
    if u < n:
        if u <= first + count:
            return
        while k >= first:
            cx_rows_steps(h.unsafe_offset(2 * u), n, k, k + 1, rf)
            comptime if PENCIL:
                cx_rows_steps(t.unsafe_offset(2 * u), n, k, k + 1, rf)
            k -= 1
    elif u < 2 * n:
        var r = u - n
        if r >= Int(st.unsafe_load(SO_WINDOW)):
            return
        while k >= first:
            cx_columns_steps(h.unsafe_offset(2 * r * n), k, k + 1, rf)
            comptime if PENCIL:
                cx_columns_steps(t.unsafe_offset(2 * r * n), k, k + 1, rf)
            k -= 1
    elif u < 3 * n:
        while k >= first:
            cx_columns_steps(z.unsafe_offset(2 * (u - 2 * n) * n), k, k + 1, rf)
            k -= 1
    else:
        while k >= first:
            cx_factor_steps(q.unsafe_offset(2 * (u - 3 * n) * n), k, k + 1, rf)
            k -= 1


@always_inline
def cx_turns_unit(j: Int, n: Int, t: F32Ptr, turn: F32Ptr):
    """The factor of column j that makes T's diagonal entry real and not negative (LAPACK hgeqz's form)."""
    cx_put(turn, j, cx_conj(cx_phase(cx_at(t, j * n + j))))


@always_inline
def cx_turn_row_unit(u: Int, n: Int, h: F32Ptr, t: F32Ptr, z: F32Ptr, turn: F32Ptr):
    """Row u of H, u - n of T, u - 2 n of Z, every column times its factor."""
    var x = h.unsafe_offset(2 * u * n)
    var own = -1
    if u >= 2 * n:
        x = z.unsafe_offset(2 * (u - 2 * n) * n)
    elif u >= n:
        own = u - n
        x = t.unsafe_offset(2 * own * n)
    for j in range(n):
        if j == own:
            cx_put(x, j, CF(cx_size(cx_at(x, j)), Float32(0.0)))
        else:
            cx_put(x, j, cx_mul(cx_at(turn, j), cx_at(x, j)))


# ---------------------------------------------------------------- the singular values


@always_inline
def cx_pair_of(t: Int, round: Int, side: Int) -> SIMD[DType.int64, 2]:
    """Pair t of round `round` of a tournament of `side` players (even): side - 1 rounds of side / 2 pairs meet every two
    once; the smaller number first."""
    var ring = side - 1
    var a = (round + t) % ring
    var b = ring if t == 0 else (round + ring - t) % ring
    return SIMD[DType.int64, 2](Int64(min(a, b)), Int64(max(a, b)))


@always_inline
def cx_jacobi_unit(t: Int, round: Int, side: Int, n: Int, m: Int, w: F32Ptr, v: F32Ptr, moved: I32Ptr):
    """Pair t of a round: columns p and q of A (rows of w, m words each) made orthogonal, the same turn on V's (rows of v,
    n words); moved[t] = 1 when they were not."""
    var pair = cx_pair_of(t, round, side)
    var p = Int(pair[0])
    var q = Int(pair[1])
    if q >= n:
        return
    var x = w.unsafe_offset(2 * p * m)
    var y = w.unsafe_offset(2 * q * m)
    var xx = Float32(0.0)
    var yy = Float32(0.0)
    var re = Float32(0.0)
    var im = Float32(0.0)
    for i in range(m):
        var a = cx_at(x, i)
        var b = cx_at(y, i)
        xx = tf_fma(a[1], a[1], tf_fma(a[0], a[0], xx))
        yy = tf_fma(b[1], b[1], tf_fma(b[0], b[0], yy))
        re = tf_fma(a[1], b[1], tf_fma(a[0], b[0], re))
        im = tf_fma(-a[1], b[0], tf_fma(a[0], b[1], im))
    var cross = ge_hypot(re, im)
    if cross == Float32(0.0) or cross <= tf_mul(CX_SVD_TOL, tf_mul(tf_sqrt(xx), tf_sqrt(yy))):
        return
    moved.unsafe_store(t, Int32(1))
    var zeta = tf_div(tf_mul(Float32(0.5), tf_sub(yy, xx)), cross)
    var root = ge_hypot(Float32(1.0), zeta)
    var tan = tf_div(Float32(1.0), tf_add(abs(zeta), root))
    if zeta < Float32(0.0):
        tan = -tan
    var c = tf_div(Float32(1.0), ge_hypot(Float32(1.0), tan))
    var sn = tf_mul(c, tan)
    # x' = c x - sn conj(e) y, y' = sn x + c conj(e) y with e = x^H y / |x^H y|
    var back = CF(tf_div(re, cross), -tf_div(im, cross))
    for i in range(m):
        var a = cx_at(x, i)
        var b = cx_mul(back, cx_at(y, i))
        cx_put(x, i, CF(tf_fma(c, a[0], -tf_mul(sn, b[0])), tf_fma(c, a[1], -tf_mul(sn, b[1]))))
        cx_put(y, i, CF(tf_fma(sn, a[0], tf_mul(c, b[0])), tf_fma(sn, a[1], tf_mul(c, b[1]))))
    var xv = v.unsafe_offset(2 * p * n)
    var yv = v.unsafe_offset(2 * q * n)
    for i in range(n):
        var a = cx_at(xv, i)
        var b = cx_mul(back, cx_at(yv, i))
        cx_put(xv, i, CF(tf_fma(c, a[0], -tf_mul(sn, b[0])), tf_fma(c, a[1], -tf_mul(sn, b[1]))))
        cx_put(yv, i, CF(tf_fma(sn, a[0], tf_mul(c, b[0])), tf_fma(sn, a[1], tf_mul(c, b[1]))))


@always_inline
def cx_length_unit(j: Int, m: Int, w: F32Ptr, size: F32Ptr):
    var s = Float32(0.0)
    for i in range(m):
        var a = cx_at(w, j * m + i)
        s = tf_fma(a[1], a[1], tf_fma(a[0], a[0], s))
    size.unsafe_store(j, tf_sqrt(s))


@always_inline
def cx_rank_of(j: Int, n: Int, size: F32Ptr) -> Int:
    """The place of column j in the descending order of the lengths (equal ones as they stand)."""
    var own = size.unsafe_load(j)
    var place = 0
    for i in range(n):
        var s = size.unsafe_load(i)
        if s > own or (s == own and i < j):
            place += 1
    return place


@always_inline
def cx_svd_out_unit(j: Int, n: Int, m: Int, w: F32Ptr, v: F32Ptr, size: F32Ptr, u: F32Ptr, s: F32Ptr, vh: F32Ptr):
    """Column j's answers: the column over its length into U (m x n; zeros for a length of 0), the length, and the
    conjugates of V's column as a row of V^H, at the column's place."""
    var place = cx_rank_of(j, n, size)
    var own = size.unsafe_load(j)
    s.unsafe_store(place, own)
    for i in range(m):
        var z = CF(Float32(0.0), Float32(0.0))
        if own > Float32(0.0):
            z = cx_over(cx_at(w, j * m + i), own)
        cx_put(u, i * n + place, z)
    for i in range(n):
        cx_put(vh, place * n + i, cx_conj(cx_at(v, j * n + i)))
