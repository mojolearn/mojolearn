# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE GENERAL (NONSYMMETRIC) EIGENPROBLEM'S ONE BODY (lane w729, 2026-12-23): the Hessenberg reduction, the
double-shift QR iteration to the real Schur form, and the eigenvectors of a quasi-triangular matrix, float32, one
matrix at a time. linalg.hessenberg, schur, eig and eigvals run it (decomposition/eig_general_run.mojo) on the host's
cores and on the GPU, the same functions on both, so every column makes the same words.

Matrices are n x n, row major. A LINE is n words `stride` apart: a column of the matrix (stride n) or a row (stride 1);
every parallel step below applies one small operation to many lines, and a line's words depend on that line alone.

  scale    A times the power of two that brings max |a_ij| into [1, 2) (exact; an entry whose scaled value is
           subnormal becomes 0), undone on the answers
  balance  (eig, eigvals) D^-1 A D with D a diagonal of powers of two (exact), so row and column i have norms of one
           size: `ge_balance_unit`. LAPACK's gebal visits the rows one after another; here every row's factor is found
           from the same matrix and all are applied together, each a quarter of the exponent difference of the row and
           column sums (half would overshoot, because row i and row j both move a_ij), GE_BALANCE_SWEEPS times
  reduce   n - 2 Householder reflectors (LAPACK gehd2's, x_decomp/eigh_tridiag_cells.mojo `_td_house`), each applied
           from the left to the columns right of it, then from the right to every row (and to every row of Z)
  iterate  LAPACK lahqr (Francis's double shift): `ge_advance` looks for a negligible subdiagonal entry (Ahues and
           Tisseur's test), splits off a 1 x 1 or a standardised 2 x 2 block (`ge_standardize`, LAPACK lanv2) or picks
           the shifts and the start of one sweep; the sweep then runs as below
  vectors  one unit per eigenvalue: substitution on the quasi-triangular T (LAPACK trevc's 1 x 1 and 2 x 2 steps, a
           pivot below max(eps |lambda|, 2^-50) raised to it), the product with Z, D, then the norm and the sign

THE SWEEP IN BATCHES. Step k's reflector is computed from column k - 1, which the steps before it wrote, so the
reflectors themselves are a chain along the diagonal. Only the entries next to the diagonal are on that chain. The
sweep's steps are taken K at a time (`GE_STEPS`, `GE_HOST_STEPS`): `ge_chase`, one thread, makes the batch's K
reflectors on the K + 3 rows and columns around the diagonal; the K reflectors are then applied together to every
column of the window right of them, each column a line of its own (`ge_sweep_line`, `ge_sweep_columns`): the next batch
reads those. The rows above a batch are read by no later step, so what the sweep owes them is applied once, after the
sweep, together with the columns right of the window, the rows above it and the rows of Z (`ge_far_unit`), every line
again on its own. A line takes the reflectors in the sweep's order whoever applies them and whatever K is, and an
entry's left reflectors all come before its right ones exactly as in the step by step sweep, so the words are the
serial sweep's: K is a matter of speed, and the host and the GPU choose it apart.

ITERATION ORDER AND DEFLATION ARE FIXED: the bottom block is always worked first; an entry is negligible by the test
of `ge_deflate` only; an exceptional shift is taken on every 10th sweep without a deflation (top on odd tens, bottom on
even), at most 30 max(10, n) sweeps per eigenvalue (lahqr's numbers). Nothing depends on the thread count, the
device or the clock.

SHARING (`ge_round`, one GPU block per matrix): the lead thread writes the state, the reflector words and the entries
around the diagonal, every other thread reads them only between two barriers; each line is written by one thread. Every
arithmetic step is a flushed, pinned operation (`tf_*`). No launch, no allocation and no state in this file.
decomposition/qz_cells.mojo (the generalized problem) and decomposition/schur_order_cells.mojo (schur's sort and complex
form) build on the functions here."""
from x_decomp.cells import F32Ptr, I32Ptr
from x_decomp.eigh_tridiag_cells import (
    tf_add, tf_sub, tf_mul, tf_fma, tf_div, tf_sqrt, tf_ldexp, td_pow2_exponent, _td_house,
)
from core.block_barrier import team_barrier as dev_barrier
from checks.numerics import ftz

#: LAPACK's dlamch('P') in float32: 2^-23
comptime GE_EPS = Float32(1.1920928955078125e-07)
#: a subdiagonal entry at or below this is zero (the matrix is scaled to max |a_ij| in [1, 2)): 2^-100
comptime GE_SMALL = Float32(7.888609052210118e-31)
#: the smallest pivot of the eigenvectors' substitution: 2^-50 (a quotient of a residual at most 1 by it, times an
#: entry of T, stays far inside float32's range)
comptime GE_PIVOT_MIN = Float32(8.881784197001252e-16)
#: balancing passes (each one halves the exponent of every row's imbalance or better; a balanced matrix is unchanged)
comptime GE_BALANCE_SWEEPS = 10
#: the largest exponent of a balancing factor, either sign
comptime GE_BALANCE_MAX = 60

#: The int32 state of one problem: the bottom row of the active part, the sweeps since a deflation, the sweeps for
#: this eigenvalue, done (0 no, 1 yes, 2 not converged), what the last round left for the far lines (GE_NONE, GE_ROT,
#: GE_SWEEP), its top row, its first step, its bottom row, and 1 once a complex pair was found.
comptime GE_ST_BOTTOM = 0
comptime GE_ST_DEFL = 1
comptime GE_ST_ITS = 2
comptime GE_ST_DONE = 3
comptime GE_ST_KIND = 4
comptime GE_ST_TOP = 5
comptime GE_ST_START = 6
comptime GE_ST_WIN = 7
comptime GE_ST_COMPLEX = 8
comptime GE_STATE = 9

comptime GE_NONE = 0
comptime GE_ROT = 1
comptime GE_SWEEP = 2

comptime GE_CONVERGED = 1
comptime GE_FAILED = 2

#: Steps of a sweep's batch: a cost choice, not a choice of result (module note THE SWEEP IN BATCHES: every line takes the
#: reflectors in the sweep's order whatever the batch, so the host's 32 and the GPU's 8 make the same words). Estimates; the
#: measurement owed: docs/plans/OPEN_WORK_0.9.2.md G. On the GPU a batch costs two barriers and about
#: 1.5 K^2 line operations of the lead thread, while the block's threads do K operations on each of their columns; a
#: few hundred columns over a few hundred threads balance the two near K = 8. A host task is worth handing out from
#: far more work, so the host takes more steps at once.
comptime GE_STEPS = 8
comptime GE_HOST_STEPS = 32

comptime CF = SIMD[DType.float32, 2]
comptime QF = SIMD[DType.float32, 4]


@always_inline
def ge_work_words(n: Int) -> Int:
    """The float32 work words of one problem: a sweep's reflectors (three words per step), then its start vector; the
    reduction keeps its reflector, one word and (on the host) n running sums there."""
    return 3 * n + 4


# ---------------------------------------------------------------- scaling and balancing


@always_inline
def ge_row_max(h: F32Ptr, n: Int, r: Int) -> Float32:
    """max |a_rj| of row r, subnormals read as zero."""
    var m = Float32(0.0)
    for j in range(n):
        m = max(m, abs(ftz(h.unsafe_load(r * n + j))))
    return m


@always_inline
def ge_fold_exponent(rows: F32Ptr, n: Int) -> Int:
    """The exponent k with max |a_ij| 2^k in [1, 2) from the rows' maxima (0 for a zero matrix)."""
    var m = Float32(0.0)
    for r in range(n):
        m = max(m, rows.unsafe_load(r))
    return td_pow2_exponent(m)


@always_inline
def ge_balance_unit(h: F32Ptr, g: I32Ptr, d: I32Ptr, n: Int, i: Int):
    """Row i's balancing exponent g[i] of this pass, added to its total d[i]: a quarter (towards zero) of the exponent
    difference between row i's and column i's absolute sums (diagonal included), 0 when either sum is 0."""
    var r = Float32(0.0)
    var c = Float32(0.0)
    for j in range(n):
        r = tf_add(r, abs(h.unsafe_load(i * n + j)))
        c = tf_add(c, abs(h.unsafe_load(j * n + i)))
    var step = 0
    if r > Float32(0.0) and c > Float32(0.0):
        # td_pow2_exponent falls as its argument grows: exponent(r) - exponent(c)
        var diff = td_pow2_exponent(c) - td_pow2_exponent(r)
        step = diff // 4 if diff >= 0 else -((-diff) // 4)
        var total = Int(d.unsafe_load(i))
        step = min(max(total + step, -GE_BALANCE_MAX), GE_BALANCE_MAX) - total
    g.unsafe_store(i, Int32(step))
    d.unsafe_store(i, d.unsafe_load(i) + Int32(step))


@always_inline
def ge_balance_cell(h: F32Ptr, g: I32Ptr, n: Int, t: Int):
    """Cell t of G^-1 H G for the pass's exponents."""
    var i = t // n
    var e = Int(g.unsafe_load(t - i * n)) - Int(g.unsafe_load(i))
    if e != 0:
        h.unsafe_store(t, tf_ldexp(h.unsafe_load(t), e))


# ---------------------------------------------------------------- the Hessenberg reduction


@always_inline
def ge_house(h: F32Ptr, v: F32Ptr, tau: F32Ptr, n: Int, col: Int, top: Int):
    """The reflector I - tau v v^T that zeroes column `col` below row `top`: v[top] = 1, v[top + 1 ..], tau[0]; the
    column's own answer (beta, then zeros) is written here. tau 0: nothing to zero. (The Hessenberg reduction's step k
    is column k, top k + 1; a QR factorization's is column k, top k.)"""
    var xn2 = Float32(0.0)
    for i in range(top + 1, n):
        var x = h.unsafe_load(i * n + col)
        xn2 = tf_fma(x, x, xn2)
    var made = _td_house(h.unsafe_load(top * n + col), xn2)
    tau.unsafe_store(0, made[1])
    v.unsafe_store(top, Float32(1.0))
    for i in range(top + 1, n):
        v.unsafe_store(i, tf_mul(h.unsafe_load(i * n + col), made[2]))
        h.unsafe_store(i * n + col, Float32(0.0))
    h.unsafe_store(top * n + col, made[0])


@always_inline
def ge_house_line(x: F32Ptr, stride: Int, v: F32Ptr, tau: Float32, n: Int, top: Int):
    """x -= tau (v . x) v over the line's words top .. n - 1, both folds ascending."""
    var s = x.unsafe_load(top * stride)
    for i in range(top + 1, n):
        s = tf_fma(v.unsafe_load(i), x.unsafe_load(i * stride), s)
    s = tf_mul(tau, s)
    x.unsafe_store(top * stride, tf_sub(x.unsafe_load(top * stride), s))
    for i in range(top + 1, n):
        x.unsafe_store(i * stride, tf_fma(-v.unsafe_load(i), s, x.unsafe_load(i * stride)))


@always_inline
def ge_house_columns(h: F32Ptr, v: F32Ptr, tau: Float32, n: Int, top: Int, lo: Int, hi: Int, w: F32Ptr):
    """`ge_house_line` of the columns lo .. hi - 1, their chains advanced together one row at a time: the same
    operations on every word in the same order, read along the rows (the host's form: a column of a row-major matrix
    is one cache line per word). w holds the running sums, w[c] of column c."""
    var first = top * n
    for c in range(lo, hi):
        w.unsafe_store(c, h.unsafe_load(first + c))
    for i in range(top + 1, n):
        var vi = v.unsafe_load(i)
        for c in range(lo, hi):
            w.unsafe_store(c, tf_fma(vi, h.unsafe_load(i * n + c), w.unsafe_load(c)))
    for c in range(lo, hi):
        var s = tf_mul(tau, w.unsafe_load(c))
        w.unsafe_store(c, s)
        h.unsafe_store(first + c, tf_sub(h.unsafe_load(first + c), s))
    for i in range(top + 1, n):
        var nv = -v.unsafe_load(i)
        for c in range(lo, hi):
            h.unsafe_store(i * n + c, tf_fma(nv, w.unsafe_load(c), h.unsafe_load(i * n + c)))


# ---------------------------------------------------------------- the QR iteration


@always_inline
def _abs1(z: CF) -> Float32:
    return tf_add(abs(z[0]), abs(z[1]))


@always_inline
def ge_hypot(a: Float32, b: Float32) -> Float32:
    """sqrt(a^2 + b^2) without an intermediate overflow or underflow (LAPACK lapy2)."""
    var w = max(abs(a), abs(b))
    var z = min(abs(a), abs(b))
    if w == Float32(0.0):
        return Float32(0.0)
    var q = tf_div(z, w)
    return tf_mul(w, tf_sqrt(tf_fma(q, q, Float32(1.0))))


@always_inline
def _signed(a: Float32, b: Float32) -> Float32:
    """|a| with b's sign (a zero b counts as positive)."""
    return -abs(a) if b < Float32(0.0) else abs(a)


@always_inline
def ge_house3(x1: Float32, x2: Float32, x3: Float32) -> QF:
    """The reflector of a sweep's step: (beta, tau, v2, v3) with (I - tau v v^T) (x1, x2, x3) = (beta, 0, 0), v = (1, v2,
    v3); tau 0 when x2 and x3 are 0. The three words are scaled by one power of two first (exact), so the squares of a
    small block's entries do not vanish (LAPACK larfg's rescaling)."""
    var tail = max(abs(x2), abs(x3))
    if tail == Float32(0.0):
        return QF(x1, Float32(0.0), Float32(0.0), Float32(0.0))
    var e = td_pow2_exponent(max(abs(x1), tail))
    var b = tf_ldexp(x2, e)
    var c = tf_ldexp(x3, e)
    var made = _td_house(tf_ldexp(x1, e), tf_fma(c, c, tf_mul(b, b)))
    return QF(tf_ldexp(made[0], -e), made[1], tf_mul(b, made[2]), tf_mul(c, made[2]))


@always_inline
def ge_bulge_line(x: F32Ptr, stride: Int, t1: Float32, v2: Float32, v3: Float32, three: Bool):
    """A sweep's reflector I - t1 v v^T, v = (1, v2, v3) (two words when not `three`), applied to a line's first
    words."""
    var x0 = x.unsafe_load(0)
    var x1 = x.unsafe_load(stride)
    var s = tf_fma(v2, x1, x0)
    if three:
        var x2 = x.unsafe_load(2 * stride)
        s = tf_fma(v3, x2, s)
        x.unsafe_store(2 * stride, tf_fma(-tf_mul(t1, v3), s, x2))
    x.unsafe_store(0, tf_fma(-t1, s, x0))
    x.unsafe_store(stride, tf_fma(-tf_mul(t1, v2), s, x1))


@always_inline
def ge_rot_line(x: F32Ptr, stride: Int, cs: Float32, sn: Float32):
    """The plane rotation of a line's first two words: (cs a + sn b, cs b - sn a)."""
    var a = x.unsafe_load(0)
    var b = x.unsafe_load(stride)
    x.unsafe_store(0, tf_fma(cs, a, tf_mul(sn, b)))
    x.unsafe_store(stride, tf_fma(cs, b, -tf_mul(sn, a)))


@always_inline
def ge_deflate(h: F32Ptr, n: Int, bottom: Int) -> Int:
    """The top row of the unreduced block that ends at row `bottom`: the largest k whose subdiagonal entry (k, k - 1)
    is negligible (LAPACK lahqr's conservative small subdiagonal test), else 0; that entry is set to zero."""
    var k = bottom
    while k > 0:
        var sub = abs(h.unsafe_load(k * n + k - 1))
        if sub <= GE_SMALL:
            break
        var hkk = h.unsafe_load(k * n + k)
        var hll = h.unsafe_load((k - 1) * n + k - 1)
        var tst = tf_add(abs(hll), abs(hkk))
        if tst == Float32(0.0):
            if k >= 2:
                tst = tf_add(tst, abs(h.unsafe_load((k - 1) * n + k - 2)))
            if k + 1 < n:
                tst = tf_add(tst, abs(h.unsafe_load((k + 1) * n + k)))
        if sub <= tf_mul(GE_EPS, tst):
            var sup = abs(h.unsafe_load((k - 1) * n + k))
            var ab = max(sub, sup)
            var ba = min(sub, sup)
            var gap = abs(tf_sub(hll, hkk))
            var aa = max(abs(hkk), gap)
            var bb = min(abs(hkk), gap)
            var s = tf_add(aa, ab)
            if tf_mul(ba, tf_div(ab, s)) <= max(GE_SMALL, tf_mul(GE_EPS, tf_mul(bb, tf_div(aa, s)))):
                break
        k -= 1
    if k > 0:
        h.unsafe_store(k * n + k - 1, Float32(0.0))
    return k


@always_inline
def ge_shifts(a11: Float32, a21: Float32, a12: Float32, a22: Float32) -> QF:
    """The two shifts (re1, im1, re2, im2) of a sweep: the eigenvalues of [[a11, a12], [a21, a22]], the one nearer a22
    twice when both are real (LAPACK lahqr)."""
    var s = tf_add(tf_add(tf_add(abs(a11), abs(a12)), abs(a21)), abs(a22))
    if s == Float32(0.0):
        return QF(Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0))
    var h11 = tf_div(a11, s)
    var h21 = tf_div(a21, s)
    var h12 = tf_div(a12, s)
    var h22 = tf_div(a22, s)
    var tr = tf_mul(tf_add(h11, h22), Float32(0.5))
    var det = tf_fma(-h12, h21, tf_mul(tf_sub(h11, tr), tf_sub(h22, tr)))
    var root = tf_sqrt(abs(det))
    if det >= Float32(0.0):
        # a complex pair of shifts
        var re = tf_mul(tr, s)
        var im = tf_mul(root, s)
        return QF(re, im, re, -im)
    var one = tf_add(tr, root)
    var two = tf_sub(tr, root)
    var near = one if abs(tf_sub(one, h22)) <= abs(tf_sub(two, h22)) else two
    near = tf_mul(near, s)
    return QF(near, Float32(0.0), near, Float32(0.0))


@always_inline
def ge_exceptional(corner: Float32, s: Float32) -> QF:
    """LAPACK lahqr's exceptional pair, of size s around the diagonal entry `corner`: it moves a matrix the ordinary
    shifts leave where it is (a cyclic permutation)."""
    var d = tf_fma(Float32(0.75), s, corner)
    return ge_shifts(d, s, tf_mul(Float32(-0.4375), s), d)


@always_inline
def ge_start_vector(hmm: Float32, above: Float32, below: Float32, hm1: Float32, next: Float32, rt: QF) -> QF:
    """The first column of (H - s1)(H - s2) up to a factor, sum of magnitudes 1, from H's leading words [[hmm, above],
    [below, hm1], [0, next]] (below not 0)."""
    var d2 = tf_sub(hmm, rt[2])
    var scale = tf_add(tf_add(abs(d2), abs(rt[3])), abs(below))
    var b = tf_div(below, scale)
    var v1 = tf_mul(b, above)
    v1 = tf_fma(tf_sub(hmm, rt[0]), tf_div(d2, scale), v1)
    v1 = tf_fma(-rt[1], tf_div(rt[3], scale), v1)
    var v2 = tf_mul(b, tf_sub(tf_sub(tf_add(hmm, hm1), rt[0]), rt[2]))
    var v3 = tf_mul(b, next)
    var size = tf_add(tf_add(abs(v1), abs(v2)), abs(v3))
    if size > Float32(0.0):
        v1 = tf_div(v1, size)
        v2 = tf_div(v2, size)
        v3 = tf_div(v3, size)
    return QF(v1, v2, v3, Float32(0.0))


@always_inline
def ge_start(h: F32Ptr, n: Int, top: Int, bottom: Int, defl: Int, start: F32Ptr) -> Int:
    """The first step m of the sweep on rows top .. bottom (bottom >= top + 2) and its start vector (three words at
    `start`): the shifts are the trailing 2 x 2 block's (`ge_shifts`), an exceptional pair on every 10th sweep without
    a deflation; m is the lowest row two consecutive small subdiagonal entries allow. LAPACK lahqr."""
    var rt: QF
    if defl % 20 == 0:
        # exceptional shift from the bottom
        rt = ge_exceptional(h.unsafe_load(bottom * n + bottom),
                            tf_add(abs(h.unsafe_load(bottom * n + bottom - 1)),
                                   abs(h.unsafe_load((bottom - 1) * n + bottom - 2))))
    elif defl % 10 == 0:
        # exceptional shift from the top
        rt = ge_exceptional(h.unsafe_load(top * n + top),
                            tf_add(abs(h.unsafe_load((top + 1) * n + top)),
                                   abs(h.unsafe_load((top + 2) * n + top + 1))))
    else:
        rt = ge_shifts(h.unsafe_load((bottom - 1) * n + bottom - 1), h.unsafe_load(bottom * n + bottom - 1),
                       h.unsafe_load((bottom - 1) * n + bottom), h.unsafe_load(bottom * n + bottom))
    var m = bottom - 2
    while True:
        var hmm = h.unsafe_load(m * n + m)
        var hm1 = h.unsafe_load((m + 1) * n + m + 1)
        var v = ge_start_vector(hmm, h.unsafe_load(m * n + m + 1), h.unsafe_load((m + 1) * n + m), hm1,
                                h.unsafe_load((m + 2) * n + m + 1), rt)
        start.unsafe_store(0, v[0])
        start.unsafe_store(1, v[1])
        start.unsafe_store(2, v[2])
        if m == top:
            break
        var left = tf_mul(abs(h.unsafe_load(m * n + m - 1)), tf_add(abs(v[1]), abs(v[2])))
        var around = tf_add(tf_add(abs(h.unsafe_load((m - 1) * n + m - 1)), abs(hmm)), abs(hm1))
        if left <= tf_mul(tf_mul(GE_EPS, abs(v[0])), around):
            break
        m -= 1
    return m


@always_inline
def ge_standardize(h: F32Ptr, n: Int, p: Int, wr: F32Ptr, wi: F32Ptr, turn: F32Ptr) -> Bool:
    """The 2 x 2 diagonal block at rows p, p + 1 in standard form (LAPACK lanv2): upper triangular when its
    eigenvalues are real, else equal diagonal entries and off-diagonal entries of opposite signs. Writes the block, its
    eigenvalues (a complex pair: the positive imaginary part first) and the rotation (cs, sn) at `turn`; answers
    whether the pair is complex."""
    var a = h.unsafe_load(p * n + p)
    var b = h.unsafe_load(p * n + p + 1)
    var c = h.unsafe_load((p + 1) * n + p)
    var d = h.unsafe_load((p + 1) * n + p + 1)
    var cs = Float32(1.0)
    var sn = Float32(0.0)
    var half = Float32(0.5)
    if c == Float32(0.0):
        pass
    elif b == Float32(0.0):
        # the rows and columns exchanged
        cs = Float32(0.0)
        sn = Float32(1.0)
        var t = d
        d = a
        a = t
        b = -c
        c = Float32(0.0)
    elif tf_sub(a, d) == Float32(0.0) and (b < Float32(0.0)) != (c < Float32(0.0)):
        # already standard
        pass
    else:
        var diff = tf_sub(a, d)
        var q = tf_mul(half, diff)
        var bcmax = max(abs(b), abs(c))
        var bcmis = min(abs(b), abs(c))
        if (b < Float32(0.0)) != (c < Float32(0.0)):
            bcmis = -bcmis
        var scale = max(abs(q), bcmax)
        var z = tf_fma(tf_div(q, scale), q, tf_mul(tf_div(bcmax, scale), bcmis))
        if z >= tf_mul(Float32(4.0), GE_EPS):
            # real eigenvalues
            z = tf_add(q, _signed(tf_mul(tf_sqrt(scale), tf_sqrt(z)), q))
            a = tf_add(d, z)
            d = tf_sub(d, tf_mul(tf_div(bcmax, z), bcmis))
            var tau = ge_hypot(c, z)
            cs = tf_div(z, tau)
            sn = tf_div(c, tau)
            b = tf_sub(b, c)
            c = Float32(0.0)
        else:
            # complex, or real and almost equal: the diagonal entries made equal
            var sigma = tf_add(b, c)
            var tau = ge_hypot(sigma, diff)
            cs = tf_sqrt(tf_mul(half, tf_add(Float32(1.0), tf_div(abs(sigma), tau))))
            sn = -tf_div(q, tf_mul(tau, cs))
            if sigma < Float32(0.0):
                sn = -sn
            var aa = tf_fma(a, cs, tf_mul(b, sn))
            var bb = tf_fma(b, cs, -tf_mul(a, sn))
            var cc = tf_fma(c, cs, tf_mul(d, sn))
            var dd = tf_fma(d, cs, -tf_mul(c, sn))
            a = tf_fma(aa, cs, tf_mul(cc, sn))
            b = tf_fma(bb, cs, tf_mul(dd, sn))
            c = tf_fma(cc, cs, -tf_mul(aa, sn))
            d = tf_fma(dd, cs, -tf_mul(bb, sn))
            var mid = tf_mul(half, tf_add(a, d))
            a = mid
            d = mid
            if c != Float32(0.0):
                if b == Float32(0.0):
                    b = -c
                    c = Float32(0.0)
                    var t = cs
                    cs = -sn
                    sn = t
                elif (b < Float32(0.0)) == (c < Float32(0.0)):
                    # real after all: made upper triangular
                    var sab = tf_sqrt(abs(b))
                    var sac = tf_sqrt(abs(c))
                    var r = _signed(tf_mul(sab, sac), c)
                    var tn = tf_div(Float32(1.0), tf_sqrt(abs(tf_add(b, c))))
                    a = tf_add(mid, r)
                    d = tf_sub(mid, r)
                    b = tf_sub(b, c)
                    c = Float32(0.0)
                    var cs1 = tf_mul(sab, tn)
                    var sn1 = tf_mul(sac, tn)
                    var t = tf_fma(cs, cs1, -tf_mul(sn, sn1))
                    sn = tf_fma(cs, sn1, tf_mul(sn, cs1))
                    cs = t
    h.unsafe_store(p * n + p, a)
    h.unsafe_store(p * n + p + 1, b)
    h.unsafe_store((p + 1) * n + p, c)
    h.unsafe_store((p + 1) * n + p + 1, d)
    turn.unsafe_store(0, cs)
    turn.unsafe_store(1, sn)
    wr.unsafe_store(p, a)
    wr.unsafe_store(p + 1, d)
    if c == Float32(0.0):
        wi.unsafe_store(p, Float32(0.0))
        wi.unsafe_store(p + 1, Float32(0.0))
        return False
    var im = tf_mul(tf_sqrt(abs(b)), tf_sqrt(abs(c)))
    wi.unsafe_store(p, im)
    wi.unsafe_store(p + 1, -im)
    return True


@always_inline
def ge_advance(h: F32Ptr, n: Int, wr: F32Ptr, wi: F32Ptr, st: I32Ptr, rf: F32Ptr):
    """One decision of the iteration, by one thread: split off every 1 x 1 block at the bottom, then either split off a
    2 x 2 block (GE_ROT), choose the next sweep (GE_SWEEP), or finish (done, or not converged)."""
    var bottom = Int(st.unsafe_load(GE_ST_BOTTOM))
    var defl = Int(st.unsafe_load(GE_ST_DEFL))
    var its = Int(st.unsafe_load(GE_ST_ITS))
    var kind = GE_NONE
    while True:
        if bottom < 0:
            st.unsafe_store(GE_ST_DONE, Int32(GE_CONVERGED))
            break
        var top = ge_deflate(h, n, bottom)
        if top == bottom:
            wr.unsafe_store(bottom, h.unsafe_load(bottom * n + bottom))
            wi.unsafe_store(bottom, Float32(0.0))
            bottom -= 1
            defl = 0
            its = 0
            continue
        st.unsafe_store(GE_ST_TOP, Int32(top))
        st.unsafe_store(GE_ST_WIN, Int32(bottom))
        if top == bottom - 1:
            if ge_standardize(h, n, top, wr, wi, rf):
                st.unsafe_store(GE_ST_COMPLEX, Int32(1))
            kind = GE_ROT
            bottom -= 2
            defl = 0
            its = 0
            break
        if its >= 30 * max(10, n):
            st.unsafe_store(GE_ST_DONE, Int32(GE_FAILED))
            break
        its += 1
        defl += 1
        st.unsafe_store(GE_ST_START, Int32(ge_start(h, n, top, bottom, defl, rf.unsafe_offset(3 * n))))
        kind = GE_SWEEP
        break
    st.unsafe_store(GE_ST_BOTTOM, Int32(bottom))
    st.unsafe_store(GE_ST_DEFL, Int32(defl))
    st.unsafe_store(GE_ST_ITS, Int32(its))
    st.unsafe_store(GE_ST_KIND, Int32(kind))


@always_inline
def ge_bulge(h: F32Ptr, n: Int, k: Int, top: Int, m: Int, bottom: Int, rf: F32Ptr):
    """Step k's reflector (t1, v2, v3 at rf + 3 k) from column k - 1 (the sweep's start vector at k = m), and that
    column's own answer."""
    var three = k < bottom - 1
    var x1: Float32
    var x2: Float32
    var x3 = Float32(0.0)
    if k > m:
        x1 = h.unsafe_load(k * n + k - 1)
        x2 = h.unsafe_load((k + 1) * n + k - 1)
        if three:
            x3 = h.unsafe_load((k + 2) * n + k - 1)
    else:
        x1 = rf.unsafe_load(3 * n)
        x2 = rf.unsafe_load(3 * n + 1)
        x3 = rf.unsafe_load(3 * n + 2)
    var made = ge_house3(x1, x2, x3)
    rf.unsafe_store(3 * k, made[1])
    rf.unsafe_store(3 * k + 1, made[2])
    rf.unsafe_store(3 * k + 2, made[3])
    if k > m:
        h.unsafe_store(k * n + k - 1, made[0])
        h.unsafe_store((k + 1) * n + k - 1, Float32(0.0))
        if three:
            h.unsafe_store((k + 2) * n + k - 1, Float32(0.0))
    elif m > top:
        # the two small subdiagonal entries: the reflector's effect on the entry left of the sweep's start
        var at = k * n + k - 1
        h.unsafe_store(at, tf_mul(h.unsafe_load(at), tf_sub(Float32(1.0), made[1])))


@always_inline
def ge_batch_edge(k1: Int, bottom: Int) -> Int:
    """The last column of the entries around the diagonal that the batch ending before step k1 works on."""
    return min(k1 + 1, bottom)


@always_inline
def ge_first_owed[K: Int](r: Int, m: Int) -> Int:
    """The first step of a sweep starting at m that row r is still owed after the sweep: the start of the first batch
    whose steps are all below the row (`ge_chase` gave it the ones before)."""
    if r < m:
        return m
    return m + ((r - m) // K + 1) * K


@always_inline
def ge_sweep_line(x: F32Ptr, stride: Int, lo: Int, hi: Int, bottom: Int, rf: F32Ptr):
    """The reflectors of steps lo .. hi - 1 on one line, in order."""
    for k in range(lo, hi):
        ge_bulge_line(x.unsafe_offset(k * stride), stride, rf.unsafe_load(3 * k), rf.unsafe_load(3 * k + 1),
                      rf.unsafe_load(3 * k + 2), k < bottom - 1)


@always_inline
def ge_sweep_columns(h: F32Ptr, n: Int, k0: Int, k1: Int, lo: Int, hi: Int, bottom: Int, rf: F32Ptr):
    """`ge_sweep_line` of the columns lo .. hi - 1, their chains advanced together one step at a time: the same
    operations on every word in the same order, read along the rows (the host's form)."""
    for k in range(k0, k1):
        var t1 = rf.unsafe_load(3 * k)
        var v2 = rf.unsafe_load(3 * k + 1)
        var v3 = rf.unsafe_load(3 * k + 2)
        var three = k < bottom - 1
        for c in range(lo, hi):
            ge_bulge_line(h.unsafe_offset(k * n + c), n, t1, v2, v3, three)


@always_inline
def ge_chase(h: F32Ptr, n: Int, k0: Int, k1: Int, top: Int, m: Int, bottom: Int, rf: F32Ptr):
    """One batch of a sweep, by one thread: the reflectors of steps k0 .. k1 - 1, each applied to the columns up to
    `ge_batch_edge` and to the rows from k0 down, which are all the words the batch's own steps read."""
    var edge = ge_batch_edge(k1, bottom)
    for k in range(k0, k1):
        ge_bulge(h, n, k, top, m, bottom, rf)
        var t1 = rf.unsafe_load(3 * k)
        var v2 = rf.unsafe_load(3 * k + 1)
        var v3 = rf.unsafe_load(3 * k + 2)
        var three = k < bottom - 1
        for c in range(k, edge + 1):
            ge_bulge_line(h.unsafe_offset(k * n + c), n, t1, v2, v3, three)
        for r in range(k0, min(k + 3, bottom) + 1):
            ge_bulge_line(h.unsafe_offset(r * n + k), 1, t1, v2, v3, three)


@always_inline
def ge_round(tid: Int, nt: Int, h: F32Ptr, n: Int, wr: F32Ptr, wi: F32Ptr, st: I32Ptr, rf: F32Ptr, own_rows: Bool):
    """One round of one problem, run by the `nt` threads of one GPU block (the host runs the same functions:
    decomposition/eig_general_run.mojo `_host_iterate`): the lead's decision, then, for a sweep, its batches inside the
    active window (module note), two barriers each. own_rows: the block also gives the window's rows what the sweep owes
    them (else `ge_far_unit` does). Nothing when the problem is done (then the far lines find GE_NONE)."""
    if st.unsafe_load(GE_ST_DONE) != Int32(0):
        return
    dev_barrier()
    if tid == 0:
        ge_advance(h, n, wr, wi, st, rf)
    dev_barrier()
    if st.unsafe_load(GE_ST_KIND) != Int32(GE_SWEEP):
        return
    var top = Int(st.unsafe_load(GE_ST_TOP))
    var m = Int(st.unsafe_load(GE_ST_START))
    var bottom = Int(st.unsafe_load(GE_ST_WIN))
    var k0 = m
    while k0 < bottom:
        var k1 = min(k0 + GE_STEPS, bottom)
        if tid == 0:
            ge_chase(h, n, k0, k1, top, m, bottom, rf)
        dev_barrier()
        var c = ge_batch_edge(k1, bottom) + 1 + tid
        while c <= bottom:
            ge_sweep_line(h.unsafe_offset(c), n, k0, k1, bottom, rf)
            c += nt
        dev_barrier()
        k0 = k1
    if own_rows:
        var r = top + tid
        while r <= bottom:
            ge_sweep_line(h.unsafe_offset(r * n), 1, ge_first_owed[GE_STEPS](r, m), bottom, bottom, rf)
            r += nt


@always_inline
def ge_far_unit[K: Int](t: Int, n: Int, h: F32Ptr, z: F32Ptr, st: I32Ptr, rf: F32Ptr, wantt: Bool, wantz: Bool):
    """Line t of the 3 n lines a round's reflectors (or its rotation) still owe: column t (right of the window, only
    when the whole T is wanted), row t - n (of the window; above it when the whole T is wanted), row t - 2 n of Z. K:
    the steps of the batches the sweep was taken in."""
    var kind = Int(st.unsafe_load(GE_ST_KIND))
    if kind == GE_NONE:
        return
    var top = Int(st.unsafe_load(GE_ST_TOP))
    var bottom = Int(st.unsafe_load(GE_ST_WIN))
    var lo = Int(st.unsafe_load(GE_ST_START))
    var x = h.unsafe_offset(t)
    var stride = n
    if t < n:
        if t <= bottom or not wantt:
            return
    elif t < 2 * n:
        var r = t - n
        if r > bottom or (r < top and not wantt) or (r >= top and kind == GE_ROT):
            return
        lo = ge_first_owed[K](r, lo)
        x = h.unsafe_offset(r * n)
        stride = 1
    else:
        if not wantz:
            return
        x = z.unsafe_offset((t - 2 * n) * n)
        stride = 1
    if kind == GE_ROT:
        ge_rot_line(x.unsafe_offset(top * stride), stride, rf.unsafe_load(0), rf.unsafe_load(1))
        return
    ge_sweep_line(x, stride, lo, bottom, bottom, rf)


# ---------------------------------------------------------------- the eigenvectors


@always_inline
def _ge_m[LEFT: Bool](t: F32Ptr, n: Int, i: Int, j: Int) -> Float32:
    """Entry (i, j) of T, or of T^T for the left eigenvectors."""
    comptime if LEFT:
        return t.unsafe_load(j * n + i)
    else:
        return t.unsafe_load(i * n + j)


@always_inline
def _ge_residual[LEFT: Bool](t: F32Ptr, x: F32Ptr, n: Int, j: Int, lo: Int, hi: Int) -> CF:
    """The sum over m in [lo, hi) of M[j, m] x[m], ascending (x: n real parts, then n imaginary parts)."""
    var re = Float32(0.0)
    var im = Float32(0.0)
    for m in range(lo, hi):
        var c = _ge_m[LEFT](t, n, j, m)
        re = tf_fma(c, x.unsafe_load(m), re)
        im = tf_fma(c, x.unsafe_load(n + m), im)
    return CF(re, im)


@always_inline
def _ge_mulsub(a: CF, l: CF, b: CF) -> CF:
    """a - l b."""
    var re = tf_fma(l[1], b[1], tf_fma(-l[0], b[0], a[0]))
    var im = tf_fma(-l[1], b[0], tf_fma(-l[0], b[1], a[1]))
    return CF(re, im)


@always_inline
def _ge_cdiv(a: CF, p: CF) -> CF:
    """a / p (Smith's algorithm: the smaller part of p over the larger)."""
    if abs(p[1]) <= abs(p[0]):
        var q = tf_div(p[1], p[0])
        var den = tf_fma(p[1], q, p[0])
        return CF(tf_div(tf_fma(a[1], q, a[0]), den), tf_div(tf_fma(-a[0], q, a[1]), den))
    var q = tf_div(p[0], p[1])
    var den = tf_fma(p[0], q, p[1])
    return CF(tf_div(tf_fma(a[0], q, a[1]), den), tf_div(tf_fma(a[1], q, -a[0]), den))


@always_inline
def _ge_pivot(p: CF, smin: Float32) -> CF:
    """A pivot smaller than smin replaced by it (LAPACK laln2)."""
    if _abs1(p) < smin:
        return CF(smin, Float32(0.0))
    return p


@always_inline
def ge_solve_two(p0: CF, m01: CF, m10: CF, p1: CF, r0: CF, r1: CF, smin: Float32) -> QF:
    """[[p0, m01], [m10, p1]] (x0, x1) = (r0, r1) by elimination with the larger of p0 and m10 as the pivot, a pivot
    below smin raised to it: (re x0, im x0, re x1, im x1)."""
    var x0: CF
    var x1: CF
    if _abs1(p0) >= _abs1(m10):
        var p = _ge_pivot(p0, smin)
        var l = _ge_cdiv(m10, p)
        var u = _ge_pivot(_ge_mulsub(p1, l, m01), smin)
        x1 = _ge_cdiv(_ge_mulsub(r1, l, r0), u)
        x0 = _ge_cdiv(_ge_mulsub(r0, m01, x1), p)
    else:
        # the rows exchanged
        var p = _ge_pivot(m10, smin)
        var l = _ge_cdiv(p0, p)
        var u = _ge_pivot(_ge_mulsub(m01, l, p1), smin)
        x1 = _ge_cdiv(_ge_mulsub(r0, l, r1), u)
        x0 = _ge_cdiv(_ge_mulsub(r1, p1, x1), p)
    return QF(x0[0], x0[1], x1[0], x1[1])


@always_inline
def _ge_scale_x(x: F32Ptr, n: Int, lo: Int, hi: Int, e: Int):
    for i in range(lo, hi):
        x.unsafe_store(i, tf_ldexp(x.unsafe_load(i), e))
        x.unsafe_store(n + i, tf_ldexp(x.unsafe_load(n + i), e))


@always_inline
def ge_vector_solve[LEFT: Bool](t: F32Ptr, x: F32Ptr, wr: F32Ptr, wi: F32Ptr, n: Int, k: Int):
    """The eigenvector x of M = T (LEFT: T^T) for the eigenvalue at k (wi[k] >= 0; a pair's rows are k, k + 1), by
    substitution away from its block; the largest part of x is in [1, 2). A residual above 1 scales x down by a power
    of two first, so nothing overflows."""
    for i in range(2 * n):
        x.unsafe_store(i, Float32(0.0))
    var lam = CF(wr.unsafe_load(k), wi.unsafe_load(k))
    var last = k
    if lam[1] == Float32(0.0):
        x.unsafe_store(k, Float32(1.0))
    else:
        last = k + 1
        var b = _ge_m[LEFT](t, n, k, k + 1)
        var c = _ge_m[LEFT](t, n, k + 1, k)
        if abs(b) >= abs(c):
            x.unsafe_store(k, Float32(1.0))
            x.unsafe_store(n + k + 1, tf_div(lam[1], b))
        else:
            x.unsafe_store(k, tf_div(b, lam[1]))
            x.unsafe_store(n + k + 1, Float32(1.0))
    var smin = max(tf_mul(GE_EPS, _abs1(lam)), GE_PIVOT_MIN)
    var j = last + 1 if LEFT else k - 1
    while (j < n) if LEFT else (j >= 0):
        var two = wi.unsafe_load(j) != Float32(0.0)
        # the block's rows a0 <= a1 and the solved rows lo .. hi - 1
        var a0 = j
        var a1 = j
        var lo = k
        var hi = j
        comptime if LEFT:
            if two:
                a1 = j + 1
        else:
            if two:
                a0 = j - 1
            lo = j + 1
            hi = last + 1
        var r0 = _ge_residual[LEFT](t, x, n, a0, lo, hi)
        var r1 = r0
        if two:
            r1 = _ge_residual[LEFT](t, x, n, a1, lo, hi)
        var big = max(max(abs(r0[0]), abs(r0[1])), max(abs(r1[0]), abs(r1[1])))
        if big > Float32(1.0):
            var e = td_pow2_exponent(big) - 1
            _ge_scale_x(x, n, lo, hi, e)
            r0 = CF(tf_ldexp(r0[0], e), tf_ldexp(r0[1], e))
            r1 = CF(tf_ldexp(r1[0], e), tf_ldexp(r1[1], e))
        r0 = CF(-r0[0], -r0[1])
        r1 = CF(-r1[0], -r1[1])
        var p0 = CF(tf_sub(_ge_m[LEFT](t, n, a0, a0), lam[0]), -lam[1])
        var x0: CF
        if two:
            var p1 = CF(tf_sub(_ge_m[LEFT](t, n, a1, a1), lam[0]), -lam[1])
            var both = ge_solve_two(p0, CF(_ge_m[LEFT](t, n, a0, a1), Float32(0.0)),
                                    CF(_ge_m[LEFT](t, n, a1, a0), Float32(0.0)), p1, r0, r1, smin)
            x0 = CF(both[0], both[1])
            x.unsafe_store(a1, both[2])
            x.unsafe_store(n + a1, both[3])
        else:
            x0 = _ge_cdiv(r0, _ge_pivot(p0, smin))
        x.unsafe_store(a0, x0[0])
        x.unsafe_store(n + a0, x0[1])
        comptime if LEFT:
            j = a1 + 1
        else:
            j = a0 - 1
    var top = Float32(0.0)
    for i in range(2 * n):
        top = max(top, abs(x.unsafe_load(i)))
    _ge_scale_x(x, n, 0, n, td_pow2_exponent(top))


@always_inline
def ge_vector_unit[LEFT: Bool, REAL: Bool](
    k: Int, n: Int, t: F32Ptr, z: F32Ptr, x: F32Ptr, d: I32Ptr, wr: F32Ptr, wi: F32Ptr, vec: F32Ptr
):
    """Eigenvector k of the matrix itself into column k of `vec` (n x n; REAL False: complex, (re, im) pairs): T's
    eigenvector times Z, the balancing undone, unit Euclidean norm, its entry of largest magnitude (the first on a tie)
    real and positive. The second of a complex pair is the first's conjugate, written with it (its own unit does
    nothing). x: 2 n words."""
    var im_k = wi.unsafe_load(k)
    if im_k < Float32(0.0):
        return
    var pair = im_k > Float32(0.0)
    ge_vector_solve[LEFT](t, x, wr, wi, n, k)
    ge_vector_finish[LEFT, REAL](k, n, k if LEFT else 0, n if LEFT else (k + 2 if pair else k + 1), pair, z, x, d, vec)


@always_inline
def ge_vector_finish[LEFT: Bool, REAL: Bool](
    k: Int, n: Int, lo: Int, hi: Int, pair: Bool, z: F32Ptr, x: F32Ptr, d: I32Ptr, vec: F32Ptr
):
    """`ge_vector_unit` after the substitution: x, whose words outside lo .. hi - 1 are 0, times Z, the balancing d
    undone, the norm and the phase; a complex pair's second vector written with its first."""
    comptime W = 1 if REAL else 2
    var ld = W * n
    var at = W * k
    var big = Float32(0.0)
    for i in range(n):
        var re = Float32(0.0)
        var im = Float32(0.0)
        for j in range(lo, hi):
            re = tf_fma(z.unsafe_load(i * n + j), x.unsafe_load(j), re)
        if pair:
            for j in range(lo, hi):
                im = tf_fma(z.unsafe_load(i * n + j), x.unsafe_load(n + j), im)
        var e = Int(d.unsafe_load(i))
        comptime if LEFT:
            # y^H T = lambda y^H: the solve gave conj(y); D^-1 in place of D
            e = -e
            im = Float32(0.0) - im
        re = tf_ldexp(re, e)
        im = tf_ldexp(im, e)
        big = max(big, max(abs(re), abs(im)))
        vec.unsafe_store(i * ld + at, re)
        comptime if not REAL:
            vec.unsafe_store(i * ld + at + 1, im)
    var e = td_pow2_exponent(big)
    var total = Float32(0.0)
    var best = Float32(-1.0)
    var where = 0
    for i in range(n):
        var re = tf_ldexp(vec.unsafe_load(i * ld + at), e)
        var mag = tf_mul(re, re)
        vec.unsafe_store(i * ld + at, re)
        comptime if not REAL:
            var im = tf_ldexp(vec.unsafe_load(i * ld + at + 1), e)
            mag = tf_fma(im, im, mag)
            vec.unsafe_store(i * ld + at + 1, im)
        total = tf_add(total, mag)
        if mag > best:
            best = mag
            where = i
    if not (total > Float32(0.0)):
        return
    var inv = tf_div(Float32(1.0), tf_sqrt(total))
    var cs = _signed(Float32(1.0), vec.unsafe_load(where * ld + at))
    var sn = Float32(0.0)
    comptime if not REAL:
        if pair:
            var a = vec.unsafe_load(where * ld + at)
            var b = vec.unsafe_load(where * ld + at + 1)
            var r = ge_hypot(a, b)
            cs = tf_div(a, r)
            sn = tf_div(b, r)
    for i in range(n):
        var re = vec.unsafe_load(i * ld + at)
        comptime if REAL:
            vec.unsafe_store(i * ld + at, tf_mul(tf_mul(re, cs), inv))
        else:
            if not pair:
                vec.unsafe_store(i * ld + at, tf_mul(tf_mul(re, cs), inv))
                vec.unsafe_store(i * ld + at + 1, Float32(0.0))
                continue
            # times conj(phase): (re + i im)(cs - i sn)
            var im = vec.unsafe_load(i * ld + at + 1)
            var u = tf_mul(tf_fma(re, cs, tf_mul(im, sn)), inv)
            var w = tf_mul(tf_fma(im, cs, -tf_mul(re, sn)), inv)
            if i == where:
                w = Float32(0.0)
            vec.unsafe_store(i * ld + at, u)
            vec.unsafe_store(i * ld + at + 1, w)
            vec.unsafe_store(i * ld + at + 2, u)
            vec.unsafe_store(i * ld + at + 3, Float32(0.0) - w)
