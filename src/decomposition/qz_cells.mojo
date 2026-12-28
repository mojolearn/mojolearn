# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE GENERALIZED EIGENPROBLEM A x = lambda B x OF TWO GENERAL MATRICES (audit w729a, 2026-12-23): the QZ algorithm
(Moler and Stewart; EISPACK qzhes, qzit, qzval; LAPACK gghrd, hgeqz, tgevc), float32, one pencil at a time, the same
functions on the host's cores and on the GPU (run by decomposition/qz_run.mojo). linalg.eig and eigvals with b run it.
B may be singular: an eigenvalue whose beta is 0 is infinite, and nothing here divides by such a beta.

A = Q H Z^T, B = Q T Z^T with Q and Z orthogonal, T upper triangular, H quasi-triangular at the end. The reflectors, the
shifts, the start vector of a sweep, the 2 x 2 elimination and the finish of a vector are the ordinary problem's
(decomposition/eig_general_cells.mojo).

  scale    A and B each times a power of two (exact), undone on alpha and beta
  factor   B = Q T by Householder reflections, applied to A and Q too
  reduce   for each column j of H: the rotations (two-word reflectors) of rows i - 1, i, i = n - 1 .. j + 2, that zero
           the column, all found from the column alone (`gq_left_chain`), then applied to every column of H and T and
           every row of Q, each line on its own; T then has one entry below the diagonal in every row, and the
           rotations of columns i - 1, i that zero those are all found from T's two diagonals (`gq_right_chain`), then
           applied to every row of H, T and Z. LAPACK gghrd interleaves the two; a rotation from the left and one from
           the right touch the same words in either order with the same result up to rounding
  iterate  `gq_advance`: an entry of H below the diagonal at or below eps ||H||_F is 0 (hgeqz's norm test); the bottom
           block is worked first; an active block whose T starts with a negligible diagonal entry (eps ||T||_F) loses its
           infinite eigenvalue at the top by one reflector of rows, one that ends with such an entry at the bottom by
           one reflector of columns (EISPACK qzit, qzval; a zero inside moves up one place per shift and is met there:
           Watkins); a block of order 2 is kept whole; else a double-shift sweep, its shifts the trailing pencil's
           eigenvalues, exceptional ones on every 10th sweep without a deflation
  sweep    step k: a reflector of rows k .. k + 2 (from H's column k - 1), then one of columns k .. k + 2 and one of
           columns k, k + 1 that make T triangular again. Taken in batches exactly as the ordinary sweep
           (eig_general_cells.mojo THE SWEEP IN BATCHES): the lead works around the diagonal, the columns right of a
           batch take its row reflectors before the next batch, the rows above take the column reflectors afterwards
  values   alpha / beta: H_jj / T_jj; a block of order 2 gives its two eigenvalues, real or a complex pair, by the
           quadratic of H2 T2^-1 (its T has no negligible diagonal entry)
  vectors  one unit per eigenvalue: (beta H - alpha T) x = 0 (LEFT: its transpose) by substitution from the block

No launch, no allocation and no state in this file."""
from x_decomp.cells import F32Ptr, I32Ptr
from x_decomp.eigh_tridiag_cells import (
    tf_add, tf_sub, tf_mul, tf_fma, tf_div, tf_sqrt, tf_ldexp, td_pow2_exponent,
)
from core.block_barrier import team_barrier as dev_barrier
from std.memory import bitcast
from decomposition.eig_general_cells import (
    CF, QF, GE_CONVERGED, GE_EPS, GE_FAILED, GE_NONE, GE_SMALL, GE_STEPS, GE_ST_BOTTOM, GE_ST_COMPLEX, GE_ST_DEFL,
    GE_ST_DONE, GE_ST_ITS, GE_ST_KIND, GE_ST_START, GE_ST_TOP, GE_ST_WIN, GE_SWEEP, ge_batch_edge, ge_bulge_line,
    ge_exceptional, ge_first_owed, ge_house3, ge_shifts, ge_solve_two, ge_start_vector, ge_vector_finish, _abs1,
    _ge_cdiv, _ge_pivot, _ge_scale_x, _signed,
)

#: the round kinds beside GE_NONE and GE_SWEEP: one infinite eigenvalue split off at the top, or at the bottom
comptime GQ_TOP = 3
comptime GQ_BOTTOM = 4

#: words of a step's record: the row reflector (t, v2, v3), the first column reflector (t, v2, v3), the second (t, v2)
comptime GQ_STEP = 8

#: the smallest pivot of the vectors' substitution: 2 eps (the pencil's entries are below 2 and the larger of |alpha|,
#: beta is in [1, 2))
comptime GQ_PIVOT_MIN = Float32(2.384185791015625e-07)


@always_inline
def gq_work_words(n: Int) -> Int:
    """The float32 work words of one pencil: a sweep's records, then the start vector (3), a spare, the two thresholds;
    the factorization keeps its reflector, tau and (on the host) n running sums there, the reduction its rotations."""
    return GQ_STEP * n + 8


# ---------------------------------------------------------------- the reduction


@always_inline
def gq_left_chain(h: F32Ptr, n: Int, j: Int, rot: F32Ptr):
    """The rotations that zero H's column j below row j + 1, from the bottom up: (t, v2) of rows i - 1, i at rot + 2 i.
    The column's own answer is written here."""
    var i = n - 1
    while i > j + 1:
        var made = ge_house3(h.unsafe_load((i - 1) * n + j), h.unsafe_load(i * n + j), Float32(0.0))
        rot.unsafe_store(2 * i, made[1])
        rot.unsafe_store(2 * i + 1, made[2])
        h.unsafe_store((i - 1) * n + j, made[0])
        h.unsafe_store(i * n + j, Float32(0.0))
        i -= 1


@always_inline
def gq_right_chain(t: F32Ptr, n: Int, j: Int, rot: F32Ptr):
    """The rotations of columns i, i - 1 that zero T's entries (i, i - 1), i = n - 1 .. j + 2: (t, v2) at rot + 2 i. Row
    i's diagonal entry is first taken through rotation i + 1, exactly as `ge_bulge_line` will."""
    var i = n - 1
    while i > j + 1:
        var d = t.unsafe_load(i * n + i)
        if i + 1 < n:
            var t1 = rot.unsafe_load(2 * i + 2)
            var v2 = rot.unsafe_load(2 * i + 3)
            var s = tf_fma(v2, d, t.unsafe_load(i * n + i + 1))
            d = tf_fma(-tf_mul(t1, v2), s, d)
        var made = ge_house3(d, t.unsafe_load(i * n + i - 1), Float32(0.0))
        rot.unsafe_store(2 * i, made[1])
        rot.unsafe_store(2 * i + 1, made[2])
        i -= 1


@always_inline
def gq_left_line(x: F32Ptr, stride: Int, hi: Int, j: Int, rot: F32Ptr):
    """The row rotations hi .. j + 2 on one line (a column of H or T; a row of Q), in order."""
    var i = hi
    while i > j + 1:
        ge_bulge_line(x.unsafe_offset((i - 1) * stride), stride, rot.unsafe_load(2 * i), rot.unsafe_load(2 * i + 1), Float32(0.0),
                      False)
        i -= 1


@always_inline
def gq_left_columns(x: F32Ptr, n: Int, j: Int, lo: Int, hi: Int, triangular: Bool, rot: F32Ptr):
    """`gq_left_line` of the columns lo .. hi - 1 together, one rotation at a time (the host's form); triangular: a
    column of T starts at the first rotation that meets a word of it that is not 0."""
    var i = n - 1
    while i > j + 1:
        var t1 = rot.unsafe_load(2 * i)
        var v2 = rot.unsafe_load(2 * i + 1)
        for c in range(max(lo, i - 1) if triangular else lo, hi):
            ge_bulge_line(x.unsafe_offset((i - 1) * n + c), n, t1, v2, Float32(0.0), False)
        i -= 1


@always_inline
def gq_reduce_left_unit(u: Int, n: Int, j: Int, h: F32Ptr, t: F32Ptr, q: F32Ptr, rot: F32Ptr):
    """Line u of the 3 n lines of a column's row rotations: column u of H, u - n of T, row u - 2 n of Q."""
    if u < n:
        if u > j:
            gq_left_line(h.unsafe_offset(u), n, n - 1, j, rot)
    elif u < 2 * n:
        gq_left_line(t.unsafe_offset(u - n), n, min(n - 1, u - n + 1), j, rot)
    else:
        gq_left_line(q.unsafe_offset((u - 2 * n) * n), 1, n - 1, j, rot)


@always_inline
def gq_reduce_right_unit(u: Int, n: Int, j: Int, h: F32Ptr, t: F32Ptr, z: F32Ptr, rot: F32Ptr):
    """Line u of the 3 n lines of a column's column rotations: row u of H, u - n of T, u - 2 n of Z."""
    var x = h.unsafe_offset(u * n)
    var last = j + 2
    if u >= 2 * n:
        x = z.unsafe_offset((u - 2 * n) * n)
    elif u >= n:
        x = t.unsafe_offset((u - n) * n)
        last = max(j + 2, u - n)
    var i = n - 1
    while i >= last:
        ge_bulge_line(x.unsafe_offset(i), -1, rot.unsafe_load(2 * i), rot.unsafe_load(2 * i + 1), Float32(0.0), False)
        i -= 1
    if u >= n and u < 2 * n and u - n > j + 1:
        x.unsafe_store(u - n - 1, Float32(0.0))


@always_inline
def gq_square_sum(x: F32Ptr, n: Int) -> Float32:
    var s = Float32(0.0)
    for i in range(n):
        var v = x.unsafe_load(i)
        s = tf_fma(v, v, s)
    return s


@always_inline
def gq_thresholds(hs: F32Ptr, ts: F32Ptr, n: Int, rf: F32Ptr):
    """eps times the Frobenius norms of H and T, from their rows' sums of squares."""
    var a = Float32(0.0)
    var b = Float32(0.0)
    for r in range(n):
        a = tf_add(a, hs.unsafe_load(r))
        b = tf_add(b, ts.unsafe_load(r))
    rf.unsafe_store(GQ_STEP * n + 4, tf_mul(GE_EPS, tf_sqrt(a)))
    rf.unsafe_store(GQ_STEP * n + 5, tf_mul(GE_EPS, tf_sqrt(b)))


# ---------------------------------------------------------------- the iteration


@always_inline
def _gq_diagonal(t: F32Ptr, n: Int, i: Int, btol: Float32) -> Float32:
    """T's diagonal entry i, a negligible one raised to the threshold (only the shifts and the start vector divide by
    it, and those decide the speed of the iteration, not its answer)."""
    var d = t.unsafe_load(i * n + i)
    var least = max(btol, GE_SMALL)
    return _signed(least, d) if abs(d) < least else d


@always_inline
def gq_ratio(h: F32Ptr, t: F32Ptr, n: Int, p: Int, btol: Float32) -> QF:
    """H2 T2^-1 of the 2 x 2 blocks at p: (m11, m21, m12, m22)."""
    var b11 = _gq_diagonal(t, n, p, btol)
    var b22 = _gq_diagonal(t, n, p + 1, btol)
    var b12 = t.unsafe_load(p * n + p + 1)
    var m11 = tf_div(h.unsafe_load(p * n + p), b11)
    var m21 = tf_div(h.unsafe_load((p + 1) * n + p), b11)
    var m12 = tf_div(tf_fma(-m11, b12, h.unsafe_load(p * n + p + 1)), b22)
    var m22 = tf_div(tf_fma(-m21, b12, h.unsafe_load((p + 1) * n + p + 1)), b22)
    return QF(m11, m21, m12, m22)


@always_inline
def gq_pair(h: F32Ptr, t: F32Ptr, n: Int, p: Int, btol: Float32, ar: F32Ptr, ai: F32Ptr, be: F32Ptr) -> Bool:
    """The two eigenvalues of the block of order 2 at p as alpha / beta, beta = sqrt|T_pp T_p+1,p+1| for both; answers
    whether they are a complex pair (the positive imaginary part first)."""
    var m = gq_ratio(h, t, n, p, btol)
    var half = tf_mul(Float32(0.5), tf_sub(m[0], m[3]))
    var cross = tf_mul(m[2], m[1])
    var disc = tf_fma(half, half, cross)
    var beta = tf_mul(tf_sqrt(abs(t.unsafe_load(p * n + p))), tf_sqrt(abs(t.unsafe_load((p + 1) * n + p + 1))))
    be.unsafe_store(p, beta)
    be.unsafe_store(p + 1, beta)
    if disc >= Float32(0.0):
        var far = tf_add(half, _signed(tf_sqrt(disc), half))
        var one = tf_add(m[3], far)
        var two = m[3]
        if far != Float32(0.0):
            two = tf_sub(m[3], tf_div(cross, far))
        ar.unsafe_store(p, tf_mul(one, beta))
        ar.unsafe_store(p + 1, tf_mul(two, beta))
        ai.unsafe_store(p, Float32(0.0))
        ai.unsafe_store(p + 1, Float32(0.0))
        return False
    var re = tf_mul(tf_mul(Float32(0.5), tf_add(m[0], m[3])), beta)
    var im = tf_mul(tf_sqrt(-disc), beta)
    ar.unsafe_store(p, re)
    ar.unsafe_store(p + 1, re)
    ai.unsafe_store(p, im)
    ai.unsafe_store(p + 1, -im)
    return True


@always_inline
def gq_start(h: F32Ptr, t: F32Ptr, n: Int, top: Int, bottom: Int, defl: Int, btol: Float32) -> QF:
    """The start vector of the sweep on rows top .. bottom (bottom >= top + 2)."""
    var lead = gq_ratio(h, t, n, top, btol)
    var next = tf_div(h.unsafe_load((top + 2) * n + top + 1), _gq_diagonal(t, n, top + 1, btol))
    var tail = gq_ratio(h, t, n, bottom - 1, btol)
    var rt: QF
    if defl % 20 == 0:
        var up = tf_div(h.unsafe_load((bottom - 1) * n + bottom - 2), _gq_diagonal(t, n, bottom - 2, btol))
        rt = ge_exceptional(tail[3], tf_add(abs(tail[1]), abs(up)))
    elif defl % 10 == 0:
        rt = ge_exceptional(lead[0], tf_add(abs(lead[1]), abs(next)))
    else:
        rt = ge_shifts(tail[0], tail[1], tail[2], tail[3])
    return ge_start_vector(lead[0], lead[2], lead[1], lead[3], next, rt)


@always_inline
def gq_advance(h: F32Ptr, t: F32Ptr, n: Int, ar: F32Ptr, ai: F32Ptr, be: F32Ptr, block: I32Ptr, st: I32Ptr,
               rf: F32Ptr):
    """One decision of the iteration, by one thread (module note, iterate). block[j]: 0 a block of order 1, 1 and 2 the
    rows of a block of order 2."""
    var bottom = Int(st.unsafe_load(GE_ST_BOTTOM))
    var defl = Int(st.unsafe_load(GE_ST_DEFL))
    var its = Int(st.unsafe_load(GE_ST_ITS))
    var atol = max(rf.unsafe_load(GQ_STEP * n + 4), GE_SMALL)
    var btol = rf.unsafe_load(GQ_STEP * n + 5)
    var kind = GE_NONE
    while True:
        if bottom < 0:
            st.unsafe_store(GE_ST_DONE, Int32(GE_CONVERGED))
            break
        var top = bottom
        while top > 0:
            if abs(h.unsafe_load(top * n + top - 1)) <= atol:
                h.unsafe_store(top * n + top - 1, Float32(0.0))
                break
            top -= 1
        if top == bottom:
            var d = t.unsafe_load(bottom * n + bottom)
            if abs(d) <= btol:
                d = Float32(0.0)
                t.unsafe_store(bottom * n + bottom, d)
            var a = h.unsafe_load(bottom * n + bottom)
            ar.unsafe_store(bottom, -a if d < Float32(0.0) else a)
            ai.unsafe_store(bottom, Float32(0.0))
            be.unsafe_store(bottom, abs(d))
            block.unsafe_store(bottom, Int32(0))
            bottom -= 1
            defl = 0
            its = 0
            continue
        st.unsafe_store(GE_ST_TOP, Int32(top))
        st.unsafe_store(GE_ST_WIN, Int32(bottom))
        st.unsafe_store(GE_ST_START, Int32(top))
        if abs(t.unsafe_load(top * n + top)) <= btol:
            # rows top, top + 1: H's entry below the diagonal becomes 0, T's column top stays 0
            var made = ge_house3(h.unsafe_load(top * n + top), h.unsafe_load((top + 1) * n + top), Float32(0.0))
            rf.unsafe_store(GQ_STEP * top, made[1])
            rf.unsafe_store(GQ_STEP * top + 1, made[2])
            h.unsafe_store(top * n + top, made[0])
            h.unsafe_store((top + 1) * n + top, Float32(0.0))
            t.unsafe_store(top * n + top, Float32(0.0))
            kind = GQ_TOP
            break
        if abs(t.unsafe_load(bottom * n + bottom)) <= btol:
            # columns bottom, bottom - 1: H's entry left of the diagonal becomes 0, T's row bottom stays 0
            var made = ge_house3(h.unsafe_load(bottom * n + bottom), h.unsafe_load(bottom * n + bottom - 1),
                                 Float32(0.0))
            rf.unsafe_store(GQ_STEP * bottom, made[1])
            rf.unsafe_store(GQ_STEP * bottom + 1, made[2])
            h.unsafe_store(bottom * n + bottom, made[0])
            h.unsafe_store(bottom * n + bottom - 1, Float32(0.0))
            t.unsafe_store(bottom * n + bottom, Float32(0.0))
            kind = GQ_BOTTOM
            break
        if top == bottom - 1:
            if gq_pair(h, t, n, top, btol, ar, ai, be):
                st.unsafe_store(GE_ST_COMPLEX, Int32(1))
            block.unsafe_store(top, Int32(1))
            block.unsafe_store(bottom, Int32(2))
            bottom -= 2
            defl = 0
            its = 0
            continue
        if its >= 30 * max(10, n):
            st.unsafe_store(GE_ST_DONE, Int32(GE_FAILED))
            break
        its += 1
        defl += 1
        var v = gq_start(h, t, n, top, bottom, defl, btol)
        rf.unsafe_store(GQ_STEP * n, v[0])
        rf.unsafe_store(GQ_STEP * n + 1, v[1])
        rf.unsafe_store(GQ_STEP * n + 2, v[2])
        kind = GE_SWEEP
        break
    st.unsafe_store(GE_ST_BOTTOM, Int32(bottom))
    st.unsafe_store(GE_ST_DEFL, Int32(defl))
    st.unsafe_store(GE_ST_ITS, Int32(its))
    st.unsafe_store(GE_ST_KIND, Int32(kind))


@always_inline
def _gq_rows_step(x: F32Ptr, stride: Int, k: Int, three: Bool, rf: F32Ptr):
    """Step k's row reflector on a line (a column of H or T, a row of Q)."""
    ge_bulge_line(x.unsafe_offset(k * stride), stride, rf.unsafe_load(GQ_STEP * k), rf.unsafe_load(GQ_STEP * k + 1),
                  rf.unsafe_load(GQ_STEP * k + 2), three)


@always_inline
def _gq_columns_first(x: F32Ptr, k: Int, rf: F32Ptr):
    """Step k's first column reflector on a row: words k + 2, k + 1, k."""
    ge_bulge_line(x.unsafe_offset(k + 2), -1, rf.unsafe_load(GQ_STEP * k + 3), rf.unsafe_load(GQ_STEP * k + 4),
                  rf.unsafe_load(GQ_STEP * k + 5), True)


@always_inline
def _gq_columns_second(x: F32Ptr, k: Int, rf: F32Ptr):
    """Step k's second column reflector on a row: words k + 1, k."""
    ge_bulge_line(x.unsafe_offset(k + 1), -1, rf.unsafe_load(GQ_STEP * k + 6), rf.unsafe_load(GQ_STEP * k + 7), Float32(0.0),
                  False)


@always_inline
def gq_chase(h: F32Ptr, t: F32Ptr, n: Int, k0: Int, k1: Int, top: Int, bottom: Int, rf: F32Ptr):
    """One batch of a sweep, by one thread: the reflectors of steps k0 .. k1 - 1, each applied to H and T on the columns
    up to `ge_batch_edge` and on the rows from k0 down."""
    var edge = ge_batch_edge(k1, bottom)
    for k in range(k0, k1):
        var three = k < bottom - 1
        var made: QF
        if k > top:
            made = ge_house3(h.unsafe_load(k * n + k - 1), h.unsafe_load((k + 1) * n + k - 1),
                             h.unsafe_load((k + 2) * n + k - 1) if three else Float32(0.0))
            h.unsafe_store(k * n + k - 1, made[0])
            h.unsafe_store((k + 1) * n + k - 1, Float32(0.0))
            if three:
                h.unsafe_store((k + 2) * n + k - 1, Float32(0.0))
        else:
            made = ge_house3(rf.unsafe_load(GQ_STEP * n), rf.unsafe_load(GQ_STEP * n + 1),
                             rf.unsafe_load(GQ_STEP * n + 2))
        rf.unsafe_store(GQ_STEP * k, made[1])
        rf.unsafe_store(GQ_STEP * k + 1, made[2])
        rf.unsafe_store(GQ_STEP * k + 2, made[3])
        # (each reflector is applied from the words just made, not read back from its record for every line)
        for c in range(k, edge + 1):
            ge_bulge_line(h.unsafe_offset(k * n + c), n, made[1], made[2], made[3], three)
            ge_bulge_line(t.unsafe_offset(k * n + c), n, made[1], made[2], made[3], three)
        var last = min(k + 3, bottom)
        if three:
            # T's row k + 2: (0, 0, beta)
            var row = t.unsafe_offset((k + 2) * n)
            made = ge_house3(row.unsafe_load(k + 2), row.unsafe_load(k + 1), row.unsafe_load(k))
            rf.unsafe_store(GQ_STEP * k + 3, made[1])
            rf.unsafe_store(GQ_STEP * k + 4, made[2])
            rf.unsafe_store(GQ_STEP * k + 5, made[3])
            row.unsafe_store(k + 2, made[0])
            row.unsafe_store(k + 1, Float32(0.0))
            row.unsafe_store(k, Float32(0.0))
            for r in range(k0, k + 2):
                ge_bulge_line(t.unsafe_offset(r * n + k + 2), -1, made[1], made[2], made[3], True)
            for r in range(k0, last + 1):
                ge_bulge_line(h.unsafe_offset(r * n + k + 2), -1, made[1], made[2], made[3], True)
        # T's row k + 1: (0, beta)
        var row = t.unsafe_offset((k + 1) * n)
        made = ge_house3(row.unsafe_load(k + 1), row.unsafe_load(k), Float32(0.0))
        rf.unsafe_store(GQ_STEP * k + 6, made[1])
        rf.unsafe_store(GQ_STEP * k + 7, made[2])
        row.unsafe_store(k + 1, made[0])
        row.unsafe_store(k, Float32(0.0))
        for r in range(k0, k + 1):
            ge_bulge_line(t.unsafe_offset(r * n + k + 1), -1, made[1], made[2], Float32(0.0), False)
        for r in range(k0, last + 1):
            ge_bulge_line(h.unsafe_offset(r * n + k + 1), -1, made[1], made[2], Float32(0.0), False)


@always_inline
def gq_rows_line(x: F32Ptr, stride: Int, lo: Int, hi: Int, bottom: Int, rf: F32Ptr):
    """The row reflectors of steps lo .. hi - 1 on one line, in order."""
    for k in range(lo, hi):
        _gq_rows_step(x, stride, k, k < bottom - 1, rf)


@always_inline
def gq_rows_columns(x: F32Ptr, n: Int, k0: Int, k1: Int, lo: Int, hi: Int, bottom: Int, rf: F32Ptr):
    """`gq_rows_line` of the columns lo .. hi - 1 together, one step at a time (the host's form): a step's reflector is
    read once, not once a column."""
    for k in range(k0, k1):
        var t1 = rf.unsafe_load(GQ_STEP * k)
        var v2 = rf.unsafe_load(GQ_STEP * k + 1)
        var v3 = rf.unsafe_load(GQ_STEP * k + 2)
        var three = k < bottom - 1
        for c in range(lo, hi):
            ge_bulge_line(x.unsafe_offset(k * n + c), n, t1, v2, v3, three)


@always_inline
def gq_rows_pair(x: F32Ptr, y: F32Ptr, stride: Int, lo: Int, hi: Int, bottom: Int, rf: F32Ptr):
    """`gq_rows_line` of the same line of H and of T together, a step's reflector read once for the two."""
    for k in range(lo, hi):
        var t1 = rf.unsafe_load(GQ_STEP * k)
        var v2 = rf.unsafe_load(GQ_STEP * k + 1)
        var v3 = rf.unsafe_load(GQ_STEP * k + 2)
        var three = k < bottom - 1
        ge_bulge_line(x.unsafe_offset(k * stride), stride, t1, v2, v3, three)
        ge_bulge_line(y.unsafe_offset(k * stride), stride, t1, v2, v3, three)


@always_inline
def gq_columns_line(x: F32Ptr, lo: Int, bottom: Int, rf: F32Ptr):
    """The column reflectors of steps lo .. bottom - 1 on one row, in order."""
    for k in range(lo, bottom):
        if k < bottom - 1:
            _gq_columns_first(x, k, rf)
        _gq_columns_second(x, k, rf)


@always_inline
def gq_columns_pair(x: F32Ptr, y: F32Ptr, lo: Int, bottom: Int, rf: F32Ptr):
    """`gq_columns_line` of the same row of H and of T together, a step's reflectors read once for the two."""
    for k in range(lo, bottom):
        var step = rf.unsafe_offset(GQ_STEP * k)
        if k < bottom - 1:
            var t1 = step.unsafe_load(3)
            var v2 = step.unsafe_load(4)
            var v3 = step.unsafe_load(5)
            ge_bulge_line(x.unsafe_offset(k + 2), -1, t1, v2, v3, True)
            ge_bulge_line(y.unsafe_offset(k + 2), -1, t1, v2, v3, True)
        var t2 = step.unsafe_load(6)
        var w2 = step.unsafe_load(7)
        ge_bulge_line(x.unsafe_offset(k + 1), -1, t2, w2, Float32(0.0), False)
        ge_bulge_line(y.unsafe_offset(k + 1), -1, t2, w2, Float32(0.0), False)


@always_inline
def gq_round(tid: Int, nt: Int, h: F32Ptr, t: F32Ptr, n: Int, ar: F32Ptr, ai: F32Ptr, be: F32Ptr, block: I32Ptr,
             st: I32Ptr, rf: F32Ptr):
    """One round of one pencil, run by the `nt` threads of one GPU block (the host runs the same functions:
    decomposition/qz_run.mojo `_host_iterate`): the lead's decision, then, for a sweep, its batches on the columns of
    the active window, two barriers each. `gq_far_unit` applies the rest."""
    if st.unsafe_load(GE_ST_DONE) != Int32(0):
        return
    dev_barrier()
    if tid == 0:
        gq_advance(h, t, n, ar, ai, be, block, st, rf)
    dev_barrier()
    if st.unsafe_load(GE_ST_KIND) != Int32(GE_SWEEP):
        return
    var top = Int(st.unsafe_load(GE_ST_TOP))
    var bottom = Int(st.unsafe_load(GE_ST_WIN))
    var k0 = top
    while k0 < bottom:
        var k1 = min(k0 + GE_STEPS, bottom)
        if tid == 0:
            gq_chase(h, t, n, k0, k1, top, bottom, rf)
        dev_barrier()
        var c = ge_batch_edge(k1, bottom) + 1 + tid
        while c <= bottom:
            gq_rows_pair(h.unsafe_offset(c), t.unsafe_offset(c), n, k0, k1, bottom, rf)
            c += nt
        dev_barrier()
        k0 = k1


@always_inline
def gq_far_unit[K: Int](u: Int, n: Int, h: F32Ptr, t: F32Ptr, q: F32Ptr, z: F32Ptr, st: I32Ptr, rf: F32Ptr,
                        whole: Bool, wantq: Bool, wantz: Bool):
    """Line u of the 4 n lines a round still owes: column u of H and T, row u - n of H and T, row u - 2 n of Q, row u -
    3 n of Z. whole: H and T are wanted outside the active window too. K: the steps of the sweep's batches."""
    var kind = Int(st.unsafe_load(GE_ST_KIND))
    if kind == GE_NONE:
        return
    var top = Int(st.unsafe_load(GE_ST_TOP))
    var bottom = Int(st.unsafe_load(GE_ST_WIN))
    if u < n:
        if u > bottom and not whole:
            return
        if kind == GE_SWEEP:
            if u > bottom:
                gq_rows_pair(h.unsafe_offset(u), t.unsafe_offset(u), n, top, bottom, bottom, rf)
        elif kind == GQ_TOP:
            if u > top:
                _gq_rows_step(h.unsafe_offset(u), n, top, False, rf)
                _gq_rows_step(t.unsafe_offset(u), n, top, False, rf)
    elif u < 2 * n:
        var r = u - n
        if r > bottom or (r < top and not whole):
            return
        if kind == GE_SWEEP:
            var lo = ge_first_owed[K](r, top)
            gq_columns_pair(h.unsafe_offset(r * n), t.unsafe_offset(r * n), lo, bottom, rf)
        elif kind == GQ_BOTTOM and r < bottom:
            _gq_split_bottom(h.unsafe_offset(r * n), bottom, rf)
            _gq_split_bottom(t.unsafe_offset(r * n), bottom, rf)
    elif u < 3 * n:
        if wantq:
            var x = q.unsafe_offset((u - 2 * n) * n)
            if kind == GE_SWEEP:
                gq_rows_line(x, 1, top, bottom, bottom, rf)
            elif kind == GQ_TOP:
                _gq_rows_step(x, 1, top, False, rf)
    elif wantz:
        var x = z.unsafe_offset((u - 3 * n) * n)
        if kind == GE_SWEEP:
            gq_columns_line(x, top, bottom, rf)
        elif kind == GQ_BOTTOM:
            _gq_split_bottom(x, bottom, rf)


@always_inline
def _gq_split_bottom(x: F32Ptr, bottom: Int, rf: F32Ptr):
    """GQ_BOTTOM's reflector of columns bottom, bottom - 1 on a row."""
    ge_bulge_line(x.unsafe_offset(bottom), -1, rf.unsafe_load(GQ_STEP * bottom), rf.unsafe_load(GQ_STEP * bottom + 1), Float32(0.0),
                  False)


# ---------------------------------------------------------------- the answers


@always_inline
def gq_value_unit(j: Int, n: Int, ar: F32Ptr, ai: F32Ptr, be: F32Ptr, ea: Int, eb: Int, found: Bool,
                  homogeneous: Bool, w: F32Ptr):
    """Eigenvalue j as SciPy answers it, H = A 2^ea and T = B 2^eb: alpha / beta; an infinity for beta 0; NaN when alpha
    is 0 too (its imaginary part as well when the pencil has a complex pair). homogeneous: alpha, and beta n words on."""
    var re = ar.unsafe_load(j)
    var im = ai.unsafe_load(j)
    var beta = be.unsafe_load(j)
    if homogeneous:
        w.unsafe_store(2 * j, tf_ldexp(re, -ea))
        w.unsafe_store(2 * j + 1, tf_ldexp(im, -ea))
        w.unsafe_store(2 * (n + j), tf_ldexp(beta, -eb))
        w.unsafe_store(2 * (n + j) + 1, Float32(0.0))
        return
    if beta == Float32(0.0):
        var nan = bitcast[DType.float32](UInt32(0x7FC00000))
        var zero = re == Float32(0.0)
        w.unsafe_store(2 * j, nan if zero else bitcast[DType.float32](UInt32(0x7F800000)))
        w.unsafe_store(2 * j + 1, nan if zero and found else Float32(0.0))
        return
    w.unsafe_store(2 * j, tf_ldexp(tf_div(re, beta), eb - ea))
    w.unsafe_store(2 * j + 1, tf_ldexp(tf_div(im, beta), eb - ea))


@always_inline
def _gq_entry[LEFT: Bool](h: F32Ptr, t: F32Ptr, n: Int, i: Int, j: Int, lam: QF) -> CF:
    """Entry (i, j) of beta H - alpha T, or of its transpose; lam = (re alpha, im alpha, beta, 0)."""
    var at = j * n + i if LEFT else i * n + j
    var b = t.unsafe_load(at)
    return CF(tf_fma(lam[2], h.unsafe_load(at), -tf_mul(lam[0], b)), -tf_mul(lam[1], b))


@always_inline
def _gq_residual[LEFT: Bool](h: F32Ptr, t: F32Ptr, x: F32Ptr, n: Int, j: Int, lo: Int, hi: Int, lam: QF) -> CF:
    """The sum over m in [lo, hi) of entry (j, m) times x[m], ascending."""
    var re = Float32(0.0)
    var im = Float32(0.0)
    if lam[1] == Float32(0.0):
        for m in range(lo, hi):
            re = tf_fma(_gq_entry[LEFT](h, t, n, j, m, lam)[0], x.unsafe_load(m), re)
        return CF(re, im)
    for m in range(lo, hi):
        var c = _gq_entry[LEFT](h, t, n, j, m, lam)
        var a = x.unsafe_load(m)
        var b = x.unsafe_load(n + m)
        re = tf_fma(-c[1], b, tf_fma(c[0], a, re))
        im = tf_fma(c[1], a, tf_fma(c[0], b, im))
    return CF(re, im)


@always_inline
def gq_vector_unit[LEFT: Bool, REAL: Bool](
    k: Int, n: Int, h: F32Ptr, t: F32Ptr, z: F32Ptr, x: F32Ptr, zero: I32Ptr, ar: F32Ptr, ai: F32Ptr, be: F32Ptr,
    block: I32Ptr, vec: F32Ptr
):
    """Eigenvector k of the pencil into column k of `vec`, in the form of `ge_vector_unit`: the substitution on H and T,
    then z (Z; LEFT: Q), the norm and the phase. zero: n zero words (no balancing). x: 2 n words."""
    if ai.unsafe_load(k) < Float32(0.0):
        return  # written with the first of its pair
    var pair = ai.unsafe_load(k) > Float32(0.0)
    for i in range(2 * n):
        x.unsafe_store(i, Float32(0.0))
    var big = max(max(abs(ar.unsafe_load(k)), ai.unsafe_load(k)), be.unsafe_load(k))
    var e0 = td_pow2_exponent(big)
    var lam = QF(tf_ldexp(ar.unsafe_load(k), e0), tf_ldexp(ai.unsafe_load(k), e0), tf_ldexp(be.unsafe_load(k), e0),
                 Float32(0.0))
    var first = k
    var last = k
    if block.unsafe_load(k) == Int32(0):
        x.unsafe_store(k, Float32(1.0))
    else:
        if block.unsafe_load(k) == Int32(2):
            first = k - 1
        last = first + 1
        # the null vector of the block's larger row (c0, c1): (-c1, c0)
        var c0 = _gq_entry[LEFT](h, t, n, first, first, lam)
        var c1 = _gq_entry[LEFT](h, t, n, first, last, lam)
        var d0 = _gq_entry[LEFT](h, t, n, last, first, lam)
        var d1 = _gq_entry[LEFT](h, t, n, last, last, lam)
        if tf_add(_abs1(d0), _abs1(d1)) > tf_add(_abs1(c0), _abs1(c1)):
            c0 = d0
            c1 = d1
        var top = max(max(abs(c0[0]), abs(c0[1])), max(abs(c1[0]), abs(c1[1])))
        if top == Float32(0.0):
            x.unsafe_store(k, Float32(1.0))
        else:
            var e = td_pow2_exponent(top)
            x.unsafe_store(first, tf_ldexp(-c1[0], e))
            x.unsafe_store(n + first, tf_ldexp(-c1[1], e))
            x.unsafe_store(last, tf_ldexp(c0[0], e))
            x.unsafe_store(n + last, tf_ldexp(c0[1], e))
    var j = last + 1 if LEFT else first - 1
    while (j < n) if LEFT else (j >= 0):
        var two = block.unsafe_load(j) != Int32(0)
        # the block's rows a0 <= a1 and the solved rows lo .. hi - 1
        var a0 = j
        var a1 = j
        var lo = first
        var hi = j
        comptime if LEFT:
            if two:
                a1 = j + 1
        else:
            if two:
                a0 = j - 1
            lo = j + 1
            hi = last + 1
        var r0 = _gq_residual[LEFT](h, t, x, n, a0, lo, hi, lam)
        var r1 = r0
        if two:
            r1 = _gq_residual[LEFT](h, t, x, n, a1, lo, hi, lam)
        var most = max(max(abs(r0[0]), abs(r0[1])), max(abs(r1[0]), abs(r1[1])))
        if most > Float32(1.0):
            var e = td_pow2_exponent(most) - 1
            _ge_scale_x(x, n, lo, hi, e)
            r0 = CF(tf_ldexp(r0[0], e), tf_ldexp(r0[1], e))
            r1 = CF(tf_ldexp(r1[0], e), tf_ldexp(r1[1], e))
        r0 = CF(-r0[0], -r0[1])
        r1 = CF(-r1[0], -r1[1])
        var p0 = _gq_entry[LEFT](h, t, n, a0, a0, lam)
        var x0: CF
        if two:
            var both = ge_solve_two(p0, _gq_entry[LEFT](h, t, n, a0, a1, lam), _gq_entry[LEFT](h, t, n, a1, a0, lam),
                                    _gq_entry[LEFT](h, t, n, a1, a1, lam), r0, r1, GQ_PIVOT_MIN)
            x0 = CF(both[0], both[1])
            x.unsafe_store(a1, both[2])
            x.unsafe_store(n + a1, both[3])
        else:
            x0 = _ge_cdiv(r0, _ge_pivot(p0, GQ_PIVOT_MIN))
        x.unsafe_store(a0, x0[0])
        x.unsafe_store(n + a0, x0[1])
        comptime if LEFT:
            j = a1 + 1
        else:
            j = a0 - 1
    var most = Float32(0.0)
    for i in range(2 * n):
        most = max(most, abs(x.unsafe_load(i)))
    _ge_scale_x(x, n, 0, n, td_pow2_exponent(most))
    ge_vector_finish[LEFT, REAL](k, n, first if LEFT else 0, n if LEFT else last + 1, pair, z, x, zero, vec)
