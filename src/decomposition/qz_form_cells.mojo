# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHAT linalg.qz AND ordqz DO AFTER THE QZ ITERATION (lane w746, 2026-12-23), on the pencil H = Q^T A Z, T = Q^T B Z that
decomposition/qz_cells.mojo made (H quasi-triangular, T triangular), float32, one pencil at a time, the same functions on
the host's cores and on the GPU (run by decomposition/qz_run.mojo):

  split    a 2 x 2 block with two real eigenvalues made triangular: the null vector x of H2 - lambda T2 gives the column
           rotation, H2 x or T2 x (the larger) the row rotation
  order    (ordqz, the Riccati solvers) the blocks whose eigenvalue meets the condition moved to the top in their order,
           by swaps of neighbours (LAPACK tgex2, the direct swap): for (A11, B11) above (A22, B22) the solution of A11 R -
           L A22 = A12, B11 R - L B22 = B12 gives the deflating subspaces [-R; I] and [-L; I] of the lower pair; the
           orthogonal V and U that start with them turn the pairs around. The rounds are those of a Schur form's order
           (decomposition/schur_order_cells.mojo THE ORDER IN ROUNDS), with a left and a right factor per swap, so the
           lead and the far lines are written for two matrices here
  standard T's diagonal made non-negative (a column of H, T and Z negated), a complex pair's T2 made diagonal by its
           singular vectors: LAPACK gges' real form
  complex  (output='complex') each remaining 2 x 2 block made triangular by a unitary pair, T2's diagonal real and
           positive; alpha and beta are that form's diagonals in both outputs, as LAPACK's

THE BLOCK PASSES (split, standard): every block's two factors are found from the block alone (`gf_lead_unit`), then each
line is its own unit: a column of H and T right of the blocks and a row of Q take the left factors, a row of H and T above
them and a row of Z the right ones. No launch, no allocation and no state in this file."""
from x_decomp.cells import F32Ptr, I32Ptr
from x_decomp.eigh_tridiag_cells import tf_add, tf_sub, tf_mul, tf_fma, tf_div, tf_sqrt, tf_ldexp
from decomposition.eig_general_cells import CF, GE_EPS, GE_PIVOT_MIN, ge_hypot, ge_rot_line, _ge_mulsub, _signed
from decomposition.qz_cells import gq_ratio
from decomposition.schur_order_cells import (
    SO_ACCEPT, SO_AT, SO_COUNT, SO_CURSOR, SO_DEST, SO_DONE, SO_FINISHED, SO_IUC, SO_LHP, SO_RECORDS, SO_REFUSED, SO_RHP,
    SO_SDIM, SO_SIZE, SO_SWAPS, SO_WINDOW, so_block, so_eliminate, so_line, so_partner, _so_basis,
)

#: float32 words of a swap (its left and its right 4 x 4 factor), and of one pencil's order: the swaps of a round, then
#: the scratch (the two blocks, the solution, the system 8 x 9, a basis 4 x 2)
comptime GF_SWAP = 32
comptime GF_SCRATCH = GF_SWAP * SO_SWAPS
comptime GF_WORK = GF_SCRATCH + 16 + 16 + 8 + 72 + 8
#: int32 state of one pencil's order: schur's (SO_*), then the system's column order
comptime GF_ORDER = SO_RECORDS + 2 * SO_SWAPS
comptime GF_STATE = GF_ORDER + 8

#: words of a row's record in a block pass: the left factor (2 x 2), the right factor (2 x 2)
comptime GF_REC = 8
comptime GF_PLAIN = 0  # nothing to do at this row
comptime GF_FLIP = 1  # its column of H, T and Z negated
comptime GF_PAIR = 2  # the block's two factors


# ---------------------------------------------------------------- the block passes


@always_inline
def _gf_two(x: F32Ptr, stride: Int, w: F32Ptr):
    """(x_0, x_1) W for a line's two words."""
    var a = x.unsafe_load(0)
    var b = x.unsafe_load(stride)
    x.unsafe_store(0, tf_fma(b, w.unsafe_load(2), tf_mul(a, w.unsafe_load(0))))
    x.unsafe_store(stride, tf_fma(b, w.unsafe_load(3), tf_mul(a, w.unsafe_load(1))))


@always_inline
def _gf_frame(w: F32Ptr, a: Float32, b: Float32):
    """The rotation whose first column is (a, b) over its length."""
    var r = ge_hypot(a, b)
    var c = Float32(1.0)
    var s = Float32(0.0)
    if r > Float32(0.0):
        c = tf_div(a, r)
        s = tf_div(b, r)
    w.unsafe_store(0, c)
    w.unsafe_store(1, -s)
    w.unsafe_store(2, s)
    w.unsafe_store(3, c)


@always_inline
def _gf_block(x: F32Ptr, n: Int, p: Int, u: F32Ptr, v: F32Ptr):
    """The 2 x 2 block at p becomes U^T X V."""
    var at = x.unsafe_offset(p * n + p)
    _gf_two(at, 1, v)
    _gf_two(at.unsafe_offset(n), 1, v)
    _gf_two(at, n, u)
    _gf_two(at.unsafe_offset(1), n, u)


@always_inline
def gf_lead_unit(p: Int, n: Int, h: F32Ptr, t: F32Ptr, rec: F32Ptr, mark: I32Ptr, standard: Bool):
    """Row p's record of a block pass (split, or standard), and the block's own words."""
    mark.unsafe_store(p, Int32(GF_PLAIN))
    if p > 0 and h.unsafe_load(p * n + p - 1) != Float32(0.0):
        return  # the second row of a block
    var at = p * n + p
    if so_block(h, n, p) == 1:
        if standard and t.unsafe_load(at) < Float32(0.0):
            t.unsafe_store(at, -t.unsafe_load(at))
            h.unsafe_store(at, -h.unsafe_load(at))
            mark.unsafe_store(p, Int32(GF_FLIP))
        return
    var u = rec.unsafe_offset(GF_REC * p)
    var v = u.unsafe_offset(4)
    if standard:
        # T2 = [[f, g], [0, k]]: Jacobi's rotation of T2^T T2, then the larger column of T2 V gives U
        var f = t.unsafe_load(at)
        var g = t.unsafe_load(at + 1)
        var k = t.unsafe_load(at + n + 1)
        var cs = Float32(1.0)
        var sn = Float32(0.0)
        var cross = tf_mul(f, g)
        if cross != Float32(0.0):
            var gap = tf_fma(tf_sub(g, f), tf_add(g, f), tf_mul(k, k))
            var tau = tf_div(gap, tf_mul(Float32(2.0), cross))
            var tan = _signed(tf_div(Float32(1.0), tf_add(abs(tau), ge_hypot(Float32(1.0), tau))), tau)
            cs = tf_div(Float32(1.0), ge_hypot(Float32(1.0), tan))
            sn = tf_mul(tan, cs)
        v.unsafe_store(0, cs)
        v.unsafe_store(1, sn)
        v.unsafe_store(2, -sn)
        v.unsafe_store(3, cs)
        var x0 = tf_fma(-g, sn, tf_mul(f, cs))
        var y0 = -tf_mul(k, sn)
        var x1 = tf_fma(g, cs, tf_mul(f, sn))
        var y1 = tf_mul(k, cs)
        if ge_hypot(x0, y0) >= ge_hypot(x1, y1):
            _gf_frame(u, x0, y0)
        else:
            _gf_frame(u, y1, -x1)
        _gf_block(h, n, p, u, v)
        _gf_block(t, n, p, u, v)
        # the signs: T2's diagonal positive (a column of U negated with its row)
        for c in range(2):
            if t.unsafe_load(at + c * (n + 1)) < Float32(0.0):
                u.unsafe_store(c, -u.unsafe_load(c))
                u.unsafe_store(2 + c, -u.unsafe_load(2 + c))
                t.unsafe_store(at + c * (n + 1), -t.unsafe_load(at + c * (n + 1)))
                h.unsafe_store(at + c * n, -h.unsafe_load(at + c * n))
                h.unsafe_store(at + c * n + 1, -h.unsafe_load(at + c * n + 1))
        t.unsafe_store(at + 1, Float32(0.0))
        t.unsafe_store(at + n, Float32(0.0))
        mark.unsafe_store(p, Int32(GF_PAIR))
        return
    var m = gq_ratio(h, t, n, p, Float32(0.0))
    var half = tf_mul(Float32(0.5), tf_sub(m[0], m[3]))
    var disc = tf_fma(half, half, tf_mul(m[2], m[1]))
    if disc < Float32(0.0):
        return
    var lam = tf_add(m[3], tf_add(half, _signed(tf_sqrt(disc), half)))
    # the null vector of the larger row of H2 - lambda T2
    var a0 = tf_fma(-lam, t.unsafe_load(at), h.unsafe_load(at))
    var a1 = tf_fma(-lam, t.unsafe_load(at + 1), h.unsafe_load(at + 1))
    var b0 = h.unsafe_load(at + n)
    var b1 = tf_fma(-lam, t.unsafe_load(at + n + 1), h.unsafe_load(at + n + 1))
    if tf_add(abs(b0), abs(b1)) > tf_add(abs(a0), abs(a1)):
        a0 = b0
        a1 = b1
    _gf_frame(v, -a1, a0)
    var x = v.unsafe_load(0)
    var y = v.unsafe_load(2)
    var src = h if abs(lam) >= Float32(1.0) else t
    _gf_frame(u, tf_fma(src.unsafe_load(at + 1), y, tf_mul(src.unsafe_load(at), x)),
              tf_fma(src.unsafe_load(at + n + 1), y, tf_mul(src.unsafe_load(at + n), x)))
    _gf_block(h, n, p, u, v)
    _gf_block(t, n, p, u, v)
    h.unsafe_store(at + n, Float32(0.0))
    t.unsafe_store(at + n, Float32(0.0))
    mark.unsafe_store(p, Int32(GF_PAIR))


@always_inline
def gf_left_unit(u: Int, n: Int, h: F32Ptr, t: F32Ptr, q: F32Ptr, rec: F32Ptr, mark: I32Ptr):
    """Line u of the 2 n lines the left factors owe: column u of H and T, row u - n of Q."""
    var last = u - 1 if u < n else n
    for p in range(last):
        if mark.unsafe_load(p) != Int32(GF_PAIR):
            continue
        if u < n:
            _gf_two(h.unsafe_offset(p * n + u), n, rec.unsafe_offset(GF_REC * p))
            _gf_two(t.unsafe_offset(p * n + u), n, rec.unsafe_offset(GF_REC * p))
        else:
            _gf_two(q.unsafe_offset((u - n) * n + p), 1, rec.unsafe_offset(GF_REC * p))


@always_inline
def gf_right_unit(u: Int, n: Int, h: F32Ptr, t: F32Ptr, z: F32Ptr, rec: F32Ptr, mark: I32Ptr):
    """Line u of the 2 n lines the right factors owe: row u of H and T, row u - n of Z."""
    var first = u + 1 if u < n else 0
    for p in range(first, n):
        var kind = mark.unsafe_load(p)
        if kind == Int32(GF_PAIR):
            if u < n:
                _gf_two(h.unsafe_offset(u * n + p), 1, rec.unsafe_offset(GF_REC * p + 4))
                _gf_two(t.unsafe_offset(u * n + p), 1, rec.unsafe_offset(GF_REC * p + 4))
            else:
                _gf_two(z.unsafe_offset((u - n) * n + p), 1, rec.unsafe_offset(GF_REC * p + 4))
        elif kind == Int32(GF_FLIP):
            if u < n:
                h.unsafe_store(u * n + p, -h.unsafe_load(u * n + p))
                t.unsafe_store(u * n + p, -t.unsafe_load(u * n + p))
            else:
                z.unsafe_store((u - n) * n + p, -z.unsafe_load((u - n) * n + p))


# ---------------------------------------------------------------- the order


@always_inline
def gf_wanted(h: F32Ptr, t: F32Ptr, n: Int, k: Int, size: Int, sort: Int, shift: Int) -> Bool:
    """Whether the eigenvalue (or pair) x = 2^shift alpha / beta of the block at k meets SciPy's condition (scipy/linalg/
    _decomp_qz.py _lhp, _rhp, _iuc, _ouc): an infinite one is only outside the unit circle, an undefined one nowhere."""
    var size_of: Float32
    if size == 1:
        var x = h.unsafe_load(k * n + k)
        var y = t.unsafe_load(k * n + k)
        if x == Float32(0.0) and y == Float32(0.0):
            return False
        if y == Float32(0.0):
            return sort != SO_LHP and sort != SO_RHP and sort != SO_IUC
        if sort == SO_LHP or sort == SO_RHP:
            return x != Float32(0.0) and ((x < Float32(0.0)) != (y < Float32(0.0))) == (sort == SO_LHP)
        size_of = tf_div(abs(x), abs(y))
    else:
        var m = gq_ratio(h, t, n, k, Float32(0.0))
        var trace = tf_add(m[0], m[3])
        if sort == SO_LHP:
            return trace < Float32(0.0)
        if sort == SO_RHP:
            return trace > Float32(0.0)
        size_of = tf_sqrt(abs(tf_fma(-m[2], m[1], tf_mul(m[0], m[3]))))
    size_of = tf_ldexp(size_of, shift)
    return size_of < Float32(1.0) if sort == SO_IUC else size_of > Float32(1.0)


@always_inline
def gf_swap(h: F32Ptr, t: F32Ptr, n: Int, j: Int, n1: Int, n2: Int, ul: F32Ptr, ur: F32Ptr, ws: F32Ptr,
            order: I32Ptr) -> Bool:
    """The diagonal blocks at rows j (n1) and j + n1 (n2) of the pencil exchanged: the (n1 + n2)-square blocks of H and T,
    the left and the right factor; False, with the pencil as it was, when the swap is refused."""
    var s = n1 + n2
    var count = n1 * n2
    var a = ws
    var b = ws.unsafe_offset(16)
    var y = ws.unsafe_offset(32)
    var w = ws.unsafe_offset(40)
    var basis = ws.unsafe_offset(112)
    var most_a = Float32(0.0)
    var most_b = Float32(0.0)
    for r in range(s):
        for c in range(s):
            var x = h.unsafe_load((j + r) * n + j + c)
            var z = t.unsafe_load((j + r) * n + j + c)
            a.unsafe_store(4 * r + c, x)
            b.unsafe_store(4 * r + c, z)
            most_a = max(most_a, abs(x))
            most_b = max(most_b, abs(z))
    for i in range(18 * count):
        w.unsafe_store(i, Float32(0.0))
    for p in range(n1):
        for q in range(n2):
            var row = w.unsafe_offset(9 * (p * n2 + q))
            var twin = row.unsafe_offset(9 * count)
            for e in range(n1):
                row.unsafe_store(e * n2 + q, a.unsafe_load(4 * p + e))
                twin.unsafe_store(e * n2 + q, b.unsafe_load(4 * p + e))
            for c in range(n2):
                row.unsafe_store(count + p * n2 + c, -a.unsafe_load(4 * (n1 + c) + n1 + q))
                twin.unsafe_store(count + p * n2 + c, -b.unsafe_load(4 * (n1 + c) + n1 + q))
            row.unsafe_store(8, a.unsafe_load(4 * p + n1 + q))
            twin.unsafe_store(8, b.unsafe_load(4 * p + n1 + q))
    so_eliminate[9](w, 2 * count, order, y, max(tf_mul(GE_EPS, max(most_a, most_b)), GE_PIVOT_MIN))
    _so_basis(y, n1, n2, basis, ur)
    _so_basis(y.unsafe_offset(count), n1, n2, basis, ul)
    for r in range(s):
        so_line(a.unsafe_offset(4 * r), 1, s, ur)
        so_line(b.unsafe_offset(4 * r), 1, s, ur)
    for c in range(s):
        so_line(a.unsafe_offset(c), 4, s, ul)
        so_line(b.unsafe_offset(c), 4, s, ul)
    var left_a = Float32(0.0)
    var left_b = Float32(0.0)
    for r in range(n2, s):
        for c in range(n2):
            left_a = max(left_a, abs(a.unsafe_load(4 * r + c)))
            left_b = max(left_b, abs(b.unsafe_load(4 * r + c)))
            a.unsafe_store(4 * r + c, Float32(0.0))
            b.unsafe_store(4 * r + c, Float32(0.0))
    var accept = tf_mul(SO_ACCEPT, GE_EPS)
    if left_a > tf_mul(accept, most_a) or left_b > tf_mul(accept, most_b):
        return False
    for half in range(2):
        # a block of order 2: its T made triangular again by a rotation of its rows
        var p = 0 if half == 0 else n2
        if (n2 if half == 0 else n1) != 2:
            continue
        var x = b.unsafe_load(5 * p)
        var z = b.unsafe_load(5 * p + 4)
        var r = ge_hypot(x, z)
        if r == Float32(0.0):
            continue
        var cs = tf_div(x, r)
        var sn = tf_div(z, r)
        for c in range(p, s):
            ge_rot_line(a.unsafe_offset(4 * p + c), 4, cs, sn)
            ge_rot_line(b.unsafe_offset(4 * p + c), 4, cs, sn)
        for i in range(s):
            ge_rot_line(ul.unsafe_offset(4 * i + p), 1, cs, sn)
        b.unsafe_store(5 * p + 4, Float32(0.0))
    for r in range(s):
        for c in range(s):
            h.unsafe_store((j + r) * n + j + c, a.unsafe_load(4 * r + c))
            t.unsafe_store((j + r) * n + j + c, b.unsafe_load(4 * r + c))
    return True


@always_inline
def gf_advance(h: F32Ptr, t: F32Ptr, n: Int, sort: Int, shift: Int, st: I32Ptr, ws: F32Ptr):
    """One round of the order, by one thread: `so_advance` on a pencil (the next wanted block that is not in its place, or
    the one on its way, moved up past at most SO_SWAPS neighbours)."""
    st.unsafe_store(SO_COUNT, Int32(0))
    if st.unsafe_load(SO_DONE) != Int32(0):
        return
    var dest = Int(st.unsafe_load(SO_DEST))
    var cursor = Int(st.unsafe_load(SO_CURSOR))
    var at = Int(st.unsafe_load(SO_AT))
    var size = Int(st.unsafe_load(SO_SIZE))
    if at < 0:
        while cursor < n:
            size = so_block(h, n, cursor)
            if gf_wanted(h, t, n, cursor, size, sort, shift):
                if cursor != dest:
                    at = cursor
                    break
                dest += size
            cursor += size
        if at < 0:
            st.unsafe_store(SO_SDIM, Int32(dest))
            st.unsafe_store(SO_DONE, Int32(SO_FINISHED))
            return
    var window = at
    for _ in range(SO_SWAPS):
        if window == dest:
            break
        window -= 1
        if window > dest and h.unsafe_load(window * n + window - 1) != Float32(0.0):
            window -= 1
    var swaps = 0
    while swaps < SO_SWAPS and at != dest:
        var above = 1
        if at - 1 > dest and h.unsafe_load((at - 1) * n + at - 2) != Float32(0.0):
            above = 2
        var j = at - above
        var ul = ws.unsafe_offset(GF_SWAP * swaps)
        var ur = ul.unsafe_offset(16)
        if not gf_swap(h, t, n, j, above, size, ul, ur, ws.unsafe_offset(GF_SCRATCH), st.unsafe_offset(GF_ORDER)):
            st.unsafe_store(SO_DONE, Int32(SO_REFUSED))
            break
        for r in range(window, j):
            so_line(h.unsafe_offset(r * n + j), 1, above + size, ur)
            so_line(t.unsafe_offset(r * n + j), 1, above + size, ur)
        st.unsafe_store(SO_RECORDS + 2 * swaps, Int32(j))
        st.unsafe_store(SO_RECORDS + 2 * swaps + 1, Int32(above + size))
        swaps += 1
        at = j
    if at == dest:
        dest += size
        cursor += size
        at = -1
    st.unsafe_store(SO_DEST, Int32(dest))
    st.unsafe_store(SO_CURSOR, Int32(cursor))
    st.unsafe_store(SO_AT, Int32(at))
    st.unsafe_store(SO_SIZE, Int32(size))
    st.unsafe_store(SO_COUNT, Int32(swaps))
    st.unsafe_store(SO_WINDOW, Int32(window))


@always_inline
def gf_far_unit(u: Int, n: Int, h: F32Ptr, t: F32Ptr, q: F32Ptr, z: F32Ptr, st: I32Ptr, ws: F32Ptr):
    """Line u of the 4 n lines a round's swaps still owe: column u of H and T (right of each swap), row u - n of H and T
    (above the window), row u - 2 n of Q, row u - 3 n of Z."""
    var swaps = Int(st.unsafe_load(SO_COUNT))
    if swaps == 0:
        return
    if u >= n and u < 2 * n and u - n >= Int(st.unsafe_load(SO_WINDOW)):
        return
    for k in range(swaps):
        var j = Int(st.unsafe_load(SO_RECORDS + 2 * k))
        var s = Int(st.unsafe_load(SO_RECORDS + 2 * k + 1))
        var ul = ws.unsafe_offset(GF_SWAP * k)
        if u < n:
            if u >= j + s:
                so_line(h.unsafe_offset(j * n + u), n, s, ul)
                so_line(t.unsafe_offset(j * n + u), n, s, ul)
        elif u < 2 * n:
            so_line(h.unsafe_offset((u - n) * n + j), 1, s, ul.unsafe_offset(16))
            so_line(t.unsafe_offset((u - n) * n + j), 1, s, ul.unsafe_offset(16))
        elif u < 3 * n:
            so_line(q.unsafe_offset((u - 2 * n) * n + j), 1, s, ul)
        else:
            so_line(z.unsafe_offset((u - 3 * n) * n + j), 1, s, ul.unsafe_offset(16))


# ---------------------------------------------------------------- the complex form and the eigenvalues


@always_inline
def gf_unitary_unit(i: Int, n: Int, h: F32Ptr, t: F32Ptr, w: F32Ptr, val: F32Ptr):
    """Column i of the two unitary factors of the standard form, 8 words at w: the left one's entry at row i and at its
    block's other row, then the right one's (re, im each); and (re alpha, im alpha, beta) at val + 3 i."""
    var other = so_partner(h, n, i)
    var at = i * n + i
    if other < 0:
        for k in range(8):
            w.unsafe_store(k, Float32(1.0) if k == 0 or k == 4 else Float32(0.0))
        val.unsafe_store(3 * i, h.unsafe_load(at))
        val.unsafe_store(3 * i + 1, Float32(0.0))
        val.unsafe_store(3 * i + 2, t.unsafe_load(at))
        return
    var p = min(i, other)
    at = p * n + p
    var b0 = t.unsafe_load(at)
    var b1 = t.unsafe_load(at + n + 1)
    var m = gq_ratio(h, t, n, p, Float32(0.0))
    var half = tf_mul(Float32(0.5), tf_sub(m[0], m[3]))
    var re = tf_mul(Float32(0.5), tf_add(m[0], m[3]))
    var im = tf_sqrt(abs(tf_fma(half, half, tf_mul(m[2], m[1]))))
    # (H2 - lambda T2) x = 0 from its larger row; T2 = diag(b0, b1)
    var c0 = CF(tf_fma(-re, b0, h.unsafe_load(at)), -tf_mul(im, b0))
    var c1 = CF(h.unsafe_load(at + 1), Float32(0.0))
    var d0 = CF(h.unsafe_load(at + n), Float32(0.0))
    var d1 = CF(tf_fma(-re, b1, h.unsafe_load(at + n + 1)), -tf_mul(im, b1))
    if max(abs(d0[0]), ge_hypot(d1[0], d1[1])) > max(ge_hypot(c0[0], c0[1]), abs(c1[0])):
        c0 = d0
        c1 = d1
    var r = ge_hypot(ge_hypot(c0[0], c0[1]), ge_hypot(c1[0], c1[1]))
    var x0 = CF(tf_div(-c1[0], r), tf_div(-c1[1], r))
    var x1 = CF(tf_div(c0[0], r), tf_div(c0[1], r))
    # u = T2 x over its length; the second columns are (-conj x1, conj x0) and (-conj u1, conj u0)
    var y0 = CF(tf_mul(b0, x0[0]), tf_mul(b0, x0[1]))
    var y1 = CF(tf_mul(b1, x1[0]), tf_mul(b1, x1[1]))
    var beta = ge_hypot(ge_hypot(y0[0], y0[1]), ge_hypot(y1[0], y1[1]))
    var u0 = CF(tf_div(y0[0], beta), tf_div(y0[1], beta))
    var u1 = CF(tf_div(y1[0], beta), tf_div(y1[1], beta))
    if i == p:
        _gf_put(w, u0, u1, x0, x1)
        val.unsafe_store(3 * i, tf_mul(re, beta))
        val.unsafe_store(3 * i + 1, tf_mul(im, beta))
        val.unsafe_store(3 * i + 2, beta)
    else:
        # (this column's own row is the block's second)
        _gf_put(w, CF(u0[0], -u0[1]), CF(-u1[0], u1[1]), CF(x0[0], -x0[1]), CF(-x1[0], x1[1]))
        var second = tf_div(tf_mul(b0, b1), beta)
        val.unsafe_store(3 * i, tf_mul(re, second))
        val.unsafe_store(3 * i + 1, -tf_mul(im, second))
        val.unsafe_store(3 * i + 2, second)


@always_inline
def _gf_put(w: F32Ptr, u: CF, u2: CF, v: CF, v2: CF):
    w.unsafe_store(0, u[0])
    w.unsafe_store(1, u[1])
    w.unsafe_store(2, u2[0])
    w.unsafe_store(3, u2[1])
    w.unsafe_store(4, v[0])
    w.unsafe_store(5, v[1])
    w.unsafe_store(6, v2[0])
    w.unsafe_store(7, v2[1])


@always_inline
def _gf_right(row: F32Ptr, c: Int, other: Int, w: F32Ptr) -> CF:
    """Word c of a real row times the unitary whose column c is at w."""
    var a = row.unsafe_load(c)
    if other < 0:
        return CF(tf_mul(a, w.unsafe_load(0)), Float32(0.0))
    var b = row.unsafe_load(other)
    return CF(tf_fma(b, w.unsafe_load(2), tf_mul(a, w.unsafe_load(0))),
              tf_fma(b, w.unsafe_load(3), tf_mul(a, w.unsafe_load(1))))


@always_inline
def gf_complex_cell(x: F32Ptr, h: F32Ptr, n: Int, r: Int, c: Int, w: F32Ptr) -> CF:
    """Entry (r, c), r < c, of U^H X V for X = H or T; w: every column's 8 words."""
    var beside = so_partner(h, n, c)
    var above = so_partner(h, n, r)
    var v = w.unsafe_offset(8 * c + 4)
    var u = w.unsafe_offset(8 * r)
    var s = _ge_mulsub(CF(Float32(0.0), Float32(0.0)), CF(-u.unsafe_load(0), u.unsafe_load(1)),
                       _gf_right(x.unsafe_offset(r * n), c, beside, v))
    if above >= 0:
        s = _ge_mulsub(s, CF(-u.unsafe_load(2), u.unsafe_load(3)), _gf_right(x.unsafe_offset(above * n), c, beside, v))
    return s


@always_inline
def gf_form_unit(k: Int, n: Int, h: F32Ptr, t: F32Ptr, w: F32Ptr, val: F32Ptr, ea: Int, eb: Int, s: F32Ptr, p: F32Ptr):
    """Word k of the complex triangular pair, the scales 2^ea and 2^eb undone."""
    var r = k // n
    var c = k - r * n
    var a = CF(Float32(0.0), Float32(0.0))
    var b = CF(Float32(0.0), Float32(0.0))
    if r == c:
        a = CF(val.unsafe_load(3 * r), val.unsafe_load(3 * r + 1))
        b = CF(val.unsafe_load(3 * r + 2), Float32(0.0))
    elif r < c:
        a = gf_complex_cell(h, h, n, r, c, w)
        b = gf_complex_cell(t, h, n, r, c, w)
    s.unsafe_store(2 * k, tf_ldexp(a[0], -ea))
    s.unsafe_store(2 * k + 1, tf_ldexp(a[1], -ea))
    p.unsafe_store(2 * k, tf_ldexp(b[0], -eb))
    p.unsafe_store(2 * k + 1, tf_ldexp(b[1], -eb))


@always_inline
def gf_factor_unit(k: Int, n: Int, h: F32Ptr, q: F32Ptr, z: F32Ptr, w: F32Ptr, qc: F32Ptr, zc: F32Ptr):
    """Word k of the complex Q and of the complex Z."""
    var r = k // n
    var c = k - r * n
    var beside = so_partner(h, n, c)
    var a = _gf_right(q.unsafe_offset(r * n), c, beside, w.unsafe_offset(8 * c))
    var b = _gf_right(z.unsafe_offset(r * n), c, beside, w.unsafe_offset(8 * c + 4))
    qc.unsafe_store(2 * k, a[0])
    qc.unsafe_store(2 * k + 1, a[1])
    zc.unsafe_store(2 * k, b[0])
    zc.unsafe_store(2 * k + 1, b[1])
