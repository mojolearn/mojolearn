# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHAT linalg.schur DOES AFTER THE QR ITERATION (audit w729a, 2026-12-23), on the real Schur form T = Z^T A Z that
decomposition/eig_general_cells.mojo made, float32, one matrix at a time, the same functions on the host's cores and on
the GPU (run by decomposition/eig_general_run.mojo):

  order    (sort) the diagonal blocks whose eigenvalue meets the condition moved to the top in their order, each by
           swaps with the block above it (LAPACK trsen / trexc / laexc, the direct swap): for neighbours T11 (n1) and
           T22 (n2) the solution X of T11 X - X T22 = T12 gives the invariant subspace [-X; I] of T22, an orthogonal U
           with that subspace in its first n2 columns turns the pair around, and each 2 x 2 block is standardised again
           (`ge_standardize`). A swap that leaves more than SO_ACCEPT eps of the block below the diagonal is refused.
  complex  (output='complex') each 2 x 2 block [[a, b], [c, a]] made upper triangular by the unitary [[p, i s q],
           [i s q, p]], p^2 = |b| / (|b| + |c|), q^2 = |c| / (|b| + |c|), s the sign of b: its eigenvalues a + i w, a -
           i w (w = sqrt|b| sqrt|c|) and b + c above them. The blocks are independent, so every word of the answer is
           a function of at most four words of T, or two of Z: one unit per word.

THE ORDER IN ROUNDS. A round moves one block up past at most SO_SWAPS neighbours: the lead (`so_advance`, one thread or
task) makes the swaps' U on the rows and columns the chain itself reads (the window: the rows from the highest one the
round reaches to the swap), then every other line takes the round's U in order (`so_far_unit`): the columns right of
each swap, the rows above the window, the rows of Z, each a line of its own. The number of steps, their order and every
decision follow from T alone. No launch, no allocation and no state in this file."""
from x_decomp.cells import F32Ptr, I32Ptr
from x_decomp.eigh_tridiag_cells import (
    tf_add, tf_sub, tf_mul, tf_fma, tf_div, tf_sqrt, tf_ldexp, td_pow2_exponent, _td_house,
)
from decomposition.eig_general_cells import CF, GE_EPS, GE_PIVOT_MIN, ge_hypot, ge_rot_line, ge_standardize

#: sort's codes
comptime SO_NONE = 0
comptime SO_LHP = 1
comptime SO_RHP = 2
comptime SO_IUC = 3
comptime SO_OUC = 4
#: the conditions of a Krylov-Schur restart (sparse.linalg.eigs, lane w740; not schur's): the eigenvalue's key (kind 0 its
#: magnitude, 1 its real part, 2 the magnitude of its imaginary part) above (even) or below (odd) a level the caller
#: gives, at SO_KEYED + 2 kind + (0 or 1)
comptime SO_KEYED = 5

#: swaps of one round: the lead's window is at most 2 SO_SWAPS + 2 rows. A cost choice that changes no word (a line takes
#: a chain's U in the chain's order wherever a round ends); the measurement owed: docs/plans/OPEN_WORK_0.9.2.md G
comptime SO_SWAPS = 16
#: float32 words of one problem: a round's U (4 x 4 each), then the swap's scratch (the block, a product, the linear
#: system 4 x 5, the basis 4 x 2, a standardisation's eigenvalues and rotation)
comptime SO_SCRATCH = 16 * SO_SWAPS
comptime SO_WORK = SO_SCRATCH + 16 + 16 + 20 + 8 + 10

#: int32 state of one problem: the row the next wanted block goes to, the row the search for it starts at, the moving
#: block's row (-1: none) and size, the round's swaps, its window's first row, done (0 no, 1 yes, 2 a swap refused, 3
#: the eigenvalues moved across the condition), the wanted eigenvalues' number; then (row, size) of every swap, then the
#: linear system's column order.
comptime SO_DEST = 0
comptime SO_CURSOR = 1
comptime SO_AT = 2
comptime SO_SIZE = 3
comptime SO_COUNT = 4
comptime SO_WINDOW = 5
comptime SO_DONE = 6
comptime SO_SDIM = 7
comptime SO_RECORDS = 8
comptime SO_ORDER = SO_RECORDS + 2 * SO_SWAPS
comptime SO_STATE = SO_ORDER + 4

comptime SO_FINISHED = 1
comptime SO_REFUSED = 2
comptime SO_CROSSED = 3

#: what a swap may leave below the diagonal, in units of eps times the block's largest entry (LAPACK laexc allows 10
#: with its rotations; the explicit 4 x 4 products here round a few times more). Not a cost choice: it decides which swaps
#: are refused, by the one body every column runs, so the columns refuse the same ones. A larger value accepts a less
#: exact order, a smaller one refuses more; the measurement owed: docs/plans/OPEN_WORK_0.9.2.md G
comptime SO_ACCEPT = Float32(32.0)


@always_inline
def so_block(t: F32Ptr, n: Int, k: Int) -> Int:
    """The size of the diagonal block that starts at row k."""
    if k + 1 < n and t.unsafe_load((k + 1) * n + k) != Float32(0.0):
        return 2
    return 1


@always_inline
def so_key(t: F32Ptr, n: Int, k: Int, size: Int, kind: Int) -> Float32:
    """The key of kind `kind` (SO_KEYED) of the eigenvalue, or pair, of the block at k."""
    var re = t.unsafe_load(k * n + k)
    if kind == 1:
        return re
    var im = Float32(0.0)
    if size == 2:
        im = tf_mul(tf_sqrt(abs(t.unsafe_load(k * n + k + 1))), tf_sqrt(abs(t.unsafe_load((k + 1) * n + k))))
    return im if kind == 2 else ge_hypot(re, im)


@always_inline
def so_wanted(t: F32Ptr, n: Int, k: Int, size: Int, sort: Int, ex: Int, level: Float32) -> Bool:
    """Whether the eigenvalue (or pair) of the block at k meets the condition; T holds A times 2^ex. `level` is read by
    the SO_KEYED conditions only (their T is not scaled: ex 0)."""
    var re = t.unsafe_load(k * n + k)
    if sort == SO_LHP:
        return re < Float32(0.0)
    if sort == SO_RHP:
        return re >= Float32(0.0)
    if sort >= SO_KEYED:
        var key = so_key(t, n, k, size, (sort - SO_KEYED) // 2)
        return key > level if (sort - SO_KEYED) % 2 == 0 else key < level
    var size_of = abs(re)
    if size == 2:
        var b = abs(t.unsafe_load(k * n + k + 1))
        var c = abs(t.unsafe_load((k + 1) * n + k))
        size_of = ge_hypot(re, tf_mul(tf_sqrt(b), tf_sqrt(c)))
    var inside = tf_ldexp(size_of, -ex) <= Float32(1.0)
    return inside if sort == SO_IUC else not inside


@always_inline
def so_line(x: F32Ptr, stride: Int, s: Int, u: F32Ptr):
    """(x_0 .. x_{s-1}) U for a line of s words `stride` apart, each a fold over the words ascending."""
    var v0 = x.unsafe_load(0)
    var v1 = x.unsafe_load(stride)
    var v2 = Float32(0.0)
    var v3 = Float32(0.0)
    if s > 2:
        v2 = x.unsafe_load(2 * stride)
    if s > 3:
        v3 = x.unsafe_load(3 * stride)
    for i in range(s):
        var a = tf_fma(v1, u.unsafe_load(4 + i), tf_mul(v0, u.unsafe_load(i)))
        if s > 2:
            a = tf_fma(v2, u.unsafe_load(8 + i), a)
        if s > 3:
            a = tf_fma(v3, u.unsafe_load(12 + i), a)
        x.unsafe_store(i * stride, a)


@always_inline
def _so_solve(b: F32Ptr, n1: Int, n2: Int, w: F32Ptr, order: I32Ptr, y: F32Ptr, smin: Float32):
    """X (n1 x n2, row major, at y) with T11 X - X T22 = T12 for the block b (4 words a row): the n1 n2 equations by
    elimination with complete pivoting, the first largest entry in row order, a pivot below smin raised to it (LAPACK
    lasy2)."""
    var count = n1 * n2
    for i in range(count * 5):
        w.unsafe_store(i, Float32(0.0))
    for p in range(n1):
        for q in range(n2):
            var row = w.unsafe_offset(5 * (p * n2 + q))
            for a in range(n1):
                var at = a * n2 + q
                row.unsafe_store(at, tf_add(row.unsafe_load(at), b.unsafe_load(4 * p + a)))
            for c in range(n2):
                var at = p * n2 + c
                row.unsafe_store(at, tf_sub(row.unsafe_load(at), b.unsafe_load(4 * (n1 + c) + n1 + q)))
            row.unsafe_store(4, b.unsafe_load(4 * p + n1 + q))
    so_eliminate[5](w, count, order, y, smin)


@always_inline
def so_eliminate[W: Int](w: F32Ptr, count: Int, order: I32Ptr, y: F32Ptr, smin: Float32):
    """The `count` equations at w, W words each with the right-hand side last, solved into y by elimination with complete
    pivoting: the first largest entry in row order, a pivot below smin raised to it. order: `count` words for the
    columns' order. (`_so_solve`'s, and the swap of two blocks of a pencil: decomposition/qz_form_cells.mojo.)"""
    for i in range(count):
        order.unsafe_store(i, Int32(i))
    for c in range(count):
        var best = Float32(-1.0)
        var pr = c
        var pc = c
        for i in range(c, count):
            for j in range(c, count):
                var v = abs(w.unsafe_load(W * i + j))
                if v > best:
                    best = v
                    pr = i
                    pc = j
        if pr != c:
            for j in range(W):
                var held = w.unsafe_load(W * c + j)
                w.unsafe_store(W * c + j, w.unsafe_load(W * pr + j))
                w.unsafe_store(W * pr + j, held)
        if pc != c:
            for i in range(count):
                var held = w.unsafe_load(W * i + c)
                w.unsafe_store(W * i + c, w.unsafe_load(W * i + pc))
                w.unsafe_store(W * i + pc, held)
            var name = order.unsafe_load(c)
            order.unsafe_store(c, order.unsafe_load(pc))
            order.unsafe_store(pc, name)
        if best < smin:
            w.unsafe_store(W * c + c, smin)
        var pivot = w.unsafe_load(W * c + c)
        for i in range(c + 1, count):
            var f = tf_div(w.unsafe_load(W * i + c), pivot)
            for j in range(c + 1, count):
                w.unsafe_store(W * i + j, tf_fma(-f, w.unsafe_load(W * c + j), w.unsafe_load(W * i + j)))
            w.unsafe_store(W * i + W - 1, tf_fma(-f, w.unsafe_load(W * c + W - 1), w.unsafe_load(W * i + W - 1)))
    for back in range(count):
        var c = count - 1 - back
        var v = w.unsafe_load(W * c + W - 1)
        for j in range(c + 1, count):
            v = tf_fma(-w.unsafe_load(W * c + j), w.unsafe_load(W * j + W - 1), v)
        w.unsafe_store(W * c + W - 1, tf_div(v, w.unsafe_load(W * c + c)))
    for c in range(count):
        y.unsafe_store(Int(order.unsafe_load(c)), w.unsafe_load(W * c + W - 1))


@always_inline
def _so_basis(y: F32Ptr, n1: Int, n2: Int, v: F32Ptr, u: F32Ptr):
    """U (4 words a row): the product of the n2 reflectors that make [-X; I] upper triangular, so its first n2 columns
    span that matrix's range. v: the (n1 + n2) x n2 matrix, 2 words a row."""
    var s = n1 + n2
    for i in range(s):
        for j in range(n2):
            var x = Float32(1.0) if i - n1 == j else Float32(0.0)
            if i < n1:
                x = -y.unsafe_load(i * n2 + j)
            v.unsafe_store(2 * i + j, x)
        for j in range(s):
            u.unsafe_store(4 * i + j, Float32(1.0) if i == j else Float32(0.0))
    for q in range(n2):
        # the column scaled by a power of two: X can be as large as 1 / eps to a small power
        var top = Float32(0.0)
        for i in range(q, s):
            top = max(top, abs(v.unsafe_load(2 * i + q)))
        var e = td_pow2_exponent(top)
        var xn2 = Float32(0.0)
        for i in range(q, s):
            var x = tf_ldexp(v.unsafe_load(2 * i + q), e)
            v.unsafe_store(2 * i + q, x)
            if i > q:
                xn2 = tf_fma(x, x, xn2)
        var made = _td_house(v.unsafe_load(2 * q + q), xn2)
        if made[1] == Float32(0.0):
            continue
        # column q now holds the reflector: 1, then the scaled tail
        v.unsafe_store(2 * q + q, Float32(1.0))
        for i in range(q + 1, s):
            v.unsafe_store(2 * i + q, tf_mul(v.unsafe_load(2 * i + q), made[2]))
        if q + 1 < n2:
            var f = Float32(0.0)
            for i in range(q, s):
                f = tf_fma(v.unsafe_load(2 * i + q), v.unsafe_load(2 * i + q + 1), f)
            f = tf_mul(made[1], f)
            for i in range(q, s):
                v.unsafe_store(2 * i + q + 1, tf_fma(-v.unsafe_load(2 * i + q), f, v.unsafe_load(2 * i + q + 1)))
        for r in range(s):
            var f = Float32(0.0)
            for i in range(q, s):
                f = tf_fma(v.unsafe_load(2 * i + q), u.unsafe_load(4 * r + i), f)
            f = tf_mul(made[1], f)
            for i in range(q, s):
                u.unsafe_store(4 * r + i, tf_fma(-v.unsafe_load(2 * i + q), f, u.unsafe_load(4 * r + i)))


@always_inline
def so_swap(t: F32Ptr, n: Int, j: Int, n1: Int, n2: Int, u: F32Ptr, ws: F32Ptr, order: I32Ptr) -> Bool:
    """The diagonal blocks at rows j (n1) and j + n1 (n2) of T exchanged: the (n1 + n2)-square block of T and U; False,
    with T as it was, when the swap is refused. The lines outside the block are the caller's."""
    var s = n1 + n2
    if s == 2:
        # LAPACK's rotation: (T12, T22 - T11) is T22's eigenvector
        var t11 = t.unsafe_load(j * n + j)
        var t22 = t.unsafe_load((j + 1) * n + j + 1)
        var f = t.unsafe_load(j * n + j + 1)
        var g = tf_sub(t22, t11)
        var cs = Float32(1.0)
        var sn = Float32(0.0)
        if g != Float32(0.0):
            var r = ge_hypot(f, g)
            cs = tf_div(f, r)
            sn = tf_div(g, r)
        u.unsafe_store(0, cs)
        u.unsafe_store(1, -sn)
        u.unsafe_store(4, sn)
        u.unsafe_store(5, cs)
        t.unsafe_store(j * n + j, t22)
        t.unsafe_store((j + 1) * n + j + 1, t11)
        return True
    var b = ws
    var c = ws.unsafe_offset(16)
    var w = ws.unsafe_offset(32)
    var v = ws.unsafe_offset(52)
    var ends = ws.unsafe_offset(60)
    var most = Float32(0.0)
    for r in range(s):
        for q in range(s):
            var x = t.unsafe_load((j + r) * n + j + q)
            b.unsafe_store(4 * r + q, x)
            most = max(most, abs(x))
    _so_solve(b, n1, n2, w, order, c, max(tf_mul(GE_EPS, most), GE_PIVOT_MIN))
    _so_basis(c, n1, n2, v, u)
    # U^T b U
    for r in range(s):
        so_line(b.unsafe_offset(4 * r), 1, s, u)
    for q in range(s):
        so_line(b.unsafe_offset(q), 4, s, u)
    var left = Float32(0.0)
    for r in range(n2, s):
        for q in range(n2):
            left = max(left, abs(b.unsafe_load(4 * r + q)))
            b.unsafe_store(4 * r + q, Float32(0.0))
    if left > tf_mul(tf_mul(SO_ACCEPT, GE_EPS), most):
        return False
    for half in range(2):
        var p = 0 if half == 0 else n2
        if (n2 if half == 0 else n1) != 2:
            continue
        # (the eigenvalues go to words p, p + 1 of two scratch rows of 4)
        _ = ge_standardize(b, 4, p, ends, ends.unsafe_offset(4), ends.unsafe_offset(8))
        var cs = ends.unsafe_load(8)
        var sn = ends.unsafe_load(9)
        for q in range(p + 2, s):
            ge_rot_line(b.unsafe_offset(4 * p + q), 4, cs, sn)
        for r in range(p):
            ge_rot_line(b.unsafe_offset(4 * r + p), 1, cs, sn)
        for r in range(s):
            ge_rot_line(u.unsafe_offset(4 * r + p), 1, cs, sn)
    for r in range(s):
        for q in range(s):
            t.unsafe_store((j + r) * n + j + q, b.unsafe_load(4 * r + q))
    return True


@always_inline
def _so_count(t: F32Ptr, n: Int, sort: Int, ex: Int, level: Float32, st: I32Ptr):
    """The order done: the wanted eigenvalues counted on the final T, and whether they still lead it (rounding can move
    an eigenvalue across the condition: LAPACK gees)."""
    var k = 0
    var found = 0
    var last = True
    var crossed = False
    while k < n:
        var size = so_block(t, n, k)
        var now = so_wanted(t, n, k, size, sort, ex, level)
        if now:
            found += size
            if not last:
                crossed = True
        last = now
        k += size
    st.unsafe_store(SO_SDIM, Int32(found))
    st.unsafe_store(SO_DONE, Int32(SO_CROSSED if crossed else SO_FINISHED))


@always_inline
def so_advance(t: F32Ptr, n: Int, sort: Int, ex: Int, level: Float32, st: I32Ptr, ws: F32Ptr):
    """One round, by one thread (module note): the next wanted block that is not in its place, or the one on its way,
    moved up past at most SO_SWAPS neighbours."""
    st.unsafe_store(SO_COUNT, Int32(0))
    if st.unsafe_load(SO_DONE) != Int32(0):
        return
    var dest = Int(st.unsafe_load(SO_DEST))
    var cursor = Int(st.unsafe_load(SO_CURSOR))
    var at = Int(st.unsafe_load(SO_AT))
    var size = Int(st.unsafe_load(SO_SIZE))
    if at < 0:
        while cursor < n:
            size = so_block(t, n, cursor)
            if so_wanted(t, n, cursor, size, sort, ex, level):
                if cursor != dest:
                    at = cursor
                    break
                dest += size
            cursor += size
        if at < 0:
            _so_count(t, n, sort, ex, level, st)
            return
    # the highest row this round reaches (the blocks above are not changed before the chain gets to them)
    var window = at
    for _ in range(SO_SWAPS):
        if window == dest:
            break
        window -= 1
        if window > dest and t.unsafe_load(window * n + window - 1) != Float32(0.0):
            window -= 1
    var swaps = 0
    while swaps < SO_SWAPS and at != dest:
        var above = 1
        if at - 1 > dest and t.unsafe_load((at - 1) * n + at - 2) != Float32(0.0):
            above = 2
        var j = at - above
        var u = ws.unsafe_offset(16 * swaps)
        if not so_swap(t, n, j, above, size, u, ws.unsafe_offset(SO_SCRATCH), st.unsafe_offset(SO_ORDER)):
            st.unsafe_store(SO_DONE, Int32(SO_REFUSED))
            break
        for r in range(window, j):
            so_line(t.unsafe_offset(r * n + j), 1, above + size, u)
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
def so_far_unit(t: Int, n: Int, h: F32Ptr, z: F32Ptr, st: I32Ptr, ws: F32Ptr):
    """Line t of the 3 n lines a round's swaps still owe: column t of T (right of each swap), row t - n (above the
    window), row t - 2 n of Z."""
    var swaps = Int(st.unsafe_load(SO_COUNT))
    if swaps == 0:
        return
    var x = h.unsafe_offset(t)
    var stride = n
    if t >= n:
        stride = 1
        if t < 2 * n:
            if t - n >= Int(st.unsafe_load(SO_WINDOW)):
                return
            x = h.unsafe_offset((t - n) * n)
        else:
            x = z.unsafe_offset((t - 2 * n) * n)
    for q in range(swaps):
        var j = Int(st.unsafe_load(SO_RECORDS + 2 * q))
        var s = Int(st.unsafe_load(SO_RECORDS + 2 * q + 1))
        if t >= n or t >= j + s:
            so_line(x.unsafe_offset(j * stride), stride, s, ws.unsafe_offset(16 * q))


# ---------------------------------------------------------------- the complex form


@always_inline
def so_partner(t: F32Ptr, n: Int, i: Int) -> Int:
    """The other index of i's 2 x 2 block, or -1 for a 1 x 1 block."""
    if i + 1 < n and t.unsafe_load((i + 1) * n + i) != Float32(0.0):
        return i + 1
    if i > 0 and t.unsafe_load(i * n + i - 1) != Float32(0.0):
        return i - 1
    return -1


@always_inline
def so_unitary_unit(t: F32Ptr, n: Int, i: Int, p: F32Ptr, q: F32Ptr):
    """Column i of the unitary (module note): p at row i, i q at its partner's row."""
    var other = so_partner(t, n, i)
    if other < 0:
        p.unsafe_store(i, Float32(1.0))
        q.unsafe_store(i, Float32(0.0))
        return
    var at = min(i, other)
    var b = t.unsafe_load(at * n + at + 1)
    var c = abs(t.unsafe_load((at + 1) * n + at))
    var sum = tf_add(abs(b), c)
    p.unsafe_store(i, tf_sqrt(tf_div(abs(b), sum)))
    var w = tf_sqrt(tf_div(c, sum))
    q.unsafe_store(i, -w if b < Float32(0.0) else w)


@always_inline
def _so_right(row: F32Ptr, c: Int, other: Int, p: F32Ptr, q: F32Ptr) -> CF:
    """Word c of a real row times the unitary."""
    if other < 0:
        return CF(row.unsafe_load(c), Float32(0.0))
    return CF(tf_mul(row.unsafe_load(c), p.unsafe_load(c)), tf_mul(row.unsafe_load(other), q.unsafe_load(c)))


@always_inline
def so_complex_cell(t: F32Ptr, n: Int, r: Int, c: Int, above: Int, beside: Int, p: F32Ptr, q: F32Ptr, ex: Int) -> CF:
    """Entry (r, c) of the complex T, the scale 2^ex undone; above and beside: the partners of r and of c
    (`so_partner`, which the caller reads once for a row and once for the two answers of a column)."""
    if r > c:
        return CF(Float32(0.0), Float32(0.0))
    var a: CF
    if above == c:
        # above the diagonal of a block
        a = CF(tf_add(t.unsafe_load(r * n + c), t.unsafe_load(c * n + r)), Float32(0.0))
    elif r == c:
        a = CF(t.unsafe_load(r * n + r), Float32(0.0))
        if above >= 0:
            var w = tf_mul(tf_sqrt(abs(t.unsafe_load(r * n + above))), tf_sqrt(abs(t.unsafe_load(above * n + r))))
            a = CF(a[0], w if r < above else -w)
    else:
        a = _so_right(t.unsafe_offset(r * n), c, beside, p, q)
        if above >= 0:
            # conj(i q) = -i q at the partner's row
            var b = _so_right(t.unsafe_offset(above * n), c, beside, p, q)
            var pr = p.unsafe_load(r)
            var qr = q.unsafe_load(r)
            a = CF(tf_fma(pr, a[0], tf_mul(qr, b[1])), tf_fma(pr, a[1], -tf_mul(qr, b[0])))
    return CF(tf_ldexp(a[0], -ex), tf_ldexp(a[1], -ex))


@always_inline
def so_complex_z(z: F32Ptr, n: Int, r: Int, c: Int, beside: Int, p: F32Ptr, q: F32Ptr) -> CF:
    """Entry (r, c) of the complex Z; beside: c's partner."""
    return _so_right(z.unsafe_offset(r * n), c, beside, p, q)
