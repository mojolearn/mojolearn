# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE HYPERVOLUME of n points in M objectives: the measure of what lies between them and the reference point r, each to be made small.

THE FACE of point i in objective k is the (M - 1)-dimensional volume, in the other objectives, that i has beyond the points standing before it in
k (a smaller number, or the same one and an earlier place). The dominated region at height z of objective k is the union of the boxes of the
points whose number is at most z, so
    HV = sum_i (r_k - p_ik) face_ik        for any one k,
and as a face does not read the numbers of k but for their order,
    d HV / d p_ik = -face_ik,              d HV / d r_k = sum_i face_ik.
In two objectives a face is a length: with the front ascending in the first, d HV / d x_i = -(y_(i-1) - y_i) and d HV / d y_i = -(x_(i+1) - x_i),
r standing at either end. Where two points share a number the gradient is that of the order above, one of the two sided ones. This is the
exclusive volume of L. While, L. Bradstreet and L. Barone (WFG, 2012), sliced in the objective k: a face is the point's own box less the volume of the
points before it, each limited to that box, which is a volume of one objective less; the limited points that another of them dominates are left
out.

THE ARRANGEMENT OF k is the points ascending in the first of the other objectives, each row that one, then the others, last k, cut at r. Limiting
keeps the order, so an area is one walk over the rows and no unit sorts. Every face is a unit of its own. n faces take n^2 steps in two and
three objectives. From four on a unit holds M - 3 lists of points in words of its own, and every objective more is a list for each row of the one
before: at the worst n (n / 2)^(M - 3) steps a face, which the entry holds to MOO_FACE_STEPS.

No allocation, no state. `scr`: the unit's own words."""
from core.d64_words import D64, D64_ONE, D64_ZERO, deq, dfma, dgt, dle, dlt, dmax, dmin, dmul, dneg, dsub
from optimize.quad_words import QuadArgs
from optimize.word_column import WordP


@always_inline
def moo_axis(e: Int, k: Int, m: Int) -> Int:
    """The objective in column e of the arrangement of k."""
    if e == m - 1:
        return k
    return e if e < k else e + 1


@always_inline
def moo_face_slots(n: Int, m: Int) -> Int:
    """The words of a face's own: its lists, and three words each."""
    return (m - 3) * (n * (m - 1) + 3) if m > 3 else 0


#: the most steps of one face that a call is taken with
comptime MOO_FACE_STEPS = 1 << 32


@always_inline
def moo_face_work(n: Int, m: Int) -> Int:
    """About the steps of a face, 8 n (n / 2)^(M - 3) from three objectives on, or MOO_FACE_STEPS + 1 where there are more: it sizes the host's tasks,
    and the entry refuses what passes it."""
    var work = 8 * n
    var each = max(n // 2, 1)
    for _ in range(3, m):  # small-loop(the objectives past the third)
        if work > MOO_FACE_STEPS // each:
            return MOO_FACE_STEPS + 1
        work *= each
    return work


@always_inline
def _before(a: WordP, stride: Int, j: Int, t: Int, key: Int) -> Bool:
    """Row j stands before row t in column `key`."""
    var u = a[unsafe_offset=j * stride + key]
    var v = a[unsafe_offset=t * stride + key]
    return dlt(u, v) or (j < t and deq(u, v))


@always_inline
def _length(a: WordP, n: Int, t: Int, r: WordP) -> D64:
    """M = 2: what row t has of column 0 beyond the rows before it in column 1: up to the first of them, which is the least."""
    var x = a[unsafe_offset=2 * t]
    for j in range(n):  # the rows, ascending
        if j != t and _before(a, 2, j, t, 1):
            return dmax(dsub(a[unsafe_offset=2 * j], x), D64_ZERO)
    return dsub(r[unsafe_offset=0], x)


@always_inline
def _area(a: WordP, stride: Int, n: Int, t: Int, r: WordP) -> D64:
    """What row t has of columns 0 and 1 beyond the rows before it in column 2; the rows ascend in column 0."""
    var x = a[unsafe_offset=t * stride]
    var y = a[unsafe_offset=t * stride + 1]
    var right = r[unsafe_offset=0]
    var top = r[unsafe_offset=1]
    var covered = D64_ZERO
    for j in range(n):  # the rows, ascending: a staircase
        if j == t or not _before(a, stride, j, t, 2):
            continue
        var level = dmax(a[unsafe_offset=j * stride + 1], y)
        if dlt(level, top):
            covered = dfma(dsub(right, dmax(a[unsafe_offset=j * stride], x)), dsub(top, level), covered)
            top = level
            if not dgt(top, y):
                break
    return dsub(dmul(dsub(right, x), dsub(r[unsafe_offset=1], y)), covered)


@always_inline
def _box(row: WordP, r: WordP, dims: Int) -> D64:
    var volume = D64_ONE
    for e in range(dims):  # the columns
        volume = dmul(volume, dsub(r[unsafe_offset=e], row[unsafe_offset=e]))
    return volume


@always_inline
def _limited(src: WordP, stride: Int, n: Int, t: Int, dims: Int, r: WordP, dst: WordP, wide: Int) -> Int:
    """The rows before row t in column `dims`, limited to its box in the columns before that one, into `dst`, `wide` words each; those that one
    of them dominates, or whose box is empty, left out. How many."""
    var count = 0
    var mine = src.unsafe_offset(t * stride)
    for j in range(n):  # the rows, ascending
        if j == t or not _before(src, stride, j, t, dims):
            continue
        var theirs = src.unsafe_offset(j * stride)
        var to = dst.unsafe_offset(count * wide)
        var kept = True
        for e in range(dims):  # the columns
            var v = dmax(theirs[unsafe_offset=e], mine[unsafe_offset=e])
            to[unsafe_offset=e] = v
            kept = kept and dlt(v, r[unsafe_offset=e])
        var i = 0
        while kept and i < count:  # the rows kept so far
            var covers = True
            for e in range(dims):  # the columns
                covers = covers and dle(dst[unsafe_offset=i * wide + e], to[unsafe_offset=e])
            kept = not covers
            i += 1
        if kept:
            count += 1
    return count


@always_inline
def _volume_beyond(a: WordP, n: Int, m: Int, t: Int, r: WordP, scr: WordP) -> D64:
    """M > 3: what row t has of its first M - 1 columns beyond the rows before it in the last. List l holds rows of M - 1 - l columns whose volume
    is wanted: a sum over them of a width and of what the row has alone in one column less, which is list l + 1's, or an area."""
    var wide = m - 1
    var size = n * wide + 3  # a list: its rows, their count, the row that is at hand, the volume so far
    scr[unsafe_offset=n * wide] = UInt64(_limited(a, m, n, t, wide, r, scr, wide))
    scr[unsafe_offset=n * wide + 1] = UInt64(0)
    scr[unsafe_offset=n * wide + 2] = D64_ZERO
    var l = 0
    while True:  # the rows of the lists
        var rows = scr.unsafe_offset(l * size)
        var head = rows.unsafe_offset(n * wide)
        var dims = wide - l
        var count = Int(head[unsafe_offset=0])
        var i = Int(head[unsafe_offset=1])
        if i == count:
            var volume = head[unsafe_offset=2]
            if l == 0:
                return dsub(_box(a.unsafe_offset(t * m), r, wide), volume)
            l -= 1
            var above = scr.unsafe_offset(l * size + n * wide)
            var row = scr.unsafe_offset(l * size + Int(above[unsafe_offset=1]) * wide)
            var alone = dsub(_box(row, r, dims), volume)
            above[unsafe_offset=2] = dfma(alone, dsub(r[unsafe_offset=dims], row[unsafe_offset=dims]), above[unsafe_offset=2])
            above[unsafe_offset=1] += UInt64(1)
        elif dims == 3:
            head[unsafe_offset=2] = dfma(_area(rows, wide, count, i, r), dsub(r[unsafe_offset=2], rows[unsafe_offset=i * wide + 2]),
                                         head[unsafe_offset=2])
            head[unsafe_offset=1] = UInt64(i + 1)
        else:
            var next = rows.unsafe_offset(size)
            next[unsafe_offset=n * wide] = UInt64(_limited(rows, wide, count, i, dims - 1, r, next, wide))
            next[unsafe_offset=n * wide + 1] = UInt64(0)
            next[unsafe_offset=n * wide + 2] = D64_ZERO
            l += 1


@always_inline
def moo_face(u: Int, a: QuadArgs, w: WordP, scr: WordP):
    """MC_FACE. The face of row u % n of arrangement u // n."""
    var n = a.i1
    var m = a.i2
    var k = u // n
    var t = u - k * n
    var rows = w.unsafe_offset(a.i0 + k * n * m)
    var r = w.unsafe_offset(a.i3 + k * m)
    var face: D64
    if m == 2:
        face = _length(rows, n, t, r)
    elif m == 3:
        face = _area(rows, 3, n, t, r)
    else:
        face = _volume_beyond(rows, n, m, t, r, scr)
    w[unsafe_offset=a.i4 + u] = dmax(face, D64_ZERO)


@always_inline
def moo_bound(u: Int, a: QuadArgs, w: WordP):
    """MC_BOUNDS. Column u % M of the reference point in the arrangement of objective i4 + u // M."""
    var m = a.i0
    var v = w[unsafe_offset=a.i1 + moo_axis(u % m, a.i4 + u // m, m)]
    w[unsafe_offset=a.i3 + u] = dneg(v) if a.i2 != 0 else v


@always_inline
def _turned(a: QuadArgs, w: WordP, i: Int, e: Int) -> D64:
    """Objective e of the point i as given, turned where the largest is sought, and no farther than the reference point."""
    var v = w[unsafe_offset=a.i0 + i * a.i2 + e]
    var r = w[unsafe_offset=a.i3 + e]
    return dneg(dmax(v, r)) if a.i4 != 0 else dmin(v, r)


@always_inline
def moo_arrange(u: Int, a: QuadArgs, w: WordP):
    """MC_ARRANGE. Point u % n into its row of the arrangement of objective i6 + u // n, and its number beside it."""
    var n = a.i1
    var m = a.i2
    var which = u // n
    var i = u - which * n
    var k = a.i6 + which
    var walk = moo_axis(0, k, m)
    var mine = _turned(a, w, i, walk)
    var place = 0
    for j in range(n):  # the points
        var theirs = _turned(a, w, j, walk)
        if dlt(theirs, mine) or (j < i and deq(theirs, mine)):
            place += 1
    var to = w.unsafe_offset(a.i5 + (which * n + place) * m)
    for e in range(m):  # the columns
        to[unsafe_offset=e] = _turned(a, w, i, moo_axis(e, k, m))
    w[unsafe_offset=a.i7 + which * n + place] = UInt64(i)


@always_inline
def moo_slab(t: Int, a: QuadArgs, w: WordP):
    """MC_SLAB. Row t's part of the volume: its face times its height."""
    var m = a.i2
    w[unsafe_offset=a.i5 + t] = dmul(dsub(w[unsafe_offset=a.i3 + m - 1], w[unsafe_offset=a.i0 + t * m + m - 1]), w[unsafe_offset=a.i4 + t])


@always_inline
def moo_face_pull(u: Int, a: QuadArgs, w: WordP):
    """MC_FACE_PULL. The gradient in objective u // n of the point that stands at row u % n of its arrangement; 0 of one at the reference point
    or past it, which moves nothing."""
    var n = a.i0
    var m = a.i1
    var k = u // n
    var open_ = dlt(w[unsafe_offset=a.i7 + u * m + m - 1], w[unsafe_offset=a.i8 + k * m + m - 1])
    var slope = dmul(w[unsafe_offset=a.i3 + u], w[unsafe_offset=a.i4]) if open_ else D64_ZERO
    w[unsafe_offset=a.i6 + Int(w[unsafe_offset=a.i2 + u]) * m + k] = slope if a.i5 != 0 or not open_ else dneg(slope)


@always_inline
def moo_edge_pull(u: Int, a: QuadArgs, w: WordP):
    """MC_EDGE_PULL. What row u % n of the arrangement of objective k = u // n gives the gradient in r_k, as number k of row u % n."""
    var n = a.i0
    var m = a.i1
    var k = u // n
    var open_ = dlt(w[unsafe_offset=a.i4 + u * m + m - 1], w[unsafe_offset=a.i5 + k * m + m - 1])
    var face = w[unsafe_offset=a.i2 + u] if open_ else D64_ZERO
    w[unsafe_offset=a.i3 + (u - k * n) * m + k] = dneg(face) if a.i6 != 0 and open_ else face
