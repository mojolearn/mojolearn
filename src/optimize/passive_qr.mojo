# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE QR OF A SET OF COLUMNS THAT GAINS AND LOSES ONE AT A TIME (lane w1375, 2026-12-31): what the active-set methods solve
their least squares by, nnls (optimize/lsq_body.mojo, its data on the column's device: optimize/nnls_device.mojo) and
lsq_linear's 'bvls' (optimize/tools_body.mojo). A factorization from nothing costs 2 m k^2 operations at every change of the
set; a change here costs 8 m k when a column enters and 6 m (k - p) when column p leaves.

THE FACTOR of the m x k matrix of the set's columns, in the order they entered: Q, m x k by columns, orthonormal; R, upper
triangular, packed by columns (column t begins at t (t + 1) / 2 and has t + 1 words, its diagonal the last and not negative);
z = Q^T b of a right-hand side that stands.

  a column enters   its part along Q is taken off twice (the second time takes off what rounding left in, so Q stays
                    orthonormal to rounding), what is left is scaled to length 1: Q's next column
  a column leaves   the columns behind it move up one, which leaves one word under R's diagonal in each; a plane rotation of
                    two rows clears each, and the same rotations turn Q's columns and z

`lo`, `hi`: the rows a call takes: one thread's row, one host task's, or all of them; every row's words are the same whichever.
No allocation, no state."""
from checks.numerics import _nd_add, _nd_sub, _nd_mul, _nd_div, _nd_inf
from optimize.linalg_body import PF, opt_abs, opt_dot, opt_max, opt_min, opt_sqrt
from optimize.lsq_cells import LSQ_EPS
from optimize.roots_body import _givens, _turn

#: a rotation's words: the first of the two columns it turns, the cosine, the sine
comptime PQ_TURN = 3


@always_inline
def pq_at(t: Int) -> Int:
    """Where column t of R begins; the words of the t columns before it."""
    return t * (t + 1) // 2


@always_inline
def pq_told(k: Int) -> Int:
    """The words a column that enters behind k others leaves: its two parts along Q (k each), then |v|^2 and v . b of what
    is left of it, v."""
    return 2 * k + 2


@always_inline
def pq_load(src: PF, stride: Int, v: PF, lo: Int, hi: Int):
    """A column of the matrix, `stride` words apart, into v."""
    for i in range(lo, hi):  # native data loop (the rows)
        v[unsafe_offset=i] = src[unsafe_offset=i * stride]


@always_inline
def pq_less(Q: PF, w: PF, v: PF, k: Int, m: Int, lo: Int, hi: Int):
    """v less Q w, Q's k columns in their order."""
    for t in range(k):  # the set's columns
        var col = Q.unsafe_offset(t * m)
        var by = w[unsafe_offset=t]
        for i in range(lo, hi):  # native data loop (the rows)
            v[unsafe_offset=i] = _nd_sub(v[unsafe_offset=i], _nd_mul(col[unsafe_offset=i], by))


@always_inline
def pq_scale(v: PF, size: Float32, lo: Int, hi: Int):
    """v over its length; of length 0, no numbers (`pq_sound` says so of R)."""
    for i in range(lo, hi):  # native data loop (the rows)
        v[unsafe_offset=i] = _nd_div(v[unsafe_offset=i], size)


@always_inline
def pq_turn(Q: PF, turns: PF, count: Int, m: Int, lo: Int, hi: Int):
    """`count` rotations of Q's columns, in their order."""
    for e in range(count):  # the rotations
        var turn = turns.unsafe_offset(PQ_TURN * e)
        var col = Q.unsafe_offset(Int(turn[unsafe_offset=0]) * m)
        for i in range(lo, hi):  # native data loop (the rows)
            _turn(col, i, m + i, turn[unsafe_offset=1], turn[unsafe_offset=2])


@always_inline
def pq_grow(R: PF, z: PF, k: Int, told: PF):
    """R's column k and z's word k, of what the column that entered told."""
    var col = R.unsafe_offset(pq_at(k))
    for t in range(k):  # small-loop(over the set)
        col[unsafe_offset=t] = _nd_add(told[unsafe_offset=t], told[unsafe_offset=k + t])
    var size = opt_sqrt(told[unsafe_offset=2 * k])
    col[unsafe_offset=k] = size
    z[unsafe_offset=k] = _nd_div(told[unsafe_offset=2 * k + 1], size)


@always_inline
def pq_enter(src: PF, stride: Int, b: PF, Q: PF, R: PF, z: PF, told: PF, k: Int, m: Int):
    """A column enters behind the k of the set, all of it on one thread. `told`: `pq_told(k)` words."""
    var v = Q.unsafe_offset(k * m)
    pq_load(src, stride, v, 0, m)
    for pass_ in range(2):  # small-loop(twice: module note)
        var w = told.unsafe_offset(pass_ * k)
        for t in range(k):  # small-loop(over the set)
            w[unsafe_offset=t] = opt_dot(Q.unsafe_offset(t * m), v, m)
        pq_less(Q, w, v, k, m, 0, m)
    told[unsafe_offset=2 * k] = opt_dot(v, v, m)
    told[unsafe_offset=2 * k + 1] = opt_dot(v, b, m)
    pq_scale(v, opt_sqrt(told[unsafe_offset=2 * k]), 0, m)
    pq_grow(R, z, k, told)


@always_inline
def pq_leave(R: PF, z: PF, k: Int, p: Int, turns: PF) -> Int:
    """Column p of the k leaves R and z; the rotations Q's columns are owed (`pq_turn`) into `turns`, and their number,
    k - 1 - p."""
    for u in range(p + 1, k):  # small-loop(over the columns behind it)
        var src = R.unsafe_offset(pq_at(u))
        var dst = R.unsafe_offset(pq_at(u - 1))
        for v in range(p, u - 1):  # small-loop(over the rotations before)
            var before = turns.unsafe_offset(PQ_TURN * (v - p))
            _turn(src, v, v + 1, before[unsafe_offset=1], before[unsafe_offset=2])
        var c = Float32(1)
        var s = Float32(0)
        var size = _givens(src[unsafe_offset=u - 1], src[unsafe_offset=u], c, s)
        for i in range(u - 1):  # small-loop(over the column's words)
            dst[unsafe_offset=i] = src[unsafe_offset=i]
        dst[unsafe_offset=u - 1] = size
        var turn = turns.unsafe_offset(PQ_TURN * (u - 1 - p))
        turn[unsafe_offset=0] = Float32(u - 1)
        turn[unsafe_offset=1] = c
        turn[unsafe_offset=2] = s
        _turn(z, u - 1, u, c, s)
    return k - 1 - p


@always_inline
def pq_sound(R: PF, k: Int, rows: Int) -> Bool:
    """Whether the set has full rank: R's diagonal is finite and its least word is above eps rows times its largest
    (optimize/lsq_body.mojo L2)."""
    var least = _nd_inf()
    var most = Float32(0)
    for t in range(k):  # small-loop(over the set)
        var d = opt_abs(R[unsafe_offset=pq_at(t) + t])
        if not (d > Float32(0)) or not (d < _nd_inf()):
            return False
        least = opt_min(least, d)
        most = opt_max(most, d)
    return least > _nd_mul(_nd_mul(LSQ_EPS, Float32(rows)), most)


@always_inline
def pq_solve(R: PF, z: PF, k: Int, x: PF):
    """R x = z, last row first, a column of R at a time."""
    for t in range(k):  # small-loop(over the set)
        x[unsafe_offset=t] = z[unsafe_offset=t]
    for back in range(k):  # small-loop(over the set, the last first)
        var u = k - 1 - back
        var col = R.unsafe_offset(pq_at(u))
        var v = _nd_div(x[unsafe_offset=u], col[unsafe_offset=u])
        x[unsafe_offset=u] = v
        for t in range(u):  # small-loop(over the rows above)
            x[unsafe_offset=t] = _nd_sub(x[unsafe_offset=t], _nd_mul(col[unsafe_offset=t], v))
