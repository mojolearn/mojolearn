# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE AAA APPROXIMATION (lane w806, 2026-12-23; Nakatsukasa, Sete and Trefethen, SIAM J. Sci. Comput. 40, 2018): the Loewner
matrix of the data and the support points, the rotations that make its columns orthogonal, the approximation at a point,
its zeros and its residues. Each function is one unit of a launch (interpolate/words.mojo IC_*), called by
interpolate/cells.mojo `interp_cell` on the host and in a kernel. The driver is interpolate/aaa_run.mojo.

NUMBERS. Every number is complex, two float64 words side by side (core/z64_words.mojo): with real data every imaginary word
is a zero, so a real problem has real answers from the same body.

THE WEIGHTS are the right singular vector of the smallest singular value of the Loewner matrix A. One-sided Jacobi: rotations
of pairs of A's columns make them orthogonal; the columns' lengths are then the singular values, and the same rotations of
the unit matrix, held below A in the same columns, its right singular vectors. The small singular values keep their digits
however the columns are scaled, so the scaling by which scipy repairs an ill-conditioned A is not needed.

THE ZEROS of S(x) = sum of a_j / (x - z_j), all K at once, are those of the polynomial p(x) = S(x) (x - z_1) .. (x - z_m).
Ehrlich and Aberth's step from p' / p = S' / S + sum of 1 / (x - z_j), each zero less the pull of the others: no
coefficient of p is ever formed.

Float64 words in one fixed order; no allocation, no state."""
from core.d64_words import (
    D64, D64_INF, D64_NAN, D64_ONE, D64_ZERO, dabs, dadd, dcanon, ddiv, deq, dfrom_int, dgt, disnan, dlog, dlt, dmul, dneg, dsqrt,
)
from core.sym_jacobi64 import dsym_rotation
from core.z64_words import Z64, z_add, z_div, z_mul, z_of, z_size, z_sub, z_times
from decomposition.structured_cells import StPtr
from interpolate.words import InterpArgs, IP_RUN

#: 2^-49: two columns whose cosine is below it are orthogonal
comptime _ORTHOGONAL = UInt64(0x3CE0000000000000)
#: 2^-51: a zero whose step is below that part of it stands still
comptime _STILL = UInt64(0x3CC0000000000000)


@always_inline
def _z(p: StPtr, i: Int) -> Z64:
    return Z64(p[unsafe_offset=2 * i], p[unsafe_offset=2 * i + 1])


@always_inline
def _set(p: StPtr, i: Int, z: Z64):
    p[unsafe_offset=2 * i] = z[0]
    p[unsafe_offset=2 * i + 1] = z[1]


@always_inline
def _is_zero(z: Z64) -> Bool:
    return deq(z[0], D64_ZERO) and deq(z[1], D64_ZERO)


@always_inline
def ic_aaa_lay(u: Int, a: InterpArgs, w: StPtr):
    """IC_AAA_LAY. Unit j (M + m) + i, the number i3 + 2 u on: entry (i, j) of the Loewner matrix (f_i - F_j) / (z_i - Z_j), 0
    in the row of a point that is not counted (its word of i2 is 0); from i = M on the unit matrix. i0 the M = i4 points,
    i1 their values, i5 the m support points Z, i6 the values F there, i7 m."""
    var tall = a.i4 + a.i7
    var j = u // tall
    var i = u - j * tall
    var dst = w.unsafe_offset(a.i3)
    if i >= a.i4:
        _set(dst, u, z_of(D64_ONE if i - a.i4 == j else D64_ZERO))
        return
    if deq(w[unsafe_offset=a.i2 + i], D64_ZERO):
        _set(dst, u, z_of(D64_ZERO))
        return
    _set(dst, u, z_div(z_sub(_z(w.unsafe_offset(a.i1), i), _z(w.unsafe_offset(a.i6), j)), z_sub(_z(w.unsafe_offset(a.i0), i), _z(w.unsafe_offset(a.i5), j))))


@always_inline
def _seat(k: Int, turn: Int, seats: Int) -> Int:
    """The column at seat k of round `turn` of a tournament of `seats` (even): seat 0 stays, the others go around."""
    return 0 if k == 0 else (k - 1 + turn) % (seats - 1) + 1


@always_inline
def ic_aaa_turn(p: Int, a: InterpArgs, w: StPtr):
    """IC_AAA_TURN. Pair p of round i5 of the tournament of the m = i7 columns at i3, each M + m numbers, M = i4: the rotation
    that makes their first M numbers orthogonal, of all of them; the word i6 + p is 1 where one was needed."""
    var m = a.i7
    var seats = m + m % 2
    var left = _seat(p, a.i5, seats)
    var right = _seat(seats - 1 - p, a.i5, seats)
    w[unsafe_offset=a.i6 + p] = D64_ZERO
    if left >= m or right >= m:  # (an odd number of columns: one rests)
        return
    var tall = a.i4 + m
    var x = w.unsafe_offset(a.i3).unsafe_offset(2 * min(left, right) * tall)
    var y = w.unsafe_offset(a.i3).unsafe_offset(2 * max(left, right) * tall)
    var xx = D64_ZERO
    var yy = D64_ZERO
    var xy = z_of(D64_ZERO)  # the sum of conj(x) y
    for i in range(a.i4):  # the rows
        var one = _z(x, i)
        var two = _z(y, i)
        xx = dadd(xx, dadd(dmul(one[0], one[0]), dmul(one[1], one[1])))
        yy = dadd(yy, dadd(dmul(two[0], two[0]), dmul(two[1], two[1])))
        xy = z_add(xy, z_mul(Z64(one[0], dneg(one[1])), two))
    var size = z_size(xy)
    if not dgt(size, dmul(_ORTHOGONAL, dmul(dsqrt(xx), dsqrt(yy)))):
        return
    w[unsafe_offset=a.i6 + p] = D64_ONE
    var phase = Z64(ddiv(xy[0], size), dneg(ddiv(xy[1], size)))  # y times it has a real product with x
    var turn = dsym_rotation(xx, yy, size)
    var cosine = turn[0]
    var sine = turn[1]
    for i in range(tall):  # the rows, and the unit matrix's below them
        var one = _z(x, i)
        var two = z_mul(_z(y, i), phase)
        _set(x, i, z_sub(z_times(one, cosine), z_times(two, sine)))
        _set(y, i, z_add(z_times(one, sine), z_times(two, cosine)))


@always_inline
def ic_aaa_length(j: Int, a: InterpArgs, w: StPtr):
    """IC_AAA_LENGTH. The squared length of column j's first M numbers, at i6 + j; the words IC_AAA_TURN's."""
    var x = w.unsafe_offset(a.i3).unsafe_offset(2 * j * (a.i4 + a.i7))
    var sum = D64_ZERO
    for i in range(2 * a.i4):
        sum = dadd(sum, dmul(x[unsafe_offset=i], x[unsafe_offset=i]))
    w[unsafe_offset=a.i6 + j] = sum


# ---------------------------------------------------------------- the approximation


@always_inline
def _fractions(x: Z64, a: InterpArgs, w: StPtr, mut over: Z64, mut under: Z64) -> Int:
    """The sums of W_j F_j / (x - Z_j) and W_j / (x - Z_j) over the i7 support points (i5, i6, the weights i8); the support
    point that x is, whose weight is not 0, or -1."""
    var hit = -1
    for j in range(a.i7):
        var weight = _z(w.unsafe_offset(a.i8), j)
        if _is_zero(weight):
            continue
        var gap = z_sub(x, _z(w.unsafe_offset(a.i5), j))
        if _is_zero(gap):
            hit = j
            continue
        var part = z_div(weight, gap)
        over = z_add(over, z_mul(part, _z(w.unsafe_offset(a.i6), j)))
        under = z_add(under, part)
    return hit


@always_inline
def ic_aaa_error(i: Int, a: InterpArgs, w: StPtr):
    """IC_AAA_ERROR. |f_i - r(z_i)| at i3 + i, 0 at a support point. i0 the points, i1 their values; `_fractions`' words; i7 0:
    r is the number at i6 everywhere."""
    var f = _z(w.unsafe_offset(a.i1), i)
    var found = _z(w.unsafe_offset(a.i6), 0)
    if a.i7 > 0:
        var over = z_of(D64_ZERO)
        var under = z_of(D64_ZERO)
        if _fractions(_z(w.unsafe_offset(a.i0), i), a, w, over, under) >= 0:
            w[unsafe_offset=a.i3 + i] = D64_ZERO
            return
        if _is_zero(under):
            w[unsafe_offset=a.i3 + i] = D64_INF
            return
        found = z_div(over, under)
    var far = z_size(z_sub(f, found))
    w[unsafe_offset=a.i3 + i] = D64_INF if disnan(far) else far


@always_inline
def ic_aaa_worst(r: Int, a: InterpArgs, w: StPtr):
    """IC_AAA_WORST. Of the points of run r (IP_RUN of the i4): the largest distance (i3), then the largest one of those that
    count (i2) and the first point that has it, -1 where none counts; three words at i5 + 3 r."""
    var most = D64_ZERO
    var best = D64_ZERO
    var place = -1
    for i in range(r * IP_RUN, min((r + 1) * IP_RUN, a.i4)):  # this run's points
        var own = w[unsafe_offset=a.i3 + i]
        if dgt(own, most):
            most = own
        if not deq(w[unsafe_offset=a.i2 + i], D64_ZERO) and (place < 0 or dgt(own, best)):
            best = own
            place = i
    w[unsafe_offset=a.i5 + 3 * r] = most
    w[unsafe_offset=a.i5 + 3 * r + 1] = best
    w[unsafe_offset=a.i5 + 3 * r + 2] = dfrom_int(place)


@always_inline
def _infinite(z: Z64) -> Bool:
    return deq(dabs(z[0]), D64_INF) or deq(dabs(z[1]), D64_INF)


@always_inline
def ic_aaa_at(q: Int, a: InterpArgs, w: StPtr):
    """IC_AAA_AT. r at the point q of those at i0, at i3 + 2 q: a support point's own value; at infinity the limit, the sum of
    W_j F_j over the sum of W_j. `_fractions`' words."""
    var x = _z(w.unsafe_offset(a.i0), q)
    var dst = w.unsafe_offset(a.i3)
    if disnan(x[0]) or disnan(x[1]):
        _set(dst, q, Z64(D64_NAN, D64_NAN))
        return
    var over = z_of(D64_ZERO)
    var under = z_of(D64_ZERO)
    if _infinite(x):
        for j in range(a.i7):
            over = z_add(over, z_mul(_z(w.unsafe_offset(a.i8), j), _z(w.unsafe_offset(a.i6), j)))
            under = z_add(under, _z(w.unsafe_offset(a.i8), j))
    else:
        var hit = _fractions(x, a, w, over, under)
        if hit >= 0:
            _set(dst, q, _z(w.unsafe_offset(a.i6), hit))
            return
    var found = z_div(over, under)
    _set(dst, q, Z64(dcanon(found[0]), dcanon(found[1])))


# ---------------------------------------------------------------- zeros and residues


@always_inline
def ic_aaa_root(k: Int, a: InterpArgs, w: StPtr):
    """IC_AAA_ROOT. Zero k of the i4 at i0 after one step, at i1 + 2 k, and at i2 + k whether it moved. i5 the i7 places z_j, i6
    the numbers a_j above them (module note THE ZEROS)."""
    var x = _z(w.unsafe_offset(a.i0), k)
    var sum = z_of(D64_ZERO)  # S and - S'
    var steep = z_of(D64_ZERO)
    var plain = z_of(D64_ZERO)  # the sum of 1 / (x - z_j)
    var hit = -1
    for j in range(a.i7):
        var gap = z_sub(x, _z(w.unsafe_offset(a.i5), j))
        if _is_zero(gap):
            hit = j
            continue
        var part = z_div(z_of(D64_ONE), gap)
        var own = z_mul(_z(w.unsafe_offset(a.i6), j), part)
        sum = z_add(sum, own)
        steep = z_add(steep, z_mul(own, part))
        plain = z_add(plain, part)
    w[unsafe_offset=a.i2 + k] = D64_ZERO
    _set(w.unsafe_offset(a.i1), k, x)
    var ratio: Z64
    if hit >= 0 and _is_zero(_z(w.unsafe_offset(a.i6), hit)):  # (p is 0 there)
        return
    if hit >= 0:  # p' / p at z_hit: the sum over the others of (a_j / a_hit + 1) / (z_hit - z_j)
        ratio = z_add(plain, z_div(sum, _z(w.unsafe_offset(a.i6), hit)))
    elif _is_zero(sum):
        return
    else:
        ratio = z_sub(plain, z_div(steep, sum))
    for l in range(a.i4):  # the pull of the other zeros
        if l != k:
            var gap = z_sub(x, _z(w.unsafe_offset(a.i0), l))
            if not _is_zero(gap):
                ratio = z_sub(ratio, z_div(z_of(D64_ONE), gap))
    if _is_zero(ratio):
        return
    var step = z_div(z_of(D64_ONE), ratio)
    var next_x = z_sub(x, step)
    if disnan(next_x[0]) or disnan(next_x[1]):
        return
    _set(w.unsafe_offset(a.i1), k, next_x)
    if dgt(z_size(step), dmul(_STILL, z_size(next_x))):
        w[unsafe_offset=a.i2 + k] = D64_ONE


@always_inline
def ic_aaa_residue(k: Int, a: InterpArgs, w: StPtr):
    """IC_AAA_RESIDUE. Of pole k (i0): the residue, the sum of W_j F_j / (x - Z_j) over - the sum of W_j / (x - Z_j)^2, two
    words at i3 + 4 k; then its distance to the nearest of the i4 points at i1 and the nearest support point's number. i5 the
    i7 support points, i6 the values there, i8 the weights."""
    var x = _z(w.unsafe_offset(a.i0), k)
    var over = z_of(D64_ZERO)
    var under = z_of(D64_ZERO)
    var near = D64_INF
    var place = 0
    for j in range(a.i7):
        var gap = z_sub(x, _z(w.unsafe_offset(a.i5), j))
        var far = z_size(gap)
        if dlt(far, near):
            near = far
            place = j
        var part = z_div(_z(w.unsafe_offset(a.i8), j), gap)
        over = z_add(over, z_mul(part, _z(w.unsafe_offset(a.i6), j)))
        under = z_sub(under, z_div(part, gap))
    var found = z_div(over, under)
    var dst = w.unsafe_offset(a.i3).unsafe_offset(4 * k)
    dst[unsafe_offset=0] = dcanon(found[0])
    dst[unsafe_offset=1] = dcanon(found[1])
    near = D64_INF
    for i in range(a.i4):  # the data
        var far = z_size(z_sub(x, _z(w.unsafe_offset(a.i1), i)))
        if dlt(far, near):
            near = far
    dst[unsafe_offset=2] = near
    dst[unsafe_offset=3] = dfrom_int(place)


# ---------------------------------------------------------------- the data (lane w992; the program: interpolate/aaa_data.mojo)


@always_inline
def _not_finite(v: D64) -> Bool:
    return disnan(v) or deq(dabs(v), D64_INF)


@always_inline
def ic_aaa_pair(i: Int, a: InterpArgs, w: StPtr):
    """IC_AAA_PAIR. Datum i as two pairs: the point at i4 + 2 i from the words at i0 (i2 a point: 1 real, 2 complex), the value
    at i5 + 2 i from those at i1 (i3 a value); its keys, the point's two parts, at i6 + i and i7 + i, both infinite where the
    value is not finite: such a datum goes behind all others."""
    var z = Z64(w[unsafe_offset=a.i0 + i * a.i2], w[unsafe_offset=a.i0 + 2 * i + 1] if a.i2 == 2 else D64_ZERO)
    var f = Z64(w[unsafe_offset=a.i1 + i * a.i3], w[unsafe_offset=a.i1 + 2 * i + 1] if a.i3 == 2 else D64_ZERO)
    var gone = _not_finite(f[0]) or _not_finite(f[1])
    _set(w.unsafe_offset(a.i4), i, z)
    _set(w.unsafe_offset(a.i5), i, f)
    w[unsafe_offset=a.i6 + i] = D64_INF if gone else dadd(z[0], D64_ZERO)  # (-0 and 0 are one place)
    w[unsafe_offset=a.i7 + i] = D64_INF if gone else dadd(z[1], D64_ZERO)


@always_inline
def ic_aaa_once(i: Int, a: InterpArgs, w: StPtr):
    """IC_AAA_ONCE. At i2 + i the number i of a datum that counts, of the data in order (the points at i0, their keys at i1), or
    infinity where its value is not finite or the point before it is the same one."""
    var z = w.unsafe_offset(a.i0)
    var gone = deq(w[unsafe_offset=a.i1 + i], D64_INF)
    if not gone and i > 0:
        gone = _is_zero(z_sub(_z(z, i), _z(z, i - 1)))
    w[unsafe_offset=a.i2 + i] = D64_INF if gone else dfrom_int(i)


@always_inline
def ic_aaa_sums(r: Int, a: InterpArgs, w: StPtr):
    """IC_AAA_SUMS. Of the values (i0) of run r (IP_RUN of the i4 data) whose mark (i1) is not infinite, seven words at
    i5 + 7 r: the two parts of their sum, the largest size, how many they are, the number behind the last one, and with i6 not
    0 the sum of the logarithms of their sizes and how many are 0."""
    var sum = z_of(D64_ZERO)
    var most = D64_ZERO
    var logs = D64_ZERO
    var count = 0
    var behind = 0
    var nothing = 0
    for i in range(r * IP_RUN, min((r + 1) * IP_RUN, a.i4)):  # this run's data
        if deq(w[unsafe_offset=a.i1 + i], D64_INF):
            continue
        var own = _z(w.unsafe_offset(a.i0), i)
        var size = z_size(own)
        sum = z_add(sum, own)
        if dgt(size, most):
            most = size
        count += 1
        behind = i + 1
        if a.i6 != 0:
            if deq(size, D64_ZERO):
                nothing += 1
            else:
                logs = dadd(logs, dlog(size))
    var dst = w.unsafe_offset(a.i5).unsafe_offset(7 * r)
    _set(dst, 0, sum)
    dst[unsafe_offset=2] = most
    dst[unsafe_offset=3] = dfrom_int(count)
    dst[unsafe_offset=4] = dfrom_int(behind)
    dst[unsafe_offset=5] = logs
    dst[unsafe_offset=6] = dfrom_int(nothing)


@always_inline
def ic_aaa_seat(u: Int, a: InterpArgs, w: StPtr):
    """IC_AAA_SEAT. One unit: datum i8 of the points at i0 and the values at i1 becomes support point i7 (at i5, its value at
    i6), and counts no longer (its word of i2)."""
    _set(w.unsafe_offset(a.i5), a.i7, _z(w.unsafe_offset(a.i0), a.i8))
    _set(w.unsafe_offset(a.i6), a.i7, _z(w.unsafe_offset(a.i1), a.i8))
    w[unsafe_offset=a.i2 + a.i8] = D64_ZERO


@always_inline
def ic_aaa_mask(r: Int, a: InterpArgs, w: StPtr):
    """IC_AAA_MASK. Of the points (i0) of run r (IP_RUN of the i4): the word i2 + i is 0 where point i is one of the i7 support
    points at i5, else 1; at i6 + r how many are 1."""
    var count = 0
    for i in range(r * IP_RUN, min((r + 1) * IP_RUN, a.i4)):  # this run's points
        var own = _z(w.unsafe_offset(a.i0), i)
        var counts = True
        for j in range(a.i7):  # the support points
            if _is_zero(z_sub(own, _z(w.unsafe_offset(a.i5), j))):
                counts = False
        w[unsafe_offset=a.i2 + i] = D64_ONE if counts else D64_ZERO
        count += 1 if counts else 0
    w[unsafe_offset=a.i6 + r] = dfrom_int(count)
