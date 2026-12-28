# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""PIECES AND B-SPLINES, THE ARITHMETIC OF ONE POINT (lane w764, 2026-12-23): where a point lies among ascending words, a
polynomial's value or derivative there, and the B-splines that are not zero there. Float64 words
(core/d64_words.mojo: the double unit on the host, NVIDIA and AMD, correctly rounded integer arithmetic on Apple), each
function in one fixed order, so the same words on every column. interpolate/cells.mojo calls them, on the host and in
its kernels. No allocation, no state."""
from core.d64_words import D64, D64_ONE, D64_ZERO, dadd, ddiv, deq, dfrom_int, dle, dmul, dsub

comptime SplineWords = MutPointer[UInt64, MutAnyOrigin]

#: The highest degree of a spline, and the words that hold its degree + 1 B-splines at a point (a kernel's frame).
comptime SPLINE_MAX_DEGREE = 15
comptime SPLINE_WIDE = SPLINE_MAX_DEGREE + 1


@always_inline
def pw_segment(x: SplineWords, n: Int, v: D64) -> Int:
    """The last of n >= 1 ascending words that is at or below v; the first where v is below them all, or is NaN."""
    var low = 0
    var high = n
    while high - low > 1:  # the halvings
        var middle = (low + high) // 2
        if dle(x[unsafe_offset=middle], v):
            low = middle
        else:
            high = middle
    return low


@always_inline
def pw_horner(c: SplineWords, step: Int, powers: Int, z: D64, nu: Int) -> D64:
    """The derivative of order nu at z of the polynomial of `powers` coefficients, `step` words apart, the highest power
    first; 0 for nu >= powers."""
    var v = D64_ZERO
    for which in range(powers - nu):  # Horner's steps
        var power = powers - 1 - which
        var a = c[unsafe_offset=which * step]
        for k in range(nu):  # the derivative's factor of this power
            a = dmul(a, dfrom_int(power - k))
        v = dadd(dmul(v, z), a)
    return v


@always_inline
def bs_interval(t: SplineWords, k: Int, n: Int, x: D64) -> Int:
    """The knot interval ell of [t[k], t[n]] that a point takes: the last ell in k .. n - 1 with t[ell] <= x, k where x is
    below them all."""
    return k + pw_segment(t.unsafe_offset(k), n - k, x)


@always_inline
def bs_basis(t: SplineWords, x: D64, k: Int, ell: Int, nu: Int, mut h: Array[UInt64, SPLINE_WIDE]):
    """h[0 .. k]: the derivatives of order nu <= k at x of the B-splines ell - k .. ell of degree k, the ones that are not
    zero on [t[ell], t[ell + 1]) (de Boor's recurrence; a B-spline over an empty interval counts as 0). The last nu steps
    take the derivative: B'(j) = j (B(j-1, left) / width - B(j-1, right) / width)."""
    var held = Array[UInt64, SPLINE_WIDE](fill=D64_ZERO)
    h[0] = D64_ONE
    for j in range(1, k + 1):  # the degrees
        for n in range(j):
            held[n] = h[n]
        h[0] = D64_ZERO
        for n in range(1, j + 1):
            var right = t[unsafe_offset=ell + n]
            var left = t[unsafe_offset=ell + n - j]
            if deq(right, left):
                h[n] = D64_ZERO
                continue
            var width = dsub(right, left)
            if j <= k - nu:
                var w = ddiv(held[n - 1], width)
                h[n - 1] = dadd(h[n - 1], dmul(w, dsub(right, x)))
                h[n] = dmul(w, dsub(x, left))
            else:
                var w = ddiv(dmul(dfrom_int(j), held[n - 1]), width)
                h[n - 1] = dsub(h[n - 1], w)
                h[n] = w


@always_inline
def pw_axis_word(u: Int, points: Int, before: Int, after: Int) -> Int:
    """Word u of an answer (before, points, after) is this word of the same one with the points in front, (points, before,
    after): the curves are evaluated a point at a time, and an interpolator's `axis` puts the points where the data's axis
    was."""
    var row = u // after
    var b = row // points
    return ((row - b * points) * before + b) * after + (u - row * after)
