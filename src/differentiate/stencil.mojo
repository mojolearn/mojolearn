# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE STENCILS AND THEIR WEIGHTS (the derivation: docs/families/differentiate.md), in 64-bit words.

With c the factor by which the step h shrinks each iteration and n half the order, iteration i reads
    central      x +- h t_p,  t_p = c^-p,      p = i .. i + n - 1
    one-sided    x, x +- h s_q, s_q = c^(-q/2), q = 2 i .. 2 i + 2 n - 1      (+ to the right, - to the left)
so that each iteration after the first needs two new points. A stencil is iteration 0's with h c^-i for h, and its weights are the same ones: they
are made once a call, on the host, from the derivative at 0 of the interpolating polynomial's basis:
    central      w_p = 1 / (2 t_p) prod_(m != p) t_m^2 / (t_m^2 - t_p^2)       of f(x + h t_p) - f(x - h t_p)
    one-sided    w_q = 1 / s_q prod_(m != q) s_m / (s_m - s_q)                 of f(x +- h s_q) - f(x)
The weight of f(x) is minus the sum of the others, so a sum over differences needs none, and a constant has the derivative 0 exactly.

THE POINTS ARE NUMBERED g = 0, 1, ..: central g = 2 p and 2 p + 1 are x + h t_p and x - h t_p; one-sided g = q. Iteration i reads g = 2 i ..
2 i + 2 n - 1 either way, and a ring of 2 n values holds them at g mod 2 n.

No state, no allocation but the caller's list."""
from core.d64_words import D64, D64_HALF, D64_ONE, D64_ZERO, dadd, ddiv, dmul, dneg, dsqrt, dsub, dw
from differentiate.words import DQ_CENTRAL, DQ_HALF, DQ_SIDED, DQ_TABLE, PI, PW, SIDE_CENTRAL, SIDE_LEFT, dq


def dq_tables(half: Int, maxiter: Int, factor: Float64, mut p: List[Int], mut numbers: List[UInt64]):
    """The steps' fractions s_0 .. (t_p is s_(2 p)) and the two sets of weights behind `numbers`, their places in `p`. Once a
    call: 2 (n + maxiter) divisions and 5 n^2 factors."""
    var c = dw(factor)
    var root = dsqrt(c)
    p[DQ_TABLE] = len(numbers)
    var t = D64_ONE
    for _ in range(half + maxiter):  # small-loop(the iterations' steps)
        numbers.append(t)
        numbers.append(ddiv(t, root))
        t = ddiv(t, c)
    var table = p[DQ_TABLE]
    p[DQ_CENTRAL] = len(numbers)
    for k in range(half):  # small-loop(half the order)
        var own = numbers[table + 2 * k]
        var square = dmul(own, own)
        var w = ddiv(D64_HALF, own)
        for m in range(half):  # small-loop(as above)
            if m != k:
                var other = dmul(numbers[table + 2 * m], numbers[table + 2 * m])
                w = dmul(w, ddiv(other, dsub(other, square)))
        numbers.append(w)
    p[DQ_SIDED] = len(numbers)
    for k in range(2 * half):  # small-loop(the order)
        var own = numbers[table + k]
        var w = ddiv(D64_ONE, own)
        for m in range(2 * half):  # small-loop(as above)
            if m != k:
                w = dmul(w, ddiv(numbers[table + m], dsub(numbers[table + m], own)))
        numbers.append(w)


@always_inline
def dq_moved(prm: PW, spec: PI, side: Int, g: Int, h: D64) -> D64:
    """What point g adds to x."""
    var table = dq(spec, DQ_TABLE)
    if side == SIDE_CENTRAL:
        var off = dmul(h, prm[unsafe_offset=table + g - g % 2])
        return dneg(off) if g % 2 != 0 else off
    var off = dmul(h, prm[unsafe_offset=table + g])
    return dneg(off) if side == SIDE_LEFT else off


@always_inline
def dq_slope(prm: PW, spec: PI, ring: PW, middle: D64, side: Int, h: D64, i: Int) -> D64:
    """Iteration i's estimate from the last 2 n values in `ring`; `middle`: f(x), whose weight in a central stencil is 0."""
    var half = dq(spec, DQ_HALF)
    var total = dmul(middle, D64_ZERO)  # (0, or no number where f(x) is none: as in SciPy, whose sum holds the product)
    if side == SIDE_CENTRAL:
        var weights = dq(spec, DQ_CENTRAL)
        for k in range(half):  # the pairs, the longest step first
            var at = 2 * ((i + k) % half)
            var apart = dsub(ring[unsafe_offset=at], ring[unsafe_offset=at + 1])
            total = dadd(total, dmul(prm[unsafe_offset=weights + k], apart))
    else:
        var weights = dq(spec, DQ_SIDED)
        for k in range(2 * half):  # the points, the longest step first
            var at = (2 * i + k) % (2 * half)
            var apart = dsub(ring[unsafe_offset=at], middle)
            total = dadd(total, dmul(prm[unsafe_offset=weights + k], apart))
        if side == SIDE_LEFT:
            total = dneg(total)
    return ddiv(total, dmul(h, prm[unsafe_offset=dq(spec, DQ_TABLE) + 2 * i]))
