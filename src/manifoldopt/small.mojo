# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE FUNCTIONS OF A NUMBER THAT A MANIFOLD'S TAPE TAKES OF EIGENVALUES, in 64-bit words (core/d64_words.mojo): `sm_function` and
`sm_slope`, its derivative (manifoldopt/words.mojo MF_*), and `sm_divided`, their divided differences. The factorizations of a matrix of a few
rows that go with them are the leaf manifoldopt/small_factors.mojo.

One thread; no allocation, no state."""
from core.atan_d64 import datan_pos
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_NAN, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, dexp, dfrom_int, dle, dlog, dlt, dmax, dmul, dneg, dsqrt, dsub,
)
from manifoldopt.words import (
    MF_ATANC_ROOT, MF_CLOSE, MF_COS_ROOT, MF_EXP, MF_KNOWN, MF_LOG, MF_RECIP, MF_ROOT_BELOW, MF_SINC_ROOT, MF_SQRT,
)
from usermodel.arith import ucos, usin

comptime _NEAR = D64(0x3F50624DD2F1A9FC)   # 0.001: under it the series of the root functions
comptime _BESIDE = D64(0x3EE0000000000000)  # 2^-17: two eigenvalues this close take the derivative between them
comptime _LEFT = D64(0x3BD0000000000000)    # 2^-66: MF_CLOSE's bound, of a square: a length of 2^-33, about 1e-10


@always_inline
def _series(x: D64, alternate: Bool, slope: Bool) -> D64:
    """Six terms of a root function under 0.001. sin(r) / r = sum (-x)^k / (2 k + 1)!, atan(r) / r = sum (-x)^k / (2 k + 1) (`alternate`),
    x = r^2; `slope`: the derivative in x. The seventh is under 1e-18."""
    var total = D64_ZERO
    var power = D64_ONE     # (-x)^k, or its derivative over -k
    var factorial = D64_ONE
    for k in range(7):  # small-loop(the terms)
        if k > 0:
            factorial = dmul(factorial, dfrom_int((2 * k) * (2 * k + 1)))
        var below = dfrom_int(2 * k + 1) if alternate else factorial
        if slope:
            if k > 0:
                total = dsub(total, ddiv(dmul(dfrom_int(k), power), below))
                power = dmul(power, dneg(x))
        else:
            total = dadd(total, ddiv(power, below))
            power = dmul(power, dneg(x))
    return total


@always_inline
def sm_function(which: Int, x_in: D64) -> D64:
    """The function MF_* at x. A root function takes a number below 0, which rounding leaves of a 0, as 0."""
    var x = x_in
    if which == MF_RECIP:
        return ddiv(D64_ONE, x)
    if which == MF_EXP:
        return dexp(x)
    if which == MF_LOG:
        return dlog(x)
    if which == MF_KNOWN:
        return x if dlt(dabs(x), D64_INF) else D64_ZERO
    if which == MF_CLOSE:
        return D64_ONE if dlt(x, _LEFT) else D64_NAN
    if which == MF_COS_ROOT or which == MF_SINC_ROOT or which == MF_ATANC_ROOT:
        if dle(x, D64_ZERO):
            return D64_ONE
        if which != MF_COS_ROOT and dlt(x, _NEAR):
            return _series(x, which == MF_ATANC_ROOT, False)
    var root = dsqrt(x)
    if which == MF_SQRT:
        return root
    if which == MF_ROOT_BELOW:
        return ddiv(D64_ONE, root)
    if which == MF_COS_ROOT:
        return ucos(root)
    if which == MF_ATANC_ROOT:
        return ddiv(datan_pos(root), root)
    return ddiv(usin(root), root)


@always_inline
def sm_slope(which: Int, x_in: D64, y: D64) -> D64:
    """The derivative of `sm_function` at x, y its value there."""
    var x = x_in
    if which == MF_RECIP:
        return dneg(dmul(y, y))
    if which == MF_EXP:
        return y
    if which == MF_LOG:
        return ddiv(D64_ONE, x)
    if which == MF_KNOWN:
        return D64_ONE if dlt(dabs(x), D64_INF) else D64_ZERO
    if which == MF_CLOSE:
        return D64_ZERO
    if which == MF_SQRT:
        return ddiv(D64_HALF, y)
    if which == MF_ROOT_BELOW:
        return dneg(dmul(D64_HALF, ddiv(y, x)))
    if dlt(x, D64_ZERO):
        x = D64_ZERO
    if which == MF_COS_ROOT:
        return dneg(dmul(D64_HALF, sm_function(MF_SINC_ROOT, x)))
    if dlt(x, _NEAR):
        return _series(x, which == MF_ATANC_ROOT, True)
    var top = ucos(dsqrt(x)) if which == MF_SINC_ROOT else ddiv(D64_ONE, dadd(D64_ONE, x))
    return ddiv(dsub(top, y), dmul(D64_TWO, x))


@always_inline
def sm_divided(which: Int, x: D64, y: D64, fx: D64, fy: D64) -> D64:
    """(f(x) - f(y)) / (x - y), the derivative at the middle where the two are within 2^-17 of each other: the difference keeps about
    eleven digits there, and the middle's derivative errs by the square of their distance."""
    var apart = dsub(x, y)
    var size = dmax(dabs(x), dabs(y))
    if dle(dabs(apart), dmul(size, _BESIDE)):
        var middle = dmul(D64_HALF, dadd(x, y))
        return sm_slope(which, middle, dmul(D64_HALF, dadd(fx, fy)))
    return ddiv(dsub(fx, fy), apart)
