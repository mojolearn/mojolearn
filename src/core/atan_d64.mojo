# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ARC TANGENT AND THE ANGLE OF A POINT over binary64 words, one body for the host and every kernel (lane w752's, moved
here from x_fft/r2r_body.mojo by lane w766 so that core's special functions read it too). No state, no launch."""
from std.memory import bitcast
from core.d64_math import D64_PI
from core.d64_words import (
    D64, D64_NAN, D64_ONE, D64_ZERO, dabs, dadd, ddiv, deq, dgt, disnan, dmul, dneg, dsub,
)

comptime _P0 = bitcast[DType.uint64](Float64(-8.750608600031904122785e-1))
comptime _P1 = bitcast[DType.uint64](Float64(-1.615753718733365076637e1))
comptime _P2 = bitcast[DType.uint64](Float64(-7.500855792314704667340e1))
comptime _P3 = bitcast[DType.uint64](Float64(-1.228866684490136173410e2))
comptime _P4 = bitcast[DType.uint64](Float64(-6.485021904942025371773e1))
comptime _Q0 = bitcast[DType.uint64](Float64(2.485846490142306297962e1))
comptime _Q1 = bitcast[DType.uint64](Float64(1.650270098316988542046e2))
comptime _Q2 = bitcast[DType.uint64](Float64(4.328810604912902668951e2))
comptime _Q3 = bitcast[DType.uint64](Float64(4.853903996359136964868e2))
comptime _Q4 = bitcast[DType.uint64](Float64(1.945506571482613964425e2))
comptime _TAN_3PI8 = bitcast[DType.uint64](Float64(2.41421356237309504880))
comptime _ATAN_MID = bitcast[DType.uint64](Float64(0.66))
comptime _PI_2 = bitcast[DType.uint64](Float64(1.5707963267948966))
comptime _PI_4 = bitcast[DType.uint64](Float64(0.7853981633974483))
comptime _PI_2_LOW = bitcast[DType.uint64](Float64(6.123233995736766e-17))
comptime _PI_4_LOW = bitcast[DType.uint64](Float64(3.061616997868383e-17))


def datan_pos(x: D64) -> D64:
    """atan x, x >= 0 (infinity included): the rational approximation of the Cephes library on [0, 0.66], the other
    arguments brought there by pi / 2 - atan(1 / x) and pi / 4 + atan((x - 1) / (x + 1)); below 2e-16 relative."""
    var base = D64_ZERO
    var low = D64_ZERO
    var u = x
    if dgt(x, _TAN_3PI8):
        base = _PI_2
        low = _PI_2_LOW
        u = dneg(ddiv(D64_ONE, x))
    elif dgt(x, _ATAN_MID):
        base = _PI_4
        low = _PI_4_LOW
        u = ddiv(dsub(x, D64_ONE), dadd(x, D64_ONE))
    var z = dmul(u, u)
    var p = dadd(dmul(_P0, z), _P1)
    p = dadd(dmul(p, z), _P2)
    p = dadd(dmul(p, z), _P3)
    p = dadd(dmul(p, z), _P4)
    var d = dadd(z, _Q0)
    d = dadd(dmul(d, z), _Q1)
    d = dadd(dmul(d, z), _Q2)
    d = dadd(dmul(d, z), _Q3)
    d = dadd(dmul(d, z), _Q4)
    var r = dadd(dmul(u, ddiv(dmul(z, p), d)), u)
    return dadd(base, dadd(r, low))


def datan2_words(y: D64, x: D64) -> D64:
    """The angle of (x, y) in [-pi, pi], as C's atan2 (the sign of a zero y is kept)."""
    if disnan(x) or disnan(y):
        return D64_NAN
    var below = (y >> UInt64(63)) != UInt64(0)
    var left = (x >> UInt64(63)) != UInt64(0)
    var ay = dabs(y)
    var ax = dabs(x)
    var angle: D64
    if deq(ay, D64_ZERO):
        angle = D64_ZERO
    elif deq(ax, D64_ZERO):
        angle = _PI_2
    elif deq(ax, ay):
        angle = _PI_4  # (two infinities included)
    else:
        angle = datan_pos(ddiv(ay, ax))
    if left:
        angle = dsub(D64_PI, angle)
    return dneg(angle) if below else angle
