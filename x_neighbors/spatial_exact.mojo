# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Exact integer predicates of the spatial graphs (lane spatial-1, 2026-11-29).

ROBUST PREDICATES, STATED. Every float32 coordinate is an integer times a power of two (`sp_f32_parts`). The
spatial driver (x_neighbors/spatial_par.mojo) takes the smallest exponent E over the input's nonzero coordinates
and holds each coordinate as the EXACT integer X = v / 2^E (`sp_exact_int`); an input whose coordinates need more
than SP_EXACT_BITS bits that way (more than 2^60 between its largest coordinate and the finest bit of its
smallest) is refused by name, never rounded. Orientation, squared distances and the in-circle determinant are
then evaluated EXACTLY in 256-bit two's-complement integers (`W8`, eight 32-bit limbs; every product is a 32 x
32 -> 64-bit multiply, which every vendor and the host compute exactly): with |X| < 2^60 every difference is
below 2^61, every lifted or cross term below 2^123, every determinant term below 2^246 and the sum below 2^248,
so nothing wraps. The answers are signs of exact integers: the same on NVIDIA, AMD, Apple and the host column,
whatever the order the candidates are visited in.

Nothing here allocates, launches or imports Python; every function inlines into the device items and the host
column alike.
"""
from std.memory import bitcast

comptime W8 = SIMD[DType.uint32, 8]
"""A 256-bit two's-complement integer, limb 0 least significant."""

comptime SP_EXACT_BITS = 60
"""The most bits an exact integer coordinate may take (module note)."""


@always_inline
def w_from_i64(v: Int64) -> W8:
    """The 256-bit value of a signed 64-bit integer (sign-extended)."""
    var u = bitcast[DType.uint64](v)
    var r = W8(0)
    r[0] = (u & UInt64(0xFFFFFFFF)).cast[DType.uint32]()
    r[1] = ((u >> UInt64(32)) & UInt64(0xFFFFFFFF)).cast[DType.uint32]()
    var fill = UInt32(0xFFFFFFFF) if v < Int64(0) else UInt32(0)
    comptime for i in range(2, 8):
        r[i] = fill
    return r


@always_inline
def w_add(a: W8, b: W8) -> W8:
    """a + b modulo 2^256 (exact within the module's bounds)."""
    var r = W8(0)
    var carry = UInt64(0)
    comptime for i in range(8):
        var s = a[i].cast[DType.uint64]() + b[i].cast[DType.uint64]() + carry
        r[i] = (s & UInt64(0xFFFFFFFF)).cast[DType.uint32]()
        carry = s >> UInt64(32)
    return r


@always_inline
def w_neg(a: W8) -> W8:
    """-a (two's complement)."""
    var one = W8(0)
    one[0] = UInt32(1)
    return w_add(~a, one)


@always_inline
def w_sub(a: W8, b: W8) -> W8:
    """a - b."""
    return w_add(a, w_neg(b))


@always_inline
def w_is_neg(a: W8) -> Bool:
    return (a[7] >> UInt32(31)) != UInt32(0)


@always_inline
def w_sign(a: W8) -> Int:
    """-1, 0 or 1."""
    if w_is_neg(a):
        return -1
    var any = UInt32(0)
    comptime for i in range(8):
        any = any | a[i]
    return 1 if any != UInt32(0) else 0


@always_inline
def _w_umul4(a: W8, b: W8) -> W8:
    """|a| * |b| for magnitudes below 2^128 (limbs 0..3), schoolbook over 32-bit limbs: each partial is at most
    (2^32 - 1)^2 + 2 (2^32 - 1) = 2^64 - 1, so the 64-bit accumulator never wraps."""
    var r = W8(0)
    comptime for i in range(4):
        var carry = UInt64(0)
        comptime for j in range(4):
            var t = a[i].cast[DType.uint64]() * b[j].cast[DType.uint64]() + r[i + j].cast[DType.uint64]() + carry
            r[i + j] = (t & UInt64(0xFFFFFFFF)).cast[DType.uint32]()
            carry = t >> UInt64(32)
        r[i + 4] = carry.cast[DType.uint32]()
    return r


@always_inline
def w_mul(a: W8, b: W8) -> W8:
    """a * b for |a|, |b| below 2^128 (every product of this module, module note)."""
    var na = w_is_neg(a)
    var nb = w_is_neg(b)
    var ma = w_neg(a) if na else a
    var mb = w_neg(b) if nb else b
    var p = _w_umul4(ma, mb)
    return w_neg(p) if na != nb else p


@always_inline
def w_mul_i64(a: Int64, b: Int64) -> W8:
    return w_mul(w_from_i64(a), w_from_i64(b))


@always_inline
def sp_orient(ax: Int64, ay: Int64, bx: Int64, by: Int64) -> Int:
    """The sign of the cross product a x b = ax by - ay bx: 1 when b is counterclockwise of a seen from the
    origin, -1 clockwise, 0 collinear. Exact."""
    return w_sign(w_sub(w_mul_i64(ax, by), w_mul_i64(ay, bx)))


@always_inline
def sp_cross(ax: Int64, ay: Int64, bx: Int64, by: Int64) -> W8:
    """a x b, exact."""
    return w_sub(w_mul_i64(ax, by), w_mul_i64(ay, bx))


@always_inline
def sp_sq(ax: Int64, ay: Int64) -> W8:
    """ax^2 + ay^2, exact."""
    return w_add(w_mul_i64(ax, ax), w_mul_i64(ay, ay))


@always_inline
def sp_incircle(qx: Int64, qy: Int64, rx: Int64, ry: Int64, sx: Int64, sy: Int64) -> Int:
    """With the centre point p at the origin and q, r, s relative to it: the sign of

        | qx qy |q|^2 |
        | rx ry |r|^2 |
        | sx sy |s|^2 |

    expanded along its third column. When (p, q, r) is counterclockwise the sign is -1 exactly when s lies
    strictly inside the circle through p, q and r, 0 when s is on it and 1 when outside; clockwise flips it."""
    var cross_rs = sp_cross(rx, ry, sx, sy)
    var cross_qs = sp_cross(qx, qy, sx, sy)
    var cross_qr = sp_cross(qx, qy, rx, ry)
    var e = w_sub(w_mul(sp_sq(qx, qy), cross_rs), w_mul(sp_sq(rx, ry), cross_qs))
    return w_sign(w_add(e, w_mul(sp_sq(sx, sy), cross_qr)))


@always_inline
def sp_sq_lt(ax: Int64, ay: Int64, bx: Int64, by: Int64) -> Int:
    """The sign of |a|^2 - |b|^2, exact."""
    return w_sign(w_sub(sp_sq(ax, ay), sp_sq(bx, by)))


@always_inline
def w_abs_f32(a: W8, shift: Int) -> Float32:
    """|a| * 2^shift as a float32, within a few ulps (a PRUNING bound only, never an output or a decision: the
    driver widens every bound it builds from this by a margin). Saturates to +inf or 0 instead of wrapping."""
    var m = w_neg(a) if w_is_neg(a) else a
    var top = -1
    comptime for i in range(8):
        if m[i] != UInt32(0):
            top = i
    if top < 0:
        return Float32(0)
    var hi = m[top]
    var lo = m[top - 1] if top > 0 else UInt32(0)
    var v = Float32(Int(hi)) * Float32(4294967296.0) + Float32(Int(lo))
    var e = shift + 32 * (top - 1) if top > 0 else shift - 32
    # driver-loop: over at most 8 power-of-two steps (|e| below 2 x 256 + 2 x 160)
    while e > 0:
        var step = min(e, 60)
        v = v * Float32(Int(1) << step)
        e -= step
        if v > Float32(3.0e38):
            return v
    while e < 0:
        var step = min(-e, 60)
        v = v / Float32(Int(1) << step)
        e += step
        if v == Float32(0):
            return v
    return v


@always_inline
def sp_f32_parts(v: Float32) -> Tuple[Int64, Int]:
    """(M, e) with v = M * 2^e exactly, M a signed integer of at most 24 bits (0 for a zero)."""
    var u = bitcast[DType.uint32](v)
    var ef = Int((u >> UInt32(23)) & UInt32(0xFF))
    var mf = Int64(Int(u & UInt32(0x7FFFFF)))
    var m: Int64
    var e: Int
    if ef == 0:
        m = mf
        e = -149
    else:
        m = mf | (Int64(1) << Int64(23))
        e = ef - 150
    if (u >> UInt32(31)) != UInt32(0):
        m = -m
    return (m, e)


@always_inline
def sp_low_bit(v: Float32) -> Int:
    """The exponent of v's lowest set bit (v nonzero and finite)."""
    var parts = sp_f32_parts(v)
    var m = parts[0] if parts[0] >= Int64(0) else -parts[0]
    var e = parts[1]
    # driver-loop: over at most 24 mantissa bits
    while (m & Int64(1)) == Int64(0):
        m = m >> Int64(1)
        e += 1
    return e


@always_inline
def sp_top_bit(v: Float32) -> Int:
    """One more than the exponent of v's highest set bit (v nonzero and finite): |v| < 2^sp_top_bit(v)."""
    var parts = sp_f32_parts(v)
    var m = parts[0] if parts[0] >= Int64(0) else -parts[0]
    var e = parts[1]
    # driver-loop: over at most 24 mantissa bits
    while m > Int64(0):
        m = m >> Int64(1)
        e += 1
    return e


@always_inline
def sp_exact_int(v: Float32, shift: Int) -> Int64:
    """v / 2^shift as an exact integer, for shift <= the exponent of every set bit of v (the driver's E) and
    |v| / 2^shift < 2^SP_EXACT_BITS (the driver's refusal)."""
    var parts = sp_f32_parts(v)
    if parts[0] == Int64(0):
        return Int64(0)
    return parts[0] << Int64(parts[1] - shift)
