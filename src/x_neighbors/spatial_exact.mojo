# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
from checks.numerics import identical_mul, identical_div, identical_sqrt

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
    # w95-census-c (2026-12-14): the scaling by 2^32 pinned (exact either way; pinned so no build fuses it into the
    # add: census sites h_diameter 4/0, sp_host_run SP_WRAP, the spatial_dev sp kernels)
    var v = identical_mul(Float32(Int(hi)), Float32(4294967296.0)) + Float32(Int(lo))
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
    var d = parts[1] - shift
    if d >= 0:
        return parts[0] << Int64(d)
    # smoke-fix-pharm (2026-11-30): M carries trailing zero bits (1.0 is 2^23 * 2^-23), so e can sit below the
    # shift while every SET bit is at or above it (the driver's E is the lowest set bit): shift right by the
    # difference, exactly (the bits dropped are zeros; an arithmetic shift keeps the sign). The left shift by a
    # negative count made every integer coordinate 0 (a 7 x 7 unit grid was refused as repeated points, L40S
    # smoke of 1a2b017793).
    return parts[0] >> Int64(-d)


# ------------------------------------------------------------------ three dimensions (lane spatial-4, 2026-11-29)
# THE 3-D PREDICATES, STATED. The 3-D Delaunay star (x_neighbors/spatial_par.mojo, "3-D DELAUNAY") inverts the
# other points about the centre point p: point j at the exact integer offset d_j = X_j - X_p becomes the
# homogeneous row (d_j, |d_j|^2), the real point d_j / |d_j|^2; p itself becomes the origin row (0, 0, 0, 1).
# Every decision is the sign of a 4 x 4 determinant of such rows (`h_plane` and `h_side`), which is, up to the
# positive factor of the rows' last words, the orientation of four inverted points, and, with no origin row,
# exactly the in-sphere determinant of p and the four original points. With |X| < 2^60 (the same refusal as
# the planar graph) every offset is below 2^61 (2^62 for the walk's one auxiliary row, the tangent point
# d_q + t with |t_i| <= |d_q|), every |d|^2 below 2^124, every 2 x 2 minor below 2^125, every 3 x 3 cofactor
# with the |d|^2 column below 3 2^249 < 2^251 and the one without it below 2^189: all exact in `W8`. A row
# dotted with a plane's cofactors reaches below 4 2^313 < 2^315, exact in the 512-bit `W16`; the collinear
# order test (`h_farther`) reaches below 3 2^374. Signs of exact integers: the same on every vendor and the
# host column, in any visiting order.
comptime W16 = SIMD[DType.uint32, 16]
"""A 512-bit two's-complement integer, limb 0 least significant."""


@always_inline
def w16_add(a: W16, b: W16) -> W16:
    """a + b modulo 2^512 (exact within the bounds above)."""
    var r = W16(0)
    var carry = UInt64(0)
    comptime for i in range(16):
        var s = a[i].cast[DType.uint64]() + b[i].cast[DType.uint64]() + carry
        r[i] = (s & UInt64(0xFFFFFFFF)).cast[DType.uint32]()
        carry = s >> UInt64(32)
    return r


@always_inline
def w16_neg(a: W16) -> W16:
    var one = W16(0)
    one[0] = UInt32(1)
    return w16_add(~a, one)


@always_inline
def w16_sign(a: W16) -> Int:
    """-1, 0 or 1."""
    if (a[15] >> UInt32(31)) != UInt32(0):
        return -1
    var any = UInt32(0)
    comptime for i in range(16):
        any = any | a[i]
    return 1 if any != UInt32(0) else 0


@always_inline
def w_mul_wide(a: W8, b: W8) -> W16:
    """a * b, exact, for any two 256-bit values below 2^255 in magnitude (schoolbook over the 8 x 8 limbs of
    the magnitudes: each partial is at most 2^64 - 1, so the 64-bit accumulator never wraps)."""
    var na = w_is_neg(a)
    var nb = w_is_neg(b)
    var ma = w_neg(a) if na else a
    var mb = w_neg(b) if nb else b
    var r = W16(0)
    comptime for i in range(8):
        var carry = UInt64(0)
        comptime for j in range(8):
            var t = ma[i].cast[DType.uint64]() * mb[j].cast[DType.uint64]() + r[i + j].cast[DType.uint64]() + carry
            r[i + j] = (t & UInt64(0xFFFFFFFF)).cast[DType.uint32]()
            carry = t >> UInt64(32)
        r[i + 8] = carry.cast[DType.uint32]()
    return w16_neg(r) if na != nb else r


@always_inline
def w_bits(a: W8) -> Int:
    """The bit length of |a| (0 for a zero)."""
    var m = w_neg(a) if w_is_neg(a) else a
    var top = -1
    comptime for i in range(8):
        if m[i] != UInt32(0):
            top = i
    if top < 0:
        return 0
    var v = m[top]
    var bits = 0
    # driver-loop: over at most 32 bits of one limb
    while v != UInt32(0):
        v = v >> UInt32(1)
        bits += 1
    return 32 * top + bits


@fieldwise_init
struct HRow(ImplicitlyCopyable, Movable):
    """One homogeneous row of the 3-D star: (x, y, z) an exact integer offset and w its lifted word."""
    var x: Int64
    var y: Int64
    var z: Int64
    var w: W8


@fieldwise_init
struct HPlane(ImplicitlyCopyable, Movable):
    """The cofactors of three rows A, B, C: det(A, B, C, D) = D.x kx + D.y ky + D.z kz + D.w kw for any row D."""
    var kx: W8
    var ky: W8
    var kz: W8
    var kw: W8


@always_inline
def h_point(x: Int64, y: Int64, z: Int64) -> HRow:
    """The inverted row of the offset (x, y, z): (x, y, z, x^2 + y^2 + z^2)."""
    return HRow(x, y, z, w_add(w_add(w_mul_i64(x, x), w_mul_i64(y, y)), w_mul_i64(z, z)))


@always_inline
def h_origin() -> HRow:
    """The row of the centre point itself: the origin (0, 0, 0, 1)."""
    return HRow(Int64(0), Int64(0), Int64(0), w_from_i64(Int64(1)))


@always_inline
def _h_m(ap: Int64, aq: Int64, bp: Int64, bq: Int64) -> W8:
    """The 2 x 2 minor ap bq - aq bp, exact."""
    return w_sub(w_mul_i64(ap, bq), w_mul_i64(aq, bp))


# (h_plane, h_side, h_farther and h_diameter take and return values only, no pointer, so they are ordinary
# functions: the 3-D star calls them from a few dozen sites, and inlining every 512-bit expansion there would
# multiply the kernel's code size; the compiler may still inline them)
def h_plane(a: HRow, b: HRow, c: HRow) -> HPlane:
    """The cofactors of rows a, b, c along a fourth row (HPlane): kx = -det(y, z, w), ky = det(x, z, w),
    kz = -det(x, y, w), kw = det(x, y, z) over the three rows, each 3 x 3 determinant expanded along its
    last column with the 2 x 2 minors of the other two rows."""
    var yz_bc = _h_m(b.y, b.z, c.y, c.z)
    var yz_ac = _h_m(a.y, a.z, c.y, c.z)
    var yz_ab = _h_m(a.y, a.z, b.y, b.z)
    var xz_bc = _h_m(b.x, b.z, c.x, c.z)
    var xz_ac = _h_m(a.x, a.z, c.x, c.z)
    var xz_ab = _h_m(a.x, a.z, b.x, b.z)
    var xy_bc = _h_m(b.x, b.y, c.x, c.y)
    var xy_ac = _h_m(a.x, a.y, c.x, c.y)
    var xy_ab = _h_m(a.x, a.y, b.x, b.y)
    var yzw = w_add(w_sub(w_mul(a.w, yz_bc), w_mul(b.w, yz_ac)), w_mul(c.w, yz_ab))
    var xzw = w_add(w_sub(w_mul(a.w, xz_bc), w_mul(b.w, xz_ac)), w_mul(c.w, xz_ab))
    var xyw = w_add(w_sub(w_mul(a.w, xy_bc), w_mul(b.w, xy_ac)), w_mul(c.w, xy_ab))
    var xyz = w_add(w_sub(w_mul(w_from_i64(a.x), yz_bc), w_mul(w_from_i64(a.y), xz_bc)),
                    w_mul(w_from_i64(a.z), xy_bc))
    return HPlane(w_neg(yzw), xzw, w_neg(xyw), xyz)


def h_side(k: HPlane, d: HRow) -> Int:
    """The sign of det(A, B, C, d) for the plane k of rows A, B, C: 1 when d is on the side the walk calls
    inside, -1 outside, 0 on the plane (the walk orients every face so that the hull is on its >= 0 side)."""
    var s = w16_add(w16_add(w_mul_wide(w_from_i64(d.x), k.kx), w_mul_wide(w_from_i64(d.y), k.ky)),
                    w16_add(w_mul_wide(w_from_i64(d.z), k.kz), w_mul_wide(d.w, k.kw)))
    return w16_sign(s)


@always_inline
def _h_lift(p: Int64, v: W8, q: Int64, u: W8) -> W8:
    """p v - q u (an offset times another row's lifted word, less the converse), exact below 2^187."""
    return w_sub(w_mul(w_from_i64(p), v), w_mul(w_from_i64(q), u))


def h_farther(a: HRow, b: HRow, c: HRow) -> Bool:
    """For three collinear inverted points a, b, c (c on the ray from a through b, the walk's only use): c
    lies strictly beyond b, the sign of (b - a) . (c - b) over the real points, each difference scaled by its
    two positive lifted words: (D_b W_a - D_a W_b) . (D_c W_b - D_b W_c) > 0."""
    var e1x = _h_lift(b.x, a.w, a.x, b.w)
    var e1y = _h_lift(b.y, a.w, a.y, b.w)
    var e1z = _h_lift(b.z, a.w, a.z, b.w)
    var e2x = _h_lift(c.x, b.w, b.x, c.w)
    var e2y = _h_lift(c.y, b.w, b.y, c.w)
    var e2z = _h_lift(c.z, b.w, b.z, c.w)
    var s = w16_add(w16_add(w_mul_wide(e1x, e2x), w_mul_wide(e1y, e2y)), w_mul_wide(e1z, e2z))
    return w16_sign(s) > 0


def h_diameter(k: HPlane, shift: Int) -> Float32:
    """The diameter of the sphere through the centre point that the plane k of three inverted rows stands for,
    times 2^shift (the coordinates' exponent): the sphere |d|^2 kw + d . (kx, ky, kz) = 0 has its centre at
    -(kx, ky, kz) / (2 kw), so its diameter is |(kx, ky, kz)| / |kw|. +inf when kw = 0 (the plane holds the
    origin: the sphere is a plane through the centre point). A PRUNING bound only, within a few ulps (the
    driver widens it by SP_REL_MARGIN), never an output or a decision."""
    var top = w_bits(k.kw)
    if top == 0:
        return bitcast[DType.float32](UInt32(0x7F800000))
    var kw = w_abs_f32(k.kw, -top)
    var kx = w_abs_f32(k.kx, shift - top)
    var ky = w_abs_f32(k.ky, shift - top)
    var kz = w_abs_f32(k.kz, shift - top)
    var s = identical_mul(kx, kx) + identical_mul(ky, ky)
    s = s + identical_mul(kz, kz)
    return identical_div(identical_sqrt(s), kw)
