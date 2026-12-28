# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ROTATIONS AND RIGID TRANSFORMS IN FLOAT64 (lane w1000, 2026-12-28): the mathematics of scipy.spatial.transform, one body for
the host and every kernel, over float64 words (core/d64_words.mojo: Apple's GPU has no float64). A quaternion is (x, y, z, w);
a rotation's matrix acts on column vectors; p q is "q, then p".

Beside astro/attitude.mojo, which is float32 and answers mojolearn.astro's functions with its own fused sums and
thresholds: this one keeps the reference's float64 and its thresholds (1e-3 for the series, 1e-7 for a gimbal lock), so it is
another precision of the same formulas, not a second copy of a body.

THE CHOICES THE REFERENCE LEAVES OPEN, and this library's:
- A quaternion and its negative are one rotation. What a formula answers is kept, sign included, as the reference keeps it.
  Where the reference takes an eigenvector from a library whose sign is not defined (mean), the answer here is the canonical
  one: w > 0, else the first of x, y, z that is not 0 is positive. align_vectors and a matrix that is not orthogonal go
  through a matrix there, so the greatest of the four numbers is positive (`q_as_of_matrix`), as here.
- The rotation nearest a matrix, the mean and the best alignment are one problem: the unit quaternion of the greatest
  eigenvalue of a symmetric 4 x 4 matrix (Davenport's q-method). `eigen4` finds it by Jacobi's rotations in a fixed order.
- An Euler angle that a gimbal lock leaves open is 0, and an angle past pi is taken back by one turn (pi itself stays).

Every sum is added in the order written. Nothing here allocates, launches or keeps state."""
from core.atan_d64 import datan2_words
from core.d64_math import D64_PI, d_horner, dcos_small, dsin_small
from core.d64_words import (
    D64, D64_HALF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dfloor, dfma, dge, dgt, dle, dlt, dmul, dneg, dsqrt, dsub,
    dto_int, dw,
)

comptime _TWO_OVER_PI = dw(0.6366197723675814)
#: pi / 2 in three parts, the first two of 33 bits (Cody and Waite's reduction, as fdlibm has them)
comptime _PIO2_1 = UInt64(0x3FF921FB54400000)
comptime _PIO2_2 = UInt64(0x3DD0B4611A600000)
comptime _PIO2_3 = UInt64(0x3BA3198A2E037073)
comptime D64_DEG = dw(0.017453292519943295)  # pi / 180
comptime D64_RAD = dw(57.29577951308232)  # 180 / pi
comptime D64_TWO_PI = dw(6.283185307179586)
comptime D64_HALF_PI = dw(1.5707963267948966)
comptime _SMALL_ANGLE = dw(1e-3)
comptime _GIMBAL = dw(1e-7)


@always_inline
def num[value: Float64]() -> D64:
    """A number's word, made at compile time: an Apple kernel holds no Float64, a constant's included."""
    comptime word = dw(value)
    return word


@fieldwise_init
struct V3(ImplicitlyCopyable, Movable):
    """A vector's three words."""
    var x: D64
    var y: D64
    var z: D64


@fieldwise_init
struct Q4(ImplicitlyCopyable, Movable):
    """A quaternion's four."""
    var x: D64
    var y: D64
    var z: D64
    var w: D64


@fieldwise_init
struct M3(ImplicitlyCopyable, Movable):
    """A matrix by its rows."""
    var a: V3
    var b: V3
    var c: V3


# ---------------------------------------------------------------- vectors and matrices


@always_inline
def v_dot(p: V3, q: V3) -> D64:
    return dadd(dadd(dmul(p.x, q.x), dmul(p.y, q.y)), dmul(p.z, q.z))


@always_inline
def v_cross(p: V3, q: V3) -> V3:
    return V3(dsub(dmul(p.y, q.z), dmul(p.z, q.y)), dsub(dmul(p.z, q.x), dmul(p.x, q.z)), dsub(dmul(p.x, q.y), dmul(p.y, q.x)))


@always_inline
def v_add(p: V3, q: V3) -> V3:
    return V3(dadd(p.x, q.x), dadd(p.y, q.y), dadd(p.z, q.z))


@always_inline
def v_scale(p: V3, s: D64) -> V3:
    return V3(dmul(p.x, s), dmul(p.y, s), dmul(p.z, s))


@always_inline
def v_neg(p: V3) -> V3:
    return V3(dneg(p.x), dneg(p.y), dneg(p.z))


@always_inline
def v_norm(p: V3) -> D64:
    return dsqrt(v_dot(p, p))


@always_inline
def v_pick(p: V3, k: Int) -> D64:
    return p.x if k == 0 else (p.y if k == 1 else p.z)


@always_inline
def m_rows(m: M3) -> M3:
    """The transpose."""
    return M3(V3(m.a.x, m.b.x, m.c.x), V3(m.a.y, m.b.y, m.c.y), V3(m.a.z, m.b.z, m.c.z))


@always_inline
def m_apply(m: M3, v: V3) -> V3:
    return V3(v_dot(m.a, v), v_dot(m.b, v), v_dot(m.c, v))


@always_inline
def m_product(p: M3, q: M3) -> M3:
    var t = m_rows(q)
    return M3(m_apply(t, p.a), m_apply(t, p.b), m_apply(t, p.c))


@always_inline
def m_plus_skews(v: V3, k1: D64, k2: D64) -> M3:
    """I + k1 S + k2 S S, S the matrix of v's cross product: S S = v v^T - |v|^2 I."""
    var xx = dmul(v.x, v.x)
    var yy = dmul(v.y, v.y)
    var zz = dmul(v.z, v.z)
    var xy = dmul(k2, dmul(v.x, v.y))
    var xz = dmul(k2, dmul(v.x, v.z))
    var yz = dmul(k2, dmul(v.y, v.z))
    var sx = dmul(k1, v.x)
    var sy = dmul(k1, v.y)
    var sz = dmul(k1, v.z)
    return M3(V3(dsub(D64_ONE, dmul(k2, dadd(yy, zz))), dsub(xy, sz), dadd(xz, sy)),
              V3(dadd(xy, sz), dsub(D64_ONE, dmul(k2, dadd(xx, zz))), dsub(yz, sx)),
              V3(dsub(xz, sy), dadd(yz, sx), dsub(D64_ONE, dmul(k2, dadd(xx, yy)))))


# ---------------------------------------------------------------- sine and cosine of a radian


@always_inline
def sin_cos(x: D64) -> SIMD[DType.uint64, 2]:
    """(sin x, cos x) for |x| up to about 1e6: the nearest multiple of pi / 2 taken off in three parts, then the core's
    polynomials (core/d64_math.mojo)."""
    var k = dfloor(dadd(dmul(x, _TWO_OVER_PI), D64_HALF))
    var minus = dneg(k)
    var r = dfma(minus, _PIO2_3, dfma(minus, _PIO2_2, dfma(minus, _PIO2_1, x)))
    var s = dsin_small(r)
    var c = dcos_small(r)
    var turn = dto_int(k) & 3
    if turn == 1:
        return SIMD[DType.uint64, 2](c, dneg(s))
    if turn == 2:
        return SIMD[DType.uint64, 2](dneg(s), dneg(c))
    if turn == 3:
        return SIMD[DType.uint64, 2](dneg(c), s)
    return SIMD[DType.uint64, 2](s, c)


# ---------------------------------------------------------------- quaternions


@always_inline
def q_vector(q: Q4) -> V3:
    return V3(q.x, q.y, q.z)


@always_inline
def q_product(p: Q4, q: Q4) -> Q4:
    var c = v_cross(q_vector(p), q_vector(q))
    return Q4(dadd(dadd(dmul(p.w, q.x), dmul(q.w, p.x)), c.x), dadd(dadd(dmul(p.w, q.y), dmul(q.w, p.y)), c.y),
              dadd(dadd(dmul(p.w, q.z), dmul(q.w, p.z)), c.z),
              dsub(dsub(dsub(dmul(p.w, q.w), dmul(p.x, q.x)), dmul(p.y, q.y)), dmul(p.z, q.z)))


@always_inline
def q_norm(q: Q4) -> D64:
    return dsqrt(dadd(v_dot(q_vector(q), q_vector(q)), dmul(q.w, q.w)))


@always_inline
def q_over(q: Q4, n: D64) -> Q4:
    return Q4(ddiv(q.x, n), ddiv(q.y, n), ddiv(q.z, n), ddiv(q.w, n))


@always_inline
def q_inverse(q: Q4) -> Q4:
    return Q4(dneg(q.x), dneg(q.y), dneg(q.z), q.w)


@always_inline
def q_canonical(q: Q4) -> Q4:
    """Of q and -q the one with w > 0, or with the first of x, y, z that is not 0 positive where w is 0."""
    var turned = dlt(q.w, D64_ZERO)
    if deq(q.w, D64_ZERO):
        turned = dlt(q.x, D64_ZERO)
        if deq(q.x, D64_ZERO):
            turned = dlt(q.y, D64_ZERO)
            if deq(q.y, D64_ZERO):
                turned = dlt(q.z, D64_ZERO)
    return Q4(dneg(q.x), dneg(q.y), dneg(q.z), dneg(q.w)) if turned else q


@always_inline
def q_of_rotvec(v: V3) -> Q4:
    var angle = v_norm(v)
    var sc = sin_cos(dmul(angle, D64_HALF))
    var scale: D64
    if dle(angle, _SMALL_ANGLE):
        var a2 = dmul(angle, angle)
        scale = dadd(dsub(D64_HALF, ddiv(a2, num[48.0]())), ddiv(dmul(a2, a2), num[3840.0]()))
    else:
        scale = ddiv(sc[0], angle)
    return Q4(dmul(v.x, scale), dmul(v.y, scale), dmul(v.z, scale), sc[1])


@always_inline
def q_to_rotvec(given: Q4) -> V3:
    var q = q_canonical(given)
    var angle = dmul(D64_TWO, datan2_words(v_norm(q_vector(q)), q.w))
    var scale: D64
    if dle(angle, _SMALL_ANGLE):
        var a2 = dmul(angle, angle)
        scale = dadd(dadd(D64_TWO, ddiv(a2, num[12.0]())), ddiv(dmul(num[7.0](), dmul(a2, a2)), num[2880.0]()))
    else:
        scale = ddiv(angle, sin_cos(dmul(angle, D64_HALF))[0])
    return v_scale(q_vector(q), scale)


@always_inline
def q_to_matrix(q: Q4) -> M3:
    var x2 = dmul(q.x, q.x)
    var y2 = dmul(q.y, q.y)
    var z2 = dmul(q.z, q.z)
    var w2 = dmul(q.w, q.w)
    var xy = dmul(q.x, q.y)
    var zw = dmul(q.z, q.w)
    var xz = dmul(q.x, q.z)
    var yw = dmul(q.y, q.w)
    var yz = dmul(q.y, q.z)
    var xw = dmul(q.x, q.w)
    return M3(V3(dadd(dsub(dsub(x2, y2), z2), w2), dmul(D64_TWO, dsub(xy, zw)), dmul(D64_TWO, dadd(xz, yw))),
              V3(dmul(D64_TWO, dadd(xy, zw)), dadd(dsub(dsub(y2, x2), z2), w2), dmul(D64_TWO, dsub(yz, xw))),
              V3(dmul(D64_TWO, dsub(xz, yw)), dmul(D64_TWO, dadd(yz, xw)), dadd(dsub(dsub(z2, x2), y2), w2)))


@always_inline
def q_of_orthogonal(m: M3) -> Q4:
    """The quaternion of an orthogonal matrix: from the greatest of m00, m11, m22 and the trace, the first on a tie."""
    var trace = dadd(dadd(m.a.x, m.b.y), m.c.z)
    var which = 0
    var most = m.a.x
    if dgt(m.b.y, most):
        which = 1
        most = m.b.y
    if dgt(m.c.z, most):
        which = 2
        most = m.c.z
    if dgt(trace, most):
        which = 3
    var rest = dsub(D64_ONE, trace)
    var q: Q4
    if which == 0:
        q = Q4(dadd(rest, dmul(D64_TWO, m.a.x)), dadd(m.b.x, m.a.y), dadd(m.c.x, m.a.z), dsub(m.c.y, m.b.z))
    elif which == 1:
        q = Q4(dadd(m.b.x, m.a.y), dadd(rest, dmul(D64_TWO, m.b.y)), dadd(m.c.y, m.b.z), dsub(m.a.z, m.c.x))
    elif which == 2:
        q = Q4(dadd(m.c.x, m.a.z), dadd(m.c.y, m.b.z), dadd(rest, dmul(D64_TWO, m.c.z)), dsub(m.b.x, m.a.y))
    else:
        q = Q4(dsub(m.c.y, m.b.z), dsub(m.a.z, m.c.x), dsub(m.b.x, m.a.y), dadd(D64_ONE, trace))
    return q_over(q, q_norm(q))


@always_inline
def q_as_of_matrix(q: Q4) -> Q4:
    """Of q and -q the one `q_of_orthogonal` answers for the rotation's matrix: its greatest number is positive, the first of
    x, y, z, w on a tie (m00 is 2 x^2 and the trace 2 w^2, each with the same w^2 - x^2 - y^2 - z^2 added)."""
    var most = q.x
    if dgt(dabs(q.y), dabs(most)):
        most = q.y
    if dgt(dabs(q.z), dabs(most)):
        most = q.z
    if dgt(dabs(q.w), dabs(most)):
        most = q.w
    return Q4(dneg(q.x), dneg(q.y), dneg(q.z), dneg(q.w)) if dlt(most, D64_ZERO) else q


@always_inline
def m_determinant(m: M3) -> D64:
    return v_dot(m.a, v_cross(m.b, m.c))


@always_inline
def _near(x: D64, one: Bool) -> Bool:
    """The reference's isclose to the unit matrix: 1e-12, and 1e-5 more on the diagonal."""
    return dle(dabs(dsub(x, D64_ONE) if one else x), num[1.0000001e-5]() if one else num[1e-12]())


@always_inline
def m_is_orthogonal(m: M3) -> Bool:
    return (_near(v_dot(m.a, m.a), True) and _near(v_dot(m.b, m.b), True) and _near(v_dot(m.c, m.c), True)
            and _near(v_dot(m.a, m.b), False) and _near(v_dot(m.a, m.c), False) and _near(v_dot(m.b, m.c), False))


# ---------------------------------------------------------------- the greatest eigenvalue of a symmetric 4 x 4 matrix


struct Eigen4(Movable):
    """`values`: the greatest first, then the others in no order; `q`: the unit eigenvector of the greatest, canonical."""
    var values: Array[D64, 4]
    var q: Q4

    @always_inline
    def __init__(out self, values: Array[D64, 4], q: Q4):
        self.values = values.copy()
        self.q = q


comptime _SWEEPS = 12


@always_inline
def eigen4(k00: D64, k01: D64, k02: D64, k03: D64, k11: D64, k12: D64, k13: D64, k22: D64, k23: D64, k33: D64) -> Eigen4:
    """Jacobi's method: the six pairs in a fixed order, each turned until its entry is 0; at most 12 sweeps (a sweep squares
    the error; five are enough at float64), ending when a whole sweep turned nothing. The lowest place wins a tie of
    eigenvalues, so equal rotations give their own quaternion and not a mixture."""
    var a = Array[D64, 16](fill=D64_ZERO)
    a[0] = k00
    a[1] = k01
    a[2] = k02
    a[3] = k03
    a[4] = k01
    a[5] = k11
    a[6] = k12
    a[7] = k13
    a[8] = k02
    a[9] = k12
    a[10] = k22
    a[11] = k23
    a[12] = k03
    a[13] = k13
    a[14] = k23
    a[15] = k33
    var v = Array[D64, 16](fill=D64_ZERO)
    for k in range(4):  # the unit matrix
        v[5 * k] = D64_ONE
    var turned = True
    for _ in range(_SWEEPS):  # the sweeps
        if not turned:
            break
        turned = False
        for pair in range(6):  # (0,1) (0,2) (0,3) (1,2) (1,3) (2,3)
            var p = 0 if pair < 3 else (1 if pair < 5 else 2)
            var r = pair + 1 if pair < 3 else (pair - 1 if pair < 5 else 3)
            var off = a[4 * p + r]
            var size = dadd(dabs(a[5 * p]), dabs(a[5 * r]))
            if deq(off, D64_ZERO) or deq(dadd(size, dabs(off)), size) and not deq(size, D64_ZERO):
                a[4 * p + r] = D64_ZERO  # (it no longer counts beside the diagonal)
                a[4 * r + p] = D64_ZERO
                continue
            turned = True
            var theta = ddiv(dsub(a[5 * r], a[5 * p]), dmul(D64_TWO, off))
            var t = ddiv(D64_ONE, dadd(dabs(theta), dsqrt(dadd(dmul(theta, theta), D64_ONE))))
            if dlt(theta, D64_ZERO):
                t = dneg(t)
            var c = ddiv(D64_ONE, dsqrt(dadd(dmul(t, t), D64_ONE)))
            var s = dmul(t, c)
            for part in range(3):  # the columns of a, its rows, the columns of v
                for k in range(4):  # the four entries of the two lines
                    var at_p = 4 * p + k if part == 1 else 4 * k + p
                    var at_r = 4 * r + k if part == 1 else 4 * k + r
                    var x = v[at_p] if part == 2 else a[at_p]
                    var y = v[at_r] if part == 2 else a[at_r]
                    var new_p = dsub(dmul(c, x), dmul(s, y))
                    var new_r = dadd(dmul(s, x), dmul(c, y))
                    if part == 2:
                        v[at_p] = new_p
                        v[at_r] = new_r
                    else:
                        a[at_p] = new_p
                        a[at_r] = new_r
    var best = 0
    for k in range(1, 4):  # the greatest
        if dgt(a[5 * k], a[5 * best]):
            best = k
    var values = Array[D64, 4](fill=D64_ZERO)
    values[0] = a[5 * best]
    var at = 1
    for k in range(4):  # the others
        if k != best:
            values[at] = a[5 * k]
            at += 1
    var q = Q4(v[best], v[4 + best], v[8 + best], v[12 + best])
    return Eigen4(values, q_canonical(q_over(q, q_norm(q))))


@always_inline
def nearest_rotation(m: M3) -> Eigen4:
    """The rotation R for which the sum of R's entries times m's is greatest: the nearest one to m (the reference's U V^T, with
    the last column turned where that would be a reflection), and Wahba's problem for m the sum of a b^T."""
    var xx = m.a.x
    var yy = m.b.y
    var zz = m.c.z
    return eigen4(dsub(dsub(xx, yy), zz), dadd(m.a.y, m.b.x), dadd(m.a.z, m.c.x), dsub(m.c.y, m.b.z),
                  dsub(dsub(yy, xx), zz), dadd(m.b.z, m.c.y), dsub(m.a.z, m.c.x),
                  dsub(dsub(zz, xx), yy), dsub(m.b.x, m.a.y), dadd(dadd(xx, yy), zz))


# ---------------------------------------------------------------- Euler and Davenport angles


struct Angles(ImplicitlyCopyable, Movable):
    var first: D64
    var second: D64
    var third: D64
    var locked: Bool

    @always_inline
    def __init__(out self, first: D64, second: D64, third: D64, locked: Bool):
        self.first = first
        self.second = second
        self.third = third
        self.locked = locked


@always_inline
def _one_turn(x: D64) -> D64:
    """x back into [-pi, pi] by one turn."""
    if dlt(x, dneg(D64_PI)):
        return dadd(x, D64_TWO_PI)
    return dsub(x, D64_TWO_PI) if dgt(x, D64_PI) else x


@always_inline
def angles_of(extrinsic: Bool, symmetric: Bool, sign: D64, lamb: D64, a: D64, b: D64, c: D64, d: D64) -> Angles:
    """The reference's _get_angles (Bernardes and Viollet, 2022): the angles in the order of the sequence. The second within
    1e-7 of 0 or of pi is a gimbal lock: the third is then 0."""
    var half_sum = datan2_words(b, a)
    var half_diff = datan2_words(d, c)
    var second = dmul(D64_TWO, datan2_words(dsqrt(dadd(dmul(c, c), dmul(d, d))), dsqrt(dadd(dmul(a, a), dmul(b, b)))))
    var at_zero = dle(dabs(second), _GIMBAL)
    var at_pi = dle(dabs(dsub(second, D64_PI)), _GIMBAL)
    var head: D64  # the angle that extrinsic sequences have first and intrinsic ones last
    var tail: D64
    if at_zero or at_pi:
        # the reference sets the first angle of the sequence, and the last is 0
        var whole = dmul(D64_TWO, half_sum if at_zero else (dneg(half_diff) if extrinsic else half_diff))
        head = whole if extrinsic else D64_ZERO
        tail = D64_ZERO if extrinsic else whole
    else:
        head = dsub(half_sum, half_diff)
        tail = dadd(half_sum, half_diff)
    if not symmetric:
        tail = dmul(tail, sign)
        second = dsub(second, lamb)
    var first = _one_turn(head if extrinsic else tail)
    return Angles(first, _one_turn(second), _one_turn(tail if extrinsic else head), at_zero or at_pi)


@always_inline
def q_pick(q: Q4, k: Int) -> D64:
    return q.x if k == 0 else (q.y if k == 1 else (q.z if k == 2 else q.w))


@always_inline
def q_to_euler(q: Q4, first: Int, second: Int, third: Int, extrinsic: Bool) -> Angles:
    """The angles about the axes `first`, `second`, `third` (0, 1, 2) of the sequence."""
    var i = first if extrinsic else third
    var j = second
    var k = third if extrinsic else first
    var symmetric = i == k
    if symmetric:
        k = 3 - i - j
    var sign = D64_ONE if (i - j) * (j - k) * (k - i) == 2 else dneg(D64_ONE)
    var qk = dmul(q_pick(q, k), sign)
    if symmetric:
        return angles_of(extrinsic, True, sign, D64_HALF_PI, q.w, q_pick(q, i), q_pick(q, j), qk)
    return angles_of(extrinsic, False, sign, D64_HALF_PI, dsub(q.w, q_pick(q, j)), dadd(q_pick(q, i), qk),
                     dadd(q_pick(q, j), q.w), dsub(qk, q_pick(q, i)))


@always_inline
def q_about(axis: Int, angle: D64) -> Q4:
    """The rotation by `angle` about a basis axis."""
    var sc = sin_cos(dmul(angle, D64_HALF))
    return Q4(sc[0] if axis == 0 else D64_ZERO, sc[0] if axis == 1 else D64_ZERO, sc[0] if axis == 2 else D64_ZERO, sc[1])


@always_inline
def q_to_davenport(q: Q4, given1: V3, given2: V3, given3: V3, extrinsic: Bool) -> Angles:
    """The angles about three axes, unit vectors, the second orthogonal to the others."""
    var n1 = given1 if extrinsic else given3
    var n3 = given3 if extrinsic else given1
    var n2 = given2
    var across = v_cross(n1, n2)
    var lamb = datan2_words(v_dot(n3, across), v_dot(n3, n1))
    var turned = dlt(lamb, D64_ZERO)  # (the set of angles that agrees with the Euler ones)
    if turned:
        n2 = v_neg(n2)
        lamb = dneg(lamb)
        across = v_neg(across)
    var sc = sin_cos(dmul(lamb, D64_HALF))
    var moved = q_product(Q4(dmul(sc[0], n2.x), dmul(sc[0], n2.y), dmul(sc[0], n2.z), sc[1]), q)
    var v = q_vector(moved)
    var got = angles_of(extrinsic, False, D64_ONE, lamb, moved.w, v_dot(v, n1), v_dot(v, n2), v_dot(v, across))
    if turned:
        got.second = dneg(got.second)
    return got


# ---------------------------------------------------------------- the coefficients of a rotation vector's calculus
#
# Each is a quotient that is 0 / 0 at the angle n = 0 and loses its digits near it: (n - sin n) / n^3 has an error of about
# 1e-16 / n^2, and the acceleration's two of 1e-16 / n^4, a wrong first digit at n = 1e-4. So up to an angle of 1 (of 1 / 2
# for the cotangent's) each is its Taylor series, cut where the next term is below a float64's last digit there; past it the
# quotient itself. SciPy takes two terms, and only up to 1e-4 (1e-3 in the rigid transforms).
#
#   sin n = sum over j of (-1)^j n^(2j+1) / (2j+1)!        cos n = sum over j of (-1)^j n^(2j) / (2j)!
#   (1 - cos n) / n^2                      = 1/2 - n^2/24 + n^4/720 - ..                     (-1)^m / (2m+2)!
#   (n - sin n) / n^3                      = 1/6 - n^2/120 + n^4/5040 - ..                   (-1)^m / (2m+3)!
#   (2 (1 - cos n) - n sin n) / n^4        = 1/12 - n^2/180 + n^4/6720 - ..                  (-1)^j (2j-2) / (2j)!, j = m + 2
#   (3 sin n - 2 n - n cos n) / n^5        = -1/60 + n^2/1260 - n^4/60480 + ..               (-1)^(j+1) (2j-2) / (2j+1)!, j = m + 2
#   (1 - (n/2) cot(n/2)) / n^2             = 1/12 + n^2/720 + n^4/30240 + ..                 |B(2m+2)| / (2m+2)!, Bernoulli's numbers
#
# The 1/1260, worked out: 3 sin n gives - 3 n^7 / 5040 and - n cos n gives + n^7 / 720, together (- 3 + 7) / 5040 = 1/1260.


@always_inline
def cosine_rest(n: D64, n2: D64) -> D64:
    """(1 - cos n) / n^2."""
    if dle(n2, D64_ONE):
        return d_horner[9, False](n2, num[1.0 / 6402373705728000.0](), num[-1.0 / 20922789888000.0](), num[1.0 / 87178291200.0](),
                                  num[-1.0 / 479001600.0](), num[1.0 / 3628800.0](), num[-1.0 / 40320.0](), num[1.0 / 720.0](),
                                  num[-1.0 / 24.0](), D64_HALF)
    return ddiv(dsub(D64_ONE, sin_cos(n)[1]), n2)


@always_inline
def sine_rest(n: D64, n2: D64) -> D64:
    """(n - sin n) / n^3."""
    if dle(n2, D64_ONE):
        return d_horner[9, False](n2, num[1.0 / 121645100408832000.0](), num[-1.0 / 355687428096000.0](),
                                  num[1.0 / 1307674368000.0](), num[-1.0 / 6227020800.0](), num[1.0 / 39916800.0](),
                                  num[-1.0 / 362880.0](), num[1.0 / 5040.0](), num[-1.0 / 120.0](), num[1.0 / 6.0]())
    return ddiv(dsub(n, sin_cos(n)[0]), dmul(n2, n))


@always_inline
def cotangent_rest(n: D64, n2: D64) -> D64:
    """(1 - (n / 2) cot(n / 2)) / n^2."""
    if dle(n2, num[0.25]()):
        return d_horner[8, False](n2, num[3617.0 / 10670622842880000.0](), num[1.0 / 74724249600.0](), num[691.0 / 1307674368000.0](),
                                  num[1.0 / 47900160.0](), num[1.0 / 1209600.0](), num[1.0 / 30240.0](), num[1.0 / 720.0](),
                                  num[1.0 / 12.0]())
    var sc = sin_cos(dmul(n, D64_HALF))
    return ddiv(dsub(D64_ONE, ddiv(dmul(dmul(D64_HALF, n), sc[1]), sc[0])), n2)


@always_inline
def rate_to_rotvec_dot(v: V3) -> M3:
    """The matrix that turns an angular rate into the rotation vector's derivative: I + S / 2 + k S S."""
    var n = v_norm(v)
    return m_plus_skews(v, D64_HALF, cotangent_rest(n, dmul(n, n)))


@always_inline
def rotvec_dot_to_rate(v: V3) -> M3:
    """Its inverse: I - k1 S + k2 S S."""
    var n = v_norm(v)
    var n2 = dmul(n, n)
    return m_plus_skews(v, dneg(cosine_rest(n, n2)), sine_rest(n, n2))


@always_inline
def acceleration_rest(v: V3, dot: V3) -> V3:
    """The part of the angular acceleration that is quadratic in the rotation vector's derivative."""
    var n = v_norm(v)
    var n2 = dmul(n, n)
    var along = v_dot(v, dot)
    var cp = v_cross(v, dot)
    var k1: D64
    var k2: D64
    if dle(n2, D64_ONE):
        k1 = d_horner[9, False](n2, num[1.0 / 135161222676480000.0](), num[-1.0 / 400148356608000.0](), num[1.0 / 1494484992000.0](),
                                num[-1.0 / 7264857600.0](), num[1.0 / 47900160.0](), num[-1.0 / 453600.0](), num[1.0 / 6720.0](),
                                num[-1.0 / 180.0](), num[1.0 / 12.0]())
        k2 = d_horner[8, False](n2, num[1.0 / 7602818775552000.0](), num[-1.0 / 25406244864000.0](), num[1.0 / 108972864000.0](),
                                num[-1.0 / 622702080.0](), num[1.0 / 4989600.0](), num[-1.0 / 60480.0](),
                                num[1.0 / 1260.0](), num[-1.0 / 60.0]())
    else:
        var sc = sin_cos(n)
        var n4 = dmul(n2, n2)
        k1 = ddiv(dsub(dmul(D64_TWO, dsub(D64_ONE, sc[1])), dmul(n, sc[0])), n4)
        k2 = ddiv(dsub(dsub(dmul(num[3.0](), sc[0]), dmul(D64_TWO, n)), dmul(n, sc[1])), dmul(n4, n))
    var first = v_scale(v_add(v_scale(cp, k1), v_scale(v_cross(v, cp), k2)), along)
    return v_add(first, v_scale(v_cross(dot, cp), sine_rest(n, n2)))


@always_inline
def screw_matrix(v: V3) -> M3:
    """The matrix that takes the translation part of exponential coordinates to the translation: I + k1 S + k2 S S."""
    var n = v_norm(v)
    var n2 = dmul(n, n)
    return m_plus_skews(v, cosine_rest(n, n2), sine_rest(n, n2))


@always_inline
def screw_matrix_inverse(v: V3) -> M3:
    var n = v_norm(v)
    return m_plus_skews(v, dneg(D64_HALF), cotangent_rest(n, dmul(n, n)))
