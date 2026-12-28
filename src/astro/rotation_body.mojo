# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STEPS OF scipy.spatial.transform (lane w1000, 2026-12-28): item t of a step over the arrays of one call.
`RotationBody.item[STEP]` is run by core/step_run.mojo `StepRun`, a thread an item on a GPU column and over the host's cores
on the CPU column; astro/rotation_run.mojo issues the steps. The mathematics is astro/rotation_math.mojo's.

THE ARRAYS are float64 words. The int32 words are: RT_ERROR, the lowest item that found something to refuse; RT_LOCKED, 1 when
an Euler angle met a gimbal lock; THE GRID, the shape that the operands broadcast to and each one's stride along its axes
(an operand of one rotation has strides of 0), in items of the operand, not words; then a step's own.

`StepInts`: a0, a1, a2 the operands' places, a3 the answer's, a4 .. a7 the step's own, said at each step.

THE SUMS over many rotations (mean, align_vectors) are taken in parts of RT_FOLD and the parts' sums again in such parts, in
their order, until one is left: a fixed tree, the same on every column. THE SPLINE'S SYSTEM, one 3 x 3 block row a
rotation, is solved by cyclic reduction: a round takes every second row that is left into its neighbours. No state."""
from std.atomic import Atomic
from astro.rotation_math import (
    Angles, D64_DEG, D64_RAD, D64_TWO_PI, M3, Q4, V3, acceleration_rest, eigen4, m_apply, m_determinant, m_is_orthogonal,
    m_product, m_rows, nearest_rotation, num, q_about, q_canonical, q_inverse, q_norm, q_of_orthogonal, q_of_rotvec, q_over,
    q_product, q_to_davenport, q_to_euler, q_to_matrix, q_to_rotvec, q_vector, rate_to_rotvec_dot, rotvec_dot_to_rate,
    screw_matrix, screw_matrix_inverse, sin_cos, v_add, v_cross, v_dot, v_neg, v_norm, v_pick, v_scale,
)
from core.atan_d64 import datan2_words
from core.d64_math import D64_PI
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dfrom_int, dge, dgt, dle, dlog, dlt, dmax, dmul, dneg, dsqrt,
    dsub,
)
from core.philox import philox4x32_10
from core.step_run import StepBody, StepInts

comptime RT_ERROR = 0
comptime RT_LOCKED = 1
comptime RT_GRID = 2
comptime RT_AXES = 7  # the most leading axes
comptime RT_OWN = RT_GRID + 1 + 4 * RT_AXES  # the step's own words, after the grid of three operands
comptime RT_NO_ERROR = Int32(2147483647)
comptime RT_FOLD = 64

comptime RT_FROM_QUAT = 0  # a4 normalize, a5 scalar_first
comptime RT_FROM_MATRIX = 1  # a4 assume_valid
comptime RT_FROM_ROTVEC = 2  # a4 degrees
comptime RT_FROM_MRP = 3
comptime RT_FROM_EULER = 4  # a4 the axes, how many; a5 them in base 4, the first lowest; a6 intrinsic; a7 degrees
comptime RT_FROM_DAVENPORT = 5  # the axes, the angles; a4 how many axes, a5 extrinsic, a6 degrees
comptime RT_AS_QUAT = 6  # a4 canonical, a5 scalar_first
comptime RT_AS_MATRIX = 7
comptime RT_AS_ROTVEC = 8  # a4 degrees
comptime RT_AS_MRP = 9
comptime RT_AS_EULER = 10  # a5, a6, a7 as RT_FROM_EULER
comptime RT_AS_DAVENPORT = 11  # the rotation, the axes; a5 extrinsic, a6 degrees
comptime RT_MULTIPLY = 12
comptime RT_INVERSE = 13
comptime RT_POWER = 14  # a1 the exponent's place
comptime RT_MAGNITUDE = 15
comptime RT_APPROX = 16  # a2 the tolerance's place; the answer 1.0 or 0.0
comptime RT_APPLY = 17  # the rotations, the vectors; a4 inverse
comptime RT_REDUCE = 18  # the rotations, the left and the right ones; a4, a5 how many of these; a6 the int32 place of the choices
comptime RT_GROUP = 19  # a4 the order, a5 the axis; items from the order on are the half turns of a dihedral group
comptime RT_IDENTITY = 20  # a4 1 for a 4 x 4 matrix
comptime RT_RANDOM = 21  # a4 the seed
comptime RT_MEAN_PART = 22  # a1 the weights' place or -1, a4 the entries of a mean, a5 1 for rigid transforms
comptime RT_SUM_PART = 23  # a0 the sums, a4 the sums of a group, a5 the words of one
comptime RT_MEAN_END = 24  # a0 the sums, a5 1 for rigid transforms
comptime RT_ALIGN_PART = 25  # a, b; a2 the weights' place or -1, a4 the vectors
comptime RT_ALIGN_END = 26  # a0 the sums, a4 the vectors; the answer: the quaternion, the distance, the sensitivity
comptime RT_ALIGN_FIRST = 27  # a, b, a4 the vector that is aligned exactly; the answer: a quaternion
comptime RT_ALIGN_TURN_PART = 28  # a, b, the weights; a4 the vectors, a5 the first alignment's place, a6 the exact vector
comptime RT_ALIGN_TURN = 29  # a0 the sums, a1 a's place, a5 the first alignment's place, a6 the exact vector
comptime RT_REST_PART = 30  # a, b, the weights; a4 the vectors, a5 the alignment's place, a6 the vector not counted, or -1
comptime RT_SLERP = 31  # the times, the rotations, the times asked for; a4 how many times
comptime RT_SPLINE_START = 32  # the times, the rotations; a2 the rotation vectors', a3 the rates' place
comptime RT_SPLINE_SYSTEM = 33  # the times, the rotation vectors, the rates; a3 the system's place, a4 the rotations, a5 the first rate's
comptime RT_SPLINE_FORWARD = 34  # a3 the system's place, a4 its rows, a5 the distance of a row's neighbours
comptime RT_SPLINE_BACK = 35  # a2 the solution's place, a3, a4, a5 as before
comptime RT_SPLINE_MOVED = 36  # a2 the solution's place, a3 the rates'
comptime RT_SPLINE_COEFFICIENTS = 37  # the times, the rotation vectors, the rates; a4 the rotations, a5 the first rate's place
comptime RT_SPLINE_AT = 38  # the times, the coefficients, the times asked for; a4 the rotations, a5 the order, a6 the rotations' place
comptime RT_RIGID = 39  # the rotations' place or -1, the translations' or -1
comptime RT_RIGID_FROM_MATRIX = 40  # a4 normalize; RT_OWN the lowest matrix whose last row is not 0, 0, 0, 1
comptime RT_RIGID_FROM_EXP = 41
comptime RT_RIGID_AS_EXP = 42
comptime RT_RIGID_FROM_DUAL = 43  # a4 scalar_first
comptime RT_RIGID_AS_DUAL = 44  # a4 scalar_first
comptime RT_RIGID_SPLIT = 45  # the answer: the translations at a3, the quaternions at a4
comptime RT_RIGID_MULTIPLY = 46
comptime RT_RIGID_INVERSE = 47
comptime RT_RIGID_APPLY = 48  # a4 inverse
comptime RT_RIGID_POWER = 49  # a1 the exponent's place
comptime RT_WEIGHTS = 50  # RT_ERROR the lowest negative one; RT_OWN the lowest infinite one, RT_LOCKED the highest and 1
comptime RT_TIMES = 51  # RT_ERROR the lowest that is not below the next
comptime RT_CLEAR = 52  # RT_LOCKED back to 0

#: the words of a row of the spline's system: the block before the diagonal, the diagonal one, the one after, the right side
comptime RT_ROW = 30
comptime RT_MEAN_WORDS = 14  # the 10 sums of the quaternions' products, a transform's 3 of its translation, the weights'
comptime RT_ALIGN_WORDS = 11
comptime RT_ALIGN_ANSWER = 14
comptime _DRAW = UInt32(0x524F5441)
comptime _TWO_POW_M53 = UInt64(0x3CA0000000000000)
comptime _SPLINE_TOL = num[1e-9]()


@always_inline
def grid_at[oi: MutOrigin, //](t: Int, which: Int, i: MutPointer[Int32, oi]) -> Int:
    """The item of operand `which` that broadcasts to item t of the grid."""
    var rest = t
    var at = 0
    for k in range(Int(i.unsafe_load(RT_GRID)) - 1, -1, -1):  # the grid's axes
        var extent = Int(i.unsafe_load(RT_GRID + 1 + k))
        at += (rest % extent) * Int(i.unsafe_load(RT_GRID + 1 + RT_AXES * (which + 1) + k))
        rest = rest // extent
    return at


@always_inline
def _v[ou: MutOrigin, //](u: MutPointer[UInt64, ou], at: Int, step: Int = 1) -> V3:
    return V3(u.unsafe_load(at), u.unsafe_load(at + step), u.unsafe_load(at + 2 * step))


@always_inline
def _put_v[ou: MutOrigin, //](u: MutPointer[UInt64, ou], at: Int, v: V3, step: Int = 1):
    u.unsafe_store(at, v.x)
    u.unsafe_store(at + step, v.y)
    u.unsafe_store(at + 2 * step, v.z)


@always_inline
def _q[ou: MutOrigin, //](u: MutPointer[UInt64, ou], at: Int, scalar_first: Bool = False) -> Q4:
    if scalar_first:
        return Q4(u.unsafe_load(at + 1), u.unsafe_load(at + 2), u.unsafe_load(at + 3), u.unsafe_load(at))
    return Q4(u.unsafe_load(at), u.unsafe_load(at + 1), u.unsafe_load(at + 2), u.unsafe_load(at + 3))


@always_inline
def _put_q[ou: MutOrigin, //](u: MutPointer[UInt64, ou], at: Int, q: Q4, scalar_first: Bool = False):
    var first = 1 if scalar_first else 0
    u.unsafe_store(at + first, q.x)
    u.unsafe_store(at + first + 1, q.y)
    u.unsafe_store(at + first + 2, q.z)
    u.unsafe_store(at + (0 if scalar_first else 3), q.w)


@always_inline
def _m[ou: MutOrigin, //](u: MutPointer[UInt64, ou], at: Int, width: Int = 3) -> M3:
    """A 3 x 3 matrix in rows of `width` words."""
    return M3(_v(u, at), _v(u, at + width), _v(u, at + 2 * width))


@always_inline
def _put_m[ou: MutOrigin, //](u: MutPointer[UInt64, ou], at: Int, m: M3, width: Int = 3):
    _put_v(u, at, m.a)
    _put_v(u, at + width, m.b)
    _put_v(u, at + 2 * width, m.c)


@always_inline
def _put_rigid[ou: MutOrigin, //](u: MutPointer[UInt64, ou], at: Int, m: M3, v: V3):
    _put_m(u, at, m, 4)
    _put_v(u, at + 3, v, 4)
    _put_v(u, at + 12, V3(D64_ZERO, D64_ZERO, D64_ZERO))
    u.unsafe_store(at + 15, D64_ONE)


@always_inline
def _in_order(axes: Int, k: Int) -> Int:
    return (axes >> (2 * k)) & 3


@always_inline
def _put_angles[ou: MutOrigin, oi: MutOrigin, //](u: MutPointer[UInt64, ou], i: MutPointer[Int32, oi], at: Int, g: Angles, degrees: Bool):
    var v = V3(g.first, g.second, g.third)
    _put_v(u, at, v_scale(v, D64_RAD) if degrees else v)
    if g.locked:
        _ = Atomic.max(i.unsafe_offset(RT_LOCKED), Int32(1))


@always_inline
def _segment[ou: MutOrigin, //](u: MutPointer[UInt64, ou], times: Int, count: Int, x: D64, closed_below: Bool) -> Int:
    """The segment 0 .. count - 2 that holds x: the last time at or before it, or, `closed_below`, strictly before it."""
    var lo = 0
    var hi = count - 1
    while hi - lo > 1:  # the search
        var mid = (lo + hi) // 2
        var here = u.unsafe_load(times + mid)
        if dlt(here, x) or (not closed_below and deq(here, x)):
            lo = mid
        else:
            hi = mid
    return lo


@always_inline
def _inverse_times(m: M3, v: V3) -> V3:
    """The solution of m x = v by the cofactors of m."""
    var p = v_cross(m.b, m.c)
    var q = v_cross(m.c, m.a)
    var r = v_cross(m.a, m.b)
    var over = ddiv(D64_ONE, v_dot(m.a, p))
    return v_scale(v_add(v_add(v_scale(p, v.x), v_scale(q, v.y)), v_scale(r, v.z)), over)


@always_inline
def _over_block(a: M3, d: M3) -> M3:
    """- a d^-1: each row r of the answer has r d = - a's row, so d^T r = - it."""
    var t = m_rows(d)
    return M3(_inverse_times(t, v_neg(a.a)), _inverse_times(t, v_neg(a.b)), _inverse_times(t, v_neg(a.c)))


@always_inline
def _m_add(p: M3, q: M3) -> M3:
    return M3(v_add(p.a, q.a), v_add(p.b, q.b), v_add(p.c, q.c))


@always_inline
def _m_scale(p: M3, s: D64) -> M3:
    return M3(v_scale(p.a, s), v_scale(p.b, s), v_scale(p.c, s))


@always_inline
def _unit_draw(w: UInt32, more: UInt32) -> D64:
    """A number in (0, 1): 53 bits, moved up by one so that a logarithm is finite."""
    var whole = (Int(w >> 5) << 26) | Int(more >> 6)
    return dmul(dfrom_int(whole + 1 if whole < (1 << 53) - 1 else whole), _TWO_POW_M53)


@always_inline
def _normals(t: Int, half: Int, seed: Int) -> SIMD[DType.uint64, 2]:
    """Two normal numbers (Box and Muller) from the counter (t, half) of the seed's stream."""
    var ctr = SIMD[DType.uint32, 4](UInt32(t & 0xFFFFFFFF), UInt32((t >> 32) & 0x7FFFFFFF), UInt32(half), _DRAW)
    var key = SIMD[DType.uint32, 2](UInt32(seed & 0xFFFFFFFF), UInt32((seed >> 32) & 0x7FFFFFFF))
    var w = philox4x32_10(ctr, key)
    var size = dsqrt(dneg(dmul(D64_TWO, dlog(_unit_draw(w[0], w[1])))))
    var sc = sin_cos(dmul(D64_TWO_PI, _unit_draw(w[2], w[3])))
    return SIMD[DType.uint64, 2](dmul(size, sc[0]), dmul(size, sc[1]))


@always_inline
def _q_power(q: Q4, n: D64) -> Q4:
    if deq(n, D64_ZERO):
        return Q4(D64_ZERO, D64_ZERO, D64_ZERO, D64_ONE)
    if deq(n, D64_ONE):
        return q
    if deq(n, dneg(D64_ONE)):
        return q_inverse(q)
    return q_of_rotvec(v_scale(q_to_rotvec(q), n))


struct RotationBody(StepBody):
    @staticmethod
    @always_inline
    def item[oi: MutOrigin, ou: MutOrigin, //, STEP: Int](
        t: Int, q: StepInts, i: MutPointer[Int32, oi], u: MutPointer[UInt64, ou]
    ):
        """Item t of a step (module note)."""
        comptime if STEP == RT_FROM_QUAT:
            var got = _q(u, q.a0 + 4 * t, q.a5 != 0)
            if q.a4 != 0:
                var n = q_norm(got)
                if deq(n, D64_ZERO):
                    _ = Atomic.min(i.unsafe_offset(RT_ERROR), Int32(t))
                got = q_over(got, n)
            _put_q(u, q.a3 + 4 * t, got)
        elif STEP == RT_FROM_MATRIX or STEP == RT_RIGID_FROM_MATRIX:
            comptime width = 3 if STEP == RT_FROM_MATRIX else 4
            var at = q.a0 + width * width * t
            var m = _m(u, at, width)
            comptime if STEP == RT_RIGID_FROM_MATRIX:
                if not (deq(u.unsafe_load(at + 12), D64_ZERO) and deq(u.unsafe_load(at + 13), D64_ZERO)
                        and deq(u.unsafe_load(at + 14), D64_ZERO) and deq(u.unsafe_load(at + 15), D64_ONE)):
                    _ = Atomic.min(i.unsafe_offset(RT_OWN), Int32(t))  # (the last row: a word of its own)
            var plain = q.a4 != 0 if STEP == RT_FROM_MATRIX else q.a4 == 0
            var got = Q4(D64_ZERO, D64_ZERO, D64_ZERO, D64_ONE)
            if not plain and dle(m_determinant(m), D64_ZERO):
                _ = Atomic.min(i.unsafe_offset(RT_ERROR), Int32(t))
            elif STEP == RT_FROM_MATRIX or not plain:
                if plain or m_is_orthogonal(m):
                    got = q_of_orthogonal(m)
                else:
                    got = nearest_rotation(m).q
            comptime if STEP == RT_FROM_MATRIX:
                _put_q(u, q.a3 + 4 * t, got)
            else:
                _put_rigid(u, q.a3 + 16 * t, m if plain else q_to_matrix(got), _v(u, at + 3, 4))
        elif STEP == RT_FROM_ROTVEC:
            var v = _v(u, q.a0 + 3 * t)
            _put_q(u, q.a3 + 4 * t, q_of_rotvec(v_scale(v, D64_DEG) if q.a4 != 0 else v))
        elif STEP == RT_FROM_MRP:
            var v = _v(u, q.a0 + 3 * t)
            var n = dadd(v_dot(v, v), D64_ONE)
            _put_q(u, q.a3 + 4 * t, Q4(ddiv(dmul(D64_TWO, v.x), n), ddiv(dmul(D64_TWO, v.y), n), ddiv(dmul(D64_TWO, v.z), n),
                                       ddiv(dsub(D64_TWO, n), n)))
        elif STEP == RT_FROM_EULER:
            var got = Q4(D64_ZERO, D64_ZERO, D64_ZERO, D64_ONE)
            for k in range(q.a4):  # the sequence's axes
                var angle = u.unsafe_load(q.a0 + q.a4 * t + k)
                var turn = q_about(_in_order(q.a5, k), dmul(angle, D64_DEG) if q.a7 != 0 else angle)
                if k == 0:
                    got = turn
                else:
                    got = q_product(got if q.a6 != 0 else turn, turn if q.a6 != 0 else got)
            _put_q(u, q.a3 + 4 * t, got)
        elif STEP == RT_FROM_DAVENPORT:
            var axes = q.a0 + 3 * q.a4 * grid_at(t, 0, i)
            var angles = q.a1 + q.a4 * grid_at(t, 1, i)
            var got = Q4(D64_ZERO, D64_ZERO, D64_ZERO, D64_ONE)
            var before = V3(D64_ZERO, D64_ZERO, D64_ZERO)
            for k in range(q.a4):  # the axes
                var axis = _v(u, axes + 3 * k)
                axis = v_scale(axis, ddiv(D64_ONE, v_norm(axis)))
                if not dle(dabs(v_dot(before, axis)), num[1e-7]()):
                    _ = Atomic.min(i.unsafe_offset(RT_ERROR), Int32(t))
                before = axis
                var angle = u.unsafe_load(angles + k)
                var turn = q_of_rotvec(v_scale(axis, dmul(angle, D64_DEG) if q.a6 != 0 else angle))
                got = q_product(turn if q.a5 != 0 else got, got if q.a5 != 0 else turn)
            _put_q(u, q.a3 + 4 * t, got)
        elif STEP == RT_AS_QUAT:
            var got = _q(u, q.a0 + 4 * t)
            _put_q(u, q.a3 + 4 * t, q_canonical(got) if q.a4 != 0 else got, q.a5 != 0)
        elif STEP == RT_AS_MATRIX:
            _put_m(u, q.a3 + 9 * t, q_to_matrix(_q(u, q.a0 + 4 * t)))
        elif STEP == RT_AS_ROTVEC:
            var v = q_to_rotvec(_q(u, q.a0 + 4 * t))
            _put_v(u, q.a3 + 3 * t, v_scale(v, D64_RAD) if q.a4 != 0 else v)
        elif STEP == RT_AS_MRP:
            var got = _q(u, q.a0 + 4 * t)
            if dlt(got.w, D64_ZERO):
                got = Q4(dneg(got.x), dneg(got.y), dneg(got.z), dneg(got.w))
            var n = dadd(D64_ONE, got.w)
            _put_v(u, q.a3 + 3 * t, V3(ddiv(got.x, n), ddiv(got.y, n), ddiv(got.z, n)))
        elif STEP == RT_AS_EULER:
            var g = q_to_euler(_q(u, q.a0 + 4 * t), _in_order(q.a5, 0), _in_order(q.a5, 1), _in_order(q.a5, 2), q.a6 == 0)
            _put_angles(u, i, q.a3 + 3 * t, g, q.a7 != 0)
        elif STEP == RT_AS_DAVENPORT:
            var axes = q.a1 + 9 * grid_at(t, 1, i)
            var n1 = _v(u, axes)
            var n2 = _v(u, axes + 3)
            var n3 = _v(u, axes + 6)
            n1 = v_scale(n1, ddiv(D64_ONE, v_norm(n1)))
            n2 = v_scale(n2, ddiv(D64_ONE, v_norm(n2)))
            n3 = v_scale(n3, ddiv(D64_ONE, v_norm(n3)))
            if not (dlt(dabs(v_dot(n1, n2)), num[1e-7]()) and dlt(dabs(v_dot(n2, n3)), num[1e-7]())):
                _ = Atomic.min(i.unsafe_offset(RT_ERROR), Int32(t))
            _put_angles(u, i, q.a3 + 3 * t, q_to_davenport(_q(u, q.a0 + 4 * grid_at(t, 0, i)), n1, n2, n3, q.a5 != 0), q.a6 != 0)
        elif STEP == RT_MULTIPLY:
            _put_q(u, q.a3 + 4 * t, q_product(_q(u, q.a0 + 4 * grid_at(t, 0, i)), _q(u, q.a1 + 4 * grid_at(t, 1, i))))
        elif STEP == RT_INVERSE:
            _put_q(u, q.a3 + 4 * t, q_inverse(_q(u, q.a0 + 4 * t)))
        elif STEP == RT_POWER:
            _put_q(u, q.a3 + 4 * t, _q_power(_q(u, q.a0 + 4 * t), u.unsafe_load(q.a1)))
        elif STEP == RT_MAGNITUDE or STEP == RT_APPROX:
            var got = _q(u, q.a0 + 4 * (t if STEP == RT_MAGNITUDE else grid_at(t, 0, i)))
            comptime if STEP == RT_APPROX:
                got = q_product(_q(u, q.a1 + 4 * grid_at(t, 1, i)), q_inverse(got))
            var angle = dmul(D64_TWO, datan2_words(v_norm(q_vector(got)), dabs(got.w)))
            comptime if STEP == RT_APPROX:
                angle = D64_ONE if dlt(angle, u.unsafe_load(q.a2)) else D64_ZERO
            u.unsafe_store(q.a3 + t, angle)
        elif STEP == RT_APPLY:
            var m = q_to_matrix(_q(u, q.a0 + 4 * grid_at(t, 0, i)))
            _put_v(u, q.a3 + 3 * t, m_apply(m_rows(m) if q.a4 != 0 else m, _v(u, q.a1 + 3 * grid_at(t, 1, i))))
        elif STEP == RT_REDUCE:
            var p = _q(u, q.a0 + 4 * t)
            var most = dneg(D64_ONE)
            var best = 0
            for k in range(q.a4 * q.a5):  # the pairs of a left and a right rotation
                var left = _q(u, q.a1 + 4 * (k // q.a5))
                var right = _q(u, q.a2 + 4 * (k % q.a5))
                var w = dabs(q_product(left, q_product(p, right)).w)
                if dgt(w, most):
                    most = w
                    best = k
            var l = best // q.a5
            var r = best % q.a5
            i.unsafe_store(q.a6 + 2 * t, Int32(l))
            i.unsafe_store(q.a6 + 2 * t + 1, Int32(r))
            _put_q(u, q.a3 + 4 * t, q_product(_q(u, q.a1 + 4 * l), q_product(p, _q(u, q.a2 + 4 * r))))
        elif STEP == RT_GROUP:
            var k = t % q.a4
            # the rotation by k / n of a turn about the axis (w below 0 past half a turn, as the reference's), or half a turn
            # about an axis across it, k / n of half a turn on
            var sc = sin_cos(ddiv(dmul(D64_PI, dfrom_int(k)), dfrom_int(q.a4)))
            var got = Q4(sc[0], D64_ZERO, D64_ZERO, sc[1]) if t < q.a4 else Q4(D64_ZERO, sc[1], sc[0], D64_ZERO)
            if q.a5 == 1:
                got = Q4(got.z, got.x, got.y, got.w)
            elif q.a5 == 2:
                got = Q4(got.y, got.z, got.x, got.w)
            _put_q(u, q.a3 + 4 * t, got)
        elif STEP == RT_IDENTITY:
            var none = V3(D64_ZERO, D64_ZERO, D64_ZERO)
            if q.a4 != 0:
                _put_rigid(u, q.a3 + 16 * t, M3(V3(D64_ONE, D64_ZERO, D64_ZERO), V3(D64_ZERO, D64_ONE, D64_ZERO), V3(D64_ZERO, D64_ZERO, D64_ONE)), none)
            else:
                _put_q(u, q.a3 + 4 * t, Q4(D64_ZERO, D64_ZERO, D64_ZERO, D64_ONE))
        elif STEP == RT_RANDOM:
            var first = _normals(t, 0, q.a4)
            var second = _normals(t, 1, q.a4)
            var got = Q4(first[0], first[1], second[0], second[1])
            _put_q(u, q.a3 + 4 * t, q_over(got, q_norm(got)))
        elif STEP == RT_MEAN_PART:
            var parts = (q.a4 + RT_FOLD - 1) // RT_FOLD
            var group = t // parts
            var part = t - group * parts
            var sums = Array[D64, RT_MEAN_WORDS](fill=D64_ZERO)
            for r in range(part * RT_FOLD, min((part + 1) * RT_FOLD, q.a4)):  # the part's rotations
                var cell = group * q.a4 + r
                var at = grid_at(cell, 0, i)
                var w = D64_ONE if q.a1 < 0 else u.unsafe_load(q.a1 + grid_at(cell, 1, i))
                var p: Q4
                if q.a5 != 0:
                    p = q_of_orthogonal(_m(u, q.a0 + 16 * at, 4))
                    var v = _v(u, q.a0 + 16 * at + 3, 4)
                    for k in range(3):  # the translation
                        sums[10 + k] = dadd(sums[10 + k], dmul(w, v_pick(v, k)))
                    sums[13] = dadd(sums[13], w)
                else:
                    p = _q(u, q.a0 + 4 * at)
                var words = Array[D64, 4](fill=D64_ZERO)
                words[0] = p.x
                words[1] = p.y
                words[2] = p.z
                words[3] = p.w
                var s = 0
                for j in range(4):  # the products x x, x y, .., w w
                    for k in range(j, 4):
                        sums[s] = dadd(sums[s], dmul(dmul(w, words[j]), words[k]))
                        s += 1
            for k in range(RT_MEAN_WORDS):
                u.unsafe_store(q.a3 + RT_MEAN_WORDS * t + k, sums[k])
        elif STEP == RT_SUM_PART:
            var parts = (q.a4 + RT_FOLD - 1) // RT_FOLD
            var group = t // parts
            var part = t - group * parts
            for k in range(q.a5):  # the words of a sum
                var total = D64_ZERO
                for r in range(part * RT_FOLD, min((part + 1) * RT_FOLD, q.a4)):  # the part's sums
                    total = dadd(total, u.unsafe_load(q.a0 + (group * q.a4 + r) * q.a5 + k))
                u.unsafe_store(q.a3 + t * q.a5 + k, total)
        elif STEP == RT_MEAN_END:
            var k = q.a0 + RT_MEAN_WORDS * t
            var got = eigen4(u.unsafe_load(k), u.unsafe_load(k + 1), u.unsafe_load(k + 2), u.unsafe_load(k + 3), u.unsafe_load(k + 4),
                             u.unsafe_load(k + 5), u.unsafe_load(k + 6), u.unsafe_load(k + 7), u.unsafe_load(k + 8), u.unsafe_load(k + 9)).q
            if q.a5 != 0:
                var n = u.unsafe_load(k + 13)
                var v = _v(u, k + 10)
                _put_rigid(u, q.a3 + 16 * t, q_to_matrix(got), V3(ddiv(v.x, n), ddiv(v.y, n), ddiv(v.z, n)))
            else:
                _put_q(u, q.a3 + 4 * t, got)
        elif STEP == RT_ALIGN_PART:
            var sums = Array[D64, RT_ALIGN_WORDS](fill=D64_ZERO)
            for r in range(t * RT_FOLD, min((t + 1) * RT_FOLD, q.a4)):  # the part's pairs
                var a = _v(u, q.a0 + 3 * r)
                var b = _v(u, q.a1 + 3 * r)
                var w = D64_ONE if q.a2 < 0 else u.unsafe_load(q.a2 + r)
                for k in range(9):  # w a b^T
                    sums[k] = dadd(sums[k], dmul(dmul(w, v_pick(a, k // 3)), v_pick(b, k % 3)))
                sums[9] = dadd(sums[9], dmul(w, dadd(v_dot(a, a), v_dot(b, b))))
                sums[10] = dadd(sums[10], w)
            for k in range(RT_ALIGN_WORDS):
                u.unsafe_store(q.a3 + RT_ALIGN_WORDS * t + k, sums[k])
        elif STEP == RT_ALIGN_END:
            var m = _m(u, q.a0)
            var got = nearest_rotation(m)
            _put_q(u, q.a3, got.q)
            # the greatest eigenvalue is the sum of the singular values, the last one's sign a reflection's; the squared
            # distance is what the vectors' lengths leave of twice that
            u.unsafe_store(q.a3 + 4, dsqrt(dmax(dsub(u.unsafe_load(q.a0 + 9), dmul(D64_TWO, got.values[0])), D64_ZERO)))
            # the halves of its distances from the other three are the sums of two singular values, whose product is zeta;
            # kappa, the sum of the products of two, is ((s0 + s1 + s2)^2 - |B|^2) / 2
            var zeta = D64_ONE
            for k in range(1, 4):  # the other eigenvalues
                zeta = dmul(zeta, dmul(D64_HALF, dsub(got.values[0], got.values[k])))
            var size = dadd(dadd(v_dot(m.a, m.a), v_dot(m.b, m.b)), v_dot(m.c, m.c))
            var kappa = dmul(D64_HALF, dsub(dmul(got.values[0], got.values[0]), size))
            var scale = ddiv(ddiv(u.unsafe_load(q.a0 + 10), dfrom_int(q.a4)), zeta)
            var square = m_product(m, m_rows(m))
            square.a.x = dadd(square.a.x, kappa)
            square.b.y = dadd(square.b.y, kappa)
            square.c.z = dadd(square.c.z, kappa)
            _put_m(u, q.a3 + 5, _m_scale(square, scale))
        elif STEP == RT_ALIGN_FIRST:
            var a = _v(u, q.a0 + 3 * q.a4)
            var b = _v(u, q.a1 + 3 * q.a4)
            var na = v_norm(a)
            var nb = v_norm(b)
            if deq(na, D64_ZERO) or deq(nb, D64_ZERO):
                _ = Atomic.min(i.unsafe_offset(RT_ERROR), Int32(t))
            a = v_scale(a, ddiv(D64_ONE, na))
            b = v_scale(b, ddiv(D64_ONE, nb))
            var across = v_cross(b, a)
            var size = v_norm(across)
            var theta = datan2_words(size, v_dot(a, b))
            var flip = Q4(D64_ZERO, D64_ZERO, D64_ZERO, D64_ONE)
            if dlt(dsub(D64_PI, theta), num[1e-3]()):  # nearly opposite: half a turn, then the small rest back
                var r = across
                if deq(size, D64_ZERO):  # opposite: about an axis across a, from its least entry (the first on a tie)
                    var least = 0
                    if dlt(dabs(a.y), dabs(a.x)):
                        least = 1
                    if dlt(dabs(a.z), dabs(v_pick(a, least))):
                        least = 2
                    if least == 0:
                        r = V3(D64_ZERO, dneg(a.z), a.y)
                    elif least == 1:
                        r = V3(a.z, D64_ZERO, dneg(a.x))
                    else:
                        r = V3(dneg(a.y), a.x, D64_ZERO)
                var n = v_norm(r)
                flip = Q4(ddiv(r.x, n), ddiv(r.y, n), ddiv(r.z, n), D64_ZERO)
                theta = dsub(D64_PI, theta)
                across = v_neg(across)
            var scale: D64
            if dlt(dabs(theta), num[1e-3]()):
                var t2 = dmul(theta, theta)
                scale = dadd(dadd(D64_ONE, ddiv(t2, num[6.0]())), ddiv(dmul(dmul(t2, t2), num[7.0]()), num[360.0]()))
            else:
                scale = ddiv(theta, sin_cos(theta)[0])
            _put_q(u, q.a3, q_product(q_of_rotvec(v_scale(across, scale)), flip))
        elif STEP == RT_ALIGN_TURN_PART:
            var m = q_to_matrix(_q(u, q.a5))
            var axis = _v(u, q.a0 + 3 * q.a6)
            axis = v_scale(axis, ddiv(D64_ONE, v_norm(axis)))
            var sines = D64_ZERO
            var cosines = D64_ZERO
            for r in range(t * RT_FOLD, min((t + 1) * RT_FOLD, q.a4)):  # the part's pairs
                if r == q.a6:
                    continue
                var a = _v(u, q.a0 + 3 * r)
                var c = m_apply(m, _v(u, q.a1 + 3 * r))
                var w = u.unsafe_load(q.a2 + r)
                sines = dadd(sines, dmul(w, v_dot(v_cross(c, a), axis)))
                cosines = dadd(cosines, dmul(w, dsub(v_dot(c, a), dmul(v_dot(c, axis), v_dot(a, axis)))))
            u.unsafe_store(q.a3 + 2 * t, sines)
            u.unsafe_store(q.a3 + 2 * t + 1, cosines)
        elif STEP == RT_ALIGN_TURN:
            var axis = _v(u, q.a1 + 3 * q.a6)
            axis = v_scale(axis, ddiv(D64_ONE, v_norm(axis)))
            var phi = datan2_words(u.unsafe_load(q.a0), u.unsafe_load(q.a0 + 1))
            _put_q(u, q.a3, q_product(q_of_rotvec(v_scale(axis, phi)), _q(u, q.a5)))
        elif STEP == RT_REST_PART:
            var m = q_to_matrix(_q(u, q.a5))
            var total = D64_ZERO
            for r in range(t * RT_FOLD, min((t + 1) * RT_FOLD, q.a4)):  # the part's pairs
                if r == q.a6:
                    continue
                var rest = v_add(_v(u, q.a0 + 3 * r), v_neg(m_apply(m, _v(u, q.a1 + 3 * r))))
                total = dadd(total, dmul(D64_ONE if q.a2 < 0 else u.unsafe_load(q.a2 + r), v_dot(rest, rest)))
            u.unsafe_store(q.a3 + t, total)
        elif STEP == RT_SLERP:
            var x = u.unsafe_load(q.a2 + t)
            if not (dge(x, u.unsafe_load(q.a0)) and dle(x, u.unsafe_load(q.a0 + q.a4 - 1))):
                _ = Atomic.min(i.unsafe_offset(RT_ERROR), Int32(t))
            var k = _segment(u, q.a0, q.a4, x, True)
            var start = u.unsafe_load(q.a0 + k)
            var part = ddiv(dsub(x, start), dsub(u.unsafe_load(q.a0 + k + 1), start))
            var from_q = _q(u, q.a1 + 4 * k)
            var v = q_to_rotvec(q_product(q_inverse(from_q), _q(u, q.a1 + 4 * k + 4)))
            _put_q(u, q.a3 + 4 * t, q_product(from_q, q_of_rotvec(v_scale(v, part))))
        elif STEP == RT_SPLINE_START:
            var v = q_to_rotvec(q_product(q_inverse(_q(u, q.a1 + 4 * t)), _q(u, q.a1 + 4 * t + 4)))
            var dt = dsub(u.unsafe_load(q.a0 + t + 1), u.unsafe_load(q.a0 + t))
            _put_v(u, q.a2 + 3 * t, v)
            _put_v(u, q.a3 + 3 * t, V3(ddiv(v.x, dt), ddiv(v.y, dt), ddiv(v.z, dt)))
        elif STEP == RT_SPLINE_SYSTEM:
            # row t: the rate at the end of segment t, with the rates at the ends of the segments beside it
            var t0 = u.unsafe_load(q.a0 + t)
            var t1 = u.unsafe_load(q.a0 + t + 1)
            var over0 = ddiv(D64_ONE, dsub(t1, t0))
            var over1 = ddiv(D64_ONE, dsub(u.unsafe_load(q.a0 + t + 2), t1))
            var v0 = _v(u, q.a1 + 3 * t)
            var v1 = _v(u, q.a1 + 3 * t + 3)
            var before = _m_scale(rotvec_dot_to_rate(v0), dmul(D64_TWO, over0))
            var after = _m_scale(rate_to_rotvec_dot(v1), dmul(D64_TWO, over1))
            var d = dmul(D64_TWO, dmul(D64_TWO, dadd(over0, over1)))
            var six = num[6.0]()
            var b = v_scale(v_add(v_scale(v0, dmul(over0, over0)), v_scale(v1, dmul(over1, over1))), six)
            b = v_add(b, v_neg(acceleration_rest(v0, m_apply(rate_to_rotvec_dot(v0), _v(u, q.a2 + 3 * t)))))
            var none = V3(D64_ZERO, D64_ZERO, D64_ZERO)
            if t == 0:
                b = v_add(b, v_neg(m_apply(before, _v(u, q.a5))))
                before = M3(none, none, none)
            if t == q.a4 - 3:
                b = v_add(b, v_neg(m_apply(after, _v(u, q.a2 + 3 * t + 3))))
                after = M3(none, none, none)
            var at = q.a3 + RT_ROW * t
            _put_m(u, at, before)
            _put_m(u, at + 9, M3(V3(d, D64_ZERO, D64_ZERO), V3(D64_ZERO, d, D64_ZERO), V3(D64_ZERO, D64_ZERO, d)))
            _put_m(u, at + 18, after)
            _put_v(u, at + 27, b)
        elif STEP == RT_SPLINE_FORWARD:
            var row = 2 * q.a5 * (t + 1) - 1
            var at = q.a3 + RT_ROW * row
            var low = at - RT_ROW * q.a5
            var by_low = _over_block(_m(u, at), _m(u, low + 9))
            var d = _m_add(_m(u, at + 9), m_product(by_low, _m(u, low + 18)))
            var b = v_add(_v(u, at + 27), m_apply(by_low, _v(u, low + 27)))
            var none = V3(D64_ZERO, D64_ZERO, D64_ZERO)
            var after = M3(none, none, none)
            if row + q.a5 < q.a4:
                var high = at + RT_ROW * q.a5
                var by_high = _over_block(_m(u, at + 18), _m(u, high + 9))
                d = _m_add(d, m_product(by_high, _m(u, high)))
                b = v_add(b, m_apply(by_high, _v(u, high + 27)))
                after = m_product(by_high, _m(u, high + 18))
            _put_m(u, at, m_product(by_low, _m(u, low)))
            _put_m(u, at + 9, d)
            _put_m(u, at + 18, after)
            _put_v(u, at + 27, b)
        elif STEP == RT_SPLINE_BACK:
            var row = 2 * q.a5 * t + q.a5 - 1
            var at = q.a3 + RT_ROW * row
            var b = _v(u, at + 27)
            if row >= q.a5:
                b = v_add(b, v_neg(m_apply(_m(u, at), _v(u, q.a2 + 3 * (row - q.a5)))))
            if row + q.a5 < q.a4:
                b = v_add(b, v_neg(m_apply(_m(u, at + 18), _v(u, q.a2 + 3 * (row + q.a5)))))
            _put_v(u, q.a2 + 3 * row, _inverse_times(_m(u, at + 9), b))
        elif STEP == RT_SPLINE_MOVED:
            var made = u.unsafe_load(q.a2 + t)
            if not dlt(dabs(dsub(made, u.unsafe_load(q.a3 + t))), dmul(_SPLINE_TOL, dadd(D64_ONE, dabs(made)))):
                _ = Atomic.max(i.unsafe_offset(RT_LOCKED), Int32(1))
            u.unsafe_store(q.a3 + t, made)
        elif STEP == RT_SPLINE_COEFFICIENTS:
            var segments = q.a4 - 1
            var dt = dsub(u.unsafe_load(q.a0 + t + 1), u.unsafe_load(q.a0 + t))
            var over = ddiv(D64_ONE, dt)
            var v = _v(u, q.a1 + 3 * t)
            var w = _v(u, q.a5 if t == 0 else q.a2 + 3 * t - 3)  # the rate at the segment's start
            var dot = m_apply(rate_to_rotvec_dot(v), _v(u, q.a2 + 3 * t))  # the vector's derivative at its end
            var v_over = v_scale(v, over)
            var minus = dneg(D64_ONE)
            var cubic = v_add(v_add(v_scale(v_over, dneg(D64_TWO)), w), dot)
            var square = v_add(v_add(v_scale(v_over, num[3.0]()), v_scale(w, dneg(D64_TWO))), v_scale(dot, minus))
            _put_v(u, q.a3 + 3 * t, v_scale(cubic, dmul(over, over)))
            _put_v(u, q.a3 + 3 * (segments + t), v_scale(square, over))
            _put_v(u, q.a3 + 3 * (2 * segments + t), w)
        elif STEP == RT_SPLINE_AT:
            var segments = q.a4 - 1
            var x = u.unsafe_load(q.a2 + t)
            var k = _segment(u, q.a0, q.a4, x, False)
            var h = dsub(x, u.unsafe_load(q.a0 + k))
            var c3 = _v(u, q.a1 + 3 * k)
            var c2 = _v(u, q.a1 + 3 * (segments + k))
            var c1 = _v(u, q.a1 + 3 * (2 * segments + k))
            var v = v_scale(v_add(v_scale(v_add(v_scale(c3, h), c2), h), c1), h)
            if q.a5 == 0:
                _put_q(u, q.a3 + 4 * t, q_product(_q(u, q.a6 + 4 * k), q_of_rotvec(v)))
            else:
                var three = num[3.0]()
                var dot = v_add(v_scale(v_add(v_scale(c3, dmul(three, h)), v_scale(c2, D64_TWO)), h), c1)
                var rate = rotvec_dot_to_rate(v)
                if q.a5 == 1:
                    _put_v(u, q.a3 + 3 * t, m_apply(rate, dot))
                else:
                    var dots = v_add(v_scale(c3, dmul(num[6.0](), h)), v_scale(c2, D64_TWO))
                    _put_v(u, q.a3 + 3 * t, v_add(m_apply(rate, dots), acceleration_rest(v, dot)))
        elif STEP == RT_RIGID:
            var turn = Q4(D64_ZERO, D64_ZERO, D64_ZERO, D64_ONE)
            var v = V3(D64_ZERO, D64_ZERO, D64_ZERO)
            if q.a0 >= 0:
                turn = _q(u, q.a0 + 4 * grid_at(t, 0, i))
            if q.a1 >= 0:
                v = _v(u, q.a1 + 3 * grid_at(t, 1, i))
            _put_rigid(u, q.a3 + 16 * t, q_to_matrix(turn), v)
        elif STEP == RT_RIGID_FROM_EXP:
            var v = _v(u, q.a0 + 6 * t)
            _put_rigid(u, q.a3 + 16 * t, q_to_matrix(q_of_rotvec(v)), m_apply(screw_matrix(v), _v(u, q.a0 + 6 * t + 3)))
        elif STEP == RT_RIGID_AS_EXP:
            var v = q_to_rotvec(q_of_orthogonal(_m(u, q.a0 + 16 * t, 4)))
            _put_v(u, q.a3 + 6 * t, v)
            _put_v(u, q.a3 + 6 * t + 3, m_apply(screw_matrix_inverse(v), _v(u, q.a0 + 16 * t + 3, 4)))
        elif STEP == RT_RIGID_FROM_DUAL:
            var first = _q(u, q.a0 + 8 * t, q.a4 != 0)
            var dual = _q(u, q.a0 + 8 * t + 4, q.a4 != 0)
            var n = q_norm(first)
            if deq(n, D64_ZERO):  # (the reference: no rotation)
                first = Q4(D64_ZERO, D64_ZERO, D64_ZERO, D64_ONE)
                n = D64_ONE
            first = q_over(first, n)
            dual = q_over(dual, n)
            var along = dadd(v_dot(q_vector(first), q_vector(dual)), dmul(first.w, dual.w))
            dual = Q4(dsub(dual.x, dmul(along, first.x)), dsub(dual.y, dmul(along, first.y)), dsub(dual.z, dmul(along, first.z)),
                      dsub(dual.w, dmul(along, first.w)))
            _put_rigid(u, q.a3 + 16 * t, q_to_matrix(first), v_scale(q_vector(q_product(dual, q_inverse(first))), D64_TWO))
        elif STEP == RT_RIGID_AS_DUAL:
            var first = q_of_orthogonal(_m(u, q.a0 + 16 * t, 4))
            var v = v_scale(_v(u, q.a0 + 16 * t + 3, 4), D64_HALF)
            _put_q(u, q.a3 + 8 * t, first, q.a4 != 0)
            _put_q(u, q.a3 + 8 * t + 4, q_product(Q4(v.x, v.y, v.z, D64_ZERO), first), q.a4 != 0)
        elif STEP == RT_RIGID_SPLIT:
            _put_v(u, q.a3 + 3 * t, _v(u, q.a0 + 16 * t + 3, 4))
            _put_q(u, q.a4 + 4 * t, q_of_orthogonal(_m(u, q.a0 + 16 * t, 4)))
        elif STEP == RT_RIGID_MULTIPLY:
            var a = q.a0 + 16 * grid_at(t, 0, i)
            var b = q.a1 + 16 * grid_at(t, 1, i)
            var m = _m(u, a, 4)
            _put_rigid(u, q.a3 + 16 * t, m_product(m, _m(u, b, 4)), v_add(m_apply(m, _v(u, b + 3, 4)), _v(u, a + 3, 4)))
        elif STEP == RT_RIGID_INVERSE:
            var back = m_rows(_m(u, q.a0 + 16 * t, 4))
            _put_rigid(u, q.a3 + 16 * t, back, v_neg(m_apply(back, _v(u, q.a0 + 16 * t + 3, 4))))
        elif STEP == RT_RIGID_APPLY:
            var a = q.a0 + 16 * grid_at(t, 0, i)
            var x = _v(u, q.a1 + 3 * grid_at(t, 1, i))
            var m = _m(u, a, 4)
            var v = _v(u, a + 3, 4)
            if q.a4 != 0:
                _put_v(u, q.a3 + 3 * t, m_apply(m_rows(m), v_add(x, v_neg(v))))
            else:
                _put_v(u, q.a3 + 3 * t, v_add(m_apply(m, x), v))
        elif STEP == RT_WEIGHTS:
            var w = u.unsafe_load(q.a0 + t)
            if dlt(w, D64_ZERO):
                _ = Atomic.min(i.unsafe_offset(RT_ERROR), Int32(t))
            if w == D64_INF:
                _ = Atomic.min(i.unsafe_offset(RT_OWN), Int32(t))
                _ = Atomic.max(i.unsafe_offset(RT_LOCKED), Int32(t + 1))
        elif STEP == RT_TIMES:
            if not dlt(u.unsafe_load(q.a0 + t), u.unsafe_load(q.a0 + t + 1)):
                _ = Atomic.min(i.unsafe_offset(RT_ERROR), Int32(t))
        elif STEP == RT_CLEAR:
            i.unsafe_store(RT_LOCKED, Int32(0))
        else:
            comptime assert STEP == RT_RIGID_POWER
            var m = _m(u, q.a0 + 16 * t, 4)
            var v = _v(u, q.a0 + 16 * t + 3, 4)
            var n = u.unsafe_load(q.a1)
            var none = V3(D64_ZERO, D64_ZERO, D64_ZERO)
            if deq(n, D64_ZERO):
                m = M3(V3(D64_ONE, D64_ZERO, D64_ZERO), V3(D64_ZERO, D64_ONE, D64_ZERO), V3(D64_ZERO, D64_ZERO, D64_ONE))
                v = none
            elif deq(n, dneg(D64_ONE)):
                m = m_rows(m)
                v = v_neg(m_apply(m, v))
            elif not deq(n, D64_ONE):
                var turn = q_to_rotvec(q_of_orthogonal(m))
                var along = m_apply(screw_matrix_inverse(turn), v)
                turn = v_scale(turn, n)
                m = q_to_matrix(q_of_rotvec(turn))
                v = m_apply(screw_matrix(turn), v_scale(along, n))
            _put_rigid(u, q.a3 + 16 * t, m, v)
