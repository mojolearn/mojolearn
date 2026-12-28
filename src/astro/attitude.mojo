# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Attitude mathematics (lane nf-orbit, 2026-12-01): quaternion product, rotation of vectors, spherical linear
interpolation, rotation matrices and Euler angles, one item per call of each body. The conventions are SciPy's
`scipy.spatial.transform.Rotation` (quaternions (x, y, z, w) unless scalar-first; a rotation's matrix acts on column
vectors; lower-case Euler sequences extrinsic, upper-case intrinsic), so a user moving from SciPy keeps the numbers.

THE PINNED DECISIONS (the family's hazard rows, docs/families/astro.md):
- normalisation: a quaternion is divided by its norm, the squares folded x, y, z, w; a zero quaternion gives NaN
  words (SciPy refuses it: here it is data, so it is marked, never a branch on a vendor's rounding).
- slerp: the shortest arc. RULE: q1 is negated when the dot product is < 0 (exactly 0 keeps it); above 0.9995 the
  result is the normalised linear blend (the sine ratio's cancellation), at or below it the sine form.
- matrix to quaternion: SciPy's choice among (m00, m11, m22, trace) by the largest. RULE: the first largest wins a
  tie (NumPy argmax), compared with strict `>` in index order.
- Euler from quaternion: SciPy's algorithm (Bernardes and Viollet 2022). RULE: the middle angle is degenerate when
  within 1e-6 rad of 0 (case 1) or of pi (case 2), compared `<=` (SciPy: 1e-7 in float64; float32 cannot resolve
  1e-7 near pi); a degenerate third angle is 0; each angle is wrapped to [-pi, pi] by one add or subtract of 2 pi
  when strictly outside.
"""
from astro.math import (
    FPtr, IPtr, as_m, as_q, as_a, as_s, as_fma, as_sqrt, as_abs, as_nan, as_sin, as_cos, as_atan2, as_acos,
    as_hypot2, as_diff2, AS_PI, AS_TWO_PI, AS_PIO2, AS_DEG, AS_RAD,
)
from astro.plan import (
    W_STR, OW_SF, OW_INVERSE, OW_AXI, OW_AXJ, OW_AXK, OW_EXTRINSIC, OW_DEG, OW_NAXES,
)

comptime _EULER_EPS = Float32(1.0e-6)
comptime _SLERP_LINEAR = Float32(0.9995)


@always_inline
def _st(iw: IPtr, s: Int) -> Int:
    return Int(iw[unsafe_offset=W_STR + s])


@fieldwise_init
struct Quat(Copyable, Movable):
    """A quaternion's four words, (x, y, z, w) whatever the storage order."""
    var x: Float32
    var y: Float32
    var z: Float32
    var w: Float32


@always_inline
def q_load(p: FPtr, b: Int, sf: Bool) -> Quat:
    if sf:
        return Quat(p[unsafe_offset=b + 1], p[unsafe_offset=b + 2], p[unsafe_offset=b + 3], p[unsafe_offset=b])
    return Quat(p[unsafe_offset=b], p[unsafe_offset=b + 1], p[unsafe_offset=b + 2], p[unsafe_offset=b + 3])


@always_inline
def q_store(p: FPtr, b: Int, sf: Bool, q: Quat):
    if sf:
        p[unsafe_offset=b] = q.w
        p[unsafe_offset=b + 1] = q.x
        p[unsafe_offset=b + 2] = q.y
        p[unsafe_offset=b + 3] = q.z
    else:
        p[unsafe_offset=b] = q.x
        p[unsafe_offset=b + 1] = q.y
        p[unsafe_offset=b + 2] = q.z
        p[unsafe_offset=b + 3] = q.w


@always_inline
def q_norm(q: Quat) -> Float32:
    """|q|, the squares folded x, y, z, w."""
    return as_sqrt(as_fma(q.w, q.w, as_fma(q.z, q.z, as_fma(q.y, q.y, as_m(q.x, q.x)))))


@always_inline
def q_normalized(q: Quat) -> Quat:
    var n = q_norm(q)
    if not (n > Float32(0)):
        return Quat(as_nan(), as_nan(), as_nan(), as_nan())
    return Quat(as_q(q.x, n), as_q(q.y, n), as_q(q.z, n), as_q(q.w, n))


@always_inline
def q_mul(p: Quat, q: Quat) -> Quat:
    """The Hamilton product p q (SciPy's `p * q`: apply q, then p). Each word folds its four products in the
    written order: the first product rounded, the next three fused onto it."""
    var w = as_fma(-p.z, q.z, as_fma(-p.y, q.y, as_fma(-p.x, q.x, as_m(p.w, q.w))))
    var x = as_fma(-p.z, q.y, as_fma(p.y, q.z, as_fma(p.x, q.w, as_m(p.w, q.x))))
    var y = as_fma(p.z, q.x, as_fma(p.y, q.w, as_fma(-p.x, q.z, as_m(p.w, q.y))))
    var z = as_fma(p.z, q.w, as_fma(-p.y, q.x, as_fma(p.x, q.y, as_m(p.w, q.z))))
    return Quat(x, y, z, w)


@always_inline
def q_rotate(q: Quat, vx: Float32, vy: Float32, vz: Float32, mut ox: Float32, mut oy: Float32, mut oz: Float32):
    """v' = v + 2 w (u x v) + 2 u x (u x v), u = (x, y, z), for a unit q."""
    var tx = as_m(Float32(2.0), as_diff2(q.y, vz, q.z, vy))
    var ty = as_m(Float32(2.0), as_diff2(q.z, vx, q.x, vz))
    var tz = as_m(Float32(2.0), as_diff2(q.x, vy, q.y, vx))
    ox = as_a(as_fma(q.w, tx, vx), as_diff2(q.y, tz, q.z, ty))
    oy = as_a(as_fma(q.w, ty, vy), as_diff2(q.z, tx, q.x, tz))
    oz = as_a(as_fma(q.w, tz, vz), as_diff2(q.x, ty, q.y, tx))


@always_inline
def q_axis_angle(axis: Int, angle: Float32) -> Quat:
    """The rotation by `angle` about the basis axis 0, 1 or 2 (angle reduced by the caller to |angle| < 8192)."""
    var h = as_m(Float32(0.5), angle)
    var s = as_sin(h)
    var c = as_cos(h)
    if axis == 0:
        return Quat(s, Float32(0), Float32(0), c)
    if axis == 1:
        return Quat(Float32(0), s, Float32(0), c)
    return Quat(Float32(0), Float32(0), s, c)


@always_inline
def _qw(q: Quat, k: Int) -> Float32:
    """Word k of (x, y, z, w)."""
    if k == 0:
        return q.x
    if k == 1:
        return q.y
    if k == 2:
        return q.z
    return q.w


@always_inline
def _put(mut wx: Float32, mut wy: Float32, mut wz: Float32, k: Int, v: Float32):
    """Word k (0, 1, 2) of (x, y, z) set to v."""
    if k == 0:
        wx = v
    elif k == 1:
        wy = v
    else:
        wz = v


@always_inline
def _wrap_once(a: Float32) -> Float32:
    """SciPy's final wrap: one add or subtract of 2 pi when strictly outside [-pi, pi]."""
    if a < -AS_PI:
        return as_a(a, AS_TWO_PI)
    if a > AS_PI:
        return as_s(a, AS_TWO_PI)
    return a


# ---------------------------------------------------------------------------------------------------- items


@always_inline
def quat_multiply_item(pp: FPtr, qq: FPtr, rr: FPtr, iw: IPtr, i: Int):
    var sf = iw[unsafe_offset=OW_SF] != 0
    q_store(rr, i * 4, sf, q_mul(q_load(pp, i * _st(iw, 0), sf), q_load(qq, i * _st(iw, 1), sf)))


@always_inline
def quat_rotate_item(qq: FPtr, vv: FPtr, rr: FPtr, iw: IPtr, i: Int):
    var sf = iw[unsafe_offset=OW_SF] != 0
    var q = q_normalized(q_load(qq, i * _st(iw, 0), sf))
    if iw[unsafe_offset=OW_INVERSE] != 0:
        q = Quat(-q.x, -q.y, -q.z, q.w)
    var vb = i * _st(iw, 1)
    var ox = Float32(0)
    var oy = Float32(0)
    var oz = Float32(0)
    q_rotate(q, vv[unsafe_offset=vb], vv[unsafe_offset=vb + 1], vv[unsafe_offset=vb + 2], ox, oy, oz)
    rr[unsafe_offset=i * 3] = ox
    rr[unsafe_offset=i * 3 + 1] = oy
    rr[unsafe_offset=i * 3 + 2] = oz


@always_inline
def quat_slerp_item(q0p: FPtr, q1p: FPtr, tp: FPtr, rr: FPtr, iw: IPtr, i: Int):
    var sf = iw[unsafe_offset=OW_SF] != 0
    var a = q_normalized(q_load(q0p, i * _st(iw, 0), sf))
    var b = q_normalized(q_load(q1p, i * _st(iw, 1), sf))
    var t = tp[unsafe_offset=i * _st(iw, 2)]
    var d = as_fma(a.w, b.w, as_fma(a.z, b.z, as_fma(a.y, b.y, as_m(a.x, b.x))))
    if d < Float32(0):
        b = Quat(-b.x, -b.y, -b.z, -b.w)
        d = -d
    var s0: Float32
    var s1: Float32
    if d > _SLERP_LINEAR:
        s0 = as_s(Float32(1.0), t)
        s1 = t
    else:
        var th0 = as_acos(d)
        var sin0 = as_sin(th0)
        var th = as_m(th0, t)
        s1 = as_q(as_sin(th), sin0)
        s0 = as_q(as_sin(as_s(th0, th)), sin0)
    var r = Quat(as_fma(s1, b.x, as_m(s0, a.x)), as_fma(s1, b.y, as_m(s0, a.y)), as_fma(s1, b.z, as_m(s0, a.z)),
                 as_fma(s1, b.w, as_m(s0, a.w)))
    if d > _SLERP_LINEAR:
        r = q_normalized(r)
    q_store(rr, i * 4, sf, r)


@always_inline
def quat_to_matrix_item(qq: FPtr, mm: FPtr, iw: IPtr, i: Int):
    """SciPy `as_matrix` of the normalised quaternion, row-major (3, 3)."""
    var q = q_normalized(q_load(qq, i * _st(iw, 0), iw[unsafe_offset=OW_SF] != 0))
    var x2 = as_m(q.x, q.x)
    var y2 = as_m(q.y, q.y)
    var z2 = as_m(q.z, q.z)
    var w2 = as_m(q.w, q.w)
    var xy = as_m(q.x, q.y)
    var zw = as_m(q.z, q.w)
    var xz = as_m(q.x, q.z)
    var yw = as_m(q.y, q.w)
    var yz = as_m(q.y, q.z)
    var xw = as_m(q.x, q.w)
    var b = i * 9
    mm[unsafe_offset=b] = as_a(as_s(as_s(x2, y2), z2), w2)
    mm[unsafe_offset=b + 1] = as_m(Float32(2.0), as_s(xy, zw))
    mm[unsafe_offset=b + 2] = as_m(Float32(2.0), as_a(xz, yw))
    mm[unsafe_offset=b + 3] = as_m(Float32(2.0), as_a(xy, zw))
    mm[unsafe_offset=b + 4] = as_a(as_s(as_s(y2, x2), z2), w2)
    mm[unsafe_offset=b + 5] = as_m(Float32(2.0), as_s(yz, xw))
    mm[unsafe_offset=b + 6] = as_m(Float32(2.0), as_s(xz, yw))
    mm[unsafe_offset=b + 7] = as_m(Float32(2.0), as_a(yz, xw))
    mm[unsafe_offset=b + 8] = as_a(as_s(as_s(z2, x2), y2), w2)


@always_inline
def matrix_to_quat_item(mm: FPtr, qq: FPtr, iw: IPtr, i: Int):
    """SciPy `from_matrix` (its choice among the diagonal and the trace, then normalisation)."""
    var b = i * _st(iw, 0)
    var trace = as_a(as_a(mm[unsafe_offset=b], mm[unsafe_offset=b + 4]), mm[unsafe_offset=b + 8])
    # RULE: the first largest of (m00, m11, m22, trace) wins, strict `>` in index order (NumPy argmax).
    var choice = 0
    var best = mm[unsafe_offset=b]
    if mm[unsafe_offset=b + 4] > best:
        choice = 1
        best = mm[unsafe_offset=b + 4]
    if mm[unsafe_offset=b + 8] > best:
        choice = 2
        best = mm[unsafe_offset=b + 8]
    if trace > best:
        choice = 3
    var wx = Float32(0)
    var wy = Float32(0)
    var wz = Float32(0)
    var ww = Float32(0)
    if choice != 3:
        var ii = choice
        var jj = (ii + 1) % 3
        var kk = (jj + 1) % 3
        _put(wx, wy, wz, ii, as_a(as_s(Float32(1.0), trace), as_m(Float32(2.0), mm[unsafe_offset=b + ii * 4])))
        _put(wx, wy, wz, jj, as_a(mm[unsafe_offset=b + jj * 3 + ii], mm[unsafe_offset=b + ii * 3 + jj]))
        _put(wx, wy, wz, kk, as_a(mm[unsafe_offset=b + kk * 3 + ii], mm[unsafe_offset=b + ii * 3 + kk]))
        ww = as_s(mm[unsafe_offset=b + kk * 3 + jj], mm[unsafe_offset=b + jj * 3 + kk])
    else:
        wx = as_s(mm[unsafe_offset=b + 7], mm[unsafe_offset=b + 5])
        wy = as_s(mm[unsafe_offset=b + 2], mm[unsafe_offset=b + 6])
        wz = as_s(mm[unsafe_offset=b + 3], mm[unsafe_offset=b + 1])
        ww = as_a(Float32(1.0), trace)
    q_store(qq, i * 4, iw[unsafe_offset=OW_SF] != 0, q_normalized(Quat(wx, wy, wz, ww)))


@always_inline
def quat_to_euler_item(qq: FPtr, aa: FPtr, iw: IPtr, i: Int):
    """SciPy `as_euler(seq)` (`_compute_euler_from_quat`) on the normalised quaternion."""
    var quat = q_normalized(q_load(qq, i * _st(iw, 0), iw[unsafe_offset=OW_SF] != 0))
    var extrinsic = iw[unsafe_offset=OW_EXTRINSIC] != 0
    var ai = Int(iw[unsafe_offset=OW_AXI])
    var aj = Int(iw[unsafe_offset=OW_AXJ])
    var ak = Int(iw[unsafe_offset=OW_AXK])
    # SciPy's algorithm is written for extrinsic sequences: an INTRINSIC sequence is reversed first, and its
    # first and third angles are written in each other's slot (angle_first = 2, angle_third = 0). The earlier body
    # reversed the extrinsic sequence instead and returned other angles for all 24 sequences (astro_check).
    if not extrinsic:
        var tmp = ai
        ai = ak
        ak = tmp
    var symmetric = ai == ak
    if symmetric:
        ak = 3 - ai - aj
    var sign = Float32(((ai - aj) * (aj - ak) * (ak - ai)) // 2)
    var a: Float32
    var b: Float32
    var c: Float32
    var d: Float32
    if symmetric:
        a = quat.w
        b = _qw(quat, ai)
        c = _qw(quat, aj)
        d = as_m(_qw(quat, ak), sign)
    else:
        a = as_s(quat.w, _qw(quat, aj))
        b = as_fma(_qw(quat, ak), sign, _qw(quat, ai))
        c = as_a(_qw(quat, aj), quat.w)
        d = as_fma(_qw(quat, ak), sign, -_qw(quat, ai))
    var t1 = as_m(Float32(2.0), as_atan2(as_hypot2(c, d), as_hypot2(a, b)))
    var which = 0
    if as_abs(t1) <= _EULER_EPS:
        which = 1
    elif as_abs(as_s(t1, AS_PI)) <= _EULER_EPS:
        which = 2
    var half_sum = as_atan2(b, a)
    var half_diff = as_atan2(d, c)
    var t0: Float32
    var t2: Float32
    if which == 0:
        var first = as_s(half_sum, half_diff)
        var third = as_a(half_sum, half_diff)
        if extrinsic:
            t0 = first
            t2 = third
        else:
            t0 = third
            t2 = first
    else:
        # SciPy: the third angle is 0 and the first carries the whole rotation (2 half_sum, or 2 half_diff
        # negated for an extrinsic sequence)
        t2 = Float32(0)
        if which == 1:
            t0 = as_m(Float32(2.0), half_sum)
        else:
            t0 = as_m(Float32(2.0), half_diff)
            if extrinsic:
                t0 = -t0
    if not symmetric:
        # SciPy: angles[angle_third] *= sign (slot 2 extrinsic, slot 0 intrinsic); angles[1] -= pi / 2
        if extrinsic:
            t2 = as_m(t2, sign)
        else:
            t0 = as_m(t0, sign)
        t1 = as_s(t1, AS_PIO2)
    t0 = _wrap_once(t0)
    t1 = _wrap_once(t1)
    t2 = _wrap_once(t2)
    if iw[unsafe_offset=OW_DEG] != 0:
        t0 = as_m(t0, AS_RAD)
        t1 = as_m(t1, AS_RAD)
        t2 = as_m(t2, AS_RAD)
    aa[unsafe_offset=i * 3] = t0
    aa[unsafe_offset=i * 3 + 1] = t1
    aa[unsafe_offset=i * 3 + 2] = t2


@always_inline
def _axis_at(iw: IPtr, k: Int) -> Int:
    if k == 0:
        return Int(iw[unsafe_offset=OW_AXI])
    if k == 1:
        return Int(iw[unsafe_offset=OW_AXJ])
    return Int(iw[unsafe_offset=OW_AXK])


@always_inline
def euler_to_quat_item(ap: FPtr, qq: FPtr, iw: IPtr, i: Int):
    """SciPy `from_euler(seq, angles)` (`_elementary_quat_compose`): the elementary rotations of the sequence
    composed in its order, intrinsic on the right (q = q q_k), extrinsic on the left (q = q_k q). The angles are
    not reduced (SciPy does not reduce them; the half angles must stay within Cephes' |x| < 8192)."""
    var nax = Int(iw[unsafe_offset=OW_NAXES])
    var deg = iw[unsafe_offset=OW_DEG] != 0
    var extrinsic = iw[unsafe_offset=OW_EXTRINSIC] != 0
    var b = i * _st(iw, 0)
    var a0 = ap[unsafe_offset=b]
    if deg:
        a0 = as_m(a0, AS_DEG)
    var q = q_axis_angle(_axis_at(iw, 0), a0)
    for k in range(1, nax):  # small-loop(at most 3 elementary rotations)
        var ak = ap[unsafe_offset=b + k]
        if deg:
            ak = as_m(ak, AS_DEG)
        var e = q_axis_angle(_axis_at(iw, k), ak)
        if extrinsic:
            q = q_mul(e, q)
        else:
            q = q_mul(q, e)
    q_store(qq, i * 4, iw[unsafe_offset=OW_SF] != 0, q)
