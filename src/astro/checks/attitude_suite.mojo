# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The astro family's attitude checks (lane nf-orbit, 2026-12-01), on the bodies both columns run
(astro/attitude.mojo), against references this check derives itself in float64:

    the product: two quarter turns about z make a half turn; the identity is neutral; |p q| = |p| |q|
    rotation: a quarter turn about z takes x to y; the inverse takes it back
    matrices: quaternion -> matrix equals the float64 matrix of the same rotation; matrix -> quaternion -> matrix
        is the identity map, through each of SciPy's four branches (the trace and each diagonal largest)
    Euler, all 12 sequences, extrinsic and intrinsic: from_euler's matrix equals the float64 product of the
        elementary matrices in the sequence's order (extrinsic R = R3 R2 R1, intrinsic R = R1 R2 R3); as_euler gives
        the angles back; in gimbal lock the third angle is 0 and the angles still make the same rotation
    slerp: halfway from the identity to a quarter turn about z is an eighth turn; t = 0 and 1 give the ends

    pixi run mojo run -I . astro/checks/astro_checks_main.mojo
"""
from std.math import sin, cos, sqrt
from checks.native_tests.testsuite_cases import require
from astro.checks.support import fp, ip, item_words, close
from astro.attitude import (
    Quat, q_mul, q_rotate, q_norm, q_normalized, quat_to_matrix_item, matrix_to_quat_item, quat_to_euler_item,
    euler_to_quat_item, quat_slerp_item,
)
from astro.plan import W_STR, OW_SF, OW_AXI, OW_AXJ, OW_AXK, OW_EXTRINSIC, OW_DEG, OW_NAXES

comptime _PI = 3.141592653589793


def _elem(axis: Int, t: Float64) -> List[Float64]:
    """The float64 matrix of a rotation by t about basis axis 0, 1 or 2 (row-major)."""
    var c = cos(t)
    var s = sin(t)
    var m = List[Float64](length=9, fill=0.0)
    if axis == 0:
        m[0] = 1.0
        m[4] = c
        m[5] = -s
        m[7] = s
        m[8] = c
    elif axis == 1:
        m[0] = c
        m[2] = s
        m[4] = 1.0
        m[6] = -s
        m[8] = c
    else:
        m[0] = c
        m[1] = -s
        m[3] = s
        m[4] = c
        m[8] = 1.0
    return m^


def _mm(a: List[Float64], b: List[Float64]) -> List[Float64]:
    var c = List[Float64](length=9, fill=0.0)
    for i in range(3):
        for j in range(3):
            var acc = 0.0
            for k in range(3):
                acc += a[i * 3 + k] * b[k * 3 + j]
            c[i * 3 + j] = acc
    return c^


def _euler_words(axes: List[Int], extrinsic: Bool) -> List[Int32]:
    var iw = item_words()
    iw[W_STR] = Int32(3)
    iw[OW_AXI] = Int32(axes[0])
    iw[OW_AXJ] = Int32(axes[1])
    iw[OW_AXK] = Int32(axes[2])
    iw[OW_EXTRINSIC] = Int32(1 if extrinsic else 0)
    iw[OW_NAXES] = Int32(3)
    return iw^


def _from_euler(axes: List[Int], extrinsic: Bool, a: Float32, b: Float32, c: Float32) -> List[Float32]:
    var iw = _euler_words(axes, extrinsic)
    var ang: List[Float32] = [a, b, c]
    var q = List[Float32](length=4, fill=Float32(0))
    euler_to_quat_item(fp(ang), fp(q), ip(iw), 0)
    return q^


def _as_euler(axes: List[Int], extrinsic: Bool, var q: List[Float32]) -> List[Float32]:
    var iw = _euler_words(axes, extrinsic)
    iw[W_STR] = Int32(4)
    var y_out = List[Float32](length=3, fill=Float32(0))
    quat_to_euler_item(fp(q), fp(y_out), ip(iw), 0)
    return y_out^


def _matrix(var q: List[Float32]) -> List[Float32]:
    var iw = item_words()
    iw[W_STR] = Int32(4)
    var m = List[Float32](length=9, fill=Float32(0))
    quat_to_matrix_item(fp(q), fp(m), ip(iw), 0)
    return m^


def _same_matrix(m: List[Float32], r: List[Float64], tol: Float64, what: String) raises:
    for k in range(9):
        require(close(m[k], r[k], tol), what + ": matrix word " + String(k) + " = " + String(m[k]) + ", want "
                + String(r[k]))


def check_product_and_rotation() raises:
    var s = Float32(0.70710678)
    var qz = Quat(Float32(0), Float32(0), s, s)
    var half = q_mul(qz, qz)
    require(close(half.x, 0.0, 1e-7) and close(half.y, 0.0, 1e-7) and close(half.z, 1.0, 1e-6)
            and close(half.w, 0.0, 1e-6), "two quarter turns about z must make a half turn")
    var ident = Quat(Float32(0), Float32(0), Float32(0), Float32(1))
    var p = Quat(Float32(0.1), Float32(-0.4), Float32(0.3), Float32(0.8))
    var pi = q_mul(p, ident)
    require(pi.x == p.x and pi.y == p.y and pi.z == p.z and pi.w == p.w, "the identity must be neutral, bit for bit")
    var q = Quat(Float32(-0.6), Float32(0.2), Float32(0.5), Float32(0.1))
    require(close(q_norm(q_mul(p, q)), Float64(q_norm(p)) * Float64(q_norm(q)), 2e-6), "|p q| must be |p| |q|")
    var ox = Float32(0)
    var oy = Float32(0)
    var oz = Float32(0)
    q_rotate(q_normalized(qz), Float32(1), Float32(0), Float32(0), ox, oy, oz)
    require(close(ox, 0.0, 1e-6) and close(oy, 1.0, 1e-6) and close(oz, 0.0, 1e-6),
            "a quarter turn about z must take x to y")
    var inv = Quat(-qz.x, -qz.y, -qz.z, qz.w)
    var bx = Float32(0)
    var by = Float32(0)
    var bz = Float32(0)
    q_rotate(q_normalized(inv), ox, oy, oz, bx, by, bz)
    require(close(bx, 1.0, 1e-6) and close(by, 0.0, 1e-6) and close(bz, 0.0, 1e-6), "the inverse must take y back")


def check_matrices() raises:
    # four rotations that put SciPy's from_matrix in each branch: trace largest, then m00, m11, m22 largest
    var cases: List[Float32] = [
        Float32(0.1), Float32(0.2), Float32(0.1), Float32(0.97),
        Float32(0.96), Float32(0.1), Float32(0.2), Float32(0.15),
        Float32(0.1), Float32(0.95), Float32(0.2), Float32(0.2),
        Float32(0.2), Float32(0.1), Float32(0.95), Float32(0.2),
    ]
    for c in range(4):
        var q: List[Float32] = [cases[4 * c], cases[4 * c + 1], cases[4 * c + 2], cases[4 * c + 3]]
        var n = sqrt(Float64(q[0]) * Float64(q[0]) + Float64(q[1]) * Float64(q[1]) + Float64(q[2]) * Float64(q[2])
                     + Float64(q[3]) * Float64(q[3]))
        var x = Float64(q[0]) / n
        var y = Float64(q[1]) / n
        var z = Float64(q[2]) / n
        var w = Float64(q[3]) / n
        var r: List[Float64] = [
            1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w),
            2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w),
            2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y),
        ]
        var m = _matrix(q.copy())
        _same_matrix(m, r, 2e-6, "quaternion_to_matrix case " + String(c))
        var iw = item_words()
        iw[W_STR] = Int32(9)
        var back = List[Float32](length=4, fill=Float32(0))
        matrix_to_quat_item(fp(m), fp(back), ip(iw), 0)
        _same_matrix(_matrix(back^), r, 4e-6, "matrix_to_quaternion round trip case " + String(c))


def check_euler() raises:
    var seqs: List[Int] = [0, 1, 2, 0, 2, 1, 1, 0, 2, 1, 2, 0, 2, 0, 1, 2, 1, 0,
                           0, 1, 0, 0, 2, 0, 1, 0, 1, 1, 2, 1, 2, 0, 2, 2, 1, 2]
    for k in range(12):
        var axes: List[Int] = [seqs[3 * k], seqs[3 * k + 1], seqs[3 * k + 2]]
        var symmetric = axes[0] == axes[2]
        var a = Float32(0.3)
        var b = Float32(1.1) if symmetric else Float32(0.4)
        var c = Float32(-0.5)
        for e in range(2):
            var extrinsic = e == 0
            var what = "Euler sequence " + String(k) + (" extrinsic" if extrinsic else " intrinsic")
            var r = _mm(_mm(_elem(axes[2], Float64(c)), _elem(axes[1], Float64(b))), _elem(axes[0], Float64(a)))
            if not extrinsic:
                r = _mm(_mm(_elem(axes[0], Float64(a)), _elem(axes[1], Float64(b))), _elem(axes[2], Float64(c)))
            var q = _from_euler(axes, extrinsic, a, b, c)
            _same_matrix(_matrix(q.copy()), r, 3e-6, what + ": from_euler")
            var ang = _as_euler(axes, extrinsic, q.copy())
            require(close(ang[0], Float64(a), 3e-5) and close(ang[1], Float64(b), 3e-5)
                    and close(ang[2], Float64(c), 3e-5),
                    what + ": as_euler gave (" + String(ang[0]) + ", " + String(ang[1]) + ", " + String(ang[2]) + ")")
            # gimbal lock: the middle angle at its singular value; the third angle comes back 0 and the three
            # angles still make the same rotation
            var mid = Float32(0.0) if symmetric else Float32(1.5707963267948966)
            var ql = _from_euler(axes, extrinsic, Float32(0.7), mid, Float32(0.2))
            var rl = _matrix(ql.copy())
            var al = _as_euler(axes, extrinsic, ql.copy())
            require(al[2] == Float32(0), what + ": gimbal lock must set the third angle to 0, got " + String(al[2]))
            var back = _from_euler(axes, extrinsic, al[0], al[1], al[2])
            var mb = _matrix(back^)
            for w in range(9):
                require(close(mb[w], Float64(rl[w]), 2e-4), what + ": gimbal-lock angles make another rotation")


def check_slerp() raises:
    var iw = item_words()
    iw[W_STR] = Int32(4)
    iw[W_STR + 1] = Int32(4)
    iw[W_STR + 2] = Int32(1)
    var s = Float32(0.70710678)
    var q0: List[Float32] = [Float32(0), Float32(0), Float32(0), Float32(1), Float32(0), Float32(0), Float32(0),
                             Float32(1), Float32(0), Float32(0), Float32(0), Float32(1)]
    var q1: List[Float32] = [Float32(0), Float32(0), s, s, Float32(0), Float32(0), s, s, Float32(0), Float32(0), s, s]
    var t: List[Float32] = [Float32(0.5), Float32(0.0), Float32(1.0)]
    var y_out = List[Float32](length=12, fill=Float32(0))
    for i in range(3):
        quat_slerp_item(fp(q0), fp(q1), fp(t), fp(y_out), ip(iw), i)
    var h = _PI / 8.0
    require(close(y_out[2], sin(h), 2e-6) and close(y_out[3], cos(h), 2e-6), "slerp halfway must be an eighth turn")
    require(close(y_out[7], 1.0, 1e-6) and close(y_out[6], 0.0, 1e-6), "slerp at t = 0 must be q0")
    require(close(y_out[10], Float64(s), 2e-6) and close(y_out[11], Float64(s), 2e-6), "slerp at t = 1 must be q1")


def run_checks() raises:
    check_product_and_rotation()
    check_matrices()
    check_euler()
    check_slerp()
    print("PASS astro attitude: product, rotation, matrices, 24 Euler sequences, gimbal lock, slerp")
