# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Registration and transforms of the medimg family (lane nf-medimg, 2026-12-01) through the table
"mojolearn.medimg.v1" of this binary's column (the host table on the CPU build; on the GPU build the device table,
compared with the host table's words), and the step algebra (medimg/reg_finish.mojo). The standalone wrapper is
medimg/checks/reg_check.mojo (`main`).

ORACLES (worked here, no external library):
    the level words of the identity transform on an unshrunk level: M = I and v = 0 exactly
    the rotation's derivative against the central difference of the rotation (2-D and 3-D), and R(0) = I
    the mean-squares metric and gradient of hand-made sums
    an image registered to itself (rigid and affine): the identity, exactly (every residual is 0)
    the identity affine transform and a zero field: the input's words; a field composed with a zero field: itself
    demons on an image against itself: the zero field
"""
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, require, assert_same_words
from medimg.plan import MI_OP_REGISTER, MI_OP_DEMONS, MI_OP_AFFINE, MI_OP_WARP, MI_OP_COMPOSE, MI_MAX_LEVELS
from medimg.reg_body import RC_M, RC_V, MI_METRIC_MEAN_SQUARES
from medimg.reg_finish import (
    MI_TRANSFORM_RIGID, MI_TRANSFORM_AFFINE, mi_transform_matrix, mi_level_coef, mi_metric_grad,
)
from image.resample_body import IMG_MODE_CONSTANT
from medimg.host.native import medimg_native_operation as host_operation
from medimg.native import medimg_native_operation as device_operation


def _run(op: Int, inputs: List[Int], n_out: Int, ints: List[Int], floats: List[Float64]) raises -> List[Float32]:
    """A table operation whose last address is a float32 output of n_out words."""
    var y_out = List[Float32](length=n_out, fill=Float32(-7))
    var a = inputs.copy()
    a.append(Int(y_out.unsafe_ptr()))
    comptime if CPU_COLUMN_BUILD:
        _ = host_operation(op, a, ints, floats)
        return y_out^
    else:
        _ = device_operation(op, a, ints, floats)
        var host = List[Float32](length=n_out, fill=Float32(-9))
        var b = inputs.copy()
        b.append(Int(host.unsafe_ptr()))
        _ = host_operation(op, b, ints, floats)
        assert_same_words[DType.float32](y_out, host, "medimg op " + String(op) + ": device vs host column")
        return y_out^


def _blob(h: Int, w: Int) -> List[Float32]:
    var y_out = List[Float32](length=h * w, fill=Float32(0))
    for i in range(h):
        for j in range(w):
            var di = Float32(i) - Float32(h) * Float32(0.45)
            var dj = Float32(j) - Float32(w) * Float32(0.55)
            var r2 = di * di + dj * dj
            y_out[i * w + j] = Float32(1) / (Float32(1) + r2 / Float32(20))
    return y_out^


def test_identity_level_words() raises:
    var a = List[Float32](length=9, fill=Float32(0))
    var b = List[Float32](length=3, fill=Float32(0))
    for i in range(3):
        a[3 * i + i] = Float32(1)
    var dims: List[Int] = [7, 6, 9]
    var w = mi_level_coef(a, b, 3, dims, dims, dims, dims)
    for i in range(3):
        require(w[RC_V + i] == Float32(0), "identity: v_" + String(i) + " = " + String(w[RC_V + i]))
        for j in range(3):
            require(w[RC_M + 3 * i + j] == (Float32(1) if i == j else Float32(0)), "identity: M entry")


def test_rotation_derivative() raises:
    for rank in range(2, 4):
        var nang = 1 if rank == 2 else 3
        var p = List[Float32](length=nang + rank, fill=Float32(0))
        var a0 = List[Float32]()
        var b0 = List[Float32]()
        var d0 = List[List[Float32]]()
        mi_transform_matrix(MI_TRANSFORM_RIGID, rank, p, a0, b0, d0)
        for i in range(rank):
            for j in range(rank):
                require(a0[3 * i + j] == (Float32(1) if i == j else Float32(0)), "R(0) = I")
        for k in range(nang):
            p[0] = Float32(0.3)
            if nang == 3:
                p[1] = Float32(-0.2)
                p[2] = Float32(0.7)
            var h = Float32(1e-2)
            var pp = p.copy()
            var pm = p.copy()
            pp[k] = p[k] + h
            pm[k] = p[k] - h
            var ap = List[Float32]()
            var am = List[Float32]()
            var a = List[Float32]()
            var bb = List[Float32]()
            var dd = List[List[Float32]]()
            var unused = List[List[Float32]]()
            mi_transform_matrix(MI_TRANSFORM_RIGID, rank, pp, ap, bb, unused)
            mi_transform_matrix(MI_TRANSFORM_RIGID, rank, pm, am, bb, unused)
            mi_transform_matrix(MI_TRANSFORM_RIGID, rank, p, a, bb, dd)
            for e in range(9):
                var fd = (ap[e] - am[e]) / (Float32(2) * h)
                require(abs(fd - dd[k][e]) < Float32(2e-3), "dR/dangle " + String(k) + " entry " + String(e))


def test_mean_squares_gradient() raises:
    # rank 1: sums [count, r^2, r h xc, r h]
    var sums: List[Float32] = [4.0, 2.0, 3.0, -1.0]
    var g = List[Float32]()
    var v = mi_metric_grad(sums, MI_METRIC_MEAN_SQUARES, 1, g)
    require(v == Float32(0.5), "mean squares value")
    require(g[0] == Float32(1.5) and g[1] == Float32(-0.5), "mean squares gradient")


def _reg_words(transform: Int, h: Int, w: Int) -> List[Int]:
    var ints: List[Int] = [2, 1, h, w, 1, h, w, transform, MI_METRIC_MEAN_SQUARES, 2, 4]
    ints.append(2)
    ints.append(1)
    for _ in range(MI_MAX_LEVELS - 2):
        ints.append(1)
    return ints^


def test_self_registration_is_identity() raises:
    var h = 16
    var w = 12
    var img = _blob(h, w)
    var floats: List[Float64] = [100.0, 1.0, 0.0]
    for _ in range(MI_MAX_LEVELS - 2):
        floats.append(0.0)
    for transform in range(2):
        var init = List[Float32](length=12, fill=Float32(0))
        if transform == MI_TRANSFORM_AFFINE:
            init[0] = Float32(1)
            init[3] = Float32(1)
        var values = List[Float32](length=MI_MAX_LEVELS, fill=Float32(-1))
        var inputs: List[Int] = [Int(img.unsafe_ptr()), Int(img.unsafe_ptr()), Int(init.unsafe_ptr())]
        var tail = List[Int]()
        var y_out = List[Float32](length=12, fill=Float32(-7))
        var a = inputs.copy()
        a.append(Int(y_out.unsafe_ptr()))
        a.append(Int(values.unsafe_ptr()))
        _ = host_operation(MI_OP_REGISTER, a, _reg_words(transform, h, w), floats)
        require(y_out[0] == Float32(1) and y_out[1] == Float32(0) and y_out[2] == Float32(0) and y_out[3] == Float32(1),
                "self registration: the identity matrix")
        require(y_out[4] == Float32(0) and y_out[5] == Float32(0), "self registration: a zero offset")
        require(values[1] == Float32(0), "self registration: the last level's metric is 0")
        comptime if not CPU_COLUMN_BUILD:
            var dout = List[Float32](length=12, fill=Float32(-9))
            var dvalues = List[Float32](length=MI_MAX_LEVELS, fill=Float32(-1))
            var da = inputs.copy()
            da.append(Int(dout.unsafe_ptr()))
            da.append(Int(dvalues.unsafe_ptr()))
            _ = device_operation(MI_OP_REGISTER, da, _reg_words(transform, h, w), floats)
            assert_same_words[DType.float32](dout, y_out, "register: device vs host column")
            assert_same_words[DType.float32](dvalues, values, "register metric: device vs host column")
        _ = len(tail)
        _ = init^  # inputs (and a, da) carry init's address: keep it alive past both runs


def test_identity_transforms() raises:
    var h = 5
    var w = 6
    var img = List[Float32](length=h * w, fill=Float32(0))
    for t in range(h * w):
        img[t] = Float32(t) * Float32(0.5)
    var mo: List[Float32] = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    var ints: List[Int] = [2, 1, h, w, 1, h, w, 1, IMG_MODE_CONSTANT, 1]
    var y = _run(MI_OP_AFFINE, [Int(img.unsafe_ptr()), Int(mo.unsafe_ptr())], h * w, ints, [0.0])
    _ = mo^
    assert_same_words[DType.float32](y, img, "identity affine_transform")
    var zero = List[Float32](length=2 * h * w, fill=Float32(0))
    y = _run(MI_OP_WARP, [Int(img.unsafe_ptr()), Int(zero.unsafe_ptr())], h * w, ints, [0.0])
    assert_same_words[DType.float32](y, img, "warp by a zero field")
    var field = List[Float32](length=2 * h * w, fill=Float32(0))
    for t in range(2 * h * w):
        field[t] = Float32((t * 37) % 11) * Float32(0.125) - Float32(0.5)
    var cints: List[Int] = [2, 1, h, w]
    var c = _run(MI_OP_COMPOSE, [Int(field.unsafe_ptr()), Int(zero.unsafe_ptr())], 2 * h * w, cints,
                 List[Float64]())
    _ = zero^
    assert_same_words[DType.float32](c, field, "a field composed with a zero field")


def test_demons_self() raises:
    var h = 14
    var w = 13
    var img = _blob(h, w)
    var ints: List[Int] = [2, 1, h, w, 3, 0]
    var f = _run(MI_OP_DEMONS, [Int(img.unsafe_ptr()), Int(img.unsafe_ptr()), Int(img.unsafe_ptr())], 2 * h * w,
                 ints, [1.0])
    _ = img^
    for t in range(2 * h * w):
        require(f[t] == Float32(0), "demons of an image against itself: the zero field")


def run_checks() raises:
    test_identity_level_words()
    test_rotation_derivative()
    test_mean_squares_gradient()
    test_self_registration_is_identity()
    test_identity_transforms()
    test_demons_self()
