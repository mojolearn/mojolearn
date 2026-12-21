# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
    (lane faults, 2026-12-07: checks on two DIFFERENT images, so the demons and correlation faults can show)
    one demons step from a non-zero initial field on two different blobs, voxel by voxel from the Thirion
    definition (speed = f - m(x + u), du = speed grad f / (|grad f|^2 + speed^2), zero outside or below 1e-9)
    demons on a ridge shifted by one voxel: the field points along the shift (about +1 on the flanks, 0 across),
    and warping the moving image by it brings it far closer to the fixed one (squared difference below a quarter)
    the correlation metric of a shifted image at the identity: minus the squared Pearson correlation of the images
    a registration (mean squares and correlation) of a shifted blob: the fixed blob's centre maps to the moving one's
    the level words of a shrunk level from skimage's grid rule (level index o at full index S o + S / 2 - 1 / 2)
"""
from std.math import exp

from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, require, assert_same_words
from medimg.plan import (
    MI_OP_REGISTER, MI_OP_DEMONS, MI_OP_AFFINE, MI_OP_WARP, MI_OP_COMPOSE, MI_MAX_LEVELS,
    RA_FIXED, RA_MOVING, RA_INIT, RA_RESULT, RA_VALUES, RA_LEN,
)
from medimg.reg_body import RC_M, RC_V, RC_SF, RC_TC, RC_HM, MI_METRIC_MEAN_SQUARES, MI_METRIC_CORRELATION
from medimg.reg_finish import (
    MI_TRANSFORM_RIGID, MI_TRANSFORM_AFFINE, mi_transform_matrix, mi_level_coef, mi_metric_grad,
)
from image.resample_body import IMG_MODE_CONSTANT, IMG_MODE_NEAREST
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


def _reg_addresses(inputs: List[Int], y_out: Int, values: Int) -> List[Int]:
    """Operation 9's addresses in medimg/plan.mojo's RA_* slots (the count check's own definition): `inputs` the
    fixed, moving and initial parameters; return_history not asked (RA_HISTORY 0)."""
    var a = List[Int](length=RA_LEN, fill=0)
    a[RA_FIXED] = inputs[0]
    a[RA_MOVING] = inputs[1]
    a[RA_INIT] = inputs[2]
    a[RA_RESULT] = y_out
    a[RA_VALUES] = values
    return a^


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
        var a = _reg_addresses(inputs, Int(y_out.unsafe_ptr()), Int(values.unsafe_ptr()))
        _ = host_operation(MI_OP_REGISTER, a, _reg_words(transform, h, w), floats)
        require(y_out[0] == Float32(1) and y_out[1] == Float32(0) and y_out[2] == Float32(0) and y_out[3] == Float32(1),
                "self registration: the identity matrix")
        require(y_out[4] == Float32(0) and y_out[5] == Float32(0), "self registration: a zero offset")
        require(values[1] == Float32(0), "self registration: the last level's metric is 0")
        comptime if not CPU_COLUMN_BUILD:
            # The same fill as the host column's y_out: operation 9 writes rank^2 + rank result words (6 here) and
            # leaves the rest of the 12-word buffer untouched on both columns, so the tail compares fill with fill.
            var dout = List[Float32](length=12, fill=Float32(-7))
            var dvalues = List[Float32](length=MI_MAX_LEVELS, fill=Float32(-1))
            var da = _reg_addresses(inputs, Int(dout.unsafe_ptr()), Int(dvalues.unsafe_ptr()))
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


# ---- two DIFFERENT images (lane faults, 2026-12-07). The checks above register an image to itself, where the
# demons speed, the correlation's cross sum and every gradient are zero, so a fault in them moved nothing. The cases
# below register a shifted copy, with the expectation from the definition or known by construction.


def _gauss(h: Int, w: Int, ci: Float64, cj: Float64, sd: Float64) -> List[Float32]:
    """exp(-|x - centre|^2 / (2 sd^2)) on an h x w grid."""
    var y_out = List[Float32](length=h * w, fill=Float32(0))
    for i in range(h):
        for j in range(w):
            var di = Float64(i) - ci
            var dj = Float64(j) - cj
            y_out[i * w + j] = Float32(exp(-(di * di + dj * dj) / (2.0 * sd * sd)))
    return y_out^


def _ridge(h: Int, w: Int, cj: Float64, sd: Float64) -> List[Float32]:
    """A Gaussian profile along the last axis, the same in every row (its derivative along the rows is 0)."""
    var y_out = List[Float32](length=h * w, fill=Float32(0))
    for j in range(w):
        var dj = Float64(j) - cj
        var v = Float32(exp(-(dj * dj) / (2.0 * sd * sd)))
        for i in range(h):
            y_out[i * w + j] = v
    return y_out^


def _diff(src: List[Float32], t: Int, idx: Int, length: Int, stride: Int) -> Float64:
    """ITK's central difference along one axis, one-sided on the first and last plane, 0 on an axis of length 1."""
    if length <= 1:
        return 0.0
    if idx == 0:
        return Float64(src[t + stride]) - Float64(src[t])
    if idx == length - 1:
        return Float64(src[t]) - Float64(src[t - stride])
    return (Float64(src[t + stride]) - Float64(src[t - stride])) * 0.5


def test_demons_one_step_definition() raises:
    """One Thirion demons step (no smoothing) from the constant initial field u0 = (0, 0.5) on two different
    blobs, every voxel against the definition worked here in float64: the moving image read at x + u0 (linear, so
    the mean of the two neighbours along the last axis), speed = f - m, du_i = speed g_i / (|g|^2 + speed^2) with g
    the fixed image's central difference, nothing outside the moving image or below the 1e-9 threshold. A flipped
    speed, a subtracted displacement, a scaled difference or a device normalizer moves the words."""
    var h = 9
    var w = 14
    var n = h * w
    var fix = _gauss(h, w, 4.0, 6.5, 2.5)
    var mov = _gauss(h, w, 4.5, 7.5, 2.5)
    var init = List[Float32](length=2 * n, fill=Float32(0))
    for t in range(n):
        init[n + t] = Float32(0.5)
    var ints: List[Int] = [2, 1, h, w, 1, 1]
    var f = _run(MI_OP_DEMONS, [Int(fix.unsafe_ptr()), Int(mov.unsafe_ptr()), Int(init.unsafe_ptr())], 2 * n,
                 ints, [0.0])
    var moved = 0
    for i in range(h):
        for j in range(w):
            var t = i * w + j
            var want0 = Float64(0)
            var want1 = Float64(0.5)
            if Float64(j) + 0.5 <= Float64(w - 1):
                var m = 0.5 * Float64(mov[t]) + 0.5 * Float64(mov[t + 1])
                var speed = Float64(fix[t]) - m
                var g0 = _diff(fix, t, i, h, w)
                var g1 = _diff(fix, t, j, w, 1)
                var den = g0 * g0 + g1 * g1 + speed * speed
                if den > 0.5e-9 and den < 2e-9:
                    continue  # at the threshold itself float32 and float64 may decide differently
                if den >= 1e-9:
                    want0 += speed * g0 / den
                    want1 += speed * g1 / den
            if abs(want0) + abs(want1 - 0.5) > 1e-2:
                moved += 1
            require(abs(Float64(f[t]) - want0) <= 1e-4,
                    "demons step, axis 0, voxel " + String(t) + ": " + String(f[t]) + " want " + String(want0))
            require(abs(Float64(f[n + t]) - want1) <= 1e-4,
                    "demons step, axis 1, voxel " + String(t) + ": " + String(f[n + t]) + " want " + String(want1))
    require(moved >= n // 4, "demons step: the fixture moves too few voxels (" + String(moved) + ")")
    _ = fix^
    _ = mov^
    _ = init^


def test_demons_shifted_ridge() raises:
    """Demons (12 iterations, the field smoothed with sigma 1) of a Gaussian ridge (sd 3) against the same ridge
    shifted by +1 along the last axis: m(x + u) = f(x) at u = (0, 1). The ridge is constant along the rows, so the
    row component is exactly 0; on both flanks (3 to 8 voxels from the centre, where the gradient is large) the
    column component lies within 0.4 of the shift; and the moving image warped by the field is far closer to the
    fixed one than before (squared difference below a quarter). A flipped speed sends the field the other way, a
    subtracted displacement makes it run past the shift, a smoothing that drops a tap shrinks it towards 0."""
    var h = 6
    var w = 32
    var n = h * w
    var fix = _ridge(h, w, 15.5, 3.0)
    var mov = _ridge(h, w, 16.5, 3.0)
    var ints: List[Int] = [2, 1, h, w, 12, 0]
    var f = _run(MI_OP_DEMONS, [Int(fix.unsafe_ptr()), Int(mov.unsafe_ptr()), Int(fix.unsafe_ptr())], 2 * n,
                 ints, [1.0])
    for t in range(n):
        require(f[t] == Float32(0), "demons of a ridge: no displacement across it, voxel " + String(t))
    for i in range(h):
        for j in range(w):
            var d = abs(Float64(j) - 15.5)
            if d >= 3.0 and d <= 8.0:
                var u = Float64(f[n + i * w + j])
                require(u > 0.6 and u < 1.4,
                        "demons of a ridge shifted by 1: the flank's field " + String(u) + " at column " + String(j))
    var wints: List[Int] = [2, 1, h, w, 1, h, w, 1, IMG_MODE_NEAREST, 0]
    var warped = _run(MI_OP_WARP, [Int(mov.unsafe_ptr()), Int(f.unsafe_ptr())], n, wints, [0.0])
    var before = Float64(0)
    var after = Float64(0)
    for t in range(n):
        var e0 = Float64(mov[t]) - Float64(fix[t])
        var e1 = Float64(warped[t]) - Float64(fix[t])
        before += e0 * e0
        after += e1 * e1
    require(after * 4.0 < before,
            "demons of a shifted ridge: squared difference " + String(before) + " -> " + String(after))
    _ = fix^
    _ = mov^
    _ = f^


def _register(transform: Int, metric: Int, levels: Int, iterations: Int, lr: Float64, sigma0: Float64,
              inputs: List[Int], h: Int, w: Int, mut y_out: List[Float32], mut values: List[Float32]) raises:
    """Operation 9 on an h x w pair (fixed, moving, initial parameters at `inputs`): `levels` 1 (shrink 1) or 2
    (shrink 2 then 1), sigma0 on the first level and 0 after it; the host column's words into y_out and values,
    and on the GPU build the device column's words compared with them."""
    var ints: List[Int] = [2, 1, h, w, 1, h, w, transform, metric, levels, iterations]
    ints.append(2 if levels > 1 else 1)
    for _ in range(MI_MAX_LEVELS - 1):
        ints.append(1)
    var floats: List[Float64] = [lr, sigma0]
    for _ in range(MI_MAX_LEVELS - 1):
        floats.append(0.0)
    var a = _reg_addresses(inputs, Int(y_out.unsafe_ptr()), Int(values.unsafe_ptr()))
    _ = host_operation(MI_OP_REGISTER, a, ints, floats)
    comptime if not CPU_COLUMN_BUILD:
        # Operation 9 writes rank^2 + rank result words and leaves the rest of the buffer untouched on both columns:
        # start the device buffer from the host buffer's own fill (its words before the host run are the caller's
        # fill, which every caller sets to -7), so the untouched tail compares fill with fill.
        var dout = List[Float32](length=len(y_out), fill=Float32(-7))
        var dvalues = List[Float32](length=len(values), fill=Float32(-1))
        var da = _reg_addresses(inputs, Int(dout.unsafe_ptr()), Int(dvalues.unsafe_ptr()))
        _ = device_operation(MI_OP_REGISTER, da, ints, floats)
        assert_same_words[DType.float32](dout, y_out, "register: device vs host column")
        assert_same_words[DType.float32](dvalues, values, "register metric: device vs host column")


def test_correlation_value_of_a_shifted_image() raises:
    """The correlation metric at the identity (one level, shrink 1, no smoothing, one step of learning rate 0) of
    a blob against the blob shifted by (1, 1.5): every voxel maps onto itself, so the value is minus the squared
    Pearson correlation of the two images, worked here in float64 (about -0.84 by construction; -1 for equal
    images, so a cross sum that reads f f instead of f m, or a flipped sign, moves it)."""
    var h = 20
    var w = 20
    var n = h * w
    var fix = _gauss(h, w, 9.5, 9.5, 3.0)
    var mov = _gauss(h, w, 10.5, 11.0, 3.0)
    var init = List[Float32](length=12, fill=Float32(0))
    var inputs: List[Int] = [Int(fix.unsafe_ptr()), Int(mov.unsafe_ptr()), Int(init.unsafe_ptr())]
    var y_out = List[Float32](length=12, fill=Float32(-7))
    var values = List[Float32](length=MI_MAX_LEVELS, fill=Float32(-1))
    _register(MI_TRANSFORM_RIGID, MI_METRIC_CORRELATION, 1, 1, 0.0, 0.0, inputs, h, w, y_out, values)
    var sf = Float64(0)
    var sm = Float64(0)
    for t in range(n):
        sf += Float64(fix[t])
        sm += Float64(mov[t])
    var fbar = sf / Float64(n)
    var mbar = sm / Float64(n)
    var sff = Float64(0)
    var smm = Float64(0)
    var sfm = Float64(0)
    for t in range(n):
        var df = Float64(fix[t]) - fbar
        var dm = Float64(mov[t]) - mbar
        sff += df * df
        smm += dm * dm
        sfm += df * dm
    var want = -(sfm * sfm) / (sff * smm)
    require(want < -0.5 and want > -0.95, "correlation fixture: the images must differ (" + String(want) + ")")
    require(abs(Float64(values[0]) - want) < 5e-4,
            "correlation metric of a shifted image: " + String(values[0]) + " want " + String(want))
    _ = fix^
    _ = mov^
    _ = init^


def test_shifted_registration_recovers_the_shift() raises:
    """Rigid registration (two levels, shrink 2 with sigma 1 then 1, 40 steps each) of a centred blob (sd 3) to the
    blob shifted by s = (-1, 1.5), with mean squares (learning rate 100) and with correlation (5): the fixed blob's
    centre c must map to c + s (y = matrix c + offset, scipy's pair) within a quarter voxel. The blob is round and
    centred, so any angle leaves the answer c + b; the translation is known by construction. A translation that
    steps up the gradient runs away from it."""
    var h = 24
    var w = 24
    var c = Float64(11.5)
    var s0 = Float64(-1.0)
    var s1 = Float64(1.5)
    var fix = _gauss(h, w, c, c, 3.0)
    var mov = _gauss(h, w, c + s0, c + s1, 3.0)
    var init = List[Float32](length=12, fill=Float32(0))
    var inputs: List[Int] = [Int(fix.unsafe_ptr()), Int(mov.unsafe_ptr()), Int(init.unsafe_ptr())]
    var metrics: List[Int] = [MI_METRIC_MEAN_SQUARES, MI_METRIC_CORRELATION]
    for k in range(len(metrics)):
        var metric = metrics[k]
        var lr = 100.0 if metric == MI_METRIC_MEAN_SQUARES else 5.0
        var y_out = List[Float32](length=12, fill=Float32(-7))
        var values = List[Float32](length=MI_MAX_LEVELS, fill=Float32(-1))
        _register(MI_TRANSFORM_RIGID, metric, 2, 40, lr, 1.0, inputs, h, w, y_out, values)
        var y0 = Float64(y_out[0]) * c + Float64(y_out[1]) * c + Float64(y_out[4])
        var y1 = Float64(y_out[2]) * c + Float64(y_out[3]) * c + Float64(y_out[5])
        require(abs(y0 - (c + s0)) < 0.25 and abs(y1 - (c + s1)) < 0.25,
                "registration of a shifted blob (metric " + String(metric) + "): the centre maps to ("
                + String(y0) + ", " + String(y1) + "), want (" + String(c + s0) + ", " + String(c + s1) + ")")
    _ = fix^
    _ = mov^
    _ = init^


def test_shrunk_level_words() raises:
    """The level words of a shrink-2 level (16 x 12 -> 8 x 6, both images) for A = diag(2, 0.5), b = (1, -2), from
    skimage's grid rule: S = 2, level index o at full index 2 o + 0.5, so t - c = (0.5 - 7.5, 0.5 - 5.5) = (-7, -5);
    M = A S_f / S_m = A; v_i = (sum_j A_ij (t_j - c_j) + c_i + b_i - t_i) / S = (-3, 0.25). Every word is exact."""
    var a = List[Float32](length=9, fill=Float32(0))
    a[0] = Float32(2)
    a[4] = Float32(0.5)
    var b = List[Float32](length=3, fill=Float32(0))
    b[0] = Float32(1)
    b[1] = Float32(-2)
    var full: List[Int] = [16, 12]
    var level: List[Int] = [8, 6]
    var wds = mi_level_coef(a, b, 2, full, level, full, level)
    require(wds[RC_SF] == Float32(2) and wds[RC_SF + 1] == Float32(2), "shrunk level: S_f = 2")
    require(wds[RC_HM] == Float32(0.5) and wds[RC_HM + 1] == Float32(0.5), "shrunk level: 1 / S_m = 0.5")
    require(wds[RC_TC] == Float32(-7) and wds[RC_TC + 1] == Float32(-5),
            "shrunk level: the grid offset minus the centre (" + String(wds[RC_TC]) + ", " + String(wds[RC_TC + 1])
            + "), want (-7, -5)")
    require(wds[RC_M] == Float32(2) and wds[RC_M + 1] == Float32(0) and wds[RC_M + 3] == Float32(0)
            and wds[RC_M + 4] == Float32(0.5), "shrunk level: M = A")
    require(wds[RC_V] == Float32(-3) and wds[RC_V + 1] == Float32(0.25),
            "shrunk level: v (" + String(wds[RC_V]) + ", " + String(wds[RC_V + 1]) + "), want (-3, 0.25)")


def run_checks() raises:
    test_identity_level_words()
    test_rotation_derivative()
    test_mean_squares_gradient()
    test_self_registration_is_identity()
    test_identity_transforms()
    test_demons_self()
    test_demons_one_step_definition()
    test_demons_shifted_ridge()
    test_correlation_value_of_a_shifted_image()
    test_shifted_registration_recovers_the_shift()
    test_shrunk_level_words()
