# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The p-sized algebra of a registration step (lane nf-medimg, 2026-12-01): HOST CODE ONLY, run on the CPU by both
columns (the GPU column downloads its sums each step and finishes here, as the survival Cox model's Newton step
does), so it is one body for every column. Float32 throughout, every product and quotient pinned
(image/resample_body.mojo `img_*`), the sine and cosine the portable ones (checks/numerics.mojo): the same words on
every host, whatever its libm or its fused multiply-add. No GPU import.

THE TRANSFORM maps a fixed-image index x to a moving-image index y = A (x - c) + c + b, c the fixed image's centre
(n - 1) / 2 per axis. Its parameters: affine, A row-major then b; rigid, the angles then b (2-D: one angle,
A = [[cos, -sin], [sin, cos]]; 3-D: angles (alpha, beta, gamma) with A = Rz(gamma) Rx(alpha) Ry(beta), ITK's
Euler3DTransform order, Rx turning the plane of axes (1, 2), Ry of (0, 2), Rz of (0, 1)). The result is reported as
scipy's affine_transform pair: matrix A and offset c + b - A c.

THE SCHEDULE is fixed: every level runs `number_of_iterations` steps p <- p - learning_rate * s * grad, s = 1 for a
translation and 1 / s2 for an angle or a matrix entry (s2 = the mean over the axes of (n^2 - 1) / 12, the variance of
a centred index: the same move per unit of gradient at the image's edge). There is no stopping test.
"""
from checks.numerics import portable_sinf, portable_cosf
from image.resample_body import img_add, img_sub, img_mul, img_div
from medimg.body import mi_nan
from medimg.reg_body import RC_M, RC_V, RC_SF, RC_TC, RC_HM, RC_LEN, MI_METRIC_MEAN_SQUARES

comptime MI_TRANSFORM_RIGID = 0
comptime MI_TRANSFORM_AFFINE = 1


def mi_angle_count(rank: Int) -> Int:
    return 0 if rank < 2 else (1 if rank == 2 else 3)


def mi_param_count(transform: Int, rank: Int) -> Int:
    if transform == MI_TRANSFORM_AFFINE:
        return rank * rank + rank
    return mi_angle_count(rank) + rank


def _mm3(x: List[Float32], y: List[Float32]) -> List[Float32]:
    """The 3 x 3 product x y (row-major), each entry summed over k ascending from its first product."""
    var y_out = List[Float32](length=9, fill=Float32(0))
    for i in range(3):  # small-loop(3 rows)
        for j in range(3):  # small-loop(3 columns)
            var acc = img_mul(x[3 * i], y[j])
            for k in range(1, 3):  # small-loop(3 terms)
                acc = img_add(acc, img_mul(x[3 * i + k], y[3 * k + j]))
            y_out[3 * i + j] = acc
    return y_out^


def _rot(axis: Int, angle: Float32, deriv: Bool) -> List[Float32]:
    """The rotation turning the plane of the two axes other than `axis` (or its derivative), 3 x 3 row-major."""
    var c = portable_cosf(angle)
    var s = portable_sinf(angle)
    var m = List[Float32](length=9, fill=Float32(0))
    var p = 1 if axis == 0 else 0
    var q = 2 if axis != 2 else 1
    if not deriv:
        m[3 * axis + axis] = Float32(1)
        m[3 * p + p] = c
        m[3 * q + q] = c
        m[3 * p + q] = -s
        m[3 * q + p] = s
        return m^
    m[3 * p + p] = -s
    m[3 * q + q] = -s
    m[3 * p + q] = -c
    m[3 * q + p] = c
    return m^


def mi_transform_matrix(transform: Int, rank: Int, params: List[Float32], mut a: List[Float32],
                        mut b: List[Float32], mut da: List[List[Float32]]):
    """A (3 x 3 row-major, the real rank x rank block), b (3) and, for a rigid transform, dA / d angle_k (3 x 3 each)
    from the parameters."""
    a = List[Float32](length=9, fill=Float32(0))
    b = List[Float32](length=3, fill=Float32(0))
    da = List[List[Float32]]()
    var nb = mi_param_count(transform, rank) - rank
    for i in range(rank):  # small-loop(rank <= 3)
        b[i] = params[nb + i]
    if transform == MI_TRANSFORM_AFFINE:
        for i in range(rank):  # small-loop(rank <= 3)
            for j in range(rank):  # small-loop(rank <= 3)
                a[3 * i + j] = params[i * rank + j]
        return
    if rank == 1:
        a[0] = Float32(1)
        return
    if rank == 2:
        var c = portable_cosf(params[0])
        var s = portable_sinf(params[0])
        a[0] = c
        a[1] = -s
        a[3] = s
        a[4] = c
        var d = List[Float32](length=9, fill=Float32(0))
        d[0] = -s
        d[1] = -c
        d[3] = c
        d[4] = -s
        da.append(d^)
        return
    var rx = _rot(0, params[0], False)
    var ry = _rot(1, params[1], False)
    var rz = _rot(2, params[2], False)
    a = _mm3(_mm3(rz, rx), ry)
    da.append(_mm3(_mm3(rz, _rot(0, params[0], True)), ry))
    da.append(_mm3(_mm3(rz, rx), _rot(1, params[1], True)))
    da.append(_mm3(_mm3(_rot(2, params[2], True), rx), ry))


def _grid_scale(n_full: Int, n_level: Int) -> Float32:
    return img_div(Float32(n_full), Float32(n_level))


def _grid_shift(scale: Float32) -> Float32:
    """skimage resize's grid rule: level index o sits at full index scale o + (scale / 2 - 1 / 2)."""
    return img_sub(img_mul(scale, Float32(0.5)), Float32(0.5))


def mi_level_coef(a: List[Float32], b: List[Float32], rank: Int, nf: List[Int], nfl: List[Int], nm: List[Int],
                  nml: List[Int]) -> List[Float32]:
    """The coefficient words of one level (medimg/reg_body.mojo RC_*): the fixed-level index x_l maps to the
    moving-level index M x_l + v with M_ij = A_ij S_f,j / S_m,i and v_i = (sum_j A_ij (t_f,j - c_j) + c_i + b_i -
    t_m,i) / S_m,i; the fixed-level scale S_f, the centred offset t_f - c and 1 / S_m for the gradient sums."""
    var w = List[Float32](length=RC_LEN, fill=Float32(0))
    var sf = List[Float32](length=3, fill=Float32(1))
    var tc = List[Float32](length=3, fill=Float32(0))
    for j in range(rank):  # small-loop(rank <= 3)
        sf[j] = _grid_scale(nf[j], nfl[j])
        var centre = img_mul(Float32(nf[j] - 1), Float32(0.5))
        tc[j] = img_sub(_grid_shift(sf[j]), centre)
        w[RC_SF + j] = sf[j]
        w[RC_TC + j] = tc[j]
    for i in range(rank):  # small-loop(rank <= 3)
        var sm = _grid_scale(nm[i], nml[i])
        var tm = _grid_shift(sm)
        w[RC_HM + i] = img_div(Float32(1), sm)
        var acc = img_mul(a[3 * i], tc[0])
        for j in range(1, rank):  # small-loop(rank <= 3)
            acc = img_add(acc, img_mul(a[3 * i + j], tc[j]))
        var centre_i = img_mul(Float32(nf[i] - 1), Float32(0.5))
        acc = img_sub(img_add(img_add(acc, centre_i), b[i]), tm)
        w[RC_V + i] = img_div(acc, sm)
        for j in range(rank):  # small-loop(rank <= 3)
            w[RC_M + 3 * i + j] = img_div(img_mul(a[3 * i + j], sf[j]), sm)
    return w^


def mi_metric_grad(sums: List[Float32], metric: Int, rank: Int, mut grad: List[Float32]) -> Float32:
    """The metric value and its gradient with respect to A (row-major, rank x rank) then b, from one step's sums
    (medimg/reg_body.mojo); NaN and a zero gradient when no voxel counted (or, for the correlation, a constant
    image)."""
    var r2 = rank * rank
    var rr = r2 + rank
    grad = List[Float32](length=rr, fill=Float32(0))
    var n = sums[0]
    if not (n > Float32(0)):
        return mi_nan()
    if metric == MI_METRIC_MEAN_SQUARES:
        var two_n = img_div(Float32(2), n)
        for k in range(rr):  # small-loop(the parameters' sums)
            grad[k] = img_mul(two_n, sums[2 + k])
        return img_div(sums[1], n)
    var fbar = img_div(sums[1], n)
    var mbar = img_div(sums[2], n)
    var sff = img_sub(sums[3], img_mul(sums[1], fbar))
    var smm = img_sub(sums[4], img_mul(sums[2], mbar))
    var sfm = img_sub(sums[5], img_mul(sums[1], mbar))
    var den = img_mul(sff, smm)
    if not (den > Float32(0)):
        return mi_nan()
    var sfm2 = img_mul(sfm, sfm)
    var a1 = img_div(img_mul(Float32(-2), sfm), den)
    var a2 = img_div(sfm2, img_mul(den, smm))
    for k in range(rr):  # small-loop(the parameters' sums)
        var dfm = img_sub(sums[6 + k], img_mul(fbar, sums[6 + 2 * rr + k]))
        var dmm = img_mul(Float32(2), img_sub(sums[6 + rr + k], img_mul(mbar, sums[6 + 2 * rr + k])))
        grad[k] = img_add(img_mul(a1, dfm), img_mul(a2, dmm))
    return -img_div(sfm2, den)


def mi_linear_scale(rank: Int, nf: List[Int]) -> Float32:
    """1 / s2, s2 the mean over the axes of (n^2 - 1) / 12; 1 when every axis has length 1."""
    var s2 = Float32(0)
    for j in range(rank):  # small-loop(rank <= 3)
        s2 = img_add(s2, img_div(Float32(nf[j] * nf[j] - 1), Float32(12)))
    s2 = img_div(s2, Float32(rank))
    if not (s2 > Float32(0)):
        return Float32(1)
    return img_div(Float32(1), s2)


def mi_param_step(transform: Int, rank: Int, mut params: List[Float32], grad: List[Float32],
                  da: List[List[Float32]], learning_rate: Float32, scale: Float32):
    """p <- p - learning_rate * s * dL/dp: an affine entry's gradient is the A sum itself; an angle's is
    sum_ij dL/dA_ij dA_ij/d angle (i, j ascending); a translation's the b sum."""
    var r2 = rank * rank
    var step = img_mul(learning_rate, scale)
    var nb = mi_param_count(transform, rank) - rank
    if transform == MI_TRANSFORM_AFFINE:
        for k in range(r2):  # small-loop(rank^2 entries)
            params[k] = img_sub(params[k], img_mul(step, grad[k]))
    else:
        for k in range(nb):  # small-loop(at most 3 angles)
            var g = Float32(0)
            for i in range(rank):  # small-loop(rank <= 3)
                for j in range(rank):  # small-loop(rank <= 3)
                    g = img_add(g, img_mul(grad[i * rank + j], da[k][3 * i + j]))
            params[k] = img_sub(params[k], img_mul(step, g))
    for i in range(rank):  # small-loop(rank <= 3)
        params[nb + i] = img_sub(params[nb + i], img_mul(learning_rate, grad[r2 + i]))


def mi_scipy_pair(a: List[Float32], b: List[Float32], rank: Int, nf: List[Int], mut matrix: List[Float32],
                  mut offset: List[Float32]):
    """scipy affine_transform's (matrix, offset) of y = A (x - c) + c + b: matrix A, offset c + b - A c."""
    matrix = List[Float32](length=rank * rank, fill=Float32(0))
    offset = List[Float32](length=rank, fill=Float32(0))
    for i in range(rank):  # small-loop(rank <= 3)
        var ac = Float32(0)
        for j in range(rank):  # small-loop(rank <= 3)
            matrix[i * rank + j] = a[3 * i + j]
            ac = img_add(ac, img_mul(a[3 * i + j], img_mul(Float32(nf[j] - 1), Float32(0.5))))
        offset[i] = img_sub(img_add(img_mul(Float32(nf[i] - 1), Float32(0.5)), b[i]), ac)
