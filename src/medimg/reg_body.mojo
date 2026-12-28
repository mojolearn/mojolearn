# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Image registration and transforms of the medimg family (lane nf-medimg, 2026-12-01): the per-voxel bodies, written
ONCE for the device kernels (medimg/reg_device.mojo) and the host column (medimg/host/reg_host.mojo). No GPU import,
no allocation, no launch, no Python. Every interpolation is the image family's gather body
(image/resample_body.mojo `img_gather_point`, the map_coordinates rule, called, never copied) and every smoothing of a
field its correlate body (`img_correlate_point`).

COORDINATES are array indices. A volume's lengths are padded at the FRONT to three axes; `rank` (1..3) of them are
real, and a coordinate array holds `rank` planes (coords[i * n + t], plane i the i-th real axis, scipy
map_coordinates' layout). A displacement field is the same: (rank, *shape), plane i the displacement along real axis
i, in voxels (MONAI's DDF layout without the batch axis).

THE REGISTRATION SUMS of one voxel of the fixed image (medimg/reg_finish.mojo turns them into the metric and its
gradient): a voxel counts when its mapped coordinate lies inside the moving image on every axis (ITK's valid
points); r = m - f, h_i = the moving image's gradient along axis i at the mapped point times the level's 1 / S_m,i,
xc_j = the voxel's centred full-resolution coordinate along axis j. Mean squares, 2 + R words (R = rank^2 + rank):
[count, r^2, r h_i xc_j (i, j row-major), r h_i]. Correlation, 6 + 3 R words: [count, f, m, f^2, m^2, f m], then
the R words with weight f, with weight m and with weight 1. A lane adds its voxels' words in voxel order from 0.0;
the lanes fold in the fixed tree (medimg/body.mojo's rule) and the chunks in chunk order.

THE PINNED DECISIONS: the valid-point test `0 <= c <= n - 1` on the mapped word; the moving gradient's one-sided
difference on the first and last plane; the demons update's zero below the denominator threshold 1e-9 (ITK's
DenominatorThreshold) and outside the moving image; every iteration of a fixed schedule runs (no stopping test).
"""
from image.resample_body import (
    ImgF32Ptr, ImgI32Ptr, IW_IN, img_add, img_sub, img_mul, img_div, img_gather_point,
)
from medimg.body import MiF32Ptr, MiI32Ptr

#: The most registration sums of one voxel (the correlation metric in 3-D: 6 + 3 (9 + 3)).
comptime MI_REG_MAX_TERMS = 42
#: Threads of one registration reduction block and lanes of its fixed tree (the sums' shared pages are
#: MI_REG_TPB * MI_REG_MAX_TERMS float32 words: 10.5 KiB, inside every vendor's limit, Metal's 32 KiB included).
comptime MI_REG_TPB = 64
#: Voxels one lane reads of a chunk.
comptime MI_REG_STEPS = 16
comptime MI_REG_CHUNK = MI_REG_TPB * MI_REG_STEPS

comptime MI_METRIC_MEAN_SQUARES = 0
comptime MI_METRIC_CORRELATION = 1

# the level coefficient words (Float32), medimg/reg_finish.mojo `mi_level_coef`
comptime RC_M = 0  # 3 x 3, row-major over the real axes
comptime RC_V = 9  # 3
comptime RC_SF = 12  # 3: fixed level -> full scale
comptime RC_TC = 15  # 3: fixed level offset minus the centre
comptime RC_HM = 18  # 3: 1 / S_m
comptime RC_LEN = 21

#: ITK DemonsRegistrationFunction's DenominatorThreshold.
comptime MI_DEMONS_DENOMINATOR = Float32(1e-9)


@always_inline
def mi_reg_terms(metric: Int, rank: Int) -> Int:
    var r = rank * rank + rank
    return 2 + r if metric == MI_METRIC_MEAN_SQUARES else 6 + 3 * r


@always_inline
def mi_real_index(t: Int, r: Int, rank: Int, d0: Int, d1: Int, d2: Int) -> Int:
    """Voxel t's index along real axis r (the padded axis 3 - rank + r)."""
    var pa = 3 - rank + r
    if pa == 2:
        return t % d2
    if pa == 1:
        return (t // d2) % d1
    return t // (d1 * d2)


@always_inline
def mi_real_stride(r: Int, rank: Int, d1: Int, d2: Int) -> Int:
    var pa = 3 - rank + r
    if pa == 2:
        return 1
    if pa == 1:
        return d2
    return d1 * d2


@always_inline
def mi_real_len(r: Int, rank: Int, d0: Int, d1: Int, d2: Int) -> Int:
    var pa = 3 - rank + r
    if pa == 2:
        return d2
    if pa == 1:
        return d1
    return d0


@always_inline
def mi_affine_coord_point(coef: MiF32Ptr, coords: MiF32Ptr, t: Int, n: Int, rank: Int, d0: Int, d1: Int, d2: Int):
    """coords[i n + t] = v_i + sum_j M_ij x_j (j ascending, from v_i): voxel t mapped by the words M, v at coef."""
    for i in range(rank):  # small-loop(rank <= 3)
        var acc = coef[unsafe_offset=RC_V + i]
        for j in range(rank):  # small-loop(rank <= 3)
            acc = img_add(acc, img_mul(coef[unsafe_offset=RC_M + 3 * i + j], Float32(mi_real_index(t, j, rank, d0, d1, d2))))
        coords[unsafe_offset=i * n + t] = acc


@always_inline
def mi_field_coord_point(field: MiF32Ptr, coords: MiF32Ptr, t: Int, n: Int, rank: Int, d0: Int, d1: Int, d2: Int):
    """coords[i n + t] = x_i + u_i(t): voxel t displaced by the field (scipy map_coordinates(grid + field))."""
    for i in range(rank):  # small-loop(rank <= 3)
        coords[unsafe_offset=i * n + t] = img_add(Float32(mi_real_index(t, i, rank, d0, d1, d2)), field[unsafe_offset=i * n + t])


@always_inline
def mi_compose_point(first: ImgF32Ptr, second: MiF32Ptr, coords: ImgF32Ptr, pi: ImgI32Ptr, pf: ImgF32Ptr,
                     dst: MiF32Ptr, t: Int, n: Int, rank: Int):
    """c_i(x) = b_i(x) + a_i(x + b(x)) at voxel t: the second field plus the first read where the second points (the
    one body of compose_displacement_fields; lane cov-nf-d, 2026-12-01: the device kernel and the host task each
    carried this sum, now both call it, same words, bits unchanged)."""
    for i in range(rank):  # small-loop(rank <= 3)
        dst[unsafe_offset=i * n + t] = img_add(second[unsafe_offset=i * n + t], img_gather_point(first.unsafe_offset(i * n), coords, pi, pf, t, n))


@always_inline
def mi_inside(coords: MiF32Ptr, pi: ImgI32Ptr, t: Int, n: Int, rank: Int) -> Bool:
    """Whether voxel t's mapped coordinate lies in [0, n_i - 1] on every real axis of the gathered image."""
    for i in range(rank):  # small-loop(rank <= 3)
        var c = coords[unsafe_offset=i * n + t]
        if not (c >= Float32(0) and c <= Float32(Int(pi[unsafe_offset=IW_IN + i]) - 1)):
            return False
    return True


@always_inline
def mi_grad_point(src: MiF32Ptr, t: Int, r: Int, rank: Int, d0: Int, d1: Int, d2: Int) -> Float32:
    """The image's derivative along real axis r at voxel t: (x[t + s] - x[t - s]) / 2 inside, one-sided on the first
    and last plane, 0 on an axis of length 1 (ITK's central difference with a one-sided border)."""
    var len_ = mi_real_len(r, rank, d0, d1, d2)
    if len_ <= 1:
        return Float32(0)
    var i = mi_real_index(t, r, rank, d0, d1, d2)
    var s = mi_real_stride(r, rank, d1, d2)
    if i == 0:
        return img_sub(src[unsafe_offset=t + s], src[unsafe_offset=t])
    if i == len_ - 1:
        return img_sub(src[unsafe_offset=t], src[unsafe_offset=t - s])
    return img_mul(img_sub(src[unsafe_offset=t + s], src[unsafe_offset=t - s]), Float32(0.5))


@always_inline
def mi_reg_voxel(fix: MiF32Ptr, mov: ImgF32Ptr, grad: ImgF32Ptr, n_mov: Int, coords: ImgF32Ptr, pi: ImgI32Ptr,
                 pf: ImgF32Ptr, coef: MiF32Ptr, metric: Int, rank: Int, d0: Int, d1: Int, d2: Int, n: Int, t: Int,
                 mut acc: Array[Float32, MI_REG_MAX_TERMS]):
    """Voxel t's registration sums added to `acc` (the module docstring's words; nothing for an invalid point)."""
    if not mi_inside(coords, pi, t, n, rank):
        return
    var m = img_gather_point(mov, coords, pi, pf, t, n)
    var f = fix[unsafe_offset=t]
    var h = Array[Float32, 3](fill=Float32(0))
    var xc = Array[Float32, 3](fill=Float32(0))
    for i in range(rank):  # small-loop(rank <= 3)
        h[i] = img_mul(img_gather_point(grad.unsafe_offset(i * n_mov), coords, pi, pf, t, n), coef[unsafe_offset=RC_HM + i])
        xc[i] = img_add(img_mul(coef[unsafe_offset=RC_SF + i], Float32(mi_real_index(t, i, rank, d0, d1, d2))), coef[unsafe_offset=RC_TC + i])
    var r2 = rank * rank
    var rr = r2 + rank
    acc[0] = img_add(acc[0], Float32(1))
    if metric == MI_METRIC_MEAN_SQUARES:
        var r = img_sub(m, f)
        acc[1] = img_add(acc[1], img_mul(r, r))
        for i in range(rank):  # small-loop(rank <= 3)
            var rh = img_mul(r, h[i])
            for j in range(rank):  # small-loop(rank <= 3)
                acc[2 + i * rank + j] = img_add(acc[2 + i * rank + j], img_mul(rh, xc[j]))
            acc[2 + r2 + i] = img_add(acc[2 + r2 + i], rh)
        return
    acc[1] = img_add(acc[1], f)
    acc[2] = img_add(acc[2], m)
    acc[3] = img_add(acc[3], img_mul(f, f))
    acc[4] = img_add(acc[4], img_mul(m, m))
    acc[5] = img_add(acc[5], img_mul(f, m))
    for wk in range(3):  # small-loop(the three weights f, m, 1)
        var w = f if wk == 0 else (m if wk == 1 else Float32(1))
        var base = 6 + wk * rr
        for i in range(rank):  # small-loop(rank <= 3)
            var wh = h[i] if wk == 2 else img_mul(w, h[i])
            for j in range(rank):  # small-loop(rank <= 3)
                acc[base + i * rank + j] = img_add(acc[base + i * rank + j], img_mul(wh, xc[j]))
            acc[base + r2 + i] = img_add(acc[base + r2 + i], wh)


@always_inline
def mi_reg_lane(fix: MiF32Ptr, mov: ImgF32Ptr, grad: ImgF32Ptr, n_mov: Int, coords: ImgF32Ptr, pi: ImgI32Ptr,
                pf: ImgF32Ptr, coef: MiF32Ptr, metric: Int, rank: Int, d0: Int, d1: Int, d2: Int, n: Int,
                start: Int, stop: Int, t: Int, mut acc: Array[Float32, MI_REG_MAX_TERMS]):
    """Lane t's sums over voxels start + t, start + t + MI_REG_TPB, .. < stop, in that order from 0.0."""
    var j = start + t
    while j < stop:  # small-loop(MI_REG_STEPS voxels of one lane)
        mi_reg_voxel(fix, mov, grad, n_mov, coords, pi, pf, coef, metric, rank, d0, d1, d2, n, j, acc)
        j += MI_REG_TPB


@always_inline
def mi_demons_point(fix: MiF32Ptr, fgrad: MiF32Ptr, mov: ImgF32Ptr, coords: ImgF32Ptr, pi: ImgI32Ptr, pf: ImgF32Ptr,
                    field: MiF32Ptr, dst: MiF32Ptr, normalizer: Float32, t: Int, n: Int, rank: Int):
    """One Thirion demons step at voxel t (ITK DemonsRegistrationFunction with the fixed image's gradient):
    speed = f - m(x + u), du = speed grad f / (|grad f|^2 + speed^2 / K), 0 below the denominator threshold or
    outside the moving image; dst = u + du, plane by plane."""
    var inside = mi_inside(coords, pi, t, n, rank)
    var speed = Float32(0)
    var den = Float32(0)
    if inside:
        speed = img_sub(fix[unsafe_offset=t], img_gather_point(mov, coords, pi, pf, t, n))
        var g2 = Float32(0)
        for i in range(rank):  # small-loop(rank <= 3)
            var g = fgrad[unsafe_offset=i * n + t]
            g2 = img_add(g2, img_mul(g, g))
        den = img_add(g2, img_div(img_mul(speed, speed), normalizer))
    var live = inside and not (den < MI_DEMONS_DENOMINATOR)
    for i in range(rank):  # small-loop(rank <= 3)
        var u = field[unsafe_offset=i * n + t]
        if live:
            u = img_add(u, img_div(img_mul(speed, fgrad[unsafe_offset=i * n + t]), den))
        dst[unsafe_offset=i * n + t] = u
