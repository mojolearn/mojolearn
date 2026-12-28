# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Image registration and transforms on the host column (lane nf-medimg, 2026-12-01). HOST ONLY: no DeviceContext,
no kernel. Every operation is medimg/reg_device.mojo's, step for step: the pyramid through the image family's host
zoom (image/host/resample_host.mojo `image_zoom_host`, whose words are its device twin's), the same bodies per voxel
(medimg/reg_body.mojo), each registration chunk's MI_REG_TPB lanes and their fixed tree reproduced, the chunks
folded in chunk order, the same step algebra (medimg/reg_finish.mojo). So the CPU column's words are the device's.

Independent units split across the host pool (`host_parallelize`): contiguous ranges of voxels for every per-voxel
step, ranges of chunks for the registration sums (each chunk's lanes and tree inside one task), the field's planes
and voxels for the Gaussian.
"""
from std.math import ceildiv

from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from image.resample_body import (
    ImgF32Ptr, ImgI32Ptr, IMG_MODE_NEAREST, IMG_FMODE_NEAREST, img_add, img_gather_point, img_correlate_point,
)
from image.image_plan import img_gauss_weights, img_gauss_radius
from image.host.resample_host import image_zoom_host, image_map_coordinates_host
from medimg.body import MiF32Ptr, mi_tree_add
from medimg.reg_body import (
    MI_REG_MAX_TERMS, MI_REG_TPB, MI_REG_CHUNK, RC_LEN, mi_reg_terms, mi_affine_coord_point, mi_field_coord_point,
    mi_grad_point, mi_reg_lane, mi_demons_point, mi_compose_point,
)
from medimg.reg_finish import (
    mi_param_count, mi_transform_matrix, mi_level_coef, mi_metric_grad, mi_linear_scale, mi_param_step,
    mi_scipy_pair,
)
from medimg.reg_plan import (
    mi_real_dims, mi_pad_front, mi_count, mi_level_dims, mi_zoom_words, mi_gather_stage, mi_map_words,
)
from medimg.plan import (
    GR_RANK, GR_FIX, GR_MOV, GR_TRANSFORM, GR_METRIC, GR_LEVELS, GR_ITERATIONS, GR_SHRINK, GF_LR, GF_SIGMA,
    RA_FIXED, RA_MOVING, RA_INIT, RA_RESULT, RA_VALUES, RA_HISTORY,
    DW_RANK, DW_DIMS, DW_ITERATIONS, DW_HAS_INIT, DF_SIGMA, AW_RANK, AW_IN, AW_OUT, AW_ORDER, AW_MODE, AF_CVAL,
    AW_PREFILTER, CW_RANK, CW_DIMS, mi_check_dims,
)


@always_inline
def _f(addr: Int) -> MiF32Ptr:
    return MiF32Ptr(unsafe_from_address=addr)


@always_inline
def _i(addr: Int) -> ImgI32Ptr:
    return ImgI32Ptr(unsafe_from_address=addr)


@always_inline
def _af(l: List[Float32]) -> Int:
    return Int(l.unsafe_ptr())


@always_inline
def _ai(l: List[Int32]) -> Int:
    return Int(l.unsafe_ptr())


def _tasks(n: Int, cost: Int) -> Int:
    return host_predict_task_count_work(n, n * max(cost, 1))


def _grad_host(src: Int, dst: Int, n: Int, rank: Int, d0: Int, d1: Int, d2: Int):
    var tasks = _tasks(n, 4 * rank)
    var chunk = ceildiv(max(n, 1), tasks)

    def task(u: Int) {imm src, imm dst, imm n, imm rank, imm d0, imm d1, imm d2, imm chunk}:
        var s = _f(src)
        var o = _f(dst)
        for t in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one task's voxels)
            for r in range(rank):  # small-loop(rank <= 3)
                o[unsafe_offset=r * n + t] = mi_grad_point(s, t, r, rank, d0, d1, d2)

    host_parallelize(task, tasks)


def _affine_coords_host(coef: Int, coords: Int, n: Int, rank: Int, d0: Int, d1: Int, d2: Int):
    var tasks = _tasks(n, 4 * rank)
    var chunk = ceildiv(max(n, 1), tasks)

    def task(u: Int) {imm coef, imm coords, imm n, imm rank, imm d0, imm d1, imm d2, imm chunk}:
        for t in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one task's voxels)
            mi_affine_coord_point(_f(coef), _f(coords), t, n, rank, d0, d1, d2)

    host_parallelize(task, tasks)


def _field_coords_host(field: Int, coords: Int, n: Int, rank: Int, d0: Int, d1: Int, d2: Int):
    var tasks = _tasks(n, 2 * rank)
    var chunk = ceildiv(max(n, 1), tasks)

    def task(u: Int) {imm field, imm coords, imm n, imm rank, imm d0, imm d1, imm d2, imm chunk}:
        for t in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one task's voxels)
            mi_field_coord_point(_f(field), _f(coords), t, n, rank, d0, d1, d2)

    host_parallelize(task, tasks)


def _gather_host(src: Int, coords: Int, pi: Int, pf: Int, dst: Int, n: Int):
    var tasks = _tasks(n, 16)
    var chunk = ceildiv(max(n, 1), tasks)

    def task(u: Int) {imm src, imm coords, imm pi, imm pf, imm dst, imm n, imm chunk}:
        var o = _f(dst)
        for t in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one task's voxels)
            o[unsafe_offset=t] = img_gather_point(_f(src), _f(coords), _i(pi), _f(pf), t, n)

    host_parallelize(task, tasks)


def _level_image(src: Int, in_real: List[Int], out_real: List[Int], sigma: Float64) raises -> List[Float32]:
    """One pyramid level through the image family's host zoom (medimg/reg_plan.mojo)."""
    var y_out = List[Float32](length=max(mi_count(out_real), 1), fill=Float32(0))
    var ints = List[Int]()
    var floats = List[Float64]()
    mi_zoom_words(in_real, out_real, sigma, ints, floats)
    var a: List[Int] = [src, Int(y_out.unsafe_ptr())]
    image_zoom_host(a, ints, floats)
    return y_out^


def _reg_sums_host(fix: Int, mov: Int, grad: Int, n_mov: Int, coords: Int, pi: Int, pf: Int, coef: Int,
                   metric: Int, terms: Int, rank: Int, d0: Int, d1: Int, d2: Int, n: Int) -> List[Float32]:
    """medimg/reg_device.mojo's part and fold kernels: per chunk the MI_REG_TPB lanes' sums and their fixed tree,
    then the chunk words in chunk order."""
    var kk = max(1, ceildiv(n, MI_REG_CHUNK))
    var part = List[Float32](length=kk * terms, fill=Float32(0))
    var pp = _af(part)
    var tasks = _tasks(kk, MI_REG_CHUNK * 8)
    var chunk = ceildiv(kk, tasks)

    def task(u: Int) {imm fix, imm mov, imm grad, imm n_mov, imm coords, imm pi, imm pf, imm coef, imm metric,
                      imm terms, imm rank, imm d0, imm d1, imm d2, imm n, imm pp, imm kk, imm chunk}:
        var lanes = List[Float32](length=MI_REG_TPB * MI_REG_MAX_TERMS, fill=Float32(0))
        var dst = _f(pp)
        for k in range(u * chunk, min(kk, (u + 1) * chunk)):  # native data loop (one task's chunks)
            var start = k * MI_REG_CHUNK
            var stop = min(n, start + MI_REG_CHUNK)
            for t in range(MI_REG_TPB):  # small-loop(the MI_REG_TPB lanes of one chunk)
                var acc = Array[Float32, MI_REG_MAX_TERMS](fill=Float32(0))
                mi_reg_lane(_f(fix), _f(mov), _f(grad), n_mov, _f(coords), _i(pi), _f(pf), _f(coef), metric, rank,
                            d0, d1, d2, n, start, stop, t, acc)
                for q in range(terms):  # small-loop(at most MI_REG_MAX_TERMS sums)
                    lanes[q * MI_REG_TPB + t] = acc[q]
            var w = MI_REG_TPB // 2
            while w >= 1:  # small-loop(the lane tree's six levels)
                for t in range(w):  # small-loop(one tree level)
                    for q in range(terms):  # small-loop(at most MI_REG_MAX_TERMS sums)
                        lanes[q * MI_REG_TPB + t] = mi_tree_add(lanes[q * MI_REG_TPB + t],
                                                                lanes[q * MI_REG_TPB + t + w])
                w = w // 2
            for q in range(terms):  # small-loop(at most MI_REG_MAX_TERMS sums)
                dst[unsafe_offset=k * terms + q] = lanes[q * MI_REG_TPB]

    host_parallelize(task, tasks)
    var sums = List[Float32](length=terms, fill=Float32(0))
    for q in range(terms):  # small-loop(at most MI_REG_MAX_TERMS sums)
        var acc = part[q]
        for k in range(1, kk):  # small-loop(the chunks of the fixed level image)
            acc = mi_tree_add(acc, part[k * terms + q])
        sums[q] = acc
    return sums^


def medimg_register_host(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 9 on the host column (medimg/reg_device.mojo `medimg_register_device`, step for step)."""
    var rank = p[GR_RANK]
    mi_check_dims(rank, p[GR_FIX], p[GR_FIX + 1], p[GR_FIX + 2])
    mi_check_dims(rank, p[GR_MOV], p[GR_MOV + 1], p[GR_MOV + 2])
    var nf = mi_real_dims(rank, p[GR_FIX], p[GR_FIX + 1], p[GR_FIX + 2])
    var nm = mi_real_dims(rank, p[GR_MOV], p[GR_MOV + 1], p[GR_MOV + 2])
    var transform = p[GR_TRANSFORM]
    var metric = p[GR_METRIC]
    var levels = p[GR_LEVELS]
    var iterations = p[GR_ITERATIONS]
    var lr = Float32(f[GF_LR])
    var np_ = mi_param_count(transform, rank)
    var params = List[Float32](length=np_, fill=Float32(0))
    var init = _f(a[RA_INIT])
    for k in range(np_):  # small-loop(at most 12 parameters)
        params[k] = init[unsafe_offset=k]
    var scale = mi_linear_scale(rank, nf)
    var terms = mi_reg_terms(metric, rank)
    var values = _f(a[RA_VALUES])
    # task T17 (return_history=True): every step's metric into a[RA_HISTORY] (levels x iterations float32), the value
    # the step computes for its gradient; address 0 when not asked (nothing written)
    var history = a[RA_HISTORY]
    for level in range(levels):  # driver-loop: over the pyramid levels (at most MI_MAX_LEVELS)
        var shrink = p[GR_SHRINK + level]
        var sigma = f[GF_SIGMA + level]
        var nfl = mi_level_dims(nf, shrink)
        var nml = mi_level_dims(nm, shrink)
        var fix_l = _level_image(a[RA_FIXED], nf, nfl, sigma)
        var mov_l = _level_image(a[RA_MOVING], nm, nml, sigma)
        var n = mi_count(nfl)
        var n_mov = mi_count(nml)
        var pf3 = mi_pad_front(nfl)
        var pm3 = mi_pad_front(nml)
        var grad = List[Float32](length=max(rank * n_mov, 1), fill=Float32(0))
        _grad_host(_af(mov_l), _af(grad), n_mov, rank, pm3[0], pm3[1], pm3[2])
        var stage = mi_gather_stage(nml, nfl, 1, IMG_MODE_NEAREST, Float32(0))
        var coords = List[Float32](length=max(rank * n, 1), fill=Float32(0))
        var value = Float32(0)
        for it in range(iterations):  # driver-loop: over the fixed schedule's steps (number_of_iterations)
            var am = List[Float32]()
            var bv = List[Float32]()
            var da = List[List[Float32]]()
            mi_transform_matrix(transform, rank, params, am, bv, da)
            var coef = mi_level_coef(am, bv, rank, nf, nfl, nm, nml)
            _affine_coords_host(_af(coef), _af(coords), n, rank, pf3[0], pf3[1], pf3[2])
            var sums = _reg_sums_host(_af(fix_l), _af(mov_l), _af(grad), n_mov, _af(coords), _ai(stage.pi),
                                      _af(stage.pf), _af(coef), metric, terms, rank, pf3[0], pf3[1], pf3[2], n)
            _ = len(coef)
            var g = List[Float32]()
            value = mi_metric_grad(sums, metric, rank, g)
            if history != 0:
                _f(history)[unsafe_offset=level * iterations + it] = value  # task T17: this step's metric (return_history)
            if value == value:
                mi_param_step(transform, rank, params, g, da, lr, scale)
        values[unsafe_offset=level] = value
        _ = len(fix_l)
        _ = len(mov_l)
        _ = len(grad)
        _ = len(coords)
        _ = len(stage.pi)
    var am = List[Float32]()
    var bv = List[Float32]()
    var da = List[List[Float32]]()
    mi_transform_matrix(transform, rank, params, am, bv, da)
    var matrix = List[Float32]()
    var offset = List[Float32]()
    mi_scipy_pair(am, bv, rank, nf, matrix, offset)
    var y_out = _f(a[RA_RESULT])
    for k in range(rank * rank):  # small-loop(rank^2 words)
        y_out[unsafe_offset=k] = matrix[k]
    for i in range(rank):  # small-loop(rank words)
        y_out[unsafe_offset=rank * rank + i] = offset[i]


def _smooth_field_host(fa: Int, fb: Int, in_b: Bool, taps: Int, radius: Int, pi: Int, rank: Int, n: Int) -> Bool:
    """medimg/reg_device.mojo `_smooth_field` on the host."""
    var cur = in_b
    var tasks = _tasks(n, 2 * radius + 1)
    var chunk = ceildiv(max(n, 1), tasks)
    for ax in range(rank):  # driver-loop: over the axes (rank <= 3)
        var src = fb if cur else fa
        var dst = fa if cur else fb

        def task(u: Int) {imm src, imm dst, imm taps, imm radius, imm ax, imm pi, imm rank, imm n, imm chunk}:
            for comp in range(rank):  # small-loop(the field's planes, rank <= 3)
                var s = _f(src).unsafe_offset(comp * n)
                var o = _f(dst).unsafe_offset(comp * n)
                for t in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one task's voxels)
                    o[unsafe_offset=t] = img_correlate_point(s, _f(taps), radius, ax, _i(pi), IMG_FMODE_NEAREST, Float32(0), t)

        host_parallelize(task, tasks)
        cur = not cur
    return cur


def medimg_demons_host(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 10 on the host column."""
    var rank = p[DW_RANK]
    var d0 = p[DW_DIMS]
    var d1 = p[DW_DIMS + 1]
    var d2 = p[DW_DIMS + 2]
    mi_check_dims(rank, d0, d1, d2)
    var real = mi_real_dims(rank, d0, d1, d2)
    var n = d0 * d1 * d2
    var iterations = p[DW_ITERATIONS]
    var sigma = f[DF_SIGMA]
    var fa_l = List[Float32](length=max(rank * n, 1), fill=Float32(0))
    var fb_l = List[Float32](length=max(rank * n, 1), fill=Float32(0))
    var fa = _af(fa_l)
    var fb = _af(fb_l)
    var total = rank * n
    var ctasks = _tasks(total, 1)
    var cchunk = ceildiv(max(total, 1), ctasks)
    if p[DW_HAS_INIT] != 0:
        var ip = a[2]

        def copy_in(u: Int) {imm ip, imm fa, imm total, imm cchunk}:
            var s = _f(ip)
            var o = _f(fa)
            for i in range(u * cchunk, min(total, (u + 1) * cchunk)):  # native data loop (one task's field words)
                o[unsafe_offset=i] = s[unsafe_offset=i]

        host_parallelize(copy_in, ctasks)
    var fgrad = List[Float32](length=max(rank * n, 1), fill=Float32(0))
    _grad_host(a[0], _af(fgrad), n, rank, d0, d1, d2)
    var stage = mi_gather_stage(real, real, 1, IMG_MODE_NEAREST, Float32(0))
    var smooth = sigma > 1e-15
    var taps = img_gauss_weights(sigma) if smooth else List[Float32](length=1, fill=Float32(1))
    var radius = img_gauss_radius(sigma) if smooth else 0
    var coords = List[Float32](length=max(rank * n, 1), fill=Float32(0))
    var cp = _af(coords)
    var gp = _af(fgrad)
    var pi = _ai(stage.pi)
    var pf = _af(stage.pf)
    var fix = a[0]
    var mov = a[1]
    var tasks = _tasks(n, 16)
    var chunk = ceildiv(max(n, 1), tasks)
    var cur = False
    for _ in range(iterations):  # driver-loop: over the fixed schedule's iterations (number_of_iterations)
        var src = fb if cur else fa
        var dst = fa if cur else fb
        _field_coords_host(src, cp, n, rank, d0, d1, d2)

        def step(u: Int) {imm fix, imm gp, imm mov, imm cp, imm pi, imm pf, imm src, imm dst, imm n, imm rank,
                          imm chunk}:
            for t in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one task's voxels)
                mi_demons_point(_f(fix), _f(gp), _f(mov), _f(cp), _i(pi), _f(pf), _f(src), _f(dst), Float32(1), t,
                                n, rank)

        host_parallelize(step, tasks)
        cur = not cur
        if smooth:
            cur = _smooth_field_host(fa, fb, cur, _af(taps), radius, pi, rank, n)
    var rp = fb if cur else fa
    var op = a[3]

    def copy(u: Int) {imm rp, imm op, imm total, imm cchunk}:
        var s = _f(rp)
        var o = _f(op)
        for i in range(u * cchunk, min(total, (u + 1) * cchunk)):  # native data loop (one task's field words)
            o[unsafe_offset=i] = s[unsafe_offset=i]

    host_parallelize(copy, ctasks)
    _ = len(fa_l)
    _ = len(fb_l)
    _ = len(fgrad)
    _ = len(coords)
    _ = len(taps)
    _ = len(stage.pi)


def medimg_affine_host(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 11 on the host column."""
    var rank = p[AW_RANK]
    mi_check_dims(rank, p[AW_IN], p[AW_IN + 1], p[AW_IN + 2])
    mi_check_dims(rank, p[AW_OUT], p[AW_OUT + 1], p[AW_OUT + 2])
    var in_real = mi_real_dims(rank, p[AW_IN], p[AW_IN + 1], p[AW_IN + 2])
    var out_real = mi_real_dims(rank, p[AW_OUT], p[AW_OUT + 1], p[AW_OUT + 2])
    var n = mi_count(out_real)
    var mo = _f(a[1])
    var coef = List[Float32](length=RC_LEN, fill=Float32(0))
    for i in range(rank):  # small-loop(rank <= 3)
        for j in range(rank):  # small-loop(rank <= 3)
            coef[3 * i + j] = mo[unsafe_offset=i * rank + j]
        coef[9 + i] = mo[unsafe_offset=rank * rank + i]
    var coords = List[Float32](length=max(rank * n, 1), fill=Float32(0))
    _affine_coords_host(_af(coef), _af(coords), n, rank, p[AW_OUT], p[AW_OUT + 1], p[AW_OUT + 2])
    if p[AW_ORDER] >= 2:
        var am: List[Int] = [a[0], _af(coords), a[2]]
        image_map_coordinates_host(am, mi_map_words(in_real, p[AW_MODE], p[AW_ORDER], p[AW_PREFILTER] != 0, n),
                                   [f[AF_CVAL]])
        _ = len(coef)
        _ = len(coords)
        return
    var stage = mi_gather_stage(in_real, out_real, p[AW_ORDER], p[AW_MODE], Float32(f[AF_CVAL]))
    _gather_host(a[0], _af(coords), _ai(stage.pi), _af(stage.pf), a[2], n)
    _ = len(coef)
    _ = len(coords)
    _ = len(stage.pi)


def medimg_warp_host(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 12 on the host column."""
    var rank = p[AW_RANK]
    mi_check_dims(rank, p[AW_IN], p[AW_IN + 1], p[AW_IN + 2])
    mi_check_dims(rank, p[AW_OUT], p[AW_OUT + 1], p[AW_OUT + 2])
    var in_real = mi_real_dims(rank, p[AW_IN], p[AW_IN + 1], p[AW_IN + 2])
    var out_real = mi_real_dims(rank, p[AW_OUT], p[AW_OUT + 1], p[AW_OUT + 2])
    var n = mi_count(out_real)
    var coords = List[Float32](length=max(rank * n, 1), fill=Float32(0))
    _field_coords_host(a[1], _af(coords), n, rank, p[AW_OUT], p[AW_OUT + 1], p[AW_OUT + 2])
    if p[AW_ORDER] >= 2:
        var am: List[Int] = [a[0], _af(coords), a[2]]
        image_map_coordinates_host(am, mi_map_words(in_real, p[AW_MODE], p[AW_ORDER], p[AW_PREFILTER] != 0, n),
                                   [f[AF_CVAL]])
        _ = len(coords)
        return
    var stage = mi_gather_stage(in_real, out_real, p[AW_ORDER], p[AW_MODE], Float32(f[AF_CVAL]))
    _gather_host(a[0], _af(coords), _ai(stage.pi), _af(stage.pf), a[2], n)
    _ = len(coords)
    _ = len(stage.pi)


def medimg_compose_host(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 13 on the host column."""
    var rank = p[CW_RANK]
    var d0 = p[CW_DIMS]
    var d1 = p[CW_DIMS + 1]
    var d2 = p[CW_DIMS + 2]
    mi_check_dims(rank, d0, d1, d2)
    var real = mi_real_dims(rank, d0, d1, d2)
    var n = mi_count(real)
    var stage = mi_gather_stage(real, real, 1, IMG_MODE_NEAREST, Float32(0))
    var coords = List[Float32](length=max(rank * n, 1), fill=Float32(0))
    var cp = _af(coords)
    _field_coords_host(a[1], cp, n, rank, d0, d1, d2)
    var first = a[0]
    var second = a[1]
    var dst = a[2]
    var pi = _ai(stage.pi)
    var pf = _af(stage.pf)
    var tasks = _tasks(n, 16 * rank)
    var chunk = ceildiv(max(n, 1), tasks)

    def task(u: Int) {imm first, imm second, imm dst, imm cp, imm pi, imm pf, imm n, imm rank, imm chunk}:
        for t in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one task's voxels)
            mi_compose_point(_f(first), _f(second), _f(cp), _i(pi), _f(pf), _f(dst), t, n, rank)

    host_parallelize(task, tasks)
    _ = len(coords)
    _ = len(stage.pi)
