# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The image resampling family on the host column (lane image-resample, 2026-11-29). HOST ONLY: no
DeviceContext, no kernel. Every operation is image/resample_device.mojo's, step for step, and every element's
arithmetic is the same body (image/resample_body.mojo), so the CPU column's words are the device's.

Independent units split across the host pool (core/host_parallel.mojo `host_parallelize`, the task count from
`host_predict_task_count_work`: one per physical core with a work floor): contiguous chunks of output elements for
the gather, the vote, the pad, the correlate, the passes and the clip; chunks of lines for the prefilter; chunks of
the input for the min / max, whose partial words fold in task order (a min / max is exact in any grouping, so the
task count moves no bit). The task count decides WHICH THREAD computes an element, never what it computes.
"""
from std.math import ceildiv
from std.memory import unsafe_memcpy
from std.sys.compile import is_defined

from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from image.resample_body import (
    ImgF32Ptr, ImgI32Ptr, IMG_MAX_RANK, IMG_RULE_GRID, IMG_RULE_COORDS, IMG_MODE_NEAREST, IMG_PIL_NEAREST,
    IW_RANK, IW_IN, IW_OUT, IW_CDIM, IW_PIL, IW_ORD, IW_ACT, IW_LEN,
    img_add, img_mul, img_pad_value, img_prefilter_line, img_line_base, img_axis_stride, img_gather_point,
    img_vote_point, img_correlate_point, img_pil_coeffs, img_pass_point, img_area_point,
    img_min_step, img_max_step, img_clip_value, img_clip_bounds, img_nan, img_pil_support, img_group_count,
    img_group_of, img_group_flat, img_label_ok, img_onehot_value, img_label_pick, img_reduce_point,
)
from image.image_plan import (
    ImgStage, img_stage, img_dims, img_count, img_check_rank, img_gauss_weights, img_gauss_radius, img_pil_ksize,
    img_label_stack_stage, img_label_count, img_label_chunk, RW_RED, RW_FAC, RW_START, RW_STOP,
    ZW_RANK, ZW_MODE, ZW_RULE, ZW_PREFILTER, ZW_CLIP, ZW_PRESERVE, ZW_FMODE, ZW_STAGES, ZW_MODE2, ZW_GROUPS, ZW_IN,
    ZW_MID,
    ZW_OUT, ZW_ORD1, ZW_ORD2, ZF_CVAL, ZF_IN_SCALE, ZF_IN_OFFSET, ZF_SIGMA,
    MW_RANK, MW_MODE, MW_ORDER, MW_PREFILTER, MW_POINTS, MW_IN, SW_RANK, SW_MODE, SW_ORDER, SW_AXES, SW_IN,
    PW_RANK, PW_FILTER, PW_IN, PW_OUT, PW_NEED, PF_BOX0, PF_BOX1, AW_RANK, AW_IN, AW_OUT,
    LW_RANK, LW_STAGES, LW_IN, LW_MID, LW_OUT, LW_ORD1, LW_ORD2,
)

#: Whether this binary was built with `-D MOJOLEARN_HOST_SABOTAGE=1` (the host binding's read-back probe; the
#: family's fault arms are the patches of image/sabotage/).
comptime IMAGE_HOST_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()


@always_inline
def _f(addr: Int) -> ImgF32Ptr:
    return ImgF32Ptr(unsafe_from_address=addr)


@always_inline
def _i(addr: Int) -> ImgI32Ptr:
    return ImgI32Ptr(unsafe_from_address=addr)


@always_inline
def _addr_f(l: List[Float32]) -> Int:
    return Int(l.unsafe_ptr())


@always_inline
def _addr_i(l: List[Int32]) -> Int:
    return Int(l.unsafe_ptr())


def _tasks(n: Int, cost: Int) -> Int:
    return host_predict_task_count_work(n, n * max(cost, 1))


# ---------------------------------------------------------------------------------------------------- splits


def _pad_host(src: Int, dst: Int, pi: Int, pf: Int, n: Int):
    var tasks = _tasks(n, 8)
    var chunk = ceildiv(max(n, 1), tasks)

    def task(u: Int) {imm src, imm dst, imm pi, imm pf, imm n, imm chunk}:
        var d = _f(dst)
        for t in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one host task's chunk of coefficients)
            d[unsafe_offset=t] = img_pad_value(_f(src), _i(pi), _f(pf), t)

    host_parallelize(task, tasks)


def _affine_host(buf: Int, scale: Float32, offset: Float32, n: Int):
    var tasks = _tasks(n, 2)
    var chunk = ceildiv(max(n, 1), tasks)

    def task(u: Int) {imm buf, imm scale, imm offset, imm n, imm chunk}:
        var b = _f(buf)
        for t in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one host task's chunk of samples)
            b[unsafe_offset=t] = img_add(img_mul(b[unsafe_offset=t], scale), offset)

    host_parallelize(task, tasks)


def _prefilter_host(c: Int, pi: Int, axis: Int, order: Int, mode: Int, lines: Int, n_axis: Int):
    var tasks = _tasks(lines, 8 * n_axis)
    var chunk = ceildiv(max(lines, 1), tasks)

    def task(u: Int) {imm c, imm pi, imm axis, imm order, imm mode, imm lines, imm chunk}:
        var p = _i(pi)
        var rank = Int(p[unsafe_offset=IW_RANK])
        var stride = img_axis_stride(axis, rank, p, IW_CDIM)
        var n = Int(p[unsafe_offset=IW_CDIM + axis])
        for line in range(u * chunk, min(lines, (u + 1) * chunk)):  # native data loop (one host task's lines)
            img_prefilter_line(_f(c), img_line_base(line, axis, rank, p, IW_CDIM), stride, n, order, mode)

    host_parallelize(task, tasks)


def _gather_host[MOVED: Bool = False](src: Int, coords: Int, dst: Int, pi: Int, pf: Int, n: Int, vote_rule: Int):
    var tasks = _tasks(n, 64)
    var chunk = ceildiv(max(n, 1), tasks)

    def task(u: Int) {imm src, imm coords, imm dst, imm pi, imm pf, imm n, imm chunk, imm vote_rule}:
        var d = _f(dst)
        for t in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one host task's output elements)
            if vote_rule >= 0:
                d[unsafe_offset=t] = img_vote_point(_f(src), _i(pi), _f(pf), t)
            else:
                d[unsafe_offset=t] = img_gather_point[MOVED](_f(src), _f(coords), _i(pi), _f(pf), t, n)

    host_parallelize(task, tasks)


def _correlate_host(src: Int, dst: Int, w: Int, radius: Int, axis: Int, pi: Int, fmode: Int, cval: Float32, n: Int):
    var tasks = _tasks(n, 2 * radius + 1)
    var chunk = ceildiv(max(n, 1), tasks)

    def task(u: Int) {imm src, imm dst, imm w, imm radius, imm axis, imm pi, imm fmode, imm cval, imm n, imm chunk}:
        var d = _f(dst)
        for t in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one host task's elements)
            d[unsafe_offset=t] = img_correlate_point(_f(src), _f(w), radius, axis, _i(pi), fmode, cval, t)

    host_parallelize(task, tasks)


def _minmax_host(src: Int, pi: Int, dims_at: Int, mask: Int, groups: Int, n: Int, mut b: List[Float32], at: Int):
    """b[at + 2g], b[at + 2g + 1] = group g's NaN-skipping minimum and maximum (the device's `_minmax_device`):
    units of (group, chunk) across the pool, each unit's partial words folded per group in unit order (exact in
    any grouping: the device's words)."""
    var per = n // groups
    var nb = max(1, _tasks(n, 2) // groups)
    var chunk = ceildiv(max(per, 1), nb)
    var units = groups * nb
    var part = List[Float32](length=2 * units, fill=img_nan())
    var pa = _addr_f(part)

    def task(u: Int) {imm src, imm pi, imm dims_at, imm mask, imm per, imm nb, imm chunk, imm pa}:
        var s = _f(src)
        var g = u // nb
        var k = u % nb
        var lo = img_nan()
        var hi = img_nan()
        for j in range(k * chunk, min(per, (k + 1) * chunk)):  # native data loop (one unit's samples of one group)
            var v = s[unsafe_offset=img_group_flat(g, j, mask, _i(pi), dims_at)]
            lo = img_min_step(lo, v)
            hi = img_max_step(hi, v)
        _f(pa)[unsafe_offset=2 * u] = lo
        _f(pa)[unsafe_offset=2 * u + 1] = hi

    host_parallelize(task, units)
    for g in range(groups):  # driver-loop: over the clip groups (channels, slices)
        var lo = img_nan()
        var hi = img_nan()
        for k in range(nb):  # driver-loop: over the group's partial words (at most one per core)
            lo = img_min_step(lo, part[2 * (g * nb + k)])
            hi = img_max_step(hi, part[2 * (g * nb + k) + 1])
        b[at + 2 * g] = lo
        b[at + 2 * g + 1] = hi
    _ = len(part)  # written in place by the tasks above


def _clip_host(buf: Int, b: Int, pi: Int, mask: Int, groups: Int, n: Int):
    var tasks = _tasks(n, 2)
    var chunk = ceildiv(max(n, 1), tasks)

    def task(u: Int) {imm buf, imm b, imm pi, imm mask, imm groups, imm n, imm chunk}:
        var y = _f(buf)
        var bb = _f(b)
        for t in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one host task's samples)
            var at = 4 * groups + 2 * img_group_of(t, mask, _i(pi), IW_OUT)
            y[unsafe_offset=t] = img_clip_value(y[unsafe_offset=t], bb[unsafe_offset=at], bb[unsafe_offset=at + 1])

    host_parallelize(task, tasks)


def _stage_host[MOVED: Bool = False](mut src: List[Float32], stage: ImgStage, coords: Int, vote_rule: Int,
                                     dst: Int) raises:
    """`_stage_device` on the host: pad, prefilter (in place on `src` when nothing is padded), gather or vote into
    `dst` (stage.n_out words). MOVED: `coords` holds `img_moved_coord`'s words."""
    var pi = stage.pi.copy()
    if vote_rule >= 0:
        pi[IW_PIL] = Int32(vote_rule)
    var pf = stage.pf.copy()
    var padded = stage.npad > 0
    var coef = List[Float32](unsafe_uninit_length=stage.n_coef if padded else 1)
    if padded:
        _pad_host(_addr_f(src), _addr_f(coef), _addr_i(pi), _addr_f(pf), stage.n_coef)
    var cptr = _addr_f(coef) if padded else _addr_f(src)
    for a in range(stage.rank):  # driver-loop: over the axes the prefilter runs along (at most IMG_MAX_RANK)
        if (stage.pre_mask >> a) & 1 == 1:
            var n_axis = Int(stage.pi[IW_CDIM + a])
            _prefilter_host(cptr, _addr_i(pi), a, Int(stage.pi[IW_ORD + a]), stage.mode, stage.n_coef // n_axis, n_axis)
    _gather_host[MOVED](cptr, coords, dst, _addr_i(pi), _addr_f(pf), stage.n_out, vote_rule)
    _ = len(coef)  # read in place above
    _ = len(pi)
    _ = len(pf)


def _orders(p: List[Int], at: Int, rank: Int) -> List[Int]:
    var o = List[Int](length=IMG_MAX_RANK, fill=-1)
    for a in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        o[a] = p[at + a]
    return o^


def _copy_in(addr: Int, n: Int) -> List[Float32]:
    """The caller's input words, copied once (the prefilter and the passes work in place on this call's copy)."""
    var l = List[Float32](unsafe_uninit_length=max(n, 1))
    if n > 0:
        unsafe_memcpy(dest=l.unsafe_ptr(), src=_f(addr), count=n)
    return l^


# ---------------------------------------------------------------------------------------------------- operations


def image_zoom_host(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 1 on the host column (image_zoom_device's steps)."""
    var rank = p[ZW_RANK]
    img_check_rank(rank)
    var in_d = img_dims(p, ZW_IN, rank, "input")
    var mid_d = img_dims(p, ZW_MID, rank, "intermediate")
    var out_d = img_dims(p, ZW_OUT, rank, "output")
    var stages = p[ZW_STAGES]
    var cval = Float32(f[ZF_CVAL])
    var clip = p[ZW_CLIP] != 0
    var n_in = img_count(in_d, rank)
    var s1 = img_stage(rank, in_d, mid_d if stages == 2 else out_d, _orders(p, ZW_ORD1, rank), p[ZW_MODE],
                       p[ZW_RULE], p[ZW_PREFILTER] != 0, cval)
    var x = _copy_in(a[0], n_in)
    var in_scale = Float32(f[ZF_IN_SCALE])
    var in_offset = Float32(f[ZF_IN_OFFSET])
    if in_scale != Float32(1) or in_offset != Float32(0):
        _affine_host(_addr_f(x), in_scale, in_offset, n_in)
    var gmask = p[ZW_GROUPS]
    var groups = img_group_count(gmask, _i(_addr_i(s1.pi)), IW_IN)
    var b = List[Float32](length=6 * groups, fill=img_nan())
    if clip:
        _minmax_host(_addr_f(x), _addr_i(s1.pi), IW_IN, gmask, groups, n_in, b, 0)
    var tmp = List[Float32](unsafe_uninit_length=max(n_in, 1))
    var in_tmp = False
    for ax in range(rank):  # driver-loop: over the filtered axes (at most IMG_MAX_RANK), ascending as scipy
        var sigma = f[ZF_SIGMA + ax]
        if sigma > Float64(1e-15):
            var w = img_gauss_weights(sigma)
            var r = img_gauss_radius(sigma)
            if in_tmp:
                _correlate_host(_addr_f(tmp), _addr_f(x), _addr_f(w), r, ax, _addr_i(s1.pi), p[ZW_FMODE], cval, n_in)
            else:
                _correlate_host(_addr_f(x), _addr_f(tmp), _addr_f(w), r, ax, _addr_i(s1.pi), p[ZW_FMODE], cval, n_in)
            in_tmp = not in_tmp
            _ = len(w)
    var n1 = s1.n_out
    # stage 1 writes the caller's output itself unless a second stage follows
    var y = List[Float32](unsafe_uninit_length=max(n1, 1) if stages == 2 else 1)
    var dst1 = _addr_f(y) if stages == 2 else a[1]
    if in_tmp:
        _stage_host(tmp, s1, 0, -1, dst1)
    else:
        _stage_host(x, s1, 0, -1, dst1)
    if clip:
        var preserve = p[ZW_PRESERVE] != 0
        if preserve:
            _minmax_host(dst1, _addr_i(s1.pi), IW_OUT, gmask, groups, n1, b, 2 * groups)
        for g in range(groups):  # driver-loop: over the clip groups (the device finalize kernel's threads; img_clip_bounds, the one body)
            var lo = Float32(0)
            var hi = Float32(0)
            img_clip_bounds(b[2 * g], b[2 * g + 1], b[2 * groups + 2 * g], b[2 * groups + 2 * g + 1], cval, preserve,
                            lo, hi)
            b[4 * groups + 2 * g] = lo
            b[4 * groups + 2 * g + 1] = hi
        _clip_host(dst1, _addr_f(b), _addr_i(s1.pi), gmask, groups, n1)
    if stages == 2:
        var s2 = img_stage(rank, mid_d, out_d, _orders(p, ZW_ORD2, rank), p[ZW_MODE2], IMG_RULE_GRID, True, cval)
        _stage_host(y, s2, 0, -1, a[1])
    _ = len(y)
    _ = len(tmp)
    _ = len(x)
    _ = len(b)
    _ = len(s1.pi)


def image_move_host(src: Int, stage: ImgStage, moves: List[Float32], dst: Int) raises:
    """A shift or a rotation (scipy.ndimage) of the array at `src`: the prefilter, then one gather at the coordinates
    `moves` gives (image/resample_body.mojo `img_moved_coord`)."""
    var x = _copy_in(src, stage.n_in)
    _stage_host[True](x, stage, _addr_f(moves), -1, dst)
    _ = len(x)
    _ = len(moves)


def image_map_coordinates_host(a: List[Int], p: List[Int], f: List[Float64]) raises:
    var rank = p[MW_RANK]
    img_check_rank(rank)
    var in_d = img_dims(p, MW_IN, rank, "input")
    var npts = p[MW_POINTS]
    var out_d = List[Int](length=IMG_MAX_RANK, fill=1)
    out_d[0] = max(npts, 1)
    var ords = List[Int](length=IMG_MAX_RANK, fill=-1)
    for ax in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        ords[ax] = p[MW_ORDER]
    var st = img_stage(rank, in_d, out_d, ords, p[MW_MODE], IMG_RULE_COORDS, p[MW_PREFILTER] != 0, Float32(f[0]))
    st.n_out = npts
    var x = _copy_in(a[0], img_count(in_d, rank))
    _stage_host(x, st, a[1], -1, a[2])
    _ = len(x)


def image_spline_filter_host(a: List[Int], p: List[Int], f: List[Float64]) raises:
    var rank = p[SW_RANK]
    img_check_rank(rank)
    var in_d = img_dims(p, SW_IN, rank, "input")
    var ords = List[Int](length=IMG_MAX_RANK, fill=-1)
    for ax in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        if (p[SW_AXES] >> ax) & 1 == 1:
            ords[ax] = p[SW_ORDER]
    var st = img_stage(rank, in_d, in_d, ords, p[SW_MODE], IMG_RULE_GRID, True, Float32(0))
    var n = img_count(in_d, rank)
    var pi = st.pi.copy()
    for ax in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words): spline_filter never pads
        pi[IW_CDIM + ax] = pi[IW_IN + ax]
    # filter straight in the caller's output: the input's words first, then each axis in place
    if n > 0:
        unsafe_memcpy(dest=_f(a[1]), src=_f(a[0]), count=n)
    for ax in range(rank):  # driver-loop: over the filtered axes (at most IMG_MAX_RANK)
        if (st.pre_mask >> ax) & 1 == 1:
            _prefilter_host(a[1], _addr_i(pi), ax, p[SW_ORDER], p[SW_MODE], n // in_d[ax], in_d[ax])
    _ = len(pi)


def _pass_plan(rank: Int, in_d: List[Int], out_d: List[Int]) -> List[Int32]:
    var pi = List[Int32](length=IW_LEN, fill=Int32(1))
    pi[IW_RANK] = Int32(rank)
    for ax in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words)
        pi[IW_IN + ax] = Int32(in_d[ax])
        pi[IW_OUT + ax] = Int32(out_d[ax])
    return pi^


def _pass_count(axis: Int, rank: Int, in_d: List[Int], out_d: List[Int]) -> Int:
    var n = 1
    for b in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        n *= out_d[b] if b >= axis else in_d[b]
    return n


def _pass_max(rank: Int, in_d: List[Int], out_d: List[Int]) -> Int:
    var best = img_count(in_d, rank)
    for ax in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        best = max(best, _pass_count(ax, rank, in_d, out_d))
    return best


def _pil_coeffs_host(bounds: Int, kk: Int, n_out: Int, in_size: Int, in0: Float32, scale: Float32, kind: Int,
                     ksize: Int):
    var tasks = _tasks(n_out, 4 * ksize)
    var chunk = ceildiv(max(n_out, 1), tasks)

    def task(u: Int) {imm bounds, imm kk, imm n_out, imm in_size, imm in0, imm scale, imm kind, imm ksize, imm chunk}:
        for o in range(u * chunk, min(n_out, (u + 1) * chunk)):  # native data loop (one host task's output indices)
            img_pil_coeffs(o, in_size, in0, scale, kind, ksize, _i(bounds), _f(kk))

    host_parallelize(task, tasks)


def _pil_pass_host(src: Int, dst: Int, bounds: Int, kk: Int, ksize: Int, axis: Int, pi: Int, kind: Int, n: Int):
    var tasks = _tasks(n, ksize)
    var chunk = ceildiv(max(n, 1), tasks)

    def task(u: Int) {imm src, imm dst, imm bounds, imm kk, imm ksize, imm axis, imm pi, imm kind, imm n, imm chunk}:
        var d = _f(dst)
        for t in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one host task's elements)
            d[unsafe_offset=t] = img_pass_point(_f(src), _i(bounds), _f(kk), ksize, axis, _i(pi), kind, t)

    host_parallelize(task, tasks)


def _area_pass_host(src: Int, dst: Int, axis: Int, pi: Int, n: Int, window: Int):
    var tasks = _tasks(n, window)
    var chunk = ceildiv(max(n, 1), tasks)

    def task(u: Int) {imm src, imm dst, imm axis, imm pi, imm n, imm chunk}:
        var d = _f(dst)
        for t in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one host task's elements)
            d[unsafe_offset=t] = img_area_point(_f(src), axis, _i(pi), t)

    host_parallelize(task, tasks)


def image_pil_host(a: List[Int], p: List[Int], f: List[Float64]) raises:
    var rank = p[PW_RANK]
    img_check_rank(rank)
    var in_d = img_dims(p, PW_IN, rank, "input")
    var out_d = img_dims(p, PW_OUT, rank, "output")
    var cap = _pass_max(rank, in_d, out_d)
    var n_in = img_count(in_d, rank)
    var buf0 = List[Float32](unsafe_uninit_length=cap)
    if n_in > 0:
        unsafe_memcpy(dest=buf0.unsafe_ptr(), src=_f(a[0]), count=n_in)
    _pil_passes_host(buf0, rank, in_d, out_d, cap, p, f, a[1])
    _ = len(buf0)


def _reduce_host(src: Int, dst: Int, pi: Int, n: Int, block: Int):
    var tasks = _tasks(n, block)
    var chunk = ceildiv(max(n, 1), tasks)

    def task(u: Int) {imm src, imm dst, imm pi, imm n, imm chunk}:
        var d = _f(dst)
        for t in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one host task's reduced elements)
            d[unsafe_offset=t] = img_reduce_point(_f(src), _i(pi), t)

    host_parallelize(task, tasks)


def image_pil_reduced_host(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 7 on the host column (image_pil_reduced_device's steps)."""
    var rank = p[PW_RANK]
    img_check_rank(rank)
    var in_d = img_dims(p, PW_IN, rank, "input")
    var red_d = img_dims(p, RW_RED, rank, "reduced")
    var out_d = img_dims(p, PW_OUT, rank, "output")
    var rpi = _pass_plan(rank, in_d, red_d)
    var block = 1
    for ax in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        rpi[IW_ORD + ax] = Int32(p[RW_FAC + ax])
        rpi[IW_CDIM + ax] = Int32(p[RW_START + ax])
        rpi[IW_ACT + ax] = Int32(p[RW_STOP + ax])
        block *= max(p[RW_FAC + ax], 1)
    var cap = _pass_max(rank, red_d, out_d)
    var buf0 = List[Float32](unsafe_uninit_length=cap)
    _reduce_host(a[0], _addr_f(buf0), _addr_i(rpi), img_count(red_d, rank), block)
    _pil_passes_host(buf0, rank, red_d, out_d, cap, p, f, a[1])
    _ = len(rpi)
    _ = len(buf0)


def _pil_passes_host(mut buf0: List[Float32], rank: Int, in_d: List[Int], out_d: List[Int], cap: Int, p: List[Int],
                     f: List[Float64], dst: Int) raises:
    """`_pil_passes_device` on the host: the pil passes over `buf0` into the caller's output `dst`."""
    var kind = p[PW_FILTER]
    var pi = _pass_plan(rank, in_d, out_d)
    var buf1 = List[Float32](unsafe_uninit_length=cap)
    var in1 = False
    var ax = rank - 1
    while ax >= 0:  # driver-loop: over the resized axes, last first (at most IMG_MAX_RANK)
        if p[PW_NEED + ax] != 0:
            var box0 = Float32(f[PF_BOX0 + ax])
            var box1 = Float32(f[PF_BOX1 + ax])
            var scale = Float32(Float64(box1 - box0) / Float64(out_d[ax]))
            var ks = 1 if kind == IMG_PIL_NEAREST else img_pil_ksize(in_d[ax], out_d[ax], box0, box1, img_pil_support(kind))
            var bounds = List[Int32](unsafe_uninit_length=2 * out_d[ax])
            var kk = List[Float32](unsafe_uninit_length=out_d[ax] * ks)
            _pil_coeffs_host(_addr_i(bounds), _addr_f(kk), out_d[ax], in_d[ax], box0, scale, kind, ks)
            var n = _pass_count(ax, rank, in_d, out_d)
            if in1:
                _pil_pass_host(_addr_f(buf1), _addr_f(buf0), _addr_i(bounds), _addr_f(kk), ks, ax, _addr_i(pi), kind, n)
            else:
                _pil_pass_host(_addr_f(buf0), _addr_f(buf1), _addr_i(bounds), _addr_f(kk), ks, ax, _addr_i(pi), kind, n)
            in1 = not in1
            _ = len(bounds)
            _ = len(kk)
        ax -= 1
    var n_out = img_count(out_d, rank)
    unsafe_memcpy(dest=_f(dst), src=_f(_addr_f(buf1) if in1 else _addr_f(buf0)), count=n_out)
    _ = len(pi)
    _ = len(buf1)


def image_area_host(a: List[Int], p: List[Int], f: List[Float64]) raises:
    var rank = p[AW_RANK]
    img_check_rank(rank)
    var in_d = img_dims(p, AW_IN, rank, "input")
    var out_d = img_dims(p, AW_OUT, rank, "output")
    var pi = _pass_plan(rank, in_d, out_d)
    var cap = _pass_max(rank, in_d, out_d)
    var n_in = img_count(in_d, rank)
    var buf0 = List[Float32](unsafe_uninit_length=cap)
    var buf1 = List[Float32](unsafe_uninit_length=cap)
    if n_in > 0:
        unsafe_memcpy(dest=buf0.unsafe_ptr(), src=_f(a[0]), count=n_in)
    var in1 = False
    var ax = rank - 1
    while ax >= 0:  # driver-loop: over the resized axes, last first (at most IMG_MAX_RANK)
        if in_d[ax] != out_d[ax]:
            var n = _pass_count(ax, rank, in_d, out_d)
            var window = in_d[ax] // out_d[ax] + 2
            if in1:
                _area_pass_host(_addr_f(buf1), _addr_f(buf0), ax, _addr_i(pi), n, window)
            else:
                _area_pass_host(_addr_f(buf0), _addr_f(buf1), ax, _addr_i(pi), n, window)
            in1 = not in1
        ax -= 1
    var n_out = img_count(out_d, rank)
    unsafe_memcpy(dest=_f(a[1]), src=_f(_addr_f(buf1) if in1 else _addr_f(buf0)), count=n_out)
    _ = len(pi)
    _ = len(buf1)
    _ = len(buf0)


def _any_order(o: List[Int], rank: Int, want: Int) -> Bool:
    for ax in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        if o[ax] == want:
            return True
    return False


def _label_ok_host(src: Int, n: Int) -> Bool:
    """Whether every one of the `n` label words is a finite integer below 2^24 (img_label_scan_kernel's flag):
    one flag per task, folded."""
    var tasks = _tasks(n, 2)
    var chunk = ceildiv(max(n, 1), tasks)
    var bad = List[Int32](length=tasks, fill=Int32(0))
    var pb = _addr_i(bad)

    def task(u: Int) {imm src, imm n, imm chunk, imm pb}:
        var s = _f(src)
        var flag = Int32(0)
        for t in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one host task's label words)
            if not img_label_ok(s[unsafe_offset=t]):
                flag = Int32(1)
        _i(pb)[unsafe_offset=u] = flag

    host_parallelize(task, tasks)
    var ok = True
    for u in range(tasks):  # driver-loop: over the tasks' flags (at most one per core)
        if bad[u] != Int32(0):
            ok = False
    return ok


def _onehot_host(src: Int, stack: Int, n_in: Int, first: Float32, n: Int):
    var tasks = _tasks(n, 2)
    var chunk = ceildiv(max(n, 1), tasks)

    def task(u: Int) {imm src, imm stack, imm n_in, imm first, imm n, imm chunk}:
        var d = _f(stack)
        for t in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one host task's stack words)
            d[unsafe_offset=t] = img_onehot_value(_f(src), t, n_in, first)

    host_parallelize(task, tasks)


def _pick_host(stack: Int, dst: Int, n_out: Int, k: Int, first: Float32, rule: Int, fresh: Bool):
    var tasks = _tasks(n_out, k)
    var chunk = ceildiv(max(n_out, 1), tasks)

    def task(u: Int) {imm stack, imm dst, imm n_out, imm k, imm first, imm rule, imm fresh, imm chunk}:
        var d = _f(dst)
        for t in range(u * chunk, min(n_out, (u + 1) * chunk)):  # native data loop (one host task's outputs)
            var prev = Float32(0) if fresh else d[unsafe_offset=t]
            d[unsafe_offset=t] = img_label_pick(_f(stack), prev, t, n_out, k, first, rule)

    host_parallelize(task, tasks)


def _label_spline_host(src: Int, rank: Int, in_d: List[Int], out_d: List[Int], orders: List[Int], rule: Int,
                       dst: Int) raises:
    """`_label_spline_device` on the host: the label range and the integer check, then per chunk of label values
    the one-hot stack, the padded prefilter and gather, and the pick into `dst`."""
    var n_in = img_count(in_d, rank)
    var n_out = img_count(out_d, rank)
    var pi = _pass_plan(rank, in_d, out_d)
    var b = List[Float32](length=2, fill=img_nan())
    _minmax_host(src, _addr_i(pi), IW_IN, 0, 1, n_in, b, 0)
    var n_labels = img_label_count(b[0], b[1], _label_ok_host(src, n_in))
    var lo = b[0]
    var k = img_label_chunk(rank, in_d, out_d, orders, n_labels)
    var stack = List[Float32](unsafe_uninit_length=max(k * n_in, 1))
    var y = List[Float32](unsafe_uninit_length=max(k * n_out, 1))
    var c0 = 0
    # perf-audit-12: the stack stage's plan depends only on the chunk size: built once for k (again only for a short
    # last chunk), as the device column does, not per chunk
    var st_k = min(k, max(n_labels, 1))
    var st = img_label_stack_stage(rank, in_d, out_d, orders, st_k)
    while c0 < n_labels:  # driver-loop: over chunks of label values (the memory bound's structure, ascending)
        var kc = min(k, n_labels - c0)
        var first = lo + Float32(c0)
        _onehot_host(src, _addr_f(stack), n_in, first, kc * n_in)
        if kc != st_k:
            st = img_label_stack_stage(rank, in_d, out_d, orders, kc)
            st_k = kc
        _stage_host(stack, st, 0, -1, _addr_f(y))
        _pick_host(_addr_f(y), dst, n_out, kc, first, rule, c0 == 0)
        c0 += kc
    _ = len(y)
    _ = len(stack)
    _ = len(pi)


def _top_order(o: List[Int], rank: Int) -> Int:
    var t = -1
    for ax in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        if o[ax] > t:
            t = o[ax]
    return t


def image_labels_host(a: List[Int], p: List[Int], f: List[Float64]) raises:
    var rank = p[LW_RANK]
    img_check_rank(rank)
    var in_d = img_dims(p, LW_IN, rank, "input")
    var mid_d = img_dims(p, LW_MID, rank, "intermediate")
    var out_d = img_dims(p, LW_OUT, rank, "output")
    var stages = p[LW_STAGES]
    var o1 = _orders(p, LW_ORD1, rank)
    var d1 = mid_d.copy() if stages == 2 else out_d.copy()
    var x = _copy_in(a[0], img_count(in_d, rank))
    var y = List[Float32](unsafe_uninit_length=max(img_count(d1, rank), 1) if stages == 2 else 1)
    var dst1 = _addr_f(y) if stages == 2 else a[1]
    if _top_order(o1, rank) >= 2:
        _label_spline_host(_addr_f(x), rank, in_d, d1, o1, 0, dst1)
    else:
        var s1 = img_stage(rank, in_d, d1, o1, IMG_MODE_NEAREST, IMG_RULE_GRID, False, Float32(0))
        _stage_host(x, s1, 0, 0 if _any_order(o1, rank, 1) else -1, dst1)
    if stages == 2:
        var o2 = _orders(p, LW_ORD2, rank)
        if _top_order(o2, rank) >= 2:
            _label_spline_host(_addr_f(y), rank, mid_d, out_d, o2, 1, a[1])
        else:
            var s2 = img_stage(rank, mid_d, out_d, o2, IMG_MODE_NEAREST, IMG_RULE_GRID, False, Float32(0))
            _stage_host(y, s2, 0, 1 if _any_order(o2, rank, 1) else -1, a[1])
    _ = len(y)
    _ = len(x)
