# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""IMAGE PATCHES AND PIXEL GRAPHS ON THE HOST COLUMN (lane w742, 2026-12-23): image/patches_body.mojo's bodies, the
ones the device's launches run (image/patches_device.mojo), over the host's cores: contiguous tasks of patches, pixels
or voxels, each writing only its own words, so the split moves no bit. HOST ONLY: no launch.

Every address becomes a typed pointer once per call, before the tasks, which capture it (audit w742a)."""
from std.memory import unsafe_memcpy

from core.fn_entry_kit import FnResult
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from image.host.ndi_words import ndi_words
from image.patches_body import (
    ImgI64Ptr, PatchPlan, grid_fill, grid_row_count, grid_row_start, patch_pixel, patch_start_all, patch_start_drawn,
)
from image.patches_result import GridPlan, graph_alloc
from image.resample_body import ImgF32Ptr, ImgI32Ptr


def patches_extract_host(src: Int, p: PatchPlan, dst: Int):
    """The patches of the batch at `src` into `dst`: a patch's first word once, then its rows as runs of words."""
    var count = p.patches()
    var words = p.patch_words()
    if count * words == 0:
        return
    var tasks = host_predict_task_count_work(count, count * words)
    var chunk = host_predict_chunk(count, tasks)
    var low = UInt32(p.seed & 0xFFFFFFFF)
    var high = UInt32(p.seed >> 32)
    var run = p.pw * p.c
    var step = p.w * p.c
    var x = ImgF32Ptr(unsafe_from_address=src)
    var y = ImgF32Ptr(unsafe_from_address=dst)

    def task(u: Int) {imm x, imm y, imm p, imm count, imm words, imm chunk, imm low, imm high, imm run, imm step}:
        for q in range(u * chunk, min((u + 1) * chunk, count)):  # this task's patches
            var start = patch_start_drawn(q, p.per_image, p.h, p.w, p.c, p.ph, p.pw, low, high) if p.drawn else (
                patch_start_all(q, p.per_image, p.h, p.w, p.c, p.pw))
            for r in range(p.ph):  # the patch's rows
                unsafe_memcpy(dest=y.unsafe_offset(q * words).unsafe_offset(r * run), src=x.unsafe_offset(start).unsafe_offset(r * step), count=run)

    host_parallelize(task, tasks)


def patches_reconstruct_host(src: Int, given: Int, h: Int, w: Int, c: Int, ph: Int, pw: Int, dst: Int):
    """The h x w x c image of the `given` patches at `src` into `dst`."""
    var n_out = h * w * c
    var tasks = host_predict_task_count_work(n_out, n_out * ph * pw)
    var chunk = host_predict_chunk(n_out, tasks)
    var x = ImgF32Ptr(unsafe_from_address=src)
    var y = ImgF32Ptr(unsafe_from_address=dst)

    def task(u: Int) {imm x, imm y, imm given, imm h, imm w, imm c, imm ph, imm pw, imm n_out, imm chunk}:
        for t in range(u * chunk, min((u + 1) * chunk, n_out)):  # this task's words
            y[unsafe_offset=t] = patch_pixel(x, given, t, h, w, c, ph, pw)

    host_parallelize(task, tasks)


def _number(g: GridPlan, r: ImgI32Ptr, s: ImgI32Ptr) -> Tuple[Int, Int]:
    """The kept voxels before each voxel (`r`) and the entries before its row (`s`; both n_x n_y n_z + 1 words), with
    their totals: each task counts its voxels, the tasks' totals are added up in order, each task adds what came
    before."""
    var whole = g.voxels()
    var tasks = host_predict_task_count_work(whole, whole * 8)
    var chunk = host_predict_chunk(whole, tasks)
    var totals = List[Int32](length=2 * tasks, fill=Int32(0))  # a task's kept voxels, then its entries
    var t: ImgI32Ptr = ndi_words(totals)
    var mask = ImgF32Ptr(unsafe_from_address=g.mask)

    def count(u: Int) {imm g, imm whole, imm chunk, imm mask, imm r, imm s, imm t}:
        var a = Int32(0)
        var b = Int32(0)
        for v in range(u * chunk, min((u + 1) * chunk, whole)):  # this task's voxels
            r[unsafe_offset=v] = a
            s[unsafe_offset=v] = b
            var entries = grid_row_count(mask, v, g.nx, g.ny, g.nz)
            if entries > 0:
                a += 1
                b += entries
        t[unsafe_offset=2 * u] = a
        t[unsafe_offset=2 * u + 1] = b

    host_parallelize(count, tasks)
    var side = Int32(0)
    var entries = Int32(0)
    for u in range(tasks):  # driver-loop: over the tasks' two totals, in order
        var a = totals[2 * u]
        var b = totals[2 * u + 1]
        totals[2 * u] = side
        totals[2 * u + 1] = entries
        side += a
        entries += b
    r[unsafe_offset=whole] = side
    s[unsafe_offset=whole] = entries

    def place(u: Int) {imm whole, imm chunk, imm r, imm s, imm t}:
        var a = t[unsafe_offset=2 * u]
        var b = t[unsafe_offset=2 * u + 1]
        for v in range(u * chunk, min((u + 1) * chunk, whole)):  # this task's voxels
            r[unsafe_offset=v] += a
            s[unsafe_offset=v] += b

    host_parallelize(place, tasks)
    _ = len(totals)  # read and written through `t` above
    return (Int(side), Int(entries))


def grid_graph_host(g: GridPlan, mut result: FnResult) raises:
    """The graph of the grid into the RESULT's fields: a voxel's row a unit."""
    var whole = g.voxels()
    var masked = g.mask != 0
    # (one word each that no row reads, without a mask)
    var rank = List[Int32](unsafe_uninit_length=whole + 1 if masked else 1)
    var start = List[Int32](unsafe_uninit_length=whole + 1 if masked else 1)
    var r: ImgI32Ptr = ndi_words(rank)
    var s: ImgI32Ptr = ndi_words(start)
    var side = whole
    var entries: Int
    if masked:
        var found = _number(g, r, s)
        side = found[0]
        entries = found[1]
    else:
        entries = grid_row_start(whole, g.nx, g.ny, g.nz)
    var fields = graph_alloc(result, g.dense, side, entries)
    var offsets = ImgI64Ptr(unsafe_from_address=Int(fields.indptr))
    var columns = ImgI32Ptr(unsafe_from_address=Int(fields.indices))
    var values = ImgF32Ptr(unsafe_from_address=Int(fields.data))
    if g.dense and side > 0:
        var rows = host_predict_task_count_work(side, side * side)
        var share = host_predict_chunk(side, rows)

        def clear(u: Int) {imm values, imm side, imm share}:
            for k in range(u * share * side, min((u + 1) * share, side) * side):  # this task's cells
                values[unsafe_offset=k] = Float32(0)

        host_parallelize(clear, rows)
    var tasks = host_predict_task_count_work(whole + 1, (whole + 1) * 8)
    var chunk = host_predict_chunk(whole + 1, tasks)
    var weighted = g.image != 0
    var img = ImgF32Ptr(unsafe_from_address=g.image) if weighted else values  # not read without an image

    def fill(u: Int) {imm g, imm whole, imm chunk, imm masked, imm weighted, imm side, imm img, imm r, imm s,
                      imm offsets, imm columns, imm values}:
        for v in range(u * chunk, min((u + 1) * chunk, whole + 1)):  # this task's voxels
            grid_fill(v, g.nx, g.ny, g.nz, img, weighted, r, s, masked, side, g.dense, offsets, columns, values)

    host_parallelize(fill, tasks)
    _ = len(rank)  # both read through `r` and `s` above
    _ = len(start)
