# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""IMAGE PATCHES AND PIXEL GRAPHS ON THE HOST COLUMN (lane w742, 2026-12-23): image/patches_body.mojo's bodies, the
ones the device's launches run (image/patches_device.mojo), over the host's cores: contiguous tasks of patches, pixels
or voxels, each writing only its own words, so the split moves no bit. HOST ONLY: no launch."""
from std.memory import unsafe_memcpy

from core.fn_entry_kit import FnResult
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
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

    def task(u: Int) {imm src, imm dst, imm p, imm count, imm words, imm chunk, imm low, imm high, imm run, imm step}:
        var x = ImgF32Ptr(unsafe_from_address=src)
        var y = ImgF32Ptr(unsafe_from_address=dst)
        for q in range(u * chunk, min((u + 1) * chunk, count)):  # this task's patches
            var start = patch_start_drawn(q, p.per_image, p.h, p.w, p.c, p.ph, p.pw, low, high) if p.drawn else (
                patch_start_all(q, p.per_image, p.h, p.w, p.c, p.pw))
            for r in range(p.ph):  # the patch's rows
                unsafe_memcpy(dest=y + q * words + r * run, src=x + start + r * step, count=run)

    host_parallelize(task, tasks)


def patches_reconstruct_host(src: Int, given: Int, h: Int, w: Int, c: Int, ph: Int, pw: Int, dst: Int):
    """The h x w x c image of the `given` patches at `src` into `dst`."""
    var n_out = h * w * c
    var tasks = host_predict_task_count_work(n_out, n_out * ph * pw)
    var chunk = host_predict_chunk(n_out, tasks)

    def task(u: Int) {imm src, imm dst, imm given, imm h, imm w, imm c, imm ph, imm pw, imm n_out, imm chunk}:
        var x = ImgF32Ptr(unsafe_from_address=src)
        var y = ImgF32Ptr(unsafe_from_address=dst)
        for t in range(u * chunk, min((u + 1) * chunk, n_out)):  # this task's words
            y[t] = patch_pixel(x, given, t, h, w, c, ph, pw)

    host_parallelize(task, tasks)


def _number(g: GridPlan, mut rank: List[Int32], mut start: List[Int32]) -> Tuple[Int, Int]:
    """The kept voxels before each voxel and the entries before its row (both n_x n_y n_z + 1 words), with their
    totals: each task counts its voxels, the tasks' totals are added up in order, each task adds what came before."""
    var whole = g.voxels()
    var tasks = host_predict_task_count_work(whole, whole * 8)
    var chunk = host_predict_chunk(whole, tasks)
    var kept = List[Int32](length=tasks, fill=Int32(0))
    var stored = List[Int32](length=tasks, fill=Int32(0))
    var rank_at = Int(rank.unsafe_ptr())
    var start_at = Int(start.unsafe_ptr())
    var kept_at = Int(kept.unsafe_ptr())
    var stored_at = Int(stored.unsafe_ptr())

    def count(u: Int) {imm g, imm whole, imm chunk, imm rank_at, imm start_at, imm kept_at, imm stored_at}:
        var mask = ImgF32Ptr(unsafe_from_address=g.mask)
        var r = ImgI32Ptr(unsafe_from_address=rank_at)
        var s = ImgI32Ptr(unsafe_from_address=start_at)
        var a = Int32(0)
        var b = Int32(0)
        for v in range(u * chunk, min((u + 1) * chunk, whole)):  # this task's voxels
            r[v] = a
            s[v] = b
            var entries = grid_row_count(mask, v, g.nx, g.ny, g.nz)
            if entries > 0:
                a += 1
                b += entries
        ImgI32Ptr(unsafe_from_address=kept_at)[u] = a
        ImgI32Ptr(unsafe_from_address=stored_at)[u] = b

    host_parallelize(count, tasks)
    var side = Int32(0)
    var entries = Int32(0)
    for u in range(tasks):  # driver-loop: over the tasks' two totals, in order
        var a = kept[u]
        var b = stored[u]
        kept[u] = side
        stored[u] = entries
        side += a
        entries += b
    rank[whole] = side
    start[whole] = entries

    def place(u: Int) {imm whole, imm chunk, imm rank_at, imm start_at, imm kept_at, imm stored_at}:
        var r = ImgI32Ptr(unsafe_from_address=rank_at)
        var s = ImgI32Ptr(unsafe_from_address=start_at)
        var a = ImgI32Ptr(unsafe_from_address=kept_at)[u]
        var b = ImgI32Ptr(unsafe_from_address=stored_at)[u]
        for v in range(u * chunk, min((u + 1) * chunk, whole)):  # this task's voxels
            r[v] += a
            s[v] += b

    host_parallelize(place, tasks)
    _ = len(kept)  # both read through their addresses above
    _ = len(stored)
    return (Int(side), Int(entries))


def grid_graph_host(g: GridPlan, mut result: FnResult) raises:
    """The graph of the grid into the RESULT's fields: a voxel's row a unit."""
    var whole = g.voxels()
    var masked = g.mask != 0
    var rank = List[Int32](length=1, fill=Int32(0))  # one word no row reads, without a mask
    var start = List[Int32](length=1, fill=Int32(0))
    var side = whole
    var entries: Int
    if masked:
        rank = List[Int32](unsafe_uninit_length=whole + 1)
        start = List[Int32](unsafe_uninit_length=whole + 1)
        var found = _number(g, rank, start)
        side = found[0]
        entries = found[1]
    else:
        entries = grid_row_start(whole, g.nx, g.ny, g.nz)
    var fields = graph_alloc(result, g.dense, side, entries)
    var indptr_at = Int(fields.indptr)
    var indices_at = Int(fields.indices)
    var data_at = Int(fields.data)
    if g.dense and side > 0:
        var rows = host_predict_task_count_work(side, side * side)
        var share = host_predict_chunk(side, rows)

        def clear(u: Int) {imm data_at, imm side, imm share}:
            var y = ImgF32Ptr(unsafe_from_address=data_at)
            for k in range(u * share * side, min((u + 1) * share, side) * side):  # this task's cells
                y[k] = Float32(0)

        host_parallelize(clear, rows)
    var tasks = host_predict_task_count_work(whole + 1, (whole + 1) * 8)
    var chunk = host_predict_chunk(whole + 1, tasks)
    var rank_at = Int(rank.unsafe_ptr())
    var start_at = Int(start.unsafe_ptr())
    var weighted = g.image != 0
    var image_at = g.image if weighted else data_at  # not read without an image

    def fill(u: Int) {imm g, imm whole, imm chunk, imm masked, imm weighted, imm side, imm image_at, imm rank_at,
                      imm start_at, imm indptr_at, imm indices_at, imm data_at}:
        var img = ImgF32Ptr(unsafe_from_address=image_at)
        var r = ImgI32Ptr(unsafe_from_address=rank_at)
        var s = ImgI32Ptr(unsafe_from_address=start_at)
        var offsets = ImgI64Ptr(unsafe_from_address=indptr_at)
        var columns = ImgI32Ptr(unsafe_from_address=indices_at)
        var values = ImgF32Ptr(unsafe_from_address=data_at)
        for v in range(u * chunk, min((u + 1) * chunk, whole + 1)):  # this task's voxels
            grid_fill(v, g.nx, g.ny, g.nz, img, weighted, r, s, masked, side, g.dense, offsets, columns, values)

    host_parallelize(fill, tasks)
    _ = len(rank)  # both read through their addresses above
    _ = len(start)
