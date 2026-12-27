# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The host column of the fingerprint operations (lane chem-graph-1,
2026-11-29): `x_neighbors/fp_items.mojo`'s items, the same statements the
device threads run, split across the host's cores in FP_HOST_GRAIN-item
tasks (`core/host_parallel.host_parallelize`). No item of a launch reads
what another item of the same launch writes, so the bits are the ascending
loop's. The rows are read in place (no copy); the popcount word also looks
at the buffers' alignment (`fp_word_bytes`), which never changes a count."""
from core.host_parallel import host_parallelize
from x_neighbors.fp_items import (
    FP, IP, BP, FP_SCAN_BLOCK, fp_chunks, fp_chunk_rows, fp_word_bytes, fp_row_bytes, fp_check_item,
    fp_check_fold_item, fp_pair_item, fp_knn_chunk_item, fp_knn_merge_item, fp_radius_count_item,
    fp_scan_part_item, fp_scan_top_item, fp_scan_fill_item, fp_indptr_item, fp_radius_emit_item,
)

comptime FP_HOST_GRAIN = 256
"""Items per host task. A fingerprint item is one cell (a few to a few
hundred word loads) or one (query row, chunk) pair (up to a chunk of index
rows), so 256 of them outweigh a pool hop while a launch of 10^4 items still
spreads over 40 tasks. A cost rule over item counts."""


def _tasks(count: Int) -> Int:
    return (count + FP_HOST_GRAIN - 1) // FP_HOST_GRAIN if count > 0 else 0


def _blocks(count: Int) -> Int:
    return (count + FP_SCAN_BLOCK - 1) // FP_SCAN_BLOCK if count > 0 else 0


def op_fp_check(x: Int, info: Int, count: Int) raises:
    """The host column of `fp_dev.op_fp_check`."""
    var px = BP(unsafe_from_address=x)
    var pinfo = IP(unsafe_from_address=info)
    var nb = _blocks(count)
    var part = List[Int32](length=max(nb, 1), fill=Int32(0))
    var pp = IP(unsafe_from_address=Int(part.unsafe_ptr()))

    def task(b: Int) {imm px, imm pp, imm count}:
        fp_check_item(b, px, pp, count)

    host_parallelize(task, nb, 2 * count)
    fp_check_fold_item(0, pp, pinfo, nb)
    _ = part^


def op_fp_pairs(x: Int, y: Int, res: Int, n: Int, m: Int, width: Int, metric: Int, dist: Int) raises:
    """The host column of `fp_dev.op_fp_pairs`."""
    var px = BP(unsafe_from_address=x)
    var py = BP(unsafe_from_address=y)
    var pr = FP(unsafe_from_address=res)
    var word = fp_word_bytes(fp_row_bytes(metric, width), x, y)
    var count = n * m

    def task(k: Int) {imm px, imm py, imm pr, imm count, imm m, imm width, imm word, imm metric, imm dist}:
        var lo = k * FP_HOST_GRAIN
        var hi = min(lo + FP_HOST_GRAIN, count)
        for t in range(lo, hi):  # the task's cells in ascending order
            fp_pair_item(t, px, py, pr, m, width, word, metric, dist)

    host_parallelize(task, _tasks(count), 4 * count * width)


def op_fp_knn(x: Int, y: Int, dist: Int, idx: Int, n: Int, m: Int, width: Int, metric: Int, k: Int,
              exclude_self: Int) raises:
    """The host column of `fp_dev.op_fp_knn`."""
    var px = BP(unsafe_from_address=x)
    var py = BP(unsafe_from_address=y)
    var word = fp_word_bytes(fp_row_bytes(metric, width), x, y)
    var chunks = fp_chunks(n, m)
    var rows = fp_chunk_rows(m, chunks)
    var cells = n * chunks
    var pdist = FP(unsafe_from_address=dist)
    var pidx = IP(unsafe_from_address=idx)
    var cd = List[Float32](length=max(cells * k, 1) if chunks > 1 else 1, fill=Float32(0))
    var ci = List[Int32](length=max(cells * k, 1) if chunks > 1 else 1, fill=Int32(0))
    var pcd = FP(unsafe_from_address=Int(cd.unsafe_ptr())) if chunks > 1 else pdist
    var pci = IP(unsafe_from_address=Int(ci.unsafe_ptr())) if chunks > 1 else pidx

    def chunk_task(q: Int) {imm px, imm py, imm pcd, imm pci, imm cells, imm m, imm width, imm word, imm metric,
                            imm k, imm chunks, imm rows, imm exclude_self}:
        var lo = q * FP_HOST_GRAIN
        var hi = min(lo + FP_HOST_GRAIN, cells)
        for t in range(lo, hi):  # the task's (query row, chunk) items in ascending order
            fp_knn_chunk_item(t, px, py, pcd, pci, m, width, word, metric, k, chunks, rows, exclude_self)

    host_parallelize(chunk_task, _tasks(cells), cells * rows * (4 * width + 8))

    def merge_task(q: Int) {imm pcd, imm pci, imm pdist, imm pidx, imm n, imm k, imm chunks}:
        var lo = q * FP_HOST_GRAIN
        var hi = min(lo + FP_HOST_GRAIN, n)
        for t in range(lo, hi):  # the task's query rows in ascending order
            fp_knn_merge_item(t, pcd, pci, pdist, pidx, k, chunks)

    if chunks > 1:
        host_parallelize(merge_task, _tasks(n), 8 * n * k * chunks)
    _ = cd^
    _ = ci^


def op_fp_radius_count(x: Int, y: Int, off: Int, indptr: Int, info: Int, n: Int, m: Int, width: Int, metric: Int,
                       exclude_self: Int, radius: Float32) raises:
    """The host column of `fp_dev.op_fp_radius_count`."""
    var px = BP(unsafe_from_address=x)
    var py = BP(unsafe_from_address=y)
    var word = fp_word_bytes(fp_row_bytes(metric, width), x, y)
    var chunks = fp_chunks(n, m)
    var rows = fp_chunk_rows(m, chunks)
    var cells = n * chunks
    var nb = _blocks(cells)
    var cnt = List[Int32](length=max(cells, 1), fill=Int32(0))
    var part = List[Int32](length=max(nb, 1), fill=Int32(0))
    var pcnt = IP(unsafe_from_address=Int(cnt.unsafe_ptr()))
    var ppart = IP(unsafe_from_address=Int(part.unsafe_ptr()))
    var poff = IP(unsafe_from_address=off)
    var pinfo = IP(unsafe_from_address=info)
    var pip = IP(unsafe_from_address=indptr)

    def count_task(q: Int) {imm px, imm py, imm pcnt, imm cells, imm m, imm width, imm word, imm metric, imm chunks,
                            imm rows, imm exclude_self, imm radius}:
        var lo = q * FP_HOST_GRAIN
        var hi = min(lo + FP_HOST_GRAIN, cells)
        for t in range(lo, hi):  # the task's (query row, chunk) items in ascending order
            fp_radius_count_item(t, px, py, pcnt, m, width, word, metric, chunks, rows, exclude_self, radius)

    host_parallelize(count_task, _tasks(cells), cells * rows * (4 * width + 4))

    def part_task(b: Int) {imm pcnt, imm ppart, imm cells}:
        fp_scan_part_item(b, pcnt, ppart, cells)

    host_parallelize(part_task, nb, 2 * cells)
    fp_scan_top_item(0, ppart, pinfo, nb)

    def fill_task(b: Int) {imm pcnt, imm ppart, imm poff, imm cells}:
        fp_scan_fill_item(b, pcnt, ppart, poff, cells)

    host_parallelize(fill_task, nb, 2 * cells)

    def indptr_task(q: Int) {imm poff, imm pinfo, imm pip, imm n, imm chunks}:
        var lo = q * FP_HOST_GRAIN
        var hi = min(lo + FP_HOST_GRAIN, n + 1)
        for t in range(lo, hi):  # the task's row offsets in ascending order
            fp_indptr_item(t, poff, pinfo, pip, n, chunks)

    host_parallelize(indptr_task, _tasks(n + 1), 8 * n)
    _ = cnt^
    _ = part^


def op_fp_radius_emit(x: Int, y: Int, off: Int, out_idx: Int, out_dist: Int, n: Int, m: Int, width: Int,
                      metric: Int, exclude_self: Int, nnz: Int, radius: Float32) raises:
    """The host column of `fp_dev.op_fp_radius_emit`."""
    var px = BP(unsafe_from_address=x)
    var py = BP(unsafe_from_address=y)
    var word = fp_word_bytes(fp_row_bytes(metric, width), x, y)
    var chunks = fp_chunks(n, m)
    var rows = fp_chunk_rows(m, chunks)
    var cells = n * chunks
    var poff = IP(unsafe_from_address=off)
    var pix = IP(unsafe_from_address=out_idx)
    var pd = FP(unsafe_from_address=out_dist)

    def emit_task(q: Int) {imm px, imm py, imm poff, imm pix, imm pd, imm cells, imm m, imm width, imm word,
                           imm metric, imm chunks, imm rows, imm exclude_self, imm radius}:
        var lo = q * FP_HOST_GRAIN
        var hi = min(lo + FP_HOST_GRAIN, cells)
        for t in range(lo, hi):  # the task's (query row, chunk) items in ascending order
            fp_radius_emit_item(t, px, py, poff, pix, pd, m, width, word, metric, chunks, rows, exclude_self, radius)

    host_parallelize(emit_task, _tasks(cells), cells * rows * (4 * width + 4))
    _ = nnz
