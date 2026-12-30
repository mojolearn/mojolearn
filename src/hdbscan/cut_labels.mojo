# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A FITTED HIERARCHY CUT AT ONE HEIGHT (lane w1107, 2026-12-29; scikit-learn's HDBSCAN.dbscan_clustering, DBSCAN* at one
epsilon): the clusters are the pieces that the minimum spanning tree's edges shorter than the cut leave joined, which are
the pieces of the single linkage tree below it (scikit-learn's `labelling_at_cut`). A piece of fewer rows than
min_cluster_size is noise, -1. The clusters are numbered in the order of their first rows; scikit-learn numbers them by
the inner numbers of its union-find, so the same partition may carry other numbers there.

THE CPU COLUMN joins the edges by a union-find on one thread (each union reads the ones before it), the lower row the
root. A GPU COLUMN joins labels: every edge shorter than the cut offers the lower of its ends' roots to the higher (an
atomic integer minimum), then every row follows its label to the end of its chain, until no edge joins two roots (one
word read a round); the rows of each root are counted, the kept roots numbered by a scan. A label never exceeds its row,
so a piece's root is its lowest row on both columns, and every word is an integer: the same labels everywhere.

COST: once per call: one upload of the three edge lists, about log2(rows) rounds, one download of the labels. No state."""
from std.atomic import Atomic
from std.memory import bitcast
from max.gpu.host import DeviceContext
from core.fast_radix_sort import frs_exclusive_scan, frs_scan_blocks
from core.launch_words import launch_tid
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx

comptime _I32P = MutPointer[Int32, MutAnyOrigin]
comptime _F32P = MutPointer[Float32, MutAnyOrigin]
comptime _HostI32P = MutPointer[Int32, MutUntrackedOrigin]
comptime CUT_TPB = 256


def cut_height(cut: Float64) -> Float32:
    """The float32 height h for which a float32 distance is below h exactly where its float64 value is below `cut`: the
    least float32 not below it (0 for a cut that is not above 0, or is NaN: no distance is below it)."""
    if not cut > 0.0:
        return Float32(0.0)
    var h = Float32(cut)
    if Float64(h) < cut:
        h = bitcast[DType.float32](bitcast[DType.uint32](h) + UInt32(1))
    return h


@always_inline
def _blocks(units: Int) -> Int:
    return max((units + CUT_TPB - 1) // CUT_TPB, 1)


def cut_start_kernel(root: _I32P, rows: Int32):
    var i = launch_tid()
    if i < Int(rows):
        root.unsafe_store(i, Int32(i))


def cut_join_kernel(ends: _I32P, distance: _F32P, edges: Int32, height: Float32, root: _I32P, moved: _I32P):
    """Edge e below the height joins the roots of its two ends (`ends`: the first ends, then the second)."""
    var e = launch_tid()
    if e < Int(edges) and distance.unsafe_load(e) < height:
        var a = root.unsafe_load(Int(ends.unsafe_load(e)))
        var b = root.unsafe_load(Int(ends.unsafe_load(Int(edges) + e)))
        if a != b:
            _ = Atomic.min(root.unsafe_offset(Int(max(a, b))), min(a, b))
            moved.unsafe_store(0, Int32(1))


def cut_follow_kernel(root: _I32P, rows: Int32):
    """Each row's label the end of its chain (a label never exceeds its row, so the chain descends)."""
    var i = launch_tid()
    if i < Int(rows):
        var x = root.unsafe_load(i)
        while True:
            var next = root.unsafe_load(Int(x))
            if next == x:
                break
            x = next
        root.unsafe_store(i, x)


def cut_count_kernel(root: _I32P, rows: Int32, held: _I32P):
    var i = launch_tid()
    if i < Int(rows):
        _ = Atomic.fetch_add(held.unsafe_offset(Int(root.unsafe_load(i))), Int32(1))


def cut_kept_kernel(held: _I32P, rows: Int32, least: Int32, number: _I32P):
    """1 at the root of a cluster that is kept (a row that is no root holds no rows)."""
    var i = launch_tid()
    if i < Int(rows):
        var c = held.unsafe_load(i)
        number.unsafe_store(i, Int32(1) if c > 0 and c >= least else Int32(0))


def cut_label_kernel(root: _I32P, held: _I32P, number: _I32P, rows: Int32, least: Int32, labels: _I32P):
    var i = launch_tid()
    if i < Int(rows):
        var r = Int(root.unsafe_load(i))
        labels.unsafe_store(i, number.unsafe_load(r) if held.unsafe_load(r) >= least else Int32(-1))


def _cut_device(ends: List[Int32], distance: List[Float32], rows: Int, height: Float32, least: Int32, dst: Int) raises:
    var ctx = sequence_ctx()
    var edges = len(distance)
    var root = ctx.enqueue_create_buffer[DType.int32](rows)
    ctx.enqueue_function[cut_start_kernel](root.unsafe_ptr(), Int32(rows), grid_dim=_blocks(rows), block_dim=CUT_TPB)
    if edges > 0:
        var d_ends = ctx.enqueue_create_buffer[DType.int32](2 * edges)
        var d_distance = ctx.enqueue_create_buffer[DType.float32](edges)
        var moved = ctx.enqueue_create_buffer[DType.int32](1)
        ctx.enqueue_copy(dst_buf=d_ends, src_ptr=ends.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=d_distance, src_ptr=distance.unsafe_ptr())
        var word = List[Int32](length=1, fill=Int32(1))
        while word[0] != 0:  # driver-loop: to the fixed point (one word read a round)
            ctx.enqueue_memset(moved, Int32(0))
            ctx.enqueue_function[cut_join_kernel](
                d_ends.unsafe_ptr(), d_distance.unsafe_ptr(), Int32(edges), height, root.unsafe_ptr(), moved.unsafe_ptr(),
                grid_dim=_blocks(edges), block_dim=CUT_TPB)
            ctx.enqueue_function[cut_follow_kernel](root.unsafe_ptr(), Int32(rows), grid_dim=_blocks(rows), block_dim=CUT_TPB)
            ctx.enqueue_copy(dst_ptr=word.unsafe_ptr(), src_buf=moved)
            ctx.synchronize()
        _ = d_ends^
        _ = d_distance^
        _ = moved^
    var held = ctx.enqueue_create_buffer[DType.int32](rows)
    var number = ctx.enqueue_create_buffer[DType.int32](rows)
    var totals = ctx.enqueue_create_buffer[DType.int32](max(frs_scan_blocks(rows), 1))
    var labels = ctx.enqueue_create_buffer[DType.int32](rows)
    ctx.enqueue_memset(held, Int32(0))
    ctx.enqueue_function[cut_count_kernel](root.unsafe_ptr(), Int32(rows), held.unsafe_ptr(), grid_dim=_blocks(rows),
                                           block_dim=CUT_TPB)
    ctx.enqueue_function[cut_kept_kernel](held.unsafe_ptr(), Int32(rows), least, number.unsafe_ptr(),
                                          grid_dim=_blocks(rows), block_dim=CUT_TPB)
    frs_exclusive_scan(ctx, number, rows, totals)
    ctx.enqueue_function[cut_label_kernel](root.unsafe_ptr(), held.unsafe_ptr(), number.unsafe_ptr(), Int32(rows), least,
                                           labels.unsafe_ptr(), grid_dim=_blocks(rows), block_dim=CUT_TPB)
    ctx.enqueue_copy(dst_ptr=_HostI32P(unsafe_from_address=dst), src_buf=labels)
    ctx.synchronize()
    _ = root^
    _ = held^
    _ = number^
    _ = totals^
    _ = labels^


def _cut_root(mut root: List[Int32], row: Int) -> Int:
    """The root of `row`, its chain halved on the way."""
    var x = row
    while Int(root[x]) != x:
        root[x] = root[Int(root[x])]
        x = Int(root[x])
    return x


def _cut_host(ends: List[Int32], distance: List[Float32], rows: Int, height: Float32, least: Int32, dst: Int):
    var edges = len(distance)
    var root = List[Int32](capacity=rows)
    for i in range(rows):  # the CPU column's one thread (the module note)
        root.append(Int32(i))
    for e in range(edges):
        if distance[e] < height:
            var a = _cut_root(root, Int(ends[e]))
            var b = _cut_root(root, Int(ends[edges + e]))
            if a != b:
                root[max(a, b)] = Int32(min(a, b))
    var held = List[Int32](length=rows, fill=Int32(0))
    for i in range(rows):
        var r = _cut_root(root, i)
        root[i] = Int32(r)
        held[r] += 1
    var labels = _HostI32P(unsafe_from_address=dst)
    var number = List[Int32](length=rows, fill=Int32(-1))
    var next = Int32(0)
    for i in range(rows):
        var r = Int(root[i])
        if r == i and held[r] >= least:
            number[r] = next
            next += 1
        labels[unsafe_offset=i] = number[r]


def cut_labels(ends: List[Int32], distance: List[Float32], rows: Int, cut: Float64, least: Int, dst: Int) raises:
    """The clusters of `rows` rows at the height `cut`, int32 labels at `dst` (the module note), on this library's column.
    `ends`: every edge's first row, then every edge's second row; `distance`: the edges' lengths."""
    if rows <= 0:
        return
    if len(ends) != 2 * len(distance):
        raise Error("RuntimeError: mojolearn: a hierarchy's edge lists differ in length")
    var height = cut_height(cut)
    var floor = Int32(min(max(least, 0), 2147483647))
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _cut_host(ends, distance, rows, height, floor, dst)
    else:
        _cut_device(ends, distance, rows, height, floor, dst)
