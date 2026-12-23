# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""KDTREE AND BALLTREE ON THE DEVICE COLUMN (lane w748, 2026-12-23; AGENTS.md "The GPU path", "A GPU request is never
silently served on the CPU"): the build and the four queries of cluster/space_tree.mojo's tree as launches. The words
are the host column's: the queries are cluster/space_tree_cells.mojo's bodies, one thread a query, and the build makes
the same tree (cluster/space_tree.mojo THE SPLIT).

THE BUILD, level by level (`space_tree_build_device`; a driver loop over the tree's levels, nothing read back in it:
every size of a level is arithmetic on n). One level is:
  the boxes      a thread a (node, slice of TREE_SLICE rows, feature) takes the least and the largest value, then a
                 thread a (node, feature) folds the slices (least and largest: exact in any order) and writes a ball's
                 centre;
  the split      a thread a node finds its widest feature; a thread a row makes its key (the value along its node's
                 widest feature, order-twiddled); ONE stable radix sort of the level's rows by that key
                 (core/stable_radix_sort.mojo: integer work, no atomics), then one more by the node's number, so each
                 node's rows are in (value, place before) order; a thread a row gathers the row numbers; a thread a
                 node halves its run for its children; a thread a row moves to its child.
After the last level: the rows gathered into the tree's order, their squared norms (the k-NN search's own
`row_norm_kernel`), each node's radius and largest squared norm by the same two-step fold (a second driver loop over
the levels), and the logarithms of the rows' weights. Then the tree's words come to the host once (the state keeps
them: idx_array, a saved model, and the upload of a later query).

A QUERY uploads the tree's words and the query rows, launches one kernel (two passes and a scan between them for
query_radius: the radius search's form) and brings back the answer. Nothing of a query runs on the host: no loop over
rows, queries or a downloaded buffer. The one word read between launches is query_radius' total, which sizes the fill
pass. The tree's words go up on every query call (one copy, no host work); keeping them resident between calls is
docs/plans/OPEN_WORK_0.9.2.md section G's row.

WHAT A THREAD HOLDS: registers only (cluster/space_tree_cells.mojo THE WALKS HOLD NO STACK AND NO LIST): no frame
array, no device workspace, on any vendor.

A kernel argument is a buffer's own pointer; offsets are words added inside the kernel (Metal). The metric is a
compile-time CELL of each walk kernel, chosen once per launch (AGENTS.md part 6). The family's process context
(cluster/nca_device.mojo NCA_DEVCTX_SLOT)."""
from std.memory import bitcast
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from cluster.nca_device import NCA_DEVCTX_SLOT
from cluster.space_tree import (
    SpaceTree, TREE_R_BLOCK, TREE_RAN_DEVICE, space_tree_shape, tree_cells_checked, tree_density_cut, tree_log_weight,
    tree_no_cell, tree_rows_refusal, tree_unit_radius,
)
from cluster.space_tree_cells import (
    TFP, TIP, TKP, TreeDims, TREE_FORM_L2, TREE_FORM_SCAN, space_tree_boolean, tree_at_centre, tree_at_heavy,
    tree_at_high, tree_at_radius, tree_at_start, tree_at_stop, tree_cell_of, tree_centre_value, tree_density,
    tree_hit_distance, tree_hit_row, tree_ints_len, tree_key_distance, tree_knn_walk, tree_level_rows, tree_nodef_len,
    tree_radius_walk, tree_reach_cell, tree_twiddle,
)
from core.device_zero import enqueue_fill
from core.neural_context import process_ctx
from core.row_norms import enqueue_row_norms
from core.stable_radix_sort import (
    key_bits_for, stable_radix_bsum_len, stable_radix_counts_len, stable_radix_sort_pairs_u32,
)
from neighbors.impl.ball_cover.scan import rbc_exclusive_scan_launch
from neighbors.metric_space import MetricSpace, metric_space_overflow
from neighbors.metric_space_device import metric_space_device

comptime TREE_TPB = 256
#: the rows of one slice of a node in the build's two-step folds
comptime TREE_SLICE = 256
comptime _UP = MutPointer[UInt32, MutAnyOrigin]
comptime _LP = MutPointer[Int64, MutAnyOrigin]
comptime _LOW_HALF = UInt64(4294967295)

comptime _FLAG_BALL = 1
comptime _FLAG_SCAN = 2
comptime _FLAG_FILL = 4
comptime _FLAG_DISTANCE = 8
comptime _FLAG_BY_DISTANCE = 16
comptime _FLAG_WEIGHTED = 32
comptime _FLAG_LOG = 64
comptime _FLAG_TRUTH = 128


@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _grid(units: Int) -> Int:
    return max((units + TREE_TPB - 1) // TREE_TPB, 1)


@always_inline
def _dims(n: Int32, d: Int32, nodes: Int32, flags: Int32, form: Int32, metric: Int32, p: Float32) -> TreeDims:
    return TreeDims(Int(n), Int(d), Int(nodes), (Int(flags) & _FLAG_BALL) != 0, Int(form), Int(metric), p,
                    (Int(flags) & _FLAG_SCAN) != 0)


# ---------------------------------------------------------------- the build's kernels


def tb_truth_kernel(rows: TFP, n: Int32, d: Int32):
    """Every word replaced by its truth value (a boolean metric's rows)."""
    var u = _tid()
    if u < Int(n) * Int(d):
        rows.unsafe_store(u, Float32(1.0) if rows.unsafe_load(u) != Float32(0.0) else Float32(0.0))


def tb_start_kernel(ids: _UP, pos: _UP, ints: TIP, n: Int32, nodes: Int32):
    """The rows in their given order, all in the root."""
    var r = _tid()
    if r < Int(n):
        ids.unsafe_store(r, UInt32(r))
        pos.unsafe_store(r, UInt32(0))
    if r == 0:
        ints.unsafe_store(tree_at_start(Int(n)), Int32(0))
        ints.unsafe_store(tree_at_stop(Int(n), Int(nodes)), n)


def tb_extent_part_kernel(rows: TFP, ids: _UP, ints: TIP, part: TFP, n: Int32, d: Int32, nodes: Int32, first: Int32,
                          count: Int32, slices: Int32):
    """Unit (node, slice, feature): the least and the largest value of the slice's rows along the feature."""
    var u = _tid()
    var width = Int(d)
    var per = Int(slices)
    if u < Int(count) * per * width:
        var j = u % width
        var s = (u // width) % per
        var node = Int(first) + u // (width * per)
        var a = Int(ints.unsafe_load(tree_at_start(Int(n)) + node)) + s * TREE_SLICE
        var b = min(a + TREE_SLICE, Int(ints.unsafe_load(tree_at_stop(Int(n), Int(nodes)) + node)))
        var least = bitcast[DType.float32](UInt32(0x7F800000))
        var most = bitcast[DType.float32](UInt32(0xFF800000))
        for r in range(a, b):  # native data loop (one slice's rows, one feature)
            var v = rows.unsafe_load(Int(ids.unsafe_load(r)) * width + j)
            if v < least:
                least = v
            if v > most:
                most = v
        part.unsafe_store(2 * u, least)
        part.unsafe_store(2 * u + 1, most)


def tb_extent_fold_kernel(part: TFP, nodef: TFP, d: Int32, nodes: Int32, first: Int32, count: Int32, slices: Int32,
                          flags: Int32):
    """Unit (node, feature): the node's box side from its slices, and a ball's centre."""
    var u = _tid()
    var width = Int(d)
    var per = Int(slices)
    if u < Int(count) * width:
        var c = u // width
        var j = u - c * width
        var node = Int(first) + c
        var least = bitcast[DType.float32](UInt32(0x7F800000))
        var most = bitcast[DType.float32](UInt32(0xFF800000))
        for s in range(per):  # native data loop (the node's slices)
            var at = 2 * ((c * per + s) * width + j)
            var low = part.unsafe_load(at)
            var high = part.unsafe_load(at + 1)
            if low < least:
                least = low
            if high > most:
                most = high
        nodef.unsafe_store(node * width + j, least)
        nodef.unsafe_store(tree_at_high(Int(nodes), width) + node * width + j, most)
        if (Int(flags) & _FLAG_BALL) != 0:
            nodef.unsafe_store(tree_at_centre(Int(nodes), width) + node * width + j,
                               tree_centre_value(least, most, (Int(flags) & _FLAG_TRUTH) != 0))


def tb_wide_kernel(nodef: TFP, wide: TIP, d: Int32, nodes: Int32, first: Int32, count: Int32):
    """Unit node: its widest feature, the first such."""
    var u = _tid()
    var width = Int(d)
    if u < Int(count):
        var node = Int(first) + u
        var high = tree_at_high(Int(nodes), width)
        var widest = 0
        var spread = Float32(-1.0)
        for j in range(width):  # native data loop (the node's sides)
            var s = nodef.unsafe_load(high + node * width + j) - nodef.unsafe_load(node * width + j)
            if s > spread:
                spread = s
                widest = j
        wide.unsafe_store(u, Int32(widest))


def tb_key_kernel(rows: TFP, ids: _UP, pos: _UP, wide: TIP, keys: _UP, perm: _UP, n: Int32, d: Int32):
    """Unit row place: its sort key, the value along its node's widest feature; and its place."""
    var r = _tid()
    if r < Int(n):
        var j = Int(wide.unsafe_load(Int(pos.unsafe_load(r))))
        keys.unsafe_store(r, tree_twiddle(rows.unsafe_load(Int(ids.unsafe_load(r)) * Int(d) + j)))
        perm.unsafe_store(r, UInt32(r))


def tb_node_key_kernel(pos: _UP, perm: _UP, keys: _UP, n: Int32):
    """Unit sorted place: the node of the row sorted there."""
    var i = _tid()
    if i < Int(n):
        keys.unsafe_store(i, pos.unsafe_load(Int(perm.unsafe_load(i))))


def tb_gather_kernel(ids: _UP, perm: _UP, moved: _UP, n: Int32):
    """Unit sorted place: the row number sorted there."""
    var i = _tid()
    if i < Int(n):
        moved.unsafe_store(i, ids.unsafe_load(Int(perm.unsafe_load(i))))


def tb_children_kernel(ints: TIP, n: Int32, nodes: Int32, first: Int32, count: Int32):
    """Unit node: its run halved for its two children."""
    var u = _tid()
    if u < Int(count):
        var node = Int(first) + u
        var at_start = tree_at_start(Int(n))
        var at_stop = tree_at_stop(Int(n), Int(nodes))
        var a = ints.unsafe_load(at_start + node)
        var b = ints.unsafe_load(at_stop + node)
        var middle = a + (b - a) // 2
        ints.unsafe_store(at_start + 2 * node + 1, a)
        ints.unsafe_store(at_stop + 2 * node + 1, middle)
        ints.unsafe_store(at_start + 2 * node + 2, middle)
        ints.unsafe_store(at_stop + 2 * node + 2, b)


def tb_descend_kernel(pos: _UP, ints: TIP, n: Int32, first: Int32):
    """Unit row place: its node's child (the node's number within the next level)."""
    var r = _tid()
    if r < Int(n):
        var u = Int(pos.unsafe_load(r))
        var middle = Int(ints.unsafe_load(tree_at_start(Int(n)) + 2 * (Int(first) + u) + 2))
        pos.unsafe_store(r, UInt32(2 * u + (1 if r >= middle else 0)))


def tb_place_kernel(rows: TFP, ids: _UP, placed: TFP, ints: TIP, n: Int32, d: Int32):
    """Unit word of the tree's rows: the row sorted there; its number into idx_array."""
    var u = _tid()
    var width = Int(d)
    if u < Int(n) * width:
        var r = u // width
        var j = u - r * width
        var row = Int(ids.unsafe_load(r))
        placed.unsafe_store(u, rows.unsafe_load(row * width + j))
        if j == 0:
            ints.unsafe_store(r, Int32(row))


def tb_reach_part_kernel[CELL: Int](rows: TFP, norms: TFP, nodef: TFP, ints: TIP, part: TFP, n: Int32, d: Int32,
                                    nodes: Int32, flags: Int32, form: Int32, metric: Int32, p: Float32, first: Int32,
                                    count: Int32, slices: Int32):
    """Unit (node, slice): the largest distance of the slice's rows to the node's centre (a ball with a bound) and
    their largest squared norm (the euclidean form)."""
    var u = _tid()
    var per = Int(slices)
    if u < Int(count) * per:
        var t = _dims(n, d, nodes, flags, form, metric, p)
        var node = Int(first) + u // per
        var a = Int(ints.unsafe_load(tree_at_start(t.n) + node)) + (u % per) * TREE_SLICE
        var b = min(a + TREE_SLICE, Int(ints.unsafe_load(tree_at_stop(t.n, t.nodes) + node)))
        var round = t.ball and t.form != TREE_FORM_SCAN
        var euclid = t.form == TREE_FORM_L2
        var centre = nodef + tree_at_centre(t.nodes, t.d)
        var far = Float32(0.0)
        var most = Float32(0.0)
        for r in range(a, b):  # native data loop (one slice's rows)
            if euclid:
                var v = norms.unsafe_load(r)
                if v > most:
                    most = v
            if round:
                var c = tree_reach_cell[CELL](centre, node, rows, r, t)
                if c > far:
                    far = c
        part.unsafe_store(2 * u, far)
        part.unsafe_store(2 * u + 1, most)


def tb_reach_fold_kernel(part: TFP, nodef: TFP, d: Int32, nodes: Int32, first: Int32, count: Int32, slices: Int32):
    """Unit node: its radius and its largest squared norm from its slices."""
    var u = _tid()
    var per = Int(slices)
    if u < Int(count):
        var node = Int(first) + u
        var far = Float32(0.0)
        var most = Float32(0.0)
        for s in range(per):  # native data loop (the node's slices)
            var c = part.unsafe_load(2 * (u * per + s))
            var v = part.unsafe_load(2 * (u * per + s) + 1)
            if c > far:
                far = c
            if v > most:
                most = v
        nodef.unsafe_store(tree_at_radius(Int(nodes), Int(d)) + node, far)
        nodef.unsafe_store(tree_at_heavy(Int(nodes), Int(d)) + node, most)


def tb_logw_kernel(weights: TFP, ints: TIP, logw: TFP, n: Int32):
    """Unit row of the tree: the logarithm of its weight."""
    var r = _tid()
    if r < Int(n):
        logw.unsafe_store(r, tree_log_weight(weights.unsafe_load(Int(ints.unsafe_load(r)))))


# ---------------------------------------------------------------- the queries' kernels


def tree_knn_kernel[CELL: Int](rows: TFP, norms: TFP, nodef: TFP, ints: TIP, q: TFP, qnorms: TFP, keys: TKP,
                               dist: TFP, ids: _LP, n: Int32, d: Int32, nodes: Int32, flags: Int32, form: Int32,
                               metric: Int32, p: Float32, nq: Int32, k: Int32):
    """Unit query: its k nearest rows (cluster/space_tree_cells.mojo `tree_knn_walk`), then its answer's words."""
    var i = _tid()
    if i < Int(nq):
        var t = _dims(n, d, nodes, flags, form, metric, p)
        var width = Int(k)
        var qn = qnorms.unsafe_load(i) if t.form == TREE_FORM_L2 else Float32(0.0)
        tree_knn_walk[CELL](rows, norms, nodef, ints, q, i, qn, t, keys + i * width, width)
        for s in range(width):  # small-loop(k: one query's answer)
            var key = keys.unsafe_load(i * width + s)
            dist.unsafe_store(i * width + s, tree_key_distance(key))
            ids.unsafe_store(i * width + s, Int64(key & _LOW_HALF))


def tree_radius_kernel[CELL: Int](rows: TFP, nodef: TFP, ints: TIP, q: TFP, radii: TFP, counts: TIP, starts: TIP,
                                  hits: TKP, n: Int32, d: Int32, nodes: Int32, flags: Int32, form: Int32,
                                  metric: Int32, p: Float32, nq: Int32, units: Int32, mode: Int32):
    """Unit u: query u % nq against its radius (cluster/space_tree_cells.mojo `tree_radius_walk`): the count pass
    writes its count, the fill pass its sorted keys into its own run of `hits`."""
    var u = _tid()
    if u < Int(units):
        var t = _dims(n, d, nodes, flags, form, metric, p)
        var fill = (Int(flags) & _FLAG_FILL) != 0
        var at = Int(starts.unsafe_load(u)) if fill else 0
        var count = tree_radius_walk[CELL](rows, nodef, ints, q, u % Int(nq), t,
                                           tree_unit_radius(radii, Int(mode), u, Int(nq)), fill,
                                           (Int(flags) & _FLAG_DISTANCE) != 0, (Int(flags) & _FLAG_BY_DISTANCE) != 0,
                                           hits, at)
        if not fill:
            counts.unsafe_store(u, Int32(count))


def tree_hits_kernel(hits: TKP, ids: _LP, dist: TFP, total: Int32, flags: Int32):
    """Unit row of a radius answer: its row number and its distance from its key."""
    var e = _tid()
    if e < Int(total):
        var key = hits.unsafe_load(e)
        var by_distance = (Int(flags) & _FLAG_BY_DISTANCE) != 0
        ids.unsafe_store(e, tree_hit_row(key, by_distance))
        if (Int(flags) & _FLAG_DISTANCE) != 0:
            dist.unsafe_store(e, tree_hit_distance(key, by_distance))


def tree_widen_kernel(counts: TIP, wide: _LP, n: Int32):
    """Unit query: its count as the answer's int64."""
    var i = _tid()
    if i < Int(n):
        wide.unsafe_store(i, Int64(counts.unsafe_load(i)))


def tree_sum_part_kernel(counts: TIP, parts: _LP, nq: Int32, blocks: Int32, per: Int32):
    """Unit (block, slice): the sum of a slice of TREE_SLICE of the block's `nq` counts (exact integers)."""
    var u = _tid()
    if u < Int(blocks) * Int(per):
        var j = u // Int(per)
        var a = (u % Int(per)) * TREE_SLICE
        var b = min(a + TREE_SLICE, Int(nq))
        var total = Int64(0)
        for i in range(a, b):  # native data loop (one slice's counts)
            total += Int64(counts.unsafe_load(j * Int(nq) + i))
        parts.unsafe_store(u, total)


def tree_sum_fold_kernel(parts: _LP, totals: _LP, blocks: Int32, per: Int32):
    """Unit block: the sum of its slices."""
    var j = _tid()
    if j < Int(blocks):
        var total = Int64(0)
        for s in range(Int(per)):  # native data loop (the block's slices)
            total += parts.unsafe_load(j * Int(per) + s)
        totals.unsafe_store(j, total)


def tree_density_kernel[CELL: Int](rows: TFP, nodef: TFP, ints: TIP, logw: TFP, q: TFP, dst: TFP, n: Int32, d: Int32,
                                   nodes: Int32, flags: Int32, form: Int32, metric: Int32, p: Float32, nq: Int32,
                                   h: Float32, kernel: Int32, absolute: Float32, rtol: Float32, norm: Float32):
    """Unit query: its kernel density (cluster/space_tree_cells.mojo `tree_density`)."""
    var i = _tid()
    if i < Int(nq):
        var t = _dims(n, d, nodes, flags, form, metric, p)
        dst.unsafe_store(i, tree_density[CELL](rows, nodef, ints, logw, q, i, t, h, Int(kernel),
                                               (Int(flags) & _FLAG_WEIGHTED) != 0, absolute, rtol, norm,
                                               (Int(flags) & _FLAG_LOG) != 0))


# ---------------------------------------------------------------- the build


def tree_moved_device(space: MetricSpace, rows: List[Float32], n: Int, d: Int) raises -> List[Float32]:
    """`rows` in the metric's space (`space` holds a map), moved on the device (neighbors/metric_space_device.mojo)."""
    var ctx = process_ctx[NCA_DEVCTX_SLOT]()
    var dst = List[Float32](length=max(n * d, 1), fill=Float32(0.0))
    var status = metric_space_device(ctx, Int(rows.unsafe_ptr()), Int(space.centre.unsafe_ptr()),
                                     Int(space.words.unsafe_ptr()), Int(dst.unsafe_ptr()), n, d, space.kind)
    metric_space_overflow(status)
    _ = len(rows) + len(space.centre) + len(space.words)  # read through their addresses
    return dst^


def space_tree_build_device(rows: List[Float32], n: Int, d: Int, ball: Bool, leaf_size: Int, metric: Int, p: Float32,
                            weights: List[Float32]) raises -> SpaceTree:
    """`space_tree_build` on the device (module note, THE BUILD): the same tree, word for word. `rows` are the caller's
    rows as given (a boolean metric's are made truth values here, on the device). Answers a tree built on
    TREE_RAN_DEVICE."""
    tree_cells_checked()
    var t = space_tree_shape(n, d, ball, leaf_size, metric, p)
    var ctx = process_ctx[NCA_DEVCTX_SLOT]()
    var levels = t.levels
    var nodes = t.nodes
    var euclid = t.form == TREE_FORM_L2
    var weighted = len(weights) > 0
    var flags = Int32((_FLAG_BALL if ball else 0) | (_FLAG_TRUTH if space_tree_boolean(metric) else 0))
    var wn = Int32(n)
    var wd = Int32(d)
    var wnodes = Int32(nodes)
    var drows = ctx.enqueue_create_buffer[DType.float32](n * d)
    ctx.enqueue_copy(dst_buf=drows, src_ptr=rows.unsafe_ptr())
    if space_tree_boolean(metric):
        ctx.enqueue_function[tb_truth_kernel](drows.unsafe_ptr(), wn, wd, grid_dim=_grid(n * d), block_dim=TREE_TPB)
    var dints = ctx.enqueue_create_buffer[DType.int32](tree_ints_len(n, nodes))
    var dnodef = ctx.enqueue_create_buffer[DType.float32](tree_nodef_len(nodes, d, ball))
    enqueue_fill(ctx, dnodef, Float32(0.0))
    var ids = ctx.enqueue_create_buffer[DType.uint32](n)
    var moved = ctx.enqueue_create_buffer[DType.uint32](n)
    var pos = ctx.enqueue_create_buffer[DType.uint32](n)
    var keys = ctx.enqueue_create_buffer[DType.uint32](n)
    var perm = ctx.enqueue_create_buffer[DType.uint32](n)
    var temp_keys = ctx.enqueue_create_buffer[DType.uint32](n)
    var temp_perm = ctx.enqueue_create_buffer[DType.uint32](n)
    var wide = ctx.enqueue_create_buffer[DType.int32](nodes)
    var counts = ctx.enqueue_create_buffer[DType.int32](max(stable_radix_counts_len(n), 1))
    var bsum = ctx.enqueue_create_buffer[DType.int32](max(stable_radix_bsum_len(n), 1))
    # a level's slices: count * ceil(m / TREE_SLICE) <= n / TREE_SLICE + 2 * count for its largest node's m rows
    var part = ctx.enqueue_create_buffer[DType.float32]((n // TREE_SLICE + 2 * nodes + 1) * 2 * d)
    ctx.enqueue_function[tb_start_kernel](
        ids.unsafe_ptr(), pos.unsafe_ptr(), dints.unsafe_ptr(), wn, wnodes, grid_dim=_grid(n), block_dim=TREE_TPB)
    for level in range(levels):  # driver-loop: over tree levels, each made from the one above (nothing read back)
        var first = Int32((1 << level) - 1)
        var count = 1 << level
        var slices = (tree_level_rows(n, level) + TREE_SLICE - 1) // TREE_SLICE
        ctx.enqueue_function[tb_extent_part_kernel](
            drows.unsafe_ptr(), ids.unsafe_ptr(), dints.unsafe_ptr(), part.unsafe_ptr(), wn, wd, wnodes, first,
            Int32(count), Int32(slices), grid_dim=_grid(count * slices * d), block_dim=TREE_TPB)
        ctx.enqueue_function[tb_extent_fold_kernel](
            part.unsafe_ptr(), dnodef.unsafe_ptr(), wd, wnodes, first, Int32(count), Int32(slices), flags,
            grid_dim=_grid(count * d), block_dim=TREE_TPB)
        if level + 1 == levels:
            break
        ctx.enqueue_function[tb_wide_kernel](
            dnodef.unsafe_ptr(), wide.unsafe_ptr(), wd, wnodes, first, Int32(count), grid_dim=_grid(count),
            block_dim=TREE_TPB)
        ctx.enqueue_function[tb_key_kernel](
            drows.unsafe_ptr(), ids.unsafe_ptr(), pos.unsafe_ptr(), wide.unsafe_ptr(), keys.unsafe_ptr(),
            perm.unsafe_ptr(), wn, wd, grid_dim=_grid(n), block_dim=TREE_TPB)
        stable_radix_sort_pairs_u32(ctx, n, 32, keys, perm, temp_keys, temp_perm, counts, bsum)
        if count > 1:
            # the rows of one node together again, each node's in the order the sort above left them
            ctx.enqueue_function[tb_node_key_kernel](
                pos.unsafe_ptr(), perm.unsafe_ptr(), keys.unsafe_ptr(), wn, grid_dim=_grid(n), block_dim=TREE_TPB)
            stable_radix_sort_pairs_u32(ctx, n, key_bits_for(count - 1), keys, perm, temp_keys, temp_perm, counts,
                                        bsum)
        ctx.enqueue_function[tb_gather_kernel](
            ids.unsafe_ptr(), perm.unsafe_ptr(), moved.unsafe_ptr(), wn, grid_dim=_grid(n), block_dim=TREE_TPB)
        swap(ids, moved)
        ctx.enqueue_function[tb_children_kernel](
            dints.unsafe_ptr(), wn, wnodes, first, Int32(count), grid_dim=_grid(count), block_dim=TREE_TPB)
        ctx.enqueue_function[tb_descend_kernel](
            pos.unsafe_ptr(), dints.unsafe_ptr(), wn, first, grid_dim=_grid(n), block_dim=TREE_TPB)
    var placed = ctx.enqueue_create_buffer[DType.float32](n * d)
    ctx.enqueue_function[tb_place_kernel](
        drows.unsafe_ptr(), ids.unsafe_ptr(), placed.unsafe_ptr(), dints.unsafe_ptr(), wn, wd, grid_dim=_grid(n * d),
        block_dim=TREE_TPB)
    var dnorms = ctx.enqueue_create_buffer[DType.float32](n if euclid else 1)
    if euclid:
        enqueue_row_norms(ctx, dnorms, placed, n, d)
    var cell = tree_cell_of(metric)
    if euclid or (ball and t.form != TREE_FORM_SCAN):
        for level in range(levels):  # driver-loop: over tree levels (each node's radius and largest norm)
            var first = Int32((1 << level) - 1)
            var count = 1 << level
            var slices = (tree_level_rows(n, level) + TREE_SLICE - 1) // TREE_SLICE
            var launched = False
            comptime for CELL in [0, 112, 113, 114, 115, 116, 117, 119]:
                if cell == CELL:
                    ctx.enqueue_function[tb_reach_part_kernel[CELL]](
                        placed.unsafe_ptr(), dnorms.unsafe_ptr(), dnodef.unsafe_ptr(), dints.unsafe_ptr(),
                        part.unsafe_ptr(), wn, wd, wnodes, flags, Int32(t.form), Int32(metric), p, first,
                        Int32(count), Int32(slices), grid_dim=_grid(count * slices), block_dim=TREE_TPB)
                    launched = True
            if not launched:
                tree_no_cell(metric)
            ctx.enqueue_function[tb_reach_fold_kernel](
                part.unsafe_ptr(), dnodef.unsafe_ptr(), wd, wnodes, first, Int32(count), Int32(slices),
                grid_dim=_grid(count), block_dim=TREE_TPB)
    var dlogw = ctx.enqueue_create_buffer[DType.float32](n if weighted else 1)
    var dweights = ctx.enqueue_create_buffer[DType.float32](n if weighted else 1)
    if weighted:
        ctx.enqueue_copy(dst_buf=dweights, src_ptr=weights.unsafe_ptr())
        ctx.enqueue_function[tb_logw_kernel](
            dweights.unsafe_ptr(), dints.unsafe_ptr(), dlogw.unsafe_ptr(), wn, grid_dim=_grid(n), block_dim=TREE_TPB)
    else:
        enqueue_fill(ctx, dlogw, Float32(0.0))
    # the tree's words to the host, once: the state keeps them
    t.rows = List[Float32](length=n * d, fill=Float32(0.0))
    t.norms = List[Float32](length=n if euclid else 1, fill=Float32(0.0))
    t.nodef = List[Float32](length=tree_nodef_len(nodes, d, ball), fill=Float32(0.0))
    t.ints = List[Int32](length=tree_ints_len(n, nodes), fill=Int32(0))
    t.logw = List[Float32](length=n if weighted else 1, fill=Float32(0.0))
    ctx.enqueue_copy(dst_ptr=t.rows.unsafe_ptr(), src_buf=placed)
    if euclid:
        ctx.enqueue_copy(dst_ptr=t.norms.unsafe_ptr(), src_buf=dnorms)
    ctx.enqueue_copy(dst_ptr=t.nodef.unsafe_ptr(), src_buf=dnodef)
    ctx.enqueue_copy(dst_ptr=t.ints.unsafe_ptr(), src_buf=dints)
    ctx.enqueue_copy(dst_ptr=t.logw.unsafe_ptr(), src_buf=dlogw)
    ctx.synchronize()
    _ = len(rows) + len(weights)  # read by the uploads through their addresses
    _ = drows^  # read by the launches through their addresses: named after the synchronize
    _ = dints^
    _ = dnodef^
    _ = ids^
    _ = moved^
    _ = pos^
    _ = keys^
    _ = perm^
    _ = temp_keys^
    _ = temp_perm^
    _ = wide^
    _ = counts^
    _ = bsum^
    _ = part^
    _ = placed^
    _ = dnorms^
    _ = dlogw^
    _ = dweights^
    t.weighted = weighted
    t.built_on = TREE_RAN_DEVICE
    return t^


# ---------------------------------------------------------------- the queries


struct TreeOnDevice(Movable):
    """A tree's words on the device for one query call."""
    var rows: DeviceBuffer[DType.float32]
    var norms: DeviceBuffer[DType.float32]
    var nodef: DeviceBuffer[DType.float32]
    var logw: DeviceBuffer[DType.float32]
    var ints: DeviceBuffer[DType.int32]
    var queries: DeviceBuffer[DType.float32]

    def __init__(out self, mut ctx: DeviceContext, t: SpaceTree, q: List[Float32]) raises:
        self.rows = ctx.enqueue_create_buffer[DType.float32](len(t.rows))
        self.norms = ctx.enqueue_create_buffer[DType.float32](len(t.norms))
        self.nodef = ctx.enqueue_create_buffer[DType.float32](len(t.nodef))
        self.logw = ctx.enqueue_create_buffer[DType.float32](len(t.logw))
        self.ints = ctx.enqueue_create_buffer[DType.int32](len(t.ints))
        self.queries = ctx.enqueue_create_buffer[DType.float32](len(q))
        ctx.enqueue_copy(dst_buf=self.rows, src_ptr=t.rows.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=self.norms, src_ptr=t.norms.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=self.nodef, src_ptr=t.nodef.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=self.logw, src_ptr=t.logw.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=self.ints, src_ptr=t.ints.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=self.queries, src_ptr=q.unsafe_ptr())


@always_inline
def _tree_flags(t: SpaceTree, scan: Bool) -> Int:
    return (_FLAG_BALL if t.ball else 0) | (_FLAG_SCAN if scan else 0)


def space_tree_knn_device(t: SpaceTree, scan: Bool, q: List[Float32], nq: Int, k: Int, mut dist: List[Float32],
                          mut ids: List[Int64]) raises -> Int:
    """`space_tree_knn` on the device: one launch, a thread a query. `q` holds nq >= 1 rows. Answers
    TREE_RAN_DEVICE."""
    var ctx = process_ctx[NCA_DEVCTX_SLOT]()
    var dev = TreeOnDevice(ctx, t, q)
    var euclid = t.form == TREE_FORM_L2
    var qnorms = ctx.enqueue_create_buffer[DType.float32](nq if euclid else 1)
    if euclid:
        enqueue_row_norms(ctx, qnorms, dev.queries, nq, t.d)
    var keys = ctx.enqueue_create_buffer[DType.uint64](nq * k)
    var ddist = ctx.enqueue_create_buffer[DType.float32](nq * k)
    var dids = ctx.enqueue_create_buffer[DType.int64](nq * k)
    var cell = tree_cell_of(t.metric)
    var launched = False
    comptime for CELL in [0, 112, 113, 114, 115, 116, 117, 119]:
        if cell == CELL:
            ctx.enqueue_function[tree_knn_kernel[CELL]](
                dev.rows.unsafe_ptr(), dev.norms.unsafe_ptr(), dev.nodef.unsafe_ptr(), dev.ints.unsafe_ptr(),
                dev.queries.unsafe_ptr(), qnorms.unsafe_ptr(), keys.unsafe_ptr(), ddist.unsafe_ptr(),
                dids.unsafe_ptr(), Int32(t.n), Int32(t.d), Int32(t.nodes), Int32(_tree_flags(t, scan)), Int32(t.form),
                Int32(t.metric), t.p, Int32(nq), Int32(k), grid_dim=_grid(nq), block_dim=TREE_TPB)
            launched = True
    if not launched:
        tree_no_cell(t.metric)
    ctx.enqueue_copy(dst_ptr=dist.unsafe_ptr(), src_buf=ddist)
    ctx.enqueue_copy(dst_ptr=ids.unsafe_ptr(), src_buf=dids)
    ctx.synchronize()
    _ = len(q) + len(t.rows) + len(t.norms) + len(t.nodef) + len(t.logw) + len(t.ints)  # read by the uploads
    _ = qnorms^  # read by the launch through their addresses: named after the synchronize
    _ = keys^
    _ = ddist^
    _ = dids^
    _ = dev^
    return TREE_RAN_DEVICE


def _radius_launch(mut ctx: DeviceContext, mut dev: TreeOnDevice, t: SpaceTree, mut radii: DeviceBuffer[DType.float32],
                   mut counts: DeviceBuffer[DType.int32], mut starts: DeviceBuffer[DType.int32],
                   mut hits: DeviceBuffer[DType.uint64], flags: Int, nq: Int, units: Int, mode: Int) raises:
    """One pass of the radius walk (`tree_radius_kernel`), enqueued."""
    var cell = tree_cell_of(t.metric)
    var launched = False
    comptime for CELL in [0, 112, 113, 114, 115, 116, 117, 119]:
        if cell == CELL:
            ctx.enqueue_function[tree_radius_kernel[CELL]](
                dev.rows.unsafe_ptr(), dev.nodef.unsafe_ptr(), dev.ints.unsafe_ptr(), dev.queries.unsafe_ptr(),
                radii.unsafe_ptr(), counts.unsafe_ptr(), starts.unsafe_ptr(), hits.unsafe_ptr(), Int32(t.n),
                Int32(t.d), Int32(t.nodes), Int32(flags), Int32(t.form), Int32(t.metric), t.p, Int32(nq),
                Int32(units), Int32(mode), grid_dim=_grid(units), block_dim=TREE_TPB)
            launched = True
    if not launched:
        tree_no_cell(t.metric)


def space_tree_radius_device(t: SpaceTree, scan: Bool, q: List[Float32], nq: Int, r: List[Float32], mode: Int,
                             want_rows: Bool, want_distance: Bool, by_distance: Bool, mut counts: List[Int64],
                             mut starts: List[Int32], mut ids: List[Int64], mut dist: List[Float32]) raises -> Int:
    """`space_tree_radius` on the device: the count pass, the total (two integer folds; the one word read between
    launches), the exclusive scan (the radius search's own: neighbors/impl/ball_cover/scan.mojo), the fill pass into
    each query's own run, sorted by its thread, and the answer's words. `q` holds nq >= 1 rows. Answers
    TREE_RAN_DEVICE."""
    var ctx = process_ctx[NCA_DEVCTX_SLOT]()
    var dev = TreeOnDevice(ctx, t, q)
    var radii = ctx.enqueue_create_buffer[DType.float32](len(r))
    ctx.enqueue_copy(dst_buf=radii, src_ptr=r.unsafe_ptr())
    var dcounts = ctx.enqueue_create_buffer[DType.int32](nq)
    var dstarts = ctx.enqueue_create_buffer[DType.int32](nq + 1)
    var unused = ctx.enqueue_create_buffer[DType.uint64](1)
    var flags = _tree_flags(t, scan)
    _radius_launch(ctx, dev, t, radii, dcounts, dstarts, unused, flags, nq, nq, mode)
    if not want_rows:
        var wide = ctx.enqueue_create_buffer[DType.int64](nq)
        ctx.enqueue_function[tree_widen_kernel](
            dcounts.unsafe_ptr(), wide.unsafe_ptr(), Int32(nq), grid_dim=_grid(nq), block_dim=TREE_TPB)
        counts = List[Int64](length=nq, fill=Int64(0))
        ctx.enqueue_copy(dst_ptr=counts.unsafe_ptr(), src_buf=wide)
        ctx.synchronize()
        _ = len(q) + len(r) + len(t.rows) + len(t.norms) + len(t.nodef) + len(t.logw) + len(t.ints)
        _ = wide^
        _ = radii^
        _ = dcounts^
        _ = dstarts^
        _ = unused^
        _ = dev^
        return TREE_RAN_DEVICE
    var per = (nq + TREE_SLICE - 1) // TREE_SLICE
    var parts = ctx.enqueue_create_buffer[DType.int64](per)
    var dtotal = ctx.enqueue_create_buffer[DType.int64](1)
    ctx.enqueue_function[tree_sum_part_kernel](
        dcounts.unsafe_ptr(), parts.unsafe_ptr(), Int32(nq), Int32(1), Int32(per), grid_dim=_grid(per),
        block_dim=TREE_TPB)
    ctx.enqueue_function[tree_sum_fold_kernel](
        parts.unsafe_ptr(), dtotal.unsafe_ptr(), Int32(1), Int32(per), grid_dim=1, block_dim=TREE_TPB)
    var word = List[Int64](length=1, fill=Int64(0))
    ctx.enqueue_copy(dst_ptr=word.unsafe_ptr(), src_buf=dtotal)
    ctx.synchronize()  # the one count read between launches: it sizes the fill pass
    var total = Int(word[0])
    if total > 2147483647:
        tree_rows_refusal()
    rbc_exclusive_scan_launch(ctx, dstarts, dcounts, nq)
    var dhits = ctx.enqueue_create_buffer[DType.uint64](max(total, 1))
    var fill = flags | _FLAG_FILL | (_FLAG_DISTANCE if want_distance else 0) | (_FLAG_BY_DISTANCE if by_distance else 0)
    _radius_launch(ctx, dev, t, radii, dcounts, dstarts, dhits, fill, nq, nq, mode)
    var dids = ctx.enqueue_create_buffer[DType.int64](max(total, 1))
    var ddist = ctx.enqueue_create_buffer[DType.float32](max(total, 1) if want_distance else 1)
    if total > 0:
        ctx.enqueue_function[tree_hits_kernel](
            dhits.unsafe_ptr(), dids.unsafe_ptr(), ddist.unsafe_ptr(), Int32(total), Int32(fill),
            grid_dim=_grid(total), block_dim=TREE_TPB)
    starts = List[Int32](length=nq + 1, fill=Int32(0))
    ids = List[Int64](length=max(total, 1), fill=Int64(0))
    dist = List[Float32](length=max(total, 1) if want_distance else 1, fill=Float32(0.0))
    ctx.enqueue_copy(dst_ptr=starts.unsafe_ptr(), src_buf=dstarts)
    if total > 0:
        ctx.enqueue_copy(dst_ptr=ids.unsafe_ptr(), src_buf=dids)
        if want_distance:
            ctx.enqueue_copy(dst_ptr=dist.unsafe_ptr(), src_buf=ddist)
    ctx.synchronize()
    _ = len(q) + len(r) + len(t.rows) + len(t.norms) + len(t.nodef) + len(t.logw) + len(t.ints)  # read by the uploads
    _ = radii^  # read by the launches through their addresses: named after the synchronize
    _ = dcounts^
    _ = dstarts^
    _ = unused^
    _ = parts^
    _ = dtotal^
    _ = dhits^
    _ = dids^
    _ = ddist^
    _ = dev^
    return TREE_RAN_DEVICE


def space_tree_pairs_device(t: SpaceTree, scan: Bool, q: List[Float32], nq: Int, r: List[Float32],
                            mut totals: List[Int64]) raises -> Int:
    """`space_tree_pairs` on the device: one count launch, a thread a (query, radius), and each radius' counts summed
    by two integer folds. `q` holds nq >= 1 rows and `r` at least one radius. Answers TREE_RAN_DEVICE."""
    var m = len(r)
    var units = m * nq
    var ctx = process_ctx[NCA_DEVCTX_SLOT]()
    var dev = TreeOnDevice(ctx, t, q)
    var radii = ctx.enqueue_create_buffer[DType.float32](m)
    ctx.enqueue_copy(dst_buf=radii, src_ptr=r.unsafe_ptr())
    var dcounts = ctx.enqueue_create_buffer[DType.int32](units)
    var dstarts = ctx.enqueue_create_buffer[DType.int32](1)
    var unused = ctx.enqueue_create_buffer[DType.uint64](1)
    _radius_launch(ctx, dev, t, radii, dcounts, dstarts, unused, _tree_flags(t, scan), nq, units, TREE_R_BLOCK)
    var per = (nq + TREE_SLICE - 1) // TREE_SLICE
    var parts = ctx.enqueue_create_buffer[DType.int64](m * per)
    var dtotals = ctx.enqueue_create_buffer[DType.int64](m)
    ctx.enqueue_function[tree_sum_part_kernel](
        dcounts.unsafe_ptr(), parts.unsafe_ptr(), Int32(nq), Int32(m), Int32(per), grid_dim=_grid(m * per),
        block_dim=TREE_TPB)
    ctx.enqueue_function[tree_sum_fold_kernel](
        parts.unsafe_ptr(), dtotals.unsafe_ptr(), Int32(m), Int32(per), grid_dim=_grid(m), block_dim=TREE_TPB)
    totals = List[Int64](length=m, fill=Int64(0))
    ctx.enqueue_copy(dst_ptr=totals.unsafe_ptr(), src_buf=dtotals)
    ctx.synchronize()
    _ = len(q) + len(r) + len(t.rows) + len(t.norms) + len(t.nodef) + len(t.logw) + len(t.ints)  # read by the uploads
    _ = radii^  # read by the launches through their addresses: named after the synchronize
    _ = dcounts^
    _ = dstarts^
    _ = unused^
    _ = parts^
    _ = dtotals^
    _ = dev^
    return TREE_RAN_DEVICE


def space_tree_density_device(t: SpaceTree, scan: Bool, q: List[Float32], nq: Int, h: Float32, kernel: Int,
                              atol: Float64, rtol: Float64, return_log: Bool, mut dst: List[Float32]) raises -> Int:
    """`space_tree_density` on the device: one launch, a thread a query. `q` holds nq >= 1 rows. Answers
    TREE_RAN_DEVICE."""
    var norm = Float32(0.0)
    var absolute = tree_density_cut(t, kernel, h, atol, norm)
    var ctx = process_ctx[NCA_DEVCTX_SLOT]()
    var dev = TreeOnDevice(ctx, t, q)
    var ddst = ctx.enqueue_create_buffer[DType.float32](nq)
    var flags = _tree_flags(t, scan) | (_FLAG_WEIGHTED if t.weighted else 0) | (_FLAG_LOG if return_log else 0)
    var cell = tree_cell_of(t.metric)
    var launched = False
    comptime for CELL in [0, 112, 113, 114, 115, 116, 117, 119]:
        if cell == CELL:
            ctx.enqueue_function[tree_density_kernel[CELL]](
                dev.rows.unsafe_ptr(), dev.nodef.unsafe_ptr(), dev.ints.unsafe_ptr(), dev.logw.unsafe_ptr(),
                dev.queries.unsafe_ptr(), ddst.unsafe_ptr(), Int32(t.n), Int32(t.d), Int32(t.nodes), Int32(flags),
                Int32(t.form), Int32(t.metric), t.p, Int32(nq), h, Int32(kernel), absolute, Float32(rtol), norm,
                grid_dim=_grid(nq), block_dim=TREE_TPB)
            launched = True
    if not launched:
        tree_no_cell(t.metric)
    ctx.enqueue_copy(dst_ptr=dst.unsafe_ptr(), src_buf=ddst)
    ctx.synchronize()
    _ = len(q) + len(t.rows) + len(t.norms) + len(t.nodef) + len(t.logw) + len(t.ints)  # read by the uploads
    _ = ddst^  # read by the launch through its address: named after the synchronize
    _ = dev^
    return TREE_RAN_DEVICE
