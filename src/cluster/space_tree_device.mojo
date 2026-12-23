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
them: idx_array, a saved model).

THE TREE'S WORDS STAY ON THE DEVICE (audit w748a; TREE_STORE below): the build writes the rows, the norms, the nodes'
words and the weights' logarithms into slots that are kept with the tree, and puts the int32 words there once. A
loaded model is built again from its saved rows, so it makes its slots the same way, once.

A QUERY uploads the query's rows only, launches one kernel on the tree's slots (two passes and a scan between them
for query_radius: the radius search's form; for a pair count one walk a query for all the radii, two integer folds
and a launch for the totals) and brings back the answer. Nothing of a query runs on the host: no loop over rows,
queries or a downloaded buffer. The one word read between launches is query_radius' total, which sizes the fill pass.

THE SCAN ROUTE'S k NEAREST AND THE EXACT KERNEL DENSITY ARE THE BRUTE-FORCE DEVICE ROUTES THEMSELVES
(`space_tree_scan_knn_device`, `space_tree_scan_density_device`; cluster/space_tree_cells.mojo THE ROUTE, KERNEL
DENSITY): the neighbours' exact search through its seam and KernelDensity's score kernels, over the rows in the
caller's order (one more slot, made at the first such query and kept).

WHAT A THREAD HOLDS: registers only (cluster/space_tree_cells.mojo THE WALKS HOLD NO STACK AND NO LIST): no frame
array, no device workspace, on any vendor.

A kernel argument is a buffer's own pointer; offsets are words added inside the kernel (Metal). The metric is a
compile-time CELL of each walk kernel, chosen once per launch (AGENTS.md part 6). The family's process context
(cluster/nca_device.mojo NCA_DEVCTX_SLOT)."""
from std.memory import bitcast
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from cluster.nca_device import NCA_DEVCTX_SLOT
from cluster.space_tree import (
    SpaceTree, TREE_RAN_DEVICE, space_tree_shape, tree_cells_checked, tree_density_cut, tree_log_total,
    tree_log_weight, tree_no_cell, tree_radii_order, tree_rows_refusal, tree_unit_radius, tree_weight_total,
)
from cluster.space_tree_cells import (
    TFP, TIP, TKP, TreeDims, TREE_FORM_L2, TREE_FORM_SCAN, space_tree_boolean, tree_at_centre, tree_at_heavy,
    tree_at_high, tree_at_radius, tree_at_start, tree_at_stop, tree_cell_of, tree_centre_value, tree_density,
    tree_density_exact, tree_hit_distance, tree_hit_row, tree_ints_len, tree_key_distance, tree_knn_walk,
    tree_level_rows, tree_nodef_len, tree_pairs_walk, tree_radius_walk, tree_reach_cell, tree_twiddle,
)
from core.device_store import DeviceStore
from core.device_zero import enqueue_fill
from core.host_predict_threads import host_list_ptr, host_list_ptr_u32
from core.identity_trace import IdentityTrace
from core.neural_context import neural_device_plan, process_ctx
from core.row_norms import enqueue_row_norms
from core.shared_slot import SharedSlot
from core.stable_radix_sort import (
    key_bits_for, stable_radix_bsum_len, stable_radix_counts_len, stable_radix_sort_pairs_u32,
)
from kde.impl.neighbors.kernel_density import kde_score_samples_device
from neighbors.impl.ball_cover.scan import rbc_exclusive_scan_launch
from neighbors.metric_space import MetricSpace, metric_space_overflow
from neighbors.metric_space_device import metric_space_device
from neighbors.seam_knn import seam_knn_search_slot_queries_metric

#: THE TREES' DEVICE WORDS (audit w748a, 2026-12-23): a tree built on a device keeps its words there, in slots of
#: this store (core/device_store.mojo: device buffers named by an id; the family's own store, beside the family's
#: own context, NCA_DEVCTX_SLOT). The build makes the slots and writes them; every query launches on their pointers
#: with no upload of the tree; the state that holds the tree frees them (`space_tree_release_device`). A tree's
#: slots are `SpaceTree.resident`, in the order of TREE_SLOT_*. A second slot kind is the rows in the CALLER's
#: order (`space_tree_index_device`), which only the scan route's brute-force search and the exact density read:
#: made at the first such query and kept. STATE: this one process-wide table (its name per numeric mode, as every
#: family's store); a second binary compiling this file meets the same table by its name.
comptime TREE_STORE = SharedSlot[DeviceStore, ("MojolearnSpaceTreeStoreIdenticalV1"
                                               if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
                                               else "MojolearnSpaceTreeStoreFastV1"), 3]
comptime TREE_SLOT_ROWS = 0
comptime TREE_SLOT_NORMS = 1
comptime TREE_SLOT_NODEF = 2
comptime TREE_SLOT_LOGW = 3
comptime TREE_SLOT_INTS = 4
comptime TREE_SLOTS = 5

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
                                  metric: Int32, p: Float32, nq: Int32, mode: Int32):
    """Unit query: its rows within its radius (cluster/space_tree_cells.mojo `tree_radius_walk`): the count pass
    writes its count, the fill pass its sorted keys into its own run of `hits`."""
    var u = _tid()
    if u < Int(nq):
        var t = _dims(n, d, nodes, flags, form, metric, p)
        var fill = (Int(flags) & _FLAG_FILL) != 0
        var at = Int(starts.unsafe_load(u)) if fill else 0
        var count = tree_radius_walk[CELL](rows, nodef, ints, q, u, t, tree_unit_radius(radii, Int(mode), u), fill,
                                           (Int(flags) & _FLAG_DISTANCE) != 0, (Int(flags) & _FLAG_BY_DISTANCE) != 0,
                                           hits, at)
        if not fill:
            counts.unsafe_store(u, Int32(count))


def tree_pairs_kernel[CELL: Int](rows: TFP, nodef: TFP, ints: TIP, q: TFP, bounds: TFP, firsts: TIP, n: Int32,
                                 d: Int32, nodes: Int32, flags: Int32, form: Int32, metric: Int32, p: Float32,
                                 nq: Int32, m: Int32):
    """Unit query: its one walk for all m radii of a pair count (cluster/space_tree_cells.mojo `tree_pairs_walk`),
    into its own m words `firsts[s * nq + query]`."""
    var i = _tid()
    if i < Int(nq):
        var t = _dims(n, d, nodes, flags, form, metric, p)
        tree_pairs_walk[CELL](rows, nodef, ints, q, i, t, bounds, Int(m), firsts, i, Int(nq))


def tree_pairs_total_kernel(sums: _LP, rank: TIP, totals: _LP, m: Int32):
    """Unit radius j of the caller's: the pairs within it, the rows first held by the radii up to its place
    `rank[j]` among the ascending radii (`sums[s]`: the rows first held by radius s, over every query)."""
    var j = _tid()
    if j < Int(m):
        var total = Int64(0)
        for s in range(Int(rank.unsafe_load(j)) + 1):  # small-loop(the caller's radii up to this one)
            total += sums.unsafe_load(s)
        totals.unsafe_store(j, total)


def tree_widen_rows_kernel(found: _UP, wide: _LP, n: Int32):
    """Unit word of the brute-force search's answer: its uint32 row number as the answer's int64."""
    var e = _tid()
    if e < Int(n):
        wide.unsafe_store(e, Int64(found.unsafe_load(e)))


def tree_density_exact_kernel(dst: TFP, nq: Int32, log_total: Float32, flags: Int32):
    """Unit query: KernelDensity's score in place as the tree's density (cluster/space_tree_cells.mojo
    `tree_density_exact`)."""
    var i = _tid()
    if i < Int(nq):
        dst.unsafe_store(i, tree_density_exact(dst.unsafe_load(i), log_total, (Int(flags) & _FLAG_LOG) != 0))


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


def space_tree_release_device(mut t: SpaceTree) raises:
    """A device-built tree's slots freed (TREE_STORE): called by whoever holds the tree when it drops or replaces it
    (cluster/clext_trees.mojo `tree_release`). Once per tree; a tree with no slots costs one compare."""
    if len(t.resident) == 0:
        return
    var ctx = process_ctx[NCA_DEVCTX_SLOT]()
    var store = TREE_STORE.get_or_create_ptr()
    var held = List[Int]()
    swap(held, t.resident)
    for s in range(len(held)):  # small-loop(the tree's slots: TREE_SLOTS)
        store[].free(ctx, held[s])


@always_inline
def _tree_device_now() raises -> Int:
    """The device the family's context of the calling thread runs on (core/neural_context.mojo `process_ctx`: the
    device plan's root, device 0 without one; neighbors/resident_index.mojo `_device_of`)."""
    var root = neural_device_plan().root
    return root if root > 0 else 0


def space_tree_resident_here(mut t: SpaceTree) raises -> Bool:
    """A device-built tree's words on the device the calling thread is bound to. A caller that built the tree under
    one device and queries it under another (a multi-device driver) gets the slots put again from the words the
    state keeps, on this device, once per change (the neighbours' resident index does the same); True then, so the
    caller drops what else it keeps on the old device. Every other query call pays one read of the thread's device
    plan and one compare."""
    if len(t.resident) == 0:
        return False
    var now = _tree_device_now()
    if t.resident_device == now:
        return False
    space_tree_release_device(t)
    var ctx = process_ctx[NCA_DEVCTX_SLOT]()
    var store = TREE_STORE.get_or_create_ptr()
    var slots = List[Int](capacity=TREE_SLOTS)
    slots.append(store[].put(ctx, Int(t.rows.unsafe_ptr()), len(t.rows)))
    slots.append(store[].put(ctx, Int(t.norms.unsafe_ptr()), len(t.norms)))
    slots.append(store[].put(ctx, Int(t.nodef.unsafe_ptr()), len(t.nodef)))
    slots.append(store[].put(ctx, Int(t.logw.unsafe_ptr()), len(t.logw)))
    slots.append(store[].put(ctx, Int(t.ints.unsafe_ptr()), len(t.ints)))
    _ = len(t.rows) + len(t.norms) + len(t.nodef) + len(t.logw) + len(t.ints)  # read by the uploads
    swap(t.resident, slots)
    t.resident_device = now
    return True


def space_tree_index_device(mut id: Int, rows: List[Float32]) raises:
    """The slot of the tree's rows in the CALLER's order (and in the metric's space), which the scan route's
    brute-force search and the exact density read: put once, at the first such query (`id` below zero), and kept
    with the tree (`space_tree_index_release_device` frees it)."""
    if id >= 0:
        return
    var ctx = process_ctx[NCA_DEVCTX_SLOT]()
    id = TREE_STORE.get_or_create_ptr()[].put(ctx, Int(rows.unsafe_ptr()), len(rows))
    _ = len(rows)  # read by the upload through its address


def space_tree_index_release_device(mut id: Int) raises:
    """`space_tree_index_device`'s slot freed; -1 after."""
    if id < 0:
        return
    var ctx = process_ctx[NCA_DEVCTX_SLOT]()
    var held = id
    id = -1
    TREE_STORE.get_or_create_ptr()[].free(ctx, held)


def _tree_slots_free(ctx: DeviceContext, held: List[Int]):
    """The slots a build that did not finish had made, freed; a slot that cannot be freed is left (the build's own
    error is the one raised)."""
    for s in range(len(held)):  # small-loop(the tree's slots made so far)
        try:
            TREE_STORE.get_or_create_ptr()[].free(ctx, held[s])
        except error:
            pass


def space_tree_build_device(rows: List[Float32], n: Int, d: Int, ball: Bool, leaf_size: Int, metric: Int, p: Float32,
                            weights: List[Float32]) raises -> SpaceTree:
    """`space_tree_build` on the device (module note, THE BUILD): the same tree, word for word. `rows` are the caller's
    rows as given (a boolean metric's are made truth values here, on the device). The tree's words STAY on the
    device, in slots of TREE_STORE the build's launches write (`SpaceTree.resident`; the rows, the norms, the nodes'
    words and the weights' logarithms are written where they stay, the int32 words are put once after the build):
    every later query reads them there. Answers a tree built on TREE_RAN_DEVICE; whoever holds it frees its slots
    (`space_tree_release_device`)."""
    var ctx = process_ctx[NCA_DEVCTX_SLOT]()
    var store = TREE_STORE.get_or_create_ptr()
    var shape = space_tree_shape(n, d, ball, leaf_size, metric, p)
    var euclid = shape.form == TREE_FORM_L2
    var here = _tree_device_now()
    var slots = List[Int](capacity=TREE_SLOTS)
    try:
        slots.append(store[].create(ctx, n * d))
        slots.append(store[].create(ctx, n if euclid else 1))
        slots.append(store[].create(ctx, tree_nodef_len(shape.nodes, d, ball)))
        slots.append(store[].create(ctx, n if len(weights) > 0 else 1))
        var placed = store[]._held(slots[TREE_SLOT_ROWS], n * d)
        var dnorms = store[]._held(slots[TREE_SLOT_NORMS], 1)
        var dnodef = store[]._held(slots[TREE_SLOT_NODEF], tree_nodef_len(shape.nodes, d, ball))
        var dlogw = store[]._held(slots[TREE_SLOT_LOGW], 1)
        var t = _tree_build_launches(ctx, rows, n, d, ball, leaf_size, metric, p, weights, placed, dnorms, dnodef,
                                     dlogw)
        slots.append(store[].put(ctx, Int(t.ints.unsafe_ptr()), len(t.ints)))
        t.resident_device = here
        swap(t.resident, slots)
        return t^
    except error:
        _tree_slots_free(ctx, slots)
        raise error^


def _tree_build_launches(ctx: DeviceContext, rows: List[Float32], n: Int, d: Int, ball: Bool, leaf_size: Int,
                         metric: Int, p: Float32, weights: List[Float32], mut placed: DeviceBuffer[DType.float32],
                         mut dnorms: DeviceBuffer[DType.float32], mut dnodef: DeviceBuffer[DType.float32],
                         mut dlogw: DeviceBuffer[DType.float32]) raises -> SpaceTree:
    """The launches of `space_tree_build_device` into the tree's own slots (`placed` the rows in the tree's order,
    `dnorms`, `dnodef`, `dlogw`: the caller's, which stay on the device), and the tree's words brought to the host
    once (the state keeps them: idx_array, a saved model)."""
    tree_cells_checked()
    var t = space_tree_shape(n, d, ball, leaf_size, metric, p)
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
    ctx.enqueue_function[tb_place_kernel](
        drows.unsafe_ptr(), ids.unsafe_ptr(), placed.unsafe_ptr(), dints.unsafe_ptr(), wn, wd, grid_dim=_grid(n * d),
        block_dim=TREE_TPB)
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
    _ = dweights^
    _ = len(placed) + len(dnorms) + len(dnodef) + len(dlogw)  # the caller's slots, named after the synchronize
    t.weighted = weighted
    t.built_on = TREE_RAN_DEVICE
    return t^


# ---------------------------------------------------------------- the queries


def tree_resident_checked(t: SpaceTree) raises:
    """A device query reads the tree's words where its build left them (TREE_STORE): a tree with no slots was not
    built on this device, and is refused in words rather than uploaded behind the caller's back. One compare."""
    if len(t.resident) != TREE_SLOTS:
        raise Error("member ABI: a tree queried on the device was not built there (it holds no device words): build "
            + "it with space_tree_build_device")


@always_inline
def _tree_ints(t: SpaceTree) raises -> TIP:
    """The pointer of the tree's int32 words in their slot (a slot holds 4-byte words: core/device_store.mojo), for
    a launch's argument."""
    return TIP(unsafe_from_address=Int(TREE_STORE.get_or_create_ptr()[].ptr(t.resident[TREE_SLOT_INTS],
                                                                             len(t.ints))))


def _queries_up(ctx: DeviceContext, q: List[Float32]) raises -> DeviceBuffer[DType.float32]:
    """The query's rows on the device: the one upload of a query call (the tree's words are there already)."""
    var dq = ctx.enqueue_create_buffer[DType.float32](len(q))
    ctx.enqueue_copy(dst_buf=dq, src_ptr=q.unsafe_ptr())
    return dq^


@always_inline
def _tree_flags(t: SpaceTree, scan: Bool) -> Int:
    return (_FLAG_BALL if t.ball else 0) | (_FLAG_SCAN if scan else 0)


def space_tree_knn_device(t: SpaceTree, scan: Bool, q: List[Float32], nq: Int, k: Int, mut dist: List[Float32],
                          mut ids: List[Int64]) raises -> Int:
    """`space_tree_knn` on the device: one launch, a thread a query, on the tree's words where the build left them.
    `q` holds nq >= 1 rows. Answers TREE_RAN_DEVICE."""
    tree_resident_checked(t)
    var ctx = process_ctx[NCA_DEVCTX_SLOT]()
    var store = TREE_STORE.get_or_create_ptr()
    var rows = store[].ptr(t.resident[TREE_SLOT_ROWS], t.n * t.d)
    var norms = store[].ptr(t.resident[TREE_SLOT_NORMS], 1)
    var nodef = store[].ptr(t.resident[TREE_SLOT_NODEF], len(t.nodef))
    var ints = _tree_ints(t)
    var dq = _queries_up(ctx, q)
    var euclid = t.form == TREE_FORM_L2
    var qnorms = ctx.enqueue_create_buffer[DType.float32](nq if euclid else 1)
    if euclid:
        enqueue_row_norms(ctx, qnorms, dq, nq, t.d)
    var keys = ctx.enqueue_create_buffer[DType.uint64](nq * k)
    var ddist = ctx.enqueue_create_buffer[DType.float32](nq * k)
    var dids = ctx.enqueue_create_buffer[DType.int64](nq * k)
    var cell = tree_cell_of(t.metric)
    var launched = False
    comptime for CELL in [0, 112, 113, 114, 115, 116, 117, 119]:
        if cell == CELL:
            ctx.enqueue_function[tree_knn_kernel[CELL]](
                rows, norms, nodef, ints, dq.unsafe_ptr(), qnorms.unsafe_ptr(), keys.unsafe_ptr(), ddist.unsafe_ptr(),
                dids.unsafe_ptr(), Int32(t.n), Int32(t.d), Int32(t.nodes), Int32(_tree_flags(t, scan)), Int32(t.form),
                Int32(t.metric), t.p, Int32(nq), Int32(k), grid_dim=_grid(nq), block_dim=TREE_TPB)
            launched = True
    if not launched:
        tree_no_cell(t.metric)
    ctx.enqueue_copy(dst_ptr=dist.unsafe_ptr(), src_buf=ddist)
    ctx.enqueue_copy(dst_ptr=ids.unsafe_ptr(), src_buf=dids)
    ctx.synchronize()
    _ = len(q)  # read by the upload through its address
    _ = dq^  # read by the launch through their addresses: named after the synchronize
    _ = qnorms^
    _ = keys^
    _ = ddist^
    _ = dids^
    return TREE_RAN_DEVICE


def space_tree_scan_knn_device(index_id: Int, n: Int, d: Int, metric: Int, p: Float32, q: List[Float32], nq: Int,
                               k: Int, mut dist: List[Float32], mut ids: List[Int64]) raises -> Int:
    """`space_tree_scan_knn` on the device (audit w748a; cluster/space_tree_cells.mojo THE ROUTE): the neighbours'
    own exact device search, the whole of it (neighbors/seam_knn.mojo `seam_knn_search_slot_queries_metric`: its
    tiles and its selectors), over the slot `index_id` of the tree's rows in the caller's order
    (`space_tree_index_device`) and the uploaded queries. The search answers in host words, as it does for every
    family; its uint32 row numbers go back up once and a launch widens them into the answer's int64 (no host loop
    over them). `q` holds nq >= 1 rows, 1 <= k <= n. Answers TREE_RAN_DEVICE."""
    var ctx = process_ctx[NCA_DEVCTX_SLOT]()
    var index = TREE_STORE.get_or_create_ptr()[]._held(index_id, n * d)
    var dq = _queries_up(ctx, q)
    var count = nq * k
    var found = List[UInt32](length=count, fill=UInt32(0))
    _ = seam_knn_search_slot_queries_metric(
        ctx, index, n, dq, nq, d, k, host_list_ptr(dist), host_list_ptr_u32(found), metric, p)
    var dfound = ctx.enqueue_create_buffer[DType.uint32](count)
    ctx.enqueue_copy(dst_buf=dfound, src_ptr=found.unsafe_ptr())
    var dids = ctx.enqueue_create_buffer[DType.int64](count)
    ctx.enqueue_function[tree_widen_rows_kernel](
        dfound.unsafe_ptr(), dids.unsafe_ptr(), Int32(count), grid_dim=_grid(count), block_dim=TREE_TPB)
    ctx.enqueue_copy(dst_ptr=ids.unsafe_ptr(), src_buf=dids)
    ctx.synchronize()
    _ = len(q) + len(found)  # read and written through their addresses
    _ = index^  # read by the search through their addresses: named after the synchronize
    _ = dq^
    _ = dfound^
    _ = dids^
    return TREE_RAN_DEVICE


def _radius_launch(ctx: DeviceContext, t: SpaceTree, rows: TFP, nodef: TFP, ints: TIP,
                   mut dq: DeviceBuffer[DType.float32], mut radii: DeviceBuffer[DType.float32],
                   mut counts: DeviceBuffer[DType.int32], mut starts: DeviceBuffer[DType.int32],
                   mut hits: DeviceBuffer[DType.uint64], flags: Int, nq: Int, mode: Int) raises:
    """One pass of the radius walk (`tree_radius_kernel`), enqueued."""
    var cell = tree_cell_of(t.metric)
    var launched = False
    comptime for CELL in [0, 112, 113, 114, 115, 116, 117, 119]:
        if cell == CELL:
            ctx.enqueue_function[tree_radius_kernel[CELL]](
                rows, nodef, ints, dq.unsafe_ptr(), radii.unsafe_ptr(), counts.unsafe_ptr(), starts.unsafe_ptr(),
                hits.unsafe_ptr(), Int32(t.n), Int32(t.d), Int32(t.nodes), Int32(flags), Int32(t.form),
                Int32(t.metric), t.p, Int32(nq), Int32(mode), grid_dim=_grid(nq), block_dim=TREE_TPB)
            launched = True
    if not launched:
        tree_no_cell(t.metric)


def space_tree_radius_device(t: SpaceTree, scan: Bool, q: List[Float32], nq: Int, r: List[Float32], mode: Int,
                             want_rows: Bool, want_distance: Bool, by_distance: Bool, mut counts: List[Int64],
                             mut starts: List[Int32], mut ids: List[Int64], mut dist: List[Float32]) raises -> Int:
    """`space_tree_radius` on the device: the count pass, the total (two integer folds; the one word read between
    launches), the exclusive scan (the radius search's own: neighbors/impl/ball_cover/scan.mojo), the fill pass into
    each query's own run, sorted by its thread, and the answer's words; on the tree's words where the build left
    them. `q` holds nq >= 1 rows. Answers TREE_RAN_DEVICE."""
    tree_resident_checked(t)
    var ctx = process_ctx[NCA_DEVCTX_SLOT]()
    var store = TREE_STORE.get_or_create_ptr()
    var rows = store[].ptr(t.resident[TREE_SLOT_ROWS], t.n * t.d)
    var nodef = store[].ptr(t.resident[TREE_SLOT_NODEF], len(t.nodef))
    var ints = _tree_ints(t)
    var dq = _queries_up(ctx, q)
    var radii = ctx.enqueue_create_buffer[DType.float32](len(r))
    ctx.enqueue_copy(dst_buf=radii, src_ptr=r.unsafe_ptr())
    var dcounts = ctx.enqueue_create_buffer[DType.int32](nq)
    var dstarts = ctx.enqueue_create_buffer[DType.int32](nq + 1)
    var unused = ctx.enqueue_create_buffer[DType.uint64](1)
    var flags = _tree_flags(t, scan)
    _radius_launch(ctx, t, rows, nodef, ints, dq, radii, dcounts, dstarts, unused, flags, nq, mode)
    if not want_rows:
        var wide = ctx.enqueue_create_buffer[DType.int64](nq)
        ctx.enqueue_function[tree_widen_kernel](
            dcounts.unsafe_ptr(), wide.unsafe_ptr(), Int32(nq), grid_dim=_grid(nq), block_dim=TREE_TPB)
        counts = List[Int64](length=nq, fill=Int64(0))
        ctx.enqueue_copy(dst_ptr=counts.unsafe_ptr(), src_buf=wide)
        ctx.synchronize()
        _ = len(q) + len(r)  # read by the uploads through their addresses
        _ = wide^
        _ = radii^
        _ = dcounts^
        _ = dstarts^
        _ = unused^
        _ = dq^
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
    _radius_launch(ctx, t, rows, nodef, ints, dq, radii, dcounts, dstarts, dhits, fill, nq, mode)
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
    _ = len(q) + len(r)  # read by the uploads through their addresses
    _ = radii^  # read by the launches through their addresses: named after the synchronize
    _ = dcounts^
    _ = dstarts^
    _ = unused^
    _ = parts^
    _ = dtotal^
    _ = dhits^
    _ = dids^
    _ = ddist^
    _ = dq^
    return TREE_RAN_DEVICE


def space_tree_pairs_device(t: SpaceTree, scan: Bool, q: List[Float32], nq: Int, r: List[Float32],
                            mut totals: List[Int64]) raises -> Int:
    """`space_tree_pairs` on the device: ONE launch, a thread a query, walking once for all the radii (audit w748a:
    a thread a (query, radius) before), then the rows first held by each radius summed over the queries by two
    integer folds, and the pairs within each of the caller's radii by one more launch. The radii's order is the
    host's few words (`tree_radii_order`); nothing is read back between the launches. `q` holds nq >= 1 rows and
    `r` at least one radius. Answers TREE_RAN_DEVICE."""
    tree_resident_checked(t)
    var m = len(r)
    var bounds = List[Float32]()
    var rank = List[Int32]()
    tree_radii_order(t, r, bounds, rank)
    var ctx = process_ctx[NCA_DEVCTX_SLOT]()
    var store = TREE_STORE.get_or_create_ptr()
    var rows = store[].ptr(t.resident[TREE_SLOT_ROWS], t.n * t.d)
    var nodef = store[].ptr(t.resident[TREE_SLOT_NODEF], len(t.nodef))
    var ints = _tree_ints(t)
    var dq = _queries_up(ctx, q)
    var dbounds = ctx.enqueue_create_buffer[DType.float32](m)
    ctx.enqueue_copy(dst_buf=dbounds, src_ptr=bounds.unsafe_ptr())
    var drank = ctx.enqueue_create_buffer[DType.int32](m)
    ctx.enqueue_copy(dst_buf=drank, src_ptr=rank.unsafe_ptr())
    var dfirsts = ctx.enqueue_create_buffer[DType.int32](m * nq)
    var cell = tree_cell_of(t.metric)
    var launched = False
    comptime for CELL in [0, 112, 113, 114, 115, 116, 117, 119]:
        if cell == CELL:
            ctx.enqueue_function[tree_pairs_kernel[CELL]](
                rows, nodef, ints, dq.unsafe_ptr(), dbounds.unsafe_ptr(), dfirsts.unsafe_ptr(), Int32(t.n),
                Int32(t.d), Int32(t.nodes), Int32(_tree_flags(t, scan)), Int32(t.form), Int32(t.metric), t.p,
                Int32(nq), Int32(m), grid_dim=_grid(nq), block_dim=TREE_TPB)
            launched = True
    if not launched:
        tree_no_cell(t.metric)
    var per = (nq + TREE_SLICE - 1) // TREE_SLICE
    var parts = ctx.enqueue_create_buffer[DType.int64](m * per)
    var dsums = ctx.enqueue_create_buffer[DType.int64](m)
    var dtotals = ctx.enqueue_create_buffer[DType.int64](m)
    ctx.enqueue_function[tree_sum_part_kernel](
        dfirsts.unsafe_ptr(), parts.unsafe_ptr(), Int32(nq), Int32(m), Int32(per), grid_dim=_grid(m * per),
        block_dim=TREE_TPB)
    ctx.enqueue_function[tree_sum_fold_kernel](
        parts.unsafe_ptr(), dsums.unsafe_ptr(), Int32(m), Int32(per), grid_dim=_grid(m), block_dim=TREE_TPB)
    ctx.enqueue_function[tree_pairs_total_kernel](
        dsums.unsafe_ptr(), drank.unsafe_ptr(), dtotals.unsafe_ptr(), Int32(m), grid_dim=_grid(m),
        block_dim=TREE_TPB)
    totals = List[Int64](length=m, fill=Int64(0))
    ctx.enqueue_copy(dst_ptr=totals.unsafe_ptr(), src_buf=dtotals)
    ctx.synchronize()
    _ = len(q) + len(bounds) + len(rank)  # read by the uploads through their addresses
    _ = dbounds^  # read by the launches through their addresses: named after the synchronize
    _ = drank^
    _ = dfirsts^
    _ = parts^
    _ = dsums^
    _ = dtotals^
    _ = dq^
    return TREE_RAN_DEVICE


def space_tree_density_device(t: SpaceTree, scan: Bool, q: List[Float32], nq: Int, h: Float32, kernel: Int,
                              atol: Float64, rtol: Float64, return_log: Bool, mut dst: List[Float32]) raises -> Int:
    """`space_tree_density` on the device: one launch, a thread a query, on the tree's words where the build left
    them. `q` holds nq >= 1 rows. Answers TREE_RAN_DEVICE."""
    tree_resident_checked(t)
    var norm = Float32(0.0)
    var absolute = tree_density_cut(t, kernel, h, atol, norm)
    var ctx = process_ctx[NCA_DEVCTX_SLOT]()
    var store = TREE_STORE.get_or_create_ptr()
    var rows = store[].ptr(t.resident[TREE_SLOT_ROWS], t.n * t.d)
    var nodef = store[].ptr(t.resident[TREE_SLOT_NODEF], len(t.nodef))
    var logw = store[].ptr(t.resident[TREE_SLOT_LOGW], 1)
    var ints = _tree_ints(t)
    var dq = _queries_up(ctx, q)
    var ddst = ctx.enqueue_create_buffer[DType.float32](nq)
    var flags = _tree_flags(t, scan) | (_FLAG_WEIGHTED if t.weighted else 0) | (_FLAG_LOG if return_log else 0)
    var cell = tree_cell_of(t.metric)
    var launched = False
    comptime for CELL in [0, 112, 113, 114, 115, 116, 117, 119]:
        if cell == CELL:
            ctx.enqueue_function[tree_density_kernel[CELL]](
                rows, nodef, ints, logw, dq.unsafe_ptr(), ddst.unsafe_ptr(), Int32(t.n), Int32(t.d), Int32(t.nodes),
                Int32(flags), Int32(t.form), Int32(t.metric), t.p, Int32(nq), h, Int32(kernel), absolute,
                Float32(rtol), norm, grid_dim=_grid(nq), block_dim=TREE_TPB)
            launched = True
    if not launched:
        tree_no_cell(t.metric)
    ctx.enqueue_copy(dst_ptr=dst.unsafe_ptr(), src_buf=ddst)
    ctx.synchronize()
    _ = len(q)  # read by the upload through its address
    _ = ddst^  # read by the launch through its address: named after the synchronize
    _ = dq^
    return TREE_RAN_DEVICE


def space_tree_scan_density_device(index_id: Int, weights: List[Float32], n: Int, d: Int, kde_metric: Int,
                                   q: List[Float32], nq: Int, h: Float32, kernel: Int, return_log: Bool,
                                   mut dst: List[Float32]) raises -> Int:
    """`space_tree_scan_density` on the device (audit w748a; cluster/space_tree_cells.mojo KERNEL DENSITY, the exact
    sum): KernelDensity's device score body (kde/impl/neighbors/kernel_density.mojo `kde_score_samples_device`: the
    kernels and the order of addition of KernelDensity.score_samples on a GPU) over the slot `index_id` of the
    tree's rows in the caller's order and the caller's `weights` (empty: none; uploaded for this call, as the
    estimator's own one-shot route uploads them), then a launch of `tree_density_exact` in place. `q` holds
    nq >= 1 rows. Answers TREE_RAN_DEVICE."""
    var ctx = process_ctx[NCA_DEVCTX_SLOT]()
    var index = TREE_STORE.get_or_create_ptr()[]._held(index_id, n * d)
    var dq = _queries_up(ctx, q)
    var weighted = len(weights) > 0
    var dweights = ctx.enqueue_create_buffer[DType.float32](n if weighted else 1)
    if weighted:
        ctx.enqueue_copy(dst_buf=dweights, src_ptr=weights.unsafe_ptr())
    else:
        enqueue_fill(ctx, dweights, Float32(1.0))
    var ddst = ctx.enqueue_create_buffer[DType.float32](nq)
    var log_total = tree_log_total(weights, n)
    var total = tree_weight_total(weights, n)
    var trace = IdentityTrace()
    kde_score_samples_device(ctx, index, dq, dweights, weighted, total, n, nq, d, h, kernel, kde_metric, ddst, trace)
    ctx.enqueue_function[tree_density_exact_kernel](
        ddst.unsafe_ptr(), Int32(nq), log_total, Int32(_FLAG_LOG if return_log else 0), grid_dim=_grid(nq),
        block_dim=TREE_TPB)
    ctx.enqueue_copy(dst_ptr=dst.unsafe_ptr(), src_buf=ddst)
    ctx.synchronize()
    _ = len(q) + len(weights)  # read by the uploads through their addresses
    _ = index^  # read by the launches through their addresses: named after the synchronize
    _ = dq^
    _ = dweights^
    _ = ddst^
    return TREE_RAN_DEVICE
