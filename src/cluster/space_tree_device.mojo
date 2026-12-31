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

THE TREE'S WORDS STAY ON THE DEVICE (audit w748a; the registry below, the family's form of
cluster/resident_centers.mojo): the buffers the build wrote (the rows, the norms, the nodes' words, the weights'
logarithms, the int32 words) are kept as the tree's entry, named by a handle the tree holds. A loaded model is
built again from its saved rows, so it makes its entry the same way, once. An entry made on another device than
the calling thread's is put again on this one, from the words the state keeps.

A QUERY uploads the query's rows only, launches one kernel on the tree's buffers (two passes and a scan between them
for query_radius: the radius search's form; for a pair count one walk a query for all the radii, two integer folds
and a launch for the totals) and brings back the answer. Nothing of a query runs on the host: no loop over rows,
queries or a downloaded buffer. The one word read between launches is query_radius' total, which sizes the fill pass.

THE SCAN ROUTE'S k NEAREST AND THE EXACT KERNEL DENSITY ARE THE BRUTE-FORCE DEVICE ROUTES THEMSELVES
(`space_tree_scan_knn_device`, `space_tree_scan_density_device`; cluster/space_tree_cells.mojo THE ROUTE, KERNEL
DENSITY): the neighbours' exact search through its seam and KernelDensity's score kernels, over the rows in the
caller's order (one more buffer of the tree's entry, made at the first such query and kept).

THE ANSWER STAYS ON THE DEVICE (lane w997, 2026-12-28; OPEN_WORK E2 (1)) when another stage reads it there: a k-NN
answer written into slots the caller owns (`space_tree_knn_device_into`, a negative address word) and a radius answer
left in two slots made here (`space_tree_radius_device_handed`), both slots of the fold store
(core/fold_x_device.mojo), which is how words pass between two families' process contexts: this family's context
copies into the slot and waits; the reader's context copies out of it. A slot holds 4-byte words: float32 distances,
the kit's float32 row numbers, or int32 words as their bits. Who owns what: the buffers of a query are its locals
(or its `TreeRadiusWalk`), each named after the wait that ends the last launch or copy that reads it; a slot is the
store's buffer under the caller's name, freed by the caller after the reading stage returned
(`space_tree_handed_release`, or core/member_device_io.mojo `member_handoff_free`).

WHAT A THREAD HOLDS: registers only (cluster/space_tree_cells.mojo THE WALKS HOLD NO STACK AND NO LIST): no frame
array, no device workspace, on any vendor.

A kernel argument is a buffer's own pointer; offsets are words added inside the kernel (Metal). The metric is a
compile-time CELL of each walk kernel, chosen once per launch (AGENTS.md part 6). The family's process context
(cluster/clext_context.mojo NCA_DEVCTX_SLOT)."""
from std.memory import bitcast
from core.launch_words import launch_tid as _tid
from max.gpu.host import DeviceBuffer, DeviceContext
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from checks.numerics import ftz  # lane w749b: the density's norm less a caller's logarithm
from cluster.clext_context import NCA_DEVCTX_SLOT
from cluster.space_tree import (
    SpaceTree, TREE_R_ONE, TREE_RAN_DEVICE, space_tree_shape, tree_cells_checked, tree_density_cut, tree_log_total,
    tree_log_weight, tree_no_cell, tree_radii_order, tree_rows_refusal, tree_unit_radius, tree_weight_total,
)
from cluster.space_tree_cells import (
    TFP, TIP, TKP, TreeDims, TREE_FORM_L2, TREE_FORM_LINF, TREE_FORM_SCAN, space_tree_boolean, tree_at_centre,
    tree_at_heavy, tree_at_high, tree_at_radius, tree_at_start, tree_at_stop, tree_cell_asked, tree_cell_of, tree_centre_value, tree_density,
    tree_density_exact, tree_hit_distance, tree_hit_row, tree_ints_len, tree_key_distance, tree_knn_walk,
    tree_level_rows, tree_nodef_len, tree_pairs_walk, tree_radius_walk, tree_reach_cell, tree_twiddle,
    tree_surface_cells, tree_walk_cells, TREE_METRIC_PERIODIC,
)
from core.device_fold import device_sum_f32_fixed
from core.device_zero import enqueue_fill
from core.fold_x_device import fold_x_emit, fold_x_fill, fold_x_fill_i32, fold_x_new, fold_x_release, fold_x_store_into
from core.host_predict_threads import host_list_ptr, host_list_ptr_u32
from core.identity_trace import IdentityTrace
from core.neural_context import neural_device_plan, process_ctx
from core.row_norms import enqueue_row_norms
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from core.stable_radix_sort import (
    key_bits_for, stable_radix_bsum_len, stable_radix_counts_len, stable_radix_sort_pairs_u32,
)
from gemm.launch_slices import SLICE_STEPS_DECODED, SLICE_STEPS_INTEGER, launch_slice_cells
from kde.impl.neighbors.kernel_density import kde_score_samples_device
from neighbors.impl.ball_cover.scan import rbc_exclusive_scan_launch
from neighbors.seam_knn import seam_knn_search_device_resident_metric, seam_knn_search_slot_queries_metric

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
        var centre = nodef.unsafe_offset(tree_at_centre(t.nodes, t.d))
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


def tree_knn_kernel[CELL: Int, OTHERS: Bool, IDS: DType](
    rows: TFP, norms: TFP, nodef: TFP, ints: TIP, q: TFP, qnorms: TFP, keys: TKP, dist: TFP,
    ids: MutPointer[Scalar[IDS], MutAnyOrigin], n: Int32, d: Int32, nodes: Int32, flags: Int32, form: Int32,
    metric: Int32, p: Float32, nq: Int32, k: Int32, first: Int32,
):
    """Unit query, from query `first` on: its k nearest rows (cluster/space_tree_cells.mojo `tree_knn_walk`), then its answer's words.
    OTHERS (lane w749b): the queries are the tree's own rows in the caller's order and a row is left out of its own
    neighbours (the walk's word). IDS: the word of the answer's row numbers (int64, the tree's own answer; int32,
    the word the neighbour estimators' searches write; float32, the manifold kit's index form). All are compile-time:
    a launch names its form once."""
    var i = Int(first) + _tid()
    if i < Int(nq):
        var t = _dims(n, d, nodes, flags, form, metric, p)
        var width = Int(k)
        var qn = qnorms.unsafe_load(i) if t.form == TREE_FORM_L2 else Float32(0.0)
        tree_knn_walk[CELL, OTHERS](rows, norms, nodef, ints, q, i, qn, t, keys.unsafe_offset(i * width), width)
        for s in range(width):  # small-loop(k: one query's answer)
            var key = keys.unsafe_load(i * width + s)
            dist.unsafe_store(i * width + s, tree_key_distance(key))
            ids.unsafe_store(i * width + s, (key & _LOW_HALF).cast[DType.uint32]().cast[IDS]())


def tree_radius_kernel[CELL: Int, COMPARED: Bool](
    rows: TFP, nodef: TFP, ints: TIP, q: TFP, radii: TFP, counts: TIP, starts: TIP, hits: TKP, n: Int32, d: Int32,
    nodes: Int32, flags: Int32, form: Int32, metric: Int32, p: Float32, nq: Int32, mode: Int32, first: Int32,
):
    """Unit query, from query `first` on: its rows within its radius (cluster/space_tree_cells.mojo `tree_radius_walk`): the
    count pass writes its count, the fill pass its sorted keys into its own run of `hits`. COMPARED: the walk's word."""
    var u = Int(first) + _tid()
    if u < Int(nq):
        var t = _dims(n, d, nodes, flags, form, metric, p)
        var fill = (Int(flags) & _FLAG_FILL) != 0
        var at = Int(starts.unsafe_load(u)) if fill else 0
        var count = tree_radius_walk[CELL, COMPARED](
            rows, nodef, ints, q, u, t, tree_unit_radius(radii, Int(mode), u), fill, (Int(flags) & _FLAG_DISTANCE) != 0,
            (Int(flags) & _FLAG_BY_DISTANCE) != 0, hits, at)
        if not fill:
            counts.unsafe_store(u, Int32(count))


def tree_pairs_kernel[CELL: Int](rows: TFP, nodef: TFP, ints: TIP, q: TFP, bounds: TFP, firsts: TIP, n: Int32,
                                 d: Int32, nodes: Int32, flags: Int32, form: Int32, metric: Int32, p: Float32,
                                 nq: Int32, m: Int32, first: Int32):
    """Unit query, from query `first` on: its one walk for all m radii of a pair count (cluster/space_tree_cells.mojo
    `tree_pairs_walk`), into its own m words `firsts[s * nq + query]`."""
    var i = Int(first) + _tid()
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


def tree_hits_kernel[IDS: DType](hits: TKP, ids: MutPointer[Scalar[IDS], MutAnyOrigin], dist: TFP, total: Int32,
                                 flags: Int32):
    """Unit row of a radius answer: its row number (in the caller's word IDS) and its distance from its key."""
    var e = _tid()
    if e < Int(total):
        var key = hits.unsafe_load(e)
        var by_distance = (Int(flags) & _FLAG_BY_DISTANCE) != 0
        ids.unsafe_store(e, tree_hit_row(key, by_distance).cast[IDS]())
        if (Int(flags) & _FLAG_DISTANCE) != 0:
            dist.unsafe_store(e, tree_hit_distance(key, by_distance))


def tree_dense_kernel(hits: TKP, starts: TIP, dist: TFP, nq: Int32, n: Int32):
    """Unit query of a radius answer in THE DENSE FORM (lane w997; `space_tree_radius_dense_device`): row `query` of
    an nq x n matrix, its distance to each fitted row within the radius and positive infinity to every other row,
    read from its own run of `hits`."""
    var i = _tid()
    if i < Int(nq):
        var base = i * Int(n)
        var beyond = bitcast[DType.float32](UInt32(0x7F800000))
        for j in range(Int(n)):  # native data loop (one query's row of the matrix)
            dist.unsafe_store(base + j, beyond)
        for e in range(Int(starts.unsafe_load(i)), Int(starts.unsafe_load(i + 1))):  # native data loop (its hits)
            var key = hits.unsafe_load(e)
            dist.unsafe_store(base + Int(tree_hit_row(key, False)), tree_hit_distance(key, False))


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
                                   h: Float32, kernel: Int32, absolute: Float32, rtol: Float32, norm: Float32,
                                   first: Int32):
    """Unit query, from query `first` on: its kernel density (cluster/space_tree_cells.mojo `tree_density`)."""
    var i = Int(first) + _tid()
    if i < Int(nq):
        var t = _dims(n, d, nodes, flags, form, metric, p)
        dst.unsafe_store(i, tree_density[CELL](rows, nodef, ints, logw, q, i, t, h, Int(kernel),
                                               (Int(flags) & _FLAG_WEIGHTED) != 0, absolute, rtol, norm,
                                               (Int(flags) & _FLAG_LOG) != 0))


# ---------------------------------------------------------------- the tree's words on the device
#
# THE TREES' DEVICE WORDS (audit w748a, 2026-12-23): a tree built on a device keeps its words there. The build's own
# buffers become one entry of the registry below, named by a handle the tree holds (`SpaceTree.resident`); every
# query launches on that entry's buffers with no upload of the tree; whoever holds the tree releases the entry
# (`space_tree_release_device`). The form is the family's own resident registry of the k-means centroids
# (cluster/resident_centers.mojo): an entry holds its buffers and the context they were made on, a query takes its
# own copies of those HANDLES (reference counted) under the registry's lock word, a release drops the registry's
# references only, and an entry made on another device than the calling thread's (the device plan's root) is put
# again on this one from the words the state keeps, under the same handle. The entry also holds, once a query
# needed them, the rows in the CALLER's order (`space_tree_index_device`), which only the scan route's brute-force
# search and the exact density read.
# STATE: the one process-wide registry (its name per numeric mode, as every family's); a second binary compiling
# this file meets the same registry by its name. Unsafe forms: the lock word's rebind and the registry pointer's
# origin cast, the two that resident_centers.mojo has.


struct TreeWords(Movable):
    """One tree's words on a device (cluster/space_tree_cells.mojo THE TREE'S WORDS), the context they were made on
    and its device; `index` holds the rows in the caller's order once a brute-force route asked for them."""

    var ctx: DeviceContext
    var rows: DeviceBuffer[DType.float32]
    var norms: DeviceBuffer[DType.float32]
    var nodef: DeviceBuffer[DType.float32]
    var logw: DeviceBuffer[DType.float32]
    var ints: DeviceBuffer[DType.int32]
    var index: List[DeviceBuffer[DType.float32]]
    var device: Int

    def __init__(out self, var ctx: DeviceContext, var rows: DeviceBuffer[DType.float32],
                 var norms: DeviceBuffer[DType.float32], var nodef: DeviceBuffer[DType.float32],
                 var logw: DeviceBuffer[DType.float32], var ints: DeviceBuffer[DType.int32],
                 var index: List[DeviceBuffer[DType.float32]], device: Int):
        self.ctx = ctx^
        self.rows = rows^
        self.norms = norms^
        self.nodef = nodef^
        self.logw = logw^
        self.ints = ints^
        self.index = index^
        self.device = device

    def __deinit__(deinit self):
        # The buffers before the context they were created on (cluster/resident_centers.mojo, DEVIATION 1946).
        _ = self.index^
        _ = self.ints^
        _ = self.logw^
        _ = self.nodef^
        _ = self.norms^
        _ = self.rows^
        _ = self.ctx^


struct TreeWordsRegistry(Defaultable, Movable):
    var entries: Dict[Int, TreeWords]
    var next_id: Int
    # One lock word: held for one dictionary step only.
    var lock: List[Int64]

    def __init__(out self):
        self.entries = Dict[Int, TreeWords]()
        self.next_id = 1
        self.lock = List[Int64](length=1, fill=Int64(0))


comptime TREE_WORDS_REGISTRY = SharedSlot[TreeWordsRegistry, ("MojolearnSpaceTreeWordsIdenticalV1"
                                                              if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
                                                              else "MojolearnSpaceTreeWordsFastV1")]


def _words_lock(state: Pointer[TreeWordsRegistry, MutAnyOrigin]) raises:
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](state[].lock.unsafe_ptr())
    shared_slot_lock(word)  # (held for one dictionary step only)


def _words_unlock(state: Pointer[TreeWordsRegistry, MutAnyOrigin]):
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](state[].lock.unsafe_ptr())
    shared_slot_unlock(word)


def _words_registry() raises -> Pointer[TreeWordsRegistry, MutAnyOrigin]:
    return TREE_WORDS_REGISTRY.get_or_create_ptr().unsafe_origin_cast[MutAnyOrigin]()


def _words_insert(state: Pointer[TreeWordsRegistry, MutAnyOrigin], var entry: TreeWords) raises -> Int:
    _words_lock(state)
    try:
        if state[].next_id == 9223372036854775807:
            raise Error("mojolearn: internal error (please report it): the trees' device words handle space is exhausted")
        var handle = state[].next_id
        state[].next_id += 1
        state[].entries[handle] = entry^
        _words_unlock(state)
        return handle
    except error:
        _words_unlock(state)
        raise error^


def _words_pop(state: Pointer[TreeWordsRegistry, MutAnyOrigin], handle: Int) raises -> TreeWords:
    _words_lock(state)
    try:
        if handle not in state[].entries:
            raise Error("mojolearn: internal error (please report it): unknown or released handle of a tree's device words")
        var popped = state[].entries.pop(handle)
        _words_unlock(state)
        return popped^
    except error:
        _words_unlock(state)
        raise error^


def _words_view(state: Pointer[TreeWordsRegistry, MutAnyOrigin], handle: Int) raises -> TreeWords:
    """A query's own copies of one entry's context and buffer HANDLES (reference counted: the memory is shared)."""
    _words_lock(state)
    try:
        if handle not in state[].entries:
            raise Error("mojolearn: internal error (please report it): unknown or released handle of a tree's device words")
        ref entry = state[].entries[handle]
        var view = TreeWords(entry.ctx.copy(), entry.rows.copy(), entry.norms.copy(), entry.nodef.copy(),
                             entry.logw.copy(), entry.ints.copy(), entry.index.copy(), entry.device)
        _words_unlock(state)
        return view^
    except error:
        _words_unlock(state)
        raise error^


def _words_replace(state: Pointer[TreeWordsRegistry, MutAnyOrigin], handle: Int,
                   var moved: TreeWords) raises -> TreeWords:
    """Put `moved` under `handle`; the entry it replaces is returned so it is destroyed outside the lock. A handle
    released meanwhile is refused."""
    _words_lock(state)
    try:
        if handle not in state[].entries:
            raise Error("mojolearn: internal error (please report it): unknown or released handle of a tree's device words")
        var replaced = state[].entries.pop(handle)
        state[].entries[handle] = moved^
        _words_unlock(state)
        return replaced^
    except error:
        _words_unlock(state)
        raise error^


@always_inline
def _tree_device_now() raises -> Int:
    """The device the family's context of the calling thread runs on (core/neural_context.mojo `process_ctx`: the
    device plan's root, device 0 without one; cluster/resident_centers.mojo `_device_of`)."""
    var root = neural_device_plan().root
    return root if root > 0 else 0


def _words_put(t: SpaceTree) raises -> TreeWords:
    """The tree's words from the lists the state keeps, on the calling thread's device: an entry for a tree whose
    words live on another device (`_tree_words`). A tree built without its host words (`home` False) is refused."""
    if len(t.rows) != t.n * t.d:
        raise Error("mojolearn: internal error (please report it): a tree asked and dropped within one call holds no host words to put on another device")
    var ctx = process_ctx[NCA_DEVCTX_SLOT]()
    var rows = ctx.enqueue_create_buffer[DType.float32](len(t.rows))
    var norms = ctx.enqueue_create_buffer[DType.float32](len(t.norms))
    var nodef = ctx.enqueue_create_buffer[DType.float32](len(t.nodef))
    var logw = ctx.enqueue_create_buffer[DType.float32](len(t.logw))
    var ints = ctx.enqueue_create_buffer[DType.int32](len(t.ints))
    ctx.enqueue_copy(dst_buf=rows, src_ptr=t.rows.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=norms, src_ptr=t.norms.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=nodef, src_ptr=t.nodef.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=logw, src_ptr=t.logw.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=ints, src_ptr=t.ints.unsafe_ptr())
    ctx.synchronize()
    _ = len(t.rows) + len(t.norms) + len(t.nodef) + len(t.logw) + len(t.ints)  # read by the uploads
    return TreeWords(ctx^, rows^, norms^, nodef^, logw^, ints^, List[DeviceBuffer[DType.float32]](),
                     _tree_device_now())


def _tree_words(t: SpaceTree) raises -> TreeWords:
    """A query's own handles of the tree's device words, on the device the calling thread is bound to. A tree with
    none was not built on a device, and is refused in words rather than uploaded behind the caller's back. An entry
    that lives on another device (a multi-device caller) is put again on this one, once per change of device, under
    the same handle. Every other query call pays one read of the thread's device plan, one dictionary step and
    seven handle copies."""
    if t.resident == 0:
        raise Error("mojolearn: internal error (please report it): a tree queried on the device was not built there (it holds no device words): build "
            + "it with space_tree_build_device")
    var now = _tree_device_now()
    var state = _words_registry()
    var view = _words_view(state, t.resident)
    if view.device == now:
        return view^
    var moved = _words_put(t)
    var fresh = TreeWords(moved.ctx.copy(), moved.rows.copy(), moved.norms.copy(), moved.nodef.copy(),
                          moved.logw.copy(), moved.ints.copy(), List[DeviceBuffer[DType.float32]](), moved.device)
    var replaced = _words_replace(state, t.resident, moved^)
    _ = replaced^
    _ = view^
    return fresh^


def space_tree_release_device(mut t: SpaceTree) raises:
    """A device-built tree's device words dropped: called by whoever holds the tree when it drops or replaces it
    (cluster/clext_trees.mojo `tree_release`). A query still running holds its own handle copies. Once per tree; a
    tree with none costs one compare."""
    if t.resident == 0:
        return
    var handle = t.resident
    t.resident = 0
    var released = _words_pop(_words_registry(), handle)
    # destroyed outside the lock
    _ = released^


def space_tree_index_held_device(t: SpaceTree) raises -> Bool:
    """Whether the tree's device words hold the rows in the caller's order yet (`space_tree_index_device`)."""
    var dev = _tree_words(t)
    return len(dev.index) > 0


def space_tree_index_device(t: SpaceTree, rows: List[Float32]) raises:
    """The tree's rows in the CALLER's order (and in the metric's space) put on the device beside its words, for the
    scan route's brute-force search and the exact density: once, at the first query that reads them (a caller asks
    `space_tree_index_held_device` first, so the rows are made and uploaded once a tree, and again after its words
    moved to another device)."""
    var dev = _tree_words(t)
    if len(dev.index) > 0:
        return
    var ctx = process_ctx[NCA_DEVCTX_SLOT]()
    var held = ctx.enqueue_create_buffer[DType.float32](len(rows))
    ctx.enqueue_copy(dst_buf=held, src_ptr=rows.unsafe_ptr())
    ctx.synchronize()
    _ = len(rows)  # read by the upload through its address
    var state = _words_registry()
    _words_lock(state)
    try:
        if t.resident in state[].entries:
            var entry = state[].entries.pop(t.resident)
            if len(entry.index) == 0 and entry.device == dev.device:
                entry.index.append(held.copy())  # a handle copy: the entry keeps the memory
            state[].entries[t.resident] = entry^
        _words_unlock(state)
    except error:
        _words_unlock(state)
        raise error^
    _ = held^
    _ = dev^


# ---------------------------------------------------------------- the build


def _reach_levels[CELL: Int](ctx: DeviceContext, t: SpaceTree, mut placed: DeviceBuffer[DType.float32],
                             mut dnorms: DeviceBuffer[DType.float32], mut dnodef: DeviceBuffer[DType.float32],
                             mut dints: DeviceBuffer[DType.int32], mut part: DeviceBuffer[DType.float32],
                             flags: Int32) raises:
    """Each node's radius and largest squared norm, a level at a time, enqueued under the metric's CELL."""
    var wn = Int32(t.n)
    var wd = Int32(t.d)
    var wnodes = Int32(t.nodes)
    for level in range(t.levels):  # driver-loop: over tree levels (each node's radius and largest norm)
        var first = Int32((1 << level) - 1)
        var count = 1 << level
        var slices = (tree_level_rows(t.n, level) + TREE_SLICE - 1) // TREE_SLICE
        ctx.enqueue_function[tb_reach_part_kernel[CELL]](
            placed.unsafe_ptr(), dnorms.unsafe_ptr(), dnodef.unsafe_ptr(), dints.unsafe_ptr(), part.unsafe_ptr(), wn,
            wd, wnodes, flags, Int32(t.form), Int32(t.metric), t.p, first, Int32(count), Int32(slices),
            grid_dim=_grid(count * slices), block_dim=TREE_TPB)
        ctx.enqueue_function[tb_reach_fold_kernel](
            part.unsafe_ptr(), dnodef.unsafe_ptr(), wd, wnodes, first, Int32(count), Int32(slices),
            grid_dim=_grid(count), block_dim=TREE_TPB)


def space_tree_build_device(rows: List[Float32], n: Int, d: Int, ball: Bool, leaf_size: Int, metric: Int, p: Float32,
                            weights: List[Float32], rows_address: Int = 0, home: Bool = True,
                            weights_word: Int = 0) raises -> SpaceTree:
    """`space_tree_build` on the device (module note, THE BUILD): the same tree, word for word. `rows` are the caller's
    rows as given (a boolean metric's are made truth values here, on the device); or `rows` is empty and
    `rows_address`, not 0, names them (audit w997a): the caller's n x d host words where they are (no list is made of
    them), or THE FOLD X WORD of a slot of the device (nothing is uploaded). `home` False (a tree asked and dropped
    within one call, on one device): the tree's words are NOT brought to the host, five downloads of about
    n x d + nodes x d words fewer; such a tree has no words to put on another device (`_words_put` refuses it) or to
    save. THE TREE'S WORDS STAY ON THE
    DEVICE: the buffers the build wrote (the rows in the tree's order, the norms, the nodes' words, the weights'
    logarithms, the int32 words) become the tree's entry of the registry above (`SpaceTree.resident`), and every
    later query launches on them; they also come to the host once (the state keeps them: idx_array, a saved model).
    `weights_word` below 0 (lane w1179; `weights` empty): the rows' weights are in the slot that word names, copied
    device to device; their total, in the host sum's order (core/device_fold.mojo), is the tree's `weight_total`.
    Answers a tree built on TREE_RAN_DEVICE; whoever holds it releases its device words
    (`space_tree_release_device`)."""
    tree_cells_checked()
    var t = space_tree_shape(n, d, ball, leaf_size, metric, p)
    var ctx = process_ctx[NCA_DEVCTX_SLOT]()
    var here = _tree_device_now()
    var levels = t.levels
    var nodes = t.nodes
    var euclid = t.form == TREE_FORM_L2
    var weighted = len(weights) > 0 or weights_word < 0
    var flags = Int32((_FLAG_BALL if ball else 0) | (_FLAG_TRUTH if space_tree_boolean(metric) else 0))
    var wn = Int32(n)
    var wd = Int32(d)
    var wnodes = Int32(nodes)
    var drows = ctx.enqueue_create_buffer[DType.float32](n * d)
    if rows_address != 0:
        fold_x_fill(ctx, drows, rows_address, n * d)
    else:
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
        var launched = False
        comptime for CELL in [0, 112, 113, 114, 115, 116, 117, 118, 119, 190]:
            if cell == CELL:  # the metric's cell chosen once a build, outside the levels (audit w761)
                _reach_levels[CELL](ctx, t, placed, dnorms, dnodef, dints, part, flags)
                launched = True
        if not launched:
            tree_no_cell(metric)
    var dlogw = ctx.enqueue_create_buffer[DType.float32](n if weighted else 1)
    var dweights = ctx.enqueue_create_buffer[DType.float32](n if weighted else 1)
    if weighted:
        if weights_word < 0:
            fold_x_fill(ctx, dweights, weights_word, n)
            t.weight_total = Float64(device_sum_f32_fixed(ctx, dweights, n))
        else:
            ctx.enqueue_copy(dst_buf=dweights, src_ptr=weights.unsafe_ptr())
        ctx.enqueue_function[tb_logw_kernel](
            dweights.unsafe_ptr(), dints.unsafe_ptr(), dlogw.unsafe_ptr(), wn, grid_dim=_grid(n), block_dim=TREE_TPB)
    else:
        enqueue_fill(ctx, dlogw, Float32(0.0))
    # the tree's words to the host, once: the state keeps them (`home`)
    if home:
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
    t.weighted = weighted
    t.built_on = TREE_RAN_DEVICE
    # THE TREE'S WORDS STAY ON THE DEVICE: the build's buffers are the tree's entry from here on (moved in after
    # the synchronize, so every launch that wrote them is done)
    # (placed and dints are lent to the levels' launches inside a compile-time loop above, which the compiler reads
    # as a later use: each is swapped into a holder of its own, one word long until the swap, and the holder moved)
    var rows_held = ctx.enqueue_create_buffer[DType.float32](1)
    var ints_held = ctx.enqueue_create_buffer[DType.int32](1)
    swap(rows_held, placed)
    swap(ints_held, dints)
    var words = TreeWords(ctx^, rows_held^, dnorms^, dnodef^, dlogw^, ints_held^, List[DeviceBuffer[DType.float32]](),
                          here)
    t.resident = _words_insert(_words_registry(), words^)
    return t^


# ---------------------------------------------------------------- the queries


def _queries_up(ctx: DeviceContext, q: List[Float32]) raises -> DeviceBuffer[DType.float32]:
    """The query's rows on the device: the one upload of a query call (the tree's words are there already)."""
    var dq = ctx.enqueue_create_buffer[DType.float32](len(q))
    ctx.enqueue_copy(dst_buf=dq, src_ptr=q.unsafe_ptr())
    return dq^


def _queries_at(ctx: DeviceContext, address: Int, words: Int) raises -> DeviceBuffer[DType.float32]:
    """`_queries_up` of the rows at `address`: host words, or a slot's word (core/fold_x_device.mojo)."""
    var dq = ctx.enqueue_create_buffer[DType.float32](words)
    fold_x_fill(ctx, dq, address, words)
    return dq^


@always_inline
def _tree_flags(t: SpaceTree, scan: Bool) -> Int:
    return (_FLAG_BALL if t.ball else 0) | (_FLAG_SCAN if scan else 0)


# HOW MANY QUERIES ONE LAUNCH TAKES (audit w1024a, 2026-12-28; every query of the tree, whoever asks). macOS ends a launch that
# holds the GPU for seconds (gemm/launch_slices.mojo, the rule and its measurement), so on the Apple column the queries go
# in launches of whole blocks holding at most a bounded number of steps, with a wait between two; every other column launches
# once, as before. A step is one feature of one distance cell or bound: a subtraction and a fused addition for the euclidean,
# manhattan and chebyshev forms (about six operations, SLICE_STEPS_INTEGER's step), a power or a quotient, or a density's
# exponential, for the others (SLICE_STEPS_DECODED's). A query's cells are the route rule's own counts
# (cluster/space_tree_cells.mojo): n for a scan, `tree_walk_cells` for k nearest, `tree_surface_cells` for a radius, whose
# size a walk does not know before it ends. A query is one thread's work, so where a launch ends moves no bit.


def _query_slice(t: SpaceTree, nq: Int, cells: Int, heavy: Bool) -> Int:
    """The queries of one launch at `cells` cells a query. Once a pass."""
    var plain = t.form <= TREE_FORM_LINF and not heavy
    return launch_slice_cells(nq, cells * t.d, SLICE_STEPS_INTEGER if plain else SLICE_STEPS_DECODED, TREE_TPB)


def _radius_cells(t: SpaceTree, scan: Bool) -> Int:
    return t.n if scan else tree_surface_cells(t.n, t.d, t.levels)


def _knn_launch[CELL: Int, OTHERS: Bool, IDS: DType](
    ctx: DeviceContext, mut dev: TreeWords, t: SpaceTree, scan: Bool, mut dq: DeviceBuffer[DType.float32],
    mut qnorms: DeviceBuffer[DType.float32], mut keys: DeviceBuffer[DType.uint64], mut ddist: DeviceBuffer[DType.float32],
    mut dids: DeviceBuffer[IDS], nq: Int, k: Int,
) raises:
    """`tree_knn_kernel` of every query, enqueued: THE ONE LAUNCH of the k nearest. The caller names the buffers after its next
    wait."""
    var step = _query_slice(t, nq, t.n if scan else tree_walk_cells(t.n, t.d, k, t.levels), False)
    var first = 0
    while first < nq:  # driver-loop: over launches of at most `step` queries (one but on Apple)
        var count = min(step, nq - first)
        if first > 0:
            ctx.synchronize()
        ctx.enqueue_function[tree_knn_kernel[CELL, OTHERS, IDS]](
            dev.rows.unsafe_ptr(), dev.norms.unsafe_ptr(), dev.nodef.unsafe_ptr(), dev.ints.unsafe_ptr(), dq.unsafe_ptr(),
            qnorms.unsafe_ptr(), keys.unsafe_ptr(), ddist.unsafe_ptr(), dids.unsafe_ptr(), Int32(t.n), Int32(t.d),
            Int32(t.nodes), Int32(_tree_flags(t, scan)), Int32(t.form), Int32(t.metric), t.p, Int32(nq), Int32(k),
            Int32(first), grid_dim=_grid(count), block_dim=TREE_TPB)
        first += count


def space_tree_knn_device(t: SpaceTree, scan: Bool, q: List[Float32], nq: Int, k: Int, mut dist: List[Float32],
                          mut ids: List[Int64]) raises -> Int:
    """`space_tree_knn` on the device: one launch, a thread a query, on the tree's words where the build left them.
    `q` holds nq >= 1 rows. Answers TREE_RAN_DEVICE."""
    var dev = _tree_words(t)
    var ctx = process_ctx[NCA_DEVCTX_SLOT]()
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
    comptime for CELL in [0, 112, 113, 114, 115, 116, 117, 119, 190]:
        if cell == CELL:
            _knn_launch[CELL, False, DType.int64](ctx, dev, t, scan, dq, qnorms, keys, ddist, dids, nq, k)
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
    _ = dev^
    return TREE_RAN_DEVICE


def space_tree_knn_device_into[IDS: DType, ASKS: Int, EITHER: Bool](
    t: SpaceTree, scan: Bool, queries_address: Int, nq: Int, k: Int, others: Bool, dist_address: Int, ids_address: Int,
) raises -> Int:
    """`space_tree_knn_device` READING THE CALLER'S QUERIES AND WRITING INTO THE CALLER'S BUFFERS (lane w749b; the
    host column's `space_tree_knn_into` says what the neighbour estimators' entry asked of the tree): the nq x d
    float32 query rows go up from `queries_address`, one launch walks a thread a query, and the answer comes down
    where the caller keeps it: nq x k float32 distances at `dist_address` (0: not wanted, not downloaded) and the row
    numbers at `ids_address`, written by the kernel in the caller's word (IDS: int32, or the manifold kit's float32,
    exact below 2^24, which its caller holds the rows to), so nothing is copied or cast on the host. `others`: a
    row left out of its own neighbours, in the walk (`tree_knn_walk` OTHERS; the queries are then the tree's rows
    in the caller's order). Every metric a tree word takes, a compile-time CELL each, as the host column's form (lane
    w1096: all but CELL 0 were refused); nq >= 1. Answers TREE_RAN_DEVICE. The caller's unit compiles the kernels it
    can ask and no other (audit w1099a): ASKS its metrics (cluster/space_tree_cells.mojo TREE_ASKS_*), EITHER whether
    it ever asks `others`. KNeighbors* and LocalOutlierFactor 4, HDBSCAN 8, OPTICS 8, Isomap and
    LocallyLinearEmbedding 16, scipy.spatial's trees 2, the interpolators 1.

    THE ANSWER STAYS ON THE DEVICE (lane w997; OPEN_WORK E2 (1)): a NEGATIVE `dist_address` or `ids_address` is THE
    FOLD X WORD of a slot the caller owns (core/fold_x_word.mojo; a member makes it with core/member_device_io.mojo
    `member_handoff_new`, nq x k words, and frees it after the stage that reads it returned). That part of the answer
    is then copied device to device into the slot (core/fold_x_device.mojo `fold_x_store_into`, waited: the slot is
    complete on return) and never comes to host memory; the family that reads it takes the slot on its own context
    (`fold_x_fill`), which is how a buffer crosses two families' process contexts. The row numbers in a slot are the
    IDS words the kernel wrote, byte for byte (the store's slots hold 4-byte words and every copy is a byte copy:
    core/device_store.mojo), copied through a float32 view of their buffer (the form umap/sparse_estimator.mojo hands
    its int32 rows on in). IDS is a 4-byte word: int32 or float32, the entry's two. `ids_address` 0: the row numbers
    are not wanted and not brought down (a caller that reads the distances only).
    LIFETIMES: every buffer here is a local named after the wait that ends its last launch or copy; a slot's buffer
    is the store's, kept by the caller's `MemberHandoff` past this call.

    THE PERIODIC DISTANCE (lane w1024; scipy.spatial.KDTree's boxsize): TREE_ASKS_PERIODIC alone, its one caller's word
    (cluster/clext_trees.mojo `tree_asked`), so no other unit compiles a kernel of it.

    UNSAFE OPERATIONS: a host address as a copy's pointer, one per part of the answer that comes to host memory (two
    before lane w997's forms; none for a part handed on in a slot, none for row numbers not wanted)."""
    var dev = _tree_words(t)
    var ctx = process_ctx[NCA_DEVCTX_SLOT]()
    var dq = ctx.enqueue_create_buffer[DType.float32](nq * t.d)
    fold_x_fill(ctx, dq, queries_address, nq * t.d)  # host rows, or a hand-off slot's (lane w833: a negative word)
    var euclid = t.form == TREE_FORM_L2
    var qnorms = ctx.enqueue_create_buffer[DType.float32](nq if euclid else 1)
    if euclid:
        enqueue_row_norms(ctx, qnorms, dq, nq, t.d)
    var keys = ctx.enqueue_create_buffer[DType.uint64](nq * k)
    var ddist = ctx.enqueue_create_buffer[DType.float32](nq * k)
    var dids = ctx.enqueue_create_buffer[IDS](nq * k)
    var cell = tree_cell_of(t.metric)
    var launched = False
    comptime for CELL in [0, 112, 113, 114, 115, 116, 117, 118, 119, 190]:
        comptime if tree_cell_asked(ASKS, CELL):
            if cell == CELL and not others:
                _knn_launch[CELL, False, IDS](ctx, dev, t, scan, dq, qnorms, keys, ddist, dids, nq, k)
                launched = True
            comptime if EITHER:
                if cell == CELL and others:
                    _knn_launch[CELL, True, IDS](ctx, dev, t, scan, dq, qnorms, keys, ddist, dids, nq, k)
                    launched = True
    if not launched:
        tree_no_cell(t.metric)
    if dist_address < 0:
        fold_x_store_into(ctx, dist_address, ddist, nq * k)  # device to device, waited
    elif dist_address != 0:
        ctx.enqueue_copy(dst_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dist_address),
                         src_buf=ddist)
    if ids_address < 0:
        fold_x_store_into(ctx, ids_address, dids.create_sub_buffer[DType.float32](0, nq * k), nq * k)  # waited
    elif ids_address != 0:
        ctx.enqueue_copy(dst_ptr=MutPointer[Scalar[IDS], MutUntrackedOrigin](unsafe_from_address=ids_address),
                         src_buf=dids)
    ctx.synchronize()
    _ = dq^  # read by the launch through their addresses: named after the synchronize
    _ = qnorms^
    _ = keys^
    _ = ddist^
    _ = dids^
    _ = dev^
    return TREE_RAN_DEVICE


def space_tree_scan_knn_device(t: SpaceTree, metric: Int, p: Float32, q: List[Float32], nq: Int, k: Int,
                               mut dist: List[Float32], mut ids: List[Int64]) raises -> Int:
    """`space_tree_scan_knn` on the device (audit w748a; cluster/space_tree_cells.mojo THE ROUTE): the neighbours'
    own exact device search, the whole of it (neighbors/seam_knn.mojo `seam_knn_search_slot_queries_metric`: its
    tiles and its selectors), over the tree's rows in the caller's order, which the tree's device words hold
    (`space_tree_index_device`: the caller put them), and the uploaded queries. The search answers in host words,
    as it does for every family; its uint32 row numbers go back up once and a launch widens them into the answer's
    int64 (no host loop over them). `q` holds nq >= 1 rows, 1 <= k <= n. Answers TREE_RAN_DEVICE."""
    var dev = _tree_words(t)
    if len(dev.index) == 0:
        raise Error("mojolearn: internal error (please report it): a tree's scan on the device reads its rows in the caller's order, which were not "
            + "put there")
    var ctx = process_ctx[NCA_DEVCTX_SLOT]()
    var dq = _queries_up(ctx, q)
    var count = nq * k
    var found = List[UInt32](length=count, fill=UInt32(0))
    _ = seam_knn_search_slot_queries_metric(
        ctx, dev.index[0], t.n, dq, nq, t.d, k, host_list_ptr(dist), host_list_ptr_u32(found), metric, p)
    var dfound = ctx.enqueue_create_buffer[DType.uint32](count)
    ctx.enqueue_copy(dst_buf=dfound, src_ptr=found.unsafe_ptr())
    var dids = ctx.enqueue_create_buffer[DType.int64](count)
    ctx.enqueue_function[tree_widen_rows_kernel](
        dfound.unsafe_ptr(), dids.unsafe_ptr(), Int32(count), grid_dim=_grid(count), block_dim=TREE_TPB)
    ctx.enqueue_copy(dst_ptr=ids.unsafe_ptr(), src_buf=dids)
    ctx.synchronize()
    _ = len(q) + len(found)  # read and written through their addresses
    _ = dq^  # read by the search through their addresses: named after the synchronize
    _ = dfound^
    _ = dids^
    _ = dev^
    return TREE_RAN_DEVICE


def space_tree_scan_knn_device_into(rows_address: Int, n: Int, d: Int, metric: Int, p: Float32, queries_address: Int,
                                    nq: Int, k: Int, distances_word: Int, ids_word: Int) raises -> Int:
    """`space_tree_scan_knn_device` FOR ROWS NOBODY KEEPS, ITS ANSWER LEFT ON THE DEVICE (audit w1024a): the same search
    (neighbors/seam_knn.mojo `seam_knn_search_device_resident_metric`) of the n x d rows at `rows_address` by the nq x d
    queries at `queries_address`, each the caller's host words or a slot's word, written into the caller's two slots: nq x k
    float32 distances and the row numbers as int32 (a row number is below 2 ** 31, so its uint32 word is the int32's). No
    tree is built: every row is read. Nothing of the answer comes to host memory. Answers TREE_RAN_DEVICE. No unsafe operation."""
    var ctx = process_ctx[NCA_DEVCTX_SLOT]()
    var drows = _queries_at(ctx, rows_address, n * d)
    var dq = _queries_at(ctx, queries_address, nq * d)
    var ddist = ctx.enqueue_create_buffer[DType.float32](nq * k)
    var dids = ctx.enqueue_create_buffer[DType.uint32](nq * k)
    var trace = IdentityTrace()
    _ = seam_knn_search_device_resident_metric(ctx, trace, drows, n, dq, nq, d, k, ddist, dids, metric, p)
    fold_x_store_into(ctx, distances_word, ddist, nq * k)  # device to device, waited
    fold_x_store_into(ctx, ids_word, dids.create_sub_buffer[DType.float32](0, nq * k), nq * k)
    _ = drows^  # read and written by the search and the copies: named after their waits
    _ = dq^
    _ = ddist^
    _ = dids^
    return TREE_RAN_DEVICE


struct TreeRadiusWalk(Movable):
    """A radius query's device buffers from its count pass to its answer (lane w997: the lists' form and the form
    that leaves the answer on the device share the passes; the buffers were the query function's locals). THE OWNER
    of what the launches read and write through addresses: the query function keeps this value and names it after
    the wait that ends its last launch, and the passes take it `mut` and read its fields where they are (no handle
    is copied out, no buffer is lent as a temporary). `hits` is one word until the fill pass sizes it; `fill` and
    `total` are the fill pass' flags and the answer's (query, row) pairs."""

    var dq: DeviceBuffer[DType.float32]
    var radii: DeviceBuffer[DType.float32]
    var counts: DeviceBuffer[DType.int32]
    var starts: DeviceBuffer[DType.int32]
    var hits: DeviceBuffer[DType.uint64]
    var flags: Int
    var fill: Int
    var total: Int

    def __init__(out self, var dq: DeviceBuffer[DType.float32], var radii: DeviceBuffer[DType.float32],
                 var counts: DeviceBuffer[DType.int32], var starts: DeviceBuffer[DType.int32],
                 var hits: DeviceBuffer[DType.uint64], flags: Int):
        self.dq = dq^
        self.radii = radii^
        self.counts = counts^
        self.starts = starts^
        self.hits = hits^
        self.flags = flags
        self.fill = flags
        self.total = 0


def _radius_slices[CELL: Int, COMPARED: Bool](ctx: DeviceContext, mut dev: TreeWords, t: SpaceTree, mut walk: TreeRadiusWalk,
                                              flags: Int, nq: Int, mode: Int, step: Int) raises:
    """`tree_radius_kernel` of every query, enqueued, at most `step` queries a launch (`_query_slice`)."""
    var first = 0
    while first < nq:  # driver-loop: over launches of at most `step` queries (one but on Apple)
        var count = min(step, nq - first)
        if first > 0:
            ctx.synchronize()
        ctx.enqueue_function[tree_radius_kernel[CELL, COMPARED]](
            dev.rows.unsafe_ptr(), dev.nodef.unsafe_ptr(), dev.ints.unsafe_ptr(), walk.dq.unsafe_ptr(),
            walk.radii.unsafe_ptr(), walk.counts.unsafe_ptr(), walk.starts.unsafe_ptr(), walk.hits.unsafe_ptr(),
            Int32(t.n), Int32(t.d), Int32(t.nodes), Int32(flags), Int32(t.form), Int32(t.metric), t.p, Int32(nq),
            Int32(mode), Int32(first), grid_dim=_grid(count), block_dim=TREE_TPB)
        first += count


def _radius_launch(ctx: DeviceContext, mut dev: TreeWords, t: SpaceTree, mut walk: TreeRadiusWalk, flags: Int,
                   nq: Int, mode: Int, compared: Bool = False) raises:
    """One pass of the radius walk (`tree_radius_kernel`), enqueued on the query's buffers. `compared`: a KDTree's metrics
    alone (`tree_radius_walk` COMPARED)."""
    # a found row costs its cell and its share of its run's sort, about eight cells (`walk.total` is 0 in the count pass)
    var step = _query_slice(t, nq, _radius_cells(t, (flags & _FLAG_SCAN) != 0) + 8 * (walk.total // nq), False)
    var cell = tree_cell_of(t.metric)
    var launched = False
    if compared:
        comptime for CELL in [0, TREE_METRIC_PERIODIC]:
            if cell == CELL:
                _radius_slices[CELL, True](ctx, dev, t, walk, flags, nq, mode, step)
                launched = True
    else:
        comptime for CELL in [0, 112, 113, 114, 115, 116, 117, 118, 119, 190]:
            if cell == CELL:
                _radius_slices[CELL, False](ctx, dev, t, walk, flags, nq, mode, step)
                launched = True
    if not launched:
        tree_no_cell(t.metric)


def _radius_count(ctx: DeviceContext, mut dev: TreeWords, t: SpaceTree, scan: Bool, q: List[Float32], nq: Int,
                  r: List[Float32], mode: Int, queries_address: Int, radii_word: Int = 0) raises -> TreeRadiusWalk:
    """A radius query's first pass, enqueued: the queries and the radii go up and each query's count is written.
    The uploads read `q` and `r` through their addresses: the caller keeps both past its next wait. `radii_word`, below 0:
    the slot that holds the radii (one, or one a query, by `mode`) in the place of `r`."""
    var dq = _queries_at(ctx, queries_address, nq * t.d) if queries_address != 0 else _queries_up(ctx, q)
    var few = len(r) if radii_word == 0 else (1 if mode == TREE_R_ONE else nq)
    var radii = ctx.enqueue_create_buffer[DType.float32](few)
    if radii_word == 0:
        ctx.enqueue_copy(dst_buf=radii, src_ptr=r.unsafe_ptr())
    else:
        fold_x_fill(ctx, radii, radii_word, few)
    var dcounts = ctx.enqueue_create_buffer[DType.int32](nq)
    var dstarts = ctx.enqueue_create_buffer[DType.int32](nq + 1)
    var unused = ctx.enqueue_create_buffer[DType.uint64](1)
    var flags = _tree_flags(t, scan)
    var walk = TreeRadiusWalk(dq^, radii^, dcounts^, dstarts^, unused^, flags)
    _radius_launch(ctx, dev, t, walk, flags, nq, mode)
    return walk^


def _radius_fill(ctx: DeviceContext, mut dev: TreeWords, t: SpaceTree, mut walk: TreeRadiusWalk, nq: Int, mode: Int,
                 want_distance: Bool, by_distance: Bool, compared: Bool = False) raises:
    """A radius query from its counts to its sorted hits: the total (two integer folds; the one word read between
    launches, which sizes the fill pass), the exclusive scan (the radius search's own:
    neighbors/impl/ball_cover/scan.mojo) and the fill pass into each query's own run, enqueued. Leaves `walk.total`
    and `walk.fill`."""
    var per = (nq + TREE_SLICE - 1) // TREE_SLICE
    var parts = ctx.enqueue_create_buffer[DType.int64](per)
    var dtotal = ctx.enqueue_create_buffer[DType.int64](1)
    ctx.enqueue_function[tree_sum_part_kernel](
        walk.counts.unsafe_ptr(), parts.unsafe_ptr(), Int32(nq), Int32(1), Int32(per), grid_dim=_grid(per),
        block_dim=TREE_TPB)
    ctx.enqueue_function[tree_sum_fold_kernel](
        parts.unsafe_ptr(), dtotal.unsafe_ptr(), Int32(1), Int32(per), grid_dim=1, block_dim=TREE_TPB)
    var word = List[Int64](length=1, fill=Int64(0))
    ctx.enqueue_copy(dst_ptr=word.unsafe_ptr(), src_buf=dtotal)
    ctx.synchronize()  # the one count read between launches: it sizes the fill pass
    var total = Int(word[0])
    _ = parts^  # read by the folds through their addresses: named after the synchronize that ended them
    _ = dtotal^
    if total > 2147483647:
        tree_rows_refusal()
    rbc_exclusive_scan_launch(ctx, walk.starts, walk.counts, nq)
    # the hits' buffer takes the place of the count pass' one unread word (that pass ended at the wait above)
    var sized = ctx.enqueue_create_buffer[DType.uint64](max(total, 1))
    swap(walk.hits, sized)
    _ = sized^
    var fill = (walk.flags | _FLAG_FILL | (_FLAG_DISTANCE if want_distance else 0)
                | (_FLAG_BY_DISTANCE if by_distance else 0))
    walk.total = total
    walk.fill = fill
    _radius_launch(ctx, dev, t, walk, fill, nq, mode, compared)


def space_tree_radius_device[IDS: DType](t: SpaceTree, scan: Bool, q: List[Float32], nq: Int, r: List[Float32],
                                         mode: Int, want_rows: Bool, want_distance: Bool, by_distance: Bool,
                                         mut counts: List[Int64], mut starts: List[Int32],
                                         mut ids: List[Scalar[IDS]], mut dist: List[Float32],
                                         queries_address: Int = 0) raises -> Int:
    """`space_tree_radius` on the device: the count pass, the total (two integer folds; the one word read between
    launches), the exclusive scan (the radius search's own: neighbors/impl/ball_cover/scan.mojo), the fill pass into
    each query's own run, sorted by its thread, and the answer's words; on the tree's words where the build left
    them. `q` holds nq >= 1 rows, or (lane w833) they are taken from `queries_address`, not 0: the caller's host rows
    where they are, or a slot's word. Answers TREE_RAN_DEVICE. The passes are `_radius_count` and `_radius_fill`
    (lane w997: the launches this function made, in its order, on buffers a `TreeRadiusWalk` now owns)."""
    var dev = _tree_words(t)
    var ctx = process_ctx[NCA_DEVCTX_SLOT]()
    var walk = _radius_count(ctx, dev, t, scan, q, nq, r, mode, queries_address)
    if not want_rows:
        var wide = ctx.enqueue_create_buffer[DType.int64](nq)
        ctx.enqueue_function[tree_widen_kernel](
            walk.counts.unsafe_ptr(), wide.unsafe_ptr(), Int32(nq), grid_dim=_grid(nq), block_dim=TREE_TPB)
        counts = List[Int64](length=nq, fill=Int64(0))
        ctx.enqueue_copy(dst_ptr=counts.unsafe_ptr(), src_buf=wide)
        ctx.synchronize()
        _ = len(q) + len(r)  # read by the uploads through their addresses
        _ = wide^
        _ = walk^
        _ = dev^
        return TREE_RAN_DEVICE
    _radius_fill(ctx, dev, t, walk, nq, mode, want_distance, by_distance)
    var total = walk.total
    var dids = ctx.enqueue_create_buffer[IDS](max(total, 1))
    var ddist = ctx.enqueue_create_buffer[DType.float32](max(total, 1) if want_distance else 1)
    if total > 0:
        ctx.enqueue_function[tree_hits_kernel[IDS]](
            walk.hits.unsafe_ptr(), dids.unsafe_ptr(), ddist.unsafe_ptr(), Int32(total), Int32(walk.fill),
            grid_dim=_grid(total), block_dim=TREE_TPB)
    starts = List[Int32](length=nq + 1, fill=Int32(0))
    ids = List[Scalar[IDS]](length=max(total, 1), fill=Scalar[IDS](0))
    dist = List[Float32](length=max(total, 1) if want_distance else 1, fill=Float32(0.0))
    ctx.enqueue_copy(dst_ptr=starts.unsafe_ptr(), src_buf=walk.starts)
    if total > 0:
        ctx.enqueue_copy(dst_ptr=ids.unsafe_ptr(), src_buf=dids)
        if want_distance:
            ctx.enqueue_copy(dst_ptr=dist.unsafe_ptr(), src_buf=ddist)
    ctx.synchronize()
    _ = len(q) + len(r)  # read by the uploads through their addresses
    _ = dids^  # read by the launches through their addresses: named after the synchronize
    _ = ddist^
    _ = walk^
    _ = dev^
    return TREE_RAN_DEVICE


def space_tree_radius_device_handed(t: SpaceTree, scan: Bool, queries_address: Int, nq: Int, r: List[Float32],
                                    mode: Int, mut starts_word: Int, mut ids_word: Int) raises -> Int:
    """THE ANSWER STAYS ON THE DEVICE (lane w997; OPEN_WORK E2 (1): a tree's eps-neighbourhoods for DBSCAN came to
    host lists and went up again for the stages after them). `space_tree_radius_device`'s passes, the same launches
    in the same order, for the rows within the radius of each of the `nq` >= 1 query rows at `queries_address` (the
    caller's host rows, or a slot's word; not 0), each query's rows ascending and no distance. The answer is left in
    TWO NEW SLOTS of the fold store (core/fold_x_device.mojo), named by THE FOLD X WORDS written to `starts_word`
    (nq + 1 row starts) and `ids_word` (the row numbers, query after query): int32 words, byte for byte in
    the slots' 4-byte words (copied through a float32 view of each int32 buffer, and read back into the reader's
    int32 buffer the same way; no launch is made for it). Nothing of the answer comes to host memory; the one word read is the
    total, which sizes the fill pass, and it is returned: the number of (query, row) pairs.

    OWNERSHIP: the slots are the CALLER's from the moment this returns: it frees each with
    `space_tree_handed_release` after the stage that reads it has returned (cluster/neighbor_search.mojo
    `NeighborHanded` does both). When this raises, no slot is left: one made before the failure is freed here. The
    copies into the slots are waited (`fold_x_store_into`), so every buffer of the query is done with when it is
    named at the end, and a slot's buffer is the store's.

    UNSAFE OPERATIONS: none beyond the kernel arguments (a buffer's own pointer)."""
    var no_distance = 0
    return space_tree_within_device_handed(t, scan, queries_address, nq, r, mode, False,
                                           process_ctx[NCA_DEVCTX_SLOT](), starts_word, ids_word, no_distance)


def space_tree_within_device_handed(t: SpaceTree, scan: Bool, queries_address: Int, nq: Int, r: List[Float32],
                                    mode: Int, want_distance: Bool, slots_on: DeviceContext, mut starts_word: Int,
                                    mut ids_word: Int, mut distances_word: Int, compared: Bool = False,
                                    radii_word: Int = 0) raises -> Int:
    """THE ONE BODY OF A RADIUS ANSWER LEFT IN SLOTS (`space_tree_radius_device_handed`, whose note says what is left where
    and who frees it; lane w1024 for the two words below).

    `want_distance`: a third slot, `distances_word`, holds each row's float32 distance beside its number (0 without);
    `compared`: in its place the word the radius was compared with (`tree_radius_walk` COMPARED).
    `radii_word`: `_radius_count`'s.
    `slots_on`: the context the slots are made on. A stage that copies out of a slot reads one of any context; launches that
    read it where it lies need it made on theirs (Metal reads only a buffer of the launch's own context)."""
    if queries_address == 0:
        raise Error("mojolearn: internal error (please report it): a tree's radius answer left on the device reads its queries at an address or a slot")
    var dev = _tree_words(t)
    var ctx = process_ctx[NCA_DEVCTX_SLOT]()
    var none = List[Float32]()
    var walk = _radius_count(ctx, dev, t, scan, none, nq, r, mode, queries_address, radii_word)
    _radius_fill(ctx, dev, t, walk, nq, mode, want_distance, False, compared)
    var total = walk.total
    var words = max(total, 1)
    var dids = ctx.enqueue_create_buffer[DType.int32](words)
    var ddist = ctx.enqueue_create_buffer[DType.float32](words if want_distance else 1)
    if total > 0:
        ctx.enqueue_function[tree_hits_kernel[DType.int32]](
            walk.hits.unsafe_ptr(), dids.unsafe_ptr(), ddist.unsafe_ptr(), Int32(total), Int32(walk.fill),
            grid_dim=_grid(total), block_dim=TREE_TPB)
    var made_starts = 0
    var made_ids = 0
    var made_distances = 0
    try:
        made_starts = fold_x_new(slots_on, nq + 1)
        made_ids = fold_x_new(slots_on, words)
        # device to device, each waited; the int32 buffers through a float32 view of their words
        fold_x_store_into(ctx, made_starts, walk.starts.create_sub_buffer[DType.float32](0, nq + 1), nq + 1)
        fold_x_store_into(ctx, made_ids, dids.create_sub_buffer[DType.float32](0, words), words)
        if want_distance:
            made_distances = fold_x_new(slots_on, words)
            fold_x_store_into(ctx, made_distances, ddist, words)
    except error:
        ctx.synchronize()  # the launches above end before their buffers are named below
        space_tree_handed_release(made_starts)
        space_tree_handed_release(made_ids)
        space_tree_handed_release(made_distances)
        _ = len(r)
        _ = dids^
        _ = ddist^
        _ = walk^
        _ = dev^
        raise error^
    starts_word = made_starts
    ids_word = made_ids
    distances_word = made_distances
    _ = len(r)  # read by the upload through its address
    _ = dids^  # read by the launches through their addresses: named after the waits of the copies
    _ = ddist^
    _ = walk^
    _ = dev^
    return total


def space_tree_lengths_device_into(t: SpaceTree, scan: Bool, queries_address: Int, nq: Int, r: List[Float32], mode: Int,
                                   counts_word: Int, radii_word: Int = 0) raises -> Int:
    """How many rows lie within the radius of each of the `nq` >= 1 queries, LEFT ON THE DEVICE (lane w1024; scipy.spatial's
    return_length): the count pass of `space_tree_radius_device` alone, its nq int32 counts copied into the slot the caller
    owns (`counts_word`, THE FOLD X WORD of nq words; waited). `queries_address`: the caller's host rows or a slot's word.
    Nothing comes to host memory. `radii_word`: `_radius_count`'s. Answers TREE_RAN_DEVICE. No unsafe operation beyond the
    kernel arguments."""
    if queries_address == 0:
        raise Error("mojolearn: internal error (please report it): a tree's counts left on the device read their queries at an address or a slot")
    var dev = _tree_words(t)
    var ctx = process_ctx[NCA_DEVCTX_SLOT]()
    var none = List[Float32]()
    var walk = _radius_count(ctx, dev, t, scan, none, nq, r, mode, queries_address, radii_word)
    fold_x_store_into(ctx, counts_word, walk.counts.create_sub_buffer[DType.float32](0, nq), nq)  # (waits)
    _ = len(r)  # read by the upload through its address
    _ = walk^  # read by the launch and the copy through their addresses: named after the wait
    _ = dev^
    return TREE_RAN_DEVICE


def space_tree_radius_dense_device(t: SpaceTree, scan: Bool, queries_address: Int, nq: Int, r: List[Float32],
                                   dist_address: Int) raises -> Int:
    """A RADIUS ANSWER IN THE DENSE FORM (lane w997, audit w997a; Isomap's radius model under a tree word: OPEN_WORK
    E2 "the tree words: left"). `space_tree_radius_device`'s passes (the count pass, the total, the scan, the fill
    pass with the distances in the keys), then one launch that writes the nq x n matrix of the queries' distances to
    the tree's rows in the caller's order, positive infinity where a row is not within `r[0]` (`tree_dense_kernel`):
    the matrix the radius stages read, cut by the tree. Its size is known before the search. It goes to
    `dist_address`: host words, or THE FOLD X WORD of a slot the caller owns (core/fold_x_device.mojo `fold_x_emit`: the
    download, or one device-to-device copy; waited either way). `queries_address`: the caller's host rows or a slot's
    word, nq >= 1 of them. A search whose (query, row) pairs exceed 2**31 - 1 is refused in the radius query's words.
    Answers TREE_RAN_DEVICE.

    LIFETIMES: the walk's buffers are `walk`'s, the answer's is the local; each is named after the wait that ends the
    last launch or copy reading it. UNSAFE OPERATIONS: none beyond the kernel arguments."""
    if queries_address == 0:
        raise Error("mojolearn: internal error (please report it): a tree's dense radius answer reads its queries at an address or a slot")
    var dev = _tree_words(t)
    var ctx = process_ctx[NCA_DEVCTX_SLOT]()
    var none = List[Float32]()
    var walk = _radius_count(ctx, dev, t, scan, none, nq, r, TREE_R_ONE, queries_address)
    _radius_fill(ctx, dev, t, walk, nq, TREE_R_ONE, True, False)
    var ddist = ctx.enqueue_create_buffer[DType.float32](nq * t.n)
    ctx.enqueue_function[tree_dense_kernel](
        walk.hits.unsafe_ptr(), walk.starts.unsafe_ptr(), ddist.unsafe_ptr(), Int32(nq), Int32(t.n),
        grid_dim=_grid(nq), block_dim=TREE_TPB)
    fold_x_emit(ctx, ddist, dist_address, nq * t.n)  # waits
    _ = len(r)  # read by the upload through its address
    _ = ddist^  # written by the launch and read by the copy through its address: named after the wait
    _ = walk^
    _ = dev^
    return TREE_RAN_DEVICE


def space_tree_handed_release(word: Int):
    """A slot of an answer left on the device (THE FOLD X WORD `word`, negative), freed: by its owner, after every
    stage that read it has returned (the store waits for this family's context and drops its reference; a reader's
    queued copy holds its own). 0 or a host address: nothing. Never raises (an owner frees on its error path too; a
    slot the store no longer knows is already gone)."""
    if word >= 0:
        return
    try:
        fold_x_release(process_ctx[NCA_DEVCTX_SLOT](), word)
    except:
        pass


def space_tree_pairs_device(t: SpaceTree, scan: Bool, q: List[Float32], nq: Int, r: List[Float32],
                            mut totals: List[Int64], queries_address: Int = 0, totals_word: Int = 0, bounds_word: Int = 0,
                            ranks_word: Int = 0, few: Int = 0) raises -> Int:
    """`space_tree_pairs` on the device: ONE launch, a thread a query, walking once for all the radii (audit w748a:
    a thread a (query, radius) before), then the rows first held by each radius summed over the queries by two
    integer folds, and the pairs within each of the caller's radii by one more launch. The radii's order is the
    host's few words (`tree_radii_order`); nothing is read back between the launches. `q` holds nq >= 1 rows and
    `r` at least one radius. `queries_address`, when not 0, names the rows instead (`_queries_at`: host rows, or a slot's
    word), and `totals_word`, below 0, is a slot the caller owns, of 2 len(r) words, that takes the int64 totals device to
    device, `totals` then untouched (lane w1024). `bounds_word` and `ranks_word`, below 0: the slots of the `few` radii's order,
    made on the device, in the place of `r` (cluster/tree_ask.mojo `radii_word`). Answers TREE_RAN_DEVICE."""
    var dev = _tree_words(t)
    var m = len(r) if bounds_word == 0 else few
    var bounds = List[Float32]()
    var rank = List[Int32]()
    var ctx = process_ctx[NCA_DEVCTX_SLOT]()
    var dq = _queries_at(ctx, queries_address, nq * t.d) if queries_address != 0 else _queries_up(ctx, q)
    var dbounds = ctx.enqueue_create_buffer[DType.float32](m)
    var drank = ctx.enqueue_create_buffer[DType.int32](m)
    if bounds_word == 0:
        tree_radii_order(t, r, bounds, rank)
        ctx.enqueue_copy(dst_buf=dbounds, src_ptr=bounds.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=drank, src_ptr=rank.unsafe_ptr())
    else:
        fold_x_fill(ctx, dbounds, bounds_word, m)
        fold_x_fill_i32(ctx, drank, ranks_word, m)
    var dfirsts = ctx.enqueue_create_buffer[DType.int32](m * nq)
    # one walk for all the radii reads at most the leaves on every radius' surface, and never more than all of them
    var step = _query_slice(t, nq, min(m * _radius_cells(t, scan), 3 * t.n) + m, False)
    var cell = tree_cell_of(t.metric)
    var launched = False
    comptime for CELL in [0, 112, 113, 114, 115, 116, 117, 119, 190]:
        if cell == CELL:
            var first = 0
            while first < nq:  # driver-loop: over launches of at most `step` queries (one but on Apple)
                var count = min(step, nq - first)
                if first > 0:
                    ctx.synchronize()
                ctx.enqueue_function[tree_pairs_kernel[CELL]](
                    dev.rows.unsafe_ptr(), dev.nodef.unsafe_ptr(), dev.ints.unsafe_ptr(), dq.unsafe_ptr(),
                    dbounds.unsafe_ptr(), dfirsts.unsafe_ptr(), Int32(t.n), Int32(t.d), Int32(t.nodes),
                    Int32(_tree_flags(t, scan)), Int32(t.form), Int32(t.metric), t.p, Int32(nq), Int32(m), Int32(first),
                    grid_dim=_grid(count), block_dim=TREE_TPB)
                first += count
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
    if totals_word < 0:
        # (the int64 words through a float32 view of their buffer: every copy of the store is a byte copy)
        fold_x_store_into(ctx, totals_word, dtotals.create_sub_buffer[DType.float32](0, 2 * m), 2 * m)
    else:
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
    _ = dev^
    return TREE_RAN_DEVICE


def space_tree_density_device(t: SpaceTree, scan: Bool, q: List[Float32], nq: Int, h: Float32, kernel: Int,
                              atol: Float64, rtol: Float64, return_log: Bool, mut dst: List[Float32],
                              less: Float32 = 0.0, queries_address: Int = 0, there: Int = 0) raises -> Int:
    """`space_tree_density` on the device: one launch, a thread a query, on the tree's words where the build left
    them. `there` (lane w1144): below 0 a hand-off slot's word, which takes the answer in `dst`'s place. `q` holds nq >= 1 rows; `queries_address`, when not 0, names them instead (`_queries_at`: the caller's host
    rows, or a hand-off slot; lane w833). `less`: the host column's (a logarithm taken off with the kernel's log norm).
    Answers TREE_RAN_DEVICE."""
    var dev = _tree_words(t)
    var norm = Float32(0.0)
    var absolute = tree_density_cut(t, kernel, h, atol, norm)
    if less != Float32(0.0):
        norm = ftz(norm + less)
    var ctx = process_ctx[NCA_DEVCTX_SLOT]()
    var dq = _queries_at(ctx, queries_address, nq * t.d) if queries_address != 0 else _queries_up(ctx, q)
    var ddst = ctx.enqueue_create_buffer[DType.float32](nq)
    var flags = _tree_flags(t, scan) | (_FLAG_WEIGHTED if t.weighted else 0) | (_FLAG_LOG if return_log else 0)
    # two walks of a query, each of every row at worst (a node inside a kernel's support is read whatever its size)
    var step = _query_slice(t, nq, 2 * t.n, True)
    var cell = tree_cell_of(t.metric)
    var launched = False
    comptime for CELL in [0, 112, 113, 114, 115, 116, 117, 119, 190]:
        if cell == CELL:
            var first = 0
            while first < nq:  # driver-loop: over launches of at most `step` queries (one but on Apple)
                var count = min(step, nq - first)
                if first > 0:
                    ctx.synchronize()
                ctx.enqueue_function[tree_density_kernel[CELL]](
                    dev.rows.unsafe_ptr(), dev.nodef.unsafe_ptr(), dev.ints.unsafe_ptr(), dev.logw.unsafe_ptr(),
                    dq.unsafe_ptr(), ddst.unsafe_ptr(), Int32(t.n), Int32(t.d), Int32(t.nodes), Int32(flags),
                    Int32(t.form), Int32(t.metric), t.p, Int32(nq), h, Int32(kernel), absolute, Float32(rtol), norm,
                    Int32(first), grid_dim=_grid(count), block_dim=TREE_TPB)
                first += count
            launched = True
    if not launched:
        tree_no_cell(t.metric)
    if there < 0:
        fold_x_store_into(ctx, there, ddst, nq)  # (waits)
    else:
        ctx.enqueue_copy(dst_ptr=dst.unsafe_ptr(), src_buf=ddst)
        ctx.synchronize()
    _ = len(q)  # read by the upload through its address
    _ = ddst^  # read by the launch through its address: named after the synchronize
    _ = dq^
    _ = dev^
    return TREE_RAN_DEVICE


def space_tree_scan_density_device(t: SpaceTree, weights: List[Float32], kde_metric: Int, q: List[Float32], nq: Int,
                                   h: Float32, kernel: Int, return_log: Bool, mut dst: List[Float32]) raises -> Int:
    """`space_tree_scan_density` on the device (audit w748a; cluster/space_tree_cells.mojo KERNEL DENSITY, the exact
    sum): KernelDensity's device score body (kde/impl/neighbors/kernel_density.mojo `kde_score_samples_device`: the
    kernels and the order of addition of KernelDensity.score_samples on a GPU) over the tree's rows in the caller's
    order, which the tree's device words hold (`space_tree_index_device`: the caller put them), and the caller's
    `weights` (empty: none; uploaded for this call, as the estimator's own one-shot route uploads them), then a
    launch of `tree_density_exact` in place. `q` holds nq >= 1 rows. Answers TREE_RAN_DEVICE."""
    var dev = _tree_words(t)
    if len(dev.index) == 0:
        raise Error("mojolearn: internal error (please report it): a tree's exact density on the device reads its rows in the caller's order, which "
            + "were not put there")
    var n = t.n
    var d = t.d
    var ctx = process_ctx[NCA_DEVCTX_SLOT]()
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
    kde_score_samples_device(ctx, dev.index[0], dq, dweights, weighted, total, n, nq, d, h, kernel, kde_metric, ddst,
                             trace)
    ctx.enqueue_function[tree_density_exact_kernel](
        ddst.unsafe_ptr(), Int32(nq), log_total, Int32(_FLAG_LOG if return_log else 0), grid_dim=_grid(nq),
        block_dim=TREE_TPB)
    ctx.enqueue_copy(dst_ptr=dst.unsafe_ptr(), src_buf=ddst)
    ctx.synchronize()
    _ = len(q) + len(weights)  # read by the uploads through their addresses
    _ = dq^  # read by the launches through their addresses: named after the synchronize
    _ = dweights^
    _ = ddst^
    _ = dev^
    return TREE_RAN_DEVICE
