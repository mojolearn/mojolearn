# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Exact auxiliary-output walk, shared by host and every GPU column.
Prefix contract: strict tree-order sum / number of trees in that prefix.
Outputs are row-major. A zero output address requests no allocation/write.
"""
from std.memory import bitcast
from checks.numerics import ftz, identical_div

comptime AuxI32 = MutPointer[Int32, MutAnyOrigin]
comptime AuxF32 = MutPointer[Float32, MutAnyOrigin]
# (lane w520-s4a) the later bodies' imports, kept below the header the fault arms' hunks read
from core.host_parallel import host_parallelize
from core.soft_f64 import sf64_log, sf64_add, sf64_mul, sf64_div, sf64_from_f32, SF64_ONE
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.philox import uniform_int_host, RNG_STRIDE
from extratrees.checks.pcg_rng import row_sample_seed
from ensemble.host.oob import rf_host_oob_masked

@always_inline
def _aux_key(x: Float32) -> UInt32:
    var bits = bitcast[DType.uint32](x)
    if (bits&UInt32(0x7fffffff)) == 0:
        bits = 0
    return ~bits if (bits&UInt32(0x80000000)) != 0 else bits^UInt32(0x80000000)

@always_inline
def _forest_auxiliary_row_shared[RF_INPUT: Bool](offsets: AuxI32, colid: AuxI32, threshold: AuxF32, left: AuxI32, leaves: AuxF32,
    x: AuxF32, leaf_out: AuxI32, prefix_out: AuxF32, prediction: AuxF32, totals: AuxF32,
    row: Int, features: Int, trees: Int, outputs: Int, emit_leaf: Bool, emit_prefix: Bool, emit_prediction: Bool) -> Bool:
    for c in range(features):
        if (bitcast[DType.uint32](x.unsafe_load(row*features+c))&UInt32(0x7f800000)) == UInt32(0x7f800000):
            return False
    if emit_prefix or emit_prediction:
        for c in range(outputs):
            totals.unsafe_store(row*outputs+c, Float32(0))
    for t in range(trees):
        var base = Int(offsets.unsafe_load(t))
        var limit = Int(offsets.unsafe_load(t+1))-base
        var node = 0
        var steps = 0
        while True:
            if node < 0 or node >= limit or steps > limit:
                return False
            var child = Int(left.unsafe_load(base+node))
            if child == -1:
                break
            var c = Int(colid.unsafe_load(base+node))
            if c < 0 or c >= features or child < 1 or child+1 >= limit:
                return False
            var value = x.unsafe_load(row*features+c)
            comptime if RF_INPUT:
                value = ftz(value)
            node = child + (0 if _aux_key(value) <= _aux_key(threshold.unsafe_load(base+node)) else 1)
            steps += 1
        if emit_leaf:
            leaf_out.unsafe_store(row*trees+t, Int32(node))
        if emit_prefix or emit_prediction:
            for c in range(outputs):
                var value = leaves.unsafe_load((base+node)*outputs+c)
                var total = ftz(ftz(totals.unsafe_load(row*outputs+c))+ftz(value))
                totals.unsafe_store(row*outputs+c, total)
                var mean = ftz(identical_div(ftz(total), Float32(t+1)))
                if (bitcast[DType.uint32](mean)&UInt32(0x7f800000)) == UInt32(0x7f800000):
                    return False
                if emit_prefix:
                    prefix_out.unsafe_store((row*trees+t)*outputs+c, mean)
                if emit_prediction and t == trees-1:
                    prediction.unsafe_store(row*outputs+c, mean)
    return True


@always_inline
def forest_auxiliary_row[RF_INPUT: Bool](offsets: AuxI32, colid: AuxI32, threshold: AuxF32, left: AuxI32, leaves: AuxF32,
    x: AuxF32, leaf_out: AuxI32, prefix_out: AuxF32, prediction: AuxF32, totals: AuxF32,
    row: Int, features: Int, trees: Int, outputs: Int, emit_leaf: Bool, emit_prefix: Bool, emit_prediction: Bool) -> Bool:
    # TOMBSTONE: MOJOLEARN_TREES_T39_AUXILIARY_WALK (IDENTICAL opt-in one shared walk for every requested auxiliary output; no A/B recorded) deleted 2026-11-15 by lane/expdel2-03-base; code recoverable at 96ee21ad13.
    # Restore: git apply experiments/removed/MOJOLEARN_TREES_T39_AUXILIARY_WALK.patch; record in docs/TOMBSTONES.md.
    # Requested output consumers perform independent incumbent ordered walks.
    # Prefix p repeats the first p+1 trees. No output-only work is fabricated.
    if emit_leaf:
        if not _forest_auxiliary_row_shared[RF_INPUT](offsets, colid, threshold, left, leaves, x, leaf_out, prefix_out, prediction,
            totals, row, features, trees, outputs, True, False, False):
            return False
    if emit_prefix:
        for prefix in range(trees):
            var target = prefix_out.unsafe_offset((row*trees+prefix-row)*outputs)
            if not _forest_auxiliary_row_shared[RF_INPUT](offsets, colid, threshold, left, leaves, x, leaf_out, prefix_out, target,
                totals, row, features, prefix+1, outputs, False, False, True):
                return False
    if emit_prediction:
        if not _forest_auxiliary_row_shared[RF_INPUT](offsets, colid, threshold, left, leaves, x, leaf_out, prefix_out, prediction,
            totals, row, features, trees, outputs, False, False, True):
            return False
    return True


def forest_auxiliary_host(forest: List[Int], x: Int, leaf_out: Int, prefix_out: Int, pred_out: Int,
                          rows: Int, features: Int, trees: Int, outputs: Int, rf_input: Bool) raises:
    var sums = List[Float32](length=max(1, rows*outputs if prefix_out != 0 or pred_out != 0 else 1), fill=0)
    var totals = sums.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    for r in range(rows):
        var ok = True
        if rf_input:
            ok = forest_auxiliary_row[True](AuxI32(unsafe_from_address=forest[0]), AuxI32(unsafe_from_address=forest[1]),
                AuxF32(unsafe_from_address=forest[2]), AuxI32(unsafe_from_address=forest[3]), AuxF32(unsafe_from_address=forest[4]),
                AuxF32(unsafe_from_address=x), AuxI32(unsafe_from_address=leaf_out), AuxF32(unsafe_from_address=prefix_out),
                AuxF32(unsafe_from_address=pred_out), totals, r, features, trees, outputs, leaf_out!=0, prefix_out!=0, pred_out!=0)
        else:
            ok = forest_auxiliary_row[False](AuxI32(unsafe_from_address=forest[0]), AuxI32(unsafe_from_address=forest[1]),
                AuxF32(unsafe_from_address=forest[2]), AuxI32(unsafe_from_address=forest[3]), AuxF32(unsafe_from_address=forest[4]),
                AuxF32(unsafe_from_address=x), AuxI32(unsafe_from_address=leaf_out), AuxF32(unsafe_from_address=prefix_out),
                AuxF32(unsafe_from_address=pred_out), totals, r, features, trees, outputs, leaf_out!=0, prefix_out!=0, pred_out!=0)
        if not ok:
            raise Error("forest auxiliary outputs require valid finite trees and input")
    _ = sums^  # segfaults-4: written only through `totals`; keep it alive past the row loop


# ---- DECISION PATH (lane w520-s4a): scikit-learn's decision_path of a flat forest, the CSR indicator of the nodes each
# row passes through, root first within each tree, a tree's node columns from its `offsets` start. The one body of the
# device (ensemble/forest_auxiliary_device.mojo `forest_decision_path_device`) and the host column
# (`forest_decision_path_host`): a row's path through tree t is its leaf (the traversal `forest_auxiliary_row`
# reaches) and the leaf's ancestors in the parent table the caller builds once from left_child (a driver pass over
# the model's nodes).
comptime AuxI64 = MutPointer[Int64, MutAnyOrigin]
#: the two phases of one decision_path: the row starts (indptr, rows + 1 int64 words), then the columns (indices)
comptime FOREST_PATH_STARTS = 0
comptime FOREST_PATH_COLUMNS = 1


@always_inline
def forest_path_length(parent: AuxI32, lo: Int, leaf: Int) -> Int:
    """The nodes of a path from tree-local node `leaf` up to its root (the tree's nodes start at `lo`)."""
    var n = 0
    var node = leaf
    while node >= 0:
        n += 1
        node = Int(parent[lo + node])
    return n


@always_inline
def forest_path_write(parent: AuxI32, lo: Int, leaf: Int, depth: Int, columns: AuxI64, at: Int):
    """The path's `depth` node columns, root first, into columns[at .. at + depth)."""
    var node = leaf
    var k = at + depth - 1
    while node >= 0:
        columns[k] = Int64(lo + node)
        k -= 1
        node = Int(parent[lo + node])


def forest_decision_path_host(forest: List[Int], parent: Int, x: Int, rows: Int, features: Int, trees: Int,
                              outputs: Int, rf_input: Bool, phase: Int, starts: Int, columns: Int) raises:
    """The host column's decision_path (the section note): the leaves by `forest_auxiliary_host`, then phase
    FOREST_PATH_STARTS the row starts (`starts`, rows + 1 int64, the running sum serial by nature) or
    FOREST_PATH_COLUMNS the columns (`columns`, the row starts read back from `starts`)."""
    if rows == 0:
        return
    var leaves = List[Int32](length=rows * trees, fill=Int32(0))
    forest_auxiliary_host(forest, x, Int(leaves.unsafe_ptr()), 0, 0, rows, features, trees, outputs, rf_input)
    var up = AuxI32(unsafe_from_address=parent)
    var first = AuxI32(unsafe_from_address=forest[0])
    var row_starts = AuxI64(unsafe_from_address=starts)
    var leaf_of = leaves.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var tasks = host_predict_task_count_work(rows, rows * trees)
    var chunk = host_predict_chunk(rows, tasks)
    var columns_p = columns
    var phase_starts = phase == FOREST_PATH_STARTS

    def task(unit: Int) {imm up, imm first, imm row_starts, imm leaf_of, imm chunk, imm rows, imm trees, imm columns_p,
                         imm phase_starts}:
        for r in range(unit * chunk, min((unit + 1) * chunk, rows)):  # native data loop (one host task's rows)
            if phase_starts:
                var n = 0
                for t in range(trees):  # small-loop(the trees of one row)
                    n += forest_path_length(up, Int(first[t]), Int(leaf_of[r * trees + t]))
                row_starts[r + 1] = Int64(n)
            else:
                var out = AuxI64(unsafe_from_address=columns_p)
                var at = Int(row_starts[r])
                for t in range(trees):  # small-loop(the trees of one row)
                    var lo = Int(first[t])
                    var leaf = Int(leaf_of[r * trees + t])
                    var depth = forest_path_length(up, lo, leaf)
                    forest_path_write(up, lo, leaf, depth, out, at)
                    at += depth

    host_parallelize(task, tasks)
    if phase_starts:
        row_starts[0] = 0
        for r in range(rows):  # native data loop (the running sum of the row counts: serial by nature)
            row_starts[r + 1] += row_starts[r]
    _ = len(leaves)


# ---- PREDICT_LOG_PROBA (lane w520-s4a): the natural log of a classifier's float64 probabilities, in soft binary64
# (core/soft_f64.mojo `sf64_log`: integer arithmetic, so every vendor, Apple's included, and every CPU write the same
# words; log 0 is -inf). The device (`forest_log_proba_device`) and the host column call this body.


@always_inline
def forest_log_word(p: Float64) -> Float64:
    return bitcast[DType.float64](sf64_log(bitcast[DType.uint64](p)))


def forest_log_proba_host(buf: Int, n: Int):
    """In place over n float64 words, contiguous ranges across the host workers."""
    var values = MutPointer[Float64, MutAnyOrigin](unsafe_from_address=buf)
    var tasks = host_predict_task_count_work(n, 64 * n)
    var chunk = host_predict_chunk(n, tasks)

    def task(unit: Int) {imm values, imm chunk, imm n}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # native data loop (one host task's words)
            values[i] = forest_log_word(values[i])

    host_parallelize(task, tasks)


# ---- THE EXTRATREES OUT-OF-BAG PASS (lane w520-s4a, XT_FOREST_ET_OOB): ExtraTrees(bootstrap=True, oob_score=True)'s
# oob_decision_function_ / oob_prediction_ and oob_score_, after the fit, over the flat forest it exported. The in-bag
# masks are the ExtraTrees fit's own draws regenerated from its seed (`randomforest.cuh` `get_row_sample`: Philox
# `uniformInt` under `row_sample_seed(seed, tree)` with the pinned stride, extratrees/impl/randomforest/randomforest.mojo
# `row_sample_for_host`, bit-identical to the device draw the builder fills); the outputs and the score are the RF
# out-of-bag body's (ensemble/host/oob.mojo `rf_host_oob_masked` here, ensemble/oob_device.mojo's kernels on the
# device): one body for both forests. Nothing is kept per fit.


def forest_et_oob_sampled(rows: Int, max_samples: Int) -> Int:
    """The rows a bootstrap tree draws: `max_samples` (a count) or every row (0), as `resolve_n_sampled_rows`."""
    return rows if max_samples <= 0 else max_samples


def forest_et_oob_host(forest: List[Int], trees: Int, outputs: Int, x: Int, rows: Int, cols: Int, classifier: Bool,
                       y: Int, seed: UInt64, tree_start: Int, max_samples: Int, row_major: Bool, out: Int,
                       score: Int) raises -> Int:
    """The pass on the host column: the masks (the draws split over the host workers by tree), then
    `rf_host_oob_masked` over row-major X. Answers the valid rows."""
    var sampled = forest_et_oob_sampled(rows, max_samples)
    var masks = List[UInt8](length=max(trees * rows, 1), fill=UInt8(0))
    var mp = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(masks.unsafe_ptr()))
    var tasks = host_predict_task_count_work(trees, trees * sampled)
    var chunk = host_predict_chunk(trees, tasks)

    def mark(task: Int) {imm mp, imm chunk, imm trees, imm rows, imm sampled, imm seed, imm tree_start}:
        for tree in range(task * chunk, min((task + 1) * chunk, trees)):  # native data loop (trees)
            try:
                var draw = uniform_int_host(UInt64(Int(row_sample_seed(seed, Int32(tree_start + tree)))), UInt64(0),
                                            RNG_STRIDE, sampled, Int32(0), Int32(rows))
                for i in range(len(draw)):  # native data loop (one tree's draw)
                    mp[tree * rows + Int(draw[i])] = UInt8(1)
            except:
                pass  # the draw raises only for rows == 0, refused before the fit

    host_parallelize(mark, tasks)
    var valid: Int
    if classifier:
        valid = rf_host_oob_masked[True](forest[0], forest[1], forest[2], forest[3], forest[4], trees, outputs,
            Int(masks.unsafe_ptr()), x, row_major, y, rows, cols, out, score)
    else:
        valid = rf_host_oob_masked[False](forest[0], forest[1], forest[2], forest[3], forest[4], trees, outputs,
            Int(masks.unsafe_ptr()), x, row_major, y, rows, cols, out, score)
    _ = len(masks)
    return valid


# ---- A DECISION TREE'S NODE MOMENTS (lane w520-s4a, XT_TREE_NODE_MOMENTS): for tree_'s impurity, value and weighted
# sample counts. The builders keep each node's row count and each leaf's value, not the second moment a regressor's
# impurity needs, so a DecisionTree fit (one tree: the cost of one walk of the training rows and one stable sort of
# their leaves) ends with each LEAF's FOREST_MOMENTS words (`forest_moments_add`) in binary64 (soft binary64: every vendor and
# the host column the same words), summed over the leaf's rows in increasing row order; inner nodes stay zero and
# tree_ folds them up at its first read (ensemble/forest_member_run.mojo `_tree_arrays`). A classifier passes no y.
comptime FOREST_MOMENTS = 7


@always_inline
def forest_tree_leaf(colid: AuxI32, quesval: AuxF32, left: AuxI32, x: AuxF32, r: Int, rows: Int,
                     cols: Int, row_major: Bool) -> Int:
    """Row r's leaf in tree 0 (`ftz(x) <= quesval` goes left, right is left + 1, a leaf has left -1)."""
    var node = 0
    var child = Int(left[0])
    while child != -1:
        var c = Int(colid[node])
        var v = x[r * cols + c] if row_major else x[c * rows + r]
        node = child if ftz(v) <= quesval[node] else child + 1
        child = Int(left[node])
    return node


@always_inline
def forest_moments_add(out: MutPointer[UInt64, MutAnyOrigin], at: Int, w: Float32, y: Float32):
    """One row into a leaf's seven binary64 words (soft binary64): rows += 1, sum w, sum w y, sum w y^2, and for a
    positive y the deviance criteria's terms sum w y ln y (poisson), sum w ln y (gamma), sum w / y
    (inverse_gaussian)."""
    out[at] = sf64_add(out[at], SF64_ONE)
    var wv = sf64_from_f32(w)
    var yv = sf64_from_f32(y)
    out[at + 1] = sf64_add(out[at + 1], wv)
    var wy = sf64_mul(wv, yv)
    out[at + 2] = sf64_add(out[at + 2], wy)
    out[at + 3] = sf64_add(out[at + 3], sf64_mul(wy, yv))
    if y > Float32(0):
        var ly = sf64_log(yv)
        out[at + 4] = sf64_add(out[at + 4], sf64_mul(wy, ly))
        out[at + 5] = sf64_add(out[at + 5], sf64_mul(wv, ly))
        out[at + 6] = sf64_add(out[at + 6], sf64_div(wv, yv))


def forest_tree_moments_host(forest: List[Int], x: Int, rows: Int, cols: Int, nodes: Int, row_major: Bool, y: Int,
                             w: Int, out: Int) raises:
    """The node moments on the host column: each row's leaf (rows over the host workers), the rows grouped by leaf in
    increasing row order (a counting sort, stable), then each leaf's sums in that order (leaves over the host
    workers). `out` holds nodes x FOREST_MOMENTS float64 words, zeroed here."""
    var col = AuxI32(unsafe_from_address=forest[1])
    var q = AuxF32(unsafe_from_address=forest[2])
    var lft = AuxI32(unsafe_from_address=forest[3])
    var xp = AuxF32(unsafe_from_address=x)
    var leaf = List[Int32](length=max(rows, 1), fill=Int32(0))
    var lp = leaf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var tasks = host_predict_task_count_work(rows, rows)
    var chunk = host_predict_chunk(rows, tasks)

    def walk(task: Int) {imm lp, imm col, imm q, imm lft, imm xp, imm chunk, imm rows, imm cols, imm row_major}:
        for r in range(task * chunk, min((task + 1) * chunk, rows)):  # native data loop (this task's rows)
            lp[r] = Int32(forest_tree_leaf(col, q, lft, xp, r, rows, cols, row_major))

    host_parallelize(walk, tasks)
    var starts = List[Int](length=nodes + 1, fill=0)
    for r in range(rows):  # native data loop (the leaves' row counts: the counting sort, host column)
        starts[Int(leaf[r]) + 1] += 1
    for k in range(nodes):  # small-loop(the tree's nodes: the prefix of the counts)
        starts[k + 1] += starts[k]
    var order = List[Int32](length=max(rows, 1), fill=Int32(0))
    var fill = starts.copy()
    for r in range(rows):  # native data loop (the stable placement: increasing rows within a leaf)
        order[fill[Int(leaf[r])]] = Int32(r)
        fill[Int(leaf[r])] += 1
    var op = MutPointer[UInt64, MutAnyOrigin](unsafe_from_address=out)
    for i in range(nodes * FOREST_MOMENTS):  # small-loop(the tree's nodes x FOREST_MOMENTS words, zeroed)
        op[i] = UInt64(0)
    var sp = starts.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var orp = order.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var yp = AuxF32(unsafe_from_address=y)
    var wp = AuxF32(unsafe_from_address=w)
    var has_y = y != 0
    var has_w = w != 0
    var node_tasks = host_predict_task_count_work(nodes, rows)
    var node_chunk = host_predict_chunk(nodes, node_tasks)

    def sums(task: Int) {imm op, imm sp, imm orp, imm yp, imm wp, imm has_y, imm has_w, imm node_chunk, imm nodes}:
        for k in range(task * node_chunk, min((task + 1) * node_chunk, nodes)):  # native data loop (nodes)
            for j in range(sp[k], sp[k + 1]):  # native data loop (the leaf's rows, increasing)
                var r = Int(orp[j])
                forest_moments_add(op, k * FOREST_MOMENTS, wp[r] if has_w else Float32(1.0),
                                   yp[r] if has_y else Float32(0.0))

    host_parallelize(sums, node_tasks)
    _ = len(leaf)
    _ = len(starts)
    _ = len(order)
