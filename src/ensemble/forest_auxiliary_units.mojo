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
from core.soft_f64 import sf64_log
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.philox import uniform_int_host, RNG_STRIDE
from extratrees.checks.pcg_rng import row_sample_seed
from ensemble.host.oob import rf_host_oob_masked, rf_host_oob_multi_masked
from ensemble.host.rf_oracle import host_sampled_rows, host_weight_qcdf
from xtrees.common.weight_compact_host import host_all_unit
from std.memory import unsafe_memcpy
from ensemble.missing_side import MISSING_SIDE_LEFT, missing_is, missing_side  # lane w1101b

@always_inline
def _aux_key(x: Float32) -> UInt32:
    var bits = bitcast[DType.uint32](x)
    if (bits&UInt32(0x7fffffff)) == 0:
        bits = 0
    return ~bits if (bits&UInt32(0x80000000)) != 0 else bits^UInt32(0x80000000)

#: MISSING (lane w1101b; the walk's trailing compile-time parameter, False in every instantiation there was before,
#: whose statements are as they were): the model is a MISSING model (ensemble/missing_side.mojo, THE PREDICTION'S
#: COLUMN WORD: a split node's column word is `4 * column + side`) and the row may hold a NaN: a NaN goes to its
#: node's side, an infinity is refused as before. Chosen once per call by the glue's caller (the request's flag word,
#: bit 1), never per row.
@always_inline
def _forest_auxiliary_row_shared[RF_INPUT: Bool, MISSING: Bool = False](offsets: AuxI32, colid: AuxI32, threshold: AuxF32, left: AuxI32, leaves: AuxF32,
    x: AuxF32, leaf_out: AuxI32, prefix_out: AuxF32, prediction: AuxF32, totals: AuxF32,
    row: Int, features: Int, trees: Int, outputs: Int, emit_leaf: Bool, emit_prefix: Bool, emit_prediction: Bool) -> Bool:
    comptime if MISSING:
        for c in range(features):
            if (bitcast[DType.uint32](x.unsafe_load(row*features+c))&UInt32(0x7fffffff)) == UInt32(0x7f800000):
                return False
    else:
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
            comptime if MISSING:
                c = c >> 2  # the column of the node's word (a negative word stays negative and is refused below)
            if c < 0 or c >= features or child < 1 or child+1 >= limit:
                return False
            var value = x.unsafe_load(row*features+c)
            comptime if RF_INPUT:
                value = ftz(value)
            comptime if MISSING:
                if missing_is(value):  # the node's stored side: the low bits of its column word, read again
                    node = child + (0 if missing_side(colid.unsafe_load(base+node)) == Int32(MISSING_SIDE_LEFT) else 1)
                    steps += 1
                    continue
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
def forest_auxiliary_row[RF_INPUT: Bool, MISSING: Bool = False](offsets: AuxI32, colid: AuxI32, threshold: AuxF32, left: AuxI32, leaves: AuxF32,
    x: AuxF32, leaf_out: AuxI32, prefix_out: AuxF32, prediction: AuxF32, totals: AuxF32,
    row: Int, features: Int, trees: Int, outputs: Int, emit_leaf: Bool, emit_prefix: Bool, emit_prediction: Bool) -> Bool:
    # TOMBSTONE: MOJOLEARN_TREES_T39_AUXILIARY_WALK (IDENTICAL opt-in one shared walk for every requested auxiliary output; no A/B recorded) deleted 2026-11-15 by lane/expdel2-03-base; code recoverable at 96ee21ad13.
    # Restore: git apply experiments/removed/MOJOLEARN_TREES_T39_AUXILIARY_WALK.patch; record in docs/TOMBSTONES.md.
    # Requested output consumers perform independent incumbent ordered walks.
    # Prefix p repeats the first p+1 trees. No output-only work is fabricated.
    if emit_leaf:
        if not _forest_auxiliary_row_shared[RF_INPUT, MISSING](offsets, colid, threshold, left, leaves, x, leaf_out, prefix_out, prediction,
            totals, row, features, trees, outputs, True, False, False):
            return False
    if emit_prefix:
        for prefix in range(trees):
            var target = prefix_out.unsafe_offset((row*trees+prefix-row)*outputs)
            if not _forest_auxiliary_row_shared[RF_INPUT, MISSING](offsets, colid, threshold, left, leaves, x, leaf_out, prefix_out, target,
                totals, row, features, prefix+1, outputs, False, False, True):
                return False
    if emit_prediction:
        if not _forest_auxiliary_row_shared[RF_INPUT, MISSING](offsets, colid, threshold, left, leaves, x, leaf_out, prefix_out, prediction,
            totals, row, features, trees, outputs, False, False, True):
            return False
    return True


def _forest_auxiliary_host_missing(forest: List[Int], x: Int, leaf_out: Int, prefix_out: Int, pred_out: Int,
                                   totals: AuxF32, rows: Int, features: Int, trees: Int, outputs: Int,
                                   rf_input: Bool) raises:
    """(lane w1101b) `forest_auxiliary_host`'s rows for a MISSING model: the walk's MISSING instantiation, the input
    convention chosen once per row task. The rows are independent (each writes its own slots of the outputs and of
    `totals`), so they run in contiguous tasks across the host's cores."""
    var tasks = max(host_predict_task_count_work(rows, rows * trees), 1)
    var chunk = host_predict_chunk(rows, tasks)
    var failed = List[Int](length=tasks, fill=0)
    var failed_at = MutPointer[Int, MutAnyOrigin](unsafe_from_address=Int(failed.unsafe_ptr()))
    var offsets = AuxI32(unsafe_from_address=forest[0])
    var colid = AuxI32(unsafe_from_address=forest[1])
    var threshold = AuxF32(unsafe_from_address=forest[2])
    var left = AuxI32(unsafe_from_address=forest[3])
    var leaves = AuxF32(unsafe_from_address=forest[4])
    var rows_at = AuxF32(unsafe_from_address=x)
    var leaf_at = AuxI32(unsafe_from_address=leaf_out)
    var prefix_at = AuxF32(unsafe_from_address=prefix_out)
    var pred_at = AuxF32(unsafe_from_address=pred_out)
    var emit_leaf = leaf_out != 0
    var emit_prefix = prefix_out != 0
    var emit_pred = pred_out != 0

    def task(unit: Int) {imm failed_at, imm offsets, imm colid, imm threshold, imm left, imm leaves, imm rows_at,
                         imm leaf_at, imm prefix_at, imm pred_at, imm totals, imm chunk, imm rows, imm features,
                         imm trees, imm outputs, imm rf_input, imm emit_leaf, imm emit_prefix, imm emit_pred}:
        var ok = True
        if rf_input:
            for r in range(unit * chunk, min((unit + 1) * chunk, rows)):  # native data loop (one host task's rows)
                if not forest_auxiliary_row[True, True](offsets, colid, threshold, left, leaves, rows_at, leaf_at,
                        prefix_at, pred_at, totals, r, features, trees, outputs, emit_leaf, emit_prefix, emit_pred):
                    ok = False
        else:
            for r in range(unit * chunk, min((unit + 1) * chunk, rows)):  # native data loop (one host task's rows)
                if not forest_auxiliary_row[False, True](offsets, colid, threshold, left, leaves, rows_at, leaf_at,
                        prefix_at, pred_at, totals, r, features, trees, outputs, emit_leaf, emit_prefix, emit_pred):
                    ok = False
        if not ok:
            failed_at[unsafe_offset=unit] = 1

    host_parallelize(task, tasks)
    for t in range(tasks):  # small-loop(the tasks)
        if failed[t] != 0:
            raise Error("forest auxiliary outputs require valid finite trees and input")


def forest_auxiliary_host(forest: List[Int], x: Int, leaf_out: Int, prefix_out: Int, pred_out: Int,
                          rows: Int, features: Int, trees: Int, outputs: Int, rf_input: Bool,
                          missing: Bool = False) raises:
    var sums = List[Float32](length=max(1, rows*outputs if prefix_out != 0 or pred_out != 0 else 1), fill=0)
    var totals = sums.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    if missing:
        # (lane w1101b) a MISSING model's rows (one compare a call): the walk's missing form, across the host's cores
        _forest_auxiliary_host_missing(forest, x, leaf_out, prefix_out, pred_out, totals, rows, features, trees,
                                       outputs, rf_input)
        _ = sums^  # written only through `totals`, by the tasks above
        return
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
        node = Int(parent[unsafe_offset=lo + node])
    return n


@always_inline
def forest_path_write(parent: AuxI32, lo: Int, leaf: Int, depth: Int, columns: AuxI64, at: Int):
    """The path's `depth` node columns, root first, into columns[at .. at + depth)."""
    var node = leaf
    var k = at + depth - 1
    while node >= 0:
        columns[unsafe_offset=k] = Int64(lo + node)
        k -= 1
        node = Int(parent[unsafe_offset=lo + node])


def forest_decision_path_host(forest: List[Int], parent: Int, x: Int, rows: Int, features: Int, trees: Int,
                              outputs: Int, rf_input: Bool, phase: Int, starts: Int, columns: Int,
                              missing: Bool = False) raises:
    """The host column's decision_path (the section note): the leaves by `forest_auxiliary_host`, then phase
    FOREST_PATH_STARTS the row starts (`starts`, rows + 1 int64, the running sum serial by nature) or
    FOREST_PATH_COLUMNS the columns (`columns`, the row starts read back from `starts`). `missing` (lane w1101b):
    `forest_auxiliary_host`'s."""
    if rows == 0:
        return
    var leaves = List[Int32](length=rows * trees, fill=Int32(0))
    forest_auxiliary_host(forest, x, Int(leaves.unsafe_ptr()), 0, 0, rows, features, trees, outputs, rf_input,
                          missing)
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
                    n += forest_path_length(up, Int(first[unsafe_offset=t]), Int(leaf_of[unsafe_offset=r * trees + t]))
                row_starts[unsafe_offset=r + 1] = Int64(n)
            else:
                var out = AuxI64(unsafe_from_address=columns_p)
                var at = Int(row_starts[unsafe_offset=r])
                for t in range(trees):  # small-loop(the trees of one row)
                    var lo = Int(first[unsafe_offset=t])
                    var leaf = Int(leaf_of[unsafe_offset=r * trees + t])
                    var depth = forest_path_length(up, lo, leaf)
                    forest_path_write(up, lo, leaf, depth, out, at)
                    at += depth

    host_parallelize(task, tasks)
    if phase_starts:
        row_starts[unsafe_offset=0] = 0
        for r in range(rows):  # native data loop (the running sum of the row counts: serial by nature)
            row_starts[unsafe_offset=r + 1] += row_starts[unsafe_offset=r]
    _ = len(leaves)


# ---- PREDICT_LOG_PROBA (lane w520-s4a): the natural log of a classifier's float64 probabilities, in soft binary64
# (core/soft_f64.mojo `sf64_log`: integer arithmetic, so every vendor, Apple's included, and every CPU write the same
# words; log 0 is -inf). The device (`forest_log_proba_device`) and the host column call this body. The probabilities
# are read and written as their uint64 binary64 words (lane w520-s4b): no float64 value exists in the body, so the
# Apple kernel compiles (Metal has no float64) and every column writes the same words.


@always_inline
def forest_log_word(p: UInt64) -> UInt64:
    return sf64_log(p)


def forest_log_proba_host(buf: Int, n: Int):
    """In place over n float64 words (read as their uint64 bits), contiguous ranges across the host workers."""
    var values = MutPointer[UInt64, MutAnyOrigin](unsafe_from_address=buf)
    var tasks = host_predict_task_count_work(n, 64 * n)
    var chunk = host_predict_chunk(n, tasks)

    def task(unit: Int) {imm values, imm chunk, imm n}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # native data loop (one host task's words)
            values[unsafe_offset=i] = forest_log_word(values[unsafe_offset=i])

    host_parallelize(task, tasks)


# ---- THE EXTRATREES OUT-OF-BAG PASS (lane w520-s4a, XT_FOREST_ET_OOB): ExtraTrees(bootstrap=True, oob_score=True)'s
# oob_decision_function_ / oob_prediction_ and oob_score_, after the fit, over the flat forest it exported. The in-bag
# masks are the ExtraTrees fit's own draws regenerated from its seed (`randomforest.cuh` `get_row_sample`: Philox
# `uniformInt` under `row_sample_seed(seed, tree)` with the pinned stride, extratrees/impl/randomforest/randomforest.mojo
# `row_sample_for_host`, bit-identical to the device draw the builder fills); the outputs and the score are the RF
# out-of-bag body's (ensemble/host/oob.mojo `rf_host_oob_masked` here, ensemble/oob_device.mojo's kernels on the
# device): one body for both forests. Nothing is kept per fit.
#
# THE RANDOM FOREST'S DRAWS (lane w707a): a RandomForest's out-of-bag outputs are formed inside the image's fit from the
# trees it grows; where the forest is not that fit's (trees added by warm_start, trees pruned by ccp_alpha, no tree
# grown at all, a weighted regressor) this pass runs after the fit instead, over the final trees, with the RF fit's own
# in-bag rows regenerated: Philox `uniformInt` under the tree's hashed seed (ensemble/randomforest.mojo `RowSampler`,
# ensemble/host/rf_oracle.mojo `host_sampled_rows`), or for a weighted bootstrap the integer weight CDF's draws; all-one
# weights draw unweighted, as the fit does. `ForestOobDraws.n_outputs` >= 2 is a multi-output forest of either layout.


struct ForestOobDraws(Copyable, Movable):
    """Whose in-bag draws the out-of-bag pass regenerates, and the forest's outputs."""

    #: random_state and the first tree's index
    var seed: UInt64
    var tree_start: Int
    #: the rows a tree draws: a count, 0 for every row
    var max_samples: Int
    #: the RF layout's draws (False: the ExtraTrees fit's)
    var rf: Bool
    #: the RF weighted bootstrap's `rows` float32 weights, 0 for none
    var weights: Int
    #: 1, or a multi-output forest's outputs, each of `stride` leaf planes (a regressor's stride is 1)
    var n_outputs: Int
    var stride: Int
    #: (lane w1101b) the forest handed with these draws is a MISSING model (ensemble/missing_side.mojo, THE
    #: PREDICTION'S COLUMN WORD) and the rows may hold a NaN: the pass's walk is its MISSING compile-time form, chosen
    #: once per call (bit 1 of the request's row-order word). False for every other pass.
    var missing: Bool

    def __init__(out self, seed: UInt64, tree_start: Int, max_samples: Int):
        self.seed = seed
        self.tree_start = tree_start
        self.max_samples = max_samples
        self.rf = False
        self.weights = 0
        self.n_outputs = 1
        self.stride = 1
        self.missing = False


def forest_et_oob_sampled(rows: Int, max_samples: Int) -> Int:
    """The rows a bootstrap tree draws: `max_samples` (a count) or every row (0), as `resolve_n_sampled_rows`."""
    return rows if max_samples <= 0 else max_samples


def _rf_oob_masks_host(masks: Int, trees: Int, rows: Int, sampled: Int, draws: ForestOobDraws):
    """The RF fit's in-bag masks (trees x rows bytes): `rf_host_oob`'s draws from tree index `draws.tree_start` on, the
    trees split over the host workers."""
    var cdf = List[UInt64]()
    if draws.weights != 0:
        var given = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=draws.weights)
        var weights = List[Float32](length=rows, fill=Float32(0))
        unsafe_memcpy(dest=weights.unsafe_ptr(), src=given, count=rows)
        if not host_all_unit(weights):
            cdf = host_weight_qcdf(weights, rows)
    var mp = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=masks)
    var tasks = host_predict_task_count_work(trees, trees * sampled)
    var chunk = host_predict_chunk(trees, tasks)
    var seed = draws.seed
    var tree_start = draws.tree_start

    def mark_rf(task: Int) {imm mp, imm chunk, imm trees, imm rows, imm sampled, imm seed, imm tree_start, imm cdf}:
        for tree in range(task * chunk, min((task + 1) * chunk, trees)):  # native data loop (trees)
            try:
                var draw = host_sampled_rows(seed, tree_start + tree, True, rows, sampled, weight_qcdf=cdf)
                for i in range(len(draw)):  # native data loop (one tree's draw)
                    mp[unsafe_offset=tree * rows + Int(draw[i])] = UInt8(1)
            except:
                pass  # the draw raises only for rows == 0, refused before the pass

    host_parallelize(mark_rf, tasks)
    _ = len(cdf)


def forest_et_oob_host(forest: List[Int], trees: Int, outputs: Int, x: Int, rows: Int, cols: Int, classifier: Bool,
                       y: Int, draws: ForestOobDraws, row_major: Bool, dst: Int, score: Int) raises -> Int:
    """The pass on the host column: the masks (the draws split over the host workers by tree), then
    `rf_host_oob_masked` (`rf_host_oob_multi_masked` for a multi-output forest) over X in either order. Answers the
    valid rows."""
    var sampled = forest_et_oob_sampled(rows, draws.max_samples)
    var seed = draws.seed
    var tree_start = draws.tree_start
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
                    mp[unsafe_offset=tree * rows + Int(draw[i])] = UInt8(1)
            except:
                pass  # the draw raises only for rows == 0, refused before the fit

    if draws.rf:
        _rf_oob_masks_host(Int(masks.unsafe_ptr()), trees, rows, sampled, draws)
    else:
        host_parallelize(mark, tasks)
    var valid: Int
    if draws.missing:
        # (lane w1101b) a MISSING model and rows that may hold a NaN: the same bodies' MISSING instantiation
        if draws.n_outputs > 1:
            if classifier:
                valid = rf_host_oob_multi_masked[True, True](forest[0], forest[1], forest[2], forest[3], forest[4],
                    trees, Int(masks.unsafe_ptr()), x, row_major, y, rows, cols, dst, score, draws.n_outputs,
                    draws.stride)
            else:
                valid = rf_host_oob_multi_masked[False, True](forest[0], forest[1], forest[2], forest[3], forest[4],
                    trees, Int(masks.unsafe_ptr()), x, row_major, y, rows, cols, dst, score, draws.n_outputs,
                    draws.stride)
        elif classifier:
            valid = rf_host_oob_masked[True, True](forest[0], forest[1], forest[2], forest[3], forest[4], trees,
                outputs, Int(masks.unsafe_ptr()), x, row_major, y, rows, cols, dst, score)
        else:
            valid = rf_host_oob_masked[False, True](forest[0], forest[1], forest[2], forest[3], forest[4], trees,
                outputs, Int(masks.unsafe_ptr()), x, row_major, y, rows, cols, dst, score)
    elif draws.n_outputs > 1:
        if classifier:
            valid = rf_host_oob_multi_masked[True](forest[0], forest[1], forest[2], forest[3], forest[4], trees,
                Int(masks.unsafe_ptr()), x, row_major, y, rows, cols, dst, score, draws.n_outputs, draws.stride)
        else:
            valid = rf_host_oob_multi_masked[False](forest[0], forest[1], forest[2], forest[3], forest[4], trees,
                Int(masks.unsafe_ptr()), x, row_major, y, rows, cols, dst, score, draws.n_outputs, draws.stride)
    elif classifier:
        valid = rf_host_oob_masked[True](forest[0], forest[1], forest[2], forest[3], forest[4], trees, outputs,
            Int(masks.unsafe_ptr()), x, row_major, y, rows, cols, dst, score)
    else:
        valid = rf_host_oob_masked[False](forest[0], forest[1], forest[2], forest[3], forest[4], trees, outputs,
            Int(masks.unsafe_ptr()), x, row_major, y, rows, cols, dst, score)
    _ = len(masks)
    return valid
