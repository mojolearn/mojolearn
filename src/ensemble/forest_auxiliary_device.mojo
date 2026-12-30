# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""T39 combined apply, mean-prefix and final prediction production boundary.
Default OFF. NOT COMPILED — NOT TESTED — IDENTITY NOT VERIFIED — QUALITY NOT VERIFIED — NOT MEASURED.
"""
from std.atomic import Atomic
from max.gpu import block_idx, block_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.fold_x_device import fold_x_fill, fold_x_fill_i32
from core.fold_x_wide import fold_x_wide_fill, fold_x_wide_store  # lane w1148: probabilities in a hand-off slot
from core.neural_context import process_ctx
from ensemble.forest_auxiliary_units import (
    AuxI32, AuxF32, AuxI64, forest_auxiliary_row, forest_path_length, forest_path_write, FOREST_PATH_STARTS,
    forest_log_word, forest_et_oob_sampled, ForestOobDraws,
)
from ensemble.decisiontree.batched_levelalgo.random_utils import fnv1a32_hash_seed_tree
from ensemble.weighted_bootstrap_device import build_weight_cdf_device, launch_weighted_bootstrap_rows
from xtrees.common.weight_scan_device import device_scan_weights
from core.device_fold import device_exclusive_scan_total, scan_total_blocks
from core.philox import launch_uniform_int
from extratrees.checks.pcg_rng import row_sample_seed
from ensemble.oob_device import (
    OOB_TPB, OOB_WORDS, OOB_STATS, rf_oob_rows_kernel, rf_oob_clf_stats_kernel, rf_oob_score_kernel,
    rf_oob_reg_ysum_kernel, rf_oob_reg_mean_kernel, rf_oob_reg_sq_kernel, rf_oob_multi_epilogue,
)
from xtrees.oob import E64_FLAGS, E64_LIMBS, E64_MAX_ROWS, E64_THREADS, limb_reduce_kernel, round_kernel


def _auxiliary_kernel[RF_INPUT: Bool, MISSING: Bool = False](offsets: AuxI32, colid: AuxI32, threshold: AuxF32, left: AuxI32, leaves: AuxF32,
    x: AuxF32, leaf_out: AuxI32, prefix_out: AuxF32, pred_out: AuxF32, totals: AuxF32, bad: AuxI32,
    rows: Int32, features: Int32, trees: Int32, outputs: Int32, emit_leaf: Int32, emit_prefix: Int32, emit_pred: Int32):
    var row = Int(block_idx.x)*Int(block_dim.x)+Int(thread_idx.x)
    if row < Int(rows):
        if not forest_auxiliary_row[RF_INPUT, MISSING](offsets, colid, threshold, left, leaves, x, leaf_out, prefix_out, pred_out,
            totals, row, Int(features), Int(trees), Int(outputs), emit_leaf != 0, emit_prefix != 0, emit_pred != 0):
            _ = Atomic.max(bad, Int32(1))


def forest_auxiliary_device(forest: List[Int], x: Int, leaf_out: Int, prefix_out: Int, pred_out: Int,
                            rows: Int, features: Int, trees: Int, outputs: Int, rf_input: Bool,
                            missing: Bool = False) raises:
    """`missing` (lane w1101b; one compare a call): the model is a MISSING model and the rows may hold a NaN: the
    traversal kernel's MISSING instantiation (ensemble/forest_auxiliary_units.mojo)."""
    if rows == 0:
        return
    var ctx = process_ctx["MojolearnTreesT39AuxiliaryV1"]()
    var offsets = AuxI32(unsafe_from_address=forest[0])
    var nodes = Int(offsets.unsafe_load(trees))
    var doff = ctx.enqueue_create_buffer[DType.int32](trees+1)
    var dcol = ctx.enqueue_create_buffer[DType.int32](nodes)
    var dthr = ctx.enqueue_create_buffer[DType.float32](nodes)
    var dleft = ctx.enqueue_create_buffer[DType.int32](nodes)
    var dleaf = ctx.enqueue_create_buffer[DType.float32](nodes*outputs if prefix_out!=0 or pred_out!=0 else 1)
    var dx = ctx.enqueue_create_buffer[DType.float32](rows*features)
    var did = ctx.enqueue_create_buffer[DType.int32](rows*trees if leaf_out!=0 else 1)
    var dpre = ctx.enqueue_create_buffer[DType.float32](rows*trees*outputs if prefix_out!=0 else 1)
    var dpred = ctx.enqueue_create_buffer[DType.float32](rows*outputs if pred_out!=0 else 1)
    var sums = ctx.enqueue_create_buffer[DType.float32](rows*outputs if prefix_out!=0 or pred_out!=0 else 1)
    var bad = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_memset(bad, Int32(0))
    ctx.enqueue_copy(dst_buf=doff, src_ptr=offsets)
    ctx.enqueue_copy(dst_buf=dcol, src_ptr=AuxI32(unsafe_from_address=forest[1]))
    ctx.enqueue_copy(dst_buf=dthr, src_ptr=AuxF32(unsafe_from_address=forest[2]))
    ctx.enqueue_copy(dst_buf=dleft, src_ptr=AuxI32(unsafe_from_address=forest[3]))
    if prefix_out!=0 or pred_out!=0:
        ctx.enqueue_copy(dst_buf=dleaf, src_ptr=AuxF32(unsafe_from_address=forest[4]))
    fold_x_fill(ctx, dx, x, rows * features)  # (lane w1107: host rows, or an embedding's hand-off slot)
    if missing:
        if rf_input:
            ctx.enqueue_function[_auxiliary_kernel[True, True]](doff.unsafe_ptr(), dcol.unsafe_ptr(), dthr.unsafe_ptr(), dleft.unsafe_ptr(), dleaf.unsafe_ptr(),
                dx.unsafe_ptr(), did.unsafe_ptr(), dpre.unsafe_ptr(), dpred.unsafe_ptr(), sums.unsafe_ptr(), bad.unsafe_ptr(),
                Int32(rows), Int32(features), Int32(trees), Int32(outputs), Int32(leaf_out!=0), Int32(prefix_out!=0), Int32(pred_out!=0),
                grid_dim=(rows+127)//128, block_dim=128)
        else:
            ctx.enqueue_function[_auxiliary_kernel[False, True]](doff.unsafe_ptr(), dcol.unsafe_ptr(), dthr.unsafe_ptr(), dleft.unsafe_ptr(), dleaf.unsafe_ptr(),
                dx.unsafe_ptr(), did.unsafe_ptr(), dpre.unsafe_ptr(), dpred.unsafe_ptr(), sums.unsafe_ptr(), bad.unsafe_ptr(),
                Int32(rows), Int32(features), Int32(trees), Int32(outputs), Int32(leaf_out!=0), Int32(prefix_out!=0), Int32(pred_out!=0),
                grid_dim=(rows+127)//128, block_dim=128)
    elif rf_input:
        ctx.enqueue_function[_auxiliary_kernel[True]](doff.unsafe_ptr(), dcol.unsafe_ptr(), dthr.unsafe_ptr(), dleft.unsafe_ptr(), dleaf.unsafe_ptr(),
            dx.unsafe_ptr(), did.unsafe_ptr(), dpre.unsafe_ptr(), dpred.unsafe_ptr(), sums.unsafe_ptr(), bad.unsafe_ptr(),
            Int32(rows), Int32(features), Int32(trees), Int32(outputs), Int32(leaf_out!=0), Int32(prefix_out!=0), Int32(pred_out!=0),
            grid_dim=(rows+127)//128, block_dim=128)
    else:
        ctx.enqueue_function[_auxiliary_kernel[False]](doff.unsafe_ptr(), dcol.unsafe_ptr(), dthr.unsafe_ptr(), dleft.unsafe_ptr(), dleaf.unsafe_ptr(),
            dx.unsafe_ptr(), did.unsafe_ptr(), dpre.unsafe_ptr(), dpred.unsafe_ptr(), sums.unsafe_ptr(), bad.unsafe_ptr(),
            Int32(rows), Int32(features), Int32(trees), Int32(outputs), Int32(leaf_out!=0), Int32(prefix_out!=0), Int32(pred_out!=0),
            grid_dim=(rows+127)//128, block_dim=128)
    var hbad = ctx.enqueue_create_host_buffer[DType.int32](1)
    ctx.enqueue_copy(dst_ptr=hbad.unsafe_ptr(), src_buf=bad)
    ctx.synchronize()
    _ = doff^  # past the drain: the traversal launch and the flag's download read all of these (lane w697c)
    _ = dcol^
    _ = dthr^
    _ = dleft^
    _ = dleaf^
    _ = dx^
    _ = sums^
    _ = bad^
    if hbad.unsafe_ptr().unsafe_load(0) != 0:
        raise Error("forest auxiliary outputs require valid finite trees and input")
    if leaf_out!=0:
        ctx.enqueue_copy(dst_ptr=AuxI32(unsafe_from_address=leaf_out), src_buf=did)
    if prefix_out!=0:
        ctx.enqueue_copy(dst_ptr=AuxF32(unsafe_from_address=prefix_out), src_buf=dpre)
    if pred_out!=0:
        ctx.enqueue_copy(dst_ptr=AuxF32(unsafe_from_address=pred_out), src_buf=dpred)
    ctx.synchronize()
    _ = did^  # past the drain: the queued downloads read them (lane w697c)
    _ = dpre^
    _ = dpred^


# ---- DECISION PATH ON THE DEVICE (lane w520-s4a; ensemble/forest_auxiliary_units.mojo DECISION PATH): the leaves by
# the auxiliary traversal, each row's path length summed over its trees, the row starts by the device's exclusive
# scan (core/device_fold.mojo), widened to int64 and downloaded (phase FOREST_PATH_STARTS); the columns written by
# each row's thread at its start, downloaded once (phase FOREST_PATH_COLUMNS). Nothing per row on the host.


def _path_count_kernel(leaf_of: AuxI32, parent: AuxI32, first: AuxI32, counts: AuxI32, rows: Int32, trees: Int32):
    var r = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if r < Int(rows):
        var n = 0
        for t in range(Int(trees)):
            n += forest_path_length(parent, Int(first[unsafe_offset=t]), Int(leaf_of[unsafe_offset=r * Int(trees) + t]))
        counts[unsafe_offset=r] = Int32(n)


def _path_widen_kernel(src: AuxI32, dst: AuxI64, n: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        dst[unsafe_offset=i] = Int64(src[unsafe_offset=i])


def _path_fill_kernel(leaf_of: AuxI32, parent: AuxI32, first: AuxI32, starts: AuxI64, columns: AuxI64, rows: Int32,
                      trees: Int32):
    var r = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if r < Int(rows):
        var at = Int(starts[unsafe_offset=r])
        for t in range(Int(trees)):
            var lo = Int(first[unsafe_offset=t])
            var leaf = Int(leaf_of[unsafe_offset=r * Int(trees) + t])
            var depth = forest_path_length(parent, lo, leaf)
            forest_path_write(parent, lo, leaf, depth, columns, at)
            at += depth


def forest_decision_path_device(forest: List[Int], parent: Int, x: Int, rows: Int, features: Int, trees: Int,
                                outputs: Int, rf_input: Bool, phase: Int, starts: Int, columns: Int,
                                missing: Bool = False) raises:
    """`forest_decision_path_host` on the device (the section note): `starts` rows + 1 int64 (written in phase
    FOREST_PATH_STARTS, read in FOREST_PATH_COLUMNS), `columns` the int64 node columns. `missing` (lane w1101b):
    `forest_auxiliary_device`'s."""
    if rows == 0:
        return
    var ctx = process_ctx["MojolearnTreesT39AuxiliaryV1"]()
    var offsets = AuxI32(unsafe_from_address=forest[0])
    var nodes = Int(offsets.unsafe_load(trees))
    var doff = ctx.enqueue_create_buffer[DType.int32](trees + 1)
    var dcol = ctx.enqueue_create_buffer[DType.int32](nodes)
    var dthr = ctx.enqueue_create_buffer[DType.float32](nodes)
    var dleft = ctx.enqueue_create_buffer[DType.int32](nodes)
    var dparent = ctx.enqueue_create_buffer[DType.int32](max(nodes, 1))
    # four distinct one-word buffers for the outputs this traversal does not ask (one buffer is never passed twice to
    # a launch)
    var dleaf_u = ctx.enqueue_create_buffer[DType.float32](1)
    var dpre_u = ctx.enqueue_create_buffer[DType.float32](1)
    var dpred_u = ctx.enqueue_create_buffer[DType.float32](1)
    var dsum_u = ctx.enqueue_create_buffer[DType.float32](1)
    var dx = ctx.enqueue_create_buffer[DType.float32](rows * features)
    var did = ctx.enqueue_create_buffer[DType.int32](rows * trees)
    var bad = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_memset(bad, Int32(0))
    ctx.enqueue_copy(dst_buf=doff, src_ptr=offsets)
    ctx.enqueue_copy(dst_buf=dcol, src_ptr=AuxI32(unsafe_from_address=forest[1]))
    ctx.enqueue_copy(dst_buf=dthr, src_ptr=AuxF32(unsafe_from_address=forest[2]))
    ctx.enqueue_copy(dst_buf=dleft, src_ptr=AuxI32(unsafe_from_address=forest[3]))
    ctx.enqueue_copy(dst_buf=dparent, src_ptr=AuxI32(unsafe_from_address=parent))
    ctx.enqueue_copy(dst_buf=dx, src_ptr=AuxF32(unsafe_from_address=x))
    var blocks = (rows + 127) // 128
    if missing:
        if rf_input:
            ctx.enqueue_function[_auxiliary_kernel[True, True]](doff.unsafe_ptr(), dcol.unsafe_ptr(), dthr.unsafe_ptr(),
                dleft.unsafe_ptr(), dleaf_u.unsafe_ptr(), dx.unsafe_ptr(), did.unsafe_ptr(), dpre_u.unsafe_ptr(),
                dpred_u.unsafe_ptr(), dsum_u.unsafe_ptr(), bad.unsafe_ptr(), Int32(rows), Int32(features), Int32(trees),
                Int32(outputs), Int32(1), Int32(0), Int32(0), grid_dim=blocks, block_dim=128)
        else:
            ctx.enqueue_function[_auxiliary_kernel[False, True]](doff.unsafe_ptr(), dcol.unsafe_ptr(), dthr.unsafe_ptr(),
                dleft.unsafe_ptr(), dleaf_u.unsafe_ptr(), dx.unsafe_ptr(), did.unsafe_ptr(), dpre_u.unsafe_ptr(),
                dpred_u.unsafe_ptr(), dsum_u.unsafe_ptr(), bad.unsafe_ptr(), Int32(rows), Int32(features), Int32(trees),
                Int32(outputs), Int32(1), Int32(0), Int32(0), grid_dim=blocks, block_dim=128)
    elif rf_input:
        ctx.enqueue_function[_auxiliary_kernel[True]](doff.unsafe_ptr(), dcol.unsafe_ptr(), dthr.unsafe_ptr(),
            dleft.unsafe_ptr(), dleaf_u.unsafe_ptr(), dx.unsafe_ptr(), did.unsafe_ptr(), dpre_u.unsafe_ptr(),
            dpred_u.unsafe_ptr(), dsum_u.unsafe_ptr(), bad.unsafe_ptr(), Int32(rows), Int32(features), Int32(trees),
            Int32(outputs), Int32(1), Int32(0), Int32(0), grid_dim=blocks, block_dim=128)
    else:
        ctx.enqueue_function[_auxiliary_kernel[False]](doff.unsafe_ptr(), dcol.unsafe_ptr(), dthr.unsafe_ptr(),
            dleft.unsafe_ptr(), dleaf_u.unsafe_ptr(), dx.unsafe_ptr(), did.unsafe_ptr(), dpre_u.unsafe_ptr(),
            dpred_u.unsafe_ptr(), dsum_u.unsafe_ptr(), bad.unsafe_ptr(), Int32(rows), Int32(features), Int32(trees),
            Int32(outputs), Int32(1), Int32(0), Int32(0), grid_dim=blocks, block_dim=128)
    var hbad = ctx.enqueue_create_host_buffer[DType.int32](1)
    ctx.enqueue_copy(dst_ptr=hbad.unsafe_ptr(), src_buf=bad)
    ctx.synchronize()
    if hbad.unsafe_ptr().unsafe_load(0) != 0:
        raise Error("forest decision_path requires valid finite trees and input")
    # rows + 1 counts, then the scan's segment totals (one buffer, named past the drain below)
    var counts = ctx.enqueue_create_buffer[DType.int32](rows + 1 + scan_total_blocks(rows))
    var dstarts = ctx.enqueue_create_buffer[DType.int64](rows + 1)
    if phase == FOREST_PATH_STARTS:
        ctx.enqueue_function[_path_count_kernel](did.unsafe_ptr(), dparent.unsafe_ptr(), doff.unsafe_ptr(),
            counts.unsafe_ptr(), Int32(rows), Int32(trees), grid_dim=blocks, block_dim=128)
        var bsum = counts.create_sub_buffer[DType.int32](rows + 1, scan_total_blocks(rows))
        device_exclusive_scan_total(ctx, counts, rows, bsum)
        ctx.enqueue_function[_path_widen_kernel](counts.unsafe_ptr(), dstarts.unsafe_ptr(), Int32(rows + 1),
            grid_dim=(rows + 128) // 128, block_dim=128)
        ctx.enqueue_copy(dst_ptr=AuxI64(unsafe_from_address=starts), src_buf=dstarts)
    else:
        var starts_host = AuxI64(unsafe_from_address=starts)
        var nnz = Int(starts_host[unsafe_offset=rows])
        var dcols = ctx.enqueue_create_buffer[DType.int64](max(nnz, 1))
        ctx.enqueue_copy(dst_buf=dstarts, src_ptr=starts_host)
        ctx.enqueue_function[_path_fill_kernel](did.unsafe_ptr(), dparent.unsafe_ptr(), doff.unsafe_ptr(),
            dstarts.unsafe_ptr(), dcols.unsafe_ptr(), Int32(rows), Int32(trees), grid_dim=blocks, block_dim=128)
        if nnz > 0:
            ctx.enqueue_copy(dst_ptr=AuxI64(unsafe_from_address=columns), src_buf=dcols)
        ctx.synchronize()
        _ = dcols^
    ctx.synchronize()
    _ = doff^
    _ = dcol^
    _ = dthr^
    _ = dleft^
    _ = dparent^
    _ = dleaf_u^
    _ = dpre_u^
    _ = dpred_u^
    _ = dsum_u^
    _ = dx^
    _ = did^
    _ = bad^
    _ = counts^
    _ = dstarts^


def _log_proba_kernel(values: MutPointer[UInt64, MutAnyOrigin], n: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        values[unsafe_offset=i] = forest_log_word(values[unsafe_offset=i])


def forest_log_proba_device(buf: Int, n: Int) raises:
    """predict_log_proba's log on the glue's device (the units' PREDICT_LOG_PROBA body): the n float64 probabilities
    uploaded once as their uint64 words (no float64 value on the device: Metal has none), logged in soft binary64,
    downloaded once into the caller's buffer. Nothing per word on the host. A negative `buf` (lane w1148) is the word of a
    hand-off slot (core/fold_x_wide.mojo): its probabilities are read there, float32 words widened, and their logarithms
    written there, rounded once to float32 (a slot of float64 words: as they are)."""
    if n <= 0:
        return
    var ctx = process_ctx["MojolearnTreesT39AuxiliaryV1"]()
    var d = ctx.enqueue_create_buffer[DType.uint64](n)
    if buf < 0:
        var narrow = fold_x_wide_fill(ctx, d, buf, n)
        ctx.enqueue_function[_log_proba_kernel](d.unsafe_ptr(), Int32(n), grid_dim=(n + 255) // 256, block_dim=256)
        fold_x_wide_store(ctx, d, buf, n)  # (waits)
        _ = narrow^  # read by the widening launch, before that wait
        _ = d^
        return
    var host = MutPointer[UInt64, MutAnyOrigin](unsafe_from_address=buf)
    ctx.enqueue_copy(dst_buf=d, src_ptr=host)
    ctx.enqueue_function[_log_proba_kernel](d.unsafe_ptr(), Int32(n), grid_dim=(n + 255) // 256, block_dim=256)
    ctx.enqueue_copy(dst_ptr=host, src_buf=d)
    ctx.synchronize()
    _ = d^


def _et_oob_mark_kernel(masks: MutPointer[UInt8, MutAnyOrigin], draw: MutPointer[Int32, MutAnyOrigin], tree: Int32,
                        rows: Int32, sampled: Int32):
    """One tree's in-bag marks from its draw (lane w520-s4a): byte `tree * rows + draw[i]` set to 1 (a repeated draw
    writes the same 1: order-free)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(sampled):
        return
    masks.unsafe_store(Int(tree) * Int(rows) + Int(draw.unsafe_load(i)), UInt8(1))


struct ForestDrawsDevice(Movable):
    """A fit's in-bag draws launched again on the device (lane w707a; ensemble/forest_auxiliary_units.mojo
    `ForestOobDraws`): the ExtraTrees fit's, or `RowSampler`'s two bootstrap arms (ensemble/randomforest.mojo) launch for
    launch. A RandomForest's weighted bootstrap's weights go up once here, and draw unweighted when every one is 1, as
    the fit's own scan decides. The queued draws read `cdf`: the holder lives past the last launch's drain."""

    var draws: ForestOobDraws
    var weighted: Bool
    var cdf: DeviceBuffer[DType.uint64]

    def __init__(out self, ctx: DeviceContext, draws: ForestOobDraws, rows: Int, bootstrap: Bool) raises:
        self.draws = draws.copy()
        self.weighted = False
        self.cdf = ctx.enqueue_create_buffer[DType.uint64](1)
        if bootstrap and draws.rf and draws.weights != 0:
            var dw = ctx.enqueue_create_buffer[DType.float32](rows)
            fold_x_fill(ctx, dw, draws.weights, rows)  # (audit w1090da: host words, or a class-weighted fit's slot)
            self.weighted = not device_scan_weights(ctx, dw, rows).all_unit
            if self.weighted:
                # drains before it returns, so `dw` may die after
                self.cdf = build_weight_cdf_device(
                    ctx, dw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]().unsafe_bitcast[UInt32](), rows)
            _ = dw^

    def launch(mut self, ctx: DeviceContext, mut ddraw: DeviceBuffer[DType.int32], t: Int, rows: Int,
               sampled: Int) raises:
        """Tree t's `sampled` drawn rows into `ddraw`."""
        var tree = Int32(self.draws.tree_start + t)
        if not self.draws.rf:
            launch_uniform_int(ctx, ddraw, sampled, Int32(0), Int32(rows),
                               UInt64(Int(row_sample_seed(self.draws.seed, tree))))
        elif self.weighted:
            launch_weighted_bootstrap_rows(ctx, ddraw, self.cdf, sampled, rows,
                                           fnv1a32_hash_seed_tree(self.draws.seed, tree))
        else:
            launch_uniform_int(ctx, ddraw, sampled, Int32(0), Int32(rows),
                               UInt64(Int(fnv1a32_hash_seed_tree(self.draws.seed, tree))))


def _rf_oob_masks_device(ctx: DeviceContext, mut dmask: DeviceBuffer[DType.uint8], mut ddraw: DeviceBuffer[DType.int32],
                         trees: Int, rows: Int, sampled: Int, draws: ForestOobDraws) raises:
    """The RF fit's in-bag masks on the device (lane w707a), from tree index `draws.tree_start` on."""
    var steer = ForestDrawsDevice(ctx, draws, rows, True)
    for t in range(trees):  # driver-loop: over trees (one draw launch and one mark launch a tree)
        steer.launch(ctx, ddraw, t, rows, sampled)
        ctx.enqueue_function[_et_oob_mark_kernel](dmask.unsafe_ptr(), ddraw.unsafe_ptr(), Int32(t), Int32(rows),
            Int32(sampled), grid_dim=(sampled + 255) // 256, block_dim=256)
    ctx.synchronize()  # the queued draws read the CDF until here
    _ = steer^


def forest_et_oob_device(forest: List[Int], trees: Int, outputs: Int, x: Int, rows: Int, cols: Int, classifier: Bool,
                         y: Int, draws: ForestOobDraws, row_major: Bool, dst: Int, score: Int) raises -> Int:
    """`forest_et_oob_host` on the glue's device: each tree's draw by the builder's own Philox launch
    (`launch_uniform_int` under `row_sample_seed`), marked by `_et_oob_mark_kernel`; the walk and the score by the RF
    out-of-bag kernels (ensemble/oob_device.mojo, `compute_oob_score`'s sequence). X, the forest and y go up once; the
    averaged outputs, the score word and the valid count come down once. Answers the valid rows. (Lane w707a) the RF
    layout's draws by `_rf_oob_masks_device`; a multi-output forest scored by `rf_oob_multi_epilogue`."""
    var seed = draws.seed
    var tree_start = draws.tree_start
    var multi = draws.n_outputs > 1
    if rows > E64_MAX_ROWS:
        raise Error("OOB score: more rows than the exact sum takes")
    var ctx = process_ctx["MojolearnTreesT39AuxiliaryV1"]()
    var sampled = forest_et_oob_sampled(rows, draws.max_samples)
    var offsets = AuxI32(unsafe_from_address=forest[0])
    var nodes = Int(offsets.unsafe_load(trees))
    var doff = ctx.enqueue_create_buffer[DType.int32](trees + 1)
    var dcol = ctx.enqueue_create_buffer[DType.int32](max(nodes, 1))
    var dthr = ctx.enqueue_create_buffer[DType.float32](max(nodes, 1))
    var dleft = ctx.enqueue_create_buffer[DType.int32](max(nodes, 1))
    var dleaf = ctx.enqueue_create_buffer[DType.float32](max(nodes * outputs, 1))
    var dx = ctx.enqueue_create_buffer[DType.float32](max(rows * cols, 1))
    var dmask = ctx.enqueue_create_buffer[DType.uint8](max(trees * rows, 1))
    var ddraw = ctx.enqueue_create_buffer[DType.int32](max(sampled, 1))
    ctx.enqueue_memset(dmask, UInt8(0))
    ctx.enqueue_copy(dst_buf=doff, src_ptr=offsets)
    ctx.enqueue_copy(dst_buf=dcol, src_ptr=AuxI32(unsafe_from_address=forest[1]))
    ctx.enqueue_copy(dst_buf=dthr, src_ptr=AuxF32(unsafe_from_address=forest[2]))
    ctx.enqueue_copy(dst_buf=dleft, src_ptr=AuxI32(unsafe_from_address=forest[3]))
    ctx.enqueue_copy(dst_buf=dleaf, src_ptr=AuxF32(unsafe_from_address=forest[4]))
    fold_x_fill(ctx, dx, x, rows * cols)  # (lane w1090d: X and y host addresses, or a fit's hand-off slots)
    if draws.rf:
        _rf_oob_masks_device(ctx, dmask, ddraw, trees, rows, sampled, draws)
    for t in range(0 if draws.rf else trees):  # driver-loop: over trees (one draw launch and one mark launch a tree)
        launch_uniform_int(ctx, ddraw, sampled, Int32(0), Int32(rows),
                           UInt64(Int(row_sample_seed(seed, Int32(tree_start + t)))))
        ctx.enqueue_function[_et_oob_mark_kernel](dmask.unsafe_ptr(), ddraw.unsafe_ptr(), Int32(t), Int32(rows),
            Int32(sampled), grid_dim=(sampled + 255) // 256, block_dim=256)
    var dacc = ctx.enqueue_create_buffer[DType.uint64](max(rows * outputs, 1))
    var dcnt = ctx.enqueue_create_buffer[DType.int32](max(rows, 1))
    if draws.missing:
        # (lane w1101b) a MISSING model and rows that may hold a NaN (`ForestOobDraws.missing`): the walk's missing form
        ctx.enqueue_function[rf_oob_rows_kernel[True]](dx.unsafe_ptr(), dmask.unsafe_ptr(), doff.unsafe_ptr(), dcol.unsafe_ptr(),
            dthr.unsafe_ptr(), dleft.unsafe_ptr(), dleaf.unsafe_ptr(), dacc.unsafe_ptr(), dcnt.unsafe_ptr(),
            Int32(rows), Int32(cols), Int32(trees), Int32(outputs), Int32(1) if row_major else Int32(0),
            grid_dim=(rows + OOB_TPB - 1) // OOB_TPB, block_dim=OOB_TPB)
    else:
        ctx.enqueue_function[rf_oob_rows_kernel[False]](dx.unsafe_ptr(), dmask.unsafe_ptr(), doff.unsafe_ptr(), dcol.unsafe_ptr(),
            dthr.unsafe_ptr(), dleft.unsafe_ptr(), dleaf.unsafe_ptr(), dacc.unsafe_ptr(), dcnt.unsafe_ptr(),
            Int32(rows), Int32(cols), Int32(trees), Int32(outputs), Int32(1) if row_major else Int32(0),
            grid_dim=(rows + OOB_TPB - 1) // OOB_TPB, block_dim=OOB_TPB)
    var dwords = ctx.enqueue_create_buffer[DType.uint64](OOB_WORDS)
    ctx.enqueue_memset(dwords, UInt64(0))
    var dstats = ctx.enqueue_create_buffer[DType.int32](OOB_STATS)
    ctx.enqueue_memset(dstats, Int32(0))
    var dflags = ctx.enqueue_create_buffer[DType.int32](E64_FLAGS)
    ctx.enqueue_memset(dflags, Int32(0))
    var dp1 = ctx.enqueue_create_buffer[DType.int64](E64_THREADS * E64_LIMBS)
    var dp2 = ctx.enqueue_create_buffer[DType.int64](E64_THREADS * E64_LIMBS)
    var dt1 = ctx.enqueue_create_buffer[DType.int64](E64_LIMBS)
    var dt2 = ctx.enqueue_create_buffer[DType.int64](E64_LIMBS)
    # a multi-output y is rows x n_outputs, row-major
    var dy_codes = ctx.enqueue_create_buffer[DType.int32](max(rows * draws.n_outputs, 1) if classifier else 1)
    var dy_values = ctx.enqueue_create_buffer[DType.float32](max(rows * draws.n_outputs, 1) if not classifier else 1)
    if multi and classifier:
        fold_x_fill_i32(ctx, dy_codes, y, rows * draws.n_outputs)  # (lane w1090i: a host address, or the codes' slot)
        rf_oob_multi_epilogue[True](ctx, dacc, dcnt, dwords, dstats, dflags, rows, outputs,
                                    Int(dy_codes.unsafe_ptr()), draws.stride)
    elif multi:
        fold_x_fill(ctx, dy_values, y, rows * draws.n_outputs)
        # the epilogue reads the fit objective's [n_outputs scales | targets] layout: the word address that puts the
        # targets where it looks (it never reads the scales)
        rf_oob_multi_epilogue[False](ctx, dacc, dcnt, dwords, dstats, dflags, rows, outputs,
                                     Int(dy_values.unsafe_ptr()) - 4 * draws.n_outputs, 1)
    elif classifier:
        fold_x_fill_i32(ctx, dy_codes, y, rows)
        ctx.enqueue_function[rf_oob_clf_stats_kernel[DType.int32]](dacc.unsafe_ptr(), dcnt.unsafe_ptr(),
            dy_codes.unsafe_ptr(), Int32(rows), Int32(outputs), dstats.unsafe_ptr(),
            grid_dim=(rows + OOB_TPB - 1) // OOB_TPB, block_dim=OOB_TPB)
        ctx.enqueue_function[rf_oob_score_kernel](dwords.unsafe_ptr(), dstats.unsafe_ptr(), dflags.unsafe_ptr(),
            Int32(1), grid_dim=1, block_dim=1)
    else:
        fold_x_fill(ctx, dy_values, y, rows)
        var egrid = E64_THREADS // OOB_TPB
        ctx.enqueue_function[rf_oob_reg_ysum_kernel](dcnt.unsafe_ptr(), dy_values.unsafe_ptr(), Int32(rows),
            dp1.unsafe_ptr(), dstats.unsafe_ptr(), dflags.unsafe_ptr(), grid_dim=egrid, block_dim=OOB_TPB)
        ctx.enqueue_function[limb_reduce_kernel](dp1.unsafe_ptr(), dt1.unsafe_ptr(), grid_dim=1, block_dim=E64_LIMBS)
        ctx.enqueue_function[round_kernel](dt1.unsafe_ptr(), dwords.unsafe_ptr(), Int64(0), dflags.unsafe_ptr(),
            grid_dim=1, block_dim=1)
        ctx.enqueue_function[rf_oob_reg_mean_kernel](dwords.unsafe_ptr(), dstats.unsafe_ptr(), grid_dim=1,
            block_dim=1)
        ctx.enqueue_function[rf_oob_reg_sq_kernel](dacc.unsafe_ptr(), dcnt.unsafe_ptr(), dy_values.unsafe_ptr(),
            Int32(rows), Int32(outputs), dwords.unsafe_ptr(), dp1.unsafe_ptr(), dp2.unsafe_ptr(), dflags.unsafe_ptr(),
            grid_dim=egrid, block_dim=OOB_TPB)
        ctx.enqueue_function[limb_reduce_kernel](dp1.unsafe_ptr(), dt1.unsafe_ptr(), grid_dim=1, block_dim=E64_LIMBS)
        ctx.enqueue_function[limb_reduce_kernel](dp2.unsafe_ptr(), dt2.unsafe_ptr(), grid_dim=1, block_dim=E64_LIMBS)
        ctx.enqueue_function[round_kernel](dt1.unsafe_ptr(), dwords.unsafe_ptr(), Int64(1), dflags.unsafe_ptr(),
            grid_dim=1, block_dim=1)
        ctx.enqueue_function[round_kernel](dt2.unsafe_ptr(), dwords.unsafe_ptr(), Int64(2), dflags.unsafe_ptr(),
            grid_dim=1, block_dim=1)
        ctx.enqueue_function[rf_oob_score_kernel](dwords.unsafe_ptr(), dstats.unsafe_ptr(), dflags.unsafe_ptr(),
            Int32(0), grid_dim=1, block_dim=1)
    var words = List[UInt64](length=OOB_WORDS, fill=UInt64(0))
    var stats = List[Int32](length=OOB_STATS, fill=Int32(0))
    ctx.enqueue_copy(dst_ptr=MutPointer[UInt64, MutAnyOrigin](unsafe_from_address=dst), src_buf=dacc)
    ctx.enqueue_copy(dst_ptr=words.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), src_buf=dwords)
    ctx.enqueue_copy(dst_ptr=stats.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), src_buf=dstats)
    ctx.synchronize()
    var valid = Int(stats[0])
    if valid == 0:
        raise Error("no sample was out of bag for any tree, so there is no OOB score to report")
    MutPointer[UInt64, MutAnyOrigin](unsafe_from_address=score)[unsafe_offset=0] = words[4]
    _ = doff^
    _ = dcol^
    _ = dthr^
    _ = dleft^
    _ = dleaf^
    _ = dx^
    _ = dmask^
    _ = ddraw^
    _ = dacc^
    _ = dcnt^
    _ = dwords^
    _ = dstats^
    _ = dflags^
    _ = dp1^
    _ = dp2^
    _ = dt1^
    _ = dt2^
    _ = dy_codes^
    _ = dy_values^
    return valid
