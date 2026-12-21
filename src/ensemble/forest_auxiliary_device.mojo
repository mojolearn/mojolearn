# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""T39 combined apply, mean-prefix and final prediction production boundary.
Default OFF. NOT COMPILED — NOT TESTED — IDENTITY NOT VERIFIED — QUALITY NOT VERIFIED — NOT MEASURED.
"""
from std.atomic import Atomic
from max.gpu import block_idx, block_dim, thread_idx
from max.gpu.host import DeviceContext
from core.neural_context import process_ctx
from ensemble.forest_auxiliary_units import (
    AuxI32, AuxF32, AuxI64, forest_auxiliary_row, forest_path_length, forest_path_write, FOREST_PATH_STARTS,
    forest_log_word, forest_et_oob_sampled, forest_tree_leaf, forest_moments_add, FOREST_MOMENTS,
)
from core.device_fold import device_exclusive_scan_total
from core.philox import launch_uniform_int
from core.stable_radix_sort import stable_radix_sort_pairs_u32, stable_radix_counts_len, stable_radix_bsum_len
from extratrees.checks.pcg_rng import row_sample_seed
from ensemble.oob_device import (
    OOB_TPB, OOB_WORDS, OOB_STATS, rf_oob_rows_kernel, rf_oob_clf_stats_kernel, rf_oob_score_kernel,
    rf_oob_reg_ysum_kernel, rf_oob_reg_mean_kernel, rf_oob_reg_sq_kernel,
)
from xtrees.oob import E64_FLAGS, E64_LIMBS, E64_MAX_ROWS, E64_THREADS, limb_reduce_kernel, round_kernel


def _auxiliary_kernel[RF_INPUT: Bool](offsets: AuxI32, colid: AuxI32, threshold: AuxF32, left: AuxI32, leaves: AuxF32,
    x: AuxF32, leaf_out: AuxI32, prefix_out: AuxF32, pred_out: AuxF32, totals: AuxF32, bad: AuxI32,
    rows: Int32, features: Int32, trees: Int32, outputs: Int32, emit_leaf: Int32, emit_prefix: Int32, emit_pred: Int32):
    var row = Int(block_idx.x)*Int(block_dim.x)+Int(thread_idx.x)
    if row < Int(rows):
        if not forest_auxiliary_row[RF_INPUT](offsets, colid, threshold, left, leaves, x, leaf_out, prefix_out, pred_out,
            totals, row, Int(features), Int(trees), Int(outputs), emit_leaf != 0, emit_prefix != 0, emit_pred != 0):
            _ = Atomic.max(bad, Int32(1))


def forest_auxiliary_device(forest: List[Int], x: Int, leaf_out: Int, prefix_out: Int, pred_out: Int,
                            rows: Int, features: Int, trees: Int, outputs: Int, rf_input: Bool) raises:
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
    ctx.enqueue_copy(dst_buf=dx, src_ptr=AuxF32(unsafe_from_address=x))
    if rf_input:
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
    if hbad.unsafe_ptr().unsafe_load(0) != 0:
        raise Error("forest auxiliary outputs require valid finite trees and input")
    if leaf_out!=0:
        ctx.enqueue_copy(dst_ptr=AuxI32(unsafe_from_address=leaf_out), src_buf=did)
    if prefix_out!=0:
        ctx.enqueue_copy(dst_ptr=AuxF32(unsafe_from_address=prefix_out), src_buf=dpre)
    if pred_out!=0:
        ctx.enqueue_copy(dst_ptr=AuxF32(unsafe_from_address=pred_out), src_buf=dpred)
    ctx.synchronize()


# ---- DECISION PATH ON THE DEVICE (lane w520-s4a; ensemble/forest_auxiliary_units.mojo DECISION PATH): the leaves by
# the auxiliary traversal, each row's path length summed over its trees, the row starts by the device's exclusive
# scan (core/device_fold.mojo), widened to int64 and downloaded (phase FOREST_PATH_STARTS); the columns written by
# each row's thread at its start, downloaded once (phase FOREST_PATH_COLUMNS). Nothing per row on the host.


def _path_count_kernel(leaf_of: AuxI32, parent: AuxI32, first: AuxI32, counts: AuxI32, rows: Int32, trees: Int32):
    var r = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if r < Int(rows):
        var n = 0
        for t in range(Int(trees)):
            n += forest_path_length(parent, Int(first[t]), Int(leaf_of[r * Int(trees) + t]))
        counts[r] = Int32(n)


def _path_widen_kernel(src: AuxI32, dst: AuxI64, n: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        dst[i] = Int64(src[i])


def _path_fill_kernel(leaf_of: AuxI32, parent: AuxI32, first: AuxI32, starts: AuxI64, columns: AuxI64, rows: Int32,
                      trees: Int32):
    var r = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if r < Int(rows):
        var at = Int(starts[r])
        for t in range(Int(trees)):
            var lo = Int(first[t])
            var leaf = Int(leaf_of[r * Int(trees) + t])
            var depth = forest_path_length(parent, lo, leaf)
            forest_path_write(parent, lo, leaf, depth, columns, at)
            at += depth


def forest_decision_path_device(forest: List[Int], parent: Int, x: Int, rows: Int, features: Int, trees: Int,
                                outputs: Int, rf_input: Bool, phase: Int, starts: Int, columns: Int) raises:
    """`forest_decision_path_host` on the device (the section note): `starts` rows + 1 int64 (written in phase
    FOREST_PATH_STARTS, read in FOREST_PATH_COLUMNS), `columns` the int64 node columns."""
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
    if rf_input:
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
    var counts = ctx.enqueue_create_buffer[DType.int32](rows + 1)
    var dstarts = ctx.enqueue_create_buffer[DType.int64](rows + 1)
    if phase == FOREST_PATH_STARTS:
        ctx.enqueue_function[_path_count_kernel](did.unsafe_ptr(), dparent.unsafe_ptr(), doff.unsafe_ptr(),
            counts.unsafe_ptr(), Int32(rows), Int32(trees), grid_dim=blocks, block_dim=128)
        device_exclusive_scan_total(ctx, counts, rows)
        ctx.enqueue_function[_path_widen_kernel](counts.unsafe_ptr(), dstarts.unsafe_ptr(), Int32(rows + 1),
            grid_dim=(rows + 128) // 128, block_dim=128)
        ctx.enqueue_copy(dst_ptr=AuxI64(unsafe_from_address=starts), src_buf=dstarts)
    else:
        var starts_host = AuxI64(unsafe_from_address=starts)
        var nnz = Int(starts_host[rows])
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


def _log_proba_kernel(values: MutPointer[Float64, MutAnyOrigin], n: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        values[i] = forest_log_word(values[i])


def forest_log_proba_device(buf: Int, n: Int) raises:
    """predict_log_proba's log on the glue's device (the units' PREDICT_LOG_PROBA body): the n float64 probabilities
    uploaded once, logged, downloaded once into the caller's buffer. Nothing per word on the host."""
    if n <= 0:
        return
    var ctx = process_ctx["MojolearnTreesT39AuxiliaryV1"]()
    var d = ctx.enqueue_create_buffer[DType.float64](n)
    var host = MutPointer[Float64, MutAnyOrigin](unsafe_from_address=buf)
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


def forest_et_oob_device(forest: List[Int], trees: Int, outputs: Int, x: Int, rows: Int, cols: Int, classifier: Bool,
                         y: Int, seed: UInt64, tree_start: Int, max_samples: Int, row_major: Bool, out: Int,
                         score: Int) raises -> Int:
    """`forest_et_oob_host` on the glue's device: each tree's draw by the builder's own Philox launch
    (`launch_uniform_int` under `row_sample_seed`), marked by `_et_oob_mark_kernel`; the walk and the score by the RF
    out-of-bag kernels (ensemble/oob_device.mojo, `compute_oob_score`'s sequence). X, the forest and y go up once; the
    averaged outputs, the score word and the valid count come down once. Answers the valid rows."""
    if rows > E64_MAX_ROWS:
        raise Error("OOB score: more rows than the exact sum takes")
    var ctx = process_ctx["MojolearnTreesT39AuxiliaryV1"]()
    var sampled = forest_et_oob_sampled(rows, max_samples)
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
    ctx.enqueue_copy(dst_buf=dx, src_ptr=AuxF32(unsafe_from_address=x))
    for t in range(trees):  # driver-loop: over trees (one draw launch and one mark launch a tree)
        launch_uniform_int(ctx, ddraw, sampled, Int32(0), Int32(rows),
                           UInt64(Int(row_sample_seed(seed, Int32(tree_start + t)))))
        ctx.enqueue_function[_et_oob_mark_kernel](dmask.unsafe_ptr(), ddraw.unsafe_ptr(), Int32(t), Int32(rows),
            Int32(sampled), grid_dim=(sampled + 255) // 256, block_dim=256)
    var dacc = ctx.enqueue_create_buffer[DType.uint64](max(rows * outputs, 1))
    var dcnt = ctx.enqueue_create_buffer[DType.int32](max(rows, 1))
    ctx.enqueue_function[rf_oob_rows_kernel](dx.unsafe_ptr(), dmask.unsafe_ptr(), doff.unsafe_ptr(), dcol.unsafe_ptr(),
        dthr.unsafe_ptr(), dleft.unsafe_ptr(), dleaf.unsafe_ptr(), dacc.unsafe_ptr(), dcnt.unsafe_ptr(),
        Int32(rows), Int32(cols), Int32(trees), Int32(outputs), Int32(1) if row_major else Int32(0), Int32(0),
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
    var dy_codes = ctx.enqueue_create_buffer[DType.int32](max(rows, 1))
    var dy_values = ctx.enqueue_create_buffer[DType.float32](max(rows, 1))
    if classifier:
        ctx.enqueue_copy(dst_buf=dy_codes, src_ptr=AuxI32(unsafe_from_address=y))
        ctx.enqueue_function[rf_oob_clf_stats_kernel[DType.int32]](dacc.unsafe_ptr(), dcnt.unsafe_ptr(),
            dy_codes.unsafe_ptr(), Int32(rows), Int32(outputs), dstats.unsafe_ptr(),
            grid_dim=(rows + OOB_TPB - 1) // OOB_TPB, block_dim=OOB_TPB)
        ctx.enqueue_function[rf_oob_score_kernel](dwords.unsafe_ptr(), dstats.unsafe_ptr(), dflags.unsafe_ptr(),
            Int32(1), grid_dim=1, block_dim=1)
    else:
        ctx.enqueue_copy(dst_buf=dy_values, src_ptr=AuxF32(unsafe_from_address=y))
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
    ctx.enqueue_copy(dst_ptr=MutPointer[UInt64, MutAnyOrigin](unsafe_from_address=out), src_buf=dacc)
    ctx.enqueue_copy(dst_ptr=words.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), src_buf=dwords)
    ctx.enqueue_copy(dst_ptr=stats.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), src_buf=dstats)
    ctx.synchronize()
    var valid = Int(stats[0])
    if valid == 0:
        raise Error("no sample was out of bag for any tree, so there is no OOB score to report")
    MutPointer[UInt64, MutAnyOrigin](unsafe_from_address=score)[0] = words[4]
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


def _tree_leaf_kernel(colid: AuxI32, quesval: AuxF32, left: AuxI32, x: AuxF32, keys: MutPointer[UInt32, MutAnyOrigin],
                      ids: MutPointer[UInt32, MutAnyOrigin], rows: Int32, cols: Int32, row_major: Int32):
    """Each row's leaf in tree 0 as its sort key, its index as its value (lane w520-s4a)."""
    var r = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if r >= Int(rows):
        return
    keys.unsafe_store(r, UInt32(forest_tree_leaf(colid, quesval, left, x, r, Int(rows), Int(cols),
                                                 row_major != Int32(0))))
    ids.unsafe_store(r, UInt32(r))


def _tree_moments_kernel(keys: MutPointer[UInt32, MutAnyOrigin], ids: MutPointer[UInt32, MutAnyOrigin],
                         left: AuxI32, y: AuxF32, w: AuxF32, out: MutPointer[UInt64, MutAnyOrigin], rows: Int32,
                         nodes: Int32, has_y: Int32, has_w: Int32):
    """One thread per node (lane w520-s4a): a leaf finds its rows in the sorted keys (two binary searches) and sums
    them in increasing row order (`forest_moments_add`, the host column's body); an inner node writes zeros."""
    var k = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if k >= Int(nodes):
        return
    var at = k * FOREST_MOMENTS
    for j in range(FOREST_MOMENTS):
        out.unsafe_store(at + j, UInt64(0))
    if left.unsafe_load(k) != Int32(-1):
        return
    var lo = 0
    var hi = Int(rows)
    while lo < hi:
        var mid = (lo + hi) // 2
        if Int(keys.unsafe_load(mid)) < k:
            lo = mid + 1
        else:
            hi = mid
    var start = lo
    hi = Int(rows)
    while lo < hi:
        var mid = (lo + hi) // 2
        if Int(keys.unsafe_load(mid)) <= k:
            lo = mid + 1
        else:
            hi = mid
    for j in range(start, lo):
        var r = Int(ids.unsafe_load(j))
        forest_moments_add(out, at, w.unsafe_load(r) if has_w != Int32(0) else Float32(1.0),
                           y.unsafe_load(r) if has_y != Int32(0) else Float32(0.0))


def forest_tree_moments_device(forest: List[Int], x: Int, rows: Int, cols: Int, nodes: Int, row_major: Bool, y: Int,
                               w: Int, out: Int) raises:
    """`forest_tree_moments_host` on the glue's device: the leaves as keys, one stable radix sort of (leaf, row)
    pairs (core/stable_radix_sort.mojo: rows of a leaf stay in increasing order), then one thread per node. X, y, w
    and the tree go up once; the nodes x FOREST_MOMENTS words come down once."""
    if rows <= 0 or nodes <= 0:
        return
    var ctx = process_ctx["MojolearnTreesT39AuxiliaryV1"]()
    var dcol = ctx.enqueue_create_buffer[DType.int32](nodes)
    var dthr = ctx.enqueue_create_buffer[DType.float32](nodes)
    var dleft = ctx.enqueue_create_buffer[DType.int32](nodes)
    var dx = ctx.enqueue_create_buffer[DType.float32](rows * cols)
    var dy = ctx.enqueue_create_buffer[DType.float32](rows)
    var dw = ctx.enqueue_create_buffer[DType.float32](rows)
    var keys = ctx.enqueue_create_buffer[DType.uint32](rows)
    var ids = ctx.enqueue_create_buffer[DType.uint32](rows)
    var tk = ctx.enqueue_create_buffer[DType.uint32](rows)
    var tv = ctx.enqueue_create_buffer[DType.uint32](rows)
    var counts = ctx.enqueue_create_buffer[DType.int32](max(stable_radix_counts_len(rows), 1))
    var bsum = ctx.enqueue_create_buffer[DType.int32](max(stable_radix_bsum_len(rows), 1))
    var dout = ctx.enqueue_create_buffer[DType.uint64](nodes * FOREST_MOMENTS)
    ctx.enqueue_copy(dst_buf=dcol, src_ptr=AuxI32(unsafe_from_address=forest[1]))
    ctx.enqueue_copy(dst_buf=dthr, src_ptr=AuxF32(unsafe_from_address=forest[2]))
    ctx.enqueue_copy(dst_buf=dleft, src_ptr=AuxI32(unsafe_from_address=forest[3]))
    ctx.enqueue_copy(dst_buf=dx, src_ptr=AuxF32(unsafe_from_address=x))
    if y != 0:
        ctx.enqueue_copy(dst_buf=dy, src_ptr=AuxF32(unsafe_from_address=y))
    if w != 0:
        ctx.enqueue_copy(dst_buf=dw, src_ptr=AuxF32(unsafe_from_address=w))
    ctx.enqueue_function[_tree_leaf_kernel](dcol.unsafe_ptr(), dthr.unsafe_ptr(), dleft.unsafe_ptr(), dx.unsafe_ptr(),
        keys.unsafe_ptr(), ids.unsafe_ptr(), Int32(rows), Int32(cols), Int32(1) if row_major else Int32(0),
        grid_dim=(rows + 255) // 256, block_dim=256)
    var bits = 1
    while (1 << bits) < nodes:  # small-loop(the key width: the bits of the node count)
        bits += 1
    stable_radix_sort_pairs_u32(ctx, rows, bits, keys, ids, tk, tv, counts, bsum)
    ctx.enqueue_function[_tree_moments_kernel](keys.unsafe_ptr(), ids.unsafe_ptr(), dleft.unsafe_ptr(),
        dy.unsafe_ptr(), dw.unsafe_ptr(), dout.unsafe_ptr(), Int32(rows), Int32(nodes),
        Int32(1) if y != 0 else Int32(0), Int32(1) if w != 0 else Int32(0),
        grid_dim=(nodes + 127) // 128, block_dim=128)
    ctx.enqueue_copy(dst_ptr=MutPointer[UInt64, MutAnyOrigin](unsafe_from_address=out), src_buf=dout)
    ctx.synchronize()
    _ = dcol^
    _ = dthr^
    _ = dleft^
    _ = dx^
    _ = dy^
    _ = dw^
    _ = keys^
    _ = ids^
    _ = tk^
    _ = tv^
    _ = counts^
    _ = bsum^
    _ = dout^
