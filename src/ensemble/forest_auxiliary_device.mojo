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
    forest_log_word,
)
from core.device_fold import device_exclusive_scan_total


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
