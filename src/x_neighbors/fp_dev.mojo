# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device column of the fingerprint operations (lane chem-graph-1,
2026-11-29): `x_neighbors/fp_items.mojo`'s items as threads, on the
x_neighbors lane's one stream (`device_ops.xn_ctx`). Each operation uploads
its rows once (the query rows are the index rows when the caller passed the
same address), runs its launches in order, downloads its outputs and
synchronizes once at its end; only the radius count's total crosses back
between the two radius operations, because the caller sizes the result with
it. Device buffers are allocator-aligned, so the popcount word is chosen by
the row's byte count alone (`fp_word_bytes(row_bytes, 0, 0)`).

WHERE THEY RUN (lane w1142): on the device the calling thread is bound to, when every word of the call lies in host
memory (`fp_on_plan_device`); a word that names a hand-off slot keeps the call on device 0, where the slots lie. Before,
all of them ran on device 0: an estimator over several devices searched every block there, whatever devices it named.
The published entry (native_descriptor_device.mojo) takes the device-work lock of the same device."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.fold_x_device import fold_x_emit, fold_x_fill, fold_x_store_into
from x_neighbors.device_ops import xn_ctx, xn_plan_ctx, _grid, _tid, BLOCK
from x_neighbors.fp_items import (
    FP, IP, BP, FP_SCAN_BLOCK, fp_chunks, fp_chunk_rows, fp_word_bytes, fp_row_bytes, fp_check_item,
    fp_check_fold_item, fp_pair_item, fp_knn_chunk_item, fp_knn_merge_item, fp_radius_count_item,
    fp_scan_part_item, fp_scan_top_item, fp_scan_fill_item, fp_indptr_item, fp_radius_emit_item,
)


#: the fingerprint operations' numbers in the published entry's table (native_descriptor_ops.mojo: 73 + the auxiliary
#: operation's, native_descriptor_aux_device.mojo 19 to 23), and the most addresses one of them has
comptime FP_FIRST_OPERATION = 92
comptime FP_LAST_OPERATION = 96
comptime _FP_MOST_WORDS = 5


def fp_on_plan_device(operation: Int, words: Int, count: Int) -> Bool:
    """Whether the published entry's `operation` runs on the calling thread's device (module note WHERE THEY RUN): one of the
    fingerprint operations, none of whose `count` address words at `words` names a slot. Two compares for any other."""
    if operation < FP_FIRST_OPERATION or operation > FP_LAST_OPERATION or words == 0:
        return False
    var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=words)
    for i in range(min(count, _FP_MOST_WORDS)):  # small-loop(the operation's addresses)
        if a[unsafe_offset=i] < 0:
            return False
    return True


def _fp_ctx(there: Bool) raises -> DeviceContext:
    """The context of a call one of whose words names a slot (`there`), or of one that has none (module note)."""
    return xn_ctx() if there else xn_plan_ctx()


def _bytes(ctx: DeviceContext, addr: Int, count: Int) raises -> DeviceBuffer[DType.uint8]:
    var buf = ctx.enqueue_create_buffer[DType.uint8](count if count > 0 else 1)
    if addr < 0 and count > 0:
        # MinMax counts in a hand-off slot (lane w833; core/fold_x_device.mojo): float32 words, copied device to device
        fold_x_fill(ctx, buf.create_sub_buffer[DType.float32](0, count // 4), addr, count // 4)
    elif count > 0:
        ctx.enqueue_copy(dst_buf=buf, src_ptr=BP(unsafe_from_address=addr))
    return buf^


def _land_i(ctx: DeviceContext, words: DeviceBuffer[DType.int32], addr: Int, count: Int) raises:
    """`count` int32 words of an operation to `addr`: the download, enqueued (the caller waits), or for a hand-off word
    (core/fold_x_word.mojo: an answer that stays on the device, lane w911a) one copy into its slot."""
    if count <= 0:
        return
    if addr < 0:
        fold_x_store_into(ctx, addr, words.create_sub_buffer[DType.float32](0, count), count)
    else:
        ctx.enqueue_copy(dst_ptr=IP(unsafe_from_address=addr), src_buf=words.create_sub_buffer[DType.int32](0, count))


def _blocks(count: Int) -> Int:
    return (count + FP_SCAN_BLOCK - 1) // FP_SCAN_BLOCK if count > 0 else 0


def _launch_dims(count: Int) -> Int:
    return BLOCK if count > 1 else 1


# ------------------------------------------------------------------ kernels


def fp_check_kernel(x: BP, part: IP, count_: Int64, blocks_: Int64):
    var t = _tid()
    if t < Int(blocks_):
        fp_check_item(t, x, part, Int(count_))


def fp_check_fold_kernel(part: IP, info: IP, blocks_: Int64):
    if _tid() == 0:
        fp_check_fold_item(0, part, info, Int(blocks_))


def fp_pair_kernel(x: BP, y: BP, res: FP, n_: Int64, m_: Int64, width_: Int64, word_: Int64, metric_: Int64,
                   dist_: Int64):
    var t = _tid()
    var m = Int(m_)
    if t < Int(n_) * m:
        fp_pair_item(t, x, y, res, m, Int(width_), Int(word_), Int(metric_), Int(dist_))


def fp_knn_chunk_kernel(x: BP, y: BP, cd: FP, ci: IP, cells_: Int64, m_: Int64, width_: Int64, word_: Int64,
                        metric_: Int64, k_: Int64, chunks_: Int64, rows_: Int64, exclude_self_: Int64):
    var t = _tid()
    if t < Int(cells_):
        fp_knn_chunk_item(t, x, y, cd, ci, Int(m_), Int(width_), Int(word_), Int(metric_), Int(k_), Int(chunks_),
                          Int(rows_), Int(exclude_self_))


def fp_knn_merge_kernel(cd: FP, ci: IP, dist: FP, idx: IP, n_: Int64, k_: Int64, chunks_: Int64):
    var t = _tid()
    if t < Int(n_):
        fp_knn_merge_item(t, cd, ci, dist, idx, Int(k_), Int(chunks_))


def fp_radius_count_kernel(x: BP, y: BP, cnt: IP, cells_: Int64, m_: Int64, width_: Int64, word_: Int64,
                           metric_: Int64, chunks_: Int64, rows_: Int64, exclude_self_: Int64, radius: Float32):
    var t = _tid()
    if t < Int(cells_):
        fp_radius_count_item(t, x, y, cnt, Int(m_), Int(width_), Int(word_), Int(metric_), Int(chunks_), Int(rows_),
                             Int(exclude_self_), radius)


def fp_scan_part_kernel(cnt: IP, part: IP, cells_: Int64, blocks_: Int64):
    var t = _tid()
    if t < Int(blocks_):
        fp_scan_part_item(t, cnt, part, Int(cells_))


def fp_scan_top_kernel(part: IP, info: IP, blocks_: Int64):
    if _tid() == 0:
        fp_scan_top_item(0, part, info, Int(blocks_))


def fp_scan_fill_kernel(cnt: IP, part: IP, off: IP, cells_: Int64, blocks_: Int64):
    var t = _tid()
    if t < Int(blocks_):
        fp_scan_fill_item(t, cnt, part, off, Int(cells_))


def fp_indptr_kernel(off: IP, info: IP, indptr: IP, n_: Int64, chunks_: Int64):
    var t = _tid()
    if t <= Int(n_):
        fp_indptr_item(t, off, info, indptr, Int(n_), Int(chunks_))


def fp_radius_emit_kernel(x: BP, y: BP, off: IP, out_idx: IP, out_dist: FP, cells_: Int64, m_: Int64,
                          width_: Int64, word_: Int64, metric_: Int64, chunks_: Int64, rows_: Int64,
                          exclude_self_: Int64, radius: Float32):
    var t = _tid()
    if t < Int(cells_):
        fp_radius_emit_item(t, x, y, off, out_idx, out_dist, Int(m_), Int(width_), Int(word_), Int(metric_),
                            Int(chunks_), Int(rows_), Int(exclude_self_), radius)


# ------------------------------------------------------------------ operations


def op_fp_check(x: Int, info: Int, count: Int) raises:
    """MinMax admission on the device: info[0] = 1 when one of the `count`
    float32 values at x is negative or not finite."""
    var ctx = _fp_ctx(x < 0 or info < 0)
    var d_x = _bytes(ctx, x, count * 4)
    var nb = max(_blocks(count), 1)
    var d_part = ctx.enqueue_create_buffer[DType.int32](nb)
    var d_info = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_function[fp_check_kernel](d_x.unsafe_ptr(), d_part.unsafe_ptr(), Int64(count), Int64(_blocks(count)),
                                          grid_dim=_grid(nb), block_dim=_launch_dims(nb))
    ctx.enqueue_function[fp_check_fold_kernel](d_part.unsafe_ptr(), d_info.unsafe_ptr(), Int64(_blocks(count)),
                                               grid_dim=1, block_dim=1)
    ctx.enqueue_copy(dst_ptr=IP(unsafe_from_address=info), src_buf=d_info)
    ctx.synchronize()
    _ = d_x^
    _ = d_part^
    _ = d_info^
    _ = ctx^


def op_fp_pairs(x: Int, y: Int, res: Int, n: Int, m: Int, width: Int, metric: Int, dist: Int) raises:
    """The n x m similarity (dist == 0) or distance matrix of x's rows against
    y's rows."""
    var ctx = _fp_ctx(x < 0 or y < 0 or res < 0)
    var rb = fp_row_bytes(metric, width)
    var word = fp_word_bytes(rb, 0, 0)
    var d_x = _bytes(ctx, x, n * rb)
    var same = y == x and m == n
    var d_y = _bytes(ctx, y, 0 if same else m * rb)
    var d_res = ctx.enqueue_create_buffer[DType.float32](max(n * m, 1))
    # x and y are the same rows when `same`: one any-origin pointer passed twice, not two mutable borrows of one
    # buffer (the form of x_neighbors/ocsvm_dev.mojo `op_ocsvm_x`)
    var px: BP = d_x.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var py: BP = px if same else d_y.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    ctx.enqueue_function[fp_pair_kernel](
        px, py, d_res.unsafe_ptr(), Int64(n), Int64(m), Int64(width), Int64(word), Int64(metric),
        Int64(dist), grid_dim=_grid(n * m), block_dim=_launch_dims(n * m),
    )
    # (lane w911: a negative `res` names the slot of an answer that stays on the device; no value of it is a NaN, so there
    # is nothing to publish) waits either way
    fold_x_emit(ctx, d_res, res, n * m)
    _ = d_x^
    _ = d_y^
    _ = d_res^
    _ = ctx^


struct FpKnnRun(Movable):
    """The buffers of one search `fp_knn_queued` queued: its answer, n x k distances and row numbers, and what its launches
    read. The caller names it after its own next wait on the search's context."""
    var dist: DeviceBuffer[DType.float32]
    var ids: DeviceBuffer[DType.int32]
    var x: DeviceBuffer[DType.uint8]
    var y: DeviceBuffer[DType.uint8]
    var chunk_dist: DeviceBuffer[DType.float32]
    var chunk_ids: DeviceBuffer[DType.int32]

    def __init__(out self, var dist: DeviceBuffer[DType.float32], var ids: DeviceBuffer[DType.int32],
                 var x: DeviceBuffer[DType.uint8], var y: DeviceBuffer[DType.uint8],
                 var chunk_dist: DeviceBuffer[DType.float32], var chunk_ids: DeviceBuffer[DType.int32]):
        self.dist = dist^
        self.ids = ids^
        self.x = x^
        self.y = y^
        self.chunk_dist = chunk_dist^
        self.chunk_ids = chunk_ids^


def op_fp_knn(x: Int, y: Int, dist: Int, idx: Int, n: Int, m: Int, width: Int, metric: Int, k: Int,
              exclude_self: Int) raises:
    """The k nearest index rows (distance ascending, the lower index on a tie)
    of every query row (`fp_knn_queued`), to `dist` and `idx`."""
    var ctx = _fp_ctx(x < 0 or y < 0 or dist < 0 or idx < 0)
    var run = fp_knn_queued(ctx, x, y, n, m, width, metric, k, exclude_self)
    # (either may be a hand-off word: lane w911a) the indices first, then the distances and the one wait
    _land_i(ctx, run.ids, idx, n * k)
    fold_x_emit(ctx, run.dist, dist, n * k)
    _ = run^
    _ = ctx^


def fp_knn_queued(ctx: DeviceContext, x: Int, y: Int, n: Int, m: Int, width: Int, metric: Int, k: Int,
                  exclude_self: Int) raises -> FpKnnRun:
    """The search of `op_fp_knn` queued on `ctx`, its answer left there (lane w1142: a block of a search over several
    devices puts it into the room, neighbors/shard_room_device.mojo): (query row, chunk) items, then one merge per query
    row when there is more than one chunk. No wait."""
    var rb = fp_row_bytes(metric, width)
    var word = fp_word_bytes(rb, 0, 0)
    var chunks = fp_chunks(n, m)
    var rows = fp_chunk_rows(m, chunks)
    var d_x = _bytes(ctx, x, n * rb)
    var same = y == x and m == n
    var d_y = _bytes(ctx, y, 0 if same else m * rb)
    # one any-origin pointer passed twice when `same` (as in op_fp_pairs)
    var px: BP = d_x.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var py: BP = px if same else d_y.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var cells = n * chunks
    var d_dist = ctx.enqueue_create_buffer[DType.float32](max(n * k, 1))
    var d_idx = ctx.enqueue_create_buffer[DType.int32](max(n * k, 1))
    # one chunk: the chunk items write the result itself (no scratch, no merge)
    var d_cd = ctx.enqueue_create_buffer[DType.float32](max(cells * k, 1) if chunks > 1 else 1)
    var d_ci = ctx.enqueue_create_buffer[DType.int32](max(cells * k, 1) if chunks > 1 else 1)
    var pcd = d_cd.unsafe_ptr() if chunks > 1 else d_dist.unsafe_ptr()
    var pci = d_ci.unsafe_ptr() if chunks > 1 else d_idx.unsafe_ptr()
    ctx.enqueue_function[fp_knn_chunk_kernel](
        px, py, pcd, pci, Int64(cells), Int64(m), Int64(width), Int64(word), Int64(metric), Int64(k),
        Int64(chunks), Int64(rows), Int64(exclude_self), grid_dim=_grid(cells), block_dim=_launch_dims(cells),
    )
    if chunks > 1:
        ctx.enqueue_function[fp_knn_merge_kernel](
            d_cd.unsafe_ptr(), d_ci.unsafe_ptr(), d_dist.unsafe_ptr(), d_idx.unsafe_ptr(), Int64(n), Int64(k),
            Int64(chunks), grid_dim=_grid(n), block_dim=_launch_dims(n),
        )
    return FpKnnRun(d_dist^, d_idx^, d_x^, d_y^, d_cd^, d_ci^)


def op_fp_radius_count(x: Int, y: Int, off: Int, indptr: Int, info: Int, n: Int, m: Int, width: Int, metric: Int,
                       exclude_self: Int, radius: Float32) raises:
    """The radius result's offsets: per (query row, chunk) cell its exclusive
    offset to `off` (n * chunks words), the CSR row offsets to `indptr`
    (n + 1 words) and the total to info[0]."""
    var ctx = _fp_ctx(x < 0 or y < 0 or off < 0 or indptr < 0 or info < 0)
    var rb = fp_row_bytes(metric, width)
    var word = fp_word_bytes(rb, 0, 0)
    var chunks = fp_chunks(n, m)
    var rows = fp_chunk_rows(m, chunks)
    var d_x = _bytes(ctx, x, n * rb)
    var same = y == x and m == n
    var d_y = _bytes(ctx, y, 0 if same else m * rb)
    # one any-origin pointer passed twice when `same` (as in op_fp_pairs)
    var px: BP = d_x.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var py: BP = px if same else d_y.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var cells = n * chunks
    var nb = _blocks(cells)
    var d_cnt = ctx.enqueue_create_buffer[DType.int32](max(cells, 1))
    var d_off = ctx.enqueue_create_buffer[DType.int32](max(cells, 1))
    var d_part = ctx.enqueue_create_buffer[DType.int32](max(nb, 1))
    var d_info = ctx.enqueue_create_buffer[DType.int32](1)
    var d_indptr = ctx.enqueue_create_buffer[DType.int32](n + 1)
    ctx.enqueue_function[fp_radius_count_kernel](
        px, py, d_cnt.unsafe_ptr(), Int64(cells), Int64(m), Int64(width), Int64(word), Int64(metric),
        Int64(chunks), Int64(rows), Int64(exclude_self), radius, grid_dim=_grid(cells), block_dim=_launch_dims(cells),
    )
    ctx.enqueue_function[fp_scan_part_kernel](d_cnt.unsafe_ptr(), d_part.unsafe_ptr(), Int64(cells), Int64(nb),
                                              grid_dim=_grid(nb), block_dim=_launch_dims(nb))
    ctx.enqueue_function[fp_scan_top_kernel](d_part.unsafe_ptr(), d_info.unsafe_ptr(), Int64(nb),
                                             grid_dim=1, block_dim=1)
    ctx.enqueue_function[fp_scan_fill_kernel](d_cnt.unsafe_ptr(), d_part.unsafe_ptr(), d_off.unsafe_ptr(),
                                              Int64(cells), Int64(nb), grid_dim=_grid(nb), block_dim=_launch_dims(nb))
    ctx.enqueue_function[fp_indptr_kernel](d_off.unsafe_ptr(), d_info.unsafe_ptr(), d_indptr.unsafe_ptr(), Int64(n),
                                           Int64(chunks), grid_dim=_grid(n + 1), block_dim=_launch_dims(n + 1))
    _land_i(ctx, d_off, off, cells)
    _land_i(ctx, d_indptr, indptr, n + 1)
    ctx.enqueue_copy(dst_ptr=IP(unsafe_from_address=info), src_buf=d_info)
    ctx.synchronize()
    _ = d_x^
    _ = d_y^
    _ = d_cnt^
    _ = d_off^
    _ = d_part^
    _ = d_info^
    _ = d_indptr^
    _ = ctx^


def op_fp_radius_emit(x: Int, y: Int, off: Int, out_idx: Int, out_dist: Int, n: Int, m: Int, width: Int,
                      metric: Int, exclude_self: Int, nnz: Int, radius: Float32) raises:
    """The radius result's columns and distances at the offsets
    `op_fp_radius_count` wrote (nnz entries in all)."""
    var ctx = _fp_ctx(x < 0 or y < 0 or off < 0 or out_idx < 0 or out_dist < 0)
    var rb = fp_row_bytes(metric, width)
    var word = fp_word_bytes(rb, 0, 0)
    var chunks = fp_chunks(n, m)
    var rows = fp_chunk_rows(m, chunks)
    var cells = n * chunks
    var d_x = _bytes(ctx, x, n * rb)
    var same = y == x and m == n
    var d_y = _bytes(ctx, y, 0 if same else m * rb)
    # one any-origin pointer passed twice when `same` (as in op_fp_pairs)
    var px: BP = d_x.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var py: BP = px if same else d_y.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var d_off = ctx.enqueue_create_buffer[DType.int32](max(cells, 1))
    if cells > 0 and off < 0:  # (the count's own words, left on the device: lane w911a)
        fold_x_fill(ctx, d_off.create_sub_buffer[DType.float32](0, cells), off, cells)
    elif cells > 0:
        ctx.enqueue_copy(dst_buf=d_off, src_ptr=IP(unsafe_from_address=off))
    var d_idx = ctx.enqueue_create_buffer[DType.int32](max(nnz, 1))
    var d_dist = ctx.enqueue_create_buffer[DType.float32](max(nnz, 1))
    ctx.enqueue_function[fp_radius_emit_kernel](
        px, py, d_off.unsafe_ptr(), d_idx.unsafe_ptr(), d_dist.unsafe_ptr(), Int64(cells), Int64(m),
        Int64(width), Int64(word), Int64(metric), Int64(chunks), Int64(rows), Int64(exclude_self), radius,
        grid_dim=_grid(cells), block_dim=_launch_dims(cells),
    )
    _land_i(ctx, d_idx, out_idx, nnz)
    fold_x_emit(ctx, d_dist, out_dist, nnz)  # waits
    _ = d_x^
    _ = d_y^
    _ = d_off^
    _ = d_idx^
    _ = d_dist^
    _ = ctx^
