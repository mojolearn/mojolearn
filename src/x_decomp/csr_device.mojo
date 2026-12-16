# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device half of the sparse (CSR) randomized PCA (lane sc-sparse-pca-1,
2026-11-28; GPU binding only): the cells of x_decomp/csr_cells.mojo, one
thread per output, on the decomp lane's resident pool (x_decomp/resident.mojo).
Every entry enqueues on the family context and does not synchronize; the
kit's download is the only wait, as for the dense entries.

A CSR array lives in a pool buffer as its raw words (int32 offsets and
columns are stored bit for bit in the float32 pool; the kernels read them
through an int32 view of the same address).

Parallel by construction: the product launches rows x l threads, the
moments one thread per column, the transpose one thread per row chunk
(count, scatter) and per column (offsets), and the column-pointer scan is
the family's parallel block scan (x_decomp/graph_device.mojo `_xscan`,
integers: the same words in any order)."""
from max.gpu import block_dim, block_idx, thread_idx

from core.device_zero import enqueue_fill_addr
from x_decomp.cells import F32Ptr, I32Ptr
from x_decomp.csr_cells import (
    csc_chunk_rows, csc_chunks, csc_count_chunk_cell, csc_offsets_cell, csc_scatter_chunk_cell, csr_dot_cell,
    csr_segment_css_cell, csr_segment_sum_cell, csr_gram_blocks, csr_gram_block_cell, csr_cov_cell,
    csr_gram_words,
)
from x_decomp.device import TPB, _blocks, xd_ctx
from x_decomp.graph_device import _xscan
from x_decomp.resident import _ptr, pool_alloc, pool_free


@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _iview(p: F32Ptr) -> I32Ptr:
    return I32Ptr(unsafe_from_address=Int(p))


def csr_mm_kernel(ptr: I32Ptr, idx: I32Ptr, val: F32Ptr, q: F32Ptr, dst: F32Ptr, rows32: Int32, l32: Int32):
    # kernel sizes cross as Int32 (Int is not DevicePassable; the form of x_decomp/device.mojo's kernels)
    var rows = Int(rows32)
    var l = Int(l32)
    var t = _tid()
    if t < rows * l:
        var r = t // l
        var j = t - r * l
        dst.unsafe_store(t, csr_dot_cell(ptr, idx, val, q, r, j, l))


def csr_segment_sum_kernel(ptr: I32Ptr, val: F32Ptr, dst: F32Ptr, segments32: Int32):
    var segments = Int(segments32)
    var c = _tid()
    if c < segments:
        dst.unsafe_store(c, csr_segment_sum_cell(ptr, val, c))


def csr_segment_css_kernel(ptr: I32Ptr, val: F32Ptr, mean: F32Ptr, dst: F32Ptr, segments32: Int32, rows32: Int32):
    var segments = Int(segments32)
    var rows = Int(rows32)
    var c = _tid()
    if c < segments:
        dst.unsafe_store(c, csr_segment_css_cell(ptr, val, c, mean.unsafe_load(c), rows))


def csc_count_kernel(ptr: I32Ptr, idx: I32Ptr, counts: I32Ptr, chunks32: Int32, chunk_rows32: Int32, rows32: Int32,
                     cols32: Int32):
    var chunks = Int(chunks32)
    var chunk_rows = Int(chunk_rows32)
    var rows = Int(rows32)
    var cols = Int(cols32)
    var b = _tid()
    if b < chunks:
        csc_count_chunk_cell(ptr, idx, counts, b, chunk_rows, rows, cols)


def csc_offsets_kernel(counts: I32Ptr, totals: I32Ptr, chunks32: Int32, cols32: Int32):
    var chunks = Int(chunks32)
    var cols = Int(cols32)
    var c = _tid()
    if c < cols:
        csc_offsets_cell(counts, totals, c, chunks, cols)


def csc_scatter_kernel(ptr: I32Ptr, idx: I32Ptr, val: F32Ptr, offsets: I32Ptr, colptr: I32Ptr, trow: I32Ptr,
                       tval: F32Ptr, chunks32: Int32, chunk_rows32: Int32, rows32: Int32, cols32: Int32):
    var chunks = Int(chunks32)
    var chunk_rows = Int(chunk_rows32)
    var rows = Int(rows32)
    var cols = Int(cols32)
    var b = _tid()
    if b < chunks:
        csc_scatter_chunk_cell(ptr, idx, val, offsets, colptr, trow, tval, b, chunk_rows, rows, cols)


def csr_gram_block_kernel(cptr: I32Ptr, crow: I32Ptr, cval: F32Ptr, ptr: I32Ptr, idx: I32Ptr, val: F32Ptr,
                          mean: F32Ptr, part: F32Ptr, blocks32: Int32, chunk_rows32: Int32, rows32: Int32,
                          cols32: Int32):
    var blocks = Int(blocks32)
    var chunk_rows = Int(chunk_rows32)
    var rows = Int(rows32)
    var cols = Int(cols32)
    var t = _tid()
    if t < blocks * cols:
        var blk = t // cols
        csr_gram_block_cell(cptr, crow, cval, ptr, idx, val, mean, part, blocks, blk, t - blk * cols, chunk_rows,
                            rows, cols)


def csr_cov_kernel(part: F32Ptr, blocks32: Int32, cols32: Int32, mean: F32Ptr, dst: F32Ptr, rows32: Int32,
                   inv: Float32):
    var blocks = Int(blocks32)
    var cols = Int(cols32)
    var rows = Int(rows32)
    var t = _tid()
    if t < cols * cols:
        var a = t // cols
        dst.unsafe_store(t, csr_cov_cell(part, blocks, cols, mean, rows, inv, a, t - a * cols))


def dev_csr_cov_run(cptr: Int, crow: Int, cval: Int, ptr: Int, idx: Int, val: Int, mean: Int, dst: Int, rows: Int,
                    cols: Int, nnz: Int, inv: Float32) raises:
    """dst (cols x cols) = the centred covariance of the CSR, enqueued (no
    sync): the zeroed partial Grams of the row blocks (one thread per block
    and column), then one thread per covariance entry. The partial ids are
    freed after the enqueue (the in-order context reuses them later)."""
    if cols <= 0:
        return
    var blocks = csr_gram_blocks(rows, cols)
    var chunk_rows = (rows + blocks - 1) // blocks
    # the three tables of every block (csr_cells.mojo CSR_GRAM_TABLES; audit-9), zero words (K: int32 0)
    var words = csr_gram_words(rows, cols)
    var ctx = xd_ctx()
    var pid = pool_alloc(words)
    var pp = _ptr(pid, words)
    enqueue_fill_addr[DType.float32](ctx, Int(pp), words, Float32(0))
    if nnz > 0:
        ctx.enqueue_function[csr_gram_block_kernel](
            _iview(_ptr(cptr, cols + 1)), _iview(_ptr(crow, max(nnz, 1))), _ptr(cval, max(nnz, 1)),
            _iview(_ptr(ptr, rows + 1)), _iview(_ptr(idx, max(nnz, 1))), _ptr(val, max(nnz, 1)),
            _ptr(mean, cols), pp, Int32(blocks), Int32(chunk_rows), Int32(rows), Int32(cols),
            grid_dim=_blocks(blocks * cols), block_dim=TPB)
    ctx.enqueue_function[csr_cov_kernel](pp, Int32(blocks), Int32(cols), _ptr(mean, cols), _ptr(dst, cols * cols),
                                         Int32(rows), inv,
                                         grid_dim=_blocks(cols * cols), block_dim=TPB)
    pool_free(pid)


def dev_csr_mm_run(ptr: Int, idx: Int, val: Int, q: Int, dst: Int, rows: Int, inner: Int, l: Int,
                   nnz: Int) raises:
    """dst (rows x l) = X q, enqueued (no sync): X the CSR in pool ids
    ptr / idx / val, q the dense inner x l pool matrix."""
    if rows * l <= 0:
        return
    var pp = _iview(_ptr(ptr, rows + 1))
    var pi = _iview(_ptr(idx, max(nnz, 1)))
    var pv = _ptr(val, max(nnz, 1))
    var pq = _ptr(q, max(inner * l, 1))
    var pd = _ptr(dst, rows * l)
    xd_ctx().enqueue_function[csr_mm_kernel](pp, pi, pv, pq, pd, Int32(rows), Int32(l), grid_dim=_blocks(rows * l),
                                             block_dim=TPB)


def dev_csr_segment_sums_run(ptr: Int, val: Int, dst: Int, segments: Int, nnz: Int) raises:
    """dst[c] = the stored sum of segment c, enqueued (no sync)."""
    if segments <= 0:
        return
    var pp = _iview(_ptr(ptr, segments + 1))
    var pv = _ptr(val, max(nnz, 1))
    var pd = _ptr(dst, segments)
    xd_ctx().enqueue_function[csr_segment_sum_kernel](pp, pv, pd, Int32(segments), grid_dim=_blocks(segments),
                                                      block_dim=TPB)


def dev_csr_segment_css_run(ptr: Int, val: Int, mean: Int, dst: Int, segments: Int, rows: Int, nnz: Int) raises:
    """dst[c] = column c's centred sum of squares about mean[c], enqueued (no sync)."""
    if segments <= 0:
        return
    var pp = _iview(_ptr(ptr, segments + 1))
    var pv = _ptr(val, max(nnz, 1))
    var pm = _ptr(mean, segments)
    var pd = _ptr(dst, segments)
    xd_ctx().enqueue_function[csr_segment_css_kernel](pp, pv, pm, pd, Int32(segments), Int32(rows), grid_dim=_blocks(segments),
                                                      block_dim=TPB)


def dev_csr_transpose_run(ptr: Int, idx: Int, val: Int, tptr: Int, trow: Int, tval: Int, rows: Int, cols: Int,
                          nnz: Int) raises:
    """The CSC form of the CSR (tptr: cols + 1 offsets; trow, tval: nnz
    words), enqueued: zeroed chunk counts, counts per chunk, per-column
    offsets and totals, the block scan of the totals into the column
    pointers, the scatter. The scratch ids are freed after the enqueue (the
    pool's in-order context reuses them only after these launches)."""
    if cols <= 0:
        return
    var chunks = csc_chunks(rows, cols)
    var chunk_rows = csc_chunk_rows(rows, chunks)
    var ctx = xd_ctx()
    var count_words = chunks * cols
    var cid = pool_alloc(count_words)
    var sid = pool_alloc(cols)
    var pc = _iview(_ptr(cid, count_words))
    var ps = _iview(_ptr(sid, cols))
    var pp = _iview(_ptr(ptr, rows + 1))
    var pi = _iview(_ptr(idx, max(nnz, 1)))
    var pv = _ptr(val, max(nnz, 1))
    var ptp = _iview(_ptr(tptr, cols + 1))
    var ptr_rows = _iview(_ptr(trow, max(nnz, 1)))
    var ptv = _ptr(tval, max(nnz, 1))
    enqueue_fill_addr[DType.int32](ctx, Int(pc), count_words, Int32(0))
    if rows > 0:
        ctx.enqueue_function[csc_count_kernel](pp, pi, pc, Int32(chunks), Int32(chunk_rows), Int32(rows), Int32(cols),
                                               grid_dim=_blocks(chunks),
                                               block_dim=TPB)
    ctx.enqueue_function[csc_offsets_kernel](pc, ps, Int32(chunks), Int32(cols), grid_dim=_blocks(cols), block_dim=TPB)
    _xscan(ctx, ps, ptp, cols, cols + 1)
    if rows > 0 and nnz > 0:
        ctx.enqueue_function[csc_scatter_kernel](pp, pi, pv, pc, ptp, ptr_rows, ptv, Int32(chunks), Int32(chunk_rows),
                                                 Int32(rows), Int32(cols),
                                                 grid_dim=_blocks(chunks), block_dim=TPB)
    pool_free(sid)
    pool_free(cid)
