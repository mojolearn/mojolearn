# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The host column of the sparse (CSR) randomized PCA (lane sc-sparse-pca-1,
2026-11-28) and of the quasi-Newton solver's sparse operand
(glm/host/qn_sparse_host.mojo): the cells of core/csr_cells.mojo split across the host
cores. Every task writes outputs no other task writes and computes each
output with the cell the device thread runs, so the words do not depend on
the task count. No GPU import: compiled into the host binding too.

The one serial step is the column-pointer scan of the transpose (an
exclusive prefix over the column counts, `cols` integer adds once per fit):
a scan is serial by nature and integer, and it reads one word per column."""
from core.host_parallel import host_parallelize
from core.csr_cells import (
    F32Ptr, I32Ptr, csc_chunk_rows, csc_chunks, csc_count_chunk_cell, csc_offsets_cell, csc_scatter_chunk_cell, csr_dot_cell,
    csr_segment_css_cell, csr_segment_sum_cell, csr_gram_blocks, csr_gram_block_cell, csr_cov_cell,
    csr_gram_words,
)

#: Rows (or columns) per host task of the products and the moments: a size
#: rule over the work grain, not a dataset shape.
comptime _CSR_TASK_ROWS = 64


def csr_mm_host(ptr: I32Ptr, idx: I32Ptr, val: F32Ptr, q: F32Ptr, dst: F32Ptr, rows: Int, l: Int):
    """dst (rows x l) = X Q: `csr_dot_cell` per output, rows split in tasks."""
    if rows * l <= 0:
        return
    var tasks = (rows + _CSR_TASK_ROWS - 1) // _CSR_TASK_ROWS

    def task(t: Int) {imm ptr, imm idx, imm val, imm q, imm dst, imm rows, imm l}:
        var r1 = min(rows, (t + 1) * _CSR_TASK_ROWS)
        for r in range(t * _CSR_TASK_ROWS, r1):  # this task's rows: one output row each
            for j in range(l):
                dst.unsafe_store(r * l + j, csr_dot_cell(ptr, idx, val, q, r, j, l))

    host_parallelize(task, tasks, 4 * Int(ptr[unsafe_offset=rows]) * l)


def csr_segment_sums_host(ptr: I32Ptr, val: F32Ptr, dst: F32Ptr, segments: Int):
    """dst[c] = `csr_segment_sum_cell` for every segment (CSC column)."""
    if segments <= 0:
        return
    var tasks = (segments + _CSR_TASK_ROWS - 1) // _CSR_TASK_ROWS

    def task(t: Int) {imm ptr, imm val, imm dst, imm segments}:
        for c in range(t * _CSR_TASK_ROWS, min(segments, (t + 1) * _CSR_TASK_ROWS)):  # this task's columns
            dst.unsafe_store(c, csr_segment_sum_cell(ptr, val, c))

    host_parallelize(task, tasks, 2 * Int(ptr[unsafe_offset=segments]))


def csr_segment_css_host(ptr: I32Ptr, val: F32Ptr, mean: F32Ptr, dst: F32Ptr, segments: Int, rows: Int):
    """dst[c] = `csr_segment_css_cell` (column c's centred sum of squares)."""
    if segments <= 0:
        return
    var tasks = (segments + _CSR_TASK_ROWS - 1) // _CSR_TASK_ROWS

    def task(t: Int) {imm ptr, imm val, imm mean, imm dst, imm segments, imm rows}:
        for c in range(t * _CSR_TASK_ROWS, min(segments, (t + 1) * _CSR_TASK_ROWS)):  # this task's columns
            dst.unsafe_store(c, csr_segment_css_cell(ptr, val, c, mean.unsafe_load(c), rows))

    host_parallelize(task, tasks, 8 * (Int(ptr[unsafe_offset=segments]) + segments))


def csr_cov_host(cptr: I32Ptr, crow: I32Ptr, cval: F32Ptr, ptr: I32Ptr, idx: I32Ptr, val: F32Ptr, mean: F32Ptr,
                 dst: F32Ptr, rows: Int, cols: Int, inv: Float32):
    """dst (cols x cols) = the centred covariance of the CSR (its CSC form
    cptr / crow / cval beside it): the partial Grams of the row blocks (one
    task per block and column run), then each entry's ascending fold of the
    blocks and its centring (rows of dst split in tasks). The cells of the
    device, so the same words."""
    if cols <= 0:
        return
    var blocks = csr_gram_blocks(rows, cols)
    var chunk_rows = (rows + blocks - 1) // blocks
    # the three tables of every block (csr_cells.mojo CSR_GRAM_TABLES; audit-9), zero words (K: int32 0)
    var part = List[Float32](length=csr_gram_words(rows, cols), fill=Float32(0))
    var pp = F32Ptr(unsafe_from_address=Int(part.unsafe_ptr()))
    var runs = (cols + _CSR_TASK_ROWS - 1) // _CSR_TASK_ROWS

    def gram(t: Int) {imm cptr, imm crow, imm cval, imm ptr, imm idx, imm val, imm mean, imm pp, imm blocks, imm runs, imm chunk_rows, imm rows, imm cols}:
        var blk = t // runs
        var run = t - blk * runs
        for a in range(run * _CSR_TASK_ROWS, min(cols, (run + 1) * _CSR_TASK_ROWS)):  # this task's columns
            csr_gram_block_cell(cptr, crow, cval, ptr, idx, val, mean, pp, blocks, blk, a, chunk_rows, rows, cols)

    host_parallelize(gram, blocks * runs, 8 * Int(ptr[unsafe_offset=rows]) * cols)

    def finish(t: Int) {imm pp, imm blocks, imm cols, imm mean, imm dst, imm rows, imm inv}:
        for a in range(t * _CSR_TASK_ROWS, min(cols, (t + 1) * _CSR_TASK_ROWS)):  # this task's covariance rows
            for b in range(cols):
                dst.unsafe_store(a * cols + b, csr_cov_cell(pp, blocks, cols, mean, rows, inv, a, b))

    host_parallelize(finish, runs, 8 * cols * cols * blocks)
    _ = len(part)


def csr_transpose_host(ptr: I32Ptr, idx: I32Ptr, val: F32Ptr, tptr: I32Ptr, trow: I32Ptr, tval: F32Ptr,
                       rows: Int, cols: Int):
    """The CSC form of the rows x cols CSR (tptr: cols + 1 offsets, trow and
    tval: nnz words), each column's entries in ascending row order: chunk
    counts (one task per chunk), per-column offsets (columns split in
    tasks), the serial column-pointer scan, the scatter (one task per
    chunk). The same cells as the device, so the same words."""
    var chunks = csc_chunks(rows, cols)
    var chunk_rows = csc_chunk_rows(rows, chunks)
    var counts = List[Int32](length=max(chunks * cols, 1), fill=Int32(0))
    var totals = List[Int32](length=max(cols, 1), fill=Int32(0))
    var pc = I32Ptr(unsafe_from_address=Int(counts.unsafe_ptr()))
    var pt = I32Ptr(unsafe_from_address=Int(totals.unsafe_ptr()))

    def count(b: Int) {imm ptr, imm idx, imm pc, imm chunk_rows, imm rows, imm cols}:
        csc_count_chunk_cell(ptr, idx, pc, b, chunk_rows, rows, cols)

    host_parallelize(count, chunks, 4 * Int(ptr[unsafe_offset=rows]) + cols * chunks)
    var col_tasks = (cols + _CSR_TASK_ROWS - 1) // _CSR_TASK_ROWS

    def offsets(t: Int) {imm pc, imm pt, imm chunks, imm cols}:
        for c in range(t * _CSR_TASK_ROWS, min(cols, (t + 1) * _CSR_TASK_ROWS)):  # this task's columns
            csc_offsets_cell(pc, pt, c, chunks, cols)

    host_parallelize(offsets, col_tasks, 2 * cols * chunks)
    # serial by nature (see the module docstring): cols integer adds
    var running = Int32(0)
    for c in range(cols):  # small-loop(one column pointer per feature, once per fit)
        tptr.unsafe_store(c, running)
        running += totals[c]
    tptr.unsafe_store(cols, running)

    def scatter(b: Int) {imm ptr, imm idx, imm val, imm pc, imm tptr, imm trow, imm tval, imm chunk_rows, imm rows, imm cols}:
        csc_scatter_chunk_cell(ptr, idx, val, pc, tptr, trow, tval, b, chunk_rows, rows, cols)

    host_parallelize(scatter, chunks, 8 * Int(ptr[unsafe_offset=rows]))
    _ = len(counts)
    _ = len(totals)
