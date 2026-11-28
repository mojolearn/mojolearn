# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The arithmetic of the sparse (CSR) randomized PCA and TruncatedSVD (lane
sc-sparse-pca-1, 2026-11-28): ONE body per operation, called by the device
kernels (x_decomp/csr_device.mojo, one thread per output) and by the host
column (x_decomp/csr_host.mojo, the same output per task index). No launch,
no allocation, no Python here.

A CSR matrix is three raw word arrays: `ptr` (rows + 1 int32 offsets),
`idx` (nnz int32 columns), `val` (nnz float32 values). Its transpose (the
CSC form, built once per fit by `csc_count_chunk_cell`, `csc_offsets_cell`
and `csc_scatter_chunk_cell`) is the same three arrays of the transposed
matrix, so both products of the power iteration are the ONE row product
`csr_dot_cell`.

IDENTICAL ON EVERY VENDOR AND THE HOST COLUMN:
  * each output of a product is one thread's fold over its row's stored
    entries in storage order: the entries are cut into consecutive blocks
    of FOLD_BLOCK (the decomp lane's block rule, DEVIATION 5300: a function
    of the row length only), each block folded ascending with one pinned
    multiply-add per entry (`identical_mul_add`, every operand and result
    through `ftz`), the block partials added ascending; no atomics, no tree,
    no split across threads;
  * the transpose places the entries of each column in ascending row order
    (chunks of rows ascending, rows ascending inside a chunk, a row's
    entries in storage order), whatever the chunk count: the CSC words do
    not depend on the split, and integer counts are exact in any order;
  * the column moments are folds of the same block rule over a column's
    stored entries, plus one pinned term for its implicit zeros.
"""
from checks.numerics import ftz, identical_mul_add
from x_decomp.cells import F32Ptr, I32Ptr, FOLD_BLOCK, add, mul, sub

#: The transpose's row chunks: at least this many rows each (a size rule:
#: below it a chunk's count row costs more than its rows), and ...
comptime CSC_MIN_CHUNK_ROWS = 256
#: ... at most this many count words in all (chunks x columns), so the
#: count table stays a bounded fraction of device memory at any width.
comptime CSC_COUNT_WORDS = 1 << 24


#: The sparse covariance's row blocks (lane sc-sparse-pca-1, the orchestrator's addition of 2026-11-28): at
#: least this many rows each (a size rule over the work grain), and ...
comptime CSR_GRAM_MIN_ROWS = 2048
#: ... at most this many partial-Gram words in all (blocks x d x d), a bounded workspace at any width.
comptime CSR_GRAM_PARTIAL_WORDS = 1 << 26


@always_inline
def csr_gram_blocks(rows: Int, cols: Int) -> Int:
    """The sparse Gram's row-block count, a function of the shape only (never
    of the device): it fixes how each Gram entry's fold is grouped, so the
    same on every vendor and the host column."""
    var by_rows = (rows + CSR_GRAM_MIN_ROWS - 1) // CSR_GRAM_MIN_ROWS
    var by_words = CSR_GRAM_PARTIAL_WORDS // max(cols * cols, 1)
    if by_words < 1:
        by_words = 1
    var blocks = min(by_rows, by_words)
    return blocks if blocks > 1 else 1


@always_inline
def csr_lower_bound(rows_of: I32Ptr, p0: Int, p1: Int, r: Int) -> Int:
    """The first position in [p0, p1) whose row word is >= r (the CSC rows of
    a column ascend), p1 when none: a binary search, integers only."""
    var lo = p0
    var hi = p1
    while lo < hi:
        var mid = (lo + hi) // 2
        if Int(rows_of.unsafe_load(mid)) < r:
            lo = mid + 1
        else:
            hi = mid
    return lo


@always_inline
def csr_gram_block_cell(cptr: I32Ptr, crow: I32Ptr, cval: F32Ptr, ptr: I32Ptr, idx: I32Ptr, val: F32Ptr,
                        part: F32Ptr, blk: Int, a: Int, chunk_rows: Int, rows: Int, cols: Int):
    """Row a of block blk's partial Gram (zeroed before): for each stored
    entry (r, x[r, a]) of column a with r in the block's rows, ascending r,
    and each stored entry (b, x[r, b]) of row r in storage order,
    part[a, b] += x[r, a] x[r, b] by one pinned multiply-add (operands and
    result through `ftz`). One thread owns part row a, so every entry is
    one fixed fold over the block's rows, ascending; part[b, a] folds the
    same products in the same row order (the multiply-add's product is
    symmetric), so the partial is exactly symmetric."""
    var r0 = blk * chunk_rows
    var r1 = min(rows, r0 + chunk_rows)
    var base = (blk * cols + a) * cols
    var p0 = Int(cptr.unsafe_load(a))
    var p1 = Int(cptr.unsafe_load(a + 1))
    var s = csr_lower_bound(crow, p0, p1, r0)
    var e = csr_lower_bound(crow, s, p1, r1)
    for q in range(s, e):
        var r = Int(crow.unsafe_load(q))
        var va = ftz(cval.unsafe_load(q))
        for p in range(Int(ptr.unsafe_load(r)), Int(ptr.unsafe_load(r + 1))):
            var slot = base + Int(idx.unsafe_load(p))
            part.unsafe_store(slot, ftz(identical_mul_add(va, ftz(val.unsafe_load(p)), part.unsafe_load(slot))))


@always_inline
def csr_cov_cell(part: F32Ptr, blocks: Int, cols: Int, mean: F32Ptr, rows: Int, inv: Float32, a: Int,
                 b: Int) -> Float32:
    """The centred covariance entry (a, b): the blocks' partials added in
    ascending block order (G = X^T X), then (G - n mean_a mean_b) * inv with
    inv = 1 / (n - 1), every step a flushed pinned operation (symmetric in
    a and b, so the covariance is exactly symmetric)."""
    var acc = Float32(0)
    for blk in range(blocks):
        acc = add(acc, part.unsafe_load((blk * cols + a) * cols + b))
    var shift = mul(Float32(rows), mul(mean.unsafe_load(a), mean.unsafe_load(b)))
    return mul(sub(acc, shift), inv)


@always_inline
def csc_chunks(rows: Int, cols: Int) -> Int:
    """The transpose's chunk count, a function of the shape only (never of
    the device). It changes the work split, never a CSC word."""
    var by_rows = (rows + CSC_MIN_CHUNK_ROWS - 1) // CSC_MIN_CHUNK_ROWS
    var by_words = CSC_COUNT_WORDS // max(cols, 1)
    if by_words < 1:
        by_words = 1
    var chunks = min(by_rows, by_words)
    return chunks if chunks > 1 else 1


@always_inline
def csc_chunk_rows(rows: Int, chunks: Int) -> Int:
    """Rows per transpose chunk (the last chunk may hold fewer)."""
    return (rows + chunks - 1) // chunks if rows > 0 else 1


@always_inline
def csr_dot_cell(ptr: I32Ptr, idx: I32Ptr, val: F32Ptr, q: F32Ptr, r: Int, j: Int, l: Int) -> Float32:
    """(X Q)[r, j] for the CSR X and the dense Q (row-major, l columns): the
    stored entries of row r in storage order, blocks of FOLD_BLOCK folded
    ascending with one pinned multiply-add each, the block partials added
    ascending (the module docstring's rule)."""
    var p0 = Int(ptr.unsafe_load(r))
    var p1 = Int(ptr.unsafe_load(r + 1))
    var total = Float32(0)
    var b0 = p0
    while b0 < p1:
        var b1 = min(b0 + FOLD_BLOCK, p1)
        var acc = Float32(0)
        for p in range(b0, b1):
            var x = val.unsafe_load(p)
            var y = q.unsafe_load(Int(idx.unsafe_load(p)) * l + j)
            acc = ftz(identical_mul_add(ftz(x), ftz(y), acc))
        total = add(total, acc)
        b0 = b1
    return total


@always_inline
def csr_segment_sum_cell(ptr: I32Ptr, val: F32Ptr, c: Int) -> Float32:
    """The sum of the stored values of segment c (a CSC column), blocks of
    FOLD_BLOCK folded ascending, the partials added ascending."""
    var p0 = Int(ptr.unsafe_load(c))
    var p1 = Int(ptr.unsafe_load(c + 1))
    var total = Float32(0)
    var b0 = p0
    while b0 < p1:
        var b1 = min(b0 + FOLD_BLOCK, p1)
        var acc = Float32(0)
        for p in range(b0, b1):
            acc = add(acc, val.unsafe_load(p))
        total = add(total, acc)
        b0 = b1
    return total


@always_inline
def csr_segment_css_cell(ptr: I32Ptr, val: F32Ptr, c: Int, mu: Float32, rows: Int) -> Float32:
    """The centred sum of squares of column c of the n-row matrix whose
    column c holds the stored values of segment c and zeros elsewhere:
    sum over stored v of (v - mu)^2 (blocks as above, each square rounded
    then added), then plus (rows - stored) * mu^2 for the implicit zeros, so
    no large sum of squares is ever differenced (no cancellation)."""
    var p0 = Int(ptr.unsafe_load(c))
    var p1 = Int(ptr.unsafe_load(c + 1))
    var total = Float32(0)
    var b0 = p0
    while b0 < p1:
        var b1 = min(b0 + FOLD_BLOCK, p1)
        var acc = Float32(0)
        for p in range(b0, b1):
            var t = sub(val.unsafe_load(p), mu)
            acc = add(acc, mul(t, t))
        total = add(total, acc)
        b0 = b1
    var zeros = rows - (p1 - p0)
    if zeros > 0:
        total = add(total, mul(Float32(zeros), mul(mu, mu)))
    return total


@always_inline
def csc_count_chunk_cell(ptr: I32Ptr, idx: I32Ptr, counts: I32Ptr, b: Int, chunk_rows: Int, rows: Int,
                         cols: Int):
    """Count row b of the transpose's count table (zeroed before): the
    entries of each column among rows [b * chunk_rows, (b + 1) * chunk_rows)."""
    var r0 = b * chunk_rows
    var r1 = min(rows, r0 + chunk_rows)
    var base = b * cols
    for r in range(r0, r1):
        for p in range(Int(ptr.unsafe_load(r)), Int(ptr.unsafe_load(r + 1))):
            var slot = base + Int(idx.unsafe_load(p))
            counts.unsafe_store(slot, counts.unsafe_load(slot) + Int32(1))


@always_inline
def csc_offsets_cell(counts: I32Ptr, totals: I32Ptr, c: Int, chunks: Int, cols: Int):
    """Column c of the count table becomes its exclusive prefix over the
    chunks (where chunk b's entries of column c start inside the column),
    and totals[c] the column's entry count. Integers: exact."""
    var running = Int32(0)
    for b in range(chunks):
        var slot = b * cols + c
        var v = counts.unsafe_load(slot)
        counts.unsafe_store(slot, running)
        running += v
    totals.unsafe_store(c, running)


@always_inline
def csc_scatter_chunk_cell(ptr: I32Ptr, idx: I32Ptr, val: F32Ptr, offsets: I32Ptr, colptr: I32Ptr,
                           trow: I32Ptr, tval: F32Ptr, b: Int, chunk_rows: Int, rows: Int, cols: Int):
    """Place chunk b's entries into the transpose: each column's entries in
    ascending row order (chunk b's slots of column c start at colptr[c] plus
    the earlier chunks' counts). `offsets` row b advances as it places."""
    var r0 = b * chunk_rows
    var r1 = min(rows, r0 + chunk_rows)
    var base = b * cols
    for r in range(r0, r1):
        for p in range(Int(ptr.unsafe_load(r)), Int(ptr.unsafe_load(r + 1))):
            var c = Int(idx.unsafe_load(p))
            var slot = base + c
            var at = Int(colptr.unsafe_load(c)) + Int(offsets.unsafe_load(slot))
            offsets.unsafe_store(slot, offsets.unsafe_load(slot) + Int32(1))
            trow.unsafe_store(at, Int32(r))
            tval.unsafe_store(at, val.unsafe_load(p))
