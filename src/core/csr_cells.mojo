# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The arithmetic of the sparse (CSR) randomized PCA and TruncatedSVD (lane
sc-sparse-pca-1, 2026-11-28): ONE body per operation, called by the device
kernels (x_decomp/csr_device.mojo, one thread per output) and by the host
column (core/csr_host.mojo, the same output per task index). No launch,
no allocation, no Python here. In core/ (moved whole from x_decomp/,
2026-12-29) because two families run it: the decompositions and the
quasi-Newton solver's sparse operand (glm/impl/qn/sparse_x.mojo).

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
from std.memory import bitcast
from checks.numerics import ftz, identical_mul, identical_mul_add

comptime F32Ptr = MutPointer[Float32, MutAnyOrigin]
comptime I32Ptr = MutPointer[Int32, MutAnyOrigin]

#: The entries of one block of a fold: the size of x_decomp/cells.mojo's FOLD_BLOCK, stated here because core/ imports no
#: family; a function of the row's length only, never of the device.
comptime FOLD_BLOCK = 4096


# The flushed operations of the folds, in the words of x_decomp/cells.mojo's (every operand and result through ftz).
@always_inline
def add(a: Float32, b: Float32) -> Float32:
    return ftz(ftz(a) + ftz(b))


@always_inline
def sub(a: Float32, b: Float32) -> Float32:
    return ftz(ftz(a) - ftz(b))


@always_inline
def mul(a: Float32, b: Float32) -> Float32:
    return ftz(identical_mul(ftz(a), ftz(b)))


#: The transpose's row chunks: at least this many rows each (a size rule:
#: below it a chunk's count row costs more than its rows), and ...
comptime CSC_MIN_CHUNK_ROWS = 256
#: ... at most this many count words in all (chunks x columns), so the
#: count table stays a bounded fraction of device memory at any width.
comptime CSC_COUNT_WORDS = 1 << 24


#: The sparse covariance's row blocks (lane sc-sparse-pca-1, the orchestrator's addition of 2026-11-28): at
#: least this many rows each (a size rule over the work grain), and ...
comptime CSR_GRAM_MIN_ROWS = 2048
#: ... at most this many partial-Gram words in all (CSR_GRAM_TABLES x blocks x d x d), a bounded workspace at
#: any width (one block when even one block's tables exceed it).
comptime CSR_GRAM_PARTIAL_WORDS = 1 << 26
#: audit-9 (2026-11-28): the partial workspace holds three d x d tables per row block, at word offsets
#: 0, R and 2R (R = blocks x d x d): P, the centred products; U, the centred values of the row's column; K, the
#: co-occurrence counts (int32 bit patterns). `csr_cov_cell` forms the covariance from centred sums only.
comptime CSR_GRAM_TABLES = 3


@always_inline
def csr_gram_words(rows: Int, cols: Int) -> Int:
    """The words of the sparse covariance's partial workspace (all three
    tables of every row block)."""
    return CSR_GRAM_TABLES * csr_gram_blocks(rows, cols) * cols * cols


@always_inline
def csr_gram_blocks(rows: Int, cols: Int) -> Int:
    """The sparse Gram's row-block count, a function of the shape only (never
    of the device): it fixes how each Gram entry's fold is grouped, so the
    same on every vendor and the host column."""
    var by_rows = (rows + CSR_GRAM_MIN_ROWS - 1) // CSR_GRAM_MIN_ROWS
    var by_words = CSR_GRAM_PARTIAL_WORDS // max(CSR_GRAM_TABLES * cols * cols, 1)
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
                        mean: F32Ptr, part: F32Ptr, blocks: Int, blk: Int, a: Int, chunk_rows: Int, rows: Int,
                        cols: Int):
    """Row a of block blk's three partial tables (zeroed before): for each
    stored entry (r, x[r, a]) of column a with r in the block's rows,
    ascending r, and each stored entry (b, x[r, b]) of row r in storage
    order, with the centred values ca = x[r, a] - mean_a and
    cb = x[r, b] - mean_b (pinned flushed subtractions):
    P[a, b] += ca cb by one pinned multiply-add, U[a, b] += ca, K[a, b] += 1
    (an int32 bit pattern, exact). One thread owns row a of each table, so
    every entry is one fixed fold over the block's rows, ascending; P[b, a]
    folds the same products in the same row order (the multiply-add's
    product is symmetric), so P and K are exactly symmetric.
    audit-9 (2026-11-28): centred products, as the dense covariance arm
    centres X before its Gram (decomposition/impl/linalg/detail/pca.mojo
    `compute_covariance`), where X^T X - n mean mean^T lost the digits a
    large mean shares with the products."""
    var r0 = blk * chunk_rows
    var r1 = min(rows, r0 + chunk_rows)
    var region = blocks * cols * cols
    var base = (blk * cols + a) * cols
    var mu_a = mean.unsafe_load(a)
    var p0 = Int(cptr.unsafe_load(a))
    var p1 = Int(cptr.unsafe_load(a + 1))
    var s = csr_lower_bound(crow, p0, p1, r0)
    var e = csr_lower_bound(crow, s, p1, r1)
    for q in range(s, e):
        var r = Int(crow.unsafe_load(q))
        var ca = sub(cval.unsafe_load(q), mu_a)
        for p in range(Int(ptr.unsafe_load(r)), Int(ptr.unsafe_load(r + 1))):
            var b = Int(idx.unsafe_load(p))
            var slot = base + b
            var cb = sub(val.unsafe_load(p), mean.unsafe_load(b))
            part.unsafe_store(slot, ftz(identical_mul_add(ca, cb, part.unsafe_load(slot))))
            part.unsafe_store(region + slot, add(part.unsafe_load(region + slot), ca))
            var k = 2 * region + slot
            part.unsafe_store(k, bitcast[DType.float32](bitcast[DType.int32](part.unsafe_load(k)) + Int32(1)))


@always_inline
def _csr_count(part: F32Ptr, slot: Int) -> Int:
    """A K word of the sparse covariance's tables (an int32 bit pattern)."""
    return Int(bitcast[DType.int32](part.unsafe_load(slot)))


@always_inline
def csr_cov_cell(part: F32Ptr, blocks: Int, cols: Int, mean: F32Ptr, rows: Int, inv: Float32, a: Int,
                 b: Int) -> Float32:
    """The centred covariance entry (a, b) from centred sums only (audit-9,
    2026-11-28). With A, B the rows storing columns a, b, and the tables of
    `csr_gram_block_cell` added over the blocks in ascending block order
    (P, U as pinned adds, K exactly):
      (n - 1) C[a, b] = P[a, b]                       rows in A and B
                      - mean_a (U[b, b] - U[b, a])    rows in B only
                      - mean_b (U[a, a] - U[a, b])    rows in A only
                      + (n - K[a, a] - K[b, b] + K[a, b]) mean_a mean_b   rows in neither
    then times inv = 1 / (n - 1). Every term is a sum of the centred
    products the dense arm sums, so no large uncentred Gram is differenced.
    The two one-sided terms are added by one commutative add and the
    products are commutative, so C[a, b] and C[b, a] are the same word."""
    var region = blocks * cols * cols
    var p = Float32(0)
    var u_ab = Float32(0)
    var u_ba = Float32(0)
    var u_aa = Float32(0)
    var u_bb = Float32(0)
    var k_ab = 0
    var k_aa = 0
    var k_bb = 0
    for blk in range(blocks):
        var ab = (blk * cols + a) * cols + b
        var ba = (blk * cols + b) * cols + a
        var aa = (blk * cols + a) * cols + a
        var bb = (blk * cols + b) * cols + b
        p = add(p, part.unsafe_load(ab))
        u_ab = add(u_ab, part.unsafe_load(region + ab))
        u_ba = add(u_ba, part.unsafe_load(region + ba))
        u_aa = add(u_aa, part.unsafe_load(region + aa))
        u_bb = add(u_bb, part.unsafe_load(region + bb))
        k_ab += _csr_count(part, 2 * region + ab)
        k_aa += _csr_count(part, 2 * region + aa)
        k_bb += _csr_count(part, 2 * region + bb)
    var mu_a = mean.unsafe_load(a)
    var mu_b = mean.unsafe_load(b)
    var one_sided = add(mul(mu_a, sub(u_bb, u_ba)), mul(mu_b, sub(u_aa, u_ab)))
    var neither = mul(Float32(rows - k_aa - k_bb + k_ab), mul(mu_a, mu_b))
    return mul(add(sub(p, one_sided), neither), inv)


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
        total = add(total, csr_dot_block_cell(idx, val, q, b0, b1, j, l))
        b0 = b1
    return total


@always_inline
def csr_dot_block_cell(idx: I32Ptr, val: F32Ptr, q: F32Ptr, b0: Int, b1: Int, j: Int, l: Int) -> Float32:
    """One block of `csr_dot_cell`: the stored entries [b0, b1) of one row
    folded ascending from 0 with one pinned multiply-add each. A launch that
    gives every block its own thread and adds the partials ascending with
    `add` (glm/impl/qn/sparse_x.mojo) stores `csr_dot_cell`'s words."""
    var acc = Float32(0)
    for p in range(b0, b1):
        var x = val.unsafe_load(p)
        var y = q.unsafe_load(Int(idx.unsafe_load(p)) * l + j)
        acc = ftz(identical_mul_add(ftz(x), ftz(y), acc))
    return acc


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
