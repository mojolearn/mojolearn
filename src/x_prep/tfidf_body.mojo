# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""TF-IDF AND THE ROW NORMS OF A CSR MATRIX, ONE BODY (lane w550-a17, 2026-12-20): scikit-learn's
`TfidfTransformer` (sklearn/feature_extraction/text.py `fit` / `transform`), the `normalize` that
`HashingVectorizer` applies to its hashed counts, and `TfidfVectorizer`'s second half, on the host column and on a
GPU from the same statements.

  tfidf_idf(n_samples, df, smooth) -> Float32   idf = log((n + s) / (df + s)) + 1, s = 1 with smooth_idf (the extra
                                                document holding every term once), else 0: TfidfTransformer.fit's
                                                `df += smooth; n += smooth; idf = log(n / df) + 1`
  tfidf_value[use_idf, sublinear](v, idf)       one stored count's weight: 1 + log(v) with sublinear_tf, times idf
                                                with use_idf (`np.log(X.data); X.data += 1; X.data *= idf_[indices]`)
  tfidf_csr_row[norm, use_idf, sublinear](...)  one row: every stored value weighted, then the row divided by its
                                                norm (x_prep/prims.mojo `row_norm_take` / `row_norm_finish`, the
                                                Normalizer's body: norm 0 l1, 1 l2, 2 max, -1 none)
  tfidf_csr_host(...)                           every row on the host's cores (rows are independent)
  tfidf_csr_device(...)                         every row on the GPU, one thread a row, the same row body
  csr_document_frequency(...)                   each column's count of rows that store it (np.bincount(indices)),
                                                exact integer counts, parallel over row blocks (the host column)
  tfidf_fit_device(...)                         the counts and every column's idf on the GPU, one thread an entry, then
                                                one a column

THE ORDER IS FIXED. A row's values are folded in their stored order, which is ascending column order (every CSR this
library makes is sorted, and an admitted CSR X is sorted by the core's admission), one value at a time through the
pinned float32 words of x_prep/prims.mojo (`add`, `mul`, `div`, `logf`, `sqrtf`: one rounding each, no fused
multiply-add, denormals flushed): the same word on the CPU and on every GPU vendor, whichever thread runs the row. A
stored zero adds exactly nothing, so a dense row and its CSR give the same norm.

FLOAT32. scikit-learn computes in the input's float dtype (float64 for counts); this library computes the weights in
float32 (AGENTS.md: the identical contract's precision), and the public docs say so.

THE GPU (AGENTS.md "The GPU path"): one launch over the rows, the norm kind and the two flags compile-time
parameters of the kernel (part 6: a kernel never picks among float formulas by a run-time code), the CSR uploaded
once and the weighted values read back once. Nothing per row on the host.

Cost: one pass over the stored values per call; no allocation on the host column beyond the caller's buffers; the
GPU column four device buffers per call.
"""
from std.atomic import Atomic
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceBuffer
from core.fold_x_device import fold_x_store_into
from core.host_parallel import host_parallelize
from core.neural_context import process_ctx
from x_prep.prims import add, mul, div, logf, row_norm_take, row_norm_finish

comptime TFIDF_NORM_NONE = -1
comptime TFIDF_NORM_L1 = 0
comptime TFIDF_NORM_L2 = 1
comptime TFIDF_NORM_MAX = 2
comptime _TPB = 128
comptime _MOST_BLOCKS = 65535
comptime _F32A = MutPointer[Float32, MutAnyOrigin]
comptime _I32A = MutPointer[Int32, MutAnyOrigin]
comptime _I64A = MutPointer[Int64, MutAnyOrigin]
comptime _F32U = MutPointer[Float32, MutUntrackedOrigin]
comptime _I32U = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64U = MutPointer[Int64, MutUntrackedOrigin]
#: rows per host work item: enough stored values per item to pay for the claim
comptime _ROWS_PER_ITEM = 256
#: the document frequency's row ranges: bounded so its counts take at most _DF_PARTS words a column
comptime _DF_PARTS = 8
#: columns per host work item of the document frequency's sum
comptime _DF_COLS_PER_ITEM = 4096


@always_inline
def tfidf_idf(n_samples: Int, df: Int, smooth: Bool) -> Float32:
    """TfidfTransformer.fit's idf of one column: log((n + s) / (df + s)) + 1 in float32, s = 1 with smooth_idf. A
    column no row stores with smooth_idf False divides by zero: an infinite weight, as scikit-learn's (with its
    RuntimeWarning)."""
    var s = 1 if smooth else 0
    return add(logf(div(Float32(n_samples + s), Float32(df + s))), Float32(1))


@always_inline
def tfidf_value[use_idf: Bool, sublinear: Bool](v: Float32, idf: Float32) -> Float32:
    """One stored value's weight: 1 + log(v) with sublinear_tf (applied to the stored value, as scikit-learn's
    `np.log(X.data)`), times the column's idf with use_idf."""
    var t = v
    comptime if sublinear:
        t = add(logf(t), Float32(1))
    comptime if use_idf:
        t = mul(t, idf)
    return t


@always_inline
def tfidf_csr_row[norm: Int, use_idf: Bool, sublinear: Bool](row: Int, indptr: _I64A, indices: _I32A, src: _F32A,
                                                             dst: _F32A, idf: _F32A):
    """Row `row` of a CSR (int64 row starts, int32 columns, float32 values): its weighted values into `dst` at the same
    positions, then divided by the row's norm (none for TFIDF_NORM_NONE). `src` and `dst` may be one buffer."""
    var lo = Int(indptr[unsafe_offset=row])
    var hi = Int(indptr[unsafe_offset=row + 1])
    var s = Float32(0)
    for k in range(lo, hi):  # the row's stored values, ascending column: THE ORDER of the norm's fold
        var v = tfidf_value[use_idf, sublinear](src[unsafe_offset=k], idf[unsafe_offset=Int(indices[unsafe_offset=k])])
        dst[unsafe_offset=k] = v
        comptime if norm >= 0:
            s = row_norm_take(norm, s, v)
    comptime if norm >= 0:
        var t = row_norm_finish(norm, s)
        for k in range(lo, hi):  # the row's stored values, divided by its norm
            dst[unsafe_offset=k] = div(dst[unsafe_offset=k], t)


def _host_rows[norm: Int, use_idf: Bool, sublinear: Bool](rows: Int, indptr: Int, indices: Int, src: Int, dst: Int,
                                                         idf: Int):
    var ip = _I64A(unsafe_from_address=indptr)
    var ix = _I32A(unsafe_from_address=indices)
    var sp = _F32A(unsafe_from_address=src)
    var dp = _F32A(unsafe_from_address=dst)
    var fp = _F32A(unsafe_from_address=idf)
    var items = (rows + _ROWS_PER_ITEM - 1) // _ROWS_PER_ITEM

    def _item(t: Int) {imm ip, imm ix, imm sp, imm dp, imm fp, imm rows}:
        var first = t * _ROWS_PER_ITEM
        for r in range(first, min(first + _ROWS_PER_ITEM, rows)):  # driver-loop: over one item's rows
            tfidf_csr_row[norm, use_idf, sublinear](r, ip, ix, sp, dp, fp)

    if items > 0:
        host_parallelize(_item, items, Int(ip[unsafe_offset=rows]) * 4)


def tfidf_csr_host(rows: Int, indptr: Int, indices: Int, src: Int, dst: Int, idf: Int, norm: Int, use_idf: Bool,
                   sublinear: Bool):
    """Every row of the CSR at these addresses (int64 `indptr` of rows + 1, int32 `indices`, float32 `src` / `dst` of
    indptr[rows] values, float32 `idf` of the columns; `idf` read only with use_idf), on the host's cores. The norm and
    the flags are chosen ONCE here, at compile time inside: the row body has no run-time branch on them."""
    if use_idf:
        if sublinear:
            _host_norm[True, True](rows, indptr, indices, src, dst, idf, norm)
        else:
            _host_norm[True, False](rows, indptr, indices, src, dst, idf, norm)
    elif sublinear:
        _host_norm[False, True](rows, indptr, indices, src, dst, idf, norm)
    else:
        _host_norm[False, False](rows, indptr, indices, src, dst, idf, norm)


def _host_norm[use_idf: Bool, sublinear: Bool](rows: Int, indptr: Int, indices: Int, src: Int, dst: Int, idf: Int,
                                               norm: Int):
    if norm == TFIDF_NORM_L1:
        _host_rows[TFIDF_NORM_L1, use_idf, sublinear](rows, indptr, indices, src, dst, idf)
    elif norm == TFIDF_NORM_L2:
        _host_rows[TFIDF_NORM_L2, use_idf, sublinear](rows, indptr, indices, src, dst, idf)
    elif norm == TFIDF_NORM_MAX:
        _host_rows[TFIDF_NORM_MAX, use_idf, sublinear](rows, indptr, indices, src, dst, idf)
    else:
        _host_rows[TFIDF_NORM_NONE, use_idf, sublinear](rows, indptr, indices, src, dst, idf)


# ---------------------------------------------------------------- the GPU column


def tfidf_csr_kernel[norm: Int, use_idf: Bool, sublinear: Bool](indptr: _I64A, indices: _I32A, src: _F32A,
                                                                dst: _F32A, idf: _F32A, rows: Int64):
    """One thread a row: the row body (`tfidf_csr_row`), the same statements as the host column."""
    var r = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if r < Int(rows):
        tfidf_csr_row[norm, use_idf, sublinear](r, indptr, indices, src, dst, idf)


@always_inline
def _dev_f32(buf: DeviceBuffer[DType.float32]) -> _F32A:
    return buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def _dev_i32(buf: DeviceBuffer[DType.int32]) -> _I32A:
    return buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def _dev_i64(buf: DeviceBuffer[DType.int64]) -> _I64A:
    return buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


def tfidf_starts_kernel(indptr: _I64A, starts: _I32A, count: Int64):
    """One thread a word: a CSR's row starts as int32 (fewer than 2^31 entries: the caller's test)."""
    var step = Int(grid_dim.x) * Int(block_dim.x)
    var k = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while k < Int(count):
        starts.unsafe_store(k, Int32(indptr.unsafe_load(k)))
        k += step


def _device_rows[norm: Int, use_idf: Bool, sublinear: Bool](rows: Int, cols: Int, indptr: Int, indices: Int,
                                                           src: Int, dst: Int, idf: Int, stays: List[Int]) raises:
    """Upload the CSR once, one launch over the rows, the weighted values read back once into `dst`; or, with `stays`
    (`tfidf_csr_device`), the whole CSR left in its slots and nothing read back."""
    var nnz = Int(_I64U(unsafe_from_address=indptr)[unsafe_offset=rows])
    if rows <= 0 or nnz <= 0:
        return
    var ctx = process_ctx["MojolearnTextFeaturesGpuContextV1"]()
    var d_ptr = ctx.enqueue_create_buffer[DType.int64](rows + 1)
    var d_idx = ctx.enqueue_create_buffer[DType.int32](nnz)
    var d_val = ctx.enqueue_create_buffer[DType.float32](nnz)
    var d_idf = ctx.enqueue_create_buffer[DType.float32](max(cols, 1))
    ctx.enqueue_copy(dst_buf=d_ptr, src_ptr=_I64A(unsafe_from_address=indptr))
    ctx.enqueue_copy(dst_buf=d_idx, src_ptr=_I32A(unsafe_from_address=indices))
    ctx.enqueue_copy(dst_buf=d_val, src_ptr=_F32A(unsafe_from_address=src))
    comptime if use_idf:
        if cols > 0:
            ctx.enqueue_copy(dst_buf=d_idf, src_ptr=_F32A(unsafe_from_address=idf))
    var p_ptr = _dev_i64(d_ptr)
    var p_idx = _dev_i32(d_idx)
    var p_val = _dev_f32(d_val)
    var p_idf = _dev_f32(d_idf)
    var d_out = ctx.enqueue_create_buffer[DType.float32](nnz)
    var p_out = _dev_f32(d_out)
    var blocks = (rows + _TPB - 1) // _TPB
    # the weighted values into their own buffer (part 6: one buffer is never passed twice to a launch)
    ctx.enqueue_function[tfidf_csr_kernel[norm, use_idf, sublinear]](p_ptr, p_idx, p_val, p_out, p_idf,
                                                                    Int64(rows), grid_dim=blocks, block_dim=_TPB)
    var d_starts = List[DeviceBuffer[DType.int32]]()  # (the int32 row starts, made only for `stays`)
    if len(stays) == 3:  # (one test a call)
        d_starts.append(ctx.enqueue_create_buffer[DType.int32](rows + 1))
        var p_starts = _dev_i32(d_starts[0])
        ctx.enqueue_function[tfidf_starts_kernel](p_ptr, p_starts, Int64(rows + 1),
                                                  grid_dim=min((rows + _TPB) // _TPB, _MOST_BLOCKS), block_dim=_TPB)
        # (a slot holds 32-bit words: the int32 arrays go as they are. Each copy waits, so the buffers live to its end)
        fold_x_store_into(ctx, stays[0], d_starts[0].create_sub_buffer[DType.float32](0, rows + 1), rows + 1)
        fold_x_store_into(ctx, stays[1], d_idx.create_sub_buffer[DType.float32](0, nnz), nnz)
        fold_x_store_into(ctx, stays[2], d_out, nnz)
    else:
        ctx.enqueue_copy(dst_ptr=_F32A(unsafe_from_address=dst), src_buf=d_out)
        ctx.synchronize()
    _ = d_starts^  # every buffer named past the wait of either way
    _ = d_ptr^
    _ = d_idx^
    _ = d_val^
    _ = d_idf^
    _ = d_out^


def _device_norm[use_idf: Bool, sublinear: Bool](rows: Int, cols: Int, indptr: Int, indices: Int, src: Int, dst: Int,
                                                 idf: Int, norm: Int, stays: List[Int]) raises:
    if norm == TFIDF_NORM_L1:
        _device_rows[TFIDF_NORM_L1, use_idf, sublinear](rows, cols, indptr, indices, src, dst, idf, stays)
    elif norm == TFIDF_NORM_L2:
        _device_rows[TFIDF_NORM_L2, use_idf, sublinear](rows, cols, indptr, indices, src, dst, idf, stays)
    elif norm == TFIDF_NORM_MAX:
        _device_rows[TFIDF_NORM_MAX, use_idf, sublinear](rows, cols, indptr, indices, src, dst, idf, stays)
    else:
        _device_rows[TFIDF_NORM_NONE, use_idf, sublinear](rows, cols, indptr, indices, src, dst, idf, stays)


def tfidf_csr_device(rows: Int, cols: Int, indptr: Int, indices: Int, src: Int, dst: Int, idf: Int, norm: Int,
                     use_idf: Bool, sublinear: Bool, stays: List[Int]) raises:
    """`tfidf_csr_host` on the GPU (a GPU column's library): the same row body, one thread a row; `cols` the idf's
    length. The words are the host column's (module note, THE ORDER IS FIXED). `stays` (audit w1095a; empty: none): THE
    FOLD X WORDS (core/fold_x_word.mojo) of three slots that take the row starts (int32), the columns and the weights
    for a next step on the device; `dst` is then left as it is."""
    if use_idf:
        if sublinear:
            _device_norm[True, True](rows, cols, indptr, indices, src, dst, idf, norm, stays)
        else:
            _device_norm[True, False](rows, cols, indptr, indices, src, dst, idf, norm, stays)
    elif sublinear:
        _device_norm[False, True](rows, cols, indptr, indices, src, dst, idf, norm, stays)
    else:
        _device_norm[False, False](rows, cols, indptr, indices, src, dst, idf, norm, stays)


# ---------------------------------------------------------------- document frequencies


def tfidf_count_kernel(indices: _I32A, counts: _I32A, entries: Int64):
    """One thread a stored entry: its column counted (whole numbers, exact in any order)."""
    var step = Int(grid_dim.x) * Int(block_dim.x)
    var k = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while k < Int(entries):
        _ = Atomic.fetch_add(counts.unsafe_offset(Int(indices.unsafe_load(k))), Int32(1))
        k += step


def tfidf_idf_kernel(counts: _I32A, idf: _F32A, cols: Int64, samples: Int64, smooth: Int32):
    """One thread a column: `tfidf_idf` of its count."""
    var step = Int(grid_dim.x) * Int(block_dim.x)
    var c = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while c < Int(cols):
        idf.unsafe_store(c, tfidf_idf(Int(samples), Int(counts.unsafe_load(c)), smooth != 0))
        c += step


def tfidf_fit_device(rows: Int, cols: Int, indptr: Int, indices: Int, smooth: Bool, idf: Int) raises:
    """TfidfTransformer.fit on the GPU (lane w830): the columns' document frequencies and their idf, `cols` float32 words
    at `idf`, from the CSR's column numbers (a row stores a column once). The words are the host column's
    (`csr_document_frequency`, then `tfidf_idf`)."""
    if cols <= 0:
        return
    var nnz = Int(_I64U(unsafe_from_address=indptr)[unsafe_offset=rows]) if rows > 0 else 0
    var ctx = process_ctx["MojolearnTextFeaturesGpuContextV1"]()
    var d_idx = ctx.enqueue_create_buffer[DType.int32](max(nnz, 1))
    var d_cnt = ctx.enqueue_create_buffer[DType.int32](cols)
    var d_idf = ctx.enqueue_create_buffer[DType.float32](cols)
    d_cnt.enqueue_fill(Int32(0))
    var p_cnt = _dev_i32(d_cnt)
    if nnz > 0:
        ctx.enqueue_copy(dst_buf=d_idx, src_ptr=_I32A(unsafe_from_address=indices))
        ctx.enqueue_function[tfidf_count_kernel](_dev_i32(d_idx), p_cnt, Int64(nnz),
                                                 grid_dim=min((nnz + _TPB - 1) // _TPB, _MOST_BLOCKS), block_dim=_TPB)
    ctx.enqueue_function[tfidf_idf_kernel](p_cnt, _dev_f32(d_idf), Int64(cols), Int64(rows), Int32(1 if smooth else 0),
                                           grid_dim=min((cols + _TPB - 1) // _TPB, _MOST_BLOCKS), block_dim=_TPB)
    ctx.enqueue_copy(dst_ptr=_F32A(unsafe_from_address=idf), src_buf=d_idf)
    ctx.synchronize()
    _ = d_idx^
    _ = d_cnt^
    _ = d_idf^


def csr_document_frequency(rows: Int, cols: Int, indptr: Int, indices: Int, mut df: List[Int]):
    """Each column's number of rows that store it (scikit-learn's `_document_frequency` of a CSR: np.bincount of the
    indices), into `df` (resized to `cols`). At most _DF_PARTS contiguous row ranges counted on the host's cores into
    their own int32 counts (memory _DF_PARTS x cols words, whatever the row count), then added in range order:
    integer counts, exact in any order."""
    df.clear()
    df.resize(cols, 0)
    if rows <= 0 or cols <= 0:
        return
    var ip = _I64A(unsafe_from_address=indptr)
    var ix = _I32A(unsafe_from_address=indices)
    var parts = min((rows + _ROWS_PER_ITEM - 1) // _ROWS_PER_ITEM, _DF_PARTS)
    if parts <= 1:
        for k in range(Int(ip[unsafe_offset=0]), Int(ip[unsafe_offset=rows])):  # driver-loop: over the stored entries (one small range)
            df[Int(ix[unsafe_offset=k])] += 1
        return
    var counts = List[Int32](length=parts * cols, fill=Int32(0))
    var counts_at = Int(counts.unsafe_ptr())
    var span = (rows + parts - 1) // parts

    def _range(t: Int) {imm ip, imm ix, imm counts_at, imm rows, imm cols, imm span}:
        var mine = _I32U(unsafe_from_address=counts_at).unsafe_offset(t * cols)
        var first = min(t * span, rows)
        var last = min(first + span, rows)
        for k in range(Int(ip[unsafe_offset=first]), Int(ip[unsafe_offset=last])):  # driver-loop: over one row range's stored entries
            mine[unsafe_offset=Int(ix[unsafe_offset=k])] += 1

    host_parallelize(_range, parts, Int(ip[unsafe_offset=rows]))
    var df_at = Int(df.unsafe_ptr())
    var blocks = (cols + _DF_COLS_PER_ITEM - 1) // _DF_COLS_PER_ITEM

    # the ranges' counts added per column (exact integers), column blocks on the host's cores (audit w550-a17a: was
    # one serial pass over parts x cols counts)
    def _sum(b: Int) {imm counts_at, imm df_at, imm cols, imm parts}:
        var mine = _I32U(unsafe_from_address=counts_at)
        var out_df = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=df_at)
        for c in range(b * _DF_COLS_PER_ITEM, min((b + 1) * _DF_COLS_PER_ITEM, cols)):  # one block's columns
            var total = 0
            for t in range(parts):  # small-loop(the row ranges: at most _DF_PARTS)
                total += Int(mine[unsafe_offset=t * cols + c])
            out_df[unsafe_offset=c] = total

    host_parallelize(_sum, blocks, parts * cols)
    _ = len(counts)
