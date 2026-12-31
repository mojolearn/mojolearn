# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The CSR fuzzy graph, built on the device (lane c-cluster, 2026-10-02).

`sparse_fuzzy_simplicial_graph_device` runs every stage of umap-learn's
`fuzzy_simplicial_set` as grid-wide launches: the self-first adapter, the
input checks and rho (one thread per row), the sigma bisection (one thread
per row), the directed rows (one thread per row: duplicate max in rank
order, then an insertion sort by column), their compaction (an exclusive
scan of the row counts), the transpose (a STABLE radix sort of the entries
by column, so each transpose row keeps ascending source rows, the host
scatter's order), and the union merge (a count pass, a scan, a write pass).
Integer scans and counts have no order to pin. No host step sits inside the
build; the finished CSR is read back once into the struct the spectral
init and the optimizer take.

THE SAME WORDS ON EVERY COLUMN. The per-row arithmetic is shared with the
CPU column's builder (`umap/host/sparse_graph_host.mojo`): `ug_row_rho_kern`,
`ug_row_sigma`, `ug_member` and `ug_merge_weight` below. Their binary64
steps are `core/soft_f64.mojo` (integer instructions, correctly rounded,
`sf64_exp` is `portable_exp64` statement for statement), since the Apple GPU
has no float64; their float32 products go through the pinned `identical_*`
seams. FAST and IDENTICAL differ only in the sigma search's early exit
(`_sigma_fast`'s `|value - target| <= 1e-5`).

Errors keep the host builder's first-error order: one Int32 key per
failure, folded by `Atomic.min` (an order-free integer min), decoded once.
"""
from std.atomic import Atomic
from max.gpu import block_dim, block_idx, thread_idx
from std.memory import bitcast, unsafe_memcpy
from max.gpu.host import DeviceBuffer, DeviceContext

from checks.numerics import (
    GLOBAL_NUMERIC_MODE,
    NUMERIC_IDENTICAL,
    ftz,
    identical_div,
    identical_exp64,
    identical_log2_64,
    identical_mul,
    identical_mul_add,
    identical_pow64,
)
from core.soft_f64 import (
    SF64_NAN,
    SF64_ONE,
    SF64_ZERO,
    sf64_add,
    sf64_div,
    sf64_exp,
    sf64_fma,
    sf64_from_f32,
    sf64_from_int,
    sf64_gt,
    sf64_is_nan,
    sf64_lt,
    sf64_mul,
    sf64_neg,
    sf64_pow,
    sf64_sub,
    sf64_to_f32,
    sf64_to_int,
)
from core.fast_radix_sort import fast_radix_sort_pairs_u32, frs_counts_len
from dbscan.impl.adjgraph.algo import exclusive_scan, scan_blocks_needed
from umap.disconnection import UMAP_NO_CUT
from umap.graph import _finite


from umap.sparse_graph_cells import (
    UG_F32P,
    UG_U32P,
    UG_I32P,
    UG_TPB,
    UG_TWO,
    UG_HALF,
    UG_NO_ERROR,
    UG_LABELS,
    UG_PLACES,
    UG_WEIGHED,
    SparseFuzzySimplicialGraph,
    ug_constants,
    _ug_nz_kern,
    ug_row_kept,
    ug_row_rho_kern,
    _ug_msum_kern,
    ug_row_sigma,
    ug_member,
    ug_merge_weight,
    UG_FLT_MAX_BITS,
    UG_NO_NEG,
    ug_reset_scale,
    ug_reset_weight,
    ug_categorical_weight,
    ug_intersect_cell,
    ug_categorical_constants,
    ug_placed_constants,
    ug_placed_weight,
    ug_intersect_floor,
    ug_intersect_expo,
    ug_min_stored,
)


# ---------------------------------------------------------------------------


from core.launch_words import launch_tid as _ug_gid


@always_inline
def _ug_blocks(n: Int) -> Int:
    return max(1, (n + UG_TPB - 1) // UG_TPB)


def ug_canon_kernel(idx: UG_U32P, dist: UG_F32P, err: UG_I32P, n_in: Int32, k_in: Int32):
    """`umap/graph.mojo::canonicalize_self_neighbors` per row: self moves to
    slot 0 with distance 0, the first k-1 other candidates keep their order.
    A duplicate self records key `row`."""
    var row = _ug_gid()
    var k = Int(k_in)
    if row >= Int(n_in):
        return
    var base = row * k
    var self_slot = -1
    for col in range(k):
        if Int(idx[unsafe_offset=base + col]) == row:
            if self_slot >= 0:
                _ = Atomic.min(err, Int32(row))
                return
            self_slot = col
    if self_slot < 0:
        self_slot = k - 1
    var col = self_slot
    while col > 0:
        idx[unsafe_offset=base + col] = idx[unsafe_offset=base + col - 1]
        dist[unsafe_offset=base + col] = dist[unsafe_offset=base + col - 1]
        col -= 1
    idx[unsafe_offset=base] = UInt32(row)
    dist[unsafe_offset=base] = Float32(0.0)


def ug_rho_kernel[CUT: Bool](
    idx: UG_U32P, dist: UG_F32P, rhos: UG_F32P, err: UG_I32P,
    n_in: Int32, k_in: Int32, lc: Float32, tol: UInt64, cut: Float32,
):
    """The host's caller-order checks (self in slot 0: key n + 2 row;
    finite, non-negative, sorted: key n + 2 row + 1), then rho. `CUT`: over
    the neighbors nearer than `cut` (`ug_row_kept`), here and below."""
    var row = _ug_gid()
    var n = Int(n_in)
    var k = Int(k_in)
    if row >= n:
        return
    var base = row * k
    if Int(idx[unsafe_offset=base]) != row:
        _ = Atomic.min(err, Int32(n + 2 * row))
        return
    var previous = Float32(-1.0)
    for j in range(k):
        var d = dist[unsafe_offset=base + j]
        if not _finite(d) or d < Float32(0.0) or (j > 0 and d < previous):
            _ = Atomic.min(err, Int32(n + 2 * row + 1))
            return
        previous = d
    rhos[unsafe_offset=row] = ug_row_rho_kern(dist, row, k, ug_row_kept[CUT](dist, row, k, cut), lc, tol)


def ug_sigma_kernel[CUT: Bool](
    dist: UG_F32P, rhos: UG_F32P, sigmas: UG_F32P, err: UG_I32P,
    n_in: Int32, k_in: Int32, target: UInt64, tol: UInt64, big: UInt64, cut: Float32,
):
    """One thread per row; a failed bracket records key 3n."""
    var row = _ug_gid()
    var n = Int(n_in)
    if row >= n:
        return
    var k = Int(k_in)
    var sigma = ug_row_sigma(
        dist, row, k, ug_row_kept[CUT](dist, row, k, cut), rhos[unsafe_offset=row], target, tol, big
    )
    if sf64_is_nan(sigma):
        _ = Atomic.min(err, Int32(3 * n))
        sigmas[unsafe_offset=row] = Float32(0.0)
        return
    sigmas[unsafe_offset=row] = sf64_to_f32(sigma)


def ug_directed_kernel[CUT: Bool](
    idx: UG_U32P, dist: UG_F32P, rhos: UG_F32P, sigmas: UG_F32P,
    scol: UG_U32P, sval: UG_F32P, counts: UG_I32P, err: UG_I32P,
    n_in: Int32, k_in: Int32, cut: Float32,
):
    """One directed row into its `k - 1` slots: memberships in rank order,
    a repeated column keeps the max, then an insertion sort by column. An
    invalid index records key 3n + 1 + row."""
    var row = _ug_gid()
    var n = Int(n_in)
    var k = Int(k_in)
    if row >= n:
        return
    var base = row * k
    var sb = row * (k - 1)
    var m = 0
    for j in range(1, ug_row_kept[CUT](dist, row, k, cut)):
        var dst = Int(idx[unsafe_offset=base + j])
        if dst >= n or dst == row:
            _ = Atomic.min(err, Int32(3 * n + 1 + row))
            counts[unsafe_offset=row] = Int32(0)
            return
        var value = ug_member(dist[unsafe_offset=base + j] - rhos[unsafe_offset=row], sigmas[unsafe_offset=row])
        var existing = -1
        for at in range(m):
            if Int(scol[unsafe_offset=sb + at]) == dst:
                existing = at
                break
        if existing >= 0:
            if value > sval[unsafe_offset=sb + existing]:
                sval[unsafe_offset=sb + existing] = value
        else:
            scol[unsafe_offset=sb + m] = UInt32(dst)
            sval[unsafe_offset=sb + m] = value
            m += 1
    for at in range(1, m):
        var col = scol[unsafe_offset=sb + at]
        var val = sval[unsafe_offset=sb + at]
        var pos = at
        while pos > 0:
            if scol[unsafe_offset=sb + pos - 1] < col:
                break
            scol[unsafe_offset=sb + pos] = scol[unsafe_offset=sb + pos - 1]
            sval[unsafe_offset=sb + pos] = sval[unsafe_offset=sb + pos - 1]
            pos -= 1
        scol[unsafe_offset=sb + pos] = col
        sval[unsafe_offset=sb + pos] = val
    counts[unsafe_offset=row] = Int32(m)


def _ug_rows[CUT: Bool](
    ctx: DeviceContext, mut idx: DeviceBuffer[DType.uint32], mut dist: DeviceBuffer[DType.float32],
    mut rhos: DeviceBuffer[DType.float32], mut sigmas: DeviceBuffer[DType.float32],
    mut scol: DeviceBuffer[DType.uint32], mut sval: DeviceBuffer[DType.float32],
    mut counts: DeviceBuffer[DType.int32], mut err: DeviceBuffer[DType.int32], n: Int, k: Int, lc: Float32,
    cut: Float32,
) raises:
    """The build's three launches of a thread a row. Enqueued."""
    var c = ug_constants(k)
    var rg = _ug_blocks(n)
    ctx.enqueue_function[ug_rho_kernel[CUT]](
        idx.unsafe_ptr(), dist.unsafe_ptr(), rhos.unsafe_ptr(), err.unsafe_ptr(),
        Int32(n), Int32(k), lc, c[1], cut,
        grid_dim=rg, block_dim=UG_TPB,
    )
    ctx.enqueue_function[ug_sigma_kernel[CUT]](
        dist.unsafe_ptr(), rhos.unsafe_ptr(), sigmas.unsafe_ptr(), err.unsafe_ptr(),
        Int32(n), Int32(k), c[0], c[1], c[2], cut,
        grid_dim=rg, block_dim=UG_TPB,
    )
    ctx.enqueue_function[ug_directed_kernel[CUT]](
        idx.unsafe_ptr(), dist.unsafe_ptr(), rhos.unsafe_ptr(), sigmas.unsafe_ptr(),
        scol.unsafe_ptr(), sval.unsafe_ptr(), counts.unsafe_ptr(), err.unsafe_ptr(),
        Int32(n), Int32(k), cut,
        grid_dim=rg, block_dim=UG_TPB,
    )


def ug_mark_cut_kernel(idx: UG_U32P, dist: UG_F32P, n_in: Int32, k_in: Int32, cut: Float32):
    """umap-learn's `_knn_indices` and `_knn_dists` of a cut fit: -1 (the int32 of these bits) and infinity where a
    neighbor is no edge. A thread a cell."""
    var q = _ug_gid()
    if q < Int(n_in) * Int(k_in) and not (dist[unsafe_offset=q] < cut):
        idx[unsafe_offset=q] = UInt32(0xFFFFFFFF)
        dist[unsafe_offset=q] = UMAP_NO_CUT


def ug_mark_cut_device(
    ctx: DeviceContext, mut idx: DeviceBuffer[DType.uint32], mut dist: DeviceBuffer[DType.float32], n: Int, k: Int,
    cut: Float32,
) raises:
    """`ug_mark_cut_kernel` over a k-NN about to be published. Enqueued."""
    ctx.enqueue_function[ug_mark_cut_kernel](
        idx.unsafe_ptr(), dist.unsafe_ptr(), Int32(n), Int32(k), cut, grid_dim=_ug_blocks(n * k), block_dim=UG_TPB,
    )


def ug_compact_kernel(
    scol: UG_U32P, sval: UG_F32P, counts: UG_I32P, doff: UG_I32P,
    dcol: UG_U32P, dval: UG_F32P, erow: UG_U32P, n_in: Int32, k_in: Int32,
):
    """Row `row`'s slots to `[doff[row], doff[row + 1])`, with its row id."""
    var row = _ug_gid()
    if row >= Int(n_in):
        return
    var sb = row * (Int(k_in) - 1)
    var at = Int(doff[unsafe_offset=row])
    for t in range(Int(counts[unsafe_offset=row])):
        dcol[unsafe_offset=at + t] = scol[unsafe_offset=sb + t]
        dval[unsafe_offset=at + t] = sval[unsafe_offset=sb + t]
        erow[unsafe_offset=at + t] = UInt32(row)


def ug_tcount_kernel(dcol: UG_U32P, keys: UG_U32P, order: UG_U32P, tcount: UG_I32P, nnz_in: Int32):
    """Per entry: its column's count (an integer add, order-free), and the
    (column, entry) pair the stable sort takes."""
    var e = _ug_gid()
    if e >= Int(nnz_in):
        return
    var col = dcol[unsafe_offset=e]
    _ = Atomic.fetch_add(tcount.unsafe_offset(Int(col)), Int32(1))
    keys[unsafe_offset=e] = col
    order[unsafe_offset=e] = UInt32(e)


def ug_tgather_kernel(
    order: UG_U32P, erow: UG_U32P, dval: UG_F32P, tcol: UG_U32P, tval: UG_F32P, nnz_in: Int32
):
    """Sorted position p holds entry `order[p]`: its source row and value."""
    var p = _ug_gid()
    if p >= Int(nnz_in):
        return
    var e = Int(order[unsafe_offset=p])
    tcol[unsafe_offset=p] = erow[unsafe_offset=e]
    tval[unsafe_offset=p] = dval[unsafe_offset=e]


def ug_merge_kernel[WRITE: Bool](
    doff: UG_I32P, dcol: UG_U32P, dval: UG_F32P,
    toff: UG_I32P, tcol: UG_U32P, tval: UG_F32P,
    moff: UG_I32P, mcount: UG_I32P, ocol: UG_U32P, oval: UG_F32P,
    n_in: Int32, mix: Float32,
):
    """Row `row` of `S + S^T` merged in ascending column order: the count
    pass (`WRITE` false) and the write pass, the same walk."""
    var row = _ug_gid()
    var n = Int(n_in)
    if row >= n:
        return
    var left = Int(doff[unsafe_offset=row])
    var lend = Int(doff[unsafe_offset=row + 1])
    var right = Int(toff[unsafe_offset=row])
    var rend = Int(toff[unsafe_offset=row + 1])
    var out = 0
    var at = 0
    comptime if WRITE:
        at = Int(moff[unsafe_offset=row])
    while left < lend or right < rend:
        var lc = n
        var rc = n
        if left < lend:
            lc = Int(dcol[unsafe_offset=left])
        if right < rend:
            rc = Int(tcol[unsafe_offset=right])
        var col = min(lc, rc)
        var a = Float32(0.0)
        var b = Float32(0.0)
        if lc == col:
            a = dval[unsafe_offset=left]
            left += 1
        if rc == col:
            b = tval[unsafe_offset=right]
            right += 1
        comptime if WRITE:
            ocol[unsafe_offset=at + out] = UInt32(col)
            oval[unsafe_offset=at + out] = ug_merge_weight(a, b, mix)
        out += 1
    comptime if not WRITE:
        mcount[unsafe_offset=row] = Int32(out)


def ug_nonfinite_kernel(v: UG_F32P, flag: UG_I32P, n_in: Int32):
    """`flag[0] = 1` on a NaN or infinity (every writer stores the same 1)."""
    var i = _ug_gid()
    if i >= Int(n_in):
        return
    if not _finite(v[unsafe_offset=i]):
        flag[unsafe_offset=0] = Int32(1)


def ug_device_all_finite(ctx: DeviceContext, mut buf: DeviceBuffer[DType.float32], n: Int) raises -> Bool:
    """True when the first `n` values of `buf` are finite: one launch, one
    word back."""
    if n <= 0:
        return True
    var flag = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_memset(flag, Int32(0))
    ctx.enqueue_function[ug_nonfinite_kernel](
        buf.unsafe_ptr(), flag.unsafe_ptr(), Int32(n),
        grid_dim=_ug_blocks(n), block_dim=UG_TPB,
    )
    var ok = _ug_get_i32(ctx, flag, 0, 1)[0] == Int32(0)
    _ = flag^
    return ok


def _ug_scan(
    ctx: DeviceContext, mut counts: DeviceBuffer[DType.int32], n: Int
) raises -> DeviceBuffer[DType.int32]:
    """Exclusive scan of `n` counts into `n + 1` offsets (total last); the
    scan's block sums sit past them in the same buffer, which the caller
    names past its own wait (enqueued only)."""
    var blocks = scan_blocks_needed(n) + 1
    var off = ctx.enqueue_create_buffer[DType.int32](n + 1 + blocks)
    var bs = off.create_sub_buffer[DType.int32](n + 1, blocks)
    exclusive_scan(ctx, off, counts, bs, n)
    return off^


def _ug_get_f32(ctx: DeviceContext, buf: DeviceBuffer[DType.float32], n: Int) raises -> List[Float32]:
    var out = List[Float32](unsafe_uninit_length=max(n, 0))
    if n > 0:
        var view = buf.create_sub_buffer[DType.float32](0, n)
        ctx.enqueue_copy(dst_ptr=out.unsafe_ptr(), src_buf=view)
        ctx.synchronize()
        _ = view^
    return out^


def _ug_get_u32(ctx: DeviceContext, buf: DeviceBuffer[DType.uint32], n: Int) raises -> List[UInt32]:
    var out = List[UInt32](unsafe_uninit_length=max(n, 0))
    if n > 0:
        var view = buf.create_sub_buffer[DType.uint32](0, n)
        ctx.enqueue_copy(dst_ptr=out.unsafe_ptr(), src_buf=view)
        ctx.synchronize()
        _ = view^
    return out^


def _ug_get_i32(ctx: DeviceContext, buf: DeviceBuffer[DType.int32], at: Int, n: Int) raises -> List[Int32]:
    var out = List[Int32](unsafe_uninit_length=max(n, 0))
    if n > 0:
        var view = buf.create_sub_buffer[DType.int32](at, n)
        ctx.enqueue_copy(dst_ptr=out.unsafe_ptr(), src_buf=view)
        ctx.synchronize()
        _ = view^
    return out^


def ug_widen_kernel(src: UG_I32P, dst: MutPointer[Int64, MutAnyOrigin], n_in: Int32):
    """One offset per thread, Int32 to the 64-bit `Int` the CSR lists hold."""
    var i = _ug_gid()
    if i >= Int(n_in):
        return
    dst[unsafe_offset=i] = Int64(src[unsafe_offset=i])


def _ug_get_offsets(ctx: DeviceContext, mut buf: DeviceBuffer[DType.int32], n: Int) raises -> List[Int]:
    """The offsets widened on the device (`ug_widen_kernel`) and copied
    straight into the list's storage (`Int` is 64-bit on every supported
    host): no per-element host pass (lane cpu3-neighbors, 2026-10-04)."""
    var out = List[Int](length=n, fill=0)
    if n > 0:
        var wide = ctx.enqueue_create_buffer[DType.int64](n)
        ctx.enqueue_function[ug_widen_kernel](
            buf.unsafe_ptr(), wide.unsafe_ptr(), Int32(n),
            grid_dim=_ug_blocks(n), block_dim=UG_TPB,
        )
        ctx.enqueue_copy(dst_ptr=out.unsafe_ptr().unsafe_bitcast[Int64](), src_buf=wide)
        ctx.synchronize()
        _ = wide^
    return out^


def self_first_knn_device(
    ctx: DeviceContext, mut idx: DeviceBuffer[DType.uint32], mut dist: DeviceBuffer[DType.float32], n: Int, k: Int
) raises:
    """The self-first adapter alone, in place, for a caller that reads the
    k-NN and no graph (sweep w1163): the first launch of the build below, its
    one word read and its refusal. Waits."""
    var err = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_memset(err, UG_NO_ERROR)
    ctx.enqueue_function[ug_canon_kernel](
        idx.unsafe_ptr(), dist.unsafe_ptr(), err.unsafe_ptr(), Int32(n), Int32(k),
        grid_dim=_ug_blocks(n), block_dim=UG_TPB,
    )
    if _ug_get_i32(ctx, err, 0, 1)[0] != UG_NO_ERROR:
        raise Error("duplicate self index in UMAP neighbors")
    _ = err^


def sparse_fuzzy_simplicial_graph_device(
    ctx: DeviceContext,
    mut idx: DeviceBuffer[DType.uint32],
    mut dist: DeviceBuffer[DType.float32],
    n_samples: Int, n_neighbors: Int,
    set_op_mix_ratio: Float32 = Float32(1.0),
    local_connectivity: Float32 = Float32(1.0),
    canonicalize: Bool = True,
    disconnection: Float32 = UMAP_NO_CUT,
) raises -> SparseFuzzySimplicialGraph:
    """The CSR fuzzy graph of a same-data k-NN held on the device (this
    file's header), cut at `disconnection` (umap/disconnection.mojo). `idx`
    and `dist` are `n x k` row-major, sorted by
    distance per row; `canonicalize` applies the self-first adapter to them
    in place first. Same refusals, in the same order, as the host builder."""
    var n = n_samples
    var k = n_neighbors
    if n < 2 or k < 2 or k > n:
        raise Error("invalid UMAP k-NN graph shape")
    if len(idx) < n * k or len(dist) < n * k:
        raise Error("UMAP k-NN arrays do not match their shape")
    if not _finite(set_op_mix_ratio):
        raise Error("UMAP set operation mix ratio must be finite")
    if set_op_mix_ratio < Float32(0.0) or set_op_mix_ratio > Float32(1.0):
        raise Error("UMAP set operation mix ratio must be in [0, 1]")
    if 4 * n + 1 >= Int(UG_NO_ERROR):
        raise Error("UMAP sparse graph: n_samples is past the Int32 error keys")
    var rg = _ug_blocks(n)
    var err = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_memset(err, UG_NO_ERROR)
    var rhos = ctx.enqueue_create_buffer[DType.float32](n)
    var sigmas = ctx.enqueue_create_buffer[DType.float32](n)
    var scol = ctx.enqueue_create_buffer[DType.uint32](n * (k - 1))
    var sval = ctx.enqueue_create_buffer[DType.float32](n * (k - 1))
    var counts = ctx.enqueue_create_buffer[DType.int32](n)
    if canonicalize:
        ctx.enqueue_function[ug_canon_kernel](
            idx.unsafe_ptr(), dist.unsafe_ptr(), err.unsafe_ptr(), Int32(n), Int32(k),
            grid_dim=rg, block_dim=UG_TPB,
        )
    if disconnection < UMAP_NO_CUT:
        _ug_rows[True](ctx, idx, dist, rhos, sigmas, scol, sval, counts, err, n, k, local_connectivity, disconnection)
    else:
        _ug_rows[False](ctx, idx, dist, rhos, sigmas, scol, sval, counts, err, n, k, local_connectivity, disconnection)
    var doff = _ug_scan(ctx, counts, n)
    var key = Int(_ug_get_i32(ctx, err, 0, 1)[0])
    if key != Int(UG_NO_ERROR):
        if key < n:
            raise Error("duplicate self index in UMAP neighbors")
        if key < 3 * n:
            if (key - n) % 2 == 0:
                raise Error("UMAP expects self in k-NN slot zero")
            raise Error("UMAP k-NN distances must be finite and sorted")
        if key == 3 * n:
            raise Error("UMAP sigma search did not bracket its target")
        raise Error("UMAP k-NN index is invalid or repeats self")
    var nnz = Int(_ug_get_i32(ctx, doff, n, 1)[0])
    var cap = max(nnz, 1)
    var dcol = ctx.enqueue_create_buffer[DType.uint32](cap)
    var dval = ctx.enqueue_create_buffer[DType.float32](cap)
    var erow = ctx.enqueue_create_buffer[DType.uint32](cap)
    ctx.enqueue_function[ug_compact_kernel](
        scol.unsafe_ptr(), sval.unsafe_ptr(), counts.unsafe_ptr(), doff.unsafe_ptr(),
        dcol.unsafe_ptr(), dval.unsafe_ptr(), erow.unsafe_ptr(), Int32(n), Int32(k),
        grid_dim=rg, block_dim=UG_TPB,
    )
    # The transpose: a stable sort of (column, entry) keeps every column's
    # entries in ascending source row, the host scatter's order.
    var tcount = ctx.enqueue_create_buffer[DType.int32](n)
    ctx.enqueue_memset(tcount, Int32(0))
    var keys = ctx.enqueue_create_buffer[DType.uint32](cap)
    var order = ctx.enqueue_create_buffer[DType.uint32](cap)
    var tkeys = ctx.enqueue_create_buffer[DType.uint32](cap)
    var torder = ctx.enqueue_create_buffer[DType.uint32](cap)
    var sort_counts = ctx.enqueue_create_buffer[DType.int32](max(frs_counts_len(cap), 1))
    var eg = _ug_blocks(nnz)
    if nnz > 0:
        ctx.enqueue_function[ug_tcount_kernel](
            dcol.unsafe_ptr(), keys.unsafe_ptr(), order.unsafe_ptr(), tcount.unsafe_ptr(),
            Int32(nnz), grid_dim=eg, block_dim=UG_TPB,
        )
        fast_radix_sort_pairs_u32(ctx, nnz, keys, order, tkeys, torder, sort_counts)
    var toff = _ug_scan(ctx, tcount, n)
    var tcol = ctx.enqueue_create_buffer[DType.uint32](cap)
    var tval = ctx.enqueue_create_buffer[DType.float32](cap)
    if nnz > 0:
        ctx.enqueue_function[ug_tgather_kernel](
            order.unsafe_ptr(), erow.unsafe_ptr(), dval.unsafe_ptr(),
            tcol.unsafe_ptr(), tval.unsafe_ptr(), Int32(nnz),
            grid_dim=eg, block_dim=UG_TPB,
        )
    # The union merge: count, scan, write.
    var mcount = ctx.enqueue_create_buffer[DType.int32](n)
    # the count pass reads neither `moff` nor the outputs: one-cell dummies
    var no_off = ctx.enqueue_create_buffer[DType.int32](1)
    var no_col = ctx.enqueue_create_buffer[DType.uint32](1)
    var no_val = ctx.enqueue_create_buffer[DType.float32](1)
    ctx.enqueue_function[ug_merge_kernel[False]](
        doff.unsafe_ptr(), dcol.unsafe_ptr(), dval.unsafe_ptr(),
        toff.unsafe_ptr(), tcol.unsafe_ptr(), tval.unsafe_ptr(),
        no_off.unsafe_ptr(), mcount.unsafe_ptr(), no_col.unsafe_ptr(), no_val.unsafe_ptr(),
        Int32(n), set_op_mix_ratio,
        grid_dim=rg, block_dim=UG_TPB,
    )
    var moff = _ug_scan(ctx, mcount, n)
    var mnz = Int(_ug_get_i32(ctx, moff, n, 1)[0])
    _ = no_off^
    _ = no_col^
    _ = no_val^
    var ocol = ctx.enqueue_create_buffer[DType.uint32](max(mnz, 1))
    var oval = ctx.enqueue_create_buffer[DType.float32](max(mnz, 1))
    ctx.enqueue_function[ug_merge_kernel[True]](
        doff.unsafe_ptr(), dcol.unsafe_ptr(), dval.unsafe_ptr(),
        toff.unsafe_ptr(), tcol.unsafe_ptr(), tval.unsafe_ptr(),
        moff.unsafe_ptr(), mcount.unsafe_ptr(), ocol.unsafe_ptr(), oval.unsafe_ptr(),
        Int32(n), set_op_mix_ratio,
        grid_dim=rg, block_dim=UG_TPB,
    )
    var graph = SparseFuzzySimplicialGraph(
        n, k,
        _ug_get_f32(ctx, rhos, n), _ug_get_f32(ctx, sigmas, n),
        _ug_get_offsets(ctx, doff, n + 1), _ug_get_u32(ctx, dcol, nnz),
        _ug_get_f32(ctx, dval, nnz), _ug_get_offsets(ctx, moff, n + 1),
        _ug_get_u32(ctx, ocol, mnz), _ug_get_f32(ctx, oval, mnz),
    )
    _ = err^
    _ = rhos^
    _ = sigmas^
    _ = scol^
    _ = sval^
    _ = counts^
    _ = doff^
    _ = dcol^
    _ = dval^
    _ = erow^
    _ = tcount^
    _ = keys^
    _ = order^
    _ = tkeys^
    _ = torder^
    _ = sort_counts^
    _ = toff^
    _ = tcol^
    _ = tval^
    _ = mcount^
    _ = moff^
    _ = ocol^
    _ = oval^
    return graph^


# ---------------------------------------------------------------------------
# Supervised UMAP (lane/algos-decomp, 2026-09-27; DEVIATION 5324, PIN): the
# target's graph set operations of umap-learn's `umap_.py`, every CSR row in
# ascending column order.
#
# ON THE DEVICE (lane cpu4-umap, 2026-10-04). These were host walks over
# every stored edge inside the supervised GPU fit. Each now runs as grid-wide
# launches: the graph CSR goes up once, a count pass, a scan and a write
# pass build each result (one thread per row), the transpose of
# `reset_local_connectivity` is the build's stable radix sort by column, and
# the finished CSR comes back once into the struct the spectral init and the
# optimizer take. The per-cell statements below (`ug_reset_scale`,
# `ug_reset_weight`, `ug_categorical_weight`, `ug_intersect_cell`) are shared
# with the host column (`umap/host/sparse_graph_host.mojo::host_*`): binary64
# steps in the soft arithmetic (`sf64_pow` is `portable_pow64` statement for
# statement), float32 steps pinned and flushed, so both columns return the
# same words. Bits moved against the old host walks only where a subnormal
# was involved (the flush model), and in FAST where the pow was the stdlib's.
# ---------------------------------------------------------------------------


def ug_min_stored_kernel(v: UG_F32P, pos: UG_I32P, neg: UG_I32P, n_in: Int32):
    """`pos[0]` the smallest positive value's bits (Atomic.min, from
    FLT_MAX: infinities and NaNs never win), `neg[0]` the most negative
    value's bits (Atomic.max over the signed words, from INT32_MIN)."""
    var i = _ug_gid()
    if i >= Int(n_in):
        return
    var x = ftz(v[unsafe_offset=i])
    if x > Float32(0.0):
        _ = Atomic.min(pos, bitcast[DType.int32](x))
    elif x < Float32(0.0):
        _ = Atomic.max(neg, bitcast[DType.int32](x))


def ug_narrow_kernel(src: MutPointer[Int64, MutAnyOrigin], dst: UG_I32P, n_in: Int32):
    """One offset per thread, the CSR list's 64-bit `Int` to Int32."""
    var i = _ug_gid()
    if i >= Int(n_in):
        return
    dst[unsafe_offset=i] = Int32(src[unsafe_offset=i])


def ug_row_ids_kernel(off: UG_I32P, erow: UG_U32P, n_in: Int32):
    """Each stored entry's row id (one thread per row)."""
    var row = _ug_gid()
    if row >= Int(n_in):
        return
    for e in range(Int(off[unsafe_offset=row]), Int(off[unsafe_offset=row + 1])):
        erow[unsafe_offset=e] = UInt32(row)


def ug_reset_scale_kernel(off: UG_I32P, val: UG_F32P, nv: UG_F32P, n_in: Int32):
    """Row `row` divided by its largest stored value (strict >, from 0)."""
    var row = _ug_gid()
    if row >= Int(n_in):
        return
    var b = Int(off[unsafe_offset=row])
    var end = Int(off[unsafe_offset=row + 1])
    var mx = Float32(0.0)
    for e in range(b, end):
        var v = ftz(val[unsafe_offset=e])
        if v > mx:
            mx = v
    for e in range(b, end):
        nv[unsafe_offset=e] = ug_reset_scale(val[unsafe_offset=e], mx)


def ug_reset_merge_kernel[WRITE: Bool](
    off: UG_I32P, col: UG_U32P, val: UG_F32P,
    toff: UG_I32P, tcol: UG_U32P, tval: UG_F32P,
    moff: UG_I32P, mcount: UG_I32P, ocol: UG_U32P, oval: UG_F32P, n_in: Int32,
):
    """Row `row` of `S + S^T - S o S^T` in ascending column order, exact
    zeros eliminated: the count pass (`WRITE` false) and the write pass."""
    var row = _ug_gid()
    var n = Int(n_in)
    if row >= n:
        return
    var left = Int(off[unsafe_offset=row])
    var lend = Int(off[unsafe_offset=row + 1])
    var right = Int(toff[unsafe_offset=row])
    var rend = Int(toff[unsafe_offset=row + 1])
    var out = 0
    var at = 0
    comptime if WRITE:
        at = Int(moff[unsafe_offset=row])
    while left < lend or right < rend:
        var lc = n
        var rc = n
        if left < lend:
            lc = Int(col[unsafe_offset=left])
        if right < rend:
            rc = Int(tcol[unsafe_offset=right])
        var c = min(lc, rc)
        var a = Float32(0.0)
        var b = Float32(0.0)
        if lc == c:
            a = val[unsafe_offset=left]
            left += 1
        if rc == c:
            b = tval[unsafe_offset=right]
            right += 1
        var w = ug_reset_weight(a, b)
        if w != Float32(0.0):
            comptime if WRITE:
                ocol[unsafe_offset=at + out] = UInt32(c)
                oval[unsafe_offset=at + out] = w
            out += 1
    comptime if not WRITE:
        mcount[unsafe_offset=row] = Int32(out)


def ug_categorical_kernel[WRITE: Bool, FORM: Int](
    off: UG_I32P, col: UG_U32P, val: UG_F32P, target: UG_F32P,
    moff: UG_I32P, mcount: UG_I32P, ocol: UG_U32P, oval: UG_F32P,
    n_in: Int32, unknown: UInt64, far: UInt64,
):
    """Row `row` of the target-scaled graph, exact zeros eliminated: the
    count pass (`WRITE` false) and the write pass. UG_LABELS: `target` holds
    the rows' labels; UG_PLACES: the places of an ordered target, `far` the
    scale of their distance; UG_WEIGHED: `val` is scaled already and
    `target` is not read."""
    var row = _ug_gid()
    if row >= Int(n_in):
        return
    var ti = Float32(0.0)
    comptime if FORM != UG_WEIGHED:
        ti = target[unsafe_offset=row]
    var out = 0
    var at = 0
    comptime if WRITE:
        at = Int(moff[unsafe_offset=row])
    for e in range(Int(off[unsafe_offset=row]), Int(off[unsafe_offset=row + 1])):
        var j = Int(col[unsafe_offset=e])
        var w: Float32
        comptime if FORM == UG_WEIGHED:
            w = val[unsafe_offset=e]
        elif FORM == UG_PLACES:
            w = ug_placed_weight(val[unsafe_offset=e], ti, target[unsafe_offset=j], far)
        else:
            w = ug_categorical_weight(val[unsafe_offset=e], ti, target[unsafe_offset=j], unknown, far)
        if w != Float32(0.0):
            comptime if WRITE:
                ocol[unsafe_offset=at + out] = UInt32(j)
                oval[unsafe_offset=at + out] = w
            out += 1
    comptime if not WRITE:
        mcount[unsafe_offset=row] = Int32(out)


def ug_intersect_kernel[WRITE: Bool](
    loff: UG_I32P, lcol: UG_U32P, lval: UG_F32P,
    roff: UG_I32P, rcol: UG_U32P, rval: UG_F32P,
    moff: UG_I32P, mcount: UG_I32P, ocol: UG_U32P, oval: UG_F32P,
    n_in: Int32, left_min: UInt64, right_min: UInt64, low: Int32, expo: UInt64,
):
    """Row `row` of the union pattern of the two graphs, every cell kept:
    the count pass (`WRITE` false) and the write pass."""
    var row = _ug_gid()
    var n = Int(n_in)
    if row >= n:
        return
    var a = Int(loff[unsafe_offset=row])
    var aend = Int(loff[unsafe_offset=row + 1])
    var b = Int(roff[unsafe_offset=row])
    var bend = Int(roff[unsafe_offset=row + 1])
    var out = 0
    var at = 0
    comptime if WRITE:
        at = Int(moff[unsafe_offset=row])
    while a < aend or b < bend:
        var ac = n
        var bc = n
        if a < aend:
            ac = Int(lcol[unsafe_offset=a])
        if b < bend:
            bc = Int(rcol[unsafe_offset=b])
        var c = min(ac, bc)
        var lv = Float32(0.0)
        var rv = Float32(0.0)
        if ac == c:
            lv = lval[unsafe_offset=a]
            a += 1
        if bc == c:
            rv = rval[unsafe_offset=b]
            b += 1
        comptime if WRITE:
            ocol[unsafe_offset=at + out] = UInt32(c)
            oval[unsafe_offset=at + out] = ug_intersect_cell(lv, rv, left_min, right_min, low != Int32(0), expo)
        out += 1
    comptime if not WRITE:
        mcount[unsafe_offset=row] = Int32(out)


struct UgDeviceCsr(Movable):
    """A CSR on the device: Int32 offsets (n + 1), columns and values."""

    var off: DeviceBuffer[DType.int32]
    var col: DeviceBuffer[DType.uint32]
    var val: DeviceBuffer[DType.float32]
    var nnz: Int

    def __init__(
        out self,
        var off: DeviceBuffer[DType.int32],
        var col: DeviceBuffer[DType.uint32],
        var val: DeviceBuffer[DType.float32],
        nnz: Int,
    ):
        self.off = off^
        self.col = col^
        self.val = val^
        self.nnz = nnz


def _ug_csr_up(ctx: DeviceContext, graph: SparseFuzzySimplicialGraph) raises -> UgDeviceCsr:
    """The graph's union CSR up once (bulk copies through pinned staging);
    offsets narrowed to Int32 on the device."""
    var n = graph.n_samples
    var nnz = len(graph.indices)
    if len(graph.offsets) != n + 1 or len(graph.values) != nnz:
        raise Error("UMAP sparse graph shape mismatch")
    if n > 2147483646 or nnz > 2147483647:
        raise Error("UMAP sparse graph exceeds the kernel Int32 range")
    var cap = max(nnz, 1)
    var h_off = ctx.enqueue_create_host_buffer[DType.int64](n + 1)
    var h_col = ctx.enqueue_create_host_buffer[DType.uint32](cap)
    var h_val = ctx.enqueue_create_host_buffer[DType.float32](cap)
    ctx.synchronize()
    unsafe_memcpy(dest=h_off.unsafe_ptr(), src=graph.offsets.unsafe_ptr().unsafe_bitcast[Int64](), count=n + 1)
    if nnz > 0:
        unsafe_memcpy(dest=h_col.unsafe_ptr(), src=graph.indices.unsafe_ptr(), count=nnz)
        unsafe_memcpy(dest=h_val.unsafe_ptr(), src=graph.values.unsafe_ptr(), count=nnz)
    var off64 = ctx.enqueue_create_buffer[DType.int64](n + 1)
    var off = ctx.enqueue_create_buffer[DType.int32](n + 1)
    var col = ctx.enqueue_create_buffer[DType.uint32](cap)
    var val = ctx.enqueue_create_buffer[DType.float32](cap)
    ctx.enqueue_copy(dst_buf=off64, src_ptr=h_off.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=col, src_ptr=h_col.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=val, src_ptr=h_val.unsafe_ptr())
    ctx.enqueue_function[ug_narrow_kernel](
        off64.unsafe_ptr(), off.unsafe_ptr(), Int32(n + 1),
        grid_dim=_ug_blocks(n + 1), block_dim=UG_TPB,
    )
    ctx.synchronize()
    _ = h_off^
    _ = h_col^
    _ = h_val^
    _ = off64^
    return UgDeviceCsr(off^, col^, val^, nnz)


def _ug_reset_device(
    ctx: DeviceContext, graph: SparseFuzzySimplicialGraph, mut csr: UgDeviceCsr
) raises -> SparseFuzzySimplicialGraph:
    """`reset_local_connectivity` of a device CSR: the row max scale, the
    transpose (a STABLE sort of (column, entry) keeps each column's entries
    in ascending source row, the host scatter's order), the zero-eliminating
    union merge; the result back once into `graph`'s struct."""
    var n = graph.n_samples
    var nnz = csr.nnz
    var cap = max(nnz, 1)
    var rg = _ug_blocks(n)
    var nv = ctx.enqueue_create_buffer[DType.float32](cap)
    var erow = ctx.enqueue_create_buffer[DType.uint32](cap)
    ctx.enqueue_function[ug_reset_scale_kernel](
        csr.off.unsafe_ptr(), csr.val.unsafe_ptr(), nv.unsafe_ptr(), Int32(n),
        grid_dim=rg, block_dim=UG_TPB,
    )
    ctx.enqueue_function[ug_row_ids_kernel](
        csr.off.unsafe_ptr(), erow.unsafe_ptr(), Int32(n),
        grid_dim=rg, block_dim=UG_TPB,
    )
    var tcount = ctx.enqueue_create_buffer[DType.int32](n)
    ctx.enqueue_memset(tcount, Int32(0))
    var keys = ctx.enqueue_create_buffer[DType.uint32](cap)
    var order = ctx.enqueue_create_buffer[DType.uint32](cap)
    var tkeys = ctx.enqueue_create_buffer[DType.uint32](cap)
    var torder = ctx.enqueue_create_buffer[DType.uint32](cap)
    var sort_counts = ctx.enqueue_create_buffer[DType.int32](max(frs_counts_len(cap), 1))
    var eg = _ug_blocks(nnz)
    if nnz > 0:
        ctx.enqueue_function[ug_tcount_kernel](
            csr.col.unsafe_ptr(), keys.unsafe_ptr(), order.unsafe_ptr(), tcount.unsafe_ptr(),
            Int32(nnz), grid_dim=eg, block_dim=UG_TPB,
        )
        fast_radix_sort_pairs_u32(ctx, nnz, keys, order, tkeys, torder, sort_counts)
    var toff = _ug_scan(ctx, tcount, n)
    var tcol = ctx.enqueue_create_buffer[DType.uint32](cap)
    var tval = ctx.enqueue_create_buffer[DType.float32](cap)
    if nnz > 0:
        ctx.enqueue_function[ug_tgather_kernel](
            order.unsafe_ptr(), erow.unsafe_ptr(), nv.unsafe_ptr(),
            tcol.unsafe_ptr(), tval.unsafe_ptr(), Int32(nnz),
            grid_dim=eg, block_dim=UG_TPB,
        )
    var mcount = ctx.enqueue_create_buffer[DType.int32](n)
    var no_off = ctx.enqueue_create_buffer[DType.int32](1)
    var no_col = ctx.enqueue_create_buffer[DType.uint32](1)
    var no_val = ctx.enqueue_create_buffer[DType.float32](1)
    ctx.enqueue_function[ug_reset_merge_kernel[False]](
        csr.off.unsafe_ptr(), csr.col.unsafe_ptr(), nv.unsafe_ptr(),
        toff.unsafe_ptr(), tcol.unsafe_ptr(), tval.unsafe_ptr(),
        no_off.unsafe_ptr(), mcount.unsafe_ptr(), no_col.unsafe_ptr(), no_val.unsafe_ptr(),
        Int32(n), grid_dim=rg, block_dim=UG_TPB,
    )
    var moff = _ug_scan(ctx, mcount, n)
    var mnz = Int(_ug_get_i32(ctx, moff, n, 1)[0])
    var ocol = ctx.enqueue_create_buffer[DType.uint32](max(mnz, 1))
    var oval = ctx.enqueue_create_buffer[DType.float32](max(mnz, 1))
    ctx.enqueue_function[ug_reset_merge_kernel[True]](
        csr.off.unsafe_ptr(), csr.col.unsafe_ptr(), nv.unsafe_ptr(),
        toff.unsafe_ptr(), tcol.unsafe_ptr(), tval.unsafe_ptr(),
        moff.unsafe_ptr(), mcount.unsafe_ptr(), ocol.unsafe_ptr(), oval.unsafe_ptr(),
        Int32(n), grid_dim=rg, block_dim=UG_TPB,
    )
    var out = SparseFuzzySimplicialGraph(
        n, graph.n_neighbors, graph.rhos.copy(), graph.sigmas.copy(),
        graph.directed_offsets.copy(), graph.directed_indices.copy(), graph.directed_values.copy(),
        _ug_get_offsets(ctx, moff, n + 1), _ug_get_u32(ctx, ocol, mnz), _ug_get_f32(ctx, oval, mnz),
    )
    _ = nv^
    _ = erow^
    _ = tcount^
    _ = keys^
    _ = order^
    _ = tkeys^
    _ = torder^
    _ = sort_counts^
    _ = toff^
    _ = tcol^
    _ = tval^
    _ = mcount^
    _ = no_off^
    _ = no_col^
    _ = no_val^
    _ = moff^
    _ = ocol^
    _ = oval^
    return out^


def reset_local_connectivity(ctx: DeviceContext, graph: SparseFuzzySimplicialGraph) raises -> SparseFuzzySimplicialGraph:
    """umap-learn `reset_local_connectivity` on the device: every row divided
    by its largest stored value, then S + S^T - S o S^T per cell, exact
    zeros eliminated (`_ug_reset_device`)."""
    var csr = _ug_csr_up(ctx, graph)
    return _ug_reset_device(ctx, graph, csr)


def categorical_intersection[PLACED: Bool = False](
    ctx: DeviceContext, graph: SparseFuzzySimplicialGraph, target: List[Float32], far_dist: Float64,
    unknown_dist: Float64 = Float64(1.0),
) raises -> SparseFuzzySimplicialGraph:
    """umap-learn `discrete_metric_simplicial_set_intersection` on the
    device: each edge scaled by `ug_categorical_weight` (no target metric),
    or, PLACED, by `ug_placed_weight` of an ordered target's places with
    `far_dist` its scale; exact zeros eliminated (count, scan, write), then
    the reset."""
    var n = graph.n_samples
    if len(target) != n:
        raise Error("UMAP supervised target length differs from n_samples")
    var h_t = ctx.enqueue_create_host_buffer[DType.float32](n)
    ctx.synchronize()
    unsafe_memcpy(dest=h_t.unsafe_ptr(), src=target.unsafe_ptr(), count=n)
    var d_t = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=d_t, src_ptr=h_t.unsafe_ptr())
    var out = categorical_intersection_there[PLACED](ctx, graph, d_t, far_dist, unknown_dist)
    # (read by the launches above, which that call waited for)
    _ = h_t^
    _ = d_t^
    return out^


def categorical_intersection_there[PLACED: Bool = False](
    ctx: DeviceContext, graph: SparseFuzzySimplicialGraph, mut d_t: DeviceBuffer[DType.float32], far_dist: Float64,
    unknown_dist: Float64 = Float64(1.0),
) raises -> SparseFuzzySimplicialGraph:
    """`categorical_intersection` of labels, or places, that lie on the
    device: `d_t`, one number a row, which the caller holds past the call
    (it waits)."""
    var consts = ug_placed_constants(far_dist) if PLACED else ug_categorical_constants(far_dist, unknown_dist)
    var src = _ug_csr_up(ctx, graph)
    var out = ug_weighed_device[UG_PLACES if PLACED else UG_LABELS](ctx, graph, src, d_t, consts[0], consts[1])
    _ = src^
    return out^


def ug_weighed_device[FORM: Int](
    ctx: DeviceContext, graph: SparseFuzzySimplicialGraph, mut src: UgDeviceCsr,
    mut d_t: DeviceBuffer[DType.float32], unknown: UInt64, far: UInt64,
) raises -> SparseFuzzySimplicialGraph:
    """The end of every supervised target that weighs the graph's own edges:
    `src`'s edges scaled as FORM says (`ug_categorical_kernel`), exact zeros
    eliminated (count, scan, write), then the reset, whose copies home wait
    for every launch here. The caller holds `src` and `d_t` past the call."""
    var n = graph.n_samples
    var rg = _ug_blocks(n)
    var mcount = ctx.enqueue_create_buffer[DType.int32](n)
    var no_off = ctx.enqueue_create_buffer[DType.int32](1)
    var no_col = ctx.enqueue_create_buffer[DType.uint32](1)
    var no_val = ctx.enqueue_create_buffer[DType.float32](1)
    ctx.enqueue_function[ug_categorical_kernel[False, FORM]](
        src.off.unsafe_ptr(), src.col.unsafe_ptr(), src.val.unsafe_ptr(), d_t.unsafe_ptr(),
        no_off.unsafe_ptr(), mcount.unsafe_ptr(), no_col.unsafe_ptr(), no_val.unsafe_ptr(),
        Int32(n), unknown, far, grid_dim=rg, block_dim=UG_TPB,
    )
    var moff = _ug_scan(ctx, mcount, n)
    var mnz = Int(_ug_get_i32(ctx, moff, n, 1)[0])
    var ocol = ctx.enqueue_create_buffer[DType.uint32](max(mnz, 1))
    var oval = ctx.enqueue_create_buffer[DType.float32](max(mnz, 1))
    ctx.enqueue_function[ug_categorical_kernel[True, FORM]](
        src.off.unsafe_ptr(), src.col.unsafe_ptr(), src.val.unsafe_ptr(), d_t.unsafe_ptr(),
        moff.unsafe_ptr(), mcount.unsafe_ptr(), ocol.unsafe_ptr(), oval.unsafe_ptr(),
        Int32(n), unknown, far, grid_dim=rg, block_dim=UG_TPB,
    )
    _ = no_off^
    _ = no_col^
    _ = no_val^
    var scaled = UgDeviceCsr(moff^, ocol^, oval^, mnz)
    var out = _ug_reset_device(ctx, graph, scaled)
    # the write pass above reads it: named past the reset's own reads (lane w697d)
    _ = mcount^
    return out^


def _ug_min_stored_device(ctx: DeviceContext, mut csr: UgDeviceCsr) raises -> Float32:
    """A device CSR's smallest nonzero stored value, flushed (two words back)."""
    var pos = ctx.enqueue_create_buffer[DType.int32](1)
    var neg = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_memset(pos, UG_FLT_MAX_BITS)
    ctx.enqueue_memset(neg, UG_NO_NEG)
    if csr.nnz > 0:
        ctx.enqueue_function[ug_min_stored_kernel](
            csr.val.unsafe_ptr(), pos.unsafe_ptr(), neg.unsafe_ptr(), Int32(csr.nnz),
            grid_dim=_ug_blocks(csr.nnz), block_dim=UG_TPB,
        )
    var p = _ug_get_i32(ctx, pos, 0, 1)[0]
    var q = _ug_get_i32(ctx, neg, 0, 1)[0]
    _ = pos^
    _ = neg^
    return ug_min_stored(p, q)


def general_intersection(
    ctx: DeviceContext, left: SparseFuzzySimplicialGraph, right: SparseFuzzySimplicialGraph, weight: Float32,
) raises -> SparseFuzzySimplicialGraph:
    """umap-learn `general_simplicial_set_intersection` +
    `sparse.general_sset_intersection` (right_complement False) on the
    device: the union pattern of the two graphs, each cell
    `ug_intersect_cell` against the floors (half each graph's smallest
    stored value, at least 1e-8; umap-learn's graphs have had their explicit
    zeros eliminated, so a stored zero counts as absent); then the reset."""
    var n = left.n_samples
    if right.n_samples != n:
        raise Error("UMAP supervised target graph size differs")
    var lcsr = _ug_csr_up(ctx, left)
    var rcsr = _ug_csr_up(ctx, right)
    var left_min = ug_intersect_floor(_ug_min_stored_device(ctx, lcsr))
    var right_min = ug_intersect_floor(_ug_min_stored_device(ctx, rcsr))
    var ex = ug_intersect_expo(weight)
    var low = Int32(1) if ex[0] else Int32(0)
    var rg = _ug_blocks(n)
    var mcount = ctx.enqueue_create_buffer[DType.int32](n)
    var no_off = ctx.enqueue_create_buffer[DType.int32](1)
    var no_col = ctx.enqueue_create_buffer[DType.uint32](1)
    var no_val = ctx.enqueue_create_buffer[DType.float32](1)
    ctx.enqueue_function[ug_intersect_kernel[False]](
        lcsr.off.unsafe_ptr(), lcsr.col.unsafe_ptr(), lcsr.val.unsafe_ptr(),
        rcsr.off.unsafe_ptr(), rcsr.col.unsafe_ptr(), rcsr.val.unsafe_ptr(),
        no_off.unsafe_ptr(), mcount.unsafe_ptr(), no_col.unsafe_ptr(), no_val.unsafe_ptr(),
        Int32(n), left_min, right_min, low, ex[1], grid_dim=rg, block_dim=UG_TPB,
    )
    var moff = _ug_scan(ctx, mcount, n)
    var mnz = Int(_ug_get_i32(ctx, moff, n, 1)[0])
    var ocol = ctx.enqueue_create_buffer[DType.uint32](max(mnz, 1))
    var oval = ctx.enqueue_create_buffer[DType.float32](max(mnz, 1))
    ctx.enqueue_function[ug_intersect_kernel[True]](
        lcsr.off.unsafe_ptr(), lcsr.col.unsafe_ptr(), lcsr.val.unsafe_ptr(),
        rcsr.off.unsafe_ptr(), rcsr.col.unsafe_ptr(), rcsr.val.unsafe_ptr(),
        moff.unsafe_ptr(), mcount.unsafe_ptr(), ocol.unsafe_ptr(), oval.unsafe_ptr(),
        Int32(n), left_min, right_min, low, ex[1], grid_dim=rg, block_dim=UG_TPB,
    )
    _ = no_off^
    _ = no_col^
    _ = no_val^
    var merged = UgDeviceCsr(moff^, ocol^, oval^, mnz)
    var out = _ug_reset_device(ctx, left, merged)
    # the write pass above reads these: named past the reset's own reads (lane w697d)
    _ = mcount^
    _ = lcsr^
    _ = rcsr^
    return out^
