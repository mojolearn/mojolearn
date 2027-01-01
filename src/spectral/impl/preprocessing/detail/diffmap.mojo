# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The diffusion map on the device (lane sc-graph-1, 2026-11-28; Scanpy
`tl.diffmap`; the arithmetic is `spectral/diffmap_words.mojo`'s).

THE SEQUENCE, EVERY PIECE THE SPECTRAL EMBEDDING'S OWN
  W (diagonal dropped) -> compute_graph_laplacian    D - A, canonical COO, one
                                                     diagonal entry per row
                       -> coo_diagonal_kernel         q = the degrees of W
                       -> diffmap_density_kernel      K = w / (q_r q_c) in place,
                                                     the diagonal entries 0
                       -> laplacian_of_device_coo     D_K - K on the same COO
                       -> laplacian_normalize_device  L_sym(K), diag = sqrt(deg K)
                       -> negate, compute_eigenpairs_keep_device (keep: the
                          Ritz values and the UNDIVIDED Ritz vectors, the
                          eigenvectors of T = I - L_sym(K) Scanpy returns)
No host step between the upload of W and the one download of the pairs: W's
diagonal is dropped on the device (`diffmap_drop_diagonal_device`, lane
perf-leftovers-1), one scalar read sizing the Laplacian."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.memory import stack_allocation

from core.identity_trace import IdentityTrace
from core.device_fold import device_exclusive_scan_total, scan_total_blocks
from core.hostptr import f32_ptr
from core.transfer import transfer_upload_ptr
from spectral.checks.device_io import download_f32, download_i32
from spectral.diffmap_words import (
    diffmap_density_value, dpt_distance_cell, dpt_max_step, dpt_max_pair, dpt_scale, dpt_weights, DptPtr,
    DPT_NO_SCALE,
)
from spectral.impl.spectral_predict_common import SpectralPredictionState
from spectral.impl.sparse.matrix.detail.diagonal import coo_diagonal_kernel
from spectral.impl.sparse.linalg.detail.laplacian import (
    LAPLACIAN_TPB,
    compute_graph_laplacian_device_input,
    laplacian_normalize_device,
    laplacian_of_device_coo,
)
from spectral.impl.sparse.solver.detail.lanczos import LANCZOS_TPB
from spectral.impl.sparse.solver.lanczos_types import LANCZOS_LM_PLUS_ONE
from spectral.impl.preprocessing.detail.spectral_embedding import (
    SpectralEmbeddingParams,
    compute_eigenpairs_keep_device,
    negate_kernel,
)


def diffmap_density_kernel(
    rows: MutPointer[Int32, MutAnyOrigin],
    cols: MutPointer[Int32, MutAnyOrigin],
    vals: MutPointer[Float32, MutAnyOrigin],
    q: MutPointer[Float32, MutAnyOrigin],
    nnz_in: Int32,
):
    """Entry i of W's Laplacian `D - A` becomes K's entry: off the diagonal
    -(-w) / (q_r q_c) (`diffmap_density_value`; the negation is exact), the
    diagonal 0 (W had none). Reads q, writes only its own entry."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(nnz_in):
        return
    var r = Int(rows.unsafe_load(i))
    var c = Int(cols.unsafe_load(i))
    if r == c:
        vals.unsafe_store(i, Float32(0))
    else:
        vals.unsafe_store(i, diffmap_density_value(-vals.unsafe_load(i), q.unsafe_load(r), q.unsafe_load(c)))


def transform_diffmap_keep(
    ctx: DeviceContext,
    n_components: Int,
    seed: UInt64,
    tolerance: Float32,
    n: Int,
    nnz: Int,
    var rows0: DeviceBuffer[DType.int32],
    var cols0: DeviceBuffer[DType.int32],
    var vals0: DeviceBuffer[DType.float32],
    mut state: SpectralPredictionState,
    mut trace: IdentityTrace,
    tpb: Int = LAPLACIAN_TPB,
    lanczos_tpb: Int = LANCZOS_TPB,
) raises -> Int:
    """The module sequence on W, the `nnz` COO triples already on the device
    (lane perf-leftovers-1: uploaded once by the caller; the diagonal is
    dropped HERE, `diffmap_drop_diagonal_device`, where it was a host walk):
    `state.eigenvalues` receives the k Ritz values of -L_sym(K) in
    decreasing order and `state.eigenvectors` the n x k row-major
    eigenvectors in the same column order. Returns k."""
    if n <= 0:
        raise Error("diffusion map: the graph must have n > 0")
    var params = SpectralEmbeddingParams(
        n_components=n_components, n_neighbors=0, norm_laplacian=True, drop_first=False,
        tolerance=tolerance, has_seed=True, seed=seed,
    )
    var w_rows = ctx.enqueue_create_buffer[DType.int32](max(nnz, 1))
    var w_cols = ctx.enqueue_create_buffer[DType.int32](max(nnz, 1))
    var w_vals = ctx.enqueue_create_buffer[DType.float32](max(nnz, 1))
    var kept = diffmap_drop_diagonal_device(ctx, nnz, rows0, cols0, vals0, w_rows, w_cols, w_vals, tpb)
    _ = rows0^  # read by the compaction above (it waits inside)
    _ = cols0^
    _ = vals0^
    var lap = compute_graph_laplacian_device_input(ctx, n, kept, w_rows^, w_cols^, w_vals^, True, tpb)
    # final-sc: `lnnz` (the Laplacian's entries); `nnz` is the argument now (a second `var nnz` is a redefinition)
    var lnnz = lap.nnz
    var q = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.enqueue_memset(q, Float32(0.0))
    var grid = (lnnz + tpb - 1) // tpb
    ctx.enqueue_function[coo_diagonal_kernel](
        lap.rows.unsafe_ptr(), lap.cols.unsafe_ptr(), lap.vals.unsafe_ptr(), q.unsafe_ptr(), Int32(lnnz),
        grid_dim=(grid, 1, 1), block_dim=(tpb, 1, 1),
    )
    ctx.enqueue_function[diffmap_density_kernel](
        lap.rows.unsafe_ptr(), lap.cols.unsafe_ptr(), lap.vals.unsafe_ptr(), q.unsafe_ptr(), Int32(lnnz),
        grid_dim=(grid, 1, 1), block_dim=(tpb, 1, 1),
    )
    ctx.synchronize()
    _ = q^  # read by the density launch above; drained before release
    var lap_k = laplacian_of_device_coo(ctx, lap^, tpb)
    var diagonal = ctx.enqueue_create_buffer[DType.float32](n)
    lap_k = laplacian_normalize_device(ctx, lap_k^, diagonal, tpb)
    ctx.enqueue_function[negate_kernel](
        lap_k.vals.unsafe_ptr(), Int32(lap_k.nnz),
        grid_dim=((lap_k.nnz + tpb - 1) // tpb, 1, 1), block_dim=(tpb, 1, 1),
    )
    ctx.synchronize()
    trace.record_device[DType.float32](ctx, "diffmap.L.vals", lap_k.vals, lap_k.nnz)
    var d_emb = ctx.enqueue_create_buffer[DType.float32](1)
    var n_out = compute_eigenpairs_keep_device(
        ctx, params, n, lap_k, diagonal, d_emb, state, True, trace, lanczos_tpb, which=LANCZOS_LM_PLUS_ONE,
    )
    _ = d_emb^
    _ = diagonal^
    _ = lap_k^
    return n_out


# ---------------------------------------------------------------- W's diagonal dropped on the device
# (lane perf-leftovers-1, 2026-11-29). `coo_remove_diagonal` (spectral/impl/sparse/op/coo_ops.mojo) was a serial
# host walk over every entry of the copied arrays; here a flag launch, the device exclusive scan
# (`device_exclusive_scan_total`: integer, exact) and a scatter keep every entry with row != col at its rank among
# the kept, so the kept entries and their order are the walk's (entries out of range are kept, as the walk kept
# them, for the Laplacian's refusal). One scalar read (the kept count) sizes the Laplacian and refuses an empty
# graph with the walk's message. No bit moves.


def diffmap_offdiag_flag_kernel(
    rows: MutPointer[Int32, MutAnyOrigin],
    cols: MutPointer[Int32, MutAnyOrigin],
    keep: MutPointer[Int32, MutAnyOrigin],
    nnz_in: Int32,
):
    """`keep[i]` = 1 when entry i is off the diagonal, else 0 (the scan's input). Writes only its own word."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(nnz_in):
        return
    keep.unsafe_store(i, Int32(1) if rows.unsafe_load(i) != cols.unsafe_load(i) else Int32(0))


def diffmap_offdiag_scatter_kernel(
    rows: MutPointer[Int32, MutAnyOrigin],
    cols: MutPointer[Int32, MutAnyOrigin],
    vals: MutPointer[Float32, MutAnyOrigin],
    rank: MutPointer[Int32, MutAnyOrigin],
    o_rows: MutPointer[Int32, MutAnyOrigin],
    o_cols: MutPointer[Int32, MutAnyOrigin],
    o_vals: MutPointer[Float32, MutAnyOrigin],
    nnz_in: Int32,
):
    """An off-diagonal entry i goes to slot `rank[i]` (the exclusive scan of the flags): distinct slots, the
    input's order."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(nnz_in):
        return
    var r = rows.unsafe_load(i)
    var c = cols.unsafe_load(i)
    if r != c:
        var j = Int(rank.unsafe_load(i))
        o_rows.unsafe_store(j, r)
        o_cols.unsafe_store(j, c)
        o_vals.unsafe_store(j, vals.unsafe_load(i))


def diffmap_drop_diagonal_device(
    ctx: DeviceContext,
    nnz: Int,
    mut rows: DeviceBuffer[DType.int32],
    mut cols: DeviceBuffer[DType.int32],
    mut vals: DeviceBuffer[DType.float32],
    mut o_rows: DeviceBuffer[DType.int32],
    mut o_cols: DeviceBuffer[DType.int32],
    mut o_vals: DeviceBuffer[DType.float32],
    tpb: Int = LAPLACIAN_TPB,
) raises -> Int:
    """The off-diagonal entries of the `nnz` COO triples, in order, into o_* (each at least nnz slots); returns
    how many. Refuses a graph with none, by `coo_remove_diagonal`'s message."""
    if nnz <= 0:
        raise Error("spectral embedding: the connectivity graph has no off-diagonal entries")
    var rank = ctx.enqueue_create_buffer[DType.int32](nnz + 1)
    var grid = (nnz + tpb - 1) // tpb
    ctx.enqueue_function[diffmap_offdiag_flag_kernel](
        rows.unsafe_ptr(), cols.unsafe_ptr(), rank.unsafe_ptr(), Int32(nnz),
        grid_dim=(grid, 1, 1), block_dim=(tpb, 1, 1),
    )
    var ssum = ctx.enqueue_create_buffer[DType.int32](scan_total_blocks(nnz))
    device_exclusive_scan_total(ctx, rank, nnz, ssum)
    ctx.enqueue_function[diffmap_offdiag_scatter_kernel](
        rows.unsafe_ptr(), cols.unsafe_ptr(), vals.unsafe_ptr(), rank.unsafe_ptr(),
        o_rows.unsafe_ptr(), o_cols.unsafe_ptr(), o_vals.unsafe_ptr(), Int32(nnz),
        grid_dim=(grid, 1, 1), block_dim=(tpb, 1, 1),
    )
    # the one scalar read: the kept count (it waits for the launches above)
    var kept = Int(download_i32(ctx, rank.create_sub_buffer[DType.int32](nnz, 1), 1)[0])
    _ = ssum^
    _ = rank^
    if kept == 0:
        raise Error("spectral embedding: the connectivity graph has no off-diagonal entries")
    return kept


# ---------------------------------------------------------------- diffusion pseudotime (lane sc-dpt-1, 2026-11-28)
# Scanpy `tl.dpt`, n_branchings = 0; the arithmetic is `spectral/diffmap_words.mojo`'s (`dpt_*`), the host column
# is `host_spectral_dpt` (spectral/host/spectral_oracle.mojo). Three launches, no host step between the upload of
# the map and the one download of the pseudotimes:
#   dpt_distance_kernel  one thread per cell: its fixed fold over the components
#   dpt_max_kernel       one block: each thread's strided running maximum, then the shared-memory tree in a
#                        fixed order (a maximum is exact in any grouping, so this is the host column's word)
#   dpt_scale_kernel     one thread per cell: distance / scale, in place

#: Threads per block of the three launches. The maximum's shared page is DPT_TPB float32 words (1 KiB: inside
#: every vendor's shared-memory limit, Metal's 32 KiB included).
comptime DPT_TPB = 256


def dpt_distance_kernel(
    psi: MutPointer[Float32, MutAnyOrigin],
    lam: MutPointer[Float32, MutAnyOrigin],
    wts: MutPointer[Float32, MutAnyOrigin],
    dist: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    stride_in: Int32,
    k_in: Int32,
    root_in: Int32,
):
    """`dist[x]` = the DPT distance of cell x to the root (`dpt_distance_cell`). Writes only its own word."""
    var x = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if x >= Int(n_in):
        return
    dist.unsafe_store(x, dpt_distance_cell(psi, lam, wts, Int(stride_in), Int(k_in), Int(root_in), x))


def dpt_max_kernel(
    dist: MutPointer[Float32, MutAnyOrigin],
    scale: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
):
    """One block of DPT_TPB threads: `scale[0]` = the largest finite distance (`dpt_max_step` over cells t,
    t + DPT_TPB, ... per thread, then the halving tree `dpt_max_pair`), DPT_NO_SCALE when none is finite."""
    comptime assert DPT_TPB * 4 <= 32768, "dpt_max_kernel: shared page exceeds 32 KiB"
    var part = stack_allocation[DPT_TPB, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var t = Int(thread_idx.x)
    var n = Int(n_in)
    var m = DPT_NO_SCALE
    var j = t
    while j < n:
        m = dpt_max_step(m, dist.unsafe_load(j))
        j += DPT_TPB
    part[unsafe_offset=t] = m
    barrier()
    var w = DPT_TPB // 2
    while w >= 1:
        if t < w:
            part[unsafe_offset=t] = dpt_max_pair(part[unsafe_offset=t], part[unsafe_offset=t + w])
        barrier()
        w = w // 2
    if t == 0:
        scale.unsafe_store(0, part[unsafe_offset=0])


def dpt_scale_kernel(
    dist: MutPointer[Float32, MutAnyOrigin],
    scale: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
):
    """`dist[x]` = `dpt_scale(dist[x], scale[0])` in place (the scale was checked by nobody here: a
    DPT_NO_SCALE scale leaves only non-finite distances, which `dpt_scale` returns as +inf or the one NaN word)."""
    var x = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if x >= Int(n_in):
        return
    dist.unsafe_store(x, dpt_scale(dist.unsafe_load(x), scale.unsafe_load(0)))


struct DptThere(Movable):
    """A diffusion map's words on the device, uploaded once a call: the n x stride eigenvectors, the eigenvalues used and the
    coefficients formed of them; and the n pseudotimes `transform_dpt` leaves. The branchings (dpt_branch.mojo) read all four."""
    var psi: DeviceBuffer[DType.float32]
    var lam: DeviceBuffer[DType.float32]
    var wts: DeviceBuffer[DType.float32]
    var dist: DeviceBuffer[DType.float32]

    def __init__(out self, ctx: DeviceContext, eigenvalues: Int, eigenvectors: Int, n: Int, stride: Int, k: Int) raises:
        """From the host words at the two addresses, which the caller keeps alive for the call; `k` eigenvalues are used."""
        self.psi = transfer_upload_ptr[DType.float32](ctx, f32_ptr(eigenvectors), n * stride, n * stride)
        self.lam = transfer_upload_ptr[DType.float32](ctx, f32_ptr(eigenvalues), k, k)
        # the k coefficients once, on the host (the host column forms the same words): every cell reads them
        var lp: DptPtr = f32_ptr(eigenvalues).unsafe_origin_cast[MutAnyOrigin]()
        var w_host = dpt_weights(lp, k)
        var nw = len(w_host)
        self.wts = transfer_upload_ptr[DType.float32](ctx, f32_ptr(Int(w_host.unsafe_ptr())), nw, nw)
        _ = len(w_host)  # read in place by the upload above (it waits inside)
        self.dist = ctx.enqueue_create_buffer[DType.float32](n)


def transform_dpt(
    ctx: DeviceContext,
    mut there: DptThere,
    n: Int,
    stride: Int,
    k: Int,
    root: Int,
    mut pseudotime: List[Float32],
    mut trace: IdentityTrace,
) raises -> Float32:
    """The pseudotimes of the `n` cells to `root` from the map `there` (`k` components of `stride`): the three launches, one
    download. They stay in `there.dist`; `pseudotime` receives the n words; returns the scale."""
    var scale = ctx.enqueue_create_buffer[DType.float32](1)
    var grid = (n + DPT_TPB - 1) // DPT_TPB
    ctx.enqueue_function[dpt_distance_kernel](
        there.psi.unsafe_ptr(), there.lam.unsafe_ptr(), there.wts.unsafe_ptr(), there.dist.unsafe_ptr(), Int32(n), Int32(stride), Int32(k),
        Int32(root),
        grid_dim=(grid, 1, 1), block_dim=(DPT_TPB, 1, 1),
    )
    ctx.enqueue_function[dpt_max_kernel](
        there.dist.unsafe_ptr(), scale.unsafe_ptr(), Int32(n),
        grid_dim=(1, 1, 1), block_dim=(DPT_TPB, 1, 1),
    )
    ctx.enqueue_function[dpt_scale_kernel](
        there.dist.unsafe_ptr(), scale.unsafe_ptr(), Int32(n),
        grid_dim=(grid, 1, 1), block_dim=(DPT_TPB, 1, 1),
    )
    ctx.synchronize()
    trace.record_device[DType.float32](ctx, "dpt.pseudotime", there.dist, n)
    pseudotime = download_f32(ctx, there.dist, n)
    var words = download_f32(ctx, scale, 1)
    _ = scale^
    return words[0]
