# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LARGEST EIGENPAIRS OF A DENSE SYMMETRIC MATRIX BY THE SPECTRAL FAMILY'S LANCZOS (lane w738, 2026-12-23): what the
biclusterings' svd_method='arpack' runs, as scipy.sparse.linalg.svds(solver='arpack') runs ARPACK's Lanczos on the
smaller Gram matrix. No eigensolver is written here: the matrix is handed, as a compressed row matrix that stores every
entry, to the thick-restart Lanczos of SpectralClustering: the host's (spectral/host/spectral_oracle.mojo
`host_lanczos_smallest`) or the device's (spectral/impl/sparse/solver/detail/lanczos.mojo
`lanczos_compute_eigenpairs`), whose words are equal on every column. The seeded start vector is that family's.

COST: once per fit. The matrix is q x q with q the smaller side of the data; its pattern is written by one pass (one
launch) over the entries. The device route takes the matrix from host words, because it was made on the linalg stack's
context and the Lanczos runs on the spectral family's: one download and one upload per fit, no arithmetic on them."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext
from core.host_parallel import host_parallelize
from core.identity_trace import IdentityTrace
from core.neural_context import process_ctx
from spectral.estimator import _DEVCTX_SLOT
from spectral.host.spectral_oracle import HostLaplacian, OracleResult, host_lanczos_smallest, lanczos_v0
from spectral.impl.sparse.linalg.detail.laplacian import DeviceCoo
from spectral.impl.sparse.solver.detail.lanczos import LANCZOS_TPB, lanczos_compute_eigenpairs
from spectral.impl.sparse.solver.lanczos_types import LANCZOS_LA, LanczosSolverConfig, LanczosStatus

#: the residual at which a pair has converged, the matrix scaled to trace 1 (SpectralClustering's eigen_tol)
comptime BC_LANCZOS_TOL = Float32(1e-5)
#: a q x q pattern's entry numbers are int32 words
comptime BC_LANCZOS_MAX_ORDER = 46340


def bicluster_ncv(q: Int, k: Int, asked: Int) raises -> Int:
    """The Krylov vectors of a solve for k pairs of a q x q matrix: `asked` (n_svd_vecs, -1 none given), refused
    outside ARPACK's range (k, q], else the spectral family's own count. This restart needs k + 2, so an asked k + 1
    runs with one vector more: the same pairs. 0 when q leaves the Lanczos no room (q <= k + 1): the caller then solves
    the matrix whole."""
    if asked >= 0 and (asked <= k or asked > q):
        # scipy's eigsh, with the parameter's name here
        raise Error("ValueError: ncv must be k<ncv<=n, ncv=" + String(asked) + ": svd_method='arpack' takes n_svd_vecs "
            + "above the " + String(k) + " singular vectors it finds and at most " + String(q) + " here")
    if q <= k + 1:
        return 0
    if asked >= 0:
        return max(asked, k + 2)
    var ncv = min(q - k, max(2 * k + 1, 20))
    return q if ncv <= k + 1 else ncv


def _pattern_kernel(rows: MutPointer[Int32, MutAnyOrigin], cols: MutPointer[Int32, MutAnyOrigin],
                    starts: MutPointer[Int32, MutAnyOrigin], q: Int32):
    """The row, the column and (the first q + 1 threads) the row start of each entry of a matrix that stores all."""
    var u = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var n = Int(q)
    if u < n * n:
        rows.unsafe_store(u, Int32(u // n))
        cols.unsafe_store(u, Int32(u - (u // n) * n))
    if u <= n:
        starts.unsafe_store(u, Int32(u * n))


def _solve_host(var matrix: List[Float32], q: Int, k: Int, ncv: Int, seed: UInt64, mut values: List[Float32],
                mut vectors: List[Float32]) raises -> Bool:
    var whole = HostLaplacian[DType.float32](q)
    var rows = List[Int32](length=q * q, fill=Int32(0))
    var cols = List[Int32](length=q * q, fill=Int32(0))
    var starts = List[Int32](length=q + 1, fill=Int32(0))

    def _row(r: Int) {mut rows, mut cols, mut starts, imm q}:
        starts[r + 1] = Int32((r + 1) * q)
        for c in range(q):  # native data loop (one row's entries)
            rows[r * q + c] = Int32(r)
            cols[r * q + c] = Int32(c)

    host_parallelize(_row, q, q * q)
    swap(whole.rows, rows)
    swap(whole.cols, cols)
    swap(whole.indptr, starts)
    swap(whole.vals, matrix)
    var result = OracleResult[DType.float32]()
    host_lanczos_smallest[DType.float32](whole, k, 10 * q, ncv, BC_LANCZOS_TOL, LANCZOS_LA, lanczos_v0(seed, q),
                                         result, List[Float32]())
    swap(values, result.ritz)
    swap(vectors, result.ritz_vectors)
    return result.converged


def _solve_device(matrix: List[Float32], q: Int, k: Int, ncv: Int, seed: UInt64, mut values: List[Float32],
                  mut vectors: List[Float32]) raises -> Bool:
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var entries = q * q
    var rows = ctx.enqueue_create_buffer[DType.int32](entries)
    var cols = ctx.enqueue_create_buffer[DType.int32](entries)
    var starts = ctx.enqueue_create_buffer[DType.int32](q + 1)
    var vals = ctx.enqueue_create_buffer[DType.float32](entries)
    ctx.enqueue_copy(dst_buf=vals, src_ptr=matrix.unsafe_ptr())
    ctx.enqueue_function[_pattern_kernel](
        rows.unsafe_ptr(), cols.unsafe_ptr(), starts.unsafe_ptr(), Int32(q),
        grid_dim=(entries + q + LANCZOS_TPB) // LANCZOS_TPB, block_dim=LANCZOS_TPB)
    ctx.synchronize()  # the caller's words were read
    var whole = DeviceCoo(q, entries, rows^, cols^, vals^, starts^)
    var config = LanczosSolverConfig(n_components=k, max_iterations=10 * q, ncv=ncv, tolerance=BC_LANCZOS_TOL,
                                     which=LANCZOS_LA, has_seed=True, seed=seed)
    var trace = IdentityTrace()
    var status = LanczosStatus.empty()
    var no_start = List[Float32]()
    _ = lanczos_compute_eigenpairs(ctx, config, whole, no_start, False, values, vectors, trace, status)
    return status.converged


def bicluster_top_eigenpairs[DEVICE: Bool](var matrix: List[Float32], q: Int, k: Int, ncv: Int, seed: UInt64,
                                           mut values: List[Float32], mut vectors: List[Float32]) raises:
    """The k largest eigenvalues of the symmetric q x q `matrix` (scaled to trace 1 by the caller), ascending, and
    their unit vectors, k x q. `ncv` from `bicluster_ncv` (not 0)."""
    if q > BC_LANCZOS_MAX_ORDER:
        raise Error("ValueError: svd_method='arpack' solves the smaller side's Gram matrix, of at most "
            + String(BC_LANCZOS_MAX_ORDER) + " rows, got " + String(q) + "; use svd_method='randomized'")
    var converged: Bool
    comptime if DEVICE:
        converged = _solve_device(matrix, q, k, ncv, seed, values, vectors)
    else:
        converged = _solve_host(matrix^, q, k, ncv, seed, values, vectors)
    if not converged:
        # scipy's ArpackNoConvergence, in the same circumstances: the iterations ran out
        raise Error("RuntimeError: svd_method='arpack' did not converge in " + String(10 * q)
            + " Lanczos steps; give more vectors (n_svd_vecs) or use svd_method='randomized'")
