# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RUNS OF sparse.linalg.eigsh, eigs AND svds (lane w740, 2026-12-23) on the host column and on this library's GPU,
over bodies the library has:

  eigsh  the thick-restart Lanczos of the spectral family (spectral/impl/sparse/solver/detail/lanczos.mojo and its host
         twin in spectral/host/spectral_oracle.mojo), which is ARPACK's method for a symmetric matrix; every `which` is
         its one selection rule (lanczos_types.mojo `lanczos_which_split`)
  svds   the same Lanczos (solver 'arpack' and 'propack') or the LOBPCG (spectral/lobpcg.mojo, 'lobpcg') for the
         largest eigenvalues of [[0, A], [A^T, 0]], which are A's singular values: the Lanczos recursion of that matrix
         from a vector on one side alone IS PROPACK's bidiagonalization of A, and unlike the A^T A of SciPy's 'arpack'
         it does not square the singular values, which in float32 would lose every one below 3e-4 of the largest. Then
         SciPy's own last steps: the vectors of the shorter side made orthonormal by a QR factorization, A applied to
         them, and the SVD of that thin product
  eigs   spectral/krylov.mojo `eigs_solve`

THE DENSE ROUTE. A basis as long as the matrix is no saving over a dense factorization, which is exact in one go: then
eigsh is linalg.eigh's eigensolver and svds linalg.svd's factorization, on the x_decomp kit. svds' smallest singular
values (which='SM') always take it: no Krylov iteration on A or on A^T A resolves them in float32.

THE BOUNDS. The iterations run on A 2^k with its norm (the largest row sum of magnitudes) in [1/2, 1), so the solvers'
fixed bounds are relative to it. tol is relative to that norm; 0 (SciPy's machine precision) is EIGS_ATTAIN sqrt(k) for
the residual of the k vectors together, which rounding alone leaves.

State: none."""
from std.memory import unsafe_memcpy
from max.gpu.host import DeviceBuffer, DeviceContext
from core.fn_entry_kit import FnResult
from core.identity_trace import IdentityTrace
from core.neural_context import process_ctx
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from spectral.checks.device_io import download_f32
from spectral.host.krylov_host import KrylovHostOps
from spectral.host.lobpcg_host import LobpcgHostOps
from spectral.host.spectral_oracle import HostLaplacian, OracleResult, host_lanczos_smallest, lanczos_v0
from spectral.impl.sparse.linalg.detail.laplacian import DeviceCoo
from spectral.impl.sparse.solver.detail.lanczos import lanczos_compute_eigenpairs
from spectral.impl.sparse.solver.detail.lobpcg_device import lobpcg_eigenpairs_device
from spectral.impl.sparse.solver.lanczos_types import (
    LANCZOS_LA, LanczosSolverConfig, LanczosStatus, lanczos_which_split,
)
from spectral.krylov import KrylovCsr, KrylovOps, eigs_sizes, eigs_solve
from spectral.krylov_cells import KW_WORDS
from spectral.krylov_device import KrylovDeviceOps
from spectral.lobpcg import LOB_S, lobpcg_direct, lobpcg_largest
from spectral.sparse_operand import (
    sparse_augmented, sparse_dense_words, sparse_row_norm, sparse_scaled, sparse_unit_exponent,
)
from x_decomp.cells import F32Ptr
from x_decomp.eigh_tridiag_cells import tf_ldexp, tf_mul, tf_sqrt
from x_decomp.linalg_ops_kit_run import LinKit, OP_MUL, lin_svd_tall_run

#: 2^-20: eight float32 roundings of a matrix of norm 1, for each wanted vector
comptime EIGS_ATTAIN = Float32(9.5367431640625e-07)
#: linalg.svd's rank cut (gemm/linalg_fn_entry.mojo LINALG_FN_SVD_NULL_RTOL): 2^-20
comptime _SVD_NULL_RTOL = 9.5367431640625e-07

comptime I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime F32P = MutPointer[Float32, MutUntrackedOrigin]

comptime SVDS_ARPACK = 0
comptime SVDS_LOBPCG = 1
comptime SVDS_PROPACK = 2


struct EigsAsk(Movable):
    """What the three functions are asked, admitted (spectral/sparse_linalg_fn_entry.mojo)."""
    var address: Int  # A as the caller gave it, with its dtype word
    var dtype: Int
    var k: Int
    var which: Int
    var ncv: Int
    var maxiter: Int
    var tol: Float32
    var seed: UInt64
    var v0: List[Float32]  # empty: the fixed start
    var vectors: Bool

    def __init__(out self):
        self.address = 0
        self.dtype = 0
        self.k = 0
        self.which = 0
        self.ncv = 0
        self.maxiter = 0
        self.tol = Float32(0.0)
        self.seed = UInt64(0)
        self.v0 = List[Float32]()
        self.vectors = False


def _bound(tol: Float32, k: Int) -> Float32:
    return max(tol, tf_mul(EIGS_ATTAIN, tf_sqrt(Float32(k))))


def _no_convergence(who: String, status: LanczosStatus) -> Error:
    """SciPy's ArpackNoConvergence (a RuntimeError)."""
    return Error("RuntimeError: mojolearn.sparse.linalg." + who + ": no convergence after " + String(status.restarts)
        + " restarts (residual " + String(status.residual) + " of a matrix scaled to norm 1); raise maxiter or ncv, or "
        + "pass a larger tol")


def _scaled_back(values: List[Float32], k: Int, dst: Int):
    var p = F32Ptr(unsafe_from_address=dst)
    for i in range(len(values)):  # small-loop(the answered eigenvalues)
        p.unsafe_store(i, tf_ldexp(values[i], -k))


def _kit_words(mut kit: LinKit, m: Int, dst: Int) raises:
    """Kit matrix m's words at host address dst."""
    var count = kit.n(m)
    var src = kit.ptr(m)
    unsafe_memcpy(dest=F32P(unsafe_from_address=dst), src=src, count=count)


def _index_row(mut kit: LinKit, columns: List[Int]) raises -> Int:
    var row = kit.zeros(1, len(columns))
    var p = kit.ptr(row)
    for i in range(len(columns)):  # driver-loop: over the wanted columns
        p[i] = Float32(columns[i])
    return row


def _largest_rows[DEVICE: Bool](a: KrylovCsr, k: Int, ncv: Int, restarts: Int, tol: Float32, which: Int,
                                v0: List[Float32], seed: UInt64, mut values: List[Float32], mut rows: List[Float32],
                                ) raises -> LanczosStatus:
    """The Lanczos' k pairs of the symmetric a (n x n, k + 1 < ncv < n): `values` ascending, `rows` k x n."""
    var n = a.rows
    var steps = ncv + restarts * (ncv - k)
    var status = LanczosStatus.empty()
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var matrix = _device_matrix(ctx, a)
        var trace = IdentityTrace()
        var config = LanczosSolverConfig(n_components=k, max_iterations=steps, ncv=ncv, tolerance=tol, which=which,
                                         has_seed=True, seed=seed)
        _ = lanczos_compute_eigenpairs(ctx, config, matrix, v0, len(v0) > 0, values, rows, trace, status)
        _ = matrix^
    else:
        var matrix = HostLaplacian[DType.float32](n)
        matrix.indptr = List[Int32](unsafe_uninit_length=n + 1)
        matrix.cols = List[Int32](unsafe_uninit_length=max(a.entries, 1))
        matrix.vals = List[Float32](unsafe_uninit_length=max(a.entries, 1))
        unsafe_memcpy(dest=I32P(unsafe_from_address=Int(matrix.indptr.unsafe_ptr())),
                      src=I32P(unsafe_from_address=a.offsets), count=n + 1)
        if a.entries > 0:
            unsafe_memcpy(dest=I32P(unsafe_from_address=Int(matrix.cols.unsafe_ptr())),
                          src=I32P(unsafe_from_address=a.columns), count=a.entries)
            unsafe_memcpy(dest=F32P(unsafe_from_address=Int(matrix.vals.unsafe_ptr())),
                          src=F32P(unsafe_from_address=a.values), count=a.entries)
        var result = OracleResult[DType.float32]()
        var start = v0.copy() if len(v0) > 0 else lanczos_v0(seed, n)
        host_lanczos_smallest[DType.float32](matrix, k, steps, ncv, tol, which, start, result, List[Float32]())
        status = LanczosStatus(restarts=result.restarts, iterations=steps, converged=result.converged,
                               residual=result.restart_res[len(result.restart_res) - 1])
        values = result.ritz.copy()
        swap(rows, result.ritz_vectors)
    return status^


def _device_matrix(ctx: DeviceContext, a: KrylovCsr) raises -> DeviceCoo:
    """The Lanczos' operand: the CSR alone (its COO rows serve the components rule of a graph, which is off here)."""
    var entries = max(a.entries, 1)
    var rows = ctx.enqueue_create_buffer[DType.int32](1)
    var columns = ctx.enqueue_create_buffer[DType.int32](entries)
    var values = ctx.enqueue_create_buffer[DType.float32](entries)
    var offsets = ctx.enqueue_create_buffer[DType.int32](a.rows + 1)
    ctx.enqueue_copy(dst_buf=offsets, src_ptr=I32P(unsafe_from_address=a.offsets))
    if a.entries > 0:
        ctx.enqueue_copy(dst_buf=columns, src_ptr=I32P(unsafe_from_address=a.columns))
        ctx.enqueue_copy(dst_buf=values, src_ptr=F32P(unsafe_from_address=a.values))
    ctx.synchronize()  # the host words may go
    return DeviceCoo(a.rows, a.entries, rows^, columns^, values^, offsets^)


def _largest_block[DEVICE: Bool](a: KrylovCsr, k: Int, maxiter: Int, tol: Float32, seed: UInt64,
                                 mut values: List[Float32], mut rows: List[Float32]) raises -> LanczosStatus:
    """The LOBPCG's k largest pairs of the symmetric a of norm at most 1 (n >= 5 k + 1), as `_largest_rows`."""
    var n = a.rows
    var status = LanczosStatus.empty()
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var matrix = _device_matrix(ctx, a)
        var unread = ctx.enqueue_create_buffer[DType.float32](1)
        var found = ctx.enqueue_create_buffer[DType.float32](k * n)
        status = lobpcg_eigenpairs_device(ctx, matrix, k, tol, seed, False, unread, values, found, maxiter)
        rows = download_f32(ctx, found, k * n)
        _ = found^
        _ = unread^
        _ = matrix^
    else:
        var ops = LobpcgHostOps(n, a.entries, a.offsets, a.columns, a.values, List[Float32](length=1, fill=Float32(0.0)),
                                3 * (k + 1))
        status = lobpcg_largest(ops, n, k, tol, seed, False, values, maxiter)
        rows = List[Float32](unsafe_uninit_length=k * n)
        # the wanted vectors are the last k rows of S (spectral/lobpcg.mojo)
        unsafe_memcpy(dest=F32Ptr(unsafe_from_address=Int(rows.unsafe_ptr())),
                      src=F32Ptr(unsafe_from_address=Int(ops.buffers[LOB_S].unsafe_ptr()) + 4 * (2 * k + 3) * n),
                      count=k * n)
        _ = ops^
    return status^


def eigsh_run[DEVICE: Bool](mut kit: LinKit, a: KrylovCsr, ask: EigsAsk, mut fields: FnResult) raises:
    """eigsh: the fields w (k, ascending) and v (n x k, each column's largest entry positive)."""
    comptime who = "eigsh"
    var n = a.rows
    var k = ask.k
    var norm = sparse_row_norm(a, who)
    if ask.ncv >= n:
        var held = List[Float32]()
        var at = sparse_dense_words(ask.address, ask.dtype, n, n, who, held)
        var v = 0
        var m = kit.borrow(at, n, n)
        var w = kit.eigh(m, 1, v)
        var all = List[Float32](unsafe_uninit_length=n)
        _kit_words(kit, w, Int(all.unsafe_ptr()))
        var split = lanczos_which_split[DType.float32](all, n, k, ask.which)
        var columns = List[Int]()
        for c in range(k):  # small-loop(the wanted pairs)
            columns.append(c if c < split[0] else split[1] + c)
        var wp = F32Ptr(unsafe_from_address=fields.alloc(0, [k]))
        for c in range(k):  # small-loop(the wanted pairs)
            wp.unsafe_store(c, all[columns[c]])
        if ask.vectors:
            var index = _index_row(kit, columns)
            var taken = kit.take_cols_m(v, index, k)
            var signs = kit.absmax_signs(taken, True)
            var signed = kit.ew(OP_MUL, taken, signs)
            _kit_words(kit, signed, fields.alloc(1, [n, k]))
        _ = len(held)  # read through its address by the kit above
        return
    var e = sparse_unit_exponent(norm)
    var scaled = sparse_scaled(a, e)
    var unit = a.copy()
    unit.values = Int(scaled.unsafe_ptr())
    var values = List[Float32]()
    var rows = List[Float32]()
    var status = _largest_rows[DEVICE](unit, k, ask.ncv, ask.maxiter, _bound(ask.tol, k), ask.which, ask.v0, ask.seed,
                                       values, rows)
    _ = len(scaled)  # read through its address above
    if not status.converged:
        raise _no_convergence(who, status)
    _scaled_back(values, e, fields.alloc(0, [k]))
    if ask.vectors:
        var z = kit.borrow(Int(rows.unsafe_ptr()), k, n)
        var signs = kit.absmax_signs(z, False)
        var signed = kit.ew(OP_MUL, z, signs)
        var columns = kit.transpose(signed)
        _kit_words(kit, columns, fields.alloc(1, [n, k]))
    _ = len(rows)  # read through its address by the kit above


def _eigs[O: KrylovOps](mut ops: O, n: Int, e: Int, ask: EigsAsk, mut fields: FnResult) raises:
    var values = List[Float32]()
    var held = List[Float32]()
    if ask.vectors:
        held = List[Float32](unsafe_uninit_length=2 * n * ask.k)
    var start = Int(ask.v0.unsafe_ptr()) if len(ask.v0) > 0 else 0
    var status = eigs_solve(ops, n, ask.k, ask.ncv, ask.which, _bound(ask.tol, ask.k), ask.maxiter, start, ask.seed,
                            values, Int(held.unsafe_ptr()) if ask.vectors else 0)
    if not status.converged:
        raise _no_convergence(String("eigs"), status)
    _scaled_back(values, e, fields.alloc(0, [ask.k]))
    if ask.vectors:
        unsafe_memcpy(dest=F32Ptr(unsafe_from_address=fields.alloc(1, [n, ask.k])),
                      src=F32Ptr(unsafe_from_address=Int(held.unsafe_ptr())), count=2 * n * ask.k)
    _ = len(held)  # written through its address above


def eigs_run[DEVICE: Bool](a: KrylovCsr, ask: EigsAsk, mut fields: FnResult) raises:
    """eigs: the fields w (k complex64) and v (n x k complex64)."""
    var n = a.rows
    var e = sparse_unit_exponent(sparse_row_norm(a, String("eigs")))
    var scaled = sparse_scaled(a, e)
    var unit = a.copy()
    unit.values = Int(scaled.unsafe_ptr())
    var none = KrylovCsr(0, 0, 0, 0, 0, 0)
    var sizes = eigs_sizes(n, ask.k, ask.ncv)
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var ops = KrylovDeviceOps(ctx, unit, none, sizes, ask.ncv)
        _eigs(ops, n, e, ask, fields)
        _ = ops^
    else:
        var ops = KrylovHostOps(unit, none, sizes)
        _eigs(ops, n, e, ask, fields)
        _ = ops^
    _ = len(scaled)  # read through its address above


def _block_product[O: KrylovOps](mut ops: O, a: KrylovCsr, k: Int, x: Int, y: Int) raises:
    """The k rows at host address y are A times the k rows at x."""
    ops.put(1, x, k * a.cols)
    for c in range(k):  # driver-loop: over the block's vectors, one product each
        ops.apply(False, 2, c * a.rows, 1, c * a.cols)
    ops.fetch(2, k * a.rows, y)


def svds_run[DEVICE: Bool](mut kit: LinKit, a: KrylovCsr, turned: KrylovCsr, ask: EigsAsk, solver: Int, smallest: Bool,
                           mut fields: FnResult) raises:
    """svds: the fields u (m x k), s (k, ascending) and vh (k x n); each column of u has its largest entry positive."""
    comptime who = "svds"
    var m = a.rows
    var n = a.cols
    var p = min(m, n)
    var q = max(m, n)
    var k = ask.k
    var tall = n <= m
    # ncv vectors of A^T A span what 2 ncv vectors of the augmented matrix do
    var basis = max(2 * ask.ncv, k + 2)
    var norm = max(sparse_row_norm(a, who), sparse_row_norm(turned, who))
    var dense = smallest or norm == Float32(0.0) or (basis >= m + n if solver != SVDS_LOBPCG
                                                     else lobpcg_direct(m + n, k))
    var held = List[Float32]()
    var product = List[Float32]()
    var s = 0
    var vt = 0
    var longer = 0  # the vectors of the longer side, q x k, and of the shorter, p x k
    var shorter = 0
    var columns = List[Int]()
    if dense:
        var at = sparse_dense_words(ask.address, ask.dtype, m, n, who, held)
        var matrix = kit.borrow(at, m, n)
        if not tall:
            matrix = kit.transpose(matrix)
        longer = lin_svd_tall_run(kit, matrix, False, _SVD_NULL_RTOL, s, vt)
        shorter = kit.transpose(vt)
        for c in range(k):  # small-loop(the wanted values, ascending)
            columns.append((p if smallest else k) - 1 - c)
    else:
        var e = sparse_unit_exponent(norm)
        var both = sparse_augmented(a, turned, e, who)
        var values = List[Float32]()
        var rows = List[Float32]()
        var status: LanczosStatus
        if solver == SVDS_LOBPCG:
            status = _largest_block[DEVICE](both.csr, k, ask.maxiter, _bound(ask.tol, k), ask.seed, values, rows)
        else:
            status = _largest_rows[DEVICE](both.csr, k, basis, ask.maxiter, _bound(ask.tol, k), LANCZOS_LA, ask.v0,
                                           ask.seed, values, rows)
        _ = both^  # read through its addresses above
        if not status.converged:
            raise _no_convergence(who, status)
        var z = kit.borrow(Int(rows.unsafe_ptr()), k, m + n)
        var first = m if tall else 0
        var half = kit.take_cols(z, first, first + p)
        var part = kit.transpose(half)
        var tau = 0
        var h = kit.geqrf(part, tau)
        var side = kit.orgqr(h, tau, k)
        var matrix = a.copy() if tall else turned.copy()
        product = List[Float32](unsafe_uninit_length=k * q)
        var side_rows = kit.transpose(side)
        var x = kit.addr(side_rows)
        var y = Int(product.unsafe_ptr())
        var sizes: List[Int] = [KW_WORDS, k * p, k * q]
        var none = KrylovCsr(0, 0, 0, 0, 0, 0)
        comptime if DEVICE:
            var ctx = process_ctx[TD_CTX_SLOT]()
            var ops = KrylovDeviceOps(ctx, matrix, none, sizes, 0)
            _block_product(ops, matrix, k, x, y)
            _ = ops^
        else:
            var ops = KrylovHostOps(matrix, none, sizes)
            _block_product(ops, matrix, k, x, y)
            _ = ops^
        _ = len(rows)  # read through its address by the kit above
        var thin_rows = kit.borrow(y, k, q)
        var thin = kit.transpose(thin_rows)
        longer = lin_svd_tall_run(kit, thin, False, _SVD_NULL_RTOL, s, vt)
        shorter = kit.mm(side, vt, tb=True)
        for c in range(k):  # small-loop(the wanted values, ascending)
            columns.append(k - 1 - c)
    var index = _index_row(kit, columns)
    var wanted = kit.take_cols_m(s, index, k)
    if not ask.vectors:
        _kit_words(kit, wanted, fields.alloc(1, [k]))
    else:
        longer = kit.take_cols_m(longer, index, k)
        shorter = kit.take_cols_m(shorter, index, k)
        var left = longer if tall else shorter
        var right = shorter if tall else longer
        var signs = kit.absmax_signs(left, True)
        var u = kit.ew(OP_MUL, left, signs)
        _kit_words(kit, u, fields.alloc(0, [m, k]))
        _kit_words(kit, wanted, fields.alloc(1, [k]))
        var signed = kit.ew(OP_MUL, right, signs)
        var vh = kit.transpose(signed)
        _kit_words(kit, vh, fields.alloc(2, [k, n]))
    _ = len(held)  # read through their addresses by the kit above
    _ = len(product)
