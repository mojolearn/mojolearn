# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The device column of LOBPCG (spectral/lobpcg.mojo `LobpcgOps`): every vector stays on the device for the whole solve;
one launch an element step, one a matrix-vector product (the Lanczos' kernels, in its order), the matrix products and the
dense eigensolver its own entries.

HOST READS. One small read an iteration (`stop`: 2 q words, q = 3 (k + 1)), at one wait, for the stopping test. The two
small eigensolves of an iteration are only enqueued up to XD_EIGH_ONE_BLOCK_N (k <= 9) and their status words land at
that same wait; above it `DevExec.eigh_into` waits for its own convergence test. (The pooled Lanczos restart waits three
times: its Ritz solve, its alpha and beta words, its residual.)

LIFETIMES. The struct owns every buffer, view, status word and staging buffer its launches read, and a handle on each of
the operator's three buffers. An operand handed to an entry is a counted handle on one of those, never a view made for
the call, so nothing a queued launch reads is let go before the caller's last wait (`lobpcg_eigenpairs_device`)."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from core.device_zero import enqueue_fill
from gemm.checks.gemm_identical import identical_gemm_workspace_max_floats
from multigrid.seam_laplacian_cycle import seam_laplacian_cycle
from operators.device import OperatorDevice
from operators.steps import OperatorPlan
from operators.words import OperatorView
from spectral.checks.device_io import download_f32, download_i32
from spectral.impl.sparse.linalg.detail.laplacian import DeviceCoo
from spectral.impl.sparse.solver.detail.lanczos import LANCZOS_TPB, copy_kernel, _grid, _lz_gemm_into
from spectral.spmv_kernels import ID_SPMV_ROWS, ID_SPMV_TPB, id_spmv_lanes_kernel, spmv_kernel
from spectral.impl.sparse.solver.lanczos_types import LanczosStatus
from spectral.lobpcg import (
    LobpcgOps, LobPtr, lobpcg_cell, lobpcg_largest, LOB_S, LOB_AS, LOB_S_NEXT, LOB_AS_NEXT, LOB_W, LOB_D,
    LOB_R, LOB_BUFFERS, LOB_E, LOBPCG_MAX_ITERATIONS,
)
from spectral.spmv_order import IDN_SPMV_LANES
from x_decomp.device import DevExec, EighBatch, EighTail, XD_EIGH_ONE_BLOCK_N


def lobpcg_cell_kernel[CELL: Int](dst: LobPtr, a: LobPtr, b: LobPtr, c: LobPtr, count: Int64, q: Int32, m: Int32,
                                  n: Int32, seed: UInt64):
    """dst[i] = lobpcg_cell[CELL](..., i, ...): one thread an element."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(count):
        return
    dst.unsafe_store(i, lobpcg_cell[CELL](a, b, c, i, Int(q), Int(m), Int(n), seed))


struct LobpcgDeviceOps(LobpcgOps):
    var ctx: DeviceContext
    var n: Int
    # the operator's CSR (handles on the caller's buffers)
    var indptr: DeviceBuffer[DType.int32]
    var cols: DeviceBuffer[DType.int32]
    var vals: DeviceBuffer[DType.float32]
    var f: List[DeviceBuffer[DType.float32]]
    #: the X rows (row 2 m on) of the current S and of the next one: `advance` swaps them with the buffers they view
    var x_rows: List[DeviceBuffer[DType.float32]]
    var ws: DeviceBuffer[DType.float32]
    var staged: HostBuffer[DType.float32]  # `stop`'s words
    # the enqueued eigensolves since the last wait: their status words with the gate and scratch their launches read, and
    # the staging word each status is copied to
    var eigh_queued: List[EighBatch]
    var eigh_staged: List[HostBuffer[DType.int32]]
    # what the last `eigh_into`'s queued tail reads (its next solve waits before it returns, so one is enough)
    var eigh_tail: Optional[EighTail]
    var cycle: List[OperatorDevice]  # the preconditioner: one, or none

    def __init__(out self, ctx: DeviceContext, mut A: DeviceCoo, k: Int, diag: DeviceBuffer[DType.float32]) raises:
        """`diag`: D^(1/2) 1 of the normalized Laplacian (LOB_D; unread for the plain one)."""
        var m = k + 1
        var q = 3 * m
        var n = A.n
        var made = List[DeviceBuffer[DType.float32]]()
        for b in range(LOB_BUFFERS):  # driver-loop: over the solve's buffers
            if b == LOB_D:
                made.append(diag.copy())
                continue
            var words = q * n if b <= LOB_AS_NEXT else (q if b == LOB_W else (2 * q if b == LOB_R else q * q))
            var one = ctx.enqueue_create_buffer[DType.float32](words)
            if b == LOB_S or b == LOB_AS:
                enqueue_fill(ctx, one, Float32(0))
            made.append(one^)
        var rows = List[DeviceBuffer[DType.float32]]()
        rows.append(made[LOB_S].create_sub_buffer[DType.float32](2 * m * n, m * n))
        rows.append(made[LOB_S_NEXT].create_sub_buffer[DType.float32](2 * m * n, m * n))
        var stages = List[HostBuffer[DType.int32]]()
        for _ in range(2):  # small-loop(the two eigensolves of one iteration)
            stages.append(ctx.enqueue_create_host_buffer[DType.int32](1))
        var floats = max(identical_gemm_workspace_max_floats(q, q, n), identical_gemm_workspace_max_floats(q, q, q))
        self.ctx = ctx.copy()
        self.n = n
        self.indptr = A.indptr.copy()
        self.cols = A.cols.copy()
        self.vals = A.vals.copy()
        self.f = made^
        self.x_rows = rows^
        self.ws = ctx.enqueue_create_buffer[DType.float32](max(floats, identical_gemm_workspace_max_floats(m, n, q)))
        self.staged = ctx.enqueue_create_host_buffer[DType.float32](2 * q)
        self.eigh_queued = List[EighBatch]()
        self.eigh_staged = stages^
        self.eigh_tail = None
        self.cycle = List[OperatorDevice]()

    def take_cycle(mut self, words: List[UInt32], m: Int) raises:
        """The operator `words` as the preconditioner of a block of m vectors (before the solve). Waits: the words may go."""
        var view = OperatorView(Int(words.unsafe_ptr()), len(words))
        self.cycle.append(OperatorDevice(self.ctx, OperatorPlan(view, False, m, String("lobpcg"))))
        self.f.append(self.ctx.enqueue_create_buffer[DType.float32](m * self.n))  # LOB_E
        self.f[LOB_R] = self.ctx.enqueue_create_buffer[DType.float32](7 * m)  # 2 q + m
        self.staged = self.ctx.enqueue_create_host_buffer[DType.float32](7 * m)
        var floats = max(identical_gemm_workspace_max_floats(m, m, self.n), identical_gemm_workspace_max_floats(m, self.n, m))
        if floats > len(self.ws):
            self.ws = self.ctx.enqueue_create_buffer[DType.float32](floats)

    def precondition(mut self, m: Int) raises:
        var residuals = LobPtr(unsafe_from_address=Int(self.f[LOB_E].unsafe_ptr()))
        var directions = LobPtr(unsafe_from_address=Int(self.f[LOB_S_NEXT].unsafe_ptr()))
        self.cycle[0].apply(m, residuals, directions)

    def product_x(mut self, dst: Int, a: Int, m: Int, n: Int, k: Int, op: Int) raises:
        var dv = self.f[dst].copy()
        var av = self.f[a].copy()
        var xv = self.x_rows[0].copy()
        _lz_gemm_into(self.ctx, dv, av, xv, self.ws, m, n, k, op)

    def product(mut self, dst: Int, dst_row: Int, a: Int, b: Int, m: Int, n: Int, k: Int, op: Int) raises:
        # counted handles (the entry takes its three operands mutably, and a and b may be one buffer); a row past 0 is
        # the X rows of the next S (`LobpcgOps.product`)
        var dv = self.x_rows[1].copy() if dst_row > 0 else self.f[dst].copy()
        var av = self.f[a].copy()
        var bv = self.f[b].copy()
        _lz_gemm_into(self.ctx, dv, av, bv, self.ws, m, n, k, op)

    def apply(mut self, row: Int, count: Int) raises:
        var n = self.n
        for v in range(row, row + count):  # driver-loop: over the block's vectors, one launch each
            var y = LobPtr(unsafe_from_address=Int(self.f[LOB_AS].unsafe_ptr()) + 4 * v * n)
            var x = LobPtr(unsafe_from_address=Int(self.f[LOB_S].unsafe_ptr()) + 4 * v * n)
            comptime if IDN_SPMV_LANES:
                self.ctx.enqueue_function[id_spmv_lanes_kernel](
                    y, self.indptr.unsafe_ptr(), self.cols.unsafe_ptr(), self.vals.unsafe_ptr(), x, Int32(n),
                    grid_dim=(_grid(n, ID_SPMV_ROWS), 1, 1), block_dim=(ID_SPMV_TPB, 1, 1),
                )
            else:
                self.ctx.enqueue_function[spmv_kernel](
                    y, self.indptr.unsafe_ptr(), self.cols.unsafe_ptr(), self.vals.unsafe_ptr(), x, Int32(n),
                    grid_dim=(_grid(n, LANCZOS_TPB), 1, 1), block_dim=(LANCZOS_TPB, 1, 1),
                )

    def eigh(mut self, a: Int, w: Int, v: Int, q: Int) raises:
        var av = self.f[a].copy()
        var wv = self.f[w].copy()
        var vv = self.f[v].copy()
        if q > XD_EIGH_ONE_BLOCK_N or DevExec.eigh_td_tried(q):
            self.eigh_tail = DevExec.eigh_into(self.ctx, av, wv, vv, q)
            return
        # `eigh_into`'s own route at this size without its wait (as x_decomp/kit_device.mojo `eigh_deferred`): the
        # status word lands at `stop`'s wait, before any host decision reads a value computed from the solve
        var solve = DevExec._eigh_batch_enq(self.ctx, av, 1, q, wv, vv)
        self.ctx.enqueue_copy(dst_buf=self.eigh_staged[len(self.eigh_queued)], src_buf=solve.status)
        self.eigh_queued.append(solve^)

    def cells[CELL: Int](mut self, dst: Int, dst_at: Int, count: Int, a: Int, a_at: Int, b: Int, b_at: Int, c: Int,
                         c_at: Int, q: Int, m: Int, n: Int, seed: UInt64) raises:
        # recast: the three operands may be one buffer, which a launch refuses as aliased mutable arguments
        var pd = LobPtr(unsafe_from_address=Int(self.f[dst].unsafe_ptr()) + 4 * dst_at)
        var pa = LobPtr(unsafe_from_address=Int(self.f[a].unsafe_ptr()) + 4 * a_at)
        var pb = LobPtr(unsafe_from_address=Int(self.f[b].unsafe_ptr()) + 4 * b_at)
        var pc = LobPtr(unsafe_from_address=Int(self.f[c].unsafe_ptr()) + 4 * c_at)
        self.ctx.enqueue_function[lobpcg_cell_kernel[CELL]](
            pd, pa, pb, pc, Int64(count), Int32(q), Int32(m), Int32(n), seed,
            grid_dim=(_grid(count, LANCZOS_TPB), 1, 1), block_dim=(LANCZOS_TPB, 1, 1),
        )

    def advance(mut self) raises:
        # the next buffers take the current ones' places (handles swapped, nothing copied)
        self.f.swap_elements(LOB_S, LOB_S_NEXT)
        self.f.swap_elements(LOB_AS, LOB_AS_NEXT)
        self.x_rows.swap_elements(0, 1)

    def stop(mut self, mut words: List[Float32]) raises:
        self.ctx.enqueue_copy(dst_buf=self.staged, src_buf=self.f[LOB_R])
        self.ctx.synchronize()
        var solves = len(self.eigh_queued)
        self.eigh_queued.clear()  # past the wait
        for i in range(solves):  # small-loop(the enqueued eigensolves: at most two)
            DevExec.eigh_status_check(self.eigh_staged[i], len(self.f[LOB_W]))
        for i in range(len(words)):  # small-loop(the stopping test's words)
            words[i] = self.staged.unsafe_ptr().unsafe_load(i)

    def values(mut self, q: Int) raises -> List[Float32]:
        return download_f32(self.ctx, self.f[LOB_W], q)


def lobpcg_eigenpairs_device(
    ctx: DeviceContext, mut A: DeviceCoo, k: Int, tolerance: Float32, seed: UInt64, null_start: Bool,
    diag: DeviceBuffer[DType.float32], mut eigenvalues: List[Float32], mut vectors: DeviceBuffer[DType.float32],
    max_iterations: Int = LOBPCG_MAX_ITERATIONS, multigrid: Bool = False, truncated_svd: Bool = False,
) raises -> LanczosStatus:
    """The k largest eigenpairs of the operator `A` (n >= 5 k + 1), ascending: `vectors` (k x n floats, the caller's)
    receives them, one a row, as the Lanczos leaves its Ritz vectors. `diag` holds D^(1/2) 1, read when `null_start`.
    `multigrid`: with a multigrid cycle of the Laplacian as the preconditioner (eigen_solver='amg'), A a negated Laplacian that
    takes `diag`, or without `null_start` a vector of ones, to 0. `truncated_svd`: the block warmed by a truncated SVD
    (spectral/lobpcg.mojo `LOBPCG_SVD_PASSES`), A the negated normalized Laplacian. The queue is drained before it returns."""
    var ops = LobpcgDeviceOps(ctx, A, k, diag)
    var n = A.n
    var status: LanczosStatus
    if multigrid:
        # (the setup is another unit's, on a queue of its own: the matrix crosses the host once, and no work is done on it here)
        var offsets = download_i32(ctx, A.indptr, n + 1)
        var columns = download_i32(ctx, A.cols, A.nnz)
        var values = download_f32(ctx, A.vals, A.nnz)
        var near = download_f32(ctx, diag, n) if null_start else List[Float32]()
        ops.take_cycle(seam_laplacian_cycle(n, A.nnz, Int(offsets.unsafe_ptr()), Int(columns.unsafe_ptr()), Int(values.unsafe_ptr()),
                                            Int(near.unsafe_ptr()) if null_start else 0), k + 1)
        _ = len(offsets)  # read through their addresses above
        _ = len(columns)
        _ = len(values)
        _ = len(near)
        status = lobpcg_largest[LobpcgDeviceOps, True](ops, n, k, tolerance, seed, null_start, eigenvalues, max_iterations)
    elif truncated_svd:
        status = lobpcg_largest[LobpcgDeviceOps, False, True](ops, n, k, tolerance, seed, null_start, eigenvalues, max_iterations)
    else:
        status = lobpcg_largest(ops, n, k, tolerance, seed, null_start, eigenvalues, max_iterations)
    # the wanted vectors are the X rows past the guard
    ctx.enqueue_function[copy_kernel](
        vectors.unsafe_ptr(), ops.x_rows[0].unsafe_ptr().unsafe_offset(n), Int32(k * n),
        grid_dim=(_grid(k * n, LANCZOS_TPB), 1, 1), block_dim=(LANCZOS_TPB, 1, 1),
    )
    ctx.synchronize()
    _ = ops^  # its buffers, read by the launches above
    return status^
