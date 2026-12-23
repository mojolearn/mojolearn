# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The device column of LOBPCG (spectral/lobpcg.mojo `LobpcgOps`): every vector stays on the device for the whole solve;
one launch an element step, one a matrix-vector product (the Lanczos' kernels, in its order), the matrix products and the
dense eigensolver its own entries. Read back once an iteration: the two small Gram matrices, for the stopping test.

LIFETIMES: the buffers are the struct's, so every address and view a queued launch reads outlives it; the caller drains
the queue before it lets the struct go (`lobpcg_eigenpairs_device` does)."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.device_zero import enqueue_fill
from gemm.checks.gemm_identical import identical_gemm_workspace_max_floats
from spectral.checks.device_io import download_f32
from spectral.impl.sparse.linalg.detail.laplacian import DeviceCoo
from spectral.impl.sparse.solver.detail.lanczos import (
    ID_SPMV_ROWS, ID_SPMV_TPB, LANCZOS_TPB, copy_kernel, id_spmv_lanes_kernel, spmv_kernel, _grid, _lz_gemm_into,
)
from spectral.impl.sparse.solver.lanczos_types import LanczosStatus
from spectral.lobpcg import (
    LobpcgOps, LobPtr, lobpcg_cell, lobpcg_largest, LOB_S, LOB_AS, LOB_S_NEXT, LOB_AS_NEXT, LOB_G, LOB_H, LOB_W, LOB_D,
    LOB_BUFFERS,
)
from spectral.spmv_order import IDN_SPMV_LANES
from x_decomp.device import DevExec

comptime _I32 = MutPointer[Int32, MutAnyOrigin]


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
    var q: Int
    var indptr: Int
    var cols: Int
    var vals: Int
    var f: List[DeviceBuffer[DType.float32]]
    var ws: DeviceBuffer[DType.float32]

    def __init__(out self, ctx: DeviceContext, mut A: DeviceCoo, k: Int) raises:
        var m = k + 1
        var q = 3 * m
        var n = A.n
        self.ctx = ctx.copy()
        self.n = n
        self.q = q
        self.indptr = Int(A.indptr.unsafe_ptr())
        self.cols = Int(A.cols.unsafe_ptr())
        self.vals = Int(A.vals.unsafe_ptr())
        self.f = List[DeviceBuffer[DType.float32]]()
        for b in range(LOB_BUFFERS):  # driver-loop: over the solve's buffers
            # LOB_D: one word; `lobpcg_eigenpairs_device` replaces it for a solve that starts from the null vector
            var words = q * n if b <= LOB_AS_NEXT else (q if b == LOB_W else (1 if b == LOB_D else q * q))
            var one = ctx.enqueue_create_buffer[DType.float32](words)
            if b == LOB_S or b == LOB_AS or b == LOB_H:
                enqueue_fill(ctx, one, Float32(0))
            self.f.append(one^)
        var floats = max(identical_gemm_workspace_max_floats(q, q, n), identical_gemm_workspace_max_floats(q, q, q))
        self.ws = ctx.enqueue_create_buffer[DType.float32](max(floats, identical_gemm_workspace_max_floats(m, n, q)))

    def product(mut self, dst: Int, dst_row: Int, a: Int, b: Int, m: Int, n: Int, k: Int, op: Int) raises:
        # views of the struct's buffers: the entry takes its three operands mutably, and a and b may be one buffer
        var dv = self.f[dst].create_sub_buffer[DType.float32](dst_row * n, m * n)
        var av = self.f[a].create_sub_buffer[DType.float32](0, m * k)
        var bv = self.f[b].create_sub_buffer[DType.float32](0, k * n)
        _lz_gemm_into(self.ctx, dv, av, bv, self.ws, m, n, k, op)

    def apply(mut self, row: Int, count: Int) raises:
        var n = self.n
        var offsets = _I32(unsafe_from_address=self.indptr)
        var cols = _I32(unsafe_from_address=self.cols)
        var vals = LobPtr(unsafe_from_address=self.vals)
        for v in range(row, row + count):  # driver-loop: over the block's vectors, one launch each
            var y = LobPtr(unsafe_from_address=Int(self.f[LOB_AS].unsafe_ptr()) + 4 * v * n)
            var x = LobPtr(unsafe_from_address=Int(self.f[LOB_S].unsafe_ptr()) + 4 * v * n)
            comptime if IDN_SPMV_LANES:
                self.ctx.enqueue_function[id_spmv_lanes_kernel](
                    y, offsets, cols, vals, x, Int32(n), grid_dim=(_grid(n, ID_SPMV_ROWS), 1, 1),
                    block_dim=(ID_SPMV_TPB, 1, 1),
                )
            else:
                self.ctx.enqueue_function[spmv_kernel](
                    y, offsets, cols, vals, x, Int32(n), grid_dim=(_grid(n, LANCZOS_TPB), 1, 1),
                    block_dim=(LANCZOS_TPB, 1, 1),
                )

    def eigh(mut self, a: Int, w: Int, v: Int, q: Int) raises:
        var av = self.f[a].create_sub_buffer[DType.float32](0, q * q)
        var wv = self.f[w].create_sub_buffer[DType.float32](0, q)
        var vv = self.f[v].create_sub_buffer[DType.float32](0, q * q)
        DevExec.eigh_into(self.ctx, av, wv, vv, q)

    def cells[CELL: Int](mut self, dst: Int, dst_at: Int, count: Int, a: Int, a_at: Int, b: Int, b_at: Int, c: Int,
                         c_at: Int, q: Int, m: Int, n: Int, seed: UInt64) raises:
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

    def small(mut self, q: Int) raises -> List[Float32]:
        var host = self.ctx.enqueue_create_host_buffer[DType.float32](2 * q * q)
        var at = Int(host.unsafe_ptr())
        self.ctx.enqueue_copy(dst_ptr=LobPtr(unsafe_from_address=at), src_buf=self.f[LOB_G])
        self.ctx.enqueue_copy(dst_ptr=LobPtr(unsafe_from_address=at + 4 * q * q), src_buf=self.f[LOB_H])
        self.ctx.synchronize()
        var words = List[Float32](capacity=2 * q * q)
        for i in range(2 * q * q):  # small-loop(the two small matrices)
            words.append(host.unsafe_ptr().unsafe_load(i))
        _ = host^
        return words^

    def values(mut self, q: Int) raises -> List[Float32]:
        return download_f32(self.ctx, self.f[LOB_W], q)


def lobpcg_eigenpairs_device(
    ctx: DeviceContext, mut A: DeviceCoo, k: Int, tolerance: Float32, seed: UInt64, null_start: Bool, diag: Int,
    mut eigenvalues: List[Float32], mut vectors: DeviceBuffer[DType.float32],
) raises -> LanczosStatus:
    """The k largest eigenpairs of the operator `A` (n >= 5 k + 1), ascending: `vectors` (k x n floats, the caller's)
    receives them, one a row, as the Lanczos leaves its Ritz vectors. `diag` the device address of D^(1/2) 1, read when
    `null_start`. The queue is drained before it returns."""
    var ops = LobpcgDeviceOps(ctx, A, k)
    var n = A.n
    if null_start:
        # the start's last row is read from LOB_D
        ops.f[LOB_D] = ctx.enqueue_create_buffer[DType.float32](n)
        ctx.enqueue_function[copy_kernel](
            ops.f[LOB_D].unsafe_ptr(), LobPtr(unsafe_from_address=diag), Int32(n),
            grid_dim=(_grid(n, LANCZOS_TPB), 1, 1), block_dim=(LANCZOS_TPB, 1, 1),
        )
    var status = lobpcg_largest(ops, n, k, tolerance, seed, null_start, eigenvalues)
    ctx.enqueue_function[copy_kernel](
        vectors.unsafe_ptr(), LobPtr(unsafe_from_address=Int(ops.f[LOB_S].unsafe_ptr()) + 4 * (2 * k + 3) * n),
        Int32(k * n), grid_dim=(_grid(k * n, LANCZOS_TPB), 1, 1), block_dim=(LANCZOS_TPB, 1, 1),
    )
    ctx.synchronize()
    _ = ops^  # its buffers, read by the launches above
    return status^
