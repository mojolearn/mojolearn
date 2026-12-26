# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""float64 matmul in a `fast` library on NVIDIA and AMD (lane fast-kernels2,
2026-12-07): `C[m x n] = op(A) . op(B)` over float64 operands, float64
accumulation, the product float64 (the entry casts nothing). The three ops of
the float32 profile (gemm/contract.mojo): OP_NN (A m x k, B k x n), OP_NT
(B stored n x k), OP_TN (A stored k x m); row-major throughout.

A shared-memory tiled kernel: a F64_TILE x F64_TILE block of threads owns
that tile of C, walks K in F64_TILE steps, staging one tile of op(A) and one
of op(B) in shared memory, each thread folding its cell over the tile in
ascending k. A `fast` kernel (no pinned order is claimed; float64 FMA as the
backend emits it). Apple GPUs have no float64 (Metal), so this is compiled
only where gemm/linalg_fn_entry.mojo `LINALG_FN_F64_OPEN` holds (a fast
library on NVIDIA / AMD); an identical library and Apple keep the float32
profile's dtype refusal unchanged."""

from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.memory import stack_allocation

from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.neural_context import process_ctx
from core.session_queue import XDECOMP_CTX_SLOT
from gemm.contract import OP_NT, OP_TN

comptime F64_TILE = 16
#: the linear algebra's one context (gemm/linalg_native.mojo `_DEVCTX_SLOT`)
comptime _F64_CTX = XDECOMP_CTX_SLOT
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


def gemm_f64_kernel(
    c: MutPointer[Float64, MutAnyOrigin],
    a: MutPointer[Float64, MutAnyOrigin],
    b: MutPointer[Float64, MutAnyOrigin],
    m_in: Int32,
    n_in: Int32,
    k_in: Int32,
    op_in: Int32,
):
    """One F64_TILE x F64_TILE block per tile of C (module docstring)."""
    var m = Int(m_in)
    var n = Int(n_in)
    var k = Int(k_in)
    var op = Int(op_in)
    var tx = Int(thread_idx.x)
    var ty = Int(thread_idx.y)
    var row = Int(block_idx.y) * F64_TILE + ty
    var col = Int(block_idx.x) * F64_TILE + tx
    var sa = stack_allocation[
        F64_TILE * F64_TILE, Scalar[DType.float64], address_space = AddressSpace.SHARED
    ]()
    var sb = stack_allocation[
        F64_TILE * F64_TILE, Scalar[DType.float64], address_space = AddressSpace.SHARED
    ]()
    var acc = Float64(0.0)
    var t0 = 0
    while t0 < k:  # over the K tiles (every thread takes every step: the barriers are uniform)
        var ka = t0 + tx
        var va = Float64(0.0)
        if row < m and ka < k:
            if op == OP_TN:
                va = a.unsafe_load(ka * m + row)
            else:
                va = a.unsafe_load(row * k + ka)
        sa.unsafe_store(ty * F64_TILE + tx, va)
        var kb = t0 + ty
        var vb = Float64(0.0)
        if col < n and kb < k:
            if op == OP_NT:
                vb = b.unsafe_load(col * k + kb)
            else:
                vb = b.unsafe_load(kb * n + col)
        sb.unsafe_store(ty * F64_TILE + tx, vb)
        barrier()
        for i in range(F64_TILE):
            acc += sa.unsafe_load(ty * F64_TILE + i) * sb.unsafe_load(i * F64_TILE + tx)
        barrier()
        t0 += F64_TILE
    if row < m and col < n:
        c.unsafe_store(row * n + col, acc)


def gemm_f64_host(c_addr: Int, a_addr: Int, b_addr: Int, m: Int, n: Int, k: Int, op: Int) raises:
    """`op(A) . op(B)` of host float64 arrays into the host float64 `c` (m x n): the operands up, one launch, the
    product down, on the fast linalg context."""
    comptime if TARGET_HAS_APPLE_GPU:
        raise Error("float64 GEMM requires a GPU with native float64 support")
    else:
        var ctx = process_ctx[_F64_CTX]()
        var da = ctx.enqueue_create_buffer[DType.float64](m * k)
        var db = ctx.enqueue_create_buffer[DType.float64](k * n)
        var dc = ctx.enqueue_create_buffer[DType.float64](m * n)
        ctx.enqueue_copy(dst_buf=da, src_ptr=_F64P(unsafe_from_address=a_addr))
        ctx.enqueue_copy(dst_buf=db, src_ptr=_F64P(unsafe_from_address=b_addr))
        ctx.enqueue_function[gemm_f64_kernel](
            dc.unsafe_ptr(), da.unsafe_ptr(), db.unsafe_ptr(), Int32(m), Int32(n), Int32(k), Int32(op),
            grid_dim=((n + F64_TILE - 1) // F64_TILE, (m + F64_TILE - 1) // F64_TILE, 1),
            block_dim=(F64_TILE, F64_TILE, 1),
        )
        ctx.enqueue_copy(dst_ptr=_F64P(unsafe_from_address=c_addr), src_buf=dc)
        ctx.synchronize()
        _ = da^
        _ = db^
        _ = dc^
