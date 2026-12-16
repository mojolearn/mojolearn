# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The three entries of the Apple `fast` GEMM that shared code names in every build. Each returns False where its
route is not compiled (every identical build: gemm/afn_apple_gate.mojo), and in the build that has the route it
calls the dispatch of the fast-only gemm/afn_apple_fast.mojo, imported inside that branch only. Moved unchanged
from gemm/afn_apple_fast.mojo so that no identical build reads that file: the callers keep their calls as they
were, at any nesting, and only their import line changes."""

from max.gpu.host import DeviceBuffer, DeviceContext

from gemm.afn_apple_gate import AFN_EPI_NONE, AFN_GEMM_BF16_MMA, AFN_GEMM_FAST_RAGGED_K, AFN_GEMM_KB


def afn_gemm_fp32_ragged_k_ptr_into(
    ctx: DeviceContext,
    c: MutPointer[Float32, MutAnyOrigin],
    a: MutPointer[Float32, MutAnyOrigin],
    b: MutPointer[Float32, MutAnyOrigin],
    m: Int,
    n: Int,
    k: Int,
    op: Int,
) raises -> Bool:
    """`C = op(A) . op(B)`, fp32, on the simdgroup kernel when `k` is not a
    whole number of `AFN_GEMM_KB` windows (AFN_GEMM_FAST_RAGGED_K). True when
    served; False (nothing enqueued) otherwise, and the caller keeps its own
    route. `a` may equal `b` (a Gram product reads it twice); `c` must not
    alias either. Asynchronous; every buffer is the caller's."""
    comptime if not AFN_GEMM_FAST_RAGGED_K:
        return False
    else:
        from gemm.afn_apple_fast import _afn_dispatch
        if k <= 0 or k % AFN_GEMM_KB == 0:
            return False
        if c == a or c == b:
            return False
        return _afn_dispatch[DType.float32, DType.float32, AFN_EPI_NONE](
            ctx, c, a, b, c, c, m, n, k, op
        )


def afn_gemm_bf16_into(
    ctx: DeviceContext,
    mut c: DeviceBuffer[DType.float32],
    mut a: DeviceBuffer[DType.float32],
    mut b: DeviceBuffer[DType.uint16],
    m: Int,
    n: Int,
    k: Int,
    op: Int,
) raises -> Bool:
    """`C = op(A) . op(B)`, float32 A and bf16 bits B, from the bits.
    True when served."""
    comptime if not AFN_GEMM_BF16_MMA:
        return False
    else:
        from gemm.afn_apple_fast import _afn_dispatch
        var cp = c.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        return _afn_dispatch[DType.float32, DType.uint16, AFN_EPI_NONE](
            ctx, cp, a.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), b.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), cp, cp, m, n, k, op
        )


def afn_gemm_bf16_bits_into(
    ctx: DeviceContext,
    mut c: DeviceBuffer[DType.float32],
    mut a: DeviceBuffer[DType.uint16],
    mut b: DeviceBuffer[DType.uint16],
    m: Int,
    n: Int,
    k: Int,
    op: Int,
) raises -> Bool:
    """`C = op(A) . op(B)`, both operands bf16 bits, from the bits
    (the board's gemm-bf16 call). True when served."""
    comptime if not AFN_GEMM_BF16_MMA:
        return False
    else:
        from gemm.afn_apple_fast import _afn_dispatch
        var cp = c.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        return _afn_dispatch[DType.uint16, DType.uint16, AFN_EPI_NONE](
            ctx, cp, a.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), b.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), cp, cp, m, n, k, op
        )
