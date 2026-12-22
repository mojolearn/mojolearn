# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The RUN half of the Apple fast BF16 doors (bindings/apple_fast_bf16_public_door.mojo): the compiled-candidate
refusal, and the three device sequences (upload, the narrow / widen kernel or the BF16 GEMM, download, wait) moved
here unchanged by lane typed-core-L1 (wave 6 FW-MISC). Addresses in, nothing Python: the door packs the operands into
host stores and allocates the output, keeps every host owner alive through the call (the copies enqueue
asynchronously), and releases the GIL around one of these calls. One process-lifetime device context per binding
(`process_ctx["MojolearnAppleFastBf16PublicContextV3"]`, the name the door used: the same context, compiled into the
same binding, bindings/_mojolearn_linalg.mojo)."""
from gemm.afn_apple_gate import AFN_GEMM_BF16_MMA
from gemm.afn_apple_entries import afn_gemm_bf16_bits_into, afn_gemm_bf16_into
from gemm.checks.gemm_lowbit import bf16_narrow, bf16_widen
from core.hostptr import f32_ptr, u16_ptr
from core.neural_context import process_ctx


def _require_candidate() raises:
    comptime if not AFN_GEMM_BF16_MMA:
        raise Error("Apple fast BF16 requires a fast Apple GPU binding; no identical fallback is used")


def afn_to_bf16_run(src_address: Int, dst_address: Int, count: Int) raises:
    """`linalg_fast.to_bf16`'s device work: `count` float32 words at `src_address` up, `bf16_narrow`, the uint16 bits
    down into `dst_address`, one wait. The caller keeps both host buffers alive through the call."""
    var ctx = process_ctx["MojolearnAppleFastBf16PublicContextV3"]()
    var src = ctx.enqueue_create_buffer[DType.float32](count)
    var dst = ctx.enqueue_create_buffer[DType.uint16](count)
    ctx.enqueue_copy(dst_buf=src, src_ptr=f32_ptr(src_address))
    bf16_narrow(ctx, dst, src, count)
    ctx.enqueue_copy(dst_ptr=u16_ptr(dst_address), src_buf=dst)
    ctx.synchronize()
    _ = src^
    _ = dst^


def afn_from_bf16_run(src_address: Int, dst_address: Int, count: Int) raises:
    """`linalg_fast.from_bf16`'s device work: `count` uint16 BF16 words up, `bf16_widen`, the float32 words down into
    `dst_address`, one wait. The caller keeps both host buffers alive through the call."""
    var ctx = process_ctx["MojolearnAppleFastBf16PublicContextV3"]()
    var src = ctx.enqueue_create_buffer[DType.uint16](count)
    var dst = ctx.enqueue_create_buffer[DType.float32](count)
    ctx.enqueue_copy(dst_buf=src, src_ptr=u16_ptr(src_address))
    bf16_widen(ctx, dst, src, count)
    ctx.enqueue_copy(dst_ptr=f32_ptr(dst_address), src_buf=dst)
    ctx.synchronize()
    _ = src^
    _ = dst^


def afn_matmul_bf16_run(a_address: Int, a_count: Int, a_bf16: Bool, b_address: Int, b_count: Int, dst_address: Int,
                        m: Int, n: Int, k: Int, op: Int) raises:
    """`linalg_fast.matmul_bf16`'s device work: B (uint16 BF16 bits) and A (BF16 bits or float32) up, the BF16
    simdgroup GEMM (`afn_gemm_bf16_bits_into` / `afn_gemm_bf16_into`, op NN / NT / TN), a wait, the m x n float32
    product down into `dst_address`, a wait. Refused, in the door's words, when the native route does not serve the
    operation. The caller keeps the packed operands and the output alive through the call."""
    var ctx = process_ctx["MojolearnAppleFastBf16PublicContextV3"]()
    var db = ctx.enqueue_create_buffer[DType.uint16](b_count)
    var dc = ctx.enqueue_create_buffer[DType.float32](m * n)
    ctx.enqueue_copy(dst_buf=db, src_ptr=u16_ptr(b_address))
    var served = False
    if a_bf16:
        var da = ctx.enqueue_create_buffer[DType.uint16](a_count)
        ctx.enqueue_copy(dst_buf=da, src_ptr=u16_ptr(a_address))
        served = afn_gemm_bf16_bits_into(ctx, dc, da, db, m, n, k, op)
        ctx.synchronize()
        _ = da^  # past the drain: the product only queues (lane w697b)
    else:
        var da = ctx.enqueue_create_buffer[DType.float32](a_count)
        ctx.enqueue_copy(dst_buf=da, src_ptr=f32_ptr(a_address))
        served = afn_gemm_bf16_into(ctx, dc, da, db, m, n, k, op)
        ctx.synchronize()
        _ = da^  # past the drain: the product only queues (lane w697b)
    if not served:
        raise Error("fast matmul_bf16: native Apple BF16 route refused the operation")
    ctx.enqueue_copy(dst_ptr=f32_ptr(dst_address), src_buf=dc)
    ctx.synchronize()
    _ = db^
    _ = dc^
