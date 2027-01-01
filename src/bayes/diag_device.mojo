# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The convergence diagnostics on the device (lane cov-nf-c-gpu-bayesbe, 2026-12-01, the GPU-gap round): the device
column of `rhat`, `ess`, `mcse`, `summary` and `MCMC.summary`. The arithmetic is bayes/diagnostics.mojo
`diag_series`, the body the host loop runs, so the two columns write the same words.

THE BATCH IS THE PARAMETERS: one thread per parameter, each over its own workspace span (`diag_stride(m, n)` words
of one device buffer). ONE upload of the (m, n, k) draws as float64 words (none for draws that lie on the device), one launch per block of parameters (the
block keeps the workspace under `_DIAG_WS_WORDS`; the blocks reuse one workspace in stream order), ONE download of
the answers. No host step between the upload and the download: the host's only loop is the driver loop over the
parameter blocks.

Module state: the diagnostics' DeviceContext slot (core/science_ctx_slots.mojo BAYES_DIAG_CTX_SLOT, the session's context).
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer
from core.fold_x_device import fold_x_fill, fold_x_here, fold_x_view
from core.lent_operand import LENT_RECAST, words_up
from core.neural_context import process_ctx
from core.science_ctx_slots import BAYES_DIAG_CTX_SLOT
from core.session_queue import on_session_queue
from core.transfer import transfer_upload_ptr
from bayes.common import U64P
from bayes.diagnostics import diag_series, diag_stride, is_mcse_quantile, DIAG_MCSE, MCSE_QUANTILE, SUM_COUNT
from bayes.device import BAYES_TPB

#: the largest workspace one launch block may hold: 2^27 words (1 GiB); a block holds at least one parameter
comptime _DIAG_WS_WORDS = 134217728


def k_diag(src: U64P, ws: U64P, dst: U64P, which: Int32, method: Int32, relative: Int32, q_low: UInt64,
           q_high: UInt64, m: Int32, n: Int32, k: Int32, j0: Int32, count: Int32):
    """One thread per parameter j0 + t of the block (t < count), its workspace at ws + t stride."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(count):
        return
    var mm = Int(m)
    var nn = Int(n)
    diag_series(src, mm, nn, Int(k), Int(j0) + t, ws.unsafe_offset(t * diag_stride(mm, nn)), Int(which), Int(method),
                relative != Int32(0), q_low, q_high, dst)


def k_mcse_quantile(src: U64P, ws: U64P, dst: U64P, q: UInt64, m: Int32, n: Int32, k: Int32, j0: Int32, count: Int32):
    """`k_diag` for the quantile's standard error alone: the one diagnostic that reads the beta quantile."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(count):
        return
    var mm = Int(m)
    var nn = Int(n)
    diag_series[True](src, mm, nn, Int(k), Int(j0) + t, ws.unsafe_offset(t * diag_stride(mm, nn)), DIAG_MCSE,
                      MCSE_QUANTILE, False, q, q, dst)


def diag_run_device(which: Int, method: Int, relative: Bool, q_low: UInt64, q_high: UInt64, addr: Int, m: Int, n: Int,
                    k: Int, dst: Int, lent: Int = 0) raises:
    """The device column of `diagnostics.diag_run`: the same arguments, the same answers at `dst`. `lent` (lane w923;
    core/lent_operand.mojo's lent word of operand 0, 0: `addr` is a host address): the draws are read where they lie on
    the device, widened there by one launch where they are float32. A negative `addr` (lane w1395) is the word of a hand-off
    slot of float32 draws (core/fold_x_word.mojo), an MCMC state's own: read there and widened the same way."""
    comptime assert on_session_queue(BAYES_DIAG_CTX_SLOT), "core/session_queue.mojo lists the slots of core/science_ctx_slots.mojo"
    var ctx = process_ctx[BAYES_DIAG_CTX_SLOT]()
    var total = m * n * k
    var width = SUM_COUNT if which < 0 else 1
    var src: DeviceBuffer[DType.uint64]
    var held = List[DeviceBuffer[DType.float32]]()  # (the slot's words, to the wait below)
    if addr < 0:
        if fold_x_here(ctx, addr):
            held.append(fold_x_view(addr, total))
        else:
            held.append(ctx.enqueue_create_buffer[DType.float32](total))
            fold_x_fill(ctx, held[0], addr, total)
        src = words_up[DType.uint64](ctx, Int(held[0].unsafe_ptr()), total, 1 | (1 << LENT_RECAST), 0)
    elif lent != 0:
        src = words_up[DType.uint64](ctx, addr, total, lent, 0)
    else:
        src = transfer_upload_ptr[DType.uint64](
            ctx, MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=addr), total, max(total, 1),
        )
    var res = ctx.enqueue_create_buffer[DType.uint64](max(k * width, 1))
    var stride = diag_stride(m, n)
    var block = _DIAG_WS_WORDS // stride
    if block < 1:
        block = 1
    if block > k:
        block = k
    var ws = ctx.enqueue_create_buffer[DType.uint64](max(block * stride, 1))
    var j0 = 0
    while j0 < k:  # driver-loop: over blocks of parameters (the workspace budget), one launch each
        var count = min(block, k - j0)
        if is_mcse_quantile(which, method):
            ctx.enqueue_function[k_mcse_quantile](
                src.unsafe_ptr(), ws.unsafe_ptr(), res.unsafe_ptr(), q_low, Int32(m), Int32(n), Int32(k), Int32(j0),
                Int32(count), grid_dim=((count + BAYES_TPB - 1) // BAYES_TPB, 1, 1), block_dim=(BAYES_TPB, 1, 1),
            )
        else:
            ctx.enqueue_function[k_diag](
                src.unsafe_ptr(), ws.unsafe_ptr(), res.unsafe_ptr(), Int32(which), Int32(method),
                Int32(1) if relative else Int32(0), q_low, q_high, Int32(m), Int32(n), Int32(k), Int32(j0),
                Int32(count), grid_dim=((count + BAYES_TPB - 1) // BAYES_TPB, 1, 1), block_dim=(BAYES_TPB, 1, 1),
            )
        j0 += count
    var view = res.create_sub_buffer[DType.uint64](0, k * width)
    ctx.enqueue_copy(dst_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=dst), src_buf=view)
    ctx.synchronize()
    # every buffer a queued launch read stays named until the download above waited
    _ = view^
    _ = len(held)
    _ = src^
    _ = res^
    _ = ws^
