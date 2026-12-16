# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of a random-stream request on the device (lane nf-randstreams, 2026-12-01): the GPU binding
(bindings/_mojolearn_x_randstreams.mojo) reads the door's words with `RsRequest.read` and runs the request here. One
device buffer for the output, the fill (randstreams/fill.mojo, randstreams/qmc.mojo: the same unit bodies the host
column runs), one copy into the door's host buffer, one wait. Every launch is one thread per unit: no host step
inside the draw.

Module state: this binding's DeviceContext slot (`_RS_DEVCTX_SLOT`, one per tier), nothing else.
"""
from max.gpu.host import DeviceBuffer, DeviceContext
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.neural_context import process_ctx
from randstreams.fill import rs_fill_device, rs_fill_int_device, rs_permutation_device, RsF32P, RsI64P
from randstreams.qmc import qmc_fill_words_device, QmcF32P
from randstreams.run import RsRequest, RS_RUN_DRAW, RS_RUN_INT, RS_RUN_PERM, RS_RUN_QMC

#: This binding's process DeviceContext slot (one per tier, as every binding names its own).
comptime _RS_DEVCTX_SLOT = (
    "MojolearnRandstreamsContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    else "MojolearnRandstreamsContextFastV1"
)


def rs_run_device(address: Int, count: Int) raises:
    """RUN of a request on the device column."""
    var q = RsRequest.read(address, count)
    var ctx = process_ctx[_RS_DEVCTX_SLOT]()
    if q.op == RS_RUN_DRAW:
        var buf = ctx.enqueue_create_buffer[DType.float32](max(q.n, 1))
        var bp = RsF32P(unsafe_from_address=Int(buf.unsafe_ptr()))
        rs_fill_device(ctx, bp, q.n, q.rs(), q.first, q.kind, q.a, q.b)
        if q.n > 0:
            var view = buf.create_sub_buffer[DType.float32](0, q.n)
            ctx.enqueue_copy(dst_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=q.out), src_buf=view)
            ctx.synchronize()
            _ = view^
        _ = buf^
    elif q.op == RS_RUN_INT or q.op == RS_RUN_PERM:
        var buf = ctx.enqueue_create_buffer[DType.int64](max(q.n, 1))
        var bp = RsI64P(unsafe_from_address=Int(buf.unsafe_ptr()))
        if q.op == RS_RUN_INT:
            rs_fill_int_device(ctx, bp, q.n, q.rs(), q.first, q.low, q.width)
        else:
            rs_permutation_device(ctx, bp, q.n, q.rs())
        if q.n > 0:
            var view = buf.create_sub_buffer[DType.int64](0, q.n)
            ctx.enqueue_copy(dst_ptr=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=q.out), src_buf=view)
            ctx.synchronize()
            _ = view^
        _ = buf^
    elif q.op == RS_RUN_QMC:
        var count_out = q.n * q.d
        var buf = ctx.enqueue_create_buffer[DType.float32](max(count_out, 1))
        var bp = QmcF32P(unsafe_from_address=Int(buf.unsafe_ptr()))
        qmc_fill_words_device(ctx, q.kind, q.d, q.table, q.table_words, q.limit, q.first, q.n, bp)
        if count_out > 0:
            var view = buf.create_sub_buffer[DType.float32](0, count_out)
            ctx.enqueue_copy(dst_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=q.out), src_buf=view)
            ctx.synchronize()
            _ = view^
        _ = buf^
    else:
        raise Error("RuntimeError: unknown randstreams request " + String(q.op))
