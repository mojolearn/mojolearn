# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SAGEConv's LSTM aggregation on a GPU (lane w1088; the bodies and the buffers: x_cnn/sage_lstm.mojo): one thread a word,
every launch on the layers' one queue, one wait at the end."""
from max.gpu.host import DeviceContext
from metrics.checks.device_io import upload_f32, upload_i32, download_f32
from x_cnn.device import cnn_ctx, fp, ip, launch
from x_cnn.ops import FP, IP, ElemFn
from x_cnn.sage_lstm import (
    SAGE_LSTM_PRM, SageLstmColumn, sage_lstm_run, sage_lstm_steps, sage_lstm_weights, sage_lstm_words, sage_lstm_work,
)


struct _Launches(Movable, SageLstmColumn):
    """The queue and the buffers' addresses; the owner keeps the buffers past the last wait."""
    var ctx: DeviceContext
    var x: FP
    var w: FP
    var s: FP
    var dst: FP
    var q: IP
    var p: IP

    def __init__(out self, ctx: DeviceContext, x: FP, w: FP, s: FP, dst: FP, q: IP, p: IP):
        self.ctx = ctx.copy()
        self.x = x
        self.w = w
        self.s = s
        self.dst = dst
        self.q = q
        self.p = p

    def go[f: ElemFn](mut self, step: Int, total: Int) raises:
        launch[f](self.ctx, self.x, self.w, self.s, self.dst, self.q, self.p.unsafe_offset(SAGE_LSTM_PRM * step), total)


def sage_lstm_device(x: List[Float32], w: List[Float32], upstream: List[Float32], csr: List[Int32], n: Int, d: Int,
                     nnz: Int, backward: Bool) raises -> List[Float32]:
    """The aggregate (n, d); with `backward`, dx (n, d) then the weights' gradient. `csr`: the forward CSR, and for the
    backward the transposed one after it."""
    var steps = sage_lstm_steps(csr, n)
    var answer = n * d + (sage_lstm_weights(d) if backward else 0)
    var given = List[Float32](length=answer, fill=0)
    if backward:
        given.extend(upstream.copy())
    var words = sage_lstm_words(n, d, nnz, steps)
    var ctx = cnn_ctx()
    var dx = upload_f32(ctx, x)
    var dw = upload_f32(ctx, w)
    var dst = upload_f32(ctx, given)
    var dq = upload_i32(ctx, csr)
    var dp = upload_i32(ctx, words)
    var ds = ctx.enqueue_create_buffer[DType.float32](sage_lstm_work(n, d, nnz, steps, backward))
    var column = _Launches(ctx, fp(dx), fp(dw), fp(ds), fp(dst), ip(dq), ip(dp))
    sage_lstm_run(column, n, d, nnz, steps, backward)
    var result = download_f32(ctx, dst, answer)
    _ = column^
    _ = dx^
    _ = dw^
    _ = dst^
    _ = dq^
    _ = dp^
    _ = ds^
    _ = ctx^
    return result^
