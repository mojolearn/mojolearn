# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SAGEConv's LSTM aggregation on the CPU (lane w1088; the bodies and the buffers: x_cnn/sage_lstm.mojo): each element loop
split over the host's pool."""
from x_cnn.host.ops_host import hi, hp, run
from x_cnn.ops import FP, IP, ElemFn
from x_cnn.sage_lstm import (
    SAGE_LSTM_PRM, SageLstmColumn, sage_lstm_run, sage_lstm_steps, sage_lstm_weights, sage_lstm_words, sage_lstm_work,
)


struct _Loops(Movable, SageLstmColumn):
    """The buffers' addresses; the owner keeps the lists past the last loop."""
    var x: FP
    var w: FP
    var s: FP
    var dst: FP
    var q: IP
    var p: IP

    def __init__(out self, x: FP, w: FP, s: FP, dst: FP, q: IP, p: IP):
        self.x = x
        self.w = w
        self.s = s
        self.dst = dst
        self.q = q
        self.p = p

    def go[f: ElemFn](mut self, step: Int, total: Int) raises:
        run[f](self.x, self.w, self.s, self.dst, self.q, self.p.unsafe_offset(SAGE_LSTM_PRM * step), total)


def sage_lstm_host(x: List[Float32], w: List[Float32], upstream: List[Float32], csr: List[Int32], n: Int, d: Int,
                   nnz: Int, backward: Bool) raises -> List[Float32]:
    """The aggregate (n, d); with `backward`, dx (n, d), the weights' gradient, and after them the upstream as given.
    `csr`: the forward CSR, and for the backward the transposed one after it."""
    var steps = sage_lstm_steps(csr, n)
    var answer = n * d + (sage_lstm_weights(d) if backward else 0)
    var dst = List[Float32](length=answer, fill=0)
    if backward:
        dst.extend(upstream.copy())
    var words = sage_lstm_words(n, d, nnz, steps)
    var work = List[Float32](length=sage_lstm_work(n, d, nnz, steps, backward), fill=0)
    var given_x = x.copy()
    var given_w = w.copy()
    var given_q = csr.copy()
    var column = _Loops(hp(given_x), hp(given_w), hp(work), hp(dst), hi(given_q), hi(words))
    sage_lstm_run(column, n, d, nnz, steps, backward)
    _ = column^
    _ = len(given_x)
    _ = len(given_w)
    _ = len(work)
    _ = len(given_q)
    _ = len(words)
    return dst^
