# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The two graph steps of SAGEConv's LSTM aggregation on a GPU (lane w1088; the bodies: x_cnn/sage_lstm.mojo): one thread a
word, on the layers' one queue, no wait."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext
from core.f32_pointer import FP
from x_cnn.device import TPB
from x_cnn.ops import IP
from x_cnn.sage_lstm import SageLstmColumn, sage_lstm_fold_at, sage_lstm_pad_at


def _pad_kernel(x: FP, dst: FP, csr: IP, n: Int32, d: Int32, total: Int64):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(total):
        sage_lstm_pad_at(i, x, dst, csr, Int(n), Int(d))


def _fold_kernel(batch: FP, dst: FP, csr_f: IP, csr_t: IP, n: Int32, d: Int32, total: Int64):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(total):
        sage_lstm_fold_at(i, batch, dst, csr_f, csr_t, Int(n), Int(d))


struct SageLstmDevice(Movable, SageLstmColumn):
    var ctx: DeviceContext

    def __init__(out self, ctx: DeviceContext):
        self.ctx = ctx.copy()

    def pad(mut self, x: FP, dst: FP, csr: IP, n: Int, d: Int, steps: Int) raises:
        var total = steps * n * d
        self.ctx.enqueue_function[_pad_kernel](
            x, dst, csr, Int32(n), Int32(d), Int64(total), grid_dim=(total + TPB - 1) // TPB, block_dim=TPB)

    def fold(mut self, batch: FP, dst: FP, csr_f: IP, csr_t: IP, n: Int, d: Int) raises:
        var total = n * d
        self.ctx.enqueue_function[_fold_kernel](
            batch, dst, csr_f, csr_t, Int32(n), Int32(d), Int64(total), grid_dim=(total + TPB - 1) // TPB, block_dim=TPB)
