# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SAGEConv's LSTM AGGREGATION, its two graph steps (lane w1088, 2026-12-28; PyTorch Geometric's LSTMAggregation(d, d)): every
node's neighbours are one sequence of an LSTM of d features, padded with zero rows to the longest one, T, and the node's
aggregate is the output of the last step. So a node with fewer neighbours runs on over zeros, and one with none answers what T
zero rows give, as there. The sequence is the neighbours in ascending order of their number (repeated edges in the order
given), which is PyTorch Geometric's for edges sorted by target and source, the order it asks for.

`sage_lstm_pad_at` gathers the padded batch (T, n, d) by the forward CSR; `sage_lstm_fold_at` adds the batch's gradient back to
the source rows. The LSTM between them is the library's recurrent layer (autograd/sage_lstm_run.mojo). A column
(x_cnn/sage_lstm_device.mojo, x_cnn/host/sage_lstm_host.mojo) only launches the two bodies: one unit a word, no atomics, every
fold in one fixed order. A CSR block is [offsets (n + 1) | columns | rows]."""
from checks.numerics import ftz
from core.f32_pointer import FP
from x_cnn.ops import IP


@always_inline
def _g(q: IP, k: Int) -> Int:
    return Int(q.unsafe_load(k))


@always_inline
def sage_lstm_pad_at(i: Int, x: FP, dst: FP, csr: IP, n: Int, d: Int):
    """Word i of the padded batch (T, n, d): feature f of node r's t-th neighbour, zero past its last one."""
    var row = i // d
    var t = row // n
    var r = row - t * n
    var e = _g(csr, r) + t
    var word = Float32(0)
    if e < _g(csr, r + 1):
        word = x.unsafe_load(_g(csr, n + 1 + e) * d + (i - row * d))
    dst.unsafe_store(i, word)


@always_inline
def sage_lstm_fold_at(i: Int, batch: FP, dst: FP, csr_f: IP, csr_t: IP, n: Int, d: Int):
    """Word i of dx (n, d): node v's edges, targets ascending (the transposed CSR), their rows of the batch's gradient
    added. The step of an edge is its place in the target's row, found by bisection of the row's sources (ascending
    there), past the repeats already counted."""
    var v = i // d
    var f = i - v * d
    var acc = Float32(0)
    var last = -1
    var again = 0
    for j in range(_g(csr_t, v), _g(csr_t, v + 1)):
        var r = _g(csr_t, n + 1 + j)
        again = again + 1 if r == last else 0
        last = r
        var first = _g(csr_f, r)
        var lo = first
        var hi = _g(csr_f, r + 1)
        while lo < hi:
            var mid = (lo + hi) // 2
            if _g(csr_f, n + 1 + mid) < v:
                lo = mid + 1
            else:
                hi = mid
        acc = ftz(acc + ftz(batch.unsafe_load(((lo - first + again) * n + r) * d + f)))
    dst.unsafe_store(i, acc)


trait SageLstmColumn:
    """Where the two bodies run."""

    def pad(mut self, x: FP, dst: FP, csr: IP, n: Int, d: Int, steps: Int) raises:
        ...

    def fold(mut self, batch: FP, dst: FP, csr_f: IP, csr_t: IP, n: Int, d: Int) raises:
        ...
