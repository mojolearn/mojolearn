# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SAGEConv's LSTM AGGREGATION (lane w1088, 2026-12-28; PyTorch Geometric's LSTMAggregation(d, d)): every node's neighbours
are one sequence of an LSTM of d features, padded with zero rows to the longest one, T, and the node's aggregate is the output
of the last step. So a node with fewer neighbours runs on over zeros, and one with none answers what T zero rows give, as
there. The sequence is the neighbours in ascending order of their number (repeated edges in the order given), which is
PyTorch Geometric's for edges sorted by target and source, the order it asks for.

ONE SOURCE FOR THE DEVICE AND THE HOST: the element functions (`ElemFn`, one output word each) and the two drivers over them;
the columns (x_cnn/sage_lstm_device.mojo, x_cnn/host/sage_lstm_host.mojo) only launch them. Every fold runs in one fixed
order, one unit a word, no atomics.

THE BUFFERS: a = x (n, d); b = the weights (`sage_lstm_weights`: torch's weight_ih_l0 (4d, d), weight_hh_l0 (4d, d),
bias_ih_l0 (4d), bias_hh_l0 (4d); the gates in torch's order, input, forget, cell, output); c = the work below; d = the answer:
forward the aggregate (n, d); backward dx (n, d), then the weights' gradient, then the upstream gradient (n, d) as given.
q = the forward CSR [offsets | sources | targets], and for the backward the transposed one after it. p = a step's words
[n, d, edges, T, step].

THE WORK (float32 words, nd = n d): the gates (T, n, 4d); the cells and the hidden states (T + 1, n, d) each, row 0 zeros;
and for the backward the gates' gradients (T, n, 4d), two turns of the hidden state's and of the cell's gradient (2, n, d)
each, and the edges' gradients (edges, d).

COST: a driver loop over the T steps of the recurrence (each reads the one before): two launches a step forward and two more
backward, of 4 n d and n d units; a gate word folds 2 d products. The backward runs the forward again (its states are not kept
between the calls), then two launches for dx and one for the weights. Memory grows with n T, as PyTorch Geometric's padded
batch does. Unsafe memory operations: the element functions' loads and stores of these buffers, as x_cnn/ops.mojo's."""
from checks.numerics import ftz, identical_mul, identical_mul_add, identical_sigmoid, identical_tanh
from x_cnn.ops import FP, IP, ElemFn
from x_cnn.shape_words import sage_lstm_weights

comptime SAGE_LSTM_PRM = 8  # int32 words a step


def sage_lstm_steps(csr: List[Int32], n: Int) raises -> Int:
    """T: the most neighbours a node has, from the forward CSR's offsets."""
    var most = 0
    for r in range(n):  # small-loop(the nodes' offsets, on the host, once a call: the launches' own extents)
        most = max(most, Int(csr[r + 1] - csr[r]))
    if most < 1:
        raise Error("ValueError: SAGEConv: aggr='lstm' needs at least one edge (an LSTM runs over the neighbours)")
    return most


def sage_lstm_work(n: Int, d: Int, nnz: Int, steps: Int, backward: Bool) -> Int:
    """The words of the work buffer."""
    var nd = n * d
    var words = 4 * nd * steps + 2 * nd * (steps + 1)
    if backward:
        words += 4 * nd * steps + 4 * nd + nnz * d
    return words


def sage_lstm_words(n: Int, d: Int, nnz: Int, steps: Int) -> List[Int32]:
    """The parameter words of every step."""
    var words = List[Int32](length=SAGE_LSTM_PRM * steps, fill=0)
    for t in range(steps):  # small-loop(the recurrence's steps): launch words
        words[SAGE_LSTM_PRM * t] = Int32(n)
        words[SAGE_LSTM_PRM * t + 1] = Int32(d)
        words[SAGE_LSTM_PRM * t + 2] = Int32(nnz)
        words[SAGE_LSTM_PRM * t + 3] = Int32(steps)
        words[SAGE_LSTM_PRM * t + 4] = Int32(t)
    return words^


# ---------------------------------------------------------------- the element functions
@always_inline
def _g(p: IP, k: Int) -> Int:
    return Int(p.unsafe_load(k))


@always_inline
def _cells(nd: Int, steps: Int) -> Int:
    return 4 * nd * steps


@always_inline
def _hidden(nd: Int, steps: Int) -> Int:
    return 4 * nd * steps + nd * (steps + 1)


@always_inline
def _delta(nd: Int, steps: Int) -> Int:
    return 4 * nd * steps + 2 * nd * (steps + 1)


@always_inline
def _turns(nd: Int, steps: Int) -> Int:
    """The hidden state's gradient, two turns; the cell's follow."""
    return 8 * nd * steps + 2 * nd * (steps + 1)


@always_inline
def _edges(nd: Int, steps: Int) -> Int:
    return _turns(nd, steps) + 4 * nd


@always_inline
def _mul(a: Float32, b: Float32) -> Float32:
    return ftz(identical_mul(a, b))


@always_inline
def _add_product(a: Float32, b: Float32, total: Float32) -> Float32:
    return ftz(identical_mul_add(ftz(a), ftz(b), total))


@always_inline
def sage_lstm_start_at(i: Int, x: FP, w: FP, s: FP, dst: FP, q: IP, p: IP):
    """The states before the first step: zeros."""
    var nd = _g(p, 0) * _g(p, 1)
    var steps = _g(p, 3)
    s.unsafe_store(_cells(nd, steps) + i, Float32(0))
    s.unsafe_store(_hidden(nd, steps) + i, Float32(0))


@always_inline
def sage_lstm_gate_at(i: Int, x: FP, w: FP, s: FP, dst: FP, q: IP, p: IP):
    """Gate word k of node r at step t: the two biases, then the products with the t-th neighbour's features (none past
    the last neighbour: the padding is zeros), then those with the hidden state, in feature order; tanh for the cell gate,
    the logistic function for the others."""
    var n = _g(p, 0)
    var d = _g(p, 1)
    var steps = _g(p, 3)
    var t = _g(p, 4)
    var nd = n * d
    var r = i // (4 * d)
    var k = i - r * 4 * d
    var acc = ftz(ftz(w.unsafe_load(8 * d * d + k)) + ftz(w.unsafe_load(8 * d * d + 4 * d + k)))
    var e = _g(q, r) + t
    if e < _g(q, r + 1):
        var row = _g(q, n + 1 + e) * d
        for j in range(d):
            acc = _add_product(w.unsafe_load(k * d + j), x.unsafe_load(row + j), acc)
    var held = _hidden(nd, steps) + nd * t + r * d
    for j in range(d):
        acc = _add_product(w.unsafe_load(4 * d * d + k * d + j), s.unsafe_load(held + j), acc)
    s.unsafe_store(4 * nd * t + i, ftz(identical_tanh(acc) if k // d == 2 else identical_sigmoid(acc)))


@always_inline
def sage_lstm_state_at(i: Int, x: FP, w: FP, s: FP, dst: FP, q: IP, p: IP):
    """The cell and the hidden state after step t: c = f c' + i g, h = o tanh(c)."""
    var d = _g(p, 1)
    var nd = _g(p, 0) * d
    var steps = _g(p, 3)
    var t = _g(p, 4)
    var r = i // d
    var gate = 4 * nd * t + 4 * r * d + (i - r * d)
    var cells = _cells(nd, steps) + nd * t + i
    var c = ftz(_mul(s.unsafe_load(gate + d), s.unsafe_load(cells))
                + _mul(s.unsafe_load(gate), s.unsafe_load(gate + 2 * d)))
    s.unsafe_store(cells + nd, c)
    s.unsafe_store(_hidden(nd, steps) + nd * (t + 1) + i, _mul(s.unsafe_load(gate + 3 * d), ftz(identical_tanh(c))))


@always_inline
def sage_lstm_answer_at(i: Int, x: FP, w: FP, s: FP, dst: FP, q: IP, p: IP):
    """The aggregate: the hidden state after the last step."""
    var nd = _g(p, 0) * _g(p, 1)
    var steps = _g(p, 3)
    dst.unsafe_store(i, s.unsafe_load(_hidden(nd, steps) + nd * steps + i))


@always_inline
def sage_lstm_seed_at(i: Int, x: FP, w: FP, s: FP, dst: FP, q: IP, p: IP):
    """The gradients after the last step: the upstream one for the hidden state, zeros for the cell."""
    var d = _g(p, 1)
    var nd = _g(p, 0) * d
    var steps = _g(p, 3)
    var turn = _turns(nd, steps) + nd * ((steps - 1) % 2) + i
    s.unsafe_store(turn, ftz(dst.unsafe_load(nd + 8 * d * d + 8 * d + i)))
    s.unsafe_store(turn + 2 * nd, Float32(0))


@always_inline
def sage_lstm_delta_at(i: Int, x: FP, w: FP, s: FP, dst: FP, q: IP, p: IP):
    """The gradients of the four gates' sums at step t, and of the cell before it."""
    var d = _g(p, 1)
    var nd = _g(p, 0) * d
    var steps = _g(p, 3)
    var t = _g(p, 4)
    var one = Float32(1)
    var r = i // d
    var at = 4 * nd * t + 4 * r * d + (i - r * d)
    var gi = s.unsafe_load(at)
    var gf = s.unsafe_load(at + d)
    var gg = s.unsafe_load(at + 2 * d)
    var go = s.unsafe_load(at + 3 * d)
    var cells = _cells(nd, steps) + nd * t + i
    var before = s.unsafe_load(cells)
    var squashed = ftz(identical_tanh(s.unsafe_load(cells + nd)))
    var turn = _turns(nd, steps) + i
    var dh = s.unsafe_load(turn + nd * (t % 2))
    var dc = s.unsafe_load(turn + nd * (2 + t % 2))
    var through = _mul(_mul(dh, go), ftz(one - _mul(squashed, squashed)))
    dc = ftz(dc + through)
    var into = _delta(nd, steps) + at
    s.unsafe_store(into, _mul(_mul(dc, gg), _mul(gi, ftz(one - gi))))
    s.unsafe_store(into + d, _mul(_mul(dc, before), _mul(gf, ftz(one - gf))))
    s.unsafe_store(into + 2 * d, _mul(_mul(dc, gi), ftz(one - _mul(gg, gg))))
    s.unsafe_store(into + 3 * d, _mul(_mul(dh, squashed), _mul(go, ftz(one - go))))
    s.unsafe_store(turn + nd * (2 + (t + 1) % 2), _mul(dc, gf))


@always_inline
def sage_lstm_before_at(i: Int, x: FP, w: FP, s: FP, dst: FP, q: IP, p: IP):
    """The gradient of the hidden state before step t: the gates' gradients through weight_hh."""
    var d = _g(p, 1)
    var nd = _g(p, 0) * d
    var steps = _g(p, 3)
    var t = _g(p, 4)
    var r = i // d
    var f = i - r * d
    var gates = _delta(nd, steps) + 4 * nd * t + 4 * r * d
    var acc = Float32(0)
    for k in range(4 * d):
        acc = _add_product(s.unsafe_load(gates + k), w.unsafe_load(4 * d * d + k * d + f), acc)
    s.unsafe_store(_turns(nd, steps) + nd * ((t + 1) % 2) + i, acc)


@always_inline
def sage_lstm_edge_at(i: Int, x: FP, w: FP, s: FP, dst: FP, q: IP, p: IP):
    """The gradient of feature f of edge e's source row at its own step: the gates' gradients through weight_ih."""
    var n = _g(p, 0)
    var d = _g(p, 1)
    var nnz = _g(p, 2)
    var steps = _g(p, 3)
    var nd = n * d
    var e = i // d
    var f = i - e * d
    var r = _g(q, n + 1 + nnz + e)
    var gates = _delta(nd, steps) + 4 * nd * (e - _g(q, r)) + 4 * r * d
    var acc = Float32(0)
    for k in range(4 * d):
        acc = _add_product(s.unsafe_load(gates + k), w.unsafe_load(k * d + f), acc)
    s.unsafe_store(_edges(nd, steps) + i, acc)


@always_inline
def sage_lstm_dx_at(i: Int, x: FP, w: FP, s: FP, dst: FP, q: IP, p: IP):
    """dx: node v's edges, targets ascending (the transposed CSR), their gradients added. The forward entry of a transposed
    one is found in the target's row by bisection of the sources (ascending there), past the repeats already counted."""
    var n = _g(p, 0)
    var d = _g(p, 1)
    var nnz = _g(p, 2)
    var steps = _g(p, 3)
    var v = i // d
    var f = i - v * d
    var other = n + 1 + 2 * nnz
    var edges = _edges(n * d, steps)
    var acc = Float32(0)
    var last = -1
    var again = 0
    for j in range(_g(q, other + v), _g(q, other + v + 1)):
        var r = _g(q, other + n + 1 + j)
        again = again + 1 if r == last else 0
        last = r
        var lo = _g(q, r)
        var hi = _g(q, r + 1)
        while lo < hi:
            var mid = (lo + hi) // 2
            if _g(q, n + 1 + mid) < v:
                lo = mid + 1
            else:
                hi = mid
        acc = ftz(acc + s.unsafe_load(edges + (lo + again) * d + f))
    dst.unsafe_store(i, acc)


@always_inline
def sage_lstm_dw_at(i: Int, x: FP, w: FP, s: FP, dst: FP, q: IP, p: IP):
    """Word i of the weights' gradient: over the edges for weight_ih, over the nodes and their steps for weight_hh and the
    two biases, whose gradients are equal."""
    var n = _g(p, 0)
    var d = _g(p, 1)
    var nnz = _g(p, 2)
    var steps = _g(p, 3)
    var nd = n * d
    var deltas = _delta(nd, steps)
    var acc = Float32(0)
    if i < 4 * d * d:
        var k = i // d
        var j = i - k * d
        for e in range(nnz):
            var r = _g(q, n + 1 + nnz + e)
            var gate = s.unsafe_load(deltas + 4 * nd * (e - _g(q, r)) + 4 * r * d + k)
            acc = _add_product(gate, x.unsafe_load(_g(q, n + 1 + e) * d + j), acc)
    else:
        var matrix = i < 8 * d * d
        var at = i - 4 * d * d if matrix else (i - 8 * d * d) % (4 * d)
        var k = at // d if matrix else at
        var j = at - k * d if matrix else 0
        var held = _hidden(nd, steps)
        for r in range(n):
            for t in range(steps):
                var gate = s.unsafe_load(deltas + 4 * nd * t + 4 * r * d + k)
                if matrix:
                    acc = _add_product(gate, s.unsafe_load(held + nd * t + r * d + j), acc)
                else:
                    acc = ftz(acc + gate)
    dst.unsafe_store(nd + i, acc)


# ---------------------------------------------------------------- the drivers
trait SageLstmColumn:
    def go[f: ElemFn](mut self, step: Int, total: Int) raises:
        """`total` units of `f` with step `step`'s words, after everything asked for before."""
        ...


def sage_lstm_forward[C: SageLstmColumn](mut c: C, n: Int, d: Int, steps: Int) raises:
    """The states of every step; the aggregate is `sage_lstm_answer_at`'s."""
    c.go[sage_lstm_start_at](0, n * d)
    for t in range(steps):  # driver-loop: over the LSTM's steps (each reads the state the one before left)
        c.go[sage_lstm_gate_at](t, 4 * n * d)
        c.go[sage_lstm_state_at](t, n * d)


def sage_lstm_run[C: SageLstmColumn](mut c: C, n: Int, d: Int, nnz: Int, steps: Int, backward: Bool) raises:
    """The aggregate, or with `backward` its gradients, into the answer buffer (module note)."""
    sage_lstm_forward(c, n, d, steps)
    if not backward:
        c.go[sage_lstm_answer_at](0, n * d)
        return
    c.go[sage_lstm_seed_at](0, n * d)
    for back in range(steps):  # driver-loop: over the LSTM's steps, last first
        c.go[sage_lstm_delta_at](steps - 1 - back, n * d)
        c.go[sage_lstm_before_at](steps - 1 - back, n * d)
    c.go[sage_lstm_edge_at](0, nnz * d)
    c.go[sage_lstm_dx_at](0, n * d)
    c.go[sage_lstm_dw_at](0, sage_lstm_weights(d))
