# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE GRADIENT OF A FIT of the ready model: that of a number in the last weights, taken back through every step of AdamW to the first weights,
the paths and the targets (the derivation: docs/families/cde.md). Here are the parts of one step backward; cde/neural_entry.mojo runs them.

ONE STEP is g = dL/dw(w, X, y), then AdamW's element (w, m, v, g) -> (w', m', v'). Backward, the element's transpose (`AdamBackCell`) gives the
gradients in w, m and v that pass by g, and u, the gradient in g. What passes through g is the gradient of the NUMBER u . g(w, X, y), which is the
derivative of the loss along u. So that number is computed forward, and its gradient is taken backward by the bodies every solve has:

THE PAIR. The derivative along u of the start, the solve and the answer is that of a controlled equation of twice the components, the state
beside its derivative [z | z'], with the field [F | F'] along the same path, whose program `pair_plan` writes: cdeint's own solver steps it
and takes it backward. A row's loss becomes sum_o l'(y_o) y'_o.

One thread an item; the caller's words only; float32 by the pinned operations; no state."""
from cde.column import CdeCell
from cde.neural_cells import (
    LOSS_CROSS_ENTROPY, NA_BETA1, NA_BETA2, NA_C1, NA_C2, NA_DECAY_MUL, NA_EPS, NA_LEN, NP_ALL, NP_BATCH, NP_C, NP_FIELD, NP_LOSS, NP_N, NP_O,
    NP_ROW, NP_X_BAR, field_steps, plan_step, start_of,
)
from pkpd.bodies import FPtr, IPtr, pk_a, pk_exp, pk_fma, pk_m, pk_q, pk_s, pk_sqrt
from usermodel.packing import plan_begun, plan_ended
from usermodel.words import UO_ADD, UO_DETACH, UO_MATMUL, UO_MAX, UO_MIN, UO_MUL, UO_SCALE, UO_SUB

#: twice this takes every float32 above 0 past 1 (usermodel/lower.mojo _ADJ_BIG)
comptime _BIG = Float32(3.0e38)


def pair_plan(hidden: Int, channels: Int, width: Int) -> List[Float32]:
    """[F | F'] as the evaluator's plan, 2 hidden rows of `channels`: a program of (t, [z | z'], the field's weights, their derivatives).
    F' = (1 - F^2) (W2' r + W2 r' + b2'), r' = (W1' z + W1 z' + b1') where W1 z + b1 is above 0, else 0, as relu's gradient has it."""
    var wide = hidden * channels
    var sizes: List[Int] = [1, 2 * hidden, width * hidden, width, wide * width, wide, width * hidden, width, wide * width, wide]
    var slots = List[Int]()
    var plan = plan_begun(sizes, slots)
    var z = slots[1]
    var moved = z + hidden
    var inner = slots[10]             # W1 z, h, relu(h)
    var last = inner + 3 * width      # W2 r, that + b2
    var turn = last + 2 * wide        # W1' z, W1 z', their sum, that + b1'
    var gate = turn + 4 * width       # five values on the way to 1 where h is above 0 and 0 elsewhere, and that held
    var after = gate + 6 * width      # r'
    var outer = after + width         # W2' r, W2 r', their sum, that + b2'
    var slope = outer + 4 * wide      # F^2, 1 - F^2
    var values = slope + 2 * wide     # F, F'
    field_steps(plan, z, slots[2], slots[3], slots[4], slots[5], inner, last, values, hidden, width, wide)
    var h = inner + width
    var r = inner + 2 * width
    plan_step(plan, UO_MATMUL, turn, slots[6], z, width, hidden, hidden, 1, 1)
    plan_step(plan, UO_MATMUL, turn + width, slots[2], moved, width, hidden, hidden, 1, 1)
    plan_step(plan, UO_ADD, turn + 2 * width, turn, turn + width, width, 1, 1, 0, 1)
    plan_step(plan, UO_ADD, turn + 3 * width, turn + 2 * width, slots[7], width, 1, 1, 0, 1)
    # (constant word 0 is reference -1 and holds 0; word 1 is -2 and holds 1)
    plan_step(plan, UO_SCALE, gate, h, 0, width, 1, 1, 0, 0, _BIG)
    plan_step(plan, UO_MAX, gate + width, gate, -1, width, 1, 1, 0, 0)
    plan_step(plan, UO_MIN, gate + 2 * width, gate + width, -2, width, 1, 1, 0, 0)
    plan_step(plan, UO_SCALE, gate + 3 * width, gate + 2 * width, 0, width, 1, 1, 0, 0, _BIG)
    plan_step(plan, UO_MIN, gate + 4 * width, gate + 3 * width, -2, width, 1, 1, 0, 0)
    plan_step(plan, UO_DETACH, gate + 5 * width, gate + 4 * width, 0, width, 1, 1, 0, 0)
    plan_step(plan, UO_MUL, after, turn + 3 * width, gate + 5 * width, width, 1, 1, 0, 1)
    plan_step(plan, UO_MATMUL, outer, slots[8], r, wide, width, width, 1, 1)
    plan_step(plan, UO_MATMUL, outer + wide, slots[4], after, wide, width, width, 1, 1)
    plan_step(plan, UO_ADD, outer + 2 * wide, outer, outer + wide, wide, 1, 1, 0, 1)
    plan_step(plan, UO_ADD, outer + 3 * wide, outer + 2 * wide, slots[9], wide, 1, 1, 0, 1)
    plan_step(plan, UO_MUL, slope, values, values, wide, 1, 1, 0, 1)
    plan_step(plan, UO_SUB, slope + wide, -2, slope, wide, 1, 0, 0, 1)
    plan_step(plan, UO_MUL, values + wide, slope + wide, outer + 3 * wide, wide, 1, 1, 0, 1)
    var constants: List[Float32] = [0.0, 1.0]
    plan_ended(plan, values, values + 2 * wide, 2 * hidden, channels, constants)
    return plan^


@always_inline
def _np(p: IPtr, k: Int) -> Int:
    return Int(p[unsafe_offset=k])


struct PairArgsCell(CdeCell):
    """Word item of the pair's args, h: k words of a, the field's weights, then k of b, their derivatives."""

    comptime W = DType.float32

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        if item < k:
            h[unsafe_offset=item] = a[unsafe_offset=item]
        else:
            h[unsafe_offset=item] = b[unsafe_offset=item - k]


struct PairStartCell(CdeCell):
    """Component item % (2 hidden) of trajectory item // (2 hidden)'s start [z | z']: a the weights, b u, c the paths, h the starts."""

    comptime W = DType.float32

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var n = _np(p, NP_N)
        var channels = _np(p, NP_C)
        var field = _np(p, NP_FIELD)
        var series = item // (2 * n)
        var i = item - series * 2 * n
        var x = c.unsafe_offset(series * _np(p, NP_ROW))
        if i < n:
            h[unsafe_offset=item] = start_of(a.unsafe_offset(field), x, n, channels, i)
        else:
            h[unsafe_offset=item] = start_of(b.unsafe_offset(field), x, n, channels, i - n)


struct PairLossCell(CdeCell):
    """The gradient of trajectory item's sum_o l'(y_o) y'_o: a the weights, b the states (two times of [z | z']), c u, d the targets, e the
    gradient in them ('mse'), f that in the states, g the item's scratch, 2 outputs, h the weights' gradient, a row a trajectory, whose last
    parts, R and r, are written here."""

    comptime W = DType.float32

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var n = _np(p, NP_N)
        var outputs = _np(p, NP_O)
        var at = _np(p, NP_FIELD) + n * (_np(p, NP_C) + 1)
        var z = b.unsafe_offset((2 * item + 1) * 2 * n)
        var own = g.unsafe_offset(slot * 2 * outputs)  # y, then l'(y)
        var bent = own.unsafe_offset(outputs)          # y', then the gradient in y
        for o in range(outputs):
            var y = a[unsafe_offset=at + outputs * n + o]
            var moved = c[unsafe_offset=at + outputs * n + o]
            for i in range(n):
                var weight = a[unsafe_offset=at + o * n + i]
                y = pk_fma(weight, z[unsafe_offset=i], y)
                moved = pk_fma(weight, z[unsafe_offset=n + i], pk_fma(c[unsafe_offset=at + o * n + i], z[unsafe_offset=i], moved))
            own[unsafe_offset=o] = y
            bent[unsafe_offset=o] = moved
        var share = pk_q(Float32(1), Float32(Int32(_np(p, NP_BATCH))))
        if _np(p, NP_LOSS) == LOSS_CROSS_ENTROPY:
            var most = own[unsafe_offset=0]
            for o in range(outputs):
                if own[unsafe_offset=o] > most:
                    most = own[unsafe_offset=o]
            var total = Float32(0)
            for o in range(outputs):
                var grown = pk_exp(pk_s(own[unsafe_offset=o], most))
                own[unsafe_offset=o] = grown
                total = pk_a(total, grown)
            var mean = Float32(0)
            for o in range(outputs):
                var chance = pk_q(own[unsafe_offset=o], total)
                own[unsafe_offset=o] = chance
                mean = pk_fma(chance, bent[unsafe_offset=o], mean)
            for o in range(outputs):
                var chance = own[unsafe_offset=o]
                bent[unsafe_offset=o] = pk_m(share, pk_m(chance, pk_s(bent[unsafe_offset=o], mean)))
                own[unsafe_offset=o] = pk_m(share, pk_s(chance, Float32(1)) if d[unsafe_offset=item] == Float32(Int32(o)) else chance)
        else:
            var twice = pk_m(Float32(2), pk_q(share, Float32(Int32(outputs))))
            for o in range(outputs):
                own[unsafe_offset=o] = pk_m(twice, pk_s(own[unsafe_offset=o], d[unsafe_offset=item * outputs + o]))
                bent[unsafe_offset=o] = pk_m(twice, bent[unsafe_offset=o])
                e[unsafe_offset=item * outputs + o] = -bent[unsafe_offset=o]
        var given = f.unsafe_offset(2 * item * 2 * n)
        for i in range(4 * n):
            given[unsafe_offset=i] = Float32(0)
        var end = given.unsafe_offset(2 * n)
        var row = h.unsafe_offset(item * _np(p, NP_ALL) + at)
        for o in range(outputs):
            var first = own[unsafe_offset=o]
            var second = bent[unsafe_offset=o]
            for i in range(n):
                var weight = a[unsafe_offset=at + o * n + i]
                end[unsafe_offset=i] = pk_fma(second, weight, pk_fma(first, c[unsafe_offset=at + o * n + i], end[unsafe_offset=i]))
                end[unsafe_offset=n + i] = pk_fma(first, weight, end[unsafe_offset=n + i])
                row[unsafe_offset=o * n + i] = pk_fma(second, z[unsafe_offset=i], pk_m(first, z[unsafe_offset=n + i]))
            row[unsafe_offset=outputs * n + o] = second


struct PairStartBackCell(CdeCell):
    """`PairStartCell` transposed, and trajectory item's other weights: a the weights, b the gradient in its start [z | z'], c the paths, d u,
    f the paths' gradient (NP_X_BAR), g that in the pair's args, h the weights' gradient, a row a trajectory."""

    comptime W = DType.float32

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var n = _np(p, NP_N)
        var channels = _np(p, NP_C)
        var field = _np(p, NP_FIELD)
        var row = h.unsafe_offset(item * _np(p, NP_ALL))
        var x = c.unsafe_offset(item * _np(p, NP_ROW))
        var bars = b.unsafe_offset(item * 2 * n)
        for u in range(field):
            row[unsafe_offset=u] = g[unsafe_offset=item * 2 * field + u]
        for i in range(n):
            for j in range(channels):
                row[unsafe_offset=field + i * channels + j] = pk_m(bars[unsafe_offset=i], x[unsafe_offset=j])
            row[unsafe_offset=field + n * channels + i] = bars[unsafe_offset=i]
        if _np(p, NP_X_BAR) == 0:
            return
        var x_bar = f.unsafe_offset(item * _np(p, NP_ROW))
        for j in range(channels):
            var acc = x_bar[unsafe_offset=j]
            for i in range(n):
                var at = field + i * channels + j
                acc = pk_fma(d[unsafe_offset=at], bars[unsafe_offset=n + i], pk_fma(a[unsafe_offset=at], bars[unsafe_offset=i], acc))
            x_bar[unsafe_offset=j] = acc


struct AdamBackCell(CdeCell):
    """`AdamCell` transposed at step k: weight item's gradients in the step's w', m' and v', a, c and e, become those in its w, m and v but for
    what passes through the loss's gradient b, and h the gradient in that. f and g the step's m' and v', d the numbers NA_*.
        w' = w (1 - rate decay) - s m' / D,   D = root(v') / q + eps,   m' = b1 m + c1 g,   v' = b2 v + c2 g^2
    A v' of 0 has g = 0 and m' = 0: root(v') has no part there."""

    comptime W = DType.float32

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var lam = a[unsafe_offset=item]
        var scale = d[unsafe_offset=NA_LEN + 2 * k + 1]
        var root = pk_sqrt(g[unsafe_offset=item])
        var under = pk_a(pk_q(root, scale), d[unsafe_offset=NA_EPS])
        var push = pk_q(pk_m(d[unsafe_offset=NA_LEN + 2 * k], lam), under)
        var in_m = pk_s(c[unsafe_offset=item], push)
        var in_v = e[unsafe_offset=item]
        if root > Float32(0):
            in_v = pk_a(in_v, pk_q(pk_q(pk_m(push, f[unsafe_offset=item]), under), pk_m(Float32(2), pk_m(root, scale))))
        h[unsafe_offset=item] = pk_fma(d[unsafe_offset=NA_C1], in_m, pk_m(pk_m(Float32(2), d[unsafe_offset=NA_C2]), pk_m(b[unsafe_offset=item], in_v)))
        a[unsafe_offset=item] = pk_m(lam, d[unsafe_offset=NA_DECAY_MUL])
        c[unsafe_offset=item] = pk_m(d[unsafe_offset=NA_BETA1], in_m)
        e[unsafe_offset=item] = pk_m(d[unsafe_offset=NA_BETA2], in_v)


struct AddCell(CdeCell):
    """Word item of a added to h's."""

    comptime W = DType.float32

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        h[unsafe_offset=item] = pk_a(h[unsafe_offset=item], a[unsafe_offset=item])
