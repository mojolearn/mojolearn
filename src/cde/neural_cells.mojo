# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE READY MODEL, a neural controlled equation, around the solve:
    z(t0) = A X(t0) + a,   dz = F(z) dX,   F(z) = tanh(W2 relu(W1 z + b1) + b2) as (hidden, channels),   the answer R z(T) + r.
F is a plan of the program evaluator (usermodel/words.mojo), written here once a call (`field_plan`), so the solve and its gradient are the
bodies every caller's program runs. Here are the parts before and after the solve, their transposes, the loss, one step of Adam and the
first weights.

THE WEIGHTS, one run of words: W1 (width, hidden), b1, W2 (hidden channels, width), b2: args of the solve; then A (hidden, channels), a;
then R (outputs, hidden), r. A trajectory's gradient has the same places.

One thread an item; the caller's words only; float32 by the pinned operations; no state."""
from checks.numerics import _nd_nan
from cde.column import CdeCell
from pkpd.bodies import FPtr, IPtr, pk_a, pk_exp, pk_fma, pk_log, pk_m, pk_q, pk_s
from randstreams.stream import rs_stream_words, rs_uniform_at
from sequence.opt_torch_body import torch_adam_element
from std.memory import bitcast
from usermodel.arith import int_word
from usermodel.lower import um_plan_header
from usermodel.words import (
    UH_CONST, UH_D, UH_INST, UH_MAGIC, UH_NCONST, UH_NIN, UH_NINST, UH_OUT, UH_OUTN, UH_OUT_COLS, UH_OUT_ROWS, UH_SLOTS, UH_VERSION, UH_WORDS,
    UI_A, UI_B, UI_C, UI_DST, UI_F, UI_K, UI_OP, UI_R, UI_SAC, UI_SAR, UI_SBC, UI_SBR, UI_WORDS, UM_MAGIC, UM_VERSION, UO_ADD, UO_MATMUL,
    UO_RELU, UO_TANH, uh_in_size, uh_in_slot,
)

# ---------------------------------------------------------------- the ints of the model's launches
comptime NP_N = 0         # hidden
comptime NP_C = 1         # channels
comptime NP_O = 2         # outputs
comptime NP_FIELD = 3     # the field's weights
comptime NP_ALL = 4       # every weight
comptime NP_ROW = 5       # the first row of a path's words (its values at the start) has these from one trajectory to the next
comptime NP_LOSS = 6      # LOSS_*
comptime NP_BATCH = 7     # the trajectories the mean is over
comptime NP_X_BAR = 8     # 1: the path's gradient is wanted
comptime NP_WIDTH = 9
comptime NP_SEED = 10     # two words
comptime NP_LEN = 12

comptime LOSS_MSE = 0
comptime LOSS_CROSS_ENTROPY = 1

# ---------------------------------------------------------------- the numbers of a step (d of `AdamCell`): two a step behind these
comptime NA_DECAY = 0
comptime NA_DECAY_MUL = 1
comptime NA_BETA1 = 2
comptime NA_C1 = 3
comptime NA_BETA2 = 4
comptime NA_C2 = 5
comptime NA_EPS = 6
comptime NA_LEN = 7


def field_weights(hidden: Int, channels: Int, width: Int) -> Int:
    return width * (hidden + 1) + hidden * channels * (width + 1)


def all_weights(hidden: Int, channels: Int, width: Int, outputs: Int) -> Int:
    return field_weights(hidden, channels, width) + hidden * (channels + 1) + outputs * (hidden + 1)


def plan_begun(sizes: List[Int], mut slots: List[Int]) -> List[Float32]:
    """A plan (usermodel/words.mojo) of inputs of `sizes` words, one behind another, and no instruction yet. `slots`: where each lies, then
    where they end."""
    var plan = List[Float32](length=UH_WORDS + 2 * len(sizes), fill=Float32(0))
    var at = 0
    for k in range(len(sizes)):  # small-loop(the program's inputs)
        plan[uh_in_size(k)] = int_word(sizes[k])
        plan[uh_in_slot(k)] = int_word(at)
        slots.append(at)
        at += sizes[k]
    slots.append(at)
    plan[UH_MAGIC] = int_word(UM_MAGIC)
    plan[UH_VERSION] = int_word(UM_VERSION)
    plan[UH_D] = int_word(at)
    plan[UH_NIN] = int_word(len(sizes))
    plan[UH_INST] = int_word(len(plan))
    return plan^


def plan_ended(mut plan: List[Float32], values: Int, slots: Int, rows: Int, cols: Int, constants: List[Float32]):
    """The plan's answer, rows x cols words from scratch word `values` on; `slots` the scratch of an evaluation."""
    plan[UH_NINST] = int_word((len(plan) - um_plan_header(plan, UH_INST)) // UI_WORDS)
    plan[UH_SLOTS] = int_word(slots)
    plan[UH_CONST] = int_word(len(plan))
    plan[UH_NCONST] = int_word(len(constants))
    plan[UH_OUT] = int_word(values)
    plan[UH_OUTN] = int_word(rows * cols)
    plan[UH_OUT_ROWS] = int_word(rows)
    plan[UH_OUT_COLS] = int_word(cols)
    plan.extend(constants.copy())


def plan_step(mut plan: List[Float32], op: Int, dst: Int, a: Int, b: Int, r: Int, k: Int, sar: Int, sac: Int, sbr: Int, f: Float32 = 0.0):
    """One instruction that writes r words, a column."""
    var at = len(plan)
    plan.resize(at + UI_WORDS, Float32(0))
    plan[at + UI_OP] = int_word(op)
    plan[at + UI_DST] = int_word(dst)
    plan[at + UI_A] = int_word(a)
    plan[at + UI_B] = int_word(b)
    plan[at + UI_R] = int_word(r)
    plan[at + UI_C] = int_word(1)
    plan[at + UI_K] = int_word(k)
    plan[at + UI_SAR] = int_word(sar)
    plan[at + UI_SAC] = int_word(sac)
    plan[at + UI_SBR] = int_word(sbr)
    plan[at + UI_SBC] = int_word(0)
    plan[at + UI_F] = f


def field_plan(hidden: Int, channels: Int, width: Int) -> List[Float32]:
    """F as the evaluator's plan, a program of (t, z, the field's weights)."""
    var wide = hidden * channels
    var sizes: List[Int] = [1, hidden, width * hidden, width, wide * width, wide]
    var slots = List[Int]()
    var plan = plan_begun(sizes, slots)
    var inner = slots[6]
    var last = inner + 3 * width
    field_steps(plan, slots[1], slots[2], slots[3], slots[4], slots[5], inner, last, last + 2 * wide, hidden, width, wide)
    plan_ended(plan, last + 2 * wide, last + 3 * wide, hidden, channels, List[Float32]())
    return plan^


def field_steps(mut plan: List[Float32], z: Int, w1: Int, b1: Int, w2: Int, b2: Int, inner: Int, last: Int, values: Int, hidden: Int, width: Int,
                wide: Int):
    """F(z) into `values`, wide words: W1 z, h = W1 z + b1 and relu(h) from `inner` on, W2 relu(h) and that + b2 from `last` on."""
    plan_step(plan, UO_MATMUL, inner, w1, z, width, hidden, hidden, 1, 1)
    plan_step(plan, UO_ADD, inner + width, inner, b1, width, 1, 1, 0, 1)
    plan_step(plan, UO_RELU, inner + 2 * width, inner + width, 0, width, 1, 1, 0, 0)
    plan_step(plan, UO_MATMUL, last, w2, inner + 2 * width, wide, width, width, 1, 1)
    plan_step(plan, UO_ADD, last + wide, last, b2, wide, 1, 1, 0, 1)
    plan_step(plan, UO_TANH, values, last + wide, 0, wide, 1, 1, 0, 0)


@always_inline
def _np(p: IPtr, k: Int) -> Int:
    return Int(p[unsafe_offset=k])


@always_inline
def start_of(weights: FPtr, x: FPtr, n: Int, channels: Int, i: Int) -> Float32:
    """Component i of A x + a, `weights` A and a."""
    var acc = weights[unsafe_offset=n * channels + i]
    for j in range(channels):
        acc = pk_fma(weights[unsafe_offset=i * channels + j], x[unsafe_offset=j], acc)
    return acc


struct StartCell(CdeCell):
    """Component item % hidden of trajectory item // hidden's start: a the weights, c the paths, h the starts."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var n = _np(p, NP_N)
        var channels = _np(p, NP_C)
        var series = item // n
        h[unsafe_offset=item] = start_of(a.unsafe_offset(_np(p, NP_FIELD)), c.unsafe_offset(series * _np(p, NP_ROW)), n, channels, item - series * n)


struct AnswerCell(CdeCell):
    """Output item % outputs of trajectory item // outputs: a the weights, b the states (two times a trajectory), h the answers."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var n = _np(p, NP_N)
        var outputs = _np(p, NP_O)
        var series = item // outputs
        var o = item - series * outputs
        var weights = a.unsafe_offset(_np(p, NP_FIELD) + n * (_np(p, NP_C) + 1))
        var z = b.unsafe_offset((2 * series + 1) * n)
        var acc = weights[unsafe_offset=outputs * n + o]
        for i in range(n):
            acc = pk_fma(weights[unsafe_offset=o * n + i], z[unsafe_offset=i], acc)
        h[unsafe_offset=item] = acc


@always_inline
def _outputs_back(o: Int, a: FPtr, z: FPtr, own: FPtr, given: FPtr, row: FPtr, p: IPtr, whole: Bool):
    """The gradient `own` in output o into the state's end (`given`, two times) and the weights R and r of `row`."""
    var n = _np(p, NP_N)
    var outputs = _np(p, NP_O)
    var at = _np(p, NP_FIELD) + n * (_np(p, NP_C) + 1)
    var bar = own[unsafe_offset=o]
    for i in range(n):
        var weight = a[unsafe_offset=at + o * n + i]
        if whole:  # (the first output: the others are added to it)
            given[unsafe_offset=i] = Float32(0)
            given[unsafe_offset=n + i] = pk_m(bar, weight)
        else:
            given[unsafe_offset=n + i] = pk_fma(bar, weight, given[unsafe_offset=n + i])
        row[unsafe_offset=at + o * n + i] = pk_m(bar, z[unsafe_offset=n + i])
    row[unsafe_offset=at + outputs * n + o] = bar


struct LossCell(CdeCell):
    """Trajectory item's loss, over the batch's number, and what it sends back: a the weights, b the states, c the answers (outputs numbers a
    trajectory, which become the gradient in them), d the targets, e the losses, f the gradient in the states, h the weights' gradient, a row
    a trajectory. A class that is none of the outputs' has a loss that is no number."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var n = _np(p, NP_N)
        var outputs = _np(p, NP_O)
        var own = c.unsafe_offset(item * outputs)
        var share = pk_q(Float32(1), Float32(Int32(_np(p, NP_BATCH))))
        var loss = Float32(0)
        if _np(p, NP_LOSS) == LOSS_CROSS_ENTROPY:
            var wanted = d[unsafe_offset=item]
            var label = -1
            var most = own[unsafe_offset=0]
            for o in range(outputs):
                if wanted == Float32(Int32(o)):
                    label = o
                if own[unsafe_offset=o] > most:
                    most = own[unsafe_offset=o]
            var total = Float32(0)
            for o in range(outputs):
                total = pk_a(total, pk_exp(pk_s(own[unsafe_offset=o], most)))
            if label < 0:
                loss = _nd_nan()
            else:
                loss = pk_s(pk_log(total), pk_s(own[unsafe_offset=label], most))
            for o in range(outputs):
                var chance = pk_q(pk_exp(pk_s(own[unsafe_offset=o], most)), total)
                own[unsafe_offset=o] = pk_m(share, pk_s(chance, Float32(1)) if o == label else chance)
        else:
            var each = pk_q(share, Float32(Int32(outputs)))
            for o in range(outputs):
                var off = pk_s(own[unsafe_offset=o], d[unsafe_offset=item * outputs + o])
                loss = pk_fma(off, off, loss)
                own[unsafe_offset=o] = pk_m(pk_m(Float32(2), each), off)
            loss = pk_q(loss, Float32(Int32(outputs)))
        e[unsafe_offset=item] = pk_m(loss, share)
        for o in range(outputs):
            _outputs_back(o, a, b.unsafe_offset(2 * item * n), own, f.unsafe_offset(2 * item * n), h.unsafe_offset(item * _np(p, NP_ALL)), p, o == 0)


struct GivenCell(CdeCell):
    """`LossCell`'s second half from a gradient the caller gave in the answers, c."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var n = _np(p, NP_N)
        var outputs = _np(p, NP_O)
        for o in range(outputs):
            _outputs_back(o, a, b.unsafe_offset(2 * item * n), c.unsafe_offset(item * outputs), f.unsafe_offset(2 * item * n),
                          h.unsafe_offset(item * _np(p, NP_ALL)), p, o == 0)


struct StartBackCell(CdeCell):
    """Trajectory item's gradient in its start, b, into the weights A and a; and the field's, g, into their places: h a row a trajectory.
    c the paths; f the paths' gradient, whose first row gains the start's part (NP_X_BAR); a the weights."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var n = _np(p, NP_N)
        var channels = _np(p, NP_C)
        var field = _np(p, NP_FIELD)
        var row = h.unsafe_offset(item * _np(p, NP_ALL))
        var x = c.unsafe_offset(item * _np(p, NP_ROW))
        for u in range(field):
            row[unsafe_offset=u] = g[unsafe_offset=item * field + u]
        for i in range(n):
            var bar = b[unsafe_offset=item * n + i]
            for j in range(channels):
                row[unsafe_offset=field + i * channels + j] = pk_m(bar, x[unsafe_offset=j])
            row[unsafe_offset=field + n * channels + i] = bar
        if _np(p, NP_X_BAR) == 0:
            return
        var x_bar = f.unsafe_offset(item * _np(p, NP_ROW))
        for j in range(channels):
            var acc = x_bar[unsafe_offset=j]
            for i in range(n):
                acc = pk_fma(a[unsafe_offset=field + i * channels + j], b[unsafe_offset=item * n + i], acc)
            x_bar[unsafe_offset=j] = acc


struct AdamCell(CdeCell):
    """Weight item at step k (from 0): a the weights, b their gradient, c and e the two moments, d the numbers NA_*, then the step's size
    and the root of its second correction, two a step."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var r = torch_adam_element[False](
            a[unsafe_offset=item], b[unsafe_offset=item], c[unsafe_offset=item], e[unsafe_offset=item], True, d[unsafe_offset=NA_DECAY],
            d[unsafe_offset=NA_DECAY_MUL], d[unsafe_offset=NA_BETA1], d[unsafe_offset=NA_C1], d[unsafe_offset=NA_BETA2], d[unsafe_offset=NA_C2],
            d[unsafe_offset=NA_LEN + 2 * k + 1], d[unsafe_offset=NA_EPS], d[unsafe_offset=NA_LEN + 2 * k])
        a[unsafe_offset=item] = r[0]
        c[unsafe_offset=item] = r[1]
        e[unsafe_offset=item] = r[2]


struct ZeroCell(CdeCell):
    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        h[unsafe_offset=item] = Float32(0)


struct FirstWeightCell(CdeCell):
    """Weight item before any step: uniform in (-w, w), w = 1 / root(the inputs of its layer), as a linear layer begins; d the four layers'
    w. The draw is word item of the seed's stream, whatever the other weights are."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var layer = 0
        if item >= _np(p, NP_WIDTH) * (_np(p, NP_N) + 1):
            layer = 1
        if item >= _np(p, NP_FIELD):
            layer = 2
        if item >= _np(p, NP_FIELD) + _np(p, NP_N) * (_np(p, NP_C) + 1):
            layer = 3
        var reach = d[unsafe_offset=layer]
        var stream = rs_stream_words(bitcast[DType.uint32](p[unsafe_offset=NP_SEED]), bitcast[DType.uint32](p[unsafe_offset=NP_SEED + 1]),
                                     UInt32(0), UInt32(0))
        h[unsafe_offset=item] = rs_uniform_at(stream, UInt64(item), -reach, pk_m(Float32(2), reach))
