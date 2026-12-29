# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SAGEConv's LSTM aggregation, forward and backward, on either executor (lane w1088; what it computes, and the two graph steps:
x_cnn/sage_lstm.mojo). The LSTM is the library's one recurrent layer (autograd/rules_recurrent.mojo: the input projection
RNN_LINEAR, then the recurrence RNN_LAYER, the scan or the per-step chain by the family's own rule), over a padded batch of
n sequences of T steps.

THE STATE a forward leaves and the backward reads (`sage_lstm_state_words`; nothing of the forward runs again), nd = n d:
the padded batch (T, n, d); the input projection and the step projections (T, n, 4d) each; the gates (T, n, 4d); the hidden
and the cell states (T + 1, n, d) each. The backward overwrites none of it.

THE WEIGHTS are one block in torch's layouts and gate order (input, forget, cell, output): weight_ih_l0 (4d, d),
weight_hh_l0 (4d, d), bias_ih_l0 (4d), bias_hh_l0 (4d); their gradient is a block of the same form.

COST: forward one gather, the projection, the recurrence and one copy; backward the layer's launches and one fold. Nothing
is launched per node or per edge. Memory grows with n T, as PyTorch Geometric's padded batch does."""
from autograd.kernels.recurrent import wgrad_block
from autograd.rules_recurrent import (
    RNN_INPUT_BIAS_IN_GX, RNN_LAYER, RNN_LINEAR, RecurrentRules, layer_saved, linear_saved, rnn_layer, rnn_linear,
)
from autograd.tape import Tape
from sequence.exec_trait import Exec
from sequence.ops import CELL_LSTM, FP, OP_COPY, Args
from sequence.recurrent import SEQ_WGRAD_BLOCKED, WGRAD_IDN_SCRATCH, Work, fill
from x_cnn.ops import IP
from x_cnn.sage_lstm import SageLstmColumn


@fieldwise_init
struct _State(ImplicitlyCopyable, Movable):
    """The state's arrays."""
    var batch: FP
    var gx: FP
    var gh: FP
    var act: FP
    var hall: FP
    var call: FP


@always_inline
def _state_of(state: FP, n: Int, d: Int, steps: Int) -> _State:
    var rows = steps * n * d
    var states = rows + n * d
    var gx = state.unsafe_offset(rows)
    var gh = gx.unsafe_offset(4 * rows)
    var act = gh.unsafe_offset(4 * rows)
    var hall = act.unsafe_offset(4 * rows)
    return _State(state, gx, gh, act, hall, hall.unsafe_offset(states))


def _copy[E: Exec](mut ex: E, dst: FP, src: FP, count: Int) raises:
    var a = Args()
    a.p0 = src
    a.p1 = dst
    ex.launch[OP_COPY](a, count)


def sage_lstm_forward[E: Exec, C: SageLstmColumn](
    mut ex: E, mut column: C, x: FP, weights: FP, csr: IP, state: FP, aggregate: FP, n: Int, d: Int, steps: Int,
) raises:
    """The aggregate (n, d) of the rows x (n, d) over the forward CSR, and the state. All executor memory."""
    var s = _state_of(state, n, d, steps)
    column.pad(x, s.batch, csr, n, d, steps)
    var tape = Tape()
    tape.no_grad()
    var one = tape.reserve(ex, 1)  # the backward's buffers, which a forward does not read
    var w = Work(s.gx, s.gh, s.act, s.hall, s.call, one, one, one, one, one, one)
    var g = 4 * d
    var b_ih = weights.unsafe_offset(2 * g * d)
    var batch = tape.variable(ex, s.batch, steps * n, d, False)
    var gx = rnn_linear(tape, ex, batch, tape.variable(ex, weights, g, d, False), tape.variable(ex, b_ih, 1, g, False),
                        s.gx, RNN_INPUT_BIAS_IN_GX, True, False, w)
    _ = rnn_layer(tape, ex, gx, tape.variable(ex, weights.unsafe_offset(g * d), g, d, False),
                  tape.variable(ex, b_ih.unsafe_offset(g), 1, g, False), b_ih, CELL_LSTM, steps, n, w, 0)
    _copy(ex, aggregate, s.hall.unsafe_offset(steps * n * d), n * d)
    tape.release(ex)


def sage_lstm_backward[E: Exec, C: SageLstmColumn](
    mut ex: E, mut column: C, weights: FP, csr_f: IP, csr_t: IP, state: FP, upstream: FP, dx: FP, dweights: FP, n: Int,
    d: Int, steps: Int,
) raises:
    """dx (n, d) and the weights' gradient from the aggregate's gradient `upstream` (n, d) and the forward's state, the
    CSR both ways. All executor memory."""
    var s = _state_of(state, n, d, steps)
    var rows = steps * n
    var nd = n * d
    var g = 4 * d
    # the gradient of the layer's outputs: the last step's rows alone (`alloc` gives zeros)
    var outputs = ex.alloc(rows * d)
    _copy(ex, outputs.unsafe_offset(nd * (steps - 1)), upstream, nd)
    var tape = Tape()
    var one = tape.reserve(ex, 1)
    fill(ex, one, 1, Float32(1.0))
    var split = one
    comptime if SEQ_WGRAD_BLOCKED:
        # the blocks' partials of the largest weight gradient, (4d, d) (autograd/kernels/recurrent.mojo wgrad_blocked)
        var block = wgrad_block(rows)
        split = tape.reserve(ex, min(WGRAD_IDN_SCRATCH, ((rows + block - 1) // block) * g * d))
    var w = Work(s.gx, s.gh, s.act, s.hall, s.call, tape.reserve(ex, rows * g), tape.reserve(ex, nd),
                 tape.reserve(ex, nd), tape.reserve(ex, nd), one, split)
    var dbatch = tape.reserve(ex, rows * d)
    # the forward's two operations, recorded over what it stored
    var b_at = 2 * g * d
    var batch = tape.variable_into(ex, s.batch, dbatch, rows, d)
    var w_ih = tape.variable_into(ex, weights, dweights, g, d)
    var w_hh = tape.variable_into(ex, weights.unsafe_offset(g * d), dweights.unsafe_offset(g * d), g, d)
    var b_ih = tape.variable_into(ex, weights.unsafe_offset(b_at), dweights.unsafe_offset(b_at), 1, g)
    var b_hh = tape.variable_into(ex, weights.unsafe_offset(b_at + g), dweights.unsafe_offset(b_at + g), 1, g)
    var gx = tape.custom(ex, [batch, w_ih, b_ih], s.gx, rows, g, RNN_LINEAR,
                         linear_saved(w, 0, rows, rows, True, True))
    var y = tape.custom_into(ex, [gx, w_hh, b_hh], s.hall.unsafe_offset(nd), outputs, rows, d, RNN_LAYER,
                             layer_saved(w, 0, CELL_LSTM, steps, n, False))
    tape.backward_with_rules(ex, y, tape.variable(ex, outputs, rows, d, False), RecurrentRules())
    column.fold(dbatch, dx, csr_f, csr_t, n, d)
    tape.release(ex)
    ex.free(outputs)
