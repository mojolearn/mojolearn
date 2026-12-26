# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FUSED PASSES of one BernoulliRBM step (audit w743a, 2026-12-23; x_decomp/rbm_run.mojo has the step): the cell of
each, one body for the host's loops (x_decomp/rbm_host.mojo) and the GPU's kernels (x_decomp/rbm_device.mojo). A draw is
made in the pass that compares with it: draw i of a stream is a pure function of seed, stream and i (`rand_cell`).

THE PHASES of the table's XD_RBM_PHASE (x_decomp/descriptor_schema.mojo) and their operands, in order:
  RBM_PHASE_VISIBLE     [v_act (batch x d), visible, v_neg]              v_neg = 1[u < sigmoid(v_act + visible)]
  RBM_PHASE_HIDDEN      [h_act (batch x k), hidden, h_neg, chain]        h_neg = sigmoid(h_act + hidden),
                                                                         chain = 1[u < h_neg]
  RBM_PHASE_WEIGHTS     [weights, positive, negative, weights']          weights' = weights + rate (positive - negative)
  RBM_PHASE_INTERCEPTS  [h_pos, h_neg, v_pos, v_neg, hidden, visible, hidden', visible', parts]
                        each intercept + rate (its column's sum over the batch's rows less the chain's)
  RBM_PHASE_SAMPLE      [v_act (batch x d), visible, answer]             RBM_PHASE_VISIBLE's samples as bytes 0 / 1, four
                                                                         a word (gibbs' answer, never read as numbers)
  RBM_PHASE_LOGISTIC    [act (rows x k), hidden, answer]                 answer = sigmoid(act + hidden)
  RBM_PHASE_TURN        [v (rows x d), place (rows), turned, change]     turned = 1 - v at the column the row's place
                                                                         falls in, else v; change = turned - v
  RBM_PHASE_RISE        [before (rows x k), hidden, answer, after]       answer = softplus(after + hidden)
                                                                         - softplus(before + hidden)
  RBM_PHASE_SCORE       [rise (rows), pull (rows), answer]               answer = -d softplus(rise + pull)
The last four were codes of the elementwise kernel every x_decomp family launches, whose formula is chosen at run time:
three more float formulas in each of its launches (audit w761). They are passes of this estimator's own.
A column's sum is one chain a block of FOLD_BLOCK rows, the batch's rows and then the chain's taken off, and the blocks'
partials ascending; `parts` holds the partials, `rbm_blocks` x (k + d)."""
from checks.numerics import ftz, identical_mul_add, identical_sigmoid, identical_softplus
from x_decomp.cells import FOLD_BLOCK, F32Ptr, add, mul, rand_cell, sub

comptime RBM_PHASE_VISIBLE = 0
comptime RBM_PHASE_HIDDEN = 1
comptime RBM_PHASE_WEIGHTS = 2
comptime RBM_PHASE_INTERCEPTS = 3
comptime RBM_PHASE_SAMPLE = 4
comptime RBM_PHASE_LOGISTIC = 5
comptime RBM_PHASE_TURN = 6
comptime RBM_PHASE_RISE = 7
comptime RBM_PHASE_SCORE = 8
#: a packed answer's words
comptime RbmU32 = MutPointer[UInt32, MutAnyOrigin]
#: operand words of XD_RBM_PHASE (a phase leaves those it does not name 0)
comptime RBM_PHASE_OPERANDS = 9


@always_inline
def rbm_blocks(rows: Int, batch: Int) -> Int:
    """The blocks a column's sum is cut into: a function of the sizes only."""
    return max((max(rows, batch) + FOLD_BLOCK - 1) // FOLD_BLOCK, 1)


@always_inline
def _visible_on(act: F32Ptr, visible: F32Ptr, i: Int, d: Int, seed: UInt32, stream: UInt32) -> Bool:
    var p = ftz(identical_sigmoid(add(act.unsafe_load(i), visible.unsafe_load(i % d))))
    return rand_cell(i, seed, stream, 0) < p


@always_inline
def rbm_visible_cell(act: F32Ptr, visible: F32Ptr, v_neg: F32Ptr, i: Int, d: Int, seed: UInt32, stream: UInt32):
    v_neg.unsafe_store(i, Float32(1.0) if _visible_on(act, visible, i, d, seed, stream) else Float32(0.0))


@always_inline
def rbm_sample_word(act: F32Ptr, visible: F32Ptr, answer: RbmU32, w: Int, cells: Int, d: Int, seed: UInt32,
                    stream: UInt32):
    """Word w of the packed samples: cells 4 w .. 4 w + 3, one byte each from the low byte up."""
    var word = UInt32(0)
    for q in range(4):  # small-loop(the word's bytes)
        var i = 4 * w + q
        if i < cells and _visible_on(act, visible, i, d, seed, stream):
            word |= UInt32(1) << UInt32(8 * q)
    answer.unsafe_store(w, word)


@always_inline
def rbm_hidden_cell(act: F32Ptr, hidden: F32Ptr, h_neg: F32Ptr, chain: F32Ptr, i: Int, k: Int, seed: UInt32,
                    stream: UInt32):
    var p = ftz(identical_sigmoid(add(act.unsafe_load(i), hidden.unsafe_load(i % k))))
    h_neg.unsafe_store(i, p)
    chain.unsafe_store(i, Float32(1.0) if rand_cell(i, seed, stream, 0) < p else Float32(0.0))


@always_inline
def rbm_weight_cell(weights: F32Ptr, positive: F32Ptr, negative: F32Ptr, dst: F32Ptr, i: Int, rate: Float32):
    var change = sub(positive.unsafe_load(i), negative.unsafe_load(i))
    dst.unsafe_store(i, ftz(identical_mul_add(rate, change, ftz(weights.unsafe_load(i)))))


@always_inline
def rbm_column_part(pos: F32Ptr, neg: F32Ptr, j: Int, width: Int, b: Int, rows: Int, batch: Int) -> Float32:
    """Block b of column j's sum over the rows of `pos` less that over the rows of `neg`."""
    var acc = Float32(0)
    for i in range(b * FOLD_BLOCK, min((b + 1) * FOLD_BLOCK, rows)):  # the block's rows of the batch
        acc = add(acc, pos.unsafe_load(i * width + j))
    for i in range(b * FOLD_BLOCK, min((b + 1) * FOLD_BLOCK, batch)):  # the block's rows of the chain
        acc = sub(acc, neg.unsafe_load(i * width + j))
    return acc


@always_inline
def rbm_parts_sum(parts: F32Ptr, u: Int, width: Int, blocks: Int) -> Float32:
    var acc = parts.unsafe_load(u)
    for b in range(1, blocks):  # the blocks' partials, ascending
        acc = add(acc, parts.unsafe_load(b * width + u))
    return acc


@always_inline
def rbm_intercept_cell(source: F32Ptr, dst: F32Ptr, j: Int, change: Float32, rate: Float32):
    dst.unsafe_store(j, ftz(identical_mul_add(rate, change, ftz(source.unsafe_load(j)))))


@always_inline
def rbm_logistic_cell(act: F32Ptr, hidden: F32Ptr, dst: F32Ptr, i: Int, k: Int):
    dst.unsafe_store(i, ftz(identical_sigmoid(add(act.unsafe_load(i), hidden.unsafe_load(i % k)))))


@always_inline
def rbm_turn_cell(v: F32Ptr, place: F32Ptr, turned: F32Ptr, change: F32Ptr, i: Int, d: Int):
    """The row's place z falls in column j when j <= z < j + 1."""
    var x = ftz(v.unsafe_load(i))
    var r = i // d
    var column = Float32(i - r * d)
    var z = place.unsafe_load(r)
    var t = sub(Float32(1), x) if (column <= z and z < column + Float32(1)) else x
    turned.unsafe_store(i, t)
    change.unsafe_store(i, sub(t, x))


@always_inline
def rbm_rise_cell(before: F32Ptr, hidden: F32Ptr, dst: F32Ptr, after: F32Ptr, i: Int, k: Int):
    var shift = hidden.unsafe_load(i % k)
    var high = ftz(identical_softplus(add(after.unsafe_load(i), shift)))
    var low = ftz(identical_softplus(add(before.unsafe_load(i), shift)))
    dst.unsafe_store(i, sub(high, low))


@always_inline
def rbm_score_cell(rise: F32Ptr, pull: F32Ptr, dst: F32Ptr, i: Int, d: Int):
    var fall = add(rise.unsafe_load(i), pull.unsafe_load(i))
    dst.unsafe_store(i, mul(ftz(identical_softplus(fall)), -Float32(d)))
