# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""BernoulliRBM's RUN over the typed x_decomp kit (lane w743, 2026-12-23; scikit-learn 1.9.1
sklearn/neural_network/_rbm.py): persistent contrastive divergence, the hidden probabilities, one Gibbs step and the
pseudo-likelihood. The member (decomposition/xdecomp_member.mojo, kind 22) calls these on the matrices it holds.

ONE STEP of a batch V (`rbm_step`), scikit-learn's `_fit` statement for statement:
  h_pos = sigmoid(V W' + ch); v_neg = 1[u < sigmoid(H W + cv)]; h_neg = sigmoid(v_neg W' + ch);
  W += lr / rows (h_pos' V - h_neg' v_neg), and the two intercepts by the column sums' differences;
  H = 1[u < h_neg], the chain the next step starts from.
Ten launches on the route's column, in float32: the five products are the kit's GEMM, and what is left is
one fused pass a phase (XD_RBM_PHASE, x_decomp/rbm_cells.mojo): h_pos, the visible samples with their draws, the
chain's probabilities with the next chain, the weights, and both intercepts (audit w743a: the last four were fifteen
launches; a GPU run of several batches gathers each into its own buffer first, one launch more). A step waits for nothing and reads nothing back.

THE DRAWS are the kit's counter stream (`rand_cell`: draw i of a stream is a pure function of seed, stream and i), so
no draw depends on the column, the thread or the batch before it. The streams of one seed: 0 the starting weights,
2 t + 1 the visible and 2 t + 2 the hidden draws of step t (a Gibbs step takes a step's number too), and
RBM_STREAM_FLIP the feature `score_samples` turns over in each row.

THE STEP'S BUFFERS are made once before the loop and written in place of nothing: each parameter has two buffers, one
read and one written, swapped a step. No allocation inside the loop but the kit call's own word lists. No Python."""
from x_decomp.cells import OP_MINS, OP_SCALE
from x_decomp.decomp_kit_run import DK_TAKE_ROWS, DKit
from x_decomp.descriptor_schema import XD_DEV_GEMM, XD_GEMM, XD_RBM_PHASE
from x_decomp.rbm_cells import (
    RBM_PHASE_HIDDEN, RBM_PHASE_INTERCEPTS, RBM_PHASE_LOGISTIC, RBM_PHASE_RISE, RBM_PHASE_SAMPLE, RBM_PHASE_SCORE,
    RBM_PHASE_TURN, RBM_PHASE_VISIBLE, RBM_PHASE_WEIGHTS, rbm_blocks,
)

#: a uniform and a normal draw of the kit's stream (`rand_cell`'s kinds)
comptime _UNIFORM = 0
comptime _NORMAL = 1

comptime RBM_STREAM_FLIP = 0xFFFFFFFF
#: the standard deviation of the starting weights
comptime RBM_START_SCALE = 0.01


struct RbmModel(Copyable, Movable):
    """The kit matrices of a model: components_ (k x d), the hidden and the visible intercept (rows), the chain's
    hidden samples (batch_size x k), and the steps taken."""
    var weights: Int
    var hidden: Int
    var visible: Int
    var chain: Int
    var steps: Int

    def __init__(out self, weights: Int, hidden: Int, visible: Int, chain: Int, steps: Int):
        self.weights = weights
        self.hidden = hidden
        self.visible = visible
        self.chain = chain
        self.steps = steps


def _output(mut kit: DKit, rows: Int, cols: Int) raises -> Int:
    """A matrix to be written on the route's column."""
    if kit.resident:
        return kit.device_output(rows, cols)
    return kit.zeros(rows, cols)


def _word(mut kit: DKit, a: Int) raises -> Int:
    """Matrix a as an operand of the route's column: its pool id, or its host address."""
    return kit.device(a) if kit.resident else kit.at(a)


# ---------------------------------------------------------------- the operations, on operand words


def _gemm(kit: DKit, a: Int, b: Int, dst: Int, m: Int, k: Int, n: Int, ta: Bool, tb: Bool) raises:
    if kit.resident:
        _ = kit.xd(XD_DEV_GEMM, List[Int](), [a, b, dst, m, k, n, Int(ta), Int(tb)], List[Float64]())
    else:
        _ = kit.xd(XD_GEMM, [a, b, dst], [m, k, n, Int(ta), Int(tb)], List[Float64]())


def _phase(kit: DKit, w: RbmWork, phase: Int, rows: Int, a: Int, b: Int, c: Int, e: Int, seed: Int = 0,
           stream: Int = 0, rate: Float64 = 0.0) raises:
    """One fused pass of up to four operands (x_decomp/rbm_cells.mojo THE PHASES), on either column."""
    _ = kit.xd(XD_RBM_PHASE, List[Int](), [phase, a, b, c, e, 0, 0, 0, 0, 0, rows, w.batch, w.k, w.d, seed, stream],
               [rate])


# ---------------------------------------------------------------- the training


struct RbmWork(Movable):
    """The operand words of one training run: the parameters' two sides and the step's buffers."""
    var d: Int
    var k: Int
    var batch: Int
    # [side 0, side 1] of each parameter
    var weights: List[Int]
    var hidden: List[Int]
    var visible: List[Int]
    var chain: List[Int]
    var act_hidden: Int
    var act_visible: Int
    var h_pos: Int
    var h_neg: Int
    var v_neg: Int
    var positive: Int
    var negative: Int
    var parts: Int

    def __init__(out self, mut kit: DKit, d: Int, k: Int, batch: Int, rows: Int, sides: List[Int]) raises:
        """`rows` the most rows a batch holds; `sides` the matrices [weights, hidden, visible, chain] of side 0, then
        of side 1."""
        self.d = d
        self.k = k
        self.batch = batch
        self.weights = [_word(kit, sides[0]), _word(kit, sides[4])]
        self.hidden = [_word(kit, sides[1]), _word(kit, sides[5])]
        self.visible = [_word(kit, sides[2]), _word(kit, sides[6])]
        self.chain = [_word(kit, sides[3]), _word(kit, sides[7])]
        var most = max(rows, batch)
        self.act_hidden = _word(kit, _output(kit, most, k))
        self.act_visible = _word(kit, _output(kit, batch, d))
        self.h_pos = _word(kit, _output(kit, rows, k))
        self.h_neg = _word(kit, _output(kit, batch, k))
        self.v_neg = _word(kit, _output(kit, batch, d))
        self.positive = _word(kit, _output(kit, k, d))
        self.negative = _word(kit, _output(kit, k, d))
        self.parts = _word(kit, _output(kit, rbm_blocks(rows, batch), k + d))


def rbm_step(kit: DKit, w: RbmWork, side: Int, v: Int, rows: Int, learning_rate: Float64, seed: Int, step: Int) raises:
    """One step (module note) on the batch at operand word `v`, rows x d: reads the parameters of `side`, writes those
    of the other."""
    var d = w.d
    var k = w.k
    var batch = w.batch
    var to = 1 - side
    var rate = learning_rate / Float64(rows)
    var weights = w.weights[side]
    var hidden = w.hidden[side]
    _gemm(kit, v, weights, w.act_hidden, rows, d, k, False, True)
    _phase(kit, w, RBM_PHASE_LOGISTIC, rows, w.act_hidden, hidden, w.h_pos, 0)
    # the chain: visible samples of the hidden ones the step before left, and their hidden probabilities
    _gemm(kit, w.chain[side], weights, w.act_visible, batch, k, d, False, False)
    _phase(kit, w, RBM_PHASE_VISIBLE, rows, w.act_visible, w.visible[side], w.v_neg, 0, seed, 2 * step + 1)
    # ... and the hidden samples the next step starts from, drawn with them
    _gemm(kit, w.v_neg, weights, w.act_hidden, batch, d, k, False, True)
    _phase(kit, w, RBM_PHASE_HIDDEN, rows, w.act_hidden, hidden, w.h_neg, w.chain[to], seed, 2 * step + 2)
    # the update
    _gemm(kit, w.h_pos, v, w.positive, k, rows, d, True, False)
    _gemm(kit, w.h_neg, w.v_neg, w.negative, k, batch, d, True, False)
    _phase(kit, w, RBM_PHASE_WEIGHTS, rows, weights, w.positive, w.negative, w.weights[to], rate=rate)
    _ = kit.xd(XD_RBM_PHASE, List[Int](),
               [RBM_PHASE_INTERCEPTS, w.h_pos, w.h_neg, v, w.v_neg, hidden, w.visible[side], w.hidden[to],
                w.visible[to], w.parts, rows, batch, k, d, 0, 0], [rate])


def rbm_start(mut kit: DKit, k: Int, d: Int, batch: Int, seed: Int) raises -> RbmModel:
    """A model before its first step: weights drawn from a normal of deviation 0.01, zero intercepts and chain."""
    return RbmModel(kit.ew(OP_SCALE, kit.rand(k, d, seed, 0, _NORMAL), scalar=RBM_START_SCALE), kit.zeros(1, k),
                    kit.zeros(1, d), kit.zeros(batch, k), 0)


def rbm_train(mut kit: DKit, x: Int, model: RbmModel, passes: Int, whole: Bool, learning_rate: Float64,
              seed: Int) raises -> RbmModel:
    """`passes` passes over the rows of x in order, in batches of the chain's rows (scikit-learn's gen_even_slices:
    each batch_size rows, the last the rest), or with `whole` every row as one batch (partial_fit). Serial over the
    batches by nature: a step starts from the parameters and the chain the one before left. From the second step on the
    model's own matrices are written too: a caller that lends its state's words (partial_fit) asks one step."""
    var n = kit.nrows(x)
    var d = kit.ncols(x)
    var k = kit.nrows(model.weights)
    var batch = kit.nrows(model.chain)
    var size = n if whole else batch
    var batches = 1 if whole else (n + batch - 1) // batch
    if passes < 1:
        return model.copy()
    var sides: List[Int] = [model.weights, model.hidden, model.visible, model.chain]
    sides.append(_output(kit, k, d))
    sides.append(_output(kit, 1, k))
    sides.append(_output(kit, 1, d))
    sides.append(_output(kit, batch, k))
    var work = RbmWork(kit, d, k, batch, min(size, n), sides)
    var source = _word(kit, x)
    # a GPU reads a batch through its own buffer, gathered on the device; the host reads it in place
    var gathered = -1
    var places = -1
    if kit.resident and batches > 1:
        gathered = _word(kit, _output(kit, size, d))
        places = _word(kit, kit.indices(0, size))
    var side = 0
    var step = model.steps
    for _ in range(passes):  # driver-loop: over the passes
        for b in range(batches):  # driver-loop: over the batches of one pass
            var start = b * size
            var rows = min(size, n - start)
            var v = source
            if gathered >= 0:
                v = gathered
                kit.dev_move(source, places, gathered,
                             [DK_TAKE_ROWS, rows * d, d, start, 0, 1, 0, n * d, rows * d, rows])
            elif start > 0:
                v = source + 4 * start * d
            rbm_step(kit, work, side, v, rows, learning_rate, seed, step)
            side = 1 - side
            step += 1
    if kit.resident and step - model.steps > 1:
        for j in range(4):  # small-loop(the four parameters)
            kit.wrote_device(sides[j])  # side 0 was written on the device: its host words, if any, are stale
    return RbmModel(sides[4 * side], sides[4 * side + 1], sides[4 * side + 2], sides[4 * side + 3], step)


# ---------------------------------------------------------------- the queries


def _rows_phase(mut kit: DKit, phase: Int, a: Int, b: Int, c: Int, e: Int, rows: Int, k: Int, d: Int) raises:
    """One pass of a query over the kit matrices a, b, c and e (-1: the phase names three), on either column."""
    var words: List[Int] = [phase, _word(kit, a), _word(kit, b), _word(kit, c), 0, 0, 0, 0, 0, 0, rows, rows, k, d, 0,
                            0]
    if e >= 0:
        words[4] = _word(kit, e)
    _ = kit.xd(XD_RBM_PHASE, List[Int](), words, [0.0])


def rbm_hidden(mut kit: DKit, x: Int, weights: Int, hidden: Int) raises -> Int:
    """P(h = 1 | v) of each row of x: sigmoid(x W' + ch), rows x k. One product and one pass."""
    var n = kit.nrows(x)
    var k = kit.nrows(weights)
    if n < 1:
        return kit.zeros(0, k)
    var act = kit.mm(x, weights, tb=True)
    var answer = _output(kit, n, k)
    _rows_phase(kit, RBM_PHASE_LOGISTIC, act, hidden, answer, -1, n, k, kit.ncols(x))
    return answer


def rbm_gibbs(mut kit: DKit, x: Int, weights: Int, hidden: Int, visible: Int, seed: Int, step: Int) raises -> Int:
    """One Gibbs step from the visible rows of x: hidden samples, then visible ones. The answer's rows x d cells are
    bytes, 0 or 1, four a word (RBM_PHASE_SAMPLE): a matrix of `rbm_gibbs_words` words, to be copied and never read as
    float32. Two products and two fused passes."""
    var n = kit.nrows(x)
    var d = kit.ncols(x)
    var k = kit.nrows(weights)
    var act = _word(kit, kit.mm(x, weights, tb=True))
    var on = _output(kit, n, k)
    var p = _word(kit, _output(kit, n, k))
    _ = kit.xd(XD_RBM_PHASE, List[Int](), [RBM_PHASE_HIDDEN, act, _word(kit, hidden), p, _word(kit, on), 0, 0, 0, 0, 0,
                                           n, n, k, d, seed, 2 * step + 2], [0.0])
    var pull = _word(kit, kit.mm(on, weights))
    var answer = _output(kit, 1, rbm_gibbs_words(n, d))
    _ = kit.xd(XD_RBM_PHASE, List[Int](), [RBM_PHASE_SAMPLE, pull, _word(kit, visible), _word(kit, answer), 0, 0, 0, 0,
                                           0, 0, n, n, k, d, seed, 2 * step + 1], [0.0])
    return answer


def rbm_gibbs_words(rows: Int, d: Int) -> Int:
    """The words of `rbm_gibbs`' answer: a byte a cell."""
    return (rows * d + 3) // 4


def rbm_pseudo_likelihood(mut kit: DKit, x: Int, weights: Int, hidden: Int, visible: Int, seed: Int) raises -> Int:
    """scikit-learn's score_samples, rows x 1: with one drawn feature of each row turned over, d times the logarithm
    of the logistic function of the rise in free energy, -d log(1 + exp(F(v) - F(v~))). The two free energies'
    difference is taken term by term, before the sums, so the terms they share cancel exactly."""
    var n = kit.nrows(x)
    var d = kit.ncols(x)
    var k = kit.nrows(weights)
    if n < 1:
        return kit.zeros(0, 1)
    # the place u d of a uniform u falls in column floor(u d); held below d, which the product may round to
    var place = kit.ew(OP_MINS, kit.ew(OP_SCALE, kit.rand(n, 1, seed, RBM_STREAM_FLIP, _UNIFORM), scalar=Float64(d)),
                       scalar=Float64(d) - 0.5)
    var turned = _output(kit, n, d)
    var change = _output(kit, n, d)
    _rows_phase(kit, RBM_PHASE_TURN, x, place, turned, change, n, k, d)
    var before = kit.mm(x, weights, tb=True)
    var after = kit.mm(turned, weights, tb=True)
    var rise = _output(kit, n, k)
    _rows_phase(kit, RBM_PHASE_RISE, before, hidden, rise, after, n, k, d)
    var fall = kit.rowsum(rise)
    var pull = kit.mm(change, visible, tb=True)
    var answer = _output(kit, n, 1)
    _rows_phase(kit, RBM_PHASE_SCORE, fall, pull, answer, -1, n, k, d)
    return answer
