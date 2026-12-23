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
Every product is the kit's GEMM and every other line one elementwise launch (x_decomp/cells.mojo OP_SIGMOID_ADD,
OP_DRAW_SIGMOID, OP_DRAW), on the route's column, in float32.

THE DRAWS are the kit's counter stream (`rand_cell`: draw i of a stream is a pure function of seed, stream and i), so
no draw depends on the column, the thread or the batch before it. The streams of one seed: 0 the starting weights,
2 t + 1 the visible and 2 t + 2 the hidden draws of step t (a Gibbs step takes a step's number too), and
RBM_STREAM_FLIP the feature `score_samples` turns over in each row.

THE STEP'S BUFFERS are made once before the loop and written in place of nothing: each parameter has two buffers, one
read and one written, swapped a step. No allocation inside the loop but the kit call's own word lists. No Python."""
from x_decomp.cells import (
    OP_ADD, OP_AXPY, OP_DRAW, OP_DRAW_SIGMOID, OP_FLIP_AT, OP_MINS, OP_SCALE, OP_SIGMOID_ADD, OP_SOFTPLUS_ADD, OP_SUB,
)
from x_decomp.decomp_kit_run import DK_TAKE_ROWS, DKit
from x_decomp.descriptor_schema import (
    XD_COLSUM, XD_DEV_COLSUM, XD_DEV_EW, XD_DEV_GEMM, XD_DEV_RAND, XD_EW, XD_GEMM, XD_RAND,
)

#: a uniform and a normal draw of the kit's stream (`rand_cell`'s kinds)
comptime _UNIFORM = 0
comptime _NORMAL = 1
#: the broadcast modes of the elementwise operation (x_decomp/cells.mojo `bidx`)
comptime _FULL = 0
comptime _ROW = 1
comptime _ONE = 3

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


def _ew(kit: DKit, op: Int, a: Int, b: Int, b_mode: Int, b_count: Int, c: Int, c_mode: Int, c_count: Int, dst: Int,
        count: Int, width: Int, scalar: Float64 = 0.0) raises:
    if kit.resident:
        _ = kit.xd(XD_DEV_EW, List[Int](), [a, b, c, dst, op, count, width, b_count, b_mode, c_count, c_mode],
                   [scalar])
    else:
        _ = kit.xd(XD_EW, [a, b, c, dst], [op, count, width, b_count, b_mode, c_count, c_mode], [scalar])


def _colsum(kit: DKit, a: Int, dst: Int, rows: Int, cols: Int) raises:
    if kit.resident:
        _ = kit.xd(XD_DEV_COLSUM, List[Int](), [a, dst, rows, cols], List[Float64]())
    else:
        _ = kit.xd(XD_COLSUM, [a, dst], [rows, cols], List[Float64]())


def _rand(kit: DKit, dst: Int, count: Int, seed: Int, stream: Int, kind: Int) raises:
    if kit.resident:
        _ = kit.xd(XD_DEV_RAND, List[Int](), [dst, count, seed, stream, kind], List[Float64]())
    else:
        _ = kit.xd(XD_RAND, [dst], [count, seed, stream, kind], List[Float64]())


# ---------------------------------------------------------------- the training


struct RbmWork(Movable):
    """The operand words of one training run: the parameters' two sides and the step's buffers."""
    var d: Int
    var k: Int
    var batch: Int
    var one: Int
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
    var draws_visible: Int
    var draws_hidden: Int
    var positive: Int
    var negative: Int
    var change: Int
    var sum_a: Int
    var sum_b: Int
    var sum_change: Int

    def __init__(out self, mut kit: DKit, d: Int, k: Int, batch: Int, rows: Int, sides: List[Int]) raises:
        """`rows` the most rows a batch holds; `sides` the matrices [weights, hidden, visible, chain] of side 0, then
        of side 1."""
        self.d = d
        self.k = k
        self.batch = batch
        self.one = kit.dev_one() if kit.resident else kit.at(kit.one_host)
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
        self.draws_visible = _word(kit, _output(kit, batch, d))
        self.draws_hidden = _word(kit, _output(kit, batch, k))
        self.positive = _word(kit, _output(kit, k, d))
        self.negative = _word(kit, _output(kit, k, d))
        self.change = _word(kit, _output(kit, k, d))
        self.sum_a = _word(kit, _output(kit, 1, max(k, d)))
        self.sum_b = _word(kit, _output(kit, 1, max(k, d)))
        self.sum_change = _word(kit, _output(kit, 1, max(k, d)))


def _intercept_step(kit: DKit, w: RbmWork, positive: Int, rows: Int, negative: Int, width: Int, source: Int, dst: Int,
                    rate: Float64) raises:
    """dst = source + rate (the column sums of `positive`, rows x width, less those of `negative`)."""
    _colsum(kit, positive, w.sum_a, rows, width)
    _colsum(kit, negative, w.sum_b, w.batch, width)
    _ew(kit, OP_SUB, w.sum_a, w.sum_b, _FULL, width, w.one, _ONE, 1, w.sum_change, width, width)
    _ew(kit, OP_AXPY, source, w.sum_change, _FULL, width, w.one, _ONE, 1, dst, width, width, rate)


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
    _ew(kit, OP_SIGMOID_ADD, w.act_hidden, hidden, _ROW, k, w.one, _ONE, 1, w.h_pos, rows * k, k)
    # the chain: visible samples of the hidden ones the step before left, and their hidden probabilities
    _rand(kit, w.draws_visible, batch * d, seed, 2 * step + 1, _UNIFORM)
    _gemm(kit, w.chain[side], weights, w.act_visible, batch, k, d, False, False)
    _ew(kit, OP_DRAW_SIGMOID, w.draws_visible, w.act_visible, _FULL, batch * d, w.visible[side], _ROW, d, w.v_neg,
        batch * d, d)
    _gemm(kit, w.v_neg, weights, w.act_hidden, batch, d, k, False, True)
    _ew(kit, OP_SIGMOID_ADD, w.act_hidden, hidden, _ROW, k, w.one, _ONE, 1, w.h_neg, batch * k, k)
    # the update
    _gemm(kit, w.h_pos, v, w.positive, k, rows, d, True, False)
    _gemm(kit, w.h_neg, w.v_neg, w.negative, k, batch, d, True, False)
    _ew(kit, OP_SUB, w.positive, w.negative, _FULL, k * d, w.one, _ONE, 1, w.change, k * d, d)
    _ew(kit, OP_AXPY, weights, w.change, _FULL, k * d, w.one, _ONE, 1, w.weights[to], k * d, d, rate)
    _intercept_step(kit, w, w.h_pos, rows, w.h_neg, k, hidden, w.hidden[to], rate)
    _intercept_step(kit, w, v, rows, w.v_neg, d, w.visible[side], w.visible[to], rate)
    # the chain's next hidden samples
    _rand(kit, w.draws_hidden, batch * k, seed, 2 * step + 2, _UNIFORM)
    _ew(kit, OP_DRAW, w.draws_hidden, w.h_neg, _FULL, batch * k, w.one, _ONE, 1, w.chain[to], batch * k, k)


def rbm_start(mut kit: DKit, k: Int, d: Int, batch: Int, seed: Int) raises -> RbmModel:
    """A model before its first step: weights drawn from a normal of deviation 0.01, zero intercepts and chain."""
    var drawn = _output(kit, k, d)
    var words = _word(kit, drawn)
    _rand(kit, words, k * d, seed, 0, _NORMAL)
    return RbmModel(kit.ew(OP_SCALE, drawn, scalar=RBM_START_SCALE), kit.zeros(1, k), kit.zeros(1, d),
                    kit.zeros(batch, k), 0)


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


def rbm_hidden(mut kit: DKit, x: Int, weights: Int, hidden: Int) raises -> Int:
    """P(h = 1 | v) of each row of x: sigmoid(x W' + ch), rows x k."""
    return kit.ew(OP_SIGMOID_ADD, kit.mm(x, weights, tb=True), hidden)


def rbm_gibbs(mut kit: DKit, x: Int, weights: Int, hidden: Int, visible: Int, seed: Int, step: Int) raises -> Int:
    """One Gibbs step from the visible rows of x: hidden samples, then visible ones, 0 or 1, rows x d."""
    var n = kit.nrows(x)
    var p = rbm_hidden(kit, x, weights, hidden)
    var h = kit.ew(OP_DRAW, kit.rand(n, kit.ncols(p), seed, 2 * step + 2, _UNIFORM), p)
    return kit.ew(OP_DRAW_SIGMOID, kit.rand(n, kit.ncols(x), seed, 2 * step + 1, _UNIFORM), kit.mm(h, weights),
                  visible)


def rbm_pseudo_likelihood(mut kit: DKit, x: Int, weights: Int, hidden: Int, visible: Int, seed: Int) raises -> Int:
    """scikit-learn's score_samples, rows x 1: with one drawn feature of each row turned over, d times the logarithm
    of the logistic function of the rise in free energy, -d log(1 + exp(F(v) - F(v~))). The two free energies'
    difference is taken term by term, before the sums, so the terms they share cancel exactly."""
    var n = kit.nrows(x)
    var d = kit.ncols(x)
    # the place u d of a uniform u falls in column floor(u d); held below d, which the product may round to
    var place = kit.ew(OP_MINS, kit.ew(OP_SCALE, kit.rand(n, 1, seed, RBM_STREAM_FLIP, _UNIFORM), scalar=Float64(d)),
                       scalar=Float64(d) - 0.5)
    var columns = kit.reshape(kit.indices(0, d), 1, d)
    var turned = kit.ew(OP_FLIP_AT, x, columns, place)
    var before = kit.ew(OP_SOFTPLUS_ADD, kit.mm(x, weights, tb=True), hidden)
    var after = kit.ew(OP_SOFTPLUS_ADD, kit.mm(turned, weights, tb=True), hidden)
    var fall = kit.ew(OP_ADD, kit.rowsum(kit.ew(OP_SUB, after, before)),
                      kit.mm(kit.ew(OP_SUB, turned, x), visible, tb=True))
    return kit.ew(OP_SCALE, kit.ew(OP_SOFTPLUS_ADD, fall), scalar=-Float64(d))
