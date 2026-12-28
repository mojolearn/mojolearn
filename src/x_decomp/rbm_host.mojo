# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""XD_RBM_PHASE on the host column (audit w743a, 2026-12-23): the cells of x_decomp/rbm_cells.mojo over every core, one
task a chunk of cells or a block of rows. The operand words are host addresses."""
from x_decomp.cells import FOLD_BLOCK, F32Ptr, add, sub
from x_decomp.descriptor_ops import xd_f32, xd_float
from x_decomp.descriptor_schema import xd_dim
from x_decomp.host import EW_CHUNK, xd_parallel
from x_decomp.rbm_cells import (
    RBM_PHASE_HIDDEN, RBM_PHASE_INTERCEPTS, RBM_PHASE_LOGISTIC, RBM_PHASE_OPERANDS, RBM_PHASE_RISE, RBM_PHASE_SAMPLE,
    RBM_PHASE_SCORE, RBM_PHASE_TURN, RBM_PHASE_VISIBLE, RBM_PHASE_WEIGHTS,
    rbm_blocks, rbm_hidden_cell, rbm_intercept_cell, rbm_logistic_cell, rbm_parts_sum, rbm_rise_cell, rbm_sample_word,
    rbm_score_cell, rbm_turn_cell, rbm_visible_cell, rbm_weight_cell,
)


def _parts(pos: F32Ptr, neg: F32Ptr, to: F32Ptr, width: Int, b: Int, rows: Int, batch: Int):
    """`rbm_column_part` of every column of block b, a row of the matrix at a time (each column's chain is the same)."""
    for j in range(width):  # native data loop (one row)
        to.unsafe_store(j, Float32(0))
    for i in range(b * FOLD_BLOCK, min((b + 1) * FOLD_BLOCK, rows)):  # native data loop (the block's rows of the batch)
        for j in range(width):  # native data loop (one row)
            to.unsafe_store(j, add(to.unsafe_load(j), pos.unsafe_load(i * width + j)))
    for i in range(b * FOLD_BLOCK, min((b + 1) * FOLD_BLOCK, batch)):  # native data loop (the block's rows of the chain)
        for j in range(width):  # native data loop (one row)
            to.unsafe_store(j, sub(to.unsafe_load(j), neg.unsafe_load(i * width + j)))


def _intercepts(p: List[Int], rows: Int, batch: Int, k: Int, d: Int, rate: Float32) raises:
    var h_pos = xd_f32(p[1])
    var h_neg = xd_f32(p[2])
    var v_pos = xd_f32(p[3])
    var v_neg = xd_f32(p[4])
    var hidden = xd_f32(p[5])
    var visible = xd_f32(p[6])
    var hidden_to = xd_f32(p[7])
    var visible_to = xd_f32(p[8])
    var parts = xd_f32(p[9])
    var blocks = rbm_blocks(rows, batch)
    var width = k + d

    def part(t: Int) {imm h_pos, imm h_neg, imm v_pos, imm v_neg, imm parts, imm rows, imm batch, imm k, imm d, imm width}:
        var b = t // 2
        if t % 2 == 0:
            _parts(h_pos, h_neg, parts.unsafe_offset(b * width), k, b, rows, batch)
        else:
            _parts(v_pos, v_neg, parts.unsafe_offset(b * width + k), d, b, rows, batch)

    xd_parallel(part, 2 * blocks, (rows + batch) * width)
    for j in range(k):  # native data loop (the hidden intercepts)
        rbm_intercept_cell(hidden, hidden_to, j, rbm_parts_sum(parts, j, width, blocks), rate)
    for j in range(d):  # native data loop (the visible intercepts)
        rbm_intercept_cell(visible, visible_to, j, rbm_parts_sum(parts, k + j, width, blocks), rate)


def rbm_phase_host(p: List[Int], floats: Int) raises -> Int:
    """One phase; p = [phase, the operands, rows, batch, k, d, seed, stream]. Returns the cells it wrote."""
    var phase = p[0]
    var at = 1 + RBM_PHASE_OPERANDS
    var rows = xd_dim(p[at])
    var batch = xd_dim(p[at + 1])
    var k = xd_dim(p[at + 2])
    var d = xd_dim(p[at + 3])
    var seed = UInt32(p[at + 4] & 0xFFFFFFFF)
    var stream = UInt32(p[at + 5] & 0xFFFFFFFF)
    var rate = Float32(xd_float(floats, 0))
    if phase == RBM_PHASE_INTERCEPTS:
        _intercepts(p, rows, batch, k, d, rate)
        return k + d
    var a = xd_f32(p[1])
    var b = xd_f32(p[2])
    var c = xd_f32(p[3])
    if phase == RBM_PHASE_VISIBLE:
        var count = batch * d

        def visible(t: Int) {imm a, imm b, imm c, imm count, imm d, imm seed, imm stream}:
            for i in range(t * EW_CHUNK, min(count, (t + 1) * EW_CHUNK)):  # native data loop (this task's cells)
                rbm_visible_cell(a, b, c, i, d, seed, stream)

        xd_parallel(visible, (count + EW_CHUNK - 1) // EW_CHUNK, 32 * count)
        return count
    if phase == RBM_PHASE_SAMPLE:
        var cells = batch * d
        var count = (cells + 3) // 4
        var answer = c.unsafe_bitcast[UInt32]()

        def sample(t: Int) {imm a, imm b, imm answer, imm count, imm cells, imm d, imm seed, imm stream}:
            for i in range(t * EW_CHUNK, min(count, (t + 1) * EW_CHUNK)):  # native data loop (this task's words)
                rbm_sample_word(a, b, answer, i, cells, d, seed, stream)

        xd_parallel(sample, (count + EW_CHUNK - 1) // EW_CHUNK, 32 * count)
        return cells
    if phase == RBM_PHASE_LOGISTIC:
        var count = rows * k

        def logistic(t: Int) {imm a, imm b, imm c, imm count, imm k}:
            for i in range(t * EW_CHUNK, min(count, (t + 1) * EW_CHUNK)):  # native data loop (this task's cells)
                rbm_logistic_cell(a, b, c, i, k)

        xd_parallel(logistic, (count + EW_CHUNK - 1) // EW_CHUNK, 32 * count)
        return count
    if phase == RBM_PHASE_SCORE:

        def score(t: Int) {imm a, imm b, imm c, imm rows, imm d}:
            for i in range(t * EW_CHUNK, min(rows, (t + 1) * EW_CHUNK)):  # native data loop (this task's rows)
                rbm_score_cell(a, b, c, i, d)

        xd_parallel(score, (rows + EW_CHUNK - 1) // EW_CHUNK, 32 * rows)
        return rows
    var e = xd_f32(p[4])
    if phase == RBM_PHASE_TURN:
        var count = rows * d

        def turn(t: Int) {imm a, imm b, imm c, imm e, imm count, imm d}:
            for i in range(t * EW_CHUNK, min(count, (t + 1) * EW_CHUNK)):  # native data loop (this task's cells)
                rbm_turn_cell(a, b, c, e, i, d)

        xd_parallel(turn, (count + EW_CHUNK - 1) // EW_CHUNK, 32 * count)
        return count
    if phase == RBM_PHASE_RISE:
        var count = rows * k

        def rise(t: Int) {imm a, imm b, imm c, imm e, imm count, imm k}:
            for i in range(t * EW_CHUNK, min(count, (t + 1) * EW_CHUNK)):  # native data loop (this task's cells)
                rbm_rise_cell(a, b, c, e, i, k)

        xd_parallel(rise, (count + EW_CHUNK - 1) // EW_CHUNK, 32 * count)
        return count
    if phase == RBM_PHASE_HIDDEN:
        var count = batch * k

        def hidden(t: Int) {imm a, imm b, imm c, imm e, imm count, imm k, imm seed, imm stream}:
            for i in range(t * EW_CHUNK, min(count, (t + 1) * EW_CHUNK)):  # native data loop (this task's cells)
                rbm_hidden_cell(a, b, c, e, i, k, seed, stream)

        xd_parallel(hidden, (count + EW_CHUNK - 1) // EW_CHUNK, 32 * count)
        return count
    if phase == RBM_PHASE_WEIGHTS:
        var count = k * d

        def weights(t: Int) {imm a, imm b, imm c, imm e, imm count, imm rate}:
            for i in range(t * EW_CHUNK, min(count, (t + 1) * EW_CHUNK)):  # native data loop (this task's cells)
                rbm_weight_cell(a, b, c, e, i, rate)

        xd_parallel(weights, (count + EW_CHUNK - 1) // EW_CHUNK, 32 * count)
        return count
    raise Error("x_decomp: unknown BernoulliRBM phase " + String(phase))
