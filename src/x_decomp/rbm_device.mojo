# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""XD_RBM_PHASE on a GPU column (audit w743a, 2026-12-23): one launch a phase over the cells of x_decomp/rbm_cells.mojo,
one thread a cell, enqueued (no wait, no download). The operand words are pool ids. The intercepts take a second launch
only where a column's sum has more than one block of rows (`rbm_blocks`)."""
from max.gpu import block_dim, block_idx, thread_idx
from x_decomp.cells import F32Ptr
from x_decomp.descriptor_ops import xd_float
from x_decomp.descriptor_schema import xd_dim
from x_decomp.device import TPB, _blocks, xd_ctx
from x_decomp.rbm_cells import (
    RBM_PHASE_HIDDEN, RBM_PHASE_INTERCEPTS, RBM_PHASE_LOGISTIC, RBM_PHASE_OPERANDS, RBM_PHASE_RISE, RBM_PHASE_SAMPLE,
    RBM_PHASE_SCORE, RBM_PHASE_TURN, RBM_PHASE_VISIBLE, RBM_PHASE_WEIGHTS,
    RbmU32, rbm_blocks, rbm_column_part, rbm_hidden_cell, rbm_intercept_cell, rbm_logistic_cell, rbm_parts_sum,
    rbm_rise_cell, rbm_sample_word, rbm_score_cell, rbm_turn_cell, rbm_visible_cell, rbm_weight_cell,
)
from x_decomp.resident import _ptr


def rbm_visible_kernel(act: F32Ptr, visible: F32Ptr, v_neg: F32Ptr, count: Int32, d: Int32, seed: UInt32,
                       stream: UInt32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(count):
        rbm_visible_cell(act, visible, v_neg, i, Int(d), seed, stream)


def rbm_sample_kernel(act: F32Ptr, visible: F32Ptr, answer: RbmU32, count: Int32, cells: Int32, d: Int32, seed: UInt32,
                      stream: UInt32):
    var w = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if w < Int(count):
        rbm_sample_word(act, visible, answer, w, Int(cells), Int(d), seed, stream)


def rbm_hidden_kernel(act: F32Ptr, hidden: F32Ptr, h_neg: F32Ptr, chain: F32Ptr, count: Int32, k: Int32, seed: UInt32,
                      stream: UInt32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(count):
        rbm_hidden_cell(act, hidden, h_neg, chain, i, Int(k), seed, stream)


def rbm_weight_kernel(weights: F32Ptr, positive: F32Ptr, negative: F32Ptr, dst: F32Ptr, count: Int32, rate: Float32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(count):
        rbm_weight_cell(weights, positive, negative, dst, i, rate)


def rbm_logistic_kernel(act: F32Ptr, hidden: F32Ptr, dst: F32Ptr, count: Int32, k: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(count):
        rbm_logistic_cell(act, hidden, dst, i, Int(k))


def rbm_turn_kernel(v: F32Ptr, place: F32Ptr, turned: F32Ptr, change: F32Ptr, count: Int32, d: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(count):
        rbm_turn_cell(v, place, turned, change, i, Int(d))


def rbm_rise_kernel(before: F32Ptr, hidden: F32Ptr, dst: F32Ptr, after: F32Ptr, count: Int32, k: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(count):
        rbm_rise_cell(before, hidden, dst, after, i, Int(k))


def rbm_score_kernel(rise: F32Ptr, pull: F32Ptr, dst: F32Ptr, count: Int32, d: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(count):
        rbm_score_cell(rise, pull, dst, i, Int(d))


@always_inline
def _unit_part(h_pos: F32Ptr, h_neg: F32Ptr, v_pos: F32Ptr, v_neg: F32Ptr, u: Int, b: Int, rows: Int, batch: Int,
               k: Int, d: Int) -> Float32:
    """Block b of intercept u's column: the hidden units first, then the features."""
    if u < k:
        return rbm_column_part(h_pos, h_neg, u, k, b, rows, batch)
    return rbm_column_part(v_pos, v_neg, u - k, d, b, rows, batch)


def rbm_part_kernel(h_pos: F32Ptr, h_neg: F32Ptr, v_pos: F32Ptr, v_neg: F32Ptr, parts: F32Ptr, blocks: Int32,
                    rows: Int32, batch: Int32, k: Int32, d: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var width = Int(k) + Int(d)
    if t < Int(blocks) * width:
        parts.unsafe_store(t, _unit_part(h_pos, h_neg, v_pos, v_neg, t % width, t // width, Int(rows), Int(batch),
                                         Int(k), Int(d)))


def rbm_intercept_kernel(h_pos: F32Ptr, h_neg: F32Ptr, v_pos: F32Ptr, v_neg: F32Ptr, hidden: F32Ptr, visible: F32Ptr,
                         hidden_to: F32Ptr, visible_to: F32Ptr, parts: F32Ptr, blocks: Int32, rows: Int32,
                         batch: Int32, k: Int32, d: Int32, rate: Float32):
    var u = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var units = Int(k)
    var width = units + Int(d)
    if u >= width:
        return
    var change: Float32
    if Int(blocks) > 1:
        change = rbm_parts_sum(parts, u, width, Int(blocks))
    else:
        change = _unit_part(h_pos, h_neg, v_pos, v_neg, u, 0, Int(rows), Int(batch), units, Int(d))
    if u < units:
        rbm_intercept_cell(hidden, hidden_to, u, change, rate)
    else:
        rbm_intercept_cell(visible, visible_to, u - units, change, rate)


def rbm_phase_device(p: List[Int], floats: Int) raises -> Int:
    """One phase; p = [phase, the operands, rows, batch, k, d, seed, stream]. Returns the cells it writes. The seed's word
    of RBM_PHASE_INTERCEPTS, which draws nothing, is the first word of v_pos inside its matrix."""
    var phase = p[0]
    var at = 1 + RBM_PHASE_OPERANDS
    var rows = xd_dim(p[at])
    var batch = xd_dim(p[at + 1])
    var k = xd_dim(p[at + 2])
    var d = xd_dim(p[at + 3])
    var seed = UInt32(p[at + 4] & 0xFFFFFFFF)
    var stream = UInt32(p[at + 5] & 0xFFFFFFFF)
    var rate = Float32(xd_float(floats, 0))
    var ctx = xd_ctx()
    if phase == RBM_PHASE_VISIBLE:
        var count = xd_dim(batch * d)
        ctx.enqueue_function[rbm_visible_kernel](
            _ptr(p[1], count), _ptr(p[2], d), _ptr(p[3], count), Int32(count), Int32(d), seed, stream,
            grid_dim=_blocks(count), block_dim=TPB)
        return count
    if phase == RBM_PHASE_SAMPLE:
        var cells = xd_dim(batch * d)
        var count = (cells + 3) // 4
        ctx.enqueue_function[rbm_sample_kernel](
            _ptr(p[1], cells), _ptr(p[2], d), _ptr(p[3], count).unsafe_bitcast[UInt32](), Int32(count), Int32(cells),
            Int32(d), seed, stream, grid_dim=_blocks(count), block_dim=TPB)
        return cells
    if phase == RBM_PHASE_HIDDEN:
        var count = xd_dim(batch * k)
        ctx.enqueue_function[rbm_hidden_kernel](
            _ptr(p[1], count), _ptr(p[2], k), _ptr(p[3], count), _ptr(p[4], count), Int32(count), Int32(k), seed,
            stream, grid_dim=_blocks(count), block_dim=TPB)
        return count
    if phase == RBM_PHASE_WEIGHTS:
        var count = xd_dim(k * d)
        ctx.enqueue_function[rbm_weight_kernel](
            _ptr(p[1], count), _ptr(p[2], count), _ptr(p[3], count), _ptr(p[4], count), Int32(count), rate,
            grid_dim=_blocks(count), block_dim=TPB)
        return count
    if phase == RBM_PHASE_LOGISTIC:
        var count = xd_dim(rows * k)
        ctx.enqueue_function[rbm_logistic_kernel](
            _ptr(p[1], count), _ptr(p[2], k), _ptr(p[3], count), Int32(count), Int32(k), grid_dim=_blocks(count),
            block_dim=TPB)
        return count
    if phase == RBM_PHASE_TURN:
        var count = xd_dim(rows * d)
        ctx.enqueue_function[rbm_turn_kernel](
            _ptr(p[1], count), _ptr(p[2], rows), _ptr(p[3], count), _ptr(p[4], count), Int32(count), Int32(d),
            grid_dim=_blocks(count), block_dim=TPB)
        return count
    if phase == RBM_PHASE_RISE:
        var count = xd_dim(rows * k)
        ctx.enqueue_function[rbm_rise_kernel](
            _ptr(p[1], count), _ptr(p[2], k), _ptr(p[3], count), _ptr(p[4], count), Int32(count), Int32(k),
            grid_dim=_blocks(count), block_dim=TPB)
        return count
    if phase == RBM_PHASE_SCORE:
        ctx.enqueue_function[rbm_score_kernel](
            _ptr(p[1], rows), _ptr(p[2], rows), _ptr(p[3], rows), Int32(rows), Int32(d), grid_dim=_blocks(rows),
            block_dim=TPB)
        return rows
    if phase != RBM_PHASE_INTERCEPTS:
        raise Error("x_decomp: unknown BernoulliRBM phase " + String(phase))
    var blocks = rbm_blocks(rows, batch)
    var width = k + d
    var cells = xd_dim(blocks * width)
    var h_pos = _ptr(p[1], rows * k)
    var h_neg = _ptr(p[2], batch * k)
    var first = max(p[at + 4], 0)  # the word where the batch begins in its matrix (the phase draws nothing: no seed)
    var v_pos = _ptr(p[3], first + rows * d).unsafe_offset(first)
    var v_neg = _ptr(p[4], batch * d)
    var parts = _ptr(p[9], cells)
    if blocks > 1:
        ctx.enqueue_function[rbm_part_kernel](
            h_pos, h_neg, v_pos, v_neg, parts, Int32(blocks), Int32(rows), Int32(batch), Int32(k), Int32(d),
            grid_dim=_blocks(cells), block_dim=TPB)
    ctx.enqueue_function[rbm_intercept_kernel](
        h_pos, h_neg, v_pos, v_neg, _ptr(p[5], k), _ptr(p[6], d), _ptr(p[7], k), _ptr(p[8], d), parts, Int32(blocks),
        Int32(rows), Int32(batch), Int32(k), Int32(d), rate, grid_dim=_blocks(width), block_dim=TPB)
    return width
