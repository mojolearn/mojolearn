# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The two expert products of an `identical` mixture-of-experts block, each in ONE launch for all experts (lane w1059,
2026-12-28): -D MOJOLEARN_IDN_MOE_ONE_LAUNCH, DEFAULT OFF, A/B OWED (docs/apple-fast/EXPERIMENTS.md; the measure
script is tools/ops/ab_moe_one_launch.py). The switch is `MOE_ONE_LAUNCH` in sequence/moe_grouped_fold.mojo.

WHAT IT REPLACES. The default (sequence/moe_grouped.mojo) launches one identical GEMM an expert that has tokens, for
each of the two products, after ONE download of the E + 1 pair offsets that sizes them. With hundreds of experts of a
few tokens each that is hundreds of small launches a product and a wait of the host. Here the offsets are read on the
device by the kernel itself: no download, no GEMM workspace, no gathered copy of the token rows (each thread reads its
rows through `order`), and the hidden product stores h itself, so the epilogue launch and the 2 F wide product go too.
Launches a forward after the grouping, with A experts that have tokens: 2 A + 4 and the GEMM's own fold launches
before, 4 here.

THE THREADS. A row tile is ROWS consecutive slots of one expert; a thread holds one row tile by four weight rows (two
features' gate and up rows in the hidden product, four outputs in the down product), eight cells. Expert e's row tiles
are numbered from poff[e] // ROWS + e: that number grows with e, and it leaves e at least ceil(c_e / ROWS) places,
because with poff[e] = a ROWS + r and poff[e + 1] = b ROWS + s (r, s < ROWS) the count is c_e = (b - a) ROWS + s - r, so
ceil(c_e / ROWS) <= b - a + 1. So a tile finds its expert by halving the E + 1 offsets (at most ceil(log2 E) steps)
with no table and no launch to make one, the grid is (pairs // ROWS + E) row tiles, and at most E of them hold no row.
No threadgroup memory and no barrier: threads share nothing, so a tile that is part full costs its own threads only.

THE WORDS ARE THE HOST'S AND THE GROUPED GEMMs'. A cell is `moe_contract_cell` (sequence/moe_grouped_fold.mojo) term for
term: the K terms in leaves of `contract_leaf_size(K)`, ascending inside a leaf from +0.0 through
ftz(identical_mul_add(ftz(a), ftz(b), acc)), each leaf's ftz(acc) pushed on the contract's balanced tree by the host
cell's own `_fold_push16`, the root by its `_fold_drain16`, flushed. The tiles divide the CELLS among threads and never
the K terms of one, so neither ROWS, the grid, the slices below nor the order of an expert's slots (which varies from
run to run: sequence/moe_group.mojo) enters a word.
FOR EVERY K, side by side: with L = contract_leaf_size(K) both cells take P = leaf_count(K, L) leaves; leaf t, t = 0 to
P - 1, is the terms t L to min(t L + L, K) - 1 in both, its chain starts at +0.0 (`close_leaf` sets it back) and takes
one identical_mul_add a term on the two flushed words (`ld` is the flush); one push a leaf, in leaf order, of the
flushed chain; one drain after the last. So the calls of `_fold_push16` and `_fold_drain16` are the same P + 1 on the
same words in the same order: P = 1 (K up to one leaf: one push, a drain that adds nothing), a short last leaf (the
min) and P not a power of two (the drain's leftover levels) are cases of the same calls, not other code. P is at most
1,024 (the contract grows L beyond that) and the stack holds 2^12 leaves.
The epilogue is `op_moe_hidden`'s statement, the sum over the picks the grouped route's own kernels, in pick order.

NOT THE EXPERIMENT THAT LOST. MOJOLEARN_IDN_MOE_RESIDENT (docs/TOMBSTONES.md; 4.64 times slower at 8 experts of many
tokens) also launched once a product. Its grid gave EVERY expert room for all T tokens, E times the blocks that hold
work, over a staged 32 x 32 tile with two barriers a slab. This grid is the occupied tiles and at most E more. It is
written for many experts of few tokens; at 8 experts of many tokens the tuned GEMMs are expected to stay ahead.

HOW LONG A LAUNCH IS. Each loop is bounded by K and by log2 E. macOS ends a launch that runs for seconds, so on Apple a
product of more than SLICE_TERMS multiply-adds is cut by row tiles into launches of at most that many (one tile at the
least); a tile's number is all that changes, never a cell. Other GPUs take one launch."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext

from checks.numerics import ftz, identical_mul_add
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from gemm.contract import contract_leaf_size, leaf_count
from sequence.moe_act import moe_act
from sequence.moe_grouped import moe_combine_slot_kernel, moe_slot_of_kernel
from sequence.moe_grouped_fold import MOE_FOLD_SLOTS, _fold_drain16, _fold_push16
from sequence.ops import FP, ld, mul, st

#: slots (token, pick) a thread computes, weight rows a thread computes them against, threads a block
comptime ROWS = 2
comptime COLS = 4
comptime OL_TPB = 256
#: the multiply-adds of one launch on Apple: a tenth of a second or so at some hundreds of billions a second
comptime SLICE_TERMS = 1 << 35


struct _Cell(Movable):
    """One output cell in the making: the open leaf's chain and the tree over the closed ones (`moe_contract_cell`)."""
    var acc: Float32
    var occ: Int
    var stack: Array[Float32, MOE_FOLD_SLOTS]

    @always_inline
    def __init__(out self):
        self.acc = Float32(0.0)
        self.occ = 0
        self.stack = Array[Float32, MOE_FOLD_SLOTS](fill=Float32(0.0))

    @always_inline
    def term(mut self, a: Float32, b: Float32):
        """The next term of the open leaf; `a` and `b` come flushed (`ld`)."""
        self.acc = ftz(identical_mul_add(a, b, self.acc))

    @always_inline
    def close_leaf(mut self):
        var partial = ftz(self.acc)
        _fold_push16(self.stack, self.occ, partial)
        self.acc = Float32(0.0)

    @always_inline
    def word(self) -> Float32:
        return ftz(_fold_drain16(self.stack, self.occ))


@always_inline
def _expert_of_tile(poff: FP, n_experts: Int, tile: Int) -> Int:
    """The expert whose row tiles hold number `tile` (below pairs // ROWS + E): the last e with
    poff[e] // ROWS + e <= tile. Expert 0's first tile is 0, so there is one."""
    var lo = 0
    var hi = n_experts
    while hi - lo > 1:  # bounded: at most ceil(log2 E) halvings
        var mid = (lo + hi) // 2
        if Int(ld(poff, mid)) // ROWS + mid <= tile:
            lo = mid
        else:
            hi = mid
    return lo


@always_inline
def _eight_cells(
    a: FP, r0: Int, r1: Int, b: FP, c0: Int, c1: Int, c2: Int, c3: Int, k_len: Int, leaf: Int,
) -> Array[Float32, ROWS * COLS]:
    """The cells of rows a[r0 ..] and a[r1 ..] (each k_len words from there) by rows b[c0 ..] .. b[c3 ..]: word
    [COLS i + j] is row i by column j. Each row is read once a term for the cells that share it."""
    var p0 = _Cell()
    var p1 = _Cell()
    var p2 = _Cell()
    var p3 = _Cell()
    var q0 = _Cell()
    var q1 = _Cell()
    var q2 = _Cell()
    var q3 = _Cell()
    for t in range(leaf_count(k_len, leaf)):  # bounded: the contract's leaves
        var begin = t * leaf
        for i in range(begin, min(begin + leaf, k_len)):  # bounded: one leaf's terms, ascending
            var x0 = ld(a, r0 + i)
            var x1 = ld(a, r1 + i)
            var w0 = ld(b, c0 + i)
            var w1 = ld(b, c1 + i)
            var w2 = ld(b, c2 + i)
            var w3 = ld(b, c3 + i)
            p0.term(x0, w0)
            p1.term(x0, w1)
            p2.term(x0, w2)
            p3.term(x0, w3)
            q0.term(x1, w0)
            q1.term(x1, w1)
            q2.term(x1, w2)
            q3.term(x1, w3)
        p0.close_leaf()
        p1.close_leaf()
        p2.close_leaf()
        p3.close_leaf()
        q0.close_leaf()
        q1.close_leaf()
        q2.close_leaf()
        q3.close_leaf()
    var words = Array[Float32, ROWS * COLS](fill=Float32(0.0))
    words[0] = p0.word()
    words[1] = p1.word()
    words[2] = p2.word()
    words[3] = p3.word()
    words[4] = q0.word()
    words[5] = q1.word()
    words[6] = q2.word()
    words[7] = q3.word()
    return words^


def moe_one_hidden_kernel(
    x: FP, gu_w: FP, order: FP, poff: FP, h: FP, d_model: Int32, n_ff: Int32, top_k: Int32, n_experts: Int32,
    leaf: Int32, first: Int32, n_tiles: Int32,
):
    """'silu': no activation word among its arguments."""
    _one_hidden[False](x, gu_w, order, poff, h, d_model, n_ff, top_k, n_experts, leaf, first, n_tiles, 0)


def moe_one_hidden_act_kernel(
    x: FP, gu_w: FP, order: FP, poff: FP, h: FP, d_model: Int32, n_ff: Int32, top_k: Int32, n_experts: Int32,
    leaf: Int32, first: Int32, n_tiles: Int32, act: Int32,
):
    """The same product under the activation of code `act`."""
    _one_hidden[True](x, gu_w, order, poff, h, d_model, n_ff, top_k, n_experts, leaf, first, n_tiles, Int(act))


@always_inline
def _one_hidden[ANY: Bool](
    x: FP, gu_w: FP, order: FP, poff: FP, h: FP, d_model: Int32, n_ff: Int32, top_k: Int32, n_experts: Int32,
    leaf: Int32, first: Int32, n_tiles: Int32, act: Int,
):
    """h[slot, f] = act(gate) * up for the ROWS slots of one row tile and two features: gate = x[token] . W_gu[e][f],
    up = x[token] . W_gu[e][F + f] over D, the token of a slot order[slot] // k. Thread i holds row tile
    first + i // ceil(F / 2) and the features 2 (i mod ceil(F / 2)) and the next one."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var F = Int(n_ff)
    var per_tile = (F + 1) // 2
    var at = i // per_tile
    if at >= Int(n_tiles):
        return
    var tile = Int(first) + at
    var e = _expert_of_tile(poff, Int(n_experts), tile)
    var begin = Int(ld(poff, e))
    var end = Int(ld(poff, e + 1))
    var slot = begin + (tile - begin // ROWS - e) * ROWS
    if slot >= end:
        return  # a number that no row of expert e takes
    # a tile's second slot or second feature that is not there: the first is computed in its place and not stored
    var next_slot = slot + 1 if slot + 1 < end else slot
    var D = Int(d_model)
    var k = Int(top_k)
    var f = 2 * (i - at * per_tile)
    var next_f = f + 1 if f + 1 < F else f
    var gate = e * 2 * F
    var up = gate + F
    var words = _eight_cells(
        x, Int(ld(order, slot)) // k * D, Int(ld(order, next_slot)) // k * D,
        gu_w, (gate + f) * D, (up + f) * D, (gate + next_f) * D, (up + next_f) * D, D, Int(leaf),
    )
    st(h, slot * F + f, mul(moe_act[ANY](words[0], act), words[1]))
    if next_f != f:
        st(h, slot * F + next_f, mul(moe_act[ANY](words[2], act), words[3]))
    if next_slot != slot:
        st(h, next_slot * F + f, mul(moe_act[ANY](words[4], act), words[5]))
        if next_f != f:
            st(h, next_slot * F + next_f, mul(moe_act[ANY](words[6], act), words[7]))


def moe_one_out_kernel(
    h: FP, dn_w: FP, poff: FP, s: FP, d_model: Int32, n_ff: Int32, n_experts: Int32, leaf: Int32, first: Int32,
    n_tiles: Int32,
):
    """s[slot, d] = h[slot] . W_down[e][d] over F for the ROWS slots of one row tile and COLS outputs d."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var D = Int(d_model)
    var per_tile = (D + COLS - 1) // COLS
    var at = i // per_tile
    if at >= Int(n_tiles):
        return
    var tile = Int(first) + at
    var e = _expert_of_tile(poff, Int(n_experts), tile)
    var begin = Int(ld(poff, e))
    var end = Int(ld(poff, e + 1))
    var slot = begin + (tile - begin // ROWS - e) * ROWS
    if slot >= end:
        return  # a number that no row of expert e takes
    var next_slot = slot + 1 if slot + 1 < end else slot
    var F = Int(n_ff)
    var d = COLS * (i - at * per_tile)
    var last = D - 1  # an output past the last one: the last is computed in its place and not stored
    var words = _eight_cells(
        h, slot * F, next_slot * F,
        dn_w, (e * D + d) * F, (e * D + min(d + 1, last)) * F, (e * D + min(d + 2, last)) * F,
        (e * D + min(d + 3, last)) * F, F, Int(leaf),
    )
    comptime for j in range(COLS):
        if d + j < D:
            st(s, slot * D + d + j, words[j])
            if next_slot != slot:
                st(s, next_slot * D + d + j, words[COLS + j])


def _slice_tiles(n_tiles: Int, cells_a_tile: Int, k_len: Int) -> Int:
    """The row tiles of one launch (module note, HOW LONG A LAUNCH IS): from the work and the vendor, never a word."""
    comptime if TARGET_HAS_APPLE_GPU:
        return min(n_tiles, max(1, SLICE_TERMS // (cells_a_tile * k_len)))
    return n_tiles


def moe_one_launch_hidden[ANY: Bool](
    ctx: DeviceContext, x: FP, gu_w: FP, order: FP, poff: FP, h: FP, D: Int, F: Int, k: Int, n_experts: Int,
    n_pairs: Int, act: Int,
) raises:
    """The hidden product of every expert into the slot-ordered h (`n_pairs` x F), after the grouping wrote `order` and
    `poff` on the device."""
    if n_pairs <= 0:
        return
    var tiles = n_pairs // ROWS + n_experts
    var step = _slice_tiles(tiles, ROWS * 2 * F, D)
    var leaf = Int32(contract_leaf_size(D))
    var per_tile = (F + 1) // 2
    for first in range(0, tiles, step):  # driver-loop: over launch slices (one but for a very large product on Apple)
        var count = min(step, tiles - first)
        var blocks = (count * per_tile + OL_TPB - 1) // OL_TPB
        comptime if ANY:
            ctx.enqueue_function[moe_one_hidden_act_kernel](
                x, gu_w, order, poff, h, Int32(D), Int32(F), Int32(k), Int32(n_experts), leaf, Int32(first),
                Int32(count), Int32(act), grid_dim=(blocks, 1, 1), block_dim=(OL_TPB, 1, 1),
            )
        else:
            ctx.enqueue_function[moe_one_hidden_kernel](
                x, gu_w, order, poff, h, Int32(D), Int32(F), Int32(k), Int32(n_experts), leaf, Int32(first),
                Int32(count), grid_dim=(blocks, 1, 1), block_dim=(OL_TPB, 1, 1),
            )


def moe_one_launch_out(
    ctx: DeviceContext, h: FP, dn_w: FP, w: FP, order: FP, poff: FP, slot_of: FP, s: FP, y: FP, D: Int, F: Int, k: Int,
    n_experts: Int, n_pairs: Int, n_tok: Int,
) raises:
    """The down product of every expert into the slot-ordered s (`n_pairs` x D), then the grouped route's two kernels:
    where each pair's slot is, and y as the weighted sum over a token's picks in pick order."""
    if n_pairs <= 0:
        return
    var tiles = n_pairs // ROWS + n_experts
    var step = _slice_tiles(tiles, ROWS * D, F)
    var leaf = Int32(contract_leaf_size(F))
    var per_tile = (D + COLS - 1) // COLS
    for first in range(0, tiles, step):  # driver-loop: over launch slices (one but for a very large product on Apple)
        var count = min(step, tiles - first)
        ctx.enqueue_function[moe_one_out_kernel](
            h, dn_w, poff, s, Int32(D), Int32(F), Int32(n_experts), leaf, Int32(first), Int32(count),
            grid_dim=((count * per_tile + OL_TPB - 1) // OL_TPB, 1, 1), block_dim=(OL_TPB, 1, 1),
        )
    ctx.enqueue_function[moe_slot_of_kernel](
        order, slot_of, Int32(n_pairs), grid_dim=((n_pairs + OL_TPB - 1) // OL_TPB, 1, 1), block_dim=(OL_TPB, 1, 1),
    )
    ctx.enqueue_function[moe_combine_slot_kernel](
        w, s, slot_of, y, Int32(D), Int32(k), Int32(n_tok * D),
        grid_dim=((n_tok * D + OL_TPB - 1) // OL_TPB, 1, 1), block_dim=(OL_TPB, 1, 1),
    )
