# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""BEAM SEARCH'S TWO SESSION OPERATIONS (transformer/generation_beams.mojo has the step and its state), so a search is one
`Program.decode` over one session as a pick is:

  OPS_LM_BEAM        hs [logits, rows]            ints [b, vocab, k, most, early, longest, end ids, the beam state's place in
                     the rows state, the rules table's (0: none), its ban units, its columns]  floats [penalty]
                     -> the (b k, 1) ids the rows run on with
  OPS_LM_BEAM_CACHE  hs [ids, rows, cache, (words)]  ints [rows, the caches' origins' place in the rows state, the block's
                     step operation, the block's integers ..]
                     -> the ids again (so a captured program keeps the operation), the cache's rows moved

`rows` is the rows state of autograd/generation_ops.mojo for B = b k rows, and behind it the rules' table and the beam
state. A step of the search is launches over B rows by the vocabulary, a tile, a tree node, a row or a prompt a thread:
the log-probabilities' three passes and their tree, the rules, the network over a prompt's k V sums, a thread a prompt,
one thread for the alive word. The cache of a row that runs on is copied from the row it came from: a gather and a copy
back for each of a block's arrays. A linear attention cache is packed at the stride of its length, which is the block's
position word: the rows' extent is read from it."""
from std.memory import bitcast
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceContext
from autograd.block_step_ops import OPS_ATTN_STEP, block_guard, block_offsets, block_state_sizes
from autograd.generation_ops import (
    lm_rows_words, lm_rules_run, _gen_greedy_level_kernel, _gen_greedy_row_kernel, _gen_lane_kernel, _gen_pack_kernel,
    _gen_scan_kernel, _gen_stage_kernel,
)
from sequence.exec_device import DeviceExec
from sequence.ops import FP
from transformer.generation_beams import (
    BEAM_FROM, BEAM_MERGE_WORDS, beam_add_unit, beam_candidates, beam_finish_unit, beam_gather_unit, beam_logprob_unit,
    beam_row_unit, beam_sequence_unit, beam_state_words, beam_sum_unit, beam_total_unit,
)
from transformer.generation_rules import RULE_LENGTH, RULE_SEQUENCES
from transformer.generation_sampling_f32 import (
    _ldi, sampling_sort_length, sampling_tiles, sampling_work_words, tree_levels, tree_size,
)

comptime LM_BEAM_INTS = 11
comptime LM_BEAM_CACHE_INTS = 3
comptime _TPB = 256


@always_inline
def _unit() -> Int:
    return Int(block_idx.x) * _TPB + Int(thread_idx.x)


@always_inline
def _grid(n: Int) -> Int:
    return (n + _TPB - 1) // _TPB


def _beam_sum_kernel(logits: FP, work: FP, rows: Int32, v: Int32, l: Int32, n: Int32):
    var t = _unit()
    if t < Int(n):
        beam_sum_unit(t, logits, work, Int(rows), Int(v), Int(l))


def _beam_total_kernel(work: FP, rows: Int32, v: Int32):
    var r = _unit()
    if r < Int(rows):
        beam_total_unit(r, work, Int(rows), Int(v))


def _beam_logprob_kernel(logits: FP, work: FP, words: FP, at: Int32, rows: Int32, v: Int32, l: Int32, add: Int32, dst: FP,
                         n: Int32):
    var t = _unit()
    if t < Int(n):
        beam_logprob_unit(t, logits, work, words.unsafe_offset(Int(at)), Int(rows), Int(v), Int(l), add != 0, dst)


def _beam_add_kernel(words: FP, at: Int32, v: Int32, sums: FP, n: Int32):
    var t = _unit()
    if t < Int(n):
        beam_add_unit(t, words.unsafe_offset(Int(at)), Int(v), sums)


def _beam_row_kernel(sums: FP, order: FP, work: FP, words: FP, at: Int32, merge: FP, n_ends: Int32, b: Int32, k: Int32,
                     v: Int32, most: Int32, candidates: Int32, early: Int32, longest: Int32, next: FP):
    var r = _unit()
    if r < Int(b):
        var rows = Int(b) * Int(k)
        beam_row_unit(r, sums, order, work, words.unsafe_offset(Int(at)), merge, words.unsafe_offset(2 * rows),
                      words.unsafe_offset(3 * rows + 4), Int(n_ends), Int(b), Int(k), Int(v), Int(most), Int(candidates),
                      Int(early), longest != 0, _ldi(words, 3 * rows + 2), next)


def _beam_finish_kernel(words: FP, at: Int32, b: Int32, k: Int32, early: Int32):
    if Int(thread_idx.x) == 0:
        beam_finish_unit(words.unsafe_offset(Int(at)), words, Int(b), Int(k), Int(early))


def _beam_gather_kernel(src: FP, words: FP, origin: Int32, rows: Int32, width: Int32, dst: FP, n: Int32):
    var t = _unit()
    if t < Int(n):
        beam_gather_unit(t, src, words.unsafe_offset(Int(origin)), Int(rows), Int(width), dst)


def _beam_packed_gather_kernel(src: FP, words: FP, origin: Int32, length: FP, rows: Int32, each: Int32, dst: FP, n: Int32):
    # a linear attention cache: a row is `each` floats a position, as many positions as the block's word says
    var t = _unit()
    var width = Int(each) * _ldi(length, 0)
    if t < Int(n) and t < Int(rows) * width:
        beam_gather_unit(t, src, words.unsafe_offset(Int(origin)), Int(rows), width, dst)


def _beam_copy_kernel(src: FP, dst: FP, n: Int32):
    var t = _unit()
    if t < Int(n):
        dst[unsafe_offset=t] = src[unsafe_offset=t]


def _beam_packed_copy_kernel(src: FP, length: FP, rows: Int32, each: Int32, dst: FP, n: Int32):
    var t = _unit()
    if t < Int(n) and t < Int(rows) * Int(each) * _ldi(length, 0):
        dst[unsafe_offset=t] = src[unsafe_offset=t]


def _beam_sequence_kernel(gathered: FP, next: FP, words: FP, table: Int32, rows: Int32, n: Int32):
    var t = _unit()
    if t < Int(n):
        var at = words.unsafe_offset(Int(table))
        # the step has moved the position on by one: the length before it
        var length = _ldi(at, RULE_LENGTH) + _ldi(words, 3 * Int(rows) + 2) - 1
        beam_sequence_unit(t, gathered, next, at, Int(rows), length)


struct LmBeamScratch(Copyable, Movable):
    """The words of each scratch buffer of a step (one for a buffer it does not use)."""
    var work: Int
    var sums: Int
    var logprobs: Int
    var sort: Int
    var merge: Int
    var gathered: Int

    def __init__(out self, ints: List[Int]):
        var rows = ints[0] * ints[2]
        var ruled = ints[8] != 0
        self.work = sampling_work_words(rows, ints[1])
        self.sums = rows * ints[1]
        self.logprobs = rows * ints[1] if ruled else 1
        self.sort = ints[0] * sampling_sort_length(ints[2] * ints[1])
        self.merge = rows * BEAM_MERGE_WORDS
        self.gathered = rows * ints[10] if ruled else 1


def lm_beam_check(ints: List[Int], fs: List[Float32], n_logits: Int, n_rows: Int) raises:
    if len(ints) != LM_BEAM_INTS or len(fs) != 1:
        raise Error("ValueError: ops: lm_beam takes [b, vocab, k, most, early, longest, end ids, beam state, rules, bans,"
                    + " columns] and [penalty]")
    var rows = ints[0] * ints[2]
    if ints[0] < 1 or ints[1] < 1 or ints[2] < 2 or ints[3] < 1 or ints[6] < 0:
        raise Error("ValueError: ops: lm_beam needs b, vocab and most >= 1 and k >= 2")
    if n_logits == 0 or n_logits % (rows * ints[1]) != 0:
        raise Error("ValueError: ops: lm_beam: the logits hold " + String(n_logits)
                    + " values, not a multiple of b * k * vocab = " + String(rows * ints[1]))
    if ints[7] < lm_rows_words(rows, ints[6]) or n_rows < ints[7] + beam_state_words(ints[0], ints[2], ints[3]):
        raise Error("ValueError: ops: lm_beam: the rows state holds " + String(n_rows) + " words, too few for its beams")
    var s = LmBeamScratch(ints)
    if s.work > 2147483647 or s.sort > 2147483647:
        raise Error("ValueError: ops: lm_beam: the beams by the vocabulary padded to a power of two must hold fewer than "
                    + "2^31 words")


def lm_beam_run(mut ex: DeviceExec, logits: FP, n_logits: Int, words: FP, ints: List[Int], fs: List[Float32], next: FP,
                work: FP, sums: FP, logprobs: FP, keys: FP, order: FP, merge: FP, gathered: FP) raises:
    """Enqueue one step of the search (no wait); the scratch of `LmBeamScratch`."""
    var b = ints[0]
    var v = ints[1]
    var k = ints[2]
    var state = Int32(ints[7])
    var table = ints[8]
    var ruled = table != 0
    var rows = b * k
    var l = n_logits // (rows * v)
    var ctx = ex.ctx.copy()
    var nt = sampling_tiles(v)
    var levels = tree_levels(nt)
    var tiles = rows * nt
    ctx.enqueue_function[_gen_lane_kernel](
        logits, work, Int32(rows), Int32(v), Int32(l), Int32(tiles), grid_dim=(_grid(tiles), 1, 1), block_dim=(_TPB, 1, 1))
    for level in range(1, levels):  # driver-loop: over the tree's levels below the root
        var nodes = rows * tree_size(nt, level)
        ctx.enqueue_function[_gen_greedy_level_kernel](
            work, Int32(rows), Int32(v), Int32(level), Int32(nodes), grid_dim=(_grid(nodes), 1, 1), block_dim=(_TPB, 1, 1))
    ctx.enqueue_function[_gen_greedy_row_kernel](
        work, Int32(rows), Int32(v), grid_dim=(_grid(rows), 1, 1), block_dim=(_TPB, 1, 1))
    ctx.enqueue_function[_beam_sum_kernel](
        logits, work, Int32(rows), Int32(v), Int32(l), Int32(tiles), grid_dim=(_grid(tiles), 1, 1), block_dim=(_TPB, 1, 1))
    for level in range(1, levels):  # driver-loop: over the tree's levels below the root
        var nodes = rows * tree_size(nt, level)
        ctx.enqueue_function[_gen_scan_kernel](
            work, Int32(rows), Int32(v), Int32(level), Int32(nodes), grid_dim=(_grid(nodes), 1, 1), block_dim=(_TPB, 1, 1))
    ctx.enqueue_function[_beam_total_kernel](
        work, Int32(rows), Int32(v), grid_dim=(_grid(rows), 1, 1), block_dim=(_TPB, 1, 1))
    var n = rows * v
    ctx.enqueue_function[_beam_logprob_kernel](
        logits, work, words, state, Int32(rows), Int32(v), Int32(l), Int32(0 if ruled else 1),
        logprobs if ruled else sums, Int32(n), grid_dim=(_grid(n), 1, 1), block_dim=(_TPB, 1, 1))
    if ruled:
        lm_rules_run(ctx, logprobs, words, table, rows, -1, rows, v, 1, ints[9], ints[10], fs[0], sums)
        ctx.enqueue_function[_beam_add_kernel](
            words, state, Int32(v), sums, Int32(n), grid_dim=(_grid(n), 1, 1), block_dim=(_TPB, 1, 1))
    var lp = sampling_sort_length(k * v)
    var sorted = b * lp
    ctx.enqueue_function[_gen_pack_kernel](
        sums, keys, order, Int32(k * v), Int32(1), Int32(lp), Int32(sorted),
        grid_dim=(_grid(sorted), 1, 1), block_dim=(_TPB, 1, 1))
    var size = 2
    while size <= lp:  # driver-loop: over the network's merge sizes
        var j = size // 2
        while j > 0:  # driver-loop: over the network's stages
            ctx.enqueue_function[_gen_stage_kernel](
                keys, order, Int32(size), Int32(j), Int32(sorted // 2),
                grid_dim=(_grid(sorted // 2), 1, 1), block_dim=(_TPB, 1, 1))
            j //= 2
        size *= 2
    ctx.enqueue_function[_beam_row_kernel](
        sums, order, work, words, state, merge, Int32(ints[6]), Int32(b), Int32(k), Int32(v), Int32(ints[3]),
        Int32(beam_candidates(k, v, ints[6])), Int32(ints[4]), Int32(ints[5]), next,
        grid_dim=(_grid(b), 1, 1), block_dim=(_TPB, 1, 1))
    ctx.enqueue_function[_beam_finish_kernel](
        words, state, Int32(b), Int32(k), Int32(ints[4]), grid_dim=(1, 1, 1), block_dim=(1, 1, 1))
    if ruled:
        var ids = rows * ints[10]
        var origin = Int32(ints[7] + BEAM_FROM * rows)
        # the rows' ids start behind the table's head, at a place its own word says
        ctx.enqueue_function[_beam_ids_kernel](
            words, Int32(table), origin, Int32(rows), Int32(ints[10]), gathered, Int32(ids),
            grid_dim=(_grid(ids), 1, 1), block_dim=(_TPB, 1, 1))
        ctx.enqueue_function[_beam_sequence_kernel](
            gathered, next, words, Int32(table), Int32(rows), Int32(ids),
            grid_dim=(_grid(ids), 1, 1), block_dim=(_TPB, 1, 1))


def _beam_ids_kernel(words: FP, table: Int32, origin: Int32, rows: Int32, columns: Int32, dst: FP, n: Int32):
    var t = _unit()
    if t < Int(n):
        var at = words.unsafe_offset(Int(table))
        beam_gather_unit(t, at.unsafe_offset(_ldi(at, RULE_SEQUENCES)), words.unsafe_offset(Int(origin)), Int(rows),
                         Int(columns), dst)


def lm_beam_cache_floats(ints: List[Int], n_ids: Int, n_cache: Int, has_words: Bool) raises -> Int:
    """The scratch floats a block's cache gather takes: its largest array's. Refuses what is not a block's cache."""
    if len(ints) <= LM_BEAM_CACHE_INTS or ints[0] < 1 or n_ids != ints[0]:
        raise Error("ValueError: ops: lm_beam_cache takes [rows, origins, a block's step operation, its integers ..] and an"
                    + " id a row")
    var sizes = _cache_sizes(ints)
    var offsets = block_offsets(sizes, block_guard(ints[2]))
    if offsets[len(offsets) - 1] != n_cache or (ints[2] == OPS_ATTN_STEP and not has_words):
        raise Error("ValueError: ops: lm_beam_cache: the state is not that block's")
    var most = 1
    for i in range(len(sizes)):  # small-loop(a block's state arrays)
        most = max(most, sizes[i])
    return most


def _cache_sizes(ints: List[Int]) raises -> List[Int]:
    var block = List[Int](capacity=len(ints) - LM_BEAM_CACHE_INTS)
    for i in range(LM_BEAM_CACHE_INTS, len(ints)):  # small-loop(a block's integers)
        block.append(ints[i])
    return block_state_sizes(ints[2], block)


def lm_beam_cache_run(mut ex: DeviceExec, ids: FP, words: FP, cache: FP, length: FP, ints: List[Int], held: FP,
                      dst: FP) raises:
    """Enqueue a block's cache gather (no wait). `length`: the attention block's position word. `held`: the floats of
    `lm_beam_cache_floats`."""
    var rows = ints[0]
    var origin = Int32(ints[1])
    var sizes = _cache_sizes(ints)
    var offsets = block_offsets(sizes, block_guard(ints[2]))
    var ctx = ex.ctx.copy()
    # an attention block's integers: b, d_model, heads, key-value heads, head width, intermediate, positions, window
    var packed = ints[2] == OPS_ATTN_STEP and ints[LM_BEAM_CACHE_INTS + 7] == 0
    for i in range(len(sizes)):  # driver-loop: over a block's state arrays (one gather and one copy each)
        var n = sizes[i]
        if n == 0:
            continue
        var at = cache.unsafe_offset(offsets[i])
        if packed:
            var each = Int32(ints[LM_BEAM_CACHE_INTS + 3] * ints[LM_BEAM_CACHE_INTS + 4])
            ctx.enqueue_function[_beam_packed_gather_kernel](
                at, words, origin, length, Int32(rows), each, held, Int32(n),
                grid_dim=(_grid(n), 1, 1), block_dim=(_TPB, 1, 1))
            ctx.enqueue_function[_beam_packed_copy_kernel](
                held, length, Int32(rows), each, at, Int32(n), grid_dim=(_grid(n), 1, 1), block_dim=(_TPB, 1, 1))
        else:
            ctx.enqueue_function[_beam_gather_kernel](
                at, words, origin, Int32(rows), Int32(n // rows), held, Int32(n),
                grid_dim=(_grid(n), 1, 1), block_dim=(_TPB, 1, 1))
            ctx.enqueue_function[_beam_copy_kernel](
                held, at, Int32(n), grid_dim=(_grid(n), 1, 1), block_dim=(_TPB, 1, 1))
    ctx.enqueue_function[_beam_copy_kernel](
        ids, dst, Int32(rows), grid_dim=(_grid(rows), 1, 1), block_dim=(_TPB, 1, 1))
