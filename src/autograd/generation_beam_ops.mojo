# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""BEAM SEARCH'S TWO SESSION OPERATIONS (transformer/generation_beams.mojo has the step and its state), so a search is one
`Program.decode` over one session as a pick is:

  OPS_LM_BEAM        hs [logits, rows]            ints [b, vocab, k, most, early, longest, end ids, the beam state's place in
                     the rows state, the rules table's (0: none), its ban units, its columns, whether it samples, top_k,
                     seed_lo, seed_hi]  floats the CUT_* words (transformer/generation_rules.mojo)
                     -> the (b k, 1) ids the rows run on with
  OPS_LM_BEAM_CACHE  hs [ids, rows, cache, (words)]  ints [rows, the caches' origins' place in the rows state, the block's
                     step operation, the block's integers ..]
                     -> the ids again (so a captured program keeps the operation), the cache's rows moved

`rows` is the rows state of autograd/generation_ops.mojo for B = b k rows, and behind it the rules' table and the beam
state. A step of the search is launches over B rows by the vocabulary, a tile, a tree node, a row or a prompt a thread:
the log-probabilities' three passes and their tree, the rules, a sampled search's cuts (`gen_cuts_run`) and a thread a
candidate for its key, the network over a prompt's k V sums, a thread a prompt, one thread for the alive word. The cache
of a row that runs on is copied from the row it came from: a gather and a copy back for each of a block's
arrays. A linear attention cache is packed at the stride of its length, which is the block's position word: the rows' extent
is read from it."""
from std.memory import unsafe_memcpy
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceContext
from autograd.block_step_ops import OPS_ATTN_STEP, block_guard, block_offsets, block_state_sizes
from autograd.generation_ops import (
    gen_cuts_run, gen_greedy_run, gen_scan_run, gen_shown_run, gen_sort_run, gen_warp_scores_run, lm_rows_words, lm_rules_run,
)
from core.f32_pointer import floats_of
from sequence.exec_device import DeviceExec
from sequence.ops import FP
from transformer.generation_beams import (
    BEAM_FROM, BEAM_MERGE_WORDS, beam_add_unit, beam_candidates, beam_draw_unit, beam_fewest, beam_finish_unit,
    beam_gather_unit, beam_logprob_unit, beam_row_unit, beam_sequence_unit, beam_state_words, beam_sum_unit, beam_total_unit,
)
from transformer.generation_rules import (
    CUT_FLOATS, CUT_PENALTY, CUT_TEMPERATURE, RULE_BANNED, RULE_COLUMNS, RULE_LENGTH, RULE_SEQUENCES, rules_ban_units,
    ruled_words,
)
from transformer.generation_sampling_f32 import (
    _ldi, sampling_sort_length, sampling_sort_words, sampling_tiles, sampling_work_words,
)

comptime LM_BEAM_INTS = 15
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


def _beam_draw_kernel(sums: FP, words: FP, rows: Int32, seed: UInt64, dst: FP, n: Int32):
    var t = _unit()
    if t < Int(n):
        beam_draw_unit(t, sums, seed, _ldi(words, 3 * Int(rows) + 2), dst)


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
    var ruled: Int  # a sampled search's: the rules' scores (with rules), the cuts' two work areas
    var cut: Int
    var second: Int

    def __init__(out self, ints: List[Int]):
        var rows = ints[0] * ints[2]
        var ruled = ints[8] != 0
        var sample = ints[11] != 0
        self.work = sampling_work_words(rows, ints[1])
        self.sums = rows * ints[1]
        self.logprobs = rows * ints[1] if ruled or sample else 1
        self.sort = ints[0] * sampling_sort_length(ints[2] * ints[1])
        if sample:
            self.sort = max(self.sort, sampling_sort_words(rows, ints[1]))
        self.merge = rows * BEAM_MERGE_WORDS
        self.gathered = rows * ints[10] if ruled else 1
        self.ruled = rows * ints[1] if ruled and sample else 1
        self.cut = self.work if sample else 1
        self.second = ruled_words(rows, ints[1]) if sample else 1


struct LmBeamBuffers(Copyable, Movable):
    """The step's scratch buffers, of `LmBeamScratch`'s words."""
    var work: FP
    var sums: FP
    var logprobs: FP
    var keys: FP
    var order: FP
    var merge: FP
    var gathered: FP
    var ruled: FP
    var cut: FP
    var second: FP

    def __init__(out self, work: FP, sums: FP, logprobs: FP, keys: FP, order: FP, merge: FP, gathered: FP, ruled: FP, cut: FP,
                 second: FP):
        self.work = work
        self.sums = sums
        self.logprobs = logprobs
        self.keys = keys
        self.order = order
        self.merge = merge
        self.gathered = gathered
        self.ruled = ruled
        self.cut = cut
        self.second = second


def lm_beam_check(ints: List[Int], fs: List[Float32], n_logits: Int, n_rows: Int) raises:
    if len(ints) != LM_BEAM_INTS or len(fs) != CUT_FLOATS:
        raise Error("ValueError: ops: lm_beam takes [b, vocab, k, most, early, longest, end ids, beam state, rules, bans,"
                    + " columns, sample, top_k, seed_lo, seed_hi] and [temperature, top_p, penalty, typical, epsilon, eta,"
                    + " min_p, top_h]")
    var rows = ints[0] * ints[2]
    if ints[0] < 1 or ints[1] < 1 or ints[2] < 2 or ints[3] < 1 or ints[6] < 0:
        raise Error("ValueError: ops: lm_beam needs b, vocab and most >= 1 and k >= 2")
    if n_logits == 0 or n_logits % (rows * ints[1]) != 0:
        raise Error("ValueError: ops: lm_beam: the logits hold " + String(n_logits)
                    + " values, not a multiple of b * k * vocab = " + String(rows * ints[1]))
    if ints[7] < lm_rows_words(rows, ints[6]) or n_rows < ints[7] + beam_state_words(ints[0], ints[2], ints[3]):
        raise Error("ValueError: ops: lm_beam: the rows state holds " + String(n_rows) + " words, too few for its beams")
    var s = LmBeamScratch(ints)
    if s.work > 2147483647 or s.sort > 2147483647 or s.second > 2147483647:
        raise Error("ValueError: ops: lm_beam: the beams by the vocabulary padded to a power of two must hold fewer than "
                    + "2^31 words")


def lm_beam_scores(ctx: DeviceContext, logits: FP, words: FP, state: Int32, table: Int, bans: Int, columns: Int, rows: Int,
                   l: Int, v: Int, sample: Bool, top_k: Int, seed: UInt64, fs: List[Float32], fewest: Int, base: Int,
                   s: LmBeamBuffers) raises -> Bool:
    """`beam_scores_host` as launches, into `s.sums`; `table` 0: no rule. `base`: the output position, below 0 the rows
    state's. Answers whether each row's running score is added already (no rule, no sampling)."""
    var ruled = table != 0
    var add = not ruled and not sample
    var tiles = rows * sampling_tiles(v)
    gen_greedy_run(ctx, logits, s.work, rows, v, l)
    ctx.enqueue_function[_beam_sum_kernel](
        logits, s.work, Int32(rows), Int32(v), Int32(l), Int32(tiles), grid_dim=(_grid(tiles), 1, 1), block_dim=(_TPB, 1, 1))
    gen_scan_run(ctx, s.work, rows, v)
    ctx.enqueue_function[_beam_total_kernel](
        s.work, Int32(rows), Int32(v), grid_dim=(_grid(rows), 1, 1), block_dim=(_TPB, 1, 1))
    var n = rows * v
    ctx.enqueue_function[_beam_logprob_kernel](
        logits, s.work, words, state, Int32(rows), Int32(v), Int32(l), Int32(1 if add else 0), s.sums if add else s.logprobs,
        Int32(n), grid_dim=(_grid(n), 1, 1), block_dim=(_TPB, 1, 1))
    var scores = s.logprobs
    if ruled:
        scores = s.ruled if sample else s.sums
        lm_rules_run(ctx, s.logprobs, words, table, rows, base, rows, v, 1, bans, columns, fs[CUT_PENALTY], scores)
    if sample:
        gen_cuts_run(ctx, scores, words, rows, v, top_k, fs, fewest, seed, s.keys, s.order, s.cut, s.second)
        gen_warp_scores_run(ctx, scores, s.order, s.cut, s.second, rows, v, fs[CUT_TEMPERATURE], RULE_BANNED, s.sums)
    return add


def lm_beam_run(mut ex: DeviceExec, logits: FP, n_logits: Int, words: FP, ints: List[Int], fs: List[Float32], next: FP,
                s: LmBeamBuffers) raises:
    """Enqueue one step of the search (no wait)."""
    var b = ints[0]
    var v = ints[1]
    var k = ints[2]
    var state = Int32(ints[7])
    var table = ints[8]
    var rows = b * k
    var n = rows * v
    var ctx = ex.ctx.copy()
    var sample = ints[11] != 0
    var seed = (UInt64(ints[14]) << 32) | UInt64(ints[13])
    var added = lm_beam_scores(ctx, logits, words, state, table, ints[9], ints[10], rows, n_logits // n, v, sample, ints[12],
                               seed, fs, beam_fewest(ints[6]), -1, s)
    if not added:
        ctx.enqueue_function[_beam_add_kernel](
            words, state, Int32(v), s.sums, Int32(n), grid_dim=(_grid(n), 1, 1), block_dim=(_TPB, 1, 1))
    if sample:
        # the log-probabilities' buffer is read no more: it holds the candidates' keys
        ctx.enqueue_function[_beam_draw_kernel](
            s.sums, words, Int32(rows), seed, s.logprobs, Int32(n), grid_dim=(_grid(n), 1, 1), block_dim=(_TPB, 1, 1))
    gen_sort_run(ctx, s.logprobs if sample else s.sums, s.keys, s.order, b, k * v, 1)
    ctx.enqueue_function[_beam_row_kernel](
        s.sums, s.order, s.work, words, state, s.merge, Int32(ints[6]), Int32(b), Int32(k), Int32(v), Int32(ints[3]),
        Int32(beam_candidates(k, v, ints[6])), Int32(ints[4]), Int32(ints[5]), next,
        grid_dim=(_grid(b), 1, 1), block_dim=(_TPB, 1, 1))
    ctx.enqueue_function[_beam_finish_kernel](
        words, state, Int32(b), Int32(k), Int32(ints[4]), grid_dim=(1, 1, 1), block_dim=(1, 1, 1))
    if table != 0:
        var ids = rows * ints[10]
        var origin = Int32(ints[7] + BEAM_FROM * rows)
        # the rows' ids start behind the table's head, at a place its own word says
        ctx.enqueue_function[_beam_ids_kernel](
            words, Int32(table), origin, Int32(rows), Int32(ints[10]), s.gathered, Int32(ids),
            grid_dim=(_grid(ids), 1, 1), block_dim=(_TPB, 1, 1))
        ctx.enqueue_function[_beam_sequence_kernel](
            s.gathered, next, words, Int32(table), Int32(rows), Int32(ids),
            grid_dim=(_grid(ids), 1, 1), block_dim=(_TPB, 1, 1))


def lm_beam_buffers(mut ex: DeviceExec, ints: List[Int]) raises -> LmBeamBuffers:
    """A step's scratch from the executor's own buffers, for a step outside a session; `lm_beam_buffers_free` after it.
    Unfilled, as a session's are from its second step on: the step writes each before it reads it."""
    var n = LmBeamScratch(ints)
    return LmBeamBuffers(
        ex.alloc_unfilled(n.work), ex.alloc_unfilled(n.sums), ex.alloc_unfilled(n.logprobs), ex.alloc_unfilled(n.sort),
        ex.alloc_unfilled(n.sort), ex.alloc_unfilled(n.merge), ex.alloc_unfilled(n.gathered), ex.alloc_unfilled(n.ruled),
        ex.alloc_unfilled(n.cut), ex.alloc_unfilled(n.second))


def lm_beam_buffers_free(mut ex: DeviceExec, s: LmBeamBuffers) raises:
    ex.free(s.work)
    ex.free(s.sums)
    ex.free(s.logprobs)
    ex.free(s.keys)
    ex.free(s.order)
    ex.free(s.merge)
    ex.free(s.gathered)
    ex.free(s.ruled)
    ex.free(s.cut)
    ex.free(s.second)


def lm_beam_step_run(logits: FP, n_logits: Int, words: FP, n_words: Int, ints: List[Int], fs: List[Float32], next: FP,
                     arrays: List[Int], floats: List[Int]) raises:
    """A step of a search whose model's layers sit on several devices, so that no one program holds its caches (CausalLM's
    `devices`; the logits and the layers' state arrays come back to the host after every layer there): the same step on the
    process device over host words, written back, and each state array's rows from the rows they came from. One upload and
    one download a buffer and one wait."""
    lm_beam_check(ints, fs, n_logits, n_words)
    var rows = ints[0] * ints[2]
    var ex = DeviceExec()
    var raw = ex.bind(logits, n_logits)
    var held = ex.bind(words, n_words)
    var picked = ex.alloc(rows)
    var s = lm_beam_buffers(ex, ints)
    lm_beam_run(ex, raw, n_logits, held, ints, fs, picked, s)
    ex.download_async(next, picked, rows)
    ex.download_async(words, held, n_words)
    var ctx = ex.ctx.copy()
    var origin = Int32(ints[7] + BEAM_FROM * rows)
    var sources = List[FP](capacity=len(arrays))
    var moved = List[FP](capacity=len(arrays))
    for i in range(len(arrays)):  # driver-loop: over the model's state arrays, one gather each
        var n = floats[i]
        sources.append(ex.bind(FP(unsafe_from_address=arrays[i]), n))
        moved.append(ex.alloc_unfilled(n))  # (the gather writes every word)
        ctx.enqueue_function[_beam_gather_kernel](
            sources[i], held, origin, Int32(rows), Int32(n // rows), moved[i], Int32(n),
            grid_dim=(_grid(n), 1, 1), block_dim=(_TPB, 1, 1))
        ex.download_async(FP(unsafe_from_address=arrays[i]), moved[i], n)
    for i in range(len(arrays)):  # driver-loop: over the model's state arrays
        ex.free(sources[i])
        ex.free(moved[i])
    lm_beam_buffers_free(ex, s)
    ex.free(picked)
    ex.free(held)
    ex.free(raw)
    ex.sync()


def lm_beam_scores_run(logits: FP, rows: Int, v: Int, sample: Bool, top_k: Int, fs: List[Float32], ends: Int, table: FP,
                       table_words: Int, dst: FP) raises:
    """`beam_step_scores_host` on the device: one step's processed scores of B rows of host logits into `dst`."""
    var own = lm_rows_words(rows, 0)
    var state = List[Float32](length=own + table_words, fill=Float32(0))  # output position 0
    unsafe_memcpy(dest=state.unsafe_ptr().unsafe_offset(own), src=table, count=table_words)
    var bans = rules_ban_units(table, rows)
    var columns = _ldi(table, RULE_COLUMNS)
    var ints: List[Int] = [rows, v, 1, 1, 0, 0, ends, 0, own, bans, columns, 1 if sample else 0, top_k, 0, 0]
    var ex = DeviceExec()
    var raw = ex.bind(logits, rows * v)
    var held = ex.bind(floats_of(state), len(state))
    var shown = ex.alloc(rows * v)
    var s = lm_beam_buffers(ex, ints)
    var ctx = ex.ctx.copy()
    _ = lm_beam_scores(ctx, raw, held, Int32(0), own, bans, columns, rows, 1, v, sample, top_k, UInt64(0), fs,
                       beam_fewest(ends), 0, s)
    gen_shown_run(ctx, s.sums, rows * v, shown)
    ex.download_async(dst, shown, rows * v)
    lm_beam_buffers_free(ex, s)
    ex.free(shown)
    ex.free(held)
    ex.free(raw)
    ex.sync()
    _ = len(state)  # read by the upload above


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
