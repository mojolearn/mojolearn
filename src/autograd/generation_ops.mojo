# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""GENERATION OPS of the operation session (lane x45c-causal-generate-program-decode,
2026-11-09; plan plan EXECUTOR_CONSOLIDATION_AND_CLEANUP (git history) row X4,
API note plan EXECUTOR_X1_API (git history) section 4).

Two session operation codes make a language model's token pick a node of a
captured decode body, so `CausalLM.generate` is ONE `Program.decode` over ONE
session (transformer/causal_lm_program.mojo):

  OPS_LM_PICK  85  hs [logits, rows]   ints [b, vocab, pad, mode, top_k, seed_lo, seed_hi]
                                        floats [temperature, top_p]
  OPS_LM_ALIVE 86  hs [ids, rows]      ints [b]

`logits` holds b * L * vocab values; the pick reads each row's LAST
position. `rows` is ONE int32-word tensor declared state (`upload_ids` +
`declare_state`) of `lm_rows_words(b, n_eos)` words, written in place:

  [0, b)          row status: 0 active, 1 finished (an eos id was picked)
  [b, 2b)         row lengths (picks made while active)
  [2b, 3b)        the pick's per-row first non-finite token, -1 none (scratch)
  3b              alive: 1 while some row is active and no row failed
  3b + 1          the first failing row's first non-finite token, -1 none
  3b + 2          the output position of the next pick (the sampler's counter)
  3b + 3          n_eos
  [3b + 4, ...)   the eos ids

The pick's result is a (b, 1) tensor of int32 ids (`pad` for a finished row).
The rule is transformer/generation_sampling_f32.mojo's (its module note):
greedy = the lowest id among the largest logits by the raw-bits key (-0.0
keyed as +0.0); any non-finite logit of an active row refuses that row with
its lowest non-finite id; sampling = the one FP32 policy at (seed, row,
position). Then, in row order, rows before the first failing row commit
(length + 1, an eos id finishes the row) and the alive word drops to 0 when
no row stays active or a row failed. ALIVE returns the alive word as a (1, 1)
float: the decode loop's condition, so the loop stops on the device and a
chunk of iterations needs no host read in between.

Every step of the pick runs parallel inside a row as well as over rows: the
policy's units (one a word, a network compare-exchange, a tile, a group, a
row) are GPU threads here and host tasks in the host arm (autograd/
generation_host.mojo, `Exec.gen_pick`), the same unit bodies, so the CPU
column's `CausalLM.generate` is the same `Program.decode` with the same
tokens as the GPUs'. A row's sums and minimums over its tiles or lanes go
up the policy's tree (SAMPLE_FAN children a node, one launch a level below
the root, the root one thread a row): no thread's loop grows with the
vocabulary. Not differentiable.

A RULED PICK (transformer/generation_rules.mojo: the repetition penalty, the bans, the forced ids and the cuts beside top_k
and top_p) is an operation of its own, OPS_LM_RULED_PICK 282, chosen once when the generation opens, so OPS_LM_PICK asks
nothing about rules. It takes three more integers, [.., the rules table's place in the rows state, its ban units, its
columns], and the CUT_* words as floats. The rules make the scores the pick reads, in one launch and one more for the
penalty and for the bans when there are any; the cuts are inside the pick's own launches; each row's pick is added to its
sequence by the publish.
"""
from std.math import isfinite
from std.memory import bitcast, stack_allocation, unsafe_memcpy
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from sequence.ops import FP
from sequence.exec_device import DeviceExec
from transformer.generation_sampling_f32 import (
    SAMPLE_FIND_COUNT, SAMPLE_FIND_DRAW, sampling_sort_length, sampling_tiles, tree_levels, tree_size,
    sampling_sort_words, sampling_work_words, sampling_row_result, sampling_pack_unit, sampling_stage_unit,
    sampling_tile_unit, sampling_scan_unit, sampling_total_unit, sampling_find_unit, sampling_min_unit,
    sampling_count_finish, sampling_pick_finish, sampling_warp_unit, greedy_lane_unit, greedy_level_unit, greedy_row_unit,
    _ldi,
)
from transformer.generation_rules import (
    CUT_EPSILON, CUT_ETA, CUT_FLOATS, CUT_MIN_P, CUT_PENALTY, CUT_TEMPERATURE, CUT_TOP_H, CUT_TOP_P, CUT_TYPICAL,
    RULE_COLUMNS, RULE_NGRAM, RULE_REMOVED, rules_append_unit, rules_ban_unit, rules_ban_units, rules_copy_unit,
    rules_penalty_unit, rules_shown_unit, ruled_count_unit, ruled_pick_unit, ruled_sums, ruled_tile_unit, ruled_top,
    ruled_total_unit, ruled_warp_unit, ruled_words,
)

comptime OPS_LM_PICK = 85
comptime OPS_LM_ALIVE = 86
comptime OPS_GEN_FIRST = OPS_LM_PICK
comptime OPS_GEN_LAST = OPS_LM_ALIVE
#: one step of beam search and the caches of the rows that run on (autograd/generation_beam_ops.mojo), and a ruled pick
comptime OPS_LM_BEAM = 280
comptime OPS_LM_BEAM_CACHE = 281
comptime OPS_LM_RULED_PICK = 282

comptime LM_PICK_INTS = 7
comptime LM_RULED_PICK_INTS = 10
comptime LM_PICK_GREEDY = 0
comptime LM_PICK_SAMPLE = 1

comptime _TPB = 256
comptime _NONE: Int32 = 2147483647
comptime _I32_MAX = 2147483647


def is_generation_op(code: Int) -> Bool:
    return code >= OPS_GEN_FIRST and code <= OPS_GEN_LAST


def is_ruled_generation_op(code: Int) -> Bool:
    return code >= OPS_LM_BEAM and code <= OPS_LM_RULED_PICK


def lm_rows_words(b: Int, n_eos: Int) -> Int:
    """Words of the rows state tensor for b rows and n_eos eos ids."""
    return 3 * b + 4 + n_eos


def lm_pick_scratch_words(b: Int, v: Int, mode: Int) -> Tuple[Int, Int]:
    """(words of each of the two sort buffers, words of the work buffer) of a pick of b rows over v tokens: the
    sampler's (transformer/generation_sampling_f32.mojo); greedy needs no sort buffers."""
    if mode == LM_PICK_SAMPLE:
        return (sampling_sort_words(b, v), sampling_work_words(b, v))
    return (1, sampling_work_words(b, v))


def generation_op_name(code: Int) -> StaticString:
    if code == OPS_LM_PICK:
        return "lm_pick"
    if code == OPS_LM_ALIVE:
        return "lm_alive"
    if code == OPS_LM_BEAM:
        return "lm_beam"
    return "lm_beam_cache" if code == OPS_LM_BEAM_CACHE else "lm_ruled_pick"


@always_inline
def _w(p: FP, i: Int) -> Int32:
    return bitcast[DType.int32](p[unsafe_offset=i])


@always_inline
def _put(p: FP, i: Int, v: Int32):
    p[unsafe_offset=i] = bitcast[DType.float32](v)


@always_inline
def _unit() -> Int:
    return Int(block_idx.x) * _TPB + Int(thread_idx.x)


@always_inline
def lm_publish_unit(r: Int, rows: FP, ids: FP, work: FP, b: Int, v: Int, pad: Int32):
    """Row r's pick into ids[r] and its scratch status word: pad and -1 for a finished row, pad and the lowest
    non-finite id for a refused row, else the token and -1. The host arm runs the same body."""
    if _w(rows, r) != 0:
        _put(ids, r, pad)
        _put(rows, 2 * b + r, Int32(-1))
        return
    var picked = sampling_row_result(work, b, v, r)
    _put(rows, 2 * b + r, Int32(picked[1]))
    _put(ids, r, Int32(picked[0]) if picked[1] < 0 else pad)


# ---------------------------------------------------------------- one thread a unit (grid = ceil(n / _TPB))

def _gen_pack_kernel(logits: FP, keys: FP, ids: FP, v: Int32, l: Int32, lp: Int32, n: Int32):
    var t = _unit()
    if t < Int(n):
        sampling_pack_unit(t, logits, keys, ids, Int(v), Int(l), Int(lp))


def _gen_stage_kernel(keys: FP, ids: FP, k: Int32, j: Int32, n: Int32):
    var t = _unit()
    if t < Int(n):
        sampling_stage_unit(t, keys, ids, Int(k), Int(j))


def _gen_tile_kernel(logits: FP, ids: FP, work: FP, b: Int32, v: Int32, l: Int32, lp: Int32, top: Int32,
                     temperature: Float32, n: Int32):
    var t = _unit()
    if t < Int(n):
        sampling_tile_unit(t, logits, ids, work, Int(b), Int(v), Int(l), Int(lp), Int(top), temperature)


def _gen_scan_kernel(work: FP, b: Int32, v: Int32, k: Int32, n: Int32):
    var t = _unit()
    if t < Int(n):
        sampling_scan_unit(t, work, Int(b), Int(v), Int(k))


def _gen_min_kernel(work: FP, b: Int32, v: Int32, k: Int32, n: Int32):
    var t = _unit()
    if t < Int(n):
        sampling_min_unit(t, work, Int(b), Int(v), Int(k))


def _gen_greedy_level_kernel(work: FP, b: Int32, v: Int32, k: Int32, n: Int32):
    var t = _unit()
    if t < Int(n):
        greedy_level_unit(t, work, Int(b), Int(v), Int(k))


def _gen_find_kernel(work: FP, b: Int32, v: Int32, which: Int32, n: Int32):
    var t = _unit()
    if t < Int(n):
        sampling_find_unit(t, work, Int(b), Int(v), Int(which))


def _gen_lane_kernel(logits: FP, work: FP, b: Int32, v: Int32, l: Int32, n: Int32):
    var t = _unit()
    if t < Int(n):
        greedy_lane_unit(t, logits, work, Int(b), Int(v), Int(l))


def _lm_publish_kernel(rows: FP, ids: FP, work: FP, b: Int32, v: Int32, pad: Int32):
    var r = _unit()
    if r < Int(b):
        lm_publish_unit(r, rows, ids, work, Int(b), Int(v), pad)


# ---------------------------------------------------------------- one thread a row: the tree's root (SAMPLE_FAN children)

def _gen_total_kernel(work: FP, b: Int32, v: Int32, top_p: Float32):
    var r = _unit()
    if r < Int(b):
        sampling_total_unit(r, work, Int(b), Int(v), top_p)


def _gen_count_kernel(work: FP, rows: FP, b: Int32, v: Int32, seed: UInt64):
    # Row r: the root of the count search's minimum, then count and the draw's target at (seed, row, position)
    # (the position from the rows state: no host read).
    var r = _unit()
    if r < Int(b):
        var position = Int(_w(rows, 3 * Int(b) + 2))
        sampling_count_finish(r, work, Int(b), Int(v), seed, r, position)


def _gen_pick_kernel(work: FP, ids: FP, b: Int32, v: Int32, lp: Int32):
    var r = _unit()
    if r < Int(b):
        sampling_pick_finish(r, work, ids, Int(b), Int(v), Int(lp))


def _gen_greedy_row_kernel(work: FP, b: Int32, v: Int32):
    var r = _unit()
    if r < Int(b):
        greedy_row_unit(r, work, Int(b), Int(v))


# ---------------------------------------------------------------- a ruled pick's launches
# `rows` is the rows state, `at` the rules table's place in it. The scores are of rows whose sequences the table holds
# `held` of, at output position `base`, or, below 0, at the rows state's own.

@always_inline
def _position(rows: FP, held: Int32, base: Int32) -> Int:
    return Int(base) if base >= 0 else Int(_w(rows, 3 * Int(held) + 2))


def _rules_copy_kernel(logits: FP, rows: FP, at: Int32, held: Int32, base: Int32, v: Int32, l: Int32, dst: FP, n: Int32):
    var t = _unit()
    if t < Int(n):
        rules_copy_unit(t, logits, rows.unsafe_offset(Int(at)), Int(held), Int(v), Int(l), _position(rows, held, base), dst)


def _rules_penalty_kernel(logits: FP, rows: FP, at: Int32, held: Int32, base: Int32, v: Int32, l: Int32, penalty: Float32,
                          dst: FP, n: Int32):
    var t = _unit()
    if t < Int(n):
        rules_penalty_unit(t, logits, rows.unsafe_offset(Int(at)), Int(held), Int(v), Int(l), _position(rows, held, base),
                           penalty, dst)


def _rules_ban_kernel(rows: FP, at: Int32, held: Int32, base: Int32, v: Int32, dst: FP, n: Int32):
    var t = _unit()
    if t < Int(n):
        var table = rows.unsafe_offset(Int(at))
        var columns = _ldi(table, RULE_COLUMNS) if _ldi(table, RULE_NGRAM) > 0 else 0
        rules_ban_unit(t, table, Int(held), Int(v), _position(rows, held, base), columns, dst)


def _ruled_tile_kernel(scores: FP, ids: FP, work: FP, second: FP, b: Int32, v: Int32, lp: Int32, top: Int32,
                       temperature: Float32, sums: Int32, n: Int32):
    var t = _unit()
    if t < Int(n):
        ruled_tile_unit(t, scores, ids, work, second, Int(b), Int(v), Int(lp), Int(top), temperature, sums != 0)


def _ruled_total_kernel(scores: FP, ids: FP, work: FP, second: FP, b: Int32, v: Int32, lp: Int32, temperature: Float32,
                        top_p: Float32, top_h: Float32, sums: Int32):
    var r = _unit()
    if r < Int(b):
        ruled_total_unit(r, scores, ids, work, second, Int(b), Int(v), Int(lp), temperature, top_p, top_h, sums != 0)


def _ruled_count_kernel(scores: FP, ids: FP, work: FP, second: FP, rows: FP, b: Int32, v: Int32, lp: Int32,
                        temperature: Float32, typical: Float32, epsilon: Float32, eta: Float32, min_p: Float32,
                        fewest: Int32, seed: UInt64):
    var r = _unit()
    if r < Int(b):
        ruled_count_unit(r, scores, ids, work, second, Int(b), Int(v), Int(lp), temperature, typical, epsilon, eta, min_p,
                         Int(fewest), seed, _position(rows, b, Int32(-1)))


def _ruled_pick_kernel(work: FP, second: FP, ids: FP, b: Int32, v: Int32, lp: Int32):
    var r = _unit()
    if r < Int(b):
        ruled_pick_unit(r, work, second, ids, Int(b), Int(v), Int(lp))


def _ruled_publish_kernel(rows: FP, at: Int32, ids: FP, work: FP, b: Int32, v: Int32, pad: Int32):
    var r = _unit()
    if r < Int(b):
        lm_publish_unit(r, rows, ids, work, Int(b), Int(v), pad)
        rules_append_unit(r, rows.unsafe_offset(Int(at)), _position(rows, b, Int32(-1)), ids)


def lm_rules_run(ctx: DeviceContext, logits: FP, rows: FP, at: Int, held: Int, base: Int, b: Int, v: Int, l: Int,
                 bans: Int, columns: Int, penalty: Float32, dst: FP) raises:
    """Enqueue the rules' passes: b rows of logits at the last of l positions into b x V scores."""
    var n = b * v
    ctx.enqueue_function[_rules_copy_kernel](
        logits, rows, Int32(at), Int32(held), Int32(base), Int32(v), Int32(l), dst, Int32(n),
        grid_dim=((n + _TPB - 1) // _TPB, 1, 1), block_dim=(_TPB, 1, 1))
    if penalty != 1:
        n = b * columns
        ctx.enqueue_function[_rules_penalty_kernel](
            logits, rows, Int32(at), Int32(held), Int32(base), Int32(v), Int32(l), penalty, dst, Int32(n),
            grid_dim=((n + _TPB - 1) // _TPB, 1, 1), block_dim=(_TPB, 1, 1))
    if bans > 0:
        ctx.enqueue_function[_rules_ban_kernel](
            rows, Int32(at), Int32(held), Int32(base), Int32(v), dst, Int32(bans),
            grid_dim=((bans + _TPB - 1) // _TPB, 1, 1), block_dim=(_TPB, 1, 1))


def _lm_status_kernel(rows: FP, ids: FP, batch_in: Int32):
    # Rows before the first failing row commit, in row order, exactly as
    # the source-ordered host picker; then the summary words.
    var batch = Int(batch_in)
    var tid = Int(thread_idx.x)
    var first = stack_allocation[_TPB, Int32, address_space=AddressSpace.SHARED]()
    var pending = stack_allocation[_TPB, Int32, address_space=AddressSpace.SHARED]()
    var n_eos = Int(_w(rows, 3 * batch + 3))
    var first_bad = _NONE
    var r = tid
    while r < batch:
        if _w(rows, 2 * batch + r) >= 0:
            first_bad = min(first_bad, Int32(r))
        r += _TPB
    first[unsafe_offset=tid] = first_bad
    barrier()
    var width = _TPB // 2
    while width > 0:
        if tid < width:
            first[unsafe_offset=tid] = min(first[unsafe_offset=tid], first[unsafe_offset=tid + width])
        barrier()
        width //= 2
    var stop = Int(first[unsafe_offset=0])
    var active = Int32(0)
    r = tid
    while r < batch:
        if _w(rows, r) == 0 and r < stop:
            _put(rows, batch + r, _w(rows, batch + r) + 1)
            var pick = _w(ids, r)
            for i in range(n_eos):
                if pick == _w(rows, 3 * batch + 4 + i):
                    _put(rows, r, Int32(1))
        if _w(rows, r) == 0:
            active = 1
        r += _TPB
    pending[unsafe_offset=tid] = active
    barrier()
    width = _TPB // 2
    while width > 0:
        if tid < width:
            pending[unsafe_offset=tid] = max(pending[unsafe_offset=tid], pending[unsafe_offset=tid + width])
        barrier()
        width //= 2
    if tid == 0:
        var failed = first[unsafe_offset=0] != _NONE
        _put(rows, 3 * batch, Int32(0) if failed else pending[unsafe_offset=0])
        _put(rows, 3 * batch + 1, _w(rows, 2 * batch + stop) if failed else Int32(-1))
        _put(rows, 3 * batch + 2, _w(rows, 3 * batch + 2) + 1)


def _lm_alive_kernel(rows: FP, dst: FP, batch_in: Int32):
    if Int(thread_idx.x) == 0:
        dst[unsafe_offset=0] = Float32(1.0) if _w(rows, 3 * Int(batch_in)) != 0 else Float32(0.0)


def _pick_check(ints: List[Int], fs: List[Float32]) raises:
    """The words a pick and a ruled one share."""
    if ints[0] < 1 or ints[1] < 1:
        raise Error("ValueError: ops: lm_pick needs b >= 1 and vocab >= 1")
    if ints[3] != LM_PICK_GREEDY and ints[3] != LM_PICK_SAMPLE:
        raise Error("ValueError: ops: lm_pick mode is 0 (greedy) or 1 (sample)")
    if ints[3] == LM_PICK_SAMPLE:
        var temperature = fs[0]
        var top_p = fs[1]
        if (not (temperature > 0) or not isfinite(temperature) or not (top_p > 0) or top_p > 1 or ints[4] < 0
                or ints[4] > ints[1]):
            raise Error("generation: temperature must be finite and positive; top_k must be in [0, vocabulary];"
                        + " top_p in (0, 1]")
    var scratch = lm_pick_scratch_words(ints[0], ints[1], ints[3])
    if scratch[0] > _I32_MAX or scratch[1] > _I32_MAX:
        raise Error("ValueError: ops: lm_pick: b rows of the vocabulary padded to a power of two must hold fewer"
                    + " than 2^31 words")


def lm_ruled_pick_check(ints: List[Int], fs: List[Float32]) raises:
    if len(ints) != LM_RULED_PICK_INTS or len(fs) != CUT_FLOATS:
        raise Error("ValueError: ops: lm_ruled_pick takes [b, vocab, pad, mode, top_k, seed_lo, seed_hi, rules, bans, columns]"
                    + " and [temperature, top_p, penalty, typical, epsilon, eta, min_p, top_h]")
    _pick_check(ints, fs)
    if ints[3] == LM_PICK_SAMPLE and ruled_words(ints[0], ints[1]) > _I32_MAX:
        raise Error("ValueError: ops: lm_ruled_pick: the cuts' sums must hold fewer than 2^31 words")


def generation_op_check(code: Int, n_tensors: Int, ints: List[Int], fs: List[Float32]) raises:
    var name = String(generation_op_name(code))
    if n_tensors != 2:
        raise Error("ValueError: ops: " + name + " takes two tensors")
    if code == OPS_LM_PICK:
        if len(ints) != LM_PICK_INTS or len(fs) != 2:
            raise Error("ValueError: ops: lm_pick takes [b, vocab, pad, mode, top_k, seed_lo, seed_hi] and"
                        + " [temperature, top_p]")
        _pick_check(ints, fs)
    else:
        if len(ints) != 1 or len(fs) != 0 or ints[0] < 1:
            raise Error("ValueError: ops: lm_alive takes [b]")


@always_inline
def _grid(n: Int) -> Int:
    return (n + _TPB - 1) // _TPB


def gen_sort_run(ctx: DeviceContext, logits: FP, keys: FP, order: FP, b: Int, v: Int, l: Int) raises:
    """Enqueue the sampler's step 1, the pack and the network, over b rows."""
    var lp = sampling_sort_length(v)
    var words = b * lp
    ctx.enqueue_function[_gen_pack_kernel](
        logits, keys, order, Int32(v), Int32(l), Int32(lp), Int32(words), grid_dim=(_grid(words), 1, 1),
        block_dim=(_TPB, 1, 1))
    var pairs = words // 2
    var k = 2
    while k <= lp:  # driver-loop: over the network's merge sizes
        var j = k // 2
        while j > 0:  # driver-loop: over the network's stages
            ctx.enqueue_function[_gen_stage_kernel](
                keys, order, Int32(k), Int32(j), Int32(pairs), grid_dim=(_grid(pairs), 1, 1), block_dim=(_TPB, 1, 1))
            j //= 2
        k *= 2


def gen_scan_run(ctx: DeviceContext, work: FP, b: Int, v: Int) raises:
    """Enqueue the tree of the tiles' sums, its levels below the root."""
    var nt = sampling_tiles(v)
    for level in range(1, tree_levels(nt)):  # driver-loop: over the tree's levels below the root
        var nodes = b * tree_size(nt, level)
        ctx.enqueue_function[_gen_scan_kernel](
            work, Int32(b), Int32(v), Int32(level), Int32(nodes), grid_dim=(_grid(nodes), 1, 1), block_dim=(_TPB, 1, 1))


def gen_find_run(ctx: DeviceContext, work: FP, b: Int, v: Int, which: Int) raises:
    """Enqueue a search of the ranks (SAMPLE_FIND_*) and its minimums up the tree."""
    var nt = sampling_tiles(v)
    var tiles = b * nt
    ctx.enqueue_function[_gen_find_kernel](
        work, Int32(b), Int32(v), Int32(which), Int32(tiles), grid_dim=(_grid(tiles), 1, 1), block_dim=(_TPB, 1, 1))
    for level in range(1, tree_levels(nt)):  # driver-loop: over the tree's levels below the root
        var nodes = b * tree_size(nt, level)
        ctx.enqueue_function[_gen_min_kernel](
            work, Int32(b), Int32(v), Int32(level), Int32(nodes), grid_dim=(_grid(nodes), 1, 1), block_dim=(_TPB, 1, 1))


def gen_greedy_run(ctx: DeviceContext, logits: FP, work: FP, b: Int, v: Int, l: Int) raises:
    """Enqueue the greedy pick of b rows into their row words."""
    var nt = sampling_tiles(v)
    var tiles = b * nt
    ctx.enqueue_function[_gen_lane_kernel](
        logits, work, Int32(b), Int32(v), Int32(l), Int32(tiles), grid_dim=(_grid(tiles), 1, 1), block_dim=(_TPB, 1, 1))
    for level in range(1, tree_levels(nt)):  # driver-loop: over the tree's levels below the root
        var nodes = b * tree_size(nt, level)
        ctx.enqueue_function[_gen_greedy_level_kernel](
            work, Int32(b), Int32(v), Int32(level), Int32(nodes), grid_dim=(_grid(nodes), 1, 1), block_dim=(_TPB, 1, 1))
    ctx.enqueue_function[_gen_greedy_row_kernel](
        work, Int32(b), Int32(v), grid_dim=(_grid(b), 1, 1), block_dim=(_TPB, 1, 1))


def _seed_of(ints: List[Int]) -> UInt64:
    return (UInt64(ints[6]) << 32) | UInt64(ints[5])


def lm_pick_run(
    mut ex: DeviceExec, logits: FP, n_logits: Int, rows: FP, n_rows: Int, ints: List[Int], fs: List[Float32],
    ids: FP, keys: FP, order: FP, work: FP,
) raises:
    """Enqueue the pick (no wait). `keys` and `order` are the sort buffers, `work` the work buffer, of
    `lm_pick_scratch_words(b, vocab, mode)` words (greedy passes any buffer as keys and order)."""
    var b = ints[0]
    var v = ints[1]
    if n_logits % (b * v) != 0 or n_logits == 0:
        raise Error("ValueError: ops: lm_pick: the logits hold " + String(n_logits)
                    + " values, not a multiple of b * vocab = " + String(b * v))
    var l = n_logits // (b * v)
    if n_rows < 3 * b + 4:
        raise Error("ValueError: ops: lm_pick: the rows state holds " + String(n_rows) + " words, fewer than 3 * b + 4")
    var ctx = ex.ctx.copy()
    if ints[3] == LM_PICK_SAMPLE:
        var tiles = b * sampling_tiles(v)
        var lp = sampling_sort_length(v)
        gen_sort_run(ctx, logits, keys, order, b, v, l)
        ctx.enqueue_function[_gen_tile_kernel](
            logits, order, work, Int32(b), Int32(v), Int32(l), Int32(lp), Int32(v if ints[4] == 0 else ints[4]), fs[0],
            Int32(tiles), grid_dim=(_grid(tiles), 1, 1), block_dim=(_TPB, 1, 1))
        gen_scan_run(ctx, work, b, v)
        ctx.enqueue_function[_gen_total_kernel](
            work, Int32(b), Int32(v), fs[1], grid_dim=(_grid(b), 1, 1), block_dim=(_TPB, 1, 1))
        gen_find_run(ctx, work, b, v, SAMPLE_FIND_COUNT)
        ctx.enqueue_function[_gen_count_kernel](
            work, rows, Int32(b), Int32(v), _seed_of(ints), grid_dim=(_grid(b), 1, 1), block_dim=(_TPB, 1, 1))
        gen_find_run(ctx, work, b, v, SAMPLE_FIND_DRAW)
        ctx.enqueue_function[_gen_pick_kernel](
            work, order, Int32(b), Int32(v), Int32(lp), grid_dim=(_grid(b), 1, 1), block_dim=(_TPB, 1, 1))
    else:
        gen_greedy_run(ctx, logits, work, b, v, l)
    ctx.enqueue_function[_lm_publish_kernel](
        rows, ids, work, Int32(b), Int32(v), Int32(ints[2]), grid_dim=(_grid(b), 1, 1), block_dim=(_TPB, 1, 1))
    ctx.enqueue_function[_lm_status_kernel](rows, ids, Int32(b), grid_dim=(1, 1, 1), block_dim=(_TPB, 1, 1))


def gen_cuts_run(ctx: DeviceContext, scores: FP, rows: FP, b: Int, v: Int, top_k: Int, fs: List[Float32], fewest: Int,
                 seed: UInt64, keys: FP, order: FP, work: FP, second: FP) raises:
    """`ruled_cuts_host` as launches: the sampler's steps up to the draw's target, with every cut, over b x V scores."""
    var tiles = b * sampling_tiles(v)
    var lp = sampling_sort_length(v)
    var sums = ruled_sums(fs)
    var flag = Int32(1 if sums else 0)
    gen_sort_run(ctx, scores, keys, order, b, v, 1)
    ctx.enqueue_function[_ruled_tile_kernel](
        scores, order, work, second, Int32(b), Int32(v), Int32(lp), Int32(ruled_top(v, top_k, fewest)), fs[CUT_TEMPERATURE],
        flag, Int32(tiles), grid_dim=(_grid(tiles), 1, 1), block_dim=(_TPB, 1, 1))
    gen_scan_run(ctx, work, b, v)
    if sums:
        gen_scan_run(ctx, second, b, v)
    ctx.enqueue_function[_ruled_total_kernel](
        scores, order, work, second, Int32(b), Int32(v), Int32(lp), fs[CUT_TEMPERATURE], fs[CUT_TOP_P], fs[CUT_TOP_H], flag,
        grid_dim=(_grid(b), 1, 1), block_dim=(_TPB, 1, 1))
    gen_find_run(ctx, work, b, v, SAMPLE_FIND_COUNT)
    ctx.enqueue_function[_ruled_count_kernel](
        scores, order, work, second, rows, Int32(b), Int32(v), Int32(lp), fs[CUT_TEMPERATURE], fs[CUT_TYPICAL],
        fs[CUT_EPSILON], fs[CUT_ETA], fs[CUT_MIN_P], Int32(fewest), seed,
        grid_dim=(_grid(b), 1, 1), block_dim=(_TPB, 1, 1))


def gen_warp_scores_run(ctx: DeviceContext, scores: FP, order: FP, work: FP, second: FP, b: Int, v: Int,
                        temperature: Float32, removed: Float32, dst: FP) raises:
    """Enqueue the processed scores of the ranks `gen_cuts_run` left."""
    var n = b * v
    ctx.enqueue_function[_ruled_warp_kernel](
        scores, order, work, second, Int32(b), Int32(v), Int32(sampling_sort_length(v)), temperature, removed, dst, Int32(n),
        grid_dim=(_grid(n), 1, 1), block_dim=(_TPB, 1, 1))


def lm_ruled_pick_run(
    mut ex: DeviceExec, logits: FP, n_logits: Int, rows: FP, n_rows: Int, ints: List[Int], fs: List[Float32],
    ids: FP, keys: FP, order: FP, work: FP, scores: FP, second: FP,
) raises:
    """`lm_pick_run` under the generation's rules. `scores`: b x V words, `second` `ruled_words` (greedy: any buffer)."""
    var b = ints[0]
    var v = ints[1]
    if n_logits % (b * v) != 0 or n_logits == 0:
        raise Error("ValueError: ops: lm_ruled_pick: the logits hold " + String(n_logits)
                    + " values, not a multiple of b * vocab = " + String(b * v))
    if ints[7] < lm_rows_words(b, 0) or n_rows < ints[7] + b * ints[9]:
        raise Error("ValueError: ops: lm_ruled_pick: the rows state holds " + String(n_rows) + " words, too few for its rules")
    var ctx = ex.ctx.copy()
    lm_rules_run(ctx, logits, rows, ints[7], b, -1, b, v, n_logits // (b * v), ints[8], ints[9], fs[CUT_PENALTY], scores)
    if ints[3] == LM_PICK_SAMPLE:
        gen_cuts_run(ctx, scores, rows, b, v, ints[4], fs, 1, _seed_of(ints), keys, order, work, second)
        gen_find_run(ctx, work, b, v, SAMPLE_FIND_DRAW)
        ctx.enqueue_function[_ruled_pick_kernel](
            work, second, order, Int32(b), Int32(v), Int32(sampling_sort_length(v)), grid_dim=(_grid(b), 1, 1),
            block_dim=(_TPB, 1, 1))
    else:
        gen_greedy_run(ctx, scores, work, b, v, 1)
    ctx.enqueue_function[_ruled_publish_kernel](
        rows, Int32(ints[7]), ids, work, Int32(b), Int32(v), Int32(ints[2]), grid_dim=(_grid(b), 1, 1),
        block_dim=(_TPB, 1, 1))
    ctx.enqueue_function[_lm_status_kernel](rows, ids, Int32(b), grid_dim=(1, 1, 1), block_dim=(_TPB, 1, 1))


def _gen_warp_kernel(logits: FP, ids: FP, work: FP, b: Int32, v: Int32, lp: Int32, temperature: Float32, dst: FP, n: Int32):
    var t = _unit()
    if t < Int(n):
        sampling_warp_unit(t, logits, ids, work, Int(b), Int(v), Int(lp), temperature, dst)


#: The scratch words one warp launch may take (256 MiB of float32): the rows of a call go up in blocks of that size, so a
#: long generation needs no more device memory than a short one. A row's words do not depend on its block.
comptime _WARP_WORDS = 1 << 26


def _ruled_warp_kernel(scores: FP, ids: FP, work: FP, second: FP, b: Int32, v: Int32, lp: Int32, temperature: Float32,
                       removed: Float32, dst: FP, n: Int32):
    var t = _unit()
    if t < Int(n):
        ruled_warp_unit(t, scores, ids, work, second, Int(b), Int(v), Int(lp), temperature, removed, dst)


def _rules_shown_kernel(scores: FP, dst: FP, n: Int32):
    var t = _unit()
    if t < Int(n):
        rules_shown_unit(t, scores, dst)


def gen_shown_run(ctx: DeviceContext, scores: FP, n: Int, dst: FP) raises:
    """Enqueue n processed scores as a call returns them."""
    ctx.enqueue_function[_rules_shown_kernel](
        scores, dst, Int32(n), grid_dim=(_grid(n), 1, 1), block_dim=(_TPB, 1, 1))


def lm_ruled_warp_run(logits: FP, count: Int, v: Int, greedy: Bool, top_k: Int, fs: List[Float32], table: FP,
                      table_words: Int, held: Int, dst: FP) raises:
    """`lm_warp_run` of a ruled call: the scores after the rules, and for a sampled call after the cuts. The `count` rows
    are steps of `held` rows, whose sequences the host table holds; a block is of whole steps. `fs` as a ruled pick's."""
    var lp = sampling_sort_length(v)
    var each = 2 * lp + sampling_work_words(1, v) + ruled_words(1, v) + 3 * v
    var most = max(_WARP_WORDS // each // held, 1) * held
    var ex = DeviceExec()
    var at = 0
    while at < count:  # driver-loop: over the blocks of steps
        var b = min(most, count - at)
        var n_state = lm_rows_words(b, 0)
        var state = List[Float32](length=n_state + table_words, fill=Float32(0))  # every row active, output 0
        unsafe_memcpy(dest=state.unsafe_ptr().unsafe_offset(n_state), src=table, count=table_words)
        var raw = ex.bind(logits.unsafe_offset(at * v), b * v)
        var rows = ex.bind(FP(unsafe_from_address=Int(state.unsafe_ptr())), len(state))
        var scores = ex.alloc(b * v)
        var warped = ex.alloc(b * v)
        var ctx = ex.ctx.copy()
        var bans = rules_ban_units(table, b)
        var columns = _ldi(table, RULE_COLUMNS)
        lm_rules_run(ctx, raw, rows, n_state, held, at // held, b, v, 1, bans, columns, fs[CUT_PENALTY], scores)
        if greedy:
            gen_shown_run(ctx, scores, b * v, warped)
            ex.download_async(dst.unsafe_offset(at * v), warped, b * v)
        else:
            var ints: List[Int] = [b, v, 0, LM_PICK_SAMPLE, top_k, 0, 0, n_state, bans, columns]
            lm_ruled_pick_check(ints, fs)
            var words = lm_pick_scratch_words(b, v, LM_PICK_SAMPLE)
            var keys = ex.alloc_unfilled(words[0])  # (the sampler's pack writes both whole)
            var order = ex.alloc_unfilled(words[0])
            var work = ex.alloc(words[1])
            var second = ex.alloc(ruled_words(b, v))
            gen_cuts_run(ctx, scores, rows, b, v, top_k, fs, 1, UInt64(0), keys, order, work, second)
            gen_warp_scores_run(ctx, scores, order, work, second, b, v, fs[CUT_TEMPERATURE], RULE_REMOVED, warped)
            ex.download_async(dst.unsafe_offset(at * v), warped, b * v)
            ex.free(keys)
            ex.free(order)
            ex.free(work)
            ex.free(second)
        ex.free(raw)
        ex.free(rows)
        ex.free(scores)
        ex.free(warped)
        ex.sync()
        _ = len(state)  # read by the upload above
        at += b


def lm_warp_run(logits: FP, count: Int, v: Int, temperature: Float32, top_k: Int, top_p: Float32, dst: FP) raises:
    """The processed scores of `count` rows of v host logits into `dst` (generate's output_scores of a sampled call, lane
    w1047): the pick's own launches, then one thread a score (`sampling_warp_unit`, which the CPU column runs too). One
    upload, one download and one wait a block of rows."""
    var lp = sampling_sort_length(v)
    var each = 2 * lp + sampling_work_words(1, v) + 2 * v
    var most = max(_WARP_WORDS // each, 1)
    var ex = DeviceExec()
    var at = 0
    while at < count:  # driver-loop: over the blocks of rows
        var b = min(most, count - at)
        var ints: List[Int] = [b, v, 0, LM_PICK_SAMPLE, top_k, 0, 0]
        var fs: List[Float32] = [temperature, top_p]
        generation_op_check(OPS_LM_PICK, 2, ints, fs)
        var words = lm_pick_scratch_words(b, v, LM_PICK_SAMPLE)
        var state = List[Float32](length=lm_rows_words(b, 0), fill=Float32(0))  # every row active, output 0
        var scores = ex.bind(logits.unsafe_offset(at * v), b * v)
        var rows = ex.bind(FP(unsafe_from_address=Int(state.unsafe_ptr())), len(state))
        var ids = ex.alloc(b)
        var keys = ex.alloc_unfilled(words[0])  # (the sampler's pack writes both whole, the warp every score)
        var order = ex.alloc_unfilled(words[0])
        var work = ex.alloc(words[1])
        var warped = ex.alloc_unfilled(b * v)
        lm_pick_run(ex, scores, b * v, rows, len(state), ints, fs, ids, keys, order, work)
        var ctx = ex.ctx.copy()
        ctx.enqueue_function[_gen_warp_kernel](
            scores, order, work, Int32(b), Int32(v), Int32(lp), temperature, warped, Int32(b * v),
            grid_dim=((b * v + _TPB - 1) // _TPB, 1, 1), block_dim=(_TPB, 1, 1))
        ex.download_async(dst.unsafe_offset(at * v), warped, b * v)
        ex.free(scores)
        ex.free(rows)
        ex.free(ids)
        ex.free(keys)
        ex.free(order)
        ex.free(work)
        ex.free(warped)
        ex.sync()
        _ = len(state)  # read by the upload above
        at += b


def lm_alive_run(mut ex: DeviceExec, rows: FP, n_rows: Int, b: Int, dst: FP) raises:
    if n_rows < 3 * b + 4:
        raise Error("ValueError: ops: lm_alive: the rows state holds " + String(n_rows) + " words, fewer than 3 * b + 4")
    var ctx = ex.ctx.copy()
    ctx.enqueue_function[_lm_alive_kernel](rows, dst, Int32(b), grid_dim=(1, 1, 1), block_dim=(1, 1, 1))
