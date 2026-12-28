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
"""
from std.math import isfinite
from std.memory import bitcast, stack_allocation
from max.gpu import block_idx, thread_idx
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from sequence.ops import FP
from sequence.exec_device import DeviceExec
from transformer.generation_sampling_f32 import (
    SAMPLE_FIND_COUNT, SAMPLE_FIND_DRAW, sampling_sort_length, sampling_tiles, tree_levels, tree_size,
    sampling_sort_words, sampling_work_words, sampling_row_result, sampling_pack_unit, sampling_stage_unit,
    sampling_tile_unit, sampling_scan_unit, sampling_total_unit, sampling_find_unit, sampling_min_unit,
    sampling_count_finish, sampling_pick_finish, sampling_warp_unit, greedy_lane_unit, greedy_level_unit, greedy_row_unit,
)

comptime OPS_LM_PICK = 85
comptime OPS_LM_ALIVE = 86
comptime OPS_GEN_FIRST = OPS_LM_PICK
comptime OPS_GEN_LAST = OPS_LM_ALIVE

comptime LM_PICK_INTS = 7
comptime LM_PICK_GREEDY = 0
comptime LM_PICK_SAMPLE = 1

comptime _TPB = 256
comptime _NONE: Int32 = 2147483647
comptime _I32_MAX = 2147483647


def is_generation_op(code: Int) -> Bool:
    return code >= OPS_GEN_FIRST and code <= OPS_GEN_LAST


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
    return "lm_alive"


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


def generation_op_check(code: Int, n_tensors: Int, ints: List[Int], fs: List[Float32]) raises:
    var name = String(generation_op_name(code))
    if n_tensors != 2:
        raise Error("ValueError: ops: " + name + " takes two tensors")
    if code == OPS_LM_PICK:
        if len(ints) != LM_PICK_INTS or len(fs) != 2:
            raise Error("ValueError: ops: lm_pick takes [b, vocab, pad, mode, top_k, seed_lo, seed_hi] and"
                        + " [temperature, top_p]")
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
    else:
        if len(ints) != 1 or len(fs) != 0 or ints[0] < 1:
            raise Error("ValueError: ops: lm_alive takes [b]")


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
    var nt = sampling_tiles(v)
    var levels = tree_levels(nt)
    var tiles = b * nt
    var tile_grid = (tiles + _TPB - 1) // _TPB
    var row_grid = (b + _TPB - 1) // _TPB
    if ints[3] == LM_PICK_SAMPLE:
        var temperature = fs[0]
        var top_p = fs[1]
        var top_k = ints[4]
        var top = v if top_k == 0 else top_k
        var seed = (UInt64(ints[6]) << 32) | UInt64(ints[5])
        var lp = sampling_sort_length(v)
        var words = b * lp
        ctx.enqueue_function[_gen_pack_kernel](
            logits, keys, order, Int32(v), Int32(l), Int32(lp), Int32(words),
            grid_dim=((words + _TPB - 1) // _TPB, 1, 1), block_dim=(_TPB, 1, 1))
        var pairs = words // 2
        var k = 2
        while k <= lp:  # driver-loop: over the network's merge sizes
            var j = k // 2
            while j > 0:  # driver-loop: over the network's stages
                ctx.enqueue_function[_gen_stage_kernel](
                    keys, order, Int32(k), Int32(j), Int32(pairs),
                    grid_dim=((pairs + _TPB - 1) // _TPB, 1, 1), block_dim=(_TPB, 1, 1))
                j //= 2
            k *= 2
        ctx.enqueue_function[_gen_tile_kernel](
            logits, order, work, Int32(b), Int32(v), Int32(l), Int32(lp), Int32(top), temperature, Int32(tiles),
            grid_dim=(tile_grid, 1, 1), block_dim=(_TPB, 1, 1))
        for level in range(1, levels):  # driver-loop: over the tree's levels below the root
            var nodes = b * tree_size(nt, level)
            ctx.enqueue_function[_gen_scan_kernel](
                work, Int32(b), Int32(v), Int32(level), Int32(nodes),
                grid_dim=((nodes + _TPB - 1) // _TPB, 1, 1), block_dim=(_TPB, 1, 1))
        ctx.enqueue_function[_gen_total_kernel](
            work, Int32(b), Int32(v), top_p, grid_dim=(row_grid, 1, 1), block_dim=(_TPB, 1, 1))
        ctx.enqueue_function[_gen_find_kernel](
            work, Int32(b), Int32(v), Int32(SAMPLE_FIND_COUNT), Int32(tiles),
            grid_dim=(tile_grid, 1, 1), block_dim=(_TPB, 1, 1))
        for level in range(1, levels):  # driver-loop: over the tree's levels below the root
            var nodes = b * tree_size(nt, level)
            ctx.enqueue_function[_gen_min_kernel](
                work, Int32(b), Int32(v), Int32(level), Int32(nodes),
                grid_dim=((nodes + _TPB - 1) // _TPB, 1, 1), block_dim=(_TPB, 1, 1))
        ctx.enqueue_function[_gen_count_kernel](
            work, rows, Int32(b), Int32(v), seed, grid_dim=(row_grid, 1, 1), block_dim=(_TPB, 1, 1))
        ctx.enqueue_function[_gen_find_kernel](
            work, Int32(b), Int32(v), Int32(SAMPLE_FIND_DRAW), Int32(tiles),
            grid_dim=(tile_grid, 1, 1), block_dim=(_TPB, 1, 1))
        for level in range(1, levels):  # driver-loop: over the tree's levels below the root
            var nodes = b * tree_size(nt, level)
            ctx.enqueue_function[_gen_min_kernel](
                work, Int32(b), Int32(v), Int32(level), Int32(nodes),
                grid_dim=((nodes + _TPB - 1) // _TPB, 1, 1), block_dim=(_TPB, 1, 1))
        ctx.enqueue_function[_gen_pick_kernel](
            work, order, Int32(b), Int32(v), Int32(lp), grid_dim=(row_grid, 1, 1), block_dim=(_TPB, 1, 1))
    else:
        ctx.enqueue_function[_gen_lane_kernel](
            logits, work, Int32(b), Int32(v), Int32(l), Int32(tiles),
            grid_dim=(tile_grid, 1, 1), block_dim=(_TPB, 1, 1))
        for level in range(1, levels):  # driver-loop: over the tree's levels below the root
            var nodes = b * tree_size(nt, level)
            ctx.enqueue_function[_gen_greedy_level_kernel](
                work, Int32(b), Int32(v), Int32(level), Int32(nodes),
                grid_dim=((nodes + _TPB - 1) // _TPB, 1, 1), block_dim=(_TPB, 1, 1))
        ctx.enqueue_function[_gen_greedy_row_kernel](
            work, Int32(b), Int32(v), grid_dim=(row_grid, 1, 1), block_dim=(_TPB, 1, 1))
    ctx.enqueue_function[_lm_publish_kernel](
        rows, ids, work, Int32(b), Int32(v), Int32(ints[2]),
        grid_dim=((b + _TPB - 1) // _TPB, 1, 1), block_dim=(_TPB, 1, 1))
    ctx.enqueue_function[_lm_status_kernel](rows, ids, Int32(b), grid_dim=(1, 1, 1), block_dim=(_TPB, 1, 1))


def _gen_warp_kernel(logits: FP, ids: FP, work: FP, b: Int32, v: Int32, lp: Int32, temperature: Float32, dst: FP, n: Int32):
    var t = _unit()
    if t < Int(n):
        sampling_warp_unit(t, logits, ids, work, Int(b), Int(v), Int(lp), temperature, dst)


#: The scratch words one warp launch may take (256 MiB of float32): the rows of a call go up in blocks of that size, so a
#: long generation needs no more device memory than a short one. A row's words do not depend on its block.
comptime _WARP_WORDS = 1 << 26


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
        var keys = ex.alloc(words[0])
        var order = ex.alloc(words[0])
        var work = ex.alloc(words[1])
        var warped = ex.alloc(b * v)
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
