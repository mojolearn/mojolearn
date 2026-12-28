# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Host generation policy: the next-token pick of the host loops, the same rule as the decode program's.

Only logits cross this boundary. Greedy and sampling are transformer/generation_sampling_f32.mojo's one policy
(its module note: descending logits by raw bits, the lowest token id first on ties, portable FP32 exp, prefix sums
in a fixed tiled order, a SplitMix64 counter indexed by (seed, batch row, output index)), run on the host pool:
the rows and the inside of each row spread over every core. Chunk boundaries never enter the counter. No process
RNG or vendor math is used, so a host loop's tokens are the GPU decode program's.
"""
from std.math import inf, isfinite
from checks.numerics import _ftz_always, portable_divf
from core.f32_pointer import FP
from core.host_parallel import host_parallelize
from transformer.generation_sampling_f32 import (
    sampling_random, sampling_sort_words, sampling_work_words, sampling_pick_rows_host, greedy_pick_rows_host,
    sampling_rank_id, sampling_row_kept, sampling_row_result, sampling_sort_length,
)


def generation_random(seed: UInt64, row: Int, position: Int) -> UInt64:
    return sampling_random(seed, row, position)


struct GenerationSamplingScratch(Movable):
    # Private to one operation; no logits or caller buffers escape into scratch. Sized on first use and kept, so a
    # loop's picks allocate nothing after the first.
    var keys: List[Float32]
    var order: List[Float32]
    var work: List[Float32]

    def __init__(out self):
        self.keys = List[Float32]()
        self.order = List[Float32]()
        self.work = List[Float32]()


def generation_pick_rows(
    logits: FP, b: Int, l: Int, v: Int, greedy: Bool, temperature: Float32, top_k: Int, top_p: Float64,
    seed: UInt64, row0: Int, position: Int, mut workspace: GenerationSamplingScratch,
) raises:
    """The pick of rows row0 .. row0 + b - 1 (row r's logits at its last position of l, V tokens) into the
    workspace; read each row's (token, lowest non-finite id or -1) with `generation_row_result`. The caller retains
    the logits' owner until this synchronous call returns."""
    if v == 0:
        raise Error("generation: empty vocabulary")
    if temperature <= 0 or not isfinite(temperature):
        raise Error("generation: temperature must be finite and positive")
    if top_k < 0 or top_k > v or top_p <= 0 or top_p > 1 or not isfinite(top_p):
        raise Error("generation: top_k must be in [0, vocabulary]; top_p in (0, 1]")
    var sort_words = 1 if greedy else sampling_sort_words(b, v)
    var work_words = sampling_work_words(b, v)
    if sort_words > 2147483647 or work_words > 2147483647:
        raise Error("generation: vocabulary exceeds native sampler indexing")
    if len(workspace.keys) < sort_words:
        workspace.keys.resize(sort_words, 0)
        workspace.order.resize(sort_words, 0)
    if len(workspace.work) < work_words:
        workspace.work.resize(work_words, 0)
    var wp = FP(unsafe_from_address=Int(workspace.work.unsafe_ptr()))
    if greedy:
        greedy_pick_rows_host(logits, b, l, v, wp)
    else:
        var kp = FP(unsafe_from_address=Int(workspace.keys.unsafe_ptr()))
        var op = FP(unsafe_from_address=Int(workspace.order.unsafe_ptr()))
        sampling_pick_rows_host(logits, b, l, v, temperature, top_k, Float32(top_p), seed, row0, position, kp, op, wp)
    _ = workspace


def generation_row_result(workspace: GenerationSamplingScratch, b: Int, v: Int, r: Int) -> Tuple[Int, Int]:
    """(token, the row's lowest non-finite id or -1) of row r of the last `generation_pick_rows`."""
    return sampling_row_result(FP(unsafe_from_address=Int(workspace.work.unsafe_ptr())), b, v, r)


def generation_warp_rows(
    logits: List[Float32], steps: Int, b: Int, v: Int, temperature: Float32, top_k: Int, top_p: Float64,
    mut workspace: GenerationSamplingScratch,
) raises -> List[Float32]:
    """The scores each generated token was drawn from (generate's output_scores of a sampled call, lane w1047; Hugging
    Face's processed scores): logits / temperature at the tokens the sampler kept, minus infinity at every other. The
    tokens kept are the pick's own, its ranks below SAMPLE_RW_COUNT (top_k first, then the shortest prefix whose weight
    reaches top_p), so a score is finite exactly where the pick could fall; of tied logits at the top_k cut the lowest
    ids are kept. `logits` holds steps x b rows of v. Only when asked: one sort a step, the rows and the inside of each
    over every core."""
    var scores = List[Float32](length=len(logits), fill=-inf[DType.float32]())
    var src = FP(unsafe_from_address=Int(logits.unsafe_ptr()))
    var dst = FP(unsafe_from_address=Int(scores.unsafe_ptr()))
    var lp = sampling_sort_length(v)
    for t in range(steps):  # driver-loop: over the generated steps (one (b, v) block each)
        var row = src.unsafe_offset(t * b * v)
        var kept = dst.unsafe_offset(t * b * v)
        generation_pick_rows(row, b, 1, v, False, temperature, top_k, top_p, UInt64(0), 0, t, workspace)
        var ids = FP(unsafe_from_address=Int(workspace.order.unsafe_ptr()))
        var work = FP(unsafe_from_address=Int(workspace.work.unsafe_ptr()))

        def _keep(r: Int) {imm row, imm kept, imm ids, imm work, imm b, imm v, imm lp, imm temperature}:
            var count = sampling_row_kept(work, b, v, r)
            for i in range(count):
                var token = sampling_rank_id(ids, r, i, lp)
                kept[unsafe_offset=r * v + token] = _ftz_always(portable_divf(row[unsafe_offset=r * v + token], temperature))

        host_parallelize(_keep, b, b * v)
    _ = len(logits)  # read through `src`
    return scores^


def generation_pick_row(
    logits: FP, n: Int, greedy: Bool, temperature: Float32,
    top_k: Int, top_p: Float64, seed: UInt64, row: Int, position: Int,
    mut workspace: GenerationSamplingScratch,
) raises -> Int:
    """One row's pick (row `row` of the random counter); a non-finite logit raises."""
    generation_pick_rows(logits, 1, 1, n, greedy, temperature, top_k, top_p, seed, row, position, workspace)
    var picked = generation_row_result(workspace, 1, n, 0)
    if picked[1] >= 0:
        raise Error("generation: non-finite logit at token " + String(picked[1]))
    return picked[0]


def generation_pick(
    logits: List[Float32], greedy: Bool, temperature: Float32,
    top_k: Int, top_p: Float64, seed: UInt64, row: Int, position: Int,
) raises -> Int:
    var workspace = GenerationSamplingScratch()
    var result = generation_pick_row(
        FP(unsafe_from_address=Int(logits.unsafe_ptr())),
        len(logits), greedy, temperature, top_k, top_p, seed, row, position, workspace)
    _ = logits  # Retain the borrowed row owner through its final pointer read.
    return result
