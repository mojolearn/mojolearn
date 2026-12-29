# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Host generation policy: the next-token pick of the host loops, the same rule as the decode program's.

Only logits cross this boundary. Greedy and sampling are transformer/generation_sampling_f32.mojo's one policy
(its module note: descending logits by raw bits, the lowest token id first on ties, portable FP32 exp, prefix sums
in a fixed tiled order, a SplitMix64 counter indexed by (seed, batch row, output index)), run on the host pool:
the rows and the inside of each row spread over every core. Chunk boundaries never enter the counter. No process
RNG or vendor math is used, so a host loop's tokens are the GPU decode program's.
"""
from std.math import isfinite
from core.f32_pointer import FP
from core.host_parallel import host_parallelize
from transformer.generation_sampling_f32 import (
    sampling_random, sampling_sort_words, sampling_work_words, sampling_pick_rows_host, greedy_pick_rows_host,
    sampling_row_result, sampling_sort_length, sampling_warp_unit,
)
from transformer.generation_rules import (
    GenerationRules, rules_ban_units, rules_host, rules_shown_unit, ruled_sampling_host, ruled_warp_unit, ruled_words,
)


def generation_random(seed: UInt64, row: Int, position: Int) -> UInt64:
    return sampling_random(seed, row, position)


struct GenerationSamplingScratch(Movable):
    # Private to one operation; no logits or caller buffers escape into scratch. Sized on first use and kept, so a
    # loop's picks allocate nothing after the first.
    var keys: List[Float32]
    var order: List[Float32]
    var work: List[Float32]
    var scores: List[Float32]  # a ruled pick's: the rules' scores, the cuts' second work area
    var second: List[Float32]

    def __init__(out self):
        self.keys = List[Float32]()
        self.order = List[Float32]()
        self.work = List[Float32]()
        self.scores = List[Float32]()
        self.second = List[Float32]()


def _admit(b: Int, v: Int, greedy: Bool, temperature: Float32, top_k: Int, top_p: Float64,
           mut workspace: GenerationSamplingScratch) raises:
    """The policy's ranges, and the workspace grown to the rows."""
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


def generation_ruled_pick_rows(
    logits: FP, b: Int, l: Int, v: Int, greedy: Bool, temperature: Float32, top_k: Int, top_p: Float64, seed: UInt64,
    position: Int, rules: GenerationRules, table: List[Int32], held: Int, mut workspace: GenerationSamplingScratch,
) raises:
    """`generation_pick_rows` of rows 0 .. b - 1 after the generation's rules and cuts (transformer/generation_rules.mojo).
    `table` holds the sequences of `held` rows: b itself, or the rows of one step of a call's scores."""
    _admit(b, v, greedy, temperature, top_k, top_p, workspace)
    var second_words = 1 if greedy else ruled_words(b, v)
    if len(workspace.scores) < b * v:
        workspace.scores.resize(b * v, 0)
    if len(workspace.second) < second_words:
        workspace.second.resize(second_words, 0)
    var tp = FP(unsafe_from_address=Int(table.unsafe_ptr()))
    var sp = FP(unsafe_from_address=Int(workspace.scores.unsafe_ptr()))
    var wp = FP(unsafe_from_address=Int(workspace.work.unsafe_ptr()))
    rules_host(logits, tp, held, b, v, l, position, Float32(rules.penalty), rules_ban_units(tp, b), sp)
    if greedy:
        greedy_pick_rows_host(sp, b, 1, v, wp)
    else:
        ruled_sampling_host(sp, b, v, temperature, top_k, Float32(top_p), Float32(rules.typical), Float32(rules.epsilon),
                            Float32(rules.eta), seed, position, FP(unsafe_from_address=Int(workspace.keys.unsafe_ptr())),
                            FP(unsafe_from_address=Int(workspace.order.unsafe_ptr())), wp,
                            FP(unsafe_from_address=Int(workspace.second.unsafe_ptr())))
    _ = len(table)  # read through `tp`
    _ = workspace


def generation_ruled_scores(
    logits: List[Float32], steps: Int, b: Int, v: Int, greedy: Bool, temperature: Float32, top_k: Int, top_p: Float64,
    rules: GenerationRules, table: List[Int32], mut workspace: GenerationSamplingScratch,
) raises -> List[Float32]:
    """`generation_warp_rows` of a ruled call: every step's scores after the rules and, sampled, after the cuts."""
    var scores = List[Float32](unsafe_uninit_length=len(logits))  # every token's word is written
    var src = FP(unsafe_from_address=Int(logits.unsafe_ptr()))
    var dst = FP(unsafe_from_address=Int(scores.unsafe_ptr()))
    var lp = sampling_sort_length(v)
    for t in range(steps):  # driver-loop: over the generated steps (one (b, v) block each)
        generation_ruled_pick_rows(src.unsafe_offset(t * b * v), b, 1, v, greedy, temperature, top_k, top_p, UInt64(0), t,
                                   rules, table, b, workspace)
        var kept = dst.unsafe_offset(t * b * v)
        var made = FP(unsafe_from_address=Int(workspace.scores.unsafe_ptr()))
        var ids = FP(unsafe_from_address=Int(workspace.order.unsafe_ptr()))
        var work = FP(unsafe_from_address=Int(workspace.work.unsafe_ptr()))
        var second = FP(unsafe_from_address=Int(workspace.second.unsafe_ptr()))

        def _score(u: Int) {imm made, imm kept, imm ids, imm work, imm second, imm b, imm v, imm lp, imm temperature,
                            imm greedy}:
            if greedy:
                rules_shown_unit(u, made, kept)
            else:
                ruled_warp_unit(u, made, ids, work, second, b, v, lp, temperature, kept)

        host_parallelize(_score, b * v, b * v)
    _ = len(logits)  # read through `src`
    return scores^


def generation_pick_rows(
    logits: FP, b: Int, l: Int, v: Int, greedy: Bool, temperature: Float32, top_k: Int, top_p: Float64,
    seed: UInt64, row0: Int, position: Int, mut workspace: GenerationSamplingScratch,
) raises:
    """The pick of rows row0 .. row0 + b - 1 (row r's logits at its last position of l, V tokens) into the
    workspace; read each row's (token, lowest non-finite id or -1) with `generation_row_result`. The caller retains
    the logits' owner until this synchronous call returns."""
    _admit(b, v, greedy, temperature, top_k, top_p, workspace)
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
    Face's processed scores) on the CPU column: transformer/generation_sampling_f32.mojo `sampling_warp_unit` after the
    pick's own steps, so a score is finite exactly where the pick could fall. A GPU column runs the same units on the
    device (autograd/generation_ops.mojo `lm_warp_run`). `logits` holds steps x b rows of v. Only when asked: one sort a
    step, the rows and the inside of each over every core."""
    var scores = List[Float32](unsafe_uninit_length=len(logits))  # every rank writes its token's word
    var src = FP(unsafe_from_address=Int(logits.unsafe_ptr()))
    var dst = FP(unsafe_from_address=Int(scores.unsafe_ptr()))
    var lp = sampling_sort_length(v)
    for t in range(steps):  # driver-loop: over the generated steps (one (b, v) block each)
        var row = src.unsafe_offset(t * b * v)
        var kept = dst.unsafe_offset(t * b * v)
        generation_pick_rows(row, b, 1, v, False, temperature, top_k, top_p, UInt64(0), 0, t, workspace)
        var ids = FP(unsafe_from_address=Int(workspace.order.unsafe_ptr()))
        var work = FP(unsafe_from_address=Int(workspace.work.unsafe_ptr()))

        def _warp(u: Int) {imm row, imm kept, imm ids, imm work, imm b, imm v, imm lp, imm temperature}:
            sampling_warp_unit(u, row, ids, work, b, v, lp, temperature, kept)

        host_parallelize(_warp, b * v, b * v)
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
