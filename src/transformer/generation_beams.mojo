# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""One step of beam search, one body for the CPU column and every GPU: b prompts of k beams each, B = b k rows of the
model's batch.

THE STEP. Every row's log-probabilities (the logits less the logarithm of the sum of their exponentials), the
generation's rules over them (transformer/generation_rules.mojo), each row's running score added; then, a prompt at a
time, the best K = max(2, 1 + end ids) k of its k V sums by the sampler's network (equal sums: the lower beam, then the
lower id, first). A candidate ENDS when its id is an end id or the length is reached. From the K:

  the k that run on    the best k after 1e9 is taken from each one that ends
  the k finished       the best k of the finished held so far (first among equals) and of the K, each candidate's score
                       over (new tokens) ** length_penalty, less 1e9 for one that did not end or is not among the first
                       k, less 1e9 when early stopping finds every beam finished, less 1e9 when the prompt cannot improve
  the prompt improves  while the best running score, over (new tokens, or with "never" and a positive penalty the most
                       there can be) ** length_penalty, beats a finished one; once it does not it never does again

A SAMPLED SEARCH (Hugging Face's beam sample) makes the same step with two changes. The rules' scores also go through the
temperature and every cut of a sampled pick (a token left out is a banned one), and the K candidates are drawn without
replacement from the softmax of the k V sums, in place of the best ones, in the order they are drawn. The draw is the
top K of each sum plus its own standard Gumbel number, which has that law and that order (Kool, van Hoof and Welling,
arXiv:1903.06059): candidate t of the step's B V (in the order of the batch's rows, then of the ids) has the
sampler's word of row `step` and position t, `sampling_random(seed, step, t)`, its top 48 bits as u in (0, 1), and the number
-ln(-ln(1 - u)) (`beam_draw_unit`). So a draw is the search's own network over other keys, and the same on every column.

The search goes on while a prompt can improve, a beam is open (early stopping only) and a candidate did not end. A
non-finite logit ends it with a refusal.

THE STATE. One int32-word block beside the rows state (`beam_state`; a score is its bit pattern): per row the running
score, the finished score, flag, step, beam and id, and the row its caches come from; per prompt whether it improves, and
the four marks of its last step; the divisors by length; then per step every row's id and the beam it came from. No sequence is moved: the
finished ones are read back from the last two at the end (`beam_sequences`).

The caches of the rows that run on are those of the rows they came from (`beam_gather_unit`).
"""
from std.memory import bitcast
from checks.numerics import (
    pinned_mul_f32, portable_divf, portable_expf, portable_log1pf, portable_logf, portable_powf, _ftz_always,
)
from core.f32_pointer import FP, floats_of
from core.host_parallel import host_parallelize
from transformer.generation_rules import (
    CUT_PENALTY, CUT_TEMPERATURE, RULE_BANNED, RULE_COLUMNS, RULE_LENGTH, rules_host, rules_shown_unit, ruled_cuts_host,
    ruled_warp_unit, ruled_words, _sequence,
)
from transformer.generation_sampling_f32 import (
    SAMPLE_FAN, SAMPLE_NONE, SAMPLE_RW_BAD, SAMPLE_RW_TOKEN, SAMPLE_RW_TOTAL, SAMPLE_TILE,
    greedy_pick_rows_host, sampling_random, sampling_rank_id, sampling_row_word, sampling_sort_host, sampling_sort_length,
    sampling_sort_words, sampling_tiles, sampling_work_words, tree_levels,
    _add, _compensated_add, _host_scan_level, _ldi, _node, _o_sum, _scan_node, _sti,
)

comptime BEAM_FAR = Float32(-1.0e9)
comptime BEAM_EARLY_NO = 0
comptime BEAM_EARLY_YES = 1
comptime BEAM_EARLY_NEVER = 2

# the per-row groups of the state, B words each
comptime _RUN = 0
comptime _SCORE = 1
comptime _DONE = 2
comptime _STEP = 3
comptime _BEAM = 4
comptime _ID = 5
comptime BEAM_FROM = 6
comptime _GROUPS = 7
# a prompt's marks
comptime _M_IMPROVES = 0
comptime _M_OPEN = 1
comptime _M_GOES = 2
comptime _M_FAILED = 3
comptime _MARKS = 4
#: scratch words a finished beam of one prompt takes while the finished are merged
comptime BEAM_MERGE_WORDS = 5


def beam_state_words(b: Int, k: Int, most: Int) -> Int:
    return _o_record(b, k, most) + 2 * most * b * k


@always_inline
def _o_improves(b: Int, k: Int) -> Int:
    return _GROUPS * b * k


@always_inline
def _o_marks(b: Int, k: Int) -> Int:
    return _o_improves(b, k) + b


@always_inline
def _o_divisor(b: Int, k: Int) -> Int:
    return _o_marks(b, k) + _MARKS * b


@always_inline
def _o_record(b: Int, k: Int, most: Int) -> Int:
    return _o_divisor(b, k) + most + 1


def beam_fewest(ends: Int) -> Int:
    """The tokens a beam always has to go on with: one more than can end it, two without an end id."""
    return max(2, 1 + ends)


def beam_candidates(k: Int, v: Int, ends: Int) -> Int:
    return min(beam_fewest(ends) * k, k * v)


struct BeamDraw(Copyable, Movable):
    """How a search takes its candidates. `cuts`: the CUT_* words, of which a search that does not sample reads the penalty
    alone. Once a search."""
    var sample: Bool
    var top_k: Int
    var seed: UInt64
    var cuts: List[Float32]

    def __init__(out self):
        self.sample = False
        self.top_k = 0
        self.seed = 0
        self.cuts = List[Float32]()


def _word(value: Float32) -> Int32:
    return bitcast[DType.int32](value)


def beam_state(b: Int, k: Int, most: Int, length_penalty: Float64) -> List[Int32]:
    """The state before the first step: a prompt's first beam at 0 and the others far below, so that the first step's
    candidates are the first beam's; no beam finished. Once a search."""
    var w = List[Int32](length=beam_state_words(b, k, most), fill=Int32(0))
    var rows = b * k
    for r in range(rows):  # small-loop(the rows' state words)
        w[_RUN * rows + r] = _word(Float32(0) if r % k == 0 else BEAM_FAR)
        w[_SCORE * rows + r] = _word(BEAM_FAR)
        w[_STEP * rows + r] = Int32(-1)
        w[BEAM_FROM * rows + r] = Int32(r)
    for r in range(b):  # small-loop(the prompts' state words)
        w[_o_improves(b, k) + r] = Int32(1)
    var at = _o_divisor(b, k)
    for n in range(most + 1):  # small-loop(one divisor a length)
        var d = Float32(n)
        if length_penalty == 0.0 or n <= 1:
            d = Float32(1)
        elif length_penalty != 1.0:
            d = portable_powf(Float32(n), Float32(length_penalty))
        w[at + n] = _word(d)
    return w^


# ---------------------------------------------------------------- the units (host task or GPU thread)
# `work` is a sampler work area of B rows; the greedy units have left each row's largest logit's id and lowest
# non-finite id in its row words.

@always_inline
def beam_sum_unit(t: Int, logits: FP, work: FP, rows: Int, v: Int, l: Int):
    """Tile g of row r: the sum of exp(logit - the row's largest) over its ids, in id order."""
    var nt = sampling_tiles(v)
    var r = t // nt
    var g = t - r * nt
    var base = (r * l + l - 1) * v
    var largest = _ftz_always(logits[unsafe_offset=base + _largest(work, rows, v, r)])
    var total = Float32(0)
    var correction = Float32(0)
    for i in range(g * SAMPLE_TILE, min(g * SAMPLE_TILE + SAMPLE_TILE, v)):  # small-loop(SAMPLE_TILE ids: one tile)
        _compensated_add(portable_expf(_ftz_always(_ftz_always(logits[unsafe_offset=base + i]) - largest)), total, correction)
    work[unsafe_offset=_o_sum(rows, v) + _node(v, r, 0, g)] = total


@always_inline
def _largest(work: FP, rows: Int, v: Int, r: Int) -> Int:
    """The id of row r's largest logit; 0 for a refused row, whose sums nothing reads."""
    var token = _ldi(work, sampling_row_word(rows, v, r, SAMPLE_RW_TOKEN))
    return 0 if token == SAMPLE_NONE else token


@always_inline
def beam_total_unit(r: Int, work: FP, rows: Int, v: Int):
    """Row r: the root of its sum, and its logarithm."""
    var levels = tree_levels(sampling_tiles(v))
    if levels > 0:
        _scan_node(work, rows, v, r, levels, 0)
    work[unsafe_offset=sampling_row_word(rows, v, r, SAMPLE_RW_TOTAL)] = portable_logf(
        work[unsafe_offset=_o_sum(rows, v) + _node(v, r, levels, 0)])


@always_inline
def beam_logprob_unit(t: Int, logits: FP, work: FP, state: FP, rows: Int, v: Int, l: Int, add: Bool, dst: FP):
    """Log-probability t of the rows' B x V; with `add` (no rule stands between) its row's running score added."""
    var r = t // v
    var base = (r * l + l - 1) * v
    var below = _ftz_always(_ftz_always(logits[unsafe_offset=base + t - r * v])
                            - _ftz_always(logits[unsafe_offset=base + _largest(work, rows, v, r)]))
    var value = _ftz_always(below - work[unsafe_offset=sampling_row_word(rows, v, r, SAMPLE_RW_TOTAL)])
    dst[unsafe_offset=t] = _add(value, state[unsafe_offset=_RUN * rows + r]) if add else value


@always_inline
def beam_add_unit(t: Int, state: FP, v: Int, sums: FP):
    """Score t with its row's running score, in place."""
    sums[unsafe_offset=t] = _add(sums[unsafe_offset=t], state[unsafe_offset=t // v])


@always_inline
def beam_draw_unit(t: Int, sums: FP, seed: UInt64, step: Int, dst: FP):
    """The key a sampled search orders candidate t by: its sum plus its Gumbel number (the module's note). A banned one stays
    below every other."""
    var word = sampling_random(seed, step, t)
    var high = pinned_mul_f32(Float32(word >> 40), Float32(5.960464477539063e-08))  # 2^-24
    var low = pinned_mul_f32(Float32(((word >> 16) & UInt64(0xFFFFFF)) | UInt64(1)), Float32(3.552713678800501e-15))  # 2^-48
    var u = min(_add(high, low), Float32(0.99999994))
    dst[unsafe_offset=t] = _add(sums[unsafe_offset=t], -portable_logf(-portable_log1pf(-u)))


@always_inline
def _ends_at(token: Int, ends: FP, n_ends: Int, last: Bool) -> Bool:
    var hit = last
    for i in range(n_ends):  # small-loop(the end ids)
        hit = hit or token == _ldi(ends, i)
    return hit


@always_inline
def _follows(score: Float32, at: Int, before: Float32, before_at: Int, first: Bool) -> Bool:
    """Whether (score, at) comes after (before, before_at) in descending order, the lower place first among equals."""
    return first or score < before or (score == before and at > before_at)


@always_inline
def beam_row_unit(r: Int, sums: FP, order: FP, work: FP, state: FP, merge: FP, bad: FP, ends: FP, n_ends: Int, b: Int,
                  k: Int, v: Int, most: Int, candidates: Int, early: Int, longest: Bool, step: Int, next: FP):
    """Prompt r's step from its sums and the order of its candidates (the module's note). `next`: the B ids the rows run on
    with. `longest`: "never" with a positive penalty."""
    var rows = b * k
    var marks = _o_marks(b, k) + _MARKS * r
    var failed = False
    for j in range(k):  # small-loop(the beams of one prompt)
        var token = _ldi(work, sampling_row_word(rows, v, r * k + j, SAMPLE_RW_BAD))
        if token != SAMPLE_NONE:
            _sti(bad, r * k + j, token)
            failed = True
    _sti(state, marks + _M_FAILED, 1 if failed else 0)
    if failed:
        return
    var lp = sampling_sort_length(k * v)
    var last = step + 1 >= most
    var record = _o_record(b, k, most) + step * rows
    var goes = False
    # the beams that run on
    var before = Float32(0)
    var before_at = -1
    for j in range(k):  # small-loop(the beams of one prompt)
        var best = -1
        var best_score = Float32(0)
        var best_id = 0
        for c in range(candidates):  # small-loop(the candidates of one prompt)
            var id = sampling_rank_id(order, r, c, lp)
            var score = sums[unsafe_offset=r * k * v + id]
            if _ends_at(id % v, ends, n_ends, last):
                score = _add(score, BEAM_FAR)
            else:
                goes = True
            if _follows(score, c, before, before_at, j == 0) and (best < 0 or score > best_score):
                best = c
                best_score = score
                best_id = id
        before = best_score
        before_at = best
        var row = r * k + j
        state[unsafe_offset=_RUN * rows + row] = best_score
        _sti(state, BEAM_FROM * rows + row, r * k + best_id // v)
        _sti(state, record + row, best_id % v)
        _sti(state, record + most * rows + row, best_id // v)
        _sti(next, row, best_id % v)
    # the finished
    var full = early == BEAM_EARLY_YES
    for j in range(k):  # small-loop(the beams of one prompt)
        full = full and _ldi(state, _DONE * rows + r * k + j) != 0
    var improves = _ldi(state, _o_improves(b, k) + r) != 0
    var divisor = state[unsafe_offset=_o_divisor(b, k) + step + 1]
    var mine = merge.unsafe_offset(r * k * BEAM_MERGE_WORDS)
    for j in range(k):  # small-loop(the beams of one prompt)
        var best = -1
        var best_score = Float32(0)
        for e in range(k + candidates):  # small-loop(the finished and the candidates of one prompt)
            var score: Float32
            if e < k:
                score = state[unsafe_offset=_SCORE * rows + r * k + e]
            else:
                var id = sampling_rank_id(order, r, e - k, lp)
                score = portable_divf(sums[unsafe_offset=r * k * v + id], divisor)
                if full:
                    score = _add(score, BEAM_FAR)
                if not improves:
                    score = _add(score, BEAM_FAR)
                if e - k >= k or not _ends_at(id % v, ends, n_ends, last):
                    score = _add(score, BEAM_FAR)
            if _follows(score, e, before, before_at, j == 0) and (best < 0 or score > best_score):
                best = e
                best_score = score
        before = best_score
        before_at = best
        var at = j * BEAM_MERGE_WORDS
        mine[unsafe_offset=at] = best_score
        if best < k:
            for w in range(1, BEAM_MERGE_WORDS):  # small-loop(a finished beam's four other words)
                mine[unsafe_offset=at + w] = state[unsafe_offset=(_SCORE + w) * rows + r * k + best]
        else:
            var id = sampling_rank_id(order, r, best - k, lp)
            _sti(mine, at + 1, 1 if best - k < k and _ends_at(id % v, ends, n_ends, last) else 0)
            _sti(mine, at + 2, step)
            _sti(mine, at + 3, id // v)
            _sti(mine, at + 4, id % v)
    var closed = True
    var finished = False
    for j in range(k):  # small-loop(the beams of one prompt)
        for w in range(BEAM_MERGE_WORDS):  # small-loop(a finished beam's words)
            state[unsafe_offset=(_SCORE + w) * rows + r * k + j] = mine[unsafe_offset=j * BEAM_MERGE_WORDS + w]
        var done = _ldi(mine, j * BEAM_MERGE_WORDS + 1) != 0
        closed = closed and done
        finished = finished or done
    # the least a running beam has to beat: the last merged score (they fall) for a finished beam, the far one for an open
    var worst = mine[unsafe_offset=(k - 1) * BEAM_MERGE_WORDS] if finished else BEAM_FAR
    if not closed:
        worst = min(worst, BEAM_FAR)
    var reach = portable_divf(state[unsafe_offset=_RUN * rows + r * k],
                              state[unsafe_offset=_o_divisor(b, k) + (most if longest else step + 1)])
    improves = improves and reach > worst
    _sti(state, _o_improves(b, k) + r, 1 if improves else 0)
    _sti(state, marks + _M_IMPROVES, 1 if improves else 0)
    _sti(state, marks + _M_OPEN, 0 if closed else 1)
    _sti(state, marks + _M_GOES, 1 if goes else 0)


@always_inline
def beam_finish_unit(state: FP, rows_state: FP, b: Int, k: Int, early: Int):
    """After every prompt's step: the alive word, the refusal and the position."""
    var rows = b * k
    var improves = False
    var is_open = False
    var goes = False
    var refused = -1
    for r in range(b):  # small-loop(the prompts' marks)
        var marks = _o_marks(b, k) + _MARKS * r
        if _ldi(state, marks + _M_FAILED) != 0:
            for j in range(k):  # small-loop(a refusal's rows, once a search)
                if refused < 0 and _ldi(rows_state, 2 * rows + r * k + j) >= 0:
                    refused = _ldi(rows_state, 2 * rows + r * k + j)
            continue
        improves = improves or _ldi(state, marks + _M_IMPROVES) != 0
        is_open = is_open or _ldi(state, marks + _M_OPEN) != 0
        goes = goes or _ldi(state, marks + _M_GOES) != 0
    var alive = refused < 0 and improves and goes and (early != BEAM_EARLY_YES or is_open)
    _sti(rows_state, 3 * rows, 1 if alive else 0)
    _sti(rows_state, 3 * rows + 1, refused)
    _sti(rows_state, 3 * rows + 2, _ldi(rows_state, 3 * rows + 2) + 1)


@always_inline
def beam_gather_unit(t: Int, src: FP, origin: FP, rows: Int, width: Int, dst: FP):
    """Word t of the rows' `width` words each, from the row each came from."""
    var r = t // width
    dst[unsafe_offset=t] = src[unsafe_offset=_ldi(origin, r) * width + t - r * width]


@always_inline
def beam_sequence_unit(t: Int, gathered: FP, next: FP, table: FP, rows: Int, length: Int):
    """Id t of the rules' sequences after the step: the gathered row's, then the row's new id at `length`."""
    var columns = _ldi(table, RULE_COLUMNS)
    var r = t // columns
    var i = t - r * columns
    _sti(_sequence(table, rows, r), i, _ldi(next, r) if i == length else _ldi(gathered, t))


# ---------------------------------------------------------------- the host step

struct BeamScratch(Movable):
    """The host step's working words, held by the search across its steps (or by the call that asks for its scores): grown at
    the first step, then the same memory at every one. A step reads none of them before it has written it."""
    var work: List[Float32]
    var first: List[Float32]
    var rule: List[Float32]
    var keys: List[Float32]
    var order: List[Float32]
    var cut: List[Float32]
    var second: List[Float32]
    var sums: List[Float32]
    var drawn: List[Float32]
    var merge: List[Float32]
    var kept: List[Float32]

    def __init__(out self):
        self.work = List[Float32]()
        self.first = List[Float32]()
        self.rule = List[Float32]()
        self.keys = List[Float32]()
        self.order = List[Float32]()
        self.cut = List[Float32]()
        self.second = List[Float32]()
        self.sums = List[Float32]()
        self.drawn = List[Float32]()
        self.merge = List[Float32]()
        self.kept = List[Float32]()


def _room(mut words: List[Float32], count: Int) -> FP:
    """`count` words of one of the scratch's lists, which its holder keeps past the step."""
    if len(words) < count:
        words.resize(count, Float32(0))
    return floats_of(words)


def beam_scores_host(logits: FP, rows: Int, l: Int, v: Int, state: FP, add: Bool, table: FP, ruled: Bool, position: Int,
                     bans: Int, draw: BeamDraw, fewest: Int, work: FP, mut scratch: BeamScratch, dst: FP):
    """The rows' log-probabilities after the generation's rules and, in a sampled search, its temperature and cuts: B x V
    words into `dst`, a token left out RULE_BANNED. With `add` (no rule, no sampling) each row's running score is added."""
    var nt = sampling_tiles(v)
    var levels = tree_levels(nt)
    greedy_pick_rows_host(logits, rows, l, v, work)

    def _sum(t: Int) {imm logits, imm work, imm rows, imm v, imm l}:
        beam_sum_unit(t, logits, work, rows, v, l)

    host_parallelize(_sum, rows * nt, 16 * rows * v)
    for level in range(1, levels):  # driver-loop: over the tree's levels below the root
        _host_scan_level(work, rows, v, level)

    def _total(r: Int) {imm work, imm rows, imm v}:
        beam_total_unit(r, work, rows, v)

    host_parallelize(_total, rows, SAMPLE_FAN * rows)
    var logprobs = _room(scratch.first, rows * v) if ruled or draw.sample else dst

    def _logprob(t: Int) {imm logits, imm work, imm state, imm rows, imm v, imm l, imm add, imm logprobs}:
        beam_logprob_unit(t, logits, work, state, rows, v, l, add, logprobs)

    host_parallelize(_logprob, rows * v, 4 * rows * v)
    var scores = logprobs
    if ruled:
        scores = _room(scratch.rule, rows * v) if draw.sample else dst
        rules_host(logprobs, table, rows, rows, v, 1, position, draw.cuts[CUT_PENALTY], bans, scores)
    if draw.sample:
        var keys = _room(scratch.keys, sampling_sort_words(rows, v))
        var order = _room(scratch.order, sampling_sort_words(rows, v))
        var cut = _room(scratch.cut, sampling_work_words(rows, v))
        var second = _room(scratch.second, ruled_words(rows, v))
        ruled_cuts_host(scores, rows, v, draw.top_k, draw.cuts, fewest, draw.seed, position, keys, order, cut, second)
        var lp = sampling_sort_length(v)
        var temperature = draw.cuts[CUT_TEMPERATURE]

        def _warp(t: Int) {imm scores, imm order, imm cut, imm second, imm rows, imm v, imm lp, imm temperature, imm dst}:
            ruled_warp_unit(t, scores, order, cut, second, rows, v, lp, temperature, RULE_BANNED, dst)

        host_parallelize(_warp, rows * v, rows * v)


def beam_step_scores_host(logits: FP, rows: Int, v: Int, table: FP, bans: Int, draw: BeamDraw, ends: Int,
                          mut scratch: BeamScratch, dst: FP):
    """What generate returns as a step's scores of a search: `beam_scores_host`, minus infinity for a token left out.
    `table` holds the rows' sequences up to the step."""
    var work = _room(scratch.work, sampling_work_words(rows, v))
    beam_scores_host(logits, rows, 1, v, logits, False, table, True, 0, bans, draw, beam_fewest(ends), work, scratch, dst)

    def _shown(t: Int) {imm dst}:
        rules_shown_unit(t, dst, dst)

    host_parallelize(_shown, rows * v, rows * v)


def beam_step_host(logits: FP, l: Int, v: Int, b: Int, k: Int, most: Int, rows_state: FP, n_ends: Int, state: FP,
                   table: FP, ruled: Bool, bans: Int, draw: BeamDraw, early: Int, longest: Bool, mut scratch: BeamScratch,
                   next: FP):
    """One step on the host pool: B rows of logits at the last of l positions. The state, the rules' sequences and `next`
    move on; the alive word and a refusal are in the rows state. Nothing is allocated after the first step (`scratch`)."""
    var rows = b * k
    var step = _ldi(rows_state, 3 * rows + 2)
    var work = _room(scratch.work, sampling_work_words(rows, v))
    var sums = _room(scratch.sums, rows * v)
    var add = not ruled and not draw.sample
    beam_scores_host(logits, rows, l, v, state, add, table, ruled, step, bans, draw, beam_fewest(n_ends), work, scratch, sums)
    if not add:

        def _add_run(t: Int) {imm state, imm v, imm sums}:
            beam_add_unit(t, state, v, sums)

        host_parallelize(_add_run, rows * v, rows * v)
    var ordered = sums
    if draw.sample:
        ordered = _room(scratch.drawn, rows * v)
        var seed = draw.seed

        def _draw(t: Int) {imm sums, imm seed, imm step, imm ordered}:
            beam_draw_unit(t, sums, seed, step, ordered)

        host_parallelize(_draw, rows * v, 8 * rows * v)
    var lp = sampling_sort_length(k * v)
    var keys = _room(scratch.keys, b * lp)  # (the cuts of `beam_scores_host` are done with these two)
    var order = _room(scratch.order, b * lp)
    var merge = _room(scratch.merge, rows * BEAM_MERGE_WORDS)
    sampling_sort_host(ordered, b, 1, k * v, keys, order)
    var candidates = beam_candidates(k, v, n_ends)
    var bad = rows_state.unsafe_offset(2 * rows)
    var ends = rows_state.unsafe_offset(3 * rows + 4)

    def _prompt(r: Int) {imm sums, imm order, imm work, imm state, imm merge, imm bad, imm ends, imm n_ends, imm b, imm k,
                         imm v, imm most, imm candidates, imm early, imm longest, imm step, imm next}:
        beam_row_unit(r, sums, order, work, state, merge, bad, ends, n_ends, b, k, v, most, candidates, early, longest,
                      step, next)

    host_parallelize(_prompt, b, 4 * b * k * candidates)
    beam_finish_unit(state, rows_state, b, k, early)
    if ruled:
        var columns = _ldi(table, RULE_COLUMNS)
        var gathered = _room(scratch.kept, rows * columns)
        beam_gather_host(_sequence(table, rows, 0), state, b, k, columns, gathered)
        var length = _ldi(table, RULE_LENGTH) + step

        def _sequence_row(r: Int) {imm gathered, imm next, imm table, imm rows, imm length, imm columns}:
            for i in range(columns):  # small-loop(one row's ids)
                beam_sequence_unit(r * columns + i, gathered, next, table, rows, length)

        host_parallelize(_sequence_row, rows, rows * columns)


def beam_gather_host(src: FP, state: FP, b: Int, k: Int, width: Int, dst: FP):
    """`beam_gather_unit` over every row on the host pool."""
    var rows = b * k
    var origin = state.unsafe_offset(BEAM_FROM * rows)

    def _row(r: Int) {imm src, imm origin, imm rows, imm width, imm dst}:
        for i in range(width):  # small-loop(one row's words)
            beam_gather_unit(r * width + i, src, origin, rows, width, dst)

    host_parallelize(_row, rows, rows * width)


struct BeamAnswer(Movable):
    """A search's sequences: b x returned rows of l + `wrote` ids, `wrote` the longest continuation among them. For each new
    id the row of the batch it was chosen from (-1 past a sequence's end), and each sequence's score."""
    var ids: List[Int32]
    var wrote: Int
    var origins: List[Int32]
    var scores: List[Float32]

    def __init__(out self):
        self.ids = List[Int32]()
        self.wrote = 0
        self.origins = List[Int32]()
        self.scores = List[Float32]()


def beam_sequences(state: List[Int32], prompt: List[Int32], b: Int, k: Int, l: Int, most: Int, returned: Int,
                   pad: Int) -> BeamAnswer:
    """The best `returned` finished sequences of every prompt, the best first; a shorter one is padded. `prompt` holds b k
    rows. Once a search: a walk back through each sequence's steps."""
    var rows = b * k
    var answer = BeamAnswer()
    var wrote = 0
    for r in range(b):  # driver-loop: over the prompts
        for j in range(returned):  # small-loop(the returned beams)
            wrote = max(wrote, Int(state[_STEP * rows + r * k + j]) + 1)
            answer.scores.append(bitcast[DType.float32](state[_SCORE * rows + r * k + j]))
    answer.wrote = wrote
    answer.origins = List[Int32](length=b * returned * wrote, fill=Int32(-1))
    var out = List[Int32](length=b * returned * (l + wrote), fill=Int32(pad))
    var ids = _o_record(b, k, most)
    for r in range(b):  # driver-loop: over the prompts
        for j in range(returned):  # small-loop(the returned beams)
            var at = (r * returned + j) * (l + wrote)
            for i in range(l):  # small-loop(one prompt's ids)
                out[at + i] = prompt[r * k * l + i]
            var step = Int(state[_STEP * rows + r * k + j])
            if step < 0:
                continue
            out[at + l + step] = state[_ID * rows + r * k + j]
            var beam = Int(state[_BEAM * rows + r * k + j])
            var from_at = (r * returned + j) * wrote
            answer.origins[from_at + step] = Int32(r * k + beam)
            step -= 1
            while step >= 0:  # small-loop(one sequence's steps)
                out[at + l + step] = state[ids + step * rows + r * k + beam]
                beam = Int(state[ids + (most + step) * rows + r * k + beam])
                answer.origins[from_at + step] = Int32(r * k + beam)
                step -= 1
    answer.ids = out^
    return answer^


struct BeamPaths(Movable):
    """The sequences whose forwards hold every row of every step of a search, which moved its rows from step to step: row r
    of step t fed its prompt and the t ids behind it. A path is such a sequence with no longer one behind it; the longest
    come first. `ids`: `count` rows of `width` ids, 0 past a path's length; `path_of`: of each (step, row), its path."""
    var count: Int
    var width: Int
    var lengths: List[Int]
    var ids: List[Int32]
    var path_of: List[Int]

    def __init__(out self, state: List[Int32], prompt: List[Int32], b: Int, k: Int, l: Int, most: Int, steps: Int):
        """Once a call that asks for a search's scores, logits or attentions: a walk back from each path's last step."""
        var rows = b * k
        self.count = 0
        self.width = l + steps - 1
        self.lengths = List[Int]()
        self.ids = List[Int32]()
        self.path_of = List[Int](length=steps * rows, fill=-1)
        var record = _o_record(b, k, most)
        for t in range(steps - 1, -1, -1):  # driver-loop: over the search's steps (id words)
            for r in range(rows):  # small-loop(the rows of one step)
                if self.path_of[t * rows + r] >= 0:
                    continue
                var at = self.count * self.width
                for _ in range(self.width):  # small-loop(one path's ids)
                    self.ids.append(Int32(0))
                for i in range(l):  # small-loop(one prompt's ids)
                    self.ids[at + i] = prompt[r * l + i]
                var row = r
                var u = t
                while u > 0:  # small-loop(one path's steps)
                    if self.path_of[u * rows + row] < 0:
                        self.path_of[u * rows + row] = self.count
                    var before = (u - 1) * rows + row
                    self.ids[at + l + u - 1] = state[record + before]
                    row = r // k * k + Int(state[record + most * rows + before])
                    u -= 1
                for j in range(k):  # small-loop(the beams of one prompt: they all start as it)
                    if self.path_of[r // k * k + j] < 0:
                        self.path_of[r // k * k + j] = self.count
                self.lengths.append(l + t)
                self.count += 1

    def batch(self, first: Int, count: Int, n: Int) -> List[Int32]:
        """The first n ids of `count` paths from path `first` on."""
        var fed = List[Int32](capacity=count * n)
        for p in range(first, first + count):  # small-loop(one batch's rows)
            for i in range(n):  # small-loop(one path's ids)
                fed.append(self.ids[p * self.width + i])
        return fed^

    def sequences(self, prompt_rows: Int, step: Int, l: Int) -> List[Int32]:
        """The rows' sequences before step `step`: B rows of l + step ids."""
        var n = l + step
        var fed = List[Int32](capacity=prompt_rows * n)
        for r in range(prompt_rows):  # small-loop(the rows of one step)
            var at = self.path_of[step * prompt_rows + r] * self.width
            for i in range(n):  # small-loop(one row's ids)
                fed.append(self.ids[at + i])
        return fed^
