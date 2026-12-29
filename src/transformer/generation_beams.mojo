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

The search goes on while a prompt can improve, a beam is open (early stopping only) and a candidate did not end. A
non-finite logit ends it with a refusal.

THE STATE. One int32-word block beside the rows state (`beam_state`; a score is its bit pattern): per row the running
score, the finished score, flag, step, beam and id, and the row its caches come from; per prompt whether it improves, and
the four marks of its last step; the divisors by length; then per step every row's id and the beam it came from. No sequence is moved: the
finished ones are read back from the last two at the end (`beam_sequences`).

The caches of the rows that run on are those of the rows they came from (`beam_gather_unit`).
"""
from std.memory import bitcast
from checks.numerics import portable_divf, portable_expf, portable_logf, portable_powf, _ftz_always
from core.f32_pointer import FP
from core.host_parallel import host_parallelize
from transformer.generation_rules import RULE_COLUMNS, RULE_LENGTH, rules_host, _sequence
from transformer.generation_sampling_f32 import (
    SAMPLE_FAN, SAMPLE_NONE, SAMPLE_RW_BAD, SAMPLE_RW_TOKEN, SAMPLE_RW_TOTAL, SAMPLE_TILE,
    greedy_pick_rows_host, sampling_rank_id, sampling_row_word, sampling_sort_host, sampling_sort_length, sampling_tiles,
    sampling_work_words, tree_levels,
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


def beam_candidates(k: Int, v: Int, ends: Int) -> Int:
    return min(max(2, 1 + ends) * k, k * v)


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
    """Prompt r's step from its sorted sums (the module's note). `next`: the B ids the rows run on with. `longest`: "never"
    with a positive penalty."""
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

def beam_step_host(logits: FP, l: Int, v: Int, b: Int, k: Int, most: Int, rows_state: FP, n_ends: Int, state: FP,
                   table: FP, ruled: Bool, penalty: Float32, bans: Int, early: Int, longest: Bool, next: FP):
    """One step on the host pool: B rows of logits at the last of l positions. The state, the rules' sequences and `next`
    move on; the alive word and a refusal are in the rows state. The scratch is of one step (B x V words and the network's:
    small next to the model's own logits)."""
    var rows = b * k
    var step = _ldi(rows_state, 3 * rows + 2)
    var nt = sampling_tiles(v)
    var levels = tree_levels(nt)
    var work_words = List[Float32](length=sampling_work_words(rows, v), fill=Float32(0))
    var sum_words = List[Float32](unsafe_uninit_length=rows * v)  # every word written below
    var rule_words = List[Float32](unsafe_uninit_length=rows * v if ruled else 1)
    var work = FP(unsafe_from_address=Int(work_words.unsafe_ptr()))
    var sums = FP(unsafe_from_address=Int(sum_words.unsafe_ptr()))
    greedy_pick_rows_host(logits, rows, l, v, work)

    def _sum(t: Int) {imm logits, imm work, imm rows, imm v, imm l}:
        beam_sum_unit(t, logits, work, rows, v, l)

    host_parallelize(_sum, rows * nt, 16 * rows * v)
    for level in range(1, levels):  # driver-loop: over the tree's levels below the root
        _host_scan_level(work, rows, v, level)

    def _total(r: Int) {imm work, imm rows, imm v}:
        beam_total_unit(r, work, rows, v)

    host_parallelize(_total, rows, SAMPLE_FAN * rows)
    var add = not ruled
    var logprobs = FP(unsafe_from_address=Int(rule_words.unsafe_ptr())) if ruled else sums

    def _logprob(t: Int) {imm logits, imm work, imm state, imm rows, imm v, imm l, imm add, imm logprobs}:
        beam_logprob_unit(t, logits, work, state, rows, v, l, add, logprobs)

    host_parallelize(_logprob, rows * v, 4 * rows * v)
    if ruled:
        rules_host(logprobs, table, rows, rows, v, 1, step, penalty, bans, sums)

        def _add_run(t: Int) {imm state, imm v, imm sums}:
            beam_add_unit(t, state, v, sums)

        host_parallelize(_add_run, rows * v, rows * v)
    var lp = sampling_sort_length(k * v)
    var key_words = List[Float32](unsafe_uninit_length=b * lp)
    var order_words = List[Float32](unsafe_uninit_length=b * lp)
    var merge_words = List[Float32](unsafe_uninit_length=rows * BEAM_MERGE_WORDS)
    var order = FP(unsafe_from_address=Int(order_words.unsafe_ptr()))
    var merge = FP(unsafe_from_address=Int(merge_words.unsafe_ptr()))
    sampling_sort_host(sums, b, 1, k * v, FP(unsafe_from_address=Int(key_words.unsafe_ptr())), order)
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
        var kept = List[Float32](unsafe_uninit_length=rows * columns)
        var gathered = FP(unsafe_from_address=Int(kept.unsafe_ptr()))
        beam_gather_host(_sequence(table, rows, 0), state, b, k, columns, gathered)
        var length = _ldi(table, RULE_LENGTH) + step

        def _sequence_row(r: Int) {imm gathered, imm next, imm table, imm rows, imm length, imm columns}:
            for i in range(columns):  # small-loop(one row's ids)
                beam_sequence_unit(r * columns + i, gathered, next, table, rows, length)

        host_parallelize(_sequence_row, rows, rows * columns)
        _ = len(kept)
    _ = len(work_words)  # read through the pointers above
    _ = len(sum_words)
    _ = len(rule_words)
    _ = len(key_words)
    _ = len(order_words)
    _ = len(merge_words)


def beam_gather_host(src: FP, state: FP, b: Int, k: Int, width: Int, dst: FP):
    """`beam_gather_unit` over every row on the host pool."""
    var rows = b * k
    var origin = state.unsafe_offset(BEAM_FROM * rows)

    def _row(r: Int) {imm src, imm origin, imm rows, imm width, imm dst}:
        for i in range(width):  # small-loop(one row's words)
            beam_gather_unit(r * width + i, src, origin, rows, width, dst)

    host_parallelize(_row, rows, rows * width)


def beam_sequences(state: List[Int32], prompt: List[Int32], b: Int, k: Int, l: Int, most: Int, returned: Int, pad: Int,
                   mut wrote: Int) -> List[Int32]:
    """The best `returned` finished sequences of every prompt, the best first: b x returned rows of l + `wrote` ids, `wrote`
    the longest continuation among them; a shorter one is padded. `prompt` holds b k rows. Once a search: a walk back
    through each sequence's steps."""
    var rows = b * k
    wrote = 0
    for r in range(b):  # driver-loop: over the prompts
        for j in range(returned):  # small-loop(the returned beams)
            wrote = max(wrote, Int(state[_STEP * rows + r * k + j]) + 1)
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
            step -= 1
            while step >= 0:  # small-loop(one sequence's steps)
                out[at + l + step] = state[ids + step * rows + r * k + beam]
                beam = Int(state[ids + (most + step) * rows + r * k + beam])
                step -= 1
    return out^
