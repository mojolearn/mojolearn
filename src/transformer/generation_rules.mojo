# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""What a generation's settings make of a step's logits before a token is picked, one body for the CPU column and every GPU.

THE RULES change scores, in this order: the repetition penalty, then the bans (a repeated n-gram, a bad word, an end id
before the shortest length), then a forced first or last token. A banned token's score is RULE_BANNED, the lowest finite
float: finite, so the pick's refusal of a non-finite logit stays the model's own, and below every logit, so greedy
picking takes one only when every token is banned (the lowest id then), and sampling never draws one but there. The
logit of a banned token is not read.

  repetition penalty p   a token of the row's sequence (prompt and new ids): score / p, score * p for a negative one
  n-gram size n          the token that would complete an n-gram the row holds already
  bad words              the last token of a listed sequence whose others end the row; one longer than the row bans nothing
  shortest length        every end id while the row is shorter than it
  forced ids             the one after a prompt of one token, the ones of the last step: 0, every other token banned

THE CUTS leave out more of a sampled distribution, each over the probabilities of what the one before left: top-h after the
temperature, then top_k and top_p, then the others in this order. The ranks are sorted, so what each leaves is a run of
ranks [first, last):

  top-h h          the first of the 100 best ranks while the sum of their terms -p ln p is at most h times the whole sum, the
                   probabilities taken over the 100; the most likely token stays. With S the sum of the weights a term
                   times S is w (e + ln S), so nothing is divided and h = 1 leaves the 100
  min_p            the probabilities below min_p times the largest one are out: a weight is that ratio already, one compare
  typical mass m   the tokens whose surprise is nearest the entropy, the fewest that reach m, a tie with the last kept whole.
                   With e(i) = (the largest logit - logit i) / temperature and E the mean of e, a token's distance is
                   |e(i) - E|: the logarithm of the sum is in both and cancels, so no logarithm is taken
  epsilon          the probabilities below epsilon are out
  eta              the probabilities below min(eta, sqrt(eta) exp(-entropy)) are out
                   (of these two, the most likely token left and its ties always stay)

A sampled beam search has every cut but top-h leave at least `fewest` tokens (1 + the end ids, and 2 without one), so that
a beam always has one that does not end it; every other sampled call has it 1.

E needs one more prefix sum than the sampler's, of weight times e: it is made by the same tile and tree units over a
second work area of the same layout (`ruled_words`), so every prefix is the sampler's own (`_prefix`).

The rules are independent units: one a score, one a (row, column of the sequence), one a (row, sequence, bad word or end
id). Two units that write one score write the same word. A row's searches are bisections of the ranks.

THE TABLE. One int32-word array beside the rows state holds a stream's rules and its rows' sequences
(`GenerationRules.table`): RULE_HEAD words, the forced last ids, the end ids, where each bad word starts, the bad words'
ids, then a row of `columns` ids a sequence, to which every step appends (`rules_append_unit`).
"""
from std.memory import bitcast
from core.f32_pointer import FP
from core.host_parallel import host_parallelize
from checks.numerics import identical_sqrt, portable_divf, portable_expf, portable_logf, pinned_mul_f32, _ftz_always
from transformer.generation_sampling_f32 import (
    SAMPLE_FAN, SAMPLE_FIND_COUNT, SAMPLE_FIND_DRAW, SAMPLE_NONE, SAMPLE_ROW_WORDS, SAMPLE_RW_COUNT, SAMPLE_RW_KEEP,
    SAMPLE_RW_RETAINED, SAMPLE_RW_TARGET, SAMPLE_RW_TOKEN, SAMPLE_TILE,
    greedy_pick_rows_host, sampling_count_finish, sampling_find_unit, sampling_random, sampling_rank_id,
    sampling_row_word, sampling_scan_unit, sampling_sort_host, sampling_sort_length, sampling_tile_unit, sampling_tiles,
    sampling_total_unit, sampling_work_words, tree_levels, tree_size,
    _add, _compensated_add, _host_min_level, _kept_ranks, _ldi, _node, _nodes, _o_sum, _prefix, _root_min, _sampling_key,
    _sampling_weight, _scan_node, _sti,
)

#: the score of a token no pick may take
comptime RULE_BANNED = Float32(-3.4028234663852886e38)
#: and as a call returns it: minus infinity
comptime RULE_REMOVED = bitcast[DType.float32](UInt32(0xFF800000))

# the table's first words
comptime RULE_COLUMNS = 0  # ids a row of the sequences holds
comptime RULE_LENGTH = 1  # the sequences' length at output position 0
comptime RULE_NGRAM = 2  # 0: no n-gram rule
comptime RULE_SHORTEST = 3  # an end id is banned below this length
comptime RULE_FIRST = 4  # the id forced after a prompt of one token, -1 none
comptime RULE_LAST = 5  # the length at which the last ids are forced, -1 none
comptime RULE_LAST_IDS = 6  # how many
comptime RULE_ENDS = 7  # the end ids the shortest length bans
comptime RULE_WORDS = 8  # the bad words
comptime RULE_SEQUENCES = 9  # where the rows' ids start
comptime RULE_HEAD = 10

#: the ranks top-h reads, Hugging Face's TopHLogitsWarper's
comptime TOP_H_RANKS = 100

# the floats of a sampled step's cuts, in the order every column passes them
comptime CUT_TEMPERATURE = 0
comptime CUT_TOP_P = 1
comptime CUT_PENALTY = 2
comptime CUT_TYPICAL = 3
comptime CUT_EPSILON = 4
comptime CUT_ETA = 5
comptime CUT_MIN_P = 6
comptime CUT_TOP_H = 7
comptime CUT_FLOATS = 8


struct GenerationRules(Copyable, Movable):
    """The settings of one generation that change its scores; the neutral values change nothing."""
    var penalty: Float64
    var ngram: Int
    var shortest: Int  # a length, the prompt counted
    var words: List[List[Int]]
    var first: Int  # -1: none
    var last: List[Int]
    var typical: Float64
    var epsilon: Float64
    var eta: Float64
    var min_p: Float64
    var top_h: Float64  # 0: none

    def __init__(out self):
        self.penalty = 1.0
        self.ngram = 0
        self.shortest = 0
        self.words = List[List[Int]]()
        self.first = -1
        self.last = List[Int]()
        self.typical = 1.0
        self.epsilon = 0.0
        self.eta = 0.0
        self.min_p = 0.0
        self.top_h = 0.0

    def changes_scores(self) -> Bool:
        return (self.penalty != 1.0 or self.ngram > 0 or self.shortest > 0 or len(self.words) > 0 or self.first >= 0
                or len(self.last) > 0)

    def cuts(self) -> Bool:
        return self.typical < 1.0 or self.epsilon > 0.0 or self.eta > 0.0 or self.min_p > 0.0 or self.top_h > 0.0

    def floats(self, temperature: Float32, top_p: Float32) -> List[Float32]:
        """The CUT_* words of a call. Once a read."""
        return [temperature, top_p, Float32(self.penalty), Float32(self.typical), Float32(self.epsilon), Float32(self.eta),
                Float32(self.min_p), Float32(self.top_h)]

    def read_by(self, greedy: Bool) -> Bool:
        """Whether a pick reads any of them: a greedy one reads no cut."""
        return self.changes_scores() or (not greedy and self.cuts())

    def table(self, prompt: List[Int32], b: Int, l: Int, maximum: Int, eos: List[Int]) -> List[Int32]:
        """The table of b rows of l prompt ids that take `maximum` new ones. Once a stream."""
        var columns = l + maximum
        var out: List[Int32] = [
            Int32(columns), Int32(l), Int32(self.ngram), Int32(self.shortest), Int32(self.first),
            Int32(l + maximum - 1 if len(self.last) > 0 else -1), Int32(len(self.last)),
            Int32(len(eos) if self.shortest > 0 else 0), Int32(len(self.words)), 0,
        ]
        for k in range(len(self.last)):  # small-loop(the forced last ids)
            out.append(Int32(self.last[k]))
        if self.shortest > 0:
            for k in range(len(eos)):  # small-loop(the end ids)
                out.append(Int32(eos[k]))
        var start = 0
        for k in range(len(self.words)):  # small-loop(the bad words)
            out.append(Int32(start))
            start += len(self.words[k])
        out.append(Int32(start))
        for k in range(len(self.words)):  # small-loop(the bad words' ids)
            for j in range(len(self.words[k])):  # small-loop(one bad word's ids)
                out.append(Int32(self.words[k][j]))
        out[RULE_SEQUENCES] = Int32(len(out))
        for r in range(b):  # driver-loop: over the batch rows (id words)
            for i in range(columns):  # small-loop(one row's ids)
                out.append(prompt[r * l + i] if i < l else Int32(0))
        return out^


# ---------------------------------------------------------------- the rules' units (host task or GPU thread)
# `table` holds the sequences of `held` rows. Row r of the scores is row r % held at output position
# position + r // held: the decode's scores are one step of every row, the processed scores a call returns are all steps
# of every row, step after step.

@always_inline
def _length_at(table: FP, held: Int, r: Int, position: Int) -> Int:
    return _ldi(table, RULE_LENGTH) + position + r // held


@always_inline
def _sequence(table: FP, held: Int, r: Int) -> FP:
    return table.unsafe_offset(_ldi(table, RULE_SEQUENCES) + (r % held) * _ldi(table, RULE_COLUMNS))


@always_inline
def _forced(table: FP, length: Int) -> Int:
    """0: no id is forced at this length; 1: the first; 2: the last ones, which win."""
    if length == _ldi(table, RULE_LAST):
        return 2
    return 1 if length == 1 and _ldi(table, RULE_FIRST) >= 0 else 0


@always_inline
def rules_copy_unit(t: Int, logits: FP, table: FP, held: Int, v: Int, l: Int, position: Int, dst: FP):
    """Score t of the rows' b x V, from the logits of row r's last position of l."""
    var r = t // v
    var token = t - r * v
    var which = _forced(table, _length_at(table, held, r, position))
    if which == 0:
        dst[unsafe_offset=t] = logits[unsafe_offset=(r * l + l - 1) * v + token]
        return
    var hit = token == _ldi(table, RULE_FIRST)
    if which == 2:
        hit = False
        for k in range(_ldi(table, RULE_LAST_IDS)):  # small-loop(the forced last ids)
            hit = hit or token == _ldi(table, RULE_HEAD + k)
    dst[unsafe_offset=t] = Float32(0) if hit else RULE_BANNED


@always_inline
def rules_penalty_unit(t: Int, logits: FP, table: FP, held: Int, v: Int, l: Int, position: Int, penalty: Float32, dst: FP):
    """Column i of row r's sequence (t = r columns + i): its token's score after the penalty, from the logit itself, so a
    token the row holds twice is written the same word twice."""
    var columns = _ldi(table, RULE_COLUMNS)
    var r = t // columns
    var i = t - r * columns
    var length = _length_at(table, held, r, position)
    if i >= length or _forced(table, length) != 0:
        return
    var token = _ldi(_sequence(table, held, r), i)
    var value = logits[unsafe_offset=(r * l + l - 1) * v + token]
    var negative = (rebind[UInt32](value.to_bits()) >> 31) != 0
    dst[unsafe_offset=r * v + token] = (_ftz_always(pinned_mul_f32(_ftz_always(value), penalty)) if negative
                                        else portable_divf(value, penalty))


@always_inline
def rules_ban_unit(t: Int, table: FP, held: Int, v: Int, position: Int, columns: Int, dst: FP):
    """Unit u of row r (t = r (columns + bad words + end ids) + u): the n-gram that starts at column u, then a bad word,
    then an end id. `columns` 0: no n-gram rule."""
    var words = _ldi(table, RULE_WORDS)
    var each = columns + words + _ldi(table, RULE_ENDS)
    var r = t // each
    var u = t - r * each
    var length = _length_at(table, held, r, position)
    if _forced(table, length) != 0:
        return
    var row = _sequence(table, held, r)
    var token = -1
    if u < columns:
        var n = _ldi(table, RULE_NGRAM)
        if u + n > length:
            return
        for k in range(n - 1):  # small-loop(one n-gram)
            if _ldi(row, u + k) != _ldi(row, length - n + 1 + k):
                return
        token = _ldi(row, u + n - 1)
    elif u < columns + words:
        var starts = RULE_HEAD + _ldi(table, RULE_LAST_IDS) + _ldi(table, RULE_ENDS)
        var at = _ldi(table, starts + u - columns)
        var n = _ldi(table, starts + u - columns + 1) - at
        if n > length:
            return
        at += starts + words + 1
        for k in range(n - 1):  # small-loop(one bad word)
            if _ldi(table, at + k) != _ldi(row, length - n + 1 + k):
                return
        token = _ldi(table, at + n - 1)
    elif length < _ldi(table, RULE_SHORTEST):
        token = _ldi(table, RULE_HEAD + _ldi(table, RULE_LAST_IDS) + u - columns - words)
    if token >= 0:
        dst[unsafe_offset=r * v + token] = RULE_BANNED


@always_inline
def rules_append_unit(r: Int, table: FP, position: Int, ids: FP):
    """Row r's pick (an int32 word) after its sequence."""
    var length = _ldi(table, RULE_LENGTH) + position
    if length < _ldi(table, RULE_COLUMNS):
        _sti(_sequence(table, r + 1, r), length, _ldi(ids, r))


@always_inline
def rules_shown_unit(t: Int, scores: FP, dst: FP):
    """A processed score as it is returned: minus infinity for a banned token."""
    var value = scores[unsafe_offset=t]
    dst[unsafe_offset=t] = RULE_REMOVED if value == RULE_BANNED else value


def rules_ban_units(table: FP, b: Int) -> Int:
    """The units of the ban pass of b rows, 0 for a table without a ban. `table` in host memory."""
    return b * ((_ldi(table, RULE_COLUMNS) if _ldi(table, RULE_NGRAM) > 0 else 0) + _ldi(table, RULE_WORDS)
                + _ldi(table, RULE_ENDS))


# ---------------------------------------------------------------- the cuts' units
# The second work area follows the sampler's: the in-tile prefix sums of weight times e and their tree in the sampler's
# own layout (`_node`, `_o_sum`), then one word a row, the first rank the cuts leave.

def ruled_words(b: Int, v: Int) -> Int:
    """Words of the second work area."""
    return b * (v + 3 * _nodes(v) + 1)


@always_inline
def _first_word(b: Int, v: Int, r: Int) -> Int:
    return b * (v + 3 * _nodes(v)) + r


@always_inline
def _distance(value: Float32, maximum: Float32, temperature: Float32) -> Float32:
    """e: how far a logit is below the row's largest, in temperatures."""
    if _sampling_key(value) == _sampling_key(maximum):
        return Float32(0)
    return portable_divf(_ftz_always(_ftz_always(maximum) - _ftz_always(value)), temperature)


@always_inline
def _allowed_ranks(logits: FP, ids: FP, base: Int, r: Int, v: Int, lp: Int) -> Int:
    """The ranks before the banned tokens, which are last; 1 when every token is banned."""
    var banned = _sampling_key(RULE_BANNED)
    var lo = 0
    var hi = v
    while lo < hi:  # small-loop(the bisection: at most 31 steps)
        var mid = (lo + hi) // 2
        if _sampling_key(logits[unsafe_offset=base + sampling_rank_id(ids, r, mid, lp)]) > banned:
            lo = mid + 1
        else:
            hi = mid
    return max(lo, 1)


@always_inline
def ruled_tile_unit(t: Int, logits: FP, ids: FP, work: FP, second: FP, b: Int, v: Int, lp: Int, top: Int,
                    temperature: Float32, sums: Bool):
    """`sampling_tile_unit` over the tokens that are not banned; with `sums` (the typical and eta cuts), the tile's prefix
    sums of weight times e too."""
    var nt = sampling_tiles(v)
    var r = t // nt
    var base = r * v
    var most = min(top, _allowed_ranks(logits, ids, base, r, v, lp))
    sampling_tile_unit(t, logits, ids, work, b, v, 1, lp, most, temperature)
    if not sums:
        return
    var g = t - r * nt
    var keep = _kept_ranks(logits, ids, base, r, most, v, lp)
    var maximum = logits[unsafe_offset=base + sampling_rank_id(ids, r, 0, lp)]
    var total = Float32(0)
    var correction = Float32(0)
    for i in range(g * SAMPLE_TILE, min(g * SAMPLE_TILE + SAMPLE_TILE, keep)):  # small-loop(SAMPLE_TILE ranks: one tile)
        var value = logits[unsafe_offset=base + sampling_rank_id(ids, r, i, lp)]
        var weight = _sampling_weight(value, maximum, temperature)
        if weight > 0:  # (a weight of 0 may be of an infinite distance)
            _compensated_add(pinned_mul_f32(weight, _distance(value, maximum, temperature)), total, correction)
        second[unsafe_offset=r * v + i] = total
    second[unsafe_offset=_o_sum(b, v) + _node(v, r, 0, g)] = total


@always_inline
def _entropy_term(value: Float32, maximum: Float32, temperature: Float32, log_sum: Float32) -> Float32:
    """-p ln p times the sum of the weights, for a token of a weight above 0."""
    var weight = _sampling_weight(value, maximum, temperature)
    if weight == 0:  # (its distance may be infinite)
        return Float32(0)
    return _ftz_always(pinned_mul_f32(weight, _add(_distance(value, maximum, temperature), log_sum)))


@always_inline
def _top_h_cut(logits: FP, ids: FP, r: Int, v: Int, lp: Int, temperature: Float32, share: Float32) -> Int:
    """The ranks top-h leaves of row r: at least one. Three passes over at most TOP_H_RANKS ranks."""
    var base = r * v
    var most = min(TOP_H_RANKS, _allowed_ranks(logits, ids, base, r, v, lp))
    var maximum = logits[unsafe_offset=base + sampling_rank_id(ids, r, 0, lp)]
    var total = Float32(0)
    var correction = Float32(0)
    for i in range(most):  # small-loop(at most TOP_H_RANKS ranks)
        _compensated_add(_sampling_weight(logits[unsafe_offset=base + sampling_rank_id(ids, r, i, lp)], maximum, temperature),
                         total, correction)
    var log_sum = portable_logf(total)
    var whole = Float32(0)
    correction = 0
    for i in range(most):  # small-loop(at most TOP_H_RANKS ranks)
        _compensated_add(_entropy_term(logits[unsafe_offset=base + sampling_rank_id(ids, r, i, lp)], maximum, temperature,
                                       log_sum), whole, correction)
    var limit = _ftz_always(pinned_mul_f32(share, whole))
    var reached = Float32(0)
    correction = 0
    for i in range(most):  # small-loop(at most TOP_H_RANKS ranks)
        _compensated_add(_entropy_term(logits[unsafe_offset=base + sampling_rank_id(ids, r, i, lp)], maximum, temperature,
                                       log_sum), reached, correction)
        if i > 0 and reached > limit:
            return i
    return most


@always_inline
def ruled_total_unit(r: Int, logits: FP, ids: FP, work: FP, second: FP, b: Int, v: Int, lp: Int, temperature: Float32,
                     top_p: Float32, top_h: Float32, sums: Bool):
    """`sampling_total_unit`, and the second tree's root. Top-h shortens the row's keep first: the ranks top_k left and it
    does not are never read again, their sums past every prefix that is."""
    if top_h > 0:
        var at = sampling_row_word(b, v, r, SAMPLE_RW_KEEP)
        _sti(work, at, min(_ldi(work, at), _top_h_cut(logits, ids, r, v, lp, temperature, top_h)))
    sampling_total_unit(r, work, b, v, top_p)
    var levels = tree_levels(sampling_tiles(v))
    if sums and levels > 0:
        _scan_node(second, b, v, r, levels, 0)


@always_inline
def _between(sums: FP, b: Int, v: Int, r: Int, first: Int, last: Int) -> Float32:
    """The sum over the ranks [first, last)."""
    var whole = _prefix(sums, b, v, r, last - 1)
    return whole if first == 0 else _ftz_always(whole - _prefix(sums, b, v, r, first - 1))


@always_inline
def _within(logits: FP, ids: FP, r: Int, v: Int, lp: Int, maximum: Float32, temperature: Float32, centre: Float32,
            near: Float32, split: Int, last: Int) -> Tuple[Int, Int]:
    """The ranks whose e is at most `near` from `centre`; those before `split` are below it."""
    var lo = 0
    var hi = split
    while lo < hi:  # small-loop(the bisection: at most 31 steps)
        var mid = (lo + hi) // 2
        var e = _distance(logits[unsafe_offset=r * v + sampling_rank_id(ids, r, mid, lp)], maximum, temperature)
        if _ftz_always(centre - e) <= near:
            hi = mid
        else:
            lo = mid + 1
    var first = lo
    lo = split
    hi = last
    while lo < hi:  # small-loop(the bisection: at most 31 steps)
        var mid = (lo + hi) // 2
        var e = _distance(logits[unsafe_offset=r * v + sampling_rank_id(ids, r, mid, lp)], maximum, temperature)
        if _ftz_always(e - centre) <= near:
            lo = mid + 1
        else:
            hi = mid
    return (first, lo)


@always_inline
def _typical_cut(logits: FP, ids: FP, work: FP, second: FP, b: Int, v: Int, r: Int, lp: Int, maximum: Float32,
                 temperature: Float32, mass: Float32, fewest: Int, last: Int) -> Tuple[Int, Int]:
    """The typical cut of the ranks [0, last). The two sides of the entropy are each sorted by distance, so the distance
    that reaches the mass is found on each side by bisection, and the nearer one is the cut."""
    var total = _between(work, b, v, r, 0, last)
    var centre = portable_divf(_between(second, b, v, r, 0, last), total)
    var need = _ftz_always(pinned_mul_f32(mass, total))
    var lo = 0
    var hi = last
    while lo < hi:  # small-loop(the bisection: at most 31 steps)
        var mid = (lo + hi) // 2
        if _distance(logits[unsafe_offset=r * v + sampling_rank_id(ids, r, mid, lp)], maximum, temperature) < centre:
            lo = mid + 1
        else:
            hi = mid
    var split = lo
    var near = bitcast[DType.float32](UInt32(0x7F800000))  # neither side reaches the mass: every rank stays
    # above the entropy the distance grows with the rank: the first rank that reaches the mass
    lo = split
    hi = last
    while lo < hi:  # small-loop(the bisection: at most 31 steps)
        var mid = (lo + hi) // 2
        var d = _ftz_always(_distance(logits[unsafe_offset=r * v + sampling_rank_id(ids, r, mid, lp)], maximum, temperature)
                            - centre)
        var kept = _within(logits, ids, r, v, lp, maximum, temperature, centre, d, split, last)
        if _between(work, b, v, r, kept[0], kept[1]) >= need:
            near = d
            hi = mid
        else:
            lo = mid + 1
    # below it, it shrinks with the rank: the last one
    lo = 0
    hi = split
    while lo < hi:  # small-loop(the bisection: at most 31 steps)
        var mid = (lo + hi) // 2
        var d = _ftz_always(centre - _distance(logits[unsafe_offset=r * v + sampling_rank_id(ids, r, mid, lp)], maximum,
                                               temperature))
        var kept = _within(logits, ids, r, v, lp, maximum, temperature, centre, d, split, last)
        if _between(work, b, v, r, kept[0], kept[1]) >= need:
            near = min(near, d)
            lo = mid + 1
        else:
            hi = mid
    var cut = _within(logits, ids, r, v, lp, maximum, temperature, centre, near, split, last)
    if cut[1] <= cut[0]:
        return (0, last)
    var first = cut[0]
    var end = cut[1]
    while end - first < min(fewest, last):  # small-loop(at most one more than the end ids)
        var below = end == last
        if first > 0 and end < last:
            below = (_ftz_always(centre - _distance(logits[unsafe_offset=r * v + sampling_rank_id(ids, r, first - 1, lp)],
                                                    maximum, temperature))
                     <= _ftz_always(_distance(logits[unsafe_offset=r * v + sampling_rank_id(ids, r, end, lp)], maximum,
                                              temperature) - centre))
        if below:
            first -= 1
        else:
            end += 1
    return (first, end)


@always_inline
def _weight_end(logits: FP, ids: FP, v: Int, r: Int, lp: Int, maximum: Float32, temperature: Float32, least: Float32,
                first: Int, last: Int) -> Int:
    """The end of the ranks of [first, last) whose weight is at least `least`."""
    var lo = first
    var hi = last
    while lo < hi:  # small-loop(the bisection: at most 31 steps)
        var mid = (lo + hi) // 2
        if _sampling_weight(logits[unsafe_offset=r * v + sampling_rank_id(ids, r, mid, lp)], maximum, temperature) < least:
            hi = mid
        else:
            lo = mid + 1
    return lo


@always_inline
def _weight_cut(logits: FP, ids: FP, v: Int, r: Int, lp: Int, maximum: Float32, temperature: Float32, least: Float32,
                fewest: Int, first: Int, last: Int) -> Int:
    """`_weight_end`; the first `fewest` ranks and the ties of the last of them stay."""
    var end = _weight_end(logits, ids, v, r, lp, maximum, temperature, least, first, last)
    if end >= first + fewest:
        return end
    var held = min(first + fewest, last)
    var key = _sampling_key(logits[unsafe_offset=r * v + sampling_rank_id(ids, r, held - 1, lp)])
    var lo = held
    var hi = last
    while lo < hi:  # small-loop(the bisection: at most 31 steps)
        var mid = (lo + hi) // 2
        if _sampling_key(logits[unsafe_offset=r * v + sampling_rank_id(ids, r, mid, lp)]) == key:
            lo = mid + 1
        else:
            hi = mid
    return lo


@always_inline
def ruled_count_unit(r: Int, logits: FP, ids: FP, work: FP, second: FP, b: Int, v: Int, lp: Int, temperature: Float32,
                     typical: Float32, epsilon: Float32, eta: Float32, min_p: Float32, fewest: Int, seed: UInt64,
                     position: Int):
    """`sampling_count_finish`, then the cuts of the ranks it kept and the draw's target among what they left."""
    sampling_count_finish(r, work, b, v, seed, r, position)
    var count = _ldi(work, sampling_row_word(b, v, r, SAMPLE_RW_COUNT))
    var maximum = logits[unsafe_offset=r * v + sampling_rank_id(ids, r, 0, lp)]
    var first = 0
    var last = max(count, min(fewest, _ldi(work, sampling_row_word(b, v, r, SAMPLE_RW_KEEP))))
    if min_p > 0:
        last = max(_weight_end(logits, ids, v, r, lp, maximum, temperature, min_p, 0, last), min(fewest, last))
    if typical < 1:
        var cut = _typical_cut(logits, ids, work, second, b, v, r, lp, maximum, temperature, typical, fewest, last)
        first = cut[0]
        last = cut[1]
    if epsilon > 0:
        var least = _ftz_always(pinned_mul_f32(epsilon, _between(work, b, v, r, first, last)))
        last = _weight_cut(logits, ids, v, r, lp, maximum, temperature, least, fewest, first, last)
    if eta > 0:
        # the entropy is E + ln(total), so exp(-entropy) = exp(-E) / total, and a weight is a probability times total
        var total = _between(work, b, v, r, first, last)
        var mean = portable_divf(_between(second, b, v, r, first, last), total)
        var least = min(_ftz_always(pinned_mul_f32(eta, total)),
                        _ftz_always(pinned_mul_f32(identical_sqrt(eta), portable_expf(-mean))))
        last = _weight_cut(logits, ids, v, r, lp, maximum, temperature, least, fewest, first, last)
    _sti(second, _first_word(b, v, r), first)
    if first == 0 and last == count:
        return
    var retained = _between(work, b, v, r, first, last)
    var uniform = pinned_mul_f32(Float32(sampling_random(seed, r, position) >> 40), Float32(1.0 / 16777216.0))
    var target = _ftz_always(pinned_mul_f32(uniform, retained))
    if first > 0:
        target = _add(_prefix(work, b, v, r, first - 1), target)
    _sti(work, sampling_row_word(b, v, r, SAMPLE_RW_COUNT), last)
    work[unsafe_offset=sampling_row_word(b, v, r, SAMPLE_RW_RETAINED)] = retained
    work[unsafe_offset=sampling_row_word(b, v, r, SAMPLE_RW_TARGET)] = target


@always_inline
def ruled_pick_unit(r: Int, work: FP, second: FP, ids: FP, b: Int, v: Int, lp: Int):
    """`sampling_pick_finish` among the ranks the cuts left."""
    var rank = _root_min(work, b, v, r)
    if rank == SAMPLE_NONE:
        rank = _ldi(work, sampling_row_word(b, v, r, SAMPLE_RW_COUNT)) - 1
    rank = max(rank, _ldi(second, _first_word(b, v, r)))
    _sti(work, sampling_row_word(b, v, r, SAMPLE_RW_TOKEN), sampling_rank_id(ids, r, rank, lp))


@always_inline
def ruled_warp_unit(t: Int, scores: FP, ids: FP, work: FP, second: FP, b: Int, v: Int, lp: Int, temperature: Float32,
                    removed: Float32, dst: FP):
    """`sampling_warp_unit` of the ranks the cuts left; `removed` (RULE_REMOVED as a call returns it, RULE_BANNED where
    another pick reads it) for every other token and for a banned one."""
    var r = t // v
    var i = t - r * v
    var at = r * v + sampling_rank_id(ids, r, i, lp)
    var score = scores[unsafe_offset=at]
    if (i >= _ldi(second, _first_word(b, v, r)) and i < _ldi(work, sampling_row_word(b, v, r, SAMPLE_RW_COUNT))
            and score != RULE_BANNED):
        dst[unsafe_offset=at] = portable_divf(score, temperature)
    else:
        dst[unsafe_offset=at] = removed


# ---------------------------------------------------------------- the host driver

def rules_host(logits: FP, table: FP, held: Int, b: Int, v: Int, l: Int, position: Int, penalty: Float32, bans: Int,
               dst: FP):
    """The rules' passes on the host pool: b rows of logits into b x V scores. `bans`: `rules_ban_units`."""
    def _copy(t: Int) {imm logits, imm table, imm held, imm v, imm l, imm position, imm dst}:
        rules_copy_unit(t, logits, table, held, v, l, position, dst)

    host_parallelize(_copy, b * v, b * v)
    var columns = _ldi(table, RULE_COLUMNS)
    if penalty != 1:
        # one task a row: a row's columns may hold one token twice, and host tasks share no word
        def _penalty(r: Int) {imm logits, imm table, imm held, imm v, imm l, imm position, imm penalty, imm columns, imm dst}:
            for i in range(columns):  # small-loop(one row's ids)
                rules_penalty_unit(r * columns + i, logits, table, held, v, l, position, penalty, dst)

        host_parallelize(_penalty, b, b * columns)
    if bans > 0:
        var each = bans // b
        var grams = columns if _ldi(table, RULE_NGRAM) > 0 else 0

        def _ban(r: Int) {imm table, imm held, imm v, imm position, imm each, imm grams, imm dst}:
            for u in range(each):  # small-loop(one row's bans)
                rules_ban_unit(r * each + u, table, held, v, position, grams, dst)

        host_parallelize(_ban, b, bans)


@always_inline
def ruled_top(v: Int, top_k: Int, fewest: Int) -> Int:
    """The ranks top_k leaves, its ties aside: the vocabulary for 0, at least `fewest`."""
    return v if top_k == 0 else min(max(top_k, fewest), v)


@always_inline
def ruled_sums(cuts: List[Float32]) -> Bool:
    """Whether a cut reads the sums of weight times e."""
    return cuts[CUT_TYPICAL] < 1 or cuts[CUT_ETA] > 0


def ruled_cuts_host(scores: FP, b: Int, v: Int, top_k: Int, cuts: List[Float32], fewest: Int, seed: UInt64, position: Int,
                    keys: FP, ids: FP, work: FP, second: FP):
    """The sampler's steps up to the draw's target, with every cut, over b x V processed scores. `cuts`: the CUT_* words."""
    var lp = sampling_sort_length(v)
    var nt = sampling_tiles(v)
    var levels = tree_levels(nt)
    var top = ruled_top(v, top_k, fewest)
    var sums = ruled_sums(cuts)
    var temperature = cuts[CUT_TEMPERATURE]
    var top_p = cuts[CUT_TOP_P]
    var typical = cuts[CUT_TYPICAL]
    var epsilon = cuts[CUT_EPSILON]
    var eta = cuts[CUT_ETA]
    var min_p = cuts[CUT_MIN_P]
    var top_h = cuts[CUT_TOP_H]
    sampling_sort_host(scores, b, 1, v, keys, ids)

    def _tile(t: Int) {imm scores, imm ids, imm work, imm second, imm b, imm v, imm lp, imm top, imm temperature, imm sums}:
        ruled_tile_unit(t, scores, ids, work, second, b, v, lp, top, temperature, sums)

    host_parallelize(_tile, b * nt, 16 * b * v)
    for level in range(1, levels):  # driver-loop: over the tree's levels below the root
        var nodes = b * tree_size(nt, level)

        def _scan(t: Int) {imm work, imm second, imm b, imm v, imm level, imm sums}:
            sampling_scan_unit(t, work, b, v, level)
            if sums:
                sampling_scan_unit(t, second, b, v, level)

        host_parallelize(_scan, nodes, 2 * SAMPLE_FAN * nodes)

    def _total(r: Int) {imm scores, imm ids, imm work, imm second, imm b, imm v, imm lp, imm temperature, imm top_p, imm top_h,
                        imm sums}:
        ruled_total_unit(r, scores, ids, work, second, b, v, lp, temperature, top_p, top_h, sums)

    host_parallelize(_total, b, SAMPLE_FAN * b)

    def _find_count(t: Int) {imm work, imm b, imm v}:
        sampling_find_unit(t, work, b, v, SAMPLE_FIND_COUNT)

    host_parallelize(_find_count, b * nt, b * v)
    for level in range(1, levels):  # driver-loop: over the tree's levels below the root
        _host_min_level(work, b, v, level)

    def _count(r: Int) {imm scores, imm ids, imm work, imm second, imm b, imm v, imm lp, imm temperature, imm typical,
                        imm epsilon, imm eta, imm min_p, imm fewest, imm seed, imm position}:
        ruled_count_unit(r, scores, ids, work, second, b, v, lp, temperature, typical, epsilon, eta, min_p, fewest, seed,
                         position)

    host_parallelize(_count, b, SAMPLE_FAN * b)


def ruled_sampling_host(scores: FP, b: Int, v: Int, top_k: Int, cuts: List[Float32], seed: UInt64, position: Int, keys: FP,
                        ids: FP, work: FP, second: FP):
    """`sampling_pick_rows_host` with the cuts, over b x V processed scores."""
    ruled_cuts_host(scores, b, v, top_k, cuts, 1, seed, position, keys, ids, work, second)
    var lp = sampling_sort_length(v)
    var nt = sampling_tiles(v)

    def _find_draw(t: Int) {imm work, imm b, imm v}:
        sampling_find_unit(t, work, b, v, SAMPLE_FIND_DRAW)

    host_parallelize(_find_draw, b * nt, b * v)
    for level in range(1, tree_levels(nt)):  # driver-loop: over the tree's levels below the root
        _host_min_level(work, b, v, level)

    def _pick(r: Int) {imm work, imm second, imm ids, imm b, imm v, imm lp}:
        ruled_pick_unit(r, work, second, ids, b, v, lp)

    host_parallelize(_pick, b, SAMPLE_FAN * b)
