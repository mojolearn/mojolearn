# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The one FP32 sampling policy of a language model's next token, parallel inside a row.

The rule, the same on the host column and on every GPU:

  1. Order. The row's tokens in descending logit order, the lowest token id first among equal logits. Logits
     are ordered by their raw bits (-0.0 and +0.0 are one key; a subnormal keeps its place), never by a float
     compare. The sort is the library's bitonic network (autograd/embedding_ops.mojo `emb_sort_exchange`) over
     (key, id) words; the row is padded to a power of two with keys after every logit.
  2. Refusal. Any non-finite logit refuses the row; the reported token is the lowest non-finite id.
  3. Weights. keep = top_k (0: the whole vocabulary). The weight of rank i < keep is
     `_sampling_weight(logit, maximum, temperature)` (portable FP32 exp and division, flush to zero).
  4. Prefix sums, in a fixed order. The ranks are cut into tiles of SAMPLE_TILE and the tiles into groups of
     SAMPLE_GROUP. L(i) is the compensated sum of the weights from the start of i's tile through i, in rank order;
     TE(t) the plain sum of the totals of the tiles before t in its group, in order; GE(g) the plain sum of the
     totals of the groups before g, in order. The prefix of rank i is P(i) = (GE(g) + TE(t)) + L(i). Every add is
     an FP32 add with operands and result flushed to zero. total = P(keep - 1).
  5. Nucleus. limit = top_p * total (flushed). count = 1 + the lowest rank i < keep with P(i) >= limit, else
     keep. retained = P(count - 1).
  6. Draw. u = the top 24 bits of `sampling_random(seed, row, position)` times 2^-24; target = u * retained. The
     pick is the lowest rank i < count with target < P(i), else rank count - 1; the token is that rank's id.

Every step is a set of independent units: the pack and each network stage one unit a word, the tile pass one unit
a tile, the group pass one unit a group, the row steps one unit a row, the "lowest rank" searches one unit a tile
and then a minimum over the row's tiles (an integer minimum, the same in any order). So the host runs the units
on its pool and a GPU runs them as threads: the same words on every column, by construction, never by agreement
of two implementations.

Cost (the block sizes). The network is O(V log^2 V) compare-exchanges in log2(Lp) (log2(Lp) + 1) / 2 launches of
b Lp / 2 units: the cost of a sampled token, and spread over the whole device for any row count. A tile of 64
ranks is 64 dependent compensated adds a unit (about 256 flops), small next to one network stage, while V / 64
units fill a GPU for any V above about 10^4 even at one row; a group of 64 tiles keeps the group pass at 64
dependent adds a unit, and leaves V / 4096 groups for the one-unit-a-row total (61 adds at V = 250,000). The
searches read one tile a unit, as the tile pass. Larger tiles leave a one-row GPU idle; smaller ones lengthen the
per-row group walk. Nothing here keys on a vocabulary size.

Scratch (every buffer is float32 words; an int32 is held as its bit pattern):
  keys, ids    b * Lp words each, Lp = sampling_sort_length(V);
  work         sampling_work_words(b, V): L (b * V), tile totals, TE, tile bad ids, tile candidates (b * nt each),
               group totals then GE (b * ng), then SAMPLE_ROW_WORDS a row.
"""
from std.memory import bitcast
from core.f32_pointer import FP
from core.host_parallel import host_parallelize
from checks.numerics import portable_expf, portable_divf, pinned_mul_f32, _ftz_always
from autograd.embedding_ops import emb_sort_exchange

comptime SAMPLE_TILE = 64
comptime SAMPLE_GROUP = 64
comptime SAMPLE_ROW_WORDS = 8
comptime SAMPLE_NONE = 2147483647
# the row words
comptime SAMPLE_RW_TOTAL = 0
comptime SAMPLE_RW_LIMIT = 1
comptime SAMPLE_RW_COUNT = 2
comptime SAMPLE_RW_RETAINED = 3
comptime SAMPLE_RW_TARGET = 4
comptime SAMPLE_RW_BAD = 5
comptime SAMPLE_RW_TOKEN = 6
# the two searches of step 5 and step 6
comptime SAMPLE_FIND_COUNT = 0
comptime SAMPLE_FIND_DRAW = 1


def sampling_random(seed: UInt64, row: Int, position: Int) -> UInt64:
    var x = seed + UInt64(row) * UInt64(0xD2B74407B1CE6E93)
    x += UInt64(position + 1) * UInt64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> 30)) * UInt64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> 27)) * UInt64(0x94D049BB133111EB)
    return x ^ (x >> 31)


@always_inline
def _sampling_key(value: Float32) -> UInt32:
    var bits = rebind[UInt32](value.to_bits())
    # Collapse signed zero before the token-id tie break. Raw bits preserve
    # subnormal ordering even on a device whose float comparisons flush them.
    if (bits & UInt32(0x7FFFFFFF)) == 0:
        bits = 0
    return ~bits if (bits & UInt32(0x80000000)) != 0 else bits ^ UInt32(0x80000000)


@always_inline
def _sampling_scale24(value: Float32) -> Float32:
    var bits = rebind[UInt32](value.to_bits())
    var exponent = (bits >> 23) & UInt32(255)
    if exponent == 0:
        # Every 23-bit mantissa converts exactly. Multiplication by 2^-125
        # yields the original subnormal times 2^24 as a NORMAL float (or zero).
        var magnitude = pinned_mul_f32(Float32(bits & UInt32(0x7FFFFF)), Float32(2.350988701644575e-38))
        return -magnitude if (bits & UInt32(0x80000000)) != 0 else magnitude
    return bitcast[DType.float32](bits + UInt32(24 << 23))


@always_inline
def _sampling_weight(value: Float32, maximum: Float32, temperature: Float32) -> Float32:
    if _sampling_key(value) == _sampling_key(maximum):
        return 1  # Includes signed zero; never form 0/0 for tiny temperatures.
    var te = (rebind[UInt32](temperature.to_bits()) >> 23) & UInt32(255)
    var delta: Float32
    var denominator = temperature
    if te <= 24:
        var ve = (rebind[UInt32](value.to_bits()) >> 23) & UInt32(255)
        var me = (rebind[UInt32](maximum.to_bits()) >> 23) & UInt32(255)
        if ve >= 231 or me >= 231:
            # Scaling such operands may overflow, but unequal finite values
            # here differ by at least 2^80. With T < 2^-102 their negative ratio
            # is far past portable exp's zero tail. Equality was handled above.
            return 0
        delta = _sampling_scale24(value) - _sampling_scale24(maximum)
        denominator = _sampling_scale24(temperature)
    else:
        # Common FTZ arithmetic for ordinary temperatures, including operands
        # before subtraction. Tiny-logit distinctions remain in ordering but
        # may round to equal weights; this is explicit policy, not a vendor fork.
        delta = _ftz_always(_ftz_always(value) - _ftz_always(maximum))
    return portable_expf(portable_divf(delta, denominator))


@always_inline
def _compensated_add(value: Float32, mut total: Float32, mut correction: Float32):
    # Flush every arithmetic boundary, including the correction. This avoids
    # host-only subnormal residuals; no software FP64 representation is used.
    var adjusted = _ftz_always(_ftz_always(value) - _ftz_always(correction))
    var updated = _ftz_always(_ftz_always(total) + adjusted)
    correction = _ftz_always(_ftz_always(updated - _ftz_always(total)) - adjusted)
    total = updated


@always_inline
def _add(a: Float32, b: Float32) -> Float32:
    return _ftz_always(_ftz_always(a) + _ftz_always(b))


@always_inline
def _ldi(p: FP, i: Int) -> Int:
    return Int(bitcast[DType.int32](p[i]))


@always_inline
def _sti(p: FP, i: Int, v: Int):
    p[i] = bitcast[DType.float32](Int32(v))


@always_inline
def _nonfinite(value: Float32) -> Bool:
    return (rebind[UInt32](value.to_bits()) & UInt32(0x7F800000)) == UInt32(0x7F800000)


@always_inline
def _descending_key(value: Float32) -> Int:
    """The signed int32 sort key whose ascending order is the descending
    logit order of step 1 (`_sampling_key` reversed)."""
    var d = ~_sampling_key(value)
    return Int(bitcast[DType.int32](d ^ UInt32(0x80000000)))


# ---------------------------------------------------------------- shape of the scratch

def sampling_sort_length(v: Int) -> Int:
    """Lp: the least power of two >= V (at least 2)."""
    var p = 2
    while p < v:  # driver-loop: over powers of two (at most 31)
        p *= 2
    return p


@always_inline
def sampling_tiles(v: Int) -> Int:
    return (v + SAMPLE_TILE - 1) // SAMPLE_TILE


@always_inline
def sampling_groups(v: Int) -> Int:
    return (sampling_tiles(v) + SAMPLE_GROUP - 1) // SAMPLE_GROUP


def sampling_sort_words(b: Int, v: Int) -> Int:
    """Words of each of the keys and ids buffers."""
    return b * sampling_sort_length(v)


def sampling_work_words(b: Int, v: Int) -> Int:
    """Words of the work buffer."""
    return b * (v + 4 * sampling_tiles(v) + sampling_groups(v) + SAMPLE_ROW_WORDS)


@always_inline
def _o_tsum(b: Int, v: Int) -> Int:
    return b * v


@always_inline
def _o_texcl(b: Int, v: Int) -> Int:
    return b * v + b * sampling_tiles(v)


@always_inline
def _o_tbad(b: Int, v: Int) -> Int:
    return b * v + 2 * b * sampling_tiles(v)


@always_inline
def _o_tcand(b: Int, v: Int) -> Int:
    return b * v + 3 * b * sampling_tiles(v)


@always_inline
def _o_group(b: Int, v: Int) -> Int:
    return b * v + 4 * b * sampling_tiles(v)


@always_inline
def sampling_row_word(b: Int, v: Int, r: Int, word: Int) -> Int:
    """The index in `work` of row r's row word `word` (SAMPLE_RW_*)."""
    return _o_group(b, v) + b * sampling_groups(v) + r * SAMPLE_ROW_WORDS + word


@always_inline
def sampling_rank_id(ids: FP, r: Int, i: Int, lp: Int) -> Int:
    """The token id of rank i of row r after the network (an odd line ends descending)."""
    var slot = i if (r & 1) == 0 else lp - 1 - i
    return _ldi(ids, r * lp + slot)


@always_inline
def _prefix(work: FP, b: Int, v: Int, r: Int, i: Int) -> Float32:
    """P(i) of row r (step 4); needs the group pass and the row total."""
    var t = i // SAMPLE_TILE
    var base = _add(work[_o_group(b, v) + r * sampling_groups(v) + t // SAMPLE_GROUP],
                    work[_o_texcl(b, v) + r * sampling_tiles(v) + t])
    return _add(base, work[r * v + i])


# ---------------------------------------------------------------- the units (host task or GPU thread)

@always_inline
def sampling_pack_unit(t: Int, logits: FP, keys: FP, ids: FP, v: Int, l: Int, lp: Int):
    """Word t of the b * Lp (key, id) words: row r = t // Lp, slot j; the logits of row r's last position
    (rows of l positions by V)."""
    var r = t // lp
    var j = t - r * lp
    var key = SAMPLE_NONE
    if j < v:
        key = _descending_key(logits[(r * l + l - 1) * v + j])
    _sti(keys, t, key)
    _sti(ids, t, j)


@always_inline
def sampling_stage_unit(t: Int, keys: FP, ids: FP, k: Int, j: Int):
    """Compare-exchange t of the network stage (merge size k, partner distance j): b * Lp / 2 units."""
    emb_sort_exchange(keys, ids, t, k, j)


@always_inline
def sampling_tile_unit(t: Int, logits: FP, ids: FP, work: FP, b: Int, v: Int, l: Int, lp: Int, keep: Int,
                       temperature: Float32):
    """Tile g of row r (t = r nt + g): the lowest non-finite id among its ranks, and for its ranks below keep the
    weights' compensated in-tile prefix L and the tile total (0 past keep)."""
    var nt = sampling_tiles(v)
    var r = t // nt
    var g = t - r * nt
    var base = (r * l + l - 1) * v
    var maximum = logits[base + sampling_rank_id(ids, r, 0, lp)]
    var lo = g * SAMPLE_TILE
    var hi = min(lo + SAMPLE_TILE, v)
    var bad = SAMPLE_NONE
    var total = Float32(0)
    var correction = Float32(0)
    for i in range(lo, hi):  # small-loop(SAMPLE_TILE ranks: one tile)
        var token = sampling_rank_id(ids, r, i, lp)
        var value = logits[base + token]
        if _nonfinite(value):
            bad = min(bad, token)
        if i < keep:
            _compensated_add(_sampling_weight(value, maximum, temperature), total, correction)
            work[r * v + i] = total
    work[_o_tsum(b, v) + r * nt + g] = total
    _sti(work, _o_tbad(b, v) + r * nt + g, bad)


@always_inline
def sampling_group_unit(t: Int, work: FP, b: Int, v: Int):
    """Group gi of row r (t = r ng + gi): TE of its tiles and the group total, in tile order."""
    var nt = sampling_tiles(v)
    var ng = sampling_groups(v)
    var r = t // ng
    var gi = t - r * ng
    var lo = gi * SAMPLE_GROUP
    var hi = min(lo + SAMPLE_GROUP, nt)
    var acc = Float32(0)
    for tt in range(lo, hi):  # small-loop(SAMPLE_GROUP tiles: one group)
        work[_o_texcl(b, v) + r * nt + tt] = acc
        acc = _add(acc, work[_o_tsum(b, v) + r * nt + tt])
    work[_o_group(b, v) + r * ng + gi] = acc


@always_inline
def sampling_total_unit(r: Int, work: FP, b: Int, v: Int, keep: Int, top_p: Float32):
    """Row r: GE of its groups in group order (V / 4096 adds; the cost note), total = P(keep - 1), limit."""
    var ng = sampling_groups(v)
    var acc = Float32(0)
    for gi in range(ng):  # small-loop(V / 4096 groups of one row: the cost note)
        var at = _o_group(b, v) + r * ng + gi
        var s = work[at]
        work[at] = acc
        acc = _add(acc, s)
    var total = _prefix(work, b, v, r, keep - 1)
    work[sampling_row_word(b, v, r, SAMPLE_RW_TOTAL)] = total
    work[sampling_row_word(b, v, r, SAMPLE_RW_LIMIT)] = _ftz_always(pinned_mul_f32(_ftz_always(top_p), total))


@always_inline
def sampling_find_unit(t: Int, work: FP, b: Int, v: Int, keep: Int, which: Int):
    """Tile g of row r: the lowest rank i of the tile with P(i) >= limit and i < keep (SAMPLE_FIND_COUNT), or with
    target < P(i) and i < count (SAMPLE_FIND_DRAW); SAMPLE_NONE when there is none."""
    var nt = sampling_tiles(v)
    var r = t // nt
    var g = t - r * nt
    var bound = keep
    var threshold = work[sampling_row_word(b, v, r, SAMPLE_RW_LIMIT)]
    if which == SAMPLE_FIND_DRAW:
        bound = _ldi(work, sampling_row_word(b, v, r, SAMPLE_RW_COUNT))
        threshold = work[sampling_row_word(b, v, r, SAMPLE_RW_TARGET)]
    var lo = g * SAMPLE_TILE
    var hi = min(lo + SAMPLE_TILE, bound)
    var found = SAMPLE_NONE
    if lo < hi:
        var base = _add(work[_o_group(b, v) + r * sampling_groups(v) + g // SAMPLE_GROUP],
                        work[_o_texcl(b, v) + r * nt + g])
        for i in range(lo, hi):  # small-loop(SAMPLE_TILE ranks: one tile)
            var p = _add(base, work[r * v + i])
            var hit = p >= threshold if which == SAMPLE_FIND_COUNT else threshold < p
            if hit:
                found = i
                break
    _sti(work, _o_tcand(b, v) + r * nt + g, found)


@always_inline
def sampling_count_finish(r: Int, work: FP, b: Int, v: Int, keep: Int, seed: UInt64, row: Int, position: Int,
                          first_bad: Int, first_hit: Int):
    """Row r after the minimum over its tiles (the lowest bad id, the lowest rank reaching the limit): count,
    retained, the draw's target. `row` is the row's index in the random counter."""
    var count = keep if first_hit == SAMPLE_NONE else first_hit + 1
    var retained = _prefix(work, b, v, r, count - 1)
    var uniform = pinned_mul_f32(Float32(sampling_random(seed, row, position) >> 40), Float32(1.0 / 16777216.0))
    _sti(work, sampling_row_word(b, v, r, SAMPLE_RW_COUNT), count)
    work[sampling_row_word(b, v, r, SAMPLE_RW_RETAINED)] = retained
    work[sampling_row_word(b, v, r, SAMPLE_RW_TARGET)] = pinned_mul_f32(uniform, retained)
    _sti(work, sampling_row_word(b, v, r, SAMPLE_RW_BAD), first_bad)


@always_inline
def sampling_pick_finish(r: Int, work: FP, ids: FP, b: Int, v: Int, lp: Int, first_hit: Int):
    """Row r after the minimum over its tiles of the draw's search: the picked token."""
    var rank = first_hit
    if rank == SAMPLE_NONE:
        rank = _ldi(work, sampling_row_word(b, v, r, SAMPLE_RW_COUNT)) - 1
    _sti(work, sampling_row_word(b, v, r, SAMPLE_RW_TOKEN), sampling_rank_id(ids, r, rank, lp))


@always_inline
def sampling_tile_min(work: FP, b: Int, v: Int, r: Int, bad: Bool) -> Int:
    """The minimum of row r's tile words (the bad ids, or the candidates): the host's form of the device's block
    minimum (an integer minimum: the same in any order). V / 64 words."""
    var nt = sampling_tiles(v)
    var at = (_o_tbad(b, v) if bad else _o_tcand(b, v)) + r * nt
    var m = SAMPLE_NONE
    for g in range(nt):  # small-loop(V / 64 tile words of one row: an integer minimum)
        m = min(m, _ldi(work, at + g))
    return m


@always_inline
def sampling_tile_word(work: FP, b: Int, v: Int, r: Int, g: Int, bad: Bool) -> Int:
    """Tile word g of row r (a bad id or a candidate): what the device's block minimum reads."""
    var nt = sampling_tiles(v)
    return _ldi(work, (_o_tbad(b, v) if bad else _o_tcand(b, v)) + r * nt + g)


# ---------------------------------------------------------------- the host driver

def _host_stage(keys: FP, ids: FP, k: Int, j: Int, n: Int):
    """One network stage's n compare-exchanges on the host pool."""

    def _stage(t: Int) {imm keys, imm ids, imm k, imm j}:
        sampling_stage_unit(t, keys, ids, k, j)

    host_parallelize(_stage, n, 2 * n)


def sampling_pick_rows_host(
    logits: FP, b: Int, l: Int, v: Int, temperature: Float32, top_k: Int, top_p: Float32,
    seed: UInt64, row0: Int, position: Int, keys: FP, ids: FP, work: FP,
):
    """The policy on the host pool for rows row0 .. row0 + b - 1 (row r's logits at its last position of l): every
    step's units across the host's cores, so one row also spreads over every core. The result of row r is its
    row words SAMPLE_RW_TOKEN and SAMPLE_RW_BAD (`sampling_row_word`). Policy and capacity are admitted by the
    caller (temperature finite and positive, top_k in [0, V], top_p in (0, 1], b * Lp below 2^31)."""
    var lp = sampling_sort_length(v)
    var nt = sampling_tiles(v)
    var ng = sampling_groups(v)
    var keep = v if top_k == 0 else top_k

    def _pack(t: Int) {imm logits, imm keys, imm ids, imm v, imm l, imm lp}:
        sampling_pack_unit(t, logits, keys, ids, v, l, lp)

    host_parallelize(_pack, b * lp, b * lp)
    var k = 2
    while k <= lp:  # driver-loop: over the network's merge sizes
        var j = k // 2
        while j > 0:  # driver-loop: over the network's stages
            _host_stage(keys, ids, k, j, b * lp // 2)
            j //= 2
        k *= 2

    def _tile(t: Int) {imm logits, imm ids, imm work, imm b, imm v, imm l, imm lp, imm keep, imm temperature}:
        sampling_tile_unit(t, logits, ids, work, b, v, l, lp, keep, temperature)

    host_parallelize(_tile, b * nt, 16 * b * v)

    def _group(t: Int) {imm work, imm b, imm v}:
        sampling_group_unit(t, work, b, v)

    host_parallelize(_group, b * ng, b * nt)

    def _total(r: Int) {imm work, imm b, imm v, imm keep, imm top_p}:
        sampling_total_unit(r, work, b, v, keep, top_p)

    host_parallelize(_total, b, b * ng)

    def _find_count(t: Int) {imm work, imm b, imm v, imm keep}:
        sampling_find_unit(t, work, b, v, keep, SAMPLE_FIND_COUNT)

    host_parallelize(_find_count, b * nt, b * v)

    def _count(r: Int) {imm work, imm b, imm v, imm keep, imm seed, imm row0, imm position}:
        sampling_count_finish(r, work, b, v, keep, seed, row0 + r, position,
                              sampling_tile_min(work, b, v, r, True), sampling_tile_min(work, b, v, r, False))

    host_parallelize(_count, b, b * nt)

    def _find_draw(t: Int) {imm work, imm b, imm v, imm keep}:
        sampling_find_unit(t, work, b, v, keep, SAMPLE_FIND_DRAW)

    host_parallelize(_find_draw, b * nt, b * v)

    def _pick(r: Int) {imm work, imm ids, imm b, imm v, imm lp}:
        sampling_pick_finish(r, work, ids, b, v, lp, sampling_tile_min(work, b, v, r, False))

    host_parallelize(_pick, b, b * nt)


def sampling_row_result(work: FP, b: Int, v: Int, r: Int) -> Tuple[Int, Int]:
    """(token, the lowest non-finite id or -1) of row r after `sampling_pick_rows_host` or the device driver."""
    var bad = _ldi(work, sampling_row_word(b, v, r, SAMPLE_RW_BAD))
    if bad != SAMPLE_NONE:
        return (-1, bad)
    return (_ldi(work, sampling_row_word(b, v, r, SAMPLE_RW_TOKEN)), -1)


# ---------------------------------------------------------------- greedy: the lowest-index maximum
# The greedy pick of a row is the lowest id among the largest logits by `_sampling_key` (raw bits; -0.0 and +0.0
# one key), and any non-finite logit refuses the row with its lowest non-finite id. Lane g of row r reads ids g,
# g + nt, g + 2 nt, ... (nt = sampling_tiles(V) lanes a row, so neighbouring lanes read neighbouring words); a lane's
# (key, id, bad) goes to the work buffer's tile words; the row's minimum over its lanes is exact, so the pick is the
# same at any split. The lane words reuse the sampler's tile regions (tile totals: the key bits, TE: the id, tile bad
# ids: the bad id).

@always_inline
def greedy_lane_unit(t: Int, logits: FP, work: FP, b: Int, v: Int, l: Int):
    """Lane g of row r (t = r nt + g): its (key, lowest id of the key, lowest non-finite id)."""
    var nt = sampling_tiles(v)
    var r = t // nt
    var g = t - r * nt
    var base = (r * l + l - 1) * v
    var best_key = UInt32(0)
    var best = SAMPLE_NONE
    var bad = SAMPLE_NONE
    var i = g
    while i < v:  # small-loop(V / nt = 64 ids of one lane)
        var value = logits[base + i]
        if _nonfinite(value):
            bad = min(bad, i)
        var key = _sampling_key(value)
        if best == SAMPLE_NONE or key > best_key:
            best_key = key
            best = i
        i += nt
    work[_o_tsum(b, v) + r * nt + g] = bitcast[DType.float32](best_key)
    _sti(work, _o_texcl(b, v) + r * nt + g, best)
    _sti(work, _o_tbad(b, v) + r * nt + g, bad)


@always_inline
def greedy_lane_key(work: FP, b: Int, v: Int, r: Int, g: Int) -> UInt32:
    return bitcast[DType.uint32](work[_o_tsum(b, v) + r * sampling_tiles(v) + g])


@always_inline
def greedy_lane_index(work: FP, b: Int, v: Int, r: Int, g: Int) -> Int:
    return _ldi(work, _o_texcl(b, v) + r * sampling_tiles(v) + g)


@always_inline
def greedy_replaces(key_a: UInt32, index_a: Int, key_b: UInt32, index_b: Int) -> Bool:
    """True when candidate b replaces candidate a: a larger key, or the same key at a lower id (SAMPLE_NONE is no
    candidate)."""
    if index_b == SAMPLE_NONE:
        return False
    return index_a == SAMPLE_NONE or key_b > key_a or (key_b == key_a and index_b < index_a)


@always_inline
def greedy_row_finish(r: Int, work: FP, b: Int, v: Int, best: Int, first_bad: Int):
    """Row r's result words after the reduction over its lanes."""
    _sti(work, sampling_row_word(b, v, r, SAMPLE_RW_TOKEN), best)
    _sti(work, sampling_row_word(b, v, r, SAMPLE_RW_BAD), first_bad)


def greedy_pick_rows_host(logits: FP, b: Int, l: Int, v: Int, work: FP):
    """The greedy pick of b rows on the host pool: the lanes of every row across the cores, then one unit a row
    over its V / 64 lane words. The result is the row words SAMPLE_RW_TOKEN and SAMPLE_RW_BAD."""
    var nt = sampling_tiles(v)

    def _lane(t: Int) {imm logits, imm work, imm b, imm v, imm l}:
        greedy_lane_unit(t, logits, work, b, v, l)

    host_parallelize(_lane, b * nt, b * v)

    def _row(r: Int) {imm work, imm b, imm v, imm nt}:
        var key = UInt32(0)
        var best = SAMPLE_NONE
        for g in range(nt):  # small-loop(V / 64 lane words of one row: an exact reduction)
            var kg = greedy_lane_key(work, b, v, r, g)
            var ig = greedy_lane_index(work, b, v, r, g)
            if greedy_replaces(key, best, kg, ig):
                key = kg
                best = ig
        greedy_row_finish(r, work, b, v, best, sampling_tile_min(work, b, v, r, True))

    host_parallelize(_row, b, b * nt)
