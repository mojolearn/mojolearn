# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The one FP32 sampling policy of a language model's next token, parallel inside a row.

The rule, the same on the host column and on every GPU:

  1. Order. The row's tokens in descending logit order, the lowest token id first among equal logits. Logits
     are ordered by their raw bits (-0.0 and +0.0 are one key; a subnormal keeps its place), never by a float
     compare. The sort is the library's bitonic network (autograd/embedding_ops.mojo `emb_sort_exchange`) over
     (key, id) words; the row is padded to a power of two with keys after every logit.
  2. Refusal. Any non-finite logit (NaN, +inf or -inf) refuses the row; the reported token is the lowest
     non-finite id.
  3. Weights. keep = top_k (0: the whole vocabulary), then on past every rank whose logit equals (step 1's key) the
     one of rank top_k - 1: a tie at the cut is kept whole, as Hugging Face's TopKLogitsWarper keeps it. The weight
     of rank i < keep is `_sampling_weight(logit, maximum, temperature)` (portable FP32 exp and division, flush to
     zero).
  4. Prefix sums, in a fixed order. The ranks are cut into tiles of SAMPLE_TILE. Above the tiles is a tree:
     level 0 is the tiles, each node of level k + 1 has the next SAMPLE_FAN nodes of level k as its children,
     and the levels go up to one root (K levels above the tiles; K = 0 for one tile). L(i) is the compensated
     sum of the weights from the start of i's tile through i, in rank order. A node's total is the plain sum
     of its children's totals in order (a tile's total is its last L); E(n) is the plain sum, in order, of the
     totals of the children before n under n's parent. The prefix of rank i is
     P(i) = ((...(E(a[K-1]) + E(a[K-2])) + ...) + E(a[0])) + L(i), with a[k] the ancestor of i's tile at
     level k (a[0] the tile), the highest level first; for K = 0 it is L(i). Every add is an FP32 add with
     operands and result flushed to zero. total = P(keep - 1).
  5. Nucleus. limit = top_p * total (flushed). count = 1 + the lowest rank i < keep with P(i) >= limit, else
     keep. retained = P(count - 1).
  6. Draw. u = the top 24 bits of `sampling_random(seed, row, position)` times 2^-24; target = u * retained. The
     pick is the lowest rank i < count with target < P(i), else rank count - 1; the token is that rank's id.

Every step is a set of independent units: the pack and each network stage one unit a word, the tile pass one unit
a tile, each tree level one unit a node, the root one unit a row, the "lowest rank" searches one unit a tile and
then a minimum up the same tree (an integer minimum, the same in any order). So the host runs the units on its pool
and a GPU runs them as threads: the same words on every column, by construction, never by agreement of two
implementations. No unit's loop grows with the vocabulary: a tile reads SAMPLE_TILE ranks, a node SAMPLE_FAN
children, an ancestor walk K <= 5 levels (below 2^31 ranks).

Cost (the block sizes). The network is O(V log^2 V) compare-exchanges in log2(Lp) (log2(Lp) + 1) / 2 launches of
b Lp / 2 units: the cost of a sampled token, and spread over the whole device for any row count. A tile of 64
ranks is 64 dependent compensated adds a unit (about 256 flops), small next to one network stage, while V / 64
units fill a GPU for any V above about 10^4 even at one row; a fan of 64 keeps every tree unit at 64 dependent
adds, and the tree has K = 1 level for V <= 4,096, 2 for V <= 262,144 and 3 for V <= 16.7 million: one launch a
level below the root for the sums and for each of the two searches' minimums. Larger tiles leave a one-row GPU idle;
smaller ones deepen the tree. Nothing here keys on a vocabulary size.

Scratch (every buffer is float32 words; an int32 is held as its bit pattern):
  keys, ids    b * Lp words each, Lp = sampling_sort_length(V);
  work         sampling_work_words(b, V): L (b * V); the tree's node totals, E, lowest bad ids and search
               candidates (b * N each, N = the nodes of a row's tree over every level, the root included); then
               SAMPLE_ROW_WORDS a row.
"""
from std.memory import bitcast
from core.f32_pointer import FP
from core.host_parallel import host_parallelize
from core.splitmix64 import splitmix64_finalizer
from checks.numerics import portable_expf, portable_divf, pinned_mul_f32, _ftz_always
from autograd.embedding_ops import emb_sort_exchange

comptime SAMPLE_TILE = 64
comptime SAMPLE_FAN_BITS = 6
comptime SAMPLE_FAN = 1 << SAMPLE_FAN_BITS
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
comptime SAMPLE_RW_KEEP = 7  # step 3's keep, the ties at the cut counted
# the two searches of step 5 and step 6
comptime SAMPLE_FIND_COUNT = 0
comptime SAMPLE_FIND_DRAW = 1


def sampling_random(seed: UInt64, row: Int, position: Int) -> UInt64:
    var x = seed + UInt64(row) * UInt64(0xD2B74407B1CE6E93)
    x += UInt64(position + 1) * UInt64(0x9E3779B97F4A7C15)
    return splitmix64_finalizer(x)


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
    return Int(bitcast[DType.int32](p[unsafe_offset=i]))


@always_inline
def _sti(p: FP, i: Int, v: Int):
    p[unsafe_offset=i] = bitcast[DType.float32](Int32(v))


@always_inline
def _nonfinite(value: Float32) -> Bool:
    return (rebind[UInt32](value.to_bits()) & UInt32(0x7F800000)) == UInt32(0x7F800000)


@always_inline
def _descending_key(value: Float32) -> Int:
    """The signed int32 sort key whose ascending order is the descending
    logit order of step 1 (`_sampling_key` reversed)."""
    var d = ~_sampling_key(value)
    return Int(bitcast[DType.int32](d ^ UInt32(0x80000000)))


# ---------------------------------------------------------------- the tree over a row's tiles (or lanes)
# Level 0 holds `leaves` nodes; node u of level k + 1 has nodes u * SAMPLE_FAN .. u * SAMPLE_FAN + SAMPLE_FAN - 1 of
# level k (those that exist) as its children; the last level has one node, the root. A row's nodes are stored level
# after level (level 0 first), so a row holds `tree_nodes(leaves)` words of each node quantity. The loops below run
# over the levels: at most 6 below 2^31 leaves.

@always_inline
def tree_up(n: Int) -> Int:
    """The nodes of the level above a level of n nodes."""
    return (n + SAMPLE_FAN - 1) >> SAMPLE_FAN_BITS


@always_inline
def tree_levels(leaves: Int) -> Int:
    """K: the levels above the leaves up to the root (0 for one leaf)."""
    var n = leaves
    var k = 0
    while n > 1:  # small-loop(tree levels: at most 6)
        n = tree_up(n)
        k += 1
    return k


@always_inline
def tree_size(leaves: Int, k: Int) -> Int:
    """The nodes of level k."""
    var n = leaves
    for _ in range(k):  # small-loop(tree levels: at most 6)
        n = tree_up(n)
    return n


@always_inline
def tree_offset(leaves: Int, k: Int) -> Int:
    """The index of level k's first node among a row's nodes."""
    var n = leaves
    var at = 0
    for _ in range(k):  # small-loop(tree levels: at most 6)
        at += n
        n = tree_up(n)
    return at


@always_inline
def tree_nodes(leaves: Int) -> Int:
    """A row's nodes over every level, the root included."""
    return tree_offset(leaves, tree_levels(leaves)) + 1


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
def _nodes(v: Int) -> Int:
    return tree_nodes(sampling_tiles(v))


def sampling_sort_words(b: Int, v: Int) -> Int:
    """Words of each of the keys and ids buffers."""
    return b * sampling_sort_length(v)


def sampling_work_words(b: Int, v: Int) -> Int:
    """Words of the work buffer."""
    return b * (v + 4 * _nodes(v) + SAMPLE_ROW_WORDS)


@always_inline
def _o_sum(b: Int, v: Int) -> Int:
    return b * v


@always_inline
def _o_exc(b: Int, v: Int) -> Int:
    return b * v + b * _nodes(v)


@always_inline
def _o_bad(b: Int, v: Int) -> Int:
    return b * v + 2 * b * _nodes(v)


@always_inline
def _o_cand(b: Int, v: Int) -> Int:
    return b * v + 3 * b * _nodes(v)


@always_inline
def _node(v: Int, r: Int, k: Int, u: Int) -> Int:
    """Node u of level k of row r, relative to the start of a node quantity's region."""
    var nt = sampling_tiles(v)
    return r * tree_nodes(nt) + tree_offset(nt, k) + u


@always_inline
def sampling_row_word(b: Int, v: Int, r: Int, word: Int) -> Int:
    """The index in `work` of row r's row word `word` (SAMPLE_RW_*)."""
    return b * v + 4 * b * _nodes(v) + r * SAMPLE_ROW_WORDS + word


@always_inline
def sampling_rank_id(ids: FP, r: Int, i: Int, lp: Int) -> Int:
    """The token id of rank i of row r after the network (an odd line ends descending)."""
    var slot = i if (r & 1) == 0 else lp - 1 - i
    return _ldi(ids, r * lp + slot)


@always_inline
def _tile_base(work: FP, b: Int, v: Int, r: Int, t: Int) -> Float32:
    """The sum of step 4 before L(i) for every rank i of tile t of row r: E of its ancestors, the highest level
    first (0 for a one-tile row); needs the tree pass and the row total."""
    var levels = tree_levels(sampling_tiles(v))
    if levels == 0:
        return Float32(0)
    var region = _o_exc(b, v)
    var acc = work[unsafe_offset=region + _node(v, r, levels - 1, t >> (SAMPLE_FAN_BITS * (levels - 1)))]
    var k = levels - 2
    while k >= 0:  # small-loop(tree levels: at most 6)
        acc = _add(acc, work[unsafe_offset=region + _node(v, r, k, t >> (SAMPLE_FAN_BITS * k))])
        k -= 1
    return acc


@always_inline
def _prefix(work: FP, b: Int, v: Int, r: Int, i: Int) -> Float32:
    """P(i) of row r (step 4)."""
    return _add(_tile_base(work, b, v, r, i // SAMPLE_TILE), work[unsafe_offset=r * v + i])


@always_inline
def _scan_node(work: FP, b: Int, v: Int, r: Int, k: Int, u: Int):
    """Node u of level k >= 1 of row r: E of its children in child order, its total, and its children's lowest
    bad id."""
    var below = tree_size(sampling_tiles(v), k - 1)
    var lo = u * SAMPLE_FAN
    var hi = min(lo + SAMPLE_FAN, below)
    var child = _node(v, r, k - 1, 0)
    var acc = Float32(0)
    var bad = SAMPLE_NONE
    for c in range(lo, hi):  # small-loop(SAMPLE_FAN children of one node)
        work[unsafe_offset=_o_exc(b, v) + child + c] = acc
        acc = _add(acc, work[unsafe_offset=_o_sum(b, v) + child + c])
        bad = min(bad, _ldi(work, _o_bad(b, v) + child + c))
    var at = _node(v, r, k, u)
    work[unsafe_offset=_o_sum(b, v) + at] = acc
    _sti(work, _o_bad(b, v) + at, bad)


@always_inline
def _min_node(work: FP, b: Int, v: Int, r: Int, k: Int, u: Int) -> Int:
    """Node u of level k >= 1 of row r: the minimum of its children's search candidates (stored and returned)."""
    var below = tree_size(sampling_tiles(v), k - 1)
    var lo = u * SAMPLE_FAN
    var hi = min(lo + SAMPLE_FAN, below)
    var child = _o_cand(b, v) + _node(v, r, k - 1, 0)
    var m = SAMPLE_NONE
    for c in range(lo, hi):  # small-loop(SAMPLE_FAN children of one node)
        m = min(m, _ldi(work, child + c))
    _sti(work, _o_cand(b, v) + _node(v, r, k, u), m)
    return m


@always_inline
def _root_min(work: FP, b: Int, v: Int, r: Int) -> Int:
    """Row r's search result: the root's minimum (its children are the level below, made by the min units)."""
    var levels = tree_levels(sampling_tiles(v))
    if levels == 0:
        return _ldi(work, _o_cand(b, v) + _node(v, r, 0, 0))
    return _min_node(work, b, v, r, levels, 0)


# ---------------------------------------------------------------- the units (host task or GPU thread)

@always_inline
def sampling_pack_unit(t: Int, logits: FP, keys: FP, ids: FP, v: Int, l: Int, lp: Int):
    """Word t of the b * Lp (key, id) words: row r = t // Lp, slot j; the logits of row r's last position
    (rows of l positions by V)."""
    var r = t // lp
    var j = t - r * lp
    var key = SAMPLE_NONE
    if j < v:
        key = _descending_key(logits[unsafe_offset=(r * l + l - 1) * v + j])
    _sti(keys, t, key)
    _sti(ids, t, j)


@always_inline
def sampling_stage_unit(t: Int, keys: FP, ids: FP, k: Int, j: Int):
    """Compare-exchange t of the network stage (merge size k, partner distance j): b * Lp / 2 units."""
    emb_sort_exchange(keys, ids, t, k, j)


@always_inline
def _kept_ranks(logits: FP, ids: FP, base: Int, r: Int, top: Int, v: Int, lp: Int) -> Int:
    """Step 3's keep of row r for a cut of `top` ranks (1 <= top <= V): the ranks are sorted, so the ones that tie with
    rank top - 1 end at the first other key. No cut reads nothing, and a cut without a tie reads two words."""
    if top >= v:
        return v
    var cut = _sampling_key(logits[unsafe_offset=base + sampling_rank_id(ids, r, top - 1, lp)])
    if _sampling_key(logits[unsafe_offset=base + sampling_rank_id(ids, r, top, lp)]) != cut:
        return top
    var lo = top + 1
    var hi = v
    while lo < hi:  # small-loop(the bisection: at most 31 steps)
        var mid = (lo + hi) // 2
        if _sampling_key(logits[unsafe_offset=base + sampling_rank_id(ids, r, mid, lp)]) == cut:
            lo = mid + 1
        else:
            hi = mid
    return lo


@always_inline
def _tile_kept(logits: FP, ids: FP, base: Int, r: Int, top: Int, lo: Int, hi: Int, lp: Int) -> Int:
    """Step 3's keep as far as tile [lo, hi) of row r needs it, for a tile that holds ranks past a cut of `top`
    (hi > top): its ranks below `top`, then those that tie with rank top - 1. The ranks are sorted, so the tie's ranks
    are adjacent: without a tie in the tile this reads the cut and the tile's first rank past it (the words the tile's
    own loop loads next), and a tie is followed no further than the tile's end. No bisection: the row's whole keep is
    tile 0's (`_kept_ranks`), once a row."""
    var keep = max(lo, top)
    var cut = _sampling_key(logits[unsafe_offset=base + sampling_rank_id(ids, r, top - 1, lp)])
    while keep < hi and _sampling_key(logits[unsafe_offset=base + sampling_rank_id(ids, r, keep, lp)]) == cut:  # small-loop(the tie's ranks inside one tile: none without a tie)
        keep += 1
    return keep


@always_inline
def sampling_tile_unit(t: Int, logits: FP, ids: FP, work: FP, b: Int, v: Int, l: Int, lp: Int, top: Int,
                       temperature: Float32):
    """Tile g of row r (t = r nt + g): the lowest non-finite id among its ranks, and for its ranks below keep the
    weights' compensated in-tile prefix L and the tile total (0 past keep): the tree's level 0. `top` is top_k, the
    vocabulary for no cut. The row's keep is found once a row, by tile 0, which leaves it for the later steps (the
    tiles of one launch cannot read it). A tile whose ranks all lie below `top` reads nothing for the cut, as before
    the tie rule; a tile past it reads the cut's word and its own first rank (`_tile_kept`)."""
    var nt = sampling_tiles(v)
    var r = t // nt
    var g = t - r * nt
    var base = (r * l + l - 1) * v
    var lo = g * SAMPLE_TILE
    var hi = min(lo + SAMPLE_TILE, v)
    var keep = top
    if g == 0:
        keep = _kept_ranks(logits, ids, base, r, top, v, lp)
        _sti(work, sampling_row_word(b, v, r, SAMPLE_RW_KEEP), keep)
    elif hi > top:
        keep = _tile_kept(logits, ids, base, r, top, lo, hi, lp)
    var maximum = logits[unsafe_offset=base + sampling_rank_id(ids, r, 0, lp)]
    var bad = SAMPLE_NONE
    var total = Float32(0)
    var correction = Float32(0)
    for i in range(lo, hi):  # small-loop(SAMPLE_TILE ranks: one tile)
        var token = sampling_rank_id(ids, r, i, lp)
        var value = logits[unsafe_offset=base + token]
        if _nonfinite(value):
            bad = min(bad, token)
        if i < keep:
            _compensated_add(_sampling_weight(value, maximum, temperature), total, correction)
            work[unsafe_offset=r * v + i] = total
    var at = _node(v, r, 0, g)
    work[unsafe_offset=_o_sum(b, v) + at] = total
    _sti(work, _o_bad(b, v) + at, bad)


@always_inline
def sampling_scan_unit(t: Int, work: FP, b: Int, v: Int, k: Int):
    """Node u of tree level k (1 <= k < K) of row r (t = r n_k + u): E of its children, its total, its lowest bad
    id. Run level by level upwards; the root is the row unit's (`sampling_total_unit`)."""
    var n = tree_size(sampling_tiles(v), k)
    var r = t // n
    _scan_node(work, b, v, r, k, t - r * n)


@always_inline
def sampling_total_unit(r: Int, work: FP, b: Int, v: Int, top_p: Float32):
    """Row r: the root's node pass, the row's lowest bad id, total = P(keep - 1), limit."""
    var levels = tree_levels(sampling_tiles(v))
    if levels > 0:
        _scan_node(work, b, v, r, levels, 0)
    _sti(work, sampling_row_word(b, v, r, SAMPLE_RW_BAD), _ldi(work, _o_bad(b, v) + _node(v, r, levels, 0)))
    var total = _prefix(work, b, v, r, _ldi(work, sampling_row_word(b, v, r, SAMPLE_RW_KEEP)) - 1)
    work[unsafe_offset=sampling_row_word(b, v, r, SAMPLE_RW_TOTAL)] = total
    work[unsafe_offset=sampling_row_word(b, v, r, SAMPLE_RW_LIMIT)] = _ftz_always(pinned_mul_f32(_ftz_always(top_p), total))


@always_inline
def sampling_find_unit(t: Int, work: FP, b: Int, v: Int, which: Int):
    """Tile g of row r: the lowest rank i of the tile with P(i) >= limit and i < keep (SAMPLE_FIND_COUNT), or with
    target < P(i) and i < count (SAMPLE_FIND_DRAW); SAMPLE_NONE when there is none."""
    var nt = sampling_tiles(v)
    var r = t // nt
    var g = t - r * nt
    var bound = _ldi(work, sampling_row_word(b, v, r, SAMPLE_RW_KEEP))
    var threshold = work[unsafe_offset=sampling_row_word(b, v, r, SAMPLE_RW_LIMIT)]
    if which == SAMPLE_FIND_DRAW:
        bound = _ldi(work, sampling_row_word(b, v, r, SAMPLE_RW_COUNT))
        threshold = work[unsafe_offset=sampling_row_word(b, v, r, SAMPLE_RW_TARGET)]
    var lo = g * SAMPLE_TILE
    var hi = min(lo + SAMPLE_TILE, bound)
    var found = SAMPLE_NONE
    if lo < hi:
        var base = _tile_base(work, b, v, r, g)
        for i in range(lo, hi):  # small-loop(SAMPLE_TILE ranks: one tile)
            var p = _add(base, work[unsafe_offset=r * v + i])
            var hit = p >= threshold if which == SAMPLE_FIND_COUNT else threshold < p
            if hit:
                found = i
                break
    _sti(work, _o_cand(b, v) + _node(v, r, 0, g), found)


@always_inline
def sampling_min_unit(t: Int, work: FP, b: Int, v: Int, k: Int):
    """Node u of tree level k (1 <= k < K) of row r (t = r n_k + u): the minimum of its children's candidates. Run
    level by level upwards after a search; the root is the row unit's."""
    var n = tree_size(sampling_tiles(v), k)
    var r = t // n
    _ = _min_node(work, b, v, r, k, t - r * n)


@always_inline
def sampling_count_finish(r: Int, work: FP, b: Int, v: Int, seed: UInt64, row: Int, position: Int):
    """Row r after the count search and its minimum units: count (from the lowest rank reaching the limit),
    retained, the draw's target. `row` is the row's index in the random counter."""
    var first_hit = _root_min(work, b, v, r)
    var count = _ldi(work, sampling_row_word(b, v, r, SAMPLE_RW_KEEP)) if first_hit == SAMPLE_NONE else first_hit + 1
    var retained = _prefix(work, b, v, r, count - 1)
    var uniform = pinned_mul_f32(Float32(sampling_random(seed, row, position) >> 40), Float32(1.0 / 16777216.0))
    _sti(work, sampling_row_word(b, v, r, SAMPLE_RW_COUNT), count)
    work[unsafe_offset=sampling_row_word(b, v, r, SAMPLE_RW_RETAINED)] = retained
    work[unsafe_offset=sampling_row_word(b, v, r, SAMPLE_RW_TARGET)] = pinned_mul_f32(uniform, retained)


@always_inline
def sampling_pick_finish(r: Int, work: FP, ids: FP, b: Int, v: Int, lp: Int):
    """Row r after the draw's search and its minimum units: the picked token."""
    var rank = _root_min(work, b, v, r)
    if rank == SAMPLE_NONE:
        rank = _ldi(work, sampling_row_word(b, v, r, SAMPLE_RW_COUNT)) - 1
    _sti(work, sampling_row_word(b, v, r, SAMPLE_RW_TOKEN), sampling_rank_id(ids, r, rank, lp))


# ---------------------------------------------------------------- the host driver

def _host_stage(keys: FP, ids: FP, k: Int, j: Int, n: Int):
    """One network stage's n compare-exchanges on the host pool."""

    def _stage(t: Int) {imm keys, imm ids, imm k, imm j}:
        sampling_stage_unit(t, keys, ids, k, j)

    host_parallelize(_stage, n, 2 * n)


def sampling_sort_host(logits: FP, b: Int, l: Int, v: Int, keys: FP, ids: FP):
    """Step 1 on the host pool: the pack, then the network."""
    var lp = sampling_sort_length(v)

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


def _host_scan_level(work: FP, b: Int, v: Int, k: Int):
    """Tree level k's node units of every row on the host pool."""
    var n = b * tree_size(sampling_tiles(v), k)

    def _scan(t: Int) {imm work, imm b, imm v, imm k}:
        sampling_scan_unit(t, work, b, v, k)

    host_parallelize(_scan, n, SAMPLE_FAN * n)


def _host_min_level(work: FP, b: Int, v: Int, k: Int):
    """Tree level k's minimum units of every row on the host pool."""
    var n = b * tree_size(sampling_tiles(v), k)

    def _min(t: Int) {imm work, imm b, imm v, imm k}:
        sampling_min_unit(t, work, b, v, k)

    host_parallelize(_min, n, SAMPLE_FAN * n)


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
    var levels = tree_levels(nt)
    var top = v if top_k == 0 else top_k
    sampling_sort_host(logits, b, l, v, keys, ids)

    def _tile(t: Int) {imm logits, imm ids, imm work, imm b, imm v, imm l, imm lp, imm top, imm temperature}:
        sampling_tile_unit(t, logits, ids, work, b, v, l, lp, top, temperature)

    host_parallelize(_tile, b * nt, 16 * b * v)
    for level in range(1, levels):  # driver-loop: over the tree's levels below the root
        _host_scan_level(work, b, v, level)

    def _total(r: Int) {imm work, imm b, imm v, imm top_p}:
        sampling_total_unit(r, work, b, v, top_p)

    host_parallelize(_total, b, SAMPLE_FAN * b)

    def _find_count(t: Int) {imm work, imm b, imm v}:
        sampling_find_unit(t, work, b, v, SAMPLE_FIND_COUNT)

    host_parallelize(_find_count, b * nt, b * v)
    for level in range(1, levels):  # driver-loop: over the tree's levels below the root
        _host_min_level(work, b, v, level)

    def _count(r: Int) {imm work, imm b, imm v, imm seed, imm row0, imm position}:
        sampling_count_finish(r, work, b, v, seed, row0 + r, position)

    host_parallelize(_count, b, SAMPLE_FAN * b)

    def _find_draw(t: Int) {imm work, imm b, imm v}:
        sampling_find_unit(t, work, b, v, SAMPLE_FIND_DRAW)

    host_parallelize(_find_draw, b * nt, b * v)
    for level in range(1, levels):  # driver-loop: over the tree's levels below the root
        _host_min_level(work, b, v, level)

    def _pick(r: Int) {imm work, imm ids, imm b, imm v, imm lp}:
        sampling_pick_finish(r, work, ids, b, v, lp)

    host_parallelize(_pick, b, SAMPLE_FAN * b)


def sampling_row_result(work: FP, b: Int, v: Int, r: Int) -> Tuple[Int, Int]:
    """(token, the lowest non-finite id or -1) of row r after `sampling_pick_rows_host` or the device driver."""
    var bad = _ldi(work, sampling_row_word(b, v, r, SAMPLE_RW_BAD))
    if bad != SAMPLE_NONE:
        return (-1, bad)
    return (_ldi(work, sampling_row_word(b, v, r, SAMPLE_RW_TOKEN)), -1)


@always_inline
def sampling_warp_unit(t: Int, logits: FP, ids: FP, work: FP, b: Int, v: Int, lp: Int, temperature: Float32, dst: FP):
    """The processed score of rank i of row r (t = r V + i; rows of one position) after a sampled pick of these logits:
    logit / temperature where the pick could draw it, a rank below SAMPLE_RW_COUNT (what top_k, its tie at the cut kept
    whole, and top_p left), else minus infinity. Every rank writes its own token's word."""
    var r = t // v
    var i = t - r * v
    var at = r * v + sampling_rank_id(ids, r, i, lp)
    if i < _ldi(work, sampling_row_word(b, v, r, SAMPLE_RW_COUNT)):
        dst[unsafe_offset=at] = portable_divf(logits[unsafe_offset=at], temperature)
    else:
        dst[unsafe_offset=at] = bitcast[DType.float32](UInt32(0xFF800000))


# ---------------------------------------------------------------- greedy: the lowest-index maximum
# The greedy pick of a row is the lowest id among the largest logits by `_sampling_key` (raw bits; -0.0 and +0.0
# one key), and any non-finite logit refuses the row with its lowest non-finite id. Lane g of row r reads ids g,
# g + nt, g + 2 nt, ... (nt = sampling_tiles(V) lanes a row, so neighbouring lanes read neighbouring words, at most
# SAMPLE_TILE ids a lane); the lanes are the leaves of the sampler's tree, each node keeps the best (key, id) and
# the lowest bad id of its children, and the root is the row's pick. The choice is exact, so the pick is the same at
# any split. The node words reuse the sampler's regions (totals: the key bits, E: the id, bad ids: the bad id).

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
    while i < v:  # small-loop(at most SAMPLE_TILE ids of one lane)
        var value = logits[unsafe_offset=base + i]
        if _nonfinite(value):
            bad = min(bad, i)
        var key = _sampling_key(value)
        if best == SAMPLE_NONE or key > best_key:
            best_key = key
            best = i
        i += nt
    var at = _node(v, r, 0, g)
    work[unsafe_offset=_o_sum(b, v) + at] = bitcast[DType.float32](best_key)
    _sti(work, _o_exc(b, v) + at, best)
    _sti(work, _o_bad(b, v) + at, bad)


@always_inline
def greedy_replaces(key_a: UInt32, index_a: Int, key_b: UInt32, index_b: Int) -> Bool:
    """True when candidate b replaces candidate a: a larger key, or the same key at a lower id (SAMPLE_NONE is no
    candidate)."""
    if index_b == SAMPLE_NONE:
        return False
    return index_a == SAMPLE_NONE or key_b > key_a or (key_b == key_a and index_b < index_a)


@always_inline
def _greedy_node(work: FP, b: Int, v: Int, r: Int, k: Int, u: Int):
    """Node u of level k >= 1 of row r: the best (key, id) of its children and their lowest bad id."""
    var below = tree_size(sampling_tiles(v), k - 1)
    var lo = u * SAMPLE_FAN
    var hi = min(lo + SAMPLE_FAN, below)
    var child = _node(v, r, k - 1, 0)
    var key = UInt32(0)
    var best = SAMPLE_NONE
    var bad = SAMPLE_NONE
    for c in range(lo, hi):  # small-loop(SAMPLE_FAN children of one node)
        var kc = bitcast[DType.uint32](work[unsafe_offset=_o_sum(b, v) + child + c])
        var ic = _ldi(work, _o_exc(b, v) + child + c)
        if greedy_replaces(key, best, kc, ic):
            key = kc
            best = ic
        bad = min(bad, _ldi(work, _o_bad(b, v) + child + c))
    var at = _node(v, r, k, u)
    work[unsafe_offset=_o_sum(b, v) + at] = bitcast[DType.float32](key)
    _sti(work, _o_exc(b, v) + at, best)
    _sti(work, _o_bad(b, v) + at, bad)


@always_inline
def greedy_level_unit(t: Int, work: FP, b: Int, v: Int, k: Int):
    """Node u of tree level k (1 <= k < K) of row r (t = r n_k + u)."""
    var n = tree_size(sampling_tiles(v), k)
    var r = t // n
    _greedy_node(work, b, v, r, k, t - r * n)


@always_inline
def greedy_row_unit(r: Int, work: FP, b: Int, v: Int):
    """Row r: the root node, then the row's result words SAMPLE_RW_TOKEN and SAMPLE_RW_BAD."""
    var levels = tree_levels(sampling_tiles(v))
    if levels > 0:
        _greedy_node(work, b, v, r, levels, 0)
    var at = _node(v, r, levels, 0)
    _sti(work, sampling_row_word(b, v, r, SAMPLE_RW_TOKEN), _ldi(work, _o_exc(b, v) + at))
    _sti(work, sampling_row_word(b, v, r, SAMPLE_RW_BAD), _ldi(work, _o_bad(b, v) + at))


def _host_greedy_level(work: FP, b: Int, v: Int, k: Int):
    """Tree level k's greedy node units of every row on the host pool."""
    var n = b * tree_size(sampling_tiles(v), k)

    def _level(t: Int) {imm work, imm b, imm v, imm k}:
        greedy_level_unit(t, work, b, v, k)

    host_parallelize(_level, n, SAMPLE_FAN * n)


def greedy_pick_rows_host(logits: FP, b: Int, l: Int, v: Int, work: FP):
    """The greedy pick of b rows on the host pool: the lanes of every row across the cores, then the tree's levels,
    then one unit a row (the root). The result is the row words SAMPLE_RW_TOKEN and SAMPLE_RW_BAD."""
    var nt = sampling_tiles(v)
    var levels = tree_levels(nt)

    def _lane(t: Int) {imm logits, imm work, imm b, imm v, imm l}:
        greedy_lane_unit(t, logits, work, b, v, l)

    host_parallelize(_lane, b * nt, b * v)
    for level in range(1, levels):  # driver-loop: over the tree's levels below the root
        _host_greedy_level(work, b, v, level)

    def _row(r: Int) {imm work, imm b, imm v}:
        greedy_row_unit(r, work, b, v)

    host_parallelize(_row, b, SAMPLE_FAN * b)
