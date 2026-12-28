# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE MEASUREMENTS OF LABELLED ARRAYS, THEIR CELLS (lane w753, 2026-12-23): scipy.ndimage's sum_labels, mean, variance,
standard_deviation, minimum, maximum, extrema, their positions, median, center_of_mass and histogram, one cell of one
step each, written once for the kernels (image/ndi_measure_device.mojo) and the host loops
(image/host/ndi_measure_host.mojo).

THE STEPS. The labels asked for, distinct and ascending, are the GROUPS 0 .. k - 1.
  1. each element finds its group by its label (`measure_group`; k: none)
  2. the elements are ordered by group, those of a group by position (for a median: by value, then position)
  3. a group's elements are folded in CHUNKS of `measure_chunk_length` of them, each chunk in order, then the chunks'
     words in order (`measure_chunk`, `measure_join`): the tree is fixed by the array's and the group's sizes alone, so
     every column adds in one order whatever its threads
  4. each label asked for takes its group's words (`measure_answer`, `measure_place`)
Sums run in binary64 words (core/d64_words.mojo, the same words on every device). A minimum or maximum is the first
element in position order that no other undercuts or exceeds, a NaN counting as the extreme (NumPy's rule)."""
from core.d64_words import (
    D64, D64_HALF, D64_NAN, D64_ONE, D64_ZERO, dadd, dcanon, ddiv, deq, dfrom_int, disnan, dle, dlt, dmul, dsqrt, dsub,
    dto_int,
)
from image.ndi_fourier import NdiU64Ptr
from image.resample_body import ImgI32Ptr

comptime MEASURE_CHUNK = 1024

# ---- what a fold keeps: a word and, for an extreme, its position
comptime MEASURE_SUM = 0
comptime MEASURE_MOMENT = 1  # element times its position on one axis
comptime MEASURE_SQUARES = 2  # (element - the group's mean)^2
comptime MEASURE_LEAST = 3
comptime MEASURE_MOST = 4

# ---- how a group's word becomes the answer
comptime MEASURE_RAW = 0
comptime MEASURE_OVER_COUNT = 1
comptime MEASURE_ROOT = 2  # sqrt(word / count)
comptime MEASURE_OVER_SUM = 3  # word / the group's sum


@always_inline
def measure_spread(g: ImgI32Ptr, rank: Int, t: Int) -> Int:
    """The element of a broadcast array that element t of the common shape reads. `g`: the common lengths, their steps,
    the array's own steps (0 along an axis it is repeated on)."""
    var at = 0
    for a in range(rank):  # small-loop(rank <= NDI_MAX_RANK)
        at += ((t // Int(g[unsafe_offset=rank + a])) % Int(g[unsafe_offset=a])) * Int(g[unsafe_offset=2 * rank + a])
    return at


@always_inline
def measure_key(x: D64) -> UInt64:
    """The unsigned word ordered as the double: -0 and +0 one word, every NaN above +inf."""
    if disnan(x):
        return UInt64(0xFFF8000000000000)
    if (x << 1) == 0:
        return UInt64(0x8000000000000000)
    if (x >> 63) != 0:
        return ~x
    return x | UInt64(0x8000000000000000)


@always_inline
def measure_group(label: D64, keys: NdiU64Ptr, k: Int) -> Int:
    """The group whose label (its key in the ascending `keys`) this is, or k."""
    var key = measure_key(label)
    var lo = 0
    var hi = k
    while lo < hi:  # small-loop(a binary search over the labels asked for)
        var mid = (lo + hi) // 2
        if keys[unsafe_offset=mid] < key:
            lo = mid + 1
        else:
            hi = mid
    return lo if lo < k and keys[unsafe_offset=lo] == key and not disnan(label) else k


@always_inline
def measure_first(groups: ImgI32Ptr, n: Int, g: Int) -> Int:
    """The first place whose word is not below g in `groups`, ascending."""
    var lo = 0
    var hi = n
    while lo < hi:  # small-loop(a binary search over the ordered groups)
        var mid = (lo + hi) // 2
        if Int(groups[unsafe_offset=mid]) < g:
            lo = mid + 1
        else:
            hi = mid
    return lo


def measure_chunk_length(n: Int) -> Int:
    """The elements of a chunk of an array of n: MEASURE_CHUNK, or the first of its doublings whose square holds n, so
    that neither a chunk nor the chunks of one group are a longer chain than the other (at most 2^16 each)."""
    var length = MEASURE_CHUNK
    while length * length < n:  # small-loop(at most six doublings)
        length *= 2
    return length


@always_inline
def measure_chunks(count: Int, length: Int) -> Int:
    return (count + length - 1) // length


@always_inline
def _less(a: D64, b: D64) -> Bool:
    """a before b where the smallest is wanted: a NaN before every number."""
    return dlt(a, b) or (disnan(a) and not disnan(b))


@always_inline
def _more(a: D64, b: D64) -> Bool:
    return dlt(b, a) or (disnan(a) and not disnan(b))


@always_inline
def measure_chunk[KIND: Int](x: NdiU64Ptr, order: ImgI32Ptr, first: Int, stop: Int, centre: D64, stride: Int, d: Int,
                             part: NdiU64Ptr, c: Int):
    """Chunk c, the ordered elements first .. stop - 1 (at least one), into part[2 c] (its word) and part[2 c + 1] (its
    position). `centre`: the group's mean; `stride` and `d`: MOMENT's axis."""
    var at = Int(order[unsafe_offset=first])
    var word = x[unsafe_offset=at]
    var place = at
    comptime if KIND == MEASURE_MOMENT:
        word = dmul(word, dfrom_int((at // stride) % d))
    elif KIND == MEASURE_SQUARES:
        var away = dsub(word, centre)
        word = dmul(away, away)
    for i in range(first + 1, stop):  # native data loop (at most a chunk's elements of one group)
        at = Int(order[unsafe_offset=i])
        var v = x[unsafe_offset=at]
        comptime if KIND == MEASURE_SUM:
            word = dadd(word, v)
        elif KIND == MEASURE_MOMENT:
            word = dadd(word, dmul(v, dfrom_int((at // stride) % d)))
        elif KIND == MEASURE_SQUARES:
            var away = dsub(v, centre)
            word = dadd(word, dmul(away, away))
        elif KIND == MEASURE_LEAST:
            if _less(v, word):
                word = v
                place = at
        else:
            if _more(v, word):
                word = v
                place = at
    part[unsafe_offset=2 * c] = word
    part[unsafe_offset=2 * c + 1] = UInt64(place)


@always_inline
def measure_join[KIND: Int](part: NdiU64Ptr, first: Int, stop: Int, held: NdiU64Ptr, g: Int):
    """Group g's words from its chunks first .. stop - 1, in order; without one a sum is 0 and an extreme 0 at no
    position (scipy's 0 for a label that is not there)."""
    var word = D64_ZERO
    var place = ~UInt64(0)
    for c in range(first, stop):  # native data loop (the chunks of one group)
        var v = part[unsafe_offset=2 * c]
        if c == first:
            word = v
            place = part[unsafe_offset=2 * c + 1]
            continue
        comptime if KIND == MEASURE_LEAST:
            if _less(v, word):
                word = v
                place = part[unsafe_offset=2 * c + 1]
        elif KIND == MEASURE_MOST:
            if _more(v, word):
                word = v
                place = part[unsafe_offset=2 * c + 1]
        else:
            word = dadd(word, v)
    held[unsafe_offset=2 * g] = word
    held[unsafe_offset=2 * g + 1] = place


@always_inline
def measure_answer(word: D64, count: Int, total: D64, how: Int) -> D64:
    """A group's word as the function answers it (0 / 0 is NaN, as scipy's)."""
    if how == MEASURE_RAW:
        return dcanon(word)
    if how == MEASURE_OVER_SUM:
        return dcanon(ddiv(word, total))
    var over = ddiv(word, dfrom_int(count))
    return dcanon(dsqrt(over) if how == MEASURE_ROOT else over)


@always_inline
def measure_place(place: UInt64, stride: Int, d: Int) -> Int64:
    """A position on one axis, -1 for a label that is not there."""
    return Int64(-1) if place == ~UInt64(0) else Int64((Int(place) // stride) % d)


@always_inline
def measure_median(x: NdiU64Ptr, order: ImgI32Ptr, first: Int, count: Int) -> D64:
    """The median of a group ordered by value: the mean of its two middle words (one word twice for an odd count); NaN
    when it holds a NaN (ordered last) or no element."""
    if count == 0 or disnan(x[unsafe_offset=Int(order[unsafe_offset=first + count - 1])]):
        return D64_NAN
    var low = x[unsafe_offset=Int(order[unsafe_offset=first + (count - 1) // 2])]
    var high = x[unsafe_offset=Int(order[unsafe_offset=first + count // 2])]
    return dcanon(dmul(dadd(low, high), D64_HALF))


@always_inline
def measure_edge(i: Int, bins: Int, low: D64, high: D64) -> D64:
    """Edge i of `bins` equal bins (NumPy's linspace: low + i step, the last edge `high` itself)."""
    if i == bins:
        return high
    return dadd(low, dmul(dfrom_int(i), ddiv(dsub(high, low), dfrom_int(bins))))


@always_inline
def measure_bin(v: D64, bins: Int, low: D64, high: D64) -> Int:
    """NumPy's histogram bin of v: edges[b] <= v < edges[b + 1], the last bin closed; -1 outside."""
    if disnan(v) or dlt(v, low) or dlt(high, v):
        return -1
    if deq(v, high):
        return bins - 1
    var b = dto_int(ddiv(dmul(dsub(v, low), dfrom_int(bins)), dsub(high, low)))
    b = min(max(b, 0), bins - 1)
    if dlt(v, measure_edge(b, bins, low, high)):  # the quotient rounds to a neighbour at most
        return b - 1
    if b + 1 < bins and dle(measure_edge(b + 1, bins, low, high), v):
        return b + 1
    return b
