# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""KENDALL'S COUNTS BY MERGING (the copulas' fit; lane w1441, 2027-01-01; w1356 17). OWED A/B:
-D MOJOLEARN_MCRISK_FAST_KENDALL_MERGED, default off; nothing was run.

mcrisk/copula.mojo `kt_count_unit` compares row i of a pair of margins (a, b) with every later row: n^2 / 2 sign tests a pair.
Here the rows of a pair are sorted by (a, b), then by b with the exchanges counted (Knight's method, which SciPy's kendalltau
and x_prep/stats_measures.mojo's use on ranks): n log n. Every count is a whole number, so the four words are the default's:

  discordant   the exchanges of the second sort: two rows apart in a stand in a's order, and b says otherwise
  tied in a, tied in b, tied in both   g (g - 1) / 2 over the runs of equal rows
  concordant   the n (n - 1) / 2 pairs less the others

UNITS, one body for the device's threads and the host's tasks: a chunk of KM_BLOCK rows of one pair. A level of the merge sort
finds where its chunk begins by a binary search along the merge path, so its units are independent.

A WORD THAT IS NO NUMBER has no place in a sort, and the default's counts of it depend on the rows' order: the first sort's units
see one, the pair's first word comes home as -1, and the caller goes on to the default's counts.

CARE: entered once a fit a pair of margins; the host's loop is over the levels, log2(n / KM_BLOCK). No state."""
from std.sys import is_defined
from mcrisk.arith import FPtr, LPtr
from mcrisk.copula import KT_WORDS, kt_pair

comptime MCRISK_KENDALL_MERGED = is_defined["MOJOLEARN_MCRISK_FAST_KENDALL_MERGED"]()

#: the rows of a unit: sorted in place by insertion at first, then merged a unit at a time
comptime KM_BLOCK = 64
# the sums a chunk makes, KM_SUMS of them: the discordant pairs, the ties in a, in both, in b
comptime KM_SUMS = 4
comptime KM_TIES_A = 1
comptime KM_TIES_BOTH = 2
comptime KM_TIES_B = 3


@always_inline
def km_chunks(n: Int) -> Int:
    return (n + KM_BLOCK - 1) // KM_BLOCK


@always_inline
def _above[BY_B: Bool](p: FPtr, i: Int, a: Float32, b: Float32) -> Bool:
    """Whether the row (two words) at p[2 i] comes strictly behind the row (a, b) in the sort's order."""
    comptime if BY_B:
        return p[unsafe_offset=2 * i + 1] > b
    else:
        var own = p[unsafe_offset=2 * i]
        return own > a or (own == a and p[unsafe_offset=2 * i + 1] > b)


@always_inline
def _put(dst: FPtr, i: Int, a: Float32, b: Float32):
    dst[unsafe_offset=2 * i] = a
    dst[unsafe_offset=2 * i + 1] = b


@always_inline
def km_load_unit(data: FPtr, n: Int, d: Int, rows: FPtr, unit: Int):
    """Unit = (pair, i): the pair's two words of row i."""
    var pi = unit // n
    var i = unit - pi * n
    var ab = kt_pair(pi, d)
    _put(rows, unit, data[unsafe_offset=i * d + ab[0]], data[unsafe_offset=i * d + ab[1]])


@always_inline
def km_block_unit[BY_B: Bool](src: FPtr, dst: FPtr, n: Int, sums: LPtr, unit: Int):
    """Unit = (pair, chunk): its rows sorted into dst, equal ones in their order. BY_B: sums[unit, 0] = the exchanges; else
    sums[unit, KM_TIES_BOTH] = -1 where a word of the chunk is no number, 0 where all are."""
    var chunks = km_chunks(n)
    var pi = unit // chunks
    var first = (unit - pi * chunks) * KM_BLOCK
    var end = min(n, first + KM_BLOCK)
    var own = src.unsafe_offset(2 * pi * n)
    var into = dst.unsafe_offset(2 * pi * n)
    var moves = 0
    var numbers = True
    for j in range(first, end):  # the chunk's rows
        var a = own[unsafe_offset=2 * j]
        var b = own[unsafe_offset=2 * j + 1]
        numbers = numbers and a == a and b == b
        var i = j
        while i > first and _above[BY_B](into, i - 1, a, b):
            _put(into, i, into[unsafe_offset=2 * i - 2], into[unsafe_offset=2 * i - 1])
            i -= 1
        _put(into, i, a, b)
        moves += j - i
    comptime if BY_B:
        sums[unsafe_offset=KM_SUMS * unit] = Int64(moves)
    else:
        sums[unsafe_offset=KM_SUMS * unit + KM_TIES_BOTH] = Int64(0) if numbers else Int64(-1)


@always_inline
def km_merge_unit[BY_B: Bool](src: FPtr, dst: FPtr, n: Int, w: Int, sums: LPtr, unit: Int):
    """Unit = (pair, chunk) of one level: sorted runs of w rows in src, merged two and two into dst, equal rows the left run's
    first. BY_B: each row of a right run adds the left run's rows that still wait to sums[unit, 0]."""
    var chunks = km_chunks(n)
    var pi = unit // chunks
    var first = (unit - pi * chunks) * KM_BLOCK
    var own = src.unsafe_offset(2 * pi * n)
    var into = dst.unsafe_offset(2 * pi * n)
    var start = (first // (2 * w)) * (2 * w)
    var middle = min(start + w, n)
    var end = min(start + 2 * w, n)
    var before = first - start  # the rows of the two runs that earlier units write
    var lo = max(0, before - (end - middle))
    var hi = min(before, middle - start)
    while lo < hi:  # how many of them are the left run's
        var half = (lo + hi) // 2
        var right = middle + before - 1 - half
        if _above[BY_B](own, start + half, own[unsafe_offset=2 * right], own[unsafe_offset=2 * right + 1]):
            hi = half
        else:
            lo = half + 1
    var left = start + lo
    var right = middle + before - lo
    var moves = 0
    for j in range(first, min(n, first + KM_BLOCK)):  # the chunk's rows
        var takes_right = left >= middle
        if not takes_right and right < end:
            takes_right = _above[BY_B](own, left, own[unsafe_offset=2 * right], own[unsafe_offset=2 * right + 1])
        if takes_right:
            _put(into, j, own[unsafe_offset=2 * right], own[unsafe_offset=2 * right + 1])
            moves += middle - left
            right += 1
        else:
            _put(into, j, own[unsafe_offset=2 * left], own[unsafe_offset=2 * left + 1])
            left += 1
    comptime if BY_B:
        sums[unsafe_offset=KM_SUMS * unit] += Int64(moves)


@always_inline
def _same[WHAT: Int](p: FPtr, i: Int, j: Int) -> Bool:
    comptime if WHAT == KM_TIES_A:
        return p[unsafe_offset=2 * i] == p[unsafe_offset=2 * j]
    elif WHAT == KM_TIES_B:
        return p[unsafe_offset=2 * i + 1] == p[unsafe_offset=2 * j + 1]
    else:
        return p[unsafe_offset=2 * i] == p[unsafe_offset=2 * j] and p[unsafe_offset=2 * i + 1] == p[unsafe_offset=2 * j + 1]


@always_inline
def km_ties_unit[WHAT: Int](rows: FPtr, n: Int, sums: LPtr, unit: Int):
    """Unit = (pair, chunk) of sorted rows: sums[unit, WHAT] = the tied pairs of the runs that begin in the chunk, a run's end by
    a binary search."""
    comptime if WHAT == KM_TIES_BOTH:
        if sums[unsafe_offset=KM_SUMS * unit + WHAT] < 0:  # (`km_block_unit` found a word that is no number)
            return
    var chunks = km_chunks(n)
    var pi = unit // chunks
    var first = (unit - pi * chunks) * KM_BLOCK
    var own = rows.unsafe_offset(2 * pi * n)
    var total = 0
    for i in range(first, min(n, first + KM_BLOCK)):  # the chunk's rows
        if i > 0 and _same[WHAT](own, i - 1, i):
            continue
        var lo = i + 1
        var hi = n
        while lo < hi:
            var half = (lo + hi) // 2
            if _same[WHAT](own, i, half):
                lo = half + 1
            else:
                hi = half
        var run = lo - i
        total += run * (run - 1) // 2
    sums[unsafe_offset=KM_SUMS * unit + WHAT] = Int64(total)


def km_counted(totals: List[Int64]) -> Bool:
    """Whether every pair was counted (the module note's last rule but one). Host, once a fit."""
    for pi in range(len(totals) // KT_WORDS):  # small-loop(the pairs of margins)
        if totals[pi * KT_WORDS] < 0:
            return False
    return True


@always_inline
def km_total_unit(sums: LPtr, n: Int, total: LPtr, pi: Int):
    """Unit = a pair: `kt_total_unit`'s four words, the concordant, discordant, tied-in-a and tied-in-b pairs; the first -1 where a
    word of the pair is no number."""
    var numbers = True
    var chunks = km_chunks(n)
    var against = Int64(0)
    var in_a = Int64(0)
    var in_both = Int64(0)
    var in_b = Int64(0)
    for ch in range(pi * chunks, (pi + 1) * chunks):  # the chunks
        var own = sums.unsafe_offset(KM_SUMS * ch)
        numbers = numbers and own[unsafe_offset=KM_TIES_BOTH] >= 0
        against += own[unsafe_offset=0]
        in_a += own[unsafe_offset=KM_TIES_A]
        in_both += own[unsafe_offset=KM_TIES_BOTH]
        in_b += own[unsafe_offset=KM_TIES_B]
    var dst = total.unsafe_offset(KT_WORDS * pi)
    dst[unsafe_offset=0] = Int64(n) * Int64(n - 1) // 2 - in_a - in_b + in_both - against if numbers else Int64(-1)
    dst[unsafe_offset=1] = against
    dst[unsafe_offset=2] = in_a
    dst[unsafe_offset=3] = in_b
