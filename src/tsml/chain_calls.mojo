# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CALLS OF TIME SERIES CHAINS AND SNIPPETS over tsml/chain_cells.mojo, which states both.

CARE: once per call; the host loops over the doublings of the chains' links (log2 of the windows), the ranges of pieces in flight and the
snippets asked for, and reads a few counts. No state."""
from formats.list_words import OF_NUMBER, OK_LEAST, OK_OUTER
from formats.sparse_make_body import scan_room
from std.math import ceil
from tsml.profile_calls import Form, _given, _ints_copied, _middle, _picked, _windowed, formed
from tsml.request import (
    Answers, Request, TA_INTS, TA_INTS2, TA_X, TF_PART, TF_RANK, TP_COUNT, TP_PART, TP_RANK, TP_RANK_GIVEN, TP_SIZE,
)
from tsml.run import TsRun
from tsml.words import (
    NQ_CELLS, NQ_DOWN, NQ_LEAST, NQ_M, NQ_MEANS, NQ_N, NQ_OVERS, NQ_POWER, NQ_RANK, NQ_S, NQ_SERIES, NQ_U, NQ_W, NQ_WORDS, SH_RUN,
    TK_CH_CHECK, TK_CH_ENDS, TK_CH_JUMP, TK_CH_LENGTH, TK_CH_LINK, TK_CH_WALK, TK_KM_COPY, TK_LB_KEY, TK_SN_AREA, TK_SN_COUNT, TK_SN_CROSS,
    TK_SN_DOWN, TK_SN_JOIN, TK_SN_KTH, TK_SN_OWNER, TK_SN_REGIME, TK_SN_RUNS,
)

#: the 64-bit words the distances of the pieces in flight may take
comptime _ROOM = 1 << 25


# ---------------------------------------------------------------- chains


struct _Neighbours(ImplicitlyCopyable, Movable):
    """The nearest windows after and before each of `count`, looked at."""
    var after: Int
    var before: Int
    var count: Int

    def __init__(out self, mut r: TsRun, q: Request) raises:
        var left = q.array(TA_INTS)
        var right = q.array(TA_INTS2)
        if left.rank() != 1 or right.rank() != 1 or left.count() != right.count() or left.count() < 1:
            raise q.refused("IL and IR are one list each, stump's left_I and right_I, a number for every window")
        self.count = left.count()
        self.before = r.labels(left)
        self.after = r.labels(right)
        r.step[TK_CH_CHECK](self.count, 4 * self.count, self.after, self.before, self.count)
        if r.read_ints(OF_NUMBER, 1)[0] != 0:
            raise q.refused("IL holds a window before each window, or -1, and IR one after it, or -1")


def chain_from(q: Request) raises -> Int:
    """atsc: the chain that goes on from one window."""
    var r = TsRun(1 << 12, 16)
    var near = _Neighbours(r, q)
    var j = q.whole(TP_SIZE)
    if j < 0 or j >= near.count:
        raise q.refused("j is a window, from 0 to " + String(near.count - 1) + ", got " + String(j))
    var steps = r.m.take_ints(near.count)
    var count = r.m.take_ints(1)
    r.step[TK_CH_WALK](1, near.count, near.after, near.before, j, steps, count)
    var answers = Answers(r.lent)
    answers.put_whole(r, String("chain"), [r.read_ints(count, 1)[0]], steps)
    return answers.mint(r)


def chains(q: Request) raises -> Int:
    """allc: every chain, and the longest one, the first of equal ones."""
    var r = TsRun(1 << 12, 1 << 12)
    var near = _Neighbours(r, q)
    var n = near.count
    var first = r.m.take_ints(n)
    var other = r.m.take_ints(n)
    r.step[TK_CH_LINK](n, 4 * n, near.after, near.before, first)
    var steps = 1
    while steps < n:  # driver-loop: over the doublings of the links (log2 of the windows)
        r.step[TK_CH_JUMP](n, 2 * n, first, other)
        swap(first, other)
        steps *= 2
    var key = r.m.take_words(n)
    r.step[TK_LB_KEY](n, n, first, key)
    var order = r.m.order(key, n)
    var heads = r.m.heads(key, order, n)
    var count = heads[1]
    var begins = r.m.take_ints(count + 1)
    r.step[TK_CH_ENDS](n, 2 * n, heads[0], begins)
    var ends: List[Int] = [n]
    _ints_copied(r, r.table(ends), begins + count, 1)
    var lengths = r.m.take_words(count)
    r.step[TK_CH_LENGTH](count, 2 * count, begins, lengths)
    var value = r.m.take_words(1)
    var place = r.m.take_ints(1)
    _picked[True](r, lengths, count, value, 0, value, place)
    var longest = r.m.take_ints(2)
    r.step[TK_CH_LENGTH, 1](1, 4, begins, place, longest)
    var found = r.read_ints(longest, 2)
    var answers = Answers(r.lent)
    answers.put_whole(r, String("S"), [n], order)
    answers.put_whole(r, String("S_offsets"), [count + 1], begins)
    answers.put_whole(r, String("C"), [found[1]], order + found[0])
    return answers.mint(r)


# ---------------------------------------------------------------- snippets


def _share(q: Request, k: Int, name: String) raises -> Float64:
    var share = q.real(k)
    if not (share > 0.0) or not (share <= 1.0):
        raise q.refused(name + " is above 0 and at most 1, got " + String(share))
    return share


def _piece_distances(mut r: TsRun, form: Form, d: List[Int], pieces: Int) raises -> Int:
    """The distance of every piece to every window: (pieces, N), its word. `d`: the description without its rooms."""
    var parts = d[NQ_U]
    var windows = d[NQ_W]
    var wide = d[NQ_N]
    var apart = r.m.take_words(pieces * wide)
    var held = r.mark()
    var most = max(1, min(pieces, _ROOM // ((2 * parts + 1) * windows)))
    var q = d.copy()
    q[NQ_CELLS] = r.m.take_words(most * parts * windows)
    q[NQ_LEAST] = r.m.take_words(most * parts * windows)
    q[NQ_DOWN] = r.m.take_words(most * windows)
    var s = r.table(q)
    var runs = (windows + parts - 1) // parts
    for first in range(0, pieces, most):  # driver-loop: over the ranges of pieces in flight
        var count = min(most, pieces - first)
        var cells = count * parts * windows
        var diagonals = count * (windows + parts - 1)
        formed[TK_SN_CROSS](r, form, diagonals, 2 * diagonals * d[NQ_S] + 12 * cells, s, first)
        r.step[TK_SN_DOWN](count * windows, cells, s)
        r.step[TK_SN_RUNS](count * parts * runs, 4 * cells, s, runs)
        r.step[TK_SN_KTH](count * wide, 4 * count * wide * parts * (d[NQ_RANK] + 1), s, apart + first * wide)
    r.back(held)
    return apart


def snippets(q: Request) raises -> Int:
    var r = TsRun(1 << 12, 1 << 14)
    var series = _given(r, q, TA_X, String("T"))
    r.checked(String(q.who), String("T"))
    var m = q.whole(TP_SIZE)
    if m < 3 or m > series.times:
        raise q.refused("m, the times of a snippet, is from 3 to the series' " + String(series.times) + ", got " + String(m))
    var size = q.whole(TP_PART)
    if size == 0:
        size = Int(ceil(_share(q, TF_PART, String("percentage")) * Float64(m)))
    if size < 3 or size > m:
        raise q.refused("the parts compared have from 3 times to a snippet's " + String(m) + ", got " + String(size)
                        + " (s, or the share percentage of m)")
    var pieces = series.times // m
    var k = q.at_least(TP_COUNT, String("k"), 1)
    if k > pieces:
        raise q.refused("k is at most the " + String(pieces) + " pieces of " + String(m) + " times that T holds, got " + String(k))
    var parts = m - size + 1
    var rank = q.whole(TP_RANK)
    if q.whole(TP_RANK_GIVEN) == 0:
        rank = Int(ceil(_share(q, TF_RANK, String("mpdist_percentage")) * Float64(2 * m)))
    rank = min(rank, 2 * parts - 1)
    var form = Form(r, q)
    var t = _windowed(r, q, series, size, _middle(r, series), String("T"))
    var wide = series.times - m + 1
    var d = List[Int](length=NQ_WORDS, fill=0)
    d[NQ_SERIES] = t.at
    d[NQ_MEANS] = t.means
    d[NQ_OVERS] = t.overs
    d[NQ_M] = m
    d[NQ_S] = size
    d[NQ_U] = parts
    d[NQ_W] = t.windows
    d[NQ_N] = wide
    d[NQ_RANK] = rank
    d[NQ_POWER] = form.at
    var apart = _piece_distances(r, form, d, pieces)
    var present = r.filled(wide, 1.7976931348623157e308)
    var chosen = r.m.take_ints(k)
    var areas = r.m.take_words(k)
    var profiles = r.m.take_words(k * wide)
    var found = r.m.take_words(k * m)
    var runs = (wide + SH_RUN - 1) // SH_RUN
    var held = r.mark()
    for j in range(k):  # driver-loop: over the snippets
        var run_sums = r.m.take_words(pieces * runs)
        r.step[TK_SN_AREA](pieces * runs, 2 * pieces * wide, apart, present, wide, runs, run_sums)
        var sums = r.folded(run_sums, runs, pieces)
        r.step[OK_LEAST](1, pieces, sums, 0, chosen + j, pieces)
        r.step[TK_KM_COPY](1, 1, sums, areas + j, 1, chosen + j)
        r.step[TK_SN_JOIN](wide, 2 * wide, apart, present, wide, chosen + j)
        r.step[TK_KM_COPY](wide, wide, apart, profiles + j * wide, wide, chosen + j)
        r.step[TK_KM_COPY](m, m, series.at, found + j * m, m, chosen + j)
        r.back(held)
    var owners = r.m.take_ints(wide)
    r.step[TK_SN_OWNER](wide, wide * k, profiles, present, wide, k, owners)
    var counts = r.m.take_words(k * runs)
    r.step[TK_SN_COUNT](k * runs, k * wide, owners, wide, runs, counts)
    var total = r.folded(counts, runs, k)
    var over = r.number(1.0 / Float64(wide))
    var shares = r.m.take_words(k)
    r.step[OK_OUTER](k, k, total, over, shares, 1)
    # the stretches of windows of one snippet, by snippet and then by time
    var flags = r.m.take_ints(scan_room(wide))
    r.step[TK_SN_REGIME](wide, wide, owners, flags)
    var stretches = r.m.scan(flags, wide)
    var begins = r.m.take_ints(stretches + 1)
    r.step[TK_CH_ENDS](wide, 2 * wide, flags, begins)
    var ends: List[Int] = [wide]
    _ints_copied(r, r.table(ends), begins + stretches, 1)
    var key = r.m.take_words(stretches)
    r.step[TK_SN_REGIME, 1](stretches, stretches, owners, begins, key)
    var order = r.m.order(key, stretches)
    var rows = r.m.take_ints(3 * stretches)
    r.step[TK_SN_REGIME, 2](stretches, 4 * stretches, owners, begins, order, rows)
    var places = r.read_ints(chosen, k)
    for j in range(k):  # small-loop(the snippets)
        places[j] *= m
    var answers = Answers(r.lent)
    answers.put(r, String("snippets"), [k, m], found)
    answers.put_whole(r, String("snippets_indices"), [k], r.table(places))
    answers.put(r, String("snippets_profiles"), [k, wide], profiles)
    answers.put(r, String("snippets_fractions"), [k], shares)
    answers.put(r, String("snippets_areas"), [k], areas)
    answers.put_whole(r, String("snippets_regimes"), [stretches, 3], rows)
    return answers.mint(r)
