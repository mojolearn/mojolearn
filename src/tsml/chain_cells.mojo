# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STEPS OF TIME SERIES CHAINS AND OF SNIPPETS, what is read from a matrix profile's neighbours and from the distances of pieces.

CHAINS (Zhu, Imamura, Nikovski and Keogh 2017): window j follows window i where j is i's nearest after it and i is j's nearest before it.
So a window has at most one before it and one after it, and the windows fall into chains. Each window finds the first of its chain by
following twice as many links a step; windows sorted by that, in order, are the chains one after another.

SNIPPETS (Imani, Madrid, Ding, Crouter and Keogh 2018): the series is cut in pieces of m times; a piece's distance to a window of m times
is the one at a given rank among the least distances of the parts of S times of each to the other's. The snippets are the pieces, one
after another, that leave the least area under the lesser of the distances so far.

PARALLEL: a piece's parts against all windows are made along the diagonals, as the matrix profile's; the least over the parts of a window
is joined from the least so far of two runs (van Herk 1992), so it costs the same whatever the piece's length. Binary64 words, the same
operations in the same order on the host and on every GPU. No launch, no allocation, no state."""
from core.d64_words import (
    D64_HALF, D64_INF, D64_NEG_INF, D64_TWO, D64_ZERO, dadd, deq, dfrom_int, dle, dlt, dmax, dmin, dmul, dsub,
)
from core.step_run import StepInts
from core.step_words import StepInt32s, StepUInt64s
from formats.list_words import OF_NUMBER
from formats.sparse_make_body import sort_key
from tsml.profile_cells import _EQUAL, _apart, _distance, _product, power_of, powers, raw_of, rooted
from tsml.words import (
    NQ_CELLS, NQ_DOWN, NQ_LEAST, NQ_M, NQ_MEANS, NQ_N, NQ_OVERS, NQ_POWER, NQ_RANK, NQ_S, NQ_SERIES, NQ_U, NQ_W, SH_RUN, TK_CH_CHECK,
    TK_CH_ENDS, TK_CH_JUMP, TK_CH_LENGTH, TK_CH_LINK, TK_CH_WALK, TK_SN_AREA, TK_SN_COUNT, TK_SN_CROSS, TK_SN_DOWN, TK_SN_JOIN, TK_SN_KTH,
    TK_SN_OWNER, TK_SN_REGIME, TK_SN_RUNS,
)


@always_inline
def chain_step[KIND: Int, BITS: Int](t: Int, q: StepInts, i: StepInt32s, u: StepUInt64s):
    """Item t of a step (tsml/words.mojo); each says its numbers."""
    comptime if KIND == TK_CH_CHECK:  # window t of a2: its nearest after it at int a0, before it at int a1; -1 none
        var after = Int(i.load(q.a0 + t))
        var before = Int(i.load(q.a1 + t))
        if (after != -1 and (after <= t or after >= q.a2)) or (before != -1 and (before < 0 or before >= t)):
            i.raise_to(OF_NUMBER, Int32(1))
    elif KIND == TK_CH_LINK:  # the same; to int a2
        var before = Int(i.load(q.a1 + t))
        i.store(q.a2 + t, Int32(before if before >= 0 and Int(i.load(q.a0 + before)) == t else t))
    elif KIND == TK_CH_JUMP:  # of the links at int a0, to int a1
        i.store(q.a1 + t, i.load(q.a0 + Int(i.load(q.a0 + t))))
    elif KIND == TK_CH_ENDS:  # place t of a list cut in parts (the chains, a snippet's stretches): how many parts begin before it at int
        # a0; where the one it begins does, to int a1
        var before = Int(i.load(q.a0 + t))
        if Int(i.load(q.a0 + t + 1)) > before:
            i.store(q.a1 + before, Int32(t))
    elif KIND == TK_CH_LENGTH:  # chain t, begins at int a0: its length to word a1; bit 1: of the chain int a1 names, begin and length to
        # the ints a2 and a2 + 1
        comptime if BITS == 1:
            var chain = q.a0 + Int(i.load(q.a1))
            i.store(q.a2, i.load(chain))
            i.store(q.a2 + 1, i.load(chain + 1) - i.load(chain))
        else:
            u.store(q.a1 + t, dfrom_int(Int(i.load(q.a0 + t + 1)) - Int(i.load(q.a0 + t))))
    elif KIND == TK_CH_WALK:  # from window a2 on, the nearest after at int a0, before at int a1: the chain to int a3, its length to int a4
        var here = q.a2
        var count = 0
        while True:  # the chain's windows, each after the one before
            i.store(q.a3 + count, Int32(here))
            count += 1
            var after = Int(i.load(q.a0 + here))
            if after < 0 or Int(i.load(q.a1 + after)) != here:
                break
            here = after
        i.store(q.a4, Int32(count))
    elif KIND == TK_SN_CROSS:  # diagonal t % (W + U - 1) of piece a1 + t // (W + U - 1); the description at a0
        comptime RAW = raw_of(BITS)
        var s = q.a0
        var parts = Int(i.load(s + NQ_U))
        var windows = Int(i.load(s + NQ_W))
        var size = Int(i.load(s + NQ_S))
        var diagonals = windows + parts - 1
        var slot = t // diagonals
        var e = t - slot * diagonals - (parts - 1)
        var series = Int(i.load(s + NQ_SERIES))
        var first = (q.a1 + slot) * Int(i.load(s + NQ_M))  # the piece's first time
        var to = Int(i.load(s + NQ_CELLS)) + slot * parts * windows
        var begin = max(0, -e)
        var end = min(parts, windows - e)
        var x = series + first
        var y = series + e
        var p = D64_TWO
        var over_p = D64_HALF
        comptime if RAW != 0:
            p = u.load(Int(i.load(s + NQ_POWER)))
            over_p = u.load(Int(i.load(s + NQ_POWER)) + 1)
        var means = Int(i.load(s + NQ_MEANS))
        var overs = Int(i.load(s + NQ_OVERS))
        var times = dfrom_int(size)
        var sum = D64_ZERO
        var most = D64_ZERO
        for r in range(begin, end):  # the piece's parts
            var apart = D64_ZERO
            comptime if RAW == 0:
                if r == begin:
                    sum = _product(u, x + r, y + r, size)
                else:
                    sum = dadd(dsub(sum, dmul(u.load(x + r - 1), u.load(y + r - 1))),
                               dmul(u.load(x + r + size - 1), u.load(y + r + size - 1)))
                apart = _distance(_apart(sum, times, u.load(means + first + r), u.load(overs + first + r), u.load(means + e + r),
                                         u.load(overs + e + r)), size)
            else:
                if r == begin:
                    sum = powers[RAW](u, x + r, y + r, size, p)
                else:
                    sum = dadd(dsub(sum, power_of[RAW](u.load(x + r - 1), u.load(y + r - 1), p)),
                               power_of[RAW](u.load(x + r + size - 1), u.load(y + r + size - 1), p))
                most = dmax(most, sum)
                if dlt(dmul(most, _EQUAL), sum):  # (below the rounding of the greatest sum two parts are equal)
                    apart = rooted[RAW](sum, over_p)
            u.store(to + r * windows + e + r, apart)
    elif KIND == TK_SN_DOWN:  # window t % W of slot t // W
        var parts = Int(i.load(q.a0 + NQ_U))
        var windows = Int(i.load(q.a0 + NQ_W))
        var slot = t // windows
        var at = Int(i.load(q.a0 + NQ_CELLS)) + slot * parts * windows + t - slot * windows
        var least = D64_INF
        for r in range(parts):  # the piece's parts
            least = dmin(least, u.load(at + r * windows))
        u.store(Int(i.load(q.a0 + NQ_DOWN)) + t, least)
    elif KIND == TK_SN_RUNS:  # run t % R of line t // R, a line a slot and a part, R = a1 runs of U windows
        var parts = Int(i.load(q.a0 + NQ_U))
        var windows = Int(i.load(q.a0 + NQ_W))
        var line = t // q.a1
        var at = line * windows + (t - line * q.a1) * parts
        var end = min(at + parts, (line + 1) * windows)
        var cells = Int(i.load(q.a0 + NQ_CELLS))
        var ahead = Int(i.load(q.a0 + NQ_LEAST))
        var least = D64_INF
        for k in range(at, end):  # the run, from its begin
            least = dmin(least, u.load(cells + k))
            u.store(ahead + k, least)
        least = D64_INF
        for back in range(end - at):  # and from its end, in place
            var k = end - 1 - back
            least = dmin(least, u.load(cells + k))
            u.store(cells + k, least)
    elif KIND == TK_SN_KTH:  # window t % N of slot t // N, to word a1 + t: the number at place RANK of the 2 U least distances in order
        var parts = Int(i.load(q.a0 + NQ_U))
        var windows = Int(i.load(q.a0 + NQ_W))
        var wide = Int(i.load(q.a0 + NQ_N))
        var slot = t // wide
        var j = t - slot * wide
        var lines = slot * parts * windows + j
        var back = Int(i.load(q.a0 + NQ_CELLS)) + lines
        var ahead = Int(i.load(q.a0 + NQ_LEAST)) + lines + parts - 1
        var down = Int(i.load(q.a0 + NQ_DOWN)) + slot * windows + j
        var last = D64_NEG_INF
        var last_at = -1
        for _ in range(Int(i.load(q.a0 + NQ_RANK)) + 1):  # the places up to the one asked for
            var best = D64_INF
            var which = -1
            for k in range(2 * parts):  # the piece's parts, then the window's: the least after (last, last_at)
                var x = dmin(u.load(back + k * windows), u.load(ahead + k * windows)) if k < parts else u.load(down + k - parts)
                if dlt(x, last) or (deq(x, last) and k <= last_at):
                    continue
                if which < 0 or dlt(x, best):
                    best = x
                    which = k
            last = best
            last_at = which
        u.store(q.a1 + t, last)
    elif KIND == TK_SN_AREA:  # run t % a3 of piece t // a3: its distances at a0, rows of a2, the present ones at a1; to a4
        var piece = t // q.a3
        var run = t - piece * q.a3
        var acc = D64_ZERO
        for j in range(run * SH_RUN, min((run + 1) * SH_RUN, q.a2)):  # the run's windows
            acc = dadd(acc, dmin(u.load(q.a0 + piece * q.a2 + j), u.load(q.a1 + j)))
        u.store(q.a4 + t, acc)
    elif KIND == TK_SN_JOIN:  # window t: the present distance at a1, and that of the piece int a3 names, rows of a2 at a0
        u.store(q.a1 + t, dmin(u.load(q.a1 + t), u.load(q.a0 + Int(i.load(q.a3)) * q.a2 + t)))
    elif KIND == TK_SN_OWNER:  # window t of a2: the first of the a3 snippets, rows at a0, that is as near as the least at a1; to int a4
        var least = u.load(q.a1 + t)
        var which = 0
        for k in range(q.a3):  # the snippets
            if dle(u.load(q.a0 + k * q.a2 + t), least):
                which = k
                break
        i.store(q.a4 + t, Int32(which))
    elif KIND == TK_SN_COUNT:  # run t % a2 of snippet t // a2: the windows of a1 that int a0 gives it; to word a3
        var snippet = t // q.a2
        var run = t - snippet * q.a2
        var count = 0
        for j in range(run * SH_RUN, min((run + 1) * SH_RUN, q.a1)):  # the run's windows
            if Int(i.load(q.a0 + j)) == snippet:
                count += 1
        u.store(q.a3 + t, dfrom_int(count))
    else:
        comptime assert KIND == TK_SN_REGIME
        comptime if BITS == 0:  # window t begins a stretch, by the owners at int a0: 1 or 0 to int a1
            i.store(q.a1 + t, Int32(1 if t == 0 or i.load(q.a0 + t) != i.load(q.a0 + t - 1) else 0))
        elif BITS == 1:  # stretch t, begins at int a1: the key of its snippet, to word a2
            u.store(q.a2 + t, sort_key(Int(i.load(q.a0 + Int(i.load(q.a1 + t))))))
        else:  # row t: the stretch that int a2 + t names: its snippet, its begin, its end, to int a3, rows of 3
            var own = q.a1 + Int(i.load(q.a2 + t))
            var begin = i.load(own)
            i.store(q.a3 + 3 * t, i.load(q.a0 + Int(begin)))
            i.store(q.a3 + 3 * t + 1, begin)
            i.store(q.a3 + 3 * t + 2, i.load(own + 1))
