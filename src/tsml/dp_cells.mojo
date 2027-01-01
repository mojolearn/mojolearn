# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ALIGNMENT OF TWO SERIES, ONE BODY FOR EVERY DISTANCE THAT WARPS TIME. Of the series x (m times) and y (n times) with the local
costs c(r, k), the recurrence

    D(r, k) = c(r, k) + least(D(r - 1, k), D(r, k - 1), D(r - 1, k - 1)),    D before the first cell 0, outside the band infinite

ends in D(m - 1, n - 1). With the least of the three and c = |x_r - y_k|^2 its root is dynamic time warping. With the soft minimum
-gamma log(sum of exp(-v / gamma)) it is soft-DTW (Cuturi and Blondel 2017). With gamma = 1 and c = s + log(2 - exp(-s)), s the squared
distance over twice sigma's square, exp(-D) is the global alignment kernel (Cuturi 2011), whose recurrence over products underflows
where this one over logarithms does not.

PARALLEL: the cells are cut in tiles of TILE x TILE; the tiles of one anti-diagonal of every pair are one launch, a thread a tile. A
tile needs the row above it, the column left of it and one corner, so a pair keeps one row, one column and a corner a tile diagonal,
written over as the front passes; where the alignment is asked for, every cell is kept too.

THE EXPECTED ALIGNMENT E(r, k) = d D(m - 1, n - 1) / d c(r, k) is the share of the alignments through the cell, and comes backward along
the same tiles: E(r, k) is the sum over the three cells after it of their E times the weight exp(-(D(r, k) - soft) / gamma) their soft
minimum gave this one. With the least in place of the soft minimum it is the best alignment itself, 0 or 1, and one thread a pair walks
it: a chain of at most m + n steps.

WHAT A GRADIENT COSTS. Forward a cell makes its local cost once. Backward a cell of soft-DTW makes the squared distances of the cells after
it again, d subtractions and products each; a cell of the kernel, whose cost is an exponential and a logarithm, makes its own once and
leaves its soft minimum in the matrix for the cells before it. So the kernel's backward pass is one cost and at most three weights a cell,
as its forward pass is one cost, three exponentials and a logarithm, and no third matrix is kept.

A SERIES' LENGTH is the times before its trailing rows of NaN, so series of unequal length share one array.

The same binary64 operations in the same order on the host and on every GPU (core/d64_words.mojo). No launch, no allocation, no state."""
from core.d64_words import (
    D64, D64_INF, D64_ONE, D64_TWO, D64_ZERO, dadd, dceil_int, ddiv, deq, dexp, dfloor, dfrom_int, dgt, disnan, dle, dlog, dlt, dmax, dmin,
    dmul, dneg, dsqrt, dsub, dto_int,
)
from core.step_run import StepInts
from core.step_words import StepInt32s, StepUInt64s
from formats.list_words import OF_NUMBER
from tsml.words import (
    SH_RUN, TF_TIED, TB_GAK, TB_KEEP, TB_SIDE, TB_SOFT, TILE, TK_ALIGNED, TK_ALIGNED_BACK, TK_BACK, TK_BLOCK, TK_CENTER, TK_CHAIN, TK_CLUSTER,
    TK_ENDS, TK_ENVELOPE, TK_GATHER, TK_KEOGH, TK_KEOGH_BACK, TK_KEOGH_SEND, TK_LENGTH, TK_PULL, TK_WALK, TQ_A, TQ_B, TQ_BAND,
    TQ_CORNERS, TQ_D, TQ_E, TQ_GAMMA, TQ_H, TQ_IA, TQ_K, TQ_LA, TQ_LAST, TQ_LB, TQ_M, TQ_NB, TQ_PULLED, TQ_RADIUS, TQ_SA, TQ_SB,
    TQ_SLOPE, TQ_TILES, TQ_V, TQ_WP,
)

#: what a bound of the Itakura band is off by at most: a slope is rounded, its bounds are met
comptime _SLACK = UInt64(0x3E112E0BE826D695)  # 1e-9


struct Pair(ImplicitlyCopyable, Movable):
    """Pair p of a run: where its two series' words stand, their lengths, and the run's extents."""
    var x: Int
    var y: Int
    var m: Int
    var n: Int
    var d: Int
    var sa: Int
    var sb: Int
    var first: Int  # the series of the first set, and of the second
    var second: Int

    @always_inline
    def __init__(out self, i: StepInt32s, s: Int, p: Int):
        self.d = Int(i.load(s + TQ_D))
        self.sa = Int(i.load(s + TQ_SA))
        self.sb = Int(i.load(s + TQ_SB))
        var ia = Int(i.load(s + TQ_IA))
        if ia < 0:
            var nb = Int(i.load(s + TQ_NB))
            self.first = p // nb
            self.second = p - self.first * nb
        else:
            self.first = Int(i.load(ia + p))
            self.second = p
        self.x = Int(i.load(s + TQ_A)) + self.first * self.sa * self.d
        self.y = Int(i.load(s + TQ_B)) + self.second * self.sb * self.d
        self.m = Int(i.load(Int(i.load(s + TQ_LA)) + self.first))
        self.n = Int(i.load(Int(i.load(s + TQ_LB)) + self.second))


@always_inline
def squared_gap(u: StepUInt64s, x: Int, y: Int, d: Int) -> D64:
    """The squared distance of two rows of d numbers."""
    var acc = D64_ZERO
    for k in range(d):  # the coordinates
        var gap = dsub(u.load(x + k), u.load(y + k))
        acc = dadd(acc, dmul(gap, gap))
    return acc


@always_inline
def local_cost[GAK: Bool](u: StepUInt64s, x: Int, y: Int, d: Int, scale: D64) -> D64:
    """c(r, k) of the rows at x and y (module note)."""
    var gap = squared_gap(u, x, y, d)
    comptime if GAK:
        var s = dmul(gap, scale)
        return dadd(s, dlog(dsub(D64_TWO, dexp(dneg(s)))))
    else:
        return gap


@always_inline
def local_slope[GAK: Bool](u: StepUInt64s, x: Int, y: Int, d: Int, scale: D64) -> D64:
    """What c(r, k) moves by with the squared distance, times 2: then c moves with coordinate k of x by this times the gap."""
    comptime if GAK:
        # c' = scale (1 + e / (2 - e)) = 2 scale / (2 - e)
        var e = dexp(dneg(dmul(squared_gap(u, x, y, d), scale)))
        return ddiv(dmul(dmul(D64_TWO, D64_TWO), scale), dsub(D64_TWO, e))
    else:
        return D64_TWO


@always_inline
def soft_least(a: D64, b: D64, c: D64, gamma: D64, over: D64) -> D64:
    """-gamma log(exp(-a / gamma) + exp(-b / gamma) + exp(-c / gamma)), about the least of the three."""
    var least = dmin(dmin(a, b), c)
    if not dlt(least, D64_INF):
        return D64_INF
    var acc = D64_ZERO
    if dlt(a, D64_INF):
        acc = dadd(acc, dexp(dmul(dsub(least, a), over)))
    if dlt(b, D64_INF):
        acc = dadd(acc, dexp(dmul(dsub(least, b), over)))
    if dlt(c, D64_INF):
        acc = dadd(acc, dexp(dmul(dsub(least, c), over)))
    return dsub(least, dmul(gamma, dlog(acc)))


struct Band(ImplicitlyCopyable, Movable):
    """The cells a band leaves: of row r the columns from `first(r)` to `last(r)`. Made once a tile and asked once a row, so a cell
    compares two whole numbers.
    Sakoe-Chiba: along the longer series at most the radius before the shorter one's time and at most the radius and the difference of
    the lengths after it. Itakura: the parallelogram of the slopes between 1 / max_slope and max_slope through both corners."""
    var kind: Int
    var before: Int
    var after: Int
    var across: D64  # the last column and the last row
    var top: D64
    var over_steep: D64  # the columns a row moves the steep side and the flat one
    var over_flat: D64

    @always_inline
    def __init__(out self, i: StepInt32s, u: StepUInt64s, s: Int, m: Int, n: Int):
        self.kind = Int(i.load(s + TQ_BAND))
        self.before = 0
        self.after = n
        self.across = D64_ZERO
        self.top = D64_ZERO
        self.over_steep = D64_ZERO
        self.over_flat = D64_ZERO
        if self.kind == 1:
            var radius = Int(i.load(s + TQ_RADIUS))
            self.before = radius + max(m - n, 0)
            self.after = radius + max(n - m, 0)
        elif self.kind == 2:
            var slopes = Int(i.load(s + TQ_SLOPE))
            var ratio = ddiv(dfrom_int(n), dfrom_int(m))
            self.over_steep = dmul(u.load(slopes + 1), ratio)
            self.over_flat = dmul(u.load(slopes), ratio)
            self.across = dfrom_int(n - 1)
            self.top = dfrom_int(m - 1)

    @always_inline
    def first(self, r: Int) -> Int:
        if self.kind == 0:
            return 0
        if self.kind == 1:
            return r - self.before
        var here = dsub(dfrom_int(r), _SLACK)
        return dceil_int(dmax(dmul(here, self.over_steep), dsub(self.across, dmul(dsub(self.top, here), self.over_flat))))

    @always_inline
    def last(self, r: Int) -> Int:
        if self.kind < 2:
            return r + self.after
        var here = dadd(dfrom_int(r), _SLACK)
        return dto_int(dfloor(dmin(dmul(here, self.over_flat), dsub(self.across, dmul(dsub(self.top, here), self.over_steep)))))


@always_inline
def _block[BITS: Int](t: Int, q: StepInts, i: StepInt32s, u: StepUInt64s):
    """Tile t of a front: a0 the description, a1 the front, a2 its first tile row, a3 its tiles of one pair, a4 the first pair of the
    launch. Pair slot t // a3, whose words are the slot's; the pair a4 later."""
    comptime SOFT = (BITS & TB_SOFT) != 0
    comptime GAK = (BITS & TB_GAK) != 0
    var s = q.a0
    var slot = t // q.a3
    var tile_r = q.a2 + t - slot * q.a3
    var tile_k = q.a1 - tile_r
    var p = Pair(i, s, q.a4 + slot)
    var r0 = tile_r * TILE
    var k0 = tile_k * TILE
    if r0 >= p.m or k0 >= p.n:
        return
    var r1 = min(r0 + TILE, p.m)
    var k1 = min(k0 + TILE, p.n)
    var row = Int(i.load(s + TQ_H)) + slot * p.sb
    var column = Int(i.load(s + TQ_V)) + slot * p.sa
    var corner = Int(i.load(s + TQ_K)) + slot * Int(i.load(s + TQ_CORNERS)) + tile_k - tile_r + Int(i.load(s + TQ_TILES))
    var words = Int(i.load(s + TQ_GAMMA))
    var gamma = u.load(words)
    var over = u.load(words + 1)
    var scale = u.load(words + 2)
    var band = Band(i, u, s, p.m, p.n)
    var cells = Int(i.load(s + TQ_M)) + slot * p.sa * p.sb  # (read where every cell is kept)
    var before = D64_INF  # the cell above and left of the row's first one
    if r0 == 0 and k0 == 0:
        before = D64_ZERO
    elif r0 > 0 and k0 > 0:
        before = u.load(corner)
    var last = D64_INF
    for r in range(r0, r1):  # the tile's rows
        var left = u.load(column + r) if k0 > 0 else D64_INF
        var above_left = before
        before = left
        var low = band.first(r)
        var high = band.last(r)
        for k in range(k0, k1):  # its columns
            var above = u.load(row + k) if r > 0 else D64_INF
            var here = D64_INF
            if k >= low and k <= high:
                var cost = local_cost[GAK](u, p.x + r * p.d, p.y + k * p.d, p.d, scale)
                comptime if SOFT:
                    here = dadd(cost, soft_least(above, left, above_left, gamma, over))
                else:
                    here = dadd(cost, dmin(dmin(above, left), above_left))
            above_left = above
            left = here
            u.store(row + k, here)
            comptime if (BITS & TB_KEEP) != 0:
                u.store(cells + r * p.sb + k, here)
        u.store(column + r, left)
        last = left
    u.store(corner, last)
    if r1 == p.m and k1 == p.n:
        u.store(Int(i.load(s + TQ_LAST)) + slot, last)


@always_inline
def _weight(from_: D64, to: D64, cost: D64, over: D64) -> D64:
    """The share of the cell `to`, whose local cost is `cost`, that came through a cell before it of the value `from_`."""
    if not dlt(from_, D64_INF) or not dlt(to, D64_INF):
        return D64_ZERO
    return dexp(dmul(dsub(dsub(to, cost), from_), over))


@always_inline
def _back[BITS: Int](t: Int, q: StepInts, i: StepInt32s, u: StepUInt64s):
    """Tile t of a front of the expected alignment; the numbers as `_block`'s."""
    comptime GAK = (BITS & TB_GAK) != 0
    var s = q.a0
    var slot = t // q.a3
    var tile_r = q.a2 + t - slot * q.a3
    var tile_k = q.a1 - tile_r
    var p = Pair(i, s, q.a4 + slot)
    var r0 = tile_r * TILE
    var k0 = tile_k * TILE
    var cells = Int(i.load(s + TQ_M)) + slot * p.sa * p.sb
    var shares = Int(i.load(s + TQ_E)) + slot * p.sa * p.sb
    var words = Int(i.load(s + TQ_GAMMA))
    var over = u.load(words + 1)
    var scale = u.load(words + 2)
    for down in range(TILE):  # the tile's rows, the last first
        var r = r0 + TILE - 1 - down
        if r >= p.sa:
            continue
        for back in range(TILE):  # its columns, the last first
            var k = k0 + TILE - 1 - back
            if k >= p.sb:
                continue
            var at = r * p.sb + k
            if r >= p.m or k >= p.n:
                u.store(shares + at, D64_ZERO)
                continue
            var here = u.load(cells + at)
            var acc = D64_ONE if r == p.m - 1 and k == p.n - 1 and dlt(here, D64_INF) else D64_ZERO
            for way in range(3):  # below, right of it, and both
                var r2 = r + (0 if way == 1 else 1)
                var k2 = k + (0 if way == 0 else 1)
                if r2 >= p.m or k2 >= p.n:
                    continue
                var next = r2 * p.sb + k2
                var share = u.load(shares + next)
                if deq(share, D64_ZERO):
                    continue
                var cost = D64_ZERO  # (of the kernel the cell holds its soft minimum by now: below)
                comptime if not GAK:
                    cost = squared_gap(u, p.x + r2 * p.d, p.y + k2 * p.d, p.d)
                acc = dadd(acc, dmul(share, _weight(here, u.load(cells + next), cost, over)))
            u.store(shares + at, acc)
            comptime if GAK:
                # the kernel's cost is an exponential and a logarithm: made once here, for the three cells before this one that ask for
                # it, and taken from the cell, which nothing reads for itself any more (tsml/bend_cells.mojo does, of soft-DTW alone)
                if not deq(acc, D64_ZERO):
                    u.store(cells + at, dsub(here, local_cost[GAK](u, p.x + r * p.d, p.y + k * p.d, p.d, scale)))


@always_inline
def _walk[BITS: Int](t: Int, q: StepInts, i: StepInt32s, u: StepUInt64s):
    """The best alignment of pair a4 + t, from the last cell to the first: 1 in TQ_E (cleared before) at every cell it takes. Of equal
    cells before one the diagonal goes first, then the one above. Bit 1: its steps as pairs of ints at a1, room for a2 of them, the last
    step at the room's end, and how many at a3. Bit 2: where two cells before one of its own are equally good, the flag TF_TIED."""
    var s = q.a0
    var p = Pair(i, s, q.a4 + t)
    var cells = Int(i.load(s + TQ_M)) + t * p.sa * p.sb
    var shares = Int(i.load(s + TQ_E)) + t * p.sa * p.sb
    var r = p.m - 1
    var k = p.n - 1
    var count = 0
    if dlt(u.load(cells + r * p.sb + k), D64_INF):
        while True:  # the alignment's steps, at most m + n - 1
            u.store(shares + r * p.sb + k, D64_ONE)
            comptime if BITS == 1:
                var at = q.a1 + 2 * (q.a2 - 1 - count)
                i.store(at, Int32(r))
                i.store(at + 1, Int32(k))
            count += 1
            if r == 0 and k == 0:
                break
            if r == 0:
                k -= 1
            elif k == 0:
                r -= 1
            else:
                var both = u.load(cells + (r - 1) * p.sb + k - 1)
                var above = u.load(cells + (r - 1) * p.sb + k)
                var left = u.load(cells + r * p.sb + k - 1)
                comptime if BITS == 2:
                    var least = dmin(dmin(both, above), left)
                    if (1 if deq(both, least) else 0) + (1 if deq(above, least) else 0) + (1 if deq(left, least) else 0) > 1:
                        i.raise_to(TF_TIED, Int32(1))
                if dle(both, above) and dle(both, left):
                    r -= 1
                    k -= 1
                elif dle(above, left):
                    r -= 1
                else:
                    k -= 1
    comptime if BITS == 1:
        i.store(q.a3 + t, Int32(count))


@always_inline
def _ended[BITS: Int](last: D64) -> D64:
    comptime if (BITS & TB_GAK) != 0:
        return D64_ZERO if not dlt(last, D64_INF) else dexp(dneg(last))
    elif (BITS & TB_SOFT) != 0:
        return last
    else:
        return last if not dlt(last, D64_INF) else dsqrt(last)


@always_inline
def dp_step[KIND: Int, BITS: Int](t: Int, q: StepInts, i: StepInt32s, u: StepUInt64s):
    """Item t of a step (tsml/words.mojo); each says its numbers."""
    comptime if KIND == TK_LENGTH:  # the set at a0, (.., a1, a2); the lengths to a3
        var x = q.a0 + t * q.a1 * q.a2
        var length = q.a1
        while length > 0:  # the trailing rows that are NaN whole
            var none = True
            for k in range(q.a2):  # the coordinates
                none = none and disnan(u.load(x + (length - 1) * q.a2 + k))
            if not none:
                break
            length -= 1
        var bad = length == 0
        for k in range(length * q.a2):  # the series' numbers
            bad = bad or (u.load(x + k) & D64_INF) == D64_INF
        if bad:
            i.raise_to(OF_NUMBER, Int32(1))
            length = max(length, 1)
        i.store(q.a3 + t, Int32(length))
    elif KIND == TK_BLOCK:
        _block[BITS](t, q, i, u)
    elif KIND == TK_BACK:
        _back[BITS](t, q, i, u)
    elif KIND == TK_WALK:
        _walk[BITS](t, q, i, u)
    elif KIND == TK_ENDS:  # the description at a0, to a1 + t
        u.store(q.a1 + t, _ended[BITS](u.load(Int(i.load(q.a0 + TQ_LAST)) + t)))
    elif KIND == TK_CHAIN:  # the description at a0; the answer's gradient at a1 + t
        # dtw = sqrt(D): g / (2 dtw), and 0 at two equal series, where the root has a corner; exp(-D): -g exp(-D)
        var g = u.load(q.a1 + t)
        var last = u.load(Int(i.load(q.a0 + TQ_LAST)) + t)
        var made = g
        comptime if (BITS & TB_KEEP) != 0:  # the answer is the last cell itself
            pass
        elif (BITS & TB_GAK) != 0:
            made = dneg(dmul(g, _ended[BITS](last)))
        elif (BITS & TB_SOFT) == 0:
            made = D64_ZERO
            if dgt(last, D64_ZERO) and dlt(last, D64_INF):
                made = ddiv(g, dmul(D64_TWO, dsqrt(last)))
        u.store(Int(i.load(q.a0 + TQ_WP)) + t, made)
    elif KIND == TK_PULL:  # time t % a1 of pair slot t // a1, the first of them pair a4; a1 times a series of that side
        comptime GAK = (BITS & TB_GAK) != 0
        comptime SECOND = (BITS & TB_SIDE) != 0
        var s = q.a0
        var slot = t // q.a1
        var own = t - slot * q.a1
        var p = Pair(i, s, q.a4 + slot)
        var to = Int(i.load(s + TQ_PULLED)) + t * p.d
        for k in range(p.d):  # the coordinates
            u.store(to + k, D64_ZERO)
        if own >= (p.n if SECOND else p.m):
            return
        var shares = Int(i.load(s + TQ_E)) + slot * p.sa * p.sb
        var scale = u.load(Int(i.load(s + TQ_GAMMA)) + 2)
        var g = u.load(Int(i.load(s + TQ_WP)) + slot)
        for other in range(p.m if SECOND else p.n):  # the other series' times
            var r = other if SECOND else own
            var c = own if SECOND else other
            var share = u.load(shares + r * p.sb + c)
            if deq(share, D64_ZERO):
                continue
            var x = p.x + r * p.d
            var y = p.y + c * p.d
            var by = dmul(dmul(g, share), local_slope[GAK](u, x, y, p.d, scale))
            for k in range(p.d):  # the coordinates
                var gap = dsub(u.load(y + k), u.load(x + k)) if SECOND else dsub(u.load(x + k), u.load(y + k))
                u.store(to + k, dadd(u.load(to + k), dmul(by, gap)))
    elif KIND == TK_GATHER:  # number t of a set's gradient at a1, a2 numbers a series; the pairs a4 .. a4 + a3 - 1
        comptime SECOND = (BITS & TB_SIDE) != 0
        var s = q.a0
        var series = t // q.a2
        var cell = t - series * q.a2
        var nb = Int(i.load(s + TQ_NB))
        var pulled = Int(i.load(s + TQ_PULLED))
        var acc = u.load(q.a1 + t)
        comptime if SECOND:
            var p = q.a4 + (series - q.a4 % nb + nb) % nb
            while p < q.a4 + q.a3:  # the pairs of this series
                acc = dadd(acc, u.load(pulled + (p - q.a4) * q.a2 + cell))
                p += nb
        else:
            for p in range(max(q.a4, series * nb), min(q.a4 + q.a3, (series + 1) * nb)):  # the pairs of this series
                acc = dadd(acc, u.load(pulled + (p - q.a4) * q.a2 + cell))
        u.store(q.a1 + t, acc)
    elif KIND == TK_ALIGNED:  # time t % SA of pair slot t // SA, the first of them pair a4; the series' weights at a1
        var s = q.a0
        var sa = Int(i.load(s + TQ_SA))
        var slot = t // sa
        var r = t - slot * sa
        var p = Pair(i, s, q.a4 + slot)
        var to = Int(i.load(s + TQ_PULLED)) + t * (p.d + 1)
        for k in range(p.d + 1):  # the coordinates and the mass
            u.store(to + k, D64_ZERO)
        if r >= p.m:
            return
        var w = u.load(q.a1 + p.second)
        var shares = Int(i.load(s + TQ_E)) + (slot * p.sa + r) * p.sb
        for c in range(p.n):  # the second series' times
            var share = dmul(w, u.load(shares + c))
            if deq(share, D64_ZERO):
                continue
            for k in range(p.d):  # the coordinates
                u.store(to + k, dadd(u.load(to + k), dmul(share, u.load(p.y + c * p.d + k))))
            u.store(to + p.d, dadd(u.load(to + p.d), share))
    elif KIND == TK_CLUSTER:  # run t % a2 of number t // a2 of the centers' sums, a center SA (d + 1) numbers; a3 pairs from a4 on; to a1
        var s = q.a0
        var each = Int(i.load(s + TQ_SA)) * (Int(i.load(s + TQ_D)) + 1)
        var number = t // q.a2
        var run = t - number * q.a2
        var center = number // each
        var cell = number - center * each
        var pulled = Int(i.load(s + TQ_PULLED))
        var labels = Int(i.load(s + TQ_IA)) + q.a4
        var acc = D64_ZERO
        for p in range(run * SH_RUN, min((run + 1) * SH_RUN, q.a3)):  # the run's pairs
            if Int(i.load(labels + p)) == center:
                acc = dadd(acc, u.load(pulled + p * each + cell))
        u.store(q.a1 + t, acc)
    elif KIND == TK_CENTER:  # number t of the centers at a1, rows of a2 numbers; the sums at a0, rows of a2 + 1
        var row = t // q.a2
        var mass = u.load(q.a0 + row * (q.a2 + 1) + q.a2)
        if dgt(mass, D64_ZERO):
            u.store(q.a1 + t, ddiv(u.load(q.a0 + row * (q.a2 + 1) + t - row * q.a2), mass))
    elif KIND == TK_ALIGNED_BACK:  # number t of the second set, (.., SB, d), to a1; the centers' gradient over their mass at a2, the
        # weights at a3; pair a4 + (the series) is in the launch's slots
        var s = q.a0
        var d = Int(i.load(s + TQ_D))
        var sb = Int(i.load(s + TQ_SB))
        var slot = t // (sb * d)
        var p = Pair(i, s, q.a4 + slot)
        var c = (t - slot * sb * d) // d
        var k = t % d
        var acc = D64_ZERO
        if c < p.n:
            var shares = Int(i.load(s + TQ_E)) + slot * p.sa * p.sb
            for r in range(p.m):  # the center's times
                acc = dadd(acc, dmul(u.load(shares + r * p.sb + c), u.load(q.a2 + (p.first * p.sa + r) * d + k)))
            acc = dmul(acc, u.load(q.a3 + p.second))
        u.store(q.a1 + q.a4 * sb * d + t, acc)
    elif KIND == TK_ENVELOPE:  # number t of a series of a1 times and a2 coordinates at a0, radius a3; the least to a4, the greatest to a5
        var time = t // q.a2
        var k = t - time * q.a2
        var low = u.load(q.a0 + t)
        var high = low
        for r in range(max(0, time - q.a3), min(q.a1, time + q.a3 + 1)):  # the times within the radius
            low = dmin(low, u.load(q.a0 + r * q.a2 + k))
            high = dmax(high, u.load(q.a0 + r * q.a2 + k))
        u.store(q.a4 + t, low)
        u.store(q.a5 + t, high)
    elif KIND == TK_KEOGH:  # number t of the query at a0, the least at a1, the greatest at a2; to a3
        var x = u.load(q.a0 + t)
        var gap = dmax(dmax(dsub(x, u.load(q.a2 + t)), dsub(u.load(q.a1 + t), x)), D64_ZERO)
        u.store(q.a3 + t, dmul(gap, gap))
    elif KIND == TK_KEOGH_BACK:  # the same, and a4 the word of the gradient over twice the bound; to a3 the query's gradient
        var x = u.load(q.a0 + t)
        var gap = D64_ZERO
        if dgt(x, u.load(q.a2 + t)):
            gap = dsub(x, u.load(q.a2 + t))
        elif dlt(x, u.load(q.a1 + t)):
            gap = dsub(x, u.load(q.a1 + t))
        u.store(q.a3 + t, dmul(dmul(D64_TWO, gap), u.load(q.a4)))
    else:
        comptime assert KIND == TK_KEOGH_SEND  # number t of the candidate at a0 of a1 times and a2 coordinates, radius a3; the query's
        # gradient at a4; to a5. A time of the query pulls the first number of its window that is the window's least or greatest
        var time = t // q.a2
        var k = t - time * q.a2
        var x = u.load(q.a0 + t)
        var falls = dlt(u.load(q.a6), D64_ZERO)
        var acc = D64_ZERO
        for r in range(max(0, time - q.a3), min(q.a1, time + q.a3 + 1)):  # the query's times whose window this one is in
            var g = u.load(q.a4 + r * q.a2 + k)
            if deq(g, D64_ZERO):
                continue
            var above = dgt(g, D64_ZERO) != falls  # (the word a6: the answer's gradient, by its sign) the query is above the greatest
            var first = True
            for c in range(max(0, r - q.a3), min(q.a1, r + q.a3 + 1)):  # its window
                if c == time:
                    continue
                var other = u.load(q.a0 + c * q.a2 + k)
                var beats = dgt(other, x) if above else dlt(other, x)
                if beats or (c < time and deq(other, x)):
                    first = False
                    break
            if first:
                acc = dsub(acc, g)
        u.store(q.a5 + t, acc)
