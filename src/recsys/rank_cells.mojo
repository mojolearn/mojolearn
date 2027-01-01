# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT IS DONE WITH SCORES AND LISTS, one thread a line: the N best of a row of scores, the neighbours of an item or a user, the measures of
lists of recommended items, the weighting of an interaction matrix, the draws of its splits, and the small cells of every driver.

THE N BEST: a heap of N pairs in the answer's own row, its root the worst one kept; of two equal scores the lower item is the better. A score
that is no number is never kept; places that stay empty have the item -1 and the score -inf.

NEIGHBOURS: the similarity of two lines is the sum over the lines of the other side that hold both of the product of their two weighted numbers
(weights that make it the cosine are in the numbers already). A thread adds one line's into a row of its own, as long as its side.

float32 by the pinned operations; no state."""
from cde.column import CdeCell
from core.pinned_scalar import pk_a, pk_fma, pk_inf, pk_log, pk_m, pk_q, pk_s, pk_sqrt
from optimize.linalg_body import opt_copy, opt_sum_sq
from pkpd.bodies import FPtr, IPtr
from recsys.draws import DRAW_SPLIT, DRAW_USER, rs_block, rs_share
from recsys.words import RI_COLS, ri, ri_at, ri_from, ri_holds, ri_lines
from x_decomp.cells import rand_cell

# how a matrix' numbers are weighted
comptime WEIGHT_NONE = 0
comptime WEIGHT_COSINE = 1
comptime WEIGHT_TFIDF = 2
comptime WEIGHT_BM25 = 3


# ---------------------------------------------------------------- small cells


struct Filled(CdeCell):
    """h[item] = e[0]."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        h[unsafe_offset=item] = e[unsafe_offset=0]


struct Counted(CdeCell):
    """q[item] = item."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        q[unsafe_offset=item] = Int32(item)


struct Drawn[NORMAL: Bool](CdeCell):
    """First factors, rows of k numbers: e[0] + e[1] times number `item` of stream q[0] of the seed (its two halves of 16 bits at p), uniform in
    [0, 1) or normal. Place f[0] of a row is f[1] and place f[2] is 0 instead (a place below 0: none)."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        if Float32(item % k) == f[unsafe_offset=0] or Float32(item % k) == f[unsafe_offset=2]:
            h[unsafe_offset=item] = f[unsafe_offset=1] if Float32(item % k) == f[unsafe_offset=0] else Float32(0)
            return
        var seed = UInt32(Int(p[unsafe_offset=0])) | (UInt32(Int(p[unsafe_offset=1])) << 16)
        var draw = rand_cell(item, seed, UInt32(Int(q[unsafe_offset=0])), 1 if Self.NORMAL else 0)
        h[unsafe_offset=item] = pk_fma(e[unsafe_offset=1], draw, e[unsafe_offset=0])


struct Outside[LEAST: Int](CdeCell):
    """q[0] = 1 where the whole number p[item] is not in LEAST .. k - 1. Every thread that writes writes the same word."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var v = Int(p[unsafe_offset=item])
        if v < Self.LEAST or v >= k:
            q[unsafe_offset=0] = Int32(1)


struct Marked(CdeCell):
    """h[p[item]] = e[0]. Two threads at one place write the same word."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        h[unsafe_offset=Int(p[unsafe_offset=item])] = e[unsafe_offset=0]


struct RowsTaken(CdeCell):
    """Row `item` of h is row p[item] of a, k numbers."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        opt_copy(h.unsafe_offset(item * k), a.unsafe_offset(Int(p[unsafe_offset=item]) * k), k)


struct RowsUnit(CdeCell):
    """Row `item` of h is a's over its length, k numbers; a row of zeros stays."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var x = a.unsafe_offset(item * k)
        var size = pk_sqrt(opt_sum_sq(x, k))
        for v in range(k):
            h[unsafe_offset=item * k + v] = pk_q(x[unsafe_offset=v], size) if size > Float32(0) else Float32(0)


struct Over(CdeCell):
    """h[item] = a[item] / k."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        h[unsafe_offset=item] = pk_q(a[unsafe_offset=item], Float32(k))


# ---------------------------------------------------------------- the N best


@always_inline
def _better(s: Float32, i: Int, t: Float32, j: Int) -> Bool:
    return s > t or (s == t and i < j)


@always_inline
def _sink(s: FPtr, i: IPtr, root_in: Int, n: Int):
    """The worst of each pair of children moves up until the heap holds from `root_in` down."""
    var root = root_in
    while True:
        var child = 2 * root + 1
        if child >= n:
            return
        if child + 1 < n and _better(s[unsafe_offset=child], Int(i[unsafe_offset=child]), s[unsafe_offset=child + 1],
                                     Int(i[unsafe_offset=child + 1])):
            child += 1
        if not _better(s[unsafe_offset=root], Int(i[unsafe_offset=root]), s[unsafe_offset=child], Int(i[unsafe_offset=child])):
            return
        _swap(s, i, root, child)
        root = child


@always_inline
def _swap(s: FPtr, i: IPtr, one: Int, two: Int):
    var score = s[unsafe_offset=one]
    var who = i[unsafe_offset=one]
    s[unsafe_offset=one] = s[unsafe_offset=two]
    i[unsafe_offset=one] = i[unsafe_offset=two]
    s[unsafe_offset=two] = score
    i[unsafe_offset=two] = who


@always_inline
def best_kept(s: FPtr, i: IPtr, n: Int, score: Float32, who: Int):
    """One more pair shown to the heap of n; a score of -inf is none."""
    if score > -pk_inf() and _better(score, who, s[unsafe_offset=0], Int(i[unsafe_offset=0])):
        s[unsafe_offset=0] = score
        i[unsafe_offset=0] = Int32(who)
        _sink(s, i, 0, n)


@always_inline
def best_begun(s: FPtr, i: IPtr, n: Int):
    """A heap of n empty places."""
    for v in range(n):
        s[unsafe_offset=v] = -pk_inf()
        i[unsafe_offset=v] = Int32(2147483647)


@always_inline
def best_ended(s: FPtr, i: IPtr, n: Int):
    """The heap as a list, the best first."""
    var end = n - 1
    while end > 0:
        _swap(s, i, 0, end)
        _sink(s, i, 0, end)
        end -= 1
    for v in range(n):
        if i[unsafe_offset=v] == Int32(2147483647):
            i[unsafe_offset=v] = Int32(-1)


comptime BEST_LIKED_OUT = 1
comptime BEST_MASKED = 2


struct Best(CdeCell):
    """The k >> 2 best of the columns of query `item`, whose scores are row `slot` of a: scores at h, items at q. With BEST_LIKED_OUT in k the
    columns that row c[item] (a whole number) of the matrix p stores are left out, with BEST_MASKED those whose e is not 0."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var n = k >> 2
        var cols = ri(p, RI_COLS)
        var s = h.unsafe_offset(item * n)
        var i = q.unsafe_offset(item * n)
        var scores = a.unsafe_offset(slot * cols)
        best_begun(s, i, n)
        var at = 0
        var last = 0
        if (k & BEST_LIKED_OUT) != 0:
            var row = Int(c.unsafe_bitcast[Int32]()[unsafe_offset=item])
            at = ri_from[0](p, row)
            last = ri_from[0](p, row + 1)
        for j in range(cols):
            if at < last and ri_at[0](p, at) == j:
                while at < last and ri_at[0](p, at) == j:  # (an entry may be stored twice)
                    at += 1
                continue
            if (k & BEST_MASKED) != 0 and e[unsafe_offset=j] != Float32(0):
                continue
            best_kept(s, i, n, scores[unsafe_offset=j], j)
        best_ended(s, i, n)


# ---------------------------------------------------------------- neighbours


@always_inline
def _rarity(p: IPtr, lines: Int, holders: Int) -> Float32:
    """ln(lines) - ln(1 + holders): how seldom something is, held by `holders` of `lines`."""
    return pk_s(pk_log(Float32(lines)), pk_log(Float32(1 + holders)))


@always_inline
def _weighted[KIND: Int](x: Float32, rarity: Float32, size: Float32, mean: Float32, k1: Float32, b: Float32) -> Float32:
    """A stored number of a line (an item, a user, a document), before a division by the line's length. size: the line's sum."""
    comptime if KIND == WEIGHT_TFIDF:
        return pk_m(pk_sqrt(x), rarity)
    elif KIND == WEIGHT_BM25:
        var length = pk_a(pk_s(Float32(1), b), pk_m(b, pk_q(size, mean)))
        return pk_m(pk_q(pk_m(x, pk_a(k1, Float32(1))), pk_a(pk_m(k1, length), x)), rarity)
    else:
        return x


struct LineSize[SIDE: Int, KIND: Int](CdeCell):
    """What line `item` of side SIDE is weighted by, at h: WEIGHT_BM25 the sum of its numbers, else the length of its weighted row. d the side's
    values."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var sum = Float32(0)
        for t in range(ri_from[Self.SIDE](p, item), ri_from[Self.SIDE](p, item + 1)):
            comptime if Self.KIND == WEIGHT_BM25:
                sum = pk_a(sum, d[unsafe_offset=t])
            else:
                var rarity = Float32(1)
                comptime if Self.KIND == WEIGHT_TFIDF:
                    var other = ri_at[Self.SIDE](p, t)
                    rarity = _rarity(p, ri_lines[Self.SIDE](p), ri_from[1 - Self.SIDE](p, other + 1) - ri_from[1 - Self.SIDE](p, other))
                var v = _weighted[Self.KIND](d[unsafe_offset=t], rarity, Float32(0), Float32(1), Float32(0), Float32(0))
                sum = pk_fma(v, v, sum)
        comptime if Self.KIND == WEIGHT_BM25:
            h[unsafe_offset=item] = sum
        else:
            h[unsafe_offset=item] = pk_sqrt(sum)


struct LineWeights[OF: Int, SIDE: Int, KIND: Int, LENGTH: Bool](CdeCell):
    """The weighted numbers of line `item` of side SIDE at h, the weighting being of the lines of side OF: a their `LineSize`, c[0] the mean of the
    sums, d side SIDE's values, e k1 and b. LENGTH: each over its line's length."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        for t in range(ri_from[Self.SIDE](p, item), ri_from[Self.SIDE](p, item + 1)):
            var other = ri_at[Self.SIDE](p, t)
            var line = item if Self.SIDE == Self.OF else other
            var held = other if Self.SIDE == Self.OF else item
            var size = a[unsafe_offset=line]
            var rarity = Float32(1)
            comptime if Self.KIND == WEIGHT_TFIDF or Self.KIND == WEIGHT_BM25:
                rarity = _rarity(p, ri_lines[Self.OF](p), ri_from[1 - Self.OF](p, held + 1) - ri_from[1 - Self.OF](p, held))
            var v = _weighted[Self.KIND](d[unsafe_offset=t], rarity, size, c[unsafe_offset=0], e[unsafe_offset=0], e[unsafe_offset=1])
            comptime if Self.LENGTH:
                v = pk_q(v, size) if size > Float32(0) else Float32(0)
            h[unsafe_offset=t] = v


struct Neighbours[SIDE: Int](CdeCell):
    """The k most similar lines of line `item` of side SIDE, itself among them: similarities at h, lines at q. a side SIDE's weighted numbers, b the
    other side's, g a row of the side's length a slot. A line with nothing in common is no neighbour."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var lines = ri_lines[Self.SIDE](p)
        var sums = g.unsafe_offset(slot * lines)
        for v in range(lines):
            sums[unsafe_offset=v] = Float32(0)
        for t in range(ri_from[Self.SIDE](p, item), ri_from[Self.SIDE](p, item + 1)):
            var across = ri_at[Self.SIDE](p, t)
            var by = a[unsafe_offset=t]
            for u in range(ri_from[1 - Self.SIDE](p, across), ri_from[1 - Self.SIDE](p, across + 1)):
                var other = ri_at[1 - Self.SIDE](p, u)
                sums[unsafe_offset=other] = pk_fma(by, b[unsafe_offset=u], sums[unsafe_offset=other])
        var s = h.unsafe_offset(item * k)
        var i = q.unsafe_offset(item * k)
        best_begun(s, i, k)
        for v in range(lines):
            if sums[unsafe_offset=v] != Float32(0):
                best_kept(s, i, k, sums[unsafe_offset=v], v)
        best_ended(s, i, k)


struct NeighbourScores[BY_USER: Bool](CdeCell):
    """Every item's score for query `item` at row `slot` of h, of a table q of k neighbours a line with the similarities b; d the matrix' values,
    c[item] (a whole number) the query's row. By items: the sum over the row's items j of its number times the similarity of j and the scored
    item, where that one is among j's neighbours. By users: the sum over the row's neighbours v of their similarity times v's number."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var cols = ri(p, RI_COLS)
        var row = Int(c.unsafe_bitcast[Int32]()[unsafe_offset=item])
        var sums = h.unsafe_offset(slot * cols)
        for v in range(cols):
            sums[unsafe_offset=v] = Float32(0)
        comptime if Self.BY_USER:
            for n in range(row * k, (row + 1) * k):
                var near = Int(q[unsafe_offset=n])
                if near < 0:
                    continue
                var by = b[unsafe_offset=n]
                for t in range(ri_from[0](p, near), ri_from[0](p, near + 1)):
                    var j = ri_at[0](p, t)
                    sums[unsafe_offset=j] = pk_fma(by, d[unsafe_offset=t], sums[unsafe_offset=j])
        else:
            for t in range(ri_from[0](p, row), ri_from[0](p, row + 1)):
                var j = ri_at[0](p, t)
                var by = d[unsafe_offset=t]
                for n in range(j * k, (j + 1) * k):
                    var near = Int(q[unsafe_offset=n])
                    if near >= 0:
                        sums[unsafe_offset=near] = pk_fma(by, b[unsafe_offset=n], sums[unsafe_offset=near])


struct Unscored(CdeCell):
    """A score of 0 at h[item] becomes -inf: nothing speaks for that item, which is then never recommended."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        if h[unsafe_offset=item] == Float32(0):
            h[unsafe_offset=item] = -pk_inf()


# ---------------------------------------------------------------- measures at K

#: the numbers `UserMeasures` leaves for a user
comptime MEASURES = 7


@always_inline
def _discount(place: Int) -> Float32:
    """1 / log2(place + 2) of a 0-based place."""
    return pk_q(Float32(0.6931471805599453), pk_log(Float32(place + 2)))


struct UserMeasures(CdeCell):
    """Of user `item`'s first k & 0xFFFFFFFF recommended items, row `item` of q (k >> 32 a row), and the items its row of the test matrix p stores,
    its liked ones, at h: hits; min(K, liked); the average precision, the sum over the hits of (hits so far) / (place + 1), over min(K, liked); the
    discounted gain over the best one; the share of pairs of a liked and another item that the list has the right way round, the items it does
    not show counted half; the recall, hits / liked; 1. A user without a liked item leaves zeros; an item listed twice counts once."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var most = k & 0xFFFFFFFF
        var made = h.unsafe_offset(item * MEASURES)
        for v in range(MEASURES):
            made[unsafe_offset=v] = Float32(0)
        var liked = ri_from[0](p, item + 1) - ri_from[0](p, item)
        if liked == 0:
            return
        var hits = 0
        var misses = 0
        var precision = Float32(0)
        var gain = Float32(0)
        var best = Float32(0)
        var pairs = Float32(0)
        var list = q.unsafe_offset(item * (k >> 32))
        for place in range(most):
            var discount = _discount(place)
            if place < liked:
                best = pk_a(best, discount)
            var who = Int(list[unsafe_offset=place])
            for before in range(place):  # (an item listed twice counts at its first place alone)
                if list[unsafe_offset=before] == Int32(who):
                    who = -1
                    break
            if who >= 0 and ri_holds[0](p, item, who):
                hits += 1
                precision = pk_a(precision, pk_q(Float32(hits), Float32(place + 1)))
                gain = pk_a(gain, discount)
            elif who >= 0:
                misses += 1
                pairs = pk_a(pairs, Float32(hits))
        var others = ri(p, RI_COLS) - liked
        pairs = pk_fma(pk_m(Float32(hits + liked), Float32(0.5)), Float32(others - misses), pairs)
        made[unsafe_offset=0] = Float32(hits)
        made[unsafe_offset=1] = Float32(min(most, liked))
        made[unsafe_offset=2] = pk_q(precision, Float32(min(most, liked)))
        made[unsafe_offset=3] = pk_q(gain, best)
        made[unsafe_offset=4] = pk_q(pairs, pk_m(Float32(liked), Float32(others))) if others > 0 else Float32(1)
        made[unsafe_offset=5] = pk_q(Float32(hits), Float32(liked))
        made[unsafe_offset=6] = Float32(1)


struct MeasureEnds(CdeCell):
    """The measures over all users, from the sums a of `UserMeasures`: precision, map, ndcg, auc, recall at h[item]; k: which one is the first."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var which = k + item
        var over = a[unsafe_offset=1 if which == 0 else 6]
        var sum = a[unsafe_offset=0 if which == 0 else which + 1]
        h[unsafe_offset=item] = pk_q(sum, over) if over > Float32(0) else Float32(0)


# ---------------------------------------------------------------- splits


struct SplitEntry(CdeCell):
    """h[item] = 1 where entry `item` goes to the test matrix: its number is at least e[0], the share that stays."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var word = rs_block(p, DRAW_SPLIT, item, 0, 0)[0]
        h[unsafe_offset=item] = Float32(0) if rs_share(word) < e[unsafe_offset=0] else Float32(1)


struct SplitUser(CdeCell):
    """User `item`'s k entries that go to the test matrix, those of the smallest shares (of two equal ones the first entry): h[entry] = 1. None of a
    user with k entries or fewer, and none where the user's own share is below e[0], the share of users kept whole. g: a heap of k a slot, each
    entry's number drawn once."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var first = ri_from[0](p, item)
        var last = ri_from[0](p, item + 1)
        for t in range(first, last):
            h[unsafe_offset=t] = Float32(0)
        if last - first <= k or rs_share(rs_block(p, DRAW_USER, 0, item, 0)[0]) < e[unsafe_offset=0]:
            return
        var s = g.unsafe_offset(slot * 2 * k)
        var i = s.unsafe_offset(k).unsafe_bitcast[Int32]()
        best_begun(s, i, k)
        for t in range(first, last):
            best_kept(s, i, k, -rs_share(rs_block(p, DRAW_SPLIT, t, 0, 0)[0]), t)
        for v in range(k):
            h[unsafe_offset=Int(i[unsafe_offset=v])] = Float32(1)


# ---------------------------------------------------------------- a sparse answer


@always_inline
def _goes[MARKED: Bool](mark: Float32) -> Bool:
    return (mark > Float32(0)) == MARKED


struct RowKept[MARKED: Bool](CdeCell):
    """q[item]: how many entries of row `item` go to a part of the matrix p, those whose number in a is (MARKED) or is not above 0; 0 after the last of
    the k rows."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var found = 0
        if item < k:
            for t in range(ri_from[0](p, item), ri_from[0](p, item + 1)):
                if _goes[Self.MARKED](a[unsafe_offset=t]):
                    found += 1
        q[unsafe_offset=item] = Int32(found)


struct RowPart[MARKED: Bool](CdeCell):
    """Row `item`'s entries of such a part: their columns at b (whole numbers) and their numbers of d at h, from q[item], the part's offset, on."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var across = b.unsafe_bitcast[Int32]()
        var at = Int(q[unsafe_offset=item])
        for t in range(ri_from[0](p, item), ri_from[0](p, item + 1)):
            if _goes[Self.MARKED](a[unsafe_offset=t]):
                across[unsafe_offset=at] = Int32(ri_at[0](p, t))
                h[unsafe_offset=at] = d[unsafe_offset=t]
                at += 1


struct IntsFrom(CdeCell):
    """q[item] = p[k + item]."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        q[unsafe_offset=item] = p[unsafe_offset=k + item]


# ---------------------------------------------------------------- whole numbers that lay out a model


struct Cleared(CdeCell):
    """q[item] = 0."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        q[unsafe_offset=item] = Int32(0)


struct Seen(CdeCell):
    """q[p[item]] = 1. Two threads at one place write the same word."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        q[unsafe_offset=Int(p[unsafe_offset=item])] = Int32(1)


struct LastSeen(CdeCell):
    """q[0]: one more than the last of the k places of p that holds a 1."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var found = 0
        for v in range(k):
            if p[unsafe_offset=v] != Int32(0):
                found = v + 1
        q[unsafe_offset=0] = Int32(found)
