# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TRANSPOSES OF WHAT recsys/rank_cells.mojo AND `AlsWhy` ANSWER, the chosen items and neighbours held where they are: one thread a line.

LISTS. The score of a listed item is the product of two rows, so the gradient is that of a pair (recsys/sgd_cells.mojo `PairBack`); a place
without an item (-1) has none. A cosine is the product of two rows over their lengths: with u = x / |x| and G the gradient in u, that in x is
(G - u (u.G)) / |x|, 0 for a row of zeros.

NEIGHBOURS. S[j, n] = sum over a of w[a, j] w[a, near(j, n)]: a weighted number w[a, i] meets the gradients of i's own neighbours and of every line that
has i as one. A score is the sum of r sim over the pairs that made it.

WEIGHTS. w = v / |v|, v = sqrt(x) rarity: as the cosine, times rarity / (2 sqrt(x)). BM25: w = rarity x (K1 + 1) / (K1 L + x), L = 1 - B + B s / mean: x moves
its own number, its line's L by the line's sum s, and every line's L by the mean. The counts in a rarity are held.

A SCORE EXPLAINED. Its parts are aim_j y_j.w with A w = y_i: of H_j the gradient in part j, with A l = sum_j H_j aim_j y_j, the gradient is that of
sum_j H_j aim_j y_j.w in aim and y_j, less l'(dA) w, and l in y_i.

float32 by the pinned operations, every sum in the entries' order; no state."""
from cde.column import CdeCell
from checks.numerics import _nd_nan
from core.pinned_scalar import pk_a, pk_fma, pk_m, pk_q, pk_s, pk_sqrt
from optimize.linalg_body import opt_cholesky, opt_cholesky_solve, opt_copy, opt_dot, opt_sum_sq
from pkpd.bodies import FPtr, IPtr
from recsys.als_cells import als_system
from recsys.rank_cells import WEIGHT_BM25, WEIGHT_COSINE, WEIGHT_TFIDF, _rarity, _weighted
from recsys.words import RI_A, RI_COLS, RI_K, ri, ri_at, ri_from, ri_lines, ri_place
from x_decomp.als_cells import ALS_RAISED, als_aim, als_extra


# ---------------------------------------------------------------- lists


struct PlaceKept(CdeCell):
    """Of place `item` of the lists p: its item at q, 0 where it has none, and its gradient of a at h, 0 there."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var has = p[unsafe_offset=item] >= Int32(0)
        q[unsafe_offset=item] = p[unsafe_offset=item] if has else Int32(0)
        h[unsafe_offset=item] = a[unsafe_offset=item] if has else Float32(0)


struct RowRepeated(CdeCell):
    """q[item] = p[item // k]."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        q[unsafe_offset=item] = p[unsafe_offset=item // k]


struct NoneLast(CdeCell):
    """q[item] = p[item], or k for a -1: a line of its own behind the others."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        q[unsafe_offset=item] = p[unsafe_offset=item] if p[unsafe_offset=item] >= Int32(0) else Int32(k)


struct UnitBack(CdeCell):
    """Row `item` of the gradient in x (b, k numbers a row) at h: u = x / |x| at c, and the gradient in u the sum of rows `item` of a and d, of k + 1
    numbers each."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var way = h.unsafe_offset(item * k)
        var u = c.unsafe_offset(item * k)
        for v in range(k):
            way[unsafe_offset=v] = pk_a(a[unsafe_offset=item * (k + 1) + v], d[unsafe_offset=item * (k + 1) + v])
        var size = pk_sqrt(opt_sum_sq(b.unsafe_offset(item * k), k))
        var along = opt_dot(u, way, k)
        for v in range(k):
            way[unsafe_offset=v] = pk_q(pk_s(way[unsafe_offset=v], pk_m(along, u[unsafe_offset=v])), size) if size > Float32(0) else Float32(0)


# ---------------------------------------------------------------- what neighbours recommend


struct ScoresSpread(CdeCell):
    """Row `item`, k & 0xFFFFFFFF columns, of the gradient in every score at h: p the queries by row (side 1), q their lists of k >> 32 places, a the
    places' gradients."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var cols = k & 0xFFFFFFFF
        var n = k >> 32
        var way = h.unsafe_offset(item * cols)
        for v in range(cols):
            way[unsafe_offset=v] = Float32(0)
        for t in range(ri_from[1](p, item), ri_from[1](p, item + 1)):
            var query = ri_at[1](p, t)
            for place in range(query * n, (query + 1) * n):
                var who = Int(q[unsafe_offset=place])
                if who >= 0:
                    way[unsafe_offset=who] = pk_a(way[unsafe_offset=who], a[unsafe_offset=place])


struct SimilarBack[BY_USER: Bool](CdeCell):
    """The gradient in line `item`'s k similarities at h: a the gradients in the scores (rows x columns), q the neighbours, p the matrix, d its
    values of side 1 (BY_USER: of side 0)."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var cols = ri(p, RI_COLS)
        for n in range(item * k, (item + 1) * k):
            var near = Int(q[unsafe_offset=n])
            var sum = Float32(0)
            if near >= 0:
                comptime if Self.BY_USER:
                    for t in range(ri_from[0](p, near), ri_from[0](p, near + 1)):
                        sum = pk_fma(d[unsafe_offset=t], a[unsafe_offset=item * cols + ri_at[0](p, t)], sum)
                else:
                    for t in range(ri_from[1](p, item), ri_from[1](p, item + 1)):
                        sum = pk_fma(d[unsafe_offset=t], a[unsafe_offset=ri_at[1](p, t) * cols + near], sum)
            h[unsafe_offset=n] = sum


struct RowBack[BY_USER: Bool](CdeCell):
    """The gradient in row `item` of a dense user_items at h, 0 at a 0: a the gradients in the scores, b the similarities, k a line, q the neighbours or
    (BY_USER) the places of the table by the user they name (side 1)."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var cols = ri(p, RI_COLS)
        var way = h.unsafe_offset(item * cols)
        for v in range(cols):
            way[unsafe_offset=v] = Float32(0)
        for t in range(ri_from[0](p, item), ri_from[0](p, item + 1)):
            var j = ri_at[0](p, t)
            var sum = Float32(0)
            comptime if Self.BY_USER:
                for s in range(ri_from[1](q, item), ri_from[1](q, item + 1)):
                    var place = ri_at[1](q, s)
                    sum = pk_fma(b[unsafe_offset=place], a[unsafe_offset=(place // k) * cols + j], sum)
            else:
                for n in range(j * k, (j + 1) * k):
                    var near = Int(q[unsafe_offset=n])
                    if near >= 0:
                        sum = pk_fma(b[unsafe_offset=n], a[unsafe_offset=item * cols + near], sum)
            way[unsafe_offset=j] = sum


# ---------------------------------------------------------------- similarities and weights


@always_inline
def _stored[SIDE: Int](p: IPtr, line: Int, other: Int) -> Int:
    """The entry of side SIDE that line `line` stores `other` at, or -1."""
    var at = ri_place[SIDE](p, line, other)
    return at if at < ri_from[SIDE](p, line + 1) and ri_at[SIDE](p, at) == other else -1


struct ProductsBack[ACROSS: Int](CdeCell):
    """The gradient in the weighted numbers a of line `item` of side ACROSS at h: the similarities are between the lines of the other side; b their
    gradients, k a line, c (whole numbers) the neighbours, q the table's places by the line they name (side 1)."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var near = c.unsafe_bitcast[Int32]()
        for t in range(ri_from[Self.ACROSS](p, item), ri_from[Self.ACROSS](p, item + 1)):
            var line = ri_at[Self.ACROSS](p, t)
            var sum = Float32(0)
            for n in range(line * k, (line + 1) * k):
                var other = Int(near[unsafe_offset=n])
                if other >= 0:
                    var at = _stored[Self.ACROSS](p, item, other)
                    if at >= 0:
                        sum = pk_fma(b[unsafe_offset=n], a[unsafe_offset=at], sum)
            for s in range(ri_from[1](q, line), ri_from[1](q, line + 1)):
                var place = ri_at[1](q, s)
                var at = _stored[Self.ACROSS](p, item, place // k)
                if at >= 0:
                    sum = pk_fma(b[unsafe_offset=place], a[unsafe_offset=at], sum)
            h[unsafe_offset=t] = sum


@always_inline
def _given[OF: Int, GIVEN: Int](p: IPtr, t: Int, line: Int, other: Int) -> Int:
    """Where the gradient of entry t of side OF stands, among those of side GIVEN."""
    return t if OF == GIVEN else _stored[GIVEN](p, other, line)


@always_inline
def _holders[OF: Int](p: IPtr, other: Int) -> Int:
    return ri_from[1 - OF](p, other + 1) - ri_from[1 - OF](p, other)


struct LinePull[OF: Int, GIVEN: Int, KIND: Int](CdeCell):
    """What line `item`'s numbers ask together, a the lines' sizes (`LineSize`), b the gradients in the weighted numbers (side GIVEN's order), c[0] the
    mean, d side OF's values, e K1 and B. At h, of a length: w.(gradient); of BM25: the gradient in the line's L, and at f its part in the mean."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var size = a[unsafe_offset=item]
        var sum = Float32(0)
        var lines = ri_lines[Self.OF](p)
        for t in range(ri_from[Self.OF](p, item), ri_from[Self.OF](p, item + 1)):
            var other = ri_at[Self.OF](p, t)
            var pull = b[unsafe_offset=_given[Self.OF, Self.GIVEN](p, t, item, other)]
            var x = d[unsafe_offset=t]
            var rarity = Float32(1)
            comptime if Self.KIND != WEIGHT_COSINE:
                rarity = _rarity(p, lines, _holders[Self.OF](p, other))
            comptime if Self.KIND == WEIGHT_BM25:
                var k1 = e[unsafe_offset=0]
                var under = pk_a(pk_m(k1, _length(size, c[unsafe_offset=0], e[unsafe_offset=1])), x)
                var slope = pk_q(pk_m(pk_m(x, pk_m(k1, pk_a(k1, Float32(1)))), rarity), pk_m(under, under))
                sum = pk_s(sum, pk_m(slope, pull))
            else:
                var v = _weighted[Self.KIND](x, rarity, Float32(0), Float32(1), Float32(0), Float32(0))
                sum = pk_fma(pk_q(v, size) if size > Float32(0) else Float32(0), pull, sum)
        h[unsafe_offset=item] = sum
        comptime if Self.KIND == WEIGHT_BM25:
            var mean = c[unsafe_offset=0]
            f[unsafe_offset=item] = -pk_q(pk_q(pk_m(pk_m(sum, e[unsafe_offset=1]), pk_q(size, mean)), mean), Float32(lines))


@always_inline
def _length(size: Float32, mean: Float32, b: Float32) -> Float32:
    """BM25's L of a line whose sum is `size`."""
    return pk_a(pk_s(Float32(1), b), pk_m(b, pk_q(size, mean)))


struct NumbersBack[OF: Int, GIVEN: Int, KIND: Int, LENGTH: Bool](CdeCell):
    """The gradients in the numbers of line `item` of side OF at their places of the dense matrix h: a, b, c, d, e as in `LinePull`, f what the lines ask
    (its h), g[0] what the mean asks of every number. Each entry has a place of its own."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var cols = ri(p, RI_COLS)
        var size = a[unsafe_offset=item]
        for t in range(ri_from[Self.OF](p, item), ri_from[Self.OF](p, item + 1)):
            var other = ri_at[Self.OF](p, t)
            var way = b[unsafe_offset=_given[Self.OF, Self.GIVEN](p, t, item, other)]
            var x = d[unsafe_offset=t]
            var rarity = Float32(1)
            comptime if Self.KIND == WEIGHT_TFIDF or Self.KIND == WEIGHT_BM25:
                rarity = _rarity(p, ri_lines[Self.OF](p), _holders[Self.OF](p, other))
            comptime if Self.LENGTH:
                var v = _weighted[Self.KIND](x, rarity, Float32(0), Float32(1), Float32(0), Float32(0))
                way = pk_q(pk_s(way, pk_m(pk_q(v, size), f[unsafe_offset=item])), size) if size > Float32(0) else Float32(0)
            comptime if Self.KIND == WEIGHT_TFIDF:
                way = pk_q(pk_m(way, rarity), pk_m(Float32(2), pk_sqrt(x)))
            elif Self.KIND == WEIGHT_BM25:
                var k1 = e[unsafe_offset=0]
                var mean = c[unsafe_offset=0]
                var held = pk_m(k1, _length(size, mean, e[unsafe_offset=1]))
                var under = pk_a(held, x)
                var slope = pk_q(pk_m(pk_m(pk_a(k1, Float32(1)), held), rarity), pk_m(under, under))
                way = pk_a(pk_fma(pk_q(e[unsafe_offset=1], mean), f[unsafe_offset=item], pk_m(way, slope)), g[unsafe_offset=0])
            h[unsafe_offset=item * cols + other if Self.OF == 0 else other * cols + item] = way


# ---------------------------------------------------------------- a score explained


struct PartPull(CdeCell):
    """h[item]: the gradient in item `item`'s part of the score, that of the whole, a[0], and those of the places of the list that name it: p the
    places by item (side 1), b their gradients."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var sum = a[unsafe_offset=0]
        for t in range(ri_from[1](p, item), ri_from[1](p, item + 1)):
            sum = pk_a(sum, b[unsafe_offset=ri_at[1](p, t)])
        h[unsafe_offset=item] = sum


struct WhySolved(CdeCell):
    """w and l (module note) of the one user at h: a the parts' gradients H, b, c, d, e and p as in `AlsWhy`, g the matrix."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var wide = ri(p, RI_K)
        var w = h
        var l = h.unsafe_offset(wide)
        als_system[ALS_RAISED](0, b, c, d, e, g, l, p)
        for i in range(wide):
            l[unsafe_offset=i] = Float32(0)
        for t in range(ri_from[0](p, 0), ri_from[0](p, 1)):
            var j = ri_at[0](p, t)
            var v = d[unsafe_offset=t]
            var by = pk_m(a[unsafe_offset=j], als_aim[ALS_RAISED](v, als_extra[ALS_RAISED](v, e[unsafe_offset=1])))
            for i in range(wide):
                l[unsafe_offset=i] = pk_fma(by, b[unsafe_offset=j * wide + i], l[unsafe_offset=i])
        opt_copy(w, b.unsafe_offset(ri(p, RI_A) * wide), wide)
        if opt_cholesky(g, wide):
            opt_cholesky_solve(g, wide, w)
            opt_cholesky_solve(g, wide, l)
        else:
            for i in range(2 * wide):
                h[unsafe_offset=i] = _nd_nan()


struct WhyItemsBack(CdeCell):
    """Row `item` of the gradient in the item rows at h: a, b, d, e, p as in `WhySolved`, c its answer."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var wide = ri(p, RI_K)
        var w = c
        var l = c.unsafe_offset(wide)
        var y = b.unsafe_offset(item * wide)
        var along_w = opt_dot(y, w, wide)
        var along_l = opt_dot(y, l, wide)
        # (Y'Y holds every row once; a stored entry adds its weight)
        var of_w = -along_l
        var of_l = -along_w
        for t in range(ri_place[0](p, 0, item), ri_from[0](p, 1)):  # (an entry may be stored twice)
            if ri_at[0](p, t) != item:
                break
            var v = d[unsafe_offset=t]
            var extra = als_extra[ALS_RAISED](v, e[unsafe_offset=1])
            of_w = pk_a(of_w, pk_s(pk_m(a[unsafe_offset=item], als_aim[ALS_RAISED](v, extra)), pk_m(extra, along_l)))
            of_l = pk_s(of_l, pk_m(extra, along_w))
        if item == ri(p, RI_A):
            of_l = pk_a(of_l, Float32(1))
        for i in range(wide):
            h[unsafe_offset=item * wide + i] = pk_fma(of_w, w[unsafe_offset=i], pk_m(of_l, l[unsafe_offset=i]))


struct WhyNumberBack(CdeCell):
    """The gradient in the user's number of item `item` at h, 0 where there is none: as `WhyItemsBack`."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var wide = ri(p, RI_K)
        var at = _stored[0](p, 0, item)
        var way = Float32(0)
        if at >= 0:
            var y = b.unsafe_offset(item * wide)
            var along_w = opt_dot(y, c, wide)
            var both = pk_m(along_w, opt_dot(y, c.unsafe_offset(wide), wide))
            way = pk_s(pk_m(a[unsafe_offset=item], along_w), both) if d[unsafe_offset=at] > Float32(0) else both
            way = pk_m(e[unsafe_offset=1], way)
        h[unsafe_offset=item] = way
