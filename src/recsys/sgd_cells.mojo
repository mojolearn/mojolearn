# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FACTOR MODELS FITTED BY GRADIENT STEPS, one thread a line: Bayesian personalized ranking (Rendle et al. 2009), logistic matrix
factorization (Johnson 2014), and the biased factors of ratings with SVD++'s implicit part (Koren 2008).

HOW THE STEPS RUN IN PARALLEL, and no two of them ever write one number. A pass is a launch over the users and then one over the items. In a
launch a thread moves its OWN row alone, by the steps of its own entries one after another in their order, and reads the other side's rows,
which stand still; what it reads of its own side (BPR's other item) is the row as it stood before the launch. So there is no conflict to
resolve, and the words do not depend on which thread runs first, on any device.

BPR. A triple is a user u, an item i it has and a drawn item j it does not have; z = x_u.(y_i - y_j) and a step goes up ln s(z) - reg/2 |.|^2, s the
logistic function. Users' launch: for each entry (u, i) one drawn j, and x_u moves. Items' launch: y_i moves, first as the liked item of each of
its entries, with a drawn j; then as the drawn one, against entries (u, l) drawn among all, as many as a uniform draw of one j for every
entry gives each item. j is drawn up to DRAW_TRIES times until the user does not have it; then it is the next item in order that the user
does not have (`_unseen`), and only a user who has them all leaves the triple out.

LOGISTIC. A line's gradient over its entries (the stored number is the entry's weight) and RI_A drawn others that it does not have for each,
then one step of Adagrad.

RATINGS. score = mu + b_u + b_i + y_i.(x_u + s_u), s_u = |N(u)|^(-1/2) sum of z_j over the items u rated. A row of a table is its factors and then its
bias. z_j takes ONE step a pass for all its users, of length lr / (1 + lr S_j), S_j the sum over its users of the sum of |y_i|^2 over their
ratings (and the penalty): all z_j move at once, and S bounds the curvature of the squared error in them together, so the joint step does
not overshoot.

float32 by the pinned operations; no state."""
from cde.column import CdeCell
from checks.numerics import identical_sigmoid
from core.pinned_scalar import pk_a, pk_fma, pk_m, pk_q, pk_s, pk_sqrt
from core.softplus32 import softplus32
from optimize.linalg_body import opt_copy, opt_dot, opt_sum_sq
from pkpd.bodies import FPtr, IPtr
from recsys.draws import (
    DRAW_LIKED, DRAW_NEGATIVE_OF_ITEM, DRAW_NEGATIVE_OF_USER, DRAW_TRIES, DRAW_UNSEEN, DRAW_UNSEEN_AGAIN, rs_below, rs_block,
)
from recsys.words import RI_A, RI_COLS, RI_ENTRIES, RI_FIXED, RI_K, RI_ROWS, ri, ri_absent, ri_at, ri_from, ri_holds, ri_line_of


@always_inline
def _unseen[SIDE: Int](p: IPtr, purpose: Int, number: Int, line: Int, turn: Int, of: Int, verify: Bool) -> Int:
    """One of the other side that line `of` of side SIDE does not store (`verify` False: any): the first of DRAW_TRIES draws that is none of
    its, else the next in order after the last one drawn, round the end once; -1 where the line stores them all."""
    var n = ri(p, RI_ROWS + 1 - SIDE)
    var j = 0
    for block in range(DRAW_TRIES // 4):  # (the second only where the first four were all the line's)
        var words = rs_block(p, purpose, 2 * number + block, line, turn)
        for t in range(4):
            j = rs_below(words[t], n)
            if not verify or not ri_holds[SIDE](p, of, j):
                return j
    var next = ri_absent[SIDE](p, of, j, n)
    return next if next >= 0 else ri_absent[SIDE](p, of, 0, n)


@always_inline
def _apart(x: FPtr, y: FPtr, z: FPtr, n: Int) -> Float32:
    """x.(y - z)."""
    var sum = Float32(0)
    for f in range(n):
        sum = pk_fma(x[unsafe_offset=f], pk_s(y[unsafe_offset=f], z[unsafe_offset=f]), sum)
    return sum


struct BprUsers(CdeCell):
    """User `item`'s row of pass k: a the user rows as they were, b the item rows, d the step and the penalty, h the rows to be."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var wide = ri(p, RI_K)
        var fixed = ri(p, RI_FIXED)
        var rate = d[unsafe_offset=0]
        var reg = d[unsafe_offset=1]
        var x = h.unsafe_offset(item * wide)
        opt_copy(x, a.unsafe_offset(item * wide), wide)
        for t in range(ri_from[0](p, item), ri_from[0](p, item + 1)):
            var drawn = _unseen[0](p, DRAW_NEGATIVE_OF_USER, t, item, k, item, ri(p, RI_A) != 0)
            if drawn < 0:
                continue
            var yi = b.unsafe_offset(ri_at[0](p, t) * wide)
            var yj = b.unsafe_offset(drawn * wide)
            var pull = identical_sigmoid(-_apart(x, yi, yj, wide))
            for v in range(wide):
                if v != fixed:
                    var own = x[unsafe_offset=v]
                    var way = pk_s(pk_m(pull, pk_s(yi[unsafe_offset=v], yj[unsafe_offset=v])), pk_m(reg, own))
                    x[unsafe_offset=v] = pk_fma(rate, way, own)


@always_inline
def _bpr_item_step(y: FPtr, x: FPtr, pull: Float32, rate: Float32, reg: Float32, wide: Int):
    for v in range(wide):
        var own = y[unsafe_offset=v]
        y[unsafe_offset=v] = pk_fma(rate, pk_s(pk_m(pull, x[unsafe_offset=v]), pk_m(reg, own)), own)


struct BprItems(CdeCell):
    """Item `item`'s row of pass k: a the item rows as they were, b the user rows, d, h as above."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var wide = ri(p, RI_K)
        var rate = d[unsafe_offset=0]
        var reg = d[unsafe_offset=1]
        var y = h.unsafe_offset(item * wide)
        opt_copy(y, a.unsafe_offset(item * wide), wide)
        for t in range(ri_from[1](p, item), ri_from[1](p, item + 1)):  # as the liked one
            var user = ri_at[1](p, t)
            var drawn = _unseen[0](p, DRAW_NEGATIVE_OF_ITEM, t, item, k, user, ri(p, RI_A) != 0)
            if drawn < 0:
                continue
            var x = b.unsafe_offset(user * wide)
            _bpr_item_step(y, x, identical_sigmoid(-_apart(x, y, a.unsafe_offset(drawn * wide), wide)), rate, reg, wide)
        # as the drawn one: the entries shared out over the items, the odd ones to others in the next pass
        var entries = ri(p, RI_ENTRIES)
        var items = ri(p, RI_COLS)
        var place = (item + k) % items
        for t in range(((place + 1) * entries) // items - (place * entries) // items):
            var words = rs_block(p, DRAW_LIKED, t, item, k)
            var drawn = rs_below(words[0], entries)
            var user = ri_at[1](p, drawn)
            if ri_holds[0](p, user, item):
                continue
            var x = b.unsafe_offset(user * wide)
            var liked = a.unsafe_offset(ri_line_of[1](p, drawn) * wide)
            _bpr_item_step(y, x, -identical_sigmoid(-_apart(x, liked, y, wide)), rate, reg, wide)


struct LogisticRow[SIDE: Int](CdeCell):
    """Line `item` of side SIDE in pass k: a its side's rows, b the other side's, c the sums of its squared gradients (moved), d the side's
    values, e the step and the penalty, h the rows to be."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var wide = ri(p, RI_K)
        var fixed = ri(p, RI_FIXED + Self.SIDE)
        var own = a.unsafe_offset(item * wide)
        var way = h.unsafe_offset(item * wide)  # the gradient, then the row
        var squares = c.unsafe_offset(item * wide)
        for v in range(wide):
            way[unsafe_offset=v] = -pk_m(e[unsafe_offset=1], own[unsafe_offset=v])
        var first = ri_from[Self.SIDE](p, item)
        var last = ri_from[Self.SIDE](p, item + 1)
        for t in range(first, last):
            var y = b.unsafe_offset(ri_at[Self.SIDE](p, t) * wide)
            var pull = pk_m(d[unsafe_offset=t], identical_sigmoid(-opt_dot(own, y, wide)))
            for v in range(wide):
                way[unsafe_offset=v] = pk_fma(pull, y[unsafe_offset=v], way[unsafe_offset=v])
        var others = ri(p, RI_ROWS + 1 - Self.SIDE)
        var words = SIMD[DType.uint32, 4](0)
        for t in range(min(ri(p, RI_A) * (last - first), others)):
            if t % 4 == 0:
                words = rs_block(p, DRAW_UNSEEN + Self.SIDE * 16, t // 4, item, k)
            var j = rs_below(words[t % 4], others)
            if ri_holds[Self.SIDE](p, item, j):
                j = _unseen[Self.SIDE](p, DRAW_UNSEEN_AGAIN + Self.SIDE * 16, t, item, k, item, True)
                if j < 0:
                    break  # (the line stores every one)
            var y = b.unsafe_offset(j * wide)
            var push = identical_sigmoid(opt_dot(own, y, wide))
            for v in range(wide):
                way[unsafe_offset=v] = pk_s(way[unsafe_offset=v], pk_m(push, y[unsafe_offset=v]))
        for v in range(wide):
            if v == fixed:
                way[unsafe_offset=v] = own[unsafe_offset=v]
                continue
            var slope = way[unsafe_offset=v]
            var sum = pk_fma(slope, slope, squares[unsafe_offset=v])
            squares[unsafe_offset=v] = sum
            way[unsafe_offset=v] = pk_fma(pk_q(e[unsafe_offset=0], pk_sqrt(pk_a(sum, Float32(1e-6)))), slope, own[unsafe_offset=v])


# ---------------------------------------------------------------- ratings


@always_inline
def _rated[SHIFT: Bool](mu: Float32, x: FPtr, y: FPtr, s: FPtr, n: Int) -> Float32:
    """mu + the two biases (place n of the rows) + x.(y + s), or x.y."""
    var sum = pk_a(pk_a(mu, x[unsafe_offset=n]), y[unsafe_offset=n])
    for f in range(n):
        comptime if SHIFT:
            sum = pk_fma(x[unsafe_offset=f], pk_a(y[unsafe_offset=f], s[unsafe_offset=f]), sum)
        else:
            sum = pk_fma(x[unsafe_offset=f], y[unsafe_offset=f], sum)
    return sum


@always_inline
def rated_off[SIDE: Int, PLUS: Bool](r: Float32, mu: Float32, x: FPtr, y: FPtr, s: FPtr, n: Int) -> Float32:
    """The rating r less its score, x the row of side SIDE and y the other's."""
    comptime if SIDE == 0:
        return pk_s(r, _rated[PLUS](mu, y, x, s, n))
    else:
        return pk_s(r, _rated[PLUS](mu, x, y, s, n))


@always_inline
def rated_step[SIDE: Int, PLUS: Bool](off: Float32, x: FPtr, y: FPtr, s: FPtr, e: FPtr, n: Int, biased: Bool):
    """The row x of side SIDE moved by one rating whose error is `off`; e as `RatedRow` has it."""
    if biased:
        x[unsafe_offset=n] = pk_fma(e[unsafe_offset=SIDE], pk_s(off, pk_m(e[unsafe_offset=4 + SIDE], x[unsafe_offset=n])), x[unsafe_offset=n])
    for v in range(n):
        var toward = y[unsafe_offset=v]
        comptime if PLUS and SIDE == 1:
            toward = pk_a(toward, s[unsafe_offset=v])
        var own = x[unsafe_offset=v]
        x[unsafe_offset=v] = pk_fma(e[unsafe_offset=2 + SIDE], pk_s(pk_m(off, toward), pk_m(e[unsafe_offset=6 + SIDE], own)), own)


struct RatedRow[SIDE: Int, PLUS: Bool](CdeCell):
    """Line `item` of side SIDE: a its side's table (its own row moved in place), b the other's, c the users' s (PLUS), d the side's ratings, e
    the steps of the biases of users and items and of their factors, then the four penalties, f[0] mu. RI_A 0: the biases stand still."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var wide = ri(p, RI_K)
        var n = wide - 1
        var biased = ri(p, RI_A) != 0
        var x = a.unsafe_offset(item * wide)
        for t in range(ri_from[Self.SIDE](p, item), ri_from[Self.SIDE](p, item + 1)):
            var other = ri_at[Self.SIDE](p, t)
            var y = b.unsafe_offset(other * wide)
            var s = c.unsafe_offset((item if Self.SIDE == 0 else other) * n) if Self.PLUS else c
            var off = rated_off[Self.SIDE, Self.PLUS](d[unsafe_offset=t], f[unsafe_offset=0], x, y, s, n)
            rated_step[Self.SIDE, Self.PLUS](off, x, y, s, e, n, biased)


@always_inline
def _rooted(count: Int) -> Float32:
    """count^(-1/2); 0 of none."""
    return pk_q(Float32(1), pk_sqrt(Float32(count))) if count > 0 else Float32(0)


struct RatedSums(CdeCell):
    """User `item`'s s = |N|^(-1/2) sum z_j at h; b the z rows, k their numbers."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var s = h.unsafe_offset(item * k)
        for v in range(k):
            s[unsafe_offset=v] = Float32(0)
        var first = ri_from[0](p, item)
        var last = ri_from[0](p, item + 1)
        for t in range(first, last):
            var z = b.unsafe_offset(ri_at[0](p, t) * k)
            for v in range(k):
                s[unsafe_offset=v] = pk_a(s[unsafe_offset=v], z[unsafe_offset=v])
        var by = _rooted(last - first)
        for v in range(k):
            s[unsafe_offset=v] = pk_m(s[unsafe_offset=v], by)


struct RatedPull(CdeCell):
    """What user `item`'s errors ask of its z_j: h holds |N|^(-1/2) sum off y_i, and behind it sum |y_i|^2. a the user table, b the items', c the s,
    d side 0's ratings, f[0] mu."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var wide = ri(p, RI_K)
        var n = wide - 1
        var x = a.unsafe_offset(item * wide)
        var s = c.unsafe_offset(item * n)
        var way = h.unsafe_offset(item * wide)
        for v in range(wide):
            way[unsafe_offset=v] = Float32(0)
        var first = ri_from[0](p, item)
        var last = ri_from[0](p, item + 1)
        for t in range(first, last):
            var y = b.unsafe_offset(ri_at[0](p, t) * wide)
            var off = pk_s(d[unsafe_offset=t], _rated[True](f[unsafe_offset=0], y, x, s, n))
            for v in range(n):
                way[unsafe_offset=v] = pk_fma(off, y[unsafe_offset=v], way[unsafe_offset=v])
            way[unsafe_offset=n] = pk_a(way[unsafe_offset=n], opt_sum_sq(y, n))
        var by = _rooted(last - first)
        for v in range(n):
            way[unsafe_offset=v] = pk_m(way[unsafe_offset=v], by)


struct RatedImplicit(CdeCell):
    """z of item `item` at h, moved from that at a by what its users' rows b (`RatedPull`) ask; e[8], e[9] its step and penalty."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var wide = ri(p, RI_K)
        var n = wide - 1
        var z = a.unsafe_offset(item * n)
        var way = h.unsafe_offset(item * n)  # the sum of what is asked, then the row
        var rate = e[unsafe_offset=8]
        var held = Float32(0)
        var ratings = 0
        for v in range(n):
            way[unsafe_offset=v] = Float32(0)
        for t in range(ri_from[1](p, item), ri_from[1](p, item + 1)):
            var u = ri_at[1](p, t)
            var asked = b.unsafe_offset(u * wide)
            held = pk_a(held, asked[unsafe_offset=n])
            ratings += ri_from[0](p, u + 1) - ri_from[0](p, u)
            for v in range(n):
                way[unsafe_offset=v] = pk_a(way[unsafe_offset=v], asked[unsafe_offset=v])
        var reg = pk_m(e[unsafe_offset=9], Float32(ratings))
        var step = pk_q(rate, pk_fma(rate, pk_a(held, reg), Float32(1)))
        for v in range(n):
            var own = z[unsafe_offset=v]
            way[unsafe_offset=v] = pk_fma(step, pk_s(way[unsafe_offset=v], pk_m(reg, own)), own)


struct TablePart(CdeCell):
    """Number `item` of a part of a table whose rows have k >> 40 numbers: the part's rows have k & 0xFFFFF from place (k >> 20) & 0xFFFFF on."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var some = k & 0xFFFFF
        var line = item // some
        h[unsafe_offset=item] = a[unsafe_offset=line * (k >> 40) + ((k >> 20) & 0xFFFFF) + item - line * some]


struct TableJoin(CdeCell):
    """Number `item` of a table: rows of k numbers of a, each followed by its number of b."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var line = item // (k + 1)
        var place = item - line * (k + 1)
        h[unsafe_offset=item] = b[unsafe_offset=line] if place == k else a[unsafe_offset=line * k + place]


# ---------------------------------------------------------------- pairs and triples the caller names


struct PairScore[SHIFT: Bool](CdeCell):
    """The rating of pair `item`, user p[item] and item q[item]: a the user table, b the items' (k factors and a bias a row), c the s, f[0] mu."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var u = Int(p[unsafe_offset=item])
        var x = a.unsafe_offset(u * (k + 1))
        var y = b.unsafe_offset(Int(q[unsafe_offset=item]) * (k + 1))
        h[unsafe_offset=item] = _rated[Self.SHIFT](f[unsafe_offset=0], y, x, c.unsafe_offset(u * k) if Self.SHIFT else c, k)


struct PairBack[SHIFT: Bool](CdeCell):
    """The gradient in one side's row `item` of the ratings of its pairs, k factors and then the bias at h: p the pairs by that side (side 1 of a
    matrix with a row a pair), q the other side of each pair, a the other's table, c the other's s (SHIFT), d the pairs' gradients."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var way = h.unsafe_offset(item * (k + 1))
        for v in range(k + 1):
            way[unsafe_offset=v] = Float32(0)
        for t in range(ri_from[1](p, item), ri_from[1](p, item + 1)):
            var pair = ri_at[1](p, t)
            var other = Int(q[unsafe_offset=pair])
            var given = d[unsafe_offset=pair]
            for v in range(k):
                var toward = a[unsafe_offset=other * (k + 1) + v]
                comptime if Self.SHIFT:
                    toward = pk_a(toward, c[unsafe_offset=other * k + v])
                way[unsafe_offset=v] = pk_fma(given, toward, way[unsafe_offset=v])
            way[unsafe_offset=k] = pk_a(way[unsafe_offset=k], given)


struct TripleLoss(CdeCell):
    """Triple `item`: user p[item], the liked item q[item], the other one c[item] (whole numbers). a the user rows, b the items', k numbers a row, e
    the penalty and the loss' gradient; h its loss ln(1 + e^-z) + reg/2 (|x|^2 + |y_i|^2 + |y_j|^2), f its s(-z) times that gradient."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var x = a.unsafe_offset(Int(p[unsafe_offset=item]) * k)
        var yi = b.unsafe_offset(Int(q[unsafe_offset=item]) * k)
        var yj = b.unsafe_offset(Int(c.unsafe_bitcast[Int32]()[unsafe_offset=item]) * k)
        var z = _apart(x, yi, yj, k)
        var sizes = pk_a(pk_a(opt_sum_sq(x, k), opt_sum_sq(yi, k)), opt_sum_sq(yj, k))
        h[unsafe_offset=item] = pk_fma(pk_m(Float32(0.5), e[unsafe_offset=0]), sizes, softplus32(-z))
        f[unsafe_offset=item] = pk_m(identical_sigmoid(-z), e[unsafe_offset=1])


struct TripleUsersBack(CdeCell):
    """The gradient in user `item`'s row: p the triples by user (side 1), q the liked items, c the others (whole numbers), a the user rows, b the
    items', d the triples' f of `TripleLoss`, e as there."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var way = h.unsafe_offset(item * k)
        var first = ri_from[1](p, item)
        var last = ri_from[1](p, item + 1)
        var reg = pk_m(pk_m(e[unsafe_offset=0], e[unsafe_offset=1]), Float32(last - first))
        for v in range(k):
            way[unsafe_offset=v] = pk_m(reg, a[unsafe_offset=item * k + v])
        for t in range(first, last):
            var triple = ri_at[1](p, t)
            var yi = b.unsafe_offset(Int(q[unsafe_offset=triple]) * k)
            var yj = b.unsafe_offset(Int(c.unsafe_bitcast[Int32]()[unsafe_offset=triple]) * k)
            var pull = d[unsafe_offset=triple]
            for v in range(k):
                way[unsafe_offset=v] = pk_s(way[unsafe_offset=v], pk_m(pull, pk_s(yi[unsafe_offset=v], yj[unsafe_offset=v])))


struct TripleItemsBack(CdeCell):
    """The gradient in item `item`'s row: p the triples' two items by item, the liked ones of all triples first (RI_A of them), then the others; q
    the triples' users; a the user rows, b the items', d and e as above."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var way = h.unsafe_offset(item * k)
        var triples = ri(p, RI_A)
        var first = ri_from[1](p, item)
        var last = ri_from[1](p, item + 1)
        var reg = pk_m(pk_m(e[unsafe_offset=0], e[unsafe_offset=1]), Float32(last - first))
        for v in range(k):
            way[unsafe_offset=v] = pk_m(reg, b[unsafe_offset=item * k + v])
        for t in range(first, last):
            var place = ri_at[1](p, t)
            var other = place >= triples
            var triple = place - triples if other else place
            var x = a.unsafe_offset(Int(q[unsafe_offset=triple]) * k)
            var pull = d[unsafe_offset=triple] if other else -d[unsafe_offset=triple]
            for v in range(k):
                way[unsafe_offset=v] = pk_fma(pull, x[unsafe_offset=v], way[unsafe_offset=v])
