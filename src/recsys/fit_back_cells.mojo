# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""FITS TAKEN BACKWARD THROUGH THEIR STEPS, one thread a line or a number: each cell is the transpose of one launch of recsys/sgd_cells.mojo or
recsys/fm_cells.mojo, whose own bodies make the forward's numbers again.

RATINGS. A launch moves the rows x of a side by their ratings one after another, off = r - (mu + b_x + b_y + x.y), b_x += l_b (off - r_b b_x), x += l (off y - r x).
With X the gradient in the row after a rating, o = l (y.X) + l_b X_b is that in off; the row before has X (1 - l r) - o y and X_b (1 - l_b r_b) - o, the other side's
row l off X - o x and -o, the rating o, mu -o. SVD++'s s stands beside one of the two: what y gets, or x gives, s gets too. The thread of a row writes what
the other side gets beside its own entries; a launch over the other side's lines then adds it up (`PullsFolded`), so no two threads write one number.

THE JOINT STEP of z_j = z + step (W - reg z), W the sum of what its users ask, step = l / (1 + l (held + reg)): with Z the gradient after it, W gets
step Z, z gets Z (1 - step reg), and held gets -step^2 Z.(W - reg z).

MACHINES. A step is Adam's: p' = p - eta m' / (sqrt(v') / rt + eps), m' = beta1 m + c1 g, v' = beta2 v + c2 g^2, g = the slope + decay p. Backward through it
to G, that in g; G.g is then a number whose gradient in the parameters, the rows and the targets is what remains. With D_r the score's derivative along
G and w l' the slope of row r, G.g = sum_r w l'_r D_r + .., whose gradient in a parameter is sum_r (w l''_r D_r ds_r + w l'_r dD_r): two slopes of the same form
(`_fm_slope`), of V under the sums T of V, and of G under the sums of G.

float32 by the pinned operations; no state."""
from cde.column import CdeCell
from core.pinned_scalar import pk_a, pk_abs, pk_fma, pk_m, pk_q, pk_s, pk_sqrt
from optimize.linalg_body import opt_copy, opt_dot, opt_sum_sq
from pkpd.bodies import FPtr, IPtr
from recsys.fm_cells import (
    FE_BETA1, FE_BETA2, FE_C1, FE_C2, FE_EPS, FE_REG_V, FE_REG_W, FE_STEPS, FM_LOGISTIC, _field, _fm_slope, fm_sums_words,
)
from recsys.sgd_cells import _rooted, rated_off, rated_step
from recsys.words import RI_A, RI_B, RI_COLS, RI_K, RI_ROWS, ri, ri_at, ri_from, ri_place


# ---------------------------------------------------------------- ratings

#: where mu stands among the steps and penalties
comptime AT_MU = 10


@always_inline
def block_words(wide: Int) -> Int:
    """The numbers an entry has: the row before its step, what the other side's row gets, and the gradient in the rating."""
    return 2 * wide + 1


struct RatedRowBack[SIDE: Int, PLUS: Bool](CdeCell):
    """`RatedRow` transposed: a the side's table before the launch, b the other side's, c the users' s, d the side's ratings, e as there with mu at
    AT_MU, g the entries' blocks (the rating's gradient is added to), h the gradient in the side's table, after the launch and then before it; f
    (SIDE 0 of SVD++) what the launch adds to the gradient in s."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var wide = ri(p, RI_K)
        var n = wide - 1
        var size = block_words(wide)
        var biased = ri(p, RI_A) != 0
        var mu = e[unsafe_offset=AT_MU]
        var first = ri_from[Self.SIDE](p, item)
        var last = ri_from[Self.SIDE](p, item + 1)
        for t in range(first, last):  # the rows before each step, made again
            var x = g.unsafe_offset(t * size)
            if t == first:
                opt_copy(x, a.unsafe_offset(item * wide), wide)
            if t + 1 < last:
                var other = ri_at[Self.SIDE](p, t)
                var y = b.unsafe_offset(other * wide)
                var s = c.unsafe_offset((item if Self.SIDE == 0 else other) * n) if Self.PLUS else c
                var next = x.unsafe_offset(size)
                opt_copy(next, x, wide)
                rated_step[Self.SIDE, Self.PLUS](rated_off[Self.SIDE, Self.PLUS](d[unsafe_offset=t], mu, x, y, s, n), next, y, s, e, n, biased)
        var bar = h.unsafe_offset(item * wide)
        var rate_b = e[unsafe_offset=Self.SIDE] if biased else Float32(0)
        var rate = e[unsafe_offset=2 + Self.SIDE]
        var keep_b = pk_s(Float32(1), pk_m(rate_b, e[unsafe_offset=4 + Self.SIDE]))
        var keep = pk_s(Float32(1), pk_m(rate, e[unsafe_offset=6 + Self.SIDE]))
        for back in range(last - first):
            var t = last - 1 - back
            var x = g.unsafe_offset(t * size)
            var pulls = x.unsafe_offset(wide)
            var other = ri_at[Self.SIDE](p, t)
            var y = b.unsafe_offset(other * wide)
            var s = c.unsafe_offset((item if Self.SIDE == 0 else other) * n) if Self.PLUS else c
            var off = rated_off[Self.SIDE, Self.PLUS](d[unsafe_offset=t], mu, x, y, s, n)
            var along = Float32(0)
            for v in range(n):
                along = pk_fma(_beside[Self.PLUS and Self.SIDE == 1](y, s, v), bar[unsafe_offset=v], along)
            var of_off = pk_fma(rate, along, pk_m(rate_b, bar[unsafe_offset=n]))
            for v in range(n):
                var own = bar[unsafe_offset=v]
                pulls[unsafe_offset=v] = pk_s(pk_m(pk_m(rate, off), own), pk_m(of_off, _beside[Self.PLUS and Self.SIDE == 0](x, s, v)))
                bar[unsafe_offset=v] = pk_s(pk_m(own, keep), pk_m(of_off, _beside[Self.PLUS and Self.SIDE == 1](y, s, v)))
                comptime if Self.PLUS and Self.SIDE == 0:
                    f[unsafe_offset=item * n + v] = pk_s(f[unsafe_offset=item * n + v], pk_m(of_off, y[unsafe_offset=v]))
            pulls[unsafe_offset=n] = -of_off
            bar[unsafe_offset=n] = pk_s(pk_m(bar[unsafe_offset=n], keep_b), of_off)
            pulls[unsafe_offset=wide] = pk_a(pulls[unsafe_offset=wide], of_off)


@always_inline
def _beside[SHIFT: Bool](x: FPtr, s: FPtr, v: Int) -> Float32:
    comptime if SHIFT:
        return pk_a(x[unsafe_offset=v], s[unsafe_offset=v])
    else:
        return x[unsafe_offset=v]


struct PullsFolded[SIDE: Int](CdeCell):
    """Row `item` of side 1 - SIDE at h: the sum of what the entries of side SIDE, whose blocks are g, give it."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var wide = ri(p, RI_K)
        var way = h.unsafe_offset(item * wide)
        for v in range(wide):
            way[unsafe_offset=v] = Float32(0)
        for t in range(ri_from[1 - Self.SIDE](p, item), ri_from[1 - Self.SIDE](p, item + 1)):
            var pulls = g.unsafe_offset(ri_place[Self.SIDE](p, ri_at[1 - Self.SIDE](p, t), item) * block_words(wide) + wide)
            for v in range(wide):
                way[unsafe_offset=v] = pk_a(way[unsafe_offset=v], pulls[unsafe_offset=v])


struct Added(CdeCell):
    """h[item] += a[item]."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        h[unsafe_offset=item] = pk_a(h[unsafe_offset=item], a[unsafe_offset=item])


struct AddedPart(CdeCell):
    """h, rows of k numbers, plus the first k of a's rows of k + 1."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        h[unsafe_offset=item] = pk_a(h[unsafe_offset=item], a[unsafe_offset=item + item // k])


struct SumsBack(CdeCell):
    """`RatedSums` transposed: h, item `item`'s row of k numbers, plus what its users' s (their gradients a) ask of its z."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        for t in range(ri_from[1](p, item), ri_from[1](p, item + 1)):
            var u = ri_at[1](p, t)
            var by = _rooted(ri_from[0](p, u + 1) - ri_from[0](p, u))
            for v in range(k):
                h[unsafe_offset=item * k + v] = pk_fma(by, a[unsafe_offset=u * k + v], h[unsafe_offset=item * k + v])


struct ImplicitBack(CdeCell):
    """`RatedImplicit` transposed: a the z before it, b what the users ask, c the gradient in the z after it, e as there; h that in the z before, g that
    in the sum of what is asked and, behind it, in the sum of the squares."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var wide = ri(p, RI_K)
        var n = wide - 1
        var of_asked = g.unsafe_offset(item * wide)  # the sum of what is asked first
        var held = Float32(0)
        var ratings = 0
        for v in range(n):
            of_asked[unsafe_offset=v] = Float32(0)
        for t in range(ri_from[1](p, item), ri_from[1](p, item + 1)):
            var u = ri_at[1](p, t)
            held = pk_a(held, b[unsafe_offset=u * wide + n])
            ratings += ri_from[0](p, u + 1) - ri_from[0](p, u)
            for v in range(n):
                of_asked[unsafe_offset=v] = pk_a(of_asked[unsafe_offset=v], b[unsafe_offset=u * wide + v])
        var rate = e[unsafe_offset=8]
        var reg = pk_m(e[unsafe_offset=9], Float32(ratings))
        var step = pk_q(rate, pk_fma(rate, pk_a(held, reg), Float32(1)))
        var keep = pk_s(Float32(1), pk_m(step, reg))
        var along = Float32(0)
        for v in range(n):
            var after = c[unsafe_offset=item * n + v]
            along = pk_fma(after, pk_s(of_asked[unsafe_offset=v], pk_m(reg, a[unsafe_offset=item * n + v])), along)
            of_asked[unsafe_offset=v] = pk_m(step, after)
            h[unsafe_offset=item * n + v] = pk_m(after, keep)
        of_asked[unsafe_offset=n] = -pk_m(pk_m(step, step), along)


struct PullBack(CdeCell):
    """`RatedPull` transposed: a the user table, b the items', c the s, d side 0's ratings, e as in `RatedRowBack`, f the gradients `ImplicitBack` leaves for
    the items; g side 0's blocks, h what user `item`'s row gets, and its s: the factors' part."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var wide = ri(p, RI_K)
        var n = wide - 1
        var x = a.unsafe_offset(item * wide)
        var s = c.unsafe_offset(item * n)
        var way = h.unsafe_offset(item * wide)
        var first = ri_from[0](p, item)
        var last = ri_from[0](p, item + 1)
        for v in range(wide):  # what the user's items got, one sum; then the answer
            way[unsafe_offset=v] = Float32(0)
        for t in range(first, last):
            for v in range(wide):
                way[unsafe_offset=v] = pk_a(way[unsafe_offset=v], f[unsafe_offset=ri_at[0](p, t) * wide + v])
        var by = _rooted(last - first)
        var twice = pk_m(Float32(2), way[unsafe_offset=n])
        for t in range(first, last):
            var y = b.unsafe_offset(ri_at[0](p, t) * wide)
            var pulls = g.unsafe_offset(t * block_words(wide) + wide)
            var off = rated_off[0, True](d[unsafe_offset=t], e[unsafe_offset=AT_MU], x, y, s, n)
            var of_off = pk_m(by, opt_dot(y, way, n))
            for v in range(n):
                var asked = pk_fma(pk_m(by, off), way[unsafe_offset=v], pk_m(twice, y[unsafe_offset=v]))
                pulls[unsafe_offset=v] = pk_s(asked, pk_m(of_off, pk_a(x[unsafe_offset=v], s[unsafe_offset=v])))
            pulls[unsafe_offset=n] = -of_off
            pulls[unsafe_offset=wide] = pk_a(pulls[unsafe_offset=wide], of_off)
        for v in range(wide):
            way[unsafe_offset=v] = Float32(0)
        for t in range(first, last):  # (-of_off of every rating times its y and the 1 of the bias)
            var y = b.unsafe_offset(ri_at[0](p, t) * wide)
            var of_off = g[unsafe_offset=t * block_words(wide) + wide + n]
            for v in range(n):
                way[unsafe_offset=v] = pk_fma(of_off, y[unsafe_offset=v], way[unsafe_offset=v])
            way[unsafe_offset=n] = pk_a(way[unsafe_offset=n], of_off)


struct RatingsBack(CdeCell):
    """The gradient in row `item` of the ratings at h, a number for each entry of side 0: what the blocks a of side 0 and b of side 1 hold."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var size = block_words(ri(p, RI_K))
        for t in range(ri_from[0](p, item), ri_from[0](p, item + 1)):
            var other = ri_place[1](p, ri_at[0](p, t), item)
            h[unsafe_offset=t] = pk_a(a[unsafe_offset=(t + 1) * size - 1], b[unsafe_offset=(other + 1) * size - 1])


struct RatingsLaid(CdeCell):
    """Row `item` of a dense matrix at h from the entries' numbers a, each plus c[0], the gradient in the mean, less b[0], the sum of a, over the
    entries where the mean is taken (RI_A); 0 where nothing is stored."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var cols = ri(p, RI_COLS)
        var every = pk_q(pk_s(c[unsafe_offset=0], b[unsafe_offset=0]), Float32(k)) if ri(p, RI_A) != 0 else Float32(0)
        for v in range(cols):
            h[unsafe_offset=item * cols + v] = Float32(0)
        for t in range(ri_from[0](p, item), ri_from[0](p, item + 1)):
            h[unsafe_offset=item * cols + ri_at[0](p, t)] = pk_a(a[unsafe_offset=t], every)


# ---------------------------------------------------------------- machines


struct AdamBack[FIELDED: Bool](CdeCell):
    """Step k's Adam transposed at parameter `item`: a the parameters before it, b, c, d, e, f, p, q as in `FmStep`, g five runs of a number a parameter, m and v before
    the step and the gradients in the parameters, m and v after it; h four: the gradient in the slope, and those in the parameters (through
    the step alone), m and v before it."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var total = fm_total(p)
        var rows = ri(p, RI_ROWS)
        var batch = ri(p, RI_B)
        var lo = (k % ((rows + batch - 1) // batch)) * batch
        var own = a[unsafe_offset=item]
        var slope = c[unsafe_offset=0]
        var decay = Float32(0)
        if item > 0:
            slope = _fm_slope[Self.FIELDED](item, lo, min(rows, lo + batch), own, d, b, f, p, q)
            decay = e[unsafe_offset=FE_REG_W] if item <= ri(p, RI_COLS) else e[unsafe_offset=FE_REG_V]
        slope = pk_fma(decay, own, slope)
        var m = pk_fma(e[unsafe_offset=FE_BETA1], g[unsafe_offset=item], pk_m(e[unsafe_offset=FE_C1], slope))
        var v = pk_fma(e[unsafe_offset=FE_BETA2], g[unsafe_offset=total + item], pk_m(e[unsafe_offset=FE_C2], pk_m(slope, slope)))
        var rt = e[unsafe_offset=FE_STEPS + 2 * k]
        var eta = e[unsafe_offset=FE_STEPS + 2 * k + 1]
        var root = pk_sqrt(v)
        var over = pk_q(Float32(1), pk_a(pk_q(root, rt), e[unsafe_offset=FE_EPS]))
        var after = g[unsafe_offset=2 * total + item]
        var of_m = pk_s(g[unsafe_offset=3 * total + item], pk_m(pk_m(eta, over), after))
        var of_v = g[unsafe_offset=4 * total + item]
        if root > Float32(0):  # (a slope that was always 0 leaves the root without a derivative: none is taken)
            of_v = pk_fma(pk_m(pk_m(eta, m), pk_m(over, over)), pk_q(after, pk_m(Float32(2), pk_m(root, rt))), of_v)
        var of_slope = pk_fma(e[unsafe_offset=FE_C1], of_m, pk_m(pk_m(pk_m(Float32(2), e[unsafe_offset=FE_C2]), slope), of_v))
        h[unsafe_offset=item] = of_slope
        h[unsafe_offset=total + item] = pk_fma(decay, of_slope, after)
        h[unsafe_offset=2 * total + item] = pk_m(e[unsafe_offset=FE_BETA1], of_m)
        h[unsafe_offset=3 * total + item] = pk_m(e[unsafe_offset=FE_BETA2], of_v)


@always_inline
def fm_total(p: IPtr) -> Int:
    """The parameters of a machine."""
    var cols = ri(p, RI_COLS)
    return 1 + cols + cols * ri(p, RI_A) * ri(p, RI_K)


struct FmAlong[FIELDED: Bool, MAKES: Int](CdeCell):
    """Row `item`'s derivative D along the direction c (numbers like the parameters a): b the T of V, g that of c's V, left there, both by slot; f the
    slopes w l', e[0] the weight w; h[slot] = w l'' D."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var rank = ri(p, RI_K)
        var fields = ri(p, RI_A)
        var wide = fields * rank
        var behind = 1 + ri(p, RI_COLS)
        var size = fm_sums_words(rank, fields)
        var t = b.unsafe_offset(slot * size)
        var along = g.unsafe_offset(slot * size)
        for s in range(size):
            along[unsafe_offset=s] = Float32(0)
        var sum = c[unsafe_offset=0]
        var own = Float32(0)
        for x in range(ri_from[0](p, item), ri_from[0](p, item + 1)):
            var j = ri_at[0](p, x)
            var by = d[unsafe_offset=x]
            var field = _field[Self.FIELDED](q, j)
            var uj = c.unsafe_offset(behind + j * wide)
            sum = pk_fma(by, c[unsafe_offset=1 + j], sum)
            for s in range(wide):
                along[unsafe_offset=field * wide + s] = pk_fma(by, uj[unsafe_offset=s], along[unsafe_offset=field * wide + s])
            own = pk_fma(pk_m(by, by), opt_dot(uj.unsafe_offset(field * rank), a.unsafe_offset(behind + j * wide + field * rank), rank), own)
        var pairs = Float32(0)
        for x in range(fields):
            for y in range(fields):
                for s in range(rank):
                    pairs = pk_fma(t[unsafe_offset=x * wide + y * rank + s], along[unsafe_offset=y * wide + x * rank + s], pairs)
        var way = pk_a(sum, pk_s(pairs, own))
        var weight = e[unsafe_offset=0]
        comptime if Self.MAKES == FM_LOGISTIC:
            var share = pk_q(pk_abs(f[unsafe_offset=slot]), weight)  # s(-margin)
            h[unsafe_offset=slot] = pk_m(pk_m(weight, pk_m(share, pk_s(Float32(1), share))), way)
        else:
            h[unsafe_offset=slot] = pk_m(weight, way)


struct FmTwice[FIELDED: Bool](CdeCell):
    """h[item], the gradient in parameter `item`, plus that of the slopes' product with c: a the parameters, b and g the two T of `FmAlong`, d side 1's values, f the batch's
    w l' and, RI_B behind, its w l'' D, whose sum is e[0]; k the step."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        if item == 0:
            h[unsafe_offset=0] = pk_a(h[unsafe_offset=0], e[unsafe_offset=0])
            return
        var rows = ri(p, RI_ROWS)
        var batch = ri(p, RI_B)
        var lo = (k % ((rows + batch - 1) // batch)) * batch
        var hi = min(rows, lo + batch)
        var way = _fm_slope[Self.FIELDED](item, lo, hi, a[unsafe_offset=item], d, b, f.unsafe_offset(batch), p, q)
        if item > ri(p, RI_COLS):  # (w and w0 enter the scores alone)
            way = pk_a(way, _fm_slope[Self.FIELDED](item, lo, hi, c[unsafe_offset=item], d, g, f, p, q))
        h[unsafe_offset=item] = pk_a(h[unsafe_offset=item], way)


struct FmRowTwice[FIELDED: Bool](CdeCell):
    """Row `item` of a dense X at h, plus the same product's gradient there: a, b, c, f, g as in `FmTwice`, d side 0's values."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var rank = ri(p, RI_K)
        var fields = ri(p, RI_A)
        var wide = fields * rank
        var cols = ri(p, RI_COLS)
        var size = fm_sums_words(rank, fields)
        var t = b.unsafe_offset(slot * size)
        var along = g.unsafe_offset(slot * size)
        var of_score = f[unsafe_offset=ri(p, RI_B) + slot]
        var of_way = f[unsafe_offset=slot]
        var at = ri_from[0](p, item)
        var last = ri_from[0](p, item + 1)
        for j in range(cols):
            var vj = a.unsafe_offset(1 + cols + j * wide)
            var uj = c.unsafe_offset(1 + cols + j * wide)
            var field = _field[Self.FIELDED](q, j)
            var score = a[unsafe_offset=1 + j]
            var way = c[unsafe_offset=1 + j]
            for x in range(fields):
                for s in range(rank):
                    var from_t = x * wide + field * rank + s
                    score = pk_fma(vj[unsafe_offset=x * rank + s], t[unsafe_offset=from_t], score)
                    way = pk_fma(vj[unsafe_offset=x * rank + s], along[unsafe_offset=from_t], way)
                    way = pk_fma(uj[unsafe_offset=x * rank + s], t[unsafe_offset=from_t], way)
            if at < last and ri_at[0](p, at) == j:  # (the number itself; a 0 is not stored)
                var by = d[unsafe_offset=at]
                var v_own = vj.unsafe_offset(field * rank)
                score = pk_s(score, pk_m(by, opt_sum_sq(v_own, rank)))
                way = pk_s(way, pk_m(pk_m(Float32(2), by), opt_dot(v_own, uj.unsafe_offset(field * rank), rank)))
                at += 1
            h[unsafe_offset=item * cols + j] = pk_a(h[unsafe_offset=item * cols + j], pk_fma(of_score, score, pk_m(of_way, way)))


struct TargetsBack(CdeCell):
    """h[item] less a[slot]: a target stands against its score."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        h[unsafe_offset=item] = pk_s(h[unsafe_offset=item], a[unsafe_offset=slot])
