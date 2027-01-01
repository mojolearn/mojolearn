# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A POPULATION'S MEMBERS, a unit each: the first ones, the value of the caller's program at one, and a new one made of two (the integers of a
launch: moo/words.mojo).

THE DRAWS are the library's Philox streams (randstreams/stream.mojo), a function of the seed, the generation, the member (or the pair) and the
number's place, so a population is the same on every column: of a pair's stream words 0 to 3 pick the parents, 4 and 5 say whether they cross and whether they come of the
neighbourhood, and block 2 + j is variable j's (does it cross, the spread, do the two change places); of a member's stream block j is variable j's (does it
change, by how much).

SIMULATED BINARY CROSSOVER within bounds (K. Deb and R. Agrawal, 1995; the bounded form of Deb's own program): for the numbers y1 < y2 of the
parents the children are (y1 + y2 -+ b (y2 - y1)) / 2, b drawn on each side so that no child passes its bound:
    a = 2 - (1 + 2 (y1 - low) / (y2 - y1))^-(eta + 1),   b = (u a)^(1 / (eta + 1)) for u <= 1 / a, else (1 / (2 - u a))^(1 / (eta + 1)).
POLYNOMIAL MUTATION (the same authors, 1996): the number y moves by d (high - low), with x the share of the range to the nearer side's bound
    d = (2 u + (1 - 2 u) (1 - x)^(eta + 1))^(1 / (eta + 1)) - 1 for u <= 1/2, and its mirror image above.
Both members of a pair are made of the same draws, each by its own unit. No allocation, no state. `own`: the unit's own words."""
from core.d64_words import D64, D64_HALF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, dfma, dfrom_int, dgt, dlt, dmax, dmin, dmul, dneg, dpow, dsub
from optimize.quad_words import QuadArgs
from optimize.word_column import WordP
from randstreams.stream import RandStream, rs_block, rs_stream_words, rs_u32_at, rs_word
from usermodel.eval import um_forward, um_header, um_load_inputs, um_ref
from usermodel.words import UH_D, UH_OUT, UH_OUTN
from moo.words import (
    MA_MOEAD, MA_NSGA2, MG_ETA_CROSS, MG_ETA_MUTATE, MG_NEAR, MG_PROB_CROSS, MG_PROB_MUTATE, MG_PROB_NEAR, MG_SEED, MS_BROKEN, MS_LEN, MS_RANK,
    MS_WORTH, MT_CROSS, MT_DRAW, MT_MUTATE, MT_SEED,
)

comptime _TWO_POW_M32 = UInt64(0x3DF0000000000000)
comptime _NO_DISTANCE = UInt64(0x3D06849B86A12B9B)  # 1e-14: parents this near in a variable do not cross in it


@always_inline
def moo_stream(seed: UInt64, high: UInt32, generation: Int, low: Int) -> RandStream:
    return rs_stream_words(UInt32(seed & 0xFFFFFFFF), UInt32(seed >> 32), UInt32(low), high + UInt32(generation))


@always_inline
def moo_share(word: UInt32) -> D64:
    """The middle of a word's cell of (0, 1)."""
    return dmul(dadd(dfrom_int(Int(word)), D64_HALF), _TWO_POW_M32)


@always_inline
def _below(word: UInt32, count: Int) -> Int:
    """A whole number of [0, count)."""
    return Int((UInt64(word) * UInt64(count)) >> 32)


@always_inline
def _clipped(x: D64, low: D64, high: D64) -> D64:
    return dmin(dmax(x, low), high)


@always_inline
def moo_seed(u: Int, a: QuadArgs, w: WordP):
    """MC_SEED. Variable u % D of the first member u // D: the caller's, within the bounds, or a uniform draw between them."""
    var d = a.i1
    var i = u // d
    var j = u - i * d
    var low = w[unsafe_offset=a.i2 + j]
    var high = w[unsafe_offset=a.i2 + d + j]
    var x: D64
    if i < a.i4:
        x = w[unsafe_offset=a.i3 + u]
    else:
        x = dfma(moo_share(rs_u32_at(moo_stream(UInt64(a.i5), MT_SEED, 0, i), UInt64(j))), dsub(high, low), low)
    w[unsafe_offset=a.i0 + u] = _clipped(x, low, high)


@always_inline
def moo_draw(i: Int, a: QuadArgs, w: WordP):
    """MC_DRAW. Number i of a stream of the generation's: an order of chance."""
    w[unsafe_offset=a.i0 + i] = UInt64(rs_u32_at(moo_stream(UInt64(a.i1), MT_DRAW, a.i2, a.i3), UInt64(i)))


@always_inline
def moo_side(u: Int, a: QuadArgs, w: WordP):
    """MC_SIDE. Number u of i3 units of D numbers, for a program that is run over all of them at once: each of its inputs has the units behind one
    another. i4: of each variable the first one of its input, then the input's numbers. A unit past the i1 rows repeats the last one."""
    var b = u // a.i2
    var j = u - b * a.i2
    var first = Int(w[unsafe_offset=a.i4 + 2 * j])
    var size = Int(w[unsafe_offset=a.i4 + 2 * j + 1])
    w[unsafe_offset=a.i5 + first * a.i3 + b * size + j - first] = w[unsafe_offset=a.i0 + min(b, a.i1 - 1) * a.i2 + j]


@always_inline
def moo_eval(t: Int, a: QuadArgs, plans: WordP, w: WordP, own: WordP):
    """MC_EVAL. The program's numbers at member i2 + t, in float64."""
    var i = a.i2 + t
    um_load_inputs[DType.uint64](plans, own, w.unsafe_offset(a.i0 + i * um_header[DType.uint64](plans, UH_D)))
    um_forward[DType.uint64](plans, own)
    var values = um_ref[DType.uint64](plans, own, um_header[DType.uint64](plans, UH_OUT))
    var m = um_header[DType.uint64](plans, UH_OUTN)
    for e in range(m):  # the program's values
        w[unsafe_offset=a.i1 + i * m + e] = values[unsafe_offset=e]


# ---------------------------------------------------------------- a new member


@always_inline
def _contest[KIND: Int](s: WordP, i: Int, j: Int) -> Int:
    """The better of two members: it breaks the constraints by less; then, but for NSGA-III, the lower rank, then the larger worth. Else the first
    drawn."""
    var mine = s.unsafe_offset(i * MS_LEN)
    var theirs = s.unsafe_offset(j * MS_LEN)
    if dlt(mine[unsafe_offset=MS_BROKEN], theirs[unsafe_offset=MS_BROKEN]):
        return i
    if dgt(mine[unsafe_offset=MS_BROKEN], theirs[unsafe_offset=MS_BROKEN]):
        return j
    comptime if KIND == MA_NSGA2:
        if mine[unsafe_offset=MS_RANK] != theirs[unsafe_offset=MS_RANK]:
            return i if mine[unsafe_offset=MS_RANK] < theirs[unsafe_offset=MS_RANK] else j
        if dgt(theirs[unsafe_offset=MS_WORTH], mine[unsafe_offset=MS_WORTH]):
            return j
    return i


@always_inline
def _spread(u: D64, gap: D64, apart: D64, eta: D64) -> D64:
    """b: `gap` the distance from the parents to the bound on that side, `apart` the one between them."""
    var power = dadd(eta, D64_ONE)
    var beta = dadd(D64_ONE, ddiv(dmul(D64_TWO, gap), apart))
    var ua = dmul(u, dsub(D64_TWO, dpow(beta, dneg(power))))
    return dpow(ddiv(D64_ONE, dsub(D64_TWO, ua)) if dgt(ua, D64_ONE) else ua, ddiv(D64_ONE, power))


@always_inline
def moo_crossed(x: D64, other: D64, low: D64, high: D64, u: D64, eta: D64, turned: Bool) -> D64:
    """A variable of the child on x's side; `turned`: of the one on the other side."""
    var apart = dabs(dsub(x, other))
    if not dgt(apart, _NO_DISTANCE):
        return x
    var least = dmin(x, other)
    var most = dmax(x, other)
    var below = dlt(x, other) != turned
    var b = _spread(u, dsub(least, low) if below else dsub(high, most), apart, eta)
    var reach = dmul(b, apart)
    return _clipped(dmul(D64_HALF, dsub(dadd(least, most), reach) if below else dadd(dadd(least, most), reach)), low, high)


@always_inline
def moo_mutated(x: D64, low: D64, high: D64, u: D64, eta: D64) -> D64:
    """A variable moved by polynomial mutation."""
    var width = dsub(high, low)
    if not dgt(width, D64_ZERO):
        return x
    var power = dadd(eta, D64_ONE)
    var down = not dgt(u, D64_HALF)
    var half = dmul(D64_TWO, u if down else dsub(D64_ONE, u))  # (2 u, or its mirror image)
    var rest = dsub(D64_ONE, ddiv(dsub(x, low) if down else dsub(high, x), width))
    var moved = dsub(dpow(dfma(dsub(D64_ONE, half), dpow(rest, power), half), ddiv(D64_ONE, power)), D64_ONE)
    return _clipped(dfma(moved if down else dneg(moved), width, x), low, high)


@always_inline
def moo_vary[KIND: Int](t: Int, a: QuadArgs, w: WordP):
    """MC_VARY. New member t. MOEA/D: that of the direction whose turn it is at place t, of two members of its neighbourhood or, now and then, of
    all. The others: a pair of new ones of two parents, each the winner of a contest of two."""
    var n = a.i5
    var d = a.i6
    var g = w.unsafe_offset(a.i4)
    var seed = g[unsafe_offset=MG_SEED]
    var who = t  # (the draws are the direction's or the member's own, whatever turn or place it has)
    comptime if KIND == MA_MOEAD:
        who = Int(w[unsafe_offset=a.i2 + t])
    var pair = who if KIND == MA_MOEAD else t // 2
    var draws = moo_stream(seed, MT_CROSS, a.i7, pair)
    var four = rs_block(draws, UInt64(0))
    var also = rs_block(draws, UInt64(1))
    var mine: Int
    var other: Int
    comptime if KIND == MA_MOEAD:
        var near = Int(g[unsafe_offset=MG_NEAR])
        var close = dlt(moo_share(rs_word(also, 1)), g[unsafe_offset=MG_PROB_NEAR])
        var count = near if close else n
        mine = _below(rs_word(four, 0), count)
        other = _below(rs_word(four, 1), count - 1)
        other += 1 if other >= mine else 0
        if close:
            mine = Int(w[unsafe_offset=a.i8 + who * near + mine])
            other = Int(w[unsafe_offset=a.i8 + who * near + other])
    else:
        var s = w.unsafe_offset(a.i2)
        mine = _contest[KIND](s, _below(rs_word(four, 0), n), _below(rs_word(four, 1), n))
        other = _contest[KIND](s, _below(rs_word(four, 2), n), _below(rs_word(four, 3), n))
        if other == mine:  # (a member does not cross with itself)
            other = mine + 1 if mine + 1 < n else 0
        if t & 1 == 1:
            var held = mine
            mine = other
            other = held
    var crosses = dlt(moo_share(rs_word(also, 0)), g[unsafe_offset=MG_PROB_CROSS])
    var changes = moo_stream(seed, MT_MUTATE, a.i7, who)
    for j in range(d):  # the variables
        var x = w[unsafe_offset=a.i0 + mine * d + j]
        var low = w[unsafe_offset=a.i3 + j]
        var high = w[unsafe_offset=a.i3 + d + j]
        if crosses:
            var drawn = rs_block(draws, UInt64(2 + j))
            if dlt(moo_share(rs_word(drawn, 0)), D64_HALF):
                x = moo_crossed(x, w[unsafe_offset=a.i0 + other * d + j], low, high, moo_share(rs_word(drawn, 1)), g[unsafe_offset=MG_ETA_CROSS],
                                rs_word(drawn, 2) & 1 == 1)
        var moves = rs_block(changes, UInt64(j))
        if dlt(moo_share(rs_word(moves, 0)), g[unsafe_offset=MG_PROB_MUTATE]):
            x = moo_mutated(x, low, high, moo_share(rs_word(moves, 1)), g[unsafe_offset=MG_ETA_MUTATE])
        w[unsafe_offset=a.i1 + t * d + j] = x
