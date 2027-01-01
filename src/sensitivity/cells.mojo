# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE UNIT OF EACH STEP OF THE SAMPLES AND OF THE INDICES THAT ARE SUMS, over float64 words (sensitivity/words.mojo lists the steps
and their numbers `p`; sensitivity/cells_order.mojo has the steps of the methods that sort, sensitivity/cells_pull.mojo those of
analyze.delta's gradient, sensitivity/cells_hdmr.mojo and cells_hdmr_points.mojo analyze.hdmr's, sensitivity/cells_identify.mojo and cells_profile.mojo
those of the identifiability of a model's parameters, sensitivity/cells_design.mojo and cells_gain.mojo those of the design of experiments). `sens_cell[CELL, KIND]` is called alike by the host's loop and by
the kernel (core/cell_call.mojo), so every column makes the same words. A unit reads the numbers p and up to three arrays, and writes its
own places of up to two.

THE DRAWS. Replicate r of a bootstrap takes at its place k point `draw_row_index(key, r, k, n)` (core/resample_index_map.mojo, the
library's one resampling stream); every sum of a replicate, whatever it is of, takes the same points. The replicate after the last is
the sample itself, each point once.

CARE: a kernel is a cell and a kind fixed at compile time. No state, no allocation, no launch."""
from core.cell_call import CellBody
from core.contin_d64 import CONT_TRIANG, CONT_TRUNCNORM, cont_quantile
from core.d64_math import choose_exact, dcospi, dsinpi
from core.d64_words import (
    D64, D64_HALF, D64_NAN, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dexp, dfrom_int, dgt, dle, dlt, dmax, dmin, dmul, dneg,
    dsqrt, dsub, dw,
)
from core.resample_index_map import draw_pair_flip, draw_permutation_key, draw_row_index, permutation_key_lt
from core.special_d64 import sd_ndtri
from core.words_up import TailsP
from sensitivity.cells_design import sens_cell_design
from sensitivity.cells_gain import sens_cell_gain
from sensitivity.cells_hdmr import sens_cell_hdmr
from sensitivity.cells_hdmr_points import sens_cell_hdmr_points
from sensitivity.cells_identify import sens_cell_identify
from sensitivity.cells_order import _n, sens_cell_order
from sensitivity.cells_profile import sens_cell_profile
from sensitivity.cells_pull import sens_cell_pull
from sensitivity.design_words import SC_DS_FIRST, SC_EG_FIRST
from sensitivity.sobol_terms import sobol_index, sobol_squares, sobol_term
from sensitivity.words import (
    SC_ARRANGE, SC_ASCEND, SC_BESIDE, SC_BEST, SC_COMBINE, SC_CONF, SC_CONTRAST, SC_CORNER, SC_CURVE, SC_DGSM, SC_DGSM_STD, SC_DISTANCE,
    SC_DRAWN, SC_EFFECT, SC_FOLD, SC_HDMR_FIRST, SC_HD_POINTS_FIRST, SC_ID_FIRST, SC_LESS, SC_LONE, SC_ORDER, SC_OVER, SC_PAIRS, SC_PL_FIRST, SC_PULL_FIRST, SC_ROOT, SC_ROWS, SC_SCALE,
    SC_SCALED, SC_SLOPE, SC_SOBOL_INDEX, SC_SOBOL_TERM, SC_SPREAD, SC_STEPPED, SC_TAKE, SC_TURN, SC_TWIDDLE, SC_WALK, SC_WAVE,
    SC_WAVE_INDEX, SD_LOGNORM, SD_LOGUNIF, SD_NORM, SD_TRIANG, SD_TRUNCNORM, SD_UNIF, SENS_BLOCK, SENS_SUMS_KEPT, SP_DIST, SP_GROUP, SP_WIDTH, sens_pair, wave_lines,
)

comptime _QUARTER = dw(0.25)
comptime _THREE_QUARTERS = dw(0.75)
comptime _THREE_HALVES = dw(1.5)
comptime _PI_SQUARED = dw(9.869604401089358)
#: 2^-24, the unit of a phase's draw
comptime _PHASE = dw(5.9604644775390625e-08)


@always_inline
def _of(t: TailsP, j: Int, word: Int) -> Int:
    """Variable j's distribution or group."""
    return Int(t[unsafe_offset=SP_WIDTH * j + word])


# ---------------------------------------------------------------- the samples


@always_inline
def sens_quantile[KIND: Int](t: TailsP, j: Int, u: D64) -> D64:
    """Variable j's number at u in (0, 1): the quantile of its distribution (sensitivity/words.mojo)."""
    var first = t[unsafe_offset=SP_WIDTH * j]
    var second = t[unsafe_offset=SP_WIDTH * j + 1]
    comptime if KIND == SD_UNIF:
        return dadd(first, dmul(u, dsub(second, first)))
    elif KIND == SD_LOGUNIF:
        return dexp(dadd(t[unsafe_offset=SP_WIDTH * j + 2], dmul(u, t[unsafe_offset=SP_WIDTH * j + 3])))
    elif KIND == SD_TRIANG:
        var share = cont_quantile[CONT_TRIANG, False](u, t[unsafe_offset=SP_WIDTH * j + 2], D64_ZERO, D64_ZERO)
        return dadd(first, dmul(share, dsub(second, first)))
    elif KIND == SD_NORM:
        return dadd(first, dmul(second, sd_ndtri(u)))
    elif KIND == SD_TRUNCNORM:
        # (the ends themselves at 0 and 1; between them the law of stats.truncnorm, whose digits hold far out in a tail)
        if not dgt(u, D64_ZERO):
            return first
        if not dlt(u, D64_ONE):
            return second
        var mean = t[unsafe_offset=SP_WIDTH * j + 2]
        var spread = t[unsafe_offset=SP_WIDTH * j + 3]
        var z = cont_quantile[CONT_TRUNCNORM, False](u, ddiv(dsub(first, mean), spread), ddiv(dsub(second, mean), spread), D64_ZERO)
        return dmin(dmax(dadd(mean, dmul(spread, z)), first), second)
    else:
        comptime assert KIND == SD_LOGNORM, "sensitivity/cells.mojo: unknown distribution"
        return dexp(dadd(first, dmul(second, sd_ndtri(u))))


@always_inline
def _arrange(i: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    """Number i of the points of analyze.sobol. A row of a holds a point A and then a point B; its `step` rows here are A, A with
    each group in turn from B, (second order) B with each group in turn from A, and B."""
    var d = _n(p, 0)
    var groups = _n(p, 1)
    var step = _n(p, 2)
    var row = i // d
    var j = i - row * d
    var k = row // step
    var s = row - k * step
    var g = _of(b, j, SP_GROUP)
    var from_b = s == step - 1
    if not from_b and s > 0:
        from_b = g == s - 1 if s <= groups else g != s - 1 - groups
    d0[unsafe_offset=i] = a[unsafe_offset=2 * d * k + j + (d if from_b else 0)]


@always_inline
def _order(i: Int, p: TailsP, d0: TailsP):
    """When group g of trajectory r moves: its place among the groups in the order of their keys, each order as likely."""
    var groups = _n(p, 0)
    var r = i // groups
    var g = i - r * groups
    var own = draw_permutation_key(p[unsafe_offset=1], r, g)
    var before = 0
    for h in range(groups):  # the groups
        if permutation_key_lt(draw_permutation_key(p[unsafe_offset=1], r, h), h, own, g):
            before += 1
    d0[unsafe_offset=i] = UInt64(before)


@always_inline
def _walk(i: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    """Number i of the trajectories (Morris 1991): a variable starts on one of the lower half of the levels, or, turned, half the
    levels above it, and its group's step moves it to the other."""
    var d = _n(p, 0)
    var groups = _n(p, 1)
    var levels = _n(p, 2)
    var row = i // d
    var j = i - row * d
    var r = row // (groups + 1)
    var t = row - r * (groups + 1)
    var level = Int(draw_row_index(p[unsafe_offset=3], r, j, Int32(levels // 2)))
    var moved = Int(a[unsafe_offset=r * groups + _of(b, j, SP_GROUP)]) < t
    if moved != draw_pair_flip(p[unsafe_offset=4], r, j):
        level += levels // 2
    d0[unsafe_offset=i] = ddiv(dfrom_int(level), dfrom_int(levels - 1))


@always_inline
def _distance(i: Int, p: TailsP, a: TailsP, d0: TailsP):
    """The square of the distance of two trajectories (Campolongo, Cariboni and Saltelli 2007): the sum over every pair of
    their points of the Euclidean distance. The place above the diagonal writes both places of its pair."""
    var n = _n(p, 0)
    var width = _n(p, 1)
    var d = _n(p, 2)
    var first = i // n
    var second = i % n
    if second < first:
        return
    var total = D64_ZERO
    if first != second:
        for s in range(width):  # the points of one
            for t in range(width):  # the points of the other
                var square = D64_ZERO
                for j in range(d):  # the variables
                    var gap = dsub(a[unsafe_offset=(first * width + s) * d + j], a[unsafe_offset=(second * width + t) * d + j])
                    square = dadd(square, dmul(gap, gap))
                total = dadd(total, dsqrt(square))
    var made = dmul(total, total)
    d0[unsafe_offset=i] = made
    d0[unsafe_offset=second * n + first] = made


@always_inline
def _spread_kept(s: Int, n: Int, many: Int, a: TailsP, own: TailsP, sums: TailsP, d1: TailsP):
    """`_spread` with each trajectory's sum kept at `sums`, n words of the unit's own: one term more for each one taken, in the
    same order, so the same words."""
    for t in range(n):  # the trajectories
        sums[unsafe_offset=t] = D64_ZERO
    var total = D64_ZERO
    for k in range(1, many):  # those taken
        var last = Int(own[unsafe_offset=k - 1])
        var best = -1
        var most = D64_ZERO
        for t in range(n):  # the trajectories
            var gain = dadd(sums[unsafe_offset=t], a[unsafe_offset=last * n + t])
            sums[unsafe_offset=t] = gain
            var taken = False
            for q in range(k):  # those taken before
                taken = taken or Int(own[unsafe_offset=q]) == t
            if not taken and (best < 0 or dgt(gain, most)):
                best = t
                most = gain
        own[unsafe_offset=k] = UInt64(best)
        total = dadd(total, most)
    d1[unsafe_offset=s] = total


@always_inline
def _spread(s: Int, p: TailsP, a: TailsP, d0: TailsP, d1: TailsP):
    """The set grown from trajectory s: each time the trajectory farthest from those taken, the first of equals; and its sum."""
    var n = _n(p, 0)
    var many = _n(p, 1)
    var own = d0.unsafe_offset(s * many)
    own[unsafe_offset=0] = UInt64(s)
    var total = D64_ZERO
    comptime if SENS_SUMS_KEPT:
        if _n(p, 2) > 0:
            _spread_kept(s, n, many, a, own, d0.unsafe_offset(n * many + s * n), d1)
            return
    for k in range(1, many):  # those taken
        var best = -1
        var most = D64_ZERO
        for t in range(n):  # the trajectories
            var gain = D64_ZERO
            var taken = False
            for q in range(k):  # those taken before
                var other = Int(own[unsafe_offset=q])
                taken = taken or other == t
                gain = dadd(gain, a[unsafe_offset=other * n + t])
            if not taken and (best < 0 or dgt(gain, most)):
                best = t
                most = gain
        own[unsafe_offset=k] = UInt64(best)
        total = dadd(total, most)
    d1[unsafe_offset=s] = total


@always_inline
def _combine(u: Int, p: TailsP, a: TailsP, d0: TailsP, d1: TailsP):
    """The best of a run of the choices of `many` trajectories, which are in the order of their members. The unit's words: the best
    choice, then the one looked at."""
    var n = _n(p, 0)
    var many = _n(p, 1)
    var best = d0.unsafe_offset(2 * u * many)
    var now = best.unsafe_offset(many)
    var at = u * _n(p, 3)
    var left = at
    var low = 0
    for k in range(many):  # the members of the run's first choice
        while True:  # the choices whose member k is `low`
            var with_low = choose_exact(n - 1 - low, many - 1 - k)
            if left < with_low:
                break
            left -= with_low
            low += 1
        now[unsafe_offset=k] = UInt64(low)
        low += 1
    var most = dneg(D64_ONE)
    for _ in range(at, min(at + _n(p, 3), _n(p, 2))):  # the run's choices
        var total = D64_ZERO
        for k in range(many):  # the pairs of the choice
            for q in range(k):
                total = dadd(total, a[unsafe_offset=Int(now[unsafe_offset=q]) * n + Int(now[unsafe_offset=k])])
        if dgt(total, most):
            most = total
            for k in range(many):  # the members
                best[unsafe_offset=k] = now[unsafe_offset=k]
        var k = many - 1
        while k >= 0 and Int(now[unsafe_offset=k]) == n - many + k:  # the members at their last place
            k -= 1
        if k < 0:
            break
        var next = Int(now[unsafe_offset=k]) + 1
        while k < many:  # the members from the one that moves
            now[unsafe_offset=k] = UInt64(next)
            next += 1
            k += 1
    d1[unsafe_offset=u] = most


@always_inline
def _best(i: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    """Set i written as the answer where no other has a larger sum, nor an earlier one the same."""
    for h in range(_n(p, 0)):  # the sets
        if h != i and (dgt(b[unsafe_offset=h], b[unsafe_offset=i]) or (h < i and deq(b[unsafe_offset=h], b[unsafe_offset=i]))):
            return
    for k in range(_n(p, 1)):  # its members
        d0[unsafe_offset=k] = a[unsafe_offset=i * _n(p, 2) + k]


@always_inline
def _ascend(k: Int, p: TailsP, a: TailsP, d0: TailsP):
    var place = 0
    for q in range(_n(p, 0)):  # the members
        if a[unsafe_offset=q] < a[unsafe_offset=k]:
            place += 1
    d0[unsafe_offset=place] = a[unsafe_offset=k]


@always_inline
def _curve(i: Int, p: TailsP, a: TailsP, d0: TailsP):
    """Number i of the curves of eFAST (Saltelli, Tarantola and Chan 1999): 1/2 + arcsin(sin(2 pi t)) / pi, a triangle wave of t = w k / N +
    the curve's phase, so no sine is taken. In curve v variable v has the frequency omega, the others the low ones in turn."""
    var n = _n(p, 0)
    var d = _n(p, 1)
    var most = _n(p, 3)
    var row = i // d
    var j = i - row * d
    var v = row // n
    var k = row - v * n
    var w = _n(p, 2)
    if j != v:
        var place = j if j < v else j - 1
        if most >= d - 1:
            w = 1 + (place * (most - 1) // (d - 2) if d > 2 else 0)
        else:
            w = place % most + 1
    # (the middle of the draw's unit, so that no point of a curve of 2^k points stands on an end of the cube, where a quantile is infinite)
    var phase = dmul(dadd(dfrom_int(Int(draw_permutation_key(p[unsafe_offset=4], v, 0) >> UInt64(40))), D64_HALF), _PHASE)
    var t = dadd(ddiv(dfrom_int(w * k % n), dfrom_int(n)), phase)
    if not dlt(t, D64_ONE):
        t = dsub(t, D64_ONE)
    var u = dsub(dmul(D64_TWO, t), _THREE_HALVES)
    if dle(t, _QUARTER):
        u = dadd(D64_HALF, dmul(D64_TWO, t))
    elif dle(t, _THREE_QUARTERS):
        u = dsub(_THREE_HALVES, dmul(D64_TWO, t))
    d0[unsafe_offset=i] = u


@always_inline
def _stepped(i: Int, p: TailsP, a: TailsP, d0: TailsP):
    """Number i of the points of analyze.dgsm: each point, then it with each variable in turn delta further on, or, where that is
    past the end, delta back."""
    var d = _n(p, 0)
    var row = i // d
    var j = i - row * d
    var k = row // (d + 1)
    var u = a[unsafe_offset=k * d + j]
    if row - k * (d + 1) == j + 1:
        var up = dadd(u, p[unsafe_offset=1])
        u = up if dlt(up, D64_ONE) else dsub(u, p[unsafe_offset=1])
    d0[unsafe_offset=i] = u


@always_inline
def _corner(i: Int, p: TailsP, d0: TailsP):
    """Number i of the two-level design: the rows of Sylvester's Hadamard matrix, then their mirror; 1 the upper end."""
    var runs = _n(p, 0)
    var d = _n(p, 1)
    var row = i // d
    var shared = (row % runs) & (i - row * d)
    shared ^= shared >> 16
    shared ^= shared >> 8
    shared ^= shared >> 4
    shared ^= shared >> 2
    shared ^= shared >> 1
    var even = (shared & 1) == 0
    var up = even == (row < runs)
    d0[unsafe_offset=i] = D64_ONE if up else D64_ZERO


# ---------------------------------------------------------------- sums and what is made of them


@always_inline
def _drawn[KIND: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    """Block i of the sums of each line of a for every replicate (module note, THE DRAWS)."""
    var lines = _n(p, 0)
    var n = _n(p, 1)
    var nb = _n(p, 2)
    var draws = _n(p, 3)
    var sum_of = i // nb
    var block = i - sum_of * nb
    var r = sum_of // lines
    var line = sum_of - r * lines
    var total = D64_ZERO
    for k in range(block * SENS_BLOCK, min(n, (block + 1) * SENS_BLOCK)):  # the block's places
        var from_ = k if r == draws else Int(draw_row_index(p[unsafe_offset=4], r, k, Int32(n)))
        var x = a[unsafe_offset=line * n + from_]
        comptime if KIND == 1:
            x = dabs(x)
        elif KIND == 2:
            x = dsub(x, b[unsafe_offset=line])
            x = dmul(x, x)
        total = dadd(total, x)
    d0[unsafe_offset=i] = total


@always_inline
def _fold(i: Int, p: TailsP, a: TailsP, d0: TailsP):
    var nb = _n(p, 0)
    var total = D64_ZERO
    for k in range(nb):  # the blocks, in order
        total = dadd(total, a[unsafe_offset=i * nb + k])
    d0[unsafe_offset=i] = total


@always_inline
def _conf(v: Int, p: TailsP, a: TailsP, d0: TailsP):
    """Half the width of index v's interval: the normal quantile times the standard deviation (divisor the draws less 1) of its
    replicates; no number of fewer than two."""
    var draws = _n(p, 0)
    var own = a.unsafe_offset(_n(p, 1) + v * _n(p, 2))
    var step = _n(p, 3)
    var total = D64_ZERO
    for r in range(draws):  # the replicates
        total = dadd(total, own[unsafe_offset=r * step])
    var mean = ddiv(total, dfrom_int(max(draws, 1)))
    var squares = D64_ZERO
    for r in range(draws):  # the replicates
        var gap = dsub(own[unsafe_offset=r * step], mean)
        squares = dadd(squares, dmul(gap, gap))
    d0[unsafe_offset=v] = D64_NAN if draws < 2 else dmul(p[unsafe_offset=4], dsqrt(ddiv(squares, dfrom_int(draws - 1))))


# ---------------------------------------------------------------- analyze.sobol


@always_inline
def _sobol_term(i: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    """Point k's part of a line's sum, Y less its mean: A + B; A^2 + B^2; for each group B (AB - A) and then (AB - A)^2
    (sensitivity/sobol_terms.mojo); for each pair BA_j AB_k - A B (Saltelli 2002)."""
    var n = _n(p, 0)
    var step = _n(p, 1)
    var groups = _n(p, 2)
    var line = i // n
    var own = a.unsafe_offset((i - line * n) * step)
    var mean = b[unsafe_offset=0]
    var at = dsub(own[unsafe_offset=0], mean)
    var other = dsub(own[unsafe_offset=step - 1], mean)
    var made = dadd(at, other)
    if line == 1:
        made = sobol_squares(at, other)
    elif line >= 2 and line < 2 + 2 * groups:
        var total = line >= 2 + groups
        var g = line - 2 - (groups if total else 0)
        made = sobol_term(dsub(own[unsafe_offset=1 + g], own[unsafe_offset=0]), other, total)
    elif line >= 2 + 2 * groups:
        var j = 0
        var k = 0
        sens_pair(groups, line - 2 - 2 * groups, j, k)
        var both = dmul(dsub(own[unsafe_offset=1 + groups + j], mean), dsub(own[unsafe_offset=1 + k], mean))
        made = dsub(both, dmul(at, other))
    d0[unsafe_offset=i] = made


@always_inline
def _sobol_index(i: Int, p: TailsP, a: TailsP, d0: TailsP):
    """Index v of replicate r from its sums: S1 of each group, ST of each, S2 of each pair."""
    var n = _n(p, 0)
    var groups = _n(p, 1)
    var many = _n(p, 3)
    var r = i // many
    var v = i - r * many
    var own = a.unsafe_offset(r * _n(p, 2))
    var total = v >= groups and v < 2 * groups
    var made = sobol_index(own[unsafe_offset=0], own[unsafe_offset=1], own[unsafe_offset=2 + v], n, total)
    if v >= 2 * groups:
        var j = 0
        var k = 0
        sens_pair(groups, v - 2 * groups, j, k)
        made = dsub(made, sobol_index(own[unsafe_offset=0], own[unsafe_offset=1], own[unsafe_offset=2 + j], n, False))
        made = dsub(made, sobol_index(own[unsafe_offset=0], own[unsafe_offset=1], own[unsafe_offset=2 + k], n, False))
    d0[unsafe_offset=i] = made


@always_inline
def _pairs(i: Int, p: TailsP, a: TailsP, d0: TailsP):
    """Place i of a matrix over the groups: the pair's number above the diagonal, no number elsewhere."""
    var groups = _n(p, 0)
    var j = i // groups
    var k = i - j * groups
    d0[unsafe_offset=i] = a[unsafe_offset=j * groups - j * (j + 1) // 2 + k - j - 1] if j < k else D64_NAN


# ---------------------------------------------------------------- analyze.morris


@always_inline
def _effect[KIND: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """Group g's elementary effect in trajectory r: the rise of Y at the one step that moves the group, over the step's length, with
    the sign of the first of its variables that moves. No number where no step does. KIND 0: the length in the unit cube; 1: in the
    variable's own units, as the scaled effects take it."""
    var d = _n(p, 0)
    var groups = _n(p, 1)
    var n = _n(p, 2)
    var g = i // n
    var first = (i - g * n) * (groups + 1)
    var made = D64_NAN
    var found = False
    for t in range(groups):  # the steps
        if found:
            break
        for j in range(d):  # the variables
            if found or _of(c, j, SP_GROUP) != g:
                continue
            var gap = dsub(a[unsafe_offset=(first + t + 1) * d + j], a[unsafe_offset=(first + t) * d + j])
            if deq(gap, D64_ZERO):
                continue
            found = True
            var step = p[unsafe_offset=3]
            comptime if KIND == 1:
                step = dabs(gap)
            made = ddiv(dsub(b[unsafe_offset=first + t + 1], b[unsafe_offset=first + t]), step)
            if dlt(gap, D64_ZERO):
                made = dneg(made)
    d0[unsafe_offset=i] = made


@always_inline
def _lone(g: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    """Group g's number where it is one variable; a group of several has no direction, so no signed effect."""
    var members = 0
    for j in range(_n(p, 0)):  # the variables
        if _of(b, j, SP_GROUP) == g:
            members += 1
    d0[unsafe_offset=g] = a[unsafe_offset=g] if members == 1 else D64_NAN


# ---------------------------------------------------------------- analyze.dgsm and analyze.ff


@always_inline
def _slope(i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """Point k's part of a line's sum: for each variable the square of Y's slope, then for each its fourth power, then Y at the
    point less its mean c, and that one's square."""
    var n = _n(p, 0)
    var d = _n(p, 1)
    var given = _n(p, 2) != 0
    var line = i // n
    var k = i - line * n
    var made = D64_ZERO
    if line >= 2 * d:
        made = dsub(b[unsafe_offset=k if given else k * (d + 1)], c[unsafe_offset=0])
        if line > 2 * d:
            made = dmul(made, made)
    else:
        var j = line if line < d else line - d
        var slope = D64_ZERO
        if given:
            slope = a[unsafe_offset=k * d + j]
        else:
            var row = k * (d + 1)
            var gap = dsub(a[unsafe_offset=(row + j + 1) * d + j], a[unsafe_offset=row * d + j])
            slope = ddiv(dsub(b[unsafe_offset=row + j + 1], b[unsafe_offset=row]), gap)
        made = dmul(slope, slope)
        if line >= d:
            made = dmul(made, made)
    d0[unsafe_offset=i] = made


@always_inline
def _dgsm(i: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    """Replicate r's bound on variable j's total index (Sobol' and Kucherenko 2009): the mean square slope times the Poincare constant
    of the variable's distribution, (high - low)^2 / pi^2 of a uniform one and the variance of a normal one, over the variance of Y."""
    var n = dfrom_int(_n(p, 0))
    var d = _n(p, 1)
    var r = i // d
    var j = i - r * d
    var own = a.unsafe_offset(r * _n(p, 2))
    var mean = ddiv(own[unsafe_offset=2 * d], n)
    var variance = dsub(ddiv(own[unsafe_offset=2 * d + 1], n), dmul(mean, mean))
    var kind = _of(b, j, SP_DIST)
    var constant = D64_NAN
    if kind == SD_UNIF:
        var width = dsub(b[unsafe_offset=SP_WIDTH * j + 1], b[unsafe_offset=SP_WIDTH * j])
        constant = ddiv(dmul(width, width), _PI_SQUARED)
    elif kind == SD_NORM:
        constant = dmul(b[unsafe_offset=SP_WIDTH * j + 1], b[unsafe_offset=SP_WIDTH * j + 1])
    d0[unsafe_offset=i] = ddiv(dmul(ddiv(own[unsafe_offset=j], n), constant), variance)


@always_inline
def _dgsm_std(j: Int, p: TailsP, a: TailsP, d0: TailsP):
    var n = dfrom_int(_n(p, 0))
    var mean = ddiv(a[unsafe_offset=j], n)
    d0[unsafe_offset=j] = dsqrt(dmax(dsub(ddiv(a[unsafe_offset=_n(p, 1) + j], n), dmul(mean, mean)), D64_ZERO))


@always_inline
def _middle(c: TailsP, j: Int) -> D64:
    """Twice the middle of variable j's bounds."""
    return dadd(c[unsafe_offset=SP_WIDTH * j], c[unsafe_offset=SP_WIDTH * j + 1])


@always_inline
def _above(a: TailsP, middle: D64, wide: Int, row: Int, j: Int) -> Bool:
    """Whether variable j is at its upper end in a row of the design of `wide` columns: above `_middle`."""
    return dgt(dmul(D64_TWO, a[unsafe_offset=row * wide + j]), middle)


@always_inline
def _contrast(i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """Block i of an effect's sum: Y with the sign of variable j, or, past the variables, of the product of a pair: (0, 1), (0, 2),
    (1, 2), (0, 3), .."""
    var rows = _n(p, 0)
    var d = _n(p, 1)
    var nb = _n(p, 2)
    var wide = _n(p, 3)
    var line = i // nb
    var block = i - line * nb
    var j = line
    var other = -1
    if line >= d:
        other = line - d
        j = 1
        while other >= j:  # the pairs of the variables before
            other -= j
            j += 1
    var middle = _middle(c, j)
    var beside = _middle(c, other) if other >= 0 else D64_ZERO
    var total = D64_ZERO
    for row in range(block * SENS_BLOCK, min(rows, (block + 1) * SENS_BLOCK)):  # the block's rows
        var up = _above(a, middle, wide, row, j)
        if other >= 0:
            up = up == _above(a, beside, wide, row, other)
        var y = b[unsafe_offset=row]
        total = dadd(total, y if up else dneg(y))
    d0[unsafe_offset=i] = total


# ---------------------------------------------------------------- analyze.fast and analyze.rbd_fast


@always_inline
def _wave(i: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    """Block i of a sum over a curve's points: with the cosine or the sine of a frequency, whose angle is reduced in whole numbers
    (b: the cosines and then the sines of k turns over N); then the numbers, their squares, and the numbers with alternating signs."""
    var n = _n(p, 0)
    var curves = _n(p, 1)
    var low = _n(p, 3)
    var harmonics = _n(p, 4)
    var nb = _n(p, 5)
    var draws = _n(p, 6)
    var lines = wave_lines(low, harmonics)
    var sum_of = i // nb
    var block = i - sum_of * nb
    var each = sum_of // lines
    var line = sum_of - each * lines
    var r = each // curves
    var own = a.unsafe_offset((each - r * curves) * n)
    var q = line // 2
    var w = q + 1 if q < low else _n(p, 2) * (q - low + 1)
    var wave = b.unsafe_offset(0 if line % 2 == 0 else n)
    var last = line - 2 * (low + harmonics)
    var total = D64_ZERO
    for k in range(block * SENS_BLOCK, min(n, (block + 1) * SENS_BLOCK)):  # the block's places
        var at = k if r == draws else Int(draw_row_index(p[unsafe_offset=7], r, k, Int32(n)))
        var y = own[unsafe_offset=at]
        if last < 0:
            y = dmul(y, wave[unsafe_offset=w * at % n])
        elif last == 1:
            y = dmul(y, y)
        elif last == 2 and at % 2 == 1:
            y = dneg(y)
        total = dadd(total, y)
    d0[unsafe_offset=i] = total


@always_inline
def _wave_index[KIND: Int](i: Int, p: TailsP, a: TailsP, d0: TailsP):
    """A curve's index from its sums. eFAST: the share of the variance at omega's harmonics (S1), or what is left without the
    frequencies up to omega / 2 (ST); the variance is the spectrum's, which leaves out the frequency N / 2 of an even N. rbd_fast: the
    share at the first frequencies, less the bias of the noise there (Tissot and Prieur 2012)."""
    var n = _n(p, 0)
    var low = _n(p, 1)
    var harmonics = _n(p, 2)
    var lines = wave_lines(low, harmonics)
    var own = a.unsafe_offset(i * lines)
    var size = dfrom_int(n)
    var mean = ddiv(own[unsafe_offset=lines - 3], size)
    var variance = dsub(ddiv(own[unsafe_offset=lines - 2], size), dmul(mean, mean))
    comptime if KIND != 2:
        if n % 2 == 0:
            var edge = ddiv(own[unsafe_offset=lines - 1], size)
            variance = dsub(variance, dmul(edge, edge))
    var first = 0 if KIND == 1 else low
    var past = low if KIND == 1 else low + harmonics
    var part = D64_ZERO
    for q in range(first, past):  # the frequencies
        var x = ddiv(own[unsafe_offset=2 * q], size)
        var y = ddiv(own[unsafe_offset=2 * q + 1], size)
        part = dadd(part, dadd(dmul(x, x), dmul(y, y)))
    var share = ddiv(dmul(D64_TWO, part), variance)
    comptime if KIND == 1:
        share = dsub(D64_ONE, share)
    elif KIND == 2:
        var bias = ddiv(dfrom_int(2 * harmonics), dfrom_int(n - 2 * harmonics))
        share = dsub(share, dmul(bias, dsub(D64_ONE, share)))
    d0[unsafe_offset=i] = share


# ---------------------------------------------------------------- the one door


@always_inline
def sens_cell[CELL: Int, KIND: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
    """Unit i of a step."""
    comptime if CELL == SC_SCALE:
        var j = i % _n(p, 0)
        if _of(b, j, SP_DIST) == KIND:
            d0[unsafe_offset=i] = sens_quantile[KIND](b, j, a[unsafe_offset=i])
    elif CELL == SC_ARRANGE:
        _arrange(i, p, a, b, d0)
    elif CELL == SC_ORDER:
        _order(i, p, d0)
    elif CELL == SC_WALK:
        _walk(i, p, a, b, d0)
    elif CELL == SC_DISTANCE:
        _distance(i, p, a, d0)
    elif CELL == SC_SPREAD:
        _spread(i, p, a, d0, d1)
    elif CELL == SC_COMBINE:
        _combine(i, p, a, d0, d1)
    elif CELL == SC_BEST:
        _best(i, p, a, b, d0)
    elif CELL == SC_ASCEND:
        _ascend(i, p, a, d0)
    elif CELL == SC_ROWS:
        var size = _n(p, 0)
        d0[unsafe_offset=i] = a[unsafe_offset=Int(b[unsafe_offset=i // size]) * size + i % size]
    elif CELL == SC_CURVE:
        _curve(i, p, a, d0)
    elif CELL == SC_STEPPED:
        _stepped(i, p, a, d0)
    elif CELL == SC_CORNER:
        _corner(i, p, d0)
    elif CELL == SC_DRAWN:
        _drawn[KIND](i, p, a, b, d0)
    elif CELL == SC_FOLD:
        _fold(i, p, a, d0)
    elif CELL == SC_OVER:
        d0[unsafe_offset=i] = ddiv(a[unsafe_offset=i], p[unsafe_offset=0])
    elif CELL == SC_TAKE:
        comptime if KIND == 1:
            var side = _n(p, 2)
            d0[unsafe_offset=i] = a[unsafe_offset=_n(p, 0) + i // side * _n(p, 1) + i % side]
        else:
            d0[unsafe_offset=i] = a[unsafe_offset=_n(p, 0) + i * _n(p, 1)]
    elif CELL == SC_TURN:
        var rows = _n(p, 0)
        var column = i // rows
        d0[unsafe_offset=i] = a[unsafe_offset=(i - column * rows) * _n(p, 1) + column]
    elif CELL == SC_CONF:
        _conf(i, p, a, d0)
    elif CELL == SC_LESS:
        d0[unsafe_offset=i] = dsub(a[unsafe_offset=i], b[unsafe_offset=i // _n(p, 0)])
    elif CELL == SC_BESIDE:
        var n = _n(p, 0)
        var x = a[unsafe_offset=i if i < n else i - n]
        d0[unsafe_offset=i] = x if i < n else dmul(x, x)
    elif CELL == SC_SOBOL_TERM:
        _sobol_term(i, p, a, b, d0)
    elif CELL == SC_SOBOL_INDEX:
        _sobol_index(i, p, a, d0)
    elif CELL == SC_PAIRS:
        _pairs(i, p, a, d0)
    elif CELL == SC_EFFECT:
        _effect[KIND](i, p, a, b, c, d0)
    elif CELL == SC_SCALED:
        d0[unsafe_offset=i] = dmul(a[unsafe_offset=i], ddiv(b[unsafe_offset=i // _n(p, 0)], b[unsafe_offset=_n(p, 1)]))
    elif CELL == SC_LONE:
        _lone(i, p, a, b, d0)
    elif CELL == SC_ROOT:
        d0[unsafe_offset=i] = dsqrt(ddiv(a[unsafe_offset=i], p[unsafe_offset=0]))
    elif CELL == SC_SLOPE:
        _slope(i, p, a, b, c, d0)
    elif CELL == SC_DGSM:
        _dgsm(i, p, a, b, d0)
    elif CELL == SC_DGSM_STD:
        _dgsm_std(i, p, a, d0)
    elif CELL == SC_CONTRAST:
        _contrast(i, p, a, b, c, d0)
    elif CELL == SC_TWIDDLE:
        var n = _n(p, 0)
        if i < n:
            d0[unsafe_offset=i] = dcospi(ddiv(dfrom_int(2 * i), dfrom_int(n)))
        else:
            d0[unsafe_offset=i] = dsinpi(ddiv(dfrom_int(2 * (i - n)), dfrom_int(n)))
    elif CELL == SC_WAVE:
        _wave(i, p, a, b, d0)
    elif CELL == SC_WAVE_INDEX:
        _wave_index[KIND](i, p, a, d0)
    elif CELL >= SC_EG_FIRST:
        sens_cell_gain[CELL, KIND](i, p, a, b, c, d0, d1)
    elif CELL >= SC_DS_FIRST:
        sens_cell_design[CELL, KIND](i, p, a, b, c, d0, d1)
    elif CELL >= SC_PL_FIRST:
        sens_cell_profile[CELL, KIND](i, p, a, b, c, d0, d1)
    elif CELL >= SC_ID_FIRST:
        sens_cell_identify[CELL, KIND](i, p, a, b, c, d0, d1)
    elif CELL >= SC_HD_POINTS_FIRST:
        sens_cell_hdmr_points[CELL, KIND](i, p, a, b, c, d0, d1)
    elif CELL >= SC_HDMR_FIRST:
        sens_cell_hdmr[CELL, KIND](i, p, a, b, c, d0, d1)
    elif CELL >= SC_PULL_FIRST:
        sens_cell_pull[CELL, KIND](i, p, a, b, c, d0, d1)
    else:
        sens_cell_order[CELL, KIND](i, p, a, b, c, d0, d1)


struct SensCells(CellBody):
    """`sens_cell` as the body that core/cell_call.mojo `CellCall` runs."""

    @staticmethod
    @always_inline
    def cell[CELL: Int, KIND: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
        sens_cell[CELL, KIND](i, p, a, b, c, d0, d1)
