# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SECOND DERIVATIVE OF SOFT-DTW ALONG A DIRECTION, which the gradient of a barycenter is made of (tsml/center_adjoint.mojo). Let the
first series z move by a direction v, one row a time. With c(r, k) = |z_r - y_k|^2 the cost moves by

    c'(r, k) = 2 <z_r - y_k, v_r>,

and the recurrence D = c + soft(D before) by

    D'(r, k) = c'(r, k) + the sum over the three cells before of w D'(before),

w the weight exp(-(D(before) - soft) / gamma) that the soft minimum gave it. The share E(r, k) is the sum over the three cells after of
E(after) w, and the weight moves by w (soft' - D'(r, k)) / gamma with soft' = D'(after) - c'(after), so

    E'(r, k) = the sum over the three cells after of w (E'(after) + E(after) (soft'(after) - D'(r, k)) / gamma).

Half the gradient of the distance is the sum over k of E (z_r - y_k); half its second derivative along v is then, in z and in y,

    the sum over k of E' (z_r - y_k) + E v_r,        the sum over r of E' (y_k - z_r) - E v_r.

(Mensch and Blondel 2018 give the same passes for any smoothed recurrence.) The tiles are dp_cells.mojo's and go in its order; the cells
before and after are read from the whole matrices, which the alignment kept. The same binary64 operations in the same order on the host
and on every GPU. No launch, no allocation, no state."""
from core.d64_words import D64, D64_INF, D64_TWO, D64_ZERO, dadd, deq, dlt, dmul, dsub
from core.step_run import StepInts
from core.step_words import StepInt32s, StepUInt64s
from tsml.dp_cells import Pair, _weight, squared_gap
from tsml.words import (
    TILE, TK_BD_ALONG, TK_BD_BACK, TK_BD_SEND, TK_BD_TURN, TK_BD_WEIGHT, TQ_ALONG, TQ_BENT, TQ_E, TQ_GAMMA, TQ_M, TQ_PULLED, TQ_WAY,
)


@always_inline
def _moves(u: StepUInt64s, x: Int, y: Int, way: Int, d: Int) -> D64:
    """c' of the rows at x and y, x moving along the row at `way`."""
    var acc = D64_ZERO
    for k in range(d):  # the coordinates
        acc = dadd(acc, dmul(dsub(u.load(x + k), u.load(y + k)), u.load(way + k)))
    return dmul(D64_TWO, acc)


@always_inline
def bend_step[KIND: Int, BITS: Int](t: Int, q: StepInts, i: StepInt32s, u: StepUInt64s):
    """Item t of a step (tsml/words.mojo); a0 the description, a4 the first pair of the launch. The tiles' numbers are dp_cells.mojo's."""
    var s = q.a0
    comptime if KIND == TK_BD_ALONG or KIND == TK_BD_BACK:
        var slot = t // q.a3
        var tile_r = q.a2 + t - slot * q.a3
        var tile_k = q.a1 - tile_r
        var p = Pair(i, s, q.a4 + slot)
        var size = p.sa * p.sb
        var r0 = tile_r * TILE
        var k0 = tile_k * TILE
        var cells = Int(i.load(s + TQ_M)) + slot * size
        var along = Int(i.load(s + TQ_ALONG)) + slot * size
        var shares = Int(i.load(s + TQ_E)) + slot * size
        var bent = Int(i.load(s + TQ_BENT)) + slot * size
        var way = Int(i.load(s + TQ_WAY)) + p.first * p.sa * p.d
        var over = u.load(Int(i.load(s + TQ_GAMMA)) + 1)
        comptime if KIND == TK_BD_ALONG:
            for r in range(r0, min(r0 + TILE, p.m)):  # the tile's rows
                for k in range(k0, min(k0 + TILE, p.n)):  # its columns
                    var at = r * p.sb + k
                    var here = u.load(cells + at)
                    var acc = D64_ZERO
                    if dlt(here, D64_INF):
                        var x = p.x + r * p.d
                        var y = p.y + k * p.d
                        var cost = squared_gap(u, x, y, p.d)
                        acc = _moves(u, x, y, way + r * p.d, p.d)
                        for side in range(3):  # above, left of it, and both
                            var r2 = r - (0 if side == 1 else 1)
                            var k2 = k - (0 if side == 0 else 1)
                            if r2 < 0 or k2 < 0:
                                continue
                            var before = r2 * p.sb + k2
                            acc = dadd(acc, dmul(_weight(u.load(cells + before), here, cost, over), u.load(along + before)))
                    u.store(along + at, acc)
        else:
            for down in range(TILE):  # the tile's rows, the last first
                var r = r0 + TILE - 1 - down
                if r >= p.m:
                    continue
                for back in range(TILE):  # its columns, the last first
                    var k = k0 + TILE - 1 - back
                    if k >= p.n:
                        continue
                    var at = r * p.sb + k
                    var here = u.load(cells + at)
                    var own = u.load(along + at)
                    var acc = D64_ZERO
                    for side in range(3):  # below, right of it, and both
                        var r2 = r + (0 if side == 1 else 1)
                        var k2 = k + (0 if side == 0 else 1)
                        if r2 >= p.m or k2 >= p.n:
                            continue
                        var next = r2 * p.sb + k2
                        var share = u.load(shares + next)
                        if deq(share, D64_ZERO):
                            continue  # (no alignment goes through the cell, and none will)
                        var x = p.x + r2 * p.d
                        var y = p.y + k2 * p.d
                        var w = _weight(here, u.load(cells + next), squared_gap(u, x, y, p.d), over)
                        var soft = dsub(u.load(along + next), _moves(u, x, y, way + r2 * p.d, p.d))
                        var turn = dmul(dmul(share, dsub(soft, own)), over)
                        acc = dadd(acc, dmul(w, dadd(u.load(bent + next), turn)))
                    u.store(bent + at, acc)
    elif KIND == TK_BD_SEND:  # number t of the second set, (.., SB, d), to a1; its series' weights at a3: the gradient through the first
        # set's least point, where the description's direction solves the system
        var p0 = Pair(i, s, q.a4)
        var slot = t // (p0.sb * p0.d)
        var p = Pair(i, s, q.a4 + slot)
        var c = (t - slot * p.sb * p.d) // p.d
        var k = t % p.d
        var acc = D64_ZERO
        if c < p.n:
            var shares = Int(i.load(s + TQ_E)) + slot * p.sa * p.sb
            var bent = Int(i.load(s + TQ_BENT)) + slot * p.sa * p.sb
            var way = Int(i.load(s + TQ_WAY)) + p.first * p.sa * p.d
            var own = u.load(p.y + c * p.d + k)
            for r in range(p.m):  # the first series' times
                var gap = dsub(u.load(p.x + r * p.d + k), own)
                acc = dadd(acc, dadd(dmul(u.load(bent + r * p.sb + c), gap), dmul(u.load(shares + r * p.sb + c), u.load(way + r * p.d + k))))
            acc = dmul(acc, u.load(q.a3 + p.second))
        u.store(q.a1 + q.a4 * p.sb * p.d + t, acc)
    else:  # time t % SA of pair slot t // SA
        comptime assert KIND == TK_BD_TURN or KIND == TK_BD_WEIGHT
        var p0 = Pair(i, s, q.a4)
        var slot = t // p0.sa
        var r = t - slot * p0.sa
        var p = Pair(i, s, q.a4 + slot)
        var shares = Int(i.load(s + TQ_E)) + (slot * p.sa + r) * p.sb
        comptime if KIND == TK_BD_TURN:  # the series' weights at a1; d numbers and a 0 after them, as TK_ALIGNED's
            var to = Int(i.load(s + TQ_PULLED)) + t * (p.d + 1)
            for k in range(p.d + 1):  # the coordinates, and no mass
                u.store(to + k, D64_ZERO)
            if r >= p.m:
                return
            var bent = Int(i.load(s + TQ_BENT)) + (slot * p.sa + r) * p.sb
            var way = Int(i.load(s + TQ_WAY)) + (p.first * p.sa + r) * p.d
            var w = u.load(q.a1 + p.second)
            for c in range(p.n):  # the second series' times
                var share = dmul(w, u.load(shares + c))
                var turn = dmul(w, u.load(bent + c))
                for k in range(p.d):  # the coordinates
                    var gap = dsub(u.load(p.x + r * p.d + k), u.load(p.y + c * p.d + k))
                    u.store(to + k, dadd(u.load(to + k), dadd(dmul(turn, gap), dmul(share, u.load(way + k)))))
        else:  # the direction at a1, of the first set's shape; to a2 + t
            var acc = D64_ZERO
            if r < p.m:
                var way = q.a1 + (p.first * p.sa + r) * p.d
                for c in range(p.n):  # the second series' times
                    var share = u.load(shares + c)
                    if deq(share, D64_ZERO):
                        continue
                    var along = D64_ZERO
                    for k in range(p.d):  # the coordinates
                        along = dadd(along, dmul(dsub(u.load(p.y + c * p.d + k), u.load(p.x + r * p.d + k)), u.load(way + k)))
                    acc = dadd(acc, dmul(share, along))
            u.store(q.a2 + t, acc)
