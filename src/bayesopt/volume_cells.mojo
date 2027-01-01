# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ACQUISITION FUNCTIONS OF SEVERAL OBJECTIVES, the first M of the model's outputs, each to be made large. The part W_BOXES of a function's array
holds the reference point and boxes [l, u] that share no volume and fill the region above it that the front does not dominate (moo/box_body.mojo).
A point with the outcomes f adds to the hypervolume
    I(f) = sum over the boxes of prod_k (min(f_k, u_k) - l_k)+.

EXPECTED, one point in closed form (K. Yang, M. Emmerich, A. Deutz and T. Baeck, 2019). The outputs are processes of their own, so the expectation goes
into the product, and E (min(f, u) - l)+ = EI(l) - EI(u), EI(t) = sigma h((mu - t) / sigma), h(z) = phi(z) + z Phi(z), which is 0 at an
infinite bound. Its slopes are Phi(z_l) - Phi(z_u) in mu and phi(z_l) - phi(z_u) in sigma.

OF q POINTS TOGETHER, a sample at a time (S. Daulton, M. Balandat and E. Bakshy, 2020): in a box the union of the points' parts is, by inclusion and
exclusion over the sets of points, plus or minus prod_k (min(u_k, the least f_k of the set) - l_k)+. With a front that is drawn too (the same
authors, 2021) every sample has boxes of its own. With a front that is given, pending points are members of every batch: their sets among themselves are
summed once a sample (`bo_waiting`), and a batch sums the sets with one of its own points.

A RANDOM SCALARIZATION (ParEGO: J. Knowles, 2006): with the objectives scaled to [0, 1] over the baseline's means, the least of w_k y_k plus alpha
times their sum. No allocation, no state. `scr`: the unit's own words."""
from core.d64_words import (
    D64, D64_INF, D64_NAN, D64_NEG_INF, D64_ONE, D64_TWO, D64_ZERO, dadd, ddiv, dexp, dfma, dfrom_int, dgt, disnan, dlt, dmax, dmin, dmul, dneg, dsqrt, dsub, dto_int,
)
from core.special_d64 import sd_ndtr
from core.tails_d64 import d_norm_logpdf
from moo.box_body import moo_ascend_one, moo_box
from optimize.quad_words import QuadArgs
from bayesopt.fit_cells import bw
from bayesopt.kernel import BW
from bayesopt.words import AH_FB, W_B, W_BOXES, W_CELLS, W_COV, W_F, W_GB, W_GC, W_GM, W_GOALS, W_HEAD, W_M, W_MEAN, W_MF, W_TOP, W_VAL

comptime _VARIANCE_LEAST = UInt64(0x3D719799812DEA11)  # 1e-12, as bayesopt/acq_cells.mojo


# ---------------------------------------------------------------- what is made once of a front


@always_inline
def bo_cut(u: Int, a: QuadArgs, w: BW):
    """BC_CUT. Lower corner u // i1's number u % i1, no less than the reference point's, which stands at i0 before the boxes."""
    var at = a.i0 + a.i1 + u
    w[unsafe_offset=at] = dmax(w[unsafe_offset=at], w[unsafe_offset=a.i0 + u % a.i1])


@always_inline
def bo_ascend(u: Int, a: QuadArgs, w: BW):
    """BC_ASCEND. Of sample s, objective e and point i of the front, u = (s (M - 1) + e) F + i."""
    var f = bw(w, W_F)
    var goals = bw(w, W_GOALS)
    var line = u // f
    var s = line // (goals - 1)
    moo_ascend_one(w.unsafe_offset(a.i0 + s * goals * f), 1, f, f, line - s * (goals - 1), u - line * f, w.unsafe_offset(bw(w, W_BOXES)),
                   w.unsafe_offset(a.i1 + s * (goals - 1) * f))


@always_inline
def bo_boxes(u: Int, a: QuadArgs, w: BW):
    """BC_BOXES. Box u % K of sample u // K."""
    var f = bw(w, W_F)
    var goals = bw(w, W_GOALS)
    var cells = bw(w, W_CELLS)
    var s = u // cells
    var k = u - s * cells
    var ref_ = w.unsafe_offset(bw(w, W_BOXES))
    var boxes = ref_.unsafe_offset(goals + s * 2 * cells * goals)
    moo_box(k, w.unsafe_offset(a.i0 + s * goals * f), 1, f, f, goals, ref_, w.unsafe_offset(a.i1 + s * (goals - 1) * f),
            boxes.unsafe_offset(k * goals), boxes.unsafe_offset((cells + k) * goals))


@always_inline
def bo_scaled(e: Int, a: QuadArgs, w: BW):
    """BC_SCALED. Objective e's factor, its weight over the range of the baseline's means, and its shift. A range of 0 counts as 1."""
    var f = bw(w, W_F)
    var goals = bw(w, W_GOALS)
    var means = w.unsafe_offset(bw(w, W_MF) + e * f)
    var low = D64_INF
    var high = D64_NEG_INF
    for i in range(dto_int(w[unsafe_offset=bw(w, W_HEAD) + AH_FB])):  # the baseline's points
        low = dmin(low, means[unsafe_offset=i])
        high = dmax(high, means[unsafe_offset=i])
    var range_ = dsub(high, low)
    var factor = ddiv(w[unsafe_offset=a.i0 + e], range_) if dgt(range_, D64_ZERO) else w[unsafe_offset=a.i0 + e]
    w[unsafe_offset=bw(w, W_BOXES) + e] = factor
    w[unsafe_offset=bw(w, W_BOXES) + goals + e] = dmul(factor, low)


# ---------------------------------------------------------------- the random scalarization


@always_inline
def bo_scalar(w: BW, at: Int, goals: Int, f: BW, step: Int) -> D64:
    """The scalarization of the outcomes f, `step` apart; its numbers stand at `at`."""
    var least = D64_INF
    var total = D64_ZERO
    for e in range(goals):  # the objectives
        var y = dsub(dmul(w[unsafe_offset=at + e], f[unsafe_offset=e * step]), w[unsafe_offset=at + goals + e])
        least = dmin(least, y)
        total = dadd(total, y)
    return dfma(w[unsafe_offset=at + 2 * goals], total, least)


@always_inline
def bo_scalar_pull(w: BW, at: Int, goals: Int, f: BW, step: Int, slope: D64, slopes: BW):
    """`slope` times its derivatives, added to `slopes`; of equal least terms the first is taken."""
    var least = D64_INF
    var place = 0
    for e in range(goals):  # the objectives
        var y = dsub(dmul(w[unsafe_offset=at + e], f[unsafe_offset=e * step]), w[unsafe_offset=at + goals + e])
        if dlt(y, least):
            least = y
            place = e
    for e in range(goals):  # the objectives
        var share = dadd(w[unsafe_offset=at + 2 * goals], D64_ONE if e == place else D64_ZERO)
        slopes[unsafe_offset=e] = dfma(dmul(slope, share), w[unsafe_offset=at + e], slopes[unsafe_offset=e])


# ---------------------------------------------------------------- the volumes


@always_inline
def _above(mean: D64, sigma: D64, bound: D64, mut on_mean: D64, mut on_sigma: D64) -> D64:
    """E (f - bound)+ and its slopes."""
    if bound == D64_INF:
        on_mean = D64_ZERO
        on_sigma = D64_ZERO
        return D64_ZERO
    var z = ddiv(dsub(mean, bound), sigma)
    on_mean = sd_ndtr(z)
    on_sigma = dexp(d_norm_logpdf(z))
    return dmax(dmul(sigma, dfma(z, on_mean, on_sigma)), D64_ZERO)


@always_inline
def bo_volume_expected[WHOLE: Bool](b: Int, w: BW, scr: BW):
    """AK_EHVI. WHOLE: the array's own number, best_f, is none that it reads; its boxes are constants. scr: 3 M words."""
    var m = bw(w, W_M)
    var goals = bw(w, W_GOALS)
    var cells = bw(w, W_CELLS)
    var batches = bw(w, W_B)
    var gm = w.unsafe_offset(bw(w, W_GM))
    var gc = w.unsafe_offset(bw(w, W_GC))
    var means = w.unsafe_offset(bw(w, W_MEAN))
    var variances = w.unsafe_offset(bw(w, W_COV))
    var lower = w.unsafe_offset(bw(w, W_BOXES) + goals)
    var upper = lower.unsafe_offset(cells * goals)
    for o in range(m):  # the outputs
        gm[unsafe_offset=o * batches + b] = D64_ZERO
        gc[unsafe_offset=o * batches + b] = D64_ZERO
    var total = D64_ZERO
    for k in range(cells):  # the boxes
        var volume = D64_ONE
        for e in range(goals):  # the objectives
            var variance = variances[unsafe_offset=e * batches + b]
            var held = dlt(variance, _VARIANCE_LEAST)
            var sigma = dsqrt(_VARIANCE_LEAST if held else variance)
            var mean = means[unsafe_offset=e * batches + b]
            var low_mean = D64_ZERO
            var low_sigma = D64_ZERO
            var high_mean = D64_ZERO
            var high_sigma = D64_ZERO
            var part = dsub(_above(mean, sigma, lower[unsafe_offset=k * goals + e], low_mean, low_sigma),
                            _above(mean, sigma, upper[unsafe_offset=k * goals + e], high_mean, high_sigma))
            scr[unsafe_offset=3 * e] = part
            scr[unsafe_offset=3 * e + 1] = dsub(low_mean, high_mean)
            # (the slope in the variance: that in sigma over 2 sigma)
            scr[unsafe_offset=3 * e + 2] = D64_ZERO if held else ddiv(dsub(low_sigma, high_sigma), dmul(D64_TWO, sigma))
            volume = dmul(volume, part)
        total = dadd(total, volume)
        for e in range(goals):  # the objectives
            var others = D64_ONE
            for o in range(goals):  # the others
                if o != e:
                    others = dmul(others, scr[unsafe_offset=3 * o])
            var at = e * batches + b
            gm[unsafe_offset=at] = dfma(others, scr[unsafe_offset=3 * e + 1], gm[unsafe_offset=at])
            gc[unsafe_offset=at] = dfma(others, scr[unsafe_offset=3 * e + 2], gc[unsafe_offset=at])
    comptime if WHOLE:
        w[unsafe_offset=bw(w, W_GB) + b] = D64_ZERO
    w[unsafe_offset=bw(w, W_VAL) + b] = total


@always_inline
def bo_waiting_drawn(w: BW) -> BW:
    """The drawn objectives of the pending points of AK_Q_EHVI: a sample, an objective, a point (`volume_words`)."""
    var goals = bw(w, W_GOALS)
    return w.unsafe_offset(bw(w, W_BOXES) + goals + 2 * bw(w, W_CELLS) * goals)


@always_inline
def bo_waiting(s: Int, w: BW, scr: BW):
    """BC_WAITING. The volume the pending points add by themselves in sample s, 0 where there is none. scr: 2 M words, then m a point."""
    var f = bw(w, W_F)
    var goals = bw(w, W_GOALS)
    w[unsafe_offset=bw(w, W_TOP) + s] = bo_volume(w, bw(w, W_M), goals, f, 0, bo_waiting_drawn(w).unsafe_offset(s * goals * f), f, 0, scr, scr,
                                                  scr.unsafe_offset(2 * goals))


@always_inline
def bo_volume(w: BW, m: Int, goals: Int, q: Int, which: Int, f: BW, each: Int, held: Int, waiting: BW, scr: BW, slopes: BW) -> D64:
    """What the outcomes of q points, output o of point i at f[o each + i], add together to the volume of front `which`, and their derivatives, m a
    point, at `slopes`. With `held` pending points, whose objective e of point i stands at waiting[e held + i]: what the q points add beyond those,
    the sets that hold one of the q at least. scr: 2 M words."""
    var mine = (1 << q) - 1
    var cells = bw(w, W_CELLS)
    var lower = w.unsafe_offset(bw(w, W_BOXES) + goals + which * 2 * cells * goals)
    var upper = lower.unsafe_offset(cells * goals)
    for e in range(q * m):  # the derivatives
        slopes[unsafe_offset=e] = D64_ZERO
    for e in range(goals):  # the objectives
        for i in range(q):  # the points
            if disnan(f[unsafe_offset=e * each + i]):  # (of an array that is no model: it is below no bound)
                return D64_NAN
    var total = D64_ZERO
    for k in range(cells):  # the boxes
        for chosen in range(1, 1 << (q + held)):  # the sets of points, the pending ones behind the q
            if chosen & mine == 0:
                continue
            var odd = False
            for i in range(q + held):  # the points
                odd = odd != ((chosen >> i) & 1 == 1)
            var volume = D64_ONE
            for e in range(goals):  # the objectives
                var least = upper[unsafe_offset=k * goals + e]
                var place = -1  # (the box' own end, or a pending point)
                for i in range(q):  # the points of the set
                    if (chosen >> i) & 1 == 1 and dlt(f[unsafe_offset=e * each + i], least):
                        least = f[unsafe_offset=e * each + i]
                        place = i
                for i in range(held):  # the pending points of the set, which no derivative is asked of
                    if (chosen >> (q + i)) & 1 == 1 and dlt(waiting[unsafe_offset=e * held + i], least):
                        least = waiting[unsafe_offset=e * held + i]
                        place = -1
                var part = dsub(least, lower[unsafe_offset=k * goals + e])
                if not dgt(part, D64_ZERO):
                    volume = D64_ZERO
                    break
                scr[unsafe_offset=2 * e] = part
                scr[unsafe_offset=2 * e + 1] = dfrom_int(place)
                volume = dmul(volume, part)
            if volume == D64_ZERO:
                continue
            total = dadd(total, volume if odd else dneg(volume))
            for e in range(goals):  # the objectives
                var place = dto_int(scr[unsafe_offset=2 * e + 1])
                if place < 0:
                    continue
                var others = D64_ONE if odd else dneg(D64_ONE)
                for o in range(goals):  # the others
                    if o != e:
                        others = dmul(others, scr[unsafe_offset=2 * o])
                slopes[unsafe_offset=place * m + e] = dadd(slopes[unsafe_offset=place * m + e], others)
    return total
