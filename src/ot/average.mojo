# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""BARYCENTERS. Of histograms on one support, the entropic one by iterative Bregman projections (Benamou et al. 2015): with K the
kernel and one pair of scalings a histogram,

    w_h = a_h / (K u_h),    d_h = u_h (K' w_h),    bar = prod d_h ^ weight_h,    u_h = u_h bar / d_h,

in the scalings themselves, in their logarithms, or in the scalings with those above tau taken into a kernel a histogram; it stops where the masses d_h agree, the sum over the support of their deviation
across the histograms below stopThr, looked at in the first and in every tenth iteration. Of point clouds, the free-support one
(Cuturi, Doucet 2014, algorithm 2): the exact plan from the points to every cloud, each point moved to the weighted mean of what it
sends mass to, until the points stop moving.

CARE: a wait in ten iterations; of the free-support one a few an iteration, and one a batch of pivots for all the measures whose costs are held
at once (_TOGETHER). No state."""
from core.d64_words import dcanon, dv
from core.step_run import StepInts
from formats.sparse_make_body import MK_FROM_I32
from ot.exact import Transport, levelled, transport_plans
from ot.run import OtRun
from ot.scaling import (
    SM_LOG, SM_SINKHORN, SM_STABILIZED, ScalingAsk, _begin, _frame, _half, _kernel, _stable_frame, absorb, parts,
)
from ot.words import (
    OK_BAR_LOG, OK_BAR_MEAN, OK_BAR_SPREAD, OK_BAR_UPDATE, OK_OUTER, OK_SQUARES, OK_WITH, OM_EXP, OW_AXPY, OW_DIV, OW_MUL, OW_OFF,
    SB_LOG, SB_SIDE, SB_STABLE, SQ_KIND, SS_NOW,
)

#: the numbers of the costs of measures whose plans are sought side by side (128 MiB, and a few times that with their plans); one measure may
#: have more. No number of an answer depends on it
comptime _TOGETHER = 16777216


struct Average(Copyable, Movable):
    """A barycenter: the word it stands at, the iterations, what was looked at last or after each, and whether it settled; `none`:
    a number that is none was met."""
    var at: Int
    var niter: Int
    var errors: List[Float64]
    var settled: Bool
    var none: Bool

    def __init__(out self, at: Int):
        self.at = at
        self.niter = 0
        self.errors = List[Float64]()
        self.settled = False
        self.none = False


def _projected[BITS: Int](mut r: OtRun, data: Int, cost: Int, weights: Int, dim: Int, h: Int, reg: Float64, most: Int,
                          stop: Float64, tau: Float64) raises -> Average:
    comptime LOG = (BITS & SB_LOG) != 0
    comptime STABLE = (BITS & SB_STABLE) != 0
    var ask = ScalingAsk(dim, dim, data, data, cost, reg, SM_LOG if LOG else (SM_STABILIZED if STABLE else SM_SINKHORN), most, stop)
    ask.problems = h
    ask.tau = tau
    var f = _frame(r, ask, LOG, STABLE and h > 1, h)
    comptime if STABLE:
        _stable_frame(r, f, ask)
    f.at = r.table(f.words)
    _begin(r, f, ask, LOG)
    _kernel[BITS & SB_LOG](r, f)
    var masses = r.m.take_words(h * dim)
    var bar = r.m.take_words(dim)
    var spread = r.m.take_words(dim)
    var made = Average(bar)
    var it = 1
    while it <= most:  # driver-loop: over the iterations
        _half[BITS](r, f, it, False)
        parts[(BITS & SB_LOG) | SB_SIDE](r, f.at, it, f.side(0, SS_NOW), dim, dim, h)
        r.step[OK_BAR_LOG, BITS & SB_LOG](h * dim, 32 * h * dim, f.at, it, masses)
        r.step[OK_BAR_MEAN](dim, 2 * h * dim, f.at, it, masses, weights, bar)
        r.step[OK_BAR_UPDATE, BITS](h * dim, 32 * h * dim, f.at, it, masses, 0, bar)
        comptime if STABLE:
            absorb(r, f, it)
        if (it - 1) % 10 == 0 or it == most:
            r.step[OK_BAR_SPREAD](dim, 64 * h * dim, f.at, it, masses, spread)
            var room = r.mark()
            # the sum, and behind it the problems' ends as words of the same arena: one wait reads both
            var sum = r.folded(spread, dim)
            var ends = r.m.take_words(h + 1)
            r.copied(sum, ends, 1)
            r.m.run.run[MK_FROM_I32](h, h, StepInts(f.words[SQ_KIND], ends + 1))
            var words = r.m.run.words(ends, h + 1)
            var error = dv(dcanon(words[0]))
            r.back(room)
            made.errors.append(error)
            made.niter = it
            made.none = not (error == error)
            for k in range(1, h + 1):  # small-loop(the problems)
                made.none = made.none or words[k] == UInt64(1)
            made.settled = error < stop
            if made.settled or made.none:
                break
        it += 1
    made.at = r.mapped[OM_EXP](bar, dim)
    return made^


def projected_average(mut r: OtRun, data: Int, cost: Int, weights: Int, dim: Int, h: Int, reg: Float64, most: Int, stop: Float64,
                      method: Int, tau: Float64) raises -> Average:
    """The barycenter of h histograms of `dim` numbers at `data`, one after another (module note), by a method of ot/scaling.mojo."""
    if method == SM_LOG:
        return _projected[SB_LOG](r, data, cost, weights, dim, h, reg, most, stop, tau)
    if method == SM_STABILIZED:
        return _projected[SB_STABLE](r, data, cost, weights, dim, h, reg, most, stop, tau)
    return _projected[0](r, data, cost, weights, dim, h, reg, most, stop, tau)


struct Cloud(ImplicitlyCopyable, Movable):
    """A measure: its points and its weights by the words they stand at, and how many."""
    var points: Int
    var weights: Int
    var count: Int

    def __init__(out self, points: Int, weights: Int, count: Int):
        self.points = points
        self.weights = weights
        self.count = count


def free_support_average(mut r: OtRun, clouds: List[Cloud], start: Int, b: Int, shares: Int, k: Int, d: Int, most: Int, stop: Float64,
                         pivots: Int) raises -> Average:
    """The k points of the free-support barycenter, of weights b, from those at `start` (module note)."""
    var cells = k * d
    var made = Average(r.m.take_words(cells))
    r.copied(start, made.at, cells)
    var ones = r.filled(max(k, d), 1.0)
    var over = r.joined[OW_DIV](ones, b, k)
    var factor = r.m.take_words(cells)
    r.step[OK_OUTER](cells, cells, over, ones, factor, d)
    var even = List[Int]()
    var turned = List[Int]()
    for c in range(len(clouds)):  # driver-loop: over the measures
        even.append(levelled(r, b, clouds[c].weights, k, clouds[c].count, String("ot.lp.free_support_barycenter"), True))
        turned.append(r.turned(clouds[c].points, clouds[c].count, d))
    var room = r.mark()
    while made.niter < most and not made.settled:  # driver-loop: over the iterations
        r.back(room)
        var total = r.filled(cells, 0.0)  # (a launch: the 0 goes with it)
        var held = r.mark()
        var first = 0
        while first < len(clouds):  # driver-loop: over the runs of measures whose plans are sought side by side
            r.back(held)
            var asked = List[Transport]()
            var words = 0
            for c in range(first, len(clouds)):  # driver-loop: over a run's measures
                var n = clouds[c].count
                if c > first and words + k * n > _TOGETHER:
                    break
                words += k * n
                var cost = r.m.take_words(k * n)
                r.step[OK_SQUARES](k * n, 3 * k * n * d, made.at, clouds[c].points, cost, n, d)
                asked.append(Transport(b, even[c], cost, k, n))
            var moved = transport_plans(r, asked, pivots)
            for e in range(len(asked)):  # driver-loop: over a run's measures, in their order
                var sent = r.product(moved[e].plan, turned[first + e], k, d, asked[e].n)
                r.step[OK_WITH, OW_AXPY](cells, 2 * cells, total, sent, total, shares + first + e)
            first += len(asked)
        var next = r.joined[OW_MUL](total, factor, cells)
        var off = r.joined[OW_OFF](next, made.at, cells)
        var sum = r.folded(off, cells)
        var error = r.read(sum, 1)[0]
        r.copied(next, made.at, cells)
        made.niter += 1
        made.errors.append(error)
        made.settled = error <= stop
    r.back(room)
    return made^
