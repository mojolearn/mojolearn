# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT OF A SOFT-DTW BARYCENTER in its series and their weights, by the implicit function theorem. The barycenter z is where

    F(z, x, w) = sum_i w_i (the sum over the shares E_i(r, k) (z_r - x_ik)) = 0,

half the gradient of the weighted sum of the distances. A gradient g in z is worth, in x and in w,

    - (dF/dx)' y,   - (dF/dw)' y,        H y = g,   H = dF/dz,

and H is symmetric and, at a least point, not below 0. H times a direction is two passes over the tiles of every alignment
(tsml/bend_cells.mojo), so the system is solved by conjugate gradients over those products and never written out; the masses, the sum of
the shares at each time, are its preconditioner. This is the one solve of autograd/function_rule_implicit.mojo by the system's own
structure, as that module says such a system is.

WHAT IS REFUSED IN WORDS: a barycenter that one more iteration still moves, for the theorem holds at the least point alone; and a system
that the solve does not end for, or that is below 0 along a direction (no least point).

CARE: the alignments are made once and kept while the pairs fit in flight; one wait a step of the solve, beside the launches of two
passes over the fronts. The steps are at most twice the numbers of the barycenter and 20. No state."""
from formats.list_words import OK_BLOCK, OK_WITH, OW_AXPY, OW_DIV, OW_MUL, OW_SUB
from tsml.pairs import PairRun, by_center, center_sums
from tsml.run import SeriesSet, TsRun
from tsml.words import TK_BD_SEND, TK_BD_TURN, TK_BD_WEIGHT, TK_CENTER, TK_KM_SPREAD

#: what one more iteration may move the barycenter by, of its greatest number
comptime _SETTLED = 1e-3


def _aligned(mut r: TsRun, run: PairRun, first: Int, count: Int) raises:
    """The cells and the shares of the pairs in flight, where they are not there already, and how they move along the run's direction."""
    if run.most < run.total:
        run.fronts(r, first, count)
        run.alignments(r, first, count)
    run.moved_along(r, first, count)


def _turned(mut r: TsRun, run: PairRun, weights: Int) raises -> Int:
    """H times the run's direction: its word."""
    var times = run.a.times
    var d = run.a.d
    var sums = r.filled(times * (d + 1), 0.0)
    var first = 0
    while first < run.total:  # driver-loop: over the ranges of pairs in flight
        var count = min(run.most, run.total - first)
        _aligned(r, run, first, count)
        r.step[TK_BD_TURN](count * times, 6 * count * times * run.b.times * d, run.s, weights, 0, 0, first)
        by_center(r, run, first, count, sums)
        first += count
    var made = r.m.take_words(times * d)
    r.step[OK_BLOCK](times * d, times * d, sums, made, times, d, times, d + 1, sums)  # (without the column of the masses)
    return made


def soft_center_pulled(mut r: TsRun, who: String, run: PairRun, way: Int, weights: Int, grad: Int, to_x: Int, to_w: Int) raises:
    """What the series (to word to_x on, of run.b's shape) and the weights (to_w) get of the gradient at word `grad` in the barycenter
    run.a, one center. `way`: the run's direction."""
    var numbers = run.a.each()
    var d = run.a.d
    var costs = r.m.take_words(run.total)
    var sums = center_sums(r, run, weights, costs)
    # one more iteration from the barycenter
    var held = r.mark()
    var next = r.m.take_words(numbers)
    r.copied(run.a.at, next, numbers)
    r.step[TK_CENTER](numbers, 4 * numbers, sums, next, d)
    var gaps = r.joined[OW_SUB](next, run.a.at, numbers)
    var ends = r.m.take_words(2)
    r.copied(r.greatest(gaps, numbers), ends, 1)
    r.copied(r.greatest(run.a.at, numbers), ends + 1, 1)
    var moved = r.read(ends, 2)
    r.back(held)
    if not (moved[0] <= _SETTLED * moved[1] + 1e-6):
        raise Error("ValueError: mojolearn." + who + ": the barycenter is not settled: one more iteration moves it by " + String(moved[0])
                    + ", and its gradient holds where the sum of the distances is least; make it with a smaller tol and a larger max_iter")
    # H y = grad
    var y = r.filled(numbers, 0.0)
    var residual = r.m.take_words(numbers)
    r.copied(grad, residual, numbers)
    var over = r.m.take_words(numbers)
    r.step[TK_KM_SPREAD](numbers, 4 * numbers, residual, d, sums, over)
    r.copied(over, way, numbers)
    var size = r.m.take_words(2)  # <residual, residual over the masses>, and <direction, H direction>
    var minus = r.number(-1.0)
    held = r.mark()
    r.copied(r.inner(residual, over, numbers), size, 1)
    var start = r.read(size, 1)[0]
    r.back(held)
    var solved = not (start > 0.0)
    var least = start
    var most = 2 * numbers + 20
    var step = 0
    while step < most and not solved:  # driver-loop: over the steps of the solve
        var product = _turned(r, run, weights)
        r.copied(r.inner(way, product, numbers), size + 1, 1)
        var by = r.joined[OW_DIV](size, size + 1, 1)
        var back = r.joined[OW_MUL](by, minus, 1)
        r.step[OK_WITH, OW_AXPY](numbers, 2 * numbers, y, way, y, by)
        r.step[OK_WITH, OW_AXPY](numbers, 2 * numbers, residual, product, residual, back)
        r.step[TK_KM_SPREAD](numbers, 4 * numbers, residual, d, sums, over)
        var after = r.inner(residual, over, numbers)
        var turn = r.joined[OW_DIV](after, size, 1)
        r.step[OK_WITH, OW_AXPY](numbers, 2 * numbers, over, way, way, turn)
        r.copied(after, size, 1)
        var now = r.read(size, 2)
        r.back(held)
        step += 1
        if not (now[1] > 0.0):
            break  # (no curvature along the direction, or a number that is none)
        least = now[0]
        solved = least <= 1e-24 * start
    if not (least <= 1e-14 * start) and not solved:
        raise Error("ValueError: mojolearn." + who + ": the barycenter has no gradient here: the second derivative of the sum of the "
                    + "distances is not above 0 in every direction, or cannot be solved")
    r.copied(y, way, numbers)
    var first = 0
    while first < run.total:  # driver-loop: over the ranges of pairs in flight
        var count = min(run.most, run.total - first)
        _aligned(r, run, first, count)
        r.step[TK_BD_SEND](count * run.b.each(), 4 * count * run.b.each() * run.a.times, run.s, to_x, 0, weights, first)
        weights_pulled(r, run, way, first, count, to_w)
        first += count


def weights_pulled(mut r: TsRun, run: PairRun, way: Int, first: Int, count: Int, to: Int) raises:
    """Of each pair in flight the sum over its alignment of <its second series' number less the center's, the direction there>: what the
    pair's weight gets, to word to + its place on. The direction is over the masses (a mean), or the system's solution."""
    var held = r.mark()
    var times = run.a.times
    var parts = r.m.take_words(count * times)
    r.step[TK_BD_WEIGHT](count * times, 4 * count * times * run.b.times * run.a.d, run.s, way, parts, 0, first)
    r.copied(r.folded(parts, times, count), to + first, count)
    r.back(held)
