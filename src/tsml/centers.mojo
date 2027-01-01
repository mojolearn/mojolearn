# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""BARYCENTERS AND CLUSTERING OF TIME SERIES over tsml/pairs.mojo: one iteration, `settled`, which takes any number of centers and the
label of every series, is the barycenter of a set (one center, every label 0) and the second half of a round of k-means.

The euclidean distance of series of one length is the alignment that stays on the diagonal, a Sakoe-Chiba band of radius 0, and its
barycenter their mean: the same steps, no second body.

WHEN IT STOPS: the host reads the sum of the costs once an iteration and ends where it fell by less than the tolerance. CARE: the
descriptions are made once a fit; a center of k-means++ changes one fill, no upload. No state."""
from formats.list_words import OK_FILL_INTS, OK_FOLD, OK_LEAST, OK_WITH, OT_FOLD, OW_MUL
from randstreams.stream import rs_permutation_at, rs_stream
from tsml.pairs import PairRun, Warp, center_sums, centers_moved, pair_distances
from tsml.run import SeriesSet, TsRun
from tsml.words import TK_KM_COPY, TK_KM_DRAW, TK_KM_LENGTH, TK_KM_NEAREST


def settled(mut r: TsRun, run: PairRun, weights: Int, costs: Int, most: Int, stop: Float64, mut taken: Int) raises -> Float64:
    """The centers run.a moved until their series' weighted cost falls by less than `stop`, at most `most` times. Answers the cost at the
    centers it was given; `taken`: the moves made."""
    var held = r.mark()
    var start = 0.0
    var before = 0.0
    taken = 0
    while taken < most:  # driver-loop: over the iterations
        var sums = center_sums(r, run, weights, costs)
        var each = r.joined[OW_MUL](costs, weights, run.total)
        var total = r.folded(each, run.total)
        var cost = r.read(total, 1)[0]
        if taken == 0:
            start = cost
        elif not (before - cost >= stop):
            r.back(held)
            break
        centers_moved(r, run.a, sums)
        taken += 1
        before = cost
        r.back(held)
    return start


struct Clustered(Movable):
    """A clustering: its centers, every series' label, the mean cost and the rounds."""
    var centers: SeriesSet
    var labels: Int
    var inertia: Float64
    var rounds: Int

    def __init__(out self, centers: SeriesSet, labels: Int, inertia: Float64, rounds: Int):
        self.centers = centers
        self.labels = labels
        self.inertia = inertia
        self.rounds = rounds


def _begun(mut r: TsRun, x: SeriesSet, run: PairRun, labels: Int, costs: Int, soft: Bool, plus: Bool, seed: Int, turn: Int) raises:
    """The centers run.a at series of x: drawn one by one by the squares of their distances to the nearest center so far (k-means++), or k
    different ones."""
    var k = run.a.count
    var places: Int
    if not plus:
        var drawn = List[Int]()
        for c in range(k):  # small-loop(the centers)
            drawn.append(Int(rs_permutation_at(rs_stream(UInt64(seed), UInt64(1 + turn)), UInt64(x.count), UInt64(c))))
        places = r.table(drawn)
    else:
        places = r.m.take_ints(k)
    var near = r.filled(x.count, 1.0)
    var runs = (x.count + OT_FOLD - 1) // OT_FOLD
    var sums = r.m.take_words(runs)
    for c in range(k):  # driver-loop: over the centers
        if plus:
            r.step[OK_FOLD](runs, x.count, near, x.count, sums)
            r.step[TK_KM_DRAW](1, runs + OT_FOLD, near, x.count, sums, seed, turn * k + c, places + c)
        r.step[TK_KM_LENGTH](1, 1, x.lengths, run.a.lengths + c, places + c)
        r.step[TK_KM_COPY](x.each(), x.each(), x.at, run.a.at + c * x.each(), x.each(), places + c)
        if not plus or c == k - 1:
            continue
        if c == 0:
            r.fill(near, x.count, 1.7976931348623157e308)
        r.step[OK_FILL_INTS](x.count, x.count, labels, c)
        pair_distances(r, run, costs)
        if soft:
            r.step[TK_KM_NEAREST, 1](x.count, x.count, near, costs)
        else:
            r.step[TK_KM_NEAREST](x.count, x.count, near, costs)


def assigned(mut r: TsRun, across: PairRun, labels: Int) raises -> Int:
    """Every series' nearest center, the first of equal ones, to int `labels` on; the distances, (series, centers): their word."""
    var apart = r.m.take_words(across.total)
    pair_distances(r, across, apart)
    r.step[OK_LEAST](across.a.count, across.total, apart, 0, labels, across.b.count)
    return apart


def clustered(mut r: TsRun, x: SeriesSet, w: Warp, k: Int, given: Int, given_lengths: Int, plus: Bool, rounds: Int, moves: Int,
              stop: Float64, tries: Int, seed: Int) raises -> Clustered:
    """k-means of the series x under the distance w: `tries` starts, the best kept. given: the word of centers to begin from, of x's shape a
    center, and their lengths; or -1."""
    var n = x.count
    var centers = SeriesSet(r.m.take_words(k * x.each()), k, x.times, x.d, r.m.take_ints(k))
    var best = SeriesSet(r.m.take_words(k * x.each()), k, x.times, x.d, r.m.take_ints(k))
    var labels = r.m.take_ints(n)
    var best_labels = r.m.take_ints(n)
    var costs = r.m.take_words(n)
    var weights = r.filled(n, 1.0)
    var own = PairRun(r, centers, x, w, labels, True, x.times * (x.d + 1))
    var across = PairRun(r, x, centers, w, -1, False, 0)
    var found = Clustered(best, best_labels, 0.0, 0)
    var held = r.mark()
    for turn in range(tries):  # driver-loop: over the starts
        if given >= 0:
            r.copied(given, centers.at, k * x.each())
            _copied_ints(r, given_lengths, centers.lengths, k)
        else:
            _begun(r, x, own, labels, costs, w.soft, plus, seed, turn)
        var before = 0.0
        var taken = 0
        while taken < rounds:  # driver-loop: over the rounds
            r.back(held)
            _ = assigned(r, across, labels)
            var made = 0
            var inertia = settled(r, own, weights, costs, moves, stop, made) / Float64(n)
            taken += 1
            if taken > 1 and abs(before - inertia) < stop:
                break
            before = inertia
        r.back(held)
        _ = assigned(r, across, labels)
        pair_distances(r, own, costs, True)
        var total = r.folded(costs, n)
        var inertia = r.read(total, 1)[0] / Float64(n)
        if turn == 0 or inertia < found.inertia:
            r.copied(centers.at, best.at, k * x.each())
            _copied_ints(r, centers.lengths, best.lengths, k)
            _copied_ints(r, labels, best_labels, n)
            found.inertia = inertia
            found.rounds = taken
        r.back(held)
    return found^


def _copied_ints(mut r: TsRun, at: Int, to: Int, count: Int) raises:
    """`count` ints from `at` on to `to` on, by the places 0, 1, .. that TK_KM_LENGTH reads (bit 1: the item's own)."""
    r.step[TK_KM_LENGTH, 1](count, count, at, to)
