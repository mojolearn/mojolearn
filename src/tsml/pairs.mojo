# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ALIGNMENTS OF MANY PAIRS OF SERIES, over tsml/dp_cells.mojo: their distances, their alignments, the gradient of the distances, and
the centers that alignments make.

A RUN OF PAIRS is every series of one set against every one of another, or a second set's series each against the one its label names.
The pairs that fit in ROOM words are in flight together (a number of them that depends on the shapes alone, so the sums over pairs have
one order on every column), and every front of their tiles is one launch. The host loops over the fronts and the launches' ranges; it
waits for nothing here.

CENTERS. A center z of the series x_i with the weights w_i is made better by taking, at each of its times, the mean of the numbers
aligned with it, each with its share of the alignment and its weight. With the best alignments that is DTW barycenter averaging (Petitjean,
Ketterlin and Gancarski 2011). With the expected ones it is the majorize-minimize step of the soft-DTW barycenter: soft-DTW is the least
over the distributions q of alignments of E_q[cost] - gamma entropy(q), so at the q of the present z the expected cost, a quadratic in
z, lies above it and touches it there, and its least is this mean. Neither step raises the sum of the costs.

CARE: one description a run; a mark and a return give a range's room to the next. No state."""
from formats.list_words import OK_WITH, OW_ADD
from tsml.run import SeriesSet, TsRun
from tsml.words import (
    SH_RUN, TB_GAK, TB_KEEP, TB_SIDE, TB_SOFT, TILE, TK_ALIGNED, TK_BACK, TK_BD_ALONG, TK_BD_BACK, TK_BLOCK, TK_CENTER, TK_CHAIN, TK_CLUSTER,
    TK_ENDS, TK_GATHER, TK_PULL, TK_WALK, TQ_A, TQ_ALONG, TQ_B, TQ_BAND, TQ_BENT, TQ_CORNERS, TQ_D, TQ_E, TQ_GAMMA, TQ_H, TQ_IA, TQ_K, TQ_LA, TQ_LAST, TQ_LB, TQ_M, TQ_NB,
    TQ_PULLED, TQ_RADIUS, TQ_SA, TQ_SB, TQ_SLOPE, TQ_TILES, TQ_V, TQ_WAY, TQ_WORDS, TQ_WP,
)

#: the 64-bit words the pairs in flight may take
comptime ROOM = 1 << 25


struct Warp(ImplicitlyCopyable, Movable):
    """Which distance: soft or not, the kernel's local cost or not, their numbers and the band."""
    var soft: Bool
    var gak: Bool
    var gamma: Float64
    var scale: Float64
    var band: Int
    var radius: Int
    var slope: Float64

    def __init__(out self, soft: Bool = False, gak: Bool = False, gamma: Float64 = 1.0, scale: Float64 = 1.0, band: Int = 0,
                 radius: Int = 0, slope: Float64 = 1.0):
        self.soft = soft
        self.gak = gak
        self.gamma = gamma
        self.scale = scale
        self.band = band
        self.radius = radius
        self.slope = slope


def _tiles(times: Int) -> Int:
    return (times + TILE - 1) // TILE


def _warped[KIND: Int, MORE: Int = 0](mut r: TsRun, w: Warp, count: Int, work: Int, a0: Int, a1: Int = 0, a2: Int = 0, a3: Int = 0,
                                      a4: Int = 0) raises:
    """A step in the distance's own form."""
    if w.gak:
        r.step[KIND, TB_SOFT + TB_GAK + MORE](count, work, a0, a1, a2, a3, a4)
    elif w.soft:
        r.step[KIND, TB_SOFT + MORE](count, work, a0, a1, a2, a3, a4)
    else:
        r.step[KIND, MORE](count, work, a0, a1, a2, a3, a4)


struct PairRun(Movable):
    """A run of pairs laid out (module note)."""
    var a: SeriesSet
    var b: SeriesSet
    var w: Warp
    var s: Int          # the description
    var q: List[Int]    # and the host's copy
    var total: Int
    var most: Int       # the pairs in flight
    var kept: Bool

    def __init__(out self, mut r: TsRun, a: SeriesSet, b: SeriesSet, w: Warp, labels: Int, kept: Bool, pulled: Int, way: Int = -1) raises:
        """Pairs of every a with every b, or (labels not -1) of each b with the a that its int there names. `kept`: every cell is kept,
        for the alignments; `pulled`: the words a pair has beside them for its gradient or its aligned numbers; `way`: the word of a
        direction of a's shape along which a soft distance's alignments are moved (`moved_along`), which needs two cells more a cell."""
        self.a = a
        self.b = b
        self.w = w
        self.kept = kept
        self.total = b.count if labels >= 0 else a.count * b.count
        var ta = _tiles(a.times)
        var tb = _tiles(b.times)
        var corners = ta + tb + 1
        var cells = a.times * b.times if kept else 0
        var moved = cells if way >= 0 else 0
        var each = a.times + b.times + corners + 2 + 2 * cells + 2 * moved + pulled
        self.most = max(1, min(self.total, ROOM // each))
        self.q = List[Int](length=TQ_WORDS, fill=0)
        self.q[TQ_A] = a.at
        self.q[TQ_SA] = a.times
        self.q[TQ_LA] = a.lengths
        self.q[TQ_B] = b.at
        self.q[TQ_SB] = b.times
        self.q[TQ_LB] = b.lengths
        self.q[TQ_D] = a.d
        self.q[TQ_NB] = b.count
        self.q[TQ_TILES] = ta
        self.q[TQ_CORNERS] = corners
        self.q[TQ_BAND] = w.band
        self.q[TQ_RADIUS] = w.radius
        self.q[TQ_H] = r.m.take_words(self.most * b.times)
        self.q[TQ_V] = r.m.take_words(self.most * a.times)
        self.q[TQ_K] = r.m.take_words(self.most * corners)
        self.q[TQ_LAST] = r.m.take_words(self.most)
        self.q[TQ_WP] = r.m.take_words(self.most)
        self.q[TQ_M] = r.m.take_words(self.most * cells)
        self.q[TQ_E] = r.m.take_words(self.most * cells)
        self.q[TQ_PULLED] = r.m.take_words(self.most * pulled)
        self.q[TQ_WAY] = way
        self.q[TQ_ALONG] = r.m.take_words(self.most * moved)
        self.q[TQ_BENT] = r.m.take_words(self.most * moved)
        self.q[TQ_GAMMA] = r.numbers([w.gamma, 1.0 / w.gamma, w.scale, w.slope, 1.0 / w.slope])
        self.q[TQ_SLOPE] = self.q[TQ_GAMMA] + 3
        # (an index that is none is written as the description's -1, which `table` takes as it takes any int32)
        self.q[TQ_IA] = labels
        self.s = _described(r, self.q)

    def _cell_work(self) -> Int:
        return 3 * self.a.d + (400 if self.w.soft else 10)

    def fronts(self, mut r: TsRun, first: Int, count: Int) raises:
        """The recurrence of pairs first .. first + count - 1, at most `most`: their last cells in the slots 0 .. count - 1."""
        var ta = _tiles(self.a.times)
        var tb = _tiles(self.b.times)
        for g in range(ta + tb - 1):  # driver-loop: over the fronts of tiles
            var low = max(0, g - tb + 1)
            var here = min(g, ta - 1) - low + 1
            var work = count * here * TILE * TILE * self._cell_work()
            if self.kept:
                _warped[TK_BLOCK, TB_KEEP](r, self.w, count * here, work, self.s, g, low, here, first)
            else:
                _warped[TK_BLOCK](r, self.w, count * here, work, self.s, g, low, here, first)

    def alignments(self, mut r: TsRun, first: Int, count: Int, ties: Bool = False) raises:
        """After `fronts`: the expected alignments of a soft distance, the best ones of the other (`ties`: a pair with two raises the
        flag TF_TIED)."""
        if not self.w.soft:
            r.fill(self.q[TQ_E], count * self.a.times * self.b.times, 0.0)
            if ties:
                r.step[TK_WALK, 2](count, 10 * count * (self.a.times + self.b.times), self.s, 0, 0, 0, first)
            else:
                r.step[TK_WALK](count, 10 * count * (self.a.times + self.b.times), self.s, 0, 0, 0, first)
            return
        var ta = _tiles(self.a.times)
        var tb = _tiles(self.b.times)
        for g in range(ta + tb - 2, -1, -1):  # driver-loop: over the fronts of tiles, backward
            var low = max(0, g - tb + 1)
            var here = min(g, ta - 1) - low + 1
            # (three weights a cell, and the kernel's own cost beside them: dp_cells.mojo WHAT A GRADIENT COSTS)
            _warped[TK_BACK](r, self.w, count * here, (1 if self.w.gak else 3) * count * here * TILE * TILE * self._cell_work(), self.s, g,
                             low, here, first)

    def walked(self, mut r: TsRun, steps: Int, room: Int, count: Int) raises:
        """After `fronts` of one pair: the steps of its best alignment, pairs of ints that end at the end of the `room` pairs at int `steps`,
        and how many to int `count`."""
        r.fill(self.q[TQ_E], self.a.times * self.b.times, 0.0)
        r.step[TK_WALK, 1](1, 10 * (self.a.times + self.b.times), self.s, steps, room, count, 0)

    def moved_along(self, mut r: TsRun, first: Int, count: Int) raises:
        """After `alignments` of a soft distance, on a run with a direction: how every cell and every share moves along it
        (tsml/bend_cells.mojo), forward over the fronts and back."""
        var ta = _tiles(self.a.times)
        var tb = _tiles(self.b.times)
        var work = 3 * count * TILE * TILE * self._cell_work()
        for g in range(ta + tb - 1):  # driver-loop: over the fronts of tiles
            var low = max(0, g - tb + 1)
            var here = min(g, ta - 1) - low + 1
            r.step[TK_BD_ALONG](count * here, here * work, self.s, g, low, here, first)
        for g in range(ta + tb - 2, -1, -1):  # driver-loop: over the fronts of tiles, backward
            var low = max(0, g - tb + 1)
            var here = min(g, ta - 1) - low + 1
            r.step[TK_BD_BACK](count * here, here * work, self.s, g, low, here, first)

    def shares(self) -> Int:
        """The slots' alignments."""
        return self.q[TQ_E]

    def last(self) -> Int:
        """The slots' last cells."""
        return self.q[TQ_LAST]


def _described(mut r: TsRun, q: List[Int]) raises -> Int:
    """A description that may hold -1."""
    var words = List[Int32](capacity=len(q))
    for k in range(len(q)):  # small-loop(a description's numbers)
        words.append(Int32(q[k]))
    return r.m.put_ints(words)


def pair_distances(mut r: TsRun, run: PairRun, to: Int, raw: Bool = False) raises:
    """Every pair's distance (`raw`: its last cell itself) to word `to` on."""
    var first = 0
    while first < run.total:  # driver-loop: over the ranges of pairs in flight
        var count = min(run.most, run.total - first)
        run.fronts(r, first, count)
        if raw:
            r.copied(run.last(), to + first, count)
        else:
            _warped[TK_ENDS](r, run.w, count, 100 * count, run.s, to + first)
        first += count


def pair_gradients(mut r: TsRun, run: PairRun, given: Int, grad_a: Int, grad_b: Int, raw: Bool = False) raises:
    """Added to grad_a and grad_b (-1: not asked), of the sets' shapes: what the sets get of the distances' gradient at word `given` (`raw`:
    of the last cells'). The run keeps its cells, and `pulled` is the numbers of the longer series. Of a labelled run grad_b alone."""
    var first = 0
    while first < run.total:  # driver-loop: over the ranges of pairs in flight
        var count = min(run.most, run.total - first)
        run.fronts(r, first, count)
        run.alignments(r, first, count)
        if raw:
            r.step[TK_CHAIN, TB_KEEP](count, count, run.s, given + first)
        else:
            _warped[TK_CHAIN](r, run.w, count, 100 * count, run.s, given + first)
        var cells = count * run.a.times * run.b.times * (4 * run.a.d + (200 if run.w.gak else 2))
        if grad_a >= 0:
            _warped[TK_PULL](r, run.w, count * run.a.times, cells, run.s, run.a.times, 0, 0, first)
            r.step[TK_GATHER](run.a.count * run.a.each(), count * run.a.each(), run.s, grad_a, run.a.each(), count, first)
        if grad_b >= 0:
            _warped[TK_PULL, TB_SIDE](r, run.w, count * run.b.times, cells, run.s, run.b.times, 0, 0, first)
            r.step[TK_GATHER, TB_SIDE](run.b.count * run.b.each(), count * run.b.each(), run.s, grad_b, run.b.each(), count, first)
        first += count


def center_sums(mut r: TsRun, run: PairRun, weights: Int, costs: Int, ties: Bool = False) raises -> Int:
    """Of a run of labelled series, a the centers: for every center and time the sums of the aligned numbers and, after them, their mass,
    (centers, times, d + 1): their word. Every series' last cell to `costs` on. `ties`: as `PairRun.alignments`."""
    var numbers = run.a.count * run.a.times * (run.a.d + 1)
    var sums = r.filled(numbers, 0.0)
    var held = r.mark()
    var first = 0
    while first < run.total:  # driver-loop: over the ranges of pairs in flight
        var count = min(run.most, run.total - first)
        run.fronts(r, first, count)
        r.copied(run.last(), costs + first, count)
        run.alignments(r, first, count, ties)
        r.step[TK_ALIGNED](count * run.a.times, 3 * count * run.a.times * run.b.times * (run.a.d + 1), run.s, weights, 0, 0, first)
        by_center(r, run, first, count, sums)
        r.back(held)
        first += count
    return sums


def by_center(mut r: TsRun, run: PairRun, first: Int, count: Int, sums: Int) raises:
    """Added to the sums of the centers, (centers, times, d + 1) at word `sums`: the numbers that the pairs in flight hold for them."""
    var numbers = run.a.count * run.a.times * (run.a.d + 1)
    var runs = (count + SH_RUN - 1) // SH_RUN
    var parts = r.m.take_words(numbers * runs)
    r.step[TK_CLUSTER](numbers * runs, 2 * numbers * count, run.s, parts, runs, count, first)
    var made = r.folded(parts, runs, numbers)
    r.step[OK_WITH, OW_ADD](numbers, numbers, sums, made, sums)


def centers_moved(mut r: TsRun, centers: SeriesSet, sums: Int) raises:
    """Every center to the mean of what is aligned with it; a time nothing is aligned with stays."""
    var numbers = centers.count * centers.each()
    r.step[TK_CENTER](numbers, 4 * numbers, sums, centers.at, centers.d)
