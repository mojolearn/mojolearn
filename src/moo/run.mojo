# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DRIVERS of mojolearn.moo's functions, the same on every column: each lays its words out, loads the arrays where they lie, runs its launches
(moo/cells.mojo) and leaves the answers where the caller keeps them. What comes home: of the fronts two numbers a batch of rounds (how many
members have no rank, how many fronts there are), which decide whether another batch is needed; of every other function nothing.

A launch's units are independent; no loop here is over a row. State: none."""
from core.d64_words import dw
from core.device_lent import lent_home_counted
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn
from moo.box_body import moo_box_count
from moo.volume_cells import moo_face_slots, moo_face_work
from moo.words import (
    MC_ARRANGE, MC_ASCEND, MC_ASTRAY, MC_BOUNDS, MC_BOX, MC_BROKEN, MC_CROWD, MC_CROWD_ENDS, MC_CROWD_PULL, MC_DIRECTION, MC_EDGE_PULL, MC_ENDS,
    MC_FACE, MC_FACE_PULL, MC_FILL, MC_FOLD, MC_FOLDED, MC_GAP, MC_MASK, MC_NEAREST, MC_NEAR_PULL, MC_RANK, MC_SCALAR, MC_SCALAR_PULL, MC_SLAB,
    MC_SPREAD, MC_SPREAD_PULL, MC_TAKE, MC_TALLIED, MC_TALLY, ME_LEN, MG_LEN, MK_ASF, MK_EPSILON, MK_PBI, MK_TCHEBYCHEFF, MK_WEIGHTED_SUM, MOO_UNSET,
    MS_LEN, MU_ASTRAY, MU_GAPS, MU_LEN, MU_SIGNS, MU_SPREAD, moo_runs,
)

# ---- the indicators
comptime IN_GD = 0
comptime IN_GD_PLUS = 1
comptime IN_IGD = 2
comptime IN_IGD_PLUS = 3
comptime IN_SPREAD = 4


struct MooArray(ImplicitlyCopyable, Movable):
    """An array of numbers where it lies (address 0: none). `wide`: 64-bit words."""

    var address: Int
    var wide: Bool
    var there: Bool

    def __init__(out self, address: Int = 0, wide: Bool = True, there: Bool = False):
        self.address = address
        self.wide = wide
        self.there = there


struct MooPlan(Movable):
    """The words of a call given out so far."""

    var total: Int

    def __init__(out self):
        self.total = 0

    def room(mut self, count: Int) -> Int:
        var at = self.total
        self.total += max(count, 0)
        return at


@always_inline
def moo_load[C: WordColumn](mut c: C, at: Int, x: MooArray, count: Int) raises:
    c.load(at, x.address, count, x.wide, x.there)


@always_inline
def moo_give[C: WordColumn](mut c: C, at: Int, count: Int, to: MooArray) raises:
    c.give(at, count, to.address, to.wide, to.there)


# ---------------------------------------------------------------- the fronts


struct MooFronts(Movable):
    """Where the ranks of a set of members stand (or another whole number each that rounds give them: `settle`), and how many rounds the last set
    took."""

    var ranks: Int    # two runs of a rank a member, a round's and the one's before
    var tallies: Int
    var members: Int  # the most of any set
    var side: Int     # the run that holds the ranks
    var rounds: Int
    var fronts: Int

    def __init__(out self, mut plan: MooPlan, members: Int):
        self.ranks = plan.room(2 * members)
        self.tallies = plan.room(2 * moo_runs(members) + 2)
        self.members = members
        self.side = 0
        self.rounds = 4
        self.fronts = 0

    def at(self) -> Int:
        return self.ranks + self.side * self.members

    def find[C: WordColumn](mut self, mut c: C, n: Int, m: Int, wide: Int, rows: Int, scores: Int, wanted: Int) raises:
        """The fronts of n members, at least until `wanted` have a rank."""
        self.settle[C, MC_RANK](c, n, 0, 2 * n * m, QuadArgs(n, m, wide, rows, scores), wanted)

    def settle[C: WordColumn, CELL: Int](mut self, mut c: C, n: Int, slots: Int, work: Int, var a: QuadArgs, wanted: Int) raises:
        """Rounds of the launch CELL, each of which reads what the one before it gave n members (i5) and gives its own (i6), i7 the round's number,
        at least until `wanted` of them have something. Rounds are asked for as many at a time as the set before needed, so a population, whose
        fronts change little from one generation to the next, costs one read a generation."""
        self.side = 0
        c.run[MC_FILL](n, 0, 0, 1, QuadArgs(self.ranks, -1))
        var runs = moo_runs(n)
        var done = self.tallies + 2 * runs
        var round = 0
        var batch = self.rounds
        while True:  # driver-loop: over batches of rounds
            for _ in range(batch):  # driver-loop: over the rounds, each of which needs the ones before it
                a.i5 = self.at()
                a.i6 = self.ranks + (1 - self.side) * self.members
                a.i7 = round
                c.run[CELL](n, slots, 0, work, a)
                self.side = 1 - self.side
                round += 1
            c.run[MC_TALLY](runs, 0, 0, 256, QuadArgs(self.at(), n, self.tallies))
            c.run[MC_TALLIED](1, 0, 0, 2 * runs, QuadArgs(self.tallies, runs, done))
            comptime if not MEMBER_ROUTE_COLUMN_HOST:
                lent_home_counted()
            var words = c.take(done, 2)
            self.fronts = Int(words[1])
            if n - Int(words[0]) >= wanted:
                break
            batch = round  # (as many again)
        self.rounds = max(self.fronts, 1) if CELL == MC_RANK else round


def moo_sort_on[C: WordColumn](f: MooArray, n: Int, m: Int, broken: MooArray, to: MooArray) raises -> Int:
    """The rank of each row, at `to`; how many fronts there are."""
    var plan = MooPlan()
    var rows = plan.room(n * m)
    var given = plan.room(n)
    var scores = plan.room(n * MS_LEN)
    var fronts = MooFronts(plan, n)
    var c = C(plan.total, 1)
    moo_load(c, rows, f, n * m)
    var judged = broken.address != 0
    if judged:
        moo_load(c, given, broken, n)
        c.run[MC_BROKEN](n, 0, 0, 4, QuadArgs(given, 1, 0, scores, 0))
    fronts.find(c, n, m, m, rows, scores if judged else -1, n)
    moo_give(c, fronts.at(), n, to)
    c.finish()
    return fronts.fronts


def moo_mask_on[C: WordColumn](y: MooArray, n: Int, m: Int, largest: Bool, once: Bool, to: MooArray) raises:
    var plan = MooPlan()
    var rows = plan.room(n * m)
    var made = plan.room(n)
    var c = C(plan.total, 1)
    moo_load(c, rows, y, n * m)
    c.run[MC_MASK](n, 0, 0, 2 * n * m, QuadArgs(n, m, m, rows, made, 1 if once else 0, 1 if largest else 0))
    moo_give(c, made, n, to)
    c.finish()


def moo_crowding_on[C: WordColumn](f: MooArray, n: Int, m: Int, rank: MooArray, once: Bool, seed: MooArray, to: MooArray) raises:
    """The crowding distance of each row among those of its rank (none given: of all); or, `seed` being given, its pull in the rows."""
    var plan = MooPlan()
    var rows = plan.room(n * m)
    var ranks = plan.room(n)
    var pulls = seed.address != 0
    var seeds = plan.room(n if pulls else 0)
    var places = plan.room(4 * n * m if pulls else 0)
    var made = plan.room(n * m if pulls else n)
    var c = C(plan.total, 1)
    moo_load(c, rows, f, n * m)
    var ranked = rank.address != 0
    moo_load(c, ranks, rank, n)
    var which = ranks if ranked else -1
    var twins = 1 if once else 0
    if pulls:
        moo_load(c, seeds, seed, n)
        c.run[MC_CROWD_ENDS](n, 0, 0, 8 * n * m, QuadArgs(n, m, m, rows, which, places, twins))
        c.run[MC_CROWD_PULL](n * m, 0, 0, 4 * n, QuadArgs(n, m, rows, places, seeds, made))
    else:
        c.run[MC_CROWD](n, 0, 0, 8 * n * m, QuadArgs(n, m, m, rows, which, made, 1, twins))
    moo_give(c, made, n * m if pulls else n, to)
    c.finish()


# ---------------------------------------------------------------- the volume


def moo_volume_on[C: WordColumn](f: MooArray, n: Int, m: Int, bound: MooArray, largest: Bool, seed: MooArray, to: MooArray, to_bound: MooArray) raises:
    """The hypervolume, one number at `to`; or, `seed` being given, its pull in the n rows at `to` and in the reference point at `to_bound`."""
    var pulls = seed.address != 0
    var kinds = m if pulls else 1     # the objectives whose faces are asked: every one, or the last
    var first = 0 if pulls else m - 1
    var turned = 1 if largest else 0
    var plan = MooPlan()
    var rows = plan.room(n * m)
    var r = plan.room(m)
    var arranged = plan.room(kinds * n * m)
    var bounds = plan.room(kinds * m)
    var origins = plan.room(kinds * n)
    var faces = plan.room(kinds * n)
    var runs = moo_runs(n)
    var sums = plan.room(kinds * runs)
    var made = plan.room(n * m)
    var folded = plan.room(m)
    var one = plan.room(1)
    var c = C(plan.total, 1)
    moo_load(c, rows, f, n * m)
    moo_load(c, r, bound, m)
    c.run[MC_ARRANGE](kinds * n, 0, 0, 4 * n + 4 * m, QuadArgs(rows, n, m, r, turned, arranged, first, origins))
    c.run[MC_BOUNDS](kinds * m, 0, 0, 2, QuadArgs(m, r, turned, bounds, first))
    c.run[MC_FACE](kinds * n, moo_face_slots(n, m), 0, moo_face_work(n, m), QuadArgs(arranged, n, m, bounds, faces))
    if not pulls:
        c.run[MC_SLAB](n, 0, 0, 2, QuadArgs(arranged, n, m, bounds, faces, made))
        c.run[MC_FOLD](runs, 0, 0, 256, QuadArgs(made, 1, n, sums))
        c.run[MC_FOLDED](1, 0, 0, runs, QuadArgs(sums, runs, folded, -1, 0))
        moo_give(c, folded, 1, to)
    else:
        moo_load(c, one, seed, 1)
        c.run[MC_FACE_PULL](m * n, 0, 0, 4, QuadArgs(n, m, origins, faces, one, turned, made, arranged, bounds))
        moo_give(c, made, n * m, to)
        c.run[MC_EDGE_PULL](m * n, 0, 0, 4, QuadArgs(n, m, faces, made, arranged, bounds, turned))
        c.run[MC_FOLD](m * runs, 0, 0, 256, QuadArgs(made, m, n, sums))
        c.run[MC_FOLDED](m, 0, 0, runs, QuadArgs(sums, runs, folded, one, 0))
        moo_give(c, folded, m, to_bound)
    c.finish()


# ---------------------------------------------------------------- the indicators


def moo_indicator_on[C: WordColumn](which: Int, f: MooArray, n: Int, front: MooArray, k: Int, m: Int, seed: MooArray, to: MooArray,
                                  to_front: MooArray) raises:
    """A distance indicator of n rows to a front of k, one number at `to`; or its pull in both."""
    var inverted = which >= IN_IGD
    var plus = which == IN_GD_PLUS or which == IN_IGD_PLUS
    var pulls = seed.address != 0
    var count = k if inverted else n  # the rows that look for their nearest
    var kept = n if inverted else k
    var plan = MooPlan()
    var rows = plan.room(n * m)
    var pf = plan.room(k * m)
    var gaps = plan.room(count)
    var places = plan.room(count)
    var runs = moo_runs(count)
    var sums = plan.room(runs)
    var factor = plan.room(1)
    var value = plan.room(1)
    var made = plan.room(max(n, k) * m if pulls else 0)
    var c = C(plan.total, 1)
    moo_load(c, rows, f, n * m)
    moo_load(c, pf, front, k * m)
    var looks = pf if inverted else rows
    var others = rows if inverted else pf
    if plus:
        c.run[MC_NEAREST, 1](count, 0, 0, 4 * kept * m, QuadArgs(looks, others, kept, m, gaps, places, 1 if inverted else 0))
    else:
        c.run[MC_NEAREST](count, 0, 0, 4 * kept * m, QuadArgs(looks, others, kept, m, gaps, places, 0))
    if not pulls:
        c.run[MC_FOLD](runs, 0, 0, 256, QuadArgs(gaps, 1, count, sums))
        c.run[MC_FOLDED](1, 0, 0, runs, QuadArgs(sums, runs, value, -1, count))
        moo_give(c, value, 1, to)
        c.finish()
        return
    # the slope of every distance is the seed over their count
    moo_load(c, factor, seed, 1)
    c.run[MC_FOLDED](1, 0, 0, 1, QuadArgs(factor, 1, value, -1, count))
    for side in range(2):  # small-loop(the points, the front)
        var mine = rows if side == 0 else pf
        var theirs = pf if side == 0 else rows
        var own = n if side == 0 else k
        var looked = 0 if (side == 1) == inverted else count
        var a = QuadArgs(mine, theirs, m, gaps, places, value, made, looked, side)
        if plus:
            c.run[MC_NEAR_PULL, 1](own * m, 0, 0, 4 * max(looked, 1), a)
        else:
            c.run[MC_NEAR_PULL](own * m, 0, 0, 4 * max(looked, 1), a)
        moo_give(c, made, own * m, to if side == 0 else to_front)
    c.finish()


def moo_spread_on[C: WordColumn](f: MooArray, n: Int, front: MooArray, k: Int, seed: MooArray, to: MooArray) raises:
    """The spread of n rows of two objectives, one number at `to`; or its pull in the rows."""
    var pulls = seed.address != 0
    var plan = MooPlan()
    var rows = plan.room(2 * n)
    var pf = plan.room(2 * k)
    var gaps = plan.room(3 * n)
    var ends = plan.room(ME_LEN)
    var totals = plan.room(MU_LEN)
    var astray = plan.room(2 * n)
    var runs = moo_runs(n)
    var sums = plan.room(2 * runs)
    var one = plan.room(1)
    var made = plan.room(2 * n if pulls else 0)
    var c = C(plan.total, 1)
    moo_load(c, rows, f, 2 * n)
    moo_load(c, pf, front, 2 * k)
    c.run[MC_GAP](n, 0, 0, 4 * n, QuadArgs(rows, n, gaps))
    c.run[MC_ENDS](1, 0, 0, 2 * (n + k), QuadArgs(rows, n, pf, k, gaps, ends))
    c.run[MC_FOLD](runs, 0, 0, 256, QuadArgs(gaps + 1, 3, n, sums))
    c.run[MC_FOLDED](1, 0, 0, runs, QuadArgs(sums, runs, totals + MU_GAPS, -1, 0))
    c.run[MC_ASTRAY](n, 0, 0, 4, QuadArgs(gaps, n, totals, astray))
    c.run[MC_FOLD](2 * runs, 0, 0, 256, QuadArgs(astray, 2, n, sums))
    c.run[MC_FOLDED](2, 0, 0, runs, QuadArgs(sums, runs, totals + MU_ASTRAY, -1, 0))
    c.run[MC_SPREAD](1, 0, 0, 8, QuadArgs(ends, totals))
    if pulls:
        moo_load(c, one, seed, 1)
        c.run[MC_SPREAD_PULL](2 * n, 0, 0, 40, QuadArgs(rows, n, gaps, ends, pf, totals, one, made))
        moo_give(c, made, 2 * n, to)
    else:
        moo_give(c, totals + MU_SPREAD, 1, to)
    c.finish()


# ---------------------------------------------------------------- the scalarizations


def _scalar[C: WordColumn, CELL: Int](mut c: C, kind: Int, n: Int, m: Int, a: QuadArgs) raises:
    """The launch of the scalarization `kind`."""
    if kind == MK_WEIGHTED_SUM:
        c.run[CELL, MK_WEIGHTED_SUM](n, 0, 0, 8 * m, a)
    elif kind == MK_TCHEBYCHEFF:
        c.run[CELL, MK_TCHEBYCHEFF](n, 0, 0, 8 * m, a)
    elif kind == MK_PBI:
        c.run[CELL, MK_PBI](n, 0, 0, 16 * m, a)
    elif kind == MK_ASF:
        c.run[CELL, MK_ASF](n, 0, 0, 16 * m, a)
    else:
        c.run[CELL, MK_EPSILON](n, 0, 0, 8 * m, a)


def moo_scalarize_on[C: WordColumn](kind: Int, f: MooArray, n: Int, m: Int, weights: MooArray, point: MooArray, var settings: List[UInt64],
                                  seed: MooArray, to: MooArray, to_weights: MooArray, to_point: MooArray) raises:
    """One number a row, at `to`; or the pull in the rows, in the weights and in the point."""
    var pulls = seed.address != 0
    var plan = MooPlan()
    var rows = plan.room(n * m)
    var wt = plan.room(m)
    var z = plan.room(m)
    var g = plan.room(MG_LEN)
    var seeds = plan.room(n)
    var made = plan.room(3 * n * m if pulls else n)
    var runs = moo_runs(n)
    var sums = plan.room(2 * m * runs)
    var folded = plan.room(2 * m)
    var own = plan.room(n * m if pulls else 0)
    var c = C(plan.total, 1)
    moo_load(c, rows, f, n * m)
    moo_load(c, wt, weights, m)
    moo_load(c, z, point, m)
    c.put(g, settings^)
    var at = z if point.address != 0 else -1
    if not pulls:
        _scalar[C, MC_SCALAR](c, kind, n, m, QuadArgs(rows, m, wt, at, g, made))
        moo_give(c, made, n, to)
        c.finish()
        return
    moo_load(c, seeds, seed, n)
    _scalar[C, MC_SCALAR_PULL](c, kind, n, m, QuadArgs(rows, m, wt, at, g, made, seeds))
    c.run[MC_TAKE](n * m, 0, 0, 1, QuadArgs(made, 3 * m, 0, m, own))
    moo_give(c, own, n * m, to)
    c.run[MC_FOLD](2 * m * runs, 0, 0, 256, QuadArgs(made + m, 3 * m, n, sums))
    c.run[MC_FOLDED](2 * m, 0, 0, runs, QuadArgs(sums, runs, folded, -1, 0))
    moo_give(c, folded, m, to_weights)
    if point.address != 0:
        moo_give(c, folded + m, m, to_point)
    c.finish()


# ---------------------------------------------------------------- directions and boxes


def moo_directions_on[C: WordColumn](m: Int, partitions: Int, rows: Int, scaled: Bool, scaling: Float64, to: MooArray) raises:
    var plan = MooPlan()
    var made = plan.room(rows * m)
    var factor = plan.room(1)
    var c = C(plan.total, 1)
    c.put(factor, List[UInt64](length=1, fill=dw(scaling)))
    c.run[MC_DIRECTION](rows, 0, 0, 4 * m * (partitions + m), QuadArgs(made, m, partitions, factor if scaled else -1))
    moo_give(c, made, rows * m, to)
    c.finish()


def moo_boxes_on[C: WordColumn](y: MooArray, n: Int, m: Int, bound: MooArray, to: MooArray) raises:
    """The boxes of the region that no row dominates, the largest sought: (2, boxes, M) numbers at `to`."""
    var boxes = moo_box_count(n, m, 1 << 24)
    var plan = MooPlan()
    var rows = plan.room(n * m)
    var r = plan.room(m)
    var ascending = plan.room((m - 1) * n)
    var made = plan.room(2 * boxes * m)
    var c = C(plan.total, 1)
    moo_load(c, rows, y, n * m)
    moo_load(c, r, bound, m)
    c.run[MC_ASCEND]((m - 1) * n, 0, 0, 2 * n, QuadArgs(rows, n, m, r, ascending))
    c.run[MC_BOX](boxes, 0, 0, 2 * n * m, QuadArgs(rows, n, m, r, ascending, made, boxes))
    moo_give(c, made, 2 * boxes * m, to)
    c.finish()
