# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE EVOLUTION OF A POPULATION: NSGA-II, NSGA-III, SPEA2, R-NSGA-II and MOEA/D, the same on every column. A generation is: the new members, one launch
(moo/evolve_cells.mojo); the caller's program at all of them, ONE launch, in float64; how far each breaks the constraints; the choice of the
members that go on (moo/sort_cells.mojo, direction_cells.mojo, strength_cells.mojo, prefer_cells.mojo); their rows gathered into the other half of
the words, whose turn the next generation is. What differs between the first four is the contest of the parents and the choice. MOEA/D makes those
launches for every turn of its directions (moo/direction_cells.mojo THE TURNS) and writes the members in place.

WHAT COMES HOME: two numbers a batch of rounds, by which the driver knows that the rounds it asked for were enough: of the fronts (NSGA-II, NSGA-III,
R-NSGA-II, and the last members of every algorithm), of the clearing (R-NSGA-II), and once a call of MOEA/D's turns, whose sizes follow; of SPEA2 one
number a generation, how many members have to leave.

A PROGRAM THAT CALLS FUNCTIONS OF THE LIBRARY is replayed (optimize/asked_programs.mojo) over float32 rows that stay on the column: mapped over the
members by the session, one replay a generation (of MOEA/D: a turn), or, where the session refuses to map it, once a member. Every other program
is run by the launch of the composed unit (composed/points.mojo), a unit a member, so this one compiles no evaluator of programs.

State: none. LIFETIMES: the replay and its rows belong to the call, which ends them after the column's last wait."""
from autograd.program_literals import ProgramLiterals
from composed.seam_points import seam_points
from core.d64_words import dw
from core.device_lent import lent_home_counted
from core.entry_table import EntryRef, entry_ref_unresolved
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.points_ask import POINTS_VALUES, PointsAsk
from optimize.asked_programs import AskedRuns, LentWords
from optimize.points_asked_plan import points_is_asked, points_place
from optimize.program_work import program_work
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn
from usermodel.lower import um_plan_header, um_widen_plan
from usermodel.replay import Lent
from usermodel.words import UH_D, UH_NIN, UH_OUTN, UH_SLOTS, uh_in_size
from moo.direction_cells import MN_LEN
from moo.run import MooArray, MooFronts, MooPlan, moo_give, moo_load
from moo.words import (
    MA_MOEAD, MA_NSGA2, MA_NSGA3, MA_RNSGA2, MA_SPEA2, MC_AIM, MC_APART, MC_ASSOCIATE, MC_BROKEN, MC_CLASS, MC_CLEAR, MC_COUNT, MC_CROWD,
    MC_DENSITY, MC_DRAW, MC_EXTREME, MC_FILL, MC_FREE, MC_GATHER, MC_KEPT, MC_LEAST, MC_LEAST_SO_FAR, MC_MARK, MC_MOST, MC_NEARER,
    MC_NEIGHBOURS, MC_ORDER, MC_PLACE, MC_PLANE, MC_PREFER, MC_PREFERRED, MC_RAW, MC_REPLACE, MC_SEED, MC_SIDE, MC_STRENGTH, MC_TAKE, MC_THIN,
    MC_THINNED, MC_TURN, MC_TURNS, MC_TURN_SIZE, MC_VARY, MC_WIDTH, MG_D, MG_LEN, MG_WIDE, MK_ASF, MK_PBI, MK_TCHEBYCHEFF, MK_WEIGHTED_SUM,
    MC_END_POINT, MS_BROKEN, MS_LEN, MS_RANK, MS_WORTH, MZ_NO,
)


struct MooTask(Movable):
    """What an evolution is asked."""

    var algorithm: Int
    var members: Int
    var d: Int
    var m: Int
    var constraints: Int
    var generations: Int
    var seed: Int
    var settings: List[UInt64]  # MG_*
    var table: List[UInt64]     # D least values, D largest
    var kind: Int               # MOEA/D's scalarization
    var near: Int               # the neighbours of a direction
    var directions: MooArray    # the reference directions, or R-NSGA-II's reference points
    var count: Int
    var epsilon: Float64        # R-NSGA-II's clearing
    var weights: MooArray       # and its weight of each objective, where they are given
    var ends: Bool              # and whether the ends of the first front are reference points too
    var measured: Int           # MZ_*: what R-NSGA-II and SPEA2 measure a distance in
    var starts: MooArray
    var given: Int
    # the answers
    var x: MooArray
    var f: MooArray
    var g: MooArray
    var broken: MooArray
    var rank: MooArray

    def __init__(out self, algorithm: Int, members: Int, d: Int, m: Int, constraints: Int, generations: Int, seed: Int):
        self.algorithm = algorithm
        self.members = members
        self.d = d
        self.m = m
        self.constraints = constraints
        self.generations = generations
        self.seed = seed
        self.settings = List[UInt64]()
        self.table = List[UInt64]()
        self.kind = MK_TCHEBYCHEFF
        self.near = 0
        self.directions = MooArray()
        self.count = 0
        self.epsilon = 0.0
        self.weights = MooArray()
        self.ends = False
        self.measured = MZ_NO
        self.starts = MooArray()
        self.given = 0
        self.x = MooArray()
        self.f = MooArray()
        self.g = MooArray()
        self.broken = MooArray()
        self.rank = MooArray()

    def points(self) -> Int:
        """R-NSGA-II's reference points, the ends of the front behind the caller's; elsewhere the directions."""
        return self.count + (self.m if self.ends else 0)


struct _Problem(Movable):
    """The caller's program at the members of a generation."""

    var slots: Int
    var work: Int
    var d: Int
    var wide: Int
    #: the entry of the launches of a program the point evaluator runs (composed/seam_points.mojo), asked once a call
    var entry: EntryRef
    #: of a program that calls the library: its file, the numbers of each of its inputs, its one session, and the rows it reads and writes
    var asked: Bool
    var path: String
    var sizes: List[Int]
    var runs: AskedRuns
    var rows: List[LentWords]
    var room: Int     # the members those rows hold
    var units: Int    # the members of one replay
    var layout: Int   # the column's words: of each variable the first one of its input and the input's numbers; the units side by side
    var beside: Int

    def __init__(out self, plan: List[Float32], layout: Int, beside: Int):
        self.slots = um_plan_header(plan, UH_SLOTS)
        self.work = program_work(plan)
        self.d = um_plan_header(plan, UH_D)
        self.wide = um_plan_header(plan, UH_OUTN)
        self.entry = entry_ref_unresolved()
        self.asked = points_is_asked(plan)
        self.path = String("")
        self.sizes = List[Int]()
        self.runs = AskedRuns()
        self.rows = List[LentWords]()
        self.room = 0
        self.units = 1
        self.layout = layout
        self.beside = beside

    def begin[C: WordColumn](mut self, mut c: C, plan: List[Float32], wide: ProgramLiterals) raises:
        """The plan on the column, before its first launch; or what a program that calls the library is opened by."""
        if not self.asked:
            self.entry = EntryRef(seam_points(), 0)
            c.programs(um_widen_plan(plan, wide), List[Float32]())
            return
        self.path = points_place(plan).path.copy()
        for k in range(um_plan_header(plan, UH_NIN)):  # small-loop(the program's inputs)
            self.sizes.append(um_plan_header(plan, uh_in_size(k)))

    def open[C: WordColumn](mut self, mut c: C, where: String, members: Int) raises:
        """The one session of a program that calls the library, mapped over `members` members if the session maps it."""
        if not self.asked:
            return
        self.room = members
        self.rows.append(LentWords(List[Float32](), members * (self.d + self.wide)))
        if members > 1:
            try:
                _ = self.runs.open_units(self.path, where, members * self.d, members, List[Bool](length=len(self.sizes), fill=True))
                self.units = members
            except:
                pass  # (it is opened as it was saved, below; what is wrong with the file is refused there)
        if self.units == 1:
            _ = self.runs.open(self.path, where, self.d)
            return
        var places = List[UInt64](capacity=2 * self.d)
        var first = 0
        for k in range(len(self.sizes)):  # small-loop(the program's inputs)
            for _ in range(self.sizes[k]):  # small-loop(an input's numbers)
                places.append(UInt64(first))
                places.append(UInt64(self.sizes[k]))
            first += self.sizes[k]
        c.put(self.layout, places^)

    def over[C: WordColumn](mut self, mut c: C, x: Int, y: Int, first: Int, count: Int) raises:
        """The values of `count` members from `first` on."""
        if not self.asked:
            # (the composed unit's launch, composed/points.mojo)
            c.evaluate(self.entry, PointsAsk(POINTS_VALUES, 0, self.d, self.wide, self.slots, self.work, count, x + first * self.d,
                                             y + first * self.wide))
            return
        var base = self.rows[0].base()
        var behind = self.room * self.d  # the values stand behind the points
        var points = MooArray(base, False, not MEMBER_ROUTE_COLUMN_HOST)
        var values = MooArray(base + 4 * behind, False, not MEMBER_ROUTE_COLUMN_HOST)
        var done = 0
        while done < count:  # driver-loop: over the shares of the members that the rows hold (one, but for MOEA/D's first members)
            var part = min(self.room, count - done)
            var from_ = x + (first + done) * self.d
            if self.units > 1:
                c.run[MC_SIDE](self.units * self.d, 0, 0, 4, QuadArgs(from_, part, self.d, self.units, self.layout, self.beside))
                moo_give(c, self.beside, self.units * self.d, points)
                self.runs.value(0, Lent(base, 0), Lent(0, 0), Lent(base, behind))
            else:
                moo_give(c, from_, part * self.d, points)
                for k in range(part):  # driver-loop: over the members: one replay each of a program the session does not map
                    self.runs.value(0, Lent(base, k * self.d), Lent(0, 0), Lent(base, behind + k * self.wide))
            moo_load(c, y + (first + done) * self.wide, values, part * self.wide)
            done += part

    def close(mut self):
        """The session ended; what the program's own functions moved is noted on the process's count first."""
        try:
            self.runs.count_crossings()
        except:
            pass  # (a count: the answers stand without it)
        self.runs.close()


struct _Words(Movable):
    """Where an evolution's words lie. The members' rows have two halves, a generation's and the next one's, each for the members and the new ones; of
    MOEA/D, whose members are written in place, one."""

    var x: Int
    var y: Int
    var scores: Int
    var table: Int
    var settings: Int
    var directions: Int
    var starts: Int
    var order: Int
    var ideal: Int
    var answers: Int
    var layout: Int
    var beside: Int
    # NSGA-III
    var classes: Int
    var most: Int
    var extremes: Int
    var widths: Int   # (R-NSGA-II's and SPEA2's too: M of them, epsilon, the first front's least numbers, the least and the largest so far)
    var nearest: Int
    var counts: Int
    # MOEA/D
    var near: Int
    var marks: Int
    var sizes: Int
    var so_far: Int
    var draws: Int    # (R-NSGA-II's too)
    # SPEA2
    var strengths: Int
    var apart: Int
    var nearer: Int
    var left: Int
    var free: Int
    # R-NSGA-II
    var aims: Int
    var prefers: Int
    var weights: Int

    def __init__(out self, mut plan: MooPlan, t: MooTask, asked: Bool):
        var n = t.members
        var wide = t.m + t.constraints
        var lines = t.algorithm == MA_NSGA3
        var turns = t.algorithm == MA_MOEAD
        var strong = t.algorithm == MA_SPEA2
        var aimed = t.algorithm == MA_RNSGA2
        var halves = 1 if turns else 2
        self.x = plan.room(2 * halves * n * t.d)
        self.y = plan.room(2 * halves * n * wide)
        self.scores = plan.room(2 * halves * n * MS_LEN)
        self.table = plan.room(2 * t.d)
        self.settings = plan.room(MG_LEN)
        self.directions = plan.room(t.points() * t.m)
        self.starts = plan.room(t.given * t.d)
        self.order = plan.room(n)
        self.ideal = plan.room(t.m)
        self.answers = plan.room(n * max(t.m, max(t.constraints, 1)))
        self.layout = plan.room(2 * t.d if asked else 0)
        self.beside = plan.room(n * t.d if asked else 0)
        self.classes = plan.room(2 * n if lines else 0)
        self.most = plan.room(2 * t.m if lines else 0)
        self.extremes = plan.room(t.m if lines else 0)
        self.widths = plan.room(t.m + 1 if lines else (4 * t.m + 1 if aimed or (strong and t.measured != MZ_NO) else 0))
        self.nearest = plan.room(2 * n * MN_LEN if lines else 0)
        self.counts = plan.room(t.count if lines else 0)
        self.near = plan.room(n * t.near)
        self.marks = plan.room(n * _mark_words(n) if turns else 0)
        self.sizes = plan.room(n if turns else 0)
        self.so_far = plan.room(2 * n * t.m if turns else 0)
        self.draws = plan.room(2 * n if turns or aimed else 0)
        self.strengths = plan.room(2 * n if strong else 0)
        self.apart = plan.room(4 * n * n if strong else 0)
        self.nearer = plan.room(4 * n * n if strong else 0)
        self.left = plan.room(2 * n if strong else 0)
        self.free = plan.room(1)
        self.aims = plan.room(2 * n * t.points() if aimed else 0)
        self.prefers = plan.room(2 * n if aimed else 0)
        self.weights = plan.room(t.m if t.weights.address != 0 else 0)


@always_inline
def _mark_words(n: Int) -> Int:
    """The words that hold a bit for each of n directions."""
    return (n + 63) // 64


def _vary[C: WordColumn](mut c: C, t: MooTask, count: Int, a: QuadArgs) raises:
    var work = 400 * t.d
    if t.algorithm == MA_NSGA3:
        c.run[MC_VARY, MA_NSGA3](count, 0, 0, work, a)
    elif t.algorithm == MA_MOEAD:
        c.run[MC_VARY, MA_MOEAD](count, 0, 0, work, a)
    else:
        c.run[MC_VARY, MA_NSGA2](count, 0, 0, work, a)


# ---------------------------------------------------------------- MOEA/D


def _replace[C: WordColumn](mut c: C, t: MooTask, units: Int, a: QuadArgs) raises:
    var work = 32 * t.m + t.d
    if t.kind == MK_WEIGHTED_SUM:
        c.run[MC_REPLACE, MK_WEIGHTED_SUM](units, 0, 0, work, a)
    elif t.kind == MK_TCHEBYCHEFF:
        c.run[MC_REPLACE, MK_TCHEBYCHEFF](units, 0, 0, work, a)
    elif t.kind == MK_ASF:
        c.run[MC_REPLACE, MK_ASF](units, 0, 0, work, a)
    else:
        c.run[MC_REPLACE, MK_PBI](units, 0, 0, work, a)


def _turns_of[C: WordColumn](mut c: C, t: MooTask, w: _Words, mut turns: MooFronts) raises -> List[Int]:
    """The neighbourhoods, and the directions in the order of their turns, at w.order; how many each turn has."""
    var n = t.members
    var wide = _mark_words(n)
    c.run[MC_NEIGHBOURS](n, n, 0, n * (2 * t.m + t.near), QuadArgs(w.directions, n, t.m, t.near, w.near))
    c.run[MC_MARK](n * wide, 0, 0, 2 * t.near, QuadArgs(w.near, t.near, wide, w.marks))
    c.run[MC_DRAW](n, 0, 0, 40, QuadArgs(w.draws, t.seed, 0, 0))
    turns.settle[C, MC_TURNS](c, n, wide, 2 * n * wide, QuadArgs(n, w.marks, wide, w.draws), n)
    var count = turns.fronts
    c.run[MC_ORDER](n, 0, 0, 2 * n, QuadArgs(n, turns.at(), w.order))
    c.run[MC_TURN_SIZE](count, 0, 0, n, QuadArgs(n, turns.at(), w.sizes))
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        lent_home_counted()
    var told = c.take(w.sizes, count)
    var sizes = List[Int](capacity=count)
    for g in range(count):  # small-loop(the turns)
        sizes.append(Int(told[g]))
    return sizes^


def _in_turn[C: WordColumn](mut c: C, t: MooTask, w: _Words, sizes: List[Int], mut problem: _Problem) raises:
    """The generations of MOEA/D after the first members, which stand at the head of the words as each new member's row does behind them."""
    var n = t.members
    var wide = t.m + t.constraints
    c.run[MC_LEAST](t.m, 0, 0, n, QuadArgs(n, w.y, wide, -1, w.ideal, 0, 0))
    var ideal = w.ideal
    var side = 0
    for generation in range(1, t.generations):  # driver-loop: over the generations, each of which needs the one before it
        var first = 0
        for g in range(len(sizes)):  # driver-loop: over the turns, each of which reads the members the one before it left
            var count = sizes[g]
            _vary(c, t, count, QuadArgs(w.x, w.x + n * t.d, w.order + first, w.table, w.settings, n, t.d, generation, w.near))
            problem.over(c, w.x, w.y, n, count)
            c.run[MC_BROKEN](count, 0, 0, 2 * wide, QuadArgs(w.y, wide, t.m, w.scores, n))
            var so_far = w.so_far + side * n * t.m
            c.run[MC_LEAST_SO_FAR](count * t.m, 0, 0, count, QuadArgs(w.y + n * wide, wide, t.m, ideal, so_far))
            _replace(c, t, count * t.near, QuadArgs(w.directions, n, t.m, w.x, w.y, w.scores, w.near, t.near, so_far, w.settings, w.order + first))
            ideal = so_far + (count - 1) * t.m
            side = 1 - side
            first += count


# ---------------------------------------------------------------- the choice of the others


def _crowded[C: WordColumn](mut c: C, t: MooTask, mut fronts: MooFronts, count: Int, y: Int, scores: Int) raises:
    """NSGA-II's: the ranks of `count` members, at least of the first `members` of them in rank, and their crowding, into their scores."""
    var wide = t.m + t.constraints
    fronts.find(c, count, t.m, wide, y, scores if t.constraints > 0 else -1, t.members)
    c.run[MC_CROWD, 1](count, 0, 0, 8 * count * t.m, QuadArgs(count, t.m, wide, y, fronts.at(), scores + MS_WORTH, MS_LEN, 1))


def _by_directions[C: WordColumn](mut c: C, t: MooTask, w: _Words, mut fronts: MooFronts, y: Int, scores: Int, generation: Int) raises:
    """NSGA-III's worth of the members and the new ones."""
    var both = 2 * t.members
    var wide = t.m + t.constraints
    fronts.find(c, both, t.m, wide, y, scores if t.constraints > 0 else -1, t.members)
    c.run[MC_KEPT](both, 0, 0, 1, QuadArgs(fronts.at(), scores))
    c.run[MC_CLASS](both, 0, 0, 2 * both, QuadArgs(both, scores, t.members, w.classes))
    c.run[MC_LEAST](t.m, 0, 0, both, QuadArgs(both, y, wide, w.classes, w.ideal, 0, 1))
    c.run[MC_MOST](2 * t.m, 0, 0, both, QuadArgs(both, y, wide, w.classes, scores, t.m, w.most))
    c.run[MC_EXTREME](t.m, 0, 0, 2 * both * t.m, QuadArgs(both, y, wide, w.classes, w.ideal, t.m, w.extremes))
    c.run[MC_PLANE](1, t.m * (t.m + 1), 0, 4 * t.m * t.m * t.m, QuadArgs(t.m, y, wide, w.extremes, w.ideal, w.most, w.widths))
    c.run[MC_ASSOCIATE](both, 0, 0, 8 * t.count * t.m,
                        QuadArgs(y, wide, t.m, w.classes, w.ideal, w.widths, w.directions, t.count, w.nearest, t.seed, generation))
    c.run[MC_COUNT](t.count, 0, 0, both, QuadArgs(both, w.classes, w.nearest, w.counts))
    c.run[MC_TURN](both, 0, 0, 4 * both, QuadArgs(both, w.classes, w.nearest, w.counts, scores, t.seed, generation))


def _measure[C: WordColumn](mut c: C, t: MooTask, w: _Words, count: Int, ranks: Int, apart: Int, y: Int, generation: Int) raises:
    """What each objective of `count` members is measured in, at w.widths; their ranks at `ranks`, one every `apart` words."""
    var least = w.widths + t.m + 1
    c.run[MC_WIDTH](t.m, 0, 0, 2 * count, QuadArgs(count, ranks, y, t.m + t.constraints, w.widths, least, t.measured, least + t.m,
                                                   1 if generation > 0 else 0, t.m, apart))


def _strong[C: WordColumn](mut c: C, t: MooTask, w: _Words, count: Int, y: Int, scores: Int, generation: Int) raises:
    """SPEA2's fitness of `count` members, and of more than the archive holds that none dominates the leaving of those it has no place for."""
    var wide = t.m + t.constraints
    var judged = scores if t.constraints > 0 else -1
    var work = 2 * count * t.m
    c.run[MC_STRENGTH](count, 0, 0, work, QuadArgs(count, t.m, wide, y, judged, w.strengths))
    c.run[MC_RAW](count, 0, 0, work, QuadArgs(count, t.m, wide, y, judged, w.strengths, scores))
    if t.measured == MZ_NO:
        c.run[MC_APART](count * count, 0, 0, 4 * t.m, QuadArgs(count, t.m, wide, y, w.apart))
    else:
        _measure(c, t, w, count, scores + MS_RANK, MS_LEN, y, generation)
        c.run[MC_APART, 1](count * count, 0, 0, 5 * t.m, QuadArgs(count, t.m, wide, y, w.apart, w.widths))
    c.run[MC_NEARER](count * count, 0, 0, 2 * count, QuadArgs(count, w.apart, w.nearer))
    var k = 1
    while (k + 1) * (k + 1) <= 2 * t.members:  # small-loop(a root)
        k += 1
    c.run[MC_DENSITY](count, 0, 0, 20, QuadArgs(count, w.apart, w.nearer, min(k, count - 1), scores))
    if count <= t.members:
        return
    c.run[MC_FREE](1, 0, 0, count, QuadArgs(count, scores, w.free))
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        lent_home_counted()
    var told = c.take(w.free, 1)
    var excess = Int(told[0]) - t.members
    if excess <= 0:
        return
    c.run[MC_FILL](count, 0, 0, 1, QuadArgs(w.left, -1))
    for round in range(1, excess + 1):  # driver-loop: over the members that leave, each of which is chosen among those the one before it left
        c.run[MC_THIN](count, 0, 0, 8 * count, QuadArgs(count, w.apart, w.nearer, scores, w.left, round))
    c.run[MC_THINNED](count, 0, 0, 1, QuadArgs(w.left, scores))


def _by_points[C: WordColumn](mut c: C, t: MooTask, w: _Words, mut fronts: MooFronts, mut states: MooFronts, count: Int, y: Int, scores: Int,
                              generation: Int) raises:
    """R-NSGA-II's: the ranks of `count` members, and how near each is to the reference points."""
    var wide = t.m + t.constraints
    fronts.find(c, count, t.m, wide, y, scores if t.constraints > 0 else -1, t.members)
    var ranks = fronts.at()
    var points = t.points()
    _measure(c, t, w, count, ranks, 1, y, generation)
    if t.ends:
        c.run[MC_END_POINT](t.m, 0, 0, 4 * count * t.m, QuadArgs(count, ranks, y, wide, w.widths + t.m + 1, t.m, w.directions + t.count * t.m))
    var aims = QuadArgs(y, wide, t.m, w.directions, points, w.widths, w.aims, w.weights)
    if t.weights.address != 0:
        c.run[MC_AIM, 1](count * points, 0, 0, 5 * t.m, aims)
    else:
        c.run[MC_AIM](count * points, 0, 0, 4 * t.m, aims)
    c.run[MC_PREFER](count, 0, 0, 2 * count * points, QuadArgs(count, ranks, points, w.aims, w.prefers))
    c.run[MC_DRAW](count, 0, 0, 40, QuadArgs(w.draws, t.seed, generation, 0))
    states.settle[C, MC_CLEAR](c, count, 0, 4 * count * t.m, QuadArgs(count, ranks, y, wide, w.widths, 0, 0, 0, w.draws, t.m), count)
    c.run[MC_PREFERRED](count, 0, 0, 4, QuadArgs(count, ranks, w.prefers, states.at(), scores))


def _chosen[C: WordColumn](mut c: C, t: MooTask, w: _Words, mut fronts: MooFronts, mut states: MooFronts, count: Int, y: Int, scores: Int,
                           generation: Int) raises:
    """The ranks and worths of `count` members: what the next contests read, and, of the members and the new ones together, the choice."""
    if t.algorithm == MA_NSGA2:
        _crowded(c, t, fronts, count, y, scores)
    elif t.algorithm == MA_SPEA2:
        _strong(c, t, w, count, y, scores, generation)
    elif t.algorithm == MA_RNSGA2:
        _by_points(c, t, w, fronts, states, count, y, scores, generation)
    elif generation == 0:  # (NSGA-III's contest reads the constraints alone)
        c.run[MC_LEAST](t.m, 0, 0, count, QuadArgs(count, y, t.m + t.constraints, -1, w.ideal, 0, 0))
    else:
        _by_directions(c, t, w, fronts, y, scores, generation)


def _in_generations[C: WordColumn](mut c: C, t: MooTask, w: _Words, mut fronts: MooFronts, mut states: MooFronts, mut problem: _Problem) raises -> Int:
    """The generations after the first members of every algorithm but MOEA/D; the half of the words that holds the last members."""
    var n = t.members
    var both = 2 * n
    var d = t.d
    var wide = t.m + t.constraints
    _chosen(c, t, w, fronts, states, n, w.y, w.scores, 0)
    var side = 0
    for generation in range(1, t.generations):  # driver-loop: over the generations, each of which needs the one before it
        var x = w.x + side * both * d
        var y = w.y + side * both * wide
        var scores = w.scores + side * both * MS_LEN
        _vary(c, t, n, QuadArgs(x, x + n * d, scores, w.table, w.settings, n, d, generation))
        problem.over(c, x, y, n, n)
        c.run[MC_BROKEN](n, 0, 0, 2 * wide, QuadArgs(y, wide, t.m, scores, n))
        _chosen(c, t, w, fronts, states, both, y, scores, generation)
        c.run[MC_PLACE](both, 0, 0, 4 * both, QuadArgs(both, scores, w.order, n))
        side = 1 - side
        c.run[MC_GATHER](n * d, 0, 0, 1, QuadArgs(x, w.x + side * both * d, w.order, d))
        c.run[MC_GATHER](n * wide, 0, 0, 1, QuadArgs(y, w.y + side * both * wide, w.order, wide))
        c.run[MC_GATHER](n * MS_LEN, 0, 0, 1, QuadArgs(scores, w.scores + side * both * MS_LEN, w.order, MS_LEN))
    return side


def moo_evolve_on[C: WordColumn](t: MooTask, program: List[Float32], wide_numbers: ProgramLiterals, where: String) raises:
    """The evolution of `t`, its answers written where `t` says."""
    var n = t.members
    var both = 2 * n
    var d = t.d
    var wide = t.m + t.constraints
    var turned = t.algorithm == MA_MOEAD
    var plan = MooPlan()
    var w = _Words(plan, t, points_is_asked(program))
    var fronts = MooFronts(plan, both)
    var states = MooFronts(plan, both if turned or t.algorithm == MA_RNSGA2 else 0)
    var c = C(plan.total, 1)
    c.put(w.table, t.table.copy())
    var settings = t.settings.copy()
    settings[MG_D] = UInt64(d)
    settings[MG_WIDE] = UInt64(wide)
    c.put(w.settings, settings^)
    if t.algorithm == MA_RNSGA2:
        c.put(w.widths + t.m, List[UInt64](length=1, fill=dw(t.epsilon)))
        if t.weights.address != 0:
            moo_load(c, w.weights, t.weights, t.m)
    moo_load(c, w.directions, t.directions, t.count * t.m)
    moo_load(c, w.starts, t.starts, t.given * d)
    var problem = _Problem(program, w.layout, w.beside)
    try:
        problem.begin(c, program, wide_numbers)
        var sizes = List[Int]()
        var together = n  # the members that are evaluated together
        if turned:
            sizes = _turns_of(c, t, w, states)
            together = 1
            for g in range(len(sizes)):  # small-loop(the turns)
                together = max(together, sizes[g])
        problem.open(c, where, together)
        c.run[MC_SEED](n * d, 0, 0, 40, QuadArgs(w.x, d, w.table, w.starts, t.given, t.seed))
        problem.over(c, w.x, w.y, 0, n)
        c.run[MC_BROKEN](n, 0, 0, 2 * wide, QuadArgs(w.y, wide, t.m, w.scores, 0))
        var side = 0
        if turned:
            _in_turn(c, t, w, sizes, problem)
        else:
            side = _in_generations(c, t, w, fronts, states, problem)
        var last_y = w.y + side * both * wide
        var last_scores = w.scores + side * both * MS_LEN
        fronts.find(c, n, t.m, wide, last_y, last_scores if t.constraints > 0 else -1, n)
        moo_give(c, w.x + side * both * d, n * d, t.x)
        moo_give(c, fronts.at(), n, t.rank)
        c.run[MC_TAKE](n * t.m, 0, 0, 1, QuadArgs(last_y, wide, 0, t.m, w.answers))
        moo_give(c, w.answers, n * t.m, t.f)
        if t.constraints > 0:
            c.run[MC_TAKE](n * t.constraints, 0, 0, 1, QuadArgs(last_y, wide, t.m, t.constraints, w.answers))
            moo_give(c, w.answers, n * t.constraints, t.g)
        c.run[MC_TAKE](n, 0, 0, 1, QuadArgs(last_scores, MS_LEN, MS_BROKEN, 1, w.answers))
        moo_give(c, w.answers, n, t.broken)
        c.finish()
    except failed:
        problem.close()
        raise failed^
    problem.close()
