# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE EVOLUTION OF A POPULATION: NSGA-II, NSGA-III and MOEA/D over one loop, the same on every column. A generation is: the new members, one launch
(moo/evolve_cells.mojo); the caller's program at all of them, ONE launch, in float64; how far each breaks the constraints; the choice of the
members that go on (moo/sort_cells.mojo, moo/direction_cells.mojo); their rows gathered into the other half of the words, whose turn the next
generation is. What differs between the three is the contest of the parents and the choice.

WHAT COMES HOME: two numbers a generation that has fronts (how many members have a rank, by which the driver knows that the fronts it asked for
were enough); MOEA/D has none. A program that calls functions of the library is replayed once a member (usermodel/replay.mojo) over float32 rows
that stay on the column; every other one is run inside the launch.

State: none. LIFETIMES: the replay and its rows belong to the call, which ends them after the column's last wait."""
from autograd.program_literals import ProgramLiterals
from core.device_lent import lent_home_counted
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from max.gpu.host import DeviceBuffer
from optimize.points_asked_plan import points_is_asked, points_place
from optimize.program_work import program_work
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn
from usermodel.lower import um_plan_header, um_widen_plan
from usermodel.replay import Lent, ProgramReplay
from usermodel.words import UH_D, UH_OUTN, UH_SLOTS
from moo.direction_cells import MN_LEN
from moo.run import MooArray, MooFronts, MooPlan, moo_give, moo_load
from moo.words import (
    MA_MOEAD, MA_NSGA2, MA_NSGA3, MC_ASSOCIATE, MC_BROKEN, MC_CLASS, MC_COUNT, MC_CROWD, MC_EVAL, MC_EXTREME, MC_GATHER, MC_KEPT, MC_LEAST, MC_MOST,
    MC_NEIGHBOURS, MC_PLACE, MC_PLANE, MC_REPLACE, MC_SEED, MC_TAKE, MC_TURN, MC_VARY, MG_LEN, MK_ASF, MK_PBI, MK_TCHEBYCHEFF, MK_WEIGHTED_SUM,
    MS_BROKEN, MS_LEN, MS_WORTH,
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
    var directions: MooArray
    var count: Int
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
        self.starts = MooArray()
        self.given = 0
        self.x = MooArray()
        self.f = MooArray()
        self.g = MooArray()
        self.broken = MooArray()
        self.rank = MooArray()


struct _Problem(Movable):
    """The caller's program at the members of a generation."""

    var slots: Int
    var work: Int
    var d: Int
    var wide: Int
    #: of a program that calls the library: its one session and the rows it reads and writes, on the column's side
    var replays: List[ProgramReplay]
    var here: List[List[Float32]]
    var there: List[DeviceBuffer[DType.float32]]

    def __init__(out self, plan: List[Float32]):
        self.slots = um_plan_header(plan, UH_SLOTS)
        self.work = program_work(plan)
        self.d = um_plan_header(plan, UH_D)
        self.wide = um_plan_header(plan, UH_OUTN)
        self.replays = List[ProgramReplay]()
        self.here = List[List[Float32]]()
        self.there = List[DeviceBuffer[DType.float32]]()

    def begin[C: WordColumn](mut self, mut c: C, plan: List[Float32], wide: ProgramLiterals, members: Int, where: String) raises:
        """The plan on the column, before its first launch; or the one session of a program that calls the library, and its rows."""
        if not points_is_asked(plan):
            c.programs(um_widen_plan(plan, wide), List[Float32]())
            return
        var replay = ProgramReplay(points_place(plan).path, where)
        try:
            replay.variables_are(self.d)
        except problem:
            replay.close()
            raise problem^
        self.replays.append(replay^)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            self.here.append(List[Float32](length=members * self.d, fill=Float32(0)))
            self.here.append(List[Float32](length=members * self.wide, fill=Float32(0)))
        else:
            var ctx = sequence_ctx()
            self.there.append(ctx.enqueue_create_buffer[DType.float32](members * self.d))
            self.there.append(ctx.enqueue_create_buffer[DType.float32](members * self.wide))

    def rows(self, which: Int) -> MooArray:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return MooArray(Int(self.here[which].unsafe_ptr()), False, False)
        else:
            return MooArray(Int(self.there[which].unsafe_ptr()), False, True)

    def over[C: WordColumn](mut self, mut c: C, x: Int, y: Int, first: Int, count: Int) raises:
        """The values of `count` members from `first` on."""
        if len(self.replays) == 0:
            c.run[MC_EVAL](count, self.slots, 0, self.work, QuadArgs(x, y, first))
            return
        var points = self.rows(0)
        var values = self.rows(1)
        moo_give(c, x + first * self.d, count * self.d, points)
        for k in range(count):  # driver-loop: over the members: one replay of a program that calls the library each
            self.replays[0].evaluate_slots(Lent(points.address, k * self.d), Lent(0, 0), Lent(values.address, k * self.wide), Lent(0, 0), Lent(0, 0),
                                           False)
        moo_load(c, y + first * self.wide, values, count * self.wide)

    def close(mut self):
        """The session ended; what the program's own functions moved is noted on the process's count first."""
        for k in range(len(self.replays)):  # small-loop(the one session)
            comptime if not MEMBER_ROUTE_COLUMN_HOST:
                try:
                    for _ in range(self.replays[k].crossed()):  # small-loop(the replays' transfers)
                        lent_home_counted()
                except:
                    pass  # (a count: the answers stand without it)
            self.replays[k].close()
        self.replays.clear()


struct _Words(Movable):
    """Where an evolution's words lie. The members' rows have two halves, a generation's and the next one's, each for the members and the new ones."""

    var x: Int
    var y: Int
    var scores: Int
    var table: Int
    var settings: Int
    var directions: Int
    var starts: Int
    var order: Int
    var near: Int
    var ideal: Int
    var classes: Int
    var most: Int
    var extremes: Int
    var widths: Int
    var nearest: Int
    var counts: Int
    var answers: Int

    def __init__(out self, mut plan: MooPlan, t: MooTask):
        var n = t.members
        var wide = t.m + t.constraints
        var lines = t.algorithm == MA_NSGA3
        self.x = plan.room(4 * n * t.d)
        self.y = plan.room(4 * n * wide)
        self.scores = plan.room(4 * n * MS_LEN)
        self.table = plan.room(2 * t.d)
        self.settings = plan.room(MG_LEN)
        self.directions = plan.room(t.count * t.m)
        self.starts = plan.room(t.given * t.d)
        self.order = plan.room(n)
        self.near = plan.room(n * t.near)
        self.ideal = plan.room(t.m)
        self.classes = plan.room(2 * n if lines else 0)
        self.most = plan.room(2 * t.m if lines else 0)
        self.extremes = plan.room(t.m if lines else 0)
        self.widths = plan.room(t.m if lines else 0)
        self.nearest = plan.room(2 * n * MN_LEN if lines else 0)
        self.counts = plan.room(t.count if lines else 0)
        self.answers = plan.room(n * max(t.m, max(t.constraints, 1)))


def _vary[C: WordColumn](mut c: C, t: MooTask, a: QuadArgs) raises:
    var work = 400 * t.d
    if t.algorithm == MA_NSGA2:
        c.run[MC_VARY, MA_NSGA2](t.members, 0, 0, work, a)
    elif t.algorithm == MA_NSGA3:
        c.run[MC_VARY, MA_NSGA3](t.members, 0, 0, work, a)
    else:
        c.run[MC_VARY, MA_MOEAD](t.members, 0, 0, work, a)


def _replace[C: WordColumn](mut c: C, t: MooTask, a: QuadArgs) raises:
    var work = t.members * t.near + 32 * t.near * t.m
    if t.kind == MK_WEIGHTED_SUM:
        c.run[MC_REPLACE, MK_WEIGHTED_SUM](t.members, 0, 0, work, a)
    elif t.kind == MK_TCHEBYCHEFF:
        c.run[MC_REPLACE, MK_TCHEBYCHEFF](t.members, 0, 0, work, a)
    elif t.kind == MK_ASF:
        c.run[MC_REPLACE, MK_ASF](t.members, 0, 0, work, a)
    else:
        c.run[MC_REPLACE, MK_PBI](t.members, 0, 0, work, a)


def _crowded[C: WordColumn](mut c: C, t: MooTask, mut fronts: MooFronts, count: Int, y: Int, scores: Int) raises:
    """The ranks of `count` members, at least of the first `members` of them in rank, and their crowding, into their scores."""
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


def moo_evolve_on[C: WordColumn](t: MooTask, program: List[Float32], wide_numbers: ProgramLiterals, where: String) raises:
    """The evolution of `t`, its answers written where `t` says."""
    var n = t.members
    var both = 2 * n
    var d = t.d
    var wide = t.m + t.constraints
    var plan = MooPlan()
    var w = _Words(plan, t)
    var fronts = MooFronts(plan, both)
    var c = C(plan.total, 1)
    c.put(w.table, t.table.copy())
    c.put(w.settings, t.settings.copy())
    moo_load(c, w.directions, t.directions, t.count * t.m)
    moo_load(c, w.starts, t.starts, t.given * d)
    var problem = _Problem(program)
    problem.begin(c, program, wide_numbers, n, where)
    try:
        c.run[MC_SEED](n * d, 0, 0, 40, QuadArgs(w.x, d, w.table, w.starts, t.given, t.seed))
        problem.over(c, w.x, w.y, 0, n)
        c.run[MC_BROKEN](n, 0, 0, 2 * wide, QuadArgs(w.y, wide, t.m, w.scores, 0))
        if t.algorithm == MA_NSGA2:
            _crowded(c, t, fronts, n, w.y, w.scores)
        else:
            c.run[MC_LEAST](t.m, 0, 0, n, QuadArgs(n, w.y, wide, -1, w.ideal, 0, 0))
        if t.algorithm == MA_MOEAD:
            c.run[MC_NEIGHBOURS](n, n, 0, n * (2 * t.m + t.near), QuadArgs(w.directions, n, t.m, t.near, w.near))
        var side = 0
        for generation in range(1, t.generations):  # driver-loop: over the generations, each of which needs the one before it
            var x = w.x + side * both * d
            var y = w.y + side * both * wide
            var scores = w.scores + side * both * MS_LEN
            _vary(c, t, QuadArgs(x, x + n * d, scores, w.table, w.settings, n, d, generation, w.near))
            problem.over(c, x, y, n, n)
            c.run[MC_BROKEN](n, 0, 0, 2 * wide, QuadArgs(y, wide, t.m, scores, n))
            if t.algorithm == MA_MOEAD:
                c.run[MC_LEAST](t.m, 0, 0, n, QuadArgs(n, y, wide, -1, w.ideal, n, 1))
                _replace(c, t, QuadArgs(w.directions, n, t.m, y, wide, scores, w.near, t.near, w.ideal, w.settings, w.order))
            else:
                if t.algorithm == MA_NSGA2:
                    _crowded(c, t, fronts, both, y, scores)
                else:
                    _by_directions(c, t, w, fronts, y, scores, generation)
                c.run[MC_PLACE](both, 0, 0, 4 * both, QuadArgs(both, scores, w.order, n))
            side = 1 - side
            c.run[MC_GATHER](n * d, 0, 0, 1, QuadArgs(x, w.x + side * both * d, w.order, d))
            c.run[MC_GATHER](n * wide, 0, 0, 1, QuadArgs(y, w.y + side * both * wide, w.order, wide))
            c.run[MC_GATHER](n * MS_LEN, 0, 0, 1, QuadArgs(scores, w.scores + side * both * MS_LEN, w.order, MS_LEN))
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
