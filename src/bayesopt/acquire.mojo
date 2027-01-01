# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE POSTERIOR, THE ACQUISITION FUNCTIONS AND THEIR OPTIMIZATION: the drivers of bayesopt/acq_cells.mojo, the same on every column.

  BoPoints          the launches of one evaluation of B batches of q points: the posterior, the value, the pull
  bo_posterior_on   means, variances and covariances, or the pull of gradients in them
  bo_make_on        an acquisition function's array (bayesopt/words.mojo): the model, and what is made once of its front
  bo_value_on       its values at many batches, or the pull of gradients in them
  bo_optimize_on    raw points of a scrambled Sobol sequence and the points given; the best of them as starts; one launch of searches
                    (bayesopt/search.mojo) whose points are evaluated together

What comes home: the head of an array that lies on the device (AH_LEN numbers, the sizes the driver lays its words out by), the raw points' values,
the searches' info rows, a round each; every one is counted (bayesopt/search.mojo `bo_came_home`). Many batches run as consecutive
parts, which change no word. State: none."""
from std.builtin.sort import sort
from core.d64_words import D64_ZERO, dv, dw
from optimize.quad_words import QuadArgs
from optimize.words import MI_FUN, MI_LEN
from randstreams.qmc import SOBOL_MAX_DIM, sobol_table
from bayesopt.acq_cells import bo_sample_slots
from optimize.word_column import WordColumn
from moo.box_body import moo_box_count
from bayesopt.fit import BoFrame, BoGiven
from bayesopt.search import BoAnswers, BoSearch, bo_best, bo_came_home
from bayesopt.words import (
    AH_BEST, AH_BETA, AH_CELLS, AH_D, AH_ETA, AH_F, AH_FAT, AH_FB, AH_GIVEN, AH_GOALS, AH_KIND, AH_LEN, AH_LIMITED, BC_GATHER, AH_M, AH_MAGIC, AH_N, AH_OBJECTIVE, AH_S, AH_SEED_HIGH,
    AH_SEED_LOW, AH_SIGN, AH_TAU_MAX, AH_TAU_RELU, AH_TOP, AK_CEI, AK_EHVI, AK_EI, AK_KG, AK_LOG_CEI, AK_LOG_EI, AK_MEAN, AK_PI, AK_Q_EHVI, AK_Q_EI, AK_Q_LOG_EI,
    AK_Q_NEHVI, AK_Q_NEI, AK_Q_NPAREGO, AK_Q_UCB, AK_UCB, BC_ASCEND, BC_ASKED, BC_BLOCKS, BC_BOXES, BC_CHOSEN, BC_CLEAR, BC_WAITING, BC_CROSS, BC_CUT, BC_DRAWN, BC_FACTOR, BC_JITTER, BC_KBAR, BC_MOMENTS, BC_NORMAL, BC_PULL, BC_RAW,
    BC_REFERENCE, BC_SCALED, BC_SEEDED, BC_SOLVE, BC_SPREAD, BC_TAKEN, BC_TOLD, BC_TURN, BC_UNIT, BC_VALUE, BC_VBAR, BC_WEIGHED, VOLUME_MOST_BOXES, W_ACT, W_B, W_BOXES, W_CELLS, W_COV, W_D, W_F,
    W_GC, W_GM, W_GOALS, W_GX, W_HEAD, W_KB, W_KS, W_LF, W_LIMITS, W_M, W_MEAN, W_MF, W_MODEL, W_N, W_Q, W_REF, W_S, W_TOP, W_V, W_VAL, W_VB, W_VF, W_X,
    W_XF, W_XU, W_ZF, W_ZQ,
    ACQ_MAGIC, front_places, model_cols, model_words, volume_words,
)

#: the 64-bit words one part of many batches may hold
comptime _PART_WORDS = 1 << 25


def bo_front_boxes(f: Int, goals: Int, s: Int, where: String) raises -> Int:
    """The boxes of a front of f points that is drawn s times."""
    var boxes = moo_box_count(f, goals, VOLUME_MOST_BOXES)
    if boxes > VOLUME_MOST_BOXES or boxes * goals > (1 << 26) // s:
        raise Error("ValueError: " + where + ": a front of " + String(f) + " points in " + String(goals) + " objectives, drawn " + String(s)
                    + " times, has more boxes than one call keeps: give X_baseline the points that no other dominates (moo.is_non_dominated of their "
                    + "outcomes), or fewer num_samples")
    return boxes


struct BoHead(Copyable, Movable):
    """An acquisition function's settings, on the host."""

    var numbers: List[Float64]
    #: two an output, NaN: none
    var limits: List[Float64]
    #: which rows of the baseline given are its AH_FB points, ascending; none: all of them, and AH_GIVEN is AH_F
    var kept: List[Int]
    #: of several objectives: the reference point, or the weights of a scalarization and that of their sum
    var goals: List[Float64]

    def __init__(out self, kind: Int, m: Int, n: Int, d: Int):
        self.kept = List[Int]()
        self.goals = List[Float64]()
        self.numbers = List[Float64](length=AH_LEN, fill=0.0)
        self.numbers[AH_MAGIC] = Float64(ACQ_MAGIC)
        self.numbers[AH_KIND] = Float64(kind)
        self.numbers[AH_M] = Float64(m)
        self.numbers[AH_N] = Float64(n)
        self.numbers[AH_D] = Float64(d)
        self.numbers[AH_SIGN] = 1.0
        self.numbers[AH_ETA] = 1.0e-3
        self.numbers[AH_TAU_MAX] = 1.0e-2
        self.numbers[AH_TAU_RELU] = 1.0e-6
        self.numbers[AH_FAT] = 1.0
        self.limits = List[Float64]()

    def whole(self, field: Int) -> Int:
        return Int(self.numbers[field])

    def volume(self) -> Int:
        """The words of its boxes, or of its scalarization."""
        return volume_words(self.whole(AH_KIND), self.whole(AH_GOALS), self.whole(AH_CELLS), self.whole(AH_S), self.whole(AH_F))

    def places(self) -> List[Int]:
        return front_places(self.whole(AH_M), self.whole(AH_N), self.whole(AH_D), self.whole(AH_F), self.whole(AH_S), self.volume())

    def widened(self) raises -> BoHead:
        """The head of the same function with one point more in its front, and the boxes that front has."""
        var wider = self.copy()
        var f = self.whole(AH_F) + 1
        wider.numbers[AH_F] = Float64(f)
        if self.whole(AH_KIND) == AK_Q_NEHVI:
            wider.numbers[AH_CELLS] = Float64(bo_front_boxes(f, self.whole(AH_GOALS), self.whole(AH_S), "mojolearn.bayesopt"))
        return wider^

    def words(self) -> Int:
        var places = self.places()
        return places[len(places) - 1]

    def seed(self) -> UInt64:
        return UInt64(self.whole(AH_SEED_LOW)) | (UInt64(self.whole(AH_SEED_HIGH)) << 16)

    def set_seed(mut self, seed: UInt64):
        self.numbers[AH_SEED_LOW] = Float64(Int(seed & 0xFFFF))
        self.numbers[AH_SEED_HIGH] = Float64(Int((seed >> 16) & 0xFFFF))


struct BoPoints(BoAnswers, Movable):
    """One evaluation's sizes and launches. The frame's words are on the column."""

    var kind: Int      # -1: the posterior alone
    var m: Int
    var n: Int
    var d: Int
    var f: Int
    var s: Int
    var b: Int
    var q: Int
    var box: Int       # where the model's corner and widths stand
    var x: Int
    var xu: Int
    var ready: Int     # the first points, which stand in the unit box already
    var boxes: Int     # of several objectives: the boxes of a front

    def __init__(out self, kind: Int, m: Int, n: Int, d: Int, f: Int, s: Int, b: Int, q: Int, frame: BoFrame):
        self.kind = kind
        self.m = m
        self.n = n
        self.d = d
        self.f = f
        self.s = s
        self.b = b
        self.q = q
        self.box = frame.at(W_MODEL) + n * model_cols(n, d)
        self.x = frame.at(W_X)
        self.xu = frame.at(W_XU)
        self.ready = 0
        self.boxes = frame.at(W_CELLS)

    def moments[C: WordColumn](self, mut c: C) raises:
        var points = self.b * self.q
        var units = self.m * points * self.n
        var none = QuadArgs()
        var past = self.ready * self.d
        c.run[BC_UNIT](points * self.d - past, 0, 0, 4,
                       QuadArgs(self.x + past, self.xu + past, self.box, self.box + model_cols(self.n, self.d)))
        c.run[BC_CROSS](units, 0, 0, 8 * self.d + 60, none)
        c.run[BC_SOLVE](units, 0, 0, self.n + 4, none)
        c.run[BC_MOMENTS](self.m * points, 0, 0, (self.f + self.q) * (2 * self.n + 8 * self.d + 60), none)

    def pull[C: WordColumn](self, mut c: C, v_at: Int = 0, x_at: Int = 0) raises:
        """The gradients in v, in the covariances with the training points and in the points; v_at and x_at: where ones in v and in the points of the
        unit box stand that are given already (0: none)."""
        var units = self.m * self.b * self.q * self.n
        c.run[BC_VBAR](units, 0, 0, 2 * (self.f + self.q) + 4, QuadArgs(v_at))
        c.run[BC_KBAR](units, 0, 0, self.n + 4, QuadArgs())
        c.run[BC_PULL](self.b * self.q, 0, 0, self.m * (self.n + self.f + self.q) * (12 * self.d + 60), QuadArgs(x_at))

    def value[C: WordColumn, WHOLE: Int = 0](self, mut c: C) raises:
        """The function's values, with their derivatives in the means and covariances; WHOLE 1: and in what else of its array they read."""
        var none = QuadArgs()
        var k = self.kind
        var work = 400 * self.m
        if k == AK_EHVI:
            c.run[BC_VALUE + AK_EHVI, WHOLE](self.b, 3 * self.m, 0, 400 * self.boxes * self.m, none)
            return
        comptime if WHOLE == 0:  # (the gradient in the whole array of these is refused: bayesopt_fn_entry.mojo `_value`)
            if k >= AK_Q_NPAREGO:
                var own = bo_sample_slots(self.m, self.q, self.f, self.s) + 2 * self.m
                work = self.m * self.q * (self.f * self.f + 4 * self.s * (self.f + self.q + 40))
                if k == AK_Q_NPAREGO:
                    c.run[BC_VALUE + AK_Q_NPAREGO](self.b, own, 0, work, none)
                    return
                work += 8 * self.s * self.boxes * self.m * (1 << (self.q + (self.f if k == AK_Q_EHVI else 0)))
                if k == AK_Q_EHVI:
                    c.run[BC_VALUE + AK_Q_EHVI](self.b, own, 0, work, none)
                else:
                    c.run[BC_VALUE + AK_Q_NEHVI](self.b, own, 0, work, none)
                return
        if k == AK_MEAN:
            c.run[BC_VALUE + AK_MEAN, WHOLE](self.b, 0, 0, work, none)
        elif k == AK_PI:
            c.run[BC_VALUE + AK_PI, WHOLE](self.b, 0, 0, work, none)
        elif k == AK_EI:
            c.run[BC_VALUE + AK_EI, WHOLE](self.b, 0, 0, work, none)
        elif k == AK_LOG_EI:
            c.run[BC_VALUE + AK_LOG_EI, WHOLE](self.b, 0, 0, work, none)
        elif k == AK_UCB:
            c.run[BC_VALUE + AK_UCB, WHOLE](self.b, 0, 0, work, none)
        elif k == AK_CEI:
            c.run[BC_VALUE + AK_CEI, WHOLE](self.b, 0, 0, work, none)
        elif k == AK_LOG_CEI:
            c.run[BC_VALUE + AK_LOG_CEI, WHOLE](self.b, 0, 0, work, none)
        elif k == AK_KG:
            c.run[BC_VALUE + AK_KG, WHOLE](self.b, 0, 0, 4 * self.s * (self.f + 1), none)
        elif k >= AK_Q_EI:
            var slots = bo_sample_slots(self.m, self.q, self.f, self.s)
            work = self.m * self.q * (self.f * self.f + 4 * self.s * (self.f + self.q + 40))
            if k == AK_Q_EI:
                c.run[BC_VALUE + AK_Q_EI, WHOLE](self.b, slots, 0, work, none)
            elif k == AK_Q_LOG_EI:
                c.run[BC_VALUE + AK_Q_LOG_EI, WHOLE](self.b, slots, 0, work, none)
            elif k == AK_Q_UCB:
                c.run[BC_VALUE + AK_Q_UCB, WHOLE](self.b, slots, 0, work, none)
            else:
                c.run[BC_VALUE + AK_Q_NEI, WHOLE](self.b, slots, 0, work, none)

    def evaluate[C: WordColumn](mut self, mut c: C, a: QuadArgs) raises:
        """The points the searches ask, answered."""
        c.run[BC_ASKED](self.b, 0, 0, 4 * a.i4, a)
        self.moments(c)
        self.value(c)
        self.pull(c)
        c.run[BC_TOLD](self.b, 0, 0, 4 * a.i4, a)


def bo_points_rooms(mut frame: BoFrame, m: Int, n: Int, d: Int, f: Int, b: Int, q: Int, pulls: Bool):
    """The parts of one evaluation behind what the frame has given out."""
    var points = b * q
    frame.set(W_N, n)
    frame.set(W_D, d)
    frame.set(W_M, m)
    frame.set(W_B, b)
    frame.set(W_Q, q)
    frame.set(W_F, f)
    frame.room(W_X, points * d)
    frame.room(W_XU, points * d)
    frame.room(W_KS, m * points * n)
    frame.room(W_V, m * points * n)
    frame.room(W_VB, m * points * n if pulls else 0)
    frame.room(W_KB, m * points * n if pulls else 0)
    frame.room(W_MEAN, m * points)
    frame.room(W_COV, m * points * (f + q))
    frame.room(W_GM, m * points)
    frame.room(W_GC, m * points * (f + q))
    frame.room(W_GX, points * d if pulls else 0)
    frame.room(W_VAL, b)


def bo_part(m: Int, n: Int, d: Int, f: Int, b: Int, q: Int) -> Int:
    """How many of b batches run at a time."""
    return max(1, min(b, _PART_WORDS // max(q * (4 * m * n + 2 * m * (f + q + 1) + 3 * d), 1)))


# ---------------------------------------------------------------- the posterior


struct BoAsk(Movable):
    """A posterior's request: the points, what is answered (address 0: not asked) or, `pulls`, the gradients given and where theirs goes."""

    var b: Int
    var q: Int
    var x: BoGiven
    var noise: Bool
    var pulls: Bool
    var mean: BoGiven
    var variance: BoGiven
    var covariance: BoGiven
    var to: BoGiven

    def __init__(out self, b: Int, q: Int, x: BoGiven):
        self.b = b
        self.q = q
        self.x = x
        self.noise = False
        self.pulls = False
        self.mean = BoGiven()
        self.variance = BoGiven()
        self.covariance = BoGiven()
        self.to = BoGiven()


def bo_posterior_on[C: WordColumn](model: BoGiven, m: Int, n: Int, d: Int, g: BoAsk) raises:
    """The posterior at g's points: a mean and a variance a batch, a point, an output, and covariances a batch, an output, q x q. A posterior that
    answers no covariance takes each point as a batch of its own (the entry's)."""
    var each = bo_part(m, n, d, 0, g.b, g.q)
    var q = g.q
    var frame = BoFrame()
    frame.room(W_MODEL, model_words(m, n, d))
    bo_points_rooms(frame, m, n, d, 0, each, q, g.pulls)
    var spread = frame.total
    var turned = spread + m * each * q          # the answers, or the gradients given, in the caller's order
    var turned_variance = turned + m * each * q
    var turned_covariance = turned_variance + m * each * q
    var c = C(turned_covariance + m * each * q * q, 1)
    c.load(frame.at(W_MODEL), model.address, model_words(m, n, d), model.wide, model.there)
    var first = 0
    while first < g.b:  # driver-loop: over the parts of the batches (one unless they are very many)
        var b = min(each, g.b - first)
        frame.set(W_B, b)
        c.put(0, frame.words.copy())
        var points = BoPoints(-1, m, n, d, 0, 0, b, q, frame)
        c.load(frame.at(W_X), g.x.past(first * q * d).address, b * q * d, g.x.wide, g.x.there)
        points.moments(c)
        var count = b * q * m
        if g.pulls:
            var given: List[Int] = [0, 0, 0]
            if g.mean.address != 0:
                given[0] = turned
                c.load(turned, g.mean.past(first * q * m).address, count, g.mean.wide, g.mean.there)
            if g.variance.address != 0:
                given[1] = turned_variance
                c.load(turned_variance, g.variance.past(first * q * m).address, count, g.variance.wide, g.variance.there)
            if g.covariance.address != 0:
                given[2] = turned_covariance
                c.load(turned_covariance, g.covariance.past(first * m * q * q).address, b * m * q * q, g.covariance.wide, g.covariance.there)
            c.run[BC_SEEDED](count, 0, 0, 4 * q, QuadArgs(given[0], given[1], given[2]))
            points.pull(c)
            c.give(frame.at(W_GX), b * q * d, g.to.past(first * q * d).address, g.to.wide, g.to.there)
        else:
            c.run[BC_SPREAD](count, 0, 0, 8, QuadArgs(spread, 0, 1 if g.noise else 0))
            c.run[BC_TURN](count, 0, 0, 2, QuadArgs(frame.at(W_MEAN), turned, b * q, m))
            c.run[BC_TURN](count, 0, 0, 2, QuadArgs(spread, turned_variance, b * q, m))
            c.give(turned, count, g.mean.past(first * q * m).address, g.mean.wide, g.mean.there)
            c.give(turned_variance, count, g.variance.past(first * q * m).address, g.variance.wide, g.variance.there)
            if g.covariance.address != 0:  # (an output, a batch, q x q: into a batch, an output, q x q, the noise on the diagonals)
                c.run[BC_BLOCKS](b * m * q * q, 0, 0, 8, QuadArgs(turned_covariance, spread))
                c.give(turned_covariance, b * m * q * q, g.covariance.past(first * m * q * q).address, g.covariance.wide, g.covariance.there)
        first += b
    c.finish()


# ---------------------------------------------------------------- an acquisition function's array


def bo_frame_images(mut frame: BoFrame, head: BoHead):
    """The parts of an acquisition function's array that stands right behind the frame."""
    var at = frame.total
    var places = head.places()
    var fields: List[Int] = [W_LIMITS, W_MODEL, W_XF, W_MF, W_VF, W_LF, W_REF, W_TOP, W_ZF, W_BOXES]
    frame.set(W_HEAD, at)
    for k in range(len(fields)):  # small-loop(the parts)
        frame.set(fields[k], at + places[k])
    frame.set(W_S, head.whole(AH_S))
    frame.set(W_GOALS, head.whole(AH_GOALS))
    frame.set(W_CELLS, head.whole(AH_CELLS))
    frame.total = at + places[len(places) - 1]


def _table_of[C: WordColumn](mut c: C, dims: Int, seed: UInt64, where: String) raises:
    if dims > SOBOL_MAX_DIM:
        raise Error("ValueError: " + where + ": the points and outputs take " + String(dims) + " dimensions of a Sobol sequence, which has at most "
                    + String(SOBOL_MAX_DIM))
    var table = sobol_table(dims, True, seed)
    c.put_table(table.words[].copy())


def _goals_loaded[C: WordColumn](mut c: C, head: BoHead, at: Int, weights: Int, volume: BoGiven, wider: Bool) raises:
    """What a function of several objectives is told of them, into its part W_BOXES: the reference point and, where they are given, the boxes, no
    lower corner below it; or the weights of a scalarization, whose two numbers an objective are made when the front's means are known. `wider`: as
    another array has it."""
    var kind = head.whole(AH_KIND)
    var goals = head.whole(AH_GOALS)
    if wider:
        var count = goals  # (of a front that is drawn: its boxes are made anew)
        if kind == AK_Q_NPAREGO:
            count = 2 * goals + 1
        elif kind == AK_Q_EHVI:
            count = goals + 2 * head.whole(AH_CELLS) * goals
        c.load(at, volume.address, count, volume.wide, volume.there)
        return
    var words = List[UInt64](capacity=goals)
    for e in range(goals):  # small-loop(the objectives)
        words.append(dw(head.goals[e]))
    if kind == AK_Q_NPAREGO:
        c.put(weights, words^)
        c.put(at + 2 * goals, List[UInt64](length=1, fill=dw(head.goals[goals])))
        return
    c.put(at, words^)
    if kind != AK_Q_NEHVI:
        var boxes = head.whole(AH_CELLS)
        c.load(at + goals, volume.address, 2 * boxes * goals, volume.wide, volume.there)
        c.run[BC_CUT](boxes * goals, 0, 0, 1, QuadArgs(at, goals))


def bo_make_on[C: WordColumn](head: BoHead, model: BoGiven, ready: BoGiven, held: Int, baseline: BoGiven, pending: BoGiven, volume: BoGiven,
                            address: Int, there: Bool, where: String) raises:
    """The array of `head`, whose front is the baseline's AH_FB points and then the pending ones, as float64 words at `address`. `held` above 0: the
    front's first `held` points are another array's front, `ready`, in the unit box, and the pending ones alone are new. Where head.kept names rows
    of the baseline, `baseline` holds AH_GIVEN less the pending ones' count and those rows are taken. `volume`, of several objectives: the boxes of a
    front that is given, (2, boxes, M) numbers; of a wider front the other array's part W_BOXES."""
    var kind = head.whole(AH_KIND)
    var m = head.whole(AH_M)
    var n = head.whole(AH_N)
    var d = head.whole(AH_D)
    var f = head.whole(AH_F)
    var base = head.whole(AH_FB)
    var s = head.whole(AH_S)
    var frame = BoFrame()
    bo_frame_images(frame, head)
    var image = frame.at(W_HEAD)
    var whole = frame.words.copy()  # (what the launches after the front's own posterior read)
    whole[W_N] = UInt64(n)
    whole[W_D] = UInt64(d)
    whole[W_M] = UInt64(m)
    whole[W_F] = UInt64(f)
    whole[W_B] = UInt64(1)
    whole[W_Q] = UInt64(1)
    var jitters = 0
    var given = f          # the points given, and those of them that are the baseline's
    var rows = base
    if len(head.kept) > 0:
        given = head.whole(AH_GIVEN)
        rows = given - (f - base)
    var whole_rows = 0
    if f > 0:
        # the front as one batch of f points with no front: its posterior is written where the array keeps it
        bo_points_rooms(frame, m, n, d, 0, 1, f, False)
        frame.set(W_XU, frame.at(W_XF))
        frame.set(W_V, frame.at(W_VF))
        frame.set(W_MEAN, frame.at(W_MF))
        jitters = frame.total
        frame.total += m
        whole_rows = frame.total
        frame.total += rows * d if len(head.kept) > 0 else 0
    var goals = head.whole(AH_GOALS)
    var boxes = head.whole(AH_CELLS)
    var drawn = frame.total       # of AK_Q_NEHVI: every sample of the front's outcomes, and the objectives of each in ascending order
    var ascending = drawn + s * goals * f
    var weights = frame.total     # of AK_Q_NPAREGO: the weights as given
    if kind == AK_Q_NEHVI:
        frame.total = ascending + s * (goals - 1) * f
    elif kind == AK_Q_NPAREGO:
        frame.total += goals
    var c = C(frame.total, 1)
    var numbers = List[UInt64](capacity=AH_LEN + 2 * m)
    for k in range(AH_LEN):  # small-loop(the head)
        numbers.append(dw(head.numbers[k] if k != AH_GIVEN else Float64(given)))
    for k in range(2 * m):  # small-loop(two bounds an output)
        numbers.append(dw(head.limits[k]))
    c.put(image, numbers^)
    if kind == AK_KG or kind == AK_Q_EHVI or kind == AK_Q_NEHVI:
        # (these write no factor, no two numbers a sample or no normal numbers: a part that nothing reads holds 0, so the array is the same words
        # on every column)
        c.run[BC_CLEAR](frame.at(W_BOXES) - frame.at(W_LF), 0, 0, 1, QuadArgs(frame.at(W_LF)))
    c.load(frame.at(W_MODEL), model.address, model_words(m, n, d), model.wide, model.there)
    if goals > 0:
        _goals_loaded(c, head, frame.at(W_BOXES), weights, volume, held > 0)
    if f > 0:
        c.put(0, frame.words.copy())
        var before = held if held > 0 else base
        var places = head.places()
        var origin = image + places[len(places) - 2]
        var from_ = List[UInt64](capacity=f)
        for t in range(f):  # small-loop(the front's points: which of the ones given each is)
            from_.append(dw(Float64(t if len(head.kept) == 0 else (head.kept[t] if t < base else rows + t - base))))
        c.put(origin, from_^)
        if held > 0:
            c.load(frame.at(W_XU), ready.address, held * d, ready.wide, ready.there)
        elif len(head.kept) > 0:
            c.load(whole_rows, baseline.address, rows * d, baseline.wide, baseline.there)
            c.run[BC_GATHER](base * d, 0, 0, 2, QuadArgs(frame.at(W_X), whole_rows, origin, d))
        else:
            c.load(frame.at(W_X), baseline.address, base * d, baseline.wide, baseline.there)
        c.load(frame.at(W_X) + before * d, pending.address, (f - before) * d, pending.wide, pending.there)
        var points = BoPoints(-1, m, n, d, 0, 0, 1, f, frame)
        points.ready = held
        points.moments(c)
        if kind == AK_KG:
            bo_came_home()
            var means = c.take(frame.at(W_MEAN), f)  # (the largest one: a number the head keeps)
            var top = -1.0e308
            for j in range(f):  # small-loop(the grid's means)
                top = max(top, head.numbers[AH_SIGN] * dv(means[j]))
            c.put(image + AH_TOP, List[UInt64](length=1, fill=dw(top)))
        else:
            c.run[BC_JITTER](m, 0, 0, 4, QuadArgs(jitters))
            for j in range(max(f - 1, 1)):  # driver-loop: over the factor's columns (fit.mojo `likelihood`)
                c.run[BC_FACTOR](m * (f - j), 0, 0, j + 4, QuadArgs(j, frame.at(W_COV), Int(whole[W_LF]), f, jitters, 0))
    if kind >= AK_Q_EI:
        if f > 0:
            _table_of(c, m * f, head.seed(), where)
            c.run[BC_NORMAL](s * m * f, 0, 0, 200, QuadArgs(Int(whole[W_ZF]), m * f, 0, m * f))
        c.put(0, whole^)
        var slots = m * f + m
        var work = m * f * f + 60 * f
        if kind == AK_Q_NEHVI:
            # (each sample of the front has boxes of its own, found here once: a batch of points reads them)
            c.run[BC_DRAWN](s, 0, 0, work, QuadArgs(drawn))
            c.run[BC_ASCEND](s * (goals - 1) * f, 0, 0, 2 * f, QuadArgs(drawn, ascending))
            c.run[BC_BOXES](s * boxes, 0, 0, 2 * f * goals, QuadArgs(drawn, ascending))
        elif kind == AK_Q_EHVI:
            # (its boxes are given; of the pending points every sample is drawn here once, and the volume they have by themselves summed)
            if f > 0:
                c.run[BC_DRAWN](s, 0, 0, work, QuadArgs(frame.at(W_BOXES) + goals + 2 * boxes * goals))
            c.run[BC_WAITING](s, 2 * goals + m * f, 0, 8 * boxes * goals * (f + 1) * (1 << f), QuadArgs())
        elif kind == AK_Q_NPAREGO:
            if held == 0:
                c.run[BC_SCALED](goals, 0, 0, 2 * f, QuadArgs(weights))
            c.run[BC_REFERENCE, AK_Q_NPAREGO](s, slots, 0, work, QuadArgs())
        elif kind == AK_Q_LOG_EI:
            c.run[BC_REFERENCE, AK_Q_LOG_EI](s, slots, 0, work, QuadArgs())
        elif kind == AK_Q_UCB:
            c.run[BC_REFERENCE, AK_Q_UCB](s, slots, 0, work, QuadArgs())
        else:
            c.run[BC_REFERENCE, AK_Q_EI](s, slots, 0, work, QuadArgs())
    c.give(image, head.words(), address, True, there)
    c.finish()


# ---------------------------------------------------------------- its values


def bo_opened[C: WordColumn](mut c: C, head: BoHead, acqf: BoGiven, frame: BoFrame, q: Int, normals: Int, where: String) raises:
    """The array on the column, and the q points' own normal numbers: the columns of the sequence behind the front's."""
    var m = head.whole(AH_M)
    var f = head.whole(AH_F)
    var s = head.whole(AH_S)
    c.load(frame.at(W_HEAD), acqf.address, head.words(), acqf.wide, acqf.there)
    if normals > 0:
        _table_of(c, m * (f + q), head.seed(), where)
        c.run[BC_NORMAL](s * m * q, 0, 0, 200, QuadArgs(normals, m * q, m * f, m * (f + q)))


def bo_normals(mut frame: BoFrame, head: BoHead, q: Int) -> Int:
    var kind = head.whole(AH_KIND)
    if kind != AK_KG and kind < AK_Q_EI:
        return 0
    frame.room(W_ZQ, head.whole(AH_S) * head.whole(AH_M) * q)
    return frame.at(W_ZQ)


def bo_value_on[C: WordColumn](head: BoHead, acqf: BoGiven, x: BoGiven, b_all: Int, q: Int, given: BoGiven, to: BoGiven, where: String,
                             most: Int = 0) raises:
    """The values at b_all batches of q points, a number a batch, at `to`; or, `given` (a number a batch) being there, its pull in the points.
    `most`: the most batches that run at a time (0: what the words of a part allow)."""
    var m = head.whole(AH_M)
    var n = head.whole(AH_N)
    var d = head.whole(AH_D)
    var f = head.whole(AH_F)
    var pulls = given.address != 0
    var each = bo_part(m, n, d, f, b_all, q)
    if most > 0:
        each = min(each, most)
    var frame = BoFrame()
    bo_frame_images(frame, head)
    var normals = bo_normals(frame, head, q)
    bo_points_rooms(frame, m, n, d, f, each, q, pulls)
    var weights = frame.total
    var c = C(weights + (each if pulls else 0), 1)
    bo_opened(c, head, acqf, frame, q, normals, where)
    var first = 0
    while first < b_all:  # driver-loop: over the parts of the batches (one unless they are very many)
        var b = min(each, b_all - first)
        frame.set(W_B, b)
        c.put(0, frame.words.copy())
        var points = BoPoints(head.whole(AH_KIND), m, n, d, f, head.whole(AH_S), b, q, frame)
        c.load(frame.at(W_X), x.past(first * q * d).address, b * q * d, x.wide, x.there)
        points.moments(c)
        points.value(c)
        if pulls:
            points.pull(c)
            c.load(weights, given.past(first).address, b, given.wide, given.there)
            c.run[BC_WEIGHED](b * q * d, 0, 0, 2, QuadArgs(frame.at(W_GX), weights, q * d))
            c.give(frame.at(W_GX), b * q * d, to.past(first * q * d).address, to.wide, to.there)
        else:
            c.give(frame.at(W_VAL), b, to.past(first).address, to.wide, to.there)
        first += b
    c.finish()


# ---------------------------------------------------------------- its optimization


struct BoSeek(Movable):
    """What an optimization is asked, over batches of q points in a box."""

    var q: Int
    var restarts: Int
    var raw: Int
    var seed: UInt64
    var maxiter: Int
    var bounds: List[Float64]  # d lower ones, d upper ones
    var starts: BoGiven        # `given` batches beside the raw ones
    var given: Int
    var every: Bool            # every search's end, not the best one's

    def __init__(out self, q: Int, restarts: Int, raw: Int, var bounds: List[Float64]):
        self.q = q
        self.restarts = restarts
        self.raw = raw
        self.seed = 0
        self.maxiter = 200
        self.bounds = bounds^
        self.starts = BoGiven()
        self.given = 0
        self.every = False


def bo_chosen_starts(values: List[Float64], count: Int) -> List[Int]:
    """The places of the `count` largest values, the first of equal ones first; one that is no number stands behind the others."""
    var order = List[Int](capacity=len(values))
    for k in range(len(values)):  # small-loop(the raw points)
        order.append(k)

    def before(a: Int, b: Int) {imm values} -> Bool:
        var one = values[a]
        var two = values[b]
        var none = one != one
        if none != (two != two):
            return not none
        if not none and one != two:
            return one > two
        return a < b

    # (one sort, and not a pass over the pool for each start: both may be large)
    sort(Span(order), before)
    var chosen = List[Int](capacity=count)
    for r in range(min(count, len(order))):  # small-loop(the starts)
        chosen.append(order[r])
    return chosen^


def bo_optimize_on[C: WordColumn](head: BoHead, acqf: BoGiven, g: BoSeek, to: BoGiven, where: String) raises -> List[Float32]:
    """The best batch, q d numbers, at `to` (g.every: each search's), and the value there. The raw points and the ones given are evaluated, the
    best `restarts` of them are the starts."""
    var m = head.whole(AH_M)
    var n = head.whole(AH_N)
    var d = head.whole(AH_D)
    var f = head.whole(AH_F)
    var s = head.whole(AH_S)
    var kind = head.whole(AH_KIND)
    var q = g.q
    var variables = q * d
    var pool = g.raw + g.given
    var restarts = min(g.restarts, pool)
    var each = max(bo_part(m, n, d, f, pool, q), restarts)
    var frame = BoFrame()
    bo_frame_images(frame, head)
    var normals = bo_normals(frame, head, q)
    bo_points_rooms(frame, m, n, d, f, each, q, True)
    var active = frame.total
    var raw = active + restarts
    var box = raw + pool * variables
    var chosen = box + 2 * d
    var ends = chosen + restarts
    var found_values = ends + restarts * variables  # the pool's values, all of its parts'
    var search = BoSearch(variables, restarts)
    var c = C(found_values + pool, search.words)
    bo_opened(c, head, acqf, frame, q, normals, where)
    var corners = List[UInt64](length=2 * d, fill=D64_ZERO)
    var bounds = List[Float32](length=2 * variables, fill=Float32(0))
    for j in range(d):  # small-loop(the variables)
        corners[j] = dw(g.bounds[j])
        corners[d + j] = dw(g.bounds[d + j] - g.bounds[j])
    for e in range(variables):  # small-loop(the variables of a batch)
        bounds[e] = Float32(g.bounds[e % d])
        bounds[variables + e] = Float32(g.bounds[d + e % d])
    c.put(box, corners^)
    if g.raw > 0:
        _table_of(c, variables, g.seed, where)
        frame.set(W_B, 1)
        c.put(0, frame.words.copy())
        c.run[BC_RAW](g.raw * variables, 0, 0, 80, QuadArgs(raw, box, 0, variables))
    c.load(raw + g.raw * variables, g.starts.address, g.given * variables, g.starts.wide, g.starts.there)
    # the pool's values
    var values = List[Float64](capacity=pool)
    var x = frame.at(W_X)
    var value_at = frame.at(W_VAL)
    var first = 0
    while first < pool:  # driver-loop: over the parts of the pool (one unless it is very large)
        var b = min(each, pool - first)
        frame.set(W_B, b)
        frame.set(W_X, raw + first * variables)
        frame.set(W_VAL, found_values + first)
        c.put(0, frame.words.copy())
        var points = BoPoints(kind, m, n, d, f, s, b, q, frame)
        points.moments(c)
        points.value(c)
        first += b
    frame.set(W_X, x)
    frame.set(W_VAL, value_at)
    bo_came_home()
    var told = c.take(found_values, pool)  # (one wait for all the parts)
    for k in range(pool):  # small-loop(the pool's values: what the starts are chosen by)
        values.append(dv(told[k]))
    var places = bo_chosen_starts(values, restarts)
    var words = List[UInt64](capacity=restarts)
    for r in range(restarts):  # small-loop(the starts)
        words.append(UInt64(places[r]))
    c.put(chosen, words^)
    frame.set(W_B, restarts)
    frame.set(W_ACT, active)
    c.put(0, frame.words.copy())
    c.run[BC_CHOSEN](restarts * variables, 0, 0, 2, QuadArgs(raw, chosen, search.starts, 0, variables))
    var points = BoPoints(kind, m, n, d, f, s, restarts, q, frame)
    var info = search.run(c, points, bounds^, g.maxiter, Float32(1.0e-5), Float32(1.0e-8), where)
    var best = bo_best(info, 0, restarts)
    if best < 0:
        raise Error("ValueError: " + where + ": the acquisition function has no finite value at any start: check best_f, the constraints and the "
                    + "model")
    c.run[BC_TAKEN](restarts * variables, 0, 0, 2, QuadArgs(search.x, ends))
    var found = List[Float32]()
    if g.every:
        c.give(ends, restarts * variables, to.address, to.wide, to.there)
        for r in range(restarts):  # small-loop(the searches)
            found.append(-info[r * MI_LEN + MI_FUN])
    else:
        c.give(ends + best * variables, variables, to.address, to.wide, to.there)
        found.append(-info[best * MI_LEN + MI_FUN])
    c.finish()
    return found^
