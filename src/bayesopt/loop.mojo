# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LOOP OF A BAYESIAN OPTIMIZATION: what to try next, given what was tried.

THE RECORD is one float64 array on the host: RS_LEN settings, 2 d bounds, two bounds an outcome (NaN: none), then the n points tried and their n m
outcomes, the objective first. It is the whole of an ask / tell optimizer, so an experiment that runs outside the library is served by three calls:
the next points, the record with their outcomes, the best so far. A host array because its numbers come from outside, a handful a turn; the fit and
the search it is read by run on the column, their model and acquisition function in words that stay there (`BoRoom`).

A SUGGESTION. While fewer than `num_initial` points were tried: the next points of a scrambled Sobol sequence in the box. Then: the process is fitted
to every outcome, an acquisition function made of it, and that optimized from raw points and the best point tried. More than one point is found one
after another, the ones before pending, so that they spread. The same record gives the same points on every column.

THE CLOSED LOOP asks and tells itself, its objective a saved program (usermodel/replay.mojo) that is run where the library runs. State: none."""
from core.d64_words import dto_f32, dto_int, dv, dw
from core.device_lent import lent_home
from core.fn_f5_shared import f5_lent
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.member_schema_types import SCHEMA_VALUE_TEXT
from core.member_state_entry import member_state_find
from core.session_context import sequence_ctx
from max.gpu.host import DeviceBuffer
from optimize.quad_words import QuadArgs
from randstreams.qmc import SOBOL_MAX_DIM, sobol_table
from usermodel.replay import Lent, ProgramReplay
from bayesopt.acquire import BoHead, BoSeek, bo_frame_images, bo_make_on, bo_optimize_on, bo_value_on
from optimize.word_column import WordColumn
from bayesopt.fit import BoFit, BoFrame, BoGiven, bo_fit_on
from bayesopt.fit_pull import bo_fit_pull_on
from bayesopt.model_pull import bo_front_bar_on, bo_host_doubles, bo_optimum_bar_on
from bayesopt.search import bo_came_home
from bayesopt.words import (
    AH_BEST, AH_BETA, AH_D, AH_F, AH_FAT, AH_FB, AH_GIVEN, AH_KIND, AH_LIMITED, AH_M, AH_N, AH_S, AK_KG, AK_LOG_CEI, AK_LOG_EI, AK_Q_EI, AK_Q_LOG_EI,
    AK_Q_NEI, AK_Q_UCB, AK_UCB, BC_AVOIDED, BC_BEST, BC_CLEAR, BC_INCUMBENT, BC_KEPT, BC_PICK, BC_RAW, BC_TALLY, BO_RUN, PK_SLOPES, STATE_MAGIC, W_B, W_D, W_F, W_HEAD, W_LEN,
    W_M, W_N, W_PICK, W_Q, model_words,
)

# ---- the record's settings
comptime RS_MAGIC = 0
comptime RS_D = 1
comptime RS_M = 2
comptime RS_N = 3
comptime RS_INITIAL = 4
comptime RS_ACQUISITION = 5
comptime RS_MAXIMIZE = 6
comptime RS_SEED_LOW = 7
comptime RS_SEED_HIGH = 8
comptime RS_RAW = 9
comptime RS_RESTARTS = 10
comptime RS_LIMITED = 11
comptime RS_BETA = 12
comptime RS_LEN = 16

comptime ACQUISITION_LOG_EI = 0
comptime ACQUISITION_UCB = 1
comptime ACQUISITION_NEI = 2

#: the base samples of the functions a suggestion of several points takes
comptime _SAMPLES = 128


struct BoRoom(Movable):
    """`count` 64-bit words where a column runs."""

    var host: List[UInt64]
    var there: List[DeviceBuffer[DType.uint64]]

    def __init__(out self, count: Int) raises:
        self.host = List[UInt64]()
        self.there = List[DeviceBuffer[DType.uint64]]()
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            self.host.resize(max(count, 1), UInt64(0))
        else:
            self.there.append(sequence_ctx().enqueue_create_buffer[DType.uint64](max(count, 1)))

    def given(self) -> BoGiven:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return BoGiven(Int(self.host.unsafe_ptr()), True, False)
        else:
            return BoGiven(Int(self.there[0].unsafe_ptr()), True, True)


struct BoRecord(Copyable, Movable):
    """The record, as its numbers."""

    var numbers: List[Float64]

    def __init__(out self, d: Int, m: Int):
        self.numbers = List[Float64](length=RS_LEN + 2 * d + 2 * m, fill=0.0)
        self.numbers[RS_MAGIC] = Float64(STATE_MAGIC)
        self.numbers[RS_D] = Float64(d)
        self.numbers[RS_M] = Float64(m)

    def __init__(out self, var numbers: List[Float64], where: String) raises:
        """The record an array holds."""
        self.numbers = numbers^
        var fine = len(self.numbers) >= RS_LEN and self.numbers[RS_MAGIC] == Float64(STATE_MAGIC)
        if fine:
            var d = self.whole(RS_D)
            var m = self.whole(RS_M)
            var n = self.whole(RS_N)
            fine = d >= 1 and m >= 1 and n >= 0 and len(self.numbers) == RS_LEN + 2 * d + 2 * m + n * (d + m)
        if not fine:
            raise Error("TypeError: " + where + ": state must be a bayesopt.BayesOptimizer, or the float64 array one holds")

    def whole(self, field: Int) -> Int:
        return Int(self.numbers[field])

    def bounds(self) -> List[Float64]:
        """The d lower bounds, then the upper ones."""
        var numbers = List[Float64](capacity=2 * self.whole(RS_D))
        for j in range(2 * self.whole(RS_D)):  # small-loop(the variables)
            numbers.append(self.numbers[RS_LEN + j])
        return numbers^

    def limits_at(self) -> Int:
        return RS_LEN + 2 * self.whole(RS_D)

    def points_at(self) -> Int:
        return self.limits_at() + 2 * self.whole(RS_M)

    def outcomes_at(self) -> Int:
        return self.points_at() + self.whole(RS_N) * self.whole(RS_D)

    def given(self, at: Int) -> BoGiven:
        """The numbers from place `at` on; the record outlives the call that reads them."""
        return BoGiven(Int(self.numbers.unsafe_ptr()) + 8 * at, True, False)

    def seed(self) -> UInt64:
        return UInt64(self.whole(RS_SEED_LOW)) | (UInt64(self.whole(RS_SEED_HIGH)) << 16)

    def told(self, points: List[Float64], outcomes: List[Float64]) -> BoRecord:
        """The record with `points` and their `outcomes` behind the ones it has."""
        var d = self.whole(RS_D)
        var more = len(points) // d
        var next = BoRecord(d, self.whole(RS_M))
        next.numbers.clear()
        next.numbers.reserve(len(self.numbers) + len(points) + len(outcomes))
        for k in range(self.outcomes_at()):  # PACK: the settings and the points
            next.numbers.append(self.numbers[k])
        next.numbers.extend(points.copy())
        for k in range(self.outcomes_at(), len(self.numbers)):  # PACK: the outcomes
            next.numbers.append(self.numbers[k])
        next.numbers.extend(outcomes.copy())
        next.numbers[RS_N] = Float64(self.whole(RS_N) + more)
        return next^


# ---------------------------------------------------------------- the best so far


def bo_incumbent_on[C: WordColumn](record: BoRecord) raises -> List[Float64]:
    """The best objective (its sign turned where the least is sought), its place, and whether it is within the bounds (bayesopt/fit_cells.mojo
    `bo_incumbent`). n is above 0."""
    var m = record.whole(RS_M)
    var n = record.whole(RS_N)
    var limits = W_LEN + n * m
    var to = limits + 2 * m
    var c = C(to + 3, 1)
    var sign = 1 if record.whole(RS_MAXIMIZE) != 0 else -1
    c.load(W_LEN, record.given(record.outcomes_at()).address, n * m, True, False)
    c.load(limits, record.given(record.limits_at()).address, 2 * m, True, False)
    c.run[BC_INCUMBENT](1, 0, 0, 8 * n * m, QuadArgs(W_LEN, n, m, limits, sign, to))
    bo_came_home()
    var words = c.take(to, 3)
    var found: List[Float64] = [dv(words[0]), dv(words[1]), dv(words[2])]
    return found^


# ---------------------------------------------------------------- a baseline's points that count


def bo_prune_on[C: WordColumn](mut head: BoHead, model: BoGiven, baseline: BoGiven, where: String) raises:
    """Leaves out of `head`, a noisy expected improvement about to be made, the points of `baseline` that are the reference of none of its samples:
    a front without them costs less and its samples count from the same outcomes. The baseline alone is made once for it; one number a point
    comes home. The points kept: head.kept, all of them where that stays empty."""
    var front = head.whole(AH_FB)
    if front < 2:
        return
    var waiting = head.whole(AH_F) - front
    var m = head.whole(AH_M)
    var s = head.whole(AH_S)
    var alone = head.copy()
    alone.numbers[AH_F] = Float64(front)
    var room = BoRoom(alone.words())
    var at = room.given()
    bo_make_on[C](alone, model, BoGiven(), 0, baseline, BoGiven(), BoGiven(), at.address, at.there, where)
    var frame = BoFrame()
    bo_frame_images(frame, alone)
    frame.set(W_M, m)
    frame.set(W_N, head.whole(AH_N))
    frame.set(W_D, head.whole(AH_D))
    frame.set(W_F, front)
    frame.set(W_B, 1)
    frame.set(W_Q, 1)
    frame.room(W_PICK, s * (PK_SLOPES + m))
    var none = frame.total  # (BC_PICK takes gradients in the samples' two numbers too: 0)
    var found = none + 2 * s
    var c = C(found + front, 1)
    c.load(frame.at(W_HEAD), at.address, alone.words(), at.wide, at.there)
    c.put(0, frame.words.copy())
    c.run[BC_CLEAR](2 * s, 0, 0, 1, QuadArgs(none))
    c.run[BC_PICK, AK_Q_EI](s, m * front + m, 0, m * front * front + 60 * front, QuadArgs(none, none + s))
    c.run[BC_KEPT](front, 0, 0, s, QuadArgs(found))
    bo_came_home()  # (which points are kept)
    var told = c.take(found, front)
    c.finish()
    _ = len(room.host) + len(room.there)  # read by the launches above
    var kept = List[Int]()
    for t in range(front):  # small-loop(the baseline's points)
        if dv(told[t]) > 0.0:
            kept.append(t)
    if len(kept) == front or len(kept) == 0:
        return
    head.numbers[AH_FB] = Float64(len(kept))
    head.numbers[AH_F] = Float64(len(kept) + waiting)
    head.numbers[AH_GIVEN] = Float64(front + waiting)
    head.kept = kept^


# ---------------------------------------------------------------- several points, one after another


def bo_greedy_on[C: WordColumn](head_in: BoHead, acqf: BoGiven, g: BoSeek, to: BoGiven, where: String) raises -> List[Float32]:
    """g.q points by themselves, at `to`, each found with the ones before it pending: the first by the function as it is, each other one by a
    function whose front has one point more, read where the search before wrote it. The value at each when it was found."""
    var d = head_in.whole(AH_D)
    var head = head_in.copy()
    head.kept = List[Int]()  # (a wider front is made of the front as it stands)
    var held = acqf
    var told = List[Float32](capacity=g.q)
    var rooms = List[BoRoom]()
    for k in range(g.q):  # driver-loop: over the points, each of which needs the ones before it
        var one = BoSeek(1, g.restarts, g.raw, g.bounds.copy())
        one.seed = g.seed + UInt64(k)
        one.maxiter = g.maxiter
        one.starts = g.starts
        one.given = g.given
        var value = bo_optimize_on[C](head, held, one, to.past(k * d), where)
        told.append(value[0])
        if k == g.q - 1:
            break
        var places = head.places()
        var before = head.whole(AH_F)
        var wider = head.widened()
        var room = BoRoom(wider.words())
        var at = room.given()
        bo_make_on[C](wider, held.past(places[1]), held.past(places[2]), before, BoGiven(), to.past(k * d), held.past(places[9]), at.address, at.there,
                      where)
        rooms.append(room^)
        held = at
        head = wider^
    _ = len(rooms)  # the functions the searches read
    return told^


def bo_avoided_on[C: WordColumn](choices: BoGiven, count: Int, avoid: BoGiven, rows: Int, d: Int, to: BoGiven) raises -> Int:
    """1 where one of `count` points is among the `rows` points of `avoid`, at least one, else 0, to the words at `to`; how many are not: one
    number comes home."""
    var second = count * d
    var found = second + rows * d
    var runs = (count + BO_RUN - 1) // BO_RUN
    var sums = found + count
    var c = C(sums + runs + 1, 1)
    c.load(0, choices.address, count * d, choices.wide, choices.there)
    c.load(second, avoid.address, rows * d, avoid.wide, avoid.there)
    c.run[BC_AVOIDED](count, 0, 0, rows * d, QuadArgs(found, 0, second, d, rows))
    c.give(found, count, to.address, to.wide, to.there)
    c.run[BC_TALLY](runs, 0, 0, BO_RUN, QuadArgs(sums, found, count, BO_RUN))
    c.run[BC_TALLY](1, 0, 0, runs, QuadArgs(sums + runs, sums, runs, runs))
    bo_came_home()  # (how many choices are to be avoided)
    var words = c.take(sums + runs, 1)
    c.finish()
    return count - dto_int(words[0])


def bo_discrete_on[C: WordColumn](head_in: BoHead, acqf: BoGiven, choices: BoGiven, count: Int, q: Int, unique: Bool, avoid: BoGiven, avoided: Int,
                                most: Int, to: BoGiven, where: String) raises -> List[Float32]:
    """The q best of `count` points, at `to`, one after another as `bo_greedy_on`; their values. `unique`: none is taken twice. None of the
    `avoided` points of `avoid` is taken. `most`: the most points evaluated at a time. The values stay on the column, which finds the best of
    them: its place and its value come home, a point."""
    var d = head_in.whole(AH_D)
    var head = head_in.copy()
    var held = acqf
    var rooms = List[BoRoom]()
    var told = List[Float32](capacity=q)
    var room_values = BoRoom(count)  # (a number a choice: which are to be avoided, then every turn's values)
    var values = room_values.given()
    # the words: which choices are taken; their values; a point; the runs' best; the best one's place and value
    var point = 2 * count
    var runs = (count + BO_RUN - 1) // BO_RUN
    var places_at = point + d
    var best_at = places_at + runs
    var c = C(best_at + 2, 1)
    if avoided > 0:
        var left = bo_avoided_on[C](choices, count, avoid, avoided, d, values)
        if left < (q if unique else 1):
            raise Error("ValueError: " + where + ": X_avoid leaves " + String(left) + " of the choices; q = " + String(q) + " are asked for")
        c.load(0, values.address, count, values.wide, values.there)
    else:
        c.run[BC_CLEAR](count, 0, 0, 1, QuadArgs(0))
    for k in range(q):  # driver-loop: over the points, each of which needs the ones before it
        bo_value_on[C](head, held, choices, count, 1, BoGiven(), values, where, most)
        c.load(count, values.address, count, values.wide, values.there)
        c.run[BC_BEST](runs, 0, 0, 2 * BO_RUN, QuadArgs(places_at, count, count, BO_RUN, 0))
        c.run[BC_BEST, 1](1, 0, 0, 2 * runs, QuadArgs(best_at, count, runs, 0, 0, places_at, 1 if unique else 0))
        bo_came_home()  # (the best one's place and value)
        var words = c.take(best_at, 2)
        var best = dto_int(words[0])
        if best < 0:
            raise Error("ValueError: " + where + ": the acquisition function is not a number at any choice that is left")
        told.append(dto_f32(words[1]))
        var row = choices.past(best * d)
        c.load(point, row.address, d, row.wide, row.there)
        c.give(point, d, to.past(k * d).address, to.wide, to.there)
        c.finish()
        if k == q - 1:
            break
        var places = head.places()
        var before = head.whole(AH_F)
        var wider = head.widened()
        var room = BoRoom(wider.words())
        var at = room.given()
        bo_make_on[C](wider, held.past(places[1]), held.past(places[2]), before, BoGiven(), row, held.past(places[9]), at.address, at.there, where)
        rooms.append(room^)
        held = at
        head = wider^
    _ = len(rooms)  # the functions the values were read of
    _ = len(room_values.host) + len(room_values.there)  # read by the launches above
    return told^


# ---------------------------------------------------------------- the next points


def _initial_on[C: WordColumn](record: BoRecord, first: Int, count: Int, where: String) raises -> List[Float32]:
    """Points `first` .. of the record's own sequence."""
    var d = record.whole(RS_D)
    if d > SOBOL_MAX_DIM:
        raise Error("ValueError: " + where + ": at most " + String(SOBOL_MAX_DIM) + " variables are taken")
    var box = W_LEN + count * d
    var c = C(box + 2 * d, 1)
    var frame = List[UInt64](length=W_LEN, fill=UInt64(0))
    frame[W_D] = UInt64(d)
    c.put(0, frame^)
    c.put(box, _box(record, True))
    var table = sobol_table(d, True, record.seed())
    c.put_table(table.words[].copy())
    c.run[BC_RAW](count * d, 0, 0, 80, QuadArgs(W_LEN, box, first, d))
    var found = List[Float32](length=count * d, fill=Float32(0))
    c.give(W_LEN, count * d, Int(found.unsafe_ptr()), False, False)
    c.finish()
    return found^


def _box(record: BoRecord, widths: Bool) -> List[UInt64]:
    var d = record.whole(RS_D)
    var words = List[UInt64](capacity=2 * d)
    for j in range(2 * d):  # small-loop(the variables)
        var v = record.numbers[RS_LEN + j]
        if widths and j >= d:
            v -= record.numbers[RS_LEN + j - d]
        words.append(dw(v))
    return words^


def _fit_of(record: BoRecord) -> BoFit:
    """The process of every outcome, the variables by the box, the objective turned so that more is better."""
    var d = record.whole(RS_D)
    var fit = BoFit(record.whole(RS_N), d, record.whole(RS_M), record.given(record.points_at()), record.given(record.outcomes_at()))
    fit.negated = record.whole(RS_MAXIMIZE) == 0
    var bounds = record.bounds()
    for j in range(2 * d):  # small-loop(the variables)
        fit.box.append(bounds[j] - bounds[j - d] if j >= d else bounds[j])
    return fit^


def _head_of(record: BoRecord, alone: Bool, waiting: Int, best: Float64) -> BoHead:
    """The acquisition function of a suggestion: a closed form for one point with none pending (`alone`), else one by samples."""
    var m = record.whole(RS_M)
    var n = record.whole(RS_N)
    var limited = record.whole(RS_LIMITED) != 0
    var chosen = record.whole(RS_ACQUISITION)
    var kind = AK_Q_LOG_EI
    if chosen == ACQUISITION_NEI:
        kind = AK_Q_NEI
    elif chosen == ACQUISITION_UCB:
        kind = AK_UCB if alone else AK_Q_UCB
    elif alone:
        kind = AK_LOG_CEI if limited else AK_LOG_EI
    var head = BoHead(kind, m, n, record.whole(RS_D))
    for k in range(2 * m):  # small-loop(two bounds an outcome)
        head.limits.append(record.numbers[record.limits_at() + k])
    head.numbers[AH_LIMITED] = 1.0 if limited else 0.0
    head.numbers[AH_BEST] = best
    head.numbers[AH_BETA] = record.numbers[RS_BETA]
    head.set_seed(record.seed() + UInt64(n))
    if kind == AK_Q_NEI:
        head.numbers[AH_FAT] = 0.0  # (q_noisy_expected_improvement's default)
    var base = n if kind == AK_Q_NEI else 0
    if kind != AK_UCB and kind != AK_LOG_EI and kind != AK_LOG_CEI:
        head.numbers[AH_S] = Float64(_SAMPLES)
        head.numbers[AH_F] = Float64(base + waiting)
        head.numbers[AH_FB] = Float64(base)
    return head^


def bo_suggest_bar_on[C: WordColumn](record: BoRecord, x: List[Float64], bar: List[Float64], where: String) raises -> List[Float64]:
    """The gradient in the record's points and outcomes of the gradient `bar` in the one point x that was suggested of it, none pending: back through
    the acquisition function's largest value, the function, the best outcome it counts from and the fit. 0 where x is of the sequence, and in the
    settings and bounds, which are constants."""
    var d = record.whole(RS_D)
    var m = record.whole(RS_M)
    var n = record.whole(RS_N)
    var answer = List[Float64](length=len(record.numbers), fill=0.0)
    if n < record.whole(RS_INITIAL) or n == 0:
        return answer^
    var best = bo_incumbent_on[C](record)
    var head = _head_of(record, True, 0, best[0])
    if head.whole(AH_KIND) >= AK_KG:
        raise Error("NotImplementedError: " + where + ": a point found by samples (acquisition='nei') has no derivative: the largest of a sample's "
                    + "outcomes has corners; take acquisition='log_ei' or 'ucb'")
    var fit = _fit_of(record)
    var model = BoRoom(model_words(m, n, d))
    var room = BoRoom(head.words())
    var room_bar = BoRoom(head.words())
    var model_bar = BoRoom(model_words(m, n, d))
    var at = model.given()
    var to = room.given()
    var here = room_bar.given()
    var there = model_bar.given()
    bo_fit_on[C](fit, at.address, at.there, where)
    bo_make_on[C](head, at, BoGiven(), 0, BoGiven(), BoGiven(), BoGiven(), to.address, to.there, where)
    bo_optimum_bar_on[C](head, to, x, bar, record.bounds(), here, where)
    bo_front_bar_on[C](head, to, here, there, BoGiven())
    var in_points = List[Float64](length=n * d, fill=0.0)
    var in_outcomes = List[Float64](length=n * m, fill=0.0)
    bo_fit_pull_on[C](fit, True, at, there, bo_host_doubles(in_points), bo_host_doubles(in_outcomes), BoGiven(), BoGiven(), 0, where)
    var c = C(1, 1)
    c.load(0, here.past(AH_BEST).address, 1, here.wide, here.there)
    bo_came_home()
    var words = c.take(0, 1)
    var in_best = dv(words[0])
    _ = len(model.host) + len(model.there) + len(room.host) + len(room.there)  # read by the launches above
    _ = len(room_bar.host) + len(room_bar.there) + len(model_bar.host) + len(model_bar.there)
    for k in range(n * d):  # PACK: the gradient in the points
        answer[record.points_at() + k] = in_points[k]
    for k in range(n * m):  # PACK: in the outcomes
        answer[record.outcomes_at() + k] = in_outcomes[k]
    # the best outcome is one of them; with none within the bounds, the least (bayesopt/fit_cells.mojo `bo_incumbent`)
    var sign = 1.0 if record.whole(RS_MAXIMIZE) != 0 else -1.0
    var place = Int(best[1])
    if best[2] == 0.0:
        place = 0
        for i in range(1, n):  # small-loop(the observations)
            if sign * record.numbers[record.outcomes_at() + i * m] < sign * record.numbers[record.outcomes_at() + place * m]:
                place = i
    answer[record.outcomes_at() + place * m] += sign * in_best
    return answer^


def bo_suggest_on[C: WordColumn](record: BoRecord, q: Int, pending: List[Float32], where: String) raises -> List[Float32]:
    """The next q points; `pending`: points that were asked for and not told yet, d numbers each."""
    var d = record.whole(RS_D)
    var m = record.whole(RS_M)
    var n = record.whole(RS_N)
    var waiting = len(pending) // d
    if n < record.whole(RS_INITIAL) or n == 0:
        return _initial_on[C](record, n + waiting, q, where)
    var model = BoRoom(model_words(m, n, d))
    var at = model.given()
    var fit = _fit_of(record)
    bo_fit_on[C](fit, at.address, at.there, where)
    var best = bo_incumbent_on[C](record)
    var head = _head_of(record, q == 1 and waiting == 0, waiting, best[0])
    var base = head.whole(AH_FB)
    if base > 0:
        bo_prune_on[C](head, at, record.given(record.points_at()), where)
    var room = BoRoom(head.words())
    var to = room.given()
    bo_make_on[C](head, at, BoGiven(), 0, record.given(record.points_at()) if base > 0 else BoGiven(),
                  BoGiven(Int(pending.unsafe_ptr())) if waiting > 0 else BoGiven(), BoGiven(), to.address, to.there, where)
    var seek = BoSeek(q, record.whole(RS_RESTARTS), record.whole(RS_RAW), record.bounds())
    seek.seed = record.seed() + UInt64(1 + n)
    seek.starts = record.given(record.points_at() + Int(best[1]) * d)
    seek.given = 1
    var found = List[Float32](length=q * d, fill=Float32(0))
    _ = bo_greedy_on[C](head, to, seek, BoGiven(Int(found.unsafe_ptr())), where)
    _ = len(model.host) + len(model.there)  # the model and the function, read by the launches above
    _ = len(room.host) + len(room.there)
    return found^


# ---------------------------------------------------------------- the closed loop


def _program_of(handle: Int, where: String) raises -> String:
    """The file of the saved program of the UserObjective `handle`."""
    if handle != 0:
        var entry = member_state_find(handle)
        ref record = entry[].record
        if record.name == "UserObjective":
            for k in range(len(record.keys)):  # small-loop(the specification's named values)
                if record.keys[k] == "program" and record.values[k].kind == SCHEMA_VALUE_TEXT and len(record.values[k].texts) == 0:
                    return record.values[k].text.copy()
    raise Error("TypeError: " + where + ": objective must be a mojolearn.optimize.UserObjective over a saved mojolearn.ops program of one point, (d,)")


struct _Objective(Movable):
    """The saved program over one point, run where the library runs."""

    var replay: ProgramReplay
    var d: Int
    var m: Int
    var there: List[DeviceBuffer[DType.float32]]

    def __init__(out self, path: String, d: Int, m: Int, most: Int, where: String) raises:
        """`most`: the most points of a turn."""
        self.replay = ProgramReplay(path, where)
        self.d = d
        self.m = m
        self.there = List[DeviceBuffer[DType.float32]]()
        try:
            self.replay.variables_are(d)
            if self.replay.outputs != m:
                raise Error("ValueError: " + where + ": the objective's program answers " + String(self.replay.outputs) + " numbers a point; "
                            + String(m) + " are taken: the objective, and an outcome for each row of outcome_constraints")
        except problem:
            self.replay.close()
            raise problem^
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            var ctx = sequence_ctx()
            self.there.append(ctx.enqueue_create_buffer[DType.float32](most * d))
            self.there.append(ctx.enqueue_create_buffer[DType.float32](most * m))

    def over(mut self, points: List[Float32], count: Int) raises -> List[Float32]:
        """The program's numbers at a turn's `count` points, m a point, which the record keeps: one replay a point over places of the turn's two
        arrays, which cross once each."""
        var values = List[Float32](length=count * self.m, fill=Float32(0))
        var from_: Int
        var to: Int
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            from_ = Int(points.unsafe_ptr())
            to = Int(values.unsafe_ptr())
        else:
            var ctx = sequence_ctx()
            var part = self.there[0].create_sub_buffer[DType.float32](0, count * self.d)
            ctx.enqueue_copy(dst_buf=part, src_ptr=points.unsafe_ptr())
            ctx.synchronize()
            _ = part^  # a view, read by the copy the wait ended
            from_ = Int(self.there[0].unsafe_ptr())
            to = Int(self.there[1].unsafe_ptr())
        for k in range(count):  # driver-loop: over the points of a turn: one replay of the program each
            self.replay.evaluate_slots(Lent(from_, k * self.d), Lent(0, 0), Lent(to, k * self.m), Lent(0, 0), Lent(0, 0), False)
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            values = lent_home[DType.float32](to, count * self.m)
        _ = len(points)  # read through its address above
        return values^


def bo_closed_on[C: WordColumn](var record: BoRecord, handle: Int, turns: Int, q: Int, where: String) raises -> BoRecord:
    """`turns` evaluations of the objective, q points a suggestion (the first ones by the sequence, all at once); the record at the end."""
    var d = record.whole(RS_D)
    var m = record.whole(RS_M)
    var most = min(turns, max(record.whole(RS_INITIAL) - record.whole(RS_N), q))  # (no later turn has more)
    var objective = _Objective(_program_of(handle, where), d, m, most, where)
    var left = turns
    var none = List[Float32]()
    try:
        while left > 0:  # driver-loop: over the turns of the optimization, each of which reads the outcomes of the ones before
            var n = record.whole(RS_N)
            var initial = record.whole(RS_INITIAL) - n
            var count = min(left, max(initial, q))
            var points = bo_suggest_on[C](record, count, none, where)
            var told = List[Float64](capacity=count * d)
            var outcomes = List[Float64](capacity=count * m)
            var values = objective.over(points, count)
            for e in range(count * d):  # small-loop(the turn's points: the record's numbers)
                told.append(Float64(points[e]))
            for e in range(count * m):  # small-loop(the turn's outcomes: the record's numbers)
                if values[e] - values[e] != Float32(0):
                    raise Error("ValueError: " + where + ": the objective's program answered a number that is not finite at evaluation "
                                + String(n + e // m))
                outcomes.append(Float64(values[e]))
            record = record.told(told, outcomes)
            left -= count
    except problem:
        objective.replay.close()
        raise problem^
    objective.replay.close()
    return record^
