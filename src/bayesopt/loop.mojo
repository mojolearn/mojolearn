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
from core.d64_words import dv, dw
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
from bayesopt.acquire import BoHead, BoSeek, bo_make_on, bo_optimize_on, bo_value_on
from optimize.word_column import WordColumn
from bayesopt.fit import BoFit, BoGiven, bo_fit_on
from bayesopt.fit_pull import bo_fit_pull_on
from bayesopt.model_pull import bo_front_bar_on, bo_host_doubles, bo_optimum_bar_on
from bayesopt.search import bo_came_home
from bayesopt.words import (
    AH_BEST, AH_BETA, AH_D, AH_F, AH_FB, AH_KIND, AH_LIMITED, AH_S, AK_KG, AK_LOG_CEI, AK_LOG_EI, AK_Q_LOG_EI, AK_Q_NEI, AK_Q_UCB, AK_UCB,
    BC_INCUMBENT, BC_RAW, STATE_MAGIC, W_D, W_LEN, model_words,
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


# ---------------------------------------------------------------- several points, one after another


def bo_greedy_on[C: WordColumn](head_in: BoHead, acqf: BoGiven, g: BoSeek, to: BoGiven, where: String) raises:
    """g.q points by themselves, at `to`, each found with the ones before it pending: the first by the function as it is, each other one by a
    function whose front has one point more, read where the search before wrote it."""
    var d = head_in.whole(AH_D)
    var head = head_in.copy()
    var held = acqf
    var rooms = List[BoRoom]()
    for k in range(g.q):  # driver-loop: over the points, each of which needs the ones before it
        var one = BoSeek(1, g.restarts, g.raw, g.bounds.copy())
        one.seed = g.seed + UInt64(k)
        one.maxiter = g.maxiter
        one.starts = g.starts
        one.given = g.given
        _ = bo_optimize_on[C](head, held, one, to.past(k * d), where)
        if k == g.q - 1:
            break
        var places = head.places()
        var before = head.whole(AH_F)
        var wider = head.copy()
        wider.numbers[AH_F] = Float64(before + 1)
        var room = BoRoom(wider.words())
        var at = room.given()
        bo_make_on[C](wider, held.past(places[1]), held.past(places[2]), before, BoGiven(), to.past(k * d), at.address, at.there, where)
        rooms.append(room^)
        held = at
        head = wider^
    _ = len(rooms)  # the functions the searches read


def bo_discrete_on[C: WordColumn](head_in: BoHead, acqf: BoGiven, choices: BoGiven, count: Int, q: Int, unique: Bool, to: BoGiven,
                                where: String) raises -> List[Float32]:
    """The q best of `count` points, at `to`, one after another as `bo_greedy_on`; their values. `unique`: none is taken twice."""
    var d = head_in.whole(AH_D)
    var head = head_in.copy()
    var held = acqf
    var rooms = List[BoRoom]()
    var taken = List[Bool](length=count, fill=False)
    var told = List[Float32](capacity=q)
    var moved = C(d, 1)
    for k in range(q):  # driver-loop: over the points, each of which needs the ones before it
        var values = List[Float32](length=count, fill=Float32(0))
        bo_came_home()  # (the choices' values)
        bo_value_on[C](head, held, choices, count, 1, BoGiven(), BoGiven(Int(values.unsafe_ptr())), where)
        var best = -1
        for e in range(count):  # small-loop(the choices' values, which the driver decides by)
            if taken[e] or values[e] != values[e]:
                continue
            if best < 0 or values[e] > values[best]:
                best = e
        if best < 0:
            raise Error("ValueError: " + where + ": the acquisition function is not a number at any choice that is left")
        taken[best] = unique
        told.append(values[best])
        var row = choices.past(best * d)
        moved.load(0, row.address, d, row.wide, row.there)
        moved.give(0, d, to.past(k * d).address, to.wide, to.there)
        moved.finish()
        if k == q - 1:
            break
        var places = head.places()
        var before = head.whole(AH_F)
        var wider = head.copy()
        wider.numbers[AH_F] = Float64(before + 1)
        var room = BoRoom(wider.words())
        var at = room.given()
        bo_make_on[C](wider, held.past(places[1]), held.past(places[2]), before, BoGiven(), row, at.address, at.there, where)
        rooms.append(room^)
        held = at
        head = wider^
    _ = len(rooms)  # the functions the values were read of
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
    bo_make_on[C](head, at, BoGiven(), 0, BoGiven(), BoGiven(), to.address, to.there, where)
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
    var room = BoRoom(head.words())
    var to = room.given()
    bo_make_on[C](head, at, BoGiven(), 0, record.given(record.points_at()) if base > 0 else BoGiven(),
                  BoGiven(Int(pending.unsafe_ptr())) if waiting > 0 else BoGiven(), to.address, to.there, where)
    var seek = BoSeek(q, record.whole(RS_RESTARTS), record.whole(RS_RAW), record.bounds())
    seek.seed = record.seed() + UInt64(1 + n)
    seek.starts = record.given(record.points_at() + Int(best[1]) * d)
    seek.given = 1
    var found = List[Float32](length=q * d, fill=Float32(0))
    bo_greedy_on[C](head, to, seek, BoGiven(Int(found.unsafe_ptr())), where)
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

    def __init__(out self, path: String, d: Int, m: Int, where: String) raises:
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
            self.there.append(ctx.enqueue_create_buffer[DType.float32](d))
            self.there.append(ctx.enqueue_create_buffer[DType.float32](m))

    def at(mut self, var point: List[Float32]) raises -> List[Float32]:
        """The program's numbers at one point, which the record keeps."""
        var values = List[Float32](length=self.m, fill=Float32(0))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            self.replay.evaluate_slots(Lent(Int(point.unsafe_ptr()), 0), Lent(0, 0), Lent(Int(values.unsafe_ptr()), 0), Lent(0, 0), Lent(0, 0), False)
        else:
            var ctx = sequence_ctx()
            ctx.enqueue_copy(dst_buf=self.there[0], src_ptr=point.unsafe_ptr())
            ctx.synchronize()
            self.replay.evaluate_slots(Lent(Int(self.there[0].unsafe_ptr()), 0), Lent(0, 0), Lent(Int(self.there[1].unsafe_ptr()), 0), Lent(0, 0),
                                       Lent(0, 0), False)
            values = lent_home[DType.float32](Int(self.there[1].unsafe_ptr()), self.m)
        _ = len(point)  # read through its address above
        return values^


def bo_closed_on[C: WordColumn](var record: BoRecord, handle: Int, turns: Int, q: Int, where: String) raises -> BoRecord:
    """`turns` evaluations of the objective, q points a suggestion (the first ones by the sequence, all at once); the record at the end."""
    var d = record.whole(RS_D)
    var m = record.whole(RS_M)
    var objective = _Objective(_program_of(handle, where), d, m, where)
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
            for k in range(count):  # driver-loop: over the points of a turn: one replay of the program each
                var point = List[Float32](capacity=d)
                for j in range(d):  # small-loop(the variables)
                    point.append(points[k * d + j])
                    told.append(Float64(points[k * d + j]))
                var values = objective.at(point^)
                for o in range(m):  # small-loop(the outcomes)
                    if values[o] - values[o] != Float32(0):
                        raise Error("ValueError: " + where + ": the objective's program answered a number that is not finite at evaluation "
                                    + String(n + k))
                    outcomes.append(Float64(values[o]))
            record = record.told(told, outcomes)
            left -= count
    except problem:
        objective.replay.close()
        raise problem^
    objective.replay.close()
    return record^
