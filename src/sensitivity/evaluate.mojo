# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""evaluate(func, X, gradient): the values of a saved program at every row of X, and its slopes there, all rows in one launch; and
`SensModel`, a caller's program for every point of a call, which the profiles of identify.mojo ask round after round.

THE PROGRAM is a UserObjective's, lowered once and run in float64 (optimize/points_asked_plan.mojo, usermodel/eval.mojo). Its inputs hold
the variables' numbers in order. A unit is a point; with the slopes a unit is a point and a value of the program, one reverse sweep, or,
of a program of more values than variables, a point and a variable, one forward sweep: the fewer sweeps of the two.
A PROGRAM THAT CALLS FUNCTIONS OF THE LIBRARY is run by the many-points replay (optimize/points_asked_run.mojo, usermodel/replay.mojo): all
the points in one replay where the session says the program is elementwise, else a replay a point; its numbers are float32.

A call of very many points runs in ranges whose workspace fits (optimize/words.mojo `opt_range`). No state."""
from std.math import ceildiv
from std.sys import is_defined
from autograd.program_literals import ProgramLiterals
from core.cell_call import CellCall
from core.device_lent import LentAnswers
from core.fn_entry_kit import FN_F64, FnIntPtr, FnResult, fn_shape_text
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from core.launch_words import launch_tid
from core.session_context import sequence_ctx
from core.words_up import TailsP
from optimize.points_asked_cells import EV_ASK, EV_TAKE, pa_begin, pa_forward, pa_gradient
from optimize.points_asked_plan import points_is_asked, points_place, points_plan
from optimize.points_asked_run import PointsDevice, PointsHost, points_span
from optimize.program_work import program_work
from optimize.words import opt_range
from sensitivity.admit import SA_X, SENS_MOST, SQ_FUNC, SQ_GRADIENT, SQ_THERE, SensGiven, sens_refused
from sensitivity.cells import SensCells
from usermodel.eval import um_forward, um_header, um_jacobian_column, um_load_inputs, um_read_inputs, um_ref, um_swept_back
from usermodel.lower import um_plan_header, um_widen_plan
from usermodel.words import UH_D, UH_OUT, UH_OUTN, UH_SLOTS

comptime _TPB = 64
#: OWED A/B (lane w1442; w1357 19): -D MOJOLEARN_SENSITIVITY_FAST_FORWARD_ONCE, default off. With the slopes of a program of several values a unit
#: is a point, which evaluates the program once and sweeps back once a value, where the default evaluates it again for every value, each in a
#: unit of its own. The same words; nothing was run
#: (of a program of more values than variables `_column` runs, by forward sweeps, and the switch says nothing: it decides D >= M > 1 alone)
comptime SENS_FORWARD_ONCE =is_defined["MOJOLEARN_SENSITIVITY_FAST_FORWARD_ONCE"]()


@always_inline
def _value(u: Int, graded: Bool, plan: TailsP, x: TailsP, y: TailsP, slopes: TailsP, ws: TailsP):
    """Unit u of a program the point evaluator runs. `ws`: its scratch, twice where the slopes are asked."""
    var d = um_header[DType.uint64](plan, UH_D)
    var m = um_header[DType.uint64](plan, UH_OUTN)
    var point = u // m if graded and not SENS_FORWARD_ONCE else u
    um_load_inputs[DType.uint64](plan, ws, x.unsafe_offset(point * d))
    um_forward[DType.uint64](plan, ws)
    var place = um_header[DType.uint64](plan, UH_OUT)
    var values = um_ref[DType.uint64](plan, ws, place)
    if SENS_FORWARD_ONCE or not graded:
        for e in range(m):  # the program's values
            y[unsafe_offset=point * m + e] = values[unsafe_offset=e]
        comptime if SENS_FORWARD_ONCE:
            if graded:
                for e in range(m):  # a reverse sweep a value, over the one evaluation
                    um_read_inputs[DType.uint64](plan, um_swept_back[DType.uint64](plan, ws, e), slopes.unsafe_offset((point * m + e) * d))
        return
    var e = u - point * m
    y[unsafe_offset=u] = values[unsafe_offset=e]
    var bars = um_swept_back[DType.uint64](plan, ws, e)
    um_read_inputs[DType.uint64](plan, bars, slopes.unsafe_offset(u * d))


@always_inline
def _column(u: Int, plan: TailsP, x: TailsP, y: TailsP, slopes: TailsP, ws: TailsP):
    """Unit u of a program of more values than variables, by columns: a point and a variable, one forward sweep along it; the first
    variable's unit writes the values too. `ws`: the scratch twice, then a number a value."""
    var d = um_header[DType.uint64](plan, UH_D)
    var m = um_header[DType.uint64](plan, UH_OUTN)
    var slots = um_header[DType.uint64](plan, UH_SLOTS)
    var point = u // d
    var k = u - point * d
    um_load_inputs[DType.uint64](plan, ws, x.unsafe_offset(point * d))
    um_forward[DType.uint64](plan, ws)
    if k == 0:
        var values = um_ref[DType.uint64](plan, ws, um_header[DType.uint64](plan, UH_OUT))
        for e in range(m):  # the program's values
            y[unsafe_offset=point * m + e] = values[unsafe_offset=e]
    var along = ws.unsafe_offset(2 * slots)
    um_jacobian_column[DType.uint64](plan, ws, ws.unsafe_offset(slots), k, along)
    for e in range(m):  # the program's values
        slopes[unsafe_offset=(point * m + e) * d + k] = along[unsafe_offset=e]


@always_inline
def _ask(point: Int, plan: TailsP, x: TailsP, ws: TailsP):
    """The asking pass of a program that calls the library: a point's numbers."""
    pa_begin[DType.uint64](plan, ws, 1)
    var d = um_header[DType.uint64](plan, UH_D)
    for k in range(d):  # the variables
        ws[unsafe_offset=k] = x[unsafe_offset=point * d + k]
    pa_forward[EV_ASK, DType.uint64](plan, ws, 0)


@always_inline
def _take(point: Int, graded: Bool, plan: TailsP, y: TailsP, slopes: TailsP, ws: TailsP):
    """And its second: the point's values, and their slopes."""
    var d = um_header[DType.uint64](plan, UH_D)
    var m = um_header[DType.uint64](plan, UH_OUTN)
    pa_forward[EV_TAKE, DType.uint64](plan, ws, 0)
    for e in range(m):  # the program's values
        y[unsafe_offset=point * m + e] = ws[unsafe_offset=d + e]
    if graded:
        var own = pa_gradient[DType.uint64](plan, ws, 0)
        for k in range(m * d):  # a row of the variables a value
            slopes[unsafe_offset=point * m * d + k] = own[unsafe_offset=k]


def value_kernel[COLUMNS: Bool](plan: TailsP, x: TailsP, y: TailsP, slopes: TailsP, ws: TailsP, words: Int64, first: Int64, count: Int64,
                                graded: Int32):
    var t = launch_tid()
    if t >= Int(count):
        return
    comptime if COLUMNS:
        _column(Int(first) + t, plan, x, y, slopes, ws.unsafe_offset(t * Int(words)))
    else:
        _value(Int(first) + t, graded != Int32(0), plan, x, y, slopes, ws.unsafe_offset(t * Int(words)))


def ask_kernel(plan: TailsP, x: TailsP, ws: TailsP, words: Int64, first: Int64, count: Int64):
    var t = launch_tid()
    if t >= Int(count):
        return
    _ask(Int(first) + t, plan, x, ws.unsafe_offset(t * Int(words)))


def take_kernel(plan: TailsP, y: TailsP, slopes: TailsP, ws: TailsP, words: Int64, first: Int64, count: Int64, graded: Int32):
    var t = launch_tid()
    if t >= Int(count):
        return
    _take(Int(first) + t, graded != Int32(0), plan, y, slopes, ws.unsafe_offset(t * Int(words)))


struct SensModel[DEVICE: Bool](Movable):
    """A caller's program at the points of one call: lowered once, and a program that calls functions of the library loaded once, however
    often `at` asks it. It outlives the call's `finish`: the last launch reads the buffers of its replays."""
    var who: String
    var own: List[Float32]
    var wide: ProgramLiterals
    var d: Int
    var m: Int
    var slots: Int
    var asked: Bool
    #: the call's arrays that hold the plan and the units' scratch (0: none yet), and the words of the latter
    var plan: Int
    var ws: Int
    var held: Int
    var devices: List[PointsDevice]
    var hosts: List[PointsHost]

    def __init__(out self, func: Int, var who: String, graded: Bool) raises:
        """The program of the UserObjective `func`; `graded`: some `at` asks the slopes."""
        if func == 0:
            raise Error("TypeError: " + who + ": give func, a mojolearn.optimize.UserObjective over a saved mojolearn.ops program of the variables")
        var wide = ProgramLiterals()
        var own = points_plan(func, who, "func must be a mojolearn.optimize.UserObjective", wide, 1, graded)
        self.d = um_plan_header(own, UH_D)
        self.m = um_plan_header(own, UH_OUTN)
        self.slots = um_plan_header(own, UH_SLOTS)
        self.asked = points_is_asked(own)
        self.own = own^
        self.wide = wide^
        self.plan = 0
        self.ws = 0
        self.held = 0
        self.devices = List[PointsDevice]()
        self.hosts = List[PointsHost]()
        self.who = who^

    def _room(mut self, mut call: CellCall[SensCells, Self.DEVICE], count: Int) raises:
        """Scratch of `count` words."""
        if count > self.held:
            self.ws = call.room(count)
            self.held = count

    def at(mut self, mut call: CellCall[SensCells, Self.DEVICE], points: Int, x: Int, y: Int, slopes: Int, graded: Bool) raises:
        """The values at the `points` rows of array x into y, a row of M each, and with `graded` the slopes, M rows of D a point."""
        if self.plan == 0:
            self.plan = call.says(um_widen_plan(self.own, self.wide))
        if self.asked:
            self._replayed(call, points, x, y, slopes, graded)
            return
        var work = (3 if graded else 1) * program_work(self.own) + 8 * self.d
        if graded and self.d < self.m:
            self._values[True](call, points * self.d, 2 * self.slots + self.m, work, graded, x, y, slopes)
        else:
            # (lane w1448: the units are `_value`'s own: a point each under SENS_FORWARD_ONCE, which the merge of the forward sweeps had lost)
            self._values[False](call, points * self.m if graded and not SENS_FORWARD_ONCE else points, 2 * self.slots if graded else self.slots, work,
                                graded, x, y, slopes)

    def _values[COLUMNS: Bool](mut self, mut call: CellCall[SensCells, Self.DEVICE], units: Int, words: Int, work: Int, graded: Bool, x: Int,
                               y: Int, slopes: Int) raises:
        """Every unit of a program the point evaluator runs."""
        comptime if Self.DEVICE:
            var most = opt_range(2 * words, units)
            self._room(call, most * words)
            var first = 0
            while first < units:  # driver-loop: over the ranges of a call (one unless it is huge)
                var part = min(most, units - first)
                sequence_ctx().enqueue_function[value_kernel[COLUMNS]](
                    call.kept[self.plan].at(), call.kept[x].at(), call.kept[y].at(), call.kept[slopes].at(), call.kept[self.ws].at(),
                    Int64(words), Int64(first), Int64(part), Int32(1 if graded else 0), grid_dim=ceildiv(part, _TPB), block_dim=_TPB)
                first += part
        else:
            var tasks = max(host_predict_task_count_work(units, units * work), 1)
            var chunk = ceildiv(units, tasks)
            var pp = call.kept[self.plan].at()
            var xp = call.kept[x].at()
            var yp = call.kept[y].at()
            var sp = call.kept[slopes].at()

            def task(t: Int) {imm pp, imm xp, imm yp, imm sp, imm units, imm words, imm graded, imm chunk}:
                var own = List[UInt64](unsafe_uninit_length=words)
                var wp = own.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
                for u in range(t * chunk, min(units, (t + 1) * chunk)):  # native data loop (one host task's units)
                    comptime if COLUMNS:
                        _column(u, pp, xp, yp, sp, wp)
                    else:
                        _value(u, graded, pp, xp, yp, sp, wp)
                _ = len(own)  # read and written through its pointer above

            host_parallelize(task, tasks)

    def _replayed(mut self, mut call: CellCall[SensCells, Self.DEVICE], points: Int, x: Int, y: Int, slopes: Int, graded: Bool) raises:
        """Every point of a program that calls functions of the library: asked, replayed and taken."""
        var words = self.slots
        var most = points_span(points, 1, opt_range(2 * words, points))
        self._room(call, most * words)
        var first = 0
        comptime if Self.DEVICE:
            var ctx = sequence_ctx()
            if len(self.devices) == 0:
                self.devices.append(PointsDevice(points_place(self.own), self.who, ctx))
            while first < points:  # driver-loop: over the ranges of a call (one unless it is huge)
                var part = min(most, points - first)
                var blocks = ceildiv(part, _TPB)
                ctx.enqueue_function[ask_kernel](call.kept[self.plan].at(), call.kept[x].at(), call.kept[self.ws].at(), Int64(words),
                                                 Int64(first), Int64(part), grid_dim=blocks, block_dim=_TPB)
                self.devices[0].answer[DType.uint64](call.kept[self.ws].held[0], part, words, graded)
                ctx.enqueue_function[take_kernel](
                    call.kept[self.plan].at(), call.kept[y].at(), call.kept[slopes].at(), call.kept[self.ws].at(), Int64(words), Int64(first),
                    Int64(part), Int32(1 if graded else 0), grid_dim=blocks, block_dim=_TPB)
                first += part
        else:
            if len(self.hosts) == 0:
                self.hosts.append(PointsHost(points_place(self.own), self.who))
            var pp = call.kept[self.plan].at()
            var xp = call.kept[x].at()
            var yp = call.kept[y].at()
            var sp = call.kept[slopes].at()
            var wp = call.kept[self.ws].at()
            while first < points:  # driver-loop: over the ranges of a call (one unless it is huge)
                var part = min(most, points - first)
                var tasks = max(host_predict_task_count_work(part, part * words), 1)
                var chunk = ceildiv(part, tasks)

                def ask(t: Int) {imm pp, imm xp, imm wp, imm words, imm first, imm part, imm chunk}:
                    for u in range(t * chunk, min(part, (t + 1) * chunk)):  # native data loop (one host task's points)
                        _ask(first + u, pp, xp, wp.unsafe_offset(u * words))

                host_parallelize(ask, tasks)
                self.hosts[0].answer[DType.uint64](Int(wp), part, words, graded)

                def take(t: Int) {imm pp, imm yp, imm sp, imm wp, imm words, imm graded, imm first, imm part, imm chunk}:
                    for u in range(t * chunk, min(part, (t + 1) * chunk)):  # native data loop (one host task's points)
                        _take(first + u, graded, pp, yp, sp, wp.unsafe_offset(u * words))

                host_parallelize(take, tasks)
                first += part


def evaluate[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """evaluate(func, X, gradient): Y, (N,) for a program of one value and (N, M) for M, and with `gradient` dYdX, (N, D) or (N, M, D)."""
    var name = String("evaluate")
    var graded = q[unsafe_offset=SQ_GRADIENT] != 0
    var model = SensModel[DEVICE](q[unsafe_offset=SQ_FUNC], String("mojolearn.sensitivity.evaluate"), graded)
    var d = model.d
    var m = model.m
    var x = SensGiven(a, q, SA_X)
    if x.x.rank() != 2 or x.x.dims[0] < 1 or x.x.dims[1] != d:
        raise sens_refused(name, "the program of func takes " + String(d) + " numbers and X has shape " + fn_shape_text(x.x.dims)
            + ": it has a row for each point and a column for each number the program takes")
    var points = x.x.dims[0]
    if points > SENS_MOST // max(m * d, 1):
        raise sens_refused(name, "the answers at " + String(points) + " points hold more than 2147483647 numbers")
    var fields = FnResult([String("Y"), String("dYdX")], [FN_F64, FN_F64])
    var there = x.there or q[unsafe_offset=SQ_THERE] != 0
    var answers = LentAnswers(there)
    var shape: List[Int] = [points]
    if m > 1:
        shape.append(m)
    var call = CellCall[SensCells, DEVICE]()
    var given = call.given(x.x.address, x.count(), x.there)
    var y = call.asked(answers.alloc(fields, 0, shape), points * m, there)
    var slopes = 0
    if graded:
        shape.append(d)
        slopes = call.asked(answers.alloc(fields, 1, shape), points * m * d, there)
    model.at(call, points, given, y, slopes, graded)
    call.finish()
    _ = model^  # (its replays' buffers are read until the wait above)
    answers.give(fields)
    MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()
