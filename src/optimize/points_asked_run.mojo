# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE REPLAY OF A LAUNCH'S POINTS (lane w1256, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md part (g)): between the asking pass of a
launch and its second pass (optimize/points_asked_cells.mojo), the program that calls functions of the library is run at every point
the units asked, and its answers are put where they read them.

TWO FORMS, decided ONCE, at a program's first launch (`PointsAsked.prepare`):
  TOGETHER    a program that is elementwise in its points: ONE replay takes every point of the launch, input i an array of the points'
              i-th numbers. The session says whether a program is one (its load over many points refuses any other:
              autograd/program_over_points.mojo). A point's answer is the same words whatever the others are, so a launch is filled up to
              the next power of two with zeros, and a call loads the program once a power of two it meets, never once a launch
  A POINT     any other program: a replay for each point asked, in the order of the units. It is the program as it was saved, so what it
              does with its own numbers (a sum over them, a matrix of them) is its own affair. Serial by nature: one session, one queue; the
              library's functions are parallel inside
A program saved over all the points at once (scipy.odr's form) has only the first form: refused in words where the session does not say
that it is elementwise, because its points could then depend on one another.
A FORM of a program (lane w1265; optimize/points_form.mojo: its slopes, which a derivative rule asks an integral of) is the same launch with ONE
PULL of the saved program for its answer: `_pulled`, in either form above.

ON THE DEVICE nothing of a point or an answer comes to the host: the units' words, the points and the answers are buffers of the
session's context, and the replay reads and writes them where they lie (usermodel/replay.mojo THE CONTRACT). A program of the second
form brings one int a point home a launch: which of them were asked.

COST, a launch of such a program: the body twice, one launch out and one in, and the replays. A program the point evaluator runs never
comes here (points_asks, points_places).

STATE: none of the module; a call's sessions are this value's and are closed with it. LIFETIMES: every buffer a queued launch or a replay
reads is a field, and a replay has waited when it returns. UNSAFE MEMORY OPERATIONS: the addresses of the buffers the replay is told."""
from std.math import ceildiv
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.device_lent import lent_home_counted
from core.launch_words import launch_tid
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from max.gpu.host import DeviceBuffer, DeviceContext
from optimize.points_asked_cells import PF32, PI32, pa_block_words, pa_form_in, pa_in, pa_out
from optimize.points_asked_plan import PointsPlace
from usermodel.jacobian import pull_window
from usermodel.replay import Lent, ProgramReplay, REPLAYED_A_POINT

#: the most points of one launch of an asking body: a family cuts its units to it
comptime PA_MOST = 1 << 18
comptime _TPB = 64


def points_span(units: Int, evaluations: Int, most: Int) -> Int:
    """The units one launch takes: `most` of them at most (what the family's memory holds), and PA_MOST points."""
    return max(1, min(min(units, most), PA_MOST // max(evaluations, 1)))


struct PointsAsked(Movable):
    """One program of a call, and its replays (module note)."""

    var place: PointsPlace
    var where: String
    var decided: Bool
    var together: Bool
    #: the points a replay takes (0: one, as the program was saved), a session each
    var widths: List[Int]
    var replays: List[ProgramReplay]
    #: lane w1265, of a form (optimize/points_form.mojo): the numbers the saved program itself takes and answers
    var own_inputs: Int
    var own_outputs: Int

    def __init__(out self, var place: PointsPlace, where: String):
        self.own_inputs = 0
        self.own_outputs = 0
        self.place = place^
        self.where = where.copy()
        self.decided = False
        self.together = False
        self.widths = List[Int]()
        self.replays = List[ProgramReplay]()

    def __deinit__(deinit self):
        """The sessions end; what the program's own functions moved between the host and the device is noted first on the process's
        hand-off counter, as every solver's rounds note it (optimize/asked_run.mojo THE COUNT)."""
        for k in range(len(self.replays)):  # small-loop(the call's sessions: one, or one a power of two)
            comptime if not MEMBER_ROUTE_COLUMN_HOST:
                try:
                    for _ in range(self.replays[k].crossed()):  # small-loop(the replays' transfers)
                        lent_home_counted()
                except:
                    pass  # (a count: the answers stand without it)
            self.replays[k].close()

    def _add(mut self, width: Int) raises:
        """One more session: the program over `width` points, or (0) as it was saved."""
        var replay = ProgramReplay(self.place.path, self.where, width)
        try:
            var words = replay.words()
            if self.place.form.on:  # (lane w1265: a form's inputs are the program's, then what the form has besides)
                self.own_inputs = words // max(width, 1)
                self.own_outputs = replay.outputs // max(width, 1)
                var more = (self.own_outputs if self.place.form.weighed() else 0) + (self.place.outputs if self.place.form.about == 2 else 0)
                if self.own_inputs + more != self.place.inputs:
                    raise Error("ValueError: " + self.where + ": the program at '" + self.place.path + "' takes " + String(self.own_inputs)
                                + " numbers; it is not the one that was admitted")
            elif words != self.place.inputs * max(width, 1) or replay.outputs != self.place.outputs * max(width, 1):
                raise Error("ValueError: " + self.where + ": the program at '" + self.place.path + "' takes " + String(words)
                            + " numbers and answers " + String(replay.outputs) + "; it is not the one that was admitted")
            replay.variables_are(words)
        except problem:
            replay.close()
            raise problem^
        self.widths.append(width)
        self.replays.append(replay^)

    def prepare(mut self, points: Int) raises -> Int:
        """The session that takes a launch of `points` points: its number."""
        var width = 1
        while width < points:  # small-loop(the powers of two)
            width *= 2
        if not self.decided:
            var why = String("its inputs and its answer are not one number a point")
            # (weighed slopes of a program of one value: one pull of the program over all the points answers every point's)
            if self.place.singles and (self.place.outputs == 1 or self.place.form.weighed()):
                try:
                    self._add(width)
                    self.together = True
                except refused:
                    why = String(refused)
                    if why.find(REPLAYED_A_POINT) < 0:
                        raise refused^  # (audit w1408: no refusal of this form, but a failure: never answered by the other one)
            if not self.together:
                if self.place.whole:
                    raise Error("ValueError: " + self.where + ": the program at '" + self.place.path + "' holds all the points at once and calls "
                                + "functions of the library, and it is not known to treat each point by itself (" + why + "). Save the program "
                                + "over one point: it is then run at each")
                self._add(0)
            self.decided = True
            return 0
        if not self.together:
            return 0
        for k in range(len(self.widths)):  # small-loop(the powers of two met)
            if self.widths[k] == width:
                return k
        self._add(width)
        return len(self.widths) - 1

    def run(mut self, which: Int, points: Int, values: Int, slopes: Int, seeds: Int, asked: List[Int32], graded: Bool,
            pushed: Bool = False) raises:
        """The replays of a launch at session `which`; the buffers' addresses, where the session runs. `asked`: a word a point, read
        where a replay takes one. `pushed` (lane w1401, of a graded launch): the derivative by COLUMNS, a product J e_j an input
        (`_pushed`), where `seeds` holds `direction_words`."""
        if self.place.form.on:
            self._pulled(which, points, values, slopes, seeds, asked)
            return
        if graded and pushed:
            self._pushed(which, points, values, slopes, seeds, asked)
            return
        if self.together:
            self.replays[which].evaluate_slots(Lent(points, 0), Lent(points, 0), Lent(values, 0), Lent(slopes, 0), Lent(seeds, 0), graded)
            return
        var d = self.place.inputs
        var m = self.place.outputs
        for v in range(len(asked)):  # driver-loop: over the points asked (module note, A POINT)
            if asked[v] == Int32(0):
                continue
            if graded and m > 1:  # the derivative of every value: m pulls of one replay, by the unit cotangents at `seeds`
                self.replays[which].pull_slots(Lent(points, v * d), Lent(points, v * d), Lent(values, v * m), Lent(seeds, m),
                                               Lent(slopes, v * m * d), -1, d, m)
                continue
            self.replays[which].evaluate_slots(Lent(points, v * d), Lent(points, v * d), Lent(values, v * m), Lent(slopes, v * d),
                                               Lent(seeds, 0), graded)

    def _pulled(mut self, which: Int, points: Int, values: Int, slopes: Int, seeds: Int, asked: List[Int32]) raises:
        """The replays of a launch of a form (lane w1265): ONE pull of the saved program a replay, by the weights in the form's input behind
        the program's own, or by the unit cotangent of the value the form names; the gradient in every number of the program at
        `slopes`, where the second pass takes the ones the form answers (optimize/points_asked_cells.mojo `pa_form_in`). The program's
        own values, which nobody reads, go to `values`' first words."""
        var d = self.place.inputs
        var own = self.own_inputs
        var m = self.own_outputs
        var weighed = self.place.form.weighed()
        if self.together:
            var seed = Lent(points, own * self.widths[which]) if weighed else Lent(seeds, 0)
            self.replays[which].evaluate_slots(Lent(points, 0), Lent(points, 0), Lent(values, 0), Lent(slopes, 0), seed, True)
            return
        for v in range(len(asked)):  # driver-loop: over the points asked (module note, A POINT)
            if asked[v] == Int32(0):
                continue
            var seed = Lent(points, v * d + own)
            if not weighed:
                seed = Lent(seeds, m - self.place.form.seed if m > 1 else 0)  # (the 1 of the window's 2 m words is word m)
            self.replays[which].evaluate_slots(Lent(points, v * d), Lent(points, v * d), Lent(values, 0), Lent(slopes, v * own), seed, True)

    def _pushed(mut self, which: Int, points: Int, values: Int, slopes: Int, directions: Int, asked: List[Int32]) raises:
        """The replays of a graded launch BY COLUMNS (lane w1401: forward mode, the double pull of usermodel/replay.mojo
        `push_slots`): D products J e_j of one recorded replay, j the program's inputs in order. Where they lie at `slopes`:
          A POINT    point v's column j, the M values' slopes in input j, from word v M D + j M on (the transpose of the rows'
                     layout: differentiate/exact_body.mojo `dq_column_take` reads it so)
          TOGETHER   (one value, one number an input a point) input j's slopes of every point from word j `width` on: the rows'
                     own layout, since a point's value depends on its own numbers alone
        `directions`: `direction_words` of this session's width. REFUSED in the session's words, which name the function, where
        a rule of the program has no second pull."""
        var d = self.place.inputs
        var m = self.place.outputs
        if self.together:
            var width = self.widths[which]
            self.replays[which].push_slots(Lent(points, 0), Lent(points, 0), Lent(values, 0), Lent(directions, (d - 1) * width),
                                           Lent(slopes, 0), -width, width, d)
            return
        for v in range(len(asked)):  # driver-loop: over the points asked (module note, A POINT)
            if asked[v] == Int32(0):
                continue
            self.replays[which].push_slots(Lent(points, v * d), Lent(points, v * d), Lent(values, v * m), Lent(directions, d),
                                           Lent(slopes, v * m * d), -1, m, d)

    def direction_words(self, width: Int) -> List[Float32]:
        """The words the unit directions of `_pushed` are read from, for a session of `width` points (0: a point a replay). A
        point a replay: usermodel/jacobian.mojo `pull_window` of the D inputs (zeros but for word D; direction j begins j words
        before it). Together: 2 D - 1 runs of `width` words, zeros but for run D - 1, which is ones; direction j, D runs,
        begins j runs before it, so its ones stand in input j's words of every point."""
        var d = self.place.inputs
        if width <= 0:
            return pull_window(d)
        var words = List[Float32](length=(d - 1) * width, fill=Float32(0.0))
        words.extend(List[Float32](length=width, fill=Float32(1.0)))
        words.extend(List[Float32](length=(d - 1) * width, fill=Float32(0.0)))
        return words^

    def seeds_wanted(self, total: Int) -> Int:
        """The words of `seed_words`."""
        return 2 * self.own_outputs if self.own_outputs > 1 else max(total, 1)

    def seed_words(self, total: Int) -> List[Float32]:
        """What `seeds` holds for a launch of a form over `total` points: the unit cotangents' window, or ones."""
        if self.own_outputs > 1:
            return pull_window(self.own_outputs)
        return List[Float32](length=max(total, 1), fill=Float32(1.0))


# ---------------------------------------------------------------- the device


def pa_out_kernel[W: DType](scr: MutPointer[Scalar[W], MutAnyOrigin], points: PF32, asked: PI32, total: Int64, units: Int64,
                            evaluations: Int32, stride: Int64, d: Int32, m: Int32, width: Int64):
    var t = launch_tid()
    if t >= Int(total):
        return
    pa_out[W](t, Int(units), Int(evaluations), Int(stride), Int(d), Int(m), Int(width), scr, points, asked)


def pa_in_kernel[W: DType](scr: MutPointer[Scalar[W], MutAnyOrigin], values: PF32, slopes: PF32, asked: PI32, total: Int64,
                           evaluations: Int32, stride: Int64, d: Int32, m: Int32, width: Int64, graded: Int32):
    var t = launch_tid()
    if t >= Int(total):
        return
    pa_in[W](t, Int(evaluations), Int(stride), Int(d), Int(m), Int(width), graded != Int32(0), scr, values, slopes, asked)


def pa_form_in_kernel[W: DType](scr: MutPointer[Scalar[W], MutAnyOrigin], points: PF32, slopes: PF32, asked: PI32, total: Int64,
                                evaluations: Int32, stride: Int64, d: Int32, m: Int32, width: Int64, own: Int32, first: Int32, about: Int32):
    var t = launch_tid()
    if t >= Int(total):
        return
    pa_form_in[W](t, Int(evaluations), Int(stride), Int(d), Int(m), Int(width), Int(own), Int(first), Int(about), scr, points, slopes, asked)


struct PointsDevice(Movable):
    """The replays of one program on a GPU library, and the buffers between them and the units."""

    var program: PointsAsked
    var ctx: DeviceContext
    var points: DeviceBuffer[DType.float32]
    var values: DeviceBuffer[DType.float32]
    var slopes: DeviceBuffer[DType.float32]
    var seeds: DeviceBuffer[DType.float32]
    var asked: DeviceBuffer[DType.int32]
    #: lane w1401: the unit directions of a graded launch by columns (`PointsAsked.direction_words`), and the session's
    #: width they were made for (-1: none yet). No buffer until such a launch (an empty list: nothing is allocated for a
    #: call that asks none)
    var directions: List[DeviceBuffer[DType.float32]]
    var directions_for: Int

    def __init__(out self, var place: PointsPlace, where: String, ctx: DeviceContext) raises:
        self.program = PointsAsked(place^, where)
        self.directions = List[DeviceBuffer[DType.float32]]()
        self.directions_for = -1
        self.ctx = ctx.copy()
        self.points = ctx.enqueue_create_buffer[DType.float32](1)
        self.values = ctx.enqueue_create_buffer[DType.float32](1)
        self.slopes = ctx.enqueue_create_buffer[DType.float32](1)
        self.seeds = ctx.enqueue_create_buffer[DType.float32](1)
        self.seeds.enqueue_fill(Float32(1.0))
        self.asked = ctx.enqueue_create_buffer[DType.int32](1)

    def _room(mut self, total: Int, graded: Bool) raises:
        """The buffers for `total` points. No launch of an earlier round reads them: the units have taken their answers' words, whose
        launch is waited for here before a buffer goes."""
        var d = self.program.place.inputs
        var m = self.program.place.outputs
        if len(self.asked) < total:
            self.ctx.synchronize()
            self.asked = self.ctx.enqueue_create_buffer[DType.int32](total)
            self.points = self.ctx.enqueue_create_buffer[DType.float32](total * d)
            self.values = self.ctx.enqueue_create_buffer[DType.float32](max(total * m, self.program.own_outputs))
        if self.program.place.form.on:  # (lane w1265: a pull a point, the gradient in every number of the saved program)
            if len(self.slopes) < total * self.program.own_inputs or len(self.seeds) < self.program.seeds_wanted(total):
                self.ctx.synchronize()
                self.slopes = self.ctx.enqueue_create_buffer[DType.float32](total * self.program.own_inputs)
                var words = self.program.seed_words(total)
                self.seeds = self.ctx.enqueue_create_buffer[DType.float32](len(words))
                self.ctx.enqueue_copy(dst_buf=self.seeds, src_ptr=words.unsafe_ptr())
                self.ctx.synchronize()
                _ = len(words)  # (read by the copy until here)
            return
        if graded and len(self.slopes) < total * m * d:
            self.ctx.synchronize()
            self.slopes = self.ctx.enqueue_create_buffer[DType.float32](total * m * d)
            if m > 1:  # the unit cotangents of the pulls (usermodel/jacobian.mojo)
                var window = pull_window(m)
                self.seeds = self.ctx.enqueue_create_buffer[DType.float32](len(window))
                self.ctx.enqueue_copy(dst_buf=self.seeds, src_ptr=window.unsafe_ptr())
                self.ctx.synchronize()
                _ = len(window)  # (read by the copy until here)
            else:
                self.seeds = self.ctx.enqueue_create_buffer[DType.float32](total)
                self.seeds.enqueue_fill(Float32(1.0))

    def answer[W: DType](mut self, mut scr: DeviceBuffer[W], units: Int, stride: Int, graded: Bool = False, own: Int = 0,
                         pushed: Bool = False) raises:
        """The evaluations the `units` units of an asking pass left in `scr`, `stride` words each, answered there. `own`: the most
        evaluations a unit of this launch makes (0: the plan's, the most of any). `pushed` (of a graded launch; lane w1401): the
        derivative by columns (`PointsAsked._pushed`)."""
        var each = own if own > 0 else self.program.place.evaluations
        var points = units * each
        var which = self.program.prepare(points)
        var width = self.program.widths[which]
        var total = max(width, points)
        self._room(total, graded)
        var d = self.program.place.inputs
        var m = self.program.place.outputs
        var seeds_at = Int(self.seeds.unsafe_ptr())
        if graded and pushed:
            if self.directions_for != width:  # (once a width of a call: the unit directions go up)
                # (no launch of an earlier round reads the old ones: a replay has waited when it returns)
                var units_words = self.program.direction_words(width)
                var made = self.ctx.enqueue_create_buffer[DType.float32](len(units_words))
                self.ctx.enqueue_copy(dst_buf=made, src_ptr=units_words.unsafe_ptr())
                self.ctx.synchronize()
                _ = len(units_words)  # (read by the copy until here)
                self.directions.clear()
                self.directions.append(made^)
                self.directions_for = width
            seeds_at = Int(self.directions[0].unsafe_ptr())
        self.ctx.enqueue_function[pa_out_kernel[W]](
            scr.unsafe_ptr(), self.points.unsafe_ptr(), self.asked.unsafe_ptr(), Int64(total), Int64(units), Int32(each), Int64(stride),
            Int32(d), Int32(m), Int64(width), grid_dim=(ceildiv(total, _TPB), 1, 1), block_dim=(_TPB, 1, 1))
        var marks = List[Int32]()
        if width == 0:
            marks = List[Int32](length=points, fill=Int32(0))
            self.ctx.enqueue_copy(dst_ptr=marks.unsafe_ptr(), src_buf=self.asked.create_sub_buffer[DType.int32](0, points))
            self.ctx.synchronize()
        self.program.run(which, Int(self.points.unsafe_ptr()), Int(self.values.unsafe_ptr()), Int(self.slopes.unsafe_ptr()),
                         seeds_at, marks, graded, pushed)
        if self.program.place.form.on:
            self.ctx.enqueue_function[pa_form_in_kernel[W]](
                scr.unsafe_ptr(), self.points.unsafe_ptr(), self.slopes.unsafe_ptr(), self.asked.unsafe_ptr(), Int64(points), Int32(each),
                Int64(stride), Int32(d), Int32(m), Int64(width), Int32(self.program.own_inputs), Int32(self.program.place.form.first),
                Int32(self.program.place.form.about), grid_dim=(ceildiv(points, _TPB), 1, 1), block_dim=(_TPB, 1, 1))
            return
        self.ctx.enqueue_function[pa_in_kernel[W]](
            scr.unsafe_ptr(), self.values.unsafe_ptr(), self.slopes.unsafe_ptr(), self.asked.unsafe_ptr(), Int64(points), Int32(each),
            Int64(stride), Int32(d), Int32(m), Int64(width), Int32(1 if graded else 0), grid_dim=(ceildiv(points, _TPB), 1, 1),
            block_dim=(_TPB, 1, 1))


# ---------------------------------------------------------------- the host


struct PointsHost(Movable):
    """The same on the CPU library."""

    var program: PointsAsked
    var points: List[Float32]
    var values: List[Float32]
    var slopes: List[Float32]
    var seeds: List[Float32]
    var asked: List[Int32]
    #: lane w1401: as `PointsDevice`'s
    var directions: List[Float32]
    var directions_for: Int

    def __init__(out self, var place: PointsPlace, where: String):
        self.program = PointsAsked(place^, where)
        self.directions = List[Float32]()
        self.directions_for = -1
        self.points = List[Float32]()
        self.values = List[Float32]()
        self.slopes = List[Float32]()
        self.seeds = List[Float32]()
        self.asked = List[Int32]()

    def answer[W: DType](mut self, scr: Int, units: Int, stride: Int, graded: Bool = False, own: Int = 0,
                         pushed: Bool = False) raises:
        """`PointsDevice.answer`; `scr` the address of the units' words."""
        var each = own if own > 0 else self.program.place.evaluations
        var points = units * each
        var which = self.program.prepare(points)
        var width = self.program.widths[which]
        var total = max(width, points)
        var d = self.program.place.inputs
        var m = self.program.place.outputs
        self.asked.resize(total, Int32(0))  # (a word a point of this launch: `run` reads them all)
        if len(self.points) < total * d:
            self.points.resize(total * d, Float32(0.0))
        if len(self.values) < total * m:
            self.values.resize(total * m, Float32(0.0))
        var formed = self.program.place.form.on
        if formed:  # (lane w1265: a pull a point, the gradient in every number of the saved program)
            if len(self.values) < self.program.own_outputs:
                self.values.resize(self.program.own_outputs, Float32(0.0))
            if len(self.slopes) < total * self.program.own_inputs:
                self.slopes.resize(total * self.program.own_inputs, Float32(0.0))
            if len(self.seeds) < self.program.seeds_wanted(total):
                self.seeds = self.program.seed_words(total)
        elif graded and len(self.slopes) < total * m * d:
            self.slopes.resize(total * m * d, Float32(0.0))
        if formed:
            pass  # (`seeds` is made with `slopes`)
        elif m > 1:  # the unit cotangents of the pulls (usermodel/jacobian.mojo), read of a graded launch alone
            if len(self.seeds) == 0:
                self.seeds = pull_window(m)
        elif len(self.seeds) < total:
            self.seeds.resize(total, Float32(1.0))
        if len(self.slopes) == 0:
            self.slopes.append(Float32(0.0))  # (a word to point at)
        var points_at = Int(self.points.unsafe_ptr())
        var values_at = Int(self.values.unsafe_ptr())
        var slopes_at = Int(self.slopes.unsafe_ptr())
        var asked_at = Int(self.asked.unsafe_ptr())
        var tasks = max(host_predict_task_count_work(total, total * pa_block_words(d, m)), 1)
        var chunk = host_predict_chunk(total, tasks)

        def leave(t: Int) {imm scr, imm units, imm each, imm stride, imm d, imm m, imm width, imm points_at, imm asked_at, imm total, imm chunk}:
            var own = MutPointer[Scalar[W], MutAnyOrigin](unsafe_from_address=scr)
            for v in range(t * chunk, min((t + 1) * chunk, total)):  # native data loop (this task's points)
                pa_out[W](v, units, each, stride, d, m, width, own, PF32(unsafe_from_address=points_at), PI32(unsafe_from_address=asked_at))

        host_parallelize(leave, tasks)
        var seeds_at = Int(self.seeds.unsafe_ptr())
        if graded and pushed:
            if self.directions_for != width:  # (once a width of a call)
                self.directions = self.program.direction_words(width)
                self.directions_for = width
            seeds_at = Int(self.directions.unsafe_ptr())
        self.program.run(which, points_at, values_at, slopes_at, seeds_at, self.asked, graded, pushed)

        def enter(t: Int) {imm scr, imm each, imm stride, imm d, imm m, imm width, imm graded, imm values_at, imm slopes_at, imm asked_at,
                           imm points, imm chunk}:
            var own = MutPointer[Scalar[W], MutAnyOrigin](unsafe_from_address=scr)
            for v in range(t * chunk, min((t + 1) * chunk, points)):  # native data loop (this task's points)
                pa_in[W](v, each, stride, d, m, width, graded, own, PF32(unsafe_from_address=values_at), PF32(unsafe_from_address=slopes_at),
                         PI32(unsafe_from_address=asked_at))

        var own_inputs = self.program.own_inputs
        var first = self.program.place.form.first
        var about = self.program.place.form.about

        def enter_form(t: Int) {imm scr, imm each, imm stride, imm d, imm m, imm width, imm own_inputs, imm first, imm about, imm points_at,
                                imm slopes_at, imm asked_at, imm points, imm chunk}:
            var own = MutPointer[Scalar[W], MutAnyOrigin](unsafe_from_address=scr)
            for v in range(t * chunk, min((t + 1) * chunk, points)):  # native data loop (this task's points)
                pa_form_in[W](v, each, stride, d, m, width, own_inputs, first, about, own, PF32(unsafe_from_address=points_at),
                              PF32(unsafe_from_address=slopes_at), PI32(unsafe_from_address=asked_at))

        if formed:
            host_parallelize(enter_form, tasks)
        else:
            host_parallelize(enter, tasks)
        _ = len(self.points)  # read and written through their addresses above
        _ = len(self.values)
        _ = len(self.slopes)
        _ = len(self.seeds)
        _ = len(self.directions)
        _ = len(self.asked)
