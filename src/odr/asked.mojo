# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE COLUMNS OF A REGRESSION WHOSE MODEL CALLS THE LIBRARY (lane w1256, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md part (g)):
odr/column.mojo's interface over `OdrDevice` and `OdrHost`, whose launches run as they are but for the ones that evaluate a program
(OC_VALUES, OC_SLOPES, OC_QUOTIENTS, and lane w1265 the gradient's OC_CURVE and OC_PULL, which ask its pulls) where the one they name
(QuadArgs.i9) calls functions of the library. Such a launch is run twice, the observations' evaluations replayed
between (optimize/points_asked_run.mojo). The driver, odr/solve.mojo, is the one of every model.

  a model that is elementwise in its observations    one replay takes them all
  any other, saved for one observation               a replay an observation
  any other, saved over all of them                  refused in words: ODRPACK's observations are independent (odr/observation.mojo says so
                                                     of every model, by reading its instructions; a library's function has none to read)

THE EXACT JACOBIANS are the replay's own derivative, a pull a number of the response, so a function without a derivative rule is refused by
its name; a caller may give their steps (stpb, stpd) or their programs (fjacb, fjacd) instead.
THE MODEL'S VALUES are float32 numbers under float64 arithmetic: the relative error the fit reports is at least their unit, ODRPACK's default
tolerances are taken by that unit, and a tolerance or a step below 2^-20 is refused in words (odr/admit.mojo).

STATE: none of the module; the sessions are the column's fields and are closed with it."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.launch_words import launch_tid
from max.gpu.host import DeviceBuffer
from odr.adjoint_cells import adjoint_asked_cell
from odr.cells import PW, odr_cell
from odr.column import OdrColumn
from odr.device import OdrDevice, _TPB, _grid
from odr.host_run import OdrHost
from odr.words import OC_ADJOINT, OC_CURVE, OC_PULL, OC_QUOTIENTS, OC_SLOPES, OC_VALUES
from optimize.points_asked_cells import EV_ASK, EV_TAKE
from optimize.points_asked_plan import points_places
from optimize.points_asked_run import PointsDevice, PointsHost, points_span
from optimize.quad_words import QuadArgs
from optimize.words import opt_range

comptime _WHERE = "mojolearn.odr"


def _which(places: List[Int], at: Int) -> Int:
    """The program whose plan stands at `at` among those that call the library; -1: another."""
    for k in range(len(places)):  # small-loop(the model and its derivatives, once a launch)
        if places[k] == at:
            return k
    return -1


def _evaluates(cell: Int) -> Bool:
    return cell == OC_VALUES or cell == OC_SLOPES or cell == OC_QUOTIENTS or cell == OC_CURVE or cell == OC_PULL


def _asked_of(places: List[Int], cell: Int, at: Int, singles: Int) -> Int:
    """`_which` of a launch. One of the gradient names a program among the 64-bit plans only where it takes no float32 words
    (odr/solve.mojo `pulled`): with them its model is an ordinary one, and only a derivative given for it calls the library."""
    if cell >= OC_ADJOINT and singles != 0:
        return -1
    return _which(places, at)


def _each(cell: Int, most: Int) -> Int:
    """The evaluations a unit of the launch asks; `most`: the program's plan's."""
    if cell == OC_QUOTIENTS or cell == OC_CURVE:
        return most
    return 3 if cell == OC_PULL else 1  # (above, below and at the point: odr/adjoint_cells.mojo `_pull_asked`)


def odr_asked_kernel[CELL: Int, EV: Int](plan: PW, w: PW, scr: PW, units: Int64, first: Int64, slots: Int64, i0: Int64, i1: Int64, i2: Int64,
                                         i3: Int64, i4: Int64, i5: Int64, i6: Int64, i7: Int64, i8: Int64, i9: Int64, i10: Int64):
    """odr/device.mojo `odr_kernel`, by the evaluator EV."""
    var t = launch_tid()
    if t >= Int(units):
        return
    var a = QuadArgs(Int(i0), Int(i1), Int(i2), Int(i3), Int(i4), Int(i5), Int(i6), Int(i7), Int(i8), Int(i9), Int(i10))
    comptime if CELL >= OC_ADJOINT:
        adjoint_asked_cell[CELL, EV](Int(first) + t, a, plan, w, scr.unsafe_offset(t * Int(slots)))
    else:
        odr_cell[CELL, EV](Int(first) + t, a, plan, w, scr.unsafe_offset(t * Int(slots)))


struct OdrAskedDevice(OdrColumn):
    var base: OdrDevice
    var places: List[Int]
    var programs: List[PointsDevice]

    def __init__(out self, var plans: List[UInt64], var singles: List[Float32], words: Int) raises:
        var found = points_places(plans)
        self.base = OdrDevice(plans^, singles^, words)
        self.places = List[Int]()
        self.programs = List[PointsDevice]()
        for k in range(len(found)):  # small-loop(the programs that call the library)
            self.places.append(found[k].at)
            self.programs.append(PointsDevice(found[k].copy(), String(_WHERE), self.base.ctx))

    def put(mut self, at: Int, var values: List[UInt64]) raises:
        self.base.put(at, values^)

    def load(mut self, at: Int, address: Int, lead: Int, n: Int, there: Bool) raises:
        self.base.load(at, address, lead, n, there)

    def give(mut self, at: Int, lead: Int, n: Int, address: Int, there: Bool) raises:
        self.base.give(at, lead, n, address, there)

    def load_words(mut self, at: Int, address: Int, lead: Int, n: Int, there: Bool) raises:
        self.base.load_words(at, address, lead, n, there)

    def give_words(mut self, at: Int, lead: Int, n: Int, address: Int, there: Bool) raises:
        self.base.give_words(at, lead, n, address, there)

    def _pass[CELL: Int, EV: Int](mut self, count: Int, first: Int, slots: Int, a: QuadArgs) raises:
        self.base.ctx.enqueue_function[odr_asked_kernel[CELL, EV]](
            self.base.plans.unsafe_ptr(), self.base.words.unsafe_ptr(), self.base.scratch.unsafe_ptr(), Int64(count), Int64(first), Int64(slots),
            Int64(a.i0), Int64(a.i1), Int64(a.i2), Int64(a.i3), Int64(a.i4), Int64(a.i5), Int64(a.i6), Int64(a.i7), Int64(a.i8), Int64(a.i9),
            Int64(a.i10), grid_dim=(_grid(count), 1, 1), block_dim=(_TPB, 1, 1))

    def run[CELL: Int](mut self, units: Int, slots: Int, singles: Int, work: Int, a: QuadArgs) raises:
        comptime if _evaluates(CELL):
            var which = _asked_of(self.places, CELL, a.i9, singles)
            if which >= 0 and units > 0:
                var each = _each(CELL, self.programs[which].program.place.evaluations)
                var span = points_span(units, each, opt_range(2 * slots, units))
                if len(self.base.scratch) < span * slots:
                    self.base.ctx.synchronize()
                    self.base.scratch = self.base.ctx.enqueue_create_buffer[DType.uint64](span * slots)
                var first = 0
                while first < units:  # driver-loop: over the launch ranges
                    var count = min(span, units - first)
                    self._pass[CELL, EV_ASK](count, first, slots, a)
                    self.programs[which].answer[DType.uint64](self.base.scratch, count, slots, CELL == OC_SLOPES, each)
                    self._pass[CELL, EV_TAKE](count, first, slots, a)
                    first += count
                return
        self.base.run[CELL](units, slots, singles, work, a)

    def take(mut self, at: Int, count: Int) raises -> List[UInt64]:
        return self.base.take(at, count)

    def finish(mut self) raises:
        self.base.finish()


struct OdrAskedHost(OdrColumn):
    var base: OdrHost
    var places: List[Int]
    var programs: List[PointsHost]
    #: every unit's words of one launch range, kept from its first pass to its second
    var units: List[UInt64]

    def __init__(out self, var plans: List[UInt64], var singles: List[Float32], words: Int) raises:
        var found = points_places(plans)
        self.base = OdrHost(plans^, singles^, words)
        self.places = List[Int]()
        self.programs = List[PointsHost]()
        self.units = List[UInt64]()
        for k in range(len(found)):  # small-loop(the programs that call the library)
            self.places.append(found[k].at)
            self.programs.append(PointsHost(found[k].copy(), String(_WHERE)))

    def put(mut self, at: Int, var values: List[UInt64]) raises:
        self.base.put(at, values^)

    def load(mut self, at: Int, address: Int, lead: Int, n: Int, there: Bool) raises:
        self.base.load(at, address, lead, n, there)

    def give(mut self, at: Int, lead: Int, n: Int, address: Int, there: Bool) raises:
        self.base.give(at, lead, n, address, there)

    def load_words(mut self, at: Int, address: Int, lead: Int, n: Int, there: Bool) raises:
        self.base.load_words(at, address, lead, n, there)

    def give_words(mut self, at: Int, lead: Int, n: Int, address: Int, there: Bool) raises:
        self.base.give_words(at, lead, n, address, there)

    def _pass[CELL: Int, EV: Int](mut self, count: Int, first: Int, slots: Int, a: QuadArgs) raises:
        var tasks = max(host_predict_task_count_work(count, count * (4 * slots + 60)), 1)
        var chunk = host_predict_chunk(count, tasks)
        var plan = Int(self.base.plans.unsafe_ptr())
        var words = Int(self.base.words.unsafe_ptr())
        var units = Int(self.units.unsafe_ptr())

        def task(t: Int) {imm a, imm plan, imm words, imm units, imm count, imm first, imm slots, imm chunk}:
            for u in range(t * chunk, min((t + 1) * chunk, count)):  # native data loop (this task's units)
                comptime if CELL >= OC_ADJOINT:
                    adjoint_asked_cell[CELL, EV](first + u, a, PW(unsafe_from_address=plan), PW(unsafe_from_address=words),
                                                 PW(unsafe_from_address=units).unsafe_offset(u * slots))
                else:
                    odr_cell[CELL, EV](first + u, a, PW(unsafe_from_address=plan), PW(unsafe_from_address=words),
                                       PW(unsafe_from_address=units).unsafe_offset(u * slots))

        host_parallelize(task, tasks)

    def run[CELL: Int](mut self, units: Int, slots: Int, singles: Int, work: Int, a: QuadArgs) raises:
        comptime if _evaluates(CELL):
            var which = _asked_of(self.places, CELL, a.i9, singles)
            if which >= 0 and units > 0:
                var each = _each(CELL, self.programs[which].program.place.evaluations)
                var span = points_span(units, each, opt_range(2 * slots, units))
                if len(self.units) < span * slots:
                    self.units.resize(span * slots, UInt64(0))
                var first = 0
                while first < units:  # driver-loop: over the ranges
                    var count = min(span, units - first)
                    self._pass[CELL, EV_ASK](count, first, slots, a)
                    self.programs[which].answer[DType.uint64](Int(self.units.unsafe_ptr()), count, slots, CELL == OC_SLOPES, each)
                    self._pass[CELL, EV_TAKE](count, first, slots, a)
                    first += count
                return
        self.base.run[CELL](units, slots, singles, work, a)

    def take(mut self, at: Int, count: Int) raises -> List[UInt64]:
        return self.base.take(at, count)

    def finish(mut self) raises:
        self.base.finish()
