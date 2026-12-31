# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE QUADRATURE COLUMNS OF AN INTEGRAND THAT CALLS THE LIBRARY (lane w1256, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md part (g)):
optimize/quad_column.mojo's interface over `QuadDevice` and over `QuadHost`, which run every launch that evaluates no such program as
they are. A launch that does (optimize/quad_cells.mojo `quad_evaluates`) is run twice, its units' evaluations replayed between
(optimize/points_asked_run.mojo). So every driver of the quadratures (quad's QUADPACK rounds, nquad's levels, quad_vec, cubature,
tanhsinh, nsum, fixed_quad, qmc_quad, solve_bvp) is the one it was, and the columns of an ordinary integrand hold no statement of this.
solve_bvp's launch BV_JAC asks the derivative of every value of its program: a pull a value.

A REPLAYED VALUE IS A FLOAT32 NUMBER under the drivers' float64 sums: ASKS tells the entry to raise the tolerances to what such values show
and to state an error no smaller than their rounding (optimize/quad_fn_entry.mojo `_shown`, `_stated`).

WHICH COLUMN A CALL TAKES is decided once, when it is admitted (optimize/quad_fn_entry.mojo `_calls_library`). A call may hold several
programs (a limit of dblquad is one): each launch names its own by its place (QuadArgs.i9), so a call whose integrand calls the library
and whose limits do not evaluates the limits as before.

THE UNITS of a launch keep their own words from the first pass to the second, so a launch is cut to the units whose words and points
fit (`points_span`); a cut changes no word.

STATE: none of the module; the sessions are the column's fields and are closed with it."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from max.gpu.host import DeviceBuffer
from optimize.bvp_cells import BV_JAC
from optimize.device import OPT_TPB, _gid, _grid
from optimize.device_quad import QuadDevice
from optimize.host.host_quad import QuadHost
from optimize.points_asked_cells import EV_ASK, EV_TAKE
from optimize.points_asked_plan import PointsPlace, points_places
from optimize.points_asked_run import PointsDevice, PointsHost, points_span
from optimize.quad_cells import PW, quad_cell, quad_evaluates
from optimize.quad_column import QuadColumn
from optimize.quad_words import QC_AT, QC_SAMPLE, QuadArgs
from optimize.words import opt_range
from randstreams.qmc import QmcTable

comptime _WHERE = "mojolearn.integrate"


def _which(places: List[Int], at: Int) -> Int:
    """The program whose plan stands at `at` among those that call the library; -1: another."""
    for k in range(len(places)):  # small-loop(the call's programs, once a launch)
        if places[k] == at:
            return k
    return -1


def _evaluations(cell: Int) -> Int:
    """The most evaluations a unit of the launch `cell` makes: at x and at -x, but where it takes inputs as they are given."""
    return 1 if cell == QC_AT or cell == QC_SAMPLE or cell == BV_JAC else 2


def quad_asked_kernel[CELL: Int, EV: Int](plan: PW, w: PW, x: PW, scr: PW, units: Int64, first: Int64, slots: Int64, i0: Int64,
                                          i1: Int64, i2: Int64, i3: Int64, i4: Int64, i5: Int64, i6: Int64, i7: Int64, i8: Int64,
                                          i9: Int64, i10: Int64, i11: Int64, i12: Int64):
    """optimize/device_quad.mojo `quad_kernel`, by the evaluator EV."""
    var t = _gid()
    if t >= Int(units):
        return
    var a = QuadArgs(Int(i0), Int(i1), Int(i2), Int(i3), Int(i4), Int(i5), Int(i6), Int(i7), Int(i8), Int(i9), Int(i10),
                     Int(i11), Int(i12))
    quad_cell[CELL, EV](Int(first) + t, a, plan, w, x, scr.unsafe_offset(t * Int(slots)))


struct QuadAskedDevice(QuadColumn):
    comptime ASKS = True
    var base: QuadDevice
    var places: List[Int]
    var programs: List[PointsDevice]

    def __init__(out self, var plans: List[UInt64]) raises:
        self = Self(plans^, List[DeviceBuffer[DType.uint64]]())

    def __init__(out self, var plans: List[UInt64], asker: List[DeviceBuffer[DType.uint64]]) raises:
        var found = points_places(plans)
        self.base = QuadDevice(plans^, asker)
        self.places = List[Int]()
        self.programs = List[PointsDevice]()
        for k in range(len(found)):  # small-loop(the call's programs that call the library)
            self.places.append(found[k].at)
            self.programs.append(PointsDevice(found[k].copy(), String(_WHERE), self.base.ctx))

    def room(mut self, keep: Int, total: Int) raises:
        self.base.room(keep, total)

    def put(mut self, at: Int, var values: List[UInt64]) raises:
        self.base.put(at, values^)

    def put_array(mut self, at: Int, address: Int, count: Int) raises:
        self.base.put_array(at, address, count)

    def put_device(mut self, at: Int, src: DeviceBuffer[DType.uint64], count: Int) raises:
        self.base.put_device(at, src, count)

    def take_device(mut self, at: Int, count: Int, dst: DeviceBuffer[DType.uint64]) raises:
        self.base.take_device(at, count, dst)

    def sample(mut self, table: QmcTable, first: Int, n: Int, at: Int, total: Int) raises:
        self.base.sample(table, first, n, at, total)

    def _pass[CELL: Int, EV: Int](mut self, count: Int, first: Int, slots: Int, a: QuadArgs) raises:
        self.base.ctx.enqueue_function[quad_asked_kernel[CELL, EV]](
            self.base.plans.unsafe_ptr(), self.base.words.unsafe_ptr(), self.base.points.unsafe_ptr(), self.base.scratch.unsafe_ptr(),
            Int64(count), Int64(first), Int64(slots), Int64(a.i0), Int64(a.i1), Int64(a.i2), Int64(a.i3), Int64(a.i4), Int64(a.i5),
            Int64(a.i6), Int64(a.i7), Int64(a.i8), Int64(a.i9), Int64(a.i10), Int64(a.i11), Int64(a.i12),
            grid_dim=(_grid(count), 1, 1), block_dim=(OPT_TPB, 1, 1))

    def run[CELL: Int](mut self, units: Int, slots: Int, work: Int, a: QuadArgs) raises:
        comptime if quad_evaluates(CELL):
            var which = _which(self.places, a.i9)
            if which >= 0 and units > 0:
                var span = points_span(units, 2, opt_range(2 * slots, units))
                if len(self.base.scratch) < span * slots:
                    self.base.ctx.synchronize()
                    self.base.scratch = self.base.ctx.enqueue_create_buffer[DType.uint64](span * slots)
                var first = 0
                while first < units:  # driver-loop: over the launch ranges of one round
                    var count = min(span, units - first)
                    self._pass[CELL, EV_ASK](count, first, slots, a)
                    self.programs[which].answer[DType.uint64](self.base.scratch, count, slots, CELL == BV_JAC, _evaluations(CELL))
                    self._pass[CELL, EV_TAKE](count, first, slots, a)
                    first += count
                return
        self.base.run[CELL](units, slots, work, a)

    def take(mut self, at: Int, count: Int) raises -> List[UInt64]:
        return self.base.take(at, count)

    def take_array(mut self, at: Int, count: Int, address: Int) raises:
        self.base.take_array(at, count, address)

    def ran(self) -> Int:
        return self.base.ran()


struct QuadAskedHost(QuadColumn):
    comptime ASKS = True
    var base: QuadHost
    var places: List[Int]
    var programs: List[PointsHost]
    #: every unit's words of one launch range, kept from its first pass to its second
    var units: List[UInt64]

    def __init__(out self, var plans: List[UInt64]) raises:
        self = Self(plans^, List[DeviceBuffer[DType.uint64]]())

    def __init__(out self, var plans: List[UInt64], asker: List[DeviceBuffer[DType.uint64]]) raises:
        var found = points_places(plans)
        self.base = QuadHost(plans^, asker)
        self.places = List[Int]()
        self.programs = List[PointsHost]()
        self.units = List[UInt64]()
        for k in range(len(found)):  # small-loop(the call's programs that call the library)
            self.places.append(found[k].at)
            self.programs.append(PointsHost(found[k].copy(), String(_WHERE)))

    def room(mut self, keep: Int, total: Int) raises:
        self.base.room(keep, total)

    def put(mut self, at: Int, var values: List[UInt64]) raises:
        self.base.put(at, values^)

    def put_array(mut self, at: Int, address: Int, count: Int) raises:
        self.base.put_array(at, address, count)

    def put_device(mut self, at: Int, src: DeviceBuffer[DType.uint64], count: Int) raises:
        self.base.put_device(at, src, count)

    def take_device(mut self, at: Int, count: Int, dst: DeviceBuffer[DType.uint64]) raises:
        self.base.take_device(at, count, dst)

    def sample(mut self, table: QmcTable, first: Int, n: Int, at: Int, total: Int) raises:
        self.base.sample(table, first, n, at, total)

    def _pass[CELL: Int, EV: Int](mut self, count: Int, first: Int, slots: Int, a: QuadArgs) raises:
        var tasks = max(host_predict_task_count_work(count, count * (4 * slots + 60)), 1)
        var chunk = host_predict_chunk(count, tasks)
        var plan = Int(self.base.plans.unsafe_ptr())
        var words = Int(self.base.words.unsafe_ptr())
        var points = Int(self.base.points.unsafe_ptr())
        var units = Int(self.units.unsafe_ptr())

        def task(t: Int) {imm a, imm plan, imm words, imm points, imm units, imm count, imm first, imm slots, imm chunk}:
            for u in range(t * chunk, min((t + 1) * chunk, count)):  # native data loop (this task's units)
                quad_cell[CELL, EV](first + u, a, PW(unsafe_from_address=plan), PW(unsafe_from_address=words), PW(unsafe_from_address=points),
                                    PW(unsafe_from_address=units).unsafe_offset(u * slots))

        host_parallelize(task, tasks)

    def run[CELL: Int](mut self, units: Int, slots: Int, work: Int, a: QuadArgs) raises:
        comptime if quad_evaluates(CELL):
            var which = _which(self.places, a.i9)
            if which >= 0 and units > 0:
                var span = points_span(units, 2, opt_range(2 * slots, units))
                if len(self.units) < span * slots:
                    self.units.resize(span * slots, UInt64(0))
                var first = 0
                while first < units:  # driver-loop: over the ranges of one round
                    var count = min(span, units - first)
                    self._pass[CELL, EV_ASK](count, first, slots, a)
                    self.programs[which].answer[DType.uint64](Int(self.units.unsafe_ptr()), count, slots, CELL == BV_JAC, _evaluations(CELL))
                    self._pass[CELL, EV_TAKE](count, first, slots, a)
                    first += count
                return
        self.base.run[CELL](units, slots, work, a)

    def take(mut self, at: Int, count: Int) raises -> List[UInt64]:
        return self.base.take(at, count)

    def take_array(mut self, at: Int, count: Int, address: Int) raises:
        self.base.take_array(at, count, address)

    def ran(self) -> Int:
        return self.base.ran()
