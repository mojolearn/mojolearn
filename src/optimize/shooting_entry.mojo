# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""integrate.multiple_shooting BEHIND THE C INTERFACE (operation 34 of the optimize family's function entry): the numbers of a differential
equation, and the states its segments start from, fitted to observations of its solution (H. G. Bock, 1983). The problem and its words are
optimize/shooting_cells.mojo's; the segments' integration optimize/shooting_model.mojo's; the steps are least_squares' own methods
(optimize/lsq_drive.mojo), which ask a problem for its residuals and its Jacobian and do not know who makes them.

CONTINUITY. 'penalty': the cost is half the sum of ((y - d) / sigma)^2 and of continuity_weight gap^2, one solve. 'constraint': the gaps are
0, by the augmented Lagrangian (M. R. Hestenes, 1969; M. J. D. Powell, 1969; J. Nocedal and S. J. Wright, Numerical Optimization, 17.3): a
solve with the gaps shifted by their multipliers over the weight, the multipliers moved on, the weight ten times larger where a step has not
made the largest gap four times smaller, until the largest gap is below constraint_tol of the states. Each solve starts where the last
one ended. With one segment there is no gap and both are single shooting.

THE REQUEST (optimize/optimize_fn_entry.mojo's layout):
  arrays 0 y0, 1 t (float64), 2 y, 3 args, 4 sigma, 5 segment_times (float64), 6 states0, each with its rank and extents; addresses 7 and 8
         args_lower and args_upper, their lengths ints 73 and 74
  ints   72 fun's handle; 75 n_segments (-1: None); 76 continuity (0 penalty, 1 constraint); 77 fit_y0; 78 hessian; 79 the method;
         80 the solver (0 trf, 1 lm, 2 dogbox); 81 tr_solver (0 None, 1 lsmr, 2 exact); 82 max_nfev (-1: None)
  floats 0 rtol, 1 atol, 2 ftol, 3 xtol, 4 gtol, 5 continuity_weight, 6 constraint_tol

WHAT IS READ WHERE. The observations, their times, the first numbers and the bounds are read on the host, once, where the times decide the
segments; the fit then runs where the library computes, and its answer comes home once. No vector of the unknowns crosses between.

CARE: everything here is once a fit, but for the loop over the multiplier steps. State: none. Unsafe memory operations: the family's typed
views of the request's addresses, and the addresses of lists that are named again after the call that reads them."""
from std.memory import ArcPointer
from autograd.program_literals import ProgramLiterals
from checks.numerics import _nd_add, _nd_div, _nd_inf, _nd_mul, _nd_sub
from core.fn_f5_shared import (
    F5FloatPtr, F5IntPtr, f5_addr, f5_count, f5_field, f5_fill, f5_floats, f5_ints, f5_mint, f5_shape_text, f5_singles, f5_text_field,
)
from core.host_column import host_items
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorCall
from core.result_array import result_notices_append
from core.result_store import ResultArray
from optimize.asked_programs import GivenProgram
from optimize.fn_shared import opt_objective_record, opt_put, opt_put_flag, opt_put_int, opt_put_one, opt_shape
from optimize.ivp_fn_entry import ivp_plan_of
from optimize.linalg_body import opt_sqrt
from optimize.lsoda_table import LsodaOptions
from optimize.lsq_asked import LsqReplay
from optimize.lsq_body import LSQ_BAD_START, LsqProblem, LsqSettings, lsq_make_feasible
from optimize.lsq_cells import LOSS_LINEAR, WEIGHT_ROWS, lsq_at
from optimize.lsq_device import lsq_device_kept
from optimize.lsq_drive import LsqDrive, lsq_dogbox, lsq_lm, lsq_trf
from optimize.lsq_drive_words import DH_COST, DH_NFEV, DH_NJEV, DH_OPTIMALITY, DH_STATUS, DV_X, ST_BEGIN, dv_at
from optimize.lsq_fn_entry import _message, _tolerance
from optimize.lsq_lsmr_body import lsmr_defaults
from optimize.sensitivity_program import SENSITIVITY_MOST, sensitivity_record
from optimize.shooting_cells import SH_ARGS, SH_K, SH_M, SH_N, SH_P, SH_SKIP, SH_STRIDE, SH_TIMES, SH_WIDE, SH_WORDS, SH_X
from optimize.shooting_model import ShootingModel
from optimize.stepper_answer import IvpPlan
from optimize.words import IV_ARGS
from usermodel.jacobian import replayed_plan
from usermodel.lower import UmRecord

comptime OPTIMIZE_FN_SHOOTING = 34

comptime _WHERE = "mojolearn.integrate.multiple_shooting"
comptime _ADDRESSES = 18
comptime _INTS = 86
comptime _A_LOWER = 7
comptime _A_UPPER = 8
comptime _I_FUN = 72
comptime _I_LOWER = 73
comptime _I_UPPER = 74
comptime _I_SEGMENTS = 75
comptime _I_CONTINUITY = 76
comptime _I_FIT_Y0 = 77
comptime _I_HESSIAN = 78
comptime _I_METHOD = 79
comptime _I_SOLVER = 80
comptime _I_TR_SOLVER = 81
comptime _I_MAX_NFEV = 82
comptime _F_WEIGHT = 5
comptime _F_GAP = 6
comptime _LM = 1
comptime _DOGBOX = 2
#: the segments where the call names none
comptime _SEGMENTS = 8
#: the multiplier steps of a constrained fit, and its largest weight
comptime _MOST_STEPS = 30
comptime _MOST_WEIGHT = Float32(1e8)


struct _Data(Movable):
    """A call's observations cut into segments, on the host."""

    var n: Int
    var m: Int
    var K: Int
    var bounds: List[Float64]    # b_0 .. b_K
    var of_time: List[Int]       # the segment of each time, and its place among the segment's times
    var place: List[Int]
    var counts: List[Int]        # the times each segment answers
    var most: Int

    def __init__(out self, n: Int, m: Int):
        self.n = n
        self.m = m
        self.K = 1
        self.bounds = List[Float64]()
        self.of_time = List[Int]()
        self.place = List[Int]()
        self.counts = List[Int]()
        self.most = 0


def _cut(a: F5IntPtr, q: F5IntPtr, n: Int, where: String) raises -> _Data:
    """The times read, and the segments they fall in: a time on a boundary belongs to the segment that starts there."""
    var t_shape = opt_shape(q, 1)
    if len(t_shape) != 1 or t_shape[0] < 2:
        raise Error("ValueError: " + where + ": t holds the times of the observations, (m,), two at least; got shape " + f5_shape_text(t_shape))
    var m = t_shape[0]
    var t = f5_floats(a[unsafe_offset=1])
    for j in range(m):  # admission: the times
        if not (abs(t[unsafe_offset=j]) < Float64(_nd_inf())) or (j > 0 and not (t[unsafe_offset=j] > t[unsafe_offset=j - 1])):
            raise Error("ValueError: " + where + ": the times of t must be finite and ascending")
    var d = _Data(n, m)
    d.bounds.append(t[unsafe_offset=0])
    if a[unsafe_offset=5] != 0:
        if q[unsafe_offset=_I_SEGMENTS] >= 0:
            raise Error("ValueError: " + where + ": give n_segments or segment_times, not both")
        var cut_shape = opt_shape(q, 5)
        if len(cut_shape) != 1:
            raise Error("ValueError: " + where + ": segment_times holds the times between segments, (k,); got shape " + f5_shape_text(cut_shape))
        for k in range(cut_shape[0]):  # admission: the boundaries
            var at = f5_floats(a[unsafe_offset=5])[unsafe_offset=k]
            if not (at > d.bounds[k] and at < t[unsafe_offset=m - 1]):
                raise Error("ValueError: " + where + ": the times of segment_times must ascend, between the first and the last of t")
            d.bounds.append(at)
        d.K = cut_shape[0] + 1
    else:
        var asked = q[unsafe_offset=_I_SEGMENTS]
        if asked == 0 or asked > m - 1:
            raise Error("ValueError: " + where + ": n_segments must be at least 1 and below the number of times, " + String(m) + "; got "
                        + String(asked))
        d.K = asked if asked > 0 else min(_SEGMENTS, m - 1)
        for k in range(1, d.K):  # admission: the boundaries, as many intervals of the data in each as can be
            d.bounds.append(t[unsafe_offset=(k * (m - 1)) // d.K])
    d.bounds.append(t[unsafe_offset=m - 1])
    for k in range(d.K):  # admission: the segments
        if not (Float32(d.bounds[k + 1] - d.bounds[k]) > Float32(0)):
            raise Error("ValueError: " + where + ": a segment is too short for float32 times")
        d.counts.append(0)
    var k = 0
    for j in range(m):  # admission: the times' segments
        while k + 1 < d.K and t[unsafe_offset=j] >= d.bounds[k + 1]:
            k += 1
        d.of_time.append(k)
        d.place.append(d.counts[k])
        d.counts[k] += 1
    for k in range(d.K - 1):  # admission: each segment answers its end too; the last one's is the last time
        d.counts[k] += 1
    for k in range(d.K):  # admission: the longest
        d.most = max(d.most, d.counts[k])
    return d^


def _clocks(a: F5IntPtr, d: _Data) -> List[Float32]:
    """A row a segment: its start, its length, and its times since its start; a place no time fills is never reached."""
    var wide = 2 + d.most
    var rows = List[Float32](length=d.K * wide, fill=_nd_inf())
    for k in range(d.K):  # admission: the segments
        rows[k * wide] = Float32(d.bounds[k])
        rows[k * wide + 1] = Float32(d.bounds[k + 1] - d.bounds[k])
        if k < d.K - 1:
            rows[k * wide + 2 + d.counts[k] - 1] = rows[k * wide + 1]
    for j in range(d.m):  # admission: the times
        var k = d.of_time[j]
        rows[k * wide + 2 + d.place[j]] = Float32(f5_floats(a[unsafe_offset=1])[unsafe_offset=j] - d.bounds[k])
    return rows^


def _described(d: _Data, numbers: Int, skip: Int, wide: Int, size: Int, plan: IvpPlan) -> List[Int32]:
    """The description the cells read (shooting_cells.mojo SH_*)."""
    var h = List[Int32](length=SH_WORDS, fill=Int32(0))
    h[SH_N] = Int32(d.n)
    h[SH_P] = Int32(numbers)
    h[SH_K] = Int32(d.K)
    h[SH_M] = Int32(d.m)
    h[SH_SKIP] = Int32(skip)
    h[SH_TIMES] = Int32(d.most)
    h[SH_WIDE] = Int32(wide)
    h[SH_X] = Int32(size)
    h[SH_ARGS] = Int32(plan.p[IV_ARGS])
    h[SH_STRIDE] = Int32(len(plan.c))
    for j in range(d.m):  # admission: the times
        h.append(Int32(d.of_time[j]))
    for j in range(d.m):  # admission: the times
        h.append(Int32(d.place[j]))
    for k in range(d.K):  # admission: the segments
        h.append(Int32(d.counts[k] - 1))
    return h^


def _segment_plan(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, record: UmRecord, wide: Int, numbers: Int, times: Int, where: String,
                  mut notices: List[String]) raises -> IvpPlan:
    """One segment's integration of the program `record` of `wide` values as solve_ivp admits it; its clock and its times stand in for each
    segment's own (shooting_cells.mojo `shoot_block_cell`)."""
    var rounded = ProgramLiterals()
    var own_fun = GivenProgram(q[unsafe_offset=_I_FUN], record.lowered(List[Int](), rounded))
    var none = GivenProgram(0)
    var start = List[Float32](length=wide, fill=Float32(0))
    var span: List[Float64] = [0.0, Float64(times)]
    var at = List[Float64](capacity=times)
    for k in range(times):  # admission: as many times as the longest segment has
        at.append(Float64(k + 1))
    var addresses = List[Int](length=_ADDRESSES, fill=0)
    addresses[0] = Int(start.unsafe_ptr())
    addresses[1] = Int(span.unsafe_ptr())
    addresses[2] = Int(at.unsafe_ptr())
    addresses[3] = a[unsafe_offset=3] if numbers > 0 else 0
    var ints = List[Int](length=_INTS, fill=0)
    ints[0] = 1
    ints[8] = wide
    ints[1] = 1
    ints[16] = 2
    ints[2] = 1
    ints[24] = times
    ints[3] = 1
    ints[32] = numbers
    ints[_I_FUN] = q[unsafe_offset=_I_FUN]
    ints[_I_METHOD] = q[unsafe_offset=_I_METHOD]
    var floats: List[Float64] = [0.0, Float64(_nd_inf()), f[unsafe_offset=0], f[unsafe_offset=1], -1.0, -1.0, -1.0, 0.0]
    var own = LsodaOptions()
    var plan = ivp_plan_of(f5_ints(Int(addresses.unsafe_ptr())), f5_ints(Int(ints.unsafe_ptr())), f5_floats(Int(floats.unsafe_ptr())), where,
                           String("fun"), False, own, String(""), notices, own_fun, none, 0)
    _ = len(start)  # read through their addresses above
    _ = len(span)
    _ = len(at)
    _ = len(addresses)
    _ = len(ints)
    _ = len(floats)
    return plan^


def _sides(a: F5IntPtr, q: F5IntPtr, d: _Data, weight: Float32, mut y: List[Float32], mut w: List[Float32], where: String) raises:
    """The data and its factors 1 / sigma, an observation that is NaN with the factor 0, then the gaps': 0 and sqrt(weight)."""
    var shape = opt_shape(q, 2)
    if len(shape) != 2 or shape[0] != d.n or shape[1] != d.m:
        raise Error("ValueError: " + where + ": y holds the observations, (n, m), a row a component of y0 and a column a time of t, (" + String(d.n)
                    + ", " + String(d.m) + "); got shape " + f5_shape_text(shape))
    var form = -1  # 0 one error, 1 one a component, 2 one an observation
    if a[unsafe_offset=4] != 0:
        var given = opt_shape(q, 4)
        if len(given) == 0:
            form = 0
        elif len(given) == 1 and given[0] == d.n:
            form = 1
        elif len(given) == 2 and given[0] == d.n and given[1] == d.m:
            form = 2
        else:
            raise Error("ValueError: " + where + ": sigma holds one error, one a component, (n,), or one an observation, (n, m); got shape "
                        + f5_shape_text(given))
    var data = d.n * d.m
    var total = data + (d.K - 1) * d.n
    y = List[Float32](length=total, fill=Float32(0))
    w = List[Float32](length=total, fill=opt_sqrt(weight))
    var src = f5_singles(a[unsafe_offset=2])
    var seen = 0
    for e in range(data):  # admission: the observations, once a fit
        var factor = Float32(1)
        if form >= 0:
            var s = f5_singles(a[unsafe_offset=4])[unsafe_offset=0 if form == 0 else (e // d.m if form == 1 else e)]
            if not (s > Float32(0)) or not (s < _nd_inf()):
                raise Error("ValueError: " + where + ": the errors of sigma must be positive finite numbers")
            factor = _nd_div(Float32(1), s)
        var v = src[unsafe_offset=e]
        if v != v:
            w[e] = Float32(0)
            continue
        if not (v > -_nd_inf() and v < _nd_inf()):
            raise Error("ValueError: " + where + ": an observation of y is infinite; NaN marks one that was not made")
        y[e] = v
        w[e] = factor
        seen += 1
    if seen == 0:
        raise Error("ValueError: " + where + ": every observation of y is NaN")


def _guess(a: F5IntPtr, d: _Data, y0: List[Float32], mut states: List[Float32]):
    """Where the segments start without states0: y0, then the observations at the boundary, on the line between the nearest two; a component
    that was never observed stays at y0's."""
    var t_at = a[unsafe_offset=1]
    var src = a[unsafe_offset=2]
    var to = Int(states.unsafe_ptr())
    var y0_at = Int(y0.unsafe_ptr())
    var bounds_at = Int(d.bounds.unsafe_ptr())
    var m = d.m
    var n = d.n
    var K = d.K

    def component(i: Int) {imm t_at, imm src, imm to, imm y0_at, imm bounds_at, imm m, imm n, imm K}:
        var row = f5_singles(src).unsafe_offset(i * m)
        var t = f5_floats(t_at)
        var before = -1  # the last observation at or before the boundary
        var after = 0    # the first one past it (m: none)
        var j = 0
        for k in range(1, K):  # admission: the boundaries, ascending; the observations are passed once
            var b = f5_floats(bounds_at)[unsafe_offset=k]
            while j < m and t[unsafe_offset=j] <= b:
                if row[unsafe_offset=j] == row[unsafe_offset=j]:
                    before = j
                j += 1
            after = max(after, j)
            while after < m and row[unsafe_offset=after] != row[unsafe_offset=after]:
                after += 1
            var v = f5_singles(y0_at)[unsafe_offset=i]
            if before >= 0 and after < m:
                var share = _nd_div(Float32(b - t[unsafe_offset=before]), Float32(t[unsafe_offset=after] - t[unsafe_offset=before]))
                v = _nd_add(row[unsafe_offset=before], _nd_mul(share, _nd_sub(row[unsafe_offset=after], row[unsafe_offset=before])))
            elif before >= 0:
                v = row[unsafe_offset=before]
            elif after < m:
                v = row[unsafe_offset=after]
            f5_singles(to)[unsafe_offset=k * n + i] = v

    host_items(component, n, n * (m + K))
    _ = len(y0)
    _ = len(d.bounds)


def _bound(address: Int, count: Int, numbers: Int, none: Float32, name: String, where: String) raises -> List[Float32]:
    var side = List[Float32](length=numbers, fill=none)
    if address == 0:
        return side^
    if count != numbers:
        raise Error("ValueError: " + where + ": " + name + " holds " + String(count) + " numbers; args has " + String(numbers))
    for k in range(numbers):  # admission: the bounds
        side[k] = f5_singles(address)[unsafe_offset=k]
    return side^


struct _Found(Movable):
    """What the solves of a fit leave."""

    var status: Int
    var nfev: Int
    var njev: Int
    var cost: Float32
    var optimality: Float32
    var x: List[Float32]
    var rows: List[ResultArray]  # fun and jac
    var hess: List[Float32]
    var told: List[Float32]      # the segments' values at the data's times, then the gaps

    def __init__(out self):
        self.status = 0
        self.nfev = 0
        self.njev = 0
        self.cost = Float32(0)
        self.optimality = Float32(0)
        self.x = List[Float32]()
        self.rows = List[ResultArray]()
        self.hess = List[Float32]()
        self.told = List[Float32]()


struct _Ask(Movable):
    """What every solve of a fit is asked with."""

    var size: Int     # the unknowns
    var total: Int    # the residuals
    var lm: Bool
    var dogbox: Bool
    var lsmr: Bool
    var bounded: Bool
    var bounds: List[Float32]
    var o: LsqSettings

    def __init__(out self, size: Int, total: Int, solver: Int, lsmr: Bool, bounded: Bool, var bounds: List[Float32], var o: LsqSettings):
        self.size = size
        self.total = total
        self.lm = solver == _LM
        self.dogbox = solver == _DOGBOX
        self.lsmr = lsmr and solver != _LM
        self.bounded = bounded
        self.bounds = bounds^
        self.o = o^


def _x_place(drive: LsqDrive, size: Int) raises -> Int:
    """The address of a solve's unknowns on this library's column."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return Int(drive.words.host_at(dv_at(size, DV_X)))
    else:
        var strip = drive.words.held[0].copy()
        var address = Int(strip.unsafe_ptr()) + 4 * dv_at(size, DV_X)
        _ = strip^  # (the solve holds it)
        return address


def _solved(model: ArcPointer[ShootingModel], ask: _Ask, x: List[Float32], warm: Bool, solves: Bool, answers: Bool, curve: List[ArcPointer[ShootingModel]],
            constrained: Bool, mut found: _Found) raises:
    """One least-squares problem of the fit, with the data's side as the model holds it: from `x`, or (`warm`) from where the last one ended.
    `solves`: its solve; else the answer alone is made there. `answers`: the fit's answer is read off it; else its unknowns are put by for the
    next. `curve`: the model of second derivatives (one or none)."""
    var size = ask.size
    var total = ask.total
    var start = x.copy()
    var x_there = 0
    var y = List[Float32]()
    var w: List[Float32] = [Float32(1)]
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        y = model[].side_host(False)
        w = model[].side_host(True)
        if warm:
            start = model[].warm_host()
    else:
        if warm:
            x_there = model[].warm_at()
    var problem = LsqProblem(replayed_plan(size, total), y^, w^, WEIGHT_ROWS, ask.lsmr, True, List[Float32]())
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        problem.lend(0, 0, model[].side(False))
        problem.lend_weights(model[].side(True))
    var inner = lsmr_defaults(ask.lsmr)
    var scale = List[Float32](length=size, fill=Float32(1))
    try:
        problem.replays(LsqReplay(model))
        problem.open(ask.o.loss, ask.o.f_scale)
        var drive = LsqDrive(size, total, ask.o, start, x_there, scale, ask.bounds, ask.bounded, ask.lm, Float32(100), inner, ask.dogbox)
        if not solves:
            problem.cost_queue(drive.words, dv_at(size, DV_X))
            drive.stage[ST_BEGIN](problem)
            drive.look()
            found.cost = drive.h(DH_COST)
        elif ask.lm:
            lsq_lm(problem, drive, ask.o)
        elif ask.dogbox:
            lsq_dogbox(problem, drive, ask.o, inner)
        else:
            lsq_trf(problem, drive, ask.o, inner, ask.bounded)
        if drive.bad():
            raise Error("ValueError: " + String(_WHERE) + ": the integration from the first guess does not reach the end of every segment, or is not "
                        + "finite: take more segments, or start nearer (args, states0)")
        var x_at = _x_place(drive, size)
        if solves:
            drive.look()  # (lm's END stage is queued and not read)
            found.status = Int(drive.h(DH_STATUS))
            found.nfev += Int(drive.h(DH_NFEV))
            found.njev += Int(drive.h(DH_NJEV))
            found.cost = drive.h(DH_COST)
            found.optimality = drive.h(DH_OPTIMALITY)
        if answers:
            var fun = f5_field("fun", MEMBER_F32, List[Int](length=1, fill=total), False)
            var shape: List[Int] = [total, size]
            var jac = f5_field("jac", MEMBER_F32, shape, False)
            var rows = problem.answer_queue(drive.words, dv_at(size, DV_X))
            found.x = drive.take_queue(dv_at(size, DV_X), size)
            drive.look()
            problem.answer_part(rows, lsq_at(f5_addr(fun)), lsq_at(f5_addr(jac)))
            found.rows.append(fun^)
            found.rows.append(jac^)
            found.told = model[].told(x_at, False)  # (the states are those of x: the rows were just made of them)
            if len(curve) > 0:
                var multipliers = model[].multipliers_at()
                comptime if MEMBER_ROUTE_COLUMN_HOST:
                    var rows_at = Int(problem.rows.unsafe_ptr())
                    var w_at = Int(problem.w.unsafe_ptr())
                    found.hess = curve[0][].hessian(x_at, rows_at, w_at, multipliers, constrained)
                else:
                    var kept = lsq_device_kept(problem.dev, False)
                    var weights = model[].side(True)
                    found.hess = curve[0][].hessian(x_at, Int(kept.unsafe_ptr()), weights, multipliers, constrained)
                    _ = kept^  # (the solve's own buffer, held to its end)
        else:
            model[].keep(x_at)
        drive.close()
    finally:
        problem.close()
    _ = len(start)
    _ = len(scale)


def _constrained(model: ArcPointer[ShootingModel], mut ask: _Ask, x: List[Float32], weight: Float32, tol: Float32, curve: List[ArcPointer[ShootingModel]],
                 mut found: _Found) raises -> Bool:
    """The fit with the gaps at 0 (module note CONTINUITY). Whether they came below the tolerance."""
    var mu = weight
    var last = _nd_inf()
    var closed = False
    var limit = ask.o.max_nfev
    for step in range(_MOST_STEPS):  # driver-loop: over the multiplier steps, each solve from the one before
        ask.o.max_nfev = limit - found.nfev
        _solved(model, ask, x, step > 0, True, False, curve, True, found)
        var size = Float32(1)
        var warm = model[].warm_at()
        var gap = model[].gap(warm, size)
        closed = gap <= _nd_mul(tol, size)
        var after = mu
        if not closed and gap > _nd_mul(Float32(0.25), last):
            after = min(_nd_mul(mu, Float32(10)), _MOST_WEIGHT)
        model[].shift(mu, _nd_div(Float32(1), after), opt_sqrt(after))
        if closed or found.nfev >= limit:
            break
        last = gap
        mu = after
    model[].plain()
    ask.o.max_nfev = limit
    _solved(model, ask, x, True, False, True, curve, True, found)
    return closed


def shooting_run(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, result: Int) raises:
    """`integrate.multiple_shooting` (module note)."""
    var where = String(_WHERE)
    if a[unsafe_offset=0] == 0 or a[unsafe_offset=1] == 0 or a[unsafe_offset=2] == 0:
        raise Error("TypeError: " + where + ": t, y and y0 are required")
    if q[unsafe_offset=_I_FUN] == 0:
        raise Error("TypeError: " + where + ": no function: give fun, a mojolearn.optimize.UserObjective over a saved mojolearn.ops program of t "
                    + "and y that answers dy/dt")
    var y_shape = opt_shape(q, 0)
    if len(y_shape) != 1 or y_shape[0] < 1:
        raise Error("ValueError: " + where + ": y0 is one initial state, (n,); got shape " + f5_shape_text(y_shape))
    var n = y_shape[0]
    var numbers = f5_count(opt_shape(q, 3)) if a[unsafe_offset=3] != 0 else 0
    var weight = Float32(f[unsafe_offset=_F_WEIGHT])
    if not (weight > Float32(0)) or not (weight < _nd_inf()):
        raise Error("ValueError: " + where + ": continuity_weight must be a positive finite number")
    var tol = Float32(f[unsafe_offset=_F_GAP])
    if not (tol > Float32(0)) or not (tol < _nd_inf()):
        raise Error("ValueError: " + where + ": constraint_tol must be a positive finite number")
    var d = _cut(a, q, n, where)
    var y = List[Float32]()
    var w = List[Float32]()
    _sides(a, q, d, weight, y, w, where)
    # the unknowns' start: args, then the segments' states
    var skip = 0 if q[unsafe_offset=_I_FIT_Y0] != 0 else 1
    var size = numbers + (d.K - skip) * n
    if size == 0:
        raise Error("ValueError: " + where + ": nothing to fit: there is no args, and with fit_y0 False and one segment every state is given")
    var y0 = List[Float32](capacity=n)
    y0.extend(Span(unsafe_ptr=f5_singles(a[unsafe_offset=0]), length=n))
    var states = List[Float32](length=d.K * n, fill=Float32(0))
    for i in range(n):  # admission: the first state
        states[i] = y0[i]
    if a[unsafe_offset=6] != 0:
        var given = opt_shape(q, 6)
        if len(given) != 2 or given[0] != d.K or given[1] != n:
            raise Error("ValueError: " + where + ": states0 holds a start for each segment, (" + String(d.K) + ", " + String(n) + "); got shape "
                        + f5_shape_text(given))
        for e in range(skip * n, d.K * n):  # admission: the segments' starts
            states[e] = f5_singles(a[unsafe_offset=6])[unsafe_offset=e]
    else:
        _guess(a, d, y0, states)
    var x = List[Float32](capacity=size)
    if numbers > 0:
        x.extend(Span(unsafe_ptr=f5_singles(a[unsafe_offset=3]), length=numbers))
    x.extend(Span(states)[skip * n : d.K * n])
    for e in range(size):  # admission: the first guess
        if not (abs(x[e]) < _nd_inf()):
            raise Error("ValueError: " + where + ": args, y0 and states0 must be finite")
    for i in range(n):  # admission: a first state that is given
        if not (abs(y0[i]) < _nd_inf()):
            raise Error("ValueError: " + where + ": args, y0 and states0 must be finite")
    # the bounds of args, and the solver's settings
    var bounds = _bound(a[unsafe_offset=_A_LOWER], q[unsafe_offset=_I_LOWER], numbers, -_nd_inf(), String("args_lower"), where)
    bounds.extend(List[Float32](length=size - numbers, fill=-_nd_inf()))
    bounds.extend(_bound(a[unsafe_offset=_A_UPPER], q[unsafe_offset=_I_UPPER], numbers, _nd_inf(), String("args_upper"), where))
    bounds.extend(List[Float32](length=size - numbers, fill=_nd_inf()))
    var bounded = False
    for k in range(numbers):  # admission: the bounds
        if not (bounds[k] < bounds[size + k]):
            raise Error("ValueError: Each lower bound must be strictly less than each upper bound.")
        if not (x[k] >= bounds[k] and x[k] <= bounds[size + k]):
            raise Error("ValueError: " + where + ": args lies outside its bounds")
        bounded = bounded or bounds[k] > -_nd_inf() or bounds[size + k] < _nd_inf()
    var total = n * d.m + (d.K - 1) * n
    var solver = q[unsafe_offset=_I_SOLVER]
    if solver == _LM and bounded:
        raise Error("ValueError: " + where + ": solver 'lm' takes no bounds; use 'trf' or 'dogbox'")
    if solver == _LM and total < size:
        raise Error("ValueError: " + where + ": solver 'lm' needs as many residuals as unknowns; there are " + String(total) + " and " + String(size))
    if bounded and solver != _DOGBOX:
        lsq_make_feasible(lsq_at(Int(x.unsafe_ptr())), lsq_at(Int(bounds.unsafe_ptr())), lsq_at(Int(bounds.unsafe_ptr())).unsafe_offset(size), size,
                          False)
    var limit = q[unsafe_offset=_I_MAX_NFEV]
    if limit < 0:
        limit = 100 * size
    if limit < 1 or limit > 16777216:
        raise Error("ValueError: " + where + ": max_nfev must be None or in [1, 16777216]")
    var o = LsqSettings(_tolerance(True, f[unsafe_offset=2]), _tolerance(True, f[unsafe_offset=3]), _tolerance(True, f[unsafe_offset=4]), LOSS_LINEAR,
                        Float32(1), True, limit)
    if o.ftol == Float32(0) and o.xtol == Float32(0) and o.gtol == Float32(0):
        raise Error("ValueError: At least one of the tolerances must be higher than machine epsilon (2.22e-16).")
    # the equation of a solution and its derivatives, and the segments
    var notices = List[String]()
    var record = opt_objective_record(q[unsafe_offset=_I_FUN], where,
                                      String("fun must be a mojolearn.optimize.UserObjective over a saved mojolearn.ops program"))
    var joined = sensitivity_record(record, n, numbers, True, numbers > 0, where)
    var wide = n * (1 + n + numbers)
    var clocks = _clocks(a, d)
    var plan = _segment_plan(a, q, f, joined, wide, numbers, d.most, where, notices)
    var curve = List[ArcPointer[ShootingModel]]()
    if q[unsafe_offset=_I_HESSIAN] != 0:
        var wider = wide * (1 + wide + numbers)
        if wider > SENSITIVITY_MOST:
            raise Error("ValueError: " + where + ": hessian=True integrates the second derivatives beside the states, " + String(wider) + " values for "
                        + String(n) + " states and " + String(numbers) + " numbers; the limit is " + String(SENSITIVITY_MOST))
        var twice = sensitivity_record(joined, wide, numbers, True, numbers > 0, where)
        var unsaid = List[String]()
        var second = _segment_plan(a, q, f, twice, wider, numbers, d.most, where, unsaid)
        curve.append(ArcPointer(ShootingModel(table, _described(d, numbers, skip, wider, size, second), second.p, second.c, second.words, second.ints,
                                              clocks, y0, List[Float32](), List[Float32]())))
    var model = ArcPointer(ShootingModel(table, _described(d, numbers, skip, wide, size, plan), plan.p, plan.c, plan.words, plan.ints, clocks, y0, y, w))
    var ask = _Ask(size, total, solver, q[unsafe_offset=_I_TR_SOLVER] == 1, bounded, bounds^, o^)
    var constrained = q[unsafe_offset=_I_CONTINUITY] != 0 and d.K > 1
    var found = _Found()
    var closed = True
    if constrained:
        closed = _constrained(model, ask, x, weight, tol, curve, found)
    else:
        _solved(model, ask, x, False, True, True, curve, False, found)
    _answer(model, d, found, y0, numbers, skip, constrained, closed, len(curve) > 0, notices, result)
    for k in range(len(curve)):  # small-loop(one or none)
        curve[k][].close()
    model[].close()


def _answer(model: ArcPointer[ShootingModel], d: _Data, mut found: _Found, y0: List[Float32], numbers: Int, skip: Int, constrained: Bool, closed: Bool,
            curved: Bool, mut notices: List[String], result: Int) raises:
    """The RESULT."""
    var n = d.n
    var size = len(found.x)
    var data = n * d.m
    var fields = List[ResultArray]()
    fields.append(opt_put("args", found.x, 0, List[Int](length=1, fill=numbers)))
    var states = List[Float32](capacity=d.K * n)
    if skip == 1:
        states.extend(y0.copy())
    states.extend(Span(found.x)[numbers:size])
    var shape: List[Int] = [d.K, n]
    fields.append(opt_put("states", states, 0, shape))
    shape = [n, d.m]
    fields.append(opt_put("y", found.told, 0, shape))
    shape = [d.K - 1, n]
    fields.append(opt_put("gaps", found.told, data, shape))
    var cuts = f5_field("segment_times", MEMBER_F64, List[Int](length=1, fill=d.K + 1), False)
    f5_fill(cuts, d.bounds)
    fields.append(cuts^)
    fields.append(opt_put_one("cost", found.cost))
    while len(found.rows) > 0:  # small-loop(fun and jac)
        fields.append(found.rows.pop(0))
    fields.append(opt_put_one("optimality", found.optimality))
    if constrained:
        fields.append(opt_put("multipliers", model[].told(0, True), 0, shape))
    if curved:
        shape = [size, size]
        fields.append(opt_put("hess", found.hess, 0, shape))
    fields.append(opt_put_int("nfev", found.nfev))
    fields.append(opt_put_int("njev", found.njev))
    var status = found.status if closed else 0
    fields.append(opt_put_int("status", status))
    var texts = List[String]()
    if closed:
        texts.append(_message(status))
    else:
        texts.append("The segments do not join: the largest gap is above constraint_tol.")
        notices.append(String(_WHERE) + ": " + texts[0] + " Raise max_nfev or constraint_tol.")
    fields.append(f5_text_field("message", texts, 0))
    fields.append(opt_put_flag("success", status > 0))
    if len(notices) > 0:
        result_notices_append(fields, notices, List[Int](length=len(notices), fill=MEMBER_NOTICE_CATEGORY_USER))
    f5_mint(fields^, result)
