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

SEVERAL TRAJECTORIES of one equation, a row of y0 each, are seen at the same times t (NaN where one was not) and cut at the same places: their
segments are more of one batch, and only q is common to them. WHAT IS OBSERVED is the state, or what the program `observe` answers of it.

THE SOLVE'S ROWS. 'exact' (and 'lm') factors the Jacobian: by blocks, a segment a block (optimize/shooting_chain.mojo), whose words and work grow as
the segments do, where optimize/lsq_chain.mojo `chain_pays` says so, from the sizes alone; else as a matrix, residuals times unknowns. 'lsmr' takes
products alone, of the rows in blocks (shooting_cells.mojo). Where tr_solver is None: 'exact', unless it would be a matrix of more words than one launch's
workspace may have (words.mojo OPT_WS_WORDS).

A SYSTEM WITH THE SECOND DERIVATIVE (hess_rhs) is solved by blocks whatever the sizes (optimize/shooting_hessian.mojo): hess is not made for it. With
'constraint' it is the saddle point's, the gaps kept closed.

THE REQUEST (optimize/optimize_fn_entry.mojo's layout):
  arrays 0 y0, 1 t (float64), 2 y, 3 args, 4 sigma, 5 segment_times (float64), 6 states0, each with its rank and extents but for t, whose length is
         int 16; addresses 7 and 8 args_lower and args_upper, their lengths ints 73 and 74, their dtype words 18 and 19; 9 hess_rhs, its length int 69 and its dtype word 70; 10 hess_held, 71 and 85
  ints   7 return_grad; 17 dtype; 64 to 68 the dtype words of y0, y, args, sigma and states0, which a session may lend on the device; 72 fun's handle;
         75 n_segments (-1: None); 76 continuity (0 penalty, 1 constraint); 77 fit_y0; 78 hessian; 79 the method;
         80 the solver (0 trf, 1 lm, 2 dogbox); 81 tr_solver (0 None, 1 lsmr, 2 exact); 82 max_nfev (-1: None); 83 return_jac;
         84 observe's handle (0: the state)
  floats 0 rtol, 1 atol, 2 ftol, 3 xtol, 4 gtol, 5 continuity_weight, 6 constraint_tol

WHAT IS READ WHERE. The times decide the segments and the bounds are settings: they are read on the host, once. The observations, their
errors and the first numbers are read where they lie, by two launches that leave four flags for the host (`ShootingModel.lay`); the fit runs
where the library computes. Of a call that was lent an array on the device the answers stay there, but for segment_times and the counts; a
host call's come home once.

THE WORD (lane S10e). dtype None or 'float32': float32. 'float64': every number of the fit is a binary64 in a 64-bit word (pkpd/width_steps.mojo): the
segments are solve_ivp's own float64 integrations (words.mojo IV_WIDE), of the joined program with the numbers as they were written
(optimize/sensitivity_program.mojo), and the solve is least_squares' float64 one; one body of each, over the word W. Its gradient is refused in words
(optimize/rules_shooting.mojo).

CARE: everything here is once a fit, but for the loop over the multiplier steps; of arrays in another width than the fit's, a copy of each, once. State: none. Unsafe memory operations: the family's typed
views of the request's addresses, and the addresses of lists that are named again after the call that reads them."""
from std.memory import ArcPointer
from autograd.program_literals import ProgramLiterals
from checks.numerics import _nd_inf
from core.device_lent import LentAnswers
from core.device_write import on_device
from core.fn_f5_shared import (
    F5FloatPtr, F5IntPtr, f5_addr, f5_count, f5_field, f5_fill, f5_floats, f5_ints, f5_mint, f5_shape_text, f5_text_field,
)
from core.member_dtypes import MEMBER_F64
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorCall
from core.result_array import result_notices_append
from core.result_store import ResultArray
from core.width_words import ugt, ule, ult, uneg, upos_inf
from optimize.asked_programs import GivenProgram
from optimize.fn_shared import opt_objective_record, opt_put_flag, opt_put_int, opt_shape
from optimize.ivp_fn_entry import ivp_plan_of
from optimize.ivp_lent import StepperGiven
from optimize.lsoda_table import LsodaOptions
from optimize.lsq_asked import LsqReplay
from optimize.lsq_body import LsqForm, LsqProblem, LsqSettings
from optimize.lsq_cells import LOSS_LINEAR, WEIGHT_ROWS
from optimize.lsq_chain import chain_pays
from optimize.lsq_chain_cells import ChainShape
from optimize.lsq_drive import LsqDrive, lsq_dogbox, lsq_lm, lsq_trf
from optimize.lsq_drive_words import (
    DH_COST, DH_NFEV, DH_NJEV, DH_OPTIMALITY, DH_OUTSIDE, DH_STATUS, DV_X, OPT_INSIDE, ST_BEGIN, ST_START, dv_at,
)
from optimize.lsq_fn_entry import _message, _tolerance
from optimize.lsq_lsmr_body import lsmr_defaults
from optimize.sensitivity_program import SENSITIVITY_MOST, sensitivity_record
from optimize.shooting_cells import (
    SA_ALONG, SA_ARGS, SA_FUN, SA_GAPS, SA_GRAD, SA_JAC, SA_KEPT, SA_LENGTHS, SA_MULTIPLIERS, SA_STATES, SA_Y, SC_HEAD, SE_COMPONENT, SE_EACH, SE_ONE, SF_ERROR, SF_INFINITE,
    SF_SEEN, SF_START, SH_ARGS, SH_B, SH_CLOCK, SH_K, SH_M, SH_N, SH_P, SH_Q, SH_S, SH_SEEN, SH_SKIP, SH_STRIDE, SH_TIMES, SH_WIDE, SH_WORDS, SH_X,
)
from optimize.shooting_hessian import HessianAsk, HessianSolve
from optimize.shooting_model import ShootingGiven, ShootingModel
from optimize.stepper_answer import StepperPlan
from optimize.stepper_call import STEPPER_FLOAT64, stepper_bytes, stepper_dtype, stepper_plan, stepper_words
from optimize.width_vectors import is_zero, wmin
from optimize.words import IV_ARGS, IV_PB, IVP_METHOD_LSODA, LO_SCALE, LT_OPTIONS, OPT_WS_WORDS
from pkpd.width_steps import oint, om, oq, osqrt, oword
from usermodel.jacobian import replayed_plan
from usermodel.lower import UmRecord, um_plan_header
from usermodel.words import UH_OUTN

comptime OPTIMIZE_FN_SHOOTING = 34

comptime _WHERE = "mojolearn.integrate.multiple_shooting"
comptime _ADDRESSES = 18
comptime _INTS = 86
comptime _A_LOWER = 7
comptime _A_UPPER = 8
comptime _I_Y0_DTYPE = 64
comptime _I_Y_DTYPE = 65
comptime _I_ARGS_DTYPE = 66
comptime _I_SIGMA_DTYPE = 67
comptime _I_STATES_DTYPE = 68
comptime _I_TIMES = 16        # the length of t, whose slot holds one extent: the three behind it are the next words
comptime _I_WORD = 17         # lane S10e: dtype (the schema's spellings: 0 None, 1 'float32', 2 'float64')
comptime _I_LOWER_DTYPE = 18
comptime _I_UPPER_DTYPE = 19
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
comptime _I_JAC = 83
comptime _I_OBSERVE = 84
comptime _A_RHS = 9
comptime _A_HELD = 10
comptime _I_GRAD = 7
comptime _I_RHS = 69
comptime _I_RHS_DTYPE = 70
comptime _I_HELD = 71
comptime _I_HELD_DTYPE = 85
comptime _F_WEIGHT = 5
comptime _F_GAP = 6
comptime _LM = 1
comptime _DOGBOX = 2
comptime _LSMR = 1
#: the segments where the call names none
comptime _SEGMENTS = 8
#: the multiplier steps of a constrained fit, and its largest weight
comptime _MOST_STEPS = 30
comptime _MOST_WEIGHT = 100000000


struct _Data(Movable):
    """The times of a call's observations cut into segments, on the host: the same for every trajectory."""

    var n: Int
    var m: Int
    var q: Int                   # the numbers observed at a time
    var B: Int                   # the trajectories
    var many: Bool               # y0 has an axis of them, and so have the answers
    var K: Int                   # the segments of one
    var bounds: List[Float64]    # b_0 .. b_K
    var of_time: List[Int]       # the segment of each time, and its place among the segment's times
    var place: List[Int]
    var counts: List[Int]        # the times each segment answers
    var most: Int
    var first: List[Int]         # the first time of the data in each segment, and m
    var cut: List[Int]           # how many times of the data lie at or before each segment's start

    def __init__(out self, n: Int, m: Int):
        self.n = n
        self.m = m
        self.q = n
        self.B = 1
        self.many = False
        self.K = 1
        self.bounds = List[Float64]()
        self.of_time = List[Int]()
        self.place = List[Int]()
        self.counts = List[Int]()
        self.most = 0
        self.first = List[Int]()
        self.cut = List[Int]()

    def shaped(self, rows: Int, cols: Int) -> List[Int]:
        """A table a trajectory, with their axis where y0 has it."""
        var dims: List[Int] = [rows, cols]
        if self.many:
            dims.insert(0, self.B)
        return dims^


def _cut[W: DType](a: F5IntPtr, q: F5IntPtr, n: Int, where: String) raises -> _Data:
    """The times read, and the segments they fall in: a time on a boundary belongs to the segment that starts there."""
    var m = q[unsafe_offset=_I_TIMES]
    if m < 2:
        raise Error("ValueError: " + where + ": t holds the times of the observations, (m,), two at least; got " + String(m))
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
        if not ugt(oword[W](d.bounds[k + 1] - d.bounds[k]), oint[W](0)):
            raise Error("ValueError: " + where + ": a segment is too short for " + ("float64" if W == DType.uint64 else "float32") + " times")
        d.counts.append(0)
    var k = 0
    for j in range(m):  # admission: the times' segments
        while k + 1 < d.K and t[unsafe_offset=j] >= d.bounds[k + 1]:
            k += 1
        d.of_time.append(k)
        d.place.append(d.counts[k])
        d.counts[k] += 1
    var at = 0
    for s in range(d.K):  # admission: where each segment's times begin
        d.first.append(at)
        d.cut.append(at + (1 if at < m and t[unsafe_offset=at] == d.bounds[s] else 0))
        at += d.counts[s]
    d.first.append(at)
    for s in range(d.K - 1):  # admission: each segment answers its end too; the last one's is the last time
        d.counts[s] += 1
    for s in range(d.K):  # admission: the longest
        d.most = max(d.most, d.counts[s])
    return d^


def _clocks[W: DType](a: F5IntPtr, d: _Data) -> List[Scalar[W]]:
    """A row a segment of a trajectory (shooting_cells.mojo SC_HEAD): its start, its length, LSODA's scale of the first step and how far its first time may lie
    (optimize/lsoda_table.mojo `lsoda_words`: of an integration to the segment's end), and its times since its start; a place no time
    fills is never reached."""
    var wide = SC_HEAD + d.most
    var rows = List[Scalar[W]](length=d.K * wide, fill=upos_inf[W]())
    for k in range(d.K):  # admission: the segments
        var far = d.bounds[k + 1] - d.bounds[k]
        rows[k * wide] = oword[W](d.bounds[k])
        rows[k * wide + 1] = oword[W](far)
        rows[k * wide + 2] = oword[W](max(abs(d.bounds[k]), abs(d.bounds[k] + far)))
        rows[k * wide + 3] = oword[W](far)
        if k < d.K - 1:
            rows[k * wide + SC_HEAD + d.counts[k] - 1] = rows[k * wide + 1]
    for j in range(d.m):  # admission: the times
        var k = d.of_time[j]
        rows[k * wide + SC_HEAD + d.place[j]] = oword[W](f5_floats(a[unsafe_offset=1])[unsafe_offset=j] - d.bounds[k])
    return rows^


def _described[W: DType, //](d: _Data, numbers: Int, skip: Int, wide: Int, size: Int, plan: StepperPlan[W], method: Int,
                            observe: List[Scalar[W]]) -> List[Int32]:
    """The description the cells read (shooting_cells.mojo SH_*); `observe`: the plan of what is observed with its slopes, or none."""
    var h = List[Int32](length=SH_WORDS, fill=Int32(0))
    h[SH_N] = Int32(d.n)
    h[SH_P] = Int32(numbers)
    h[SH_K] = Int32(d.B * d.K)
    h[SH_B] = Int32(d.B)
    h[SH_S] = Int32(d.K)
    h[SH_Q] = Int32(d.q)
    h[SH_SEEN] = Int32(um_plan_header(observe, UH_OUTN) if len(observe) > 0 else 0)
    h[SH_M] = Int32(d.m)
    h[SH_SKIP] = Int32(skip)
    h[SH_TIMES] = Int32(d.most)
    h[SH_WIDE] = Int32(wide)
    h[SH_X] = Int32(size)
    h[SH_ARGS] = Int32(plan.p[IV_ARGS])
    h[SH_STRIDE] = Int32(len(plan.c))
    if method == IVP_METHOD_LSODA:  # (behind the tolerances of its `wide` values: words.mojo LT_*)
        h[SH_CLOCK] = Int32(plan.p[IV_PB] + 2 * wide + LT_OPTIONS + LO_SCALE)
    for j in range(d.m):  # admission: the times
        h.append(Int32(d.of_time[j]))
    for j in range(d.m):  # admission: the times
        h.append(Int32(d.place[j]))
    for k in range(d.K):  # admission: the segments
        h.append(Int32(d.counts[k] - 1))
    for k in range(d.K + 1):  # admission: the segments
        h.append(Int32(d.first[k]))
    for k in range(d.K):  # admission: the segments
        h.append(Int32(d.cut[k]))
    return h^


def _segment_plan[W: DType](q: F5IntPtr, f: F5FloatPtr, record: UmRecord, wide: Int, numbers: Int, times: Int, where: String,
                           mut notices: List[String]) raises -> StepperPlan[W]:
    """One segment's integration of the program `record` of `wide` values as solve_ivp admits it; its clock and its times stand in for each
    segment's own (shooting_cells.mojo `shoot_block_cell`), and zeros for the numbers, which each evaluation lays (`shoot_start_cell`)."""
    var rounded = ProgramLiterals()
    var own_fun = GivenProgram(q[unsafe_offset=_I_FUN], record.lowered(List[Int](), rounded))
    swap(own_fun.wide, rounded)  # (the numbers as they were written: float64's plan reads them)
    var none = GivenProgram(0)
    var start = List[Scalar[W]](length=wide, fill=oint[W](0))
    var given = List[Scalar[W]](length=max(numbers, 1), fill=oint[W](0))
    var span: List[Float64] = [0.0, Float64(times)]
    var at = List[Float64](capacity=times)
    for k in range(times):  # admission: as many times as the longest segment has
        at.append(Float64(k + 1))
    var addresses = List[Int](length=_ADDRESSES, fill=0)
    addresses[0] = Int(start.unsafe_ptr())
    addresses[1] = Int(span.unsafe_ptr())
    addresses[2] = Int(at.unsafe_ptr())
    addresses[3] = Int(given.unsafe_ptr()) if numbers > 0 else 0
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
    var plan = ivp_plan_of[W](f5_ints(Int(addresses.unsafe_ptr())), f5_ints(Int(ints.unsafe_ptr())), f5_floats(Int(floats.unsafe_ptr())), where,
                           String("fun"), False, own, String(""), notices, own_fun, none, 0)
    _ = len(start)  # read through their addresses above
    _ = len(given)
    _ = len(span)
    _ = len(at)
    _ = len(addresses)
    _ = len(ints)
    _ = len(floats)
    return plan^


def _lowered[W: DType](record: UmRecord) raises -> List[Scalar[W]]:
    """A program's plan in the word W; refused in the lowering's words where it is none."""
    var rounded = ProgramLiterals()
    var plan = record.lowered(List[Int](), rounded)
    var words = List[Scalar[W]]()
    stepper_plan(words, plan, rounded)
    return words^


def _as_given(a: F5IntPtr, k: Int) -> List[Int]:
    """The request's addresses, for those of its arrays that are copied into the fit's word. `k`: how many."""
    var addresses = List[Int](capacity=k)
    for j in range(k):  # small-loop(the request's addresses)
        addresses.append(a[unsafe_offset=j])
    return addresses^


def _given[W: DType](a: F5IntPtr, q: F5IntPtr, d: _Data, weight: Scalar[W], where: String) raises -> ShootingGiven[W]:
    """The call's arrays by address, in the fit's word already, their shapes checked."""
    var given = ShootingGiven[W]()
    var shape = opt_shape(q, 2)
    var wanted = f5_shape_text(d.shaped(d.q, d.m))
    if f5_shape_text(shape) != wanted:
        raise Error("ValueError: " + where + ": y holds the observations, (n, m), a row a component of y0 and a column a time of t, " + wanted
                    + "; got shape " + f5_shape_text(shape) + "; with observe a row a number it answers, and of several trajectories their axis first")
    given.y0 = a[unsafe_offset=0]
    given.y0_there = on_device(q[unsafe_offset=_I_Y0_DTYPE])
    given.y = a[unsafe_offset=2]
    given.y_there = on_device(q[unsafe_offset=_I_Y_DTYPE])
    given.args = a[unsafe_offset=3]
    given.args_there = given.args != 0 and on_device(q[unsafe_offset=_I_ARGS_DTYPE])
    given.root = osqrt(weight)
    if a[unsafe_offset=4] != 0:
        var errors = opt_shape(q, 4)
        if len(errors) == 0:
            given.form = SE_ONE
        elif len(errors) == 1 and errors[0] == d.q:
            given.form = SE_COMPONENT
        elif f5_shape_text(errors) == wanted:
            given.form = SE_EACH
        else:
            raise Error("ValueError: " + where + ": sigma holds one error, one a component, (n,), or one an observation, (n, m); got shape "
                        + f5_shape_text(errors) + " for observations of shape " + wanted)
        given.errors = f5_count(errors)
        given.sigma = a[unsafe_offset=4]
        given.sigma_there = on_device(q[unsafe_offset=_I_SIGMA_DTYPE])
    if a[unsafe_offset=6] != 0:
        var starts = opt_shape(q, 6)
        var every = f5_shape_text(d.shaped(d.K, d.n))
        if f5_shape_text(starts) != every:
            raise Error("ValueError: " + where + ": states0 holds a start for each segment, " + every + "; got shape " + f5_shape_text(starts))
        given.states0 = a[unsafe_offset=6]
        given.states0_there = on_device(q[unsafe_offset=_I_STATES_DTYPE])
    var t = f5_floats(a[unsafe_offset=1])
    for j in range(d.m):  # admission: the times
        given.since.append(oword[W](t[unsafe_offset=j] - t[unsafe_offset=0]))
    for k in range(d.K):  # admission: the segments
        given.since.append(oword[W](d.bounds[k] - t[unsafe_offset=0]))
    return given^


def _system(a: F5IntPtr, q: F5IntPtr, size: Int, constrained: Bool, where: String) raises -> HessianAsk:
    """hess_rhs and hess_held by address, their lengths checked."""
    var ask = HessianAsk()
    if a[unsafe_offset=_A_RHS] == 0:
        if a[unsafe_offset=_A_HELD] != 0:
            raise Error("ValueError: " + where + ": hess_held names the unknowns that hess_rhs' system holds: give hess_rhs")
        return ask
    ask.tied = constrained
    if q[unsafe_offset=_I_RHS] != size:
        raise Error("ValueError: " + where + ": hess_rhs holds one number an unknown, " + String(size) + "; got " + String(q[unsafe_offset=_I_RHS]))
    ask.b = a[unsafe_offset=_A_RHS]
    ask.b_there = on_device(q[unsafe_offset=_I_RHS_DTYPE])
    if a[unsafe_offset=_A_HELD] != 0:
        if q[unsafe_offset=_I_HELD] != size:
            raise Error("ValueError: " + where + ": hess_held holds one number an unknown, " + String(size) + "; got " + String(q[unsafe_offset=_I_HELD]))
        ask.held = a[unsafe_offset=_A_HELD]
        ask.held_there = on_device(q[unsafe_offset=_I_HELD_DTYPE])
    return ask


def _told(flags: List[Int32], where: String) raises:
    """What laying the data found wrong."""
    if flags[SF_ERROR] != 0:
        raise Error("ValueError: " + where + ": the errors of sigma must be positive finite numbers")
    if flags[SF_INFINITE] != 0:
        raise Error("ValueError: " + where + ": an observation of y is infinite; NaN marks one that was not made")
    if flags[SF_SEEN] == 0:
        raise Error("ValueError: " + where + ": every observation of y is NaN")
    if flags[SF_START] != 0:
        raise Error("ValueError: " + where + ": args, y0 and states0 must be finite")


def _bound[W: DType](address: Int, count: Int, numbers: Int, none: Scalar[W], name: String, where: String) raises -> List[Scalar[W]]:
    var side = List[Scalar[W]](length=numbers, fill=none)
    if address == 0:
        return side^
    if count != numbers:
        raise Error("ValueError: " + where + ": " + name + " holds " + String(count) + " numbers; args has " + String(numbers))
    for k in range(numbers):  # admission: the bounds
        side[k] = stepper_words[W](address)[unsafe_offset=k]
    return side^


struct _Ask[W: DType](Movable):
    """What every solve of a fit is asked with."""

    var size: Int     # the unknowns
    var total: Int    # the residuals
    var lm: Bool
    var dogbox: Bool
    var lsmr: Bool
    var bounded: Bool
    var bounds: List[Scalar[Self.W]]
    var o: LsqSettings[Self.W]

    def __init__(out self, size: Int, total: Int, solver: Int, lsmr: Bool, bounded: Bool, var bounds: List[Scalar[Self.W]],
                 var o: LsqSettings[Self.W]):
        self.size = size
        self.total = total
        self.lm = solver == _LM
        self.dogbox = solver == _DOGBOX
        self.lsmr = lsmr
        self.bounded = bounded
        self.bounds = bounds^
        self.o = o^


struct _Found[W: DType](Movable):
    """What the solves of a fit leave, and the RESULT's fields as they are made: the device's words (`made`) of a call that was lent an array,
    the host's else."""

    var status: Int
    var nfev: Int
    var njev: Int
    var optimality: Scalar[Self.W]
    var fields: List[ResultArray]
    var made: LentAnswers
    var jac: Bool          # asked for
    var constrained: Bool
    var cuts: List[Float64]
    var state_dims: List[Int]  # the shapes of the answers that are a table a trajectory
    var y_dims: List[Int]
    var gap_dims: List[Int]
    var hess: Bool         # asked for, and the gradient, and a system with hess
    var grad: Bool
    var system: HessianAsk

    def __init__(out self, there: Bool, jac: Bool, constrained: Bool, d: _Data, hess: Bool, grad: Bool, system: HessianAsk):
        self.hess = hess
        self.grad = grad
        self.system = system
        self.status = 0
        self.nfev = 0
        self.njev = 0
        self.optimality = oint[Self.W](0)
        self.fields = List[ResultArray]()
        self.made = LentAnswers(there)
        self.jac = jac
        self.constrained = constrained
        self.cuts = d.bounds.copy()
        self.state_dims = d.shaped(d.K, d.n)
        self.y_dims = d.shaped(d.q, d.m)
        self.gap_dims = d.shaped(d.K - 1, d.n)

    def place(mut self, name: String, shape: List[Int]) raises -> Int:
        """A field of the RESULT in the fit's word: where its words are (an answer of no number is a host field)."""
        var count = f5_count(shape)
        if self.made.there and count > 0:
            return self.made.make(name.copy(), stepper_dtype[Self.W](), shape, stepper_bytes[Self.W]() * count, len(self.fields))
        var field = f5_field(name.copy(), stepper_dtype[Self.W](), shape, False)
        var address = f5_addr(field)
        self.fields.append(field^)
        return address


def _strip_at[W: DType, //](drive: LsqDrive[W], word: Int) raises -> Int:
    """The address of a word of the solve's strip on this library's column."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return Int(drive.words.host_at(word))
    else:
        var strip = drive.words.held[0].copy()
        var address = Int(strip.unsafe_ptr()) + stepper_bytes[W]() * word
        _ = strip^  # (the solve holds it)
        return address


def _answers[W: DType, //](model: ArcPointer[ShootingModel[W]], curve: List[ArcPointer[ShootingModel[W]]], mut drive: LsqDrive[W],
                          mut found: _Found[W]) raises:
    """The RESULT's numbers at the solve's end, each made where the library computes; one wait for all of them, the strip's head with it."""
    var n = Int(model[].h[SH_N])
    var every = Int(model[].h[SH_K])  # the segments of all the trajectories
    var K = Int(model[].h[SH_S])
    var numbers = Int(model[].h[SH_P])
    var size = Int(model[].h[SH_X])
    var total = model[].data + model[].gaps
    var there = found.made.there
    var x_at = _strip_at(drive, dv_at(size, DV_X))
    model[].answers_at(x_at)
    var one: List[Int] = [numbers]
    if numbers > 0:  # (a fit without args answers none)
        model[].put[SA_ARGS](x_at, found.place("args", one), numbers, there)
    var seen = model[].data
    var gaps = model[].gaps
    var shape = found.state_dims.copy()
    model[].put[SA_STATES](x_at, found.place("states", shape), every * n, there)
    shape = found.y_dims.copy()
    model[].put[SA_Y](x_at, found.place("y", shape), seen, there)
    shape = found.gap_dims.copy()
    model[].put[SA_GAPS](x_at, found.place("gaps", shape), gaps, there)
    var cuts = f5_field("segment_times", MEMBER_F64, List[Int](length=1, fill=K + 1), False)
    f5_fill(cuts, found.cuts)
    found.fields.append(cuts^)
    var cost = found.place("cost", List[Int]())
    one = [total]
    model[].put[SA_FUN](x_at, found.place("fun", one), total, there)
    if found.jac:
        var square: List[Int] = [total, size]
        model[].put[SA_JAC](x_at, found.place("jac", square), total * size, there)
    var optimality = found.place("optimality", List[Int]())
    if found.constrained:
        model[].put[SA_MULTIPLIERS](x_at, found.place("multipliers", shape), gaps, there)
    for c in range(len(curve)):  # small-loop(one or none)
        var start = model[].first_state_at()
        curve[c][].start_from(start)
    if found.hess:
        var c = 0
        var square: List[Int] = [size, size]
        var address = found.place("hess", square)
        var values = model[].values_at()
        var y = model[].side(False)
        var w = model[].side(True)
        var multipliers = model[].multipliers_at()
        curve[c][].hessian(x_at, values, y, w, multipliers, gaps, found.constrained, address, there)
    var line: List[Int] = [size]
    if found.grad:
        model[].put[SA_GRAD](x_at, found.place("grad", line), size, there)
        model[].put[SA_LENGTHS](x_at, found.place("jac_norms", line), size, there)
    var solves = List[HessianSolve[W]]()  # (one or none, held to the wait below)
    if found.system.b != 0:
        solves.append(HessianSolve[W](model, curve[0], x_at, found.system))
        var solution = solves[0].words_of(0)
        var pushed = solves[0].words_of(1)
        model[].put[SA_ARGS](solution, found.place("hess_solution", line), size, there)
        model[].put[SA_ARGS](pushed, found.place("hess_product", line), size, there)
        var rows: List[Int] = [total]
        model[].put[SA_ALONG](solution, found.place("jac_product", rows), total, there)
    if there:
        drive.leave(DH_COST, 1, cost)
        if found.constrained:  # (the last solve's: this strip has made no step)
            var kept = model[].warm_at()
            model[].put[SA_KEPT](kept, optimality, 1, True)
        else:
            drive.leave(DH_OPTIMALITY, 1, optimality)
    drive.look()  # the one wait
    if len(solves) > 0 and solves[0].misheld():
        raise Error("ValueError: " + String(_WHERE) + ": hess_held: with continuity='constraint' only args and a trajectory's first state can be held; the gaps "
                    + "decide the other starts")
    if len(solves) > 0 and solves[0].bad():
        raise Error("ValueError: " + String(_WHERE) + ": the second derivative is not positive definite over the unknowns that are not held"
                    + (" and the moves that keep the gaps closed" if found.constrained else "") + ", or the "
                    + "integration there is not finite: hess_rhs is answered at a least cost that determines each of them")
    if not there:
        stepper_words[W](cost)[unsafe_offset=0] = drive.h(DH_COST).w
        stepper_words[W](optimality)[unsafe_offset=0] = found.optimality if found.constrained else drive.h(DH_OPTIMALITY).w


def _solved[W: DType, //](model: ArcPointer[ShootingModel[W]], ask: _Ask[W], first: Bool, solves: Bool, answers: Bool,
                         curve: List[ArcPointer[ShootingModel[W]]], mut found: _Found[W]) raises:
    """One least-squares problem of the fit, with the data's side as the model holds it, from the unknowns the model put by: the first guess
    (`first`: inside its bounds, or refused), or where the last solve ended. `solves`: its solve; else the answer alone is made there.
    `answers`: the RESULT's numbers are made; else the solve's unknowns are put by for the next. `curve`: the model of second derivatives (one
    or none)."""
    var size = ask.size
    var total = ask.total
    var start = List[Scalar[W]]()
    var x_there = 0
    var y = List[Scalar[W]]()
    var w = List[Scalar[W]](length=1, fill=oint[W](1))
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        y = model[].side_host(False)
        w = model[].side_host(True)
        start = model[].warm_host()
    else:
        x_there = model[].warm_at()
    var form = LsqForm(replayed_plan(size, total), True)
    var header = List[Scalar[W]]()
    stepper_plan(header, form.take(), ProgramLiterals())
    var problem = LsqProblem[W](form, header^, y^, w^, WEIGHT_ROWS, ask.lsmr, List[Scalar[W]]())
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var data = model[].side(False)
        var factors = model[].side(True)
        problem.lend(0, 0, data)
        problem.lend_weights(factors)
    var inner = lsmr_defaults[W](ask.lsmr)
    var scale = List[Scalar[W]](length=size, fill=oint[W](1))
    try:
        problem.replays(LsqReplay[W](model))
        problem.open(ask.o.loss, ask.o.f_scale)
        var drive = LsqDrive[W](size, total, ask.o, start, x_there, scale, ask.bounds, ask.bounded, ask.lm, oint[W](100), inner, ask.dogbox)
        if first and ask.bounded:
            drive.stage[ST_START](problem, 0 if ask.dogbox else OPT_INSIDE)
        if not solves:
            problem.cost_queue(drive.words, dv_at(size, DV_X))
            drive.stage[ST_BEGIN](problem)
            drive.look()
        elif ask.lm:
            lsq_lm(problem, drive, ask.o)
        elif ask.dogbox:
            lsq_dogbox(problem, drive, ask.o, inner)
        else:
            lsq_trf(problem, drive, ask.o, inner, ask.bounded)
        if drive.code(DH_OUTSIDE) != 0:
            raise Error("ValueError: " + String(_WHERE) + ": args lies outside its bounds")
        if drive.bad():
            raise Error("ValueError: " + String(_WHERE) + ": the integration from the first guess does not reach the end of every segment, or is not "
                        + "finite: take more segments, or start nearer (args, states0)")
        if answers:
            _answers(model, curve, drive, found)
        else:
            var x_at = _strip_at(drive, dv_at(size, DV_X))
            var optimality_at = _strip_at(drive, DH_OPTIMALITY)
            model[].keep(x_at, optimality_at)
            drive.look()  # (lm's END stage is queued and not read)
        if solves:
            found.status = drive.code(DH_STATUS)
            found.nfev += drive.code(DH_NFEV)
            found.njev += drive.code(DH_NJEV)
            found.optimality = drive.h(DH_OPTIMALITY).w
        drive.close()
    finally:
        problem.close()
    _ = len(start)
    _ = len(scale)


def _constrained[W: DType, //](model: ArcPointer[ShootingModel[W]], mut ask: _Ask[W], weight: Scalar[W], tol: Scalar[W],
                              curve: List[ArcPointer[ShootingModel[W]]], mut found: _Found[W]) raises -> Bool:
    """The fit with the gaps at 0 (module note CONTINUITY). Whether they came below the tolerance."""
    var mu = weight
    var last = upos_inf[W]()
    var closed = False
    var limit = ask.o.max_nfev
    for step in range(_MOST_STEPS):  # driver-loop: over the multiplier steps, each solve from the one before
        ask.o.max_nfev = limit - found.nfev
        _solved(model, ask, step == 0, True, False, curve, found)
        var size = oint[W](1)
        var warm = model[].warm_at()
        var gap = model[].gap(warm, size)
        closed = ule(gap, om(tol, size))
        var after = mu
        if not closed and ugt(gap, om(oword[W](0.25), last)):
            after = wmin(om(mu, oint[W](10)), oint[W](_MOST_WEIGHT))
        model[].shift(mu, oq(oint[W](1), after), osqrt(after))
        if closed or found.nfev >= limit:
            break
        last = gap
        mu = after
    model[].plain()
    ask.o.max_nfev = limit
    _solved(model, ask, False, False, True, curve, found)
    return closed


def shooting_run(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, result: Int) raises:
    """`integrate.multiple_shooting` (module note)."""
    if q[unsafe_offset=_I_WORD] == STEPPER_FLOAT64:  # lane S10e: which word, one test a call
        _in_word[DType.uint64](a, q, f, table, result)
    else:
        _in_word[DType.float32](a, q, f, table, result)


def _in_word[W: DType](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, result: Int) raises:
    """The fit in the word W: each array of the call in that width where it lies (itself where it came in it: optimize/ivp_lent.mojo `StepperGiven`)."""
    var addresses = _as_given(a, _ADDRESSES)
    var held = List[StepperGiven[W]]()
    var slots: List[Int] = [0, 2, 3, 4, 6]  # y0, y, args, sigma, states0: their dtype words are the ints from _I_Y0_DTYPE on
    for k in range(len(slots)):  # small-loop(the call's arrays)
        var slot = slots[k]
        held.append(StepperGiven[W](a[unsafe_offset=slot], f5_count(opt_shape(q, slot)) if a[unsafe_offset=slot] != 0 else 0,
                                    q[unsafe_offset=_I_Y0_DTYPE + k]))
        addresses[slot] = held[k].address
    var lines: List[Int] = [_A_LOWER, _I_LOWER, _I_LOWER_DTYPE, _A_UPPER, _I_UPPER, _I_UPPER_DTYPE, _A_RHS, _I_RHS, _I_RHS_DTYPE, _A_HELD, _I_HELD,
                            _I_HELD_DTYPE]  # the arrays of one axis: the address, the length and the dtype word of each
    for k in range(len(lines) // 3):  # small-loop(as above)
        var slot = lines[3 * k]
        held.append(StepperGiven[W](a[unsafe_offset=slot], q[unsafe_offset=lines[3 * k + 1]] if a[unsafe_offset=slot] != 0 else 0,
                                    q[unsafe_offset=lines[3 * k + 2]]))
        addresses[slot] = held[len(slots) + k].address
    _run[W](f5_ints(Int(addresses.unsafe_ptr())), q, f, table, result)
    _ = len(addresses)  # (read through their addresses by the fit)
    _ = held^


def _run[W: DType](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, result: Int) raises:
    """`_in_word`'s fit: every number at an address of `a` but the times is a word W."""
    var where = String(_WHERE)
    if a[unsafe_offset=0] == 0 or a[unsafe_offset=1] == 0 or a[unsafe_offset=2] == 0:
        raise Error("TypeError: " + where + ": t, y and y0 are required")
    if q[unsafe_offset=_I_FUN] == 0:
        raise Error("TypeError: " + where + ": no function: give fun, a mojolearn.optimize.UserObjective over a saved mojolearn.ops program of t "
                    + "and y that answers dy/dt")
    var y_shape = opt_shape(q, 0)
    if len(y_shape) < 1 or len(y_shape) > 2 or f5_count(y_shape) < 1:
        raise Error("ValueError: " + where + ": y0 is one initial state, (n,), or one a trajectory, (B, n); got shape " + f5_shape_text(y_shape))
    var n = y_shape[len(y_shape) - 1]
    var numbers = f5_count(opt_shape(q, 3)) if a[unsafe_offset=3] != 0 else 0
    var weight = oword[W](f[unsafe_offset=_F_WEIGHT])
    if not ugt(weight, oint[W](0)) or not ult(weight, upos_inf[W]()):
        raise Error("ValueError: " + where + ": continuity_weight must be a positive finite number")
    var tol = oword[W](f[unsafe_offset=_F_GAP])
    if not ugt(tol, oint[W](0)) or not ult(tol, upos_inf[W]()):
        raise Error("ValueError: " + where + ": constraint_tol must be a positive finite number")
    var d = _cut[W](a, q, n, where)
    d.many = len(y_shape) == 2
    d.B = y_shape[0] if d.many else 1
    var observed = List[UmRecord]()  # what is observed with its slopes, one or none
    if q[unsafe_offset=_I_OBSERVE] != 0:
        var own = opt_objective_record(q[unsafe_offset=_I_OBSERVE], where,
                                       String("observe must be a mojolearn.optimize.UserObjective over a saved mojolearn.ops program"))
        d.q = um_plan_header(_lowered[W](own), UH_OUTN)
        observed.append(sensitivity_record(own, n, numbers, True, numbers > 0, where, False, d.q))
    var given = _given(a, q, d, weight, where)
    var skip = 0 if q[unsafe_offset=_I_FIT_Y0] != 0 else 1
    var size = numbers + d.B * (d.K - skip) * n
    if size == 0:
        raise Error("ValueError: " + where + ": nothing to fit: there is no args, and with fit_y0 False and one segment every state is given")
    var system = _system(a, q, size, q[unsafe_offset=_I_CONTINUITY] != 0 and d.K > 1, where)
    # the bounds of args, and the solver's settings
    var far = upos_inf[W]()
    var bounds = _bound(a[unsafe_offset=_A_LOWER], q[unsafe_offset=_I_LOWER], numbers, uneg(far), String("args_lower"), where)
    bounds.extend(List[Scalar[W]](length=size - numbers, fill=uneg(far)))
    bounds.extend(_bound(a[unsafe_offset=_A_UPPER], q[unsafe_offset=_I_UPPER], numbers, far, String("args_upper"), where))
    bounds.extend(List[Scalar[W]](length=size - numbers, fill=far))
    var bounded = False
    for k in range(numbers):  # admission: the bounds
        if not ult(bounds[k], bounds[size + k]):
            raise Error("ValueError: Each lower bound must be strictly less than each upper bound.")
        bounded = bounded or ugt(bounds[k], uneg(far)) or ult(bounds[size + k], far)
    var total = d.B * (d.q * d.m + (d.K - 1) * n)
    var solver = q[unsafe_offset=_I_SOLVER]
    if solver == _LM and bounded:
        raise Error("ValueError: " + where + ": solver 'lm' takes no bounds; use 'trf' or 'dogbox'")
    if solver == _LM and total < size:
        raise Error("ValueError: " + where + ": solver 'lm' needs as many residuals as unknowns; there are " + String(total) + " and " + String(size))
    # (THE SOLVE'S ROWS: a matrix too large for one launch's workspace is not made where the call leaves the choice)
    var by_blocks = chain_pays(ChainShape(n, numbers, d.B, d.K), size, d.q * d.most + n)
    var lsmr = solver != _LM and (q[unsafe_offset=_I_TR_SOLVER] == _LSMR
                                  or (q[unsafe_offset=_I_TR_SOLVER] == 0 and not by_blocks and total * (size + 1) > OPT_WS_WORDS))
    var limit = q[unsafe_offset=_I_MAX_NFEV]
    if limit < 0:
        limit = min(100 * size, 16777216)
    if limit < 1 or limit > 16777216:
        raise Error("ValueError: " + where + ": max_nfev must be None or in [1, 16777216]")
    var o = LsqSettings[W](_tolerance[W](True, f[unsafe_offset=2]), _tolerance[W](True, f[unsafe_offset=3]), _tolerance[W](True, f[unsafe_offset=4]),
                           LOSS_LINEAR, oint[W](1), True, limit)
    if is_zero(o.ftol) and is_zero(o.xtol) and is_zero(o.gtol):
        raise Error("ValueError: At least one of the tolerances must be higher than machine epsilon (2.22e-16).")
    # the equation of a solution and its derivatives, and the segments
    var notices = List[String]()
    var record = opt_objective_record(q[unsafe_offset=_I_FUN], where,
                                      String("fun must be a mojolearn.optimize.UserObjective over a saved mojolearn.ops program"))
    var method = q[unsafe_offset=_I_METHOD]
    var joined = sensitivity_record(record, n, numbers, True, numbers > 0, where)
    var wide = n * (1 + n + numbers)
    var clocks = _clocks[W](a, d)
    var plan = _segment_plan[W](q, f, joined, wide, numbers, d.most, where, notices)
    var seen = _lowered[W](observed[0]) if len(observed) > 0 else List[Scalar[W]]()
    var model = ArcPointer(ShootingModel[W](table, _described(d, numbers, skip, wide, size, plan, method, seen), plan.p, plan.c, plan.words, plan.ints,
                                         clocks, lsmr or by_blocks, True, seen))
    _told(model[].lay(given), where)
    var curve = List[ArcPointer[ShootingModel[W]]]()
    if q[unsafe_offset=_I_HESSIAN] != 0 or system.b != 0:
        var wider = wide * (1 + wide + numbers)
        if wider > SENSITIVITY_MOST:
            raise Error("ValueError: " + where + ": hessian=True and hess_rhs integrate the second derivatives beside the states, " + String(wider) + " values for "
                        + String(n) + " states and " + String(numbers) + " numbers; the limit is " + String(SENSITIVITY_MOST))
        var twice = sensitivity_record(joined, wide, numbers, True, numbers > 0, where)
        var unsaid = List[String]()
        var second = _segment_plan[W](q, f, twice, wider, numbers, d.most, where, unsaid)
        var bends = List[Scalar[W]]()  # what is observed with its slopes and theirs: the same record, of the wider state
        if len(observed) > 0:
            bends = _lowered[W](sensitivity_record(observed[0], wide, numbers, True, numbers > 0, where, False, um_plan_header(seen, UH_OUTN)))
        curve.append(ArcPointer(ShootingModel[W](table, _described(d, numbers, skip, wider, size, second, method, bends), second.p, second.c,
                                              second.words, second.ints, clocks, False, False, bends)))
    var ask = _Ask[W](size, total, solver, lsmr, bounded, bounds^, o^)
    var constrained = q[unsafe_offset=_I_CONTINUITY] != 0 and d.K > 1
    var found = _Found[W](given.any_there() or system.b_there or system.held_there, q[unsafe_offset=_I_JAC] != 0, constrained, d,
                       q[unsafe_offset=_I_HESSIAN] != 0, q[unsafe_offset=_I_GRAD] != 0, system)
    var closed = True
    if constrained:
        closed = _constrained(model, ask, weight, tol, curve, found)
    else:
        _solved(model, ask, True, True, True, curve, found)
    for k in range(len(curve)):  # small-loop(one or none)
        curve[k][].close()
    model[].close()
    _mint(found, closed, notices, result)


def _mint[W: DType, //](mut found: _Found[W], closed: Bool, mut notices: List[String], result: Int) raises:
    """The RESULT: the numbers' fields, then the counts and the words."""
    var status = found.status if closed else 0
    found.fields.append(opt_put_int("nfev", found.nfev))
    found.fields.append(opt_put_int("njev", found.njev))
    found.fields.append(opt_put_int("status", status))
    var texts = List[String]()
    if closed:
        texts.append(_message(status))
    else:
        texts.append("The segments do not join: the largest gap is above constraint_tol.")
        notices.append(String(_WHERE) + ": " + texts[0] + " Raise max_nfev or constraint_tol.")
    found.fields.append(f5_text_field("message", texts, 0))
    found.fields.append(opt_put_flag("success", status > 0))
    found.made.give_into(found.fields)  # (published and waited for; nothing for a host call)
    if len(notices) > 0:
        result_notices_append(found.fields, notices, List[Int](length=len(notices), fill=MEMBER_NOTICE_CATEGORY_USER))
    var fields = List[ResultArray]()
    swap(fields, found.fields)
    f5_mint(fields^, result)
