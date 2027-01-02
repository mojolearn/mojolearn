# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""One initial value problem dy/dt = f(t, y, *args), y(t0) = y0 (lane w741: scipy.integrate.solve_ivp), f a saved
program. The steps are the ODE bodies' own (pkpd/ode_bodies.mojo: RK45 and BDF as the pharmacometric models run them,
the explicit pairs RK23 and DOP853, and Radau) and LSODA's (optimize/lsoda_body.mojo, whose faces `ivs_*` choose among
the six), over `ProgramField`; the root of an event is optimize/root_body.mojo's
Brent on the step's interpolant; what is here is scipy/integrate/_ivp/ivp.py `solve_ivp`'s loop over the steps, in its
order. The device kernel (optimize/device_ivp.mojo, one thread a state) and the host column
(optimize/host/host_ivp.mojo) both call `stepper_problem`, so every column takes the same steps. The equations are its
compile-time parameter (`IvpStepper`): solve_ivp's own `ProgramStepper`, or a differential-algebraic system's.

TIME is kept as the time since t0 along the integration (0 .. |tf - t0|), as the ODE bodies keep it: a step near t0
then resolves far below t0's own spacing. The program is given t0 +- that time; toward smaller times its value and its
Jacobian change sign, which is scipy's step with a negative h, word for word.

LAUNCHES. A launch takes at most IV_STEPS steps of each state and leaves the solver in the state's own workspace and
ints, so a long integration is several launches and where they are cut changes no word. A state whose record is full
stops there (IVP_FULL) until the caller has taken the record.

THE WORD is the stepper's own, `S.W` (lane S10): float32, on the seams of the ODE bodies, the program evaluator and the root
finder, or a binary64 in 64 bits, on the same functions over that word (pkpd/width_steps.mojo): `WideStepper`, every
method with dtype='float64', the same on every column, Apple's GPU included. A word is compared through
core/width_words.mojo, never as it lies. No allocation, no module state."""
from optimize.asked_step_cells import (  # lane w1253: read by the instances with ASKS alone
    SA_BEGUN, SR_LEN, STEP_ASK_EVENTS, STEP_ASK_FUN, STEP_ASK_JAC, STEP_ASK_SLOPES, step_ask, step_asked, step_copy, step_copy_ints,
    step_point, step_report, step_run_begins, step_saved_at, step_taken,
)
from optimize.dense_steps import ds_keep
from optimize.lsoda_body import (
    _LS_H, _start as lsoda_start, ivs_eval, ivs_implicit, ivs_layout, ivs_pivots, ivs_start, ivs_step, ivs_words, lsoda_answered,
)
from optimize.grouped_jacobian import grouped_columns
from optimize.root_body import root_brent, RR_X, RR_LEN
from optimize.scalar_body import OptScalarFn
from core.width_words import ueq, ugt, ule, ult
from optimize.stepper_field import stepper_args, stepper_crossed, stepper_int, stepper_load, stepper_value
from optimize.words import (
    IV_N, IV_NT, IV_NE, IV_PB, IV_FUN, IV_EVENTS, IV_ARGS, IV_TIMES, IV_SIGNS, IV_LIMITS, IV_NARGS, IV_FUN_SLOTS,
    IV_EVENT_SLOTS, IV_RECORD, IV_STEPS, IV_ROOM, IC_T0, IC_DIR, IC_SPAN, IC_RTOL, IC_MAX_STEP, IC_FIRST_STEP,
    IN_STATE, IN_FAIL, IN_STEPS, IN_HITS, IN_TIMES, IN_NFEV, IN_NJEV, IN_NLU, IN_ORDER, IN_EQUAL, IN_LU, IN_LEN,
    IVP_RUNNING, IVP_FINISHED, IVP_EVENT, IVP_FAILED, IVP_FULL, IV_JAC_FORM, IV_JAC, IV_JAC_SLOTS,
    IVJ_EXACT, IVJ_PROGRAM, IVJ_CONSTANT, IVJ_COLUMNS, IVJ_GROUPS, IV_NOTES, IVP_METHOD_LSODA, LT_OPTIONS, LO_LBAND, LO_UBAND,
    IV_DENSE, IV_JAC_ARGS, IV_JAC_NARGS, IV_PAST, IVP_METHOD_VODE, IV_STOP_ROW, IV_ASKS, IV_ASK_HEAD, IV_ASK_LAST,
    IV_ASK_POINT, IV_ASK_ROOM, IV_ASK_ROWS, IV_COUNT,
)
from pkpd.bodies import FPtr, IPtr, pk_m
from pkpd.codes import PK_METHOD_BDF, PK_METHOD_RADAU
from pkpd.ode_bodies import (
    OdeField, OdeState, PkOde, PK_ODE_OK, _radau_begin, _rhs, _select_initial_step, bdf_begin, ode_error_order, ode_prepare,
)
from pkpd.width_steps import WPtr, ocount, ofma, oint, om, omin, onum, os
from usermodel.arith import int_word, word_int
from usermodel.eval import um_forward, um_header, um_jacobian_column, um_ref
from usermodel.words import UH_OUT

#: scipy's brentq call of `solve_event_equation`: xtol 4 EPS of float64 (the relative tolerance is the root finder's
#: smallest, 4 spacings of a float32), and brentq's own maxiter
comptime _EVENT_XTOL = 8.881784197001252e-16
comptime _EVENT_MAXITER = 100
#: the end a step is held to where it is held to none (IV_PAST)
comptime _FAR = 1e30

# ---- the head of a state's workspace: the solver's scalars between launches
comptime _FS_T = 0
comptime _FS_T_OLD = 1
comptime _FS_H = 2
comptime _FS_H_PREV = 3
comptime _FS_LEN = 4


@always_inline
def ivp_time[W: DType = DType.float32](prm: WPtr[W], tl: Scalar[W]) -> Scalar[W]:
    """The program's time at the solver's time tl."""
    return ofma(prm[unsafe_offset=IC_DIR], tl, prm[unsafe_offset=IC_T0])


@always_inline
def _program_rhs[W: DType](prm: WPtr[W], spec: IPtr, n: Int, ws: WPtr[W], x_at: Int, r_at: Int, f_at: Int, t: Scalar[W]):
    """dy/dt at (t, ws[x_at ..]) by the point evaluator, turned with the integration's direction, into ws[f_at ..]."""
    var plan = prm.unsafe_offset(Int(spec[unsafe_offset=IV_FUN]))
    var scr = ws.unsafe_offset(r_at)
    var y = stepper_value[W](plan, scr, n, ivp_time[W](prm, t), ws.unsafe_offset(x_at))
    var along = prm[unsafe_offset=IC_DIR]
    for i in range(n):
        ws[unsafe_offset=f_at + i] = om(along, y[unsafe_offset=i])


@always_inline
def _program_events[W: DType](prm: WPtr[W], spec: IPtr, n: Int, ne: Int, ws: WPtr[W], e_at: Int, y_at: Int, t: Scalar[W], dst: Int):
    """Every event at (t, ws[y_at ..]) by the point evaluator, into ws[dst ..]."""
    var plan = prm.unsafe_offset(Int(spec[unsafe_offset=IV_EVENTS]))
    var scr = ws.unsafe_offset(e_at)
    var v = stepper_value[W](plan, scr, n, ivp_time[W](prm, t), ws.unsafe_offset(y_at))
    for e in range(ne):
        ws[unsafe_offset=dst + e] = v[unsafe_offset=e]


@always_inline
def _load[W: DType, //](prm: WPtr[W], scr: WPtr[W], n: Int, ws: WPtr[W], x_at: Int, t: Scalar[W]):
    """The program's time at the solver's t, and y, into its first two inputs (optimize/stepper_field.mojo); args stay in
    theirs from `stepper_problem`'s start on."""
    stepper_load[W](scr, n, ivp_time[W](prm, t), ws.unsafe_offset(x_at))


@always_inline
def _asked(prm: FPtr, spec: IPtr, n: Int, ws: FPtr, x_at: Int, r_at: Int, t: Float32, kind: Int) -> FPtr:
    """Lane w1253: the answer of program `kind` (optimize/asked_step_cells.mojo STEP_ASK_*) at (t, ws[x_at ..]), of a call
    whose programs call the library: the tape's words, or zeros where it has none. Kernels with ASKS alone call it."""
    var scr = ws.unsafe_offset(r_at)
    var point = step_point(scr)
    if spec[unsafe_offset=IV_ASK_LAST] != Int32(0):  # (odeint's order: a row's point is what the program takes first)
        for i in range(n):
            point[unsafe_offset=i] = ws[unsafe_offset=x_at + i]
        point[unsafe_offset=n] = ivp_time(prm, t)
    else:
        _load(prm, point, n, ws, x_at, t)
    var d = Int(spec[unsafe_offset=IV_ASK_POINT])
    for e in range(1 + n, d):  # small-loop(a differential-algebraic system's other words, which these programs do not read)
        point[unsafe_offset=e] = Float32(0)
    return step_ask(prm, scr, d, Int(spec[unsafe_offset=IV_ASK_ROOM]), kind)


@always_inline
def _stored_jacobian[ASKS: Bool, W: DType](prm: WPtr[W], pb: Int, spec: IPtr, n: Int, ws: WPtr[W], x_at: Int, r_at: Int, j_at: Int,
                                           t: Scalar[W], columns: Bool):
    """LSODA's Jacobian by the caller's program, in the forms odeint and solve_ivp give that method (lane w795):
    d f_i / d y_k at [i, k] or, where a band is given, at [i - k + upper, k] of its lower + upper + 1 rows; `columns`:
    the transpose of that. Only the band is written: optimize/lsoda_body.mojo `_matrix` makes the rest 0."""
    var given: WPtr[W]
    comptime if ASKS:
        given = rebind[WPtr[W]](_asked(rebind[FPtr](prm), spec, n, rebind[FPtr](ws), x_at, r_at, rebind[Float32](t), STEP_ASK_JAC))
    else:
        var plan = prm.unsafe_offset(Int(spec[unsafe_offset=IV_JAC]))
        var own = ws.unsafe_offset(r_at + Int(spec[unsafe_offset=IV_FUN_SLOTS]))
        _load(prm, own, n, ws, x_at, t)
        um_forward[W](plan, own)
        given = um_ref[W](plan, own, um_header[W](plan, UH_OUT))
    var along = prm[unsafe_offset=IC_DIR]
    var lower = ocount[W](prm[unsafe_offset=pb + 2 * n + LT_OPTIONS + LO_LBAND])
    var upper = ocount[W](prm[unsafe_offset=pb + 2 * n + LT_OPTIONS + LO_UBAND])
    # the entry of (i, k) stands at first + i * by_i + k * by_k
    var first = 0
    var by_i = 1 if columns else n
    var by_k = n if columns else 1
    if lower >= 0:
        first = upper if columns else upper * n
        by_k = lower + upper if columns else 1 - n
    else:
        lower = n
        upper = n
    for k in range(n):
        for i in range(max(k - upper, 0), min(k + lower + 1, n)):
            ws[unsafe_offset=j_at + k * n + i] = om(along, given[unsafe_offset=first + i * by_i + k * by_k])


struct ProgramField[LSODA: Bool, OWN: Bool, ASKS: Bool = False](OdeField):
    """f a saved program of (t, y, *args): prm the call's float block, spec its ints, ws[r_at ..] the evaluation's
    scratch (`ivp_fun_scratch`). LSODA: that method's, whose caller's Jacobian has more forms (`_stored_jacobian`).
    OWN: an explicit pair whose step-size control is the caller's (IV_CONTROL). ASKS (lane w1253): the programs call the
    library, and each evaluation reads its answer from the state's tape (optimize/asked_step_cells.mojo)."""

    comptime TIMED = True
    comptime VECTOR_TOL = True
    comptime RETRY = True
    comptime CONTROLLED = Self.OWN

    @staticmethod
    def rhs(prm: FPtr, pb: Int, spec: IPtr, n: Int, ws: FPtr, x_at: Int, r_at: Int, f_at: Int, t: Float32):
        comptime if Self.ASKS:
            var answer = _asked(prm, spec, n, ws, x_at, r_at, t, STEP_ASK_FUN)
            for i in range(n):
                ws[unsafe_offset=f_at + i] = pk_m(prm[unsafe_offset=IC_DIR], answer[unsafe_offset=i])
            return
        _program_rhs[DType.float32](prm, spec, n, ws, x_at, r_at, f_at, t)

    @staticmethod
    @always_inline
    def rhs_in[W: DType](prm: WPtr[W], pb: Int, spec: IPtr, n: Int, ws: WPtr[W], x_at: Int, r_at: Int, f_at: Int, t: Scalar[W]):
        """`rhs` over the integration's word. The programs that call the library answer in float32 alone."""
        comptime if W == DType.float32:
            Self.rhs(rebind[FPtr](prm), pb, spec, n, rebind[FPtr](ws), x_at, r_at, f_at, rebind[Float32](t))
        else:
            comptime assert not Self.ASKS, "a program that calls the library has no float64 answer"
            _program_rhs[W](prm, spec, n, ws, x_at, r_at, f_at, t)

    @staticmethod
    def jac(prm: FPtr, pb: Int, spec: IPtr, n: Int, ws: FPtr, x_at: Int, r_at: Int, j_at: Int, t: Float32):
        Self.jac_in[DType.float32](prm, pb, spec, n, ws, x_at, r_at, j_at, t)

    @staticmethod
    def jac_in[W: DType](prm: WPtr[W], pb: Int, spec: IPtr, n: Int, ws: WPtr[W], x_at: Int, r_at: Int, j_at: Int, t: Scalar[W]):
        """The caller's own where one is given (IV_JAC_FORM: its rows are f's components), else exact: one forward
        sweep of f a column (usermodel/eval.mojo `um_jacobian_column`). Over the integration's word; the programs that call the library are
        float32's alone."""
        comptime assert W == DType.float32 or not Self.ASKS, "a program that calls the library has no float64 answer"
        var along = prm[unsafe_offset=IC_DIR]
        var form = Int(spec[unsafe_offset=IV_JAC_FORM])
        if form != IVJ_EXACT:
            var rows = prm.unsafe_offset(Int(spec[unsafe_offset=IV_JAC]))
            comptime if not Self.LSODA and not Self.ASKS:
                if form == IVJ_GROUPS:  # lane w1354: f's own by a sweep a group of columns
                    var f = prm.unsafe_offset(Int(spec[unsafe_offset=IV_FUN]))
                    var values = ws.unsafe_offset(r_at)
                    _load(prm, values, n, ws, x_at, t)
                    um_forward[W](f, values)
                    var found = ws.unsafe_offset(j_at)
                    grouped_columns(f, values, values.unsafe_offset(Int(spec[unsafe_offset=IV_FUN_SLOTS])), rows, 1, n, n, found)
                    for e in range(n * n):
                        found[unsafe_offset=e] = om(along, found[unsafe_offset=e])
                    return
            comptime if Self.LSODA:
                if form != IVJ_CONSTANT:
                    _stored_jacobian[Self.ASKS, W](prm, pb, spec, n, ws, x_at, r_at, j_at, t, form == IVJ_COLUMNS)
                    return
            comptime if Self.ASKS:
                if form == IVJ_PROGRAM:
                    rows = rebind[WPtr[W]](_asked(rebind[FPtr](prm), spec, n, rebind[FPtr](ws), x_at, r_at, rebind[Float32](t), STEP_ASK_JAC))
            else:
                if form == IVJ_PROGRAM:
                    var own = ws.unsafe_offset(r_at + Int(spec[unsafe_offset=IV_FUN_SLOTS]))
                    _load(prm, own, n, ws, x_at, t)
                    um_forward[W](rows, own)
                    rows = um_ref[W](rows, own, um_header[W](rows, UH_OUT))
            for k in range(n):
                for i in range(n):
                    ws[unsafe_offset=j_at + k * n + i] = om(along, rows[unsafe_offset=i * n + k])
            return
        comptime if Self.ASKS:
            # f's own derivative by pulls: a row a component of f, 1 + n words, one a word of the point (t before y, or behind it)
            var slopes = rebind[WPtr[W]](_asked(rebind[FPtr](prm), spec, n, rebind[FPtr](ws), x_at, r_at, rebind[Float32](t),
                                                STEP_ASK_SLOPES + STEP_ASK_FUN))
            var first = 0 if spec[unsafe_offset=IV_ASK_LAST] != Int32(0) else 1
            for k in range(n):
                for i in range(n):
                    ws[unsafe_offset=j_at + k * n + i] = om(along, slopes[unsafe_offset=i * (1 + n) + first + k])
            return
        var plan = prm.unsafe_offset(Int(spec[unsafe_offset=IV_FUN]))
        var scr = ws.unsafe_offset(r_at)
        _load(prm, scr, n, ws, x_at, t)
        um_forward[W](plan, scr)
        var tan = scr.unsafe_offset(Int(spec[unsafe_offset=IV_FUN_SLOTS]))
        for k in range(n):  # the state's components: the unknowns 1 .. n (t is 0)
            um_jacobian_column[W](plan, scr, tan, 1 + k, ws.unsafe_offset(j_at + k * n))
            for i in range(n):
                ws[unsafe_offset=j_at + k * n + i] = om(along, ws[unsafe_offset=j_at + k * n + i])


@always_inline
def ivp_fun_scratch(method: Int, fun_slots: Int, jac_slots: Int) -> Int:
    """f's values, then for an implicit method the values of the Jacobian's own program, or f's tangents."""
    if not ivs_implicit(method):
        return fun_slots
    return fun_slots + (jac_slots if jac_slots > 0 else fun_slots)


@always_inline
def ivp_words(method: Int, n: Int, ne: Int, fun_slots: Int, jac_slots: Int, event_slots: Int) -> Int:
    """Float32 words of one state's workspace: the scalars, the solver, f's scratch and, with events, their scratch,
    their values before the step, after it and inside it, their roots, one state and the root finder's words."""
    var w = _FS_LEN + ivs_words(method, n) + ivp_fun_scratch(method, fun_slots, jac_slots)
    if ne > 0:
        w += event_slots + 4 * ne + n + RR_LEN
    return w


@always_inline
def ivp_ints[ASKS: Bool = False](method: Int, n: Int, ne: Int) -> Int:
    """Int32 words of one state: IN_*, an implicit method's pivots, each event's count and the events of one step. ASKS
    (lane w1253): then their copy at the last step, and the report of a run (optimize/asked_step_cells.mojo)."""
    var own = IN_LEN + ivs_pivots(method, n) + 2 * ne
    comptime if ASKS:
        return 2 * own + SR_LEN
    return own


@always_inline
def ivp_saved_words(method: Int, n: Int, ne: Int) -> Int:
    """The words of a state's workspace that a step changes and the next one reads (lane w1253): the scalars and the
    solver, and with events what stands behind their scratch."""
    return _FS_LEN + ivs_words(method, n) + (4 * ne + n + RR_LEN if ne > 0 else 0)


@always_inline
def ivp_record_words(n: Int, ne: Int, record: Bool, steps: Int, room: Int, dense: Int) -> Int:
    """Float32 words of one state's record: `steps` rows [time, y, the step's interpolant (`dense` words)], then `room` rows
    [event, time, y]."""
    return (steps * (1 + n + dense) if record else 0) + (room * (2 + n) if ne > 0 else 0)


def event_values[ASKS: Bool = False, W: DType = DType.float32](prm: WPtr[W], spec: IPtr, n: Int, ne: Int, ws: WPtr[W], e_at: Int, y_at: Int,
                                                               t: Scalar[W], dst: Int):
    """Every event at (t, ws[y_at ..]) into ws[dst ..]. ASKS (lane w1253): `e_at` is the state's one asking scratch."""
    comptime if ASKS:
        var answer = rebind[WPtr[W]](_asked(rebind[FPtr](prm), spec, n, rebind[FPtr](ws), y_at, e_at, rebind[Float32](t), STEP_ASK_EVENTS))
        for e in range(ne):
            ws[unsafe_offset=dst + e] = answer[unsafe_offset=e]
        return
    _program_events[W](prm, spec, n, ne, ws, e_at, y_at, t, dst)


struct _EventFn[S: IvpStepper](Movable, OptScalarFn):
    """Event `which` along the last step's interpolant. Its values at the step's two ends are the ones that showed the
    crossing, so the bracket's signs hold whatever the interpolant's rounding. (A struct field cannot expose AnyOrigin:
    the pointers are held untracked; the caller's words outlive every call.) It is made on the thread that runs it, once
    a step an event crosses, never captured by a launch: the kernel's arguments are pointers and counts. `o` is the
    solver's numbers and offsets (PkOde owns no memory), so its copy is those words."""

    var o: OdeState[Self.S.W]
    var ws: MutPointer[Scalar[Self.S.W], MutUntrackedOrigin]
    var prm: MutPointer[Scalar[Self.S.W], MutUntrackedOrigin]
    var spec: MutPointer[Int32, MutUntrackedOrigin]
    var e_at: Int
    var y_at: Int
    var v_at: Int
    var ne: Int
    var which: Int
    var ga: Scalar[Self.S.W]
    var gb: Scalar[Self.S.W]

    def __init__(out self, o: OdeState[Self.S.W], ws: WPtr[Self.S.W], prm: WPtr[Self.S.W], spec: IPtr, e_at: Int, y_at: Int, v_at: Int, ne: Int):
        self.o = o.copy()
        self.ws = ws.unsafe_origin_cast[MutUntrackedOrigin]()
        self.prm = prm.unsafe_origin_cast[MutUntrackedOrigin]()
        self.spec = spec.unsafe_origin_cast[MutUntrackedOrigin]()
        self.e_at = e_at
        self.y_at = y_at
        self.v_at = v_at
        self.ne = ne
        self.which = 0
        self.ga = oint[Self.S.W](0)
        self.gb = oint[Self.S.W](0)

    @always_inline
    def at(self, t: Float32) -> Float32:
        return self.at_in[DType.float32](t)

    @always_inline
    def at_in[W: DType](self, t: Scalar[W]) -> Scalar[W]:
        """W is the stepper's own word: what the root finder is called with."""
        var x = rebind[Scalar[Self.S.W]](t)
        if ueq(x, self.o.t_old):
            return rebind[Scalar[W]](self.ga)
        if ueq(x, self.o.t):
            return rebind[Scalar[W]](self.gb)
        var ws = self.ws.unsafe_origin_cast[MutAnyOrigin]()
        var prm = self.prm.unsafe_origin_cast[MutAnyOrigin]()
        var spec = self.spec.unsafe_origin_cast[MutAnyOrigin]()
        Self.S.value_at(self.o, ws, prm, Int(spec[unsafe_offset=IV_PB]), x, ws, self.y_at)
        Self.S.events(prm, spec, self.o.n, self.ne, ws, self.e_at, self.y_at, x, self.v_at)
        return rebind[Scalar[W]](ws[unsafe_offset=self.v_at + self.which])


def _until_terminal[W: DType](ws: WPtr[W], root_at: Int, iw: IPtr, hit_at: Int, count_at: Int, limits: WPtr[W], active: Int) -> Int:
    """scipy's `handle_events` when an event ends the integration: the step's events in the order of their roots (equal
    roots as they stand), up to the first that has reached its count; how many those are."""
    for a in range(1, active):  # an insertion sort of the few events of one step
        var root = ws[unsafe_offset=root_at + a]
        var event = iw[unsafe_offset=hit_at + a]
        var b = a
        while b > 0 and ugt(ws[unsafe_offset=root_at + b - 1], root):
            ws[unsafe_offset=root_at + b] = ws[unsafe_offset=root_at + b - 1]
            iw[unsafe_offset=hit_at + b] = iw[unsafe_offset=hit_at + b - 1]
            b -= 1
        ws[unsafe_offset=root_at + b] = root
        iw[unsafe_offset=hit_at + b] = event
    for a in range(active):
        var e = Int(iw[unsafe_offset=hit_at + a])
        var limit = word_int(limits[unsafe_offset=e])
        if limit > 0 and Int(iw[unsafe_offset=count_at + e]) >= limit:
            return a + 1
    return active


@always_inline
def _args[M: Int, W: DType](prm: WPtr[W], spec: IPtr, n: Int, ne: Int, ws: WPtr[W], r_at: Int, e_at: Int):
    """args' numbers into the programs' own input words."""
    var args = prm.unsafe_offset(Int(spec[unsafe_offset=IV_ARGS]))
    var count = Int(spec[unsafe_offset=IV_NARGS])
    stepper_args[W](ws.unsafe_offset(r_at), n, args, count)
    if ne > 0:
        stepper_args[W](ws.unsafe_offset(e_at), n, args, count)
    comptime if ivs_implicit(M):
        if Int(spec[unsafe_offset=IV_JAC_FORM]) == IVJ_PROGRAM or Int(spec[unsafe_offset=IV_JAC_FORM]) == IVJ_COLUMNS:
            var own = prm.unsafe_offset(Int(spec[unsafe_offset=IV_JAC_ARGS]))
            stepper_args[W](ws.unsafe_offset(r_at + Int(spec[unsafe_offset=IV_FUN_SLOTS])), n, own, Int(spec[unsafe_offset=IV_JAC_NARGS]))


trait IvpStepper:
    """What `stepper_problem` asks of the equations it steps through (lane w1202): solve_ivp's programs (`ProgramStepper`), or a
    differential-algebraic system (dae/stepper.mojo). The loop, the events, the times of t_eval and the record are the loop's
    own, for both. `r_at`: the equations' scratch, IV_FUN_SLOTS and IV_JAC_SLOTS words (`ivp_fun_scratch`); `e_at`: the
    events'."""

    comptime ASKS: Bool  # lane w1253: the programs call the library: a step is run again with the answers it was given
    comptime W: DType    # lane S10: the word of the call (module note): every pointer below but the ints'
    comptime DENSE: Bool  # a record may keep the steps' interpolants (`keep`)

    @staticmethod
    def layout(n: Int, wb: Int, pivb: Int, rtol: Scalar[Self.W], max_step: Scalar[Self.W], first_step: Scalar[Self.W]) -> OdeState[Self.W]:
        """The solver's numbers and the places of its arrays from word wb of the workspace on, its pivots from int pivb on."""
        ...

    @staticmethod
    def load(prm: WPtr[Self.W], spec: IPtr, n: Int, ne: Int, ws: WPtr[Self.W], r_at: Int, e_at: Int):
        """args' numbers into the programs' own input words: once a state."""
        ...

    @staticmethod
    def start(mut o: OdeState[Self.W], y0: WPtr[Self.W], ws: WPtr[Self.W], prm: WPtr[Self.W], pb: Int, spec: IPtr, r_at: Int,
              span: Scalar[Self.W]):
        """The method at time 0 on the state ws[o.y ..], which is y0's first n words."""
        ...

    @staticmethod
    def step(mut o: OdeState[Self.W], ws: WPtr[Self.W], iw: IPtr, prm: WPtr[Self.W], pb: Int, spec: IPtr, r_at: Int,
             bound: Scalar[Self.W]) -> Int:
        """One accepted step, never past `bound`: PK_ODE_OK or why none could be taken."""
        ...

    @staticmethod
    def prepare(mut o: OdeState[Self.W], ws: WPtr[Self.W], prm: WPtr[Self.W], pb: Int, spec: IPtr, r_at: Int):
        """What the interpolant of the last step needs beyond the step."""
        ...

    @staticmethod
    def value_at(o: OdeState[Self.W], ws: WPtr[Self.W], prm: WPtr[Self.W], pb: Int, tl: Scalar[Self.W], dst: WPtr[Self.W], db: Int):
        """The state at time tl inside the last step."""
        ...

    @staticmethod
    def events(prm: WPtr[Self.W], spec: IPtr, n: Int, ne: Int, ws: WPtr[Self.W], e_at: Int, y_at: Int, t: Scalar[Self.W], dst: Int):
        """Every event at (t, ws[y_at ..]) into ws[dst ..]."""
        ...

    @staticmethod
    def keep(o: OdeState[Self.W], ws: WPtr[Self.W], prm: WPtr[Self.W], pb: Int, spec: IPtr, r_at: Int, moved: Bool, tl: Scalar[Self.W],
             y_at: Int, row: WPtr[Self.W]):
        """The IV_DENSE words of the last step's row of the record, behind its time and state (DENSE alone)."""
        ...

    # ---- an integration with resets (lane S5a; optimize/hybrid_body.mojo), which alone calls the two
    @staticmethod
    def settle(o: OdeState[Self.W], ws: WPtr[Self.W], iw: IPtr, prm: WPtr[Self.W], spec: IPtr, spare: Int, t: Scalar[Self.W], y_at: Int) -> Int:
        """The state ws[y_at ..] that stands after an event at time t made one of the equations, in place: PK_ODE_OK, or why there is none.
        `spare`: the IV_RESET_SPARE words of the workspace, which `anew` reads next."""
        ...

    @staticmethod
    def anew(mut o: OdeState[Self.W], ws: WPtr[Self.W], prm: WPtr[Self.W], pb: Int, spec: IPtr, r_at: Int, spare: Int, bound: Scalar[Self.W]):
        """The method begun at its time o.t on the state ws[o.y ..], the last settled one, with the first step that a solve to `bound` takes. The
        counts go on."""
        ...


@always_inline
def _own_anew[F: OdeField, M: Int, W: DType](mut o: OdeState[W], ws: WPtr[W], prm: WPtr[W], pb: Int, spec: IPtr, r_at: Int, bound: Scalar[W]):
    """`_anew` of the five methods of pkpd/ode_bodies.mojo, which begin with their slope and SciPy's choice of the first step, an implicit one with the
    Jacobian too."""
    o.t_old = o.t
    o.h_prev = oint[W](0)
    _rhs[F, W](o, ws, prm, pb, spec, o.y, r_at, o.f, o.t)
    if ugt(o.first_step, oint[W](0)):
        o.h_abs = omin(o.first_step, os(bound, o.t))
    else:
        o.h_abs = _select_initial_step[F, False, W](o, ws, prm, pb, spec, r_at, bound, ode_error_order(M))
    comptime if M == PK_METHOD_BDF or M == PK_METHOD_RADAU:
        o.lu_ok = False
        F.jac_in[W](prm, pb, spec, o.n, ws, o.y, r_at, o.jm, o.t)
        if not o.jac_const:  # (no evaluation of a constant matrix is counted)
            o.njev += 1
    comptime if M == PK_METHOD_BDF:
        bdf_begin(o, ws)
    elif M == PK_METHOD_RADAU:
        _radau_begin(o, ws)


@always_inline
def _anew[F: OdeField, M: Int, OWN: Bool, W: DType](mut o: OdeState[W], ws: WPtr[W], prm: WPtr[W], pb: Int, spec: IPtr, r_at: Int, bound: Scalar[W]):
    """`anew` of both steppers below."""
    comptime if M == IVP_METHOD_LSODA:
        lsoda_start[F, W](o, ws, prm, pb, spec, r_at, os(bound, o.t), o.t)
        o.h_abs = ws[unsafe_offset=o.rr + _LS_H]  # (its own word of the step; this one is no step's of LSODA)
    elif M != IVP_METHOD_VODE and not OWN:  # (no call of `ode`'s has resets)
        _own_anew[F, M, W](o, ws, prm, pb, spec, r_at, bound)


struct WideStepper[M: Int, OWN: Bool = False](IvpStepper):
    """solve_ivp's in float64 (lanes S10 and S10c): `ProgramField` by the method M over the 64-bit word. OWN: IV_CONTROL."""

    comptime ASKS = False
    comptime W = DType.uint64
    comptime DENSE = Self.M != IVP_METHOD_VODE  # (solve_ivp has no VODE)
    comptime Field = ProgramField[Self.M == IVP_METHOD_LSODA or Self.M == IVP_METHOD_VODE, Self.OWN]

    @staticmethod
    @always_inline
    def layout(n: Int, wb: Int, pivb: Int, rtol: UInt64, max_step: UInt64, first_step: UInt64) -> OdeState[DType.uint64]:
        return ivs_layout[Self.M, DType.uint64](n, wb, pivb, rtol, max_step, first_step)

    @staticmethod
    @always_inline
    def load(prm: WPtr[DType.uint64], spec: IPtr, n: Int, ne: Int, ws: WPtr[DType.uint64], r_at: Int, e_at: Int):
        _args[Self.M, DType.uint64](prm, spec, n, ne, ws, r_at, e_at)

    @staticmethod
    @always_inline
    def start(mut o: OdeState[DType.uint64], y0: WPtr[DType.uint64], ws: WPtr[DType.uint64], prm: WPtr[DType.uint64], pb: Int,
              spec: IPtr, r_at: Int, span: UInt64):
        ivs_start[Self.Field, Self.M, DType.uint64](o, ws, prm, pb, spec, r_at, span)

    @staticmethod
    @always_inline
    def step(mut o: OdeState[DType.uint64], ws: WPtr[DType.uint64], iw: IPtr, prm: WPtr[DType.uint64], pb: Int, spec: IPtr, r_at: Int,
             bound: UInt64) -> Int:
        return ivs_step[Self.Field, Self.M, DType.uint64](o, ws, iw, prm, pb, spec, r_at, bound)

    @staticmethod
    @always_inline
    def prepare(mut o: OdeState[DType.uint64], ws: WPtr[DType.uint64], prm: WPtr[DType.uint64], pb: Int, spec: IPtr, r_at: Int):
        ode_prepare[Self.Field, Self.M, DType.uint64](o, ws, prm, pb, spec, r_at)

    @staticmethod
    @always_inline
    def value_at(o: OdeState[DType.uint64], ws: WPtr[DType.uint64], prm: WPtr[DType.uint64], pb: Int, tl: UInt64,
                 dst: WPtr[DType.uint64], db: Int):
        ivs_eval[Self.M, DType.uint64](o, ws, prm, pb, tl, dst, db)

    @staticmethod
    @always_inline
    def events(prm: WPtr[DType.uint64], spec: IPtr, n: Int, ne: Int, ws: WPtr[DType.uint64], e_at: Int, y_at: Int, t: UInt64, dst: Int):
        _program_events[DType.uint64](prm, spec, n, ne, ws, e_at, y_at, t, dst)

    @staticmethod
    @always_inline
    def keep(o: OdeState[DType.uint64], ws: WPtr[DType.uint64], prm: WPtr[DType.uint64], pb: Int, spec: IPtr, r_at: Int, moved: Bool,
             tl: UInt64, y_at: Int, row: WPtr[DType.uint64]):
        comptime if Self.DENSE:
            ds_keep[Self.M, DType.uint64](o, ws, prm, pb, moved, tl, y_at, row)

    @staticmethod
    @always_inline
    def settle(o: OdeState[DType.uint64], ws: WPtr[DType.uint64], iw: IPtr, prm: WPtr[DType.uint64], spec: IPtr, spare: Int, t: UInt64,
               y_at: Int) -> Int:
        return PK_ODE_OK

    @staticmethod
    @always_inline
    def anew(mut o: OdeState[DType.uint64], ws: WPtr[DType.uint64], prm: WPtr[DType.uint64], pb: Int, spec: IPtr, r_at: Int, spare: Int,
             bound: UInt64):
        _anew[Self.Field, Self.M, Self.OWN, DType.uint64](o, ws, prm, pb, spec, r_at, bound)


struct ProgramStepper[M: Int, OWN: Bool, ASKED: Bool = False](IvpStepper):
    """solve_ivp's: `ProgramField` by the method M. OWN: IV_CONTROL. ASKED: the trait's ASKS."""

    comptime ASKS = Self.ASKED
    comptime W = DType.float32
    comptime DENSE = Self.M != IVP_METHOD_VODE  # (solve_ivp has no VODE)
    comptime Field = ProgramField[Self.M == IVP_METHOD_LSODA or Self.M == IVP_METHOD_VODE, Self.OWN, Self.ASKED]

    @staticmethod
    @always_inline
    def layout(n: Int, wb: Int, pivb: Int, rtol: Float32, max_step: Float32, first_step: Float32) -> PkOde:
        return ivs_layout[Self.M](n, wb, pivb, rtol, max_step, first_step)

    @staticmethod
    @always_inline
    def value_at(o: PkOde, ws: FPtr, prm: FPtr, pb: Int, tl: Float32, dst: FPtr, db: Int):
        ivs_eval[Self.M](o, ws, prm, pb, tl, dst, db)

    @staticmethod
    @always_inline
    def events(prm: FPtr, spec: IPtr, n: Int, ne: Int, ws: FPtr, e_at: Int, y_at: Int, t: Float32, dst: Int):
        event_values[Self.ASKED](prm, spec, n, ne, ws, e_at, y_at, t, dst)

    @staticmethod
    @always_inline
    def load(prm: FPtr, spec: IPtr, n: Int, ne: Int, ws: FPtr, r_at: Int, e_at: Int):
        comptime if not Self.ASKED:  # (a replayed program is given args where it is replayed)
            _args[Self.M, DType.float32](prm, spec, n, ne, ws, r_at, e_at)

    @staticmethod
    @always_inline
    def start(mut o: PkOde, y0: FPtr, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int, span: Float32):
        ivs_start[Self.Field, Self.M](o, ws, prm, pb, spec, r_at, span)

    @staticmethod
    @always_inline
    def step(mut o: PkOde, ws: FPtr, iw: IPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int, bound: Float32) -> Int:
        return ivs_step[Self.Field, Self.M](o, ws, iw, prm, pb, spec, r_at, bound)

    @staticmethod
    @always_inline
    def prepare(mut o: PkOde, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int):
        ode_prepare[Self.Field, Self.M](o, ws, prm, pb, spec, r_at)

    @staticmethod
    @always_inline
    def keep(o: PkOde, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int, moved: Bool, tl: Float32, y_at: Int, row: FPtr):
        comptime if Self.DENSE:
            ds_keep[Self.M](o, ws, prm, pb, moved, tl, y_at, row)

    @staticmethod
    @always_inline
    def settle(o: PkOde, ws: FPtr, iw: IPtr, prm: FPtr, spec: IPtr, spare: Int, t: Float32, y_at: Int) -> Int:
        return PK_ODE_OK  # (every state is one of an ordinary equation)

    @staticmethod
    @always_inline
    def anew(mut o: PkOde, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int, spare: Int, bound: Float32):
        _anew[Self.Field, Self.M, Self.OWN, DType.float32](o, ws, prm, pb, spec, r_at, bound)


@always_inline
def _taken_up[W: DType](mut o: OdeState[W], ws: WPtr[W], iw: IPtr):
    """The solver's numbers as the last launch left them (`_put_by`)."""
    o.t = ws[unsafe_offset=_FS_T]
    o.t_old = ws[unsafe_offset=_FS_T_OLD]
    o.h_abs = ws[unsafe_offset=_FS_H]
    o.h_prev = ws[unsafe_offset=_FS_H_PREV]
    o.order = Int(iw[unsafe_offset=IN_ORDER])
    o.n_equal = Int(iw[unsafe_offset=IN_EQUAL])
    o.lu_ok = iw[unsafe_offset=IN_LU] != Int32(0)
    o.nfev = Int(iw[unsafe_offset=IN_NFEV])
    o.njev = Int(iw[unsafe_offset=IN_NJEV])
    o.nlu = Int(iw[unsafe_offset=IN_NLU])


@always_inline
def _begun[M: Int, S: IvpStepper](mut o: OdeState[S.W], y0: WPtr[S.W], prm: WPtr[S.W], spec: IPtr, ws: WPtr[S.W], iw: IPtr, n: Int, ne: Int,
                                  pb: Int, r_at: Int, e_at: Int, g_at: Int, span: Scalar[S.W]):
    """One state at (t0, y0): its ints, the programs' numbers, the method's start and the events' values there."""
    for k in range(ivp_ints(M, n, ne)):
        iw[unsafe_offset=k] = Int32(0)  # IVP_RUNNING, nothing recorded, no event seen
    S.load(prm, spec, n, ne, ws, r_at, e_at)
    for i in range(n):
        ws[unsafe_offset=o.y + i] = y0[unsafe_offset=i]
    S.start(o, y0, ws, prm, pb, spec, r_at, span)
    if o.jac_const:
        o.njev = 0  # scipy counts no evaluation of a constant matrix
    if ne > 0:
        S.events(prm, spec, n, ne, ws, e_at, o.y, oint[S.W](0), g_at)


@always_inline
def _put_by[W: DType](o: OdeState[W], ws: WPtr[W], iw: IPtr, state: Int, rows: Int, hits: Int, reached: Int):
    """The solver's numbers into the state's own words, for the next launch and the caller."""
    ws[unsafe_offset=_FS_T] = o.t
    ws[unsafe_offset=_FS_T_OLD] = o.t_old
    ws[unsafe_offset=_FS_H] = o.h_abs
    ws[unsafe_offset=_FS_H_PREV] = o.h_prev
    iw[unsafe_offset=IN_STATE] = Int32(state)
    iw[unsafe_offset=IN_STEPS] = Int32(rows)
    iw[unsafe_offset=IN_HITS] = Int32(hits)
    iw[unsafe_offset=IN_TIMES] = Int32(reached)
    iw[unsafe_offset=IN_NFEV] = Int32(o.nfev)
    iw[unsafe_offset=IN_NJEV] = Int32(o.njev)
    iw[unsafe_offset=IN_NLU] = Int32(o.nlu)
    iw[unsafe_offset=IN_ORDER] = Int32(o.order)
    iw[unsafe_offset=IN_EQUAL] = Int32(o.n_equal)
    iw[unsafe_offset=IN_LU] = Int32(1 if o.lu_ok else 0)


def stepper_begins[M: Int, S: IvpStepper](y0: WPtr[S.W], prm: WPtr[S.W], spec: IPtr, ws: WPtr[S.W], iw: IPtr):
    """The start of `stepper_problem` alone, no step taken: a launch of its own in front of the steps' where the word is 64 bits
    (lane S10; optimize/device_ivp.mojo). A Metal kernel holds the caller's program whole at every place that evaluates it
    (AGENTS.md part 6), and there its arithmetic is integer work many times as long. The words are `stepper_problem`'s."""
    var n = Int(spec[unsafe_offset=IV_N])
    var ne = Int(spec[unsafe_offset=IV_NE])
    var pb = Int(spec[unsafe_offset=IV_PB])
    var r_at = _FS_LEN + ivs_words(M, n)
    var e_at = r_at + ivp_fun_scratch(M, Int(spec[unsafe_offset=IV_FUN_SLOTS]), Int(spec[unsafe_offset=IV_JAC_SLOTS]))
    var g_at = e_at + Int(spec[unsafe_offset=IV_EVENT_SLOTS])
    var o = S.layout(n, _FS_LEN, IN_LEN, prm[unsafe_offset=IC_RTOL], prm[unsafe_offset=IC_MAX_STEP], prm[unsafe_offset=IC_FIRST_STEP])
    _begun[M, S](o, y0, prm, spec, ws, iw, n, ne, pb, r_at, e_at, g_at, prm[unsafe_offset=IC_SPAN])
    _put_by[S.W](o, ws, iw, IVP_RUNNING, 0, 0, 0)


def stepper_problem[M: Int, S: IvpStepper, STARTS: Bool = True](
    y0: WPtr[S.W], prm: WPtr[S.W], spec: IPtr, ws: WPtr[S.W], iw: IPtr, yev: WPtr[S.W], rec: WPtr[S.W], start: Bool, fresh: Bool):
    """One state's next steps of the equations S by the method M: at most IV_STEPS of them. Every pointer but `prm` and
    `spec`, the call's own words, is this state's: y0 (n words, or 2 n with IV_PAIR), its workspace (`ivp_words`, `ivp_ints`), the
    states at t_eval (nt x n) and its record. `start`: begin at (t0, y0); `fresh`: the caller has taken the record of the last
    call. STARTS False: an instance without the start, which `stepper_begins` made."""
    comptime W = S.W
    var zero = oint[W](0)
    var n = Int(spec[unsafe_offset=IV_N])
    var nt = Int(spec[unsafe_offset=IV_NT])
    var ne = Int(spec[unsafe_offset=IV_NE])
    var pb = Int(spec[unsafe_offset=IV_PB])
    var span = prm[unsafe_offset=IC_SPAN]
    var r_at = _FS_LEN + ivs_words(M, n)
    var e_at = r_at + ivp_fun_scratch(M, Int(spec[unsafe_offset=IV_FUN_SLOTS]), Int(spec[unsafe_offset=IV_JAC_SLOTS]))
    var g_at = e_at + Int(spec[unsafe_offset=IV_EVENT_SLOTS])
    var new_at = g_at + ne
    var probe_at = new_at + ne
    var root_at = probe_at + ne
    var yr_at = root_at + ne
    var rr_at = yr_at + n
    var count_at = IN_LEN + ivs_pivots(M, n)
    var hit_at = count_at + ne
    comptime if S.ASKS:
        e_at = r_at + Int(spec[unsafe_offset=IV_ASK_HEAD])  # (lane w1253: one scratch, whose tape has every program's answers)
    var o = S.layout(n, _FS_LEN, IN_LEN, prm[unsafe_offset=IC_RTOL], prm[unsafe_offset=IC_MAX_STEP], prm[unsafe_offset=IC_FIRST_STEP])
    o.jac_const = Int(spec[unsafe_offset=IV_JAC_FORM]) == IVJ_CONSTANT
    comptime if STARTS:
        if start:
            _begun[M, S](o, y0, prm, spec, ws, iw, n, ne, pb, r_at, e_at, g_at, span)
    if not STARTS or not start:
        if fresh:
            iw[unsafe_offset=IN_STEPS] = Int32(0)
            iw[unsafe_offset=IN_HITS] = Int32(0)
            if Int(iw[unsafe_offset=IN_STATE]) == IVP_FULL:
                iw[unsafe_offset=IN_STATE] = Int32(IVP_RUNNING)
        if Int(iw[unsafe_offset=IN_STATE]) != IVP_RUNNING:
            return
        _taken_up[W](o, ws, iw)
        if spec[unsafe_offset=IV_PAST] != Int32(0):  # an ode object's numbers may be others than at its last call
            S.load(prm, spec, n, ne, ws, r_at, e_at)
    var bound = onum[W, _FAR]() if spec[unsafe_offset=IV_PAST] != Int32(0) else span
    var dense = Int(spec[unsafe_offset=IV_DENSE])
    var record = spec[unsafe_offset=IV_RECORD] != Int32(0)
    var cap = Int(spec[unsafe_offset=IV_STEPS])
    var room = Int(spec[unsafe_offset=IV_ROOM])
    var times = prm.unsafe_offset(Int(spec[unsafe_offset=IV_TIMES]))
    var signs = prm.unsafe_offset(Int(spec[unsafe_offset=IV_SIGNS]))
    var limits = prm.unsafe_offset(Int(spec[unsafe_offset=IV_LIMITS]))
    var wide = 1 + n + dense
    var hits_at = cap * wide if record else 0
    var rows = Int(iw[unsafe_offset=IN_STEPS])
    var hits = Int(iw[unsafe_offset=IN_HITS])
    var reached = Int(iw[unsafe_offset=IN_TIMES])
    var state = IVP_FULL if cap == 0 else IVP_RUNNING  # (no step asked for: a solver object's construction)
    var left = cap
    comptime if S.ASKS:  # lane w1253: a call is the start, or one step (`stepper_asked` saves the state between two)
        left = 0 if start else min(cap, 1)
    while left > 0:  # driver-loop: over the accepted steps of one launch
        if (record and rows >= cap) or (ne > 0 and hits + ne > room):
            state = IVP_FULL
            break
        left -= 1
        var moved = ult(o.t, span)  # else t0 == tf: scipy's one step of length zero
        if moved:
            var status = S.step(o, ws, iw, prm, pb, spec, r_at, bound)
            if status != PK_ODE_OK:
                state = IVP_FAILED
                iw[unsafe_offset=IN_FAIL] = Int32(status)
                comptime if M == IVP_METHOD_LSODA:
                    if spec[unsafe_offset=IV_STOP_ROW] != Int32(0):
                        # odeint: the time it went toward (before a first step, t0 too) has the state and the notes at the stop
                        var notes = Int(spec[unsafe_offset=IV_NOTES])
                        while reached < nt:  # driver-loop: over at most two times
                            var before = ule(times[unsafe_offset=reached], o.t)
                            for i in range(n):
                                yev[unsafe_offset=reached * (n + notes) + i] = ws[unsafe_offset=o.y + i]
                            lsoda_answered(o, ws, yev.unsafe_offset(reached * (n + notes) + n), notes > 0)
                            reached += 1
                            if not before:
                                break
                break
        var tl = o.t       # the time and the state the step ends at: a terminal event moves both back
        var y_at = o.y
        var ended = False
        var active = 0     # the events the step crossed
        if ne > 0:
            S.events(prm, spec, n, ne, ws, e_at, o.y, tl, new_at)
            for e in range(ne):
                if stepper_crossed[W](ws[unsafe_offset=g_at + e], ws[unsafe_offset=new_at + e], signs[unsafe_offset=e]):
                    iw[unsafe_offset=hit_at + active] = Int32(e)
                    active += 1
                    iw[unsafe_offset=count_at + e] += Int32(1)
                    var limit = word_int(limits[unsafe_offset=e])
                    if limit > 0 and Int(iw[unsafe_offset=count_at + e]) >= limit:
                        ended = True
        # the interpolant's own evaluations, in a step that is evaluated inside: one place of the kernel, which holds the caller's program there
        if moved and (active > 0 or (record and dense > 0) or (reached < nt and ule(times[unsafe_offset=reached], o.t))):
            S.prepare(o, ws, prm, pb, spec, r_at)
        if ne > 0:
            if active > 0:
                var event = _EventFn[S](o, ws, prm, spec, e_at, yr_at, probe_at, ne)
                for a in range(active):
                    event.which = Int(iw[unsafe_offset=hit_at + a])
                    event.ga = ws[unsafe_offset=g_at + event.which]
                    event.gb = ws[unsafe_offset=new_at + event.which]
                    root_brent[_EventFn[S], False, W](event, o.t_old, o.t, onum[W, _EVENT_XTOL](), zero, _EVENT_MAXITER,
                                                      ws.unsafe_offset(rr_at))
                    ws[unsafe_offset=root_at + a] = ws[unsafe_offset=rr_at + RR_X]
                if ended:
                    active = _until_terminal[W](ws, root_at, iw, hit_at, count_at, limits, active)
                for a in range(active):
                    var row = hits_at + hits * (2 + n)
                    rec[unsafe_offset=row] = stepper_int[W](Int(iw[unsafe_offset=hit_at + a]))
                    rec[unsafe_offset=row + 1] = ws[unsafe_offset=root_at + a]
                    S.value_at(o, ws, prm, pb, ws[unsafe_offset=root_at + a], rec, row + 2)
                    hits += 1
                if ended:
                    tl = ws[unsafe_offset=root_at + active - 1]
                    y_at = yr_at
                    S.value_at(o, ws, prm, pb, tl, ws, yr_at)
            for e in range(ne):
                ws[unsafe_offset=g_at + e] = ws[unsafe_offset=new_at + e]
        if record:
            var row = rows * wide
            rec[unsafe_offset=row] = tl
            for i in range(n):
                rec[unsafe_offset=row + 1 + i] = ws[unsafe_offset=y_at + i]
            comptime if S.DENSE:
                if dense > 0:
                    S.keep(o, ws, prm, pb, spec, r_at, moved, tl, y_at, rec.unsafe_offset(row + 1 + n))
            rows += 1
        while reached < nt and ule(times[unsafe_offset=reached], tl):  # driver-loop: over the times of t_eval inside the step
            comptime if M == IVP_METHOD_LSODA:
                var notes = Int(spec[unsafe_offset=IV_NOTES])
                S.value_at(o, ws, prm, pb, times[unsafe_offset=reached], yev, reached * (n + notes))
                lsoda_answered(o, ws, yev.unsafe_offset(reached * (n + notes) + n), notes > 0)
            else:
                S.value_at(o, ws, prm, pb, times[unsafe_offset=reached], yev, reached * n)
            reached += 1
        if ended:
            state = IVP_EVENT
            break
        if not ult(o.t, span):
            state = IVP_FINISHED
            break
    _put_by[W](o, ws, iw, state, rows, hits, reached)


def stepper_asked[M: Int, S: IvpStepper](y0: FPtr, prm: FPtr, spec: IPtr, ws: FPtr, iw: IPtr, yev: FPtr, rec: FPtr,
                                         which: Int, start: Bool, fresh: Bool):
    """State `which`'s run of a round (lane w1253; optimize/asked_step_cells.mojo): `stepper_problem` a step at a time, the
    workspace and the ints kept before each, until a step asks what the tape does not answer: then they are put back and
    the report says what was asked. `start`, `fresh`: the first round's; a state whose start asked begins again. The loop
    ends: past the tape's rows every step evaluates, so it asks, or the state ends or fills its record."""
    var n = Int(spec[unsafe_offset=IV_N])
    var ne = Int(spec[unsafe_offset=IV_NE])
    var d = Int(spec[unsafe_offset=IV_ASK_POINT])
    var room = Int(spec[unsafe_offset=IV_ASK_ROOM])
    var own = _FS_LEN + ivs_words(M, n)
    var solver = own + Int(spec[unsafe_offset=IV_ASK_HEAD])  # (with the words before the scratch that a step changes)
    var scr = ws.unsafe_offset(solver)
    var behind = (own + ivp_fun_scratch(M, Int(spec[unsafe_offset=IV_FUN_SLOTS]), Int(spec[unsafe_offset=IV_JAC_SLOTS]))
                  + Int(spec[unsafe_offset=IV_EVENT_SLOTS]))
    var tail = ivp_saved_words(M, n, ne) - own
    var saved = scr.unsafe_offset(step_saved_at(d, room))
    var ints = ivp_ints(M, n, ne)
    var report = iw.unsafe_offset(2 * ints)
    if start:
        for k in range(ints, 2 * ints + SR_LEN):  # (a solver object gives every int back to its caller)
            iw[unsafe_offset=k] = Int32(0)
    step_run_begins(scr, Int(spec[unsafe_offset=IV_ASKS]), Int(spec[unsafe_offset=IV_COUNT]), which,
                    Int(spec[unsafe_offset=IV_ASK_ROWS]), d, room, start)
    var first = word_int(scr[unsafe_offset=SA_BEGUN]) == 0
    if fresh and not first:  # the caller has taken the record: before the state is kept, not in a step that may be put back
        iw[unsafe_offset=IN_STEPS] = Int32(0)
        iw[unsafe_offset=IN_HITS] = Int32(0)
        if Int(iw[unsafe_offset=IN_STATE]) == IVP_FULL:
            iw[unsafe_offset=IN_STATE] = Int32(IVP_RUNNING)
    while first or Int(iw[unsafe_offset=IN_STATE]) == IVP_RUNNING:  # driver-loop: over the steps of one run
        if not first:
            step_copy(ws, saved, solver)
            step_copy(ws.unsafe_offset(behind), saved.unsafe_offset(solver), tail)
            step_copy_ints(iw, iw.unsafe_offset(ints), ints)
        stepper_problem[M, S](rebind[WPtr[S.W]](y0), rebind[WPtr[S.W]](prm), spec, rebind[WPtr[S.W]](ws), iw,
                              rebind[WPtr[S.W]](yev), rebind[WPtr[S.W]](rec), first, False)
        if step_asked(scr):
            if first:
                iw[unsafe_offset=IN_STATE] = Int32(IVP_RUNNING)
            else:
                step_copy(saved, ws, solver)
                step_copy(saved.unsafe_offset(solver), ws.unsafe_offset(behind), tail)
                step_copy_ints(iw.unsafe_offset(ints), iw, ints)
            break
        step_taken(scr)
        scr[unsafe_offset=SA_BEGUN] = int_word(1)
        first = False
    step_report(scr, report)
