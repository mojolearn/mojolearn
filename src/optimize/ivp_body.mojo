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

float32 throughout, on the seams of the ODE bodies, the program evaluator and the root finder. No allocation, no module
state."""
from optimize.dense_steps import ds_keep
from optimize.lsoda_body import (
    ivs_eval, ivs_implicit, ivs_layout, ivs_pivots, ivs_start, ivs_step, ivs_words, lsoda_answered,
)
from optimize.root_body import root_brent, RR_X, RR_LEN
from optimize.scalar_body import OptScalarFn
from optimize.stepper_field import stepper_args, stepper_crossed, stepper_load, stepper_value
from optimize.words import (
    IV_N, IV_NT, IV_NE, IV_PB, IV_FUN, IV_EVENTS, IV_ARGS, IV_TIMES, IV_SIGNS, IV_LIMITS, IV_NARGS, IV_FUN_SLOTS,
    IV_EVENT_SLOTS, IV_RECORD, IV_STEPS, IV_ROOM, IC_T0, IC_DIR, IC_SPAN, IC_RTOL, IC_MAX_STEP, IC_FIRST_STEP,
    IN_STATE, IN_FAIL, IN_STEPS, IN_HITS, IN_TIMES, IN_NFEV, IN_NJEV, IN_NLU, IN_ORDER, IN_EQUAL, IN_LU, IN_LEN,
    IVP_RUNNING, IVP_FINISHED, IVP_EVENT, IVP_FAILED, IVP_FULL, IV_JAC_FORM, IV_JAC, IV_JAC_SLOTS,
    IVJ_EXACT, IVJ_PROGRAM, IVJ_CONSTANT, IVJ_COLUMNS, IV_NOTES, IVP_METHOD_LSODA, LT_OPTIONS, LO_LBAND, LO_UBAND,
    IV_DENSE, IV_JAC_ARGS, IV_JAC_NARGS, IV_PAST, IVP_METHOD_VODE, IV_STOP_ROW,
)
from pkpd.bodies import FPtr, IPtr, pk_fma, pk_m
from pkpd.ode_bodies import OdeField, PkOde, PK_ODE_OK, ode_prepare
from usermodel.arith import int_word, word_int
from usermodel.eval import um_forward, um_header, um_jacobian_column, um_ref
from usermodel.words import UH_OUT

#: scipy's brentq call of `solve_event_equation`: xtol 4 EPS of float64 (the relative tolerance is the root finder's
#: smallest, 4 spacings of a float32), and brentq's own maxiter
comptime _EVENT_XTOL = Float32(8.881784197001252e-16)
comptime _EVENT_MAXITER = 100
#: the end a step is held to where it is held to none (IV_PAST)
comptime _FAR = Float32(1e30)

# ---- the head of a state's workspace: the solver's scalars between launches
comptime _FS_T = 0
comptime _FS_T_OLD = 1
comptime _FS_H = 2
comptime _FS_H_PREV = 3
comptime _FS_LEN = 4


@always_inline
def ivp_time(prm: FPtr, tl: Float32) -> Float32:
    """The program's time at the solver's time tl."""
    return pk_fma(prm[unsafe_offset=IC_DIR], tl, prm[unsafe_offset=IC_T0])


@always_inline
def _load(prm: FPtr, scr: FPtr, n: Int, ws: FPtr, x_at: Int, t: Float32):
    """The program's time at the solver's t, and y, into its first two inputs (optimize/stepper_field.mojo); args stay in
    theirs from `stepper_problem`'s start on."""
    stepper_load(scr, n, ivp_time(prm, t), ws.unsafe_offset(x_at))


@always_inline
def _stored_jacobian(prm: FPtr, pb: Int, spec: IPtr, n: Int, ws: FPtr, x_at: Int, r_at: Int, j_at: Int, t: Float32,
                     columns: Bool):
    """LSODA's Jacobian by the caller's program, in the forms odeint and solve_ivp give that method (lane w795):
    d f_i / d y_k at [i, k] or, where a band is given, at [i - k + upper, k] of its lower + upper + 1 rows; `columns`:
    the transpose of that. Only the band is written: optimize/lsoda_body.mojo `_matrix` makes the rest 0."""
    var plan = prm.unsafe_offset(Int(spec[unsafe_offset=IV_JAC]))
    var own = ws.unsafe_offset(r_at + Int(spec[unsafe_offset=IV_FUN_SLOTS]))
    _load(prm, own, n, ws, x_at, t)
    um_forward(plan, own)
    var given = um_ref(plan, own, um_header(plan, UH_OUT))
    var along = prm[unsafe_offset=IC_DIR]
    var lower = Int(prm[unsafe_offset=pb + 2 * n + LT_OPTIONS + LO_LBAND])
    var upper = Int(prm[unsafe_offset=pb + 2 * n + LT_OPTIONS + LO_UBAND])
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
            ws[unsafe_offset=j_at + k * n + i] = pk_m(along, given[unsafe_offset=first + i * by_i + k * by_k])


struct ProgramField[LSODA: Bool, OWN: Bool](OdeField):
    """f a saved program of (t, y, *args): prm the call's float block, spec its ints, ws[r_at ..] the evaluation's
    scratch (`ivp_fun_scratch`). LSODA: that method's, whose caller's Jacobian has more forms (`_stored_jacobian`).
    OWN: an explicit pair whose step-size control is the caller's (IV_CONTROL)."""

    comptime TIMED = True
    comptime VECTOR_TOL = True
    comptime RETRY = True
    comptime CONTROLLED = Self.OWN

    @staticmethod
    def rhs(prm: FPtr, pb: Int, spec: IPtr, n: Int, ws: FPtr, x_at: Int, r_at: Int, f_at: Int, t: Float32):
        var plan = prm.unsafe_offset(Int(spec[unsafe_offset=IV_FUN]))
        var scr = ws.unsafe_offset(r_at)
        var y = stepper_value(plan, scr, n, ivp_time(prm, t), ws.unsafe_offset(x_at))
        var along = prm[unsafe_offset=IC_DIR]
        for i in range(n):
            ws[unsafe_offset=f_at + i] = pk_m(along, y[unsafe_offset=i])

    @staticmethod
    def jac(prm: FPtr, pb: Int, spec: IPtr, n: Int, ws: FPtr, x_at: Int, r_at: Int, j_at: Int, t: Float32):
        """The caller's own where one is given (IV_JAC_FORM: its rows are f's components), else exact: one forward
        sweep of f a column (usermodel/eval.mojo `um_jacobian_column`)."""
        var along = prm[unsafe_offset=IC_DIR]
        var form = Int(spec[unsafe_offset=IV_JAC_FORM])
        if form != IVJ_EXACT:
            var rows = prm.unsafe_offset(Int(spec[unsafe_offset=IV_JAC]))
            comptime if Self.LSODA:
                if form != IVJ_CONSTANT:
                    _stored_jacobian(prm, pb, spec, n, ws, x_at, r_at, j_at, t, form == IVJ_COLUMNS)
                    return
            if form == IVJ_PROGRAM:
                var own = ws.unsafe_offset(r_at + Int(spec[unsafe_offset=IV_FUN_SLOTS]))
                _load(prm, own, n, ws, x_at, t)
                um_forward(rows, own)
                rows = um_ref(rows, own, um_header(rows, UH_OUT))
            for k in range(n):
                for i in range(n):
                    ws[unsafe_offset=j_at + k * n + i] = pk_m(along, rows[unsafe_offset=i * n + k])
            return
        var plan = prm.unsafe_offset(Int(spec[unsafe_offset=IV_FUN]))
        var scr = ws.unsafe_offset(r_at)
        _load(prm, scr, n, ws, x_at, t)
        um_forward(plan, scr)
        var tan = scr.unsafe_offset(Int(spec[unsafe_offset=IV_FUN_SLOTS]))
        for k in range(n):  # the state's components: the unknowns 1 .. n (t is 0)
            um_jacobian_column(plan, scr, tan, 1 + k, ws.unsafe_offset(j_at + k * n))
            for i in range(n):
                ws[unsafe_offset=j_at + k * n + i] = pk_m(along, ws[unsafe_offset=j_at + k * n + i])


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
def ivp_ints(method: Int, n: Int, ne: Int) -> Int:
    """Int32 words of one state: IN_*, an implicit method's pivots, each event's count and the events of one step."""
    return IN_LEN + ivs_pivots(method, n) + 2 * ne


@always_inline
def ivp_record_words(n: Int, ne: Int, record: Bool, steps: Int, room: Int, dense: Int) -> Int:
    """Float32 words of one state's record: `steps` rows [time, y, the step's interpolant (`dense` words)], then `room` rows
    [event, time, y]."""
    return (steps * (1 + n + dense) if record else 0) + (room * (2 + n) if ne > 0 else 0)


def _event_values(prm: FPtr, spec: IPtr, n: Int, ne: Int, ws: FPtr, e_at: Int, y_at: Int, t: Float32, dst: Int):
    """Every event at (t, ws[y_at ..]) into ws[dst ..]."""
    var plan = prm.unsafe_offset(Int(spec[unsafe_offset=IV_EVENTS]))
    var scr = ws.unsafe_offset(e_at)
    var v = stepper_value(plan, scr, n, ivp_time(prm, t), ws.unsafe_offset(y_at))
    for e in range(ne):
        ws[unsafe_offset=dst + e] = v[unsafe_offset=e]


struct _EventFn[M: Int](Movable, OptScalarFn):
    """Event `which` along the last step's interpolant. Its values at the step's two ends are the ones that showed the
    crossing, so the bracket's signs hold whatever the interpolant's rounding. (A struct field cannot expose AnyOrigin:
    the pointers are held untracked; the caller's words outlive every call.) It is made on the thread that runs it, once
    a step an event crosses, never captured by a launch: the kernel's arguments are pointers and counts. `o` is the
    solver's numbers and offsets (PkOde owns no memory), so its copy is those words."""

    var o: PkOde
    var ws: MutPointer[Float32, MutUntrackedOrigin]
    var prm: MutPointer[Float32, MutUntrackedOrigin]
    var spec: MutPointer[Int32, MutUntrackedOrigin]
    var e_at: Int
    var y_at: Int
    var v_at: Int
    var ne: Int
    var which: Int
    var ga: Float32
    var gb: Float32

    def __init__(out self, o: PkOde, ws: FPtr, prm: FPtr, spec: IPtr, e_at: Int, y_at: Int, v_at: Int, ne: Int):
        self.o = o.copy()
        self.ws = ws.unsafe_origin_cast[MutUntrackedOrigin]()
        self.prm = prm.unsafe_origin_cast[MutUntrackedOrigin]()
        self.spec = spec.unsafe_origin_cast[MutUntrackedOrigin]()
        self.e_at = e_at
        self.y_at = y_at
        self.v_at = v_at
        self.ne = ne
        self.which = 0
        self.ga = Float32(0)
        self.gb = Float32(0)

    @always_inline
    def at(self, t: Float32) -> Float32:
        if t == self.o.t_old:
            return self.ga
        if t == self.o.t:
            return self.gb
        var ws = self.ws.unsafe_origin_cast[MutAnyOrigin]()
        var prm = self.prm.unsafe_origin_cast[MutAnyOrigin]()
        var spec = self.spec.unsafe_origin_cast[MutAnyOrigin]()
        ivs_eval[Self.M](self.o, ws, prm, Int(spec[unsafe_offset=IV_PB]), t, ws, self.y_at)
        _event_values(prm, spec, self.o.n, self.ne, ws, self.e_at, self.y_at, t, self.v_at)
        return ws[unsafe_offset=self.v_at + self.which]


def _until_terminal(ws: FPtr, root_at: Int, iw: IPtr, hit_at: Int, count_at: Int, limits: FPtr, active: Int) -> Int:
    """scipy's `handle_events` when an event ends the integration: the step's events in the order of their roots (equal
    roots as they stand), up to the first that has reached its count; how many those are."""
    for a in range(1, active):  # an insertion sort of the few events of one step
        var root = ws[unsafe_offset=root_at + a]
        var event = iw[unsafe_offset=hit_at + a]
        var b = a
        while b > 0 and ws[unsafe_offset=root_at + b - 1] > root:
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
def _args[M: Int](prm: FPtr, spec: IPtr, n: Int, ne: Int, ws: FPtr, r_at: Int, e_at: Int):
    """args' numbers into the programs' own input words."""
    var args = prm.unsafe_offset(Int(spec[unsafe_offset=IV_ARGS]))
    var count = Int(spec[unsafe_offset=IV_NARGS])
    stepper_args(ws.unsafe_offset(r_at), n, args, count)
    if ne > 0:
        stepper_args(ws.unsafe_offset(e_at), n, args, count)
    comptime if ivs_implicit(M):
        if Int(spec[unsafe_offset=IV_JAC_FORM]) == IVJ_PROGRAM or Int(spec[unsafe_offset=IV_JAC_FORM]) == IVJ_COLUMNS:
            var own = prm.unsafe_offset(Int(spec[unsafe_offset=IV_JAC_ARGS]))
            stepper_args(ws.unsafe_offset(r_at + Int(spec[unsafe_offset=IV_FUN_SLOTS])), n, own, Int(spec[unsafe_offset=IV_JAC_NARGS]))


trait IvpStepper:
    """What `stepper_problem` asks of the equations it steps through (lane w1202): solve_ivp's programs (`ProgramStepper`), or a
    differential-algebraic system (dae/stepper.mojo). The loop, the events, the times of t_eval and the record are the loop's
    own, for both. `r_at`: the equations' scratch, IV_FUN_SLOTS and IV_JAC_SLOTS words (`ivp_fun_scratch`); `e_at`: the
    events'."""

    @staticmethod
    def load(prm: FPtr, spec: IPtr, n: Int, ne: Int, ws: FPtr, r_at: Int, e_at: Int):
        """args' numbers into the programs' own input words: once a state."""
        ...

    @staticmethod
    def start(mut o: PkOde, y0: FPtr, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int, span: Float32):
        """The method at time 0 on the state ws[o.y ..], which is y0's first n words."""
        ...

    @staticmethod
    def step(mut o: PkOde, ws: FPtr, iw: IPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int, bound: Float32) -> Int:
        """One accepted step, never past `bound`: PK_ODE_OK or why none could be taken."""
        ...

    @staticmethod
    def prepare(mut o: PkOde, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int):
        """What the interpolant of the last step needs beyond the step."""
        ...

    @staticmethod
    def keep(o: PkOde, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int, moved: Bool, tl: Float32, y_at: Int, row: FPtr):
        """The IV_DENSE words of the last step's row of the record, behind its time and state."""
        ...


struct ProgramStepper[M: Int, OWN: Bool](IvpStepper):
    """solve_ivp's: `ProgramField` by the method M. OWN: IV_CONTROL."""

    comptime Field = ProgramField[Self.M == IVP_METHOD_LSODA or Self.M == IVP_METHOD_VODE, Self.OWN]

    @staticmethod
    @always_inline
    def load(prm: FPtr, spec: IPtr, n: Int, ne: Int, ws: FPtr, r_at: Int, e_at: Int):
        _args[Self.M](prm, spec, n, ne, ws, r_at, e_at)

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
        ds_keep[Self.M](o, ws, prm, pb, moved, tl, y_at, row)


def stepper_problem[M: Int, S: IvpStepper](y0: FPtr, prm: FPtr, spec: IPtr, ws: FPtr, iw: IPtr, yev: FPtr, rec: FPtr,
                                           start: Bool, fresh: Bool):
    """One state's next steps of the equations S by the method M: at most IV_STEPS of them. Every pointer but `prm` and
    `spec`, the call's own words, is this state's: y0 (n words, or 2 n with IV_PAIR), its workspace (`ivp_words`, `ivp_ints`), the
    states at t_eval (nt x n) and its record. `start`: begin at (t0, y0); `fresh`: the caller has taken the record of the last
    call."""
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
    var o = ivs_layout[M](n, _FS_LEN, IN_LEN, prm[unsafe_offset=IC_RTOL], prm[unsafe_offset=IC_MAX_STEP], prm[unsafe_offset=IC_FIRST_STEP])
    o.jac_const = Int(spec[unsafe_offset=IV_JAC_FORM]) == IVJ_CONSTANT
    if start:
        for k in range(ivp_ints(M, n, ne)):
            iw[unsafe_offset=k] = Int32(0)  # IVP_RUNNING, nothing recorded, no event seen
        S.load(prm, spec, n, ne, ws, r_at, e_at)
        for i in range(n):
            ws[unsafe_offset=o.y + i] = y0[unsafe_offset=i]
        S.start(o, y0, ws, prm, pb, spec, r_at, span)
        if o.jac_const:
            o.njev = 0  # scipy counts no evaluation of a constant matrix
        if ne > 0:
            _event_values(prm, spec, n, ne, ws, e_at, o.y, Float32(0), g_at)
    else:
        if fresh:
            iw[unsafe_offset=IN_STEPS] = Int32(0)
            iw[unsafe_offset=IN_HITS] = Int32(0)
            if Int(iw[unsafe_offset=IN_STATE]) == IVP_FULL:
                iw[unsafe_offset=IN_STATE] = Int32(IVP_RUNNING)
        if Int(iw[unsafe_offset=IN_STATE]) != IVP_RUNNING:
            return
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
        if spec[unsafe_offset=IV_PAST] != Int32(0):  # an ode object's numbers may be others than at its last call
            S.load(prm, spec, n, ne, ws, r_at, e_at)
    var bound = _FAR if spec[unsafe_offset=IV_PAST] != Int32(0) else span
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
    while left > 0:  # driver-loop: over the accepted steps of one launch
        if (record and rows >= cap) or (ne > 0 and hits + ne > room):
            state = IVP_FULL
            break
        left -= 1
        var moved = o.t < span  # else t0 == tf: scipy's one step of length zero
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
                            var before = times[unsafe_offset=reached] <= o.t
                            for i in range(n):
                                yev[unsafe_offset=reached * (n + notes) + i] = ws[unsafe_offset=o.y + i]
                            lsoda_answered(o, ws, yev.unsafe_offset(reached * (n + notes) + n), notes > 0)
                            reached += 1
                            if not before:
                                break
                break
        var ready = False  # the interpolant's own evaluations are done (once a step that needs them)
        var tl = o.t       # the time and the state the step ends at: a terminal event moves both back
        var y_at = o.y
        var ended = False
        if ne > 0:
            _event_values(prm, spec, n, ne, ws, e_at, o.y, tl, new_at)
            var active = 0
            for e in range(ne):
                if stepper_crossed(ws[unsafe_offset=g_at + e], ws[unsafe_offset=new_at + e], signs[unsafe_offset=e]):
                    iw[unsafe_offset=hit_at + active] = Int32(e)
                    active += 1
                    iw[unsafe_offset=count_at + e] += Int32(1)
                    var limit = word_int(limits[unsafe_offset=e])
                    if limit > 0 and Int(iw[unsafe_offset=count_at + e]) >= limit:
                        ended = True
            if active > 0:
                if moved:
                    S.prepare(o, ws, prm, pb, spec, r_at)
                    ready = True
                var event = _EventFn[M](o, ws, prm, spec, e_at, yr_at, probe_at, ne)
                for a in range(active):
                    event.which = Int(iw[unsafe_offset=hit_at + a])
                    event.ga = ws[unsafe_offset=g_at + event.which]
                    event.gb = ws[unsafe_offset=new_at + event.which]
                    root_brent[_EventFn[M], False](event, o.t_old, o.t, _EVENT_XTOL, Float32(0), _EVENT_MAXITER,
                                                   ws.unsafe_offset(rr_at))
                    ws[unsafe_offset=root_at + a] = ws[unsafe_offset=rr_at + RR_X]
                if ended:
                    active = _until_terminal(ws, root_at, iw, hit_at, count_at, limits, active)
                for a in range(active):
                    var row = hits_at + hits * (2 + n)
                    rec[unsafe_offset=row] = int_word(Int(iw[unsafe_offset=hit_at + a]))
                    rec[unsafe_offset=row + 1] = ws[unsafe_offset=root_at + a]
                    ivs_eval[M](o, ws, prm, pb, ws[unsafe_offset=root_at + a], rec, row + 2)
                    hits += 1
                if ended:
                    tl = ws[unsafe_offset=root_at + active - 1]
                    y_at = yr_at
                    ivs_eval[M](o, ws, prm, pb, tl, ws, yr_at)
            for e in range(ne):
                ws[unsafe_offset=g_at + e] = ws[unsafe_offset=new_at + e]
        if record:
            var row = rows * wide
            rec[unsafe_offset=row] = tl
            for i in range(n):
                rec[unsafe_offset=row + 1 + i] = ws[unsafe_offset=y_at + i]
            comptime if M != IVP_METHOD_VODE:  # (solve_ivp has no VODE)
                if dense > 0:
                    if moved and not ready:
                        S.prepare(o, ws, prm, pb, spec, r_at)
                        ready = True
                    S.keep(o, ws, prm, pb, spec, r_at, moved, tl, y_at, rec.unsafe_offset(row + 1 + n))
            rows += 1
        while reached < nt and times[unsafe_offset=reached] <= tl:  # driver-loop: over the times of t_eval inside the step
            if moved and not ready:
                S.prepare(o, ws, prm, pb, spec, r_at)
                ready = True
            comptime if M == IVP_METHOD_LSODA:
                var notes = Int(spec[unsafe_offset=IV_NOTES])
                ivs_eval[M](o, ws, prm, pb, times[unsafe_offset=reached], yev, reached * (n + notes))
                lsoda_answered(o, ws, yev.unsafe_offset(reached * (n + notes) + n), notes > 0)
            else:
                ivs_eval[M](o, ws, prm, pb, times[unsafe_offset=reached], yev, reached * n)
            reached += 1
        if ended:
            state = IVP_EVENT
            break
        if not (o.t < span):
            state = IVP_FINISHED
            break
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
