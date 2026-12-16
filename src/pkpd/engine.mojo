# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The dosing-event engine of one subject (lane pk-ode-1): NONMEM-style records in, the amount in every compartment at
every record out. One engine, five propagators chosen at compile time (`METHOD`):

    PK_METHOD_ANALYTIC3 (0)  closed-form three-compartment model (pkpd/linear3_bodies.mojo), IV or oral route
    PK_METHOD_EXPM      (1)  any linear system dx/dt = K x + r, exact through the matrix exponential
                             (pkpd/expm_bodies.mojo `pk_expm_affine`, one exponential per interval)
    PK_METHOD_RK45      (2)  K plus the term catalogue (pkpd/rhs_bodies.mojo), Dormand-Prince 5(4)
    PK_METHOD_BDF       (3)  the same right-hand side, variable-order BDF with the analytic Jacobian
    PK_METHOD_MODAL     (4)  a closed-form linear model whose state is held by the caller in modal form, through the
                             `PkModalState` trait (lane pkpd-unify-1: the population estimator's catalogue, nlme/pk.mojo
                             `PkModal`, carries jets over the structural parameters; the events are this engine's)

ONE ENGINE (lane pkpd-unify-1). The population estimator (nlme/) had its own superposition of every earlier dose at
every observation; it now runs this engine: `pk_engine_begin`, then `pk_record_read` / `pk_record_before` /
`pk_record_after` per row, the same three steps `pk_subject_run` takes for every row. The record words are read at
the caller's strides (`RFS`, `RIS`: comptime, the first four words of each row are this engine's), and `VALIDATE`
(comptime) skips the row checks for a caller whose rows were admitted once per fit (nlme/records.mojo). The four
workspace propagators instantiate with `PkNoModal`, whose methods are never called (every call sits under
`comptime if METHOD == PK_METHOD_MODAL`), so their code is what it was.

RECORDS (one subject's rows contiguous, times non-decreasing, as NONMEM requires): float32 words per row TIME, AMT,
RATE, II; int32 words per row EVID, CMT, SS, ADDL.
- EVID 0 observation, 2 other event: the state at TIME is written; nothing changes.
- EVID 1 dose: AMT into compartment CMT (1-based; 0 means compartment 1, NONMEM's default dose compartment).
  RATE 0 bolus; RATE > 0 zero-order infusion at RATE (bioavailability scales the duration, as NONMEM); RATE -1 the
  subject's modelled rate R_CMT; RATE -2 the subject's modelled duration D_CMT. ADDL additional doses every II.
  SS 1: the system is reset and placed at the steady state of the regimen (dose every II) just before this dose;
  SS 2: that steady state is added to the current state (superposition: linear systems; with a lag time it is
  refused, `PK_ERR_SS2_LAG`).
- EVID 3 reset (every amount zero, every infusion and pending dose cancelled); EVID 4 reset, then the dose.
Per subject and per compartment: bioavailability F, lag time ALAG (a dose arrives at TIME + ALAG), modelled rate R,
modelled duration D. Every row's output is the state at its TIME BEFORE its own action; an observation sees the
doses of earlier rows at the same time, and doses that ARRIVE (lag, ADDL) exactly at an observation's time are given
after that observation (the trough convention). Observation and event times are hit exactly: an event is a
breakpoint of every integrator, and an observation is either a breakpoint too (`dense` off) or read from the
step's dense output at exactly its time (`dense` on).

Steady state: closed form for the analytic and modal models (pkpd/linear3_bodies.mojo `pk3_ss_state`, the modal
state's `modal_ss`); for the expm and ODE propagators, repeated dosing intervals from zero until two successive
pre-dose states agree to ss_atol + ss_rtol |x| in every compartment (at most max_ss_iter intervals, else `PK_ERR_SS`),
infusions longer than II included.

Status words (per subject): 0 ok, then the first failure: PK_ERR_RECORD (a malformed row), PK_ERR_RATE (a modelled
rate or duration not positive), PK_ERR_DEGENERATE, PK_ERR_MAX_STEPS, PK_ERR_TOO_SMALL, PK_ERR_NONFINITE, PK_ERR_SS,
PK_ERR_QUEUE (more than PK_STREAMS_MAX running infusions or PK_PENDING_MAX pending dose series), PK_ERR_SINGULAR,
PK_ERR_SS2_LAG, PK_ERR_PARAMS; with the row index where it occurred. The door raises by name.
"""
from pkpd.bodies import FPtr, IPtr, pk_a, pk_m, pk_q, pk_s, pk_fma, pk_abs, pk_finite, pk_inf, pk_min
from pkpd.codes import (
    PK_MMAX, PK_METHOD_ANALYTIC3, PK_METHOD_EXPM, PK_METHOD_RK45, PK_METHOD_BDF, PK_METHOD_MODAL, PK_OK, PK_ERR_RECORD,
    PK_ERR_RATE, PK_ERR_DEGENERATE, PK_ERR_MAX_STEPS, PK_ERR_TOO_SMALL, PK_ERR_NONFINITE, PK_ERR_SS, PK_ERR_QUEUE,
    PK_ERR_SINGULAR, PK_ERR_SS2_LAG, PK_ERR_PARAMS, PK_STAT_WORDS, PK_REC_F, PK_REC_I, PK_ROUTE_IV, PK_ROUTE_ORAL,
    PK_EXPM_OK, PK_EXPM_SINGULAR,
)
from pkpd.linear3_bodies import (
    PK3_OK, pk3_states, pk3_ws_words, pk3_setup, pk3_advance, pk3_ss_state, pk3_overlap,
)
from pkpd.expm_bodies import pk_expm_ws_words, pk_expm_affine
from pkpd.ode_bodies import (
    PK_ODE_OK, PkOde, pk_ode_ws_words, pk_ode_layout, pk_ode_begin, pk_ode_step,
    pk_ode_eval, pk_ode_local,
)
from pkpd.rhs_bodies import pk_jac_constant


comptime PK_STREAMS_MAX = 32
comptime PK_PENDING_MAX = 32
comptime _SW = 3  # stream words: rate, end, compartment
comptime _PW = 8  # pending words: base, ii, amt, rate, compartment, k, kmax, seq


@fieldwise_init
struct PkOptions(Copyable, Movable):
    """The options every subject of one call shares."""
    var route: Int
    var n: Int
    var dense: Bool
    var rtol: Float32
    var atol: Float32
    var max_step: Float32
    var first_step: Float32
    var max_steps: Int
    var ss_rtol: Float32
    var ss_atol: Float32
    var max_ss_iter: Int


trait PkModalState(Movable):
    """The state of the modal propagator (PK_METHOD_MODAL), held by the caller: the engine decides WHEN (every
    event, row, infusion start and end, pending dose, reset and steady state) and calls these to say WHAT happens to
    the state. Compartments are 0-based; `famt` is the bioavailable amount; the running infusion rates per
    compartment are ws[rb .. rb + n) during an `modal_advance`."""

    def modal_bolus(mut self, c: Int, famt: Float32):
        """A bolus of famt into compartment c."""
        ...

    def modal_advance(mut self, d: Float32, ws: FPtr, rb: Int, n: Int):
        """The state d (> 0) later, under the constant infusion rates ws[rb + c]."""
        ...

    def modal_reset(mut self):
        """Every amount zero."""
        ...

    def modal_ss(mut self, c: Int, u: Float32, ii: Float32, dur: Float32, bolus: Bool):
        """The state becomes the pre-dose steady state of the regimen repeated every ii into compartment c: bolus
        amount u, or rate u lasting dur (the running earlier infusions are the engine's streams)."""
        ...

    def modal_save(mut self):
        """Keep the current state (SS=2: the steady state is added to it)."""
        ...

    def modal_add_saved(mut self):
        """state += the kept state."""
        ...


@fieldwise_init
struct PkNoModal(PkModalState):
    """The four workspace propagators keep their state in the workspace: nothing here is ever called."""

    def modal_bolus(mut self, c: Int, famt: Float32):
        pass

    def modal_advance(mut self, d: Float32, ws: FPtr, rb: Int, n: Int):
        pass

    def modal_reset(mut self):
        pass

    def modal_ss(mut self, c: Int, u: Float32, ii: Float32, dur: Float32, bolus: Bool):
        pass

    def modal_save(mut self):
        pass

    def modal_add_saved(mut self):
        pass


def pk_engine_words(method: Int, route: Int, n: Int) -> Int:
    """Float32 workspace words of one subject."""
    var base = 4 * n + 2 * PK_MMAX + PK_STREAMS_MAX * _SW * 2 + PK_PENDING_MAX * _PW
    if method == PK_METHOD_ANALYTIC3:
        return base + pk3_ws_words(route)
    if method == PK_METHOD_EXPM:
        return base + pk_expm_ws_words(n + 1) + (n + 1) * (n + 1)
    if method == PK_METHOD_MODAL:
        return base  # the modal state is the caller's
    return base + pk_ode_ws_words(method, n)


@fieldwise_init
struct PkEng(Copyable, Movable):
    var n: Int
    var x: Int
    var r: Int
    var v0: Int
    var v1: Int
    var xs: Int
    var st: Int
    var sv: Int
    var pq: Int
    var prop: Int
    var mat: Int
    var ns: Int
    var nsv: Int
    var npq: Int
    var seq: Int
    var t_cur: Float32
    var t_last: Float32
    var next_stop: Int
    var r_end: Int
    var ss_mode: Bool
    var ss_end: Float32
    var dense: Bool
    var ode: PkOde


def _layout[METHOD: Int](opt: PkOptions, wb: Int, pivb: Int) -> PkEng:
    var n = opt.n
    var x = wb
    var r = x + n
    var v0 = r + n
    var v1 = v0 + 2 * PK_MMAX
    var xs = v1 + n
    var st = xs + n
    var sv = st + PK_STREAMS_MAX * _SW
    var pq = sv + PK_STREAMS_MAX * _SW
    var prop = pq + PK_PENDING_MAX * _PW
    var mat = prop
    comptime if METHOD == PK_METHOD_EXPM:
        mat = prop + pk_expm_ws_words(n + 1)
    var ode = pk_ode_layout(METHOD, n, prop, pivb, opt.rtol, opt.atol, opt.max_step, opt.first_step, opt.max_steps)
    comptime if METHOD == PK_METHOD_RK45 or METHOD == PK_METHOD_BDF:
        x = ode.y  # the solver's current state IS the subject's state
    return PkEng(n, x, r, v0, v1, xs, st, sv, pq, prop, mat, 0, 0, 0, 0, Float32(0), Float32(0), 0, 0, False,
                 Float32(0), opt.dense, ode^)


# ---------------------------------------------------------------- streams and pending doses
def _rates(e: PkEng, ws: FPtr):
    """r = the summed rate of the running infusions per compartment (streams in their start order)."""
    for i in range(e.n):
        ws[e.r + i] = Float32(0)
    for s in range(e.ns):
        var c = Int(ws[e.st + s * _SW + 2])
        ws[e.r + c] = pk_a(ws[e.r + c], ws[e.st + s * _SW])


@always_inline
def _pending_time(ws: FPtr, at: Int) -> Float32:
    return pk_fma(ws[at + 5], ws[at + 1], ws[at])


def _next_event(e: PkEng, ws: FPtr, use_pending: Bool) -> Float32:
    var te = pk_inf()
    for s in range(e.ns):
        te = pk_min(te, ws[e.st + s * _SW + 1])
    if use_pending:
        for p in range(e.npq):
            te = pk_min(te, _pending_time(ws, e.pq + p * _PW))
    return te


def _push_stream(mut e: PkEng, ws: FPtr, rate: Float32, end: Float32, c: Int) -> Int:
    if e.ns >= PK_STREAMS_MAX:
        return PK_ERR_QUEUE
    var at = e.st + e.ns * _SW
    ws[at] = rate
    ws[at + 1] = end
    ws[at + 2] = Float32(c)
    e.ns += 1
    return PK_OK


def _push_pending(mut e: PkEng, ws: FPtr, base: Float32, ii: Float32, amt: Float32, rate: Float32, c: Int, k: Int,
                  kmax: Int) -> Int:
    if k > kmax:
        return PK_OK
    if e.npq >= PK_PENDING_MAX:
        return PK_ERR_QUEUE
    var at = e.pq + e.npq * _PW
    ws[at] = base
    ws[at + 1] = ii
    ws[at + 2] = amt
    ws[at + 3] = rate
    ws[at + 4] = Float32(c)
    ws[at + 5] = Float32(k)
    ws[at + 6] = Float32(kmax)
    ws[at + 7] = Float32(e.seq)
    e.seq += 1
    e.npq += 1
    return PK_OK


def _drop_streams_ended(mut e: PkEng, ws: FPtr, t: Float32):
    """Remove the infusions whose end is at or before t, keeping the others in order."""
    var keep = 0
    for s in range(e.ns):
        if ws[e.st + s * _SW + 1] > t:
            if keep != s:
                for w in range(_SW):
                    ws[e.st + keep * _SW + w] = ws[e.st + s * _SW + w]
            keep += 1
    e.ns = keep


def _infusion(n: Int, dmod: FPtr, db: Int, amt: Float32, rate: Float32, c: Int, mut r_out: Float32,
              mut d_out: Float32) -> Int:
    """The rate and duration of an infusion dose (RATE > 0, -1 or -2), bioavailability applied."""
    var f = dmod[db + c]
    var famt = pk_m(f, amt)
    if rate > Float32(0):
        r_out = rate
        d_out = pk_q(famt, rate)
        return PK_OK
    if rate == Float32(-1.0):
        var rr = dmod[db + 2 * n + c]
        if not (rr > Float32(0)):
            return PK_ERR_RATE
        r_out = rr
        d_out = pk_q(famt, rr)
        return PK_OK
    if rate == Float32(-2.0):
        var dd = dmod[db + 3 * n + c]
        if not (dd > Float32(0)):
            return PK_ERR_RATE
        r_out = pk_q(famt, dd)
        d_out = dd
        return PK_OK
    return PK_ERR_RATE


def _start_dose[METHOD: Int, St: PkModalState](mut e: PkEng, mut st: St, ws: FPtr, dmod: FPtr, db: Int, t: Float32,
                                               amt: Float32, rate: Float32, c: Int) -> Int:
    """A dose arriving now: a bolus into x, or a new infusion stream."""
    if rate == Float32(0):
        comptime if METHOD == PK_METHOD_MODAL:
            st.modal_bolus(c, pk_m(dmod[db + c], amt))
        else:
            ws[e.x + c] = pk_fma(dmod[db + c], amt, ws[e.x + c])
        return PK_OK
    var rr = Float32(0)
    var dd = Float32(0)
    var status = _infusion(e.n, dmod, db, amt, rate, c, rr, dd)
    if status != PK_OK:
        return status
    if dd > Float32(0):
        return _push_stream(e, ws, rr, pk_a(t, dd), c)
    return PK_OK


# ---------------------------------------------------------------- the propagator
def _horizon[RFS: Int, RIS: Int](e: PkEng, ws: FPtr, rf: FPtr, ri: IPtr) -> Float32:
    """The next discontinuity after t_cur: an infusion end, a pending dose, the next stopping row (every row when
    dense output is off, every non-observation row when it is on), else the subject's last row time; inside a
    steady-state iteration the next infusion end or the interval's end."""
    if e.ss_mode:
        var te = pk_min(e.ss_end, _next_event(e, ws, False))
        return te if te > e.t_cur else e.t_cur
    var h = pk_inf()
    for s in range(e.ns):
        var te = ws[e.st + s * _SW + 1]
        if te > e.t_cur:
            h = pk_min(h, te)
    for p in range(e.npq):
        var te = _pending_time(ws, e.pq + p * _PW)
        if te > e.t_cur:
            h = pk_min(h, te)
    var stop = e.next_stop
    while stop < e.r_end:  # driver-loop: over the rows at t_cur (the cursor only moves forward over one subject's rows)
        var ts = rf[stop * RFS]
        var ev = Int(ri[stop * RIS])
        if ts > e.t_cur and (not e.dense or (ev != 0 and ev != 2)):
            h = pk_min(h, ts)
            break
        stop += 1
    if not pk_finite(h):
        h = e.t_last
    return h if h > e.t_cur else e.t_cur


def _restart[METHOD: Int, RFS: Int, RIS: Int](mut e: PkEng, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, rf: FPtr,
                                              ri: IPtr):
    """The input changed or the state jumped at t_cur: an ODE solver starts a new piece."""
    comptime if METHOD == PK_METHOD_RK45 or METHOD == PK_METHOD_BDF:
        var bound = _horizon[RFS, RIS](e, ws, rf, ri)
        pk_ode_begin(e.ode, ws, prm, pb, spec, e.r, e.t_cur, bound)


def _prop_to[METHOD: Int, St: PkModalState](mut e: PkEng, mut st: St, ws: FPtr, piv: IPtr, prm: FPtr, pb: Int,
                                            spec: IPtr, route: Int, tt: Float32, bound: Float32, dst: FPtr, db: Int,
                                            want: Bool) -> Int:
    """Bring the subject to time tt (never stepping past `bound`); with `want`, write the state at tt to dst[db..]
    (the modal state is the caller's: it is read there, nothing is written)."""
    var n = e.n
    comptime if METHOD == PK_METHOD_ANALYTIC3 or METHOD == PK_METHOD_EXPM or METHOD == PK_METHOD_MODAL:
        var d = pk_s(tt, e.t_cur)
        if d > Float32(0):
            comptime if METHOD == PK_METHOD_ANALYTIC3:
                pk3_advance(route, ws, e.prop, ws, e.x, ws, e.r, d, ws, e.v0)
            else:
                comptime if METHOD == PK_METHOD_MODAL:
                    st.modal_advance(d, ws, e.r, n)
                else:
                    var status = pk_expm_affine(ws, e.prop, piv, e.ode.piv, n, prm, pb, ws, e.r, d, ws, e.x, ws, e.v1,
                                                ws, e.mat)
                    if status != PK_EXPM_OK:
                        return PK_ERR_SINGULAR if status == PK_EXPM_SINGULAR else PK_ERR_NONFINITE
                    for i in range(n):
                        ws[e.x + i] = ws[e.v1 + i]
            e.t_cur = tt
        comptime if METHOD != PK_METHOD_MODAL:
            if want:
                for i in range(n):
                    dst[db + i] = ws[e.x + i]
        return PK_OK
    else:
        # the stop and the bound in the piece's time (the steps run from 0 at its start), converted once
        var tl = pk_ode_local(e.ode, tt)
        var bl = pk_ode_local(e.ode, bound)
        while e.ode.t < tl:  # driver-loop: over the accepted steps of one subject (capped by max_steps)
            var status = pk_ode_step(e.ode, ws, piv, prm, pb, spec, e.r, bl)
            if status != PK_ODE_OK:
                return status
        e.t_cur = tt
        if want:
            pk_ode_eval(e.ode, ws, tt, dst, db)
        return PK_OK


def _apply_pending[METHOD: Int, St: PkModalState](mut e: PkEng, mut st: St, ws: FPtr, dmod: FPtr, db: Int,
                                                  te: Float32) -> Int:
    """Every pending dose due at or before te, in (time, sequence) order."""
    while True:  # driver-loop: over the doses due now (each removes or advances one pending series)
        var best = -1
        var bt = Float32(0)
        var bs = Float32(0)
        for p in range(e.npq):
            var at = e.pq + p * _PW
            var tp = _pending_time(ws, at)
            if tp <= te and (best < 0 or tp < bt or (tp == bt and ws[at + 7] < bs)):
                best = p
                bt = tp
                bs = ws[at + 7]
        if best < 0:
            return PK_OK
        var at = e.pq + best * _PW
        var status = _start_dose[METHOD, St](e, st, ws, dmod, db, te, ws[at + 2], ws[at + 3], Int(ws[at + 4]))
        if status != PK_OK:
            return status
        var k = Int(ws[at + 5]) + 1
        if k > Int(ws[at + 6]):
            for p in range(best, e.npq - 1):
                for w in range(_PW):
                    ws[e.pq + p * _PW + w] = ws[e.pq + (p + 1) * _PW + w]
            e.npq -= 1
        else:
            ws[at + 5] = Float32(k)
            ws[at + 7] = Float32(e.seq)
            e.seq += 1
    return PK_OK  # not reached: the loop returns


def _advance[METHOD: Int, St: PkModalState, RFS: Int, RIS: Int](
    mut e: PkEng, mut st: St, ws: FPtr, piv: IPtr, prm: FPtr, pb: Int, spec: IPtr, dmod: FPtr, db: Int, rf: FPtr,
    ri: IPtr, route: Int, tt: Float32, inclusive: Bool
) -> Int:
    """Process every infusion end and pending dose before tt (also at tt when `inclusive`), integrating to each."""
    var use_pending = not e.ss_mode
    while True:  # driver-loop: over the events of one subject before tt
        var te = _next_event(e, ws, use_pending)
        if not (te < tt or (inclusive and te <= tt)):
            return PK_OK
        if te < e.t_cur:
            te = e.t_cur
        var status = _prop_to[METHOD, St](e, st, ws, piv, prm, pb, spec, route, te, te, ws, 0, False)
        if status != PK_OK:
            return status
        _drop_streams_ended(e, ws, te)
        if use_pending:
            status = _apply_pending[METHOD, St](e, st, ws, dmod, db, te)
            if status != PK_OK:
                return status
        _rates(e, ws)
        _restart[METHOD, RFS, RIS](e, ws, prm, pb, spec, rf, ri)
    return PK_OK  # not reached: the loop returns


def _reset[METHOD: Int, St: PkModalState](mut e: PkEng, mut st: St, ws: FPtr):
    comptime if METHOD == PK_METHOD_MODAL:
        st.modal_reset()
        for i in range(e.n):
            ws[e.r + i] = Float32(0)
    else:
        for i in range(e.n):
            ws[e.x + i] = Float32(0)
            ws[e.r + i] = Float32(0)
    e.ns = 0
    e.npq = 0


# ---------------------------------------------------------------- steady state
def _ss_numeric[METHOD: Int, St: PkModalState, RFS: Int, RIS: Int](
    mut e: PkEng, mut st: St, ws: FPtr, piv: IPtr, prm: FPtr, pb: Int, spec: IPtr, dmod: FPtr, db: Int, rf: FPtr,
    ri: IPtr, opt: PkOptions, amt: Float32, rate: Float32, ii: Float32, c: Int
) -> Int:
    """The pre-dose periodic state by repeated intervals from zero, in local time (arrival at 0). On return x holds
    it and the streams hold the earlier infusions still running, with local end times. (Workspace propagators only:
    the closed-form ones have their steady state in closed form.)"""
    var n = e.n
    for i in range(n):
        ws[e.x + i] = Float32(0)
    e.ns = 0
    e.ss_mode = True
    e.ss_end = ii
    var converged = False
    # smoke2-pharm, 2026-11-30: the previous pre-dose state is kept in v0 (unused by these propagators; was v1, which
    # the expm propagator `_prop_to` writes its result into, so every interval compared the new state with itself
    # and the iteration stopped after ONE interval: test_pmx_numerics steady_state_closed_form_and_iterated)
    for _ in range(opt.max_ss_iter):  # driver-loop: over the steady-state intervals of one subject
        for i in range(n):
            ws[e.v0 + i] = ws[e.x + i]
        e.t_cur = Float32(0)
        _drop_streams_ended(e, ws, Float32(0))
        var status = _start_dose[METHOD, St](e, st, ws, dmod, db, Float32(0), amt, rate, c)
        if status != PK_OK:
            e.ss_mode = False
            return status
        _rates(e, ws)
        _restart[METHOD, RFS, RIS](e, ws, prm, pb, spec, rf, ri)
        status = _advance[METHOD, St, RFS, RIS](e, st, ws, piv, prm, pb, spec, dmod, db, rf, ri, opt.route, ii, False)
        if status == PK_OK:
            status = _prop_to[METHOD, St](e, st, ws, piv, prm, pb, spec, opt.route, ii, ii, ws, 0, False)
        if status != PK_OK:
            e.ss_mode = False
            return status
        for s in range(e.ns):
            ws[e.st + s * _SW + 1] = pk_s(ws[e.st + s * _SW + 1], ii)
        converged = True
        for i in range(n):
            var tol = pk_fma(opt.ss_rtol, pk_abs(ws[e.x + i]), opt.ss_atol)
            if not (pk_abs(pk_s(ws[e.x + i], ws[e.v0 + i])) <= tol):
                converged = False
        if converged:
            break
    e.ss_mode = False
    _drop_streams_ended(e, ws, Float32(0))
    return PK_OK if converged else PK_ERR_SS


def _ss_dose[METHOD: Int, St: PkModalState, RFS: Int, RIS: Int](
    mut e: PkEng, mut st: St, ws: FPtr, piv: IPtr, prm: FPtr, pb: Int, spec: IPtr, dmod: FPtr, db: Int, rf: FPtr,
    ri: IPtr, opt: PkOptions, t: Float32, amt: Float32, rate: Float32, ii: Float32, c: Int, ss: Int, addl: Int
) -> Int:
    var n = e.n
    var alag = dmod[db + n + c]
    if ss == 2 and alag > Float32(0):
        return PK_ERR_SS2_LAG
    if ss == 1:
        _reset[METHOD, St](e, st, ws)
    else:
        comptime if METHOD == PK_METHOD_MODAL:
            st.modal_save()
        else:
            for i in range(n):
                ws[e.xs + i] = ws[e.x + i]
        for w in range(e.ns * _SW):
            ws[e.sv + w] = ws[e.st + w]
        e.nsv = e.ns
        e.ns = 0
    var status = PK_OK
    comptime if METHOD == PK_METHOD_ANALYTIC3 or METHOD == PK_METHOD_MODAL:
        var bolus = rate == Float32(0)
        var rr = Float32(0)
        var dd = Float32(0)
        if not bolus:
            status = _infusion(n, dmod, db, amt, rate, c, rr, dd)
            if status != PK_OK:
                return status
        comptime if METHOD == PK_METHOD_MODAL:
            st.modal_ss(c, pk_m(dmod[db + c], amt) if bolus else rr, ii, dd, bolus)
        else:
            for i in range(n):
                ws[e.v1 + i] = Float32(0)
            ws[e.v1 + c] = pk_m(dmod[db + c], amt) if bolus else rr
            pk3_ss_state(opt.route, ws, e.prop, ws, e.v1, ii, dd, bolus, ws, e.x, ws, e.v0)
        e.ns = 0
        if not bolus:
            var m = pk3_overlap(ii, dd)
            for k in range(1, m + 1):
                status = _push_stream(e, ws, rr, pk_s(dd, pk_m(Float32(k), ii)), c)
                if status != PK_OK:
                    return status
    else:
        status = _ss_numeric[METHOD, St, RFS, RIS](e, st, ws, piv, prm, pb, spec, dmod, db, rf, ri, opt, amt, rate,
                                                    ii, c)
        if status != PK_OK:
            return status
    # place the periodic regime: the first dose of the placed cycle at t0 = TIME + ALAG - J II <= TIME
    var jj = 0
    if alag > Float32(0):
        jj = Int(pk_q(alag, ii)) + 1
    var t0 = pk_s(pk_a(t, alag), pk_m(Float32(jj), ii))
    for s in range(e.ns):
        ws[e.st + s * _SW + 1] = pk_a(ws[e.st + s * _SW + 1], t0)
    if ss == 2:
        comptime if METHOD == PK_METHOD_MODAL:
            st.modal_add_saved()
        else:
            for i in range(n):
                ws[e.x + i] = pk_a(ws[e.xs + i], ws[e.x + i])
        for s in range(e.nsv):
            var at = e.sv + s * _SW
            status = _push_stream(e, ws, ws[at], ws[at + 1], Int(ws[at + 2]))
            if status != PK_OK:
                return status
    e.t_cur = t0
    status = _start_dose[METHOD, St](e, st, ws, dmod, db, t0, amt, rate, c)
    if status != PK_OK:
        return status
    return _push_pending(e, ws, t0, ii, amt, rate, c, 1, jj + addl)


# ---------------------------------------------------------------- one row
@fieldwise_init
struct PkRec(ImplicitlyCopyable, Movable):
    """One row's words, read once (`pk_record_read`) and used by both steps of the row."""
    var t: Float32
    var amt: Float32
    var rate: Float32
    var ii: Float32
    var evid: Int
    var cmt: Int
    var ss: Int
    var addl: Int
    var c: Int          # the 0-based compartment (CMT 0 is compartment 1)
    var is_obs: Bool    # EVID 0 or 2
    var is_dose: Bool   # EVID 1 or 4


@always_inline
def pk_record_read[RFS: Int, RIS: Int](rf: FPtr, ri: IPtr, rec: Int) -> PkRec:
    """Row rec's words at the caller's strides (the first four words of each row are TIME, AMT, RATE, II and EVID,
    CMT, SS, ADDL)."""
    var evid = Int(ri[rec * RIS])
    var cmt = Int(ri[rec * RIS + 1])
    return PkRec(rf[rec * RFS], rf[rec * RFS + 1], rf[rec * RFS + 2], rf[rec * RFS + 3], evid, cmt,
                 Int(ri[rec * RIS + 2]), Int(ri[rec * RIS + 3]), cmt - 1 if cmt > 0 else 0, evid == 0 or evid == 2,
                 evid == 1 or evid == 4)


def pk_engine_begin[METHOD: Int, RFS: Int](opt: PkOptions, wb: Int, pivb: Int, rf: FPtr, r0: Int, r1: Int) -> PkEng:
    """The engine of one subject's rows [r0, r1) (r1 > r0) laid out at workspace offset wb, at the first row's time."""
    var e = _layout[METHOD](opt, wb, pivb)
    e.r_end = r1
    e.next_stop = r0
    e.t_cur = rf[r0 * RFS]
    e.t_last = rf[(r1 - 1) * RFS]
    return e^


@always_inline
def pk_record_before[METHOD: Int, St: PkModalState, RFS: Int, RIS: Int, VALIDATE: Bool](
    mut e: PkEng, mut st: St, opt: PkOptions, ws: FPtr, piv: IPtr, prm: FPtr, pb: Int, spec: IPtr, dmod: FPtr,
    db: Int, rf: FPtr, ri: IPtr, r1: Int, rec: Int, d: PkRec, mut t_prev: Float32, dst: FPtr, ob: Int, want: Bool
) -> Int:
    """Row rec, first step: (with VALIDATE) the row's checks, then every event before its time and the state at its
    time, before its own action (written to dst[ob..] with `want`)."""
    var n = opt.n
    comptime if VALIDATE:
        if (not pk_finite(d.t) or d.t < t_prev or d.evid < 0 or d.evid > 4 or d.cmt < 0 or d.cmt > n or d.ss < 0
                or d.ss > 2 or d.addl < 0):
            return PK_ERR_RECORD
        if d.is_dose and (not pk_finite(d.amt) or not pk_finite(d.rate)
                          or ((d.ss > 0 or d.addl > 0) and not (d.ii > Float32(0)))):
            return PK_ERR_RECORD
    t_prev = d.t
    if e.next_stop <= rec:
        e.next_stop = rec + 1
    if opt.dense:
        while e.next_stop < r1:  # driver-loop: the stopping-row cursor, forward only over one subject's rows
            var ev = Int(ri[e.next_stop * RIS])
            if ev != 0 and ev != 2:
                break
            e.next_stop += 1
    var status = _advance[METHOD, St, RFS, RIS](e, st, ws, piv, prm, pb, spec, dmod, db, rf, ri, opt.route, d.t,
                                                False)
    if status == PK_OK:
        var bound = d.t
        if opt.dense and d.is_obs:
            bound = _horizon[RFS, RIS](e, ws, rf, ri)
            if bound < d.t:
                bound = d.t
        status = _prop_to[METHOD, St](e, st, ws, piv, prm, pb, spec, opt.route, d.t, bound, dst, ob, want)
    return status


@always_inline
def pk_record_after[METHOD: Int, St: PkModalState, RFS: Int, RIS: Int](
    mut e: PkEng, mut st: St, opt: PkOptions, ws: FPtr, piv: IPtr, prm: FPtr, pb: Int, spec: IPtr, dmod: FPtr,
    db: Int, rf: FPtr, ri: IPtr, d: PkRec
) -> Int:
    """Row rec, second step: its own action (the events due at its time, a reset, a dose, steady state, ADDL)."""
    var n = opt.n
    if d.is_obs:
        return PK_OK
    var c = d.c
    var status = _advance[METHOD, St, RFS, RIS](e, st, ws, piv, prm, pb, spec, dmod, db, rf, ri, opt.route, d.t,
                                                True)
    if status == PK_OK and (d.evid == 3 or d.evid == 4):
        _reset[METHOD, St](e, st, ws)
    if status == PK_OK and d.is_dose:
        if d.ss > 0:
            status = _ss_dose[METHOD, St, RFS, RIS](e, st, ws, piv, prm, pb, spec, dmod, db, rf, ri, opt, d.t, d.amt,
                                                    d.rate, d.ii, c, d.ss, d.addl)
        else:
            var alag = dmod[db + n + c]
            var k0 = 1
            if alag > Float32(0):
                k0 = 0
            else:
                status = _start_dose[METHOD, St](e, st, ws, dmod, db, d.t, d.amt, d.rate, c)
            if status == PK_OK:
                status = _push_pending(e, ws, pk_a(d.t, alag), d.ii, d.amt, d.rate, c, k0, d.addl)
    if status == PK_OK:
        _rates(e, ws)
        _restart[METHOD, RFS, RIS](e, ws, prm, pb, spec, rf, ri)
    return status


# ---------------------------------------------------------------- one subject
def pk_subject_run[METHOD: Int](opt: PkOptions, ws: FPtr, wb: Int, piv: IPtr, pivb: Int, prm: FPtr, pb: Int,
                                spec: IPtr, dmod: FPtr, db: Int, x0: FPtr, xb: Int, rf: FPtr, ri: IPtr, r0: Int,
                                r1: Int, dst: FPtr, stat: IPtr, sb: Int):
    """Simulate one subject's rows [r0, r1): the state at every row into dst[row * n ..], the statistics row into
    stat[sb .. sb + PK_STAT_WORDS)."""
    var n = opt.n
    stat[sb + 1] = Int32(-1)
    if r1 <= r0:
        stat[sb] = Int32(PK_OK)
        # the counters too (lane w70a-nan, 2026-12-14): the device column's stat buffer is a fresh uninitialised
        # device buffer and the host column's the caller's zero fill, so a word left unwritten here differed between
        # the columns (pharmadev be_suite, GPU job nvc1-0001, the same class)
        for w in range(2, PK_STAT_WORDS):  # small-loop(over the statistics row's counters)
            stat[sb + w] = Int32(0)
        return
    var e = pk_engine_begin[METHOD, PK_REC_F](opt, wb, pivb, rf, r0, r1)
    var nm = PkNoModal()
    var status = PK_OK
    var fail = -1
    comptime if METHOD == PK_METHOD_ANALYTIC3:
        var s3 = pk3_setup(prm, pb, opt.route, ws, e.prop)
        if s3 != PK3_OK:
            status = s3
            fail = r0
    comptime if METHOD == PK_METHOD_BDF:
        e.ode.jac_const = pk_jac_constant(spec)
    for i in range(n):
        # F >= 0, ALAG >= 0, finite initial amounts and dose modifiers (R and D are checked where a row uses them)
        if (not pk_finite(x0[xb + i]) or not (dmod[db + i] >= Float32(0)) or not pk_finite(dmod[db + i])
                or not (dmod[db + n + i] >= Float32(0)) or not pk_finite(dmod[db + n + i])):
            if status == PK_OK:
                status = PK_ERR_PARAMS
                fail = r0
    if status == PK_OK:
        for i in range(n):
            ws[e.x + i] = x0[xb + i]
            ws[e.r + i] = Float32(0)
        e.next_stop = r0 + 1
        _restart[METHOD, PK_REC_F, PK_REC_I](e, ws, prm, pb, spec, rf, ri)
    var t_prev = e.t_cur
    var rec = r0
    while status == PK_OK and rec < r1:  # driver-loop: over one subject's rows, in time order
        var d = pk_record_read[PK_REC_F, PK_REC_I](rf, ri, rec)
        status = pk_record_before[METHOD, PkNoModal, PK_REC_F, PK_REC_I, True](
            e, nm, opt, ws, piv, prm, pb, spec, dmod, db, rf, ri, r1, rec, d, t_prev, dst, rec * n, True)
        if status == PK_OK:
            status = pk_record_after[METHOD, PkNoModal, PK_REC_F, PK_REC_I](
                e, nm, opt, ws, piv, prm, pb, spec, dmod, db, rf, ri, d)
        if status != PK_OK:
            fail = rec
        rec += 1
    stat[sb] = Int32(status)
    stat[sb + 1] = Int32(fail)
    stat[sb + 2] = Int32(e.ode.nfev)
    stat[sb + 3] = Int32(e.ode.njev)
    stat[sb + 4] = Int32(e.ode.nlu)
    stat[sb + 5] = Int32(e.ode.nsteps)
