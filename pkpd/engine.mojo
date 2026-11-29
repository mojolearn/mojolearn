# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The dosing-event engine of one subject (lane pk-ode-1): NONMEM-style records in, the amount in every compartment at
every record out. One engine, four propagators chosen at compile time (`METHOD`):

    PK_METHOD_ANALYTIC3 (0)  closed-form three-compartment model (pkpd/linear3_bodies.mojo), IV or oral route
    PK_METHOD_EXPM      (1)  any linear system dx/dt = K x + r, exact through the matrix exponential
                             (pkpd/expm_bodies.mojo `pk_expm_affine`, one exponential per interval)
    PK_METHOD_RK45      (2)  K plus the term catalogue (pkpd/rhs_bodies.mojo), Dormand-Prince 5(4)
    PK_METHOD_BDF       (3)  the same right-hand side, variable-order BDF with the analytic Jacobian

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

Steady state: closed form for the analytic model (pkpd/linear3_bodies.mojo `pk3_ss_state`); for the expm and ODE
propagators, repeated dosing intervals from zero until two successive pre-dose states agree to ss_atol + ss_rtol |x|
in every compartment (at most max_ss_iter intervals, else `PK_ERR_SS`), infusions longer than II included.

Status words (per subject): 0 ok, then the first failure: PK_ERR_RECORD (a malformed row), PK_ERR_RATE (a modelled
rate or duration not positive), PK_ERR_DEGENERATE, PK_ERR_MAX_STEPS, PK_ERR_TOO_SMALL, PK_ERR_NONFINITE, PK_ERR_SS,
PK_ERR_QUEUE (more than PK_STREAMS_MAX running infusions or PK_PENDING_MAX pending dose series), PK_ERR_SINGULAR,
PK_ERR_SS2_LAG, PK_ERR_PARAMS; with the row index where it occurred. The door raises by name.
"""
from pkpd.bodies import FPtr, IPtr, pk_a, pk_m, pk_q, pk_s, pk_fma, pk_abs, pk_finite, pk_inf, pk_min, PK_MMAX
from pkpd.linear3_bodies import (
    PK_ROUTE_IV, PK_ROUTE_ORAL, PK3_OK, pk3_states, pk3_ws_words, pk3_setup, pk3_advance, pk3_ss_state, pk3_overlap,
)
from pkpd.expm_bodies import PK_EXPM_OK, PK_EXPM_SINGULAR, pk_expm_ws_words, pk_expm_affine
from pkpd.ode_bodies import (
    PK_METHOD_RK45, PK_METHOD_BDF, PK_ODE_OK, PkOde, pk_ode_ws_words, pk_ode_layout, pk_ode_begin, pk_ode_step,
    pk_ode_eval,
)
from pkpd.rhs_bodies import pk_jac_constant

comptime PK_METHOD_ANALYTIC3 = 0
comptime PK_METHOD_EXPM = 1

comptime PK_OK = 0
comptime PK_ERR_RECORD = 1
comptime PK_ERR_RATE = 2
comptime PK_ERR_DEGENERATE = 3
comptime PK_ERR_MAX_STEPS = 4
comptime PK_ERR_TOO_SMALL = 5
comptime PK_ERR_NONFINITE = 6
comptime PK_ERR_SS = 7
comptime PK_ERR_QUEUE = 8
comptime PK_ERR_SINGULAR = 9
comptime PK_ERR_SS2_LAG = 10
comptime PK_ERR_PARAMS = 11

comptime PK_STREAMS_MAX = 32
comptime PK_PENDING_MAX = 32
comptime _SW = 3  # stream words: rate, end, compartment
comptime _PW = 8  # pending words: base, ii, amt, rate, compartment, k, kmax, seq
#: Words of a subject's statistics row: status, failing row, nfev, njev, nlu, nsteps.
comptime PK_STAT_WORDS = 6
comptime PK_REC_F = 4
comptime PK_REC_I = 4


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


def pk_engine_words(method: Int, route: Int, n: Int) -> Int:
    """Float32 workspace words of one subject."""
    var base = 4 * n + 2 * PK_MMAX + PK_STREAMS_MAX * _SW * 2 + PK_PENDING_MAX * _PW
    if method == PK_METHOD_ANALYTIC3:
        return base + pk3_ws_words(route)
    if method == PK_METHOD_EXPM:
        return base + pk_expm_ws_words(n + 1) + (n + 1) * (n + 1)
    return base + pk_ode_ws_words(method, n)


@always_inline
def pk_engine_ints() -> Int:
    """Int32 workspace words of one subject (the pivots of `lu_inverse`)."""
    return PK_MMAX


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


def _start_dose(mut e: PkEng, ws: FPtr, dmod: FPtr, db: Int, t: Float32, amt: Float32, rate: Float32,
                c: Int) -> Int:
    """A dose arriving now: a bolus into x, or a new infusion stream."""
    if rate == Float32(0):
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
def _horizon(e: PkEng, ws: FPtr, rf: FPtr, ri: IPtr) -> Float32:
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
        var ts = rf[stop * PK_REC_F]
        var ev = Int(ri[stop * PK_REC_I])
        if ts > e.t_cur and (not e.dense or (ev != 0 and ev != 2)):
            h = pk_min(h, ts)
            break
        stop += 1
    if not pk_finite(h):
        h = e.t_last
    return h if h > e.t_cur else e.t_cur


def _restart[METHOD: Int](mut e: PkEng, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, rf: FPtr, ri: IPtr):
    """The input changed or the state jumped at t_cur: an ODE solver starts a new piece."""
    comptime if METHOD == PK_METHOD_RK45 or METHOD == PK_METHOD_BDF:
        var bound = _horizon(e, ws, rf, ri)
        pk_ode_begin(e.ode, ws, prm, pb, spec, e.r, e.t_cur, bound)


def _prop_to[METHOD: Int](mut e: PkEng, ws: FPtr, piv: IPtr, prm: FPtr, pb: Int, spec: IPtr, route: Int,
                          tt: Float32, bound: Float32, dst: FPtr, db: Int, want: Bool) -> Int:
    """Bring the subject to time tt (never stepping past `bound`); with `want`, write the state at tt to dst[db..]."""
    var n = e.n
    comptime if METHOD == PK_METHOD_ANALYTIC3 or METHOD == PK_METHOD_EXPM:
        var d = pk_s(tt, e.t_cur)
        if d > Float32(0):
            comptime if METHOD == PK_METHOD_ANALYTIC3:
                pk3_advance(route, ws, e.prop, ws, e.x, ws, e.r, d, ws, e.v0)
            else:
                var status = pk_expm_affine(ws, e.prop, piv, e.ode.piv, n, prm, pb, ws, e.r, d, ws, e.x, ws, e.v1, ws, e.mat)
                if status != PK_EXPM_OK:
                    return PK_ERR_SINGULAR if status == PK_EXPM_SINGULAR else PK_ERR_NONFINITE
                for i in range(n):
                    ws[e.x + i] = ws[e.v1 + i]
            e.t_cur = tt
        if want:
            for i in range(n):
                dst[db + i] = ws[e.x + i]
        return PK_OK
    else:
        while e.ode.t < tt:  # driver-loop: over the accepted steps of one subject (capped by max_steps)
            var status = pk_ode_step(e.ode, ws, piv, prm, pb, spec, e.r, bound)
            if status != PK_ODE_OK:
                return status
        e.t_cur = tt
        if want:
            pk_ode_eval(e.ode, ws, tt, dst, db)
        return PK_OK


def _apply_pending(mut e: PkEng, ws: FPtr, dmod: FPtr, db: Int, te: Float32) -> Int:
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
        var status = _start_dose(e, ws, dmod, db, te, ws[at + 2], ws[at + 3], Int(ws[at + 4]))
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


def _advance[METHOD: Int](mut e: PkEng, ws: FPtr, piv: IPtr, prm: FPtr, pb: Int, spec: IPtr, dmod: FPtr, db: Int,
                          rf: FPtr, ri: IPtr, route: Int, tt: Float32, inclusive: Bool) -> Int:
    """Process every infusion end and pending dose before tt (also at tt when `inclusive`), integrating to each."""
    var use_pending = not e.ss_mode
    while True:  # driver-loop: over the events of one subject before tt
        var te = _next_event(e, ws, use_pending)
        if not (te < tt or (inclusive and te <= tt)):
            return PK_OK
        if te < e.t_cur:
            te = e.t_cur
        var status = _prop_to[METHOD](e, ws, piv, prm, pb, spec, route, te, te, ws, 0, False)
        if status != PK_OK:
            return status
        _drop_streams_ended(e, ws, te)
        if use_pending:
            status = _apply_pending(e, ws, dmod, db, te)
            if status != PK_OK:
                return status
        _rates(e, ws)
        _restart[METHOD](e, ws, prm, pb, spec, rf, ri)
    return PK_OK  # not reached: the loop returns


def _reset(mut e: PkEng, ws: FPtr):
    for i in range(e.n):
        ws[e.x + i] = Float32(0)
        ws[e.r + i] = Float32(0)
    e.ns = 0
    e.npq = 0


# ---------------------------------------------------------------- steady state
def _ss_numeric[METHOD: Int](mut e: PkEng, ws: FPtr, piv: IPtr, prm: FPtr, pb: Int, spec: IPtr, dmod: FPtr, db: Int,
                             rf: FPtr, ri: IPtr, opt: PkOptions, amt: Float32, rate: Float32, ii: Float32, c: Int) -> Int:
    """The pre-dose periodic state by repeated intervals from zero, in local time (arrival at 0). On return x holds
    it and the streams hold the earlier infusions still running, with local end times."""
    var n = e.n
    for i in range(n):
        ws[e.x + i] = Float32(0)
    e.ns = 0
    e.ss_mode = True
    e.ss_end = ii
    var converged = False
    for _ in range(opt.max_ss_iter):  # driver-loop: over the steady-state intervals of one subject
        for i in range(n):
            ws[e.v1 + i] = ws[e.x + i]
        e.t_cur = Float32(0)
        _drop_streams_ended(e, ws, Float32(0))
        var status = _start_dose(e, ws, dmod, db, Float32(0), amt, rate, c)
        if status != PK_OK:
            e.ss_mode = False
            return status
        _rates(e, ws)
        _restart[METHOD](e, ws, prm, pb, spec, rf, ri)
        status = _advance[METHOD](e, ws, piv, prm, pb, spec, dmod, db, rf, ri, opt.route, ii, False)
        if status == PK_OK:
            status = _prop_to[METHOD](e, ws, piv, prm, pb, spec, opt.route, ii, ii, ws, 0, False)
        if status != PK_OK:
            e.ss_mode = False
            return status
        for s in range(e.ns):
            ws[e.st + s * _SW + 1] = pk_s(ws[e.st + s * _SW + 1], ii)
        converged = True
        for i in range(n):
            var tol = pk_fma(opt.ss_rtol, pk_abs(ws[e.x + i]), opt.ss_atol)
            if not (pk_abs(pk_s(ws[e.x + i], ws[e.v1 + i])) <= tol):
                converged = False
        if converged:
            break
    e.ss_mode = False
    _drop_streams_ended(e, ws, Float32(0))
    return PK_OK if converged else PK_ERR_SS


def _ss_dose[METHOD: Int](mut e: PkEng, ws: FPtr, piv: IPtr, prm: FPtr, pb: Int, spec: IPtr, dmod: FPtr, db: Int,
                          rf: FPtr, ri: IPtr, opt: PkOptions, t: Float32, amt: Float32, rate: Float32, ii: Float32, c: Int,
                          ss: Int, addl: Int) -> Int:
    var n = e.n
    var alag = dmod[db + n + c]
    if ss == 2 and alag > Float32(0):
        return PK_ERR_SS2_LAG
    if ss == 1:
        _reset(e, ws)
    else:
        for i in range(n):
            ws[e.xs + i] = ws[e.x + i]
        for w in range(e.ns * _SW):
            ws[e.sv + w] = ws[e.st + w]
        e.nsv = e.ns
        e.ns = 0
    var status = PK_OK
    comptime if METHOD == PK_METHOD_ANALYTIC3:
        var bolus = rate == Float32(0)
        var rr = Float32(0)
        var dd = Float32(0)
        if not bolus:
            status = _infusion(n, dmod, db, amt, rate, c, rr, dd)
            if status != PK_OK:
                return status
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
        status = _ss_numeric[METHOD](e, ws, piv, prm, pb, spec, dmod, db, rf, ri, opt, amt, rate, ii, c)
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
        for i in range(n):
            ws[e.x + i] = pk_a(ws[e.xs + i], ws[e.x + i])
        for s in range(e.nsv):
            var at = e.sv + s * _SW
            status = _push_stream(e, ws, ws[at], ws[at + 1], Int(ws[at + 2]))
            if status != PK_OK:
                return status
    e.t_cur = t0
    status = _start_dose(e, ws, dmod, db, t0, amt, rate, c)
    if status != PK_OK:
        return status
    return _push_pending(e, ws, t0, ii, amt, rate, c, 1, jj + addl)


# ---------------------------------------------------------------- one subject
def pk_subject_run[METHOD: Int](opt: PkOptions, ws: FPtr, wb: Int, piv: IPtr, pivb: Int, prm: FPtr, pb: Int,
                                spec: IPtr, dmod: FPtr, db: Int, x0: FPtr, xb: Int, rf: FPtr, ri: IPtr, r0: Int,
                                r1: Int, out: FPtr, stat: IPtr, sb: Int):
    """Simulate one subject's rows [r0, r1): the state at every row into out[row * n ..], the statistics row into
    stat[sb .. sb + PK_STAT_WORDS)."""
    var n = opt.n
    var e = _layout[METHOD](opt, wb, pivb)
    var status = PK_OK
    var fail = -1
    stat[sb + 1] = Int32(-1)
    if r1 <= r0:
        stat[sb] = Int32(PK_OK)
        return
    comptime if METHOD == PK_METHOD_ANALYTIC3:
        var s3 = pk3_setup(prm, pb, opt.route, ws, e.prop)
        if s3 != PK3_OK:
            status = s3
            fail = r0
    comptime if METHOD == PK_METHOD_BDF:
        e.ode.jac_const = pk_jac_constant(spec)
    e.r_end = r1
    e.next_stop = r0
    e.t_cur = rf[r0 * PK_REC_F]
    e.t_last = rf[(r1 - 1) * PK_REC_F]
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
        _restart[METHOD](e, ws, prm, pb, spec, rf, ri)
    var t_prev = e.t_cur
    var rec = r0
    while status == PK_OK and rec < r1:  # driver-loop: over one subject's rows, in time order
        var t = rf[rec * PK_REC_F]
        var amt = rf[rec * PK_REC_F + 1]
        var rate = rf[rec * PK_REC_F + 2]
        var ii = rf[rec * PK_REC_F + 3]
        var evid = Int(ri[rec * PK_REC_I])
        var cmt = Int(ri[rec * PK_REC_I + 1])
        var ss = Int(ri[rec * PK_REC_I + 2])
        var addl = Int(ri[rec * PK_REC_I + 3])
        var c = cmt - 1 if cmt > 0 else 0
        var is_obs = evid == 0 or evid == 2
        var is_dose = evid == 1 or evid == 4
        if (not pk_finite(t) or t < t_prev or evid < 0 or evid > 4 or cmt < 0 or cmt > n or ss < 0 or ss > 2
                or addl < 0):
            status = PK_ERR_RECORD
        elif is_dose and (not pk_finite(amt) or not pk_finite(rate) or ((ss > 0 or addl > 0) and not (ii > Float32(0)))):
            status = PK_ERR_RECORD
        if status != PK_OK:
            fail = rec
            break
        t_prev = t
        if e.next_stop <= rec:
            e.next_stop = rec + 1
        if opt.dense:
            while e.next_stop < r1:  # driver-loop: the stopping-row cursor, forward only over one subject's rows
                var ev = Int(ri[e.next_stop * PK_REC_I])
                if ev != 0 and ev != 2:
                    break
                e.next_stop += 1
        status = _advance[METHOD](e, ws, piv, prm, pb, spec, dmod, db, rf, ri, opt.route, t, False)
        if status == PK_OK:
            var bound = t
            if opt.dense and is_obs:
                bound = _horizon(e, ws, rf, ri)
                if bound < t:
                    bound = t
            status = _prop_to[METHOD](e, ws, piv, prm, pb, spec, opt.route, t, bound, out, rec * n, True)
        if status == PK_OK and not is_obs:
            status = _advance[METHOD](e, ws, piv, prm, pb, spec, dmod, db, rf, ri, opt.route, t, True)
            if status == PK_OK and (evid == 3 or evid == 4):
                _reset(e, ws)
            if status == PK_OK and is_dose:
                if ss > 0:
                    status = _ss_dose[METHOD](e, ws, piv, prm, pb, spec, dmod, db, rf, ri, opt, t, amt, rate, ii, c, ss,
                                              addl)
                else:
                    var alag = dmod[db + n + c]
                    var k0 = 1
                    if alag > Float32(0):
                        k0 = 0
                    else:
                        status = _start_dose(e, ws, dmod, db, t, amt, rate, c)
                    if status == PK_OK:
                        status = _push_pending(e, ws, pk_a(t, alag), ii, amt, rate, c, k0, addl)
            if status == PK_OK:
                _rates(e, ws)
                _restart[METHOD](e, ws, prm, pb, spec, rf, ri)
        if status != PK_OK:
            fail = rec
        rec += 1
    stat[sb] = Int32(status)
    stat[sb + 1] = Int32(fail)
    stat[sb + 2] = Int32(e.ode.nfev)
    stat[sb + 3] = Int32(e.ode.njev)
    stat[sb + 4] = Int32(e.ode.nlu)
    stat[sb + 5] = Int32(e.ode.nsteps)
