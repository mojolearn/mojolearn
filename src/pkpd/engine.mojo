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

THE TWO MODAL VARIANTS (lane w802). PK_METHOD_MODAL is the modal propagator as it was before the lane: it holds
each running infusion in a stream of three words, tells its state of boluses, advances, resets and steady states
and of nothing else, and has no steady-state infusion record. Every place the lane's additions touch the modal
path sits under `comptime if METHOD == PK_METHOD_MODAL_X` (or under `METHOD != PK_METHOD_MODAL`), so a
PK_METHOD_MODAL instantiation holds none of them: no side word, no `modal_stream` call, no test of the record's
form. PK_METHOD_MODAL_X (8) is the same propagator with them: the streams' side words (`_XW`) after the base
words, `modal_stream` at every start and end of an infusion, the earlier infusions of a steady-state regimen as one
train, the steady-state infusion record, and a bolus handed to the state as the record's amount. A caller picks one
per fit from its records (nlme/records.mojo: the fits whose records were served before the lane run
PK_METHOD_MODAL).

THE TANGENT UNITS (lane w1116; pkpd/tangent_bodies.mojo, pkpd/codes.mojo). A caller who asks for the sensitivities of
the amounts runs this engine once more, one unit per (subject, parameter direction): 2 m states, the amounts and
their derivative along the direction. PK_METHOD_RK45_TANGENT and PK_METHOD_BDF_TANGENT are RK45 and BDF over the
tangent right-hand side; the linear propagator needs no code of its own (the tangent system of dx/dt = K x is the
linear system of [[K, 0], [dK, K]], run as PK_METHOD_EXPM). Every place these two touch sits under a `comptime if`
of their codes (the solver's layout, its begin and step, the two steady-state tests, the order of K at the head of the
row), so an instantiation of any other method holds none of it. The events are the same statements: the records dose
the amounts' compartments, and the derivative's compartments (the last m) are dosed by nothing, emptied by a reset
and iterated by a steady state. The directions served are those that move no event (a rate, a term's parameter, an
initial amount) and, by the next paragraph, a compartment's bioavailability, lag time, modelled rate and modelled
duration.

THE DOSE DIRECTIONS (lane w1116c): the sensitivities in a compartment's bioavailability F and lag time ALAG. A
tangent unit's dose modifiers hold, in the words of the derivative's compartments (the last m of each block, which no
record doses), the DIRECTION of the modifiers: dF_k at dmod[m + k] and dALAG_k at dmod[n + m + k] (n = 2 m; the door
writes 1 at the compartment asked and 0 elsewhere, 0 everywhere for a direction that moves no dose). The three tangent
methods (PK_METHOD_EXPM_TANGENT is an instantiation of its own for this: the linear propagator's statements, and the
places below) then give the derivative's compartments what each dose event's derivative is, with s the last m states:
  - a bolus F AMT into c:        s_c += dF_c AMT; and with dALAG_c the arrival moves: s += dALAG_c (g(x-) - g(x+)), g
                                 the amounts' right-hand side just before and just after the bolus (`_amounts_rate`: a
                                 state that jumps at a time tau has d/dtau of its later values = the flow of that
                                 difference);
  - an infusion at rate r over [t, end):
        RATE -2 (r = F AMT / D):       a stream of rate dF_c AMT / D into s_c with the same end;
        RATE > 0, -1 (end = t + F AMT / r): the END moves by dF_c AMT / r: s_c += dF_c AMT at the end;
        dALAG_c:                       both edges move: s_c -= r dALAG_c at the start, s_c += r dALAG_c at the end;
    an amount owed at a stream's end is a SHADOW entry of the stream queue pushed with the stream: its rate word the
    amount, its end the stream's, its compartment word n + (m + c) (`_rates` skips it, `_drop_streams_ended` adds it
    to s_c as it drops it), so it follows its stream through a steady state's intervals and SS 2's kept streams;
  - the steady-state infusion record (r = F RATE for ever): dr = dF_c RATE into s_c; a lag time does not move it.
THE MODELLED RATE AND DURATION (audit w1116a) are two more dose directions, dR_k at dmod[2 n + m + k] and dD_k at
dmod[3 n + m + k], each read by the one kind of record that reads the modifier:
  - RATE -1 (rate R over [t, t + F AMT / R)): a stream of rate dR_c into s_c with the same end, and the end moves by
    -(F AMT / R^2) dR_c: the rate times that, -(F AMT / R) dR_c, owed at the end (a shadow entry);
  - RATE -2 (rate F AMT / D over [t, t + D)): a stream of rate -(F AMT / D^2) dD_c into s_c, and the end moves by
    dD_c: (F AMT / D) dD_c owed at the end;
  - the steady-state infusion record with RATE -1 (r = F R for ever): dr = F dR_c into s_c.
In both, what the stream gives over the infusion and what is owed at its end are equal and opposite (the amount
delivered, F AMT, does not move), so s is the derivative of WHEN the amount came in.
A stream into the derivative's compartments is a rate of ds/dt: the exponential's affine input for the linear unit,
the last m rate words of pkpd/tangent_bodies.mojo `pk_rhs_tangent` for the ODE units.
A steady-state regimen is iterated with these same statements, so its s is the regimen's own derivative at the
iteration's fixed point (under PK_METHOD_RK45_TANGENT, whose test reads the amounts alone, to the steady-state
tolerance). The lag's derivative at ALAG = 0 is the one from above (a lag is never negative).

RECORDS (one subject's rows contiguous, times non-decreasing, as NONMEM requires): float32 words per row TIME, AMT,
RATE, II; int32 words per row EVID, CMT, SS, ADDL.
- EVID 0 observation, 2 other event: the state at TIME is written; nothing changes.
- EVID 1 dose: AMT into compartment CMT (1-based; 0 means compartment 1, NONMEM's default dose compartment).
  With F the compartment's bioavailability, R its modelled rate and D its modelled duration (NONMEM's F_n, R_n, D_n):
      RATE 0    a bolus: F AMT enters at once;
      RATE > 0  a zero-order infusion at RATE lasting F AMT / RATE (F scales the duration, not the rate);
      RATE -1   an infusion at the rate R lasting F AMT / R;
      RATE -2   an infusion lasting D at the rate F AMT / D.
  ADDL additional doses every II, each resolved as the record's own (a modelled rate or duration the same for all).
  SS 1: the system is reset and placed at the steady state of the regimen (dose every II) just before this dose;
  SS 2: that steady state is added to the current state at the record's time (superposition: linear systems; under a
  lag time the regimen's doses arrive at TIME + ALAG + k II for every whole k, so what is added is its state a part of
  an interval after its last arrival, `_ss_carry`; PK_METHOD_MODAL has no such record, `PK_ERR_SS2_LAG`). An
  infusion of a steady-state regimen may last longer than II: the earlier ones still
  running at the dose are kept running (`pk3_overlap`). In the analytic and modal propagators they are one train in
  one queue slot and one closed-form sum in the state, whatever their number (a modelled duration can make it any
  number; pkpd/linear3_bodies.mojo `pk3_overlap_sum`); the matrix and ODE propagators reach their steady state by
  repeated intervals and hold each running infusion in a slot of its own (`PK_ERR_QUEUE` past PK_STREAMS_MAX).
- THE STEADY-STATE INFUSION (lane w802): SS 1 or 2 with AMT 0, RATE > 0 or -1 and II 0 (NONMEM's steady-state
  constant infusion record). The state is the steady state of an infusion at that rate that has gone on for ever,
  x = -A^-1 r for dx/dt = A x + r, with r = F RATE (or F R) into the compartment; in a one-compartment model the
  concentration RATE / CL. The infusion ends at the record's time: nothing runs on after it, and an infusion that is
  to continue is given by a dose record of its own (RATE > 0, AMT > 0) at the same time. Any other II, an ADDL, or
  RATE -2 (a duration with no amount) on such a record is refused (`PK_ERR_RECORD`, `PK_ERR_RATE`); a lag time does
  not move it. Two points are this engine's reading and not checked against NONMEM itself: that F multiplies the
  rate of this record (an infinite infusion has no duration for F to scale), and that the infusion ends at the
  record's time rather than at TIME + ALAG. The record is a dose record (EVID 1): where the callers supply EVID for
  a data set without one (pkpd/records.mojo `pk_record` and nlme/records.mojo), a record with no amount is an
  observation, so this one, whose AMT is 0, is given with its EVID.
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

The steady-state infusion, per propagator (`_ss_steady`):
    analytic   sum_i P_i r / lambda_i (pkpd/linear3_bodies.mojo `pk3_ss_const`); every lambda_i is positive.
    modal      each mode's amount a_i r / lambda_i (the state's `modal_ss_const`).
    expm       one LU solve of K x = -r (core/lu_inverse.mojo). A K with a pivot at or below the rounding of its own
               entries, (n + 2) 2^-23 ||K||_1, has no steady state (a compartment that nothing leaves): refused,
               `PK_ERR_SINGULAR`. The solution is the steady state only where the system settles, so the engine also
               proves that exp(K t) contracts: P = exp(K / ||K||_1) squared until ||P||_1 <= 1/2 (each squaring
               doubles t; at most 64); a K that never contracts (an eigenvalue with a real part that is not
               negative) is refused, `PK_ERR_SS`.
    RK45, BDF  the engine's own integrator from the zero state under the infusion, over spans that double from
               1 / ||K||_1 (1 for a system of terms alone), until the state at the end of a span agrees with the
               state at its start to ss_atol + ss_rtol |x| in every compartment (at most min(max_ss_iter, 64) spans,
               else `PK_ERR_SS`). Integration and not Newton's method on K x + terms(x) + r = 0: with nonlinear
               terms a root of that system need not be the state the infusion reaches (it can be an unstable or a
               negative root, and none exists where the infusion outruns a saturable elimination), while the
               trajectory from the empty system is the state NONMEM's "infusion that has gone on for ever" means,
               reaches only a stable state, and is found to the integrator's own stated tolerance with no second
               workspace for a Jacobian the explicit method does not hold. A span compared with one of the same
               length before it would pass on a slow mode that has barely started; comparing x(2 t) with x(t) does
               not, because the change over the span is then as large as what the mode has built so far.

Status words (per subject): 0 ok, then the first failure: PK_ERR_RECORD (a malformed row), PK_ERR_RATE (a modelled
rate or duration not positive), PK_ERR_DEGENERATE, PK_ERR_MAX_STEPS, PK_ERR_TOO_SMALL, PK_ERR_NONFINITE, PK_ERR_SS,
PK_ERR_QUEUE (more than PK_STREAMS_MAX running infusions or PK_PENDING_MAX pending dose series), PK_ERR_SINGULAR,
PK_ERR_SS2_LAG, PK_ERR_PARAMS; with the row index where it occurred. The door raises by name.
"""
from core.lu_inverse import lu_factor, lu_solve_columns
from pkpd.bodies import (
    FPtr, IPtr, pk_a, pk_m, pk_q, pk_s, pk_fma, pk_abs, pk_finite, pk_inf, pk_min, pk_mm, pk_copy, pk_onenorm,
)
from pkpd.codes import (
    PK_MMAX, PK_METHOD_ANALYTIC3, PK_METHOD_EXPM, PK_METHOD_RK45, PK_METHOD_BDF, PK_METHOD_MODAL, PK_OK, PK_ERR_RECORD,
    PK_METHOD_MODAL_X, PK_METHOD_RK45_TANGENT, PK_METHOD_BDF_TANGENT, PK_METHOD_EXPM_TANGENT,
    PK_ERR_RATE, PK_ERR_DEGENERATE, PK_ERR_MAX_STEPS, PK_ERR_TOO_SMALL, PK_ERR_NONFINITE, PK_ERR_SS, PK_ERR_QUEUE,
    PK_ERR_SINGULAR, PK_ERR_SS2_LAG, PK_ERR_PARAMS, PK_STAT_WORDS, PK_REC_F, PK_REC_I, PK_ROUTE_IV, PK_ROUTE_ORAL,
    PK_RATE_GIVEN, PK_RATE_MODELLED, PK_DUR_MODELLED,
)
from pkpd.expm_call import PK_EXPM_OK, PK_EXPM_SINGULAR
from pkpd.linear3_bodies import (
    PK3_OK, pk3_states, pk3_ws_words, pk3_setup, pk3_advance, pk3_ss_state, pk3_ss_const, pk3_overlap,
)
from pkpd.expm_bodies import pk_expm_ws_words, pk_expm_affine, pk_expm
from pkpd.ode_bodies import (
    PK_ODE_OK, PkOde, pk_ode_ws_words, pk_ode_layout, pk_ode_begin, pk_ode_step,
    pk_ode_eval, pk_ode_local,
)
from pkpd.tangent_ode import pk_ode_begin_tangent, pk_ode_step_tangent  # (audit w1116a: out of pkpd/ode_bodies.mojo)
from pkpd.rhs_bodies import pk_jac_constant, pk_rhs


comptime PK_STREAMS_MAX = 32
comptime PK_PENDING_MAX = 32
comptime _SW = 3  # stream words: rate, end, compartment
comptime _PW = 8  # pending words: base, ii, amt, rate, compartment, k, kmax, seq
# lane w802: side words of a stream, held by the two closed-form propagators (analytic and modal; the matrix and ODE
# propagators neither lay them out nor touch them). A stream of these two is a TRAIN: `count` infusions at one rate
# into one compartment whose ends are `spacing` apart, in one slot. The earlier infusions of a steady-state regimen
# that still run when it is placed are one train however many they are (a modelled duration can make them any
# number), so the queue's 32 slots never bound them; a single infusion is a train of one. Word 0 of the stream is
# the train's whole rate (count x unit: what `_rates` sums), word 1 its next end.
#   0 kind      PK_RATE_GIVEN / PK_RATE_MODELLED / PK_DUR_MODELLED (the modal state is told it at each end)
#   1 dur       the duration of each infusion
#   2 spacing   the dosing interval between two ends (0 for a train of one)
#   3 count     the infusions of the train still running
#   4 unit      the rate of one of them
#   5 t0        the time its ends are counted from: end of the copy that leaves `count` behind it
#               = (dur - count spacing) + t0, the same words `_ss_dose` gave each stream before trains
comptime _XW = 6
#: Dosing intervals a steady-state infusion may last at most (refused per subject past it, `PK_ERR_QUEUE`): 2^18,
#: so that the copies of every train a subject can hold at once (PK_STREAMS_MAX trains) number under 2^24 and a
#: float32 word counts them exactly (the side word `count`, and a modal state's own count of running infusions).
comptime _SS_INTERVALS_MAX = Float32(262144.0)
#: Squarings of the steady-state infusion's contraction proof, and its integration spans, at most (each doubles the
#: time: 2^64 times the fastest rate's time is past every float32 ratio of two rates).
comptime _SS_DOUBLINGS = 64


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
    the state. Compartments are 0-based; the running infusion rates per compartment are ws[rb .. rb + n) during an
    `modal_advance`.

    BIOAVAILABILITY (lane w802; module note THE TWO MODAL VARIANTS). PK_METHOD_MODAL hands a bolus on as the
    bioavailable amount by the dose modifiers' F, as it always did, calls neither `modal_stream` nor
    `modal_ss_const`, and passes `modal_ss` the kind PK_RATE_GIVEN. PK_METHOD_MODAL_X hands a bolus on as the
    record's AMT: the bioavailability of a bolus is then the state's own (the caller folds it into its
    coefficients, where it can carry derivatives); the engine reads the dose modifiers' F only to time an infusion
    (its duration F AMT / RATE or F AMT / R, its rate F AMT / D), and tells the state each infusion's rate, kind
    and duration (`modal_stream`, `modal_ss`), from which a state whose F, R or D carries derivatives rebuilds
    them."""

    def modal_bolus(mut self, c: Int, amt: Float32):
        """A bolus of the record's amount amt into compartment c (the state applies its bioavailability)."""
        ...

    def modal_advance(mut self, d: Float32, ws: FPtr, rb: Int, n: Int):
        """The state d (> 0) later, under the constant infusion rates ws[rb + c]."""
        ...

    def modal_reset(mut self):
        """Every amount zero."""
        ...

    def modal_ss(mut self, c: Int, u: Float32, ii: Float32, dur: Float32, bolus: Bool, kind: Int):
        """The state becomes the pre-dose steady state of the regimen repeated every ii into compartment c: the
        record's bolus amount u, or rate u lasting dur, given as `kind` says (PK_RATE_GIVEN, PK_RATE_MODELLED,
        PK_DUR_MODELLED; the running earlier infusions are the engine's streams, each told by `modal_stream`)."""
        ...

    def modal_ss_const(mut self, c: Int, rate: Float32, kind: Int):
        """The state becomes the steady state of an infusion into compartment c that never ends, at the record's
        rate (PK_RATE_GIVEN) or the compartment's modelled rate (PK_RATE_MODELLED, its value `rate`); the state
        applies its bioavailability to the rate."""
        ...

    def modal_stream(mut self, c: Int, rate: Float32, kind: Int, dur: Float32, start: Bool, copies: Int):
        """`copies` infusions into compartment c, each at `rate` lasting `dur`, given as `kind` says, start now
        (`start`; more than one: the earlier infusions of a steady-state regimen that still run when the regimen is
        placed, told in one call however many they are) or one of them ends now (`copies` 1). The engine's own
        rates (ws[rb ..] of `modal_advance`) already hold them between the calls; a state with nothing more to
        carry does nothing here."""
        ...

    def modal_save(mut self):
        """Keep the current state (SS=2: the steady state is added to it)."""
        ...

    def modal_add_saved(mut self):
        """state += the kept state."""
        ...

    def modal_rates_aside(mut self):
        """Put aside whatever the state holds of the infusions that run (`modal_stream`): a regimen placed next goes on
        alone, without them, until `modal_rates_back` (SS 2 under a lag time, PK_METHOD_MODAL_X alone)."""
        ...

    def modal_rates_back(mut self):
        """The infusions put aside run again beside the ones that do."""
        ...


@fieldwise_init
struct PkNoModal(PkModalState):
    """The four workspace propagators keep their state in the workspace: nothing here is ever called."""

    def modal_bolus(mut self, c: Int, amt: Float32):
        pass

    def modal_advance(mut self, d: Float32, ws: FPtr, rb: Int, n: Int):
        pass

    def modal_reset(mut self):
        pass

    def modal_ss(mut self, c: Int, u: Float32, ii: Float32, dur: Float32, bolus: Bool, kind: Int):
        pass

    def modal_ss_const(mut self, c: Int, rate: Float32, kind: Int):
        pass

    def modal_stream(mut self, c: Int, rate: Float32, kind: Int, dur: Float32, start: Bool, copies: Int):
        pass

    def modal_save(mut self):
        pass

    def modal_add_saved(mut self):
        pass

    def modal_rates_aside(mut self):
        pass

    def modal_rates_back(mut self):
        pass


def pk_engine_words(method: Int, route: Int, n: Int) -> Int:
    """Float32 workspace words of one subject."""
    var base = 4 * n + 2 * PK_MMAX + PK_STREAMS_MAX * _SW * 2 + PK_PENDING_MAX * _PW
    if method == PK_METHOD_ANALYTIC3:
        # then the streams' side words, running and kept (lane w802)
        return base + pk3_ws_words(route) + PK_STREAMS_MAX * _XW * 2
    if method == PK_METHOD_EXPM:
        return base + pk_expm_ws_words(n + 1) + (n + 1) * (n + 1)
    if method == PK_METHOD_MODAL:
        return base  # the modal state is the caller's
    if method == PK_METHOD_MODAL_X:
        # and the streams' side words, running and kept (lane w802)
        return base + PK_STREAMS_MAX * _XW * 2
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
    var mat: Int   # the exponential's matrix words; the closed form's: its streams' side words (`_sx`)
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
    comptime if METHOD == PK_METHOD_EXPM or METHOD == PK_METHOD_EXPM_TANGENT:
        mat = prop + pk_expm_ws_words(n + 1)
    comptime if METHOD == PK_METHOD_ANALYTIC3:
        # the closed form has no matrix words: the word names where its streams' side words begin, after its
        # workspace (lane w802, `_sx`; no field is added for them, so a modal engine's words are what they were)
        mat = prop + pk3_ws_words(opt.route)
    # (pkpd/ode_bodies.mojo tests the method against the ODE methods only: both modal codes lay out alike, and the
    # linear tangent unit, PK_METHOD_EXPM_TANGENT, as PK_METHOD_EXPM)
    var ode = pk_ode_layout(METHOD, n, prop, pivb, opt.rtol, opt.atol, opt.max_step, opt.first_step, opt.max_steps)
    comptime if METHOD == PK_METHOD_RK45 or METHOD == PK_METHOD_BDF:
        x = ode.y  # the solver's current state IS the subject's state
    comptime if METHOD == PK_METHOD_RK45_TANGENT or METHOD == PK_METHOD_BDF_TANGENT:
        # lane w1116 (THE TANGENT UNITS, module note): the solver is RK45's or BDF's own, laid out over the 2 m states
        # under its own method word, which its layout, its dense output and BDF's start read
        comptime if METHOD == PK_METHOD_RK45_TANGENT:
            ode = pk_ode_layout(PK_METHOD_RK45, n, prop, pivb, opt.rtol, opt.atol, opt.max_step, opt.first_step,
                                opt.max_steps)
        else:
            ode = pk_ode_layout(PK_METHOD_BDF, n, prop, pivb, opt.rtol, opt.atol, opt.max_step, opt.first_step,
                                opt.max_steps)
        x = ode.y
    return PkEng(n, x, r, v0, v1, xs, st, sv, pq, prop, mat, 0, 0, 0, 0, Float32(0), Float32(0), 0, 0, False,
                 Float32(0), opt.dense, ode^)


@always_inline
def _sx[METHOD: Int](e: PkEng) -> Int:
    """Where the running streams' side words begin (`_XW`; the kept ones follow them, PK_STREAMS_MAX * _XW on): the
    closed form's after its workspace, PK_METHOD_MODAL_X's after the base words (its state is the caller's). Called
    only under `comptime if` of those two methods."""
    comptime if METHOD == PK_METHOD_ANALYTIC3:
        return e.mat
    else:
        return e.prop


# ---------------------------------------------------------------- streams and pending doses
def _rates[METHOD: Int](e: PkEng, ws: FPtr):
    """r = the summed rate of the running infusions per compartment (streams in their start order). A tangent unit's
    shadow entries (module note THE DOSE DIRECTIONS: compartment word n or above) are amounts owed at an end, not
    rates: skipped, under the tangent methods' `comptime if` alone."""
    for i in range(e.n):
        ws[unsafe_offset=e.r + i] = Float32(0)
    for s in range(e.ns):
        var c = Int(ws[unsafe_offset=e.st + s * _SW + 2])
        comptime if (METHOD == PK_METHOD_RK45_TANGENT or METHOD == PK_METHOD_BDF_TANGENT
                     or METHOD == PK_METHOD_EXPM_TANGENT):
            if c < e.n:
                ws[unsafe_offset=e.r + c] = pk_a(ws[unsafe_offset=e.r + c], ws[unsafe_offset=e.st + s * _SW])
        else:
            ws[unsafe_offset=e.r + c] = pk_a(ws[unsafe_offset=e.r + c], ws[unsafe_offset=e.st + s * _SW])


@always_inline
def _pending_time(ws: FPtr, at: Int) -> Float32:
    return pk_fma(ws[unsafe_offset=at + 5], ws[unsafe_offset=at + 1], ws[unsafe_offset=at])


def _next_event(e: PkEng, ws: FPtr, use_pending: Bool) -> Float32:
    var te = pk_inf()
    for s in range(e.ns):
        te = pk_min(te, ws[unsafe_offset=e.st + s * _SW + 1])
    if use_pending:
        for p in range(e.npq):
            te = pk_min(te, _pending_time(ws, e.pq + p * _PW))
    return te


def _push_stream(mut e: PkEng, ws: FPtr, rate: Float32, end: Float32, c: Int) -> Int:
    if e.ns >= PK_STREAMS_MAX:
        return PK_ERR_QUEUE
    var at = e.st + e.ns * _SW
    ws[unsafe_offset=at] = rate
    ws[unsafe_offset=at + 1] = end
    ws[unsafe_offset=at + 2] = Float32(c)
    e.ns += 1
    return PK_OK


def _push_pending(mut e: PkEng, ws: FPtr, base: Float32, ii: Float32, amt: Float32, rate: Float32, c: Int, k: Int,
                  kmax: Int) -> Int:
    if k > kmax:
        return PK_OK
    if e.npq >= PK_PENDING_MAX:
        return PK_ERR_QUEUE
    var at = e.pq + e.npq * _PW
    ws[unsafe_offset=at] = base
    ws[unsafe_offset=at + 1] = ii
    ws[unsafe_offset=at + 2] = amt
    ws[unsafe_offset=at + 3] = rate
    ws[unsafe_offset=at + 4] = Float32(c)
    ws[unsafe_offset=at + 5] = Float32(k)
    ws[unsafe_offset=at + 6] = Float32(kmax)
    ws[unsafe_offset=at + 7] = Float32(e.seq)
    e.seq += 1
    e.npq += 1
    return PK_OK


def _drop_streams_ended[METHOD: Int](mut e: PkEng, ws: FPtr, t: Float32):
    """Remove the infusions whose end is at or before t, keeping the others in order. A tangent unit's shadow entry
    that ends (module note THE DOSE DIRECTIONS) gives its amount to the derivative's compartment it names, under the
    tangent methods' `comptime if` alone."""
    var keep = 0
    for s in range(e.ns):
        comptime if (METHOD == PK_METHOD_RK45_TANGENT or METHOD == PK_METHOD_BDF_TANGENT
                     or METHOD == PK_METHOD_EXPM_TANGENT):
            var owed = Int(ws[unsafe_offset=e.st + s * _SW + 2]) - e.n
            if owed >= 0 and not (ws[unsafe_offset=e.st + s * _SW + 1] > t):
                ws[unsafe_offset=e.x + owed] = pk_a(ws[unsafe_offset=e.x + owed], ws[unsafe_offset=e.st + s * _SW])
        if ws[unsafe_offset=e.st + s * _SW + 1] > t:
            if keep != s:
                for w in range(_SW):
                    ws[unsafe_offset=e.st + keep * _SW + w] = ws[unsafe_offset=e.st + s * _SW + w]
            keep += 1
    e.ns = keep


def _infusion(n: Int, dmod: FPtr, db: Int, amt: Float32, rate: Float32, c: Int, mut r_out: Float32,
              mut d_out: Float32) -> Int:
    """The rate and duration of an infusion dose (RATE > 0, -1 or -2), bioavailability applied."""
    var f = dmod[unsafe_offset=db + c]
    var famt = pk_m(f, amt)
    if rate > Float32(0):
        r_out = rate
        d_out = pk_q(famt, rate)
        return PK_OK
    if rate == Float32(-1.0):
        var rr = dmod[unsafe_offset=db + 2 * n + c]
        if not (rr > Float32(0)):
            return PK_ERR_RATE
        r_out = rr
        d_out = pk_q(famt, rr)
        return PK_OK
    if rate == Float32(-2.0):
        var dd = dmod[unsafe_offset=db + 3 * n + c]
        if not (dd > Float32(0)):
            return PK_ERR_RATE
        r_out = pk_q(famt, dd)
        d_out = dd
        return PK_OK
    return PK_ERR_RATE


@always_inline
def _rate_kind(rate: Float32) -> Int:
    """The kind of an infusion record's RATE word (pkpd/codes.mojo), as `_infusion` resolves it."""
    if rate > Float32(0):
        return PK_RATE_GIVEN
    return PK_RATE_MODELLED if rate == Float32(-1.0) else PK_DUR_MODELLED


@always_inline
def _stream_side[METHOD: Int](e: PkEng, ws: FPtr, kind: Int, dur: Float32, spacing: Float32, count: Int,
                              unit: Float32, t0: Float32):
    """The side words of the stream pushed last (the closed form's and PK_METHOD_MODAL_X's: `_XW`)."""
    var at = _sx[METHOD](e) + (e.ns - 1) * _XW
    ws[unsafe_offset=at] = Float32(kind)
    ws[unsafe_offset=at + 1] = dur
    ws[unsafe_offset=at + 2] = spacing
    ws[unsafe_offset=at + 3] = Float32(count)
    ws[unsafe_offset=at + 4] = unit
    ws[unsafe_offset=at + 5] = t0


def _end_streams[METHOD: Int, St: PkModalState](mut e: PkEng, mut st: St, ws: FPtr, t: Float32):
    """`_drop_streams_ended` of the two propagators that hold trains (`_XW`: the closed form and PK_METHOD_MODAL_X;
    `_advance` calls it for them alone): each copy whose end is at or before t leaves its train, the train's rate and
    next end follow, and a train with no copy left is removed, the others kept in order with their side words. The
    modal one tells its state of each copy that ends (`modal_stream`, after the state was brought to t)."""
    comptime if METHOD == PK_METHOD_MODAL_X or METHOD == PK_METHOD_ANALYTIC3:
        var keep = 0
        var side = _sx[METHOD](e)
        for s in range(e.ns):
            var at = e.st + s * _SW
            var xa = side + s * _XW
            var live = ws[unsafe_offset=at + 1] > t
            if not live:
                var count = Int(ws[unsafe_offset=xa + 3])
                while count > 0 and not (ws[unsafe_offset=at + 1] > t):  # driver-loop: over the copies of one train ending by t
                    comptime if METHOD == PK_METHOD_MODAL or METHOD == PK_METHOD_MODAL_X:
                        st.modal_stream(Int(ws[unsafe_offset=at + 2]), ws[unsafe_offset=xa + 4], Int(ws[unsafe_offset=xa]), ws[unsafe_offset=xa + 1], False, 1)
                    count -= 1
                    if count > 0:
                        ws[unsafe_offset=at + 1] = pk_a(pk_s(ws[unsafe_offset=xa + 1], pk_m(Float32(count), ws[unsafe_offset=xa + 2])), ws[unsafe_offset=xa + 5])
                if count > 0:
                    ws[unsafe_offset=xa + 3] = Float32(count)
                    ws[unsafe_offset=at] = pk_m(Float32(count), ws[unsafe_offset=xa + 4])
                    live = True
            if live:
                if keep != s:
                    for w in range(_SW):
                        ws[unsafe_offset=e.st + keep * _SW + w] = ws[unsafe_offset=at + w]
                    for w in range(_XW):
                        ws[unsafe_offset=side + keep * _XW + w] = ws[unsafe_offset=xa + w]
                keep += 1
        e.ns = keep
    else:
        _drop_streams_ended[METHOD](e, ws, t)


@always_inline
def _amounts_rate[METHOD: Int](e: PkEng, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, at: Int):
    """The amounts' right-hand side of a tangent unit at its present state, m = n / 2 words into ws[at ..] (module
    note THE DOSE DIRECTIONS: read just before and just after a bolus whose arrival a lag moves). The ODE units: the
    catalogue's own `pk_rhs` over the first m states and the subject's half of the row. The linear unit: K x, K the
    first m rows and columns of its 2 m x 2 m matrix (the infusions' rates are the same on both sides of a bolus and
    are left out of this one). Called under the tangent methods' `comptime if` alone."""
    var mh = e.n // 2
    comptime if METHOD == PK_METHOD_EXPM_TANGENT:
        for i in range(mh):
            var acc = Float32(0)
            for k in range(mh):
                acc = pk_fma(prm[unsafe_offset=pb + i + k * e.n], ws[unsafe_offset=e.x + k], acc)
            ws[unsafe_offset=at + i] = acc
    else:
        pk_rhs(prm, pb, spec, mh, ws, e.x, ws, e.r, ws, at)


def _start_dose[METHOD: Int, St: PkModalState](mut e: PkEng, mut st: St, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr,
                                               dmod: FPtr, db: Int, t: Float32, amt: Float32, rate: Float32,
                                               c: Int) -> Int:
    """A dose arriving now: a bolus into x, or a new infusion stream. `prm`, `pb`, `spec` are read by a tangent
    unit's lag direction alone (module note THE DOSE DIRECTIONS); every other instantiation holds none of that."""
    if rate == Float32(0):
        comptime if METHOD == PK_METHOD_MODAL:
            # as before lane w802: the bioavailable amount by the dose modifiers' F
            st.modal_bolus(c, pk_m(dmod[unsafe_offset=db + c], amt))
        elif METHOD == PK_METHOD_MODAL_X:
            # the record's amount: this variant's state applies its own bioavailability (`PkModalState`), and the
            # dose modifiers' F times the infusions
            st.modal_bolus(c, amt)
        elif (METHOD == PK_METHOD_RK45_TANGENT or METHOD == PK_METHOD_BDF_TANGENT
              or METHOD == PK_METHOD_EXPM_TANGENT):
            # a tangent unit: the amounts' own statement, and for a dose direction its derivative (v1 is free here:
            # 2 m words, the right-hand side before the bolus and after it)
            var mh = e.n // 2
            var dbio = Float32(0)
            var dlag = Float32(0)
            if c < mh:
                dbio = dmod[unsafe_offset=db + mh + c]
                dlag = dmod[unsafe_offset=db + e.n + mh + c]
            if dlag != Float32(0):
                _amounts_rate[METHOD](e, ws, prm, pb, spec, e.v1)
            ws[unsafe_offset=e.x + c] = pk_fma(dmod[unsafe_offset=db + c], amt, ws[unsafe_offset=e.x + c])
            if dbio != Float32(0):
                ws[unsafe_offset=e.x + mh + c] = pk_fma(dbio, amt, ws[unsafe_offset=e.x + mh + c])
            if dlag != Float32(0):
                _amounts_rate[METHOD](e, ws, prm, pb, spec, e.v1 + mh)
                for i in range(mh):
                    ws[unsafe_offset=e.x + mh + i] = pk_fma(
                        dlag, pk_s(ws[unsafe_offset=e.v1 + i], ws[unsafe_offset=e.v1 + mh + i]),
                        ws[unsafe_offset=e.x + mh + i])
        else:
            ws[unsafe_offset=e.x + c] = pk_fma(dmod[unsafe_offset=db + c], amt, ws[unsafe_offset=e.x + c])
        return PK_OK
    var rr = Float32(0)
    var dd = Float32(0)
    var status = _infusion(e.n, dmod, db, amt, rate, c, rr, dd)
    if status != PK_OK:
        return status
    comptime if (METHOD == PK_METHOD_RK45_TANGENT or METHOD == PK_METHOD_BDF_TANGENT
                 or METHOD == PK_METHOD_EXPM_TANGENT):
        # a tangent unit's dose direction (module note THE DOSE DIRECTIONS); 0 and 0 for every other direction
        var mh = e.n // 2
        if c < mh:
            var dbio = dmod[unsafe_offset=db + mh + c]
            var dlag = dmod[unsafe_offset=db + e.n + mh + c]
            var end = pk_a(t, dd)
            if dbio != Float32(0):
                if rate == Float32(-2.0):
                    # the rate F AMT / D moves: a stream into the derivative's compartment over the same time
                    status = _push_stream(e, ws, pk_q(pk_m(dbio, amt), dd), end, mh + c)
                elif dd > Float32(0):
                    # the end t + F AMT / r moves by dF AMT / r: r times that is owed at the end
                    status = _push_stream(e, ws, pk_m(dbio, amt), end, e.n + mh + c)
                else:
                    # no duration (F AMT is 0): the infusion that a larger F opens ends here
                    ws[unsafe_offset=e.x + mh + c] = pk_fma(dbio, amt, ws[unsafe_offset=e.x + mh + c])
            if dlag != Float32(0) and dd > Float32(0) and status == PK_OK:
                # both edges move with the lag: the rate leaves the derivative now and is owed at the end
                var edge = pk_m(rr, dlag)
                ws[unsafe_offset=e.x + mh + c] = pk_s(ws[unsafe_offset=e.x + mh + c], edge)
                status = _push_stream(e, ws, edge, end, e.n + mh + c)
            # the modelled rate's and the modelled duration's directions (audit w1116a): each moves the rate for the
            # infusion's time (a stream into the derivative's compartment) and the end (the rate times the end's
            # derivative, owed there); what the two give sums to nothing, as the amount delivered, F AMT, does not move
            var drate = dmod[unsafe_offset=db + 2 * e.n + mh + c]
            var ddur = dmod[unsafe_offset=db + 3 * e.n + mh + c]
            if drate != Float32(0) and rate == Float32(-1.0) and dd > Float32(0) and status == PK_OK:
                # RATE -1: the rate R by dR; the end t + F AMT / R by -(F AMT / R^2) dR, so -(F AMT / R) dR = -dd dR
                status = _push_stream(e, ws, drate, end, mh + c)
                if status == PK_OK:
                    status = _push_stream(e, ws, -pk_m(dd, drate), end, e.n + mh + c)
            if ddur != Float32(0) and rate == Float32(-2.0) and status == PK_OK:
                # RATE -2: the rate F AMT / D by -(F AMT / D^2) dD = -(r / D) dD; the end t + D by dD, so r dD
                status = _push_stream(e, ws, -pk_q(pk_m(rr, ddur), dd), end, mh + c)
                if status == PK_OK:
                    status = _push_stream(e, ws, pk_m(rr, ddur), end, e.n + mh + c)
            if status != PK_OK:
                return status
    if dd > Float32(0):
        status = _push_stream(e, ws, rr, pk_a(t, dd), c)
        comptime if METHOD == PK_METHOD_MODAL_X or METHOD == PK_METHOD_ANALYTIC3:
            if status == PK_OK:
                # a train of one (`_XW`)
                var kind = _rate_kind(rate)
                _stream_side[METHOD](e, ws, kind, dd, Float32(0), 1, rr, Float32(0))
                comptime if METHOD == PK_METHOD_MODAL or METHOD == PK_METHOD_MODAL_X:
                    st.modal_stream(c, rr, kind, dd, True, 1)
        return status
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
        var te = ws[unsafe_offset=e.st + s * _SW + 1]
        if te > e.t_cur:
            h = pk_min(h, te)
    for p in range(e.npq):
        var te = _pending_time(ws, e.pq + p * _PW)
        if te > e.t_cur:
            h = pk_min(h, te)
    var stop = e.next_stop
    while stop < e.r_end:  # driver-loop: over the rows at t_cur (the cursor only moves forward over one subject's rows)
        var ts = rf[unsafe_offset=stop * RFS]
        var ev = Int(ri[unsafe_offset=stop * RIS])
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
    comptime if METHOD == PK_METHOD_RK45_TANGENT or METHOD == PK_METHOD_BDF_TANGENT:
        var bound_t = _horizon[RFS, RIS](e, ws, rf, ri)
        pk_ode_begin_tangent[METHOD](e.ode, ws, prm, pb, spec, e.r, e.t_cur, bound_t)


def _prop_to[METHOD: Int, St: PkModalState](mut e: PkEng, mut st: St, ws: FPtr, piv: IPtr, prm: FPtr, pb: Int,
                                            spec: IPtr, route: Int, tt: Float32, bound: Float32, dst: FPtr, db: Int,
                                            want: Bool) -> Int:
    """Bring the subject to time tt (never stepping past `bound`); with `want`, write the state at tt to dst[db..]
    (the modal state is the caller's: it is read there, nothing is written)."""
    var n = e.n
    comptime if (METHOD == PK_METHOD_ANALYTIC3 or METHOD == PK_METHOD_EXPM or METHOD == PK_METHOD_MODAL
                 or METHOD == PK_METHOD_MODAL_X or METHOD == PK_METHOD_EXPM_TANGENT):
        var d = pk_s(tt, e.t_cur)
        if d > Float32(0):
            comptime if METHOD == PK_METHOD_ANALYTIC3:
                pk3_advance(route, ws, e.prop, ws, e.x, ws, e.r, d, ws, e.v0)
            else:
                comptime if METHOD == PK_METHOD_MODAL or METHOD == PK_METHOD_MODAL_X:
                    st.modal_advance(d, ws, e.r, n)
                else:
                    var status = pk_expm_affine(ws, e.prop, piv, e.ode.piv, n, prm, pb, ws, e.r, d, ws, e.x, ws, e.v1,
                                                ws, e.mat)
                    if status != PK_EXPM_OK:
                        return PK_ERR_SINGULAR if status == PK_EXPM_SINGULAR else PK_ERR_NONFINITE
                    for i in range(n):
                        ws[unsafe_offset=e.x + i] = ws[unsafe_offset=e.v1 + i]
            e.t_cur = tt
        comptime if METHOD != PK_METHOD_MODAL and METHOD != PK_METHOD_MODAL_X:
            if want:
                for i in range(n):
                    dst[unsafe_offset=db + i] = ws[unsafe_offset=e.x + i]
        return PK_OK
    else:
        # the stop and the bound in the piece's time (the steps run from 0 at its start), converted once
        var tl = pk_ode_local(e.ode, tt)
        var bl = pk_ode_local(e.ode, bound)
        while e.ode.t < tl:  # driver-loop: over the accepted steps of one subject (capped by max_steps)
            comptime if METHOD == PK_METHOD_RK45_TANGENT or METHOD == PK_METHOD_BDF_TANGENT:
                var status_t = pk_ode_step_tangent[METHOD](e.ode, ws, piv, prm, pb, spec, e.r, bl)
                if status_t != PK_ODE_OK:
                    return status_t
            else:
                var status = pk_ode_step(e.ode, ws, piv, prm, pb, spec, e.r, bl)
                if status != PK_ODE_OK:
                    return status
        e.t_cur = tt
        if want:
            pk_ode_eval(e.ode, ws, tt, dst, db)
        return PK_OK


def _apply_pending[METHOD: Int, St: PkModalState](mut e: PkEng, mut st: St, ws: FPtr, prm: FPtr, pb: Int,
                                                  spec: IPtr, dmod: FPtr, db: Int, te: Float32) -> Int:
    """Every pending dose due at or before te, in (time, sequence) order (`prm`, `pb`, `spec`: `_start_dose`'s)."""
    while True:  # driver-loop: over the doses due now (each removes or advances one pending series)
        var best = -1
        var bt = Float32(0)
        var bs = Float32(0)
        for p in range(e.npq):
            var at = e.pq + p * _PW
            var tp = _pending_time(ws, at)
            if tp <= te and (best < 0 or tp < bt or (tp == bt and ws[unsafe_offset=at + 7] < bs)):
                best = p
                bt = tp
                bs = ws[unsafe_offset=at + 7]
        if best < 0:
            return PK_OK
        var at = e.pq + best * _PW
        var status = _start_dose[METHOD, St](e, st, ws, prm, pb, spec, dmod, db,te, ws[unsafe_offset=at + 2], ws[unsafe_offset=at + 3], Int(ws[unsafe_offset=at + 4]))
        if status != PK_OK:
            return status
        var k = Int(ws[unsafe_offset=at + 5]) + 1
        if k > Int(ws[unsafe_offset=at + 6]):
            for p in range(best, e.npq - 1):
                for w in range(_PW):
                    ws[unsafe_offset=e.pq + p * _PW + w] = ws[unsafe_offset=e.pq + (p + 1) * _PW + w]
            e.npq -= 1
        else:
            ws[unsafe_offset=at + 5] = Float32(k)
            ws[unsafe_offset=at + 7] = Float32(e.seq)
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
        comptime if METHOD == PK_METHOD_MODAL_X or METHOD == PK_METHOD_ANALYTIC3:
            _end_streams[METHOD, St](e, st, ws, te)
        else:
            _drop_streams_ended[METHOD](e, ws, te)
        if use_pending:
            status = _apply_pending[METHOD, St](e, st, ws, prm, pb, spec, dmod, db, te)
            if status != PK_OK:
                return status
        _rates[METHOD](e, ws)
        _restart[METHOD, RFS, RIS](e, ws, prm, pb, spec, rf, ri)
    return PK_OK  # not reached: the loop returns


def _reset[METHOD: Int, St: PkModalState](mut e: PkEng, mut st: St, ws: FPtr):
    comptime if METHOD == PK_METHOD_MODAL or METHOD == PK_METHOD_MODAL_X:
        st.modal_reset()
        for i in range(e.n):
            ws[unsafe_offset=e.r + i] = Float32(0)
    else:
        for i in range(e.n):
            ws[unsafe_offset=e.x + i] = Float32(0)
            ws[unsafe_offset=e.r + i] = Float32(0)
    e.ns = 0
    e.npq = 0


# ---------------------------------------------------------------- steady state
@always_inline
def _ss_tested[METHOD: Int](n: Int) -> Int:
    """The states a steady-state iteration compares: all n; for RK45's tangent unit (lane w1116) the amounts alone,
    the first n / 2, so the iteration stops at the interval where the plain run stops and the last n / 2 states
    are the derivative of exactly those intervals. Every other method: n, the bound the loops had."""
    comptime if METHOD == PK_METHOD_RK45_TANGENT:
        return n // 2
    else:
        return n


@always_inline
def _ss_matrix[METHOD: Int](n: Int) -> Int:
    """The order of the rate matrix K at the head of a subject's parameter row: n; a tangent unit's row (lane
    w1116) begins with the subject's own K, of the amounts' order n / 2."""
    comptime if METHOD == PK_METHOD_RK45_TANGENT or METHOD == PK_METHOD_BDF_TANGENT:
        return n // 2
    else:
        return n


def _ss_numeric[METHOD: Int, St: PkModalState, RFS: Int, RIS: Int](
    mut e: PkEng, mut st: St, ws: FPtr, piv: IPtr, prm: FPtr, pb: Int, spec: IPtr, dmod: FPtr, db: Int, rf: FPtr,
    ri: IPtr, opt: PkOptions, amt: Float32, rate: Float32, ii: Float32, c: Int
) -> Int:
    """The pre-dose periodic state by repeated intervals from zero, in local time (arrival at 0). On return x holds
    it and the streams hold the earlier infusions still running, with local end times. (Workspace propagators only:
    the closed-form ones have their steady state in closed form.)"""
    var n = e.n
    for i in range(n):
        ws[unsafe_offset=e.x + i] = Float32(0)
    e.ns = 0
    e.ss_mode = True
    e.ss_end = ii
    var converged = False
    # smoke2-pharm, 2026-11-30: the previous pre-dose state is kept in v0 (unused by these propagators; was v1, which
    # the expm propagator `_prop_to` writes its result into, so every interval compared the new state with itself
    # and the iteration stopped after ONE interval: test_pmx_numerics steady_state_closed_form_and_iterated)
    for _ in range(opt.max_ss_iter):  # driver-loop: over the steady-state intervals of one subject
        for i in range(n):
            ws[unsafe_offset=e.v0 + i] = ws[unsafe_offset=e.x + i]
        e.t_cur = Float32(0)
        _drop_streams_ended[METHOD](e, ws, Float32(0))
        var status = _start_dose[METHOD, St](e, st, ws, prm, pb, spec, dmod, db,Float32(0), amt, rate, c)
        if status != PK_OK:
            e.ss_mode = False
            return status
        _rates[METHOD](e, ws)
        _restart[METHOD, RFS, RIS](e, ws, prm, pb, spec, rf, ri)
        status = _advance[METHOD, St, RFS, RIS](e, st, ws, piv, prm, pb, spec, dmod, db, rf, ri, opt.route, ii, False)
        if status == PK_OK:
            status = _prop_to[METHOD, St](e, st, ws, piv, prm, pb, spec, opt.route, ii, ii, ws, 0, False)
        if status != PK_OK:
            e.ss_mode = False
            return status
        for s in range(e.ns):
            ws[unsafe_offset=e.st + s * _SW + 1] = pk_s(ws[unsafe_offset=e.st + s * _SW + 1], ii)
        converged = True
        for i in range(_ss_tested[METHOD](n)):
            var tol = pk_fma(opt.ss_rtol, pk_abs(ws[unsafe_offset=e.x + i]), opt.ss_atol)
            if not (pk_abs(pk_s(ws[unsafe_offset=e.x + i], ws[unsafe_offset=e.v0 + i])) <= tol):
                converged = False
        if converged:
            break
    e.ss_mode = False
    _drop_streams_ended[METHOD](e, ws, Float32(0))
    return PK_OK if converged else PK_ERR_SS


def _ss_steady_linear[METHOD: Int](mut e: PkEng, ws: FPtr, piv: IPtr, prm: FPtr, pb: Int, u: Float32, c: Int,
                                   du: Float32) -> Int:
    """The matrix-exponential propagator's steady-state infusion: x = -K^-1 r for dx/dt = K x + r, r = u into
    compartment c (the linear tangent unit alone: and `du`, the rate's derivative along a dose direction, into the
    derivative's compartment n / 2 + c; every other instantiation never reads `du`), K the subject's n x n
    column-major words at prm[pb ..]. One LU of K and one solve
    (core/lu_inverse.mojo, the factors the exponential's Pade quotient takes), then the proof that the system settles
    at x (module note): P = exp(K / ||K||_1), squared until ||P||_1 <= 1/2. The exponential's workspace at e.prop is
    free between its calls: it holds K's factors, then the squarings' second matrix; e.mat holds P."""
    var n = e.n
    var nn = n * n
    var norm = pk_onenorm(prm, pb, n)
    pk_copy(prm, pb, ws, e.prop, nn)
    var info = lu_factor(ws, e.prop, n, piv, e.ode.piv)
    # a pivot at or below the rounding of K's own entries is a zero pivot: (n + 2) 2^-23 ||K||_1, the bound
    # pkpd/expm_bodies.mojo `_closed` puts on a column that sums to nothing
    var tiny = pk_m(pk_m(Float32(n + 2), Float32(1.1920928955078125e-07)), norm)
    var singular = info != Int32(0)
    for j in range(n):
        if not (pk_abs(ws[unsafe_offset=e.prop + j + j * n]) > tiny):
            singular = True
    if singular:
        return PK_ERR_SINGULAR
    for i in range(n):
        ws[unsafe_offset=e.x + i] = Float32(0)
    ws[unsafe_offset=e.x + c] = -u
    comptime if METHOD == PK_METHOD_EXPM_TANGENT:
        if du != Float32(0):
            ws[unsafe_offset=e.x + n // 2 + c] = -du
    lu_solve_columns(ws, e.prop, ws, e.x, n, piv, e.ode.piv, 1)
    for i in range(n):
        if not pk_finite(ws[unsafe_offset=e.x + i]):
            return PK_ERR_NONFINITE
    var scale = pk_q(Float32(1.0), norm)
    for w in range(nn):
        ws[unsafe_offset=e.mat + w] = pk_m(scale, prm[unsafe_offset=pb + w])
    var status = pk_expm(ws, e.prop, piv, e.ode.piv, n, ws, e.mat, ws, e.mat)
    if status != PK_EXPM_OK:
        return PK_ERR_SINGULAR if status == PK_EXPM_SINGULAR else PK_ERR_NONFINITE
    var at = e.mat
    var other = e.prop
    for _ in range(_SS_DOUBLINGS):  # driver-loop: over the squarings of one subject's matrix (each doubles the time)
        var p = pk_onenorm(ws, at, n)
        if p <= Float32(0.5):
            return PK_OK
        if not pk_finite(p):
            return PK_ERR_SS
        pk_mm(ws, at, ws, at, ws, other, n)
        var held = at
        at = other
        other = held
    return PK_ERR_SS


def _ss_steady_numeric[METHOD: Int, St: PkModalState, RFS: Int, RIS: Int](
    mut e: PkEng, mut st: St, ws: FPtr, piv: IPtr, prm: FPtr, pb: Int, spec: IPtr, rf: FPtr, ri: IPtr,
    opt: PkOptions, u: Float32, c: Int, du: Float32
) -> Int:
    """The ODE propagators' steady-state infusion: the integrator's own trajectory from the zero state under the rate
    u into compartment c, over spans in local time that double from 1 / ||K||_1, until the state at the end of a span
    agrees with the state at its start (module note: why integration, and why the spans double). On return x holds
    the state and no stream runs. A tangent unit alone: `du`, the rate's derivative along a dose direction, runs into
    the derivative's compartment n / 2 + c beside it."""
    var n = e.n
    for i in range(n):
        ws[unsafe_offset=e.x + i] = Float32(0)
    e.ns = 0
    var status = _push_stream(e, ws, u, pk_inf(), c)
    comptime if METHOD == PK_METHOD_RK45_TANGENT or METHOD == PK_METHOD_BDF_TANGENT:
        if du != Float32(0) and status == PK_OK:
            status = _push_stream(e, ws, du, pk_inf(), n // 2 + c)
    _rates[METHOD](e, ws)
    var norm = pk_onenorm(prm, pb, _ss_matrix[METHOD](n))
    var span = Float32(1.0)
    if norm > Float32(0) and pk_finite(norm):
        span = pk_q(Float32(1.0), norm)
    var spans = opt.max_ss_iter if opt.max_ss_iter < _SS_DOUBLINGS else _SS_DOUBLINGS
    var converged = False
    e.ss_mode = True
    for _ in range(spans):  # driver-loop: over the spans of one subject's steady-state infusion (each twice the last)
        if status != PK_OK:
            break
        for i in range(n):
            ws[unsafe_offset=e.v0 + i] = ws[unsafe_offset=e.x + i]
        e.t_cur = Float32(0)
        e.ss_end = span
        _restart[METHOD, RFS, RIS](e, ws, prm, pb, spec, rf, ri)
        status = _prop_to[METHOD, St](e, st, ws, piv, prm, pb, spec, opt.route, span, span, ws, 0, False)
        if status != PK_OK:
            break
        converged = True
        for i in range(_ss_tested[METHOD](n)):
            var tol = pk_fma(opt.ss_rtol, pk_abs(ws[unsafe_offset=e.x + i]), opt.ss_atol)
            if not (pk_abs(pk_s(ws[unsafe_offset=e.x + i], ws[unsafe_offset=e.v0 + i])) <= tol):
                converged = False
        if converged:
            break
        span = pk_m(Float32(2.0), span)
    e.ss_mode = False
    e.ns = 0
    if status != PK_OK:
        return status
    return PK_OK if converged else PK_ERR_SS


def _ss_steady[METHOD: Int, St: PkModalState, RFS: Int, RIS: Int](
    mut e: PkEng, mut st: St, ws: FPtr, piv: IPtr, prm: FPtr, pb: Int, spec: IPtr, dmod: FPtr, db: Int, rf: FPtr,
    ri: IPtr, opt: PkOptions, su: Float32, rate: Float32, c: Int
) -> Int:
    """THE STEADY-STATE INFUSION (module note): the state under an infusion into compartment c that has gone on for
    ever at the rate su (the record's RATE, or the compartment's modelled rate; `rate` is the record's word), every
    stream empty. Bioavailability multiplies the rate; a modal state applies its own."""
    var n = e.n
    e.ns = 0
    comptime if METHOD == PK_METHOD_MODAL or METHOD == PK_METHOD_MODAL_X:
        st.modal_ss_const(c, su, _rate_kind(rate))
        return PK_OK
    else:
        var u = pk_m(dmod[unsafe_offset=db + c], su)
        # a tangent unit's dose direction (module note THE DOSE DIRECTIONS): the rate F su moves by dF su
        var du = Float32(0)
        comptime if (METHOD == PK_METHOD_RK45_TANGENT or METHOD == PK_METHOD_BDF_TANGENT
                     or METHOD == PK_METHOD_EXPM_TANGENT):
            if c < n // 2:
                du = pk_m(dmod[unsafe_offset=db + n // 2 + c], su)
                if rate == Float32(-1.0):
                    # the modelled rate's direction: the rate F R moves by F dR (0 for every other direction)
                    du = pk_fma(dmod[unsafe_offset=db + c], dmod[unsafe_offset=db + 2 * n + n // 2 + c], du)
        comptime if METHOD == PK_METHOD_ANALYTIC3:
            for i in range(n):
                ws[unsafe_offset=e.v1 + i] = Float32(0)
            ws[unsafe_offset=e.v1 + c] = u
            pk3_ss_const(opt.route, ws, e.prop, ws, e.v1, ws, e.x, ws, e.v0)
            return PK_OK
        else:
            comptime if METHOD == PK_METHOD_EXPM or METHOD == PK_METHOD_EXPM_TANGENT:
                return _ss_steady_linear[METHOD](e, ws, piv, prm, pb, u, c, du)
            else:
                return _ss_steady_numeric[METHOD, St, RFS, RIS](e, st, ws, piv, prm, pb, spec, rf, ri, opt, u, c, du)


@always_inline
def _ss_superpose[METHOD: Int, St: PkModalState](mut e: PkEng, mut st: St, ws: FPtr) -> Int:
    """SS = 2: the state kept before the steady state is added to it, and the infusions that were running then run
    again (their side words come back with them; a modal state kept their rates through the steady state and is not
    told)."""
    comptime if METHOD == PK_METHOD_MODAL or METHOD == PK_METHOD_MODAL_X:
        st.modal_add_saved()
    else:
        for i in range(e.n):
            ws[unsafe_offset=e.x + i] = pk_a(ws[unsafe_offset=e.xs + i], ws[unsafe_offset=e.x + i])
    for s in range(e.nsv):
        var at = e.sv + s * _SW
        var status = _push_stream(e, ws, ws[unsafe_offset=at], ws[unsafe_offset=at + 1], Int(ws[unsafe_offset=at + 2]))
        if status != PK_OK:
            return status
        comptime if METHOD == PK_METHOD_MODAL_X or METHOD == PK_METHOD_ANALYTIC3:
            var side = _sx[METHOD](e)
            for w in range(_XW):
                ws[unsafe_offset=side + (e.ns - 1) * _XW + w] = ws[unsafe_offset=side + (PK_STREAMS_MAX + s) * _XW + w]
    return PK_OK


@always_inline
def _ss_begin[METHOD: Int, St: PkModalState](mut e: PkEng, mut st: St, ws: FPtr, ss: Int):
    """A steady-state record's first step: SS 1 resets the subject; SS 2 keeps the state and the running infusions
    (the closed form's and PK_METHOD_MODAL_X's with their side words) to add them back (`_ss_superpose`)."""
    if ss == 1:
        _reset[METHOD, St](e, st, ws)
    else:
        comptime if METHOD == PK_METHOD_MODAL or METHOD == PK_METHOD_MODAL_X:
            st.modal_save()
        else:
            for i in range(e.n):
                ws[unsafe_offset=e.xs + i] = ws[unsafe_offset=e.x + i]
        comptime if METHOD == PK_METHOD_MODAL_X or METHOD == PK_METHOD_ANALYTIC3:
            var side = _sx[METHOD](e)
            for w in range(e.ns * _XW):
                ws[unsafe_offset=side + PK_STREAMS_MAX * _XW + w] = ws[unsafe_offset=side + w]
        for w in range(e.ns * _SW):
            ws[unsafe_offset=e.sv + w] = ws[unsafe_offset=e.st + w]
        e.nsv = e.ns
        e.ns = 0


def _ss_carry[METHOD: Int, St: PkModalState, RFS: Int, RIS: Int](
    mut e: PkEng, mut st: St, ws: FPtr, piv: IPtr, prm: FPtr, pb: Int, spec: IPtr, dmod: FPtr, db: Int, rf: FPtr,
    ri: IPtr, route: Int, t: Float32
) -> Int:
    """SS 2 under a lag time (lane w1091): the regimen was placed at its last dose at or before the record's time t, a part
    of an interval ago. It alone goes on to t, its own infusions with it (the doses pending from earlier records wait, as in
    a steady-state interval), and there the kept state is added to it. A modal state put its rates of the kept infusions aside
    before the regimen was placed; they come back with the kept state."""
    e.ss_mode = True
    e.ss_end = t
    _rates[METHOD](e, ws)
    _restart[METHOD, RFS, RIS](e, ws, prm, pb, spec, rf, ri)
    var status = _advance[METHOD, St, RFS, RIS](e, st, ws, piv, prm, pb, spec, dmod, db, rf, ri, route, t, True)
    if status == PK_OK:
        status = _prop_to[METHOD, St](e, st, ws, piv, prm, pb, spec, route, t, t, ws, 0, False)
    e.ss_mode = False
    if status != PK_OK:
        return status
    comptime if METHOD == PK_METHOD_MODAL_X:
        st.modal_rates_back()
    return _ss_superpose[METHOD, St](e, st, ws)


def _ss_dose[METHOD: Int, St: PkModalState, RFS: Int, RIS: Int](
    mut e: PkEng, mut st: St, ws: FPtr, piv: IPtr, prm: FPtr, pb: Int, spec: IPtr, dmod: FPtr, db: Int, rf: FPtr,
    ri: IPtr, opt: PkOptions, t: Float32, amt: Float32, rate: Float32, ii: Float32, c: Int, ss: Int, addl: Int
) -> Int:
    var n = e.n
    var alag = dmod[unsafe_offset=db + n + c]
    comptime if METHOD == PK_METHOD_MODAL:
        # not reached: a fit with a steady-state dose into a compartment whose lag it estimates runs PK_METHOD_MODAL_X
        # (nlme/records.mojo `nlme_dose_param_check`), and no other lag is above 0
        if ss == 2 and alag > Float32(0):
            return PK_ERR_SS2_LAG
    comptime if METHOD != PK_METHOD_MODAL:
        # the steady-state infusion record (AMT 0 with a RATE): II 0, no ADDL, RATE > 0 or the modelled rate.
        # PK_METHOD_MODAL has no such record (module note): its instantiation holds neither this test nor the body
        if amt == Float32(0) and rate != Float32(0):
            if ii != Float32(0) or addl != 0:
                return PK_ERR_RECORD
            var su = rate
            if rate == Float32(-1.0):
                su = dmod[unsafe_offset=db + 2 * n + c]
            if not (su > Float32(0)):
                return PK_ERR_RATE
            _ss_begin[METHOD, St](e, st, ws, ss)
            var steady = _ss_steady[METHOD, St, RFS, RIS](e, st, ws, piv, prm, pb, spec, dmod, db, rf, ri, opt, su,
                                                          rate, c)
            if steady == PK_OK and ss == 2:
                steady = _ss_superpose[METHOD, St](e, st, ws)
            e.t_cur = t
            return steady
    _ss_begin[METHOD, St](e, st, ws, ss)
    var status = PK_OK
    # the periodic regime's place: the first dose of the placed cycle at t0 = TIME + ALAG - J II <= TIME
    var jj = 0
    if alag > Float32(0):
        jj = Int(pk_q(alag, ii)) + 1
        comptime if METHOD == PK_METHOD_MODAL_X:
            if ss == 2:
                st.modal_rates_aside()
    var t0 = pk_s(pk_a(t, alag), pk_m(Float32(jj), ii))
    comptime if METHOD == PK_METHOD_ANALYTIC3 or METHOD == PK_METHOD_MODAL or METHOD == PK_METHOD_MODAL_X:
        var bolus = rate == Float32(0)
        var rr = Float32(0)
        var dd = Float32(0)
        if not bolus:
            status = _infusion(n, dmod, db, amt, rate, c, rr, dd)
            if status != PK_OK:
                return status
            comptime if METHOD != PK_METHOD_MODAL:
                # any count of overlapping infusions is served (one train, a closed-form sum); only a duration of
                # more intervals than the count of a train stays exact for is not
                if not (pk_q(dd, ii) < _SS_INTERVALS_MAX):
                    return PK_ERR_QUEUE
        comptime if METHOD == PK_METHOD_MODAL:
            # as before lane w802: the bioavailable bolus by the dose modifiers' F, or the rate
            st.modal_ss(c, pk_m(dmod[unsafe_offset=db + c], amt) if bolus else rr, ii, dd, bolus, PK_RATE_GIVEN)
        elif METHOD == PK_METHOD_MODAL_X:
            # a bolus as the record's amount (the state applies its bioavailability); an infusion with its kind
            st.modal_ss(c, amt if bolus else rr, ii, dd, bolus, _rate_kind(rate))
        else:
            for i in range(n):
                ws[unsafe_offset=e.v1 + i] = Float32(0)
            ws[unsafe_offset=e.v1 + c] = pk_m(dmod[unsafe_offset=db + c], amt) if bolus else rr
            pk3_ss_state(opt.route, ws, e.prop, ws, e.v1, ii, dd, bolus, ws, e.x, ws, e.v0)
        e.ns = 0
        if not bolus:
            var m = pk3_overlap(ii, dd)
            comptime if METHOD == PK_METHOD_MODAL:
                # as before lane w802: the m earlier infusions still running, a stream each
                for k in range(1, m + 1):
                    status = _push_stream(e, ws, rr, pk_s(dd, pk_m(Float32(k), ii)), c)
                    if status != PK_OK:
                        return status
            else:
                # ONE train (`_XW`), its first end the oldest one's, (dd - m ii) + t0 once placed below, the next
                # ones ii apart (lane w802: m streams overflowed the queue past 32 intervals)
                if m > 0:
                    status = _push_stream(e, ws, pk_m(Float32(m), rr), pk_s(dd, pk_m(Float32(m), ii)), c)
                    if status != PK_OK:
                        return status
                    _stream_side[METHOD](e, ws, _rate_kind(rate), dd, ii, m, rr, t0)
                    comptime if METHOD == PK_METHOD_MODAL_X:
                        st.modal_stream(c, rr, _rate_kind(rate), dd, True, m)
    else:
        status = _ss_numeric[METHOD, St, RFS, RIS](e, st, ws, piv, prm, pb, spec, dmod, db, rf, ri, opt, amt, rate,
                                                    ii, c)
        if status != PK_OK:
            return status
    for s in range(e.ns):
        ws[unsafe_offset=e.st + s * _SW + 1] = pk_a(ws[unsafe_offset=e.st + s * _SW + 1], t0)
    if ss == 2 and jj == 0:
        status = _ss_superpose[METHOD, St](e, st, ws)
        if status != PK_OK:
            return status
    e.t_cur = t0
    status = _start_dose[METHOD, St](e, st, ws, prm, pb, spec, dmod, db,t0, amt, rate, c)
    if status != PK_OK:
        return status
    comptime if METHOD != PK_METHOD_MODAL:
        if ss == 2 and jj != 0:
            status = _ss_carry[METHOD, St, RFS, RIS](e, st, ws, piv, prm, pb, spec, dmod, db, rf, ri, opt.route, t)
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
    var evid = Int(ri[unsafe_offset=rec * RIS])
    var cmt = Int(ri[unsafe_offset=rec * RIS + 1])
    return PkRec(rf[unsafe_offset=rec * RFS], rf[unsafe_offset=rec * RFS + 1], rf[unsafe_offset=rec * RFS + 2], rf[unsafe_offset=rec * RFS + 3], evid, cmt,
                 Int(ri[unsafe_offset=rec * RIS + 2]), Int(ri[unsafe_offset=rec * RIS + 3]), cmt - 1 if cmt > 0 else 0, evid == 0 or evid == 2,
                 evid == 1 or evid == 4)


def pk_engine_begin[METHOD: Int, RFS: Int](opt: PkOptions, wb: Int, pivb: Int, rf: FPtr, r0: Int, r1: Int) -> PkEng:
    """The engine of one subject's rows [r0, r1) (r1 > r0) laid out at workspace offset wb, at the first row's time."""
    var e = _layout[METHOD](opt, wb, pivb)
    e.r_end = r1
    e.next_stop = r0
    e.t_cur = rf[unsafe_offset=r0 * RFS]
    e.t_last = rf[unsafe_offset=(r1 - 1) * RFS]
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
        # II > 0 with SS or ADDL; the one record that takes II 0 is the steady-state infusion (SS, AMT 0, a RATE, no
        # ADDL: read only for a row the first test would refuse, so a valid row pays what it paid)
        if d.is_dose and (not pk_finite(d.amt) or not pk_finite(d.rate)
                          or ((d.ss > 0 or d.addl > 0) and not (d.ii > Float32(0))
                              and not (d.ss > 0 and d.addl == 0 and d.ii == Float32(0) and d.amt == Float32(0)
                                       and d.rate != Float32(0)))):
            return PK_ERR_RECORD
    t_prev = d.t
    if e.next_stop <= rec:
        e.next_stop = rec + 1
    if opt.dense:
        while e.next_stop < r1:  # driver-loop: the stopping-row cursor, forward only over one subject's rows
            var ev = Int(ri[unsafe_offset=e.next_stop * RIS])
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
            var alag = dmod[unsafe_offset=db + n + c]
            var k0 = 1
            if alag > Float32(0):
                k0 = 0
            else:
                status = _start_dose[METHOD, St](e, st, ws, prm, pb, spec, dmod, db,d.t, d.amt, d.rate, c)
            if status == PK_OK:
                status = _push_pending(e, ws, pk_a(d.t, alag), d.ii, d.amt, d.rate, c, k0, d.addl)
    if status == PK_OK:
        _rates[METHOD](e, ws)
        _restart[METHOD, RFS, RIS](e, ws, prm, pb, spec, rf, ri)
    return status


# ---------------------------------------------------------------- one subject
def pk_subject_run[METHOD: Int](opt: PkOptions, ws: FPtr, wb: Int, piv: IPtr, pivb: Int, prm: FPtr, pb: Int,
                                spec: IPtr, dmod: FPtr, db: Int, x0: FPtr, xb: Int, rf: FPtr, ri: IPtr, r0: Int,
                                r1: Int, dst: FPtr, stat: IPtr, sb: Int):
    """Simulate one subject's rows [r0, r1): the state at every row into dst[row * n ..], the statistics row into
    stat[sb .. sb + PK_STAT_WORDS)."""
    var n = opt.n
    stat[unsafe_offset=sb + 1] = Int32(-1)
    if r1 <= r0:
        stat[unsafe_offset=sb] = Int32(PK_OK)
        # the counters too (lane w70a-nan, 2026-12-14): the device column's stat buffer is a fresh uninitialised
        # device buffer and the host column's the caller's zero fill, so a word left unwritten here differed between
        # the columns (pharmadev be_suite, GPU job nvc1-0001, the same class)
        for w in range(2, PK_STAT_WORDS):  # small-loop(over the statistics row's counters)
            stat[unsafe_offset=sb + w] = Int32(0)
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
    comptime if METHOD == PK_METHOD_BDF or METHOD == PK_METHOD_BDF_TANGENT:
        # (the tangent system's Jacobian is constant where the catalogue's is: pkpd/tangent_bodies.mojo `pk_jac_tangent`)
        e.ode.jac_const = pk_jac_constant(spec)
    for i in range(n):
        # F >= 0, ALAG >= 0, finite initial amounts and dose modifiers (R and D are checked where a row uses them)
        if (not pk_finite(x0[unsafe_offset=xb + i]) or not (dmod[unsafe_offset=db + i] >= Float32(0)) or not pk_finite(dmod[unsafe_offset=db + i])
                or not (dmod[unsafe_offset=db + n + i] >= Float32(0)) or not pk_finite(dmod[unsafe_offset=db + n + i])):
            if status == PK_OK:
                status = PK_ERR_PARAMS
                fail = r0
    if status == PK_OK:
        for i in range(n):
            ws[unsafe_offset=e.x + i] = x0[unsafe_offset=xb + i]
            ws[unsafe_offset=e.r + i] = Float32(0)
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
    stat[unsafe_offset=sb] = Int32(status)
    stat[unsafe_offset=sb + 1] = Int32(fail)
    stat[unsafe_offset=sb + 2] = Int32(e.ode.nfev)
    stat[unsafe_offset=sb + 3] = Int32(e.ode.njev)
    stat[unsafe_offset=sb + 4] = Int32(e.ode.nlu)
    stat[unsafe_offset=sb + 5] = Int32(e.ode.nsteps)
