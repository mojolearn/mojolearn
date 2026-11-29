# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE STRUCTURAL MODEL CATALOGUE (lane nlme-1): closed-form linear
compartment models with first-order elimination, written once over jets
(nlme/jet.mojo) so each prediction carries its exact first and second
derivatives with respect to the structural parameters, and with a
third-order jet (`pk_modes[S, T3]`, Laplace's outer gradient only; lane
nlme-2) its third derivatives. `Modes = ModesN[1]` is what FO, FOCE and FOCEI
use, unchanged.

    code  model                         parameters (order)   NONMEM
    1     one compartment, IV           CL, V                ADVAN1 TRANS2
    2     one compartment, oral         KA, CL, V            ADVAN2 TRANS2
    3     two compartments, IV          CL, V1, Q, V2        ADVAN3 TRANS4
    4     two compartments, oral        KA, CL, V1, Q, V2    ADVAN4 TRANS4

The central concentration after a unit bolus into the dosing compartment is a
sum of exponential modes, C(t) = sum_m A_m exp(-lambda_m t) (`pk_modes`).

DOSING IS THE ONE ENGINE'S (lane pkpd-unify-1): the records run through the
dosing-event engine of pkpd/engine.mojo (EVID 0-4, bolus, infusion, ADDL,
SS 1 / 2 in closed form, resets; the same rules `mojolearn.pharmacometrics.
simulate` follows) with this model's modal state (`PkModal`: the running
superposition of the closed forms, exact for linear models) as its propagator
(`SubjectDose`). Bioavailability is 1 and there is no lag time. KA equal to an
elimination rate (a removable singularity of the oral forms) is not
special-cased.

The two-compartment rates are alpha = (s + sqrt(s^2 - 4 k10 k21)) / 2 and
beta = k10 k21 / alpha (the product form, which has no cancellation), with
s = k10 + k12 + k21.
"""
from nlme.arith import ml, sb, dv, nan32
from nlme.jet import JetN, jconst, jvar, jadd, jsub, jscale, jmul, jdiv, jexp, jsqrt, jrecip
from nlme.layout import (
    MODEL_ONE_CMT, MODEL_ONE_CMT_ORAL, MODEL_TWO_CMT, MODEL_TWO_CMT_ORAL, model_is_oral, RF_STRIDE, RI_STRIDE,
    RI_EVID, EVID_OBS,
)
from pkpd.bodies import FPtr, IPtr
from pkpd.codes import PK_MMAX, PK_METHOD_MODAL, PK_OK, PK_ROUTE_IV
from pkpd.engine import (
    PkModalState, PkEng, PkOptions, PK_STREAMS_MAX, PK_PENDING_MAX, pk_engine_begin, pk_record_read,
    pk_record_before, pk_record_after,
)
from pkpd.linear3_bodies import pk3_overlap


@fieldwise_init
struct ModesN[T: Int](ImplicitlyCopyable, Movable):
    """Up to three exponential modes of the unit-bolus response."""
    var n: Int
    var a0: JetN[Self.T]
    var a1: JetN[Self.T]
    var a2: JetN[Self.T]
    var l0: JetN[Self.T]
    var l1: JetN[Self.T]
    var l2: JetN[Self.T]


comptime Modes = ModesN[1]


@always_inline
def _no_modes[T: Int]() -> ModesN[T]:
    var z = jconst[T](Float32(0.0))
    return ModesN[T](0, z, z, z, z, z, z)


@fieldwise_init
struct TwoRates[T: Int](ImplicitlyCopyable, Movable):
    var alpha: JetN[Self.T]
    var beta: JetN[Self.T]
    var k21: JetN[Self.T]


@always_inline
def _two_cmt_rates[T: Int, //, S: Bool](cl: JetN[T], v1: JetN[T], q: JetN[T], v2: JetN[T]) -> TwoRates[T]:
    """alpha, beta and k21 of the two-compartment model."""
    var k10 = jdiv[S](cl, v1)
    var k12 = jdiv[S](q, v1)
    var k21 = jdiv[S](q, v2)
    var s = jadd[S](jadd[S](k10, k12), k21)
    var p = jmul[S](k10, k21)
    var disc = jsqrt[S](jsub[S](jmul[S](s, s), jscale[S](p, Float32(4.0))))
    var alpha = jscale[S](jadd[S](s, disc), Float32(0.5))
    var beta = jdiv[S](p, alpha)
    return TwoRates[T](alpha, beta, k21)


@always_inline
def pk_modes[S: Bool, T: Int = 1](model: Int, depot: Bool, pv: SIMD[DType.float32, 8]) -> ModesN[T]:
    """The modes of the unit-bolus central response for the dosing
    compartment (`depot` for an oral model's CMT 1), at parameter values `pv`
    (the model's order, jet variable k for parameter k)."""
    var m = _no_modes[T]()
    if model == MODEL_ONE_CMT or (model == MODEL_ONE_CMT_ORAL and not depot):
        var cl = jvar[T](pv[0], 0) if model == MODEL_ONE_CMT else jvar[T](pv[1], 1)
        var v = jvar[T](pv[1], 1) if model == MODEL_ONE_CMT else jvar[T](pv[2], 2)
        m.n = 1
        m.a0 = jrecip[S](v)
        m.l0 = jdiv[S](cl, v)
        return m
    if model == MODEL_ONE_CMT_ORAL:
        var ka = jvar[T](pv[0], 0)
        var cl = jvar[T](pv[1], 1)
        var v = jvar[T](pv[2], 2)
        var k = jdiv[S](cl, v)
        # c = KA / (V (KA - k))
        var c = jdiv[S](ka, jmul[S](v, jsub[S](ka, k)))
        m.n = 2
        m.a0 = c
        m.l0 = k
        m.a1 = jscale[S](c, Float32(-1.0))
        m.l1 = ka
        return m
    if model == MODEL_TWO_CMT or (model == MODEL_TWO_CMT_ORAL and not depot):
        var o = 0 if model == MODEL_TWO_CMT else 1
        var cl = jvar[T](pv[o], o)
        var v1 = jvar[T](pv[o + 1], o + 1)
        var q = jvar[T](pv[o + 2], o + 2)
        var v2 = jvar[T](pv[o + 3], o + 3)
        var r = _two_cmt_rates[S](cl, v1, q, v2)
        var alpha = r.alpha
        var beta = r.beta
        var k21 = r.k21
        var den = jmul[S](v1, jsub[S](alpha, beta))
        m.n = 2
        m.a0 = jdiv[S](jsub[S](alpha, k21), den)
        m.l0 = alpha
        m.a1 = jdiv[S](jsub[S](k21, beta), den)
        m.l1 = beta
        return m
    if model == MODEL_TWO_CMT_ORAL:
        var ka = jvar[T](pv[0], 0)
        var cl = jvar[T](pv[1], 1)
        var v1 = jvar[T](pv[2], 2)
        var q = jvar[T](pv[3], 3)
        var v2 = jvar[T](pv[4], 4)
        var r = _two_cmt_rates[S](cl, v1, q, v2)
        var alpha = r.alpha
        var beta = r.beta
        var k21 = r.k21
        var kv = jdiv[S](ka, v1)
        # A_alpha = KA (k21 - alpha) / (V1 (KA - alpha) (beta - alpha))
        m.a0 = jdiv[S](jmul[S](kv, jsub[S](k21, alpha)), jmul[S](jsub[S](ka, alpha), jsub[S](beta, alpha)))
        m.l0 = alpha
        # A_beta = KA (k21 - beta) / (V1 (KA - beta) (alpha - beta))
        m.a1 = jdiv[S](jmul[S](kv, jsub[S](k21, beta)), jmul[S](jsub[S](ka, beta), jsub[S](alpha, beta)))
        m.l1 = beta
        # A_ka = KA (k21 - KA) / (V1 (alpha - KA) (beta - KA))
        m.a2 = jdiv[S](jmul[S](kv, jsub[S](k21, ka)), jmul[S](jsub[S](alpha, ka), jsub[S](beta, ka)))
        m.l2 = ka
        m.n = 3
        return m
    return m


# ---------------------------------------------------------------- dosing: the one engine (lane pkpd-unify-1)
# TOMBSTONE: nlme-1's own dosing code (`_mode_dose`, `pk_dose`: every earlier dose of the subject superposed in closed
# form at every observation, and nlme/subject.mojo `obs_jet`'s loop over the dose records since the last reset) deleted
# 2026-11-29 by lane pkpd-unify-1: the estimator runs the dosing-event engine of pkpd/engine.mojo (PK_METHOD_MODAL)
# with the modal state below. Recoverable at origin/lane/post090-integrate dd1866cf39 (nlme/pk.mojo,
# nlme/subject.mojo).


@always_inline
def _gain[T: Int, //, S: Bool](lam: JetN[T], d: Float32) -> JetN[T]:
    """(1 - exp(-lambda d)) / lambda: what a unit rate puts into one mode over d."""
    var one = jconst[T](Float32(1.0))
    return jdiv[S](jsub[S](one, jexp[S](jscale[S](lam, -d))), lam)


@always_inline
def _ss_coef[T: Int, //, S: Bool](lam: JetN[T], ii: Float32, dur: Float32, bolus: Bool) -> JetN[T]:
    """One mode's steady-state factor just BEFORE a dose of a regimen repeated every ii (pkpd/linear3_bodies.mojo
    `pk3_ss_coef`, the same formula over jets): a bolus, exp(-l ii) / (1 - exp(-l ii)); an infusion lasting dur (any
    dur, also longer than ii, with m = ceil(dur / ii) - 1 earlier infusions still running, which the engine keeps as
    streams), sum_{k=1..m} gain(k ii) + exp(-l ((m + 1) ii - dur)) gain(dur) / (1 - exp(-l ii))."""
    var one = jconst[T](Float32(1.0))
    var eii = jexp[S](jscale[S](lam, -ii))
    var om = jsub[S](one, eii)
    if bolus:
        return jdiv[S](eii, om)
    var m = pk3_overlap(ii, dur)
    var s = jconst[T](Float32(0.0))
    for k in range(1, m + 1):  # driver-loop: over the earlier infusions still running (m from the data)
        s = jadd[S](s, _gain[S](lam, ml(Float32(k), ii)))
    var tail = jexp[S](jscale[S](lam, -sb(ml(Float32(m + 1), ii), dur)))
    tail = jdiv[S](jmul[S](tail, _gain[S](lam, dur)), om)
    return jadd[S](s, tail)


struct PkModal[T: Int, S: Bool](PkModalState):
    """The state of one subject under a catalogue model, in modal form: the central concentration is the sum of the
    modal amounts m_i, each decaying at its own rate lambda_i (the modes of `pk_modes`). A bolus of F AMT into a
    compartment adds F AMT A_i to every mode the compartment reaches (A_i: that compartment's unit-bolus coefficients;
    an oral model's central modes are the first ones of its depot modes, the same rates in the same order); an
    infusion of rate R adds R A_i gain_i over an interval. This is the superposition of the closed forms, kept as a
    running state, so a row costs one exponential per live mode whatever the number of earlier doses. Every value is
    a jet over the structural parameters (`S`: with the Hessian; `T`: third order for Laplace)."""

    var lam: InlineArray[JetN[Self.T], 3]
    var acen: InlineArray[JetN[Self.T], 3]   # unit-bolus coefficients of the central compartment (zero past ncen)
    var adep: InlineArray[JetN[Self.T], 3]   # of an oral model's depot
    var m: InlineArray[JetN[Self.T], 3]
    var kept: InlineArray[JetN[Self.T], 3]
    var nall: Int    # the model's modes
    var ncen: Int    # the modes a central dose reaches
    var oral: Bool
    var nlive: Int   # modes that may hold an amount (0 after a reset)
    var nkept: Int

    def __init__(out self, mc: ModesN[Self.T], md: ModesN[Self.T], oral: Bool):
        var z = jconst[Self.T](Float32(0.0))
        self.lam = InlineArray[JetN[Self.T], 3](fill=z)
        self.acen = InlineArray[JetN[Self.T], 3](fill=z)
        self.adep = InlineArray[JetN[Self.T], 3](fill=z)
        self.m = InlineArray[JetN[Self.T], 3](fill=z)
        self.kept = InlineArray[JetN[Self.T], 3](fill=z)
        self.oral = oral
        self.ncen = mc.n
        self.nall = md.n if oral else mc.n
        self.nlive = 0
        self.nkept = 0
        self.acen[0] = mc.a0
        self.acen[1] = mc.a1
        self.acen[2] = mc.a2
        if oral:
            self.lam[0] = md.l0
            self.lam[1] = md.l1
            self.lam[2] = md.l2
            self.adep[0] = md.a0
            self.adep[1] = md.a1
            self.adep[2] = md.a2
        else:
            self.lam[0] = mc.l0
            self.lam[1] = mc.l1
            self.lam[2] = mc.l2
        if self.ncen < 3:
            self.acen[2] = z
        if self.ncen < 2:
            self.acen[1] = z

    @always_inline
    def conc(self) -> JetN[Self.T]:
        """The central concentration now: the modal amounts summed in mode order."""
        if self.nlive == 0:
            return jconst[Self.T](Float32(0.0))
        var f = self.m[0]
        for i in range(1, self.nlive):
            f = jadd[Self.S](f, self.m[i])
        return f

    def modal_bolus(mut self, c: Int, famt: Float32):
        var dep = self.oral and c == 0
        var k = self.nall if dep else self.ncen
        for i in range(k):
            var a = self.adep[i] if dep else self.acen[i]
            self.m[i] = jadd[Self.S](self.m[i], jscale[Self.S](a, famt))
        if k > self.nlive:
            self.nlive = k

    def modal_advance(mut self, d: Float32, ws: FPtr, rb: Int, n: Int):
        # the running rates: an oral model's compartment 0 is the depot, 1 the central; an IV model's 0 the central
        var r_dep = Float32(0.0)
        var r_cen = ws[rb]
        if self.oral:
            r_dep = ws[rb]
            r_cen = ws[rb + 1]
        var infusing = r_dep != Float32(0.0) or r_cen != Float32(0.0)
        var k = self.nlive
        if infusing:
            var reach = self.nall if r_dep != Float32(0.0) else self.ncen
            if reach > k:
                k = reach
        var one = jconst[Self.T](Float32(1.0))
        for i in range(k):
            var e = jexp[Self.S](jscale[Self.S](self.lam[i], -d))
            var mi = jmul[Self.S](self.m[i], e)
            if infusing:
                var u = jscale[Self.S](self.acen[i], r_cen)
                if r_dep != Float32(0.0):
                    u = jadd[Self.S](u, jscale[Self.S](self.adep[i], r_dep))
                var g = jdiv[Self.S](jsub[Self.S](one, e), self.lam[i])
                mi = jadd[Self.S](mi, jmul[Self.S](g, u))
            self.m[i] = mi
        self.nlive = k

    def modal_reset(mut self):
        var z = jconst[Self.T](Float32(0.0))
        for i in range(3):
            self.m[i] = z
        self.nlive = 0

    def modal_ss(mut self, c: Int, u: Float32, ii: Float32, dur: Float32, bolus: Bool):
        var dep = self.oral and c == 0
        var k = self.nall if dep else self.ncen
        var z = jconst[Self.T](Float32(0.0))
        for i in range(3):
            self.m[i] = z
        for i in range(k):
            var a = self.adep[i] if dep else self.acen[i]
            self.m[i] = jmul[Self.S](jscale[Self.S](a, u), _ss_coef[Self.S](self.lam[i], ii, dur, bolus))
        self.nlive = k

    def modal_save(mut self):
        for i in range(3):
            self.kept[i] = self.m[i]
        self.nkept = self.nlive

    def modal_add_saved(mut self):
        for i in range(self.nkept):
            self.m[i] = jadd[Self.S](self.m[i], self.kept[i])
        if self.nkept > self.nlive:
            self.nlive = self.nkept


#: Dosable compartments of a catalogue model at most (an oral model's depot and central).
comptime NLME_DOSE_N = 2
#: The engine's workspace of one subject for NLME_DOSE_N compartments: pkpd/engine.mojo `pk_engine_words(
#: PK_METHOD_MODAL, route, 2)` = 4 n + 2 PK_MMAX + PK_STREAMS_MAX * 3 * 2 + PK_PENDING_MAX * 8 (checked in
#: checks/native_tests/nlme_check.mojo).
comptime NLME_ENGINE_WORDS = 4 * NLME_DOSE_N + 2 * PK_MMAX + PK_STREAMS_MAX * 3 * 2 + PK_PENDING_MAX * 8


struct SubjectDose[T: Int, S: Bool](Movable):
    """One subject's rows run through the dosing-event engine (pkpd/engine.mojo, PK_METHOD_MODAL) with the modal
    state of its catalogue model. `record(r)` takes row r in order: every event up to its time, the concentration
    there (before r's own action; read only when asked: an observation), then r's action. The rows were admitted
    once per fit (nlme/records.mojo), so the engine's row checks are compiled out (VALIDATE=False). Rows after the
    subject's last observation are not run (nothing reads them) unless `every_row`. The engine's workspace is this
    value's own: the streams and pending doses it reads are the ones it wrote, so nothing is cleared per run but the
    rates."""

    var st: PkModal[Self.T, Self.S]
    var e: PkEng
    var opt: PkOptions
    var ws: InlineArray[Float32, NLME_ENGINE_WORDS]
    var dm: InlineArray[Float32, 4 * NLME_DOSE_N]
    var iv: InlineArray[Int32, 1]
    var t_prev: Float32
    var r_stop: Int
    var status: Int

    def __init__(out self, model: Int, mc: ModesN[Self.T], md: ModesN[Self.T], rf: FPtr, ri: IPtr, r0: Int,
                 r1: Int, every_row: Bool):
        var oral = model_is_oral(model)
        var n = NLME_DOSE_N if oral else 1
        var opt = PkOptions(PK_ROUTE_IV, n, False, Float32(1e-3), Float32(1e-6), Float32(0.0), Float32(0.0), 0,
                            Float32(1e-6), Float32(1e-9), 0)
        # the last observation bounds the run unless every row is read (PRED / IPRED of every record)
        var stop = r1
        if not every_row:
            while stop > r0 and Int(ri[(stop - 1) * RI_STRIDE + RI_EVID]) != EVID_OBS:  # driver-loop: over the trailing non-observation rows
                stop -= 1
        var e = pk_engine_begin[PK_METHOD_MODAL, RF_STRIDE](opt, 0, 0, rf, r0, r1)
        e.next_stop = r0 + 1
        var rb = e.r
        self.t_prev = e.t_cur
        self.e = e^
        self.opt = opt^
        self.st = PkModal[Self.T, Self.S](mc, md, oral)
        self.ws = InlineArray[Float32, NLME_ENGINE_WORDS](uninitialized=True)
        # the dose modifiers: F = 1, ALAG = 0 (the catalogue has neither); R and D are never read (RATE -1 and -2
        # are refused at admission)
        self.dm = InlineArray[Float32, 4 * NLME_DOSE_N](fill=Float32(0.0))
        self.iv = InlineArray[Int32, 1](fill=Int32(0))
        self.r_stop = stop
        self.status = PK_OK
        for c in range(n):
            self.dm[c] = Float32(1.0)
            self.ws[rb + c] = Float32(0.0)

    def record(mut self, rf: FPtr, ri: IPtr, r: Int, want: Bool) -> JetN[Self.T]:
        """Row r (rows in order): the concentration at its time, before its own action, when `want` (else zero);
        NaN once the engine has failed for this subject (a queue overflow: more than PK_STREAMS_MAX infusions
        running or PK_PENDING_MAX ADDL series pending at once)."""
        var f = jconst[Self.T](Float32(0.0))
        if r >= self.r_stop:
            return f
        if self.status != PK_OK:
            f.v = nan32()
            return f
        var wsp = FPtr(unsafe_from_address=Int(self.ws.unsafe_ptr()))
        var dmp = FPtr(unsafe_from_address=Int(self.dm.unsafe_ptr()))
        var ivp = IPtr(unsafe_from_address=Int(self.iv.unsafe_ptr()))
        var d = pk_record_read[RF_STRIDE, RI_STRIDE](rf, ri, r)
        var s = pk_record_before[PK_METHOD_MODAL, PkModal[Self.T, Self.S], RF_STRIDE, RI_STRIDE, False](
            self.e, self.st, self.opt, wsp, ivp, wsp, 0, ivp, dmp, 0, rf, ri, self.r_stop, r, d, self.t_prev, wsp, 0,
            False)
        if s == PK_OK and want:
            f = self.st.conc()
        if s == PK_OK:
            s = pk_record_after[PK_METHOD_MODAL, PkModal[Self.T, Self.S], RF_STRIDE, RI_STRIDE](
                self.e, self.st, self.opt, wsp, ivp, wsp, 0, ivp, dmp, 0, rf, ri, d)
        self.status = s
        if s != PK_OK:
            f.v = nan32()
        return f
