# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE STRUCTURAL MODEL CATALOGUE of the nonlinear mixed-effects family, the ONE copy (lanes laplace-scratch-1,
nlme-passes-1): the closed forms of all fourteen model codes, the lag time and bioavailability of the extended width,
written over the directional number `HD[A]` (nlme/hd.mojo), and its modal state for the one dosing-event engine
(pkpd/engine.mojo). Every method runs it: A = 0 the values (simulation, the SAEM chains), A = 1 the gradient algebra
(the inner search, the diagnostics, SAEM's score), A = 2 / 3 / 4 the directional passes of Laplace, FO, FOCE and
FOCEI (nlme/laplace_hd.mojo, nlme/passes.mojo).

A structural parameter is not a unit variable here: its number is read from the pass's SEED words (parameter k at
seed word 8 k), which carry the value and its derivatives along the pass's directions. Nothing in this file depends
on the number of structural parameters, so ONE kernel serves the widths MK, MK3 and MKX.
"""
from nlme.arith import ml, ad, sb, dv, nan32
from nlme.hd import NlmeArena
from nlme.layout import (
    MODEL_ONE_CMT, MODEL_ONE_CMT_ORAL, MODEL_TWO_CMT, MODEL_TWO_CMT_ORAL, MODEL_THREE_CMT,
    MODEL_THREE_CMT_ORAL, model_is_oral, RF_STRIDE, RI_STRIDE, RI_EVID, EVID_OBS,
    MODEL_ONE_CMT_RATE, MODEL_ONE_CMT_ORAL_RATE, MODEL_TWO_CMT_RATE, MODEL_TWO_CMT_ORAL_RATE, MODEL_THREE_CMT_RATE,
    MODEL_THREE_CMT_ORAL_RATE, MODEL_ONE_CMT_KCL, MODEL_ONE_CMT_ORAL_KCL,
)
from pkpd.bodies import FPtr, IPtr, pk_a, pk_m, pk_q, pk_s, pk_fma, pk_sqrt, pk_acos, pk_cos, pk_abs, pk_max, pk_finite
from pkpd.codes import PK_MMAX, PK_METHOD_MODAL, PK_OK, PK_ROUTE_IV
from pkpd.engine import PkModalState, PkEng, PkOptions, PK_STREAMS_MAX, PK_PENDING_MAX, pk_engine_begin, pk_record_read, pk_record_before, pk_record_after
from pkpd.linear3_bodies import pk3_overlap
from nlme.hd import (
    HD, HW, HPtr, hconst, hload, hstore, hadd, hsub, hscale, hmul, hdiv, hexp, hsqrt, hrecip,
)

# TOMBSTONE: MOJOLEARN_NLME_JETS (replaced on size by Andrew's direction, 2026-12-01) deleted 2026-12-01 by lane
# nlme-passes-1: the catalogue over K-jets (`pk_modes`, `pk_modes_into`, `Modes`, `ModesN`, `PkModal`, `SubjectDose`, `NlmeArenaLayout`: the former nlme/pk.mojo, whose formulas this file's are; this file was nlme/pk.mojo); code recoverable at a2ac2eb1da.
# Restore: ~/mojolearn-evidence/experiments-removed/MOJOLEARN_NLME_JETS.patch

#: Dosable compartments of a catalogue model at most (an oral model's depot and central).
comptime NLME_DOSE_N = 2
#: The engine's workspace of one subject for NLME_DOSE_N compartments: pkpd/engine.mojo `pk_engine_words(
#: PK_METHOD_MODAL, route, 2)` = 4 n + 2 PK_MMAX + PK_STREAMS_MAX * 3 * 2 + PK_PENDING_MAX * 8 (checked in
#: checks/native_tests/nlme_check.mojo).
comptime NLME_ENGINE_WORDS = 4 * NLME_DOSE_N + 2 * PK_MMAX + PK_STREAMS_MAX * 3 * 2 + PK_PENDING_MAX * 8

#: mode slots (the three-compartment oral model has four modes)
comptime HNM = 4
#: structural parameter slots of the seed words
comptime HKMAX = 8


struct HdLayout:
    """One thread's words for a pass (the two pointers of an `NlmeArena`): engine words `ew` = the dosing engine's
    workspace then its dose modifiers; number words `jw` = the seeds of the HKMAX structural parameters, then the
    modal state's five arrays of HNM numbers. 224 number words and the engine's, whatever the width or the order."""
    comptime E = NLME_ENGINE_WORDS + 4 * NLME_DOSE_N
    comptime SEED = 0
    comptime MODAL = HKMAX * HW
    comptime J = Self.MODAL + 5 * HNM * HW
    comptime WORDS = Self.E + Self.J


@always_inline
def _pv[A: Int](sd: HPtr, i: Int) -> HD[A]:
    """Structural parameter i of this pass: its seed words."""
    return hload[A](sd + i * HW)


@always_inline
def _put[A: Int](p: HPtr, i: Int, x: HD[A]):
    hstore(x, p + i * HW)


@always_inline
def _get[A: Int](p: HPtr, i: Int) -> HD[A]:
    return hload[A](p + i * HW)


@fieldwise_init
struct TwoRatesH[A: Int](ImplicitlyCopyable, Movable):
    var alpha: HD[Self.A]
    var beta: HD[Self.A]
    var k21: HD[Self.A]


@always_inline
def _two_rates_k[A: Int, //](k10: HD[A], k12: HD[A], k21: HD[A]) -> TwoRatesH[A]:
    var s = hadd(hadd(k10, k12), k21)
    var p = hmul(k10, k21)
    var disc = hsqrt(hsub(hmul(s, s), hscale(p, Float32(4.0))))
    var alpha = hscale(hadd(s, disc), Float32(0.5))
    var beta = hdiv(p, alpha)
    return TwoRatesH[A](alpha, beta, k21)


@always_inline
def _two_rates[A: Int, //](cl: HD[A], v1: HD[A], q: HD[A], v2: HD[A]) -> TwoRatesH[A]:
    return _two_rates_k(hdiv(cl, v1), hdiv(q, v1), hdiv(q, v2))


@always_inline
def _cubic_root[A: Int, //](l0: Float32, a2: HD[A], a1: HD[A], a0: HD[A]) -> HD[A]:
    """The number of the simple root l0 of l^3 - a2 l^2 + a1 l - a0: Newton steps from the constant l0, the value
    kept at l0 (one step makes the first derivatives exact, two the second and third)."""
    var l = hconst[A](l0)
    comptime STEPS = 0 if A == 0 else (1 if A == 1 else 2)
    comptime for _ in range(STEPS):
        var p = hsub(hmul(hadd(hmul(hsub(l, a2), l), a1), l), a0)
        var dp = hadd(hmul(hsub(hscale(l, Float32(3.0)), hscale(a2, Float32(2.0))), l), a1)
        l = hsub(l, hdiv(p, dp))
        l.w[0] = l0
    return l


@always_inline
def _three_modes_k[A: Int, //](pa: HPtr, pl: HPtr, k10: HD[A], k12: HD[A], k21: HD[A], k13: HD[A], k31: HD[A],
                               v1: HD[A], oral: Bool, sd: HPtr) -> Int:
    var a2 = hadd(hadd(hadd(hadd(k10, k12), k13), k21), k31)
    var a1 = hmul(k10, k21)
    a1 = hadd(a1, hmul(k10, k31))
    a1 = hadd(a1, hmul(k12, k31))
    a1 = hadd(a1, hmul(k13, k21))
    a1 = hadd(a1, hmul(k21, k31))
    var a0 = hmul(hmul(k10, k21), k31)
    var sh = pk_q(a2.w[0], Float32(3.0))
    var p = pk_s(a1.w[0], pk_m(a2.w[0], sh))
    var q = pk_s(pk_fma(a1.w[0], sh, pk_m(Float32(-2.0), pk_m(pk_m(sh, sh), sh))), a0.w[0])
    var good = p < Float32(0)
    var r = pk_sqrt(pk_q(-p, Float32(3.0))) if good else Float32(0.0)
    var arg = pk_q(-q, pk_m(Float32(2.0), pk_m(pk_m(r, r), r))) if good else Float32(0.0)
    var phi = pk_q(pk_acos(arg), Float32(3.0))
    comptime TWO_PI_3 = Float32(2.0943951023931957)
    var lv = SIMD[DType.float32, 4](0.0)
    var top = Float32(0.0)
    for k in range(3):
        lv[k] = pk_a(sh, pk_m(pk_m(Float32(2.0), r), pk_cos(pk_s(phi, pk_m(Float32(k), TWO_PI_3)))))
        if not (lv[k] > Float32(0.0)) or not pk_finite(lv[k]):
            good = False
        top = pk_max(top, lv[k])
    var ka = hconst[A](Float32(0.0))
    var ne = 3
    if oral:
        ka = _pv[A](sd, 0)
        lv[3] = ka.w[0]
        top = pk_max(top, lv[3])
        ne = 4
    for i in range(ne):
        for j in range(i + 1, ne):
            if pk_abs(pk_s(lv[i], lv[j])) <= pk_m(Float32(1e-4), top):
                good = False
    if not good:
        var bad = hconst[A](nan32())
        for i in range(ne):
            _put(pa, i, bad)
            _put(pl, i, bad)
        return ne
    for i in range(3):
        _put(pl, i, _cubic_root(lv[i], a2, a1, a0))
    for i in range(3):
        var li = _get[A](pl, i)
        var den = v1
        for j in range(3):
            if j != i:
                den = hmul(den, hsub(_get[A](pl, j), li))
        var ai = hdiv(hmul(hsub(k21, li), hsub(k31, li)), den)
        if oral:
            ai = hdiv(hmul(ai, ka), hsub(ka, li))
        _put(pa, i, ai)
    if oral:
        var den = v1
        for i in range(3):
            den = hmul(den, hsub(_get[A](pl, i), ka))
        var num = hmul(ka, hmul(hsub(k21, ka), hsub(k31, ka)))
        _put(pa, 3, hdiv(num, den))
        _put(pl, 3, ka)
        return 4
    return 3


@always_inline
def _one_oral[A: Int, //](pa: HPtr, pl: HPtr, ka: HD[A], k: HD[A], v: HD[A]) -> Int:
    var c = hdiv(ka, hmul(v, hsub(ka, k)))
    _put(pa, 0, c)
    _put(pl, 0, k)
    _put(pa, 1, hscale(c, Float32(-1.0)))
    _put(pl, 1, ka)
    return 2


@always_inline
def _two_iv[A: Int, //](pa: HPtr, pl: HPtr, r: TwoRatesH[A], v1: HD[A]) -> Int:
    var den = hmul(v1, hsub(r.alpha, r.beta))
    _put(pa, 0, hdiv(hsub(r.alpha, r.k21), den))
    _put(pl, 0, r.alpha)
    _put(pa, 1, hdiv(hsub(r.k21, r.beta), den))
    _put(pl, 1, r.beta)
    return 2


@always_inline
def _two_oral[A: Int, //](pa: HPtr, pl: HPtr, r: TwoRatesH[A], v1: HD[A], ka: HD[A]) -> Int:
    var alpha = r.alpha
    var beta = r.beta
    var k21 = r.k21
    var kv = hdiv(ka, v1)
    _put(pa, 0, hdiv(hmul(kv, hsub(k21, alpha)), hmul(hsub(ka, alpha), hsub(beta, alpha))))
    _put(pl, 0, alpha)
    _put(pa, 1, hdiv(hmul(kv, hsub(k21, beta)), hmul(hsub(ka, beta), hsub(alpha, beta))))
    _put(pl, 1, beta)
    _put(pa, 2, hdiv(hmul(kv, hsub(k21, ka)), hmul(hsub(alpha, ka), hsub(beta, ka))))
    _put(pl, 2, ka)
    return 3


@always_inline
def hd_modes[A: Int](model: Int, depot: Bool, sd: HPtr, pa: HPtr, pl: HPtr) -> Int:
    """The modes of the unit-bolus central response for the dosing compartment (the former jet catalogue's `pk_modes_into`'s
    cases in its order): mode i's coefficient to pa + 8 i, its rate to pl + 8 i; returns the count."""
    if model == MODEL_ONE_CMT or (model == MODEL_ONE_CMT_ORAL and not depot):
        var o = 0 if model == MODEL_ONE_CMT else 1
        var cl = _pv[A](sd, o)
        var v = _pv[A](sd, o + 1)
        _put(pa, 0, hrecip(v))
        _put(pl, 0, hdiv(cl, v))
        return 1
    if model == MODEL_ONE_CMT_ORAL:
        var v = _pv[A](sd, 2)
        return _one_oral(pa, pl, _pv[A](sd, 0), hdiv(_pv[A](sd, 1), v), v)
    if model == MODEL_TWO_CMT or (model == MODEL_TWO_CMT_ORAL and not depot):
        var o = 0 if model == MODEL_TWO_CMT else 1
        var v1 = _pv[A](sd, o + 1)
        return _two_iv(pa, pl, _two_rates(_pv[A](sd, o), v1, _pv[A](sd, o + 2), _pv[A](sd, o + 3)), v1)
    if model == MODEL_TWO_CMT_ORAL:
        var v1 = _pv[A](sd, 2)
        return _two_oral(pa, pl, _two_rates(_pv[A](sd, 1), v1, _pv[A](sd, 3), _pv[A](sd, 4)), v1, _pv[A](sd, 0))
    if model == MODEL_THREE_CMT or model == MODEL_THREE_CMT_ORAL:
        var o = 0 if model == MODEL_THREE_CMT else 1
        var cl = _pv[A](sd, o)
        var v1 = _pv[A](sd, o + 1)
        var q2 = _pv[A](sd, o + 2)
        var v2 = _pv[A](sd, o + 3)
        var q3 = _pv[A](sd, o + 4)
        var v3 = _pv[A](sd, o + 5)
        return _three_modes_k(pa, pl, hdiv(cl, v1), hdiv(q2, v1), hdiv(q2, v2), hdiv(q3, v1), hdiv(q3, v3), v1,
                              depot and o == 1, sd)
    # the rate-constant forms (codes 7-14)
    if model == MODEL_ONE_CMT_RATE or model == MODEL_ONE_CMT_KCL or (
            (model == MODEL_ONE_CMT_ORAL_RATE or model == MODEL_ONE_CMT_ORAL_KCL) and not depot):
        var o = 0 if (model == MODEL_ONE_CMT_RATE or model == MODEL_ONE_CMT_KCL) else 1
        var k = _pv[A](sd, o)
        var w = _pv[A](sd, o + 1)
        if model == MODEL_ONE_CMT_RATE or model == MODEL_ONE_CMT_ORAL_RATE:
            _put(pa, 0, hrecip(w))
        else:
            _put(pa, 0, hdiv(k, w))
        _put(pl, 0, k)
        return 1
    if model == MODEL_ONE_CMT_ORAL_RATE or model == MODEL_ONE_CMT_ORAL_KCL:
        var k = _pv[A](sd, 1)
        var w = _pv[A](sd, 2)
        var v = w if model == MODEL_ONE_CMT_ORAL_RATE else hdiv(w, k)
        return _one_oral(pa, pl, _pv[A](sd, 0), k, v)
    if model == MODEL_TWO_CMT_RATE or (model == MODEL_TWO_CMT_ORAL_RATE and not depot):
        var o = 0 if model == MODEL_TWO_CMT_RATE else 1
        return _two_iv(pa, pl, _two_rates_k(_pv[A](sd, o), _pv[A](sd, o + 2), _pv[A](sd, o + 3)), _pv[A](sd, o + 1))
    if model == MODEL_TWO_CMT_ORAL_RATE:
        return _two_oral(pa, pl, _two_rates_k(_pv[A](sd, 1), _pv[A](sd, 3), _pv[A](sd, 4)), _pv[A](sd, 2),
                         _pv[A](sd, 0))
    if model == MODEL_THREE_CMT_RATE or model == MODEL_THREE_CMT_ORAL_RATE:
        var o = 0 if model == MODEL_THREE_CMT_RATE else 1
        return _three_modes_k(pa, pl, _pv[A](sd, o), _pv[A](sd, o + 2), _pv[A](sd, o + 3), _pv[A](sd, o + 4),
                              _pv[A](sd, o + 5), _pv[A](sd, o + 1), depot and o == 1, sd)
    return 0


@always_inline
def _gain[A: Int, //](lam: HD[A], d: Float32) -> HD[A]:
    """(1 - exp(-lambda d)) / lambda."""
    return hdiv(hsub(hconst[A](Float32(1.0)), hexp(hscale(lam, -d))), lam)


@always_inline
def _ss_coef[A: Int, //](lam: HD[A], ii: Float32, dur: Float32, bolus: Bool) -> HD[A]:
    """the former jet catalogue's `_ss_coef` over directional numbers."""
    var eii = hexp(hscale(lam, -ii))
    var om = hsub(hconst[A](Float32(1.0)), eii)
    if bolus:
        return hdiv(eii, om)
    var m = pk3_overlap(ii, dur)
    var s = hconst[A](Float32(0.0))
    for k in range(1, m + 1):  # driver-loop: over the earlier infusions still running (m from the data)
        s = hadd(s, _gain(lam, ml(Float32(k), ii)))
    var tail = hexp(hscale(lam, -sb(ml(Float32(m + 1), ii), dur)))
    tail = hdiv(hmul(tail, _gain(lam, dur)), om)
    return hadd(s, tail)


struct HdModal[A: Int](PkModalState):
    """the former jet catalogue's `PkModal` over directional numbers: the five mode arrays at number word `jb` of the thread's
    words (array `which`'s number i at jb + (which HNM + i) 8)."""
    comptime LAM = 0
    comptime ACEN = 1
    comptime ADEP = 2
    comptime AMT = 3
    comptime KEPT = 4
    var ar: NlmeArena
    var jb: Int
    var nall: Int
    var ncen: Int
    var nlive: Int
    var nkept: Int
    var oral: Bool

    def __init__(out self, model: Int, ar: NlmeArena, jb: Int, sd: HPtr):
        self.ar = ar
        self.jb = jb
        self.oral = model_is_oral(model)
        self.nall = 0
        self.ncen = 0
        self.nlive = 0
        self.nkept = 0
        var z = hconst[Self.A](Float32(0.0))
        for i in range(5 * HNM):
            _put(self._p(0, 0), i, z)
        self.ncen = hd_modes[Self.A](model, False, sd, self._p(Self.ACEN, 0), self._p(Self.LAM, 0))
        self.nall = self.ncen
        if self.oral:
            self.nall = hd_modes[Self.A](model, True, sd, self._p(Self.ADEP, 0), self._p(Self.LAM, 0))
        for i in range(1, HNM):
            if self.ncen <= i:
                _put(self._p(Self.ACEN, 0), i, z)

    @always_inline
    def _p(self, which: Int, i: Int) -> HPtr:
        return self.ar.jw() + self.jb + (which * HNM + i) * HW

    @always_inline
    def _ld(self, which: Int, i: Int) -> HD[Self.A]:
        return hload[Self.A](self._p(which, i))

    @always_inline
    def _st(self, which: Int, i: Int, x: HD[Self.A]):
        hstore(x, self._p(which, i))

    @always_inline
    def conc(self) -> HD[Self.A]:
        if self.nlive == 0:
            return hconst[Self.A](Float32(0.0))
        var f = self._ld(Self.AMT, 0)
        for i in range(1, self.nlive):
            f = hadd(f, self._ld(Self.AMT, i))
        return f

    def modal_bolus(mut self, c: Int, famt: Float32):
        var dep = self.oral and c == 0
        var k = self.nall if dep else self.ncen
        for i in range(k):
            var a = self._ld(Self.ADEP if dep else Self.ACEN, i)
            self._st(Self.AMT, i, hadd(self._ld(Self.AMT, i), hscale(a, famt)))
        if k > self.nlive:
            self.nlive = k

    def modal_advance(mut self, d: Float32, ws: FPtr, rb: Int, n: Int):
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
        var one = hconst[Self.A](Float32(1.0))
        for i in range(k):
            var lam = self._ld(Self.LAM, i)
            var e = hexp(hscale(lam, -d))
            var mi = hmul(self._ld(Self.AMT, i), e)
            if infusing:
                var u = hscale(self._ld(Self.ACEN, i), r_cen)
                if r_dep != Float32(0.0):
                    u = hadd(u, hscale(self._ld(Self.ADEP, i), r_dep))
                var g = hdiv(hsub(one, e), lam)
                mi = hadd(mi, hmul(g, u))
            self._st(Self.AMT, i, mi)
        self.nlive = k

    def modal_reset(mut self):
        var z = hconst[Self.A](Float32(0.0))
        for i in range(HNM):
            self._st(Self.AMT, i, z)
        self.nlive = 0

    def modal_ss(mut self, c: Int, u: Float32, ii: Float32, dur: Float32, bolus: Bool):
        var dep = self.oral and c == 0
        var k = self.nall if dep else self.ncen
        var z = hconst[Self.A](Float32(0.0))
        for i in range(HNM):
            self._st(Self.AMT, i, z)
        for i in range(k):
            var a = self._ld(Self.ADEP if dep else Self.ACEN, i)
            self._st(Self.AMT, i, hmul(hscale(a, u), _ss_coef(self._ld(Self.LAM, i), ii, dur, bolus)))
        self.nlive = k

    def scale_first(mut self, fj: HD[Self.A], aj: HD[Self.A], a_v: Float32, lag: Bool):
        """the former jet catalogue's `PkModal.scale_first`: F1 exp(lambda_i (ALAG1 - a_v)) folded into compartment 1's
        unit-bolus coefficients."""
        var av = hconst[Self.A](a_v)
        for i in range(HNM):
            var c = fj
            if lag:
                c = hmul(fj, hexp(hmul(self._ld(Self.LAM, i), hsub(aj, av))))
            var which = Self.ADEP if self.oral else Self.ACEN
            self._st(which, i, hmul(self._ld(which, i), c))

    def modal_save(mut self):
        for i in range(HNM):
            self._st(Self.KEPT, i, self._ld(Self.AMT, i))
        self.nkept = self.nlive

    def modal_add_saved(mut self):
        for i in range(self.nkept):
            self._st(Self.AMT, i, hadd(self._ld(Self.AMT, i), self._ld(Self.KEPT, i)))
        if self.nkept > self.nlive:
            self.nlive = self.nkept


struct HdDose[A: Int](Movable):
    """the former jet catalogue's `SubjectDose` over directional numbers: one subject's rows through the dosing-event engine."""
    var st: HdModal[Self.A]
    var e: PkEng
    var opt: PkOptions
    var r_stop: Int
    var status: Int
    var iv: Array[Int32, 1]
    var t_prev: Float32

    def __init__(out self, model: Int, ar: NlmeArena, rf: FPtr, ri: IPtr, r0: Int, r1: Int, alag_k: Int, f_k: Int,
                 every_row: Bool = False):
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
        var sd: HPtr = ar.jw() + HdLayout.SEED
        self.st = HdModal[Self.A](model, ar, HdLayout.MODAL, sd)
        var ws = ar.ew()
        var dm = ws + NLME_ENGINE_WORDS
        for c in range(4 * NLME_DOSE_N):
            dm[c] = Float32(0.0)
        for c in range(n):
            dm[c] = Float32(1.0)
            ws[rb + c] = Float32(0.0)
        self.iv = Array[Int32, 1](fill=Int32(0))
        self.r_stop = stop
        self.status = PK_OK
        # the estimated lag time and bioavailability of doses into compartment 1 (the extended width's models)
        if alag_k >= 0 or f_k >= 0:
            var fj = hconst[Self.A](Float32(1.0))
            if f_k >= 0:
                fj = _pv[Self.A](sd, f_k)
            var aj = hconst[Self.A](Float32(0.0))
            var a_v = Float32(0.0)
            if alag_k >= 0:
                aj = _pv[Self.A](sd, alag_k)
                a_v = aj.w[0]
            self.st.scale_first(fj, aj, a_v, alag_k >= 0)
            if alag_k >= 0:
                dm[n] = a_v

    def record(mut self, rf: FPtr, ri: IPtr, r: Int, want: Bool, mut f: HD[Self.A]):
        """Row r (rows in order), into `f`: the concentration at its time, its own dose or reset included, when
        `want` (else zero); NaN once the engine has failed for this subject."""
        f = hconst[Self.A](Float32(0.0))
        if r >= self.r_stop:
            return
        if self.status != PK_OK:
            f.w[0] = nan32()
            return
        var wsp = self.st.ar.ew()
        var dmp = wsp + NLME_ENGINE_WORDS
        var ivp = self.iv.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var d = pk_record_read[RF_STRIDE, RI_STRIDE](rf, ri, r)
        var s = pk_record_before[PK_METHOD_MODAL, HdModal[Self.A], RF_STRIDE, RI_STRIDE, False](
            self.e, self.st, self.opt, wsp, ivp, wsp, 0, ivp, dmp, 0, rf, ri, self.r_stop, r, d, self.t_prev, wsp, 0,
            False)
        if s == PK_OK:
            s = pk_record_after[PK_METHOD_MODAL, HdModal[Self.A], RF_STRIDE, RI_STRIDE](
                self.e, self.st, self.opt, wsp, ivp, wsp, 0, ivp, dmp, 0, rf, ri, d)
        # after the row's own action (lane w719, run r18: it was read before it, so PRED and IPRED of an IV bolus's own
        # record were 0): NONMEM introduces a bolus "at the event time (before ERROR is called with the event record)",
        # NONMEM Users Guide VI. An observation has no action, so its value is the same either side
        if s == PK_OK and want:
            f = self.st.conc()
        self.status = s
        if s != PK_OK:
            f.w[0] = nan32()
