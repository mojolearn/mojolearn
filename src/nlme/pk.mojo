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
    MODEL_THREE_CMT_ORAL_RATE, MODEL_ONE_CMT_KCL, MODEL_ONE_CMT_ORAL_KCL, NLME_LOG_F_BIT,
)
from pkpd.bodies import FPtr, IPtr, pk_a, pk_m, pk_q, pk_s, pk_fma, pk_sqrt, pk_acos, pk_cos, pk_abs, pk_max, pk_finite
from pkpd.codes import (
    PK_MMAX, PK_METHOD_MODAL, PK_OK, PK_ROUTE_IV, PK_RATE_GIVEN, PK_RATE_MODELLED, PK_DUR_MODELLED, PK_ERR_QUEUE,
    PK_METHOD_MODAL_X,
)
from pkpd.engine import PkModalState, PkEng, PkOptions, PK_STREAMS_MAX, PK_PENDING_MAX, pk_engine_begin, pk_record_read, pk_record_before, pk_record_after
from pkpd.linear3_bodies import pk3_overlap, PK3_OVERLAP_TERMS
from nlme.hd import (
    HD, HW, HPtr, hconst, hload, hstore, hadd, hsub, hscale, hmul, hdiv, hexp, hsqrt, hrecip, haddc, hlog,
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
#: Lane w802, the X variant's (`HdWords`): PK_METHOD_MODAL_X's words, the six side words of each stream more,
#: running and kept (checked in the same test).
comptime NLME_ENGINE_WORDS_X = NLME_ENGINE_WORDS + PK_STREAMS_MAX * 12

#: mode slots (the three-compartment oral model has four modes)
comptime HNM = 4
#: structural parameter slots of the seed words
comptime HKMAX = 8


struct HdLayout:
    """One thread's words for a pass (the two pointers of an `NlmeArena`): engine words `ew` = the dosing engine's
    workspace then its dose modifiers; number words `jw` = the seeds of the HKMAX structural parameters, then the
    modal state's five arrays of HNM numbers. 224 number words and the engine's, whatever the width or the order.
    This is the layout of a fit whose records need none of lane w802's dose extensions (`HdWords[False]`), as it
    was before the lane; SEED and MODAL are the same in both layouts."""
    comptime E = NLME_ENGINE_WORDS + 4 * NLME_DOSE_N
    comptime SEED = 0
    comptime MODAL = HKMAX * HW
    comptime J = Self.MODAL + 5 * HNM * HW
    comptime WORDS = Self.E + Self.J


struct HdWords[X: Bool]:
    """THE TWO VARIANTS OF A PASS (lane w802). `X` is a compile-time word of every pass kernel and of everything it
    calls down to the dosing engine; a fit picks it once, at admission, from its records (nlme/records.mojo
    `NlmeRecords.dose_x`; nlme/column_route.mojo `nlme_dose_x`):

    X False  the pass as it was before the lane: `HdLayout`'s words, the engine's PK_METHOD_MODAL, a modal state
             of five arrays that is told of boluses, advances, resets and steady states. Every fit whose records
             were served before the lane runs it, with the operations it ran then.
    X True   the dose records the lane added: a modelled rate or duration (RATE -1, -2), the steady-state infusion
             record, an infusion or a steady-state dose into compartment 1 while a dose parameter is estimated, and
             a steady-state regimen whose earlier infusions overflow the queue one by one. The engine's
             PK_METHOD_MODAL_X (its streams' side words follow the engine's words), five more arrays of HNM numbers
             (`HdModal.URT`, `RHO`, `KAP`, `UNF`, `URK`) and one more number slot of plain words (`HdModal.XI`), and the
             overflow word (nlme/arith.mojo `over32`).

    EW the engine's words (the dose modifiers follow them), E the engine words of the arena (the number words
    follow them), J the number words, WORDS all of one thread's."""
    comptime EW = NLME_ENGINE_WORDS_X if Self.X else NLME_ENGINE_WORDS
    comptime E = Self.EW + 4 * NLME_DOSE_N
    comptime J = (HdLayout.MODAL + (10 * HNM + 1) * HW) if Self.X else HdLayout.J
    comptime WORDS = Self.E + Self.J
    comptime METHOD = PK_METHOD_MODAL_X if Self.X else PK_METHOD_MODAL


@always_inline
def _pv[A: Int](sd: HPtr, i: Int) -> HD[A]:
    """Structural parameter i of this pass: its seed words."""
    return hload[A](sd.unsafe_offset(i * HW))


@always_inline
def _put[A: Int](p: HPtr, i: Int, x: HD[A]):
    hstore(x, p.unsafe_offset(i * HW))


@always_inline
def _get[A: Int](p: HPtr, i: Int) -> HD[A]:
    return hload[A](p.unsafe_offset(i * HW))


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
def _overlap_sum[A: Int, //](lam: HD[A], ii: Float32, m: Int) -> HD[A]:
    """pkpd/linear3_bodies.mojo `pk3_overlap_sum` over directional numbers (its note has the forms): sum_{k=1..m}
    (1 - exp(-lam k ii)) / lam, term by term up to PK3_OVERLAP_TERMS (what it was; the same bits), beyond that the
    geometric series in closed form, or its series in lam ii where m lam ii < 1/4 (lane w802: m is a function of a
    modelled duration and must not matter)."""
    var s = hconst[A](Float32(0.0))
    if m <= PK3_OVERLAP_TERMS:
        for k in range(1, m + 1):  # driver-loop: over the earlier infusions still running (at most 32)
            s = hadd(s, _gain(lam, ml(Float32(k), ii)))
        return s
    var mf = Float32(m)
    var x = hscale(lam, ii)
    var y = hscale(x, mf)
    if y.w[0] < Float32(0.25):
        var u = dv(Float32(1.0), mf)
        var a1 = ad(Float32(1.0), u)
        var a2 = ad(Float32(2.0), u)
        var t4 = dv(ml(ml(a1, a1), sb(ad(Float32(2.0), ml(Float32(2.0), u)), ml(u, u))), Float32(1440.0))
        var t3 = dv(ml(ml(a1, a2), sb(ad(Float32(3.0), ml(Float32(3.0), u)), ml(u, u))), Float32(720.0))
        var t2 = dv(ml(a1, a1), Float32(24.0))
        var t1 = dv(ml(a1, a2), Float32(12.0))
        var t0 = ml(Float32(0.5), a1)
        var p = hsub(hconst[A](t3), hscale(y, t4))
        p = hsub(hconst[A](t2), hmul(y, p))
        p = hsub(hconst[A](t1), hmul(y, p))
        p = hsub(hconst[A](t0), hmul(y, p))
        return hscale(p, ml(ii, ml(mf, mf)))
    var one = hconst[A](Float32(1.0))
    var q = hexp(hscale(x, Float32(-1.0)))
    var tail = hdiv(hmul(q, hsub(one, hexp(hscale(y, Float32(-1.0))))), hsub(one, q))
    return hdiv(hsub(hconst[A](mf), tail), lam)


@always_inline
def _ss_coef[A: Int, //](lam: HD[A], ii: Float32, dur: Float32, bolus: Bool) -> HD[A]:
    """the former jet catalogue's `_ss_coef` over directional numbers (the X False variant's, as it was before lane
    w802: the earlier infusions still running summed one by one, as many as the queue holds)."""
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


@always_inline
def _ss_coef_x[A: Int, //](lam: HD[A], ii: Float32, dur: Float32, bolus: Bool) -> HD[A]:
    """`_ss_coef` of the X variant (lane w802): the earlier infusions' sum by `_overlap_sum`, any number of them."""
    var eii = hexp(hscale(lam, -ii))
    var om = hsub(hconst[A](Float32(1.0)), eii)
    if bolus:
        return hdiv(eii, om)
    var m = pk3_overlap(ii, dur)
    var s = _overlap_sum(lam, ii, m)
    var tail = hexp(hscale(lam, -sb(ml(Float32(m + 1), ii), dur)))
    tail = hdiv(hmul(tail, _gain(lam, dur)), om)
    return hadd(s, tail)


@always_inline
def _ss_coef_h[A: Int, //](lam: HD[A], ii: Float32, dur: Float32, durh: HD[A]) -> HD[A]:
    """`_ss_coef`'s infusion factor for a duration that is a number (lane w802): `durh`, whose value is `dur`.
        sum_{k=1..m} (1 - exp(-l k ii)) / l + exp(-l ((m + 1) ii - durh)) (1 - exp(-l durh)) / (l (1 - exp(-l ii)))
    The count m = ceil(dur / ii) - 1 of the earlier infusions still running is the value's: a whole number, constant
    in the duration away from a multiple of ii."""
    var one = hconst[A](Float32(1.0))
    var om = hsub(one, hexp(hscale(lam, -ii)))
    var m = pk3_overlap(ii, dur)
    var s = _overlap_sum(lam, ii, m)
    var tail = hexp(hmul(lam, haddc(durh, -ml(Float32(m + 1), ii))))
    var gain = hdiv(hsub(one, hexp(hscale(hmul(lam, durh), Float32(-1.0)))), lam)
    tail = hdiv(hmul(tail, gain), om)
    return hadd(s, tail)


struct HdModal[A: Int, X: Bool = False](PkModalState):
    """the former jet catalogue's `PkModal` over directional numbers: the mode arrays at number word `jb` of the thread's
    words (array `which`'s number i at jb + (which HNM + i) 8).

    THE DOSE PARAMETERS OF COMPARTMENT 1 (lane w802; `dose_params`). F1 and ALAG1 are folded into compartment 1's
    unit-bolus coefficients once per subject (`scale_first`), which is exact for a bolus. An infusion into
    compartment 1 while any of F1, ALAG1, R1, D1 is estimated is carried here instead of by the engine's rate word:
    with a_i the unfolded coefficient of mode i, lambda_i its rate, r the infusion's rate as a number and ds, de the
    numbers (of value 0) by which the estimated parameters move its start and its end (ds = ALAG1 - its value;
    de = ds + its duration - the duration's value; `_stream_numbers`), the infusion's part of mode i at the engine's
    time s after its start, lasting T in the engine's time, is
        a_i r (1 - exp(-lambda_i (s - ds))) / lambda_i                                      while it runs,
        a_i r (exp(-lambda_i (s - T - de)) - exp(-lambda_i (s - ds))) / lambda_i            after its end.
    That is the engine's own propagation with the rate term a_i r (`URT`: the sum over the running infusions, a
    number per mode) and two jumps of the mode's amount, each then decaying like any amount:
        at the start   - a_i r (exp(lambda_i ds) - 1) / lambda_i
        at the end     + a_i r (exp(lambda_i de) - 1) / lambda_i
    (`modal_stream`). Both jumps have the value 0, so a pass that carries no derivative (A = 0) skips them."""
    comptime LAM = 0
    comptime ACEN = 1
    comptime ADEP = 2
    comptime AMT = 3
    comptime KEPT = 4
    comptime URT = 5
    comptime RHO = 6   # the three infusion kinds' rate numbers (`_dose_table`), at the kind's index; at index 3
    #                    what the estimated lag moves an edge by (ALAG1 less its value: a number of value 0)
    comptime KAP = 7   # and their duration numbers
    comptime UNF = 8   # compartment 1's unit coefficients per mode with `scale_first`'s fold divided out
    comptime URK = 9   # the rate terms put aside while an SS 2 regimen under a lag time goes on alone
    # THE X VARIANT'S OWN WORDS (X True alone; the struct's fields are the ones it had before lane w802, so an X
    # False state is the words it was): one number slot of plain float32 words after the ten arrays, each a small
    # whole number (exact: pkpd/engine.mojo `_SS_INTERVALS_MAX` bounds the count)
    #   [0] compartment 1's F1, ALAG1, R1, D1: each structural index + 1 in four bits, 0 for none (`dose_params`)
    #   [1] compartment 1's running infusions while [0] is not 0 (URT holds their rate terms)
    #   [2] 1 once `_dose_table` was made for this subject and pass
    #   [3] the infusions put aside (URK holds their rate terms)
    comptime XI = 10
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
        comptime if Self.X:
            var xw = self._xw()
            xw[unsafe_offset=0] = Float32(0.0)
            xw[unsafe_offset=1] = Float32(0.0)
            xw[unsafe_offset=2] = Float32(0.0)
            xw[unsafe_offset=3] = Float32(0.0)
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
        return self.ar.jw().unsafe_offset(self.jb).unsafe_offset((which * HNM + i) * HW)

    @always_inline
    def _xw(self) -> HPtr:
        """The X variant's own words (the struct's note at `XI`); never called in an X False state."""
        return self._p(Self.XI, 0)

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

    def modal_bolus(mut self, c: Int, amt: Float32):
        # the record's amount: compartment 1's bioavailability, where it is estimated, is in its coefficients
        # (`scale_first`); every other bioavailability of this family is 1
        var dep = self.oral and c == 0
        var k = self.nall if dep else self.ncen
        for i in range(k):
            var a = self._ld(Self.ADEP if dep else Self.ACEN, i)
            self._st(Self.AMT, i, hadd(self._ld(Self.AMT, i), hscale(a, amt)))
        if k > self.nlive:
            self.nlive = k

    def modal_advance(mut self, d: Float32, ws: FPtr, rb: Int, n: Int):
        var r_dep = Float32(0.0)
        var r_cen = ws[unsafe_offset=rb]
        if self.oral:
            r_dep = ws[unsafe_offset=rb]
            r_cen = ws[unsafe_offset=rb + 1]
        var infusing = r_dep != Float32(0.0) or r_cen != Float32(0.0)
        var k = self.nlive
        if infusing:
            var reach = self.nall if r_dep != Float32(0.0) else self.ncen
            if reach > k:
                k = reach
            comptime if Self.X:
                if self._xw()[unsafe_offset=1] > Float32(0.0):
                    # lane w802: compartment 1's infusions are this state's rate terms (the struct's note), read
                    # in a loop of their own so the loop below is what it was; the central compartment of an oral
                    # model keeps the engine's rate
                    self._advance_streams(d, r_cen if self.oral else Float32(0.0), k)
                    return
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

    def _advance_streams(mut self, d: Float32, r_other: Float32, k: Int):
        """`modal_advance` while an infusion into compartment 1 runs under estimated dose parameters (lane w802):
        mode i's amount d later, m e + (1 - e) / lambda_i (URT_i + ACEN_i r_other), e = exp(-lambda_i d); r_other is
        the engine's rate into an oral model's central compartment (0 where compartment 1 is the central one)."""
        var one = hconst[Self.A](Float32(1.0))
        for i in range(k):
            var lam = self._ld(Self.LAM, i)
            var e = hexp(hscale(lam, -d))
            var u = self._ld(Self.URT, i)
            if r_other != Float32(0.0):
                u = hadd(u, hscale(self._ld(Self.ACEN, i), r_other))
            var g = hdiv(hsub(one, e), lam)
            self._st(Self.AMT, i, hadd(hmul(self._ld(Self.AMT, i), e), hmul(g, u)))
        self.nlive = k

    def modal_reset(mut self):
        var z = hconst[Self.A](Float32(0.0))
        for i in range(HNM):
            self._st(Self.AMT, i, z)
        self.nlive = 0
        comptime if Self.X:
            self._xw()[unsafe_offset=1] = Float32(0.0)

    def dose_params(mut self, f_k: Int, alag_k: Int, r_k: Int, d_k: Int):
        """Lane w802, the X variant: the structural parameters that are compartment 1's F1, ALAG1, R1 and D1 (-1
        for none; at least one is given). From here on the infusions into compartment 1 are carried by
        `modal_stream`."""
        self._xw()[unsafe_offset=0] = Float32((f_k + 1) | ((alag_k + 1) << 4) | ((r_k + 1) << 8) | ((d_k + 1) << 12))

    @always_inline
    def _dpk(self) -> Int:
        """The X variant's dose parameter word, 0 for none (the struct's note at `XI`)."""
        return Int(self._xw()[unsafe_offset=0])

    @always_inline
    def _dp(self, slot: Int) -> Int:
        """Dose parameter `slot`'s structural index (0 F1, 1 ALAG1, 2 R1, 3 D1), -1 for none."""
        return ((self._dpk() >> (4 * slot)) & 15) - 1

    def _dose_table(mut self):
        """Lane w802: the three kinds of an infusion into compartment 1 as two numbers each, made ONCE per subject
        and pass, at its first infusion under an estimated dose parameter (a subject with none, and a fit that
        estimates none, never comes here). With phi = F1 / F1_v (1 where F1 is not estimated) and the values F1_v,
        R1_v, D1_v the engine timed the infusion with (the same seeds' word 0, `HdDose`):
            kind               RHO: rate / the engine's rate        KAP: duration / the engine's duration - 1
            PK_RATE_GIVEN      1                                    phi - 1          (duration F1 AMT / RATE)
            PK_RATE_MODELLED   R1 / R1_v                            phi R1_v / R1 - 1  (duration F1 AMT / R1)
            PK_DUR_MODELLED    phi D1_v / D1  (rate F1 AMT / D1)    D1 / D1_v - 1
        RHO has the value 1 and KAP the value 0. An infusion's start or end then reads its kind's two numbers by the
        record's kind word (`_stream_numbers`): no formula is chosen there, and none per step."""
        var sd: HPtr = self.ar.jw().unsafe_offset(HdLayout.SEED)
        var one = hconst[Self.A](Float32(1.0))
        var zero = hconst[Self.A](Float32(0.0))
        var f_k = self._dp(0)
        var r_k = self._dp(2)
        var d_k = self._dp(3)
        var phi = one
        if f_k >= 0:
            var fj = _pv[Self.A](sd, f_k)
            phi = hscale(fj, dv(Float32(1.0), fj.w[0]))
        var rho1 = one
        var kap1 = zero
        if r_k >= 0:
            var rj = _pv[Self.A](sd, r_k)
            rho1 = hscale(rj, dv(Float32(1.0), rj.w[0]))
            kap1 = hmul(phi, hscale(hrecip(rj), rj.w[0]))
        var rho2 = one
        var kap2 = zero
        if d_k >= 0:
            var dj = _pv[Self.A](sd, d_k)
            rho2 = hmul(phi, hscale(hrecip(dj), dj.w[0]))
            kap2 = hscale(dj, dv(Float32(1.0), dj.w[0]))
        var kap0 = phi
        rho1.w[0] = Float32(1.0)
        rho2.w[0] = Float32(1.0)
        kap0.w[0] = Float32(0.0)
        kap1.w[0] = Float32(0.0)
        kap2.w[0] = Float32(0.0)
        self._st(Self.RHO, PK_RATE_GIVEN, one)
        self._st(Self.RHO, PK_RATE_MODELLED, rho1)
        self._st(Self.RHO, PK_DUR_MODELLED, rho2)
        self._st(Self.KAP, PK_RATE_GIVEN, kap0)
        self._st(Self.KAP, PK_RATE_MODELLED, kap1)
        self._st(Self.KAP, PK_DUR_MODELLED, kap2)
        # what `scale_first` folded into compartment 1's coefficients, F1 and per mode exp(lambda_i (ALAG1 - a_v)),
        # divided out once per subject (it was divided out at every start and end of an infusion, with the two
        # tests of which parameters are estimated inside that loop): an infusion's rate term is UNF_i times its rate
        var a_k = self._dp(1)
        var fold = one
        if f_k >= 0:
            fold = _pv[Self.A](sd, f_k)
        var dlag = zero
        if a_k >= 0:
            dlag = _pv[Self.A](sd, a_k)
            dlag.w[0] = Float32(0.0)
        var which = Self.ADEP if self.oral else Self.ACEN
        for i in range(self.nall):  # small-loop(over the modes, once per subject and pass: at most HNM)
            var fi = fold
            if a_k >= 0:
                fi = hmul(fold, hexp(hmul(self._ld(Self.LAM, i), dlag)))
            self._st(Self.UNF, i, hdiv(self._ld(which, i), fi))
        self._st(Self.RHO, 3, dlag)
        self._xw()[unsafe_offset=2] = Float32(1.0)

    @always_inline
    def _stream_numbers(mut self, rate: Float32, kind: Int, dur: Float32, mut r: HD[Self.A], mut ddur: HD[Self.A]):
        """Lane w802: an infusion into compartment 1 as numbers: `r` its rate, `ddur` its duration less the
        duration's value `dur` (a number of value 0: what the estimated parameters move its end by, beside the
        lag). The kind's two numbers of `_dose_table` scaled by the engine's words: one form for every kind."""
        if self._xw()[unsafe_offset=2] == Float32(0.0):
            self._dose_table()
        r = hscale(self._ld(Self.RHO, kind), rate)
        r.w[0] = rate
        ddur = hscale(self._ld(Self.KAP, kind), dur)

    def modal_stream(mut self, c: Int, rate: Float32, kind: Int, dur: Float32, start: Bool, copies: Int):
        # the engine calls this for PK_METHOD_MODAL_X alone (the X variant); an X False state has nothing here
        comptime if Self.X:
            self._stream_x(c, rate, kind, dur, start, copies)

    def _stream_x(mut self, c: Int, rate: Float32, kind: Int, dur: Float32, start: Bool, copies: Int):
        """`modal_stream` of the X variant."""
        # an infusion with no estimated dose parameter is the engine's rate word alone
        if self._dpk() == 0 or c != 0:
            return
        var r = hconst[Self.A](rate)
        var ddur = hconst[Self.A](Float32(0.0))
        self._stream_numbers(rate, kind, dur, r, ddur)
        if copies != 1:
            # the earlier infusions of a steady-state regimen that still run, told at once: their rate terms and
            # their start jumps are one infusion's times their number
            r = hscale(r, Float32(copies))
        # what the estimated parameters move this edge by: the lag's part (the subject's table), and at an end the
        # duration's
        var shift = self._ld(Self.RHO, 3)
        if not start:
            shift = hadd(shift, ddur)
        var xw = self._xw()
        var first = xw[unsafe_offset=1] == Float32(0.0)
        var last = xw[unsafe_offset=1] == Float32(1.0)
        for i in range(self.nall):  # small-loop(over the modes of one infusion's start or end: at most HNM)
            var lam = self._ld(Self.LAM, i)
            # the unfolded coefficient (the subject's table: no test of which parameters are estimated here) times
            # the rate
            var w = hmul(self._ld(Self.UNF, i), r)
            if start:
                if first:
                    self._st(Self.URT, i, w)
                else:
                    self._st(Self.URT, i, hadd(self._ld(Self.URT, i), w))
            elif not last:
                self._st(Self.URT, i, hsub(self._ld(Self.URT, i), w))
            comptime if Self.A != 0:
                # the moved edge's jump (the struct's note): w (exp(lambda_i shift) - 1) / lambda_i, of value 0
                var em = hexp(hmul(lam, shift))
                em.w[0] = Float32(0.0)
                var jump = hdiv(hmul(w, em), lam)
                if start:
                    self._st(Self.AMT, i, hsub(self._ld(Self.AMT, i), jump))
                else:
                    self._st(Self.AMT, i, hadd(self._ld(Self.AMT, i), jump))
        if start:
            xw[unsafe_offset=1] = ad(xw[unsafe_offset=1], Float32(copies))
        else:
            xw[unsafe_offset=1] = sb(xw[unsafe_offset=1], Float32(1.0))
        if self.nall > self.nlive:
            self.nlive = self.nall

    def modal_ss(mut self, c: Int, u: Float32, ii: Float32, dur: Float32, bolus: Bool, kind: Int):
        var dep = self.oral and c == 0
        var k = self.nall if dep else self.ncen
        var z = hconst[Self.A](Float32(0.0))
        for i in range(HNM):
            self._st(Self.AMT, i, z)
        comptime if Self.X:
            self._ss_x(u, ii, dur, bolus, kind, dep, k, c)
        else:
            # as before lane w802 (the engine's PK_METHOD_MODAL hands the bioavailable bolus or the rate)
            for i in range(k):
                var a = self._ld(Self.ADEP if dep else Self.ACEN, i)
                self._st(Self.AMT, i, hmul(hscale(a, u), _ss_coef(self._ld(Self.LAM, i), ii, dur, bolus)))
        self.nlive = k

    def _ss_x(mut self, u: Float32, ii: Float32, dur: Float32, bolus: Bool, kind: Int, dep: Bool, k: Int, c: Int):
        """`modal_ss` of the X variant: the modes' amounts (zeroed by the caller)."""
        if not bolus and self._dpk() != 0 and c == 0:
            # lane w802: a steady-state regimen of infusions into compartment 1 under estimated dose parameters.
            # The rate and the duration are numbers (`_stream_numbers`, `_ss_coef_h`); the coefficient is unfolded
            # of F1 (which moves the duration or the rate, not the amount per time of a given rate) and keeps the
            # lag's factor exp(lambda_i (ALAG1 - a_v)), which shifts the whole regimen; the earlier infusions still
            # running reach `modal_stream` next, whose start jump completes the shift for them
            var r = hconst[Self.A](u)
            var ddur = hconst[Self.A](Float32(0.0))
            self._stream_numbers(u, kind, dur, r, ddur)
            var durh = haddc(ddur, dur)
            var sd: HPtr = self.ar.jw().unsafe_offset(HdLayout.SEED)
            var f_k = self._dp(0)
            for i in range(k):
                var a = self._ld(Self.ADEP if dep else Self.ACEN, i)
                if f_k >= 0:
                    a = hdiv(a, _pv[Self.A](sd, f_k))
                self._st(Self.AMT, i, hmul(hmul(a, r), _ss_coef_h(self._ld(Self.LAM, i), ii, dur, durh)))
        else:
            for i in range(k):
                var a = self._ld(Self.ADEP if dep else Self.ACEN, i)
                self._st(Self.AMT, i, hmul(hscale(a, u), _ss_coef_x(self._ld(Self.LAM, i), ii, dur, bolus)))

    def modal_ss_const(mut self, c: Int, rate: Float32, kind: Int):
        """Lane w802, the steady-state infusion record (pkpd/engine.mojo): mode i's amount a_i r / lambda_i, the
        limit of `modal_advance`'s infusion term. Compartment 1's coefficient carries its estimated F1 (which
        multiplies this record's rate) and is taken out of the lag's factor, which does not move this record; the
        rate R1 of a RATE -1 record is its number."""
        var dep = self.oral and c == 0
        var k = self.nall if dep else self.ncen
        var z = hconst[Self.A](Float32(0.0))
        for i in range(HNM):
            self._st(Self.AMT, i, z)
        var r = hconst[Self.A](rate)
        var a_k = -1
        var dlag = hconst[Self.A](Float32(0.0))
        if self._dpk() != 0 and c == 0:
            var sd: HPtr = self.ar.jw().unsafe_offset(HdLayout.SEED)
            if kind == PK_RATE_MODELLED:
                r = _pv[Self.A](sd, self._dp(2))
            a_k = self._dp(1)
            if a_k >= 0:
                dlag = _pv[Self.A](sd, a_k)
                dlag.w[0] = Float32(0.0)
        for i in range(k):
            var lam = self._ld(Self.LAM, i)
            var a = self._ld(Self.ADEP if dep else Self.ACEN, i)
            if a_k >= 0:
                a = hdiv(a, hexp(hmul(lam, dlag)))
            self._st(Self.AMT, i, hdiv(hmul(a, r), lam))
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

    def modal_rates_aside(mut self):
        """Compartment 1's running infusions under estimated dose parameters, put aside with their rate terms: the engine
        steps an SS 2 regimen from its last arrival to the record's time alone (pkpd/engine.mojo `_ss_carry`). The engine
        keeps its own rate words of every other infusion."""
        comptime if Self.X:
            var xw = self._xw()
            var running = xw[unsafe_offset=1]
            xw[unsafe_offset=3] = running
            if running > Float32(0.0):
                for i in range(self.nall):  # small-loop(over the modes, once such a record: at most HNM)
                    self._st(Self.URK, i, self._ld(Self.URT, i))
                xw[unsafe_offset=1] = Float32(0.0)

    def modal_rates_back(mut self):
        """The infusions put aside run again: their rate terms are added to those of the regimen's own that still run."""
        comptime if Self.X:
            var xw = self._xw()
            var kept = xw[unsafe_offset=3]
            if kept > Float32(0.0):
                var own = xw[unsafe_offset=1] > Float32(0.0)
                for i in range(self.nall):  # small-loop(over the modes, once such a record: at most HNM)
                    var u = self._ld(Self.URK, i)
                    self._st(Self.URT, i, hadd(self._ld(Self.URT, i), u) if own else u)
                xw[unsafe_offset=1] = ad(xw[unsafe_offset=1], kept)


struct HdDose[A: Int, X: Bool = False](Movable):
    """the former jet catalogue's `SubjectDose` over directional numbers: one subject's rows through the dosing-event engine.

    `X` (lane w802; `HdWords`): X False is the struct as it was before the lane, over the engine's PK_METHOD_MODAL;
    X True runs PK_METHOD_MODAL_X over the X words, takes `f_k` as the dose word of F1, R1 and D1
    (nlme/layout.mojo `nlme_dose_word`, from nlme/spec.mojo `spec_read[K, True]`) and can say that the engine's
    queue overflowed (`overflowed`)."""
    var st: HdModal[Self.A, Self.X]
    var e: PkEng
    var opt: PkOptions
    var r_stop: Int
    var status: Int
    var iv: Array[Int32, 1]
    var t_prev: Float32
    var log_f: Bool             # the X variant: `record` hands over log f (NLME_LOG_F_BIT of the dose word)

    def __init__(out self, model: Int, ar: NlmeArena, rf: FPtr, ri: IPtr, r0: Int, r1: Int, alag_k: Int, f_k: Int,
                 every_row: Bool = False):
        var oral = model_is_oral(model)
        var n = NLME_DOSE_N if oral else 1
        var opt = PkOptions(PK_ROUTE_IV, n, False, Float32(1e-3), Float32(1e-6), Float32(0.0), Float32(0.0), 0,
                            Float32(1e-6), Float32(1e-9), 0)
        # the last observation bounds the run unless every row is read (PRED / IPRED of every record)
        var stop = r1
        if not every_row:
            while stop > r0 and Int(ri[unsafe_offset=(stop - 1) * RI_STRIDE + RI_EVID]) != EVID_OBS:  # driver-loop: over the trailing non-observation rows
                stop -= 1
        var e = pk_engine_begin[HdWords[Self.X].METHOD, RF_STRIDE](opt, 0, 0, rf, r0, r1)
        e.next_stop = r0 + 1
        var rb = e.r
        self.t_prev = e.t_cur
        self.e = e^
        self.opt = opt^
        var sd: HPtr = ar.jw().unsafe_offset(HdLayout.SEED)
        self.st = HdModal[Self.A, Self.X](model, ar, HdLayout.MODAL, sd)
        var ws = ar.ew()
        var dm = ws.unsafe_offset(HdWords[Self.X].EW)
        for c in range(4 * NLME_DOSE_N):
            dm[unsafe_offset=c] = Float32(0.0)
        for c in range(n):
            dm[unsafe_offset=c] = Float32(1.0)
            ws[unsafe_offset=rb + c] = Float32(0.0)
        self.iv = Array[Int32, 1](fill=Int32(0))
        self.r_stop = stop
        self.status = PK_OK
        self.log_f = False
        comptime if Self.X:
            self.log_f = (f_k & NLME_LOG_F_BIT) != 0
            # lane w802, the X variant: the estimated dose parameters of doses into compartment 1, the lag time and
            # the three of the dose word (bioavailability, modelled rate R1, modelled duration D1)
            var fx = (f_k & 15) - 1
            var r_k = ((f_k >> 4) & 15) - 1
            var d_k = ((f_k >> 8) & 15) - 1
            if alag_k >= 0 or (f_k & (NLME_LOG_F_BIT - 1)) != 0:
                var fj = hconst[Self.A](Float32(1.0))
                if fx >= 0:
                    fj = _pv[Self.A](sd, fx)
                var aj = hconst[Self.A](Float32(0.0))
                var a_v = Float32(0.0)
                if alag_k >= 0:
                    aj = _pv[Self.A](sd, alag_k)
                    a_v = aj.w[0]
                if alag_k >= 0 or fx >= 0:
                    self.st.scale_first(fj, aj, a_v, alag_k >= 0)
                if alag_k >= 0:
                    dm[unsafe_offset=n] = a_v
                # the values the engine times compartment 1's infusions with (NONMEM: the duration F AMT / RATE or
                # F AMT / R, the rate F AMT / D); their derivatives are the modal state's (`HdModal`)
                if fx >= 0:
                    dm[unsafe_offset=0] = fj.w[0]
                if r_k >= 0:
                    dm[unsafe_offset=2 * n] = _pv[Self.A](sd, r_k).w[0]
                if d_k >= 0:
                    dm[unsafe_offset=3 * n] = _pv[Self.A](sd, d_k).w[0]
                self.st.dose_params(fx, alag_k, r_k, d_k)
        else:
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
                    dm[unsafe_offset=n] = a_v

    @always_inline
    def overflowed(self) -> Bool:
        """The X variant: the engine failed for this subject because its queue overflowed (PK_ERR_QUEUE: more
        infusions running, or dose series pending, at once than it holds at these parameters). Lane w802: the passes
        turn it into the overflow word (nlme/arith.mojo `over32`), so the cause is not lost in a NaN. Read only
        under `comptime if X` (an X False fit's queues are the data's, refused at admission)."""
        return self.status == PK_ERR_QUEUE

    def record(mut self, rf: FPtr, ri: IPtr, r: Int, want: Bool, mut f: HD[Self.A]):
        """Row r (rows in order), into `f`: the concentration at its time (its logarithm with `log_f`, -inf where it is
        0), its own dose or reset included, when `want` (else zero); NaN once the engine has failed for this
        subject."""
        f = hconst[Self.A](Float32(0.0))
        if r >= self.r_stop:
            return
        if self.status != PK_OK:
            f.w[0] = nan32()
            return
        var wsp = self.st.ar.ew()
        var dmp = wsp.unsafe_offset(HdWords[Self.X].EW)
        var ivp = self.iv.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var d = pk_record_read[RF_STRIDE, RI_STRIDE](rf, ri, r)
        var s = pk_record_before[HdWords[Self.X].METHOD, HdModal[Self.A, Self.X], RF_STRIDE, RI_STRIDE, False](
            self.e, self.st, self.opt, wsp, ivp, wsp, 0, ivp, dmp, 0, rf, ri, self.r_stop, r, d, self.t_prev, wsp, 0,
            False)
        if s == PK_OK:
            s = pk_record_after[HdWords[Self.X].METHOD, HdModal[Self.A, Self.X], RF_STRIDE, RI_STRIDE](
                self.e, self.st, self.opt, wsp, ivp, wsp, 0, ivp, dmp, 0, rf, ri, d)
        # after the row's own action (lane w719, run r18: it was read before it, so PRED and IPRED of an IV bolus's own
        # record were 0): NONMEM introduces a bolus "at the event time (before ERROR is called with the event record)",
        # NONMEM Users Guide VI. An observation has no action, so its value is the same either side
        if s == PK_OK and want:
            f = self.st.conc()
            comptime if Self.X:
                if self.log_f:
                    f = hlog(f)
        self.status = s
        if s != PK_OK:
            f.w[0] = nan32()
