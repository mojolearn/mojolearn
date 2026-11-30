# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE STRUCTURAL MODEL CATALOGUE (lanes nlme-1, pmx-gaps-1): closed-form
linear compartment models with first-order elimination, written once over jets
(nlme/jet.mojo) so each prediction carries its exact first and second
derivatives with respect to the structural parameters, and with a
third-order jet (`pk_modes[S, K, T3]`, Laplace's outer gradient only; lane
nlme-2) its third derivatives. `Modes = ModesN[MK, 1]` is what FO, FOCE and
FOCEI use at width MK, unchanged.

    code  model                         parameters (order)          NONMEM          width K
    1     one compartment, IV           CL, V                       ADVAN1 TRANS2   MK (5)
    2     one compartment, oral         KA, CL, V                   ADVAN2 TRANS2   MK
    3     two compartments, IV          CL, V1, Q, V2               ADVAN3 TRANS4   MK
    4     two compartments, oral        KA, CL, V1, Q, V2           ADVAN4 TRANS4   MK
    5     three compartments, IV        CL, V1, Q2, V2, Q3, V3      ADVAN11 TRANS4  MK3 (7)
    6     three compartments, oral      KA, CL, V1, Q2, V2, Q3, V3  ADVAN12 TRANS4  MK3
    lane pmx-gaps-2, the rate-constant forms of the same models (`_rate_modes`, after the six above):
    7     one compartment, IV           K, V                        ADVAN1 TRANS1   MK
    8     one compartment, oral         KA, K, V                    ADVAN2 TRANS1   MK
    9     two compartments, IV          K, V1, K12, K21             ADVAN3 TRANS1   MK
    10    two compartments, oral        KA, K, V1, K12, K21         ADVAN4 TRANS1   MK
    11    three compartments, IV        K, V1, K12, K21, K13, K31   ADVAN11 TRANS1  MK3
    12    three compartments, oral      KA, K, V1, K12, K21, K13, K31  ADVAN12 TRANS1  MK3
    13    one compartment, IV           K, CL (V = CL / K)          (nlme SSfol)    MK
    14    one compartment, oral         KA, K, CL (V = CL / K)      (nlme SSfol)    MK
    (NONMEM's ADVAN4 / ADVAN12 number the compartments from the depot: its K23, K32, K24, K42 are K12, K21, K13, K31
    here, central 1.)

The central concentration after a unit bolus into the dosing compartment is a
sum of exponential modes, C(t) = sum_m A_m exp(-lambda_m t) (`pk_modes`): at
most three modes at width MK, four at MK3 (`ModesN.NM`).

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

THE THREE-COMPARTMENT RATES (lane pmx-gaps-1) are the roots of
l^3 - a2 l^2 + a1 l - a0 (pkpd/linear3_bodies.mojo `pk3_setup`, the same
polynomial): their values by the same trigonometric (Viete) form in float32,
their derivatives by Newton steps taken on jets from that value (a Newton step
on a jet whose value is a simple root makes the derivatives exact to twice the
order plus one: one step gives the first order, two give the second and third),
so no inverse trigonometric function is differentiated. Coefficients (partial
fractions of the central response):
    IV, unit bolus into the central compartment:
        A_i = (k21 - l_i)(k31 - l_i) / (V1 prod_{j != i} (l_j - l_i))
    oral, unit dose into the depot: the disposition modes A_i KA / (KA - l_i) and
        the absorption mode KA (k21 - KA)(k31 - KA) / (V1 prod_i (l_i - KA)).
Rate constants closer than 1e-4 of the largest (as `pk3_setup` refuses them) or a
polynomial with no three positive roots give the subject NaN predictions (the
outer line search rejects the point).
"""
from nlme.arith import ml, ad, sb, dv, nan32
from nlme.jet import (
    JetN, jconst, jvar, jadd, jsub, jscale, jmul, jdiv, jexp, jsqrt, jrecip, JetWords, jet_load_words, jet_store_words,
)
from nlme.layout import (
    MK, MODEL_ONE_CMT, MODEL_ONE_CMT_ORAL, MODEL_TWO_CMT, MODEL_TWO_CMT_ORAL, MODEL_THREE_CMT,
    MODEL_THREE_CMT_ORAL, model_is_oral, RF_STRIDE, RI_STRIDE, RI_EVID, EVID_OBS,
    MODEL_ONE_CMT_RATE, MODEL_ONE_CMT_ORAL_RATE, MODEL_TWO_CMT_RATE, MODEL_TWO_CMT_ORAL_RATE, MODEL_THREE_CMT_RATE,
    MODEL_THREE_CMT_ORAL_RATE, MODEL_ONE_CMT_KCL, MODEL_ONE_CMT_ORAL_KCL,
)
from pkpd.bodies import FPtr, IPtr, pk_a, pk_m, pk_q, pk_s, pk_fma, pk_sqrt, pk_acos, pk_cos, pk_abs, pk_max, pk_finite
from pkpd.codes import PK_MMAX, PK_METHOD_MODAL, PK_OK, PK_ROUTE_IV
from pkpd.engine import (
    PkModalState, PkEng, PkOptions, PK_STREAMS_MAX, PK_PENDING_MAX, pk_engine_begin, pk_record_read,
    pk_record_before, pk_record_after,
)
from pkpd.linear3_bodies import pk3_overlap


@fieldwise_init
struct ModesN[K: Int, T: Int](Copyable, Movable):
    """Up to NM exponential modes of the unit-bolus response: three at width MK, four at MK3 (the
    three-compartment oral model)."""
    # lane nlme-bits-1: the jets first, the count last (no padding between `n` and the jets' alignment; a ModesN
    # crosses `_pk_modes_called` through memory: nlme/jet.mojo NO IMPLICIT PADDING note)
    comptime NM = 3 if Self.K <= 5 else 4
    var a: Array[JetN[Self.K, Self.T], Self.NM]
    var l: Array[JetN[Self.K, Self.T], Self.NM]
    var n: Int


comptime Modes = ModesN[MK, 1]


@always_inline
def _no_modes[K: Int, T: Int]() -> ModesN[K, T]:
    var z = jconst[K, T](Float32(0.0))
    return ModesN[K, T](Array[JetN[K, T], ModesN[K, T].NM](fill=z), Array[JetN[K, T], ModesN[K, T].NM](fill=z), 0)


@fieldwise_init
struct TwoRates[K: Int, T: Int](ImplicitlyCopyable, Movable):
    var alpha: JetN[Self.K, Self.T]
    var beta: JetN[Self.K, Self.T]
    var k21: JetN[Self.K, Self.T]


@always_inline
def _two_cmt_rates[K: Int, T: Int, //, S: Bool](cl: JetN[K, T], v1: JetN[K, T], q: JetN[K, T],
                                                v2: JetN[K, T]) -> TwoRates[K, T]:
    """alpha, beta and k21 of the two-compartment model."""
    var k10 = jdiv[S](cl, v1)
    var k12 = jdiv[S](q, v1)
    var k21 = jdiv[S](q, v2)
    return _two_cmt_rates_k[S](k10, k12, k21)


@always_inline
def _two_cmt_rates_k[K: Int, T: Int, //, S: Bool](k10: JetN[K, T], k12: JetN[K, T],
                                                  k21: JetN[K, T]) -> TwoRates[K, T]:
    """alpha, beta and k21 from the rate constants (lane pmx-gaps-2: `_two_cmt_rates`' tail, moved here unchanged so
    the rate-constant form shares it)."""
    var s = jadd[S](jadd[S](k10, k12), k21)
    var p = jmul[S](k10, k21)
    var disc = jsqrt[S](jsub[S](jmul[S](s, s), jscale[S](p, Float32(4.0))))
    var alpha = jscale[S](jadd[S](s, disc), Float32(0.5))
    var beta = jdiv[S](p, alpha)
    return TwoRates[K, T](alpha, beta, k21)


@always_inline
def _cubic_root_jet[K: Int, T: Int, //, S: Bool](l0: Float32, a2: JetN[K, T], a1: JetN[K, T],
                                                 a0: JetN[K, T]) -> JetN[K, T]:
    """The jet of the simple root l0 of l^3 - a2 l^2 + a1 l - a0 (coefficients as jets): Newton steps on the jet
    from the constant l0, the value kept at l0 (module note: one step for first derivatives, two for the
    second and third)."""
    var l = jconst[K, T](l0)
    comptime STEPS = 2 if S else 1
    comptime for _ in range(STEPS):
        var p = jsub[S](jmul[S](jadd[S](jmul[S](jsub[S](l, a2), l), a1), l), a0)
        var dp = jadd[S](jmul[S](jsub[S](jscale[S](l, Float32(3.0)), jscale[S](a2, Float32(2.0))), l), a1)
        l = jsub[S](l, jdiv[S](p, dp))
        l.v = l0
    return l


@always_inline
def _three_cmt_modes[K: Int, T: Int, //, S: Bool](mut m: ModesN[K, T], o: Int, depot: Bool,
                                                  pv: SIMD[DType.float32, 8]):
    """The three-compartment modes (module note): parameters CL, V1, Q2, V2, Q3, V3 at pv[o ..] (jet variables
    o ..), KA at pv[0] for the oral model's depot response (`depot`)."""
    var cl = jvar[K, T](pv[o], o)
    var v1 = jvar[K, T](pv[o + 1], o + 1)
    var q2 = jvar[K, T](pv[o + 2], o + 2)
    var v2 = jvar[K, T](pv[o + 3], o + 3)
    var q3 = jvar[K, T](pv[o + 4], o + 4)
    var v3 = jvar[K, T](pv[o + 5], o + 5)
    var k10 = jdiv[S](cl, v1)
    var k12 = jdiv[S](q2, v1)
    var k21 = jdiv[S](q2, v2)
    var k13 = jdiv[S](q3, v1)
    var k31 = jdiv[S](q3, v3)
    _three_cmt_modes_k[S](m, k10, k12, k21, k13, k31, v1, o, depot, pv)


@always_inline
def _three_cmt_modes_rate[K: Int, T: Int, //, S: Bool](mut m: ModesN[K, T], o: Int, depot: Bool,
                                                       pv: SIMD[DType.float32, 8]):
    """Lane pmx-gaps-2: the three-compartment modes from the rate-constant form K, V1, K12, K21, K13, K31 at
    pv[o ..] (KA at pv[0] for the oral model's depot)."""
    var k10 = jvar[K, T](pv[o], o)
    var v1 = jvar[K, T](pv[o + 1], o + 1)
    var k12 = jvar[K, T](pv[o + 2], o + 2)
    var k21 = jvar[K, T](pv[o + 3], o + 3)
    var k13 = jvar[K, T](pv[o + 4], o + 4)
    var k31 = jvar[K, T](pv[o + 5], o + 5)
    _three_cmt_modes_k[S](m, k10, k12, k21, k13, k31, v1, o, depot, pv)


@always_inline
def _three_cmt_modes_k[K: Int, T: Int, //, S: Bool](mut m: ModesN[K, T], k10: JetN[K, T], k12: JetN[K, T],
                                                    k21: JetN[K, T], k13: JetN[K, T], k31: JetN[K, T],
                                                    v1: JetN[K, T], o: Int, depot: Bool,
                                                    pv: SIMD[DType.float32, 8]):
    """The three-compartment modes from the rate constants and V1 (lane pmx-gaps-2: `_three_cmt_modes`' body after
    its rate constants, moved here unchanged so the rate-constant form shares it)."""
    var a2 = jadd[S](jadd[S](jadd[S](jadd[S](k10, k12), k13), k21), k31)
    var a1 = jmul[S](k10, k21)
    a1 = jadd[S](a1, jmul[S](k10, k31))
    a1 = jadd[S](a1, jmul[S](k12, k31))
    a1 = jadd[S](a1, jmul[S](k13, k21))
    a1 = jadd[S](a1, jmul[S](k21, k31))
    var a0 = jmul[S](jmul[S](k10, k21), k31)
    # the roots' values: the trigonometric form of pkpd/linear3_bodies.mojo `pk3_setup`
    var sh = pk_q(a2.v, Float32(3.0))
    var p = pk_s(a1.v, pk_m(a2.v, sh))
    var q = pk_s(pk_fma(a1.v, sh, pk_m(Float32(-2.0), pk_m(pk_m(sh, sh), sh))), a0.v)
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
    var ka = jconst[K, T](Float32(0.0))
    var oral = depot and o == 1
    var ne = 3
    if oral:
        ka = jvar[K, T](pv[0], 0)
        lv[3] = pv[0]
        top = pk_max(top, lv[3])
        ne = 4
    for i in range(ne):
        for j in range(i + 1, ne):
            if pk_abs(pk_s(lv[i], lv[j])) <= pk_m(Float32(1e-4), top):
                good = False
    if not good:
        var bad = jconst[K, T](nan32())
        m.n = ne
        for i in range(ne):
            m.a[i] = bad
            m.l[i] = bad
        return
    var lam = Array[JetN[K, T], 3](fill=ka)
    for i in range(3):
        lam[i] = _cubic_root_jet[S](lv[i], a2, a1, a0)
    for i in range(3):
        # A_i = (k21 - l_i)(k31 - l_i) / (V1 prod_{j != i} (l_j - l_i))
        var den = v1
        for j in range(3):
            if j != i:
                den = jmul[S](den, jsub[S](lam[j], lam[i]))
        var num = jmul[S](jsub[S](k21, lam[i]), jsub[S](k31, lam[i]))
        var ai = jdiv[S](num, den)
        if oral:
            # the depot response's disposition mode: A_i KA / (KA - l_i)
            ai = jdiv[S](jmul[S](ai, ka), jsub[S](ka, lam[i]))
        m.a[i] = ai
        m.l[i] = lam[i]
    m.n = 3
    if oral:
        # KA (k21 - KA)(k31 - KA) / (V1 prod_i (l_i - KA))
        var den = v1
        for i in range(3):
            den = jmul[S](den, jsub[S](lam[i], ka))
        var num = jmul[S](ka, jmul[S](jsub[S](k21, ka), jsub[S](k31, ka)))
        comptime if ModesN[K, T].NM > 3:
            m.a[3] = jdiv[S](num, den)
            m.l[3] = ka
        m.n = 4


@always_inline
def pk_modes[S: Bool, K: Int = MK, T: Int = 1](model: Int, depot: Bool, pv: SIMD[DType.float32, 8]) -> ModesN[K, T]:
    """The modes of the unit-bolus central response for the dosing
    compartment (`depot` for an oral model's CMT 1), at parameter values `pv`
    (the model's order, jet variable k for parameter k). The three-compartment
    models (codes 5, 6) are compiled at widths of at least seven lanes only
    (nlme/layout.mojo `model_width`; the columns never run them at MK)."""
    # lane nlme-light-2: at third order (Laplace's trace pass, two calls per subject pass: the central and the depot
    # modes) the body is ONE called instantiation per (S, K, T), its ~6 KB result written in the caller's storage
    # (ModesN is memory-only: the result travels by address), not inlined at both sites; every other order inlines
    # the same body as before (nlme/jet.mojo module note: same bits)
    comptime if T > 1:
        # lane nlme-bits-1: the modes cross the call as raw words (nlme/jet.mojo RULE beside `_jadd_called`)
        comptime W = JetN[K, T].WORDS
        comptime NM = ModesN[K, T].NM
        var words = Array[Float32, 2 * NM * W](uninitialized=True)
        var pm: JetWords = words.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var n = _pk_modes_called[S, K, T](model, depot, pv, pm)
        var dst = _no_modes[K, T]()
        for i in range(NM):
            dst.a[i] = jet_load_words[K, T](pm + i * W)
            dst.l[i] = jet_load_words[K, T](pm + (NM + i) * W)
        dst.n = n
        _ = words^
        return dst^
    else:
        return _pk_modes_body[S, K, T](model, depot, pv)


@no_inline
def _pk_modes_called[S: Bool, K: Int, T: Int](model: Int, depot: Bool, pv: SIMD[DType.float32, 8],
                                             pm: JetWords) -> Int:
    """Third order: `pk_modes`' one called instantiation per (S, K, T) (lane nlme-light-2)."""
    # lane nlme-bits-1: the modes out as raw words (a[i] at i W, l[i] at (NM + i) W), the count as the return value
    comptime W = JetN[K, T].WORDS
    comptime NM = ModesN[K, T].NM
    var m = _pk_modes_body[S, K, T](model, depot, pv)
    for i in range(NM):
        jet_store_words[K, T](m.a[i], pm + i * W)
        jet_store_words[K, T](m.l[i], pm + (NM + i) * W)
    return m.n


@always_inline
def _pk_modes_body[S: Bool, K: Int, T: Int](model: Int, depot: Bool, pv: SIMD[DType.float32, 8]) -> ModesN[K, T]:
    """`pk_modes`' one body."""
    var m = _no_modes[K, T]()
    if model == MODEL_ONE_CMT or (model == MODEL_ONE_CMT_ORAL and not depot):
        var cl = jvar[K, T](pv[0], 0) if model == MODEL_ONE_CMT else jvar[K, T](pv[1], 1)
        var v = jvar[K, T](pv[1], 1) if model == MODEL_ONE_CMT else jvar[K, T](pv[2], 2)
        m.n = 1
        m.a[0] = jrecip[S](v)
        m.l[0] = jdiv[S](cl, v)
        return m^
    if model == MODEL_ONE_CMT_ORAL:
        var ka = jvar[K, T](pv[0], 0)
        var cl = jvar[K, T](pv[1], 1)
        var v = jvar[K, T](pv[2], 2)
        var k = jdiv[S](cl, v)
        _one_oral_modes[S](m, ka, k, v)
        return m^
    if model == MODEL_TWO_CMT or (model == MODEL_TWO_CMT_ORAL and not depot):
        var o = 0 if model == MODEL_TWO_CMT else 1
        var cl = jvar[K, T](pv[o], o)
        var v1 = jvar[K, T](pv[o + 1], o + 1)
        var q = jvar[K, T](pv[o + 2], o + 2)
        var v2 = jvar[K, T](pv[o + 3], o + 3)
        _two_iv_modes[S](m, _two_cmt_rates[S](cl, v1, q, v2), v1)
        return m^
    if model == MODEL_TWO_CMT_ORAL:
        var ka = jvar[K, T](pv[0], 0)
        var cl = jvar[K, T](pv[1], 1)
        var v1 = jvar[K, T](pv[2], 2)
        var q = jvar[K, T](pv[3], 3)
        var v2 = jvar[K, T](pv[4], 4)
        _two_oral_modes[S](m, _two_cmt_rates[S](cl, v1, q, v2), v1, ka)
        return m^
    # lane pmx-gaps-1: the three-compartment models, tested after the four above (an existing model's call reaches
    # none of this), and compiled only where the jet has their seven lanes
    comptime if K >= 7:
        if model == MODEL_THREE_CMT:
            _three_cmt_modes[S](m, 0, False, pv)
            return m^
        if model == MODEL_THREE_CMT_ORAL:
            _three_cmt_modes[S](m, 1, depot, pv)
            return m^
    # lane pmx-gaps-2: the rate-constant forms (codes 7-14), tested after every clearance form (an existing model's
    # call reaches none of this): the same closed forms from K, K12, K21 ... (and V = CL / K for codes 13, 14)
    return _rate_modes[S, K, T](model, depot, pv)


@always_inline
def _one_oral_modes[K: Int, T: Int, //, S: Bool](mut m: ModesN[K, T], ka: JetN[K, T], k: JetN[K, T], v: JetN[K, T]):
    """The one-compartment oral depot response: c = KA / (V (KA - k)) at rates k and KA (lane pmx-gaps-2: the
    clearance arm's lines, moved here unchanged so the rate forms share them)."""
    var c = jdiv[S](ka, jmul[S](v, jsub[S](ka, k)))
    m.n = 2
    m.a[0] = c
    m.l[0] = k
    m.a[1] = jscale[S](c, Float32(-1.0))
    m.l[1] = ka


@always_inline
def _two_iv_modes[K: Int, T: Int, //, S: Bool](mut m: ModesN[K, T], r: TwoRates[K, T], v1: JetN[K, T]):
    """The two-compartment central-dose response from its rates (lane pmx-gaps-2: moved here unchanged)."""
    var alpha = r.alpha
    var beta = r.beta
    var k21 = r.k21
    var den = jmul[S](v1, jsub[S](alpha, beta))
    m.n = 2
    m.a[0] = jdiv[S](jsub[S](alpha, k21), den)
    m.l[0] = alpha
    m.a[1] = jdiv[S](jsub[S](k21, beta), den)
    m.l[1] = beta


@always_inline
def _two_oral_modes[K: Int, T: Int, //, S: Bool](mut m: ModesN[K, T], r: TwoRates[K, T], v1: JetN[K, T],
                                                 ka: JetN[K, T]):
    """The two-compartment depot response from its rates (lane pmx-gaps-2: moved here unchanged)."""
    var alpha = r.alpha
    var beta = r.beta
    var k21 = r.k21
    var kv = jdiv[S](ka, v1)
    # A_alpha = KA (k21 - alpha) / (V1 (KA - alpha) (beta - alpha))
    m.a[0] = jdiv[S](jmul[S](kv, jsub[S](k21, alpha)), jmul[S](jsub[S](ka, alpha), jsub[S](beta, alpha)))
    m.l[0] = alpha
    # A_beta = KA (k21 - beta) / (V1 (KA - beta) (alpha - beta))
    m.a[1] = jdiv[S](jmul[S](kv, jsub[S](k21, beta)), jmul[S](jsub[S](ka, beta), jsub[S](alpha, beta)))
    m.l[1] = beta
    # A_ka = KA (k21 - KA) / (V1 (alpha - KA) (beta - KA))
    m.a[2] = jdiv[S](jmul[S](kv, jsub[S](k21, ka)), jmul[S](jsub[S](alpha, ka), jsub[S](beta, ka)))
    m.l[2] = ka
    m.n = 3


def _rate_modes[S: Bool, K: Int, T: Int](model: Int, depot: Bool, pv: SIMD[DType.float32, 8]) -> ModesN[K, T]:
    """Lane pmx-gaps-2: the rate-constant forms (nlme/layout.mojo codes 7-14). Not inlined into `pk_modes`, so the
    clearance forms' code is the same as before; reached only by the new codes."""
    var m = _no_modes[K, T]()
    if model == MODEL_ONE_CMT_RATE or model == MODEL_ONE_CMT_KCL or (
            (model == MODEL_ONE_CMT_ORAL_RATE or model == MODEL_ONE_CMT_ORAL_KCL) and not depot):
        # the central response: A = 1 / V at rate K
        var o = 0 if (model == MODEL_ONE_CMT_RATE or model == MODEL_ONE_CMT_KCL) else 1
        var k = jvar[K, T](pv[o], o)
        var w = jvar[K, T](pv[o + 1], o + 1)
        m.n = 1
        if model == MODEL_ONE_CMT_RATE or model == MODEL_ONE_CMT_ORAL_RATE:
            m.a[0] = jrecip[S](w)                 # w = V
        else:
            m.a[0] = jdiv[S](k, w)                # w = CL: 1 / V = K / CL
        m.l[0] = k
        return m^
    if model == MODEL_ONE_CMT_ORAL_RATE or model == MODEL_ONE_CMT_ORAL_KCL:
        var ka = jvar[K, T](pv[0], 0)
        var k = jvar[K, T](pv[1], 1)
        var w = jvar[K, T](pv[2], 2)
        var v = w if model == MODEL_ONE_CMT_ORAL_RATE else jdiv[S](w, k)
        _one_oral_modes[S](m, ka, k, v)
        return m^
    if model == MODEL_TWO_CMT_RATE or (model == MODEL_TWO_CMT_ORAL_RATE and not depot):
        var o = 0 if model == MODEL_TWO_CMT_RATE else 1
        var k10 = jvar[K, T](pv[o], o)
        var v1 = jvar[K, T](pv[o + 1], o + 1)
        var k12 = jvar[K, T](pv[o + 2], o + 2)
        var k21 = jvar[K, T](pv[o + 3], o + 3)
        _two_iv_modes[S](m, _two_cmt_rates_k[S](k10, k12, k21), v1)
        return m^
    if model == MODEL_TWO_CMT_ORAL_RATE:
        var ka = jvar[K, T](pv[0], 0)
        var k10 = jvar[K, T](pv[1], 1)
        var v1 = jvar[K, T](pv[2], 2)
        var k12 = jvar[K, T](pv[3], 3)
        var k21 = jvar[K, T](pv[4], 4)
        _two_oral_modes[S](m, _two_cmt_rates_k[S](k10, k12, k21), v1, ka)
        return m^
    comptime if K >= 7:
        if model == MODEL_THREE_CMT_RATE:
            _three_cmt_modes_rate[S](m, 0, False, pv)
            return m^
        if model == MODEL_THREE_CMT_ORAL_RATE:
            _three_cmt_modes_rate[S](m, 1, depot, pv)
            return m^
    return m^


# ---------------------------------------------------------------- dosing: the one engine (lane pkpd-unify-1)
# TOMBSTONE: nlme-1's own dosing code (`_mode_dose`, `pk_dose`: every earlier dose of the subject superposed in closed
# form at every observation, and nlme/subject.mojo `obs_jet`'s loop over the dose records since the last reset) deleted
# 2026-11-29 by lane pkpd-unify-1: the estimator runs the dosing-event engine of pkpd/engine.mojo (PK_METHOD_MODAL)
# with the modal state below. Recoverable at origin/lane/post090-integrate dd1866cf39 (nlme/pk.mojo,
# nlme/subject.mojo).


@always_inline
def _gain[K: Int, T: Int, //, S: Bool](lam: JetN[K, T], d: Float32) -> JetN[K, T]:
    """(1 - exp(-lambda d)) / lambda: what a unit rate puts into one mode over d."""
    var one = jconst[K, T](Float32(1.0))
    return jdiv[S](jsub[S](one, jexp[S](jscale[S](lam, -d))), lam)


@always_inline
def _ss_coef[K: Int, T: Int, //, S: Bool](lam: JetN[K, T], ii: Float32, dur: Float32, bolus: Bool) -> JetN[K, T]:
    """One mode's steady-state factor just BEFORE a dose of a regimen repeated every ii (pkpd/linear3_bodies.mojo
    `pk3_ss_coef`, the same formula over jets): a bolus, exp(-l ii) / (1 - exp(-l ii)); an infusion lasting dur (any
    dur, also longer than ii, with m = ceil(dur / ii) - 1 earlier infusions still running, which the engine keeps as
    streams), sum_{k=1..m} gain(k ii) + exp(-l ((m + 1) ii - dur)) gain(dur) / (1 - exp(-l ii))."""
    var one = jconst[K, T](Float32(1.0))
    var eii = jexp[S](jscale[S](lam, -ii))
    var om = jsub[S](one, eii)
    if bolus:
        return jdiv[S](eii, om)
    var m = pk3_overlap(ii, dur)
    var s = jconst[K, T](Float32(0.0))
    for k in range(1, m + 1):  # driver-loop: over the earlier infusions still running (m from the data)
        s = jadd[S](s, _gain[S](lam, ml(Float32(k), ii)))
    var tail = jexp[S](jscale[S](lam, -sb(ml(Float32(m + 1), ii), dur)))
    tail = jdiv[S](jmul[S](tail, _gain[S](lam, dur)), om)
    return jadd[S](s, tail)


struct PkModal[K: Int, T: Int, S: Bool](PkModalState):
    """The state of one subject under a catalogue model, in modal form: the central concentration is the sum of the
    modal amounts m_i, each decaying at its own rate lambda_i (the modes of `pk_modes`). A bolus of F AMT into a
    compartment adds F AMT A_i to every mode the compartment reaches (A_i: that compartment's unit-bolus coefficients;
    an oral model's central modes are the first ones of its depot modes, the same rates in the same order); an
    infusion of rate R adds R A_i gain_i over an interval. This is the superposition of the closed forms, kept as a
    running state, so a row costs one exponential per live mode whatever the number of earlier doses. Every value is
    a jet over the structural parameters (`S`: with the Hessian; `T`: third order for Laplace) at width `K`, with
    NM mode slots (three at width MK, as before the width existed; four at MK3: lane pmx-gaps-1)."""

    comptime NM = ModesN[Self.K, Self.T].NM
    var lam: Array[JetN[Self.K, Self.T], Self.NM]
    var acen: Array[JetN[Self.K, Self.T], Self.NM]   # unit-bolus coefficients of the central compartment (zero past ncen)
    var adep: Array[JetN[Self.K, Self.T], Self.NM]   # of an oral model's depot
    var m: Array[JetN[Self.K, Self.T], Self.NM]
    var kept: Array[JetN[Self.K, Self.T], Self.NM]
    var nall: Int    # the model's modes
    var ncen: Int    # the modes a central dose reaches
    var nlive: Int   # modes that may hold an amount (0 after a reset)
    var nkept: Int
    var oral: Bool   # last: no padding between fields (nlme/jet.mojo NO IMPLICIT PADDING note)

    def __init__(out self, mc: ModesN[Self.K, Self.T], md: ModesN[Self.K, Self.T], oral: Bool):
        var z = jconst[Self.K, Self.T](Float32(0.0))
        self.lam = Array[JetN[Self.K, Self.T], Self.NM](fill=z)
        self.acen = Array[JetN[Self.K, Self.T], Self.NM](fill=z)
        self.adep = Array[JetN[Self.K, Self.T], Self.NM](fill=z)
        self.m = Array[JetN[Self.K, Self.T], Self.NM](fill=z)
        self.kept = Array[JetN[Self.K, Self.T], Self.NM](fill=z)
        self.oral = oral
        self.ncen = mc.n
        self.nall = md.n if oral else mc.n
        self.nlive = 0
        self.nkept = 0
        comptime for i in range(Self.NM):
            self.acen[i] = mc.a[i]
        if oral:
            comptime for i in range(Self.NM):
                self.lam[i] = md.l[i]
                self.adep[i] = md.a[i]
        else:
            comptime for i in range(Self.NM):
                self.lam[i] = mc.l[i]
        comptime for i in range(1, Self.NM):
            if self.ncen <= i:
                self.acen[i] = z

    @always_inline
    def conc(self) -> JetN[Self.K, Self.T]:
        """The central concentration now: the modal amounts summed in mode order."""
        if self.nlive == 0:
            return jconst[Self.K, Self.T](Float32(0.0))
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
        var one = jconst[Self.K, Self.T](Float32(1.0))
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
        var z = jconst[Self.K, Self.T](Float32(0.0))
        comptime for i in range(Self.NM):
            self.m[i] = z
        self.nlive = 0

    def modal_ss(mut self, c: Int, u: Float32, ii: Float32, dur: Float32, bolus: Bool):
        var dep = self.oral and c == 0
        var k = self.nall if dep else self.ncen
        var z = jconst[Self.K, Self.T](Float32(0.0))
        comptime for i in range(Self.NM):
            self.m[i] = z
        for i in range(k):
            var a = self.adep[i] if dep else self.acen[i]
            self.m[i] = jmul[Self.S](jscale[Self.S](a, u), _ss_coef[Self.S](self.lam[i], ii, dur, bolus))
        self.nlive = k

    def scale_first(mut self, fj: JetN[Self.K, Self.T], aj: JetN[Self.K, Self.T], a_v: Float32, lag: Bool):
        """Lane pmx-gaps-2 (width MKX only, once per subject pass): the estimated bioavailability F1 and lag time
        ALAG1 of doses into compartment 1 (an oral model's depot, an IV model's central compartment), folded into
        that compartment's unit-bolus coefficients: F1 exp(lambda_i (ALAG1 - a_v)) A_i. The engine delivers each
        such dose at TIME + a_v (a_v the lag's value) with F = 1, so the jets carry the exact derivatives in F1 and
        ALAG1: a mode decaying from TIME + ALAG1 is exp(lambda_i (ALAG1 - a_v)) times one decaying from TIME + a_v
        (value 1 at the lag's own value). Doses into compartment 1 are boluses without steady state (nlme/records.mojo
        `nlme_dose_param_check`)."""
        var av = jconst[Self.K, Self.T](a_v)
        comptime for i in range(Self.NM):
            var c = fj
            if lag:
                c = jmul[Self.S](fj, jexp[Self.S](jmul[Self.S](self.lam[i], jsub[Self.S](aj, av))))
            if self.oral:
                self.adep[i] = jmul[Self.S](self.adep[i], c)
            else:
                self.acen[i] = jmul[Self.S](self.acen[i], c)

    def modal_save(mut self):
        comptime for i in range(Self.NM):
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


struct SubjectDose[K: Int, T: Int, S: Bool](Movable):
    """One subject's rows run through the dosing-event engine (pkpd/engine.mojo, PK_METHOD_MODAL) with the modal
    state of its catalogue model. `record(r)` takes row r in order: every event up to its time, the concentration
    there (before r's own action; read only when asked: an observation), then r's action. The rows were admitted
    once per fit (nlme/records.mojo), so the engine's row checks are compiled out (VALIDATE=False). Rows after the
    subject's last observation are not run (nothing reads them) unless `every_row`. The engine's workspace is this
    value's own: the streams and pending doses it reads are the ones it wrote, so nothing is cleared per run but the
    rates."""

    var st: PkModal[Self.K, Self.T, Self.S]
    var e: PkEng
    var opt: PkOptions
    var r_stop: Int
    var status: Int
    # the 4-byte words last, so no padding sits between fields (nlme/jet.mojo NO IMPLICIT PADDING note)
    var ws: Array[Float32, NLME_ENGINE_WORDS]
    var dm: Array[Float32, 4 * NLME_DOSE_N]
    var iv: Array[Int32, 1]
    var t_prev: Float32

    def __init__(out self, model: Int, mc: ModesN[Self.K, Self.T], md: ModesN[Self.K, Self.T], rf: FPtr, ri: IPtr,
                 r0: Int,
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
        self.st = PkModal[Self.K, Self.T, Self.S](mc, md, oral)
        self.ws = Array[Float32, NLME_ENGINE_WORDS](uninitialized=True)
        # the dose modifiers: F = 1, ALAG = 0 (the catalogue has neither); R and D are never read (RATE -1 and -2
        # are refused at admission)
        self.dm = Array[Float32, 4 * NLME_DOSE_N](fill=Float32(0.0))
        self.iv = Array[Int32, 1](fill=Int32(0))
        self.r_stop = stop
        self.status = PK_OK
        for c in range(n):
            self.dm[c] = Float32(1.0)
            self.ws[rb + c] = Float32(0.0)

    def dose_params(mut self, pv: SIMD[DType.float32, 8], alag_k: Int, f_k: Int):
        """Lane pmx-gaps-2 (width MKX only, once per subject pass): ALAG1 = pv[alag_k] and F1 = pv[f_k] (structural
        parameters, jet variables of their own; -1 for one not estimated) on doses into compartment 1: the modal
        coefficients carry them (`PkModal.scale_first`) and the engine's ALAG of compartment 1 is the lag's value."""
        var fj = jconst[Self.K, Self.T](Float32(1.0))
        if f_k >= 0:
            fj = jvar[Self.K, Self.T](pv[f_k], f_k)
        var aj = jconst[Self.K, Self.T](Float32(0.0))
        var a_v = Float32(0.0)
        if alag_k >= 0:
            a_v = pv[alag_k]
            aj = jvar[Self.K, Self.T](a_v, alag_k)
        self.st.scale_first(fj, aj, a_v, alag_k >= 0)
        if alag_k >= 0:
            var n = NLME_DOSE_N if self.st.oral else 1
            self.dm[n] = a_v

    @always_inline
    def jet(self) -> JetN[Self.K, Self.T]:
        """A zero jet of this engine's shape: the caller's storage `record` writes into (made once per pass)."""
        return jconst[Self.K, Self.T](Float32(0.0))

    def record(mut self, rf: FPtr, ri: IPtr, r: Int, want: Bool, mut f: JetN[Self.K, Self.T]):
        """Row r (rows in order), into `f`: the concentration at its time, before its own action, when `want`
        (else zero);
        NaN once the engine has failed for this subject (a queue overflow: more than PK_STREAMS_MAX infusions
        running or PK_PENDING_MAX ADDL series pending at once; lane pmx-gaps-1: admitted records never overflow,
        nlme/records.mojo `nlme_queue_overflow` refuses such data by name, so this is a guard only)."""
        # THE RESULT IN THE CALLER'S STORAGE (lane nlme-bits-1, 2026-11-30): the jet is written through `f`, never
        # returned by value. Returned by value, its value word came back on the NVIDIA device with its low byte
        # replaced by the truncated value wherever the caller stored `.v` (host 0x4099E747, device 0x4099E704:
        # nlme_device_check probe, tools/ops/nlme_side_diff.py); checks/native_tests/jet_return_device_check.mojo
        # names the form that does it.
        # Same work per row: the caller's jet is the one the old return was copied into.
        f = jconst[Self.K, Self.T](Float32(0.0))
        if r >= self.r_stop:
            return
        if self.status != PK_OK:
            f.v = nan32()
            return
        # lane pmx-gaps-1: the workspace is this thread's own array (the per-thread scratch form of the device
        # kernels: a local array in the thread's private memory), reached through its own generic pointer, never
        # through an integer address (pkpd-unify-1's doubt: an integer round trip of a private address)
        var wsp = self.ws.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var dmp = self.dm.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var ivp = self.iv.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var d = pk_record_read[RF_STRIDE, RI_STRIDE](rf, ri, r)
        var s = pk_record_before[PK_METHOD_MODAL, PkModal[Self.K, Self.T, Self.S], RF_STRIDE, RI_STRIDE, False](
            self.e, self.st, self.opt, wsp, ivp, wsp, 0, ivp, dmp, 0, rf, ri, self.r_stop, r, d, self.t_prev, wsp, 0,
            False)
        if s == PK_OK and want:
            f = self.st.conc()
        if s == PK_OK:
            s = pk_record_after[PK_METHOD_MODAL, PkModal[Self.K, Self.T, Self.S], RF_STRIDE, RI_STRIDE](
                self.e, self.st, self.opt, wsp, ivp, wsp, 0, ivp, dmp, 0, rf, ri, d)
        self.status = s
        if s != PK_OK:
            f.v = nan32()
