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
    NlmeArena, JetSlots,
)
from nlme.layout import (
    MK, MQ, MC, MODEL_ONE_CMT, MODEL_ONE_CMT_ORAL, MODEL_TWO_CMT, MODEL_TWO_CMT_ORAL, MODEL_THREE_CMT,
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
                                                v2: JetN[K, T], ar: NlmeArena) -> TwoRates[K, T]:
    """alpha, beta and k21 of the two-compartment model (`ar`: the thread's workspace, read by third-order ops only;
    lane nlme-gpu-frame-1, every op of this catalogue)."""
    var k10 = jdiv[S](cl, v1, ar)
    var k12 = jdiv[S](q, v1, ar)
    var k21 = jdiv[S](q, v2, ar)
    return _two_cmt_rates_k[S](k10, k12, k21, ar)


@always_inline
def _two_cmt_rates_k[K: Int, T: Int, //, S: Bool](k10: JetN[K, T], k12: JetN[K, T],
                                                  k21: JetN[K, T], ar: NlmeArena) -> TwoRates[K, T]:
    """alpha, beta and k21 from the rate constants (lane pmx-gaps-2: `_two_cmt_rates`' tail, moved here unchanged so
    the rate-constant form shares it)."""
    var s = jadd[S](jadd[S](k10, k12, ar), k21, ar)
    var p = jmul[S](k10, k21, ar)
    var disc = jsqrt[S](jsub[S](jmul[S](s, s, ar), jscale[S](p, Float32(4.0), ar), ar), ar)
    var alpha = jscale[S](jadd[S](s, disc, ar), Float32(0.5), ar)
    var beta = jdiv[S](p, alpha, ar)
    return TwoRates[K, T](alpha, beta, k21)


@always_inline
def _cubic_root_jet[K: Int, T: Int, //, S: Bool](l0: Float32, a2: JetN[K, T], a1: JetN[K, T],
                                                 a0: JetN[K, T], ar: NlmeArena) -> JetN[K, T]:
    """The jet of the simple root l0 of l^3 - a2 l^2 + a1 l - a0 (coefficients as jets): Newton steps on the jet
    from the constant l0, the value kept at l0 (module note: one step for first derivatives, two for the
    second and third)."""
    var l = jconst[K, T](l0)
    comptime STEPS = 2 if S else 1
    comptime for _ in range(STEPS):
        var p = jsub[S](jmul[S](jadd[S](jmul[S](jsub[S](l, a2, ar), l, ar), a1, ar), l, ar), a0, ar)
        var dp = jadd[S](jmul[S](jsub[S](jscale[S](l, Float32(3.0), ar), jscale[S](a2, Float32(2.0), ar), ar), l, ar),
                         a1, ar)
        l = jsub[S](l, jdiv[S](p, dp, ar), ar)
        l.v = l0
    return l


@always_inline
def _mode_put[K: Int, T: Int](p: JetWords, i: Int, j: JetN[K, T]):
    """Mode i's jet into the mode words at p (mode i at p + i W; lane nlme-gpu-frame-1: the modes are written
    straight into the thread's workspace, no ModesN value in the subject bodies)."""
    jet_store_words[K, T](j, p + i * JetN[K, T].WORDS)


@always_inline
def _mode_get[K: Int, T: Int](p: JetWords, i: Int) -> JetN[K, T]:
    """Mode i's jet from the mode words at p (`_mode_put`'s layout)."""
    return jet_load_words[K, T](p + i * JetN[K, T].WORDS)


@always_inline
def _three_cmt_modes[S: Bool, K: Int, T: Int](pa: JetWords, pl: JetWords, o: Int, depot: Bool,
                                              pv: SIMD[DType.float32, 8], ar: NlmeArena) -> Int:
    """The three-compartment modes (module note): parameters CL, V1, Q2, V2, Q3, V3 at pv[o ..] (jet variables
    o ..), KA at pv[0] for the oral model's depot response (`depot`). Coefficients to pa, rates to pl
    (`_mode_put`); returns the count."""
    var cl = jvar[K, T](pv[o], o)
    var v1 = jvar[K, T](pv[o + 1], o + 1)
    var q2 = jvar[K, T](pv[o + 2], o + 2)
    var v2 = jvar[K, T](pv[o + 3], o + 3)
    var q3 = jvar[K, T](pv[o + 4], o + 4)
    var v3 = jvar[K, T](pv[o + 5], o + 5)
    var k10 = jdiv[S](cl, v1, ar)
    var k12 = jdiv[S](q2, v1, ar)
    var k21 = jdiv[S](q2, v2, ar)
    var k13 = jdiv[S](q3, v1, ar)
    var k31 = jdiv[S](q3, v3, ar)
    return _three_cmt_modes_k[S](pa, pl, k10, k12, k21, k13, k31, v1, o, depot, pv, ar)


@always_inline
def _three_cmt_modes_rate[S: Bool, K: Int, T: Int](pa: JetWords, pl: JetWords, o: Int, depot: Bool,
                                                   pv: SIMD[DType.float32, 8], ar: NlmeArena) -> Int:
    """Lane pmx-gaps-2: the three-compartment modes from the rate-constant form K, V1, K12, K21, K13, K31 at
    pv[o ..] (KA at pv[0] for the oral model's depot)."""
    var k10 = jvar[K, T](pv[o], o)
    var v1 = jvar[K, T](pv[o + 1], o + 1)
    var k12 = jvar[K, T](pv[o + 2], o + 2)
    var k21 = jvar[K, T](pv[o + 3], o + 3)
    var k13 = jvar[K, T](pv[o + 4], o + 4)
    var k31 = jvar[K, T](pv[o + 5], o + 5)
    return _three_cmt_modes_k[S](pa, pl, k10, k12, k21, k13, k31, v1, o, depot, pv, ar)


@always_inline
def _three_cmt_modes_k[K: Int, T: Int, //, S: Bool](pa: JetWords, pl: JetWords, k10: JetN[K, T], k12: JetN[K, T],
                                                    k21: JetN[K, T], k13: JetN[K, T], k31: JetN[K, T],
                                                    v1: JetN[K, T], o: Int, depot: Bool,
                                                    pv: SIMD[DType.float32, 8], ar: NlmeArena) -> Int:
    """The three-compartment modes from the rate constants and V1 (lane pmx-gaps-2: `_three_cmt_modes`' body after
    its rate constants, moved here unchanged so the rate-constant form shares it). Lane nlme-gpu-frame-1: each
    root's jet goes straight to its rate slot (pl) and is read back from there, so no local array of jets."""
    var a2 = jadd[S](jadd[S](jadd[S](jadd[S](k10, k12, ar), k13, ar), k21, ar), k31, ar)
    var a1 = jmul[S](k10, k21, ar)
    a1 = jadd[S](a1, jmul[S](k10, k31, ar), ar)
    a1 = jadd[S](a1, jmul[S](k12, k31, ar), ar)
    a1 = jadd[S](a1, jmul[S](k13, k21, ar), ar)
    a1 = jadd[S](a1, jmul[S](k21, k31, ar), ar)
    var a0 = jmul[S](jmul[S](k10, k21, ar), k31, ar)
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
        for i in range(ne):
            _mode_put[K, T](pa, i, bad)
            _mode_put[K, T](pl, i, bad)
        return ne
    # the roots' jets into the rate slots l_0 .. l_2 (mode i's rate IS root i), read back from there below
    for i in range(3):
        _mode_put[K, T](pl, i, _cubic_root_jet[S](lv[i], a2, a1, a0, ar))
    for i in range(3):
        # A_i = (k21 - l_i)(k31 - l_i) / (V1 prod_{j != i} (l_j - l_i))
        var li = _mode_get[K, T](pl, i)
        var den = v1
        for j in range(3):
            if j != i:
                den = jmul[S](den, jsub[S](_mode_get[K, T](pl, j), li, ar), ar)
        var num = jmul[S](jsub[S](k21, li, ar), jsub[S](k31, li, ar), ar)
        var ai = jdiv[S](num, den, ar)
        if oral:
            # the depot response's disposition mode: A_i KA / (KA - l_i)
            ai = jdiv[S](jmul[S](ai, ka, ar), jsub[S](ka, li, ar), ar)
        _mode_put[K, T](pa, i, ai)
    if oral:
        # KA (k21 - KA)(k31 - KA) / (V1 prod_i (l_i - KA))
        var den = v1
        for i in range(3):
            den = jmul[S](den, jsub[S](_mode_get[K, T](pl, i), ka, ar), ar)
        var num = jmul[S](ka, jmul[S](jsub[S](k21, ka, ar), jsub[S](k31, ka, ar), ar), ar)
        comptime if ModesN[K, T].NM > 3:
            _mode_put[K, T](pa, 3, jdiv[S](num, den, ar))
            _mode_put[K, T](pl, 3, ka)
        return 4
    return 3


#: The catalogue's model classes (lane nlme-fable-1): a dosing state instantiated for one class compiles that
#: class's closed forms only (`_pk_modes_body`). PKC_ALL, the default of every instantiation but the Apple device
#: column's Laplace trace kernel, compiles the whole catalogue and picks by the run-time model as before.
comptime PKC_ALL = 0
comptime PKC_ONE = 1     # one compartment, IV and oral (clearance form)
comptime PKC_TWO = 2     # two compartments, IV and oral (clearance form)
comptime PKC_THREE = 3   # three compartments, IV and oral (clearance form; widths of at least seven lanes)
comptime PKC_RATE1 = 4   # the rate-constant forms of one compartment (codes 7, 8, 13, 14)
comptime PKC_RATE2 = 5   # of two compartments (codes 9, 10)
comptime PKC_RATE3 = 6   # of three compartments (codes 11, 12; widths of at least seven lanes)
comptime PKC_COUNT = 7


def pk_model_class(model: Int) -> Int:
    """The class (PKC_ONE .. PKC_RATE3) whose closed forms `_pk_modes_body` runs for `model`."""
    if model == MODEL_ONE_CMT or model == MODEL_ONE_CMT_ORAL:
        return PKC_ONE
    if model == MODEL_TWO_CMT or model == MODEL_TWO_CMT_ORAL:
        return PKC_TWO
    if model == MODEL_THREE_CMT or model == MODEL_THREE_CMT_ORAL:
        return PKC_THREE
    if model == MODEL_TWO_CMT_RATE or model == MODEL_TWO_CMT_ORAL_RATE:
        return PKC_RATE2
    if model == MODEL_THREE_CMT_RATE or model == MODEL_THREE_CMT_ORAL_RATE:
        return PKC_RATE3
    return PKC_RATE1


@always_inline
def pk_modes_into[S: Bool, K: Int, T: Int, C: Int = PKC_ALL](model: Int, depot: Bool, pv: SIMD[DType.float32, 8], pa: JetWords,
                                          pl: JetWords, ar: NlmeArena) -> Int:
    """The modes of the unit-bolus central response for the dosing compartment (`depot` for an oral model's CMT 1),
    at parameter values `pv` (the model's order, jet variable k for parameter k): mode i's coefficient jet to
    pa + i W and its rate to pl + i W (W = JetN[K, T].WORDS: the thread's workspace words, lane
    nlme-gpu-frame-1; on Apple the kernel's own local words, nlme/device_backend.mojo `nlme_thread_arena`); returns the count. Only the slots below the count are written. The three-compartment models
    (codes 5, 6) are compiled at widths of at least seven lanes only (nlme/layout.mojo `model_width`; the columns
    never run them at MK)."""
    # lane nlme-light-2: at third order (Laplace's trace pass, two calls per subject pass: the central and the depot
    # modes) the body is ONE called instantiation per (S, K, T), not inlined at both sites; every other order inlines
    # the same body as before (nlme/jet.mojo module note: same bits). Lane nlme-bits-1: the modes cross the call as
    # raw words (nlme/jet.mojo RULE beside `_jadd_called`), the workspace as its three words.
    comptime if T > 1:
        return _pk_modes_called[S, K, T, C](model, depot, pv, pa, pl, ar.ew(), ar.jw())
    else:
        return _pk_modes_body[S, K, T, C](model, depot, pv, pa, pl, ar)


@always_inline
def pk_modes[S: Bool, K: Int = MK, T: Int = 1](model: Int, depot: Bool, pv: SIMD[DType.float32, 8]) -> ModesN[K, T]:
    """`pk_modes_into` as a ModesN value (the native checks' form; the subject bodies write the modes straight into
    the thread's workspace). Its third-order ops' slots are a local array (an Array of unpadded JetN is its words
    back to back, so the modes land in the result's own jets)."""
    var dst = _no_modes[K, T]()
    var pa: JetWords = dst.a.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]().bitcast[Float32]()
    var pl: JetWords = dst.l.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]().bitcast[Float32]()
    var slots = Array[Float32, JetSlots[K].WORDS](fill=Float32(0.0))
    var sp: JetWords = slots.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    dst.n = pk_modes_into[S, K, T](model, depot, pv, pa, pl, NlmeArena(sp, sp))
    # the slots were used through sp by the call: named here, after it (AGENTS.md part 6)
    _ = slots^
    return dst^


@no_inline
def _pk_modes_called[S: Bool, K: Int, T: Int, C: Int = PKC_ALL](model: Int, depot: Bool, pv: SIMD[DType.float32, 8],
                                             pa: JetWords, pl: JetWords, ew: JetWords, jw: JetWords) -> Int:
    """Third order: `pk_modes_into`'s one called instantiation per (S, K, T) (lane nlme-light-2): scalars and raw
    word pointers only (nlme/jet.mojo RULE beside `_jadd_called`)."""
    return _pk_modes_body[S, K, T, C](model, depot, pv, pa, pl, NlmeArena(ew, jw))


@always_inline
def _pk_modes_body[S: Bool, K: Int, T: Int, C: Int = PKC_ALL](model: Int, depot: Bool, pv: SIMD[DType.float32, 8], pa: JetWords,
                                           pl: JetWords, ar: NlmeArena) -> Int:
    """`pk_modes_into`'s one body. `C` (lane nlme-fable-1): PKC_ALL compiles every model's closed forms and the
    run-time `model` picks, as before; another class compiles that class's forms only (the caller launches the
    instantiation of `pk_model_class(model)`; a model outside it gets no modes, count 0)."""
    comptime if C == PKC_ALL or C == PKC_ONE:
        if model == MODEL_ONE_CMT or (model == MODEL_ONE_CMT_ORAL and not depot):
            var cl = jvar[K, T](pv[0], 0) if model == MODEL_ONE_CMT else jvar[K, T](pv[1], 1)
            var v = jvar[K, T](pv[1], 1) if model == MODEL_ONE_CMT else jvar[K, T](pv[2], 2)
            _mode_put[K, T](pa, 0, jrecip[S](v, ar))
            _mode_put[K, T](pl, 0, jdiv[S](cl, v, ar))
            return 1
        if model == MODEL_ONE_CMT_ORAL:
            var ka = jvar[K, T](pv[0], 0)
            var cl = jvar[K, T](pv[1], 1)
            var v = jvar[K, T](pv[2], 2)
            var k = jdiv[S](cl, v, ar)
            return _one_oral_modes[S](pa, pl, ka, k, v, ar)
    comptime if C == PKC_ALL or C == PKC_TWO:
        if model == MODEL_TWO_CMT or (model == MODEL_TWO_CMT_ORAL and not depot):
            var o = 0 if model == MODEL_TWO_CMT else 1
            var cl = jvar[K, T](pv[o], o)
            var v1 = jvar[K, T](pv[o + 1], o + 1)
            var q = jvar[K, T](pv[o + 2], o + 2)
            var v2 = jvar[K, T](pv[o + 3], o + 3)
            return _two_iv_modes[S](pa, pl, _two_cmt_rates[S](cl, v1, q, v2, ar), v1, ar)
        if model == MODEL_TWO_CMT_ORAL:
            var ka = jvar[K, T](pv[0], 0)
            var cl = jvar[K, T](pv[1], 1)
            var v1 = jvar[K, T](pv[2], 2)
            var q = jvar[K, T](pv[3], 3)
            var v2 = jvar[K, T](pv[4], 4)
            return _two_oral_modes[S](pa, pl, _two_cmt_rates[S](cl, v1, q, v2, ar), v1, ka, ar)
    # lane pmx-gaps-1: the three-compartment models, tested after the four above (an existing model's call reaches
    # none of this), and compiled only where the jet has their seven lanes
    comptime if K >= 7 and (C == PKC_ALL or C == PKC_THREE):
        if model == MODEL_THREE_CMT:
            return _three_cmt_modes[S, K, T](pa, pl, 0, False, pv, ar)
        if model == MODEL_THREE_CMT_ORAL:
            return _three_cmt_modes[S, K, T](pa, pl, 1, depot, pv, ar)
    # lane pmx-gaps-2: the rate-constant forms (codes 7-14), tested after every clearance form (an existing model's
    # call reaches none of this): the same closed forms from K, K12, K21 ... (and V = CL / K for codes 13, 14)
    comptime if C == PKC_ALL or C >= PKC_RATE1:
        return _rate_modes[S, K, T, C](model, depot, pv, pa, pl, ar)
    else:
        return 0


@always_inline
def _one_oral_modes[K: Int, T: Int, //, S: Bool](pa: JetWords, pl: JetWords, ka: JetN[K, T], k: JetN[K, T],
                                                 v: JetN[K, T], ar: NlmeArena) -> Int:
    """The one-compartment oral depot response: c = KA / (V (KA - k)) at rates k and KA (lane pmx-gaps-2: the
    clearance arm's lines, moved here unchanged so the rate forms share them)."""
    var c = jdiv[S](ka, jmul[S](v, jsub[S](ka, k, ar), ar), ar)
    _mode_put[K, T](pa, 0, c)
    _mode_put[K, T](pl, 0, k)
    _mode_put[K, T](pa, 1, jscale[S](c, Float32(-1.0), ar))
    _mode_put[K, T](pl, 1, ka)
    return 2


@always_inline
def _two_iv_modes[K: Int, T: Int, //, S: Bool](pa: JetWords, pl: JetWords, r: TwoRates[K, T], v1: JetN[K, T],
                                               ar: NlmeArena) -> Int:
    """The two-compartment central-dose response from its rates (lane pmx-gaps-2: moved here unchanged)."""
    var alpha = r.alpha
    var beta = r.beta
    var k21 = r.k21
    var den = jmul[S](v1, jsub[S](alpha, beta, ar), ar)
    _mode_put[K, T](pa, 0, jdiv[S](jsub[S](alpha, k21, ar), den, ar))
    _mode_put[K, T](pl, 0, alpha)
    _mode_put[K, T](pa, 1, jdiv[S](jsub[S](k21, beta, ar), den, ar))
    _mode_put[K, T](pl, 1, beta)
    return 2


@always_inline
def _two_oral_modes[K: Int, T: Int, //, S: Bool](pa: JetWords, pl: JetWords, r: TwoRates[K, T], v1: JetN[K, T],
                                                 ka: JetN[K, T], ar: NlmeArena) -> Int:
    """The two-compartment depot response from its rates (lane pmx-gaps-2: moved here unchanged)."""
    var alpha = r.alpha
    var beta = r.beta
    var k21 = r.k21
    var kv = jdiv[S](ka, v1, ar)
    # A_alpha = KA (k21 - alpha) / (V1 (KA - alpha) (beta - alpha))
    _mode_put[K, T](pa, 0, jdiv[S](jmul[S](kv, jsub[S](k21, alpha, ar), ar),
                                   jmul[S](jsub[S](ka, alpha, ar), jsub[S](beta, alpha, ar), ar), ar))
    _mode_put[K, T](pl, 0, alpha)
    # A_beta = KA (k21 - beta) / (V1 (KA - beta) (alpha - beta))
    _mode_put[K, T](pa, 1, jdiv[S](jmul[S](kv, jsub[S](k21, beta, ar), ar),
                                   jmul[S](jsub[S](ka, beta, ar), jsub[S](alpha, beta, ar), ar), ar))
    _mode_put[K, T](pl, 1, beta)
    # A_ka = KA (k21 - KA) / (V1 (alpha - KA) (beta - KA))
    _mode_put[K, T](pa, 2, jdiv[S](jmul[S](kv, jsub[S](k21, ka, ar), ar),
                                   jmul[S](jsub[S](alpha, ka, ar), jsub[S](beta, ka, ar), ar), ar))
    _mode_put[K, T](pl, 2, ka)
    return 3


def _rate_modes[S: Bool, K: Int, T: Int, C: Int = PKC_ALL](model: Int, depot: Bool, pv: SIMD[DType.float32, 8], pa: JetWords,
                                        pl: JetWords, ar: NlmeArena) -> Int:
    """Lane pmx-gaps-2: the rate-constant forms (nlme/layout.mojo codes 7-14). Not inlined into `pk_modes_into`, so
    the clearance forms' code is the same as before; reached only by the new codes. `C`: `_pk_modes_body`'s class."""
    comptime if C == PKC_ALL or C == PKC_RATE1:
        if model == MODEL_ONE_CMT_RATE or model == MODEL_ONE_CMT_KCL or (
                (model == MODEL_ONE_CMT_ORAL_RATE or model == MODEL_ONE_CMT_ORAL_KCL) and not depot):
            # the central response: A = 1 / V at rate K
            var o = 0 if (model == MODEL_ONE_CMT_RATE or model == MODEL_ONE_CMT_KCL) else 1
            var k = jvar[K, T](pv[o], o)
            var w = jvar[K, T](pv[o + 1], o + 1)
            if model == MODEL_ONE_CMT_RATE or model == MODEL_ONE_CMT_ORAL_RATE:
                _mode_put[K, T](pa, 0, jrecip[S](w, ar))         # w = V
            else:
                _mode_put[K, T](pa, 0, jdiv[S](k, w, ar))        # w = CL: 1 / V = K / CL
            _mode_put[K, T](pl, 0, k)
            return 1
        if model == MODEL_ONE_CMT_ORAL_RATE or model == MODEL_ONE_CMT_ORAL_KCL:
            var ka = jvar[K, T](pv[0], 0)
            var k = jvar[K, T](pv[1], 1)
            var w = jvar[K, T](pv[2], 2)
            var v = w if model == MODEL_ONE_CMT_ORAL_RATE else jdiv[S](w, k, ar)
            return _one_oral_modes[S](pa, pl, ka, k, v, ar)
    comptime if C == PKC_ALL or C == PKC_RATE2:
        if model == MODEL_TWO_CMT_RATE or (model == MODEL_TWO_CMT_ORAL_RATE and not depot):
            var o = 0 if model == MODEL_TWO_CMT_RATE else 1
            var k10 = jvar[K, T](pv[o], o)
            var v1 = jvar[K, T](pv[o + 1], o + 1)
            var k12 = jvar[K, T](pv[o + 2], o + 2)
            var k21 = jvar[K, T](pv[o + 3], o + 3)
            return _two_iv_modes[S](pa, pl, _two_cmt_rates_k[S](k10, k12, k21, ar), v1, ar)
        if model == MODEL_TWO_CMT_ORAL_RATE:
            var ka = jvar[K, T](pv[0], 0)
            var k10 = jvar[K, T](pv[1], 1)
            var v1 = jvar[K, T](pv[2], 2)
            var k12 = jvar[K, T](pv[3], 3)
            var k21 = jvar[K, T](pv[4], 4)
            return _two_oral_modes[S](pa, pl, _two_cmt_rates_k[S](k10, k12, k21, ar), v1, ka, ar)
    comptime if K >= 7 and (C == PKC_ALL or C == PKC_RATE3):
        if model == MODEL_THREE_CMT_RATE:
            return _three_cmt_modes_rate[S, K, T](pa, pl, 0, False, pv, ar)
        if model == MODEL_THREE_CMT_ORAL_RATE:
            return _three_cmt_modes_rate[S, K, T](pa, pl, 1, depot, pv, ar)
    return 0


# ---------------------------------------------------------------- dosing: the one engine (lane pkpd-unify-1)
# TOMBSTONE: nlme-1's own dosing code (`_mode_dose`, `pk_dose`: every earlier dose of the subject superposed in closed
# form at every observation, and nlme/subject.mojo `obs_jet`'s loop over the dose records since the last reset) deleted
# 2026-11-29 by lane pkpd-unify-1: the estimator runs the dosing-event engine of pkpd/engine.mojo (PK_METHOD_MODAL)
# with the modal state below. Recoverable at origin/lane/post090-integrate dd1866cf39 (nlme/pk.mojo,
# nlme/subject.mojo).


@always_inline
def _gain[K: Int, T: Int, //, S: Bool](lam: JetN[K, T], d: Float32, ar: NlmeArena) -> JetN[K, T]:
    """(1 - exp(-lambda d)) / lambda: what a unit rate puts into one mode over d."""
    var one = jconst[K, T](Float32(1.0))
    return jdiv[S](jsub[S](one, jexp[S](jscale[S](lam, -d, ar), ar), ar), lam, ar)


@always_inline
def _ss_coef[K: Int, T: Int, //, S: Bool](lam: JetN[K, T], ii: Float32, dur: Float32, bolus: Bool,
                                          ar: NlmeArena) -> JetN[K, T]:
    """One mode's steady-state factor just BEFORE a dose of a regimen repeated every ii (pkpd/linear3_bodies.mojo
    `pk3_ss_coef`, the same formula over jets): a bolus, exp(-l ii) / (1 - exp(-l ii)); an infusion lasting dur (any
    dur, also longer than ii, with m = ceil(dur / ii) - 1 earlier infusions still running, which the engine keeps as
    streams), sum_{k=1..m} gain(k ii) + exp(-l ((m + 1) ii - dur)) gain(dur) / (1 - exp(-l ii))."""
    var one = jconst[K, T](Float32(1.0))
    var eii = jexp[S](jscale[S](lam, -ii, ar), ar)
    var om = jsub[S](one, eii, ar)
    if bolus:
        return jdiv[S](eii, om, ar)
    var m = pk3_overlap(ii, dur)
    var s = jconst[K, T](Float32(0.0))
    for k in range(1, m + 1):  # driver-loop: over the earlier infusions still running (m from the data)
        s = jadd[S](s, _gain[S](lam, ml(Float32(k), ii), ar), ar)
    var tail = jexp[S](jscale[S](lam, -sb(ml(Float32(m + 1), ii), dur), ar), ar)
    tail = jdiv[S](jmul[S](tail, _gain[S](lam, dur, ar), ar), om, ar)
    return jadd[S](s, tail, ar)


struct PkModal[K: Int, T: Int, S: Bool, C: Int = PKC_ALL](PkModalState):
    """The state of one subject under a catalogue model, in modal form: the central concentration is the sum of the
    modal amounts m_i, each decaying at its own rate lambda_i (the modes of `pk_modes`). A bolus of F AMT into a
    compartment adds F AMT A_i to every mode the compartment reaches (A_i: that compartment's unit-bolus coefficients;
    an oral model's central modes are the first ones of its depot modes, the same rates in the same order); an
    infusion of rate R adds R A_i gain_i over an interval. This is the superposition of the closed forms, kept as a
    running state, so a row costs one exponential per live mode whatever the number of earlier doses. Every value is
    a jet over the structural parameters (`S`: with the Hessian; `T`: third order for Laplace) at width `K`, with
    NM mode slots (three at width MK, as before the width existed; four at MK3: lane pmx-gaps-1)."""

    comptime NM = ModesN[Self.K, Self.T].NM
    comptime W = JetN[Self.K, Self.T].WORDS
    # lane nlme-gpu-frame-1: the five mode arrays live in the thread's workspace (nlme/jet.mojo `NlmeArena`), array
    # `which`'s jet i at jw + jb + (which NM + i) W; JETS words in all
    comptime LAM = 0     # the modes' rates
    comptime ACEN = 1    # unit-bolus coefficients of the central compartment (zero past ncen)
    comptime ADEP = 2    # of an oral model's depot
    comptime AMT = 3     # the modal amounts
    comptime KEPT = 4    # the kept amounts (SS = 2)
    comptime JETS = 5 * Self.NM * Self.W
    var ar: NlmeArena
    var jb: Int      # the first word of this state's jets in the jet words
    var nall: Int    # the model's modes
    var ncen: Int    # the modes a central dose reaches
    var nlive: Int   # modes that may hold an amount (0 after a reset)
    var nkept: Int
    var oral: Bool   # last: no padding between fields (nlme/jet.mojo NO IMPLICIT PADDING note)

    def __init__(out self, model: Int, pv: SIMD[DType.float32, 8], ar: NlmeArena, jb: Int):
        """The modal state of `model` at parameter values `pv`, its jets at word `jb` of the workspace's jet words:
        every jet zero, then the modes written in place (`pk_modes_into`): the central compartment's coefficients and
        rates, and for an oral model the depot's coefficients and rates (the central rates are its first ones, the
        same rates in the same order, so the depot's overwrite them). An IV model's depot modes are not computed
        (nothing reads them: its CMT is admitted central)."""
        self.ar = ar
        self.jb = jb
        self.oral = model_is_oral(model)
        self.nall = 0
        self.ncen = 0
        self.nlive = 0
        self.nkept = 0
        var z = jconst[Self.K, Self.T](Float32(0.0))
        comptime for a in range(5):
            comptime for i in range(Self.NM):
                self._st(a, i, z)
        # ONE site for the catalogue (lane nlme-fable-1, 2026-11-30): the central modes, then for an oral model the
        # depot's, by the same call in a loop of one or two turns (the two calls it replaces, in their order: same
        # words). A Metal kernel holds a copy of the whole catalogue per call site (no call survives into a Metal
        # library), and so does every inlined order on the other columns; the catalogue is most of a dosing pass's
        # code (the width-MK3 Laplace trace kernel was 25.9 MB of library with the two sites).
        var turns = 2 if self.oral else 1
        for which in range(turns):  # driver-loop: over the central and the depot responses
            var dep = which == 1
            var n = pk_modes_into[Self.S, Self.K, Self.T, Self.C](model, dep, pv,
                                                          self._p(Self.ADEP if dep else Self.ACEN, 0),
                                                          self._p(Self.LAM, 0), ar)
            if not dep:
                self.ncen = n
            self.nall = n
        comptime for i in range(1, Self.NM):
            if self.ncen <= i:
                self._st(Self.ACEN, i, z)

    @always_inline
    def _p(self, which: Int, i: Int) -> JetWords:
        return self.ar.jw() + self.jb + (which * Self.NM + i) * Self.W

    @always_inline
    def _ld(self, which: Int, i: Int) -> JetN[Self.K, Self.T]:
        return jet_load_words[Self.K, Self.T](self._p(which, i))

    @always_inline
    def _st(self, which: Int, i: Int, j: JetN[Self.K, Self.T]):
        jet_store_words[Self.K, Self.T](j, self._p(which, i))

    @always_inline
    def conc(self) -> JetN[Self.K, Self.T]:
        """The central concentration now: the modal amounts summed in mode order."""
        if self.nlive == 0:
            return jconst[Self.K, Self.T](Float32(0.0))
        var f = self._ld(Self.AMT, 0)
        for i in range(1, self.nlive):
            f = jadd[Self.S](f, self._ld(Self.AMT, i), self.ar)
        return f

    def modal_bolus(mut self, c: Int, famt: Float32):
        var dep = self.oral and c == 0
        var k = self.nall if dep else self.ncen
        for i in range(k):
            var a = self._ld(Self.ADEP if dep else Self.ACEN, i)
            self._st(Self.AMT, i, jadd[Self.S](self._ld(Self.AMT, i), jscale[Self.S](a, famt, self.ar), self.ar))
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
        var ar = self.ar
        for i in range(k):
            var lam = self._ld(Self.LAM, i)
            var e = jexp[Self.S](jscale[Self.S](lam, -d, ar), ar)
            var mi = jmul[Self.S](self._ld(Self.AMT, i), e, ar)
            if infusing:
                var u = jscale[Self.S](self._ld(Self.ACEN, i), r_cen, ar)
                if r_dep != Float32(0.0):
                    u = jadd[Self.S](u, jscale[Self.S](self._ld(Self.ADEP, i), r_dep, ar), ar)
                var g = jdiv[Self.S](jsub[Self.S](one, e, ar), lam, ar)
                mi = jadd[Self.S](mi, jmul[Self.S](g, u, ar), ar)
            self._st(Self.AMT, i, mi)
        self.nlive = k

    def modal_reset(mut self):
        var z = jconst[Self.K, Self.T](Float32(0.0))
        comptime for i in range(Self.NM):
            self._st(Self.AMT, i, z)
        self.nlive = 0

    def modal_ss(mut self, c: Int, u: Float32, ii: Float32, dur: Float32, bolus: Bool):
        var dep = self.oral and c == 0
        var k = self.nall if dep else self.ncen
        var z = jconst[Self.K, Self.T](Float32(0.0))
        var ar = self.ar
        comptime for i in range(Self.NM):
            self._st(Self.AMT, i, z)
        for i in range(k):
            var a = self._ld(Self.ADEP if dep else Self.ACEN, i)
            self._st(Self.AMT, i, jmul[Self.S](jscale[Self.S](a, u, ar),
                                               _ss_coef[Self.S](self._ld(Self.LAM, i), ii, dur, bolus, ar), ar))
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
        var ar = self.ar
        comptime for i in range(Self.NM):
            var c = fj
            if lag:
                c = jmul[Self.S](fj, jexp[Self.S](jmul[Self.S](self._ld(Self.LAM, i), jsub[Self.S](aj, av, ar), ar),
                                                  ar), ar)
            if self.oral:
                self._st(Self.ADEP, i, jmul[Self.S](self._ld(Self.ADEP, i), c, ar))
            else:
                self._st(Self.ACEN, i, jmul[Self.S](self._ld(Self.ACEN, i), c, ar))

    def modal_save(mut self):
        comptime for i in range(Self.NM):
            self._st(Self.KEPT, i, self._ld(Self.AMT, i))
        self.nkept = self.nlive

    def modal_add_saved(mut self):
        for i in range(self.nkept):
            self._st(Self.AMT, i, jadd[Self.S](self._ld(Self.AMT, i), self._ld(Self.KEPT, i), self.ar))
        if self.nkept > self.nlive:
            self.nlive = self.nkept


#: Dosable compartments of a catalogue model at most (an oral model's depot and central).
comptime NLME_DOSE_N = 2
#: The engine's workspace of one subject for NLME_DOSE_N compartments: pkpd/engine.mojo `pk_engine_words(
#: PK_METHOD_MODAL, route, 2)` = 4 n + 2 PK_MMAX + PK_STREAMS_MAX * 3 * 2 + PK_PENDING_MAX * 8 (checked in
#: checks/native_tests/nlme_check.mojo).
comptime NLME_ENGINE_WORDS = 4 * NLME_DOSE_N + 2 * PK_MMAX + PK_STREAMS_MAX * 3 * 2 + PK_PENDING_MAX * 8


struct NlmeArenaLayout[K: Int]:
    """The words of one thread's workspace at width K (nlme/jet.mojo `NlmeArena`; lane nlme-gpu-frame-1), allocated
    once per fit by the backends: on NVIDIA and AMD the device one buffer of `threads x WORDS` words (the E engine words of every
    thread, thread t's at t E, then the J jet words of every thread, thread t's at cap E + t J), the host WORDS words per task; on Apple each
    device kernel holds its WORDS in its own frame (nlme/device_backend.mojo `NlmeLocalWords`; the third-order op
    slots go unused there, nlme/jet.mojo `_metal_op`).
      engine words (`ew`, contiguous): two dosing-engine regions of EDOSE words (the engine's workspace, then the
        dose modifiers: `SubjectDose` region r at r EDOSE), then the Laplace trace scratch (TRACE_WORDS at TRACE:
        nlme/subject.mojo `_laplace_trace`'s S a2, Q and Y);
      jet words (`jw`): the three third-order op slots (nlme/jet.mojo `JetSlots`), then the modal-state regions
        (`PkModal.JETS` words each, region r at SLOTS + r JETS): two at first and second order (diagnostics runs
        PRED and IPRED together), one at the third order of the Laplace trace (the final pass's is dead by then);
        then two Indiv slots (nlme/subject.mojo `Indiv`: dP/dz and d2P/deta dz, IND_WORDS each at IND + s
        IND_WORDS: diagnostics holds the individual parameters at eta = 0 and at eta-hat together)."""
    comptime NM = ModesN[Self.K, 1].NM
    comptime EDOSE = NLME_ENGINE_WORDS + 4 * NLME_DOSE_N
    comptime TRACE = 2 * Self.EDOSE
    comptime TRACE_WORDS = Self.K * MQ + 2 * Self.K * Self.K
    comptime E = Self.TRACE + Self.TRACE_WORDS
    comptime SLOTS = JetSlots[Self.K].WORDS
    comptime REG1 = 5 * Self.NM * JetN[Self.K, 1].WORDS
    comptime REGT = 5 * Self.NM * JetSlots[Self.K].W
    comptime IND = Self.SLOTS + (2 * Self.REG1 if 2 * Self.REG1 > Self.REGT else Self.REGT)
    comptime IND_WORDS = 2 * Self.K * (Self.K + MC + MQ)
    comptime J = Self.IND + 2 * Self.IND_WORDS
    comptime WORDS = Self.E + Self.J


struct SubjectDose[K: Int, T: Int, S: Bool, C: Int = PKC_ALL](Movable):
    """One subject's rows run through the dosing-event engine (pkpd/engine.mojo, PK_METHOD_MODAL) with the modal
    state of its catalogue model. `record(r)` takes row r in order: every event up to its time, the concentration
    there (before r's own action; read only when asked: an observation), then r's action. The rows were admitted
    once per fit (nlme/records.mojo), so the engine's row checks are compiled out (VALIDATE=False). Rows after the
    subject's last observation are not run (nothing reads them) unless `every_row`. The engine's workspace is this
    run's region of the thread's workspace (lane nlme-gpu-frame-1: `region` 0 or 1, `NlmeArenaLayout`): the streams
    and pending doses it reads are the ones it wrote, so nothing is cleared per run but the rates."""

    var st: PkModal[Self.K, Self.T, Self.S, Self.C]
    var e: PkEng
    var opt: PkOptions
    var r_stop: Int
    var status: Int
    var eo: Int      # the first of this run's engine words (NLME_ENGINE_WORDS, then the 4 NLME_DOSE_N dose
                     # modifiers) in the workspace's engine words `st.ar.ew()` (an offset: no pointer field)
    # the 4-byte words last, so no padding sits between fields (nlme/jet.mojo NO IMPLICIT PADDING note)
    var iv: Array[Int32, 1]
    var t_prev: Float32

    def __init__(out self, model: Int, pv: SIMD[DType.float32, 8], ar: NlmeArena, region: Int, rf: FPtr, ri: IPtr,
                 r0: Int, r1: Int, every_row: Bool):
        """Rows [r0, r1) of one subject of `model` at structural parameter values `pv` (the modes are computed into
        the workspace here: `PkModal`), run in workspace region `region` (0, or 1 at first / second order for a
        second run live at the same time)."""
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
        var jb = NlmeArenaLayout[Self.K].SLOTS + region * PkModal[Self.K, Self.T, Self.S].JETS
        self.st = PkModal[Self.K, Self.T, Self.S, Self.C](model, pv, ar, jb)
        var eo = region * NlmeArenaLayout[Self.K].EDOSE
        var ws = ar.ew() + eo
        var dm = ws + NLME_ENGINE_WORDS
        # the dose modifiers: F = 1, ALAG = 0 (the catalogue has neither); R and D are never read (RATE -1 and -2
        # are refused at admission)
        for c in range(4 * NLME_DOSE_N):
            dm[c] = Float32(0.0)
        for c in range(n):
            dm[c] = Float32(1.0)
            ws[rb + c] = Float32(0.0)
        self.eo = eo
        self.iv = Array[Int32, 1](fill=Int32(0))
        self.r_stop = stop
        self.status = PK_OK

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
            var dmp = self.st.ar.ew() + self.eo + NLME_ENGINE_WORDS
            dmp[n] = a_v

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
        # lane nlme-gpu-frame-1: the engine's words are this run's region of the thread's workspace (a typed pointer
        # from the backend's buffer, never an integer address); `iv` (one word) stays this value's own
        var wsp = self.st.ar.ew() + self.eo
        var dmp = wsp + NLME_ENGINE_WORDS
        var ivp = self.iv.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var d = pk_record_read[RF_STRIDE, RI_STRIDE](rf, ri, r)
        var s = pk_record_before[PK_METHOD_MODAL, PkModal[Self.K, Self.T, Self.S, Self.C], RF_STRIDE, RI_STRIDE, False](
            self.e, self.st, self.opt, wsp, ivp, wsp, 0, ivp, dmp, 0, rf, ri, self.r_stop, r, d, self.t_prev, wsp, 0,
            False)
        if s == PK_OK and want:
            f = self.st.conc()
        if s == PK_OK:
            s = pk_record_after[PK_METHOD_MODAL, PkModal[Self.K, Self.T, Self.S, Self.C], RF_STRIDE, RI_STRIDE](
                self.e, self.st, self.opt, wsp, ivp, wsp, 0, ivp, dmp, 0, rf, ri, d)
        self.status = s
        if s != PK_OK:
            f.v = nan32()
