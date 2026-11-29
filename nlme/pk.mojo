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
sum of exponential modes, C(t) = sum_m A_m exp(-lambda_m t) (`pk_modes`). Every
dose kind is a closed form over those modes (`pk_dose`): a bolus, a zero-order
infusion (RATE > 0, duration AMT / RATE), and the steady state of either
(SS = 1 or 2 with interval II; the infusion's duration must not exceed II).
Doses are superposed, which is exact for linear models (nlme/subject.mojo).
Bioavailability is 1 and there is no lag time. KA equal to an elimination
rate (a removable singularity of the oral forms) is not special-cased.

The two-compartment rates are alpha = (s + sqrt(s^2 - 4 k10 k21)) / 2 and
beta = k10 k21 / alpha (the product form, which has no cancellation), with
s = k10 + k12 + k21.
"""
from nlme.arith import sb, dv
from nlme.jet import JetN, jconst, jvar, jadd, jsub, jscale, jmul, jdiv, jexp, jsqrt, jrecip
from nlme.layout import (
    MODEL_ONE_CMT, MODEL_ONE_CMT_ORAL, MODEL_TWO_CMT, MODEL_TWO_CMT_ORAL,
)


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


@always_inline
def _mode_dose[T: Int, //, S: Bool](a: JetN[T], lam: JetN[T], amt: Float32, rate: Float32, tau: Float32,
                        ss: Bool, ii: Float32) -> JetN[T]:
    """One mode's contribution of one dose, `tau` after its start."""
    # e(x) = exp(-lambda x)
    if rate > Float32(0.0):
        var dur = dv(amt, rate)
        var ar = jscale[S](jdiv[S](a, lam), rate)          # R A / lambda
        var one = jconst[T](Float32(1.0))
        var cur: JetN[T]
        if tau <= dur:
            cur = jmul[S](ar, jsub[S](one, jexp[S](jscale[S](lam, -tau))))
        else:
            var after = jmul[S](jsub[S](one, jexp[S](jscale[S](lam, -dur))), jexp[S](jscale[S](lam, sb(dur, tau))))
            cur = jmul[S](ar, after)
        if not ss:
            return cur
        # the earlier infusions of the steady state, all finished:
        # R A / lambda (1 - e(T)) e(tau - T) e(II) / (1 - e(II))
        var eii = jexp[S](jscale[S](lam, -ii))
        var past = jmul[S](jsub[S](one, jexp[S](jscale[S](lam, -dur))), jexp[S](jscale[S](lam, sb(dur, tau))))
        past = jmul[S](past, jdiv[S](eii, jsub[S](one, eii)))
        return jadd[S](cur, jmul[S](ar, past))
    var b = jmul[S](jscale[S](a, amt), jexp[S](jscale[S](lam, -tau)))
    if not ss:
        return b
    var one = jconst[T](Float32(1.0))
    return jdiv[S](b, jsub[S](one, jexp[S](jscale[S](lam, -ii))))


@always_inline
def pk_dose[T: Int, //, S: Bool](m: ModesN[T], amt: Float32, rate: Float32, tau: Float32, ss: Bool,
                                    ii: Float32) -> JetN[T]:
    """The central concentration `tau` after one dose (its modes summed in
    mode order)."""
    var f = _mode_dose[S](m.a0, m.l0, amt, rate, tau, ss, ii)
    if m.n > 1:
        f = jadd[S](f, _mode_dose[S](m.a1, m.l1, amt, rate, tau, ss, ii))
    if m.n > 2:
        f = jadd[S](f, _mode_dose[S](m.a2, m.l2, amt, rate, tau, ss, ii))
    return f
