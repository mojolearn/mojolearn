# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""LSODA's coefficients and the call's options as the words, float32 or float64, that optimize/lsoda_body.mojo reads (lane w787; the
layout: optimize/words.mojo LT_* and LO_*), made as ODEPACK's DCFODE makes them. For order q the corrector's
polynomial l(x) = l_0 + l_1 x + .. + l_q x^q, l_1 = 1, comes from
    Adams  l'(x) = (x + 1)(x + 2) .. (x + q - 1) / (q - 1)!, l(-1) = 0
    BDF    l(x) = (x + 1)(x + 2) .. (x + q) / (q! (1 + 1/2 + .. + 1/q))
and each formula has three constants: what a correction is divided by to give the error of order q - 1, q and q + 1.
Host only, once per call. float64, its products pinned (x86-64 and Arm make the same words)."""
from checks.numerics import identical_mul64
from core.width_words import ugt
from optimize.hybrid_words import ResetsGiven
from optimize.vode_body import LO_VODE_NEWTON, LO_VODE_PAIRED
from optimize.words import LO_ADAMS_ORDER, LO_BDF_ORDER, LO_CRITICAL, LO_TIMES, LT_CM1, LT_CM2, LT_OPTIONS, LT_ROW, LT_SM1
from pkpd.width_steps import oint, oword

comptime ADAMS_ORDERS = 12
comptime BDF_ORDERS = 5


struct LsodaOptions(Movable):
    """The options a call of LSODA has beside solve_ivp's own (LO_*)."""

    var min_step: Float64
    var adams_order: Int
    var bdf_order: Int
    var lower: Int      # the Jacobian's band; -1: dense
    var upper: Int
    var most_steps: Int
    var first_time: Float64  # how far the first time to answer lies from t0; 0: the end
    var critical: List[Float64]  # tcrit, the caller's times
    var notes: Bool     # odeint's infodict is wanted
    var stop_row: Bool  # odeint: the row of the time an integration that stops went toward holds the state there
    var bdf: Bool       # VODE (lane w813): the family, Newton's iteration (else functional), a complex state's pairs
    var newton: Bool
    var paired: Bool
    var jac_args: List[Float64]  # an ode object's: the numbers of the Jacobian's own program (`own_jac_args`: not f's)
    var own_jac_args: Bool
    var control: List[Float64]  # an ode object's 'dopri5' or 'dop853': the RK_* numbers (pkpd/ode_bodies.mojo); empty: none
    var structure: Int  # solve_ivp's jac_sparsity: the host address of its (n, n) float32 numbers, 0: none (lane w1354)
    var resets: ResetsGiven  # solve_ivp's and forward_sensitivity's reset and event_times (lane S5)

    def __init__(out self):
        self.resets = ResetsGiven()
        self.control = List[Float64]()
        self.bdf = False
        self.newton = False
        self.paired = False
        self.jac_args = List[Float64]()
        self.own_jac_args = False
        self.min_step = 0.0
        self.adams_order = ADAMS_ORDERS
        self.bdf_order = BDF_ORDERS
        self.lower = -1
        self.upper = -1
        self.most_steps = 0
        self.first_time = 0.0
        self.critical = List[Float64]()
        self.notes = False
        self.stop_row = False
        self.structure = 0


def lsoda_words[W: DType = DType.float32](o: LsodaOptions, t0: Float64, tf: Float64) -> List[Scalar[W]]:
    """The coefficients, then the options of an integration from t0 to tf, in the integration's word W."""
    var w = List[Scalar[W]](length=LT_OPTIONS + LO_TIMES, fill=oword[W](0.0))
    _adams(w)
    _bdf(w)
    # the largest h L at which Adams's formulas of order 1 to 12 are stable (Petzold, 1983; DSTODA's sm1)
    var stable: List[Float64] = [0.5, 0.575, 0.55, 0.45, 0.35, 0.25, 0.2, 0.15, 0.1, 0.075, 0.05, 0.025]
    for q in range(1, ADAMS_ORDERS + 1):  # small-loop(the twelve orders)
        w[LT_SM1 + q - 1] = oword[W](stable[q - 1])
    var far = o.first_time if o.first_time > 0.0 else abs(tf - t0)
    var first = t0 + far if tf >= t0 else t0 - far
    w[LT_OPTIONS] = oword[W](o.min_step)
    w[LT_OPTIONS + 1] = oint[W](o.adams_order)
    w[LT_OPTIONS + 2] = oint[W](o.bdf_order)
    w[LT_OPTIONS + 3] = oint[W](o.lower)
    w[LT_OPTIONS + 4] = oint[W](o.upper)
    w[LT_OPTIONS + 5] = oint[W](o.most_steps)
    w[LT_OPTIONS + 6] = oword[W](max(abs(t0), abs(first)))
    w[LT_OPTIONS + 7] = oword[W](far)
    var kept = 0
    for k in range(len(o.critical)):  # admission: the caller's critical times
        var since = o.critical[k] - t0 if tf >= t0 else t0 - o.critical[k]
        if since > 0.0 and since < abs(tf - t0):  # (one outside the integration holds no step)
            w.append(oword[W](since))
            kept += 1
            var at = len(w) - 1  # in their order along the integration
            while at > LT_OPTIONS + LO_TIMES and ugt(w[at - 1], w[at]):  # admission: one insertion
                w.swap_elements(at - 1, at)
                at -= 1
    w[LT_OPTIONS + LO_CRITICAL] = oint[W](kept)
    return w^


def vode_option_words[W: DType = DType.float32](o: LsodaOptions, t0: Float64, tf: Float64) -> List[Scalar[W]]:
    """The same words for VODE (optimize/vode_body.mojo, lane w813), which makes its own coefficients: the options it shares
    where LSODA has them, the other family's order 0, and its own two."""
    var w = lsoda_words[W](o, t0, tf)
    w[LT_OPTIONS + (LO_ADAMS_ORDER if o.bdf else LO_BDF_ORDER)] = oint[W](0)
    w[LT_OPTIONS + LO_VODE_NEWTON] = oint[W](1 if o.newton else 0)
    w[LT_OPTIONS + LO_VODE_PAIRED] = oint[W](1 if o.paired else 0)
    return w^


def _adams[W: DType, //](mut w: List[Scalar[W]]):
    var p = List[Float64](length=ADAMS_ORDERS, fill=0.0)  # (x + 1) .. (x + q - 1), the power j at p[j]
    p[0] = 1.0
    var inverse = 1.0  # 1 / q!
    w[0] = oint[W](1)
    w[1] = oint[W](1)
    w[13] = oint[W](0)
    w[14] = oint[W](2)
    w[LT_CM1] = oint[W](2)
    w[LT_ROW + 13] = oint[W](1)
    for q in range(2, ADAMS_ORDERS + 1):  # small-loop(the orders)
        var before = inverse
        inverse = inverse / Float64(q)
        for j in range(q - 1, 0, -1):  # small-loop(the powers)
            p[j] = p[j - 1] + identical_mul64(Float64(q - 1), p[j])
        p[0] = identical_mul64(Float64(q - 1), p[0])
        var whole = p[0]       # the integral of the product over [-1, 0], and of x times it
        var moment = p[0] / 2.0
        var sign = 1.0
        for j in range(1, q):  # small-loop(the powers)
            sign = -sign
            whole += identical_mul64(sign, p[j]) / Float64(j + 1)
            moment += identical_mul64(sign, p[j]) / Float64(j + 2)
        var row = (q - 1) * LT_ROW
        w[row] = oword[W](identical_mul64(whole, before))
        w[row + 1] = oint[W](1)
        var last = 1.0
        for j in range(1, q):  # small-loop(the powers)
            last = identical_mul64(before, p[j]) / Float64(j + 1)
            w[row + j + 1] = oword[W](last)
        var constant = 1.0 / identical_mul64(inverse, moment)
        w[row + 14] = oword[W](constant)
        w[LT_CM1 + q - 1] = oword[W](identical_mul64(constant, last))
        if q < ADAMS_ORDERS:
            w[row + LT_ROW + 13] = oword[W](identical_mul64(constant, inverse) / Float64(q + 1))
        w[row - LT_ROW + 15] = oword[W](constant)


def _bdf[W: DType, //](mut w: List[Scalar[W]]):
    var p = List[Float64](length=BDF_ORDERS + 1, fill=0.0)  # (x + 1) .. (x + q)
    p[0] = 1.0
    var inverse = 1.0  # 1 / (q - 1)!
    for q in range(1, BDF_ORDERS + 1):  # small-loop(the orders)
        for j in range(q, 0, -1):  # small-loop(the powers)
            p[j] = p[j - 1] + identical_mul64(Float64(q), p[j])
        p[0] = identical_mul64(Float64(q), p[0])
        var row = (ADAMS_ORDERS + q - 1) * LT_ROW
        for j in range(q + 1):  # small-loop(the powers)
            w[row + j] = oword[W](p[j] / p[1])
        var first = p[0] / p[1]
        w[row + 13] = oword[W](inverse)
        w[row + 14] = oword[W](Float64(q + 1) / first)
        w[row + 15] = oword[W](Float64(q + 2) / first)
        w[LT_CM2 + q - 1] = oword[W](identical_mul64(Float64(q + 1) / first, p[q] / p[1]))
        inverse = inverse / Float64(q)
