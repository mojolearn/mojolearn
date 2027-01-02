# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""VODE (lane w813, 2026-12-24): the variable-coefficient Adams and BDF integrator of Brown, Byrne and Hindmarsh (SIAM J.
Sci. Stat. Comput. 10, 1989), which scipy.integrate.ode runs as 'vode' and, of a complex state, 'zvode': written from the
published algorithm (DVODE's DVHIN, DVSTEP, DVSET, DVJUST, DVNLSD, DVJAC). It is not LSODA (optimize/
lsoda_body.mojo): that one's formulas have the fixed leading coefficients of a constant step.

THE WORD W (lane S10c, 2027-01-01): float32, or a float64 as its 64 bits (pkpd/width_steps.mojo). The counts among the VO_* words are
numbers of W (`oint`, `ocount`), the steps' an int's bits (`stepper_int`, `word_int`).

THE FORMULAS. The history is Nordsieck's, z[j] = h^j y^(j) / j!, over the q points t_n - xi_i h, xi_i = (h + tau_1 + ..
+ tau_(i-1)) / h, tau the last steps' sizes. A step predicts z by Pascal's triangle, z[j] = sum_(k>=j) C(k, j) z[k], and
corrects it, z[j] += l_j e, with e = y_n - y_n(0), l_0 = 1 and the coefficients made anew from h and tau at every step
(`_coefficients`, DVSET):
  BDF    l(x) = (1 + x / xi*) prod_(i=1..q-1) (1 + x / xi_i), 1 / xi* = -lambda - alpha_0 with alpha_0 = -sum_(j=1..q) 1 / j
         and lambda = sum_(i=1..q-1) 1 / xi_i, so that l_1 = -alpha_0: the FIXED LEADING COEFFICIENT on a variable step
  Adams  l'(x) proportional to prod_(i=1..q-1) (1 + x / xi_i), l(-1) = 0, l(0) = 1: the variable-coefficient formula
THE ERROR OF ORDER k IS a vector over a constant: e / tq_2 (order q), z[q] / tq_1 (q - 1), (e - c e') / tq_3 (q + 1), e' the
correction of the step before, c = (tq_5 / tq_5') (h / tau_2)^(q + 1), which makes the difference h^(q+2) y^(q+2) to its
leading term. With A = 1 - alpha^ + alpha_0, alpha^ = -sum_(i=1..q) 1 / xi_i:
  BDF    tq_2 = |alpha_0 (1 + q A) / A|, tq_5 = |(1 + q A) (1 / xi*) / (l_q / xi_q)|; tq_1 and tq_3 are tq_2's statement at
         q - 1 and q + 1, over z[q] and over the difference
  Adams  with p = prod_(i=1..q-1) (1 + x / xi_i), M_0 = int_(-1)^0 p dx and M_1 = -int_(-1)^0 x p dx: tq_2 = xi_q M_0 / M_1,
         tq_5 = xi_q / l_q, tq_3 = (q + 1) M_0 / M_1(p (1 + x / xi_q)), tq_1 = p_(q-2) / (q M_1) of the p of q - 1
On a constant step they are the classical ones, which checks/native_tests/vode_check.mojo derives: 1 / tq_3 is BDF2's 2 / 9
at q = 1 and BDF3's 3 / 22 at q = 2, Adams's 1 / 12 and 1 / 24.
THE CORRECTOR solves e = (1 / l_1) (h f(t, y(0) + e) - z[1]) by functional iteration (miter 0), or by Newton's with
P = I - (h / l_1) J, its step scaled by 2 / (1 + rc) for BDF, rc = (h / l_1) now over the one P was made with. It has
converged when d min(1, rate) <= 0.1 tq_2, d the norm of the last change and rate = max(0.3 rate, d / the d before).
ERROR TEST: |e| <= tq_2 in the weighted root-mean-square norm, the weights 1 / (rtol |y| + atol) at the step's start.
ORDER AND STEP: order k's next step would be eta h, eta = 1 / ((b |error of k|)^(1 / (k + 1)) + 1e-6). q + 1 steps after a
change of order, and every second step from then on, the orders q - 1, q and q + 1 are compared and the largest eta wins, q
at a tie; at the other steps the order stays.
A CHANGE OF ORDER adjusts the history for the variable step (`_adjust`, DVJUST, which states its polynomials).

THE CONTROLLER'S CONSTANTS follow from no formula: they are this library's choice, taken to be the values DVODE's authors
publish (its names in brackets). b = 6, 6 and 10 for q - 1, q and q + 1 (BIAS1 to BIAS3); a step is lengthened only for an
eta of 1.5 or more (THRESH), to at most 10 times (ETAMX2, ETAMX3), 1e4 times after the first (ETAMX1), and not at all right
after a failure; a failed error test shortens to eta within [0.1, 0.2 from the second failure on] (ETAMIN, ETAMXF), the
third and later ones lower the order and take a tenth, or begin again from f at order 1 (KFC), the seventh gives up (KFH);
a corrector that fails with a new P takes a quarter (ETACF), ten times at most (MXNCF); it has three iterations (MAXCOR) and
stops at a change over twice the last (RDIV). P is made anew when |rc - 1| > 0.3 (CCMAX), after 20 steps (MSBP) and after a
failure; J after 50 steps (MSBJ), after a failure with |rc - 1| < 0.2 (CCMXJ) or with a new P, and while no step has been
accepted.

THE WORDS (o.rr ..): VO_*, then tau (13), l (13), tq (5) and 14 of scratch. A PAIRED state (zvode: re, im in turn) has the
complex components' moduli in its weights and their number in the norm.

WHAT FLOAT32 CAN MEET. y_n(0) is a sum of q + 1 rounded words, so the correction and every error estimate carry about
(q + 1) 6e-8 |y| of rounding: 3 per cent of rtol = 100 eps = 1.2e-5 at order 5, 7 at order 12. That is the smallest rtol the
callers pass (a smaller one is raised to it): below it the controller would answer rounding by shorter steps. rtol bounds
one step's error, not the sum of them: after N steps of an undamped solution up to N rtol |y| remain. A component that
passes through 0 is known to atol plus the rounding of the terms that cancelled in it. In float64 the same holds with its spacing.

WHERE IT DIFFERS from DVODE: the time is the time since the start; what makes no progress in t is a failure; P is
applied by its inverse (core/lu_inverse.mojo); a lower Adams order is given the polynomial `_adjust` derives, where DVJUST's
loop reads coefficients it has just overwritten (orders 4 and above). No allocation, no module state."""
from core.lu_inverse import lu_inverse
from core.width_words import uabs, ueq, ugt, uisnan, ule, ult, uneg
from optimize.stepper_field import stepper_int
from optimize.words import (
    LO_ADAMS_ORDER, LO_BDF_ORDER, LO_FIRST_TIME, LO_LBAND, LO_MIN_STEP, LO_SCALE, LO_UBAND, LSODA_NO_SCALE, LT_OPTIONS,
    VODE_CONVERGENCE, VODE_ERROR_TEST,
)
from pkpd.bodies import IPtr
from pkpd.implicit_coefficients import ode_eps
from pkpd.ode_bodies import OdeField, OdeState, PK_ODE_NONFINITE, PK_ODE_OK, PK_ODE_TOO_SMALL, _rhs
from pkpd.width_steps import WPtr, oa, ocount, ofinite, ofma, oint, om, omax, omin, onum, opow, oq, os, osqrt
from usermodel.arith import word_int

comptime VODE_ROWS = 13  # the history's rows: orders up to 12

comptime VO_H = 0        # the step the history is scaled with (h is this until eta is applied)
comptime VO_ETA = 1      # the factor and
comptime VO_NEWQ = 2     # the order the next step begins with (VO_NEWH 1)
comptime VO_NEWH = 3
comptime VO_ETAMAX = 4
comptime VO_RC = 5       # h / l_1 now over the one P was made with
comptime VO_PRL1 = 6     # 1 / l_1 of the last step
comptime VO_CRATE = 7
comptime VO_CONP = 8     # tq_5 of the step whose e is kept in the history's last row
comptime VO_NQ = 9
comptime VO_WAIT = 10    # steps until the orders are compared
comptime VO_HU = 11
comptime VO_IPUP = 12    # 1: P is made anew
comptime VO_NST = 13     # the steps, and those at the last P and at the last J (an int's bits each)
comptime VO_NSLP = 14
comptime VO_NSLJ = 15
comptime VO_BEGUN = 16   # 0: J was never evaluated
comptime _TAU = 17
comptime _EL = _TAU + 13
comptime _TQ = _EL + 13
comptime _EM = _TQ + 5
comptime VODE_LEN = _EM + 14

comptime _BIAS = 6
comptime _BIAS_UP = 10
comptime _MOST_FAILURES = 10

# the options that are VODE's own, in the places of LSODA's that it does not read (optimize/lsoda_table.mojo)
comptime LO_VODE_NEWTON = 5   # LO_MOST_STEPS: 1 Newton's iteration, 0 functional
comptime LO_VODE_PAIRED = 8   # LO_CRITICAL: 1 a complex state


@always_inline
def vode_words(n: Int) -> Int:
    """y, f, the iterate, e, the weights, two scratch vectors, the history, J, P's inverse, its LU copy, the words."""
    return (7 + VODE_ROWS) * n + 3 * n * n + VODE_LEN


@always_inline
def _norm[W: DType, //](ws: WPtr[W], v: Int, w: Int, n: Int, paired: Bool) -> Scalar[W]:
    """The weighted root-mean-square norm; a NaN when a component is one."""
    var acc = oint[W](0)
    for i in range(n):
        var x = om(ws[unsafe_offset=v + i], ws[unsafe_offset=w + i])
        acc = ofma(x, x, acc)
    return osqrt(oq(acc, oint[W](n // 2 if paired else n)))


@always_inline
def _weights[W: DType, //](ws: WPtr[W], y: Int, dst: Int, n: Int, prm: WPtr[W], pb: Int, paired: Bool) -> Bool:
    """1 / (rtol |y| + atol); False when one has no scale."""
    for i in range(n):
        var size = uabs(ws[unsafe_offset=y + i])
        if paired:
            var other = ws[unsafe_offset=y + (i + 1 if i % 2 == 0 else i - 1)]
            size = osqrt(ofma(size, size, om(other, other)))
        var scale = ofma(prm[unsafe_offset=pb + i], size, prm[unsafe_offset=pb + n + i])
        if not ugt(scale, oint[W](0)):
            return False
        ws[unsafe_offset=dst + i] = oq(oint[W](1), scale)
    return True


@always_inline
def _eta[W: DType, //](bias: Int, d: Scalar[W], k: Int) -> Scalar[W]:
    """1 / ((bias d)^(1 / k) + 1e-6)."""
    var x = om(oint[W](bias), d)
    var root = oint[W](0)
    if ugt(x, root):
        root = opow(x, oq(oint[W](1), oint[W](k)))
    return oq(oint[W](1), oa(root, onum[W, 1e-6]()))


def _coefficients[W: DType, //](ws: WPtr[W], at: Int, bdf: Bool, q: Int, h: Scalar[W], wait: Int):
    """DVSET: l_0 .. l_q, and tq_1 .. tq_5 of the order q at the step h; tq_1 and tq_3 only when the orders are compared
    next (wait 1)."""
    var el = ws.unsafe_offset(at + _EL)
    var tau = ws.unsafe_offset(at + _TAU)
    var tq = ws.unsafe_offset(at + _TQ)
    var em = ws.unsafe_offset(at + _EM)
    var one = oint[W](1)
    var zero = oint[W](0)
    el[unsafe_offset=0] = one
    el[unsafe_offset=1] = one
    var up = oint[W](q + 1)
    if bdf:
        for i in range(2, q + 1):
            el[unsafe_offset=i] = zero
        var alpha = oint[W](-1)
        var alpha_hat = oint[W](-1)
        var sum = h
        var rxi = one
        var rxis = one
        if q > 1:
            for j in range(1, q - 1):
                sum = oa(sum, tau[unsafe_offset=j - 1])
                rxi = oq(h, sum)
                alpha = os(alpha, oq(one, oint[W](j + 1)))
                for i in range(j + 1, 0, -1):
                    el[unsafe_offset=i] = ofma(el[unsafe_offset=i - 1], rxi, el[unsafe_offset=i])
            alpha = os(alpha, oq(one, oint[W](q)))
            rxis = os(uneg(el[unsafe_offset=1]), alpha)
            sum = oa(sum, tau[unsafe_offset=q - 2])
            rxi = oq(h, sum)
            alpha_hat = os(uneg(el[unsafe_offset=1]), rxi)
            for i in range(q, 0, -1):
                el[unsafe_offset=i] = ofma(el[unsafe_offset=i - 1], rxis, el[unsafe_offset=i])
        var t1 = oa(os(one, alpha_hat), alpha)
        var t2 = ofma(oint[W](q), t1, one)
        tq[unsafe_offset=1] = uabs(oq(om(alpha, t2), t1))
        tq[unsafe_offset=4] = uabs(oq(om(t2, rxis), om(el[unsafe_offset=q], rxi)))
        if wait == 1:
            if q > 1:
                var t3 = oa(alpha, oq(one, oint[W](q)))
                var t4 = oa(alpha_hat, rxi)
                tq[unsafe_offset=0] = uabs(oq(om(oq(t3, oa(os(one, t4), t3)), el[unsafe_offset=q]), rxis))
            sum = oa(sum, tau[unsafe_offset=q - 1])
            rxi = oq(h, sum)
            var t5 = os(alpha, oq(one, up))
            var t6 = os(alpha_hat, rxi)
            var share = oq(t2, oa(os(one, t6), t5))
            tq[unsafe_offset=2] = uabs(om(om(om(share, rxi), oint[W](q + 2)), t5))
    elif q == 1:
        tq[unsafe_offset=0] = one
        tq[unsafe_offset=1] = oint[W](2)
        tq[unsafe_offset=2] = oint[W](12)
        tq[unsafe_offset=4] = one
    else:
        var sum = h
        em[unsafe_offset=0] = one
        for i in range(1, q + 1):
            em[unsafe_offset=i] = zero
        for j in range(1, q):
            if j == q - 1 and wait == 1:
                var s = one
                var part = zero
                for i in range(1, q):
                    part = oa(part, oq(om(s, em[unsafe_offset=i - 1]), oint[W](i + 1)))
                    s = uneg(s)
                tq[unsafe_offset=0] = oq(em[unsafe_offset=q - 2], om(oint[W](q), part))
            var rxi = oq(h, sum)
            for i in range(j, 0, -1):
                em[unsafe_offset=i] = ofma(em[unsafe_offset=i - 1], rxi, em[unsafe_offset=i])
            sum = oa(sum, tau[unsafe_offset=j - 1])
        # the integrals from -1 to 0 of the product, and of x times it
        var s = one
        var whole = zero
        var moment = zero
        for i in range(1, q + 1):
            whole = oa(whole, oq(om(s, em[unsafe_offset=i - 1]), oint[W](i)))
            moment = oa(moment, oq(om(s, em[unsafe_offset=i - 1]), oint[W](i + 1)))
            s = uneg(s)
        for i in range(1, q + 1):
            el[unsafe_offset=i] = oq(oq(em[unsafe_offset=i - 1], oint[W](i)), whole)
        var xi = oq(sum, h)
        tq[unsafe_offset=1] = oq(om(xi, whole), moment)
        tq[unsafe_offset=4] = oq(xi, el[unsafe_offset=q])
        if wait == 1:
            var rxi = oq(one, xi)
            for i in range(q, 0, -1):
                em[unsafe_offset=i] = ofma(em[unsafe_offset=i - 1], rxi, em[unsafe_offset=i])
            s = one
            moment = zero
            for i in range(1, q + 2):
                moment = oa(moment, oq(om(s, em[unsafe_offset=i - 1]), oint[W](i + 1)))
                s = uneg(s)
            tq[unsafe_offset=2] = oq(om(up, whole), moment)
    tq[unsafe_offset=3] = om(onum[W, 0.1](), tq[unsafe_offset=1])


def _adjust[W: DType, //](ws: WPtr[W], o: OdeState[W], bdf: Bool, q: Int, h: Scalar[W], more: Bool, most: Int):
    """DVJUST: the history of order q made that of order q + 1 (`more`) or q - 1. h: the step it is scaled with. xi_i = (tau_1
    + .. + tau_i) / h. The history is a polynomial pi(x) = sum_j z[j] x^j of degree q, and z[q] D(x) is taken from
    it, D of degree q, monic and 0 where the lower order interpolates too:
      BDF    D = x^2 prod_(i=1..q-2) (x + xi_i): the values at t_n and the q - 2 points behind it, and the slope at t_n
      Adams  D' = q x prod_(i=1..q-2) (x + xi_i), D(0) = 0: the value at t_n and the slopes at the same points
    One order more: Adams's new z[q+1] is 0; BDF adds z[q+1] D, D that of the order q + 1, with z[q+1] = T e, e the last
    correction (kept in the history's last row) and T = (-alpha_0 - sum_(i=1..q) 1 / xi_i) / prod_(i=1..q) xi_i: 0 on a
    constant step, where a BDF's own history passes through the next point behind too."""
    if q == 2 and not more:
        return
    var n = o.n
    var el = ws.unsafe_offset(o.rr + _EL)
    var tau = ws.unsafe_offset(o.rr + _TAU)
    var top = o.dd + (q + 1) * n
    var one = oint[W](1)
    if not bdf and more:
        for i in range(n):
            ws[unsafe_offset=top + i] = oint[W](0)
        return
    for i in range(VODE_ROWS):
        el[unsafe_offset=i] = oint[W](0)
    if more:
        el[unsafe_offset=2] = one
        var alpha0 = oint[W](-1)
        var alpha1 = one
        var prod = one
        var before = one
        var sum = h
        for j in range(1, q):
            sum = oa(sum, tau[unsafe_offset=j])
            var xi = oq(sum, h)
            prod = om(prod, xi)
            alpha0 = os(alpha0, oq(one, oint[W](j + 1)))
            alpha1 = oa(alpha1, oq(one, xi))
            for i in range(j + 2, 1, -1):
                el[unsafe_offset=i] = ofma(el[unsafe_offset=i], before, el[unsafe_offset=i - 1])
            before = xi
        var share = oq(os(uneg(alpha0), alpha1), prod)
        for i in range(n):
            ws[unsafe_offset=top + i] = om(share, ws[unsafe_offset=o.dd + most * n + i])
        for j in range(2, q + 1):
            for i in range(n):
                ws[unsafe_offset=o.dd + j * n + i] = ofma(el[unsafe_offset=j], ws[unsafe_offset=top + i], ws[unsafe_offset=o.dd + j * n + i])
        return
    var low = 2 if bdf else 1
    el[unsafe_offset=low] = one
    var sum = oint[W](0)
    for j in range(1, q - 1):
        sum = oa(sum, tau[unsafe_offset=j - 1])
        var xi = oq(sum, h)
        for i in range(j + low, low - 1, -1):
            el[unsafe_offset=i] = ofma(el[unsafe_offset=i], xi, el[unsafe_offset=i - 1])
    if not bdf:
        for j in range(q - 1, 1, -1):  # D from D', term by term, from the highest: each reads a word not yet replaced
            el[unsafe_offset=j] = oq(om(oint[W](q), el[unsafe_offset=j - 1]), oint[W](j))
    for j in range(2, q):
        for i in range(n):
            ws[unsafe_offset=o.dd + j * n + i] = ofma(uneg(el[unsafe_offset=j]), ws[unsafe_offset=o.dd + q * n + i], ws[unsafe_offset=o.dd + j * n + i])


def _rescale[W: DType, //](ws: WPtr[W], o: OdeState[W], q: Int, eta: Scalar[W], mut h: Scalar[W], mut rc: Scalar[W]):
    var r = oint[W](1)
    for j in range(1, q + 1):
        r = om(r, eta)
        for i in range(o.n):
            ws[unsafe_offset=o.dd + j * o.n + i] = om(ws[unsafe_offset=o.dd + j * o.n + i], r)
    h = om(h, eta)
    rc = om(rc, eta)


@always_inline
def _pascal[W: DType, //](ws: WPtr[W], o: OdeState[W], q: Int, back: Bool):
    """The history one step on, or back."""
    for first in range(q - 1, -1, -1):
        for j in range(first, q):
            for i in range(o.n):
                var above = ws[unsafe_offset=o.dd + (j + 1) * o.n + i]
                ws[unsafe_offset=o.dd + j * o.n + i] = oa(ws[unsafe_offset=o.dd + j * o.n + i], uneg(above) if back else above)


def _matrix[F: OdeField, W: DType](mut o: OdeState[W], ws: WPtr[W], piv: IPtr, prm: WPtr[W], pb: Int, spec: IPtr, r_at: Int, t: Scalar[W],
                                   hrl1: Scalar[W], anew: Bool) -> Bool:
    """P's inverse, of J at (t, ws[o.yn ..]) (`anew`) or the one kept."""
    var n = o.n
    var options = pb + 2 * n + LT_OPTIONS
    if anew:
        F.jac_in[W](prm, pb, spec, n, ws, o.yn, r_at, o.jm, t)
        if not o.jac_const:
            o.njev += 1
        var lower = ocount[W](prm[unsafe_offset=options + LO_LBAND])
        var upper = ocount[W](prm[unsafe_offset=options + LO_UBAND])
        if lower >= 0:  # J is taken as 0 outside its band
            for j in range(n):
                for i in range(n):
                    if i - j > lower or j - i > upper:
                        ws[unsafe_offset=o.jm + i + j * n] = oint[W](0)
    for j in range(n):
        for i in range(n):
            var v = uneg(om(hrl1, ws[unsafe_offset=o.jm + i + j * n]))
            ws[unsafe_offset=o.luw + i + j * n] = oa(oint[W](1), v) if i == j else v
    o.nlu += 1
    return lu_inverse(ws, o.luw, ws, o.mi, n, piv, o.piv) == Int32(0)


def vode_start[F: OdeField, W: DType = DType.float32](mut o: OdeState[W], ws: WPtr[W], prm: WPtr[W], pb: Int, spec: IPtr, r_at: Int):
    """DVODE's first call at local time 0: f, the weights and the first step (DVHIN: h with h^2 |y''| / 2 = 1, y'' by a
    difference of f, at most four times)."""
    var n = o.n
    var options = pb + 2 * n + LT_OPTIONS
    var zero = oint[W](0)
    var two = oint[W](2)
    var paired = not ueq(prm[unsafe_offset=options + LO_VODE_PAIRED], zero)
    o.t0 = zero
    o.t = zero
    o.t_old = zero
    o.h_prev = zero
    _rhs[F, W](o, ws, prm, pb, spec, o.y, r_at, o.f, zero)
    for k in range(VODE_LEN):
        ws[unsafe_offset=o.rr + k] = zero
    for i in range(2 * n, VODE_ROWS * n):
        ws[unsafe_offset=o.dd + i] = zero
    var h = o.first_step
    var scaled = _weights(ws, o.y, o.sc, n, prm, pb, paired)  # (the first step refuses a component without a scale)
    if not ugt(h, zero) and scaled:
        var far = prm[unsafe_offset=options + LO_FIRST_TIME]
        var least = om(om(oint[W](100), ode_eps[W]()), prm[unsafe_offset=options + LO_SCALE])
        var most = om(onum[W, 0.1](), far)
        for i in range(n):
            var room = ofma(onum[W, 0.1](), uabs(ws[unsafe_offset=o.y + i]), prm[unsafe_offset=pb + n + i])
            var slope = uabs(ws[unsafe_offset=o.f + i])
            if ugt(om(slope, most), room):
                most = oq(room, slope)
        var guess = osqrt(om(least, most))
        if ult(most, least):
            h = guess
        else:
            var found = guess
            for turn in range(1, 5):  # at most four turns
                for i in range(n):
                    ws[unsafe_offset=o.yn + i] = ofma(guess, ws[unsafe_offset=o.f + i], ws[unsafe_offset=o.y + i])
                _rhs[F, W](o, ws, prm, pb, spec, o.yn, r_at, o.t1, guess)
                for i in range(n):
                    ws[unsafe_offset=o.t1 + i] = oq(os(ws[unsafe_offset=o.t1 + i], ws[unsafe_offset=o.f + i]), guess)
                var bend = _norm(ws, o.t1, o.sc, n, paired)
                found = osqrt(oq(two, bend)) if ugt(om(om(bend, most), most), two) else osqrt(
                    om(guess, most))
                if turn >= 4:
                    break
                var ratio = oq(found, guess)
                if ugt(ratio, onum[W, 0.5]()) and ult(ratio, two):
                    break
                if turn >= 2 and ugt(found, om(two, guess)):
                    found = guess
                    break
                guess = found
            h = omin(omax(om(onum[W, 0.5](), found), least), most)
    h = omin(h, o.max_step)
    for i in range(n):
        ws[unsafe_offset=o.dd + i] = ws[unsafe_offset=o.y + i]
        ws[unsafe_offset=o.dd + n + i] = om(h, ws[unsafe_offset=o.f + i])
    ws[unsafe_offset=o.rr + VO_H] = h
    ws[unsafe_offset=o.rr + VO_ETA] = oint[W](1)
    ws[unsafe_offset=o.rr + VO_ETAMAX] = oint[W](10000)
    ws[unsafe_offset=o.rr + VO_PRL1] = oint[W](1)
    ws[unsafe_offset=o.rr + VO_CRATE] = oint[W](1)
    ws[unsafe_offset=o.rr + VO_NQ] = oint[W](1)
    ws[unsafe_offset=o.rr + VO_NEWQ] = oint[W](1)
    ws[unsafe_offset=o.rr + VO_WAIT] = oint[W](2)
    ws[unsafe_offset=o.rr + VO_IPUP] = oint[W](1)
    ws[unsafe_offset=o.rr + _TAU] = h


def vode_step[F: OdeField, W: DType = DType.float32](mut o: OdeState[W], ws: WPtr[W], piv: IPtr, prm: WPtr[W], pb: Int, spec: IPtr,
                                                     r_at: Int) -> Int:
    """DVSTEP: one accepted step from o.t, wherever it ends (the caller interpolates)."""
    var n = o.n
    var at = o.rr
    var one = oint[W](1)
    var zero = oint[W](0)
    var options = pb + 2 * n + LT_OPTIONS
    var paired = not ueq(prm[unsafe_offset=options + LO_VODE_PAIRED], zero)
    var newton = not ueq(prm[unsafe_offset=options + LO_VODE_NEWTON], zero)
    var bdf = ueq(prm[unsafe_offset=options + LO_ADAMS_ORDER], zero)
    var most = ocount[W](prm[unsafe_offset=options + (LO_BDF_ORDER if bdf else LO_ADAMS_ORDER)])
    var least = prm[unsafe_offset=options + LO_MIN_STEP]
    if not _weights(ws, o.dd, o.sc, n, prm, pb, paired):
        return LSODA_NO_SCALE
    var el = ws.unsafe_offset(at + _EL)
    var tau = ws.unsafe_offset(at + _TAU)
    var tq = ws.unsafe_offset(at + _TQ)
    var h = ws[unsafe_offset=at + VO_H]
    var rc = ws[unsafe_offset=at + VO_RC]
    var q = ocount[W](ws[unsafe_offset=at + VO_NQ])
    var wait = ocount[W](ws[unsafe_offset=at + VO_WAIT])
    var etamax = ws[unsafe_offset=at + VO_ETAMAX]
    var ipup = newton and (not ueq(ws[unsafe_offset=at + VO_IPUP], zero) or ueq(ws[unsafe_offset=at + VO_BEGUN], zero))
    var nst = word_int(ws[unsafe_offset=at + VO_NST])
    var fresh = False       # J is the one at this step's prediction (DVNLSD's jcur)
    var trouble = 0         # DVNLSD's icf: 1 no convergence with an old P, 2 with a new one
    if not ueq(ws[unsafe_offset=at + VO_NEWH], zero):
        var newq = ocount[W](ws[unsafe_offset=at + VO_NEWQ])
        if newq != q:
            _adjust(ws, o, bdf, q, h, newq > q, most)
            q = newq
            wait = q + 1
        _rescale(ws, o, q, ws[unsafe_offset=at + VO_ETA], h, rc)
    var told = o.t
    var lost = 0
    var failures = 0
    while True:  # driver-loop: over the trials of one step
        var t = oa(told, h)
        if not ugt(t, told):
            return PK_ODE_TOO_SMALL
        _pascal(ws, o, q, False)
        _coefficients(ws, at, bdf, q, h, wait)
        var rl1 = oq(one, el[unsafe_offset=1])
        rc = om(rc, oq(rl1, ws[unsafe_offset=at + VO_PRL1]))
        ws[unsafe_offset=at + VO_PRL1] = rl1
        # ---- DVNLSD
        var hrl1 = om(h, rl1)
        if newton and (ugt(uabs(os(rc, one)), onum[W, 0.3]()) or nst >= word_int(ws[unsafe_offset=at + VO_NSLP]) + 20):
            ipup = True
        var drift = uabs(os(rc, one))
        if not newton:
            ws[unsafe_offset=at + VO_CRATE] = one
        var converged = False
        var size = zero
        while True:  # driver-loop: over at most three iterations (then with a new P, then with a new J too)
            for i in range(n):
                ws[unsafe_offset=o.yn + i] = ws[unsafe_offset=o.dd + i]
                ws[unsafe_offset=o.er + i] = zero
            _rhs[F, W](o, ws, prm, pb, spec, o.yn, r_at, o.f, t)
            if ipup:
                var anew = (nst == 0 or ueq(ws[unsafe_offset=at + VO_BEGUN], zero) or nst > word_int(ws[unsafe_offset=at + VO_NSLJ]) + 50
                            or (trouble == 1 and ult(drift, onum[W, 0.2]())) or trouble == 2)
                if anew:
                    ws[unsafe_offset=at + VO_BEGUN] = one
                    ws[unsafe_offset=at + VO_NSLJ] = stepper_int[W](nst)
                fresh = anew
                ipup = False
                rc = one
                drift = zero
                ws[unsafe_offset=at + VO_CRATE] = one
                ws[unsafe_offset=at + VO_NSLP] = stepper_int[W](nst)
                if not _matrix[F, W](o, ws, piv, prm, pb, spec, r_at, t, hrl1, anew):
                    break
            var before = zero
            var m = 0
            while True:  # driver-loop: over at most three corrections
                if not newton:
                    for i in range(n):
                        var e = om(rl1, os(om(h, ws[unsafe_offset=o.f + i]), ws[unsafe_offset=o.dd + n + i]))
                        ws[unsafe_offset=o.dy + i] = os(e, ws[unsafe_offset=o.er + i])
                        ws[unsafe_offset=o.er + i] = e
                else:
                    for i in range(n):
                        ws[unsafe_offset=o.t1 + i] = os(om(hrl1, ws[unsafe_offset=o.f + i]), ofma(rl1, ws[unsafe_offset=o.dd + n + i], ws[unsafe_offset=o.er + i]))
                    var scale = oq(oint[W](2), oa(one, rc)) if bdf else one
                    for i in range(n):
                        var acc = zero
                        for k in range(n):
                            acc = ofma(ws[unsafe_offset=o.mi + i + k * n], ws[unsafe_offset=o.t1 + k], acc)
                        ws[unsafe_offset=o.dy + i] = om(scale, acc)
                        ws[unsafe_offset=o.er + i] = oa(ws[unsafe_offset=o.er + i], ws[unsafe_offset=o.dy + i])
                size = _norm(ws, o.dy, o.sc, n, paired)
                for i in range(n):
                    ws[unsafe_offset=o.yn + i] = oa(ws[unsafe_offset=o.dd + i], ws[unsafe_offset=o.er + i])
                if m > 0:
                    ws[unsafe_offset=at + VO_CRATE] = omax(om(onum[W, 0.3](), ws[unsafe_offset=at + VO_CRATE]), oq(size, before))
                if ule(oq(om(size, omin(one, ws[unsafe_offset=at + VO_CRATE])), tq[unsafe_offset=3]), one):
                    converged = True
                    break
                m += 1
                if m == 3 or uisnan(size) or (m >= 2 and ugt(size, om(oint[W](2), before))):
                    break
                before = size
                _rhs[F, W](o, ws, prm, pb, spec, o.yn, r_at, o.f, t)
            if converged:
                if m > 0:
                    size = _norm(ws, o.er, o.sc, n, paired)
                break
            if not newton or fresh:
                break
            trouble = 1
            ipup = True
        # ----
        if not converged:
            trouble = 2
            ipup = newton
            lost += 1
            etamax = one
            _pascal(ws, o, q, True)
            if ule(h, om(least, onum[W, 1.00001]())) or lost == _MOST_FAILURES:
                return VODE_CONVERGENCE
            _rescale(ws, o, q, omax(onum[W, 0.25](), oq(least, h)), h, rc)
            continue
        fresh = False
        trouble = 0
        var error = oq(size, tq[unsafe_offset=1])
        if ule(error, one):
            nst += 1
            for i in range(q, 0, -1):
                tau[unsafe_offset=i] = tau[unsafe_offset=i - 1]
            tau[unsafe_offset=0] = h
            for j in range(q + 1):
                for i in range(n):
                    ws[unsafe_offset=o.dd + j * n + i] = ofma(el[unsafe_offset=j], ws[unsafe_offset=o.er + i], ws[unsafe_offset=o.dd + j * n + i])
            for i in range(n):
                if not ofinite(ws[unsafe_offset=o.dd + i]):
                    return PK_ODE_NONFINITE
                ws[unsafe_offset=o.y + i] = ws[unsafe_offset=o.dd + i]
            wait -= 1
            if q < most and wait == 1:
                for i in range(n):
                    ws[unsafe_offset=o.dd + most * n + i] = ws[unsafe_offset=o.er + i]
                ws[unsafe_offset=at + VO_CONP] = tq[unsafe_offset=4]
            var newq = q
            var eta = one
            if ueq(etamax, one):  # a step after a failure is not made longer
                wait = max(wait, 2)
            else:
                eta = _eta(_BIAS, error, q + 1)
                if wait == 0:
                    wait = 2
                    var down = zero
                    if q > 1:
                        down = _eta(_BIAS, oq(_norm(ws, o.dd + q * n, o.sc, n, paired), tq[unsafe_offset=0]), q)
                    var up = zero
                    if q < most:
                        var ratio = oq(h, tau[unsafe_offset=1])
                        var quotient = oq(tq[unsafe_offset=4], ws[unsafe_offset=at + VO_CONP])
                        for _ in range(q + 1):
                            quotient = om(quotient, ratio)
                        for i in range(n):
                            ws[unsafe_offset=o.t1 + i] = ofma(uneg(quotient), ws[unsafe_offset=o.dd + most * n + i], ws[unsafe_offset=o.er + i])
                        up = _eta(_BIAS_UP, oq(_norm(ws, o.t1, o.sc, n, paired), tq[unsafe_offset=2]), q + 2)
                    if ugt(up, eta) and ugt(up, down):
                        eta = up
                        newq = q + 1
                        for i in range(n):
                            ws[unsafe_offset=o.dd + most * n + i] = ws[unsafe_offset=o.er + i]
                    elif ult(eta, down):
                        eta = down
                        newq = q - 1
                if ult(eta, onum[W, 1.5]()):
                    eta = one
                    newq = q
                else:
                    eta = omin(eta, etamax)
                    eta = oq(eta, omax(one, om(oq(h, o.max_step), eta)))
            ws[unsafe_offset=at + VO_H] = h
            ws[unsafe_offset=at + VO_HU] = h
            ws[unsafe_offset=at + VO_ETA] = eta
            ws[unsafe_offset=at + VO_NEWQ] = oint[W](newq)
            ws[unsafe_offset=at + VO_NEWH] = oint[W](1 if not ueq(eta, one) or newq != q else 0)
            ws[unsafe_offset=at + VO_ETAMAX] = oint[W](10)
            ws[unsafe_offset=at + VO_RC] = rc
            ws[unsafe_offset=at + VO_NQ] = oint[W](q)
            ws[unsafe_offset=at + VO_WAIT] = oint[W](wait)
            ws[unsafe_offset=at + VO_IPUP] = oint[W](1 if ipup else 0)
            ws[unsafe_offset=at + VO_NST] = stepper_int[W](nst)
            o.t_old = told
            o.t = t
            o.h_prev = h
            return PK_ODE_OK
        # ---- the error test failed
        failures += 1
        ipup = newton
        _pascal(ws, o, q, True)
        if ule(h, om(least, onum[W, 1.00001]())) or failures == 7:
            return VODE_ERROR_TEST
        etamax = one
        if failures < 3:
            var eta = omax(omax(_eta(_BIAS, error, q + 1), oq(least, h)), onum[W, 0.1]())
            if failures == 2 and ugt(eta, onum[W, 0.2]()):
                eta = onum[W, 0.2]()
            _rescale(ws, o, q, eta, h, rc)
        elif q > 1:  # one order less, and a tenth of the step
            _adjust(ws, o, bdf, q, h, False, most)
            q -= 1
            wait = q + 1
            _rescale(ws, o, q, omax(onum[W, 0.1](), oq(least, h)), h, rc)
        else:  # begin again from y and f
            h = om(h, omax(onum[W, 0.1](), oq(least, h)))
            tau[unsafe_offset=0] = h
            _rhs[F, W](o, ws, prm, pb, spec, o.dd, r_at, o.f, told)
            for i in range(n):
                ws[unsafe_offset=o.dd + n + i] = om(h, ws[unsafe_offset=o.f + i])
            wait = 10
    return PK_ODE_TOO_SMALL  # not reached: the loop returns


def vode_dense[W: DType, //](o: OdeState[W], ws: WPtr[W], tl: Scalar[W], dst: WPtr[W], db: Int):
    """DVINDY: the last step's polynomial at tl."""
    var x = oq(os(tl, o.t), ws[unsafe_offset=o.rr + VO_H])
    for i in range(o.n):
        dst[unsafe_offset=db + i] = oint[W](0)
    for j in range(ocount[W](ws[unsafe_offset=o.rr + VO_NQ]), -1, -1):
        for i in range(o.n):
            dst[unsafe_offset=db + i] = ofma(dst[unsafe_offset=db + i], x, ws[unsafe_offset=o.dd + j * o.n + i])
