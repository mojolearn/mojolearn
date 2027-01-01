# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""LSODA (lane w787): Petzold's and Hindmarsh's integrator of ODEPACK, which scipy.integrate.odeint and
solve_ivp(method='LSODA') run, written from the published algorithm (DLSODA, DSTODA, DCFODE, DPRJA): the Adams-Moulton
formulas of order 1 to 12 solved by functional iteration, and the backward differentiation formulas of order 1 to 5
solved by Newton's iteration with the exact Jacobian, over one Nordsieck history (yh[j] = h^j y^(j) / j!), in float32.

STEP AND ORDER. A step is predicted by Pascal's triangle on the history and corrected in at most three iterations. Its
error, the correction over the formula's constant in the weighted max-norm (weight 1 / (rtol |y| + atol)), must be at
most 1. Every order + 1 steps the steps that the present order, the one below and the one above would allow are
compared, and the largest is taken when it is at least 1.1 times the present one.

THE SWITCHING TEST (Petzold, 1983), every step once 20 steps have passed since the last switch. While Adams runs, its
iteration measures a Lipschitz constant L of f; the step Adams could take is held to its stability limit _SM1[order] / L
(and to twice what accuracy allows), and BDF is taken when its step would be at least 5 times that. While BDF runs,
the Jacobian's norm stands for L, and Adams is taken back when its step, held the same way, is at least that of BDF.
The integration begins with Adams.

WHERE IT DIFFERS FROM ODEPACK, each for float32 or for the solver it sits in (optimize/ivp_body.mojo): the unit
rounding is float32's, and what counts as rounding is 10 of them (`_NOISE`); the time is the time since t0; a step that would pass the end (or a time of tcrit) is cut to end
on it; a correction or an error that is not a number fails the step, which is tried again shorter; Newton's systems are
solved through `lu_inverse`, as BDF's of pkpd/ode_bodies.mojo.

THE FACES `ivs_*` are those of pkpd/ode_bodies.mojo with this method beside its five, chosen at compile time. No
allocation, no module state: the history, the matrices and the _LS_* words are the state's own workspace."""
from core.lu_inverse import lu_inverse
from optimize.words import IVP_METHOD_LSODA, LT_OPTIONS, LT_ROW, LT_SM1, LT_CM1, LT_CM2, LO_MIN_STEP, LO_ADAMS_ORDER
from optimize.words import LO_BDF_ORDER, LO_LBAND, LO_UBAND, LO_MOST_STEPS, LO_SCALE, LO_FIRST_TIME, LO_CRITICAL
from optimize.vode_body import vode_dense, vode_start, vode_step, vode_words
from optimize.words import IVP_METHOD_VODE, LO_TIMES, LSODA_NO_SCALE, LSODA_EXCESS
from pkpd.bodies import (
    FPtr, IPtr, pk_a, pk_m, pk_q, pk_s, pk_fma, pk_pow, pk_sqrt, pk_abs, pk_max, pk_min, pk_finite,
)
from pkpd.ode_bodies import (
    OdeField, PkOde, PK_ODE_NONFINITE, PK_ODE_OK, PK_ODE_TOO_SMALL, ode_eval, ode_implicit, ode_layout, ode_pivots,
    ode_start, ode_step, ode_words, pk_ode_layout,
)
from usermodel.arith import int_word, word_int

comptime _EPS = Float32(1.1920928955078125e-07)
#: a correction or an error under this many roundings of the state says nothing. ODEPACK takes 100 for a correction and
#: 100 and 1000 in the two switching tests, for float64; at float32's finest rtol, 100 roundings, those are the
#: tolerance itself, and BDF would never be left again
comptime _NOISE = Float32(10.0) * _EPS
comptime _ROWS = 13  # the history's rows: y and the derivatives up to Adams's highest order
comptime _MOST_CORRECTIONS = 3
comptime _MOST_FAILURES = 10
comptime _STEPS_BETWEEN = 20  # steps between two switches, and the most one Jacobian serves
comptime _RATIO = Float32(5)

# ---- the words at o.rr
comptime _LS_H = 0          # the step to try next (the history is scaled with it)
comptime _LS_HU = 1         # the last step
comptime _LS_RC = 2         # h l0 now over h l0 when the iteration matrix was made
comptime _LS_EL0 = 3
comptime _LS_CRATE = 4      # the convergence rate
comptime _LS_RMAX = 5       # the most a step may grow
comptime _LS_PDEST = 6      # the Lipschitz constant: this step's largest, the last one that was not 0, the Jacobian's
comptime _LS_PDLAST = 7
comptime _LS_PDNORM = 8
comptime _LS_TSW = 9        # the time of the last switch
comptime _LS_NQ = 10
comptime _LS_NQU = 11       # the order of the last step
comptime _LS_METH = 12      # 1 Adams, 2 BDF
comptime _LS_MUSED = 13     # the method of the last step
comptime _LS_IALTH = 14     # steps until the order is looked at
comptime _LS_IPUP = 15      # 1: the matrix is made anew before the next Newton iteration
comptime _LS_ICOUNT = 16    # steps until a switch is looked at
comptime _LS_IRFLAG = 17    # 1: the stability limit cut the step
comptime _LS_SWITCHED = 18  # 1: the last step ended with a switch
comptime _LS_NST = 19       # the steps taken, and at the last Jacobian (an int's bits each)
comptime _LS_NSLP = 20
comptime _LS_SINCE = 21     # the steps since the last time answered (an int's bits)
comptime _LS_LEN = 22


struct _Ls(Movable):
    """The _LS_* words, held as values during one step."""

    var h: Float32
    var hu: Float32
    var rc: Float32
    var el0: Float32
    var crate: Float32
    var rmax: Float32
    var pdest: Float32
    var pdlast: Float32
    var pdnorm: Float32
    var tsw: Float32
    var nq: Int
    var nqu: Int
    var meth: Int
    var mused: Int
    var ialth: Int
    var ipup: Bool
    var icount: Int
    var irflag: Bool
    var switched: Bool
    var nst: Int
    var nslp: Int
    var since: Int
    var newq: Int     # what `_select` and `_switch` chose: the order and the step's factor
    var rh: Float32

    def __init__(out self, ws: FPtr, at: Int):
        self.h = ws[unsafe_offset=at + _LS_H]
        self.hu = ws[unsafe_offset=at + _LS_HU]
        self.rc = ws[unsafe_offset=at + _LS_RC]
        self.el0 = ws[unsafe_offset=at + _LS_EL0]
        self.crate = ws[unsafe_offset=at + _LS_CRATE]
        self.rmax = ws[unsafe_offset=at + _LS_RMAX]
        self.pdest = ws[unsafe_offset=at + _LS_PDEST]
        self.pdlast = ws[unsafe_offset=at + _LS_PDLAST]
        self.pdnorm = ws[unsafe_offset=at + _LS_PDNORM]
        self.tsw = ws[unsafe_offset=at + _LS_TSW]
        self.nq = Int(ws[unsafe_offset=at + _LS_NQ])
        self.nqu = Int(ws[unsafe_offset=at + _LS_NQU])
        self.meth = Int(ws[unsafe_offset=at + _LS_METH])
        self.mused = Int(ws[unsafe_offset=at + _LS_MUSED])
        self.ialth = Int(ws[unsafe_offset=at + _LS_IALTH])
        self.ipup = ws[unsafe_offset=at + _LS_IPUP] != Float32(0)
        self.icount = Int(ws[unsafe_offset=at + _LS_ICOUNT])
        self.irflag = ws[unsafe_offset=at + _LS_IRFLAG] != Float32(0)
        self.switched = ws[unsafe_offset=at + _LS_SWITCHED] != Float32(0)
        self.nst = word_int(ws[unsafe_offset=at + _LS_NST])
        self.nslp = word_int(ws[unsafe_offset=at + _LS_NSLP])
        self.since = word_int(ws[unsafe_offset=at + _LS_SINCE])
        self.newq = self.nq
        self.rh = Float32(1)

    def keep(self, ws: FPtr, at: Int):
        ws[unsafe_offset=at + _LS_H] = self.h
        ws[unsafe_offset=at + _LS_HU] = self.hu
        ws[unsafe_offset=at + _LS_RC] = self.rc
        ws[unsafe_offset=at + _LS_EL0] = self.el0
        ws[unsafe_offset=at + _LS_CRATE] = self.crate
        ws[unsafe_offset=at + _LS_RMAX] = self.rmax
        ws[unsafe_offset=at + _LS_PDEST] = self.pdest
        ws[unsafe_offset=at + _LS_PDLAST] = self.pdlast
        ws[unsafe_offset=at + _LS_PDNORM] = self.pdnorm
        ws[unsafe_offset=at + _LS_TSW] = self.tsw
        ws[unsafe_offset=at + _LS_NQ] = Float32(self.nq)
        ws[unsafe_offset=at + _LS_NQU] = Float32(self.nqu)
        ws[unsafe_offset=at + _LS_METH] = Float32(self.meth)
        ws[unsafe_offset=at + _LS_MUSED] = Float32(self.mused)
        ws[unsafe_offset=at + _LS_IALTH] = Float32(self.ialth)
        ws[unsafe_offset=at + _LS_IPUP] = Float32(1.0) if self.ipup else Float32(0.0)
        ws[unsafe_offset=at + _LS_ICOUNT] = Float32(self.icount)
        ws[unsafe_offset=at + _LS_IRFLAG] = Float32(1.0) if self.irflag else Float32(0.0)
        ws[unsafe_offset=at + _LS_SWITCHED] = Float32(1.0) if self.switched else Float32(0.0)
        ws[unsafe_offset=at + _LS_NST] = int_word(self.nst)
        ws[unsafe_offset=at + _LS_NSLP] = int_word(self.nslp)
        ws[unsafe_offset=at + _LS_SINCE] = int_word(self.since)


@always_inline
def _row(meth: Int, nq: Int) -> Int:
    """Where a formula's words stand in the table: its nq + 1 corrector coefficients, then its three error constants
    at 13, 14 and 15 (optimize/lsoda_table.mojo)."""
    return (nq - 1 + (0 if meth == 1 else 12)) * LT_ROW


@always_inline
def _norm(ws: FPtr, v: Int, w: Int, n: Int) -> Float32:
    """The weighted max-norm, a NaN when a component is one."""
    var most = Float32(0)
    for i in range(n):
        var x = pk_m(pk_abs(ws[unsafe_offset=v + i]), ws[unsafe_offset=w + i])
        if x > most or x != x:
            most = x
        if most != most:
            break
    return most


@always_inline
def _power(x: Float32, k: Int) -> Float32:
    """x^(1 / k), x >= 0."""
    if not (x > Float32(0)):
        return Float32(0)
    return pk_pow(x, pk_q(Float32(1), Float32(k)))


@always_inline
def _room(margin: Float32, error: Float32, k: Int) -> Float32:
    """The factor a step of error `error` may change by: 1 / (margin error^(1 / k) + margin 1e-6)."""
    return pk_q(Float32(1), pk_fma(margin, _power(error, k), pk_m(margin, Float32(1e-6))))


def _rescale(mut s: _Ls, o: PkOde, ws: FPtr, prm: FPtr, tab: Int, factor: Float32):
    """The step times `factor`, no more than rmax, max_step and, for Adams, the stability limit allow; the history
    with it."""
    var rh = pk_min(factor, s.rmax)
    rh = pk_q(rh, pk_max(Float32(1), pk_m(pk_q(s.h, o.max_step), rh)))
    if s.meth == 1:
        s.irflag = False
        var pdh = pk_max(pk_m(s.h, s.pdlast), Float32(1e-6))
        var limit = prm[unsafe_offset=tab + LT_SM1 + s.nq - 1]
        if not (pk_m(pk_m(rh, pdh), Float32(1.00001)) < limit):
            rh = pk_q(limit, pdh)
            s.irflag = True
    var r = Float32(1)
    for j in range(1, s.nq + 1):
        r = pk_m(r, rh)
        for i in range(o.n):
            ws[unsafe_offset=o.dd + j * o.n + i] = pk_m(ws[unsafe_offset=o.dd + j * o.n + i], r)
    s.h = pk_m(s.h, rh)
    s.rc = pk_m(s.rc, rh)
    s.ialth = s.nq + 1


@always_inline
def _formula(mut s: _Ls, prm: FPtr, tab: Int):
    """What changes with the formula of (meth, nq): the ratio of its l0 to the one the matrix was made with."""
    var l0 = prm[unsafe_offset=tab + _row(s.meth, s.nq)]
    s.rc = pk_q(pk_m(s.rc, l0), s.el0)
    s.el0 = l0


@always_inline
def _pascal(ws: FPtr, o: PkOde, nq: Int, back: Bool):
    """The history one step on (or back): the product with Pascal's triangle."""
    for first in range(nq - 1, -1, -1):
        for j in range(first, nq):
            for i in range(o.n):
                var above = ws[unsafe_offset=o.dd + (j + 1) * o.n + i]
                if back:
                    above = -above
                ws[unsafe_offset=o.dd + j * o.n + i] = pk_a(ws[unsafe_offset=o.dd + j * o.n + i], above)


def _matrix[F: OdeField](mut s: _Ls, mut o: PkOde, ws: FPtr, piv: IPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int,
                         options: Int, t: Float32) -> Bool:
    """(I - h l0 J)^-1 at (t, ws[o.yn ..]) and the norm of J that goes with the weighted max-norm."""
    var n = o.n
    F.jac(prm, pb, spec, n, ws, o.yn, r_at, o.jm, t)
    if not o.jac_const:
        o.njev += 1
    var lower = Int(prm[unsafe_offset=options + LO_LBAND])
    var upper = Int(prm[unsafe_offset=options + LO_UBAND])
    if lower >= 0:  # both are given, or neither: J is taken as 0 outside its band
        for j in range(n):
            for i in range(n):
                if i - j > lower or j - i > upper:
                    ws[unsafe_offset=o.jm + i + j * n] = Float32(0)
    var hl0 = pk_m(s.h, s.el0)
    s.pdnorm = Float32(0)
    for i in range(n):
        var acc = Float32(0)
        for j in range(n):
            var v = ws[unsafe_offset=o.jm + i + j * n]
            acc = pk_a(acc, pk_q(pk_abs(v), ws[unsafe_offset=o.sc + j]))
            v = -pk_m(hl0, v)
            ws[unsafe_offset=o.luw + i + j * n] = pk_a(Float32(1), v) if i == j else v
        s.pdnorm = pk_max(s.pdnorm, pk_m(acc, ws[unsafe_offset=o.sc + i]))
    o.nlu += 1
    return lu_inverse(ws, o.luw, ws, o.mi, n, piv, o.piv) == Int32(0)


def _correct[F: OdeField](mut s: _Ls, mut o: PkOde, ws: FPtr, piv: IPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int,
                          tab: Int, options: Int, t: Float32, pnorm: Float32) -> Float32:
    """The corrector from the predicted history: the correction at ws[o.er ..]; the step's error over what is allowed,
    or -1 when the iteration did not converge."""
    var n = o.n
    var row = tab + _row(s.meth, s.nq)
    var l0 = prm[unsafe_offset=row]
    var allowed = prm[unsafe_offset=row + 14]
    var conit = pk_q(Float32(0.5), Float32(s.nq + 2))
    var small = pk_m(pnorm, _NOISE)
    var fresh = False
    while True:  # driver-loop: over at most two iterations (the second with a fresh Jacobian)
        var rate = Float32(0)
        var before = Float32(0)
        for i in range(n):
            ws[unsafe_offset=o.yn + i] = ws[unsafe_offset=o.dd + i]
            ws[unsafe_offset=o.er + i] = Float32(0)
        F.rhs(prm, pb, spec, n, ws, o.yn, r_at, o.f, t)
        o.nfev += 1
        if s.ipup:
            s.ipup = False
            s.rc = Float32(1)
            s.nslp = s.nst
            s.crate = Float32(0.7)
            fresh = True
            if not _matrix[F](s, o, ws, piv, prm, pb, spec, r_at, options, t):
                return Float32(-1)
            # (the program's scratch now holds the Jacobian's words; f's values were copied to ws[o.f ..])
        for m in range(_MOST_CORRECTIONS):
            if s.meth == 1:
                for i in range(n):
                    var c = pk_s(pk_m(s.h, ws[unsafe_offset=o.f + i]), ws[unsafe_offset=o.dd + n + i])
                    ws[unsafe_offset=o.dy + i] = pk_s(c, ws[unsafe_offset=o.er + i])
                    ws[unsafe_offset=o.er + i] = c
            else:
                for i in range(n):
                    ws[unsafe_offset=o.t1 + i] = pk_s(pk_m(s.h, ws[unsafe_offset=o.f + i]), pk_a(ws[unsafe_offset=o.dd + n + i], ws[unsafe_offset=o.er + i]))
                for i in range(n):
                    var acc = Float32(0)
                    for k in range(n):
                        acc = pk_fma(ws[unsafe_offset=o.mi + i + k * n], ws[unsafe_offset=o.t1 + k], acc)
                    ws[unsafe_offset=o.dy + i] = acc
                    ws[unsafe_offset=o.er + i] = pk_a(ws[unsafe_offset=o.er + i], acc)
            var change = _norm(ws, o.dy, o.sc, n)
            for i in range(n):
                ws[unsafe_offset=o.yn + i] = pk_fma(l0, ws[unsafe_offset=o.er + i], ws[unsafe_offset=o.dd + i])
            var done = change <= small
            if not done and (m > 0 or s.meth == 2):
                if m > 0:
                    var r = Float32(1024)
                    if change <= pk_m(Float32(1024), before):
                        r = pk_q(change, before)
                    rate = pk_max(rate, r)
                    s.crate = pk_max(pk_m(Float32(0.2), s.crate), r)
                var test = pk_q(pk_m(change, pk_min(Float32(1), pk_m(Float32(1.5), s.crate))), pk_m(allowed, conit))
                if test <= Float32(1):
                    s.pdest = pk_max(s.pdest, pk_q(rate, pk_m(s.h, l0)))
                    if s.pdest != Float32(0):
                        s.pdlast = s.pdest
                    done = True
            if done:
                return pk_q(change if m == 0 else _norm(ws, o.er, o.sc, n), allowed)
            if m == _MOST_CORRECTIONS - 1 or not (change == change):
                break
            if m > 0 and change > pk_m(Float32(2), before):
                break
            before = change
            F.rhs(prm, pb, spec, n, ws, o.yn, r_at, o.f, t)
            o.nfev += 1
        if s.meth == 1 or fresh:
            return Float32(-1)
        s.ipup = True
    return Float32(-1)  # not reached: the loop returns


def _select(mut s: _Ls, o: PkOde, ws: FPtr, prm: FPtr, tab: Int, error: Float32, failures: Int, most: Int) -> Bool:
    """The order and the step's factor after a step of error `error` (failures 0: it was taken) into s.newq and s.rh;
    False: leave both as they are. `most`: the method's highest order."""
    var n = o.n
    var nq = s.nq
    var row = tab + _row(s.meth, nq)
    var up = Float32(0)
    if failures == 0 and nq < most:
        for i in range(n):
            ws[unsafe_offset=o.t1 + i] = pk_s(ws[unsafe_offset=o.er + i], ws[unsafe_offset=o.dd + most * n + i])
        up = _room(Float32(1.4), pk_q(_norm(ws, o.t1, o.sc, n), prm[unsafe_offset=row + 15]), nq + 2)
    var same = _room(Float32(1.2), error, nq + 1)
    var down = Float32(0)
    if nq > 1:
        down = _room(Float32(1.3), pk_q(_norm(ws, o.dd + nq * n, o.sc, n), prm[unsafe_offset=row + 13]), nq)
    var pdh = Float32(0)
    if s.meth == 1:
        pdh = pk_max(pk_m(s.h, s.pdlast), Float32(1e-6))
        if nq < most:
            up = pk_min(up, pk_q(prm[unsafe_offset=tab + LT_SM1 + nq], pdh))
        same = pk_min(same, pk_q(prm[unsafe_offset=tab + LT_SM1 + nq - 1], pdh))
        if nq > 1:
            down = pk_min(down, pk_q(prm[unsafe_offset=tab + LT_SM1 + nq - 2], pdh))
        s.pdest = Float32(0)
    if up > same and up > down:
        if up < Float32(1.1):
            return False
        var r = pk_q(prm[unsafe_offset=row + nq], Float32(nq + 1))
        for i in range(n):
            ws[unsafe_offset=o.dd + (nq + 1) * n + i] = pk_m(ws[unsafe_offset=o.er + i], r)
        s.newq = nq + 1
        s.rh = up
        return True
    s.newq = nq
    s.rh = same
    if up > same or same < down:
        s.newq = nq - 1
        s.rh = down
        if failures > 0 and s.rh > Float32(1):
            s.rh = Float32(1)
    var held = s.meth == 1 and pk_m(pk_m(s.rh, pdh), Float32(1.00001)) >= prm[unsafe_offset=tab + LT_SM1 + s.newq - 1]
    if not held and failures == 0 and s.rh < Float32(1.1):
        return False
    if failures > 1:
        s.rh = pk_min(s.rh, Float32(0.2))
    return True


def _switch(s: _Ls, o: PkOde, ws: FPtr, prm: FPtr, tab: Int, error: Float32, pnorm: Float32, adams_most: Int,
            bdf_most: Int, mut newq: Int, mut rh: Float32) -> Bool:
    """The switching test of the module note after a step taken: whether the other method takes over, at the order
    `newq` with the step's factor `rh`."""
    var nq = s.nq
    var n = o.n
    if s.meth == 1:
        if nq > 5:
            return False  # an order this high is not held by stability
        if not (error > pk_m(pnorm, _NOISE)) or s.pdest == Float32(0):
            if not s.irflag:  # the estimates are rounding: only a step that stability cut speaks for BDF
                return False
            rh = Float32(2)
            newq = min(nq, bdf_most)
            return True
        var own = _room(Float32(1.2), error, nq + 1)
        var most = pk_m(Float32(2), own)
        var pdh = pk_m(s.pdlast, s.h)
        if pk_m(pdh, own) > Float32(0.00001):
            most = pk_q(prm[unsafe_offset=tab + LT_SM1 + nq - 1], pdh)
        own = pk_min(own, most)
        if nq > bdf_most:
            newq = bdf_most
            rh = _room(Float32(1.2), pk_q(_norm(ws, o.dd + (bdf_most + 1) * n, o.sc, n),
                                          prm[unsafe_offset=tab + LT_CM2 + bdf_most - 1]), bdf_most + 1)
        else:
            newq = nq
            rh = _room(Float32(1.2), pk_m(error, pk_q(prm[unsafe_offset=tab + LT_CM1 + nq - 1], prm[unsafe_offset=tab + LT_CM2 + nq - 1])), nq + 1)
        return rh >= pk_m(_RATIO, own)
    var k = nq + 1
    var other: Float32  # Adams's error at this step
    if nq > adams_most:
        newq = adams_most
        k = adams_most + 1
        other = pk_q(_norm(ws, o.dd + (adams_most + 1) * n, o.sc, n), prm[unsafe_offset=tab + LT_CM1 + adams_most - 1])
    else:
        newq = nq
        other = pk_m(error, pk_q(prm[unsafe_offset=tab + LT_CM2 + nq - 1], prm[unsafe_offset=tab + LT_CM1 + nq - 1]))
    rh = _room(Float32(1.2), other, k)
    var most = pk_m(Float32(2), rh)
    var pdh = pk_m(s.pdnorm, s.h)
    if pk_m(pdh, rh) > Float32(0.00001):
        most = pk_q(prm[unsafe_offset=tab + LT_SM1 + newq - 1], pdh)
    rh = pk_min(rh, most)
    if pk_m(rh, _RATIO) < pk_m(Float32(5), _room(Float32(1.2), error, nq + 1)):
        return False
    # a step so short that Adams's error is rounding stays with BDF
    var least = pk_m(_power(pk_max(Float32(0.001), rh), k), other)
    return least > pk_m(pnorm, _NOISE)


def _start[F: OdeField](mut o: PkOde, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int, t_bound: Float32, at: Float32 = 0.0):
    """DLSODA's first call at local time 0: f, the weights, the first step
    h0 = min(1 / sqrt(1 / (tol w0^2) + tol |f|^2), the first time answered), w0 the larger of the two times' sizes.
    `at` (lane S5): the time to begin at, and `t_bound` is then how far the end lies from it."""
    var n = o.n
    var options = pb + 2 * n + LT_OPTIONS
    o.t0 = Float32(0)
    o.t = at
    o.t_old = at
    o.h_prev = Float32(0)
    F.rhs(prm, pb, spec, n, ws, o.y, r_at, o.f, at)
    o.nfev += 1
    var tol = Float32(0)
    for i in range(n):
        tol = pk_max(tol, prm[unsafe_offset=pb + i])
        var scale = pk_fma(prm[unsafe_offset=pb + i], pk_abs(ws[unsafe_offset=o.y + i]), prm[unsafe_offset=pb + n + i])
        ws[unsafe_offset=o.sc + i] = pk_q(Float32(1), scale) if scale > Float32(0) else Float32(0)  # (the first step refuses a 0)
    var h = o.first_step
    if not (h > Float32(0)):
        var root = pk_sqrt(pk_min(pk_max(tol, pk_m(Float32(100), _EPS)), Float32(0.001)))
        var a = pk_q(Float32(1), pk_m(root, prm[unsafe_offset=options + LO_SCALE]))
        var b = pk_m(root, _norm(ws, o.f, o.sc, n))
        h = pk_min(pk_q(Float32(1), pk_sqrt(pk_fma(a, a, pk_m(b, b)))), prm[unsafe_offset=options + LO_FIRST_TIME])
    h = pk_min(pk_min(h, t_bound), o.max_step)
    for i in range(n):
        ws[unsafe_offset=o.dd + i] = ws[unsafe_offset=o.y + i]
        ws[unsafe_offset=o.dd + n + i] = pk_m(h, ws[unsafe_offset=o.f + i])
    for i in range(2 * n, _ROWS * n):
        ws[unsafe_offset=o.dd + i] = Float32(0)
    for k in range(_LS_LEN):
        ws[unsafe_offset=o.rr + k] = Float32(0)
    ws[unsafe_offset=o.rr + _LS_H] = h
    ws[unsafe_offset=o.rr + _LS_EL0] = Float32(1)
    ws[unsafe_offset=o.rr + _LS_CRATE] = Float32(0.7)
    ws[unsafe_offset=o.rr + _LS_RMAX] = Float32(10000)
    ws[unsafe_offset=o.rr + _LS_NQ] = Float32(1)
    ws[unsafe_offset=o.rr + _LS_METH] = Float32(1)
    ws[unsafe_offset=o.rr + _LS_IALTH] = Float32(2)
    ws[unsafe_offset=o.rr + _LS_ICOUNT] = Float32(_STEPS_BETWEEN)


def _step[F: OdeField](mut o: PkOde, ws: FPtr, piv: IPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int,
                       t_bound: Float32) -> Int:
    """One accepted step from o.t toward t_bound or the next time of tcrit, never past it."""
    var n = o.n
    var tab = pb + 2 * n
    var options = tab + LT_OPTIONS
    var s = _Ls(ws, o.rr)
    var at = o.t
    var least = prm[unsafe_offset=options + LO_MIN_STEP]
    var adams_most = Int(prm[unsafe_offset=options + LO_ADAMS_ORDER])
    var bdf_most = Int(prm[unsafe_offset=options + LO_BDF_ORDER])
    var steps = Int(prm[unsafe_offset=options + LO_MOST_STEPS])
    if steps > 0 and s.since >= steps:
        return LSODA_EXCESS
    var bound = t_bound
    for k in range(Int(prm[unsafe_offset=options + LO_CRITICAL])):  # small-loop(the few times of tcrit, ascending)
        if prm[unsafe_offset=options + LO_TIMES + k] > at:
            bound = pk_min(bound, prm[unsafe_offset=options + LO_TIMES + k])
            break
    for i in range(n):
        var scale = pk_fma(prm[unsafe_offset=pb + i], pk_abs(ws[unsafe_offset=o.dd + i]), prm[unsafe_offset=pb + n + i])
        if not (scale > Float32(0)):
            return LSODA_NO_SCALE
        ws[unsafe_offset=o.sc + i] = pk_q(Float32(1), scale)
    if s.switched:
        s.switched = False
        s.ipup = s.meth == 2
        _formula(s, prm, tab)
        s.ialth = s.nq + 1
    var most = adams_most if s.meth == 1 else bdf_most
    var gap = pk_s(bound, at)
    if s.h > gap:
        _rescale(s, o, ws, prm, tab, pk_q(gap, s.h))
    var near = pk_m(pk_m(Float32(4), _EPS), bound)
    var failures = 0  # of the error test, then of the corrector
    var lost = 0
    while True:  # driver-loop: over the trials of one step
        if pk_abs(pk_s(s.rc, Float32(1))) > Float32(0.3) or s.nst >= s.nslp + _STEPS_BETWEEN:
            s.ipup = s.meth == 2
        var t = pk_a(at, s.h)
        if not (pk_s(bound, t) > near):
            t = bound
        if not (t > at):
            return PK_ODE_TOO_SMALL
        _pascal(ws, o, s.nq, False)
        var pnorm = _norm(ws, o.dd, o.sc, n)
        var error = _correct[F](s, o, ws, piv, prm, pb, spec, r_at, tab, options, t, pnorm)
        if error <= Float32(1) and error >= Float32(0):
            s.hu = s.h
            s.nqu = s.nq
            s.mused = s.meth
            s.nst += 1
            s.since += 1
            var row = tab + _row(s.meth, s.nq)
            for j in range(s.nq + 1):
                var l = prm[unsafe_offset=row + j]
                for i in range(n):
                    ws[unsafe_offset=o.dd + j * n + i] = pk_fma(l, ws[unsafe_offset=o.er + i], ws[unsafe_offset=o.dd + j * n + i])
            s.icount -= 1
            if s.icount < 0:
                var newq = s.nq
                var rh = Float32(1)
                s.switched = _switch(s, o, ws, prm, tab, error, pnorm, adams_most, bdf_most, newq, rh)
                if s.switched:
                    s.meth = 3 - s.meth
                    s.nq = newq
                    s.icount = _STEPS_BETWEEN
                    s.pdlast = Float32(0)
                    s.tsw = t
                    _rescale(s, o, ws, prm, tab, pk_max(rh, pk_q(least, s.h)))
                    s.rmax = Float32(10)
            if not s.switched:
                s.ialth -= 1
                if s.ialth == 0:
                    if _select(s, o, ws, prm, tab, error, 0, most):
                        if s.newq != s.nq:
                            s.nq = s.newq
                            _formula(s, prm, tab)
                        _rescale(s, o, ws, prm, tab, pk_max(s.rh, pk_q(least, s.h)))
                        s.rmax = Float32(10)
                    else:
                        s.ialth = 3
                elif s.ialth == 1 and s.nq < most:
                    for i in range(n):
                        ws[unsafe_offset=o.dd + most * n + i] = ws[unsafe_offset=o.er + i]
            for i in range(n):
                if not pk_finite(ws[unsafe_offset=o.dd + i]):
                    return PK_ODE_NONFINITE
                ws[unsafe_offset=o.y + i] = ws[unsafe_offset=o.dd + i]
            o.t_old = at
            o.t = t
            o.h_prev = s.hu
            s.keep(ws, o.rr)
            return PK_ODE_OK
        _pascal(ws, o, s.nq, True)
        s.rmax = Float32(2)
        if s.h <= pk_m(least, Float32(1.00001)):
            return PK_ODE_TOO_SMALL
        if error < Float32(0):  # the corrector did not converge
            lost += 1
            if lost == _MOST_FAILURES:
                return PK_ODE_TOO_SMALL
            s.ipup = s.meth == 2
            _rescale(s, o, ws, prm, tab, pk_max(Float32(0.25), pk_q(least, s.h)))
            continue
        failures += 1
        if failures >= 3:  # the history is not to be trusted: begin again from y and f at order 1
            if failures == _MOST_FAILURES:
                return PK_ODE_TOO_SMALL
            s.h = pk_m(s.h, pk_max(Float32(0.1), pk_q(least, s.h)))
            F.rhs(prm, pb, spec, n, ws, o.dd, r_at, o.f, at)
            o.nfev += 1
            for i in range(n):
                ws[unsafe_offset=o.dd + n + i] = pk_m(s.h, ws[unsafe_offset=o.f + i])
            s.ipup = s.meth == 2
            s.ialth = 5
            if s.nq != 1:
                s.nq = 1
                _formula(s, prm, tab)
            continue
        _ = _select(s, o, ws, prm, tab, error, failures, most)
        if s.newq != s.nq:
            s.nq = s.newq
            _formula(s, prm, tab)
        _rescale(s, o, ws, prm, tab, pk_max(s.rh, pk_q(least, s.h)))
    return PK_ODE_TOO_SMALL  # not reached: the loop returns


def _dense(o: PkOde, ws: FPtr, tl: Float32, dst: FPtr, db: Int):
    """The last step's polynomial at tl, of the order of that step. The history is scaled with the step to try next,
    but for the rows past the next order, which still have the last step's."""
    var h = ws[unsafe_offset=o.rr + _LS_H]
    var x = pk_q(pk_s(tl, o.t), h)
    var again = pk_q(h, ws[unsafe_offset=o.rr + _LS_HU])
    var scaled = Int(ws[unsafe_offset=o.rr + _LS_NQ])
    var top = Int(ws[unsafe_offset=o.rr + _LS_NQU])
    for i in range(o.n):
        dst[unsafe_offset=db + i] = Float32(0)
    for j in range(top, -1, -1):
        var r = Float32(1)
        if j > scaled:
            for _ in range(j):
                r = pk_m(r, again)
        for i in range(o.n):
            dst[unsafe_offset=db + i] = pk_fma(dst[unsafe_offset=db + i], x, pk_m(r, ws[unsafe_offset=o.dd + j * o.n + i]))


def lsoda_step_rows(o: PkOde, ws: FPtr, dst: FPtr, h: FPtr) -> Int:
    """`_dense`'s polynomial in powers of (tl - o.t) / h: its rows of n words from c_0 on, and h; how many follow c_0."""
    h[unsafe_offset=0] = ws[unsafe_offset=o.rr + _LS_H]
    var again = pk_q(h[unsafe_offset=0], ws[unsafe_offset=o.rr + _LS_HU])
    var scaled = Int(ws[unsafe_offset=o.rr + _LS_NQ])
    var top = Int(ws[unsafe_offset=o.rr + _LS_NQU])
    for j in range(top + 1):
        var r = Float32(1)
        if j > scaled:
            for _ in range(j):
                r = pk_m(r, again)
        for i in range(o.n):
            dst[unsafe_offset=j * o.n + i] = pk_m(r, ws[unsafe_offset=o.dd + j * o.n + i])
    return top


comptime LSODA_NOTES = 8  # hu, tcur (the time since t0), tsw (the same), nst, nfe, nje, nqu, mused


@always_inline
def lsoda_answered(o: PkOde, ws: FPtr, notes: FPtr, wanted: Bool):
    """A time was answered: mxstep counts from here; with `wanted`, odeint's infodict of it."""
    ws[unsafe_offset=o.rr + _LS_SINCE] = int_word(0)
    if not wanted:
        return
    notes[unsafe_offset=0] = ws[unsafe_offset=o.rr + _LS_HU]
    notes[unsafe_offset=1] = o.t
    notes[unsafe_offset=2] = ws[unsafe_offset=o.rr + _LS_TSW]
    notes[unsafe_offset=3] = Float32(word_int(ws[unsafe_offset=o.rr + _LS_NST]))
    notes[unsafe_offset=4] = Float32(o.nfev)
    notes[unsafe_offset=5] = Float32(o.njev)
    notes[unsafe_offset=6] = ws[unsafe_offset=o.rr + _LS_NQU]
    notes[unsafe_offset=7] = ws[unsafe_offset=o.rr + _LS_MUSED]


# ---------------------------------------------------------------- the faces of pkpd/ode_bodies.mojo with LSODA beside
@always_inline
def ivs_implicit(method: Int) -> Bool:
    """The methods that read the Jacobian."""
    return ode_implicit(method) or method == IVP_METHOD_LSODA or method == IVP_METHOD_VODE


@always_inline
def ivs_pivots(method: Int, n: Int) -> Int:
    return ode_pivots(method, n)  # (LSODA: n, one n x n factorization)


@always_inline
def ivs_words(method: Int, n: Int) -> Int:
    """LSODA: y, f, the iterate, its correction, the weights and two scratch vectors, the history's 13 rows, J, its
    matrix's inverse and the LU copy, the _LS_* words."""
    if method == IVP_METHOD_LSODA:
        return (7 + _ROWS) * n + 3 * n * n + _LS_LEN
    if method == IVP_METHOD_VODE:
        return vode_words(n)
    return ode_words(method, n)


@always_inline
def ivs_layout[M: Int](n: Int, wb: Int, pivb: Int, rtol: Float32, max_step: Float32, first_step: Float32) -> PkOde:
    comptime if M == IVP_METHOD_LSODA or M == IVP_METHOD_VODE:  # (one layout, their own words behind it)
        var o = pk_ode_layout(M, n, wb, pivb, rtol, Float32(0), max_step, first_step, 0)
        o.yn = o.f + n
        o.er = o.yn + n
        o.sc = o.er + n
        o.t1 = o.sc + n
        o.dy = o.t1 + n
        o.dd = o.dy + n
        o.jm = o.dd + _ROWS * n
        o.mi = o.jm + n * n
        o.luw = o.mi + n * n
        o.rr = o.luw + n * n
        return o^
    else:
        return ode_layout[M](n, wb, pivb, rtol, max_step, first_step)


@always_inline
def ivs_start[F: OdeField, M: Int](mut o: PkOde, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int,
                                   t_bound: Float32):
    comptime if M == IVP_METHOD_LSODA:
        _start[F](o, ws, prm, pb, spec, r_at, t_bound)
    elif M == IVP_METHOD_VODE:
        vode_start[F](o, ws, prm, pb, spec, r_at)
    else:
        ode_start[F, M](o, ws, prm, pb, spec, r_at, t_bound)


@always_inline
def ivs_step[F: OdeField, M: Int](mut o: PkOde, ws: FPtr, piv: IPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int,
                                  t_bound: Float32) -> Int:
    comptime if M == IVP_METHOD_LSODA:
        return _step[F](o, ws, piv, prm, pb, spec, r_at, t_bound)
    elif M == IVP_METHOD_VODE:
        return vode_step[F](o, ws, piv, prm, pb, spec, r_at)
    else:
        return ode_step[F, M](o, ws, piv, prm, pb, spec, r_at, t_bound)


@always_inline
def ivs_eval[M: Int](o: PkOde, ws: FPtr, prm: FPtr, pb: Int, tl: Float32, dst: FPtr, db: Int):
    comptime if M == IVP_METHOD_LSODA:
        if tl == o.t:
            for i in range(o.n):
                dst[unsafe_offset=db + i] = ws[unsafe_offset=o.y + i]
            return
        _dense(o, ws, tl, dst, db)
    elif M == IVP_METHOD_VODE:
        vode_dense(o, ws, tl, dst, db)
    else:
        ode_eval[M](o, ws, prm, pb, tl, dst, db)
