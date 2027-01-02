# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""LSODA (lane w787): Petzold's and Hindmarsh's integrator of ODEPACK, which scipy.integrate.odeint and
solve_ivp(method='LSODA') run, written from the published algorithm (DLSODA, DSTODA, DCFODE, DPRJA): the Adams-Moulton
formulas of order 1 to 12 solved by functional iteration, and the backward differentiation formulas of order 1 to 5
solved by Newton's iteration with the exact Jacobian, over one Nordsieck history (yh[j] = h^j y^(j) / j!).

THE WORD W (lane S10c, 2027-01-01): float32, or a float64 as its 64 bits (pkpd/width_steps.mojo), the field's and the caller's. The
counts among the _LS_* words are numbers of W (`oint`, `ocount`); the steps' are an int's bits (`stepper_int`, `word_int`).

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
rounding is the word's, and what counts as rounding is 10 of them in float32 (`_noise`); the time is the time since t0; a step that would pass the end (or a time of tcrit) is cut to end
on it; a correction or an error that is not a number fails the step, which is tried again shorter; Newton's systems are
solved through `lu_inverse`, as BDF's of pkpd/ode_bodies.mojo.

THE FACES `ivs_*` are those of pkpd/ode_bodies.mojo with this method beside its five, chosen at compile time. No
allocation, no module state: the history, the matrices and the _LS_* words are the state's own workspace."""
from core.lu_inverse import lu_inverse
from core.width_words import uabs, ueq, uge, ugt, uisnan, ule, ult, uneg
from optimize.stepper_field import stepper_int
from optimize.words import IVP_METHOD_LSODA, LT_OPTIONS, LT_ROW, LT_SM1, LT_CM1, LT_CM2, LO_MIN_STEP, LO_ADAMS_ORDER
from optimize.words import LO_BDF_ORDER, LO_LBAND, LO_UBAND, LO_MOST_STEPS, LO_SCALE, LO_FIRST_TIME, LO_CRITICAL
from optimize.vode_body import vode_dense, vode_start, vode_step, vode_words
from optimize.words import IVP_METHOD_VODE, LO_TIMES, LSODA_NO_SCALE, LSODA_EXCESS
from pkpd.bodies import IPtr
from pkpd.implicit_coefficients import ode_eps
from pkpd.ode_bodies import (
    OdeField, OdeState, PK_ODE_NONFINITE, PK_ODE_OK, PK_ODE_TOO_SMALL, _rhs, ode_eval, ode_implicit, ode_layout, ode_pivots,
    ode_start, ode_step, ode_words, pk_ode_layout,
)
from pkpd.width_steps import WPtr, oa, ocount, ofinite, ofma, oint, om, omax, omin, onum, opow, oq, os, osqrt
from usermodel.arith import word_int

comptime _ROWS = 13  # the history's rows: y and the derivatives up to Adams's highest order
comptime _MOST_CORRECTIONS = 3
comptime _MOST_FAILURES = 10
comptime _STEPS_BETWEEN = 20  # steps between two switches, and the most one Jacobian serves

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


@always_inline
def _noise[W: DType, WIDE: Float64 = 100.0]() -> Scalar[W]:
    """A correction or an error under this many roundings of the state says nothing. ODEPACK takes 100 for a correction and 100 and 1000
    (WIDE) in the two switching tests, for float64; at float32's finest rtol, 100 roundings, those are the tolerance itself, and BDF would
    never be left again: 10 there."""
    comptime if W == DType.uint64:
        return om(onum[W, WIDE](), ode_eps[W]())
    else:
        return om(onum[W, 10.0](), ode_eps[W]())


struct _Ls[W: DType](Movable):
    """The _LS_* words, held as values during one step."""

    var h: Scalar[Self.W]
    var hu: Scalar[Self.W]
    var rc: Scalar[Self.W]
    var el0: Scalar[Self.W]
    var crate: Scalar[Self.W]
    var rmax: Scalar[Self.W]
    var pdest: Scalar[Self.W]
    var pdlast: Scalar[Self.W]
    var pdnorm: Scalar[Self.W]
    var tsw: Scalar[Self.W]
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
    var rh: Scalar[Self.W]

    def __init__(out self, ws: WPtr[Self.W], at: Int):
        var zero = oint[Self.W](0)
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
        self.nq = ocount[Self.W](ws[unsafe_offset=at + _LS_NQ])
        self.nqu = ocount[Self.W](ws[unsafe_offset=at + _LS_NQU])
        self.meth = ocount[Self.W](ws[unsafe_offset=at + _LS_METH])
        self.mused = ocount[Self.W](ws[unsafe_offset=at + _LS_MUSED])
        self.ialth = ocount[Self.W](ws[unsafe_offset=at + _LS_IALTH])
        self.ipup = not ueq(ws[unsafe_offset=at + _LS_IPUP], zero)
        self.icount = ocount[Self.W](ws[unsafe_offset=at + _LS_ICOUNT])
        self.irflag = not ueq(ws[unsafe_offset=at + _LS_IRFLAG], zero)
        self.switched = not ueq(ws[unsafe_offset=at + _LS_SWITCHED], zero)
        self.nst = word_int(ws[unsafe_offset=at + _LS_NST])
        self.nslp = word_int(ws[unsafe_offset=at + _LS_NSLP])
        self.since = word_int(ws[unsafe_offset=at + _LS_SINCE])
        self.newq = self.nq
        self.rh = oint[Self.W](1)

    def keep(self, ws: WPtr[Self.W], at: Int):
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
        ws[unsafe_offset=at + _LS_NQ] = oint[Self.W](self.nq)
        ws[unsafe_offset=at + _LS_NQU] = oint[Self.W](self.nqu)
        ws[unsafe_offset=at + _LS_METH] = oint[Self.W](self.meth)
        ws[unsafe_offset=at + _LS_MUSED] = oint[Self.W](self.mused)
        ws[unsafe_offset=at + _LS_IALTH] = oint[Self.W](self.ialth)
        ws[unsafe_offset=at + _LS_IPUP] = oint[Self.W](1 if self.ipup else 0)
        ws[unsafe_offset=at + _LS_ICOUNT] = oint[Self.W](self.icount)
        ws[unsafe_offset=at + _LS_IRFLAG] = oint[Self.W](1 if self.irflag else 0)
        ws[unsafe_offset=at + _LS_SWITCHED] = oint[Self.W](1 if self.switched else 0)
        ws[unsafe_offset=at + _LS_NST] = stepper_int[Self.W](self.nst)
        ws[unsafe_offset=at + _LS_NSLP] = stepper_int[Self.W](self.nslp)
        ws[unsafe_offset=at + _LS_SINCE] = stepper_int[Self.W](self.since)


@always_inline
def _row(meth: Int, nq: Int) -> Int:
    """Where a formula's words stand in the table: its nq + 1 corrector coefficients, then its three error constants
    at 13, 14 and 15 (optimize/lsoda_table.mojo)."""
    return (nq - 1 + (0 if meth == 1 else 12)) * LT_ROW


@always_inline
def _norm[W: DType, //](ws: WPtr[W], v: Int, w: Int, n: Int) -> Scalar[W]:
    """The weighted max-norm, a NaN when a component is one."""
    var most = oint[W](0)
    for i in range(n):
        var x = om(uabs(ws[unsafe_offset=v + i]), ws[unsafe_offset=w + i])
        if ugt(x, most) or uisnan(x):
            most = x
        if uisnan(most):
            break
    return most


@always_inline
def _power[W: DType, //](x: Scalar[W], k: Int) -> Scalar[W]:
    """x^(1 / k), x >= 0."""
    if not ugt(x, oint[W](0)):
        return oint[W](0)
    return opow(x, oq(oint[W](1), oint[W](k)))


@always_inline
def _room[W: DType, //](margin: Scalar[W], error: Scalar[W], k: Int) -> Scalar[W]:
    """The factor a step of error `error` may change by: 1 / (margin error^(1 / k) + margin 1e-6)."""
    return oq(oint[W](1), ofma(margin, _power(error, k), om(margin, onum[W, 1e-6]())))


def _rescale[W: DType, //](mut s: _Ls[W], o: OdeState[W], ws: WPtr[W], prm: WPtr[W], tab: Int, factor: Scalar[W]):
    """The step times `factor`, no more than rmax, max_step and, for Adams, the stability limit allow; the history
    with it."""
    var rh = omin(factor, s.rmax)
    rh = oq(rh, omax(oint[W](1), om(oq(s.h, o.max_step), rh)))
    if s.meth == 1:
        s.irflag = False
        var pdh = omax(om(s.h, s.pdlast), onum[W, 1e-6]())
        var limit = prm[unsafe_offset=tab + LT_SM1 + s.nq - 1]
        if not ult(om(om(rh, pdh), onum[W, 1.00001]()), limit):
            rh = oq(limit, pdh)
            s.irflag = True
    var r = oint[W](1)
    for j in range(1, s.nq + 1):
        r = om(r, rh)
        for i in range(o.n):
            ws[unsafe_offset=o.dd + j * o.n + i] = om(ws[unsafe_offset=o.dd + j * o.n + i], r)
    s.h = om(s.h, rh)
    s.rc = om(s.rc, rh)
    s.ialth = s.nq + 1


@always_inline
def _formula[W: DType, //](mut s: _Ls[W], prm: WPtr[W], tab: Int):
    """What changes with the formula of (meth, nq): the ratio of its l0 to the one the matrix was made with."""
    var l0 = prm[unsafe_offset=tab + _row(s.meth, s.nq)]
    s.rc = oq(om(s.rc, l0), s.el0)
    s.el0 = l0


@always_inline
def _pascal[W: DType, //](ws: WPtr[W], o: OdeState[W], nq: Int, back: Bool):
    """The history one step on (or back): the product with Pascal's triangle."""
    for first in range(nq - 1, -1, -1):
        for j in range(first, nq):
            for i in range(o.n):
                var above = ws[unsafe_offset=o.dd + (j + 1) * o.n + i]
                if back:
                    above = uneg(above)
                ws[unsafe_offset=o.dd + j * o.n + i] = oa(ws[unsafe_offset=o.dd + j * o.n + i], above)


def _matrix[F: OdeField, W: DType](mut s: _Ls[W], mut o: OdeState[W], ws: WPtr[W], piv: IPtr, prm: WPtr[W], pb: Int, spec: IPtr, r_at: Int,
                                   options: Int, t: Scalar[W]) -> Bool:
    """(I - h l0 J)^-1 at (t, ws[o.yn ..]) and the norm of J that goes with the weighted max-norm."""
    var n = o.n
    F.jac_in[W](prm, pb, spec, n, ws, o.yn, r_at, o.jm, t)
    if not o.jac_const:
        o.njev += 1
    var lower = ocount[W](prm[unsafe_offset=options + LO_LBAND])
    var upper = ocount[W](prm[unsafe_offset=options + LO_UBAND])
    if lower >= 0:  # both are given, or neither: J is taken as 0 outside its band
        for j in range(n):
            for i in range(n):
                if i - j > lower or j - i > upper:
                    ws[unsafe_offset=o.jm + i + j * n] = oint[W](0)
    var hl0 = om(s.h, s.el0)
    s.pdnorm = oint[W](0)
    for i in range(n):
        var acc = oint[W](0)
        for j in range(n):
            var v = ws[unsafe_offset=o.jm + i + j * n]
            acc = oa(acc, oq(uabs(v), ws[unsafe_offset=o.sc + j]))
            v = uneg(om(hl0, v))
            ws[unsafe_offset=o.luw + i + j * n] = oa(oint[W](1), v) if i == j else v
        s.pdnorm = omax(s.pdnorm, om(acc, ws[unsafe_offset=o.sc + i]))
    o.nlu += 1
    return lu_inverse(ws, o.luw, ws, o.mi, n, piv, o.piv) == Int32(0)


def _correct[F: OdeField, W: DType](mut s: _Ls[W], mut o: OdeState[W], ws: WPtr[W], piv: IPtr, prm: WPtr[W], pb: Int, spec: IPtr, r_at: Int,
                                    tab: Int, options: Int, t: Scalar[W], pnorm: Scalar[W]) -> Scalar[W]:
    """The corrector from the predicted history: the correction at ws[o.er ..]; the step's error over what is allowed,
    or -1 when the iteration did not converge."""
    var n = o.n
    var row = tab + _row(s.meth, s.nq)
    var l0 = prm[unsafe_offset=row]
    var allowed = prm[unsafe_offset=row + 14]
    var conit = oq(onum[W, 0.5](), oint[W](s.nq + 2))
    var small = om(pnorm, _noise[W]())
    var fresh = False
    while True:  # driver-loop: over at most two iterations (the second with a fresh Jacobian)
        var rate = oint[W](0)
        var before = oint[W](0)
        for i in range(n):
            ws[unsafe_offset=o.yn + i] = ws[unsafe_offset=o.dd + i]
            ws[unsafe_offset=o.er + i] = oint[W](0)
        _rhs[F, W](o, ws, prm, pb, spec, o.yn, r_at, o.f, t)
        if s.ipup:
            s.ipup = False
            s.rc = oint[W](1)
            s.nslp = s.nst
            s.crate = onum[W, 0.7]()
            fresh = True
            if not _matrix[F, W](s, o, ws, piv, prm, pb, spec, r_at, options, t):
                return oint[W](-1)
            # (the program's scratch now holds the Jacobian's words; f's values were copied to ws[o.f ..])
        for m in range(_MOST_CORRECTIONS):
            if s.meth == 1:
                for i in range(n):
                    var c = os(om(s.h, ws[unsafe_offset=o.f + i]), ws[unsafe_offset=o.dd + n + i])
                    ws[unsafe_offset=o.dy + i] = os(c, ws[unsafe_offset=o.er + i])
                    ws[unsafe_offset=o.er + i] = c
            else:
                for i in range(n):
                    ws[unsafe_offset=o.t1 + i] = os(om(s.h, ws[unsafe_offset=o.f + i]), oa(ws[unsafe_offset=o.dd + n + i], ws[unsafe_offset=o.er + i]))
                for i in range(n):
                    var acc = oint[W](0)
                    for k in range(n):
                        acc = ofma(ws[unsafe_offset=o.mi + i + k * n], ws[unsafe_offset=o.t1 + k], acc)
                    ws[unsafe_offset=o.dy + i] = acc
                    ws[unsafe_offset=o.er + i] = oa(ws[unsafe_offset=o.er + i], acc)
            var change = _norm(ws, o.dy, o.sc, n)
            for i in range(n):
                ws[unsafe_offset=o.yn + i] = ofma(l0, ws[unsafe_offset=o.er + i], ws[unsafe_offset=o.dd + i])
            var done = ule(change, small)
            if not done and (m > 0 or s.meth == 2):
                if m > 0:
                    var r = oint[W](1024)
                    if ule(change, om(oint[W](1024), before)):
                        r = oq(change, before)
                    rate = omax(rate, r)
                    s.crate = omax(om(onum[W, 0.2](), s.crate), r)
                var test = oq(om(change, omin(oint[W](1), om(onum[W, 1.5](), s.crate))), om(allowed, conit))
                if ule(test, oint[W](1)):
                    s.pdest = omax(s.pdest, oq(rate, om(s.h, l0)))
                    if not ueq(s.pdest, oint[W](0)):
                        s.pdlast = s.pdest
                    done = True
            if done:
                return oq(change if m == 0 else _norm(ws, o.er, o.sc, n), allowed)
            if m == _MOST_CORRECTIONS - 1 or uisnan(change):
                break
            if m > 0 and ugt(change, om(oint[W](2), before)):
                break
            before = change
            _rhs[F, W](o, ws, prm, pb, spec, o.yn, r_at, o.f, t)
        if s.meth == 1 or fresh:
            return oint[W](-1)
        s.ipup = True
    return oint[W](-1)  # not reached: the loop returns


def _select[W: DType, //](mut s: _Ls[W], o: OdeState[W], ws: WPtr[W], prm: WPtr[W], tab: Int, error: Scalar[W], failures: Int, most: Int) -> Bool:
    """The order and the step's factor after a step of error `error` (failures 0: it was taken) into s.newq and s.rh;
    False: leave both as they are. `most`: the method's highest order."""
    var n = o.n
    var nq = s.nq
    var row = tab + _row(s.meth, nq)
    var up = oint[W](0)
    if failures == 0 and nq < most:
        for i in range(n):
            ws[unsafe_offset=o.t1 + i] = os(ws[unsafe_offset=o.er + i], ws[unsafe_offset=o.dd + most * n + i])
        up = _room(onum[W, 1.4](), oq(_norm(ws, o.t1, o.sc, n), prm[unsafe_offset=row + 15]), nq + 2)
    var same = _room(onum[W, 1.2](), error, nq + 1)
    var down = oint[W](0)
    if nq > 1:
        down = _room(onum[W, 1.3](), oq(_norm(ws, o.dd + nq * n, o.sc, n), prm[unsafe_offset=row + 13]), nq)
    var pdh = oint[W](0)
    if s.meth == 1:
        pdh = omax(om(s.h, s.pdlast), onum[W, 1e-6]())
        if nq < most:
            up = omin(up, oq(prm[unsafe_offset=tab + LT_SM1 + nq], pdh))
        same = omin(same, oq(prm[unsafe_offset=tab + LT_SM1 + nq - 1], pdh))
        if nq > 1:
            down = omin(down, oq(prm[unsafe_offset=tab + LT_SM1 + nq - 2], pdh))
        s.pdest = oint[W](0)
    if ugt(up, same) and ugt(up, down):
        if ult(up, onum[W, 1.1]()):
            return False
        var r = oq(prm[unsafe_offset=row + nq], oint[W](nq + 1))
        for i in range(n):
            ws[unsafe_offset=o.dd + (nq + 1) * n + i] = om(ws[unsafe_offset=o.er + i], r)
        s.newq = nq + 1
        s.rh = up
        return True
    s.newq = nq
    s.rh = same
    if ugt(up, same) or ult(same, down):
        s.newq = nq - 1
        s.rh = down
        if failures > 0 and ugt(s.rh, oint[W](1)):
            s.rh = oint[W](1)
    var held = s.meth == 1 and uge(om(om(s.rh, pdh), onum[W, 1.00001]()), prm[unsafe_offset=tab + LT_SM1 + s.newq - 1])
    if not held and failures == 0 and ult(s.rh, onum[W, 1.1]()):
        return False
    if failures > 1:
        s.rh = omin(s.rh, onum[W, 0.2]())
    return True


def _switch[W: DType, //](s: _Ls[W], o: OdeState[W], ws: WPtr[W], prm: WPtr[W], tab: Int, error: Scalar[W], pnorm: Scalar[W], adams_most: Int,
                          bdf_most: Int, mut newq: Int, mut rh: Scalar[W]) -> Bool:
    """The switching test of the module note after a step taken: whether the other method takes over, at the order
    `newq` with the step's factor `rh`."""
    var nq = s.nq
    var n = o.n
    var margin = onum[W, 1.2]()
    var ratio = oint[W](5)
    if s.meth == 1:
        if nq > 5:
            return False  # an order this high is not held by stability
        if not ugt(error, om(pnorm, _noise[W]())) or ueq(s.pdest, oint[W](0)):
            if not s.irflag:  # the estimates are rounding: only a step that stability cut speaks for BDF
                return False
            rh = oint[W](2)
            newq = min(nq, bdf_most)
            return True
        var own = _room(margin, error, nq + 1)
        var most = om(oint[W](2), own)
        var pdh = om(s.pdlast, s.h)
        if ugt(om(pdh, own), onum[W, 0.00001]()):
            most = oq(prm[unsafe_offset=tab + LT_SM1 + nq - 1], pdh)
        own = omin(own, most)
        if nq > bdf_most:
            newq = bdf_most
            rh = _room(margin, oq(_norm(ws, o.dd + (bdf_most + 1) * n, o.sc, n),
                                  prm[unsafe_offset=tab + LT_CM2 + bdf_most - 1]), bdf_most + 1)
        else:
            newq = nq
            rh = _room(margin, om(error, oq(prm[unsafe_offset=tab + LT_CM1 + nq - 1], prm[unsafe_offset=tab + LT_CM2 + nq - 1])), nq + 1)
        return uge(rh, om(ratio, own))
    var k = nq + 1
    var other: Scalar[W]  # Adams's error at this step
    if nq > adams_most:
        newq = adams_most
        k = adams_most + 1
        other = oq(_norm(ws, o.dd + (adams_most + 1) * n, o.sc, n), prm[unsafe_offset=tab + LT_CM1 + adams_most - 1])
    else:
        newq = nq
        other = om(error, oq(prm[unsafe_offset=tab + LT_CM2 + nq - 1], prm[unsafe_offset=tab + LT_CM1 + nq - 1]))
    rh = _room(margin, other, k)
    var most = om(oint[W](2), rh)
    var pdh = om(s.pdnorm, s.h)
    if ugt(om(pdh, rh), onum[W, 0.00001]()):
        most = oq(prm[unsafe_offset=tab + LT_SM1 + newq - 1], pdh)
    rh = omin(rh, most)
    if ult(om(rh, ratio), om(oint[W](5), _room(margin, error, nq + 1))):
        return False
    # a step so short that Adams's error is rounding stays with BDF
    var least = om(_power(omax(onum[W, 0.001](), rh), k), other)
    return ugt(least, om(pnorm, _noise[W, 1000.0]()))


def _start[F: OdeField, W: DType = DType.float32](mut o: OdeState[W], ws: WPtr[W], prm: WPtr[W], pb: Int, spec: IPtr, r_at: Int,
                                                  t_bound: Scalar[W], at: Scalar[W]):
    """DLSODA's first call: f, the weights, the first step
    h0 = min(1 / sqrt(1 / (tol w0^2) + tol |f|^2), the first time answered), w0 the larger of the two times' sizes.
    `at` (lane S5): the time to begin at, 0 for a whole integration; `t_bound` is how far the end lies from it."""
    var n = o.n
    var options = pb + 2 * n + LT_OPTIONS
    var zero = oint[W](0)
    o.t0 = zero
    o.t = at
    o.t_old = at
    o.h_prev = zero
    _rhs[F, W](o, ws, prm, pb, spec, o.y, r_at, o.f, at)
    var tol = zero
    for i in range(n):
        tol = omax(tol, prm[unsafe_offset=pb + i])
        var scale = ofma(prm[unsafe_offset=pb + i], uabs(ws[unsafe_offset=o.y + i]), prm[unsafe_offset=pb + n + i])
        ws[unsafe_offset=o.sc + i] = oq(oint[W](1), scale) if ugt(scale, zero) else zero  # (the first step refuses a 0)
    var h = o.first_step
    if not ugt(h, zero):
        var root = osqrt(omin(omax(tol, om(oint[W](100), ode_eps[W]())), onum[W, 0.001]()))
        var a = oq(oint[W](1), om(root, prm[unsafe_offset=options + LO_SCALE]))
        var b = om(root, _norm(ws, o.f, o.sc, n))
        h = omin(oq(oint[W](1), osqrt(ofma(a, a, om(b, b)))), prm[unsafe_offset=options + LO_FIRST_TIME])
    h = omin(omin(h, t_bound), o.max_step)
    for i in range(n):
        ws[unsafe_offset=o.dd + i] = ws[unsafe_offset=o.y + i]
        ws[unsafe_offset=o.dd + n + i] = om(h, ws[unsafe_offset=o.f + i])
    for i in range(2 * n, _ROWS * n):
        ws[unsafe_offset=o.dd + i] = zero
    for k in range(_LS_LEN):
        ws[unsafe_offset=o.rr + k] = zero
    ws[unsafe_offset=o.rr + _LS_H] = h
    ws[unsafe_offset=o.rr + _LS_EL0] = oint[W](1)
    ws[unsafe_offset=o.rr + _LS_CRATE] = onum[W, 0.7]()
    ws[unsafe_offset=o.rr + _LS_RMAX] = oint[W](10000)
    ws[unsafe_offset=o.rr + _LS_NQ] = oint[W](1)
    ws[unsafe_offset=o.rr + _LS_METH] = oint[W](1)
    ws[unsafe_offset=o.rr + _LS_IALTH] = oint[W](2)
    ws[unsafe_offset=o.rr + _LS_ICOUNT] = oint[W](_STEPS_BETWEEN)


def _step[F: OdeField, W: DType](mut o: OdeState[W], ws: WPtr[W], piv: IPtr, prm: WPtr[W], pb: Int, spec: IPtr, r_at: Int,
                                 t_bound: Scalar[W]) -> Int:
    """One accepted step from o.t toward t_bound or the next time of tcrit, never past it."""
    var n = o.n
    var tab = pb + 2 * n
    var options = tab + LT_OPTIONS
    var one = oint[W](1)
    var zero = oint[W](0)
    var s = _Ls[W](ws, o.rr)
    var at = o.t
    var least = prm[unsafe_offset=options + LO_MIN_STEP]
    var adams_most = ocount[W](prm[unsafe_offset=options + LO_ADAMS_ORDER])
    var bdf_most = ocount[W](prm[unsafe_offset=options + LO_BDF_ORDER])
    var steps = ocount[W](prm[unsafe_offset=options + LO_MOST_STEPS])
    if steps > 0 and s.since >= steps:
        return LSODA_EXCESS
    var bound = t_bound
    for k in range(ocount[W](prm[unsafe_offset=options + LO_CRITICAL])):  # small-loop(the few times of tcrit, ascending)
        if ugt(prm[unsafe_offset=options + LO_TIMES + k], at):
            bound = omin(bound, prm[unsafe_offset=options + LO_TIMES + k])
            break
    for i in range(n):
        var scale = ofma(prm[unsafe_offset=pb + i], uabs(ws[unsafe_offset=o.dd + i]), prm[unsafe_offset=pb + n + i])
        if not ugt(scale, zero):
            return LSODA_NO_SCALE
        ws[unsafe_offset=o.sc + i] = oq(one, scale)
    if s.switched:
        s.switched = False
        s.ipup = s.meth == 2
        _formula(s, prm, tab)
        s.ialth = s.nq + 1
    var most = adams_most if s.meth == 1 else bdf_most
    var gap = os(bound, at)
    if ugt(s.h, gap):
        _rescale(s, o, ws, prm, tab, oq(gap, s.h))
    var near = om(om(oint[W](4), ode_eps[W]()), bound)
    var failures = 0  # of the error test, then of the corrector
    var lost = 0
    while True:  # driver-loop: over the trials of one step
        if ugt(uabs(os(s.rc, one)), onum[W, 0.3]()) or s.nst >= s.nslp + _STEPS_BETWEEN:
            s.ipup = s.meth == 2
        var t = oa(at, s.h)
        if not ugt(os(bound, t), near):
            t = bound
        if not ugt(t, at):
            return PK_ODE_TOO_SMALL
        _pascal(ws, o, s.nq, False)
        var pnorm = _norm(ws, o.dd, o.sc, n)
        var error = _correct[F, W](s, o, ws, piv, prm, pb, spec, r_at, tab, options, t, pnorm)
        if ule(error, one) and uge(error, zero):
            s.hu = s.h
            s.nqu = s.nq
            s.mused = s.meth
            s.nst += 1
            s.since += 1
            var row = tab + _row(s.meth, s.nq)
            for j in range(s.nq + 1):
                var l = prm[unsafe_offset=row + j]
                for i in range(n):
                    ws[unsafe_offset=o.dd + j * n + i] = ofma(l, ws[unsafe_offset=o.er + i], ws[unsafe_offset=o.dd + j * n + i])
            s.icount -= 1
            if s.icount < 0:
                var newq = s.nq
                var rh = one
                s.switched = _switch(s, o, ws, prm, tab, error, pnorm, adams_most, bdf_most, newq, rh)
                if s.switched:
                    s.meth = 3 - s.meth
                    s.nq = newq
                    s.icount = _STEPS_BETWEEN
                    s.pdlast = zero
                    s.tsw = t
                    _rescale(s, o, ws, prm, tab, omax(rh, oq(least, s.h)))
                    s.rmax = oint[W](10)
            if not s.switched:
                s.ialth -= 1
                if s.ialth == 0:
                    if _select(s, o, ws, prm, tab, error, 0, most):
                        if s.newq != s.nq:
                            s.nq = s.newq
                            _formula(s, prm, tab)
                        _rescale(s, o, ws, prm, tab, omax(s.rh, oq(least, s.h)))
                        s.rmax = oint[W](10)
                    else:
                        s.ialth = 3
                elif s.ialth == 1 and s.nq < most:
                    for i in range(n):
                        ws[unsafe_offset=o.dd + most * n + i] = ws[unsafe_offset=o.er + i]
            for i in range(n):
                if not ofinite(ws[unsafe_offset=o.dd + i]):
                    return PK_ODE_NONFINITE
                ws[unsafe_offset=o.y + i] = ws[unsafe_offset=o.dd + i]
            o.t_old = at
            o.t = t
            o.h_prev = s.hu
            s.keep(ws, o.rr)
            return PK_ODE_OK
        _pascal(ws, o, s.nq, True)
        s.rmax = oint[W](2)
        if ule(s.h, om(least, onum[W, 1.00001]())):
            return PK_ODE_TOO_SMALL
        if ult(error, zero):  # the corrector did not converge
            lost += 1
            if lost == _MOST_FAILURES:
                return PK_ODE_TOO_SMALL
            s.ipup = s.meth == 2
            _rescale(s, o, ws, prm, tab, omax(onum[W, 0.25](), oq(least, s.h)))
            continue
        failures += 1
        if failures >= 3:  # the history is not to be trusted: begin again from y and f at order 1
            if failures == _MOST_FAILURES:
                return PK_ODE_TOO_SMALL
            s.h = om(s.h, omax(onum[W, 0.1](), oq(least, s.h)))
            _rhs[F, W](o, ws, prm, pb, spec, o.dd, r_at, o.f, at)
            for i in range(n):
                ws[unsafe_offset=o.dd + n + i] = om(s.h, ws[unsafe_offset=o.f + i])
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
        _rescale(s, o, ws, prm, tab, omax(s.rh, oq(least, s.h)))
    return PK_ODE_TOO_SMALL  # not reached: the loop returns


def _dense[W: DType, //](o: OdeState[W], ws: WPtr[W], tl: Scalar[W], dst: WPtr[W], db: Int):
    """The last step's polynomial at tl, of the order of that step. The history is scaled with the step to try next,
    but for the rows past the next order, which still have the last step's."""
    var h = ws[unsafe_offset=o.rr + _LS_H]
    var x = oq(os(tl, o.t), h)
    var again = oq(h, ws[unsafe_offset=o.rr + _LS_HU])
    var scaled = ocount[W](ws[unsafe_offset=o.rr + _LS_NQ])
    var top = ocount[W](ws[unsafe_offset=o.rr + _LS_NQU])
    for i in range(o.n):
        dst[unsafe_offset=db + i] = oint[W](0)
    for j in range(top, -1, -1):
        var r = oint[W](1)
        if j > scaled:
            for _ in range(j):
                r = om(r, again)
        for i in range(o.n):
            dst[unsafe_offset=db + i] = ofma(dst[unsafe_offset=db + i], x, om(r, ws[unsafe_offset=o.dd + j * o.n + i]))


def lsoda_step_rows[W: DType, //](o: OdeState[W], ws: WPtr[W], dst: WPtr[W], h: WPtr[W]) -> Int:
    """`_dense`'s polynomial in powers of (tl - o.t) / h: its rows of n words from c_0 on, and h; how many follow c_0."""
    h[unsafe_offset=0] = ws[unsafe_offset=o.rr + _LS_H]
    var again = oq(h[unsafe_offset=0], ws[unsafe_offset=o.rr + _LS_HU])
    var scaled = ocount[W](ws[unsafe_offset=o.rr + _LS_NQ])
    var top = ocount[W](ws[unsafe_offset=o.rr + _LS_NQU])
    for j in range(top + 1):
        var r = oint[W](1)
        if j > scaled:
            for _ in range(j):
                r = om(r, again)
        for i in range(o.n):
            dst[unsafe_offset=j * o.n + i] = om(r, ws[unsafe_offset=o.dd + j * o.n + i])
    return top


comptime LSODA_NOTES = 8  # hu, tcur (the time since t0), tsw (the same), nst, nfe, nje, nqu, mused


@always_inline
def lsoda_answered[W: DType, //](o: OdeState[W], ws: WPtr[W], notes: WPtr[W], wanted: Bool):
    """A time was answered: mxstep counts from here; with `wanted`, odeint's infodict of it."""
    ws[unsafe_offset=o.rr + _LS_SINCE] = stepper_int[W](0)
    if not wanted:
        return
    notes[unsafe_offset=0] = ws[unsafe_offset=o.rr + _LS_HU]
    notes[unsafe_offset=1] = o.t
    notes[unsafe_offset=2] = ws[unsafe_offset=o.rr + _LS_TSW]
    notes[unsafe_offset=3] = oint[W](word_int(ws[unsafe_offset=o.rr + _LS_NST]))
    notes[unsafe_offset=4] = oint[W](o.nfev)
    notes[unsafe_offset=5] = oint[W](o.njev)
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
def ivs_layout[M: Int, W: DType = DType.float32](n: Int, wb: Int, pivb: Int, rtol: Scalar[W], max_step: Scalar[W],
                                                 first_step: Scalar[W]) -> OdeState[W]:
    comptime if M == IVP_METHOD_LSODA or M == IVP_METHOD_VODE:  # (one layout, their own words behind it)
        var o = pk_ode_layout[W](M, n, wb, pivb, rtol, oint[W](0), max_step, first_step, 0)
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
        return ode_layout[M, W](n, wb, pivb, rtol, max_step, first_step)


@always_inline
def ivs_start[F: OdeField, M: Int, W: DType = DType.float32](mut o: OdeState[W], ws: WPtr[W], prm: WPtr[W], pb: Int, spec: IPtr, r_at: Int,
                                                             t_bound: Scalar[W]):
    comptime if M == IVP_METHOD_LSODA:
        _start[F, W](o, ws, prm, pb, spec, r_at, t_bound, oint[W](0))
    elif M == IVP_METHOD_VODE:
        vode_start[F, W](o, ws, prm, pb, spec, r_at)
    else:
        ode_start[F, M, W](o, ws, prm, pb, spec, r_at, t_bound)


@always_inline
def ivs_step[F: OdeField, M: Int, W: DType = DType.float32](mut o: OdeState[W], ws: WPtr[W], piv: IPtr, prm: WPtr[W], pb: Int, spec: IPtr,
                                                            r_at: Int, t_bound: Scalar[W]) -> Int:
    comptime if M == IVP_METHOD_LSODA:
        return _step[F, W](o, ws, piv, prm, pb, spec, r_at, t_bound)
    elif M == IVP_METHOD_VODE:
        return vode_step[F, W](o, ws, piv, prm, pb, spec, r_at)
    else:
        return ode_step[F, M, W](o, ws, piv, prm, pb, spec, r_at, t_bound)


@always_inline
def ivs_eval[M: Int, W: DType = DType.float32](o: OdeState[W], ws: WPtr[W], prm: WPtr[W], pb: Int, tl: Scalar[W], dst: WPtr[W], db: Int):
    comptime if M == IVP_METHOD_LSODA:
        if ueq(tl, o.t):
            for i in range(o.n):
                dst[unsafe_offset=db + i] = ws[unsafe_offset=o.y + i]
            return
        _dense(o, ws, tl, dst, db)
    elif M == IVP_METHOD_VODE:
        vode_dense(o, ws, tl, dst, db)
    else:
        ode_eval[M, W](o, ws, prm, pb, tl, dst, db)
