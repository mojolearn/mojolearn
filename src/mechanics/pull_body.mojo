# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE GRADIENT OF ONE TRAJECTORY: the steps `mech_solve` took, the last one first, each by its exact derivative (docs/families/mechanics.md).

Every step is an invertible map, so one walk serves both adjoints: a kick and a drift are undone by the same kick and drift with the sign
turned, a midpoint substep by the substep of length -g. They differ in the states it starts a step back from:
  'discrete'     the kept state at the start of every step (of every substep of an implicit method), so an undoing's rounding never leaves its step
  'reversible'   nothing is kept: the undone states, which begin again at each answered one. Undoing in rounded numbers is not exact: the walk is along
                 a trajectory that leaves the one that was solved by rounding, which a chaotic system multiplies with time.

With lq, lp the gradients in q and p and F = -dV/dq:
  p' = p + w F(q)        lq -= w V''(q) lp;   args -= w d(lp . dV/dq)/dargs
  q' = q + w dT/dp(p)    lp += w T''(p) lq;   args += w d(lq . dT/dp)/dargs
  y' = y + g J grad H(m), m = (y + y') / 2:   (I - (g / 2) J H''(m))^T u = g l,   l += H''(m) (J^T u),   args += d((J^T u) . grad H)/dargs
each a Hessian product of the evaluator, whose direction stands at q and p and whose answer holds args' part beside the state's. The last kick of a
step and the first of the one after it read the same q and, where no gradient enters between them, the same lp: one evaluation and one product
serve both (W_PENDING).

THE WORD W (lane w1465, 2027-01-02) is the solve's: float32, or a float64 as its 64 bits (pkpd/width_steps.mojo), as mechanics/step_body.mojo's.
One thread; the caller's words only; no allocation, no state."""
from core.width_words import ueq, unan, uneg
from mechanics.step_body import EnergyFlow, mech_time, mech_zero, midpoint_field, midpoint_inverted, midpoint_solved
from mechanics.words import (
    HD_DONE, HD_FAILED, HD_PULLED, HI_HELD, HI_INSIDE, HI_INTERVAL, HI_STATE, HI_TAKEN, HP_AT_DIR, HP_AT_INV, HP_AT_LAM, HP_AT_MID, HP_AT_PROD, HP_AT_RES,
    HP_AT_SCR, HP_AT_THETA, HP_AT_WORK, HP_AT_Y, HP_AT_Z, HP_INTERVALS, HP_K, HP_LAUNCH, HP_N, HP_REVERSIBLE, HP_SLOTS, HP_STAGES, HP_STEP, HP_T, HP_TABLE,
    HP_V, W_FACTORED, W_PENDING, hp, hp_steps, hp_work,
)
from pkpd.bodies import IPtr
from pkpd.width_steps import WPtr, oa, ofma, om, onum, os
from usermodel.eval import um_hessian_product


@always_inline
def _product[W: DType, //](prm: WPtr[W], spec: IPtr, ws: WPtr[W], plan_at: Int, work_at: Int):
    """HP_AT_PROD = the Hessian of the plan's value, at the point the scratch was evaluated at, times HP_AT_DIR."""
    um_hessian_product[W](prm.unsafe_offset(plan_at), ws.unsafe_offset(hp(spec, HP_AT_SCR)), ws.unsafe_offset(work_at),
                          ws.unsafe_offset(hp(spec, HP_AT_DIR)), ws.unsafe_offset(hp(spec, HP_AT_PROD)))


@always_inline
def _added[W: DType, //](ws: WPtr[W], src: Int, dst: Int, count: Int, w: Scalar[W]):
    for e in range(count):
        ws[unsafe_offset=dst + e] = ofma(w, ws[unsafe_offset=src + e], ws[unsafe_offset=dst + e])


def _kick_back[W: DType, //](prm: WPtr[W], spec: IPtr, ws: WPtr[W], w: Scalar[W]):
    """A kick of length w at the q the scratch was evaluated at, transposed."""
    var n = hp(spec, HP_N)
    var dir = hp(spec, HP_AT_DIR)
    var prod = hp(spec, HP_AT_PROD)
    var lam = hp(spec, HP_AT_LAM)
    for i in range(n):
        ws[unsafe_offset=dir + 1 + i] = ws[unsafe_offset=lam + n + i]
    _product(prm, spec, ws, hp(spec, HP_V), hp_work(spec, 0))
    mech_zero(ws, dir + 1, n)
    _added(ws, prod + 1, lam, n, uneg(w))
    _added(ws, prod + 1 + 2 * n, hp(spec, HP_AT_THETA), hp(spec, HP_K), uneg(w))


def _split_back[W: DType, //](mut flow: EnergyFlow[W], prm: WPtr[W], spec: IPtr, ws: WPtr[W], iw: IPtr, t: Scalar[W], end: Scalar[W], h: Scalar[W],
                              start: WPtr[W], known: Bool, enters: Bool = False):
    """A step of an explicit method backward; `start`: the state it began at, where it is `known`. `enters`, read by a float64 step alone: another
    gradient enters there, so the first kick's share goes in before it and does not wait for the step before (`mech_pull`)."""
    var n = hp(spec, HP_N)
    var s = hp(spec, HP_STAGES)
    var kicks = prm.unsafe_offset(hp(spec, HP_TABLE))
    var drifts = kicks.unsafe_offset(s + 1)
    var kick_times = drifts.unsafe_offset(s)
    var drift_times = kick_times.unsafe_offset(s + 1)
    var y = hp(spec, HP_AT_Y)
    var dir = hp(spec, HP_AT_DIR)
    var prod = hp(spec, HP_AT_PROD)
    var lam = hp(spec, HP_AT_LAM)
    var none = onum[W, 0.0]()
    var turn = s
    while turn >= 0:  # small-loop(a method's stages, the last first)
        var j = turn
        turn -= 1
        var w = om(kicks[unsafe_offset=j], h)
        if j == 0 and known:
            for i in range(n):
                ws[unsafe_offset=y + i] = start[unsafe_offset=i]
        if not ueq(w, none):
            if j < s or Int(iw[unsafe_offset=HI_HELD]) == 0:
                flow.kick_time = end if j == s else (ofma(kick_times[unsafe_offset=j], h, t) if j > 0 else t)
                flow.force()
            flow.kick(uneg(w))
        # (what is pending is of this q: of a method without a last kick the scratch is its evaluation still)
        var share = oa(w, ws[unsafe_offset=W_PENDING])
        var lands = j > 0  # (the first kick's share is left pending)
        comptime if W == DType.uint64:
            lands = lands or enters
        if lands:
            if not ueq(share, none):
                _kick_back(prm, spec, ws, share)
            share = none
        ws[unsafe_offset=W_PENDING] = share
        if j == 0:
            iw[unsafe_offset=HI_HELD] = Int32(0) if ueq(w, none) else Int32(1)
            if known:
                for i in range(n):
                    ws[unsafe_offset=y + n + i] = start[unsafe_offset=n + i]
            return
        var b = om(drifts[unsafe_offset=j - 1], h)
        flow.drift_time = ofma(drift_times[unsafe_offset=j - 1], h, t)
        var v = flow.velocity()
        for i in range(n):
            ws[unsafe_offset=dir + 1 + n + i] = ws[unsafe_offset=lam + i]
            ws[unsafe_offset=y + i] = ofma(uneg(b), v[unsafe_offset=i], ws[unsafe_offset=y + i])
        _product(prm, spec, ws, hp(spec, HP_T), hp_work(spec, 1))
        mech_zero(ws, dir + 1 + n, n)
        _added(ws, prod + 1 + n, lam + n, n, b)
        _added(ws, prod + 1 + 2 * n, hp(spec, HP_AT_THETA), hp(spec, HP_K), b)


def _midpoint_back[W: DType, //](prm: WPtr[W], spec: IPtr, ws: WPtr[W], iw: IPtr, t: Scalar[W], h: Scalar[W], start: WPtr[W], known: Bool) -> Bool:
    """A step of the implicit midpoint rule backward. `start`: with the discrete adjoint the states before each substep; else the state the step
    began at, where it is `known`. False: an undoing did not come to an end, or a matrix has no inverse."""
    var n = hp(spec, HP_N)
    var both = 2 * n
    var s = hp(spec, HP_STAGES)
    var shares = prm.unsafe_offset(hp(spec, HP_TABLE))
    var y = hp(spec, HP_AT_Y)
    var z = hp(spec, HP_AT_Z)
    var mid = hp(spec, HP_AT_MID)
    var inv = hp(spec, HP_AT_INV)
    var res = hp(spec, HP_AT_RES)
    var dir = hp(spec, HP_AT_DIR)
    var prod = hp(spec, HP_AT_PROD)
    var lam = hp(spec, HP_AT_LAM)
    var undone = hp(spec, HP_REVERSIBLE) != 0
    var turn = s - 1
    while turn >= 0:  # small-loop(a method's substeps, the last first)
        var j = turn
        turn -= 1
        var g = om(shares[unsafe_offset=j], h)
        var at = ofma(shares[unsafe_offset=s + j], h, t)
        if undone:
            if not midpoint_solved(prm, spec, ws, iw, at, uneg(g)):
                return False
            for i in range(both):
                ws[unsafe_offset=y + i] = ofma(onum[W, 2.0](), ws[unsafe_offset=z + i], ws[unsafe_offset=y + i])
            if j == 0 and known:
                for i in range(both):
                    ws[unsafe_offset=y + i] = start[unsafe_offset=i]
        else:
            for i in range(both):
                var first = start[unsafe_offset=j * both + i]
                ws[unsafe_offset=mid + i] = ofma(onum[W, 0.5](), os(ws[unsafe_offset=y + i], first), first)
                ws[unsafe_offset=y + i] = first
        midpoint_field(prm, spec, ws, at)
        ws[unsafe_offset=W_FACTORED] = onum[W, 0.0]()  # (the inverse below is of g, an undoing's of -g)
        if not midpoint_inverted(prm, spec, ws, iw, g):
            return False
        for i in range(both):  # u = g A^-T l
            var acc = onum[W, 0.0]()
            for k in range(both):
                acc = ofma(ws[unsafe_offset=inv + k + i * both], ws[unsafe_offset=lam + k], acc)
            ws[unsafe_offset=res + i] = om(g, acc)
        for i in range(n):  # J^T u
            ws[unsafe_offset=dir + 1 + i] = uneg(ws[unsafe_offset=res + n + i])
            ws[unsafe_offset=dir + 1 + n + i] = ws[unsafe_offset=res + i]
        _product(prm, spec, ws, hp(spec, HP_V), hp(spec, HP_AT_WORK))
        mech_zero(ws, dir + 1, both)
        _added(ws, prod + 1, lam, both, onum[W, 1.0]())
        _added(ws, prod + 1 + both, hp(spec, HP_AT_THETA), hp(spec, HP_K), onum[W, 1.0]())
    return True


def mech_pull[IMPLICIT: Bool, W: DType = DType.float32](
    given: WPtr[W], y_bar: WPtr[W], args_bar: WPtr[W], prm: WPtr[W], spec: IPtr, ws: WPtr[W], iw: IPtr, past: WPtr[W], start: Bool):
    """The next HP_LAUNCH steps backward of a trajectory that `mech_solve` ended. `given`: the gradient in its states at the times of the answer, a
    row a time; y_bar (2 n) and args_bar its answers; `past`: the kept rows, or its states at the times of the answer. A trajectory that
    failed has no gradient: NaN."""
    var n = hp(spec, HP_N)
    var both = 2 * n
    var k = hp(spec, HP_K)
    var lam = hp(spec, HP_AT_LAM)
    var theta = hp(spec, HP_AT_THETA)
    var undone = hp(spec, HP_REVERSIBLE) != 0
    var rows = hp(spec, HP_STAGES) if IMPLICIT else 1
    if start:
        if Int(iw[unsafe_offset=HI_STATE]) == HD_FAILED:
            _no_gradient(y_bar, args_bar, both, k)
            return
        var intervals = hp(spec, HP_INTERVALS)
        for i in range(both):
            ws[unsafe_offset=lam + i] = given[unsafe_offset=intervals * both + i]
        mech_zero(ws, theta, k)
        mech_zero(ws, hp(spec, HP_AT_DIR), 1 + both + k)
        comptime if not IMPLICIT:  # (what a part's plan does not write is read as 0: mechanics/words.mojo `hp_work`)
            mech_zero(ws, hp(spec, HP_AT_WORK), 4 * hp(spec, HP_SLOTS))
        ws[unsafe_offset=W_PENDING] = onum[W, 0.0]()
        iw[unsafe_offset=HI_HELD] = Int32(0)
        iw[unsafe_offset=HI_INTERVAL] = Int32(intervals - 1)
        iw[unsafe_offset=HI_INSIDE] = Int32(hp_steps(spec, intervals - 1)) if intervals > 0 else Int32(0)
    if Int(iw[unsafe_offset=HI_STATE]) != HD_DONE:
        return
    var interval = Int(iw[unsafe_offset=HI_INTERVAL])
    var inside = Int(iw[unsafe_offset=HI_INSIDE])
    var taken = Int(iw[unsafe_offset=HI_TAKEN])
    var flow = EnergyFlow[W](prm, spec, ws)  # (read by the explicit methods)
    for _ in range(hp(spec, HP_LAUNCH)):  # driver-loop: over the steps of one launch
        if interval < 0:
            break
        taken -= 1
        inside -= 1
        var h = prm[unsafe_offset=hp(spec, HP_STEP) + interval]
        var t = mech_time(prm, spec, interval, inside)
        var known = not undone or inside == 0
        var own = past.unsafe_offset(interval * both if undone else taken * rows * both)
        comptime if IMPLICIT:
            if not _midpoint_back(prm, spec, ws, iw, t, h, own, known):
                _no_gradient(y_bar, args_bar, both, k)
                iw[unsafe_offset=HI_STATE] = Int32(HD_FAILED)
                return
        elif W == DType.uint64:  # (a float64 kernel holds the kick's transpose at one site, in the step: Apple's kernels have a size limit)
            _split_back(flow, prm, spec, ws, iw, t, mech_time(prm, spec, interval, inside + 1), h, own, known, inside == 0)
        else:
            _split_back(flow, prm, spec, ws, iw, t, mech_time(prm, spec, interval, inside + 1), h, own, known)
        if inside > 0:
            continue
        comptime if not IMPLICIT and W == DType.float32:
            if not ueq(ws[unsafe_offset=W_PENDING], onum[W, 0.0]()):  # (before another gradient enters)
                _kick_back(prm, spec, ws, ws[unsafe_offset=W_PENDING])
                ws[unsafe_offset=W_PENDING] = onum[W, 0.0]()
        for i in range(both):
            ws[unsafe_offset=lam + i] = oa(ws[unsafe_offset=lam + i], given[unsafe_offset=interval * both + i])
        interval -= 1
        if interval >= 0:
            inside = hp_steps(spec, interval)
    iw[unsafe_offset=HI_INTERVAL] = Int32(interval)
    iw[unsafe_offset=HI_INSIDE] = Int32(inside)
    iw[unsafe_offset=HI_TAKEN] = Int32(taken)
    if interval >= 0:
        return
    for i in range(both):
        y_bar[unsafe_offset=i] = ws[unsafe_offset=lam + i]
    for e in range(k):
        args_bar[unsafe_offset=e] = ws[unsafe_offset=theta + e]
    iw[unsafe_offset=HI_STATE] = Int32(HD_PULLED)


@always_inline
def _no_gradient[W: DType, //](y_bar: WPtr[W], args_bar: WPtr[W], both: Int, k: Int):
    for i in range(both):
        y_bar[unsafe_offset=i] = unan[W]()
    for e in range(k):
        args_bar[unsafe_offset=e] = unan[W]()
