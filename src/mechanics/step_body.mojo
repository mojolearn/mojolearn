# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE TRAJECTORY of q' = dH/dp, p' = -dH/dq forward: what a device thread or an item of a host task runs, HP_LAUNCH steps a launch. Where a
launch ends changes no word: a trajectory's state lies in its own workspace and ints.

THE EXPLICIT METHODS, H = T(p, t) + V(q, t). A step of h is the kicks a_0 .. a_s with a drift before each but the first (core/split_flow.mojo):
    p + a_0 h F;  q + b_j h dT/dp,  p + a_j h F,  j = 1 .. s,   F = -dV/dq
Time is two clocks: V is read at the time the drifts have come to and T at that of the kicks, which is the splitting of the system that has the
time as a coordinate of its own, so the order stands where H depends on time. The force of the last kick is that of the next step's first one
and is not evaluated again.

THE IMPLICIT MIDPOINT RULE, any H. y' = y + g J grad H(m), m = (y + y') / 2. The unknown is z = m - y = (g / 2) J grad H(y + z), found by Newton's
iteration from the field of the substep before; its matrix I - (g / 2) J H''(m) is made from 2 n Hessian products, inverted once and kept while the
iteration contracts by 4 a turn with it. The iteration ends where a turn moves m by at most the caller's `tol` of its largest number, or, where the turns
no longer contract, by _ROUNDED of it: there the turns are made of rounding. The step is symplectic to that tolerance and no further.

The gradients of the energy are the evaluator's reverse sweep and its Hessian products (usermodel/eval.mojo). THE WORD W (lane S10c, 2027-01-01):
float32, or a float64 as its 64 bits (pkpd/width_steps.mojo). No allocation, no state."""
from core.lu_inverse import lu_inverse
from core.split_flow import SplitFlow, split_stage
from core.width_words import uabs, ueq, ugt, ule, unan, uneg
from mechanics.words import (
    HC_T0, HC_TOL, HD_DONE, HD_FAILED, HD_RUNNING, HI_HELD, HI_INSIDE, HI_INTERVAL, HI_LEN, HI_STATE, HI_TAKEN, HP_AT_DIR, HP_AT_HELD, HP_AT_INV, HP_AT_MAT,
    HP_AT_MID, HP_AT_PROD, HP_AT_RES, HP_AT_SCR, HP_AT_WORK, HP_AT_Y, HP_AT_Z, HP_INTERVALS, HP_K, HP_KEEP, HP_LAUNCH, HP_N, HP_SINCE, HP_SLOTS,
    HP_STAGES, HP_STEP, HP_T, HP_TABLE, HP_TURNS, HP_V, W_FACTORED, W_PENDING, hp, hp_steps,
)
from pkpd.bodies import IPtr
from pkpd.implicit_coefficients import ode_eps
from pkpd.width_steps import WPtr, oa, ofinite, ofma, oint, om, omax, onum, os
from usermodel.eval import um_forward, um_hessian_product, um_swept_back

#: a pointer held in a struct's field, which cannot expose AnyOrigin (AGENTS.md part 6)
comptime MechPtr[W: DType] = MutPointer[Scalar[W], MutUntrackedOrigin]


@always_inline
def _rounded[W: DType]() -> Scalar[W]:
    """The share of the middle by which a turn that no longer contracts may move it and end the iteration, whatever `tol` is: 100 of the word's
    spacings, the smallest relative tolerance solve_ivp takes."""
    return om(oint[W](100), ode_eps[W]())


@always_inline
def mech_zero[W: DType, //](ws: WPtr[W], at: Int, count: Int):
    for e in range(count):
        ws[unsafe_offset=at + e] = onum[W, 0.0]()


@always_inline
def mech_gradient[W: DType, //](plan: WPtr[W], scr: WPtr[W], slots: Int) -> WPtr[W]:
    """The energy's gradient at the inputs that stand in `scr`, by the inputs' own places: one forward and one reverse sweep."""
    um_forward[W](plan, scr)
    _ = um_swept_back[W](plan, scr, 0)
    return scr.unsafe_offset(slots)


@always_inline
def mech_time[W: DType, //](prm: WPtr[W], spec: IPtr, interval: Int, step: Int) -> Scalar[W]:
    """The time since the start after `step` steps of an interval: the last one's end is the answer's own time."""
    var since = prm.unsafe_offset(hp(spec, HP_SINCE) + interval)
    if step == 0:
        return since[unsafe_offset=0]
    if step == hp_steps(spec, interval):
        return since[unsafe_offset=1]
    return ofma(oint[W](step), prm[unsafe_offset=hp(spec, HP_STEP) + interval], since[unsafe_offset=0])


struct EnergyFlow[E: DType](SplitFlow):
    """The two flows of a caller's separable energy over a trajectory's workspace, in the word E. `kick_time` and `drift_time`: the times since the
    start the next force and the next drift are read at."""

    comptime W = Self.E

    var prm: MechPtr[Self.E]
    var ws: MechPtr[Self.E]
    var v_plan: Int
    var t_plan: Int
    var n: Int
    var y: Int
    var held: Int
    var scr: Int
    var slots: Int
    var kick_time: Scalar[Self.E]
    var drift_time: Scalar[Self.E]

    @always_inline
    def __init__(out self, prm: WPtr[Self.E], spec: IPtr, ws: WPtr[Self.E]):
        self.prm = prm.unsafe_origin_cast[MutUntrackedOrigin]()
        self.ws = ws.unsafe_origin_cast[MutUntrackedOrigin]()
        self.v_plan = hp(spec, HP_V)
        self.t_plan = hp(spec, HP_T)
        self.n = hp(spec, HP_N)
        self.y = hp(spec, HP_AT_Y)
        self.held = hp(spec, HP_AT_HELD)
        self.scr = hp(spec, HP_AT_SCR)
        self.slots = hp(spec, HP_SLOTS)
        self.kick_time = oint[Self.E](0)
        self.drift_time = oint[Self.E](0)

    @always_inline
    def kick(mut self, h: Scalar[Self.E]):
        var p = self.y + self.n
        for i in range(self.n):
            self.ws[unsafe_offset=p + i] = ofma(h, self.ws[unsafe_offset=self.held + i], self.ws[unsafe_offset=p + i])

    @always_inline
    def velocity(mut self) -> WPtr[Self.E]:
        """dT/dp at p, n numbers; the scratch is its evaluation."""
        var prm = self.prm.unsafe_origin_cast[MutAnyOrigin]()
        var ws = self.ws.unsafe_origin_cast[MutAnyOrigin]()
        var scr = ws.unsafe_offset(self.scr)
        scr[unsafe_offset=0] = oa(prm[unsafe_offset=HC_T0], self.drift_time)
        for i in range(self.n):
            scr[unsafe_offset=1 + self.n + i] = ws[unsafe_offset=self.y + self.n + i]
        return mech_gradient(prm.unsafe_offset(self.t_plan), scr, self.slots).unsafe_offset(1 + self.n)

    @always_inline
    def drift(mut self, h: Scalar[Self.E]):
        var v = self.velocity()
        for i in range(self.n):
            self.ws[unsafe_offset=self.y + i] = ofma(h, v[unsafe_offset=i], self.ws[unsafe_offset=self.y + i])

    @always_inline
    def force(mut self):
        """-dV/dq at q into HP_AT_HELD; the scratch is its evaluation."""
        var prm = self.prm.unsafe_origin_cast[MutAnyOrigin]()
        var ws = self.ws.unsafe_origin_cast[MutAnyOrigin]()
        var scr = ws.unsafe_offset(self.scr)
        scr[unsafe_offset=0] = oa(prm[unsafe_offset=HC_T0], self.kick_time)
        for i in range(self.n):
            scr[unsafe_offset=1 + i] = ws[unsafe_offset=self.y + i]
        var g = mech_gradient(prm.unsafe_offset(self.v_plan), scr, self.slots).unsafe_offset(1)
        for i in range(self.n):
            ws[unsafe_offset=self.held + i] = uneg(g[unsafe_offset=i])


def mech_split_step[W: DType, //](mut flow: EnergyFlow[W], prm: WPtr[W], spec: IPtr, iw: IPtr, t: Scalar[W], end: Scalar[W], h: Scalar[W]):
    """One step of an explicit method from the time t to `end`."""
    var s = hp(spec, HP_STAGES)
    var kicks = prm.unsafe_offset(hp(spec, HP_TABLE))
    var drifts = kicks.unsafe_offset(s + 1)
    var kick_times = drifts.unsafe_offset(s)
    var drift_times = kick_times.unsafe_offset(s + 1)
    if not ueq(kicks[unsafe_offset=0], oint[W](0)):
        if Int(iw[unsafe_offset=HI_HELD]) == 0:
            flow.kick_time = t
            flow.force()
        flow.kick(om(kicks[unsafe_offset=0], h))
    for j in range(1, s + 1):  # small-loop(a method's stages)
        flow.drift_time = ofma(drift_times[unsafe_offset=j - 1], h, t)
        flow.kick_time = end if j == s else ofma(kick_times[unsafe_offset=j], h, t)
        split_stage(flow, om(drifts[unsafe_offset=j - 1], h), om(kicks[unsafe_offset=j], h))
    iw[unsafe_offset=HI_HELD] = Int32(1)  # (of a method without a last kick too: the next step's first one reads it)


# ---------------------------------------------------------------- the implicit midpoint rule
@always_inline
def midpoint_field[W: DType, //](prm: WPtr[W], spec: IPtr, ws: WPtr[W], t: Scalar[W]):
    """J grad H at the state in HP_AT_MID and the time t since the start, into HP_AT_HELD; the scratch is its evaluation."""
    var n = hp(spec, HP_N)
    var mid = hp(spec, HP_AT_MID)
    var held = hp(spec, HP_AT_HELD)
    var scr = ws.unsafe_offset(hp(spec, HP_AT_SCR))
    scr[unsafe_offset=0] = oa(prm[unsafe_offset=HC_T0], t)
    for i in range(2 * n):
        scr[unsafe_offset=1 + i] = ws[unsafe_offset=mid + i]
    var g = mech_gradient(prm.unsafe_offset(hp(spec, HP_V)), scr, hp(spec, HP_SLOTS)).unsafe_offset(1)
    for i in range(n):
        ws[unsafe_offset=held + i] = g[unsafe_offset=n + i]
        ws[unsafe_offset=held + n + i] = uneg(g[unsafe_offset=i])


def midpoint_inverted[W: DType, //](prm: WPtr[W], spec: IPtr, ws: WPtr[W], iw: IPtr, g: Scalar[W]) -> Bool:
    """(I - (g / 2) J H'')^-1 at the point the scratch was evaluated at, into HP_AT_INV, by columns. False: it has none."""
    var n = hp(spec, HP_N)
    var both = 2 * n
    var mat = hp(spec, HP_AT_MAT)
    var dir = hp(spec, HP_AT_DIR)
    var prod = hp(spec, HP_AT_PROD)
    var half = om(onum[W, 0.5](), g)
    mech_zero(ws, dir, 1 + both + hp(spec, HP_K))
    for j in range(both):  # small-loop(the matrix' columns, a Hessian product each)
        ws[unsafe_offset=dir + 1 + j] = oint[W](1)
        um_hessian_product[W](prm.unsafe_offset(hp(spec, HP_V)), ws.unsafe_offset(hp(spec, HP_AT_SCR)), ws.unsafe_offset(hp(spec, HP_AT_WORK)),
                              ws.unsafe_offset(dir), ws.unsafe_offset(prod))
        ws[unsafe_offset=dir + 1 + j] = oint[W](0)
        for i in range(n):
            ws[unsafe_offset=mat + i + j * both] = uneg(om(half, ws[unsafe_offset=prod + 1 + n + i]))
            ws[unsafe_offset=mat + n + i + j * both] = om(half, ws[unsafe_offset=prod + 1 + i])
        ws[unsafe_offset=mat + j + j * both] = oa(ws[unsafe_offset=mat + j + j * both], oint[W](1))
    return lu_inverse(ws, mat, ws, hp(spec, HP_AT_INV), both, iw, HI_LEN) == Int32(0)


def midpoint_solved[W: DType, //](prm: WPtr[W], spec: IPtr, ws: WPtr[W], iw: IPtr, t: Scalar[W], g: Scalar[W]) -> Bool:
    """The middle of the substep of length g from HP_AT_Y, at the time t since the start: HP_AT_Z its distance from the state and HP_AT_MID it.
    False: the iteration did not end, or a number is no longer finite."""
    var both = 2 * hp(spec, HP_N)
    var y = hp(spec, HP_AT_Y)
    var held = hp(spec, HP_AT_HELD)
    var mid = hp(spec, HP_AT_MID)
    var z = hp(spec, HP_AT_Z)
    var res = hp(spec, HP_AT_RES)
    var inv = hp(spec, HP_AT_INV)
    var half = om(onum[W, 0.5](), g)
    for i in range(both):  # (the field of the substep before: 0 at the first)
        ws[unsafe_offset=z + i] = om(half, ws[unsafe_offset=held + i])
        ws[unsafe_offset=mid + i] = oa(ws[unsafe_offset=y + i], ws[unsafe_offset=z + i])
    var last = oint[W](0)
    var tol = prm[unsafe_offset=HC_TOL]
    for turn in range(hp(spec, HP_TURNS)):  # driver-loop: over the turns of an iteration
        midpoint_field(prm, spec, ws, t)
        if not ueq(ws[unsafe_offset=W_FACTORED], g):
            if not midpoint_inverted(prm, spec, ws, iw, g):
                ws[unsafe_offset=W_FACTORED] = oint[W](0)
                return False
            ws[unsafe_offset=W_FACTORED] = g
        for i in range(both):
            ws[unsafe_offset=res + i] = os(om(half, ws[unsafe_offset=held + i]), ws[unsafe_offset=z + i])
        var moved = oint[W](0)
        var size = oint[W](0)
        var finite = True
        for i in range(both):
            var step = oint[W](0)
            for j in range(both):
                step = ofma(ws[unsafe_offset=inv + i + j * both], ws[unsafe_offset=res + j], step)
            var own = oa(ws[unsafe_offset=z + i], step)
            ws[unsafe_offset=z + i] = own
            ws[unsafe_offset=mid + i] = oa(ws[unsafe_offset=y + i], own)
            finite = finite and ofinite(own)
            moved = omax(moved, uabs(step))
            size = omax(size, uabs(ws[unsafe_offset=mid + i]))
        if not finite:
            return False
        if ule(moved, om(tol, size)):
            return True
        if turn > 0 and ugt(moved, om(onum[W, 0.25](), last)):
            if ule(moved, om(_rounded[W](), size)):
                return True
            ws[unsafe_offset=W_FACTORED] = oint[W](0)  # (the matrix of another place: made again at the next one)
        last = moved
    return False


def mech_midpoint_step[W: DType, //](prm: WPtr[W], spec: IPtr, ws: WPtr[W], iw: IPtr, t: Scalar[W], h: Scalar[W], kept: WPtr[W],
                                     keeps: Bool) -> Bool:
    """One step of the implicit midpoint rule or its composition; `kept`: where the state before each substep goes."""
    var both = 2 * hp(spec, HP_N)
    var s = hp(spec, HP_STAGES)
    var y = hp(spec, HP_AT_Y)
    var z = hp(spec, HP_AT_Z)
    var shares = prm.unsafe_offset(hp(spec, HP_TABLE))
    for j in range(s):  # small-loop(a method's substeps)
        if keeps:
            for i in range(both):
                kept[unsafe_offset=j * both + i] = ws[unsafe_offset=y + i]
        if not midpoint_solved(prm, spec, ws, iw, ofma(shares[unsafe_offset=s + j], h, t), om(shares[unsafe_offset=j], h)):
            return False
        for i in range(both):
            ws[unsafe_offset=y + i] = ofma(oint[W](2), ws[unsafe_offset=z + i], ws[unsafe_offset=y + i])
    return True


# ---------------------------------------------------------------- the trajectory
def mech_solve[IMPLICIT: Bool, W: DType = DType.float32](
    y0: WPtr[W], args: WPtr[W], prm: WPtr[W], spec: IPtr, ws: WPtr[W], iw: IPtr, kept: WPtr[W], ys: WPtr[W], start: Bool):
    """The trajectory's next HP_LAUNCH steps. y0 (2 n), args, its workspace and ints, its HP_KEEP kept rows and `ys`, its states at the times of
    the answer, are its own."""
    var n = hp(spec, HP_N)
    var both = 2 * n
    var y = hp(spec, HP_AT_Y)
    var intervals = hp(spec, HP_INTERVALS)
    var keeps = hp(spec, HP_KEEP) > 0
    var rows = hp(spec, HP_STAGES) if IMPLICIT else 1  # the kept rows of a step
    if start:
        for k in range(HI_LEN):  # small-loop(the trajectory's ints)
            iw[unsafe_offset=k] = Int32(0)
        ws[unsafe_offset=W_FACTORED] = oint[W](0)
        ws[unsafe_offset=W_PENDING] = oint[W](0)
        mech_zero(ws, hp(spec, HP_AT_HELD), both)
        var scr = hp(spec, HP_AT_SCR)
        mech_zero(ws, scr, 2 * hp(spec, HP_SLOTS))  # (what a part's plan does not write is read as 0)
        for k in range(hp(spec, HP_K)):
            ws[unsafe_offset=scr + 1 + both + k] = args[unsafe_offset=k]
        for i in range(both):
            ws[unsafe_offset=y + i] = y0[unsafe_offset=i]
            ys[unsafe_offset=i] = y0[unsafe_offset=i]
        if intervals == 0:  # (one time: the start itself)
            iw[unsafe_offset=HI_STATE] = Int32(HD_DONE)
            return
    elif Int(iw[unsafe_offset=HI_STATE]) != HD_RUNNING:
        return
    var interval = Int(iw[unsafe_offset=HI_INTERVAL])
    var inside = Int(iw[unsafe_offset=HI_INSIDE])
    var taken = Int(iw[unsafe_offset=HI_TAKEN])
    var state = HD_RUNNING
    var flow = EnergyFlow[W](prm, spec, ws)  # (read by the explicit methods)
    for _ in range(hp(spec, HP_LAUNCH)):  # driver-loop: over the steps of one launch
        var h = prm[unsafe_offset=hp(spec, HP_STEP) + interval]
        var t = mech_time(prm, spec, interval, inside)
        var row = kept.unsafe_offset(taken * rows * both)
        var made = True
        comptime if IMPLICIT:
            made = mech_midpoint_step(prm, spec, ws, iw, t, h, row, keeps)
        else:
            if keeps:
                for i in range(both):
                    row[unsafe_offset=i] = ws[unsafe_offset=y + i]
            mech_split_step(flow, prm, spec, iw, t, mech_time(prm, spec, interval, inside + 1), h)
        for i in range(both):
            made = made and ofinite(ws[unsafe_offset=y + i])
        if not made:
            state = HD_FAILED
            break
        taken += 1
        inside += 1
        if inside < hp_steps(spec, interval):
            continue
        interval += 1
        inside = 0
        for i in range(both):
            ys[unsafe_offset=interval * both + i] = ws[unsafe_offset=y + i]
        if interval == intervals:
            state = HD_DONE
            break
    if state == HD_FAILED:
        for e in range((interval + 1) * both, (intervals + 1) * both):  # the times the trajectory did not reach
            ys[unsafe_offset=e] = unan[W]()
    iw[unsafe_offset=HI_STATE] = Int32(state)
    iw[unsafe_offset=HI_INTERVAL] = Int32(interval)
    iw[unsafe_offset=HI_INSIDE] = Int32(inside)
    iw[unsafe_offset=HI_TAKEN] = Int32(taken)
