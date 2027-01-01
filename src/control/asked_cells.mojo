# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STEPS OF A TRAJECTORY CALL ONE OF WHOSE PROGRAMS CALLS FUNCTIONS OF THE LIBRARY (lane w1296; optimize/points_asked_cells.mojo has the
interface). Every program of such a call is replayed. An evaluation is a launch that asks (EV_ASK), the replay (optimize/points_asked_run.mojo)
and the same launch taking the answer (EV_TAKE); control/traj_run.mojo runs them where a call of plain programs runs CT_ROLL, CT_JACOBIAN,
CT_SECOND and CT_PARTS (control/traj_cells.mojo), whose sweeps and sums are the same here.

  CT_POINT_*   a program's value at one stage of every trajectory tried
  CT_SLOPE_*   its exact first derivative, by the replay's own pulls
  CT_CURVE_*   one column of a second derivative: the central difference of two exact slopes, 2^-7 of a number's size apart
  CT_SHARE_*   a stage's share of the gradient in args: the same difference along the adjoint's move, or one pull

A replay is given float32 numbers and answers them, so a second derivative holds about four digits: it shapes the steps and not the solution,
whose stationarity is judged by the exact slopes; a gradient through such a solution holds about four digits too (docs/families/control.md).
No launch, no allocation, no state. UNSAFE MEMORY OPERATIONS: offsets inside the call's two arrays, the family's form."""
from control.stage_solve import HP, WP
from control.traj_cells import aim, args_at, asked_of, ci, joined, program_of, roll_places, second_place, start_run
from control.words import (
    CI_K, CI_M, CI_N, CI_T, CK_DYNAMICS, CK_END, CT_AIM, CT_CURVE_ASK, CT_CURVE_TAKE, CT_POINT_ASK, CT_POINT_TAKE,
    CT_SHARE_ASK, CT_SHARE_TAKE, CT_SLOPE_ASK, CT_SLOPE_TAKE, CT_TAKE_GAPS, CW_CARRY, CW_DL, CW_DZ, CW_FZ, CW_G, CW_H, CW_JA, CW_LAM, CW_PART, CW_PRICE, CW_SCRATCH,
    CW_U, CW_UA, CW_W, CW_X, CW_XA,
)
from core.d64_words import D64, D64_ZERO, dabs, dadd, ddiv, dfma, dgt, dmax, dmul, dneg, dsub, dw
from core.step_run import StepInts
from optimize.difference_reach import difference_reach, difference_reach_along
from optimize.points_asked_cells import EV_ASK, EV_TAKE, pa_begin, pa_forward, pa_gradient, pa_rounded
from usermodel.eval import um_header
from usermodel.words import UH_D

comptime _W = DType.uint64
comptime _APART = dw(0.0078125)  # 2^-7


struct _Place(Copyable, Movable):
    """Where an evaluation's inputs stand among the call's words: the state, the control (none at the last stage), args, and a cotangent's two
    parts (-1: none)."""

    var x: Int
    var n: Int
    var u: Int
    var m: Int
    var args: Int
    var count: Int
    var seeds: Int
    var more: Int

    @always_inline
    def __init__(out self, x: Int, n: Int, u: Int, m: Int, args: Int, count: Int):
        self.x = x
        self.n = n
        self.u = u
        self.m = m
        self.args = args
        self.count = count
        self.seeds = -1
        self.more = -1


@always_inline
def _place(h: HP, problem: Int, stage: Int, step: Int) -> _Place:
    """The point of a stage of the plan."""
    var n = ci(h, CI_N)
    var m = ci(h, CI_M)
    var T = ci(h, CI_T)
    return _Place(ci(h, CW_X) + (problem * (T + 1) + stage) * n, n, ci(h, CW_U) + (problem * T + stage) * m, 0 if stage == T else m,
                  args_at(h, step, stage), ci(h, CI_K))


@always_inline
def _number(w: WP, at: _Place, j: Int) -> D64:
    """Number j of the state and the control."""
    return w[unsafe_offset=at.x + j if j < at.n else at.u + j - at.n]


@always_inline
def _load(scr: WP, w: WP, at: _Place, column: Int, along: Int, moved: D64):
    """An evaluation's inputs (an asking plan holds them side by side): the point, moved by `moved` in number `column` (-1: none) or along the
    words at `along` (-1: none), then the cotangent."""
    var own = at.n + at.m
    for j in range(own):  # the state and the control
        var v = _number(w, at, j)
        if j == column:
            v = dadd(v, moved)
        if along >= 0:
            v = dfma(moved, w[unsafe_offset=along + j], v)
        scr[unsafe_offset=j] = v
    for e in range(at.count):
        scr[unsafe_offset=own + e] = w[unsafe_offset=at.args + e]
    if at.seeds >= 0:
        for e in range(at.n):  # the dynamics' values
            var seed = w[unsafe_offset=at.seeds + e]
            if at.more >= 0:
                seed = dadd(seed, w[unsafe_offset=at.more + e])
            scr[unsafe_offset=own + at.count + e] = seed


@always_inline
def _point[EV: Int, GAPS: Bool = False](t: Int, q: StepInts, h: HP, w: WP, scr: WP):
    """Program a5 at stage a2 of trajectory t: the next state, or the cost's share."""
    var plan = w.unsafe_offset(program_of(h, q.a5))
    comptime if EV == EV_ASK:
        pa_begin[_W](plan, scr, 1)
    var problem = 0
    var run = 0
    var scale = D64_ZERO
    if not roll_places(t, q, h, problem, run, scale, w):
        return
    var n = ci(h, CI_N)
    var m = ci(h, CI_M)
    var T = ci(h, CI_T)
    var states = ci(h, CW_XA) + (run * (T + 1) + q.a2) * n
    var at = _Place(states, n, ci(h, CW_UA) + (run * T + q.a2) * m, 0 if q.a5 == CK_END else m, args_at(h, q.a1, q.a2), ci(h, CI_K))
    comptime if EV == EV_ASK:
        _load(scr, w, at, -1, -1, D64_ZERO)
    pa_forward[EV, _W](plan, scr, 0)
    comptime if EV == EV_TAKE:
        var d = um_header[_W](plan, UH_D)
        if q.a5 == CK_DYNAMICS:
            for c in range(n):
                comptime if GAPS:
                    w[unsafe_offset=states + n + c] = joined(h, w, problem, q.a2, c, q.a1, q.a4 != 0, scale, scr[unsafe_offset=d + c])
                else:
                    w[unsafe_offset=states + n + c] = scr[unsafe_offset=d + c]
        else:
            w[unsafe_offset=ci(h, CW_JA) + run] = dadd(w[unsafe_offset=ci(h, CW_JA) + run], scr[unsafe_offset=d])


@always_inline
def _slope[EV: Int](t: Int, q: StepInts, h: HP, w: WP, scr: WP):
    """The first derivative of program a5 at one stage of one problem: F, or the cost's gradient."""
    var plan = w.unsafe_offset(program_of(h, q.a5))
    comptime if EV == EV_ASK:
        pa_begin[_W](plan, scr, 1)
    var T = ci(h, CI_T)
    var problem = t if q.a5 == CK_END else t // T
    var stage = T if q.a5 == CK_END else t - problem * T
    if not asked_of(h, q.a6, problem):
        return
    var at = _place(h, problem, stage, q.a1)
    comptime if EV == EV_ASK:
        _load(scr, w, at, -1, -1, D64_ZERO)
    pa_forward[EV, _W](plan, scr, 0)
    comptime if EV == EV_TAKE:
        var d = um_header[_W](plan, UH_D)
        var rows = pa_gradient[_W](plan, scr, 0)
        var z = at.n + ci(h, CI_M)
        if q.a5 == CK_DYNAMICS:
            for c in range(at.n):
                for j in range(z):
                    w[unsafe_offset=ci(h, CW_FZ) + (t * at.n + c) * z + j] = rows[unsafe_offset=c * d + j]
        else:
            for j in range(at.n + at.m):
                w[unsafe_offset=ci(h, CW_G) + (problem * (T + 1) + stage) * z + j] = rows[unsafe_offset=j]


@always_inline
def _curve[EV: Int](t: Int, q: StepInts, h: HP, w: WP, scr: WP):
    """One column of the second derivative of a stage's cost, or of the dynamics weighed by the costate behind the stage, added. The unit is
    (the place CT_SECOND's unit names, the column)."""
    var weighed = q.a2 == CK_DYNAMICS
    var plan = w.unsafe_offset(ci(h, CW_W) if weighed else program_of(h, q.a2))
    comptime if EV == EV_ASK:
        pa_begin[_W](plan, scr, 2)
    var z = ci(h, CI_N) + ci(h, CI_M)
    var columns = ci(h, CI_N) if q.a2 == CK_END else z
    var unit = t // columns
    var j = t - unit * columns
    var problem = 0
    var stage = 0
    second_place(unit, q, h, problem, stage)
    if not asked_of(h, q.a6, problem):
        return
    var at = _place(h, problem, stage, q.a1)
    var place = problem * (ci(h, CI_T) + 1) + stage
    if weighed:
        at.seeds = ci(h, CW_LAM) + (place + 1) * at.n
    var here = _number(w, at, j)
    var apart = difference_reach[_W](_APART, here)
    var d = um_header[_W](plan, UH_D)
    var to = ci(h, CW_H) + place * z * z + j
    var between = dsub(pa_rounded[_W](dadd(here, apart)), pa_rounded[_W](dadd(here, dneg(apart))))
    for side in range(2):  # small-loop(above, then below)
        comptime if EV == EV_ASK:
            _load(scr, w, at, j, -1, apart if side == 0 else dneg(apart))
        pa_forward[EV, _W](plan, scr, side)
        comptime if EV == EV_TAKE:
            var rows = scr.unsafe_offset(d) if weighed else pa_gradient[_W](plan, scr, side)
            for e in range(columns):
                var part = ddiv(rows[unsafe_offset=e], between)
                if side == 1:
                    part = dneg(part)
                if weighed or side == 1:
                    part = dadd(w[unsafe_offset=to + e * z], part)
                w[unsafe_offset=to + e * z] = part


@always_inline
def _share[EV: Int](t: Int, q: StepInts, h: HP, w: WP, scr: WP):
    """Product a3 of a stage's share of the gradient in args (control/traj_cells.mojo `_parts`), by program a5, added to it: 0 and 1 the mixed
    second derivatives', 2 the dynamics' own, 3 the cost's own as often as the gradient given in the plan's cost says."""
    var weighed = q.a3 == 1 or q.a3 == 2
    var plan = w.unsafe_offset(ci(h, CW_W) if weighed else program_of(h, q.a5))
    comptime if EV == EV_ASK:
        pa_begin[_W](plan, scr, 2)
    var T = ci(h, CI_T)
    var problem = t // (T + 1)
    var stage = t - problem * (T + 1)
    if (stage == T) != (q.a5 == CK_END):
        return
    var at = _place(h, problem, stage, q.a1)
    var own = at.n + at.m
    var z = at.n + ci(h, CI_M)
    var d = um_header[_W](plan, UH_D)
    var move = ci(h, CW_DZ) + t * z
    var sides = 2
    var moved = D64_ZERO
    if q.a3 == 2:
        sides = 1
        at.seeds = ci(h, CW_DL) + (t + 1) * at.n
        if q.a2 != 0 and stage == 0:
            at.more = ci(h, CW_CARRY) + problem * at.n
    elif q.a3 == 3:
        sides = 1
    else:
        if weighed:
            at.seeds = ci(h, CW_LAM) + (t + 1) * at.n
        var size = D64_ZERO
        var most = D64_ZERO
        for j in range(own):
            size = dmax(size, dabs(_number(w, at, j)))
            most = dmax(most, dabs(w[unsafe_offset=move + j]))
        if not dgt(most, D64_ZERO):
            return  # (no move: the product is 0)
        moved = difference_reach_along[_W](_APART, size, most)
    for side in range(sides):  # small-loop(above, then below; or the one pull)
        comptime if EV == EV_ASK:
            _load(scr, w, at, -1, move if sides == 2 else -1, moved if side == 0 else dneg(moved))
        pa_forward[EV, _W](plan, scr, side)
        comptime if EV == EV_TAKE:
            var rows = scr.unsafe_offset(d) if weighed else pa_gradient[_W](plan, scr, side)
            for e in range(at.count):
                var part = rows[unsafe_offset=own + e]
                if sides == 2:
                    part = ddiv(part, dadd(moved, moved))
                if q.a3 == 3:
                    part = dmul(part, w[unsafe_offset=ci(h, CW_PRICE) + problem])
                if side == 1:
                    part = dneg(part)
                w[unsafe_offset=ci(h, CW_PART) + t * at.count + e] = dadd(w[unsafe_offset=ci(h, CW_PART) + t * at.count + e], part)


@always_inline
def asked_item[STEP: Int](t: Int, q: StepInts, h: HP, w: WP):
    """Unit q.a0 + t of a step (module note)."""
    comptime if STEP == CT_AIM:
        var problem = 0
        var run = 0
        var scale = D64_ZERO
        if roll_places(t, q, h, problem, run, scale, w):
            if q.a2 == 0:
                start_run(h, w, problem, run)
            aim(h, w, problem, run, q.a2, scale, q.a4 != 0)
    else:
        var scr = w.unsafe_offset(ci(h, CW_SCRATCH) + t * q.a7)
        comptime if STEP == CT_POINT_ASK or STEP == CT_POINT_TAKE:
            _point[EV_ASK if STEP == CT_POINT_ASK else EV_TAKE](q.a0 + t, q, h, w, scr)
        elif STEP == CT_TAKE_GAPS:
            _point[EV_TAKE, True](q.a0 + t, q, h, w, scr)
        elif STEP == CT_SLOPE_ASK or STEP == CT_SLOPE_TAKE:
            _slope[EV_ASK if STEP == CT_SLOPE_ASK else EV_TAKE](q.a0 + t, q, h, w, scr)
        elif STEP == CT_CURVE_ASK or STEP == CT_CURVE_TAKE:
            _curve[EV_ASK if STEP == CT_CURVE_ASK else EV_TAKE](q.a0 + t, q, h, w, scr)
        else:
            _share[EV_ASK if STEP == CT_SHARE_ASK else EV_TAKE](q.a0 + t, q, h, w, scr)
