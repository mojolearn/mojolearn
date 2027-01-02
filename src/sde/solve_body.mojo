# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE PATH of a stochastic differential equation from ts[0] to its last time, forward (`sd_solve`) and its gradient backward
(`sd_pull_path`): what a device thread or a turn of a host task runs, SP_LAUNCH steps a launch. Where a launch ends changes no
word: everything a path needs lies in its own workspace and ints.

FIXED STEPS: between two times of ts the caller's dt gives a count of equal steps (sde/sde_entry.mojo), and step i ends on the
tick from + (i + 1) (to - from) // count, so the last one ends on the time itself.

ADAPTIVE STEPS: one step of s ticks beside two of its halves on the same path, the halves' end kept. The error is the root mean
square of their difference over atol + rtol max(|y|, |end|); a step is taken when it is at most 1 or the step is the
shortest allowed; the next length is this one times 0.9 error^(-1 / (p + 1/2)), held to [0.2, 1.4]. A step that was cut to end on a
time of ts does not shorten the next one. A step refused is tried again on the SAME path (sde/brownian.mojo), so nothing is
drawn anew.

THE GRADIENT follows the steps the forward pass took, their ends and lengths held as they were: the states are kept, one a
step (two where a step was halved), and the path is opened again. No state, no allocation.

THE KEPT STATES (lane w1224; autograd/solver_node.mojo, the one statement of what a solver's backward keeps and makes again).
With checkpoint_every = k > 1 the forward keeps the tick of EVERY state (an int a step) and the state of every k-th one; the
backward, standing at a step, makes the states of that step's segment again from the segment's kept state, each by `sd_step`
with the ticks the forward kept, into a window of k states, and then takes the segment's steps backward from the window.
WHY THE WORDS ARE THE FORWARD'S: a kept state was written by `sd_step` from the state before it, the tick before it and
the ticks between (`sd_solve`: every `_keep` follows the `sd_step` that made the state, a halved step's two halves each from
its own start); `sd_step` reads its start state, those two numbers, the call's words and the path over the ticks, and nothing
carried from the step before (the controller's next length is not read by it: the kept ticks hold what it chose); and the
path is a function of (seed, path, interval, time) whatever was asked before (sde/brownian.mojo). So the window's states are
the forward's words and the gradient is the same words for every k. Held: about R / k + k states of a path of R, least at
the root of R, for fewer than R more steps. A state made again counts as one of a launch's SP_LAUNCH steps.
WHAT A CALL WITHOUT A STRIDE PAYS for it (every caller before the lane): in the forward that keeps states one compare a kept
state (`_keep`); in the backward four compares of whole numbers a step (is there a stride, twice; is this turn a state made
again, twice) and one in `sd_pull`; no load, store, call or launch.

FLOAT64 (lane S10b): `sd_solve` over the word W, a binary64 in 64 bits, on a path of 2^48 ticks (sde/brownian.mojo). A step that does not
end on a time of ts ends on a multiple of 2^24 of them, the float32 path's ticks (`_even`): a step between two such asks the path for as
few pieces as there, and every length is the exact one of its ticks. Its gradient (lane w1464) is the same pass backward over that word; a kept
tick is two ints (sde/words.mojo THE TICKS)."""
from core.width_words import uabs, ueq, ugt, ule, ult, unan, upos_inf
from optimize.asked_step_cells import step_asked, step_report, step_run_begins, step_taken  # lane w1253
from optimize.stepper_field import stepper_args
from pkpd.width_steps import WPtr, ocount, oint, onum
from sde.brownian import bm_open, bm_path, bm_tree_words
from sde.step_body import sd_pull, sd_step
from sde.words import (
    IPtr, IS_BASE, IS_FLOOR, IS_INSIDE, IS_LEN, IS_MADE, IS_REJECTED, IS_ROW, IS_ROWS, IS_SEGMENT, IS_STATE, IS_STEP, IS_STEP_HIGH, IS_TAKEN,
    IS_TICK, IS_TICK_HIGH,
    PC_ATOL, PC_POWER, PC_RTOL, SD_DONE, SD_FAILED, SD_FULL, SD_PULLED, SD_RUNNING, SP_ADAPT, SP_ARGS, SP_FIRST, SP_FIRST_HIGH, SP_HEAD,
    SP_ASKS, SP_ASK_POINT, SP_ASK_ROOM, SP_ASK_ROWS, SP_KEEP, SP_LAUNCH, SP_LEAST, SP_LEAST_HIGH, SP_M, SP_NT, SP_PATHS, SdPlace, path_ints, sd_place,
    sp, tick_at, tick_ints, ticks_of, ticks_to,
)

from usermodel.arith import UF32P, uadd, udiv, umul, upow, usqrt, usub

#: log2 of a float64 path's ticks in one of the float32 path's
comptime _GRAIN = 24


def sd_words[W: DType = DType.float32](spec: IPtr) -> Int:
    """The words W of one path's workspace."""
    return sd_place(spec, bm_tree_words[W](sp(spec, SP_M))).words


@always_inline
def _even(tick: Int, end: Int) -> Int:
    """The end of a float64 step from `tick` that was to end at `end`: the multiple of 2^_GRAIN at or under it, if the step has a length then."""
    var even = (end >> _GRAIN) << _GRAIN
    return even if even > tick else end


@always_inline
def sd_planned_end[W: DType](begin: Int, goal: Int, steps: Int, inside: Int, tick: Int) -> Int:
    """Where fixed step `inside` of the `steps` between the ticks `begin` and `goal` ends, of a path that stands at `tick` in it (module note)."""
    comptime if W == DType.uint64:  # (the product of a count and 2^48 ticks: its quotient and its rest apart)
        var each = (goal - begin) // steps
        var end = begin + (inside + 1) * each + ((inside + 1) * ((goal - begin) - each * steps)) // steps
        return end if inside + 1 == steps else _even(tick, end)
    else:
        return begin + ((inside + 1) * (goal - begin)) // steps


@always_inline
def _error[W: DType](prm: WPtr[W], ws: WPtr[W], P: SdPlace) -> Scalar[W]:
    """The halved step's distance from the undivided one, over the tolerance (module note)."""
    var total = Scalar[W](0)
    for i in range(P.d):
        var from_y = uabs(ws[unsafe_offset=P.y + i])
        var to_y = uabs(ws[unsafe_offset=P.both + i])
        var size = from_y if ugt(from_y, to_y) else to_y
        var scale = uadd(prm[unsafe_offset=PC_ATOL], umul(prm[unsafe_offset=PC_RTOL], size))
        var part = udiv(usub(ws[unsafe_offset=P.whole + i], ws[unsafe_offset=P.both + i]), scale)
        total = uadd(total, umul(part, part))
    return usqrt(udiv(total, oint[W](P.d)))


@always_inline
def _factor[W: DType](prm: WPtr[W], error: Scalar[W]) -> Scalar[W]:
    """What the next step's length is of this one's."""
    if not ult(error, upos_inf[W]()):
        return onum[W, 0.2]()
    if ueq(error, Scalar[W](0)):
        return onum[W, 1.4]()
    var wanted = umul(onum[W, 0.9](), upow(error, prm[unsafe_offset=PC_POWER]))
    if ult(wanted, onum[W, 0.2]()):
        return onum[W, 0.2]()
    return wanted if ult(wanted, onum[W, 1.4]()) else onum[W, 1.4]()


@always_inline
def _keep[W: DType](ws: WPtr[W], iw: IPtr, ticks_kept: IPtr, P: SdPlace, src: Int, tick: Int):
    """One more state of the forward pass, and its tick. With a stride (lane w1224; THE KEPT STATES, below) every tick is
    kept and every `stride`-th state; a call without one pays the one compare."""
    var row = Int(iw[unsafe_offset=IS_ROWS])
    ticks_to[W](ticks_kept, row * tick_ints[W](), row * tick_ints[W]() + 1, tick)
    iw[unsafe_offset=IS_ROWS] = Int32(row + 1)
    var slot = row
    if P.stride != 1:
        if row % P.stride != 0:
            return
        slot = row // P.stride
    for i in range(P.d):
        ws[unsafe_offset=P.kept + slot * P.d + i] = ws[unsafe_offset=src + i]


def sd_solve[ASKS: Bool = False, W: DType = DType.float32, KEEPS: Bool = True](
    y0: WPtr[W], prm: WPtr[W], spec: IPtr, ws: WPtr[W], iw: IPtr, ticks_kept: IPtr, ys: WPtr[W], path: Int, start: Bool, tape: Int = 0,
    tapes: Int = 1):
    """Path `path`'s next SP_LAUNCH steps. y0, `ws`, `iw` and `ticks_kept` (SP_KEEP ticks) are the path's own; ys is the
    whole answer, (times, paths, d).

    KEEPS False (audit w1464a): a call that keeps no state, known before its first launch: the instance asks it nowhere. float32 has one
    instance for both, which reads SP_KEEP; a float64 call has one each (sde/sde_entry.mojo `_run`).

    ASKS (lane w1253; optimize/asked_step_cells.mojo): f and g call the library; the path's tape is the `tape`-th of `tapes`.
    The step run again with its answers is ONE TRIAL of a step: until its end nothing of the path is changed but the words
    of the Brownian path's tree, which hold what was asked of it and are the same words whatever is asked (module note). So
    no copy is kept: a trial that asked what the tape does not answer is left before anything is taken from it."""
    comptime WIDE = W == DType.uint64
    comptime assert not (ASKS and WIDE), "a program that calls the library is replayed in float32"
    var P = sd_place(spec, bm_tree_words[W](sp(spec, SP_M)))
    comptime if ASKS:
        step_run_begins(rebind[UF32P](ws.unsafe_offset(P.scr_f)), sp(spec, SP_ASKS), tapes, tape, sp(spec, SP_ASK_ROWS), sp(spec, SP_ASK_POINT),
                        sp(spec, SP_ASK_ROOM), start)
    var b = bm_path(spec, P.tree, path)
    var d = P.d
    var paths = sp(spec, SP_PATHS)
    var last = sp(spec, SP_NT) - 1
    var grid = spec.unsafe_offset(SP_HEAD)
    var adaptive = sp(spec, SP_ADAPT) != 0
    var least = ticks_of[W](spec, SP_LEAST, SP_LEAST_HIGH)
    var most_kept = sp(spec, SP_KEEP) if KEEPS else 0
    if start:
        for k in range(path_ints[W]()):  # small-loop(the path's ints)
            iw[unsafe_offset=k] = Int32(0)
        ticks_to[W](iw, IS_STEP, IS_STEP_HIGH, ticks_of[W](spec, SP_FIRST, SP_FIRST_HIGH))
        comptime if not ASKS:  # (a replayed program is given args where it is replayed)
            var args = prm.unsafe_offset(sp(spec, SP_ARGS))
            stepper_args[W](ws.unsafe_offset(P.scr_f), d, args, P.k)
            stepper_args[W](ws.unsafe_offset(P.scr_g), d, args, P.k)
        bm_open[W](b, prm, ws, iw)
        for i in range(d):
            ws[unsafe_offset=P.y + i] = y0[unsafe_offset=i]
            ys[unsafe_offset=path * d + i] = y0[unsafe_offset=i]
        comptime if KEEPS:
            if most_kept > 0:
                _keep[W](ws, iw, ticks_kept, P, P.y, 0)
    if Int(iw[unsafe_offset=IS_STATE]) != SD_RUNNING:
        comptime if ASKS:
            step_report(rebind[UF32P](ws.unsafe_offset(P.scr_f)), iw.unsafe_offset(IS_LEN))  # (it asked nothing)
        return
    var tick = ticks_of[W](iw, IS_TICK, IS_TICK_HIGH)
    var segment = Int(iw[unsafe_offset=IS_SEGMENT])
    var inside = Int(iw[unsafe_offset=IS_INSIDE])
    var wanted = ticks_of[W](iw, IS_STEP, IS_STEP_HIGH)
    var state = SD_RUNNING
    for _ in range(sp(spec, SP_LAUNCH)):  # driver-loop: over the steps of one launch
        var goal = tick_at[W](grid, segment + 1)
        var ticks: Int
        var cut = False  # (adaptive: the step ends on a time of ts before the length wanted)
        if adaptive:
            ticks = min(wanted, goal - tick)
            cut = ticks != wanted
            comptime if WIDE:
                if tick + ticks < goal:
                    ticks = _even(tick, tick + ticks) - tick
        else:
            ticks = sd_planned_end[W](tick_at[W](grid, segment), goal, sp(grid, tick_ints[W]() * (last + 1) + segment), inside, tick) - tick
        var halved = adaptive and ticks > 1
        if KEEPS and most_kept > 0 and Int(iw[unsafe_offset=IS_ROWS]) + 2 > most_kept + (0 if halved else 1):
            state = SD_FULL
            break
        var middle = ticks // 2
        for part in range(3 if halved else 1):  # small-loop(the step; then its two halves)
            var first = tick + (middle if part == 2 else 0)
            var count = ticks if part == 0 else (middle if part == 1 else ticks - middle)
            var from_at = P.half if part == 2 else P.y
            var to_at = P.whole if part == 0 else (P.half if part == 1 else P.both)
            sd_step[ASKS, W](spec, prm, ws, iw, P, b, from_at, first, count, to_at, part == 1)
        comptime if ASKS:
            if step_asked(rebind[UF32P](ws.unsafe_offset(P.scr_f))):
                break  # (the path stands where the trial began: its ints are written below as they were)
            step_taken(rebind[UF32P](ws.unsafe_offset(P.scr_f)))
        var ends = P.both if halved else P.whole
        if halved:
            var error = _error[W](prm, ws, P)
            var next = max(least, ocount[W](umul(_factor[W](prm, error), oint[W](ticks))))
            if not ule(error, oint[W](1)):
                if (wanted if WIDE else ticks) > least:  # (WIDE: `_even` may have taken a part of a tick of 2^_GRAIN off)
                    iw[unsafe_offset=IS_REJECTED] += Int32(1)
                    wanted = next
                    continue
                if not ult(error, upos_inf[W]()):
                    state = SD_FAILED
                    break
                iw[unsafe_offset=IS_FLOOR] += Int32(1)
            wanted = max(wanted, next) if cut else next
        comptime if KEEPS:
            if most_kept > 0:
                if halved:
                    _keep[W](ws, iw, ticks_kept, P, P.half, tick + middle)
                _keep[W](ws, iw, ticks_kept, P, ends, tick + ticks)
        for i in range(d):
            ws[unsafe_offset=P.y + i] = ws[unsafe_offset=ends + i]
        iw[unsafe_offset=IS_TAKEN] += Int32(1)
        tick += ticks
        inside += 1
        if tick < goal:
            continue
        segment += 1
        inside = 0
        for i in range(d):
            ys[unsafe_offset=(segment * paths + path) * d + i] = ws[unsafe_offset=P.y + i]
        if segment == last:
            state = SD_DONE
            break
    if state == SD_FAILED or state == SD_FULL:
        for row in range(segment + 1, last + 1):  # driver-loop: over the times the path did not reach
            for i in range(d):
                ys[unsafe_offset=(row * paths + path) * d + i] = unan[W]()
    ticks_to[W](iw, IS_TICK, IS_TICK_HIGH, tick)
    iw[unsafe_offset=IS_SEGMENT] = Int32(segment)
    iw[unsafe_offset=IS_INSIDE] = Int32(inside)
    ticks_to[W](iw, IS_STEP, IS_STEP_HIGH, wanted)
    iw[unsafe_offset=IS_STATE] = Int32(state)
    comptime if ASKS:
        step_report(rebind[UF32P](ws.unsafe_offset(P.scr_f)), iw.unsafe_offset(IS_LEN))


def sd_pull_path[ASKS: Bool = False, W: DType = DType.float32](prm: WPtr[W], spec: IPtr, ws: WPtr[W], iw: IPtr, ticks_kept: IPtr, given: WPtr[W],
                                                               y0_bar: WPtr[W], args_bar: WPtr[W], path: Int, start: Bool, tape: Int = 0,
                                                               tapes: Int = 1):
    """The next SP_LAUNCH steps of path `path` backward, after `sd_solve` has ended with its states kept. `given`: the gradient
    in the answer, (times, paths, d); y0_bar (d) and args_bar (args' count) are the path's own.

    ASKS (lane w1265; optimize/asked_step_cells.mojo): f and g call the library; the path's tape is the `tape`-th of `tapes`, whose
    rows are of ONE step: what it makes again and its pulls. A step that asked what the tape does not answer has changed neither
    P.lam nor P.theta (sde/step_body.mojo `_asked_sweep`), and the path stands before it: an answered time's gradient entered P.lam and
    `segment` went past it before the step was asked, so a run after it does not add it again."""
    var P = sd_place(spec, bm_tree_words[W](sp(spec, SP_M)))
    comptime if ASKS:
        comptime assert W == DType.float32, "a program that calls the library is replayed in float32"
        step_run_begins(rebind[UF32P](ws.unsafe_offset(P.scr_f)), sp(spec, SP_ASKS), tapes, tape, sp(spec, SP_ASK_ROWS), sp(spec, SP_ASK_POINT),
                        sp(spec, SP_ASK_ROOM), start)
        step_report(rebind[UF32P](ws.unsafe_offset(P.scr_f)), iw.unsafe_offset(IS_LEN))  # (what a run that ends before a step reports)
    var b = bm_path(spec, P.tree, path)  # the call's own stream: the noise is the forward pass's
    var d = P.d
    var paths = sp(spec, SP_PATHS)
    var grid = spec.unsafe_offset(SP_HEAD)
    if start:
        if Int(iw[unsafe_offset=IS_STATE]) != SD_DONE:  # (a path that failed has no gradient)
            for i in range(d):
                y0_bar[unsafe_offset=i] = unan[W]()
            for e in range(P.k):
                args_bar[unsafe_offset=e] = unan[W]()
            iw[unsafe_offset=IS_STATE] = Int32(SD_PULLED)
            return
        bm_open[W](b, prm, ws, iw)  # the same path, asked again
        for i in range(d):
            ws[unsafe_offset=P.lam + i] = Scalar[W](0)
        for e in range(P.k):
            ws[unsafe_offset=P.theta + e] = Scalar[W](0)
        iw[unsafe_offset=IS_ROW] = iw[unsafe_offset=IS_ROWS] - Int32(1)
        iw[unsafe_offset=IS_SEGMENT] = Int32(sp(spec, SP_NT) - 1)
        iw[unsafe_offset=IS_BASE] = Int32(-1)
        iw[unsafe_offset=IS_MADE] = Int32(0)
    if Int(iw[unsafe_offset=IS_STATE]) == SD_PULLED:
        return
    var row = Int(iw[unsafe_offset=IS_ROW])
    var segment = Int(iw[unsafe_offset=IS_SEGMENT])
    var stride = P.stride
    var base = Int(iw[unsafe_offset=IS_BASE])
    var made = Int(iw[unsafe_offset=IS_MADE])
    for _ in range(sp(spec, SP_LAUNCH)):  # driver-loop: over the steps of one launch
        # ONE step a turn, by the one call of `sd_pull` below: a state of the window made again (`makes`), or a step taken
        # backward. (One call site: a second would be a second copy of the step in a Metal kernel.)
        var makes = False
        if stride > 1 and row > 0:
            # (module note THE KEPT STATES) the state the step into `row` began at is state row - 1, of the segment that
            # starts at the kept state `first_kept`; the window holds that segment's states base .. base + made - 1
            var first_kept = ((row - 1) // stride) * stride
            if base != first_kept:
                for i in range(d):
                    ws[unsafe_offset=P.made + i] = ws[unsafe_offset=P.kept + (first_kept // stride) * d + i]
                base = first_kept
                made = 1
            makes = base + made < row  # one more state of the window, by the forward's own step
        var from_at: Int
        var began: Int
        var ticks: Int
        var dst = P.whole
        if makes:
            began = tick_at[W](ticks_kept, base + made - 1)
            ticks = tick_at[W](ticks_kept, base + made) - began
            from_at = P.made + (made - 1) * d
            dst = P.made + made * d
        else:
            var tick = tick_at[W](ticks_kept, row)
            if segment >= 0 and tick == tick_at[W](grid, segment):  # an answered time: its gradient enters here
                for i in range(d):
                    ws[unsafe_offset=P.lam + i] = uadd(ws[unsafe_offset=P.lam + i],
                                                       given[unsafe_offset=(segment * paths + path) * d + i])
                segment -= 1
            if row == 0:
                for i in range(d):
                    y0_bar[unsafe_offset=i] = ws[unsafe_offset=P.lam + i]
                for e in range(P.k):
                    args_bar[unsafe_offset=e] = ws[unsafe_offset=P.theta + e]
                iw[unsafe_offset=IS_STATE] = Int32(SD_PULLED)
                break
            began = tick_at[W](ticks_kept, row - 1)
            ticks = tick - began
            from_at = P.kept + (row - 1) * d
            if stride > 1:  # (the step's start is the window's)
                from_at = P.made + (row - 1 - base) * d
        sd_pull[ASKS, W](spec, prm, ws, iw, P, b, from_at, began, ticks, dst, makes)
        comptime if ASKS:
            if step_asked(rebind[UF32P](ws.unsafe_offset(P.scr_f))):
                step_report(rebind[UF32P](ws.unsafe_offset(P.scr_f)), iw.unsafe_offset(IS_LEN))
                break
            step_taken(rebind[UF32P](ws.unsafe_offset(P.scr_f)))
        if makes:
            made += 1
        else:
            row -= 1
    iw[unsafe_offset=IS_ROW] = Int32(row)
    iw[unsafe_offset=IS_SEGMENT] = Int32(segment)
    iw[unsafe_offset=IS_BASE] = Int32(base)
    iw[unsafe_offset=IS_MADE] = Int32(made)
