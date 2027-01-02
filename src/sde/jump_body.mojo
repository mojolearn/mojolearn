# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE PATH OF A JUMP DIFFUSION dy = f dt + g dW + sum over j of c_j(t, y-) dN_j, N_j counting with the rate lambda_j(t, y): what a device thread
or a turn of a host task runs, SP_LAUNCH turns a launch. Between two jumps the path is taken by the solver's own step (sde/step_body.mojo `sd_step`)
on its own Brownian path, which answers any interval of ticks: a jump cuts a step in two and changes nothing of the noise. This is the
jump-adapted scheme of E. Platen (Liet. Mat. Rink. 22 (1982) 124): the steps are those of dt with the jumps' times added, and the jump stands at a
step's end; so a method keeps the strong order it has without jumps where the rate does not depend on the state.

THE TIMES OF THE JUMPS. Each channel has a unit Poisson process of its own and a clock that runs at its rate (the random time change; D.
Anderson, J. Chem. Phys. 127 (2007) 214107): the channel jumps where the integral of its rate reaches the clock's exponential number. The rate is
read at the start of a step and after a jump, and held between. So a constant rate gives the exact times, but for the tick they fall on
(2^-24 of the interval), and a rate that moves gives times whose law is off by the order of dt. A jump falls on the end of the tick in which
its clock runs out, two never on one, and a jump on a time of ts is in the answer there.

THE DRAWS: channel j's n-th clock is exponential number n J + j of the path's stream of purpose JUMP_PURPOSE, whatever dt is.

No gradient: a path is not continuous in a rate (sde/rules_sde.mojo). No state; one thread; the caller's words only."""
from checks.numerics import _nd_inf, _nd_nan
from optimize.stepper_field import stepper_args, stepper_value
from randstreams.stream import rs_exponential_at, rs_stream_words
from sde.brownian import bm_open, bm_path, bm_tree_words
from sde.step_body import sd_length, sd_step
from sde.words import (
    IPtr, IS_INSIDE, IS_LEN, IS_SEGMENT, IS_STATE, IS_TAKEN, IS_TICK, PC_T0, PC_TICK, SD_DONE, SD_FAILED, SD_RUNNING, SP_ARGS, SP_HEAD, SP_LAUNCH,
    SP_M, SP_NT, SP_PATHS, SP_SEED_HI, SP_SEED_LO, sd_place, sp,
)
from std.memory import bitcast
from usermodel.arith import UF32P, uadd, udiv, umul, usub

#: the fourth word of the counter (sde/network_words.mojo lists the others)
comptime JUMP_PURPOSE = UInt32(13)

# ---------------------------------------------------------------- the jumps' ints, behind the call's times and counts of steps
comptime JP_COUNT = 0         # the channels
comptime JP_RATE = 1          # the rates' plan, then the effects'
comptime JP_RATE_SLOTS = 2
comptime JP_EFFECT = 3        # d x channels values, a row a component
comptime JP_EFFECT_SLOTS = 4
comptime JP_LEN = 5


@always_inline
def jump_spec(spec: IPtr) -> IPtr:
    """Where the jumps' ints begin: behind SP_NT times and SP_NT - 1 counts of steps."""
    return spec.unsafe_offset(SP_HEAD + 2 * sp(spec, SP_NT) - 1)


def jump_words(spec: IPtr) -> Int:
    """The floats of one path: the solver's own, a clock a channel and the two programs' scratches."""
    var jump = jump_spec(spec)
    return sd_place(spec, bm_tree_words(sp(spec, SP_M))).words + sp(jump, JP_COUNT) + sp(jump, JP_RATE_SLOTS) + sp(jump, JP_EFFECT_SLOTS)


@always_inline
def jump_ints(spec: IPtr) -> Int:
    """The ints of one path: the solver's own, the jumps taken and a count a channel."""
    return IS_LEN + 1 + sp(jump_spec(spec), JP_COUNT)


def jump_solve(y0: UF32P, prm: UF32P, spec: IPtr, ws: UF32P, iw: IPtr, ys: UF32P, path: Int, start: Bool):
    """Path `path`'s next SP_LAUNCH turns: a turn is a step, or the part of one up to a jump. y0, `ws` and `iw` are the path's own; ys is the whole
    answer, (times, paths, d)."""
    var P = sd_place(spec, bm_tree_words(sp(spec, SP_M)))
    var b = bm_path(spec, P.tree, path)
    var jump = jump_spec(spec)
    var channels = sp(jump, JP_COUNT)
    var d = P.d
    var paths = sp(spec, SP_PATHS)
    var last = sp(spec, SP_NT) - 1
    var grid = spec.unsafe_offset(SP_HEAD)
    var clocks = ws.unsafe_offset(P.words)
    var rate_scr = clocks.unsafe_offset(channels)
    var effect_scr = rate_scr.unsafe_offset(sp(jump, JP_RATE_SLOTS))
    var rate_plan = prm.unsafe_offset(sp(jump, JP_RATE))
    var effect_plan = prm.unsafe_offset(sp(jump, JP_EFFECT))
    var counts = iw.unsafe_offset(IS_LEN + 1)
    var draws = rs_stream_words(bitcast[DType.uint32](spec[unsafe_offset=SP_SEED_LO]), bitcast[DType.uint32](spec[unsafe_offset=SP_SEED_HI]),
                                UInt32(path), JUMP_PURPOSE)
    if start:
        for k in range(IS_LEN + 1):  # small-loop(the path's ints)
            iw[unsafe_offset=k] = Int32(0)
        var args = prm.unsafe_offset(sp(spec, SP_ARGS))
        stepper_args(ws.unsafe_offset(P.scr_f), d, args, P.k)
        stepper_args(ws.unsafe_offset(P.scr_g), d, args, P.k)
        stepper_args(rate_scr, d, args, P.k)
        stepper_args(effect_scr, d, args, P.k)
        bm_open(b, prm, ws, iw)
        for j in range(channels):
            counts[unsafe_offset=j] = Int32(0)
            clocks[unsafe_offset=j] = rs_exponential_at(draws, UInt64(j), Float32(1))
        for i in range(d):
            ws[unsafe_offset=P.y + i] = y0[unsafe_offset=i]
            ys[unsafe_offset=path * d + i] = y0[unsafe_offset=i]
    if Int(iw[unsafe_offset=IS_STATE]) != SD_RUNNING:
        return
    var tick = Int(iw[unsafe_offset=IS_TICK])
    var segment = Int(iw[unsafe_offset=IS_SEGMENT])
    var inside = Int(iw[unsafe_offset=IS_INSIDE])
    var state = SD_RUNNING
    var y = ws.unsafe_offset(P.y)
    for _ in range(sp(spec, SP_LAUNCH)):  # driver-loop: over the turns of one launch
        var begin = sp(grid, segment)
        var goal = sp(grid, segment + 1)
        var end = begin + ((inside + 1) * (goal - begin)) // sp(grid, last + 1 + segment)
        # the first clock to run out at the rates held from here on
        var rates = stepper_value(rate_plan, rate_scr, d, uadd(prm[unsafe_offset=PC_T0], sd_length(prm, tick)), y)
        var wait = _nd_inf()
        var which = 0
        var bad = False
        for j in range(channels):
            var rate = rates[unsafe_offset=j]
            if not (rate >= Float32(0) and rate < _nd_inf()):
                bad = True
            elif rate > Float32(0):
                var own = udiv(clocks[unsafe_offset=j], rate)
                if own < wait:
                    wait = own
                    which = j
        if bad:
            state = SD_FAILED
            break
        var ticks = end - tick
        var length = sd_length(prm, ticks)
        var jumps = wait < length
        if jumps:
            length = wait
            ticks = min(Int(udiv(wait, prm[unsafe_offset=PC_TICK])) + 1, ticks)
        sd_step(spec, prm, ws, iw, P, b, P.y, tick, ticks, P.whole)
        for j in range(channels):
            var rest = usub(clocks[unsafe_offset=j], umul(rates[unsafe_offset=j], length))
            clocks[unsafe_offset=j] = rest if rest > Float32(0) else Float32(0)
        for i in range(d):
            y[unsafe_offset=i] = ws[unsafe_offset=P.whole + i]
        tick += ticks
        if jumps:
            var count = Int(counts[unsafe_offset=which]) + 1
            counts[unsafe_offset=which] = Int32(count)
            clocks[unsafe_offset=which] = rs_exponential_at(draws, UInt64(count * channels + which), Float32(1))
            iw[unsafe_offset=IS_LEN] += Int32(1)
            var effects = stepper_value(effect_plan, effect_scr, d, uadd(prm[unsafe_offset=PC_T0], sd_length(prm, tick)), y)
            for i in range(d):
                y[unsafe_offset=i] = uadd(y[unsafe_offset=i], effects[unsafe_offset=i * channels + which])
        if tick < end:
            continue
        inside += 1
        iw[unsafe_offset=IS_TAKEN] += Int32(1)
        if tick < goal:
            continue
        segment += 1
        inside = 0
        for i in range(d):
            ys[unsafe_offset=(segment * paths + path) * d + i] = y[unsafe_offset=i]
        if segment == last:
            state = SD_DONE
            break
    if state == SD_FAILED:
        for row in range(segment + 1, last + 1):  # driver-loop: over the times the path did not reach
            for i in range(d):
                ys[unsafe_offset=(row * paths + path) * d + i] = _nd_nan()
    iw[unsafe_offset=IS_TICK] = Int32(tick)
    iw[unsafe_offset=IS_SEGMENT] = Int32(segment)
    iw[unsafe_offset=IS_INSIDE] = Int32(inside)
    iw[unsafe_offset=IS_STATE] = Int32(state)
