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

FLOAT64 (lane S10d): the same body over the word W, a binary64 in 64 bits, on the float64 path of sde/brownian.mojo; the tick is 2^-48 of the
interval and the clocks' numbers are the stream's at 52 bits (randstreams/stream_d64.mojo). A step's planned end is `sd_solve`'s
(sde/solve_body.mojo `sd_planned_end`); a jump falls on any tick.

No gradient: a path is not continuous in a rate (sde/rules_sde.mojo). No state; one thread; the caller's words only."""
from core.width_words import uge, ugt, ult, unan, upos_inf
from optimize.stepper_field import stepper_args, stepper_value
from pkpd.width_steps import WPtr, ocount
from randstreams.stream import RandStream, rs_exponential_at, rs_stream_words
from randstreams.stream_d64 import rs_exponential64_at
from sde.brownian import bm_open, bm_path, bm_tree_words
from sde.solve_body import sd_planned_end
from sde.step_body import sd_length, sd_step
from sde.words import (
    IPtr, IS_INSIDE, IS_SEGMENT, IS_STATE, IS_TAKEN, IS_TICK, IS_TICK_HIGH, PC_T0, PC_TICK, SD_DONE, SD_FAILED, SD_RUNNING, SP_ARGS, SP_HEAD,
    SP_LAUNCH, SP_M, SP_NT, SP_PATHS, SP_SEED_HI, SP_SEED_LO, path_ints, sd_place, sp, tick_at, tick_ints, ticks_of, ticks_to,
)
from std.memory import bitcast
from usermodel.arith import uadd, udiv, umul, usub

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
def jump_spec[W: DType](spec: IPtr) -> IPtr:
    """Where the jumps' ints begin: behind SP_NT times and SP_NT - 1 counts of steps."""
    return spec.unsafe_offset(SP_HEAD + (tick_ints[W]() + 1) * sp(spec, SP_NT) - 1)


def jump_words[W: DType](spec: IPtr) -> Int:
    """The words W of one path: the solver's own, a clock a channel and the two programs' scratches."""
    var jump = jump_spec[W](spec)
    return sd_place(spec, bm_tree_words[W](sp(spec, SP_M))).words + sp(jump, JP_COUNT) + sp(jump, JP_RATE_SLOTS) + sp(jump, JP_EFFECT_SLOTS)


@always_inline
def jump_ints[W: DType](spec: IPtr) -> Int:
    """The ints of one path: the solver's own, the jumps taken (int `path_ints`) and a count a channel."""
    return path_ints[W]() + 1 + sp(jump_spec[W](spec), JP_COUNT)


@always_inline
def _clock[W: DType](draws: RandStream, i: Int) -> Scalar[W]:
    """Exponential number i of the path's stream, of mean 1."""
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](rs_exponential64_at(draws, UInt64(i)))
    else:
        return rebind[Scalar[W]](rs_exponential_at(draws, UInt64(i), Float32(1)))


def jump_solve[W: DType](y0: WPtr[W], prm: WPtr[W], spec: IPtr, ws: WPtr[W], iw: IPtr, ys: WPtr[W], path: Int, start: Bool):
    """Path `path`'s next SP_LAUNCH turns: a turn is a step, or the part of one up to a jump. y0, `ws` and `iw` are the path's own; ys is the whole
    answer, (times, paths, d)."""
    comptime JUMPED = path_ints[W]()
    var P = sd_place(spec, bm_tree_words[W](sp(spec, SP_M)))
    var b = bm_path(spec, P.tree, path)
    var jump = jump_spec[W](spec)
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
    var counts = iw.unsafe_offset(JUMPED + 1)
    var draws = rs_stream_words(bitcast[DType.uint32](spec[unsafe_offset=SP_SEED_LO]), bitcast[DType.uint32](spec[unsafe_offset=SP_SEED_HI]),
                                UInt32(path), JUMP_PURPOSE)
    if start:
        for k in range(JUMPED + 1):  # small-loop(the path's ints)
            iw[unsafe_offset=k] = Int32(0)
        var args = prm.unsafe_offset(sp(spec, SP_ARGS))
        stepper_args[W](ws.unsafe_offset(P.scr_f), d, args, P.k)
        stepper_args[W](ws.unsafe_offset(P.scr_g), d, args, P.k)
        stepper_args[W](rate_scr, d, args, P.k)
        stepper_args[W](effect_scr, d, args, P.k)
        bm_open[W](b, prm, ws, iw)
        for j in range(channels):
            counts[unsafe_offset=j] = Int32(0)
            clocks[unsafe_offset=j] = _clock[W](draws, j)
        for i in range(d):
            ws[unsafe_offset=P.y + i] = y0[unsafe_offset=i]
            ys[unsafe_offset=path * d + i] = y0[unsafe_offset=i]
    if Int(iw[unsafe_offset=IS_STATE]) != SD_RUNNING:
        return
    var tick = ticks_of[W](iw, IS_TICK, IS_TICK_HIGH)
    var segment = Int(iw[unsafe_offset=IS_SEGMENT])
    var inside = Int(iw[unsafe_offset=IS_INSIDE])
    var state = SD_RUNNING
    var y = ws.unsafe_offset(P.y)
    for _ in range(sp(spec, SP_LAUNCH)):  # driver-loop: over the turns of one launch
        var goal = tick_at[W](grid, segment + 1)
        var end = sd_planned_end[W](tick_at[W](grid, segment), goal, sp(grid, tick_ints[W]() * (last + 1) + segment), inside, tick)
        # the first clock to run out at the rates held from here on
        var rates = stepper_value[W](rate_plan, rate_scr, d, uadd(prm[unsafe_offset=PC_T0], sd_length[W](prm, tick)), y)
        var wait = upos_inf[W]()
        var which = 0
        var bad = False
        for j in range(channels):
            var rate = rates[unsafe_offset=j]
            if not (uge(rate, Scalar[W](0)) and ult(rate, upos_inf[W]())):
                bad = True
            elif ugt(rate, Scalar[W](0)):
                var own = udiv(clocks[unsafe_offset=j], rate)
                if ult(own, wait):
                    wait = own
                    which = j
        if bad:
            state = SD_FAILED
            break
        var ticks = end - tick
        var length = sd_length[W](prm, ticks)
        var jumps = ult(wait, length)
        if jumps:
            length = wait
            ticks = min(ocount[W](udiv(wait, prm[unsafe_offset=PC_TICK])) + 1, ticks)
        sd_step[False, W](spec, prm, ws, iw, P, b, P.y, tick, ticks, P.whole)
        for j in range(channels):
            var rest = usub(clocks[unsafe_offset=j], umul(rates[unsafe_offset=j], length))
            clocks[unsafe_offset=j] = rest if ugt(rest, Scalar[W](0)) else Scalar[W](0)
        for i in range(d):
            y[unsafe_offset=i] = ws[unsafe_offset=P.whole + i]
        tick += ticks
        if jumps:
            var count = Int(counts[unsafe_offset=which]) + 1
            counts[unsafe_offset=which] = Int32(count)
            clocks[unsafe_offset=which] = _clock[W](draws, count * channels + which)
            iw[unsafe_offset=JUMPED] += Int32(1)
            var effects = stepper_value[W](effect_plan, effect_scr, d, uadd(prm[unsafe_offset=PC_T0], sd_length[W](prm, tick)), y)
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
                ys[unsafe_offset=(row * paths + path) * d + i] = unan[W]()
    ticks_to[W](iw, IS_TICK, IS_TICK_HIGH, tick)
    iw[unsafe_offset=IS_SEGMENT] = Int32(segment)
    iw[unsafe_offset=IS_INSIDE] = Int32(inside)
    iw[unsafe_offset=IS_STATE] = Int32(state)
