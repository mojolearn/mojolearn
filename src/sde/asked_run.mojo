# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""sdeint WHERE f OR g CALLS THE LIBRARY (lane w1253, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md part (g)): every path
forward in rounds, on this library's column. A round is one run of each path up to the evaluation its tape does not answer
(sde/solve_body.mojo `sd_solve[True]`), then a replay for each path that asked (optimize/asked_stepper.mojo `StepTapes`).

The paths' workspaces, ints, tapes and answers stay where they are from round to round: device words on a GPU library, host
lists on the CPU library. What crosses a round: the paths' few ints with their reports (home), and the call's ints where the
tapes grew (up). A round reads again at most the evaluations of ONE TRIAL of a step: the method's stages, three times that
where the steps are chosen along the path (a step and its two halves).

THE GRADIENT (lane w1265; `pulls`) is the same rounds backward behind them, `sd_pull_path[True]` a path: a step made again and one
pull of its program a stage, with the forward pass's own noise. A round reads again at most the asks of ONE step: its stages twice, and
Milstein's three pulls a channel.

CARE: once a call: the sessions, the workspaces. State: none (the sessions are closed on every path). UNSAFE MEMORY
OPERATIONS: the family's own form (sde/run_device.mojo, sde/run_host.mojo): addresses of the call's arrays and lists, each
named again after its last use."""
from std.math import ceildiv
from core.device_lent import answer_words, device_view, lent_words
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from core.launch_words import launch_tid
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from core.transfer import TRANSFER_TIER_IDENTICAL, transfer_download_i32_into, transfer_upload_list
from optimize.asked_programs import LentWords
from optimize.asked_step_cells import SR_LEN, STEP_ASK_SPREAD
from optimize.asked_stepper import AskedSteps, StepReplay, StepTapes
from optimize.words import opt_range
from sde.call import SdeCall, sde_ints
from sde.run_device import _land
from sde.solve_body import sd_pull_path, sd_solve, sd_words
from sde.words import (
    IPtr, IS_FLOOR, IS_LEN, IS_REJECTED, IS_STATE, IS_TAKEN, SD_DONE, SD_PULLED, SD_RUNNING, SP_ASKS, SP_ASK_POINT, SP_ASK_ROOM,
    SP_ASK_ROWS, SP_D, SP_K, SP_KEEP, SP_PATHS, sp,
)
from usermodel.arith import UF32P, word_int

comptime _INT_POOL = ("MojolearnSdeIntStagesIdenticalV1" if TRANSFER_TIER_IDENTICAL else "MojolearnSdeIntStagesFastV1")
comptime _TPB = 64
#: a path's ints: its own, then the report of its run
comptime _INTS = IS_LEN + SR_LEN


def sde_asked_kernel(y0: UF32P, prm: UF32P, spec: IPtr, ws: UF32P, iw: IPtr, kept: IPtr, ys: UF32P, first: Int32, count: Int32,
                     start: Int32):
    """Path first + t on thread t, its slices t of the workspace and the ints; its tape is the t-th."""
    var t = launch_tid()
    if t >= Int(count):
        return
    var path = Int(first) + t
    sd_solve[True](y0.unsafe_offset(path * sp(spec, SP_D)), prm, spec, ws.unsafe_offset(t * sd_words(spec)),
                   iw.unsafe_offset(t * _INTS), kept.unsafe_offset(t * sp(spec, SP_KEEP)), ys, path, start != Int32(0), t, Int(count))


def sde_asked_pull_kernel(prm: UF32P, spec: IPtr, ws: UF32P, iw: IPtr, kept: IPtr, given: UF32P, y0_bar: UF32P, args_bar: UF32P,
                          first: Int32, count: Int32, start: Int32):
    """The same threads backward (lane w1265)."""
    var t = launch_tid()
    if t >= Int(count):
        return
    var path = Int(first) + t
    sd_pull_path[True](prm, spec, ws.unsafe_offset(t * sd_words(spec)), iw.unsafe_offset(t * _INTS),
                       kept.unsafe_offset(t * sp(spec, SP_KEEP)), given, y0_bar.unsafe_offset(path * sp(spec, SP_D)),
                       args_bar.unsafe_offset(path * sp(spec, SP_K)), path, start != Int32(0), t, Int(count))


def sde_run_asked(mut call: SdeCall, asked: AskedSteps, work: Int, pulls: Bool = False) raises:
    """Every path of the call forward and, `pulls`, its gradient. `work`: one path's scalar operations beside the programs' (the
    host's task count)."""
    var replay = StepReplay(asked)
    try:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            _host(call, asked, work, replay, pulls)
        else:
            _device(call, asked, replay, pulls)
        replay.end()
    except problem:
        replay.close()
        raise problem^


def _counted(mut call: SdeCall, iw: List[Int32], first: Int, count: Int):
    """What the paths' steps came to (sde/call.mojo)."""
    for t in range(count):  # PACK: the paths' counts
        call.taken[first + t] = iw[t * _INTS + IS_TAKEN]
        call.rejected[first + t] = iw[t * _INTS + IS_REJECTED]
        call.floor[first + t] = iw[t * _INTS + IS_FLOOR]
        call.failed[first + t] = Int32(0) if Int(iw[t * _INTS + IS_STATE]) == SD_DONE else Int32(1)


def _running(iw: List[Int32], count: Int) -> Bool:
    """Whether a path goes on though no path asked: a state that is no number any more asks nothing (its values are NaN:
    optimize/asked_step_cells.mojo), so it takes SP_LAUNCH steps a run and needs the next one as an ordinary path does. Read of
    a round that replayed nothing alone."""
    for t in range(count):  # driver-loop: over the paths' states
        if Int(iw[t * _INTS + IS_STATE]) == SD_RUNNING:
            return True
    return False


def _pulling(iw: List[Int32], count: Int) -> Bool:
    """`_running` of the backward pass: whether a path has not reached its start."""
    for t in range(count):  # driver-loop: over the paths' states
        if Int(iw[t * _INTS + IS_STATE]) != SD_PULLED:
            return True
    return False


@always_inline
def additive_word(start: UF32P, d: Int, t0: Float32, e: Int) -> Float32:
    """Number e of the three points `sde_additive` asks g at, each t0 and a state: the start, and two others away from it."""
    var k = e // (1 + d)
    var i = e % (1 + d) - 1
    if i < 0:
        return t0
    var v = start[unsafe_offset=i]
    if k == 1:
        return v + (Float32(1.0) + Float32(0.125) * Float32(i))
    if k == 2:
        return Float32(0.5) * v - (Float32(2.0) + Float32(0.375) * Float32(i))
    return v


def additive_point_kernel(start: UF32P, dst: UF32P, d: Int32, t0: Float32, count: Int32):
    var e = launch_tid()
    if e < Int(count):
        dst[unsafe_offset=e] = additive_word(start, Int(d), t0, e)


def sde_additive(asked: AskedSteps, y0: Int, there: Bool, d: Int, t0: Float32) raises -> Bool:
    """noise_type='additive' of a g that calls the library (audit w1253a): whether g answers the same words at t0 and three states,
    the first path's start and two others away from it. An ordinary g's instructions say whether they read y; a function's
    do not, so g is asked. No derivative of g is taken: a function without a rule can be additive noise. Once a call."""
    var m = asked.outputs[STEP_ASK_SPREAD]
    var count = 3 * (1 + d)
    var points = List[Float32]()
    if not there:
        var start = UF32P(unsafe_from_address=y0)
        for e in range(count):  # admission: the three points' numbers
            points.append(additive_word(start, d, t0, e))
    var words = LentWords(points^, m + (count if there else 0))
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if there:  # (lane w1332: the points made where the start lies)
            var ctx = sequence_ctx()
            var theirs = device_view[DType.float32](ctx, y0, d)
            var block = device_view[DType.float32](ctx, words.base(), words.count)
            ctx.enqueue_function[additive_point_kernel](theirs.unsafe_ptr(), block.unsafe_ptr(), Int32(d), t0, Int32(count),
                                                        grid_dim=(ceildiv(count, _TPB), 1, 1), block_dim=(_TPB, 1, 1))
            _ = theirs^  # (views of words that outlive the call: the caller's and `words`')
            _ = block^
    var replay = StepReplay(asked)
    var same = True
    try:
        var first = List[Float32]()
        for k in range(3):  # driver-loop: over the states asked (a replay each)
            replay.runs.value(replay.place[STEP_ASK_SPREAD], words.at(k * (1 + d)), replay.args, words.at(3 * (1 + d)))
            var now = words.words(3 * (1 + d), m)
            if k == 0:
                first = now.copy()
            for e in range(m):  # admission: g's values
                same = same and word_int(now[e]) == word_int(first[e])
        replay.end()
    except problem:
        replay.close()
        raise problem^
    return same


def _say_rows(mut call: SdeCall, mut ints: List[Int32], rows: Int):
    """The call's `ints`, as the bodies read them, made again where the tapes' `rows` are no more the ones they say (the first
    round, and one whose tapes grew). One compare a round, where a list was made."""
    if call.p[SP_ASK_ROWS] == rows:
        return
    call.p[SP_ASK_ROWS] = rows
    ints = sde_ints(call.p)


def _host(mut call: SdeCall, asked: AskedSteps, work: Int, replay: StepReplay, pulls: Bool) raises:
    var paths = call.p[SP_PATHS]
    var d = call.p[SP_D]
    var tapes = StepTapes(call.c, paths, call.p[SP_ASK_POINT], call.p[SP_ASK_ROOM])
    call.p[SP_ASKS] = tapes.first
    var sizes = sde_ints(call.p)
    var words = sd_words(IPtr(unsafe_from_address=Int(sizes.unsafe_ptr())))
    var ws = List[Float32](length=paths * words, fill=Float32(0))
    var iw = List[Int32](length=paths * _INTS, fill=Int32(0))
    var keep = call.p[SP_KEEP]  # (lane w1265: the states kept for the gradient, 0 without one)
    var kept = List[Int32](length=max(paths * keep, 1), fill=Int32(0))
    var spare = List[Float32](length=call.answer_words() if call.ys == 0 else 1, fill=Float32(0))  # (a gradient answers no states)
    var tasks = host_predict_task_count_work(paths, paths * max(work, 1))
    var chunk = ceildiv(paths, tasks)
    var y0 = call.y0
    var ys = call.ys if call.ys != 0 else Int(spare.unsafe_ptr())
    var ws_at = Int(ws.unsafe_ptr())
    var iw_at = Int(iw.unsafe_ptr())
    var kept_at = Int(kept.unsafe_ptr())
    var start = True
    while True:  # driver-loop: over the rounds
        tapes.round(asked.where)
        _say_rows(call, sizes, tapes.rows)
        var prm = tapes.block.base()
        var spec = Int(sizes.unsafe_ptr())

        def task(u: Int) {imm spec, imm prm, imm words, imm ys, imm y0, imm ws_at, imm iw_at, imm kept_at, imm keep, imm paths, imm d,
                          imm chunk, imm start}:
            for path in range(u * chunk, min(paths, (u + 1) * chunk)):  # native data loop (one host task's paths)
                sd_solve[True](UF32P(unsafe_from_address=y0).unsafe_offset(path * d), UF32P(unsafe_from_address=prm),
                               IPtr(unsafe_from_address=spec), UF32P(unsafe_from_address=ws_at).unsafe_offset(path * words),
                               IPtr(unsafe_from_address=iw_at).unsafe_offset(path * _INTS),
                               IPtr(unsafe_from_address=kept_at).unsafe_offset(path * keep), UF32P(unsafe_from_address=ys), path, start,
                               path, paths)

        host_parallelize(task, tasks)
        _ = len(sizes)  # (read through its address)
        start = False
        if not tapes.answered(iw_at, _INTS, IS_LEN, asked, replay) and not _running(iw, paths):
            break
    _counted(call, iw, 0, paths)
    if pulls:
        _host_back(call, asked, replay, tapes, iw, ws_at, kept_at, words, tasks)
    _ = len(ws)
    _ = len(kept)
    _ = len(spare)
    _ = len(sizes)


def _host_back(mut call: SdeCall, asked: AskedSteps, replay: StepReplay, mut tapes: StepTapes, mut iw: List[Int32], ws_at: Int,
               kept_at: Int, words: Int, tasks: Int) raises:
    """The backward pass on the host column, in rounds as the forward (lane w1265)."""
    var paths = call.p[SP_PATHS]
    var d = call.p[SP_D]
    var k = call.p[SP_K]
    var keep = call.p[SP_KEEP]
    var chunk = ceildiv(paths, tasks)
    var given = call.given
    var y0_bar = call.y0_bar
    var args_bar = call.args_bar
    var iw_at = Int(iw.unsafe_ptr())
    call.p[SP_ASK_ROWS] = tapes.rows
    var ints = sde_ints(call.p)
    var start = True
    while True:  # driver-loop: over the rounds
        tapes.round(asked.where)
        _say_rows(call, ints, tapes.rows)
        var prm = tapes.block.base()
        var spec = Int(ints.unsafe_ptr())

        def task(u: Int) {imm spec, imm prm, imm words, imm given, imm y0_bar, imm args_bar, imm ws_at, imm iw_at, imm kept_at, imm keep,
                          imm paths, imm d, imm k, imm chunk, imm start}:
            for path in range(u * chunk, min(paths, (u + 1) * chunk)):  # native data loop (one host task's paths)
                sd_pull_path[True](UF32P(unsafe_from_address=prm), IPtr(unsafe_from_address=spec),
                                   UF32P(unsafe_from_address=ws_at).unsafe_offset(path * words),
                                   IPtr(unsafe_from_address=iw_at).unsafe_offset(path * _INTS),
                                   IPtr(unsafe_from_address=kept_at).unsafe_offset(path * keep), UF32P(unsafe_from_address=given),
                                   UF32P(unsafe_from_address=y0_bar).unsafe_offset(path * d),
                                   UF32P(unsafe_from_address=args_bar).unsafe_offset(path * k), path, start, path, paths)

        host_parallelize(task, tasks)
        _ = len(ints)
        start = False
        if not tapes.answered(iw_at, _INTS, IS_LEN, asked, replay) and not _pulling(iw, paths):
            break
    _ = len(iw)


def _device(mut call: SdeCall, asked: AskedSteps, replay: StepReplay, pulls: Bool) raises:
    comptime if MEMBER_ROUTE_COLUMN_HOST:  # (no launch is compiled in a CPU library)
        raise Error("RuntimeError: mojolearn core: sdeint's launches in the CPU library")
    else:
        var ctx = sequence_ctx()
        var paths = call.p[SP_PATHS]
        call.p[SP_ASKS] = len(call.c)
        var sizes = sde_ints(call.p)
        var words = sd_words(IPtr(unsafe_from_address=Int(sizes.unsafe_ptr())))
        var keep = call.p[SP_KEEP]  # (lane w1265: the states kept for the gradient, 0 without one)
        var most = opt_range(words + _INTS + keep, paths)
        var y0 = lent_words[DType.float32](ctx, call.y0, call.state_words(), call.y0_there)
        var ys = answer_words[DType.float32](ctx, call.ys, call.answer_words(), call.there and call.ys != 0)
        var ws = ctx.enqueue_create_buffer[DType.float32](most * words)
        var iw = ctx.enqueue_create_buffer[DType.int32](most * _INTS)
        var kept = ctx.enqueue_create_buffer[DType.int32](max(most * keep, 1))
        var given = lent_words[DType.float32](ctx, call.given, call.answer_words() if pulls else 0, call.given_there)
        var y0_bar = answer_words[DType.float32](ctx, call.y0_bar, call.state_words() if pulls else 0, call.there)
        var args_bar = answer_words[DType.float32](ctx, call.args_bar, call.args_words() if pulls else 0, call.there)
        var home = List[Int32](length=most * _INTS, fill=Int32(0))
        var first = 0
        while first < paths:  # driver-loop: over the ranges of a call (one unless it is huge)
            var count = min(most, paths - first)
            var tapes = StepTapes(call.c, count, call.p[SP_ASK_POINT], call.p[SP_ASK_ROOM])
            tapes.lay(asked)
            call.p[SP_ASK_ROWS] = tapes.rows
            var ints = sde_ints(call.p)
            var spec = transfer_upload_list[DType.int32](ctx, ints, len(ints), len(ints))
            var start = True
            while True:  # driver-loop: over the rounds
                tapes.round(asked.where)
                if call.p[SP_ASK_ROWS] != tapes.rows:  # (the tapes grew)
                    call.p[SP_ASK_ROWS] = tapes.rows
                    ints = sde_ints(call.p)
                    spec = transfer_upload_list[DType.int32](ctx, ints, len(ints), len(ints))
                ctx.enqueue_function[sde_asked_kernel](
                    y0.unsafe_ptr(), tapes.block.there[0].unsafe_ptr(), spec.unsafe_ptr(), ws.unsafe_ptr(), iw.unsafe_ptr(),
                    kept.unsafe_ptr(), ys.unsafe_ptr(), Int32(first), Int32(count), Int32(1 if start else 0),
                    grid_dim=(ceildiv(max(count, 1), _TPB), 1, 1), block_dim=(_TPB, 1, 1))
                transfer_download_i32_into[_INT_POOL](ctx, iw, count * _INTS,
                                                      MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(home.unsafe_ptr())))
                start = False
                if not tapes.answered(Int(home.unsafe_ptr()), _INTS, IS_LEN, asked, replay) and not _running(home, count):
                    break
            _counted(call, home, first, count)
            start = True
            while pulls:  # driver-loop: over the rounds of the backward pass (lane w1265)
                tapes.round(asked.where)
                if call.p[SP_ASK_ROWS] != tapes.rows:  # (the tapes grew)
                    call.p[SP_ASK_ROWS] = tapes.rows
                    ints = sde_ints(call.p)
                    spec = transfer_upload_list[DType.int32](ctx, ints, len(ints), len(ints))
                ctx.enqueue_function[sde_asked_pull_kernel](
                    tapes.block.there[0].unsafe_ptr(), spec.unsafe_ptr(), ws.unsafe_ptr(), iw.unsafe_ptr(), kept.unsafe_ptr(),
                    given.unsafe_ptr(), y0_bar.unsafe_ptr(), args_bar.unsafe_ptr(), Int32(first), Int32(count),
                    Int32(1 if start else 0), grid_dim=(ceildiv(max(count, 1), _TPB), 1, 1), block_dim=(_TPB, 1, 1))
                transfer_download_i32_into[_INT_POOL](ctx, iw, count * _INTS,
                                                      MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(home.unsafe_ptr())))
                start = False
                if not tapes.answered(Int(home.unsafe_ptr()), _INTS, IS_LEN, asked, replay) and not _pulling(home, count):
                    break
            _ = spec^
            _ = len(ints)
            _ = tapes^
            first += count
        if call.ys != 0:
            _land(ctx, ys, call.answer_words(), call.ys, call.there)
        if pulls:
            _land(ctx, y0_bar, call.state_words(), call.y0_bar, call.there)
            _land(ctx, args_bar, call.args_words(), call.args_bar, call.there)
        if call.there:
            ctx.synchronize()
        _ = y0^
        _ = ys^
        _ = ws^
        _ = iw^
        _ = kept^
        _ = given^
        _ = y0_bar^
        _ = args_bar^
        _ = len(sizes)
