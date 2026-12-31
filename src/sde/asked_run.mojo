# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""sdeint WHERE f OR g CALLS THE LIBRARY (lane w1253, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md part (g)): every path
forward in rounds, on this library's column. A round is one run of each path up to the evaluation its tape does not answer
(sde/solve_body.mojo `sd_solve[True]`), then a replay for each path that asked (optimize/asked_stepper.mojo `StepTapes`).

The paths' workspaces, ints, tapes and answers stay where they are from round to round: device words on a GPU library, host
lists on the CPU library. What crosses a round: the paths' few ints with their reports (home), and the call's ints where the
tapes grew (up). A round reads again at most the evaluations of ONE TRIAL of a step: the method's stages, three times that
where the steps are chosen along the path (a step and its two halves).

CARE: once a call: the sessions, the workspaces. State: none (the sessions are closed on every path). UNSAFE MEMORY
OPERATIONS: the family's own form (sde/run_device.mojo, sde/run_host.mojo): addresses of the call's arrays and lists, each
named again after its last use."""
from std.math import ceildiv
from core.device_lent import answer_words, lent_home, lent_words, publish_words
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from core.hostptr import f32_ptr
from core.launch_words import launch_tid
from core.member_dtypes import MEMBER_F32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from core.transfer import TRANSFER_TIER_IDENTICAL, transfer_download_f32_into, transfer_download_i32_into, transfer_upload_list
from core.fn_f5_shared import f5_singles
from optimize.asked_programs import LentWords
from optimize.asked_step_cells import SR_LEN, STEP_ASK_SPREAD
from optimize.asked_stepper import AskedSteps, StepReplay, StepTapes
from optimize.words import opt_range
from sde.call import SdeCall, sde_ints
from sde.solve_body import sd_solve, sd_words
from sde.words import (
    IPtr, IS_FLOOR, IS_LEN, IS_REJECTED, IS_STATE, IS_TAKEN, SD_DONE, SD_RUNNING, SP_ASKS, SP_ASK_ROOM, SP_ASK_ROWS, SP_D, SP_PATHS, sp,
)
from usermodel.arith import UF32P, word_int

comptime _POOL = ("MojolearnSdeStagesIdenticalV1" if TRANSFER_TIER_IDENTICAL else "MojolearnSdeStagesFastV1")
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
                   iw.unsafe_offset(t * _INTS), kept, ys, path, start != Int32(0), t, Int(count))


def sde_run_asked(mut call: SdeCall, asked: AskedSteps, work: Int) raises:
    """Every path of the call. `work`: one path's scalar operations beside the programs' (the host's task count)."""
    var replay = StepReplay(asked)
    try:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            _host(call, asked, work, replay)
        else:
            _device(call, asked, replay)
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


def sde_additive(asked: AskedSteps, y0: Int, there: Bool, d: Int, t0: Float32) raises -> Bool:
    """noise_type='additive' of a g that calls the library (audit w1253a): whether g answers the same words at t0 and three states,
    the first path's start and two others away from it. An ordinary g's instructions say whether they read y; a function's
    do not, so g is asked. No derivative of g is taken: a function without a rule can be additive noise. Once a call."""
    var m = asked.outputs[STEP_ASK_SPREAD]
    var start = List[Float32](capacity=d)
    if there:
        start = lent_home(y0, d)
    else:
        start.extend(Span(unsafe_ptr=f5_singles(y0), length=d))
    var points = List[Float32](capacity=3 * (1 + d))
    for k in range(3):  # small-loop(the states asked)
        points.append(t0)
        for i in range(d):  # admission: one state's components
            var v = start[i]
            if k == 1:
                v = v + (Float32(1.0) + Float32(0.125) * Float32(i))
            elif k == 2:
                v = Float32(0.5) * v - (Float32(2.0) + Float32(0.375) * Float32(i))
            points.append(v)
    var words = LentWords(points^, m)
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


def _host(mut call: SdeCall, asked: AskedSteps, work: Int, replay: StepReplay) raises:
    var paths = call.p[SP_PATHS]
    var d = call.p[SP_D]
    var tapes = StepTapes(call.c, paths, 1 + d, call.p[SP_ASK_ROOM])
    call.p[SP_ASKS] = tapes.first
    var sizes = sde_ints(call.p)
    var words = sd_words(IPtr(unsafe_from_address=Int(sizes.unsafe_ptr())))
    var ws = List[Float32](length=paths * words, fill=Float32(0))
    var iw = List[Int32](length=paths * _INTS, fill=Int32(0))
    var none = List[Int32](length=1, fill=Int32(0))
    var tasks = host_predict_task_count_work(paths, paths * max(work, 1))
    var chunk = ceildiv(paths, tasks)
    var y0 = call.y0
    var ys = call.ys
    var ws_at = Int(ws.unsafe_ptr())
    var iw_at = Int(iw.unsafe_ptr())
    var none_at = Int(none.unsafe_ptr())
    var start = True
    while True:  # driver-loop: over the rounds
        tapes.round(asked.where)
        call.p[SP_ASK_ROWS] = tapes.rows
        var ints = sde_ints(call.p)
        var prm = tapes.block.base()
        var spec = Int(ints.unsafe_ptr())

        def task(u: Int) {imm spec, imm prm, imm words, imm ys, imm y0, imm ws_at, imm iw_at, imm none_at, imm paths, imm d,
                          imm chunk, imm start}:
            for path in range(u * chunk, min(paths, (u + 1) * chunk)):  # native data loop (one host task's paths)
                sd_solve[True](UF32P(unsafe_from_address=y0).unsafe_offset(path * d), UF32P(unsafe_from_address=prm),
                               IPtr(unsafe_from_address=spec), UF32P(unsafe_from_address=ws_at).unsafe_offset(path * words),
                               IPtr(unsafe_from_address=iw_at).unsafe_offset(path * _INTS), IPtr(unsafe_from_address=none_at),
                               UF32P(unsafe_from_address=ys), path, start, path, paths)

        host_parallelize(task, tasks)
        _ = len(ints)
        start = False
        if not tapes.answered(iw_at, _INTS, IS_LEN, asked, replay) and not _running(iw, paths):
            break
    _counted(call, iw, 0, paths)
    _ = len(ws)
    _ = len(none)
    _ = len(sizes)


def _device(mut call: SdeCall, asked: AskedSteps, replay: StepReplay) raises:
    comptime if MEMBER_ROUTE_COLUMN_HOST:  # (no launch is compiled in a CPU library)
        raise Error("RuntimeError: mojolearn core: sdeint's launches in the CPU library")
    else:
        var ctx = sequence_ctx()
        var paths = call.p[SP_PATHS]
        var d = call.p[SP_D]
        call.p[SP_ASKS] = len(call.c)
        var sizes = sde_ints(call.p)
        var words = sd_words(IPtr(unsafe_from_address=Int(sizes.unsafe_ptr())))
        var most = opt_range(words + _INTS, paths)
        var y0 = lent_words[DType.float32](ctx, call.y0, call.state_words(), call.y0_there)
        var ys = answer_words[DType.float32](ctx, call.ys, call.answer_words(), call.there)
        var ws = ctx.enqueue_create_buffer[DType.float32](most * words)
        var iw = ctx.enqueue_create_buffer[DType.int32](most * _INTS)
        var none = ctx.enqueue_create_buffer[DType.int32](1)
        var home = List[Int32](length=most * _INTS, fill=Int32(0))
        var first = 0
        while first < paths:  # driver-loop: over the ranges of a call (one unless it is huge)
            var count = min(most, paths - first)
            var tapes = StepTapes(call.c, count, 1 + d, call.p[SP_ASK_ROOM])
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
                    none.unsafe_ptr(), ys.unsafe_ptr(), Int32(first), Int32(count), Int32(1 if start else 0),
                    grid_dim=(ceildiv(max(count, 1), _TPB), 1, 1), block_dim=(_TPB, 1, 1))
                transfer_download_i32_into[_INT_POOL](ctx, iw, count * _INTS,
                                                      MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(home.unsafe_ptr())))
                start = False
                if not tapes.answered(Int(home.unsafe_ptr()), _INTS, IS_LEN, asked, replay) and not _running(home, count):
                    break
            _counted(call, home, first, count)
            _ = spec^
            _ = len(ints)
            _ = tapes^
            first += count
        if call.there:
            publish_words(ctx, call.ys, call.answer_words(), MEMBER_F32)
            ctx.synchronize()
        else:
            transfer_download_f32_into[_POOL](ctx, ys, call.answer_words(), f32_ptr(call.ys))
        _ = y0^
        _ = ys^
        _ = ws^
        _ = iw^
        _ = none^
        _ = len(sizes)
