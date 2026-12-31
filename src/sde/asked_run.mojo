# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""sdeint WHERE f OR g CALLS THE LIBRARY (lane w1253, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md part (g)): every path
forward in rounds, on this library's column. A round is one run of each path up to the evaluation its tape does not answer
(sde/solve_body.mojo `sd_solve[True]`), then a replay for each path that asked (optimize/asked_stepper.mojo `StepTapes`).

The paths' workspaces, ints and answers stay where they are from round to round: device words on a GPU library, host lists on
the CPU library. What crosses a round: the paths' few ints with their reports (home), the float block with the tapes (up).
A round reads again at most the evaluations of ONE TRIAL of a step: the method's stages, three times that where the steps are
chosen along the path (a step and its two halves).

CARE: once a call: the sessions, the workspaces. State: none (the sessions are closed on every path). UNSAFE MEMORY
OPERATIONS: the family's own form (sde/run_device.mojo, sde/run_host.mojo): addresses of the call's arrays and lists, each
named again after its last use."""
from std.math import ceildiv
from core.device_lent import answer_words, lent_words, publish_words
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from core.hostptr import f32_ptr
from core.launch_words import launch_tid
from core.member_dtypes import MEMBER_F32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from core.transfer import TRANSFER_TIER_IDENTICAL, transfer_download_f32_into, transfer_download_i32_into, transfer_upload_list
from optimize.asked_programs import AskedRuns
from optimize.asked_step_cells import step_report_ints
from optimize.asked_stepper import AskedSteps, StepTapes, asked_rounds_checked
from optimize.words import opt_range
from sde.call import SdeCall, sde_ints
from sde.solve_body import sd_solve, sd_words
from sde.words import (
    IPtr, IS_FLOOR, IS_LEN, IS_REJECTED, IS_STATE, IS_TAKEN, SD_DONE, SP_ASKS, SP_ASK_ROOM, SP_ASK_STRIDE, SP_D, SP_PATHS, sp,
)
from usermodel.arith import UF32P

comptime _POOL = ("MojolearnSdeStagesIdenticalV1" if TRANSFER_TIER_IDENTICAL else "MojolearnSdeStagesFastV1")
comptime _INT_POOL = ("MojolearnSdeIntStagesIdenticalV1" if TRANSFER_TIER_IDENTICAL else "MojolearnSdeIntStagesFastV1")
comptime _TPB = 64


@always_inline
def _ints(d: Int) -> Int:
    """A path's ints: its own, then the report of its run."""
    return IS_LEN + step_report_ints(1 + d)


def sde_asked_kernel(y0: UF32P, prm: UF32P, spec: IPtr, ws: UF32P, iw: IPtr, kept: IPtr, ys: UF32P, first: Int32, count: Int32,
                     start: Int32):
    """Path first + t on thread t, its slices t of the workspace and the ints; its tape is the t-th."""
    var t = launch_tid()
    if t >= Int(count):
        return
    var path = Int(first) + t
    var d = sp(spec, SP_D)
    sd_solve[True](y0.unsafe_offset(path * d), prm, spec, ws.unsafe_offset(t * sd_words(spec)), iw.unsafe_offset(t * _ints(d)),
                   kept, ys, path, start != Int32(0), t)


def sde_run_asked(mut call: SdeCall, asked: AskedSteps, work: Int) raises:
    """Every path of the call. `work`: one path's scalar operations beside the programs' (the host's task count)."""
    var runs = AskedRuns()
    try:
        var place = asked.open(runs)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            _host(call, asked, work, runs, place)
        else:
            _device(call, asked, runs, place)
    except problem:
        runs.close()
        raise problem^
    runs.close()


def _answered(mut tapes: StepTapes, iw: Int, count: Int, d: Int, asked: AskedSteps, runs: AskedRuns, place: List[Int]) raises -> Bool:
    """The paths' reports read, a program replayed for each that asked; whether any did."""
    var pending = False
    for t in range(count):  # driver-loop: over the paths' reports
        var report = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=iw).unsafe_offset(t * _ints(d) + IS_LEN)
        if tapes.answer(t, report, asked, runs, place):
            pending = True
    return pending


def _counted(mut call: SdeCall, iw: List[Int32], first: Int, count: Int, own: Int):
    """What the paths' steps came to (sde/call.mojo)."""
    for t in range(count):  # PACK: the paths' counts
        call.taken[first + t] = iw[t * own + IS_TAKEN]
        call.rejected[first + t] = iw[t * own + IS_REJECTED]
        call.floor[first + t] = iw[t * own + IS_FLOOR]
        call.failed[first + t] = Int32(0) if Int(iw[t * own + IS_STATE]) == SD_DONE else Int32(1)


def _host(mut call: SdeCall, asked: AskedSteps, work: Int, runs: AskedRuns, place: List[Int]) raises:
    var paths = call.p[SP_PATHS]
    var d = call.p[SP_D]
    var own = _ints(d)
    var tapes = StepTapes(paths, 1 + d, call.p[SP_ASK_ROOM])
    var sizes = sde_ints(call.p)
    var words = sd_words(IPtr(unsafe_from_address=Int(sizes.unsafe_ptr())))
    var ws = List[Float32](length=paths * words, fill=Float32(0))
    var iw = List[Int32](length=paths * own, fill=Int32(0))
    var none = List[Int32](length=1, fill=Int32(0))
    var tasks = host_predict_task_count_work(paths, paths * max(work, 1))
    var chunk = ceildiv(paths, tasks)
    var y0 = call.y0
    var ys = call.ys
    var ws_at = Int(ws.unsafe_ptr())
    var iw_at = Int(iw.unsafe_ptr())
    var none_at = Int(none.unsafe_ptr())
    var start = True
    var rounds = 0
    while True:  # driver-loop: over the rounds
        rounds += 1
        asked_rounds_checked(rounds, asked.where)
        call.p[SP_ASKS] = len(call.c)
        call.p[SP_ASK_STRIDE] = tapes.stride()
        var block = tapes.behind(call.c, call.p[SP_ASK_STRIDE])
        var ints = sde_ints(call.p)
        var prm = Int(block.unsafe_ptr())
        var spec = Int(ints.unsafe_ptr())

        def task(u: Int) {imm spec, imm prm, imm words, imm own, imm ys, imm y0, imm ws_at, imm iw_at, imm none_at, imm paths, imm d,
                          imm chunk, imm start}:
            for path in range(u * chunk, min(paths, (u + 1) * chunk)):  # native data loop (one host task's paths)
                sd_solve[True](UF32P(unsafe_from_address=y0).unsafe_offset(path * d), UF32P(unsafe_from_address=prm),
                               IPtr(unsafe_from_address=spec), UF32P(unsafe_from_address=ws_at).unsafe_offset(path * words),
                               IPtr(unsafe_from_address=iw_at).unsafe_offset(path * own), IPtr(unsafe_from_address=none_at),
                               UF32P(unsafe_from_address=ys), path, start, path)

        host_parallelize(task, tasks)
        _ = len(block)
        _ = len(ints)
        start = False
        if not _answered(tapes, iw_at, paths, d, asked, runs, place):
            break
    _counted(call, iw, 0, paths, own)
    _ = len(ws)
    _ = len(none)
    _ = len(sizes)


def _device(mut call: SdeCall, asked: AskedSteps, runs: AskedRuns, place: List[Int]) raises:
    comptime if MEMBER_ROUTE_COLUMN_HOST:  # (no launch is compiled in a CPU library)
        raise Error("RuntimeError: mojolearn core: sdeint's launches in the CPU library")
    else:
        var ctx = sequence_ctx()
        var paths = call.p[SP_PATHS]
        var d = call.p[SP_D]
        var own = _ints(d)
        var sizes = sde_ints(call.p)
        var words = sd_words(IPtr(unsafe_from_address=Int(sizes.unsafe_ptr())))
        var most = opt_range(words + own, paths)
        var y0 = lent_words[DType.float32](ctx, call.y0, call.state_words(), call.y0_there)
        var ys = answer_words[DType.float32](ctx, call.ys, call.answer_words(), call.there)
        var ws = ctx.enqueue_create_buffer[DType.float32](most * words)
        var iw = ctx.enqueue_create_buffer[DType.int32](most * own)
        var none = ctx.enqueue_create_buffer[DType.int32](1)
        var home = List[Int32](length=most * own, fill=Int32(0))
        var first = 0
        while first < paths:  # driver-loop: over the ranges of a call (one unless it is huge)
            var count = min(most, paths - first)
            var tapes = StepTapes(count, 1 + d, call.p[SP_ASK_ROOM])
            var start = True
            var rounds = 0
            while True:  # driver-loop: over the rounds
                rounds += 1
                asked_rounds_checked(rounds, asked.where)
                call.p[SP_ASKS] = len(call.c)
                call.p[SP_ASK_STRIDE] = tapes.stride()
                var block = tapes.behind(call.c, call.p[SP_ASK_STRIDE])
                var ints = sde_ints(call.p)
                var spec = transfer_upload_list[DType.int32](ctx, ints, len(ints), len(ints))
                var prm = transfer_upload_list[DType.float32](ctx, block, len(block), len(block))
                ctx.enqueue_function[sde_asked_kernel](
                    y0.unsafe_ptr(), prm.unsafe_ptr(), spec.unsafe_ptr(), ws.unsafe_ptr(), iw.unsafe_ptr(), none.unsafe_ptr(),
                    ys.unsafe_ptr(), Int32(first), Int32(count), Int32(1 if start else 0),
                    grid_dim=(ceildiv(max(count, 1), _TPB), 1, 1), block_dim=(_TPB, 1, 1))
                transfer_download_i32_into[_INT_POOL](ctx, iw, count * own,
                                                      MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(home.unsafe_ptr())))
                _ = spec^  # read by the launch the download waited for
                _ = prm^
                _ = len(block)
                _ = len(ints)
                start = False
                if not _answered(tapes, Int(home.unsafe_ptr()), count, d, asked, runs, place):
                    break
            _counted(call, home, first, count, own)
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
