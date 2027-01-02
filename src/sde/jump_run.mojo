# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""sde.sdeint's paths with jumps on this library's column, as sde/run_device.mojo and sde/run_host.mojo run those without: on a device a thread a
path and launches of SP_LAUNCH turns until every path has ended; on the host the paths dealt to the workers. One body (sde/jump_body.mojo). The
solver's own kernels are as they were: a call without jumps enters none of this. No state."""
from std.math import ceildiv
from core.device_lent import answer_words, lent_words
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from core.launch_words import launch_tid
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from core.transfer import TRANSFER_TIER_IDENTICAL, transfer_download_i32_into, transfer_upload_list
from optimize.words import opt_range
from sde.call import SdeCall, sde_ints
from sde.jump_body import jump_ints, jump_solve, jump_words
from sde.run_device import _floats, _land
from sde.words import IPtr, IS_LEN, IS_STATE, IS_TAKEN, SD_DONE, SD_RUNNING, SP_D, SP_PATHS, sp
from usermodel.arith import UF32P

comptime _INT_POOL = ("MojolearnSdeJumpIntStagesIdenticalV1" if TRANSFER_TIER_IDENTICAL else "MojolearnSdeJumpIntStagesFastV1")
comptime _TPB = 64


def jump_kernel(y0: UF32P, prm: UF32P, spec: IPtr, ws: UF32P, iw: IPtr, ys: UF32P, first: Int32, count: Int32, start: Int32):
    """Path first + t on thread t, its slices t of the workspace and the ints."""
    var t = launch_tid()
    if t >= Int(count):
        return
    var path = Int(first) + t
    jump_solve(y0.unsafe_offset(path * sp(spec, SP_D)), prm, spec, ws.unsafe_offset(t * jump_words(spec)), iw.unsafe_offset(t * jump_ints(spec)),
               ys, path, start != Int32(0))


def _device(mut call: SdeCall, mut jumps: List[Int32]) raises:
    var ctx = sequence_ctx()
    var ints = sde_ints(call.p)
    var paths = call.p[SP_PATHS]
    var host_spec = IPtr(unsafe_from_address=Int(ints.unsafe_ptr()))
    var words = jump_words(host_spec)
    var own = jump_ints(host_spec)
    var most = opt_range(words + own, paths)
    var spec = transfer_upload_list[DType.int32](ctx, ints, len(ints), len(ints))
    var prm = _floats(ctx, call)
    var y0 = lent_words[DType.float32](ctx, call.y0, call.state_words(), call.y0_there)
    var ys = answer_words[DType.float32](ctx, call.ys, call.answer_words(), call.there)
    var ws = ctx.enqueue_create_buffer[DType.float32](most * words)
    var iw = ctx.enqueue_create_buffer[DType.int32](most * own)
    var states = List[Int32](length=most * own, fill=Int32(0))
    var first = 0
    while first < paths:  # driver-loop: over the ranges of a call (one unless it is huge)
        var count = min(most, paths - first)
        var start = True
        var running = True
        while running:  # driver-loop: over the launches of SP_LAUNCH turns a path
            ctx.enqueue_function[jump_kernel](
                y0.unsafe_ptr(), prm.unsafe_ptr(), spec.unsafe_ptr(), ws.unsafe_ptr(), iw.unsafe_ptr(), ys.unsafe_ptr(), Int32(first), Int32(count),
                Int32(1 if start else 0), grid_dim=(ceildiv(count, _TPB), 1, 1), block_dim=(_TPB, 1, 1))
            start = False
            transfer_download_i32_into[_INT_POOL](ctx, iw, count * own,
                                                  MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(states.unsafe_ptr())))
            running = False
            for t in range(count):  # driver-loop: over the paths' states (what the next launch has to do)
                if Int(states[t * own + IS_STATE]) == SD_RUNNING:
                    running = True
                    break
        for t in range(count):  # driver-loop: over the paths' counts (PACK)
            call.taken[first + t] = states[t * own + IS_TAKEN]
            call.failed[first + t] = Int32(0) if Int(states[t * own + IS_STATE]) == SD_DONE else Int32(1)
            jumps[first + t] = states[t * own + IS_LEN]
        first += count
    _land(ctx, ys, call.answer_words(), call.ys, call.there)
    if call.there:
        ctx.synchronize()
    _ = y0^
    _ = ys^
    _ = prm^
    _ = spec^
    _ = ws^
    _ = iw^
    _ = len(ints)


@always_inline
def _f(address: Int) -> UF32P:
    return UF32P(unsafe_from_address=address)


@always_inline
def _i(address: Int) -> IPtr:
    return IPtr(unsafe_from_address=address)


def _host(mut call: SdeCall, mut jumps: List[Int32], work: Int) raises:
    var ints = sde_ints(call.p)
    var paths = call.p[SP_PATHS]
    var d = call.p[SP_D]
    var spec = Int(ints.unsafe_ptr())
    var prm = Int(call.c.unsafe_ptr())
    var words = jump_words(_i(spec))
    var own = jump_ints(_i(spec))
    var y0 = call.y0
    var ys = call.ys
    var taken = Int(call.taken.unsafe_ptr())
    var failed = Int(call.failed.unsafe_ptr())
    var jumped = Int(jumps.unsafe_ptr())
    var tasks = host_predict_task_count_work(paths, paths * max(work, 1))
    var chunk = ceildiv(paths, tasks)

    def task(u: Int) {imm spec, imm prm, imm words, imm own, imm y0, imm ys, imm taken, imm failed, imm jumped, imm paths, imm d, imm chunk}:
        var ws = List[Float32](unsafe_uninit_length=words)
        var iw = List[Int32](length=own, fill=Int32(0))
        var wp = _f(Int(ws.unsafe_ptr()))
        var ip = _i(Int(iw.unsafe_ptr()))
        for path in range(u * chunk, min(paths, (u + 1) * chunk)):  # native data loop (one host task's paths)
            var start = True
            while start or Int(ip[unsafe_offset=IS_STATE]) == SD_RUNNING:  # driver-loop: over one path's launches
                jump_solve(_f(y0).unsafe_offset(path * d), _f(prm), _i(spec), wp, ip, _f(ys), path, start)
                start = False
            _i(taken)[unsafe_offset=path] = ip[unsafe_offset=IS_TAKEN]
            _i(failed)[unsafe_offset=path] = Int32(0 if Int(ip[unsafe_offset=IS_STATE]) == SD_DONE else 1)
            _i(jumped)[unsafe_offset=path] = ip[unsafe_offset=IS_LEN]
        _ = ws^
        _ = iw^

    host_parallelize(task, tasks)
    _ = len(ints)
    _ = len(call.c)
    _ = len(call.taken)
    _ = len(call.failed)
    _ = len(jumps)


def jump_run(mut call: SdeCall, mut jumps: List[Int32], work: Int) raises:
    """Every path; `jumps`, a number a path, how often each jumped. `work`: one path's scalar operations, for the host's task count."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _host(call, jumps, work)
    else:
        _device(call, jumps)
