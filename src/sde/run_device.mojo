# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The stochastic solvers on the device: one thread a path, SP_LAUNCH steps a launch, the bodies the host column runs
(sde/solve_body.mojo). The launches repeat until every path has ended; between two of them only the paths' few ints are read. A
call of very many paths, or of paths that keep many states, runs in ranges whose workspace fits (`opt_range`).

An array a session lends is read where it lies, and the answers of such a call stay on the device (core/device_lent.mojo)."""
from std.math import ceildiv
from core.device_lent import answer_words, device_view, lent_words, publish_words
from core.hostptr import f32_ptr
from core.launch_words import launch_tid
from core.session_context import sequence_ctx
from core.transfer import TRANSFER_TIER_IDENTICAL, transfer_download_f32_into, transfer_download_i32_into, transfer_upload_list
from max.gpu.host import DeviceBuffer, DeviceContext
from optimize.device import _down_words
from optimize.stepper_call import stepper_dtype
from optimize.words import opt_range
from pkpd.width_steps import WPtr
from sde.brownian import bm_query, bm_query_words
from sde.call import SdeCallOf, sde_ints
from sde.solve_body import sd_pull_path, sd_solve, sd_words
from sde.words import (
    IPtr, IS_FLOOR, IS_LEN, IS_REJECTED, IS_STATE, IS_TAKEN, SD_DONE, SD_PULLED, SD_RUNNING, SP_D, SP_K, SP_KEEP, SP_M, SP_NT,
    SP_PATHS, path_ints, sp,
)
from usermodel.arith import UF32P

comptime _POOL = ("MojolearnSdeStagesIdenticalV1" if TRANSFER_TIER_IDENTICAL else "MojolearnSdeStagesFastV1")
comptime _INT_POOL = ("MojolearnSdeIntStagesIdenticalV1" if TRANSFER_TIER_IDENTICAL else "MojolearnSdeIntStagesFastV1")
comptime _TPB = 64
#: the intervals one launch of sde.brownian_interval takes of a path
comptime _QUERIES = 1024


@always_inline
def _grid(n: Int) -> Int:
    return ceildiv(max(n, 1), _TPB)


def sde_solve_kernel[W: DType](y0: WPtr[W], prm: WPtr[W], spec: IPtr, ws: WPtr[W], iw: IPtr, kept: IPtr, ys: WPtr[W], first: Int32,
                               count: Int32, start: Int32):
    """Path first + t on thread t, its slices t of the workspace, the ints and the kept ticks."""
    var t = launch_tid()
    if t >= Int(count):
        return
    var path = Int(first) + t
    sd_solve[False, W](y0.unsafe_offset(path * sp(spec, SP_D)), prm, spec, ws.unsafe_offset(t * sd_words[W](spec)), iw.unsafe_offset(t * path_ints[W]()),
             kept.unsafe_offset(t * sp(spec, SP_KEEP)), ys, path, start != Int32(0))


def sde_pull_kernel(prm: UF32P, spec: IPtr, ws: UF32P, iw: IPtr, kept: IPtr, given: UF32P, y0_bar: UF32P, args_bar: UF32P,
                    first: Int32, count: Int32, start: Int32):
    var t = launch_tid()
    if t >= Int(count):
        return
    var path = Int(first) + t
    sd_pull_path(prm, spec, ws.unsafe_offset(t * sd_words(spec)), iw.unsafe_offset(t * IS_LEN),
                 kept.unsafe_offset(t * sp(spec, SP_KEEP)), given, y0_bar.unsafe_offset(path * sp(spec, SP_D)),
                 args_bar.unsafe_offset(path * sp(spec, SP_K)), path, start != Int32(0))


def sde_query_kernel[W: DType](prm: WPtr[W], spec: IPtr, ws: WPtr[W], iw: IPtr, w_all: WPtr[W], u_all: WPtr[W], path0: Int32, count: Int32,
                               first: Int32):
    var t = launch_tid()
    if t >= Int(count):
        return
    bm_query[W](prm, spec, ws.unsafe_offset(t * bm_query_words[W](sp(spec, SP_M))), iw.unsafe_offset(t * path_ints[W]()), w_all, u_all,
                Int(path0) + t, Int(first), _QUERIES)


def _floats[W: DType, //](ctx: DeviceContext, call: SdeCallOf[W]) raises -> DeviceBuffer[W]:
    """The call's float block on the device, with args copied into their place behind it where a session lent them."""
    if call.args == 0:
        return transfer_upload_list[W](ctx, call.c, len(call.c), len(call.c))
    var own = len(call.c)
    var count = call.p[SP_K]
    var block = ctx.enqueue_create_buffer[W](own + count)
    var head = block.create_sub_buffer[W](0, own)
    ctx.enqueue_copy(dst_buf=head, src_ptr=call.c.unsafe_ptr())
    var tail = block.create_sub_buffer[W](own, count)
    var lent = device_view[W](ctx, call.args, count)
    ctx.enqueue_copy(dst_buf=tail, src_buf=lent)
    ctx.synchronize()  # (the host's words are read; the other route's upload waits too)
    _ = head^
    _ = tail^
    _ = lent^
    return block^


def _states(ctx: DeviceContext, iw: DeviceBuffer[DType.int32], count: Int, own: Int, mut host: List[Int32], ended: Int) raises -> Bool:
    """The paths' ints, `own` each, home, after their launch; whether every one has ended (`ended`: the state that says so of the backward
    pass, or SD_RUNNING, which no path that has ended forward shows)."""
    transfer_download_i32_into[_INT_POOL](ctx, iw, count * own,
                                          MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(host.unsafe_ptr())))
    for t in range(count):  # driver-loop: over the paths' states (what the next launch has to do)
        var state = Int(host[t * own + IS_STATE])
        if (state == SD_RUNNING) if ended == SD_RUNNING else (state != ended):
            return False
    return True


def _land[W: DType](ctx: DeviceContext, words: DeviceBuffer[W], count: Int, address: Int, there: Bool) raises:
    """An answer's end: published where it stays on the device, else home."""
    if count < 1:
        return
    if there:
        publish_words(ctx, address, count, stepper_dtype[W]())
        return
    comptime if W == DType.float32:
        transfer_download_f32_into[_POOL](ctx, rebind[DeviceBuffer[DType.float32]](words), count, f32_ptr(address))
    else:
        _down_words[W](ctx, words, count, address)


def sde_run_device[W: DType, //](mut call: SdeCallOf[W], pulls: Bool) raises:
    """Every path forward and, `pulls` (of float32), its gradient."""
    comptime OWN = path_ints[W]()
    var ctx = sequence_ctx()
    var ints = sde_ints(call.p)
    var paths = call.p[SP_PATHS]
    var keep = call.p[SP_KEEP]
    var host_spec = IPtr(unsafe_from_address=Int(ints.unsafe_ptr()))
    var words = sd_words[W](host_spec)
    var most = opt_range(words * (2 if W == DType.uint64 else 1) + OWN + keep, paths)
    var spec = transfer_upload_list[DType.int32](ctx, ints, len(ints), len(ints))
    var prm = _floats(ctx, call)
    var y0 = lent_words[W](ctx, call.y0, call.state_words(), call.y0_there)
    var ys = answer_words[W](ctx, call.ys, call.answer_words(), call.there and call.ys != 0)
    var ws = ctx.enqueue_create_buffer[W](most * words)
    var iw = ctx.enqueue_create_buffer[DType.int32](most * OWN)
    var kept = ctx.enqueue_create_buffer[DType.int32](max(most * keep, 1))
    var given = lent_words[W](ctx, call.given, call.answer_words() if pulls else 0, call.given_there)
    var y0_bar = answer_words[W](ctx, call.y0_bar, call.state_words() if pulls else 0, call.there)
    var args_bar = answer_words[W](ctx, call.args_bar, call.args_words() if pulls else 0, call.there)
    var states = List[Int32](length=most * OWN, fill=Int32(0))
    var first = 0
    while first < paths:  # driver-loop: over the ranges of a call (one unless it is huge)
        var count = min(most, paths - first)
        var start = True
        var ended = False
        while not ended:  # driver-loop: over the launches of SP_LAUNCH steps a path
            ctx.enqueue_function[sde_solve_kernel[W]](
                y0.unsafe_ptr(), prm.unsafe_ptr(), spec.unsafe_ptr(), ws.unsafe_ptr(), iw.unsafe_ptr(), kept.unsafe_ptr(),
                ys.unsafe_ptr(), Int32(first), Int32(count), Int32(1 if start else 0),
                grid_dim=(_grid(count), 1, 1), block_dim=(_TPB, 1, 1))
            start = False
            ended = _states(ctx, iw, count, OWN, states, SD_RUNNING)
        for t in range(count):  # driver-loop: over the paths' counts (PACK)
            call.taken[first + t] = states[t * OWN + IS_TAKEN]
            call.rejected[first + t] = states[t * OWN + IS_REJECTED]
            call.floor[first + t] = states[t * OWN + IS_FLOOR]
            call.failed[first + t] = Int32(0) if Int(states[t * OWN + IS_STATE]) == SD_DONE else Int32(1)
        comptime if W == DType.float32:
            start = True
            ended = not pulls
            while not ended:  # driver-loop: over the launches of SP_LAUNCH steps a path, backward
                ctx.enqueue_function[sde_pull_kernel](
                    rebind[DeviceBuffer[DType.float32]](prm).unsafe_ptr(), spec.unsafe_ptr(), rebind[DeviceBuffer[DType.float32]](ws).unsafe_ptr(),
                    iw.unsafe_ptr(), kept.unsafe_ptr(), rebind[DeviceBuffer[DType.float32]](given).unsafe_ptr(),
                    rebind[DeviceBuffer[DType.float32]](y0_bar).unsafe_ptr(), rebind[DeviceBuffer[DType.float32]](args_bar).unsafe_ptr(),
                    Int32(first), Int32(count), Int32(1 if start else 0), grid_dim=(_grid(count), 1, 1), block_dim=(_TPB, 1, 1))
                start = False
                ended = _states(ctx, iw, count, OWN, states, SD_PULLED)
        first += count
    if call.ys != 0:
        _land[W](ctx, ys, call.answer_words(), call.ys, call.there)
    if pulls:
        _land[W](ctx, y0_bar, call.state_words(), call.y0_bar, call.there)
        _land[W](ctx, args_bar, call.args_words(), call.args_bar, call.there)
    if call.there:
        ctx.synchronize()
    _ = y0^
    _ = ys^
    _ = prm^
    _ = spec^
    _ = ws^
    _ = iw^
    _ = kept^
    _ = given^
    _ = y0_bar^
    _ = args_bar^
    _ = len(ints)


def bm_run_device[W: DType, //](call: SdeCallOf[W], w_all: Int, u_all: Int, there: Bool) raises:
    """sde.brownian_interval: a thread a path. `there`: the two answers are device memory, written where they stay."""
    var ctx = sequence_ctx()
    var ints = sde_ints(call.p)
    var paths = call.p[SP_PATHS]
    var m = call.p[SP_M]
    var asked = call.p[SP_NT]
    var words = bm_query_words[W](m)
    var most = opt_range(words * (2 if W == DType.uint64 else 1) + path_ints[W](), paths)
    var spec = transfer_upload_list[DType.int32](ctx, ints, len(ints), len(ints))
    var prm = _floats(ctx, call)
    var w = answer_words[W](ctx, w_all, asked * paths * m, there)
    var u = answer_words[W](ctx, u_all, asked * paths * m, there)
    var ws = ctx.enqueue_create_buffer[W](most * words)
    var iw = ctx.enqueue_create_buffer[DType.int32](most * path_ints[W]())
    var first = 0
    while first < paths:  # driver-loop: over the ranges of a call (one unless it is huge)
        var count = min(most, paths - first)
        var at = 0
        while at < asked:  # driver-loop: over the launches of _QUERIES intervals a path
            ctx.enqueue_function[sde_query_kernel[W]](
                prm.unsafe_ptr(), spec.unsafe_ptr(), ws.unsafe_ptr(), iw.unsafe_ptr(), w.unsafe_ptr(), u.unsafe_ptr(),
                Int32(first), Int32(count), Int32(at), grid_dim=(_grid(count), 1, 1), block_dim=(_TPB, 1, 1))
            at += _QUERIES
        first += count
    _land[W](ctx, w, asked * paths * m, w_all, there)
    _land[W](ctx, u, asked * paths * m, u_all, there)
    if there:
        ctx.synchronize()  # (a download waits by itself; the publishing pass is behind this one)
    _ = w^
    _ = u^
    _ = prm^
    _ = spec^
    _ = ws^
    _ = iw^
    _ = len(ints)
