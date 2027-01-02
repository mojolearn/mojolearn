# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""kinetics.simulate_network's paths on this library's column: on a device a thread a path, NP_LAUNCH turns a launch, repeated until every path has
ended, in ranges whose workspace fits; on the host the paths dealt to the workers in contiguous ranges. One body (sde/network_body.mojo); which
thread or worker runs a path changes no word. Paths whose events differ in number stay in one launch: one that has ended returns at once.
Between two launches two ints a path come home, its state and its steps, by which the host decides whether another is needed: one wait for
every NP_LAUNCH turns of the longest path, at most max_steps / NP_LAUNCH and one for every NP_LAUNCH times of ts.

An array a session lends is read where it lies, and the answers of such a call stay on the device (core/device_lent.mojo). No state."""
from std.math import ceildiv
from core.device_lent import answer_land, answer_words, device_view, lent_words
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from core.launch_words import launch_tid
from core.member_dtypes import MEMBER_F32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from core.transfer import TRANSFER_TIER_IDENTICAL, transfer_download_i32_into, transfer_upload_list
from optimize.words import opt_range
from sde.network_body import net_solve
from sde.network_words import (
    IPtr, NET_RUNNING, NI_STATE, NI_TAKEN, NP_NT, NP_P, NP_PATHS, NP_S, NP_SCORE, NP_STRIDE, SSA_DIRECT, SSA_LEAP, SSA_NEXT, net_ints, net_place, np,
)
from usermodel.arith import UF32P

comptime _INT_POOL = ("MojolearnSdeNetworkIntStagesIdenticalV1" if TRANSFER_TIER_IDENTICAL else "MojolearnSdeNetworkIntStagesFastV1")
comptime _TPB = 64


struct NetCall(Movable):
    """The words of a call, and where the caller's arrays and the answers are. `*_there`: device memory."""

    var spec: List[Int32]
    var prm: List[Float32]
    var y0: Int
    var y0_there: Bool
    var rates: Int         # rates that lie on the device, whose words `prm` does not hold: their place is behind it (0: none)
    var ys: Int
    var scores: Int        # (0: not asked)
    var there: Bool        # the answers are device memory
    var taken: List[Int32]   # what each path's turns came to
    var ended: List[Int32]   # and how it ended (NET_*)

    def __init__(out self, var spec: List[Int32], var prm: List[Float32]):
        var paths = Int(spec[NP_PATHS])
        self.spec = spec^
        self.prm = prm^
        self.y0 = 0
        self.y0_there = False
        self.rates = 0
        self.ys = 0
        self.scores = 0
        self.there = False
        self.taken = List[Int32](length=paths, fill=Int32(0))
        self.ended = List[Int32](length=paths, fill=Int32(0))

    def word(self, k: Int) -> Int:
        return Int(self.spec[k])

    def first_words(self) -> Int:
        """The floats of y0."""
        return self.word(NP_S) * (self.word(NP_PATHS) if self.word(NP_STRIDE) != 0 else 1)

    def rows(self) -> Int:
        return self.word(NP_NT) * self.word(NP_PATHS)


def net_kernel[METHOD: Int, PROGRAM: Bool](y0: UF32P, prm: UF32P, spec: IPtr, ws: UF32P, iw: IPtr, ends: IPtr, ys: UF32P, scores: UF32P,
                                           first: Int32, count: Int32, start: Int32):
    """Path first + t on thread t, its slices t of the workspace and the ints; its state and its steps into ends[2 t ..], which the host reads."""
    var t = launch_tid()
    if t >= Int(count):
        return
    var path = Int(first) + t
    var own = iw.unsafe_offset(t * net_ints(spec))
    net_solve[METHOD, PROGRAM](y0.unsafe_offset(path * np(spec, NP_STRIDE)), prm, spec, ws.unsafe_offset(t * net_place(spec).words), own, ys, scores,
                               path, start != Int32(0))
    ends[unsafe_offset=2 * t] = own[unsafe_offset=NI_STATE]
    ends[unsafe_offset=2 * t + 1] = own[unsafe_offset=NI_TAKEN]


def _device[METHOD: Int, PROGRAM: Bool](mut call: NetCall) raises:
    var ctx = sequence_ctx()
    var host_spec = IPtr(unsafe_from_address=Int(call.spec.unsafe_ptr()))
    var words = net_place(host_spec).words
    var ints = net_ints(host_spec)
    var paths = call.word(NP_PATHS)
    var most = opt_range(words + ints, paths)
    var spec = transfer_upload_list[DType.int32](ctx, call.spec, len(call.spec), len(call.spec))
    # the float block, with rates a session lent copied into their place behind the host's words
    var own = len(call.prm)
    var behind = call.word(NP_P) if call.rates != 0 else 0
    var prm = ctx.enqueue_create_buffer[DType.float32](own + behind)
    var head = prm.create_sub_buffer[DType.float32](0, own)
    ctx.enqueue_copy(dst_buf=head, src_ptr=call.prm.unsafe_ptr())
    if behind > 0:
        var tail = prm.create_sub_buffer[DType.float32](own, behind)
        var lent = device_view[DType.float32](ctx, call.rates, behind)
        ctx.enqueue_copy(dst_buf=tail, src_buf=lent)
        ctx.synchronize()  # (the two views are read; once a call, as sde/run_device.mojo `_floats`)
        _ = tail^
        _ = lent^
    var score_words = call.rows() * call.word(NP_P) if call.scores != 0 else 0
    var y0 = lent_words[DType.float32](ctx, call.y0, call.first_words(), call.y0_there)
    var ys = answer_words[DType.float32](ctx, call.ys, call.rows() * call.word(NP_S), call.there)
    var scores = answer_words[DType.float32](ctx, call.scores, score_words, call.there)
    var ws = ctx.enqueue_create_buffer[DType.float32](most * words)
    var iw = ctx.enqueue_create_buffer[DType.int32](most * ints)
    var ends = ctx.enqueue_create_buffer[DType.int32](most * 2)
    var states = List[Int32](length=most * 2, fill=Int32(0))
    var first = 0
    while first < paths:  # driver-loop: over the ranges of a call (one unless it is huge)
        var count = min(most, paths - first)
        var start = True
        var running = True
        while running:  # driver-loop: over the launches of NP_LAUNCH turns a path
            ctx.enqueue_function[net_kernel[METHOD, PROGRAM]](
                y0.unsafe_ptr(), prm.unsafe_ptr(), spec.unsafe_ptr(), ws.unsafe_ptr(), iw.unsafe_ptr(), ends.unsafe_ptr(), ys.unsafe_ptr(),
                scores.unsafe_ptr(), Int32(first), Int32(count), Int32(1 if start else 0), grid_dim=(ceildiv(count, _TPB), 1, 1),
                block_dim=(_TPB, 1, 1))
            start = False
            transfer_download_i32_into[_INT_POOL](ctx, ends, count * 2,
                                                  MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(states.unsafe_ptr())))
            running = False
            for t in range(count):  # driver-loop: over the paths' states (what the next launch has to do)
                if Int(states[2 * t]) == NET_RUNNING:
                    running = True
                    break
        for t in range(count):  # driver-loop: over the paths' ends (PACK)
            call.ended[first + t] = states[2 * t]
            call.taken[first + t] = states[2 * t + 1]
        first += count
    answer_land(ctx, ys, call.ys, call.rows() * call.word(NP_S), call.there, MEMBER_F32)
    answer_land(ctx, scores, call.scores, score_words, call.there, MEMBER_F32)
    ctx.synchronize()
    _ = head^
    _ = y0^
    _ = ys^
    _ = scores^
    _ = prm^
    _ = spec^
    _ = ws^
    _ = iw^
    _ = ends^
    _ = len(states)
    _ = len(call.spec)
    _ = len(call.prm)


@always_inline
def _f(address: Int) -> UF32P:
    return UF32P(unsafe_from_address=address)


@always_inline
def _i(address: Int) -> IPtr:
    return IPtr(unsafe_from_address=address)


def _host[METHOD: Int, PROGRAM: Bool](mut call: NetCall, work: Int) raises:
    var spec = Int(call.spec.unsafe_ptr())
    var prm = Int(call.prm.unsafe_ptr())
    var words = net_place(_i(spec)).words
    var ints = net_ints(_i(spec))
    var paths = call.word(NP_PATHS)
    var stride = call.word(NP_STRIDE)
    var y0 = call.y0
    var ys = call.ys
    var none = List[Float32](length=1, fill=Float32(0))  # (scores that nobody asked for are never written)
    var scores = call.scores if call.scores != 0 else Int(none.unsafe_ptr())
    var taken = Int(call.taken.unsafe_ptr())
    var ended = Int(call.ended.unsafe_ptr())
    var tasks = host_predict_task_count_work(paths, paths * max(work, 1))
    var chunk = ceildiv(paths, tasks)

    def task(u: Int) {imm spec, imm prm, imm words, imm ints, imm paths, imm stride, imm y0, imm ys, imm scores, imm taken, imm ended, imm chunk}:
        var ws = List[Float32](unsafe_uninit_length=words)
        var iw = List[Int32](length=ints, fill=Int32(0))
        var wp = _f(Int(ws.unsafe_ptr()))
        var ip = _i(Int(iw.unsafe_ptr()))
        for path in range(u * chunk, min(paths, (u + 1) * chunk)):  # native data loop (one host task's paths)
            var start = True
            while start or Int(ip[unsafe_offset=NI_STATE]) == NET_RUNNING:  # driver-loop: over one path's launches
                net_solve[METHOD, PROGRAM](_f(y0).unsafe_offset(path * stride), _f(prm), _i(spec), wp, ip, _f(ys), _f(scores), path, start)
                start = False
            _i(taken)[unsafe_offset=path] = ip[unsafe_offset=NI_TAKEN]
            _i(ended)[unsafe_offset=path] = ip[unsafe_offset=NI_STATE]
        _ = ws^
        _ = iw^

    host_parallelize(task, tasks)
    _ = len(none)
    _ = len(call.spec)
    _ = len(call.prm)
    _ = len(call.taken)
    _ = len(call.ended)


def _run[METHOD: Int](mut call: NetCall, program: Bool, work: Int) raises:
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if program:
            _host[METHOD, True](call, work)
        else:
            _host[METHOD, False](call, work)
    else:
        if program:
            _device[METHOD, True](call)
        else:
            _device[METHOD, False](call)


def net_run(mut call: NetCall, method: Int, program: Bool, work: Int) raises:
    """Every path. `work`: one path's scalar operations, for the host's task count."""
    if method == SSA_DIRECT:
        _run[SSA_DIRECT](call, program, work)
    elif method == SSA_NEXT:
        _run[SSA_NEXT](call, program, work)
    else:
        _run[SSA_LEAP](call, program, work)
