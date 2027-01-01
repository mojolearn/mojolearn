# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE CALL OF propagate ON ITS COLUMN: the stages of differentiate/propagate_body.mojo in order, each split over the host's cores or launched, a
thread a cell. The bodies are one, so the words are the same. An array a session lends is read where it lies (a float32 one widened there), and
the answers of such a call stay on the device (core/device_lent.mojo). A call of very many points evaluates them in ranges whose workspace fits.
No state."""
from std.math import ceildiv
from core.device_lent import answer_land, answer_words
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.launch_words import launch_tid
from core.lent_operand import words_up
from core.member_dtypes import MEMBER_F64
from core.session_context import sequence_ctx
from core.transfer import transfer_upload_list
from differentiate.call import DqArray
from differentiate.propagate_body import (
    PG_M, PG_METHOD, PG_N, PG_NODES, PG_P, PG_SLOTS, PG_TERMS, PM_LINEAR, PS_ASK, PS_COEF, PS_COV, PS_DEVIATE, PS_DEVIATE_LISTED, PS_FACTOR,
    PS_HALF, PS_MEAN, PS_ROW, PS_TAKE, PS_VALUE, PS_WEIGHT, PS_WEIGHT_LISTED, PgRun, pg_cell, pg_words,
)
from differentiate.words import PI, PW
from max.gpu.host import DeviceBuffer, DeviceContext
from optimize.points_asked_plan import PointsPlace
from optimize.points_asked_run import PointsDevice, PointsHost, points_span
from optimize.words import opt_range

comptime _TPB = 64


struct PgCall(Movable):
    """The words of differentiate/propagate_body.mojo and where the caller's arrays and the answers lie."""
    var p: List[Int32]
    var numbers: List[UInt64]
    var mean: DqArray
    var cov: DqArray
    var args: DqArray
    var to_mean: Int   # the answers' addresses
    var to_cov: Int
    var to_jac: Int       # linear, else 0
    var to_deviates: Int  # the others, else 0
    var to_coef: Int      # pce, else 0
    var to_weights: Int
    var there: Bool    # they are device memory
    var work: Int      # the scalar operations of one evaluation
    var asked: List[PointsPlace]  # a program that calls functions of the library (one place)
    var where: String

    def __init__(out self, var p: List[Int32], var numbers: List[UInt64], mean: DqArray, cov: DqArray, args: DqArray, work: Int, where: String):
        self.p = p^
        self.numbers = numbers^
        self.mean = mean.copy()
        self.cov = cov.copy()
        self.args = args.copy()
        self.to_mean = 0
        self.to_cov = 0
        self.to_jac = 0
        self.to_deviates = 0
        self.to_coef = 0
        self.to_weights = 0
        self.there = mean.lent != 0 or cov.lent != 0 or args.lent != 0
        self.work = work
        self.asked = List[PointsPlace]()
        self.where = where.copy()

    def says(self, w: Int) -> Int:
        return Int(self.p[w])

    def linear(self) -> Bool:
        return self.says(PG_METHOD) == PM_LINEAR

    def work_room(self) -> Int:
        """The factor, or J S."""
        return self.says(PG_N) * (self.says(PG_M) if self.linear() else self.says(PG_N))


# ================================================================================================ the host


def _host_stage[S: Int](r: PgRun, units: Int, each: Int, slots: Int):
    """The stage's cells across the cores, each of about `each` operations."""
    var tasks = max(host_predict_task_count_work(units, units * each), 1)
    var chunk = host_predict_chunk(units, tasks)
    var words = pg_words[S](slots)

    def task(t: Int) {imm r, imm units, imm chunk, imm words}:
        var held = List[UInt64](unsafe_uninit_length=words)
        var ws = PW(unsafe_from_address=Int(held.unsafe_ptr()))
        for u in range(t * chunk, min((t + 1) * chunk, units)):  # native data loop (this task's cells)
            pg_cell[S](r, u, ws)
        _ = len(held)

    host_parallelize(task, tasks, units * each)


def _host_asked(call: PgCall, r: PgRun, units: Int, slots: Int) raises:
    """The evaluations of a program that calls the library: asked, replayed and taken, a range of points at a time."""
    var most = points_span(units, 1, units)
    var held = List[UInt64](length=most * slots, fill=UInt64(0))
    var at = Int(held.unsafe_ptr())
    var replay = PointsHost(call.asked[0].copy(), call.where)
    var first = 0
    while first < units:  # driver-loop: over the ranges of a call (one unless it is huge)
        var part = min(most, units - first)
        var tasks = max(host_predict_task_count_work(part, part * slots), 1)
        var chunk = host_predict_chunk(part, tasks)

        def ask(t: Int) {imm r, imm at, imm slots, imm first, imm part, imm chunk}:
            for u in range(t * chunk, min((t + 1) * chunk, part)):  # native data loop (this task's points)
                pg_cell[PS_ASK](r, first + u, PW(unsafe_from_address=at).unsafe_offset(u * slots))

        host_parallelize(ask, tasks, part * slots)
        replay.answer[DType.uint64](at, part, slots, call.linear())

        def take(t: Int) {imm r, imm at, imm slots, imm first, imm part, imm chunk}:
            for u in range(t * chunk, min((t + 1) * chunk, part)):  # native data loop (this task's points)
                pg_cell[PS_TAKE](r, first + u, PW(unsafe_from_address=at).unsafe_offset(u * slots))

        host_parallelize(take, tasks, part * slots)
        first += part
    _ = len(held)  # read and written through its address above


def pg_run_host(call: PgCall) raises:
    """The call on the CPU library; the answers are written in place."""
    var n = call.says(PG_N)
    var m = call.says(PG_M)
    var points = call.says(PG_P)
    var slots = call.says(PG_SLOTS)
    var linear = call.linear()
    var terms = call.says(PG_TERMS)  # (0 but of pce)
    var work = List[UInt64](length=call.work_room(), fill=UInt64(0))
    var values = List[UInt64](length=1 if linear else points * m, fill=UInt64(0))
    var none = List[UInt64](length=1, fill=UInt64(0))  # what stands for an array the call does not have
    var spare = Int(none.unsafe_ptr())
    var r = PgRun(
        PW(unsafe_from_address=Int(call.numbers.unsafe_ptr())), PI(unsafe_from_address=Int(call.p.unsafe_ptr())),
        PW(unsafe_from_address=call.mean.at), PW(unsafe_from_address=call.cov.at),
        PW(unsafe_from_address=call.args.at if call.args.words > 0 else spare), PW(unsafe_from_address=Int(work.unsafe_ptr())),
        PW(unsafe_from_address=spare if linear else call.to_deviates), PW(unsafe_from_address=Int(values.unsafe_ptr())),
        PW(unsafe_from_address=call.to_jac if linear else spare), PW(unsafe_from_address=call.to_mean), PW(unsafe_from_address=call.to_cov),
        PW(unsafe_from_address=call.to_coef if terms > 0 else spare), PW(unsafe_from_address=call.to_weights if terms > 0 else spare))
    var listed = terms > 0 and call.says(PG_NODES) == 0  # (pce over a sparse grid, whose points are listed: lane w1419)
    if not linear:
        _host_stage[PS_FACTOR](r, 1, n * n * n, slots)
        if listed:
            _host_stage[PS_DEVIATE_LISTED](r, points * n, 4, slots)
        else:
            _host_stage[PS_DEVIATE](r, points * n, 40, slots)
    if len(call.asked) > 0:
        _host_asked(call, r, points, slots)
    elif linear:
        _host_stage[PS_ROW](r, m, 3 * call.work, slots)
    else:
        _host_stage[PS_VALUE](r, points, call.work + n * n, slots)
    if linear:
        _host_stage[PS_HALF](r, m * n, 4 * n, slots)
    else:
        if listed:
            _host_stage[PS_WEIGHT_LISTED](r, terms * points, 24 * n, slots)
        elif terms > 0:
            _host_stage[PS_WEIGHT](r, terms * points, 4 * n, slots)
        if terms > 0:
            _host_stage[PS_COEF](r, terms * m, 2 * points, slots)
        _host_stage[PS_MEAN](r, m, 2 * points, slots)
    _host_stage[PS_COV](r, m * m, 4 * (n if linear else (terms if terms > 0 else points)), slots)
    _ = len(call.numbers)  # each read through its address above
    _ = len(call.p)
    _ = len(work)
    _ = len(values)
    _ = len(none)


# ================================================================================================ the device


def pg_kernel[S: Int](prm: PW, spec: PI, mean: PW, cov: PW, args: PW, work: PW, deviates: PW, values: PW, jac: PW, to_mean: PW, to_cov: PW,
                      coef: PW, weights: PW, ws: PW, words: Int64, first: Int64, count: Int64):
    """Cell first + t on thread t, its workspace the `words` words of slice t."""
    var t = launch_tid()
    if t >= Int(count):
        return
    pg_cell[S](PgRun(prm, spec, mean, cov, args, work, deviates, values, jac, to_mean, to_cov, coef, weights), Int(first) + t,
               ws.unsafe_offset(t * Int(words)))


struct _There(Movable):
    """The call's buffers."""
    var ctx: DeviceContext
    var prm: DeviceBuffer[DType.uint64]
    var spec: DeviceBuffer[DType.int32]
    var mean: DeviceBuffer[DType.uint64]
    var cov: DeviceBuffer[DType.uint64]
    var args: DeviceBuffer[DType.uint64]
    var work: DeviceBuffer[DType.uint64]
    var deviates: DeviceBuffer[DType.uint64]
    var values: DeviceBuffer[DType.uint64]
    var jac: DeviceBuffer[DType.uint64]
    var to_mean: DeviceBuffer[DType.uint64]
    var to_cov: DeviceBuffer[DType.uint64]
    var coef: DeviceBuffer[DType.uint64]
    var weights: DeviceBuffer[DType.uint64]
    var ws: DeviceBuffer[DType.uint64]
    var most: Int   # the evaluations one launch makes

    def __init__(out self, call: PgCall) raises:
        var n = call.says(PG_N)
        var m = call.says(PG_M)
        var points = call.says(PG_P)
        var slots = call.says(PG_SLOTS)
        var linear = call.linear()
        var ctx = sequence_ctx()
        self.ctx = ctx.copy()
        self.prm = transfer_upload_list[DType.uint64](ctx, call.numbers, len(call.numbers), len(call.numbers))
        self.spec = transfer_upload_list[DType.int32](ctx, call.p, len(call.p), len(call.p))
        self.mean = words_up[DType.uint64](ctx, call.mean.at, call.mean.words, call.mean.lent, 0)
        self.cov = words_up[DType.uint64](ctx, call.cov.at, call.cov.words, call.cov.lent, 0)
        self.args = words_up[DType.uint64](ctx, call.args.at, call.args.words, call.args.lent, 0)
        self.work = ctx.enqueue_create_buffer[DType.uint64](call.work_room())
        self.deviates = answer_words[DType.uint64](ctx, call.to_deviates, 0 if linear else points * n, call.there)
        self.values = ctx.enqueue_create_buffer[DType.uint64](1 if linear else points * m)
        self.jac = answer_words[DType.uint64](ctx, call.to_jac, m * n if linear else 0, call.there)
        self.to_mean = answer_words[DType.uint64](ctx, call.to_mean, m, call.there)
        self.to_cov = answer_words[DType.uint64](ctx, call.to_cov, m * m, call.there)
        var terms = call.says(PG_TERMS)
        self.coef = answer_words[DType.uint64](ctx, call.to_coef, terms * m, call.there)
        self.weights = answer_words[DType.uint64](ctx, call.to_weights, terms * points, call.there)
        var swept = linear and len(call.asked) == 0
        var units = m if swept else points
        var per = 2 * slots if swept else slots
        self.most = opt_range(2 * per, units)
        if len(call.asked) > 0:
            self.most = points_span(units, 1, self.most)
        self.ws = ctx.enqueue_create_buffer[DType.uint64](self.most * per)

    def launch[S: Int](mut self, units: Int, first: Int, slots: Int) raises:
        """`units` cells of the stage from `first` on."""
        self.ctx.enqueue_function[pg_kernel[S]](
            self.prm.unsafe_ptr(), self.spec.unsafe_ptr(), self.mean.unsafe_ptr(), self.cov.unsafe_ptr(), self.args.unsafe_ptr(),
            self.work.unsafe_ptr(), self.deviates.unsafe_ptr(), self.values.unsafe_ptr(), self.jac.unsafe_ptr(), self.to_mean.unsafe_ptr(),
            self.to_cov.unsafe_ptr(), self.coef.unsafe_ptr(), self.weights.unsafe_ptr(), self.ws.unsafe_ptr(), Int64(pg_words[S](slots)), Int64(first), Int64(units),
            grid_dim=(ceildiv(max(units, 1), _TPB), 1, 1), block_dim=(_TPB, 1, 1))


def _evaluated(mut d: _There, call: PgCall, units: Int, slots: Int) raises:
    """Every evaluation of the call, a range at a time."""
    var first = 0
    if len(call.asked) > 0:
        var replay = PointsDevice(call.asked[0].copy(), call.where, d.ctx)
        while first < units:  # driver-loop: over the ranges of a call (one unless it is huge)
            var part = min(d.most, units - first)
            d.launch[PS_ASK](part, first, slots)
            replay.answer[DType.uint64](d.ws, part, slots, call.linear())
            d.launch[PS_TAKE](part, first, slots)
            first += part
        d.ctx.synchronize()  # (the replay's own words are read until here)
        return
    while first < units:  # driver-loop: over the ranges of a call (one unless it is huge)
        var part = min(d.most, units - first)
        if call.linear():
            d.launch[PS_ROW](part, first, slots)
        else:
            d.launch[PS_VALUE](part, first, slots)
        first += part


def pg_run_device(call: PgCall) raises:
    """The call on a GPU library."""
    var n = call.says(PG_N)
    var m = call.says(PG_M)
    var points = call.says(PG_P)
    var slots = call.says(PG_SLOTS)
    var linear = call.linear()
    var terms = call.says(PG_TERMS)
    var listed = terms > 0 and call.says(PG_NODES) == 0  # (as pg_run_host's)
    var d = _There(call)
    if not linear:
        d.launch[PS_FACTOR](1, 0, slots)
        if listed:
            d.launch[PS_DEVIATE_LISTED](points * n, 0, slots)
        else:
            d.launch[PS_DEVIATE](points * n, 0, slots)
    _evaluated(d, call, m if linear and len(call.asked) == 0 else points, slots)
    if linear:
        d.launch[PS_HALF](m * n, 0, slots)
    else:
        if listed:
            d.launch[PS_WEIGHT_LISTED](terms * points, 0, slots)
        elif terms > 0:
            d.launch[PS_WEIGHT](terms * points, 0, slots)
        if terms > 0:
            d.launch[PS_COEF](terms * m, 0, slots)
        d.launch[PS_MEAN](m, 0, slots)
    d.launch[PS_COV](m * m, 0, slots)
    answer_land[DType.uint64](d.ctx, d.to_mean, call.to_mean, m, call.there, MEMBER_F64)
    answer_land[DType.uint64](d.ctx, d.to_cov, call.to_cov, m * m, call.there, MEMBER_F64)
    if linear:
        answer_land[DType.uint64](d.ctx, d.jac, call.to_jac, m * n, call.there, MEMBER_F64)
    else:
        answer_land[DType.uint64](d.ctx, d.deviates, call.to_deviates, points * n, call.there, MEMBER_F64)
        if terms > 0:
            answer_land[DType.uint64](d.ctx, d.coef, call.to_coef, terms * m, call.there, MEMBER_F64)
            answer_land[DType.uint64](d.ctx, d.weights, call.to_weights, terms * points, call.there, MEMBER_F64)
    d.ctx.synchronize()
    _ = d^
    _ = len(call.p)
    _ = len(call.numbers)
