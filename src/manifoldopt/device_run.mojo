# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""mojolearn.manifoldopt on the device: one thread a unit, the bodies the host column runs (manifoldopt/unit_cells.mojo). A call is one launch, a
whole optimization included: a problem's iterations run in its thread and nothing is read back between two of them. A cost that calls functions of
the library is a launch and a replay an evaluation, and one word comes home a round: whether a problem goes on. A call of very many units runs in
ranges whose workspace fits (`opt_range`). An array a session lends is read where it lies (a float32 one widened there), and the
answers of such a call stay on the device (core/device_lent.mojo). No state."""
from std.atomic import Atomic
from std.math import ceildiv
from core.device_lent import answer_land, answer_words
from core.launch_words import launch_tid
from core.lent_operand import words_up
from core.member_dtypes import MEMBER_F64, MEMBER_I32
from core.session_context import sequence_ctx
from core.transfer import transfer_upload_list
from manifoldopt.call import MoCall
from manifoldopt.unit_cells import mo_advance, mo_begin, mo_publish, mo_take, mo_tape_unit
from manifoldopt.words import JOB_SOLVE, MO_LIVE_PACKED, PI, PW
from max.gpu.host import DeviceBuffer, DeviceContext
from optimize.points_asked_cells import EV_ASK, EV_PLAN
from optimize.points_asked_run import PointsDevice, points_span
from optimize.words import opt_range

comptime _TPB = 64


@always_inline
def _grid(n: Int) -> Int:
    return ceildiv(max(n, 1), _TPB)


def mo_tape_kernel[PULL: Bool](spec: PI, num: PW, in0: PW, in1: PW, in2: PW, in3: PW, in4: PW, out0: PW, out1: PW, out2: PW, out3: PW, ws: PW,
                               stride: Int64, first: Int64, count: Int64):
    """An operation of a manifold: unit first + t on thread t, its workspace slice t."""
    var t = launch_tid()
    if t >= Int(count):
        return
    mo_tape_unit[PULL](Int(first) + t, spec, num, in0, in1, in2, in3, in4, out0, out1, out2, out3, ws.unsafe_offset(t * Int(stride)))


def mo_cost_kernel[PULL: Bool](spec: PI, num: PW, in0: PW, in1: PW, in2: PW, in3: PW, in4: PW, out0: PW, out1: PW, out2: PW, out3: PW, ended: PI,
                               iterations: PI, evaluations: PI, ws: PW, stride: Int64, scratch: Int64, first: Int64, count: Int64):
    """A job that evaluates a cost by its own plan, whole."""
    var t = launch_tid()
    if t >= Int(count):
        return
    var u = Int(first) + t
    var scr = ws.unsafe_offset(t * Int(stride))
    var w = scr.unsafe_offset(Int(scratch))
    mo_begin(u, spec, num, in0, in1, in2, in3, in4, w)
    _ = mo_advance[EV_PLAN](u, spec, num, w, scr)
    mo_publish[PULL](u, spec, num, in4, out0, out1, out2, out3, ended, iterations, evaluations, w)


def mo_step_kernel(spec: PI, num: PW, in0: PW, in1: PW, in2: PW, in3: PW, in4: PW, ws: PW, flag: PI, stride: Int64, scratch: Int64, first: Int64,
                   count: Int64, round: Int32):
    """A round of a cost that calls the library: the answer taken (the first round begins the unit), then on to the next evaluation. `flag`: the
    number of the last round in which a unit asked one (every thread that writes it writes the same)."""
    var t = launch_tid()
    if t >= Int(count):
        return
    var u = Int(first) + t
    var scr = ws.unsafe_offset(t * Int(stride))
    var w = scr.unsafe_offset(Int(scratch))
    if round == Int32(1):
        mo_begin(u, spec, num, in0, in1, in2, in3, in4, w)
    else:
        mo_take(spec, num, w, scr)
    if mo_advance[EV_ASK](u, spec, num, w, scr):
        flag[unsafe_offset=0] = round


def mo_live_kernel(spec: PI, num: PW, in0: PW, in1: PW, in2: PW, in3: PW, in4: PW, ws: PW, held: PW, next_held: PW, order: PI, next_order: PI,
                   live: PI, stride: Int64, scratch: Int64, first: Int64, count: Int64, round: Int32):
    """MO_LIVE_PACKED. `mo_step_kernel` of the units that go on alone: thread t takes the unit `order` names and the answer `held` has at t, and a
    unit that asks again puts itself and its question at the next free place of the other two. Which place that is depends on the threads;
    no answer does (optimize/points_asked_run.mojo: a point's is the same whatever the others are)."""
    var t = launch_tid()
    if t >= Int(count):
        return
    var wide = Int(scratch)
    var s = t if round == Int32(1) else Int(order[unsafe_offset=t])
    var scr = ws.unsafe_offset(s * Int(stride))
    var w = scr.unsafe_offset(wide)
    if round == Int32(1):
        mo_begin(Int(first) + s, spec, num, in0, in1, in2, in3, in4, w)
    else:
        for e in range(wide):  # small-loop(a unit's question and its answer)
            scr[unsafe_offset=e] = held[unsafe_offset=t * wide + e]
        mo_take(spec, num, w, scr)
    if mo_advance[EV_ASK](Int(first) + s, spec, num, w, scr):
        var place = Int(Atomic.fetch_add(live, Int32(1)))
        next_order[unsafe_offset=place] = Int32(s)
        for e in range(wide):  # small-loop(as above)
            next_held[unsafe_offset=place * wide + e] = scr[unsafe_offset=e]


@always_inline
def _at[T: DType](mut buf: DeviceBuffer[T]) -> MutPointer[Scalar[T], MutUntrackedOrigin]:
    """Where a buffer of a list lies, for a launch: two tracked pointers into one list are refused as one. The list is held to the wait."""
    return buf.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()


def mo_publish_kernel[PULL: Bool](spec: PI, num: PW, in4: PW, out0: PW, out1: PW, out2: PW, out3: PW, ended: PI, iterations: PI, evaluations: PI,
                                  ws: PW, stride: Int64, scratch: Int64, first: Int64, count: Int64):
    var t = launch_tid()
    if t >= Int(count):
        return
    mo_publish[PULL](Int(first) + t, spec, num, in4, out0, out1, out2, out3, ended, iterations, evaluations,
                     ws.unsafe_offset(t * Int(stride) + Int(scratch)))


def _run[PULL: Bool](call: MoCall) raises:
    var ctx = sequence_ctx()
    var spec = transfer_upload_list[DType.int32](ctx, call.spec, len(call.spec), len(call.spec))
    var num = transfer_upload_list[DType.uint64](ctx, call.num, len(call.num), len(call.num))
    var in0 = words_up[DType.uint64](ctx, call.at[0], call.words[0], call.lent[0], 0)
    var in1 = words_up[DType.uint64](ctx, call.at[1], call.words[1], call.lent[1], 0)
    var in2 = words_up[DType.uint64](ctx, call.at[2], call.words[2], call.lent[2], 0)
    var in3 = words_up[DType.uint64](ctx, call.at[3], call.words[3], call.lent[3], 0)
    var in4 = words_up[DType.uint64](ctx, call.at[4], call.words[4], call.lent[4], 0)
    var there = call.there
    var out0 = answer_words[DType.uint64](ctx, call.out_at[0], call.out_words[0], there)
    var out1 = answer_words[DType.uint64](ctx, call.out_at[1], call.out_words[1], there and call.out_at[1] != 0)
    var out2 = answer_words[DType.uint64](ctx, call.out_at[2], call.out_words[2], there and call.out_at[2] != 0)
    var out3 = answer_words[DType.uint64](ctx, call.out_at[3], call.out_words[3], there and call.out_at[3] != 0)
    var solves = call.job == JOB_SOLVE
    var told = call.problems if solves else 0
    var ended = answer_words[DType.int32](ctx, call.ended, told, there and solves)
    var iterations = answer_words[DType.int32](ctx, call.iterations, told, there and solves)
    var evaluations = answer_words[DType.int32](ctx, call.evaluations, told, there and solves)
    var units = call.units()
    var words = call.unit_words()
    var most = opt_range(2 * words, units)
    var asks = len(call.asked) > 0
    if asks:
        most = points_span(units, 1, most)
    var ws = ctx.enqueue_create_buffer[DType.uint64](most * words)
    var first = 0
    if asks:
        var replay = PointsDevice(call.asked[0].copy(), call.where, ctx)
        var home = List[Int32](length=1, fill=Int32(0))
        while first < units:  # driver-loop: over the ranges of a call (one unless it is huge)
            var part = min(most, units - first)
            home[0] = Int32(0)
            var flag = transfer_upload_list[DType.int32](ctx, home, 1, 1)
            var round = 0
            comptime if MO_LIVE_PACKED:
                var held = List[DeviceBuffer[DType.uint64]]()
                var order = List[DeviceBuffer[DType.int32]]()
                for _ in range(2):  # small-loop(what a round reads, and what it writes)
                    held.append(ctx.enqueue_create_buffer[DType.uint64](part * call.scratch))
                    order.append(ctx.enqueue_create_buffer[DType.int32](part))
                var live = part
                while live > 0:  # driver-loop: over the evaluations of a problem
                    round += 1
                    ctx.enqueue_memset(flag, Int32(0))
                    ctx.enqueue_function[mo_live_kernel](
                        spec.unsafe_ptr(), num.unsafe_ptr(), in0.unsafe_ptr(), in1.unsafe_ptr(), in2.unsafe_ptr(), in3.unsafe_ptr(),
                        in4.unsafe_ptr(), ws.unsafe_ptr(), _at(held[round % 2]), _at(held[1 - round % 2]), _at(order[round % 2]),
                        _at(order[1 - round % 2]), flag.unsafe_ptr(), Int64(words), Int64(call.scratch), Int64(first), Int64(live), Int32(round),
                        grid_dim=(_grid(live), 1, 1), block_dim=(_TPB, 1, 1))
                    ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=flag)
                    ctx.synchronize()
                    live = Int(home[0])
                    if live > 0:
                        replay.answer[DType.uint64](held[1 - round % 2], live, call.scratch, True)
                ctx.synchronize()
                _ = len(held)  # read by the rounds the wait ended
                _ = len(order)
            while not MO_LIVE_PACKED:  # driver-loop: over the evaluations of a problem
                round += 1
                ctx.enqueue_function[mo_step_kernel](
                    spec.unsafe_ptr(), num.unsafe_ptr(), in0.unsafe_ptr(), in1.unsafe_ptr(), in2.unsafe_ptr(), in3.unsafe_ptr(), in4.unsafe_ptr(),
                    ws.unsafe_ptr(), flag.unsafe_ptr(), Int64(words), Int64(call.scratch), Int64(first), Int64(part), Int32(round),
                    grid_dim=(_grid(part), 1, 1), block_dim=(_TPB, 1, 1))
                ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=flag)
                ctx.synchronize()
                if Int(home[0]) != round:
                    break
                replay.answer[DType.uint64](ws, part, words, True)
            ctx.enqueue_function[mo_publish_kernel[PULL]](
                spec.unsafe_ptr(), num.unsafe_ptr(), in4.unsafe_ptr(), out0.unsafe_ptr(), out1.unsafe_ptr(), out2.unsafe_ptr(), out3.unsafe_ptr(),
                ended.unsafe_ptr(), iterations.unsafe_ptr(), evaluations.unsafe_ptr(), ws.unsafe_ptr(), Int64(words), Int64(call.scratch),
                Int64(first), Int64(part), grid_dim=(_grid(part), 1, 1), block_dim=(_TPB, 1, 1))
            first += part
            _ = flag^
    elif call.is_tape():
        while first < units:  # driver-loop: over the ranges of a call (one unless it is huge)
            var part = min(most, units - first)
            ctx.enqueue_function[mo_tape_kernel[PULL]](
                spec.unsafe_ptr(), num.unsafe_ptr(), in0.unsafe_ptr(), in1.unsafe_ptr(), in2.unsafe_ptr(), in3.unsafe_ptr(), in4.unsafe_ptr(),
                out0.unsafe_ptr(), out1.unsafe_ptr(), out2.unsafe_ptr(), out3.unsafe_ptr(), ws.unsafe_ptr(), Int64(words), Int64(first),
                Int64(part), grid_dim=(_grid(part), 1, 1), block_dim=(_TPB, 1, 1))
            first += part
    else:
        while first < units:  # driver-loop: over the ranges of a call (one unless it is huge)
            var part = min(most, units - first)
            ctx.enqueue_function[mo_cost_kernel[PULL]](
                spec.unsafe_ptr(), num.unsafe_ptr(), in0.unsafe_ptr(), in1.unsafe_ptr(), in2.unsafe_ptr(), in3.unsafe_ptr(), in4.unsafe_ptr(),
                out0.unsafe_ptr(), out1.unsafe_ptr(), out2.unsafe_ptr(), out3.unsafe_ptr(), ended.unsafe_ptr(), iterations.unsafe_ptr(),
                evaluations.unsafe_ptr(), ws.unsafe_ptr(), Int64(words), Int64(call.scratch), Int64(first), Int64(part),
                grid_dim=(_grid(part), 1, 1), block_dim=(_TPB, 1, 1))
            first += part
    answer_land[DType.uint64](ctx, out0, call.out_at[0], call.out_words[0], there, MEMBER_F64)
    if call.out_at[1] != 0:
        answer_land[DType.uint64](ctx, out1, call.out_at[1], call.out_words[1], there, MEMBER_F64)
    if call.out_at[2] != 0:
        answer_land[DType.uint64](ctx, out2, call.out_at[2], call.out_words[2], there, MEMBER_F64)
    if call.out_at[3] != 0:
        answer_land[DType.uint64](ctx, out3, call.out_at[3], call.out_words[3], there, MEMBER_F64)
    if solves:
        answer_land[DType.int32](ctx, ended, call.ended, told, there, MEMBER_I32)
        answer_land[DType.int32](ctx, iterations, call.iterations, told, there, MEMBER_I32)
        answer_land[DType.int32](ctx, evaluations, call.evaluations, told, there, MEMBER_I32)
    ctx.synchronize()
    _ = spec^
    _ = num^
    _ = in0^
    _ = in1^
    _ = in2^
    _ = in3^
    _ = in4^
    _ = out0^
    _ = out1^
    _ = out2^
    _ = out3^
    _ = ended^
    _ = iterations^
    _ = evaluations^
    _ = ws^


def mo_run_device(call: MoCall) raises:
    """The call (manifoldopt/words.mojo JOB_*)."""
    if call.pulls():
        _run[True](call)
    else:
        _run[False](call)
