# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The numerical derivatives on the device: one thread a unit, the bodies the host column runs, one launch for all the iterations of a call
(differentiate/ladder_body.mojo). A call of very many units runs in ranges whose workspace fits (`opt_range`). An array a session lends is
read where it lies (a float32 one widened there), and the answers of such a call stay on the device (core/device_lent.mojo). No state."""
from std.math import ceildiv
from core.device_lent import answer_land, answer_words, lent_words
from core.launch_words import launch_tid
from core.lent_operand import words_up
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_U8
from core.session_context import sequence_ctx
from core.transfer import transfer_upload_list
from differentiate.call import JOB_CHECK, JOB_PULL, DqArray, DqCall
from differentiate.exact_body import (
    DQ_PULL_ASKS, dq_column, dq_column_take, dq_ended, dq_pull_ask, dq_pull_take, dq_pulled, dq_row, dq_row_ask, dq_row_take,
    dq_summed,
)
from differentiate.ladder_asked import LA_LEN, dl_ask, dl_publish, dl_take
from differentiate.ladder_body import dq_third, dq_unit
from differentiate.words import (
    DQ_COUNT, DQ_D, DQ_GIVES_X, DQ_M, DQ_OUT, DQ_POINTS, DQ_RUN, DQ_SLOTS, DQ_UNITS, DQ_WORDS, PB, PF, PI, PW, dq,
)
from max.gpu.host import DeviceBuffer, DeviceContext
from optimize.points_asked_run import PointsDevice, points_span
from optimize.words import opt_range

comptime _TPB = 64


@always_inline
def _grid(n: Int) -> Int:
    return ceildiv(max(n, 1), _TPB)


def dq_ladder_kernel[HESSIAN: Bool](prm: PW, spec: PI, x: PW, args: PW, step: PW, side: PW, df: PW, error: PW, status: PI, nit: PI, nfev: PI,
                                    success: PB, given_x: PW, ws: PW, first: Int64, count: Int64):
    """Unit first + t on thread t, its workspace slice t."""
    var t = launch_tid()
    if t >= Int(count):
        return
    dq_unit[HESSIAN](Int(first) + t, prm, spec, x, args, step, side, df, error, status, nit, nfev, success, given_x,
                     ws.unsafe_offset(t * dq(spec, DQ_WORDS)))


def dl_ask_kernel[HESSIAN: Bool](prm: PW, spec: PI, x: PW, args: PW, step: PW, side: PW, ws: PW, stride: Int64, first: Int64, count: Int64,
                                 start: Int32):
    """The asking pass of a round of a program that calls the library (differentiate/ladder_asked.mojo): unit first + t on thread t."""
    var t = launch_tid()
    if t >= Int(count):
        return
    dl_ask[HESSIAN](Int(first) + t, prm, spec, x, args, step, side, ws.unsafe_offset(t * Int(stride)), start != Int32(0))


def dl_take_kernel[HESSIAN: Bool](prm: PW, spec: PI, step: PW, ws: PW, flag: PI, stride: Int64, first: Int64, count: Int64, round: Int32):
    """And its second. `flag`: the number of the last round after which a unit asks on (every thread that writes it writes the same one)."""
    var t = launch_tid()
    if t >= Int(count):
        return
    if dl_take[HESSIAN](Int(first) + t, prm, spec, step, ws.unsafe_offset(t * Int(stride))):
        flag[unsafe_offset=0] = round


def dl_publish_kernel[HESSIAN: Bool](spec: PI, ws: PW, df: PW, error: PW, status: PI, nit: PI, nfev: PI, success: PB, given_x: PW,
                                     stride: Int64, first: Int64, count: Int64):
    var t = launch_tid()
    if t >= Int(count):
        return
    dl_publish[HESSIAN](Int(first) + t, spec, ws.unsafe_offset(t * Int(stride)), df, error, status, nit, nfev, success, given_x)


def dq_row_ask_kernel(prm: PW, spec: PI, x: PW, args: PW, ws: PW, first: Int64, count: Int64):
    var t = launch_tid()
    if t >= Int(count):
        return
    dq_row_ask(Int(first) + t, prm, spec, x, args, ws.unsafe_offset(t * dq(spec, DQ_SLOTS)))


def dq_row_take_kernel(prm: PW, spec: PI, df: PW, exact: PW, apart: PW, agrees: PB, ws: PW, first: Int64, count: Int64):
    var t = launch_tid()
    if t >= Int(count):
        return
    dq_row_take(Int(first) + t, prm, spec, df, exact, apart, agrees, ws.unsafe_offset(t * dq(spec, DQ_SLOTS)))


def dq_row_kernel(plan: PF, prm: PW, spec: PI, x: PW, args: PW, df: PW, exact: PW, apart: PW, agrees: PB, held: PW, ws: PF, first: Int64,
                  count: Int64):
    var t = launch_tid()
    if t >= Int(count):
        return
    dq_row(Int(first) + t, plan, prm, spec, x, args, df, exact, apart, agrees, held.unsafe_offset(t * dq(spec, DQ_D)),
           ws.unsafe_offset(2 * t * dq(spec, DQ_SLOTS)))


def dq_column_kernel(plan: PF, prm: PW, spec: PI, x: PW, args: PW, df: PW, exact: PW, apart: PW, agrees: PB, held: PW, ws: PF,
                     first: Int64, count: Int64):
    """check_gradient(mode='forward'; lane w1401): unit first + t, a variable and point, on thread t."""
    var t = launch_tid()
    if t >= Int(count):
        return
    dq_column(Int(first) + t, plan, prm, spec, x, args, df, exact, apart, agrees, held.unsafe_offset(t * dq(spec, DQ_D)),
              ws.unsafe_offset(2 * t * dq(spec, DQ_SLOTS)))


def dq_column_take_kernel(prm: PW, spec: PI, df: PW, exact: PW, apart: PW, agrees: PB, ws: PW, first: Int64, count: Int64):
    var t = launch_tid()
    if t >= Int(count):
        return
    dq_column_take(Int(first) + t, prm, spec, df, exact, apart, agrees, ws.unsafe_offset(t * dq(spec, DQ_SLOTS)))


def dq_pulled_kernel(plan: PF, spec: PI, x: PW, args: PW, given: PF, terms: PW, held: PW, ws: PF, first: Int64, count: Int64):
    var t = launch_tid()
    if t >= Int(count):
        return
    dq_pulled(Int(first) + t, plan, spec, x, args, given, terms, held.unsafe_offset(t * dq(spec, DQ_D)),
              ws.unsafe_offset(4 * t * dq(spec, DQ_SLOTS)))


def dq_pull_ask_kernel(prm: PW, spec: PI, x: PW, args: PW, given: PF, ws: PW, first: Int64, count: Int64):
    var t = launch_tid()
    if t >= Int(count):
        return
    dq_pull_ask(Int(first) + t, prm, spec, x, args, given, ws.unsafe_offset(t * dq(spec, DQ_SLOTS)))


def dq_pull_take_kernel(prm: PW, spec: PI, x: PW, args: PW, terms: PW, ws: PW, first: Int64, count: Int64):
    var t = launch_tid()
    if t >= Int(count):
        return
    dq_pull_take(Int(first) + t, prm, spec, x, args, terms, ws.unsafe_offset(t * dq(spec, DQ_SLOTS)))


def dq_third_kernel(prm: PW, spec: PI, x: PW, args: PW, step: PW, given: PF, terms: PW, ws: PW, first: Int64, count: Int64):
    var t = launch_tid()
    if t >= Int(count):
        return
    dq_third(Int(first) + t, prm, spec, x, args, step, given, terms, ws.unsafe_offset(t * dq(spec, DQ_WORDS)))


def dq_summed_kernel(spec: PI, terms: PW, parts: PW, of_args: Int32, count: Int64, units: Int64):
    var t = launch_tid()
    if t >= Int(units):
        return
    dq_summed(t, spec, of_args != Int32(0), Int(count), terms, parts)


def dq_ended_kernel(parts: PW, dst: PF, count: Int64, targets: Int64):
    var t = launch_tid()
    if t >= Int(targets):
        return
    dq_ended(t, Int(count), parts, dst)


def _up(ctx: DeviceContext, a: DqArray) raises -> DeviceBuffer[DType.uint64]:
    """An array's numbers as float64 words on the device."""
    return words_up[DType.uint64](ctx, a.at, a.words, a.lent, 0)


def _ladders[HESSIAN: Bool, ASKS: Bool = False](
    ctx: DeviceContext, call: DqCall, mut spec: DeviceBuffer[DType.int32], mut prm: DeviceBuffer[DType.uint64],
    mut x: DeviceBuffer[DType.uint64], mut args: DeviceBuffer[DType.uint64]) raises:
    """Every unit of derivative, jacobian or (HESSIAN) hessian, and check_gradient's rows behind them. ASKS: of a program that calls
    functions of the library, an evaluation a unit a round (differentiate/ladder_asked.mojo)."""
    var units = call.p[DQ_UNITS]
    var words = call.p[DQ_WORDS]
    comptime if ASKS:
        words += LA_LEN
    var count = call.p[DQ_COUNT]
    var there = call.there
    var step = _up(ctx, call.step)
    var side = _up(ctx, call.side)
    var df = answer_words[DType.uint64](ctx, call.df, count, there)
    var error = answer_words[DType.uint64](ctx, call.error, count, there)
    var status = answer_words[DType.int32](ctx, call.status, count, there)
    var nit = answer_words[DType.int32](ctx, call.nit, count, there and call.nit != 0)
    var nfev = answer_words[DType.int32](ctx, call.nfev, count, there and call.nfev != 0)
    var success = answer_words[DType.uint8](ctx, call.success, count, there)
    var x_count = count if call.p[DQ_GIVES_X] != 0 else 0
    var given_x = answer_words[DType.uint64](ctx, call.given_x, x_count, there)
    var most = opt_range(2 * words, units)
    comptime if ASKS:
        most = points_span(units, 1, most)
    var ws = ctx.enqueue_create_buffer[DType.uint64](most * words)
    var first = 0
    comptime if ASKS:
        var replay = PointsDevice(call.asked[0].copy(), call.where, ctx)
        while first < units:  # driver-loop: over the ranges of a call (one unless it is huge)
            var part = min(most, units - first)
            _rounds[HESSIAN](ctx, call, spec, prm, x, args, step, side, ws, words, first, part, replay)
            ctx.enqueue_function[dl_publish_kernel[HESSIAN]](
                spec.unsafe_ptr(), ws.unsafe_ptr(), df.unsafe_ptr(), error.unsafe_ptr(), status.unsafe_ptr(), nit.unsafe_ptr(),
                nfev.unsafe_ptr(), success.unsafe_ptr(), given_x.unsafe_ptr(), Int64(words), Int64(first), Int64(part),
                grid_dim=(_grid(part), 1, 1), block_dim=(_TPB, 1, 1))
            first += part
        comptime if not HESSIAN:
            if call.job == JOB_CHECK:
                _rows_asked(ctx, call, spec, prm, x, args, df, replay)
    else:
        while first < units:  # driver-loop: over the ranges of a call (one unless it is huge)
            var part = min(most, units - first)
            ctx.enqueue_function[dq_ladder_kernel[HESSIAN]](
                prm.unsafe_ptr(), spec.unsafe_ptr(), x.unsafe_ptr(), args.unsafe_ptr(), step.unsafe_ptr(), side.unsafe_ptr(), df.unsafe_ptr(),
                error.unsafe_ptr(), status.unsafe_ptr(), nit.unsafe_ptr(), nfev.unsafe_ptr(), success.unsafe_ptr(), given_x.unsafe_ptr(),
                ws.unsafe_ptr(), Int64(first), Int64(part), grid_dim=(_grid(part), 1, 1), block_dim=(_TPB, 1, 1))
            first += part
        comptime if not HESSIAN:
            if call.job == JOB_CHECK:
                _rows(ctx, call, spec, prm, x, args, df)
    answer_land[DType.uint64](ctx, df, call.df, count, there, MEMBER_F64)
    answer_land[DType.uint64](ctx, error, call.error, count, there, MEMBER_F64)
    answer_land[DType.int32](ctx, status, call.status, count, there, MEMBER_I32)
    if call.nit != 0:
        answer_land[DType.int32](ctx, nit, call.nit, count, there, MEMBER_I32)
    if call.nfev != 0:
        answer_land[DType.int32](ctx, nfev, call.nfev, count, there, MEMBER_I32)
    answer_land[DType.uint8](ctx, success, call.success, count, there, MEMBER_U8)
    answer_land[DType.uint64](ctx, given_x, call.given_x, x_count, there, MEMBER_F64)
    ctx.synchronize()
    _ = step^
    _ = side^
    _ = df^
    _ = error^
    _ = status^
    _ = nit^
    _ = nfev^
    _ = success^
    _ = given_x^
    _ = ws^


def _rows(ctx: DeviceContext, call: DqCall, mut spec: DeviceBuffer[DType.int32], mut prm: DeviceBuffer[DType.uint64],
          mut x: DeviceBuffer[DType.uint64], mut args: DeviceBuffer[DType.uint64], mut df: DeviceBuffer[DType.uint64]) raises:
    """check_gradient's: every row of the program's Jacobian at every point, beside the derivatives in `df`; with mode='forward'
    (`call.forward`; lane w1401) every column, a thread a variable and point: the same launch form, another body."""
    var units = (call.p[DQ_M] if call.forward else call.p[DQ_OUT]) * call.p[DQ_POINTS]
    var count = call.p[DQ_COUNT]
    var slots = call.p[DQ_SLOTS]
    var d = call.p[DQ_D]
    var plan = transfer_upload_list[DType.float32](ctx, call.plan, len(call.plan), len(call.plan))
    var exact = answer_words[DType.uint64](ctx, call.exact, count, call.there)
    var apart = answer_words[DType.uint64](ctx, call.apart, count, call.there)
    var agrees = answer_words[DType.uint8](ctx, call.agrees, count, call.there)
    var most = opt_range(2 * slots + 2 * d, units)
    var held = ctx.enqueue_create_buffer[DType.uint64](most * d)
    var ws = ctx.enqueue_create_buffer[DType.float32](most * 2 * slots)
    var first = 0
    while first < units:  # driver-loop: over the ranges of a call (one unless it is huge)
        var part = min(most, units - first)
        if call.forward:  # (one test a range of a call: one unless it is huge)
            ctx.enqueue_function[dq_column_kernel](
                plan.unsafe_ptr(), prm.unsafe_ptr(), spec.unsafe_ptr(), x.unsafe_ptr(), args.unsafe_ptr(), df.unsafe_ptr(),
                exact.unsafe_ptr(), apart.unsafe_ptr(), agrees.unsafe_ptr(), held.unsafe_ptr(), ws.unsafe_ptr(), Int64(first),
                Int64(part), grid_dim=(_grid(part), 1, 1), block_dim=(_TPB, 1, 1))
        else:
            ctx.enqueue_function[dq_row_kernel](
                plan.unsafe_ptr(), prm.unsafe_ptr(), spec.unsafe_ptr(), x.unsafe_ptr(), args.unsafe_ptr(), df.unsafe_ptr(),
                exact.unsafe_ptr(), apart.unsafe_ptr(), agrees.unsafe_ptr(), held.unsafe_ptr(), ws.unsafe_ptr(), Int64(first),
                Int64(part), grid_dim=(_grid(part), 1, 1), block_dim=(_TPB, 1, 1))
        first += part
    answer_land[DType.uint64](ctx, exact, call.exact, count, call.there, MEMBER_F64)
    answer_land[DType.uint64](ctx, apart, call.apart, count, call.there, MEMBER_F64)
    answer_land[DType.uint8](ctx, agrees, call.agrees, count, call.there, MEMBER_U8)
    ctx.synchronize()
    _ = plan^
    _ = exact^
    _ = apart^
    _ = agrees^
    _ = held^
    _ = ws^


def _rounds[HESSIAN: Bool](
    ctx: DeviceContext, call: DqCall, mut spec: DeviceBuffer[DType.int32], mut prm: DeviceBuffer[DType.uint64],
    mut x: DeviceBuffer[DType.uint64], mut args: DeviceBuffer[DType.uint64], mut step: DeviceBuffer[DType.uint64],
    mut side: DeviceBuffer[DType.uint64], mut ws: DeviceBuffer[DType.uint64], words: Int, first: Int, part: Int,
    mut replay: PointsDevice) raises:
    """The evaluations of units first .. first + part - 1, one a unit a round, until every unit has ended. One word is read a round."""
    var home = List[Int32](length=1, fill=Int32(0))
    var flag = transfer_upload_list[DType.int32](ctx, home, 1, 1)
    var round = 0
    while True:  # driver-loop: over the evaluations of a unit
        round += 1
        ctx.enqueue_function[dl_ask_kernel[HESSIAN]](
            prm.unsafe_ptr(), spec.unsafe_ptr(), x.unsafe_ptr(), args.unsafe_ptr(), step.unsafe_ptr(), side.unsafe_ptr(), ws.unsafe_ptr(),
            Int64(words), Int64(first), Int64(part), Int32(1 if round == 1 else 0), grid_dim=(_grid(part), 1, 1), block_dim=(_TPB, 1, 1))
        replay.answer[DType.uint64](ws, part, words)
        ctx.enqueue_function[dl_take_kernel[HESSIAN]](
            prm.unsafe_ptr(), spec.unsafe_ptr(), step.unsafe_ptr(), ws.unsafe_ptr(), flag.unsafe_ptr(), Int64(words), Int64(first),
            Int64(part), Int32(round), grid_dim=(_grid(part), 1, 1), block_dim=(_TPB, 1, 1))
        ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=flag)
        ctx.synchronize()
        if Int(home[0]) != round:
            break
    _ = flag^


def _rows_asked(ctx: DeviceContext, call: DqCall, mut spec: DeviceBuffer[DType.int32], mut prm: DeviceBuffer[DType.uint64],
                mut x: DeviceBuffer[DType.uint64], mut args: DeviceBuffer[DType.uint64], mut df: DeviceBuffer[DType.uint64],
                mut replay: PointsDevice) raises:
    """`_rows` of a program that calls functions of the library: the one row a point is the replay's gradient."""
    var units = call.p[DQ_POINTS]
    var count = call.p[DQ_COUNT]
    var slots = call.p[DQ_SLOTS]
    var exact = answer_words[DType.uint64](ctx, call.exact, count, call.there)
    var apart = answer_words[DType.uint64](ctx, call.apart, count, call.there)
    var agrees = answer_words[DType.uint8](ctx, call.agrees, count, call.there)
    var most = points_span(units, 1, opt_range(2 * slots, units))
    var ws = ctx.enqueue_create_buffer[DType.uint64](most * slots)
    var first = 0
    while first < units:  # driver-loop: over the ranges of a call (one unless it is huge)
        var part = min(most, units - first)
        ctx.enqueue_function[dq_row_ask_kernel](
            prm.unsafe_ptr(), spec.unsafe_ptr(), x.unsafe_ptr(), args.unsafe_ptr(), ws.unsafe_ptr(), Int64(first), Int64(part),
            grid_dim=(_grid(part), 1, 1), block_dim=(_TPB, 1, 1))
        replay.answer[DType.uint64](ws, part, slots, True, 0, call.forward)
        if call.forward:  # (lane w1401: the replay answered by columns)
            ctx.enqueue_function[dq_column_take_kernel](
                prm.unsafe_ptr(), spec.unsafe_ptr(), df.unsafe_ptr(), exact.unsafe_ptr(), apart.unsafe_ptr(), agrees.unsafe_ptr(),
                ws.unsafe_ptr(), Int64(first), Int64(part), grid_dim=(_grid(part), 1, 1), block_dim=(_TPB, 1, 1))
        else:
            ctx.enqueue_function[dq_row_take_kernel](
                prm.unsafe_ptr(), spec.unsafe_ptr(), df.unsafe_ptr(), exact.unsafe_ptr(), apart.unsafe_ptr(), agrees.unsafe_ptr(),
                ws.unsafe_ptr(), Int64(first), Int64(part), grid_dim=(_grid(part), 1, 1), block_dim=(_TPB, 1, 1))
        first += part
    answer_land[DType.uint64](ctx, exact, call.exact, count, call.there, MEMBER_F64)
    answer_land[DType.uint64](ctx, apart, call.apart, count, call.there, MEMBER_F64)
    answer_land[DType.uint8](ctx, agrees, call.agrees, count, call.there, MEMBER_U8)
    ctx.synchronize()
    _ = exact^
    _ = apart^
    _ = agrees^
    _ = ws^


def _totals(ctx: DeviceContext, call: DqCall, mut spec: DeviceBuffer[DType.int32], mut terms: DeviceBuffer[DType.uint64], of_args: Bool,
            address: Int) raises:
    """The terms added up into x's or args' gradient."""
    var targets = call.targets(of_args)
    if targets < 1:
        return
    var count = call.each(of_args)
    var units = targets * ceildiv(count, DQ_RUN)
    var parts = ctx.enqueue_create_buffer[DType.uint64](units)
    var bars = answer_words[DType.float32](ctx, address, targets, call.there)
    ctx.enqueue_function[dq_summed_kernel](
        spec.unsafe_ptr(), terms.unsafe_ptr(), parts.unsafe_ptr(), Int32(1 if of_args else 0), Int64(count), Int64(units),
        grid_dim=(_grid(units), 1, 1), block_dim=(_TPB, 1, 1))
    ctx.enqueue_function[dq_ended_kernel](
        parts.unsafe_ptr(), bars.unsafe_ptr(), Int64(count), Int64(targets), grid_dim=(_grid(targets), 1, 1), block_dim=(_TPB, 1, 1))
    answer_land[DType.float32](ctx, bars, address, targets, call.there, MEMBER_F32)
    ctx.synchronize()
    _ = parts^
    _ = bars^


def _pull(ctx: DeviceContext, call: DqCall, mut spec: DeviceBuffer[DType.int32], mut prm: DeviceBuffer[DType.uint64],
          mut x: DeviceBuffer[DType.uint64], mut args: DeviceBuffer[DType.uint64]) raises:
    """difference_vjp."""
    var given = lent_words[DType.float32](ctx, call.given.at, call.given.words, call.given.lent != 0)
    var terms = ctx.enqueue_create_buffer[DType.uint64](call.terms())
    var slots = call.p[DQ_SLOTS]
    var d = call.p[DQ_D]
    var first = 0
    if call.hessian():
        var step = _up(ctx, call.step)
        var words = call.p[DQ_WORDS]
        var units = call.terms()
        var most = opt_range(2 * words, units)
        var ws = ctx.enqueue_create_buffer[DType.uint64](most * words)
        while first < units:  # driver-loop: over the ranges of a call (one unless it is huge)
            var part = min(most, units - first)
            ctx.enqueue_function[dq_third_kernel](
                prm.unsafe_ptr(), spec.unsafe_ptr(), x.unsafe_ptr(), args.unsafe_ptr(), step.unsafe_ptr(), given.unsafe_ptr(),
                terms.unsafe_ptr(), ws.unsafe_ptr(), Int64(first), Int64(part), grid_dim=(_grid(part), 1, 1), block_dim=(_TPB, 1, 1))
            first += part
        ctx.synchronize()
        _ = step^
        _ = ws^
    elif len(call.asked) > 0:  # (lane w1265: the program calls functions of the library: two pulls a unit)
        var units = call.span()
        var most = points_span(units, DQ_PULL_ASKS, opt_range(2 * slots, units))
        var ws = ctx.enqueue_create_buffer[DType.uint64](most * slots)
        var replay = PointsDevice(call.asked[0].copy(), call.where, ctx)
        while first < units:  # driver-loop: over the ranges of a call (one unless it is huge)
            var part = min(most, units - first)
            ctx.enqueue_function[dq_pull_ask_kernel](
                prm.unsafe_ptr(), spec.unsafe_ptr(), x.unsafe_ptr(), args.unsafe_ptr(), given.unsafe_ptr(), ws.unsafe_ptr(), Int64(first),
                Int64(part), grid_dim=(_grid(part), 1, 1), block_dim=(_TPB, 1, 1))
            replay.answer[DType.uint64](ws, part, slots)
            ctx.enqueue_function[dq_pull_take_kernel](
                prm.unsafe_ptr(), spec.unsafe_ptr(), x.unsafe_ptr(), args.unsafe_ptr(), terms.unsafe_ptr(), ws.unsafe_ptr(), Int64(first),
                Int64(part), grid_dim=(_grid(part), 1, 1), block_dim=(_TPB, 1, 1))
            first += part
        ctx.synchronize()
        _ = ws^
    else:
        var plan = transfer_upload_list[DType.float32](ctx, call.plan, len(call.plan), len(call.plan))
        var units = call.span()
        var most = opt_range(4 * slots + 2 * d, units)
        var held = ctx.enqueue_create_buffer[DType.uint64](most * d)
        var ws = ctx.enqueue_create_buffer[DType.float32](most * 4 * slots)
        while first < units:  # driver-loop: over the ranges of a call (one unless it is huge)
            var part = min(most, units - first)
            ctx.enqueue_function[dq_pulled_kernel](
                plan.unsafe_ptr(), spec.unsafe_ptr(), x.unsafe_ptr(), args.unsafe_ptr(), given.unsafe_ptr(), terms.unsafe_ptr(),
                held.unsafe_ptr(), ws.unsafe_ptr(), Int64(first), Int64(part), grid_dim=(_grid(part), 1, 1), block_dim=(_TPB, 1, 1))
            first += part
        ctx.synchronize()
        _ = plan^
        _ = held^
        _ = ws^
    _totals(ctx, call, spec, terms, False, call.x_bar)
    _totals(ctx, call, spec, terms, True, call.args_bar)
    _ = given^
    _ = terms^


def dq_run_device(call: DqCall) raises:
    """The call (differentiate/call.mojo JOB_*)."""
    var ctx = sequence_ctx()
    var ints = call.ints()
    var spec = transfer_upload_list[DType.int32](ctx, ints, len(ints), len(ints))
    var prm = transfer_upload_list[DType.uint64](ctx, call.numbers, len(call.numbers), len(call.numbers))
    var x = _up(ctx, call.x)
    var args = _up(ctx, call.args)
    if call.job == JOB_PULL:
        _pull(ctx, call, spec, prm, x, args)
    elif len(call.asked) > 0:
        if call.hessian():
            _ladders[True, True](ctx, call, spec, prm, x, args)
        else:
            _ladders[False, True](ctx, call, spec, prm, x, args)
    elif call.hessian():
        _ladders[True](ctx, call, spec, prm, x, args)
    else:
        _ladders[False](ctx, call, spec, prm, x, args)
    _ = spec^
    _ = prm^
    _ = x^
    _ = args^
    _ = len(ints)
