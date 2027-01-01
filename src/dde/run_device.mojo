# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The delay equations' solver on the device: one thread a trajectory, DP_LAUNCH steps a launch, the bodies the host column runs
(dde/solve_body.mojo, dde/pull_body.mojo), the method a compile-time parameter of the kernel. The launches repeat until every trajectory has ended;
between two of them only the trajectories' few ints are read.

THE HISTORY BUFFERS lie in the trajectories' workspaces in device memory. Their first length comes from the sizes (dde/dde_entry.mojo
`_room`); when one trajectory's is full, those of its range are made twice as long, on the device, and the launches go on. A range is as
many trajectories as fit OPT_WS_WORDS words (`opt_range`); where the longer workspaces of a range no longer do, the range is begun again with
fewer trajectories, which take the same steps.

An array a session lends is read where it lies, and the answers of such a call stay on the device (core/device_lent.mojo). The events, and a
batch's own steps, a list with an array a trajectory, come home once a range."""
from std.math import ceildiv
from std.memory import ArcPointer
from core.device_lent import LentAnswers, answer_words, lent_words, publish_words
from core.hostptr import f32_ptr
from core.launch_words import launch_tid
from core.member_dtypes import MEMBER_F32
from core.session_context import sequence_ctx
from core.transfer import TRANSFER_TIER_IDENTICAL, transfer_download_f32_into, transfer_download_i32_into, transfer_upload_list
from dde.call import DdeCall, dde_ints, dde_longer
from dde.pull_body import dd_pull, dd_pull_asked
from dde.solve_body import dd_asked, dd_report_ints, dd_solve, dd_step_at
from dde.words import (
    DP_ASK_D, DP_ASK_ROOM, DP_ASK_ROWS, DD_FULL_HITS, DD_FULL_ROWS, DD_MOST_WORDS, DD_PULLED, DD_RUNNING, DD_TOO_LONG, DI_FAIL, DI_HITS, DI_NFEV, DI_STATE, DI_TAKEN,
    DI_TIMES, DP_ARGS_EACH, DP_AT_HITS, DP_COUNT, DP_HIST_EACH, DP_HIT, DP_METHOD, DP_N, DP_NARGS, DP_NE, DP_NHIST, DP_NT, DP_RESETS, DP_WORDS, DP_Y0_EACH, W_ROWS, dd_ints,
    dd_move, dp,
)
from max.gpu.host import DeviceBuffer, DeviceContext
from optimize.asked_stepper import AskedSteps, StepReplay, StepTapes  # lane w1253: programs that call the library
from optimize.words import opt_range
from pkpd.bodies import FPtr, IPtr
from pkpd.codes import PK_METHOD_DOP853, PK_METHOD_RK23, PK_METHOD_RK45
from usermodel.arith import word_int

comptime _POOL = ("MojolearnDdeStagesIdenticalV1" if TRANSFER_TIER_IDENTICAL else "MojolearnDdeStagesFastV1")
comptime _INT_POOL = ("MojolearnDdeIntStagesIdenticalV1" if TRANSFER_TIER_IDENTICAL else "MojolearnDdeIntStagesFastV1")
comptime _TPB = 64


@always_inline
def _grid(n: Int) -> Int:
    return ceildiv(max(n, 1), _TPB)


def dde_solve_kernel[M: Int, RESETS: Bool](y0: FPtr, args: FPtr, hist: FPtr, prm: FPtr, spec: IPtr, ws: FPtr, iw: IPtr, ys: FPtr, first: Int32,
                                           count: Int32, start: Int32):
    """Trajectory first + t on thread t, its slices t of the workspace and the ints. RESETS: a call with resets (dde/solve_body.mojo)."""
    var t = launch_tid()
    if t >= Int(count):
        return
    var b = Int(first) + t
    var n = dp(spec, DP_N)
    dd_solve[M, False, RESETS](
        y0.unsafe_offset(b * n * dp(spec, DP_Y0_EACH)), args.unsafe_offset(b * dp(spec, DP_NARGS) * dp(spec, DP_ARGS_EACH)),
        hist.unsafe_offset(b * dp(spec, DP_NHIST) * dp(spec, DP_HIST_EACH)), prm, spec, ws.unsafe_offset(t * dp(spec, DP_WORDS)),
        iw.unsafe_offset(t * dd_ints(dp(spec, DP_NE))), ys.unsafe_offset(b * n * dp(spec, DP_NT)), start != Int32(0))


def dde_asked_kernel[M: Int](y0: FPtr, args: FPtr, hist: FPtr, prm: FPtr, spec: IPtr, ws: FPtr, iw: IPtr, beside: IPtr, ys: FPtr,
                             first: Int32, count: Int32, start: Int32):
    """Lane w1253: `dde_solve_kernel` of a call whose programs call the library: trajectory first + t's run of a round, its tape
    the t-th (dde/solve_body.mojo `dd_asked`)."""
    var t = launch_tid()
    if t >= Int(count):
        return
    var b = Int(first) + t
    var n = dp(spec, DP_N)
    var ne = dp(spec, DP_NE)
    dd_asked[M](y0.unsafe_offset(b * n * dp(spec, DP_Y0_EACH)), args.unsafe_offset(b * dp(spec, DP_NARGS) * dp(spec, DP_ARGS_EACH)),
                hist.unsafe_offset(b * dp(spec, DP_NHIST) * dp(spec, DP_HIST_EACH)), prm, spec, ws.unsafe_offset(t * dp(spec, DP_WORDS)),
                iw.unsafe_offset(t * dd_ints(ne)), beside.unsafe_offset(t * dd_report_ints(ne)),
                ys.unsafe_offset(b * n * dp(spec, DP_NT)), t, Int(count), start != Int32(0))


def dde_pull_kernel[M: Int](prm: FPtr, spec: IPtr, ws: FPtr, iw: IPtr, given: FPtr, y0_bar: FPtr, args_bar: FPtr, hist_bar: FPtr,
                            first: Int32, count: Int32, start: Int32):
    var t = launch_tid()
    if t >= Int(count):
        return
    var b = Int(first) + t
    var n = dp(spec, DP_N)
    dd_pull[M](prm, spec, ws.unsafe_offset(t * dp(spec, DP_WORDS)), iw.unsafe_offset(t * dd_ints(dp(spec, DP_NE))),
               given.unsafe_offset(b * n * dp(spec, DP_NT)), y0_bar.unsafe_offset(b * n), args_bar.unsafe_offset(b * dp(spec, DP_NARGS)),
               hist_bar.unsafe_offset(b * dp(spec, DP_NHIST)), start != Int32(0))


def dde_asked_pull_kernel[M: Int](prm: FPtr, spec: IPtr, ws: FPtr, iw: IPtr, beside: IPtr, given: FPtr, y0_bar: FPtr, args_bar: FPtr,
                                  hist_bar: FPtr, first: Int32, count: Int32, start: Int32):
    """Lane w1265: `dde_pull_kernel` of a call whose programs call the library: trajectory first + t's run of a round, its tape the
    t-th (dde/pull_body.mojo `dd_pull_asked`)."""
    var t = launch_tid()
    if t >= Int(count):
        return
    var b = Int(first) + t
    var n = dp(spec, DP_N)
    var ne = dp(spec, DP_NE)
    dd_pull_asked[M](prm, spec, ws.unsafe_offset(t * dp(spec, DP_WORDS)), iw.unsafe_offset(t * dd_ints(ne)),
                     beside.unsafe_offset(t * dd_report_ints(ne)), given.unsafe_offset(b * n * dp(spec, DP_NT)), y0_bar.unsafe_offset(b * n),
                     args_bar.unsafe_offset(b * dp(spec, DP_NARGS)), hist_bar.unsafe_offset(b * dp(spec, DP_NHIST)), t, Int(count),
                     start != Int32(0))


def dde_move_kernel(old: IPtr, new: IPtr, src: FPtr, dst: FPtr, iw: IPtr, count: Int32):
    """Trajectory t's words into its longer workspace."""
    var t = launch_tid()
    if t >= Int(count):
        return
    var own = src.unsafe_offset(t * dp(old, DP_WORDS))
    dd_move(old, new, own, dst.unsafe_offset(t * dp(new, DP_WORDS)), iw.unsafe_offset(t * dd_ints(dp(old, DP_NE))),
            word_int(own[unsafe_offset=W_ROWS]))


def dde_hits_kernel(spec: IPtr, ws: FPtr, dst: FPtr, each: Int64, words: Int64):
    """Word t of the first `each` words of every trajectory's events."""
    var t = launch_tid()
    if t >= Int(words):
        return
    var b = t // Int(each)
    dst[unsafe_offset=t] = ws[unsafe_offset=b * dp(spec, DP_WORDS) + dp(spec, DP_AT_HITS) + t - b * Int(each)]


def dde_steps_kernel(spec: IPtr, ws: FPtr, iw: IPtr, times: FPtr, states: FPtr, most: Int64, cells: Int64):
    """Thread t: time t % most of trajectory t // most and its state there, a row a component of `most` words."""
    var t = launch_tid()
    if t >= Int(cells):
        return
    var wide = Int(most)
    var b = t // wide
    var r = t - b * wide
    var ints = iw.unsafe_offset(b * dd_ints(dp(spec, DP_NE)))
    if r > Int(ints[unsafe_offset=DI_TAKEN]):
        return
    var n = dp(spec, DP_N)
    var own = ws.unsafe_offset(b * dp(spec, DP_WORDS))
    var when = Float32(0)
    var at = dd_step_at(spec, own, ints, r, when)
    times[unsafe_offset=t] = when
    for i in range(n):
        states[unsafe_offset=(b * n + i) * wide + r] = own[unsafe_offset=at + i]


def _ints_home(ctx: DeviceContext, iw: DeviceBuffer[DType.int32], count: Int, own: Int, mut host: List[Int32]) raises:
    """The trajectories' ints, after their launch."""
    transfer_download_i32_into[_INT_POOL](ctx, iw, count * own,
                                          MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(host.unsafe_ptr())))


def _ints_queue(ctx: DeviceContext, iw: DeviceBuffer[DType.int32], count: Int, mut host: List[Int32]) raises:
    """`count` ints of a round's reports to `host`, QUEUED: `_ints_home`, which follows it, waits for both (each waited for
    itself, two waits a round). The caller names `iw` and `host` after that wait."""
    var part = iw.create_sub_buffer[DType.int32](0, count)
    ctx.enqueue_copy(dst_ptr=host.unsafe_ptr(), src_buf=part)
    _ = part^  # a view: the reports' words outlive the wait


def _words_home(ctx: DeviceContext, words: DeviceBuffer[DType.float32], count: Int) raises -> List[Float32]:
    var home = List[Float32](unsafe_uninit_length=max(count, 1))
    if count > 0:
        transfer_download_f32_into[_POOL](ctx, words, count, f32_ptr(Int(home.unsafe_ptr())))
    return home^


def _land(ctx: DeviceContext, words: DeviceBuffer[DType.float32], count: Int, address: Int, there: Bool) raises:
    """An answer's end: published where it stays on the device, else home."""
    if count < 1 or address == 0:
        return
    if there:
        publish_words(ctx, address, count, MEMBER_F32)
    else:
        transfer_download_f32_into[_POOL](ctx, words, count, f32_ptr(address))


def _take_hits(ctx: DeviceContext, mut call: DdeCall, mut spec: DeviceBuffer[DType.int32], mut ws: DeviceBuffer[DType.float32],
               host: List[Int32], first: Int, count: Int, own: Int) raises:
    """The events of a range's trajectories, one download."""
    var most = 0
    for t in range(count):  # driver-loop: over the trajectories' counts
        most = max(most, Int(host[t * own + DI_HITS]))
    if most == 0:
        return
    var wide = call.p[DP_HIT]
    var each = most * wide
    var packed = ctx.enqueue_create_buffer[DType.float32](count * each)
    ctx.enqueue_function[dde_hits_kernel](spec.unsafe_ptr(), ws.unsafe_ptr(), packed.unsafe_ptr(), Int64(each), Int64(count * each),
                                          grid_dim=(_grid(count * each), 1, 1), block_dim=(_TPB, 1, 1))
    var home = _words_home(ctx, packed, count * each)
    for t in range(count):  # PACK: each trajectory's rows
        var words = Int(host[t * own + DI_HITS]) * wide
        var rows = List[Float32](capacity=words)
        rows.extend(Span(home)[t * each : t * each + words])
        call.hits[first + t] = rows^
    _ = packed^


def _take_steps(ctx: DeviceContext, mut call: DdeCall, mut spec: DeviceBuffer[DType.int32], mut ws: DeviceBuffer[DType.float32],
                mut iw: DeviceBuffer[DType.int32], host: List[Int32], first: Int, count: Int, own: Int) raises:
    """The solver's own times and states of a range's trajectories: home, or (one trajectory of a call that was lent an array) the states
    in the answer's place on the device."""
    var n = call.p[DP_N]
    var most = 0
    for t in range(count):  # driver-loop: over the trajectories' counts
        most = max(most, Int(host[t * own + DI_TAKEN]) + 1)
    var stays = call.steps_stay
    var cells = count * most
    var times = ctx.enqueue_create_buffer[DType.float32](cells)
    var address = 0
    if stays:
        address = call.made.make(String("y"), MEMBER_F32, [n, most], 4 * n * most, 1)
    var states = answer_words[DType.float32](ctx, address, cells * n, stays)
    ctx.enqueue_function[dde_steps_kernel](spec.unsafe_ptr(), ws.unsafe_ptr(), iw.unsafe_ptr(), times.unsafe_ptr(), states.unsafe_ptr(),
                                           Int64(most), Int64(cells), grid_dim=(_grid(cells), 1, 1), block_dim=(_TPB, 1, 1))
    var t_home = _words_home(ctx, times, cells)
    if stays:
        publish_words(ctx, address, cells * n, MEMBER_F32)
        call.steps[0] = t_home^
    else:
        var y_home = _words_home(ctx, states, cells * n)
        for t in range(count):  # PACK: each trajectory's own, without what the longest has more
            var m = Int(host[t * own + DI_TAKEN]) + 1
            var rows = List[Float32](capacity=m * (1 + n))
            rows.extend(Span(t_home)[t * most : t * most + m])
            for i in range(n):  # PACK: a row a component
                rows.extend(Span(y_home)[(t * n + i) * most : (t * n + i) * most + m])
            call.steps[first + t] = rows^
    _ = times^
    _ = states^


def dde_cut_kernel(src: FPtr, dst: FPtr, wide: Int64, kept: Int64, words: Int64):
    """Thread t: word t of the first `kept` columns of rows of `wide`."""
    var t = launch_tid()
    if t >= Int(words):
        return
    var row = t // Int(kept)
    dst[unsafe_offset=t] = src[unsafe_offset=row * Int(wide) + t - row * Int(kept)]


def _cut(ctx: DeviceContext, mut call: DdeCall, mut ys: DeviceBuffer[DType.float32]) raises:
    """One trajectory that did not come to every time of t_eval, its y on the device: the columns it reached as the answer in the place
    of the whole one; none reached: no device answer (the entry's field holds no column)."""
    var n = call.p[DP_N]
    var kept = Int(call.reached[0])
    var shorter = LentAnswers(True)
    if kept > 0:
        var address = shorter.make(String("y"), MEMBER_F32, [n, kept], 4 * n * kept, 1)
        var dst = answer_words[DType.float32](ctx, address, n * kept, True)
        ctx.enqueue_function[dde_cut_kernel](ys.unsafe_ptr(), dst.unsafe_ptr(), Int64(call.p[DP_NT]), Int64(kept), Int64(n * kept),
                                             grid_dim=(_grid(n * kept), 1, 1), block_dim=(_TPB, 1, 1))
        publish_words(ctx, address, n * kept, MEMBER_F32)
        _ = dst^  # a view: `shorter` holds the words
    ctx.synchronize()  # (the whole answer's words are freed with `shorter` below)
    swap(call.made, shorter)


def _run[M: Int, ASKS: Bool](mut call: DdeCall, pulls: Bool, asked: AskedSteps, replay: List[ArcPointer[StepReplay]]) raises:
    """ASKS (lane w1253): the programs call the library: a launch is a round (dde/solve_body.mojo `dd_asked`), and between two of them
    each trajectory that asked has its program replayed (optimize/asked_stepper.mojo) by `replay`'s one value; every other instance is
    given none, and makes none of the round's words."""
    var ctx = sequence_ctx()
    var total = call.p[DP_COUNT]
    var own = dd_ints(call.p[DP_NE])
    var resets = call.p[DP_RESETS] != 0
    var prm = transfer_upload_list[DType.float32](ctx, call.c, len(call.c), len(call.c))
    var y0 = lent_words[DType.float32](ctx, call.y0.at, call.y0.words, call.y0.there)
    var args = lent_words[DType.float32](ctx, call.args.at, call.args.words, call.args.there)
    var hist = lent_words[DType.float32](ctx, call.hist.at, call.hist.words, call.hist.there)
    var ys = answer_words[DType.float32](ctx, call.ys, call.answer_words(), call.there and call.ys != 0)
    var given = lent_words[DType.float32](ctx, call.given.at, call.given.words, call.given.there)
    var y0_words = total * call.p[DP_N] if pulls else 0
    var args_words = total * call.p[DP_NARGS] if pulls else 0
    var hist_words = total * call.p[DP_NHIST] if pulls else 0
    var y0_bar = answer_words[DType.float32](ctx, call.y0_bar, y0_words, call.there)
    var args_bar = answer_words[DType.float32](ctx, call.args_bar, args_words, call.there and call.args_bar != 0)
    var hist_bar = answer_words[DType.float32](ctx, call.hist_bar, hist_words, call.there and call.hist_bar != 0)
    var p = call.p.copy()  # with the workspace as long as the ranges so far needed it
    var ints = dde_ints(p)
    var spec = transfer_upload_list[DType.int32](ctx, ints, len(ints), len(ints))
    var most = opt_range(p[DP_WORDS] + own, total)
    var ws = ctx.enqueue_create_buffer[DType.float32](most * p[DP_WORDS])
    var iw = ctx.enqueue_create_buffer[DType.int32](most * own)
    var host = List[Int32](length=most * own, fill=Int32(0))
    var wide = dd_report_ints(call.p[DP_NE])
    var beside = List[DeviceBuffer[DType.int32]]()  # lane w1253: the ints beside a trajectory's own, and the host's copy
    var reports = List[Int32]()
    var tapes = List[ArcPointer[StepTapes]]()
    comptime if ASKS:
        beside.append(ctx.enqueue_create_buffer[DType.int32](most * wide))
        reports.resize(most * wide, Int32(0))
    var first = 0
    while first < total:  # driver-loop: over the ranges of a batch (one unless it is huge)
        var count = min(most, total - first)
        var start = True
        var going = True
        comptime if ASKS:
            tapes.clear()
            tapes.append(ArcPointer(StepTapes(call.c, count, call.p[DP_ASK_D], call.p[DP_ASK_ROOM])))
        while going:  # driver-loop: over the launches of DP_LAUNCH steps a trajectory
            comptime if ASKS:
                tapes[0][].round(asked.where)
                if p[DP_ASK_ROWS] != tapes[0][].rows:  # (the first round of a call, and one whose tapes grew)
                    p[DP_ASK_ROWS] = tapes[0][].rows
                    var round_ints = dde_ints(p)
                    var round_spec = transfer_upload_list[DType.int32](ctx, round_ints, len(round_ints), len(round_ints))
                    ctx.synchronize()  # (the ints are read, and the words they replace are freed below)
                    swap(spec, round_spec)
                    _ = round_spec^
                    _ = len(round_ints)
                ctx.enqueue_function[dde_asked_kernel[M]](
                    y0.unsafe_ptr(), args.unsafe_ptr(), hist.unsafe_ptr(), tapes[0][].block.there[0].unsafe_ptr(), spec.unsafe_ptr(),
                    ws.unsafe_ptr(), iw.unsafe_ptr(), beside[0].unsafe_ptr(), ys.unsafe_ptr(), Int32(first), Int32(count),
                    Int32(1 if start else 0), grid_dim=(_grid(count), 1, 1), block_dim=(_TPB, 1, 1))
                _ints_queue(ctx, beside[0], count * wide, reports)
            else:
                if resets:
                    ctx.enqueue_function[dde_solve_kernel[M, True]](
                        y0.unsafe_ptr(), args.unsafe_ptr(), hist.unsafe_ptr(), prm.unsafe_ptr(), spec.unsafe_ptr(), ws.unsafe_ptr(), iw.unsafe_ptr(),
                        ys.unsafe_ptr(), Int32(first), Int32(count), Int32(1 if start else 0), grid_dim=(_grid(count), 1, 1), block_dim=(_TPB, 1, 1))
                else:
                    ctx.enqueue_function[dde_solve_kernel[M, False]](
                        y0.unsafe_ptr(), args.unsafe_ptr(), hist.unsafe_ptr(), prm.unsafe_ptr(), spec.unsafe_ptr(), ws.unsafe_ptr(), iw.unsafe_ptr(),
                        ys.unsafe_ptr(), Int32(first), Int32(count), Int32(1 if start else 0), grid_dim=(_grid(count), 1, 1), block_dim=(_TPB, 1, 1))
            start = False
            _ints_home(ctx, iw, count, own, host)
            comptime if ASKS:
                _ = tapes[0][].answered(Int(reports.unsafe_ptr()), wide, own, asked, replay[0][])  # (one that asked still runs: below)
                _ = len(reports)
            going = False
            var rows_full = False
            var hits_full = False
            for t in range(count):  # driver-loop: over the trajectories' states (what the next launch has to do)
                var state = Int(host[t * own + DI_STATE])
                going = going or state == DD_RUNNING
                rows_full = rows_full or state == DD_FULL_ROWS
                hits_full = hits_full or state == DD_FULL_HITS
            if not (rows_full or hits_full):
                continue
            going = True
            p = dde_longer(p, rows_full, hits_full)
            if p[DP_WORDS] > DD_MOST_WORDS:
                call.fail[first] = Int32(DD_TOO_LONG)  # (the call is refused: dde/dde_entry.mojo)
                return
            var longer_ints = dde_ints(p)
            var longer_spec = transfer_upload_list[DType.int32](ctx, longer_ints, len(longer_ints), len(longer_ints))
            most = min(most, opt_range(p[DP_WORDS] + own, total))
            var longer = ctx.enqueue_create_buffer[DType.float32](most * p[DP_WORDS])
            if count <= most:
                ctx.enqueue_function[dde_move_kernel](
                    spec.unsafe_ptr(), longer_spec.unsafe_ptr(), ws.unsafe_ptr(), longer.unsafe_ptr(), iw.unsafe_ptr(), Int32(count),
                    grid_dim=(_grid(count), 1, 1), block_dim=(_TPB, 1, 1))
                ctx.synchronize()
            else:
                count = most
                start = True
                comptime if ASKS:  # (the range is begun again)
                    tapes.clear()
                    tapes.append(ArcPointer(StepTapes(call.c, count, call.p[DP_ASK_D], call.p[DP_ASK_ROOM])))
            swap(ws, longer)
            swap(spec, longer_spec)
            _ = longer^
            _ = longer_spec^
        for t in range(count):  # driver-loop: over the trajectories' numbers (PACK)
            call.state[first + t] = host[t * own + DI_STATE]
            call.fail[first + t] = host[t * own + DI_FAIL]
            call.reached[first + t] = host[t * own + DI_TIMES]
            call.nfev[first + t] = host[t * own + DI_NFEV]
            call.taken[first + t] = host[t * own + DI_TAKEN]
        if call.p[DP_NE] > 0 and not pulls:
            _take_hits(ctx, call, spec, ws, host, first, count, own)
        if call.stepwise():
            _take_steps(ctx, call, spec, ws, iw, host, first, count, own)
        start = True
        going = pulls
        while going:  # driver-loop: over the launches of DP_LAUNCH steps a trajectory, backward
            comptime if ASKS:  # lane w1265: a launch is a round, as forward
                tapes[0][].round(asked.where)
                if p[DP_ASK_ROWS] != tapes[0][].rows:  # (the tapes grew)
                    p[DP_ASK_ROWS] = tapes[0][].rows
                    var round_ints = dde_ints(p)
                    var round_spec = transfer_upload_list[DType.int32](ctx, round_ints, len(round_ints), len(round_ints))
                    ctx.synchronize()  # (the ints are read, and the words they replace are freed below)
                    swap(spec, round_spec)
                    _ = round_spec^
                    _ = len(round_ints)
                ctx.enqueue_function[dde_asked_pull_kernel[M]](
                    tapes[0][].block.there[0].unsafe_ptr(), spec.unsafe_ptr(), ws.unsafe_ptr(), iw.unsafe_ptr(), beside[0].unsafe_ptr(),
                    given.unsafe_ptr(), y0_bar.unsafe_ptr(), args_bar.unsafe_ptr(), hist_bar.unsafe_ptr(), Int32(first), Int32(count),
                    Int32(1 if start else 0), grid_dim=(_grid(count), 1, 1), block_dim=(_TPB, 1, 1))
                _ints_queue(ctx, beside[0], count * wide, reports)
            else:
                ctx.enqueue_function[dde_pull_kernel[M]](
                    prm.unsafe_ptr(), spec.unsafe_ptr(), ws.unsafe_ptr(), iw.unsafe_ptr(), given.unsafe_ptr(), y0_bar.unsafe_ptr(),
                    args_bar.unsafe_ptr(), hist_bar.unsafe_ptr(), Int32(first), Int32(count), Int32(1 if start else 0),
                    grid_dim=(_grid(count), 1, 1), block_dim=(_TPB, 1, 1))
            start = False
            _ints_home(ctx, iw, count, own, host)
            comptime if ASKS:
                _ = tapes[0][].answered(Int(reports.unsafe_ptr()), wide, own, asked, replay[0][])  # (one that asked is not DD_PULLED)
                _ = len(reports)
            going = False
            for t in range(count):  # driver-loop: over the trajectories' states
                going = going or Int(host[t * own + DI_STATE]) != DD_PULLED
        first += count
    if call.cuts and call.there and call.ys != 0 and Int(call.reached[0]) < call.p[DP_NT]:
        _cut(ctx, call, ys)
    else:
        _land(ctx, ys, call.answer_words(), call.ys, call.there)
    _land(ctx, y0_bar, y0_words, call.y0_bar, call.there)
    _land(ctx, args_bar, args_words, call.args_bar, call.there)
    _land(ctx, hist_bar, hist_words, call.hist_bar, call.there)
    if call.there:
        ctx.synchronize()
    _ = prm^
    _ = y0^
    _ = args^
    _ = hist^
    _ = ys^
    _ = given^
    _ = y0_bar^
    _ = args_bar^
    _ = hist_bar^
    _ = spec^
    _ = ws^
    _ = iw^
    _ = len(beside)
    _ = len(tapes)


def _by_method[ASKS: Bool](mut call: DdeCall, pulls: Bool, asked: AskedSteps, replay: List[ArcPointer[StepReplay]]) raises:
    var method = call.p[DP_METHOD]
    if method == PK_METHOD_RK45:
        _run[PK_METHOD_RK45, ASKS](call, pulls, asked, replay)
    elif method == PK_METHOD_RK23:
        _run[PK_METHOD_RK23, ASKS](call, pulls, asked, replay)
    else:
        _run[PK_METHOD_DOP853, ASKS](call, pulls, asked, replay)


def dde_run_device(mut call: DdeCall, pulls: Bool, asked: AskedSteps) raises:
    """Every trajectory forward and, `pulls`, its gradient. `asked`: the programs where they call the library (lane w1253)."""
    var replay = List[ArcPointer[StepReplay]]()
    if not asked.on:
        _by_method[False](call, pulls, asked, replay)
        return
    replay.append(ArcPointer(StepReplay(asked)))
    try:
        _by_method[True](call, pulls, asked, replay)
        replay[0][].end()
    except problem:
        replay[0][].close()
        raise problem^
