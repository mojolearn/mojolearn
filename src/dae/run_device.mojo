# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The differential-algebraic solver on the device, one thread a state: the integration is optimize/device_ivp.mojo's launches
over dae/stepper.mojo; the starts and the backward pass are here, by the bodies the host column runs. A backward launch takes one
chunk of the kept rows, at most the steps a forward launch took. States whose workspace would not fit run in ranges. An array a session
lends is read where it lies, and the answers of such a call stay on the device (core/device_lent.mojo)."""
from core.device_lent import answer_words, device_view, publish_words
from core.transfer import TRANSFER_TIER_IDENTICAL, transfer_download_i32_into
from dae.call import DAE_ANSWERS, DAE_HOME, DAE_STAYS, DaePull, DaeStart
from dae.pull_body import (
    DAE_BACK_INTS, dae_pull_begin, dae_pull_end, dae_pull_end_asked, dae_pull_ints, dae_pull_rows, dae_pull_rows_asked, dae_pull_words,
)
from dae.start_body import (
    DAE_ASKED_INTS, dae_start_asked_unit, dae_start_unit, dae_start_words, dae_turn_asked_unit, dae_turn_unit, dae_turn_words,
)
from dae.stepper import DaeStepper, dae_kept_words
from max.gpu.host import DeviceBuffer, DeviceContext
from optimize.asked_stepper import AskedSteps, StepReplay, StepTapes
from optimize.device import OPT_TPB, _down_words, _gid, _grid, _opt_ctx, _up, _up_bound, _up_i32, _up_words, opt_words32
from optimize.device_ivp import ivp_run_device
from optimize.linalg_body import PF, PI
from optimize.stepper_call import stepper_bytes, stepper_dtype
from optimize.words import (
    IV_ASKS, IV_ASK_POINT, IV_ASK_ROOM, IV_ASK_ROWS, IV_COUNT, IV_FLOATS, IV_LEN, IV_N, IV_NARGS, IV_NT, IV_STEPS, opt_range,
)
from pkpd.width_steps import WPtr

comptime _INT_POOL = "MojolearnDaeIntStagesIdenticalV1" if TRANSFER_TIER_IDENTICAL else "MojolearnDaeIntStagesFastV1"


def dae_solve_device[IMPLICIT: Bool, M: Int, KEPT: Bool, ASKED: Bool = False, RESETS: Bool = False, W: DType = DType.float32](
    a: List[Int], p: List[Int]) raises:
    ivp_run_device[M, DaeStepper[IMPLICIT, M, KEPT, ASKED, W], RESETS](a, p)


def dae_start_kernel[IMPLICIT: Bool, W: DType](y0: WPtr[W], yp0: WPtr[W], prm: WPtr[W], spec: PI, ws: WPtr[W], piv: PI, pair: WPtr[W],
                                               state: WPtr[W], slope: WPtr[W], status: PI, first: Int32, count: Int32, guessed: Int32):
    """State first + t on thread t, its slices t of the workspace and the pivots."""
    var t = _gid()
    if t >= Int(count):
        return
    var n = Int(spec[unsafe_offset=IV_N])
    var b = Int(first) + t
    status[unsafe_offset=b] = Int32(dae_start_unit[IMPLICIT, False, W](
        prm, spec, ws.unsafe_offset(t * dae_start_words(spec)), piv.unsafe_offset(t * n), y0.unsafe_offset(b * n),
        yp0.unsafe_offset(b * n), guessed != Int32(0), pair.unsafe_offset(2 * b * n), state.unsafe_offset(b * n),
        slope.unsafe_offset(b * n)))


def dae_turn_kernel[IMPLICIT: Bool, W: DType](y0: WPtr[W], yp0: WPtr[W], prm: WPtr[W], spec: PI, ws: WPtr[W], piv: PI, given_y: WPtr[W],
                                              given_yp: WPtr[W], y_bar: WPtr[W], yp_bar: WPtr[W], args_bar: WPtr[W], status: PI, first: Int32,
                                              count: Int32, guessed: Int32):
    """The gradient of a number in state first + t's consistent pair."""
    var t = _gid()
    if t >= Int(count):
        return
    var n = Int(spec[unsafe_offset=IV_N])
    var b = Int(first) + t
    status[unsafe_offset=b] = Int32(dae_turn_unit[IMPLICIT, False, W](
        prm, spec, ws.unsafe_offset(t * dae_turn_words(spec)), piv.unsafe_offset(t * n), y0.unsafe_offset(b * n),
        yp0.unsafe_offset(b * n), guessed != Int32(0), given_y.unsafe_offset(b * n), given_yp.unsafe_offset(b * n),
        y_bar.unsafe_offset(b * n), yp_bar.unsafe_offset(b * n), args_bar.unsafe_offset(b * Int(spec[unsafe_offset=IV_NARGS]))))


def dae_rows_kernel[IMPLICIT: Bool, M: Int, W: DType](prm: WPtr[W], spec: PI, ws: WPtr[W], iw: PI, rows: WPtr[W], counts: PI, given: WPtr[W],
                                                      first: Int32, count: Int32, begin: Int32):
    """One chunk of state first + t's steps backward."""
    var t = _gid()
    if t >= Int(count):
        return
    var n = Int(spec[unsafe_offset=IV_N])
    var own = ws.unsafe_offset(t * dae_pull_words(M, spec))
    var ints = iw.unsafe_offset(t * dae_pull_ints(n))
    if begin != Int32(0):
        dae_pull_begin[IMPLICIT, M, False, W](prm, spec, own, ints)
    var row = Int(spec[unsafe_offset=IV_STEPS]) * (1 + n + dae_kept_words(M, n))
    dae_pull_rows[IMPLICIT, M, False, W](prm, spec, own, ints, rows.unsafe_offset(t * row), Int(counts[unsafe_offset=t]),
                                         given.unsafe_offset((Int(first) + t) * n * Int(spec[unsafe_offset=IV_NT])))


def dae_ends_kernel[IMPLICIT: Bool, M: Int, W: DType](prm: WPtr[W], spec: PI, ws: WPtr[W], iw: PI, pair: WPtr[W], y0: WPtr[W], yp0: WPtr[W],
                                                      given: WPtr[W], whole: PI, y_bar: WPtr[W], yp_bar: WPtr[W], args_bar: WPtr[W],
                                                      first: Int32, count: Int32, guessed: Int32):
    """State first + t's answers."""
    var t = _gid()
    if t >= Int(count):
        return
    var n = Int(spec[unsafe_offset=IV_N])
    var b = Int(first) + t
    dae_pull_end[IMPLICIT, M, False, W](
        prm, spec, ws.unsafe_offset(t * dae_pull_words(M, spec)), iw.unsafe_offset(t * dae_pull_ints(n)), pair.unsafe_offset(2 * b * n),
        y0.unsafe_offset(b * n), yp0.unsafe_offset(b * n), guessed != Int32(0), given.unsafe_offset(b * n * Int(spec[unsafe_offset=IV_NT])),
        whole[unsafe_offset=t] != Int32(0), y_bar.unsafe_offset(b * n), yp_bar.unsafe_offset(b * n),
        args_bar.unsafe_offset(b * Int(spec[unsafe_offset=IV_NARGS])))


def _guess[W: DType = DType.float32](ctx: DeviceContext, call: DaeStart, words: Int) raises -> DeviceBuffer[W]:
    """The guessed slopes; without one a buffer that no thread reads."""
    if call.yp0 == 0:
        return ctx.enqueue_create_buffer[W](words)
    return _up_words[W](ctx, call.yp0, words, call.yp0_there)


def _statuses(ctx: DeviceContext, status: DeviceBuffer[DType.int32], B: Int) raises -> List[Int32]:
    """The states' status words home; waits for the launches."""
    var home = List[Int32](length=B, fill=Int32(0))
    _told(ctx, status, B, home)
    return home^


def _told(ctx: DeviceContext, told: DeviceBuffer[DType.int32], count: Int, mut home: List[Int32]) raises:
    """`count` words of `told` into `home`, which a call's rounds share; waits for the launches."""
    transfer_download_i32_into[_INT_POOL](ctx, told, count,
                                          MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(home.unsafe_ptr())))
    _ = len(home)  # (written through its address)


def dae_start_device[IMPLICIT: Bool, W: DType](p: List[Int], c: List[Scalar[W]], call: DaeStart, B: Int) raises -> List[Int32]:
    """Every state's consistent pair and its halves; the states' DAE_START_* words."""
    var ctx = _opt_ctx()
    var n = p[IV_N]
    var plan = opt_words32(p)
    var words = dae_start_words(PI(unsafe_from_address=Int(plan.unsafe_ptr())))
    var most = opt_range(words * (stepper_bytes[W]() // 4) + n, B)  # (in 32-bit words)
    var spec = _up_i32(ctx, plan)
    var prm = _up_bound[W](ctx, Int(c.unsafe_ptr()), p[IV_FLOATS], False, p, IV_LEN)
    var y0 = _up_words[W](ctx, call.y0, B * n, call.y0_there)
    var yp0 = _guess[W](ctx, call, B * n)
    var ws = ctx.enqueue_create_buffer[W](most * words)
    var piv = ctx.enqueue_create_buffer[DType.int32](most * n)
    var pair = answer_words[W](ctx, call.pair, 2 * B * n, call.pair != 0)
    var state = answer_words[W](ctx, call.first, B * n, call.end != DAE_HOME)
    var slope = answer_words[W](ctx, call.slope, B * n, call.end == DAE_ANSWERS)
    var status = ctx.enqueue_create_buffer[DType.int32](B)
    var first = 0
    while first < B:  # driver-loop: over the ranges of a batch (one unless it is huge)
        var count = min(most, B - first)
        ctx.enqueue_function[dae_start_kernel[IMPLICIT, W]](
            y0.unsafe_ptr(), yp0.unsafe_ptr(), prm.unsafe_ptr(), spec.unsafe_ptr(), ws.unsafe_ptr(), piv.unsafe_ptr(),
            pair.unsafe_ptr(), state.unsafe_ptr(), slope.unsafe_ptr(), status.unsafe_ptr(), Int32(first), Int32(count),
            Int32(0 if call.yp0 == 0 else 1), grid_dim=(_grid(count), 1, 1), block_dim=(OPT_TPB, 1, 1))
        first += count
    if call.end != DAE_STAYS:
        _land(ctx, state, 0, B * n, call.first, call.end == DAE_ANSWERS)
        _land(ctx, slope, 0, B * n, call.slope, call.end == DAE_ANSWERS)
    var home = _statuses(ctx, status, B)
    _ = spec^  # named past the wait
    _ = prm^
    _ = y0^
    _ = yp0^
    _ = ws^
    _ = piv^
    _ = pair^
    _ = state^
    _ = slope^
    _ = status^
    _ = plan^
    _ = len(c)
    return home^


def dae_start_asked_kernel[IMPLICIT: Bool](y0: PF, yp0: PF, prm: PF, spec: PI, ws: PF, piv: PI, pair: PF, state: PF, slope: PF, told: PI,
                                           first: Int32, count: Int32, guessed: Int32, start: Int32):
    """`dae_start_kernel` for programs that call the library: one run of a round (dae/start_body.mojo `dae_start_asked_unit`); the
    tapes and `told` are the range's, the starts and the answers the call's."""
    var t = _gid()
    if t >= Int(count):
        return
    var n = Int(spec[unsafe_offset=IV_N])
    var b = Int(first) + t
    dae_start_asked_unit[IMPLICIT](
        prm, spec, ws.unsafe_offset(t * dae_start_words(spec)), piv.unsafe_offset(t * n), y0.unsafe_offset(b * n),
        yp0.unsafe_offset(b * n), guessed != Int32(0), pair.unsafe_offset(2 * b * n), state.unsafe_offset(b * n),
        slope.unsafe_offset(b * n), told.unsafe_offset(t * DAE_ASKED_INTS), t, start != Int32(0))


def dae_start_asked_device[IMPLICIT: Bool](p: List[Int], c: List[Float32], call: DaeStart, B: Int, asked: AskedSteps,
                                           replay: StepReplay) raises -> List[Int32]:
    """`dae_start_device` for programs that call the library: a range of states in rounds, one launch and then a replay for each
    state that asked (optimize/asked_stepper.mojo). A round brings home DAE_ASKED_INTS words a state."""
    var ctx = _opt_ctx()
    var n = p[IV_N]
    var q = p.copy()
    q[IV_ASKS] = len(c)
    var sized = opt_words32(q)
    var words = dae_start_words(PI(unsafe_from_address=Int(sized.unsafe_ptr())))
    var most = opt_range(words + n, B)
    var y0 = _up(ctx, call.y0, B * n, call.y0_there)
    var yp0 = _guess(ctx, call, B * n)
    var ws = ctx.enqueue_create_buffer[DType.float32](most * words)
    var piv = ctx.enqueue_create_buffer[DType.int32](most * n)
    var pair = answer_words[DType.float32](ctx, call.pair, 2 * B * n, call.pair != 0)
    var state = answer_words[DType.float32](ctx, call.first, B * n, call.end != DAE_HOME)
    var slope = answer_words[DType.float32](ctx, call.slope, B * n, call.end == DAE_ANSWERS)
    var told = ctx.enqueue_create_buffer[DType.int32](most * DAE_ASKED_INTS)
    var home = List[Int32](length=most * DAE_ASKED_INTS, fill=Int32(0))
    var spec = _up_i32(ctx, sized)
    var status = List[Int32](capacity=B)
    var first = 0
    while first < B:  # driver-loop: over the ranges of a batch (one unless it is huge)
        var count = min(most, B - first)
        var tapes = StepTapes(c, count, q[IV_ASK_POINT], q[IV_ASK_ROOM])
        tapes.lay(asked)
        q[IV_COUNT] = count
        q[IV_ASK_ROWS] = 0  # (the first round sends the range's ints up; they went up every round)
        var start = True
        while True:  # driver-loop: over the rounds (one an evaluation of the state that asks most)
            _round(ctx, tapes, asked.where, q, spec)
            var prm = device_view[DType.float32](ctx, tapes.block.base(), tapes.block.count)
            ctx.enqueue_function[dae_start_asked_kernel[IMPLICIT]](
                y0.unsafe_ptr(), yp0.unsafe_ptr(), prm.unsafe_ptr(), spec.unsafe_ptr(), ws.unsafe_ptr(), piv.unsafe_ptr(),
                pair.unsafe_ptr(), state.unsafe_ptr(), slope.unsafe_ptr(), told.unsafe_ptr(), Int32(first), Int32(count),
                Int32(0 if call.yp0 == 0 else 1), Int32(1 if start else 0), grid_dim=(_grid(count), 1, 1), block_dim=(OPT_TPB, 1, 1))
            _told(ctx, told, count * DAE_ASKED_INTS, home)  # waits for the launch
            _ = prm^  # named past the wait
            start = False
            if tapes.answered(Int(home.unsafe_ptr()), DAE_ASKED_INTS, 1, asked, replay):
                _ = len(home)  # (read through its address)
                continue
            for t in range(count):  # driver-loop: over the states' status words
                status.append(home[t * DAE_ASKED_INTS])
            break
        _ = tapes^
        first += count
    if call.end != DAE_STAYS:
        _land(ctx, state, 0, B * n, call.first, call.end == DAE_ANSWERS)
        _land(ctx, slope, 0, B * n, call.slope, call.end == DAE_ANSWERS)
    ctx.synchronize()
    _ = spec^
    _ = y0^
    _ = yp0^
    _ = ws^
    _ = piv^
    _ = pair^
    _ = state^
    _ = slope^
    _ = told^
    _ = sized^
    return status^


def dae_turn_device[IMPLICIT: Bool, W: DType](p: List[Int], c: List[Scalar[W]], call: DaeStart, B: Int) raises -> List[Int32]:
    """The gradient of a number in every state's consistent pair; the states' DAE_START_* words."""
    var ctx = _opt_ctx()
    var n = p[IV_N]
    var k = p[IV_NARGS]
    var plan = opt_words32(p)
    var words = dae_turn_words(PI(unsafe_from_address=Int(plan.unsafe_ptr())))
    var most = opt_range(words * (stepper_bytes[W]() // 4) + n, B)  # (in 32-bit words)
    var there = call.end == DAE_ANSWERS
    var spec = _up_i32(ctx, plan)
    var prm = _up_bound[W](ctx, Int(c.unsafe_ptr()), p[IV_FLOATS], False, p, IV_LEN)
    var y0 = _up_words[W](ctx, call.y0, B * n, call.y0_there)
    var yp0 = _guess[W](ctx, call, B * n)
    var given_y = _up_words[W](ctx, call.given_y, B * n, call.given_y_there)
    var given_yp = _up_words[W](ctx, call.given_yp, B * n, call.given_yp_there)
    var ws = ctx.enqueue_create_buffer[W](most * words)
    var piv = ctx.enqueue_create_buffer[DType.int32](most * n)
    var y_bar = answer_words[W](ctx, call.first, B * n, there)
    var yp_bar = answer_words[W](ctx, call.slope, B * n, there)
    var args_bar = answer_words[W](ctx, call.args_bar, B * k, there)
    var status = ctx.enqueue_create_buffer[DType.int32](B)
    var first = 0
    while first < B:  # driver-loop: over the ranges of a batch (one unless it is huge)
        var count = min(most, B - first)
        ctx.enqueue_function[dae_turn_kernel[IMPLICIT, W]](
            y0.unsafe_ptr(), yp0.unsafe_ptr(), prm.unsafe_ptr(), spec.unsafe_ptr(), ws.unsafe_ptr(), piv.unsafe_ptr(),
            given_y.unsafe_ptr(), given_yp.unsafe_ptr(), y_bar.unsafe_ptr(), yp_bar.unsafe_ptr(), args_bar.unsafe_ptr(),
            status.unsafe_ptr(), Int32(first), Int32(count), Int32(0 if call.yp0 == 0 else 1),
            grid_dim=(_grid(count), 1, 1), block_dim=(OPT_TPB, 1, 1))
        first += count
    _land(ctx, y_bar, 0, B * n, call.first, there)
    _land(ctx, yp_bar, 0, B * n, call.slope, there)
    _land(ctx, args_bar, 0, B * k, call.args_bar, there)
    var home = _statuses(ctx, status, B)
    _ = spec^  # named past the wait
    _ = prm^
    _ = y0^
    _ = yp0^
    _ = given_y^
    _ = given_yp^
    _ = ws^
    _ = piv^
    _ = y_bar^
    _ = yp_bar^
    _ = args_bar^
    _ = status^
    _ = plan^
    _ = len(c)
    return home^


# ---------------------------------------------------------------- the gradients of a call whose programs call the library (lane w1265)


def dae_turn_asked_kernel[IMPLICIT: Bool](y0: PF, yp0: PF, prm: PF, spec: PI, ws: PF, piv: PI, given_y: PF, given_yp: PF, y_bar: PF,
                                          yp_bar: PF, args_bar: PF, told: PI, first: Int32, count: Int32, guessed: Int32, start: Int32):
    """`dae_turn_kernel` for programs that call the library: one run of a round (dae/start_body.mojo `dae_turn_asked_unit`)."""
    var t = _gid()
    if t >= Int(count):
        return
    var n = Int(spec[unsafe_offset=IV_N])
    var b = Int(first) + t
    dae_turn_asked_unit[IMPLICIT](
        prm, spec, ws.unsafe_offset(t * dae_turn_words(spec)), piv.unsafe_offset(t * n), y0.unsafe_offset(b * n),
        yp0.unsafe_offset(b * n), guessed != Int32(0), given_y.unsafe_offset(b * n), given_yp.unsafe_offset(b * n),
        y_bar.unsafe_offset(b * n), yp_bar.unsafe_offset(b * n), args_bar.unsafe_offset(b * Int(spec[unsafe_offset=IV_NARGS])),
        told.unsafe_offset(t * DAE_ASKED_INTS), t, start != Int32(0))


def dae_rows_asked_kernel[IMPLICIT: Bool, M: Int](prm: PF, spec: PI, ws: PF, iw: PI, rows: PF, counts: PI, given: PF, told: PI,
                                                  first: Int32, count: Int32, begin: Int32, start: Int32):
    """`dae_rows_kernel` for programs that call the library: one run of a round of the chunk (dae/pull_body.mojo)."""
    var t = _gid()
    if t >= Int(count):
        return
    var n = Int(spec[unsafe_offset=IV_N])
    var own = ws.unsafe_offset(t * dae_pull_words(M, spec))
    var ints = iw.unsafe_offset(t * dae_pull_ints(n))
    if begin != Int32(0):
        dae_pull_begin[IMPLICIT, M, True](prm, spec, own, ints)
    var row = Int(spec[unsafe_offset=IV_STEPS]) * (1 + n + dae_kept_words(M, n))
    dae_pull_rows_asked[IMPLICIT, M](prm, spec, own, ints, rows.unsafe_offset(t * row), Int(counts[unsafe_offset=t]),
                                     given.unsafe_offset((Int(first) + t) * n * Int(spec[unsafe_offset=IV_NT])),
                                     told.unsafe_offset(t * DAE_BACK_INTS), t, start != Int32(0))


def dae_ends_asked_kernel[IMPLICIT: Bool, M: Int](prm: PF, spec: PI, ws: PF, iw: PI, pair: PF, y0: PF, yp0: PF, given: PF, whole: PI,
                                                  y_bar: PF, yp_bar: PF, args_bar: PF, told: PI, first: Int32, count: Int32,
                                                  guessed: Int32, start: Int32):
    """`dae_ends_kernel` for programs that call the library: one run of a round."""
    var t = _gid()
    if t >= Int(count):
        return
    var n = Int(spec[unsafe_offset=IV_N])
    var b = Int(first) + t
    dae_pull_end_asked[IMPLICIT, M](
        prm, spec, ws.unsafe_offset(t * dae_pull_words(M, spec)), iw.unsafe_offset(t * dae_pull_ints(n)), pair.unsafe_offset(2 * b * n),
        y0.unsafe_offset(b * n), yp0.unsafe_offset(b * n), guessed != Int32(0), given.unsafe_offset(b * n * Int(spec[unsafe_offset=IV_NT])),
        whole[unsafe_offset=t] != Int32(0), y_bar.unsafe_offset(b * n), yp_bar.unsafe_offset(b * n),
        args_bar.unsafe_offset(b * Int(spec[unsafe_offset=IV_NARGS])), told.unsafe_offset(t * DAE_BACK_INTS), t, start != Int32(0))


def _round(ctx: DeviceContext, mut tapes: StepTapes, where: String, mut q: List[Int], mut spec: DeviceBuffer[DType.int32]) raises:
    """One more round of `tapes`: its limit, and the call's ints on the device again where the tapes grew."""
    tapes.round(where)
    if q[IV_ASK_ROWS] == tapes.rows:
        return
    q[IV_ASK_ROWS] = tapes.rows
    var plan = opt_words32(q)
    var words = _up_i32(ctx, plan)
    ctx.synchronize()  # (the ints are read, and no launch reads the ones they replace)
    swap(spec, words)
    _ = words^
    _ = len(plan)


def dae_turn_asked_device[IMPLICIT: Bool](p: List[Int], c: List[Float32], call: DaeStart, B: Int, asked: AskedSteps,
                                          replay: StepReplay) raises -> List[Int32]:
    """`dae_turn_device` for programs that call the library, in rounds, a range of states at a time (`dae_start_asked_device`)."""
    var ctx = _opt_ctx()
    var n = p[IV_N]
    var k = p[IV_NARGS]
    var q = p.copy()
    q[IV_ASKS] = len(c)
    var sized = opt_words32(q)
    var words = dae_turn_words(PI(unsafe_from_address=Int(sized.unsafe_ptr())))
    var most = opt_range(words + n, B)
    var there = call.end == DAE_ANSWERS
    var y0 = _up(ctx, call.y0, B * n, call.y0_there)
    var yp0 = _guess(ctx, call, B * n)
    var given_y = _up(ctx, call.given_y, B * n, call.given_y_there)
    var given_yp = _up(ctx, call.given_yp, B * n, call.given_yp_there)
    var ws = ctx.enqueue_create_buffer[DType.float32](most * words)
    var piv = ctx.enqueue_create_buffer[DType.int32](most * n)
    var y_bar = answer_words[DType.float32](ctx, call.first, B * n, there)
    var yp_bar = answer_words[DType.float32](ctx, call.slope, B * n, there)
    var args_bar = answer_words[DType.float32](ctx, call.args_bar, B * k, there)
    var told = ctx.enqueue_create_buffer[DType.int32](most * DAE_ASKED_INTS)
    var spec = _up_i32(ctx, sized)
    var home = List[Int32](length=most * DAE_ASKED_INTS, fill=Int32(0))
    var status = List[Int32](capacity=B)
    var first = 0
    while first < B:  # driver-loop: over the ranges of a batch (one unless it is huge)
        var count = min(most, B - first)
        var tapes = StepTapes(c, count, q[IV_ASK_POINT], q[IV_ASK_ROOM])
        tapes.lay(asked)
        q[IV_COUNT] = count
        q[IV_ASK_ROWS] = 0  # (the first round sends the range's ints up)
        var start = True
        while True:  # driver-loop: over the rounds
            _round(ctx, tapes, asked.where, q, spec)
            var prm = device_view[DType.float32](ctx, tapes.block.base(), tapes.block.count)
            ctx.enqueue_function[dae_turn_asked_kernel[IMPLICIT]](
                y0.unsafe_ptr(), yp0.unsafe_ptr(), prm.unsafe_ptr(), spec.unsafe_ptr(), ws.unsafe_ptr(), piv.unsafe_ptr(),
                given_y.unsafe_ptr(), given_yp.unsafe_ptr(), y_bar.unsafe_ptr(), yp_bar.unsafe_ptr(), args_bar.unsafe_ptr(),
                told.unsafe_ptr(), Int32(first), Int32(count), Int32(0 if call.yp0 == 0 else 1), Int32(1 if start else 0),
                grid_dim=(_grid(count), 1, 1), block_dim=(OPT_TPB, 1, 1))
            _told(ctx, told, count * DAE_ASKED_INTS, home)  # waits for the launch
            _ = prm^
            start = False
            var more = tapes.answered(Int(home.unsafe_ptr()), DAE_ASKED_INTS, 1, asked, replay)
            if not more:
                for t in range(count):  # driver-loop: over the states' status words
                    status.append(home[t * DAE_ASKED_INTS])
            _ = len(home)  # (read through its address)
            if not more:
                break
        _ = tapes^
        first += count
    _land(ctx, y_bar, 0, B * n, call.first, there)
    _land(ctx, yp_bar, 0, B * n, call.slope, there)
    _land(ctx, args_bar, 0, B * k, call.args_bar, there)
    ctx.synchronize()
    _ = spec^
    _ = y0^
    _ = yp0^
    _ = given_y^
    _ = given_yp^
    _ = ws^
    _ = piv^
    _ = y_bar^
    _ = yp_bar^
    _ = args_bar^
    _ = told^
    _ = sized^
    return status^


def dae_pull_asked_device[IMPLICIT: Bool, M: Int](p: List[Int], c: List[Float32], call: DaePull, B: Int, asked: AskedSteps,
                                                  replay: StepReplay) raises:
    """`dae_pull_device` for programs that call the library: each launch in rounds, one launch and then a replay for each state that
    asked. A round brings home DAE_BACK_INTS words a state."""
    var ctx = _opt_ctx()
    var n = p[IV_N]
    var k = p[IV_NARGS]
    var q = p.copy()
    q[IV_ASKS] = len(c)
    var sized = opt_words32(q)
    var words = dae_pull_words(M, PI(unsafe_from_address=Int(sized.unsafe_ptr())))
    var row = p[IV_STEPS] * (1 + n + dae_kept_words(M, n))
    var given = _up(ctx, call.given, B * n * p[IV_NT], call.given_there)
    var pair = device_view[DType.float32](ctx, call.pair, 2 * B * n)
    var y0 = _up(ctx, call.start.y0, B * n, call.start.y0_there)
    var yp0 = _guess(ctx, call.start, B * n)
    var y_bar = answer_words[DType.float32](ctx, call.y_bar, B * n, call.there)
    var yp_bar = answer_words[DType.float32](ctx, call.yp_bar, B * n, call.there)
    var args_bar = answer_words[DType.float32](ctx, call.args_bar, B * k, call.there)
    var whole = _up_i32(ctx, call.whole)
    var most = opt_range(words + dae_pull_ints(n), call.count)
    var ws = ctx.enqueue_create_buffer[DType.float32](most * words)
    var iw = ctx.enqueue_create_buffer[DType.int32](most * dae_pull_ints(n))
    var told = ctx.enqueue_create_buffer[DType.int32](most * DAE_BACK_INTS)
    var home = List[Int32](length=most * DAE_BACK_INTS, fill=Int32(0))  # (one list for the rounds: one was made a round)
    var spec = _up_i32(ctx, sized)
    var counts = List[DeviceBuffer[DType.int32]]()  # each chunk's, to the wait
    for which in range(len(call.chunks)):  # driver-loop: over the chunks
        counts.append(_up_i32(ctx, call.counts[which]))
    var at = 0
    while at < call.count:  # driver-loop: over the ranges whose workspace fits (one unless the matrices are large)
        var part = min(most, call.count - at)
        var tapes = StepTapes(c, part, q[IV_ASK_POINT], q[IV_ASK_ROOM])
        tapes.lay(asked)
        q[IV_COUNT] = part
        q[IV_ASK_ROWS] = 0  # (the first round sends the range's ints up)
        for back in range(len(call.chunks)):  # driver-loop: over the chunks, the last first
            var which = len(call.chunks) - 1 - back
            var rows = device_view[DType.float32](ctx, call.chunks[which] + 4 * at * row, part * row)
            var own = counts[which].create_sub_buffer[DType.int32](at, part)
            var start = True
            while True:  # driver-loop: over the rounds of a chunk
                _round(ctx, tapes, asked.where, q, spec)
                var prm = device_view[DType.float32](ctx, tapes.block.base(), tapes.block.count)
                ctx.enqueue_function[dae_rows_asked_kernel[IMPLICIT, M]](
                    prm.unsafe_ptr(), spec.unsafe_ptr(), ws.unsafe_ptr(), iw.unsafe_ptr(), rows.unsafe_ptr(), own.unsafe_ptr(),
                    given.unsafe_ptr(), told.unsafe_ptr(), Int32(call.first + at), Int32(part), Int32(1 if start and back == 0 else 0),
                    Int32(1 if start else 0), grid_dim=(_grid(part), 1, 1), block_dim=(OPT_TPB, 1, 1))
                _told(ctx, told, part * DAE_BACK_INTS, home)  # waits for the launch
                _ = prm^
                start = False
                var more = tapes.answered(Int(home.unsafe_ptr()), DAE_BACK_INTS, 1, asked, replay)
                _ = len(home)  # (read through its address)
                if not more:
                    break
            _ = rows^  # views: the caller holds the chunks, `counts` the counts
            _ = own^
        var ends = whole.create_sub_buffer[DType.int32](at, part)
        var start = True
        while True:  # driver-loop: over the rounds of the ends
            _round(ctx, tapes, asked.where, q, spec)
            var prm = device_view[DType.float32](ctx, tapes.block.base(), tapes.block.count)
            ctx.enqueue_function[dae_ends_asked_kernel[IMPLICIT, M]](
                prm.unsafe_ptr(), spec.unsafe_ptr(), ws.unsafe_ptr(), iw.unsafe_ptr(), pair.unsafe_ptr(), y0.unsafe_ptr(),
                yp0.unsafe_ptr(), given.unsafe_ptr(), ends.unsafe_ptr(), y_bar.unsafe_ptr(), yp_bar.unsafe_ptr(), args_bar.unsafe_ptr(),
                told.unsafe_ptr(), Int32(call.first + at), Int32(part), Int32(0 if call.start.yp0 == 0 else 1), Int32(1 if start else 0),
                grid_dim=(_grid(part), 1, 1), block_dim=(OPT_TPB, 1, 1))
            _told(ctx, told, part * DAE_BACK_INTS, home)
            _ = prm^
            start = False
            var more = tapes.answered(Int(home.unsafe_ptr()), DAE_BACK_INTS, 1, asked, replay)
            _ = len(home)
            if not more:
                break
        _ = ends^
        _ = tapes^
        at += part
    _land(ctx, y_bar, call.first * n, call.count * n, call.y_bar, call.there)
    _land(ctx, yp_bar, call.first * n, call.count * n, call.yp_bar, call.there)
    _land(ctx, args_bar, call.first * k, call.count * k, call.args_bar, call.there)
    ctx.synchronize()
    _ = spec^
    _ = given^
    _ = pair^
    _ = y0^
    _ = yp0^
    _ = y_bar^
    _ = yp_bar^
    _ = args_bar^
    _ = whole^
    _ = ws^
    _ = iw^
    _ = told^
    _ = counts^
    _ = sized^


def _land[W: DType, //](ctx: DeviceContext, words: DeviceBuffer[W], first: Int, count: Int, address: Int, there: Bool) raises:
    """An answer's words first .. first + count - 1: published where they stay on the device, else home."""
    if count < 1:
        return
    var at = address + stepper_bytes[W]() * first
    if there:
        publish_words(ctx, at, count, stepper_dtype[W]())
        return
    var part = words.create_sub_buffer[W](first, count)
    _down_words[W](ctx, part, count, at)
    _ = part^


def dae_pull_device[IMPLICIT: Bool, M: Int, W: DType](p: List[Int], c: List[Scalar[W]], call: DaePull, B: Int) raises:
    """The backward pass of a range of states: a launch a chunk, the last first, then the answers."""
    var ctx = _opt_ctx()
    var n = p[IV_N]
    var k = p[IV_NARGS]
    var plan = opt_words32(p)
    var words = dae_pull_words(M, PI(unsafe_from_address=Int(plan.unsafe_ptr())))
    var row = p[IV_STEPS] * (1 + n + dae_kept_words(M, n))
    var spec = _up_i32(ctx, plan)
    var prm = _up_bound[W](ctx, Int(c.unsafe_ptr()), p[IV_FLOATS], False, p, IV_LEN)
    var given = _up_words[W](ctx, call.given, B * n * p[IV_NT], call.given_there)
    var pair = device_view[W](ctx, call.pair, 2 * B * n)
    var y0 = _up_words[W](ctx, call.start.y0, B * n, call.start.y0_there)
    var yp0 = _guess[W](ctx, call.start, B * n)
    var y_bar = answer_words[W](ctx, call.y_bar, B * n, call.there)
    var yp_bar = answer_words[W](ctx, call.yp_bar, B * n, call.there)
    var args_bar = answer_words[W](ctx, call.args_bar, B * k, call.there)
    var whole = _up_i32(ctx, call.whole)
    var most = opt_range(words * (stepper_bytes[W]() // 4) + dae_pull_ints(n), call.count)  # (in 32-bit words)
    var ws = ctx.enqueue_create_buffer[W](most * words)
    var iw = ctx.enqueue_create_buffer[DType.int32](most * dae_pull_ints(n))
    var counts = List[DeviceBuffer[DType.int32]]()  # each chunk's, to the wait
    for which in range(len(call.chunks)):  # driver-loop: over the chunks
        counts.append(_up_i32(ctx, call.counts[which]))
    var at = 0
    while at < call.count:  # driver-loop: over the ranges whose workspace fits (one unless the matrices are large)
        var part = min(most, call.count - at)
        for back in range(len(call.chunks)):  # driver-loop: over the chunks, the last first
            var which = len(call.chunks) - 1 - back
            var rows = device_view[W](ctx, call.chunks[which] + stepper_bytes[W]() * at * row, part * row)
            var own = counts[which].create_sub_buffer[DType.int32](at, part)
            ctx.enqueue_function[dae_rows_kernel[IMPLICIT, M, W]](
                prm.unsafe_ptr(), spec.unsafe_ptr(), ws.unsafe_ptr(), iw.unsafe_ptr(), rows.unsafe_ptr(), own.unsafe_ptr(),
                given.unsafe_ptr(), Int32(call.first + at), Int32(part), Int32(1 if back == 0 else 0),
                grid_dim=(_grid(part), 1, 1), block_dim=(OPT_TPB, 1, 1))
            _ = rows^  # views: the caller holds the chunks, `counts` the counts, to the wait
            _ = own^
        var ends = whole.create_sub_buffer[DType.int32](at, part)
        ctx.enqueue_function[dae_ends_kernel[IMPLICIT, M, W]](
            prm.unsafe_ptr(), spec.unsafe_ptr(), ws.unsafe_ptr(), iw.unsafe_ptr(), pair.unsafe_ptr(), y0.unsafe_ptr(),
            yp0.unsafe_ptr(), given.unsafe_ptr(), ends.unsafe_ptr(), y_bar.unsafe_ptr(), yp_bar.unsafe_ptr(), args_bar.unsafe_ptr(),
            Int32(call.first + at), Int32(part), Int32(0 if call.start.yp0 == 0 else 1), grid_dim=(_grid(part), 1, 1), block_dim=(OPT_TPB, 1, 1))
        _ = ends^
        at += part
    _land(ctx, y_bar, call.first * n, call.count * n, call.y_bar, call.there)
    _land(ctx, yp_bar, call.first * n, call.count * n, call.yp_bar, call.there)
    _land(ctx, args_bar, call.first * k, call.count * k, call.args_bar, call.there)
    ctx.synchronize()
    _ = spec^
    _ = prm^
    _ = given^
    _ = pair^
    _ = y0^
    _ = yp0^
    _ = y_bar^
    _ = yp_bar^
    _ = args_bar^
    _ = whole^
    _ = ws^
    _ = iw^
    _ = counts^
    _ = plan^
    _ = len(c)
