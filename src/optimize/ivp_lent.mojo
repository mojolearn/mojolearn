# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DEVICE WORDS OF AN INTEGRATION (lane w922a, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (d) T2): what
integrate's entries (optimize/ivp_fn_entry.mojo, ode_solver_entry.mojo, dense_fn_run.mojo) keep on the device around the family
table's operation 6, and the launches that turn its rows into an answer's.

HELD FOR THE CALL (`IvpHeld`, every call of a GPU library): the states' workspace, their ints and their rows at t_eval. A call
whose record fills goes on from them, where the workspace came home and went up again at every full record. STAYING (a call
that was lent an array): the full records too, and the answers made of them.

  states_answer       (of `IvpHeld`) the states at t_eval, a row a time, as y: (n, m) a state, NaN where the state did not come
  ivp_turn_launch     rows [.., y, ..] of a record as the columns of y, (n, m), from column `at` on
  ivp_order_launch    a state a row, in the order `order` gives the columns
  ivp_gather_launch   odeint's y, (times, n): each time the held row `row` names, y0 itself at the first
  ivp_times_launch    float64 times as the solver keeps them, float32 since t0 along the integration

Every launch writes one word a thread and is only queued. The callers hold what it reads to their wait. CARE: once per call or
per full record, never per step. No state. A CPU library compiles none of the launches."""
from std.memory import bitcast
from max.gpu.host import DeviceBuffer, DeviceContext
from checks.numerics import _nd_nan
from core.cast_in import f64_to_f32_bits
from core.d64_words import dsub, dw
from core.device_lent import LentAnswers, device_view, publish_words
from core.hostptr import f32_ptr
from core.member_abi import MEMBER_F32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.result_array import ResultArray
from optimize.device import OPT_TPB, _download, _gid, _grid, _opt_ctx
from optimize.linalg_body import PF, PI
from optimize.row_answers import opt_rows_launch
from optimize.simplex_body import PW
from optimize.words import IN_TIMES


def ivp_states_kernel(src: PF, iw: PI, dst: PF, n: Int64, nt: Int64, m: Int64, wide: Int64, own: Int64, words: Int64):
    """Thread t: component i at time k of state b, t = (b n + i) m + k: row b nt + k of `src`, `wide` words a row, where the
    state reached the time (its ints, `own` a state), else NaN."""
    var t = _gid()
    if t >= Int(words):
        return
    var b = t // (Int(n) * Int(m))
    var left = t - b * Int(n) * Int(m)
    var i = left // Int(m)
    var k = left - i * Int(m)
    dst[unsafe_offset=t] = src[unsafe_offset=(b * Int(nt) + k) * Int(wide) + i] if k < Int(iw[unsafe_offset=b * Int(own) + IN_TIMES]) else _nd_nan()


def ivp_turn_kernel(src: PF, dst: PF, first: Int64, stride: Int64, n: Int64, at: Int64, m: Int64, words: Int64):
    """Thread t = k n + i: component i of row k (from word `first` of its `stride`) at [i, at + k] of an (n, m) answer."""
    var t = _gid()
    if t >= Int(words):
        return
    var k = t // Int(n)
    var i = t - k * Int(n)
    dst[unsafe_offset=i * Int(m) + Int(at) + k] = src[unsafe_offset=Int(first) + k * Int(stride) + i]


def ivp_order_kernel(src: PF, order: PI, dst: PF, n: Int64, m: Int64, words: Int64):
    """Thread t = k n + i: component i of row k at [i, order[k]] of an (n, m) answer."""
    var t = _gid()
    if t >= Int(words):
        return
    var k = t // Int(n)
    dst[unsafe_offset=(t - k * Int(n)) * Int(m) + Int(order[unsafe_offset=k])] = src[unsafe_offset=t]


def ivp_gather_kernel(src: PF, row: PI, y0: PF, dst: PF, n: Int64, wide: Int64, reached: Int64, words: Int64):
    """Thread t = k n + i: component i at time k, in row row[k] (of `wide` words) of `src`; y0 itself in row 0, NaN in the rows
    from `reached` on."""
    var t = _gid()
    if t >= Int(words):
        return
    var k = t // Int(n)
    var i = t - k * Int(n)
    var at = Int(row[unsafe_offset=k])
    if at == 0:
        dst[unsafe_offset=t] = y0[unsafe_offset=i]
    else:
        dst[unsafe_offset=t] = src[unsafe_offset=at * Int(wide) + i] if at < Int(reached) else _nd_nan()


def ivp_times_kernel(src: PW, dst: PF, start: UInt64, down: Int32, words: Int64):
    """Thread t: time t less `start` (`down` not 0: `start` less it), subtracted in float64 and then rounded, as the host
    does (optimize/dense_fn_run.mojo)."""
    var t = _gid()
    if t >= Int(words):
        return
    dst[unsafe_offset=t] = bitcast[DType.float32](f64_to_f32_bits(dsub(start, src[unsafe_offset=t]) if down != 0 else dsub(src[unsafe_offset=t], start)))


def ivp_times_launch(ctx: DeviceContext, address: Int, mut dst: DeviceBuffer[DType.float32], start: Float64, down: Bool,
                     count: Int) raises:
    """`ivp_times_kernel` over the `count` float64 times lent at device `address`."""
    var source = device_view[DType.uint64](ctx, address, count)
    ctx.enqueue_function[ivp_times_kernel](source.unsafe_ptr(), dst.unsafe_ptr(), dw(start), Int32(1 if down else 0),
                                           Int64(count), grid_dim=(_grid(count), 1, 1), block_dim=(OPT_TPB, 1, 1))
    _ = source^  # a view: the lender's words outlive the call


def ivp_order_launch(ctx: DeviceContext, mut src: DeviceBuffer[DType.float32], mut order: DeviceBuffer[DType.int32],
                     mut dst: DeviceBuffer[DType.float32], n: Int, m: Int) raises:
    ctx.enqueue_function[ivp_order_kernel](
        src.unsafe_ptr(), order.unsafe_ptr(), dst.unsafe_ptr(), Int64(n), Int64(m), Int64(n * m),
        grid_dim=(_grid(n * m), 1, 1), block_dim=(OPT_TPB, 1, 1))


def ivp_gather_launch(ctx: DeviceContext, mut src: DeviceBuffer[DType.float32], mut row: DeviceBuffer[DType.int32],
                      mut y0: DeviceBuffer[DType.float32], mut dst: DeviceBuffer[DType.float32], n: Int, wide: Int,
                      reached: Int, times: Int) raises:
    ctx.enqueue_function[ivp_gather_kernel](
        src.unsafe_ptr(), row.unsafe_ptr(), y0.unsafe_ptr(), dst.unsafe_ptr(), Int64(n), Int64(wide), Int64(reached),
        Int64(times * n), grid_dim=(_grid(times * n), 1, 1), block_dim=(OPT_TPB, 1, 1))


def ivp_turn_launch(ctx: DeviceContext, mut src: DeviceBuffer[DType.float32], mut dst: DeviceBuffer[DType.float32],
                    first: Int, stride: Int, n: Int, at: Int, m: Int, rows: Int) raises:
    if rows < 1:
        return
    ctx.enqueue_function[ivp_turn_kernel](
        src.unsafe_ptr(), dst.unsafe_ptr(), Int64(first), Int64(stride), Int64(n), Int64(at), Int64(m), Int64(rows * n),
        grid_dim=(_grid(rows * n), 1, 1), block_dim=(OPT_TPB, 1, 1))


struct IvpHeld(Movable):
    """The device words of one call (module note), by their addresses; `made` owns them. `stays`: the call was lent an
    array. `reached`: of odeint's, the times of the held rows that the integration came to."""

    var stays: Bool
    var reached: Int
    var made: LentAnswers
    var ws: Int
    var iw: Int
    var states: Int
    #: of a call whose records stay: each one's address and its step rows
    var records: List[Int]
    var steps: List[Int]

    def __init__(out self, stays: Bool):
        self.stays = stays
        self.reached = 0
        self.made = LentAnswers(stays)
        self.ws = 0
        self.iw = 0
        self.states = 0
        self.records = List[Int]()
        self.steps = List[Int]()

    def open(mut self, words: Int, ints: Int, states: Int) raises:
        """The words the integrations write before they read them: no fill."""
        self.ws = self.made.room(words)
        self.iw = self.made.room(ints)  # (int32 words in a buffer of 32-bit ones)
        self.states = self.made.room(states)

    def record(mut self, words: Int) raises -> Int:
        """The words of one more record that stays; its address."""
        var address = self.made.room(words)
        self.records.append(address)
        return address

    def home(self, count: Int, address: Int) raises:
        """The first `count` words of the states at t_eval into host memory at `address`: a call that was lent nothing."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error("RuntimeError: mojolearn core: device words in the CPU library")
        else:
            var ctx = _opt_ctx()
            var there = device_view[DType.float32](ctx, self.states, count)
            _download(ctx, there, count, address)
            _ = there^

    def rows_home(self, address: Int, first: Int, width: Int, stride: Int, count: Int) raises -> List[Float32]:
        """Words first .. first + width - 1 of each of `count` rows at device `address`, one row behind another; waits."""
        var words = width * count
        var got = List[Float32](length=max(words, 1), fill=Float32(0))
        if words < 1:
            return got^
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error("RuntimeError: mojolearn core: device words in the CPU library")
        else:
            var ctx = _opt_ctx()
            var source = device_view[DType.float32](ctx, address, first + stride * (count - 1) + width)
            var packed = ctx.enqueue_create_buffer[DType.float32](words)
            opt_rows_launch[DType.float32](ctx, source, packed, first, width, stride, count)
            ctx.enqueue_copy(dst_ptr=got.unsafe_ptr(), src_buf=packed)
            ctx.synchronize()
            _ = packed^
            _ = source^
        return got^

    def states_answer(self, dst_at: Int, count: Int, n: Int, nt: Int, m: Int, wide: Int, own: Int) raises:
        """`ivp_states_kernel` over `count` states into the answer's words at `dst_at`, queued: the next range of a batch
        writes the held words after it."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error("RuntimeError: mojolearn core: device words in the CPU library")
        else:
            var ctx = _opt_ctx()
            var words = count * n * m
            var src = device_view[DType.float32](ctx, self.states, count * nt * wide)
            var iw = device_view[DType.int32](ctx, self.iw, count * own)
            var dst = device_view[DType.float32](ctx, dst_at, words)
            ctx.enqueue_function[ivp_states_kernel](
                src.unsafe_ptr(), iw.unsafe_ptr(), dst.unsafe_ptr(), Int64(n), Int64(nt), Int64(m), Int64(wide), Int64(own),
                Int64(words), grid_dim=(_grid(words), 1, 1), block_dim=(OPT_TPB, 1, 1))
            _ = src^  # views: `made` holds the words to the wait
            _ = iw^
            _ = dst^

    def states_home(self, dst: Int, count: Int, n: Int, nt: Int, m: Int, wide: Int, own: Int) raises:
        """`ivp_states_kernel` over `count` states, then their count n m words, already scipy's (n, m) a state, into host
        memory at `dst`: a call that was lent nothing (lane w996: the rows at t_eval came home as the integration wrote
        them, a row a time, and the CPU turned them, `_state_field`; now one launch turns them beside the one
        transfer). Waits: the next range of a batch writes the held words after it."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error("RuntimeError: mojolearn core: device words in the CPU library")
        else:
            var words = count * n * m
            if words < 1:
                return
            var ctx = _opt_ctx()
            var src = device_view[DType.float32](ctx, self.states, count * nt * wide)
            var iw = device_view[DType.int32](ctx, self.iw, count * own)
            var turned = ctx.enqueue_create_buffer[DType.float32](words)
            ctx.enqueue_function[ivp_states_kernel](
                src.unsafe_ptr(), iw.unsafe_ptr(), turned.unsafe_ptr(), Int64(n), Int64(nt), Int64(m), Int64(wide), Int64(own),
                Int64(words), grid_dim=(_grid(words), 1, 1), block_dim=(OPT_TPB, 1, 1))
            _download(ctx, turned, words, dst)
            _ = src^  # views: `made` holds the words; `turned` is named past the download's wait
            _ = iw^
            _ = turned^

    def step_states_home(mut self, dst: Int, y0: Int, y0_there: Bool, n: Int, m: Int, stride: Int) raises:
        """`step_states` for a call that was lent nothing (lane w996): y, (n, m), of one state at the solver's own steps
        is turned on the device from y0 and the records' rows [time, y, ..], and its n m words come home once, into
        host memory at `dst` (the records came home a row a step, and the CPU turned them: `_state_field`). Waits."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error("RuntimeError: mojolearn core: device words in the CPU library")
        else:
            var ctx = _opt_ctx()
            var turned = ctx.enqueue_create_buffer[DType.float32](max(n * m, 1))
            var start = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
            if y0_there:
                var given = device_view[DType.float32](ctx, y0, n)
                ctx.enqueue_copy(dst_buf=start, src_buf=given)
                _ = given^
            else:
                ctx.enqueue_copy(dst_buf=start, src_ptr=f32_ptr(y0))
            ivp_turn_launch(ctx, start, turned, 0, n, n, 0, m, 1)
            var at = 1
            for k in range(len(self.records)):  # driver-loop: over the full records
                var rows = self.steps[k]
                var source = device_view[DType.float32](ctx, self.records[k], max(rows, 1) * stride)
                ivp_turn_launch(ctx, source, turned, 1, stride, n, at, m, rows)
                at += rows
                _ = source^
            _download(ctx, turned, n * m, dst)
            _ = start^  # named past the download's wait
            _ = turned^

    def interpolants_home(self, n: Int, kept: Int, steps: Int) raises -> List[Float32]:
        """`interpolants` for a call that was lent nothing (lane w996): the records' rows behind [time, y], (steps,
        kept), cut on the device and brought home a record at a time."""
        var got = List[Float32](capacity=max(steps * kept, 1))
        var stride = 1 + n + kept
        for k in range(len(self.records)):  # driver-loop: over the full records
            var rows = self.steps[k]
            if rows < 1:
                continue
            var part = self.rows_home(self.records[k], 1 + n, kept, stride, rows)
            got.extend(Span(part)[0 : rows * kept])
        return got^

    def step_states(mut self, fields: List[ResultArray], shape: List[Int], y0: Int, y0_there: Bool, n: Int, m: Int,
                    stride: Int) raises:
        """The field y, (n, m), of one state at the solver's own steps: y0, then the records' rows [time, y, ..]; queued.
        `y0`: the caller's n words, which outlive `give`."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error("RuntimeError: mojolearn core: device words in the CPU library")
        else:
            var ctx = _opt_ctx()
            var address = self.made.make(String("y"), MEMBER_F32, shape, 4 * n * m, len(fields))
            var dst = device_view[DType.float32](ctx, address, n * m)
            var first = self.made.room(n)
            var start = device_view[DType.float32](ctx, first, n)
            if y0_there:
                var given = device_view[DType.float32](ctx, y0, n)
                ctx.enqueue_copy(dst_buf=start, src_buf=given)
                _ = given^
            else:
                ctx.enqueue_copy(dst_buf=start, src_ptr=f32_ptr(y0))
            ivp_turn_launch(ctx, start, dst, 0, n, n, 0, m, 1)
            var at = 1
            for k in range(len(self.records)):  # driver-loop: over the full records
                var rows = self.steps[k]
                var source = device_view[DType.float32](ctx, self.records[k], max(rows, 1) * stride)
                ivp_turn_launch(ctx, source, dst, 1, stride, n, at, m, rows)
                at += rows
                _ = source^
            publish_words(ctx, address, n * m, MEMBER_F32)
            _ = start^  # views, as above
            _ = dst^

    def interpolants(mut self, fields: List[ResultArray], n: Int, kept: Int, steps: Int) raises:
        """The field "interpolants", (steps, kept): the records' rows behind [time, y]; queued."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error("RuntimeError: mojolearn core: device words in the CPU library")
        else:
            var ctx = _opt_ctx()
            var address = self.made.make(String("interpolants"), MEMBER_F32, [steps, kept], 4 * steps * kept, len(fields))
            var stride = 1 + n + kept
            var at = 0
            for k in range(len(self.records)):  # driver-loop: over the full records
                var rows = self.steps[k]
                if rows < 1:
                    continue
                var source = device_view[DType.float32](ctx, self.records[k], rows * stride)
                var dst = device_view[DType.float32](ctx, address + 4 * at * kept, rows * kept)
                opt_rows_launch[DType.float32](ctx, source, dst, 1 + n, kept, stride, rows)
                at += rows
                _ = source^
                _ = dst^
            publish_words(ctx, address, steps * kept, MEMBER_F32)

    def give(mut self, mut fields: List[ResultArray]) raises:
        """The queue's one wait, then the answers handed over and the call's words freed. A call lent nothing made no
        answer, and every launch of it was waited for: its words are freed."""
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if self.stays:
                _opt_ctx().synchronize()
        self.made.give_into(fields)
