# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SEGMENTS OF A MULTIPLE-SHOOTING FIT, INTEGRATED SIDE BY SIDE (integrate.multiple_shooting): `ShootingModel`, what a least-squares solve
asks of them (optimize/lsq_asked.mojo): the model's words at a point, and their Jacobian. The cells are optimize/shooting_cells.mojo's.

ONE EVALUATION is one call of the family table's operation 6 (optimize/ivp_body.mojo), a state a segment: every segment at once, each from
its own start, over its own times, with the point's numbers q in a float block of its own (words.mojo IV_STRIDE). What is integrated is the
equation of a solution and its derivatives (optimize/sensitivity_program.mojo), so the Jacobian comes with the values: a point that was
evaluated is not integrated again for its model, and a trial that is accepted is the next model.

THE WORDS, where the library computes, made once a fit: the blocks, laid once from the call's own block and the segments' clocks; the
starts, the states at the data's times, the workspace, the ints; the point they belong to. In a GPU library they are device memory and what
comes home of an evaluation is the integrations' status ints, which operation 6's launch loop reads, and one flag: whether the point is the
last one. A state the integration did not reach is NaN, and the solve takes such a trial as not finite.

THE DATA'S SIDE, of the solve: the data and its weights with the gaps' behind them, and the multipliers of the gaps (`shift`).

CARE: an evaluation is one launch for the starts, operation 6's launches, and one launch for the words asked. No launch a segment, no
allocation. State: none outside the fit. UNSAFE MEMORY OPERATIONS: the addresses of this value's own buffers and lists as operation 6's
request takes them; each is a field, alive for the fit."""
from max.gpu.host import DeviceBuffer, DeviceContext
from checks.numerics import _nd_nan
from core.device_lent import device_view
from core.device_zero import enqueue_fill
from core.host_column import host_items
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call
from optimize.device import OPT_TPB, _gid, _grid, _opt_ctx, _up, _up_i32
from optimize.linalg_body import PF, PI
from optimize.lsq_cells import lsq_at, lsq_ints_at
from optimize.shooting_cells import (
    SH_K, SH_M, SH_N, SH_P, SH_STRIDE, SH_TIMES, SH_WIDE, SH_X, sh, shoot_block_cell, shoot_gap_cell, shoot_hessian_cell,
    shoot_plain_cell, shoot_shift_cell, shoot_slope_cell, shoot_start_cell, shoot_value_cell,
)
from optimize.words import IV_COUNT, IV_FLOATS, IV_RESUME, IV_STRIDE, IV_TIMES, OPT_OP_IVP, OW_LENT, OW_STATE_INTS, opt_range
from usermodel.replay import Lent

# ---- the device's float buffers
comptime _B_BLOCKS = 0
comptime _B_Y0 = 1
comptime _B_STARTS = 2
comptime _B_STATES = 3
comptime _B_WS = 4
comptime _B_IW = 5      # (int32 words in a buffer of 32-bit ones)
comptime _B_POINT = 6
comptime _B_Y = 7
comptime _B_W = 8
comptime _B_L = 9
comptime _B_V = 10
comptime _B_WARM = 11   # the unknowns the next problem starts at


# ---------------------------------------------------------------- the kernels


def shoot_block_kernel(h: PI, base: PF, clocks: PF, blocks: PF, times_at: Int64, words: Int64):
    var t = _gid()
    if t < Int(words):
        shoot_block_cell(h, base, clocks, blocks, Int(times_at), t)


def shoot_start_kernel(h: PI, x: PF, y0: PF, starts: PF, blocks: PF, words: Int64):
    var t = _gid()
    if t < Int(words):
        shoot_start_cell(h, x, y0, starts, blocks, t)


def shoot_same_kernel(x: PF, last: PF, flag: PI, words: Int64):
    """Thread t: 1 stored where word t of the point is not the last one's (only 1 is ever stored)."""
    var t = _gid()
    if t < Int(words) and not (x[unsafe_offset=t] == last[unsafe_offset=t]):
        flag[unsafe_offset=0] = Int32(1)


def shoot_value_kernel(h: PI, x: PF, states: PF, dst: PF, words: Int64):
    var e = _gid()
    if e < Int(words):
        dst[unsafe_offset=e] = shoot_value_cell(h, x, states, e)


def shoot_slope_kernel(h: PI, states: PF, rows: PF, wide: Int64, words: Int64):
    """Thread t = e X + a: the derivative of word e in unknown a, `wide` words from one row to the next."""
    var t = _gid()
    if t < Int(words):
        var size = sh(h, SH_X)
        var e = t // size
        var a = t - e * size
        rows[unsafe_offset=e * Int(wide) + a] = shoot_slope_cell(h, states, e, a)


def shoot_hessian_kernel(h: PI, states: PF, rows: PF, w: PF, multipliers: PF, dst: PF, constrained: Int32, words: Int64):
    var t = _gid()
    if t < Int(words):
        dst[unsafe_offset=t] = shoot_hessian_cell(h, states, rows, w, multipliers, constrained != Int32(0), t)


def shoot_gap_kernel(h: PI, values: PF, x: PF, dst: PF):
    if _gid() == 0:
        shoot_gap_cell(h, values, x, dst)


def shoot_shift_kernel(values: PF, multipliers: PF, y: PF, w: PF, data: Int64, mu: Float32, over: Float32, root: Float32, words: Int64):
    var e = _gid()
    if e < Int(words):
        shoot_shift_cell(values, multipliers, y, w, Int(data), mu, over, root, e)


def shoot_plain_kernel(y: PF, w: PF, data: Int64, words: Int64):
    var e = _gid()
    if e < Int(words):
        shoot_plain_cell(y, w, Int(data), e)


@always_inline
def _raw(mut buffer: DeviceBuffer[DType.float32]) -> PF:
    return buffer.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def _raw_ints(mut buffer: DeviceBuffer[DType.int32]) -> PI:
    return buffer.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


# ---------------------------------------------------------------- the model


struct ShootingModel(Movable):
    """One fit's segments (module note). `first`, in a CPU library, and `held`, in a GPU one: the same words in the same order."""

    var table: NativeDescriptorCall
    var h: List[Int32]
    var p: List[Int]         # operation 6's ints, but for what a range of the segments changes
    var ints: Int            # the ints and the workspace words of one segment
    var words: Int
    var most: Int            # the segments of one call of the operation
    var data: Int            # the data's words, and the gaps' behind them
    var gaps: Int
    var known: Bool          # the states are those of the point kept
    var made: Int            # the integrations of all the segments so far
    var status: List[Int32]  # the host's copy of the segments' ints, which the operation's launch loop reads
    var first: List[List[Float32]]
    var held: List[DeviceBuffer[DType.float32]]
    var held_h: List[DeviceBuffer[DType.int32]]

    def __init__(out self, table: NativeDescriptorCall, var h: List[Int32], p: List[Int], c: List[Float32], words: Int, ints: Int,
                 clocks: List[Float32], y0: List[Float32], y: List[Float32], w: List[Float32]) raises:
        """`h`: the description (shooting_cells.mojo SH_*); `p`, `c`, `words`, `ints`: the integration of one segment as solve_ivp admits it
        (optimize/stepper_answer.mojo `IvpPlan`, which this file does not import: the least-squares solves of another unit compile it too);
        `clocks`: a row a segment, t0, the span and the SH_TIMES times to answer; `y0`: the first state; `y`, `w`: the data and its
        factors, then the gaps' (empty: a model whose states alone are asked). One wait in a GPU library."""
        var n = Int(h[SH_N])
        var count = Int(h[SH_K])
        var wide = Int(h[SH_WIDE])
        var size = Int(h[SH_X])
        self.table = table
        self.p = p.copy()
        self.words = words
        self.ints = ints
        self.data = n * Int(h[SH_M])
        self.gaps = (count - 1) * n
        self.known = False
        self.made = 0
        self.first = List[List[Float32]]()
        self.held = List[DeviceBuffer[DType.float32]]()
        self.held_h = List[DeviceBuffer[DType.int32]]()
        var stride = Int(h[SH_STRIDE])
        var times = Int(h[SH_TIMES])
        var times_at = p[IV_TIMES]
        self.most = opt_range(words + ints + times * wide, count)
        self.status = List[Int32](length=self.most * ints, fill=Int32(0))
        self.p[IV_STRIDE] = stride
        self.h = h^
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var blocks = List[Float32](length=count * stride, fill=Float32(0))
            var h_at = Int(self.h.unsafe_ptr())
            var base_at = Int(c.unsafe_ptr())
            var clocks_at = Int(clocks.unsafe_ptr())
            var blocks_at = Int(blocks.unsafe_ptr())

            def lay(t: Int) {imm h_at, imm base_at, imm clocks_at, imm blocks_at, imm times_at}:
                shoot_block_cell(lsq_ints_at(h_at), lsq_at(base_at), lsq_at(clocks_at), lsq_at(blocks_at), times_at, t)

            host_items(lay, count * stride, count * stride)
            self.first.append(blocks^)
            self.first.append(y0.copy())
            self.first.append(List[Float32](length=count * wide, fill=Float32(0)))
            self.first.append(List[Float32](length=count * times * wide, fill=_nd_nan()))
            self.first.append(List[Float32](length=self.most * words, fill=Float32(0)))
            self.first.append(List[Float32]())
            self.first.append(List[Float32](length=size, fill=Float32(0)))
            self.first.append(y.copy())
            self.first.append(w.copy())
            self.first.append(List[Float32](length=max(self.gaps, 1), fill=Float32(0)))
            self.first.append(List[Float32](length=self.data + self.gaps, fill=Float32(0)))
            self.first.append(List[Float32](length=size, fill=Float32(0)))
        else:
            var ctx = _opt_ctx()
            var dh = _up_i32(ctx, self.h)
            var base = _up(ctx, Int(c.unsafe_ptr()), len(c))
            var rows = _up(ctx, Int(clocks.unsafe_ptr()), len(clocks))
            var blocks = ctx.enqueue_create_buffer[DType.float32](count * stride)
            ctx.enqueue_function[shoot_block_kernel](
                _raw_ints(dh), _raw(base), _raw(rows), _raw(blocks), Int64(times_at), Int64(count * stride),
                grid_dim=(_grid(count * stride), 1, 1), block_dim=(OPT_TPB, 1, 1))
            self.held.append(blocks^)
            self.held.append(_up(ctx, Int(y0.unsafe_ptr()), len(y0)))
            self.held.append(ctx.enqueue_create_buffer[DType.float32](count * wide))
            self.held.append(ctx.enqueue_create_buffer[DType.float32](count * times * wide))
            self.held.append(ctx.enqueue_create_buffer[DType.float32](self.most * words))
            self.held.append(ctx.enqueue_create_buffer[DType.float32](self.most * ints))
            self.held.append(ctx.enqueue_create_buffer[DType.float32](size))
            self.held.append(_up(ctx, Int(y.unsafe_ptr()), len(y)))
            self.held.append(_up(ctx, Int(w.unsafe_ptr()), len(w)))
            var multipliers = ctx.enqueue_create_buffer[DType.float32](max(self.gaps, 1))
            enqueue_fill(ctx, multipliers, Float32(0))
            self.held.append(multipliers^)
            self.held.append(ctx.enqueue_create_buffer[DType.float32](self.data + self.gaps))
            self.held.append(ctx.enqueue_create_buffer[DType.float32](size))
            self.held_h.append(dh^)
            # (operation 6's lent words: the starts, the blocks, the states and the workspace are this value's own, and so are the ints)
            var ints_there = self.held[_B_IW].copy()
            for _ in range(7):  # small-loop(words.mojo OPT_LENT_WORDS)
                self.p.append(0)
            self.p[len(self.p) - 7 + OW_LENT] = 1 << 0 | 1 << 1 | 1 << 2 | 1 << 4
            self.p[len(self.p) - 7 + OW_STATE_INTS] = Int(ints_there.unsafe_ptr())
            ctx.synchronize()
            _ = ints_there^
            _ = base^  # read by the launch the wait ended
            _ = rows^
            _ = len(y)  # read by the uploads the wait ended
            _ = len(w)
        _ = len(c)  # read through their addresses above
        _ = len(clocks)
        _ = len(y0)

    # ---- an evaluation

    def _at(mut self, which: Int) raises -> Int:
        """The address of words `which` on this library's column."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return Int(self.first[which].unsafe_ptr())
        else:
            var words = self.held[which].copy()
            var address = Int(words.unsafe_ptr())
            _ = words^  # (this value holds the buffer)
            return address

    def _is_last(mut self, x_at: Int) raises -> Bool:
        """Whether the states are those of the unknowns at x_at; they are kept as the last point otherwise."""
        var size = Int(self.h[SH_X])
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var x = lsq_at(x_at)
            var same = self.known
            for a in range(size):  # small-loop(the unknowns, beside an integration)
                if not (self.first[_B_POINT][a] == x[unsafe_offset=a]):
                    same = False
                self.first[_B_POINT][a] = x[unsafe_offset=a]
            return same
        else:
            var ctx = _opt_ctx()
            var x = device_view[DType.float32](ctx, x_at, size)
            var last = self.held[_B_POINT].copy()
            var moved: List[Int32] = [Int32(1)]
            if self.known:
                var flag = ctx.enqueue_create_buffer[DType.int32](1)
                ctx.enqueue_memset(flag, Int32(0))
                ctx.enqueue_function[shoot_same_kernel](_raw(x), _raw(last), _raw_ints(flag), Int64(size), grid_dim=(_grid(size), 1, 1),
                                                        block_dim=(OPT_TPB, 1, 1))
                ctx.enqueue_copy(dst_ptr=moved.unsafe_ptr(), src_buf=flag)
                ctx.synchronize()
                _ = flag^
            if moved[0] != Int32(0):
                ctx.enqueue_copy(dst_buf=last, src_buf=x)
            _ = x^  # a view: the solve's strip outlives the next wait
            _ = last^
            return moved[0] == Int32(0)

    def evaluate(mut self, x_at: Int) raises:
        """The segments' states at the unknowns at x_at (module note ONE EVALUATION); nothing where they are there already."""
        if self._is_last(x_at):
            return
        self.known = False
        self.made += 1
        var count = Int(self.h[SH_K])
        var wide = Int(self.h[SH_WIDE])
        var times = Int(self.h[SH_TIMES])
        var stride = Int(self.h[SH_STRIDE])
        var words = count * (wide + Int(self.h[SH_P]))
        var starts = self._at(_B_STARTS)
        var blocks = self._at(_B_BLOCKS)
        var states = self._at(_B_STATES)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var h_at = Int(self.h.unsafe_ptr())
            var y0_at = self._at(_B_Y0)

            def start(t: Int) {imm h_at, imm x_at, imm y0_at, imm starts, imm blocks}:
                shoot_start_cell(lsq_ints_at(h_at), lsq_at(x_at), lsq_at(y0_at), lsq_at(starts), lsq_at(blocks), t)

            host_items(start, words, words)
            var gone = _nd_nan()

            def clear(t: Int) {imm states, imm gone}:
                lsq_at(states)[unsafe_offset=t] = gone

            host_items(clear, count * times * wide, count * times * wide)
        else:
            var ctx = _opt_ctx()
            var x = device_view[DType.float32](ctx, x_at, Int(self.h[SH_X]))
            var dh = self.held_h[0].copy()
            var y0 = self.held[_B_Y0].copy()
            var to = self.held[_B_STARTS].copy()
            var into = self.held[_B_BLOCKS].copy()
            var clear = self.held[_B_STATES].copy()
            ctx.enqueue_function[shoot_start_kernel](_raw_ints(dh), _raw(x), _raw(y0), _raw(to), _raw(into), Int64(words),
                                                     grid_dim=(_grid(words), 1, 1), block_dim=(OPT_TPB, 1, 1))
            enqueue_fill(ctx, clear, _nd_nan())
            _ = x^  # (a view, and this value's own buffers)
            _ = dh^
            _ = y0^
            _ = to^
            _ = into^
            _ = clear^
        var ws = self._at(_B_WS)
        var status = Int(self.status.unsafe_ptr())
        var at = 0
        while at < count:  # driver-loop: over the ranges of the segments (one unless they are very many)
            var some = min(self.most, count - at)
            self.p[IV_COUNT] = some
            self.p[IV_RESUME] = 0
            self.p[IV_FLOATS] = some * stride
            # (no record is kept: its address is a stand-in)
            var addresses: List[Int] = [starts + 4 * at * wide, blocks + 4 * at * stride, states + 4 * at * times * wide, starts, ws, status]
            _ = native_descriptor_call(self.table, OPT_OP_IVP, addresses, self.p, List[Float64]())
            at += some
        _ = len(self.status)  # written through its address above
        self.known = True

    def value(mut self, point: Lent, value: Lent) raises:
        """The model's words and the gaps at the unknowns at `point`, at `value`. Queued behind the integration."""
        var x_at = point.base + 4 * point.at
        self.evaluate(x_at)
        self._values(x_at, value.base + 4 * value.at)

    def _values(mut self, x_at: Int, to: Int) raises:
        var words = self.data + self.gaps
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var h_at = Int(self.h.unsafe_ptr())
            var states = self._at(_B_STATES)

            def one(e: Int) {imm h_at, imm x_at, imm states, imm to}:
                lsq_at(to)[unsafe_offset=e] = shoot_value_cell(lsq_ints_at(h_at), lsq_at(x_at), lsq_at(states), e)

            host_items(one, words, words)
        else:
            var ctx = _opt_ctx()
            var x = device_view[DType.float32](ctx, x_at, Int(self.h[SH_X]))
            var dst = device_view[DType.float32](ctx, to, words)
            var dh = self.held_h[0].copy()
            var states = self.held[_B_STATES].copy()
            ctx.enqueue_function[shoot_value_kernel](_raw_ints(dh), _raw(x), _raw(states), _raw(dst), Int64(words),
                                                     grid_dim=(_grid(words), 1, 1), block_dim=(OPT_TPB, 1, 1))
            _ = x^  # views, and this value's own buffers
            _ = dst^
            _ = dh^
            _ = states^

    def jacobian(mut self, point: Lent, value: Lent, rows: Lent, wide: Int) raises:
        """`value`, and the Jacobian by rows at `rows`, `wide` words from one to the next. Queued behind the integration, if one is made."""
        self.value(point, value)
        var size = Int(self.h[SH_X])
        var words = (self.data + self.gaps) * size
        var to = rows.base + 4 * rows.at
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var h_at = Int(self.h.unsafe_ptr())
            var states = self._at(_B_STATES)

            def one(t: Int) {imm h_at, imm states, imm to, imm wide, imm size}:
                var e = t // size
                lsq_at(to)[unsafe_offset=e * wide + t - e * size] = shoot_slope_cell(lsq_ints_at(h_at), lsq_at(states), e, t - e * size)

            host_items(one, words, words)
        else:
            var ctx = _opt_ctx()
            var dst = device_view[DType.float32](ctx, to, (self.data + self.gaps) * wide)
            var dh = self.held_h[0].copy()
            var states = self.held[_B_STATES].copy()
            ctx.enqueue_function[shoot_slope_kernel](_raw_ints(dh), _raw(states), _raw(dst), Int64(wide), Int64(words),
                                                     grid_dim=(_grid(words), 1, 1), block_dim=(OPT_TPB, 1, 1))
            _ = dst^  # a view, and this value's own buffers
            _ = dh^
            _ = states^

    # ---- the data's side

    def side(mut self, which_w: Bool) raises -> Int:
        """In a GPU library: the address of the data with the gaps' shifts behind it, or of their factors."""
        return self._at(_B_W if which_w else _B_Y)

    def side_host(self, which_w: Bool) -> List[Float32]:
        """In a CPU library: the same words, for the solve to own."""
        return self.first[_B_W if which_w else _B_Y].copy()

    def gap(mut self, x_at: Int, mut size: Float32) raises -> Float32:
        """The largest gap at the unknowns at x_at, and the size it is small against. Two words read home."""
        self.evaluate(x_at)
        var values = self._at(_B_V)
        self._values(x_at, values)
        var told = List[Float32](length=2, fill=Float32(0))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            shoot_gap_cell(lsq_ints_at(Int(self.h.unsafe_ptr())), lsq_at(values), lsq_at(x_at), lsq_at(Int(told.unsafe_ptr())))
        else:
            var ctx = _opt_ctx()
            var x = device_view[DType.float32](ctx, x_at, Int(self.h[SH_X]))
            var dh = self.held_h[0].copy()
            var v = self.held[_B_V].copy()
            var two = ctx.enqueue_create_buffer[DType.float32](2)
            ctx.enqueue_function[shoot_gap_kernel](_raw_ints(dh), _raw(v), _raw(x), _raw(two), grid_dim=(1, 1, 1), block_dim=(OPT_TPB, 1, 1))
            ctx.enqueue_copy(dst_ptr=told.unsafe_ptr(), src_buf=two)
            ctx.synchronize()
            _ = x^
            _ = dh^
            _ = v^
            _ = two^
        size = told[1]
        return told[0]

    def shift(mut self, mu: Float32, over: Float32, root: Float32) raises:
        """The multipliers moved on by the gaps `gap` has just made, under the weight `mu`, and the next problem's shifts and factors
        (shooting_cells.mojo `shoot_shift_cell`). Queued."""
        var data = self.data
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var values = self._at(_B_V)
            var l = self._at(_B_L)
            var y = self._at(_B_Y)
            var w = self._at(_B_W)

            def one(e: Int) {imm values, imm l, imm y, imm w, imm data, imm mu, imm over, imm root}:
                shoot_shift_cell(lsq_at(values), lsq_at(l), lsq_at(y), lsq_at(w), data, mu, over, root, e)

            host_items(one, self.gaps, self.gaps)
        else:
            var ctx = _opt_ctx()
            var values = self.held[_B_V].copy()
            var l = self.held[_B_L].copy()
            var y = self.held[_B_Y].copy()
            var w = self.held[_B_W].copy()
            ctx.enqueue_function[shoot_shift_kernel](_raw(values), _raw(l), _raw(y), _raw(w), Int64(data), mu, over, root, Int64(self.gaps),
                                                     grid_dim=(_grid(self.gaps), 1, 1), block_dim=(OPT_TPB, 1, 1))
            _ = values^  # this value's own buffers
            _ = l^
            _ = y^
            _ = w^

    def plain(mut self) raises:
        """The gaps as themselves in the data's side: a constrained fit's answer. Queued."""
        var data = self.data
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var y = self._at(_B_Y)
            var w = self._at(_B_W)
            for e in range(self.gaps):  # small-loop(the gaps, once a fit)
                shoot_plain_cell(lsq_at(y), lsq_at(w), data, e)
        else:
            var ctx = _opt_ctx()
            var y = self.held[_B_Y].copy()
            var w = self.held[_B_W].copy()
            ctx.enqueue_function[shoot_plain_kernel](_raw(y), _raw(w), Int64(data), Int64(self.gaps), grid_dim=(_grid(self.gaps), 1, 1),
                                                     block_dim=(OPT_TPB, 1, 1))
            _ = y^
            _ = w^

    def warm_at(mut self) raises -> Int:
        """Where `keep` put the unknowns."""
        return self._at(_B_WARM)

    def warm_host(self) -> List[Float32]:
        """In a CPU library: the unknowns `keep` put by."""
        return self.first[_B_WARM].copy()

    def keep(mut self, x_at: Int) raises:
        """The unknowns at x_at put by: the next problem starts there. Queued."""
        var size = Int(self.h[SH_X])
        var to = self._at(_B_WARM)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            for a in range(size):  # small-loop(the unknowns, once a multiplier step)
                lsq_at(to)[unsafe_offset=a] = lsq_at(x_at)[unsafe_offset=a]
        else:
            var ctx = _opt_ctx()
            var src = device_view[DType.float32](ctx, x_at, size)
            var dst = device_view[DType.float32](ctx, to, size)
            ctx.enqueue_copy(dst_buf=dst, src_buf=src)
            _ = src^  # views: their owners outlive the next wait
            _ = dst^

    def told(mut self, x_at: Int, multipliers: Bool) raises -> List[Float32]:
        """The model's words and the gaps at the unknowns at x_at, or the multipliers, for the answer. Waits."""
        var which = _B_L if multipliers else _B_V
        if not multipliers:
            self.evaluate(x_at)
            var values = self._at(_B_V)
            self._values(x_at, values)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return self.first[which].copy()
        else:
            var words = self.held[which].copy()
            var home = List[Float32](length=len(words), fill=Float32(0))
            var ctx = _opt_ctx()
            ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=words)
            ctx.synchronize()
            _ = words^
            return home^

    def hessian(mut self, x_at: Int, rows_at: Int, w_at: Int, multipliers_at: Int, constrained: Bool) raises -> List[Float32]:
        """Of a model of depth 2: the (X, X) second derivative at the unknowns at x_at (shooting_cells.mojo `shoot_hessian_cell`), the weighted
        rows [J | r] there at `rows_at`. Waits."""
        self.evaluate(x_at)
        var size = Int(self.h[SH_X])
        var words = size * size
        var total = self.data + self.gaps
        var home = List[Float32](length=words, fill=Float32(0))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var h_at = Int(self.h.unsafe_ptr())
            var states = self._at(_B_STATES)
            var to = Int(home.unsafe_ptr())

            def one(t: Int) {imm h_at, imm states, imm rows_at, imm w_at, imm multipliers_at, imm constrained, imm to}:
                lsq_at(to)[unsafe_offset=t] = shoot_hessian_cell(lsq_ints_at(h_at), lsq_at(states), lsq_at(rows_at), lsq_at(w_at),
                                                                 lsq_at(multipliers_at), constrained, t)

            host_items(one, words, words * total)
        else:
            var ctx = _opt_ctx()
            var dh = self.held_h[0].copy()
            var states = self.held[_B_STATES].copy()
            var rows = device_view[DType.float32](ctx, rows_at, total * (size + 1))
            var w = device_view[DType.float32](ctx, w_at, total)
            var l = device_view[DType.float32](ctx, multipliers_at, max(self.gaps, 1))
            var dst = ctx.enqueue_create_buffer[DType.float32](words)
            ctx.enqueue_function[shoot_hessian_kernel](
                _raw_ints(dh), _raw(states), _raw(rows), _raw(w), _raw(l), _raw(dst), Int32(1 if constrained else 0), Int64(words),
                grid_dim=(_grid(words), 1, 1), block_dim=(OPT_TPB, 1, 1))
            ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=dst)
            ctx.synchronize()
            _ = dh^
            _ = states^
            _ = rows^
            _ = w^
            _ = l^
            _ = dst^
        return home^

    def multipliers_at(mut self) raises -> Int:
        return self._at(_B_L)

    def close(mut self) raises:
        """The device words let go and the queue drained."""
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            self.held = List[DeviceBuffer[DType.float32]]()
            self.held_h = List[DeviceBuffer[DType.int32]]()
            _opt_ctx().synchronize()
