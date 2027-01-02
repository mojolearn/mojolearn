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
comes home of an evaluation is the integrations' status ints, which operation 6's launch loop reads; at a solve's end one flag more: whether
its point is the last one integrated. A state the integration did not reach is NaN, and the solve takes such a trial as not finite. They grow as the segments do: so do
the solve's rows `in_blocks` (shooting_cells.mojo); the Jacobian as a matrix, which grows as their square, is made for a solve that
factors it and for a caller who asks for it.

THE DATA'S SIDE, of the solve: the data and its weights with the gaps' behind them, laid by one launch from the observations where they lie
(`lay`), and the multipliers of the gaps (`shift`). The first guess is laid by another. Of both, four flags come home.

CARE: an evaluation is one launch for the starts, operation 6's launches, and one launch for the words asked. No launch a segment, no
allocation. State: none outside the fit. UNSAFE MEMORY OPERATIONS: the addresses of this value's own buffers and lists as operation 6's
request takes them; each is a field, alive for the fit; the caller's arrays by address, which the caller holds to the call's end."""
from std.sys.info import size_of
from max.gpu.host import DeviceBuffer, DeviceContext
from core.device_lent import device_view, publish_words
from core.device_zero import enqueue_fill
from core.host_column import host_items
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call
from core.width_words import ueq, unan
from optimize.device import OPT_TPB, _gid, _grid, _opt_ctx, _up_i32, _up_words
from optimize.linalg_body import PI
from optimize.lsq_cells import lsq_ints_at
from optimize.stepper_call import stepper_dtype
from optimize.width_vectors import word_at
from pkpd.width_steps import WPtr, oint
from optimize.shooting_cells import (
    SF_COUNT, SH_B, SH_K, SH_M, SH_N, SH_P, SH_Q, SH_S, SH_SEEN, SH_STRIDE, SH_TIMES, SH_WIDE, SH_X, sh, shoot_answer_cell, shoot_block_cell,
    shoot_first_cell, shoot_gap_cell, shoot_hessian_cell, shoot_observe_cell, shoot_plain_cell, shoot_row_cell, shoot_row_words,
    shoot_shift_cell, shoot_side_cell, shoot_slope_cell, shoot_start_cell, shoot_tape_words, shoot_value_cell,
)
from usermodel.lower import um_plan_header
from usermodel.words import UH_SLOTS
from optimize.words import IV_COUNT, IV_FLOATS, IV_RESUME, IV_STRIDE, IV_TIMES, OPT_OP_IVP, OW_LENT, OW_STATE_INTS, opt_range
from usermodel.replay import Lent

# ---- the device's float buffers
comptime _B_BLOCKS = 0
comptime _B_Y0 = 1
comptime _B_STARTS = 2
comptime _B_STATES = 3
comptime _B_WS = 4
comptime _B_IW = 5      # (int32 words in a buffer of the fit's words)
comptime _B_POINT = 6
comptime _B_Y = 7
comptime _B_W = 8
comptime _B_L = 9
comptime _B_V = 10
comptime _B_WARM = 11   # the unknowns the next problem starts at, and behind them the optimality the last one ended with
comptime _B_SEEN = 12   # what the program of the observations answers at the data's times; a word without one
comptime _B_PLAN = 13   # that program's plan, and the words its evaluations keep; a word each without one
comptime _B_TAPE = 14


# ---------------------------------------------------------------- the kernels


def shoot_block_kernel[W: DType](h: PI, base: WPtr[W], clocks: WPtr[W], blocks: WPtr[W], times_at: Int64, words: Int64):
    var t = _gid()
    if t < Int(words):
        shoot_block_cell(h, base, clocks, blocks, Int(times_at), t)


def shoot_side_kernel[W: DType](h: PI, seen: WPtr[W], sigma: WPtr[W], form: Int32, root: Scalar[W], y: WPtr[W], w: WPtr[W], flags: PI, words: Int64):
    var e = _gid()
    if e < Int(words):
        shoot_side_cell(h, seen, sigma, Int(form), root, y, w, flags, e)


def shoot_first_kernel[W: DType](h: PI, args: WPtr[W], y0: WPtr[W], states0: WPtr[W], given: Int32, seen: WPtr[W], since: WPtr[W], x: WPtr[W], own: WPtr[W], flags: PI, words: Int64):
    var t = _gid()
    if t < Int(words):
        shoot_first_cell(h, args, y0, states0, given != Int32(0), seen, since, x, own, flags, t)


def shoot_start_kernel[W: DType](h: PI, x: WPtr[W], y0: WPtr[W], starts: WPtr[W], blocks: WPtr[W], words: Int64):
    var t = _gid()
    if t < Int(words):
        shoot_start_cell(h, x, y0, starts, blocks, t)


def shoot_same_kernel[W: DType](x: WPtr[W], last: WPtr[W], flag: PI, words: Int64):
    """Thread t: 1 stored where word t of the point is not the last one's (only 1 is ever stored)."""
    var t = _gid()
    if t < Int(words) and not ueq(x[unsafe_offset=t], last[unsafe_offset=t]):
        flag[unsafe_offset=0] = Int32(1)


def shoot_observe_kernel[W: DType](h: PI, plan: WPtr[W], blocks: WPtr[W], states: WPtr[W], seen: WPtr[W], tape: WPtr[W], times_at: Int64, each: Int64, first: Int64, words: Int64):
    """Thread t: time first + t of the trajectories' data, `each` words of `tape` its own."""
    var t = _gid()
    if t < Int(words):
        shoot_observe_cell(h, plan, blocks, states, seen, tape.unsafe_offset(t * Int(each)), Int(times_at), Int(first) + t)


def shoot_value_kernel[W: DType](h: PI, x: WPtr[W], states: WPtr[W], seen: WPtr[W], dst: WPtr[W], words: Int64):
    var e = _gid()
    if e < Int(words):
        dst[unsafe_offset=e] = shoot_value_cell(h, x, states, seen, e)


def shoot_slope_kernel[W: DType](h: PI, states: WPtr[W], seen: WPtr[W], rows: WPtr[W], wide: Int64, words: Int64):
    """Thread t = e X + a: the derivative of word e in unknown a, `wide` words from one row to the next."""
    var t = _gid()
    if t < Int(words):
        var size = sh(h, SH_X)
        var e = t // size
        var a = t - e * size
        rows[unsafe_offset=e * Int(wide) + a] = shoot_slope_cell(h, states, seen, e, a)


def shoot_row_kernel[W: DType](h: PI, states: WPtr[W], seen: WPtr[W], rows: WPtr[W], words: Int64):
    """Thread t: a word of a row in blocks, but for the residuals."""
    var t = _gid()
    if t < Int(words):
        var wide = shoot_row_words(h)
        var e = t // (wide - 1)
        var slot = t - e * (wide - 1)
        rows[unsafe_offset=e * wide + slot] = shoot_row_cell(h, states, seen, e, slot)


def shoot_answer_kernel[WHICH: Int, W: DType](h: PI, x: WPtr[W], y0: WPtr[W], states: WPtr[W], seen: WPtr[W], values: WPtr[W], y: WPtr[W], w: WPtr[W], multipliers: WPtr[W], dst: WPtr[W], words: Int64):
    var e = _gid()
    if e < Int(words):
        dst[unsafe_offset=e] = shoot_answer_cell[WHICH, W](h, x, y0, states, seen, values, y, w, multipliers, e)


def shoot_hessian_kernel[W: DType](h: PI, states: WPtr[W], seen: WPtr[W], values: WPtr[W], y: WPtr[W], w: WPtr[W], multipliers: WPtr[W], dst: WPtr[W], constrained: Int32, words: Int64):
    var t = _gid()
    if t < Int(words):
        dst[unsafe_offset=t] = shoot_hessian_cell(h, states, seen, values, y, w, multipliers, constrained != Int32(0), t)


def shoot_gap_kernel[W: DType](h: PI, values: WPtr[W], x: WPtr[W], dst: WPtr[W]):
    if _gid() == 0:
        shoot_gap_cell(h, values, x, dst)


def shoot_shift_kernel[W: DType](values: WPtr[W], multipliers: WPtr[W], y: WPtr[W], w: WPtr[W], data: Int64, mu: Scalar[W], over: Scalar[W],
                                 root: Scalar[W], words: Int64):
    var e = _gid()
    if e < Int(words):
        shoot_shift_cell(values, multipliers, y, w, Int(data), mu, over, root, e)


def shoot_plain_kernel[W: DType](y: WPtr[W], w: WPtr[W], data: Int64, words: Int64):
    var e = _gid()
    if e < Int(words):
        shoot_plain_cell(y, w, Int(data), e)


@always_inline
def _raw[W: DType, //](mut buffer: DeviceBuffer[W]) -> WPtr[W]:
    return buffer.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def _raw_ints(mut buffer: DeviceBuffer[DType.int32]) -> PI:
    return buffer.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


# ---------------------------------------------------------------- what the caller gives


struct ShootingGiven[W: DType](Movable):
    """The call's arrays, each where it lies: an address (0: not given) and whether it is the device's."""

    var y: Int
    var y_there: Bool
    var y0: Int
    var y0_there: Bool
    var args: Int
    var args_there: Bool
    var states0: Int
    var states0_there: Bool
    var sigma: Int
    var sigma_there: Bool
    var form: Int             # shooting_cells.mojo SE_*
    var errors: Int           # the words of sigma
    var root: Scalar[Self.W]  # the gaps' factor, sqrt(continuity_weight)
    var since: List[Scalar[Self.W]]  # the data's times, then the segments' starts, since the first time

    def __init__(out self):
        self.y = 0
        self.y_there = False
        self.y0 = 0
        self.y0_there = False
        self.args = 0
        self.args_there = False
        self.states0 = 0
        self.states0_there = False
        self.sigma = 0
        self.sigma_there = False
        self.form = 0
        self.errors = 0
        self.root = oint[Self.W](1)
        self.since = List[Scalar[Self.W]]()

    def any_there(self) -> Bool:
        """Whether an array was lent on the device: the answers then stay there."""
        return self.y_there or self.y0_there or self.args_there or self.states0_there or self.sigma_there


# ---------------------------------------------------------------- the model


struct ShootingModel[W: DType](Movable):
    """One fit's segments (module note). `first`, in a CPU library, and `held`, in a GPU one: the same words in the same order. W, the fit's word (lane
    S10e): float32, or binary64 in 64 bits, as the integrations' is (words.mojo IV_WIDE)."""

    comptime EACH = size_of[Scalar[Self.W]]()  # the bytes of a word

    var table: NativeDescriptorCall
    var h: List[Int32]
    var in_blocks: Bool      # the solve's rows hold what a row has and no zero
    var p: List[Int]         # operation 6's ints, but for what a range of the segments changes
    var ints: Int            # the ints and the workspace words of one segment
    var words: Int
    var most: Int            # the segments of one call of the operation
    var data: Int            # the data's words, and the gaps' behind them
    var gaps: Int
    var tape: Int            # the words one evaluation of the observations' program keeps (0: no program), and the times of one launch
    var some_times: Int
    var known: Bool          # the states are those of the point kept
    var stands: Bool         # and the next `value` is asked at it
    var made: Int            # the integrations of all the segments so far
    var status: List[Int32]  # the host's copy of the segments' ints, which the operation's launch loop reads
    var first: List[List[Scalar[Self.W]]]
    var held: List[DeviceBuffer[Self.W]]
    var held_h: List[DeviceBuffer[DType.int32]]
    var rooms: List[DeviceBuffer[Self.W]]  # the answers of a host call on their way home, to the caller's wait

    def __init__(out self, table: NativeDescriptorCall, var h: List[Int32], p: List[Int], c: List[Scalar[Self.W]], words: Int, ints: Int,
                 clocks: List[Scalar[Self.W]], in_blocks: Bool, sides: Bool, observe: List[Scalar[Self.W]]) raises:
        """`h`: the description (shooting_cells.mojo SH_*); `p`, `c`, `words`, `ints`: the integration of one segment as solve_ivp admits it
        (optimize/stepper_answer.mojo `IvpPlan`, which this file does not import: the least-squares solves of another unit compile it too);
        `clocks`: a row a segment of a trajectory (shooting_cells.mojo SC_HEAD); `sides`: the data's side is this value's to hold (else its states
        alone are asked); `observe`: the plan of what is observed with its slopes, none where that is the state. One wait in a GPU library."""
        var n = Int(h[SH_N])
        var count = Int(h[SH_K])
        var wide = Int(h[SH_WIDE])
        var size = Int(h[SH_X])
        self.table = table
        self.in_blocks = in_blocks
        self.p = p.copy()
        self.words = words
        self.ints = ints
        var points = Int(h[SH_B]) * Int(h[SH_M])
        self.data = points * Int(h[SH_Q])
        self.gaps = (count - Int(h[SH_B])) * n
        self.tape = shoot_tape_words(um_plan_header(observe, UH_SLOTS)) if len(observe) > 0 else 0
        self.some_times = opt_range(self.tape, points)
        var starts = Int(h[SH_B]) * n
        var seen = max(points * Int(h[SH_SEEN]), 1)
        var tapes = max(self.some_times * self.tape, 1)
        self.known = False
        self.stands = False
        self.made = 0
        self.first = List[List[Scalar[Self.W]]]()
        self.held = List[DeviceBuffer[Self.W]]()
        self.held_h = List[DeviceBuffer[DType.int32]]()
        self.rooms = List[DeviceBuffer[Self.W]]()
        var stride = Int(h[SH_STRIDE])
        var times = Int(h[SH_TIMES])
        var times_at = p[IV_TIMES]
        var side = self.data + self.gaps if sides else 1
        self.most = opt_range(words + ints + times * wide, count)
        self.status = List[Int32](length=self.most * ints, fill=Int32(0))
        self.p[IV_STRIDE] = stride
        self.h = h^
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var blocks = List[Scalar[Self.W]](length=count * stride, fill=oint[Self.W](0))
            var h_at = Int(self.h.unsafe_ptr())
            var base_at = Int(c.unsafe_ptr())
            var clocks_at = Int(clocks.unsafe_ptr())
            var blocks_at = Int(blocks.unsafe_ptr())

            def lay(t: Int) {imm h_at, imm base_at, imm clocks_at, imm blocks_at, imm times_at}:
                shoot_block_cell(lsq_ints_at(h_at), word_at[Self.W](base_at), word_at[Self.W](clocks_at), word_at[Self.W](blocks_at), times_at, t)

            host_items(lay, count * stride, count * stride)
            self.first.append(blocks^)
            self.first.append(List[Scalar[Self.W]](length=starts, fill=oint[Self.W](0)))
            self.first.append(List[Scalar[Self.W]](length=count * wide, fill=oint[Self.W](0)))
            self.first.append(List[Scalar[Self.W]](length=count * times * wide, fill=unan[Self.W]()))
            self.first.append(List[Scalar[Self.W]](length=self.most * words, fill=oint[Self.W](0)))
            self.first.append(List[Scalar[Self.W]]())
            self.first.append(List[Scalar[Self.W]](length=size, fill=oint[Self.W](0)))
            self.first.append(List[Scalar[Self.W]](length=side, fill=oint[Self.W](0)))
            self.first.append(List[Scalar[Self.W]](length=side, fill=oint[Self.W](0)))
            self.first.append(List[Scalar[Self.W]](length=max(self.gaps, 1), fill=oint[Self.W](0)))
            self.first.append(List[Scalar[Self.W]](length=side, fill=oint[Self.W](0)))
            self.first.append(List[Scalar[Self.W]](length=size + 1, fill=oint[Self.W](0)))
            self.first.append(List[Scalar[Self.W]](length=seen, fill=oint[Self.W](0)))
            self.first.append(observe.copy())
            self.first.append(List[Scalar[Self.W]](length=tapes, fill=oint[Self.W](0)))
        else:
            var ctx = _opt_ctx()
            var dh = _up_i32(ctx, self.h)
            var base = _up_words[Self.W](ctx, Int(c.unsafe_ptr()), len(c))
            var rows = _up_words[Self.W](ctx, Int(clocks.unsafe_ptr()), len(clocks))
            var blocks = ctx.enqueue_create_buffer[Self.W](count * stride)
            ctx.enqueue_function[shoot_block_kernel[Self.W]](
                _raw_ints(dh), _raw(base), _raw(rows), _raw(blocks), Int64(times_at), Int64(count * stride),
                grid_dim=(_grid(count * stride), 1, 1), block_dim=(OPT_TPB, 1, 1))
            self.held.append(blocks^)
            self.held.append(ctx.enqueue_create_buffer[Self.W](starts))
            self.held.append(ctx.enqueue_create_buffer[Self.W](count * wide))
            self.held.append(ctx.enqueue_create_buffer[Self.W](count * times * wide))
            self.held.append(ctx.enqueue_create_buffer[Self.W](self.most * words))
            self.held.append(ctx.enqueue_create_buffer[Self.W](self.most * ints))
            self.held.append(ctx.enqueue_create_buffer[Self.W](size))
            self.held.append(ctx.enqueue_create_buffer[Self.W](side))
            self.held.append(ctx.enqueue_create_buffer[Self.W](side))
            var multipliers = ctx.enqueue_create_buffer[Self.W](max(self.gaps, 1))
            enqueue_fill(ctx, multipliers, oint[Self.W](0))
            self.held.append(multipliers^)
            self.held.append(ctx.enqueue_create_buffer[Self.W](side))
            self.held.append(ctx.enqueue_create_buffer[Self.W](size + 1))
            self.held.append(ctx.enqueue_create_buffer[Self.W](seen))
            self.held.append(_up_words[Self.W](ctx, Int(observe.unsafe_ptr()), len(observe)))
            self.held.append(ctx.enqueue_create_buffer[Self.W](tapes))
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
        _ = len(c)  # read through their addresses above
        _ = len(clocks)
        _ = len(observe)

    def row_words(self) -> Int:
        """The words of a row in blocks."""
        return Int(self.h[SH_N]) + Int(self.h[SH_P]) + 2

    # ---- what is laid once a fit

    def lay(mut self, given: ShootingGiven[Self.W]) raises -> List[Int32]:
        """The data's side and the first guess, each of the caller's arrays read where it lies: the flags SF_*. One wait, four words home."""
        var total = self.data + self.gaps
        var size = Int(self.h[SH_X])
        var n = Int(self.h[SH_B]) * Int(self.h[SH_N])  # (the first states, a trajectory's behind another's)
        var flags = List[Int32](length=SF_COUNT, fill=Int32(0))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var h_at = Int(self.h.unsafe_ptr())
            var flags_at = Int(flags.unsafe_ptr())
            var seen = given.y
            var sigma = given.sigma if given.sigma != 0 else given.y  # (an array that is not given has a stand-in, never read)
            var form = given.form
            var root = given.root
            var y = self._at(_B_Y)
            var w = self._at(_B_W)

            def side(e: Int) {imm h_at, imm seen, imm sigma, imm form, imm root, imm y, imm w, imm flags_at}:
                shoot_side_cell(lsq_ints_at(h_at), word_at[Self.W](seen), word_at[Self.W](sigma), form, root, word_at[Self.W](y), word_at[Self.W](w), lsq_ints_at(flags_at), e)

            host_items(side, total, total)
            var y0 = given.y0
            var args = given.args if given.args != 0 else y0
            var starts = given.states0 != 0
            var states0 = given.states0 if starts else y0
            var since = Int(given.since.unsafe_ptr())
            var x = self._at(_B_WARM)
            var own = self._at(_B_Y0)

            def start(t: Int) {imm h_at, imm args, imm y0, imm states0, imm starts, imm seen, imm since, imm x, imm own, imm flags_at}:
                shoot_first_cell(lsq_ints_at(h_at), word_at[Self.W](args), word_at[Self.W](y0), word_at[Self.W](states0), starts, word_at[Self.W](seen), word_at[Self.W](since), word_at[Self.W](x),
                                 word_at[Self.W](own), lsq_ints_at(flags_at), t)

            host_items(start, size + n, size + n)
            _ = len(given.since)
        else:
            var ctx = _opt_ctx()
            var dh = self.held_h[0].copy()
            var seen = _up_words[Self.W](ctx, given.y, self.data, given.y_there)
            var sigma = _up_words[Self.W](ctx, given.sigma, given.errors, given.sigma_there)
            var y = self.held[_B_Y].copy()
            var w = self.held[_B_W].copy()
            var found = ctx.enqueue_create_buffer[DType.int32](SF_COUNT)
            ctx.enqueue_memset(found, Int32(0))
            ctx.enqueue_function[shoot_side_kernel[Self.W]](
                _raw_ints(dh), _raw(seen), _raw(sigma), Int32(given.form), given.root, _raw(y), _raw(w), _raw_ints(found), Int64(total),
                grid_dim=(_grid(total), 1, 1), block_dim=(OPT_TPB, 1, 1))
            var args = _up_words[Self.W](ctx, given.args, Int(self.h[SH_P]), given.args_there)
            var y0 = _up_words[Self.W](ctx, given.y0, n, given.y0_there)
            var states0 = _up_words[Self.W](ctx, given.states0, Int(self.h[SH_S]) * n if given.states0 != 0 else 0, given.states0_there)
            var since = _up_words[Self.W](ctx, Int(given.since.unsafe_ptr()), len(given.since))
            var x = self.held[_B_WARM].copy()
            var own = self.held[_B_Y0].copy()
            ctx.enqueue_function[shoot_first_kernel[Self.W]](
                _raw_ints(dh), _raw(args), _raw(y0), _raw(states0), Int32(1 if given.states0 != 0 else 0), _raw(seen), _raw(since), _raw(x),
                _raw(own), _raw_ints(found), Int64(size + n), grid_dim=(_grid(size + n), 1, 1), block_dim=(OPT_TPB, 1, 1))
            ctx.enqueue_copy(dst_ptr=flags.unsafe_ptr(), src_buf=found)
            ctx.synchronize()
            _ = dh^  # this value's own, the caller's (views), and what went up: read by the launches the wait ended
            _ = seen^
            _ = sigma^
            _ = y^
            _ = w^
            _ = found^
            _ = args^
            _ = y0^
            _ = states0^
            _ = since^
            _ = x^
            _ = own^
            _ = len(given.since)
        return flags^

    def start_from(mut self, address: Int) raises:
        """The first states of another model of the same fit, their words at `address` on this library's column. Queued."""
        var n = Int(self.h[SH_B]) * Int(self.h[SH_N])
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            for i in range(n):  # small-loop(the components, once a fit)
                self.first[_B_Y0][i] = word_at[Self.W](address)[unsafe_offset=i]
        else:
            var ctx = _opt_ctx()
            var src = device_view[Self.W](ctx, address, n)
            var own = self.held[_B_Y0].copy()
            ctx.enqueue_copy(dst_buf=own, src_buf=src)
            _ = src^  # a view: the other model outlives the next wait
            _ = own^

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
        """Whether the states are those of the unknowns at x_at. One flag home."""
        if not self.known:
            return False
        var size = Int(self.h[SH_X])
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            for a in range(size):  # small-loop(the unknowns, once a solve)
                if not ueq(self.first[_B_POINT][a], word_at[Self.W](x_at)[unsafe_offset=a]):
                    return False
            return True
        else:
            var ctx = _opt_ctx()
            var x = device_view[Self.W](ctx, x_at, size)
            var last = self.held[_B_POINT].copy()
            var moved: List[Int32] = [Int32(1)]
            var flag = ctx.enqueue_create_buffer[DType.int32](1)
            ctx.enqueue_memset(flag, Int32(0))
            ctx.enqueue_function[shoot_same_kernel[Self.W]](_raw(x), _raw(last), _raw_ints(flag), Int64(size), grid_dim=(_grid(size), 1, 1),
                                                    block_dim=(OPT_TPB, 1, 1))
            ctx.enqueue_copy(dst_ptr=moved.unsafe_ptr(), src_buf=flag)
            ctx.synchronize()
            _ = flag^
            _ = x^  # a view: the solve's strip outlives the next wait
            _ = last^
            return moved[0] == Int32(0)

    def evaluate(mut self, x_at: Int) raises:
        """The segments' states at the unknowns at x_at; nothing where they are there already, which is asked (once a solve: a solve's last
        trial may have been refused, and the unknowns be those before it)."""
        if not self._is_last(x_at):
            self._integrate(x_at)

    def _integrate(mut self, x_at: Int) raises:
        """The segments' states at the unknowns at x_at (module note ONE EVALUATION), which are kept as the last point."""
        self.known = False
        self.made += 1
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            for a in range(Int(self.h[SH_X])):  # small-loop(the unknowns, beside an integration)
                self.first[_B_POINT][a] = word_at[Self.W](x_at)[unsafe_offset=a]
        else:
            var queue = _opt_ctx()
            var point = device_view[Self.W](queue, x_at, Int(self.h[SH_X]))
            var last = self.held[_B_POINT].copy()
            queue.enqueue_copy(dst_buf=last, src_buf=point)
            _ = point^  # a view: the solve's strip outlives the next wait
            _ = last^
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
                shoot_start_cell(lsq_ints_at(h_at), word_at[Self.W](x_at), word_at[Self.W](y0_at), word_at[Self.W](starts), word_at[Self.W](blocks), t)

            host_items(start, words, words)
            var gone = unan[Self.W]()

            def clear(t: Int) {imm states, imm gone}:
                word_at[Self.W](states)[unsafe_offset=t] = gone

            host_items(clear, count * times * wide, count * times * wide)
        else:
            var ctx = _opt_ctx()
            var x = device_view[Self.W](ctx, x_at, Int(self.h[SH_X]))
            var dh = self.held_h[0].copy()
            var y0 = self.held[_B_Y0].copy()
            var to = self.held[_B_STARTS].copy()
            var into = self.held[_B_BLOCKS].copy()
            var clear = self.held[_B_STATES].copy()
            ctx.enqueue_function[shoot_start_kernel[Self.W]](_raw_ints(dh), _raw(x), _raw(y0), _raw(to), _raw(into), Int64(words),
                                                     grid_dim=(_grid(words), 1, 1), block_dim=(OPT_TPB, 1, 1))
            enqueue_fill(ctx, clear, unan[Self.W]())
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
            var addresses: List[Int] = [starts + Self.EACH * at * wide, blocks + Self.EACH * at * stride, states + Self.EACH * at * times * wide, starts, ws, status]
            _ = native_descriptor_call(self.table, OPT_OP_IVP, addresses, self.p, List[Float64]())
            at += some
        _ = len(self.status)  # written through its address above
        if self.tape > 0:
            self._observe()
        self.known = True

    def _observe(mut self) raises:
        """What is observed of the states just made, with its slopes, a thread or an item a time of a trajectory (shooting_cells.mojo
        `shoot_observe_cell`). Queued."""
        var points = Int(self.h[SH_B]) * Int(self.h[SH_M])
        var each = self.tape
        var times_at = self.p[IV_TIMES]
        var first = 0
        while first < points:  # driver-loop: over the ranges of the times (one unless their evaluations' words are very many)
            var some = min(self.some_times, points - first)
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                var h_at = Int(self.h.unsafe_ptr())
                var plan = self._at(_B_PLAN)
                var blocks = self._at(_B_BLOCKS)
                var states = self._at(_B_STATES)
                var seen = self._at(_B_SEEN)
                var tape = self._at(_B_TAPE)

                def one(t: Int) {imm h_at, imm plan, imm blocks, imm states, imm seen, imm tape, imm each, imm times_at, imm first}:
                    shoot_observe_cell(lsq_ints_at(h_at), word_at[Self.W](plan), word_at[Self.W](blocks), word_at[Self.W](states), word_at[Self.W](seen), word_at[Self.W](tape + Self.EACH * t * each),
                                       times_at, first + t)

                host_items(one, some, some * each)
            else:
                var ctx = _opt_ctx()
                var dh = self.held_h[0].copy()
                var plan = self.held[_B_PLAN].copy()
                var blocks = self.held[_B_BLOCKS].copy()
                var states = self.held[_B_STATES].copy()
                var seen = self.held[_B_SEEN].copy()
                var tape = self.held[_B_TAPE].copy()
                ctx.enqueue_function[shoot_observe_kernel[Self.W]](
                    _raw_ints(dh), _raw(plan), _raw(blocks), _raw(states), _raw(seen), _raw(tape), Int64(times_at), Int64(each), Int64(first),
                    Int64(some), grid_dim=(_grid(some), 1, 1), block_dim=(OPT_TPB, 1, 1))
                _ = dh^  # this value's own buffers
                _ = plan^
                _ = blocks^
                _ = states^
                _ = seen^
                _ = tape^
            first += some

    def value(mut self, point: Lent, value: Lent) raises:
        """The model's words and the gaps at the unknowns at `point`, a solve's start or a trial, at `value`. Queued behind the integration, which
        the start of a solve that follows `gap` does not make: it is the point of `gap`."""
        var x_at = point.base + Self.EACH * point.at
        if self.stands:
            self.stands = False
        else:
            self._integrate(x_at)
        self._values(x_at, value.base + Self.EACH * value.at)

    def _values(mut self, x_at: Int, to: Int) raises:
        var words = self.data + self.gaps
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var h_at = Int(self.h.unsafe_ptr())
            var states = self._at(_B_STATES)
            var seen = self._at(_B_SEEN)

            def one(e: Int) {imm h_at, imm x_at, imm states, imm seen, imm to}:
                word_at[Self.W](to)[unsafe_offset=e] = shoot_value_cell(lsq_ints_at(h_at), word_at[Self.W](x_at), word_at[Self.W](states), word_at[Self.W](seen), e)

            host_items(one, words, words)
        else:
            var ctx = _opt_ctx()
            var x = device_view[Self.W](ctx, x_at, Int(self.h[SH_X]))
            var dst = device_view[Self.W](ctx, to, words)
            var dh = self.held_h[0].copy()
            var states = self.held[_B_STATES].copy()
            var seen = self.held[_B_SEEN].copy()
            ctx.enqueue_function[shoot_value_kernel[Self.W]](_raw_ints(dh), _raw(x), _raw(states), _raw(seen), _raw(dst), Int64(words),
                                                     grid_dim=(_grid(words), 1, 1), block_dim=(OPT_TPB, 1, 1))
            _ = x^  # views, and this value's own buffers
            _ = dst^
            _ = dh^
            _ = states^
            _ = seen^

    def jacobian(mut self, point: Lent, value: Lent, rows: Lent, wide: Int, standing: Bool) raises:
        """`value`, and the Jacobian by rows at `rows`, `wide` words from one to the next: a matrix's, or the rows in blocks. `standing`: the last
        `value` was asked at this point (optimize/lsq_cells.mojo LSQ_STANDING), so its states stand, and nothing is read or integrated.
        Queued."""
        var x_at = point.base + Self.EACH * point.at
        if not standing:
            self.evaluate(x_at)
        self._values(x_at, value.base + Self.EACH * value.at)
        var size = Int(self.h[SH_X])
        var total = self.data + self.gaps
        var words = total * (wide - 1 if self.in_blocks else size)
        var to = rows.base + Self.EACH * rows.at
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var h_at = Int(self.h.unsafe_ptr())
            var states = self._at(_B_STATES)
            var seen = self._at(_B_SEEN)

            def one(t: Int) {imm h_at, imm states, imm seen, imm to, imm wide, imm size}:
                var e = t // size
                word_at[Self.W](to)[unsafe_offset=e * wide + t - e * size] = shoot_slope_cell(lsq_ints_at(h_at), word_at[Self.W](states), word_at[Self.W](seen), e, t - e * size)

            def in_row(t: Int) {imm h_at, imm states, imm seen, imm to, imm wide}:
                var e = t // (wide - 1)
                word_at[Self.W](to)[unsafe_offset=t + e] = shoot_row_cell(lsq_ints_at(h_at), word_at[Self.W](states), word_at[Self.W](seen), e, t - e * (wide - 1))

            if self.in_blocks:
                host_items(in_row, words, words)
            else:
                host_items(one, words, words)
        else:
            var ctx = _opt_ctx()
            var dst = device_view[Self.W](ctx, to, total * wide)
            var dh = self.held_h[0].copy()
            var states = self.held[_B_STATES].copy()
            var seen = self.held[_B_SEEN].copy()
            if self.in_blocks:
                ctx.enqueue_function[shoot_row_kernel[Self.W]](_raw_ints(dh), _raw(states), _raw(seen), _raw(dst), Int64(words),
                                                       grid_dim=(_grid(words), 1, 1), block_dim=(OPT_TPB, 1, 1))
            else:
                ctx.enqueue_function[shoot_slope_kernel[Self.W]](_raw_ints(dh), _raw(states), _raw(seen), _raw(dst), Int64(wide), Int64(words),
                                                         grid_dim=(_grid(words), 1, 1), block_dim=(OPT_TPB, 1, 1))
            _ = dst^  # a view, and this value's own buffers
            _ = dh^
            _ = states^
            _ = seen^

    # ---- the data's side

    def side(mut self, which_w: Bool) raises -> Int:
        """The address of the data with the gaps' shifts behind it, or of their factors."""
        return self._at(_B_W if which_w else _B_Y)

    def side_host(self, which_w: Bool) -> List[Scalar[Self.W]]:
        """In a CPU library: the same words, for the solve to own."""
        return self.first[_B_W if which_w else _B_Y].copy()

    def gap(mut self, x_at: Int, mut size: Scalar[Self.W]) raises -> Scalar[Self.W]:
        """The largest gap at the unknowns at x_at, and the size it is small against. Two words read home: whether another multiplier step
        follows is the host's to decide, since a solve follows it. The next solve starts at this point: its first `value` integrates nothing."""
        self.evaluate(x_at)
        self.stands = True
        var values = self._at(_B_V)
        self._values(x_at, values)
        var told = List[Scalar[Self.W]](length=2, fill=oint[Self.W](0))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            shoot_gap_cell(lsq_ints_at(Int(self.h.unsafe_ptr())), word_at[Self.W](values), word_at[Self.W](x_at), word_at[Self.W](Int(told.unsafe_ptr())))
        else:
            var ctx = _opt_ctx()
            var x = device_view[Self.W](ctx, x_at, Int(self.h[SH_X]))
            var dh = self.held_h[0].copy()
            var v = self.held[_B_V].copy()
            var two = ctx.enqueue_create_buffer[Self.W](2)
            ctx.enqueue_function[shoot_gap_kernel[Self.W]](_raw_ints(dh), _raw(v), _raw(x), _raw(two), grid_dim=(1, 1, 1), block_dim=(OPT_TPB, 1, 1))
            ctx.enqueue_copy(dst_ptr=told.unsafe_ptr(), src_buf=two)
            ctx.synchronize()
            _ = x^
            _ = dh^
            _ = v^
            _ = two^
        size = told[1]
        return told[0]

    def shift(mut self, mu: Scalar[Self.W], over: Scalar[Self.W], root: Scalar[Self.W]) raises:
        """The multipliers moved on by the gaps `gap` has just made, under the weight `mu`, and the next problem's shifts and factors
        (shooting_cells.mojo `shoot_shift_cell`). Queued."""
        var data = self.data
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var values = self._at(_B_V)
            var l = self._at(_B_L)
            var y = self._at(_B_Y)
            var w = self._at(_B_W)

            def one(e: Int) {imm values, imm l, imm y, imm w, imm data, imm mu, imm over, imm root}:
                shoot_shift_cell(word_at[Self.W](values), word_at[Self.W](l), word_at[Self.W](y), word_at[Self.W](w), data, mu, over, root, e)

            host_items(one, self.gaps, self.gaps)
        else:
            var ctx = _opt_ctx()
            var values = self.held[_B_V].copy()
            var l = self.held[_B_L].copy()
            var y = self.held[_B_Y].copy()
            var w = self.held[_B_W].copy()
            ctx.enqueue_function[shoot_shift_kernel[Self.W]](_raw(values), _raw(l), _raw(y), _raw(w), Int64(data), mu, over, root, Int64(self.gaps),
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
                shoot_plain_cell(word_at[Self.W](y), word_at[Self.W](w), data, e)
        else:
            var ctx = _opt_ctx()
            var y = self.held[_B_Y].copy()
            var w = self.held[_B_W].copy()
            ctx.enqueue_function[shoot_plain_kernel[Self.W]](_raw(y), _raw(w), Int64(data), Int64(self.gaps), grid_dim=(_grid(self.gaps), 1, 1),
                                                     block_dim=(OPT_TPB, 1, 1))
            _ = y^
            _ = w^

    def warm_at(mut self) raises -> Int:
        """Where the next problem starts: the first guess, or what `keep` put by."""
        return self._at(_B_WARM)

    def warm_host(self) -> List[Scalar[Self.W]]:
        """In a CPU library: those unknowns, for the solve to own."""
        var x = List[Scalar[Self.W]](capacity=Int(self.h[SH_X]))
        x.extend(Span(self.first[_B_WARM])[0 : Int(self.h[SH_X])])
        return x^

    def first_state_at(mut self) raises -> Int:
        return self._at(_B_Y0)

    def keep(mut self, x_at: Int, optimality_at: Int) raises:
        """The unknowns at x_at put by, for the next problem to start at, and the word at optimality_at behind them. Queued."""
        var size = Int(self.h[SH_X])
        var to = self._at(_B_WARM)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            for a in range(size):  # small-loop(the unknowns, once a multiplier step)
                word_at[Self.W](to)[unsafe_offset=a] = word_at[Self.W](x_at)[unsafe_offset=a]
            word_at[Self.W](to)[unsafe_offset=size] = word_at[Self.W](optimality_at)[unsafe_offset=0]
        else:
            var ctx = _opt_ctx()
            var src = device_view[Self.W](ctx, x_at, size)
            var dst = device_view[Self.W](ctx, to, size)
            ctx.enqueue_copy(dst_buf=dst, src_buf=src)
            var one = device_view[Self.W](ctx, optimality_at, 1)
            var behind = device_view[Self.W](ctx, to + Self.EACH * size, 1)
            ctx.enqueue_copy(dst_buf=behind, src_buf=one)
            _ = src^  # views: their owners outlive the next wait
            _ = dst^
            _ = one^
            _ = behind^

    # ---- the answers

    def answers_at(mut self, x_at: Int) raises:
        """Before `put` and `hessian`: the states and the model's words at the unknowns at x_at. Queued behind the integration, if one is made."""
        self.evaluate(x_at)
        var values = self._at(_B_V)
        self._values(x_at, values)

    def put[WHICH: Int](mut self, x_at: Int, address: Int, count: Int, there: Bool) raises:
        """Answer WHICH (shooting_cells.mojo SA_*), `count` words, at the unknowns at x_at into the RESULT's words at `address`: the device's
        (`there`), published, or the host's, which hold them after the caller's next wait. Queued."""
        if count == 0:
            return
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var h_at = Int(self.h.unsafe_ptr())
            var y0 = self._at(_B_Y0)
            var states = self._at(_B_STATES)
            var seen = self._at(_B_SEEN)
            var values = self._at(_B_V)
            var y = self._at(_B_Y)
            var w = self._at(_B_W)
            var l = self._at(_B_L)

            def one(e: Int) {imm h_at, imm x_at, imm y0, imm states, imm seen, imm values, imm y, imm w, imm l, imm address}:
                word_at[Self.W](address)[unsafe_offset=e] = shoot_answer_cell[WHICH, Self.W](lsq_ints_at(h_at), word_at[Self.W](x_at), word_at[Self.W](y0), word_at[Self.W](states), word_at[Self.W](seen),
                                                                            word_at[Self.W](values), word_at[Self.W](y), word_at[Self.W](w), word_at[Self.W](l), e)

            host_items(one, count, count)
        else:
            var ctx = _opt_ctx()
            var x = device_view[Self.W](ctx, x_at, Int(self.h[SH_X]))
            var dh = self.held_h[0].copy()
            var y0 = self.held[_B_Y0].copy()
            var states = self.held[_B_STATES].copy()
            var values = self.held[_B_V].copy()
            var y = self.held[_B_Y].copy()
            var w = self.held[_B_W].copy()
            var l = self.held[_B_L].copy()
            var seen = self.held[_B_SEEN].copy()
            var dst = self._answer_words(ctx, address, count, there)
            ctx.enqueue_function[shoot_answer_kernel[WHICH, Self.W]](
                _raw_ints(dh), _raw(x), _raw(y0), _raw(states), _raw(seen), _raw(values), _raw(y), _raw(w), _raw(l), _raw(dst), Int64(count),
                grid_dim=(_grid(count), 1, 1), block_dim=(OPT_TPB, 1, 1))
            self._answer_lands(ctx, dst, address, count, there)
            _ = x^  # a view: its owner outlives the next wait; and this value's own buffers
            _ = dh^
            _ = y0^
            _ = states^
            _ = seen^
            _ = values^
            _ = y^
            _ = w^
            _ = l^
            _ = dst^

    def _answer_words(self, ctx: DeviceContext, address: Int, count: Int, there: Bool) raises -> DeviceBuffer[Self.W]:
        if there:
            return device_view[Self.W](ctx, address, count)
        return ctx.enqueue_create_buffer[Self.W](count)

    def _answer_lands(mut self, ctx: DeviceContext, mut words: DeviceBuffer[Self.W], address: Int, count: Int, there: Bool) raises:
        """The end of an answer: published where it stays, or its copy home queued, its words held to `close`."""
        if there:
            publish_words(ctx, address, count, stepper_dtype[Self.W]())
            return
        ctx.enqueue_copy(dst_ptr=word_at[Self.W](address), src_buf=words)
        self.rooms.append(words.copy())

    def hessian(mut self, x_at: Int, values: Int, y: Int, w: Int, multipliers: Int, gaps: Int, constrained: Bool, address: Int, there: Bool) raises:
        """Of a model of depth 2: the (X, X) second derivative at the unknowns at x_at (shooting_cells.mojo `shoot_hessian_cell`) into the
        RESULT's words at `address`, as `put`. The model's words there, the data's side and the `gaps` multipliers are the other model's, by
        address on this library's column. Queued."""
        self.evaluate(x_at)
        var size = Int(self.h[SH_X])
        var words = size * size
        var total = self.data + gaps
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var h_at = Int(self.h.unsafe_ptr())
            var states = self._at(_B_STATES)
            var seen = self._at(_B_SEEN)

            def one(t: Int) {imm h_at, imm states, imm seen, imm values, imm y, imm w, imm multipliers, imm constrained, imm address}:
                word_at[Self.W](address)[unsafe_offset=t] = shoot_hessian_cell(lsq_ints_at(h_at), word_at[Self.W](states), word_at[Self.W](seen), word_at[Self.W](values), word_at[Self.W](y),
                                                                      word_at[Self.W](w), word_at[Self.W](multipliers), constrained, t)

            host_items(one, words, words * total)
        else:
            var ctx = _opt_ctx()
            var dh = self.held_h[0].copy()
            var states = self.held[_B_STATES].copy()
            var seen = self.held[_B_SEEN].copy()
            var v = device_view[Self.W](ctx, values, total)
            var dy = device_view[Self.W](ctx, y, total)
            var dw = device_view[Self.W](ctx, w, total)
            var l = device_view[Self.W](ctx, multipliers, max(gaps, 1))
            var dst = self._answer_words(ctx, address, words, there)
            ctx.enqueue_function[shoot_hessian_kernel[Self.W]](
                _raw_ints(dh), _raw(states), _raw(seen), _raw(v), _raw(dy), _raw(dw), _raw(l), _raw(dst), Int32(1 if constrained else 0), Int64(words),
                grid_dim=(_grid(words), 1, 1), block_dim=(OPT_TPB, 1, 1))
            self._answer_lands(ctx, dst, address, words, there)
            _ = dh^  # this value's own, and views: the other model outlives the next wait
            _ = states^
            _ = seen^
            _ = v^
            _ = dy^
            _ = dw^
            _ = l^
            _ = dst^

    def second_at(mut self, mut description: Int, mut seen: Int) raises -> Int:
        """Of a model of depth 2, behind `evaluate`: the addresses of its states, of its description and of what is observed of them, for a solve with
        the second derivative (optimize/shooting_hessian.mojo)."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            description = Int(self.h.unsafe_ptr())
        else:
            var ints = self.held_h[0].copy()
            description = Int(ints.unsafe_ptr())
            _ = ints^  # (this value holds the buffer)
        seen = self._at(_B_SEEN)
        return self._at(_B_STATES)

    def values_at(mut self) raises -> Int:
        """Where `answers_at` and `gap` leave the model's words."""
        return self._at(_B_V)

    def multipliers_at(mut self) raises -> Int:
        return self._at(_B_L)

    def close(mut self) raises:
        """The device words let go and the queue drained."""
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            self.held = List[DeviceBuffer[Self.W]]()
            self.held_h = List[DeviceBuffer[DType.int32]]()
            self.rooms = List[DeviceBuffer[Self.W]]()
            _opt_ctx().synchronize()
