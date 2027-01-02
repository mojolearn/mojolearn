# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SYSTEM WITH THE SECOND DERIVATIVE OF A MULTIPLE-SHOOTING FIT'S COST, WHICH IS NEVER MADE AS A MATRIX (integrate.multiple_shooting's hess_rhs, and the
backward of a fit: optimize/rules_shooting.mojo): hess x = b in words and work that grow as the segments do.

hess is a sum over the segments of what each one's residuals have (optimize/shooting_cells.mojo `shoot_hessian_term`), in its own start, the next one's and
args: a symmetric SHARE of (2 n + p) numbers a side. At a least cost their sum is positive definite over the unknowns that are free, and optimize/lsq_chain.mojo
eliminates the segments by pairs (`solve_square`). An unknown that is held is 0 in x. The shares stand behind the solve, so hess x is made from them for
every unknown, the held ones too: what a held value's own gradient needs.

LAUNCHES: the shares, b and what is held, the elimination's, and one each for x, hess x, and jac x. What comes home of a call whose arrays lie on the device is
one flag: whether every number of x is finite. No allocation but this value's words, once a call. State: none. UNSAFE MEMORY OPERATIONS: the addresses of
this value's and the models' own words, and of the caller's arrays, each alive to the caller's wait (`HessianSolve` is held to it)."""
from max.gpu.host import DeviceBuffer
from std.memory import ArcPointer
from checks.numerics import _nd_inf
from core.host_column import host_items
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from optimize.linalg_body import PF, PI, opt_abs
from optimize.lsq_cells import lsq_at, lsq_ints_at
from optimize.lsq_chain import CH_E, CH_TRIANGLE, CH_X, ChainFactor
from optimize.lsq_chain_cells import chain_square_times
from optimize.lsq_device import LSQ_TPB, _ctx, _gid, _grid, _up
from optimize.shooting_cells import SH_X, sh, shoot_hessian_term, shoot_state, shoot_trajectory
from optimize.shooting_chain_cells import shoot_chain, shoot_chain_unknown, shoot_chain_word, shoot_segment_row, shoot_segment_seen
from optimize.shooting_model import ShootingModel
from optimize.simplex_body import VF


# ---------------------------------------------------------------- the cells


@always_inline
def _slot_unknown(h: PI, g: Int, k: Int, slot: Int) -> Int:
    """The unknown in place `slot` of a share of segment g, the k-th of its trajectory: its start, the next one's, args. Negative: none."""
    var s = shoot_chain(h)
    if slot >= 2 * s.n:
        return slot - 2 * s.n
    if slot >= s.n:
        return shoot_state(h, g + 1, slot - s.n) if k < s.S - 1 else -1
    return shoot_state(h, g, slot)


@always_inline
def shoot_share_cell(h: PI, states: PF, seen: PF, values: PF, y: PF, w: PF, b: PF, t: Int) -> Float32:
    """Word t of the segments' shares [second derivative | b] (optimize/lsq_chain_cells.mojo), above the diagonal: an unknown's b in the one share that has
    it as its own start, args' in the first."""
    var s = shoot_chain(h)
    var wide = s.wide()
    var g = t // s.triangle()
    var i = (t - g * s.triangle()) // wide
    var c = t - g * s.triangle() - i * wide
    if c < i or i == wide - 1:
        return Float32(0)
    var k = g
    var trajectory = shoot_trajectory(h, k)
    var first = _slot_unknown(h, g, k, i)
    if first < 0:
        return Float32(0)
    if c == wide - 1:
        var own = i < s.n or (i >= 2 * s.n and g == 0)
        return b[unsafe_offset=first] if own else Float32(0)
    var second = _slot_unknown(h, g, k, c)
    if second < 0:
        return Float32(0)
    var acc = Float32(0)
    for row in range(shoot_segment_seen(h, k) + (s.n if k < s.S - 1 else 0)):  # the segment's residuals
        acc = shoot_hessian_term(h, states, seen, values, y, w, shoot_segment_row(h, trajectory, k, row), first, second, acc)
    return acc


@always_inline
def shoot_holds_cell(h: PI, held: PF, any: Bool, dst: PF, t: Int):
    """Word t of what is held, in the chain's order: a given first state, and the unknowns that are not 0 in `held` (`any`: it was given)."""
    var a = shoot_chain_unknown(h, t)
    var holds = a < 0
    if any and a >= 0:
        holds = held[unsafe_offset=a] != Float32(0)
    dst[unsafe_offset=t] = Float32(1) if holds else Float32(0)


@always_inline
def shoot_solved_cell(h: PI, x: PF, dst: PF, flag: PI, a: Int):
    """Unknown a of the solution; 1 stored in `flag` where it is not finite (only 1 is ever stored)."""
    var v = x[unsafe_offset=shoot_chain_word(h, a)]
    dst[unsafe_offset=a] = v
    if not (opt_abs(v) < _nd_inf()):
        flag[unsafe_offset=0] = Int32(1)


@always_inline
def shoot_pushed_cell(h: PI, shares: VF, x: VF, dst: PF, a: Int):
    """Word a of hess x."""
    dst[unsafe_offset=a] = chain_square_times(shoot_chain(h), shares, x, shoot_chain_word(h, a))


# ---------------------------------------------------------------- the kernels


def shoot_share_kernel(h: PI, states: PF, seen: PF, values: PF, y: PF, w: PF, b: PF, dst: PF, words: Int64):
    var t = _gid()
    if t < Int(words):
        dst[unsafe_offset=t] = shoot_share_cell(h, states, seen, values, y, w, b, t)


def shoot_holds_kernel(h: PI, held: PF, any: Int32, dst: PF, words: Int64):
    var t = _gid()
    if t < Int(words):
        shoot_holds_cell(h, held, any != Int32(0), dst, t)


def shoot_solved_kernel(h: PI, x: PF, dst: PF, flag: PI, words: Int64):
    var a = _gid()
    if a < Int(words):
        shoot_solved_cell(h, x, dst, flag, a)


def shoot_pushed_kernel(h: PI, shares: PF, x: PF, dst: PF, words: Int64):
    var a = _gid()
    if a < Int(words):
        shoot_pushed_cell(h, shares, x, dst, a)


# ---------------------------------------------------------------- one system


struct HessianAsk(ImplicitlyCopyable, Movable):
    """The call's right-hand side and what it holds, each an address (0: not given) and whether it is the device's."""

    var b: Int
    var b_there: Bool
    var held: Int
    var held_there: Bool

    def __init__(out self):
        self.b = 0
        self.b_there = False
        self.held = 0
        self.held_there = False


struct HessianSolve(Movable):
    """One solved system: x and hess x, a word an unknown, in the unknowns' order on this library's column. Held by the caller to its next wait, after
    which `bad` says whether the matrix was not positive definite."""

    var chain: ChainFactor
    var held: List[DeviceBuffer[DType.float32]]  # x, hess x, and the caller's two as they were sent up or viewed
    var words: List[List[Float32]]               # x and hess x of a CPU library
    var told: List[DeviceBuffer[DType.int32]]
    var flag: List[Int32]

    def __init__(out self, model: ArcPointer[ShootingModel], curve: ArcPointer[ShootingModel], x_at: Int, ask: HessianAsk) raises:
        """`model`: the fit's, its answers made at the unknowns at x_at (`answers_at`); `curve`: the one of second derivatives, its first states given.
        Enqueued behind the curve's integration."""
        curve[].evaluate(x_at)
        var h_at = 0
        var seen = 0
        var states = curve[].second_at(h_at, seen)
        var values = model[].values_at()
        var y = model[].side(False)
        var w = model[].side(True)
        var size = Int(model[].h[SH_X])
        var shape = shoot_chain(lsq_ints_at(Int(model[].h.unsafe_ptr())))
        self.chain = ChainFactor(shape, True)
        self.held = List[DeviceBuffer[DType.float32]]()
        self.words = List[List[Float32]]()
        self.told = List[DeviceBuffer[DType.int32]]()
        self.flag = List[Int32](length=1, fill=Int32(0))
        var words = shape.nodes() * shape.triangle()
        var unknowns = shape.unknowns()
        var any = ask.held != 0
        var shares = self.chain.words_at(CH_TRIANGLE)
        var holds = self.chain.words_at(CH_E)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var b = ask.b
            var given = ask.held if any else ask.b  # (an array that is not given has a stand-in, never read)

            def share(t: Int) {imm h_at, imm states, imm seen, imm values, imm y, imm w, imm b, imm shares}:
                lsq_at(shares)[unsafe_offset=t] = shoot_share_cell(lsq_ints_at(h_at), lsq_at(states), lsq_at(seen), lsq_at(values), lsq_at(y), lsq_at(w),
                                                                   lsq_at(b), t)

            host_items(share, words, 64 * words)

            def holding(t: Int) {imm h_at, imm given, imm any, imm holds}:
                shoot_holds_cell(lsq_ints_at(h_at), lsq_at(given), any, lsq_at(holds), t)

            host_items(holding, unknowns, 8 * unknowns)
            self.chain.solve_square()
            self.words.append(List[Float32](length=size, fill=Float32(0)))
            self.words.append(List[Float32](length=size, fill=Float32(0)))
            var solution = self.chain.words_at(CH_X)
            var x_to = Int(self.words[0].unsafe_ptr())
            var pushed_to = Int(self.words[1].unsafe_ptr())
            var flag = Int(self.flag.unsafe_ptr())

            def solved(a: Int) {imm h_at, imm solution, imm x_to, imm flag}:
                shoot_solved_cell(lsq_ints_at(h_at), lsq_at(solution), lsq_at(x_to), lsq_ints_at(flag), a)

            host_items(solved, size, 8 * size)

            def pushed(a: Int) {imm h_at, imm shares, imm solution, imm pushed_to}:
                shoot_pushed_cell(lsq_ints_at(h_at), lsq_at(shares), lsq_at(solution), lsq_at(pushed_to), a)

            host_items(pushed, size, 2 * words)
            _ = len(self.words[0])  # written through their addresses above
            _ = len(self.words[1])
            _ = len(self.flag)
        else:
            var ctx = _ctx()
            var b = _up(ctx, ask.b, size, ask.b_there)
            var given = _up(ctx, ask.held, size if any else 0, ask.held_there)
            ctx.enqueue_function[shoot_share_kernel](
                lsq_ints_at(h_at), lsq_at(states), lsq_at(seen), lsq_at(values), lsq_at(y), lsq_at(w), lsq_at(Int(b.unsafe_ptr())), lsq_at(shares),
                Int64(words), grid_dim=(_grid(words), 1, 1), block_dim=(LSQ_TPB, 1, 1))
            ctx.enqueue_function[shoot_holds_kernel](
                lsq_ints_at(h_at), lsq_at(Int(given.unsafe_ptr())), Int32(1 if any else 0), lsq_at(holds), Int64(unknowns),
                grid_dim=(_grid(unknowns), 1, 1), block_dim=(LSQ_TPB, 1, 1))
            self.chain.solve_square()
            var solution = self.chain.words_at(CH_X)
            var x = ctx.enqueue_create_buffer[DType.float32](size)
            var pushed = ctx.enqueue_create_buffer[DType.float32](size)
            var flag = ctx.enqueue_create_buffer[DType.int32](1)
            ctx.enqueue_memset(flag, Int32(0))
            ctx.enqueue_function[shoot_solved_kernel](
                lsq_ints_at(h_at), lsq_at(solution), lsq_at(Int(x.unsafe_ptr())), lsq_ints_at(Int(flag.unsafe_ptr())), Int64(size),
                grid_dim=(_grid(size), 1, 1), block_dim=(LSQ_TPB, 1, 1))
            ctx.enqueue_function[shoot_pushed_kernel](
                lsq_ints_at(h_at), lsq_at(shares), lsq_at(solution), lsq_at(Int(pushed.unsafe_ptr())), Int64(size), grid_dim=(_grid(size), 1, 1),
                block_dim=(LSQ_TPB, 1, 1))
            ctx.enqueue_copy(dst_ptr=self.flag.unsafe_ptr(), src_buf=flag)
            self.held.append(x^)
            self.held.append(pushed^)
            self.held.append(b^)
            self.held.append(given^)
            self.told.append(flag^)

    def words_of(mut self, which: Int) raises -> Int:
        """The address of x (0) or hess x (1)."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return Int(self.words[which].unsafe_ptr())
        else:
            var words = self.held[which].copy()
            var address = Int(words.unsafe_ptr())
            _ = words^  # (this value holds the buffer)
            return address

    def bad(self) -> Bool:
        """After the caller's wait."""
        return self.flag[0] != Int32(0)
