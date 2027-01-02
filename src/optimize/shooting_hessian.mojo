# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SYSTEM WITH THE SECOND DERIVATIVE OF A MULTIPLE-SHOOTING FIT'S COST, WHICH IS NEVER MADE AS A MATRIX (integrate.multiple_shooting's hess_rhs, and the
backward of a fit: optimize/rules_shooting.mojo): hess x = b in words and work that grow as the segments do.

hess is a sum over the segments of what each one's residuals have (optimize/shooting_cells.mojo `shoot_hessian_term`), in its own start, the next one's and
args: a symmetric SHARE of (2 n + p) numbers a side. At a least cost their sum is positive definite over the unknowns that are free, and optimize/lsq_chain.mojo
eliminates the segments by pairs (`solve_square`). An unknown that is held is 0 in x. The shares stand behind the solve, so hess x is made from them for
every unknown, the held ones too: what a held value's own gradient needs.

WITH CLOSED GAPS (continuity='constraint') the system is the saddle point's: hess x + C^T m = b and C x = 0, C the gaps' rows, m a multiplier a gap. hess is the
Lagrangian's: the observations' share and the gaps' own second derivatives weighed by the fit's multipliers, which are made here from the gradient of the
observations' cost at the unknowns themselves (they are what closes it), so they are as exact as the states are. The chain's saddle form eliminates it:
each start with the multiplier of the gap before it, a pivot that is never singular. What is left holds args and the first states, and it has to be positive
definite, which a strict least cost under the gaps has; else the call is refused. Held can be args and the first states, which that matrix is of.

LAUNCHES: the shares, b and what is held, the elimination's, and one each for x, hess x, and jac x; with closed gaps two more for their slopes and the gradient,
and two a level for the multipliers. What comes home of a call whose arrays lie on the device is two flags: whether every number of x is finite, and whether
a start was held that a gap decides. No allocation but this value's words, once a call. State: none. UNSAFE MEMORY OPERATIONS: the addresses of
this value's and the models' own words, and of the caller's arrays, each alive to the caller's wait (`HessianSolve` is held to it)."""
from max.gpu.host import DeviceBuffer
from std.memory import ArcPointer
from core.host_column import host_items
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.width_words import uabs, ueq, ult, upos_inf
from optimize.device import _up_words
from optimize.linalg_body import PI
from optimize.lsq_cells import LSQ_HAS_W, LSQ_HAS_Y, lsq_ints_at
from optimize.lsq_chain import CH_D, CH_E, CH_TIES, CH_TRIANGLE, CH_X, CH_Z, ChainFactor
from optimize.lsq_chain_cells import chain_saddle_left, chain_square_times
from optimize.lsq_device import LSQ_TPB, _ctx, _gid, _grid
from optimize.lsq_whole import whole_residual_cell
from optimize.shooting_cells import SH_X, sh, shoot_curve_cell, shoot_hessian_term, shoot_row_cell, shoot_state, shoot_trajectory
from optimize.shooting_chain_cells import shoot_chain, shoot_chain_unknown, shoot_chain_word, shoot_segment_row, shoot_segment_seen
from optimize.shooting_model import ShootingModel
from optimize.width_vectors import word_at
from pkpd.width_steps import WPtr, oa, oint, om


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
def shoot_tie_cell[W: DType](h: PI, states: WPtr[W], seen: WPtr[W], t: Int) -> Scalar[W]:
    """Word t of the ties: the slopes of the end of segment g in its own start and in args; 0 of a trajectory's last segment, which ends at no other."""
    var s = shoot_chain(h)
    var g = t // s.tie()
    var i = (t - g * s.tie()) // (s.n + s.p)
    var slot = t - g * s.tie() - i * (s.n + s.p)
    var k = g
    var trajectory = shoot_trajectory(h, k)
    if k == s.S - 1:
        return oint[W](0)
    return shoot_row_cell(h, states, seen, shoot_segment_row(h, trajectory, k, shoot_segment_seen(h, k) + i), slot)


@always_inline
def shoot_pull_cell[W: DType](h: PI, states: WPtr[W], seen: WPtr[W], values: WPtr[W], y: WPtr[W], w: WPtr[W], t: Int) -> Scalar[W]:
    """Word t, in the chain's order, of the gradient of the observations' cost in a segment's start, from its own observations; args' are 0, unread."""
    var s = shoot_chain(h)
    if t < s.p:
        return oint[W](0)
    var g = (t - s.p) // s.n
    var i = t - s.p - g * s.n
    var k = g
    var trajectory = shoot_trajectory(h, k)
    var acc = oint[W](0)
    for row in range(shoot_segment_seen(h, k)):  # the segment's observations
        var e = shoot_segment_row(h, trajectory, k, row)
        var pull = om(w[unsafe_offset=e], whole_residual_cell(values[unsafe_offset=e], e, y, w, LSQ_HAS_Y | LSQ_HAS_W))
        acc = oa(acc, om(shoot_row_cell(h, states, seen, e, i), pull))
    return acc


@always_inline
def shoot_share_cell[W: DType](h: PI, states: WPtr[W], seen: WPtr[W], values: WPtr[W], y: WPtr[W], w: WPtr[W], b: WPtr[W], tied: Bool, pulls: WPtr[W], t: Int) -> Scalar[W]:
    """Word t of the segments' shares [second derivative | b] (optimize/lsq_chain_cells.mojo), above the diagonal: an unknown's b in the one share that has
    it as its own start, args' in the first. `tied`: the gaps are closed: they have their multipliers' share alone (`pulls`, in the chain's order, a tie's
    at the node it ends at), and the next start has nothing here."""
    var s = shoot_chain(h)
    var wide = s.wide()
    var g = t // s.triangle()
    var i = (t - g * s.triangle()) // wide
    var c = t - g * s.triangle() - i * wide
    if c < i or i == wide - 1:
        return oint[W](0)
    var k = g
    var trajectory = shoot_trajectory(h, k)
    var first = _slot_unknown(h, g, k, i)
    if first < 0:
        return oint[W](0)
    if c == wide - 1:
        var own = i < s.n or (i >= 2 * s.n and g == 0)
        return b[unsafe_offset=first] if own else oint[W](0)
    var second = _slot_unknown(h, g, k, c)
    if second < 0 or (tied and ((i >= s.n and i < 2 * s.n) or (c >= s.n and c < 2 * s.n))):
        return oint[W](0)
    var data = shoot_segment_seen(h, k)
    var gaps = s.n if k < s.S - 1 else 0
    var acc = oint[W](0)
    for row in range(data + (0 if tied else gaps)):  # the segment's residuals
        acc = shoot_hessian_term(h, states, seen, values, y, w, shoot_segment_row(h, trajectory, k, row), first, second, acc)
    for r in range(gaps if tied else 0):  # the gap's components
        var pull = pulls[unsafe_offset=s.p + (g + 1) * s.n + r]
        acc = oa(acc, om(pull, shoot_curve_cell(h, states, seen, shoot_segment_row(h, trajectory, k, data + r), first, second)))
    return acc


@always_inline
def shoot_holds_cell[W: DType](h: PI, held: WPtr[W], any: Bool, dst: WPtr[W], t: Int):
    """Word t of what is held, in the chain's order: a given first state, and the unknowns that are not 0 in `held` (`any`: it was given)."""
    var a = shoot_chain_unknown(h, t)
    var holds = a < 0
    if any and a >= 0:
        holds = not ueq(held[unsafe_offset=a], oint[W](0))
    dst[unsafe_offset=t] = oint[W](1) if holds else oint[W](0)


@always_inline
def shoot_solved_cell[W: DType](h: PI, x: WPtr[W], holds: WPtr[W], tied: Bool, dst: WPtr[W], flags: PI, a: Int):
    """Unknown a of the solution; 1 stored in the first of `flags` where it is not finite, in the second where a start that a gap decides was to be held (only
    1 is ever stored)."""
    var at = shoot_chain_word(h, a)
    var v = x[unsafe_offset=at]
    dst[unsafe_offset=a] = v
    if not ult(uabs(v), upos_inf[W]()):
        flags[unsafe_offset=0] = Int32(1)
    if tied and not _is_root(h, at) and not ueq(holds[unsafe_offset=at], oint[W](0)):
        flags[unsafe_offset=1] = Int32(1)


@always_inline
def _is_root(h: PI, at: Int) -> Bool:
    """Whether word `at` of the chain's order is one of args or of a trajectory's first state."""
    var s = shoot_chain(h)
    return at < s.p or ((at - s.p) // s.n) % s.S == 0


@always_inline
def shoot_pushed_cell[W: DType](h: PI, shares: WPtr[W], x: WPtr[W], b: WPtr[W], tied: Bool, dst: WPtr[W], a: Int):
    """Word a of hess x, and, `tied`, of the multipliers' part with it: b itself, but for what an unknown that is held leaves over."""
    var at = shoot_chain_word(h, a)
    if not tied:
        dst[unsafe_offset=a] = chain_square_times[W](shoot_chain(h), shares, x, at)
    elif _is_root(h, at):
        dst[unsafe_offset=a] = oa(b[unsafe_offset=a], chain_saddle_left[W](shoot_chain(h), shares, x, at))
    else:
        dst[unsafe_offset=a] = b[unsafe_offset=a]


# ---------------------------------------------------------------- the kernels


def shoot_tie_kernel[W: DType](h: PI, states: WPtr[W], seen: WPtr[W], dst: WPtr[W], words: Int64):
    var t = _gid()
    if t < Int(words):
        dst[unsafe_offset=t] = shoot_tie_cell(h, states, seen, t)


def shoot_pull_kernel[W: DType](h: PI, states: WPtr[W], seen: WPtr[W], values: WPtr[W], y: WPtr[W], w: WPtr[W], dst: WPtr[W], words: Int64):
    var t = _gid()
    if t < Int(words):
        dst[unsafe_offset=t] = shoot_pull_cell(h, states, seen, values, y, w, t)


def shoot_share_kernel[W: DType](h: PI, states: WPtr[W], seen: WPtr[W], values: WPtr[W], y: WPtr[W], w: WPtr[W], b: WPtr[W], tied: Int32, pulls: WPtr[W], dst: WPtr[W], words: Int64):
    var t = _gid()
    if t < Int(words):
        dst[unsafe_offset=t] = shoot_share_cell(h, states, seen, values, y, w, b, tied != Int32(0), pulls, t)


def shoot_holds_kernel[W: DType](h: PI, held: WPtr[W], any: Int32, dst: WPtr[W], words: Int64):
    var t = _gid()
    if t < Int(words):
        shoot_holds_cell(h, held, any != Int32(0), dst, t)


def shoot_solved_kernel[W: DType](h: PI, x: WPtr[W], holds: WPtr[W], tied: Int32, dst: WPtr[W], flags: PI, words: Int64):
    var a = _gid()
    if a < Int(words):
        shoot_solved_cell(h, x, holds, tied != Int32(0), dst, flags, a)


def shoot_pushed_kernel[W: DType](h: PI, shares: WPtr[W], x: WPtr[W], b: WPtr[W], tied: Int32, dst: WPtr[W], words: Int64):
    var a = _gid()
    if a < Int(words):
        shoot_pushed_cell(h, shares, x, b, tied != Int32(0), dst, a)


# ---------------------------------------------------------------- one system


struct HessianAsk(ImplicitlyCopyable, Movable):
    """The call's right-hand side and what it holds, each an address (0: not given) and whether it is the device's."""

    var b: Int
    var b_there: Bool
    var held: Int
    var held_there: Bool
    var tied: Bool         # the gaps are closed: the saddle form

    def __init__(out self):
        self.tied = False
        self.b = 0
        self.b_there = False
        self.held = 0
        self.held_there = False


struct HessianSolve[W: DType](Movable):
    """One solved system: x and hess x, a word an unknown, in the unknowns' order on this library's column. Held by the caller to its next wait, after
    which `bad` says whether the matrix was not positive definite. W: the fit's word."""

    var chain: ChainFactor[Self.W]
    var held: List[DeviceBuffer[Self.W]]  # x, hess x, and the caller's two as they were sent up or viewed
    var words: List[List[Scalar[Self.W]]]               # x and hess x of a CPU library
    var told: List[DeviceBuffer[DType.int32]]
    var flag: List[Int32]

    def __init__(out self, model: ArcPointer[ShootingModel[Self.W]], curve: ArcPointer[ShootingModel[Self.W]], x_at: Int, ask: HessianAsk) raises:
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
        var tied = ask.tied
        self.chain = ChainFactor[Self.W](shape, True, tied)
        self.held = List[DeviceBuffer[Self.W]]()
        self.words = List[List[Scalar[Self.W]]]()
        self.told = List[DeviceBuffer[DType.int32]]()
        self.flag = List[Int32](length=2, fill=Int32(0))
        var words = shape.nodes() * shape.triangle()
        var unknowns = shape.unknowns()
        var any = ask.held != 0
        var shares = self.chain.words_at(CH_TRIANGLE)
        var holds = self.chain.words_at(CH_E)
        var pulls = self.chain.words_at(CH_Z)
        if tied:
            self._tie(h_at, states, seen, values, y, w)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var b = ask.b
            var given = ask.held if any else ask.b  # (an array that is not given has a stand-in, never read)

            def share(t: Int) {imm h_at, imm states, imm seen, imm values, imm y, imm w, imm b, imm tied, imm pulls, imm shares}:
                word_at[Self.W](shares)[unsafe_offset=t] = shoot_share_cell(lsq_ints_at(h_at), word_at[Self.W](states), word_at[Self.W](seen), word_at[Self.W](values), word_at[Self.W](y), word_at[Self.W](w),
                                                                   word_at[Self.W](b), tied, word_at[Self.W](pulls), t)

            host_items(share, words, 64 * words)

            def holding(t: Int) {imm h_at, imm given, imm any, imm holds}:
                shoot_holds_cell(lsq_ints_at(h_at), word_at[Self.W](given), any, word_at[Self.W](holds), t)

            host_items(holding, unknowns, 8 * unknowns)
            self._eliminate(tied)
            self.words.append(List[Scalar[Self.W]](length=size, fill=oint[Self.W](0)))
            self.words.append(List[Scalar[Self.W]](length=size, fill=oint[Self.W](0)))
            var solution = self.chain.words_at(CH_X)
            var x_to = Int(self.words[0].unsafe_ptr())
            var pushed_to = Int(self.words[1].unsafe_ptr())
            var flag = Int(self.flag.unsafe_ptr())

            def solved(a: Int) {imm h_at, imm solution, imm holds, imm tied, imm x_to, imm flag}:
                shoot_solved_cell(lsq_ints_at(h_at), word_at[Self.W](solution), word_at[Self.W](holds), tied, word_at[Self.W](x_to), lsq_ints_at(flag), a)

            host_items(solved, size, 8 * size)

            def pushed(a: Int) {imm h_at, imm shares, imm solution, imm b, imm tied, imm pushed_to}:
                shoot_pushed_cell(lsq_ints_at(h_at), word_at[Self.W](shares), word_at[Self.W](solution), word_at[Self.W](b), tied, word_at[Self.W](pushed_to), a)

            host_items(pushed, size, 2 * words)
            _ = len(self.words[0])  # written through their addresses above
            _ = len(self.words[1])
            _ = len(self.flag)
        else:
            var ctx = _ctx()
            var b = _up_words[Self.W](ctx, ask.b, size, ask.b_there)
            var given = _up_words[Self.W](ctx, ask.held, size if any else 0, ask.held_there)
            ctx.enqueue_function[shoot_share_kernel[Self.W]](
                lsq_ints_at(h_at), word_at[Self.W](states), word_at[Self.W](seen), word_at[Self.W](values), word_at[Self.W](y), word_at[Self.W](w), word_at[Self.W](Int(b.unsafe_ptr())),
                Int32(1 if tied else 0), word_at[Self.W](pulls), word_at[Self.W](shares), Int64(words), grid_dim=(_grid(words), 1, 1), block_dim=(LSQ_TPB, 1, 1))
            ctx.enqueue_function[shoot_holds_kernel[Self.W]](
                lsq_ints_at(h_at), word_at[Self.W](Int(given.unsafe_ptr())), Int32(1 if any else 0), word_at[Self.W](holds), Int64(unknowns),
                grid_dim=(_grid(unknowns), 1, 1), block_dim=(LSQ_TPB, 1, 1))
            self._eliminate(tied)
            var solution = self.chain.words_at(CH_X)
            var x = ctx.enqueue_create_buffer[Self.W](size)
            var pushed = ctx.enqueue_create_buffer[Self.W](size)
            var flag = ctx.enqueue_create_buffer[DType.int32](2)
            ctx.enqueue_memset(flag, Int32(0))
            ctx.enqueue_function[shoot_solved_kernel[Self.W]](
                lsq_ints_at(h_at), word_at[Self.W](solution), word_at[Self.W](holds), Int32(1 if tied else 0), word_at[Self.W](Int(x.unsafe_ptr())), lsq_ints_at(Int(flag.unsafe_ptr())), Int64(size),
                grid_dim=(_grid(size), 1, 1), block_dim=(LSQ_TPB, 1, 1))
            ctx.enqueue_function[shoot_pushed_kernel[Self.W]](
                lsq_ints_at(h_at), word_at[Self.W](shares), word_at[Self.W](solution), word_at[Self.W](Int(b.unsafe_ptr())), Int32(1 if tied else 0), word_at[Self.W](Int(pushed.unsafe_ptr())),
                Int64(size), grid_dim=(_grid(size), 1, 1), block_dim=(LSQ_TPB, 1, 1))
            ctx.enqueue_copy(dst_ptr=self.flag.unsafe_ptr(), src_buf=flag)
            self.held.append(x^)
            self.held.append(pushed^)
            self.held.append(b^)
            self.held.append(given^)
            self.told.append(flag^)

    def _eliminate(mut self, tied: Bool) raises:
        if tied:
            self.chain.solve_saddle()
        else:
            self.chain.solve_square()

    def _tie(mut self, h_at: Int, states: Int, seen: Int, values: Int, y: Int, w: Int) raises:
        """The gaps' slopes and the observations' gradient, and from them the gaps' multipliers (module note WITH CLOSED GAPS). Enqueued."""
        var ties = self.chain.words_at(CH_TIES)
        var slopes = self.chain.words_at(CH_D)
        var words = self.chain.s.nodes() * self.chain.s.tie()
        var unknowns = self.chain.s.unknowns()
        comptime if MEMBER_ROUTE_COLUMN_HOST:

            def tie(t: Int) {imm h_at, imm states, imm seen, imm ties}:
                word_at[Self.W](ties)[unsafe_offset=t] = shoot_tie_cell(lsq_ints_at(h_at), word_at[Self.W](states), word_at[Self.W](seen), t)

            host_items(tie, words, 16 * words)

            def pull(t: Int) {imm h_at, imm states, imm seen, imm values, imm y, imm w, imm slopes}:
                word_at[Self.W](slopes)[unsafe_offset=t] = shoot_pull_cell(lsq_ints_at(h_at), word_at[Self.W](states), word_at[Self.W](seen), word_at[Self.W](values), word_at[Self.W](y), word_at[Self.W](w), t)

            host_items(pull, unknowns, 64 * unknowns)
        else:
            var ctx = _ctx()
            ctx.enqueue_function[shoot_tie_kernel[Self.W]](lsq_ints_at(h_at), word_at[Self.W](states), word_at[Self.W](seen), word_at[Self.W](ties), Int64(words),
                                                   grid_dim=(_grid(words), 1, 1), block_dim=(LSQ_TPB, 1, 1))
            ctx.enqueue_function[shoot_pull_kernel[Self.W]](
                lsq_ints_at(h_at), word_at[Self.W](states), word_at[Self.W](seen), word_at[Self.W](values), word_at[Self.W](y), word_at[Self.W](w), word_at[Self.W](slopes), Int64(unknowns),
                grid_dim=(_grid(unknowns), 1, 1), block_dim=(LSQ_TPB, 1, 1))
        self.chain.multipliers()

    def misheld(self) -> Bool:
        """After the caller's wait: a start that a gap decides was to be held."""
        return self.flag[1] != Int32(0)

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
