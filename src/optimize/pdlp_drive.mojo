# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE LARGE PROBLEM OF 'pdlp' ON MANY DEVICE THREADS (lane w1006, 2026-12-28; docs/plans/OPEN_WORK_0.9.2.md E3): the
driver of the primal-dual hybrid gradient method for a problem above THE COST RULE (optimize/lp_body.mojo
`opt_pdlp_spreads`). Below it a problem is one device thread's (optimize/device.mojo); here every STAGE of the body
(optimize/lp_body.mojo `pd_cell[S]`) is one launch with a thread a cell, queued in the order the body runs them (each
method below names the body function it mirrors), so the words are the ones the one-thread kernels and the host column
write: the same terms in the same fold order.

NO STEP ON THE HOST. The host queues launches and reads three state words (the iterations counted, whether the run goes
on, whether a restart is due) after each check, or after PD_POLL iterations where the checks are further apart. Every
value of the solve stays on the device; every decision is made by a cell.

LAUNCHES AND READS. A step tried, accepted or rejected, is four launches: the partial sums of K'y, the primal step,
the partial sums of K xbar and K Dx, the dual step (a thread a row, as the constant step's was). THE ADAPTIVE STEP
(lane w1038) adds none and no read: a row of the dual step writes its two terms of the movement, cells added to the
next step's first launch fold them a chunk each, every cell of its second launch takes the decision from those sums
and the last cell of its third writes it (optimize/lp_body.mojo THE MOVEMENT'S THREE SUMS). So the step is judged on
the device and the host never learns of a rejection between two reads: a rejected step is one of the steps it
queued. A check is six more (the last step is judged first: the chunks, then one launch of one cell) and one read; a
restart three. At the default 64 steps between checks that is 4.1 launches a step and one read every 64, as with the
constant step this method had (a check was four).

NO LAUNCH WITHOUT A BOUND. A cell reads at most `pd_span` words, about the square root of the program's size; a stage
whose cells together read more than OPT_WS_WORDS is cut into consecutive launches over ranges of its cells: the range
decides which launch runs a cell, never what it computes.

WAS EVERY LAUNCH RUN. macOS can cut the work of a shared GPU without a word (x_linear/witness.mojo). The last cell of
each iteration counts it; the host compares the count with what it queued at every read and raises where they differ
(optimize/words.mojo `opt_lp_lost`).

A LEAF. This file imports the body, the family's words and the floor. The portfolios' minimum CVaR
(portfolio/device.mojo) loads its own program into `PdDrive.words` and runs the same `solve`.

UNSAFE MEMORY OPERATIONS: each device buffer's pointer, taken once from the buffer its holder names past the wait, and
the home list's for the copy that fills it."""
from std.math import ceildiv
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from optimize.linalg_body import PF, PI
from optimize.lp_body import (
    LpLayout, PA_PART, PA_ROW, PA_X, PD_AVERAGE, PD_BEGIN, PD_DECIDE, PD_DISTANCE, PD_FIRST, PD_KKT_PART, PD_KKT_SUM,
    PD_MOVE, PD_NORM_PART, PD_NORM_SUM, PD_RESTART, PD_RUIZ_APPLY, PD_RUIZ_FACTOR, PD_RUIZ_PART, PD_START, PD_STEP,
    PD_WEIGHT, PD_X, PD_X_PART, PD_Y, PD_Y_PART, PS_ITERS, PS_READ, PS_RESTART, PS_RUN, opt_pdlp_spread_scratch,
    pd_answer_cell,
    pd_answer_count, pd_cell, pd_checks_at, pd_count, pd_layout_of, pd_load_column, pd_load_row, pd_open_state, pd_slice,
    pd_span,
)
from optimize.simplex_body import LpWords, VF, VI
from optimize.words import (
    LI_LEN, LW_SAEQ, LW_SAUB, LW_SBEQ, LW_SBUB, LW_SC, LW_SL, LW_SU, OPT_WS_WORDS, opt_lp_lost,
)

#: threads a block of a launch
comptime PD_TPB = 64
#: the iterations queued between two reads of the state where no check falls
comptime PD_POLL = 64


from core.launch_words import launch_tid as _gid


@always_inline
def _grid(n: Int) -> Int:
    return ceildiv(max(n, 1), PD_TPB)


# ---------------------------------------------------------------------------------------------------- kernels


def pd_stage_kernel[S: Int, DIAG: Bool](ws: PF, n: Int32, m: Int32, mub: Int32, tail: Int32, arg: Int32, first_in: Int64,
                                        count_in: Int64):
    """Cell first + t of the body's stage S on thread t. `tail`, DIAG: the body's A DIAGONAL TAIL."""
    var t = _gid()
    if t >= Int(count_in):
        return
    pd_cell[S, True, DIAG](LpLayout(Int(n), Int(m), Int(mub), Int(tail)), ws, Int(arg), Int(first_in) + t)


def pd_load_kernel(c: PF, aub: PF, bub: PF, aeq: PF, beq: PF, lb: PF, ub: PF, pw: PI, pf: PF, ws: PF, bidx_in: Int64,
                   count_in: Int64):
    """Problem bidx's arrays into its words, the body's own cells: thread t < m a row, the next n a variable, the last
    the state."""
    var t = _gid()
    if t >= Int(count_in):
        return
    var bidx = Int(bidx_in)
    var L = pd_layout_of(pw)
    if t < L.m:
        pd_load_row(L, ws, t, pd_slice(aub, pw, bidx, LW_SAUB), pd_slice(bub, pw, bidx, LW_SBUB),
                    pd_slice(aeq, pw, bidx, LW_SAEQ), pd_slice(beq, pw, bidx, LW_SBEQ))
    elif t < L.m + L.n:
        pd_load_column(L, ws, t - L.m, pd_slice(c, pw, bidx, LW_SC), pd_slice(lb, pw, bidx, LW_SL),
                       pd_slice(ub, pw, bidx, LW_SU))
    else:
        pd_open_state(L, ws, pw, pf)


def pd_answer_kernel[S: Int](c: PF, aub: PF, bub: PF, aeq: PF, beq: PF, xo: PF, dual: PF, info: PF, pw: PI, ws: PF,
                             bidx_in: Int64, first_in: Int64, count_in: Int64):
    """Cell first + t of the answer's stage S on thread t (`opt_pdlp_close`'s own cells)."""
    var t = _gid()
    if t >= Int(count_in):
        return
    var bidx = Int(bidx_in)
    var L = pd_layout_of(pw)
    pd_answer_cell[S, True](
        L, ws, Int(first_in) + t, pd_slice(c, pw, bidx, LW_SC), pd_slice(aub, pw, bidx, LW_SAUB),
        pd_slice(bub, pw, bidx, LW_SBUB), pd_slice(aeq, pw, bidx, LW_SAEQ), pd_slice(beq, pw, bidx, LW_SBEQ),
        VF(xo).words_from(bidx * L.n), VF(dual).words_from(bidx * 2 * L.m), VF(info).words_from(bidx * LI_LEN))


# ---------------------------------------------------------------------------------------------------- the driver


@always_inline
def _held[D: DType](mut buffer: DeviceBuffer[D]) -> LpWords[D]:
    """A buffer's words for the launches; the buffer's holder names it past the last wait."""
    return LpWords[D](buffer.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]())


struct PdDrive[DIAG: Bool = False](Movable):
    """One problem's words on the device (`words`: `ws` as the launches take it) and the launches of its stages (module
    note). The caller loads `words` (`pd_load_row`, `pd_load_column`, `pd_open_state`: every row, every variable, the
    state) before `solve`, and reads the answer with `pd_answer_cell` after it."""

    var ctx: List[DeviceContext]
    var ws: DeviceBuffer[DType.float32]
    var words: VF
    var home: List[Float32]
    var L: LpLayout

    def __init__(out self, ctx: DeviceContext, n: Int, m: Int, mub: Int, tail: Int = 0) raises:
        self.ctx = List[DeviceContext]()
        self.ctx.append(ctx.copy())
        self.ws = self.ctx[0].enqueue_create_buffer[DType.float32](opt_pdlp_spread_scratch(n, m, tail))
        self.words = _held(self.ws)
        self.home = List[Float32](length=PS_READ, fill=Float32(0))
        self.L = LpLayout(n, m, mub, tail)

    def stage[S: Int](mut self, arg: Int = 0) raises:
        """Stage S: one launch, a thread a cell (cut by the module note's rule)."""
        var count = pd_count[S, True](self.L, arg)
        var each = max(1, OPT_WS_WORDS // max(pd_span[S](self.L), 1))
        var first = 0
        while first < count:  # driver-loop: over the launch ranges of one stage (one unless the stage is huge)
            var now = min(each, count - first)
            self.ctx[0].enqueue_function[pd_stage_kernel[S, Self.DIAG]](
                self.words.raw(), Int32(self.L.n), Int32(self.L.m), Int32(self.L.mub), Int32(self.L.tail), Int32(arg),
                Int64(first), Int64(now), grid_dim=(_grid(now), 1, 1), block_dim=(PD_TPB, 1, 1))
            first += now

    def scale(mut self) raises:
        """optimize/lp_body.mojo `_pd_pass`."""
        self.stage[PD_RUIZ_PART]()
        self.stage[PD_RUIZ_FACTOR]()
        self.stage[PD_RUIZ_APPLY]()

    def begin(mut self) raises:
        """`_pd_begin`."""
        self.stage[PD_START]()
        self.stage[PD_NORM_PART]()
        self.stage[PD_NORM_SUM]()
        self.stage[PD_BEGIN]()
        self.stage[PD_KKT_PART](1)
        self.stage[PD_KKT_SUM](1)
        self.stage[PD_FIRST]()

    def iterate(mut self) raises:
        """`_pd_iterate`: a step tried; its first three launches judge the step before it."""
        self.stage[PD_X_PART]()
        self.stage[PD_X]()
        self.stage[PD_Y_PART]()
        self.stage[PD_Y]()

    def check(mut self) raises:
        """`_pd_check` up to its decision: the last step judged first."""
        self.stage[PD_MOVE]()
        self.stage[PD_STEP]()
        self.stage[PD_AVERAGE]()
        self.stage[PD_KKT_PART](2)
        self.stage[PD_KKT_SUM](2)
        self.stage[PD_DECIDE]()

    def restart(mut self) raises:
        """The rest of `_pd_check`, where the decision asked for it."""
        self.stage[PD_DISTANCE]()
        self.stage[PD_WEIGHT]()
        self.stage[PD_RESTART]()

    def read(mut self) raises:
        """The first PS_READ state words into `home`, after every queued launch: what comes home during a solve."""
        var part = self.ws.create_sub_buffer[DType.float32](self.L.st, PS_READ)
        self.ctx[0].enqueue_copy(dst_ptr=self.home.unsafe_ptr(), src_buf=part)
        self.ctx[0].synchronize()
        _ = part^

    def solve(mut self, passes: Int, check: Int, limit: Int) raises:
        """`pd_advance` to the end, line for line: `passes` scaling passes, then at most `limit` iterations with a check
        every `check`: the plan words LW_SCALING, LW_CHECK and LW_MAX_ITER, as `pd_open_state` was given them."""
        for _ in range(passes):  # driver-loop: over the scaling passes
            self.scale()
        self.begin()
        var k = 0
        while k < limit:  # driver-loop: over the batches of queued iterations
            var ahead = min(limit - k, PD_POLL)
            if check > 0:
                ahead = min(ahead, check - k % check)
            for _ in range(ahead):  # driver-loop: over the iterations queued before the next read
                self.iterate()
            k += ahead
            var checked = pd_checks_at(k, check, limit)
            if checked:
                self.check()
            self.read()
            opt_lp_lost(Int(self.home[PS_ITERS]), k)
            if self.home[PS_RUN] == Float32(0):
                return
            if checked and self.home[PS_RESTART] != Float32(0):
                self.restart()


# ---------------------------------------------------------------------------------------------------- the operation


def pdlp_drive_buffers(ctx: DeviceContext, mut dc: DeviceBuffer[DType.float32], mut daub: DeviceBuffer[DType.float32],
                       mut dbub: DeviceBuffer[DType.float32], mut daeq: DeviceBuffer[DType.float32],
                       mut dbeq: DeviceBuffer[DType.float32], mut dlb: DeviceBuffer[DType.float32],
                       mut dub: DeviceBuffer[DType.float32], mut dx: DeviceBuffer[DType.float32],
                       mut dd: DeviceBuffer[DType.float32], mut dinfo: DeviceBuffer[DType.float32],
                       mut pib: DeviceBuffer[DType.int32], mut pfb: DeviceBuffer[DType.float32], n: Int, mub: Int, meq: Int,
                       batch: Int, passes: Int, check: Int, limit: Int) raises:
    """Operation 2 for problems above the cost rule, over buffers of `ctx`'s device: each problem of the batch on the
    whole device, one after another. The inputs, the plan words `pib` and the settings `pfb` are the operation's own; x,
    the rows' block and the info rows are written in full. Ten distinct buffers, each input with no words a stand-in of
    its own. Waits once, after the last problem."""
    var m = mub + meq
    var d = PdDrive[False](ctx, n, m, mub)
    var c = _held(dc)
    var aub = _held(daub)
    var bub = _held(dbub)
    var aeq = _held(daeq)
    var beq = _held(dbeq)
    var lb = _held(dlb)
    var ub = _held(dub)
    var xo = _held(dx)
    var dual = _held(dd)
    var info = _held(dinfo)
    var plan = _held(pib)
    var sets = _held(pfb)
    for b in range(batch):  # driver-loop: over the problems of the batch, one after another
        ctx.enqueue_function[pd_load_kernel](
            c.raw(), aub.raw(), bub.raw(), aeq.raw(), beq.raw(), lb.raw(), ub.raw(), plan.raw(), sets.raw(), d.words.raw(),
            Int64(b), Int64(m + n + 1), grid_dim=(_grid(m + n + 1), 1, 1), block_dim=(PD_TPB, 1, 1))
        d.solve(passes, check, limit)
        _pd_answer[PA_X](d, c, aub, bub, aeq, beq, xo, dual, info, plan, b)
        _pd_answer[PA_PART](d, c, aub, bub, aeq, beq, xo, dual, info, plan, b)
        _pd_answer[PA_ROW](d, c, aub, bub, aeq, beq, xo, dual, info, plan, b)
    ctx.synchronize()
    _ = d^


def _pd_answer[S: Int](mut d: PdDrive[False], c: VF, aub: VF, bub: VF, aeq: VF, beq: VF, xo: VF, dual: VF, info: VF, plan: VI,
                       b: Int) raises:
    """Problem b's answer, stage S of it."""
    var count = pd_answer_count[S](d.L)
    var each = max(1, OPT_WS_WORDS // max(d.L.wn, d.L.cn))
    var first = 0
    while first < count:  # driver-loop: over the launch ranges of one stage (one unless the stage is huge)
        var now = min(each, count - first)
        d.ctx[0].enqueue_function[pd_answer_kernel[S]](
            c.raw(), aub.raw(), bub.raw(), aeq.raw(), beq.raw(), xo.raw(), dual.raw(), info.raw(), plan.raw(), d.words.raw(),
            Int64(b), Int64(first), Int64(now), grid_dim=(_grid(now), 1, 1), block_dim=(PD_TPB, 1, 1))
        first += now
