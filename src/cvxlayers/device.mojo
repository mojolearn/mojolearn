# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CONVEX LAYERS ON THE DEVICE COLUMN, on the session's context: an array a session lends is read where it lies and the answers of such a
call stay there; else each array goes up once and each answer comes home once, with the call's one wait.

TWO WAYS, by the sizes alone (cvxlayers/words.mojo `cv_spread`), with the same words: a problem whole in one device thread, a batch's problems side
by side; or, for a large problem, each STAGE of its method one launch with a thread a cell, the problems one after another. The second reads home
two words a problem's iteration (whether the run goes on, and how many iterations its cells counted): the only thing the host sees of a solve,
and what tells a launch the system dropped (optimize/words.mojo `opt_lp_lost`'s reason).

LIFETIMES: every buffer of a call is held by a local to the last wait and named after it."""
from std.math import ceildiv
from core.d64_words import dw
from core.device_lent import answer_land, answer_words, lent_words
from core.launch_words import launch_tid
from core.member_dtypes import MEMBER_F32, MEMBER_I32
from core.session_context import sequence_ctx
from core.simplex_line import simplex_line
from cvxlayers.adjoint_body import (
    AD_APPLY, AD_COLUMNS, AD_COST, AD_DOTS, AD_ENDED, AD_PROJECT, AD_RESIDUAL, AD_RIGHT, AD_ROW, AD_ROWS, AD_SCALES, AD_SYSTEM, CvPulled,
    ad_count, ad_span, adjoint_cell, adjoint_problem,
)
from cvxlayers.cone_body import (
    CS_ANSWER, CS_APPLY, CS_BEGIN, CS_CONVEX, CS_COST, CS_CURVED, CS_DIRECTION, CS_ENDED, CS_INSIDE, CS_KEEP, CS_LEFT, CS_MOVE, CS_RESIDUAL,
    CS_RIGHT, CS_ROW, CS_SCALES, CS_SCALING, CS_SHIFT, CS_STEP, CS_SYSTEM, CS_TARGET, CS_TEST, CS_TIMES, CvAnswer, cone_cell, cone_problem,
    cs_count, cs_span,
)
from cvxlayers.request import CvArray, CvRequest, G_COUNT
from cvxlayers.system_cells import (
    CvProgram, SY_ADD, SY_BACK, SY_COLUMN, SY_COPY, SY_FORWARD, SY_PIVOTS, SY_TRAIL, sy_cell, sy_end, sy_first,
)
from cvxlayers.system_cells import (  # lane w1442: read by the arm alone
    CV_BLOCK, CV_BLOCKED, SY_BACK_BLOCK, SY_BACK_REST, SY_BLOCK, SY_FORWARD_BLOCK, SY_FORWARD_REST, SY_PANEL, SY_REST, sy_block_cell,
)
from cvxlayers.words import CV_ADJOINT_REFINE, CV_REFINE, CvLayout, CvShape, FORM_MATRIX, PW_FORM, SC_NIT, SC_RUN, cv_shape, cv_spread
from max.gpu.host import DeviceBuffer, DeviceContext
from optimize.simplex_body import PI, PW, VF, VI, VW
from optimize.words import OPT_WS_WORDS, opt_range

comptime PF = MutPointer[Float32, MutAnyOrigin]
comptime _TPB = 64


@always_inline
def _grid(n: Int) -> Int:
    return ceildiv(max(n, 1), _TPB)


@always_inline
def _at[T: DType](mut buf: DeviceBuffer[T]) -> MutPointer[Scalar[T], MutUntrackedOrigin]:
    """Where a buffer of a list lies, for a launch: two tracked pointers into one list are refused as one. The call holds the list to its wait."""
    return buf.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()


# ---------------------------------------------------------------------------------------------------- the kernels


def cone_kernel(p: PF, c: PF, a: PF, b: PF, g: PF, h: PF, x: PF, y: PF, y_rows: PF, s: PF, objective: PF, status: PI, iterations: PI,
                differentiable: PI, pi: PI, ws: PW, weight: UInt64, eps: UInt64, first: Int64, count: Int64):
    """Problem first + t of the batch on thread t, its words slice t of `ws`."""
    var t = launch_tid()
    if t >= Int(count):
        return
    var per = CvLayout(cv_shape(pi), False).total
    cone_problem[False](Int(first) + t, CvProgram(p, c, a, b, g, h, weight),
                        CvAnswer(x, y, y_rows, s, objective, status, iterations, differentiable), pi, ws.unsafe_offset(t * per), eps)


def cone_stage_kernel[S: Int](p: PF, c: PF, a: PF, b: PF, g: PF, h: PF, x: PF, y: PF, y_rows: PF, s: PF, objective: PF, status: PI,
                              iterations: PI, differentiable: PI, pi: PI, ws: PW, weight: UInt64, eps: UInt64, which: Int64, arg: Int64,
                              first: Int64, count: Int64):
    """Cell first + t of stage S of problem `which` on thread t."""
    var t = launch_tid()
    if t >= Int(count):
        return
    var shape = cv_shape(pi)
    cone_cell[S](CvLayout(shape, False), shape, CvProgram(p, c, a, b, g, h, weight),
                 CvAnswer(x, y, y_rows, s, objective, status, iterations, differentiable), pi, ws, Int(which), eps, Int(arg), Int(first) + t)


def adjoint_kernel(p: PF, a: PF, x: PF, y: PF, s: PF, gx: PF, gy: PF, gs: PF, grad_a: PF, grad_b: PF, grad_c: PF, grad_p: PF, status: PI,
                   pi: PI, ws: PW, first: Int64, count: Int64):
    """The gradient of problem first + t on thread t."""
    var t = launch_tid()
    if t >= Int(count):
        return
    var per = CvLayout(cv_shape(pi), True).total
    # (the backward reads P and the rows; the other places of a program are never read)
    adjoint_problem[False](Int(first) + t, CvProgram(p, p, a, a, a, a, UInt64(0)),
                           CvPulled(x, y, s, gx, gy, gs, grad_a, grad_b, grad_c, grad_p, status), pi, ws.unsafe_offset(t * per))


def adjoint_stage_kernel[S: Int](p: PF, a: PF, x: PF, y: PF, s: PF, gx: PF, gy: PF, gs: PF, grad_a: PF, grad_b: PF, grad_c: PF, grad_p: PF,
                                 status: PI, pi: PI, ws: PW, which: Int64, first: Int64, count: Int64):
    """Cell first + t of stage S of the gradient of problem `which` on thread t."""
    var t = launch_tid()
    if t >= Int(count):
        return
    var shape = cv_shape(pi)
    adjoint_cell[S](CvLayout(shape, True), shape, CvProgram(p, p, a, a, a, a, UInt64(0)),
                    CvPulled(x, y, s, gx, gy, gs, grad_a, grad_b, grad_c, grad_p, status), pi, ws, Int(which), Int(first) + t)


def system_stage_kernel[S: Int](ws: PW, n: Int32, z: Int32, l: Int32, k: Int32, m: Int32, adjoint: Int32, arg: Int64, first: Int64,
                                count: Int64):
    """Cell first + t of a stage of the factor or its solves on thread t."""
    var t = launch_tid()
    if t >= Int(count):
        return
    var shape = CvShape(Int(n), Int(z), Int(l), Int(k), Int(m))
    comptime if S >= SY_BLOCK:
        sy_block_cell[S](CvLayout(shape, adjoint != 0), ws, Int(arg), Int(first) + t)
    else:
        sy_cell[S](CvLayout(shape, adjoint != 0), ws, Int(arg), Int(first) + t)


def simplex_kernel(src: PF, dst: PF, radius: UInt64, step: Int64, count: Int64, lines: Int64):
    """Line t on thread t."""
    var t = launch_tid()
    if t >= Int(lines):
        return
    var by = Int(step)
    simplex_line(src, dst, t // by * by * Int(count) + t % by, by, Int(count), radius)


# ---------------------------------------------------------------------------------------------------- a call's buffers


struct _Call(Movable):
    """The call's arrays on the device: a lent one's own words, an upload, or one word that stands for none."""
    var ctx: DeviceContext
    var given: List[DeviceBuffer[DType.float32]]
    var answers: List[DeviceBuffer[DType.float32]]
    var wholes: List[DeviceBuffer[DType.int32]]
    var plan: DeviceBuffer[DType.int32]
    var ws: DeviceBuffer[DType.uint64]

    def __init__(out self, r: CvRequest, singles: Int, words: Int) raises:
        """`singles`: how many of the answers are float32, the first ones; the rest are int32."""
        self.ctx = sequence_ctx()
        self.given = List[DeviceBuffer[DType.float32]]()
        self.answers = List[DeviceBuffer[DType.float32]]()
        self.wholes = List[DeviceBuffer[DType.int32]]()
        for k in range(G_COUNT):  # small-loop(the call's arrays)
            var a = r.given[k]
            self.given.append(lent_words[DType.float32](self.ctx, a.address, a.count if a.address != 0 else 0, a.there))
        for k in range(len(r.answers)):  # small-loop(the call's answers)
            var a = r.answers[k]
            var count = a.count if a.address != 0 else 0
            if k < singles:
                self.answers.append(answer_words[DType.float32](self.ctx, a.address, count, a.there))
            else:
                self.wholes.append(answer_words[DType.int32](self.ctx, a.address, count, a.there))
        self.plan = self.ctx.enqueue_create_buffer[DType.int32](len(r.plan))
        self.ctx.enqueue_copy(dst_buf=self.plan, src_ptr=r.plan.unsafe_ptr())
        self.ws = self.ctx.enqueue_create_buffer[DType.uint64](words)

    def land(mut self, r: CvRequest) raises:
        """The answers home, or published where they stay, and the call's wait."""
        var singles = len(self.answers)
        for k in range(len(r.answers)):  # small-loop(the call's answers)
            var a = r.answers[k]
            var count = a.count if a.address != 0 else 0
            if k < singles:
                answer_land[DType.float32](self.ctx, self.answers[k], a.address, count, a.there, MEMBER_F32)
            else:
                answer_land[DType.int32](self.ctx, self.wholes[k - singles], a.address, count, a.there, MEMBER_I32)
        self.ctx.synchronize()

    def system[S: Int](mut self, g: CvShape, adjoint: Bool, nr: Int, arg: Int) raises:
        """A stage of the factor or its solves: one launch, a thread a cell."""
        var first = sy_first[S](nr, arg)
        var count = sy_end[S](nr, arg) - first
        if count < 1:
            return
        self.ctx.enqueue_function[system_stage_kernel[S]](
            self.ws.unsafe_ptr(), Int32(g.n), Int32(g.z), Int32(g.l), Int32(g.k), Int32(g.m), Int32(1) if adjoint else Int32(0), Int64(arg),
            Int64(first), Int64(count), grid_dim=(_grid(count), 1, 1), block_dim=(_TPB, 1, 1))

    def factor(mut self, g: CvShape, adjoint: Bool, nr: Int) raises:
        """cvxlayers/system_cells.mojo `sy_factor`."""
        comptime if CV_BLOCKED:
            for j in range(0, nr, CV_BLOCK):  # driver-loop: over the blocks of the factor's columns
                self.system[SY_BLOCK](g, adjoint, nr, j)
                self.system[SY_PANEL](g, adjoint, nr, j)
                self.system[SY_REST](g, adjoint, nr, j)
            return
        for j in range(nr - 1):  # driver-loop: over the factor's columns
            self.system[SY_COLUMN](g, adjoint, nr, j)
            self.system[SY_TRAIL](g, adjoint, nr, j)

    def solve(mut self, g: CvShape, adjoint: Bool, nr: Int, which: Int) raises:
        """`sy_solve`."""
        comptime if CV_BLOCKED:
            for j in range(0, nr, CV_BLOCK):  # driver-loop: over the blocks of the factor's columns, forward
                self.system[SY_FORWARD_BLOCK](g, adjoint, nr, which * nr + j)
                self.system[SY_FORWARD_REST](g, adjoint, nr, which * nr + j)
            self.system[SY_PIVOTS](g, adjoint, nr, which)
            for back in range(0, nr, CV_BLOCK):  # driver-loop: over the blocks, the last first
                var j = (nr - 1) // CV_BLOCK * CV_BLOCK - back
                self.system[SY_BACK_BLOCK](g, adjoint, nr, which * nr + j)
                self.system[SY_BACK_REST](g, adjoint, nr, which * nr + j)
            return
        for j in range(nr - 1):  # driver-loop: over the factor's columns, forward
            self.system[SY_FORWARD](g, adjoint, nr, which * nr + j)
        self.system[SY_PIVOTS](g, adjoint, nr, which)
        for back in range(nr - 1):  # driver-loop: over the factor's columns, the last first
            self.system[SY_BACK](g, adjoint, nr, which * nr + nr - 1 - back)

    def cone[S: Int](mut self, r: CvRequest, which: Int, arg: Int = 0) raises:
        """A stage of the solve, in launches of at most OPT_WS_WORDS numbers worked."""
        var L = CvLayout(r.g, False)
        var count = cs_count[S](L, r.g)
        var each = max(1, OPT_WS_WORDS // max(cs_span[S](L, r.g), 1))
        var first = 0
        while first < count:  # driver-loop: over the launch ranges of one stage (one unless the stage is huge)
            var now = min(each, count - first)
            self.ctx.enqueue_function[cone_stage_kernel[S]](
                _at(self.given[0]), _at(self.given[1]), _at(self.given[2]), _at(self.given[3]),
                _at(self.given[4]), _at(self.given[5]), _at(self.answers[0]), _at(self.answers[1]),
                _at(self.answers[2]), _at(self.answers[3]), _at(self.answers[4]), _at(self.wholes[0]),
                _at(self.wholes[1]), _at(self.wholes[2]), self.plan.unsafe_ptr(), self.ws.unsafe_ptr(), dw(r.weight), dw(r.eps),
                Int64(which), Int64(arg), Int64(first), Int64(now), grid_dim=(_grid(now), 1, 1), block_dim=(_TPB, 1, 1))
            first += now

    def adjoint[S: Int](mut self, r: CvRequest, which: Int) raises:
        """A stage of the gradient."""
        var L = CvLayout(r.g, True)
        var count = ad_count[S](L, r.g)
        var each = max(1, OPT_WS_WORDS // max(ad_span[S](L, r.g), 1))
        var first = 0
        while first < count:  # driver-loop: over the launch ranges of one stage (one unless the stage is huge)
            var now = min(each, count - first)
            self.ctx.enqueue_function[adjoint_stage_kernel[S]](
                _at(self.given[0]), _at(self.given[2]), _at(self.given[6]), _at(self.given[7]),
                _at(self.given[8]), _at(self.given[9]), _at(self.given[10]), _at(self.given[11]),
                _at(self.answers[0]), _at(self.answers[1]), _at(self.answers[2]), _at(self.answers[3]),
                _at(self.wholes[0]), self.plan.unsafe_ptr(), self.ws.unsafe_ptr(), Int64(which), Int64(first), Int64(now),
                grid_dim=(_grid(now), 1, 1), block_dim=(_TPB, 1, 1))
            first += now


def _cone_spread(mut d: _Call, r: CvRequest, which: Int) raises:
    """cvxlayers/cone_body.mojo `cone_problem`, its stages queued in its order. An iteration is queued whole: a run that ends in its test does
    nothing after it, and the state is read once an iteration."""
    var L = CvLayout(r.g, False)
    var nr = L.nr
    d.cone[CS_COST](r, which)
    d.cone[CS_ROW](r, which)
    d.cone[CS_SCALES](r, which)
    d.cone[CS_APPLY](r, which)
    if r.plan[PW_FORM] == Int32(FORM_MATRIX):
        d.cone[CS_CURVED](r, which)
        d.factor(r.g, False, nr)
    d.cone[CS_CONVEX](r, which)
    var home = List[UInt64](length=SC_NIT + 1, fill=UInt64(0))
    var state = d.ws.create_sub_buffer[DType.uint64](L.sc, SC_NIT + 1)  # (the words every iteration reads: one view)
    var steps = 0
    var part = 2
    while True:  # driver-loop: over the iterations (the stop words read after each)
        for corrector in range(1 if part == 2 else 2):  # driver-loop: the predictor and the corrector
            if corrector == 0:
                d.cone[CS_SCALING](r, which, 0 if part == 2 else 1)
                d.cone[CS_SYSTEM](r, which)
                d.factor(r.g, False, nr)
            d.cone[CS_TARGET](r, which, 2 if part == 2 else corrector)
            d.cone[CS_RIGHT](r, which, 1 if part == 2 else 0)
            d.system[SY_COPY](r.g, False, nr, 0)
            for turn in range(1 + CV_REFINE):  # driver-loop: the solve, then its refinements
                if turn > 0:
                    d.cone[CS_TIMES](r, which)
                    d.cone[CS_RESIDUAL](r, which)
                d.solve(r.g, False, nr, 0 if turn == 0 else 1)
                if turn > 0:
                    d.system[SY_ADD](r.g, False, nr, 0)
            if part == 2:
                d.cone[CS_BEGIN](r, which)
                d.cone[CS_SHIFT](r, which)
                d.cone[CS_INSIDE](r, which)
            else:
                d.cone[CS_DIRECTION](r, which)
                d.cone[CS_STEP](r, which, corrector)
        if part != 2:
            d.cone[CS_MOVE](r, which)
        d.cone[CS_LEFT](r, which)
        d.cone[CS_TEST](r, which)
        d.cone[CS_KEEP](r, which)
        part = 0
        d.ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=state)
        d.ctx.synchronize()
        if home[SC_RUN] == 0:
            break
        steps += 1
        if Int(home[SC_NIT]) != steps:
            raise Error("RuntimeError: mojolearn.cvxlayers: the GPU ended the work of a program before it was done (" + String(home[SC_NIT])
                        + " iterations of " + String(steps) + "); no result was returned. Solve it again when fewer GPU jobs are running")
    _ = state^  # the last copy of it has been waited for
    d.cone[CS_ANSWER](r, which)
    d.cone[CS_ENDED](r, which)


def _adjoint_spread(mut d: _Call, r: CvRequest, which: Int) raises:
    """cvxlayers/adjoint_body.mojo `adjoint_problem`, its stages queued in its order."""
    var nr = CvLayout(r.g, True).nr
    d.adjoint[AD_COST](r, which)
    d.adjoint[AD_ROW](r, which)
    d.adjoint[AD_SCALES](r, which)
    d.adjoint[AD_APPLY](r, which)
    d.adjoint[AD_PROJECT](r, which)
    d.adjoint[AD_RIGHT](r, which)
    d.adjoint[AD_SYSTEM](r, which)
    d.factor(r.g, True, nr)
    d.system[SY_COPY](r.g, True, nr, 0)
    for turn in range(1 + CV_ADJOINT_REFINE):  # driver-loop: the solve, then its refinements
        d.solve(r.g, True, nr, 0 if turn == 0 else 1)
        if turn > 0:
            d.system[SY_ADD](r.g, True, nr, 0)
        d.adjoint[AD_DOTS](r, which)
        d.adjoint[AD_RESIDUAL](r, which)
    d.adjoint[AD_ENDED](r, which)
    d.adjoint[AD_ROWS](r, which)
    d.adjoint[AD_COLUMNS](r, which)


# ---------------------------------------------------------------------------------------------------- the calls


def programs_on_device[ADJOINT: Bool](r: CvRequest) raises:
    """Every problem of the call: the solve, or its gradient (module note)."""
    var L = CvLayout(r.g, ADJOINT)
    var spread = cv_spread(r.g, L.nr, r.batch, r.iterations)
    var span = 1 if spread else opt_range(2 * L.total, r.batch)
    var d = _Call(r, 4 if ADJOINT else 5, span * L.total)
    if spread:
        for b in range(r.batch):  # driver-loop: over the problems, each on the whole device
            comptime if ADJOINT:
                _adjoint_spread(d, r, b)
            else:
                _cone_spread(d, r, b)
    var first = r.batch if spread else 0
    while first < r.batch:  # driver-loop: over the launch ranges of one batch (one launch unless the batch is huge)
        var count = min(span, r.batch - first)
        comptime if ADJOINT:
            d.ctx.enqueue_function[adjoint_kernel](
                _at(d.given[0]), _at(d.given[2]), _at(d.given[6]), _at(d.given[7]), _at(d.given[8]),
                _at(d.given[9]), _at(d.given[10]), _at(d.given[11]), _at(d.answers[0]), _at(d.answers[1]),
                _at(d.answers[2]), _at(d.answers[3]), _at(d.wholes[0]), d.plan.unsafe_ptr(), d.ws.unsafe_ptr(),
                Int64(first), Int64(count), grid_dim=(_grid(count), 1, 1), block_dim=(_TPB, 1, 1))
        else:
            d.ctx.enqueue_function[cone_kernel](
                _at(d.given[0]), _at(d.given[1]), _at(d.given[2]), _at(d.given[3]), _at(d.given[4]),
                _at(d.given[5]), _at(d.answers[0]), _at(d.answers[1]), _at(d.answers[2]), _at(d.answers[3]),
                _at(d.answers[4]), _at(d.wholes[0]), _at(d.wholes[1]), _at(d.wholes[2]), d.plan.unsafe_ptr(),
                d.ws.unsafe_ptr(), dw(r.weight), dw(r.eps), Int64(first), Int64(count), grid_dim=(_grid(count), 1, 1), block_dim=(_TPB, 1, 1))
        first += count
    d.land(r)
    _ = d^  # its buffers are read until the wait in `land`


def simplex_on_device(v: CvArray, x: CvArray, step: Int, count: Int, radius: Float64) raises:
    """One launch, a thread a line."""
    var ctx = sequence_ctx()
    var src = lent_words[DType.float32](ctx, v.address, v.count, v.there)
    var dst = answer_words[DType.float32](ctx, x.address, x.count, x.there)
    var lines = v.count // count
    ctx.enqueue_function[simplex_kernel](src.unsafe_ptr(), dst.unsafe_ptr(), dw(radius), Int64(step), Int64(count), Int64(lines),
                                         grid_dim=(_grid(lines), 1, 1), block_dim=(_TPB, 1, 1))
    answer_land[DType.float32](ctx, dst, x.address, x.count, x.there, MEMBER_F32)
    ctx.synchronize()
    _ = src^  # read by the launch: named after the wait
    _ = dst^
