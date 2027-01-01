# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""NEWTON'S METHOD OF ONE MEMBER, BY ROUNDS (lane w1443; the request: qn_members.mojo; a machine: qn_members_machine.mojo):
`min_newton` (newton.mojo) cut at its waits, 'newton-cg' and 'newton-cholesky'. Its launches in its order, by its own
functions, with the waits it takes in brackets:

    the objective and its gradient at the start [their words home; wait]
    a Newton step: x and the gradient kept, the rows' second derivatives, then
      'newton-cholesky': the Hessian and its factor [the verdict home; wait], the direction; a factor that is not trusted:
                         the conjugate gradients' start [wait], and their steps, as below
      'newton-cg': the conjugate gradients' start [two words home; wait], a step [three words home; wait], and so on,
                   each member to its own end (at most NEWTON_CG_STEPS)
    the slope along the direction and the first candidate [home; wait], a shorter step's [home; wait], and so on
    the host's verdict (`update_and_check`), and the next Newton step

State: none."""
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer

from core.lbfgs_words import LBFGSParam, OPT_SUCCESS, lbfgs_converged
from glm.impl.qn.glm_base import GLMWithData
from glm.impl.qn.newton import NewtonCG, NewtonHessian, newton_curvature_queued
from glm.impl.qn.newton_words import NEWTON_CG_STEPS
from glm.impl.qn.qn_linesearch_parts import _dg_init_enqueue
from glm.impl.qn.qn_members_machine import (
    QN_DIRECT, QN_DONE, QN_FALL, QN_LAST, QN_SEARCH_ALONE, QN_SEARCH_ON, QN_START, QN_TRIAL, QN_TURN, QnMachine, QnPlace,
    QnSearch, qn_start_words,
)
from glm.impl.qn.qn_solvers import update_and_check
from glm.impl.qn.simple_mat.dense import axpy, copy_vec

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


struct QnNewton(QnMachine, Movable):
    """One member's fit: `min_newton`'s workspace and host words, and its objective."""
    var n: Int  # the parameters (`GLMDims.n_param`)
    var param: LBFGSParam
    var f: GLMWithData[False]
    var w: DeviceBuffer[DType.float32]
    var xp: DeviceBuffer[DType.float32]
    var grad: DeviceBuffer[DType.float32]
    var gradp: DeviceBuffer[DType.float32]
    var drt: DeviceBuffer[DType.float32]
    var curv: DeviceBuffer[DType.float32]
    var scalar: DeviceBuffer[DType.float32]
    var stage: HostBuffer[DType.float32]
    var cg: NewtonCG
    var hessian: Optional[NewtonHessian[False]]  # 'newton-cholesky'
    var fx_hist: List[Float32]
    var search: QnSearch
    var fxp: Float32
    var step: Float32
    var turn: Int  # the conjugate gradient step in hand

    def __init__(out self, ctx: DeviceContext, param: LBFGSParam, var f: GLMWithData[False], exact: Bool,
                 warm: Int) raises:
        """`min_newton`'s workspace and the start. No wait. `exact`: 'newton-cholesky'. `warm`: `qn_start_words`."""
        var n = f.dims.n_param
        self.n = n
        self.param = param
        self.w = qn_start_words(ctx, n, warm)
        self.xp = ctx.enqueue_create_buffer[DType.float32](n)
        self.grad = ctx.enqueue_create_buffer[DType.float32](n)
        self.gradp = ctx.enqueue_create_buffer[DType.float32](n)
        self.drt = ctx.enqueue_create_buffer[DType.float32](n)
        self.curv = ctx.enqueue_create_buffer[DType.float32](f.dims.C * f.n_rows)
        self.scalar = ctx.enqueue_create_buffer[DType.float32](4)
        self.stage = ctx.enqueue_create_host_buffer[DType.float32](4)
        self.cg = NewtonCG(ctx, n, settle=False)
        self.hessian = Optional[NewtonHessian[False]]()
        if exact:
            self.hessian = Optional[NewtonHessian[False]](NewtonHessian[False](ctx, f, settle=False))
        self.f = f^
        self.fx_hist = List[Float32](length=max(param.past, 0), fill=Float32(0.0))
        self.search = QnSearch()
        self.fxp = Float32(0.0)
        self.step = Float32(1.0)
        self.turn = 0

    def _passes(self) -> Int:
        """The chain steps of X forward and backward, a step a cell a target."""
        return 2 * self.f.n_rows * (self.f.dims.D + 1) * self.f.dims.C

    def queue(mut self, ctx: DeviceContext, mut place: QnPlace) raises:
        """The member's launches up to its next wait, by `place.phase`: enqueued, NO wait."""
        var n = self.n
        place.steps = self._passes()
        if place.phase == QN_START:
            self.f.enqueue_objective(ctx, self.w, self.grad, 0, True)
            self.f.objective_queued(ctx)
        elif place.phase == QN_DIRECT:
            copy_vec(ctx, self.xp, self.w)
            copy_vec(ctx, self.gradp, self.grad)
            newton_curvature_queued(ctx, self.f, self.w, self.curv)
            if self.hessian:
                self.hessian.value().queued(ctx, self.f, self.curv, self.grad)
                # a product of C targets a column of the Hessian, and its factor
                place.steps += n * self.f.n_rows * (self.f.dims.D + 1) * self.f.dims.C + n * n * n // 3
            else:
                self.cg.start(ctx, n, self.grad, self.drt)
        elif place.phase == QN_FALL:
            self.cg.start(ctx, n, self.grad, self.drt)
        elif place.phase == QN_TURN:
            self.cg.step(ctx, self.f, self.curv, self.drt)
        elif place.phase == QN_TRIAL:
            if self.search.first:
                _dg_init_enqueue(ctx, self.grad, self.drt, n, self.scalar, self.stage, False)
            # x_{k+1} = x_k + step * d_k
            axpy(ctx, self.w, self.step, self.drt, self.xp, n)
            self.f.enqueue_objective(ctx, self.w, self.grad, 0, True)
            self.f.objective_queued(ctx)
        elif place.phase == QN_LAST:
            ctx.enqueue_copy(dst_ptr=_F32P(unsafe_from_address=place.home), src_buf=self.w)

    def _next(mut self, mut place: QnPlace):
        """The loop's head: one more Newton step, or the end of the count."""
        if place.k >= self.param.max_iterations:
            place.phase = QN_LAST
            return
        place.k += 1
        self.fxp = place.fx
        place.phase = QN_DIRECT

    def _directed(mut self, mut place: QnPlace):
        """The direction is enqueued: its line search begins."""
        self.step = Float32(1.0)
        _ = self.search.begin(place.fx, self.step)
        place.phase = QN_TRIAL

    def _turned(mut self, mut place: QnPlace):
        """The conjugate gradients' start is home: their steps begin."""
        self.cg.started()
        self.turn = 0
        place.phase = QN_TURN

    def collect(mut self, ctx: DeviceContext, mut place: QnPlace) raises:
        """After the wait that ends `queue`'s launches: the lone loop's host statements, and the next phase."""
        if place.phase == QN_START:
            place.fx = self.f.objective_collected(Int(self.grad.unsafe_ptr()), 0)
            var gnorm = self.f.grad_norm(ctx, self.grad)  # (a host word: it came home with the objective)
            if self.param.past > 0:
                self.fx_hist[0] = place.fx
            if lbfgs_converged(self.param, 0, place.fx, gnorm, self.fx_hist):
                place.retcode = OPT_SUCCESS
                place.phase = QN_LAST
                return
            self._next(place)
        elif place.phase == QN_DIRECT:
            if not self.hessian:
                self._turned(place)
            elif self.hessian.value().solved(ctx, self.n, self.drt):
                self._directed(place)
            else:
                place.phase = QN_FALL  # (the factor is not trusted: the conjugate gradients for this step)
        elif place.phase == QN_FALL:
            self._turned(place)
        elif place.phase == QN_TURN:
            var ended = self.cg.stepped(ctx, self.turn, self.n, self.grad, self.drt)
            self.turn += 1
            if ended or self.turn >= NEWTON_CG_STEPS:
                self._directed(place)
        elif place.phase == QN_TRIAL:
            var fx_new = self.f.objective_collected(Int(self.grad.unsafe_ptr()), 0)
            var slope = self.stage.unsafe_ptr().unsafe_load(0)
            var verdict = self.search.judge(self.param, slope, fx_new, place.fx, self.step)
            if verdict == QN_SEARCH_ALONE:
                place.leave()
                return
            if verdict == QN_SEARCH_ON:
                return
            var gnorm = self.f.grad_norm(ctx, self.grad)
            if update_and_check(ctx, self.param, place.k, self.search.lsret, place.fx, self.fxp, gnorm, self.w, self.xp,
                                self.grad, self.gradp, self.fx_hist, place.retcode):
                place.phase = QN_LAST
                return
            self._next(place)
        elif place.phase == QN_LAST:
            place.phase = QN_DONE
