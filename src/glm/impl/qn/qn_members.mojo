# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""QN_NATIVE_FIT_MEMBERS on a device (lane w1431): the L-BFGS fits of several members (glm/qn_members_types.mojo
`QnMembers`; core/abi/abi_members.mojo): BATCHED ITERATIONS WITH PER-MEMBER STOPPING.

EVERY MEMBER'S WORDS ARE ITS LONE FIT'S (glm/estimator.mojo `qn_fit_host`, glm/qn_resident.mojo `qn_fit_resident`,
glm/impl/qn/qn_solvers.mojo `min_lbfgs`, glm/impl/qn/qn_linesearch.mojo `ls_backtrack_sequential`). A lone fit's
launches, in its order, with the waits it takes in brackets:

    X on the device and its finite word; y, the start and the weights on the device [wait]
    the objective's buffers [wait]; the solver's workspace [wait]
    the objective and its gradient at the start, the gradient's size [their four words home; wait]
    the first direction (minus the gradient) and its squared norm [home; wait]
    an iteration: the saves of x and the gradient (or the direction's launch made them), the slope along the direction,
    then a CANDIDATE: the step, the objective and gradient there, the gradient's size
    [the slope and the objective's words home; wait];
    where the Armijo test refuses the candidate: the next candidate at the shorter step [home; wait], and so on;
    then the host's verdict (`update_and_check`), and the next direction's one launch, which waits for nothing;
    [the coefficients home; wait]

A MEMBER IS A MACHINE (`_Lbfgs`): the lone solver's workspace and host words, its own objective (`GLMWithData`: its
scratch, its four scalar words), and WHERE ITS LOOP STANDS. `queue` enqueues the launches of the lone loop up to its
next wait, by the lone fit's own functions (`GLMWithData.enqueue_objective`, `_dg_init_enqueue`, `axpy`, `copy_vec`,
`squared_norm_queued`, `lbfgs_search_dir_enqueue`), with NO wait; `collect` is the lone loop's host statements on the
words that wait brought home (`objective_collected`, `grad_norm`, `lbfgs_armijo_ok`, `lbfgs_search_dir_resolve`,
`update_and_check`), and says what the member queues next. A ROUND: every live member's `queue`, ONE wait, every live
member's `collect`. A member whose loop has ended queues its coefficients' copy home and leaves the rounds. No member
reads a word another writes: its launches read its fold's rows, targets and weights, which nothing writes, and its own
buffers. So its launches, in its order, on its words are its lone fit's whatever the set, and the set's waits are the
LONGEST member's candidates, not their sum.

WHAT IS MADE ONCE, per FOLD GROUP: the rows, the targets and the sample weights on the device (a slot is read where it
lies), and the finite word of X. Each member's objective holds VIEWS of them (the objective owns its X; a view is what
it owns here), and the group's buffers outlive the members' last wait.

WHICH MEMBERS: the quasi-Newton solver with no l1 part (`min_lbfgs`), the logistic or the softmax loss, dense rows, a
cold start, no stored history. Every other is left QN_MEMBER_ALONE: OWL-QN, Newton's method, 'sag' and 'saga', a warm
start, a sparse X, a stored history.
WHAT ELSE IS ANSWERED ALONE, with nothing of its result written: every member of a group whose X holds a NaN or an
infinity (each lone fit's door refuses in its own words); a member whose line search is handed a direction that does
not descend or a step that is not positive (the lone fit undoes the candidate and stops in its own words: its lone fit
runs it); a member whose settings the solver refuses.

NOT SERVED (the entry answers 1; QN_MEMBERS_SERVED says so to the members' capabilities): a fast build, whose line
search and whole iterations run by other routes in their marked modules; a plan of several devices; an identity trace.

THE ROOM (core/device_room.mojo): the groups are enqueued in runs that the device's free memory holds (one at least);
each run's rounds end before the next begins. A member reads its group's words and its own, so the run moves no word.

LIFETIMES: a buffer a launch reads is in `folds` or `machines` before that launch is enqueued, and those lists are
released after a wait, whether the rounds ended or a step of them was refused. State: none."""
from std.math import sqrt

from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer

from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.admitted_finite_status import enqueue_finite_word
from core.device_plan import DevicePlan
from core.device_room import device_room
from core.fold_x_device import fold_x_fill, fold_x_here, fold_x_view
from core.identity_trace import IdentityTrace
from core.lbfgs_words import (
    LBFGSParam, LS_INVALID_STEP_MAX, LS_INVALID_STEP_MIN, LS_MAX_ITERS_REACHED, LS_SUCCESS, OPT_MAX_ITERS_REACHED,
    OPT_SUCCESS, lbfgs_armijo_ok, lbfgs_converged,
)
from glm.impl.linear_model.qn import QN_LOSS_LOGISTIC, QN_LOSS_SOFTMAX, QN_SOLVER_QUASI, qn_check_solver
from glm.impl.qn.glm_base import (
    GLMDims, GLMWithData, QN_FAST_DCONV, QN_FAST_LS_BATCH, qnt_tiles, qnt_workspace_floats,
)
from glm.impl.qn.multi_gpu import glm_device_plan
from glm.impl.qn.qn_linesearch_parts import _dg_init_enqueue
from glm.impl.qn.qn_solvers import update_and_check
from glm.impl.qn.qn_tiled_rule import qntm_ws_floats
from glm.impl.qn.qn_util import lbfgs_search_dir_enqueue, lbfgs_search_dir_resolve
from glm.impl.qn.simple_mat.dense import ax, axpy, copy_vec, squared_norm_queued
from glm.qn_members_types import QN_MEMBER_FITTED, QnMembers

comptime _Request = MutPointer[QnMembers, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]

#: The image serves the request (the module note, NOT SERVED)
comptime QN_MEMBERS_SERVED = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL and not QN_FAST_LS_BATCH and not QN_FAST_DCONV

#: ON APPLE, the chain steps enqueued between two waits (`_paced`): the bound x_linear/device.mojo keeps a launch under
#: (GLM_APPLE_SLICE_MACS)
comptime QN_APPLE_QUEUE_STEPS = 1 << 29

#: what a machine queues next (`_Lbfgs.phase`): the objective at the start; the first direction and its norm; a
#: candidate of the line search; the coefficients' copy home; nothing more
comptime _QN_START = 0
comptime _QN_NORM = 1
comptime _QN_TRIAL = 2
comptime _QN_LAST = 3
comptime _QN_DONE = 4


struct _Lbfgs(Movable):
    """One member's fit: `min_lbfgs`'s workspace and host words, its objective, and where its loop stands between two
    waits (the module note)."""
    var member: Int
    var fold: Int
    var n: Int  # the parameters (`GLMDims.n_param`)
    var steps: Int  # an evaluation's chain steps (`_candidate_steps`; read by `_paced`)
    var param: LBFGSParam
    var f: GLMWithData[False]
    var w: DeviceBuffer[DType.float32]
    var s_all: DeviceBuffer[DType.float32]
    var y_all: DeviceBuffer[DType.float32]
    var hist: DeviceBuffer[DType.float32]
    var unused: DeviceBuffer[DType.float32]
    var xp: DeviceBuffer[DType.float32]
    var grad: DeviceBuffer[DType.float32]
    var gradp: DeviceBuffer[DType.float32]
    var drt: DeviceBuffer[DType.float32]
    var scalar: DeviceBuffer[DType.float32]
    var stage: HostBuffer[DType.float32]
    var ys: List[Float32]
    var fx_hist: List[Float32]
    var phase: Int  # what the member queues next (_QN_*)
    var alone: Bool  # the member is not fitted here (the module note)
    var fx: Float32
    var fxp: Float32
    var gnorm: Float32
    var step: Float32
    var k: Int
    var end: Int
    var n_vec: Int
    var dir_pending: Bool
    var saved: Bool
    var dg_ready: Bool
    var retcode: Int
    var lsret: Int
    var ls_iters: Int
    # the line search in hand (`ls_backtrack_sequential`'s locals)
    var fx_init: Float32
    var dg_init: Float32
    var dg_test: Float32
    var first: Bool  # its next candidate is its first: the saves and the slope go before it
    var trials: Int

    def __init__(out self, ctx: DeviceContext, member: Int, fold: Int, param: LBFGSParam,
                 var f: GLMWithData[False]) raises:
        """`min_lbfgs`'s workspace (by its sizes) and the start at zero (`qn_fit_resident`'s memset). No wait."""
        var n = f.dims.n_param
        self.member = member
        self.fold = fold
        self.n = n
        self.steps = 0
        self.param = param
        self.f = f^
        self.w = ctx.enqueue_create_buffer[DType.float32](n)
        ctx.enqueue_memset(self.w, Float32(0.0))
        self.s_all = ctx.enqueue_create_buffer[DType.float32](param.m * n)
        self.y_all = ctx.enqueue_create_buffer[DType.float32](param.m * n)
        self.hist = ctx.enqueue_create_buffer[DType.float32](2 * param.m)
        self.unused = ctx.enqueue_create_buffer[DType.float32](1)  # lbfgs_dir_kernel's pseudo slot
        self.xp = ctx.enqueue_create_buffer[DType.float32](n)
        self.grad = ctx.enqueue_create_buffer[DType.float32](n)
        self.gradp = ctx.enqueue_create_buffer[DType.float32](n)
        self.drt = ctx.enqueue_create_buffer[DType.float32](n)
        self.scalar = ctx.enqueue_create_buffer[DType.float32](4)
        self.stage = ctx.enqueue_create_host_buffer[DType.float32](4)
        self.ys = List[Float32](length=param.m, fill=Float32(0.0))
        self.fx_hist = List[Float32](length=param.past if param.past > 0 else 0, fill=Float32(0.0))
        self.phase = _QN_START
        self.alone = False
        self.fx = Float32(0.0)
        self.fxp = Float32(0.0)
        self.gnorm = Float32(0.0)
        self.step = Float32(0.0)
        self.k = 0
        self.end = 0
        self.n_vec = 0
        self.dir_pending = False
        self.saved = False
        self.dg_ready = False
        self.retcode = OPT_MAX_ITERS_REACHED
        self.lsret = LS_SUCCESS
        self.ls_iters = 0
        self.fx_init = Float32(0.0)
        self.dg_init = Float32(0.0)
        self.dg_test = Float32(0.0)
        self.first = True
        self.trials = 0

    def queue(mut self, ctx: DeviceContext, home: _F32P) raises:
        """The member's launches up to its next wait, by `phase` (the module note): enqueued, NO wait. `home`: its
        coefficients' words on the host."""
        var n = self.n
        if self.phase == _QN_START:
            self.f.enqueue_objective(ctx, self.w, self.grad, 0, True)
            self.f.objective_queued(ctx)
        elif self.phase == _QN_NORM:
            # Initial direction, and the squared norm its step is made of
            ax(ctx, self.drt, Float32(-1.0), self.grad, n)
            squared_norm_queued(ctx, self.drt, n, self.scalar)
            ctx.enqueue_copy(dst_ptr=self.stage.unsafe_ptr(), src_buf=self.scalar)
        elif self.phase == _QN_TRIAL:
            if self.first:
                # Save the current x and gradient (the direction's launch saved them already where it ran)
                if not self.saved:
                    copy_vec(ctx, self.xp, self.w)
                    copy_vec(ctx, self.gradp, self.grad)
                self.saved = False
                _dg_init_enqueue(ctx, self.grad, self.drt, n, self.scalar, self.stage, self.dg_ready)
                self.dg_ready = False
            # x_{k+1} = x_k + step * d_k
            axpy(ctx, self.w, self.step, self.drt, self.xp, n)
            self.f.enqueue_objective(ctx, self.w, self.grad, 0, True)
            self.f.objective_queued(ctx)
        elif self.phase == _QN_LAST:
            ctx.enqueue_copy(dst_ptr=home, src_buf=self.w)

    def _search(mut self):
        """An iteration's line search begins (`min_lbfgs`'s `fxp = fx`, `ls_backtrack_sequential`'s first statements)."""
        self.fxp = self.fx
        if self.step <= Float32(0.0):
            # LS_INVALID_STEP: the lone fit stops here in its own words, after a read this machine does not queue
            self.alone = True
            self.phase = _QN_DONE
            return
        self.fx_init = self.fx
        self.first = True
        self.trials = 0
        self.ls_iters = 0
        self.phase = _QN_TRIAL

    def _verdict(mut self, ctx: DeviceContext) raises:
        """`min_lbfgs`'s statements after its line search returned `lsret` with a candidate evaluated: the direction's
        bookkeeping, the gradient's size, `update_and_check`, the iteration count, and the next direction's launch."""
        if self.dir_pending:
            # (the first candidate's wait brought `scalar`'s four words home with the slope: `fresh`)
            self.end = lbfgs_search_dir_resolve(self.param, self.n_vec, self.end, self.ys, self.stage)
            self.dir_pending = False
        self.gnorm = self.f.grad_norm(ctx, self.grad)  # (a host word: it came home with the candidate's objective)
        var stop = update_and_check(ctx, self.param, self.k, self.lsret, self.fx, self.fxp, self.gnorm, self.w, self.xp,
                                    self.grad, self.gradp, self.fx_hist, self.retcode)
        if stop:
            self.phase = _QN_LAST
            return
        if self.k >= self.param.max_iterations:
            self.k += 1  # one past the last iteration, as the lone loop leaves the count
            self.retcode = OPT_MAX_ITERS_REACHED
            self.phase = _QN_LAST
            return
        # S[end] = x - xp, Y[end] = grad - gradp, the next xp / gradp saves and dg_init: the direction's one launch
        lbfgs_search_dir_enqueue(ctx, self.param, self.n_vec, self.end, self.s_all, self.y_all, self.hist, self.unused,
                                 False, self.drt, self.n, self.scalar, self.w, self.xp, self.grad, self.gradp, True)
        self.dir_pending = True
        self.saved = True
        self.dg_ready = True
        self.step = Float32(1.0)
        self.k += 1
        self._search()

    def collect(mut self, ctx: DeviceContext) raises:
        """After the wait that ends `queue`'s launches: the lone loop's host statements on the words it brought home,
        and what the member queues next."""
        if self.phase == _QN_START:
            self.k = 0
            self.fx = self.f.objective_collected(Int(self.grad.unsafe_ptr()), 0)
            self.gnorm = self.f.grad_norm(ctx, self.grad)
            if self.param.past > 0:
                self.fx_hist[0] = self.fx
            # Early exit if the initial x is already a minimizer
            if lbfgs_converged(self.param, self.k, self.fx, self.gnorm, self.fx_hist):
                self.retcode = OPT_SUCCESS
                self.phase = _QN_LAST
                return
            self.phase = _QN_NORM
        elif self.phase == _QN_NORM:
            # Initial step: 1 / nrm2(drt), the host's square root of the word that came home
            self.step = Float32(1.0) / sqrt(self.stage.unsafe_ptr().unsafe_load(0))
            self.k = 1
            self.end = 0
            self.n_vec = 0
            self.retcode = OPT_MAX_ITERS_REACHED
            if self.param.max_iterations < 1:
                self.phase = _QN_LAST
                return
            self._search()
        elif self.phase == _QN_TRIAL:
            var fx_new = self.f.objective_collected(Int(self.grad.unsafe_ptr()), 0)
            if self.first:
                self.first = False
                self.dg_init = self.stage.unsafe_ptr().unsafe_load(0)
                if self.dg_init > Float32(0.0):
                    # LS_INVALID_DIR: the lone fit undoes the candidate and stops in its own words
                    self.alone = True
                    self.phase = _QN_DONE
                    return
                self.dg_test = self.param.ftol * self.dg_init
            self.fx = fx_new
            self.ls_iters += 1
            self.trials += 1
            # `ls_success` (the Armijo search: `LBFGSParam.from_params` sets no other), then the loop's three exits
            if lbfgs_armijo_ok(self.fx, self.fx_init, self.step, self.dg_test):
                self.lsret = LS_SUCCESS
            elif self.step < self.param.min_step:
                self.lsret = LS_INVALID_STEP_MIN
            elif self.step > self.param.max_step:
                self.lsret = LS_INVALID_STEP_MAX
            else:
                self.step *= self.param.ls_dec
                if self.trials < self.param.max_linesearch:
                    return  # the next candidate, at the shorter step
                self.lsret = LS_MAX_ITERS_REACHED
            self._verdict(ctx)
        elif self.phase == _QN_LAST:
            self.phase = _QN_DONE


struct _Fold(Movable):
    """One fold group's rows, targets, weights and finite word on the device, kept to the members' last wait."""
    var rows: Int
    var cols: Int
    var weighted: Bool
    var tested: Bool
    var x: DeviceBuffer[DType.float32]
    var y: DeviceBuffer[DType.float32]
    var sw: DeviceBuffer[DType.float32]
    var dstat: DeviceBuffer[DType.int32]
    var hstat: List[Int32]

    def __init__(out self, ctx: DeviceContext, request: _Request, f: Int, tested: Bool) raises:
        """The group's words on their way (a slot is read where it lies), and, `tested`, the finite word of X and its
        copy home: enqueued, no wait."""
        var n = request[].fold_rows[f]
        var d = request[].fold_cols[f]
        self.rows = n
        self.cols = d
        self.weighted = request[].fold_w[f] != 0
        self.tested = tested
        self.x = _there(ctx, request[].fold_x[f], n * d)
        self.y = _there(ctx, request[].fold_y[f], n)
        self.sw = _there(ctx, request[].fold_w[f], n if request[].fold_w[f] != 0 else 0)
        self.dstat = ctx.enqueue_create_buffer[DType.int32](1)
        self.hstat = List[Int32](length=1, fill=Int32(0))
        if tested:
            enqueue_finite_word(ctx, self.x.unsafe_ptr(), n * d, self.dstat, 0)
            ctx.enqueue_copy(dst_ptr=self.hstat.unsafe_ptr(), src_buf=self.dstat)


def _there(ctx: DeviceContext, word: Int, words: Int) raises -> DeviceBuffer[DType.float32]:
    """`words` float32 words the fits read and never write: one upload of the host words at `word`, or, for THE FOLD X
    WORD of a slot (core/fold_x_device.mojo), the slot where it lies. The request waits before it returns."""
    if words > 0 and fold_x_here(ctx, word):
        return fold_x_view(word, words)
    var made = ctx.enqueue_create_buffer[DType.float32](max(words, 1))
    if words > 0:
        fold_x_fill(ctx, made, word, words)
    return made^


def _targets(classes: Int) -> Int:
    """`qn_fit_x`'s target count of a classification loss."""
    return 1 if classes == 2 else classes


def _served(request: _Request, f: Int, m: Int) -> Bool:
    """Whether member `m` of group `f` is fitted here (the module note, WHICH MEMBERS), by its lone request's words. A
    dozen compares."""
    var classes = request[].fold_classes[f]
    if request[].requests[m].solver != QN_SOLVER_QUASI or request[].requests[m].l1 != 0.0:
        return False
    if request[].requests[m].csr or request[].requests[m].warm or request[].requests[m].history != 0:
        return False
    if request[].requests[m].svr_epsilon != 0.0:
        return False
    var loss = request[].requests[m].loss
    if loss == QN_LOSS_LOGISTIC:
        return classes == 2
    if loss == QN_LOSS_SOFTMAX:
        return classes > 2
    return False


def _fold_bytes(ctx: DeviceContext, request: _Request, f: Int) raises -> Int:
    """The device bytes fold group `f` and its members take in a queue (the room's item): an upper bound by the
    objective's and the solver's buffers. Rows read where they lie take none."""
    var n = request[].fold_rows[f]
    var d = request[].fold_cols[f]
    var c = _targets(request[].fold_classes[f])
    var group = 2
    if not fold_x_here(ctx, request[].fold_x[f]):
        group += n * d
    if not fold_x_here(ctx, request[].fold_y[f]):
        group += n
    if request[].fold_w[f] != 0 and not fold_x_here(ctx, request[].fold_w[f]):
        group += n
    var members = 0
    var first = request[].fold_first[f]
    var np = (d + 1) * c
    # the objective's tile partials, by the rules its constructor sizes them by (lane w1443: they were counted as two
    # words a row, a tenth of a wide multinomial member's): every form an identical build may take
    var tiles = max(qntm_ws_floats(n, c * d), max(qnt_workspace_floats(n, d), c * qnt_tiles(n)))
    for m in range(first, first + request[].fold_count[f]):  # driver-loop: over the group's members (their sizes)
        # the objective's Z, loss terms, tile partials and weight blocks, the solver's history and vectors
        members += (c + 1) * n + tiles + 2 * np + (2 * request[].requests[m].memory + 6) * np + 32
    return 4 * (group + members)


def _paced(ctx: DeviceContext, request: _Request, mut spent: Int, work: Int) raises:
    """`work` chain steps more are enqueued. ON APPLE a wait is taken once the steps enqueued since the last one pass
    QN_APPLE_QUEUE_STEPS: macOS cuts a command buffer that holds a contended GPU too long and says nothing
    (x_linear/witness.mojo), and a lone fit, which waits a candidate, never queues more than one. A wait in the middle of
    a round moves no word: the members read nothing of one another. Elsewhere nothing: a round is one wait."""
    comptime if TARGET_HAS_APPLE_GPU:
        spent += work
        if spent >= QN_APPLE_QUEUE_STEPS:
            ctx.synchronize()
            request[].waits += 1
            spent = 0


def _candidate_steps(request: _Request, f: Int) -> Int:
    """The chain steps of one evaluation over fold group `f`'s rows: X forward and backward, a step a cell a target."""
    return 2 * request[].fold_rows[f] * (request[].fold_cols[f] + 1) * _targets(request[].fold_classes[f])


def qn_fit_members_device(ctx: DeviceContext, request: _Request) raises -> Int:
    """The entry (the module note): 0 with every member's status written (a FITTED member's coefficients and info words
    are at its request's addresses, its iteration count in `iterations`); 1, with nothing written, where the request is
    not served. Raised: no member is fitted, and nothing of the request is read any more."""
    comptime if not QN_MEMBERS_SERVED:
        return 1
    var groups = len(request[].fold_x)
    if groups == 0:
        return 0
    var dplan = glm_device_plan()
    if not dplan.single() or IdentityTrace().enabled:
        return 1
    var item = 1
    for f in range(groups):  # driver-loop: over the fold groups (their sizes, for the room)
        if request[].fold_rows[f] <= 0 or request[].fold_cols[f] <= 0:
            raise Error("qn: positive dimensions required")
        item = max(item, _fold_bytes(ctx, request, f))
    # THE ROOM (the module note): `per` groups a queue, one at least. Once a request
    var per = max(device_room(ctx, groups, item), 1)
    var f0 = 0
    while f0 < groups:  # driver-loop: over the queues of fold groups that the device's room holds
        var f1 = min(groups, f0 + per)
        var folds = List[_Fold](capacity=f1 - f0)
        var machines = List[_Lbfgs]()
        var spent = 0
        try:
            for f in range(f0, f1):  # driver-loop: over this queue's fold groups (their rows, and their members)
                var first = request[].fold_first[f]
                var n = request[].fold_rows[f]
                var d = request[].fold_cols[f]
                var any = False
                for m in range(first, first + request[].fold_count[f]):  # driver-loop: over the group's members
                    any = any or _served(request, f, m)
                if not any:
                    continue  # (none of its members is fitted here: its rows are not sent)
                # the lone fit tests X on the device where its door did not (its request's status address)
                folds.append(_Fold(ctx, request, f, request[].requests[first].status != 0))
                var g = len(folds) - 1
                for m in range(first, first + request[].fold_count[f]):  # driver-loop: over the group's members
                    if not _served(request, f, m):
                        continue
                    var param = LBFGSParam.from_params(
                        request[].requests[m].gradient_tolerance, request[].requests[m].change_tolerance,
                        request[].requests[m].max_iter, request[].requests[m].linesearch_max_iter,
                        request[].requests[m].memory)
                    if param.check_param() != 0:
                        continue  # (QN_MEMBER_ALONE: its lone fit raises the solver's words)
                    try:
                        qn_check_solver(QN_SOLVER_QUASI, request[].requests[m].loss, request[].requests[m].l1,
                                        request[].requests[m].intercept_scaling)
                    except:
                        continue  # (its lone fit raises them)
                    # `qn_fit_x_shared`: the normalized l2, the loss's dimensions, the objective over the group's words
                    var l2 = Float32(request[].requests[m].l2)
                    if request[].requests[m].normalized:
                        l2 = l2 / Float32(n)
                    var dims = GLMDims.make(_targets(request[].fold_classes[f]), d, request[].requests[m].intercept,
                                            Float32(request[].requests[m].intercept_scaling))
                    var obj = GLMWithData[False](
                        dplan, ctx, folds[g].x.create_sub_buffer[DType.float32](0, n * d),
                        folds[g].y.create_sub_buffer[DType.float32](0, n), n, dims, request[].requests[m].loss, l2,
                        settle=False)
                    if folds[g].weighted:
                        obj.set_sample_weight(folds[g].sw.create_sub_buffer[DType.float32](0, n))
                    machines.append(_Lbfgs(ctx, m, g, param, obj^))
                    var q = len(machines) - 1
                    machines[q].steps = _candidate_steps(request, f)
                    machines[q].queue(ctx, _F32P(unsafe_from_address=request[].requests[m].coefficients))
                    _paced(ctx, request, spent, machines[q].steps)
            request[].queued = max(request[].queued, len(machines))
            var rounds = 0
            var live = len(machines)
            while live > 0:  # driver-loop: over the rounds (their number is the longest member's candidates)
                ctx.synchronize()  # every live member's words of this round are home
                request[].waits += 1
                spent = 0
                live = 0
                for q in range(len(machines)):  # driver-loop: over the queue's members (the live ones' host steps)
                    if machines[q].phase == _QN_DONE:
                        continue
                    if rounds == 0:
                        # the group's finite word, read once: a NaN or an infinity in X ends its members here
                        # (QN_MEMBER_ALONE: each lone fit's door refuses in its own words)
                        var g = machines[q].fold
                        if folds[g].tested and folds[g].hstat[0] != Int32(0):
                            machines[q].phase = _QN_DONE
                            machines[q].alone = True
                            continue
                    machines[q].collect(ctx)
                    if machines[q].phase != _QN_DONE:
                        var m = machines[q].member
                        machines[q].queue(ctx, _F32P(unsafe_from_address=request[].requests[m].coefficients))
                        _paced(ctx, request, spent, machines[q].steps)
                        live += 1
                rounds += 1
            # the members' answers, as `qn_fit_resident` and the entry leave a lone fit's
            for q in range(len(machines)):  # driver-loop: over the queue's members (their statuses)
                if machines[q].alone:
                    continue
                var m = machines[q].member
                if request[].requests[m].info != 0:
                    var info = _F32P(unsafe_from_address=request[].requests[m].info)
                    info.unsafe_store(0, machines[q].fx)
                    info.unsafe_store(1, Float32(machines[q].retcode))
                request[].iterations[m] = machines[q].k
                request[].status[m] = QN_MEMBER_FITTED
        except error:
            # a step refused (the device's memory): what is queued ends before the buffers it reads are released here
            try:
                ctx.synchronize()
            except:
                pass  # (the step's own refusal stands)
            _ = len(machines)
            _ = len(folds)
            raise error^
        # the launches above read these to the last wait (the members' views first, then the groups' buffers)
        _ = len(machines)
        _ = len(folds)
        f0 = f1
    return 0
