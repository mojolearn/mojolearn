# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""QN_NATIVE_FIT_MEMBERS on a device (lanes w1431, w1443, w1448): the fits of several members of LogisticRegression,
LinearSVC, LinearSVR and QNRegressor (glm/qn_members_run.mojo; glm/qn_members_types.mojo `QnMembers`; core/abi/abi_members.mojo): BATCHED ITERATIONS WITH PER-MEMBER STOPPING.

EVERY MEMBER'S WORDS ARE ITS LONE FIT'S (glm/estimator.mojo `qn_fit_host`, glm/qn_resident.mojo `qn_fit_resident`, and its
solver: glm/impl/qn/qn_solvers.mojo `min_lbfgs` and `min_owlqn`, newton.mojo `min_newton`, sag.mojo `min_sag`). A lone
fit's launches, in its order, with the waits it takes in brackets, of L-BFGS and OWL-QN (qn_members_newton.mojo and
qn_members_sag.mojo say the other two's):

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

OWL-QN (an l1 part) is the same with the pseudo-gradient in the gradient's place wherever the lone fit has it: its size,
the direction and its projection, the slope, and the candidate's projected step (`min_owlqn`).

A KINKED LOSS (the hinge, the epsilon-insensitive loss, the joint hinge; glm/impl/qn/qn.mojo `_qn_fit_kinked`) is that loop
once a smoothing width, each from the last one's answer: where a width's loop ends the member begins the next one's
(`_ended`), in the same rounds, and after the last its copy home is queued with the evaluation of the loss itself.

A MEMBER IS A MACHINE (qn_members_machine.mojo `QnMachine`; here `_Lbfgs`): the lone solver's workspace and host words, its
own objective (`GLMWithData`: its scratch, its four scalar words), and WHERE ITS LOOP STANDS (`QnPlace`). `queue` enqueues
the launches of the lone loop up to its next wait, by the lone fit's own functions, with NO wait; `collect` is the lone
loop's host statements on the words that wait brought home, and says what the member queues next. A ROUND: every live
member's `queue`, ONE wait, every live member's `collect`. A member whose loop has ended queues its coefficients' copy
home and leaves the rounds. No member reads a word another writes: its launches read its fold's rows, targets and
weights, which nothing writes, and its own buffers. So its launches, in its order, on its words are its lone fit's
whatever the set, and the set's waits are the LONGEST member's candidates, not their sum.

WHAT IS MADE ONCE, per FOLD GROUP: the rows, the targets and the sample weights on the device (a slot is read where it
lies), and the finite word of X; in a group of class codes the targets of each class, once (`_Fold.targets`, the lone
one-vs-rest fit's own launch). Each member's objective holds VIEWS of them (the objective owns its X; a view is what
it owns here), and the group's buffers outlive the members' last wait.

WHICH MEMBERS: every solver of the request (L-BFGS; OWL-QN with an l1 part; 'newton-cg' and 'newton-cholesky'; 'sag' and
'saga') and every loss, dense rows, a cold or a warm start, no stored history. Every other is left
QN_MEMBER_ALONE: a sparse X, a stored history.
WHAT ELSE IS ANSWERED ALONE, with nothing of its result written: every member of a group whose X holds a NaN or an
infinity (each lone fit's door refuses in its own words); a member whose line search is handed a direction that does
not descend or a step that is not positive (the lone fit undoes the candidate and stops in its own words: its lone fit
runs it); a member whose settings the solver refuses.

NOT SERVED (the entry answers 1; QN_MEMBERS_SERVED says so to the members' capabilities): a fast build, whose line
search and whole iterations run by other routes in their marked modules; a plan of several devices; an identity trace.

THE ROOM (core/device_room.mojo): the groups are enqueued in runs that the device's free memory holds (one at least);
each run's rounds end before the next begins. A member reads its group's words and its own, so the run moves no word.

LIFETIMES: a buffer a launch reads is in `folds` or in a solver's machines before that launch is enqueued (a constructor's
own launches: in the machine it returns, which goes straight into its list), and those lists are released after a wait,
whether the rounds ended or a step of them was refused. State: none."""
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer

from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.admitted_finite_status import enqueue_finite_word
from core.device_room import device_room
from core.fold_x_device import fold_x_fill, fold_x_fill_i32, fold_x_here, fold_x_view
from core.identity_trace import IdentityTrace
from core.lbfgs_words import LBFGSParam, OPT_MAX_ITERS_REACHED, OPT_SUCCESS, lbfgs_converged
from glm.estimator import _ovr_target_kernel
from glm.impl.linear_model.qn import (
    QN_SMOOTH_STAGES, QN_SOLVER_NEWTON_CHOLESKY, QN_SOLVER_QUASI, qn_check_solver, qn_loss_kinked, qn_loss_words,
    qn_solver_steps,
)
from glm.impl.qn.glm_base import (
    GLMDims, GLMWithData, QN_FAST_DCONV, QN_FAST_LS_BATCH, qnt_tiles, qnt_workspace_floats,
)
from glm.impl.qn.multi_gpu import glm_device_plan
from glm.impl.qn.newton import NEWTON_TARGETS
from glm.impl.qn.qn_linesearch import owlqn_queued, owlqn_value, projected_step
from glm.impl.qn.qn_linesearch_parts import _dg_init_enqueue
from glm.impl.qn.qn_members_machine import (
    QN_DONE, QN_LAST, QN_NORM, QN_SEARCH_ALONE, QN_SEARCH_ON, QN_START, QN_TRIAL, QN_VALUE, QnMachine, QnMachines, QnPlace,
    QnRequestPtr, QnSearch, qn_start_words,
)
from glm.impl.qn.qn_members_newton import QnNewton
from glm.impl.qn.qn_members_sag import QnSag
from glm.impl.qn.qn_solvers import update_and_check
from glm.impl.qn.qn_tiled_rule import qntm_ws_floats
from glm.impl.qn.qn_util import lbfgs_search_dir_enqueue, lbfgs_search_dir_resolve, project_direction
from glm.impl.qn.sag_steps import sag_words
from glm.impl.qn.simple_mat.dense import ax, axpy, copy_vec, norm_of_squared, squared_norm_queued
from glm.impl.ridge_steps import STEP_HEAD
from glm.qn_resident import qn_check_loss_args

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]

#: The image serves the request (the module note, NOT SERVED)
comptime QN_MEMBERS_SERVED = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL and not QN_FAST_LS_BATCH and not QN_FAST_DCONV


struct _Lbfgs(QnMachine, Movable):
    """One member's fit: `min_lbfgs`'s workspace and host words (`min_owlqn`'s where `l1` is not 0), and its objective."""
    var n: Int  # the parameters (`GLMDims.n_param`)
    var param: LBFGSParam
    var l1: Float32  # 0: L-BFGS, as `qn_minimize` chooses
    var f: GLMWithData[False]
    var w: DeviceBuffer[DType.float32]
    var s_all: DeviceBuffer[DType.float32]
    var y_all: DeviceBuffer[DType.float32]
    var hist: DeviceBuffer[DType.float32]
    var pseudo: DeviceBuffer[DType.float32]  # OWL-QN's pseudo-gradient; else one word, lbfgs_dir_kernel's unread slot
    var next_pseudo: DeviceBuffer[DType.float32]  # OWL-QN: a line search candidate's
    var xp: DeviceBuffer[DType.float32]
    var grad: DeviceBuffer[DType.float32]
    var gradp: DeviceBuffer[DType.float32]
    var drt: DeviceBuffer[DType.float32]
    var scalar: DeviceBuffer[DType.float32]
    var stage: HostBuffer[DType.float32]
    var ys: List[Float32]
    var fx_hist: List[Float32]
    var search: QnSearch
    var fxp: Float32
    var step: Float32
    var end: Int
    var n_vec: Int
    var dir_pending: Bool
    var saved: Bool
    var dg_ready: Bool
    # A KINKED LOSS (the module note): the smoothing width in hand (-1: none, or none left), the loss's epsilon, the
    # caller's iteration limit over all the widths and the iterations of the widths before this one
    var width: Int
    var eps: Float32
    var limit: Int
    var spent: Int

    def __init__(out self, ctx: DeviceContext, param: LBFGSParam, var f: GLMWithData[False], l1: Float32,
                 warm: Int) raises:
        """The solver's workspace (by its sizes) and the start. No wait. `warm`: `qn_start_words`."""
        var n = f.dims.n_param
        var kinked = n if l1 != Float32(0.0) else 1
        self.n = n
        self.param = param
        self.l1 = l1
        self.width = 0 if qn_loss_kinked(f.loss) else -1
        self.eps = f.loss_words[0]
        self.limit = param.max_iterations
        self.spent = 0
        if self.width == 0:
            f.loss_words = qn_loss_words(self.eps, 0)
        self.f = f^
        self.w = qn_start_words(ctx, n, warm)
        self.s_all = ctx.enqueue_create_buffer[DType.float32](param.m * n)
        self.y_all = ctx.enqueue_create_buffer[DType.float32](param.m * n)
        self.hist = ctx.enqueue_create_buffer[DType.float32](2 * param.m)
        self.pseudo = ctx.enqueue_create_buffer[DType.float32](kinked)
        self.next_pseudo = ctx.enqueue_create_buffer[DType.float32](kinked)
        self.xp = ctx.enqueue_create_buffer[DType.float32](n)
        self.grad = ctx.enqueue_create_buffer[DType.float32](n)
        self.gradp = ctx.enqueue_create_buffer[DType.float32](n)
        self.drt = ctx.enqueue_create_buffer[DType.float32](n)
        self.scalar = ctx.enqueue_create_buffer[DType.float32](4)
        self.stage = ctx.enqueue_create_host_buffer[DType.float32](4)
        self.ys = List[Float32](length=param.m, fill=Float32(0.0))
        self.fx_hist = List[Float32](length=param.past if param.past > 0 else 0, fill=Float32(0.0))
        self.search = QnSearch()
        self.fxp = Float32(0.0)
        self.step = Float32(0.0)
        self.end = 0
        self.n_vec = 0
        self.dir_pending = False
        self.saved = False
        self.dg_ready = False

    def queue(mut self, ctx: DeviceContext, mut place: QnPlace) raises:
        """The member's launches up to its next wait, by `place.phase` (the module note): enqueued, NO wait."""
        var n = self.n
        var kinked = self.l1 != Float32(0.0)
        # an evaluation's chain steps: X forward and backward, a step a cell a target
        place.steps = 2 * self.f.n_rows * (self.f.dims.D + 1) * self.f.dims.C
        if place.phase == QN_START:
            if kinked:
                owlqn_queued(ctx, self.f, self.w, self.grad, self.l1, self.f.dims.n_weights, self.pseudo)
            else:
                self.f.enqueue_objective(ctx, self.w, self.grad, 0, True)
            self.f.objective_queued(ctx)
        elif place.phase == QN_NORM:
            # Initial direction, and the squared norm its step is made of
            if kinked:
                ax(ctx, self.drt, Float32(-1.0), self.pseudo, n)
            else:
                ax(ctx, self.drt, Float32(-1.0), self.grad, n)
            squared_norm_queued(ctx, self.drt, n, self.scalar)
            ctx.enqueue_copy(dst_ptr=self.stage.unsafe_ptr(), src_buf=self.scalar)
        elif place.phase == QN_TRIAL:
            if self.search.first:
                # Save the current x and gradient (the direction's launch saved them already where it ran)
                if not self.saved:
                    copy_vec(ctx, self.xp, self.w)
                    copy_vec(ctx, self.gradp, self.grad)
                self.saved = False
                if kinked:
                    _dg_init_enqueue(ctx, self.pseudo, self.drt, n, self.scalar, self.stage, False)
                else:
                    _dg_init_enqueue(ctx, self.grad, self.drt, n, self.scalar, self.stage, self.dg_ready)
                self.dg_ready = False
            if kinked:
                # x_{k+1} = proj_orth(x_k + step * d_k)
                projected_step(ctx, self.w, self.step, self.drt, self.xp, self.pseudo, n)
                owlqn_queued(ctx, self.f, self.w, self.grad, self.l1, self.f.dims.n_weights, self.next_pseudo)
            else:
                # x_{k+1} = x_k + step * d_k
                axpy(ctx, self.w, self.step, self.drt, self.xp, n)
                self.f.enqueue_objective(ctx, self.w, self.grad, 0, True)
            self.f.objective_queued(ctx)
        elif place.phase == QN_VALUE:
            # A KINKED LOSS: `_qn_fit_kinked`'s last evaluation, of the loss itself; the coefficients go home beside it
            self.f.enqueue_objective(ctx, self.w, self.grad, 0, True)
            self.f.objective_queued(ctx)
            ctx.enqueue_copy(dst_ptr=_F32P(unsafe_from_address=place.home), src_buf=self.w)
        elif place.phase == QN_LAST:
            ctx.enqueue_copy(dst_ptr=_F32P(unsafe_from_address=place.home), src_buf=self.w)

    def _ended(mut self, mut place: QnPlace):
        """The loop in hand ended, its count and its return word in `place`: the coefficients go home, or (A KINKED LOSS)
        `_qn_fit_kinked`'s statements behind a width's solve: the next width's loop begins, from this one's answer."""
        place.phase = QN_LAST
        if self.width < 0:
            return
        self.spent += place.k
        if self.spent < self.limit and self.width + 1 < QN_SMOOTH_STAGES:
            self.width += 1
            self.f.loss_words = qn_loss_words(self.eps, self.width)
            self.param.max_iterations = self.limit - self.spent
            # the solver's host words as it begins (its device words are written before they are read)
            self.end = 0
            self.n_vec = 0
            self.dir_pending = False
            self.saved = False
            self.dg_ready = False
            for j in range(len(self.ys)):  # small-loop(the solver's memory)
                self.ys[j] = Float32(0.0)
            for j in range(len(self.fx_hist)):  # small-loop(the past values its test reads)
                self.fx_hist[j] = Float32(0.0)
            place.k = 0
            place.retcode = OPT_MAX_ITERS_REACHED
            place.phase = QN_START
            return
        if self.spent >= self.limit and self.width + 1 < QN_SMOOTH_STAGES:
            place.retcode = OPT_MAX_ITERS_REACHED
        place.k = self.spent
        self.width = -1
        self.f.loss_words = qn_loss_words(self.eps)
        if self.l1 == Float32(0.0):
            place.phase = QN_VALUE

    def _search(mut self, mut place: QnPlace):
        """An iteration's line search begins (the lone loop's `fxp = fx`, and the search's first statements)."""
        self.fxp = place.fx
        if self.search.begin(place.fx, self.step):
            place.phase = QN_TRIAL
        else:
            place.leave()

    def _verdict(mut self, ctx: DeviceContext, mut place: QnPlace) raises:
        """The lone loop's statements after its line search returned with a candidate evaluated: the direction's
        bookkeeping, the gradient's size, `update_and_check`, the iteration count, and the next direction's launch."""
        if self.dir_pending:
            # (the first candidate's wait brought `scalar`'s four words home with the slope: `fresh`)
            self.end = lbfgs_search_dir_resolve(self.param, self.n_vec, self.end, self.ys, self.stage)
            self.dir_pending = False
        var kinked = self.l1 != Float32(0.0)
        var gnorm = Float32(0.0)  # (a host word: it came home with the candidate's objective)
        if kinked:
            swap(self.pseudo, self.next_pseudo)
            gnorm = self.f.grad_norm(ctx, self.pseudo)
        else:
            gnorm = self.f.grad_norm(ctx, self.grad)
        var stop = update_and_check(ctx, self.param, place.k, self.search.lsret, place.fx, self.fxp, gnorm, self.w,
                                    self.xp, self.grad, self.gradp, self.fx_hist, place.retcode)
        if stop:
            self._ended(place)
            return
        if place.k >= self.param.max_iterations:
            place.k += 1  # one past the last iteration, as the lone loop leaves the count
            place.retcode = OPT_MAX_ITERS_REACHED
            self._ended(place)
            return
        # S[end] = x - xp, Y[end] = grad - gradp, the next xp / gradp saves and (L-BFGS) dg_init: the direction's one launch
        lbfgs_search_dir_enqueue(ctx, self.param, self.n_vec, self.end, self.s_all, self.y_all, self.hist, self.pseudo,
                                 kinked, self.drt, self.n, self.scalar, self.w, self.xp, self.grad, self.gradp,
                                 not kinked)
        if kinked:
            project_direction(ctx, self.drt, self.pseudo, self.n)
        self.dir_pending = True
        self.saved = True
        self.dg_ready = not kinked
        self.step = Float32(1.0)
        place.k += 1
        self._search(place)

    def collect(mut self, ctx: DeviceContext, mut place: QnPlace) raises:
        """After the wait that ends `queue`'s launches: the lone loop's host statements on the words it brought home,
        and what the member queues next."""
        var kinked = self.l1 != Float32(0.0)
        if place.phase == QN_START:
            var gnorm = Float32(0.0)
            if kinked:
                var tmp = self.f.objective_collected(Int(self.pseudo.unsafe_ptr()), self.f.dims.n_weights)
                place.fx = owlqn_value(self.f, tmp, self.l1)
                gnorm = self.f.grad_norm(ctx, self.pseudo)
            else:
                place.fx = self.f.objective_collected(Int(self.grad.unsafe_ptr()), 0)
                gnorm = self.f.grad_norm(ctx, self.grad)
            if self.param.past > 0:
                self.fx_hist[0] = place.fx
            # Early exit if the initial x is already a minimizer
            if lbfgs_converged(self.param, place.k, place.fx, gnorm, self.fx_hist):
                place.retcode = OPT_SUCCESS
                self._ended(place)
                return
            place.phase = QN_NORM
        elif place.phase == QN_NORM:
            # Initial step: 1 / nrm2(drt), the host's square root of the word that came home; OWL-QN: of at least 1
            var norm = norm_of_squared(self.stage.unsafe_ptr().unsafe_load(0))
            if kinked and not (norm > Float32(1.0)):
                norm = Float32(1.0)
            self.step = Float32(1.0) / norm
            place.k = 1
            if self.param.max_iterations < 1:
                self._ended(place)
                return
            self._search(place)
        elif place.phase == QN_TRIAL:
            var fx_new = Float32(0.0)
            if kinked:
                var tmp = self.f.objective_collected(Int(self.next_pseudo.unsafe_ptr()), self.f.dims.n_weights)
                fx_new = owlqn_value(self.f, tmp, self.l1)
            else:
                fx_new = self.f.objective_collected(Int(self.grad.unsafe_ptr()), 0)
            var slope = self.stage.unsafe_ptr().unsafe_load(0)
            var said = self.search.judge(self.param, slope, fx_new, place.fx, self.step)
            if said == QN_SEARCH_ALONE:
                place.leave()
            elif said != QN_SEARCH_ON:
                self._verdict(ctx, place)
        elif place.phase == QN_VALUE:
            place.fx = self.f.objective_collected(Int(self.grad.unsafe_ptr()), 0)
            place.phase = QN_DONE
        elif place.phase == QN_LAST:
            place.phase = QN_DONE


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
    # A GROUP OF CLASS CODES (glm/qn_members_types.mojo): its codes, and the classes whose targets were made
    var coded: Bool
    var codes: DeviceBuffer[DType.int32]
    var classes: List[Int]
    var labels: List[DeviceBuffer[DType.float32]]

    def __init__(out self, ctx: DeviceContext, request: QnRequestPtr, f: Int, tested: Bool) raises:
        """The group's words on their way (a slot is read where it lies), and, `tested`, the finite word of X and its
        copy home: enqueued, no wait."""
        var n = request[].fold_rows[f]
        var d = request[].fold_cols[f]
        self.rows = n
        self.cols = d
        self.weighted = request[].fold_w[f] != 0
        self.tested = tested
        self.x = _there(ctx, request[].fold_x[f], n * d)
        self.coded = request[].fold_coded[f]
        self.classes = List[Int]()
        self.labels = List[DeviceBuffer[DType.float32]]()
        var codes = ctx.enqueue_create_buffer[DType.int32](n if self.coded else 1)
        if self.coded:
            fold_x_fill_i32(ctx, codes, request[].fold_y[f], n)
        self.codes = codes^
        self.y = _there(ctx, request[].fold_y[f], 0 if self.coded else n)
        self.sw = _there(ctx, request[].fold_w[f], n if request[].fold_w[f] != 0 else 0)
        self.dstat = ctx.enqueue_create_buffer[DType.int32](1)
        self.hstat = List[Int32](length=1, fill=Int32(0))
        if tested:
            enqueue_finite_word(ctx, self.x.unsafe_ptr(), n * d, self.dstat, 0)
            ctx.enqueue_copy(dst_ptr=self.hstat.unsafe_ptr(), src_buf=self.dstat)

    def targets(mut self, ctx: DeviceContext, cls: Int) raises -> DeviceBuffer[DType.float32]:
        """A view of a member's targets: the group's, or of its codes 1 where the code is `cls` and 0 elsewhere
        (glm/estimator.mojo `qn_fit_ovr_host`'s launch), made once a class. No wait."""
        if not self.coded:
            return self.y.create_sub_buffer[DType.float32](0, self.rows)
        for i in range(len(self.classes)):  # small-loop(the classes made so far)
            if self.classes[i] == cls:
                return self.labels[i].create_sub_buffer[DType.float32](0, self.rows)
        self.labels.append(ctx.enqueue_create_buffer[DType.float32](self.rows))
        self.classes.append(cls)
        var last = len(self.labels) - 1
        ctx.enqueue_function[_ovr_target_kernel](
            self.codes.unsafe_ptr(), self.labels[last].unsafe_ptr(), Int32(self.rows), Int32(cls),
            grid_dim=((self.rows + 255) // 256, 1, 1), block_dim=(256, 1, 1),
        )
        return self.labels[last].create_sub_buffer[DType.float32](0, self.rows)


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
    """`qn_fit_resident`'s target count of a loss's classes (1: a regression loss)."""
    return 1 if classes == 2 else classes


def _served(request: QnRequestPtr, f: Int, m: Int) -> Bool:
    """Whether member `m` of group `f` is fitted here (the module note, WHICH MEMBERS), by its lone request's words: what
    the lone entry refuses of its loss and its solver, its lone fit refuses. Once or twice a member."""
    if request[].requests[m].csr or request[].requests[m].history != 0:
        return False
    try:
        qn_check_loss_args(request[].requests[m].loss, request[].fold_classes[f], request[].requests[m].svr_epsilon)
        qn_check_solver(request[].requests[m].solver, request[].requests[m].loss, request[].requests[m].l1,
                        request[].requests[m].intercept_scaling)
    except:
        return False
    return True


def _fold_bytes(ctx: DeviceContext, request: QnRequestPtr, f: Int) raises -> Int:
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
        # the objective's Z, loss terms, tile partials and weight blocks, and the coefficients; a class's targets
        members += (c + 1) * n + tiles + 3 * np + 64 + (n if request[].fold_coded[f] else 0)
        var solver = request[].requests[m].solver
        if qn_solver_steps(solver):
            members += sag_words(n, d, c, True, False) + STEP_HEAD + n + 2 * np  # (`SagFit`)
        elif solver == QN_SOLVER_QUASI:
            members += (2 * request[].requests[m].memory + 6) * np  # the history, the vectors, OWL-QN's two more
        else:
            members += 7 * np + c * n  # `min_newton`'s and `NewtonCG`'s vectors, the second derivatives
            if solver == QN_SOLVER_NEWTON_CHOLESKY:
                # `NewtonHessian`: H and its factor, a batch's targets and their partials
                var targets = max(NEWTON_TARGETS, c)
                members += 2 * np * np + 4 * np + targets * (n + 2 * d + 2)
                members += max(targets * qnt_tiles(n), qntm_ws_floats(n, targets * d))
    return 4 * (group + members)


def qn_fit_members_device(ctx: DeviceContext, request: QnRequestPtr) raises -> Int:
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
        var quasi = QnMachines[_Lbfgs]()
        var newton = QnMachines[QnNewton]()
        var steps = QnMachines[QnSag]()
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
                    var solver = request[].requests[m].solver
                    if not qn_solver_steps(solver) and param.check_param() != 0:
                        continue  # (QN_MEMBER_ALONE: its lone fit raises the solver's words)
                    # `qn_fit_x_shared` and `qn_fit`: the normalized penalties, the loss's dimensions, the objective over
                    # the group's words
                    var l2 = Float32(request[].requests[m].l2)
                    var l1 = Float32(request[].requests[m].l1)
                    if request[].requests[m].normalized:
                        l2 = l2 / Float32(n)
                        l1 = l1 / Float32(n)
                    var dims = GLMDims.make(_targets(request[].fold_classes[f]), d, request[].requests[m].intercept,
                                            Float32(request[].requests[m].intercept_scaling))
                    var obj = GLMWithData[False](
                        dplan, ctx, folds[g].x.create_sub_buffer[DType.float32](0, n * d),
                        folds[g].targets(ctx, request[].target[m]), n, dims, request[].requests[m].loss, l2,
                        Float32(request[].requests[m].svr_epsilon), settle=False)
                    if folds[g].weighted:
                        obj.set_sample_weight(folds[g].sw.create_sub_buffer[DType.float32](0, n))
                    var home = request[].requests[m].coefficients
                    var warm = home if request[].requests[m].warm else 0
                    var place = QnPlace(m, g, home)
                    if qn_solver_steps(solver):
                        steps.add(ctx, request, QnSag(ctx, obj^, solver, param.epsilon, param.max_iterations, l1, warm),
                                  place^, spent)
                    elif solver != QN_SOLVER_QUASI:
                        newton.add(ctx, request, QnNewton(ctx, param, obj^, solver == QN_SOLVER_NEWTON_CHOLESKY, warm),
                                   place^, spent)
                    else:
                        quasi.add(ctx, request, _Lbfgs(ctx, param, obj^, l1, warm), place^, spent)
            var live = len(quasi.places) + len(newton.places) + len(steps.places)
            request[].queued = max(request[].queued, live)
            var refused = List[Bool](length=len(folds), fill=False)
            var rounds = 0
            while live > 0:  # driver-loop: over the rounds (their number is the longest member's waits)
                ctx.synchronize()  # every live member's words of this round are home
                request[].waits += 1
                spent = 0
                if rounds == 0:
                    # the groups' finite words, read once: a NaN or an infinity in X ends its members here
                    for g in range(len(folds)):  # driver-loop: over the queue's fold groups (a word each)
                        refused[g] = folds[g].tested and folds[g].hstat[0] != Int32(0)
                live = quasi.advance(ctx, request, refused, spent)
                live += newton.advance(ctx, request, refused, spent)
                live += steps.advance(ctx, request, refused, spent)
                rounds += 1
            quasi.answer(request)
            newton.answer(request)
            steps.answer(request)
        except error:
            # a step refused (the device's memory): what is queued ends before the buffers it reads are released here
            try:
                ctx.synchronize()
            except:
                pass  # (the step's own refusal stands)
            _ = len(quasi.machines)
            _ = len(newton.machines)
            _ = len(steps.machines)
            _ = len(folds)
            raise error^
        # the launches above read these to the last wait (the members' views first, then the groups' buffers)
        _ = len(quasi.machines)
        _ = len(newton.machines)
        _ = len(steps.machines)
        _ = len(folds)
        f0 = f1
    return 0
