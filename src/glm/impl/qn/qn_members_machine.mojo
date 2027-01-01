# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A MEMBER'S FIT AS A MACHINE, and the machines of one solver side by side (lane w1443; the request and its proof:
qn_members.mojo). A machine is a lone fit's loop cut at its waits: `queue` enqueues its launches up to the next wait,
`collect` is its host statements on the words that wait brought home. `QnMachines.advance` is a round's half behind the
wait. What a solver's machine holds is in its own file: L-BFGS and OWL-QN (qn_members.mojo), Newton's method
(qn_members_newton.mojo), 'sag' and 'saga' (qn_members_sag.mojo). State: none."""
from max.gpu.host import DeviceBuffer, DeviceContext

from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.lbfgs_words import (
    LBFGSParam, LS_INVALID_STEP_MAX, LS_INVALID_STEP_MIN, LS_MAX_ITERS_REACHED, LS_SUCCESS, OPT_MAX_ITERS_REACHED,
    lbfgs_armijo_ok,
)
from glm.qn_members_types import QN_MEMBER_FITTED, QnMembers

comptime QnRequestPtr = MutPointer[QnMembers, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]

#: ON APPLE, the chain steps enqueued between two waits (`qn_paced`): the bound x_linear/device.mojo keeps a launch under
#: (GLM_APPLE_SLICE_MACS)
comptime QN_APPLE_QUEUE_STEPS = 1 << 29

#: what a machine queues next (`QnPlace.phase`). Of every solver: a candidate of the line search; the coefficients' copy
#: home; nothing more. L-BFGS and OWL-QN: the objective at the start; the first direction's norm
comptime QN_START = 0
comptime QN_NORM = 1
comptime QN_TRIAL = 2
comptime QN_LAST = 3
comptime QN_DONE = 4
#: Newton's method: the second derivatives with the Hessian's factor, or with the conjugate gradients' start; that start
#: alone, after a factor that is not trusted; a conjugate gradient step
comptime QN_DIRECT = 5
comptime QN_FALL = 6
comptime QN_TURN = 7
#: 'sag' and 'saga': a launch of steps; the objective at the answer
comptime QN_STEPS = 8
comptime QN_VALUE = 9


struct QnPlace(Movable):
    """Where one member's loop stands between two waits, and what its lone fit would return there."""
    var member: Int  # its number in the request
    var fold: Int  # its fold group, by its place in the queue's
    var home: Int  # the host address of its coefficients
    var phase: Int  # what it queues next (QN_*)
    var steps: Int  # the chain steps of what it queued last (read by `qn_paced`)
    var alone: Bool  # the member is not fitted here (qn_members.mojo's module note)
    var fx: Float32
    var retcode: Int
    var k: Int

    def __init__(out self, member: Int, fold: Int, home: Int):
        self.member = member
        self.fold = fold
        self.home = home
        self.phase = QN_START
        self.steps = 0
        self.alone = False
        self.fx = Float32(0.0)
        self.retcode = OPT_MAX_ITERS_REACHED
        self.k = 0

    def leave(mut self):
        """The member is left to its lone fit: it queues nothing more."""
        self.alone = True
        self.phase = QN_DONE


def qn_start_words(ctx: DeviceContext, n: Int, warm: Int) raises -> DeviceBuffer[DType.float32]:
    """A member's coefficients on the device at its start, `qn_fit_resident`'s two ways: zero, or the last fit's words at
    the host address `warm` (0: a cold start), which the member's state holds. Enqueued, NO wait."""
    var w = ctx.enqueue_create_buffer[DType.float32](n)
    if warm != 0:
        ctx.enqueue_copy(dst_buf=w, src_ptr=_F32P(unsafe_from_address=warm))
    else:
        ctx.enqueue_memset(w, Float32(0.0))
    return w^


#: what a candidate's host statements say (`QnSearch.judge`): the next candidate at the shorter step; the search ended,
#: `lsret` its word; the lone fit undoes the candidate and stops in its own words
comptime QN_SEARCH_ON = 0
comptime QN_SEARCH_ENDED = 1
comptime QN_SEARCH_ALONE = 2


struct QnSearch(Movable):
    """The host's half of the line search in hand (`ls_backtrack_sequential`'s and `ls_backtrack_projected`'s locals)."""
    var fx_init: Float32
    var dg_test: Float32
    var first: Bool  # the next candidate is the search's first: the slope goes before it
    var trials: Int
    var lsret: Int

    def __init__(out self):
        self.fx_init = Float32(0.0)
        self.dg_test = Float32(0.0)
        self.first = True
        self.trials = 0
        self.lsret = LS_SUCCESS

    def begin(mut self, fx: Float32, step: Float32) -> Bool:
        """A search from a point of value `fx`. False: the step is not positive (LS_INVALID_STEP), where the lone fit
        stops in its own words, after a read a machine does not queue."""
        if step <= Float32(0.0):
            return False
        self.fx_init = fx
        self.first = True
        self.trials = 0
        return True

    def judge(mut self, param: LBFGSParam, slope: Float32, fx_new: Float32, mut fx: Float32, mut step: Float32) -> Int:
        """The search's statements on a candidate of value `fx_new` (QN_SEARCH_*). `slope`: the word the search's first
        candidate brought home with it, read at that one."""
        if self.first:
            self.first = False
            if slope > Float32(0.0):
                return QN_SEARCH_ALONE  # LS_INVALID_DIR
            self.dg_test = param.ftol * slope
        fx = fx_new
        self.trials += 1
        # `ls_success` (the Armijo search: `LBFGSParam.from_params` sets no other), then the loop's three exits
        if lbfgs_armijo_ok(fx, self.fx_init, step, self.dg_test):
            self.lsret = LS_SUCCESS
        elif step < param.min_step:
            self.lsret = LS_INVALID_STEP_MIN
        elif step > param.max_step:
            self.lsret = LS_INVALID_STEP_MAX
        else:
            step *= param.ls_dec
            if self.trials < param.max_linesearch:
                return QN_SEARCH_ON
            self.lsret = LS_MAX_ITERS_REACHED
        return QN_SEARCH_ENDED


trait QnMachine(Movable & Deinitable):
    def queue(mut self, ctx: DeviceContext, mut place: QnPlace) raises:
        """The member's launches up to its next wait, by `place.phase`: enqueued, NO wait."""
        ...

    def collect(mut self, ctx: DeviceContext, mut place: QnPlace) raises:
        """After the wait that ends `queue`'s launches: the lone loop's host statements, and the next phase."""
        ...


def qn_paced(ctx: DeviceContext, request: QnRequestPtr, mut spent: Int, work: Int) raises:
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


struct QnMachines[M: QnMachine](Movable):
    """The members one solver fits in a queue, and where each stands."""
    var machines: List[Self.M]
    var places: List[QnPlace]

    def __init__(out self):
        self.machines = List[Self.M]()
        self.places = List[QnPlace]()

    def add(mut self, ctx: DeviceContext, request: QnRequestPtr, var machine: Self.M, var place: QnPlace,
            mut spent: Int) raises:
        """One more member, and its first launches. The machine is in the list, which the caller keeps to the queue's
        last wait, before a launch reads its buffers."""
        self.machines.append(machine^)
        self.places.append(place^)
        var q = len(self.machines) - 1
        self.machines[q].queue(ctx, self.places[q])
        qn_paced(ctx, request, spent, self.places[q].steps)

    def advance(mut self, ctx: DeviceContext, request: QnRequestPtr, refused: List[Bool], mut spent: Int) raises -> Int:
        """Behind a round's wait: every live member's host statements and its next launches. How many are live still.
        `refused`: per fold group of the queue, whether its X holds a NaN or an infinity."""
        var live = 0
        for q in range(len(self.machines)):  # driver-loop: over the solver's members (the live ones' host steps)
            if self.places[q].phase == QN_DONE:
                continue
            if refused[self.places[q].fold]:
                self.places[q].leave()  # (each lone fit's door refuses in its own words)
                continue
            self.machines[q].collect(ctx, self.places[q])
            if self.places[q].phase != QN_DONE:
                self.machines[q].queue(ctx, self.places[q])
                qn_paced(ctx, request, spent, self.places[q].steps)
                live += 1
        return live

    def answer(self, request: QnRequestPtr):
        """The fitted members' answers, as `qn_fit_resident` and the entry leave a lone fit's."""
        for q in range(len(self.places)):  # driver-loop: over the solver's members (their statuses)
            if self.places[q].alone:
                continue
            var m = self.places[q].member
            if request[].requests[m].info != 0:
                var info = _F32P(unsafe_from_address=request[].requests[m].info)
                info.unsafe_store(0, self.places[q].fx)
                info.unsafe_store(1, Float32(self.places[q].retcode))
            request[].iterations[m] = self.places[q].k
            request[].status[m] = QN_MEMBER_FITTED
