# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""'sag' AND 'saga' OF ONE MEMBER, BY ROUNDS (lane w1443; the request: qn_members.mojo; a machine:
qn_members_machine.mojo): `min_sag` (sag.mojo) cut at its waits, by its own `SagFit`. Its launches, with the waits it
takes in brackets:

    the start and the largest row bound [home; wait]
    a launch of at most `SagFit.budget` steps [the state's words home; wait], and so on to the member's own last epoch
    the answer and the objective there [home; wait]

A MEMBER'S ROWS ARE ITS OWN STREAM: step s takes the row that its seed, its epoch and s name (sag_steps.mojo), and its
launches are cut where the lone fit's are, so nothing a member draws is read from another. A member's steps are one
thread block's; the launches of a round stand one behind another in the queue, and what the rounds save is the waits.
State: none."""
from max.gpu.host import DeviceBuffer, DeviceContext

from glm.impl.qn.glm_base import GLMWithData
from glm.impl.qn.qn_members_machine import (
    QN_APPLE_QUEUE_STEPS, QN_DONE, QN_LAST, QN_START, QN_STEPS, QN_VALUE, QnMachine, QnPlace, qn_start_words,
)
from glm.impl.qn.sag import SagFit

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


struct QnSag(QnMachine, Movable):
    """One member's fit: its objective, its coefficients and `min_sag`'s buffers."""
    var f: GLMWithData[False]
    var w: DeviceBuffer[DType.float32]
    var fit: SagFit[False]

    def __init__(out self, ctx: DeviceContext, var f: GLMWithData[False], word: Int, tol: Float32, max_iter: Int,
                 l1: Float32, warm: Int) raises:
        """`min_sag`'s buffers, the start and the row bound's launch. No wait. `warm`: `qn_start_words`."""
        self.w = qn_start_words(ctx, f.dims.n_param, warm)
        self.fit = SagFit[False](ctx, f, word, tol, max_iter, l1, self.w)
        self.f = f^

    def queue(mut self, ctx: DeviceContext, mut place: QnPlace) raises:
        """The member's launches up to its next wait, by `place.phase`: enqueued, NO wait."""
        place.steps = 2 * self.f.n_rows * (self.f.dims.D + 1) * self.f.dims.C
        if place.phase == QN_STEPS:
            self.fit.steps(ctx, self.f, min(self.fit.first + self.fit.budget, self.fit.last_step))
            # (a launch already fills the time a display's watchdog leaves it: one a wait on Apple)
            place.steps = QN_APPLE_QUEUE_STEPS
        elif place.phase == QN_VALUE:
            self.fit.value_queued(ctx, self.f, self.w)
        elif place.phase == QN_LAST:
            ctx.enqueue_copy(dst_ptr=_F32P(unsafe_from_address=place.home), src_buf=self.w)
        # (QN_START: the constructor enqueued the bound)

    def collect(mut self, ctx: DeviceContext, mut place: QnPlace) raises:
        """After the wait that ends `queue`'s launches: the lone loop's host statements, and the next phase."""
        if place.phase == QN_START or place.phase == QN_STEPS:
            if place.phase == QN_START:
                self.fit.bounded(self.f)
            else:
                self.fit.stepped()
            place.phase = QN_STEPS if self.fit.more() else QN_VALUE
        elif place.phase == QN_VALUE:
            place.fx = self.fit.value(self.f)
            place.retcode = self.fit.code()
            place.k = self.fit.epochs
            place.phase = QN_LAST
        elif place.phase == QN_LAST:
            place.phase = QN_DONE
