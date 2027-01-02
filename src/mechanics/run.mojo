# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DRIVER of a Hamiltonian solve over either column (cde/column.mojo): every trajectory forward and backward, a range of them a launch. The
number of steps is known before the first launch, so nothing comes home between two of them; each trajectory's few ints do after a range's
last one.

CARE: once a call: the workspaces, the plan, the ints. A launch allocates nothing. State: none."""
from std.math import ceildiv
from cde.column import CdeArgs, CdeColumn, WordCell, Words, word_singles
from core.fn_f5_shared import f5_words32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from mechanics.pull_body import mech_pull
from mechanics.step_body import mech_solve
from mechanics.words import (
    HD_DONE, HD_LAUNCH, HD_PULLED, HI_LEN, HI_STATE, HP_IMPLICIT, HP_K, HP_KEEP, HP_K_EACH, HP_LAUNCH, HP_N, HP_INTERVALS, HP_WORDS, HP_Y_EACH, hp, hp_layout,
    hp_wide,
)
from optimize.words import opt_range
from optimize.stepper_call import stepper_launch
from pkpd.bodies import IPtr
from pkpd.width_steps import WPtr


struct ForwardCell[IMPLICIT: Bool, E: DType](WordCell):
    """Trajectory `item` forward, in the word E: a y0, b args, d the float block, e the workspaces, f the kept rows, g the states; p the call's
    ints, q the trajectories'. k: 1 where they start."""

    comptime W = Self.E

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            g: WPtr[Self.E], h: WPtr[Self.E], p: IPtr, q: IPtr):
        var both = 2 * hp(p, HP_N)
        mech_solve[Self.IMPLICIT, Self.E](
            a.unsafe_offset(item * both * hp(p, HP_Y_EACH)), b.unsafe_offset(item * hp(p, HP_K) * hp(p, HP_K_EACH)), d, p,
            e.unsafe_offset(slot * hp(p, HP_WORDS)), q.unsafe_offset(slot * hp_wide(p)), f.unsafe_offset(slot * hp(p, HP_KEEP) * both),
            g.unsafe_offset(item * (hp(p, HP_INTERVALS) + 1) * both), k != 0)


struct BackwardCell[IMPLICIT: Bool, E: DType](WordCell):
    """Trajectory `item` backward, in the word E: a the gradient in its states, b its states, c y0's gradient, g args', a row a trajectory; d, e, f, p, q,
    k as in `ForwardCell`."""

    comptime W = Self.E

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            g: WPtr[Self.E], h: WPtr[Self.E], p: IPtr, q: IPtr):
        var both = 2 * hp(p, HP_N)
        var row = item * (hp(p, HP_INTERVALS) + 1) * both
        var past = f.unsafe_offset(slot * hp(p, HP_KEEP) * both)
        if hp(p, HP_KEEP) == 0:  # (the reversible adjoint begins again at the answered states)
            past = b.unsafe_offset(row)
        mech_pull[Self.IMPLICIT, Self.E](
            a.unsafe_offset(row), c.unsafe_offset(item * both), g.unsafe_offset(item * hp(p, HP_K)), d, p, e.unsafe_offset(slot * hp(p, HP_WORDS)),
            q.unsafe_offset(slot * hp_wide(p)), past, k != 0)


struct MechArrays(ImplicitlyCopyable, Movable):
    """The arrays of a solve where the column computes; the gradients hold a row a trajectory."""

    var y0: Words
    var args: Words
    var ys: Words
    var given: Words
    var y_bar: Words
    var args_bar: Words

    def __init__(out self):
        self.y0 = Words()
        self.args = Words()
        self.ys = Words()
        self.given = Words()
        self.y_bar = Words()
        self.args_bar = Words()


#: of a float32 solve
comptime MechSolver = MechSolving[DType.float32]


struct MechSolving[W: DType](Movable):
    """A solve laid out in the word W: its words, the steps of a trajectory and its scalar operations."""

    var p: List[Int]
    var c: List[Scalar[Self.W]]
    var steps: Int
    var work: Int

    def __init__(out self, var p: List[Int], var c: List[Scalar[Self.W]], steps: Int, work: Int):
        self.p = p^
        self.c = c^
        self.steps = steps
        self.work = work


def _launched[E: CdeColumn, F: WordCell, W: DType](mut col: E, s: MechSolving[W], args: CdeArgs, first: Int, count: Int) raises:
    """Launches of F over a range until every step is taken."""
    for made in range(max(ceildiv(s.steps, s.p[HP_LAUNCH]), 1)):  # driver-loop: over the launches of a range
        col.word_cells[F](count, first, 1 if made == 0 else 0, args, count * s.work)


def mech_solve_all[E: CdeColumn, W: DType](mut col: E, mut s: MechSolving[W], w: MechArrays, total: Int, pulls: Bool) raises -> Int:
    """Every trajectory forward and, `pulls`, its gradient. Answers how many stopped before their last time."""
    comptime EACH = word_singles[W]()  # (a column counts 32-bit words)
    hp_layout(s.p)
    # (a step backward is a step forward and its second derivatives: some four times its operations)
    s.p[HP_LAUNCH] = stepper_launch[W](HD_LAUNCH, (4 if pulls else 1) * s.work // max(s.steps, 1))
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        s.p[HP_LAUNCH] = 1 << 30  # (a host task has no time it must end in)
    var implicit = s.p[HP_IMPLICIT] != 0
    var rows = s.p[HP_KEEP] * 2 * s.p[HP_N]
    var wide = HI_LEN + 2 * s.p[HP_N] * s.p[HP_IMPLICIT]
    var most = opt_range((s.p[HP_WORDS] + rows) * EACH + wide, total)
    var ahead = CdeArgs()
    ahead.a = w.y0
    ahead.b = w.args
    ahead.d = col.put_words(s.c)
    ahead.e = col.rent(most * s.p[HP_WORDS] * EACH)
    ahead.f = col.rent(most * rows * EACH) if rows > 0 else Words()
    ahead.g = w.ys
    ahead.p = col.put_ints(s.p)
    ahead.q = col.rent_ints(most * wide)
    var back = ahead
    back.a = w.given
    back.b = w.ys
    back.c = w.y_bar
    back.g = w.args_bar
    var failed = 0
    var first = 0
    while first < total:  # driver-loop: over the ranges of a batch (one unless it is huge)
        var count = min(most, total - first)
        if implicit:
            _launched[E, ForwardCell[True, W]](col, s, ahead, first, count)
        else:
            _launched[E, ForwardCell[False, W]](col, s, ahead, first, count)
        if pulls:
            if implicit:
                _launched[E, BackwardCell[True, W]](col, s, back, first, count)
            else:
                _launched[E, BackwardCell[False, W]](col, s, back, first, count)
        var ints = f5_words32(col.home_ints(ahead.q.part(0, count * wide)))
        for t in range(count):  # driver-loop: over the trajectories' states
            if Int(ints[unsafe_offset=t * wide + HI_STATE]) != (HD_PULLED if pulls else HD_DONE):
                failed += 1
        first += count
    return failed
