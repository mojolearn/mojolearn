# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE BODY OF A TRAJECTORY CALL'S LAUNCHES (lane w1296): `TrajectoryBody`, what core/step_run.mojo runs, a thread an item on a GPU and the items
over the host's cores. The steps are control/traj_cells.mojo's; those of a program that calls the library control/asked_cells.mojo's. One kernel
a step. No state."""
from control.asked_cells import asked_item
from control.traj_cells import trajectory_item
from control.words import CT_AIM, CT_PICK_GAPS, CT_ROLL_GAPS, CT_SWEEP_GAPS
from core.step_run import StepBody, StepInts


struct TrajectoryBody(StepBody):
    @staticmethod
    def item[oi: MutOrigin, ou: MutOrigin, //, STEP: Int](
        t: Int, q: StepInts, i: MutPointer[Int32, oi], u: MutPointer[UInt64, ou]
    ):
        comptime if STEP >= CT_AIM and STEP != CT_ROLL_GAPS and STEP != CT_PICK_GAPS and STEP != CT_SWEEP_GAPS:
            asked_item[STEP](t, q, i.unsafe_origin_cast[MutAnyOrigin](), u.unsafe_origin_cast[MutAnyOrigin]())
        else:
            trajectory_item[STEP](t, q, i.unsafe_origin_cast[MutAnyOrigin](), u.unsafe_origin_cast[MutAnyOrigin]())
