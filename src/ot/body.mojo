# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE BODY OF AN OPTIMAL TRANSPORT CALL'S STEPS (core/step_run.mojo `StepBody`): a step below OT_FIRST is one of the sparse
constructors' (the arena's widening, its sort, its zeros), the others are this family's by their kind (ot/words.mojo). One body for
the host's loops and every GPU's kernels; which step runs is known at compile time. No state."""
from core.step_run import StepBody, StepInts
from core.step_words import StepInt32s, StepUInt64s
from formats.list_cells import matrix_step
from formats.sparse_make_body import MakeBody
from ot.adjoint_cells import adjoint_step
from ot.line_cells import line_step
from ot.scaling_cells import scaling_step
from ot.simplex_cells import simplex_step
from ot.words import OK_AD_SUM, OK_KERNEL, OK_LN_KEY, OK_NS_START, OT_BITS, OT_FIRST


struct OtBody(StepBody):
    @staticmethod
    @always_inline
    def item[oi: MutOrigin, ou: MutOrigin, //, STEP: Int](
        t: Int, q: StepInts, i: MutPointer[Int32, oi], u: MutPointer[UInt64, ou]
    ):
        """Item t of a step (module note)."""
        comptime if STEP < OT_FIRST:
            MakeBody.item[STEP](t, q, i, u)
        else:
            comptime KIND = (STEP - OT_FIRST) // OT_BITS
            comptime BITS = (STEP - OT_FIRST) % OT_BITS
            comptime if KIND < OK_KERNEL:
                matrix_step[KIND, BITS](t, q, StepInt32s(i), StepUInt64s(u))
            elif KIND < OK_NS_START:
                scaling_step[KIND, BITS](t, q, StepInt32s(i), StepUInt64s(u))
            elif KIND < OK_LN_KEY:
                simplex_step[KIND](t, q, StepInt32s(i), StepUInt64s(u))
            elif KIND < OK_AD_SUM:
                line_step[KIND](t, q, StepInt32s(i), StepUInt64s(u))
            else:
                adjoint_step[KIND, BITS](t, q, StepInt32s(i), StepUInt64s(u))
