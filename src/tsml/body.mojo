# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE BODY OF A TIME SERIES CALL'S STEPS (core/step_run.mojo `StepBody`): a step below OT_FIRST is one of the sparse constructors'
(the arena's widening, its sort), a kind below TK_FIRST one over lists and matrices (formats/list_cells.mojo), the others are this
family's by their kind (tsml/words.mojo). One body for the host's loops and every GPU's kernels; which step runs is known at compile
time. No state."""
from core.step_run import StepBody, StepInts
from core.step_words import StepInt32s, StepUInt64s
from formats.list_cells import matrix_step
from formats.list_words import OT_BITS, OT_FIRST
from formats.sparse_make_body import MakeBody
from tsml.bend_cells import bend_step
from tsml.chain_cells import chain_step
from tsml.dp_cells import dp_step
from tsml.profile_cells import profile_step
from tsml.rocket_cells import rocket_step
from tsml.series_cells import series_step
from tsml.shapelet_cells import shapelet_step
from tsml.words import TK_BD_ALONG, TK_CH_CHECK, TK_FIRST, TK_MP_STATS, TK_RK_KERNEL, TK_SC_STATS, TK_SH_NEAR


struct TsBody(StepBody):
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
            comptime if KIND < TK_FIRST:
                matrix_step[KIND, BITS](t, q, StepInt32s(i), StepUInt64s(u))
            elif KIND < TK_BD_ALONG:
                dp_step[KIND, BITS](t, q, StepInt32s(i), StepUInt64s(u))
            elif KIND < TK_RK_KERNEL:
                bend_step[KIND, BITS](t, q, StepInt32s(i), StepUInt64s(u))
            elif KIND < TK_SH_NEAR:
                rocket_step[KIND, BITS](t, q, StepInt32s(i), StepUInt64s(u))
            elif KIND < TK_MP_STATS:
                shapelet_step[KIND, BITS](t, q, StepInt32s(i), StepUInt64s(u))
            elif KIND < TK_CH_CHECK:
                profile_step[KIND, BITS](t, q, StepInt32s(i), StepUInt64s(u))
            elif KIND < TK_SC_STATS:
                chain_step[KIND, BITS](t, q, StepInt32s(i), StepUInt64s(u))
            else:
                series_step[KIND, BITS](t, q, StepInt32s(i), StepUInt64s(u))
