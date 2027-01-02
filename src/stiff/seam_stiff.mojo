# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SPREAD INTEGRATION ASKED (lane S11): stiff/run.mojo `stiff_solve` on this library's column, for integrate.solve_ivp and its gradient
(optimize/stiff_call.mojo), which hold the call and its programs and compile none of the steps.

In the single library this is the direct call. A split build stages capi/split/front/stiff/seam_stiff.mojo over this file: the same name, one
call of the stiff unit (SEAM_STIFF_SOLVE).

COST (Care): once per call that asks for a sparse or matrix-free integration."""
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
# the id the split form and the stiff unit use (imported here too so tools/ops/capi_split.py's staging walk stages it)
from core.seam_ids_u3 import SEAM_STIFF_SOLVE
from core.stiff_ask import StiffAsk
from stiff.run import stiff_solve


def seam_stiff(mut ask: StiffAsk) raises:
    """The answer is ask.fields."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        stiff_solve[False](ask)
    else:
        stiff_solve[True](ask)
