# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A COMPOSED FUNCTION'S CALL ASKED (lane w1474): composed/run.mojo `composed_run` on this library's column, for the entry of a function whose body
is a stored program, which compiles neither the evaluator nor the lowering.

In the single library this is the direct call. A split build stages capi/split/front/composed/seam_composed.mojo over this file: the same name,
one call of the composed unit (SEAM_COMPOSED_RUN).

COST (Care): once per call of the function."""
from composed.run import composed_run
from core.composed_ask import ComposedAsk
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
# the id the split form and the composed unit use (imported here too so tools/ops/capi_split.py's staging walk stages it)
from core.seam_ids_composed import SEAM_COMPOSED_RUN


def seam_composed(ask: ComposedAsk) raises:
    """The call's answers stand where `ask` says."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        composed_run[False](ask)
    else:
        composed_run[True](ask)
