# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A KRYLOV SOLVE OF A MATRIX KNOWN ONLY BY ITS PRODUCT, HANDED OUT (lane S12, 2027-01-01): spectral/called_run.mojo `called_solve` on this
library's column, for the nonlinear solves of finite elements (fem/solve.mojo), whose unit holds the product and no solver.

In the single library this is the direct call, inlined. A split build stages capi/split/front/spectral/seam_called_solve.mojo over this file: the
same name, one call of the spectral unit (capi/split/unit_spectral.mojo answers SEAM_CALLED_SOLVE).

COST (Care): once per linear solve; the products inside it call straight back into the asker."""
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
# the id the split form and the spectral unit use (imported here too so tools/ops/capi_split.py's staging walk stages it)
from core.seam_ids_u3 import SEAM_CALLED_SOLVE
from spectral.called_run import called_solve
from spectral.called_words import CalledAsk


@always_inline
def seam_called_solve(mut ask: CalledAsk) raises:
    """The solve that `ask` holds; its `info` is assigned."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        called_solve[False](ask)
    else:
        called_solve[True](ask)
