# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FIT OF LISTED INTERACTIONS, HANDED OUT (lane w1422, 2027-01-01): recsys/als_estimator.mojo `als_estimator_fit` for
mojolearn.AlternatingLeastSquares (decomposition/xdecomp_member.mojo `_fit_als_listed`), whose sparse matrices and ratings are
fitted by mojolearn.recsys' passes.

In the single library this is the direct call, inlined. A split build stages capi/split/front/recsys/seam_als.mojo over this file:
the same name, one call of the recsys unit (capi/split/unit_recsys.mojo answers SEAM_ALS_LISTED), which compiles the matrix both
ways, the transpose and the loss for its own functions already.

COST (Care): once per fit of a sparse matrix or of ratings, and once per recalculate_user, recalculate_item and explain; a dense implicit fit asks nothing. Every pass stays inside the callee."""
from recsys.als_estimator import AlsListed, als_estimator_fit
# the id the split form and the recsys unit use (imported here too so tools/ops/capi_split.py's staging walk stages it)
from core.seam_ids_u3 import SEAM_ALS_LISTED


@always_inline
def seam_als_listed(addresses: List[Int], ints: List[Int], alpha: Float64, reg: Float64) raises:
    """`addresses`: the matrix, the users' rows, the items' rows, the losses (0: not asked), the pairs' weight, the loop's nanoseconds;
    `ints`: the matrix' dtype word, rows, columns, factors, passes, steps of conjugate gradients, 1 for ratings, the pool id of a dense
    matrix on the device (-1: none), the form and its item (recsys/als_estimator.mojo `AlsListed`, which also says what the addresses are
    to the other forms)."""
    als_estimator_fit(AlsListed(addresses[0], ints[7], ints[0], ints[1], ints[2], addresses[1], addresses[2], addresses[3], addresses[4],
                                addresses[5], ints[3], ints[4], ints[5], ints[6] != 0, alpha, reg, ints[8], ints[9]))
