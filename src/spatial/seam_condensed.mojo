# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CONDENSED DISTANCES OF A METRIC BY NAME, ASKED OF THE DISTANCE FUNCTIONS (lane w780, 2026-12-23).
scipy.cluster.hierarchy `linkage` and `optimal_leaf_ordering` take observations and any metric of
`scipy.spatial.distance.pdist`: SciPy calls pdist, and so does this library (spatial/distance_fn_entry.mojo
`distance_condensed`, pdist's own run on the calling column), reached here ONCE PER CALL, so the cluster library compiles
none of the nineteen metrics' kernels.

In the single library the function here is that call. A split build stages capi/split/front/spatial/seam_condensed.mojo over
this file: the same name, one call of the stats unit (capi/split/unit_stats.mojo answers SEAM_CONDENSED_DISTANCES).

COST (Care): once per call that names such a metric; the observations and the answer are the caller's host addresses. Ids:
core/seam_ids_u3.mojo."""
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from spatial.distance_fn_entry import distance_condensed


@always_inline
def seam_condensed_distances(x: Int, n: Int, d: Int, metric: Int, answer: Int) raises:
    """pdist(X, metric) of the n x d float32 rows at `x` into the n (n - 1) / 2 float32 words at `answer`; `metric` a PD_*
    code of neighbors/impl/distance/detail/distance_cells.mojo, its values pdist's defaults."""
    distance_condensed[not MEMBER_ROUTE_COLUMN_HOST](x, n, d, metric, answer)
