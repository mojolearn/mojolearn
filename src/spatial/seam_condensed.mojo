# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CONDENSED DISTANCES OF A METRIC BY NAME, ASKED OF THE DISTANCE FUNCTIONS (lane w780, 2026-12-23).
scipy.cluster.hierarchy `linkage` and `optimal_leaf_ordering` take observations and any metric of
`scipy.spatial.distance.pdist`: SciPy calls pdist, and so does this library (spatial/distance_fn_entry.mojo
`distance_condensed`, pdist's own run on the calling column), reached here ONCE PER CALL, so the cluster library compiles
none of the nineteen metrics' kernels.

In the single library the function here is that call. A split build stages capi/split/front/spatial/seam_condensed.mojo over
this file: the same name, one call of the stats unit (capi/split/unit_stats.mojo answers SEAM_CONDENSED_DISTANCES).

ON THE DEVICE (lane w1011). With `there` both addresses are device memory of the session's queue
(core/session_queue.mojo: the cluster functions' context and the distance functions' are that one queue): the rows are read
where they lie and the distances left where the caller will read them, and no distance crosses the bus. A GPU library's
caller asks this form always; the rows and the distances came home and went up again before.

COST (Care): once per call that names such a metric; both addresses are the caller's, which names their owners after the
call (it has waited for the run). Ids: core/seam_ids_u3.mojo."""
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from spatial.distance_fn_entry import distance_condensed


def seam_condensed_distances(x: Int, n: Int, d: Int, metric: Int, dst: Int, there: Bool) raises:
    """pdist(X, metric) of the n x d float32 rows at `x` into the n (n - 1) / 2 float32 words at `dst`; `metric` a PD_* code
    of neighbors/impl/distance/detail/distance_cells.mojo, its values pdist's defaults; `there`: both on the device."""
    distance_condensed[not MEMBER_ROUTE_COLUMN_HOST](x, n, d, metric, dst, there)
