# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CONDENSED DISTANCES OF A METRIC BY NAME, ASKED OF THE DISTANCE FUNCTIONS (lane w780, 2026-12-23).
scipy.cluster.hierarchy `linkage` and `optimal_leaf_ordering` take observations and any metric of
`scipy.spatial.distance.pdist`: SciPy calls pdist, and so does this library (spatial/distance_fn_entry.mojo
`distance_condensed`, pdist's own run on the calling column), reached here ONCE PER CALL, so the cluster library compiles
none of the nineteen metrics' kernels.

In the single library the function here is that call. A split build stages capi/split/front/spatial/seam_condensed.mojo over
this file: the same name, one call of the stats unit (capi/split/unit_stats.mojo answers SEAM_CONDENSED_DISTANCES).

COST (Care): once per call that names such a metric. The caller hands over and gets back lists; `distance_condensed` takes
their addresses because a split build passes them as words. Ids: core/seam_ids_u3.mojo."""
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from spatial.distance_fn_entry import distance_condensed


def seam_condensed_distances(x: List[Float32], n: Int, d: Int, metric: Int) raises -> List[Float32]:
    """pdist(X, metric) of the n x d float32 rows `x`: the n (n - 1) / 2 float32 distances; `metric` a PD_* code of
    neighbors/impl/distance/detail/distance_cells.mojo, its values pdist's defaults."""
    var got = List[Float32](length=n * (n - 1) // 2, fill=Float32(0))
    distance_condensed[not MEMBER_ROUTE_COLUMN_HOST](Int(x.unsafe_ptr()), n, d, metric, Int(got.unsafe_ptr()))
    _ = len(x)  # read through its address by the call above
    return got^
