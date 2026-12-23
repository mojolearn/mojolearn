# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""spatial/seam_condensed.mojo IN A SPLIT BUILD (lane w780, 2026-12-23; staged over it by tools/ops/capi_split.py, overlay
"spatial/seam_condensed.mojo", for the front and every unit): the same name, one call of the stats unit
(capi/split/unit_stats.mojo answers SEAM_CONDENSED_DISTANCES with the direct call). Once per linkage or
optimal_leaf_ordering call that needs it (the single form's note). The observations and the answer cross as two host
addresses, the seam's words; both lists are held past the call here. Imports no spatial or cluster module."""
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_STATS
from core.seam_ids_u3 import SEAM_CONDENSED_DISTANCES


def seam_condensed_distances(x: List[Float32], n: Int, d: Int, metric: Int) raises -> List[Float32]:
    var got = List[Float32](length=n * (n - 1) // 2, fill=Float32(0))
    var addresses: List[Int] = [Int(x.unsafe_ptr()), Int(got.unsafe_ptr())]
    var ints: List[Int] = [n, d, metric]
    _ = split_unit_seam(SPLIT_UNIT_STATS, SEAM_CONDENSED_DISTANCES, addresses, ints^)
    _ = len(x)  # read through its address by the call above
    return got^
