# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""spatial/seam_condensed.mojo IN A SPLIT BUILD (lane w780, 2026-12-23; staged over it by tools/ops/capi_split.py, overlay
"spatial/seam_condensed.mojo", for the front and every unit): the same name, one call of the stats unit
(capi/split/unit_stats.mojo answers SEAM_CONDENSED_DISTANCES with the direct call). Once per linkage or
optimal_leaf_ordering call that needs it (the single form's note). The observations and the answer are host addresses the
caller holds past the call. Imports no spatial or cluster module."""
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_STATS
from core.seam_ids_u3 import SEAM_CONDENSED_DISTANCES


def seam_condensed_distances(x: Int, n: Int, d: Int, metric: Int, answer: Int) raises:
    var addresses: List[Int] = [x, answer]
    var ints: List[Int] = [n, d, metric]
    _ = split_unit_seam(SPLIT_UNIT_STATS, SEAM_CONDENSED_DISTANCES, addresses, ints^)
