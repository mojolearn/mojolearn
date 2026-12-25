# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""optimize/seam_transport.mojo IN A SPLIT BUILD (audit w769, 2026-12-23; staged over it by tools/ops/capi_split.py, overlay
"optimize/seam_transport.mojo", for the front and every unit): the same name, one call of the optimize unit
(capi/split/unit_optimize.mojo answers SEAM_TRANSPORT_LP with the direct call). Once per wasserstein_distance_nd call (the
single form's note). The costs, the shares and the answer are host addresses the caller holds past the call. Imports no
optimize or prep module."""
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_OPTIMIZE
from core.seam_ids_u3 import SEAM_TRANSPORT_LP


def seam_transport_optimum(costs: Int, shares: Int, m: Int, n: Int, answer: Int) raises:
    var addresses: List[Int] = [costs, shares, answer]
    var ints: List[Int] = [m, n]
    _ = split_unit_seam(SPLIT_UNIT_OPTIMIZE, SEAM_TRANSPORT_LP, addresses, ints^)
