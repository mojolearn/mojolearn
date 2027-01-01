# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""optimize/host/seam_lp64.mojo IN A SPLIT BUILD (lane w1434, 2027-01-01; staged over it by tools/ops/capi_split.py, overlay
"optimize/host/seam_lp64.mojo"): the same name, asked of the unit linprog (capi/split/unit_linprog.mojo). The request's addresses
cross as they are; its plan words and its settings, each setting as the bits of its float64, behind the operation and the count of
the plan words (core/seam_ids_series.mojo SEAM_OPTIMIZE_LP64). Once per table call. Imports no optimize module."""
from std.memory import bitcast

from core.seam_ids_series import SEAM_OPTIMIZE_LP64
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_LINPROG


def seam_optimize_lp64_host(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises:
    var ints = List[Int](capacity=len(p) + len(f) + 3)  # (one more for the seam's id, which the call puts first)
    ints.append(op)
    ints.append(len(p))
    for i in range(len(p)):  # small-loop(the operation's plan words)
        ints.append(p[i])
    for i in range(len(f)):  # small-loop(the operation's two or three settings)
        ints.append(Int(bitcast[DType.int64](f[i])))
    _ = split_unit_seam(SPLIT_UNIT_LINPROG, SEAM_OPTIMIZE_LP64, a, ints^)
