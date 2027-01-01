# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""optimize/seam_lp64.mojo IN A SPLIT BUILD (lane w1434, 2027-01-01; staged over it by tools/ops/capi_split.py, overlay
"optimize/seam_lp64.mojo"): the CPU column's split form, which asks the unit linprog (SPLIT_UNIT_LINPROG) of this library's own
column, so a GPU column's runs the kernels. Once per table call. Imports no method."""
from optimize.host.seam_lp64 import seam_optimize_lp64_host


@always_inline
def seam_optimize_lp64_device(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises:
    seam_optimize_lp64_host(op, a, p, f)
