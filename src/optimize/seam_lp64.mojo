# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""linprog's AND milp's FLOAT64 OPERATIONS AS THE OPTIMIZE TABLE ASKS THEM, ON A GPU COLUMN (lane w1434, 2027-01-01): operations 3, 7,
8 and 9 (optimize/words.mojo), run by optimize/lp_spread.mojo. In the single library the function here is that one, inlined; the CPU
column's is optimize/host/seam_lp64.mojo.

SPLIT BUILD: tools/ops/capi_units.json stages capi/split/front/optimize/seam_lp64.mojo over this file: the same name, asked of the
unit linprog (capi/split/unit_linprog.mojo), so the optimize unit compiles neither the simplex methods, the interior-point method
nor the branch and bound.

COST (Care): once per table call, which is one whole solve of a batch."""
from optimize.lp_spread import optimize_lp64_on_device


@always_inline
def seam_optimize_lp64_device(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises:
    """`optimize_lp64_on_device` over a request `optimize_native_words` admitted."""
    optimize_lp64_on_device(op, a, p, f)
