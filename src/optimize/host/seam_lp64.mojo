# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""linprog's AND milp's FLOAT64 OPERATIONS AS THE OPTIMIZE TABLE ASKS THEM, ON THE CPU COLUMN (lane w1434, 2027-01-01): operations 3,
7, 8 and 9, run by optimize/host/host_lp64.mojo (in the single library the function here is that one, inlined). A split build stages
capi/split/front/optimize/host/seam_lp64.mojo over this file: see optimize/seam_lp64.mojo, the GPU columns'. HOST ONLY."""
from optimize.host.host_lp64 import optimize_lp64_host


@always_inline
def seam_optimize_lp64_host(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises:
    """`optimize_lp64_host` over a request `optimize_native_words` admitted."""
    optimize_lp64_host(op, a, p, f)
