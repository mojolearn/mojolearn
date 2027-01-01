# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TRANSPORT PROBLEM AS A LINEAR PROGRAM (audit w769, 2026-12-23): the least cost of moving the mass of m points to n
others, the costs and the shares given, by linprog's own dual simplex run (optimize/words.mojo OPT_OP_DUAL_SIMPLEX, on this
library's column: optimize/host/host_lp64.mojo or optimize/lp_spread.mojo). scipy.stats.wasserstein_distance_nd asks for it once a
call through optimize/seam_transport.mojo, so the prep library compiles no simplex method.

THE PROGRAM: one variable a pair (i, j), the mass moved, at least 0; a row a point of the first distribution (what leaves it)
and a row a point of the second but the last (what reaches it; the others imply the last). SciPy's is the same with
scipy.optimize.linprog(method='highs').

CARE: once per call; the lists are the call's. No state."""
from std.math import inf
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from optimize.host.seam_lp64 import seam_optimize_lp64_host
from optimize.seam_lp64 import seam_optimize_lp64_device
from optimize.words import (
    LI_FUN, LI_LEN, LI_STATUS, LP_SUCCESS, OPT_OP_DUAL_SIMPLEX, SF_LEN, SF_PRIMAL, SF_TOL, SW_BATCH, SW_LEN, SW_MAX_ITER,
    SW_MEQ, SW_N, optimize_native_words,
)


def transport_optimum(costs: Int, shares: Int, m: Int, n: Int, answer: Int) raises:
    """The least cost. `costs`: the address of the m x n float64 costs, by rows; `shares`: of the m shares of the first
    distribution, then the first n - 1 of the second; `answer`: of two float64, the cost and 1, or 0 where the method did not
    end at an optimum (its limit of pivots, linprog's)."""
    var size = m * n
    var rows = m + n - 1
    var a_eq = List[Float64](length=rows * size, fill=0.0)
    for t in range(size):  # driver-loop: over the pairs of points (the program's variables: two ones each)
        var i = t // n
        var j = t - i * n
        a_eq[i * size + t] = 1.0
        if j < n - 1:
            a_eq[(m + j) * size + t] = 1.0
    var lower = List[Float64](length=size, fill=0.0)
    var upper = List[Float64](length=size, fill=inf[DType.float64]())
    var none = List[Float64](length=1, fill=0.0)
    var x = List[Float64](length=size, fill=0.0)
    var dual = List[Float64](length=2 * rows + 4 * size, fill=0.0)
    var info = List[Float64](length=LI_LEN, fill=0.0)
    var addresses: List[Int] = [
        costs, Int(none.unsafe_ptr()), Int(none.unsafe_ptr()), Int(a_eq.unsafe_ptr()), shares, Int(lower.unsafe_ptr()),
        Int(upper.unsafe_ptr()), Int(x.unsafe_ptr()), Int(dual.unsafe_ptr()), Int(info.unsafe_ptr()),
    ]
    var ints = List[Int](length=SW_LEN, fill=0)
    ints[SW_N] = size
    ints[SW_MEQ] = rows
    ints[SW_BATCH] = 1
    ints[SW_MAX_ITER] = 50 * (size + rows)  # (linprog's own limit)
    var floats = List[Float64](length=SF_LEN, fill=0.0)
    floats[SF_TOL] = 1e-9
    floats[SF_PRIMAL] = 1e-9
    optimize_native_words(OPT_OP_DUAL_SIMPLEX, addresses, ints, floats)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        seam_optimize_lp64_host(OPT_OP_DUAL_SIMPLEX, addresses, ints, floats)
    else:
        seam_optimize_lp64_device(OPT_OP_DUAL_SIMPLEX, addresses, ints, floats)  # (lane w996: the cost rule)
    # (read or written through their addresses by the run: named past it)
    _ = len(a_eq) + len(lower) + len(upper) + len(none) + len(x) + len(dual)
    var out_ = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=answer)
    out_[unsafe_offset=0] = info[LI_FUN]
    out_[unsafe_offset=1] = 1.0 if info[LI_STATUS] == Float64(LP_SUCCESS) else 0.0
