# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The weights of Floater and Hormann's rational interpolant (lane w804, 2026-12-23): scipy.interpolate's
FloaterHormannInterpolator. The interpolant is the barycentric formula with these weights, so its values are
interpolate/field_entry.mojo's `fn_polynomial`, on the column; only the weights are new. Each is a sum of at most d + 1
products of d factors, float64 on the host's cores with every product pinned: a GPU library reports it. No state."""
from checks.numerics import identical_mul64
from core.fn_entry_kit import FnF64Ptr, FnIntPtr, FnResult
from core.host_parallel import host_parallelize
from core.host_ran import HOST_RAN_REPORTS, host_ran_text
from interpolate.admit import InterpArray, IP_P, ip_field, ip_line, ip_one


def fn_floater_hormann_weights(a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """floater_hormann_weights(points, d): array 0 the points; int IP_P d. The points may come in any order."""
    var where = String("mojolearn.interpolate.floater_hormann_weights")
    var x = ip_line(InterpArray(a, q, 0), where, String("points"))
    var n = len(x)
    var d = q[IP_P]
    if n == 0:
        raise Error("ValueError: " + where + ": points is empty")
    if d < 0 or d >= n:
        raise Error("ValueError: `d` must satisfy 0 <= d < n")
    # the points in rising order: insertion by halves, one move a point
    var order = List[Int](capacity=n)
    for i in range(n):  # small-loop(the points)
        if x[i] - x[i] != 0.0:
            raise Error("ValueError: " + where + ": points must be finite")
        var lo = 0
        var hi = len(order)
        while lo < hi:  # small-loop(log2 n steps)
            var middle = (lo + hi) // 2
            if x[order[middle]] <= x[i]:
                lo = middle + 1
            else:
                hi = middle
        if lo > 0 and x[order[lo - 1]] == x[i]:
            raise Error("ValueError: " + where + ": points must all be different")
        order.insert(lo, i)
    var w = List[Float64](length=n, fill=0.0)
    var scale = Float64(max(n - 1, 1)) / (x[order[n - 1]] - x[order[0]]) if n > 1 else 1.0

    def one(k: Int) {mut w, imm x, imm order, imm n, imm d, imm scale}:
        var total = 0.0
        for i in range(max(0, k - d), min(k, n - 1 - d) + 1):  # the d + 1 points from i on that hold point k
            var product = 1.0
            for j in range(i, i + d + 1):
                if j != k:
                    product = product / abs(identical_mul64(x[order[k]] - x[order[j]], scale))
            total += product
        w[order[k]] = total if (k - d) % 2 == 0 else -total

    host_parallelize(one, n, n * (d + 1) * (d + 1) * 8)
    var fields = ip_field(String("wi"))
    var dst = FnF64Ptr(unsafe_from_address=fields.alloc(0, ip_one(n)))
    for k in range(n):  # small-loop(one word a point)
        dst[k] = w[k]
    comptime if HOST_RAN_REPORTS:
        fields.notice(1, host_ran_text(String("interpolate.floater_hormann_weights"), String("the weights' sums"),
                                       String("they are a few products a point, made once a fit")))
    return fields^
