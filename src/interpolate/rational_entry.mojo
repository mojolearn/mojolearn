# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The weights of Floater and Hormann's rational interpolant (lane w804, 2026-12-23): scipy.interpolate's
FloaterHormannInterpolator. The interpolant is the barycentric formula with these weights, so its values are
interpolate/field_entry.mojo's `fn_polynomial`; only the weights are new, one unit a node on the column
(interpolate/field_cells.mojo `ic_rational`), over the nodes put in rising order on the host. No state."""
from core.fn_entry_kit import FnF64Ptr, FnIntPtr, FnResult
from interpolate.admit import InterpArray, IP_P, ip_field, ip_line, ip_one
from interpolate.run import InterpRun
from interpolate.words import IC_RATIONAL, InterpArgs


def fn_floater_hormann_weights[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """floater_hormann_weights(points, d): array 0 the points; int IP_P d. The points may come in any order."""
    var where = String("mojolearn.interpolate.floater_hormann_weights")
    var x = ip_line(InterpArray(a, q, 0), where, String("points"))
    var n = len(x)
    var d = q[unsafe_offset=IP_P]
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
    var rising = List[Float64](capacity=n)
    for k in range(n):  # small-loop(the points)
        rising.append(x[order[k]])
    var scale = Float64(n - 1) / (rising[n - 1] - rising[0]) if n > 1 else 1.0
    var run = InterpRun[DEVICE](2 * n + 1)
    run.put(0, rising^)
    run.put(2 * n, List[Float64](length=1, fill=scale))
    run.run[IC_RATIONAL](n, 2 * (d + 1) * (d + 1), InterpArgs(0, 0, n, 2 * n, n, d))
    var made = run.values(n, n)
    var fields = ip_field(String("wi"))
    var dst = FnF64Ptr(unsafe_from_address=fields.alloc(0, ip_one(n)))
    # The cell counts lengths in mean gaps, so that no product of d of them leaves float64's range. The definition (SciPy's
    # `weights`) has the plain lengths: every weight times scale^d. Where that leaves the range the weights stay as they are, for the
    # formula cancels a factor of them all (SciPy's are then infinite or 0 and its interpolant NaN).
    var back = Float64(1.0)
    for _ in range(d):  # small-loop(the degree)
        back = back * scale
    var least = abs(made[0])
    var most = least
    for k in range(1, n):  # small-loop(the points)
        least = min(least, abs(made[k]))
        most = max(most, abs(made[k]))
    if not (least * back >= 2.2250738585072014e-308 and most * back <= 1.7976931348623157e308):
        back = 1.0
    for k in range(n):  # PACK: the weights in the points' own order
        dst[unsafe_offset=order[k]] = made[k] * back
    return fields^
