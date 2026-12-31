# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The weights of Floater and Hormann's rational interpolant (lane w804, 2026-12-23): scipy.interpolate's
FloaterHormannInterpolator. The interpolant is the barycentric formula with these weights, so its values are
interpolate/field_entry.mojo's `fn_polynomial`; only the weights are new, one unit a node on the column
(interpolate/field_cells.mojo `ic_rational`), over the nodes put in rising order: on the host, or, of nodes that lie on the
device, there. No state."""
from core.device_lent import LentAnswers
from core.fn_entry_kit import FnF64Ptr, FnIntPtr, FnResult
from interpolate.admit import (
    InterpArray, IP_P, ORDER_BROKEN, ORDER_RISES, ip_field, ip_needed, ip_one, ip_outside,
)
from interpolate.places import Places
from interpolate.run import InterpRun
from interpolate.words import IC_RATIONAL, IC_RATIONAL_BACK, IC_TAKE, InterpArgs

#: The largest float64, and the least normal one.
comptime _MOST = Float64(1.7976931348623157e308)
comptime _LEAST = Float64(2.2250738585072014e-308)


def _scale_back(scale: Float64, d: Int) -> Float64:
    """scale^d. The cell counts lengths in mean gaps, so that no product of d of them leaves float64's range. The definition
    (SciPy's `weights`) has the plain lengths: every weight times this. Where that leaves the range the weights stay as they are,
    for the formula cancels a factor of them all (SciPy's are then infinite or 0 and its interpolant NaN)."""
    var back = Float64(1.0)
    for _ in range(d):  # small-loop(the degree)
        back = back * scale
    return back


def fn_floater_hormann_weights[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """floater_hormann_weights(points, d): array 0 the points; int IP_P d. The points may come in any order."""
    var where = String("mojolearn.interpolate.floater_hormann_weights")
    var given = InterpArray(a, q, 0)
    ip_needed(given, where, String("points"))
    if len(given.dims) != 1:
        raise Error("ValueError: " + where + ": points must be 1-dimensional")
    var n = given.count()
    var d = q[unsafe_offset=IP_P]
    if n == 0:
        raise Error("ValueError: " + where + ": points is empty")
    if d < 0 or d >= n:
        raise Error("ValueError: `d` must satisfy 0 <= d < n")
    if given.lent:
        return _weights_there[DEVICE](given, n, d, where)
    var x = given.numbers()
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
    var back = _scale_back(scale, d)
    var least = abs(made[0])
    var most = least
    for k in range(1, n):  # small-loop(the points)
        least = min(least, abs(made[k]))
        most = max(most, abs(made[k]))
    if not (least * back >= _LEAST and most * back <= _MOST):
        back = 1.0
    for k in range(n):  # PACK: the weights in the points' own order
        dst[unsafe_offset=order[k]] = made[k] * back
    return fields^


def _weights_there[DEVICE: Bool](given: InterpArray, n: Int, d: Int, where: String) raises -> FnResult:
    """The weights of points that lie on the device: sorted there where they do not rise, and each weight put at its point's own
    place by the launch that scales it."""
    var x = Places(given, where, String("points"))
    if x.state == ORDER_BROKEN:
        raise Error("ValueError: " + where + ": points must be finite")
    # the points as given, in rising order; the weights; their sizes; scale and its power; the answer
    var rising_at = n
    var made_at = 2 * n
    var sizes_at = 3 * n
    var scale_at = 4 * n
    var out_at = scale_at + 2
    var run = InterpRun[DEVICE](out_at + n)
    var sorts = x.state != ORDER_RISES
    var low = x.low
    var high = x.high
    if sorts:
        x.lay(run, 0)
        run.sort_places(0, n)
        run.run[IC_TAKE](n, 1, InterpArgs(0, rising_at, 0, 0, n, n, 0, 0, 0, 1))
        var rising = Places(InterpArray(run.address(rising_at), ip_one(n), True), where, String("points"))
        if rising.state != ORDER_RISES:
            raise Error("ValueError: " + where + ": points must all be different")
        low = rising.low
        high = rising.high
    else:
        x.lay(run, rising_at)
    var scale = Float64(n - 1) / (high - low) if n > 1 else 1.0
    var back = _scale_back(scale, d)
    var words: List[Float64] = [scale, back]
    run.put(scale_at, words^)
    run.run[IC_RATIONAL](n, 2 * (d + 1) * (d + 1), InterpArgs(rising_at, 0, made_at, scale_at, n, d))
    var args = InterpArgs(made_at, out_at, scale_at + 1, sizes_at, 1 if sorts else 0)
    run.run[IC_RATIONAL_BACK](n, 2, args)
    var sizes = InterpArray(run.address(sizes_at), ip_one(n), True)
    if ip_outside(sizes, 0, 1, n, _LEAST, _MOST):
        run.put(scale_at + 1, List[Float64](length=1, fill=1.0))
        run.run[IC_RATIONAL_BACK](n, 2, args)
    var fields = ip_field(String("wi"))
    var kept = LentAnswers(True)
    run.take(out_at, n, kept.alloc(fields, 0, ip_one(n)), True)
    run.finish()
    kept.give(fields)
    return fields^
