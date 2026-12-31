# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SAVITZKY-GOLAY WEIGHTS: the least-squares polynomial of a window, or a derivative of it, at one place (lane w752; a leaf
of its own since lane w1332, for signal/samples_fn_entry.mojo and the identification of sindy/). The polynomials orthogonal
over the window's places are made by their three-term recurrence, so no system is solved and a long window or a high order
loses no digits; SciPy solves the powers' normal problem by lstsq, the same weights.

A few dozen numbers of the call's integers, on the host on every column. No state."""
from signal.sig_math import m64


def savgol_row(window: Int, order: Int, deriv: Int, delta: Float64, pos: Float64) -> List[Float64]:
    """The weight of each place of the window in the deriv-th derivative at place `pos` of its polynomial (module note)."""
    var made = List[Float64](length=window, fill=Float64(0))
    if deriv > order:
        return made^
    # places scaled into [-1, 1] about the window's middle
    var middle = Float64(window - 1) * 0.5
    var scale = 2.0 / Float64(window)
    var x = List[Float64]()
    for j in range(window):  # small-loop(the window)
        x.append((Float64(j) - middle) * scale)
    var t = (pos - middle) * scale
    var p0 = List[Float64](length=window, fill=Float64(0))
    var p1 = List[Float64](length=window, fill=Float64(1))
    var d0 = List[Float64](length=deriv + 1, fill=Float64(0))
    var d1 = List[Float64](length=deriv + 1, fill=Float64(0))
    d1[0] = Float64(1)
    var norm0 = Float64(1.0)
    for k in range(order + 1):  # small-loop(the degrees)
        var norm = Float64(0.0)
        for j in range(window):  # small-loop(the window)
            norm += m64(p1[j], p1[j])
        var weight = d1[deriv] / norm
        for j in range(window):  # small-loop(the window)
            made[j] += m64(weight, p1[j])
        # p_{k+1} = x p_k - (|p_k|^2 / |p_{k-1}|^2) p_{k-1}, and the same relation differentiated
        var ratio = norm / norm0 if k > 0 else Float64(0.0)
        for j in range(window):  # small-loop(the window)
            var up = m64(x[j], p1[j]) - m64(ratio, p0[j])
            p0[j] = p1[j]
            p1[j] = up
        for m in range(deriv, -1, -1):  # small-loop(the derivatives, the highest first: each reads the one below)
            var up = m64(t, d1[m]) - m64(ratio, d0[m])
            if m > 0:
                up += m64(Float64(m), d1[m - 1])
            d0[m] = d1[m]
            d1[m] = up
        norm0 = norm
    var factor = Float64(1.0)
    for _ in range(deriv):  # small-loop(the derivatives)
        factor = m64(factor, scale / delta)
    for j in range(window):  # small-loop(the window)
        made[j] = m64(made[j], factor)
    return made^
