# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STEP AND THE METHOD OF A SAMPLED SYSTEM (lane w1296): what control.c2d and its derivative rule both read of Ts, prewarp_frequency and
method, once. A leaf."""
from core.d64_words import dv, dw
from core.special_elem_d64 import sx_sincos


def sampled_method(code: Int) -> String:
    """signal.cont2discrete's word of c2d's method `code` (core/schema/functions/control.json)."""
    var words: List[String] = ["zoh", "bilinear", "euler", "backward_diff", "gbt", "foh", "impulse"]
    return words[code].copy()


def sampled_step(step: Float64, warp: Float64) raises -> Float64:
    """Ts, or with a frequency `warp` the step whose bilinear form keeps the response there: 2 tan(warp Ts / 2) / warp. A number that is not
    above 0 says the frequency is not below pi / Ts."""
    if warp == 0.0:
        return step
    var turned = sx_sincos(dw(warp * step / 2.0))
    if warp * step >= 3.141592653589793:
        return -1.0
    return 2.0 * (dv(turned[0]) / dv(turned[1])) / warp
