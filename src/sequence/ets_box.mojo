# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE BOX OF AN ETS FIT'S SMOOTHING PARAMETERS, once: the starting alpha of a fit that estimates it, and the upper bounds
of beta and gamma made of the alpha the search starts from (statsforecast's `initparam`: beta <= alpha, gamma <=
1 - alpha). Read by the fits (sequence/ets.mojo, ets_spec.mojo, ets_team.mojo) and by the derivative rule of a forecast
through its fit (tsa/rules_series.mojo), which must know bit for bit the number the search's clamp writes. A leaf: it
imports the float32 operations alone. No launch, no state."""
from sequence.ops import add, div, fma3, mul, sub

#: the least and the greatest a smoothing parameter may be
comptime ETS_SMOOTH_LOW = Float32(1e-4)
comptime ETS_SMOOTH_HIGH = Float32(0.9999)


@always_inline
def ets_start_alpha(seasonal: Bool, m: Int) -> Float32:
    """The alpha a search starts from: a fifth of the way into its box, over the period with a season."""
    var wide = sub(ETS_SMOOTH_HIGH, ETS_SMOOTH_LOW)
    if seasonal:
        return add(ETS_SMOOTH_LOW, div(mul(Float32(0.2), wide), Float32(m)))
    return fma3(Float32(0.2), wide, ETS_SMOOTH_LOW)


@always_inline
def ets_beta_high(alpha: Float32) -> Float32:
    """beta's upper bound for a search that starts from (or is given) `alpha`."""
    return ETS_SMOOTH_HIGH if ETS_SMOOTH_HIGH < alpha else alpha


@always_inline
def ets_gamma_high(alpha: Float32) -> Float32:
    """gamma's upper bound for a search that starts from (or is given) `alpha`."""
    var rest = sub(Float32(1.0), alpha)
    return ETS_SMOOTH_HIGH if ETS_SMOOTH_HIGH < rest else rest
