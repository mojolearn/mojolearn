# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The scalar finish of a Monte Carlo price (lane nf-montecarlo, 2026-12-01): from the two tree sums of the unit
payoffs to the four result words [price, standard error, payoff sum, payoff square sum]. Runs on the host for both
columns (the device column downloads its two sums first), through `price_finish`, so the words are the same. No GPU
import."""
from mcrisk.arith import FPtr
from mcrisk.pricing import PriceParams, price_finish, vanilla


def price_publish(dst: FPtr, total: Float32, total2: Float32, units: Int):
    var res = price_finish(total, total2, units)
    dst[unsafe_offset=0] = res[0]
    dst[unsafe_offset=1] = res[1]
    dst[unsafe_offset=2] = total
    dst[unsafe_offset=3] = total2


def american_publish(dst: FPtr, prm: PriceParams, total: Float32, total2: Float32, units: Int):
    """`price_publish`, then the pinned exercise at t_0: when exercising now pays strictly more than the estimate, the
    price is that payoff and the standard error 0 (mcrisk/pricing.mojo)."""
    price_publish(dst, total, total2, units)
    var now = vanilla(prm.cp, prm.s0, prm.k)
    if now > dst[unsafe_offset=0]:
        dst[unsafe_offset=0] = now
        dst[unsafe_offset=1] = Float32(0)
