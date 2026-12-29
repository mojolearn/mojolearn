# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The two scalar operations of a mutual reachability cell, one body for
the device kernels and the host column: the three-way max and the 1 / alpha
scaling.

The fault arms are patches under hdbscan/checks/sabotage/ (w1084ea_*);
hdbscan/checks/hdbscan_check.mojo's header names the gate each must fail.
"""

from checks.numerics import identical_fmax, identical_mul


@always_inline
def mr_max3(core_row: Float32, core_col: Float32, scaled: Float32) -> Float32:
    """`ReachabilityPostProcess::operator()`, with the pin.

    THEIRS (`cuvs cpp/src/neighbors/detail/reachability.cuh:127-130`):

        return max(core_dists[col], max(core_dists[row], alpha * value));

    OURS is the same expression with `max` spelled `identical_fmax`
    (DEVIATION 1601) and the operand order unchanged, so a reader can
    diff the two line for line. `identical_fmax` under IDENTICAL is
    `portable_fmaxf`, an INTEGER total-order selection that flushes its
    operands, canonicalizes NaN and orders `-0.0` below `+0.0` on every
    vendor; under FAST it is the stdlib `max`, whose zero tie is the
    vendor's own answer, which is what FAST is for.

    THE OPERAND ORDER IS THEIRS AND IS NOT LOAD BEARING UNDER THE PIN. A
    total-order max is commutative and associative, so the three-way
    result is a pure function of the SET `{core_row, core_col, scaled}`.
    That is the property that makes `mr(a,b) == mr(b,a)` hold bit for bit
    and therefore makes the undirected edge order of
    `hierarchy/checks/edge_order.mojo` well defined on this graph.
    Under FAST the order IS load bearing on a `(+0, -0)` pair and the
    lane makes no cross-vendor claim there.
    """
    return identical_fmax(core_col, identical_fmax(core_row, scaled))


@always_inline
def mr_scale(inv_alpha: Float32, value: Float32) -> Float32:
    """`alpha * value` of their functor, where their `alpha` field is the
    caller's `1 / alpha` (`reachability.cuh:222` passes
    `(value_t)1.0 / alpha`). Spelled `identical_mul` so no codegen may
    contract it into the surrounding max chain (DEVIATION 826's reason,
    `numerics.mojo`). At the shipped `alpha = 1.0` the multiplier is
    exactly `1.0` and the product is bit-equal to `value`, so this seam
    moves no bit on the default path."""
    return identical_mul(inv_alpha, value)
