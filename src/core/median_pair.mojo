# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MEDIAN OF AN EVEN COUNT, ONE BODY (lane w931a, 2026-12-26): x_prep/prims.mojo `order_median` (kernels and host) and
SelectFromModel's threshold (core/select_model_rule.mojo) read it. No state."""
from checks.numerics import ftz, identical_mul


@always_inline
def median_of_two(a: Float32, b: Float32) -> Float32:
    """numpy's mean of the two middle words: their float32 sum times 0.5, every word flushed."""
    return ftz(identical_mul(ftz(ftz(a) + ftz(b)), Float32(0.5)))
