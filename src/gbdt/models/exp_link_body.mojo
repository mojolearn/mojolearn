# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE EXPONENTIAL LINK'S ONE BODY (lane w520-s4a): HistGradientBoostingRegressor(loss='poisson')'s prediction,
exp of the raw score (scikit-learn's HalfPoissonLoss log link), in soft binary64 rounded to float32 with the flush
the other links take, so the host column (gbdt/host/gbdt_host_entries_impl.mojo `_entry_exp`) and every device
(gbdt/models/kernel/resident_link.mojo `exp_link_kernel`) write the same words. GPU-free: the host image imports it."""
from checks.numerics import ftz
from core.soft_f64 import sf64_exp, sf64_from_f32, sf64_to_f32


@always_inline
def exp_link_value(raw: Float32) -> Float32:
    """exp(raw): soft binary64, rounded to float32, flushed."""
    return ftz(sf64_to_f32(sf64_exp(sf64_from_f32(raw))))
