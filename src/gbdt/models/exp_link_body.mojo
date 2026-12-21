# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE EXPONENTIAL LINK'S AND THE BINARY LOG PAIR'S ONE BODIES (lane w520-s4a): HistGradientBoostingRegressor(loss='poisson')'s prediction,
exp of the raw score (scikit-learn's HalfPoissonLoss log link), in soft binary64 rounded to float32 with the flush
the other links take, so the host column (gbdt/host/gbdt_host_entries_impl.mojo `_entry_exp`) and every device
(gbdt/models/kernel/resident_link.mojo `exp_link_kernel`) write the same words. GPU-free: the host image imports it."""
from checks.numerics import ftz, identical_log, identical_sigmoid
from core.soft_f64 import sf64_exp, sf64_from_f32, sf64_to_f32


@always_inline
def exp_link_value(raw: Float32) -> Float32:
    """exp(raw): soft binary64, rounded to float32, flushed."""
    return ftz(sf64_to_f32(sf64_exp(sf64_from_f32(raw))))
@always_inline
def log_pair_values(margin: Float32, mut lo: Float32, mut hi: Float32):
    """A binary row's predict_log_proba: the fixed-order log of the pair the binary transform writes
    (gbdt/binary_prediction.mojo: positive = ftz(identical_sigmoid(ftz(margin))), its complement), word for word
    log(predict_proba). GPU-free scalar body: the host twin calls it too."""
    var positive = ftz(identical_sigmoid(ftz(margin)))
    lo = identical_log(ftz(Float32(1) - positive))
    hi = identical_log(positive)
