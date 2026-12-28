# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE EXPONENTIAL LINK'S AND THE BINARY LOG PAIR'S ONE BODIES (lane w520-s4a): HistGradientBoostingRegressor(loss='poisson')'s prediction,
exp of the raw score (scikit-learn's HalfPoissonLoss log link), in soft binary64 rounded to float32 with the flush
the other links take, so the host column (gbdt/host/gbdt_host_entries_impl.mojo `_entry_exp`) and every device
(gbdt/models/kernel/resident_link.mojo `exp_link_kernel`) write the same words. GPU-free: the host image imports it."""
from checks.numerics import ftz, identical_log, identical_sigmoid
from core.soft_f64 import sf64_div, sf64_exp, sf64_from_f32, sf64_gt, sf64_sub, sf64_to_f32


@always_inline
def exp_link_value(raw: Float32) -> Float32:
    """exp(raw): soft binary64, rounded to float32, flushed."""
    return ftz(sf64_to_f32(sf64_exp(sf64_from_f32(raw))))


@always_inline
def binary_class_value(raw: Float32) -> Float32:
    """(lane w1057) The class code of a binary row as GradientBoosting's predict answers it: 1 above a raw score of 0,
    CatBoost's rule; a subnormal score is 0 on every column."""
    return Float32(1.0) if ftz(raw) > Float32(0.0) else Float32(0.0)


@always_inline
def twice_margin(raw: Float32) -> Float32:
    """(audit w1049a) Twice a raw score, exact in float32: GradientBoostingClassifier(loss='exponential')'s probability of
    class 1 is the sigmoid of it (sklearn/_loss/loss.py ExponentialLoss: expit(2 raw_prediction), the half logit link).
    One body for the device links and the host column's; a subnormal score is 0 on every column."""
    var margin = ftz(raw)
    return margin + margin


# (lane w1067) `pinned_start_centre` and `raw_centred` are gone: a scikit-learn classifier of three classes or more
# holds one score column a class with its starts stored centred (gbdt/metrics/optimal_const_for_loss.mojo
# `class_starts_of_sums`), so decision_function is the raw scores as they are and no predict subtracts a centre from
# every row. Recoverable at 9a4429d5ab.


@always_inline
def class_score_peak(peak: UInt64, score: Float32) -> UInt64:
    """(lane w1067) THE SOFTMAX OVER ONE SCORE COLUMN A CLASS (the scikit-learn classifiers of three classes or more:
    none of their classes is held at 0), three bodies for the device links (gbdt/models/kernel/resident_link.mojo
    `class_softmax_link_kernel`) and the host column's (gbdt/host/gbdt_host_entries_impl.mojo `_entry_sk_link`), in
    soft binary64 as the other probability links: the larger of `peak` and a class's score ..."""
    var wide = sf64_from_f32(score)
    if sf64_gt(wide, peak):
        return wide
    return peak


@always_inline
def class_score_term(score: Float32, peak: UInt64) -> UInt64:
    """... a class's term of the softmax's sum, exp(score - the row's largest score) ..."""
    return sf64_exp(sf64_sub(sf64_from_f32(score), peak))


@always_inline
def class_probability(score: Float32, peak: UInt64, total: UInt64) -> Float32:
    """... and its probability, that term over the sum of the row's terms (added in class order), rounded to float32
    and flushed."""
    return ftz(sf64_to_f32(sf64_div(class_score_term(score, peak), total)))


@always_inline
def log_pair_values(margin: Float32, mut lo: Float32, mut hi: Float32):
    """A binary row's predict_log_proba: the fixed-order log of the pair the binary transform writes
    (gbdt/binary_prediction.mojo: positive = ftz(identical_sigmoid(ftz(margin))), its complement), word for word
    log(predict_proba). GPU-free scalar body: the host twin calls it too."""
    var positive = ftz(identical_sigmoid(ftz(margin)))
    lo = identical_log(ftz(Float32(1) - positive))
    hi = identical_log(positive)
