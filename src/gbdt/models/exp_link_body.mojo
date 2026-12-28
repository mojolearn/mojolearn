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


def pinned_start_centre(bias: Float64, bias_rest: List[Float64], dim: Int) -> Float32:
    """(lane w1049) The centre of a MultiClass model's starting scores: their mean over all dim + 1 classes, the pinned
    last class's start being 0 (`bias` is column 0's, `bias_rest` the others'; empty: every column starts at `bias`).
    scikit-learn starts a multinomial fit at the log of each class's share LESS THEIR MEAN (sklearn/_loss/link.py
    MultinomialLogit: the symmetric link), where this learner holds the last class at 0: decision_function and
    staged_decision_function subtract this centre from every class's score, the pinned one's too (`raw_centred`), so a
    model of no trees answers the reference's own starting scores. The probabilities do not see a constant added to
    every class. 0 for a model that starts at 0 (init='zero'). A few adds once per call, in binary64."""
    var total = bias
    if len(bias_rest) == 0:
        total = bias * Float64(dim)
    else:
        for d in range(len(bias_rest)):  # small-loop(the output columns' starting scores)
            total += bias_rest[d]
    return Float32(total / Float64(dim + 1))


@always_inline
def raw_centred(raw: Float32, centre: Float32) -> Float32:
    """One class's raw score as decision_function answers it: less the starting scores' centre
    (`pinned_start_centre`); one float32 subtraction, flushed, the same on the host column and every device."""
    return ftz(raw - centre)


@always_inline
def log_pair_values(margin: Float32, mut lo: Float32, mut hi: Float32):
    """A binary row's predict_log_proba: the fixed-order log of the pair the binary transform writes
    (gbdt/binary_prediction.mojo: positive = ftz(identical_sigmoid(ftz(margin))), its complement), word for word
    log(predict_proba). GPU-free scalar body: the host twin calls it too."""
    var positive = ftz(identical_sigmoid(ftz(margin)))
    lo = identical_log(ftz(Float32(1) - positive))
    hi = identical_log(positive)
