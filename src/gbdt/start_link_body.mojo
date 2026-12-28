# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LINK OF A CLASSIFIER'S STARTING ESTIMATOR (lane w1072; XG_START_LINK): one row's class probabilities, as the
estimator given to GradientBoostingClassifier(init=...) answers them, to the raw scores the boosting starts that row at.
The one body of the host column (gbdt/start_link_host.mojo) and the device (gbdt/start_link_device.mojo).

scikit-learn 1.9.1's `_init_raw_predictions` (sklearn/ensemble/_gb.py): the probabilities (of two classes, the second's)
clipped to [2^-52, 1 - 2^-52], then the loss's link: log(p / (1 - p)) for the log loss, half of it for the exponential
loss, and for more than two classes the log of each class's probability less the mean of those logs
(sklearn/_loss/link.py LogitLink, HalfLogitLink, MultinomialLogit: the log of p over the classes' geometric mean).

In soft binary64 over the exact widening of the float32 probabilities, the mean's sum in class order, one rounding to
float32 at the end: the same words on every vendor and the host column. A probability of exactly 0 or 1 starts at the
clip's score, about -36.04 and 36.04. No state."""
from checks.numerics import ftz
from core.soft_f64 import (
    SF64_ONE, SF64_ZERO, sf64_add, sf64_div, sf64_from_f32, sf64_from_int, sf64_gt, sf64_is_nan, sf64_log, sf64_lt, sf64_mul,
    sf64_sub, sf64_to_f32,
)

#: the links: the log loss of two classes, the exponential loss, more than two classes
comptime GB_START_LOGIT = 1
comptime GB_START_HALF_LOGIT = 2
comptime GB_START_MULTINOMIAL = 3

#: 2^-52, 1 - 2^-52 and 0.5
comptime _LOW = UInt64(0x3CB0000000000000)
comptime _HIGH = UInt64(0x3FEFFFFFFFFFFFFE)
comptime _HALF = UInt64(0x3FE0000000000000)


def gb_start_columns(code: Int, cols: Int) -> Int:
    """The score columns link `code` writes of `cols` class probabilities a row; 0 for a link that takes no such row."""
    if code == GB_START_LOGIT or code == GB_START_HALF_LOGIT:
        return 1 if cols == 2 else 0
    return cols if code == GB_START_MULTINOMIAL and cols > 2 else 0


@always_inline
def _clipped(p: Float32) -> UInt64:
    var v = sf64_from_f32(p)
    if sf64_is_nan(v):
        return v  # (as numpy's clip)
    if sf64_lt(v, _LOW):
        return _LOW
    return _HIGH if sf64_gt(v, _HIGH) else v


@always_inline
def gb_start_row[code: Int](
    proba: MutPointer[Float32, MutAnyOrigin], planes: MutPointer[Float32, MutAnyOrigin], row: Int, n: Int, cols: Int,
):
    """Row `row`'s starting scores, one a plane of `n` rows, from its `cols` probabilities (row-major at `proba`)."""
    comptime if code == GB_START_MULTINOMIAL:
        var total = SF64_ZERO
        for k in range(cols):  # small-loop(the classes, summed in their order)
            total = sf64_add(total, sf64_log(_clipped(proba.unsafe_load(row * cols + k))))
        var mean = sf64_div(total, sf64_from_int(cols))
        for k in range(cols):  # small-loop(the classes)
            var score = sf64_sub(sf64_log(_clipped(proba.unsafe_load(row * cols + k))), mean)
            planes.unsafe_store(k * n + row, ftz(sf64_to_f32(score)))
    else:
        var p = _clipped(proba.unsafe_load(row * cols + 1))
        var score = sf64_log(sf64_div(p, sf64_sub(SF64_ONE, p)))
        comptime if code == GB_START_HALF_LOGIT:
            score = sf64_mul(_HALF, score)
        planes.unsafe_store(row, ftz(sf64_to_f32(score)))
