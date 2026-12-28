# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""scikit-learn's `monotonic_cst` on the random-split (ExtraTrees) trees (lane w707): one candidate's two child values
from the split search's integer accumulators. The one body of the device's launches (mono_device.mojo) and of the host
column (builder.mojo `_exact_candidate[MONO=True]`), so every column compares the same float32 words. The constraint
itself is the trees' one body, ensemble/monotonic_cst.mojo. GPU-free.

THE VALUE of a child is the float32 its leaf would hold, by the leaf pass's own arithmetic (`_leaf_single_body`,
`set_leaf_predictions_exact_host`): a regressor's mean of the quantized labels times the leaf scale, a binary
classifier's probability of class 0 (the member flips the signs, ensemble/forest_member_run.mojo `_monotonic_words`).

THE CELL (`node_feature_score_*`): `n_acc` int32 words at `at`. A classifier's are its class counts, or weight units;
an unweighted regressor's one word is the label sum; a weighted one's two are the sum of w y and the weight units."""
from checks.numerics import ftz
from ensemble.monotonic_cst import mono_middle, mono_split_ok, mono_value


@always_inline
def _mean(num: Int32, den: Int32, inv_scale: Float32) -> Float32:
    """A regression leaf's value; 0 for one that holds no weight, as the leaf pass stores it."""
    if den == Int32(0):
        return Float32(0.0)
    return ftz(Float32(Int(num)) / Float32(Int(den)) * inv_scale)


@always_inline
def et_mono_values(
    acc_left: MutPointer[Int32, MutAnyOrigin], acc_total: MutPointer[Int32, MutAnyOrigin], at: Int, n_acc: Int,
    classifier: Bool, n_left: Int32, n_total: Int32, inv_scale: Float32,
) -> SIMD[DType.float32, 4]:
    """[left value, right value, 1 when both children hold weight (always 1 for a regressor) else 0, 0]."""
    if classifier:
        var wl = Int32(0)
        var wt = Int32(0)
        for c in range(n_acc):  # small-loop(the classes: two)
            wl += acc_left[unsafe_offset=at + c]
            wt += acc_total[unsafe_offset=at + c]
        var wr = wt - wl
        if wl <= Int32(0) or wr <= Int32(0):
            return SIMD[DType.float32, 4](0.0, 0.0, 0.0, 0.0)
        return SIMD[DType.float32, 4](
            mono_value(Float32(Int(acc_left[unsafe_offset=at])), Float32(Int(wl))),
            mono_value(Float32(Int(acc_total[unsafe_offset=at] - acc_left[unsafe_offset=at])), Float32(Int(wr))), 1.0, 0.0,
        )
    var dl = n_left
    var dt = n_total
    if n_acc == 2:
        dl = acc_left[unsafe_offset=at + 1]
        dt = acc_total[unsafe_offset=at + 1]
    return SIMD[DType.float32, 4](
        _mean(acc_left[unsafe_offset=at], dl, inv_scale), _mean(acc_total[unsafe_offset=at] - acc_left[unsafe_offset=at], dt - dl, inv_scale), 1.0, 0.0,
    )


@always_inline
def et_mono_ok(cst: Int32, lower: Float32, upper: Float32, values: SIMD[DType.float32, 4]) -> Bool:
    """Whether a candidate on a feature of constraint `cst` may split a node of these bounds: scikit-learn's
    `_check_monotonicity`, asked of constrained features only. A child without weight has no value to keep in order."""
    if cst == Int32(0):
        return True
    return values[2] != Float32(0.0) and mono_split_ok(cst, lower, upper, values[0], values[1])


@always_inline
def et_mono_middle(values: SIMD[DType.float32, 4]) -> Float32:
    """scikit-learn's `middle_value` of the winning candidate, the bound a constrained split hands its children."""
    return mono_middle(values[0], values[1])
