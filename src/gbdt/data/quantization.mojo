# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Borders for a column that may contain NaN, and the bin a NaN lands in.

Reference: `CalcQuantization` (`catboost/libs/data/quantization.cpp:300-346`)
and the NaN half of the apply-time quantizer
(`libs/model/cpu/quantization.h:368-409`) (CatBoost `54a8143a`).

## The whole mechanism is a SENTINEL BORDER, and nothing downstream knows

There is no NaN branch in their histogram kernels, their scorer, their
partitioner or their GPU evaluator. NaN is handled entirely in
quantization, and everything after it sees an ordinary bin index. That is
what makes this cheap to implement and it is worth stating plainly, because the
opposite -- a NaN flag threaded through the tree -- is what one would
otherwise build.

Their `CalcQuantization` (`:321-346`), in full:

    int nonNanValuesBorderCount = binarizationOptions.BorderCount;
    if (hasNans) {
        *nanMode = binarizationOptions.NanMode;
        --nonNanValuesBorderCount;              // ONE BORDER IS SPENT
    } else {
        *nanMode = ENanMode::Forbidden;
    }
    ... BestSplit(values, nonNanValuesBorderCount) ...
    if (*nanMode == ENanMode::Min) {
        Borders.insert(Borders.begin(), numeric_limits<float>::lowest());
    } else if (*nanMode == ENanMode::Max) {
        Borders.push_back(numeric_limits<float>::max());
    }

**A COLUMN WITH NaNs GETS ONE FEWER REAL BORDER**, and that is not a
rounding detail: `border_count` is a budget for the whole column, and the
NaN bin comes out of it rather than being added to it. An implementation that inserted
the sentinel WITHOUT the decrement would hand the histogram one more bin
than the caller asked for, which changes the grid policy a feature lands in
(`grid_policy.mojo:83` is a step function) and therefore which kernel reads
it.

## Why a sentinel works, and why apply substitutes infinities instead

Quantization is `sum over borders of (value > border)`. NaN compares false
against everything, so a NaN naturally scores 0 -- which IS the Min answer,
and is why `Min` needs no comparison change at all. `Max` does: NaN would
still score 0 and land at the bottom.

Their evaluator solves both with one substitution rather than two paths
(`cpu/quantization.h:385-408`): replace NaN with `-infinity` for `AsFalse`
and `+infinity` for `AsTrue`, then run the ordinary comparison.

    -inf > lowest()  is false  ->  bin 0                       (Min)
    +inf > max()     is true   ->  bin len(borders)            (Max)

This implementation takes the substitution for BOTH sides -- learn and apply -- so the
one comparison kernel it already has is untouched, and the learn and apply
paths agree by construction rather than by two implementations that have to
be kept in step.
"""

from std.math import inf
from core.host_finite_scan import host_any_nan_unit

from gbdt.grid_creator.binarization import (
    BORDER_TYPE_GREEDY_LOG_SUM,
    best_split,
    select_borders,
)
from gbdt.options.data_processing_options import (
    NAN_MODE_FORBIDDEN,
    NAN_MODE_MAX,
    NAN_MODE_MIN,
)

#: `TFloatFeature::ENanValueTreatment` (`libs/model/features.h:51-55`), what
#: a MODEL records so its apply path can reproduce the learn-time bin.
comptime NAN_TREATMENT_AS_IS = 0
comptime NAN_TREATMENT_AS_FALSE = 1
comptime NAN_TREATMENT_AS_TRUE = 2


def has_nans(values: List[Float32]) -> Bool:
    """Their `denseData->GetData()->Find(isnan)`
    (`quantized_features_info.cpp:210-211`)."""
    # One feature column, a unit of the per-column quantization split: the
    # shared any-NaN SIMD pass on this thread (was a scalar `v != v` loop).
    return host_any_nan_unit(values)


def compute_nan_mode(values: List[Float32], nan_mode_option: Int) -> Int:
    """`ComputeNanMode` (`quantized_features_info.cpp:202-239`).

    A column with no NaN is `Forbidden` no matter what was asked, which is
    what keeps the border budget intact for every column that does not need
    a NaN bin.
    """
    if nan_mode_option == NAN_MODE_FORBIDDEN:
        return NAN_MODE_FORBIDDEN
    if has_nans(values):
        return nan_mode_option
    return NAN_MODE_FORBIDDEN


def nan_value_treatment(nan_mode: Int) -> Int:
    """`CreateFloatFeatures` (`private/libs/algo/helpers.cpp:56-64`):

        Min -> AsFalse, HasNans = true
        Max -> AsTrue,  HasNans = true
        (otherwise the default, AsIs, HasNans = false)
    """
    if nan_mode == NAN_MODE_MIN:
        return NAN_TREATMENT_AS_FALSE
    if nan_mode == NAN_MODE_MAX:
        return NAN_TREATMENT_AS_TRUE
    return NAN_TREATMENT_AS_IS


def nan_substitution(treatment: Int) -> Float32:
    """The value their evaluator puts in a NaN's place
    (`cpu/quantization.h:385-408`). Only meaningful for the two treatments
    that substitute; `AsIs` never reaches a substitution because a NaN
    under it is an error."""
    if treatment == NAN_TREATMENT_AS_TRUE:
        return Float32(inf[DType.float32]())
    return Float32(-inf[DType.float32]())


def calc_quantization(
    var values: List[Float32], border_count: Int, nan_mode_option: Int,
    border_type: Int = BORDER_TYPE_GREEDY_LOG_SUM,
    flush_subnormals: Bool = False,
) raises -> Tuple[List[Float32], Int]:
    """`CalcQuantization` (`quantization.cpp:300-346`).

    Returns the borders WITH the sentinel already in them, and the mode the
    column RESOLVED to. `values` is consumed, as their `featureValues` is.
    `border_type` is `feature_border_type` (`binarization.mojo`'s
    `BORDER_TYPE_*`): the default is `best_split`, exactly as before; the
    other six are `select_borders`, whose flush does not depend on the
    calling thread's floating point mode.
    """
    # Upstream CalcQuantizationAndNanMode checks this BEFORE BestSplit
    # filters NaNs (54a8143a, libs/data/quantization.cpp:315-320).
    if nan_mode_option == NAN_MODE_FORBIDDEN and has_nans(values):
        raise Error(
            "There are nan factors and nan values for float features are"
            " not allowed. Set nan_mode != Forbidden."
        )
    var nan_mode = compute_nan_mode(values, nan_mode_option)

    var non_nan_border_count = border_count
    if nan_mode != NAN_MODE_FORBIDDEN:
        non_nan_border_count -= 1

    var borders = List[Float32]()
    if non_nan_border_count > 0:
        # `BestSplit` already drops NaNs -- their `filterNans`
        if border_type == BORDER_TYPE_GREEDY_LOG_SUM:
            borders = best_split(
                values^, non_nan_border_count, flush_subnormals
            )
        else:
            borders = select_borders(
                values^, non_nan_border_count, border_type
            )

    if nan_mode == NAN_MODE_MIN:
        # `numeric_limits<float>::lowest()`, which is -FLT_MAX and NOT
        # -infinity: the substituted `-inf` must compare FALSE against it,
        # and `-inf > -inf` is false while `-inf > -FLT_MAX` is also false,
        # so either would work here -- but a real value equal to -FLT_MAX
        # must land ABOVE the NaN bin, and only the finite bound gives it
        # that. Theirs is the finite one.
        var with_nan = List[Float32]()
        with_nan.append(Float32(-3.4028234663852886e38))
        for i in range(len(borders)):
            with_nan.append(borders[i])
        borders = with_nan^
    elif nan_mode == NAN_MODE_MAX:
        borders.append(Float32(3.4028234663852886e38))

    return (borders^, nan_mode)


#: The most categories of a one-hot column: its codes 0 .. 254 are the cells of a one-byte column
#: (gbdt/gpu_data/grid_policy.mojo `policy_max_folds`, 255), and the value 255 is left for a code no cell holds.
comptime ONE_HOT_MAX_CATEGORIES = 255


def one_hot_grid_borders(categories: Int) -> List[Float32]:
    """THE GRID OF A ONE-HOT COLUMN, written once (audit w1070a; the device's `_quantize_training_columns` and its
    one-hot arm of `train`, the host's `gbdt_host_one_hot_grid` and `gbdt_ctr_host_prelude` each restated it): a column
    of the dense codes 0 .. categories - 1 takes ONE BORDER A CATEGORY, `code + 0.5`, so code c is bin c and a code at
    or past `categories` (a category the fit did not see: core/category_map.mojo gives it the code `categories`) is
    the bin `categories`, which equals no fitted category and has no histogram cell (`one_hot_grid_folds`).

    It was one border fewer (`categories - 1`): the unseen code then fell into the last fitted category's bin and a
    predict read an unseen category as that category, against the category map's rule and CatBoost's (a value that
    matches no one-hot category takes the not-equal side of every split on the column). The fold count and so the
    layout, the histograms and every fitted tree are the ones they were; only the bin of a code past the fitted ones
    moved. A column of one category is constant: no border and no fold, as before. Model structure (at most
    `ONE_HOT_MAX_CATEGORIES` words), once per one-hot column of a fit."""
    var bs = List[Float32]()
    if categories >= 2:
        for c in range(categories):  # small-loop(the categories of one one-hot column, at most 255)
            bs.append(Float32(c) + Float32(0.5))
    return bs^


def one_hot_grid_folds(categories: Int) -> Int:
    """The fold count (the histogram cells) of a one-hot column of `categories` dense codes: one cell a category, 0 for
    a column of one category. The grid holds as many borders (`one_hot_grid_borders`): the last bin, a code past the
    fitted ones, has no cell, as the last bin of an ordered column has none."""
    return categories if categories >= 2 else 0


def warm_sets_grid_check(fold_counts: List[Int], one_hot: List[Bool], set_counts: List[Int]) raises:
    """(audit w1070a) A WARM fit with category-set columns (scikit-learn's categorical_features under
    warm_start=True) takes the kept model's grid, as every warm fit does; its rows are coded with the kept model's
    category map (gbdt/gbdt_member.mojo `_fit_body`, `sets_kept`), so each set column's categories (`set_counts[f]`,
    0 for any other column) must be the cells the kept grid gives that column (`fold_counts[f]`). One statement for
    the device trainer and both host drivers; a few compares, once per such fit. `one_hot`: this fit's set columns."""
    for f in range(len(fold_counts)):  # small-loop(one flag per column, once per warm categorical fit)
        if f >= len(one_hot) or not one_hot[f]:
            continue
        var count = set_counts[f] if f < len(set_counts) else 0
        if fold_counts[f] != one_hot_grid_folds(count):
            raise Error(
                "a warm start keeps the first fit's categories: categorical feature " + String(f) + " has "
                + String(count) + " in this fit and " + String(fold_counts[f]) + " cells in the kept model's grid"
            )
