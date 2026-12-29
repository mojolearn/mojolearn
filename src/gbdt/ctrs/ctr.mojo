# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CTR types, configurations and priors.

Reference: `catboost/cuda/ctrs/ctr.h` plus the enum and the two predicate
tables it leans on, `catboost/private/libs/ctr_description/ctr_type.{h,cpp}`
and `catboost/private/libs/ctr_description/ctr_config.h` (CatBoost
`54a8143a`).

A CTR turns a categorical column into a NUMERIC column the histogram
kernels can already split on. Their GPU `simple_ctr` default is TWO
calcers, and the difference between them is the whole design:

* `FeatureFreq` -- `count / (n + 1)`. Never looks at the target, so it is
  permutation INDEPENDENT and can be computed once, before training.
* `Borders` -- an ORDERED TARGET STATISTIC. For each row, the mean of the
  binarized target over the rows that PRECEDE it in the learn permutation
  and share its category. Permutation DEPENDENT, and the thing that makes
  CatBoost a distinct algorithm rather than a GBDT with frequency
  encoding.

## THE PRIOR FAN-OUT, which is why a `Borders` cat feature is THREE columns

`GetDefaultPriors` (`cat_feature_options.cpp:117-129`) returns

    Borders / Buckets / BinarizedTargetMeanValue -> {{0,1}, {0.5,1}, {1,1}}
    FeatureFreq / Counter                        -> {{0.0,1}}
    FloatTargetMeanValue                         -> {{0,1}}

and `CreateCtrConfigsFromDescription`
(`cuda/data/binarizations_manager.cpp:394-433`) emits ONE `TCtrConfig` per
(prior x target bin). So under the GPU defaults one categorical feature
becomes

    3 Borders columns  (three priors x one target bin)
  + 1 FeatureFreq column
  = 4 numeric columns

and an implementation that emits one column per cat feature is not slightly off, it is
missing two thirds of the information their learner splits on. Confirmed
against CatBoost's own resolved options: a CPU fit's `cat_feature_params`
prints `priors [[0,1],[0.5,1],[1,1]]` for the Borders description and
`[[0,1]]` for its counter.

`ParamId` is the target bin index. `numBins` is `TargetBorders.size()` for
Borders and `TargetBorders.size() + 1` for Buckets
(`binarizations_manager.cpp:415-419`), so at the GPU default of ONE target
border, Borders emits ParamId 0 only and the fan-out is the priors alone.

## The two shifts

`GetNumeratorShift` is `Prior[0]` and `GetDenumeratorShift` is `Prior[1]`
(`ctr.h:75-81`); every calcer in this directory divides
`(statistic + numerator) / (weight + denumerator)`.
"""


# --- ECtrType (`ctr_description/ctr_type.h:3-11`) ------------------------
#
# THEIR ORDER AND THEIR VALUES, so a number read out of one of their configs
# means the same thing here.

comptime CTR_BORDERS = 0
comptime CTR_BUCKETS = 1
comptime CTR_BINARIZED_TARGET_MEAN_VALUE = 2
comptime CTR_FLOAT_TARGET_MEAN_VALUE = 3
comptime CTR_COUNTER = 4
comptime CTR_FEATURE_FREQ = 5


def ctr_type_name(t: Int) -> String:
    if t == CTR_BORDERS:
        return String("Borders")
    if t == CTR_BUCKETS:
        return String("Buckets")
    if t == CTR_BINARIZED_TARGET_MEAN_VALUE:
        return String("BinarizedTargetMeanValue")
    if t == CTR_FLOAT_TARGET_MEAN_VALUE:
        return String("FloatTargetMeanValue")
    if t == CTR_COUNTER:
        return String("Counter")
    if t == CTR_FEATURE_FREQ:
        return String("FeatureFreq")
    return String("CtrTypesCount")


def need_target_classifier(t: Int) raises -> Bool:
    """`NeedTargetClassifier` (`ctr_type.cpp:26-42`). This is the predicate
    that decides whether TARGET BINARIZATION has to run at all."""
    if t == CTR_FEATURE_FREQ or t == CTR_COUNTER or (
        t == CTR_FLOAT_TARGET_MEAN_VALUE
    ):
        return False
    if (
        t == CTR_BUCKETS
        or t == CTR_BORDERS
        or t == CTR_BINARIZED_TARGET_MEAN_VALUE
    ):
        return True
    raise Error("Unknown ctr type " + ctr_type_name(t))


def ctr_reads_target(t: Int) -> Bool:
    """`IsPermutationDependentCtrType` (`ctr_type.cpp:44-58`) for a type a fit
    was admitted with (`is_served_ctr_type`): Borders, Buckets and
    BinarizedTargetMeanValue read the binarized target in the permutation's
    order; FeatureFreq and Counter count rows, one pass whatever the order."""
    return t != CTR_FEATURE_FREQ and t != CTR_COUNTER


def any_ctr_reads_target(configs: List[TCtrConfig]) -> Bool:
    """(lane w1089g) Whether a config of the list reads the target."""
    for c in range(len(configs)):  # small-loop(configs: CTR configs)
        if ctr_reads_target(configs[c].ctr_type):
            return True
    return False


def is_served_ctr_type(t: Int) -> Bool:
    """(lane w1089g) The CTR types a fit computes on every column: every type
    but FloatTargetMeanValue, which CatBoost's CPU trainer refuses."""
    return t >= CTR_BORDERS and t <= CTR_FEATURE_FREQ and t != CTR_FLOAT_TARGET_MEAN_VALUE


def ctr_mean_scale(config: TCtrConfig) -> Float32:
    """(lane w1089g) What a config's row count and its prior are counted in.
    BinarizedTargetMeanValue's statistic is the mean over the rows of
    `class / B`, `B` the target's borders (its `param_id`,
    `TCatFeatureParams._configs_from`). It is computed as

        (sum of the classes + B * prior) / (B * rows + B * prior weight)

    whose sums are whole numbers, so no order of the additions reaches the
    bits; the model's table holds the two sums (`ctr_value_table.mojo`). 1 for
    every other type."""
    if config.ctr_type == CTR_BINARIZED_TARGET_MEAN_VALUE:
        return Float32(config.param_id)
    return Float32(1.0)


def split_ctr_configs(
    configs: List[TCtrConfig],
    mut independent_slots: List[Int],
    mut dependent_slots: List[Int],
    mut independent_configs: List[TCtrConfig],
    mut dependent_configs: List[TCtrConfig],
):
    """`SplitByPermutationDependence` (`doc_parallel_dataset_builder.cpp:81`)
    over `ctr_reads_target`, by config slot so the columns can be put back in
    config order afterwards. The four lists are filled anew. Once per fit
    (twice for one whose target got fewer borders than asked), one body for
    the device and the host fit."""
    independent_slots.clear()
    dependent_slots.clear()
    independent_configs.clear()
    dependent_configs.clear()
    for c in range(len(configs)):  # small-loop(configs: CTR configs): splits the handful of CTR configs by type
        if ctr_reads_target(configs[c].ctr_type):
            dependent_slots.append(c)
            dependent_configs.append(configs[c])
        else:
            independent_slots.append(c)
            independent_configs.append(configs[c])


# --- TPrior (`cat_feature_options.h`) ------------------------------------


@fieldwise_init
struct TPrior(Copyable, ImplicitlyCopyable, Movable):
    """Their `TPrior`, which is a `std::pair<float, float>` of
    (numerator shift, denumerator shift)."""

    var numerator: Float32
    var denumerator: Float32


def get_default_priors(ctr_type: Int) raises -> List[TPrior]:
    """`NCatboostOptions::GetDefaultPriors`
    (`cat_feature_options.cpp:117-129`), branch for branch.

    THE THREE-PRIOR FAN-OUT LIVES HERE. It is one `switch` in their source
    and it is the reason a `Borders` cat feature produces three numeric
    columns.
    """
    var out = List[TPrior]()
    if (
        ctr_type == CTR_BORDERS
        or ctr_type == CTR_BUCKETS
        or ctr_type == CTR_BINARIZED_TARGET_MEAN_VALUE
    ):
        out.append(TPrior(Float32(0.0), Float32(1.0)))
        out.append(TPrior(Float32(0.5), Float32(1.0)))
        out.append(TPrior(Float32(1.0), Float32(1.0)))
        return out^
    if ctr_type == CTR_FEATURE_FREQ or ctr_type == CTR_COUNTER:
        out.append(TPrior(Float32(0.0), Float32(1.0)))
        return out^
    if ctr_type == CTR_FLOAT_TARGET_MEAN_VALUE:
        out.append(TPrior(Float32(0.0), Float32(1.0)))
        return out^
    raise Error("Unknown ctr type " + ctr_type_name(ctr_type))


# --- TCtrConfig (`ctr_description/ctr_config.h:18-41`) -------------------


@fieldwise_init
struct TCtrConfig(Copyable, ImplicitlyCopyable, Movable):
    """Their `NCB::TCtrConfig`. One of these is one OUTPUT COLUMN.

    `param_id` is the target bin index the statistic counts against; for
    `Borders` at one target border it is always 0, and `numCtrs` in
    `CreateCtrConfigsFromDescription` (`binarizations_manager.cpp:415`) is
    what would make it range.

    `ctr_binarization_config_id` indexes the manager's list of distinct
    binarization descriptions (`GetOrCreateCtrBinarizationId`,
    `:435-446`); it is carried so the config compares and hashes as theirs
    does, and so the border rule can be looked up per column.
    """

    var ctr_type: Int
    var prior: TPrior
    var param_id: Int
    var ctr_binarization_config_id: Int

    def numerator_shift(self) -> Float32:
        """`GetNumeratorShift` (`ctr.h:75-77`), which is `Prior.at(0)`."""
        return self.prior.numerator

    def denumerator_shift(self) -> Float32:
        """`GetDenumeratorShift` (`ctr.h:79-81`), which is `Prior.at(1)`."""
        return self.prior.denumerator


def is_equal_up_to_prior_and_binarization(
    left: TCtrConfig, right: TCtrConfig
) -> Bool:
    """`IsEqualUpToPriorAndBinarization` (`ctr.h:70-72`).

    This is the grouping key the calcers assert on: every config in one
    `Visit...` call shares a statistic, so the expensive scan runs ONCE and
    only the final divide is repeated per prior. Getting this wrong costs
    three scans instead of one and changes no answer, which is exactly the
    kind of deviation that never shows up in a check.
    """
    return left.param_id == right.param_id and left.ctr_type == right.ctr_type

