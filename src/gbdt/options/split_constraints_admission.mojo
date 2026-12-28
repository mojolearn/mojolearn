# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Which fits may carry split constraints (monotone_constraints,
interaction_constraints, reg_alpha, max_delta_step), decided once per fit.

THE RULES ARE ONE BODY: `TSplitConstraints.check_fit`
(`gbdt/methods/greedy_subsets_searcher/structure_searcher_options.mojo`),
which takes the fit's facts as Bools. This module states the DEVICE fit's
facts in the device's option values
(`gbdt/methods/doc_parallel_boosting.mojo::fit_with_test`); the CPU fit
(`gbdt/host/gbdt_oracle_depthwise.mojo::_ns_fit_core`) states its own in
`GBDT_OBJ_*` / `GBDT_LEAF_*` and calls the same body. No rule is written
twice (lane gbdt-constraints-5; lanes 3 and 4 restated them on the host).
No launch, no device state. Called only when a fit passes a
`TSplitConstraints`.
"""
from gbdt.methods.greedy_subsets_searcher.structure_searcher_options import (
    TSplitConstraints,
)
from gbdt.metrics.percentile_body import leaf_is_solved
from gbdt.options.catboost_options import (
    GROW_LOSSGUIDE,
    GROW_SYMMETRIC,
    LEAF_ESTIMATION_GRADIENT,
    LEAF_ESTIMATION_NEWTON,
    SCORE_FUNCTION_L2,
    SCORE_FUNCTION_NEWTON_COSINE,
    SCORE_FUNCTION_NEWTON_L2,
)
from gbdt.targets.kernel.pointwise_targets import (
    OBJECTIVE_CROSSENTROPY,
    OBJECTIVE_GAMMA,
    OBJECTIVE_LOGLOSS,
    OBJECTIVE_MAE,
    OBJECTIVE_POISSON,
    OBJECTIVE_QUANTILE,
    OBJECTIVE_RMSE,
)


def split_constraints_rows_rule(specs: List[TSplitConstraints]) -> Bool:
    """Whether the fit's split constraints, when it has some, run in
    scikit-learn's bounded search (`TSplitConstraints.rows_rule`). Two tests
    once per fit."""
    return len(specs) == 1 and specs[0].rows_rule


def check_split_constraints_fit(
    spec: TSplitConstraints,
    n_features: Int,
    grow_policy: Int,
    score_function: Int,
    objective: Int,
    approx_dim: Int,
    leaf_estimation_method: Int,
    leaf_estimation_iterations: Int,
) raises:
    """The device fit's facts, then the one admission body
    (`TSplitConstraints.check_fit`, where each rule is explained;
    `check_rows_fit` for a HistGradientBoosting fit)."""
    if spec.rows_rule:
        spec.check_rows_fit(
            n_features,
            grow_policy == GROW_LOSSGUIDE,
            approx_dim == 1
            and score_function == SCORE_FUNCTION_NEWTON_L2
            and leaf_estimation_method == LEAF_ESTIMATION_NEWTON
            and (
                objective == OBJECTIVE_RMSE
                or objective == OBJECTIVE_LOGLOSS
                or objective == OBJECTIVE_POISSON
                or objective == OBJECTIVE_GAMMA
            ),
            approx_dim == 1
            and score_function == SCORE_FUNCTION_L2
            and leaf_is_solved(leaf_estimation_method)
            and (objective == OBJECTIVE_MAE or objective == OBJECTIVE_QUANTILE),
        )
        return
    spec.check_fit(
        n_features,
        grow_policy != GROW_SYMMETRIC,
        approx_dim == 1
        and (
            objective == OBJECTIVE_RMSE
            or objective == OBJECTIVE_LOGLOSS
            or objective == OBJECTIVE_CROSSENTROPY
        ),
        leaf_estimation_method == LEAF_ESTIMATION_NEWTON,
        leaf_estimation_method == LEAF_ESTIMATION_GRADIENT,
        score_function == SCORE_FUNCTION_NEWTON_L2
        or score_function == SCORE_FUNCTION_NEWTON_COSINE,
        leaf_estimation_iterations == 1,
    )
