# SPDX-License-Identifier: Apache-2.0
"""Which fits may carry split constraints (monotone_constraints,
interaction_constraints, reg_alpha, max_delta_step), decided once per fit.

The device fit's admission (`gbdt/methods/doc_parallel_boosting.mojo::
fit_with_test`). The CPU fit (`gbdt/host/gbdt_oracle_depthwise.mojo::
_ns_fit_core`) restates the same rules with the same words in its own
option values (`GBDT_OBJ_*`, `GBDT_LEAF_*`), which this module does not
import; a rule changed here is changed there. No launch, no device state.
Called only when a fit passes a `TSplitConstraints`.
"""
from gbdt.methods.greedy_subsets_searcher.structure_searcher_options import (
    TSplitConstraints,
)
from gbdt.options.catboost_options import (
    GROW_SYMMETRIC,
    LEAF_ESTIMATION_GRADIENT,
    LEAF_ESTIMATION_NEWTON,
    SCORE_FUNCTION_NEWTON_COSINE,
    SCORE_FUNCTION_NEWTON_L2,
)
from gbdt.targets.kernel.pointwise_targets import (
    OBJECTIVE_CROSSENTROPY,
    OBJECTIVE_LOGLOSS,
    OBJECTIVE_RMSE,
)


def check_split_constraints_fit(
    spec: TSplitConstraints,
    n_features: Int,
    one_hot: List[Bool],
    grow_policy: Int,
    score_function: Int,
    objective: Int,
    approx_dim: Int,
    leaf_estimation_method: Int,
    leaf_estimation_iterations: Int,
) raises:
    """Refuse, by name, a fit the constrained learner does not carry.

    - Depthwise or Lossguide only (the symmetric learner has one split per
      level, not one per leaf).
    - RMSE, Logloss and CrossEntropy: one output, a pointwise Newton or
      Gradient leaf walk. The exact (quantile) leaf estimate, the ranking
      losses' zero-average shift and the multi-output solves have no
      constrained form here.
    - monotone_constraints needs a Newton score function and Newton leaves:
      the bounds are mid-points of score-plane values, which are Newton
      steps only then (`leafwise_score_body.mojo`, rule 3). A sign on a
      one-hot (categorical) feature has no order to keep.
    - reg_alpha needs one leaf iteration: it is the one-step soft threshold
      of XGBoost and LightGBM, and the walker's line search accepts a point
      on the loss alone, which a thresholded step can lower.
    """
    spec.check(n_features)
    if grow_policy == GROW_SYMMETRIC:
        raise Error(
            "monotone_constraints, interaction_constraints, reg_alpha and"
            " max_delta_step require grow_policy Depthwise or Lossguide"
        )
    if approx_dim != 1 or (
        objective != OBJECTIVE_RMSE
        and objective != OBJECTIVE_LOGLOSS
        and objective != OBJECTIVE_CROSSENTROPY
    ):
        raise Error(
            "monotone_constraints, interaction_constraints, reg_alpha and"
            " max_delta_step support RMSE, Logloss and CrossEntropy"
        )
    if (
        leaf_estimation_method != LEAF_ESTIMATION_NEWTON
        and leaf_estimation_method != LEAF_ESTIMATION_GRADIENT
    ):
        raise Error(
            "monotone_constraints, interaction_constraints, reg_alpha and"
            " max_delta_step require leaf_estimation_method Newton or Gradient"
        )
    if spec.has_monotone():
        if (
            score_function != SCORE_FUNCTION_NEWTON_L2
            and score_function != SCORE_FUNCTION_NEWTON_COSINE
        ) or leaf_estimation_method != LEAF_ESTIMATION_NEWTON:
            raise Error(
                "monotone_constraints requires score_function NewtonL2 or"
                " NewtonCosine and leaf_estimation_method Newton: the value"
                " bounds are Newton steps"
            )
        if len(one_hot) > 0:
            for f in range(len(spec.monotone)):  # driver-loop: over features (admission, once per fit)
                if spec.monotone[f] != Int32(0) and f < len(one_hot) and one_hot[f]:
                    raise Error(
                        String("monotone_constraints: feature ") + String(f)
                        + " is categorical (one-hot); it has no order to"
                        " constrain"
                    )
    if spec.reg_alpha > Float32(0.0) and leaf_estimation_iterations != 1:
        raise Error(
            "reg_alpha requires leaf_estimation_iterations=1 (the one-step"
            " soft threshold)"
        )
