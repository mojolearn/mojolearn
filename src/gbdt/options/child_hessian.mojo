# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Validation for the optional scalar child guard: a bound on the plane a candidate child's first score statistic
reads, the weighted Hessian under a Newton score (NewtonL2, NewtonCosine) and the summed sample weight under a
first-order score (Cosine, L2), which is the child's row count when the rows are unweighted (lane w520-s4a: the
scikit-learn classes' min_samples_leaf, gbdt/gbdt_schema.mojo `_sk_learner`). The kernels' guard reads plane 0 as
it stands in either case (gbdt/methods/greedy_subsets_searcher/kernel/compute_scores.mojo `hessian_guard`)."""
from std.math import isfinite
from std.memory import bitcast
from gbdt.targets.ranking_options import is_lightgbm_ranking
from gbdt.options.catboost_options import GROW_SYMMETRIC, SCORE_FUNCTION_NEWTON_COSINE, SCORE_FUNCTION_NEWTON_L2
from gbdt.targets.kernel.pointwise_targets import OBJECTIVE_RMSE, OBJECTIVE_LOGLOSS, OBJECTIVE_CROSSENTROPY

def child_hessian_threshold(value: Float64, policy: Int, score: Int) raises -> Float32:
    if not isfinite(value) or (value < 0 and value != -1) or value > Float64(Float32.MAX_FINITE):
        raise Error("min_child_hessian must be -1 (disabled) or finite nonnegative and <= Float32.MAX_FINITE")
    if value < 0:
        return -1.0
    if policy == GROW_SYMMETRIC:
        raise Error("min_child_hessian requires Depthwise or Lossguide")
    _ = score  # either score kind: the guard bounds plane 0, Hessians or weights (module note)
    if value == 0:
        return Float32(0)
    # The accumulated score plane is Float32. Round the comparison threshold
    # UP so comparing that plane implements its comparison with the user's
    # Float64 bound, including bounds lying between adjacent Float32 values.
    var result = Float32(value)
    if Float64(result) < value:
        result = bitcast[DType.float32](bitcast[DType.uint32](result) + UInt32(1))
    return result

def check_child_hessian_objective(value: Float64, objective: Int, score: Int, rows_rule: Bool = False) raises:
    """Under a Newton score plane 0 is the weighted Hessian, stored for these losses only; under a first-order score it
    is the summed weight for every loss. `rows_rule` (a HistGradientBoosting fit under constraints,
    `TSplitConstraints.rows_rule`): the bound counts rows on a plane of their own, whatever the loss."""
    if rows_rule:
        return
    var newton = score == SCORE_FUNCTION_NEWTON_COSINE or score == SCORE_FUNCTION_NEWTON_L2
    if value >= 0 and newton and objective != OBJECTIVE_RMSE and objective != OBJECTIVE_LOGLOSS and objective != OBJECTIVE_CROSSENTROPY and not is_lightgbm_ranking(objective):
        raise Error("min_child_hessian supports RMSE, Logloss, CrossEntropy, lambdarank and rank_xendcg")
