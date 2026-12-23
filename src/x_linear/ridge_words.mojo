# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The values of ALGO_RIDGE's leave-one-out word (ip[RIDGE_IP_STORE], x_linear/ridge.mojo), shared by the callers that
write it (x_linear/door_run.mojo, x_linear/xlinear_member.mojo) and the two columns that read it once per fit
(x_linear/ridge_host.mojo, x_linear/ridge_grid.mojo); and the step cap positive=True's callers send."""


def ridge_positive_cap(max_iter: Float64) -> Int:
    """The pivoting-step cap (x_linear/ridge_positive.mojo) of a `max_iter` (below 0: None, scikit-learn's 15000 for
    'lbfgs'), at most 2^24: the steps are counted in a float32 word. Once per fit (Ridge, RidgeClassifier)."""
    if max_iter < 0.0:
        return 15000
    return Int(min(max_iter, 16777216.0))


#: A plain fit at the one alpha given (Ridge, RidgeClassifier, a cross-validation's refit): no leave-one-out. Several
#: alphas always run it (the choice needs it).
comptime RIDGE_LOO_NONE = 0
#: store_cv_results: the leave-one-out for every alpha, one alpha too, and every sample's squared error kept.
comptime RIDGE_LOO_KEEP = 1
#: RidgeCV / RidgeClassifierCV with cv=None: the leave-one-out for every alpha, one alpha too, for best_score_ alone
#: (scikit-learn's _RidgeGCV scores every alpha it is given, a single one included); nothing kept per sample.
comptime RIDGE_LOO_SCORE = 2
#: RidgeCV / RidgeClassifierCV with a `scoring` and cv=None (lane w708a): as RIDGE_LOO_KEEP, each word the sample's
#: leave-one-out PREDICTION, y less its leave-one-out error, which the scorer reads (scikit-learn's _RidgeGCV).
comptime RIDGE_LOO_PREDICT = 3
