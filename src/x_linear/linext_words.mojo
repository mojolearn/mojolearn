# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LINEAR-EXT FAMILY'S WORDS (lane w550-a4): its kinds, the MEMBER_OP_NEW word layout of each kind (the schema rows
of core/schema/omp.json, multitask.json and robust_linear.json pack them), its fitted blocks and the estimators' names.
Words only: no code that runs on data."""
from core.member_abi import MEMBER_BLOCK_FAMILY

comptime LX_KIND_OMP = 0
comptime LX_KIND_OMP_CV = 1
comptime LX_KIND_MTEN = 2
comptime LX_KIND_MTLASSO = 3
comptime LX_KIND_MTEN_CV = 4
comptime LX_KIND_MTLASSO_CV = 5
comptime LX_KIND_RANSAC = 6
comptime LX_KIND_THEILSEN = 7
comptime LX_KINDS = 8

# OrthogonalMatchingPursuit (5 words): [0] kind, [1] n_nonzero_coefs (-1: None), [2] tol given (0 / 1), [3] tol,
# [4] fit_intercept
comptime LX_OMP_WORDS = 5
# OrthogonalMatchingPursuitCV (4 words): [0] kind, [1] fit_intercept, [2] max_iter (-1: None), [3] cv (None: 5; an
# int: its fold count; negative: a splitter's spec, whose splits the caller hands as MEMBER_SPLITS_GIVEN rows)
comptime LX_OMPCV_WORDS = 4
# MultiTaskElasticNet / MultiTaskLasso (8 words): [0] kind, [1] alpha, [2] l1_ratio (MultiTaskLasso: 1), [3]
# fit_intercept, [4] max_iter, [5] tol, [6] selection (lane w689: 0 'cyclic', 1 'random'), [7] random_state (the
# draws' seed, low 32 bits; None: 0)
comptime LX_MT_WORDS = 8
# MultiTaskElasticNetCV / MultiTaskLassoCV (12 words, then the tail): [0] kind, [1] fit_intercept, [2] max_iter, [3]
# eps, [4] tol, [5] cv (as OMP CV's word 3), [6] the l1_ratio count L (one number: 1; a list: its length, the values in
# the tail), [7] the one l1_ratio (-1 when a list), [8] the alpha count G (an int: the path's own grid of G alphas; an
# array: its length, the values in the tail after the l1_ratios), [9] 1 when the alphas are the caller's, [10]
# selection (lane w689: 0 'cyclic', 1 'random'), [11] random_state (low 32 bits; None: 0); the tails follow word 11
comptime LX_MTCV_WORDS = 12
# RANSACRegressor (14 words): [0] kind, [1] min_samples form (0 None, 1 a fraction of the rows, 2 a count), [2] its
# value, [3] residual_threshold given (0 / 1), [4] residual_threshold, [5] max_trials, [6] max_skips, [7]
# stop_n_inliers, [8] stop_score, [9] stop_probability, [10] loss (0 absolute_error, 1 squared_error), [11] the seed
# (random_state; None: 0), [12] fit_intercept of the least-squares estimator (1: LinearRegression's default), [13] the
# bits of the `estimator` state's handle, 0 for None (lane w849)
comptime LX_RANSAC_WORDS = 14
comptime LX_RANSAC_W_ESTIMATOR = 13
# TheilSenRegressor (8 words): [0] kind, [1] fit_intercept, [2] max_subpopulation, [3] n_subsamples given (0 / 1),
# [4] n_subsamples, [5] max_iter, [6] tol, [7] the seed (random_state; None: 0)
comptime LX_THEILSEN_WORDS = 8

#: fitted blocks past COEF / INTERCEPT / SCALARS (core/member_abi.mojo MEMBER_BLOCK_FAMILY + k)
comptime LX_BLOCK_ALPHAS = MEMBER_BLOCK_FAMILY       # float32 L x G: alphas_ (the CV forms)
comptime LX_BLOCK_MSE_PATH = MEMBER_BLOCK_FAMILY + 1 # float32 (L G) x F: mse_path_ (the CV forms; OMP CV: none)
comptime LX_BLOCK_INLIERS = MEMBER_BLOCK_FAMILY + 2  # float32 1 x n: inlier_mask_ (RANSAC), 1.0 / 0.0
comptime LX_BLOCK_N_ITER = MEMBER_BLOCK_FAMILY + 3   # float32 1 x T: OMP's n_iter_ per target
comptime LX_FAMILY_BLOCKS = 4

#: the scalars of each kind (MEMBER_BLOCK_SCALARS, float64), in order:
#:   OMP       [n_nonzero_coefs_ (-1: None), targets, y_rank (1 or 2)]
#:   OMP CV    [n_nonzero_coefs_, n_iter_]
#:   MT        [n_iter_, dual_gap_, eps_]
#:   MT CV     [alpha_, l1_ratio_, n_iter_, dual_gap_, L, G, F]
#:   RANSAC    [n_trials_, n_skips_no_inliers_, n_skips_invalid_data_, n_skips_invalid_model_, targets, y_rank]
#:             then, with a nested estimator (lane w849), the features, the consensus rows, 1 with sample weights
#:   TheilSen  [breakdown_, n_iter_, n_subpopulation_]
comptime LX_SCALARS_MAX = 7

#: rows one block of RANSAC's consensus refit factors (a fixed size: the TSQR's first stage, independent of the data)
comptime LX_BLOCK_ROWS = 256
#: the largest row count whose RANSAC inlier counts float32 holds exactly
comptime LX_EXACT_ROWS = 16777216
#: RANSAC trials fitted, scored and counted per launch (a fixed batch: max_trials below it is one batch of
#: max_trials; the loop asks for a next batch only when its rules let it run past the last)
comptime LX_RANSAC_BATCH = 256
#: the most RANSAC trials run when max_trials and max_skips are both inf and no stop rule ends the loop
comptime LX_RANSAC_TRIAL_CAP = 16777216


def lx_estimator_name(kind: Int) -> String:
    if kind == LX_KIND_OMP:
        return String("OrthogonalMatchingPursuit")
    if kind == LX_KIND_OMP_CV:
        return String("OrthogonalMatchingPursuitCV")
    if kind == LX_KIND_MTEN:
        return String("MultiTaskElasticNet")
    if kind == LX_KIND_MTLASSO:
        return String("MultiTaskLasso")
    if kind == LX_KIND_MTEN_CV:
        return String("MultiTaskElasticNetCV")
    if kind == LX_KIND_MTLASSO_CV:
        return String("MultiTaskLassoCV")
    if kind == LX_KIND_RANSAC:
        return String("RANSACRegressor")
    if kind == LX_KIND_THEILSEN:
        return String("TheilSenRegressor")
    return String("LinearExt")


def lx_param_words(kind: Int) -> Int:
    """The fixed MEMBER_OP_NEW word count of a kind (a CV form's list tails follow its words); 0: no such kind."""
    if kind == LX_KIND_OMP:
        return LX_OMP_WORDS
    if kind == LX_KIND_OMP_CV:
        return LX_OMPCV_WORDS
    if kind == LX_KIND_MTEN or kind == LX_KIND_MTLASSO:
        return LX_MT_WORDS
    if kind == LX_KIND_MTEN_CV or kind == LX_KIND_MTLASSO_CV:
        return LX_MTCV_WORDS
    if kind == LX_KIND_RANSAC:
        return LX_RANSAC_WORDS
    if kind == LX_KIND_THEILSEN:
        return LX_THEILSEN_WORDS
    return 0
