# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The XLinear family as MEMBERS (core/member_abi.mojo, schema v2): the
generalized linear regressors PoissonRegressor, GammaRegressor and
TweedieRegressor, HuberRegressor, BayesianRidge, ARDRegression, Lars, LassoLars, QuantileRegressor, RidgeCV, LassoCV,
ElasticNetCV and IsotonicRegression; and the classifiers RidgeClassifier and LogisticRegressionCV.

One entry, `xlinear_member_v2`, named by the family's route rows
(glm/member_route_rows_fam2a.mojo). It runs the family's
existing typed RUN (x_linear/door_run.mojo `xl_fit_run`, `xl_huber_fit_run`,
`xl_decision_run`, `xl_deviance_run`) over the entries of the `DeviceRoute` the
estimator's own doors resolve: `entry` the x_linear operations entry (fit,
decision, a generalized linear regressor's score and the R^2 of RidgeCV's
splits), `fifth` the metrics image's R^2 entry of the route's tier and device,
which a `scoring` of a cross-validated fit may read. The other
regressors' score is the library's one R^2 body (core/seam_metrics.mojo).

Kinds (the second word of each class's `_mojolearn_member`): 0
PoissonRegressor, 1 GammaRegressor, 2 TweedieRegressor, 3 HuberRegressor,
4 BayesianRidge, 5 ARDRegression, 6 Lars, 7 LassoLars, 8 QuantileRegressor, 9 RidgeClassifier, 10 RidgeCV,
11 LassoCV, 12 ElasticNetCV, 13 LogisticRegressionCV, 14 IsotonicRegression, and (lane w550-a3) 15 LarsCV,
16 LassoLarsCV, 17 LassoLarsIC, 18 RidgeClassifierCV.

MEMBER_OP_NEW parameters (Float64 words; word 0 is the kind, the count is
the kind's):
  * kinds 0..2, 7 words: [0] kind, [1] fit_intercept (0 / 1), [2] max_iter,
    [3] link (0 identity, 1 log; Poisson and Gamma: 1), [4] power (Poisson 1,
    Gamma 2, Tweedie its own), [5] alpha, [6] tol.
  * kind 3, 6 words: [0] 3, [1] fit_intercept, [2] max_iter, [3] epsilon,
    [4] alpha, [5] tol.
  * kind 4, 10 words: [0] 4, [1] fit_intercept, [2] max_iter, [3] tol,
    [4] alpha_1, [5] alpha_2, [6] lambda_1, [7] lambda_2, [8] alpha_init,
    [9] lambda_init (-1: None).
  * kind 5, 9 words: [0] 5, [1] fit_intercept, [2] max_iter, [3] tol,
    [4] alpha_1, [5] alpha_2, [6] lambda_1, [7] lambda_2, [8] threshold_lambda.
  * kinds 6 and 7, 7 words: [0] kind, [1] fit_intercept, [2] n_nonzero_coefs (6) or max_iter (7), [3] positive
    (0 / 1; 0 for 6), [4] alpha (0 for 6), [5] jitter (0: no noise on y), [6] random_state (lane w706).
  * kind 8, 11 words: [0] 8, [1] fit_intercept, [2] max_iter, [3] quantile,
    [4] alpha, [5] tol, [6] the solver's code (x_linear/quantile_lp.mojo QLP_*: 0 'admm', 1 'highs', 2 'highs-ds',
    3 'highs-ipm' / 'interior-point', 4 'revised simplex'), [7] the linear program's maxiter + 1 (0: not given),
    [8] / [9] / [10] its primal, dual and optimality tolerances (0: the method's default) (lane w747a).
  * kind 9, 3 words: [0] 9, [1] fit_intercept, [2] alpha; a class_weight
    is the tail from word 3 (lane mf-adm3, core/member_class_weight.mojo:
    'balanced' or a dict's table over the caller's codes).
  * kind 10, 5 + A words: [0] 10, [1] fit_intercept, [2] store_cv_results,
    [3] the cv (0: cv=None, the one fit over the grid; > 0: an integer
    cv's fold count for `_fit_kfold` only, unweighted with at least two rows
    a fold, no spec (the public door's k-fold path); else minus the
    handle of its splitter spec, bindings/msel_split_spec_run.mojo: an
    integer cv is an unshuffled KFold spec marked int_cv, which runs
    `_fit_kfold` unweighted with at least two rows a fold and the split
    path otherwise, as the door; one of our splitters or an index list runs
    the split path; lane mf-split5), [4] A, [5 ..] the A alphas.
  * kinds 11, 12, 10 + L (+ G) words: [0] kind, [1] fit_intercept,
    [2] max_iter, [3] eps, [4] tol, [5] positive (0 / 1), [6] folds (cv=None:
    5; an integer cv: its value; KFold's contiguous folds, made here; minus
    a splitter spec's handle for one of our splitters or an index list,
    lane mf-split5),
    [7] G the alpha grid's length, [8] explicit (0: the path's own grid of G
    alphas; 1: the user's G alphas follow the ratios, sorted descending),
    [9] L, [10 ..] the L l1_ratios (LassoCV: [1.0]), then the G alphas when
    explicit.
  * kind 13, 10 + C + L words: [0] 13, [1] fit_intercept, [2] max_iter, [3] tol,
    [4] folds (cv=None: 5; the binding's stratified folds; minus a splitter
    spec's handle, lane mf-split5), [5] class_weight
    (0 None, 1 'balanced', 2 a dict: its table is the tail after the words here,
    lane mf-adm3), [6] C, [7 ..] the C values of the Cs grid, then (lane w999)
    the count L of l1_ratios (-1: none given), the penalty's code, the
    solver's and the L ratios (`_LcvRatios`). A user's own
    splitter object is refused by the admission (never called).
  * kind 14, 7 words: [0] 14, [1] increasing (0 False, 1 True, 2 'auto'),
    [2] y_min given (0 / 1), [3] y_min, [4] y_max given, [5] y_max,
    [6] out_of_bounds (0 'nan', 1 'clip', 2 'raise').
  * kinds 15, 16 (lane w550-a3), 6 words: [0] kind, [1] fit_intercept, [2] max_iter, [3] cv (as LassoCV's word 6:
    5 for None, an int, or minus a splitter spec's handle), [4] max_n_alphas, [5] positive (LassoLarsCV; 0 for LarsCV).
    Blocks: COEF, SCALARS [intercept, n_iter, alpha_], then after a fit active_, alphas_, coef_path_ (Lars') and
    `XL_MEMBER_BLOCK_CV_ALPHAS` float64 1 x grid (cv_alphas_), `XL_MEMBER_BLOCK_MSE_PATH` float32 grid x splits.
  * kind 17 (lane w550-a3), 7 words: [0] 17, [1] fit_intercept, [2] max_iter, [3] criterion (0 'aic', 1 'bic'),
    [4] positive, [5] noise_variance given, [6] noise_variance. Blocks: COEF, SCALARS [intercept, n_iter, alpha_,
    noise_variance_], then after a fit alphas_ (float32 1 x steps) and `XL_MEMBER_BLOCK_CRITERION` float64 1 x steps.
  * kind 18 (lane w550-a3), 5 + A words: [0] 18, [1] fit_intercept, [2] store_cv_results, [3] cv (0 None, an int,
    minus a splitter spec's handle), [4] A, [5 ..] the A alphas, then a class_weight tail (as kind 9's from word 3).
    A classifier of kind 9's form, with SCALARS [alpha_, best_score_] and, with store_cv_results, CV_RESULTS
    (float32 n_samples x (targets x alphas): every sample's leave-one-out squared error; its extents by name from
    `XL_MEMBER_BLOCK_CV_SHAPE`).
The estimator's own checks (solver, warm_start, alpha >= 0, Tweedie's power
and link words, Huber's epsilon >= 1, BayesianRidge's compute_score, Lars' jitter, LassoLars' alpha >= 0, the quantile in (0, 1), RidgeClassifier's positive and solver words) run at the caller's admission.

Views: X dense row-major host float32; y and sample weights host float32
vectors (one target); kinds 5..7 take no sample weights (a given weight is
refused in words; MEMBER_OP_CAPABILITIES of its state says so). A device-home view, a column index and a nonzero
`fit_output` are refused in words, except IsotonicRegression's `fit_output` MEMBER_OP_TRANSFORM (fit_transform: the
fit, then its transform over the same X into `dst`, as the Python door's `xl_isotonic_public_fit` runs the held
transform over the column the fit admitted; lane cfix-a). FOLDS (lane vdf-scope-linear2): on a GPU image whose x_linear entry has
XL_HAS_SLOT_X a row index selects the fold's rows of the whole X on the device and every fit and decision entry
reads THE FOLD X WORD (`_fold_op`, core/member_fold_x.mojo; a RidgeCV fit with a splitter cv takes each split's
rows from the fold slot on the device, lane vdf-scope-linear3); y, THE GIVEN y and the weights are taken bitwise through the index on the host. PREDICT writes the prediction as float32,
rows x 1: link(X @ coef + intercept) for kinds 0..2, X @ coef + intercept
for the others; with MEMBER_X_UNTESTED the decision entry tests X's words and
a non-finite X is refused in scikit-learn's words. SCORE is R^2 of that prediction,
and for kinds 0..2 D^2, the fraction of the family's deviance explained (`_glm_score`); sample_weight is read by both. A GLM's targets outside its loss's range are refused after
the fit, in the estimator's words.

CLASSIFIER (kind 9): y is the caller's int32 class codes 0..classes-1
(`MEMBER_I32`, rows x 1), `call.classes` the class count (>= 2) at FIT and
at IMPORT-done. PREDICT writes int32 codes, rows x 1; DECISION float32
scores, rows x T (T = 1 for two classes, else classes); SCORE is the mean
accuracy (an exact count split over the host's workers). Its blocks: 0
`MEMBER_BLOCK_COEF` float32 T x features, 1 `MEMBER_BLOCK_INTERCEPT` float32
1 x T, and for RidgeClassifier fitted with positive=True 2 SCALARS float64 [1]
(solver_ 'lbfgs'; lane w708). A system that does not factor is refused in the estimator's words.
Kind 13 (LogisticRegressionCV) is a classifier of the same form; it also
publishes PREDICT_PROBA (float32 rows x classes, `predict_proba`'s rows) and
holds 2 `MEMBER_BLOCK_SCALARS` float64 (`_LCV_C` ..: C_, the Cs entry nearest
the fit's best C, n_iter, the attributes' layout, l1_ratio_, the scorer) and,
after a fit, 3 `XL_MEMBER_BLOCK_SCORES` (`MEMBER_BLOCK_FAMILY` + 6) float64
folds x (C ratios) (`scores_`, one table every
class label shares), 4 `XL_MEMBER_BLOCK_COEFS_PATHS` and 5
`XL_MEMBER_BLOCK_LCV_ITERS` float64 1 x folds C ratios (`n_iter_`; lane w708).
An import needs COEF, INTERCEPT and SCALARS. SCORE is the accuracy, or the
metric of the fit's `scoring` (lane w999).

Kinds 11, 12 hold 0 COEF, 1 SCALARS float64 [intercept, alpha_, l1_ratio_
(the user's grid entry nearest the fit's best), n_iter] and, after a fit,
2 `XL_MEMBER_BLOCK_ALPHAS` (`MEMBER_BLOCK_FAMILY` + 4) float32 L x G
(`alphas_`) and 3 `XL_MEMBER_BLOCK_MSE_PATH` (`MEMBER_BLOCK_FAMILY` + 5)
float32 (L * G) x folds (`mse_path_`), then 4 `XL_MEMBER_BLOCK_DUAL_GAP` (`MEMBER_BLOCK_FAMILY` + 13) float64 1 x 1
(`dual_gap_`, lane w520-s1a). Lane w520-s1a also: Lars / LassoLars hold, after `active_`, `XL_MEMBER_BLOCK_ALPHAS`
float32 1 x steps (`alphas_`) and `XL_MEMBER_BLOCK_COEF_PATH` (`MEMBER_BLOCK_FAMILY` + 14) float32 features x steps
(`coef_path_`); BayesianRidge / ARDRegression fitted with compute_score hold, last, `XL_MEMBER_BLOCK_SCORES` float32
1 x scores (`scores_`, read by name as an empty row without compute_score). All are training records, optional at
import.

Kind 14 (IsotonicRegression) reads X as one float32 column (rows x 1);
PREDICT and TRANSFORM write the interpolated value of each row (rows x 1;
out_of_bounds='raise' refuses a row outside the fitted range in the
estimator's words). It publishes no score and no coefficients. Blocks: 0
SCALARS float64 [increasing_ (0 / 1), X_min_, X_max_]; 1
`XL_MEMBER_BLOCK_THRESHOLDS` (`MEMBER_BLOCK_FAMILY` + 7) float32 2 x knots
(row 0 X_thresholds_, row 1 y_thresholds_); an import needs both.

Regressor fitted-state blocks (EXPORT / IMPORT), in index order:
0 `MEMBER_BLOCK_COEF` float32 1 x features; 1 `MEMBER_BLOCK_SCALARS` float64
in the kind's order: kinds 0..2 [intercept, n_iter]; kind 3 [intercept,
scale, n_iter]; kind 4 [intercept, alpha_, lambda_, n_iter]; kind 5 [intercept, alpha_,
n_iter]; kinds 6, 7 [intercept, n_iter, alpha_]; kind 8 [intercept, n_iter,
the code of the solver that ran] (lane w747b); kind 10 [intercept, alpha_,
best_score_] (with store_cv_results also 2 `XL_MEMBER_BLOCK_CV_RESULTS`,
`MEMBER_BLOCK_FAMILY` + 3, float32 1 x A); fitted on a y of T > 1 targets
(lane w708) COEF is T x features and SCALARS [T intercepts, alpha_,
best_score_], the last two T words each with alpha_per_target; one target
fitted with alpha_per_target has a fourth word, 1 (`_ridge_cv_scalars`). Kinds 6, 7 after a fit also holds
2 `XL_MEMBER_BLOCK_ACTIVE` (`MEMBER_BLOCK_FAMILY` + 2) int32 1 x active
features (`active_`, in the order the path took them). Kind 5 also holds 2 `XL_MEMBER_BLOCK_LAMBDA` (`MEMBER_BLOCK_FAMILY` +
1) float32 1 x features (`lambda_`). Kind 3 after a fit also holds 2 `XL_MEMBER_BLOCK_OUTLIERS`
(`MEMBER_BLOCK_FAMILY`) int32 1 x training rows, 1 for an outlier row
(`outliers_`; with MEMBER_EXPORT_BYTES the fit's flag bytes, MEMBER_U8). An import needs COEF and SCALARS; a family block is a training
record, optional at import (an imported state then exports two blocks).
Kinds 4 and 5 after a fit also hold, last, `XL_MEMBER_BLOCK_X_OFFSET`
(`MEMBER_BLOCK_FAMILY` + 9) float32 1 x features (`X_offset_`) and, for
BayesianRidge, `XL_MEMBER_BLOCK_FACTOR` (`MEMBER_BLOCK_FAMILY` + 10) float32
(features + 1) x features (rows 0..features-1 V, eigenvector m in column m;
the last row the clamped eigenvalues ev), for ARDRegression
`XL_MEMBER_BLOCK_SIGMA` (`MEMBER_BLOCK_FAMILY` + 8) float32 dk x dk (`sigma_`
over the kept features), and publish PREDICT_STD: x float32 rows x features
-> dst float32 rows x 1, scikit-learn's predict(return_std=True):
BayesianRidge sqrt(sum_m (V'(x - X_offset_))_m^2 / (alpha_ ev_m + lambda_) +
1 / alpha_) (sigma_ is never formed), ARDRegression sqrt(sum((x -
X_offset_)[:, kept] @ sigma_ * (x - X_offset_)[:, kept], axis=1) + 1 /
alpha_) (kept = lambda_ < threshold_lambda); with `y` given (rows x 1 host
float32) the same rows' mean is written there too. These blocks (and ARD's
LAMBDA, its kept columns) are optional at import; a state imported without
them refuses PREDICT_STD in words.

The fitted state is OWNED here, in a process-wide store of fixed chunks (the
linear member's form); the lock covers only mint, free and the handle lookup.
Serial by nature here: the store's bookkeeping.
"""
from core.abi.abi_reads import (
    MEMBER_READS_MEMBERS, MEMBER_READS_SCORE_MEMBERS, MEMBER_READS_Y_COLUMNS, MEMBER_READS_Y_SPLIT,
)
# lane w1431: several generalized linear regressors fitted by one request (`_fit_members`)
from core.abi.abi_members import (
    MEMBER_FIT_MEMBERS, MEMBERS_FITTED, MembersAt, member_members_answer, member_members_call, member_members_of,
    member_members_refuse,
)
from core.io.io_enter import MemberHandoffSaved
from core.member_fold_x import member_fold_x_close
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call
from x_linear.glm_members_types import GLM_MEMBER_FITTED, GlmMembers
from x_linear.linear_entry_table_ext import XL_OP_FIT_MEMBERS
from x_linear.door_run import xl_members_held
from x_linear.door_run import xl_deviance_members_run, xl_score_members_held  # lane w1445 (`_score_members`)
from core.session_room import session_room  # how many folds' rows one request holds on the device (`_fit_members`)
from core.log_words import log_words32  # the log of a probability block (lane w904)
from std.memory import bitcast, unsafe_memcpy
# lane w550-a3: LarsCV / LassoLarsCV / LassoLarsIC / RidgeClassifierCV (the merged grid's sort, the finite rows, the
# pinned host sums and logs, the recorded LARS path, the split rows' gathers and device takes)
from std.builtin.sort import sort
from std.math import isfinite
from checks.numerics import identical_mul64, identical_log64
from x_linear.lars import LARS_RECORD_B, lars_ask_floor, lars_path_words
from x_linear.lars import lars_given_targets  # lane w850: a given Gram matrix and Xy
from x_linear.fit_array import fit_array
from core.member_notice_code_lars_cv_gram import MEMBER_NOTICE_LARS_CV_GRAM
from glm.impl.linear_model.qn import QN_SOLVER_NEWTON_CG, QN_SOLVER_NEWTON_CHOLESKY, QN_SOLVER_SAG, QN_SOLVER_SAGA
from x_linear.logcv import LCV_INTERCEPT_PENALIZED, LCV_IP_SOLVER, LCV_ROLES_AFTER, logcv_fold_ids
from x_linear.cv_roles import cv_role_stride, cv_role_words
from x_linear.cd import ECV_IP_WORDS, ECV_ROLES_AFTER  # lane w612a: the ElasticNetCV request's one int-word count
from x_linear.cd import ECV_IP_RANDOM, ECV_IP_SEED  # lane w689: selection='random' and its seed
from solver.impl.cd_selection import cd_seed_word  # lane w689: the seed's low 32 bits as a signed request word
from x_linear.cd import ECV_IP_GRAM  # lane w742: LassoCV / ElasticNetCV given a Gram matrix (`_cv_given_gram`)
from solver.impl.cd_gram_rule import cd_gram_element_col, cd_gram_element_refusal, cd_gram_element_row
from core.host_finite_scan import host_all_finite_f32
from core.abi.abi_nested import MEMBER_SEEDS_LENT
from core.member_notice_code_gram_recomputed import MEMBER_NOTICE_GRAM_RECOMPUTED
from x_decomp.ops import FP, IP
from x_linear.door_run import xl_class_prep_run, xl_row_weights_check
from core.base_helpers_calls import base_gather_rows_bytes
from core.prep_entry_table import xp_transport_call
from core.fold_x_device import fold_x_slot, fold_x_word
from core.transport_abi import XP_DEV_TAKE_ROWS, XP_DEV_FREE, XP_DEV_READ
# RidgeClassifier's solver='svd', 'lsqr' and 'sparse_cg': Ridge's bodies
from glm.linear_fit_types import LinearFitRequest
from glm.ridge_named_route import ridge_named_route
from glm.ridge_named_run import (
    RIDGE_SOLVER_LSQR, RIDGE_SOLVER_SAG, RIDGE_SOLVER_SAGA, RIDGE_SOLVER_SVD, ridge_named_run, ridge_named_there, ridge_solver_named,
    ridge_steps_cut,
)
from core.nan_canon import nan_f64  # the one float64 NaN word, a constant (never a run-time 0 / 0)
from core.entry_table import entry_ref_unresolved, EntryRef
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from x_linear.linear_entry_table_ext import XL_OP_DECISION, XL_OP_DECISION_CODES, XL_OP_DECISION_ROWS
from core.abi.abi_core import (
    MEMBER_GIL_FREE, MEMBER_HOME_HOST, MemberCall, MemberMatrix, MEMBER_DTYPE_UNSAID, MEMBER_OP_CAPABILITIES,
    MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_SCORE, MEMBER_OP_OUTPUTS,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_OP_DECISION, MEMBER_OP_PREDICT_PROBA, MEMBER_OP_TRANSFORM,
    MEMBER_CAN_PREDICT_PROBA, MEMBER_CAN_TRANSFORM, MEMBER_OP_PREDICT_STD, MEMBER_CAN_PREDICT_STD, MEMBER_CAN_NOTICES,
    MEMBER_BLOCK_NOTICES, MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_SCORE, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT,
    MEMBER_CAN_SAMPLE_WEIGHT, MEMBER_CAN_COEF, MEMBER_CAN_DECISION, MEMBER_CAN_CLASSIFIER, MEMBER_CAN_ROW_INDEX,
    MEMBER_CAN_SCOPE, MEMBER_BLOCK_COEF, MEMBER_BLOCK_INTERCEPT, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY,
    MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE, member_call_from_spans, member_unsupported,
)
from core.abi.abi_given import MEMBER_READS_Y_GIVEN
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32
from core.member_history import history_asked  # lane w659: the FIT option word read (warm_start)
from core.abi.abi_core import MEMBER_FIT_OPTIONS  # lane w706: LogisticRegressionCV's refit, on without option words
from core.abi.abi_core import MEMBER_CAN_MULTI_OUTPUT  # lane w708: RidgeCV's y of several targets
from core.member_dtypes import MEMBER_NONE  # lane w708: LogisticRegressionCV's legacy l1_ratio_
from core.member_history import fit_option  # lane w708: RidgeClassifier's max_iter and tol words
from core.member_notice_code_ridge_positive import MEMBER_NOTICE_RIDGE_POSITIVE_CUT  # lane w708: a leaf
from core.member_notice_code_sag_max_iter import MEMBER_NOTICE_SAG_MAX_ITER  # lane w1336: a leaf
from core.member_notice_code_spearman_zero import MEMBER_NOTICE_SPEARMAN_SPANS_ZERO  # a leaf
from x_linear.ridge_words import ridge_positive_cap  # RidgeClassifier's positive=True (lane w708)
from core.seam_metrics import seam_score_r2_weighted  # the library's one R^2 body
from core.reg_check_weights import reg_check_weights
from core.abi.abi_core import MEMBER_CAN_WEIGHTED_SCORE
from x_linear.door_run import xl_deviance_run
from x_linear.door_run import xl_ridge_target_columns
from core.device_route import DEVICE_GPU
from core.abi.abi_residency import MEMBER_CODES_OF_DECISION, MEMBER_DEVICE_DST_PREDICT, MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_X_PREDICT
from core.member_handed_dst import MemberHandedDst
from core.member_predict_dst import member_call_at
# lane w1090f: a fit's y and sample weights in device slots (x_linear/fit_words.mojo)
from core.abi.abi_residency import MEMBER_DEVICE_Y_FIT, MEMBER_DEVICE_W_FIT
from core.io.io_block import MemberBlockParts
from core.io.io_core import member_handoff_home, member_handoff_new, member_word_view
from core.member_predict_dst import MemberLeft, member_left_keep
from x_linear.door_run import xl_logcv_prep_run
from x_linear.fit_words import (
    XlFoldSides, fw_block, fw_column, fw_placed, fw_rows, fw_weights_check,
)
from x_linear.lars import lars_given_flags
from x_linear.isotonic_words import ISO_OOB_REFUSAL
from core.io.io_core import member_is_handoff
from core.io.io_enter import member_handoff_enter
# lane w1090h: RidgeClassifier's named solvers on X, codes and weights in slots, and the notice of the one that takes them
# home
from core.device_route import DeviceRoute
from core.io.io_words import member_handoff_class_weight_rows
from core.io.io_columns import member_handoff_columns
from core.io.io_core import member_handoff_finite
from core.io.io_enter import member_w_home, member_y_home
from core.member_notice_code_ridge_home import MEMBER_NOTICE_RIDGE_HOME
from core.ridge_home_words import RIDGE_HOME_CLASSIFIER
from x_linear.route_slot import xl_route_slot_x as _route_slot_x
from core.member_fold_x import (
    MemberFoldX, member_fold_x_open, member_fold_x_finish,
    member_fold_take_into, member_fold_store_ready, member_fold_store,
)
from core.member_class_weight import (
    MEMBER_CW_HEAD, MEMBER_CW_NONE, MEMBER_CW_BALANCED, member_cw_mode, member_cw_table_f32,
)
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from x_linear.ridge_words import RIDGE_LOO_NONE, RIDGE_LOO_KEEP, RIDGE_LOO_SCORE, RIDGE_LOO_PREDICT
from core.msel_scorer_words import SCORER_ACCURACY
# the linear classifiers' `scoring` in a meta-estimator (w708c, w999)
from core.member_label_one_slot import MEMBER_LABEL_ONE_WORD, MEMBER_LABEL_ONE_WORD_LCV, MEMBER_LCV_SCORING_SCALAR
from core.admitted_ids import admitted_codes_in_range  # LogisticRegressionCV.score with a `scoring` (lane w999)
from core.member_convert import member_convert
from x_linear.door_run import xl_logcv_work
from x_linear.ridge_scoring import (  # RidgeCV's and RidgeClassifierCV's `scoring` (lane w708a)
    XlRidgeScorer, XlScoredSide, XlLooPredictions, ridge_best_mean,
)
from x_linear.ridge import ridge_alpha_scored, ridge_per_target_at
from x_linear.door_run import (
    ALGO_GLM, ALGO_HUBER, ALGO_BAYES, ALGO_ARD, ALGO_LARS, ALGO_QUANTILE, LINK_IDENTITY, LINK_EXP,
    ALGO_ENETCV, ALGO_LOGCV, ALGO_ISOTONIC, ALGO_ISOTONIC_PREDICT, ROWS_LRCV_PROBA, XlClassPrepRequest,
    xl_logcv_fit_run, xl_isotonic_fit_run, xl_class_fit_run,
    ALGO_RIDGE, xl_run_block, XlRidgeCvRequest, xl_ridge_out, xl_ridge_singular, xl_ridge_cv_plain_run,
    xl_ridge_cv_kfold_run, XlFitRequest, XlDecisionRequest, xl_fit_run, xl_huber_fit_run, xl_decision_run, xl_lbfgs_work,
    XlBayesStdRequest, xl_bayes_std_run, xl_ard_kept_run, xl_run_status_refuse,
)
# lane w747a: QuantileRegressor's solver words that name methods of scipy's linprog (the linear program's fit)
from x_linear.door_run import ALGO_QUANTILE_LP
from x_linear.quantile_lp import QLP_ADMM, QLP_HIGHS, QLP_DUAL, QLP_IPM, QLP_MAX_WORDS, qlp_fits, qlp_words
from x_linear.quantile_lp import QLP_OUT_EXTRA
from x_linear.bayes_sigma_run import xl_bayes_sigma_run
# lane w550-a3a: the cross-validated forms' row sums on the route's column (x_linear/path_sums.mojo)
from core.member_notice_code_cv_score import MEMBER_NOTICE_CV_SCORE_FAILED  # lane w708b
from x_linear.door_run import xl_residue_run, xl_hits_run, xl_hits_weighted_run, xl_coded_xty_run
from core.transport_abi import XP_DEV_PUT
from core.abi.abi_core import MEMBER_X_UNTESTED
from core.abi.abi_layouts import MEMBER_EXPORT_BYTES
from core.member_dtypes import MEMBER_U8, MEMBER_I64
from core.abi.abi_calls import MEMBER_SPLITS_GIVEN
from core.abi.abi_core import MEMBER_FAMILY_QUERY
from core.abi.abi_core import MEMBER_CW_GIVEN
from core.admitted_refusals import door_rows_refuse
from x_linear.door_run import (
    XlSplitWords, xl_cv_fold_ids_run, xl_cv_roles_run, xl_ridge_cv_splits_run,
    xl_ridge_cv_choose_run, XL_RIDGE_SPLITS_EMPTY, XL_RIDGE_SPLITS_SINGULAR, XL_RIDGE_SPLITS_ERROR,
)
from core.member_notices import member_notice_add, MEMBER_NOTICE_WORDS, MEMBER_NOTICE_R2_FEW, MEMBER_NOTICE_SPLIT_LEAST
from model_selection.msel_split_spec_run import (
    MselSplitSpec, MselSides, MselGroupCodes, msel_spec_copy, msel_spec_sides, msel_spec_sides_targets,
    msel_spec_stratified, msel_spec_slot_ok,
)
from x_linear.cv_fold_ids_run import xl_kfold_ids_f32_run
from x_linear.bayes_words import bayes_out_words, bayes_v_at, bayes_offset_at, ard_out_words, ard_dk_at, ard_offset_at, ard_sigma_at
from x_linear.bayes_words import bayes_score_at, ard_score_at

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime XL_MEMBER_HUBER = 3
comptime XL_MEMBER_BAYES = 4
comptime XL_MEMBER_ARD = 5
comptime XL_MEMBER_LARS = 6
comptime XL_MEMBER_LASSO_LARS = 7
comptime XL_MEMBER_QUANTILE = 8
comptime XL_MEMBER_RIDGE_CLASSIFIER = 9
comptime XL_MEMBER_RIDGE_CV = 10
comptime XL_MEMBER_LASSO_CV = 11
comptime XL_MEMBER_ELASTIC_NET_CV = 12
comptime XL_MEMBER_LOGISTIC_CV = 13
#: LogisticRegressionCV.predict_log_proba: PREDICT_PROBA with MEMBER_FAMILY_QUERY and call.block 1 (core/schema/xlinear.json
#: "query": 1; lane w520-s1), log of the probabilities
comptime XL_QUERY_LOG = 1
comptime XL_MEMBER_ISOTONIC = 14
# lane w550-a3 (2026-12-20; ~/mojolearn-evidence/briefs-20261220b/w523-result.md task A3): the cross-validated and
# information-criterion LARS forms and RidgeClassifierCV, each a composition of the bodies above (the LARS fit, the
# decision, the ridge solve), no second solver
comptime XL_MEMBER_LARS_CV = 15
comptime XL_MEMBER_LASSO_LARS_CV = 16
comptime XL_MEMBER_LASSO_LARS_IC = 17
comptime XL_MEMBER_RIDGE_CLASSIFIER_CV = 18
#: LarsCV / LassoLarsCV cv_alphas_ (float64 1 x grid) and LassoLarsIC criterion_ (float64 1 x steps): training records
comptime XL_MEMBER_BLOCK_CV_ALPHAS = MEMBER_BLOCK_FAMILY + 16
comptime XL_MEMBER_BLOCK_CRITERION = MEMBER_BLOCK_FAMILY + 17
comptime XL_MEMBER_BLOCK_CV_RESULTS = MEMBER_BLOCK_FAMILY + 3
#: RidgeClassifierCV cv_results_' extents (float64 [n_samples, n_targets, n_alphas]; the schema's shape_block), by name
#: only: never in the BY-INDEX walk
comptime XL_MEMBER_BLOCK_CV_SHAPE = MEMBER_BLOCK_FAMILY + 18
#: RidgeCV's intercept_, alpha_ and best_score_ (float64 views of its SCALARS, `_ridge_cv_view`; lane w708), by name
#: only: never in the BY-INDEX walk, which carries SCALARS whole
comptime XL_MEMBER_BLOCK_RCV_INTERCEPT = MEMBER_BLOCK_FAMILY + 19
comptime XL_MEMBER_BLOCK_RCV_ALPHA = MEMBER_BLOCK_FAMILY + 20
comptime XL_MEMBER_BLOCK_RCV_SCORE = MEMBER_BLOCK_FAMILY + 21
#: and their extents (float64 1 x 1, -1 a float; lane w708b, the schema's shape_block), by name only
comptime XL_MEMBER_BLOCK_RCV_INTERCEPT_SHAPE = MEMBER_BLOCK_FAMILY + 30
comptime XL_MEMBER_BLOCK_RCV_ALPHA_SHAPE = MEMBER_BLOCK_FAMILY + 31
comptime XL_MEMBER_BLOCK_RCV_SCORE_SHAPE = MEMBER_BLOCK_FAMILY + 32
#: RidgeClassifier's and RidgeClassifierCV's intercept_ and its extent (lane w708c; the schema's block and shape_block),
#: by name only: INTERCEPT whole and [outputs]; without an intercept its first word 0.0 and [-1], the float 0.0 for any
#: class count (scikit-learn 1.9.1 _base.py `_set_intercept`)
comptime XL_MEMBER_BLOCK_RCLS_INTERCEPT = MEMBER_BLOCK_FAMILY + 33
comptime XL_MEMBER_BLOCK_RCLS_INTERCEPT_SHAPE = MEMBER_BLOCK_FAMILY + 34
#: RidgeClassifier's n_iter_ (float64 1 x targets after an 'lsqr' fit, else no rows), by name only
comptime XL_MEMBER_BLOCK_RCLS_ITERS = MEMBER_BLOCK_FAMILY + 36
#: RidgeClassifier's solver_ code (float64 1 x 1: 0 'cholesky', 1 'lbfgs' after a fit with positive=True; lane w708), by
#: name only: the walk carries a positive fit's SCALARS word [1]. QuantileRegressor's solver_ code (lane w747b: 0 ADMM,
#: else optimize/words.mojo LP_SOLVER_*, 1 primal simplex, 2 dual simplex, 3 interior point), a view of its SCALARS' third word
comptime XL_MEMBER_BLOCK_SOLVER = MEMBER_BLOCK_FAMILY + 22
#: LogisticRegressionCV (lane w708): every fold's and C's iteration count (float64 1 x folds Cs, `n_iter_`; the last
#: block of the walk after a fit), then by name only what `_logcv_view` answers in the layout use_legacy_attributes chose
comptime XL_MEMBER_BLOCK_LCV_ITERS = MEMBER_BLOCK_FAMILY + 23
comptime XL_MEMBER_BLOCK_LCV_C = MEMBER_BLOCK_FAMILY + 24
comptime XL_MEMBER_BLOCK_LCV_C_SHAPE = MEMBER_BLOCK_FAMILY + 25
comptime XL_MEMBER_BLOCK_LCV_L1_RATIO = MEMBER_BLOCK_FAMILY + 26
comptime XL_MEMBER_BLOCK_LCV_ITERS_SHAPE = MEMBER_BLOCK_FAMILY + 27
comptime XL_MEMBER_BLOCK_LCV_SCORES_SHAPE = MEMBER_BLOCK_FAMILY + 28
comptime XL_MEMBER_BLOCK_LCV_PATHS_SHAPE = MEMBER_BLOCK_FAMILY + 29
comptime XL_MEMBER_BLOCK_LCV_L1_RATIOS = MEMBER_BLOCK_FAMILY + 35  # l1_ratios_ (lane w999)
comptime XL_MEMBER_BLOCK_ALPHAS = MEMBER_BLOCK_FAMILY + 4
comptime XL_MEMBER_BLOCK_MSE_PATH = MEMBER_BLOCK_FAMILY + 5
comptime XL_MEMBER_BLOCK_SCORES = MEMBER_BLOCK_FAMILY + 6
comptime XL_MEMBER_BLOCK_THRESHOLDS = MEMBER_BLOCK_FAMILY + 7
comptime XL_MEMBER_BLOCK_LAMBDA = MEMBER_BLOCK_FAMILY + 1
comptime XL_MEMBER_BLOCK_ACTIVE = MEMBER_BLOCK_FAMILY + 2
comptime XL_MEMBER_BLOCK_OUTLIERS = MEMBER_BLOCK_FAMILY
comptime XL_MEMBER_BLOCK_SIGMA = MEMBER_BLOCK_FAMILY + 8
comptime XL_MEMBER_BLOCK_X_OFFSET = MEMBER_BLOCK_FAMILY + 9
comptime XL_MEMBER_BLOCK_FACTOR = MEMBER_BLOCK_FAMILY + 10
# Lane lack-b2 (by name only, never a saved block): BayesianRidge's sigma_ (d x d float32, formed from the factor on
# its first read) and the posterior kinds' X_scale_ (1 x d float32 ones)
comptime XL_MEMBER_BLOCK_BAYES_SIGMA = MEMBER_BLOCK_FAMILY + 11
comptime XL_MEMBER_BLOCK_X_SCALE = MEMBER_BLOCK_FAMILY + 12
# Lane w520-s1a: LassoCV / ElasticNetCV dual_gap_ (float64 1 x 1, the refit's gap / n_samples) and Lars / LassoLars
# coef_path_ (float32 features x steps; alphas_ is XL_MEMBER_BLOCK_ALPHAS, 1 x steps): training records the SAVE walk
# carries (`_held_blocks`, `_training_record_block`), optional at import
comptime XL_MEMBER_BLOCK_DUAL_GAP = MEMBER_BLOCK_FAMILY + 13
comptime XL_MEMBER_BLOCK_COEF_PATH = MEMBER_BLOCK_FAMILY + 14
#: LogisticRegressionCV coefs_paths_ (lane w520-s1a): float32 (K' folds Cs) x n_dof, table k the rows
#: [k folds Cs, (k + 1) folds Cs); read per class label by the core's labels_dict "label_tables_like" scores_
comptime XL_MEMBER_BLOCK_COEFS_PATHS = MEMBER_BLOCK_FAMILY + 15
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]


def xl_member_param_count(kind: Int) -> Int:
    """The MEMBER_OP_NEW word count of `kind` (0: unknown kind)."""
    if kind >= 0 and kind <= 2:
        return 7
    if kind == XL_MEMBER_HUBER:
        return 6
    if kind == XL_MEMBER_BAYES:
        return 11  # [10] compute_score (lane w520-s1a)
    if kind == XL_MEMBER_ARD:
        return 10  # [9] compute_score (lane w520-s1a)
    if kind == XL_MEMBER_LARS or kind == XL_MEMBER_LASSO_LARS:
        return 7  # [5] jitter, [6] random_state (lane w706); one layout, Lars' [4] is 0
    if kind == XL_MEMBER_QUANTILE:
        return 11  # [6] the solver's code, [7 .. 10] the linear program's limit and tolerances (lane w747a)
    if kind == XL_MEMBER_RIDGE_CLASSIFIER:
        return 3
    if kind == XL_MEMBER_RIDGE_CV:
        return 5  # + the A alphas (word 4)
    if kind == XL_MEMBER_LASSO_CV or kind == XL_MEMBER_ELASTIC_NET_CV:
        return 12  # + the L ratios (word 9) and, when explicit, the G alphas (word 7); lane w689: + selection, seed
    if kind == XL_MEMBER_LOGISTIC_CV:
        return 10  # + the C values (word 6) and the l1_ratios after them
    if kind == XL_MEMBER_ISOTONIC:
        return 7
    if kind == XL_MEMBER_LARS_CV or kind == XL_MEMBER_LASSO_LARS_CV:
        return 6  # lane w550-a3: [1] fit_intercept, [2] max_iter, [3] cv, [4] max_n_alphas, [5] positive
    if kind == XL_MEMBER_LASSO_LARS_IC:
        return 7  # lane w550-a3: [1] fit_intercept, [2] max_iter, [3] criterion, [4] positive, [5] [6] noise_variance
    if kind == XL_MEMBER_RIDGE_CLASSIFIER_CV:
        return 5  # lane w550-a3: + the A alphas (word 4), then a class_weight tail
    return 0


def _enetcv(kind: Int) -> Bool:
    return kind == XL_MEMBER_LASSO_CV or kind == XL_MEMBER_ELASTIC_NET_CV


def _quantile_solver_name(solver: Int) -> String:
    """A linear-programming solver's word (x_linear/quantile_lp.mojo QLP_*), for a refusal's text."""
    if solver == QLP_HIGHS:
        return String("highs")
    if solver == QLP_DUAL:
        return String("highs-ds")
    if solver == QLP_IPM:
        return String("highs-ipm")
    return String("revised simplex")


def _lars(kind: Int) -> Bool:
    """The kinds whose state is a LARS path's (coef_, active_, alphas_, coef_path_): Lars, LassoLars and, lane
    w550-a3, the cross-validated forms, whose refit is that path."""
    return (kind == XL_MEMBER_LARS or kind == XL_MEMBER_LASSO_LARS or kind == XL_MEMBER_LARS_CV
            or kind == XL_MEMBER_LASSO_LARS_CV)


def _lars_cv(kind: Int) -> Bool:
    return kind == XL_MEMBER_LARS_CV or kind == XL_MEMBER_LASSO_LARS_CV


def xl_member_scalar_count(kind: Int) -> Int:
    """The SCALARS block length of `kind`."""
    if kind == XL_MEMBER_HUBER or kind == XL_MEMBER_QUANTILE:
        return 3  # QuantileRegressor (lane w747b): [intercept, n_iter, the code of the solver that ran]
    if kind == XL_MEMBER_BAYES or kind == XL_MEMBER_LASSO_LARS_IC:
        # LassoLarsIC (lane w550-a3): [intercept, n_iter, alpha_, noise_variance_]
        return 4
    if kind == XL_MEMBER_ARD or _lars(kind) or kind == XL_MEMBER_RIDGE_CV or kind == XL_MEMBER_ISOTONIC:
        return 3
    if _enetcv(kind):
        return 4
    return 2


struct XLinearMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var params: List[Float64]
    var fitted: Bool
    var features: Int
    # [coef (features) | intercept]: the decision block of one target.
    var block: List[Float32]
    var scalars: List[Float64]
    # HuberRegressor's outlier flag of each training row (kernel bytes), and
    # their int32 export words, made once at the first export.
    var flags: List[UInt8]
    var outliers: List[Int32]
    # A per-feature fitted record of the kind (ARDRegression's lambda_).
    var record: List[Float32]
    # The active feature indices of a LARS path (`active_`).
    var active: List[Int32]
    # True after a fit (the training records are held), False after an import.
    var trained: Bool
    # Classifier kinds: the class count and the decision rows T (`block`
    # then holds T rows of [coef | intercept], what every decision reads;
    # `record` the fit's [coef (T x features) | intercept (T)] words the
    # export views).
    var classes: Int
    var outputs: Int
    # A second fitted record (the CV paths' mse_path_, LogisticRegressionCV's
    # scores_) and the classifiers' intercept words staged by an import.
    var path: List[Float32]
    var extra: List[Float64]
    # BayesianRidge / ARDRegression's posterior (PREDICT_STD; lane
    # mf-iterimp2): BayesianRidge's factor (V features x features, then ev
    # features), ARDRegression's sigma_ (dk x dk) and its dk kept columns
    # (lambda_ < threshold_lambda, the fit's rule), and X_offset_.
    var factor: List[Float32]
    var sigma: List[Float32]
    var offset: List[Float32]
    var kept: List[Int32]
    var dk: Int
    # Lane lack-b2: BayesianRidge's sigma_ (d x d, formed from the factor on its first read, as the old public
    # property formed it: x_linear/bayes_sigma_run.mojo `xl_bayes_sigma_run`) and the posterior kinds' X_scale_ (d ones, as
    # the old PACK wrote them); export blocks XL_MEMBER_BLOCK_BAYES_SIGMA / XL_MEMBER_BLOCK_X_SCALE, by name only.
    # Emptied by `forget` and whenever the factor changes (a fit, an import).
    var bayes_sigma: List[Float32]
    var x_scale: List[Float32]
    # THE SPLITTER CV (lane mf-split5): the fold count of the last fit (the
    # rows of mse_path_ / scores_; a splitter's is the fit's), and the FIT
    # NOTICES (core/member_notices.mojo: RidgeCV's undefined split R^2).
    var cv_folds: Int
    var notices: List[Float64]
    # LassoCV / ElasticNetCV dual_gap_ (one word after a fit or an import that brought it; lane w520-s1a);
    # LogisticRegressionCV: every fold's and C's iteration count (folds x Cs, `n_iter_`; lane w708)
    var gap: List[Float64]
    # LogisticRegressionCV coefs_paths_ (lane w520-s1a): K' tables of folds x Cs rows of n_dof words, after a fit or an
    # import that brought them
    var paths: List[Float32]
    # RidgeClassifierCV cv_results_' extents [n_samples, n_targets, n_alphas] (float64, the attribute's shape block,
    # XL_MEMBER_BLOCK_CV_SHAPE), written at its export from the record's length; empty otherwise
    var cv_shape: List[Float64]
    # LogisticRegressionCV scores_ (float64, lane w999: they were float32 words in `path`): folds x (Cs x ratios), in
    # the layout its attributes have
    var cv_scores: List[Float64]

    def __init__(out self):
        self.params = List[Float64]()
        self.fitted = False
        self.features = 0
        self.block = List[Float32]()
        self.scalars = List[Float64]()
        self.flags = List[UInt8]()
        self.outliers = List[Int32]()
        self.record = List[Float32]()
        self.active = List[Int32]()
        self.trained = False
        self.classes = 0
        self.outputs = 1
        self.path = List[Float32]()
        self.extra = List[Float64]()
        self.factor = List[Float32]()
        self.sigma = List[Float32]()
        self.offset = List[Float32]()
        self.kept = List[Int32]()
        self.dk = 0
        self.bayes_sigma = List[Float32]()
        self.x_scale = List[Float32]()
        self.cv_folds = 0
        self.notices = List[Float64]()
        self.gap = List[Float64]()
        self.paths = List[Float32]()
        self.cv_shape = List[Float64]()
        self.cv_scores = List[Float64]()

    def forget(mut self):
        self.fitted = False
        self.features = 0
        self.block = List[Float32]()
        self.scalars = List[Float64]()
        self.flags = List[UInt8]()
        self.outliers = List[Int32]()
        self.record = List[Float32]()
        self.active = List[Int32]()
        self.trained = False
        self.classes = 0
        self.outputs = 1
        self.path = List[Float32]()
        self.extra = List[Float64]()
        self.factor = List[Float32]()
        self.sigma = List[Float32]()
        self.offset = List[Float32]()
        self.kept = List[Int32]()
        self.dk = 0
        self.bayes_sigma = List[Float32]()
        self.x_scale = List[Float32]()
        self.cv_folds = 0
        self.notices = List[Float64]()
        self.gap = List[Float64]()
        self.paths = List[Float32]()
        self.cv_shape = List[Float64]()
        self.cv_scores = List[Float64]()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# XLinearMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same
# refusals; FREE's state is freed after the unlock). V6: the store became MemberStoreTable[XLinearMemberSlot]
# (generation / live moved from the slot to the store's cell); name and version moved together.
# V5 (hand-numbers, 2026-12-08): XLinearMemberSlot gained `bayes_sigma`, `x_scale`, which moved neither
# (core/shared_slot.mojo THE RULE).
# V7 (lane w520-s1a): XLinearMemberSlot gained `gap`; name and version moved together.
# V8 (merge of lanes w550-a3 / w550-a4): XLinearMemberSlot gained `cv_shape` (RidgeClassifierCV cv_results_'
# extents); name and version moved together.
# V9 (lane w999): XLinearMemberSlot gained `cv_scores`; name and version moved together.
comptime _STORE = MemberStore[XLinearMemberSlot, "MojolearnXLinearMemberStoreV9", 9, "x_linear", _CHUNK, _INDEX_SPAN]
comptime _SlotP = MutPointer[XLinearMemberSlot, MutUntrackedOrigin]
comptime _CallP = MutPointer[MemberCall, MutUntrackedOrigin]


def _mint(var params: List[Float64]) raises -> Int:
    """A new state holding the parameter words (built here, outside the store's lock; a default state is forgotten)."""
    var state = XLinearMemberSlot()
    state.params = params^
    return _STORE.mint(state^)


def _kind(slot: _SlotP) -> Int:
    return Int(slot[].params[0])


def _name(slot: _SlotP) -> String:
    var kind = _kind(slot)
    if kind == 0:
        return String("PoissonRegressor")
    if kind == 1:
        return String("GammaRegressor")
    if kind == 2:
        return String("TweedieRegressor")
    if kind == XL_MEMBER_HUBER:
        return String("HuberRegressor")
    if kind == XL_MEMBER_BAYES:
        return String("BayesianRidge")
    if kind == XL_MEMBER_ARD:
        return String("ARDRegression")
    if kind == XL_MEMBER_LARS:
        return String("Lars")
    if kind == XL_MEMBER_LASSO_LARS:
        return String("LassoLars")
    if kind == XL_MEMBER_QUANTILE:
        return String("QuantileRegressor")
    if kind == XL_MEMBER_RIDGE_CV:
        return String("RidgeCV")
    if kind == XL_MEMBER_LASSO_CV:
        return String("LassoCV")
    if kind == XL_MEMBER_ELASTIC_NET_CV:
        return String("ElasticNetCV")
    if kind == XL_MEMBER_LOGISTIC_CV:
        return String("LogisticRegressionCV")
    if kind == XL_MEMBER_ISOTONIC:
        return String("IsotonicRegression")
    if kind == XL_MEMBER_LARS_CV:
        return String("LarsCV")
    if kind == XL_MEMBER_LASSO_LARS_CV:
        return String("LassoLarsCV")
    if kind == XL_MEMBER_LASSO_LARS_IC:
        return String("LassoLarsIC")
    if kind == XL_MEMBER_RIDGE_CLASSIFIER_CV:
        return String("RidgeClassifierCV")
    return String("RidgeClassifier")


def _loss_name(slot: _SlotP) -> String:
    # The class attribute `_loss_name` (Tweedie: None -> "HalfTweedieLoss").
    var kind = _kind(slot)
    return String("HalfPoissonLoss") if kind == 0 else (
        String("HalfGammaLoss") if kind == 1 else String("HalfTweedieLoss"))


def _capabilities(kind: Int) -> Int:
    """The bits `kind` honors; kind -1: the family's union."""
    # MEMBER_GIL_FREE, every kind (THE GIL RULE, core/member_abi.mojo; the
    # trace is in fx-gil-RESULT.md, round 4): the store has its own lock;
    # every operation is calls of the x_linear operations entry (fit, class
    # prep, decisions, and for the expansion kinds the Spearman, Huber and
    # best-alpha words) on per-call buffers or the slots the request names, and the
    # metrics R^2 entry with no weights (no base helper is called). The entry
    # touches no CPython or GIL; the state it reaches (the x_linear context,
    # the pinned download stages) has its own lock. On a GPU route the
    # callers run one worker.
    var bits = MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_GIL_FREE
    if kind != XL_MEMBER_ISOTONIC:
        # IsotonicRegression has no score method and no coefficients.
        # Every score takes sample_weight (`_glm_score`'s D^2, `_cls_score`'s accuracy, `_score`'s R^2: lane w1047).
        bits |= MEMBER_CAN_SCORE | MEMBER_CAN_COEF | MEMBER_CAN_WEIGHTED_SCORE
    if _weighted(kind):
        bits |= MEMBER_CAN_SAMPLE_WEIGHT
    if kind < 0 or _classifier(kind):
        bits |= MEMBER_CAN_DECISION | MEMBER_CAN_CLASSIFIER
    if kind < 0 or kind == XL_MEMBER_LOGISTIC_CV:
        bits |= MEMBER_CAN_PREDICT_PROBA
    if kind < 0 or kind == XL_MEMBER_ISOTONIC:
        bits |= MEMBER_CAN_TRANSFORM
    if kind < 0 or _posterior_kind(kind):
        bits |= MEMBER_CAN_PREDICT_STD
    if (kind < 0 or kind == XL_MEMBER_RIDGE_CV or kind == XL_MEMBER_LOGISTIC_CV or kind == XL_MEMBER_RIDGE_CLASSIFIER
            or kind == XL_MEMBER_LASSO_CV or kind == XL_MEMBER_ELASTIC_NET_CV or _lars_cv(kind)):  # (LarsCV too: w850)
        # Lane mf-split5: RidgeCV's split path (undefined R^2), a splitter's
        # warning (LogisticRegressionCV over StratifiedKFold). Lane w708:
        # RidgeClassifier's positive=True fit cut by max_iter. Lane w742:
        # LassoCV / ElasticNetCV given a Gram matrix that a fold recomputes.
        bits |= MEMBER_CAN_NOTICES
    if kind < 0 or kind == XL_MEMBER_RIDGE_CV:
        bits |= MEMBER_CAN_MULTI_OUTPUT  # a y of several targets, as scikit-learn's RidgeCV (lane w708)
    if kind < 0:
        # THE GIVEN y (lane mf-tail5): some CV kind with a stratified splitter
        # reads it (`_reads_given` answers kind-exactly).
        bits |= MEMBER_READS_Y_GIVEN
    return bits


def _reads_given(kind: Int, words: _F64P, count: Int) -> Int:
    """`MEMBER_READS_Y_GIVEN` (core/member_abi.mojo, lane mf-tail5) of a
    kind and its NEW words: a regressor CV kind whose cv is a STRATIFIED
    splitter spec (RidgeCV word 3, LassoCV / ElasticNetCV word 6: minus the
    spec's handle) stratifies on its targets' values, so it reads the given
    y; every other kind and cv reads none (no caller gathers it for them).
    One spec read under its store's lock, once per member class (a
    capability question)."""
    # LarsCV / LassoLarsCV (lane w550-a3): their cv is word 3, as RidgeCV's
    var at = 3 if (kind == XL_MEMBER_RIDGE_CV or _lars_cv(kind)) else (6 if _enetcv(kind) else -1)
    if at < 0 or count <= at or words[unsafe_offset=at] >= 0.0:
        return 0
    try:
        if msel_spec_stratified(msel_spec_copy(Int(-words[unsafe_offset=at])).kind):
            return MEMBER_READS_Y_GIVEN
    except:
        return 0
    return 0


def _posterior_kind(kind: Int) -> Bool:
    """The kinds whose fit holds a posterior (PREDICT_STD)."""
    return kind == XL_MEMBER_BAYES or kind == XL_MEMBER_ARD


def _classifier(kind: Int) -> Bool:
    return (kind == XL_MEMBER_RIDGE_CLASSIFIER or kind == XL_MEMBER_LOGISTIC_CV
            or kind == XL_MEMBER_RIDGE_CLASSIFIER_CV)


def _weighted(kind: Int) -> Bool:
    """Whether `kind`'s fit takes sample weights (kind -1: some kind does). LarsCV, LassoLarsCV and LassoLarsIC take
    none (scikit-learn's fit has no sample_weight; lane w550-a3)."""
    return kind != XL_MEMBER_ARD and not _lars(kind) and kind != XL_MEMBER_LASSO_LARS_IC


from core.member_refusals import member_dense_f32 as _dense, member_not_fitted as _not_fitted, member_score_weights, member_weight_rows
from glm.linear_refusals import linear_codes_view as _codes_view, linear_index_bounds, linear_rows_bound


def _whole(call: _CallP, estimator: String) raises:
    # MEMBER_SPLITS_GIVEN (lane typed-core-L1 wave 4e): column_index then
    # carries the caller's cv splits, not a column selection.
    var columns = call[].column_index.rows > 0 and (call[].flags & MEMBER_SPLITS_GIVEN) == 0
    if call[].row_index.rows > 0 or columns:
        raise Error("TypeError: a " + estimator + " member reads whole host views (no row or column index)")


@always_inline
def _there(call: _CallP) -> Bool:
    """Whether this fit was handed its y or its sample weights in a device slot (lane w1090f; MEMBER_DEVICE_Y_FIT,
    MEMBER_DEVICE_W_FIT: `member_handoff_enter` made each view the slot's negative word). Two compares, once or twice a
    fit; every body below then reads the targets and the weights as slots (x_linear/fit_words.mojo), a host one of the
    two put beside the other by one upload."""
    return call[].y.data < 0 or (call[].weights.rows > 0 and call[].weights.data < 0)


def _weights_there(call: _CallP, n: Int, mut held: List[MemberLeft]) raises -> Int:
    """The word of the slot of a fit's sample weights (`_there`); 0 without weights."""
    return fw_placed(call[].route, call[].weights.data, n, held) if call[].weights.rows > 0 else 0


def _split_labels(call: _CallP, spec: MselSplitSpec, mut home: List[Float32]) raises -> Int:
    """The address word of the y a cv splitter's plan reads: the fit's own host address, or of a y in a slot 0 for a
    splitter of the rows alone. A STRATIFYING SPLITTER (lane w1090h): the slot's own word, where its programs read the
    store that holds the slot (model_selection/msel_split_spec_run.mojo `msel_spec_slot_ok`): the plan then reads a
    classifier's codes, and codes a regressor's one column of targets, where they lie (`msel_spec_sides`,
    `msel_spec_sides_targets`). Elsewhere, and beside THE GIVEN y (host words the plan reads in the targets' place),
    the slot comes home, into `home`, once and counted, as it did for every stratifying splitter before. The caller
    names `home` after the plan."""
    var y = call[].y
    if y.data >= 0:
        return y.data
    if not msel_spec_stratified(spec.kind):
        return 0
    if _given_at(call) == 0 and y.cols == 1 and msel_spec_slot_ok(spec, call[].route.mode, call[].route.vendor):
        return y.data
    home = member_handoff_home(call[].route, member_word_view(y.data, y.rows, y.cols))
    return Int(home.unsafe_ptr())


def _targets(call: _CallP, kind: Int, n: Int, estimator: String, mut joined: List[Float32], mut has_sw: Int,
             mut held: List[MemberLeft], t_n: Int = 1) raises -> Int:
    """`_with_weights`: the target words the fit reads (the targets alone,
    or the targets then the weights in `joined`). Returns their address;
    `has_sw` says which. `t_n`: y's columns (RidgeCV's several targets, n x T row-major words, lane w708). Of a fit
    handed either in a slot (`_there`): the word of y's slot, or of the two laid out in one, which `held` owns."""
    has_sw = 0
    if call[].weights.rows == 0:
        return call[].y.data
    if not _weighted(kind):
        raise Error("TypeError: " + estimator + ".fit() takes no sample_weight")
    member_weight_rows(call[].weights, n, estimator)
    if _there(call):
        var laid = MemberBlockParts()
        laid.words_at(call[].y.data, t_n * n)
        laid.words_at(call[].weights.data, n)
        has_sw = 1
        return fw_block(call[].route, laid, held)
    # Unfilled: the two copies write every word (the door's `_xl_join` over
    # `admitted_storage_native`, fx-rows 2026-11-18, made no zero pass).
    joined = List[Float32](unsafe_uninit_length=max((t_n + 1) * n, 1))
    unsafe_memcpy(dest=joined.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].y.data), count=t_n * n)
    unsafe_memcpy(dest=joined.unsafe_ptr().unsafe_offset(t_n * n), src=_F32P(unsafe_from_address=call[].weights.data), count=n)
    has_sw = 1
    return Int(joined.unsafe_ptr())


def _keep_block(slot: _SlotP, result: List[Float32], d: Int):
    slot[].block = List[Float32](length=d + 1, fill=0.0)
    unsafe_memcpy(dest=slot[].block.unsafe_ptr(), src=result.unsafe_ptr(), count=d + 1)
    slot[].features = d


#: warm_start (lane w659): the FIT option word 0 of PoissonRegressor, GammaRegressor, TweedieRegressor and
#: HuberRegressor (core/schema/xlinear.json "pack": {"fit_option": 0}), read by core/member_history.mojo
#: `history_asked` (the one FIT option word reader); no other kind of this member sends fit options
comptime _FIT_OPTION_WARM = 0
#: solver (lane w749a): the FIT option word 1 of PoissonRegressor, GammaRegressor and TweedieRegressor
#: (core/schema/xlinear.json "pack": {"fit_option": 1}; the spellings' codes are x_linear/glm_lbfgs.mojo's
#: GLM_SOLVER_NEWTON 0 and GLM_SOLVER_LBFGS 1), sent as the request's sixth int word; read once a fit
comptime _FIT_OPTION_GLM_SOLVER = 1
#: the LARS family's FIT option words (core/schema/xlinear.json): eps [0] of Lars, LassoLars, LarsCV, LassoLarsCV and
#: LassoLarsIC, fit_path [1] of Lars and LassoLars; each read once a fit
comptime _FIT_OPTION_LARS_EPS = 0
comptime _FIT_OPTION_LARS_PATH = 1


def _lars_path_asked(call: _CallP) -> Bool:
    """fit_path: False only where its option word says so (a caller that sends no options keeps the path)."""
    if (call[].flags & MEMBER_FIT_OPTIONS) == 0 or call[].param_count <= _FIT_OPTION_LARS_PATH:
        return True
    return fit_option(call, _FIT_OPTION_LARS_PATH) != 0.0


def _warm_start_words(slot: _SlotP, call: _CallP, kind: Int, d: Int, fi: Bool, estimator: String) raises -> List[Float64]:
    """The warm start's words for the GLM kinds (0-2) and HuberRegressor (3), empty for a cold start (no option, an
    unfitted state, any other kind). scikit-learn 1.9.1: the GLMs start L-BFGS at (coef_, intercept_) (coef_ alone
    without an intercept), Huber at (coef_, intercept_, scale_); here the GLM words are [coef | intercept, 0 without
    one] (x_linear/glm_host.mojo's d + 1 start words) and Huber's [coef | intercept with fit_intercept | log(scale_)]
    (huber_fit's theta, whose last word is the log of the scale; the log is pinned, `identical_log64`, so every
    column starts from the same word). A fitted state of another feature count is refused (scikit-learn's minimizer
    fails on the shape). Once per fit; the loop is over the coefficients."""
    var words = List[Float64]()
    if kind > XL_MEMBER_HUBER or not slot[].fitted or not history_asked(call, _FIT_OPTION_WARM):
        return words^
    if slot[].features != d or len(slot[].block) < d or len(slot[].scalars) < 2:
        raise Error("ValueError: " + estimator + " warm_start=True: the fitted coef_ has " + String(slot[].features)
            + " features but X has " + String(d) + "; fit with warm_start=False to start from zero")
    words.reserve(d + 2)
    for j in range(d):  # driver-loop: over the coefficients (model structure), once per warm fit
        words.append(Float64(slot[].block[j]))
    if kind == XL_MEMBER_HUBER:
        if fi:
            words.append(slot[].scalars[0])
        words.append(identical_log64(slot[].scalars[1]))
    else:
        words.append(slot[].scalars[0] if fi else 0.0)
    return words^


def _fit(slot: _SlotP, call: _CallP, mut held: List[MemberLeft]) raises:
    """A regressor's fit. `held` (lane w1090f): the slots the fit makes of a y or of weights in one; `_op` keeps it past
    the fit."""
    var estimator = _name(slot)
    var kind = _kind(slot)
    _whole(call, estimator)
    if (call[].flags & MEMBER_FIT_MEMBERS) != 0:  # (lane w1431: one bit test a fit; 0 of every lone fit)
        _fit_members(call)  # (the carrier of several members' calls: it names no index, so `_whole` passed it)
        return
    # IsotonicRegression.fit_transform (lane cfix-a: the C path's FIT with fit_output TRANSFORM was refused, "has no
    # transform"): the fit, then `_predict` (the transform's own body, `_op`) over the same X into `dst`, the Python
    # door's order (bindings/member_xlinear_boundary_door.mojo `xl_isotonic_public_fit`: fit, then the held transform
    # over the admitted column). Every other fit_output stays refused.
    var transformed = call[].fit_output == MEMBER_OP_TRANSFORM and kind == XL_MEMBER_ISOTONIC
    if call[].fit_output != 0 and not transformed:
        member_unsupported(estimator, call[].fit_output)
    _dense(call[].x, "X", estimator)
    _dense(call[].y, "y", estimator)
    var n = call[].x.rows
    var d = call[].x.cols
    # RidgeCV takes a y of several targets (n x T; lane w708), every other regressor kind one column
    var t_n = call[].y.cols
    if t_n != 1 and (kind != XL_MEMBER_RIDGE_CV or t_n < 1):
        raise Error("ValueError: a " + estimator + " member fits one target column")
    if call[].y.rows != n:
        raise Error("ValueError: X and y have different numbers of rows")
    linear_index_bounds(estimator, n, d + 1, t_n)
    if _enetcv(kind):
        # its weights ride after the fold ids (`_xl_enetcv_unpack`)
        var words = slot[].params.copy()
        slot[].forget()
        _enetcv_fit(slot, call, words, 1 if words[1] != 0.0 else 0, n, d, held)
        return
    var joined = List[Float32]()
    var has_sw = 0
    var y = _targets(call, kind, n, estimator, joined, has_sw, held, t_n)
    var y_size = n * (1 + has_sw)  # (the one-target kinds' words; RidgeCV's run bodies count their own)
    var p = slot[].params.copy()
    var intercept = 1 if p[1] != 0.0 else 0
    # warm_start (lane w659; PoissonRegressor, GammaRegressor, TweedieRegressor, HuberRegressor): the FIT option word
    # 0, read once per fit, the start taken from the state before it is forgotten (empty: the cold start)
    var start = _warm_start_words(slot, call, kind, d, intercept == 1, estimator)
    var warm = 1 if len(start) > 0 else 0
    slot[].forget()
    if kind == XL_MEMBER_ISOTONIC:
        _isotonic_fit(slot, call, p, n, y, y_size, has_sw)
        _ = joined^
        if transformed:
            _predict(slot, call)  # the dst checks, then the held knots' transform of X (`_isotonic_into`)
        return
    if kind == XL_MEMBER_HUBER:
        # The request words of bindings/x_linear_regressors_unpack.mojo
        # `xl_fit_huber_unpack`; the outlier flags come from the same session.
        var width = d + 2 if intercept == 1 else d + 1
        var ip: List[Int] = [Int(p[2]), intercept, has_sw, warm]
        var fp: List[Float64] = [p[3], p[4], p[5]]
        fp.extend(start.copy())  # lane w659: the warm start's `width` words after the three (none for a cold fit)
        var result = List[Float32](length=d + 4 + width, fill=0.0)
        var flags = List[UInt8](length=n, fill=0)
        var request = XlFitRequest(call[].route.entry.call, ALGO_HUBER, call[].x.data, n * d, n, d, y, y_size, ip^,
            fp^, d + 4 + width, xl_lbfgs_work(width) + n, 1, Int(result.unsafe_ptr()))
        xl_huber_fit_run(request, call[].y.data, Int(flags.unsafe_ptr()), LINK_IDENTITY, p[3])
        _ = joined^
        _keep_block(slot, result, d)
        slot[].scalars = [Float64(result[d]), Float64(result[d + 1]), Float64(Int(result[d + 2]))]
        slot[].flags = flags^
        slot[].fitted = True
        return
    if kind == XL_MEMBER_RIDGE_CV:
        _ridge_cv_fit(slot, call, p, intercept, n, d, y, has_sw, t_n, held)
        _ = joined^
        return
    if _lars_cv(kind):
        # lane w550-a3: LarsCV / LassoLarsCV, the LARS path per split, its residues, the merged grid, the refit
        _lars_cv_fit(slot, call, p, intercept, n, d, held)
        _ = joined^
        return
    if kind == XL_MEMBER_LASSO_LARS_IC:
        # lane w550-a3: LassoLarsIC, one LassoLars path and the information criterion of each step
        _lars_ic_fit(slot, call, p, intercept, n, d, held)
        _ = joined^
        return
    if kind >= XL_MEMBER_BAYES:
        _plain_fit(slot, call, kind, p, intercept, n, d, y, y_size, has_sw, held)
        _ = joined^
        return
    # GLM: the request words of `xl_fit_glm_unpack`.
    var m = d + 1
    # lane w749a: the solver word (0 'newton-cholesky', 1 'lbfgs'), the request's sixth int word: the host column's
    # glm_fit and the device's fit_device each compare it once and run the solver it names
    var ip: List[Int] = [Int(p[2]), intercept, Int(p[3]), has_sw, warm, Int(fit_option(call, _FIT_OPTION_GLM_SOLVER))]
    var fp: List[Float64] = [p[4], p[5], p[6]]
    fp.extend(start^)  # lane w659: the warm start's d + 1 words after the three (none for a cold fit)
    var result = List[Float32](length=d + 3, fill=0.0)
    var request = XlFitRequest(call[].route.entry.call, ALGO_GLM, call[].x.data, n * d, n, d, y, y_size, ip^, fp^,
        d + 3, 3 * n + m * m + 3 * m, 1, Int(result.unsafe_ptr()))
    xl_fit_run(request)
    _ = joined^
    if result[d + 2] < 0:
        raise Error("Some value(s) of y are out of the valid range of the loss '" + _loss_name(slot) + "'.")
    _keep_block(slot, result, d)
    slot[].scalars = [Float64(result[d]), Float64(Int(result[d + 1]))]
    slot[].fitted = True


#: RidgeCV's `alpha_per_target`: its FIT option word (core/schema/xlinear.json "pack": {"fit_option": 0})
comptime _FIT_OPTION_PER_TARGET = 0
#: and its `scoring` (lane w708a): 0 None, else the scorer's code (core/msel_scorer_words.mojo)
comptime _FIT_OPTION_SCORING = 1
#: RidgeClassifierCV's `scoring`: its one FIT option word
comptime _FIT_OPTION_CLS_SCORING = 0
#: 'r2' (core/msel_scorer_words.mojo `_table`'s first row): with a cv it is RidgeCV's own score, the default path
comptime _SCORING_R2 = 2


def _ridge_cv_scoring(call: _CallP) -> Int:
    """The scorer code a RidgeCV fit with a cv runs, 0 for its own score (None, or 'r2', the same number). One word read
    a fit."""
    var code = Int(fit_option(call, _FIT_OPTION_SCORING))
    return 0 if code == _SCORING_R2 else code


def _ridge_cv_scored(slot: _SlotP, call: _CallP, alphas: List[Float64], code: Int, intercept: Int, n: Int, d: Int,
                     y: Int, has_sw: Int, t_n: Int, mut held: List[MemberLeft]) raises:
    """RidgeCV with a `scoring` and cv=None (scikit-learn 1.9.1 _RidgeGCV.fit with a scorer): one fit over the grid that
    keeps every leave-one-out prediction (RIDGE_LOO_PREDICT), the scorer's metric over each alpha's predictions of the
    targets together, or with alpha_per_target of each target alone, the first greatest score, and the ridge at the
    chosen alpha(s): the grid fit's own words where its least squared error chose the same alpha, else one fit for each
    other alpha chosen. cv_results_ then holds the predictions, as scikit-learn's. An alpha whose float32 factor is not
    trusted has no predictions and is not chosen."""
    var estimator = _name(slot)
    var scorer = XlRidgeScorer(code, call[].route, 0, List[Float64](), estimator)
    if has_sw == 1:
        scorer.check_weighted(estimator)
    var grid = len(alphas)
    var store = slot[].params[2] != 0.0
    var per_target = t_n > 1 and history_asked(call, _FIT_OPTION_PER_TARGET)
    var head = xl_ridge_out(d, grid, t_n)
    var kept = n * t_n * grid
    # the predictions stay where this column keeps them (lane w708c): a slot on a GPU column, else after `result`'s head
    var loo = XlLooPredictions(call[].route, n, t_n, grid)
    var result = List[Float32](length=head if loo.device else head + kept, fill=0.0)
    var none = entry_ref_unresolved()
    # the scores: one a target with alpha_per_target, else one over the targets together
    var each = t_n if per_target else 1
    var columns = List[Float32]()
    var truth = y
    var weights = y + 4 * t_n * n if has_sw == 1 else 0
    var there = _there(call)
    if there:  # (lane w1090f) the scored sides read the targets and the weights in slots of their own
        truth = fw_placed(call[].route, call[].y.data, t_n * n, held)
        weights = _weights_there(call, n, held)
    elif per_target:
        columns = List[Float32](unsafe_uninit_length=t_n * n)
        xl_ridge_target_columns(y, n, t_n, Int(columns.unsafe_ptr()))
        truth = Int(columns.unsafe_ptr())
    var best = List[Int](length=each, fill=-1)
    var scores = List[Float64](length=each, fill=nan_f64())
    var record = List[Float32]()  # cv_results_, with store_cv_results
    var failure = String("")
    try:
        loo.open(False)
        var plain = XlRidgeCvRequest(call[].route.entry.call, call[].x.data, n, d, y, has_sw == 1, intercept == 1,
            alphas.copy(), Int(result.unsafe_ptr()), 0, 0, 0, 0, none)
        plain.loo = RIDGE_LOO_PREDICT
        plain.targets = t_n
        plain.kept = loo.word()
        xl_ridge_cv_plain_run(plain)
        loo.host = Int(result.unsafe_ptr()) + 4 * head
        if xl_ridge_singular(Int(result.unsafe_ptr()), d, grid, t_n):
            raise Error("mojolearn RidgeCV: X'X + alpha I is singular even in float-float (alpha="
                + String(Float64(result[t_n * d + t_n])) + "); rescale X or use a larger alpha")
        for t in range(each):  # driver-loop: over the targets scored apart (each its own side, opened once)
            var cols = 1 if per_target else t_n
            var side_truth = truth + 4 * t * n
            if there:
                side_truth = fw_column(call[].route, truth, n, t_n, t, held) if per_target else truth
            var side = XlScoredSide(call[].route, side_truth, cols, True, weights, n, cols)
            var stopped = String("")
            try:
                side.open()
                for a in range(grid):  # driver-loop: over the alpha grid (one metric run each, on the one device)
                    if not ridge_alpha_scored(result[t_n * d + t_n + 2 + a]):
                        continue
                    loo.values_into(a, t if per_target else -1, 1.0, side)
                    var value = scorer.score(side, slot[].notices)
                    if best[t] < 0 or value > scores[t]:
                        best[t] = a
                        scores[t] = value
            except problem:
                stopped = String(problem)
            var freed = side.close()
            if stopped.byte_length() == 0 and freed.byte_length() > 0:
                stopped = "RuntimeError: RidgeCV: a scored side was not freed: " + freed
            if stopped.byte_length() > 0:
                raise Error(stopped)
        if store:
            record = List[Float32](length=kept, fill=0.0)
            if loo.device:
                loo.read(Int(record.unsafe_ptr()))
            else:
                unsafe_memcpy(dest=record.unsafe_ptr(), src=result.unsafe_ptr().unsafe_offset(head), count=kept)
    except problem:
        failure = String(problem)
    var freed = loo.close()
    if failure.byte_length() == 0 and freed.byte_length() > 0:
        failure = "RuntimeError: RidgeCV: the leave-one-out predictions were not freed: " + freed
    if failure.byte_length() > 0:
        raise Error(failure)
    _ = len(columns)  # read through its address above
    # the model: each target's coefficients at its alpha
    var words = List[Float32](length=t_n * (d + 1), fill=0.0)
    var done = List[Bool](length=t_n, fill=False)
    for t in range(t_n):  # driver-loop: over the targets (one fit an alpha chosen, for every target that chose it)
        if done[t]:
            continue
        var a = max(best[t] if per_target else best[0], 0)
        var refit = List[Float32]()
        if Float32(alphas[a]) != result[t_n * d + t_n]:
            refit = List[Float32](length=xl_ridge_out(d, 1, t_n), fill=0.0)
            var one: List[Float64] = [alphas[a]]
            var again = XlRidgeCvRequest(call[].route.entry.call, call[].x.data, n, d, y, has_sw == 1, intercept == 1,
                one^, Int(refit.unsafe_ptr()), 0, 0, 0, 0, none)
            again.targets = t_n
            xl_ridge_cv_plain_run(again)
            if xl_ridge_singular(Int(refit.unsafe_ptr()), d, 1, t_n):
                raise Error("mojolearn RidgeCV: X'X + alpha I is singular even in float-float (alpha="
                    + String(alphas[a]) + "); rescale X or use a larger alpha")
        var source = Int(refit.unsafe_ptr()) if len(refit) > 0 else Int(result.unsafe_ptr())
        var src = _F32P(unsafe_from_address=source)
        for u in range(t, t_n):  # small-loop(the targets that chose this alpha)
            if per_target and max(best[u], 0) != a:
                continue
            unsafe_memcpy(dest=words.unsafe_ptr().unsafe_offset(u * d), src=src.unsafe_offset(u * d), count=d)
            words[t_n * d + u] = src[unsafe_offset=t_n * d + u]
            done[u] = True
        _ = len(refit)
    _ridge_cv_keep(slot, words, d, t_n)
    var chosen = List[Float64](capacity=each)
    for t in range(each):  # small-loop(the choices)
        chosen.append(alphas[max(best[t], 0)])
    _ridge_cv_scalars(slot, words, d, t_n, chosen^, scores^, history_asked(call, _FIT_OPTION_PER_TARGET))
    if store:
        slot[].record = record^
    slot[].trained = True
    slot[].fitted = True


def _ridge_cv_keep(slot: _SlotP, result: List[Float32], d: Int, t_n: Int):
    """Hold a RidgeCV fit's [coef (T x d) | intercept (T)] words: one target the [coef | intercept] block every
    one-target kind keeps; several (lane w708) the decision block's T rows, and the coefficients (T x d, `coef_`) in
    `path`, which RidgeCV's one-target state leaves empty."""
    if t_n == 1:
        _keep_block(slot, result, d)
        return
    slot[].block = List[Float32](length=t_n * (d + 1), fill=0.0)
    var words = Int(result.unsafe_ptr())
    xl_run_block(Int(slot[].block.unsafe_ptr()), words, words + 4 * t_n * d, t_n, d)
    slot[].path = List[Float32](length=t_n * d, fill=0.0)
    unsafe_memcpy(dest=slot[].path.unsafe_ptr(), src=result.unsafe_ptr(), count=t_n * d)
    slot[].features = d
    slot[].outputs = t_n


def _ridge_cv_scalars(slot: _SlotP, result: List[Float32], d: Int, t_n: Int, var alphas: List[Float64],
                      var scores: List[Float64], per_target: Bool = False):
    """SCALARS of a RidgeCV fit: the T intercepts, then alpha_ and best_score_, each one word (one alpha for every
    target) or T words (alpha_per_target): T + 2 or 3 T words, one target the [intercept, alpha_, best_score_] of
    every earlier state. `per_target`: a one-target fit with alpha_per_target, which appends one word 1, since
    scikit-learn's best_score_ of a y of shape (n, 1) then has shape (1,) (_ridge.py `_score_without_scorer`: the
    mean over axis 0), while its alpha_ stays a float."""
    slot[].scalars = List[Float64](capacity=t_n + len(alphas) + len(scores) + 1)
    for t in range(t_n):  # small-loop(the targets' intercepts)
        slot[].scalars.append(Float64(result[t_n * d + t]))
    slot[].scalars.extend(alphas^)
    slot[].scalars.extend(scores^)
    if per_target and t_n == 1:
        slot[].scalars.append(1.0)


def _ridge_cv_targets(slot: _SlotP) -> Int:
    """The words of alpha_ (and of best_score_) a RidgeCV state holds: 1, or T for a fit that chose per target (a
    one-target state's fourth word, `_ridge_cv_scalars`, leaves it 1)."""
    return max((len(slot[].scalars) - slot[].outputs) // 2, 1)


def _ridge_cv_zero_alpha(slot: _SlotP, call: _CallP, alphas: List[Float64]) raises:
    """RidgeCV and RidgeClassifierCV: an alpha of 0 is refused with cv=None, whose leave-one-out divides by it, and
    served with a cv (scikit-learn 1.9.1 _BaseRidgeCV.fit: alphas > 0, or >= 0 with a cv). The schema refuses the
    negative ones. Once per fit, a handful of compares."""
    if slot[].params[3] != 0.0 or (call[].flags & MEMBER_SPLITS_GIVEN) != 0:
        return
    for a in range(len(alphas)):  # small-loop(the alpha grid)
        if alphas[a] == 0.0:
            raise Error("ValueError: mojolearn " + _name(slot) + ": alphas[" + String(a)
                        + "] is 0; alphas must be > 0 with cv=None (0 is served with a cv)")


def _ridge_cv_fit(slot: _SlotP, call: _CallP, p: List[Float64], intercept: Int, n: Int, d: Int, y: Int,
    has_sw: Int, t_n: Int, mut held: List[MemberLeft]) raises:
    """RidgeCV.fit, the door's three paths (bindings/x_linear_cv_unpack.mojo
    `xl_fit_ridge_cv_unpack`): cv=None (`xl_ridge_cv_plain_run`, the grid in
    one fit); an integer cv, unweighted with at least two rows a fold
    (`xl_ridge_cv_kfold_run`); any other cv, a weighted integer cv included
    (lane mf-split5: the split path, `_ridge_cv_splits`). Word 3 is 0 for
    cv=None, else minus the handle of the cv's splitter spec (an integer cv
    is an unshuffled KFold spec marked `int_cv`).
    T targets (lane w708; scikit-learn 1.9.1 _RidgeGCV and GridSearchCV over Ridge): cv=None is the same one fit,
    whose leave-one-out scores every target from one factor per alpha, one alpha for all by the mean over the
    targets, or with alpha_per_target (the FIT option word 0, read once per fit; the schema refuses it with a cv)
    each target its own; a cv takes the split path, whose score is the targets' mean R^2 (the k-fold kernels score
    one target)."""
    var grid = Int(p[4])
    var alphas = List[Float64](length=grid, fill=0.0)
    for i in range(grid):  # driver-loop: over the alpha grid
        alphas[i] = p[5 + i]
    _ridge_cv_zero_alpha(slot, call, alphas)
    var store = p[2] != 0.0
    var none = entry_ref_unresolved()
    if (call[].flags & MEMBER_SPLITS_GIVEN) != 0:
        # THE DOOR'S SPLIT ROUTE (lane typed-core-L1 wave 4e): the public
        # door's own splits and helper table; word 3 is not read.
        _ridge_cv_given(slot, call, alphas^, intercept, n, d, y, has_sw, t_n, held)
        return
    if p[3] == 0.0:
        var code = Int(fit_option(call, _FIT_OPTION_SCORING))
        if code != 0:
            _ridge_cv_scored(slot, call, alphas, code, intercept, n, d, y, has_sw, t_n, held)
            return
        # store_cv_results: the fit keeps every sample's leave-one-out squared error after its words (scikit-learn's
        # cv_results_ of shape (n_samples, n_alphas), or (n_samples, n_targets, n_alphas)); n x T x A words more only
        # then. alpha_per_target: 2 T words more, each target's choice and its error
        var per_target = t_n > 1 and history_asked(call, _FIT_OPTION_PER_TARGET)
        var head = xl_ridge_out(d, grid, t_n)
        var result = List[Float32](length=head + (n * t_n * grid if store else 0) + (2 * t_n if per_target else 0),
                                   fill=0.0)
        var plain = XlRidgeCvRequest(call[].route.entry.call, call[].x.data, n, d, y, has_sw == 1, intercept == 1,
            alphas^, Int(result.unsafe_ptr()), 0, 0, 0, 0, none)
        # scikit-learn's _RidgeGCV scores a single alpha too: best_score_ is its leave-one-out score, never 0
        plain.loo = RIDGE_LOO_KEEP if store else RIDGE_LOO_SCORE
        plain.targets = t_n
        plain.per_target = per_target
        xl_ridge_cv_plain_run(plain)
        if xl_ridge_singular(Int(result.unsafe_ptr()), d, grid, t_n):
            raise Error("mojolearn RidgeCV: X'X + alpha I is singular even in float-float (alpha="
                + String(Float64(result[t_n * d + t_n])) + "); rescale X or use a larger alpha")
        _ridge_cv_keep(slot, result, d, t_n)
        var chosen_alphas = List[Float64](capacity=t_n if per_target else 1)
        var chosen_scores = List[Float64](capacity=t_n if per_target else 1)
        if per_target:
            # scikit-learn's alpha_ and best_score_ of shape (n_targets,): each target's own first best alpha (the
            # user's value; index 0 when no alpha's factor was trusted and the fit is the float-float one at it)
            var at = ridge_per_target_at(n, d, t_n, grid, store)
            for t in range(t_n):  # small-loop(the targets' choices)
                chosen_alphas.append(p[5 + max(Int(result[at + t]) - 1, 0)])
                chosen_scores.append(-Float64(result[at + t_n + t]))
        else:
            # alpha_ is the user's own value, as the k-fold and split paths keep it (`chosen[best]`): the grid entry
            # whose float32 the plain fit chose (scikit-learn's alpha_ = 0.1, never float32(0.1) = 0.10000000149011612)
            var alpha32 = result[t_n * d + t_n]
            var alpha_ = Float64(alpha32)
            for i in range(grid):  # small-loop(the alpha grid, once per fit)
                if Float32(p[5 + i]) == alpha32:
                    alpha_ = p[5 + i]
                    break
            chosen_alphas.append(alpha_)
            chosen_scores.append(Float64(result[t_n * d + t_n + 1]))
        _ridge_cv_scalars(slot, result, d, t_n, chosen_alphas^, chosen_scores^,
                          history_asked(call, _FIT_OPTION_PER_TARGET))
        if store:
            # cv_results_: each sample's squared leave-one-out error of every target and alpha (x_linear/ridge.mojo
            # `ridge_cv_at`, sample-major), as scikit-learn 1.9.1 _RidgeGCV stores looe ** 2 for scoring None
            slot[].record = List[Float32](length=n * t_n * grid, fill=0.0)
            unsafe_memcpy(dest=slot[].record.unsafe_ptr(), src=result.unsafe_ptr().unsafe_offset(head), count=n * t_n * grid)
        slot[].trained = True
        slot[].fitted = True
        return
    # Word 3 > 0 (lane typed-core-L1 wave 4d): the public door's k-fold path
    # with the integer cv's fold count taken straight (that door decided the
    # path by the rule below and mints no spec); < 0: minus a spec's handle.
    var direct = p[3] > 0.0
    var spec = MselSplitSpec()
    var folds = Int(p[3])
    var int_cv = True
    # THE C PATH (lane fam2-a, 2026-12-06): an integer cv comes as word 3 > 0 (core/schema/xlinear.json packs it).
    # Its range [2, n_samples] is the schema's (`min`, `rows_text`, checked at fit_xy in the public door's words and
    # place: lane afam2-a), so word 3 is never 0 < cv < 2 or above the rows here; the Python public door passes
    # word 3 > 0 only on its k-fold rule. (The range check lane fam2-a added here is removed: the schema owns it.)
    if not direct:
        spec = _spec_of(p[3], call)
        folds = spec.k
        int_cv = spec.int_cv
    if int_cv and has_sw == 0 and folds >= 2 and n // folds >= 2 and t_n == 1 and _ridge_cv_scoring(call) == 0:
        # `_fit_kfold`: the k-fold scores on the binding, the first best
        # finite score chosen in Mojo (the door's choice of path, by the same
        # rule: an unweighted integer cv with at least two rows a fold)
        if not (2 <= folds and folds <= n):
            raise Error("mojolearn RidgeCV: cv must be in [2, n_samples]")
        var scores = List[Float64](length=grid, fill=0.0)
        var result = List[Float32](length=xl_ridge_out(d, 1), fill=0.0)
        var chosen = alphas.copy()
        var kfold = XlRidgeCvRequest(call[].route.entry.call, call[].x.data, n, d, y, False, intercept == 1, alphas^,
            Int(result.unsafe_ptr()), folds, Int(scores.unsafe_ptr()), 0, 0, none)
        var best = xl_ridge_cv_kfold_run(kfold)
        if xl_ridge_singular(Int(result.unsafe_ptr()), d, 1):
            raise Error("mojolearn RidgeCV: X'X + alpha I is singular even in float-float (alpha="
                + String(Float64(result[d + 1])) + "); rescale X or use a larger alpha")
        _keep_block(slot, result, d)
        # alpha_ is the user's own value; best_score_ that alpha's k-fold score
        slot[].scalars = [Float64(result[d]), chosen[best], scores[best]]
        slot[].trained = True
        slot[].fitted = True
        return
    if direct:
        # THE C PATH (lane fam2-a; lane doors-meta P4): a weighted integer cv, or fewer than two rows a fold, is the
        # split path over KFold's unshuffled splits (the deleted door's `_xl_int_spec` / `_xl_default_folds`,
        # e8b04101e1^ bindings/member_xlinear_boundary_door.mojo, x_linear_cv_unpack.mojo:122), made here
        # (`_kfold_sides`) and run by the split route's ONE RUN (`_ridge_cv_words`, the route's helper table).
        # Was refused "NotImplementedError: ... does not route yet"
        if not (2 <= folds and folds <= n):
            raise Error("mojolearn RidgeCV: cv must be in [2, n_samples]")
        var sides = _kfold_sides(n, folds)
        _ridge_cv_words(slot, call, _split_words_of(sides), call[].route.fourth, alphas^, intercept, n, d, y, has_sw,
                        t_n, held)
        _ = len(sides.train)  # the RUN read every side through its address
        return
    if spec.int_cv and not (2 <= folds and folds <= n):
        raise Error("mojolearn RidgeCV: cv must be in [2, n_samples]")
    _ridge_cv_splits(slot, call, spec, alphas^, intercept, n, d, y, has_sw, t_n, held)


def _ridge_cv_splits(slot: _SlotP, call: _CallP, spec: MselSplitSpec, var alphas: List[Float64], intercept: Int,
    n: Int, d: Int, y: Int, has_sw: Int, t_n: Int, mut held: List[MemberLeft]) raises:
    """RidgeCV's split path (`_fit_splits`, lane mf-split5): the splits of the
    cv over this fit's rows (`msel_spec_sides`, the splitter door's plans; an
    integer cv: KFold's unshuffled folds, which the door makes by the same
    plan, bindings/x_linear_cv_unpack.mojo `_xl_default_folds`), then the
    ONE BODY `_ridge_cv_words` over the spec's base helper table (the door's
    ONE RUN `xl_ridge_cv_splits_run`, its choice and refit). NUMERICALLY this
    is the door's split path, not its k-fold path: per split R^2 means (the
    k-fold path scores every fold on the binding in one call); the door takes
    the split path for any cv but an unweighted integer one with two rows a
    fold, and so does this member.
    FOLD (lane w33-iterimp, 2026-12-12): this held a second copy of
    `_ridge_cv_words`'s request, RUN, stop refusals, choice, refit and scalars
    (only the helper table and the notice placement differed); it is now that
    one body. Its notices are the body's: one per undefined split R^2 with the
    split index, written before a stop is refused (the PACK raises the
    warnings in split order, then the refusal; the notice text reads no index
    word). The fold X word moved into the body, for every caller."""
    # a regressor's targets: a stratified splitter stratifies on their values, as the door's split (lane mf-del5)
    # (lane mf-tail5: with THE GIVEN y, its values; core/member_abi.mojo `MemberCall.y_given`)
    var home = List[Float32]()
    var sides = msel_spec_sides_targets(spec, n, _split_labels(call, spec, home), _given_at(call),
                                        call[].y_given.dtype, MselGroupCodes(), t_n)
    _ = len(home)  # the plan read it through its address
    if sides.splits() == 0:
        raise Error("mojolearn: cv produced no (train, test) split")
    _ridge_cv_words(slot, call, _split_words_of(sides), spec.rows_helpers, alphas^, intercept, n, d, y, has_sw, t_n,
                    held)
    _ = len(sides.train)  # the RUN read every side through its address


def _ridge_cv_given(slot: _SlotP, call: _CallP, var alphas: List[Float64], intercept: Int, n: Int, d: Int,
    y: Int, has_sw: Int, t_n: Int, mut held: List[MemberLeft]) raises:
    """RidgeCV's split path over THE CALLER'S SPLITS (MEMBER_SPLITS_GIVEN,
    lane typed-core-L1 wave 4e): the public door's split route moved here
    unchanged (bindings/x_linear_native_door.mojo `xl_fit_ridge_cv` and
    bindings/x_linear_cv_unpack.mojo `xl_fit_ridge_cv_splits_unpack`, code
    recoverable at 0ae4b69032): the door's own index lists (`_xl_default_folds`
    / `_xl_cv_splits`, admitted by its UNPACK), its base helper table
    (`route.fourth`), the same request, ONE RUN
    `xl_ridge_cv_splits_run`, the choice and refit `xl_ridge_cv_choose_run`.
    So the values are the door's by construction. Every undefined split R^2
    is written as a notice (MEMBER_NOTICE_R2_FEW, word a: the split index)
    BEFORE a stop is refused, so the caller's PACK raises the warnings in
    split order and then the refusal, as the door's
    `xl_ridge_cv_splits_finish` did."""
    _ridge_cv_words(slot, call, _given_words(call), call[].route.fourth, alphas^, intercept, n, d, y, has_sw, t_n, held)


def _kfold_sides(n: Int, k: Int) -> MselSides:
    """Lane doors-meta P4: an integer cv's splits as scikit-learn's unshuffled KFold makes them (the deleted door's
    `_xl_default_folds`, e8b04101e1^ bindings/x_linear_cv_unpack.mojo:122, the splitters' `msel_plan_kfold` without
    shuffle): fold f's test rows are the contiguous block of n // k rows (one more for the first n % k folds), its
    train rows every other row, in row order. Index bookkeeping only (n x k int64 words, once per such fit): the fold
    starts are a prefix over the k sizes (serial by nature, a handful of folds); the row numbers are written by
    (fold, row block) tasks across every core (audit doors-meta: was one serial n x k loop of appends). The callers
    check 2 <= k <= n first, so every side holds at least one row."""
    var sides = MselSides()
    var bounds = List[Int](capacity=k + 1)
    var start = 0
    for f in range(k):  # driver-loop: over the folds (their sizes and starts)
        var size = n // k + (1 if f < n % k else 0)
        bounds.append(start)
        sides.train.append(List[Int64](length=max(n - size, 1), fill=Int64(0)))
        sides.test.append(List[Int64](length=max(size, 1), fill=Int64(0)))
        start += size
    bounds.append(n)
    var train_at = List[Int](capacity=k)
    var test_at = List[Int](capacity=k)
    for f in range(k):  # driver-loop: over the folds (their two addresses)
        train_at.append(Int(sides.train[f].unsafe_ptr()))
        test_at.append(Int(sides.test[f].unsafe_ptr()))
    var blocks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, blocks)
    var bounds_p = Int(bounds.unsafe_ptr())
    var train_p = Int(train_at.unsafe_ptr())
    var test_p = Int(test_at.unsafe_ptr())

    def _rows(t: Int) {imm bounds_p, imm train_p, imm test_p, imm blocks, imm chunk, imm n}:
        var f = t // blocks
        var lo = (t % blocks) * chunk
        var hi = min(lo + chunk, n)
        var b = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=bounds_p)
        var s = b[unsafe_offset=f]
        var e = b[unsafe_offset=f + 1]
        var tr = MutPointer[Int64, MutUntrackedOrigin](
            unsafe_from_address=MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=train_p)[unsafe_offset=f])
        var te = MutPointer[Int64, MutUntrackedOrigin](
            unsafe_from_address=MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=test_p)[unsafe_offset=f])
        for i in range(lo, hi):  # this task's row block of fold f
            if i < s:
                tr[unsafe_offset=i] = Int64(i)
            elif i < e:
                te[unsafe_offset=i - s] = Int64(i)
            else:
                tr[unsafe_offset=i - (e - s)] = Int64(i)

    if n > 0 and k > 0:
        host_parallelize(_rows, k * blocks, 2 * k * n)
    _ = len(bounds)  # read by the tasks through their addresses
    _ = len(train_at)
    _ = len(test_at)
    return sides^


def _ridge_cv_words(slot: _SlotP, call: _CallP, var words: XlSplitWords, helpers: EntryRef, var alphas: List[Float64],
    intercept: Int, n: Int, d: Int, y: Int, has_sw: Int, t_n: Int, mut held: List[MemberLeft]) raises:
    """RidgeCV's ONE split body over split words (THE CALLER'S SPLITS, an integer cv's KFold splits `_kfold_sides`,
    lane doors-meta P4; a cv spec's splits, `_ridge_cv_splits`, folded in by lane w33-iterimp) and the base helper table
    `helpers` the RUN gathers rows with (the route's fourth, or the spec's `rows_helpers`): the door's request, ONE RUN
    `xl_ridge_cv_splits_run` (a fit, a prediction and an R^2 per split and alpha), its choice and refit
    `xl_ridge_cv_choose_run`. A split with fewer than two test rows is scikit-learn's undefined R^2: one fit notice
    each (MEMBER_NOTICE_R2_FEW, word a the split index), written BEFORE a stop is refused, every mean NaN, the first
    alpha. A stop is refused in the door's words. Once per fit; the caller keeps the split sides alive."""
    var estimator = _name(slot)
    var k = len(words.train)
    var grid = len(alphas)
    var table = List[Float64](length=max(grid * k, 1), fill=0.0)
    var means = List[Float64](length=max(grid, 1), fill=0.0)
    var result = List[Float32](length=xl_ridge_out(d, 1, t_n), fill=0.0)
    var fit_words = List[Float32](length=xl_ridge_out(d, 1, t_n), fill=0.0)
    var code = _ridge_cv_scoring(call)
    # several targets (lane w708): y's columns one after another, for the splits' per-target R^2 (T x n words)
    var columns = List[Float32]()
    var there = _there(call)  # (lane w1090f: each split takes its rows and its targets' columns from the slots)
    if t_n > 1 and code == 0 and not there:
        columns = List[Float32](unsafe_uninit_length=t_n * n)
        xl_ridge_target_columns(y, n, t_n, Int(columns.unsafe_ptr()))
    var status_word = List[Int32](length=1, fill=Int32(0))
    var chosen = alphas.copy()
    var request = XlRidgeCvRequest(call[].route.entry.call, call[].x.data, n, d, y, has_sw == 1, intercept == 1,
        alphas^, Int(result.unsafe_ptr()), 0, Int(table.unsafe_ptr()), Int(means.unsafe_ptr()), k, helpers)
    request.targets = t_n
    request.columns = Int(columns.unsafe_ptr()) if len(columns) > 0 else 0
    if there:
        request.targets_there = fw_placed(call[].route, call[].y.data, t_n * n, held)
        request.weights_there = _weights_there(call, n, held)
    if code != 0:  # `scoring` (lane w708a): the scorer's metric over each split's predictions, in place of the R^2
        request.scorer.append(XlRidgeScorer(code, call[].route, 0, List[Float64](), estimator))
    request.route = call[].route  # (lane w708c) the splits' predictions are scored where this column keeps them
    if call[].x.data < 0:
        # THE FOLD X WORD (lane vdf-scope-linear3): the split path takes each
        # split's rows from the fold slot on the device (x_linear/door_run.mojo
        # `_xl_split_take`) on the same x_prep store.
        request.fold_store = member_fold_store(call)
    var ran = xl_ridge_cv_splits_run(request, words, Int(fit_words.unsafe_ptr()), Int(status_word.unsafe_ptr()),
        estimator)
    var undefined = False
    for s in range(len(ran.undefined)):  # driver-loop: over the cv splits reached (one notice per undefined R^2)
        if ran.undefined[s]:
            undefined = True
            member_notice_add(slot[].notices, MEMBER_NOTICE_R2_FEW, Float64(s))
    slot[].notices.extend(ran.notices.copy())
    if ran.stop_kind == XL_RIDGE_SPLITS_EMPTY:
        raise Error("mojolearn RidgeCV: every cv split needs training and test rows")
    if ran.stop_kind == XL_RIDGE_SPLITS_SINGULAR:
        raise Error("mojolearn RidgeCV: X'X + alpha I is singular even in float-float (alpha="
            + String(Float64(fit_words[t_n * d + t_n])) + "); rescale X or use a larger alpha")
    if ran.stop_kind == XL_RIDGE_SPLITS_ERROR:
        raise Error(ran.error)
    var best = xl_ridge_cv_choose_run(request, undefined)
    _ = len(table)  # the RUN wrote the score table and the means through their addresses
    _ = len(columns)
    _ = len(status_word)
    _ = len(words.train)
    if xl_ridge_singular(Int(result.unsafe_ptr()), d, 1, t_n):
        raise Error("mojolearn RidgeCV: X'X + alpha I is singular even in float-float (alpha="
            + String(Float64(result[t_n * d + t_n])) + "); rescale X or use a larger alpha")
    _ridge_cv_keep(slot, result, d, t_n)
    # alpha_ the user's own value; best_score_ its mean R^2 (NaN when a split's R^2 was undefined)
    var best_alpha: List[Float64] = [chosen[best]]
    var best_mean: List[Float64] = [nan_f64() if undefined else means[best]]  # (nan_f64: the one float64 NaN word)
    _ridge_cv_scalars(slot, result, d, t_n, best_alpha^, best_mean^)
    _ = len(means)
    slot[].cv_folds = k
    slot[].trained = True
    slot[].fitted = True


def _given_words(call: _CallP) raises -> XlSplitWords:
    """THE CALLER'S SPLITS (MEMBER_SPLITS_GIVEN): the int64 rows of
    `call.column_index` as the x_linear RUNs read them, once (the door's
    `_xl_split_words` words). The caller keeps the index buffers alive."""
    var given = call[].column_index
    if given.dtype != MEMBER_I64 or given.cols != 4 or given.home != MEMBER_HOME_HOST or given.rows == 0:
        raise Error("mojolearn: internal error (please report it): MEMBER_SPLITS_GIVEN needs int64 split rows of four words")
    return _split_words_at(given.data, given.rows)


def _split_words_at(rows_at: Int, splits: Int) -> XlSplitWords:
    """The x_linear RUNs' split words from `splits` rows of four int64 words
    (train address, train count, test address, test count) at `rows_at`."""
    var at = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=rows_at)
    var words = XlSplitWords(List[Int](), List[Int](), List[Int](), List[Int]())
    for s in range(splits):  # driver-loop: over the cv splits (their words, once)
        words.train.append(Int(at[unsafe_offset=4 * s]))
        words.train_sizes.append(Int(at[unsafe_offset=4 * s + 1]))
        words.test.append(Int(at[unsafe_offset=4 * s + 2]))
        words.test_sizes.append(Int(at[unsafe_offset=4 * s + 3]))
    return words^


def _split_words_of(sides: MselSides) -> XlSplitWords:
    """The splits' int64 sides as the x_linear RUNs read them: each side's
    address (0 when empty) and count. `sides` stays alive in the caller."""
    var words = XlSplitWords(List[Int](), List[Int](), List[Int](), List[Int]())
    for s in range(sides.splits()):  # driver-loop: over the cv splits (their addresses)
        var tr = len(sides.train[s])
        var te = len(sides.test[s])
        words.train.append(Int(sides.train[s].unsafe_ptr()) if tr > 0 else 0)
        words.train_sizes.append(tr)
        words.test.append(Int(sides.test[s].unsafe_ptr()) if te > 0 else 0)
        words.test_sizes.append(te)
    return words^


def _cv_fold_words(spec: MselSplitSpec, sides: MselSides, n: Int, estimator: String, ids_dst: Int,
    mut roles: List[Float32]) raises:
    """`_cv_fold_ids_f32(splits, n, name)` (bindings/x_linear_cv_unpack.mojo
    `_xl_cv_fold_ids_f32`, the same two RUNs on the same base helper table):
    a partition's fold of every row as float32 at `ids_dst` (roles empty);
    otherwise the marks' stride, `cv_role`'s negative word, there and each
    split's train (1) / test (2) row marks in `roles` (splits x n float32)."""
    var words = _split_words_of(sides)
    _cv_fold_words_at(spec.rows_helpers, words, n, estimator, ids_dst, roles)
    _ = len(sides.train)  # the RUNs read every side through its address


def _cv_fold_words_at(helpers: EntryRef, words: XlSplitWords, n: Int, estimator: String, ids_dst: Int,
    mut roles: List[Float32]) raises:
    """The body of `_cv_fold_words` over split words and a helper table (a
    spec's, or THE CALLER'S SPLITS and its table, MEMBER_SPLITS_GIVEN). The
    caller keeps the sides alive."""
    var k = len(words.train)
    var ids = List[Int32](length=max(n, 1), fill=Int32(-1))
    var partition = xl_cv_fold_ids_run(helpers, words, n, Int(ids.unsafe_ptr()))
    if partition:
        _codes_f32(Int(ids.unsafe_ptr()), ids_dst, n)
        _ = len(ids)
        return
    roles = List[Float32](length=max(k * n, 1), fill=0.0)
    xl_cv_roles_run(helpers, words, n, Int(roles.unsafe_ptr()), estimator)
    roles.resize(k * n, 0.0)
    _fill_f32(ids_dst, n, Float32(-(cv_role_stride(n) + 1)))


def _roles_put(mut parts: List[Float32], n: Int, after: Int, roles_at: Int, splits: Int, first: Int = 0):
    """The splits' marks (`splits` x n float32 at `roles_at`) into the fit's words behind the targets, the fold words and
    `after` - 1 more n-word blocks, where `cv_role` reads them (x_linear/cv_roles.mojo): one block copy a split. `parts`
    holds the fit's words from word `first` on (a block laid out on the device: its host tail alone)."""
    var stride = cv_role_stride(n)
    for k in range(splits):  # driver-loop: over the cv splits
        unsafe_memcpy(dest=parts.unsafe_ptr().unsafe_offset(n + (after + k) * stride - first),
                      src=_F32P(unsafe_from_address=roles_at).unsafe_offset(k * n), count=n)


def _given_at(call: _CallP) -> Int:
    """THE GIVEN y's address (core/member_abi.mojo `MemberCall.y_given`,
    lane mf-tail5): a dense host column as long as the fit's y, else 0 (the
    float32 targets are the given y)."""
    var g = call[].y_given
    if g.given() and g.home == MEMBER_HOME_HOST and g.rows == call[].y.rows and g.cols == 1 and g.stride == 1 and g.offset == 0:
        return g.data
    return 0


@always_inline
def _spec_of(word: Float64, call: _CallP) raises -> MselSplitSpec:
    """The splitter spec of cv word `word` (minus its store handle), with THIS member's base helper table as its
    `rows_helpers` when the route carries one (`route.fourth`, the table the given-splits paths use). w49-native (job
    0104 parity_a members rows 6, 7: "native entry table: entry is unavailable: not resolved for this owner"): no
    product code ever set `rows_helpers` (only the mf_* checks, whose hand plans carry no fourth entry), so a CV leaf
    whose cv is a splitter spec (a nested RidgeCV / LassoCV / ElasticNetCV / LogisticRegressionCV with listed folds,
    core/meta_admit.mojo `meta_nested_cv`) called through the unresolved default. Once per fit."""
    var spec = msel_spec_copy(Int(-word))
    spec.rows_helpers = call[].route.fourth
    return spec^


def _cv_sides(call: _CallP, word: Float64, n: Int, classes: Int, given: Int,
              given_dtype: Int, mut spec: MselSplitSpec) raises -> MselSides:
    """THE SPLITTER CV of an x_linear CV member (lane mf-split5): its spec
    (word: minus its handle) and the splits of this fit's rows, by the
    splitter door's plans (`msel_spec_sides`, over the fit's y: a
    classifier's int32 class codes over `classes`, 0 for a regressor, whose
    float32 targets a stratified splitter stratifies on, as the door's split
    does: `msel_spec_sides_targets`, lane mf-del5; `given`: THE GIVEN y, lane
    mf-tail5, 0: none; a y in a slot: `_split_labels`). No split: the door's
    `_xl_cv_splits` words."""
    spec = _spec_of(word, call)
    var home = List[Float32]()
    var labels = _split_labels(call, spec, home)
    var sides: MselSides
    if classes == 0:
        sides = msel_spec_sides_targets(spec, n, labels, given, given_dtype, MselGroupCodes())
    else:
        sides = msel_spec_sides(spec, n, labels, classes if labels != 0 else 0, MselGroupCodes())
    _ = len(home)  # the plan read it through its address
    if sides.splits() == 0:
        raise Error("mojolearn: cv produced no (train, test) split")
    return sides^


def _codes_f32(src: Int, dst: Int, n: Int):
    """The n int32 class codes at `src` as float32 words at `dst` (the
    codes' `labels_cast`), rows split across the host's workers."""
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)
    var source = _I32P(unsafe_from_address=src)
    var target = _F32P(unsafe_from_address=dst)

    def task(worker: Int) {imm chunk, imm source, imm target, imm n}:
        var begin = worker * chunk
        var end = min(begin + chunk, n)
        for i in range(begin, end):
            target[unsafe_offset=i] = source[unsafe_offset=i].cast[DType.float32]()

    host_parallelize(task, tasks)


def _fill_f32(dst: Int, count: Int, value: Float32):
    """`count` float32 words of `value` at `dst`, split across the host's
    workers (`labels_full_f32`)."""
    var tasks = host_predict_task_count_work(count, count)
    var chunk = host_predict_chunk(count, tasks)
    var target = _F32P(unsafe_from_address=dst)

    def task(worker: Int) {imm chunk, imm target, imm count, imm value}:
        var begin = worker * chunk
        var end = min(begin + chunk, count)
        for i in range(begin, end):
            target[unsafe_offset=i] = value

    host_parallelize(task, tasks)


def _nearest(p: List[Float64], first: Int, count: Int, value: Float64) -> Int:
    """The first of the `count` grid words from `first` nearest `value`
    (the packs' user-value pick)."""
    var pick = 0
    var gap = abs(p[first] - value)
    for i in range(1, count):  # driver-loop: over the grid (model structure)
        var g = abs(p[first + i] - value)
        if g < gap:
            gap = g
            pick = i
    return pick


def _gram_shape(given: MemberMatrix, d: Int) raises:
    """Refuses a given Gram matrix that is not d x d."""
    if given.rows != d or given.cols != d:
        raise Error("ValueError: precompute must be of shape (n_features, n_features) = (" + String(d) + ", "
            + String(d) + "), got (" + String(given.rows) + ", " + String(given.cols) + ")")


def _cv_given_gram(slot: _SlotP, call: _CallP, result: List[Float32], at: Int, folds: Int, d: Int,
                   finite: Bool) raises:
    """(lane w742) scikit-learn 1.9.1's reading of LassoCV / ElasticNetCV's precompute given as a d x d matrix, from
    the two words the fit recorded at `at` for each fold's training rows, then for all rows (x_linear/cd.mojo
    `ecv_gram_record`). `_path_residuals` and the final ElasticNet.fit hand the matrix to `_pre_fit` on their own rows:
    where fit_intercept centered the columns it warns and recomputes (one notice a fit, as Python shows a repeated
    warning once), else it compares one element with those rows' own and refuses a difference, the first fold's first.
    A fold whose element passes was fitted on the matrix itself, as there (x_linear/cd.mojo `ecv_gram_given`, lane
    w850). `finite`: the matrix is d x d with no NaN and no infinity (`_enetcv_fit` scanned it before the fit). Once
    per fit given a matrix, one step per fold.
    WHAT IS REFUSED (audit w742a), and only where some set of rows was not centered, as scikit-learn refuses there: a
    matrix that is not d x d (its element or its descent fails), a value that is not finite (enet_path's check_array)
    and the element that differs. Where every set of rows was centered nothing of the matrix is read, its shape
    neither: the notice alone, as scikit-learn's."""
    ref given = call[].eval_x
    var words = _F32P(unsafe_from_address=given.data)
    var element = Float32(0)
    var recomputed = False
    var element_read = False
    for f in range(folds + 1):  # driver-loop: over the folds and the final fit (model structure)
        if result[at + 2 * f] == Float32(0):
            recomputed = True
            continue
        if not element_read:
            _gram_shape(given, d)
            if not finite:
                raise Error("ValueError: precompute contains NaN or infinity.")
            element = words[unsafe_offset=cd_gram_element_row(d) * d + cd_gram_element_col(d)]
            element_read = True
        var refusal = cd_gram_element_refusal(d, result[at + 2 * f + 1], element)
        if refusal.byte_length() > 0:
            raise Error(refusal)
    if recomputed:
        member_notice_add(slot[].notices, MEMBER_NOTICE_GRAM_RECOMPUTED)


def _enetcv_fit(slot: _SlotP, call: _CallP, p: List[Float64], intercept: Int, n: Int, d: Int,
                mut held: List[MemberLeft]) raises:
    """LassoCV / ElasticNetCV.fit (`_enetcv_fit`): the request words of
    bindings/x_linear_cv_unpack.mojo `_xl_enetcv_unpack` over the target
    words [y | fold ids | weights (| per-split roles)], one `xl_fit_run`
    call, then the result words [coef | intercept | alpha_ | l1_ratio |
    n_iter | alphas_ | mse_path_]. Word 6: cv=None or an integer cv's fold
    count (KFold's contiguous folds, made here), or minus the handle of the
    cv's splitter spec (lane mf-split5: one of our splitters or an index
    list; its splits over this fit's rows, a partition's fold ids or, when
    the splits are not a partition, the per-split roles riding the weighted
    arm, exactly as the door's `_xl_cv_fold_ids_f32`)."""
    var estimator = _name(slot)
    var folds = Int(p[6])
    var grid = Int(p[7])
    var explicit = p[8] != 0.0
    var ratios = Int(p[9])
    # parity-main G19: the l1_ratios (a list the schema now packs too) and the alpha count, in origin/main's door
    # words (bindings/x_linear_cv_unpack.mojo:455-459 each l1_ratio in (0, 1]; :493-494 at least one alpha), once per
    # fit over the user's few ratios (a scalar l1_ratio was checked by the schema already; this compare is per fit)
    if ratios < 1:
        raise Error("mojolearn " + estimator + ": l1_ratio must be in (0, 1]")
    for i in range(ratios):  # driver-loop: over the l1_ratio grid (model structure)
        var r = p[10 + i]
        if not (r > 0.0 and r <= 1.0):
            raise Error("mojolearn " + estimator + ": l1_ratio must be in (0, 1]")
    if grid < 1:
        raise Error("mojolearn " + estimator + ": at least one alpha is required")
    # lane w742: precompute given as the Gram matrix itself, the state's own float32 copy lent at every fit
    # (core/member_host_door.mojo `_aux_lend`; a nested fit: core/member_abi.mojo `member_fit_lent`)
    var lent = (call[].flags & MEMBER_SEEDS_LENT) != 0
    var gram_finite = False
    if lent:
        _dense(call[].eval_x, "precompute", estimator)
        if intercept == 0:
            _gram_shape(call[].eval_x, d)  # every fold reads it: refused before the fit
        ref matrix = call[].eval_x
        gram_finite = (matrix.rows == d and matrix.cols == d
                       and host_all_finite_f32(_F32P(unsafe_from_address=matrix.data), d * d))
    var given = call[].weights.rows > 0
    if given:
        member_weight_rows(call[].weights, n, estimator)
    var ids = List[Float32](length=max(n, 1), fill=0.0)
    var roles = List[Float32]()
    var spec = MselSplitSpec()
    var ids_at = Int(ids.unsafe_ptr())
    if (call[].flags & MEMBER_SPLITS_GIVEN) != 0:
        # lane doors-meta P4: THE CORE'S SPLITS (a cv splitter or explicit folds; core/member_host_door.mojo hands
        # this fit's splits as four-word rows): the fold words over them and the route's helper table, as the
        # splitter spec's path below makes them (`_cv_fold_words`; the deleted door's `_xl_cv_splits` and
        # `_xl_cv_fold_ids_f32`, e8b04101e1^ bindings/x_linear_cv_unpack.mojo:93). Word 6 is not read
        var given_rows = _given_words(call)
        folds = len(given_rows.train)
        if folds == 0:
            raise Error("mojolearn: cv produced no (train, test) split")
        _cv_fold_words_at(call[].route.fourth, given_rows, n, estimator, Int(ids.unsafe_ptr()), roles)
    elif p[6] < 0.0:
        var sides = _cv_sides(call, p[6], n, 0, _given_at(call), call[].y_given.dtype, spec)
        folds = sides.splits()
        _cv_fold_words(spec, sides, n, estimator, Int(ids.unsafe_ptr()), roles)
    else:
        if folds < 2:
            raise Error("mojolearn: cv must be None or an int in [2, n_samples]")
        if folds > n:
            raise Error("Cannot have number of splits n_splits=" + String(folds) + " greater than the "
                + "number of samples: n_samples=" + String(n) + ".")
        xl_kfold_ids_f32_run(Int(ids.unsafe_ptr()), n, folds)  # the door's body (x_linear/cv_fold_ids_run.mojo)
    var roles_at = Int(roles.unsafe_ptr())  # (read only where there are roles)
    var role_count = len(roles)
    var listed_roles = role_count > 0
    var weighted = 1 if (given or listed_roles) else 0
    var gram_at = (2 + weighted) * n + cv_role_words(n, role_count // max(n, 1), ECV_ROLES_AFTER)
    var y_size = gram_at + (d * d if lent else 0)  # lane w850: a given Gram matrix after the rows' words
    # (lane w1090f) a fit handed y or its weights in a slot: the same words laid out there; `parts` is then the block's
    # host tail alone, from word `first` on (the weights' ones, the splits' marks, the given matrix)
    var there = _there(call)
    var first = 0
    if there:
        first = (3 if given else 2) * n
    var parts = List[Float32](length=max(y_size - first, 1), fill=0.0)
    if gram_finite:  # (else its words stay zeros, and `_cv_given_gram` refuses it where scikit-learn does)
        unsafe_memcpy(dest=parts.unsafe_ptr().unsafe_offset(gram_at - first), src=_F32P(unsafe_from_address=call[].eval_x.data), count=d * d)
    var y_at = Int(parts.unsafe_ptr())
    if there:
        if weighted == 1 and not given:
            _fill_f32(y_at, n, 1.0)  # per-split roles ride the weighted arm
    else:
        unsafe_memcpy(dest=parts.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].y.data), count=n)
        unsafe_memcpy(dest=parts.unsafe_ptr().unsafe_offset(n), src=_F32P(unsafe_from_address=ids_at), count=n)
    if weighted == 1 and not there:
        if given:
            unsafe_memcpy(dest=parts.unsafe_ptr().unsafe_offset(2 * n), src=_F32P(unsafe_from_address=call[].weights.data), count=n)
        else:
            _fill_f32(Int(parts.unsafe_ptr()) + 4 * 2 * n, n, 1.0)  # per-split roles ride the weighted arm
    if listed_roles:
        _roles_put(parts, n, ECV_ROLES_AFTER, roles_at, role_count // n, first)
    if there:
        var laid = MemberBlockParts()
        laid.words_at(call[].y.data, n)
        laid.host(ids_at, n)
        if given:
            laid.words_at(call[].weights.data, n)
        if y_size > first:
            laid.host(y_at, y_size - first)
        y_at = fw_block(call[].route, laid, held)
    _ = len(ids)
    _ = len(roles)
    # ECV_IP_WORDS words (x_linear/cd.mojo: the one count enetcv_fit reads, which the host entry and the device grid
    # refuse otherwise; lane w612a): the cross-validated fit's eight, then ip[ECV_IP_PATH] 0 (the folds, no path) and
    # ip[ECV_IP_COEF_INIT] 0, left at the fill
    var ip = List[Int](length=ECV_IP_WORDS, fill=0)
    ip[0] = Int(p[2])
    ip[1] = intercept
    ip[2] = grid
    ip[3] = folds
    ip[4] = ratios
    ip[5] = 1 if explicit else 0
    ip[6] = 1 if p[5] != 0.0 else 0
    ip[7] = weighted
    var listed = ratios + (grid if explicit else 0)
    # lane w689 (scikit-learn's selection='random' and random_state): the member's last two words, after the
    # l1_ratios and the alphas (x_linear/xlinear_schema.mojo's finish), read once per fit
    ip[ECV_IP_RANDOM] = 1 if p[10 + listed] != 0.0 else 0
    ip[ECV_IP_SEED] = Int(cd_seed_word(Int(p[11 + listed])))  # the low 32 bits as a signed word (an Int32 request)
    var fp: List[Float64] = [p[3], p[4]]
    for i in range(listed):  # driver-loop: over the l1_ratio and alpha grids
        fp.append(p[10 + i])
    var paths = ratios * grid
    # + 1: the refit's duality gap after mse_path_ (x_linear/door_run.mojo `xl_enetcv_sizes`; lane w520-s1a)
    var gap_at = d + 4 + paths + paths * folds
    var n_out = gap_at + 1
    if lent:
        ip[ECV_IP_GRAM] = gram_at
        n_out += 2 * (folds + 1)  # what decides about the given matrix, read by `_cv_given_gram` below
    var result = List[Float32](length=n_out, fill=0.0)
    var request = XlFitRequest(call[].route.entry.call, ALGO_ENETCV, call[].x.data, n * d, n, d,
        y_at, y_size, ip^, fp^, n_out, d * d + 4 * d + 3 + grid * (d + 2), 1,
        Int(result.unsafe_ptr()))
    xl_fit_run(request)
    _ = parts^
    if lent:
        _cv_given_gram(slot, call, result, gap_at + 1, folds, d, gram_finite)
    _keep_block(slot, result, d)
    # l1_ratio_: the user's own grid entry nearest the returned float32 word
    var pick = _nearest(p, 10, ratios, Float64(result[d + 2]))
    slot[].scalars = [Float64(result[d]), Float64(result[d + 1]), p[10 + pick], Float64(Int(result[d + 3]))]
    slot[].record = List[Float32](length=paths, fill=0.0)
    unsafe_memcpy(dest=slot[].record.unsafe_ptr(), src=result.unsafe_ptr().unsafe_offset(d).unsafe_offset(4), count=paths)
    slot[].path = List[Float32](length=paths * folds, fill=0.0)
    unsafe_memcpy(dest=slot[].path.unsafe_ptr(), src=result.unsafe_ptr().unsafe_offset(d).unsafe_offset(4).unsafe_offset(paths), count=paths * folds)
    # dual_gap_ (scikit-learn: the refit's gap / n_samples; lane w520-s1a): the kernel's Gram-form gap over the rows,
    # once per fit
    slot[].gap = [Float64(result[gap_at]) / Float64(max(n, 1))]
    slot[].cv_folds = folds
    slot[].trained = True
    slot[].fitted = True


def _isotonic_fit(slot: _SlotP, call: _CallP, p: List[Float64], n: Int, y: Int, y_size: Int, has_sw: Int) raises:
    """IsotonicRegression.fit: the request words of
    bindings/x_linear_isotonic_unpack.mojo `xl_isotonic_fit_unpack`, the
    direction and the one fit (`xl_isotonic_fit_run`), then the result
    words [k | X_min_ | X_max_ | X_thresholds_ (n slots) | y_thresholds_]."""
    if call[].x.cols != 1:
        raise Error("ValueError: Isotonic regression input X should be a 1d array or 2d array with 1 feature")
    var increasing = Int(p[1])
    var ip: List[Int] = [1 if increasing == 1 else 0, Int(p[2]), Int(p[4]), has_sw]
    var fp: List[Float64] = [p[3], p[5]]
    var result = List[Float32](length=3 + 2 * n, fill=0.0)
    var request = XlFitRequest(call[].route.entry.call, ALGO_ISOTONIC, call[].x.data, n, n, 1, y, y_size, ip^,
        fp^, 3 + 2 * n, 6 * n, 3 * n, Int(result.unsafe_ptr()))
    var found = xl_isotonic_fit_run(request, increasing == 2, call[].y.data)
    var rising = found[0]
    if found[1]:
        member_notice_add(slot[].notices, MEMBER_NOTICE_SPEARMAN_SPANS_ZERO)
    var k = Int(result[0])
    slot[].scalars = [1.0 if rising else 0.0, Float64(result[1]), Float64(result[2])]
    # the joined knots [X_thresholds_ | y_thresholds_] the predict reads
    slot[].record = List[Float32](length=2 * k, fill=0.0)
    unsafe_memcpy(dest=slot[].record.unsafe_ptr(), src=result.unsafe_ptr().unsafe_offset(3), count=k)
    unsafe_memcpy(dest=slot[].record.unsafe_ptr().unsafe_offset(k), src=result.unsafe_ptr().unsafe_offset(3).unsafe_offset(n), count=k)
    slot[].features = 1
    slot[].trained = True
    slot[].fitted = True


def _isotonic_into(slot: _SlotP, call: _CallP, dst: Int) raises:
    """IsotonicRegression.predict / transform over the held knots
    (`_xl_isotonic_transform_build`): one ALGO_ISOTONIC_PREDICT call; with
    out_of_bounds='raise' the flag word after the predictions refuses (of
    predictions left in a hand-off slot, a negative `dst`, the entry refuses)."""
    var n = call[].x.rows
    var k = len(slot[].record) // 2
    var oob = Int(slot[].params[6])
    var raise_oob = oob == 2 and dst >= 0
    # 'raise': the predictions and the flag word (zero) in one buffer, as
    # the estimator's own door; otherwise straight into dst
    var spill = List[Float32](length=n + 1 if raise_oob else 0, fill=0.0)
    var target = Int(spill.unsafe_ptr()) if raise_oob else dst
    var ip: List[Int] = [k, oob]
    var fp: List[Float64] = [slot[].scalars[1], slot[].scalars[2]]
    var request = XlFitRequest(call[].route.entry.call, ALGO_ISOTONIC_PREDICT, call[].x.data, n, n, 1,
        Int(slot[].record.unsafe_ptr()), 2 * k, ip^, fp^, n + 1 if raise_oob else n, 1, 1, target)
    xl_fit_run(request)
    if raise_oob:
        if spill[n] != 0.0:
            raise Error(ISO_OOB_REFUSAL)
        unsafe_memcpy(dest=_F32P(unsafe_from_address=dst), src=spill.unsafe_ptr(), count=n)
    _ = spill^


def _lars_given_there(call: _CallP, mut ip: List[Int], y: Int, n: Int, d: Int, gram: Int, xty: Int,
                      mut held: List[MemberLeft]) raises -> Int:
    """x_linear/lars.mojo `lars_given_targets` of targets in the slot the negative word `y` names (lane w1090f): the word of
    [y | Gram | X'y], laid out on the device from it and the caller's host matrix and vector."""
    lars_given_flags(ip, gram != 0, xty != 0)
    var laid = MemberBlockParts()
    laid.words_at(y, n)
    if gram != 0:
        laid.host(gram, d * d)
    if xty != 0:
        laid.host(xty, d)
    return fw_block(call[].route, laid, held)


def _plain_fit(slot: _SlotP, call: _CallP, kind: Int, p: List[Float64], intercept: Int, n: Int, d: Int, y: Int,
    y_size: Int, has_sw: Int, mut held: List[MemberLeft]) raises:
    """Kinds 4..: one `xl_fit_run` call with the request words of the kind's
    `xl_fit_<kind>_unpack` (bindings/x_linear_regressors_unpack.mojo), then
    the kind's result words into the state."""
    var algo = ALGO_BAYES
    var ip = List[Int]()
    var fp = List[Float64]()
    var n_out = 0
    var n_fw = 0
    var n_iw = 1
    var targets = List[Float32]()  # Lars' targets with a given Gram matrix or X'y; empty: the caller's own
    var y_from = y
    var y_words = y_size
    if kind == XL_MEMBER_BAYES:
        ip = [Int(p[2]), intercept, has_sw]
        # fp[7]: compute_score (x_linear/bayes_words.mojo BAYES_FP_WORDS, lane w520-s1a); its scores (max_iter + 1)
        # after the posterior words, only when asked
        fp = [p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10]]
        n_out = bayes_out_words(d) + ((Int(p[2]) + 1) if p[10] != 0.0 else 0)
        n_fw = 3 * d * d + 5 * d + n
    elif kind == XL_MEMBER_ARD:
        if n < 2:
            raise Error("mojolearn ARDRegression: at least 2 samples are required")
        algo = ALGO_ARD
        ip = [Int(p[2]), intercept]
        # fp[6]: compute_score (ARD_FP_WORDS, lane w520-s1a); its scores (max_iter) after the posterior words
        fp = [p[3], p[4], p[5], p[6], p[7], p[8], p[9]]
        n_out = ard_out_words(d) + (Int(p[2]) if p[9] != 0.0 else 0)
        n_fw = 3 * d * d + 4 * d + n
        n_iw = 2 * d
    elif kind == XL_MEMBER_QUANTILE and Int(p[6]) != QLP_ADMM:
        # lane w747a: a solver word that names a method of scipy's linprog runs scikit-learn's linear program by
        # that method (x_linear/quantile_lp.mojo), on the fit's column. Once per fit: the size test, the method's
        # limit and tolerances (words 7 to 10, the solver_options hook's: 0 is the method's default, linprog's own:
        # 5000 pivots or 50 a column and row where that is more and 1e-9 for the simplex methods; 1000 iterations,
        # 1e-7, 1e-7 and 1e-8 for the interior-point method)
        var solver = Int(p[6])
        algo = ALGO_QUANTILE_LP
        if not qlp_fits(solver, n, d, intercept != 0):
            raise Error("ValueError: mojolearn QuantileRegressor: solver='" + _quantile_solver_name(solver)
                        + "' solves the fit as a dense linear program, which for " + String(n) + " samples and "
                        + String(d) + " features holds " + String(qlp_words(solver, n, d, intercept != 0))
                        + " float64 values, more than one fit may hold (" + String(QLP_MAX_WORDS)
                        + "); pass solver='admm', the iterative solver, whose memory grows with the samples, not "
                        + "their square")
        var interior = solver == QLP_IPM
        var columns = 2 * (d + intercept) + 2 * n
        var limit = 1000 if interior else min(max(5000, 50 * (columns + n)), 16777216)
        if p[7] > 0.0:
            limit = Int(p[7]) - 1
        var primal = Float64(1e-7) if interior else Float64(1e-9)
        var dual = primal
        var gap = Float64(1e-8)
        if p[8] > 0.0:
            primal = p[8]
        if p[9] > 0.0:
            dual = p[9]
        if p[10] > 0.0:
            gap = p[10]
        ip = [limit, intercept, has_sw, solver]
        fp = [p[3], p[4], primal, dual, gap]
        n_out = d + QLP_OUT_EXTRA
        n_fw = 1
    elif kind == XL_MEMBER_QUANTILE:
        # `xl_fit_quantile_unpack`: fp [quantile, alpha, tol / 100, tol, 1 (unread)]
        algo = ALGO_QUANTILE
        var m = d + 1
        ip = [Int(p[2]), intercept, has_sw]
        fp = [p[3], p[4], p[5] / 100.0, p[5], 1.0]
        n_out = d + 3
        n_fw = m * m + 3 * m + 4 * n + 3 * d
    elif _lars(kind):
        # `xl_fit_lars_unpack`: [n_nonzero_coefs, fit_intercept, lasso 0, positive], [alpha_min 0]
        algo = ALGO_LARS
        # the path's capacity (x_linear/lars.mojo ip[4], lane w520-s1a: scikit-learn's alphas_ and coef_path_, which
        # it always keeps): one step per iteration plus the start, at most max_iter + 1; Lars adds a feature each
        # step, so at most min(max_iter, d) + 1. The kernel writes d words per step beside its O(d^2) step.
        var cap = max(min(Int(p[2]), d), 0) + 1
        ip = [Int(p[2]), intercept, 0, Int(p[3]), cap]
        fp = [0.0]
        if kind == XL_MEMBER_LASSO_LARS:
            # [max_iter, fit_intercept, lasso 1, positive, capacity], [alpha]
            cap = max(Int(p[2]), 0) + 1
            ip = [Int(p[2]), intercept, 1, Int(p[3]), cap]
            fp = [p[4]]
        if not _lars_path_asked(call):
            cap = 0  # fit_path=False: no step is recorded, only the final alpha and coefficients
            ip[4] = 0
        n_out = lars_path_words(d, cap, False)
        n_fw = 2 * d * d + 8 * d
        n_iw = 2 * d
        if p[5] > 0.0:
            # jitter (lane w706): the fit adds the noise to its own targets, a launch on a device and the host's
            # workers on the CPU (x_linear/lars.mojo `lars_jitter_row`; fp[1] the bound, ip[7] the seed). Three words
            # more per fit, only when asked
            ip.append(0)
            ip.append(0)
            ip.append(Int(p[6]))
            fp.append(p[5])
        lars_ask_floor(ip, fp, fit_option(call, _FIT_OPTION_LARS_EPS))
        # lane w850: precompute given as the Gram matrix, and fit's Xy, in the place of the centered rows' own, as
        # scikit-learn's Lars._fit hands both to lars_path
        var estimator = _name(slot)
        var gram = _lars_gram(call, d, estimator)
        var xy_held = List[Float32]()
        var xy = fit_array(call, 0, estimator, "Xy", xy_held)
        if xy[0] != 0 and xy[1] != d:
            raise Error("ValueError: " + estimator + ".fit's Xy has " + String(xy[1]) + " values for " + String(d)
                + " features")
        if gram != 0 or xy[0] != 0:
            y_words = n + (d * d if gram != 0 else 0) + (d if xy[0] != 0 else 0)
            if y < 0:
                y_from = _lars_given_there(call, ip, y, n, d, gram, xy[0], held)
            else:
                targets = lars_given_targets(ip, y, n, d, gram, xy[0])
                y_from = Int(targets.unsafe_ptr())
        _ = len(xy_held)
    var result = List[Float32](length=n_out, fill=0.0)
    var request = XlFitRequest(call[].route.entry.call, algo, call[].x.data, n * d, n, d, y_from, y_words, ip^, fp^,
        n_out, n_fw, n_iw, Int(result.unsafe_ptr()))
    xl_fit_run(request)
    _ = len(targets)
    _keep_block(slot, result, d)
    if kind == XL_MEMBER_BAYES:
        # [coef | intercept | alpha_ | lambda_ | n_iter]
        slot[].scalars = [Float64(result[d]), Float64(result[d + 1]), Float64(result[d + 2]),
            Float64(Int(result[d + 3]))]
        # the posterior (x_linear/bayes_words.mojo): the factor V | ev (one
        # O(d^2) copy; sigma_ is never formed here), X_offset_
        slot[].factor = List[Float32](length=d * d + d, fill=0.0)
        slot[].bayes_sigma = List[Float32]()  # lane lack-b2: re-formed from this factor on its next read
        if d > 0:
            unsafe_memcpy(dest=slot[].factor.unsafe_ptr(), src=result.unsafe_ptr().unsafe_offset(bayes_v_at(d)), count=d * d + d)
        _keep_posterior(slot, result, 0, 0, bayes_offset_at(d), d)
        slot[].dk = d
        if p[10] != 0.0:
            # scores_ (compute_score; lane w520-s1a): n_iter_ + 1 words after the posterior, into `path`
            _keep_scores(slot, result, bayes_score_at(d), Int(result[d + 3]) + 1, n_out)
    elif kind == XL_MEMBER_ARD:
        # [coef | intercept | alpha_ | lambda_ (d) | n_iter | dk | X_offset_ | sigma_ dk x dk]
        slot[].scalars = [Float64(result[d]), Float64(result[d + 1]), Float64(Int(result[2 * d + 2]))]
        slot[].record = List[Float32](length=d, fill=0.0)
        unsafe_memcpy(dest=slot[].record.unsafe_ptr(), src=result.unsafe_ptr().unsafe_offset(d).unsafe_offset(2), count=d)
        _keep_posterior(slot, result, ard_sigma_at(d), Int(result[ard_dk_at(d)]), ard_offset_at(d), d)
        if p[9] != 0.0:
            # scores_ (compute_score; lane w520-s1a): n_iter_ words after the posterior, into `path`
            _keep_scores(slot, result, ard_score_at(d), Int(result[2 * d + 2]), n_out)
    elif kind == XL_MEMBER_QUANTILE:
        # [coef | intercept | n_iter | converged], then from the linear program the solver that ran (lane w747b:
        # optimize/words.mojo LP_SOLVER_*, written by the method's own body; 0 is ADMM): solver_'s code
        slot[].scalars = [Float64(result[d]), Float64(Int(result[d + 1])),
                          Float64(Int(result[d + 3])) if algo == ALGO_QUANTILE_LP else Float64(0)]
    else:
        _lars_keep(slot, result, d, (n_out - (2 * d + 4) - 1) // (d + 1))
    slot[].trained = True
    slot[].fitted = True


def _lars_gram(call: _CallP, d: Int, estimator: String) raises -> Int:
    """The address of the d x d float32 Gram matrix a LARS estimator was given as precompute (the state's own copy, lent
    at every fit: core/member_host_door.mojo `_aux_lend`), 0 where none was. scikit-learn's words for its shape; a value
    that is not finite is refused. Once per fit."""
    if (call[].flags & MEMBER_SEEDS_LENT) == 0:
        return 0
    ref given = call[].eval_x
    _dense(given, "precompute", estimator)
    if given.rows != d or given.cols != d:
        raise Error("ValueError: The shapes of the inputs Gram and Xy do not match.")
    if not host_all_finite_f32(_F32P(unsafe_from_address=given.data), d * d):
        raise Error("ValueError: precompute contains NaN or infinity.")
    return given.data


def _lars_keep(slot: _SlotP, result: List[Float32], d: Int, cap: Int):
    """A LARS fit's result words into the state (Lars, LassoLars and the refit of LarsCV / LassoLarsCV; moved out of
    `_plain_fit` unchanged by lane w550-a3 so the cross-validated forms keep their refit by the same statements):
    [coef | intercept | n_iter | alpha_ | k | k active indices], then the path of capacity `cap` (its step count, cap
    alphas, cap x d coefficients). The coefficient block is the caller's (`_keep_block`)."""
    slot[].scalars = [Float64(result[d]), Float64(Int(result[d + 1])), Float64(result[d + 2])]
    var k = max(Int(result[d + 3]), 0)
    slot[].active = List[Int32](length=k, fill=0)
    for i in range(k):  # driver-loop: over the active features (model structure)
        slot[].active[i] = Int32(Int(result[d + 4 + i]))
    if cap <= 0:
        # fit_path=False: scikit-learn's alphas_ is then the final alpha alone, and there is no coef_path_
        slot[].record = [result[d + 2]]
        slot[].path = List[Float32]()
        return
    # alphas_ (steps) and coef_path_ (features x steps, scikit-learn's orientation) from the path words after the
    # active list (x_linear/lars.mojo `_lars_record`; lane w520-s1a): one O(steps x d) copy per fit
    var base = 2 * d + 4
    var steps = min(max(Int(result[base]), 0), cap)
    slot[].record = List[Float32](length=steps, fill=0.0)
    slot[].path = List[Float32](length=steps * d, fill=0.0)
    for s in range(steps):  # driver-loop: over the path's steps (model structure)
        slot[].record[s] = result[base + 1 + s]
        for j in range(d):  # small-loop(the features of one step, transposed into features x steps)
            slot[].path[j * steps + s] = result[base + 1 + cap + s * d + j]


# ------------------------------------------------------------- LarsCV, LassoLarsCV, LassoLarsIC (lane w550-a3)
# scikit-learn 1.9.1 sklearn/linear_model/_least_angle.py LarsCV.fit (:1701), `_lars_path_residues` (:1402) and
# LassoLarsIC.fit (:2228): each a composition of bodies the family already runs, on the estimator's column:
#   the LARS fit (x_linear/lars.mojo `lars_fit`, ALGO_LARS; LARS_RECORD_B records each step's intercept), the residue
#   sums of a block of path steps (XL_OP_RESIDUE, x_linear/path_sums.mojo: the decision, the residue and the sums of
#   r_t^2 and r_t r_(t+1) in the family's blocked order, as kernels on a GPU column and the same bodies on the host's
#   cores; only 2k sums come home), the ridge solve (ALGO_RIDGE at alpha 0: the least squares LassoLarsIC's noise
#   variance reads). On a GPU column each split's rows are taken ON THE DEVICE from fold slots (`_CvRows`); the host
#   works over model structure only (the splits, the path's steps, the merged alpha grid), every float64 product of
#   the choice pinned (checks/numerics.mojo `identical_mul64`: x86-64 and Arm give one word). AUDIT (lane w550-a3a):
#   the first form gathered every split's rows on the host and summed each path's downloaded n x steps predictions
#   there, a host loop over rows inside a GPU fit (AGENTS.md "The GPU path").
# Named difference: scikit-learn interpolates each test row's residue along the path, then squares and averages them;
# the same quantity is formed from the residue sums of the two path steps around each grid alpha (the square of the
# interpolated residue expanded: (1 - t)^2 S(u, u) + 2 t (1 - t) S(u, v) + t^2 S(v, v)), so no n x grid table is held.

#: the residue table's words one residue-sums call may hold (rows x steps; 64 MiB of float32). (audit w550-a3a) The
#: steps a call scores come from this budget, at least _RES_STEPS_MIN: a path whose table fits is ONE call (X and y
#: put on the column once per path); the first form took a fixed 16 steps a call, so a 500-step path re-sent X 32
#: times. Chunking moves no bit: each sum is its own fold over the rows.
comptime _RES_WORDS = 1 << 24
comptime _RES_STEPS_MIN = 16
#: scikit-learn's df threshold `np.finfo(coef.dtype).eps` for float32 coefficients
comptime _EPS32 = 1.1920928955078125e-07


@always_inline
def _path_cap(d: Int, max_iter: Int, lasso: Bool) -> Int:
    """A LARS path's capacity: one step per iteration plus the start; LAR adds a feature each step (at most d)."""
    return (max_iter if lasso else min(max_iter, d)) + 1


def _lars_path_request(call: _CallP, x: Int, n: Int, d: Int, y: Int, max_iter: Int, intercept: Int, lasso: Bool,
                       positive: Bool, alpha_min: Float64, record_b: Bool, mut held: List[MemberLeft],
                       keep_path: Bool = True, floor: Bool = True, gram: Int = 0) raises -> List[Float32]:
    """ONE LARS fit request on X words `x` (host words, or a fold word on a GPU route) of n rows and the n float32
    targets at `y`: ip [max_iter, fit_intercept, lasso, positive, capacity, flags, 0], fp [alpha_min]; the path
    recorded and, with `record_b`, each step's intercept (`keep_path` False: capacity 0, only the final coefficients,
    intercept and n_iter, LassoLarsIC's non-negative least squares, which takes no `floor` either: scikit-learn's is
    not a LARS path). `floor`: the estimator's eps, its FIT option word. `gram`: a given Gram matrix's words
    (`_lars_gram`). Returns the result words (x_linear/lars.mojo
    layout)."""
    var cap = _path_cap(d, max_iter, lasso) if keep_path else 0
    var ip: List[Int] = [max_iter, intercept, 1 if lasso else 0, 1 if positive else 0, cap,
                         LARS_RECORD_B if record_b else 0, 0]
    var fp: List[Float64] = [alpha_min]
    if floor:
        lars_ask_floor(ip, fp, fit_option(call, _FIT_OPTION_LARS_EPS))
    var n_out = lars_path_words(d, cap, record_b)
    var result = List[Float32](length=n_out, fill=0.0)
    var targets = List[Float32]()
    var y_from = y
    if gram != 0 and y < 0:
        y_from = _lars_given_there(call, ip, y, n, d, gram, 0, held)
    elif gram != 0:
        targets = lars_given_targets(ip, y, n, d, gram, 0)
        y_from = Int(targets.unsafe_ptr())
    var request = XlFitRequest(call[].route.entry.call, ALGO_LARS, x, n * d, n, d, y_from,
                               n + (d * d if gram != 0 else 0), ip^, fp^, n_out, 2 * d * d + 8 * d, 2 * d, Int(result.unsafe_ptr()))
    xl_fit_run(request)
    _ = len(targets)
    return result^


def _path_steps(result: List[Float32], d: Int, cap: Int, mut alphas: List[Float64], mut coefs: List[Float32],
                mut intercepts: List[Float32]):
    """A recorded path (LARS_RECORD_B) as its alphas (float64 of the float32 words), its coefficients (steps x d,
    step-major) and its intercepts. One O(steps x d) copy per path."""
    var base = 2 * d + 4
    var steps = min(max(Int(result[base]), 0), cap)
    alphas = List[Float64](length=steps, fill=0.0)
    coefs = List[Float32](length=max(steps * d, 1), fill=0.0)
    intercepts = List[Float32](length=max(steps, 1), fill=0.0)
    for s in range(steps):  # driver-loop: over the path's steps (model structure)
        alphas[s] = Float64(result[base + 1 + s])
        intercepts[s] = result[base + 1 + cap + cap * d + s]
        for j in range(d):  # small-loop(one step's coefficients)
            coefs[s * d + j] = result[base + 1 + cap + s * d + j]


def _residue_sums(call: _CallP, x: Int, rows: Int, d: Int, y: Int, coefs: List[Float32], intercepts: List[Float32],
                  steps: Int, mut s0: List[Float64], mut s1: List[Float64]) raises:
    """S0[s] = sum_i r_is^2 and S1[s] = sum_i r_is r_i(s+1) over the `rows` rows at X word `x` and targets `y` (host
    words, or fold X words on a GPU column), r_is = x_i . w_s + b_s - y_i: XL_OP_RESIDUE on this column over
    `per_call` steps a call (the _RES_WORDS table budget) plus the next step for S1 (x_linear/path_sums.mojo: the residue table and its blocked sums
    stay on the device; 2k float32 sums come home). Once per path (a split's test rows, or LassoLarsIC's rows); the
    host loops here run over the path's steps (model structure)."""
    s0 = List[Float64](length=max(steps, 1), fill=0.0)
    s1 = List[Float64](length=max(steps, 1), fill=0.0)
    if rows == 0 or steps == 0:
        return
    # the steps one call scores: the table budget over the rows (once per path), so a path that fits is one call
    var per_call = max(_RES_STEPS_MIN, _RES_WORDS // rows)
    var start = 0
    while start < steps:  # driver-loop: over the path's steps, per_call a residue-sums call (one call when it fits)
        var last = min(steps, start + per_call)
        var k = min(steps, last + 1) - start
        var block = List[Float32](length=k * (d + 1), fill=0.0)
        for t in range(k):  # small-loop(the call's steps: [coef | intercept] rows)
            for j in range(d):  # small-loop(one step's coefficients)
                block[t * (d + 1) + j] = coefs[(start + t) * d + j]
            block[t * (d + 1) + d] = intercepts[start + t]
        var sums = List[Float32](length=2 * k, fill=0.0)
        xl_residue_run(call[].route.entry.call, x, Int(block.unsafe_ptr()), y, rows, d, k, Int(sums.unsafe_ptr()))
        for t in range(last - start):  # small-loop(the call's steps: S0, and S1 where a next step was scored)
            s0[start + t] = Float64(sums[t])
            s1[start + t] = Float64(sums[k + t]) if t + 1 < k else 0.0
        _ = len(block)
        start = last


def _interp_mse(path_alphas: List[Float64], s0: List[Float64], s1: List[Float64], n_te: Int, grid: List[Float64],
                mut mse: List[Float64]):
    """One split's mean squared residue at every alpha of the merged grid (ascending), scikit-learn's
    `interpolate.interp1d(alphas, residues)(all_alphas)` squared and averaged: the path's alphas reversed (ascending),
    alpha 0 prepended with the smallest alpha's residues and the grid's top appended with the largest alpha's (their
    own extensions), the residue linear between the two path points around each grid alpha, expanded over the sums S0
    and S1 (`_residue_sums`). Every product pinned. O(steps + grid) per split, on model structure."""
    var steps = len(path_alphas)
    mse = List[Float64](length=len(grid), fill=0.0)
    if steps == 0 or n_te == 0:
        return
    # the ascending points: (alpha, the step whose residues it carries)
    var at = List[Float64]()
    var step = List[Int]()
    if path_alphas[steps - 1] != 0.0:
        at.append(0.0)
        step.append(steps - 1)
    for j in range(steps):  # driver-loop: over the path's steps, reversed (model structure)
        at.append(path_alphas[steps - 1 - j])
        step.append(steps - 1 - j)
    var top = grid[len(grid) - 1] if len(grid) > 0 else 0.0
    if path_alphas[0] != top:
        at.append(top)
        step.append(0)
    var seg = 0
    var points = len(at)
    for g in range(len(grid)):  # driver-loop: over the merged grid, ascending (model structure)
        var a = grid[g]
        while seg + 2 < points and at[seg + 1] < a:
            seg += 1
        var lo = at[seg]
        var hi = at[seg + 1] if seg + 1 < points else lo
        var t = (a - lo) / (hi - lo) if hi > lo else 0.0
        var u = step[seg]
        var v = step[seg + 1] if seg + 1 < points else u
        var cross = s0[u] if u == v else s1[min(u, v)]
        var w0 = 1.0 - t
        var total = (identical_mul64(identical_mul64(w0, w0), s0[u]) + identical_mul64(identical_mul64(2.0, identical_mul64(t, w0)), cross)
                     + identical_mul64(identical_mul64(t, t), s0[v]))
        mse[g] = total / Float64(n_te)


def _gather_rows(call: _CallP, src: Int, rows: Int, count: Int, width: Int, mut held: List[Float32]) raises -> Int:
    """`count` rows (int64 indices at `rows`) of `width` float32 words from the n-row host words at `src`, by the
    route's base helper table (`gather_rows_bytes`, parallel inside). Returns the gathered words' address."""
    held = List[Float32](length=max(count * width, 1), fill=0.0)
    if count > 0:
        base_gather_rows_bytes(call[].route.fourth, src, Int(held.unsafe_ptr()), rows, call[].x.rows, count, 4 * width)
    return Int(held.unsafe_ptr())


struct _CvRows(Movable):
    """THE SPLIT ROWS of a cross-validated fit (lane w550-a3a; LarsCV, LassoLarsCV, RidgeClassifierCV). On a GPU column
    (the caller lent X as a fold slot, or the route ships the x_prep store) X and the fit's target words live in fold
    slots, each put ONCE per fit (X's own slot when lent), and every split's rows are taken ON THE DEVICE
    (XP_DEV_TAKE_ROWS: the gather's bytes in the gather's order) into slots the x_linear entries read as fold X
    words; the CPU column gathers on the host by the route's base helper table (that column's own rows). AUDIT: the
    first form gathered every split's X and targets on the host on every column. `_cv_rows_close` frees what
    `_cv_rows_open` put. The targets are one block of n words (y) or two ([codes n | row weights n]); a block the fit
    already holds in a slot (a negative `y_at`; lane w1090f) is read there, nothing put.
    A STRATIFIED INTEGER CV OF CODES IN A SLOT (lane w1090f): `sides` holds each row's fold, made there, and the splits'
    row lists do not exist: `_fold_words` stands _SIDE_TRAIN and _SIDE_TEST in their place, `_cv_turn` names the split,
    and the takes go by the folds; `codes_at` and `weights_at` are then the two blocks' own slots and `taken` keeps the
    split's rows until the next."""
    var device: Bool
    var x_src: Int
    var x_put: Bool
    var y_src: Int
    var y_put: Bool
    var y_at: Int
    var blocks: Int
    var sides: XlFoldSides
    var codes_at: Int
    var weights_at: Int
    var taken: List[MemberLeft]

    def __init__(out self):
        self.y_put = False
        self.sides = XlFoldSides()
        self.codes_at = 0
        self.weights_at = 0
        self.taken = List[MemberLeft]()
        self.device = False
        self.x_src = -1
        self.x_put = False
        self.y_src = -1
        self.y_at = 0
        self.blocks = 1


def _put_words(call: _CallP, src: Int, words: Int) raises -> Int:
    """`words` host words at `src` into a fresh slot of the route's x_prep store (one upload); its id."""
    var source: List[Int] = [src]
    var counts: List[Int] = [words]
    return xp_transport_call(member_fold_store(call), XP_DEV_PUT, source, counts)


def _take_words(call: _CallP, src_slot: Int, rows: Int, row_words: Int, count: Int) raises -> Int:
    """`count` rows (int64 indices at `rows`) of `row_words` words of slot `src_slot`, taken on the device into a
    fresh slot (its id; `_free_x` frees it)."""
    var source: List[Int] = [rows]
    var counts: List[Int] = [src_slot, row_words, count]
    return xp_transport_call(member_fold_store(call), XP_DEV_TAKE_ROWS, source, counts)


def _cv_rows_open(call: _CallP, y_at: Int, blocks: Int) raises -> _CvRows:
    """The fit's split rows (see `_CvRows`): on a GPU column X put once (unless lent as a slot) and the `blocks` x n
    target words at `y_at` put once. Once per fit."""
    var rows = _CvRows()
    rows.y_at = y_at
    rows.blocks = blocks
    var n = call[].x.rows
    if call[].x.data < 0 or member_fold_store_ready(call):
        rows.device = True
        if call[].x.data < 0:
            rows.x_src = fold_x_slot(call[].x.data)
        else:
            rows.x_src = _put_words(call, call[].x.data, n * call[].x.cols)
            rows.x_put = True
        if y_at < 0:
            rows.y_src = fold_x_slot(y_at)
            return rows^
        try:
            rows.y_src = _put_words(call, y_at, blocks * n)
            rows.y_put = True
        except problem:
            if rows.x_put:
                _free_x(call, rows.x_src)
            raise problem^
    return rows^


def _cv_rows_close(call: _CallP, rows: _CvRows) raises:
    """Free the slots `_cv_rows_open` put (X only when it put it). Once per fit."""
    if rows.x_put:
        _free_x(call, rows.x_src)
    if rows.y_put:
        _free_x(call, rows.y_src)


#: what stands for a split's row lists where its rows are taken by their fold (`_CvRows.sides`)
comptime _SIDE_TRAIN = -1
comptime _SIDE_TEST = -2


def _fold_words(sides: XlFoldSides) -> XlSplitWords:
    """The split words of folds made on the device: the sides' sizes, _SIDE_TRAIN and _SIDE_TEST for their rows."""
    var words = XlSplitWords(List[Int](), List[Int](), List[Int](), List[Int]())
    for f in range(len(sides.sizes)):  # driver-loop: over the folds (their sizes, once)
        words.train.append(_SIDE_TRAIN)
        words.train_sizes.append(sides.n - sides.sizes[f])
        words.test.append(_SIDE_TEST)
        words.test_sizes.append(sides.sizes[f])
    return words^


def _cv_turn(mut rows: _CvRows, s: Int):
    """The takes from here on are split `s`'s: the rows the split before left in `taken` go (no entry reads them any
    more), and of splits known by their folds the fold is turned. Once a split."""
    rows.taken.clear()
    if rows.sides.given():
        rows.sides.turn(s)


def _cv_words_there(call: _CallP, mut rows: _CvRows, word: Int, idx: Int, count: Int) raises -> Int:
    """The words of a split's rows `idx` out of the slot of a word a row that `word` names (the codes, or the row weights),
    as a slot of their own, until the next split: a scored side's (lane w1090f)."""
    if idx < 0:
        return rows.sides.rows(call[].route, word, 1, idx == _SIDE_TEST, rows.taken)
    return fw_rows(call[].route, word, call[].x.rows, 1, idx, count, rows.taken)


def _cv_take_x(call: _CallP, mut rows: _CvRows, idx: Int, count: Int, mut held: List[Float32],
               mut slot: Int) raises -> Int:
    """The X rows `idx` (int64, `count` of them) as the X word the x_linear entries read: a device take (`slot` its id,
    freed by `_free_x`) on a GPU column, the host gather into `held` on the CPU column."""
    var d = call[].x.cols
    if idx < 0:
        return rows.sides.rows(call[].route, call[].x.data, d, idx == _SIDE_TEST, rows.taken)
    if rows.device:
        slot = _take_words(call, rows.x_src, idx, d, count)
        return fold_x_word(slot)
    return _gather_rows(call, call[].x.data, idx, count, d, held)


def _cv_take_y(call: _CallP, mut rows: _CvRows, idx: Int, count: Int, both: Bool, mut held: List[Float32],
               mut index: List[Int64], mut slot: Int) raises -> Int:
    """The target words of rows `idx`: the first block's (y, or the codes), or with `both` the two blocks' [first |
    second] of the rows (the codes, then the row weights: ALGO_RIDGE's codes request). A device take on a GPU column
    (with `both` over the index list [idx | idx + n] written into `index`: index bookkeeping, split across the host's
    cores as `_kfold_sides` writes its sides), the host gathers on the CPU column. Returns the words' address or fold
    X word."""
    var n = call[].x.rows
    var two = both and rows.blocks == 2
    if idx < 0:
        var first = rows.sides.rows(call[].route, rows.codes_at, 1, idx == _SIDE_TEST, rows.taken)
        if not two:
            return first
        var laid = MemberBlockParts()
        laid.words_at(first, count)
        laid.words_at(rows.sides.rows(call[].route, rows.weights_at, 1, idx == _SIDE_TEST, rows.taken), count)
        return fw_block(call[].route, laid, rows.taken)
    if rows.device:
        if not two:
            slot = _take_words(call, rows.y_src, idx, 1, count)
            return fold_x_word(slot)
        index = List[Int64](length=max(2 * count, 1), fill=Int64(0))
        var dst = Int(index.unsafe_ptr())
        var tasks = host_predict_task_count_work(count, count)
        var chunk = host_predict_chunk(count, tasks)

        def fill(task: Int) {imm dst, imm idx, imm count, imm chunk, imm n}:
            var src = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=idx)
            var out_rows = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst)
            for i in range(task * chunk, min(count, (task + 1) * chunk)):  # this task's index block
                out_rows[unsafe_offset=i] = src[unsafe_offset=i]
                out_rows[unsafe_offset=count + i] = src[unsafe_offset=i] + Int64(n)

        if count > 0:
            host_parallelize(fill, tasks)
        slot = _take_words(call, rows.y_src, dst, 1, 2 * count)
        return fold_x_word(slot)
    held = List[Float32](length=max((2 if two else 1) * count, 1), fill=0.0)
    if count > 0:
        base_gather_rows_bytes(call[].route.fourth, rows.y_at, Int(held.unsafe_ptr()), idx, n, count, 4)
        if two:
            base_gather_rows_bytes(call[].route.fourth, rows.y_at + 4 * n, Int(held.unsafe_ptr()) + 4 * count, idx, n,
                                   count, 4)
    return Int(held.unsafe_ptr())


def _free_x(call: _CallP, slot: Int) raises:
    if slot >= 0:
        var ids: List[Int] = [slot]
        _ = xp_transport_call(member_fold_store(call), XP_DEV_FREE, List[Int](), ids)


def _regressor_splits(slot: _SlotP, call: _CallP, word: Float64, n: Int, estimator: String,
                      mut sides: MselSides) raises -> XlSplitWords:
    """The cv splits of a regressor CV kind over this fit's rows (lane w550-a3, LarsCV / LassoLarsCV): the caller's
    splits (MEMBER_SPLITS_GIVEN), one of our splitters (word: minus its spec's handle; a stratified one stratifies on
    the targets, as RidgeCV's split path), or scikit-learn's check_cv for a regressor: KFold(5) for None, KFold(cv) for
    an int (unshuffled; the folds' rows made by `_kfold_sides`). `sides` keeps the rows the words address."""
    if (call[].flags & MEMBER_SPLITS_GIVEN) != 0:
        return _given_words(call)
    if word < 0.0:
        var spec = _spec_of(word, call)
        var home = List[Float32]()
        sides = msel_spec_sides_targets(spec, n, _split_labels(call, spec, home), _given_at(call),
                                        call[].y_given.dtype, MselGroupCodes())
        _ = len(home)  # the plan read it through its address
        if sides.splits() == 0:
            raise Error("mojolearn: cv produced no (train, test) split")
        return _split_words_of(sides)
    var folds = 5 if word == 0.0 else Int(word)
    if folds < 2:
        raise Error("mojolearn " + estimator + ": cv must be None or an int in [2, n_samples]")
    if folds > n:
        raise Error("Cannot have number of splits n_splits=" + String(folds) + " greater than the number of samples: "
            + "n_samples=" + String(n) + ".")
    sides = _kfold_sides(n, folds)
    return _split_words_of(sides)


def _lars_cv_fit(slot: _SlotP, call: _CallP, p: List[Float64], intercept: Int, n: Int, d: Int,
                 mut held: List[MemberLeft]) raises:
    """LarsCV / LassoLarsCV.fit (scikit-learn's LarsCV.fit): per split, the LARS path of the training rows (centred
    with their own means by the fit's intercept, `lars_fit`), the residues of the test rows at every step (the
    decision with each step's intercept: scikit-learn's residues of the test rows centred by the training means), their
    sums; the merged grid (the distinct alphas of every split's path, every stride-th of them past max_n_alphas), each
    split's mean squared residue on it (`_interp_mse`), the grid alphas where every split's is finite, the first alpha
    of the least mean over the splits; then the LARS path of all rows down to that alpha (Lars._fit with
    alpha_min=alpha_), kept as Lars keeps it (`_lars_keep`). Words: [1] fit_intercept, [2] max_iter, [3] cv, [4]
    max_n_alphas, [5] positive (LassoLarsCV)."""
    var estimator = _name(slot)
    var kind = _kind(slot)
    var lasso = kind == XL_MEMBER_LASSO_LARS_CV
    var max_iter = Int(p[2])
    var max_n_alphas = Int(p[4])
    var positive = lasso and p[5] != 0.0
    if max_iter < 0:
        raise Error("ValueError: The 'max_iter' parameter of " + estimator + " must be an int in the range [0, inf). Got "
            + String(max_iter) + " instead.")
    if (call[].flags & MEMBER_SEEDS_LENT) != 0:
        # lane w850: scikit-learn's LarsCV.fit warns of a given matrix and goes on with 'auto'
        member_notice_add(slot[].notices, MEMBER_NOTICE_LARS_CV_GRAM, 1.0 if lasso else 0.0)
    var sides = MselSides()
    var words = _regressor_splits(slot, call, p[3], n, estimator, sides)
    var k = len(words.train)
    var cap = _path_cap(d, max_iter, lasso)
    var fold_alphas = List[List[Float64]]()
    var fold_s0 = List[List[Float64]]()
    var fold_s1 = List[List[Float64]]()
    var fold_rows = List[Int]()
    # the split rows: X and y put once on a GPU column, each split taken on the device (`_CvRows`)
    var cv_rows = _cv_rows_open(call, call[].y.data, 1)
    var failure = String("")
    for s in range(k):  # driver-loop: over the cv splits (each its own path on this column)
        var n_tr = words.train_sizes[s]
        var n_te = words.test_sizes[s]
        if n_tr == 0 or n_te == 0:
            failure = "mojolearn " + estimator + ": every cv split needs training and test rows"
            break
        var x_tr_held = List[Float32]()
        var x_te_held = List[Float32]()
        var y_tr = List[Float32]()
        var y_te = List[Float32]()
        var no_index = List[Int64]()
        # the split's slots on a GPU column (-1: none): X train, X test, y train, y test
        var xtr_slot = -1
        var xte_slot = -1
        var ytr_slot = -1
        var yte_slot = -1
        var alphas = List[Float64]()
        var s0 = List[Float64]()
        var s1 = List[Float64]()
        try:
            var x_tr = _cv_take_x(call, cv_rows, words.train[s], n_tr, x_tr_held, xtr_slot)
            var x_te = _cv_take_x(call, cv_rows, words.test[s], n_te, x_te_held, xte_slot)
            var y_tr_at = _cv_take_y(call, cv_rows, words.train[s], n_tr, False, y_tr, no_index, ytr_slot)
            var y_te_at = _cv_take_y(call, cv_rows, words.test[s], n_te, False, y_te, no_index, yte_slot)
            var result = _lars_path_request(call, x_tr, n_tr, d, y_tr_at, max_iter, intercept, lasso, positive, 0.0,
                                            True, held)
            var coefs = List[Float32]()
            var bs = List[Float32]()
            _path_steps(result, d, cap, alphas, coefs, bs)
            _residue_sums(call, x_te, n_te, d, y_te_at, coefs, bs, len(alphas), s0, s1)
        except problem:
            failure = String(problem)
        var slots: List[Int] = [xtr_slot, xte_slot, ytr_slot, yte_slot]
        for t in range(4):  # small-loop(the split's four slots)
            try:
                _free_x(call, slots[t])
            except free_problem:
                if failure.byte_length() == 0:
                    failure = "RuntimeError: " + estimator + ": a split's device rows were not freed: " + String(
                        free_problem)
        _ = len(x_tr_held)
        _ = len(x_te_held)
        _ = len(y_tr)
        _ = len(y_te)
        if failure.byte_length() > 0:
            break
        fold_alphas.append(alphas^)
        fold_s0.append(s0^)
        fold_s1.append(s1^)
        fold_rows.append(n_te)
    try:
        _cv_rows_close(call, cv_rows)
    except close_problem:
        if failure.byte_length() == 0:
            failure = "RuntimeError: " + estimator + ": the fit's device rows were not freed: " + String(close_problem)
    if failure.byte_length() > 0:
        raise Error(failure)
    _ = len(sides.train)  # the split words address its rows
    # the merged grid: np.unique of every split's alphas (sorted, distinct), then every stride-th
    var merged = List[Float64]()
    for f in range(k):  # driver-loop: over the splits' paths (model structure)
        for j in range(len(fold_alphas[f])):  # small-loop(one path's alphas)
            merged.append(fold_alphas[f][j])
    var count = len(merged)

    def ascending(a: Float64, b: Float64) {imm count} -> Bool:
        _ = count
        return a < b

    sort(Span(unsafe_ptr=merged.unsafe_ptr(), length=count), ascending)
    var distinct = List[Float64]()
    for j in range(count):  # driver-loop: over the sorted alphas (model structure)
        if j == 0 or merged[j] != merged[j - 1]:
            distinct.append(merged[j])
    var stride = max(1, len(distinct) // max(max_n_alphas, 1))
    var grid = List[Float64]()
    var j0 = 0
    while j0 < len(distinct):  # driver-loop: over the distinct alphas, every stride-th (model structure)
        grid.append(distinct[j0])
        j0 += stride
    # each split's mean squared residue on the grid, the finite rows, the least mean (the first on a tie)
    var table = List[List[Float64]]()
    for f in range(k):  # driver-loop: over the splits (model structure)
        var mse = List[Float64]()
        _interp_mse(fold_alphas[f], fold_s0[f], fold_s1[f], fold_rows[f], grid, mse)
        table.append(mse^)
    var kept_alphas = List[Float64]()
    var kept_mse = List[Float32]()
    var best = -1
    var best_mean = 0.0
    for g in range(len(grid)):  # driver-loop: over the grid (model structure)
        var finite = True
        var total = 0.0
        for f in range(k):  # small-loop(the splits' values at one alpha)
            var v = table[f][g]
            if not isfinite(v):
                finite = False
            total += v
        if not finite:
            continue
        for f in range(k):  # small-loop(the kept row's values)
            kept_mse.append(Float32(table[f][g]))
        kept_alphas.append(grid[g])
        var mean = total / Float64(max(k, 1))
        if best < 0 or mean < best_mean:
            best = len(kept_alphas) - 1
            best_mean = mean
    if best < 0:
        raise Error("ValueError: mojolearn " + estimator + ": no alpha of the merged grid has a finite mean squared "
            + "error on every split")
    var alpha_ = kept_alphas[best]
    # the refit: the LARS path of all rows down to alpha_ (Lars._fit, fit_path=True)
    var result = _lars_path_request(call, call[].x.data, n, d, call[].y.data, max_iter, intercept, lasso, positive,
                                    alpha_, False, held)
    _keep_block(slot, result, d)
    _lars_keep(slot, result, d, cap)
    slot[].scalars[2] = alpha_  # scikit-learn's alpha_ is the grid's own value (its float64)
    slot[].extra = kept_alphas^  # cv_alphas_
    slot[].paths = kept_mse^  # mse_path_ (grid x splits)
    slot[].cv_folds = k
    slot[].trained = True
    slot[].fitted = True


def _lars_ic_fit(slot: _SlotP, call: _CallP, p: List[Float64], intercept: Int, n: Int, d: Int,
                 mut held: List[MemberLeft]) raises:
    """LassoLarsIC.fit (scikit-learn's): one LassoLars path of all rows down to alpha 0 (`lars_fit`, the lasso
    modification, each step's intercept recorded), the residual sum of squares of every step over the rows
    (`_residue_sums` on the decision of each step), the degrees of freedom (the coefficients above float32's eps), the
    noise variance (given, or the residual sum of squares of the least squares fit over n - d - fit_intercept: the
    ridge solve at alpha 0, `xl_ridge_cv_plain_run`, on the same rows; with positive=True the non-negative least
    squares: the positive lasso path run to its end, this fit's own when max_iter did not cut it), then criterion_ = n log(2 pi sigma^2) + RSS / sigma^2 + c df (c = 2 for 'aic',
    log n for 'bic'), the first least criterion's step kept as coef_, intercept_ and alpha_. Words: [1] fit_intercept,
    [2] max_iter, [3] criterion (0 aic, 1 bic), [4] positive, [5] noise_variance given, [6] noise_variance."""
    var estimator = _name(slot)
    var max_iter = Int(p[2])
    var bic = p[3] != 0.0
    var positive = p[4] != 0.0
    if max_iter < 0:
        raise Error("ValueError: The 'max_iter' parameter of LassoLarsIC must be an int in the range [0, inf). Got "
            + String(max_iter) + " instead.")
    var cap = _path_cap(d, max_iter, True)
    var gram = _lars_gram(call, d, estimator)  # lane w850: precompute given as the matrix, the path's alone
    var result = _lars_path_request(call, call[].x.data, n, d, call[].y.data, max_iter, intercept, True, positive, 0.0,
                                    True, held, True, True, gram)
    var alphas = List[Float64]()
    var coefs = List[Float32]()
    var bs = List[Float32]()
    _path_steps(result, d, cap, alphas, coefs, bs)
    var steps = len(alphas)
    var rss = List[Float64]()
    var cross = List[Float64]()
    _residue_sums(call, call[].x.data, n, d, call[].y.data, coefs, bs, steps, rss, cross)
    var sigma2 = p[6]
    if p[5] == 0.0:
        if n <= d + intercept:
            raise Error("ValueError: You are using LassoLarsIC in the case where the number of samples is smaller than "
                + "the number of features. In this setting, getting a good estimate for the variance of the noise is "
                + "not possible. Provide an estimate of the noise variance in the constructor.")
        var ols_rss = 0.0
        if positive:
            # scikit-learn 1.9.1 _estimate_noise_variance(positive=True): LinearRegression(positive=True,
            # fit_intercept=False) on the centred data, the NON-NEGATIVE LEAST SQUARES, whatever max_iter is. The
            # positive lasso path that runs to its end (alpha 0, or no positive correlation left) ends at that
            # solution (its stationarity conditions are the NNLS ones; the intercept, unconstrained, is the centring).
            # So: this fit's own path when it ended before max_iter (no extra work, the common case); otherwise one
            # path of the same body with a larger iteration budget, doubled until it ends (once per fit, only when
            # max_iter cut the path; audit of the merge of w550-a3 / w550-a4: the path's last step was used, which
            # is not the NNLS fit when max_iter stopped it early)
            # (a path on a given Gram matrix is not the rows' own least squares)
            if gram == 0 and steps > 0 and Int(result[d + 1]) < max_iter:
                ols_rss = rss[steps - 1]
            else:
                var budget = max(2 * max(max_iter, d), 16)
                var end = List[Float32]()
                while True:  # driver-loop: over the doubled iteration budgets (model structure; ends when the path does)
                    end = _lars_path_request(call, call[].x.data, n, d, call[].y.data, budget, intercept, True, True,
                                             0.0, False, held, False, False)
                    if Int(end[d + 1]) < budget:
                        break
                    if budget >= (1 << 24):
                        raise Error("mojolearn LassoLarsIC: the non-negative least squares path did not end within "
                            + String(budget) + " iterations; provide noise_variance")
                    budget *= 2
                var nn_coef = List[Float32](length=max(d, 1), fill=0.0)
                for j in range(d):  # small-loop(the non-negative least squares coefficients)
                    nn_coef[j] = end[j]
                var nn_b: List[Float32] = [end[d]]
                var nn_s0 = List[Float64]()
                var nn_s1 = List[Float64]()
                _residue_sums(call, call[].x.data, n, d, call[].y.data, nn_coef, nn_b, 1, nn_s0, nn_s1)
                ols_rss = nn_s0[0]
        else:
            var none = entry_ref_unresolved()
            var zero: List[Float64] = [0.0]
            var ridge = List[Float32](length=xl_ridge_out(d, 1), fill=0.0)
            var plain = XlRidgeCvRequest(call[].route.entry.call, call[].x.data, n, d, call[].y.data, False,
                intercept == 1, zero^, Int(ridge.unsafe_ptr()), 0, 0, 0, 0, none)
            xl_ridge_cv_plain_run(plain)
            if xl_ridge_singular(Int(ridge.unsafe_ptr()), d, 1):
                raise Error("mojolearn LassoLarsIC: X'X is singular even in float-float; provide noise_variance")
            var ols_coef = List[Float32](length=max(d, 1), fill=0.0)
            for j in range(d):  # small-loop(the least squares coefficients)
                ols_coef[j] = ridge[j]
            var ols_b: List[Float32] = [ridge[d]]
            var ols_s0 = List[Float64]()
            var ols_s1 = List[Float64]()
            _residue_sums(call, call[].x.data, n, d, call[].y.data, ols_coef, ols_b, 1, ols_s0, ols_s1)
            ols_rss = ols_s0[0]
        sigma2 = ols_rss / Float64(n - d - intercept)
    var factor = identical_log64(Float64(n)) if bic else 2.0
    var head = identical_mul64(Float64(n), identical_log64(identical_mul64(2.0 * 3.141592653589793, sigma2)))
    var criterion = List[Float64](length=steps, fill=0.0)
    var best = 0
    for s in range(steps):  # driver-loop: over the path's steps (model structure)
        var df = 0
        for j in range(d):  # small-loop(one step's coefficients)
            if abs(Float64(coefs[s * d + j])) > _EPS32:
                df += 1
        criterion[s] = head + rss[s] / sigma2 + identical_mul64(factor, Float64(df))
        if criterion[s] < criterion[best]:
            best = s
    if steps == 0:
        raise Error("RuntimeError: mojolearn LassoLarsIC: the path recorded no step")
    slot[].block = List[Float32](length=d + 1, fill=0.0)
    for j in range(d):  # small-loop(the chosen step's coefficients)
        slot[].block[j] = coefs[best * d + j]
    slot[].block[d] = bs[best]
    slot[].features = d
    slot[].scalars = [Float64(bs[best]), Float64(Int(result[d + 1])), alphas[best], sigma2]
    slot[].record = List[Float32](length=steps, fill=0.0)
    for s in range(steps):  # driver-loop: over the path's steps (model structure)
        slot[].record[s] = Float32(alphas[s])
    slot[].extra = criterion^
    slot[].trained = True
    slot[].fitted = True


def _keep_scores(slot: _SlotP, result: List[Float32], at: Int, count: Int, n_out: Int):
    """BayesianRidge / ARDRegression scores_ (compute_score; lane w520-s1a): `count` result words from `at` into the
    state's `path` (unused by these kinds otherwise), the export block XL_MEMBER_BLOCK_SCORES. Once per fit."""
    var kept = min(max(count, 0), max(n_out - at, 0))
    slot[].path = List[Float32](length=kept, fill=0.0)
    if kept > 0:
        unsafe_memcpy(dest=slot[].path.unsafe_ptr(), src=result.unsafe_ptr().unsafe_offset(at), count=kept)


def _keep_posterior(slot: _SlotP, result: List[Float32], sigma_at: Int, dk: Int, offset_at: Int, d: Int):
    """The fit's posterior words into the state (one copy each, at fit),
    and for ARD the kept columns (`_ard_kept`)."""
    slot[].sigma = List[Float32](length=dk * dk, fill=0.0)
    if dk > 0:
        unsafe_memcpy(dest=slot[].sigma.unsafe_ptr(), src=result.unsafe_ptr().unsafe_offset(sigma_at), count=dk * dk)
    slot[].offset = List[Float32](length=d, fill=0.0)
    if d > 0:
        unsafe_memcpy(dest=slot[].offset.unsafe_ptr(), src=result.unsafe_ptr().unsafe_offset(offset_at), count=d)
    slot[].dk = dk
    _ard_kept(slot)


def _ard_kept(slot: _SlotP):
    """ARDRegression's kept columns from its lambda_ record (the fit's rule,
    x_linear/door_run.mojo `xl_ard_kept_run`); every column otherwise."""
    slot[].kept = List[Int32]()
    if _kind(slot) != XL_MEMBER_ARD or len(slot[].record) == 0:
        return
    var d = len(slot[].record)
    var room = List[Int32](length=d, fill=0)
    var count = xl_ard_kept_run(Int(slot[].record.unsafe_ptr()), d, slot[].params[8], Int(room.unsafe_ptr()))
    slot[].kept = List[Int32](length=count, fill=0)
    if count > 0:
        unsafe_memcpy(dest=slot[].kept.unsafe_ptr(), src=room.unsafe_ptr(), count=count)


def _predict_std(slot: _SlotP, call: _CallP) raises:
    """PREDICT_STD (BayesianRidge, ARDRegression): dst rows x 1 float32 the
    predictive standard deviation (XL_OP_BAYES_STD); with `y` given (rows x
    1 host float32) the same rows' mean too, as predict(return_std=True)
    returns both (IterativeImputer's sample_posterior reads the pair)."""
    var estimator = _name(slot)
    if not _posterior_kind(_kind(slot)):
        member_unsupported(estimator, MEMBER_OP_PREDICT_STD)
    if not slot[].fitted:
        _not_fitted(estimator)
    _dense(call[].dst, "the standard deviation buffer", estimator)
    var rows = call[].x.rows
    if call[].dst.rows != rows or call[].dst.cols != 1:
        raise Error("ValueError: the standard deviation buffer holds one value per row of X")
    var d = slot[].features
    if not _has_posterior(slot):
        raise Error("NotFittedError: this " + estimator + " member state holds no posterior (X_offset_ and "
            + ("sigma_" if _kind(slot) == XL_MEMBER_ARD else "the posterior factor") + ")")
    var ard = _kind(slot) == XL_MEMBER_ARD
    # BOUNDS (lane R3-LIN, wave 7 round 3): the kept columns index X's d
    # columns, so lambda_ holds exactly one word per feature (the old door's
    # "lambda_ does not match n_features_in_", f2ed0dbf1e
    # bindings/x_linear_native_door.mojo `xl_bayes_predict_std`; the public
    # door restores those words, `_xl_posterior_refuse`). An imported lambda_
    # of another length (an assigned field, an edited pickle) let a kept index
    # reach past X's row.
    if ard and len(slot[].record) != d:
        raise Error("ValueError: this " + estimator + " member state's lambda_ does not match its features")
    # ARD's kept columns (lambda_ < threshold_lambda, `xl_ard_kept_run`).
    # The columns kept at fit, no per-call pass.
    var kept_count = len(slot[].kept)
    var kept_at = Int(slot[].kept.unsafe_ptr())
    if ard and kept_count != slot[].dk:
        raise Error("ValueError: this " + estimator + " member state's sigma_ does not match its kept features")
    if call[].y.rows > 0:
        _dense(call[].y, "the mean buffer", estimator)
        if call[].y.rows != rows or call[].y.cols != 1:
            raise Error("ValueError: the mean buffer holds one value per row of X")
        _predict_into(slot, call, call[].y.data)
    else:
        # `_predict_into`'s view and width checks, without its decision
        _whole(call, estimator)
        _dense(call[].x, "X", estimator)
        linear_rows_bound(estimator, rows)
        if call[].x.cols != d:
            raise Error("ValueError: X has " + String(call[].x.cols) + " features, but " + estimator
                + " is expecting " + String(d) + " features as input.")
    if rows == 0:
        return
    # ARD: sigma_ over its kept columns; BayesianRidge: the factor V | ev,
    # alpha_ and lambda_ (sigma_ is never formed)
    var s = Int(slot[].sigma.unsafe_ptr()) if ard else Int(slot[].factor.unsafe_ptr())
    var ev = 0 if ard else Int(slot[].factor.unsafe_ptr()) + 4 * d * d
    var lam = 0.0 if ard else slot[].scalars[2]
    xl_bayes_std_run(XlBayesStdRequest(call[].route.entry.call, call[].x.data, s, ev,
        Int(slot[].offset.unsafe_ptr()), kept_at if ard else 0, call[].dst.data, rows, d,
        slot[].dk if ard else d, not ard, slot[].scalars[1], lam))


def _predict_into(slot: _SlotP, call: _CallP, dst: Int) raises:
    var estimator = _name(slot)
    if not slot[].fitted:
        _not_fitted(estimator)
    _whole(call, estimator)
    _dense(call[].x, "X", estimator)
    linear_rows_bound(estimator, call[].x.rows)
    if call[].x.cols != slot[].features:
        raise Error("ValueError: X has " + String(call[].x.cols) + " features, but " + estimator
            + " is expecting " + String(slot[].features) + " features as input.")
    if call[].x.rows == 0:
        return
    if _kind(slot) == XL_MEMBER_ISOTONIC:
        _isotonic_into(slot, call, dst)
        return
    var link = LINK_EXP if _kind(slot) <= 2 and slot[].params[3] == 1.0 else LINK_IDENTITY
    # MEMBER_X_UNTESTED (lane typed-core-L1, wave 4c): the caller deferred X's
    # finite test, as the public regressor predict deferred it to this
    # decision entry (bindings/x_linear_common_unpack.mojo `_xl_status`): one
    # int32 status word, made only then (the door made one Array word only
    # then), and the same refusal (`xl_run_status_refuse`) after the entry.
    var status = List[Int32]()
    var status_at = 0
    if (call[].flags & MEMBER_X_UNTESTED) != 0:
        status = List[Int32](length=1, fill=0)
        status_at = Int(status.unsafe_ptr())
    xl_decision_run(XlDecisionRequest(call[].route.entry.call, XL_OP_DECISION, call[].x.data,
        Int(slot[].block.unsafe_ptr()), dst, call[].x.rows, call[].x.cols, slot[].outputs, link, True, 0, 0, 0,
        status_at))  # (outputs: 1, or RidgeCV's T targets, whose rows x T predictions one call writes; lane w708)
    xl_run_status_refuse(status_at, estimator)
    _ = len(status)


def _predict(slot: _SlotP, call: _CallP) raises:
    _dense(call[].dst, "the prediction buffer", _name(slot))
    if call[].dst.rows != call[].x.rows or call[].dst.cols != slot[].outputs:
        raise Error("ValueError: the prediction buffer holds one value per row of X and target")
    _predict_into(slot, call, call[].dst.data)


def _score(slot: _SlotP, call: _CallP) raises:
    if (call[].flags & MEMBER_FIT_MEMBERS) != 0:  # (lane w1445: one bit test a score; 0 of every lone score)
        _score_members(call)
        return
    var estimator = _name(slot)
    if _kind(slot) == XL_MEMBER_ISOTONIC:
        member_unsupported(estimator, MEMBER_OP_SCORE)
    _dense(call[].y, "y", estimator)
    if slot[].outputs > 1:
        # RidgeCV of several targets (lane w708): r2_score's uniform average over them
        if call[].y.cols != slot[].outputs or call[].y.rows != call[].x.rows:
            raise Error("ValueError: a " + estimator + " member scores its " + String(slot[].outputs) + " targets")
        var of_rows = member_score_weights(call, estimator)
        var predictions = List[Float32](length=max(call[].x.rows * slot[].outputs, 1), fill=0.0)
        _predict_into(slot, call, Int(predictions.unsafe_ptr()))
        call[].value = seam_score_r2_weighted(call[].y.data, Int(predictions.unsafe_ptr()), call[].x.rows,
                                              slot[].outputs, of_rows)
        _ = len(predictions)  # read through its address above
        return
    if call[].y.cols != 1 or call[].y.rows != call[].x.rows:
        raise Error("ValueError: y must be 1-D with one entry per row of X")
    if _kind(slot) <= 2:
        _glm_score(slot, call)
        return
    var weights = member_score_weights(call, estimator)
    var prediction = List[Float32](length=max(call[].x.rows, 1), fill=0.0)
    _predict_into(slot, call, Int(prediction.unsafe_ptr()))
    # the library's one R^2 body, float64 (metricsfn/member_score.mojo)
    call[].value = seam_score_r2_weighted(call[].y.data, Int(prediction.unsafe_ptr()), call[].x.rows, 1, weights)
    _ = len(prediction)  # read through its address above


def _glm_score(slot: _SlotP, call: _CallP) raises:
    """PoissonRegressor's, GammaRegressor's and TweedieRegressor's score: D^2, the fraction of their own family's
    deviance explained (scikit-learn's `_GeneralizedLinearRegressor.score`; R^2 for power 0 alone), weighted when the
    call gives sample_weight. The predictor, the null model's mean and both deviances run on the route's column
    (XL_OP_DEVIANCE, x_linear/deviance.mojo); four float64 sums come home. y is one dense host column of x.rows
    (`_score` checked it)."""
    var estimator = _name(slot)
    if not slot[].fitted:
        _not_fitted(estimator)
    _whole(call, estimator)
    _dense(call[].x, "X", estimator)
    var rows = call[].x.rows
    linear_rows_bound(estimator, rows)
    if call[].x.cols != slot[].features:
        raise Error("ValueError: X has " + String(call[].x.cols) + " features, but " + estimator
            + " is expecting " + String(slot[].features) + " features as input.")
    if rows == 0:
        raise Error("ValueError: Found array with 0 sample(s) while a minimum of 1 is required.")
    # (lane w1177: targets and weights in slots, by their words, were tested there: core/member_score_there.mojo
    # `score_member_there`, `score_vectors_there`; the deviance's entry reads them where they lie, `xl_words_there`)
    if call[].y.data >= 0 and not host_all_finite_f32(
            MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=call[].y.data), rows):
        raise Error("ValueError: mojolearn score: y_true contains NaN or infinity")
    var weights = 0
    if call[].weights.rows > 0:
        member_weight_rows(call[].weights, rows, estimator)
        if call[].weights.data >= 0:
            reg_check_weights(call[].weights.data, rows, "score")
        weights = call[].weights.data
    # MEMBER_X_UNTESTED: X's deferred finite word, as `_predict_into`
    var status = List[Int32]()
    var status_at = 0
    if (call[].flags & MEMBER_X_UNTESTED) != 0:
        status = List[Int32](length=1, fill=0)
        status_at = Int(status.unsafe_ptr())
    var scored = xl_deviance_run(call[].route.entry.call, call[].x.data, Int(slot[].block.unsafe_ptr()),
        call[].y.data, weights, rows, call[].x.cols, slot[].params[3] == 1.0, status_at, slot[].params[4])
    xl_run_status_refuse(status_at, estimator)
    _ = len(status)
    if not scored.ranged:
        raise Error("Some value(s) of y are out of the valid range of the loss '" + _loss_name(slot) + "'.")
    call[].value = scored.d2


def _outlier_words(slot: _SlotP):
    """The int32 words of the outlier flags, made once, rows split across
    the host's workers."""
    var rows = len(slot[].flags)
    if len(slot[].outliers) == rows:
        return
    slot[].outliers = List[Int32](length=rows, fill=0)
    var tasks = host_predict_task_count_work(rows, rows)
    var chunk = host_predict_chunk(rows, tasks)
    var source = _U8P(unsafe_from_address=Int(slot[].flags.unsafe_ptr()))
    var target = _I32P(unsafe_from_address=Int(slot[].outliers.unsafe_ptr()))

    def task(worker: Int) {imm chunk, imm source, imm target, imm rows}:
        var begin = worker * chunk
        var end = min(begin + chunk, rows)
        for r in range(begin, end):
            target[unsafe_offset=r] = Int32(1) if source[unsafe_offset=r] != 0 else Int32(0)

    host_parallelize(task, tasks)


def _family_block(slot: _SlotP) -> Int:
    """The name of the one family block this state holds after the two
    shared ones, 0 for none (an imported state holds no training record)."""
    if _kind(slot) == XL_MEMBER_HUBER and len(slot[].flags) > 0:
        return XL_MEMBER_BLOCK_OUTLIERS
    if _kind(slot) == XL_MEMBER_ARD and len(slot[].record) > 0:
        return XL_MEMBER_BLOCK_LAMBDA
    if _lars(_kind(slot)) and slot[].trained:
        return XL_MEMBER_BLOCK_ACTIVE
    if _kind(slot) == XL_MEMBER_RIDGE_CV and len(slot[].record) > 0:
        return XL_MEMBER_BLOCK_CV_RESULTS
    return 0


def _held_blocks(slot: _SlotP) -> List[Int]:
    """The names of the blocks this regressor state holds, in index order."""
    var kind = _kind(slot)
    var names = List[Int]()
    if kind == XL_MEMBER_ISOTONIC:
        names.append(MEMBER_BLOCK_SCALARS)
        names.append(XL_MEMBER_BLOCK_THRESHOLDS)
        return names^
    names.append(MEMBER_BLOCK_COEF)
    names.append(MEMBER_BLOCK_SCALARS)
    if _enetcv(kind):
        if slot[].trained:
            names.append(XL_MEMBER_BLOCK_ALPHAS)
            names.append(XL_MEMBER_BLOCK_MSE_PATH)
        if len(slot[].gap) == 1:
            names.append(XL_MEMBER_BLOCK_DUAL_GAP)
        return names^
    var family = _family_block(slot)
    if family != 0:
        names.append(family)
    if _lars(kind) and len(slot[].record) > 0 and len(slot[].path) == len(slot[].record) * slot[].features:
        # lane w520-s1a: the path's alphas_ and coef_path_ (after a fit, or an import that brought both)
        names.append(XL_MEMBER_BLOCK_ALPHAS)
        names.append(XL_MEMBER_BLOCK_COEF_PATH)
    elif _lars(kind) and len(slot[].record) == 1 and len(slot[].path) == 0:
        names.append(XL_MEMBER_BLOCK_ALPHAS)  # fit_path=False: the final alpha
    if _lars_cv(kind) and len(slot[].extra) > 0 and len(slot[].paths) == len(slot[].extra) * slot[].cv_folds:
        # lane w550-a3: LarsCV / LassoLarsCV cv_alphas_ and mse_path_ (after a fit, or an import that brought both)
        names.append(XL_MEMBER_BLOCK_CV_ALPHAS)
        names.append(XL_MEMBER_BLOCK_MSE_PATH)
    if kind == XL_MEMBER_LASSO_LARS_IC and len(slot[].record) > 0 and len(slot[].extra) == len(slot[].record):
        # lane w550-a3: LassoLarsIC alphas_ and criterion_ (one word per step of its path)
        names.append(XL_MEMBER_BLOCK_ALPHAS)
        names.append(XL_MEMBER_BLOCK_CRITERION)
    if _has_posterior(slot):
        names.append(XL_MEMBER_BLOCK_X_OFFSET)
        names.append(XL_MEMBER_BLOCK_SIGMA if _kind(slot) == XL_MEMBER_ARD else XL_MEMBER_BLOCK_FACTOR)
    if _posterior_kind(kind) and len(slot[].path) > 0:
        names.append(XL_MEMBER_BLOCK_SCORES)  # compute_score's scores_ (lane w520-s1a), a training record
    return names^


def _has_posterior(slot: _SlotP) -> Bool:
    """A BayesianRidge / ARDRegression state holding its posterior (after a
    fit, or an import that brought it): X_offset_ and BayesianRidge's
    factor or ARDRegression's sigma_."""
    var d = slot[].features
    if not _posterior_kind(_kind(slot)) or d == 0 or len(slot[].offset) != d:
        return False
    if _kind(slot) == XL_MEMBER_ARD:
        return len(slot[].sigma) == slot[].dk * slot[].dk
    return len(slot[].factor) == d * d + d


def _ridge_cv_view(slot: _SlotP, call: _CallP, block: Int) -> Bool:
    """RidgeCV's attributes by name (lane w708): `call.dst` a view of the state's words for `block`, False for any
    other block. intercept_ (1 x T; one word without an intercept), alpha_ and best_score_ (1 x 1, or 1 x T for a fit
    that chose per target), all of SCALARS; and THE SHAPE BLOCKS (lane w708b; scikit-learn 1.9.1 _ridge.py
    `_RidgeGCV.fit`), each the attribute's extents for a y of shape (n, T), whose T axis the core drops for a vector y
    (core/member_schema_run.mojo `schema_attribute_shape`), [-1] a float whatever y's rank: intercept_ [T], a float
    0.0 without an intercept; alpha_ [T] for a fit that chose per target, else a float; best_score_ the same, and [1]
    for alpha_per_target with one target; cv_results_ [n_samples, T, n_alphas]. No loop; once per read."""
    var t_n = slot[].outputs
    var each = _ridge_cv_targets(slot)
    var words = Int(slot[].scalars.unsafe_ptr())
    if block == XL_MEMBER_BLOCK_RCV_INTERCEPT:
        call[].dst = MemberMatrix(words, 1, t_n if slot[].params[1] != 0.0 else 1, MEMBER_F64)
    elif (block == XL_MEMBER_BLOCK_RCV_INTERCEPT_SHAPE or block == XL_MEMBER_BLOCK_RCV_ALPHA_SHAPE
            or block == XL_MEMBER_BLOCK_RCV_SCORE_SHAPE):
        var extent = -1
        if block == XL_MEMBER_BLOCK_RCV_INTERCEPT_SHAPE:
            extent = t_n if slot[].params[1] != 0.0 else -1
        elif each > 1:
            extent = each
        elif block == XL_MEMBER_BLOCK_RCV_SCORE_SHAPE and t_n == 1 and len(slot[].scalars) == 4:
            extent = 1
        slot[].cv_shape = [Float64(extent)]
        call[].dst = MemberMatrix(Int(slot[].cv_shape.unsafe_ptr()), 1, 1, MEMBER_F64)
    elif block == XL_MEMBER_BLOCK_RCV_ALPHA:
        call[].dst = MemberMatrix(words + 8 * t_n, 1, each, MEMBER_F64)
    elif block == XL_MEMBER_BLOCK_RCV_SCORE:
        call[].dst = MemberMatrix(words + 8 * (t_n + each), 1, each, MEMBER_F64)
    elif block == XL_MEMBER_BLOCK_CV_SHAPE and len(slot[].record) > 0:
        var a_n = max(Int(slot[].params[4]), 1)
        slot[].cv_shape = [Float64(len(slot[].record) // (t_n * a_n)), Float64(t_n), Float64(a_n)]
        call[].dst = MemberMatrix(Int(slot[].cv_shape.unsafe_ptr()), 1, 3, MEMBER_F64)
    else:
        return False
    return True


def _export(slot: _SlotP, call: _CallP) raises:
    """A view of one fitted block, owned by the slot until its next fit,
    import or free."""
    if not slot[].fitted:
        _not_fitted(_name(slot))
    var names = _held_blocks(slot)
    var count = len(names)
    var family = _family_block(slot)
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= count:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: this " + _name(slot) + " member state has " + String(count) + " fitted blocks")
        block = names[block]
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0 and _has_posterior(slot) and (
            (block == XL_MEMBER_BLOCK_BAYES_SIGMA and _kind(slot) == XL_MEMBER_BAYES) or block == XL_MEMBER_BLOCK_X_SCALE):
        # lane lack-b2: the attributes the old PACK / property formed (by name only): once per state, then a view
        var d = slot[].features
        if block == XL_MEMBER_BLOCK_X_SCALE:
            if len(slot[].x_scale) != d:
                slot[].x_scale = List[Float32](length=d, fill=Float32(1.0))
            call[].dst = MemberMatrix(Int(slot[].x_scale.unsafe_ptr()), 1, d)
        else:
            if len(slot[].bayes_sigma) != d * d:
                # sigma_ = V diag(1 / (alpha_ ev + lambda_)) V' from the factor (V d x d, then ev d) and the scalars
                # [intercept, alpha_, lambda_, n_iter]: the property's own RUN, parallel over the cells
                slot[].bayes_sigma = List[Float32](length=d * d, fill=Float32(0))
                var v = Int(slot[].factor.unsafe_ptr())
                xl_bayes_sigma_run(v, v + 4 * d * d, d, slot[].scalars[1], slot[].scalars[2],
                    Int(slot[].bayes_sigma.unsafe_ptr()))
            call[].dst = MemberMatrix(Int(slot[].bayes_sigma.unsafe_ptr()), d, d)
        call[].block = block
        call[].out_cols = count
        return
    if (block == XL_MEMBER_BLOCK_SCORES and _posterior_kind(_kind(slot))
            and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0):
        # BayesianRidge / ARDRegression scores_ (lane w520-s1a): the compute_score values, empty without it (scikit-
        # learn's empty list); a view of the state's `path`, by name
        call[].dst = MemberMatrix(Int(slot[].path.unsafe_ptr()), 1, len(slot[].path))
        call[].block = block
        call[].out_cols = count
        return
    if _kind(slot) == XL_MEMBER_RIDGE_CV and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0 and _ridge_cv_view(slot, call, block):
        # lane w708: intercept_, alpha_, best_score_ and cv_results_' extents, views by name
        call[].block = block
        call[].out_cols = count
        return
    if block == XL_MEMBER_BLOCK_SOLVER and _kind(slot) == XL_MEMBER_QUANTILE and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # lane w747b: QuantileRegressor's solver_ code, a view of its third SCALARS word, by name
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()) + 8 * 2, 1, 1, MEMBER_F64)
        call[].block = block
        call[].out_cols = count
        return
    var held = False
    for i in range(count):  # driver-loop: over the state's few block names
        held = held or names[i] == block
    if not held:
        if (block == XL_MEMBER_BLOCK_CV_RESULTS and _kind(slot) == XL_MEMBER_RIDGE_CV
                and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0):
            # a fit without store_cv_results keeps no cv_results_: Python's RidgeCV then has no such attribute
            # (scikit-learn sets it only when store_cv_results=True), so the read answers AttributeError's words and
            # the core's digest leaves it out (core/member_digest.mojo `_absent`; lane SFIX-CORE: the training
            # digest of every RidgeCV fitted with the default was refused in this member's words). Once per refusal.
            raise Error("AttributeError: '" + _name(slot) + "' object has no attribute 'cv_results_'")
        if (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
            # lane w520-s1a: a state saved before these records existed (Lars / LassoLars alphas_ and coef_path_,
            # LassoCV / ElasticNetCV dual_gap_) holds none of them: scikit-learn's words for a missing attribute,
            # never another block's words
            var kind = _kind(slot)
            if _lars(kind) and block == XL_MEMBER_BLOCK_ALPHAS:
                raise Error("AttributeError: '" + _name(slot) + "' object has no attribute 'alphas_'")
            if _lars(kind) and block == XL_MEMBER_BLOCK_COEF_PATH:
                raise Error("AttributeError: '" + _name(slot) + "' object has no attribute 'coef_path_'")
            if _enetcv(kind) and block == XL_MEMBER_BLOCK_DUAL_GAP:
                raise Error("AttributeError: '" + _name(slot) + "' object has no attribute 'dual_gap_'")
            # lane w550-a3: an imported state without its training records
            if _lars_cv(kind) and block == XL_MEMBER_BLOCK_CV_ALPHAS:
                raise Error("AttributeError: '" + _name(slot) + "' object has no attribute 'cv_alphas_'")
            if _lars_cv(kind) and block == XL_MEMBER_BLOCK_MSE_PATH:
                raise Error("AttributeError: '" + _name(slot) + "' object has no attribute 'mse_path_'")
            if kind == XL_MEMBER_LASSO_LARS_IC and block == XL_MEMBER_BLOCK_ALPHAS:
                raise Error("AttributeError: '" + _name(slot) + "' object has no attribute 'alphas_'")
            if kind == XL_MEMBER_LASSO_LARS_IC and block == XL_MEMBER_BLOCK_CRITERION:
                raise Error("AttributeError: '" + _name(slot) + "' object has no attribute 'criterion_'")
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: this " + _name(slot) + " member state holds no fitted block " + String(block))
    if block == XL_MEMBER_BLOCK_CV_ALPHAS or block == XL_MEMBER_BLOCK_CRITERION:
        # lane w550-a3: LarsCV / LassoLarsCV cv_alphas_, LassoLarsIC criterion_ (float64 words, scikit-learn's)
        call[].dst = MemberMatrix(Int(slot[].extra.unsafe_ptr()), 1, len(slot[].extra), MEMBER_F64)
    elif block == XL_MEMBER_BLOCK_MSE_PATH and _lars_cv(_kind(slot)):
        # lane w550-a3: LarsCV / LassoLarsCV mse_path_ (grid x splits)
        call[].dst = MemberMatrix(Int(slot[].paths.unsafe_ptr()), len(slot[].extra), slot[].cv_folds)
    elif block == XL_MEMBER_BLOCK_ALPHAS and (_lars(_kind(slot)) or _kind(slot) == XL_MEMBER_LASSO_LARS_IC):
        # Lars / LassoLars alphas_: one word per step of the path (lane w520-s1a)
        call[].dst = MemberMatrix(Int(slot[].record.unsafe_ptr()), 1, len(slot[].record))
    elif block == XL_MEMBER_BLOCK_COEF_PATH:
        # Lars / LassoLars coef_path_: features x steps (lane w520-s1a)
        var steps = len(slot[].path) // max(slot[].features, 1)
        call[].dst = MemberMatrix(Int(slot[].path.unsafe_ptr()), slot[].features, steps)
    elif block == XL_MEMBER_BLOCK_DUAL_GAP:
        call[].dst = MemberMatrix(Int(slot[].gap.unsafe_ptr()), 1, 1, MEMBER_F64)
    elif block == XL_MEMBER_BLOCK_ALPHAS:
        call[].dst = MemberMatrix(Int(slot[].record.unsafe_ptr()), Int(slot[].params[9]), Int(slot[].params[7]))
    elif block == XL_MEMBER_BLOCK_MSE_PATH:
        call[].dst = MemberMatrix(Int(slot[].path.unsafe_ptr()), Int(slot[].params[9]) * Int(slot[].params[7]),
            slot[].cv_folds)
    elif block == XL_MEMBER_BLOCK_THRESHOLDS:
        call[].dst = MemberMatrix(Int(slot[].record.unsafe_ptr()), 2, len(slot[].record) // 2)
    elif block == MEMBER_BLOCK_COEF and slot[].outputs > 1:
        # RidgeCV of several targets (lane w708): coef_, targets x features
        call[].dst = MemberMatrix(Int(slot[].path.unsafe_ptr()), slot[].outputs, slot[].features)
    elif block == MEMBER_BLOCK_COEF:
        call[].dst = MemberMatrix(Int(slot[].block.unsafe_ptr()), 1, slot[].features)
    elif block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block != 0 and block == family and family == XL_MEMBER_BLOCK_OUTLIERS:
        if (call[].flags & MEMBER_EXPORT_BYTES) != 0:
            # the fit's own flag bytes (the public PACK reads each once; no
            # int32 words are made, as the old door made none)
            call[].dst = MemberMatrix(Int(slot[].flags.unsafe_ptr()), 1, len(slot[].flags), MEMBER_U8)
        else:
            _outlier_words(slot)
            call[].dst = MemberMatrix(Int(slot[].outliers.unsafe_ptr()), 1, len(slot[].outliers), MEMBER_I32)
    elif block != 0 and block == family and family == XL_MEMBER_BLOCK_CV_RESULTS:
        # RidgeCV cv_results_ (n_samples, n_alphas), or n_samples rows of T x A words (its extents by name, the shape
        # block `_ridge_cv_view` answers): the record's words sample-major, A = the construction's alpha count (word 4)
        var a_n = max(Int(slot[].params[4]) * slot[].outputs, 1)
        call[].dst = MemberMatrix(Int(slot[].record.unsafe_ptr()), len(slot[].record) // a_n, a_n)
    elif block != 0 and block == family and family == XL_MEMBER_BLOCK_LAMBDA:
        call[].dst = MemberMatrix(Int(slot[].record.unsafe_ptr()), 1, len(slot[].record))
    elif block != 0 and block == family and family == XL_MEMBER_BLOCK_ACTIVE:
        call[].dst = MemberMatrix(Int(slot[].active.unsafe_ptr()), 1, len(slot[].active), MEMBER_I32)
    elif block == XL_MEMBER_BLOCK_X_OFFSET:
        call[].dst = MemberMatrix(Int(slot[].offset.unsafe_ptr()), 1, len(slot[].offset))
    elif block == XL_MEMBER_BLOCK_SIGMA:
        call[].dst = MemberMatrix(Int(slot[].sigma.unsafe_ptr()), slot[].dk, slot[].dk)
    elif block == XL_MEMBER_BLOCK_FACTOR:
        call[].dst = MemberMatrix(Int(slot[].factor.unsafe_ptr()), slot[].features + 1, slot[].features)
    elif block == XL_MEMBER_BLOCK_SCORES and _posterior_kind(_kind(slot)):
        call[].dst = MemberMatrix(Int(slot[].path.unsafe_ptr()), 1, len(slot[].path))  # scores_ (lane w520-s1a)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: this " + _name(slot) + " member state holds no fitted block " + String(block))
    call[].block = block
    call[].out_cols = count


def _training_record_block(slot: _SlotP, block: Int) -> Bool:
    """The fit's own record blocks the SAVE walk carries (`_held_blocks`): HuberRegressor's outliers_, Lars /
    LassoLars active_, RidgeCV's cv_results_, LassoCV / ElasticNetCV alphas_ and mse_path_. Lane SFIX-RESTORE:
    before, the import refused each, so the walk of such a fitted state never restored."""
    var kind = _kind(slot)
    if block == XL_MEMBER_BLOCK_OUTLIERS:
        return kind == XL_MEMBER_HUBER
    if block == XL_MEMBER_BLOCK_ACTIVE:
        return _lars(kind)
    if block == XL_MEMBER_BLOCK_CV_RESULTS:
        return kind == XL_MEMBER_RIDGE_CV
    if block == XL_MEMBER_BLOCK_MSE_PATH:
        return _enetcv(kind) or _lars_cv(kind)  # lane w550-a3: LarsCV / LassoLarsCV mse_path_
    if block == XL_MEMBER_BLOCK_DUAL_GAP:
        return _enetcv(kind)
    if block == XL_MEMBER_BLOCK_CV_ALPHAS:
        return _lars_cv(kind)  # lane w550-a3
    if block == XL_MEMBER_BLOCK_CRITERION:
        return kind == XL_MEMBER_LASSO_LARS_IC  # lane w550-a3
    if block == XL_MEMBER_BLOCK_ALPHAS:
        return _enetcv(kind) or _lars(kind) or kind == XL_MEMBER_LASSO_LARS_IC
    if block == XL_MEMBER_BLOCK_COEF_PATH:
        return _lars(kind)  # lane w520-s1a
    if block == XL_MEMBER_BLOCK_SCORES:
        return _posterior_kind(kind)  # BayesianRidge / ARDRegression scores_ (lane w520-s1a)
    return False


def _import_training_record(slot: _SlotP, call: _CallP) raises:
    """One `_training_record_block` in, as `_export` gave it (int32 outliers_ / active_, float32 the rest); the state
    then answers it as the fitted one did (`_family_block`, `_held_blocks`). Once per RESTORE block."""
    var block = call[].block
    var count = call[].x.rows * call[].x.cols
    slot[].fitted = False
    if block == XL_MEMBER_BLOCK_OUTLIERS or block == XL_MEMBER_BLOCK_ACTIVE:
        if count > 0 and not call[].x.dense_host(MEMBER_I32):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + _name(slot) + " block " + String(block) + " is dense host int32 words")
        var words = List[Int32](length=count, fill=0)
        if count > 0:
            unsafe_memcpy(dest=words.unsafe_ptr(), src=_I32P(unsafe_from_address=call[].x.data), count=count)
        if block == XL_MEMBER_BLOCK_OUTLIERS:
            # the fit keeps the flags as bytes (`flags`) and makes the int32 words once (`_outlier_words`)
            # (the inverse of `_outlier_words`, rows split across the host's workers the same way)
            slot[].flags = List[UInt8](length=count, fill=0)
            if count > 0:
                var tasks = host_predict_task_count_work(count, count)
                var chunk = host_predict_chunk(count, tasks)
                var source = _I32P(unsafe_from_address=Int(words.unsafe_ptr()))
                var target = _U8P(unsafe_from_address=Int(slot[].flags.unsafe_ptr()))

                def task(worker: Int) {imm chunk, imm source, imm target, imm count}:
                    var begin = worker * chunk
                    var end = min(begin + chunk, count)
                    for r in range(begin, end):
                        target[unsafe_offset=r] = UInt8(1) if source[unsafe_offset=r] != 0 else UInt8(0)

                host_parallelize(task, tasks)
            slot[].outliers = words^
        else:
            slot[].active = words^
            slot[].trained = True
        return
    if block == XL_MEMBER_BLOCK_DUAL_GAP:
        # LassoCV / ElasticNetCV dual_gap_ (lane w520-s1a): one host float64 word, as `_export` gives it
        if count != 1 or not call[].x.dense_host(MEMBER_F64):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + _name(slot) + " dual_gap_ block is 1 host float64 word")
        slot[].gap = [_F64P(unsafe_from_address=call[].x.data)[unsafe_offset=0]]
        return
    if block == XL_MEMBER_BLOCK_CV_ALPHAS or block == XL_MEMBER_BLOCK_CRITERION:
        # lane w550-a3: LarsCV / LassoLarsCV cv_alphas_, LassoLarsIC criterion_: host float64 words, as `_export` gives
        if count > 0 and not call[].x.dense_host(MEMBER_F64):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + _name(slot) + " block " + String(block) + " is dense host float64 words")
        slot[].extra = List[Float64](length=count, fill=0.0)
        if count > 0:
            unsafe_memcpy(dest=slot[].extra.unsafe_ptr(), src=_F64P(unsafe_from_address=call[].x.data), count=count)
        return
    _dense(call[].x, "a fitted block", _name(slot))
    var values = List[Float32](length=count, fill=0.0)
    if count > 0:
        unsafe_memcpy(dest=values.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
    if block == XL_MEMBER_BLOCK_COEF_PATH or block == XL_MEMBER_BLOCK_SCORES:
        # Lars / LassoLars coef_path_ (features x steps), BayesianRidge / ARDRegression scores_ (lane w520-s1a)
        slot[].path = values^
        return
    if block == XL_MEMBER_BLOCK_MSE_PATH and _lars_cv(_kind(slot)):
        # lane w550-a3: LarsCV / LassoLarsCV mse_path_ (grid x splits; `path` holds coef_path_)
        slot[].paths = values^
        slot[].cv_folds = call[].x.cols
        return
    if block == XL_MEMBER_BLOCK_MSE_PATH:
        slot[].path = values^
        slot[].cv_folds = call[].x.cols
        slot[].trained = True
    else:
        # cv_results_ (RidgeCV) or alphas_ (LassoCV / ElasticNetCV; Lars / LassoLars, whose `trained` is its active_)
        slot[].record = values^
        if block == XL_MEMBER_BLOCK_ALPHAS and _enetcv(_kind(slot)):
            slot[].trained = True


def _isotonic_import(slot: _SlotP, call: _CallP) raises:
    """IsotonicRegression: SCALARS and THRESHOLDS (2 x knots), then DONE."""
    var estimator = _name(slot)
    if call[].block == XL_MEMBER_BLOCK_THRESHOLDS:
        _dense(call[].x, "a fitted block", estimator)
        if call[].x.rows != 2:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the IsotonicRegression thresholds block is 2 x knots float32 words")
        var count = 2 * call[].x.cols
        slot[].fitted = False
        slot[].record = List[Float32](length=count, fill=0.0)
        unsafe_memcpy(dest=slot[].record.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
    elif call[].block == MEMBER_BLOCK_SCALARS:
        if not call[].x.dense_host(MEMBER_F64) or call[].x.rows * call[].x.cols != 3:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the IsotonicRegression scalars block is 3 host float64 words")
        slot[].fitted = False
        slot[].scalars = List[Float64](length=3, fill=0.0)
        unsafe_memcpy(dest=slot[].scalars.unsafe_ptr(), src=_F64P(unsafe_from_address=call[].x.data), count=3)
    elif call[].block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an IsotonicRegression member imports no fitted block " + String(call[].block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].scalars) != 3 or len(slot[].record) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted IsotonicRegression state needs its scalars and thresholds blocks")
    slot[].features = 1
    slot[].fitted = True


def _ridge_cv_import(slot: _SlotP, call: _CallP) raises -> Bool:
    """RidgeCV of T > 1 targets (lane w708): its COEF (T x features float32) and SCALARS (T + 2 or 3 T float64 words,
    `_ridge_cv_scalars`), and the completion that builds the decision block. False: a one-target state's block (or
    another block, or a completion of one), which `_import` takes as before. COEF names T, so it comes first, as the
    SAVE walk gives it. Once per RESTORE block."""
    var block = call[].block
    var done = (call[].flags & MEMBER_IMPORT_DONE) != 0
    if block == MEMBER_BLOCK_COEF:
        if call[].x.rows < 2:
            return False
        _dense(call[].x, "a fitted block", _name(slot))
        var count = call[].x.rows * call[].x.cols
        slot[].fitted = False
        slot[].outputs = call[].x.rows
        slot[].features = call[].x.cols
        slot[].path = List[Float32](length=count, fill=0.0)
        if count > 0:
            unsafe_memcpy(dest=slot[].path.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
    elif slot[].outputs < 2:
        return False
    elif block == MEMBER_BLOCK_SCALARS:
        var count = call[].x.rows * call[].x.cols
        var t_n = slot[].outputs
        if not call[].x.dense_host(MEMBER_F64) or (count != t_n + 2 and count != 3 * t_n):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the RidgeCV scalars block of " + String(t_n) + " targets is " + String(t_n + 2)
                + " or " + String(3 * t_n) + " host float64 words")
        slot[].fitted = False
        slot[].scalars = List[Float64](length=count, fill=0.0)
        unsafe_memcpy(dest=slot[].scalars.unsafe_ptr(), src=_F64P(unsafe_from_address=call[].x.data), count=count)
    elif _training_record_block(slot, block):
        _import_training_record(slot, call)
    elif block != 0 or not done:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a RidgeCV member imports no fitted block " + String(block))
    if not done:
        return True
    var t_n = slot[].outputs
    var d = slot[].features
    if len(slot[].path) != t_n * d or d == 0 or (len(slot[].scalars) != t_n + 2 and len(slot[].scalars) != 3 * t_n):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted RidgeCV state needs its coefficient and scalars blocks")
    var intercepts = List[Float32](length=t_n, fill=0.0)
    for t in range(t_n):  # small-loop(the targets' intercepts)
        intercepts[t] = Float32(slot[].scalars[t])
    slot[].block = List[Float32](length=t_n * (d + 1), fill=0.0)
    xl_run_block(Int(slot[].block.unsafe_ptr()), Int(slot[].path.unsafe_ptr()), Int(intercepts.unsafe_ptr()), t_n, d)
    _ = len(intercepts)  # read through its address above
    slot[].fitted = True
    return True


def _import(slot: _SlotP, call: _CallP) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state."""
    if _kind(slot) == XL_MEMBER_ISOTONIC:
        _isotonic_import(slot, call)
        return
    var scalar_count = xl_member_scalar_count(_kind(slot))
    if _kind(slot) == XL_MEMBER_RIDGE_CV and _ridge_cv_import(slot, call):
        return  # RidgeCV of several targets (lane w708)
    if call[].block == MEMBER_BLOCK_COEF:
        _dense(call[].x, "a fitted block", _name(slot))
        slot[].outputs = 1
        var count = call[].x.rows * call[].x.cols
        var words = List[Float32](length=count + 1, fill=0.0)
        unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
        slot[].fitted = False
        slot[].features = count
        slot[].block = words^
    elif call[].block == MEMBER_BLOCK_SCALARS:
        var count = call[].x.rows * call[].x.cols
        # (a RidgeCV of one target fitted with alpha_per_target holds a fourth word: `_ridge_cv_scalars`)
        if not call[].x.dense_host(MEMBER_F64) or (count != scalar_count and not (
                count == 4 and _kind(slot) == XL_MEMBER_RIDGE_CV)):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + _name(slot) + " scalars block is " + String(scalar_count)
                + " host float64 words")
        var source = _F64P(unsafe_from_address=call[].x.data)
        slot[].fitted = False
        slot[].scalars = List[Float64](length=count, fill=0.0)
        unsafe_memcpy(dest=slot[].scalars.unsafe_ptr(), src=source, count=count)
    elif _posterior_kind(_kind(slot)) and (call[].block == XL_MEMBER_BLOCK_X_OFFSET
            or (_kind(slot) == XL_MEMBER_ARD and (call[].block == XL_MEMBER_BLOCK_SIGMA
                or call[].block == XL_MEMBER_BLOCK_LAMBDA))
            or (_kind(slot) == XL_MEMBER_BAYES and call[].block == XL_MEMBER_BLOCK_FACTOR)):
        # the posterior a predict_std reads (lane mf-iterimp2), and ARD's lambda_
        # (its kept columns); optional: a state without them predicts only
        _dense(call[].x, "a fitted block", _name(slot))
        var count = call[].x.rows * call[].x.cols
        var words = List[Float32](length=count, fill=0.0)
        if count > 0:
            unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
        slot[].fitted = False
        if call[].block == XL_MEMBER_BLOCK_SIGMA:
            if call[].x.rows != call[].x.cols:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + _name(slot) + " sigma block is dk x dk float32 words")
            slot[].sigma = words^
            slot[].dk = call[].x.rows
        elif call[].block == XL_MEMBER_BLOCK_X_OFFSET:
            slot[].offset = words^
        elif call[].block == XL_MEMBER_BLOCK_FACTOR:
            if call[].x.rows != call[].x.cols + 1:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + _name(slot) + " factor block is (d + 1) x d float32 words")
            slot[].factor = words^
            slot[].bayes_sigma = List[Float32]()  # lane lack-b2: re-formed from this factor on its next read
            slot[].dk = call[].x.cols
        else:
            slot[].record = words^
    elif _training_record_block(slot, call[].block):
        _import_training_record(slot, call)
    elif call[].block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(slot) + " member imports no fitted block " + String(call[].block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].block) == 0 or (len(slot[].scalars) != scalar_count and not (
            len(slot[].scalars) == 4 and _kind(slot) == XL_MEMBER_RIDGE_CV)):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + _name(slot) + " state needs its coefficient and scalars blocks")
    slot[].block[slot[].features] = Float32(slot[].scalars[0])
    _ard_kept(slot)
    slot[].fitted = True


# ------------------------------------------------------------- classifiers


def _keep_classes(slot: _SlotP, var record: List[Float32], outputs: Int, d: Int, classes: Int):
    """Hold the fit's [coef (T x d) | intercept (T)] words (the words the
    public coef_ / intercept_ views publish) and build the decision block (T
    rows of [coef | intercept]) from them once (`_cls_block`)."""
    slot[].block = List[Float32](length=outputs * (d + 1), fill=0.0)
    xl_run_block(Int(slot[].block.unsafe_ptr()), Int(record.unsafe_ptr()), Int(record.unsafe_ptr()) + 4 * outputs * d,
        outputs, d)
    slot[].record = record^
    slot[].outputs = outputs
    slot[].features = d
    slot[].classes = classes


#: RidgeClassifier's `positive`, `max_iter` and `tol`: its FIT option words (core/schema/xlinear.json; lane w708)
comptime _FIT_OPTION_POSITIVE = 0
comptime _FIT_OPTION_MAX_ITER = 1
comptime _FIT_OPTION_TOL = 2
#: its `solver` (glm/ridge_named_run.mojo RIDGE_SOLVER_*): 0 the solve of 'auto', 'cholesky' and 'lbfgs', or one of the three
#: named solvers
comptime _FIT_OPTION_CLS_SOLVER = 3
#: its solver_ codes (SCALARS word 0; core/schema/xlinear.json text_codes): a state without the block is 'cholesky''s
comptime _CLS_SOLVER_LBFGS = 1.0
comptime _CLS_SOLVER_SVD = 2.0
comptime _CLS_SOLVER_LSQR = 3.0
comptime _CLS_SOLVER_SPARSE_CG = 4.0
comptime _CLS_SOLVER_SAG = 5.0
comptime _CLS_SOLVER_SAGA = 6.0
#: its random_state (0: None), the row order of 'sag' and 'saga'
comptime _FIT_OPTION_CLS_SEED = 4


def _cls_solver_word(solver: Int) -> Float64:
    """solver_'s code of a named solver (glm/ridge_named_run.mojo RIDGE_SOLVER_*). Once a fit."""
    if solver == RIDGE_SOLVER_SVD:
        return _CLS_SOLVER_SVD
    if solver == RIDGE_SOLVER_LSQR:
        return _CLS_SOLVER_LSQR
    if solver == RIDGE_SOLVER_SAG:
        return _CLS_SOLVER_SAG
    return _CLS_SOLVER_SAGA if solver == RIDGE_SOLVER_SAGA else _CLS_SOLVER_SPARSE_CG


def _coded_there(route: DeviceRoute, codes: MemberMatrix, n: Int, k: Int, outputs: Int,
                 mut held: List[MemberLeft]) raises -> Int:
    """RidgeClassifier's -1 / 1 targets of the n class codes in a slot (`codes`: the word view `member_handoff_enter`
    left), made where they lie (lane w1090h): n x `outputs` float32 words, row-major, in a slot `held` owns; the word an
    entry reads it by. A target is one launch over the codes (each row its class's word of a table of -1 and 1:
    core/member_device_io.mojo `member_handoff_class_weight_rows`, with no weights), and of several targets each is then
    placed as its column of the block (`member_handoff_columns`). Nothing of y comes home. The loop is over the classes,
    once a fit: a launch, and with three classes or more a placement, each."""
    var block = 0
    if outputs > 1:
        block = member_left_keep(held, member_handoff_new(route, n, outputs))
    var first: List[Int32] = [Int32(0)]
    var table = List[Float32](length=max(k, 2), fill=Float32(-1))  # one a fit, the class's own word turned
    for t in range(outputs):  # driver-loop: over the classes
        if t > 0:
            table[t - 1] = Float32(-1)
        table[1 if outputs == 1 else t] = Float32(1)
        var column = member_handoff_class_weight_rows(route, codes, table, -1)
        if outputs == 1:
            return member_left_keep(held, column^)
        var own = MemberLeft(column^)
        member_handoff_columns(route, own.slot.view(), first, member_word_view(block, n, outputs), t, 1.0)
        _ = own^  # (freed here: the placement waited)
    return block


def _cls_named(slot: _SlotP, call: _CallP, p: List[Float64], n: Int, d: Int, k: Int, outputs: Int, solver: Int,
               mut held: List[MemberLeft]) raises:
    """RidgeClassifier by the solver the caller names, 'svd', 'lsqr' or 'sparse_cg': Ridge's own body
    (glm/ridge_named_run.mojo) on the classes coded -1 and 1, one target a class (one target for two classes, the second
    class's), with the sample weights times the class weights, as scikit-learn's `_RidgeClassifierMixin`. X, the codes and
    the weights in device slots (lane w1090h; a fold's X is THE FOLD X WORD, a session's y and weights `_there`): each
    solver reads them where they lie (`ridge_named_there`: the coded targets are made on the device, `_coded_there`, the
    row weights by the class step's slot form; 'lsqr' since lane w1090i); on a route whose table keeps no matrix on the
    device they come home, once and counted, and the fit says so (MEMBER_NOTICE_RIDGE_HOME). `held`: as
    `_fit`'s. Only a fit that names one of the three comes here."""
    var estimator = _name(slot)
    var route = ridge_named_route()
    var home = False
    if call[].x.data < 0 or _there(call):
        home = not ridge_named_there(solver, route)
    var y_home = List[Float32]()
    var w_home = List[Float32]()
    if home:
        # (after these two `_there(call)` is False: every statement below reads host words)
        member_y_home(call, y_home)
        member_w_home(call, w_home)
    var weights = List[Float32]()
    var weights_at = _cls_row_weights(call, p, 3, n, k, estimator, weights, held)
    var x = call[].x.data
    var x_rows = List[Float32]()
    if x < 0 and home:
        x_rows = List[Float32](unsafe_uninit_length=n * d)
        x = Int(x_rows.unsafe_ptr())
        var dst: List[Int] = [x]
        var words: List[Int] = [fold_x_slot(call[].x.data), n * d]
        _ = xp_transport_call(member_fold_store(call), XP_DEV_READ, dst, words)
    if (call[].flags & MEMBER_X_UNTESTED) != 0:
        if x < 0:
            if not member_handoff_finite(call[].route, member_word_view(x, n, d)):
                door_rows_refuse(1, 0, estimator, n)
        elif not host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=x), n * d):
            door_rows_refuse(1, 0, estimator, n)
    var coded = List[Float32]()
    var coded_at = 0
    if call[].y.data < 0:
        coded_at = _coded_there(call[].route, call[].y, n, k, outputs, held)
    else:
        coded = List[Float32](unsafe_uninit_length=n * outputs)
        coded_at = Int(coded.unsafe_ptr())
        var codes = _I32P(unsafe_from_address=call[].y.data)
        var target = _F32P(unsafe_from_address=coded_at)
        var tasks = host_predict_task_count_work(n, n * outputs)
        var chunk = host_predict_chunk(n, tasks)

        def code_rows(task: Int) {imm chunk, imm n, imm outputs, imm codes, imm target}:
            for i in range(task * chunk, min((task + 1) * chunk, n)):  # this task's rows
                var c = Int(codes[unsafe_offset=i])
                for t in range(outputs):
                    target[unsafe_offset=i * outputs + t] = Float32(1) if c == (1 if outputs == 1 else t) else Float32(-1)

        host_parallelize(code_rows, tasks)
    slot[].forget()
    var record = List[Float32](length=outputs * d + outputs, fill=0.0)
    var mean = List[Float32](length=d, fill=0.0)
    var intercepts = List[Float64](length=outputs, fill=0.0)
    var iterations = List[Float64]()
    var request = LinearFitRequest(x, coded_at, weights_at, Int(record.unsafe_ptr()), Int(mean.unsafe_ptr()), n, d,
        p[1] != 0.0, p[2])
    var given_iter = fit_option(call, _FIT_OPTION_MAX_ITER)
    var singular = List[Float32]()  # 'svd''s own singular values, which a RidgeClassifier does not serve
    var most = Int(min(given_iter, 2147483647.0)) if given_iter > 0.0 else 0
    ridge_named_run(solver, route, request, outputs, Int(intercepts.unsafe_ptr()), most, fit_option(call, _FIT_OPTION_TOL),
                    iterations, singular, Int(fit_option(call, _FIT_OPTION_CLS_SEED)))
    if ridge_steps_cut(solver, iterations, most):
        member_notice_add(slot[].notices, MEMBER_NOTICE_SAG_MAX_ITER, 0.0, 0.0)
    _ = len(x_rows)  # read through their addresses above
    _ = len(coded)
    _ = len(weights)
    _ = len(mean)
    _ = len(y_home)
    _ = len(w_home)
    if home:
        member_notice_add(slot[].notices, MEMBER_NOTICE_RIDGE_HOME, Float64(RIDGE_HOME_CLASSIFIER), Float64(solver))
    for t in range(outputs):  # small-loop(the classes' intercepts)
        record[outputs * d + t] = Float32(intercepts[t])
    _keep_classes(slot, record^, outputs, d, k)
    # solver_, then the iterations of each target by 'lsqr', 'sag' and 'saga' (n_iter_)
    slot[].scalars = [_cls_solver_word(solver)]
    for t in range(len(iterations)):  # small-loop(the targets' iterations)
        slot[].scalars.append(iterations[t])
    slot[].trained = True
    slot[].fitted = True


def _cls_fit(slot: _SlotP, call: _CallP, mut held: List[MemberLeft]) raises:
    """A classifier's fit. `held`: as `_fit`'s."""
    var estimator = _name(slot)
    _whole(call, estimator)
    _dense(call[].x, "X", estimator)
    var n = call[].x.rows
    if call[].fit_output != 0:
        member_unsupported(estimator, call[].fit_output)
    var d = call[].x.cols
    var k = call[].classes
    _codes_view(call[].y, n, "y", estimator)
    if k < 2:
        raise Error("mojolearn " + estimator + ": y has one class")
    var outputs = 1 if k == 2 else k
    linear_index_bounds(estimator, n, d + 1, outputs)
    if _kind(slot) == XL_MEMBER_LOGISTIC_CV:
        var words = slot[].params.copy()
        slot[].forget()
        _logcv_fit(slot, call, words, n, d, k, outputs, held)
        return
    if _kind(slot) == XL_MEMBER_RIDGE_CLASSIFIER_CV:
        # lane w550-a3: the alpha chosen by RidgeCV's leave-one-out body or the cv's accuracy, then this body
        _rccv_fit(slot, call, n, d, k, outputs, held)
        return
    var p = slot[].params.copy()
    var solver = Int(fit_option(call, _FIT_OPTION_CLS_SOLVER))
    if ridge_solver_named(solver):
        _cls_named(slot, call, p, n, d, k, outputs, solver, held)
        return
    var one: List[Float64] = [p[2]]
    var no_loo = List[Float32]()
    var no_score = 0.0
    # positive, max_iter and tol (lane w708): the FIT option words 0 to 2, read once per fit; the last two only with
    # the first. No cap: the unconstrained solve
    var cap = 0
    var given_iter = 0.0
    var tol = 0.0
    if history_asked(call, _FIT_OPTION_POSITIVE):
        given_iter = fit_option(call, _FIT_OPTION_MAX_ITER)
        tol = fit_option(call, _FIT_OPTION_TOL)
        cap = ridge_positive_cap(given_iter)
    _ = _cls_ridge(slot, call, p, 3, one, n, d, k, outputs, RIDGE_LOO_NONE, no_loo, no_score, held, cap, tol)
    if cap > 0:
        # solver_ 'lbfgs' (SCALARS, `_cls_export`), and scikit-learn's warning when max_iter cut the solve
        slot[].scalars = [_CLS_SOLVER_LBFGS]
        if no_score != 0.0:
            member_notice_add(slot[].notices, MEMBER_NOTICE_RIDGE_POSITIVE_CUT, given_iter, tol)


def _cls_ridge(slot: _SlotP, call: _CallP, p: List[Float64], cw_at: Int, alphas: List[Float64], n: Int, d: Int,
               k: Int, outputs: Int, loo_word: Int, mut loo: List[Float32],
               mut score: Float64, mut held: List[MemberLeft], cap: Int = 0, tol: Float64 = 0.0,
               kept: Int = 0) raises -> Int:
    """RidgeClassifier's fit (its {-1, 1} coding of the codes, ALGO_RIDGE over the T targets), its class weights from
    word `cw_at` of the NEW words (RidgeClassifier 3; RidgeClassifierCV 5 + its alphas): the statements `_cls_fit`
    held, moved here by lane w550-a3 so RidgeClassifierCV's refit is this body. One alpha: the fit at it. Several
    (lane w550-a3a, RidgeClassifierCV with cv=None, scikit-learn's _RidgeGCV over the coded Y): ONE fit request,
    whose statistics, one factor per alpha and the leave-one-out of every coded target come from one pass
    (x_linear/ridge.mojo `_loo_rows`), the first least mean error chosen and the fit at it kept. `loo_word`
    (x_linear/ridge_words.mojo): RIDGE_LOO_NONE a plain fit, RIDGE_LOO_SCORE the leave-one-out for one alpha too,
    RIDGE_LOO_KEEP (store_cv_results) also `loo`, every sample's squared error of each target and alpha (n x T x A,
    sample-major); `score` the negated mean (scikit-learn's best_score_) whenever the leave-one-out ran. AUDIT:
    the first form ran one leave-one-out request per coded target, forming the Gram and factoring every alpha T
    times. Returns the chosen alpha's index (0 for one alpha). `cap` > 0 (RidgeClassifier's positive=True, one alpha;
    lane w708): the non-negative fit within `cap` steps at the gradient tolerance `tol`
    (x_linear/ridge_positive.mojo), `score` then 1 when the cap cut it, else 0. `kept` (lane w708c; 0: none), with
    RIDGE_LOO_PREDICT on a GPU column: the fold X word of the slot that keeps the predictions, `loo` then holding the A
    mean errors only."""
    var grid = len(alphas)
    var estimator = _name(slot)
    var joined = List[Float32]()
    var has_sw = 0
    var mode = member_cw_mode(p, cw_at)
    var class_weight = List[Float32]()
    var prep = XlClassPrepRequest(False, 0, 0, 0, 0, n, k, False, False)
    var y = 0
    if _there(call):
        # (lane w1090f) the codes or the sample weights in a slot: the row weights of the class step made there, then
        # [codes | row weights] laid out there; the class step below is then already done (`prep` stays inactive)
        var no_rows = List[Float32]()
        var rows_at = _cls_row_weights(call, p, cw_at, n, k, estimator, no_rows, held)
        y = fw_placed(call[].route, call[].y.data, n, held)
        if rows_at != 0:
            var laid = MemberBlockParts()
            laid.words_at(y, n)
            laid.words_at(rows_at, n)
            y = fw_block(call[].route, laid, held)
            has_sw = 1
    elif (call[].flags & MEMBER_CW_GIVEN) != 0:
        # MEMBER_CW_GIVEN: a class_weight dict's values by fitted class, read
        # where they lie (no copy); the codes' 32-bit words, then the n row
        # weights the class step writes in RUN, as `xl_fit_ridge_classifier_unpack`.
        if not call[].y_given.dense_host(MEMBER_F32) or call[].y_given.rows * call[].y_given.cols != k:
            raise Error("TypeError: a " + estimator + " member reads the given class weights as " + String(k)
                + " host float32 words")
        var given_sw = 0
        if call[].weights.rows > 0:
            member_weight_rows(call[].weights, n, estimator)
            given_sw = call[].weights.data
        # Unfilled, as the door's `admitted_storage_native` targets: the codes
        # are copied in and the class step writes the n row weights in RUN.
        joined = List[Float32](unsafe_uninit_length=max(2 * n, 1))
        unsafe_memcpy(dest=joined.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].y.data), count=n)
        prep = XlClassPrepRequest(True, call[].y.data, given_sw, call[].y_given.data, Int(joined.unsafe_ptr()) + 4 * n,
            n, k, False, False)
        y = Int(joined.unsafe_ptr())
        has_sw = 1
    elif mode == MEMBER_CW_NONE:
        # `_ridge_run(..., codes_mode=True)`: the codes' 32-bit words, then the weights
        y = _targets(call, _kind(slot), n, estimator, joined, has_sw, held)
    else:
        # class_weight (lane mf-adm3), as `xl_fit_ridge_classifier_unpack`:
        # the codes' 32-bit words, then the n row weights the class step
        # writes in RUN (sample_weight x the class weights; 'balanced' from
        # the unweighted counts), checked as the weight admission checks
        # them (`xl_class_fit_run`).
        var sw = 0
        if call[].weights.rows > 0:
            member_weight_rows(call[].weights, n, estimator)
            sw = call[].weights.data
        # Unfilled (as above): the codes copied in, the row weights written by the class step.
        joined = List[Float32](unsafe_uninit_length=max(2 * n, 1))
        unsafe_memcpy(dest=joined.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].y.data), count=n)
        var balanced = mode == MEMBER_CW_BALANCED
        class_weight = List[Float32](length=k, fill=1.0)
        if not balanced:
            class_weight = member_cw_table_f32(p, cw_at, k, "class_weight contains labels absent from y")
        prep = XlClassPrepRequest(True, call[].y.data, sw, Int(class_weight.unsafe_ptr()),
            Int(joined.unsafe_ptr()) + 4 * n, n, k, balanced, False)
        y = Int(joined.unsafe_ptr())
        has_sw = 1
    slot[].forget()
    var store = loo_word == RIDGE_LOO_KEEP or loo_word == RIDGE_LOO_PREDICT
    var ip: List[Int] = [outputs, 1 if p[1] != 0.0 else 0, grid, has_sw, 1, loo_word]
    var fp = alphas.copy()
    if cap > 0:
        ip.append(0)  # RIDGE_IP_PER_TARGET
        ip.append(1)  # RIDGE_IP_POSITIVE
        ip.append(cap)  # RIDGE_IP_MAX_ITER
        fp.append(tol)
    # [coef T*d | intercept T | alpha | best_score | A mean errors | status], then with store_cv_results every
    # sample's error of every coded target and alpha, n x T x A (x_linear/ridge.mojo `ridge_cv_at`)
    var head = outputs * d + outputs
    var n_out = head + 3 + grid + (n * outputs * grid if store and kept == 0 else 0)
    # the host column's work words: a plain fit's; the leave-one-out's terms of T targets and their solves when the
    # leave-one-out runs (several alphas, or RidgeClassifierCV's cv=None at one alpha)
    var loo_runs = grid > 1 or loo_word != RIDGE_LOO_NONE
    var n_fw = (3 * d * d + 3 * d + outputs + d * outputs + 2 * n) if not loo_runs else (
        3 * d * d + 3 * d + outputs + 2 * d * outputs + 2 * n * outputs)
    var result = List[Float32](length=n_out, fill=0.0)
    var request = XlFitRequest(call[].route.entry.call, ALGO_RIDGE, call[].x.data, n * d, n, d, y,
        n * (1 + has_sw), ip^, fp^, n_out, n_fw, 1, Int(result.unsafe_ptr()))
    request.kept = kept
    xl_class_fit_run(request, prep)
    _ = joined^
    _ = class_weight^
    # status 2: X'X + alpha I does not factor even in float-float
    if result[head + 2 + grid] == 2.0:
        raise Error("mojolearn " + estimator + ": X'X + alpha I is singular even in float-float (alpha="
            + String(Float64(result[head])) + "); rescale X or use a larger alpha")
    var best = 0
    if loo_runs:
        # the fit's own choice (DEVIATION 5005, the first least mean error) read back from its error words
        for a in range(1, grid):  # small-loop(the alpha grid's mean errors)
            if result[head + 2 + a] < result[head + 2 + best]:
                best = a
        score = Float64(result[head + 1])
    if store:
        # cv_results_ (n_samples, n_targets, n_alphas), scikit-learn 1.9.1 _RidgeGCV's looe ** 2 of the coded Y: the
        # fit's words after its status, copied once
        var count = n * outputs * grid if kept == 0 else 0
        # RIDGE_LOO_PREDICT (lane w708a): the predictions, then the A mean errors, which say the alphas that have them
        var tail = grid if loo_word == RIDGE_LOO_PREDICT else 0
        loo = List[Float32](length=count + tail, fill=0.0)
        unsafe_memcpy(dest=loo.unsafe_ptr(), src=result.unsafe_ptr().unsafe_offset(head).unsafe_offset(3).unsafe_offset(grid), count=count)
        if tail > 0:
            unsafe_memcpy(dest=loo.unsafe_ptr().unsafe_offset(count), src=result.unsafe_ptr().unsafe_offset(head).unsafe_offset(2), count=tail)
    if cap > 0:
        score = Float64(result[head + 1])  # 1: max_iter cut a target
    var record = List[Float32](length=head, fill=0.0)
    unsafe_memcpy(dest=record.unsafe_ptr(), src=result.unsafe_ptr(), count=head)
    _keep_classes(slot, record^, outputs, d, k)
    slot[].trained = True
    slot[].fitted = True
    return best


# ------------------------------------------------------------- RidgeClassifierCV (lane w550-a3)
# scikit-learn 1.9.1 sklearn/linear_model/_ridge.py RidgeClassifierCV.fit (:3056) over _BaseRidgeCV.fit: the class weights
# folded into the sample weights once (compute_sample_weight), the {-1, 1} coding of the labels (one column for two
# classes, one per class otherwise); cv=None: the efficient leave-one-out of _RidgeGCV, the mean squared error over the
# samples and the targets (scoring None), one alpha for every target; any other cv: GridSearchCV over RidgeClassifier
# with its accuracy (StratifiedKFold for an int cv, as check_cv makes for a classifier). Then RidgeClassifier at alpha_
# (`_cls_ridge`). The bodies: RidgeClassifier's solve (ALGO_RIDGE over the T coded targets; with cv=None ONE request
# over the alpha grid, whose leave-one-out covers every coded target from one factor per alpha and whose fit at the
# chosen alpha is the model, as _RidgeGCV's), and for a cv the count of correct codes of each split and alpha on the
# route's column (XL_OP_HITS: the decision, the codes and an integer count, no host row loop), each split's rows taken
# on the device on a GPU column (`_CvRows`). AUDIT (lane w550-a3a): the first form ran one leave-one-out request per
# coded target, then refitted, and downloaded every split's predicted codes to count them on the host.
# Words: [1] fit_intercept, [2] store_cv_results, [3] cv (0 None, > 0 an int, < 0 minus a splitter spec's handle), [4]
# A, [5 ..] the A alphas, then the class-weight tail (core/member_class_weight.mojo) from word 5 + A.


def _cls_row_weights(call: _CallP, p: List[Float64], cw_at: Int, n: Int, k: Int, estimator: String,
                     mut weights: List[Float32], mut held: List[MemberLeft]) raises -> Int:
    """The address of the n row weights RidgeClassifier's fit reads (the sample weights times the class weights;
    'balanced' from the class counts), made by the class step of this column (XL_OP_CLASS_PREP) into `weights`; the
    sample weights' own address without class weights; 0 (no weights) when there is neither. Of a fit handed its codes or
    its weights in a slot (`_there`; lane w1090f): a slot's word, the class step's own slot one `held` owns. Once per
    fit."""
    var mode = member_cw_mode(p, cw_at)
    var there = _there(call)
    var sw = 0
    if call[].weights.rows > 0:
        member_weight_rows(call[].weights, n, estimator)
        sw = call[].weights.data
    var given = (call[].flags & MEMBER_CW_GIVEN) != 0
    if mode == MEMBER_CW_NONE and not given:
        return fw_placed(call[].route, sw, n, held) if (there and sw != 0) else sw
    var rows_at = 0
    if there:
        rows_at = member_left_keep(held, member_handoff_new(call[].route, n, 1))
    else:
        weights = List[Float32](length=max(n, 1), fill=0.0)
        rows_at = Int(weights.unsafe_ptr())
    var table = List[Float32](length=max(k, 1), fill=1.0)
    var table_at = Int(table.unsafe_ptr())
    var balanced = mode == MEMBER_CW_BALANCED
    if given:
        if not call[].y_given.dense_host(MEMBER_F32) or call[].y_given.rows * call[].y_given.cols != k:
            raise Error("TypeError: a " + estimator + " member reads the given class weights as " + String(k)
                + " host float32 words")
        table_at = call[].y_given.data
        balanced = False
    elif not balanced:
        table = member_cw_table_f32(p, cw_at, k, "class_weight contains labels absent from y")
        table_at = Int(table.unsafe_ptr())
    var prep = XlClassPrepRequest(True, call[].y.data, sw, table_at, rows_at, n, k, balanced, False)
    _ = xl_class_prep_run(call[].route.entry.call, prep)
    if there:
        fw_weights_check(call[].route, rows_at, n)
    else:
        xl_row_weights_check(rows_at, n)
    _ = len(table)
    return rows_at


def _stratified_sides(codes: Int, n: Int, k: Int, folds: Int) raises -> MselSides:
    """StratifiedKFold(folds) unshuffled over the n int32 class codes (check_cv's splitter for a classifier's int cv):
    the fold of each row by LogisticRegressionCV's stratified fold body (x_linear/logcv.mojo `logcv_fold_ids`, the
    classes in order of first appearance as scikit-learn's), then each fold's test rows and every other row as its
    training rows, in row order. Index bookkeeping, once per fit (serial by nature: each fold's rows are listed in row
    order)."""
    var words = List[Float32](length=max(2 * n, 1), fill=0.0)
    var src = _I32P(unsafe_from_address=codes)
    var counts = List[Int](length=max(k, 1), fill=0)
    for i in range(n):  # the codes as the fold body's float32 labels, and the class counts (index bookkeeping)
        words[i] = Float32(src[unsafe_offset=i])
        var c = Int(src[unsafe_offset=i])
        if c >= 0 and c < k:
            counts[c] += 1
    # scikit-learn's StratifiedKFold refusal: every class smaller than the fold count
    var any_large = False
    for c in range(k):  # driver-loop: over the classes (model structure)
        if counts[c] >= folds:
            any_large = True
    if not any_large:
        raise Error("ValueError: n_splits=" + String(folds) + " cannot be greater than the number of members in each "
            + "class.")
    var ip: List[Int32] = [Int32(0), Int32(0), Int32(k), Int32(0), Int32(folds)]
    logcv_fold_ids(FP(unsafe_from_address=Int(words.unsafe_ptr())), n, IP(unsafe_from_address=Int(ip.unsafe_ptr())))
    var sides = MselSides()
    for f in range(folds):  # driver-loop: over the folds (their row lists)
        var train = List[Int64]()
        var test = List[Int64]()
        for i in range(n):  # index bookkeeping: the rows of fold f, in row order
            if Int(words[n + i]) == f:
                test.append(Int64(i))
            else:
                train.append(Int64(i))
        sides.train.append(train^)
        sides.test.append(test^)
    _ = len(ip)
    return sides^


def _rccv_fit(slot: _SlotP, call: _CallP, n: Int, d: Int, k: Int, outputs: Int, mut held: List[MemberLeft]) raises:
    """RidgeClassifierCV.fit (see the banner): the row weights, the alpha (cv=None: the least mean leave-one-out
    squared error over the samples and the T coded targets, its negative the best_score_; otherwise the best mean
    accuracy over the splits, GridSearchCV's first best), then RidgeClassifier's fit at that alpha."""
    var estimator = _name(slot)
    var p = slot[].params.copy()
    var grid = Int(p[4])
    if grid < 1:
        raise Error("mojolearn " + estimator + ": alphas must be positive")
    var alphas = List[Float64](length=grid, fill=0.0)
    for a in range(grid):  # driver-loop: over the alpha grid
        alphas[a] = p[5 + a]
    _ridge_cv_zero_alpha(slot, call, alphas)
    var cw_at = 5 + grid
    var fi = p[1] != 0.0
    var store = p[2] != 0.0
    var best = 0
    var best_score = 0.0
    var record = List[Float32]()
    # `scoring` (lane w708a): one word read a fit; the core gives the class code of the label 1 with it (`call.value`)
    var code = Int(fit_option(call, _FIT_OPTION_CLS_SCORING))
    if p[3] == 0.0 and (call[].flags & MEMBER_SPLITS_GIVEN) == 0 and code != 0:
        _rccv_scored(slot, call, p, alphas, code, cw_at, n, d, k, outputs, held)
        return
    if p[3] == 0.0 and (call[].flags & MEMBER_SPLITS_GIVEN) == 0:
        # cv=None: ONE RidgeClassifier request over the alpha grid (scikit-learn's _RidgeGCV over the coded Y): its
        # statistics once, one factor per alpha, every coded target's leave-one-out from it, the first least mean error
        # over the samples and the targets chosen and the fit at it kept as the model (`_cls_ridge`)
        best = _cls_ridge(slot, call, p, cw_at, alphas, n, d, k, outputs,
                          RIDGE_LOO_KEEP if store else RIDGE_LOO_SCORE, record, best_score, held)
        slot[].scalars = [alphas[best], best_score]
        if store:
            slot[].path = record^  # cv_results_ (n_samples, n_targets, n_alphas), sample-major
        return
    var weights = List[Float32]()
    var weights_at = _cls_row_weights(call, p, cw_at, n, k, estimator, weights, held)
    # GridSearchCV(RidgeClassifier(alpha), cv): the accuracy of every split and alpha, weighted in a weighted fit (whose
    # sample weights, times the class weights, GridSearchCV hands to the accuracy too), counted on this column; with
    # another `scoring` the scorer's metric
    var scorer = List[XlRidgeScorer]()
    if code > SCORER_ACCURACY:
        scorer.append(XlRidgeScorer(code, call[].route, k, _label_words(call, MEMBER_LABEL_ONE_WORD), estimator))
    _rccv_splits(slot, call, p, alphas, cw_at, weights_at, n, d, k, outputs, fi, scorer, held)
    _ = len(weights)  # read through its address above


def _label_words(call: _CallP, at: Int) -> List[Float64]:
    """The label words of a fit with a `scoring` (core/member_label_one.mojo: the label 1's, then every label as a
    number), its FIT option words from `at` on; a fit given none is on class codes, which are its labels. Read once a
    fit."""
    var words = List[Float64]()
    if (call[].flags & MEMBER_FIT_OPTIONS) != 0:
        for i in range(at, call[].param_count):  # small-loop(the classes)
            words.append(fit_option(call, i))
    if len(words) == 0:
        words.append(2.0)
    return words^


def _rccv_scored(slot: _SlotP, call: _CallP, p: List[Float64], alphas: List[Float64], code: Int, cw_at: Int, n: Int,
                 d: Int, k: Int, outputs: Int, mut held: List[MemberLeft]) raises:
    """RidgeClassifierCV with a `scoring` and cv=None (scikit-learn 1.9.1 _RidgeGCV.fit with a scorer over the coded Y):
    `_cls_ridge` over the grid keeping every leave-one-out prediction where this column keeps them (lane w708c: a slot
    on a GPU column), the scorer's metric per alpha over the classes they give (x_linear/ridge_scoring.mojo: the largest
    coded prediction of a row, with two classes the sign of the one, where scikit-learn 1.9.1 scores one constant
    class), or over the predictions themselves for a scorer of decision values, the first greatest score, and
    RidgeClassifier's fit at that alpha (the grid fit's own where its least squared error chose it). cv_results_ then
    holds the predictions."""
    var estimator = _name(slot)
    # (the reference's leave-one-out scorer is handed the coded Y: a regression scorer reads the codes, not the labels)
    var told = _label_words(call, MEMBER_LABEL_ONE_WORD)
    var coded: List[Float64] = [told[0]]
    var scorer = XlRidgeScorer(code, call[].route, k, coded, estimator)
    var weights = List[Float32]()
    var weights_at = _cls_row_weights(call, p, cw_at, n, k, estimator, weights, held)
    if weights_at != 0:
        scorer.check_weighted(estimator)
    # (lane w1090f) codes and weights of a fit handed either in a slot are both slots, as the scored side reads them
    var truth_at = fw_placed(call[].route, call[].y.data, n, held) if _there(call) else call[].y.data
    var grid = len(alphas)
    var record = List[Float32]()
    var unused = 0.0
    var kept = 0
    var count = n * outputs * grid
    var notices = List[Float64]()
    var best = -1
    var best_score = nan_f64()
    var decision = scorer.decision()
    var loo = XlLooPredictions(call[].route, n, outputs, grid)
    var side = XlScoredSide(call[].route, truth_at, 1, False, weights_at, n, outputs if decision else 1)
    var failure = String("")
    try:
        loo.open(not decision)
        kept = _cls_ridge(slot, call, p, cw_at, alphas, n, d, k, outputs, RIDGE_LOO_PREDICT, record, unused,
                          held, 0, 0.0, loo.word())
        loo.host = Int(record.unsafe_ptr())
        var errors_at = 0 if loo.device else count  # the A mean errors, after the predictions `record` holds
        side.open()
        for a in range(grid):  # driver-loop: over the alpha grid (one metric run each, on the estimator's one device)
            if not ridge_alpha_scored(record[errors_at + a]):
                continue
            if decision:
                loo.values_into(a, -1, scorer.sign(), side)
            else:
                loo.codes_into(call[].route.entry.call, a, side)
            var value = scorer.score(side, notices)
            if best < 0 or value > best_score:
                best = a
                best_score = value
        if p[2] != 0.0:
            if loo.device:
                record = List[Float32](length=count, fill=0.0)
                loo.read(Int(record.unsafe_ptr()))
            else:
                record.resize(count, 0.0)
    except problem:
        failure = String(problem)
    var freed = side.close()
    if freed.byte_length() == 0:
        freed = loo.close()
    else:
        _ = loo.close()  # (the first failure's words stand)
    if failure.byte_length() == 0 and freed.byte_length() > 0:
        failure = "RuntimeError: " + estimator + ": the leave-one-out predictions were not freed: " + freed
    if failure.byte_length() > 0:
        raise Error(failure)
    _ = len(weights)  # read through its address above
    best = max(best, 0)
    if best != kept:
        var one: List[Float64] = [alphas[best]]
        var no_loo = List[Float32]()
        _ = _cls_ridge(slot, call, p, cw_at, one, n, d, k, outputs, RIDGE_LOO_NONE, no_loo, unused, held)
    slot[].notices.extend(notices^)
    slot[].scalars = [alphas[best], best_score]
    if p[2] != 0.0:
        slot[].path = record^  # cv_results_ (n_samples, n_targets, n_alphas), sample-major


def _rccv_splits(slot: _SlotP, call: _CallP, p: List[Float64], alphas: List[Float64], cw_at: Int, weights_at: Int,
                 n: Int, d: Int, k: Int, outputs: Int, fi: Bool, scorer: List[XlRidgeScorer],
                 mut held: List[MemberLeft]) raises:
    """RidgeClassifierCV with a cv (GridSearchCV over RidgeClassifier, scikit-learn's): per split, the training rows'
    codes (and row weights) and X taken on the device on a GPU column (`_CvRows`, the [codes | weights] words put
    once), a fit per alpha, the count of correct codes of the test rows on this column (XL_OP_HITS: an integer, no
    host row loop; in a weighted fit the correct rows' weight over the test rows' weight, accuracy_score's sums on this
    column, lane w708b), the mean accuracy over the splits; GridSearchCV's first best; then RidgeClassifier's fit at it.
    `scorer` (lane w708a; empty: the count above): one scorer whose metric reads each split's predicted codes, or its
    decision values, and the test rows' weights of a weighted fit: on a GPU column in the slot the decision wrote
    (lane w708c, x_linear/ridge_scoring.mojo THE SCORED SIDE)."""
    var estimator = _name(slot)
    var scored = len(scorer) > 0
    var decision = scored and scorer[0].decision()
    var notices = List[Float64]()
    var grid = len(alphas)
    var best = 0
    # the training targets of ALGO_RIDGE's codes request: the codes' 32-bit words, then the row weights
    var weighted = weights_at != 0
    var there = _there(call)
    var codes_at = call[].y.data
    var joined = List[Float32](length=1 if there else max((2 if weighted else 1) * n, 1), fill=0.0)
    var joined_at = Int(joined.unsafe_ptr())
    if there:  # (lane w1090f) the same words laid out in a slot, where the splits' rows are taken
        codes_at = fw_placed(call[].route, codes_at, n, held)
        joined_at = codes_at
        if weighted:
            var laid = MemberBlockParts()
            laid.words_at(codes_at, n)
            laid.words_at(weights_at, n)
            joined_at = fw_block(call[].route, laid, held)
    elif n > 0:
        unsafe_memcpy(dest=joined.unsafe_ptr(), src=_F32P(unsafe_from_address=codes_at), count=n)
        if weighted:
            unsafe_memcpy(dest=joined.unsafe_ptr().unsafe_offset(n), src=_F32P(unsafe_from_address=weights_at), count=n)
    var sides = MselSides()
    var folded = XlFoldSides()
    var words: XlSplitWords
    if (call[].flags & MEMBER_SPLITS_GIVEN) != 0:
        words = _given_words(call)
    elif p[3] < 0.0:
        var spec = MselSplitSpec()
        sides = _cv_sides(call, p[3], n, k, _given_at(call), call[].y_given.dtype, spec)
        words = _split_words_of(sides)
    else:
        var folds = Int(p[3])
        if folds < 2 or folds > n:
            raise Error("mojolearn " + estimator + ": cv must be None or an int in [2, n_samples]")
        if there:
            folded.make(call[].route.entry.call, call[].route, codes_at, n, k, folds, held)
            words = _fold_words(folded)
        else:
            sides = _stratified_sides(codes_at, n, k, folds)
            words = _split_words_of(sides)
    var splits = len(words.train)
    var hits = List[Float64](length=grid, fill=0.0)
    var cv_rows = _cv_rows_open(call, joined_at, 2 if weighted else 1)
    cv_rows.sides = folded^
    cv_rows.codes_at = codes_at
    cv_rows.weights_at = weights_at
    var failure = String("")
    for s in range(splits):  # driver-loop: over the cv splits (each its fits on this column)
        var n_tr = words.train_sizes[s]
        var n_te = words.test_sizes[s]
        if n_tr == 0 or n_te == 0:
            failure = "mojolearn " + estimator + ": every cv split needs training and test rows"
            break
        var x_tr_held = List[Float32]()
        var x_te_held = List[Float32]()
        var codes_tr = List[Float32]()
        var codes_te = List[Float32]()
        var index = List[Int64]()
        var test_index = List[Int64]()
        # a scorer's test codes and weights, and its side (nothing held until it is opened)
        var test_words = List[Float32]()
        var side = XlScoredSide(call[].route, 0, 1, False, 0, 0, 1)
        # the split's slots on a GPU column (-1: none): X train, X test, the training targets, the test codes
        var xtr_slot = -1
        var xte_slot = -1
        var ytr_slot = -1
        var yte_slot = -1
        try:
            _cv_turn(cv_rows, s)
            var x_tr = _cv_take_x(call, cv_rows, words.train[s], n_tr, x_tr_held, xtr_slot)
            var x_te = _cv_take_x(call, cv_rows, words.test[s], n_te, x_te_held, xte_slot)
            var y_tr = _cv_take_y(call, cv_rows, words.train[s], n_tr, True, codes_tr, index, ytr_slot)
            var truth = 0
            if scored:
                # a scorer's side (lane w708c): the test rows' codes and weights as host words, on a GPU column put
                # beside the response's slot once a split, or taken there where they lie in slots (lane w1090f); the
                # response never comes home
                var weigh_at = 0
                if there:
                    truth = _cv_words_there(call, cv_rows, codes_at, words.test[s], n_te)
                    if weighted:
                        weigh_at = _cv_words_there(call, cv_rows, weights_at, words.test[s], n_te)
                else:
                    test_words = List[Float32](length=2 * n_te if weighted else n_te, fill=0.0)
                    truth = Int(test_words.unsafe_ptr())
                    base_gather_rows_bytes(call[].route.fourth, joined_at, truth, words.test[s], n, n_te, 4)
                    if weighted:
                        weigh_at = truth + 4 * n_te
                        base_gather_rows_bytes(call[].route.fourth, joined_at + 4 * n, weigh_at, words.test[s], n, n_te, 4)
                side = XlScoredSide(call[].route, truth, 1, False, weigh_at, n_te, outputs if decision else 1)
                side.open()
            else:
                # the test rows' codes, and of a weighted fit their weights behind them, on this column
                truth = _cv_take_y(call, cv_rows, words.test[s], n_te, True, codes_te, test_index, yte_slot)
            for a in range(grid):  # driver-loop: over the alpha grid (one fit and one count each)
                var ip: List[Int] = [outputs, 1 if fi else 0, 1, 1 if weighted else 0, 1]
                var fp: List[Float64] = [alphas[a]]
                var n_out = outputs * d + outputs + 4
                var result = List[Float32](length=n_out, fill=0.0)
                var request = XlFitRequest(call[].route.entry.call, ALGO_RIDGE, x_tr, n_tr * d, n_tr, d, y_tr,
                    n_tr * (2 if weighted else 1), ip^, fp^, n_out,
                    3 * d * d + 3 * d + outputs + d * outputs + 2 * n_tr, 1, Int(result.unsafe_ptr()))
                xl_fit_run(request)
                if result[outputs * d + outputs + 3] == 2.0:
                    raise Error("mojolearn " + estimator + ": X'X + alpha I is singular even in float-float (alpha="
                        + String(alphas[a]) + "); rescale X or use a larger alpha")
                var block = List[Float32](length=outputs * (d + 1), fill=0.0)
                xl_run_block(Int(block.unsafe_ptr()), Int(result.unsafe_ptr()),
                             Int(result.unsafe_ptr()) + 4 * outputs * d, outputs, d)
                if scored:
                    if scorer[0].sign() < 0.0:
                        # the first class is the label 1: the decision of the negated coefficients and intercept, which
                        # is the decision negated, bit for bit (every rounding is symmetric in the sign)
                        for j in range(d + 1):  # small-loop(two classes: the one block of d + 1 words)
                            block[j] = -block[j]
                    xl_decision_run(XlDecisionRequest(call[].route.entry.call,
                        XL_OP_DECISION if decision else XL_OP_DECISION_CODES, x_te, Int(block.unsafe_ptr()),
                        side.response(), n_te, d, outputs, LINK_IDENTITY, True, 0, 1, 0, 0))
                    hits[a] = hits[a] + scorer[0].split_score(side, s, a, notices)
                elif weighted:
                    # the weighted accuracy: the correct rows' weight and the total weight, summed on this column
                    var share = xl_hits_weighted_run(call[].route.entry.call, x_te, Int(block.unsafe_ptr()), truth,
                                                     n_te, d, outputs, True, 0, 1, 0)
                    if share != share:
                        # test rows of weight 0: scikit-learn's accuracy_score fails there, so the split scores NaN
                        member_notice_add(notices, MEMBER_NOTICE_CV_SCORE_FAILED, Float64(s), Float64(a))
                    hits[a] = hits[a] + share
                else:
                    # the exact count of correct codes on this column (an integer: no order moves it)
                    var correct = xl_hits_run(call[].route.entry.call, x_te, Int(block.unsafe_ptr()), truth, n_te, d,
                                              outputs, True, 0, 1, 0)
                    hits[a] = hits[a] + Float64(correct) / Float64(n_te)
                _ = len(block)
                _ = len(result)
        except problem:
            failure = String(problem)
        var freed = side.close()
        _ = len(test_words)  # read through its address above, by the side too
        if freed.byte_length() > 0 and failure.byte_length() == 0:
            failure = "RuntimeError: " + estimator + ": a split's scored side was not freed: " + freed
        var slots: List[Int] = [xtr_slot, xte_slot, ytr_slot, yte_slot]
        for t in range(4):  # small-loop(the split's four slots)
            try:
                _free_x(call, slots[t])
            except free_problem:
                if failure.byte_length() == 0:
                    failure = "RuntimeError: " + estimator + ": a split's device rows were not freed: " + String(
                        free_problem)
        _ = len(x_tr_held)
        _ = len(x_te_held)
        _ = len(codes_tr)
        _ = len(codes_te)
        _ = len(index)
        _ = len(test_index)
        if failure.byte_length() > 0:
            break
    try:
        _cv_rows_close(call, cv_rows)
    except close_problem:
        if failure.byte_length() == 0:
            failure = "RuntimeError: " + estimator + ": the fit's device rows were not freed: " + String(close_problem)
    _ = len(joined)
    _ = len(sides.train)
    if failure.byte_length() > 0:
        raise Error(failure)
    best = ridge_best_mean(hits)  # GridSearchCV's first best mean (each the same division by the splits' count)
    var best_score = hits[best] / Float64(max(splits, 1))
    # RidgeClassifier at alpha_ (`_cls_ridge`, its own class weights and sample weights)
    var chosen: List[Float64] = [alphas[best]]
    var no_loo = List[Float32]()
    var no_score = 0.0
    _ = _cls_ridge(slot, call, p, cw_at, chosen, n, d, k, outputs, RIDGE_LOO_NONE, no_loo, no_score, held)
    slot[].notices.extend(notices^)  # the scorer's, after the fit that clears the state's
    slot[].scalars = [alphas[best], best_score]


#: LogisticRegressionCV's `refit`: its FIT option word (core/schema/xlinear.json "pack": {"fit_option": 0})
comptime _FIT_OPTION_REFIT = 0
#: and its `use_legacy_attributes` (1: 'warn' or True; lane w708)
comptime _FIT_OPTION_LEGACY = 1
#: and its `scoring`, a scorer's code (0: the accuracy the fit itself counts; lane w999)
comptime _FIT_OPTION_LCV_SCORING = 2
#: and its `intercept_scaling`, read under solver='liblinear' with an intercept (`_lcv_scaling_word`)
comptime _FIT_OPTION_LCV_SCALING = 3
#: and its `random_state` (0: None), the rows 'sag' and 'saga' draw; the label 1's word follows it
#: (core/member_label_one_slot.mojo)
comptime _FIT_OPTION_LCV_SEED = 4

#: the SCALARS of a fitted LogisticRegressionCV (lane w999): C_, the final fit's iteration count, 1 for
#: use_legacy_attributes=False, l1_ratio_, whether the legacy l1_ratio_ is a number (None otherwise), the `scoring`'s
#: code and, from _LCV_LABEL_ONE on, the fit's label words (core/member_label_one.mojo; one 0 without a `scoring`), which
#: `score` reads
comptime _LCV_C = 0
comptime _LCV_ITERS = 1
comptime _LCV_MODERN = 2
comptime _LCV_RATIO = 3
comptime _LCV_RATIO_SHOWN = 4
comptime _LCV_SCORING = MEMBER_LCV_SCORING_SCALAR
comptime _LCV_LABEL_ONE = 6

#: `penalty`'s codes ('deprecated', the default: what the ratios say)
comptime _LCV_PENALTY_L2 = 1
comptime _LCV_PENALTY_L1 = 2
comptime _LCV_PENALTY_ELASTIC_NET = 3
#: `solver`'s codes. 'lbfgs', the l2 penalty alone: the L-BFGS of x_linear/lbfgs.mojo. 'liblinear', the l1 and the l2
#: penalty of two classes, over the intercept too (`_LcvRatios.intercept`): L-BFGS, or its OWL-QN for the l1 one (the
#: objective is convex: the minimizer is the penalty's, not the solver's)
comptime _LCV_SOLVER_LBFGS = 0
comptime _LCV_SOLVER_SAGA = 1
comptime _LCV_SOLVER_LIBLINEAR = 2
#: LogisticRegression's own solvers (x_linear/logcv_newton_host.mojo, logcv_newton.mojo): Newton's method and 'sag', for the
#: l2 penalty, and 'saga', for every penalty
comptime _LCV_SOLVER_NEWTON_CG = 3
comptime _LCV_SOLVER_NEWTON_CHOLESKY = 4
comptime _LCV_SOLVER_SAG = 5


struct _LcvRatios(Movable):
    """The elastic-net ratios of a LogisticRegressionCV (lane w999), from its NEW words [.., Cs, L or -1, penalty code,
    solver code, the L ratios]: `given` whether `l1_ratios` was a list (its fitted tables then have a ratio axis), `named`
    the values l1_ratio_ reports, `fitted` the ratio each path of Cs is fitted with (penalty='l1' and 'l2' fix it, as in
    scikit-learn), and `after` the first word behind them, a dict class_weight's table. A solver that does not serve the
    penalty is refused in scikit-learn's words (_logistic.py `_check_solver`, `_logistic_regression_path`), `classes`
    the fit's class count."""
    var given: Bool
    var named: List[Float64]
    var fitted: List[Float64]
    var after: Int
    #: the fit request's fit_intercept word (x_linear/logcv.mojo LCV_INTERCEPT_PENALIZED): 'liblinear' minimizes
    #: liblinear's objective, whose penalty covers the intercept (scikit-learn 1.9.1 svm/_base.py `_fit_liblinear`: a
    #: column of intercept_scaling joins X)
    var intercept: Int
    #: the request's LCV_IP_SOLVER word (lane w1289): LogisticRegression's solver of the name given, 0 for 'lbfgs' and
    #: 'liblinear', which this family's own L-BFGS fits
    var method: Int

    def __init__(out self, p: List[Float64], classes: Int) raises:
        var at = 7 + Int(p[6])
        var count = Int(p[at])
        var penalty = Int(p[at + 1])
        var solver = Int(p[at + 2])
        self.given = count >= 0
        self.named = List[Float64]()
        self.fitted = List[Float64]()
        self.after = at + 3 + max(count, 0)
        self.intercept = 0 if p[1] == 0.0 else (LCV_INTERCEPT_PENALIZED if solver == _LCV_SOLVER_LIBLINEAR else 1)
        var fixed = penalty == _LCV_PENALTY_L2 or penalty == _LCV_PENALTY_L1
        var valid = count > 0 or (count < 0 and penalty != _LCV_PENALTY_ELASTIC_NET)
        var shown = String("")
        var all_zero = True
        var all_one = count > 0
        self.method = 0
        var name = String("lbfgs")
        if solver == _LCV_SOLVER_NEWTON_CG:
            self.method = QN_SOLVER_NEWTON_CG
            name = "newton-cg"
        elif solver == _LCV_SOLVER_NEWTON_CHOLESKY:
            self.method = QN_SOLVER_NEWTON_CHOLESKY
            name = "newton-cholesky"
        elif solver == _LCV_SOLVER_SAG:
            self.method = QN_SOLVER_SAG
            name = "sag"
        elif solver == _LCV_SOLVER_SAGA:
            self.method = QN_SOLVER_SAGA
        for i in range(max(count, 0)):  # small-loop(the caller's ratios)
            var value = p[at + 3 + i]
            valid = valid and (fixed or (value >= 0.0 and value <= 1.0))
            all_zero = all_zero and value == 0.0
            all_one = all_one and value == 1.0
            shown += (", " if i > 0 else "") + String(value)
        if not fixed and penalty != _LCV_PENALTY_ELASTIC_NET:  # 'deprecated': the penalty the ratios say
            penalty = _LCV_PENALTY_L2 if all_zero else (_LCV_PENALTY_L1 if all_one else _LCV_PENALTY_ELASTIC_NET)
        var elastic = penalty == _LCV_PENALTY_ELASTIC_NET
        if solver != _LCV_SOLVER_SAGA and solver != _LCV_SOLVER_LIBLINEAR and penalty != _LCV_PENALTY_L2:
            raise Error("ValueError: Solver " + name + " supports only 'l2' or None penalties, got "
                        + ("elasticnet" if elastic else "l1") + " penalty.")
        if solver == _LCV_SOLVER_LIBLINEAR and elastic:
            raise Error("ValueError: Only 'saga' solver supports elasticnet penalty, got solver=liblinear.")
        if solver == _LCV_SOLVER_LIBLINEAR and classes > 2:
            raise Error("ValueError: The 'liblinear' solver does not support multiclass classification (n_classes >= 3). "
                        + "Either use another solver or wrap the estimator in a OneVsRestClassifier to keep applying a "
                        + "one-versus-rest scheme.")
        var of_penalty = 1.0 if penalty == _LCV_PENALTY_L1 else 0.0
        for i in range(max(count, 0)):  # small-loop(the caller's ratios)
            self.named.append(p[at + 3 + i])
            self.fitted.append(of_penalty if fixed else p[at + 3 + i])
        if not valid:
            raise Error("ValueError: l1_ratios must be an array-like of numbers between 0 and 1; got (l1_ratios="
                        + ("[" + shown + "]" if self.given else String("None")) + ")")
        if not self.given:
            self.named.append(of_penalty)
            self.fitted.append(of_penalty)


def _lcv_scaling_word(call: _CallP) raises -> Float64:
    """`intercept_scaling`, 1 where the caller sent no word of it; at most 0 is refused in scikit-learn's words (svm/_base.py
    `_fit_liblinear`)."""
    if (call[].flags & MEMBER_FIT_OPTIONS) == 0 or call[].param_count <= _FIT_OPTION_LCV_SCALING:
        return 1.0
    var scaling = fit_option(call, _FIT_OPTION_LCV_SCALING)
    if not (scaling > 0.0):
        raise Error("ValueError: Intercept scaling is " + String(scaling) + " but needs to be greater than 0. To disable "
            + "fitting an intercept, set fit_intercept=False.")
    return scaling


@always_inline
def _lcv_paths(p: List[Float64]) -> Int:
    """The paths of Cs a fold has: one a ratio, at least one."""
    return max(Int(p[7 + Int(p[6])]), 1)


@always_inline
def _lcv_axis(p: List[Float64]) -> Bool:
    """`l1_ratios` was a list."""
    return p[7 + Int(p[6])] >= 0.0


def _lcv_best(scores: List[Float64], first: Int, folds: Int, nc: Int, paths: Int) -> Int:
    """scikit-learn's choice (argmax over C, then ratio, of the scores' sum over folds [first, first + folds), the first
    on a tie; a NaN last): C index * paths + ratio index. `scores` a fold's paths of Cs one after another."""
    var sums = List[Float64](length=nc * paths, fill=0.0)
    for f in range(first, first + folds):  # driver-loop: over the folds (model structure)
        for ci in range(nc):  # small-loop(the C grid)
            for l in range(paths):  # small-loop(the ratios)
                sums[ci * paths + l] += scores[(f * paths + l) * nc + ci]
    return ridge_best_mean(sums)


def _logcv_average(mut result: List[Float32], thetas_at: Int, scores: List[Float64], p: List[Float64],
                   ratios: _LcvRatios, folds: Int, nc: Int, kp: Int, d: Int) -> Tuple[Float64, Float64]:
    """refit=False (lane w706; scikit-learn 1.9.1 _logistic.py LogisticRegressionCV.fit's else branch): the
    coefficients and intercepts are the mean over the folds of each fold's own fit at that fold's best C and ratio (its
    largest held-out score, the first on a tie), written over the fit's [coef | intercept] words; returns the mean of
    those Cs (C_) and of the ratios the fits had (l1_ratio_; scikit-learn answers 0.0 there when every ratio is 1). The
    thetas are the fit's kept ones (x_linear/logcv_host.mojo: class k at k (d + 1), intercept last). The means are
    float64 sums of float32 words over the folds in order, one division, one rounding: no product, the same on every
    host. Once per fit that asks for it; the loops are over model structure."""
    var width = kp * (d + 1)
    var paths = len(ratios.fitted)
    var sums = List[Float64](length=width, fill=0.0)
    var c_sum = 0.0
    var ratio_sum = 0.0
    for f in range(folds):  # driver-loop: over the folds (model structure)
        var best = _lcv_best(scores, f, 1, nc, paths)
        var ci = best // paths
        var l = best - ci * paths
        c_sum += p[7 + ci]
        ratio_sum += ratios.fitted[l]
        var theta = thetas_at + ((f * paths + l) * nc + ci) * width
        for j in range(width):  # small-loop(one fold's coefficients)
            sums[j] += Float64(result[theta + j])
    var count = Float64(folds)
    for k in range(kp):  # driver-loop: over the class rows (model structure)
        for j in range(d):  # small-loop(one row's coefficients)
            result[k * d + j] = Float32(sums[k * (d + 1) + j] / count)
        # without an intercept the fit's last word of a row is 0 (its gradient there is 0), and so is the mean
        result[kp * d + k] = Float32(sums[k * (d + 1) + d] / count)
    return (c_sum / count, ratio_sum / count)


def _lcv_response(call: _CallP, scorer: XlRidgeScorer, x: Int, block: Int, side: XlScoredSide, d: Int, outputs: Int,
                  status: Int, mut turned: List[Float32]) raises:
    """What `scorer` reads of the side's rows `x` (host words or a fold X word) under the decision block `block`
    (`outputs` rows of [coef | intercept]) as the side's response, made on the route's column: the class codes, the
    decision values, or the probabilities (of two classes the second's). `turned`: the caller's words for a negated
    block, made at its first response and written again at each after."""
    var entry = call[].route.entry.call
    var at = block
    if scorer.sign() < 0.0:
        # the first class is the label 1: the decision of the negated coefficients, which is the decision negated, bit
        # for bit (every rounding is symmetric in the sign)
        var words = _F32P(unsafe_from_address=block)
        if len(turned) != d + 1:
            turned = List[Float32](length=d + 1, fill=0.0)
        for j in range(d + 1):  # small-loop(two classes: the one block of d + 1 words)
            turned[j] = -words[unsafe_offset=j]
        at = Int(turned.unsafe_ptr())
    if scorer.probabilities():
        # two classes: both columns are made, as predict_proba makes them, and the second is kept
        var second = scorer.second_alone()
        xl_decision_run(XlDecisionRequest(entry, XL_OP_DECISION_ROWS, x, at, side.both() if second else side.response(),
                                          side.rows, d, outputs, LINK_IDENTITY, False, 0, 0, ROWS_LRCV_PROBA, status))
        if second:
            side.take_second()
    else:
        xl_decision_run(XlDecisionRequest(entry, XL_OP_DECISION if scorer.decision() else XL_OP_DECISION_CODES, x, at,
                                          side.response(), side.rows, d, outputs, LINK_IDENTITY, True, 0, 1, 0, status))
    _ = len(turned)  # read through its address above


@always_inline
def _lcv_side_cols(scorer: XlRidgeScorer, outputs: Int) -> Int:
    """The columns of the response `_lcv_response` writes: a row a decision row's (the probabilities of two classes are
    one column too), or the codes' one."""
    return outputs if (scorer.decision() or scorer.probabilities()) else 1


def _lcv_scored(call: _CallP, words: XlSplitWords, thetas: Int, per: Int, scorer: XlRidgeScorer, n: Int, d: Int,
                outputs: Int, estimator: String, var folded: XlFoldSides, mut held: List[MemberLeft],
                mut notices: List[Float64]) raises -> List[Float64]:
    """`scoring` of LogisticRegressionCV (lane w999; scikit-learn 1.9.1 _logistic.py `_log_reg_scoring_path`): the
    scorer's metric over each fold's held-out rows under each of the fold's `per` kept thetas (at `thetas`), in their
    order. The rows are taken once a fold, on the device on a GPU column, and scored where the decision writes them
    (x_linear/ridge_scoring.mojo THE SCORED SIDE), weighted by the caller's sample weights. A metric's refusal is the
    fit's, as there. Serial by nature: one metric runs at a time on the estimator's one device."""
    var folds = len(words.test)
    var weighted = call[].weights.rows > 0
    if weighted and not scorer.weighs():
        raise Error("TypeError: mojolearn " + estimator + ": scoring='" + String(scorer.row.name) + "' takes no "
                    + "sample_weight; fit without sample weights")
    var width = outputs * (d + 1)
    var scores = List[Float64](length=folds * per, fill=0.0)
    # (lane w1090f) `folded`: a stratified integer cv's folds made where the codes lie; the codes and the weights of a fit
    # handed either in a slot are both slots, and each fold's held-out ones are taken there
    var there = _there(call)
    var codes_at = fw_placed(call[].route, call[].y.data, n, held) if there else call[].y.data
    var weigh_at = _weights_there(call, n, held) if there else call[].weights.data
    var rows = _cv_rows_open(call, codes_at, 1)
    rows.sides = folded^
    var turned = List[Float32]()  # a negated theta's words (`_lcv_response`), one list a fit
    var failure = String("")
    for s in range(folds):  # driver-loop: over the folds (each its metric runs on this column)
        var n_te = words.test_sizes[s]
        if n_te == 0:
            failure = "mojolearn " + estimator + ": every cv split needs test rows"
            break
        var x_held = List[Float32]()
        var x_slot = -1
        var truth = List[Float32](length=1 if there else (2 if weighted else 1) * n_te, fill=0.0)
        var side = XlScoredSide(call[].route, 0, 1, False, 0, 0, 1)  # (nothing held until it is opened)
        try:
            _cv_turn(rows, s)
            var x_te = _cv_take_x(call, rows, words.test[s], n_te, x_held, x_slot)
            var truth_at = Int(truth.unsafe_ptr())
            var side_weights = 0
            if there:
                truth_at = _cv_words_there(call, rows, codes_at, words.test[s], n_te)
                if weighted:
                    side_weights = _cv_words_there(call, rows, weigh_at, words.test[s], n_te)
            else:
                base_gather_rows_bytes(call[].route.fourth, codes_at, truth_at, words.test[s], n, n_te, 4)
                if weighted:
                    side_weights = truth_at + 4 * n_te
                    base_gather_rows_bytes(call[].route.fourth, weigh_at, side_weights, words.test[s], n, n_te, 4)
            side = XlScoredSide(call[].route, truth_at, 1, False, side_weights, n_te, _lcv_side_cols(scorer, outputs))
            side.open(paired=scorer.second_alone())
            for u in range(per):  # driver-loop: over the fold's Cs and ratios (one metric run each)
                _lcv_response(call, scorer, x_te, thetas + 4 * (s * per + u) * width, side, d, outputs, 0, turned)
                scores[s * per + u] = scorer.score(side, notices)
        except problem:
            failure = String(problem)
        var freed = side.close()
        if freed.byte_length() > 0 and failure.byte_length() == 0:
            failure = "RuntimeError: " + estimator + ": a fold's scored side was not freed: " + freed
        try:
            _free_x(call, x_slot)
        except free_problem:
            if failure.byte_length() == 0:
                failure = "RuntimeError: " + estimator + ": a fold's device rows were not freed: " + String(free_problem)
        _ = len(x_held)
        _ = len(truth)  # read through its address above, by the side too
        if failure.byte_length() > 0:
            break
    try:
        _cv_rows_close(call, rows)
    except close_problem:
        if failure.byte_length() == 0:
            failure = "RuntimeError: " + estimator + ": the fit's device rows were not freed: " + String(close_problem)
    if failure.byte_length() > 0:
        raise Error(failure)
    return scores^


def _lcv_score(slot: _SlotP, call: _CallP, weights: Int, block: Int, status: Int) raises -> Float64:
    """LogisticRegressionCV.score with a `scoring` (lane w999; scikit-learn's `score` runs the scorer it was fitted
    with): the metric over the caller's rows, on the route's column. Where y holds labels the fit did not see, which the C
    door says as numbers (`call.labels_told`), the metric reads y and the answer as numbers; codes handed
    without them must be the fit's."""
    var estimator = _name(slot)
    var rows = call[].x.rows
    var told = List[Float64](capacity=len(slot[].scalars) - _LCV_LABEL_ONE)  # the fit's label words
    for i in range(_LCV_LABEL_ONE, len(slot[].scalars)):  # small-loop(the classes)
        told.append(slot[].scalars[i])
    var scorer = XlRidgeScorer(Int(slot[].scalars[_LCV_SCORING]), call[].route, slot[].classes, told, estimator)
    if told[0] == told[0]:
        scorer.label_marks(Int(told[0]))
    if weights != 0 and not scorer.weighs():
        raise Error("TypeError: mojolearn " + estimator + ": scoring='" + String(scorer.row.name) + "' takes no "
                    + "sample_weight; score without sample weights")
    var numbers = List[Float64]()
    if call[].labels_told.rows > 0:
        numbers = List[Float64](length=call[].labels_told.rows, fill=0.0)
        member_convert(call[].labels_told.data, MEMBER_F64, 1, Int(numbers.unsafe_ptr()), MEMBER_F64, len(numbers), 1, False)
    elif call[].y.data >= 0 and not admitted_codes_in_range(call[].y.data, rows, 0, slot[].classes):
        # (lane w1177: codes in a slot were made among the fit's classes there, core/member_score_there.mojo)
        raise Error("ValueError: mojolearn " + estimator + ": y holds a class code outside the fit's, which scoring='"
                    + String(scorer.row.name) + "' cannot score")
    var side = XlScoredSide(call[].route, call[].y.data, 1, False, weights, rows, _lcv_side_cols(scorer, slot[].outputs))
    var notices = List[Float64]()  # (a score has no notices to hand on)
    var value = 0.0
    var failure = String("")
    try:
        side.open(told=len(numbers) > 0, paired=scorer.second_alone())
        var turned = List[Float32]()
        _lcv_response(call, scorer, call[].x.data, block, side, call[].x.cols, slot[].outputs, status, turned)
        xl_run_status_refuse(status, estimator)
        value = scorer.score(side, notices) if len(numbers) == 0 else scorer.score_numbers(side, numbers, notices)
    except problem:
        failure = String(problem)
    var freed = side.close()
    if freed.byte_length() > 0 and failure.byte_length() == 0:
        failure = "RuntimeError: " + estimator + ": the scored side was not freed: " + freed
    if failure.byte_length() > 0:
        raise Error(failure)
    return value


def _lcv_words_there(call: _CallP, n: Int, ids_at: Int, weigh: Bool, rows_at: Int, tail_at: Int, tail: Int,
                     mut held: List[MemberLeft]) raises -> Int:
    """`_logcv_fit`'s target words [codes as numbers | fold ids | fit weights | raw weights | the splits' marks] laid out in
    one slot, of a fit handed its codes or its sample weights in one (lane w1090f). `ids_at`: the n host fold ids (0: the
    zeros a stratified cv sends). `weigh`: the two weight parts are there; the fit weights are the class step's at the
    slot's word `rows_at`, or without a class weight (0) the sample weights, or ones. `tail` host words at `tail_at`
    behind them."""
    var ones = List[Float32]()
    var laid = MemberBlockParts()
    laid.ints(fold_x_slot(fw_placed(call[].route, call[].y.data, n, held)), n)
    if ids_at != 0:
        laid.host(ids_at, n)
    else:
        laid.zeros(n)
    if weigh:
        var raw = call[].weights.data
        if call[].weights.rows == 0:
            ones = List[Float32](length=n, fill=1.0)
            raw = Int(ones.unsafe_ptr())
        laid.words_at(rows_at if rows_at != 0 else raw, n)
        laid.words_at(raw, n)
    if tail > 0:
        laid.host(tail_at, tail)
    var word = fw_block(call[].route, laid, held)
    _ = len(ones)  # read through its address above
    return word


def _logcv_fit(slot: _SlotP, call: _CallP, p: List[Float64], n: Int, d: Int, k: Int, kp: Int,
               mut held: List[MemberLeft]) raises:
    """LogisticRegressionCV.fit: the request words of
    bindings/x_linear_cv_unpack.mojo `xl_fit_logistic_cv_unpack` over the
    target words [codes | fold ids | fit weights | raw weights (| per-split
    roles)]; the class-weight step, the stratified-fold check and the fit are
    one `xl_logcv_fit_run`. Word 4: cv=None or an integer cv's fold count
    (the binding's stratified folds; the fold-id part is zeros), or minus
    the handle of the cv's splitter spec (lane mf-split5: our splitters and
    index lists, the door's EXPLICIT path: the splits of this fit's rows over
    its class codes, a partition's fold ids or the per-split roles, the
    explicit word, no stratified assignment; the weights part is present
    whenever roles are). Result words: [coef (kp x d) | intercept (kp) |
    best C | n_iter | scores (folds x C)].
    MEMBER_CW_GIVEN: a class_weight dict's k weights in `y_given`, in place of word 5 and its tail
    (the fit weights then present).
    `l1_ratios` (lane w999): every fold's path of Cs once a ratio. A fit that searches several, or that a `scoring`
    chooses for, is two requests: the folds' fits, whose best C and ratio are chosen here, then the fit of every row
    at them; one ratio scored by accuracy stays one request, whose own choice is the C."""
    var estimator = _name(slot)
    var ratios = _LcvRatios(p, k)
    var folds = Int(p[4])
    var splits_given = (call[].flags & MEMBER_SPLITS_GIVEN) != 0
    var explicit = splits_given or p[4] < 0.0
    var ids = List[Float32](length=max(n, 1), fill=0.0)
    var roles = List[Float32]()
    var spec = MselSplitSpec()
    var ids_at = Int(ids.unsafe_ptr())
    # `scoring`: one word read a fit; its scorer reads the held-out rows by the splits themselves, kept here
    var code = Int(fit_option(call, _FIT_OPTION_LCV_SCORING))
    var sides = MselSides()
    if splits_given:
        # lane doors-meta P4: THE CORE'S SPLITS (a cv splitter, stratified on the class codes by the core's door, or
        # explicit folds): the fold words over the given rows and the route's helper table, as the splitter spec's
        # path below (`_cv_fold_words`); word 4 is not read
        var given_rows = _given_words(call)
        folds = len(given_rows.train)
        if folds == 0:
            raise Error("mojolearn: cv produced no (train, test) split")
        _cv_fold_words_at(call[].route.fourth, given_rows, n, estimator, Int(ids.unsafe_ptr()), roles)
    elif explicit:
        sides = _cv_sides(call, p[4], n, k, 0, 0, spec)
        folds = sides.splits()
        _cv_fold_words(spec, sides, n, estimator, Int(ids.unsafe_ptr()), roles)
        for w in range(len(sides.least)):  # small-loop(one notice per splitter warning: StratifiedKFold's)
            member_notice_add(slot[].notices, MEMBER_NOTICE_SPLIT_LEAST, Float64(sides.least[w]), Float64(spec.k))
    # word 5: 1 'balanced', 2 a dict (its table in the tail; lane mf-adm3);
    # MEMBER_CW_GIVEN: the lent table instead (word 5 not read)
    var cw_given = (call[].flags & MEMBER_CW_GIVEN) != 0
    if cw_given and (not call[].y_given.dense_host(MEMBER_F32) or call[].y_given.rows * call[].y_given.cols != k):
        raise Error("TypeError: a " + estimator + " member reads the given class weights as " + String(k)
            + " host float32 words")
    var balanced = (not cw_given) and p[5] == 1.0
    var keyed = (not cw_given) and p[5] == 2.0
    var nc = Int(p[6])
    var given = call[].weights.rows > 0
    if given:
        member_weight_rows(call[].weights, n, estimator)
    var roles_at = Int(roles.unsafe_ptr())  # (read only where there are roles)
    var role_count = len(roles)
    var weigh = given or cw_given or balanced or keyed or role_count > 0
    var y_size = (4 if weigh else 2) * n + cv_role_words(n, role_count // max(n, 1), LCV_ROLES_AFTER)
    # (lane w1090f) a fit handed its codes or its weights in a slot: the same words laid out there once the class step has
    # run (`_lcv_words_there`, below); `parts` is then the splits' marks alone, from word `first` on
    var there = _there(call)
    var first = 0
    if there:
        first = (4 if weigh else 2) * n
    var parts = List[Float32](length=max(y_size - first, 1), fill=0.0)
    var base = Int(parts.unsafe_ptr())
    if not there:
        _codes_f32(call[].y.data, base, n)
        if explicit:
            unsafe_memcpy(dest=parts.unsafe_ptr().unsafe_offset(n), src=_F32P(unsafe_from_address=ids_at), count=n)
    if role_count > 0:
        _roles_put(parts, n, LCV_ROLES_AFTER, roles_at, role_count // n, first)
    _ = len(roles)
    if weigh and not there:
        # The fit weights, then the raw weights; with 'balanced' the
        # class-weight step writes the fit weights over the third n words.
        if given:
            unsafe_memcpy(dest=parts.unsafe_ptr().unsafe_offset(2 * n), src=_F32P(unsafe_from_address=call[].weights.data), count=n)
            unsafe_memcpy(dest=parts.unsafe_ptr().unsafe_offset(3 * n), src=_F32P(unsafe_from_address=call[].weights.data), count=n)
        else:
            _fill_f32(base + 4 * 2 * n, 2 * n, 1.0)
    var class_weight = List[Float32](length=k, fill=1.0)
    if keyed:
        # the door's `xl_class_weights_unpack` words, read at UNPACK
        class_weight = member_cw_table_f32(p, ratios.after, k, "class_weight contains labels absent from y")
    var table = call[].y_given.data if cw_given else Int(class_weight.unsafe_ptr())
    var rows_at = 0  # where the class step writes the fit weights (0: no class weight)
    if cw_given or balanced or keyed:
        rows_at = member_left_keep(held, member_handoff_new(call[].route, n, 1)) if there else base + 4 * 2 * n
    var prep = XlClassPrepRequest(True, call[].y.data, call[].weights.data if given else 0, table, rows_at, n, k,
        balanced, True)
    var width = kp * (d + 1)
    var ip: List[Int] = [Int(p[2]), ratios.intercept, kp, nc, folds, 1 if weigh else 0]
    # ip[6] the explicit cv's fold ids (0: StratifiedKFold's), ip[7] = 1 keeps every fold's and C's theta after the
    # scores (coefs_paths_, lane w520-s1a: a store of the words the CV fit holds, x_linear/logcv_host.mojo)
    ip.append(1 if explicit else 0)
    ip.append(1)
    # refit (lane w706): the FIT option word 0, 1 by default (a caller that sends no option words refits); refit=False
    # sends ip[8] = 1, no final fit (x_linear/logcv_host.mojo, logcv_grid.mojo). use_legacy_attributes (lane w708): the
    # word 1, the same default; False only changes how the kept words are laid out. Read once per fit
    var plain = (call[].flags & MEMBER_FIT_OPTIONS) == 0
    var refit = plain or history_asked(call, _FIT_OPTION_REFIT)
    var legacy = plain or history_asked(call, _FIT_OPTION_LEGACY)
    var paths = len(ratios.fitted)
    var per = paths * nc
    var chosen_here = code != 0 or paths > 1
    ip.append(0 if (refit and not chosen_here) else 1)
    ip.append(1)  # ip[9]: every fold's and C's iteration count (n_iter_) after the kept thetas
    var fp: List[Float64] = [p[3]]
    for i in range(nc):  # driver-loop: over the Cs grid
        fp.append(p[7 + i])
    if paths > 1 or ratios.fitted[0] > 0.0:
        ip.append(paths)  # ip[10]: the ratios after the Cs; a request without it is the l2 penalty's
        for l in range(paths):  # small-loop(the ratios)
            fp.append(ratios.fitted[l])
    # the rows 'sag' and 'saga' draw (random_state, its low 32 bits as a signed word)
    var seed = Int(cd_seed_word(Int(fit_option(call, _FIT_OPTION_LCV_SEED))))
    if ratios.method != 0:  # ip[LCV_IP_SOLVER], behind the ratios' count (0: the l2 penalty's request), then ip[LCV_IP_SEED]
        if len(ip) == LCV_IP_SOLVER - 1:
            ip.append(0)
        ip.append(ratios.method)
        ip.append(seed)
    # a penalized intercept's column value, behind the ratios (x_linear/logcv.mojo `lcv_scaling_at`)
    var scaling = _lcv_scaling_word(call) if ratios.intercept == LCV_INTERCEPT_PENALIZED else 0.0
    fp.append(scaling)
    var head = kp * d + kp + 2
    var thetas_at = head + 2 * folds * per  # (after the float64 scores)
    var iters_at = thetas_at + folds * per * width
    var n_out = iters_at + folds * per
    var result = List[Float32](length=n_out, fill=0.0)
    if there:
        xl_logcv_prep_run(call[].route.entry.call, prep, not explicit, folds)
        base = _lcv_words_there(call, n, ids_at if explicit else 0, weigh, rows_at, base, y_size - first, held)
    var request = XlFitRequest(call[].route.entry.call, ALGO_LOGCV, call[].x.data, n * d, n, d, base, y_size, ip^,
        fp^, n_out, xl_logcv_work(n, d, kp), 5, Int(result.unsafe_ptr()))
    if there:
        xl_fit_run(request)
    else:
        xl_logcv_fit_run(request, prep, not explicit, folds)
    _ = len(ids)
    _ = class_weight^
    var scores = List[Float64](capacity=folds * per)
    for s in range(folds * per):  # small-loop(the folds' ratios and Cs: a float64 score is two of the fit's words)
        scores.append(bitcast[DType.float64, 1](SIMD[DType.float32, 2](result[head + 2 * s], result[head + 2 * s + 1])))
    var notices = List[Float64]()
    var told: List[Float64] = [0.0]
    if code != 0:
        told = _label_words(call, MEMBER_LABEL_ONE_WORD_LCV)
        var scorer = XlRidgeScorer(code, call[].route, k, told, estimator)
        scorer.fold_labels()
        var words: XlSplitWords
        var folded = XlFoldSides()
        if splits_given:
            words = _given_words(call)
        elif there and not explicit:
            var codes_at = fw_placed(call[].route, call[].y.data, n, held)
            folded.make(call[].route.entry.call, call[].route, codes_at, n, k, folds, held)
            words = _fold_words(folded)
        else:
            if not explicit:
                sides = _stratified_sides(call[].y.data, n, k, folds)
            words = _split_words_of(sides)
        scores = _lcv_scored(call, words, Int(result.unsafe_ptr()) + 4 * thetas_at, per, scorer, n, d, kp, estimator,
                             folded^, held, notices)
    _ = len(sides.train)  # the scorer's splits were read through their addresses
    var best_c = 0.0
    var best_ratio = ratios.named[0]
    if not refit:
        var mean = _logcv_average(result, thetas_at, scores, p, ratios, folds, nc, kp, d)
        best_c = mean[0]
        best_ratio = mean[1]
    elif chosen_here:
        var best = _lcv_best(scores, 0, folds, nc, paths)
        var ci = best // paths
        var l = best - ci * paths
        best_c = p[7 + ci]
        best_ratio = ratios.named[l]
        # the fit of every row at them: no fold (ip[4] 0; ip[6] 1: none is made), the target words as they are
        var last_ip: List[Int] = [Int(p[2]), ratios.intercept, kp, 1, 0, 1 if weigh else 0, 1, 0, 0, 0, 1, ratios.method,
                                  seed]
        var last_fp: List[Float64] = [p[3], best_c, ratios.fitted[l], scaling]
        var last = XlFitRequest(call[].route.entry.call, ALGO_LOGCV, call[].x.data, n * d, n, d, base, y_size, last_ip^,
            last_fp^, head, xl_logcv_work(n, d, kp), 5, Int(result.unsafe_ptr()))
        xl_fit_run(last)
    else:
        # C_: the grid entry nearest the returned best C (the first on a tie)
        best_c = p[7 + _nearest(p, 7, nc, Float64(result[kp * d + kp]))]
    _ = parts^
    var record = List[Float32](length=kp * d + kp, fill=0.0)
    unsafe_memcpy(dest=record.unsafe_ptr(), src=result.unsafe_ptr(), count=kp * d + kp)
    _keep_classes(slot, record^, kp, d, k)
    slot[].notices.extend(notices^)
    slot[].scalars = List[Float64](length=_LCV_LABEL_ONE, fill=0.0)
    slot[].scalars.extend(told^)
    slot[].scalars[_LCV_C] = best_c
    slot[].scalars[_LCV_ITERS] = Float64(Int(result[kp * d + kp + 1])) if refit else 0.0
    if ratios.method == QN_SOLVER_SAG or ratios.method == QN_SOLVER_SAGA:
        # one notice for the folds' fits and the last one together, as a repeated warning is shown once
        var most = slot[].scalars[_LCV_ITERS]
        for s in range(folds * per):  # small-loop(the folds' ratios and Cs)
            most = max(most, Float64(result[iters_at + s]))
        if most >= p[2]:
            member_notice_add(slot[].notices, MEMBER_NOTICE_SAG_MAX_ITER)
    slot[].scalars[_LCV_MODERN] = 0.0 if legacy else 1.0
    slot[].scalars[_LCV_RATIO] = best_ratio
    slot[].scalars[_LCV_RATIO_SHOWN] = 1.0 if (ratios.given or not refit) else 0.0
    slot[].scalars[_LCV_SCORING] = Float64(code)
    slot[].extra = List[Float64]()  # C_ of the legacy layout, made at its first read (`_logcv_view`)
    # scores_, n_iter_ and coefs_paths_ in the layout the attributes have (`_logcv_view`), from the fit's order (fold,
    # ratio, C): use_legacy_attributes=False keeps it, the classes inside (scikit-learn's (n_folds, n_l1_ratios, n_cs,
    # K', n_dof)); the legacy one has the ratios inside the Cs, and a coefficients' table a class k (K' of them: one for
    # two classes). A theta's n_dof words are scikit-learn's n_features + 1 with an intercept, else n_features (class k
    # at k (d + 1), its intercept last). One O(folds Cs ratios K' d) copy per fit
    var row_step = 1 if legacy else kp
    var table_step = folds * per if legacy else 1
    var dof = d + (1 if p[1] != 0.0 else 0)
    slot[].cv_scores = List[Float64](length=folds * per, fill=0.0)
    slot[].gap = List[Float64](length=folds * per, fill=0.0)
    slot[].paths = List[Float32](length=kp * folds * per * dof, fill=0.0)
    for s in range(folds * per):  # driver-loop: over the folds' ratios and Cs (model structure)
        var ci = s % nc
        var l = (s // nc) % paths
        var to = ((s // per) * nc + ci) * paths + l if legacy else s
        slot[].cv_scores[to] = scores[s]
        slot[].gap[to] = Float64(result[iters_at + s])
        for c in range(kp):  # driver-loop: over the classes (model structure)
            unsafe_memcpy(dest=slot[].paths.unsafe_ptr().unsafe_offset((c * table_step + to * row_step) * dof),
                          src=result.unsafe_ptr().unsafe_offset(thetas_at + s * width + c * (d + 1)), count=dof)
    slot[].cv_folds = folds
    slot[].trained = True
    slot[].fitted = True


@always_inline
def _cls_block(slot: _SlotP) -> Int:
    """The address of a classifier kind's decision block (T rows of [coef | intercept]), kept at fit."""
    return Int(slot[].block.unsafe_ptr())


def _cls_query(slot: _SlotP, call: _CallP) raises:
    var estimator = _name(slot)
    if not slot[].fitted:
        _not_fitted(estimator)
    _whole(call, estimator)
    _dense(call[].x, "X", estimator)
    linear_rows_bound(estimator, call[].x.rows)
    if call[].x.cols != slot[].features:
        raise Error("ValueError: X has " + String(call[].x.cols) + " features, but " + estimator
            + " is expecting " + String(slot[].features) + " features as input.")


def _cls_codes(slot: _SlotP, call: _CallP, dst: Int) raises:
    """Each row's int32 class code (`_LinearClassifierMixin.predict`: a
    binary score picks class 1 only when > 0, `strict`, as the own door)."""
    if call[].x.rows == 0:
        return
    # MEMBER_X_UNTESTED (lane typed-core-L1 wave 4f): the public classifier
    # door deferred X's finite test to this entry (`_xl_status`), as
    # `_predict_into`: one status word only then, the same refusal after.
    var status = List[Int32]()
    var status_at = 0
    if (call[].flags & MEMBER_X_UNTESTED) != 0:
        status = List[Int32](length=1, fill=0)
        status_at = Int(status.unsafe_ptr())
    xl_decision_run(XlDecisionRequest(call[].route.entry.call, XL_OP_DECISION_CODES, call[].x.data,
        _cls_block(slot), dst, call[].x.rows, call[].x.cols, slot[].outputs, LINK_IDENTITY, True, 0, 1,
        0, status_at))
    xl_run_status_refuse(status_at, _name(slot))
    _ = len(status)


def _cls_predict(slot: _SlotP, call: _CallP) raises:
    _cls_query(slot, call)
    _codes_view(call[].dst, call[].x.rows, "the prediction buffer", _name(slot))
    _cls_codes(slot, call, call[].dst.data)


def _cls_decision(slot: _SlotP, call: _CallP) raises:
    _cls_query(slot, call)
    _dense(call[].dst, "the decision buffer", _name(slot))
    if call[].dst.rows != call[].x.rows or call[].dst.cols != slot[].outputs:
        raise Error("ValueError: the decision buffer holds " + String(slot[].outputs) + " scores per row of X")
    if call[].x.rows == 0:
        return
    var status = List[Int32]()
    var status_at = 0
    if (call[].flags & MEMBER_X_UNTESTED) != 0:
        status = List[Int32](length=1, fill=0)
        status_at = Int(status.unsafe_ptr())
    xl_decision_run(XlDecisionRequest(call[].route.entry.call, XL_OP_DECISION, call[].x.data,
        _cls_block(slot), call[].dst.data, call[].x.rows, call[].x.cols, slot[].outputs, LINK_IDENTITY,
        True, 0, 0, 0, status_at))
    xl_run_status_refuse(status_at, _name(slot))
    _ = len(status)


def _cls_proba(slot: _SlotP, call: _CallP) raises:
    """LogisticRegressionCV.predict_proba: the decision and its row link
    in one call (XL_OP_DECISION_ROWS, ROWS_LRCV_PROBA), rows x classes."""
    if _kind(slot) != XL_MEMBER_LOGISTIC_CV:
        member_unsupported(_name(slot), MEMBER_OP_PREDICT_PROBA)
    _cls_query(slot, call)
    var width = 2 if slot[].outputs == 1 else slot[].outputs
    _dense(call[].dst, "the probability buffer", _name(slot))
    if call[].dst.rows != call[].x.rows or call[].dst.cols != width:
        raise Error("ValueError: the probability buffer holds " + String(width) + " values per row of X")
    if call[].x.rows == 0:
        return
    # MEMBER_X_UNTESTED (lane typed-core-L1 wave 4h): the public door
    # deferred X's finite test to this entry, as `_cls_decision`: one status
    # word only then, the same refusal after.
    var status = List[Int32]()
    var status_at = 0
    if (call[].flags & MEMBER_X_UNTESTED) != 0:
        status = List[Int32](length=1, fill=0)
        status_at = Int(status.unsafe_ptr())
    xl_decision_run(XlDecisionRequest(call[].route.entry.call, XL_OP_DECISION_ROWS, call[].x.data,
        _cls_block(slot), call[].dst.data, call[].x.rows, call[].x.cols, slot[].outputs, LINK_IDENTITY,
        False, 0, 0, ROWS_LRCV_PROBA, status_at))
    xl_run_status_refuse(status_at, _name(slot))
    _ = len(status)
    # (a query code is never written beside `call[].flags` in one expression: tools/ops/check_hand_numbers.py)
    var log_query = call[].block == XL_QUERY_LOG
    if (call[].flags & MEMBER_FAMILY_QUERY) != 0 and log_query:
        # predict_log_proba (lane w520-s1; core/schema/xlinear.json "query": 1): scikit-learn's
        # np.log(predict_proba), -inf where a probability is exactly 0; one parallel pass over the rows
        log_words32(call[].dst.data, call[].x.rows * width)


def _cls_score(slot: _SlotP, call: _CallP) raises:
    _cls_query(slot, call)
    var rows = call[].x.rows
    var estimator = _name(slot)
    _codes_view(call[].y, rows, "y", estimator)
    var weighted = call[].weights.rows > 0
    if weighted:
        member_weight_rows(call[].weights, rows, estimator)
        if call[].weights.data >= 0:  # (lane w1177: in a slot they were tested there, `score_vectors_there`)
            reg_check_weights(call[].weights.data, rows, "accuracy_score")
    if rows == 0:
        raise Error("ValueError: Found array with 0 sample(s) while a minimum of 1 is required.")
    # The exact count of equal codes on the route's column (XL_OP_HITS, lane w550-a3a: the decision, each row's code
    # and an integer count of the matches; no order moves an integer). AUDIT: the codes came home and were counted
    # on the host's cores, a host loop over rows after a GPU predict. MEMBER_X_UNTESTED: the deferred finite word, as
    # `_cls_codes`.
    var status = List[Int32]()
    var status_at = 0
    if (call[].flags & MEMBER_X_UNTESTED) != 0:
        status = List[Int32](length=1, fill=0)
        status_at = Int(status.unsafe_ptr())
    if _kind(slot) == XL_MEMBER_LOGISTIC_CV and slot[].scalars[_LCV_SCORING] != 0.0:
        call[].value = _lcv_score(slot, call, call[].weights.data if weighted else 0, _cls_block(slot),
                                  status_at)
        _ = len(status)
        return
    if weighted:
        # accuracy_score's two float64 sums over the weights, on the same column (lane w999): the codes, then the
        # weights, as one block of words
        var truth = List[Float32](length=2 * rows, fill=0.0)
        unsafe_memcpy(dest=truth.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].y.data), count=rows)
        unsafe_memcpy(dest=truth.unsafe_ptr().unsafe_offset(rows), src=_F32P(unsafe_from_address=call[].weights.data), count=rows)
        var share = xl_hits_weighted_run(call[].route.entry.call, call[].x.data, _cls_block(slot),
                                         Int(truth.unsafe_ptr()), rows, call[].x.cols, slot[].outputs, True, 0, 1, status_at)
        _ = len(truth)
        xl_run_status_refuse(status_at, estimator)
        _ = len(status)
        call[].value = share
        return
    var total = xl_hits_run(call[].route.entry.call, call[].x.data, _cls_block(slot), call[].y.data,
                            rows, call[].x.cols, slot[].outputs, True, 0, 1, status_at)
    xl_run_status_refuse(status_at, estimator)
    _ = len(status)
    call[].value = Float64(total) / Float64(rows)


def _logcv_per_class(slot: _SlotP):
    """The legacy C_ and, behind it, l1_ratio_, one word a row of coef_ each, in `slot.extra`. Made once per fitted
    state: an earlier read's view stays on the same words."""
    var rows = slot[].outputs
    if len(slot[].extra) == 2 * rows:
        return
    slot[].extra = List[Float64](length=2 * rows, fill=0.0)
    for k in range(rows):  # small-loop(the classes)
        slot[].extra[k] = slot[].scalars[_LCV_C]
        slot[].extra[rows + k] = slot[].scalars[_LCV_RATIO]


def _logcv_view(slot: _SlotP, call: _CallP, block: Int) -> Bool:
    """LogisticRegressionCV's attributes in the layout `use_legacy_attributes` chose at the fit (lane w708;
    scikit-learn 1.9.1 _logistic.py LogisticRegressionCV.fit's last block): `call.dst` answers `block`, False for any
    other. L ratios (lane w999), 1 without an l1_ratios list, when the legacy layout has no ratio axis:
                      legacy ('warn', True)                use_legacy_attributes=False
      C_              the C repeated per row of coef_      one value
      l1_ratio_       the ratio repeated per row; None     one value
                      without a list and with a refit
      n_iter_         (1, n_folds, n_cs(, L))              (n_folds, L, n_cs)
      scores_         {label: (n_folds, n_cs(, L))}        (n_folds, L, n_cs)
      coefs_paths_    {label: (n_folds, n_cs(, L), n_dof)} (n_folds, L, n_cs, 1 or n_classes, n_dof)
    A shape block of the last two with two extents (the read's own rows and columns) leaves the read to its
    {label: table} container, as does a negative first one, the count of tables of the extents after it; other extents
    are the whole array's (core/member_container_result.mojo `_labels_dict`). A handful of words, once per read."""
    var legacy = slot[].scalars[_LCV_MODERN] == 0.0
    var folds = Float64(slot[].cv_folds)
    var nc = Float64(Int(slot[].params[6]))
    var axis = _lcv_axis(slot[].params)
    var paths = Float64(_lcv_paths(slot[].params))
    if block == XL_MEMBER_BLOCK_LCV_C:
        if legacy:
            _logcv_per_class(slot)
            call[].dst = MemberMatrix(Int(slot[].extra.unsafe_ptr()), 1, slot[].outputs, MEMBER_F64)
        else:
            call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, 1, MEMBER_F64)
        return True
    if block == XL_MEMBER_BLOCK_LCV_L1_RATIO:
        if legacy and slot[].scalars[_LCV_RATIO_SHOWN] == 0.0:
            call[].dst = MemberMatrix(0, 0, 0, MEMBER_NONE)
        elif legacy:
            _logcv_per_class(slot)
            call[].dst = MemberMatrix(Int(slot[].extra.unsafe_ptr()) + 8 * slot[].outputs, 1, slot[].outputs, MEMBER_F64)
        else:
            call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()) + 8 * _LCV_RATIO, 1, 1, MEMBER_F64)
        return True
    if block == XL_MEMBER_BLOCK_LCV_L1_RATIOS:
        # l1_ratios_: the list as given, None without one
        if axis:
            call[].dst = MemberMatrix(Int(slot[].params.unsafe_ptr()) + 8 * (10 + Int(slot[].params[6])), 1, Int(paths),
                                      MEMBER_F64)
        else:
            call[].dst = MemberMatrix(0, 0, 0, MEMBER_NONE)
        return True
    if block == XL_MEMBER_BLOCK_LCV_C_SHAPE:
        slot[].cv_shape = [Float64(slot[].outputs) if legacy else -1.0]
    elif block == XL_MEMBER_BLOCK_LCV_ITERS_SHAPE:
        slot[].cv_shape = [folds, paths, nc]
        if legacy:
            slot[].cv_shape = [1.0, folds, nc]
            if axis:
                slot[].cv_shape.append(paths)
    elif block == XL_MEMBER_BLOCK_LCV_SCORES_SHAPE:
        slot[].cv_shape = [folds, paths, nc]
        if legacy:
            slot[].cv_shape = [folds, nc]
            if axis:
                slot[].cv_shape = [-1.0, folds, nc, paths]
    elif block == XL_MEMBER_BLOCK_LCV_PATHS_SHAPE:
        var dof = Float64(slot[].features + (1 if slot[].params[1] != 0.0 else 0))
        var classes = Float64(slot[].outputs)
        slot[].cv_shape = [folds, paths, nc, classes, dof]
        if legacy:
            slot[].cv_shape = [classes * folds * nc, dof]
            if axis:
                slot[].cv_shape = [-classes, folds, nc, paths, dof]
    else:
        return False
    call[].dst = MemberMatrix(Int(slot[].cv_shape.unsafe_ptr()), 1, len(slot[].cv_shape), MEMBER_F64)
    return True


def _cls_export(slot: _SlotP, call: _CallP) raises:
    if not slot[].fitted:
        _not_fitted(_name(slot))
    var logcv = _kind(slot) == XL_MEMBER_LOGISTIC_CV
    var rccv = _kind(slot) == XL_MEMBER_RIDGE_CLASSIFIER_CV
    # COEF, INTERCEPT; LogisticRegressionCV also SCALARS and, after a fit, SCORES
    # (lane w520-s1a: and, after a fit or an import that brought it, COEFS_PATHS last)
    # RidgeClassifierCV (lane w550-a3): SCALARS [alpha_, best_score_] and, with store_cv_results, CV_RESULTS
    var count = 2 if not logcv else (4 if len(slot[].cv_scores) > 0 else 3)
    if logcv and len(slot[].cv_scores) > 0 and len(slot[].paths) > 0:
        count = 5
        if len(slot[].gap) > 0:
            count = 6  # lane w708: every fold's and C's iteration count (n_iter_), last
    if rccv:
        count = 4 if len(slot[].path) > 0 else 3
    # RidgeClassifier fitted with positive=True (lane w708) or by a named solver: SCALARS [the solver_ code, then lsqr's
    # iterations of each target]
    var ridge = _kind(slot) == XL_MEMBER_RIDGE_CLASSIFIER
    if ridge and len(slot[].scalars) > 0:
        count = 3
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= count:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(slot) + " member state has " + String(count) + " fitted blocks")
        block = MEMBER_BLOCK_COEF if block == 0 else (MEMBER_BLOCK_INTERCEPT if block == 1 else (
            MEMBER_BLOCK_SCALARS if block == 2 else (XL_MEMBER_BLOCK_CV_RESULTS if rccv else (
            XL_MEMBER_BLOCK_SCORES if block == 3 else (
            XL_MEMBER_BLOCK_COEFS_PATHS if block == 4 else XL_MEMBER_BLOCK_LCV_ITERS)))))
    var words = Int(slot[].record.unsafe_ptr())
    if logcv and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0 and _logcv_view(slot, call, block):
        pass  # lane w708: an attribute in the layout use_legacy_attributes chose
    elif logcv and block == XL_MEMBER_BLOCK_LCV_ITERS:
        if len(slot[].gap) == 0:
            # a state saved before the counts were kept
            raise Error("AttributeError: '" + _name(slot) + "' object has no attribute 'n_iter_'")
        call[].dst = MemberMatrix(Int(slot[].gap.unsafe_ptr()), 1, len(slot[].gap), MEMBER_F64)
    elif block == MEMBER_BLOCK_COEF:
        call[].dst = MemberMatrix(words, slot[].outputs, slot[].features)
    elif block == MEMBER_BLOCK_INTERCEPT:
        call[].dst = MemberMatrix(words + 4 * slot[].outputs * slot[].features, 1, slot[].outputs)
    elif (logcv or rccv or count == 3) and block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif ridge and block == XL_MEMBER_BLOCK_SOLVER and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        slot[].cv_shape = [slot[].scalars[0] if count == 3 else 0.0]
        call[].dst = MemberMatrix(Int(slot[].cv_shape.unsafe_ptr()), 1, 1, MEMBER_F64)
    elif ridge and block == XL_MEMBER_BLOCK_RCLS_ITERS and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # n_iter_: no rows but after an 'lsqr' fit
        if len(slot[].scalars) > 1:
            call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()) + 8, 1, len(slot[].scalars) - 1, MEMBER_F64)
        else:
            call[].dst = MemberMatrix(0, 0, 0, MEMBER_NONE)
    elif (ridge or rccv) and block == XL_MEMBER_BLOCK_RCLS_INTERCEPT and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        call[].dst = MemberMatrix(words + 4 * slot[].outputs * slot[].features, 1,
                                  slot[].outputs if slot[].params[1] != 0.0 else 1)
    elif (ridge or rccv) and block == XL_MEMBER_BLOCK_RCLS_INTERCEPT_SHAPE and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        slot[].cv_shape = [Float64(slot[].outputs) if slot[].params[1] != 0.0 else -1.0]
        call[].dst = MemberMatrix(Int(slot[].cv_shape.unsafe_ptr()), 1, 1, MEMBER_F64)
    elif rccv and block == XL_MEMBER_BLOCK_CV_RESULTS:
        if len(slot[].path) == 0:
            # a fit without store_cv_results keeps none (scikit-learn sets cv_results_ only with it)
            raise Error("AttributeError: '" + _name(slot) + "' object has no attribute 'cv_results_'")
        # every sample's leave-one-out squared error of each coded target and alpha: n_samples rows of T x A words
        # (scikit-learn's (n_samples, n_targets, n_alphas), its extents the shape block below)
        var per = max(slot[].outputs * Int(slot[].params[4]), 1)
        call[].dst = MemberMatrix(Int(slot[].path.unsafe_ptr()), len(slot[].path) // per, per)
    elif rccv and block == XL_MEMBER_BLOCK_CV_SHAPE and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # cv_results_' extents [n_samples, n_targets, n_alphas] (the attribute's shape_block), once per shape read
        if len(slot[].path) == 0:
            raise Error("AttributeError: '" + _name(slot) + "' object has no attribute 'cv_results_'")
        var a_n = max(Int(slot[].params[4]), 1)
        var t_n = max(slot[].outputs, 1)
        slot[].cv_shape = [Float64(len(slot[].path) // (t_n * a_n)), Float64(t_n), Float64(a_n)]
        call[].dst = MemberMatrix(Int(slot[].cv_shape.unsafe_ptr()), 1, 3, MEMBER_F64)
    elif logcv and block == XL_MEMBER_BLOCK_SCORES and len(slot[].cv_scores) > 0:
        call[].dst = MemberMatrix(Int(slot[].cv_scores.unsafe_ptr()), slot[].cv_folds,
                                  Int(slot[].params[6]) * _lcv_paths(slot[].params), MEMBER_F64)
    elif logcv and block == XL_MEMBER_BLOCK_COEFS_PATHS:
        if len(slot[].paths) == 0:
            # a state saved before coefs_paths_ existed (scikit-learn's words for an attribute it does not have)
            raise Error("AttributeError: '" + _name(slot) + "' object has no attribute 'coefs_paths_'")
        # K' tables of folds x Cs rows, n_dof columns (rows K' folds Cs)
        var dof = slot[].features + (1 if slot[].params[1] != 0.0 else 0)
        call[].dst = MemberMatrix(Int(slot[].paths.unsafe_ptr()), len(slot[].paths) // max(dof, 1), dof)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(slot) + " member state holds no fitted block " + String(block))
    call[].block = block
    call[].out_cols = count
    call[].classes = slot[].classes


def _cls_import(slot: _SlotP, call: _CallP) raises:
    """COEF (T x features) and INTERCEPT (1 x T), then DONE with
    `call.classes`."""
    if call[].block == MEMBER_BLOCK_COEF or call[].block == MEMBER_BLOCK_INTERCEPT:
        _dense(call[].x, "a fitted block", _name(slot))
        var count = call[].x.rows * call[].x.cols
        var words = List[Float32](length=count, fill=0.0)
        unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
        slot[].fitted = False
        if call[].block == MEMBER_BLOCK_COEF:
            slot[].outputs = call[].x.rows
            slot[].features = call[].x.cols
            slot[].block = words^
        else:
            slot[].extra = List[Float64](length=count, fill=0.0)
            for j in range(count):  # driver-loop: over the fitted classes' intercepts (model structure)
                slot[].extra[j] = Float64(words[j])
    elif call[].block == MEMBER_BLOCK_SCALARS and (_kind(slot) == XL_MEMBER_LOGISTIC_CV
            or _kind(slot) == XL_MEMBER_RIDGE_CLASSIFIER_CV):
        var words = call[].x.rows * call[].x.cols
        # (LogisticRegressionCV: the label words end them, one or two a class more)
        var logcv = _kind(slot) == XL_MEMBER_LOGISTIC_CV
        if not call[].x.dense_host(MEMBER_F64) or (words <= _LCV_LABEL_ONE if logcv else words != 2):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + _name(slot) + " scalars block is " + (String("at least ") + String(
                _LCV_LABEL_ONE + 1) if logcv else String(2)) + " host float64 words")
        slot[].fitted = False
        slot[].scalars = List[Float64](length=words, fill=0.0)
        unsafe_memcpy(dest=slot[].scalars.unsafe_ptr(), src=_F64P(unsafe_from_address=call[].x.data), count=words)
    elif call[].block == XL_MEMBER_BLOCK_LCV_ITERS and _kind(slot) == XL_MEMBER_LOGISTIC_CV:
        # n_iter_ (lane w708; the last block of the SAVE walk after a fit): optional, float64 as `_cls_export` gives it
        var count = call[].x.rows * call[].x.cols
        if count > 0 and not call[].x.dense_host(MEMBER_F64):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the LogisticRegressionCV iteration counts are host float64 words")
        slot[].fitted = False
        slot[].gap = List[Float64](length=count, fill=0.0)
        if count > 0:
            unsafe_memcpy(dest=slot[].gap.unsafe_ptr(), src=_F64P(unsafe_from_address=call[].x.data), count=count)
    elif call[].block == MEMBER_BLOCK_SCALARS and _kind(slot) == XL_MEMBER_RIDGE_CLASSIFIER:
        # the solver_ code (lane w708) and lsqr's iterations; a state without the block is the closed-form solve's
        var words = call[].x.rows * call[].x.cols
        if not call[].x.dense_host(MEMBER_F64) or words < 1:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the RidgeClassifier scalars block is host float64 words, the solver's code first")
        slot[].fitted = False
        slot[].scalars = List[Float64](length=words, fill=0.0)
        unsafe_memcpy(dest=slot[].scalars.unsafe_ptr(), src=_F64P(unsafe_from_address=call[].x.data), count=words)
    elif call[].block == XL_MEMBER_BLOCK_CV_RESULTS and _kind(slot) == XL_MEMBER_RIDGE_CLASSIFIER_CV:
        # lane w550-a3: RidgeClassifierCV's cv_results_ (n_samples x (targets x alphas), float32 as `_cls_export` gives it)
        _dense(call[].x, "a fitted block", _name(slot))
        var count = call[].x.rows * call[].x.cols
        slot[].fitted = False
        slot[].path = List[Float32](length=count, fill=0.0)
        if count > 0:
            unsafe_memcpy(dest=slot[].path.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
    elif call[].block == XL_MEMBER_BLOCK_SCORES and _kind(slot) == XL_MEMBER_LOGISTIC_CV:
        # LogisticRegressionCV's scores_ (folds x Cs; block 3 of the SAVE walk after a fit). Lane SFIX-RESTORE:
        # before, the import refused it, so the walk of a fitted LogisticRegressionCV never restored. Float64 (lane w999)
        var count = call[].x.rows * call[].x.cols
        if count > 0 and not call[].x.dense_host(MEMBER_F64):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the LogisticRegressionCV scores are host float64 words")
        slot[].fitted = False
        slot[].cv_scores = List[Float64](length=count, fill=0.0)
        if count > 0:
            unsafe_memcpy(dest=slot[].cv_scores.unsafe_ptr(), src=_F64P(unsafe_from_address=call[].x.data), count=count)
        slot[].cv_folds = call[].x.rows
    elif call[].block == XL_MEMBER_BLOCK_COEFS_PATHS and _kind(slot) == XL_MEMBER_LOGISTIC_CV:
        # coefs_paths_ (lane w520-s1a; block 4 of the SAVE walk after a fit): optional, float32 as `_cls_export` gives it
        _dense(call[].x, "a fitted block", _name(slot))
        var count = call[].x.rows * call[].x.cols
        slot[].fitted = False
        slot[].paths = List[Float32](length=count, fill=0.0)
        if count > 0:
            unsafe_memcpy(dest=slot[].paths.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
    elif call[].block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(slot) + " member imports no fitted block " + String(call[].block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    var outputs = slot[].outputs
    var d = slot[].features
    if len(slot[].block) != outputs * d or len(slot[].extra) != outputs or outputs < 1:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + _name(slot) + " state needs its coefficient (T x features) and "
            + "intercept (1 x T) blocks")
    var k = call[].classes
    if k < 2 or (1 if k == 2 else k) != outputs:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(slot) + " state of " + String(outputs) + " decision rows needs its "
            + "class count at import")
    var record = List[Float32](length=outputs * d + outputs, fill=0.0)
    unsafe_memcpy(dest=record.unsafe_ptr(), src=slot[].block.unsafe_ptr(), count=outputs * d)
    if (_kind(slot) == XL_MEMBER_LOGISTIC_CV or _kind(slot) == XL_MEMBER_RIDGE_CLASSIFIER_CV) and len(
            slot[].scalars) < 2:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + _name(slot) + " state needs its scalars block")
    for j in range(outputs):  # driver-loop: over the fitted classes' intercepts (model structure)
        record[outputs * d + j] = Float32(slot[].extra[j])
    slot[].extra = List[Float64]()
    _keep_classes(slot, record^, outputs, d, k)
    slot[].fitted = True


# ---------------------------------------------------------------- several members in one request (lane w1431)
#: How a member's call names its rows (`_glm_members_shape`), by the entry's three forms (`_xlinear_member`): X in a
#: hand-off slot; the whole host X and a row index; host rows as they are
comptime _GLM_HANDED = 0
comptime _GLM_INDEXED = 1
comptime _GLM_WHOLE = 2


def _glm_members_shape(call: _CallP, slot_x: Bool) -> Int:
    """Whether `_fit_members` fits this member, and by which form (_GLM_*): a PoissonRegressor, GammaRegressor or
    TweedieRegressor with solver='newton-cholesky' and a cold start, no fit output, one target, over rows its lone fit
    would read without a refusal. -1: anything else (its lone fit's: solver='lbfgs', warm_start, every other kind of
    this member, a view the lone fit refuses in its own words). No word of the call or the state is changed. One store
    lookup."""
    var address = 0
    try:
        address = _STORE.lookup(call[].state)
    except:
        return -1
    var slot = _SlotP(unsafe_from_address=address)
    if _kind(slot) > 2 or call[].fit_output != 0 or call[].column_index.rows > 0:
        return -1
    # (the solver's word 0 is GLM_SOLVER_NEWTON, x_linear/glm_lbfgs.mojo; a warm start reads the state's last fit)
    if Int(fit_option(call, _FIT_OPTION_GLM_SOLVER)) != 0 or history_asked(call, _FIT_OPTION_WARM):
        return -1
    if call[].x.rows <= 0 or call[].x.cols < 1 or call[].y.cols != 1 or call[].y.rows != call[].x.rows:
        return -1
    var weighted = call[].weights.rows > 0
    if weighted and (call[].weights.rows != call[].x.rows or call[].weights.cols != 1):
        return -1
    if member_is_handoff(call[].x):
        if not slot_x or call[].row_index.rows > 0 or call[].x.dtype != MEMBER_F32 or call[].y.dtype != MEMBER_F32:
            return -1
        if not member_is_handoff(call[].y) and not call[].y.dense_host(MEMBER_F32):
            return -1
        if weighted and not member_is_handoff(call[].weights) and not call[].weights.dense_host(MEMBER_F32):
            return -1
        return _GLM_HANDED
    if not call[].x.dense_host(MEMBER_F32) or not call[].y.dense_host(MEMBER_F32):
        return -1
    if weighted and not call[].weights.dense_host(MEMBER_F32):
        return -1
    if call[].row_index.rows > 0:
        return _GLM_INDEXED if slot_x and call[].route.device == DEVICE_GPU else -1
    return _GLM_WHOLE


def _glm_members_alike(a: _CallP, b: _CallP) -> Bool:
    """Two members' calls name the same rows of X, targets and sample weights by the same words (one fold's
    candidates; the stride and the offset too: two members' views may be two parts of one array): what is made of those
    alone is the same words for both. Two dozen compares."""
    return (a[].x.data == b[].x.data and a[].x.rows == b[].x.rows and a[].x.cols == b[].x.cols
        and a[].x.home == b[].x.home and a[].x.dtype == b[].x.dtype
        and a[].x.stride == b[].x.stride and a[].x.offset == b[].x.offset
        and a[].row_index.data == b[].row_index.data and a[].row_index.rows == b[].row_index.rows
        and a[].row_index.home == b[].row_index.home and a[].row_index.dtype == b[].row_index.dtype
        and a[].row_index.stride == b[].row_index.stride and a[].row_index.offset == b[].row_index.offset
        and a[].y.data == b[].y.data and a[].y.rows == b[].y.rows and a[].y.home == b[].y.home
        and a[].y.dtype == b[].y.dtype and a[].y.stride == b[].y.stride and a[].y.offset == b[].y.offset
        and a[].weights.data == b[].weights.data and a[].weights.rows == b[].weights.rows
        and a[].weights.home == b[].weights.home and a[].weights.dtype == b[].weights.dtype
        and a[].weights.stride == b[].weights.stride and a[].weights.offset == b[].weights.offset
        and a[].scope == b[].scope and (a[].flags & MEMBER_X_UNTESTED) == (b[].flags & MEMBER_X_UNTESTED))


@no_inline
def _glm_members_request(entry: NativeDescriptorCall, mut glm: GlmMembers) raises -> Int:
    """XL_OP_FIT_MEMBERS of the x_linear entry. Out of line, so that `glm` is real memory across the entry's call: the
    entry writes its status words, `waits` and `queued` through the address."""
    var addresses: List[Int] = [Int(MutPointer(to=glm))]
    return native_descriptor_call(entry, XL_OP_FIT_MEMBERS, addresses, List[Int](), List[Float64]())


def _fit_members(carrier: _CallP) raises:
    """MEMBER_FIT_MEMBERS (core/abi/abi_members.mojo): the Newton fits of several generalized linear regressors by ONE
    request of the x_linear entry (XL_OP_FIT_MEMBERS, x_linear/glm_members.mojo: rounds of every live member's launches,
    one wait a round, each member stopping on its own test), each member's words its lone fit's.

    WHICH MEMBERS: `_glm_members_shape`. Every other is left MEMBERS_ALONE, untouched, for its lone fit.
    THE FOLD GROUPS: members whose calls name the same rows, targets and weights (`_glm_members_alike`). A group's rows
    are made ready ONCE on its first member's call, by the statements the entry and `_fit` run for its form (a hand-off
    X entered; the row index's rows taken on the device and the targets and weights through the index on the host,
    `_fold_op`; host rows as they are; then `_fit`'s checks and `_targets`, which lays the block [y | w] out), and that
    call is put back before the request, which reads the words kept of it. A member's power, link, alpha, tolerance,
    max_iter and fit_intercept are its own.
    WHAT A MEMBER IS ANSWERED: FITTED, its state as `_fit` leaves it; ALONE, where the entry did not serve the request
    or said so of the member (rows not finite, targets outside its loss's range: its lone fit raises its own words) or
    where making its group's rows ready refused (want of room, or what its lone fit says); FAILED where a fold's slot
    was not freed.
    THE ROOM: the groups whose rows are taken on the device go in runs that the device holds (`_glm_members_run`;
    core/session_room.mojo), each run's slots freed before the next.
    Never refuses the whole request. Cost: one request a run; per group one take or one entering; per
    member two store lookups, its result's words and the words of its state."""
    var request = member_members_of(carrier)
    var count = request[].count
    var slot_x = _route_slot_x(carrier)
    # 1. the members the request fits, and their fold groups
    var group_of = List[Int](length=count, fill=-1)
    var shapes = List[Int](length=count, fill=-1)
    var leads = List[Int]()  # per group: its first member
    for i in range(count):  # driver-loop: over the members (which the request fits, and whose rows they share)
        var call = member_members_call(request, i)
        var shape = _glm_members_shape(call, slot_x)
        if shape < 0:
            continue
        shapes[i] = shape
        var group = -1
        for k in range(len(leads)):  # driver-loop: over the groups so far (a set's folds)
            if _glm_members_alike(member_members_call(request, leads[k]), call):
                group = k
                break
        if group < 0:
            leads.append(i)
            group = len(leads) - 1
        group_of[i] = group
    var groups = len(leads)
    if groups == 0:
        return
    # 2. how many groups a run takes (THE ROOM): all of them where none is taken on the device here. The whole X the
    # rows are taken from lies there too: no more than two folds' rows, of two folds or more (glm/linear_member.mojo)
    var item = 0
    for k in range(groups):  # driver-loop: over the fold groups (the bytes their rows take)
        var lead = member_members_call(request, leads[k])
        if shapes[leads[k]] == _GLM_INDEXED:
            item = max(item, 4 * lead[].row_index.rows * lead[].x.cols)
    var per = groups
    if item > 0:
        per = max(session_room(groups + 2, item) - 2, 1)
    var from_group = 0
    while from_group < groups:  # driver-loop: over the runs of fold groups that the device's room holds
        var to_group = min(groups, from_group + per)
        _glm_members_run(carrier, from_group, to_group, leads, group_of, shapes)
        from_group = to_group


def _glm_members_run(carrier: _CallP, from_group: Int, to_group: Int, leads: List[Int], group_of: List[Int],
                     shapes: List[Int]) raises:
    """One run of `_fit_members`: the fold groups from_group .. to_group - 1, their rows made ready, ONE request of
    the entry, their members' answers, their fold slots given back. `leads`: per group its first member; per member
    `group_of` (-1: none) and `shapes` (_GLM_*). A group whose rows are refused is left ALONE: the refusal may be want
    of room, and a real one is said by the lone fit in its own words."""
    var request = member_members_of(carrier)
    var count = request[].count
    var groups = to_group - from_group
    # each group's rows made ready, once, on its first member's call (`_fit_members`' docstring)
    var refusals = List[String](length=groups, fill=String(""))
    var ready = List[Bool](length=groups, fill=False)
    var xs = List[Int](length=groups, fill=0)
    var ys = List[Int](length=groups, fill=0)
    var row_counts = List[Int](length=groups, fill=0)
    var col_counts = List[Int](length=groups, fill=0)
    var weighted = List[Bool](length=groups, fill=False)
    var folds = List[MemberFoldX]()
    var taken_y = List[List[UInt64]]()  # per group: its targets through the index (empty: none)
    var taken_w = List[List[UInt64]]()
    var blocks = List[List[Float32]]()  # per group: `_targets`' host block [y | w] (empty: none)
    var held = List[MemberLeft]()  # `_targets`' blocks laid out on the device, freed with this list
    var takes = 0
    for k in range(groups):  # driver-loop: over the run's fold groups (their rows and block, once each)
        var first = leads[from_group + k]
        var lead = member_members_call(request, first)
        var fold = MemberFoldX()
        var host_y = List[UInt64]()
        var host_w = List[UInt64]()
        var block = List[Float32]()
        var x0 = lead[].x
        var y0 = lead[].y
        var w0 = lead[].weights
        var index0 = lead[].row_index
        var keep = MemberHandoffSaved(x0, lead[].flags)
        var entered = False
        try:
            var slot = _SlotP(unsafe_from_address=_STORE.lookup(lead[].state))
            var estimator = _name(slot)
            if shapes[first] == _GLM_HANDED:
                keep = member_handoff_enter(lead, estimator)
                entered = True
            elif shapes[first] == _GLM_INDEXED:
                member_fold_x_open(lead, fold, estimator)
                takes += 1
                lead[].x = MemberMatrix(fold.word(), fold.rows, fold.cols)
                lead[].y = member_fold_take_into(y0, fold, host_y)
                if w0.rows > 0:
                    member_weight_rows(w0, x0.rows, estimator)
                    lead[].weights = member_fold_take_into(w0, fold, host_w)
                lead[].row_index = MemberMatrix()
            # `_fit`'s statements before its request
            _whole(lead, estimator)
            _dense(lead[].x, "X", estimator)
            _dense(lead[].y, "y", estimator)
            var n = lead[].x.rows
            var d = lead[].x.cols
            linear_index_bounds(estimator, n, d + 1, 1)
            var has_sw = 0
            ys[k] = _targets(lead, _kind(slot), n, estimator, block, has_sw, held)
            xs[k] = lead[].x.data
            row_counts[k] = n
            col_counts[k] = d
            weighted[k] = has_sw == 1
            ready[k] = True
        except:
            pass  # (MEMBERS_ALONE: the group's members' lone fits say what is refused, or fit with the device to themselves)
        # the call as its caller made it: the request reads the words kept above
        if entered:
            keep.restore(lead)
        else:
            lead[].x = x0
            lead[].y = y0
            lead[].weights = w0
            lead[].row_index = index0
        folds.append(fold^)
        taken_y.append(host_y^)
        taken_w.append(host_w^)
        blocks.append(block^)
    # the request: a group's members behind it, each with the lone request's words (`_fit`: p[2] max_iter, p[1]
    # fit_intercept, p[3] the link, p[4] power, p[5] alpha, p[6] tol) and its state forgotten as a fit begins (a member
    # answered ALONE is fitted in this state by its lone fit, which begins by forgetting it too)
    var glm = GlmMembers()
    var order = List[Int](capacity=count)  # the request's members, by their numbers in the caller's
    var results = List[List[Float32]](capacity=count)
    for k in range(groups):  # driver-loop: over the run's fold groups (the request's rows)
        if not ready[k]:
            continue
        glm.fold(xs[k], ys[k], row_counts[k], col_counts[k], weighted[k])
        for i in range(leads[from_group + k], count):  # driver-loop: over the members (this group's, in the caller's order)
            if group_of[i] != from_group + k:
                continue
            var slot = _SlotP(unsafe_from_address=_STORE.lookup(member_members_call(request, i)[].state))
            var p = slot[].params.copy()
            slot[].forget()
            results.append(List[Float32](length=col_counts[k] + 3, fill=0.0))
            glm.member(Int(p[2]), 1 if p[1] != 0.0 else 0, Int(p[3]), p[4], p[5], p[6],
                       Int(results[len(results) - 1].unsafe_ptr()))
            order.append(i)
    # ONE request of the entry: every group and member of the run in its rounds
    var served = 1
    if len(order) > 0:
        try:
            served = _glm_members_request(carrier[].route.entry.call, glm)
        except:
            served = 1  # (each member's lone fit says what the entry refused)
    # the members' states, as `_fit` keeps a result
    for r in range(len(order)):  # driver-loop: over the request's members (their fitted states)
        var i = order[r]
        if served != 0 or glm.status[r] != GLM_MEMBER_FITTED:
            continue  # MEMBERS_ALONE: its lone fit
        try:
            var slot = _SlotP(unsafe_from_address=_STORE.lookup(member_members_call(request, i)[].state))
            var d = col_counts[group_of[i] - from_group]
            _keep_block(slot, results[r], d)
            slot[].scalars = [Float64(results[r][d]), Float64(Int(results[r][d + 1]))]
            slot[].fitted = True
            member_members_answer(request, i, MEMBERS_FITTED)
        except error:
            member_members_refuse(request, i, String(error))
    # the groups' fold slots given back (after the request's waits: its rounds read them)
    for k in range(groups):  # driver-loop: over the run's fold groups (their slots freed)
        try:
            member_fold_x_close(folds[k])
        except error:
            if ready[k]:
                refusals[k] = "RuntimeError: a generalized linear member's fold slot was not freed: " + String(error)
    for i in range(count):  # driver-loop: over the members (a group's whose slot was not freed, as its lone fit)
        var k = group_of[i] - from_group
        if group_of[i] >= 0 and k >= 0 and k < groups and refusals[k].byte_length() > 0:
            member_members_refuse(request, i, refusals[k].copy())
    request[].waits += glm.waits + takes
    request[].queued = max(request[].queued, glm.queued)
    # read through their addresses by the request above
    _ = len(results)
    _ = len(taken_y)
    _ = len(taken_w)
    _ = len(blocks)
    _ = len(held)  # (and the blocks laid out on the device, freed here)
    _ = len(glm.status)


# ---------------------------------------------------------------- several members' own scores (lane w1445)
def _glm_scores_shape(call: _CallP, slot_x: Bool) -> Int:
    """Whether `_score_members` scores this member, and by which form (_GLM_*): a fitted PoissonRegressor, GammaRegressor or
    TweedieRegressor over rows of its own width, with targets and weights on the host. -1: anything else (its lone score's).
    One store lookup; no word of the call or the state is changed."""
    try:
        var slot = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
        if _kind(slot) > 2 or not slot[].fitted or slot[].features != call[].x.cols:
            return -1
    except:
        return -1
    if (call[].column_index.rows > 0 or call[].x.rows <= 0 or call[].y.cols != 1 or call[].y.rows != call[].x.rows
            or not call[].y.dense_host(MEMBER_F32)):
        return -1
    if call[].weights.rows > 0 and (call[].weights.rows != call[].x.rows or call[].weights.cols != 1
                                     or not call[].weights.dense_host(MEMBER_F32)):
        return -1
    if member_is_handoff(call[].x):
        return _GLM_HANDED if slot_x and call[].row_index.rows == 0 and call[].x.dtype == MEMBER_F32 else -1
    if not call[].x.dense_host(MEMBER_F32):
        return -1
    if call[].row_index.rows > 0:
        return _GLM_INDEXED if slot_x else -1
    return _GLM_WHOLE


def _score_members(carrier: _CallP) raises:
    """MEMBER_OP_SCORE of several generalized linear regressors (core/abi/abi_members.mojo THE SCORES): the members that read
    the same rows, y and weights (a wave's candidates over one side of one fold) by ONE request of the deviance entry
    (XL_OP_DEVIANCE_MEMBERS: X, y and the weights there once, a model's own launches, one wait). A member's bits are its lone
    score's (x_linear/deviance_device.mojo `deviance_members_device` says why). ALONE: a member `_glm_scores_shape` leaves
    out, a group of one, a member whose targets lie outside its loss's range, and every member of a group whose rows or
    weights were refused: its lone score says it in its own words."""
    var request = member_members_of(carrier)
    var count = request[].count
    var slot_x = _route_slot_x(carrier)
    var group_of = List[Int](length=count, fill=-1)
    var shapes = List[Int](length=count, fill=-1)
    var leads = List[Int]()
    var sizes = List[Int]()
    for i in range(count):  # driver-loop: over the members (which the request scores, and whose rows they share)
        var call = member_members_call(request, i)
        shapes[i] = _glm_scores_shape(call, slot_x)
        if shapes[i] < 0:
            continue
        var group = -1
        for k in range(len(leads)):  # driver-loop: over the groups so far (a wave's sides)
            if _glm_members_alike(member_members_call(request, leads[k]), call):
                group = k
                break
        if group < 0:
            leads.append(i)
            sizes.append(0)
            group = len(leads) - 1
        group_of[i] = group
        sizes[group] += 1
    for k in range(len(leads)):  # driver-loop: over the groups (one request of the entry each)
        if sizes[k] < 2:
            continue
        var members = List[Int](capacity=sizes[k])
        for i in range(leads[k], count):  # small-loop(the members of this group)
            if group_of[i] == k:
                members.append(i)
        _glm_score_group(request, shapes[leads[k]], members)


def _glm_score_group(request: MembersAt, shape: Int, members: List[Int]) raises:
    """One group of `_score_members`: `members`, by their numbers in the request, the first one's call named for the group's
    rows, by the form `shape`. Raises only where the rows' slot was not freed (the operation's refusal)."""
    var lead = member_members_call(request, members[0])
    var estimator = _name(_SlotP(unsafe_from_address=_STORE.lookup(lead[].state)))
    var x = lead[].x
    var y = lead[].y
    var weights = lead[].weights
    var index = lead[].row_index
    var keep = MemberHandoffSaved(x, lead[].flags)
    var entered = False
    var fold = MemberFoldX()
    var host_y = List[UInt64]()
    var host_w = List[UInt64]()
    try:
        if shape == _GLM_HANDED:
            keep = member_handoff_enter(lead, estimator)
            entered = True
        elif shape == _GLM_INDEXED:
            # `_fold_op`'s statements
            member_fold_x_open(lead, fold, estimator)
            lead[].x = MemberMatrix(fold.word(), fold.rows, fold.cols)
            lead[].y = member_fold_take_into(y, fold, host_y)
            if weights.rows > 0:
                member_weight_rows(weights, x.rows, estimator)
                lead[].weights = member_fold_take_into(weights, fold, host_w)
            lead[].row_index = MemberMatrix()
        # `_glm_score`'s statements before its request
        _whole(lead, estimator)
        _dense(lead[].x, "X", estimator)
        _dense(lead[].y, "y", estimator)
        var rows = lead[].x.rows
        linear_rows_bound(estimator, rows)
        if not host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=lead[].y.data), rows):
            raise Error("ValueError: mojolearn score: y_true contains NaN or infinity")
        var of_rows = 0
        if lead[].weights.rows > 0:
            member_weight_rows(lead[].weights, rows, estimator)
            reg_check_weights(lead[].weights.data, rows, "score")
            of_rows = lead[].weights.data
        var status = List[Int32](length=1, fill=0)
        var blocks = List[Int](capacity=len(members))
        var links = List[Bool](capacity=len(members))
        var powers = List[Float64](capacity=len(members))
        for t in range(len(members)):  # driver-loop: over the group's members (their coefficients, link and power)
            var slot = _SlotP(unsafe_from_address=_STORE.lookup(member_members_call(request, members[t])[].state))
            blocks.append(Int(slot[].block.unsafe_ptr()))
            links.append(slot[].params[3] == 1.0)
            powers.append(slot[].params[4])
        var said = xl_deviance_members_run(lead[].route.entry.call, lead[].x.data, lead[].y.data, of_rows, rows, lead[].x.cols,
            Int(status.unsafe_ptr()) if (lead[].flags & MEMBER_X_UNTESTED) != 0 else 0, blocks, links, powers)
        request[].waits += 1
        request[].queued = max(request[].queued, len(members))
        if status[0] == 0:  # (else every member's lone score refuses X)
            for t in range(len(members)):  # driver-loop: over the group's members (their scores)
                if said[t].ranged:
                    member_members_call(request, members[t])[].value = said[t].d2
                    member_members_answer(request, members[t], MEMBERS_FITTED)
    except:
        pass  # (MEMBERS_ALONE: the members not answered are scored by their lone calls, which refuse in their own words)
    if entered:
        keep.restore(lead)
    lead[].x = x
    lead[].y = y
    lead[].weights = weights
    lead[].row_index = index
    member_fold_x_finish(fold, estimator, String(""))
    _ = len(host_y)  # the group's words, read by the request above
    _ = len(host_w)


def _xlinear_member(operation: Int, address: Int) raises -> Int:
    var call = _CallP(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        call[].reads = MEMBER_READS_Y_COLUMNS | MEMBER_READS_Y_SPLIT
        # A live state answers for its kind and settings; without one the
        # NEW words do when given (kind-exact, item 17), else the union.
        if call[].state == 0:
            if not call[].params or call[].param_count < 1:
                return _capabilities(-1)
            var words = _F64P(unsafe_from_address=call[].params)
            var named = Int(words[unsafe_offset=0])
            # RidgeCV takes weights on every cv (lane mf-split5: a weighted
            # integer cv runs the split path over KFold's folds, as the door).
            return _capabilities(named) | _reads_given(named, words, call[].param_count)
        var asked = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
        if _kind(asked) <= 2 and call[].route.device == DEVICE_GPU and xl_members_held(call[].route.entry.call):
            # (lane w1431) KIND-EXACT, of a live PoissonRegressor, GammaRegressor or TweedieRegressor state: several
            # members in one request (`_fit_members`), said only on a GPU route whose image serves the request
            # (XL_HAS_FIT_MEMBERS), so a caller makes no state and gathers no row for a request it would be refused.
            # Two compares a capability question of a live state; of these three kinds on a GPU one flags question more
            call[].reads = MEMBER_READS_Y_COLUMNS | MEMBER_READS_Y_SPLIT | MEMBER_READS_MEMBERS
            if xl_score_members_held(call[].route.entry.call):
                call[].reads |= MEMBER_READS_SCORE_MEMBERS  # (lane w1445: and their own scores, `_score_members`)
        # (MEMBER_CODES_OF_DECISION: predict is x_linear/dispatch.mojo `decision_code_row` of decision_function's words)
        var bits = _capabilities(_kind(asked)) | (MEMBER_CODES_OF_DECISION if _classifier(_kind(asked)) else 0)
        bits |= _reads_given(_kind(asked), _F64P(unsafe_from_address=Int(asked[].params.unsafe_ptr())),
                             len(asked[].params))
        # MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE (lane vdf-scope-linear2):
        # every x_linear fit and decision of an image with XL_HAS_SLOT_X reads
        # THE FOLD X WORD; `_fold_op`.
        if _route_slot_x(call):
            bits |= MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE
            # THE DEVICE HAND-OFF (lane w29-device-io): the same fits and queries read a hand-off X (below)
            # and leave a prediction in a hand-off dst (lane w1041; `xlinear_member_v2`)
            bits |= MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_DST_PREDICT
            # (lane w1090f) every kind's fit reads its y there too, and the kinds that take sample weights read those
            bits |= MEMBER_DEVICE_Y_FIT | (MEMBER_DEVICE_W_FIT if _weighted(_kind(asked)) else 0)
        return bits
    if operation == MEMBER_OP_NEW:
        if not call[].params or call[].param_count < 1:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an x_linear member takes its kind as parameter word 0")
        var words = _F64P(unsafe_from_address=call[].params)
        var kind = Int(words[unsafe_offset=0])
        var count = xl_member_param_count(kind)
        if kind == XL_MEMBER_RIDGE_CV and call[].param_count >= 5:
            count = 5 + Int(words[unsafe_offset=4])
        if _enetcv(kind) and call[].param_count >= 10:
            # lane w689: + selection and random_state, the last two words (x_linear/xlinear_schema.mojo's finish)
            count = 10 + Int(words[unsafe_offset=9]) + (Int(words[unsafe_offset=7]) if words[unsafe_offset=8] != 0.0 else 0) + 2
        if kind == XL_MEMBER_LOGISTIC_CV and call[].param_count >= 7:
            # the Cs, then the l1_ratios' count (-1 none), the penalty's code, the solver's and the ratios (lane w999)
            var ratios_at = 7 + Int(words[unsafe_offset=6])
            count = ratios_at + 3
            if call[].param_count > ratios_at and words[unsafe_offset=ratios_at] > 0.0:
                count += Int(words[unsafe_offset=ratios_at])
        if kind == XL_MEMBER_RIDGE_CLASSIFIER_CV and call[].param_count >= 5:
            count = 5 + Int(words[unsafe_offset=4])  # lane w550-a3: the alphas, then the class-weight tail
        if Float64(kind) != words[unsafe_offset=0] or count == 0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown x_linear member kind")
        # RidgeClassifier (and RidgeClassifierCV, lane w550-a3), and LogisticRegressionCV with a dict (word 5 = 2):
        # and a class-weight tail (lane mf-adm3)
        var tailed = (kind == XL_MEMBER_RIDGE_CLASSIFIER or kind == XL_MEMBER_RIDGE_CLASSIFIER_CV
            or (kind == XL_MEMBER_LOGISTIC_CV and count > 7 and words[unsafe_offset=5] == 2.0))
        if tailed and call[].param_count >= count + MEMBER_CW_HEAD:
            count = call[].param_count
        if call[].param_count != count:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an x_linear member of kind " + String(kind) + " takes " + String(count)
                + " parameters")
        if kind <= 2 and words[unsafe_offset=3] != 0.0 and words[unsafe_offset=3] != 1.0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an x_linear GLM link word is 0 (identity) or 1 (log)")
        var params = List[Float64](length=count, fill=0.0)
        unsafe_memcpy(dest=params.unsafe_ptr(), src=words, count=count)
        call[].state = _mint(params^)
        return 0
    if operation == MEMBER_OP_FREE:
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        # With a state the state answers; without one the NEW words (the
        # kind) and the caller's class count do (MEMBER-ABI-V2 item 10).
        var asked_kind = -1
        var classes = 0
        var targets = 0
        if call[].state != 0:
            var held = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
            asked_kind = _kind(held)
            classes = held[].classes
            targets = held[].outputs
        elif call[].params and call[].param_count >= 1:
            asked_kind = Int(_F64P(unsafe_from_address=call[].params)[unsafe_offset=0])
            classes = call[].classes
        var op = call[].flags
        if asked_kind >= 0:
            # An operation the kind lacks is refused, never sized.
            var can = _capabilities(asked_kind)
            var served = ((op == MEMBER_OP_PREDICT and (can & MEMBER_CAN_PREDICT) != 0)
                or (op == MEMBER_OP_DECISION and (can & MEMBER_CAN_DECISION) != 0)
                or (op == MEMBER_OP_PREDICT_PROBA and (can & MEMBER_CAN_PREDICT_PROBA) != 0)
                or (op == MEMBER_OP_TRANSFORM and (can & MEMBER_CAN_TRANSFORM) != 0)
                or (op == MEMBER_OP_PREDICT_STD and (can & MEMBER_CAN_PREDICT_STD) != 0))
            if not served:
                member_unsupported("an x_linear member of kind " + String(asked_kind), op)
        call[].out_cols = 1
        call[].classes = 0
        # Regressors and IsotonicRegression's transform: float32; a
        # classifier's predict: int32 codes; its decision and proba: float32.
        call[].out_dtype = MEMBER_F32
        if asked_kind >= 0 and _classifier(asked_kind):
            call[].classes = classes
            if op == MEMBER_OP_PREDICT:
                call[].out_dtype = MEMBER_I32
            elif op == MEMBER_OP_DECISION:
                call[].out_cols = max(1, 1 if classes == 2 else classes)
            elif op == MEMBER_OP_PREDICT_PROBA:
                call[].out_cols = max(1, classes)
        elif asked_kind == XL_MEMBER_RIDGE_CV:
            # rows x targets (lane w708): the state's, or without one the shape word `y.cols`
            call[].out_cols = targets if targets > 0 else max(call[].y.cols, 1)
        elif asked_kind < 0 and op == MEMBER_OP_PREDICT:
            call[].out_dtype = MEMBER_DTYPE_UNSAID  # the kind decides (codes or values)
        return 0
    var slot = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
    if member_is_handoff(call[].x) and operation != MEMBER_OP_EXPORT and operation != MEMBER_OP_IMPORT:
        # THE DEVICE HAND-OFF (lane w29-device-io): the slot's fold word, read by the entries `_fold_op` feeds
        var saved = member_handoff_enter(call, _name(slot))
        try:
            _op(slot, call, operation)
        finally:
            saved.restore(call)
        return 0
    if (call[].row_index.rows > 0 and call[].column_index.rows == 0 and call[].route.device == DEVICE_GPU
            and operation != MEMBER_OP_EXPORT and operation != MEMBER_OP_IMPORT):
        _fold_op(slot, call, operation)
        return 0
    _op(slot, call, operation)
    return 0


def _fold_op(slot: _SlotP, call: _CallP, operation: Int) raises:
    """An operation over the rows `call.row_index` of the WHOLE host X
    (core/member_fold_x.mojo): X resident in the caller's scope, the fold's
    rows taken on the device and read by the x_linear fit and decision
    entries (THE FOLD X WORD); y (values or int32 class codes), THE GIVEN y
    and the weights are the base's columns taken bitwise through the index on
    the host. Every fit and query reads the fold slot (lane vdf-scope-linear3:
    RidgeCV's split path takes each split's rows from it on the device).
    Views restored before this returns or raises."""
    var estimator = _name(slot)
    var x = call[].x
    var y = call[].y
    var given = call[].y_given
    var weights = call[].weights
    var index = call[].row_index
    var fold = MemberFoldX()
    var host_y = List[UInt64]()
    var host_g = List[UInt64]()
    var host_w = List[UInt64]()
    var failure = String("")
    try:
        member_fold_x_open(call, fold, estimator)
        call[].x = MemberMatrix(fold.word(), fold.rows, fold.cols)
        if y.rows > 0 and (operation == MEMBER_OP_FIT or operation == MEMBER_OP_SCORE):
            if not y.dense_host(y.dtype) or y.rows != x.rows:
                raise Error("ValueError: X and y have different numbers of rows")
            call[].y = member_fold_take_into(y, fold, host_y)
        if given.given() and given.rows == x.rows and given.dense_host(given.dtype):
            call[].y_given = member_fold_take_into(given, fold, host_g)
        if weights.rows > 0:
            member_weight_rows(weights, x.rows, estimator)
            call[].weights = member_fold_take_into(weights, fold, host_w)
        call[].row_index = MemberMatrix()
        _op(slot, call, operation)
    except error:
        failure = String(error)
    call[].x = x
    call[].y = y
    call[].y_given = given
    call[].weights = weights
    call[].row_index = index
    member_fold_x_finish(fold, estimator, failure^)
    _ = host_y^
    _ = host_g^
    _ = host_w^


def _op(slot: _SlotP, call: _CallP, operation: Int) raises:
    if _classifier(_kind(slot)):
        if operation == MEMBER_OP_FIT:
            var held = List[MemberLeft]()  # (lane w1090f: the slots the fit makes, freed when its body has returned)
            _cls_fit(slot, call, held)
            _ = len(held)
        elif operation == MEMBER_OP_EXPORT and call[].block == MEMBER_BLOCK_NOTICES and (
                call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
            call[].dst = MemberMatrix(Int(slot[].notices.unsafe_ptr()), len(slot[].notices) // MEMBER_NOTICE_WORDS,
                                      MEMBER_NOTICE_WORDS, MEMBER_F64)
        elif operation == MEMBER_OP_PREDICT:
            _cls_predict(slot, call)
        elif operation == MEMBER_OP_DECISION:
            _cls_decision(slot, call)
        elif operation == MEMBER_OP_PREDICT_PROBA:
            _cls_proba(slot, call)
        elif operation == MEMBER_OP_SCORE:
            _cls_score(slot, call)
        elif operation == MEMBER_OP_EXPORT:
            _cls_export(slot, call)
        elif operation == MEMBER_OP_IMPORT:
            _cls_import(slot, call)
        else:
            member_unsupported(_name(slot), operation)
        return
    if operation == MEMBER_OP_FIT:
        var held = List[MemberLeft]()  # (lane w1090f: the slots the fit makes, freed when its body has returned)
        _fit(slot, call, held)
        _ = len(held)
    elif operation == MEMBER_OP_EXPORT and call[].block == MEMBER_BLOCK_NOTICES and (
            call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        call[].dst = MemberMatrix(Int(slot[].notices.unsafe_ptr()), len(slot[].notices) // MEMBER_NOTICE_WORDS,
                                  MEMBER_NOTICE_WORDS, MEMBER_F64)
    elif operation == MEMBER_OP_PREDICT:
        _predict(slot, call)
    elif operation == MEMBER_OP_TRANSFORM and _kind(slot) == XL_MEMBER_ISOTONIC:
        _predict(slot, call)
    elif operation == MEMBER_OP_PREDICT_STD:
        _predict_std(slot, call)
    elif operation == MEMBER_OP_SCORE:
        _score(slot, call)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_name(slot), operation)


def xlinear_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the x_linear regressors (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var given = member_call_at(address)
        var left = MemberHandedDst(given, operation)
        var word = 0
        try:
            if left.given:
                var held = _STORE.state(given[].state)
                left.refuse(_name(held), operation == MEMBER_OP_PREDICT and _classifier(_kind(held)),
                            (given[].flags & MEMBER_FAMILY_QUERY) != 0)
                left.open_slot(given)
            word = _xlinear_member(operation, address)
        finally:
            left.close(given)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
