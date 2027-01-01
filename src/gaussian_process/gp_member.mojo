# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The member entry of the Gp family (MEMBER_FAMILY_GP = 23, schema
`MEMBER_ABI`; recipe MEMBER-ABI-V2.md, form core/kernel_ridge_member.mojo).
Python-free RUN: it dispatches to the family's typed GP provider requests
(core/gp_native_api.mojo `GPDriver`: `gpr_optimize`, `gpr_fit`, `gpr_query`;
`gpc_fit_all` / `gpc_fit`, `gpc_query_all` / `gpc_query`, `gpc_combine`)
and the typed target normalization (core/gp_native_normalization.mojo
`gp_normalize_targets`), with every entry read from `call[].route`.

KINDS: 0 GaussianProcessRegressor, 1 GaussianProcessClassifier.

NEW PARAMETER WORDS (float64; header of 12, then the kernel's postfix table):
  0 kind
  1 regressor: alpha (the estimator's `_alpha`, the starting ridge);
    classifier: max_iter_predict (>= 1).
  2 regressor: normalize_y (0 / 1); classifier: warm_start (0 / 1, lane w706)
  3 optimize (1: optimizer='fmin_l_bfgs_b' and the kernel has free
    hyperparameters; 0: the kernel is used as given)
  4 n_restarts_optimizer
  5 seed, low 32 bits; 6 seed, high 32 bits (random_state; None is 0)
  7 regressor: n_targets (0: None; lane w708): the targets of the PRIOR a query before the first fit answers, and
    the count a fit's y must have (`_fit`); classifier: 1 multi_class='one_vs_one' (lane w849, THE PAIRS), 0 one-vs-rest
  8 N, postfix node count; 9 S, length-scale word count; 10 F, free
    hyperparameter values; 11 B, bound words (2 per free value)
  then kinds[N] (node kind codes), parameters[N] (each node's parameter),
  lengths[N] (each node's length-scale count), scales[S] (in node order),
  targets[N] (0 fixed node, 1 a free node whose value is its parameter,
  2 a free node whose values are its length scales, 3 / 4 a node whose first
  / second length scale alone is free: lane w737), bounds[B] (lower,
  upper per free value, in postfix order).
  Total: 12 + 4 N + S + B words.

ROUTE SLOTS: `route.entry` the GP provider table entry (`route.mode`,
`route.flags` = its capability word GP_CAP_*); `route.second` the scaler
provider entry and `route.third` the preprocessing program entry (both set
only when normalize_y is 1). No metrics slot: score is not published (the
caller's metric, as for SVR).

THE REGRESSOR'S TARGETS (lane w708a): FIT y float32 rows x T. T >= 2: one
kernel and one factor, y_train_ and alpha_ rows x T, every query's output
T columns a row (COVARIANCE rows x (rows T), SAMPLE rows x (T n)) at the
targets' own means and deviations; one target is every "rows x 1" below.

VIEWS: FIT x float32 (rows x features), y float32 (rows x 1), dense host
views, no weights, no row / column index, no fit_output. PREDICT and
PREDICT_STD: x float32 (rows x features) -> dst float32 (rows x 1): the
predictive mean / the predictive standard deviation. PREDICT_STD with `y`
given (a rows x 1 host float32 view) also writes the same query's mean
there (predict(return_std=True)'s pair from one query), and with `weights` given
(rows x 1 host int32) the per-row clamp flags there, their count in
`call.value` (the public `clamped_`, `n_clamped_`). MEMBER_X_TESTED (FIT,
the queries): the caller's admission tested X (and the fit's y): no host
scan. MEMBER_FAMILY_QUERY: the regressor's covariance,
sample_y and log_marginal_likelihood(theta) (THE FAMILY QUERIES, below
`_query`). Classifier (same wave): MEMBER_X_TESTED (FIT, the queries), PREDICT into an int64 `dst` (the
entries' codes as they are), MEMBER_FAMILY_QUERY 4 latent_mean_and_variance
(`_gpc_latent_query`). Lane typed-core-L2, wave 4f; all default off.
Classifier: FIT y = int32 class codes 0 .. classes-1 (rows x 1;
`call.classes` at fit, at least 2). PREDICT -> dst int32 codes (rows x 1);
PREDICT_PROBA -> dst float64 (rows x classes). One binary Laplace fit
(class 1 against 0) for two classes, else one per class (one-vs-rest).

LIFETIME (both kinds): the fitted state borrows the caller's fit X view as X_train_ (no
copy at fit; the provider's resident lease reads it on the GPU route), and,
when normalize_y is 0, its y view as y_train_. The caller keeps both alive
and unchanged until this state's next FIT, IMPORT or FREE. IMPORT copies.
A FIT with a row index (FOLDS, `_fold_op`) borrows nothing: X_train_ is the
fold's device slot the state keeps, y_train_ the state's own taken words.

FOLDS (lane vdf-scope-gp): MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE on a GPU
route whose fit and queries all read a device fold slot (`_route_fold`).

CLASSIFIER BLOCKS (MEMBER_BLOCK_BY_INDEX order; m = binary fits): 0 scalars
(16 float64: kind, rows, features, classes, m, max_iter_predict, the
log_marginal_likelihood_value_ (`_gpc_lml_value`, lane M-GP), then 0,
word 15 = N); 1 X_train_ (rows x features f32); 2 the fits' y_train_ (m x
rows f32); 3 their L_ (m * rows x rows f32); 4 pi_ (m x rows); 5 W_sr_ (m x
rows); 6 kernel node parameters (N f32); 7 length scales (max(1, S) f32);
8 the fits' (log marginal likelihood, n_iter, nb) (m x 3 f64); 9 the kept
modes (m x rows f32) and 10 the fits' own kernels (m x (N + length scales)
f32), each 0 rows when there are none (lane w708a).

REGRESSOR BLOCKS (MEMBER_BLOCK_BY_INDEX order): 0 scalars (16 float64: kind, rows,
features, info, nb, logdet, y.alpha, log marginal likelihood, y mean, y std,
normalize_y, alpha used, optimized, F, optimizer runs, N); 1 X_train_
(rows x features f32); 2 y_train_ (rows x T f32, normalized when normalize_y);
3 L_ (rows x rows f32); 4 alpha_ (rows x T f32); 5 the fitted kernel's node
parameters (N f32); 6 its length scales (max(1, S) f32); 7 theta (F f64);
8 the optimized free values (F f64); 9 the optimizer runs (runs x 4 f64:
the provider's restart records); 10 the targets' means, then deviations (2 x T
f64). Blocks 7 to 9 are empty when not optimized.
FIT NOTICES (`MEMBER_BLOCK_NOTICES`, by name, MEMBER_CAN_NOTICES): the regressor's
ridge retries as one `MEMBER_NOTICE_GP_RIDGE` (starting alpha, alpha used); the
caller raises the RuntimeWarnings (core/member_notices.mojo).

SERIAL BY NATURE: one member call drives one provider request at a time
(the optimizer's restarts and the factorization run inside the provider,
on every core / the GPU); a caller runs its members in parallel.
"""
from core.abi.abi_reads import MEMBER_READS_Y_COLUMNS, MEMBER_READS_STD, MEMBER_READS_UNFITTED
from std.memory import unsafe_memcpy, unsafe_memset_zero
from std.sys.info import size_of
from std.math import inf
from std.atomic import Atomic, Ordering
from core.admitted_refusals import admitted_finite_wording, admitted_finite_refuse
from core.entry_table import EntryRef, entry_ref_unresolved
from gaussian_process.gp_native_api import (
    GPDriver, GPRFitRequest, GPRQueryRequest, GPROptimizeRequest,
    GPRCovarianceRequest, GPRSampleRequest, GPRGradientRequest, GPThetaRequest,
    GPCFitRequest, GPCFitAllRequest, GPCQueryRequest, GPCQueryAllRequest, GPCCombineRequest,
    GP_CAP_OVR, GP_CAP_POINTER, GP_CAP_RESIDENT,
    # lane w708: the prior before a fit; the classifier's likelihood at a theta
    GPRPriorRequest, GPCLikelihoodRequest,
    GP_PRIOR_STD, GP_PRIOR_COVARIANCE, GP_PRIOR_SAMPLE,
)
from gaussian_process.checks.sample_y import gp_sample_y_validate  # lane w708: n_samples' refusal before a fit
from gaussian_process.gp_native_fit_summary import GPCFitSummary
from gaussian_process.gp_schema import gp_spec_is_state, gp_spec_counts, GP_SPEC_HEAD
from gaussian_process.gp_schema import gp_compound_parts, GP_SPEC_COMPOUND  # lane w708b
from gaussian_process.gp_schema import (  # lane w737
    GP_TARGET_FIRST, GP_TARGET_NONE, GP_TARGET_SCALES, gp_spec_hyper_json, gp_spec_of_node, gp_spec_reads_vectors,
    gp_target_values,
)
from gaussian_process.gp_leaf_cells import GP_K_DOT, GP_K_PAIRWISE, GP_K_POW
from gaussian_process.gp_native_api import (
    GPKernelRequest, GPCOptimizeRequest, GP_KERNEL_DIAGONAL, GP_KERNEL_HESSIAN, GP_KERNEL_MATRIX,
)
from kernel_methods.kernel_cells import PK_ADDITIVE_CHI2, PK_CHI2, PK_RBF
from checks.numerics import identical_exp64
from core.family_cast_impl import family_min_f32
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_list_ptr, host_predict_chunk, host_predict_task_count_work
from core.abi.abi_layouts import MEMBER_STEPS_RANK4_BASE, MEMBER_STEPS_RANK4_SPAN
from gaussian_process.gp_kernel_public_native_run import _kernel_log
from gaussian_process.gp_native_normalization import (
    GPRNormalizeRequest, gp_normalize_target_columns, gp_normalize_targets,
)
from gaussian_process.gp_native_storage import GPKernelStorage, GPCQueryScratch
from gaussian_process.gp_optim_items import gp_opt_side
from core.hotpath_impl import cast_elements, HP_I32, HP_I64
from core.host_finite_scan import host_all_finite_f32
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_PREDICT_STD, MEMBER_OP_PREDICT_PROBA, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT,
    MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_PREDICT_STD, MEMBER_CAN_PREDICT_PROBA, MEMBER_CAN_CLASSIFIER,
    MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_CAN_TEST_ROWS, MEMBER_CAN_NOTICES, MEMBER_BLOCK_SCALARS,
    MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_BLOCK_NOTICES, MEMBER_IMPORT_DONE, member_call_from_spans,
    member_unsupported,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32
from core.abi.abi_core import MEMBER_BORROWS_FIT, MEMBER_EXPORT_OWN, MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE
from core.abi.abi_core import MEMBER_GIL_FREE
from core.abi.abi_residency import MEMBER_DEVICE_X_PREDICT, MEMBER_DEVICE_DST_CODES, MEMBER_DEVICE_DST_PREDICT
from core.member_handed_dst import MemberHandedDst, MemberHandedSecond, member_second_there
from core.abi.abi_core import MEMBER_HOME_HANDOFF
from core.member_predict_dst import MemberLeft, member_call_at, member_handoff_zeros
from core.io.io_tests import HANDED_NEGATIVE, member_handoff_marks
from core.io.io_enter import MemberHanded
from core.io.io_block import member_handoff_copy
from core.io.io_core import member_handoff_finite, member_word_view, member_x_word
from core.abi.abi_residency import MEMBER_DEVICE_X_FIT  # lane w1132: a fit's X in a slot
from core.abi.abi_residency import MEMBER_DEVICE_Y_FIT  # lane w1132c: and its y
from core.abi.abi_residency import MEMBER_DEVICE_X_QUERY
# a class pair's rows, by codes in a slot
from core.io.io_columns import member_handoff_class_rows
from core.io.io_words import member_handoff_mapped
from core.io.io_core import member_handoff_new
from core.io.io_enter import member_y_home
from gaussian_process.gp_native_normalization import GPRNormalizeResult, gp_normalize_targets_there
# lane doors-data P7: fingerprint words under a Tanimoto-only kernel
from core.member_dtypes import MEMBER_U8, MEMBER_I8, MEMBER_BOOL, MEMBER_U16, MEMBER_I16, MEMBER_U32, MEMBER_U64
from core.abi.abi_given import MEMBER_X_FP_WORDS
from core.member_convert import member_convert
from gaussian_process.gp_fp_words_run import gp_fp_unpack_bits
from gaussian_process.checks.kernels import GP_K_CONST, GP_K_WHITE, GP_K_SUM, GP_K_PROD, GP_K_TANIMOTO, GP_K_MINMAX
# the C path's method keywords as option words (lane M-GP's sample_y / log_marginal_likelihood; audit-p3-m-gp: used
# but never imported, a first-build compile error)
from core.abi.abi_core import MEMBER_FIT_OPTIONS
from core.abi.abi_finite import MEMBER_X_TESTED
from core.abi.abi_core import MEMBER_FAMILY_QUERY, MEMBER_HOME_DEVICE
from core.member_dtypes import MEMBER_I64
from core.device_route import DEVICE_GPU
from core.member_fold_x import (
    MemberFoldX, member_fold_x_open, member_fold_x_finish, member_fold_take_f32, member_fold_take_into,
    member_fold_store_ready,
)
from core.arena_cache_run import arena_cache_free, arena_store_read
# lane w849: a class pair's rows of X, taken on the device
from core.arena_cache_run import arena_store_take_rows
from core.fold_x_word import fold_x_word
from core.io.io_core import MemberHandoff, member_handoff_free, member_handoff_input
from core.io.io_fit_output import member_handoff_adopt
from core.io.io_block import MemberBlockParts, member_handoff_block  # a one-vs-one predict's joined answers
from core.fold_x_word import fold_x_wide_word
from core.member_notices import member_notice_add, MEMBER_NOTICE_GP_RIDGE, MEMBER_NOTICE_WORDS
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.scaler_native_api import ScalerDriver, PrepProgramDriver, SCALER_OP_DIRECT
from core.member_store import MemberStore

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _HEADER = 12
comptime _SCALARS = 16
comptime _BLOCKS = 11
# GP_FIT_CLASS_RANGE (2^46), GP_CLASS_RANGE_SPAN and their note: gaussian_process/gp_class_range_words.mojo (lane untangle3,
# moved unchanged), imported back
from gaussian_process.gp_class_range_words import GP_FIT_CLASS_RANGE, GP_CLASS_RANGE_SPAN
comptime _B_X = MEMBER_BLOCK_FAMILY
comptime _B_Y = MEMBER_BLOCK_FAMILY + 1
comptime _B_L = MEMBER_BLOCK_FAMILY + 2
comptime _B_DUAL = MEMBER_BLOCK_FAMILY + 3
comptime _B_KPARAMS = MEMBER_BLOCK_FAMILY + 4
comptime _B_KSCALES = MEMBER_BLOCK_FAMILY + 5
comptime _B_THETA = MEMBER_BLOCK_FAMILY + 6
comptime _B_VALUES = MEMBER_BLOCK_FAMILY + 7
comptime _B_RUNS = MEMBER_BLOCK_FAMILY + 8
comptime _B_PI = MEMBER_BLOCK_FAMILY + 9
comptime _B_WSR = MEMBER_BLOCK_FAMILY + 10
comptime _B_MEMBERS = MEMBER_BLOCK_FAMILY + 11
# Lane M-GP (pass 3): blocks exported BY NAME only (MEMBER_BLOCK_BY_INDEX walks _BLOCKS / _GPC_BLOCKS as before):
# the last log_marginal_likelihood call's value (1 float64) and gradient (F float64, empty without eval_gradient),
# the RESULT outputs of that method on the C path; the regressor's last predict(return_std=True) clamp flags (rows
# int32) and their count (1 float64); the classifier's binary-only views of y_train_ / L_ / pi_ / W_sr_ (Python sets
# them only for two classes); a kernel specification's theta (F float64) and bounds (F x 2 float64)
comptime _B_LML_CALL = MEMBER_BLOCK_FAMILY + 12
comptime _B_GRAD_CALL = MEMBER_BLOCK_FAMILY + 13
comptime _B_CLAMPED = MEMBER_BLOCK_FAMILY + 14
comptime _B_N_CLAMPED = MEMBER_BLOCK_FAMILY + 15
comptime _B_Y_BINARY = MEMBER_BLOCK_FAMILY + 16
comptime _B_L_BINARY = MEMBER_BLOCK_FAMILY + 17
comptime _B_PI_BINARY = MEMBER_BLOCK_FAMILY + 18
comptime _B_WSR_BINARY = MEMBER_BLOCK_FAMILY + 19
comptime _B_SPEC_THETA = MEMBER_BLOCK_FAMILY + 20
comptime _B_SPEC_BOUNDS = MEMBER_BLOCK_FAMILY + 21
#: `kernel_` (lane lack-a2), by name only (never in the index walk: a save's blocks are unchanged): float64 1 x
#: (1 + GP_SPEC_HEAD - 1 + the table) = [the root node's SPECIFICATION kind (core/gp_schema.mojo GP_SPEC_*), N, S, F,
#: B, kinds[N], parameters[N], lengths[N], scales[S], targets[N], bounds[B]]: the canonical words of a kernel
#: specification state (core/gp_schema.mojo THE KERNEL SPECIFICATIONS) holding the FITTED parameters and length
#: scales (the regressor's optimized kernel_, the classifier's kernel as used), structure, targets and bounds as the
#: state's NEW words gave them. core/member_host_door.mojo `member_host_attribute_state` makes the spec state from it.
comptime _B_KERNEL_SPEC = MEMBER_BLOCK_FAMILY + 22
#: `estimators_` of the classifier (lane lack-a3, W14), by name only: binary fit u's blocks at _B_ESTIMATORS + u *
#: _ESTIMATOR_STEP + j: j 0 the spec words [kind 1, the classifier's NEW words] (a binary GaussianProcessClassifier
#: state, core/member_host_door.mojo `member_host_attribute_state`), then its fitted blocks in import order (gp.json
#: "state_blocks"): 1 SCALARS (the binary form: two classes, one fit), 2 X_train_, 3 y_train_ (row u), 4 L_ (factor
#: u), 5 pi_ (row u), 6 W_sr_ (row u), 7 the fit's (lml, n_iter, nb). Python's estimators_[u] is a `_BinaryLaplace`
#: holding the same arrays (bindings/mojolearn/_gpc_impl.py:115). The kernel is the state's own (fixed: NEW's table).
comptime _B_ESTIMATORS = MEMBER_BLOCK_FAMILY + 50
#: leftovers2 (audit-lack W-B): `nb_` of an estimators_ item (`binary_item`), by name only: float64 1 x 1
comptime _B_NB_ITEM = MEMBER_BLOCK_FAMILY + 23
comptime _ESTIMATOR_STEP = 10
#: lane w708a: the classifier's kept modes (members x rows f32; 0 rows before any), its fits' own kernels (members x
#: (N + the length-scale words) f32, a fit's node parameters then its length scales; 0 rows while they share one), and
#: the regressor's target means (row 0) and standard deviations (row 1), 2 x T f64
comptime _B_MODES = MEMBER_BLOCK_FAMILY + 24
comptime _B_CLASS_KERNELS = MEMBER_BLOCK_FAMILY + 25
comptime _B_STATS = MEMBER_BLOCK_FAMILY + 26
#: lane w737: a kernel specification's last query (`_spec_query`), by name only: the values (K or the diagonal), K's
#: gradient, is_stationary's one byte, and clone_with_theta's new state as [its kind, its member handle]
comptime _B_KERNEL_VALUES = MEMBER_BLOCK_FAMILY + 27
comptime _B_KERNEL_GRADIENT = MEMBER_BLOCK_FAMILY + 28
comptime _B_KERNEL_STATIONARY = MEMBER_BLOCK_FAMILY + 29
comptime _B_KERNEL_CLONE = MEMBER_BLOCK_FAMILY + 30
#: its `hyperparameters` (gp_schema.mojo `gp_spec_hyper_json`), by name only
comptime _B_KERNEL_HYPER = MEMBER_BLOCK_FAMILY + 31
#: the specification's canonical words themselves, by name only (lane w771): float64 1 x words, which the core keeps as
#: the words of a kernel clone_with_theta made (core/member_host_door.mojo `member_host_adopt`)
comptime _B_SPEC_WORDS = MEMBER_BLOCK_FAMILY + 32
#: the regressor's `theta_at_bounds_`, by name only (audit w1106l): 1 x F int32, F the searched numbers
comptime _B_SIDES = MEMBER_BLOCK_FAMILY + 33
#: lane w708b: a CompoundKernel's `kernels`, by name only: kernel k's specification words at + 2 k (`_compound_export`)
comptime _B_COMPOUND_KERNELS = MEMBER_BLOCK_FAMILY + 40
comptime _GPC_BLOCKS = 11
comptime _KIND_GPR = 0
comptime _KIND_GPC = 1
comptime _GPR = "GaussianProcessRegressor"
comptime _GPC = "GaussianProcessClassifier"
# The public classes' own prefix (bindings/gpr_member_public_door.mojo `_GPR`, gpc_member_public_door.mojo `_NAME`):
# the words of the C path's refusals this member now makes for the methods moved from the doors (lane M-GP)
comptime _GPR_PUBLIC = "mojolearn GaussianProcessRegressor"
comptime _GPC_PUBLIC = "mojolearn GaussianProcessClassifier"


struct GpMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var params: List[Float64]
    # The unfitted kernel (NEW's postfix table) and its free-parameter words.
    var base: GPKernelStorage
    var flags: List[Int32]
    var bounds: List[Float32]
    var targets: List[Int]
    var fitted: Bool
    var rows: Int
    var cols: Int
    var info: Int
    var nb: Int
    var logdet: Float64
    var ydotalpha: Float64
    var lml: Float64
    var y_mean: Float64
    var y_std: Float64
    var alpha_used: Float64
    var optimized: Bool
    # X_train_ / y_train_: the caller's fit views (LIFETIME) or owned words.
    # A fold fit (`_fold_op`) keeps X_train_ as the fold store slot `x_slot`
    # of `x_store` (x_fit is its negative word, core/fold_x_device.mojo);
    # -1: none. Freed at the next fit, import or free (`_drop_device`),
    # never by `clear`.
    var x_fit: Int
    var x_slot: Int
    var x_store: EntryRef
    var x_owned: List[Float32]
    # lane doors-data P7: a Tanimoto-only kernel's fit / query X of packed fingerprint WORDS, unpacked to one 0 / 1
    # float32 column per bit (`_fp_words_in`); the fit's buffer is what X_train_ borrows until THE LIFETIME RULE copies
    # it. Never emptied by `clear` (a fit's clear runs while its X reads this buffer); replaced by the next such call
    var fp_fit: List[Float32]
    var fp_query: List[Float32]
    var y_fit: Int
    var y_owned: List[Float32]
    var factor: List[Float32]
    var dual: List[Float32]
    var kernel: GPKernelStorage
    var theta: List[Float64]
    var values: List[Float64]
    var runs: List[Float64]
    var run_count: Int
    var scalars: List[Float64]
    # FIT NOTICES (core/member_notices.mojo): the regressor's ridge retries,
    # set by `_fit`, cleared by the next fit or import.
    var notices: List[Float64]
    # The provider's resident lease of X_train_, L_ and alpha_ (GPU route)
    # and the entry that closes it. 0: none held.
    var lease: Int
    var lease_entry: EntryRef
    # GaussianProcessClassifier (kind 1): classes, binary Laplace fits (one,
    # or one per class past two), their columns, the fits' float32 words
    # back to back (y_train_, pi_, W_sr_: members x rows; L_ in `factor`:
    # members x rows x rows), their (lml, n_iter, nb) words and the address
    # tables the provider reads (built once per fit or import).
    var classes: Int
    var members: Int
    var columns: List[Int]
    var y01: List[Float32]
    var pis: List[Float32]
    var wsrs: List[Float32]
    var member_scalars: List[Float64]
    # leftovers2 (audit-lack W-B): this classifier state is an estimators_ item (Python's `_BinaryLaplace`, which has
    # nb_): SCALARS word 13 = 1 in the item's export (`_gpc_estimator_export` j 1), kept by its import and its save
    var binary_item: Bool
    var t_targets: List[Int]
    var t_factors: List[Int]
    var t_pis: List[Int]
    var t_wsrs: List[Int]
    var t_scalars: List[Int]
    # THE C PATH'S ANSWERS KEPT FOR EXPORT (lane M-GP, pass 3): the last log_marginal_likelihood call's value and
    # gradient (export blocks _B_LML_CALL / _B_GRAD_CALL, the method's RESULT outputs) and the last
    # predict(return_std=True)'s clamp flags and their count (_B_CLAMPED / _B_N_CLAMPED: the public `clamped_`,
    # `n_clamped_`), the scratch the query already filled when no caller buffer was given, now kept instead of dropped.
    # Cleared by the next fit or import.
    var call_lml: List[Float64]
    var call_grad: List[Float64]
    var clamped: List[Int32]
    var n_clamped: List[Float64]
    # (lane lack-a2) the fitted kernel's CANONICAL SPEC WORDS (`_kernel_spec`, export block _B_KERNEL_SPEC by name: kernel_
    # as a kernel specification state, core/member_host_door.mojo `member_host_attribute_state`); rebuilt per ask
    var spec: List[Float64]
    # lane w708a. `outputs`: the regressor's targets T; y_train_ and alpha_ are rows x T. `scales` (T >= 2 only): the
    # targets' standard deviations, then their means, float32 (gp_native_api.mojo `scales`); y_std / y_mean keep target
    # 0's. `stats`: the export words of _B_STATS
    var outputs: Int
    var scales: List[Float32]
    var stats: List[Float64]
    # The classifier with warm_start=True: each binary problem's last mode, members x rows (scikit-learn's f_cached);
    # empty until the first likelihood at a theta (`_gpc_modes`)
    var modes: List[Float32]
    # The binary fits' own kernels: past two classes the optimizer's (`_gpc_optimize`, lane w737), or those
    # log_marginal_likelihood(n_classes thetas, clone_kernel=False) left; empty while
    # `kernel` is every fit's. `class_words`: their export words (_B_CLASS_KERNELS)
    var class_kernels: List[GPKernelStorage]
    var class_words: List[Float32]
    # A kernel specification's last query (lane w737, `_spec_query`): the blocks _B_KERNEL_*, `kernel_shape` the
    # [rows, columns, steps] of the values and then of the gradient. Empty for an estimator
    var kernel_values: List[Float32]
    var kernel_gradient: List[Float32]
    var kernel_shape: List[Int]
    var kernel_said: List[UInt8]
    var kernel_made: List[Int64]
    var kernel_text: List[UInt8]
    # multi_class='one_vs_one' past two classes (lane w849, THE PAIRS below `_gpc_fit`): each class pair's own binary
    # classifier state, i < j in lexicographic order, freed with this one, and their training row numbers end to end
    var pairs: List[Int]
    var pair_rows: List[Int64]
    # the export words of _B_SIDES (audit w1106l), rebuilt per ask
    var theta_sides: List[Int32]
    # (lane w1132c) y_train_ of a regressor fitted on targets in a hand-off slot, in one of the state's own (`y_fit` its
    # negative word); -1: none. Freed as `x_slot` is (`_drop_device`), never by `clear`
    var y_slot: Int
    var y_store: EntryRef
    # (lane w1132c) the last predict_std's `flags_rows` clamp flags where its answers stayed on the device; -1: none
    var flags_slot: Int
    var flags_store: EntryRef
    var flags_rows: Int

    def __init__(out self):
        self.flags_slot = -1
        self.flags_store = entry_ref_unresolved()
        self.flags_rows = 0
        self.y_slot = -1
        self.y_store = entry_ref_unresolved()
        self.params = List[Float64]()
        self.base = GPKernelStorage()
        self.flags = List[Int32]()
        self.bounds = List[Float32]()
        self.targets = List[Int]()
        self.fitted = False
        self.rows = 0
        self.cols = 0
        self.info = 0
        self.nb = 0
        self.logdet = 0.0
        self.ydotalpha = 0.0
        self.lml = 0.0
        self.y_mean = 0.0
        self.y_std = 1.0
        self.alpha_used = 0.0
        self.optimized = False
        self.x_fit = 0
        self.x_slot = -1
        self.x_store = entry_ref_unresolved()
        self.x_owned = List[Float32]()
        self.fp_fit = List[Float32]()
        self.fp_query = List[Float32]()
        self.y_fit = 0
        self.y_owned = List[Float32]()
        self.factor = List[Float32]()
        self.dual = List[Float32]()
        self.kernel = GPKernelStorage()
        self.theta = List[Float64]()
        self.values = List[Float64]()
        self.runs = List[Float64]()
        self.run_count = 0
        self.scalars = List[Float64]()
        self.notices = List[Float64]()
        self.lease = 0
        self.lease_entry = entry_ref_unresolved()
        self.classes = 0
        self.members = 0
        self.columns = List[Int]()
        self.y01 = List[Float32]()
        self.pis = List[Float32]()
        self.wsrs = List[Float32]()
        self.member_scalars = List[Float64]()
        self.binary_item = False
        self.t_targets = List[Int]()
        self.t_factors = List[Int]()
        self.t_pis = List[Int]()
        self.t_wsrs = List[Int]()
        self.t_scalars = List[Int]()
        self.call_lml = List[Float64]()
        self.call_grad = List[Float64]()
        self.clamped = List[Int32]()
        self.n_clamped = List[Float64]()
        self.spec = List[Float64]()
        self.outputs = 1
        self.scales = List[Float32]()
        self.stats = List[Float64]()
        self.modes = List[Float32]()
        self.class_kernels = List[GPKernelStorage]()
        self.class_words = List[Float32]()
        self.kernel_values = List[Float32]()
        self.kernel_gradient = List[Float32]()
        self.kernel_shape = List[Int]()
        self.kernel_said = List[UInt8]()
        self.kernel_made = List[Int64]()
        self.kernel_text = List[UInt8]()
        self.pairs = List[Int]()
        self.pair_rows = List[Int64]()
        self.theta_sides = List[Int32]()

    def clear(mut self):
        self.fitted = False
        self.notices = List[Float64]()
        self.rows = 0
        self.cols = 0
        self.info = 0
        self.nb = 0
        self.logdet = 0.0
        self.ydotalpha = 0.0
        self.lml = 0.0
        self.y_mean = 0.0
        self.y_std = 1.0
        self.alpha_used = 0.0
        self.optimized = False
        self.x_fit = 0
        self.x_owned = List[Float32]()
        self.y_fit = 0
        self.y_owned = List[Float32]()
        self.factor = List[Float32]()
        self.dual = List[Float32]()
        self.kernel = GPKernelStorage()
        self.theta = List[Float64]()
        self.values = List[Float64]()
        self.runs = List[Float64]()
        self.run_count = 0
        self.scalars = List[Float64]()
        self.classes = 0
        self.members = 0
        self.columns = List[Int]()
        self.y01 = List[Float32]()
        self.pis = List[Float32]()
        self.wsrs = List[Float32]()
        self.member_scalars = List[Float64]()
        self.binary_item = False
        self.t_targets = List[Int]()
        self.t_factors = List[Int]()
        self.t_pis = List[Int]()
        self.t_wsrs = List[Int]()
        self.t_scalars = List[Int]()
        self.call_lml = List[Float64]()
        self.call_grad = List[Float64]()
        self.clamped = List[Int32]()
        self.n_clamped = List[Float64]()
        self.spec = List[Float64]()
        self.outputs = 1
        self.scales = List[Float32]()
        self.stats = List[Float64]()
        self.modes = List[Float32]()
        self.class_kernels = List[GPKernelStorage]()
        self.class_words = List[Float32]()
        self.theta_sides = List[Int32]()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as GpMemberStore
# / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same refusals; FREE's state
# comes back from `release` and its lease and fold slot are freed after the unlock, `_release_slot`). V6: the store
# became MemberStoreTable[GpMemberSlot] (generation / live moved from the slot to the store's cell); name and version
# moved together.
# V3 (lane M-GP, pass 3): GpMemberSlot gained the C path's kept answers (call_lml, call_grad, clamped, n_clamped); a
# new name, so a binary built with the V2 slot layout (the Python image and the C library load this store by name in
# one process) never reads a V3 slot
# V4 (lane lack-a2): GpMemberSlot gained `spec` (the kernel_ spec words); a new name, so a V3 binary in the same process
# never reads a V4 slot
# V5 (lane doors-data P7, audit doors-data: the bump the lane owed): GpMemberSlot gained `fp_fit` / `fp_query` (the
# unpacked fingerprint X); a new name, so a V4 binary in the same process never reads a V5 slot
# V7 (lane w708a): GpMemberSlot gained the targets, the kept modes and the classes' own kernels
# V8 (lane w737): GpMemberSlot gained a kernel specification's last query (its last fields)
# V9 (lane w849): GpMemberSlot gained the class pairs of multi_class='one_vs_one' (its last fields)
# V11 (audit w1106l): GpMemberSlot gained the export words of theta_at_bounds_ (its last field); V10 was recorded without it
# V12 (lane w1132c): GpMemberSlot gained the slots of y_train_ and of the clamp flags (its last fields)
comptime _STORE = MemberStore[GpMemberSlot, "MojolearnGpMemberStoreV12", 12, "Gp", _CHUNK, _INDEX_SPAN]
comptime _Slot = MutPointer[GpMemberSlot, MutUntrackedOrigin]
comptime _Call = MutPointer[MemberCall, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


def _mint(var params: List[Float64], var base: GPKernelStorage, var flags: List[Int32], var bounds: List[Float32],
          var targets: List[Int]) raises -> Int:
    # the state is built here, outside the store's lock (clear() as the old _mint ran it), then minted
    var state = GpMemberSlot()
    state.params = params^
    state.base = base^
    state.flags = flags^
    state.bounds = bounds^
    state.targets = targets^
    state.clear()
    return _STORE.mint(state^)


def _close_lease(entry: EntryRef, lease: Int):
    """Close a resident lease. Never raises (FREE never raises)."""
    try:
        GPDriver(entry.call).lease_close(lease)
    except:
        pass


def _lease_once(slot: _Slot, entry: EntryRef) raises -> Int:
    """The state's resident lease, opened at its first resident query (THE
    LEASE ONCE, w7 round 3 safety, lane R3-SVM). A query runs with the GIL
    released, so two first queries on one state may both find no lease: each
    opens one, the compare-and-swap publishes the first, and the other closes
    its own and uses the published one (before: both wrote the word and the
    earlier lease was never closed). After the first query: one acquire load,
    no lock. `lease_entry` is read only by the drop and the release, which no
    query overlaps (the caller's keeper)."""
    var word = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=slot[].lease)))
    var current = Int(Atomic.load[ordering=Ordering.ACQUIRE](word))
    if current != 0:
        return current
    var opened = GPDriver(entry.call).lease_open()
    if opened == 0:
        return 0
    var expected = Int64(0)
    if not Atomic.compare_exchange[success_ordering=Ordering.SEQUENTIAL, failure_ordering=Ordering.ACQUIRE](
            word, expected, Int64(opened)):
        _close_lease(entry, opened)
        return Int(expected)
    slot[].lease_entry = entry
    return opened


def _drop_lease(slot: _Slot):
    """A device lease opened over words that move goes (`_own_views`)."""
    if slot[].lease != 0:
        var lease = slot[].lease
        slot[].lease = 0
        _close_lease(slot[].lease_entry, lease)


def _free_x_slot(store: EntryRef, held: Int):
    """Free a kept fold slot. Never raises (FREE never raises)."""
    try:
        arena_cache_free(store, held)
    except:
        pass


def _drop_flags(slot: _Slot):
    """The slot of the last predict_std's clamp flags goes: read into `clamped`, or another call's, a fit or an import."""
    if slot[].flags_slot >= 0:
        var held = slot[].flags_slot
        slot[].flags_slot = -1
        _free_x_slot(slot[].flags_store, held)


def _drop_device(slot: _Slot):
    """Before the fitted state changes (fit, import): its device lease,
    the fold slot it keeps as X_train_ and its class pairs' states go."""
    _drop_lease(slot)
    if len(slot[].pairs) > 0:
        _free_pairs(slot[].pairs)
        slot[].pairs = List[Int]()
        slot[].pair_rows = List[Int64]()
    if slot[].x_slot >= 0:
        var held = slot[].x_slot
        slot[].x_slot = -1
        if slot[].x_fit < 0:
            slot[].x_fit = 0
        _free_x_slot(slot[].x_store, held)
    _drop_flags(slot)
    if slot[].y_slot >= 0:
        var held = slot[].y_slot
        slot[].y_slot = -1
        if slot[].y_fit < 0:
            slot[].y_fit = 0
        _free_x_slot(slot[].y_store, held)


def _release_slot(handle: Int) raises:
    """FREE: the state comes back from the store (`release`) and its lease and kept fold slot are freed after the
    store's unlock (as the old `_lookup(handle, True)` freed them after its unlock), with its lists and its class
    pairs' states. Once per free."""
    var gone = _STORE.release(handle)
    _release_held(gone)
    _free_pairs(gone.pairs)


def _release_held(gone: GpMemberSlot):
    """The lease and the kept fold slot of a state taken out of the store."""
    if gone.lease != 0:
        _close_lease(gone.lease_entry, gone.lease)
    if gone.x_slot >= 0:
        _free_x_slot(gone.x_store, gone.x_slot)
    if gone.y_slot >= 0:
        _free_x_slot(gone.y_store, gone.y_slot)
    if gone.flags_slot >= 0:
        _free_x_slot(gone.flags_store, gone.flags_slot)


def _free_pairs(pairs: List[Int]):
    """Free the binary states of a one-vs-one state (each has no pairs of its own). Never raises (FREE never raises)."""
    for u in range(len(pairs)):  # driver-loop: over the class pairs (model structure)
        try:
            var gone = _STORE.release(pairs[u])
            _release_held(gone)
        except:
            pass


def _f32p(address: Int) -> MutPointer[Float32, MutUntrackedOrigin]:
    return MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address)


def _whole(call: _Call) raises:
    if call[].row_index.rows > 0 or call[].column_index.rows > 0:
        raise Error("TypeError: a Gp member reads whole host views (no row or column index)")


def _dense(view: MemberMatrix, dtype: Int, what: String) raises:
    if not view.dense_host(dtype):
        var word = String("float32") if dtype == MEMBER_F32 else (
            String("int32") if dtype == MEMBER_I32 else String("float64"))
        raise Error("TypeError: a Gp member reads " + what + " as a dense host " + word + " view")


def _finite(view: MemberMatrix, name: String) raises:
    """The estimator's admission test of a host float32 view (finite)."""
    _finite_of(view, name, _GPR)


def _finite_of(view: MemberMatrix, name: String, est: String) raises:
    var count = view.rows * view.cols
    if count > 0 and not host_all_finite_f32(_f32p(view.data), count):
        raise Error("ValueError: " + admitted_finite_wording(est, name))


def _parse_spec(call: _Call) raises -> Int:
    """NEW of a KERNEL SPECIFICATION (kinds 2-9, core/schema/gp_kernels.json; lane M-GP): its canonical words
    (core/gp_schema.mojo module note: kind, N, S, F, B, then the table) checked and kept as the state's params. It
    holds no fit: an estimator reads its words through its own construction (gp.json `kernel`), never this state."""
    var count = call[].param_count
    var source = _F64P(unsafe_from_address=call[].params)
    var words = List[Float64](length=count, fill=0.0)
    for i in range(count):  # small-loop(the specification's words, once per construction)
        words[i] = source[unsafe_offset=i]
    try:
        if Int(words[0]) == GP_SPEC_COMPOUND:
            _ = gp_compound_parts(words)
        else:
            _ = gp_spec_counts(words, 0, count)
    except:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Gp kernel specification's words do not match their counts")
    return _mint(words^, GPKernelStorage(), List[Int32](), List[Float32](), List[Int]())


def _kernel_table(words: List[Float64], first: Int, nodes: Int, scale_words: Int, mut base: GPKernelStorage,
                  mut flags: List[Int32], mut targets: List[Int]) raises -> Int:
    """The provider's kernel table (float32), its free flags and its targets from the node table at `words[first]` (kinds,
    parameters, lengths, scales, targets): an estimator's NEW words, or a kernel specification's canonical ones. The
    table is not finished (`GPKernelStorage.finish`). Returns its free values. Once per construction or kernel call."""
    var at = first
    for i in range(nodes):  # driver-loop: over the kernel's postfix nodes
        base.kinds.append(Int32(Int(words[at + i])))
        base.parameters.append(Float32(words[at + nodes + i]))
        base.lengths.append(Int32(Int(words[at + 2 * nodes + i])))
    at += 3 * nodes
    for i in range(scale_words):  # driver-loop: over the kernel's length-scale words
        base.scales.append(Float32(words[at + i]))
    at += scale_words
    var taken = 0
    for i in range(nodes):  # driver-loop: over the kernel's postfix nodes
        var target = Int(words[at + i])
        var values = gp_target_values(target, Int(base.lengths[i]))
        if values < 0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Gp member kernel node target is one of 0 .. 4")
        taken += values
        targets.append(target)
        # the provider's free flag (gaussian_process/gp_grad_items.mojo A NODE'S FREE FLAG): 1 every value, 2 the first
        # table entry alone, 3 the second
        flags.append(Int32(0 if target == GP_TARGET_NONE else (1 if target <= GP_TARGET_SCALES else target - 1)))
    return taken


def _parse(call: _Call) raises -> Int:
    """NEW: check the parameter words, build the kernel table, mint."""
    var count = call[].param_count
    if count >= 1 and call[].params and gp_spec_is_state(Int(_F64P(unsafe_from_address=call[].params)[unsafe_offset=0])):
        return _parse_spec(call)
    if count < _HEADER or not call[].params:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Gp member takes at least " + String(_HEADER) + " parameters")
    var source = _F64P(unsafe_from_address=call[].params)
    var kind = Int(source[unsafe_offset=0])
    if kind != _KIND_GPR and kind != _KIND_GPC:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown Gp member kind " + String(kind))
    var nodes = Int(source[unsafe_offset=8])
    var scale_words = Int(source[unsafe_offset=9])
    var free = Int(source[unsafe_offset=10])
    var bound_words = Int(source[unsafe_offset=11])
    if nodes < 1 or scale_words < 0 or free < 0 or bound_words < 0 or count != _HEADER + 4 * nodes + scale_words + bound_words:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Gp member's kernel table does not match its counts")
    var words = List[Float64](length=count, fill=0.0)
    for i in range(count):  # small-loop(the member's parameter words)
        words[i] = source[unsafe_offset=i]
    var base = GPKernelStorage()
    var flags = List[Int32]()
    var targets = List[Int]()
    if _kernel_table(words, _HEADER, nodes, scale_words, base, flags, targets) != free:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Gp member's free values do not match its kernel table")
    var at = _HEADER + 3 * nodes + scale_words
    if words[3] != 0.0 and (free < 1 or bound_words != 2 * free):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Gp member optimizes the free values of its kernel, each with its two bounds")
    if kind == _KIND_GPC and Int(words[1]) < 1:
        # the classifier's Newton loop runs at least once
        raise Error("mojolearn: GaussianProcessClassifier takes max_iter_predict >= 1")
    at += nodes
    var bounds = List[Float32]()
    for i in range(bound_words):  # driver-loop: over the free values' bound words
        bounds.append(Float32(words[at + i]))
    base.finish()
    return _mint(words^, base^, flags^, bounds^, targets^)


def _with_values(slot: _Slot, values: List[Float64], fitted: Bool = False) -> GPKernelStorage:
    """The base kernel (`fitted`: the FITTED kernel_, the door's
    log_marginal_likelihood kernel, `gp_with_free_values(kernel_, values)`)
    with its free entries taken from `values` in postfix order (`gp_replace`'s
    walk, on the native table). ONE body for both (lane LOOP-LINEAR: the
    fitted form was a second copy of this walk, `_with_values_of`)."""
    var kernel: GPKernelStorage
    if fitted:
        kernel = slot[].kernel.copy()
    else:
        kernel = slot[].base.copy()
    var pos = 0
    var offset = 0
    for i in range(len(slot[].targets)):  # driver-loop: over the kernel's postfix nodes
        var length = Int(kernel.lengths[i])
        if slot[].targets[i] == 1:
            kernel.parameters[i] = Float32(values[pos])
            pos += 1
        elif slot[].targets[i] == 2:
            for j in range(length):  # driver-loop: over one node's length scales
                kernel.scales[offset + j] = Float32(values[pos])
                pos += 1
        elif slot[].targets[i] >= GP_TARGET_FIRST:
            kernel.scales[offset + slot[].targets[i] - GP_TARGET_FIRST] = Float32(values[pos])
            pos += 1
        offset += length
    return kernel^


def _fit(slot: _Slot, call: _Call) raises:
    _whole(call)
    if call[].fit_output != 0:
        member_unsupported(_GPR, call[].fit_output)
    if call[].weights.rows > 0:
        raise Error("TypeError: GaussianProcessRegressor.fit takes no sample_weight")
    _dense(call[].x, MEMBER_F32, "X")
    _dense(call[].y, MEMBER_F32, "y")
    var n = call[].x.rows
    var d = call[].x.cols
    if n < 1:
        raise Error("ValueError: " + String(_GPR) + ": X has no rows")
    var outputs = call[].y.cols  # T: y is n x T, a vector n x 1
    if call[].y.rows != n or outputs < 1:
        raise Error(String(_GPR) + ": y has " + String(call[].y.rows) + " entries, X has " + String(n) + " rows")
    if slot[].params[7] > 0.0 and Int(slot[].params[7]) != outputs:
        # n_targets (lane w708): scikit-learn's words (_gpr.py fit). One compare per fit
        raise Error("ValueError: The number of targets seen in `y` is different from the parameter `n_targets`. Got "
                    + String(outputs) + " != " + String(Int(slot[].params[7])) + ".")
    # MEMBER_X_TESTED: the public door's admission tested X and y already
    # (its fit scan and its target check): no second scan.
    if (call[].flags & MEMBER_X_TESTED) == 0:
        if call[].x.data >= 0:  # a fold X word (`_fold_op`) is tested on the device by the fit entries
            _finite(call[].x, "X")
        if call[].y.data >= 0:  # (lane w1132c) a slot's were tested where the fit was handed them (`handed_targets`)
            _finite(call[].y, "y")
    _drop_device(slot)
    slot[].clear()
    var route = call[].route
    var driver = GPDriver(route.entry.call)
    var params = slot[].params.copy()
    # (lane w1132c) y IN A HAND-OFF SLOT: y_train_ is a slot of the state's own from here, the targets' copy or their
    # normalized form, both made on the device, and the provider's entries read it there. A scaler without its direct
    # slot fit reads host targets: they come home once, counted
    var y_home = List[Float32]()
    if call[].y.data < 0 and params[2] != 0.0 and ScalerDriver(route.second.call).metadata(SCALER_OP_DIRECT) == 0:
        member_y_home(call, y_home)
    var y_own = MemberLeft(MemberHandoff())
    var targets = call[].y.data
    if targets < 0 and params[2] == 0.0:
        y_own = MemberLeft(member_handoff_copy(route, call[].y))
        targets = member_x_word(y_own.slot.view())
    slot[].outputs = outputs
    if outputs > 1:
        # every query of several targets reads the scales (gp_native_api.mojo): 1 and 0 without normalize_y
        slot[].scales = List[Float32](length=2 * outputs, fill=Float32(0))
        for t in range(outputs):  # small-loop(one word a target)
            slot[].scales[t] = Float32(1)
    if params[2] != 0.0 and call[].y.data < 0:
        var said = GPRNormalizeResult(0.0, 1.0)
        y_own = MemberLeft(gp_normalize_targets_there(ScalerDriver(route.second.call), PrepProgramDriver(route.third.call),
            route, call[].y, _scales(slot), said))
        slot[].y_mean = said.mean
        slot[].y_std = said.stddev
        targets = member_x_word(y_own.slot.view())
    elif params[2] != 0.0:
        # `_gpr_normalize`: the scaler provider's StandardScaler fit and
        # transform of y (route slots two and three).
        slot[].y_owned = List[Float32](length=n * outputs, fill=Float32(0))
        # The direct route word is the scaler table's own answer (lane fam2-b, 2026-12-06): the value the Python
        # door packed as NEW word 7 from the same entry it put in `second`
        # (bindings/gp_normalization_boundary_unpack.mojo:34 `scaler.metadata(1)`), read here from the route so
        # the C library's route (which carries no NEW words) gives the same answer.
        # One metadata call per normalize_y fit.
        var scaler = ScalerDriver(route.second.call)
        var direct = scaler.metadata(SCALER_OP_DIRECT) != 0
        if outputs > 1:
            gp_normalize_target_columns(scaler, PrepProgramDriver(route.third.call), call[].y.data,
                Int(slot[].y_owned.unsafe_ptr()), n, outputs, direct, Int(slot[].scales.unsafe_ptr()))
            slot[].y_std = Float64(slot[].scales[0])
            slot[].y_mean = Float64(slot[].scales[outputs])
        else:
            var answer = gp_normalize_targets(scaler, PrepProgramDriver(route.third.call),
                GPRNormalizeRequest(call[].y.data, Int(slot[].y_owned.unsafe_ptr()), n, direct))
            slot[].y_mean = answer.mean
            slot[].y_std = answer.stddev
        targets = Int(slot[].y_owned.unsafe_ptr())
    var alpha = params[1]
    var kernel = slot[].base.copy()
    if params[3] != 0.0:
        var free = Int(params[10])
        var restarts = Int(params[4])
        var n_runs = 1 + restarts
        var theta = List[Float64](length=max(free, 1), fill=0.0)
        var values = List[Float64](length=max(free, 1), fill=0.0)
        var runs = List[Float64](length=max(4 * n_runs, 1), fill=0.0)
        _ = driver.gpr_optimize(GPROptimizeRequest(call[].x.data, targets, Int(slot[].flags.unsafe_ptr()),
            Int(slot[].bounds.unsafe_ptr()), Int(theta.unsafe_ptr()), Int(values.unsafe_ptr()),
            Int(runs.unsafe_ptr()), n, d, slot[].base.view(), alpha, restarts, Int(params[5]), Int(params[6]),
            outputs))
        kernel = _with_values(slot, values)
        slot[].theta = theta^
        slot[].values = values^
        slot[].runs = runs^
        slot[].run_count = n_runs
        slot[].optimized = True
    slot[].factor = List[Float32](length=n * n, fill=Float32(0))
    slot[].dual = List[Float32](length=n * outputs, fill=Float32(0))
    # info, nb, logdet, ydotalpha, lml -- in that order.
    var scalars = List[Float64](length=5, fill=0.0)
    var info = 0
    while True:  # driver-loop: over the tenfold ridge retries (alpha up to 1.0)
        info = driver.gpr_fit(GPRFitRequest(call[].x.data, targets, Int(slot[].factor.unsafe_ptr()),
            Int(slot[].dual.unsafe_ptr()), Int(scalars.unsafe_ptr()), n, d, kernel.view(), alpha,
            (route.flags & GP_CAP_POINTER) == GP_CAP_POINTER, outputs))
        # `_gpr_fit`'s rule: a positive ridge too small for float32 is raised
        # tenfold up to 1.0. The caller raises the RuntimeWarning for each
        # step from the fit notice below (alpha used vs. the starting alpha).
        if info == 0 or not alpha > 0.0 or alpha >= 1.0:
            break
        alpha = min(alpha * 10.0, 1.0)
    if alpha > params[1]:
        member_notice_add(slot[].notices, MEMBER_NOTICE_GP_RIDGE, params[1], alpha)
    slot[].rows = n
    slot[].cols = d
    slot[].info = info
    slot[].nb = Int(scalars[1])
    slot[].logdet = scalars[2]
    slot[].ydotalpha = scalars[3]
    slot[].lml = scalars[4]
    slot[].alpha_used = alpha
    slot[].x_fit = call[].x.data
    slot[].y_fit = targets
    if y_own.slot.given():
        slot[].y_slot = y_own.slot.slot
        slot[].y_store = y_own.slot.store
        y_own.slot.slot = -1  # (the state's from here: this value's end frees nothing)
    slot[].kernel = kernel^
    slot[].fitted = True
    _ = len(y_home)  # read through `call.y` above
    _ = scalars^


def _scales(slot: _Slot) -> Int:
    """The requests' `scales` address: the targets' own of a regressor of several, 0 of one."""
    return Int(slot[].scales.unsafe_ptr()) if slot[].outputs > 1 else 0


#: `_prior`'s mean alone (predict), beside gp_native_api.mojo GP_PRIOR_STD / _COVARIANCE / _SAMPLE
comptime _PRIOR_MEAN = -1


def _prior_targets(slot: _Slot) -> Int:
    """The targets of the prior: n_targets, 1 for None (scikit-learn _gpr.py predict before a fit)."""
    return max(Int(slot[].params[7]), 1)


def _answer_targets(slot: _Slot) -> Int:
    """The targets a regressor's query answers: the fitted y's, before a fit the prior's."""
    return slot[].outputs if slot[].fitted else _prior_targets(slot)


def _prior(slot: _Slot, call: _Call, what: Int) raises:
    """A query of a regressor that was never fitted (lane w708; scikit-learn 1.9.1 _gpr.py `predict`, "Unfitted;
    predict based on GP prior", and `sample_y`): the zero-mean prior of `kernel` as constructed, for T = n_targets
    targets, at the q rows of X. `dst` (float32) and `y`, the method's second output, the mean:
      _PRIOR_MEAN          dst q x T zeros
      GP_PRIOR_STD         dst q x T, sqrt(k(x, x)); mean q x T; `weights` (q int32) no clamp
      GP_PRIOR_COVARIANCE  dst q x (q T): K(X, X) with T on the last axis; mean q x T
      GP_PRIOR_SAMPLE      dst q x (T n_samples): target t's draws at columns t n_samples ..
    normalize_y shifts nothing (no y was seen). The words are the provider's (gaussian_process/gpr_prior.mojo, the host
    column's sample_y_oracle.mojo); the mean's zeros are written here."""
    var targets = _prior_targets(slot)
    _whole(call)
    _dense(call[].x, MEMBER_F32, "X")
    var q = call[].x.rows
    if q == 0:
        return
    if (call[].flags & MEMBER_X_TESTED) == 0 and call[].x.data >= 0:  # a fold X word is tested by the provider
        _finite(call[].x, "X")
    var options = _sample_options(call) if what == GP_PRIOR_SAMPLE else _SampleOptions(1, 0, 0)
    var width = targets
    if what == GP_PRIOR_COVARIANCE:
        width = q * targets
    elif what == GP_PRIOR_SAMPLE:
        width = targets * options.samples
    if what == GP_PRIOR_SAMPLE and options.samples < 1:
        # the provider's own words (gaussian_process/checks/sample_y.mojo `gp_sample_y_validate`), with no output to give
        gp_sample_y_validate(0, q, options.samples)
    _dense(call[].dst, MEMBER_F32, "the output buffer")
    if call[].dst.rows != q or call[].dst.cols != width:
        raise Error("ValueError: the output buffer of the unfitted prior is " + String(q) + " x " + String(width)
                    + " (rows of X by n_targets' values)")
    if what == _PRIOR_MEAN:
        # (audit w1041a) no provider reads X for the mean: a slot's words are tested here on the device, as host words above
        if call[].x.data < 0 and (call[].flags & MEMBER_X_TESTED) == 0 and not member_handoff_finite(
                call[].route, member_word_view(call[].x.data, q, call[].x.cols)):
            admitted_finite_refuse(1, _GPR)
        if call[].dst.data < 0:
            member_handoff_zeros(call[].route, call[].dst.data, q, width)  # a hand-off slot
        else:
            unsafe_memset_zero(_f32p(call[].dst.data), q * width)
        return
    if call[].y.given() and what != GP_PRIOR_SAMPLE:
        _dense(call[].y, MEMBER_F32, "the mean output")
        if call[].y.rows != q or call[].y.cols != targets:
            raise Error("ValueError: the mean output of the unfitted prior is " + String(q) + " x " + String(targets))
        if call[].y.data < 0:  # (lane w1180: in a hand-off slot beside the first output's)
            member_handoff_zeros(call[].route, call[].y.data, q, targets)
        else:
            unsafe_memset_zero(_f32p(call[].y.data), q * targets)
    var route = call[].route
    _ = GPDriver(route.entry.call).gpr_prior(GPRPriorRequest(call[].x.data, call[].dst.data, q, call[].x.cols,
        slot[].base.view(), what, targets, options.samples, options.seed_low, options.seed_high))
    if what == GP_PRIOR_STD:
        call[].value = 0.0  # no variance is clamped
        if call[].weights.dense_host(MEMBER_I32) and call[].weights.rows * call[].weights.cols == q:
            unsafe_memset_zero(_f32p(call[].weights.data), q)  # int32 zeros: the same bytes


def _query(slot: _Slot, call: _Call, want_std: Bool) raises:
    if not slot[].fitted:
        _prior(slot, call, GP_PRIOR_STD if want_std else _PRIOR_MEAN)  # lane w708: scikit-learn's prior before a fit
        return
    var route = call[].route
    var caps = route.flags
    var resident = (caps & GP_CAP_RESIDENT) == GP_CAP_RESIDENT
    var q = call[].x.rows
    var source = call[].x.data
    _whole(call)
    _dense(call[].x, MEMBER_F32, "X")
    var d = slot[].cols
    if call[].x.cols != d:
        raise Error(String(_GPR) + ": X has " + String(call[].x.cols) + " features, fit saw " + String(d))
    _dense(call[].dst, MEMBER_F32, "the output buffer")
    var outputs = slot[].outputs
    if call[].dst.rows != q or call[].dst.cols != outputs:
        raise Error("ValueError: the output buffer holds one value per row of X"
                    + (String(" and target") if outputs > 1 else String("")))
    if q == 0:
        return
    if not resident and (call[].flags & MEMBER_X_TESTED) == 0:
        # These entries return no status word: the query is tested here
        # (MEMBER_X_TESTED: the public door's scan did, in its words).
        _finite(call[].x, "X")
    var driver = GPDriver(route.entry.call)
    var lease = 0
    var way = 1 if (caps & GP_CAP_POINTER) == GP_CAP_POINTER else 0
    if resident:
        # X_train_, alpha_ and L_ cross to the device once per fitted state
        # (the estimator's `gp_resident_lease`): the lease is opened at the
        # first resident query and closed at the next fit, import or free.
        lease = _lease_once(slot, route.entry)
        way = 2
    var mean = List[Float32]()
    var variance = List[Float32]()
    var clamped = List[Int32]()
    var flags = MemberLeft(MemberHandoff())
    var mean_address = call[].dst.data
    var var_address = 0
    var std_address = 0
    var clamped_address = 0
    if want_std:
        # (lane w1132c) both outputs in hand-off slots, their words here: no list of them, nor of the variance nobody reads
        var there = call[].dst.data < 0
        if there and not (resident and call[].y.data < 0):
            raise Error("TypeError: a GaussianProcessRegressor member leaves predict_std's deviations in a slot beside the "
                        + "means in one, on its resident query")
        mean = List[Float32](length=1 if there else q * outputs, fill=Float32(0))
        variance = List[Float32](length=1 if there else q, fill=Float32(0))
        mean_address = Int(mean.unsafe_ptr())
        if call[].y.dense_host(MEMBER_F32) and call[].y.rows == q and call[].y.cols == outputs:
            # PREDICT_STD with `y` given (rows x 1 host float32): the same
            # query's mean too, as predict(return_std=True) returns both from
            # one query (IterativeImputer's sample_posterior draws read the
            # pair; lane mf-iterimp, 2026-11-23). No second query is made.
            mean_address = call[].y.data
        if call[].weights.dense_host(MEMBER_I32) and call[].weights.rows == q and call[].weights.cols == 1:
            # PREDICT_STD with `weights` given (rows x 1 host int32; lane
            # typed-core-L2, wave 4f): the entry's per-row clamp flags are
            # written there (the public `clamped_`) and `call.value` answers
            # their count (`n_clamped_`). Not given: the state's scratch.
            clamped_address = call[].weights.data
        elif there:
            # (lane w1132c) nor of the flags: a slot of the state's own, read at the first ask of `clamped_` (`_export`)
            flags = MemberLeft(member_handoff_new(route, q, 1, MEMBER_I32))
            clamped_address = member_x_word(flags.slot.view())
        else:
            clamped = List[Int32](length=q, fill=Int32(0))
            clamped_address = Int(clamped.unsafe_ptr())
        var_address = 0 if there else Int(variance.unsafe_ptr())
        std_address = call[].dst.data
    var normalize = slot[].params[2] != 0.0
    var answer = driver.gpr_query(GPRQueryRequest(slot[].x_fit, Int(slot[].factor.unsafe_ptr()),
        Int(slot[].dual.unsafe_ptr()), source, mean_address, var_address, std_address, clamped_address,
        slot[].rows, d, q, slot[].kernel.view(), slot[].info, want_std, normalize, slot[].y_std, slot[].y_mean,
        way, lease, outputs, _scales(slot)))
    if resident:
        # The entry's status word: 0 = every query word finite.
        admitted_finite_refuse(answer.finite, _GPR)
    if want_std:
        call[].value = Float64(answer.value)
        if flags.slot.given() or len(clamped) == q:
            _drop_flags(slot)  # the last call's
        if flags.slot.given():
            slot[].flags_slot = flags.slot.slot
            slot[].flags_store = flags.slot.store
            slot[].flags_rows = q
            flags.slot.slot = -1  # (the state's from here)
            slot[].clamped = List[Int32]()
            slot[].n_clamped = List[Float64](length=1, fill=Float64(answer.value))
        elif len(clamped) == q:
            # the flags the entry wrote into this call's scratch (no `weights` given: the C path), KEPT as the public
            # `clamped_` / `n_clamped_` instead of dropped (lane M-GP; moved, not copied; a caller giving `weights`,
            # the Python door, keeps its own and this costs it nothing)
            swap(slot[].clamped, clamped)
            slot[].n_clamped = List[Float64](length=1, fill=Float64(answer.value))
    _ = mean^
    _ = variance^
    _ = clamped^


# THE FAMILY QUERIES (MEMBER_FAMILY_QUERY on MEMBER_OP_PREDICT, `call.block`;
# lane typed-core-L2, wave 4f): the regressor's public paths beside predict,
# moved from its door (the same provider requests, operands and order).
#   1 COVARIANCE (predict(return_cov=True)): x float32 (rows x features) ->
#     dst float32 (rows x rows, the posterior covariance), y float32 (rows
#     x 1, the mean).
#   2 SAMPLE (sample_y): x as above -> dst float32 of at least
#     max(1, rows * n) words (rows x n draws); n = `call.classes` as the
#     caller was given it (the provider refuses n < 1 by name); y a host
#     int64 1 x 2 view (seed low 32 bits, seed high 32 bits).
#   3 LML (log_marginal_likelihood(theta)): x float64 (1 x F, theta in log
#     space, F the free hyperparameters) -> dst float64 (1 x max(1, F), the
#     gradient), `call.value` the log marginal likelihood of the fitted
#     kernel with its free values at exp(theta) (the provider's transform),
#     over X_train_, y_train_ and the ridge used; a failed factorization
#     answers -inf and a zero gradient.
# COVARIANCE and SAMPLE return no status word: X is tested here unless
# MEMBER_X_TESTED (the public door scanned it, in its words).
comptime GP_QUERY_COVARIANCE = 1
comptime GP_QUERY_SAMPLE = 2
comptime GP_QUERY_LML = 3


def _lml_at(slot: _Slot, call: _Call, theta: Int, count: Int, mut gradient: List[Float64],
            move_kernel: Bool = False) raises -> Float64:
    """THE ONE BODY of log_marginal_likelihood(theta) (both forms of `_lml`): `count` float64 words of theta (log
    space) at `theta` -> the log marginal likelihood of the fitted kernel with its free values at exp(theta) (the
    provider's transform) over X_train_, y_train_ and the ridge used, and `gradient` (max(1, F) words). A failed
    factorization answers -inf and a zero gradient, as scikit-learn (_gpr.py:593). The length check is the public
    method's (bindings/gpr_member_public_door.mojo `_gpr_log_marginal_likelihood`: theta's length against kernel_'s
    n_dims, the member's F). `move_kernel` (clone_kernel=False; lane w708a): kernel_ is that kernel from here on, also
    when it does not factor, while L_ and alpha_ stay the fit's (scikit-learn: `kernel = self.kernel_; kernel.theta =
    theta`), so every later query runs with it."""
    var free = Int(slot[].params[10])
    if count != free:
        raise Error(String(_GPR_PUBLIC) + ": theta has " + String(count) + " entries, kernel_ has " + String(free)
                    + " free hyperparameters")
    if slot[].y_fit == 0:
        raise Error("ValueError: log_marginal_likelihood reads y_train_, which this loaded GaussianProcessRegressor does not hold; fit it again")
    var route = call[].route
    var driver = GPDriver(route.entry.call)
    var params = List[Float64](length=count, fill=0.0)
    _ = driver.theta(GPThetaRequest(theta, Int(params.unsafe_ptr()), count))
    var kernel = _with_values(slot, params, True)
    gradient = List[Float64](length=max(count, 1), fill=0.0)
    var scalars = List[Float64](length=2, fill=0.0)
    # (X_train_ and y_train_ of a fit given slots stay in the state's own, whose words the entry reads there)
    var info = driver.gpr_gradient(GPRGradientRequest(slot[].x_fit, slot[].y_fit,
        Int(slot[].flags.unsafe_ptr()), Int(gradient.unsafe_ptr()), Int(scalars.unsafe_ptr()), slot[].rows,
        slot[].cols, kernel.view(), slot[].alpha_used, slot[].outputs))
    var lml = scalars[1]
    if info != 0:
        for i in range(max(count, 1)):  # small-loop(the free hyperparameters' gradient words)
            gradient[i] = 0.0
        lml = -inf[DType.float64]()
    _ = params^
    if move_kernel:
        swap(slot[].kernel, kernel)
    _ = kernel^
    _ = scalars^
    return lml


def _lml(slot: _Slot, call: _Call) raises:
    """log_marginal_likelihood of the regressor, in its two forms (one body, `_lml_at`). THE DOOR'S (a `dst` given):
    x float64 1 x F theta -> dst the gradient (max(1, F) words), `call.value` the value. THE C PATH'S (no `dst`: the
    method's outputs are RESULT blocks, gp.json; lane M-GP): `_lml_call`."""
    if (call[].flags & MEMBER_FIT_OPTIONS) != 0 or not call[].dst.given():
        _lml_call(slot, call)
        return
    var free = Int(slot[].params[10])
    var count = call[].x.rows * call[].x.cols
    if count > 0:  # a kernel with no free hyperparameter takes an empty theta
        _dense(call[].x, MEMBER_F64, "theta")
    _dense(call[].dst, MEMBER_F64, "the gradient output")
    if call[].dst.rows * call[].dst.cols != max(free, 1):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Gp log_marginal_likelihood gradient holds max(1, F) float64 words")
    var gradient = List[Float64]()
    var lml = _lml_at(slot, call, call[].x.data, count, gradient)
    var dst = _F64P(unsafe_from_address=call[].dst.data)
    for i in range(max(count, 1)):  # small-loop(the free hyperparameters' gradient words)
        dst[unsafe_offset=i] = gradient[i]
    call[].value = lml


#: The C path's option words of log_marginal_likelihood (gp.json, the method's keywords; lane M-GP): word 0
#: eval_gradient's value, word 1 whether it was given other than None (none_flag_word), word 2 whether theta was
#: given other than None (none_flag_word), word 3 theta's length (count_tail), word 4 clone_kernel's truth (lane w708a);
#: theta's values follow the five words
comptime _LML_WORDS = 5


def _lml_call(slot: _Slot, call: _Call) raises:
    """GaussianProcessRegressor.log_marginal_likelihood(theta=None, eval_gradient=False, clone_kernel=True) on the C
    path, moved from the Python door (bindings/gpr_member_public_door.mojo `_gpr_log_marginal_likelihood`, whose
    refusals and order it keeps; the door switches to this body in the Python pass): its value and gradient kept as
    the call's RESULT blocks _B_LML_CALL / _B_GRAD_CALL. theta None: eval_gradient truthy is refused, a failed fit
    (info_ != 0) is refused, else the fitted value (log_marginal_likelihood_value_, the same word). theta given:
    eval_gradient must be one of True / False (Python's `in (True, False)`: 0, 1, 0.0, 1.0 too), then `_lml_at`;
    the gradient is kept only when eval_gradient is true. The keywords' DEFAULTS (theta None, eval_gradient False)
    have ONE source, the schema (gp.json): the host packs them for a C call given no keyword (audit-p3-m-gp SHARED
    NEED S1), so a call without option words is refused here. clone_kernel=False moves kernel_ to theta (`_lml_at`);
    without a theta there is nothing to move it to, as in scikit-learn."""
    if (call[].flags & MEMBER_FIT_OPTIONS) == 0 or call[].param_count < _LML_WORDS or not call[].params:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Gp log_marginal_likelihood call takes " + String(_LML_WORDS)
                    + " option words (MEMBER_FIT_OPTIONS; the schema packs the keywords' defaults), then theta")
    var words = _F64P(unsafe_from_address=call[].params)
    var eval_value = words[unsafe_offset=0]
    var eval_given = words[unsafe_offset=1] != 0.0
    var theta_given = words[unsafe_offset=2] != 0.0
    var count = Int(words[unsafe_offset=3])
    if theta_given and (count < 0 or call[].param_count < _LML_WORDS + count):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Gp log_marginal_likelihood call's theta words do not match its count")
    slot[].call_lml = List[Float64](length=1, fill=0.0)
    slot[].call_grad = List[Float64]()
    if not theta_given:
        if eval_given and eval_value != 0.0:  # Python's bool(eval_gradient) (NaN is truthy)
            raise Error(String(_GPR_PUBLIC) + ": eval_gradient=True needs a theta (the gradient is taken at the theta "
                        + "you pass), as in scikit-learn")
        if slot[].info != 0:
            # (2026-12-16) the text named internal record numbers and an agent task; it now tells the user the cause
            # and the remedy. The behaviour is unchanged: no theta, a failed fit: refused; a theta: -inf (`_lml_at`).
            raise Error("RuntimeError: " + String(_GPR_PUBLIC) + ": the fit's factorization "
                        + "failed (info=" + String(slot[].info) + "): the leading minor of order "
                        + String(slot[].info) + " of K + alpha*I is not positive definite, so "
                        + "there is no log marginal likelihood to report. This kernel and alpha "
                        + "do not describe these points; the usual causes are duplicate or "
                        + "near-duplicate training rows, a length scale far larger than the "
                        + "spread of the data, and alpha=0. Raise alpha or change the kernel "
                        + "and fit again. log_marginal_likelihood(theta) with a theta answers "
                        + "-inf where the factorization fails, as scikit-learn does.")
        slot[].call_lml[0] = slot[].lml
        return
    if not eval_given or not (eval_value == 0.0 or eval_value == 1.0):
        raise Error("TypeError: " + String(_GPR_PUBLIC) + ": eval_gradient must be a bool")
    var gradient = List[Float64]()
    var lml = _lml_at(slot, call, call[].params + _LML_WORDS * size_of[Float64](), count, gradient, words[unsafe_offset=4] == 0.0)
    slot[].call_lml[0] = lml
    if eval_value != 0.0:
        gradient.resize(count, 0.0)  # max(1, F) words -> F: the public gradient has one entry per theta entry
        slot[].call_grad = gradient^


@fieldwise_init
struct _SampleOptions(ImplicitlyCopyable, Movable):
    """sample_y's n_samples and its seed's two 32-bit halves."""
    var samples: Int
    var seed_low: Int
    var seed_high: Int


def _sample_options(call: _Call) raises -> _SampleOptions:
    """sample_y's keywords, of a fitted regressor's draws and the prior's. Two forms of the same request. THE DOOR'S: n
    in `call.classes`, the seed's two 32-bit halves in `y` (a host int64 1 x 2 view). THE C PATH'S (lane M-GP;
    core/member_host_door.mojo `member_host_call`): the method's keywords as its option words (gp.json sample_y: word 0
    n_samples, words 1-2 random_state split in two 32-bit halves, SPLIT32), with MEMBER_FIT_OPTIONS. The keywords'
    DEFAULTS have ONE source, the schema (gp.json sample_y: n_samples=1, random_state=0, Python's signature): the host
    packs them for a C call given no keyword (audit-p3-m-gp SHARED NEED S1); a call carrying neither form is refused
    here, never answered with defaults stated a second time. Once per sample_y call."""
    if (call[].flags & MEMBER_FIT_OPTIONS) != 0:
        if call[].param_count < 3 or not call[].params:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Gp sample_y call takes three option words (n_samples, seed low, seed high)")
        var words = _F64P(unsafe_from_address=call[].params)
        return _SampleOptions(Int(words[unsafe_offset=0]), Int(words[unsafe_offset=1]), Int(words[unsafe_offset=2]))
    if call[].y.given():
        _dense(call[].y, MEMBER_I64, "the seed words")
        if call[].y.rows * call[].y.cols != 2:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Gp sample_y seed is two int64 words (low, high)")
        var seed = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=call[].y.data)
        return _SampleOptions(call[].classes, Int(seed[unsafe_offset=0]), Int(seed[unsafe_offset=1]))
    raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Gaussian process's sample_y reads n_samples and random_state by name: "
                + "make the state with mojolearn_estimator_new_named")


def _family_query(slot: _Slot, call: _Call) raises:
    var which = call[].block
    if not slot[].fitted:
        # the public method's own words (lane M-GP: the C path reaches this member without the Python door, whose
        # `_gpr_fitted` raised them first, bindings/gpr_member_public_door.mojo:855, :882, :934)
        if which == GP_QUERY_COVARIANCE or which == GP_QUERY_SAMPLE:
            # lane w708: predict_cov and sample_y of the prior, as scikit-learn's before a fit
            _prior(slot, call, GP_PRIOR_COVARIANCE if which == GP_QUERY_COVARIANCE else GP_PRIOR_SAMPLE)
            return
        if which == GP_QUERY_LML:
            raise Error(String(_GPR_PUBLIC) + ": call fit() first")
        raise Error("NotFittedError: This GaussianProcessRegressor instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    if which == GP_QUERY_LML:
        _lml(slot, call)
        return
    if which != GP_QUERY_COVARIANCE and which != GP_QUERY_SAMPLE:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Gp regressor has no family query " + String(which))
    _whole(call)
    _dense(call[].x, MEMBER_F32, "X")
    var q = call[].x.rows
    var d = slot[].cols
    if call[].x.cols != d:
        raise Error(String(_GPR) + ": X has " + String(call[].x.cols) + " features, fit saw " + String(d))
    if (call[].flags & MEMBER_X_TESTED) == 0 and call[].x.data >= 0:  # (a slot's word: the provider tests its rows there)
        _finite(call[].x, "X")
    var route = call[].route
    var driver = GPDriver(route.entry.call)
    var normalize = slot[].params[2] != 0.0
    var outputs = slot[].outputs
    var training = slot[].x_fit  # (below 0 the word of the state's own slot, which the provider reads there)
    if which == GP_QUERY_COVARIANCE:
        _dense(call[].dst, MEMBER_F32, "the covariance output")
        # The mean output is the method's SECOND output (C_LIBRARY_PASS3_SPEC.md 2.6, gp.json predict_cov "outputs"):
        # optional on the C path, where a caller asking the covariance alone gives none; the request then writes it
        # into this call's own scratch (one q-word buffer, only for such a call). The Python door always gives it.
        var mean_scratch = List[Float32]()
        var mean_address = call[].y.data
        if call[].y.given():
            _dense(call[].y, MEMBER_F32, "the mean output")
        else:
            mean_scratch = List[Float32](length=max(q * outputs, 1), fill=Float32(0))
            mean_address = Int(mean_scratch.unsafe_ptr())
        if (call[].dst.rows != q or call[].dst.cols != q * outputs
                or (call[].y.given() and (call[].y.rows != q or call[].y.cols != outputs))):
            raise Error("ValueError: the covariance output is rows x rows and the mean output one value per row of X"
                        + (String(", each once per target") if outputs > 1 else String("")))
        _ = driver.gpr_covariance(GPRCovarianceRequest(training, Int(slot[].factor.unsafe_ptr()),
            Int(slot[].dual.unsafe_ptr()), call[].x.data, mean_address, call[].dst.data, slot[].rows, d, q,
            slot[].kernel.view(), slot[].info, normalize, slot[].y_std, slot[].y_mean, outputs, _scales(slot)))
        _ = len(mean_scratch)  # written by the request through `mean_address`: named again past it
        return
    var options = _sample_options(call)
    var n = options.samples
    # Never a zero-length destination: n_samples < 1 still addresses one real word, so the provider refuses it in
    # its own words (gaussian_process/checks/sample_y.mojo `gp_sample_y_validate`), as the door's 1-word buffer does
    # (a C caller then has no output to give)
    var one = List[Float32]()
    var destination = call[].dst.data
    if q * n >= 1:
        _dense(call[].dst, MEMBER_F32, "the sample output")
        if call[].dst.rows * call[].dst.cols < q * outputs * n:
            raise Error("ValueError: the sample output holds max(1, rows * n_samples) values"
                        + (String(" per target") if outputs > 1 else String("")))
    else:
        one = List[Float32](length=1, fill=Float32(0))
        destination = Int(one.unsafe_ptr())
    _ = driver.gpr_sample(GPRSampleRequest(training, Int(slot[].factor.unsafe_ptr()),
        Int(slot[].dual.unsafe_ptr()), call[].x.data, destination, slot[].rows, d, q, slot[].kernel.view(),
        slot[].info, n, options.seed_low, options.seed_high, normalize, slot[].y_std, slot[].y_mean, outputs,
        _scales(slot)))
    _ = len(one)  # the provider's destination when n_samples < 1: named again past the request


def _own_views(slot: _Slot):
    """THE LIFETIME RULE (MEMBER_EXPORT_OWN): copy the borrowed X_train_
    (and the regressor's borrowed y_train_) into the state, once; the state
    reads its own words from then on. A device lease opened over the
    borrowed words is closed: the next resident query opens one over the
    state's own (one upload, only for a state that is kept past its fit
    buffers). Two copies of independent blocks, each one memcpy."""
    var moved = False
    var count = slot[].rows * slot[].cols
    # A kept fold slot (x_fit < 0) is the state's own already.
    if slot[].x_fit > 0 and (slot[].x_fit != Int(slot[].x_owned.unsafe_ptr()) or len(slot[].x_owned) != count):
        var owned = List[Float32](length=count, fill=Float32(0))
        if count > 0:
            unsafe_memcpy(dest=owned.unsafe_ptr(), src=_f32p(slot[].x_fit), count=count)
        slot[].x_owned = owned^
        slot[].x_fit = Int(slot[].x_owned.unsafe_ptr())
        moved = True
    var n = slot[].rows * slot[].outputs
    # (a kept slot, y_fit < 0, is the state's own already)
    if slot[].y_fit > 0 and (slot[].y_fit != Int(slot[].y_owned.unsafe_ptr()) or len(slot[].y_owned) != n):
        var kept = List[Float32](length=n, fill=Float32(0))
        if n > 0:
            unsafe_memcpy(dest=kept.unsafe_ptr(), src=_f32p(slot[].y_fit), count=n)
        slot[].y_owned = kept^
        slot[].y_fit = Int(slot[].y_owned.unsafe_ptr())
        moved = True
    if moved:
        _drop_lease(slot)


def _x_train_words(slot: _Slot) raises -> Int:
    """X_train_ as host words for an export: the caller's fit view or the
    imported words, or, for a fold fit, the kept slot read once into
    `x_owned` (the x_prep transport's read, bindings/arena_cache_run.mojo
    `arena_store_read`; lane vdf-scope-gp). The slot stays X_train_ for
    every query; the words are valid until the next fit, import or free."""
    if slot[].x_fit >= 0:
        return slot[].x_fit
    var count = slot[].rows * slot[].cols
    if len(slot[].x_owned) != count:
        var words = List[Float32](unsafe_uninit_length=count)
        arena_store_read(slot[].x_store, slot[].x_slot, Int(words.unsafe_ptr()), count)
        slot[].x_owned = words^
    return Int(slot[].x_owned.unsafe_ptr())


def _y_train_words(slot: _Slot) raises -> Int:
    """y_train_ as host words (lane w1132c): `_x_train_words` of the targets, whose slot is read once into `y_owned`."""
    if slot[].y_fit >= 0:
        return slot[].y_fit
    var count = slot[].rows * slot[].outputs
    if len(slot[].y_owned) != count:
        var words = List[Float32](unsafe_uninit_length=count)
        arena_store_read(slot[].y_store, slot[].y_slot, Int(words.unsafe_ptr()), count)
        slot[].y_owned = words^
    return Int(slot[].y_owned.unsafe_ptr())


def _export(slot: _Slot, call: _Call) raises:
    """A view of one fitted block. X_train_ (and y_train_ without
    normalize_y) is the caller's fit view or the imported words; the rest is
    owned here. Valid until this state's next fit, import or free."""
    if not slot[].fitted:
        raise Error("NotFittedError: This GaussianProcessRegressor instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    if (call[].flags & MEMBER_EXPORT_OWN) != 0:
        _own_views(slot)
        return
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= _BLOCKS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: this Gp member has " + String(_BLOCKS) + " fitted blocks")
        block = MEMBER_BLOCK_SCALARS if block == 0 else (
            _B_STATS if block == _BLOCKS - 1 else MEMBER_BLOCK_FAMILY + block - 1)
    var free = len(slot[].theta) if slot[].optimized else 0
    if block == MEMBER_BLOCK_SCALARS:
        slot[].scalars = List[Float64](length=_SCALARS, fill=0.0)
        slot[].scalars[0] = slot[].params[0]
        slot[].scalars[1] = Float64(slot[].rows)
        slot[].scalars[2] = Float64(slot[].cols)
        slot[].scalars[3] = Float64(slot[].info)
        slot[].scalars[4] = Float64(slot[].nb)
        slot[].scalars[5] = slot[].logdet
        slot[].scalars[6] = slot[].ydotalpha
        slot[].scalars[7] = slot[].lml
        slot[].scalars[8] = slot[].y_mean
        slot[].scalars[9] = slot[].y_std
        slot[].scalars[10] = slot[].params[2]
        slot[].scalars[11] = slot[].alpha_used
        slot[].scalars[12] = 1.0 if slot[].optimized else 0.0
        slot[].scalars[13] = Float64(free)
        slot[].scalars[14] = Float64(slot[].run_count)
        slot[].scalars[15] = Float64(len(slot[].kernel.kinds))
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, _SCALARS, MEMBER_F64)
    elif block == _B_X:
        call[].dst = MemberMatrix(_x_train_words(slot), slot[].rows, slot[].cols)
    elif block == _B_Y:
        call[].dst = MemberMatrix(_y_train_words(slot), slot[].rows, slot[].outputs)
    elif block == _B_STATS:
        # the targets' means, then their standard deviations (float32 values, widened exactly)
        var outputs = slot[].outputs
        slot[].stats = List[Float64](length=2 * outputs, fill=0.0)
        if outputs == 1:
            slot[].stats[0] = slot[].y_mean
            slot[].stats[1] = slot[].y_std
        else:
            for t in range(outputs):  # small-loop(two words a target)
                slot[].stats[t] = Float64(slot[].scales[outputs + t])
                slot[].stats[outputs + t] = Float64(slot[].scales[t])
        call[].dst = MemberMatrix(Int(slot[].stats.unsafe_ptr()), 2, outputs, MEMBER_F64)
    elif block == _B_L:
        call[].dst = MemberMatrix(Int(slot[].factor.unsafe_ptr()), slot[].rows, slot[].rows)
    elif block == _B_DUAL:
        call[].dst = MemberMatrix(Int(slot[].dual.unsafe_ptr()), slot[].rows, slot[].outputs)
    elif block == _B_KPARAMS:
        call[].dst = MemberMatrix(Int(slot[].kernel.parameters.unsafe_ptr()), 1, len(slot[].kernel.parameters))
    elif block == _B_KSCALES:
        call[].dst = MemberMatrix(Int(slot[].kernel.scales.unsafe_ptr()), 1, len(slot[].kernel.scales))
    elif block == _B_THETA:
        call[].dst = MemberMatrix(Int(slot[].theta.unsafe_ptr()), 1 if free > 0 else 0, free, MEMBER_F64)
    elif block == _B_VALUES:
        call[].dst = MemberMatrix(Int(slot[].values.unsafe_ptr()), 1 if free > 0 else 0, free, MEMBER_F64)
    elif block == _B_RUNS:
        var runs = slot[].run_count if slot[].optimized else 0
        call[].dst = MemberMatrix(Int(slot[].runs.unsafe_ptr()), runs, 4, MEMBER_F64)
    elif block == _B_LML_CALL or block == _B_GRAD_CALL:
        _call_lml_export(slot, call, block)
    elif block == _B_SIDES and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # theta_at_bounds_: where the search left each entry of its theta in its box (`gp_opt_side`), made at this read
        var sides = List[Int32](capacity=free)
        for p in range(free):  # small-loop(the kernel's searched numbers)
            sides.append(gp_opt_side(Float32(slot[].theta[p]), slot[].bounds[2 * p], slot[].bounds[2 * p + 1]))
        slot[].theta_sides = sides^
        call[].dst = MemberMatrix(Int(slot[].theta_sides.unsafe_ptr()), 1, free, MEMBER_I32)
    elif block == _B_KERNEL_SPEC and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        call[].dst = _kernel_spec(slot)  # kernel_ (lane lack-a2): the fitted kernel, a spec state's words
    elif block == _B_CLAMPED or block == _B_N_CLAMPED:
        # the last predict(return_std=True)'s clamp flags and their count (the public `clamped_` / `n_clamped_`,
        # which Python sets on that call: before one, the attribute does not exist)
        if len(slot[].n_clamped) == 0:
            raise Error("AttributeError: 'GaussianProcessRegressor' object has no attribute '"
                        + (String("clamped_") if block == _B_CLAMPED else String("n_clamped_")) + "'")
        if block == _B_CLAMPED and slot[].flags_slot >= 0:
            # (lane w1132c) left on the device by a call whose answers stayed there: read once, at the first ask
            var words = List[Int32](unsafe_uninit_length=slot[].flags_rows)
            arena_store_read(slot[].flags_store, slot[].flags_slot, Int(words.unsafe_ptr()), slot[].flags_rows)
            slot[].clamped = words^
            _drop_flags(slot)
        if block == _B_CLAMPED:
            call[].dst = MemberMatrix(Int(slot[].clamped.unsafe_ptr()), 1, len(slot[].clamped), MEMBER_I32)
        else:
            call[].dst = MemberMatrix(Int(slot[].n_clamped.unsafe_ptr()), 1, 1, MEMBER_F64)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Gp member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = _BLOCKS


def _kernel_spec(slot: _Slot) raises -> MemberMatrix:
    """`_B_KERNEL_SPEC` (lane lack-a2; module constant note): the fitted kernel's canonical spec words (`_kernel_words`)
    in `slot.spec` (rebuilt per ask: once per kernel_ read), as a float64 1 x words view."""
    # word 0 the new state's member KIND, then its WHOLE NEW words, whose own word 0 is the kind again (the spec's
    # canonical layout: kind, N, S, F, B, table; core/member_host_door.mojo member_host_attribute_state drops word 0
    # only, as `_gpc_estimator_export` lays out its items). rt-classical: the kind went once, so the new state's words
    # began at N and `_parse_spec` refused them ("words do not match their counts", smoke_lacka.h:264)
    var words = _kernel_words(slot, slot[].kernel)
    var kind = words[0]
    words.insert(0, kind)
    slot[].spec = words^
    return MemberMatrix(Int(slot[].spec.unsafe_ptr()), 1, len(slot[].spec), MEMBER_F64)


def _compound_spec(slot: _Slot) raises -> MemberMatrix:
    """`_B_KERNEL_SPEC` of a classifier of more than two classes (lane w708b): scikit-learn's kernel_ there,
    CompoundKernel([estimator.kernel_ for each one-vs-rest fit]) (_gpc.py `kernel_`): the state's kind, then its NEW
    words: the kind, the fit count, each fit's kernel as [word count, canonical words]. The fits share `slot.kernel`
    until the optimizer or log_marginal_likelihood(theta, clone_kernel=False) gave each its own. Once per kernel_
    read."""
    var words: List[Float64] = [Float64(GP_SPEC_COMPOUND), Float64(GP_SPEC_COMPOUND), Float64(slot[].members)]
    for u in range(slot[].members):  # driver-loop: over the one-vs-rest fits (model structure)
        var own = _kernel_words(slot, slot[].class_kernels[u]) if len(slot[].class_kernels) > 0 else _kernel_words(
            slot, slot[].kernel)
        words.append(Float64(len(own)))
        words.extend(own^)
    slot[].spec = words^
    return MemberMatrix(Int(slot[].spec.unsafe_ptr()), 1, len(slot[].spec), MEMBER_F64)


def _kernel_words(slot: _Slot, kernel: GPKernelStorage) raises -> List[Float64]:
    """`kernel` (the state's fitted kernel, or one fit's own) in a kernel specification's canonical words: the NEW
    words' table (header words 8 .. 11 and the postfix arrays after the 12-word header) copied, its parameters[N] and
    scales[S] replaced by `kernel`'s (float32 widened exactly); the root (the last postfix node) names the kind."""
    ref p = slot[].params
    if len(p) < 12:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Gp state holds no kernel table")
    var n = Int(p[8])
    var s = Int(p[9])
    if n < 1 or len(kernel.kinds) != n or len(p) < 12 + 4 * n + s:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Gp state's fitted kernel does not match its table")
    var root = Int(kernel.kinds[n - 1])
    var kind = gp_spec_of_node(root)
    if kind < 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Gp kernel's root node code " + String(root) + " names no kernel class")
    var words = List[Float64](capacity=2 + len(p) - 8)
    words.append(Float64(kind))
    for k in range(8, len(p)):  # small-loop(the kernel table's words, once per kernel_ read)
        words.append(p[k])
    for i in range(n):  # small-loop(the kernel's nodes: the fitted parameters)
        words[GP_SPEC_HEAD + n + i] = Float64(kernel.parameters[i])
    for j in range(s):  # small-loop(the kernel's length scales: the fitted values)
        words[GP_SPEC_HEAD + 3 * n + j] = Float64(kernel.scales[j])
    return words^


def _call_lml_export(slot: _Slot, call: _Call, block: Int) raises:
    """The last log_marginal_likelihood call's RESULT blocks (either kind; lane M-GP): its value (1 float64) and its
    gradient (F float64; empty when eval_gradient was false or no theta was given). Read right after that call by
    core/member_host_door.mojo `member_host_call` (the method's `out_blocks`)."""
    if len(slot[].call_lml) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: this Gp state answered no log_marginal_likelihood call yet")
    if block == _B_LML_CALL:
        call[].dst = MemberMatrix(Int(slot[].call_lml.unsafe_ptr()), 1, 1, MEMBER_F64)
    else:
        var count = len(slot[].call_grad)
        call[].dst = MemberMatrix(Int(slot[].call_grad.unsafe_ptr()), 1 if count > 0 else 0, count, MEMBER_F64)


def _copy_f32(view: MemberMatrix, what: String) raises -> List[Float32]:
    _dense(view, MEMBER_F32, what)
    var count = view.rows * view.cols
    var words = List[Float32](length=max(1, count), fill=Float32(0))
    if count > 0:
        unsafe_memcpy(dest=words.unsafe_ptr(), src=_f32p(view.data), count=count)
    return words^


def _take_x(slot: _Slot, call: _Call) raises:
    """X_train_ in, copied into `x_owned`."""
    slot[].x_owned = _copy_f32(call[].x, "X_train_")
    slot[].x_fit = Int(slot[].x_owned.unsafe_ptr())


def _import(slot: _Slot, call: _Call) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state.
    The scalars come first; blocks 1 (X_train_), 3 (L_), 4 (alpha_), 5 and
    6 (the fitted kernel) are required, the rest optional."""
    _drop_device(slot)
    var block = call[].block
    if block == MEMBER_BLOCK_SCALARS:
        _dense(call[].x, MEMBER_F64, "the scalars block")
        if call[].x.rows * call[].x.cols != _SCALARS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Gp scalars block is sixteen float64 words")
        var words = _F64P(unsafe_from_address=call[].x.data)
        if Int(words[unsafe_offset=0]) != Int(slot[].params[0]):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Gp scalars block holds another kind")
        if Int(words[unsafe_offset=15]) != len(slot[].base.kinds):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Gp scalars block holds another kernel")
        slot[].clear()
        slot[].rows = Int(words[unsafe_offset=1])
        slot[].cols = Int(words[unsafe_offset=2])
        slot[].info = Int(words[unsafe_offset=3])
        slot[].nb = Int(words[unsafe_offset=4])
        slot[].logdet = words[unsafe_offset=5]
        slot[].ydotalpha = words[unsafe_offset=6]
        slot[].lml = words[unsafe_offset=7]
        slot[].y_mean = words[unsafe_offset=8]
        slot[].y_std = words[unsafe_offset=9]
        slot[].alpha_used = words[unsafe_offset=11]
        # lane SFIX-RESTORE: the optimizer's record (`_export` words 12 and 14), with blocks 7 to 9 below
        slot[].optimized = words[unsafe_offset=12] != 0.0
        slot[].run_count = Int(words[unsafe_offset=14])
        slot[].kernel = slot[].base.copy()
    elif block == _B_THETA or block == _B_VALUES or block == _B_RUNS:
        # The optimizer's theta, its free values and its restart records (blocks 7 to 9 of the SAVE walk; empty
        # when not optimized). Before (lane SFIX-RESTORE) the walk's restore refused them ("imports no fitted block
        # 70 / 71 / 72") and so never completed. Copied as float64 words; their counts are checked at completion.
        var count = call[].x.rows * call[].x.cols
        var words = List[Float64](length=count, fill=0.0)
        if count > 0:
            _dense(call[].x, MEMBER_F64, "the optimizer block")
            unsafe_memcpy(dest=words.unsafe_ptr(), src=_F64P(unsafe_from_address=call[].x.data), count=count)
        if block == _B_THETA:
            slot[].theta = words^
        elif block == _B_VALUES:
            slot[].values = words^
        else:
            if call[].x.cols != 4 and count > 0:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Gp optimizer runs block is runs x 4 float64 words")
            slot[].runs = words^
    elif block == _B_STATS:
        # `_export`'s: 2 x T. One target's are the scalars block's words 8 and 9 already
        _dense(call[].x, MEMBER_F64, "the target means and deviations")
        var outputs = call[].x.cols
        if call[].x.rows != 2 or outputs < 1:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Gp target means and deviations are 2 x T float64 words")
        if outputs > 1:
            var words = _F64P(unsafe_from_address=call[].x.data)
            slot[].scales = List[Float32](length=2 * outputs, fill=Float32(0))
            for t in range(outputs):  # small-loop(two words a target)
                slot[].scales[t] = Float32(words[unsafe_offset=outputs + t])
                slot[].scales[outputs + t] = Float32(words[unsafe_offset=t])
    elif block == _B_X:
        if call[].x.rows != slot[].rows or call[].x.cols != slot[].cols:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Gp X_train_ block does not match the scalars block")
        _take_x(slot, call)
    elif block == _B_Y:
        var count = call[].x.rows * call[].x.cols
        if slot[].rows < 1 or count < slot[].rows or count % slot[].rows != 0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Gp y_train_ block does not match the scalars block")
        slot[].outputs = count // slot[].rows
        slot[].y_owned = _copy_f32(call[].x, "y_train_")
        slot[].y_fit = Int(slot[].y_owned.unsafe_ptr())
    elif block == _B_L:
        if call[].x.rows * call[].x.cols != slot[].rows * slot[].rows:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Gp L_ block does not match the scalars block")
        slot[].factor = _copy_f32(call[].x, "L_")
    elif block == _B_DUAL:
        var count = call[].x.rows * call[].x.cols
        if slot[].rows < 1 or count < slot[].rows or count % slot[].rows != 0 or (
                slot[].y_fit != 0 and count != slot[].rows * slot[].outputs):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Gp alpha_ block does not match the scalars block")
        slot[].outputs = count // slot[].rows
        slot[].dual = _copy_f32(call[].x, "alpha_")
    elif block == _B_KPARAMS:
        if call[].x.rows * call[].x.cols != len(slot[].kernel.parameters):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Gp kernel parameter block does not match the kernel table")
        slot[].kernel.parameters = _copy_f32(call[].x, "the kernel parameters")
    elif block == _B_KSCALES:
        if call[].x.rows * call[].x.cols != len(slot[].kernel.scales):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Gp kernel length-scale block does not match the kernel table")
        slot[].kernel.scales = _copy_f32(call[].x, "the kernel length scales")
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Gp member imports no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if slot[].rows < 1 or slot[].x_fit == 0 or len(slot[].factor) != slot[].rows * slot[].rows or len(slot[].dual) != slot[].rows * slot[].outputs:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted Gp state needs its scalars, X_train_, L_ and alpha_ blocks")
    if slot[].outputs > 1 and len(slot[].scales) != 2 * slot[].outputs:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted Gp state of several targets needs their means and deviations")
    if slot[].optimized and (len(slot[].theta) != len(slot[].values) or len(slot[].runs) != 4 * slot[].run_count):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an optimized Gp state needs its theta, free values and optimizer runs blocks, of "
            + "the scalars block's counts")
    slot[].fitted = True


def _gpc_tables(slot: _Slot):
    """The provider's address tables over the classifier's fitted words, built
    once per fit or import (the words do not move until the next one)."""
    var m = slot[].members
    var n = slot[].rows
    slot[].t_targets = List[Int](length=m, fill=0)
    slot[].t_factors = List[Int](length=m, fill=0)
    slot[].t_pis = List[Int](length=m, fill=0)
    slot[].t_wsrs = List[Int](length=m, fill=0)
    slot[].t_scalars = List[Int](length=m, fill=0)
    for i in range(m):  # driver-loop: over the binary Laplace fits (their addresses)
        slot[].t_targets[i] = Int(slot[].y01.unsafe_ptr().unsafe_offset(i * n))
        slot[].t_factors[i] = Int(slot[].factor.unsafe_ptr().unsafe_offset(i * n * n))
        slot[].t_pis[i] = Int(slot[].pis.unsafe_ptr().unsafe_offset(i * n))
        slot[].t_wsrs[i] = Int(slot[].wsrs.unsafe_ptr().unsafe_offset(i * n))
        slot[].t_scalars[i] = Int(slot[].member_scalars.unsafe_ptr().unsafe_offset(3 * i))


def _one_vs_one(slot: _Slot, k: Int) -> Bool:
    """A classifier of `k` classes whose binary fits are its class pairs: multi_class='one_vs_one' (NEW word 7) past two
    classes. Two classes are the one binary fit in either form, as in scikit-learn. A few compares, once per call."""
    return k > 2 and _gpc(slot) and slot[].params[7] != 0.0


def _gpc_members(slot: _Slot, k: Int) -> Int:
    """The binary fits of `k` classes."""
    if k == 2:
        return 1
    return k * (k - 1) // 2 if _one_vs_one(slot, k) else k


def _gpc_layout(slot: _Slot, n: Int, d: Int, k: Int):
    """Columns and storage of a classifier with `k` classes on `n` x `d`:
    one binary fit (class 1 against 0) for two classes, else one per class
    (`_gpc_fit`'s one-vs-rest columns), or one per class pair (`_gpc_members`)."""
    var m = _gpc_members(slot, k)
    slot[].columns = List[Int](length=m, fill=0)
    if k == 2:
        slot[].columns[0] = 1
    else:
        for c in range(m):  # driver-loop: over the one-vs-rest classes, or the class pairs' numbers
            slot[].columns[c] = c
    slot[].rows = n
    slot[].cols = d
    slot[].classes = k
    slot[].members = m


def _gpc_optimize(slot: _Slot, call: _Call, driver: GPDriver, max_iter: Int) raises:
    """optimizer='fmin_l_bfgs_b' (lane w737): the provider's optimizer (gpc_optim.mojo) at every binary problem of the
    layout, and its answers in the kernels the fits then use: the one `kernel` for two classes, else a kernel a class
    (`class_kernels`; scikit-learn's one-vs-rest estimators each optimize a clone). A class range of a fit over several
    devices has its own classes' kernels, one class included. Once per fit."""
    var free = Int(slot[].params[10])
    var m = slot[].members
    var values = List[Float64](length=m * free, fill=0.0)
    _ = driver.gpc_optimize(GPCOptimizeRequest(call[].x.data, call[].y.data, Int(slot[].columns.unsafe_ptr()),
        Int(slot[].flags.unsafe_ptr()), Int(slot[].bounds.unsafe_ptr()), Int(values.unsafe_ptr()), call[].x.rows,
        call[].x.cols, slot[].base.view(), max_iter, m, Int(slot[].params[4]), Int(slot[].params[5]),
        Int(slot[].params[6])))
    for c in range(m):  # driver-loop: over the binary problems (model structure)
        var at = List[Float64](capacity=free)
        for j in range(free):  # small-loop(one problem's hyperparameters)
            at.append(values[c * free + j])
        var kernel = _with_values(slot, at)
        if slot[].classes == 2:
            slot[].kernel = kernel^
        else:
            slot[].class_kernels.append(kernel^)
    _ = len(values)  # written by the provider through its address


def _gpc_open(slot: _Slot, call: _Call) raises:
    """A classifier fit's admission and layout: X and the class codes tested, the old state dropped, the binary fits
    of the layout, or of the class range the call names."""
    _whole(call)
    if call[].fit_output != 0:
        member_unsupported(_GPC, call[].fit_output)
    if call[].weights.rows > 0:
        raise Error("TypeError: GaussianProcessClassifier.fit takes no sample_weight")
    _dense(call[].x, MEMBER_F32, "X")
    _dense(call[].y, MEMBER_I32, "y (the class codes)")
    var n = call[].x.rows
    var d = call[].x.cols
    if n < 1:
        raise Error("ValueError: " + String(_GPC) + ": X has no rows")
    if call[].y.rows != n or call[].y.cols != 1:
        raise Error(String(_GPC) + ": y has " + String(call[].y.rows * call[].y.cols) + " entries, X has "
                    + String(n) + " rows")
    var k = call[].classes
    if k < 2:
        raise Error(String(_GPC) + " requires 2 or more distinct classes; got " + String(k) + " class")
    # MEMBER_X_TESTED: the public door's admission tested X already.
    if call[].x.data >= 0 and (call[].flags & MEMBER_X_TESTED) == 0:  # a fold X word (`_fold_op`) is tested on the device
        _finite_of(call[].x, "X", _GPC)
    _drop_device(slot)
    slot[].clear()
    _gpc_layout(slot, n, d, k)
    if (call[].flags & GP_FIT_CLASS_RANGE) != 0:
        # THE ONE-CLASS FIT FORM: only the binary fits [c0, c1) of the layout's columns (one compare for every other fit)
        var word = Int(call[].value)
        var c0 = word // GP_CLASS_RANGE_SPAN
        var c1 = word % GP_CLASS_RANGE_SPAN
        if c0 < 0 or c1 <= c0 or c1 > slot[].members:
            raise Error("mojolearn: internal error (please report it): a Gp classifier's one-class fit names fits [" + String(c0) + ", " + String(c1)
                + ") of " + String(slot[].members))
        var columns = List[Int](capacity=c1 - c0)
        for c in range(c0, c1):  # small-loop(the range's class columns)
            columns.append(slot[].columns[c])
        slot[].columns = columns^
        slot[].members = c1 - c0


def _gpc_fit(slot: _Slot, call: _Call) raises:
    """`_gpc_fit`: every binary Laplace fit of the classifier, through the
    provider's one-vs-rest entry when it has one (GP_CAP_OVR: one upload of
    X, one kernel matrix), else one provider fit per column. With an
    optimizer, `_gpc_optimize` chooses the kernels first."""
    _gpc_open(slot, call)
    var n = slot[].rows
    var d = slot[].cols
    var m = slot[].members
    slot[].y01 = List[Float32](length=m * n, fill=Float32(0))
    slot[].pis = List[Float32](length=m * n, fill=Float32(0))
    slot[].wsrs = List[Float32](length=m * n, fill=Float32(0))
    slot[].factor = List[Float32](length=m * n * n, fill=Float32(0))
    slot[].member_scalars = List[Float64](length=3 * m, fill=0.0)
    slot[].kernel = slot[].base.copy()
    _gpc_tables(slot)
    var route = call[].route
    var driver = GPDriver(route.entry.call)
    var max_iter = Int(slot[].params[1])
    if slot[].params[2] != 0.0:
        max_iter = -max_iter  # warm_start (lane w706): the fit entries' iteration word (gpc_common.mojo)
    if slot[].params[3] != 0.0:
        _gpc_optimize(slot, call, driver, max_iter)
    var own = len(slot[].class_kernels) > 0  # each binary fit at its own optimized kernel: one kernel matrix a fit
    if (route.flags & GP_CAP_OVR) == GP_CAP_OVR and not own:
        _ = driver.gpc_fit_all(GPCFitAllRequest(call[].x.data, call[].y.data, Int(slot[].columns.unsafe_ptr()),
            Int(slot[].t_targets.unsafe_ptr()), Int(slot[].t_factors.unsafe_ptr()), Int(slot[].t_pis.unsafe_ptr()),
            Int(slot[].t_wsrs.unsafe_ptr()), Int(slot[].t_scalars.unsafe_ptr()), n, d, slot[].kernel.view(),
            max_iter, m))
    else:
        var scalars = List[Float64](length=3, fill=0.0)
        for i in range(m):  # driver-loop: one provider fit per binary column (no OVR entry, or a kernel for each)
            var iterations = driver.gpc_fit(GPCFitRequest(call[].x.data, call[].y.data, slot[].t_factors[i],
                slot[].t_pis[i], slot[].t_wsrs[i], Int(scalars.unsafe_ptr()), n, d,
                slot[].class_kernels[i].view() if own else slot[].kernel.view(), max_iter,
                True, slot[].columns[i], slot[].t_targets[i]))
            slot[].member_scalars[3 * i] = scalars[0]
            slot[].member_scalars[3 * i + 1] = Float64(iterations)
            slot[].member_scalars[3 * i + 2] = scalars[2]
        _ = scalars^
    slot[].x_fit = call[].x.data
    slot[].fitted = True


# THE PAIRS (lane w849): multi_class='one_vs_one' past two classes, scikit-learn 1.9.1's OneVsOneClassifier over its
# binary classifier: one binary Laplace fit per class pair (i, j), i < j, on that pair's rows alone, class j against i.
# Each is a whole binary classifier state of this store (`slot.pairs`), so its fit, optimizer, resident lease, queries
# and likelihoods are the two-class ones; this state keeps the caller's X, the fits' (lml, n_iter, nb) and the pairs'
# row numbers. Blocks of such a state: y_train_ m x rows with -1 where a row is not of the pair, L_, pi_, W_sr_ and the
# modes one column of the pairs' own words end to end.


def _pair_new(slot: _Slot) raises -> Int:
    """A class pair's unfitted binary state: this state's NEW words (two classes read no multi_class) and kernel."""
    var words = slot[].params.copy()
    words[7] = 0.0
    var handle = _mint(words^, slot[].base.copy(), slot[].flags.copy(), slot[].bounds.copy(), slot[].targets.copy())
    slot[].pairs.append(handle)
    return handle


def _pair(slot: _Slot, u: Int) raises -> _Slot:
    return _Slot(unsafe_from_address=_STORE.lookup(slot[].pairs[u]))


def _pairs_fit(slot: _Slot, call: _Call) raises:
    """FIT over the class pairs. On a GPU route X is uploaded once and each pair's rows are taken from it on the device
    into the fold slot the pair keeps as its X_train_; elsewhere each pair owns its rows' host words."""
    _gpc_open(slot, call)
    slot[].x_fit = call[].x.data
    slot[].kernel = slot[].base.copy()
    var n = slot[].rows
    var k = slot[].classes
    var m = slot[].members
    var firsts = List[Int32](capacity=k * (k - 1) // 2)
    var seconds = List[Int32](capacity=k * (k - 1) // 2)
    for i in range(k):  # small-loop(the class pairs)
        for j in range(i + 1, k):
            firsts.append(Int32(i))
            seconds.append(Int32(j))
    var rows = List[List[Int64]](length=m, fill=List[Int64]())
    var codes = List[List[Int32]](length=m, fill=List[Int32]())
    var rows_at = MutPointer[List[Int64], MutUntrackedOrigin](unsafe_from_address=Int(rows.unsafe_ptr()))
    var codes_at = MutPointer[List[Int32], MutUntrackedOrigin](unsafe_from_address=Int(codes.unsafe_ptr()))
    var labels = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=call[].y.data)
    var columns = slot[].columns.copy()

    def split(u: Int) {imm rows_at, imm codes_at, imm labels, imm n, imm firsts, imm seconds, imm columns}:
        var first = firsts[columns[u]]
        var second = seconds[columns[u]]
        var taken = List[Int64]()
        var binary = List[Int32]()
        for t in range(n):  # the pair's rows, ascending (`_fit_ovo_binary`'s cond)
            var label = labels[unsafe_offset=t]
            if label == first or label == second:
                taken.append(Int64(t))
                binary.append(Int32(1 if label == second else 0))
        swap(rows_at[unsafe_offset=u], taken)
        swap(codes_at[unsafe_offset=u], binary)

    # codes in a slot, beside X in one: each pair's rows are found and taken there (`_pair_fit_there`)
    var there = call[].y.data < 0
    if there and call[].x.data >= 0:
        raise Error("TypeError: a " + String(_GPC) + " member reads class codes in a device slot beside an X in one")
    if not there:
        host_parallelize(split, m, 4 * m * n)  # a pair: the n labels tested, its own rows' kept
    var whole = MemberHandoff()
    var lent = call[].x.data < 0
    if lent:
        # rows in a slot: the state's own copy of them (`_fit_handed`), whose pairs are taken from it on the device
        whole = member_handoff_adopt(call[].route, member_word_view(call[].x.data, n, slot[].cols))
    elif not _estimator_chi2(slot) and _route_queries(call, _KIND_GPC):  # (a chi2 kernel's host rows stay host words)
        whole = member_handoff_input(call[].route, call[].x.data, n, slot[].cols)
    var failure = String("")
    try:
        for u in range(m):  # driver-loop: over the class pairs (model structure)
            if there:
                _pair_fit_there(slot, call, whole, Int(firsts[columns[u]]), Int(seconds[columns[u]]))
            else:
                _pair_fit(slot, call, whole, rows[u], codes[u])
                slot[].pair_rows.extend(Span(rows[u]))
        if there:
            # the state's own copy of the codes, from which `_pair_rows_found` makes the pairs' row numbers if they are asked
            var kept = member_handoff_copy(call[].route, call[].y)
            slot[].y_slot = kept.slot
            slot[].y_store = kept.store
    except error:
        failure = String(error)
    if lent:
        whole.slot = -1  # (not this fit's to free)
    try:
        member_handoff_free(whole)
    except error:
        if failure.byte_length() == 0:
            failure = String(error)
    if failure.byte_length() > 0:
        raise Error(failure)
    _pairs_scalars(slot)
    slot[].fitted = True


def _pair_fit(slot: _Slot, call: _Call, whole: MemberHandoff, rows: List[Int64], codes: List[Int32]) raises:
    """The next class pair's binary fit on its `rows` of X."""
    var n = len(rows)
    var d = slot[].cols
    var inner = MemberCall(call[].route, _pair_new(slot))
    var pair = _Slot(unsafe_from_address=_STORE.lookup(inner.state))
    inner.classes = 2
    inner.flags = (call[].flags & ~GP_FIT_CLASS_RANGE) | MEMBER_X_TESTED  # `_gpc_open` tested the whole X
    inner.y = MemberMatrix(Int(codes.unsafe_ptr()), n, 1, MEMBER_I32)
    var taken = List[Float32]()
    var held = -1
    if whole.slot >= 0:
        held = arena_store_take_rows(whole.store, whole.slot, d, Int(rows.unsafe_ptr()), n)
        inner.x = MemberMatrix(fold_x_word(held), n, d)
    else:
        taken = List[Float32](unsafe_uninit_length=n * d)
        member_fold_take_f32(call[].x.data, Int(rows.unsafe_ptr()), n, d, Int(taken.unsafe_ptr()))
        inner.x = MemberMatrix(Int(taken.unsafe_ptr()), n, d)
    try:
        _gpc_fit(pair, _Call(unsafe_from_address=Int(MutPointer(to=inner))))
    except error:
        if held >= 0:
            _free_x_slot(whole.store, held)
        raise error^
    _ = inner.state  # the call was read through its address
    if held >= 0:
        pair[].x_slot = held
        pair[].x_store = whole.store
    else:
        swap(pair[].x_owned, taken)
        pair[].x_fit = Int(pair[].x_owned.unsafe_ptr())
    pair[].binary_item = True


def _pair_fit_there(slot: _Slot, call: _Call, whole: MemberHandoff, first: Int, second: Int) raises:
    """`_pair_fit` of the class pair (first, second) by the class codes in the slot `call.y` names: the pair's rows of
    `whole` and their 0 / 1 codes, in their order, are taken on the device into slots; the rows' slot is the pair's
    X_train_. One count a take comes home."""
    var k = slot[].classes
    # (the maps' first place is the code -1's, which no fit's codes hold)
    var outside = List[Int32](length=k + 1, fill=Int32(1))
    outside[1 + first] = Int32(0)
    outside[1 + second] = Int32(0)
    var upper = List[Int32](length=k + 1, fill=Int32(0))
    upper[1 + second] = Int32(1)
    var marked = MemberLeft(member_handoff_mapped(call[].route, call[].y, outside))
    var binary = MemberLeft(member_handoff_mapped(call[].route, call[].y, upper))
    if not marked.slot.given() or not binary.slot.given():
        raise Error("mojolearn: internal error (please report it): class codes in a slot lie outside the fit's classes")
    var own = MemberLeft(member_handoff_class_rows(whole, marked.slot, 0))
    var codes = MemberLeft(member_handoff_class_rows(binary.slot, marked.slot, 0))
    if not own.slot.given() or not codes.slot.given():
        raise Error("mojolearn: internal error (please report it): a class pair of a fit has no row")
    var n = own.slot.rows
    var inner = MemberCall(call[].route, _pair_new(slot))
    var pair = _Slot(unsafe_from_address=_STORE.lookup(inner.state))
    inner.classes = 2
    inner.flags = (call[].flags & ~GP_FIT_CLASS_RANGE) | MEMBER_X_TESTED
    inner.x = MemberMatrix(member_x_word(own.slot.view()), n, slot[].cols)
    inner.y = MemberMatrix(member_x_word(codes.slot.view()), n, 1, MEMBER_I32)
    _gpc_fit(pair, _Call(unsafe_from_address=Int(MutPointer(to=inner))))
    _ = inner.state  # the call was read through its address
    _ = codes.slot.given()  # and the codes' slot
    pair[].x_slot = own.slot.slot
    pair[].x_store = own.slot.store
    own.slot.slot = -1  # (the pair's from here: this value's end frees nothing)
    pair[].binary_item = True


def _pair_rows_found(slot: _Slot) raises:
    """`pair_rows` of a fit whose class codes lay in a slot, at the first ask of y_train_ or of a save: the state's own copy
    of the codes is read once and each pair's rows are listed in their order, as `_pairs_fit` lists a host fit's."""
    if slot[].y_slot < 0 or len(slot[].pair_rows) > 0:
        return
    var n = slot[].rows
    var codes = List[Int32](unsafe_uninit_length=n)
    arena_store_read(slot[].y_store, slot[].y_slot, Int(codes.unsafe_ptr()), n)
    var k = slot[].classes
    var firsts = List[Int32](capacity=k * (k - 1) // 2)
    var seconds = List[Int32](capacity=k * (k - 1) // 2)
    for i in range(k):  # small-loop(the class pairs)
        for j in range(i + 1, k):
            firsts.append(Int32(i))
            seconds.append(Int32(j))
    var found = List[Int64]()
    for u in range(len(slot[].columns)):  # driver-loop: over the class pairs (model structure)
        for t in range(n):  # small-loop(a save's rows, once per fit)
            if codes[t] == firsts[slot[].columns[u]] or codes[t] == seconds[slot[].columns[u]]:
                found.append(Int64(t))
    slot[].pair_rows = found^


def _pairs_scalars(slot: _Slot) raises:
    """The pairs' (lml, n_iter, nb) as this state's own, in pair order."""
    var words = List[Float64](capacity=3 * len(slot[].pairs))
    for u in range(len(slot[].pairs)):  # small-loop(three words per binary fit)
        words.extend(Span(_pair(slot, u)[].member_scalars))
    slot[].member_scalars = words^


def _pairs_query(slot: _Slot, call: _Call) raises:
    """`predict` of a one-vs-one state: every pair's probabilities, then the vote (gpc_proba64.mojo
    `gpc_ovo_code_row`) where the pairs ran."""
    var q = call[].x.rows
    var codes64 = call[].dst.dtype == MEMBER_I64
    _dense(call[].dst, MEMBER_I64 if codes64 else MEMBER_I32, "the output buffer")
    if call[].dst.rows != q or call[].dst.cols != 1:
        raise Error("ValueError: the output buffer holds one class code per row of X")
    if q == 0:
        return
    var m = slot[].members
    if len(slot[].pairs) != m or m != _gpc_members(slot, slot[].classes):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: this Gp classifier state holds only some of its one-vs-one fits")
    # codes asked into a slot: each pair's float64 probabilities stay in one of its own, joined there for the vote
    var there = call[].dst.data < 0
    var slots = List[MemberLeft]()
    var parts = MemberBlockParts()
    var held = List[Float64](unsafe_uninit_length=1 if there else 2 * m * q)
    for u in range(m):  # driver-loop: over the class pairs (model structure)
        var inner = MemberCall(call[].route, slot[].pairs[u])
        inner.x = call[].x
        inner.row_index = call[].row_index
        inner.column_index = call[].column_index
        inner.flags = call[].flags if u == 0 else call[].flags | MEMBER_X_TESTED
        if there:
            slots.append(MemberLeft(member_handoff_new(call[].route, q, 2, MEMBER_F64)))
            inner.dst = MemberMatrix(member_x_word(slots[u].slot.view()), q, 2, MEMBER_F32)
            parts.slot(slots[u].slot.slot, 4 * q)
        else:
            inner.dst = MemberMatrix(Int(held.unsafe_ptr()) + 16 * u * q, q, 2, MEMBER_F64)
        _gpc_query(_pair(slot, u), _Call(unsafe_from_address=Int(MutPointer(to=inner))), True)
        _ = inner.state  # the call was read through its address
    var narrow = List[Int32]()
    var codes_address = call[].dst.data
    if codes64:
        narrow = List[Int32](length=q, fill=Int32(0))
        codes_address = Int(narrow.unsafe_ptr())
    var pairs_at = Int(held.unsafe_ptr())
    if there:
        var joined = member_handoff_block(call[].route, parts)
        pairs_at = fold_x_wide_word(joined.slot)
        slots.append(MemberLeft(joined^))
    _ = GPDriver(call[].route.entry.call).gpc_combine(GPCCombineRequest(pairs_at, 0, codes_address, q, m))
    _ = len(slots)  # the pairs' answers are read up to here
    if codes64:
        _ = cast_elements(codes_address, HP_I32, call[].dst.data, HP_I64, q)
    _ = held^
    _ = narrow^


def _pairs_kernels(slot: _Slot) raises:
    """The pairs' kernels as `class_kernels`, for the export of kernel_ and the save."""
    slot[].class_kernels = List[GPKernelStorage]()
    for u in range(len(slot[].pairs)):  # driver-loop: over the class pairs (model structure)
        slot[].class_kernels.append(_pair(slot, u)[].kernel.copy())


def _pairs_export(slot: _Slot, call: _Call, block: Int) raises -> Bool:
    """A one-vs-one state's own form of `block` (THE PAIRS), joined into this state's lists; False: the block has the
    one-vs-rest form."""
    var m = len(slot[].pairs)
    if block == _B_CLASS_KERNELS or block == _B_KERNEL_SPEC:
        _pairs_kernels(slot)
        return False
    if block >= _B_ESTIMATORS and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        var u = (block - _B_ESTIMATORS) // _ESTIMATOR_STEP
        if u >= m:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Gp classifier of " + String(m) + " binary fits has no estimators_ block "
                        + String(block - _B_ESTIMATORS))
        _gpc_estimator_export(_pair(slot, u), call, (block - _B_ESTIMATORS) % _ESTIMATOR_STEP)
        return True
    if block == _B_Y:
        _pair_rows_found(slot)
        var n = slot[].rows
        slot[].y01 = List[Float32](length=m * n, fill=Float32(-1))
        var at = 0
        for u in range(m):  # driver-loop: over the class pairs (model structure)
            var pair = _pair(slot, u)
            for t in range(pair[].rows):  # small-loop(a save's targets, once per export)
                slot[].y01[u * n + Int(slot[].pair_rows[at + t])] = pair[].y01[t]
            at += pair[].rows
        call[].dst = MemberMatrix(Int(slot[].y01.unsafe_ptr()), m, n)
        return True
    if block != _B_L and block != _B_PI and block != _B_WSR and block != _B_MODES:
        return False
    var words = List[Float32]()
    for u in range(m):  # driver-loop: over the class pairs (model structure)
        var pair = _pair(slot, u)
        if block == _B_L:
            words.extend(Span(pair[].factor))
        elif block == _B_PI:
            words.extend(Span(pair[].pis))
        elif block == _B_WSR:
            words.extend(Span(pair[].wsrs))
        else:
            words.extend(Span(pair[].modes))
    var count = len(words)
    if block == _B_L:
        swap(slot[].factor, words)
        call[].dst = MemberMatrix(Int(slot[].factor.unsafe_ptr()), count, 1)
    elif block == _B_PI:
        swap(slot[].pis, words)
        call[].dst = MemberMatrix(Int(slot[].pis.unsafe_ptr()), count, 1)
    elif block == _B_WSR:
        swap(slot[].wsrs, words)
        call[].dst = MemberMatrix(Int(slot[].wsrs.unsafe_ptr()), count, 1)
    else:
        swap(slot[].modes, words)
        call[].dst = MemberMatrix(Int(slot[].modes.unsafe_ptr()), count, 1)
    return True


def _part(words: List[Float32], at: Int, count: Int) -> List[Float32]:
    var part = List[Float32](capacity=count)
    part.extend(Span(words)[at:at + count])
    return part^


def _pairs_restore(slot: _Slot) raises:
    """IMPORT's last step of a one-vs-one state: the binary states made again from the joined blocks, whose counts must
    agree with the rows y_train_ gives each pair."""
    var n = slot[].rows
    var d = slot[].cols
    var m = slot[].members
    var wrong = String("ValueError: mojolearn core C API: mojolearn_member_*: a fitted Gp classifier state of multi_class='one_vs_one' needs its scalars, "
                       + "X_train_, y_train_, L_, pi_ and W_sr_ blocks, each as long as its pairs' rows")
    if n < 1 or slot[].x_fit <= 0 or len(slot[].y01) != m * n:
        raise Error(wrong)
    var at = 0
    var cells = 0
    for u in range(m):  # driver-loop: over the class pairs (model structure)
        var rows = List[Int64]()
        var targets = List[Float32]()
        for t in range(n):  # small-loop(a load's targets, once per import)
            if slot[].y01[u * n + t] >= 0:
                rows.append(Int64(t))
                targets.append(slot[].y01[u * n + t])
        var p = len(rows)
        if (p < 1 or at + p > len(slot[].pis) or at + p > len(slot[].wsrs) or cells + p * p > len(slot[].factor)
                or (len(slot[].modes) > 0 and at + p > len(slot[].modes))):
            raise Error(wrong)
        var pair = _Slot(unsafe_from_address=_STORE.lookup(_pair_new(slot)))
        _gpc_layout(pair, p, d, 2)
        pair[].x_owned = List[Float32](unsafe_uninit_length=p * d)
        pair[].x_fit = Int(pair[].x_owned.unsafe_ptr())
        member_fold_take_f32(slot[].x_fit, Int(rows.unsafe_ptr()), p, d, pair[].x_fit)
        pair[].y01 = targets^
        pair[].factor = _part(slot[].factor, cells, p * p)
        pair[].pis = _part(slot[].pis, at, p)
        pair[].wsrs = _part(slot[].wsrs, at, p)
        if len(slot[].modes) > 0:
            pair[].modes = _part(slot[].modes, at, p)
        pair[].kernel = slot[].class_kernels[u].copy() if len(slot[].class_kernels) > 0 else slot[].kernel.copy()
        for j in range(3):  # small-loop(the fit's three words)
            pair[].member_scalars.append(slot[].member_scalars[3 * u + j])
        _gpc_tables(pair)
        pair[].binary_item = True
        pair[].fitted = True
        slot[].pair_rows.extend(Span(rows))
        at += p
        cells += p * p
    slot[].y01 = List[Float32]()
    slot[].factor = List[Float32]()
    slot[].pis = List[Float32]()
    slot[].wsrs = List[Float32]()
    slot[].modes = List[Float32]()


def _gpc_query(slot: _Slot, call: _Call, proba: Bool) raises:
    """`predict` (int32 codes, rows x 1) or `predict_proba` (float64, rows x
    classes): `_gpc_predict_all` through the one-vs-rest entry, else
    `_gpc_latent` per fit and `_gpc_ovr_combine` past two classes."""
    if not slot[].fitted:
        # predict / predict_proba / score: the public method's words (audit-p3-m-gp; the door's `_gpc_fitted`,
        # bindings/gpc_member_public_door.mojo:444-447, checked by every door caller first). Audit deleted-doors-audit:
        # the deleted lifecycle door's NotFittedError ran before it (old bindings/gp_public_lifecycle_pyapi_door.mojo
        # :288-291, scikit-learn's check_is_fitted words with the method name); refusal path only
        raise Error("NotFittedError: This GaussianProcessClassifier instance is not fitted yet. Call 'fit' with "
                    + "appropriate arguments before using " + (String("predict_proba") if proba else String("predict")) + ".")
    var route = call[].route
    var caps = route.flags
    # fits with their own kernels (`class_kernels`) run one latent pass each: the one-vs-rest entry
    # builds one kernel matrix for all of them
    var together = (caps & GP_CAP_OVR) == GP_CAP_OVR and len(slot[].class_kernels) == 0
    var q = call[].x.rows
    var source = call[].x.data
    _whole(call)
    _dense(call[].x, MEMBER_F32, "X")
    var d = slot[].cols
    if call[].x.cols != d:
        raise Error(String(_GPC) + ": X has " + String(call[].x.cols) + " features, fit saw " + String(d))
    var k = slot[].classes
    var m = slot[].members
    var n = slot[].rows
    # predict into an int64 `dst` (lane typed-core-L2, wave 4f: the public
    # door's codes, which the entries write as they are): no narrowing.
    var codes64 = not proba and call[].dst.dtype == MEMBER_I64
    if proba:
        # (a hand-off slot, a negative address, holds float32 words; lane w1041, `_dst_open`: the one-vs-rest entry alone)
        # (or float64 ones where the caller made it of them: lane w1184)
        _dense(call[].dst, MEMBER_F64 if call[].dst.data >= 0 else call[].dst.dtype, "the output buffer")
        if call[].dst.rows != q or call[].dst.cols != k:
            raise Error("ValueError: the output buffer holds one probability per class for each row of X")
    else:
        _dense(call[].dst, MEMBER_I64 if codes64 else MEMBER_I32, "the output buffer")
        if call[].dst.rows != q or call[].dst.cols != 1:
            raise Error("ValueError: the output buffer holds one class code per row of X")
    if q == 0:
        return
    var driver = GPDriver(route.entry.call)
    # predict: the entries write int64 codes, narrowed into an int32 `dst` below.
    var wide = List[Int64]()
    if together:
        var lease = -1
        if (caps & GP_CAP_RESIDENT) == GP_CAP_RESIDENT:
            # X_train_ and the fits' words cross to the device once per
            # fitted state (the estimator's `gp_resident_lease`).
            lease = _lease_once(slot, route.entry)
        var destination = call[].dst.data
        if not proba and not codes64 and destination >= 0:  # (a slot takes int32 codes from the entry: lane w1132b)
            wide = List[Int64](length=q, fill=0)
            destination = Int(wide.unsafe_ptr())
        var answer = driver.gpc_query_all(GPCQueryAllRequest(slot[].x_fit, source, destination,
            Int(slot[].t_targets.unsafe_ptr()), Int(slot[].t_pis.unsafe_ptr()), Int(slot[].t_wsrs.unsafe_ptr()),
            Int(slot[].t_factors.unsafe_ptr()), n, d, q, slot[].kernel.view(), 2 if proba else 1, m, lease))
        admitted_finite_refuse(answer.finite, _GPC)
    else:
        # These entries return no status word: the query is tested here
        # (the estimator's `gp_query_scan`); a fold X word (`_fold_op`) is
        # tested on the device by the list entries (lane vdf-tail-a).
        if call[].x.data >= 0 and (call[].flags & MEMBER_X_TESTED) == 0:
            _finite_of(call[].x, "X", _GPC)
        if m == 1:
            var scratch = GPCQueryScratch(q, 0)
            var destination = call[].dst.data
            if not proba and not codes64:
                wide = List[Int64](length=q, fill=0)
                destination = Int(wide.unsafe_ptr())
            _ = driver.gpc_query(GPCQueryRequest(slot[].x_fit, slot[].t_targets[0], slot[].t_pis[0],
                slot[].t_wsrs[0], slot[].t_factors[0], call[].x.data, Int(scratch.mean.unsafe_ptr()),
                Int(scratch.variance.unsafe_ptr()), Int(scratch.probability.unsafe_ptr()), n, d, q,
                slot[].kernel.view(), proba, 2 if proba else 1, destination))
            _ = scratch^
        else:
            var columns = List[List[Float64]]()
            for i in range(m):  # driver-loop: one latent pass per binary fit (the estimator's route without the OVR entry)
                var scratch = GPCQueryScratch(q, 0)
                _ = driver.gpc_query(GPCQueryRequest(slot[].x_fit, slot[].t_targets[i], slot[].t_pis[i],
                    slot[].t_wsrs[i], slot[].t_factors[i], call[].x.data, Int(scratch.mean.unsafe_ptr()),
                    Int(scratch.variance.unsafe_ptr()), Int(scratch.probability.unsafe_ptr()), n, d, q,
                    slot[].class_kernels[i].view() if len(slot[].class_kernels) > 0 else slot[].kernel.view(), True, 0, 0))
                var probability = List[Float64]()
                swap(probability, scratch.probability)
                columns.append(probability^)
            call[].came_home()  # the fits' columns, which the combine uploads
            var addresses = List[Int](length=m, fill=0)
            for i in range(m):  # driver-loop: one address per class column
                addresses[i] = Int(columns[i].unsafe_ptr())
            var private_proba = List[Float64]()
            var private_codes = List[Int32]()
            var probability_address = call[].dst.data
            var codes_address = call[].dst.data
            if proba or codes64:
                private_codes = List[Int32](length=q, fill=Int32(0))
                codes_address = Int(private_codes.unsafe_ptr())
            if not proba:
                private_proba = List[Float64](length=q * k, fill=0.0)
                probability_address = Int(private_proba.unsafe_ptr())
            _ = driver.gpc_combine(GPCCombineRequest(Int(addresses.unsafe_ptr()), probability_address,
                codes_address, q, k))
            if codes64:
                # `codes32.astype("<i8")`: the door's exact widening.
                _ = cast_elements(codes_address, HP_I32, call[].dst.data, HP_I64, q)
            _ = columns^
            _ = addresses^
            _ = private_proba^
            _ = private_codes^
    if not proba and len(wide) == q:
        # The exact narrowing of the entries' codes (each below `classes`).
        _ = cast_elements(Int(wide.unsafe_ptr()), HP_I64, call[].dst.data, HP_I32, q)
    _ = wide^


# THE CLASSIFIER'S FAMILY QUERY (MEMBER_FAMILY_QUERY on MEMBER_OP_PREDICT,
# `call.block`; lane typed-core-L2, wave 4f):
#   4 LATENT (latent_mean_and_variance, two classes only): x float32 (rows x
#     features) -> dst float32 (rows x 1, the latent mean), y float32 (rows x
#     1, the latent variance), by the binary fit's latent pass (`gpc_query`
#     with the probability, as the door's `_gpc_latent` pack 3). It returns
#     no status word: X is tested here unless MEMBER_X_TESTED.
comptime GP_QUERY_LATENT = 4


def _gpc_family_query(slot: _Slot, call: _Call) raises:
    """The classifier's family queries: 4 LATENT (`_gpc_latent_query`) and 3 LML (log_marginal_likelihood, the C
    path's RESULT: `_gpc_lml_call`; lane M-GP). Unfitted: the public method's words (the Python door's
    `_gpc_fitted`, bindings/gpc_member_public_door.mojo:447, and its log_marginal_likelihood arm, :663)."""
    if not slot[].fitted:
        if call[].block == GP_QUERY_LML:
            raise Error(String(_GPC_PUBLIC) + ": call fit() first")
        if call[].block == GP_QUERY_LATENT:
            raise Error(String(_GPC_PUBLIC) + ": call fit() or load() first")
        raise Error("NotFittedError: This GaussianProcessClassifier instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    if call[].block == GP_QUERY_LML:
        _gpc_lml_call(slot, call)
        return
    _gpc_latent_query(slot, call)


def _gpc_modes(slot: _Slot, driver: GPDriver, training: Int) raises:
    """The modes scikit-learn keeps from the fit (`f_cached`), made at the first likelihood at a theta of a
    warm_start=True state: the fit's own two searches of every problem again, at the fit's kernel (the first from zero,
    the second from the first), in one provider call, or one a problem where the optimizer gave each its own kernel.
    Only such a state pays it, once; the fit's entries do not hand their modes out."""
    var words = slot[].members * slot[].rows
    if len(slot[].modes) == words:
        return
    var modes = List[Float32](length=words, fill=Float32(0))
    var gradient = List[Float64](length=1, fill=0.0)
    var likelihoods = List[Float64](length=slot[].members, fill=0.0)
    var own = len(slot[].class_kernels) > 0
    for c in range(slot[].members if own else 1):  # driver-loop: over the fits' own kernels (model structure)
        _ = driver.gpc_likelihood(GPCLikelihoodRequest(training, slot[].t_targets[c], Int(slot[].flags.unsafe_ptr()),
            Int(gradient.unsafe_ptr()), Int(likelihoods.unsafe_ptr().unsafe_offset(c)), Int(modes.unsafe_ptr().unsafe_offset(c * slot[].rows)),
            slot[].rows, slot[].cols, slot[].class_kernels[c].view() if own else slot[].kernel.view(),
            -Int(slot[].params[1]), 1 if own else slot[].members, False, False))
    _ = len(gradient)  # these two were written through their addresses
    _ = len(likelihoods)
    slot[].modes = modes^


def _gpc_lml_call(slot: _Slot, call: _Call) raises:
    """GaussianProcessClassifier.log_marginal_likelihood(theta=None, eval_gradient=False, clone_kernel=True), its value
    and gradient kept as the call's RESULT blocks _B_LML_CALL / _B_GRAD_CALL. The option words are the regressor's
    (`_LML_WORDS`). theta None: `log_marginal_likelihood_value_` (`_gpc_lml_value`). theta given (lane w708;
    scikit-learn 1.9.1 _gpc.py): two classes, the binary problem's Laplace likelihood at theta, and its gradient when
    eval_gradient is true; more, the mean over the one-vs-rest problems, each at the one theta (one provider call: one
    kernel matrix) or, given n_classes thetas, at its own (one call per class). warm_start=True: each search starts from
    the problem's last mode (`_gpc_modes`) and leaves its own there. clone_kernel=False: the kernels stay at theta for
    every later query, over the fit's L_, pi_ and W_sr_ (scikit-learn: `kernel = self.kernel_; kernel.theta = theta`),
    one kernel for every fit or, given n_classes thetas, one each (`class_kernels`)."""
    if (call[].flags & MEMBER_FIT_OPTIONS) == 0 or call[].param_count < _LML_WORDS or not call[].params:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Gp log_marginal_likelihood call takes " + String(_LML_WORDS)
                    + " option words (MEMBER_FIT_OPTIONS; the schema packs the keywords' defaults), then theta")
    var words = _F64P(unsafe_from_address=call[].params)
    var want_gradient = words[unsafe_offset=1] != 0.0 and words[unsafe_offset=0] != 0.0
    slot[].call_grad = List[Float64]()
    if words[unsafe_offset=2] == 0.0:
        if want_gradient:
            raise Error("ValueError: Gradient can only be evaluated for theta!=None")
        slot[].call_lml = List[Float64](length=1, fill=_gpc_lml_value(slot))
        return
    var count = Int(words[unsafe_offset=3])
    if count < 0 or call[].param_count < _LML_WORDS + count:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Gp log_marginal_likelihood call's theta words do not match its count")
    var m = slot[].members
    var free = Int(slot[].params[10])
    if m > 1 and want_gradient:
        raise Error("NotImplementedError: Gradient of log-marginal-likelihood not implemented for multi-class GPC.")
    var own = m > 1 and free > 0 and count == free * slot[].classes  # one theta per class
    if count != free and not own:
        if m > 1:
            raise Error("ValueError: Shape of theta must be either " + String(free) + " or "
                        + String(free * slot[].classes) + ". Obtained theta with shape " + String(count) + ".")
        raise Error(String(_GPC_PUBLIC) + ": theta has " + String(count) + " entries, kernel_ has " + String(free)
                    + " free hyperparameters")
    if own and len(slot[].pairs) > slot[].classes:
        # scikit-learn 1.9.1 gives the fit u theta[u n_dims : (u + 1) n_dims], nothing past the n_classes-th
        raise Error("ValueError: multi_class='one_vs_one' has " + String(m) + " class pairs, more than its "
                    + String(slot[].classes) + " classes: give one theta for all of them")
    if own and m != slot[].classes:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: this Gp classifier state holds only some of its one-vs-rest fits")
    var theta = call[].params + _LML_WORDS * size_of[Float64]()
    if len(slot[].pairs) == 0:
        _gpc_lml_at(slot, call, theta, count, own, want_gradient)
        return
    var pairs = GPCFitSummary(m)
    for u in range(m):  # driver-loop: over the class pairs, the two-class likelihood of each (lane w849)
        var pair = _pair(slot, u)
        _gpc_lml_at(pair, call, theta + (u * free * size_of[Float64]() if own else 0), free, False, False)
        pairs.set(u, pair[].call_lml[0])
    slot[].call_lml = List[Float64](length=1, fill=pairs.likelihood())


def _gpc_lml_at(slot: _Slot, call: _Call, theta: Int, count: Int, own: Bool, want_gradient: Bool) raises:
    """The likelihood at the `count` float64 words at `theta`, kept as `call_lml` (and `call_grad`): `own` one theta per
    class, else one for every fit of this state."""
    var words = _F64P(unsafe_from_address=call[].params)
    var m = slot[].members
    var free = Int(slot[].params[10])
    var route = call[].route
    var driver = GPDriver(route.entry.call)
    var values = List[Float64](length=max(count, 1), fill=0.0)
    _ = driver.theta(GPThetaRequest(theta, Int(values.unsafe_ptr()), count))
    var gradient = List[Float64](length=max(free, 1), fill=0.0)
    var summary = GPCFitSummary(m)
    var likelihoods = List[Float64](length=m, fill=0.0)
    var training = slot[].x_fit  # (the word of the state's own slot, below 0, after a fit given one)
    var calls = m if own else 1
    var per = m // calls
    var warm = slot[].params[2] != 0.0
    if warm:
        _gpc_modes(slot, driver, training)
    var modes = Int(slot[].modes.unsafe_ptr()) if warm else 0
    var moved = List[GPKernelStorage]()
    for c in range(calls):  # driver-loop: over the classes' own thetas (one pass for one theta)
        var at = List[Float64](capacity=free)
        for j in range(free):  # small-loop(one theta's hyperparameters)
            at.append(values[c * free + j])
        var kernel = _with_values(slot, at, True)
        _ = driver.gpc_likelihood(GPCLikelihoodRequest(training, slot[].t_targets[c], Int(slot[].flags.unsafe_ptr()),
            Int(gradient.unsafe_ptr()), Int(likelihoods.unsafe_ptr()) + 8 * c, modes + 4 * c * slot[].rows if warm else 0,
            slot[].rows, slot[].cols, kernel.view(), Int(slot[].params[1]), per, want_gradient, warm))
        moved.append(kernel^)
    if words[unsafe_offset=4] == 0.0:  # clone_kernel=False
        if own:
            swap(slot[].class_kernels, moved)
        else:
            swap(slot[].kernel, moved[0])
            slot[].class_kernels = List[GPKernelStorage]()
    _ = moved^
    _ = len(values)  # these two are read and written through their addresses above
    _ = len(gradient)
    if m == 1:
        slot[].call_lml = List[Float64](length=1, fill=likelihoods[0])
    else:
        for i in range(m):  # small-loop(one likelihood per one-vs-rest problem)
            summary.set(i, likelihoods[i])
        slot[].call_lml = List[Float64](length=1, fill=summary.likelihood())
    if want_gradient:
        gradient.resize(free, 0.0)
        slot[].call_grad = gradient^


def _gpc_latent_query(slot: _Slot, call: _Call) raises:
    if not slot[].fitted:
        raise Error("NotFittedError: This GaussianProcessClassifier instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    if call[].block != GP_QUERY_LATENT:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Gp classifier has no family query " + String(call[].block))
    if slot[].members != 1:
        raise Error("ValueError: Returning the mean and variance of the latent function f is only supported for binary "
                    + "classification, received " + String(slot[].classes) + " classes.")
    _whole(call)
    _dense(call[].x, MEMBER_F32, "X")
    var q = call[].x.rows
    var d = slot[].cols
    if call[].x.cols != d:
        raise Error(String(_GPC) + ": X has " + String(call[].x.cols) + " features, fit saw " + String(d))
    _dense(call[].dst, MEMBER_F32, "the latent mean output")
    # The variance is the method's SECOND output (gp.json latent_mean_and_variance "outputs"): optional on the C path
    # (a caller asking the mean alone gives none; the pass then writes it into this call's scratch). The Python door
    # always gives it (lane M-GP).
    var variance_scratch = List[Float32]()
    var variance_address = call[].y.data
    if call[].y.given():
        _dense(call[].y, MEMBER_F32, "the latent variance output")
    else:
        variance_scratch = List[Float32](length=max(q, 1), fill=Float32(0))
        variance_address = Int(variance_scratch.unsafe_ptr())
    if (call[].dst.rows != q or call[].dst.cols != 1
            or (call[].y.given() and (call[].y.rows != q or call[].y.cols != 1))):
        raise Error("ValueError: the latent outputs hold one value per row of X")
    if (call[].flags & MEMBER_X_TESTED) == 0:
        _finite_of(call[].x, "X", _GPC)
    var driver = GPDriver(call[].route.entry.call)
    var scratch = GPCQueryScratch(q, 3)
    _ = driver.gpc_query(GPCQueryRequest(slot[].x_fit, slot[].t_targets[0], slot[].t_pis[0], slot[].t_wsrs[0],
        slot[].t_factors[0], call[].x.data, call[].dst.data, variance_address, Int(scratch.probability.unsafe_ptr()),
        slot[].rows, d, q, slot[].kernel.view(), True, 0, 0))
    _ = scratch^
    _ = len(variance_scratch)  # written by the request through `variance_address`: named again past it


def _gpc_lml_value(slot: _Slot) raises -> Float64:
    """The classifier's `log_marginal_likelihood_value_` (lane M-GP, pass 3): the binary fit's own value, or past
    two classes the mean of the one-vs-rest fits' values by core/gp_native_fit_summary.mojo
    `GPCFitSummary.likelihood` (summed ascending from +0.0, then divided by K): the one body the Python door
    publishes (bindings/gp_classifier_native_door.mojo `_gpc_set_fitted`: the binary member's value, else
    `fits.summary.likelihood()` over the same member scalars). Read once per SCALARS export or log_marginal_likelihood
    call, never per row."""
    var m = slot[].members
    if m == 1:
        return slot[].member_scalars[0]
    var summary = GPCFitSummary(m)
    for i in range(m):  # small-loop(one likelihood per one-vs-rest fit)
        summary.set(i, slot[].member_scalars[3 * i])
    return summary.likelihood()


def _gpc_block(block: Int) raises -> Int:
    """MEMBER_BLOCK_BY_INDEX -> the classifier's block word."""
    if block < 0 or block >= _GPC_BLOCKS:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: this Gp classifier member has " + String(_GPC_BLOCKS) + " fitted blocks")
    if block == 0:
        return MEMBER_BLOCK_SCALARS
    if block <= 3:
        return MEMBER_BLOCK_FAMILY + block - 1
    if block == 4:
        return _B_PI
    if block == 5:
        return _B_WSR
    if block == 6:
        return _B_KPARAMS
    if block == 7:
        return _B_KSCALES
    if block == 8:
        return _B_MEMBERS
    return _B_MODES if block == 9 else _B_CLASS_KERNELS


def _gpc_export(slot: _Slot, call: _Call) raises:
    """A view of one fitted classifier block; X_train_ is the caller's fit
    view or the imported words. Valid until the next fit, import or free."""
    if not slot[].fitted:
        raise Error("NotFittedError: This GaussianProcessClassifier instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    if (call[].flags & MEMBER_EXPORT_OWN) != 0:
        # The classifier borrows X_train_ only (its 0 / 1 targets are owned).
        _own_views(slot)
        return
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        block = _gpc_block(block)
    var n = slot[].rows
    var m = slot[].members
    if len(slot[].pairs) > 0 and _pairs_export(slot, call, block):
        call[].block = block
        call[].out_cols = _GPC_BLOCKS
        return
    if block == MEMBER_BLOCK_SCALARS:
        slot[].scalars = List[Float64](length=_SCALARS, fill=0.0)
        slot[].scalars[0] = slot[].params[0]
        slot[].scalars[1] = Float64(n)
        slot[].scalars[2] = Float64(slot[].cols)
        slot[].scalars[3] = Float64(slot[].classes)
        slot[].scalars[4] = Float64(m)
        slot[].scalars[5] = slot[].params[1]
        # word 6 (lane M-GP, pass 3; was 0): log_marginal_likelihood_value_, the C attribute's word (gp.json "at": 6).
        # IMPORT reads words 0-4 and 15 only, so a scalars block written before this change still imports
        slot[].scalars[6] = _gpc_lml_value(slot)
        slot[].scalars[13] = 1.0 if slot[].binary_item else 0.0  # leftovers2: an item stays one across a save
        slot[].scalars[15] = Float64(len(slot[].kernel.kinds))
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, _SCALARS, MEMBER_F64)
    elif block == _B_X:
        call[].dst = MemberMatrix(_x_train_words(slot), n, slot[].cols)
    elif block == _B_Y:
        call[].dst = MemberMatrix(Int(slot[].y01.unsafe_ptr()), m, n)
    elif block == _B_L:
        call[].dst = MemberMatrix(Int(slot[].factor.unsafe_ptr()), m * n, n)
    elif block == _B_PI:
        call[].dst = MemberMatrix(Int(slot[].pis.unsafe_ptr()), m, n)
    elif block == _B_WSR:
        call[].dst = MemberMatrix(Int(slot[].wsrs.unsafe_ptr()), m, n)
    elif block == _B_KPARAMS:
        call[].dst = MemberMatrix(Int(slot[].kernel.parameters.unsafe_ptr()), 1, len(slot[].kernel.parameters))
    elif block == _B_KSCALES:
        call[].dst = MemberMatrix(Int(slot[].kernel.scales.unsafe_ptr()), 1, len(slot[].kernel.scales))
    elif block == _B_MEMBERS:
        call[].dst = MemberMatrix(Int(slot[].member_scalars.unsafe_ptr()), m, 3, MEMBER_F64)
    elif block == _B_MODES:
        call[].dst = MemberMatrix(Int(slot[].modes.unsafe_ptr()), m if len(slot[].modes) > 0 else 0, n)
    elif block == _B_CLASS_KERNELS:
        var fits = len(slot[].class_kernels)
        var nodes = len(slot[].kernel.parameters)
        var width = nodes + len(slot[].kernel.scales)
        slot[].class_words = List[Float32](capacity=fits * width)
        for c in range(fits):  # driver-loop: over the fits' own kernels (model structure)
            for i in range(nodes):  # small-loop(a kernel's nodes)
                slot[].class_words.append(slot[].class_kernels[c].parameters[i])
            for j in range(width - nodes):  # small-loop(a kernel's length scales)
                slot[].class_words.append(slot[].class_kernels[c].scales[j])
        call[].dst = MemberMatrix(Int(slot[].class_words.unsafe_ptr()), fits, width)
    elif block == _B_LML_CALL or block == _B_GRAD_CALL:
        _call_lml_export(slot, call, block)
    elif block == _B_KERNEL_SPEC and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # kernel_ (lane lack-a2): the kernel as used, a spec state's words; past two classes the CompoundKernel of the
        # one-vs-rest fits' kernels (lane w708b)
        call[].dst = _compound_spec(slot) if m > 1 else _kernel_spec(slot)
    elif block == _B_Y_BINARY or block == _B_L_BINARY or block == _B_PI_BINARY or block == _B_WSR_BINARY:
        # the binary model's own arrays (lane M-GP): Python publishes y_train_, L_, pi_ and W_sr_ only for two classes
        # (bindings/gp_classifier_native_door.mojo `_gpc_set_fitted`); past two the attribute does not exist
        if m != 1:
            var name = String("y_train_")
            if block == _B_L_BINARY:
                name = "L_"
            elif block == _B_PI_BINARY:
                name = "pi_"
            elif block == _B_WSR_BINARY:
                name = "W_sr_"
            raise Error("AttributeError: 'GaussianProcessClassifier' object has no attribute '" + name + "'")
        if block == _B_Y_BINARY:
            call[].dst = MemberMatrix(Int(slot[].y01.unsafe_ptr()), 1, n)
        elif block == _B_L_BINARY:
            call[].dst = MemberMatrix(Int(slot[].factor.unsafe_ptr()), n, n)
        elif block == _B_PI_BINARY:
            call[].dst = MemberMatrix(Int(slot[].pis.unsafe_ptr()), 1, n)
        else:
            call[].dst = MemberMatrix(Int(slot[].wsrs.unsafe_ptr()), 1, n)
    elif block == _B_NB_ITEM and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # leftovers2 (audit-lack W-B): nb_ of an estimators_ item, as Python's `_BinaryLaplace.nb_` (the fit's panel
        # width, word 2 of its (lml, n_iter, nb)); Python's GaussianProcessClassifier itself has none
        if not slot[].binary_item or len(slot[].member_scalars) < 3:
            raise Error("AttributeError: 'GaussianProcessClassifier' object has no attribute 'nb_'")
        call[].dst = MemberMatrix(Int(slot[].member_scalars.unsafe_ptr()) + 16, 1, 1, MEMBER_F64)
    elif block >= _B_ESTIMATORS and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        _gpc_estimator_export(slot, call, block - _B_ESTIMATORS)  # estimators_ (lane lack-a3)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Gp classifier member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = _GPC_BLOCKS


def _gpc_estimator_export(slot: _Slot, call: _Call, offset: Int) raises:
    """(lane lack-a3) Block j of binary fit u (offset = u * _ESTIMATOR_STEP + j; module constant note _B_ESTIMATORS):
    a view of the fit's own words (no copy), or the binary form's spec / scalars words rebuilt in `slot.spec` /
    `slot.scalars` (each read before the next export: core/member_host_door.mojo `member_host_attribute_state` copies
    the spec words, then exports and imports one block at a time). Once per block per estimators_ item read."""
    var u = offset // _ESTIMATOR_STEP
    var j = offset % _ESTIMATOR_STEP
    var m = slot[].members
    var n = slot[].rows
    if u >= m or j > 8:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Gp classifier of " + String(m) + " binary fits has no estimators_ block "
            + String(offset))
    if j == 0:
        var words = List[Float64](capacity=1 + len(slot[].params))
        words.append(Float64(_KIND_GPC))
        for k in range(len(slot[].params)):  # small-loop(the classifier's NEW words, once per item read)
            words.append(slot[].params[k])
        # the item's kernel is the fit's own, moved or not (clone_kernel=False; lane w708a): a word that differs from
        # NEW's as float32 is the kernel's; the others keep NEW's float64
        var kernel = slot[].class_kernels[u].copy() if len(slot[].class_kernels) > 0 else slot[].kernel.copy()
        var nodes = len(kernel.kinds)
        for i in range(nodes):  # small-loop(the kernel's nodes)
            if Float32(words[1 + _HEADER + nodes + i]) != kernel.parameters[i]:
                words[1 + _HEADER + nodes + i] = Float64(kernel.parameters[i])
        for i in range(kernel.scale_count):  # small-loop(the kernel's length scales)
            if Float32(words[1 + _HEADER + 3 * nodes + i]) != kernel.scales[i]:
                words[1 + _HEADER + 3 * nodes + i] = Float64(kernel.scales[i])
        slot[].spec = words^
        call[].dst = MemberMatrix(Int(slot[].spec.unsafe_ptr()), 1, len(slot[].spec), MEMBER_F64)
    elif j == 1:
        slot[].scalars = List[Float64](length=_SCALARS, fill=0.0)
        slot[].scalars[0] = slot[].params[0]
        slot[].scalars[1] = Float64(n)
        slot[].scalars[2] = Float64(slot[].cols)
        slot[].scalars[3] = 2.0  # the binary model: two classes, one fit (`_gpc_layout`)
        slot[].scalars[4] = 1.0
        slot[].scalars[5] = slot[].params[1]
        slot[].scalars[6] = slot[].member_scalars[3 * u]
        slot[].scalars[13] = 1.0  # leftovers2: an estimators_ item (`binary_item`: it answers nb_)
        slot[].scalars[15] = Float64(len(slot[].kernel.kinds))
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, _SCALARS, MEMBER_F64)
    elif j == 2:
        call[].dst = MemberMatrix(_x_train_words(slot), n, slot[].cols)
    elif j == 3:
        call[].dst = MemberMatrix(Int(slot[].y01.unsafe_ptr()) + 4 * u * n, 1, n)
    elif j == 4:
        call[].dst = MemberMatrix(Int(slot[].factor.unsafe_ptr()) + 4 * u * n * n, n, n)
    elif j == 5:
        call[].dst = MemberMatrix(Int(slot[].pis.unsafe_ptr()) + 4 * u * n, 1, n)
    elif j == 6:
        call[].dst = MemberMatrix(Int(slot[].wsrs.unsafe_ptr()) + 4 * u * n, 1, n)
    elif j == 7:
        call[].dst = MemberMatrix(Int(slot[].member_scalars.unsafe_ptr()) + 8 * 3 * u, 1, 3, MEMBER_F64)
    else:  # the fit's kept mode, 0 rows before any
        call[].dst = MemberMatrix(Int(slot[].modes.unsafe_ptr()) + 4 * u * n, 1 if len(slot[].modes) > 0 else 0, n)


def _gpc_import(slot: _Slot, call: _Call) raises:
    """Copy one fitted classifier block in; MEMBER_IMPORT_DONE completes the
    state. The scalars come first; X_train_, y_train_, L_, pi_, W_sr_ and the
    fitted kernel are required, the fits' (lml, n_iter, nb) words optional."""
    _drop_device(slot)
    var block = call[].block
    var n = slot[].rows
    var m = slot[].members
    var count = call[].x.rows * call[].x.cols
    var joined = _one_vs_one(slot, slot[].classes)  # THE PAIRS' blocks: `_pairs_restore` checks their lengths
    if block == MEMBER_BLOCK_SCALARS:
        _dense(call[].x, MEMBER_F64, "the scalars block")
        if count != _SCALARS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Gp scalars block is sixteen float64 words")
        var words = _F64P(unsafe_from_address=call[].x.data)
        if Int(words[unsafe_offset=0]) != Int(slot[].params[0]):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Gp scalars block holds another kind")
        if Int(words[unsafe_offset=15]) != len(slot[].base.kinds):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Gp scalars block holds another kernel")
        var k = Int(words[unsafe_offset=3])
        if k < 2 or Int(words[unsafe_offset=4]) != _gpc_members(slot, k) or Int(words[unsafe_offset=1]) < 1:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Gp classifier scalars block holds no valid class count")
        slot[].clear()
        _gpc_layout(slot, Int(words[unsafe_offset=1]), Int(words[unsafe_offset=2]), k)
        slot[].kernel = slot[].base.copy()
        slot[].binary_item = k == 2 and words[unsafe_offset=13] == 1.0  # leftovers2: an estimators_ item (nb_)
    elif block == _B_X:
        if call[].x.rows != n or call[].x.cols != slot[].cols:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Gp X_train_ block does not match the scalars block")
        _take_x(slot, call)
    elif block == _B_Y:
        if count != m * n:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Gp classifier y_train_ block does not match the scalars block")
        slot[].y01 = _copy_f32(call[].x, "y_train_")
    elif block == _B_L:
        if count != m * n * n and not joined:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Gp classifier L_ block does not match the scalars block")
        slot[].factor = _copy_f32(call[].x, "L_")
    elif block == _B_PI:
        if count != m * n and not joined:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Gp classifier pi_ block does not match the scalars block")
        slot[].pis = _copy_f32(call[].x, "pi_")
    elif block == _B_WSR:
        if count != m * n and not joined:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Gp classifier W_sr_ block does not match the scalars block")
        slot[].wsrs = _copy_f32(call[].x, "W_sr_")
    elif block == _B_KPARAMS:
        if count != len(slot[].kernel.parameters):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Gp kernel parameter block does not match the kernel table")
        slot[].kernel.parameters = _copy_f32(call[].x, "the kernel parameters")
    elif block == _B_KSCALES:
        if count != len(slot[].kernel.scales):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Gp kernel length-scale block does not match the kernel table")
        slot[].kernel.scales = _copy_f32(call[].x, "the kernel length scales")
    elif block == _B_MEMBERS:
        _dense(call[].x, MEMBER_F64, "the fits' scalar block")
        if count != 3 * m:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Gp classifier fit scalars block is three float64 words per fit")
        slot[].member_scalars = List[Float64](length=3 * m, fill=0.0)
        var words = _F64P(unsafe_from_address=call[].x.data)
        for i in range(3 * m):  # small-loop(three words per binary fit)
            slot[].member_scalars[i] = words[unsafe_offset=i]
    elif block == _B_MODES:
        if count != 0 and count != m * n and not joined:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Gp classifier modes block does not match the scalars block")
        if count > 0:
            slot[].modes = _copy_f32(call[].x, "the kept modes")
    elif block == _B_CLASS_KERNELS:
        var nodes = len(slot[].kernel.parameters)
        var width = nodes + len(slot[].kernel.scales)
        if count != 0 and count != m * width:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Gp classifier's kernels per class do not match the kernel table")
        slot[].class_kernels = List[GPKernelStorage]()
        if count > 0:
            _dense(call[].x, MEMBER_F32, "the kernels per class")
            var words = _f32p(call[].x.data)
            for c in range(m):  # driver-loop: over the fits' own kernels (model structure)
                var kernel = slot[].kernel.copy()
                for i in range(nodes):  # small-loop(a kernel's nodes)
                    kernel.parameters[i] = words[unsafe_offset=c * width + i]
                for j in range(width - nodes):  # small-loop(a kernel's length scales)
                    kernel.scales[j] = words[unsafe_offset=c * width + nodes + j]
                slot[].class_kernels.append(kernel^)
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Gp classifier member imports no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if joined:
        if len(slot[].member_scalars) != 3 * m:
            slot[].member_scalars = List[Float64](length=3 * m, fill=0.0)
        _pairs_restore(slot)
        slot[].fitted = True
        return
    if (slot[].rows < 1 or slot[].x_fit == 0 or len(slot[].y01) != m * n or len(slot[].factor) != m * n * n
            or len(slot[].pis) != m * n or len(slot[].wsrs) != m * n):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted Gp classifier state needs its scalars, X_train_, y_train_, L_, pi_ "
                    + "and W_sr_ blocks")
    if len(slot[].member_scalars) != 3 * m:
        slot[].member_scalars = List[Float64](length=3 * m, fill=0.0)
    _gpc_tables(slot)
    slot[].fitted = True


def _gpc(slot: _Slot) -> Bool:
    return Int(slot[].params[0]) == _KIND_GPC


def _spec(slot: _Slot) -> Bool:
    """A kernel specification's state (kinds 2-9; lane M-GP)."""
    return gp_spec_is_state(Int(slot[].params[0]))


comptime _SPEC_NAMES = ("ConstantKernel / WhiteKernel / RBF / Matern / TanimotoKernel / MinMaxKernel / RationalQuadratic / "
    "ExpSineSquared / DotProduct / PairwiseKernel / Sum / Product / Exponentiation / CompoundKernel")


def _spec_free_places(words: List[Float64], at: Int, count: Int) raises -> List[Int]:
    """Where the free values of the kernel whose canonical words are `words[at : at + count]` are, in postfix order: a
    free node's parameter, or its free length scales. theta reads them there and clone_with_theta writes them there."""
    var counts = gp_spec_counts(words, at, count)
    var n = counts[0]
    var s = counts[1]
    var parameters = at + GP_SPEC_HEAD + n
    var lengths = at + GP_SPEC_HEAD + 2 * n
    var scales = at + GP_SPEC_HEAD + 3 * n
    var targets = at + GP_SPEC_HEAD + 3 * n + s
    var places = List[Int]()
    var offset = 0
    for i in range(n):  # driver-loop: over the kernel's postfix nodes
        var target = Int(words[targets + i])
        var length = Int(words[lengths + i])
        if target == 1:
            places.append(parameters + i)
        elif target == GP_TARGET_SCALES:
            for j in range(length):  # driver-loop: over one node's length scales
                places.append(scales + offset + j)
        elif target >= GP_TARGET_FIRST:
            places.append(scales + offset + target - GP_TARGET_FIRST)
        offset += length
    return places^


def _spec_theta(words: List[Float64], at: Int, count: Int, mut theta: List[Float64]) raises:
    """The natural log of every free value (`_spec_free_places`), appended to `theta`."""
    var places = _spec_free_places(words, at, count)
    for p in range(len(places)):  # small-loop(the kernel's free values)
        theta.append(_kernel_log(words[places[p]]))


def _spec_bounds(words: List[Float64], at: Int, count: Int, mut logs: List[Float64]) raises:
    """The natural log of every free value's (low, high) of one kernel's canonical words, appended to `logs`."""
    var counts = gp_spec_counts(words, at, count)
    var first = at + GP_SPEC_HEAD + 4 * counts[0] + counts[1]
    for i in range(counts[3]):  # small-loop(two bound words per free value)
        logs.append(_kernel_log(words[first + i]))


def _compound_export(slot: _Slot, call: _Call) raises:
    """A CompoundKernel's blocks (lane w708b; scikit-learn 1.9.1 kernels.py CompoundKernel): SCALARS (kind, n_dims the
    kernels' in all, word 6 the kernel count, the rest 0); theta the kernels' one after another (np.hstack), bounds
    theirs (np.vstack); by name only, `kernels`: item k at _B_COMPOUND_KERNELS + 2 k, that kernel's own specification
    ([its kind, its canonical words], as `_kernel_spec` lays one out). Computed per export (a handful of words)."""
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block > 2:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Gp kernel specification has 3 blocks")
        block = MEMBER_BLOCK_SCALARS if block == 0 else (_B_SPEC_THETA if block == 1 else _B_SPEC_BOUNDS)
    var parts = gp_compound_parts(slot[].params)
    var kernels = len(parts) // 2
    if block == MEMBER_BLOCK_SCALARS:
        slot[].scalars = List[Float64](length=_SCALARS, fill=0.0)
        slot[].scalars[0] = slot[].params[0]
        for k in range(kernels):  # small-loop(the compound's kernels: each one's free values)
            slot[].scalars[1] = slot[].scalars[1] + slot[].params[parts[2 * k] + 3]
            if gp_spec_reads_vectors(slot[].params, parts[2 * k], parts[2 * k + 1]):
                slot[].scalars[7] = 1.0
        slot[].scalars[6] = Float64(kernels)
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, _SCALARS, MEMBER_F64)
    elif block == _B_SPEC_THETA:
        var theta = List[Float64]()
        for k in range(kernels):  # small-loop(the compound's kernels)
            _spec_theta(slot[].params, parts[2 * k], parts[2 * k + 1], theta)
        slot[].theta = theta^
        call[].dst = MemberMatrix(Int(slot[].theta.unsafe_ptr()), 1, len(slot[].theta), MEMBER_F64)
    elif block == _B_SPEC_BOUNDS:
        var logs = List[Float64]()
        for k in range(kernels):  # small-loop(the compound's kernels)
            _spec_bounds(slot[].params, parts[2 * k], parts[2 * k + 1], logs)
        slot[].values = logs^
        call[].dst = MemberMatrix(Int(slot[].values.unsafe_ptr()), len(slot[].values) // 2, 2, MEMBER_F64)
    elif block >= _B_COMPOUND_KERNELS and (block - _B_COMPOUND_KERNELS) % 2 == 0 and (
            block - _B_COMPOUND_KERNELS) // 2 < kernels:
        var k = (block - _B_COMPOUND_KERNELS) // 2
        var words = List[Float64](capacity=1 + parts[2 * k + 1])
        words.append(slot[].params[parts[2 * k]])
        for i in range(parts[2 * k + 1]):  # small-loop(one kernel's words)
            words.append(slot[].params[parts[2 * k] + i])
        slot[].spec = words^
        call[].dst = MemberMatrix(Int(slot[].spec.unsafe_ptr()), 1, len(slot[].spec), MEMBER_F64)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Gp CompoundKernel has no block " + String(block))
    call[].block = block
    call[].out_cols = 3


def _spec_export(slot: _Slot, call: _Call) raises:
    """A kernel specification's blocks (lane M-GP; Python's Kernel properties, bindings/mojolearn/_gp_impl.py:
    n_dims, theta, bounds, computed as the door computes them, bindings/gp_kernel_public_native_door.mojo
    `gp_kernel_operation`): SCALARS (16 float64: kind, n_dims, N, S, F, B, 0, requires_vector_input, then 0; a
    CompoundKernel's word 6 is its kernel count); _B_SPEC_THETA the natural log of
    every free value in postfix order (a free node's parameter, or its length scales) by `_kernel_log` (the door's,
    with its math-domain refusal); _B_SPEC_BOUNDS the log of each free value's (low, high). By index: 0 SCALARS,
    1 theta, 2 bounds. Computed per export (a handful of words, never per row)."""
    if Int(slot[].params[0]) == GP_SPEC_COMPOUND:
        _compound_export(slot, call)
        return
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block > 2:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Gp kernel specification has 3 blocks")
        block = MEMBER_BLOCK_SCALARS if block == 0 else (_B_SPEC_THETA if block == 1 else _B_SPEC_BOUNDS)
    var counts = gp_spec_counts(slot[].params, 0, len(slot[].params))
    var n = counts[0]
    var s = counts[1]
    var f = counts[2]
    var b = counts[3]
    if block == MEMBER_BLOCK_SCALARS:
        slot[].scalars = List[Float64](length=_SCALARS, fill=0.0)
        slot[].scalars[0] = slot[].params[0]
        slot[].scalars[1] = Float64(f)
        slot[].scalars[2] = Float64(n)
        slot[].scalars[3] = Float64(s)
        slot[].scalars[4] = Float64(f)
        slot[].scalars[5] = Float64(b)
        slot[].scalars[7] = 1.0 if gp_spec_reads_vectors(slot[].params, 0, len(slot[].params)) else 0.0
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, _SCALARS, MEMBER_F64)
    elif block == _B_SPEC_THETA:
        # a spec state never fits: its `theta` list holds the logs (the fitted regressor's theta_ is another state's)
        var theta = List[Float64](capacity=f)
        _spec_theta(slot[].params, 0, len(slot[].params), theta)
        slot[].theta = theta^
        # one row always (a fixed kernel's theta is the empty row: Python's [], read as row 0 of 1 x 0)
        call[].dst = MemberMatrix(Int(slot[].theta.unsafe_ptr()), 1, f, MEMBER_F64)
    elif block == _B_SPEC_BOUNDS:
        var logs = List[Float64](capacity=b)
        _spec_bounds(slot[].params, 0, len(slot[].params), logs)
        slot[].values = logs^
        call[].dst = MemberMatrix(Int(slot[].values.unsafe_ptr()), b // 2, 2, MEMBER_F64)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Gp kernel specification has no block " + String(block))
    call[].block = block
    call[].out_cols = 3


# ---- A KERNEL SPECIFICATION CALLED (lane w737): scikit-learn 1.9.1 gaussian_process/kernels.py `Kernel.__call__`, `diag`,
# `is_stationary` and `clone_with_theta`, as family queries of the specification's state (gp_kernels.json). The answers
# are kept in the state (its `kernel_*` fields) for the call's RESULT blocks, until its next such query.
#   GP_QUERY_KERNEL      x float32 m x d; option words 0 eval_gradient (0 / 1), 1 .. 3 Y's header (given, rows, columns),
#                        then Y's float32 words two to a float64 word. K and, with eval_gradient, its gradient
#   GP_QUERY_DIAG        x float32 m x d
#   GP_QUERY_STATIONARY  nothing
#   GP_QUERY_CLONE       option word 0 theta's length, then theta
#   GP_QUERY_HESSIAN     x float32 m x d (lane w1116): the second derivatives of k(X, X) in theta, (m, m, F, F), kept
#                        in the values' words (`_spec_hessian`)
comptime GP_QUERY_KERNEL = 10
comptime GP_QUERY_DIAG = 11
comptime GP_QUERY_STATIONARY = 12
comptime GP_QUERY_CLONE = 13
comptime GP_QUERY_HESSIAN = 14
comptime _KERNEL_WORDS = 4


def _table_reads_chi2(words: List[Float64], first: Int, nodes: Int) -> Bool:
    """A node table at `words[first]` with a PairwiseKernel of a chi2 metric, which reads nonnegative rows only."""
    for i in range(nodes):  # small-loop(the kernel's nodes)
        if Int(words[first + i]) == GP_K_PAIRWISE and Int(words[first + nodes + i]) >= PK_CHI2 and Int(
                words[first + nodes + i]) <= PK_ADDITIVE_CHI2:
            return True
    return False


def _chi2_rows(address: Int, count: Int, name: String) raises:
    """scikit-learn's metrics.pairwise additive_chi2_kernel on a negative value. One scan across the host's cores."""
    if count > 0 and family_min_f32(_f32p(address), count) < Float32(0):
        raise Error("ValueError: " + name + " contains negative values.")


def _kernel_x(call: _Call) raises:
    _whole(call)
    _dense(call[].x, MEMBER_F32, "X")
    if call[].x.rows < 1 or call[].x.cols < 1:
        raise Error("ValueError: Found array with " + String(call[].x.rows) + " sample(s) and " + String(call[].x.cols)
                    + " feature(s) while a kernel needs at least one of each")
    if (call[].flags & MEMBER_X_TESTED) == 0:
        _finite_of(call[].x, "X", "Kernel")


def _spec_parts(words: List[Float64]) raises -> List[Int]:
    """[first word, word count] of each kernel of a specification: a CompoundKernel's, or the one kernel itself."""
    if Int(words[0]) == GP_SPEC_COMPOUND:
        return gp_compound_parts(words)
    return [0, len(words)]


def _spec_values(slot: _Slot, call: _Call, what: Int, other: Int, other_rows: Int, want: Bool) raises:
    """`what` (GP_KERNEL_*) of every kernel of the specification into `kernel_values` (and `kernel_gradient`), a
    CompoundKernel's side by side on the last axis (np.dstack; np.vstack(...).T of its diagonals)."""
    var route = call[].route
    ref words = slot[].params
    var parts = _spec_parts(words)
    var kernels = len(parts) // 2
    var m = call[].x.rows
    var d = call[].x.cols
    var n = other_rows if other != 0 else m
    var cells = m if what == GP_KERNEL_DIAGONAL else m * n
    var free = Int(words[parts[0] + 3])
    var tested = False
    for k in range(kernels):  # driver-loop: over the compound's kernels (model structure)
        var at = parts[2 * k]
        if want and Int(words[at + 3]) != free:
            raise Error("ValueError: CompoundKernel: eval_gradient needs kernels of one number of free hyperparameters, "
                        + "got " + String(free) + " and " + String(Int(words[at + 3])))
        if not tested and _table_reads_chi2(words, at + GP_SPEC_HEAD, Int(words[at + 1])):
            tested = True
            _chi2_rows(call[].x.data, m * d, "X")
            if other != 0:
                _chi2_rows(other, n * d, "Y")
    # not filled first: the provider writes every word of both, and a fill is one more pass over m n F words on one core
    var values = List[Float32](unsafe_uninit_length=max(kernels * cells, 1))
    var gradient = List[Float32]()
    if want:
        gradient = List[Float32](unsafe_uninit_length=max(kernels * cells * free, 1))
    var driver = GPDriver(route.entry.call)
    for k in range(kernels):  # driver-loop: over the compound's kernels (model structure)
        var at = parts[2 * k]
        var table = GPKernelStorage()
        var flags = List[Int32]()
        var targets = List[Int]()
        _ = _kernel_table(words, at + GP_SPEC_HEAD, Int(words[at + 1]), Int(words[at + 2]), table, flags, targets)
        table.finish()
        _ = driver.kernel_values(GPKernelRequest(
            call[].x.data, other, Int(values.unsafe_ptr().unsafe_offset(k * cells)),
            Int(gradient.unsafe_ptr().unsafe_offset(k * cells * free)) if want else 0, Int(flags.unsafe_ptr()), m, n, d, table.view(),
            what))
        _ = len(flags)  # read by the request through its address
        _ = table^
    if kernels > 1:
        values = _side_by_side(values, cells, kernels)
        if want:
            gradient = _side_by_side(gradient, cells * free, kernels)
    var diagonal = what == GP_KERNEL_DIAGONAL
    var compound = Int(words[0]) == GP_SPEC_COMPOUND
    slot[].kernel_values = values^
    slot[].kernel_gradient = gradient^
    # the views' [rows, columns, steps] (core/member_result.mojo: the rank of a "member" shaped output)
    if diagonal:
        slot[].kernel_shape = [m, kernels, 0 if compound else -1]
    else:
        slot[].kernel_shape = [m, n * kernels, n if compound else 0]
        if want:
            slot[].kernel_shape.append(n * free * kernels)
            # rank 3 (n, n, F); a compound's rank 4 (n, n, F, kernels)
            slot[].kernel_shape.append(MEMBER_STEPS_RANK4_BASE - (n + free * MEMBER_STEPS_RANK4_SPAN)
                                       if compound and free > 0 else n)


def _spec_hessian(slot: _Slot, call: _Call) raises:
    """GP_QUERY_HESSIAN (lane w1116): the second derivatives of k(X, X) with respect to theta into `kernel_values`,
    (n, n, F, F) with the two hyperparameter axes last (the rank-4 form of core/member_abi.mojo
    MEMBER_STEPS_RANK4_SPAN). The provider makes its second kernel walk for this query alone
    (gaussian_process/gp_hessian_cells.mojo); `__call__` is not changed by it."""
    var route = call[].route
    ref words = slot[].params
    if Int(words[0]) == GP_SPEC_COMPOUND:
        raise Error("ValueError: CompoundKernel has no hessian: ask each of its kernels")
    var m = call[].x.rows
    var d = call[].x.cols
    var free = Int(words[3])
    if free < 1:
        raise Error("ValueError: hessian: the kernel has no free hyperparameter (every bound is \"fixed\"), so it "
                    + "has no second derivative with respect to theta")
    # filled (audit w1116a: was an uninitialised list, on the claim that the provider writes every word; a fill of the
    # answer's own size, paid by this query alone, and no unsafe length)
    var values = List[Float32](length=m * m * free * free, fill=Float32(0.0))
    var table = GPKernelStorage()
    var flags = List[Int32]()
    var targets = List[Int]()
    _ = _kernel_table(words, GP_SPEC_HEAD, Int(words[1]), Int(words[2]), table, flags, targets)
    table.finish()
    var driver = GPDriver(route.entry.call)
    _ = driver.kernel_values(GPKernelRequest(
        call[].x.data, 0, Int(values.unsafe_ptr()), 0, Int(flags.unsafe_ptr()), m, m, d, table.view(),
        GP_KERNEL_HESSIAN))
    _ = len(flags)  # read by the request through its address
    _ = table^
    slot[].kernel_values = values^
    slot[].kernel_gradient = List[Float32]()
    slot[].kernel_shape = [m, m * free * free, MEMBER_STEPS_RANK4_BASE - (m + free * MEMBER_STEPS_RANK4_SPAN)]


def _side_by_side(parts: List[Float32], cells: Int, count: Int) -> List[Float32]:
    """`count` blocks of `cells` values, one after another, as cells x count: the layout of a CompoundKernel's answer."""
    var wide = List[Float32](unsafe_uninit_length=max(cells * count, 1))
    var src = host_list_ptr(parts)
    var dst = host_list_ptr(wide)
    var tasks = host_predict_task_count_work(cells, cells * count)
    var chunk = host_predict_chunk(cells, tasks)

    def rows(task: Int) {imm src, imm dst, imm cells, imm count, imm chunk}:
        for c in range(task * chunk, min(task * chunk + chunk, cells)):
            for k in range(count):
                dst.unsafe_store(c * count + k, src.unsafe_load(k * cells + c))

    if tasks == 1:
        rows(0)
    else:
        host_parallelize(rows, tasks)
    return wide^


def _node_is_stationary(code: Int, parameter: Float64) -> Bool:
    """A function of x - y: every node but the dot product, the fingerprint similarities and a PairwiseKernel of
    another metric than 'rbf' (scikit-learn's own test); an operator is its operands'."""
    if code == GP_K_PAIRWISE:
        return Int(parameter) == PK_RBF
    return code != GP_K_DOT and code != GP_K_TANIMOTO and code != GP_K_MINMAX


def _spec_query(slot: _Slot, call: _Call) raises:
    """The four queries above; another is refused in words."""
    var which = call[].block
    if which == GP_QUERY_DIAG:
        _kernel_x(call)
        _spec_values(slot, call, GP_KERNEL_DIAGONAL, 0, 0, False)
        return
    if which == GP_QUERY_HESSIAN:
        _kernel_x(call)
        _spec_hessian(slot, call)
        return
    if which == GP_QUERY_STATIONARY:
        ref words = slot[].params
        var parts = _spec_parts(words)
        var stationary = True
        for k in range(len(parts) // 2):  # driver-loop: over the compound's kernels (model structure)
            var first = parts[2 * k] + GP_SPEC_HEAD
            var nodes = Int(words[parts[2 * k] + 1])
            for i in range(nodes):  # small-loop(the kernel's nodes)
                stationary = stationary and _node_is_stationary(Int(words[first + i]), words[first + nodes + i])
        slot[].kernel_said = [UInt8(1 if stationary else 0)]
        return
    if (call[].flags & MEMBER_FIT_OPTIONS) == 0 or not call[].params:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Gaussian process kernel's method reads its keywords by name: make the kernel with mojolearn_estimator_new_named")
    var options = _F64P(unsafe_from_address=call[].params)
    if which == GP_QUERY_KERNEL:
        _kernel_x(call)
        var want = options[unsafe_offset=0] != 0.0
        if options[unsafe_offset=1] == 0.0:
            _spec_values(slot, call, GP_KERNEL_MATRIX, 0, 0, want)
            return
        if want:
            raise Error("ValueError: Gradient can only be evaluated when Y is None.")
        var rows = Int(options[unsafe_offset=2])
        var cols = Int(options[unsafe_offset=3])
        if rows < 1 or cols != call[].x.cols:
            raise Error("ValueError: X and Y must have the same number of columns, got " + String(call[].x.cols) + " and "
                        + String(cols))
        if call[].param_count < _KERNEL_WORDS + (rows * cols + 1) // 2:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Gp kernel query's Y words do not match their header")
        var other = call[].params + _KERNEL_WORDS * size_of[Float64]()
        if not host_all_finite_f32(_f32p(other), rows * cols):
            raise Error("ValueError: " + admitted_finite_wording("Kernel", "Y"))
        _spec_values(slot, call, GP_KERNEL_MATRIX, other, rows, False)
        return
    if which == GP_QUERY_CLONE:
        var given = Int(options[unsafe_offset=0])
        var words = slot[].params.copy()
        var parts = _spec_parts(words)
        var places = List[Int]()
        for k in range(len(parts) // 2):  # driver-loop: over the compound's kernels (model structure)
            places.extend(_spec_free_places(words, parts[2 * k], parts[2 * k + 1]))
        if given != len(places) or call[].param_count < 1 + given:
            raise Error("ValueError: theta has not the correct number of entries. Should be " + String(len(places))
                        + "; given are " + String(given))
        for p in range(given):  # small-loop(the kernel's free values)
            words[places[p]] = identical_exp64(options[unsafe_offset=1 + p])
        var kind = Int(words[0])
        slot[].kernel_made = [Int64(kind), Int64(_mint(words^, GPKernelStorage(), List[Int32](), List[Float32](),
                                                       List[Int]()))]
        return
    raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Gp kernel specification has no query " + String(which))


def _spec_query_export(slot: _Slot, call: _Call) raises -> Bool:
    """The answer of the state's last query of a kind, by name; False for a block that is none of theirs."""
    var block = call[].block
    if block == _B_KERNEL_VALUES or block == _B_KERNEL_GRADIENT:
        ref shape = slot[].kernel_shape
        var at = 0 if block == _B_KERNEL_VALUES else 2
        if len(shape) < 3 + at:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: this Gp kernel answered no such query yet")
        var address = Int(slot[].kernel_values.unsafe_ptr())
        if at > 0:
            address = Int(slot[].kernel_gradient.unsafe_ptr())
        call[].dst = MemberMatrix(address, shape[0], shape[1 + at], MEMBER_F32)
        call[].dst.steps = shape[2 + at]
        return True
    if block == _B_KERNEL_STATIONARY:
        if len(slot[].kernel_said) == 0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: this Gp kernel answered no such query yet")
        call[].dst = MemberMatrix(Int(slot[].kernel_said.unsafe_ptr()), 1, 1, MEMBER_U8)
        return True
    if block == _B_KERNEL_CLONE:
        if len(slot[].kernel_made) != 2:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: this Gp kernel answered no such query yet")
        call[].dst = MemberMatrix(Int(slot[].kernel_made.unsafe_ptr()), 1, 2, MEMBER_I64)
        return True
    if block == _B_SPEC_WORDS:
        call[].dst = MemberMatrix(Int(slot[].params.unsafe_ptr()), 1, len(slot[].params), MEMBER_F64)
        return True
    if block == _B_KERNEL_HYPER:
        # `hyperparameters` (one NUL-ended value). scikit-learn's CompoundKernel lists none of its kernels'
        var text = String("[")
        if Int(slot[].params[0]) != GP_SPEC_COMPOUND:
            gp_spec_hyper_json(slot[].params, 0, len(slot[].params), text)
        text += "]"
        var kept = List[UInt8](capacity=text.byte_length() + 1)
        for byte in text.as_bytes():  # small-loop(a few hundred bytes, once per read of the attribute)
            kept.append(byte)
        kept.append(UInt8(0))
        slot[].kernel_text = kept^
        call[].dst = MemberMatrix(Int(slot[].kernel_text.unsafe_ptr()), 1, len(slot[].kernel_text), MEMBER_U8)
        return True
    return False


def _spec_operation(slot: _Slot, call: _Call, operation: Int) raises:
    """Every operation of a kernel specification's state besides NEW, FREE and CAPABILITIES (lane M-GP): EXPORT its
    blocks, its queries (`_spec_query`, lane w737); anything else is refused in words (it has no fit and no prediction:
    it is a GaussianProcessRegressor's or GaussianProcessClassifier's `kernel`)."""
    if operation == MEMBER_OP_EXPORT:
        if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0 or not _spec_query_export(slot, call):
            _spec_export(slot, call)
        return
    if operation == MEMBER_OP_PREDICT and (call[].flags & MEMBER_FAMILY_QUERY) != 0:
        _spec_query(slot, call)
        return
    raise Error("TypeError: mojolearn core: a kernel specification (" + String(_SPEC_NAMES) + ") has no fit and "
                + "no prediction: pass it as the kernel of a GaussianProcessRegressor or GaussianProcessClassifier")


# MEMBER_CAN_TEST_ROWS (both kinds): FIT tests X and the regressor's y
# (`_fit`, `_gpc_fit`: `_finite`); every query tests X, through the resident
# entry's status word or here (`_query`, `_gpc_query`). Codes are integers.
comptime _CAN_COMMON = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT
    | MEMBER_CAN_TEST_ROWS)
# MEMBER_BORROWS_FIT (both kinds): the fitted state reads the caller's fit X
# (and the regressor's y without normalize_y) at every query, and its export
# hands those words back themselves; only MEMBER_EXPORT_OWN (`_own_views`) or
# an import makes the state own them (LIFETIME in the module docstring).
comptime _CAN_GPR = _CAN_COMMON | MEMBER_CAN_PREDICT_STD | MEMBER_BORROWS_FIT | MEMBER_CAN_NOTICES
comptime _CAN_GPC = _CAN_COMMON | MEMBER_CAN_PREDICT_PROBA | MEMBER_CAN_CLASSIFIER | MEMBER_BORROWS_FIT
#: a kernel specification (lane w737): its queries (`_spec_query`) and its blocks; no fit
comptime _CAN_SPEC = MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT


def _gp_outputs(call: _Call, classifier: Bool, classes: Int, targets: Int = 1) raises:
    """OUTPUTS of either kind, with or without a state: the regressor's
    predict / predict_std one float32 column a target (`_answer_targets`); the classifier's predict one
    int32 code column, predict_proba float64 x classes. Another operation is
    refused, never sized."""
    var op = call[].flags
    if classifier:
        if op == MEMBER_OP_PREDICT:
            call[].out_cols = 1
            call[].out_dtype = MEMBER_I32
        elif op == MEMBER_OP_PREDICT_PROBA:
            call[].out_cols = classes
            call[].out_dtype = MEMBER_F64
        else:
            member_unsupported(_GPC, op)
        call[].classes = classes
        return
    if op != MEMBER_OP_PREDICT and op != MEMBER_OP_PREDICT_STD:
        member_unsupported(_GPR, op)
    call[].out_cols = targets
    call[].dst.cols = targets  # predict_std's second output, the mean
    call[].out_dtype = MEMBER_F32
    call[].classes = 0


def _gp_query_outputs(slot: _Slot, call: _Call, classifier: Bool) raises:
    """The size of a fitted state's family query for the core's sizing ask (lane fix-classical; core/member_host_door.mojo
    `member_host_call_result` asks a query with no schema size rule AS ITSELF and takes the member's rows): the
    regressor's COVARIANCE (predict_cov: n x n, the mean its rank-1 second output) and SAMPLE (sample_y: n x
    n_samples, option word 0); the classifier's LATENT (latent_mean_and_variance: n x 1, the variance its second).
    Unfitted: the classifier's words (`_gpc_family_query`); the regressor's PRIOR (`_prior`; lane w708). The
    regressor's T > 1 targets (the fit's, or the prior's n_targets) are a last axis (COVARIANCE n x n x T, its mean
    n x T) or a middle one (SAMPLE n x T x n_samples): `dst.steps` the last extent, `dst.cols` the second output's columns (core/member_host_door.mojo
    `member_host_call_result`). Every other query (LML: a RESULT the core
    keeps) is refused in member-ABI words, the core's "not sized" refusal. Float32. Once per sizing call."""
    var which = call[].block
    if classifier and not slot[].fitted:
        _gpc_family_query(slot, call)  # raises the unfitted state's words (no query runs unfitted)
    var targets = 1 if classifier else _answer_targets(slot)
    var q = call[].x.rows
    call[].classes = 0
    call[].out_dtype = MEMBER_F32
    if classifier and which == GP_QUERY_LATENT:
        call[].dst.rows = q
        call[].out_cols = 1
        return
    if not classifier and which == GP_QUERY_COVARIANCE:
        call[].dst.rows = q
        call[].out_cols = q * targets
        if targets > 1:
            call[].dst.steps = targets
            call[].dst.cols = targets
        # (lane w1180: of several targets, and of the prior before a fit, too)
        if _route_queries(call, _KIND_GPR):
            member_second_there(call)  # (the matrix and the mean in slots: `_family_query`, `_prior`)
        return
    if not classifier and which == GP_QUERY_SAMPLE:
        var samples = 1
        if (call[].flags & MEMBER_FIT_OPTIONS) != 0 and call[].params != 0 and call[].param_count >= 1:
            samples = Int(_F64P(unsafe_from_address=call[].params)[unsafe_offset=0])
        call[].dst.rows = q
        call[].out_cols = samples * targets
        if targets > 1 and samples > 0:
            call[].dst.steps = samples
        if samples > 0 and _route_queries(call, _KIND_GPR):
            member_second_there(call)  # (the draws in a slot: a query's one output)
        return
    raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Gp member sizes no family query " + String(which))


def _gp_member(operation: Int, address: Int) raises -> Int:
    """FOLDS (lane vdf-scope-gp): MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE on a
    GPU route whose every operation of the kind reads THE FOLD X WORD
    (`_route_fold`), and `_fold_op` for an operation with a row index there.
    Everything else is `_gp_member_whole`."""
    var call = _Call(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        call[].reads = MEMBER_READS_Y_COLUMNS | MEMBER_READS_STD | MEMBER_READS_UNFITTED
        var bits = _gp_member_whole(operation, address)
        var kind = _asked_kind(call)
        if not gp_spec_is_state(kind) and _route_fold(call, kind):  # a kernel specification reads no fold
            # (lane w833) and a hand-off X, the same word: `MemberHanded` in the ABI entry
            # and a hand-off dst (lane w1041: `_dst_open`)
            bits |= MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE | MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_DST_PREDICT
            bits |= MEMBER_DEVICE_X_FIT  # (lane w1132: `_fit_handed`)
            if kind == _KIND_GPC or (kind == _KIND_GPR and (call[].route.flags & GP_CAP_POINTER) == GP_CAP_POINTER):
                bits |= MEMBER_DEVICE_Y_FIT  # (lane w1132c: the class codes, or the targets `_fit` keeps a copy of)
            bits |= _codes_left(call)
        elif not gp_spec_is_state(kind) and call[].state != 0 and _route_queries(call, kind):
            # a chi2 kernel, whose rows' sign is tested in the slot (`_rows_admitted`), and a one-vs-one classifier, whose
            # pairs' rows are taken there (`_pairs_fit`): no fold's row index, but a whole hand-off X, their fits' too
            bits |= MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_DST_PREDICT | MEMBER_DEVICE_X_FIT | _codes_left(call)
            if kind == _KIND_GPC or (call[].route.flags & GP_CAP_POINTER) == GP_CAP_POINTER:
                bits |= MEMBER_DEVICE_Y_FIT  # (a one-vs-one fit takes its pairs' rows by codes that lie there: `_pair_fit_there`)
        if kind == _KIND_GPR and call[].state != 0 and (bits & MEMBER_DEVICE_X_PREDICT) != 0:
            bits |= MEMBER_DEVICE_X_QUERY  # (predict's covariance and sample_y's draws: `_family_query`)
        # MEMBER_GIL_FREE (THE GIL RULE, core/member_abi.mojo; lane lock-device, 2026-12-09; was none): every
        # process-wide state the GP kinds reach has its own lock: the store (lock word), the resident fits
        # (gaussian_process/gp_resident_store.mojo: core FittedResidentStore, lock word + leases), the arena cache
        # (lock), the Cholesky stage (cholesky/estimator.mojo CHOL_STAGE, lock word), the API tables and the image's
        # context (published once; used under the device-work lock). The old door's "GIL held" phases copied the
        # caller's own arrays (GP_CHOL_LOAD into a heap owner of the call), never a shared store. A kernel
        # specification's queries reach the same store and provider alone (lane w737).
        if bits != 0:
            bits |= MEMBER_GIL_FREE
        return bits
    if (call[].row_index.rows > 0 and call[].column_index.rows == 0 and call[].route.device == DEVICE_GPU
            and call[].state != 0 and (operation == MEMBER_OP_FIT or operation == MEMBER_OP_PREDICT
            or operation == MEMBER_OP_PREDICT_STD or operation == MEMBER_OP_PREDICT_PROBA)):
        _fold_op(_Slot(unsafe_from_address=_STORE.lookup(call[].state)), call, operation, address)
        return 0
    if operation == MEMBER_OP_FIT and call[].x.data < 0:
        _fit_handed(_STORE.state(call[].state), call, address)
        return 0
    return _gp_member_whole(operation, address)


def _fit_handed(slot: _Slot, call: _Call, address: Int) raises:
    """FIT on rows in a caller's hand-off slot (`call.x` its word, `MemberHanded`; lane w1132): the rows are copied device to
    device into a slot of the state's own, X_train_ from then on, as a fold's is (`_fold_op`), and the provider's entries
    read that slot and test it. The next fit, import or free frees it. Before, the rows came home for the fit and went up
    again at it and at the first query. Once per such fit."""
    if not _route_queries(call, Int(slot[].params[0])):
        var est = String(_GPC) if _gpc(slot) else String(_GPR)
        raise Error("TypeError: a " + est + " member's fit reads host rows on this route")
    var given = call[].x
    var own = MemberLeft(member_handoff_copy(call[].route, given))
    var word = member_x_word(own.slot.view())
    call[].x = MemberMatrix(word, given.rows, given.cols)  # (the ABI entry's `close` puts the caller's view back)
    _ = _gp_member_whole(MEMBER_OP_FIT, address)
    if slot[].fitted and slot[].x_fit == word:
        slot[].x_slot = own.slot.slot
        slot[].x_store = own.slot.store
        own.slot.slot = -1  # (the state's from here: this value's end frees nothing)
    _ = own.slot.given()  # the slot is read up to here


def _asked_kind(call: _Call) -> Int:
    """The kind a capability question is about: the live state's, else the
    NEW words', else -1 (the family union: both kinds must read folds)."""
    try:
        if call[].state != 0:
            return Int(_Slot(unsafe_from_address=_STORE.lookup(call[].state))[].params[0])
        if call[].params and call[].param_count >= 1:
            return Int(_F64P(unsafe_from_address=call[].params)[unsafe_offset=0])
    except:
        pass
    return -1


def _asked_chi2(call: _Call) -> Bool:
    """The live state's kernel, or the NEW words', reads nonnegative rows only (lane w737): its rows are taken on the
    host, where `_rows_admitted` tests them, never as a device fold slot."""
    try:
        if call[].state != 0:
            return _estimator_chi2(_Slot(unsafe_from_address=_STORE.lookup(call[].state)))
        var count = call[].param_count
        if call[].params and count > _HEADER:
            var words = _F64P(unsafe_from_address=call[].params)
            var nodes = Int(words[unsafe_offset=8])
            if nodes < 1 or count < _HEADER + 2 * nodes:
                return False
            for i in range(nodes):  # small-loop(the kernel's nodes)
                if Int(words[unsafe_offset=_HEADER + i]) == GP_K_PAIRWISE and words[unsafe_offset=_HEADER + nodes + i] >= Float64(PK_CHI2):
                    return True
    except:
        pass
    return False


def _asked_pairs(call: _Call) -> Bool:
    """The live state, or the NEW words, are a classifier's with multi_class='one_vs_one' (lane w849): its fit takes
    each class pair's rows itself, so the caller takes a fold's."""
    try:
        if call[].state != 0:
            var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
            return _gpc(slot) and slot[].params[7] != 0.0
        if call[].params and call[].param_count > _HEADER:
            var words = _F64P(unsafe_from_address=call[].params)
            return Int(words[unsafe_offset=0]) == _KIND_GPC and words[unsafe_offset=7] != 0.0
    except:
        pass
    return False


def _estimator_chi2(slot: _Slot) -> Bool:
    ref words = slot[].params
    return len(words) >= _HEADER and _table_reads_chi2(words, _HEADER, Int(words[8]))


def _rows_admitted(slot: _Slot, call: _Call) raises:
    """An estimator's X under a PairwiseKernel of a chi2 metric (lane w737): refused on a negative value, as
    scikit-learn's additive_chi2_kernel refuses it. For every other kernel a look at its few nodes, once per call."""
    if not _estimator_chi2(slot) or not call[].x.given():
        return
    if call[].x.home == MEMBER_HOME_DEVICE:
        raise Error("TypeError: a PairwiseKernel of metric 'chi2' or 'additive_chi2' reads X as host rows")
    if call[].x.data < 0:
        # a hand-off slot (lane w833): the same test there; a word that is not finite is the entry's own refusal
        var rows = member_word_view(call[].x.data, call[].x.rows, call[].x.cols)
        if member_handoff_marks(call[].route, rows) == HANDED_NEGATIVE:
            raise Error("ValueError: X contains negative values.")
        return
    _dense(call[].x, MEMBER_F32, "X")
    _chi2_rows(call[].x.data, call[].x.rows * call[].x.cols, "X")


def _route_fold(call: _Call, kind: Int) -> Bool:
    """A GPU route where every operation of `kind` reads a device fold slot,
    and whose image ships the x_prep family store. Every GPU image's fits
    read THE FOLD X WORD: the pointer fit (GP_CAP_POINTER), the device
    optimizer, the one-vs-rest fit (GP_CAP_OVR) and, since lane vdf-tail-a,
    the list fits of the `fast` routes (gaussian_process/estimator.mojo
    `_x_device`: `gpr_fit_host`, `gpc_fit_binary_host`). The regressor's
    queries are the resident ones (GP_CAP_RESIDENT); the classifier's are
    the one-vs-rest query or the list query per column, which read the word
    too. A host route answers no fold: the caller takes the fold's rows
    itself. Asked with the capabilities, once per member class."""
    return not _asked_chi2(call) and not _asked_pairs(call) and _route_queries(call, kind)


def _route_queries(call: _Call, kind: Int) -> Bool:
    """`_route_fold` for the queries alone: a chi2 kernel's too, whose test of a slot's rows is `_rows_admitted`'s."""
    if call[].route.device != DEVICE_GPU:
        return False
    var caps = call[].route.flags
    var regressor = (caps & GP_CAP_RESIDENT) == GP_CAP_RESIDENT
    var classifier = (caps & GP_CAP_OVR) == 0 or (caps & GP_CAP_RESIDENT) == GP_CAP_RESIDENT
    var ready = classifier if kind == _KIND_GPC else (regressor if kind == _KIND_GPR else (regressor and classifier))
    return ready and member_fold_store_ready(call)


def _fold_op(slot: _Slot, call: _Call, operation: Int, address: Int) raises:
    """An operation over the rows `call.row_index` of the WHOLE host X
    (core/member_fold_x.mojo): X resident in the caller's scope, the fold's
    rows taken ON THE DEVICE into a fold slot, and the provider's entries
    handed its word (THE FOLD X WORD): the pointer fit, the device optimizer
    and the one-vs-rest fit copy it on the device and test it finite there
    (gaussian_process/gpc_ovr.mojo `gp_fold_x_refuse`); the resident queries
    read it through DeviceQueryX. A FIT keeps the slot as X_train_
    (`x_slot`): the resident lease uploads it on the device
    (core/fitted_resident_store.mojo), an export reads it once
    (`_x_train_words`), the next fit, import or free frees it. The targets
    are taken bitwise through the index on the host (n words: the
    regressor's y_train_ is then owned by the state; the classifier's codes
    become its own 0 / 1 targets). Views restored before this returns or
    raises."""
    var classifier = _gpc(slot)
    var est = String(_GPC) if classifier else String(_GPR)
    if not _route_fold(call, Int(slot[].params[0])):
        raise Error("TypeError: a " + est + " member reads a row index only on a GPU route with the device fit, "
                    + "the resident queries and the x_prep store")
    var x = call[].x
    var y = call[].y
    var index = call[].row_index
    var fold = MemberFoldX()
    var fold_y = List[Float32]()
    var fold_codes = List[UInt64]()
    var failure = String("")
    try:
        member_fold_x_open(call, fold, est)
        call[].x = MemberMatrix(fold.word(), fold.rows, fold.cols)
        if operation == MEMBER_OP_FIT:
            if y.rows != x.rows or y.cols < 1 or (classifier and y.cols != 1):
                raise Error(est + ": y has " + String(y.rows * y.cols) + " entries, X has " + String(x.rows)
                            + " rows")
            if classifier:
                _dense(y, MEMBER_I32, "y (the class codes)")
                call[].y = member_fold_take_into(y, fold, fold_codes)
            else:
                _dense(y, MEMBER_F32, "y")
                fold_y = List[Float32](unsafe_uninit_length=fold.rows * y.cols)
                member_fold_take_f32(y.data, fold.index, fold.rows, y.cols, Int(fold_y.unsafe_ptr()))
                call[].y = MemberMatrix(Int(fold_y.unsafe_ptr()), fold.rows, y.cols)
        call[].row_index = MemberMatrix()
        _ = _gp_member_whole(operation, address)
        if operation == MEMBER_OP_FIT and slot[].fitted and slot[].x_fit == fold.word():
            # THE STATE KEEPS THE FOLD SLOT AS X_train_ (freed by `_drop_device`).
            slot[].x_slot = fold.slot
            slot[].x_store = fold.store
            fold.slot = -1
            if not classifier and slot[].y_fit == Int(fold_y.unsafe_ptr()):
                # y_train_ without normalize_y: the fold's taken words, now the state's.
                swap(slot[].y_owned, fold_y)
                slot[].y_fit = Int(slot[].y_owned.unsafe_ptr())
    except error:
        failure = String(error)
    call[].x = x
    call[].y = y
    call[].row_index = index
    member_fold_x_finish(fold, est, failure^)
    _ = fold_y^
    _ = fold_codes^


def _tanimoto_only(slot: _Slot) -> Bool:
    """lane doors-data P7 (the deleted door gp_fp_words_unpack.mojo `_gp_tanimoto_only`): the state's kernel has a
    Tanimoto leaf and no other feature-reading leaf (only constants, white noise, sums and products beside it). A walk
    of the kernel's postfix nodes (model structure, a handful), once per call that asks."""
    var tanimoto = False
    for i in range(len(slot[].base.kinds)):  # driver-loop: over the kernel tree's nodes (model structure)
        var k = Int(slot[].base.kinds[i])
        if k == GP_K_TANIMOTO:
            tanimoto = True
        elif k != GP_K_CONST and k != GP_K_WHITE and k != GP_K_SUM and k != GP_K_PROD and k != GP_K_POW:
            return False
    return tanimoto


#: The largest unpacked fingerprint X in bytes (core/fn_entry_kit.mojo FN_FIELD_MAX_BYTES: 2^47, past any memory a call
#: can hold); a larger one is refused in words (audit doors-data E)
comptime _FP_MAX_BYTES = 140737488355328


def _fp_word_item(dtype: Int) -> Int:
    """Bytes of one integer / bool word the GP member admits for fingerprints (0: a dtype the core casts itself)."""
    if dtype < MEMBER_U8:
        return 0  # float32 / float64 / int32 / int64 (codes 0 .. 3): one compare (audit doors-data E)
    if dtype == MEMBER_U8 or dtype == MEMBER_I8 or dtype == MEMBER_BOOL:
        return 1
    if dtype == MEMBER_U16 or dtype == MEMBER_I16:
        return 2
    if dtype == MEMBER_U32:
        return 4
    if dtype == MEMBER_U64:
        return 8
    return 0


def _fp_words_in(slot: _Slot, call: _Call, fit: Bool) raises -> Bool:
    """lane doors-data P7 (the deleted door gp_fp_words_unpack.mojo `gp_fp_words_source`): an X of integer or bool
    WORDS (taken by pointer by the C entry for a Tanimoto-only kernel: MEMBER_X_FP_WORDS) as the float32 rows the
    member reads, into the slot's own buffer (`fp_fit` / `fp_query`), `call.x` pointed at it (the caller restores its
    view after the operation). UNSIGNED words under a Tanimoto-only kernel are packed bits: one 0 / 1 column per bit,
    byte b of a row its columns 8 b .. 8 b + 7, most significant bit first (gaussian_process/gp_fp_words_run.mojo
    `gp_fp_unpack_bits`, one parallel pass); signed words, bools and any other kernel read them as counts (one
    conversion over row tasks). False (nothing done) for every float X: one compare."""
    var x = call[].x
    var dtype = x.dtype & 255
    var item = _fp_word_item(dtype)
    if item == 0 or not x.given() or x.home == MEMBER_HOME_DEVICE or call[].row_index.rows > 0:
        return False
    if (x.dtype & ~255) != 0 or (x.rows > 1 and x.stride != x.cols) or x.offset != 0:
        raise Error("TypeError: a Gp member reads fingerprint words as a dense row-major host view")
    var n = x.rows
    var unsigned = dtype == MEMBER_U8 or dtype == MEMBER_U16 or dtype == MEMBER_U32 or dtype == MEMBER_U64
    var bits = unsigned and _tanimoto_only(slot)
    var cols = x.cols * item * 8 if bits else x.cols
    # audit doors-data E: the unpacked rows are n x (bits) float32 words; a size no allocation can hold is refused in
    # words before the allocation (the bound is core/fn_entry_kit.mojo FN_FIELD_MAX_BYTES, 2^47 bytes: past any
    # memory a call can hold), never an abort inside it
    if n > 0 and cols > 0 and n > _FP_MAX_BYTES // (cols * 4):
        raise Error("MemoryError: mojolearn core: a fingerprint X of " + String(n) + " rows x " + String(cols)
            + " columns of float32 cannot be allocated")
    var held = List[Float32](unsafe_uninit_length=max(n * cols, 1))  # every word written below
    if n > 0 and cols > 0:
        if bits:
            gp_fp_unpack_bits(x.data, n, x.cols * item, Int(held.unsafe_ptr()))
        else:
            member_convert(x.data, dtype, x.cols, Int(held.unsafe_ptr()), MEMBER_F32, n, x.cols, False)
    var view = MemberMatrix(Int(held.unsafe_ptr()), n, cols, MEMBER_F32)
    if fit:
        slot[].fp_fit = held^
    else:
        slot[].fp_query = held^
    call[].x = view
    return True


def _gp_member_whole(operation: Int, address: Int) raises -> Int:
    var call = _Call(unsafe_from_address=address)
    # lane doors-data P7: fingerprint words read by a FIT or a query of a live GP (not a kernel specification) are
    # admitted first (`_fp_words_in`), the caller's view restored after; one compare for every other call
    if (call[].state != 0 and call[].x.given() and _fp_word_item(call[].x.dtype & 255) != 0 and (
            operation == MEMBER_OP_FIT or operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_PREDICT_STD
            or operation == MEMBER_OP_PREDICT_PROBA)):
        var fp_slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
        if not _spec(fp_slot):
            var saved = call[].x
            if _fp_words_in(fp_slot, call, operation == MEMBER_OP_FIT):
                # audit doors-data E: the caller's view restored on both edges without a `return` inside `try` /
                # `finally` (the raise edge re-raises the member's own error)
                var answer = 0
                try:
                    answer = _gp_member_body(operation, address)
                except e:
                    call[].x = saved
                    raise e^
                call[].x = saved
                return answer
    return _gp_member_body(operation, address)


def _gp_member_body(operation: Int, address: Int) raises -> Int:
    var call = _Call(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        call[].reads = MEMBER_READS_Y_COLUMNS | MEMBER_READS_STD | MEMBER_READS_UNFITTED
        if call[].state == 0:
            # Kind-exact from the NEW words when given (item 17); a kernel specification answers its queries (lane w737).
            if call[].params and call[].param_count >= 1:
                var asked = Int(_F64P(unsafe_from_address=call[].params)[unsafe_offset=0])
                if gp_spec_is_state(asked):
                    return _CAN_SPEC
                return _CAN_GPC if asked == _KIND_GPC else _CAN_GPR
            return _CAN_GPR | _CAN_GPC
        # A live state answers for its own kind.
        var held = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
        if _spec(held):
            return _CAN_SPEC
        # lane doors-data P7: a Tanimoto-only kernel takes X as fingerprint words (the C entry passes them by pointer)
        var fp_words = MEMBER_X_FP_WORDS if _tanimoto_only(held) else 0
        return (_CAN_GPC if _gpc(held) else _CAN_GPR) | fp_words
    if operation == MEMBER_OP_NEW:
        call[].state = _parse(call)
        return 0
    if operation == MEMBER_OP_OUTPUTS and call[].state == 0:
        # Without a state, from the NEW words' kind: the regressor answers
        # one column for predict and predict_std; the classifier one code
        # column for predict and `call.classes` for predict_proba.
        var kind = _KIND_GPR
        if call[].params and call[].param_count >= 1:
            kind = Int(_F64P(unsafe_from_address=call[].params)[unsafe_offset=0])
        if gp_spec_is_state(kind):
            member_unsupported(String(_SPEC_NAMES), operation)
        var classifier = kind == _KIND_GPC
        _gp_outputs(call, classifier, call[].classes)
        return 0
    if operation == MEMBER_OP_FREE:
        _release_slot(call[].state)  # the lease, the fold slot and the state's lists are freed after the store's unlock
        call[].state = 0
        return 0
    var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
    if _spec(slot):
        _spec_operation(slot, call, operation)  # a kernel specification (lane M-GP): its blocks, else refused
        return 0
    var classifier = _gpc(slot)
    if operation == MEMBER_OP_EXPORT and call[].block == MEMBER_BLOCK_NOTICES and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # FIT NOTICES, by name, either kind (the classifier's are empty).
        call[].dst = MemberMatrix(Int(slot[].notices.unsafe_ptr()), len(slot[].notices) // MEMBER_NOTICE_WORDS,
                                  MEMBER_NOTICE_WORDS, MEMBER_F64)
        return 0
    if operation == MEMBER_OP_OUTPUTS and (call[].flags & MEMBER_FAMILY_QUERY) != 0:
        # lane fix-classical (smoke 2afcec3334: "GaussianProcessRegressor.predict_cov's output is not sized by the core",
        # 4 verify lanes): a family query asked as itself by the core's sizing. One bit test for every other ask
        _gp_query_outputs(slot, call, classifier)
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        _gp_outputs(call, classifier, slot[].classes if slot[].classes > 0 else call[].classes,
            1 if classifier else _answer_targets(slot))
        if (not classifier and (call[].flags & ~MEMBER_FIT_OPTIONS) == MEMBER_OP_PREDICT_STD
                and _route_queries(call, _KIND_GPR)):
            member_second_there(call)
        if classifier and call[].flags == MEMBER_OP_PREDICT_PROBA and _proba_wide(call):
            member_second_there(call)  # (lane w1184: one output, float64, left unrounded in a slot of such words)
        return 0
    if (operation == MEMBER_OP_FIT or operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_PREDICT_STD
            or operation == MEMBER_OP_PREDICT_PROBA):
        _rows_admitted(slot, call)
    if classifier:
        if operation == MEMBER_OP_FIT:
            if _one_vs_one(slot, call[].classes):
                _pairs_fit(slot, call)
            else:
                _gpc_fit(slot, call)
        elif operation == MEMBER_OP_PREDICT and (call[].flags & MEMBER_FAMILY_QUERY) != 0:
            _gpc_family_query(slot, call)
        elif operation == MEMBER_OP_PREDICT and slot[].fitted and len(slot[].pairs) > 0:
            _pairs_query(slot, call)
        elif operation == MEMBER_OP_PREDICT:
            _gpc_query(slot, call, False)
        elif operation == MEMBER_OP_PREDICT_PROBA and slot[].fitted and len(slot[].pairs) > 0:
            # scikit-learn 1.9.1 _gpc.py predict_proba
            raise Error("ValueError: one_vs_one multi-class mode does not support predicting probability estimates. "
                        + "Use one_vs_rest mode instead.")
        elif operation == MEMBER_OP_PREDICT_PROBA:
            _gpc_query(slot, call, True)
        elif operation == MEMBER_OP_EXPORT:
            _gpc_export(slot, call)
        elif operation == MEMBER_OP_IMPORT:
            _gpc_import(slot, call)
        else:
            member_unsupported(_GPC, operation)
        return 0
    if operation == MEMBER_OP_FIT:
        _fit(slot, call)
    elif operation == MEMBER_OP_PREDICT and (call[].flags & MEMBER_FAMILY_QUERY) != 0:
        _family_query(slot, call)
    elif operation == MEMBER_OP_PREDICT:
        _query(slot, call, False)
    elif operation == MEMBER_OP_PREDICT_STD:
        _query(slot, call, True)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_GPR, operation)
    return 0


def _codes_left(call: _Call) -> Int:
    """MEMBER_DEVICE_DST_CODES of a fitted classifier whose predict is the one-vs-rest entry's (`_gpc_query`), or the vote
    of its class pairs, each such a classifier of two classes (`_pairs_query`): not that of fits with kernels of their own,
    whose columns are combined from host words."""
    try:
        var slot = _STORE.state(call[].state)
        return MEMBER_DEVICE_DST_CODES if (_gpc(slot) and slot[].fitted
                                           and (len(slot[].pairs) > 0 or len(slot[].class_kernels) == 0)
                                           and (call[].route.flags & GP_CAP_OVR) == GP_CAP_OVR) else 0
    except:
        return 0


def _dst_open(call: _Call, operation: Int, mut left: MemberHandedDst) raises:
    """THE DEVICE HAND-OFF's dst (lane w1041; core/member_handed_dst.mojo) of predict / predict_proba. On the device: a
    regressor's mean (gaussian_process/gpr_resident.mojo; the prior's zeros before a fit), the classifier's one-vs-rest
    query (gaussian_process/gpc_ovr.mojo) and, where the fits have kernels of their own, the combine of their columns
    (gaussian_process/classifier.mojo `gpc_ovr_combine_host`). In host words, uploaded once and counted: the pair of a
    two-class fit on an image without the one-vs-rest entry (`fast`), which unnorm.mojo `gpc_binary_out` makes there."""
    var slot = _STORE.state(call[].state)
    var gpc = _gpc(slot)
    if gpc and left.open_codes(call):  # (lane w1132b: predict's codes in an int32 slot, `_codes_left`)
        return
    # (a regressor's covariance and draws too, `_family_query`, and its prior's before a fit; every other query's answer is
    # host words)
    var query = (call[].flags & MEMBER_FAMILY_QUERY) != 0 and (
        gpc or (call[].block != GP_QUERY_COVARIANCE and call[].block != GP_QUERY_SAMPLE))
    left.refuse(String(_GPC) if gpc else String(_GPR), gpc and operation == MEMBER_OP_PREDICT, query)
    if gpc and slot[].members == 1 and (call[].route.flags & GP_CAP_OVR) != GP_CAP_OVR:
        left.open_host(call, MEMBER_F64)
    else:
        left.open_slot(call, gpc)  # (lane w1184: a classifier's float64 probabilities as they are, in a slot of such words)


def _proba_wide(call: _Call) -> Bool:
    """Whether this classifier leaves its probabilities in a slot of float64 words (`_dst_open`): not the pair of a two-class
    fit that is made in host words."""
    try:
        var slot = _STORE.state(call[].state)
        return slot[].members != 1 or (call[].route.flags & GP_CAP_OVR) == GP_CAP_OVR
    except:
        return False


def gp_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the Gp family (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var call = member_call_at(address)
        # (lane w1132c: predict_std reads its X in a slot as predict does, one query, and leaves both its outputs in slots,
        # whose words stand in the call here: `_gp_member`'s OUTPUTS says so, `member_second_there`)
        var stds = operation == MEMBER_OP_PREDICT_STD
        var handed = MemberHanded(call, MEMBER_OP_PREDICT if stds else operation, "GaussianProcess", True, True)
        var left = MemberHandedDst(call, operation)
        var second = MemberHandedSecond(call)
        var given = call[].dst
        var word = 0
        try:
            if stds and given.home == MEMBER_HOME_HANDOFF:
                call[].dst = MemberMatrix(member_x_word(given), given.rows, given.cols)
            if left.given:
                _dst_open(call, operation, left)
            word = _gp_member(operation, address)
            left.keep(call)
        finally:
            if stds:
                call[].dst = given
            second.close(call)
            left.close(call)
            handed.close(call)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
