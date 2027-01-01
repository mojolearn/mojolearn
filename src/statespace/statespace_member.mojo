# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STATE-SPACE FAMILY AS A MEMBER: family 47 STATESPACE (core/member_abi.mojo; lane N-SEQSS, pass 3 wave 1,
docs/plans/C_LIBRARY_PASS3_SPEC.md 5.1). One entry, `statespace_member_v2`, named directly by the C library's route
row (core/member_route_rows_p3seqss.mojo); the schema is core/schema/statespace.json.

ONE BODY. The member writes the request of statespace/request.mojo and runs it through the family's typed entry the
route names (`route.entry`: statespace/host_native_entry.mojo `statespace_host_native_v1` on the CPU column,
statespace/native_entry.mojo `statespace_native_v1` on a GPU column), operation STATESPACE_OP_RUN_WORDS: the same
RUN the Python door reaches (bindings/statespace_door.mojo `ss_run_elsewhere` / its own image), on the same words, so
the bits are the door's on every column. What the door decides in UNPACK from the Python objects (the dimensions,
pykalman's default arrays, every shape and finiteness refusal, the information prior, the structural model's flags)
is decided HERE from the NEW words, in the door's order and words (`ss_kalman_job`, `ss_nonlinear_job`,
`ss_structural_job`): the Python pass switches the door to these functions and deletes its copy (one body).

Kinds: 0 KalmanFilter, 1 ExtendedKalmanFilter, 2 UnscentedKalmanFilter, 3 UnobservedComponents.

MEMBER_OP_NEW words (core/schema/statespace.json packs them; float64 each):
  KalmanFilter (29 + data): [0] kind 0, [1] n_dim_state (0 None), [2] n_dim_obs (0 None), then eight matrix_words
    headers [given, rows, cols] at 5 (transition_matrices), 8 (observation_matrices), 11 (transition_covariance),
    14 (observation_covariance), 17 (transition_offsets), 20 (observation_offsets), 23 (initial_state_mean),
    26 (initial_state_covariance); each given array's float32 words follow word 28, two per word, in that order.
  ExtendedKalmanFilter (21 + data) / UnscentedKalmanFilter (24 + data): [0] kind 1 / 2, [1] transition_model (1
    constant velocity, 2 constant turn), [2] observation_model (1 position, 2 range and bearing), [3] dt, [4] [5]
    sensor_position, [6] square_root, headers at 7 (transition_covariance), 10 (observation_covariance), 13
    (initial_state_mean), 16 (initial_state_covariance); UKF [19] alpha, [20] beta, [21] kappa; the last two
    words the byte counts of transition_functions' and observation_functions' paths (0 None), whose bytes come first after the
    words (statespace_schema.mojo `ss_program_hook`), then the arrays' data.
  UnobservedComponents (42 + data): [0] kind 3, [1] level code (1-6, 10-19 a specification: `ss_structural_parts`, 20 a
    bool whose value is [2], 30 another kind), [3] trend, [4] seasonal's value, [5] seasonal's form (0 None, 1 int, 2
    bool / float, 3 another kind), [6] irregular, [7] stochastic_level, [8] stochastic_trend, [9] the frequency seasonals'
    count, [10] autoregressive, [11] autoregressive not an int, [12] cycle, [13] stochastic_seasonal, [14] the count of
    stochastic_freq_seasonal, [15] stochastic_cycle, [16] damped_cycle, [17] cycle_period_bounds given, [18] mle_regression,
    [19] use_exact_diffuse, [20] stochastic_freq_seasonal's bits, [21] [22] the bounds, [23 ..] each frequency seasonal's
    period and harmonics (statespace_schema.mojo's hooks write 9, 14, 17 and 20 on), [39] exog's header, whose float32 data
    follow the words. A switch word is 0 / 1, or 2 for a value that is not a bool.

THE CALLS. KalmanFilter: MEMBER_OP_PREDICT with MEMBER_FAMILY_QUERY, `call.block` 0 filter, 1 smooth, 2
loglikelihood, 3 filter_information (its option words, MEMBER_FIT_OPTIONS: the information matrix's header at 0, the
vector's at 3, their float32 data after word 5, the vector's first), 4 filter_update (no X; its nine arrays in option
words: `ss_update_model`; the answer the one step's mean and covariance). ExtendedKalmanFilter / UnscentedKalmanFilter:
queries 0 filter and 2 loglikelihood. X (dense host float32): one filter of x.rows steps of x.cols components, or with
`x.steps` = T, x.rows filters of T steps of x.cols / T components; NaN marks a missing observation. The outputs are
kept in the state and read by the core's RESULT (core/member_host_door.mojo `member_host_call`). UnobservedComponents:
MEMBER_OP_FIT with no X; the series is the core's aux lending of endog (MEMBER_SEEDS_LENT, `call.y`: rows x cols;
1 x nobs or nobs x 1 one series, else n_series x nobs); option words (MEMBER_FIT_OPTIONS) [0] maxiter, [6..8]
start_params' header, [9] method, [10] transformed, [11] cov_type, start_params' data after word 11 ([1..5] the return_* keywords below). Its
MEMBER_OP_PREDICT, no X: predict(start, end, dynamic, information_set) (plain) and forecast(steps)
(MEMBER_FAMILY_QUERY block 1), dst series x steps float32 (the section "UnobservedComponents' predict and forecast").

Blocks (MEMBER_OP_EXPORT, by name; float32 unless said): the filters: FAMILY (n_filters * T) x n means / information
vectors, FAMILY+1 (n_filters * T) x n^2 covariances / information matrices, FAMILY+2 n_filters x 1 log-likelihoods;
the structural fit: FAMILY n_series x k parameters, FAMILY+1 1 x k float64 name codes (statespace/uc_spec.mojo
UC_NAME_*), FAMILY+2 n_series x 4 (llf, aic, bic, nobs_effective), FAMILY+3 n_series x 2 (iterations, converged),
FAMILY+4 (n_series * states) x nobs smoothed states, FAMILY+5 (n_series * states^2) x nobs their covariances,
FAMILY+6 n_series x nobs one-step-ahead predictions, FAMILY+20 n_series x nobs the series fitted, FAMILY+21 the model's
words, FAMILY+22 its regressors, FAMILY+23 param_names as text, FAMILY+24 (n_series * k) x k the covariance of the parameters
and FAMILY+25 n_series x k their standard errors (a fit with cov_type alone),
SCALARS float64 [n_series, nobs, k, states, one series (1 / 0), regressors]. A call's blocks hold its last results.
THE INTERMEDIATE RESULTS (task T10, 2026-12-22; statsmodels' names): a filter's call keywords return_innovations,
return_gain, return_loglik_terms, return_predicted (option words 0 .. 3) ask forecasts_error, forecasts_error_cov,
kalman_gain, predicted_state, predicted_state_cov and llf_obs, kept as FAMILY+3 .. FAMILY+8 (`_x_filter_view`);
UnobservedComponents.fit's same keywords (option words 1 .. 4) and return_smoothed_disturbance (5) keep them and
smoothed_state_disturbance as FAMILY+7 .. FAMILY+13 (`_x_uc_view`; resid reads FAMILY+7). Not asked: the request's
addresses stay 0 and RUN stores, copies and downloads nothing more than before.
A fitted UnobservedComponents walks BY INDEX (SCALARS, FAMILY .. FAMILY+6, FAMILY+20, FAMILY+21, with regressors FAMILY+22) and IMPORTs it back (lane w19-core:
the core's state blob, pickling and fitted clones); the filters have no fit and no import.

PARALLEL PLAN: the filters (series) are the independent units; RUN deals them over the host's cores (statespace/host.mojo
`ss_run_host`, SS_HOST_TASKS) or one device thread each (statespace/device.mojo). The member adds per call: the request
words, one scan of X for an infinity and one of each given array for finiteness (core/host_finite_scan.mojo, split
over the cores), K-sized PACK copies of the structural fit's extra words. A single filter's recursion is serial by
nature (each step reads the previous one). SERIAL BY NATURE here: the store's bookkeeping.

THE STATE STORE: a process-wide store of fixed chunks (the core/manifold_member.mojo form), one slot by name, so two
binaries that compile this file share it. LIFETIME: nothing points into a caller's buffer after a call (the aux endog
is the record's own copy, read during the fit only). THE GIL: MEMBER_GIL_FREE (the RUN entries are the ones the door
calls with the GIL released; the store has its own lock).
"""
from core.abi.abi_reads import MEMBER_READS_RESULT_THERE, MEMBER_READS_UNFITTED
from std.math import nan
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_EXPORT, MEMBER_GIL_FREE,
    MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_FAMILY_QUERY, MEMBER_FIT_OPTIONS, member_call_from_spans,
    member_unsupported,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.abi.abi_nested import MEMBER_SEEDS_LENT
from core.abi.abi_layouts import MEMBER_STEPS_RANK4_BASE, MEMBER_STEPS_RANK4_SPAN
# lane w19-core: UnobservedComponents' state walk (export by index, import) through the walk's common part
from core.abi.abi_core import MEMBER_OP_IMPORT, MEMBER_CAN_IMPORT, MEMBER_IMPORT_DONE, MEMBER_BLOCK_BY_INDEX
from core.abi.abi_residency import MEMBER_DEVICE_X_PREDICT, MEMBER_DEVICE_X_QUERY
from core.io.io_enter import MemberHanded
from core.io.io_tests import member_handoff_infinite
from core.io.io_core import member_handoff_route, member_word_view
# lane w1180: a filter's answers left in slots (`_leave_there`)
from core.io.io_core import MemberHandoff, member_handoff_new, member_handoff_read, member_x_word
from core.abi.abi_core import MEMBER_HOME_HANDOFF
from core.member_predict_dst import MemberLeft
from std.memory import ArcPointer
from core.member_predict_dst import member_call_at
from core.member_walk import walk_name, walk_take_f32, walk_take_f64, walk_take_scalars
from core.entry_table import entry_ref_call
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from core.settings_path_words import SETTINGS_IMPORT_CONTENT_BLOCK
from core.sha256 import Sha256
from core.cluster_member_words import (
    member_words_take_f32, member_words_f32_slots, member_words_take_text, member_words_byte_slots,
)
from core.member_lent import member_matrix_slots, member_matrix_take_f32  # lane LENT: a lent model matrix
from core.host_finite_scan import host_any_inf_f32, host_all_finite_f32
from core.tensor_view import shape_text
from statespace.native_abi import STATESPACE_OP_RUN_WORDS
from statespace.request import (
    KalmanRequest, SS_OP_FILTER, SS_OP_SMOOTH, SS_OP_LOGLIK, SS_OP_INFO, SS_OP_UC_FIT, SS_OP_UC_FORECAST,
    SS_OP_UC_PREDICT, SS_OP_UC_COV, SS_UCP_FILTERED, SS_UCP_SMOOTHED, SS_UCP_DYNAMIC, SS_UCP_DYNAMIC_FILTERED,
    SS_UCP_PREDICTED, SS_UCP_SIGNAL, SS_KIND_LINEAR, SS_KIND_EKF,
    SS_KIND_UKF, SS_KIND_UC, SS_TM_CV, SS_OM_POS, SS_TM_USER, SS_OM_USER, SS_MAX_DIM, ss_bucket, ss_request_words,
    ss_user_words, f32_bits,
    SS_UCM_LBFGS, UCS_N, UCS_KV, UCS_KX, UCS_CYC, UCS_DAMP, UCS_P, UCS_XS, UCS_LO, UCS_HI, UCS_ND, UCS_RANK, UCS_NQ,
)
from statespace.arith import sadd, ssub, smul, sdiv, ssqrt, sexp
from statespace.uc_spec import (
    UcParts, uc_spec_words, uc_name, uc_centre_columns, uc_columns, uc_rank, uc_spec_whole,
)
from statespace.statespace_schema import (
    UC_WORD_FREQ, UC_WORD_FREQ_NOISE, UC_WORD_BOUNDS, UC_WORD_FREQ_BITS, UC_WORD_SHORTEST, UC_WORD_LONGEST, UC_WORD_FREQ_PAIRS,
)
from statespace.structural import UC_EXTRA
from statespace.structural_cov import SS_UCC_NONE
from core.host_parallel import host_parallelize
from usermodel.lower import um_lower_file, um_plan_header
from usermodel.words import UH_NIN, uh_in_size, UH_OUTN, UH_SLOTS
from core.host_predict_threads import host_list_ptr
from core.member_dtypes import MEMBER_U8

comptime SS_MEMBER_KALMAN = 0
comptime SS_MEMBER_EKF = 1
comptime SS_MEMBER_UKF = 2
comptime SS_MEMBER_UC = 3

#: the queries of MEMBER_OP_PREDICT (core/schema/statespace.json "query")
comptime SS_QUERY_FILTER = 0
comptime SS_QUERY_SMOOTH = 1
comptime SS_QUERY_LOGLIK = 2
comptime SS_QUERY_INFO = 3
#: KalmanFilter.filter_update (pykalman's): one step from a filtered state (`ss_update_model`)
comptime SS_QUERY_UPDATE = 4
#: filter_update's nine arrays, each a matrix_words header of three option words (filtered_state_mean's at 24, the other
#: eight in the signature's order from 0); their data follow the headers in the signature's order (`ss_update_model`,
#: core/schema/statespace.json filter_update)
comptime SS_UPDATE_ARRAYS = 9

#: the estimator words before the matrices' data, per kind (core/schema/statespace.json "words")
comptime SS_WORDS_KALMAN = 29
comptime SS_WORDS_EKF = 21
comptime SS_WORDS_UKF = 24
comptime SS_WORDS_UC = 42
#: UnobservedComponents' exog header, after its frequency seasonals' pairs (statespace_schema.mojo UC_WORD_*)
comptime SS_UC_EXOG_HEAD = 39

comptime SS_BLOCK_MEAN = MEMBER_BLOCK_FAMILY       # filter means / UC variances
comptime SS_BLOCK_COV = MEMBER_BLOCK_FAMILY + 1    # filter covariances / UC name codes (float64)
comptime SS_BLOCK_LL = MEMBER_BLOCK_FAMILY + 2     # log-likelihoods / UC llf, aic, bic, nobs_effective
comptime SS_BLOCK_RET = MEMBER_BLOCK_FAMILY + 3    # UC iterations, converged
comptime SS_BLOCK_STATE = MEMBER_BLOCK_FAMILY + 4  # UC smoothed states
comptime SS_BLOCK_SCOV = MEMBER_BLOCK_FAMILY + 5   # UC smoothed state covariances
comptime SS_BLOCK_PRED = MEMBER_BLOCK_FAMILY + 6   # UC one-step-ahead predictions (n_series x nobs)
comptime SS_BLOCK_ENDOG = MEMBER_BLOCK_FAMILY + 20  # UC the series fitted (n_series x nobs): predict filters it again
comptime SS_BLOCK_SPEC = MEMBER_BLOCK_FAMILY + 21   # UC the fitted model's words (1 x their count)
comptime SS_BLOCK_EXOG = MEMBER_BLOCK_FAMILY + 22   # UC its regressors as given (n_series * nobs x columns), when it has any
comptime SS_BLOCK_NAMES = MEMBER_BLOCK_FAMILY + 23  # UC param_names, by name only: each name's bytes and a 0 (MEMBER_U8)
comptime SS_BLOCK_PAR_COV = MEMBER_BLOCK_FAMILY + 24  # UC the parameters' covariance (n_series * k x k), with cov_type
comptime SS_BLOCK_PAR_SE = MEMBER_BLOCK_FAMILY + 25   # UC their standard errors (n_series x k), with cov_type
# THE INTERMEDIATE RESULTS (task T10, statsmodels' names; core/schema/statespace.json): the filters' RESULT fields
# FAMILY+3 .. FAMILY+8 (the filter call's keywords), the structural fit's attributes FAMILY+7 .. FAMILY+13 (its fit
# keywords). The offsets of the seven quantities, in this order, from each first block:
comptime SS_XB_INNOV = 0   # forecasts_error (also UnobservedComponents' resid)
comptime SS_XB_SCOV = 1    # forecasts_error_cov
comptime SS_XB_GAIN = 2    # kalman_gain
comptime SS_XB_PMEAN = 3   # predicted_state
comptime SS_XB_PCOV = 4    # predicted_state_cov
comptime SS_XB_LLT = 5     # llf_obs
comptime SS_XB_SDIST = 6   # smoothed_state_disturbance (UnobservedComponents only)
# the places of a filter's answers in `StatespaceMemberSlot.left` (SS_BLOCK_MEAN, _COV, _LL less the first, then the
# intermediate results in their order)
comptime SS_LEFT_MEAN = 0
comptime SS_LEFT_COV = 1
comptime SS_LEFT_LL = 2
comptime SS_LEFT_X = 3
comptime SS_LEFT_COUNT = SS_LEFT_X + SS_XB_LLT + 1
#: the FIRST block of each kind's asked results (a range base, not one block: a filter has no UC blocks, but one
#: member holds both kinds, so the two ranges do not overlap: tools/ops/check_hand_numbers.py)
comptime SS_XFIRST_FILTER = MEMBER_BLOCK_FAMILY + 14  # (its own range, FAMILY+14 .. +19: no code of UnobservedComponents)
comptime SS_XFIRST_UC = MEMBER_BLOCK_FAMILY + 7
#: the keywords' option words (MEMBER_FIT_OPTIONS): a filter's call [0] return_innovations, [1] return_gain,
#: [2] return_loglik_terms, [3] return_predicted; UnobservedComponents.fit [1] .. [4] the same and [5]
#: return_smoothed_disturbance (its [0] is maxiter, its start_params' header at [6] .. [8], the data after SS_OPT_UC_WORDS words)
comptime SS_OPT_X_FILTER = 0
comptime SS_OPT_X_UC = 1
comptime SS_OPT_UC_START = 6
#: the fit's optimizer, and the fit's option words, after which start_params' data are
comptime SS_OPT_UC_METHOD = 9
comptime SS_OPT_UC_TRANSFORMED = 10
#: cov_type's kind (statespace/structural_cov.mojo SS_UCC_*)
comptime SS_OPT_UC_COV = 11
comptime SS_OPT_UC_WORDS = 12
#: predict's option words past start, end and end given: dynamic given, its step after start, information_set
comptime SS_OPT_UC_DYNAMIC = 3
comptime SS_OPT_UC_DYNAMIC_AT = 4
comptime SS_OPT_UC_INFORMATION = 5
#: information_set's words: the state predicted before each observation, then SS_UCP_FILTERED and SS_UCP_SMOOTHED
comptime SS_UC_PREDICTED = 0
#: the asked results of a call (SsMemberJob.x_asked, StatespaceMemberSlot.x_asked)
comptime SS_ASK_INNOV = 1
comptime SS_ASK_GAIN = 2
comptime SS_ASK_LLT = 4
comptime SS_ASK_PRED = 8
comptime SS_ASK_SDIST = 16
comptime SS_SCALAR_COUNT = 6
#: the blocks of a fitted UnobservedComponents' state walk a default fit has (`_uc_walk`): SCALARS and nine fitted
#: blocks; its regressors and an intermediate result the fit was asked to keep add their blocks after them
comptime SS_UC_WALK_FITTED = 10
#: predict's and forecast's exog headers among their option words, and where the words end and its data begin
#: (their signal_only words are the ones before)
comptime SS_OPT_UC_PREDICT_SIGNAL = 6
comptime SS_OPT_UC_PREDICT_EXOG = 7
comptime SS_OPT_UC_PREDICT_WORDS = 10
comptime SS_OPT_UC_FORECAST_SIGNAL = 1
comptime SS_OPT_UC_FORECAST_EXOG = 2
comptime SS_OPT_UC_FORECAST_WORDS = 5

#: UnobservedComponents' PREDICT queries (core/schema/statespace.json): predict(start, end) and forecast(steps)
comptime SS_QUERY_UC_PREDICT = 0
comptime SS_QUERY_UC_FORECAST = 1

#: the UC optimizer (SS_UCM_LBFGS) and maxiter of a fit given no option word: the schema's defaults, statsmodels'
comptime SS_UC_MAXITER_DEFAULT = 50

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
# MEMBER_GIL_FREE (lane lock-device, 2026-12-09; was the DOOR bit): the store has its lock; the entries
# (statespace/native_entry.mojo, host_native_entry.mojo) are API tables published once; no other state is reached.
# So its C calls take no process lock.
# MEMBER_CAN_IMPORT (lane w19-core): a fitted UnobservedComponents' state walk read back (`_uc_import`)
comptime _CAPABILITIES = MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_GIL_FREE
comptime _FILTER_CAPABILITIES = MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_GIL_FREE
# MEMBER_CAN_PREDICT (2026-12-15): UnobservedComponents' predict(start, end) and forecast(steps) (`_uc_predict`)
comptime _UC_CAPABILITIES = MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_GIL_FREE
comptime _FAMILY = "StateSpace"


struct StatespaceMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var kind: Int
    var words: List[Float64]          # the estimator words (before the matrices' data)
    var mat_given: List[Int]          # per matrix header, in the schema's param order
    var mat_rows: List[Int]
    var mat_cols: List[Int]
    var mats: List[List[Float32]]     # the given arrays' float32 words (empty for None)
    var has_result: Bool
    var b0: List[Float32]             # SS_BLOCK_MEAN
    var b0_rows: Int
    var b0_cols: Int
    var b1: List[Float32]             # SS_BLOCK_COV (filters)
    var b1_rows: Int
    var b1_cols: Int
    var b2: List[Float32]             # SS_BLOCK_LL
    var b2_rows: Int
    var b2_cols: Int
    var b3: List[Float32]             # SS_BLOCK_RET (UC)
    var b4: List[Float32]             # SS_BLOCK_STATE (UC)
    var b5: List[Float32]             # SS_BLOCK_SCOV (UC)
    var b4_rows: Int
    var b5_rows: Int
    var b_cols_uc: Int                # nobs (UC smoothed blocks' columns)
    # lane doors-data D2: the last filter call's X was one filter (rank 1 or 2) and its steps T: how `_export` shapes
    # the RESULT fields (pykalman's shapes)
    var b_single: Bool
    var b_nt: Int
    var names: List[Float64]          # UC name codes
    var scalars: List[Float64]
    var b6: List[Float32]             # SS_BLOCK_PRED (UC): the one-step-ahead predictions, n_series x nobs
    # THE INTERMEDIATE RESULTS of the last call that asked them (task T10; empty when it did not): statsmodels'
    # forecasts_error, forecasts_error_cov, kalman_gain, predicted_state, predicted_state_cov, llf_obs and (the
    # structural fit) smoothed_state_disturbance, in the layout the bodies wrote (statespace/request.mojo)
    var x_innov: List[Float32]
    var x_scov: List[Float32]
    var x_gain: List[Float32]
    var x_pmean: List[Float32]
    var x_pcov: List[Float32]
    var x_llt: List[Float32]
    var x_sdist: List[Float32]
    var b_m: Int                      # the last filter call's observed components (the results' shapes)
    var x_asked: Int                  # which were asked (SS_ASK_* bits): an asked result may be empty (k_posdef 0)
    var endog: List[Float32]          # SS_BLOCK_ENDOG (UC): the series fitted, n_series x nobs
    var spec: List[Float32]           # SS_BLOCK_SPEC (UC): the fitted model's words (statespace/uc_spec.mojo)
    var regressors: List[Float32]     # SS_BLOCK_EXOG (UC): its regressors as given, n_series x nobs x columns
    var labels: List[UInt8]           # SS_BLOCK_NAMES (UC): param_names, made at its first read
    var par_cov: List[Float32]        # SS_BLOCK_PAR_COV (UC): empty for a fit without cov_type
    var par_se: List[Float32]         # SS_BLOCK_PAR_SE (UC)
    # a filter's last answers where its observations lay in a hand-off slot (lane w1180; `_leave_there`): one slot an
    # answer (SS_LEFT_*; none for one not asked), whose list above is then one word until a host reader asks (`_left_view`).
    # Empty for a call on host words
    var left: List[ArcPointer[MemberLeft]]
    # the extended and unscented filters' own models: the paths of transition_functions and observation_functions ("": None)
    var moves: String
    var sees: String
    var content: List[UInt8]  # SETTINGS_IMPORT_CONTENT_BLOCK: what stands for the two paths in the state's digest (`_programs_digest`)

    def __init__(out self):
        self.left = List[ArcPointer[MemberLeft]]()
        self.moves = String("")
        self.sees = String("")
        self.content = List[UInt8]()
        self.spec = List[Float32]()
        self.regressors = List[Float32]()
        self.labels = List[UInt8]()
        self.par_cov = List[Float32]()
        self.par_se = List[Float32]()
        self.endog = List[Float32]()
        self.kind = 0
        self.words = List[Float64]()
        self.mat_given = List[Int]()
        self.mat_rows = List[Int]()
        self.mat_cols = List[Int]()
        self.mats = List[List[Float32]]()
        self.has_result = False
        self.b0 = List[Float32]()
        self.b0_rows = 0
        self.b0_cols = 0
        self.b1 = List[Float32]()
        self.b1_rows = 0
        self.b1_cols = 0
        self.b2 = List[Float32]()
        self.b2_rows = 0
        self.b2_cols = 0
        self.b3 = List[Float32]()
        self.b4 = List[Float32]()
        self.b5 = List[Float32]()
        self.b4_rows = 0
        self.b5_rows = 0
        self.b_cols_uc = 0
        self.b_single = True
        self.b_nt = 0
        self.names = List[Float64]()
        self.scalars = List[Float64]()
        self.b6 = List[Float32]()
        self.x_innov = List[Float32]()
        self.x_scov = List[Float32]()
        self.x_gain = List[Float32]()
        self.x_pmean = List[Float32]()
        self.x_pcov = List[Float32]()
        self.x_llt = List[Float32]()
        self.x_sdist = List[Float32]()
        self.b_m = 0
        self.x_asked = 0


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# StatespaceMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same
# refusals; FREE's state is freed after the unlock). V4: the store became MemberStoreTable[StatespaceMemberSlot]
# (generation / live moved from the slot to the store's cell); name and version moved together.
# V3 (lane doors-data D2, audit doors-data: the bump the lane owed): StatespaceMemberSlot gained b_single / b_nt
# V5 (2026-12-15): StatespaceMemberSlot gained b6, UnobservedComponents' one-step-ahead predictions
# V6 (task T10, 2026-12-22): StatespaceMemberSlot gained the intermediate results (x_*) and b_m
# V7: StatespaceMemberSlot gained endog
# V8: StatespaceMemberSlot gained spec, regressors and labels
# V9 (lane w1180): StatespaceMemberSlot gained left
# V10 (lane w1289d): StatespaceMemberSlot gained par_cov and par_se
# V11 (lane S3): StatespaceMemberSlot gained moves, sees and content
comptime _STORE = MemberStore[StatespaceMemberSlot, "MojolearnStatespaceMemberStoreV11", 11, "state-space", _CHUNK, _INDEX_SPAN]
comptime _SlotPtr = MutPointer[StatespaceMemberSlot, MutUntrackedOrigin]
comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]


def _mint(var slot_value: StatespaceMemberSlot) raises -> Int:
    """A new handle holding the state the caller built (outside the store's lock)."""
    return _STORE.mint(slot_value^)


# ---------------------------------------------------------------- the NEW words


def _headers(kind: Int) -> List[Int]:
    """The matrix_words headers of `kind`, in core/schema/statespace.json's param order (the order of their data)."""
    if kind == SS_MEMBER_KALMAN:
        var k: List[Int] = [5, 8, 11, 14, 17, 20, 23, 26]
        return k^
    if kind == SS_MEMBER_EKF or kind == SS_MEMBER_UKF:
        var n: List[Int] = [7, 10, 13, 16]
        return n^
    return List[Int](length=1, fill=SS_UC_EXOG_HEAD)


def _base_words(kind: Int) -> Int:
    if kind == SS_MEMBER_KALMAN:
        return SS_WORDS_KALMAN
    if kind == SS_MEMBER_EKF:
        return SS_WORDS_EKF
    if kind == SS_MEMBER_UKF:
        return SS_WORDS_UKF
    return SS_WORDS_UC


def _programs_digest(moves: String, sees: String) -> List[UInt8]:
    """64 hex digits that name what a filter's own programs compute, wherever their files lie: the SHA-256 of the two as they
    are lowered, one behind the other. Empty where a file is not read or not lowered: the call that runs the filter refuses it in
    the lowering's words, and the state has no digest. Once a construction of a filter that is given programs."""
    var made = List[UInt8]()
    try:
        var hasher = Sha256()
        var paths: List[String] = [moves, sees]
        for k in range(2):  # small-loop(the two programs)
            if paths[k].byte_length() == 0:
                hasher.update_text(String("None"))
                continue
            var plan = um_lower_file(paths[k])
            hasher.update(Int(plan.unsafe_ptr()), 4 * len(plan))
            _ = len(plan)
        var text = hasher.hexdigest()
        made.extend(text.as_bytes())
    except:
        pass
    return made^


def _new_slot(words: _F64P, count: Int) raises -> StatespaceMemberSlot:
    """A slot from the NEW words: the estimator words and each matrix (its header, then its float32 data from the
    cursor), once per construction."""
    if count < 1:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a state-space member takes its kind word and its parameters")
    var kind = Int(words[unsafe_offset=0])
    if kind < SS_MEMBER_KALMAN or kind > SS_MEMBER_UC:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown state-space member kind " + String(kind))
    var base = _base_words(kind)
    if count < base:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a state-space member of kind " + String(kind) + " takes " + String(base)
            + " words, got " + String(count))
    var slot = StatespaceMemberSlot()
    slot.kind = kind
    slot.words = List[Float64](length=base, fill=0.0)
    for i in range(base):  # small-loop(the estimator words, once per construction)
        slot.words[i] = words[unsafe_offset=i]
    var heads = _headers(kind)
    var cursor = base
    if kind == SS_MEMBER_EKF or kind == SS_MEMBER_UKF:
        # the two programs' paths, before the arrays' data (the schema's param order)
        var moves = Int(words[unsafe_offset=base - 2])
        var sees = Int(words[unsafe_offset=base - 1])
        var second = cursor + member_words_byte_slots(moves)
        var after = second + member_words_byte_slots(sees)
        if moves < 0 or sees < 0 or after > count:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a state-space member's program paths end before their bytes")
        slot.moves = member_words_take_text(Int(words), cursor, moves)
        slot.sees = member_words_take_text(Int(words), second, sees)
        if moves > 0 or sees > 0:
            slot.content = _programs_digest(slot.moves, slot.sees)
        cursor = after
    for h in range(len(heads)):  # small-loop(the model arrays: at most eight)
        var at = heads[h]
        var given = words[unsafe_offset=at] != 0.0
        var rows = Int(words[unsafe_offset=at + 1])
        var cols = Int(words[unsafe_offset=at + 2])
        slot.mat_given.append(1 if given else 0)
        slot.mat_rows.append(rows if given else 0)
        slot.mat_cols.append(cols if given else 0)
        if given:
            var n = rows * cols
            # lane LENT (core/member_lent.mojo): a LENT matrix (given word 2.0) is one address word, converted to
            # this member's float32 form ONCE here from the caller's memory; a packed one as before
            var slots = member_matrix_slots(words[unsafe_offset=at], n)
            if rows < 0 or cols < 0 or cursor + slots > count:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a state-space member's array words end before its data")
            slot.mats.append(member_matrix_take_f32(Int(words), words[unsafe_offset=at], cursor, n))
            cursor += slots
        else:
            slot.mats.append(List[Float32]())
    return slot^


# ---------------------------------------------------------------- the job (what the door's UNPACK built)


struct SsMemberJob(Movable):
    """One call's request and every buffer it addresses, alive through RUN: the inputs made here (pykalman's
    defaults, the one-word placeholders), the outputs (kept by the state after the run) and the status words."""
    var req: KalmanRequest
    var defaults: List[List[Float32]]
    var status: List[Int32]
    var mean: List[Float32]
    var cov: List[Float32]
    var ll: List[Float32]
    var extra: List[Float32]
    var start: List[Float32]
    var pred: List[Float32]           # the structural fit's one-step-ahead predictions (n_series x nobs)
    var codes: List[Float64]          # the structural fit's name codes of its k variances
    # the asked intermediate results (task T10; empty when not asked: the request's address stays 0)
    var x_innov: List[Float32]
    var x_scov: List[Float32]
    var x_gain: List[Float32]
    var x_pmean: List[Float32]
    var x_pcov: List[Float32]
    var x_llt: List[Float32]
    var x_sdist: List[Float32]
    var m: Int
    var x_asked: Int                  # SS_ASK_* bits of the asked results
    var spec: List[Float32]           # the structural fit's words (statespace/uc_spec.mojo)
    var regressors: List[Float32]     # its regressors as given, n_series x nobs x columns (empty: none)
    var nf: Int
    var nt: Int
    var n: Int
    var left: List[ArcPointer[MemberLeft]]  # the answers' slots, for observations in one (`_leave_there`)

    def __init__(out self):
        self.left = List[ArcPointer[MemberLeft]]()
        self.req = KalmanRequest()
        self.defaults = List[List[Float32]]()
        self.status = List[Int32]()
        self.mean = List[Float32]()
        self.cov = List[Float32]()
        self.ll = List[Float32]()
        self.extra = List[Float32]()
        self.start = List[Float32]()
        self.pred = List[Float32]()
        self.codes = List[Float64]()
        self.x_innov = List[Float32]()
        self.x_scov = List[Float32]()
        self.x_gain = List[Float32]()
        self.x_pmean = List[Float32]()
        self.x_pcov = List[Float32]()
        self.x_llt = List[Float32]()
        self.x_sdist = List[Float32]()
        self.m = 0
        self.x_asked = 0
        self.spec = List[Float32]()
        self.regressors = List[Float32]()
        self.nf = 1
        self.nt = 0
        self.n = 0

    def keep(mut self, var values: List[Float32]) -> Int:
        """Keep `values` for the call and return their address (the heap words do not move with the list)."""
        var addr = Int(values.unsafe_ptr())
        self.defaults.append(values^)
        return addr

    def ask_extras(mut self, innov: Bool, gain: Bool, llt: Bool, pred: Bool, sdist: Bool, kpd: Int):
        """The asked intermediate results' outputs (task T10), sized once from the call's nf, nt, n and m (set
        before this) and given to the request; one not asked keeps its address 0, so RUN stores, copies and
        downloads nothing for it. Filled with NaN, as the structural predictions are: every asked word is written by
        the bodies, so a word they never wrote reads NaN, never a plausible value. One fill per asked output."""
        var nf = self.nf
        var nt = self.nt
        var n = self.n
        var m = self.m
        var q = nan[DType.float32]()
        if self.req.x < 0:  # (lane w1180: the answers' slots are made by `_leave_there`: one word a list here)
            nf = 0
        self.x_asked = ((SS_ASK_INNOV if innov else 0) | (SS_ASK_GAIN if gain else 0) | (SS_ASK_LLT if llt else 0)
                        | (SS_ASK_PRED if pred else 0) | (SS_ASK_SDIST if sdist else 0))
        if innov:
            # return_innovations: forecasts_error and forecasts_error_cov
            self.x_innov = List[Float32](length=max(nf * nt * m, 1), fill=q)
            self.x_scov = List[Float32](length=max(nf * nt * m * m, 1), fill=q)
            self.req.out_innov = Int(self.x_innov.unsafe_ptr())
            self.req.out_scov = Int(self.x_scov.unsafe_ptr())
        if gain:
            self.x_gain = List[Float32](length=max(nf * nt * n * m, 1), fill=q)
            self.req.out_gain = Int(self.x_gain.unsafe_ptr())
        if llt:
            self.x_llt = List[Float32](length=max(nf * nt, 1), fill=q)
            self.req.out_llt = Int(self.x_llt.unsafe_ptr())
        if pred:
            # steps 0 .. T: statsmodels' nobs + 1 predicted states
            self.x_pmean = List[Float32](length=max(nf * (nt + 1) * n, 1), fill=q)
            self.x_pcov = List[Float32](length=max(nf * (nt + 1) * n * n, 1), fill=q)
            self.req.out_pmean = Int(self.x_pmean.unsafe_ptr())
            self.req.out_pcov = Int(self.x_pcov.unsafe_ptr())
        if sdist and kpd > 0:
            self.x_sdist = List[Float32](length=max(nf * kpd * nt, 1), fill=q)
            self.req.out_sdist = Int(self.x_sdist.unsafe_ptr())


struct _Dims(Copyable, Movable):
    var nf: Int
    var nt: Int
    var m: Int
    var single: Bool

    def __init__(out self, nf: Int, nt: Int, m: Int, single: Bool):
        self.nf = nf
        self.nt = nt
        self.m = m
        self.single = single


def _method_name(query: Int) -> String:
    if query == SS_QUERY_FILTER:
        return "filter"
    if query == SS_QUERY_SMOOTH:
        return "smooth"
    if query == SS_QUERY_LOGLIK:
        return "loglikelihood"
    if query == SS_QUERY_UPDATE:
        return "filter_update"
    return "filter_information"


def _class_name(kind: Int) -> String:
    if kind == SS_MEMBER_KALMAN:
        return "KalmanFilter"
    if kind == SS_MEMBER_EKF:
        return "ExtendedKalmanFilter"
    if kind == SS_MEMBER_UKF:
        return "UnscentedKalmanFilter"
    return "UnobservedComponents"


def _axes_text(dims: List[Int]) -> String:
    """The sizes joined by ", " (no parentheses): the door's `_axes_text`."""
    var text = String("")
    for i in range(len(dims)):  # small-loop(an array's axes)
        if i > 0:
            text += ", "
        text += String(dims[i])
    return text


def ss_observations(x: MemberMatrix, who: String) raises -> _Dims:
    """X (the door's `_observations`): one filter of x.rows steps of x.cols components, or (x.steps = T) x.rows
    filters of T steps; an infinity is refused (NaN marks a missing observation). One parallel scan of X."""
    if not x.dense_host(MEMBER_F32):
        raise Error("ValueError: " + who + ": X is required")
    var nf = 1
    var nt = x.rows
    var m = x.cols
    var single = True
    if x.steps > 0:
        if x.cols % x.steps != 0:
            var shape: List[Int] = [x.rows, x.cols]
            raise Error("ValueError: " + who + ": X must have shape (n_timesteps,), (n_timesteps, n_dim_obs) or "
                        + "(n_filters, n_timesteps, n_dim_obs); got " + shape_text(shape))
        nf = x.rows
        nt = x.steps
        m = x.cols // x.steps
        single = False
    if nf < 1 or nt < 1 or m < 1:
        var shape: List[Int] = [nf, nt, m]
        raise Error("ValueError: " + who + ": X has no observations, shape " + shape_text(shape))
    if x.data >= 0 and host_any_inf_f32(_F32P(unsafe_from_address=x.data), nf * nt * m):  # (a slot's: `_there_tested`)
        raise Error(_infinity_words(who))
    return _Dims(nf, nt, m, single)


def _infinity_words(who: String) -> String:
    return ("ValueError: " + who + ": X holds an infinity (NaN marks a missing observation; infinities "
            + "are refused)")


def _there_tested(call: _CallPtr, who: String) raises:
    """`ss_observations`' test of observations in a hand-off slot (`call.x` its word), made on the device: one flag."""
    if call[].x.data < 0 and member_handoff_infinite(
            call[].route, member_word_view(call[].x.data, call[].x.rows, call[].x.cols)):
        raise Error(_infinity_words(who))


def _given_shape(rows: Int, cols: Int, vector: Bool) -> List[Int]:
    """The shape a given C array is printed with: a vector (one row) as (n,), else (rows, cols)."""
    if vector and rows == 1:
        var v: List[Int] = [cols]
        return v^
    var s: List[Int] = [rows, cols]
    return s^


def _shown_shape(rows_in: Int, cols_in: Int, want: List[Int], vector: Bool) -> List[Int]:
    """The shape a given C array is printed with, as numpy prints the array the caller meant: a vector (one row) as
    (n,); an array in the X_STEPS form whose columns are exactly one `want` array (rows > 1) as (rows, *want), the
    rank-3 (or rank-2 vector) array it carries; else (rows, cols)."""
    var words = 1
    for i in range(len(want)):  # small-loop(an array's axes)
        words *= want[i]
    if rows_in > 1 and cols_in == words and len(want) == 2 and not (rows_in == want[0] and cols_in == want[1]):
        var s: List[Int] = [rows_in, want[0], want[1]]
        return s^
    return _given_shape(rows_in, cols_in, vector)


def ss_model_array(mut job: SsMemberJob, given: Bool, rows_in: Int, cols_in: Int, values: List[Float32],
                   who: String, name: String, rows: Int, cols: Int, d: _Dims, identity: Bool,
                   lent: Bool = False) raises -> Tuple[Int, Int]:
    """A model array of logical shape (rows, cols) (cols 0: a vector of `rows`), the door's `_model`: None takes
    pykalman's default (identity or zeros) made here; a given array is SHARED by every filter (its shape; a 1 x 1
    array stands for a scalar of a one-word array) or, when X holds several filters, PER FILTER: the door's
    (n_filters, *shape) array in the X_STEPS form (C_LIBRARY_PASS3_SPEC.md 2.6, MOJOLEARN_X_STEPS: the leading axis
    as rows, the rest flattened into the columns), n_filters rows of rows * cols words. A per-filter-shaped array
    beside ONE filter is pykalman's time-varying form, refused by name in the door's words. Every given word must be
    finite. (address of its float32 words, per: 1 per filter, 0 shared) for the request. (audit-p3-n-seqss: the
    per-filter form was refused, which Python serves.)"""
    var want = List[Int]()
    want.append(rows)
    if cols > 0:
        want.append(cols)
    var words = rows * max(cols, 1)
    if not given:
        var vals = List[Float32](length=words, fill=Float32(0.0))
        if identity:
            for i in range(min(rows, cols)):  # small-loop(the identity's diagonal: at most 16)
                vals[i * cols + i] = Float32(1.0)
        return (job.keep(vals^), 0)
    var ok: Bool
    var per = 0
    if cols > 0:
        ok = (rows_in == rows and cols_in == cols) or (words == 1 and rows_in * cols_in == 1)
    else:
        ok = (rows_in == 1 and cols_in == rows) or (words == 1 and rows_in * cols_in == 1)
    if not ok and rows_in > 1 and cols_in == words:
        if d.single:
            raise Error("ValueError: " + who + ": " + name + " has shape "
                        + shape_text(_shown_shape(rows_in, cols_in, want, cols == 0))
                        + "; time-varying model arrays are not supported. Pass one array of shape " + shape_text(want)
                        + ", or per-filter arrays of shape (n_filters, " + _axes_text(want)
                        + ") with X of shape (n_filters, n_timesteps, n_dim_obs)")
        if rows_in == d.nf:
            ok = True
            per = 1
    if not ok:
        var also = String("")
        if not d.single:
            also = String(" or (") + String(d.nf) + ", " + _axes_text(want) + ")"
        raise Error("ValueError: " + who + ": " + name + " has shape "
                    + shape_text(_shown_shape(rows_in, cols_in, want, cols == 0)) + "; expected " + shape_text(want)
                    + also)
    var count = words * (d.nf if per != 0 else 1)
    if not host_all_finite_f32(_F32P(unsafe_from_address=Int(values.unsafe_ptr())), count):
        raise Error("ValueError: " + who + ": " + name + " must be finite (NaN or infinity found)")
    if lent:
        # care-series (2026-12-06): the state's own model array (`slot.mats[j]`, made once at construction and not
        # replaced during a call: one state, one thread) is read IN PLACE by the run; it was copied at every call
        return (Int(values.unsafe_ptr()), per)
    return (job.keep(values.copy()), per)


def _isqrt(value: Int) -> Int:
    """The whole square root of `value` when it is a perfect square, else -1 (value <= SS_MAX_DIM^2 words)."""
    var r = 0
    while r * r < value:  # small-loop(at most SS_MAX_DIM + 1 steps, once per given model array)
        r += 1
    return r if r * r == value else -1


def _dim_of(j: Int, given: Bool, rows: Int, cols: Int, d: _Dims, nds: Int) -> Int:
    """The state dimension a given model array carries (0 when None): the door's `_dim_of(value, 0, ...)`, the size
    of its LAST axis. A C value is rows x cols; a vector is one row; a per-filter array is in the X_STEPS form
    (`ss_model_array`), so its last axis is read from its columns: a vector's are n (shared or per filter); a square
    array's are n (shared n x n) or n * n (per filter); observation_matrices' are n (shared m x n) or m * n (per
    filter: n_filters rows). `j` is the schema's order (0 F, 1 H, 2 Q, 4 b, 6 x0, 7 P0). The one ambiguous case,
    observation_matrices with n_filters == n_dim_obs and no other array or n_dim_state fixing n, reads as shared."""
    if not given:
        return 0
    if j == 4 or j == 6:
        return cols
    if j == 1:
        if rows == d.m and (nds <= 0 or cols == nds):
            return cols
        if not d.single and rows == d.nf and d.m > 0 and cols % d.m == 0:
            return cols // d.m
        return cols
    if rows == cols or rows * cols == 1:
        return cols
    if not d.single and rows == d.nf:
        var r = _isqrt(cols)
        if r > 0:
            return r
    return cols


def _outputs(mut job: SsMemberJob, d: _Dims, n: Int):
    """The output words of the call: means and covariances, the log-likelihoods, the status words."""
    job.status = List[Int32](length=d.nf, fill=Int32(0))
    job.req.out_status = Int(job.status.unsafe_ptr())
    if job.req.op == SS_OP_LOGLIK:
        # the door's request: the log-likelihoods only (out_mean / out_cov 0)
        job.ll = List[Float32](length=d.nf, fill=Float32(0.0))
        job.req.out_ll = Int(job.ll.unsafe_ptr())
        return
    var rows = 0 if job.req.x < 0 else d.nf * d.nt  # (lane w1180: `_leave_there` makes the slots of the other)
    job.mean = List[Float32](length=max(rows * n, 1), fill=Float32(0.0))
    job.cov = List[Float32](length=max(rows * n * n, 1), fill=Float32(0.0))
    job.req.out_mean = Int(job.mean.unsafe_ptr())
    job.req.out_cov = Int(job.cov.unsafe_ptr())


def ss_kalman_job(slot: _SlotPtr, x: MemberMatrix, query: Int, options: _F64P, option_count: Int) raises -> SsMemberJob:
    """The KalmanFilter request of one call (the door's `_kf`, in its order and words): X, the dimensions, the eight
    model arrays, the information prior (filter_information), the outputs. filter_update's (`ss_update_model`): the
    filter's request over its two rows, its arrays named as that method names them."""
    var who = "KalmanFilter." + _method_name(query)
    var d = ss_observations(x, who)
    var nds = Int(slot[].words[1])
    var ndo = Int(slot[].words[2])
    # pykalman's dimensionality: the state's from the first given of the arrays that carry it (transition_matrices,
    # transition_offsets, transition_covariance, observation_matrices, initial_state_mean, initial_state_covariance:
    # schema order 0, 4, 2, 1, 6, 7), then n_dim_state, then 1
    var order: List[Int] = [0, 4, 2, 1, 6, 7]
    var n = 0
    for i in range(len(order)):  # small-loop(the six arrays that carry the state dimension)
        var j = order[i]
        var dim = _dim_of(j, slot[].mat_given[j] != 0, slot[].mat_rows[j], slot[].mat_cols[j], d, nds)
        if n == 0 and dim > 0:
            n = dim
    if n == 0:
        n = nds if nds > 0 else 1
    if nds > 0 and nds != n:
        raise Error("ValueError: " + who + ": n_dim_state=" + String(nds) + " but the model arrays have "
                    + String(n) + " states")
    var m = d.m
    if ndo > 0 and ndo != m:
        raise Error("ValueError: " + who + ": n_dim_obs=" + String(ndo) + " but X has " + String(m)
                    + " observed components")
    if n > SS_MAX_DIM or m > SS_MAX_DIM:
        raise Error("ValueError: " + who + ": at most " + String(SS_MAX_DIM) + " states and observed components "
                    + "(got " + String(n) + " and " + String(m) + ")")
    var job = SsMemberJob()
    job.req.op = SS_OP_FILTER if query == SS_QUERY_FILTER or query == SS_QUERY_UPDATE else (
        SS_OP_SMOOTH if query == SS_QUERY_SMOOTH else (SS_OP_LOGLIK if query == SS_QUERY_LOGLIK else SS_OP_INFO))
    job.req.kind = SS_KIND_LINEAR
    job.req.nb = ss_bucket(n, m)
    job.req.nf = d.nf
    job.req.nt = d.nt
    job.req.n = n
    job.req.m = m
    job.req.x = x.data
    job.nf = d.nf
    job.nt = d.nt
    job.n = n
    # the arrays in the door's order: F, H, Q, R, b, d, x0, P0 (schema order 0 .. 7); each shared or per filter
    var names: List[String] = ["transition_matrices", "observation_matrices", "transition_covariance",
                               "observation_covariance", "transition_offsets", "observation_offsets",
                               "initial_state_mean", "initial_state_covariance"]
    if query == SS_QUERY_UPDATE:
        var own: List[String] = ["transition_matrix", "observation_matrix", "transition_covariance",
                                 "observation_covariance", "transition_offset", "observation_offset",
                                 "filtered_state_mean", "filtered_state_covariance"]
        names = own^
    var rows: List[Int] = [n, m, n, m, n, m, n, n]
    var cols: List[Int] = [n, n, n, m, 0, 0, 0, n]
    var identity: List[Bool] = [True, True, True, True, False, False, False, True]
    var addrs = List[Int]()
    var pers = List[Int]()
    for j in range(8):  # small-loop(the eight model arrays)
        var s = ss_model_array(job, slot[].mat_given[j] != 0, slot[].mat_rows[j], slot[].mat_cols[j],
                               slot[].mats[j], who, names[j], rows[j], cols[j], d, identity[j], True)
        addrs.append(s[0])
        pers.append(s[1])
    job.req.f = addrs[0]
    job.req.f_per = pers[0]
    job.req.h = addrs[1]
    job.req.h_per = pers[1]
    job.req.q = addrs[2]
    job.req.q_per = pers[2]
    job.req.r = addrs[3]
    job.req.r_per = pers[3]
    job.req.bo = addrs[4]
    job.req.bo_per = pers[4]
    job.req.dof = addrs[5]
    job.req.dof_per = pers[5]
    job.req.x0 = addrs[6]
    job.req.x0_per = pers[6]
    job.req.p0 = addrs[7]
    job.req.p0_per = pers[7]
    if query == SS_QUERY_INFO:
        _info_prior(job, options, option_count, who, n, d)
    _outputs(job, d, n)
    if query == SS_QUERY_FILTER:
        job.m = m
        _filter_extras(job, options, option_count)
    return job^


def ss_update_model(slot: _SlotPtr, options: _F64P, option_count: Int, mut x: List[Float32],
                    mut m: Int) raises -> StatespaceMemberSlot:
    """filter_update's model and observations: the state's eight model arrays with the call's own put in their place
    (the filtered state as the state at the first observation), and `x`, two rows of m components: a missing one (the
    filtered state stands, nothing observed) and the observation given (all NaN when it is None). The filter over
    those two rows IS the update: step 1 predicts from the filtered state and conditions on the observation, so the
    one filter body computes it. Copies of at most 16 x 16 arrays, once per call; `slot` is not changed."""
    comptime who = "KalmanFilter.filter_update"
    # each given array's schema place among the eight model arrays (`ss_kalman_job`'s order), -1 the observation
    var place: List[Int] = [6, 7, -1, 0, 4, 2, 1, 5, 3]
    var model = StatespaceMemberSlot()
    model.kind = slot[].kind
    model.words = slot[].words.copy()
    model.mat_given = slot[].mat_given.copy()
    model.mat_rows = slot[].mat_rows.copy()
    model.mat_cols = slot[].mat_cols.copy()
    model.mats = slot[].mats.copy()
    var cursor = 3 * SS_UPDATE_ARRAYS
    var observed = List[Float32]()
    var obs_given = False
    for k in range(SS_UPDATE_ARRAYS):  # small-loop(the call's nine arrays)
        # the first array's header is the last of the nine: the core appends each array's data past the words written
        # so far, so the data start after every header
        var at = 3 * (SS_UPDATE_ARRAYS - 1) if k == 0 else 3 * (k - 1)
        if option_count < at + 3 or options[unsafe_offset=at] == 0.0:
            if k < 2:
                raise Error(String("ValueError: ") + who + ": filtered_state_mean and filtered_state_covariance are "
                            + "arrays: the state the last step's filter or filter_update returned")
            continue
        var rows = Int(options[unsafe_offset=at + 1])
        var cols = Int(options[unsafe_offset=at + 2])
        var count = rows * cols
        var slots = member_matrix_slots(options[unsafe_offset=at], count)
        if rows < 0 or cols < 0 or cursor + slots > option_count:
            raise Error("mojolearn: internal error (please report it): filter_update's option words end before its arrays' data")
        var values = member_matrix_take_f32(Int(options), options[unsafe_offset=at], cursor, count)
        cursor += slots
        if place[k] < 0:
            if rows != 1 and cols != 1:
                raise Error(String("ValueError: ") + who + ": observation must have shape (n_dim_obs,), got ("
                            + String(rows) + ", " + String(cols) + ")")
            obs_given = True
            observed = values^
            continue
        var j = place[k]
        model.mat_given[j] = 1
        model.mat_rows[j] = rows
        model.mat_cols[j] = cols
        model.mats[j] = values^
    # the observed components: the observation's, else (none: the prediction alone) pykalman's dimensionality from the
    # model, the arrays that carry it in its order (observation_matrices, observation_offsets, observation_covariance),
    # then n_dim_obs, then 1
    if obs_given:
        m = len(observed)
    elif model.mat_given[1] != 0:
        m = model.mat_rows[1]
    elif model.mat_given[5] != 0:
        m = model.mat_cols[5]
    elif model.mat_given[3] != 0:
        m = model.mat_cols[3]
    else:
        m = max(Int(model.words[2]), 1)
    if m < 1:
        raise Error(String("ValueError: ") + who + ": observation is empty")
    x = List[Float32](length=2 * m, fill=nan[DType.float32]())
    if obs_given:
        for c in range(m):  # small-loop(one observation's components)
            x[m + c] = observed[c]
    return model^


def _update_keep(slot: _SlotPtr, var job: SsMemberJob):
    """filter_update's answer into the state's blocks: the second step's mean (n,) and covariance (n, n) of the job's
    two (`b_nt` 0 marks the one step: `_export`'s shapes)."""
    var n = job.n
    slot[].b0 = List[Float32](length=n, fill=Float32(0.0))
    slot[].b1 = List[Float32](length=n * n, fill=Float32(0.0))
    for i in range(n):  # small-loop(the state's components: at most 16)
        slot[].b0[i] = job.mean[n + i]
    for i in range(n * n):  # small-loop(its covariance: at most 256 words)
        slot[].b1[i] = job.cov[n * n + i]
    slot[].b0_rows = 1
    slot[].b0_cols = n
    slot[].b1_rows = n
    slot[].b1_cols = n
    slot[].b_nt = 0
    slot[].b_m = 0
    _keep_extras(slot, job)
    slot[].has_result = True


def _opt_on(options: _F64P, count: Int, at: Int) -> Bool:
    """A truthy keyword's option word (core/schema/statespace.json "pack": {"option": at}): set and nonzero."""
    return count > at and options[unsafe_offset=at] != 0.0


def _filter_extras(mut job: SsMemberJob, options: _F64P, option_count: Int):
    """A filter call's return_innovations, return_gain, return_loglik_terms and return_predicted (option words
    SS_OPT_X_FILTER ..; task T10), read once per call: the asked results' outputs (`SsMemberJob.ask_extras`)."""
    var o = SS_OPT_X_FILTER
    job.ask_extras(_opt_on(options, option_count, o), _opt_on(options, option_count, o + 1),
                   _opt_on(options, option_count, o + 2), _opt_on(options, option_count, o + 3), False, 0)


def _info_prior(mut job: SsMemberJob, options: _F64P, option_count: Int, who: String, n: Int, d: _Dims) raises:
    """filter_information's keywords (the door's `_kf` info branch): both or neither; given, the vector (n,) and the
    matrix (n, n), zeros as their defaults. Option words: the matrix header at 0, the vector's at 3, the data after
    word 5, the vector's first (core/schema/statespace.json filter_information note)."""
    var iv_given = option_count > 5 and options[unsafe_offset=3] != 0.0
    var im_given = option_count > 5 and options[unsafe_offset=0] != 0.0
    if iv_given != im_given:
        raise Error("ValueError: " + who + ": give both initial_information_vector and initial_information_matrix, "
                    + "or neither")
    if not iv_given:
        return
    var iv_rows = Int(options[unsafe_offset=4])
    var iv_cols = Int(options[unsafe_offset=5])
    var im_rows = Int(options[unsafe_offset=1])
    var im_cols = Int(options[unsafe_offset=2])
    var cursor = 6
    var iv_count = iv_rows * iv_cols
    var im_count = im_rows * im_cols
    if iv_count < 0 or im_count < 0 or (cursor + member_words_f32_slots(iv_count) + member_words_f32_slots(im_count)
                                        > option_count):
        raise Error("mojolearn: internal error (please report it): filter_information's option words end before its arrays' data")
    var iv = member_words_take_f32(Int(options), cursor, iv_count)
    cursor += member_words_f32_slots(iv_count)
    var im = member_words_take_f32(Int(options), cursor, im_count)
    job.req.info0 = 1
    var sv = ss_model_array(job, True, iv_rows, iv_cols, iv, who, "initial_information_vector", n, 0, d, False)
    job.req.iv0 = sv[0]
    job.req.iv0_per = sv[1]
    var sm = ss_model_array(job, True, im_rows, im_cols, im, who, "initial_information_matrix", n, n, d, False)
    job.req.im0 = sm[0]
    job.req.im0_per = sm[1]


def _own_models(slot: _SlotPtr, mut job: SsMemberJob, who: String, observed: Int) raises -> Tuple[Int, Int]:
    """transition_functions and observation_functions of a nonlinear filter: both files read and lowered once a call, their
    plans kept by the job and named in its request. Returns (n_dim_state, n_dim_obs), which are the programs' own."""
    if slot[].moves.byte_length() == 0 or slot[].sees.byte_length() == 0:
        raise Error("ValueError: " + who + ": give both transition_functions and observation_functions, or neither")
    var moves = um_lower_file(slot[].moves)
    var sees = um_lower_file(slot[].sees)
    var n = um_plan_header(moves, uh_in_size(0))
    var m = um_plan_header(sees, UH_OUTN)
    if um_plan_header(moves, UH_NIN) != 1 or um_plan_header(moves, UH_OUTN) != n:
        raise Error("ValueError: " + who + ": transition_functions must be a program of one input, the state, whose output is "
                    + "the next state, as many numbers")
    if um_plan_header(sees, UH_NIN) != 1 or um_plan_header(sees, uh_in_size(0)) != n:
        raise Error("ValueError: " + who + ": observation_functions must be a program of one input, the state of "
                    + "transition_functions (" + String(n) + " numbers)")
    if n > SS_MAX_DIM or m > SS_MAX_DIM:
        raise Error("ValueError: " + who + ": at most " + String(SS_MAX_DIM) + " states and observed components (got "
                    + String(n) + " and " + String(m) + ")")
    if observed != m:
        raise Error("ValueError: " + who + ": X must have " + String(m) + " observed components per step, what "
                    + "observation_functions answers; got " + String(observed))
    job.req.um_words = ss_user_words(max(um_plan_header(moves, UH_SLOTS), um_plan_header(sees, UH_SLOTS)))
    job.req.um_t_count = len(moves)
    job.req.um_o_count = len(sees)
    var moves_at = job.keep(moves^)
    var sees_at = job.keep(sees^)
    job.req.um_t = moves_at
    job.req.um_o = sees_at
    return (n, m)


def ss_nonlinear_job(slot: _SlotPtr, x: MemberMatrix, query: Int, options: _F64P, option_count: Int) raises \
        -> SsMemberJob:
    """The ExtendedKalmanFilter / UnscentedKalmanFilter request of one call (the door's `_nl`, in its order and
    words; the parameters' own kinds and ranges were checked at construction)."""
    var kind = slot[].kind
    var who = _class_name(kind) + "." + _method_name(query)
    var d = ss_observations(x, who)
    var tmodel = Int(slot[].words[1])
    var omodel = Int(slot[].words[2])
    var n = 4 if tmodel == SS_TM_CV else 5
    var m = 2
    var job = SsMemberJob()
    if slot[].moves.byte_length() > 0 or slot[].sees.byte_length() > 0:
        var own = _own_models(slot, job, who, d.m)
        n = own[0]
        m = own[1]
        tmodel = SS_TM_USER
        omodel = SS_OM_USER
    elif d.m != m:
        var parts = String("px, py") if omodel == SS_OM_POS else String("range, bearing")
        raise Error("ValueError: " + who + ": X must have 2 observed components per step (" + parts + "); got "
                    + String(d.m))
    job.req.op = SS_OP_FILTER if query == SS_QUERY_FILTER else SS_OP_LOGLIK
    job.req.kind = SS_KIND_UKF if kind == SS_MEMBER_UKF else SS_KIND_EKF
    job.req.nb = ss_bucket(n, m)
    job.req.nf = d.nf
    job.req.nt = d.nt
    job.req.n = n
    job.req.m = m
    job.req.x = x.data
    job.req.tmodel = tmodel
    job.req.omodel = omodel
    job.req.sqrt_form = 1 if slot[].words[6] != 0.0 else 0
    job.req.p_dt = f32_bits(Float32(slot[].words[3]))
    job.req.p_sx = f32_bits(Float32(slot[].words[4]))
    job.req.p_sy = f32_bits(Float32(slot[].words[5]))
    job.nf = d.nf
    job.nt = d.nt
    job.n = n
    if kind == SS_MEMBER_UKF:
        var kappa = slot[].words[21]
        if not (Float64(n) + kappa > 0.0):
            raise Error("ValueError: " + who + ": n_dim_state + kappa must be positive (n_dim_state is "
                        + String(n) + ")")
        job.req.p_alpha = f32_bits(Float32(slot[].words[19]))
        job.req.p_beta = f32_bits(Float32(slot[].words[20]))
        job.req.p_kappa = f32_bits(Float32(kappa))
    var names: List[String] = ["transition_covariance", "observation_covariance", "initial_state_mean",
                               "initial_state_covariance"]
    var rows: List[Int] = [n, m, n, n]
    var cols: List[Int] = [n, m, 0, n]
    var identity: List[Bool] = [True, True, False, True]
    var addrs = List[Int]()
    var pers = List[Int]()
    for j in range(4):  # small-loop(the four model arrays)
        var s = ss_model_array(job, slot[].mat_given[j] != 0, slot[].mat_rows[j], slot[].mat_cols[j],
                               slot[].mats[j], who, names[j], rows[j], cols[j], d, identity[j], True)
        addrs.append(s[0])
        pers.append(s[1])
    job.req.q = addrs[0]
    job.req.q_per = pers[0]
    job.req.r = addrs[1]
    job.req.r_per = pers[1]
    job.req.x0 = addrs[2]
    job.req.x0_per = pers[2]
    job.req.p0 = addrs[3]
    job.req.p0_per = pers[3]
    # (the linear filter's arrays, which the nonlinear body never reads, stay unnamed: address 0 uploads nothing. A one-word
    # list stood here, of which the device column's upload read n x n words)
    _outputs(job, d, n)
    if query == SS_QUERY_FILTER:
        job.m = m
        _filter_extras(job, options, option_count)
    return job^


# ---------------------------------------------------------------- the structural model


def _uc_switch(word: Float64, who: String, name: String) raises -> Bool:
    """A bool switch the door reads with `_flag`: 0 / 1, or 2 for a value that is not a bool (TypeError)."""
    if word == 2.0:
        raise Error("TypeError: " + who + ": " + name + " must be True or False")
    return word != 0.0


def ss_structural_parts(w: List[Float64], who: String) raises -> UcParts:
    """The structural model's components from the NEW words (its regressors apart: `ss_structural_job`), by the rules of
    statsmodels' constructor: a specification's name sets the level, the trend and the irregular component alone; a trend
    without a level gets a deterministic one; a model without a stochastic component gets the irregular one."""
    var parts = UcParts()
    var code = Int(w[1])
    if (code >= 1 and code <= 6) or (code >= 10 and code <= 19):
        # 1 'local level', 2 'local linear trend', 3 'smooth trend', 4 'deterministic constant', 5 'deterministic trend',
        # 6 'local linear deterministic trend', 18 and 19 'irregular'; without an irregular component 10 and 11 'random
        # walk', 12 and 13 'random trend', 14 'fixed intercept', 15 'fixed slope', 16 and 17 'random walk with drift'
        parts.irregular = code <= 6 or code >= 18
        parts.level = code < 18
        parts.stochastic_level = code == 1 or code == 2 or code == 6 or code == 10 or code == 11 or code == 16 or code == 17
        parts.trend = code == 2 or code == 3 or code == 5 or code == 6 or code == 12 or code == 13 or (code >= 15 and code <= 17)
        parts.stochastic_trend = code == 2 or code == 3 or code == 12 or code == 13
    elif code == 20:
        parts.level = w[2] != 0.0
        parts.trend = _uc_switch(w[3], who, "trend")
        parts.irregular = _uc_switch(w[6], who, "irregular")
        parts.stochastic_level = _uc_switch(w[7], who, "stochastic_level") and parts.level
        parts.stochastic_trend = _uc_switch(w[8], who, "stochastic_trend") and parts.trend
        if parts.trend:
            parts.level = True  # (the level added for a trend is deterministic, as statsmodels adds it)
    else:
        raise Error("TypeError: " + who + ": level must be True or False")
    var form = Int(w[5])
    if form == 2 or form == 3:
        raise Error("TypeError: " + who + ": seasonal must be an int or None")
    if form == 1:
        parts.period = Int(w[4])
        if parts.period < 1:
            raise Error("ValueError: " + who + ": seasonal must be positive")
        if parts.period < 2:
            raise Error("ValueError: " + who + ": seasonal must be a period of at least 2")
        parts.stochastic_seasonal = _uc_switch(w[13], who, "stochastic_seasonal")
    var seasonals = Int(w[UC_WORD_FREQ])
    var noises = Int(w[UC_WORD_FREQ_NOISE])
    if noises != 0 and noises != seasonals:
        raise Error("ValueError: Length of stochastic_freq_seasonal must equal length of freq_seasonal: " + String(noises)
                    + " vs " + String(seasonals))
    var bits = Int(w[UC_WORD_FREQ_BITS])
    for s in range(seasonals):  # small-loop(the frequency seasonals, at most eight)
        parts.freq_periods.append(w[UC_WORD_FREQ_PAIRS + 2 * s])
        parts.freq_harmonics.append(Int(w[UC_WORD_FREQ_PAIRS + 2 * s + 1]))
        parts.freq_stochastic.append(noises == 0 or ((bits >> s) & 1) != 0)
    parts.cycle = _uc_switch(w[12], who, "cycle")
    parts.stochastic_cycle = _uc_switch(w[15], who, "stochastic_cycle") and parts.cycle
    parts.damped_cycle = _uc_switch(w[16], who, "damped_cycle") and parts.cycle
    if w[UC_WORD_BOUNDS] != 0.0:
        parts.shortest = w[UC_WORD_SHORTEST]
        parts.longest = w[UC_WORD_LONGEST]
    if w[11] != 0.0:
        raise Error("TypeError: " + who + ": autoregressive must be an int or None")
    parts.ar = Int(w[10])
    if parts.ar < 0:
        raise Error("ValueError: " + who + ": autoregressive must be at least 0")
    parts.mle_regression = _uc_switch(w[18], who, "mle_regression")
    parts.exact = _uc_switch(w[19], who, "use_exact_diffuse")
    if not parts.irregular and not parts.stochastic():
        parts.irregular = True  # statsmodels: "Specified model does not contain a stochastic element; irregular component added"
    return parts^


def _uc_regressors(slot: _SlotPtr, nf: Int, nt: Int, who: String) raises -> Tuple[List[Float32], Int]:
    """(exog as every series' rows in turn, nf x nt x kx, its columns): exog holds nt rows, the same for every series, or
    nf x nt; a vector is one regressor. One copy per fit."""
    if len(slot[].mat_given) == 0 or slot[].mat_given[0] == 0:
        return (List[Float32](), 0)
    var rows = slot[].mat_rows[0]
    var kx = slot[].mat_cols[0]
    if rows == 1 and kx == nt and nt > 1:
        rows = nt
        kx = 1
    if (rows != nt and rows != nf * nt) or kx < 1:
        raise Error("ValueError: " + who + ": endog and exog matrices are different sizes: " + String(nt) + " observations of "
                    + String(nf) + " series and exog of " + String(rows) + " rows and " + String(kx) + " columns")
    if kx > SS_MAX_DIM:
        raise Error("ValueError: " + who + ": exog has " + String(kx) + " columns; at most " + String(SS_MAX_DIM))
    if not host_all_finite_f32(host_list_ptr(slot[].mats[0]), rows * kx):
        raise Error("ValueError: exog contains inf or nans")
    return (_uc_rows_each(slot[].mats[0], nf, rows == nt), kx)


def _uc_rows_each(given: List[Float32], nf: Int, shared: Bool) -> List[Float32]:
    """The regressors' rows of nf series: as given, or the given ones once a series."""
    if not shared or nf == 1:
        return given.copy()
    var all = List[Float32](capacity=nf * len(given))
    for _ in range(nf):  # small-loop(the series: one copy of the shared rows each)
        all.extend(Span(given))
    return all^


def _uc_ranks(w: List[Float32], columns: List[Float32], nf: Int, nt: Int) -> Int:
    """The directions of the diffuse states a series resolves (`uc_rank`), the most of any series: without regressor states
    it is the model's, else one task a series."""
    if w[UCS_XS] < Float32(0.0) or nf == 1:
        return uc_rank(w, columns, 0, nt)
    var found = List[Float32](length=nf, fill=Float32(0.0))  # counts of at most 16
    var dst = host_list_ptr(found)
    var n = Int(w[UCS_N])

    def series(b: Int) {imm dst, imm nt, imm w, imm columns}:
        dst[unsafe_offset=b] = Float32(uc_rank(w, columns, b * nt, nt))

    host_parallelize(series, nf, nf * 2 * n * 3 * n * n * n)
    var most = 0
    for b in range(nf):  # small-loop(the series' counts)
        most = max(most, Int(found[b]))
    return most


def _uc_start_params(w: List[Float32], mut sp: List[Float32], constrained: Bool, who: String) raises:
    """start_params in place as the parameters themselves: with transformed=False through statsmodels' own maps (a root to
    its square, the cycle's two by the logistic function, the autoregression by Monahan's), then checked."""
    var kv = Int(w[UCS_KV])
    for j in range(kv):  # small-loop(the variances)
        if not constrained:  # statsmodels' unconstrained variance: its root
            sp[j] = sp[j] * sp[j]
        if not (sp[j] > Float32(0.0)) or not (sp[j] < Float32(3.0e38)):
            raise Error("ValueError: " + who + ": start_params must be positive and finite")
    var at = kv
    if w[UCS_CYC] >= Float32(0.0):
        var lo = w[UCS_LO]
        var hi = w[UCS_HI]
        if not constrained:
            sp[at] = sadd(lo, smul(ssub(hi, lo), sdiv(Float32(1.0), sadd(Float32(1.0), sexp(-sp[at])))))
        if not (sp[at] > lo) or not (sp[at] < hi):
            raise Error("ValueError: " + who + ": start_params' cycle frequency must lie between " + String(lo) + " and "
                        + String(hi) + ", 2 pi over the cycle_period_bounds")
        at += 1
        if w[UCS_DAMP] != Float32(0.0):
            if not constrained:
                sp[at] = sdiv(Float32(1.0), sadd(Float32(1.0), sexp(-sp[at])))
            if not (sp[at] > Float32(0.0)) or not (sp[at] < Float32(1.0)):
                raise Error("ValueError: " + who + ": start_params' cycle damping must lie between 0 and 1")
            at += 1
    var p = Int(w[UCS_P])
    if not constrained:
        var past = List[Float32](length=max(p, 1), fill=Float32(0.0))
        for k in range(p):  # small-loop(the orders): statsmodels' sign, the partial autocorrelation is -x / sqrt(1 + x^2)
            var rho = -sdiv(sp[at + k], ssqrt(sadd(Float32(1.0), smul(sp[at + k], sp[at + k]))))
            for j in range(k):
                past[j] = ssub(sp[at + j], smul(rho, sp[at + k - 1 - j]))
            for j in range(k):
                sp[at + j] = past[j]
            sp[at + k] = rho
    # the partial autocorrelations of the coefficients, largest order first: every one inside (-1, 1) is stationary
    var row = List[Float32](length=max(p, 1), fill=Float32(0.0))
    var next = List[Float32](length=max(p, 1), fill=Float32(0.0))
    for j in range(p):
        row[j] = sp[at + j]
    for back in range(p):  # small-loop(the orders)
        var k = p - 1 - back
        var left = ssub(Float32(1.0), smul(row[k], row[k]))
        if not (left > Float32(0.0)):
            raise Error("ValueError: Non-stationary starting autoregressive parameters found. Pass start_params whose "
                        + "autoregression is stationary, or leave it None")
        for j in range(k):
            next[j] = sdiv(sadd(row[j], smul(row[k], row[k - 1 - j])), left)
        for j in range(k):
            row[j] = next[j]
    for j in range(at + p, len(sp)):  # small-loop(the regressors' coefficients)
        if not (abs(sp[j]) < Float32(3.0e38)):
            raise Error("ValueError: " + who + ": start_params must be finite")


def ss_structural_job(slot: _SlotPtr, endog: MemberMatrix, options: _F64P, option_count: Int) raises -> SsMemberJob:
    """The UnobservedComponents.fit request (the door's `_uc` after its keywords, in its order and words): the
    model's words, its size, endog's and exog's shapes, observation count and infinities, start_params, maxiter."""
    var who = String("UnobservedComponents.fit")
    var parts = ss_structural_parts(slot[].words, who)
    if not endog.dense_host(MEMBER_F32):
        raise Error("ValueError: " + who + ": endog must have shape (nobs,), (nobs, 1) or (n_series, nobs)")
    # endog: (nobs,) or (nobs, 1) is one series, (n_series, nobs) a batch (the C value's vector is 1 x nobs)
    var nf = 1
    var nt = endog.cols
    if endog.rows == 1:
        nt = endog.cols
    elif endog.cols == 1:
        nt = endog.rows
    else:
        nf = endog.rows
        nt = endog.cols
    var given = _uc_regressors(slot, nf, nt, who)
    parts.regressors = given[1]
    var states = parts.states()
    if states > SS_MAX_DIM:
        raise Error("ValueError: " + who + ": the model has " + String(states) + " states; at most " + String(SS_MAX_DIM)
                    + (" (a seasonal period of at most " + String(SS_MAX_DIM - states + parts.period) + ")"
                       if parts.period > states - SS_MAX_DIM + 1 else String("")))
    var laid = uc_spec_words(parts)
    var w = laid[0].copy()
    var codes = laid[1].copy()
    var n = Int(w[UCS_N])
    var k = len(codes)
    # (the irregular-only model's one state is known, not diffuse (statsmodels' `_unused_state`,
    # structural.mojo `_uc_irregular_one`): one observation fits it, as statsmodels takes one; 2026-12-15 audit)
    var diffuse = Int(w[UCS_ND])
    if nt < diffuse + 1:
        raise Error("ValueError: " + who + ": " + String(nt) + " observations for " + String(diffuse)
                    + " diffuse states")
    if host_any_inf_f32(_F32P(unsafe_from_address=endog.data), nf * nt):
        raise Error("ValueError: " + who + ": endog holds an infinity (NaN marks a missing observation)")
    var maxiter = SS_UC_MAXITER_DEFAULT
    if option_count > 0 and options[unsafe_offset=0] >= 1.0:
        maxiter = Int(options[unsafe_offset=0])
    var job = SsMemberJob()
    job.req.op = SS_OP_UC_FIT
    job.req.kind = SS_KIND_UC
    job.req.nb = ss_bucket(n, parts.regressors)
    job.req.nf = nf
    job.req.nt = nt
    job.req.n = n
    job.req.m = 1
    job.req.x = endog.data
    job.regressors = given[0].copy()
    if parts.regressors > 0:
        uc_centre_columns(w, job.regressors, nf * nt, parts.level)
        var columns = uc_columns(w, job.regressors, nf * nt)
        w[UCS_RANK] = Float32(_uc_ranks(w, columns, nf, nt))
        job.req.uc_x = job.keep(columns^)
        job.req.uc_rows = nt
    else:
        w[UCS_RANK] = Float32(_uc_ranks(w, job.regressors, nf, nt))
    job.spec = w^
    job.req.uc_spec = Int(job.spec.unsafe_ptr())
    job.req.uc_spec_count = len(job.spec)
    job.req.uc_maxiter = maxiter
    job.req.uc_method = SS_UCM_LBFGS
    if option_count > SS_OPT_UC_METHOD:
        job.req.uc_method = Int(options[unsafe_offset=SS_OPT_UC_METHOD])  # the schema's enum: SS_UCM_*
    job.start = List[Float32](length=max(k, 1), fill=Float32(0.0))
    var at = SS_OPT_UC_START  # start_params' header (core/schema/statespace.json fit params)
    if option_count > at + 2 and options[unsafe_offset=at] != 0.0:
        var rows = Int(options[unsafe_offset=at + 1])
        var cols = Int(options[unsafe_offset=at + 2])
        var count = rows * cols
        if count < 0 or SS_OPT_UC_WORDS + member_words_f32_slots(count) > option_count:
            raise Error("mojolearn: internal error (please report it): start_params' option words end before its data")
        if rows != 1 or cols != k:
            raise Error("ValueError: " + who + ": start_params must hold the model's " + String(k) + " parameters")
        job.start = member_words_take_f32(Int(options), SS_OPT_UC_WORDS, count)
        _uc_start_params(job.spec, job.start, options[unsafe_offset=SS_OPT_UC_TRANSFORMED] != 0.0, who)
        job.req.info0 = 1
    job.req.iv0 = Int(job.start.unsafe_ptr())
    job.extra = List[Float32](length=nf * (k + UC_EXTRA), fill=Float32(0.0))
    job.req.out_extra = Int(job.extra.unsafe_ptr())
    job.status = List[Int32](length=nf, fill=Int32(0))
    job.req.out_status = Int(job.status.unsafe_ptr())
    job.mean = List[Float32](length=max(nf * n * nt, 1), fill=Float32(0.0))
    job.cov = List[Float32](length=max(nf * n * n * nt, 1), fill=Float32(0.0))
    job.req.out_mean = Int(job.mean.unsafe_ptr())
    job.req.out_cov = Int(job.cov.unsafe_ptr())
    # the one-step-ahead predictions (predict's in-sample part), written by the fit body beside the smoothed states.
    # Filled with NaN, not 0: the body writes every word of a fit it keeps (structural.mojo `uc_fit_one`,
    # `_uc_irregular_one`), so a word it never wrote reads NaN in predict's answer, which no judge passes (the core
    # verify's oracle: core/verify_run.mojo `_leading_check`; the C replay's `mc_close`), never a plausible 0.0 (the
    # prior mean, which step 0 answers). The same one fill per fit as before
    job.pred = List[Float32](length=max(nf * nt, 1), fill=nan[DType.float32]())
    job.req.out_pred = Int(job.pred.unsafe_ptr())
    # (the linear filters' arrays, which the structural body never reads, stay unnamed: address 0 uploads nothing)
    job.nf = nf
    job.nt = nt
    job.n = n
    job.m = 1
    # the fit's return_* keywords (task T10; option words SS_OPT_X_UC ..): read once per fit
    var o = SS_OPT_X_UC
    job.ask_extras(_opt_on(options, option_count, o), _opt_on(options, option_count, o + 1),
                   _opt_on(options, option_count, o + 2), _opt_on(options, option_count, o + 3),
                   _opt_on(options, option_count, o + 4), Int(job.spec[UCS_NQ]))
    job.codes = codes^  # the parameters' names (statespace/uc_spec.mojo UC_NAME_*)
    return job^


# ---------------------------------------------------------------- RUN and the kept results


def _run(call: _CallPtr, job: SsMemberJob) raises:
    """RUN through the route's typed entry (host or device column), the request words read in place; the entry
    raises the lowest filter's status refusal in the family's words."""
    var words = ss_request_words(job.req)
    var addresses: List[Int] = [Int(words.unsafe_ptr())]
    var counts: List[Int] = [len(words)]
    _ = entry_ref_call(call[].route.entry, STATESPACE_OP_RUN_WORDS, addresses, counts, List[Float64]())
    _ = len(words)  # read in place by the entry above


def _leave_there(call: _CallPtr, mut job: SsMemberJob) raises:
    """THE ANSWERS OF A FILTER WHOSE OBSERVATIONS LIE IN A HAND-OFF SLOT (`job.req.x` its word; lane w1180): a slot of the
    call's own for each answer the request asks, whose word stands where the answer's host address stood; RUN leaves the
    answers there (statespace/device.mojo `_answer`). One filter's log-likelihood is a number, which the caller reads on the
    host. One compare for observations in host words."""
    if job.req.x >= 0:
        return
    if job.req.op == SS_OP_LOGLIK and call[].x.steps <= 0:
        return
    for _ in range(SS_LEFT_COUNT):  # small-loop(a filter's answers)
        job.left.append(ArcPointer(MemberLeft(MemberHandoff())))
    var rows = job.nf * job.nt
    var n = job.n
    var m = job.m
    if job.req.op == SS_OP_LOGLIK:
        job.req.out_ll = _left_new(call, job, SS_LEFT_LL, job.nf, 1)
        return
    job.req.out_mean = _left_new(call, job, SS_LEFT_MEAN, rows, n)
    job.req.out_cov = _left_new(call, job, SS_LEFT_COV, rows, n * n)
    if job.req.out_innov != 0:
        job.req.out_innov = _left_new(call, job, SS_LEFT_X + SS_XB_INNOV, rows, m)
        job.req.out_scov = _left_new(call, job, SS_LEFT_X + SS_XB_SCOV, rows, m * m)
    if job.req.out_gain != 0:
        job.req.out_gain = _left_new(call, job, SS_LEFT_X + SS_XB_GAIN, rows, n * m)
    if job.req.out_pmean != 0:
        job.req.out_pmean = _left_new(call, job, SS_LEFT_X + SS_XB_PMEAN, rows + job.nf, n)
        job.req.out_pcov = _left_new(call, job, SS_LEFT_X + SS_XB_PCOV, rows + job.nf, n * n)
    if job.req.out_llt != 0:
        job.req.out_llt = _left_new(call, job, SS_LEFT_X + SS_XB_LLT, rows, 1)


def _left_new(call: _CallPtr, mut job: SsMemberJob, which: Int, rows: Int, cols: Int) raises -> Int:
    """The slot of answer `which`, rows x cols float32; its address word."""
    var made = member_handoff_new(call[].route, rows, cols)
    var word = member_x_word(made.view())
    job.left[which] = ArcPointer(MemberLeft(made^))
    return word


def _left_view(slot: _SlotPtr, which: Int, stays: Bool, mut view: MemberMatrix) raises:
    """The kept answer `which`'s view `view`, whose rows, columns and `steps` say its shape, over the words where they lie:
    of a slot, itself for a caller that keeps answers on the device (`stays`), else host words, brought home at the first
    such read. One length test for an answer in host words."""
    if len(slot[].left) == 0 or not slot[].left[which][].slot.given():
        return
    if stays:
        view.data = slot[].left[which][].slot.slot
        view.home = MEMBER_HOME_HANDOFF
        return
    ref h = slot[].left[which][].slot
    var home = List[Float32](length=h.rows * h.cols, fill=Float32(0.0))
    member_handoff_read(h, Int(home.unsafe_ptr()))
    view.data = Int(home.unsafe_ptr())  # (the heap words do not move with the list)
    if which == SS_LEFT_MEAN:
        slot[].b0 = home^
    elif which == SS_LEFT_COV:
        slot[].b1 = home^
    elif which == SS_LEFT_LL:
        slot[].b2 = home^
    elif which == SS_LEFT_X + SS_XB_INNOV:
        slot[].x_innov = home^
    elif which == SS_LEFT_X + SS_XB_SCOV:
        slot[].x_scov = home^
    elif which == SS_LEFT_X + SS_XB_GAIN:
        slot[].x_gain = home^
    elif which == SS_LEFT_X + SS_XB_PMEAN:
        slot[].x_pmean = home^
    elif which == SS_LEFT_X + SS_XB_PCOV:
        slot[].x_pcov = home^
    else:
        slot[].x_llt = home^
    slot[].left[which] = ArcPointer(MemberLeft(MemberHandoff()))


def _keep_extras(slot: _SlotPtr, mut job: SsMemberJob):
    """The call's intermediate results into the state (moved, not copied; task T10): an output not asked is an empty
    list, so a call that asks nothing leaves none of an earlier call's behind."""
    swap(slot[].x_innov, job.x_innov)
    swap(slot[].x_scov, job.x_scov)
    swap(slot[].x_gain, job.x_gain)
    swap(slot[].x_pmean, job.x_pmean)
    swap(slot[].x_pcov, job.x_pcov)
    swap(slot[].x_llt, job.x_llt)
    swap(slot[].x_sdist, job.x_sdist)
    if len(slot[].left) > 0:
        # (lane w1198) what this call does not answer (a filter's log-likelihoods, a log-likelihood's means) stays where the
        # call before left it, as its host words stay in their lists: those lists are one word for an answer in a slot
        if len(job.left) == 0:
            for _ in range(SS_LEFT_COUNT):  # small-loop(a filter's answers)
                job.left.append(ArcPointer(MemberLeft(MemberHandoff())))
        if job.req.op == SS_OP_LOGLIK:
            job.left[SS_LEFT_MEAN] = slot[].left[SS_LEFT_MEAN].copy()
            job.left[SS_LEFT_COV] = slot[].left[SS_LEFT_COV].copy()
        else:
            job.left[SS_LEFT_LL] = slot[].left[SS_LEFT_LL].copy()
    swap(slot[].left, job.left)
    slot[].x_asked = job.x_asked


def _filter_keep(slot: _SlotPtr, var job: SsMemberJob):
    """The call's outputs into the state's blocks (moved, not copied): one row per (filter, step)."""
    var rows = job.nf * job.nt
    slot[].b_nt = job.nt  # lane doors-data D2 (`_export`'s shapes)
    if job.req.op == SS_OP_LOGLIK:
        swap(slot[].b2, job.ll)
        slot[].b2_rows = job.nf
        slot[].b2_cols = 1
    else:
        swap(slot[].b0, job.mean)
        swap(slot[].b1, job.cov)
        slot[].b0_rows = rows
        slot[].b0_cols = job.n
        slot[].b1_rows = rows
        slot[].b1_cols = job.n * job.n
    slot[].b_m = job.m
    _keep_extras(slot, job)
    slot[].has_result = True


def _uc_covariance(call: _CallPtr, job: SsMemberJob, endog: List[Float32], kind: Int, mut cov: List[Float32],
                   mut se: List[Float32]) raises:
    """The covariance of a fit's parameters and their standard errors (cov_type; SS_OP_UC_COV,
    statespace/structural_cov.mojo): one more RUN on the fit's own route, over its series, model words and regressors.
    Nothing without a kind: one compare a fit."""
    if kind == SS_UCC_NONE:
        return
    var nf = job.nf
    var k = len(job.codes)
    var w = k + UC_EXTRA
    var params = List[Float32](length=nf * k, fill=Float32(0.0))
    for b in range(nf):  # small-loop(k words a series, once per fit that asks)
        for j in range(k):
            params[b * k + j] = job.extra[b * w + j]
    var ask = SsMemberJob()
    ask.req.op = SS_OP_UC_COV
    ask.req.kind = SS_KIND_UC
    ask.req.nb = job.req.nb
    ask.req.nf = nf
    ask.req.nt = job.nt
    ask.req.n = job.n
    ask.req.m = 1
    ask.req.x = Int(endog.unsafe_ptr())
    ask.req.iv0 = ask.keep(params^)
    ask.req.info0 = 1  # iv0 is given
    ask.req.uc_spec = job.req.uc_spec
    ask.req.uc_spec_count = job.req.uc_spec_count
    ask.req.uc_x = job.req.uc_x
    ask.req.uc_rows = job.req.uc_rows
    ask.req.uc_method = kind
    ask.mean = List[Float32](length=nf * (k + 1) * k, fill=nan[DType.float32]())
    ask.req.out_mean = Int(ask.mean.unsafe_ptr())
    ask.status = List[Int32](length=nf, fill=Int32(0))
    ask.req.out_status = Int(ask.status.unsafe_ptr())
    _run(call, ask)
    cov = List[Float32](capacity=nf * k * k)
    se = List[Float32](capacity=nf * k)
    for b in range(nf):  # small-loop(the series: two copies each)
        var at = b * (k + 1) * k
        cov.extend(Span(ask.mean)[at : at + k * k])
        se.extend(Span(ask.mean)[at + k * k : at + k * k + k])
    _ = len(endog)  # read through its address by the run


def _uc_keep(slot: _SlotPtr, var job: SsMemberJob):
    """The structural fit's PACK into the state's blocks (the door's `_uc_finish`): the k variances, the name codes,
    llf / aic / bic / nobs_effective, iterations / converged per series, the smoothed states and covariances (as
    RUN wrote them: series, states, steps), the scalars. K-sized copies once per fit."""
    var nf = job.nf
    var k = len(job.codes)
    var w = k + UC_EXTRA
    var params = List[Float32](length=max(nf * k, 1), fill=Float32(0.0))
    var extra = List[Float32](length=nf * 4, fill=Float32(0.0))
    var ret = List[Float32](length=nf * 2, fill=Float32(0.0))
    for b in range(nf):  # small-loop(PACK of K + 6 words per series, once per fit)
        for j in range(k):  # small-loop(the k variances)
            params[b * k + j] = job.extra[b * w + j]
        for c in range(4):  # small-loop(llf, aic, bic, nobs_effective)
            extra[b * 4 + c] = job.extra[b * w + k + c]
        ret[b * 2] = job.extra[b * w + k + 4]
        ret[b * 2 + 1] = job.extra[b * w + k + 5]
    slot[].b0 = params^
    slot[].b0_rows = nf
    slot[].b0_cols = k
    swap(slot[].names, job.codes)
    slot[].b2 = extra^
    slot[].b2_rows = nf
    slot[].b2_cols = 4
    slot[].b3 = ret^
    swap(slot[].b4, job.mean)
    swap(slot[].b5, job.cov)
    swap(slot[].b6, job.pred)
    slot[].b4_rows = nf * job.n
    slot[].b5_rows = nf * job.n * job.n
    slot[].b_cols_uc = job.nt
    var scalars = List[Float64](length=SS_SCALAR_COUNT, fill=0.0)
    scalars[0] = Float64(nf)
    scalars[1] = Float64(job.nt)
    scalars[2] = Float64(k)
    scalars[3] = Float64(job.n)
    scalars[4] = 1.0 if nf == 1 else 0.0
    scalars[5] = Float64(Int(job.spec[UCS_KX]))
    slot[].scalars = scalars^
    swap(slot[].spec, job.spec)
    swap(slot[].regressors, job.regressors)
    slot[].labels = List[UInt8]()
    _keep_extras(slot, job)
    slot[].has_result = True


from core.member_call_words import member_option_span as _options


# ---------------------------------------------------------------- UnobservedComponents' predict and forecast
#
# statsmodels' UnobservedComponentsResults.predict(start=None, end=None, dynamic=False, information_set='predicted',
# signal_only=False) and forecast(steps=1) (= predict(start=nobs, end=nobs + steps - 1)): the one-step-ahead
# predictions of the observations, `end` INCLUSIVE. The in-sample part (indices below nobs) is the block the fit body
# wrote beside the smoothed states (statespace/structural.mojo `uc_fit_one`, SS_BLOCK_PRED: the predicted observation
# of the filter's predicted state at each step); the part past the sample runs RUN once, on the state's route
# (SS_OP_UC_FORECAST, `uc_forecast_one`: the transition from the last filtered state), so every column computes with
# the fit's own bodies. dst is series x steps float32 (one series: Python's (steps,), the schema's squeeze). The
# member copies the kept words and the forecast's words into dst: no arithmetic on the host. Option words
# (MEMBER_FIT_OPTIONS): predict [0] start, [1] end, [2] end given, [3] dynamic given, [4] its step after start, [5]
# information_set (0 'predicted', 1 'filtered', 2 'smoothed'), [6] signal_only, [7..9] exog's header, its data after them;
# forecast (query 1) [0] steps, [1] signal_only, [2..4] exog's header, its data after them. The filtered, smoothed and
# dynamic predictions are not kept by a fit: one RUN over the kept series at the fitted variances makes them
# (SS_OP_UC_PREDICT, `uc_predict_one`).


def _uc_option(call: _CallPtr, at: Int, default: Float64) -> Float64:
    """Option word `at` of the call, else `default` (a call with fewer option words gave none)."""
    var opts = _options(call)
    if opts[1] > at:
        return _F64P(unsafe_from_address=opts[0])[unsafe_offset=at]
    return default


def _uc_span(slot: _SlotPtr, call: _CallPtr) raises -> Tuple[Int, Int, Bool]:
    """(the first index, the count, whether it is a forecast) of the predictions a call asks: predict(start=0,
    end=max(start, nobs - 1)), forecast(steps=1) as predict(nobs, nobs + steps - 1); statsmodels' refusals of a span
    in its words. A few word reads per call."""
    var nt = Int(slot[].scalars[1])
    var query = call[].block if (call[].flags & MEMBER_FAMILY_QUERY) != 0 else SS_QUERY_UC_PREDICT
    if query == SS_QUERY_UC_FORECAST:
        var steps = Int(_uc_option(call, 0, 1.0))
        if steps < 1:
            raise Error("ValueError: Prediction must have `end` after `start`.")
        return (nt, steps, True)
    if query != SS_QUERY_UC_PREDICT:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: UnobservedComponents has no query " + String(query) + " (predict 0, forecast 1)")
    # statsmodels answers any start from 0 on, past the sample included (predict(start=nobs + 2, end=nobs + 2) is the
    # third forecast step): `_uc_predict` forecasts from nobs to end and keeps the asked tail. A negative start or end
    # counts from the end of the sample as statsmodels' `get_index_loc` does on its RangeIndex (-k with k <= nobs is
    # nobs - k); below -nobs it matches no index and is refused in statsmodels' words (`_get_prediction_index`). An end
    # not given is statsmodels' `max(start, nobs - 1)`, taken after start is resolved: predict(start=nobs + 2) is the
    # one forecast step at nobs + 2, not a refusal.
    var start = Int(_uc_option(call, 0, 0.0))
    if start < 0:
        if -start > nt:
            raise Error("KeyError: The `start` argument could not be matched to a location related to the index of "
                + "the data.")
        start += nt
    var end = max(start, nt - 1)
    if _uc_option(call, 2, 0.0) != 0.0:
        end = Int(_uc_option(call, 1, 0.0))
    if end < 0:
        if -end > nt:
            raise Error("KeyError: The `end` argument could not be matched to a location related to the index of "
                + "the data.")
        end += nt
    if end < start:
        raise Error("ValueError: Prediction must have `end` after `start`.")
    var nf = max(Int(slot[].scalars[0]), 1)
    if end >= nt and end - nt + 1 > Int.MAX // 4 // nf:
        raise Error("ValueError: UnobservedComponents.predict: the prediction extent exceeds native indexing bounds")
    return (start, end - start + 1, False)


def _uc_outputs(slot: _SlotPtr, call: _CallPtr):
    """OUTPUTS of UnobservedComponents' predict / forecast (asked by the core with the call's option words and query,
    core/member_host_door.mojo `member_host_call_result`): float32 series x the span's count. An unfitted state or a
    span the call refuses is answered 1 x 1: the call then refuses in its own words before it writes. Any other
    operation: no dst is sized (the structural fit keeps its outputs by name)."""
    call[].classes = 0
    call[].out_dtype = MEMBER_F32
    if (call[].flags & ~(MEMBER_FIT_OPTIONS | MEMBER_FAMILY_QUERY)) != MEMBER_OP_PREDICT:
        call[].out_cols = 0
        return
    call[].dst.rows = 1
    call[].out_cols = 1
    if not slot[].has_result or len(slot[].scalars) != SS_SCALAR_COUNT:
        return
    try:
        var span = _uc_span(slot, call)
        call[].dst.rows = Int(slot[].scalars[0])
        call[].out_cols = span[1]
    except:
        pass  # refused by the call, in its words


def _uc_future(slot: _SlotPtr, call: _CallPtr, forecasting: Bool, ahead: Int) raises -> List[Float32]:
    """The regressors of the `ahead` steps past the sample a call asks (n_series x ahead x columns, in the caller's units),
    by statsmodels' rules: a model with regressors needs them, ahead x columns the same for every series or n_series times
    that. Empty when the call needs none. One copy per call."""
    var kx = Int(slot[].scalars[5])
    var opts = _options(call)
    var at = SS_OPT_UC_FORECAST_EXOG if forecasting else SS_OPT_UC_PREDICT_EXOG
    var tail = SS_OPT_UC_FORECAST_WORDS if forecasting else SS_OPT_UC_PREDICT_WORDS
    var given = _uc_option(call, at, 0.0)
    if given == 0.0:
        if kx > 0 and ahead > 0:
            raise Error("ValueError: Out-of-sample operations in a model with a regression component require additional "
                + "exogenous values via the `exog` argument.")
        return List[Float32]()
    if kx == 0 or ahead <= 0:
        raise Error("ValueError: UnobservedComponents: a value was given for `exog` but "
            + (String("the model was made without any") if kx == 0
               else String("only predictions inside the sample were asked, which need none")))
    var rows = Int(_uc_option(call, at + 1, 0.0))
    var cols = Int(_uc_option(call, at + 2, 0.0))
    var count = rows * cols
    var nf = Int(slot[].scalars[0])
    if count != ahead * kx and count != nf * ahead * kx:
        raise Error("ValueError: Provided exogenous values are not of the appropriate shape. Required (" + String(ahead) + ", "
            + String(kx) + "), got (" + String(rows) + ", " + String(cols) + ").")
    if tail + member_matrix_slots(given, count) > opts[1]:
        raise Error("mojolearn: internal error (please report it): exog's option words end before its data")
    var values = member_matrix_take_f32(opts[0], given, tail, count)
    if not host_all_finite_f32(host_list_ptr(values), count):
        raise Error("ValueError: exog contains inf or nans")
    return _uc_rows_each(values, nf, count == ahead * kx)


def _uc_forecast_job(slot: _SlotPtr, steps: Int, var future: List[Float32]) raises -> SsMemberJob:
    """The forecast request of `steps` steps past the sample (SS_OP_UC_FORECAST): the words and parameters of
    the FIT (never the constructor's words, which set_params may
    have changed since the fit), the last filtered state of each series (the smoothed state's last column, which is
    the filtered one), the regressors of those steps, nf x steps outputs."""
    var who = String("UnobservedComponents.forecast")
    var nf = Int(slot[].scalars[0])
    var nt = Int(slot[].scalars[1])
    var n = Int(slot[].scalars[3])
    if len(slot[].b4) != nf * n * nt:
        raise Error("ValueError: " + who + ": this state's fitted blocks do not match its shape; fit it again")
    var job = SsMemberJob()
    job.req.op = SS_OP_UC_FORECAST
    job.req.kind = SS_KIND_UC
    job.req.nb = ss_bucket(n, Int(slot[].scalars[5]))
    job.req.nf = nf
    job.req.nt = steps
    job.req.n = n
    job.req.m = 1
    job.req.uc_spec = Int(slot[].spec.unsafe_ptr())
    job.req.uc_spec_count = len(slot[].spec)
    job.req.iv0 = Int(slot[].b0.unsafe_ptr())
    job.req.info0 = 1  # iv0 is given
    if len(future) > 0:
        job.req.uc_x = job.keep(future^)
        job.req.uc_rows = steps
    var last = List[Float32](length=max(nf * n, 1), fill=Float32(0.0))
    for r in range(nf * n):  # small-loop(the series' states: one word each, the last step's column)
        last[r] = slot[].b4[r * nt + nt - 1]
    job.req.x = job.keep(last^)
    job.mean = List[Float32](length=max(nf * steps, 1), fill=Float32(0.0))
    job.req.out_mean = Int(job.mean.unsafe_ptr())
    job.status = List[Int32](length=nf, fill=Int32(0))
    job.req.out_status = Int(job.status.unsafe_ptr())
    job.nf = nf
    job.nt = steps
    job.n = n
    return job^


def _uc_dynamic(call: _CallPtr, first: Int, count: Int, nt: Int) raises -> Int:
    """The first dynamic step of a predict, -1 for none: statsmodels' `dynamic`, True (0) or a step after `start`. A step
    past the last one asked or past the sample changes nothing, as there; one before the sample is refused in its
    words. Two word reads per call."""
    if _uc_option(call, SS_OPT_UC_DYNAMIC, 0.0) == 0.0:
        return -1
    var at = first + Int(_uc_option(call, SS_OPT_UC_DYNAMIC_AT, 0.0))
    if at < 0:
        raise Error("ValueError: Dynamic prediction cannot begin prior to the first observation in the sample.")
    if at >= nt or at >= first + count:
        return -1
    return at


def _uc_predict_job(slot: _SlotPtr, info: Int, start: Int, span: Int, future: List[Float32]) raises -> SsMemberJob:
    """The request of the predictions of steps 0 .. span - 1 at the fitted parameters (SS_OP_UC_PREDICT): `info` the
    states they come from (SS_UCP_*), `start` the first dynamic step, `future` the regressors past the sample."""
    var nf = Int(slot[].scalars[0])
    var nt = Int(slot[].scalars[1])
    var n = Int(slot[].scalars[3])
    var job = SsMemberJob()
    job.req.op = SS_OP_UC_PREDICT
    job.req.kind = SS_KIND_UC
    var kx = Int(slot[].scalars[5])
    job.req.nb = ss_bucket(n, kx)
    job.req.nf = nf
    job.req.nt = nt
    job.req.n = n
    job.req.m = 1
    job.req.x = Int(slot[].endog.unsafe_ptr())
    job.req.iv0 = Int(slot[].b0.unsafe_ptr())
    job.req.info0 = 1  # iv0 is given
    job.req.uc_spec = Int(slot[].spec.unsafe_ptr())
    job.req.uc_spec_count = len(slot[].spec)
    if kx > 0:
        # each series' rows, the sample's then the ones past it, in the fit's own columns
        var rows = max(nt, span)
        var ahead = rows - nt
        var all = List[Float32](capacity=nf * rows * kx)
        for b in range(nf):  # small-loop(the series: two copies each)
            all.extend(Span(slot[].regressors)[b * nt * kx : (b + 1) * nt * kx])
            if ahead > 0:
                all.extend(Span(future)[b * ahead * kx : (b + 1) * ahead * kx])
        job.req.uc_x = job.keep(uc_columns(slot[].spec, all, nf * rows))
        job.req.uc_rows = rows
    job.req.uc_method = info
    job.req.uc_from = start
    job.req.uc_span = span
    job.mean = List[Float32](length=max(nf * span, 1), fill=nan[DType.float32]())
    job.req.out_mean = Int(job.mean.unsafe_ptr())
    job.status = List[Int32](length=nf, fill=Int32(0))
    job.req.out_status = Int(job.status.unsafe_ptr())
    job.nf = nf
    job.nt = nt
    job.n = n
    return job^


def _uc_predict(slot: _SlotPtr, call: _CallPtr) raises:
    """predict(start, end, dynamic, information_set) / forecast(steps) of a fitted UnobservedComponents (the section
    note), into dst (series x steps float32): the kept in-sample predictions, then RUN's forecasts for the steps past
    the sample; the other information sets and a dynamic prediction are one RUN over the kept series."""
    if not slot[].has_result or len(slot[].scalars) != SS_SCALAR_COUNT:
        raise Error("NotFittedError: This UnobservedComponents instance is not fitted yet. Call 'fit' with "
            + "appropriate arguments before using this estimator.")
    var span = _uc_span(slot, call)
    var first = span[0]
    var count = span[1]
    var nf = Int(slot[].scalars[0])
    var nt = Int(slot[].scalars[1])
    if not call[].dst.dense_host(MEMBER_F32) or call[].dst.rows != nf or call[].dst.cols != count:
        raise Error("ValueError: the prediction buffer holds " + String(nf) + " x " + String(count)
            + " float32 values (series x steps)")
    if len(slot[].b6) != nf * nt:
        raise Error("ValueError: UnobservedComponents.predict: this fit holds no predictions; fit it again")
    var dst = _F32P(unsafe_from_address=call[].dst.data)
    var forecasting = span[2]
    var future = _uc_future(slot, call, forecasting, max(0, first + count - nt))
    # signal_only leaves the regressors' part out: it is one where their coefficients are parameters
    var signal = (_uc_option(call, SS_OPT_UC_FORECAST_SIGNAL if forecasting else SS_OPT_UC_PREDICT_SIGNAL, 0.0) != 0.0
                  and slot[].scalars[5] > 0.0 and slot[].spec[UCS_XS] < Float32(0.0))
    if not forecasting:
        var from_step = _uc_dynamic(call, first, count, nt)
        var info = Int(_uc_option(call, SS_OPT_UC_INFORMATION, Float64(SS_UC_PREDICTED)))
        if from_step >= 0:
            if info == SS_UCP_SMOOTHED:
                raise Error("NotImplementedError: Dynamic prediction is not available for the smoothed information "
                    + "set: a smoothed state is made from every observation. Use information_set='predicted'.")
            info = SS_UCP_DYNAMIC_FILTERED if info == SS_UCP_FILTERED else SS_UCP_DYNAMIC
        if signal:
            info = (SS_UCP_PREDICTED if info == SS_UC_PREDICTED else info) + SS_UCP_SIGNAL
        if info != SS_UC_PREDICTED and first < nt:
            var span = first + count
            var job = _uc_predict_job(slot, info, max(from_step, 0), span, future)
            _run(call, job)
            for b in range(nf):  # small-loop(the series: one copy of the predictions' words each)
                for j in range(count):
                    dst[unsafe_offset=b * count + j] = job.mean[b * span + first + j]
            return
    var inside = max(0, min(first + count, nt) - first)  # the columns of the kept in-sample block
    for b in range(nf):  # small-loop(the series: one copy of the kept words each)
        for j in range(inside):
            dst[unsafe_offset=b * count + j] = slot[].b6[b * nt + first + j]
    if inside == count:
        return
    # the steps past the sample: forecast steps 1 .. ahead from the last filtered state, the first `skip` not asked
    var ahead = first + count - nt
    var skip = max(0, first - nt)
    var job = _uc_forecast_job(slot, ahead, future^)
    if signal:  # the coefficients read as 0: the last filtered state holds no part of the regressors
        var k = Int(slot[].scalars[2])
        var kx = Int(slot[].scalars[5])
        var params = slot[].b0.copy()
        for b in range(nf):  # small-loop(the series' coefficients)
            for j in range(k - kx, k):
                params[b * k + j] = Float32(0.0)
        job.req.iv0 = job.keep(params^)
    _run(call, job)
    for b in range(nf):  # small-loop(the series: one copy of the forecast's words each)
        for j in range(count - inside):
            dst[unsafe_offset=b * count + inside + j] = job.mean[b * ahead + skip + j]


def _predict(slot: _SlotPtr, call: _CallPtr) raises:
    """A filter's query: MEMBER_FAMILY_QUERY with `call.block` the method (module note); the results stay in the
    state for the core's RESULT."""
    var kind = slot[].kind
    if kind == SS_MEMBER_UC:
        _uc_predict(slot, call)  # predict(start, end) / forecast(steps) of the fitted structural model
        return
    if (call[].flags & MEMBER_FAMILY_QUERY) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _class_name(kind) + " member's methods are queries (filter 0, smooth 1, "
            + "loglikelihood 2, filter_information 3, filter_update 4)")
    var query = call[].block
    if query < SS_QUERY_FILTER or query > SS_QUERY_UPDATE or (kind != SS_MEMBER_KALMAN
            and query != SS_QUERY_FILTER and query != SS_QUERY_LOGLIK):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: " + _class_name(kind) + " has no query " + String(query))
    if query == SS_QUERY_UPDATE:
        var opts = _options(call)
        var x = List[Float32]()
        var m = 0
        var model = ss_update_model(slot, _F64P(unsafe_from_address=opts[0]), opts[1], x, m)
        var job = ss_kalman_job(_SlotPtr(unsafe_from_address=Int(Pointer(to=model))),
                                MemberMatrix(Int(x.unsafe_ptr()), 2, m, MEMBER_F32), query,
                                _F64P(unsafe_from_address=opts[0]), 0)
        _run(call, job)
        # both are read through addresses above (`ss_kalman_job` reads every field of the model, the run its arrays):
        # the whole value is named, since Mojo ends each field of a struct at that field's own last use
        _ = len(x)
        _ = model^
        _update_keep(slot, job^)
    elif kind == SS_MEMBER_KALMAN:
        var opts = _options(call)
        var job = ss_kalman_job(slot, call[].x, query, _F64P(unsafe_from_address=opts[0]), opts[1])
        _there_tested(call, "KalmanFilter." + _method_name(query))
        _leave_there(call, job)
        _run(call, job)
        _filter_keep(slot, job^)
    else:
        var opts = _options(call)
        var job = ss_nonlinear_job(slot, call[].x, query, _F64P(unsafe_from_address=opts[0]), opts[1])
        _there_tested(call, _class_name(kind) + "." + _method_name(query))
        _leave_there(call, job)
        _run(call, job)
        _filter_keep(slot, job^)
    slot[].b_single = call[].x.steps <= 0  # lane doors-data D2: one filter unless X came with its steps (rank 3)


def _fit(slot: _SlotPtr, call: _CallPtr) raises:
    """UnobservedComponents.fit: the series is the core's aux lending of endog (`call.y`)."""
    if slot[].kind != SS_MEMBER_UC:
        member_unsupported(_class_name(slot[].kind), MEMBER_OP_FIT)
    if call[].fit_output != 0:
        member_unsupported(_class_name(slot[].kind), call[].fit_output)
    if (call[].flags & MEMBER_SEEDS_LENT) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: UnobservedComponents fits the endog it was made with: make it by name (mojolearn_estimator_new_named)")
    var opts = _options(call)
    var job = ss_structural_job(slot, call[].y, _F64P(unsafe_from_address=opts[0]), opts[1])
    # the series, which predict's filtered, smoothed and dynamic forms filter again: one copy per fit
    var endog = walk_take_f32(call[].y, "UnobservedComponents", "endog", job.nf * job.nt)
    _run(call, job)
    var par_cov = List[Float32]()
    var par_se = List[Float32]()
    _uc_covariance(call, job, endog, Int(_uc_option(call, SS_OPT_UC_COV, Float64(SS_UCC_NONE))), par_cov, par_se)
    # every refusal is above: a refused fit keeps the previous one
    slot[].par_cov = par_cov^
    slot[].par_se = par_se^
    slot[].endog = endog^
    _uc_keep(slot, job^)


# ---------------------------------------------------------------- THE INTERMEDIATE RESULTS' BLOCKS (task T10)


def _x_name(which: Int) -> String:
    """The statsmodels name of intermediate result `which` (SS_XB_*)."""
    var names: List[String] = ["forecasts_error", "forecasts_error_cov", "kalman_gain", "predicted_state",
                               "predicted_state_cov", "llf_obs", "smoothed_state_disturbance"]
    return names[which]


def _x_keyword(which: Int) -> String:
    """The keyword that asks intermediate result `which` (SS_XB_*)."""
    var words: List[String] = ["return_innovations", "return_innovations", "return_gain", "return_predicted",
                               "return_predicted", "return_loglik_terms", "return_smoothed_disturbance"]
    return words[which]


def _x_bit(which: Int) -> Int:
    """The SS_ASK_* bit of intermediate result `which` (SS_XB_*)."""
    var bits: List[Int] = [SS_ASK_INNOV, SS_ASK_INNOV, SS_ASK_GAIN, SS_ASK_PRED, SS_ASK_PRED, SS_ASK_LLT,
                           SS_ASK_SDIST]
    return bits[which]


def _x_list_ptr(slot: _SlotPtr, which: Int) -> Int:
    """The address of the kept words of intermediate result `which` (0 when the list is empty)."""
    if which == SS_XB_INNOV:
        return Int(slot[].x_innov.unsafe_ptr()) if len(slot[].x_innov) > 0 else 0
    if which == SS_XB_SCOV:
        return Int(slot[].x_scov.unsafe_ptr()) if len(slot[].x_scov) > 0 else 0
    if which == SS_XB_GAIN:
        return Int(slot[].x_gain.unsafe_ptr()) if len(slot[].x_gain) > 0 else 0
    if which == SS_XB_PMEAN:
        return Int(slot[].x_pmean.unsafe_ptr()) if len(slot[].x_pmean) > 0 else 0
    if which == SS_XB_PCOV:
        return Int(slot[].x_pcov.unsafe_ptr()) if len(slot[].x_pcov) > 0 else 0
    if which == SS_XB_LLT:
        return Int(slot[].x_llt.unsafe_ptr()) if len(slot[].x_llt) > 0 else 0
    return Int(slot[].x_sdist.unsafe_ptr()) if len(slot[].x_sdist) > 0 else 0


def _uc_posdef_kept(slot: _SlotPtr) -> Int:
    """The fitted structural model's k_posdef: its states with noise."""
    return Int(slot[].spec[UCS_NQ]) if len(slot[].spec) > UCS_NQ else 0


def _uc_x_shape(slot: _SlotPtr, which: Int) -> Tuple[Int, Int]:
    """(rows, columns) of the structural fit's intermediate result `which` in statsmodels' layout, series stacked:
    forecasts_error, forecasts_error_cov and llf_obs n_series x nobs; kalman_gain (n_series * k_states) x nobs;
    predicted_state (n_series * k_states) x (nobs + 1); predicted_state_cov (n_series * k_states^2) x (nobs + 1);
    smoothed_state_disturbance (n_series * k_posdef) x nobs."""
    var nf = Int(slot[].scalars[0])
    var nt = Int(slot[].scalars[1])
    var n = Int(slot[].scalars[3])
    if which == SS_XB_GAIN:
        return (nf * n, nt)
    if which == SS_XB_PMEAN:
        return (nf * n, nt + 1)
    if which == SS_XB_PCOV:
        return (nf * n * n, nt + 1)
    if which == SS_XB_SDIST:
        return (nf * _uc_posdef_kept(slot), nt)
    return (nf, nt)


def _x_uc_view(slot: _SlotPtr, which: Int) raises -> MemberMatrix:
    """The structural fit's intermediate result `which` as an attribute block, or as a block of the state walk (which
    holds only the asked ones, `_uc_walk`; an asked one is its words even when it has no rows). An attribute not asked
    by the fit is refused in words naming its keyword."""
    var shape = _uc_x_shape(slot, which)
    var asked = (slot[].x_asked & _x_bit(which)) != 0
    if not asked:
        raise Error("AttributeError: UnobservedComponentsResults." + _x_name(which) + " was not kept: fit with "
            + _x_keyword(which) + "=True to keep it")
    var addr = _x_list_ptr(slot, which)
    if addr == 0:
        return MemberMatrix(0, 0, shape[1], MEMBER_F32)  # an asked result of no rows (k_posdef 0)
    return MemberMatrix(addr, shape[0], shape[1], MEMBER_F32)


def _x_filter_view(slot: _SlotPtr, which: Int) raises -> MemberMatrix:
    """A filter call's intermediate result `which` as its RESULT field, in pykalman's time-first shapes beside the
    filtered means (the `_export` note): one filter (T, m), (T, m, m), (T, n, m), (T + 1, n), (T + 1, n, n), (T,);
    n_filters filters the same with a leading n_filters axis. The core leaves out a field its keyword did not ask, so
    one not kept here is a defect, refused in words."""
    if (slot[].x_asked & _x_bit(which)) == 0 or _x_list_ptr(slot, which) == 0:
        raise Error("ValueError: mojolearn core: " + _class_name(slot[].kind) + ".filter kept no " + _x_name(which)
            + ": call filter with " + _x_keyword(which) + "=True")
    var addr = _x_list_ptr(slot, which)
    var nt = slot[].b_nt
    var n = slot[].b0_cols
    var m = slot[].b_m
    var single = slot[].b_single
    var nf = slot[].b0_rows // nt if nt > 0 else 0
    var steps = nt + 1 if (which == SS_XB_PMEAN or which == SS_XB_PCOV) else nt
    var w = m
    if which == SS_XB_SCOV:
        w = m * m
    elif which == SS_XB_GAIN:
        w = n * m
    elif which == SS_XB_PMEAN:
        w = n
    elif which == SS_XB_PCOV:
        w = n * n
    elif which == SS_XB_LLT:
        w = 1
    var view: MemberMatrix
    if single:
        view = MemberMatrix(addr, steps, w, MEMBER_F32)
        if which == SS_XB_SCOV:
            view.steps = m  # (T, m, m)
        elif which == SS_XB_GAIN:
            view.steps = n  # (T, n, m)
        elif which == SS_XB_PCOV:
            view.steps = n  # (T + 1, n, n)
        elif which == SS_XB_LLT:
            view.steps = -1  # (T,)
        return view^
    view = MemberMatrix(addr, nf, steps * w, MEMBER_F32)
    if which == SS_XB_SCOV or which == SS_XB_PCOV:
        view.steps = MEMBER_STEPS_RANK4_BASE - steps  # (B, steps, s, s)
    elif which == SS_XB_GAIN:
        view.steps = MEMBER_STEPS_RANK4_BASE - (steps + n * MEMBER_STEPS_RANK4_SPAN)  # (B, T, n, m)
    elif which != SS_XB_LLT:
        view.steps = steps  # (B, steps, w)
    return view^


def _x_uc_import(slot: _SlotPtr, which: Int, x: MemberMatrix) raises:
    """One intermediate result block of a structural state walk read back (`_uc_import`): the walk holds only the
    results its fit was asked to keep (`_uc_walk`), so a block that comes was asked (it may hold no rows: k_posdef 0)
    and one that does not come was not."""
    var words = walk_take_f32(x, "UnobservedComponents", _x_name(which))
    slot[].x_asked |= _x_bit(which)
    if which == SS_XB_INNOV:
        slot[].x_innov = words^
    elif which == SS_XB_SCOV:
        slot[].x_scov = words^
    elif which == SS_XB_GAIN:
        slot[].x_gain = words^
    elif which == SS_XB_PMEAN:
        slot[].x_pmean = words^
    elif which == SS_XB_PCOV:
        slot[].x_pcov = words^
    elif which == SS_XB_LLT:
        slot[].x_llt = words^
    else:
        slot[].x_sdist = words^


def _x_uc_complete(slot: _SlotPtr) -> Bool:
    """Every asked intermediate result of a loaded structural state holds its fit's words (`_uc_x_shape`)."""
    for which in range(SS_XB_SDIST + 1):  # small-loop(the seven intermediate results)
        if (slot[].x_asked & _x_bit(which)) == 0:
            continue
        var shape = _uc_x_shape(slot, which)
        var count = 0
        if which == SS_XB_INNOV:
            count = len(slot[].x_innov)
        elif which == SS_XB_SCOV:
            count = len(slot[].x_scov)
        elif which == SS_XB_GAIN:
            count = len(slot[].x_gain)
        elif which == SS_XB_PMEAN:
            count = len(slot[].x_pmean)
        elif which == SS_XB_PCOV:
            count = len(slot[].x_pcov)
        elif which == SS_XB_LLT:
            count = len(slot[].x_llt)
        else:
            count = len(slot[].x_sdist)
        if count != shape[0] * shape[1]:
            return False
    return True


def _export(slot: _SlotPtr, call: _CallPtr) raises:
    """A view of one kept block; the slot owns the words until this state's next call or free."""
    if (slot[].kind == SS_MEMBER_EKF or slot[].kind == SS_MEMBER_UKF) and call[].block == SETTINGS_IMPORT_CONTENT_BLOCK:
        # the digest of a filter's own programs, taken at NEW (0 x 0 for the built-in models); by name, and before any call
        call[].dst = MemberMatrix(Int(slot[].content.unsafe_ptr()), 1 if len(slot[].content) > 0 else 0, len(slot[].content), MEMBER_U8)
        call[].out_cols = 1
        return
    if not slot[].has_result:
        if slot[].kind == SS_MEMBER_UC:
            raise Error("NotFittedError: This UnobservedComponents instance is not fitted yet. Call 'fit' with "
                + "appropriate arguments before using this estimator.")
        raise Error("ValueError: mojolearn core: " + _class_name(slot[].kind) + " has no results yet: call a method")
    var block = call[].block
    var uc = slot[].kind == SS_MEMBER_UC
    var stays = call[].dst.home == MEMBER_HOME_HANDOFF  # (lane w1180: the core's mark, read before `dst` is the answer)
    var walking = (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0 and uc
    if walking:
        # lane w19-core: THE STATE WALK of a fitted UnobservedComponents (core/member_walk.mojo; was refused "has no
        # block 0", so the C smoke's restore check skipped it): SCALARS, then its eight fitted blocks, which `_uc_import`
        # reads back by name. The filters have no fit (their blocks are a call's last results): no walk
        block = walk_name(_uc_walk(slot), block, "UnobservedComponents")
        call[].block = block
    # lane doors-data D2 (the deleted door statespace_door.mojo `_outputs`, pykalman's shapes): a filter's RESULT fields
    # are "rank": "call" (core/member_result.mojo `member_result_array` rank -2 reads the view's `steps` word). One
    # filter (X of rank 1 or 2): means (T, n), covariances (T, n, n), the log-likelihood a scalar; n_filters filters
    # (X of rank 3): means (B, T, n), covariances (B, T, n, n), log-likelihoods (B,). The words are the same contiguous
    # row-major block either way: only the view's rows / cols / steps say the shape (no copy)
    var single = slot[].b_single
    var nt = slot[].b_nt
    if not uc and nt == 0 and (block == SS_BLOCK_MEAN or block == SS_BLOCK_COV):
        # filter_update's one step (`_update_keep`): the mean (n,), the covariance (n, n)
        var mean = block == SS_BLOCK_MEAN
        call[].dst = MemberMatrix(Int(slot[].b0.unsafe_ptr()) if mean else Int(slot[].b1.unsafe_ptr()),
                                  1 if mean else slot[].b1_rows, slot[].b0_cols, MEMBER_F32)
        if mean:
            call[].dst.steps = -1  # rank 1
    elif block == SS_BLOCK_MEAN and not uc and not single and nt > 0:
        var nf = slot[].b0_rows // nt
        call[].dst = MemberMatrix(Int(slot[].b0.unsafe_ptr()), nf, nt * slot[].b0_cols, MEMBER_F32)
        call[].dst.steps = nt  # rank 3 (B, T, n)
    elif block == SS_BLOCK_MEAN:
        call[].dst = MemberMatrix(Int(slot[].b0.unsafe_ptr()), slot[].b0_rows, slot[].b0_cols, MEMBER_F32)
    elif block == SS_BLOCK_COV and not uc and not single and nt > 0:
        var nf = slot[].b1_rows // nt
        call[].dst = MemberMatrix(Int(slot[].b1.unsafe_ptr()), nf, nt * slot[].b1_cols, MEMBER_F32)
        call[].dst.steps = MEMBER_STEPS_RANK4_BASE - nt  # rank 4 (B, T, n, n): member_result_array's square form
    elif block == SS_BLOCK_COV and not uc:
        call[].dst = MemberMatrix(Int(slot[].b1.unsafe_ptr()), slot[].b1_rows, slot[].b1_cols, MEMBER_F32)
        call[].dst.steps = slot[].b0_cols  # rank 3 (T, n, n)
    elif block == SS_BLOCK_COV:
        call[].dst = MemberMatrix(Int(slot[].names.unsafe_ptr()), 1, len(slot[].names), MEMBER_F64)
    elif block == SS_BLOCK_LL:
        call[].dst = MemberMatrix(Int(slot[].b2.unsafe_ptr()), slot[].b2_rows, slot[].b2_cols, MEMBER_F32)
        if not uc:
            call[].dst.steps = -2 if single else -1  # one filter: a scalar; several: (B,)
    elif block == SS_BLOCK_RET and uc:
        call[].dst = MemberMatrix(Int(slot[].b3.unsafe_ptr()), slot[].b2_rows, 2, MEMBER_F32)
    elif block == SS_BLOCK_STATE and uc:
        call[].dst = MemberMatrix(Int(slot[].b4.unsafe_ptr()), slot[].b4_rows, slot[].b_cols_uc, MEMBER_F32)
    elif block == SS_BLOCK_SCOV and uc:
        call[].dst = MemberMatrix(Int(slot[].b5.unsafe_ptr()), slot[].b5_rows, slot[].b_cols_uc, MEMBER_F32)
    elif block == SS_BLOCK_PRED and uc:
        call[].dst = MemberMatrix(Int(slot[].b6.unsafe_ptr()), slot[].b0_rows, slot[].b_cols_uc, MEMBER_F32)
    elif block == SS_BLOCK_ENDOG and uc:
        call[].dst = MemberMatrix(Int(slot[].endog.unsafe_ptr()), slot[].b0_rows, slot[].b_cols_uc, MEMBER_F32)
    elif block == SS_BLOCK_SPEC and uc:
        call[].dst = MemberMatrix(Int(slot[].spec.unsafe_ptr()), 1, len(slot[].spec), MEMBER_F32)
    elif block == SS_BLOCK_EXOG and uc:
        var kx = Int(slot[].scalars[5])
        call[].dst = MemberMatrix(Int(slot[].regressors.unsafe_ptr()), len(slot[].regressors) // max(kx, 1), kx, MEMBER_F32)
    elif block == SS_BLOCK_NAMES and uc:
        if len(slot[].labels) == 0:
            for i in range(len(slot[].names)):  # small-loop(the parameters' names, at the first read after a fit)
                slot[].labels.extend(uc_name(slot[].names[i]).as_bytes())
                slot[].labels.append(UInt8(0))
        call[].dst = MemberMatrix(Int(slot[].labels.unsafe_ptr()), 1, len(slot[].labels), MEMBER_U8)
    elif uc and (block == SS_BLOCK_PAR_COV or block == SS_BLOCK_PAR_SE):
        if len(slot[].par_se) == 0:
            raise Error("AttributeError: UnobservedComponentsResults."
                + ("cov_params_default" if block == SS_BLOCK_PAR_COV else "bse") + " was not made: fit with cov_type "
                + "'opg', 'oim', 'approx', 'robust' or 'robust_approx'")
        if block == SS_BLOCK_PAR_COV:
            call[].dst = MemberMatrix(Int(slot[].par_cov.unsafe_ptr()), slot[].b0_rows * slot[].b0_cols, slot[].b0_cols, MEMBER_F32)
        else:
            call[].dst = MemberMatrix(Int(slot[].par_se.unsafe_ptr()), slot[].b0_rows, slot[].b0_cols, MEMBER_F32)
    elif not uc and block >= SS_XFIRST_FILTER and block <= SS_XFIRST_FILTER + SS_XB_LLT:
        call[].dst = _x_filter_view(slot, block - SS_XFIRST_FILTER)  # task T10: a filter's asked results
    elif uc and block >= SS_XFIRST_UC and block <= SS_XFIRST_UC + SS_XB_SDIST:
        call[].dst = _x_uc_view(slot, block - SS_XFIRST_UC)  # task T10: the fit's asked results
    elif block == MEMBER_BLOCK_SCALARS and uc:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, SS_SCALAR_COUNT, MEMBER_F64)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _class_name(slot[].kind) + " member has no block " + String(block))
    if len(slot[].left) > 0:
        # a filter's answer in a slot (`_leave_there`): the view above over its words, wherever they lie
        var which = SS_LEFT_X + block - SS_XFIRST_FILTER if block >= SS_XFIRST_FILTER else block - SS_BLOCK_MEAN
        _left_view(slot, which, stays, call[].dst)
    call[].out_cols = _uc_walk_count(slot) if uc else 3


def _uc_walk_count(slot: _SlotPtr) -> Int:
    """The blocks of this fitted state's walk (`_uc_walk`): the ten a default fit has, one more with regressors and one per
    intermediate result its fit kept."""
    var count = SS_UC_WALK_FITTED + (1 if len(slot[].regressors) > 0 else 0) + (2 if len(slot[].par_se) > 0 else 0)
    for which in range(SS_XB_SDIST + 1):  # small-loop(the seven intermediate results)
        if (slot[].x_asked & _x_bit(which)) != 0:
            count += 1
    return count


def _uc_walk(slot: _SlotPtr) -> List[Int]:
    """THE STATE WALK of a fitted UnobservedComponents (lane w19-core): SCALARS first (the fit's shape words), then the
    variances, the name codes, llf / aic / bic / nobs_effective, iterations / converged, the smoothed states and their
    covariances, the one-step-ahead predictions (2026-12-15: predict's in-sample part): the walk of a default fit, as
    before task T10. Then each intermediate result the fit was asked to keep (task T10; audit w530-t10a: one not asked
    has no block, so a default fit's saved state and its digest are what they were; `_uc_import` reads an absent block
    as not asked)."""
    var names: List[Int] = [MEMBER_BLOCK_SCALARS, SS_BLOCK_MEAN, SS_BLOCK_COV, SS_BLOCK_LL, SS_BLOCK_RET,
                            SS_BLOCK_STATE, SS_BLOCK_SCOV, SS_BLOCK_PRED, SS_BLOCK_ENDOG, SS_BLOCK_SPEC]
    if len(slot[].regressors) > 0:
        names.append(SS_BLOCK_EXOG)
    if len(slot[].par_se) > 0:  # (a fit with cov_type)
        names.append(SS_BLOCK_PAR_COV)
        names.append(SS_BLOCK_PAR_SE)
    for which in range(SS_XB_SDIST + 1):  # small-loop(the seven intermediate results)
        if (slot[].x_asked & _x_bit(which)) != 0:
            names.append(SS_XFIRST_UC + which)
    return names^


def _uc_import(slot: _SlotPtr, call: _CallPtr) raises:
    """THE STATE WALK of an UnobservedComponents read back (lane w19-core; core/member_walk.mojo): each block by the
    name `_export` answered into the fields `_uc_keep` fills, SCALARS first (a new fit); MEMBER_IMPORT_DONE checks every
    block against the scalars' shape (series, steps, k, states) and marks the state fitted. No RUN. One copy per
    block."""
    comptime _UC = "UnobservedComponents"
    var block = call[].block
    var x = call[].x
    var rows = x.rows if x.rows > 0 else 0
    var cols = x.cols if x.cols > 0 else 0
    if block == MEMBER_BLOCK_SCALARS:
        var words = walk_take_scalars(x, _UC, SS_SCALAR_COUNT)
        slot[].has_result = False
        slot[].scalars = words^
        slot[].b6 = List[Float32]()  # (2026-12-15) a walk without its predictions block is refused at DONE
        slot[].endog = List[Float32]()
        slot[].spec = List[Float32]()
        slot[].regressors = List[Float32]()
        slot[].labels = List[UInt8]()
        slot[].par_cov = List[Float32]()
        slot[].par_se = List[Float32]()
        # (task T10) the intermediate results: none until their blocks come (a walk saved before them has none)
        slot[].x_asked = 0
        slot[].x_innov = List[Float32]()
        slot[].x_scov = List[Float32]()
        slot[].x_gain = List[Float32]()
        slot[].x_pmean = List[Float32]()
        slot[].x_pcov = List[Float32]()
        slot[].x_llt = List[Float32]()
        slot[].x_sdist = List[Float32]()
    elif len(slot[].scalars) != SS_SCALAR_COUNT:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + _UC + " state imports its scalars block first")
    elif block == SS_BLOCK_MEAN:
        slot[].b0 = walk_take_f32(x, _UC, "variances")
        slot[].b0_rows = rows
        slot[].b0_cols = cols
    elif block == SS_BLOCK_COV:
        slot[].names = walk_take_f64(x, _UC, "name codes")
    elif block == SS_BLOCK_LL:
        slot[].b2 = walk_take_f32(x, _UC, "criteria")
        slot[].b2_rows = rows
        slot[].b2_cols = cols
    elif block == SS_BLOCK_RET:
        slot[].b3 = walk_take_f32(x, _UC, "iterations")
    elif block == SS_BLOCK_STATE:
        slot[].b4 = walk_take_f32(x, _UC, "smoothed states")
        slot[].b4_rows = rows
        slot[].b_cols_uc = cols
    elif block == SS_BLOCK_SCOV:
        slot[].b5 = walk_take_f32(x, _UC, "smoothed state covariances")
        slot[].b5_rows = rows
    elif block == SS_BLOCK_PRED:
        slot[].b6 = walk_take_f32(x, _UC, "one-step-ahead predictions")
    elif block == SS_BLOCK_ENDOG:
        slot[].endog = walk_take_f32(x, _UC, "endog")
    elif block == SS_BLOCK_SPEC:
        slot[].spec = walk_take_f32(x, _UC, "model words")
    elif block == SS_BLOCK_EXOG:
        slot[].regressors = walk_take_f32(x, _UC, "exog")
    elif block == SS_BLOCK_PAR_COV:
        slot[].par_cov = walk_take_f32(x, _UC, "the parameters' covariance")
    elif block == SS_BLOCK_PAR_SE:
        slot[].par_se = walk_take_f32(x, _UC, "the parameters' standard errors")
    elif block >= SS_XFIRST_UC and block <= SS_XFIRST_UC + SS_XB_SDIST:
        _x_uc_import(slot, block - SS_XFIRST_UC, x)  # task T10
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an " + _UC + " member imports no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    var nf = Int(slot[].scalars[0])
    var nt = Int(slot[].scalars[1])
    var k = Int(slot[].scalars[2])
    var n = Int(slot[].scalars[3])
    if (nf < 1 or slot[].b0_rows != nf or slot[].b0_cols != k or len(slot[].names) != k or slot[].b2_rows != nf
            or slot[].b2_cols != 4 or len(slot[].b2) != nf * 4 or len(slot[].b3) != nf * 2
            or slot[].b4_rows != nf * n or slot[].b5_rows != nf * n * n or slot[].b_cols_uc != nt
            or len(slot[].b4) != nf * n * nt or len(slot[].b5) != nf * n * n * nt or len(slot[].b6) != nf * nt
            or len(slot[].endog) != nf * nt or not uc_spec_whole(slot[].spec, n, k, Int(slot[].scalars[5]))
            or len(slot[].regressors) != nf * nt * Int(slot[].scalars[5])
            or (len(slot[].par_se) != 0 and len(slot[].par_se) != nf * k) or len(slot[].par_cov) != len(slot[].par_se) * k
            or not _x_uc_complete(slot)):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a loaded " + _UC + " state needs its scalars and its nine fitted blocks in the fit's "
            + "sizes (series, steps, k, states), its regressors when it has them, and each intermediate result it kept; a "
            + "state saved by 0.9.1 has fewer: fit it again")
    slot[].has_result = True


def _capabilities(kind: Int) -> Int:
    if kind == SS_MEMBER_UC:
        return _UC_CAPABILITIES
    return _FILTER_CAPABILITIES


def _statespace_member(operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        call[].reads = MEMBER_READS_RESULT_THERE | MEMBER_READS_UNFITTED
        if call[].state == 0:
            return _CAPABILITIES
        var probe = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
        if probe[].kind != SS_MEMBER_UC and member_handoff_route(call[].route):
            # a filter's queries read their observations in a slot (statespace/device.mojo `_up`) and leave their results in
            # slots of the state (`_leave_there`)
            return _capabilities(probe[].kind) | MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_X_QUERY
        return _capabilities(probe[].kind)
    if operation == MEMBER_OP_NEW:
        if not call[].params:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a state-space member takes its kind word and its parameters")
        call[].state = _mint(_new_slot(_F64P(unsafe_from_address=call[].params), call[].param_count))
        return 0
    if operation == MEMBER_OP_FREE:
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        # a fitted UnobservedComponents' predict / forecast is sized from its keywords (`_uc_outputs`); every other
        # output of the family is kept in the state and read through a RESULT (the filters) or by name (the
        # structural fit): no dst is sized. One store lookup for a sizing of a state
        if call[].state != 0:
            var sized = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
            if sized[].kind == SS_MEMBER_UC:
                _uc_outputs(sized, call)
                return 0
        call[].out_cols = 0
        call[].out_dtype = MEMBER_F32
        return 0
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
    if operation == MEMBER_OP_PREDICT:
        _predict(slot, call)
    elif operation == MEMBER_OP_FIT:
        _fit(slot, call)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT and slot[].kind == SS_MEMBER_UC:
        _uc_import(slot, call)  # lane w19-core
    else:
        member_unsupported(_class_name(slot[].kind), operation)
    return 0


def statespace_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                         result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the state-space family (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var call = member_call_at(address)
        var handed = MemberHanded(call, operation, "state-space")  # (one compare for observations in host words)
        var word = 0
        try:
            word = _statespace_member(operation, address)
        finally:
            handed.close(call)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
