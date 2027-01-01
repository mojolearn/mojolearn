# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""LogisticRegression as a MEMBER (core/member_abi.mojo, schema v2).

One entry, `logistic_member_v2`, named by the family's route rows
(glm/member_route_rows_fam2a.mojo). It runs the family's
existing typed RUN (glm/logistic_route.mojo `logistic_fit_run` /
`logistic_query_run`) through the QN entry the route holds in `entry` (the
route LogisticRegression's own doors resolve, packed by
`logistic_route_pack`; every image answers the class-code query, the host
one since lane mf-img3). No kernel is touched; no other route slot is read.

Kind 1, QNRegressor, is core/qn_regressor_member.mojo (its own words, views
and blocks; this entry hands it every kind-1 NEW and every state it minted).

MEMBER_OP_NEW parameters (Float64 words, count 10): [0] kind (0
LogisticRegression), [1] fit_intercept (0 / 1), [2] l1 strength, [3] l2
strength (both as the estimator's own C / penalty / l1_ratio checks produce
them), [4] max_iter, [5] linesearch_max_iter, [6] lbfgs_memory, [7]
penalty_normalized (0 / 1), [8] the gradient tolerance (`tol`), [9] the
change tolerance (`tol * 0.01`, computed by the estimator's own check).
A class_weight (lane mf-adm3) is a tail from word 10
(core/member_class_weight.mojo): 'balanced', or a dict's table over the
caller's codes. FIT then fits on the door's row weights (sample weights,
or ones, times each row's class weight: `member_cw_rows`, the body of
bindings/logistic_native_door.mojo `_row_weights`).

Classifier (MEMBER_CAN_CLASSIFIER): `y` holds the class CODES 0..classes-1 as
a host int64 column (MEMBER_I64; int32 and float32 codes are also read), and
`call.classes` is the class count at FIT (at least two). PREDICT writes int64
codes (the QN entries' own output word) to `dst`, rows x 1. DECISION writes
float32 scores, rows x 1 for two classes, rows x classes for more.
PREDICT_PROBA writes float64 probabilities, rows x 2 for two classes, rows x
classes for more. SCORE is the mean accuracy of the predicted codes against
`y` (the same codes), weighted by the sample weights given. Views: X dense row-major host float32;
or, under MEMBER_X_CSR, the core's CSR block (a sparse X, whose stored entries
alone are read: glm/impl/qn/sparse_x.mojo); sample weights host float32, one
per row. A device-home view, a column index
and a nonzero `fit_output` are refused in words; a host row index of the whole
X on a GPU route is a model-selection fold taken on the device (`_fold_op`).
REMOVED (audit w90a-seq, 2026-12-14): THE RESIDENT FOLD (`_resident`, a
device-home X store and fold index read through the fold entry in
`route.second`), which only the deleted Python model selection built and no
C row sets (recoverable at 8a1969680c). Three classes or more take an l1
strength as two do (`_fit`). Flags: MEMBER_W_TESTED (FIT: the
weights are the door's admitted final row weights: no scan, no class-weight
tail) and MEMBER_PROBA_LOG (PREDICT_PROBA: log(p), predict_log_proba).

MEMBER_CAN_TEST_ROWS: every operation that reads X refuses a NaN or an
infinity itself (the QN entries' finite status word, host and device, fit and
query); at FIT the sample weights and float32 codes are scanned here (one
parallel pass each, core/host_finite_scan.mojo), and float32 codes at SCORE.
OUTPUTS answers `out_dtype`: PREDICT int64, DECISION float32, PREDICT_PROBA
float64.

Fitted-state blocks (EXPORT / IMPORT), in index order:
0 `MEMBER_BLOCK_COEF` float32 targets x features (targets = 1 for two
classes, else classes); 1 `MEMBER_BLOCK_INTERCEPT` float32 1 x targets
(zeros without an intercept); 2 `MEMBER_BLOCK_SCALARS` float64 [n_iter,
objective, retcode, features, classes]; 3 `MEMBER_BLOCK_FAMILY` float32
1 x ((features + intercept) * targets), the solver's weight block `_w`; then,
only when the fit kept one (store_history=True, the FIT option word 1; lane
w530-t11), 4 `MEMBER_BLOCK_HISTORY` float64 iterations x 4 [objective,
gradient norm, step, line-search evaluations] (core/member_history.mojo).
An
import needs the scalars and the weight block; coef and intercept are derived
from the weight block (a parallel copy, at the first export of either).

The fitted state is OWNED here, in a process-wide store of fixed chunks: a
slot never moves once minted, so a fit or predict runs on its slot without
the store's lock; the lock covers only mint, free and the handle lookup.
Serial by nature here: the store's bookkeeping. The code cast splits its rows
across the host's workers, as the library's accuracy does.
"""
from std.memory import unsafe_memcpy
from core.admitted_refusals import admitted_finite_refuse, admitted_finite_wording
from core.host_finite_scan import host_all_finite_f32
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from glm.logistic_model_state import LogisticFitLayout, logistic_fit_target_count, logistic_publish_coefficients
from glm.logistic_native_api import (
    QnFitRequest, QnQueryRequest, QN_NATIVE_DECISION, QN_NATIVE_BINARY, QN_NATIVE_MULTICLASS, QN_NATIVE_PROBA,
)
from glm.logistic_route import LogisticRoute, logistic_route_view, logistic_fit_run, logistic_query_run
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_PREDICT_PROBA, MEMBER_OP_DECISION, MEMBER_OP_SCORE, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT,
    MEMBER_GIL_FREE, MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_PREDICT_PROBA, MEMBER_CAN_DECISION,
    MEMBER_CAN_SCORE, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_CAN_SAMPLE_WEIGHT, MEMBER_CAN_COEF,
    MEMBER_CAN_CLASSIFIER, MEMBER_CAN_TEST_ROWS, MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE, MemberMatrix,
    MEMBER_BLOCK_COEF, MEMBER_BLOCK_INTERCEPT, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX,
    MEMBER_IMPORT_DONE, MEMBER_FAMILY_QUERY, MEMBER_BLOCK_HISTORY, member_call_from_spans, member_unsupported,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.abi.abi_finite import MEMBER_W_TESTED
from core.abi.abi_calls import MEMBER_PROBA_LOG
from checks.numerics import ftz
from core.fit_history import FitHistory
from core.member_history import fit_option, history_asked, history_export, history_import, history_walk_count
from core.member_convert import member_convert  # w31-pa: int32 codes narrowed from the int64 predict
from core.seam_metrics import seam_score_accuracy  # the library's one accuracy body
from core.seam_metrics import seam_score_accuracy_weighted  # lane w1047: score(sample_weight=)
from core.member_refusals import member_not_fitted as _not_fitted, member_whole_views as _whole
from core.member_refusals import member_score_weights, member_weight_rows
from glm.linear_refusals import linear_index_bounds, linear_rows_bound
from core.abi.abi_core import MEMBER_CAN_WEIGHTED_SCORE
from core.device_route import DEVICE_GPU
from core.member_fold_x import MemberFoldX, member_fold_x_open, member_fold_x_finish, member_fold_take_view, member_fold_store_ready
from core.abi.abi_residency import MEMBER_CODES_OF_DECISION, MEMBER_DEVICE_DST_PREDICT, MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_X_PREDICT
from core.abi.abi_sparse import MEMBER_CAN_X_CSR
from core.abi.abi_core import MEMBER_CAN_NOTICES, MEMBER_BLOCK_NOTICES
from core.member_notices import member_notice_add, MEMBER_NOTICE_WORDS
from core.member_notice_code_sag_max_iter import MEMBER_NOTICE_SAG_MAX_ITER
from core.member_handed_dst import MemberHandedDst, member_second_there
from core.abi.abi_residency import MEMBER_DEVICE_Y_FIT  # lane w1090
from core.member_predict_dst import MemberLeft, member_call_at
from core.io.io_enter import MemberHanded, member_handoff_enter
from core.io.io_core import member_is_handoff
from core.io.io_core import MemberHandoff, member_x_word
from core.io.io_words import member_y_floats
from core.io.io_enter import member_w_home
from core.member_class_weight_there import member_cw_rows_there  # lane w1090c: class weights of codes in a slot
from core.abi.abi_residency import MEMBER_DEVICE_W_FIT
from core.member_class_weight import MEMBER_CW_HEAD, MEMBER_CW_NONE, member_cw_mode, member_cw_rows, member_cw_given_f64
from glm.qn_regressor_member import qn_regressor_member, qn_regressor_member_owns
from glm.impl.linear_model.qn import (
    QN_SOLVER_NEWTON_CG, QN_SOLVER_NEWTON_CHOLESKY, QN_SOLVER_QUASI, QN_SOLVER_SAG, QN_SOLVER_SAGA, qn_solver_word,
)
from glm.sparse_block import qn_sparse as _sparse
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
# lane w1431: several LogisticRegression members fitted by one request (`_fit_members`)
from core.abi.abi_members import (
    MEMBER_FIT_MEMBERS, MEMBERS_FITTED, member_members_answer, member_members_call, member_members_of,
    member_members_refuse,
)
from core.abi.abi_reads import MEMBER_READS_MEMBERS, MEMBER_READS_SCORE_MEMBERS
from core.device_route import VENDOR_METAL  # lane w1445 (`_score_members`)
from core.abi.abi_members import MembersAt
from glm.qn_members_types import QnCodesMembers
from core.io.io_enter import MemberHandoffSaved
from core.member_fold_x import member_fold_x_close
from core.session_room import session_room  # how many folds' rows one request holds on the device
from glm.qn_members_types import QN_MEMBER_FITTED, QnMembers

#: The schema query of predict_log_proba (core/schema/logistic.json "query": 1; lane M-NB): PREDICT_PROBA with
#: MEMBER_FAMILY_QUERY and call.block 1 is log(p), the same word as MEMBER_PROBA_LOG. (AUDIT M-NB: moved below the
#: imports; it sat between two import statements.)
comptime LOGISTIC_QUERY_LOG = 1

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _PARAMS = 10
# warm_start (lane w520-s1): the FIT option word 0 (core/schema/logistic.json "pack": {"fit_option": 0}), read at the
# fit: the solver starts from the previous fit's weight block when its layout still fits (THE WARM START,
# glm/logistic_native_api.mojo QnFitRequest.warm)
comptime _FIT_OPTION_WARM = 0
# store_history (lane w530-t11): the FIT option word 1 ("pack": {"fit_option": 1}), read once at the fit
# (core/member_history.mojo `history_asked`); the solver keeps 4 columns a row (glm/impl/qn/qn_solvers.mojo)
comptime _FIT_OPTION_HISTORY = 1
comptime _HISTORY_COLUMNS = 4
# solver (lane w999): the FIT option word 2, its spelling's code; 2 is 'liblinear', which serves two classes only
comptime _FIT_OPTION_SOLVER = 2
comptime _SOLVER_LIBLINEAR = 2.0
# 1 and 5: 'saga' and 'sag'; 3 and 4: 'newton-cg' and 'newton-cholesky', the solver's own words (`_solver_word`)
comptime _SOLVER_SAGA = 1.0
comptime _SOLVER_NEWTON_CG = 3.0
comptime _SOLVER_NEWTON_CHOLESKY = 4.0
comptime _SOLVER_SAG = 5.0
# random_state (0: None): the FIT option word 4, the rows 'sag' and 'saga' draw
comptime _FIT_OPTION_SEED = 4
# intercept_scaling: the FIT option word 3, read under 'liblinear' alone (`_bias_value`)
comptime _FIT_OPTION_INTERCEPT_SCALING = 3
# linear_model._QN_LOSS_LOGISTIC / _QN_LOSS_SOFTMAX (bindings/logistic_native_door.mojo)
comptime _LOSS_LOGISTIC = 0
comptime _LOSS_SOFTMAX = 2
comptime _ESTIMATOR = "LogisticRegression"

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]


struct LogisticMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var params: List[Float64]
    var fitted: Bool
    var features: Int
    var classes: Int
    var targets: Int
    var weights: List[Float32]
    var coef: List[Float32]
    var intercepts: List[Float32]
    var published: Bool
    var scalars: List[Float64]
    var history: FitHistory  # store_history (lane w530-t11): the solver's rows, MEMBER_BLOCK_HISTORY
    var notices: List[Float64]  # the last fit's (core/member_notices.mojo), MEMBER_BLOCK_NOTICES

    def __init__(out self):
        self.params = List[Float64]()
        self.fitted = False
        self.features = 0
        self.classes = 0
        self.targets = 0
        self.weights = List[Float32]()
        self.coef = List[Float32]()
        self.intercepts = List[Float32]()
        self.published = False
        self.scalars = List[Float64]()
        self.history = FitHistory()
        self.notices = List[Float64]()

    def intercept(self) -> Bool:
        return self.params[1] != 0.0

    def forget(mut self):
        self.fitted = False
        self.features = 0
        self.classes = 0
        self.targets = 0
        self.weights = List[Float32]()
        self.coef = List[Float32]()
        self.intercepts = List[Float32]()
        self.published = False
        self.scalars = List[Float64]()
        self.history.clear()
        self.notices = List[Float64]()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# LogisticMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same
# refusals; FREE's state is freed after the unlock). V3: the store became MemberStoreTable[LogisticMemberSlot]
# (generation / live moved from the slot to the store's cell); name and version moved together.
# V4 (lane w530-t11, 2026-12-20): the slot gained `history` (store_history's FitHistory). V5 (lane w1289d): `notices`.
comptime _STORE = MemberStore[LogisticMemberSlot, "MojolearnLogisticMemberStoreV5", 5, "logistic", _CHUNK, _INDEX_SPAN]
comptime _SlotP = MutPointer[LogisticMemberSlot, MutUntrackedOrigin]
comptime _CallP = MutPointer[MemberCall, MutUntrackedOrigin]


def _mint(var params: List[Float64]) raises -> Int:
    """A new state holding the parameter words (built here, outside the store's lock; a default state is forgotten)."""
    var state = LogisticMemberSlot()
    state.params = params^
    return _STORE.mint(state^)


def _dense(view: MemberMatrix, dtype: Int, what: String) raises:
    if not view.dense_host(dtype):
        var word = String("float32") if dtype == MEMBER_F32 else (
            String("float64") if dtype == MEMBER_F64 else String("int64"))
        raise Error("TypeError: a LogisticRegression member reads " + what + " as a dense host " + word + " view")


def _x_view(call: _CallP) raises:
    if not _sparse(call):
        _dense(call[].x, MEMBER_F32, "X")


def _codes_view(view: MemberMatrix, rows: Int, what: String) raises:
    """`y` of a classifier member: one column of host codes (int64, int32 or
    float32), one per row."""
    if not (view.dense_host(MEMBER_I64) or view.dense_host(MEMBER_I32) or view.dense_host(MEMBER_F32)):
        raise Error("TypeError: a LogisticRegression member reads " + what
            + " as dense host class codes (int64, int32 or float32)")
    if view.cols != 1:
        raise Error("ValueError: a LogisticRegression member reads " + what + " as one column of class codes")
    if view.rows != rows:
        raise Error("ValueError: X and y have different numbers of rows")


def _code_cast(view: MemberMatrix, dst: Int, rows: Int):
    """int32 / int64 codes -> float32 (exact below 2**24, as the estimator's
    own `codes.astype('<f4')`), rows split across the host's workers."""
    var tasks = host_predict_task_count_work(rows, rows)
    var chunk = host_predict_chunk(rows, tasks)
    var wide = view.dtype == MEMBER_I64
    var source = view.data
    var target = _F32P(unsafe_from_address=dst)

    def task(worker: Int) {imm tasks, imm chunk, imm wide, imm source, imm target, imm rows}:
        var begin = worker * chunk
        var end = min(begin + chunk, rows)
        if wide:
            var codes = _I64P(unsafe_from_address=source)
            for r in range(begin, end):
                target[unsafe_offset=r] = Float32(codes[unsafe_offset=r])
        else:
            var codes = _I32P(unsafe_from_address=source)
            for r in range(begin, end):
                target[unsafe_offset=r] = Float32(codes[unsafe_offset=r])

    host_parallelize(task, tasks)


def _finite(view: MemberMatrix, what: String) raises:
    """The estimator's finite refusal of a host float32 view (one parallel
    pass); integer codes need none."""
    if view.dtype != MEMBER_F32:
        return
    if not host_all_finite_f32(_F32P(unsafe_from_address=view.data), view.rows * view.cols):
        raise Error("ValueError: " + admitted_finite_wording(_ESTIMATOR, what))


def _features_check(slot: _SlotP, cols: Int) raises:
    if cols != slot[].features:
        raise Error("ValueError: X has " + String(cols) + " features, but LogisticRegression is expecting "
            + String(slot[].features) + " features as input.")


def _fitted(slot: _SlotP) raises:
    if not slot[].fitted:
        _not_fitted(_ESTIMATOR)


# REMOVED (audit w90a-seq, 2026-12-14): `_resident` / `_resident_store`, THE RESIDENT FOLD (a device-home X store
# and a device-home int64 fold index, read through the fold entry LOGISTIC_FOLD_ABI in `route.second`), with its
# branches in `_fit`, `_query`, `_query_rows`, `_query_x`, `_score` and the member entry. Only the Python model
# selection's DeviceRows fold route (bindings/, deleted at e8b04101e1) built those views; no C caller builds a
# device-home row index and no C route row sets `route.second` for this family (glm/member_route_rows_fam2a.mojo
# `logistic_route_row`), so the branch was dead. A C search's fold is taken on the device by `_fold_op` (core/
# member_fold_x.mojo), checked by checks/native_tests/logistic_route_fold.mojo. Recoverable at 8a1969680c.


# REMOVED (lane w659): `_warm_start_option`, a second copy of core/member_history.mojo `history_asked` (the same FIT
# option word read, statement for statement); the fit reads warm_start through `history_asked` now. Recoverable at
# d82c7f5103.


def _bias_value(call: _CallP, intercept: Bool) raises -> Float32:
    """The value of the synthetic feature a penalized intercept is the weight of, 0 for an intercept without a penalty.
    Under solver='liblinear' scikit-learn 1.9.1 minimizes liblinear's objective (svm/_base.py `_fit_liblinear`): a column
    whose every value is intercept_scaling joins X, its weight is penalized as the others, and intercept_ is that weight
    times intercept_scaling. The solver takes the value as a number (glm/impl/linear_model/qn.mojo THE PENALIZED
    INTERCEPT); X gains no column. Once per fit; one compare under any other solver."""
    if fit_option(call, _FIT_OPTION_SOLVER) != _SOLVER_LIBLINEAR or not intercept:
        return Float32(0.0)
    var scaling = fit_option(call, _FIT_OPTION_INTERCEPT_SCALING)
    if not (scaling > 0.0):
        raise Error("ValueError: Intercept scaling is " + String(scaling) + " but needs to be greater than 0. To disable "
            + "fitting an intercept, set fit_intercept=False.")
    return Float32(scaling)


def _solver_word(call: _CallP) raises -> Int:
    """The fit request's solver word (glm/impl/linear_model/qn.mojo QN_SOLVER_*) of the solver asked: 'sag' and 'saga' with
    their seed, Newton's method for its two names, else the quasi-Newton solver. Once per fit."""
    var asked = fit_option(call, _FIT_OPTION_SOLVER)
    if asked == _SOLVER_SAG or asked == _SOLVER_SAGA:
        return qn_solver_word(QN_SOLVER_SAG if asked == _SOLVER_SAG else QN_SOLVER_SAGA,
                              Int(fit_option(call, _FIT_OPTION_SEED)))
    if asked == _SOLVER_NEWTON_CG:
        return QN_SOLVER_NEWTON_CG
    return QN_SOLVER_NEWTON_CHOLESKY if asked == _SOLVER_NEWTON_CHOLESKY else QN_SOLVER_QUASI


struct _Gathered(Movable):
    """One member's fit, made ready by `_fit` and NOT run (lane w1431, `_fit_members`): the lone fit's own request and
    everything its addresses name, kept until the request of several members returned; then `_fit_done`'s words."""
    var ready: Bool
    var request: QnFitRequest
    var class_rows: List[Float32]
    var rows_there: List[MemberLeft]
    var w_words: List[Float32]
    var codes: List[Float32]
    var codes_there: MemberLeft
    var info: List[Float32]
    var status: List[Int32]
    var cols: Int
    var classes: Int
    var targets: Int
    var bias: Float32
    #: (lane w1443) a warm start's state as the last fit left it, which making the member ready forgets: given back where
    #: the member is left to its lone fit, which starts from it (`_give_back`)
    var before: Optional[LogisticMemberSlot]

    def __init__(out self):
        self.before = None
        self.ready = False
        self.request = QnFitRequest(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, False, False, 0, 0.0, 0.0, 0.0, 0.0, 0.0)
        self.class_rows = List[Float32]()
        self.rows_there = List[MemberLeft]()
        self.w_words = List[Float32]()
        self.codes = List[Float32]()
        self.codes_there = MemberLeft(MemberHandoff())
        self.info = List[Float32]()
        self.status = List[Int32]()
        self.cols = 0
        self.classes = 0
        self.targets = 0
        self.bias = Float32(0.0)


def _fit_done(slot: _SlotP, call: _CallP, p: List[Float64], iterations: Int, word: Int, bias: Float32, cols: Int,
              classes: Int, targets: Int, loss: Float32, code: Float32) raises:
    """What `_fit` does once the solver wrote the weight block: the finite refusal of X's status `word`, the intercept
    behind a penalized weight, the fitted shape, the SCALARS block (`loss`, `code`: the solver's two info words), the
    notice of a 'sag' / 'saga' fit max_iter cut, the fitted state. One body for a lone fit and for a member of a
    request of several (`_fit_members`)."""
    admitted_finite_refuse(word, _ESTIMATOR)
    if bias != Float32(0.0):
        slot[].weights[cols] = ftz(slot[].weights[cols] * bias)  # intercept_ (two classes: one target)
    slot[].features = cols
    slot[].classes = classes
    slot[].targets = targets
    slot[].scalars = [Float64(iterations), Float64(loss), Float64(code), Float64(cols), Float64(classes)]
    var asked_solver = fit_option(call, _FIT_OPTION_SOLVER)
    if (asked_solver == _SOLVER_SAG or asked_solver == _SOLVER_SAGA) and iterations >= Int(p[4]):
        member_notice_add(slot[].notices, MEMBER_NOTICE_SAG_MAX_ITER)
    slot[].fitted = True


def _fit(slot: _SlotP, call: _CallP, gather: Int = 0) raises:
    """`gather` (lane w1431): 0, a fit. Else the address of a `_Gathered`: the fit is made ready by every statement
    below and its request is KEPT there, not run (`_fit_members` runs it with its set's in one request, and then
    `_fit_done`). One compare a lone fit."""
    if (call[].flags & MEMBER_FIT_MEMBERS) != 0:  # (lane w1431: one bit test a fit; 0 of every lone fit)
        _fit_members(call)
        return
    _whole(call, _ESTIMATOR)
    if call[].fit_output != 0:
        member_unsupported(_ESTIMATOR, call[].fit_output)
    var rows = call[].x.rows
    var cols = call[].x.cols
    _x_view(call)
    _codes_view(call[].y, rows, "y")
    _finite(call[].y, "y")
    var classes = call[].classes
    var targets = logistic_fit_target_count(classes)
    var p = slot[].params.copy()
    if classes > 2 and fit_option(call, _FIT_OPTION_SOLVER) == _SOLVER_LIBLINEAR:
        raise Error("ValueError: The 'liblinear' solver does not support multiclass classification (n_classes >= 3). "
            + "Either use another solver or wrap the estimator in a OneVsRestClassifier to keep applying a "
            + "one-versus-rest scheme.")
    linear_index_bounds(_ESTIMATOR, rows, cols + Int(p[1] != 0.0), targets)
    # (lane w1063: three classes or more take an l1 part as two do, scikit-learn's saga objective: the softmax loss and the
    # penalty over every class's coefficients, never over the intercepts, which lie behind them:
    # glm/impl/qn/sag_steps.mojo)
    # MEMBER_W_TESTED (lane typed-core-L1 wave 4b): the estimator's public
    # door admitted the weights (`admit_weight_words`: finite, one per row)
    # and multiplied its class weights in on its route's table
    # (`label_weights_run`, the door's class-weight route, kept there); the
    # member reads them as they are: no second scan, no class-weight tail.
    var admitted = (call[].flags & MEMBER_W_TESTED) != 0
    var sample = 0
    if call[].weights.rows > 0:
        member_weight_rows(call[].weights, rows, _ESTIMATOR)
        # (lane w1090c) weights in a slot, a negative word: the door tested them where they lie
        # (core/member_handed_y.mojo `handed_weights`), and the entry reads the word (glm/qn_resident.mojo)
        if not admitted and call[].weights.data >= 0:
            _finite(call[].weights, "sample_weight")
        sample = call[].weights.data
    # class_weight (lane mf-adm3): the door's row weights, from this fit's
    # own codes; held until the fit returned.
    # A DICT on the C path (lane core-owed-d) arrives as MEMBER_CW_GIVEN, the core's table over this fit's classes
    # (core/member_class_weight.mojo `member_cw_given_f64`), through the same rows step; one flag test otherwise.
    var class_rows = List[Float32]()
    var given_held = List[Float64]()
    var given = member_cw_given_f64(call[].flags, call[].y_given, classes, "LogisticRegression", given_held)
    # (lane w1090c) codes in a slot: the row weights are made there by one launch (core/member_class_weight_there.mojo:
    # the same plan, the same product), in a slot the fit owns; lane w1090 brought the codes home for them
    var rows_there = List[MemberLeft]()
    var w_words = List[Float32]()  # (weights in a slot beside host codes: brought home for the host rows step)
    if not admitted and (given != 0 or member_cw_mode(p, _PARAMS) != MEMBER_CW_NONE):
        if call[].y.data < 0:
            sample = member_cw_rows_there(call[].route, p, _PARAMS, call[].y, rows, classes, sample,
                "class_weight contains labels absent from y", rows_there, given)
        else:
            if sample < 0:
                member_w_home(call, w_words)
                sample = call[].weights.data
            sample = member_cw_rows(p, _PARAMS, call[].y.data, call[].y.dtype, rows, classes, sample,
                "class_weight contains labels absent from y", class_rows, given)
    _ = len(given_held)  # the widened words `given` points at, read by the rows step above
    var y = call[].y.data
    # The QN solver reads float32 codes; int codes are cast once per fit.
    var codes = List[Float32]()
    var codes_there = MemberLeft(MemberHandoff())
    if y < 0:
        # (lane w1090) codes in a slot: their float32 values in a second one, on the device; the entry reads its word
        codes_there = MemberLeft(member_y_floats(call[].route, call[].y))
        y = member_x_word(codes_there.slot.view())
    elif call[].y.dtype != MEMBER_F32:
        # Unfilled: the cast writes every word (the old door's `y_enc` was
        # `admitted_storage_native`, unfilled; wave 7 round 1).
        codes = List[Float32](unsafe_uninit_length=max(rows, 1))
        _code_cast(call[].y, Int(codes.unsafe_ptr()), rows)
        y = Int(codes.unsafe_ptr())
    var intercept = p[1] != 0.0
    var bias = _bias_value(call, intercept)
    var layout = LogisticFitLayout(cols, targets, intercept)
    # warm_start (scikit-learn: "reuse the solution of the previous call to fit as initialization"): the previous
    # fit's weight block when the features and the targets still match (another shape is refused below), in this
    # fit's intercept layout
    var asked = history_asked(call, _FIT_OPTION_WARM) and slot[].fitted
    if asked and (slot[].features != cols or slot[].targets != targets):
        # lane w659 (audit of lane w520-s1's warm start): scikit-learn 1.9.1 _logistic_regression_path refuses a
        # warm coef_ of another shape (ValueError, its words, the shapes with this fit's intercept column) where this
        # member had started cold without a word; once per fit, before anything changes
        var width = Int(intercept)
        var expected = (String("(") + String(cols + width) + ",) or (1, " + String(cols + width) + ")"
            if targets == 1 else String("(") + String(targets) + ", " + String(cols + width) + ")")
        raise Error("ValueError: Initialization coef is of shape (" + String(slot[].targets) + ", "
            + String(slot[].features + width) + "), expected shape " + expected)
    # lane w659a: scikit-learn 1.9.1 (`warm_start_coef` = coef_, with intercept_ appended when THIS fit has
    # fit_intercept) also keeps coef_ when fit_intercept changed between the fits: the intercept starts at the old
    # intercept_ (0 after a fit without one) or is dropped. The weight block is the coefficients, targets contiguous,
    # then the intercept row last (glm/logistic_model_state.mojo), so the start is the old block's first
    # min(old, new) words and zeros after them; once per warm fit (no loop: one copy)
    var warm = asked
    var start = List[Float32]()
    if warm:
        start = List[Float32](length=layout.weights, fill=Float32(0))
        var kept = min(len(slot[].weights), layout.weights)
        if kept > 0:
            unsafe_memcpy(dest=start.unsafe_ptr(), src=slot[].weights.unsafe_ptr(), count=kept)
        if bias != Float32(0.0):
            start[cols] = ftz(start[cols] / bias)  # the penalized weight behind the old intercept_ (one target)
    slot[].forget()
    if warm:
        slot[].weights = start^
    else:
        slot[].weights = List[Float32](length=layout.weights, fill=0.0)
    # store_history (lane w530-t11): one read of the option per fit; the table sized once for max_iter rows
    var history = 0
    if history_asked(call, _FIT_OPTION_HISTORY):
        slot[].history.begin(_HISTORY_COLUMNS, Int(p[4]))
        history = slot[].history.address()
    var info = List[Float32](length=2, fill=Float32(0))
    var status = List[Int32](length=1, fill=Int32(0))
    var request = QnFitRequest(call[].x.data, y, Int(slot[].weights.unsafe_ptr()),
        Int(info.unsafe_ptr()), sample, Int(status.unsafe_ptr()), rows, cols, classes, Int(p[4]), Int(p[5]),
        Int(p[6]), intercept, p[7] != 0.0, _LOSS_LOGISTIC if targets == 1 else _LOSS_SOFTMAX, p[2], p[3], p[8],
        p[9], 0.0, warm, history, Float64(bias), _sparse(call), _solver_word(call))
    var iterations = 0
    if gather == 0:
        iterations = logistic_fit_run(logistic_route_view(call[].route), request)
    else:
        # (lane w1431) a member of a request of several: the request and what its addresses name are the caller's now
        var kept = MutPointer[_Gathered, MutUntrackedOrigin](unsafe_from_address=gather)
        kept[].request = request.copy()
        kept[].class_rows = class_rows^
        kept[].rows_there = rows_there^
        kept[].w_words = w_words^
        kept[].codes = codes^
        kept[].codes_there = codes_there^
        kept[].info = info^
        kept[].status = status^
        kept[].cols = cols
        kept[].classes = classes
        kept[].targets = targets
        kept[].bias = bias
        kept[].ready = True
        return
    _ = codes^
    _ = codes_there^
    _ = len(rows_there)  # the row weights' slot, read by the fit through its word
    _ = len(w_words)
    _ = class_rows^  # the row weights the fit read
    _fit_done(slot, call, p, iterations, Int(status[0]), bias, cols, classes, targets, info[0], info[1])


def _query(slot: _SlotP, call: _CallP, operation: Int, dst: Int, targets: Int, route: LogisticRoute,
    logarithm: Bool = False) raises:
    var status = List[Int32](length=1, fill=Int32(0))
    var request = QnQueryRequest(call[].x.data, Int(slot[].weights.unsafe_ptr()), dst, Int(status.unsafe_ptr()),
        call[].x.rows, call[].x.cols, targets, slot[].intercept(), logarithm, _sparse(call))
    logistic_query_run(route, operation, request)
    admitted_finite_refuse(Int(status[0]), _ESTIMATOR)


def _query_rows(call: _CallP) -> Int:
    """The rows an operation answers: X's (a fold's X is the fold slot's view, `_fold_op`)."""
    return call[].x.rows


def _query_x(slot: _SlotP, call: _CallP) raises:
    _fitted(slot)
    _whole(call, _ESTIMATOR)
    _x_view(call)
    linear_rows_bound(_ESTIMATOR, call[].x.rows)
    _features_check(slot, call[].x.cols)


def _codes(slot: _SlotP, call: _CallP, dst: Int) raises:
    """Predicted int64 codes of `call.x` into `dst`."""
    var rows = _query_rows(call)
    if rows == 0:
        return
    var route = logistic_route_view(call[].route)
    if slot[].targets == 1:
        _query(slot, call, QN_NATIVE_BINARY, dst, 1, route)
    else:
        # Every image answers the class-code query (the host image since
        # lane mf-img3: its decision body, then the same first-max argmax).
        _query(slot, call, QN_NATIVE_MULTICLASS, dst, slot[].targets, route)


def _predict(slot: _SlotP, call: _CallP) raises:
    _query_x(slot, call)
    # w31-pa (box run 0098, parity_a tail3 row 22, members row 19): the core's composed score (core/member_host_door.mojo
    # `_score_composed`, a weighted score) and a META's nested predict hand int32 codes, as every other classifier
    # member takes them (the forests: int32 or int64); int64 is written in place, int32 through one int64 scratch
    # narrowed once over row tasks (member_convert). One compare for the int64 path
    var narrow = call[].dst.dense_host(MEMBER_I32)
    if not narrow:
        _dense(call[].dst, MEMBER_I64, "the prediction buffer")
    if call[].dst.rows != _query_rows(call) or call[].dst.cols != 1:
        raise Error("ValueError: the prediction buffer holds one code per row of X")
    if not narrow:
        _codes(slot, call, call[].dst.data)
        return
    var rows = call[].dst.rows
    var wide = List[Int64](unsafe_uninit_length=max(rows, 1))  # every code is written by `_codes`
    _codes(slot, call, Int(wide.unsafe_ptr()))
    member_convert(Int(wide.unsafe_ptr()), MEMBER_I64, 1, call[].dst.data, MEMBER_I32, rows, 1, False)
    _ = len(wide)  # read by the convert above (AGENTS.md part 6)


def _decision(slot: _SlotP, call: _CallP) raises:
    _query_x(slot, call)
    _dense(call[].dst, MEMBER_F32, "the decision buffer")
    if call[].dst.rows != _query_rows(call) or call[].dst.cols != slot[].targets:
        raise Error("ValueError: the decision buffer holds " + String(slot[].targets) + " scores per row of X")
    if _query_rows(call) == 0:
        return
    _query(slot, call, QN_NATIVE_DECISION, call[].dst.data, slot[].targets, logistic_route_view(call[].route))


def _proba(slot: _SlotP, call: _CallP) raises:
    _query_x(slot, call)
    # (a hand-off slot, a negative address: float32 words, each float64 probability rounded once there; lane w1041; or, lane
    # w1184, float64 ones, as they are: core/fold_x_wide.mojo `fold_x_wide_store` writes either)
    _dense(call[].dst, MEMBER_F64 if call[].dst.data >= 0 else call[].dst.dtype, "the probability buffer")
    if call[].dst.rows != _query_rows(call) or call[].dst.cols != slot[].classes:
        raise Error("ValueError: the probability buffer holds " + String(slot[].classes) + " values per row of X")
    if _query_rows(call) == 0:
        return
    # MEMBER_PROBA_LOG: predict_log_proba's log(p) from the same fused entry
    # (the request's logarithm word, as the door's `_logistic_proba_fused`). The schema's query form of the same
    # method (lane M-NB, core/schema/logistic.json predict_log_proba "query": LOGISTIC_QUERY_LOG: MEMBER_FAMILY_QUERY
    # with call.block 1, the C library's mojolearn_member_call flags = query + 1) asks the same word: one body.
    # (the query CODE is tested on its own line: it is no call flag, and the hand-numbers check reads every constant
    # on a `.flags` line as one)
    var is_query = (call[].flags & MEMBER_FAMILY_QUERY) != 0
    var is_log_query = call[].block == LOGISTIC_QUERY_LOG
    var log_word = (call[].flags & MEMBER_PROBA_LOG) != 0 or (is_query and is_log_query)
    _query(slot, call, QN_NATIVE_PROBA, call[].dst.data, slot[].targets, logistic_route_view(call[].route), log_word)


def _accuracy(call: _CallP, rows: Int, classes: Int, weights: Int, predicted: Int) raises -> Float64:
    """The library's one accuracy (metricsfn/member_score.mojo) of the `rows` int64 codes at `predicted` against the call's
    codes: over int32 codes of y, which the C path's are already, and the predicted int64 ones where they lie; the weighted
    one reads both as int32."""
    var truth = List[Int32]()
    var truth_at = call[].y.data
    if call[].y.dtype != MEMBER_I32:
        truth = List[Int32](length=rows, fill=0)
        truth_at = Int(truth.unsafe_ptr())
        member_convert(call[].y.data, call[].y.dtype, 1, truth_at, MEMBER_I32, rows, 1, False)
    var value = 0.0
    if weights != 0:
        var narrow = List[Int32](length=rows, fill=0)
        member_convert(predicted, MEMBER_I64, 1, Int(narrow.unsafe_ptr()), MEMBER_I32, rows, 1, False)
        value = seam_score_accuracy_weighted(truth_at, Int(narrow.unsafe_ptr()), rows, classes, weights)
        _ = len(narrow)  # read through its address above (AGENTS.md part 6)
    else:
        value = seam_score_accuracy(truth_at, predicted, rows, True)
    _ = len(truth)  # read through its address above
    return value


def _score(slot: _SlotP, call: _CallP) raises:
    if (call[].flags & MEMBER_FIT_MEMBERS) != 0:  # (lane w1445: one bit test a score; 0 of every lone score)
        _score_members(call)
        return
    _query_x(slot, call)
    var rows = call[].x.rows
    _codes_view(call[].y, rows, "y")
    _finite(call[].y, "y")
    var weights = member_score_weights(call, "LogisticRegression")
    if rows == 0:
        raise Error("ValueError: Found array with 0 sample(s) while a minimum of 1 is required.")
    var predicted = List[Int64](length=rows, fill=0)
    _codes(slot, call, Int(predicted.unsafe_ptr()))
    call[].value = _accuracy(call, rows, slot[].classes, weights, Int(predicted.unsafe_ptr()))
    _ = len(predicted)  # read through its address above


def _publish(slot: _SlotP) raises:
    """coef / intercept from the weight block, once per fitted state."""
    if slot[].published:
        return
    var layout = LogisticFitLayout(slot[].features, slot[].targets, slot[].intercept())
    slot[].coef = List[Float32](length=layout.coefficients, fill=0.0)
    slot[].intercepts = List[Float32](length=layout.targets, fill=0.0)
    logistic_publish_coefficients(layout, Int(slot[].weights.unsafe_ptr()), Int(slot[].coef.unsafe_ptr()),
        Int(slot[].intercepts.unsafe_ptr()))
    slot[].published = True


def _export(slot: _SlotP, call: _CallP) raises:
    """A view of one fitted block. The slot owns the words; they stay valid
    until this state's next fit, import or free."""
    _fitted(slot)
    var block = call[].block
    var count = 4 + history_walk_count(slot[].history)  # the save walk carries a kept history last (lane w530-t11)
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= count:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a logistic member has " + String(count) + " fitted blocks")
        block = MEMBER_BLOCK_COEF if block == 0 else (MEMBER_BLOCK_INTERCEPT if block == 1 else (
            MEMBER_BLOCK_SCALARS if block == 2 else (MEMBER_BLOCK_FAMILY if block == 3 else MEMBER_BLOCK_HISTORY)))
    if block == MEMBER_BLOCK_HISTORY:
        history_export(slot[].history, call)  # store_history's rows; rows 0 without it (history_ None)
        call[].out_cols = count
        return
    if block == MEMBER_BLOCK_COEF:
        _publish(slot)
        call[].dst = MemberMatrix(Int(slot[].coef.unsafe_ptr()), slot[].targets, slot[].features)
    elif block == MEMBER_BLOCK_INTERCEPT:
        _publish(slot)
        call[].dst = MemberMatrix(Int(slot[].intercepts.unsafe_ptr()), 1, slot[].targets)
    elif block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == MEMBER_BLOCK_FAMILY:
        call[].dst = MemberMatrix(Int(slot[].weights.unsafe_ptr()), 1, len(slot[].weights))
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a logistic member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = count


def _import(slot: _SlotP, call: _CallP) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state. The
    walk's first block (coef_) forgets a history; a saved one comes last."""
    if call[].block == MEMBER_BLOCK_HISTORY:
        history_import(slot[].history, call)
    elif call[].block == MEMBER_BLOCK_FAMILY:
        _dense(call[].x, MEMBER_F32, "a fitted block")
        var count = call[].x.rows * call[].x.cols
        var words = List[Float32](length=count, fill=0.0)
        unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
        slot[].fitted = False
        slot[].published = False
        slot[].weights = words^
    elif call[].block == MEMBER_BLOCK_SCALARS:
        if not call[].x.dense_host(MEMBER_F64) or call[].x.rows * call[].x.cols != 5:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the logistic scalars block is five host float64 words "
                + "(n_iter, objective, retcode, features, classes)")
        var source = _F64P(unsafe_from_address=call[].x.data)
        slot[].fitted = False
        slot[].scalars = [source[unsafe_offset=0], source[unsafe_offset=1], source[unsafe_offset=2], source[unsafe_offset=3], source[unsafe_offset=4]]
    elif call[].block == MEMBER_BLOCK_COEF or call[].block == MEMBER_BLOCK_INTERCEPT:
        # derived from the weight block (published again after DONE); the RESTORE walk imports every exported block
        # (audit-p3-e0b SHARED NEED K, applied by lane SFIX-CORE: this IMPORT refused its own exported coef_ /
        # intercept_ blocks, so every generic C save / restore of LogisticRegression failed at its first block)
        if call[].block == MEMBER_BLOCK_COEF:
            slot[].history.clear()  # the walk's first block: a model saved without a history keeps none

    elif call[].block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a logistic member imports its scalars and weight blocks, not block "
            + String(call[].block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].scalars) != 5 or len(slot[].weights) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted logistic state needs its scalars and weight blocks")
    var features = Int(slot[].scalars[3])
    var classes = Int(slot[].scalars[4])
    var targets = logistic_fit_target_count(classes)
    var layout = LogisticFitLayout(features, targets, slot[].intercept())
    if layout.weights != len(slot[].weights):
        raise Error("ValueError: the logistic weight block does not match its features, classes and intercept")
    slot[].features = features
    slot[].classes = classes
    slot[].targets = targets
    slot[].published = False
    slot[].fitted = True


def _outputs(call: _CallP) raises:
    """OUTPUTS: the width of `dst` for the operation in `call.flags`, and the
    class count (the state's, else the caller's `call.classes`)."""
    var classes = call[].classes
    if call[].state != 0:
        var slot = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
        if slot[].fitted:
            classes = slot[].classes
    var targets = 1 if classes == 2 else classes
    var asked = call[].flags
    if asked == MEMBER_OP_PREDICT:
        call[].out_cols = 1
        call[].out_dtype = MEMBER_I64
    elif asked == MEMBER_OP_DECISION:
        call[].out_cols = targets
        call[].out_dtype = MEMBER_F32
    elif asked == MEMBER_OP_PREDICT_PROBA:
        call[].out_cols = classes
        call[].out_dtype = MEMBER_F64
        member_second_there(call)  # (lane w1184: written unrounded in a slot of float64 words, `_proba`)
    else:
        member_unsupported(_ESTIMATOR, asked)
    call[].classes = classes


# ---------------------------------------------------------------- several members in one request (lane w1431)
#: How a member's call names its rows (`_members_shape`), by the entry's three forms (`_logistic_member`): X in a
#: hand-off slot; the whole host X and a row index; host rows as they are
comptime _QN_HANDED = 0
comptime _QN_INDEXED = 1
comptime _QN_WHOLE = 2


def _members_shape(call: _CallP) -> Int:
    """Whether `_fit_members` fits this member, and by which form (_QN_*): a LogisticRegression of any solver (lane
    w1443), an l1 part and a warm start too, with no stored history, over dense rows. -1: anything else (its lone fit's:
    store_history, a sparse X, kind 1). No word of the call or the state is changed. One store lookup."""
    try:
        if qn_regressor_member_owns(MEMBER_OP_FIT, call):
            return -1
        _ = _STORE.lookup(call[].state)
        if history_asked(call, _FIT_OPTION_HISTORY):
            return -1
    except:
        return -1
    if call[].fit_output != 0 or call[].column_index.rows > 0 or _sparse(call):
        return -1
    if call[].route.device != DEVICE_GPU:
        return -1
    if member_is_handoff(call[].x):
        return _QN_HANDED if call[].row_index.rows == 0 else -1
    if call[].row_index.rows > 0:
        return _QN_INDEXED
    return _QN_WHOLE


@always_inline
def _view_same(a: MemberMatrix, b: MemberMatrix) -> Bool:
    """Two views name the same words in the same layout."""
    return (a.data == b.data and a.rows == b.rows and a.cols == b.cols and a.stride == b.stride and a.offset == b.offset
        and a.dtype == b.dtype and a.home == b.home)


def _members_alike(a: _CallP, b: _CallP) -> Bool:
    """Two members' calls name the same rows, class codes and sample weights by the same words, with the same flags,
    classes and class weights (one fold's candidates): what `_fit` makes of those alone (the codes as floats, the row
    weights) is the same words for both. Two dozen compares and the class-weight tail's words."""
    if not (_view_same(a[].x, b[].x) and _view_same(a[].row_index, b[].row_index) and _view_same(a[].y, b[].y)
            and _view_same(a[].weights, b[].weights) and a[].scope == b[].scope and a[].flags == b[].flags
            and a[].classes == b[].classes and a[].y_given == b[].y_given):
        return False
    var pa = _SlotP(unsafe_from_address=_STORE.lookup(a[].state))
    var pb = _SlotP(unsafe_from_address=_STORE.lookup(b[].state))
    if len(pa[].params) != len(pb[].params):
        return False
    for i in range(_PARAMS, len(pa[].params)):  # small-loop(the class-weight tail: a word a class)
        if pa[].params[i] != pb[].params[i]:
            return False
    return True


def _give_back(call: _CallP, mut kept: _Gathered):
    """A member left to its lone fit: a warm start's state is its last fit's again. One test for every other member."""
    if kept.before:
        try:
            var slot = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
            slot[] = kept.before.take()
        except:
            pass  # (no such state: its lone fit says so)


@no_inline
def _qn_members_request(route: LogisticRoute, mut qn: QnMembers) raises -> Int:
    """QN_NATIVE_FIT_MEMBERS of the route's entry. Out of line, so that `qn` is real memory across the entry's call: the
    entry writes its status and iteration words, `waits` and `queued` through the address."""
    return route.driver.fit_members(Int(MutPointer(to=qn)))


def _fit_members(carrier: _CallP) raises:
    """MEMBER_FIT_MEMBERS (core/abi/abi_members.mojo): the fits of several LogisticRegression members, of any solver, by
    ONE request of the quasi-Newton entry (QN_NATIVE_FIT_MEMBERS, glm/impl/qn/qn_members.mojo: rounds of every live
    member's launches, one wait a round, each member stopping on its own test), each member's words its lone fit's.

    WHICH MEMBERS: `_members_shape`. Every other is left MEMBERS_ALONE, untouched, for its lone fit.
    THE FOLD GROUPS: members whose calls name the same rows, codes, weights and class weights (`_members_alike`). A
    group's rows are made ready ONCE on its first member's call, by the statements the entry runs for its form (a
    hand-off X entered, `_handoff_op`; the row index's rows taken on the device and the codes and weights through the
    index on the host, `_fold_op`; host rows as they are), and every member of the group is then made ready by `_fit`
    ITSELF over those views (`gather`: every statement of a lone fit up to its request, which is kept and not run). So
    a member's request is the lone fit's own, word for word, and the entry reads the group's rows, codes and weights
    once, from its first ready member's request.
    WHAT A MEMBER IS ANSWERED: FITTED, its state as `_fit` leaves it (`_fit_done`); ALONE, where making it or its
    group's rows ready refused (its lone fit refuses in its own words, or fits with the device to itself), where the
    entry did not serve the request or said so of the member (X not finite, a line search the lone fit ends in its
    own words); FAILED where a fold's slot was not freed.
    THE ROOM: the groups whose rows are taken on the device go in runs that the device holds (`_members_run`;
    core/session_room.mojo), each run's slots freed before the next.
    Never refuses the whole request. Cost: one request a run; per group one take or one entering; per member the lone
    fit's own preparation, two store lookups and the words of its state."""
    var request = member_members_of(carrier)
    var count = request[].count
    # 1. the members the request fits, and their fold groups
    var group_of = List[Int](length=count, fill=-1)
    var shapes = List[Int](length=count, fill=-1)
    var leads = List[Int]()  # per group: its first member
    for i in range(count):  # driver-loop: over the members (which the request fits, and whose rows they share)
        var call = member_members_call(request, i)
        var shape = _members_shape(call)
        if shape < 0:
            continue
        shapes[i] = shape
        var group = -1
        for k in range(len(leads)):  # driver-loop: over the groups so far (a set's folds)
            if _members_alike(member_members_call(request, leads[k]), call):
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
        if shapes[leads[k]] == _QN_INDEXED:
            item = max(item, 4 * lead[].row_index.rows * lead[].x.cols)
    var per = groups
    if item > 0:
        per = max(session_room(groups + 2, item) - 2, 1)
    var from_group = 0
    while from_group < groups:  # driver-loop: over the runs of fold groups that the device's room holds
        var to_group = min(groups, from_group + per)
        _members_run(carrier, from_group, to_group, leads, group_of, shapes)
        from_group = to_group


def _members_run(carrier: _CallP, from_group: Int, to_group: Int, leads: List[Int], group_of: List[Int],
                 shapes: List[Int]) raises:
    """One run of `_fit_members`: the fold groups from_group .. to_group - 1, their rows made ready, their members made
    ready by `_fit`, ONE request of the entry, their members' answers, their rows given back. `leads`: per group its
    first member; per member `group_of` (-1: none) and `shapes` (_QN_*)."""
    var request = member_members_of(carrier)
    var count = request[].count
    var groups = to_group - from_group
    var refusals = List[String](length=groups, fill=String(""))
    var ready = List[Bool](length=groups, fill=False)
    var folds = List[MemberFoldX]()
    var taken_y = List[List[Int64]]()  # per group: its codes through the index (8 bytes a row: every code dtype)
    var taken_w = List[List[Float32]]()
    var saved = List[MemberHandoffSaved]()
    var entered = List[Bool](length=groups, fill=False)
    # per group: its first member's views as the caller made them (that call holds the group's views to the run's end)
    var xs0 = List[MemberMatrix]()
    var ys0 = List[MemberMatrix]()
    var ws0 = List[MemberMatrix]()
    var indexes0 = List[MemberMatrix]()
    var gathered = List[_Gathered](capacity=count)  # per member `_fit` was asked to make ready: its request, what it names
    var order = List[Int](capacity=count)  # the request's members, by their numbers in the caller's
    var order_at = List[Int](capacity=count)  # and by their places in `gathered`
    var qn = QnMembers()
    var takes = 0
    for k in range(groups):  # driver-loop: over the run's fold groups (their rows, once each; then their members)
        var first = leads[from_group + k]
        var lead = member_members_call(request, first)
        var fold = MemberFoldX()
        var host_y = List[Int64]()
        var host_w = List[Float32]()
        var x0 = lead[].x
        var y0 = lead[].y
        var w0 = lead[].weights
        var index0 = lead[].row_index
        var keep = MemberHandoffSaved(x0, lead[].flags)
        try:
            if shapes[first] == _QN_HANDED:
                keep = member_handoff_enter(lead, _ESTIMATOR, True)
                entered[k] = True
            elif shapes[first] == _QN_INDEXED:
                # `_fold_op`'s statements: the fold's rows on the device, the codes and the weights through the index
                member_fold_x_open(lead, fold, _ESTIMATOR)
                takes += 1
                lead[].x = MemberMatrix(fold.word(), fold.rows, fold.cols)
                if y0.rows > 0:
                    if y0.rows != x0.rows or y0.cols != 1 or y0.home != 0 or y0.offset != 0 or y0.stride != y0.cols:
                        raise Error("ValueError: X and y have different numbers of rows")
                    host_y = List[Int64](length=fold.rows, fill=0)
                    member_fold_take_view(y0, fold.index, fold.rows, Int(host_y.unsafe_ptr()))
                    lead[].y = MemberMatrix(Int(host_y.unsafe_ptr()), fold.rows, 1, y0.dtype)
                if w0.rows > 0:
                    member_weight_rows(w0, x0.rows, _ESTIMATOR)
                    host_w = List[Float32](length=fold.rows, fill=0.0)
                    member_fold_take_view(w0, fold.index, fold.rows, Int(host_w.unsafe_ptr()))
                    lead[].weights = MemberMatrix(Int(host_w.unsafe_ptr()), fold.rows, 1)
                lead[].row_index = MemberMatrix()
            ready[k] = True
        except:
            pass  # (MEMBERS_ALONE: the group's members' lone fits say what is refused, or fit with the device to themselves)
        # the group's views, as its first member's call holds them now; each member is made ready over them
        var gx = lead[].x
        var gy = lead[].y
        var gw = lead[].weights
        var gflags = lead[].flags
        var source = -1  # the group's first ready member, in `gathered`
        if ready[k]:
            for i in range(first, count):  # driver-loop: over the members (this group's, in the caller's order)
                if group_of[i] != from_group + k:
                    continue
                var call = member_members_call(request, i)
                var cx = call[].x
                var cy = call[].y
                var cw = call[].weights
                var cindex = call[].row_index
                var cflags = call[].flags
                call[].x = gx
                call[].y = gy
                call[].weights = gw
                call[].row_index = MemberMatrix()
                call[].flags = gflags
                gathered.append(_Gathered())
                var j = len(gathered) - 1
                try:
                    var slot = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
                    if slot[].fitted and history_asked(call, _FIT_OPTION_WARM):
                        gathered[j].before = slot[].copy()  # (`_fit` reads the last fit, then forgets it)
                    _fit(slot, call, Int(Pointer(to=gathered[j])))
                except:
                    gathered[j].ready = False  # (MEMBERS_ALONE: its lone fit raises its own words)
                    _give_back(call, gathered[j])
                if i != first:
                    # (the first member's call holds the group's views to the end of the run)
                    call[].x = cx
                    call[].y = cy
                    call[].weights = cw
                    call[].row_index = cindex
                    call[].flags = cflags
                if not gathered[j].ready:
                    continue  # (its place in `gathered` stays, unread)
                if source < 0:
                    source = j
                    qn.fold(gathered[j].request.x, gathered[j].request.y, gathered[j].request.weights,
                            gathered[j].request.rows, gathered[j].request.features, gathered[j].request.classes)
                qn.member(gathered[j].request.copy())
                order.append(i)
                order_at.append(j)
        folds.append(fold^)
        taken_y.append(host_y^)
        taken_w.append(host_w^)
        saved.append(keep)
        xs0.append(x0)
        ys0.append(y0)
        ws0.append(w0)
        indexes0.append(index0)
    # ONE request of the entry: every group and member of the run in its rounds
    var served = 1
    if len(order) > 0:
        try:
            served = _qn_members_request(logistic_route_view(carrier[].route), qn)
        except:
            served = 1  # (each member's lone fit says what the entry refused)
    # the members' states, as `_fit` keeps a result
    for r in range(len(order)):  # driver-loop: over the request's members (their fitted states)
        var i = order[r]
        if served != 0 or qn.status[r] != QN_MEMBER_FITTED:
            _give_back(member_members_call(request, i), gathered[order_at[r]])
            continue  # MEMBERS_ALONE: its lone fit
        try:
            var call = member_members_call(request, i)
            var slot = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
            var j = order_at[r]
            var p = slot[].params.copy()
            _fit_done(slot, call, p, qn.iterations[r], 0, gathered[j].bias, gathered[j].cols,
                      gathered[j].classes, gathered[j].targets, gathered[j].info[0], gathered[j].info[1])
            member_members_answer(request, i, MEMBERS_FITTED)
        except error:
            member_members_refuse(request, i, String(error))
    # the groups' rows given back (after the request's waits: its rounds read them)
    for k in range(groups):  # driver-loop: over the run's fold groups (their slots freed, their calls put back)
        var lead = member_members_call(request, leads[from_group + k])
        if entered[k]:
            saved[k].restore(lead)
        else:
            lead[].x = xs0[k]
            lead[].y = ys0[k]
            lead[].weights = ws0[k]
            lead[].row_index = indexes0[k]
        try:
            member_fold_x_close(folds[k])
        except error:
            if ready[k]:
                refusals[k] = "RuntimeError: a LogisticRegression member's fold slot was not freed: " + String(error)
    for i in range(count):  # driver-loop: over the members (a group's whose slot was not freed, as its lone fit)
        var k = group_of[i] - from_group
        if group_of[i] >= 0 and k >= 0 and k < groups and refusals[k].byte_length() > 0:
            member_members_refuse(request, i, refusals[k].copy())
    request[].waits += qn.waits + takes
    request[].queued = max(request[].queued, qn.queued)
    # read through their addresses by the request above
    _ = len(gathered)
    _ = len(taken_y)
    _ = len(taken_w)
    _ = len(qn.status)


# ---------------------------------------------------------------- several members' own scores (lane w1445)
def _scores_shape(call: _CallP) -> Int:
    """Whether `_score_members` scores this member, and by which form (_QN_*): a fitted LogisticRegression over dense rows of
    its own width, with codes and weights on the host. -1: anything else (its lone score's). One store lookup; no word of the
    call or the state is changed."""
    try:
        if qn_regressor_member_owns(MEMBER_OP_SCORE, call):
            return -1
        var slot = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
        if not slot[].fitted or slot[].features != call[].x.cols:
            return -1
    except:
        return -1
    if (call[].column_index.rows > 0 or call[].x.rows <= 0 or _sparse(call) or call[].y.cols != 1
            or call[].y.rows != call[].x.rows or call[].y.home != 0 or call[].y.offset != 0
            or call[].y.stride != call[].y.cols):
        return -1
    if call[].weights.rows > 0 and not call[].weights.dense_host(MEMBER_F32):
        return -1
    if member_is_handoff(call[].x):
        return _QN_HANDED if call[].row_index.rows == 0 else -1
    if call[].row_index.rows > 0:
        return _QN_INDEXED if call[].route.device == DEVICE_GPU else -1
    return _QN_WHOLE


def _score_alike(a: _CallP, b: _CallP) -> Bool:
    """Two members' calls name the same rows, codes and weights by the same words (a wave's candidates over one side)."""
    return (_view_same(a[].x, b[].x) and _view_same(a[].row_index, b[].row_index) and _view_same(a[].y, b[].y)
        and _view_same(a[].weights, b[].weights) and a[].scope == b[].scope and a[].flags == b[].flags)


def _score_members(carrier: _CallP) raises:
    """MEMBER_OP_SCORE of several LogisticRegression members (core/abi/abi_members.mojo THE SCORES): the members that read the
    same rows, codes and weights say their class codes by ONE request of the quasi-Newton entry (QN_NATIVE_CODES_MEMBERS,
    glm/qn_codes_members.mojo: X there once, a model's own launches, one wait), and each is scored by the lone score's
    accuracy (`_accuracy`) over its own codes, so its bits are its lone score's. ALONE: a member `_scores_shape` leaves out, a
    group of one, and every member of a group whose rows, codes or weights were refused (its lone score says it)."""
    var request = member_members_of(carrier)
    var count = request[].count
    var group_of = List[Int](length=count, fill=-1)
    var shapes = List[Int](length=count, fill=-1)
    var leads = List[Int]()
    var sizes = List[Int]()
    for i in range(count):  # driver-loop: over the members (which the request scores, and whose rows they share)
        var call = member_members_call(request, i)
        shapes[i] = _scores_shape(call)
        if shapes[i] < 0:
            continue
        var group = -1
        for k in range(len(leads)):  # driver-loop: over the groups so far (a wave's sides)
            if _score_alike(member_members_call(request, leads[k]), call):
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
        _score_group(request, shapes[leads[k]], members)


@no_inline
def _qn_codes_request(route: LogisticRoute, mut qn: QnCodesMembers) raises -> Int:
    """QN_NATIVE_CODES_MEMBERS of the route's entry. Out of line, so that `qn` is real memory across the entry's call."""
    return route.driver.codes_members(Int(MutPointer(to=qn)))


def _score_group(request: MembersAt, shape: Int, members: List[Int]) raises:
    """One group of `_score_members`: `members`, by their numbers in the request, the first one's call named for the group's
    rows, by the form `shape`. Raises only where the rows' slot was not freed (the operation's refusal)."""
    var lead = member_members_call(request, members[0])
    var x = lead[].x
    var y = lead[].y
    var weights = lead[].weights
    var index = lead[].row_index
    var keep = MemberHandoffSaved(x, lead[].flags)
    var entered = False
    var fold = MemberFoldX()
    var host_y = List[Int64]()
    var host_w = List[Float32]()
    try:
        if shape == _QN_HANDED:
            keep = member_handoff_enter(lead, _ESTIMATOR, True)
            entered = True
        elif shape == _QN_INDEXED:
            # `_fold_op`'s statements
            member_fold_x_open(lead, fold, _ESTIMATOR)
            lead[].x = MemberMatrix(fold.word(), fold.rows, fold.cols)
            host_y = List[Int64](length=fold.rows, fill=0)
            member_fold_take_view(y, fold.index, fold.rows, Int(host_y.unsafe_ptr()))
            lead[].y = MemberMatrix(Int(host_y.unsafe_ptr()), fold.rows, 1, y.dtype)
            if weights.rows > 0:
                member_weight_rows(weights, x.rows, _ESTIMATOR)
                host_w = List[Float32](length=fold.rows, fill=0.0)
                member_fold_take_view(weights, fold.index, fold.rows, Int(host_w.unsafe_ptr()))
                lead[].weights = MemberMatrix(Int(host_w.unsafe_ptr()), fold.rows, 1)
            lead[].row_index = MemberMatrix()
        # `_score`'s statements before its query
        _query_x(_SlotP(unsafe_from_address=_STORE.lookup(lead[].state)), lead)
        var rows = lead[].x.rows
        _codes_view(lead[].y, rows, "y")
        _finite(lead[].y, "y")
        var of_rows = member_score_weights(lead, "LogisticRegression")
        var qn = QnCodesMembers(lead[].x.data, rows, lead[].x.cols)
        for t in range(len(members)):  # driver-loop: over the group's members (their weight blocks)
            var slot = _SlotP(unsafe_from_address=_STORE.lookup(member_members_call(request, members[t])[].state))
            qn.model(Int(slot[].weights.unsafe_ptr()), slot[].targets, slot[].intercept())
        if _qn_codes_request(logistic_route_view(lead[].route), qn) == 0 and qn.finite == 0:
            request[].waits += qn.waits
            request[].queued = max(request[].queued, len(members))
            for t in range(len(members)):  # driver-loop: over the group's members (their scores)
                var call = member_members_call(request, members[t])
                var classes = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))[].classes
                call[].value = _accuracy(lead, rows, classes, of_rows, Int(qn.codes.unsafe_ptr()) + 8 * rows * t)
                member_members_answer(request, members[t], MEMBERS_FITTED)
        _ = len(qn.codes)  # read through its address above
    except:
        pass  # (MEMBERS_ALONE: the members not answered are scored by their lone calls, which refuse in their own words)
    if entered:
        keep.restore(lead)
    lead[].x = x
    lead[].y = y
    lead[].weights = weights
    lead[].row_index = index
    member_fold_x_finish(fold, _ESTIMATOR, String(""))
    _ = len(host_y)  # the group's words, read by the scores above
    _ = len(host_w)


def _logistic_member(operation: Int, address: Int) raises -> Int:
    var call = _CallP(unsafe_from_address=address)
    # Kind 1, QNRegressor (core/qn_regressor_member.mojo): its NEW words and
    # its tagged states go there; one bit test per call.
    if qn_regressor_member_owns(operation, call):
        # a prediction's hand-off X (lane w833), a fit's X and y (lane w1090d)
        var handed = MemberHanded(call, operation, "QNRegressor", False, True)
        try:
            return qn_regressor_member(operation, address)
        finally:
            handed.close(call)
    if operation == MEMBER_OP_CAPABILITIES:
        # MEMBER_GIL_FREE (THE GIL RULE, core/member_abi.mojo; the trace is
        # in fx-gil-RESULT.md, round 4): every operation's RUN is
        # `logistic_fit_run` or `logistic_query_run`, one call of the QN
        # entry of the route's image (never the resident-fold entry) on the
        # call's own buffers; the rest is host loops over those buffers and
        # the locked store. The QN entry touches no CPython or GIL and
        # reaches only its locked process context. Kind 1 (QNRegressor)
        # answers above with the same bit.
        # MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE (lane vdf-scope-linear): on a GPU
        # route whose image ships the x_prep family store, every QN entry of
        # the device image reads THE FOLD X WORD at its upload of X
        # (glm/estimator.mojo `fold_x_fill`): the fold's rows are taken on the
        # device out of X resident in the caller's scope (`_fold_op`).
        var fold = MEMBER_CODES_OF_DECISION  # (predict is the sign, or the first largest, of decision_function's words: `_codes`)
        if call[].route.device == DEVICE_GPU and member_fold_store_ready(call):
            fold |= MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE
            # THE DEVICE HAND-OFF (lane w29-device-io): the same entries read a hand-off X (`_handoff_op`)
            # and leave the decisions and probabilities in a hand-off dst (lane w1041; `logistic_member_v2`)
            fold |= MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_DST_PREDICT
            fold |= MEMBER_DEVICE_Y_FIT  # (lane w1090: the fit's class codes too, `_fit`)
            fold |= MEMBER_DEVICE_W_FIT  # (lane w1090c: and its sample weights, read by the entry where they lie)
        if call[].state != 0 and call[].route.device == DEVICE_GPU:
            # (lane w1431) KIND-EXACT, of a live state on a GPU route: several members in one request (`_fit_members`),
            # said only where the route's image serves it (QN_NATIVE_MEMBERS_AVAILABLE: an identical build), so a
            # caller makes no state and gathers no row for a request it would be refused. Two compares a capability
            # question; of a live state on a GPU one question of the entry more
            if logistic_route_view(call[].route).driver.members():
                call[].reads |= MEMBER_READS_MEMBERS
                if call[].route.vendor != VENDOR_METAL:
                    call[].reads |= MEMBER_READS_SCORE_MEMBERS  # (lane w1445: and their scores, `_score_members`)
        return (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_PREDICT_PROBA | MEMBER_CAN_DECISION
            | MEMBER_CAN_SCORE | MEMBER_CAN_WEIGHTED_SCORE | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_CAN_SAMPLE_WEIGHT
            | MEMBER_CAN_COEF | MEMBER_CAN_CLASSIFIER | MEMBER_CAN_TEST_ROWS | MEMBER_CAN_X_CSR | MEMBER_GIL_FREE
            | MEMBER_CAN_NOTICES | fold)
    if operation == MEMBER_OP_NEW:
        # ten words, or ten and a class-weight tail (lane mf-adm3)
        if not call[].params or (call[].param_count != _PARAMS and call[].param_count < _PARAMS + MEMBER_CW_HEAD):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a logistic member takes ten parameters (and a class-weight tail)")
        var words = _F64P(unsafe_from_address=call[].params)
        if words[unsafe_offset=0] != 0.0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown logistic member kind")
        var count = call[].param_count
        var params = List[Float64](length=count, fill=0.0)
        for i in range(count):  # driver-loop: over the parameter words
            params[i] = words[unsafe_offset=i]
        call[].state = _mint(params^)
        return 0
    if operation == MEMBER_OP_FREE:
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        _outputs(call)
        return 0
    var slot = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
    if member_is_handoff(call[].x):
        _handoff_op(slot, call, operation)
        return 0
    if call[].row_index.rows > 0 and call[].column_index.rows == 0 and call[].route.device == DEVICE_GPU:
        _fold_op(slot, call, operation)
        return 0
    _op(slot, call, operation)
    return 0


def _handoff_op(slot: _SlotP, call: _CallP, operation: Int) raises:
    """THE DEVICE HAND-OFF (lane w29-device-io; core/member_abi.mojo): FIT / PREDICT / DECISION / PREDICT_PROBA /
    SCORE of a hand-off X, read by every QN entry of the device image as THE FOLD X WORD (the routes `_fold_op` reads
    a fold slot on), which also tests its words on the device (MEMBER_CAN_TEST_ROWS: its status word). The rows never
    visit the host. The caller's view is restored before this returns or raises."""
    if operation != MEMBER_OP_FIT and operation != MEMBER_OP_PREDICT and operation != MEMBER_OP_DECISION and (
            operation != MEMBER_OP_PREDICT_PROBA and operation != MEMBER_OP_SCORE):
        member_unsupported(_ESTIMATOR, operation)
    if call[].route.device != DEVICE_GPU:
        raise Error("TypeError: a LogisticRegression member reads a hand-off X on a GPU route")
    # the QN entries test the words they upload (MEMBER_CAN_TEST_ROWS), so the helper's device test is not asked
    var saved = member_handoff_enter(call, _ESTIMATOR, True)
    try:
        _op(slot, call, operation)
    finally:
        saved.restore(call)


def _op(slot: _SlotP, call: _CallP, operation: Int) raises:
    if operation == MEMBER_OP_FIT:
        _fit(slot, call)
    elif operation == MEMBER_OP_PREDICT:
        _predict(slot, call)
    elif operation == MEMBER_OP_DECISION:
        _decision(slot, call)
    elif operation == MEMBER_OP_PREDICT_PROBA:
        _proba(slot, call)
    elif operation == MEMBER_OP_SCORE:
        _score(slot, call)
    elif operation == MEMBER_OP_EXPORT and call[].block == MEMBER_BLOCK_NOTICES and (
            call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # the last fit's notices, rows 0: none
        call[].dst = MemberMatrix(Int(slot[].notices.unsafe_ptr()), len(slot[].notices) // MEMBER_NOTICE_WORDS,
                                  MEMBER_NOTICE_WORDS, MEMBER_F64)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_ESTIMATOR, operation)


def _fold_op(slot: _SlotP, call: _CallP, operation: Int) raises:
    """An operation over the rows `call.row_index` of the WHOLE host X
    (lane vdf-scope-linear; core/member_fold_x.mojo): X resident in the
    caller's scope (or this call's slot), the fold's rows taken on the
    device and read there by the QN entry (THE FOLD X WORD); y (class
    codes, any of the three dtypes) and the weights are the base's columns
    taken through the index on the host, bit for bit. The call's views are
    restored before this returns or raises."""
    if operation != MEMBER_OP_FIT and operation != MEMBER_OP_PREDICT and operation != MEMBER_OP_DECISION and (
            operation != MEMBER_OP_PREDICT_PROBA and operation != MEMBER_OP_SCORE):
        member_unsupported(_ESTIMATOR, operation)
    var x = call[].x
    var y = call[].y
    var weights = call[].weights
    var index = call[].row_index
    var fold = MemberFoldX()
    var host_y = List[Int64]()
    var host_w = List[Float32]()
    var failure = String("")
    try:
        member_fold_x_open(call, fold, _ESTIMATOR)
        call[].x = MemberMatrix(fold.word(), fold.rows, fold.cols)
        if (operation == MEMBER_OP_FIT or operation == MEMBER_OP_SCORE) and y.rows > 0:
            if y.rows != x.rows or y.cols != 1 or y.home != 0 or y.offset != 0 or y.stride != y.cols:
                raise Error("ValueError: X and y have different numbers of rows")
            host_y = List[Int64](length=fold.rows, fill=0)  # 8 bytes a row: room for every code dtype
            member_fold_take_view(y, fold.index, fold.rows, Int(host_y.unsafe_ptr()))
            call[].y = MemberMatrix(Int(host_y.unsafe_ptr()), fold.rows, 1, y.dtype)
        if weights.rows > 0:
            member_weight_rows(weights, x.rows, _ESTIMATOR)
            host_w = List[Float32](length=fold.rows, fill=0.0)
            member_fold_take_view(weights, fold.index, fold.rows, Int(host_w.unsafe_ptr()))
            call[].weights = MemberMatrix(Int(host_w.unsafe_ptr()), fold.rows, 1)
        call[].row_index = MemberMatrix()
        _op(slot, call, operation)
    except error:
        failure = String(error)
    call[].x = x
    call[].y = y
    call[].weights = weights
    call[].row_index = index
    member_fold_x_finish(fold, _ESTIMATOR, failure^)
    _ = host_y^
    _ = host_w^


def logistic_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of LogisticRegression (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var given = member_call_at(address)
        var left = MemberHandedDst(given, operation)
        var word = 0
        try:
            if left.given:
                # (kind 1, QNRegressor, predicts values)
                left.refuse(_ESTIMATOR, operation == MEMBER_OP_PREDICT and not qn_regressor_member_owns(operation, given),
                            (given[].flags & MEMBER_FAMILY_QUERY) != 0 or (given[].flags & MEMBER_PROBA_LOG) != 0)
                left.open_slot(given, operation == MEMBER_OP_PREDICT_PROBA)
            word = _logistic_member(operation, address)
        finally:
            left.close(given)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
