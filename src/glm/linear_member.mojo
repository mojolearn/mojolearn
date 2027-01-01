# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Ridge and LinearRegression as MEMBERS (core/member_abi.mojo): the worked
example of the member ABI.

One entry, `linear_member_v2`, named by the family's route rows
(glm/member_route_rows_own.mojo). It runs the family's
existing typed RUN (core/linear_fit_run.mojo, core/linear_ols_run.mojo,
core/linear_boundary_run.mojo) over the entries
of the `DeviceRoute` it is handed, the same slots the estimator's own doors
read: `entry` the fit table, `second` predict, `third` the weighted /
one-column Ridge solve, `fourth` the decomposition entry of the TSQR
LinearRegression fit. The score is the library's one R^2 body
(core/seam_metrics.mojo).

MEMBER_OP_NEW parameters (Float64 words): [0] kind (0 LinearRegression,
1 Ridge), [1] fit_intercept (0 / 1), [2] alpha (Ridge; ignored for kind 0).
Views: X dense row-major host float32; y and sample weights host float32
vectors (one target). THE 2-D y (lane w3f3-k, Ridge; lane w935a, LinearRegression;
MEMBER_CAN_MULTI_OUTPUT, as scikit-learn's): y rows x targets, fitted in ONE solve
for every target (Ridge: core/linear_fit_run.mojo `linear_ridge_targets_run`, the
estimator's own multi-target route; LinearRegression: one singular value
decomposition, glm/ridge_named_run.mojo 'svd' without a penalty), predict rows x targets, score the
targets' averaged R^2; the COEF block is targets x features and the SCALARS
block the targets' intercepts then the y mean. THE FOLD (lane vdf-scope-linear;
MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE, Ridge and LinearRegression (lane
vdf-scope-linear2: its one-entry centered TSQR fit, `_fold_device`) on an image with LF_HAS_SLOT_X): X is
the WHOLE host base and `call.row_index` the fold's rows (int32 or int64); X stays
resident in the caller's `resident()` scope (the x_prep family store,
core/member_fold_x.mojo), the fold's rows are taken on the device and every fit
route and both prediction entries read them there (core/fold_x_device.mojo; lane
vdf-scope-linear4: weighted, alpha 0, one column, several targets and the LF_PREP
centering too, `_fold_device`); y and the weights are the base's columns taken
through the index on the host. THE DEVICE HAND-OFF (lane w29-device-io; MEMBER_DEVICE_X_FIT | _X_PREDICT on those
routes): X may be a hand-off slot, read by the same entries as THE FOLD X WORD (`_handoff_op`). Anything else is
refused in words (a device-home view, a column index); the
caller's UNPACK admits the data (finite, shapes) exactly as the estimator's
own door does (MEMBER_CAN_TEST_ROWS clear: the fit and predict entries do
not test finiteness). OUTPUTS answers PREDICT only: one float32 column
(`out_dtype` MEMBER_F32). `call.fit_output = MEMBER_OP_PREDICT` writes the training
rows' predictions to `dst` in the fit call. SCORE reads sample weights.

Fitted-state blocks (MEMBER_OP_EXPORT / MEMBER_OP_IMPORT), in index order:
`MEMBER_BLOCK_COEF` float32 1 x features; `MEMBER_BLOCK_SCALARS` float64
[intercept, y mean]; `MEMBER_BLOCK_FAMILY` float32 1 x features, the column
means of the fit (zeros without an intercept). An import needs the first
two; the means default to zeros. A Ridge fitted by another solver than the
eigen solve (lanes w708a, w768a) holds a fourth, `LINEAR_MEMBER_BLOCK_SOLVER`
float64 [1], its solver_ code, and an 'lsqr' fit a fifth,
`LINEAR_MEMBER_BLOCK_N_ITER` float64 [targets], its n_iter_. A
LinearRegression (audit w1107a) holds what rank_ and singular_ are read
from: `LINEAR_MEMBER_BLOCK_SPECTRUM` float64 [form, side, tol, then once
they were read singular_ and rank_], and until then a fifth,
`LINEAR_MEMBER_BLOCK_FACTOR` float32 rows x side (glm/linear_model_state.mojo
`linear_factor_rows`): the TSQR's R, the Gram matrix's eigendecomposition or,
of several targets, the singular values, whichever the coefficients were
solved by. A fit with positive=True has neither, as scikit-learn's.

THE NAMED SOLVERS (lane w768a; Ridge, FIT option word [3], RIDGE_SOLVER_*):
'cholesky' is the `third` entry's solve for any target count; 'svd', 'lsqr'
and 'sparse_cg' run glm/ridge_named_run.mojo over the `entry` table's
preparation, the `fourth` table and the sparse.linalg entry
(spectral/seam_sparse_linalg.mojo).

positive=True (Ridge; FIT option words [positive, max_iter (-1: None), tol];
LinearRegression, word [0] alone, without a penalty: lane w849): the
non-negative fit of every target on the `third` entry
(core/linear_fit_run.mojo `linear_ridge_targets_run` with a step cap,
x_linear/ridge_positive.mojo), RidgeClassifier's body; the notice of a fit
max_iter cut is `MEMBER_BLOCK_NOTICES`.

The fitted state (coefficients, column means, intercept) is OWNED here, in a
process-wide store of fixed chunks: a slot never moves once minted, so a fit
or predict runs on its slot without the store's lock; the lock covers only
mint, free and the handle lookup (two atomic operations per member call).
Members are independent: a caller runs folds and candidates on its own
workers, one handle each. Serial by nature here: the store's bookkeeping.

SEVERAL MEMBERS IN ONE REQUEST (lane w1426; core/abi/abi_members.mojo, MEMBER_READS_MEMBERS of a live Ridge state):
MEMBER_OP_FIT with MEMBER_FIT_MEMBERS fits the Ridge members of a set whose lone fit is the centered-Gram route, on a
GPU route whose table has LF_GRAM_MEMBERS: the members of one fold share its rows, means, Gram and cross products, each
has its own Cholesky, and the whole request waits twice (`_fit_members`; glm/impl/gram_members.mojo). Each member's words
are its lone fit's. THE WEIGHTED ENTRY'S MEMBERS (lane w1431; `_fit_members_chol`, x_linear/ridge_members.mojo): a Ridge
with sample weights, one column, a 2-D y, solver='cholesky' or positive=True is fitted by ONE request of the `third`
entry (RIDGE_FIT_MEMBERS): a fold's rows, finite test and statistics made once, each member's factor and solves (or its
non-negative pivoting, a round of every live member's steps a wait) behind them, one wait for all. THE NAMED SOLVERS'
MEMBERS (`_fit_members_named`; glm/ridge_named_run.mojo): a fold's preparation once, 'sag' and 'saga' side by side. A
LinearRegression is not asked: its fits are the lone ones.
SEVERAL MEMBERS' OWN SCORES (lane w1443; `_score_members`): the candidates over one side predict in one launch set.
"""
from core.member_convert import member_convert  # lane w1443: a member's column of several members' predictions
from core.abi.abi_reads import MEMBER_READS_MEMBERS, MEMBER_READS_SCORE_MEMBERS, MEMBER_READS_Y_COLUMNS
from core.device_route import DeviceRoute
from glm.linear_boundary_run import linear_predict_run
from glm.linear_fit_run import linear_ridge_run
from glm.linear_fit_types import LinearFitRequest, LinearFitResult, LinearOlsPlan
from glm.linear_model_state import LinearModelState, linear_state_predict_request
from glm.linear_ols_run import linear_ols_plan, linear_ols_one_entry, linear_ols_run
from core.seam_metrics import seam_score_r2_weighted  # the library's one R^2 body
from glm.linear_fit_run import linear_ridge_targets_run
from glm.linear_boundary_run import linear_predict_targets_run
from std.memory import unsafe_memcpy
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_SCORE, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_CAN_FIT, MEMBER_CAN_PREDICT,
    MEMBER_CAN_SCORE, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_CAN_SAMPLE_WEIGHT, MEMBER_CAN_COEF, MEMBER_GIL_FREE,
    MEMBER_CAN_MULTI_OUTPUT, MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE, MEMBER_X_UNTESTED, MEMBER_BLOCK_COEF,
    MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE, member_call_from_spans,
    member_unsupported,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64
# lane w708a: Ridge's positive=True (its FIT option words, its step cap, its notice)
from core.abi.abi_core import MEMBER_CAN_NOTICES, MEMBER_BLOCK_NOTICES
from core.member_history import history_asked, fit_option
from core.member_notices import member_notice_add, MEMBER_NOTICE_WORDS
from core.member_notice_code_ridge_positive import MEMBER_NOTICE_RIDGE_POSITIVE_CUT
from core.member_notice_code_sag_max_iter import MEMBER_NOTICE_SAG_MAX_ITER
from x_linear.ridge_words import ridge_positive_cap
from glm.linear_fit_types import LF_FLAGS, LF_HAS_SLOT_X
from core.native_descriptor_call import native_descriptor_call
from core.member_fold_x import (
    MemberFoldX, member_fold_x_open, member_fold_x_finish, member_fold_take_f32,
    member_fold_store_ready, member_fold_store,
)
from core.fold_x_word import fold_x_slot
from core.arena_cache_run import arena_cache_free
from core.abi.abi_residency import MEMBER_DEVICE_DST_PREDICT, MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_X_PREDICT
from core.member_handed_dst import MemberHandedDst
from core.member_predict_dst import member_call_at
from core.io.io_core import member_is_handoff, member_handoff_route
from core.io.io_enter import member_handoff_enter
from core.abi.abi_residency import MEMBER_DEVICE_Y_FIT  # lane w1090: `_fit_whole`
from core.io.io_enter import member_y_home
# lane w1090c: the weights in a slot, and [y | weights] laid out there for the weighted Ridge routes
from core.io.io_block import MemberBlockParts, member_handoff_block
from core.io.io_core import MemberHandoff, member_x_word
from core.io.io_enter import member_w_home
from core.member_predict_dst import MemberLeft
from core.abi.abi_residency import MEMBER_DEVICE_W_FIT
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from core.host_finite_scan import host_all_finite_f32
# Ridge's named solvers (lane w768a), and a fold's X read back for them
from core.prep_entry_table import xp_transport_call
from core.transport_abi import XP_DEV_READ
from glm.ridge_named_run import (
    RIDGE_SOLVER_AUTO, RIDGE_SOLVER_CHOLESKY, RIDGE_SOLVER_LBFGS, RIDGE_SOLVER_SAGA, RIDGE_SOLVER_SVD,
    ridge_named_run, ridge_named_there, ridge_solver_named, ridge_steps_cut,
)
from glm.ridge_named_run import ridge_named_members_run  # lane w1431: a fold group's members over one preparation
# audit w1107a: LinearRegression's rank_ and singular_
from glm.linear_fit_types import LF_FACTOR, LinearFactor
from glm.linear_model_state import (
    LINEAR_FACTOR_EIGEN, LINEAR_FACTOR_NONE, LINEAR_FACTOR_R, LINEAR_FACTOR_VALUES, linear_factor_rows,
)
from glm.ridge_named_run import least_squares_rank, least_squares_spectrum
# lane w1090h: a named solver's X, y and weights in slots, and the notice of the one that takes them home
from core.io.io_core import member_handoff_finite, member_word_view
from core.member_walk import walk_take_f32, walk_take_f64
from core.member_notice_code_ridge_home import MEMBER_NOTICE_RIDGE_HOME
from core.ridge_home_words import RIDGE_HOME_LINEAR, RIDGE_HOME_RIDGE
# lane w1426: several Ridge members fitted by one request (`_fit_members`)
from core.abi.abi_members import (
    MEMBER_FIT_MEMBERS, MEMBERS_FITTED, MembersAt, member_members_answer, member_members_call,
    member_members_of, member_members_refuse,
)
from core.device_plan import device_plan_current
from core.session_room import session_room  # how many folds' rows one request holds on the device (`_fit_members`)
from core.hostptr import f32_ptr
from core.io.io_enter import MemberHandoffSaved
from core.lm_finish import lm_intercept
from core.member_fold_x import member_fold_x_close
from glm.gram_members_types import GRAM_MEMBER_FITTED, GramMembers
from glm.linear_fit_types import LF_GRAM_MEMBERS, LF_HAS_GRAM, LF_HAS_GRAM_MEMBERS
# lane w1431: the Ridge members whose lone fit is the weighted entry, fitted by one request (`_fit_members_chol`)
from core.native_descriptor_abi import NativeDescriptorCall
from glm.linear_fit_types import ridge_fit_result_words
from glm.ridge_members_types import RIDGE_FIT_MEMBERS, RIDGE_MEMBER_FITTED, RidgeMembers

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216


struct LinearMemberSlot(Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var ridge: Bool
    var intercept: Bool
    var alpha: Float64
    var state: LinearModelState
    var coef: List[Float32]
    var mean: List[Float32]
    var scalars: List[Float64]
    # THE 2-D y (lane w3f3-k): the target count (coef is targets x features,
    # scalars the targets' intercepts then the y mean) and the intercepts as
    # the multi-target predict reads them. (The score's kept predictions
    # buffer was removed in wave 7 round 1: the score's own call holds it.)
    var targets: Int
    var intercepts: List[Float64]
    # solver_'s code (RIDGE_SOLVER_*, glm/ridge_named_run.mojo: the solver that ran, lane w768a; RIDGE_SOLVER_LBFGS the
    # positive=True fit's, lane w708a), 'lsqr''s iterations of each target (n_iter_; empty: None), and the fit's notices
    # (core/member_notices.mojo words; the positive=True solve max_iter cut)
    var code: Int
    var iterations: List[Float64]
    var notices: List[Float64]
    var solver: List[Float64]  # the export's words: `code` and intercept_'s extent (-1 a float; lane w708c)
    # LinearRegression's singular_ and rank_ (audit w1107a): `factor` what the fit worked by, moved here instead of
    # released (glm/linear_fit_types.mojo), until the first read makes them from it (`_spectrum_made`); `spectrum` then
    # [LINEAR_FACTOR_NONE, how many, tol, singular_'s words, rank_], and before it [form, side, tol] once a save asked.
    # Neither: none (positive=True)
    var spectrum: List[Float64]
    var factor: LinearFactor

    def __init__(out self):
        self.ridge = False
        self.intercept = True
        self.alpha = 0.0
        self.state = LinearModelState()
        self.coef = List[Float32]()
        self.mean = List[Float32]()
        self.scalars = List[Float64]()
        self.targets = 1
        self.intercepts = List[Float64]()
        self.code = RIDGE_SOLVER_AUTO
        self.iterations = List[Float64]()
        self.notices = List[Float64]()
        self.solver = List[Float64]()
        self.spectrum = List[Float64]()
        self.factor = LinearFactor()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# LinearMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same
# refusals; FREE's cleared lists are freed after the unlock). V4: the store became MemberStoreTable[LinearMemberSlot]
# (generation / live moved from the slot to the store's cell); name and version moved together.
# V3 (wave 7 round 1): LinearMemberSlot lost its `predictions` field.
# V5 (lane w708a): LinearMemberSlot gained `positive`, `notices` and `solver`; name and version moved together.
# V6 (lane w768a): `positive` became `code` (which solver ran) and `iterations` came; name and version moved together.
# V7 (lane w1107): `spectrum` and `factor` came; name and version moved together.
comptime _STORE = MemberStore[LinearMemberSlot, "MojolearnLinearMemberStoreV7", 7, "linear", _CHUNK, _INDEX_SPAN]

#: Ridge's `positive`, `max_iter` and `tol`: its FIT option words (core/schema/linear.json; lane w708a), RidgeClassifier's
#: layout (x_linear/xlinear_member.mojo); then its `solver` word (RIDGE_SOLVER_*; lane w768a)
comptime _FIT_OPTION_POSITIVE = 0
comptime _FIT_OPTION_MAX_ITER = 1
comptime _FIT_OPTION_TOL = 2
comptime _FIT_OPTION_SOLVER = 3
#: and its random_state (0: None), the row order of 'sag' and 'saga'
comptime _FIT_OPTION_SEED = 4
#: Ridge's solver_ code (float64 1 x 1: RIDGE_SOLVER_*, 0 'eig'; lane w708a): by name for every state, and the fourth
#: block of the BY-INDEX walk of a fit by any solver but 'eig'
comptime LINEAR_MEMBER_BLOCK_SOLVER = MEMBER_BLOCK_FAMILY + 1
#: Ridge's intercept_ and its extent (lane w708c; core/schema/linear.json block and shape_block), by name only: float64
#: 1 x targets and [targets]; without an intercept one word 0.0 and [-1], the float 0.0 for any y (scikit-learn 1.9.1
#: _base.py `_set_intercept`)
comptime LINEAR_MEMBER_BLOCK_INTERCEPT = MEMBER_BLOCK_FAMILY + 2
comptime LINEAR_MEMBER_BLOCK_INTERCEPT_SHAPE = MEMBER_BLOCK_FAMILY + 3
#: Ridge's n_iter_ (float64 1 x targets, lane w768a): solver='lsqr''s iterations, rows 0 (None) for every other solver; by
#: name for every state, and the fifth block of the BY-INDEX walk of an 'lsqr' fit
comptime LINEAR_MEMBER_BLOCK_N_ITER = MEMBER_BLOCK_FAMILY + 4
#: LinearRegression's `tol`, its FIT option word after `positive` (core/schema/linear.json; audit w1107a): rank_'s cut
comptime _FIT_OPTION_CUT = 1
#: What LinearRegression's singular_ and rank_ are read from (the module note; `spectrum` and `factor` of the slot): the
#: fourth and fifth blocks of the BY-INDEX walk of a fit that has them; no rows by name for any other. Between them
#: singular_ and rank_, by name only, made at their first read
comptime LINEAR_MEMBER_BLOCK_SPECTRUM = MEMBER_BLOCK_FAMILY + 5
comptime LINEAR_MEMBER_BLOCK_SINGULAR = MEMBER_BLOCK_FAMILY + 6
comptime LINEAR_MEMBER_BLOCK_RANK = MEMBER_BLOCK_FAMILY + 7
comptime LINEAR_MEMBER_BLOCK_FACTOR = MEMBER_BLOCK_FAMILY + 8
#: `spectrum`'s leading words: [form, side, tol]
comptime _SPECTRUM_HEAD = 3


def _mint(ridge: Bool, intercept: Bool, alpha: Float64) raises -> Int:
    """A new state holding the parameter words (built here, outside the store's lock)."""
    var state = LinearMemberSlot()
    state.ridge = ridge
    state.intercept = intercept
    state.alpha = alpha
    return _STORE.mint(state^)


def _name(ridge: Bool) -> String:
    return String("Ridge") if ridge else String("LinearRegression")


from core.member_refusals import member_dense_f32 as _dense, member_not_fitted as _not_fitted, member_whole_views as _whole, member_score_weights, member_weight_rows
from glm.linear_refusals import linear_index_bounds, linear_rows_bound
from core.abi.abi_core import MEMBER_CAN_WEIGHTED_SCORE  # lane w1047: score(sample_weight=)


def _x_untested(call: MutPointer[MemberCall, MutUntrackedOrigin]) -> Bool:
    """MEMBER_X_UNTESTED (core/member_abi.mojo): the caller deferred X's
    finite test to this member, as the public doors deferred it to the
    entries (lane typed-core-L1, wave 3)."""
    return (call[].flags & MEMBER_X_UNTESTED) != 0


def _refuse_x(estimator: String) raises:
    # The entry wording; the caller's UNPACK maps it to scikit-learn's
    # (`admitted_finite_entry_refuse`), with the estimator's class name.
    raise Error("ValueError: mojolearn: X contains NaN or infinity (" + estimator + " member)")


def _scan_x(call: MutPointer[MemberCall, MutUntrackedOrigin], estimator: String) raises:
    """The host scan the public doors made where no entry tests X (parallel
    across host cores, core/host_finite_scan.mojo)."""
    if not host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=call[].x.data),
                               call[].x.rows * call[].x.cols):
        _refuse_x(estimator)


def _handoff_op(slot: MutPointer[LinearMemberSlot, MutUntrackedOrigin],
                call: MutPointer[MemberCall, MutUntrackedOrigin], operation: Int) raises:
    """THE DEVICE HAND-OFF (lane w29-device-io; core/member_abi.mojo): FIT / PREDICT / SCORE of a hand-off X, read by
    every fit route and both prediction entries as THE FOLD X WORD (`_route_slot_x`: the routes `_fold_op` reads a
    fold slot on), so the rows never visit the host. A deferred finite test (MEMBER_X_UNTESTED) is made on the device
    by `member_handoff_enter` (the host scans `_scan_x` makes for a host X are never made of a slot). The caller's
    view and flags are restored before this returns or raises."""
    var estimator = _name(slot[].ridge)
    if not _route_slot_x(call):
        raise Error("TypeError: a " + estimator + " member reads a hand-off X only on a GPU route whose entries read "
                    + "X by address")
    var saved = member_handoff_enter(call, estimator)
    try:
        if operation == MEMBER_OP_FIT:
            _fit_whole(slot, call)
        elif operation == MEMBER_OP_PREDICT:
            _predict_whole(slot, call)
        else:
            _score_whole(slot, call)
    finally:
        saved.restore(call)


def _fit(slot: MutPointer[LinearMemberSlot, MutUntrackedOrigin], call: MutPointer[MemberCall, MutUntrackedOrigin]) raises:
    if (call[].flags & MEMBER_FIT_MEMBERS) != 0:  # (lane w1426: one bit test a fit; 0 of every lone fit)
        _fit_members_both(call)  # (lane w1431: the centered-Gram request, then the weighted entry's)
        return
    if member_is_handoff(call[].x):
        _handoff_op(slot, call, MEMBER_OP_FIT)
        return
    if call[].row_index.rows > 0 and call[].column_index.rows == 0:
        _fold_op(slot, call, MEMBER_OP_FIT)
        return
    _fit_whole(slot, call)


def _fit_whole(slot: MutPointer[LinearMemberSlot, MutUntrackedOrigin], call: MutPointer[MemberCall, MutUntrackedOrigin],
               gather: Int = 0) raises:
    """`gather` (lane w1431): 0, a fit. Else the address of a `_NamedKept`: a fit by a NAMED solver is made ready by
    every statement below and `_fit_named`'s, and its request is KEPT there, not run (`_fit_members_named` runs it with
    its fold group's over one preparation, and then `_named_done`); any other fit is refused. One compare a lone fit
    that names no solver."""
    var estimator = _name(slot[].ridge)
    var route = call[].route
    var rows = call[].x.rows
    var cols = call[].x.cols
    _whole(call, estimator)
    if call[].fit_output != 0 and call[].fit_output != MEMBER_OP_PREDICT:
        member_unsupported(estimator, call[].fit_output)
    _dense(call[].x, "X", estimator)
    _dense(call[].y, "y", estimator)
    if call[].y.cols < 1:
        raise Error("ValueError: a " + estimator + " member fits one target column or more")
    if call[].y.rows != rows:
        raise Error("ValueError: X and y have different numbers of rows")
    linear_index_bounds(estimator, rows, cols + Int(slot[].intercept), call[].y.cols)
    var weights = 0
    if call[].weights.rows > 0:
        member_weight_rows(call[].weights, rows, estimator)
        weights = call[].weights.data
    # positive, max_iter and tol (lane w708a): Ridge's FIT option words 0 to 2, read once per fit; the last two only
    # with the first or a named iterative solver. No cap: the unconstrained solve. The non-negative fit runs on the
    # several-target route for every target count (one entry, one body: x_linear/ridge_positive.mojo). The solver's word
    # (lane w768a) is resolved here, once per fit: 'cholesky' is that route's own solve, 'svd', 'lsqr' and 'sparse_cg'
    # glm/ridge_named_run.mojo's
    var named = RIDGE_SOLVER_AUTO
    if slot[].ridge:
        named = Int(fit_option(call, _FIT_OPTION_SOLVER))
        if history_asked(call, _FIT_OPTION_POSITIVE):
            named = RIDGE_SOLVER_LBFGS
    elif history_asked(call, _FIT_OPTION_POSITIVE):
        # lane w849: LinearRegression's non-negative least squares is that same solve without a penalty (`_fit_targets`)
        named = RIDGE_SOLVER_LBFGS
    elif call[].y.cols > 1:
        # lane w935a: LinearRegression's least squares of several targets, one singular value decomposition of X for all of
        # them (`ridge_named_run`'s 'svd' without a penalty: the minimum-norm solution, as scikit-learn's lstsq answers)
        named = RIDGE_SOLVER_SVD
    slot[].notices = List[Float64]()
    slot[].solver = List[Float64]()
    slot[].iterations = List[Float64]()
    slot[].spectrum = List[Float64]()
    slot[].factor = LinearFactor()
    # (lane w1090; lane w1090c; lane w1090h) targets and weights in slots are read there by every route. Of the three named
    # solvers (glm/ridge_named_run.mojo) each reads X, y and the weights where they lie ('lsqr' since lane w1090i), as
    # LinearRegression's several targets by 'svd' do (`ridge_named_there`: one capability call, asked only by a named fit
    # handed a slot); on a route whose table keeps no matrix on the device they come home, once and
    # counted, and the fit says so (MEMBER_NOTICE_RIDGE_HOME). Before lane w1090h all three brought y and the weights home and read X out of its slot,
    # silently. The weighted Ridge routes read y and the weights as ONE block: it is laid out on the device from the two
    # slots (`member_handoff_block`), where lane w1090 brought y home to join them; LinearRegression's weighted fit reads
    # the two words apart (glm/impl/ols_prep_device.mojo)
    var y_words = List[Float32]()
    var w_words = List[Float32]()
    var block = MemberLeft(MemberHandoff())
    var joined = 0
    if ridge_solver_named(named):
        var home = False
        if call[].x.data < 0 or call[].y.data < 0 or weights < 0:
            home = not ridge_named_there(named, route)
        if home:
            member_y_home(call, y_words)
            if weights < 0:
                member_w_home(call, w_words)
                weights = call[].weights.data
        slot[].code = named if slot[].ridge else RIDGE_SOLVER_AUTO  # (solver_ is Ridge's, as below)
        _fit_named(slot, call, weights, named, home, gather)
        _ = len(y_words)
        _ = len(w_words)
        if home:
            member_notice_add(slot[].notices, MEMBER_NOTICE_RIDGE_HOME,
                              Float64(RIDGE_HOME_RIDGE if slot[].ridge else RIDGE_HOME_LINEAR), Float64(named))
        return
    if gather != 0:
        raise Error("RuntimeError: mojolearn: only a fit by a named solver is made ready for a request of several")
    if (weights != 0 and (call[].y.data < 0 or weights < 0)
            and (slot[].ridge or call[].y.cols > 1 or named != RIDGE_SOLVER_AUTO)):
        var parts = MemberBlockParts()
        parts.words_at(call[].y.data, rows * call[].y.cols)
        parts.words_at(weights, rows)
        block = MemberLeft(member_handoff_block(route, parts))
        joined = member_x_word(block.slot.view())
    if call[].y.cols > 1 or named != RIDGE_SOLVER_AUTO:
        slot[].code = named if named != RIDGE_SOLVER_AUTO else RIDGE_SOLVER_CHOLESKY  # the entry's solve
        if not slot[].ridge:
            slot[].code = RIDGE_SOLVER_AUTO  # solver_ is Ridge's: a LinearRegression state keeps no solver block
        _fit_targets(slot, call, weights, joined)
        _ = block^  # the joined block, read by the fit through its word
        return
    # what the one-target route runs (`linear_ridge_run`): the Cholesky entry with weights or one column, else the eigen
    # solve
    slot[].code = RIDGE_SOLVER_CHOLESKY if slot[].ridge and (weights != 0 or cols == 1) else RIDGE_SOLVER_AUTO
    slot[].targets = 1
    slot[].state = LinearModelState()
    slot[].coef = List[Float32](length=cols, fill=0.0)
    slot[].mean = List[Float32](length=cols, fill=0.0)
    # THE FOLD X WORD's prepared X (lane vdf-scope-linear4): a fold fit whose
    # route centers or row-scales X (LF_PREP) keeps the prepared X in a slot
    # of the fold store; its word lands in `prep`, freed here after the fit.
    # (audit w1090b) its second word: the prepared y's, for targets in a slot (glm/linear_fit_run.mojo `linear_prep_y_out`)
    var prep = List[Int64](length=2 if call[].x.data < 0 else 0, fill=Int64(0))  # no allocation for a host X
    var request = LinearFitRequest(call[].x.data, call[].y.data, weights, Int(slot[].coef.unsafe_ptr()),
        Int(slot[].mean.unsafe_ptr()), rows, cols, slot[].intercept, slot[].alpha if slot[].ridge else 0.0,
        Int(prep.unsafe_ptr()) if call[].x.data < 0 else 0, joined)
    var result = LinearFitResult()
    var failure = String("")
    try:
        if slot[].ridge:
            # The public Ridge door admits X finite (a snapshot); a caller that
            # deferred the test gets the host scan here.
            if _x_untested(call):
                _scan_x(call, estimator)
            result = linear_ridge_run(route.entry.call, route.third.call, request)
        else:
            var plan = linear_ols_plan(route.entry.call, rows, cols, estimator)
            var decomp = route.entry.call
            if plan.tsqr:
                decomp = route.fourth.call
            plan.one_entry = linear_ols_one_entry(plan, decomp, slot[].intercept, weights != 0)
            # THE DOOR'S FINITE RULE (was providers/python/linear_ols_boundary_unpack.mojo:68-79):
            # the one-entry centered TSQR tests X's words on upload; every
            # other route scans X once on the host, before the fit.
            if _x_untested(call) and not plan.one_entry:
                _scan_x(call, estimator)
            result = linear_ols_run(route.entry.call, decomp, request, plan, route.vendor)
    except error:
        failure = String(error)
    if len(prep) > 0 and prep[0] < 0:
        try:
            arena_cache_free(member_fold_store(call), fold_x_slot(Int(prep[0])))
        except free_error:
            if failure.byte_length() == 0:
                failure = "RuntimeError: a " + estimator + " member's prepared X slot was not freed: " + String(free_error)
    if len(prep) > 1 and prep[1] < 0:
        try:
            arena_cache_free(member_fold_store(call), fold_x_slot(Int(prep[1])))
        except free_error:
            if failure.byte_length() == 0:
                failure = "RuntimeError: a " + estimator + " member's prepared y slot was not freed: " + String(free_error)
    _ = prep^
    _ = block^  # the joined block, read by the fit through its word
    if failure.byte_length() > 0:
        raise Error(failure)
    slot[].scalars = List[Float64](length=2, fill=0.0)
    slot[].scalars[0] = result.intercept
    slot[].scalars[1] = result.ymean
    _target_state(slot, cols)
    if not slot[].ridge:
        # (audit w1107a) what rank_ and singular_ are made from when they are asked: the fit's own lists or device
        # buffers, moved here instead of released
        swap(slot[].factor, result.factor)
        slot[].factor.cut = fit_option(call, _FIT_OPTION_CUT)
    if call[].fit_output == MEMBER_OP_PREDICT:
        _predict(slot, call)


def _factor_home(slot: MutPointer[LinearMemberSlot, MutUntrackedOrigin],
                 call: MutPointer[MemberCall, MutUntrackedOrigin]) raises:
    """`slot.factor` laid out in its `words` (audit w1107a; glm/linear_fit_types.mojo `LinearFactor`): one read of a GPU
    fit's three buffers, which are then released, or the host fit's three lists joined. Once per state that is asked for
    rank_ or singular_ or saved; a fit never does it."""
    if slot[].factor.form != LINEAR_FACTOR_EIGEN:
        return
    if slot[].factor.q_there:
        _ = native_descriptor_call(call[].route.entry.call, LF_FACTOR, [Int(MutPointer(to=slot[].factor))], List[Int](),
                                   List[Float64]())
    elif len(slot[].factor.values) > 0:
        slot[].factor.words.extend(slot[].factor.values.copy())
        slot[].factor.words.extend(slot[].factor.scale.copy())
        slot[].factor.values = List[Float32]()
        slot[].factor.scale = List[Float32]()


def _spectrum_made(slot: MutPointer[LinearMemberSlot, MutUntrackedOrigin],
                   call: MutPointer[MemberCall, MutUntrackedOrigin], block: Int) raises:
    """LinearRegression's singular_ or rank_ asked (audit w1107a): made at the first read, by one small decomposition of
    what the fit worked by (glm/ridge_named_run.mojo `least_squares_spectrum`), which is then released; a later read is
    two compares. A fit that is never asked keeps it and computes nothing."""
    if slot[].factor.form == LINEAR_FACTOR_NONE:
        if len(slot[].spectrum) == 0:
            raise Error("AttributeError: 'LinearRegression' object has no attribute '" + (
                String("singular_") if block == LINEAR_MEMBER_BLOCK_SINGULAR else String("rank_"))
                + "': a fit with positive=True has none, nor has a model made from its coefficients alone")
        return
    _factor_home(slot, call)
    var tol = slot[].factor.cut
    var values = least_squares_spectrum(call[].route, slot[].factor)
    var words: List[Float64] = [Float64(LINEAR_FACTOR_NONE), Float64(len(values)), tol]
    words.extend(values.copy())
    words.append(Float64(least_squares_rank(values, slot[].factor.form == LINEAR_FACTOR_EIGEN, tol)))
    slot[].spectrum = words^
    slot[].factor = LinearFactor()


def _spectrum_admit(slot: MutPointer[LinearMemberSlot, MutUntrackedOrigin], cols: Int) raises:
    """The two blocks of an import, whose sizes a later read indexes by: refused when they do not agree with the
    coefficients. A state whose attributes are not made yet takes its factor's form from the first. Once per import of a
    LinearRegression that has them."""
    var held = len(slot[].factor.words)
    if len(slot[].spectrum) == 0 and held == 0:
        return
    var words = slot[].spectrum.copy()
    var agrees = len(words) >= _SPECTRUM_HEAD and words[2] >= 0.0
    if agrees and words[0] == Float64(LINEAR_FACTOR_NONE):
        var p = len(words) - _SPECTRUM_HEAD - 1
        agrees = p >= 1 and p <= cols and words[1] == Float64(p) and held == 0
        agrees = agrees and words[len(words) - 1] >= 0.0 and words[len(words) - 1] <= Float64(p)
    elif agrees:
        var whole = words[0] == Float64(LINEAR_FACTOR_R) and words[1] == Float64(cols + 1)
        var part = words[0] == Float64(LINEAR_FACTOR_EIGEN) or words[0] == Float64(LINEAR_FACTOR_VALUES)
        part = part and words[1] >= 1.0 and words[1] <= Float64(cols)
        agrees = (whole or part) and len(words) == _SPECTRUM_HEAD
        agrees = agrees and held == linear_factor_rows(Int(words[0]), Int(words[1])) * Int(words[1])
        if agrees:
            slot[].factor.form = Int(words[0])
            slot[].factor.side = Int(words[1])
            slot[].factor.cut = words[2]
    if not agrees:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a LinearRegression state's singular value blocks "
                    + "do not have the sizes they state")


def _target_state(slot: MutPointer[LinearMemberSlot, MutUntrackedOrigin], cols: Int):
    """The fitted state of a one-target slot from its SCALARS block (the intercept, the y mean): a fit's and an
    import's last statements."""
    slot[].state.coef = Int(slot[].coef.unsafe_ptr())
    slot[].state.coef_count = cols
    slot[].state.features = cols
    slot[].state.intercept = slot[].scalars[0]
    slot[].state.mean = Int(slot[].mean.unsafe_ptr())
    slot[].state.ymean = slot[].scalars[1]
    slot[].state.has_coef = True
    slot[].state.fitted = True


def _fit_targets(slot: MutPointer[LinearMemberSlot, MutUntrackedOrigin],
                 call: MutPointer[MemberCall, MutUntrackedOrigin], weights: Int, joined: Int = 0) raises:
    """`joined` (lane w1090c): [y | weights] laid out on the device by `_fit_whole`, 0 none.
    THE 2-D y (lane w3f3-k): Ridge on every target of a rows x targets y
    in one solve (`linear_ridge_targets_run`, the estimator's own
    multi-target route through the route's `third` entry); and Ridge with
    positive=True on any target count (lane w708a), whose fit max_iter cuts
    keeps scikit-learn's warning (MEMBER_NOTICE_RIDGE_POSITIVE_CUT)."""
    var route = call[].route
    var rows = call[].x.rows
    var cols = call[].x.cols
    var targets = call[].y.cols
    slot[].state = LinearModelState()
    slot[].coef = List[Float32](length=targets * cols, fill=0.0)
    slot[].mean = List[Float32](length=cols, fill=0.0)
    slot[].intercepts = List[Float64](length=targets, fill=0.0)
    var request = LinearFitRequest(call[].x.data, call[].y.data, weights, Int(slot[].coef.unsafe_ptr()),
        Int(slot[].mean.unsafe_ptr()), rows, cols, slot[].intercept, slot[].alpha if slot[].ridge else 0.0, 0, joined)
    var cap = 0
    var given_iter = -1.0
    var tol = 0.0
    if not slot[].ridge:
        cap = ridge_positive_cap(given_iter)  # LinearRegression(positive=True): scikit-learn's has no max_iter and no tol
    elif slot[].code == RIDGE_SOLVER_LBFGS:
        given_iter = fit_option(call, _FIT_OPTION_MAX_ITER)
        tol = fit_option(call, _FIT_OPTION_TOL)
        cap = ridge_positive_cap(given_iter)
    if linear_ridge_targets_run(route.third.call, request, targets, Int(slot[].intercepts.unsafe_ptr()), cap, tol):
        member_notice_add(slot[].notices, MEMBER_NOTICE_RIDGE_POSITIVE_CUT, given_iter, tol)
    _fitted_targets(slot, call, targets, cols)


struct _NamedKept(Movable):
    """One member's fit by a named solver, made ready by `_fit_whole` and `_fit_named` and NOT run (lane w1431,
    `_fit_members_named`): the lone fit's own request and settings, kept until its fold group's run returned."""
    var ready: Bool
    var request: LinearFitRequest
    var solver: Int
    var targets: Int
    var most: Int
    var seed: Int
    var tol: Float64

    def __init__(out self):
        self.ready = False
        self.request = LinearFitRequest(0, 0, 0, 0, 0, 0, 0, False, 0.0)
        self.solver = 0
        self.targets = 0
        self.most = 0
        self.seed = 0
        self.tol = 0.0


def _named_done(slot: MutPointer[LinearMemberSlot, MutUntrackedOrigin],
                call: MutPointer[MemberCall, MutUntrackedOrigin], solver: Int, most: Int, rows: Int, cols: Int,
                targets: Int, mut singular: List[Float32]) raises:
    """What `_fit_named` does once its solver wrote the coefficients, the intercepts and `slot.iterations`: the notice
    of a 'sag' / 'saga' fit max_iter cut, LinearRegression's factor (`singular`: the values 'svd' factored by), the
    fitted state. One body for a lone fit and for a member of a request of several (`_fit_members_named`)."""
    if ridge_steps_cut(solver, slot[].iterations, most):
        member_notice_add(slot[].notices, MEMBER_NOTICE_SAG_MAX_ITER, 0.0, 0.0)
    if not slot[].ridge:
        slot[].factor.form = LINEAR_FACTOR_VALUES
        slot[].factor.side = min(rows, cols)
        slot[].factor.cut = fit_option(call, _FIT_OPTION_CUT)
        swap(slot[].factor.words, singular)
    _fitted_targets(slot, call, targets, cols)


def _fit_named(slot: MutPointer[LinearMemberSlot, MutUntrackedOrigin],
               call: MutPointer[MemberCall, MutUntrackedOrigin], weights: Int, solver: Int, home: Bool,
               gather: Int = 0) raises:
    """`gather`: `_fit_whole`'s (0: a fit).
    Ridge by the solver the caller names, 'svd', 'lsqr' or 'sparse_cg' (glm/ridge_named_run.mojo; lane w768a), on any
    target count; LinearRegression on several targets by 'svd' without a penalty (lane w935a). `home` (lane w1090h): the
    solver takes host words here ('lsqr'; `_fit_whole` asked `ridge_named_there`), so a fold's or a hand-off's X (THE FOLD
    X WORD) is read out of its slot once, as its y and weights were by the caller; otherwise X, y and the weights go on as
    the words they are and a deferred finite test of an X in a slot is made on the device (one status word home)."""
    var rows = call[].x.rows
    var cols = call[].x.cols
    var targets = call[].y.cols
    var x = call[].x.data
    var held = List[Float32]()
    if x < 0 and home:
        held = List[Float32](unsafe_uninit_length=rows * cols)
        x = Int(held.unsafe_ptr())
        var dst: List[Int] = [x]
        var words: List[Int] = [fold_x_slot(call[].x.data), rows * cols]
        _ = xp_transport_call(member_fold_store(call), XP_DEV_READ, dst, words)
    if _x_untested(call):
        if x < 0:
            if not member_handoff_finite(call[].route, member_word_view(x, rows, cols)):
                _refuse_x(_name(slot[].ridge))
        elif not host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=x), rows * cols):
            _refuse_x(_name(slot[].ridge))
    slot[].state = LinearModelState()
    slot[].coef = List[Float32](length=targets * cols, fill=0.0)
    slot[].mean = List[Float32](length=cols, fill=0.0)
    slot[].intercepts = List[Float64](length=targets, fill=0.0)
    var request = LinearFitRequest(x, call[].y.data, weights, Int(slot[].coef.unsafe_ptr()),
        Int(slot[].mean.unsafe_ptr()), rows, cols, slot[].intercept, slot[].alpha if slot[].ridge else 0.0)
    var given_iter = fit_option(call, _FIT_OPTION_MAX_ITER)
    # (audit w1107a: LinearRegression has no max_iter; that word is its tol, rank_'s cut, and 'svd' reads neither cap nor
    # tolerance. The singular values it factors by are singular_: the decomposition's own words, moved here)
    var singular = List[Float32]()
    var most = Int(min(given_iter, 2147483647.0)) if given_iter > 0.0 else 0
    if gather != 0:
        # (lane w1431) a member of a request of several: the request is its fold group's run's now. A member whose
        # rows came home for its solver (`home`) is its lone fit's: the copy is this call's
        if home or not slot[].ridge:
            raise Error("RuntimeError: mojolearn: this named fit is not made ready for a request of several")
        var kept = MutPointer[_NamedKept, MutUntrackedOrigin](unsafe_from_address=gather)
        kept[].request = request.copy()
        kept[].solver = solver
        kept[].targets = targets
        kept[].most = most
        kept[].seed = Int(fit_option(call, _FIT_OPTION_SEED))
        kept[].tol = fit_option(call, _FIT_OPTION_TOL)
        kept[].ready = True
        return
    ridge_named_run(solver, call[].route, request, targets, Int(slot[].intercepts.unsafe_ptr()),
                    most, fit_option(call, _FIT_OPTION_TOL),
                    slot[].iterations, singular, Int(fit_option(call, _FIT_OPTION_SEED)) if slot[].ridge else 0)
    _ = len(held)  # read through its address above
    _named_done(slot, call, solver, most, rows, cols, targets, singular)


def _fitted_targets(slot: MutPointer[LinearMemberSlot, MutUntrackedOrigin],
                    call: MutPointer[MemberCall, MutUntrackedOrigin], targets: Int, cols: Int) raises:
    """The fitted state of a fit whose coefficients (targets x cols) and intercepts are in the slot, and its fit output:
    the last statements of `_fit_targets` and `_fit_named`."""
    slot[].targets = targets
    if targets == 1:
        slot[].scalars = [slot[].intercepts[0], 0.0]
        _target_state(slot, cols)
    else:
        _targets_state(slot, cols)
    if call[].fit_output == MEMBER_OP_PREDICT:
        _predict(slot, call)


def _targets_state(slot: MutPointer[LinearMemberSlot, MutUntrackedOrigin], cols: Int):
    """The fitted state of a multi-target slot (lane w3f3-k): the state
    words over its targets x cols coefficients, the SCALARS block (the
    intercepts, then a zero y mean)."""
    var targets = slot[].targets
    slot[].state.coef = Int(slot[].coef.unsafe_ptr())
    slot[].state.coef_count = cols * targets
    slot[].state.features = cols
    slot[].state.targets = targets
    slot[].state.intercept = 0.0
    slot[].state.mean = Int(slot[].mean.unsafe_ptr())
    slot[].state.ymean = 0.0
    slot[].state.has_coef = True
    slot[].state.fitted = True
    slot[].scalars = List[Float64](length=targets + 1, fill=0.0)
    for t in range(targets):  # small-loop(the targets' intercepts)
        slot[].scalars[t] = slot[].intercepts[t]


def _export(slot: MutPointer[LinearMemberSlot, MutUntrackedOrigin], call: MutPointer[MemberCall, MutUntrackedOrigin]) raises:
    """A view of one fitted block. The slot owns the words; they stay valid
    until this state's next fit, import or free."""
    if not slot[].state.fitted:
        _not_fitted(_name(slot[].ridge))
    var block = call[].block
    # the fitted blocks: coefficients, scalars, means, the solver_ code of a fit by another solver than 'eig' (lane
    # w708a), and an 'lsqr' fit's iterations (lane w768a)
    var count = 3
    if slot[].code != RIDGE_SOLVER_AUTO:
        count = 5 if len(slot[].iterations) > 0 else 4
    elif slot[].factor.form != LINEAR_FACTOR_NONE:
        count = 5  # (audit w1107a: LinearRegression's, whose `code` is always AUTO)
    elif len(slot[].spectrum) > 0:
        count = 4  # (its singular_ and rank_ are made)
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= count:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: this linear member state has " + String(count) + " fitted blocks")
        var walk: List[Int] = [MEMBER_BLOCK_COEF, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, LINEAR_MEMBER_BLOCK_SOLVER,
                               LINEAR_MEMBER_BLOCK_N_ITER]
        if not slot[].ridge:
            walk[3] = LINEAR_MEMBER_BLOCK_SPECTRUM
            walk[4] = LINEAR_MEMBER_BLOCK_FACTOR
        block = walk[block]
    if block == MEMBER_BLOCK_COEF:
        # targets x features (one row for one target; lane w3f3-k)
        call[].dst = MemberMatrix(Int(slot[].coef.unsafe_ptr()), slot[].targets, len(slot[].coef) // slot[].targets)
    elif block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == MEMBER_BLOCK_FAMILY:
        call[].dst = MemberMatrix(Int(slot[].mean.unsafe_ptr()), 1, len(slot[].mean))
    elif block == LINEAR_MEMBER_BLOCK_INTERCEPT:
        # SCALARS' leading words, every one 0.0 without an intercept: then the one float
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, slot[].targets if slot[].intercept else 1, MEMBER_F64)
    elif block == LINEAR_MEMBER_BLOCK_INTERCEPT_SHAPE or (block == LINEAR_MEMBER_BLOCK_SOLVER and slot[].ridge):
        if len(slot[].solver) == 0:  # made once per fitted state, at its first read
            slot[].solver = [Float64(slot[].code), Float64(slot[].targets) if slot[].intercept else -1.0]
        var words = Int(slot[].solver.unsafe_ptr()) + (8 if block == LINEAR_MEMBER_BLOCK_INTERCEPT_SHAPE else 0)
        call[].dst = MemberMatrix(words, 1, 1, MEMBER_F64)
    elif block == LINEAR_MEMBER_BLOCK_N_ITER and slot[].ridge:
        var n_iter = len(slot[].iterations)
        call[].dst = MemberMatrix(Int(slot[].iterations.unsafe_ptr()), 1 if n_iter > 0 else 0, n_iter, MEMBER_F64)
    elif block == LINEAR_MEMBER_BLOCK_SPECTRUM and not slot[].ridge:
        # (audit w1107a) for a save or a copy of the state: as it stands, nothing is computed
        if slot[].factor.form != LINEAR_FACTOR_NONE:
            slot[].spectrum = [Float64(slot[].factor.form), Float64(slot[].factor.side), slot[].factor.cut]
        var held = len(slot[].spectrum)
        call[].dst = MemberMatrix(Int(slot[].spectrum.unsafe_ptr()), 1 if held > 0 else 0, held, MEMBER_F64)
    elif block == LINEAR_MEMBER_BLOCK_FACTOR and not slot[].ridge:
        _factor_home(slot, call)
        var rows = linear_factor_rows(slot[].factor.form, slot[].factor.side)
        call[].dst = MemberMatrix(Int(slot[].factor.words.unsafe_ptr()), rows, slot[].factor.side if rows > 0 else 0)
    elif (block == LINEAR_MEMBER_BLOCK_SINGULAR or block == LINEAR_MEMBER_BLOCK_RANK) and not slot[].ridge:
        _spectrum_made(slot, call, block)
        var made = Int(slot[].spectrum.unsafe_ptr()) + 8 * _SPECTRUM_HEAD
        var p = len(slot[].spectrum) - _SPECTRUM_HEAD - 1
        if block == LINEAR_MEMBER_BLOCK_SINGULAR:
            call[].dst = MemberMatrix(made, 1, p, MEMBER_F64)
        else:
            call[].dst = MemberMatrix(made + 8 * p, 1, 1, MEMBER_F64)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a linear member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = count


def _import(slot: MutPointer[LinearMemberSlot, MutUntrackedOrigin], call: MutPointer[MemberCall, MutUntrackedOrigin]) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state."""
    var estimator = _name(slot[].ridge)
    if call[].block == MEMBER_BLOCK_COEF or call[].block == MEMBER_BLOCK_FAMILY:
        var count = call[].x.rows * call[].x.cols
        # the mean block may be empty (a state that keeps no X mean exports it 1 x 0; the completion fills zeros):
        # lane SFIX-RESTORE, so its SAVE walk restores; the coefficient block is checked at completion
        if count > 0 or call[].block == MEMBER_BLOCK_COEF:
            _dense(call[].x, "a fitted block", estimator)
        var words = List[Float32](length=count, fill=0.0)
        if count > 0:
            unsafe_memcpy(dest=words.unsafe_ptr(),
                src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=call[].x.data), count=count)
        if call[].block == MEMBER_BLOCK_COEF:
            slot[].state = LinearModelState()
            slot[].coef = words^
            # one row per target (lane w3f3-k)
            slot[].targets = max(call[].x.rows, 1)
            # the eigen solve's, unless the solver block follows (lane w708a)
            slot[].code = RIDGE_SOLVER_AUTO
            slot[].iterations = List[Float64]()
            slot[].notices = List[Float64]()
            slot[].solver = List[Float64]()
            slot[].spectrum = List[Float64]()
            slot[].factor = LinearFactor()
        else:
            slot[].mean = words^
    elif call[].block == MEMBER_BLOCK_SCALARS:
        var count = call[].x.rows * call[].x.cols
        if not call[].x.dense_host(MEMBER_F64) or count < 2:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the linear scalars block is host float64 words (each target's intercept, y mean)")
        var source = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].x.data)
        slot[].scalars = List[Float64](length=count, fill=0.0)
        for i in range(count):  # small-loop(the targets' intercepts and the y mean)
            slot[].scalars[i] = source[unsafe_offset=i]
    elif call[].block == LINEAR_MEMBER_BLOCK_SOLVER and slot[].ridge:
        # the fit's solver_ code (lanes w708a, w768a); a state without the block is the eigen solve's
        if not call[].x.dense_host(MEMBER_F64) or call[].x.rows * call[].x.cols != 1:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Ridge solver block is 1 host float64 word")
        var word = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].x.data)[unsafe_offset=0]
        if not (word >= 0.0 and word <= Float64(RIDGE_SOLVER_SAGA)):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Ridge solver block holds solver code " + String(word))
        slot[].code = Int(word)
        slot[].solver = List[Float64]()
    elif call[].block == LINEAR_MEMBER_BLOCK_N_ITER and slot[].ridge:
        # an 'lsqr' fit's iterations, a word a target (lane w768a)
        var count = call[].x.rows * call[].x.cols
        if not call[].x.dense_host(MEMBER_F64) or count != slot[].targets:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Ridge n_iter_ block is one host float64 word a target")
        var source = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].x.data)
        slot[].iterations = List[Float64](length=count, fill=0.0)
        for i in range(count):  # small-loop(the targets' iterations)
            slot[].iterations[i] = source[unsafe_offset=i]
    elif call[].block == LINEAR_MEMBER_BLOCK_SPECTRUM and not slot[].ridge:
        slot[].spectrum = walk_take_f64(call[].x, "LinearRegression", "singular value")  # (`_spectrum_admit`, below)
    elif call[].block == LINEAR_MEMBER_BLOCK_FACTOR and not slot[].ridge:
        slot[].factor.words = walk_take_f32(call[].x, "LinearRegression", "factorization")
    elif call[].block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a linear member has no fitted block " + String(call[].block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    var targets = slot[].targets
    var cols = len(slot[].coef) // targets
    if cols == 0 or len(slot[].scalars) != targets + 1 or cols * targets != len(slot[].coef):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted linear state needs its coefficient and scalars blocks")
    if not slot[].ridge:
        _spectrum_admit(slot, cols)
    if len(slot[].mean) != cols:
        slot[].mean = List[Float32](length=cols, fill=0.0)
    if targets > 1:
        # THE 2-D y (lane w3f3-k)
        slot[].intercepts = List[Float64](length=targets, fill=0.0)
        for t in range(targets):  # small-loop(the targets' intercepts)
            slot[].intercepts[t] = slot[].scalars[t]
        _targets_state(slot, cols)
        return
    _target_state(slot, cols)


def _predict(slot: MutPointer[LinearMemberSlot, MutUntrackedOrigin], call: MutPointer[MemberCall, MutUntrackedOrigin]) raises:
    if member_is_handoff(call[].x):
        _handoff_op(slot, call, MEMBER_OP_PREDICT)
        return
    if call[].row_index.rows > 0 and call[].column_index.rows == 0:
        _fold_op(slot, call, MEMBER_OP_PREDICT)
        return
    _predict_whole(slot, call)


def _predict_whole(slot: MutPointer[LinearMemberSlot, MutUntrackedOrigin], call: MutPointer[MemberCall, MutUntrackedOrigin]) raises:
    var estimator = _name(slot[].ridge)
    _whole(call, estimator)
    _dense(call[].x, "X", estimator)
    _dense(call[].dst, "the prediction buffer", estimator)
    linear_rows_bound(estimator, call[].x.rows)
    if slot[].targets > 1:
        _predict_targets(slot, call, call[].dst.data)
        return
    if call[].dst.rows != call[].x.rows or call[].dst.cols != 1:
        raise Error("ValueError: the prediction buffer holds one value per row of X")
    _predict_one(slot, call, call[].dst.data)


def _predict_one(slot: MutPointer[LinearMemberSlot, MutUntrackedOrigin],
                 call: MutPointer[MemberCall, MutUntrackedOrigin], dst: Int) raises:
    """The one-target predict: rows float32 at `dst` (PREDICT's buffer, or a score's own)."""
    var estimator = _name(slot[].ridge)
    # THE DOOR'S FINITE RULE (was providers/python/linear_predict_boundary_unpack.mojo:54-65, :83, :96):
    # a deferred test goes to the prediction entry (its status word); only a
    # width refusal scans first (scikit-learn refuses a non-finite X before
    # the feature count).
    var untested = _x_untested(call)
    if untested and call[].x.cols != slot[].state.features:
        _scan_x(call, estimator)
    var request = linear_state_predict_request(slot[].state, call[].x.data, dst, call[].x.rows, call[].x.cols, estimator)
    request.test_x = untested
    if linear_predict_run(call[].route.second.call, request) != 0:
        _refuse_x(estimator)


def _predict_targets(slot: MutPointer[LinearMemberSlot, MutUntrackedOrigin],
                     call: MutPointer[MemberCall, MutUntrackedOrigin], dst: Int) raises:
    """THE 2-D y's predict (lane w3f3-k): rows x targets float32 at `dst`
    (one call of the route's prediction entry with the T word), with
    the one-target predict's width check."""
    var estimator = _name(slot[].ridge)
    var rows = call[].x.rows
    var cols = call[].x.cols
    var targets = slot[].targets
    if not slot[].state.fitted:
        _not_fitted(estimator)
    var untested = _x_untested(call)
    if untested and cols != slot[].state.features:
        # scikit-learn refuses a non-finite X before the feature count
        _scan_x(call, estimator)
    if cols != slot[].state.features:
        raise Error("X has " + String(cols) + " features, but " + estimator + " is expecting "
            + String(slot[].state.features) + " features as input.")
    if dst == call[].dst.data and (call[].dst.rows != rows or call[].dst.cols != targets):
        raise Error("ValueError: the prediction buffer holds one value per row of X and target")
    # THE VIEW HOLD (lane typed-core-L1): the public `intercept_` of a
    # multi-target Ridge is a view of the SCALARS block, so its current words
    # are read here (the old door built this list from `intercept_` per call).
    # A CALL-LOCAL list, as the old door's (lane R3-LIN, wave 7 round 3): a
    # predict runs with the GIL released and two threads predict on one held
    # state at once, so a query never writes the slot (`slot[].intercepts`
    # was rewritten here per call since 7f24405063: concurrent writes of a
    # per-model buffer another thread's entry was reading).
    var intercepts = List[Float64](capacity=targets)
    for t in range(targets):  # small-loop(the targets' intercepts)
        intercepts.append(slot[].scalars[t])
    if linear_predict_targets_run(call[].route.second.call, call[].x.data, Int(slot[].coef.unsafe_ptr()),
            intercepts, dst, rows, cols, targets, untested) != 0:
        _refuse_x(estimator)


def _score(slot: MutPointer[LinearMemberSlot, MutUntrackedOrigin], call: MutPointer[MemberCall, MutUntrackedOrigin]) raises:
    if (call[].flags & MEMBER_FIT_MEMBERS) != 0:  # (lane w1443: one bit test a score; 0 of every lone score)
        _score_members(call)
        return
    if member_is_handoff(call[].x):
        _handoff_op(slot, call, MEMBER_OP_SCORE)
        return
    if call[].row_index.rows > 0 and call[].column_index.rows == 0:
        _fold_op(slot, call, MEMBER_OP_SCORE)
        return
    _score_whole(slot, call)


def _score_whole(slot: MutPointer[LinearMemberSlot, MutUntrackedOrigin], call: MutPointer[MemberCall, MutUntrackedOrigin]) raises:
    var estimator = _name(slot[].ridge)
    _whole(call, estimator)
    _dense(call[].x, "X", estimator)
    _dense(call[].y, "y", estimator)
    linear_rows_bound(estimator, call[].x.rows)
    if slot[].targets > 1:
        # THE 2-D y (lane w3f3-k): r2_score's uniform average over the targets.
        if call[].y.cols != slot[].targets or call[].y.rows != call[].x.rows:
            raise Error("ValueError: a " + estimator + " member scores its " + String(slot[].targets) + " targets")
        var of_rows = member_score_weights(call, estimator)
        # The predictions live for this call only, as the public door's own
        # buffer did (7f24405063^ providers/python/linear_score_boundary_unpack.mojo
        # `_score_targets`): a slot buffer kept rows x targets words alive in
        # the held state between calls (wave 7 round 1, lane R1-LIN).
        var predictions = List[Float32](length=max(call[].x.rows * slot[].targets, 1), fill=0.0)
        _predict_targets(slot, call, Int(predictions.unsafe_ptr()))
        call[].value = seam_score_r2_weighted(call[].y.data, Int(predictions.unsafe_ptr()), call[].x.rows,
            slot[].targets, of_rows)
        _ = predictions^  # read through its address above
        return
    if call[].y.cols != 1:
        raise Error("ValueError: a " + estimator + " member scores one target column")
    var weights = member_score_weights(call, estimator)
    if call[].y.rows != call[].x.rows:
        raise Error("mojolearn score: y_true and y_pred have different shapes (" + String(call[].y.rows)
            + ", 1) and (" + String(call[].x.rows) + ", 1)")
    var prediction = List[Float32](length=max(call[].x.rows, 1), fill=0.0)
    _predict_one(slot, call, Int(prediction.unsafe_ptr()))
    # the library's one R^2 body, float64 (metricsfn/member_score.mojo)
    call[].value = seam_score_r2_weighted(call[].y.data, Int(prediction.unsafe_ptr()), call[].x.rows, 1, weights)
    _ = len(prediction)  # read through its address above


def _route_slot_x(call: MutPointer[MemberCall, MutUntrackedOrigin]) -> Bool:
    """THE FOLD X WORD on this route (core/fold_x_device.mojo): the image's
    LF_GRAM fit and prediction entry read a device fold slot
    (LF_HAS_SLOT_X) and the image ships the x_prep family store. Asked with
    the capabilities only (once per member class at the caller's UNPACK)."""
    try:
        var flags = native_descriptor_call(call[].route.entry.call, LF_FLAGS, List[Int](), List[Int](), List[Float64]())
        if (flags & LF_HAS_SLOT_X) == 0:
            return False
    except:
        return False
    return member_fold_store_ready(call)


def _fold_device(slot: MutPointer[LinearMemberSlot, MutUntrackedOrigin],
                 call: MutPointer[MemberCall, MutUntrackedOrigin], operation: Int) -> Bool:
    """Whether this operation reads the fold's X on the device: every
    operation of both kinds on a route with the fold word (lane
    vdf-scope-linear4). Ridge's audit: the Gram fit (LF_GRAM), the weighted /
    one-column / alpha 0 / several-target routes (the x_linear solve entry,
    x_linear/ridge_descriptor_device.mojo: `fit_device` ALGO_RIDGE uploads X
    through fold_x_fill), the resident Ridge (glm/estimator.mojo
    `ridge_fit_resident_host`), LF_PREP + LF_RIDGE (the prepared X a device
    slot, glm/impl/ols_prep_device.mojo; `ridge_fit_host` reads it), the
    one- and several-target predictions (core/p3_linear_impl.mojo). The
    LinearRegression reads the fold slot through the same prediction entry
    and in every fit route (lane vdf-scope-linear3: weighted,
    fit_intercept=False, the resident OLS, LF_OLS, the one-entry and the
    uncentered TSQR; lane vdf-scope-linear4: LF_PREP's prepared X stays a
    device slot, core/linear_ols_run.mojo). The host take of X is gone:
    no route is left that reads host X."""
    if call[].x.cols < 1:
        return False
    return _route_slot_x(call)


def _fold_op(slot: MutPointer[LinearMemberSlot, MutUntrackedOrigin],
             call: MutPointer[MemberCall, MutUntrackedOrigin], operation: Int) raises:
    """FIT / PREDICT / SCORE over the rows `call.row_index` of the WHOLE
    host X (MEMBER_CAN_ROW_INDEX / MEMBER_CAN_SCOPE; core/member_fold_x.mojo):
    X resident in the scope's cache (or this call's slot), the fold's rows
    taken on the device and read there by the entry; y and the weights
    are the base's columns taken through the index on the host. The call's
    views are restored before this returns or raises."""
    var estimator = _name(slot[].ridge)
    var x = call[].x
    var y = call[].y
    var weights = call[].weights
    var index = call[].row_index
    var fold = MemberFoldX()
    if not _fold_device(slot, call, operation):
        raise Error("TypeError: a " + estimator + " member reads a row index only on a GPU route whose entries "
                    + "read X by address")
    var host_y = List[Float32]()
    var host_w = List[Float32]()
    var failure = String("")
    try:
        member_fold_x_open(call, fold, estimator)
        call[].x = MemberMatrix(fold.word(), fold.rows, fold.cols)
        if operation != MEMBER_OP_PREDICT and y.rows > 0:
            # the base's targets through the index (the fold's rows of y)
            _dense(y, "y", estimator)
            if y.rows != x.rows:
                raise Error("ValueError: X and y have different numbers of rows")
            host_y = List[Float32](unsafe_uninit_length=max(fold.rows * y.cols, 1))
            member_fold_take_f32(y.data, fold.index, fold.rows, y.cols, Int(host_y.unsafe_ptr()))
            call[].y = MemberMatrix(Int(host_y.unsafe_ptr()), fold.rows, y.cols)
        if weights.rows > 0:
            member_weight_rows(weights, x.rows, estimator)
            host_w = List[Float32](unsafe_uninit_length=fold.rows)
            member_fold_take_f32(weights.data, fold.index, fold.rows, 1, Int(host_w.unsafe_ptr()))
            call[].weights = MemberMatrix(Int(host_w.unsafe_ptr()), fold.rows, 1)
        call[].row_index = MemberMatrix()
        if operation == MEMBER_OP_FIT:
            _fit_whole(slot, call)
        elif operation == MEMBER_OP_PREDICT:
            _predict_whole(slot, call)
        else:
            _score_whole(slot, call)
    except error:
        failure = String(error)
    call[].x = x
    call[].y = y
    call[].weights = weights
    call[].row_index = index
    member_fold_x_finish(fold, estimator, failure^)
    _ = host_y^
    _ = host_w^


# ---------------------------------------------------------------- several members in one request (lane w1426)
#: How a member's call names its rows (`_members_shape`): X in a hand-off slot; the whole host X and a row index; host
#: rows as they are. -1: the request does not fit this member (its lone fit does, or refuses it in its own words)
comptime _MEMBERS_HANDED = 0
comptime _MEMBERS_INDEXED = 1
comptime _MEMBERS_WHOLE = 2


def _members_shape(call: MutPointer[MemberCall, MutUntrackedOrigin], slot_x: Bool, mut center: Bool, mut address: Int) -> Int:
    """Whether `_fit_members` fits this member, and by which of the three forms of `_fit`: a Ridge whose lone fit is
    the centered-Gram route of `linear_ridge_run` (one target, no weights, two columns or more, no named solver, not
    positive, no fit output) over rows that `_fit` would read without a refusal. Anything else is the lone fit's.
    `center`: its fit_intercept; `address`: its state's slot, which the caller keeps to the request's end as `_fit` keeps
    its own. No word of the call or the state is changed. One store lookup, the member's only one."""
    try:
        address = _STORE.lookup(call[].state)
    except:
        return -1
    var slot = MutPointer[LinearMemberSlot, MutUntrackedOrigin](unsafe_from_address=address)
    center = slot[].intercept
    if not slot[].ridge or call[].fit_output != 0 or call[].column_index.rows > 0 or call[].weights.rows > 0:
        return -1
    if call[].x.rows <= 0 or call[].x.cols < 2 or call[].y.cols != 1 or call[].y.rows != call[].x.rows:
        return -1
    if Int(fit_option(call, _FIT_OPTION_SOLVER)) != RIDGE_SOLVER_AUTO or history_asked(call, _FIT_OPTION_POSITIVE):
        return -1
    if member_is_handoff(call[].x):
        if not slot_x or call[].row_index.rows > 0 or call[].x.dtype != MEMBER_F32:
            return -1
        return _MEMBERS_HANDED
    if (call[].flags & MEMBER_X_UNTESTED) != 0 or not call[].x.dense_host(MEMBER_F32) or not call[].y.dense_host(MEMBER_F32):
        return -1
    if call[].row_index.rows > 0:
        return _MEMBERS_INDEXED if slot_x else -1
    return _MEMBERS_WHOLE


@always_inline
def _view_same(a: MemberMatrix, b: MemberMatrix) -> Bool:
    """Two views name the same words in the same layout."""
    return (a.data == b.data and a.rows == b.rows and a.cols == b.cols and a.stride == b.stride and a.offset == b.offset
        and a.dtype == b.dtype and a.home == b.home)


def _members_alike(a: MutPointer[MemberCall, MutUntrackedOrigin], b: MutPointer[MemberCall, MutUntrackedOrigin]) -> Bool:
    """Two members' calls name the same rows of X and y by the same words (one fold's candidates): what is made of those
    rows alone is the same words for both, and so is a refusal of them. Two dozen compares at most."""
    return (_view_same(a[].x, b[].x) and _view_same(a[].row_index, b[].row_index) and _view_same(a[].y, b[].y)
        and a[].scope == b[].scope and (a[].flags & MEMBER_X_UNTESTED) == (b[].flags & MEMBER_X_UNTESTED))


def _members_begin(slot: MutPointer[LinearMemberSlot, MutUntrackedOrigin], cols: Int):
    """What `_fit_whole` sets of a one-target centered-Gram Ridge fit before its solve: the last fit's notices and
    blocks gone, the solver's code, the target count, a new state, the coefficients' and the means' words."""
    slot[].notices = List[Float64]()
    slot[].solver = List[Float64]()
    slot[].iterations = List[Float64]()
    slot[].spectrum = List[Float64]()
    slot[].factor = LinearFactor()
    slot[].code = RIDGE_SOLVER_AUTO
    slot[].targets = 1
    slot[].state = LinearModelState()
    slot[].coef = List[Float32](length=cols, fill=0.0)
    slot[].mean = List[Float32](length=cols, fill=0.0)


def _members_finish(slot: MutPointer[LinearMemberSlot, MutUntrackedOrigin], cols: Int, y_mean: Float64) raises:
    """What `linear_ridge_run` and `_fit_whole` do after the solve wrote the coefficients and the means: the y mean and
    the intercept of a fit that centers (`lm_intercept`, the lone fit's call), zeros of one that does not; the
    SCALARS block; the fitted state."""
    var intercept = 0.0
    var ymean = 0.0
    if slot[].intercept:
        ymean = y_mean
        intercept = lm_intercept(f32_ptr(Int(slot[].mean.unsafe_ptr())), f32_ptr(Int(slot[].coef.unsafe_ptr())), cols, ymean)
    slot[].scalars = List[Float64](length=2, fill=0.0)
    slot[].scalars[0] = intercept
    slot[].scalars[1] = ymean
    _target_state(slot, cols)


def _fit_members(carrier: MutPointer[MemberCall, MutUntrackedOrigin]) raises:
    """MEMBER_FIT_MEMBERS (core/abi/abi_members.mojo): the fits of several Ridge members in one request of the route's
    fit table (LF_GRAM_MEMBERS, glm/impl/gram_members.mojo), each member's words its lone fit's.

    WHICH MEMBERS: `_members_shape`. Every other is left MEMBERS_ALONE, untouched, for its lone fit.
    THE FOLD GROUPS: members whose calls name the same rows (`_members_alike`) and center alike. A group's rows are made
    ready ONCE, by the statements of `_fit` for its form: a hand-off X entered (`_handoff_op`), or the row index's rows
    taken on the device and the targets through the index on the host (`_fold_op`), or host rows as they are. A lone fit
    makes them ready once a member.
    WHAT A MEMBER IS ANSWERED: FITTED, its state as `_fit_whole` leaves it (`_members_begin`, `_members_finish`); ALONE,
    where the table did not trust its factor (the lone fit takes its second chances), where its group's rows were refused
    (its lone fit refuses them in its own words; or, where the device had no room for one group more beside the others,
    fits it) or where the table did not serve the request; FAILED where a fold's slot was not freed, as its lone fit.
    Refuses the whole request on a route whose table has no LF_GRAM_MEMBERS.
    THE ROOM: a lone fit holds one fold's rows on the device at a time. The groups whose rows are taken there go in runs
    that the device holds (core/session_room.mojo), one group at least, each run's slots freed before the next. No member
    reads another group's words, so the run changes no answer.
    Cost: one flags question; one table request and two waits a run, one run where the folds fit; per group one take or
    one entering; per member one store lookup and the words of its state."""
    var request = member_members_of(carrier)
    var count = request[].count
    var route = carrier[].route
    var flags = native_descriptor_call(route.entry.call, LF_FLAGS, List[Int](), List[Int](), List[Float64]())
    if (flags & LF_HAS_GRAM) == 0 or (flags & LF_HAS_GRAM_MEMBERS) == 0:
        raise Error("TypeError: a Ridge member fits several members in one request only on a GPU route with the "
                    + "centered-Gram fit")
    if not device_plan_current("MOJOLEARN_GRAM_DEVICE_COUNT").single():
        return  # (MEMBERS_ALONE: a lone fit splits its leaves over the plan's devices; said before any row is taken)
    var estimator = _name(True)
    var slot_x = _route_slot_x(carrier)
    # 1. the members the request fits, and their fold groups
    var group_of = List[Int](length=count, fill=-1)
    var shapes = List[Int](length=count, fill=-1)
    var centers = List[Bool](length=count, fill=False)
    var states = List[Int](length=count, fill=0)  # per member: its state's slot
    var leads = List[Int]()  # per group: its first member
    for i in range(count):  # driver-loop: over the members (which the request fits, and whose rows they share)
        var call = member_members_call(request, i)
        var center = False
        var shape = _members_shape(call, slot_x, center, states[i])
        if shape < 0:
            continue
        shapes[i] = shape
        centers[i] = center
        var group = -1
        for k in range(len(leads)):  # driver-loop: over the groups so far (a set's folds)
            if centers[leads[k]] == center and _members_alike(member_members_call(request, leads[k]), call):
                group = k
                break
        if group < 0:
            leads.append(i)
            group = len(leads) - 1
        group_of[i] = group
    var groups = len(leads)
    # 2. how many groups a run takes (THE ROOM): all of them where none is taken on the device here. The whole X the rows
    # are taken from lies there too: no more than two folds' rows, of two folds or more
    var item = 0
    for k in range(groups):  # driver-loop: over the fold groups (the bytes their rows take)
        var lead = member_members_call(request, leads[k])
        if shapes[leads[k]] == _MEMBERS_INDEXED:
            item = max(item, 4 * lead[].row_index.rows * lead[].x.cols)
    var per = groups
    if item > 0:
        per = max(session_room(groups + 2, item) - 2, 1)
    var from_group = 0
    while from_group < groups:  # driver-loop: over the runs of fold groups that the device's room holds
        var to_group = min(groups, from_group + per)
        _members_run(request, route, estimator, from_group, to_group, leads, group_of, shapes, centers, states)
        from_group = to_group


def _members_run(request: MembersAt, route: DeviceRoute, estimator: String, from_group: Int, to_group: Int, leads: List[Int],
                 group_of: List[Int], shapes: List[Int], centers: List[Bool], states: List[Int]) raises:
    """One run of `_fit_members`: the fold groups from_group .. to_group - 1, their rows made ready, ONE request of the
    table, their members' answers, their rows given back. `leads`: per group its first member; per member `group_of` (-1:
    none), `shapes` (_MEMBERS_*), `centers` and `states` (its state's slot)."""
    var count = request[].count
    var groups = to_group - from_group
    # each group's rows made ready, once (the statements of `_fit` before `_fit_whole`)
    var ready = List[Bool](length=groups, fill=False)
    var xs = List[Int](length=groups, fill=0)
    var ys = List[Int](length=groups, fill=0)
    var row_counts = List[Int](length=groups, fill=0)
    var col_counts = List[Int](length=groups, fill=0)
    var folds = List[MemberFoldX]()
    var targets = List[List[Float32]]()
    var saved = List[MemberHandoffSaved]()
    var takes = 0
    for k in range(groups):  # driver-loop: over the run's fold groups (their rows, once each)
        var first = leads[from_group + k]
        var lead = member_members_call(request, first)
        var fold = MemberFoldX()
        var words = List[Float32]()
        var keep = MemberHandoffSaved(lead[].x, lead[].flags)
        try:
            if shapes[first] == _MEMBERS_HANDED:
                keep = member_handoff_enter(lead, estimator)
                _dense(lead[].y, "y", estimator)
                xs[k] = lead[].x.data
                ys[k] = lead[].y.data
                row_counts[k] = lead[].x.rows
                col_counts[k] = lead[].x.cols
            elif shapes[first] == _MEMBERS_INDEXED:
                member_fold_x_open(lead, fold, estimator)
                takes += 1
                words = List[Float32](unsafe_uninit_length=max(fold.rows, 1))
                member_fold_take_f32(lead[].y.data, fold.index, fold.rows, 1, Int(words.unsafe_ptr()))
                xs[k] = fold.word()
                ys[k] = Int(words.unsafe_ptr())
                row_counts[k] = fold.rows
                col_counts[k] = fold.cols
            else:
                xs[k] = lead[].x.data
                ys[k] = lead[].y.data
                row_counts[k] = lead[].x.rows
                col_counts[k] = lead[].x.cols
            linear_index_bounds(estimator, row_counts[k], col_counts[k] + Int(centers[first]), 1)
            ready[k] = True
        except:
            pass  # (MEMBERS_ALONE: the group's members' lone fits say what is refused, or fit with the device to themselves)
        folds.append(fold^)
        targets.append(words^)
        saved.append(keep)
    # the request: a group's members behind it, each with its state's words made as `_fit_whole` makes them
    var gram = GramMembers()
    var order = List[Int]()  # the request's members, by their numbers in the caller's
    var ymeans = List[Float64](length=max(count, 1), fill=0.0)
    var ymeans_at = Int(ymeans.unsafe_ptr())
    for k in range(groups):  # driver-loop: over the run's fold groups (the request's rows)
        if not ready[k]:
            continue
        var first = leads[from_group + k]
        gram.fold(xs[k], ys[k], row_counts[k], col_counts[k], centers[first])
        for i in range(first, count):  # driver-loop: over the members (this group's, in the caller's order)
            if group_of[i] != from_group + k:
                continue
            var slot = MutPointer[LinearMemberSlot, MutUntrackedOrigin](unsafe_from_address=states[i])
            _members_begin(slot, col_counts[k])
            gram.member(slot[].alpha, Int(slot[].coef.unsafe_ptr()), Int(slot[].mean.unsafe_ptr()), ymeans_at + 8 * i)
            order.append(i)
    # ONE request of the table: every group and member of the run
    var served = 1
    if len(order) > 0:
        try:
            var addresses: List[Int] = [Int(MutPointer(to=gram))]
            served = native_descriptor_call(route.entry.call, LF_GRAM_MEMBERS, addresses, List[Int](), List[Float64]())
        except:
            served = 1  # (each member's lone fit says what the table refused)
    # the members' states
    for r in range(len(order)):  # driver-loop: over the request's members (their fitted states)
        var i = order[r]
        if served != 0 or gram.status[r] != GRAM_MEMBER_FITTED:
            continue  # MEMBERS_ALONE: its lone fit
        try:
            var slot = MutPointer[LinearMemberSlot, MutUntrackedOrigin](unsafe_from_address=states[i])
            _members_finish(slot, col_counts[group_of[i] - from_group], ymeans[i])
            member_members_answer(request, i, MEMBERS_FITTED)
        except error:
            member_members_refuse(request, i, String(error))
    # the groups' rows given back (after the request's waits: its queue read them)
    for k in range(groups):  # driver-loop: over the run's fold groups (their slots freed, their calls put back)
        saved[k].restore(member_members_call(request, leads[from_group + k]))
        try:
            member_fold_x_close(folds[k])
        except error:
            if not ready[k]:
                continue
            for i in range(count):  # driver-loop: over the members (that group's, with its lone fit's words)
                if group_of[i] == from_group + k:
                    member_members_refuse(request, i, "RuntimeError: a " + estimator + " member's fold slot was not freed: "
                                          + String(error))
    request[].waits += gram.waits + takes
    request[].queued = max(request[].queued, gram.queued)
    # read through their addresses by the request above
    _ = len(ymeans)
    _ = len(targets)
    _ = len(gram.status)


# ---------------------------------------------------------------- several members, the Cholesky entry's (lane w1431)
#: Which of `_fit_whole`'s two ways to the weighted entry a member's lone fit takes (`_chol_shape`): its one-target
#: route (`linear_ridge_run`: sample weights or one column), or `_fit_targets` (a 2-D y, solver='cholesky',
#: positive=True)
comptime _CHOL_ONE = 0
comptime _CHOL_TARGETS = 1


def _chol_shape(call: MutPointer[MemberCall, MutUntrackedOrigin], slot_x: Bool, mut center: Bool, mut kind: Int) -> Int:
    """Whether `_fit_members_chol` fits this member, and by which of the three forms of `_fit` (_MEMBERS_*): a Ridge
    whose lone fit is x_linear's entry (`route.third`): sample weights or one column (`kind` _CHOL_ONE), or a 2-D y,
    solver='cholesky' or positive=True (_CHOL_TARGETS), with no fit output, over rows that `_fit` would read without a
    refusal. -1: anything else, which is the centered-Gram request's (`_members_shape`) or the lone fit's (a named
    solver of glm/ridge_named_run.mojo, a LinearRegression, a view the lone fit refuses in its own words).
    `center`: its fit_intercept. No word of the call or the state is changed. One store lookup."""
    var address = 0
    try:
        address = _STORE.lookup(call[].state)
    except:
        return -1
    var slot = MutPointer[LinearMemberSlot, MutUntrackedOrigin](unsafe_from_address=address)
    center = slot[].intercept
    if not slot[].ridge or call[].fit_output != 0 or call[].column_index.rows > 0 or not (slot[].alpha >= 0.0):
        return -1
    if call[].x.rows <= 0 or call[].x.cols < 1 or call[].y.cols < 1 or call[].y.rows != call[].x.rows:
        return -1
    var named = Int(fit_option(call, _FIT_OPTION_SOLVER))
    if history_asked(call, _FIT_OPTION_POSITIVE):
        named = RIDGE_SOLVER_LBFGS
    if ridge_solver_named(named):
        return -1
    var weighted = call[].weights.rows > 0
    if call[].y.cols > 1 or named != RIDGE_SOLVER_AUTO:
        kind = _CHOL_TARGETS
    elif weighted or call[].x.cols == 1:
        kind = _CHOL_ONE
    else:
        return -1  # (one target, no weights, two columns or more: the centered-Gram route)
    if weighted and (call[].weights.rows != call[].x.rows or call[].weights.cols != 1):
        return -1
    if member_is_handoff(call[].x):
        if not slot_x or call[].row_index.rows > 0 or call[].x.dtype != MEMBER_F32 or call[].y.dtype != MEMBER_F32:
            return -1
        if not member_is_handoff(call[].y) and not call[].y.dense_host(MEMBER_F32):
            return -1
        if weighted and not member_is_handoff(call[].weights) and not call[].weights.dense_host(MEMBER_F32):
            return -1
        return _MEMBERS_HANDED
    if (call[].flags & MEMBER_X_UNTESTED) != 0 or not call[].x.dense_host(MEMBER_F32) or not call[].y.dense_host(MEMBER_F32):
        return -1
    if weighted and not call[].weights.dense_host(MEMBER_F32):
        return -1
    if call[].row_index.rows > 0:
        return _MEMBERS_INDEXED if slot_x else -1
    return _MEMBERS_WHOLE


def _members_alike_w(a: MutPointer[MemberCall, MutUntrackedOrigin], b: MutPointer[MemberCall, MutUntrackedOrigin]) -> Bool:
    """`_members_alike`, and the same target columns and sample weights by the same words: what is made of those rows,
    targets and weights alone is the same words for both. A few compares more."""
    return (_members_alike(a, b) and a[].y.cols == b[].y.cols
        and a[].weights.data == b[].weights.data and a[].weights.rows == b[].weights.rows
        and a[].weights.cols == b[].weights.cols and a[].weights.home == b[].weights.home
        and a[].weights.dtype == b[].weights.dtype)


def _chol_begin(slot: MutPointer[LinearMemberSlot, MutUntrackedOrigin], kind: Int, code: Int, cols: Int, targets: Int):
    """What `_fit_whole` (and, _CHOL_TARGETS, `_fit_targets`) sets of a Ridge fit by the weighted entry before its
    solve: the last fit's notices and blocks gone, the solver's code, a new state, the coefficients' and the means'
    words (the means stay zeros on this route, as the lone fit leaves them)."""
    slot[].notices = List[Float64]()
    slot[].solver = List[Float64]()
    slot[].iterations = List[Float64]()
    slot[].spectrum = List[Float64]()
    slot[].factor = LinearFactor()
    slot[].code = code
    slot[].state = LinearModelState()
    slot[].mean = List[Float32](length=cols, fill=0.0)
    if kind == _CHOL_ONE:
        slot[].targets = 1
        slot[].coef = List[Float32](length=cols, fill=0.0)
    else:
        slot[].coef = List[Float32](length=targets * cols, fill=0.0)
        slot[].intercepts = List[Float64](length=targets, fill=0.0)


def _chol_finish(slot: MutPointer[LinearMemberSlot, MutUntrackedOrigin],
                 call: MutPointer[MemberCall, MutUntrackedOrigin], kind: Int, cols: Int, targets: Int,
                 values: List[Float32], cap: Int, given_iter: Float64, tol: Float64) raises:
    """What the lone fit does once the weighted entry wrote a fit's result words `values` (coefficients targets x cols |
    intercepts | alpha | score | a word | status 0): `linear_ridge_run` and `_fit_whole` of a _CHOL_ONE member (the
    coefficients, the intercept, the SCALARS block, the fitted state), `linear_ridge_targets_run` and `_fit_targets` of
    a _CHOL_TARGETS one (and the notice of a positive=True fit that max_iter cut)."""
    if kind == _CHOL_ONE:
        unsafe_memcpy(dest=f32_ptr(Int(slot[].coef.unsafe_ptr())), src=values.unsafe_ptr(), count=cols)
        slot[].scalars = List[Float64](length=2, fill=0.0)
        if slot[].intercept:
            slot[].scalars[0] = Float64(values[cols])
        _target_state(slot, cols)
        return
    unsafe_memcpy(dest=f32_ptr(Int(slot[].coef.unsafe_ptr())), src=values.unsafe_ptr(), count=targets * cols)
    for t in range(targets):  # small-loop(the targets' intercept words)
        slot[].intercepts[t] = Float64(values[targets * cols + t]) if slot[].intercept else 0.0
    if cap > 0 and values[targets * cols + targets + 1] != Float32(0):
        member_notice_add(slot[].notices, MEMBER_NOTICE_RIDGE_POSITIVE_CUT, given_iter, tol)
    _fitted_targets(slot, call, targets, cols)  # (no fit output: `_chol_shape`)


@no_inline
def _ridge_members_request(entry: NativeDescriptorCall, mut ridge: RidgeMembers) raises -> Int:
    """RIDGE_FIT_MEMBERS of the weighted entry. Out of line, so that `ridge` is real memory across the entry's call
    (glm/linear_ols_run.mojo `_gram_solve`): the entry writes its status words, `waits` and `queued` through the
    address."""
    var addresses: List[Int] = [Int(MutPointer(to=ridge))]
    return native_descriptor_call(entry, RIDGE_FIT_MEMBERS, addresses, List[Int](), List[Float64]())


def _fit_members_chol(carrier: MutPointer[MemberCall, MutUntrackedOrigin]) raises:
    """MEMBER_FIT_MEMBERS for the Ridge members whose lone fit is x_linear's weighted entry (`_chol_shape`: sample
    weights, one column, a 2-D y, solver='cholesky', positive=True): ONE request of that entry (RIDGE_FIT_MEMBERS,
    x_linear/ridge_members.mojo), each member's words its lone fit's.

    THE FOLD GROUPS: members whose calls name the same rows, targets and weights (`_members_alike_w`) and center alike.
    A group's rows are made ready ONCE, by the statements of `_fit` for its form (`_fit_members`), and the block the
    entry reads as y is laid out once: the targets as they are; with sample weights the targets then the weights, joined
    on the host (`linear_ridge_run`'s copy) or, where either lies in a slot, on the device (`_fit_whole`'s
    `member_handoff_block`); of an indexed fold both taken through the index into one list (`_fold_op`'s two takes, the
    same words).
    WHAT A MEMBER IS ANSWERED: FITTED, its state as `_fit_whole` leaves it (`_chol_begin`, `_chol_finish`); ALONE, where
    the entry did not serve the request or said so of the member (a factor not trusted, rows not finite: its lone fit
    takes the second chance or raises) or where making its group's rows ready refused (want of room, or what its lone
    fit says in its own words); FAILED where a fold's slot was not freed. Never refuses the whole request: a route whose
    entry has no such operation leaves every member ALONE.
    THE ROOM: as `_fit_members`, the groups whose rows are taken on the device go in runs that the device holds
    (`_chol_run`), each run's slots freed before the next.
    Cost: one request and one wait a run (and one a round of positive=True members' steps); per group
    one take or one entering; per member two store lookups, its result's words and the words of its state."""
    var request = member_members_of(carrier)
    var count = request[].count
    var route = carrier[].route
    var estimator = _name(True)
    var slot_x = _route_slot_x(carrier)
    # 1. the members the request fits, and their fold groups
    var group_of = List[Int](length=count, fill=-1)
    var shapes = List[Int](length=count, fill=-1)
    var kinds = List[Int](length=count, fill=_CHOL_ONE)
    var centers = List[Bool](length=count, fill=False)
    var leads = List[Int]()  # per group: its first member
    for i in range(count):  # driver-loop: over the members (which the request fits, and whose rows they share)
        var call = member_members_call(request, i)
        var center = False
        var kind = _CHOL_ONE
        var shape = _chol_shape(call, slot_x, center, kind)
        if shape < 0:
            continue
        shapes[i] = shape
        kinds[i] = kind
        centers[i] = center
        var group = -1
        for k in range(len(leads)):  # driver-loop: over the groups so far (a set's folds)
            if centers[leads[k]] == center and _members_alike_w(member_members_call(request, leads[k]), call):
                group = k
                break
        if group < 0:
            leads.append(i)
            group = len(leads) - 1
        group_of[i] = group
    var groups = len(leads)
    if groups == 0:
        return
    # 2. how many groups a run takes (THE ROOM, as `_fit_members`): all of them where none is taken on the device here
    var item = 0
    for k in range(groups):  # driver-loop: over the fold groups (the bytes their rows take)
        var lead = member_members_call(request, leads[k])
        if shapes[leads[k]] == _MEMBERS_INDEXED:
            item = max(item, 4 * lead[].row_index.rows * lead[].x.cols)
    var per = groups
    if item > 0:
        per = max(session_room(groups + 2, item) - 2, 1)
    var from_group = 0
    while from_group < groups:  # driver-loop: over the runs of fold groups that the device's room holds
        var to_group = min(groups, from_group + per)
        _chol_run(request, route, estimator, from_group, to_group, leads, group_of, shapes, kinds, centers)
        from_group = to_group


def _chol_run(request: MembersAt, route: DeviceRoute, estimator: String, from_group: Int, to_group: Int, leads: List[Int],
              group_of: List[Int], shapes: List[Int], kinds: List[Int], centers: List[Bool]) raises:
    """One run of `_fit_members_chol`: the fold groups from_group .. to_group - 1, their rows made ready and their blocks
    laid out, ONE request of the entry, their members' answers, their rows given back. `leads`: per group its first
    member; per member `group_of` (-1: none), `shapes` (_MEMBERS_*), `kinds` (_CHOL_*) and `centers`. A group whose rows
    are refused is left ALONE (the refusal may be want of room; a real one is said by the lone fit in its own words)."""
    var count = request[].count
    var groups = to_group - from_group
    # each group's rows made ready, once (the statements of `_fit` before `_fit_whole`), and its block laid out
    var refusals = List[String](length=groups, fill=String(""))
    var ready = List[Bool](length=groups, fill=False)
    var xs = List[Int](length=groups, fill=0)
    var ys = List[Int](length=groups, fill=0)
    var row_counts = List[Int](length=groups, fill=0)
    var col_counts = List[Int](length=groups, fill=0)
    var target_counts = List[Int](length=groups, fill=1)
    var weighted = List[Bool](length=groups, fill=False)
    var folds = List[MemberFoldX]()
    var joined = List[List[Float32]]()  # per group: its host block (empty: none)
    var laid = List[MemberLeft]()  # per group: its block on the device (no slot: none), freed with this list
    var saved = List[MemberHandoffSaved]()
    var takes = 0
    for k in range(groups):  # driver-loop: over the run's fold groups (their rows and block, once each)
        var first = leads[from_group + k]
        var lead = member_members_call(request, first)
        var fold = MemberFoldX()
        var words = List[Float32]()
        var there = MemberLeft(MemberHandoff())
        var keep = MemberHandoffSaved(lead[].x, lead[].flags)
        try:
            var targets = lead[].y.cols
            var has_w = lead[].weights.rows > 0
            var rows = lead[].x.rows
            var y_at = lead[].y.data
            var w_at = lead[].weights.data if has_w else 0
            target_counts[k] = targets
            weighted[k] = has_w
            col_counts[k] = lead[].x.cols
            xs[k] = lead[].x.data
            if shapes[first] == _MEMBERS_HANDED:
                keep = member_handoff_enter(lead, estimator)
                _dense(lead[].y, "y", estimator)
                if has_w:
                    member_weight_rows(lead[].weights, rows, estimator)
                    w_at = lead[].weights.data
                xs[k] = lead[].x.data
                y_at = lead[].y.data
            elif shapes[first] == _MEMBERS_INDEXED:
                member_fold_x_open(lead, fold, estimator)
                takes += 1
                rows = fold.rows
                # the fold's targets, then its weights, through the index (the base's columns): one list, the block
                words = List[Float32](unsafe_uninit_length=max(rows * (targets + (1 if has_w else 0)), 1))
                member_fold_take_f32(y_at, fold.index, rows, targets, Int(words.unsafe_ptr()))
                if has_w:
                    member_fold_take_f32(w_at, fold.index, rows, 1, Int(words.unsafe_ptr()) + 4 * rows * targets)
                xs[k] = fold.word()
                y_at = Int(words.unsafe_ptr())
                w_at = 0  # (joined already)
            row_counts[k] = rows
            linear_index_bounds(estimator, rows, col_counts[k] + Int(centers[first]), targets)
            if w_at == 0:
                ys[k] = y_at
            elif y_at < 0 or w_at < 0:
                var parts = MemberBlockParts()
                parts.words_at(y_at, rows * targets)
                parts.words_at(w_at, rows)
                there = MemberLeft(member_handoff_block(route, parts))
                ys[k] = member_x_word(there.slot.view())
            else:
                words = List[Float32](unsafe_uninit_length=rows * (targets + 1))
                unsafe_memcpy(dest=words.unsafe_ptr(), src=f32_ptr(y_at), count=rows * targets)
                unsafe_memcpy(dest=words.unsafe_ptr().unsafe_offset(rows * targets), src=f32_ptr(w_at), count=rows)
                ys[k] = Int(words.unsafe_ptr())
            ready[k] = True
        except:
            pass  # (MEMBERS_ALONE: the group's members' lone fits say what is refused, or fit with the device to themselves)
        folds.append(fold^)
        joined.append(words^)
        laid.append(there^)
        saved.append(keep)
    # the request: a group's members behind it, each with its state's words made as `_fit_whole` makes them
    var ridge = RidgeMembers()
    var order = List[Int](capacity=count)  # the request's members, by their numbers in the caller's
    var results = List[List[Float32]](capacity=count)
    var caps = List[Int](capacity=count)
    var tols = List[Float64](capacity=count)
    var iters = List[Float64](capacity=count)
    for k in range(groups):  # driver-loop: over the run's fold groups (the request's rows)
        if not ready[k]:
            continue
        var first = leads[from_group + k]
        ridge.fold(xs[k], ys[k], row_counts[k], col_counts[k], target_counts[k], centers[first], weighted[k])
        for i in range(first, count):  # driver-loop: over the members (this group's, in the caller's order)
            if group_of[i] != from_group + k:
                continue
            var call = member_members_call(request, i)
            var slot = MutPointer[LinearMemberSlot, MutUntrackedOrigin](unsafe_from_address=_STORE.lookup(call[].state))
            # the solver's code and positive=True's words, as `_fit_whole` and `_fit_targets` read them
            var code = RIDGE_SOLVER_CHOLESKY
            var cap = 0
            var given_iter = -1.0
            var tol = 0.0
            if kinds[i] == _CHOL_TARGETS:
                var named = Int(fit_option(call, _FIT_OPTION_SOLVER))
                if history_asked(call, _FIT_OPTION_POSITIVE):
                    named = RIDGE_SOLVER_LBFGS
                if named != RIDGE_SOLVER_AUTO:
                    code = named
                if code == RIDGE_SOLVER_LBFGS:
                    given_iter = fit_option(call, _FIT_OPTION_MAX_ITER)
                    tol = fit_option(call, _FIT_OPTION_TOL)
                    cap = ridge_positive_cap(given_iter)
            _chol_begin(slot, kinds[i], code, col_counts[k], target_counts[k])
            results.append(List[Float32](length=ridge_fit_result_words(target_counts[k], col_counts[k]), fill=0.0))
            ridge.member(slot[].alpha, Int(results[len(results) - 1].unsafe_ptr()), cap, tol)
            order.append(i)
            caps.append(cap)
            tols.append(tol)
            iters.append(given_iter)
    # ONE request of the entry: every group and member of the run in its queue
    var served = 1
    if len(order) > 0:
        try:
            served = _ridge_members_request(route.third.call, ridge)
        except:
            served = 1  # (each member's lone fit says what the entry refused)
    # the members' states
    for r in range(len(order)):  # driver-loop: over the request's members (their fitted states)
        var i = order[r]
        if served != 0 or ridge.status[r] != RIDGE_MEMBER_FITTED:
            continue  # MEMBERS_ALONE: its lone fit
        try:
            var call = member_members_call(request, i)
            var slot = MutPointer[LinearMemberSlot, MutUntrackedOrigin](unsafe_from_address=_STORE.lookup(call[].state))
            var k = group_of[i] - from_group
            _chol_finish(slot, call, kinds[i], col_counts[k], target_counts[k], results[r], caps[r], iters[r], tols[r])
            member_members_answer(request, i, MEMBERS_FITTED)
        except error:
            member_members_refuse(request, i, String(error))
    # the groups' rows given back (after the request's waits: its queue read them)
    for k in range(groups):  # driver-loop: over the run's fold groups (their slots freed, their calls put back)
        saved[k].restore(member_members_call(request, leads[from_group + k]))
        try:
            member_fold_x_close(folds[k])
        except error:
            if ready[k]:
                refusals[k] = "RuntimeError: a " + estimator + " member's fold slot was not freed: " + String(error)
    for i in range(count):  # driver-loop: over the members (a group's whose slot was not freed, as its lone fit)
        var k = group_of[i] - from_group
        if group_of[i] >= 0 and k >= 0 and k < groups and refusals[k].byte_length() > 0:
            member_members_refuse(request, i, refusals[k].copy())
    request[].waits += ridge.waits + takes
    request[].queued = max(request[].queued, ridge.queued)
    # read through their addresses by the request above
    _ = len(results)
    _ = len(joined)
    _ = len(laid)  # (and the blocks laid out on the device, freed here)
    _ = len(ridge.status)


# ---------------------------------------------------------------- several members, a named solver's (lane w1431)
def _named_shape(call: MutPointer[MemberCall, MutUntrackedOrigin], slot_x: Bool, mut solver: Int) -> Int:
    """Whether `_fit_members_named` fits this member, and by which of the three forms of `_fit` (_MEMBERS_*): a Ridge
    whose lone fit is a named solver's ('svd', 'lsqr', 'sparse_cg', 'sag', 'saga': glm/ridge_named_run.mojo), not
    positive, with no fit output. -1: anything else. `solver`: its code. No word of the call or the state is changed.
    One store lookup."""
    var address = 0
    try:
        address = _STORE.lookup(call[].state)
    except:
        return -1
    var slot = MutPointer[LinearMemberSlot, MutUntrackedOrigin](unsafe_from_address=address)
    if not slot[].ridge or call[].fit_output != 0 or call[].column_index.rows > 0:
        return -1
    if history_asked(call, _FIT_OPTION_POSITIVE):
        return -1
    solver = Int(fit_option(call, _FIT_OPTION_SOLVER))
    if not ridge_solver_named(solver):
        return -1
    if member_is_handoff(call[].x):
        return _MEMBERS_HANDED if slot_x and call[].row_index.rows == 0 else -1
    if call[].row_index.rows > 0:
        return _MEMBERS_INDEXED if slot_x else -1
    return _MEMBERS_WHOLE


def _fit_members_named(carrier: MutPointer[MemberCall, MutUntrackedOrigin]) raises:
    """MEMBER_FIT_MEMBERS for the Ridge members whose lone fit is a named solver's (`_named_shape`): a fold group's
    members over ONE preparation of its rows (glm/ridge_named_run.mojo `ridge_named_members_run`: of 'svd' one
    factorization too, of 'sparse_cg' one matrix of the smaller side), each member's words its lone fit's.

    THE FOLD GROUPS: members whose calls name the same rows, targets and weights (`_members_alike_w`), with the same
    solver and fit_intercept. A group's rows are made ready ONCE on its first member's call by the statements of `_fit`
    for its form (`_handoff_op`, `_fold_op`), and every member is then made ready by `_fit_whole` ITSELF over those
    views (`gather`: every statement of a lone fit up to its solver's run, which is kept and not run): its request is
    the lone fit's own. The first ready member's request gives the group's rows; X's deferred finite test is that
    member's, once a group.
    WHAT A MEMBER IS ANSWERED: FITTED, its state as `_fit_named` leaves it (`_named_done`); ALONE, where making it or
    its group's rows ready refused, where the group's shared part refused, or where its own solve did (its lone fit
    raises its own words); FAILED where a fold's slot was not freed.
    THE WAITS: 'sag' and 'saga' run side by side, a thread block a member and target (lane w1443); the solves of 'lsqr'
    and 'sparse_cg' run one member after another (each is one request of another entry). What a set saves besides is the
    preparation, the factorization and the Gram product, once a fold.
    THE ROOM: a group after another, each group's rows given back before the next group's are taken, and each member's
    own matrices before the next member's are made.
    Never refuses the whole request."""
    var request = member_members_of(carrier)
    var count = request[].count
    var estimator = _name(True)
    var slot_x = _route_slot_x(carrier)
    var group_of = List[Int](length=count, fill=-1)
    var shapes = List[Int](length=count, fill=-1)
    var solvers = List[Int](length=count, fill=0)
    var centers = List[Bool](length=count, fill=False)
    var leads = List[Int]()  # per group: its first member
    for i in range(count):  # driver-loop: over the members (which the request fits, and whose rows they share)
        var call = member_members_call(request, i)
        var solver = 0
        var shape = _named_shape(call, slot_x, solver)
        if shape < 0:
            continue
        shapes[i] = shape
        solvers[i] = solver
        centers[i] = MutPointer[LinearMemberSlot, MutUntrackedOrigin](
            unsafe_from_address=_STORE.lookup(call[].state))[].intercept
        var group = -1
        for k in range(len(leads)):  # driver-loop: over the groups so far (a set's folds)
            if (solvers[leads[k]] == solver and centers[leads[k]] == centers[i]
                    and _members_alike_w(member_members_call(request, leads[k]), call)):
                group = k
                break
        if group < 0:
            leads.append(i)
            group = len(leads) - 1
        group_of[i] = group
    var groups = len(leads)
    if groups == 0:
        return
    # THE ROOM: a group's rows are taken, read by its own shared run and given back before the next group's are taken:
    # one fold's rows on the device at a time, as a lone fit holds
    for g in range(groups):  # driver-loop: over the fold groups (each its own shared run)
        _named_group(request, carrier[].route, estimator, leads[g], g, group_of, shapes[leads[g]], solvers[leads[g]])


def _named_group(request: MembersAt, route: DeviceRoute, estimator: String, first: Int, group: Int,
                 group_of: List[Int], shape: Int, solver: Int) raises:
    """One fold group of `_fit_members_named`: its rows made ready on its first member's call, its members made ready
    by `_fit_whole`, ONE shared run of the solver, their answers, its rows given back. `first`: its first member;
    `shape`: its form (_MEMBERS_*)."""
    var count = request[].count
    var lead = member_members_call(request, first)
    var fold = MemberFoldX()
    var host_y = List[Float32]()
    var host_w = List[Float32]()
    var x0 = lead[].x
    var y0 = lead[].y
    var w0 = lead[].weights
    var index0 = lead[].row_index
    var keep = MemberHandoffSaved(x0, lead[].flags)
    var entered = False
    var ready = False
    var takes = 0
    try:
        if shape == _MEMBERS_HANDED:
            keep = member_handoff_enter(lead, estimator)
            entered = True
        elif shape == _MEMBERS_INDEXED:
            # `_fold_op`'s statements: the fold's rows on the device, the targets and the weights through the index
            member_fold_x_open(lead, fold, estimator)
            takes += 1
            lead[].x = MemberMatrix(fold.word(), fold.rows, fold.cols)
            if y0.rows > 0:
                _dense(y0, "y", estimator)
                if y0.rows != x0.rows:
                    raise Error("ValueError: X and y have different numbers of rows")
                host_y = List[Float32](unsafe_uninit_length=max(fold.rows * y0.cols, 1))
                member_fold_take_f32(y0.data, fold.index, fold.rows, y0.cols, Int(host_y.unsafe_ptr()))
                lead[].y = MemberMatrix(Int(host_y.unsafe_ptr()), fold.rows, y0.cols)
            if w0.rows > 0:
                member_weight_rows(w0, x0.rows, estimator)
                host_w = List[Float32](unsafe_uninit_length=fold.rows)
                member_fold_take_f32(w0.data, fold.index, fold.rows, 1, Int(host_w.unsafe_ptr()))
                lead[].weights = MemberMatrix(Int(host_w.unsafe_ptr()), fold.rows, 1)
            lead[].row_index = MemberMatrix()
        ready = True
    except:
        pass  # (MEMBERS_ALONE: the group's members' lone fits say what is refused, or fit with the device to themselves)
    # the group's views, as its first member's call holds them now; each member is made ready over them
    var gx = lead[].x
    var gy = lead[].y
    var gw = lead[].weights
    var gflags = lead[].flags
    var kept = List[_NamedKept](capacity=count)
    var order = List[Int](capacity=count)  # the run's members, by their numbers in the caller's
    var order_at = List[Int](capacity=count)  # and by their places in `kept`
    if ready:
        for i in range(first, count):  # driver-loop: over the members (this group's, in the caller's order)
            if group_of[i] != group:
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
            # (X's deferred finite test is made by the group's first ready member, once: the same rows)
            call[].flags = gflags if len(order) == 0 else gflags & ~MEMBER_X_UNTESTED
            kept.append(_NamedKept())
            var j = len(kept) - 1
            try:
                var slot = MutPointer[LinearMemberSlot, MutUntrackedOrigin](unsafe_from_address=_STORE.lookup(call[].state))
                _fit_whole(slot, call, Int(Pointer(to=kept[j])))
            except:
                kept[j].ready = False  # (MEMBERS_ALONE: its lone fit raises its own words)
            if i != first:
                call[].x = cx
                call[].y = cy
                call[].weights = cw
                call[].row_index = cindex
            call[].flags = cflags if i != first else gflags
            if kept[j].ready:
                order.append(i)
                order_at.append(j)
    # ONE shared run: the preparation (and the factorization) once, each member's solve over it
    var members = len(order)
    var alphas = List[Float64](capacity=members)
    var coefs = List[Int](capacity=members)
    var intercepts = List[Int](capacity=members)
    var mosts = List[Int](capacity=members)
    var tols = List[Float64](capacity=members)
    var seeds = List[Int](capacity=members)
    var iterations = List[List[Float64]](capacity=members)
    var fitted = List[Bool](length=members, fill=False)
    for r in range(members):  # driver-loop: over the run's members (their requests' words)
        var j = order_at[r]
        var slot = MutPointer[LinearMemberSlot, MutUntrackedOrigin](
            unsafe_from_address=_STORE.lookup(member_members_call(request, order[r])[].state))
        alphas.append(kept[j].request.alpha)
        coefs.append(kept[j].request.coef)
        intercepts.append(Int(slot[].intercepts.unsafe_ptr()))
        mosts.append(kept[j].most)
        tols.append(kept[j].tol)
        seeds.append(kept[j].seed)
        iterations.append(List[Float64]())
    if members > 0:
        try:
            var source = order_at[0]
            ridge_named_members_run(solver, route, kept[source].request, kept[source].targets, alphas, coefs,
                                    intercepts, mosts, tols, seeds, iterations, fitted)
        except:
            for r in range(members):  # small-loop(the run's members: none is fitted; each lone fit says why)
                fitted[r] = False
    # the members' states
    for r in range(members):  # driver-loop: over the run's members (their fitted states)
        if not fitted[r]:
            continue  # MEMBERS_ALONE: its lone fit
        var i = order[r]
        var j = order_at[r]
        try:
            var call = member_members_call(request, i)
            var slot = MutPointer[LinearMemberSlot, MutUntrackedOrigin](unsafe_from_address=_STORE.lookup(call[].state))
            slot[].iterations = iterations[r].copy()
            var none = List[Float32]()
            _named_done(slot, call, solver, kept[j].most, kept[j].request.rows, kept[j].request.cols, kept[j].targets,
                        none)
            member_members_answer(request, i, MEMBERS_FITTED)
        except error:
            member_members_refuse(request, i, String(error))
    # the group's rows given back (after the run: its operations read them)
    if entered:
        keep.restore(lead)
    else:
        lead[].x = x0
        lead[].y = y0
        lead[].weights = w0
        lead[].row_index = index0
    try:
        member_fold_x_close(fold)
    except error:
        if ready:
            for i in range(count):  # driver-loop: over the members (this group's, with its lone fit's words)
                if group_of[i] == group:
                    member_members_refuse(request, i, "RuntimeError: a " + estimator + " member's fold slot was not freed: "
                                          + String(error))
    request[].waits += takes
    # read through their addresses by the run above
    _ = len(kept)
    _ = len(host_y)
    _ = len(host_w)
    _ = len(iterations)


def _fit_members_both(carrier: MutPointer[MemberCall, MutUntrackedOrigin]) raises:
    """MEMBER_FIT_MEMBERS (core/abi/abi_members.mojo): the centered-Gram request for the members whose lone fit is that
    route (`_fit_members`), then the weighted entry's for those whose lone fit is its Cholesky (`_fit_members_chol`),
    then the named solvers' shared runs (`_fit_members_named`).
    No member is named by two (`_members_shape`, `_chol_shape`, `_named_shape`); one that none names stays
    MEMBERS_ALONE. Refuses the whole operation only where neither request could be asked."""
    var gram = True
    try:
        _fit_members(carrier)
    except:
        gram = False  # (a route whose fit table has no such request: its members' lone fits)
    var chol = True
    try:
        _fit_members_chol(carrier)
    except:
        chol = False
    try:
        _fit_members_named(carrier)
    except:
        pass  # (its members' lone fits)
    if not gram and not chol:
        raise Error("TypeError: a Ridge member fits several members in one request only on a GPU route with the "
                    + "centered-Gram fit or the weighted solve")


# ---------------------------------------------------------------- several members' own scores (lane w1443)
def _scores_shape(call: MutPointer[MemberCall, MutUntrackedOrigin], slot_x: Bool) -> Int:
    """Whether `_score_members` scores this member, and by which of the three forms of `_score` (_MEMBERS_*): a fitted
    Ridge of one target over rows of its own width whose lone score would refuse nothing of its call. -1: anything else
    (its lone score's). One store lookup; no word of the call or the state is changed."""
    try:
        var slot = MutPointer[LinearMemberSlot, MutUntrackedOrigin](unsafe_from_address=_STORE.lookup(call[].state))
        if (not slot[].ridge or slot[].targets != 1 or not slot[].state.fitted
                or slot[].state.features != call[].x.cols):
            return -1
    except:
        return -1
    if call[].column_index.rows > 0 or call[].x.rows <= 0 or call[].y.cols != 1 or call[].y.rows != call[].x.rows:
        return -1
    if member_is_handoff(call[].x):
        return _MEMBERS_HANDED if slot_x and call[].row_index.rows == 0 and call[].x.dtype == MEMBER_F32 else -1
    if (call[].flags & MEMBER_X_UNTESTED) != 0 or not call[].x.dense_host(MEMBER_F32) or not call[].y.dense_host(MEMBER_F32):
        return -1
    if call[].row_index.rows > 0:
        return _MEMBERS_INDEXED if slot_x else -1
    return _MEMBERS_WHOLE


def _score_members(carrier: MutPointer[MemberCall, MutUntrackedOrigin]) raises:
    """MEMBER_OP_SCORE of several Ridge members (core/abi/abi_members.mojo THE SCORES): the members that read the same
    rows, y and weights (a wave's candidates over one side of one fold) predict by ONE call of the prediction entry, as
    the targets of one model (glm/p3_linear_impl.mojo `ols_predict_device_targets`: X there once, the one-target product
    and epilogue a member, one wait), and each member's score is the library's one R^2 body over its own column.

    A MEMBER'S BITS ARE ITS LONE SCORE'S: the entry's column t is the one-target prediction of coefficient row t (the same
    two launches with the same words), and the R^2 body reads the same y, weights and predictions.
    A group's rows are made ready once, on its first member's call, by the lone score's own statements for its form
    (`_handoff_op`, `_fold_op`). ALONE: a member `_scores_shape` leaves out, a group of one, and every member of a group
    whose rows, weights or prediction were refused (its lone score refuses in its own words).
    THE ROOM: at most as many members in one call as the device holds the predictions of."""
    var request = member_members_of(carrier)
    var count = request[].count
    var slot_x = _route_slot_x(carrier)
    var estimator = _name(True)
    var group_of = List[Int](length=count, fill=-1)
    var shapes = List[Int](length=count, fill=-1)
    var leads = List[Int]()
    var sizes = List[Int]()
    for i in range(count):  # driver-loop: over the members (which the request scores, and whose rows they share)
        var call = member_members_call(request, i)
        shapes[i] = _scores_shape(call, slot_x)
        if shapes[i] < 0:
            continue
        var group = -1
        for k in range(len(leads)):  # driver-loop: over the groups so far (a wave's sides)
            if _members_alike_w(member_members_call(request, leads[k]), call):
                group = k
                break
        if group < 0:
            leads.append(i)
            sizes.append(0)
            group = len(leads) - 1
        group_of[i] = group
        sizes[group] += 1
    for k in range(len(leads)):  # driver-loop: over the groups (one call of the prediction entry each)
        if sizes[k] < 2:
            continue
        var members = List[Int](capacity=sizes[k])
        for i in range(leads[k], count):  # small-loop(the members of this group)
            if group_of[i] == k:
                members.append(i)
        _score_group(request, estimator, shapes[leads[k]], members)


def _score_group(request: MembersAt, estimator: String, shape: Int, members: List[Int]) raises:
    """One group of `_score_members`: `members`, by their numbers in the request, the first one's call named for the
    group's rows, by the form `shape`. Raises only where the rows' slot was not freed (the operation's refusal)."""
    var lead = member_members_call(request, members[0])
    var x = lead[].x
    var y = lead[].y
    var weights = lead[].weights
    var index = lead[].row_index
    var keep = MemberHandoffSaved(x, lead[].flags)
    var entered = False
    var fold = MemberFoldX()
    var host_y = List[Float32]()
    var host_w = List[Float32]()
    try:
        if shape == _MEMBERS_HANDED:
            keep = member_handoff_enter(lead, estimator)
            entered = True
        elif shape == _MEMBERS_INDEXED:
            # `_fold_op`'s statements
            member_fold_x_open(lead, fold, estimator)
            lead[].x = MemberMatrix(fold.word(), fold.rows, fold.cols)
            host_y = List[Float32](unsafe_uninit_length=max(fold.rows, 1))
            member_fold_take_f32(y.data, fold.index, fold.rows, 1, Int(host_y.unsafe_ptr()))
            lead[].y = MemberMatrix(Int(host_y.unsafe_ptr()), fold.rows, 1)
            if weights.rows > 0:
                member_weight_rows(weights, x.rows, estimator)
                host_w = List[Float32](unsafe_uninit_length=fold.rows)
                member_fold_take_f32(weights.data, fold.index, fold.rows, 1, Int(host_w.unsafe_ptr()))
                lead[].weights = MemberMatrix(Int(host_w.unsafe_ptr()), fold.rows, 1)
            lead[].row_index = MemberMatrix()
        # `_score_whole`'s statements before its prediction
        _whole(lead, estimator)
        _dense(lead[].x, "X", estimator)
        _dense(lead[].y, "y", estimator)
        linear_rows_bound(estimator, lead[].x.rows)
        var of_rows = member_score_weights(lead, estimator)
        var rows = lead[].x.rows
        var cols = lead[].x.cols
        var per = max(session_room(len(members), 4 * rows), 1)
        var column = List[Float32](length=max(rows, 1), fill=0.0)
        var first = 0
        while first < len(members):  # driver-loop: over the calls whose predictions the device's room holds
            var targets = min(per, len(members) - first)
            var coefs = List[Float32](unsafe_uninit_length=targets * cols)
            var intercepts = List[Float64](capacity=targets)
            for t in range(targets):  # driver-loop: over the call's members (their coefficient rows)
                var slot = MutPointer[LinearMemberSlot, MutUntrackedOrigin](
                    unsafe_from_address=_STORE.lookup(member_members_call(request, members[first + t])[].state))
                var asked = linear_state_predict_request(slot[].state, lead[].x.data, lead[].x.data, rows, cols, estimator)
                unsafe_memcpy(dest=coefs.unsafe_ptr() + t * cols, src=f32_ptr(asked.coef), count=cols)
                intercepts.append(asked.intercept)
            var block = List[Float32](length=rows * targets, fill=0.0)
            var block_at = Int(block.unsafe_ptr())
            if linear_predict_targets_run(lead[].route.second.call, lead[].x.data, Int(coefs.unsafe_ptr()), intercepts,
                                          block_at, rows, cols, targets, _x_untested(lead)) != 0:
                _refuse_x(estimator)
            request[].waits += 1
            request[].queued = max(request[].queued, targets)
            for t in range(targets):  # driver-loop: over the call's members (their scores)
                member_convert(block_at + 4 * t, MEMBER_F32, targets, Int(column.unsafe_ptr()), MEMBER_F32, rows, 1, False)
                # the library's one R^2 body, float64 (metricsfn/member_score.mojo)
                var value = seam_score_r2_weighted(lead[].y.data, Int(column.unsafe_ptr()), rows, 1, of_rows)
                member_members_call(request, members[first + t])[].value = value
                member_members_answer(request, members[first + t], MEMBERS_FITTED)
            _ = len(block)  # read through their addresses above
            _ = len(coefs)
            first += targets
        _ = len(column)
    except:
        pass  # (MEMBERS_ALONE: the members not answered are scored by their lone calls, which refuse in their own words)
    if entered:
        keep.restore(lead)
    lead[].x = x
    lead[].y = y
    lead[].weights = weights
    lead[].row_index = index
    member_fold_x_finish(fold, estimator, String(""))
    _ = len(host_y)  # the group's words, read by the scores above
    _ = len(host_w)


def _linear_member(operation: Int, address: Int) raises -> Int:
    var call = MutPointer[MemberCall, MutUntrackedOrigin](unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        call[].reads = MEMBER_READS_Y_COLUMNS
        # MEMBER_GIL_FREE (core/member_abi.mojo, THE GIL RULE; the trace is in
        # fx-gil-RESULT.md, round 4): both kinds run on parallel workers with
        # no GIL. The store has its own lock; FIT, PREDICT and SCORE call
        # `linear_ridge_run` / `linear_ols_run`, `linear_predict_run` and
        # the R^2 body on per-call buffers; the entries behind the
        # route (the linear fit and predict entries, the weighted solve, the
        # decomposition entry's TSQR and kit) touch no
        # CPython and never the GIL, and every process-wide state they reach
        # has its own lock held for one list step or one first creation (the
        # process contexts, the decomposition pool and stage, the kept TSQR
        # state, which a temporary factor no longer touches). On a GPU route
        # the callers run one worker (several threads enqueueing on one
        # device context is not proven).
        comptime _BOTH = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_SCORE | MEMBER_CAN_WEIGHTED_SCORE | MEMBER_CAN_EXPORT
            | MEMBER_CAN_IMPORT | MEMBER_CAN_SAMPLE_WEIGHT | MEMBER_CAN_COEF | MEMBER_GIL_FREE)
        # MEMBER_CAN_MULTI_OUTPUT (lane w3f3-k): Ridge's kind (a 2-D y, as
        # scikit-learn's Ridge), asked kind-exact with a live state; the
        # family's union (no state) includes it.
        # MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE (lane vdf-scope-linear): Ridge
        # on a route whose image reads THE FOLD X WORD (`_route_slot_x`): the
        # fold's rows are taken on the device out of X kept resident in the
        # caller's scope (`_fold_op`). LinearRegression too (lane
        # vdf-scope-linear2; `_fold_device`). The family's union includes
        # them on such a route.
        comptime _FOLD = MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE
        # THE DEVICE HAND-OFF (lane w29-device-io): on the same routes both kinds read a hand-off X at FIT, PREDICT
        # and SCORE (`_handoff_op`: THE FOLD X WORD of the slot) when the route's image ships the hand-off store
        # and leave a prediction in a hand-off dst (lane w1041; glm/p3_linear_impl.mojo)
        comptime _HANDOFF = MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_DST_PREDICT
        var reads = _FOLD if _route_slot_x(call) else 0
        if reads != 0 and member_handoff_route(call[].route):
            reads |= _HANDOFF
            reads |= MEMBER_DEVICE_Y_FIT  # (lane w1090: the targets, one column or, lane w1090c, several: `_fit_whole`)
            reads |= MEMBER_DEVICE_W_FIT  # (lane w1090c: the sample weights, read where they lie by the weighted routes)
        # MEMBER_CAN_NOTICES (lane w708a): Ridge's kind, a positive=True fit max_iter cut
        comptime _RIDGE = _BOTH | MEMBER_CAN_MULTI_OUTPUT | MEMBER_CAN_NOTICES
        if call[].state == 0:
            return _RIDGE | reads
        var kind = MutPointer[LinearMemberSlot, MutUntrackedOrigin](unsafe_from_address=_STORE.lookup(call[].state))
        if kind[].ridge:
            # (lane w1426) KIND-EXACT, of a live Ridge state: several members in one request (`_fit_members`), said only
            # on a route whose table reads slots: LF_HAS_SLOT_X and LF_HAS_GRAM_MEMBERS stand on the same centered-Gram
            # fit (glm/linear_fit_device.mojo LF_FLAGS), so a `fast` or a host table is never asked, and its caller
            # makes no state and gathers no row for a request it would refuse. One compare
            if reads != 0:
                # (lane w1443: and several members' own scores over one set of rows, `_score_members`)
                call[].reads = MEMBER_READS_Y_COLUMNS | MEMBER_READS_MEMBERS | MEMBER_READS_SCORE_MEMBERS
            return _RIDGE | reads
        # LinearRegression (lane vdf-scope-linear2): its prediction entry and
        # the one-entry TSQR fit read the fold slot (`_fold_device`).
        # It fits several targets too (lane w935a): the notices tell the two
        # kinds' masks apart (core/member_host_surface.mojo).
        return _BOTH | MEMBER_CAN_MULTI_OUTPUT | reads
    if operation == MEMBER_OP_NEW:
        if call[].param_count != 3 or not call[].params:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a linear member takes three parameters (kind, fit_intercept, alpha)")
        var words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
        if words[unsafe_offset=0] != 0.0 and words[unsafe_offset=0] != 1.0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown linear member kind")
        if words[unsafe_offset=0] == 1.0 and words[unsafe_offset=2] < 0.0:
            raise Error("alpha must be non-negative, got " + String(words[unsafe_offset=2]))
        call[].state = _mint(words[unsafe_offset=0] == 1.0, words[unsafe_offset=1] != 0.0, words[unsafe_offset=2])
        return 0
    if operation == MEMBER_OP_FREE:
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        # One target column of float32 predictions, with or without a state;
        # an operation this member lacks is refused, never sized.
        if call[].flags != MEMBER_OP_PREDICT:
            member_unsupported("LinearRegression / Ridge", call[].flags)
        # THE 2-D y (lane w3f3-k): a multi-target Ridge's rows x targets;
        # without a state, the shape word `y.cols`.
        var targets = max(call[].y.cols, 1)
        if call[].state != 0:
            targets = MutPointer[LinearMemberSlot, MutUntrackedOrigin](
                unsafe_from_address=_STORE.lookup(call[].state))[].targets
        call[].out_cols = targets
        call[].out_dtype = MEMBER_F32
        call[].classes = 0
        return 0
    var slot = MutPointer[LinearMemberSlot, MutUntrackedOrigin](unsafe_from_address=_STORE.lookup(call[].state))
    if operation == MEMBER_OP_FIT:
        _fit(slot, call)
    elif operation == MEMBER_OP_PREDICT:
        _predict(slot, call)
    elif operation == MEMBER_OP_SCORE:
        _score(slot, call)
    elif operation == MEMBER_OP_EXPORT and call[].block == MEMBER_BLOCK_NOTICES and (
            call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # the last fit's notices (core/member_notices.mojo), rows 0: none
        call[].dst = MemberMatrix(Int(slot[].notices.unsafe_ptr()), len(slot[].notices) // MEMBER_NOTICE_WORDS,
                                  MEMBER_NOTICE_WORDS, MEMBER_F64)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_name(slot[].ridge), operation)
    return 0


def linear_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of Ridge and LinearRegression (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var given = member_call_at(address)
        var left = MemberHandedDst(given, operation)
        var word = 0
        try:
            left.open_slot(given)
            word = _linear_member(operation, address)
        finally:
            left.close(given)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
