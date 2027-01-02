# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""QNRegressor as a MEMBER: kind 1 of the Logistic family
(core/logistic_member.mojo `logistic_member_v2` hands every kind-1 call and
every state minted here to `qn_regressor_member`).

It runs QNRegressor's own typed RUN (glm/qn_door_run.mojo `qn_door_fit_run`,
`qn_door_predict_run`) through the entry of the estimator's own device route
(glm/member_route_rows_fam2a.mojo, the row of LogisticRegression and
QNRegressor): `entry` the QN entry of the estimator's
device. The score is the library's one R^2 body (core/seam_metrics.mojo).

MEMBER_OP_NEW parameters, 11 Float64 words: [0] kind (1), [1]
fit_intercept (0 / 1), [2] max_iter, [3] linesearch_max_iter,
[4] lbfgs_memory, [5] penalty_normalized (0 / 1), [6] loss (the
`qn_losses` code of the estimator's `loss`), [7] l1_strength,
[8] l2_strength, [9] tol (the gradient tolerance), [10] the change
tolerance (`delta`, or tol * 0.01).

Views: X dense row-major host float32, BORROWED (the fit entry tests it
for non-finite values through its status word, as the own fit);
y host float32 rows x 1; sample weights host float32 rows x 1. PREDICT
float32 rows x 1 (the decision query); SCORE R^2 of that prediction
(unweighted). A device-home view, a column index and a
nonzero `fit_output` are refused in words; a host row index of the whole X
on a GPU route is a model-selection fold taken on the device (`_fold_op`).
REMOVED (audit w90a-seq, 2026-12-14): the FIT flag `MEMBER_X_FOLD_GIVEN`'s
arm (THE DOOR'S RESIDENT FOLD of the deleted Python door), which no C caller
sets; recoverable at 8a1969680c.

Fitted-state blocks (EXPORT / IMPORT), in index order: 0
`MEMBER_BLOCK_COEF` float32 1 x features (export only); 1
`MEMBER_BLOCK_INTERCEPT` float32 1 x 1 (export only; 0 without an
intercept); 2 `MEMBER_BLOCK_SCALARS` float64 [n_iter, objective, retcode];
3 `MEMBER_BLOCK_FAMILY` float32 1 x (features + fit_intercept), the
solver's `_w` words; then, only when the fit kept one (store_history=True,
the FIT option word 0; lane w530-t11), 4 `MEMBER_BLOCK_HISTORY` float64
iterations x 4 [objective, gradient norm, step, line-search
evaluations]. An import needs W and SCALARS.

States minted here carry QN_REGRESSOR_MEMBER_TAG in their handle, so the
family entry routes them here without a table read. The store's
bookkeeping is serial by nature (the linear member's form).
"""
from std.memory import unsafe_memcpy
from glm.logistic_native_api import QnFitRequest, QnQueryRequest
from glm.qn_door_run import (
    QnDoorFitRequest, QnDoorPredictRequest, qn_check_features, qn_check_lengths, qn_door_fit_run, qn_door_predict_run,
)
from core.abi.abi_core import (
    MEMBER_GIL_FREE, MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT,
    MEMBER_OP_PREDICT, MEMBER_OP_SCORE, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_CAN_FIT,
    MEMBER_CAN_PREDICT, MEMBER_CAN_SCORE, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_CAN_SAMPLE_WEIGHT,
    MEMBER_CAN_COEF, MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE, MemberMatrix, MEMBER_BLOCK_COEF, MEMBER_BLOCK_INTERCEPT,
    MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE, MEMBER_BLOCK_HISTORY,
    member_unsupported,
)
from core.abi.abi_residency import (
    MEMBER_DEVICE_DST_PREDICT, MEMBER_DEVICE_X_PREDICT, MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_Y_FIT,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.fit_history import FitHistory
from core.member_history import history_asked, history_export, history_import, history_walk_count
from core.seam_metrics import seam_score_r2_weighted  # the library's one R^2 body
from core.member_refusals import member_dense_f32 as _dense, member_not_fitted as _not_fitted, member_whole_views as _whole
from core.member_refusals import member_score_weights, member_weight_rows  # score(sample_weight=), lane w1047
from glm.linear_refusals import linear_index_bounds, linear_rows_bound
from core.abi.abi_core import MEMBER_CAN_WEIGHTED_SCORE
from core.device_route import DEVICE_GPU
from core.member_fold_x import MemberFoldX, member_fold_x_open, member_fold_x_finish, member_fold_take_view, member_fold_store_ready
from core.member_store import MemberStore
# lane w1448: several members fitted by one request
from core.abi.abi_members import MEMBER_FIT_MEMBERS
from core.abi.abi_reads import MEMBER_READS_MEMBERS
from glm.logistic_native_api import QnNativeDriver
from glm.qn_members_run import QnCallP, QnGathered, qn_calls_same, qn_fit_members, qn_rows_shape
from glm.qn_members_types import QnMembers

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
# A handle minted here: this bit plus generation * span + index + 1.
comptime QN_REGRESSOR_MEMBER_TAG = 1 << 60
comptime QN_REGRESSOR_MEMBER_KIND = 1
comptime QN_REGRESSOR_MEMBER_PARAMS = 11
comptime QN_REGRESSOR_BLOCK_W = MEMBER_BLOCK_FAMILY
# store_history (lane w530-t11): the FIT option word 0 (core/schema/logistic.json "pack": {"fit_option": 0}), read once
# per fit; the solver keeps 4 columns a row (glm/impl/qn/qn_solvers.mojo)
comptime _FIT_OPTION_HISTORY = 0
#: warm_start (lane w659): the FIT option word 1 (core/schema/logistic.json "pack": {"fit_option": 1}), read once per fit
comptime _FIT_OPTION_WARM = 1
comptime _HISTORY_COLUMNS = 4
comptime _ESTIMATOR = "QNRegressor"
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


struct QnRegressorMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var params: List[Float64]
    var fitted: Bool
    var features: Int
    # [coef | intercept] (the solver's words), coef, [intercept]
    var w: List[Float32]
    var coef: List[Float32]
    var intercept: List[Float32]
    # [n_iter, objective, retcode]
    var scalars: List[Float64]
    var history: FitHistory  # store_history (lane w530-t11): the solver's rows, MEMBER_BLOCK_HISTORY

    def __init__(out self):
        self.params = List[Float64]()
        self.fitted = False
        self.features = 0
        self.w = List[Float32]()
        self.coef = List[Float32]()
        self.intercept = List[Float32]()
        self.scalars = List[Float64]()
        self.history = FitHistory()

    def forget(mut self):
        self.fitted = False
        self.features = 0
        self.w = List[Float32]()
        self.coef = List[Float32]()
        self.intercept = List[Float32]()
        self.scalars = List[Float64]()
        self.history.clear()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# QnRegressorMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same
# refusals; FREE's state is freed after the unlock). A state handle is QN_REGRESSOR_MEMBER_TAG | the store's handle
# (store handles stay below the tag bit); every call site passes the store `call[].state - QN_REGRESSOR_MEMBER_TAG`,
# the untagged word of a tagged handle, and a word <= 0 (no tag) is refused as the old `_lookup` refused it. V3: the
# store became MemberStoreTable[QnRegressorMemberSlot] (generation / live moved from the slot to the store's cell);
# name and version moved together. V4 (lane w530-t11, 2026-12-20): the slot gained `history` (store_history).
comptime _STORE = MemberStore[QnRegressorMemberSlot, "MojolearnQnRegressorMemberStoreV4", 4, "QNRegressor", _CHUNK, _INDEX_SPAN]
comptime _SlotP = MutPointer[QnRegressorMemberSlot, MutUntrackedOrigin]
comptime _CallP = MutPointer[MemberCall, MutUntrackedOrigin]


def qn_regressor_member_owns(operation: Int, call: _CallP) -> Bool:
    """True when this call belongs here: a state minted here, or (no state)
    a NEW / OUTPUTS / CAPABILITIES whose parameter word 0 is kind 1."""
    if call[].state != 0:
        return (call[].state & QN_REGRESSOR_MEMBER_TAG) != 0
    if operation != MEMBER_OP_NEW and operation != MEMBER_OP_OUTPUTS and operation != MEMBER_OP_CAPABILITIES:
        return False
    if not call[].params or call[].param_count < 1:
        return False
    return _F64P(unsafe_from_address=call[].params)[unsafe_offset=0] == Float64(QN_REGRESSOR_MEMBER_KIND)


def _mint(var params: List[Float64]) raises -> Int:
    """A new handle (tagged QN_REGRESSOR_MEMBER_TAG) holding the parameter words (built here, outside the store's
    lock; a default state is forgotten)."""
    var state = QnRegressorMemberSlot()
    state.params = params^
    return QN_REGRESSOR_MEMBER_TAG | _STORE.mint(state^)


def _capabilities() -> Int:
    # MEMBER_GIL_FREE (THE GIL RULE; fx-gil-RESULT.md, round 4): FIT and
    # PREDICT are `qn_door_fit_run` (its host arm) and `qn_door_predict_run`, one call of the route's QN entry on per-call
    # buffers; SCORE adds host arithmetic. The store has its own lock.
    return (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_SCORE | MEMBER_CAN_WEIGHTED_SCORE | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT
        | MEMBER_CAN_SAMPLE_WEIGHT | MEMBER_CAN_COEF | MEMBER_GIL_FREE)


def _split(slot: _SlotP):
    """coef_ and intercept_ from the solver's [coef | intercept] words."""
    var d = slot[].features
    slot[].coef = List[Float32](length=d, fill=0.0)
    if d > 0:
        unsafe_memcpy(dest=slot[].coef.unsafe_ptr(), src=slot[].w.unsafe_ptr(), count=d)
    slot[].intercept = [slot[].w[d] if slot[].params[1] != 0.0 else Float32(0.0)]


struct _Gathered(QnGathered):
    """One member's fit, made ready by `_fit` and NOT run (glm/qn_members_run.mojo; lane w1448): the lone fit's own request and
    everything its addresses name, kept until the request of several members returned."""
    var ready: Bool
    var request: QnFitRequest
    var w: List[Float32]
    var info: List[Float32]
    var status: List[Int32]
    #: a warm start's state as the last fit left it, which making the member ready forgets (`give_back`)
    var before: Optional[QnRegressorMemberSlot]

    def __init__(out self):
        self.ready = False
        self.request = QnFitRequest(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, False, False, 0, 0.0, 0.0, 0.0, 0.0, 0.0)
        self.w = List[Float32]()
        self.info = List[Float32]()
        self.status = List[Int32]()
        self.before = None

    @staticmethod
    def name() -> String:
        return String(_ESTIMATOR)

    @staticmethod
    def entry_tests() -> Bool:
        return False  # (glm/logistic_member.mojo opens a lone fit's slots so)

    @staticmethod
    def shape(call: QnCallP) -> Int:
        """A QNRegressor with no stored history, over dense rows. One store lookup."""
        try:
            _ = _STORE.lookup(call[].state - QN_REGRESSOR_MEMBER_TAG)
            if history_asked(call, _FIT_OPTION_HISTORY):
                return -1
        except:
            return -1
        return qn_rows_shape(call)

    @staticmethod
    def alike(a: QnCallP, b: QnCallP) raises -> Bool:
        return qn_calls_same(a, b)

    @staticmethod
    def make(call: QnCallP, kept: Int) raises:
        var slot = _STORE.state(call[].state - QN_REGRESSOR_MEMBER_TAG)
        if slot[].fitted and history_asked(call, _FIT_OPTION_WARM):
            # (`_fit` reads the last fit, then forgets it)
            MutPointer[_Gathered, MutUntrackedOrigin](unsafe_from_address=kept)[].before = slot[].copy()
        _fit(slot, call, kept)

    def made(self) -> Bool:
        return self.ready

    def give_back(mut self, call: QnCallP):
        if self.before:
            try:
                var slot = _STORE.state(call[].state - QN_REGRESSOR_MEMBER_TAG)
                slot[] = self.before.take()
            except:
                pass  # (no such state: its lone fit says so)

    def ask(self, mut qn: QnMembers, group: Bool):
        if group:
            qn.fold(self.request)
        qn.member(self.request.copy())

    def done(mut self, call: QnCallP, qn: QnMembers, first: Int) raises:
        """`_fit`'s statements behind its run (a refused X leaves its members alone: no status word to read)."""
        var slot = _STORE.state(call[].state - QN_REGRESSOR_MEMBER_TAG)
        slot[].scalars = [Float64(qn.iterations[first]), Float64(self.info[0]), Float64(Int(self.info[1]))]
        slot[].w = List[Float32]()
        swap(slot[].w, self.w)
        slot[].features = self.request.features
        _split(slot)
        slot[].fitted = True


def _fit(slot: _SlotP, call: _CallP, gather: Int = 0) raises:
    """`gather` (lane w1448): 0, a fit. Else the address of a `_Gathered`, where the request is KEPT, not run.
    `qn_fit_unpack`'s request over the borrowed design (the host route; a fold's X is the fold slot's view,
    `_fold_op`). REMOVED (audit w90a-seq, 2026-12-14): the MEMBER_X_FOLD_GIVEN arm (THE DOOR'S RESIDENT FOLD: a
    device-home base store and fold index read through `route.second`), which only the deleted Python door
    (providers/python/member_qn_regressor_boundary_door.mojo) set; no schema fit flag, C caller or route row sets the
    flag or `route.second` for this family. Recoverable at 8a1969680c."""
    _whole(call, _ESTIMATOR)
    if call[].fit_output != 0:
        member_unsupported(_ESTIMATOR, call[].fit_output)
    _dense(call[].x, "X", _ESTIMATOR)
    _dense(call[].y, "y", _ESTIMATOR)
    var rows = call[].x.rows
    var cols = call[].x.cols
    if call[].y.cols != 1:
        raise Error("mojolearn QNRegressor requires a 1-D y")
    qn_check_lengths(rows, call[].y.rows)
    linear_index_bounds(_ESTIMATOR, rows, cols + 1, 1)
    var sw = 0
    if call[].weights.rows > 0:
        member_weight_rows(call[].weights, rows, _ESTIMATOR)
        sw = call[].weights.data
    var p = slot[].params.copy()
    var intercept = p[1] != 0.0
    # warm_start (lane w659; cuML's QN warm_start, the solver's own THE WARM START, QnFitRequest.warm, which
    # LogisticRegression already takes): the FIT option word 1, read once per fit. A fitted state's [coef | intercept]
    # words start the solver (taken before the state is forgotten); an unfitted state starts from zero; another
    # feature count is refused before anything changes; a changed fit_intercept keeps coef_ (below), as
    # LogisticRegression's member does.
    var asked = history_asked(call, _FIT_OPTION_WARM) and slot[].fitted  # the one FIT option word reader
    if asked and slot[].features != cols:
        raise Error("ValueError: QNRegressor warm_start=True: the fitted coef_ has " + String(slot[].features)
            + " features but X has " + String(cols) + "; fit with warm_start=False to start from zero")
    # lane w659a: a changed fit_intercept keeps coef_ as scikit-learn's warm starts do (LogisticRegression's
    # `warm_start_coef`: the intercept starts at the old intercept_, 0 after a fit without one, or is dropped): w is
    # [coef | intercept], so the start is the old w's first min(old, new) words and zeros after them; one copy
    var warm = asked
    var w = List[Float32](length=cols + Int(intercept), fill=0.0)
    if warm:
        var kept = min(len(slot[].w), len(w))
        if kept > 0:
            unsafe_memcpy(dest=w.unsafe_ptr(), src=slot[].w.unsafe_ptr(), count=kept)
    slot[].forget()
    var info = List[Float32](length=2, fill=0.0)
    var status = List[Int32](length=1, fill=0)
    var coef = List[Float32](length=max(cols, 1), fill=0.0)
    var iterations = List[Int64](length=1, fill=0)
    var status_address = Int(status.unsafe_ptr())
    # store_history (lane w530-t11): one read of the option per fit; the table sized once for max_iter rows
    var history = 0
    if history_asked(call, _FIT_OPTION_HISTORY):
        slot[].history.begin(_HISTORY_COLUMNS, Int(p[2]))
        history = slot[].history.address()
    var request = QnFitRequest(call[].x.data, call[].y.data, Int(w.unsafe_ptr()),
        Int(info.unsafe_ptr()), sw, status_address, rows, cols, 1, Int(p[2]), Int(p[3]), Int(p[4]), intercept, p[5] != 0.0, Int(p[6]),
        p[7], p[8], p[9], p[10], 0.0, warm, history)
    if gather != 0:
        var kept = MutPointer[_Gathered, MutUntrackedOrigin](unsafe_from_address=gather)
        kept[].request = request^
        kept[].w = w^
        kept[].info = info^
        kept[].status = status^
        kept[].ready = True
        return
    var route = call[].route
    var result = qn_door_fit_run(QnDoorFitRequest(route.entry, request^,
        status_address, Int(coef.unsafe_ptr()), Int(iterations.unsafe_ptr())))
    slot[].scalars = [Float64(iterations[0]), result.objective, Float64(result.retcode)]
    _ = info^
    _ = status^
    slot[].w = w^
    slot[].features = cols
    if cols > 0:
        # The run already copied the first `cols` words of [coef | intercept]
        # into `coef` (glm/qn_door_run.mojo `qn_door_fit_publish`): keep that
        # list instead of a second copy (`_split`'s), wave 7 round 1.
        slot[].coef = coef^
        slot[].intercept = [slot[].w[cols] if slot[].params[1] != 0.0 else Float32(0.0)]
    else:
        _ = coef^
        _split(slot)
    slot[].fitted = True


def _predict_into(slot: _SlotP, call: _CallP, dst: Int) raises:
    if not slot[].fitted:
        _not_fitted(_ESTIMATOR)
    _whole(call, _ESTIMATOR)
    _dense(call[].x, "X", _ESTIMATOR)
    var rows = call[].x.rows
    var cols = call[].x.cols
    qn_check_features(cols, slot[].features)
    linear_rows_bound(_ESTIMATOR, rows)
    if rows == 0:
        return
    qn_door_predict_run(QnDoorPredictRequest(call[].route.entry, QnQueryRequest(call[].x.data,
        Int(slot[].w.unsafe_ptr()), dst, 0, rows, cols, 1, slot[].params[1] != 0.0, False)))


def _predict(slot: _SlotP, call: _CallP) raises:
    _dense(call[].dst, "the prediction buffer", _ESTIMATOR)
    if call[].dst.rows != call[].x.rows or call[].dst.cols != 1:
        raise Error("ValueError: the prediction buffer holds one value per row of X")
    _predict_into(slot, call, call[].dst.data)


def _score(slot: _SlotP, call: _CallP) raises:
    _dense(call[].y, "y", _ESTIMATOR)
    if call[].y.cols != 1 or call[].y.rows != call[].x.rows:
        raise Error("ValueError: y must be 1-D with one entry per row of X")
    var weights = member_score_weights(call, "QNRegressor")
    var prediction = List[Float32](length=max(call[].x.rows, 1), fill=0.0)
    _predict_into(slot, call, Int(prediction.unsafe_ptr()))
    # the library's one R^2 body, float64 (metricsfn/member_score.mojo)
    call[].value = seam_score_r2_weighted(call[].y.data, Int(prediction.unsafe_ptr()), call[].x.rows, 1, weights)
    _ = len(prediction)  # read through its address above


def _export(slot: _SlotP, call: _CallP) raises:
    if not slot[].fitted:
        _not_fitted(_ESTIMATOR)
    var block = call[].block
    var count = 4 + history_walk_count(slot[].history)  # a kept history is the walk's last block (lane w530-t11)
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= count:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a QNRegressor member state has " + String(count) + " fitted blocks")
        if block == 0:
            block = MEMBER_BLOCK_COEF
        elif block == 1:
            block = MEMBER_BLOCK_INTERCEPT
        elif block == 2:
            block = MEMBER_BLOCK_SCALARS
        elif block == 3:
            block = QN_REGRESSOR_BLOCK_W
        else:
            block = MEMBER_BLOCK_HISTORY
    if block == MEMBER_BLOCK_HISTORY:
        history_export(slot[].history, call)  # store_history's rows; rows 0 without it (history_ None)
        call[].out_cols = count
        return
    if block == MEMBER_BLOCK_COEF:
        call[].dst = MemberMatrix(Int(slot[].coef.unsafe_ptr()), 1, slot[].features)
    elif block == MEMBER_BLOCK_INTERCEPT:
        call[].dst = MemberMatrix(Int(slot[].intercept.unsafe_ptr()), 1, 1)
    elif block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, 3, MEMBER_F64)
    elif block == QN_REGRESSOR_BLOCK_W:
        call[].dst = MemberMatrix(Int(slot[].w.unsafe_ptr()), 1, len(slot[].w))
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a QNRegressor member state holds no fitted block " + String(block))
    call[].block = block
    call[].out_cols = count


def _import(slot: _SlotP, call: _CallP) raises:
    """W (1 x (features + fit_intercept)) and SCALARS [n_iter, objective,
    retcode], then DONE. The walk's first block (coef_) forgets a history; a
    saved one comes last (MEMBER_BLOCK_HISTORY)."""
    var extra = 1 if slot[].params[1] != 0.0 else 0
    if call[].block == MEMBER_BLOCK_HISTORY:
        history_import(slot[].history, call)
    elif call[].block == QN_REGRESSOR_BLOCK_W:
        _dense(call[].x, "the W block", _ESTIMATOR)
        var count = call[].x.rows * call[].x.cols
        if count < extra:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the QNRegressor W block is features + fit_intercept float32 words")
        slot[].fitted = False
        slot[].w = List[Float32](length=count, fill=0.0)
        if count > 0:
            unsafe_memcpy(dest=slot[].w.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
        slot[].features = count - extra
    elif call[].block == MEMBER_BLOCK_SCALARS:
        if not call[].x.dense_host(MEMBER_F64) or call[].x.rows * call[].x.cols != 3:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the QNRegressor scalars block is 3 host float64 words [n_iter, objective, retcode]")
        slot[].fitted = False
        slot[].scalars = List[Float64](length=3, fill=0.0)
        unsafe_memcpy(dest=slot[].scalars.unsafe_ptr(), src=_F64P(unsafe_from_address=call[].x.data), count=3)
    elif call[].block == MEMBER_BLOCK_COEF or call[].block == MEMBER_BLOCK_INTERCEPT:
        # DERIVED (lane SFIX-RESTORE, as core/linear_svm_member.mojo): the SAVE walk's coef_ / intercept_ (indices
        # 0, 1) are `_split`'s view of the W block, rebuilt at completion; accepted and not read (before, the walk's
        # restore refused them)
        slot[].fitted = False
        if call[].block == MEMBER_BLOCK_COEF:
            slot[].history.clear()  # the walk's first block: a model saved without a history keeps none
    elif call[].block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a QNRegressor member imports no fitted block " + String(call[].block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].scalars) != 3 or len(slot[].w) != slot[].features + extra:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted QNRegressor state needs its W and scalars blocks")
    _split(slot)
    slot[].fitted = True


def qn_regressor_member(operation: Int, address: Int) raises -> Int:
    """One member operation of a QNRegressor state (the Logistic family's
    entry calls this when `qn_regressor_member_owns`)."""
    var call = _CallP(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        if call[].state != 0:
            _ = _STORE.lookup(call[].state - QN_REGRESSOR_MEMBER_TAG)
        var bits = _capabilities()
        # MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE (lane vdf-scope-linear): the QN
        # entry of a GPU image reads THE FOLD X WORD (glm/estimator.mojo); `_fold_op`.
        if call[].route.device == DEVICE_GPU and member_fold_store_ready(call):
            # (lane w833) and a hand-off X, the same word (glm/logistic_member.mojo opens `MemberHanded`)
            # and a hand-off dst (lane w1041, `MemberHandedDst` there)
            bits |= MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE | MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_DST_PREDICT
            # (lane w1090d) a fit's X and its targets too: the QN entry reads both words where it uploads them
            # (glm/estimator.mojo `qn_fit_host`, glm/qn_resident.mojo `qn_fit_resident`) and keeps neither
            bits |= MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_Y_FIT
        # (lane w1448) of a live state on a GPU route: several members in one request (glm/qn_members_run.mojo), where the
        # route's image serves it, as LogisticRegression says it
        if call[].state != 0 and call[].route.device == DEVICE_GPU and QnNativeDriver(call[].route.entry.call).members():
            call[].reads |= MEMBER_READS_MEMBERS
        return bits
    if operation == MEMBER_OP_NEW:
        if call[].param_count != QN_REGRESSOR_MEMBER_PARAMS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a QNRegressor member takes " + String(QN_REGRESSOR_MEMBER_PARAMS) + " parameters")
        var params = List[Float64](length=QN_REGRESSOR_MEMBER_PARAMS, fill=0.0)
        unsafe_memcpy(dest=params.unsafe_ptr(), src=_F64P(unsafe_from_address=call[].params),
            count=QN_REGRESSOR_MEMBER_PARAMS)
        call[].state = _mint(params^)
        return 0
    if operation == MEMBER_OP_FREE:
        _ = _STORE.release(call[].state - QN_REGRESSOR_MEMBER_TAG)  # the state is freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        if call[].state != 0:
            _ = _STORE.lookup(call[].state - QN_REGRESSOR_MEMBER_TAG)
        if call[].flags != MEMBER_OP_PREDICT:
            member_unsupported(_ESTIMATOR, call[].flags)
        call[].out_cols = 1
        call[].out_dtype = MEMBER_F32
        call[].classes = 0
        return 0
    var slot = _SlotP(unsafe_from_address=_STORE.lookup(call[].state - QN_REGRESSOR_MEMBER_TAG))
    if (call[].row_index.rows > 0 and call[].column_index.rows == 0 and call[].route.device == DEVICE_GPU
            and (operation == MEMBER_OP_FIT or operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_SCORE)):
        _fold_op(slot, call, operation)
        return 0
    _op(slot, call, operation)
    return 0


def _op(slot: _SlotP, call: _CallP, operation: Int) raises:
    if operation == MEMBER_OP_FIT and (call[].flags & MEMBER_FIT_MEMBERS) != 0:  # (one bit test a fit; 0 of every lone fit)
        qn_fit_members[_Gathered](call)
    elif operation == MEMBER_OP_FIT:
        _fit(slot, call)
    elif operation == MEMBER_OP_PREDICT:
        _predict(slot, call)
    elif operation == MEMBER_OP_SCORE:
        _score(slot, call)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_ESTIMATOR, operation)


def _fold_op(slot: _SlotP, call: _CallP, operation: Int) raises:
    """FIT / PREDICT / SCORE over the rows `call.row_index` of the WHOLE
    host X (lane vdf-scope-linear; core/member_fold_x.mojo): X resident in
    the caller's scope, the fold's rows taken on the device and read by the
    QN entry (THE FOLD X WORD); y and the weights are the base's columns
    taken bitwise through the index on the host. Views restored before this
    returns or raises."""
    var x = call[].x
    var y = call[].y
    var weights = call[].weights
    var index = call[].row_index
    var fold = MemberFoldX()
    var host_y = List[Float32]()
    var host_w = List[Float32]()
    var failure = String("")
    try:
        member_fold_x_open(call, fold, _ESTIMATOR)
        call[].x = MemberMatrix(fold.word(), fold.rows, fold.cols)
        if operation != MEMBER_OP_PREDICT and y.rows > 0:
            _dense(y, "y", _ESTIMATOR)
            qn_check_lengths(x.rows, y.rows)
            host_y = List[Float32](length=max(fold.rows * y.cols, 1), fill=0.0)
            member_fold_take_view(y, fold.index, fold.rows, Int(host_y.unsafe_ptr()))
            call[].y = MemberMatrix(Int(host_y.unsafe_ptr()), fold.rows, y.cols)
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
