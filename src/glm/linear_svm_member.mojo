# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The LinearSvm family as MEMBERS (core/member_abi.mojo, schema v2):
LinearSVC and LinearSVR.

One entry, `linear_svm_member_v2`, named by the family's route rows
(glm/member_route_rows_fam2a.mojo). It runs the
family's existing typed RUN (core/linear_svc_native_api.mojo
`LinearSvcDriver.fit` (one-vs-rest), the QN queries `QN_NATIVE_DECISION /
BINARY / MULTICLASS`, core/qn_single_fit.mojo `QnSingleFitPlan.run` for
LinearSVR) through the entries of the `DeviceRoute` the estimators' own doors
resolve (bindings/linear_svc_boundary_unpack.mojo `linear_svc_route`):
`entry` the `linear_svc_native_api_v1` driver of the estimator's device;
`flags` its LINEAR_SVC_ROUTE_* words (not read by the admission since lane
mf-lin6: the binary class-code query runs in every image). The score is the
library's one accuracy or R^2 body (core/seam_metrics.mojo).

Kinds (the second word of each class's `_mojolearn_member`): 0 LinearSVC,
1 LinearSVR.

MEMBER_OP_NEW parameters, 11 Float64 words: [0] kind, [1] fit_intercept
(0 / 1), [2] max_iter, [3] linesearch_max_iter, [4] lbfgs_memory,
[5] penalty_normalized (0 / 1), [6] loss (the class's `_LOSSES` code),
[7] l1 strength (1/C for penalty 'l1', else 0), [8] l2 strength (1/C for
'l2', else 0), [9] tol (the change tolerance is 0.1 * tol, as the own fit),
[10] epsilon (LinearSVR; 0 for LinearSVC). The estimator's own checks
(`_linear_check_common`, multi_class, epsilon) run at the caller's admission.
LinearSVC's class_weight (lane mf-adm3) is a tail from word 11
(core/member_class_weight.mojo): 'balanced' or a dict's table; FIT then
fits on the door's row weights (sample weights, or ones, times each row's
class weight: `member_cw_rows`, the body of
bindings/svc_linear_boundary_unpack.mojo `_qn_row_weights`).

Views: X dense row-major host float32, BORROWED (never copied), or, under
MEMBER_X_CSR, the core's CSR block (a sparse X, whose stored entries alone are
read: glm/impl/qn/sparse_x.mojo). LinearSVC:
y the caller's int32 class codes 0..classes-1 (rows x 1), `call.classes`
the class count (>= 2) at FIT and at IMPORT-done; PREDICT int32 codes
rows x 1 (or int64 codes rows x 1: the public door's code store, which its
label decode reads, so no cast; lane typed-core-L2, wave 4); DECISION float32
rows x T (T = 1 for two classes, else classes);
SCORE the mean accuracy (an exact count split over the host's workers).
LinearSVR: y host float32 rows x 1; PREDICT float32 rows x 1 (the decision
query); SCORE R^2 of that prediction (unweighted). Sample weights: host float32 rows x 1, both kinds. A
device-home view, a row or column index and a nonzero `fit_output` are
refused in words. SCORE reads sample weights.

Fitted-state blocks (EXPORT / IMPORT), in index order: 0 `MEMBER_BLOCK_COEF`
float32 fits x features (export only); 1 `MEMBER_BLOCK_INTERCEPT` float32
1 x fits (export only); 2 `MEMBER_BLOCK_SCALARS` float64 [n_iter];
3 `MEMBER_BLOCK_FAMILY` (INFO) float64 fits x 2 [objective, retcode];
4 `MEMBER_BLOCK_FAMILY + 1` (W) float32 width x fits, the `_w` words the
queries read (width = features + fit_intercept; word index fit + fits *
column). fits = 1 for LinearSVR and two classes, else the class count. Then,
only when the fit kept one (store_history=True, the FIT option word 0; lane
w530-t11), 5 `MEMBER_BLOCK_HISTORY` float64 iterations x 4 [objective,
gradient norm, step, line-search evaluations] (LinearSVR) or x 5, the
class column last (LinearSVC: each machine's rows in turn, the classes_
index it separates). An import needs W, SCALARS and INFO; COEF and INTERCEPT
are derived from W.

The fitted state is OWNED here, in a process-wide store of fixed chunks (the
linear member's form); the lock covers only mint, free and the handle lookup.
Serial by nature here: the store's bookkeeping.
"""
from std.memory import unsafe_memcpy
from core.admitted_refusals import admitted_finite_wording
from core.host_column import host_items
from glm.linear_svc_native_api import LinearSvcDriver, LinearSvcOptions, LinearSvcFitRequest, LinearSvcFitPlan, linear_svc_pack
from glm.logistic_native_api import QnFitRequest, QnQueryRequest, QN_NATIVE_DECISION, QN_NATIVE_BINARY, QN_NATIVE_MULTICLASS
# lane w1448: several members fitted by one request
from core.abi.abi_members import MEMBER_FIT_MEMBERS
from core.abi.abi_reads import MEMBER_READS_MEMBERS
from glm.logistic_native_api import QnNativeDriver
from glm.qn_members_run import QnCallP, QnGathered, qn_calls_same, qn_fit_members, qn_rows_shape, qn_words_same
from glm.qn_members_types import QnMembers
from glm.qn_single_fit import QnSingleFitPlan
from glm.sparse_block import qn_sparse as _sparse, qn_sparse_finite
from core.device_route import DEVICE_GPU
from core.member_fold_x import MemberFoldX, member_fold_x_open, member_fold_x_finish, member_fold_take_view, member_fold_store_ready
from core.abi.abi_residency import MEMBER_CODES_OF_DECISION, MEMBER_DEVICE_DST_PREDICT, MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_X_PREDICT
from core.abi.abi_sparse import MEMBER_CAN_X_CSR
from core.member_handed_dst import MemberHandedDst
from core.abi.abi_residency import MEMBER_DEVICE_Y_FIT  # lane w1090
from core.member_predict_dst import MemberLeft, member_call_at
from core.io.io_core import member_is_handoff
from core.io.io_enter import member_handoff_enter
from core.io.io_core import MemberHandoff, member_x_word
from core.io.io_words import member_y_floats
from core.io.io_enter import member_w_home
from core.member_class_weight_there import member_cw_rows_there  # lane w1090c: class weights of codes in a slot
from core.abi.abi_residency import MEMBER_DEVICE_W_FIT
from core.abi.abi_core import (
    MEMBER_GIL_FREE, MemberCall, MemberMatrix, MEMBER_DTYPE_UNSAID, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW,
    MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_DECISION, MEMBER_OP_SCORE, MEMBER_OP_OUTPUTS,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_DECISION, MEMBER_CAN_SCORE,
    MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_CAN_SAMPLE_WEIGHT, MEMBER_CAN_COEF, MEMBER_CAN_CLASSIFIER,
    MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE, MEMBER_BLOCK_COEF, MEMBER_BLOCK_INTERCEPT, MEMBER_BLOCK_SCALARS,
    MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE, MEMBER_BLOCK_HISTORY, member_call_from_spans,
    member_unsupported,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.fit_history import FitHistory
from core.member_history import fit_option, history_asked, history_export, history_import, history_walk_count
# lane w849: a penalized intercept's value, and the joint multi-class loss
from checks.numerics import ftz
from glm.impl.linear_model.qn import QN_LOSS_SVC_L1, QN_LOSS_CRAMMER_SINGER
from core.member_class_weight import MEMBER_CW_HEAD, MEMBER_CW_NONE, member_cw_mode, member_cw_rows, member_cw_given_f64
from core.seam_metrics import seam_score_accuracy, seam_score_r2_weighted  # the library's one accuracy and one R^2
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_call, native_descriptor_report
from core.member_store import MemberStore

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime LINEAR_SVM_MEMBER_PARAMS = 11
comptime LINEAR_SVM_MEMBER_SVC = 0
comptime LINEAR_SVM_MEMBER_SVR = 1
comptime LINEAR_SVM_BLOCK_INFO = MEMBER_BLOCK_FAMILY
comptime LINEAR_SVM_BLOCK_W = MEMBER_BLOCK_FAMILY + 1
# store_history (lane w530-t11): the FIT option word 0 of both kinds (core/schema/linear_svm.json), read once per fit;
# the solver keeps 4 columns a row (glm/impl/qn/qn_solvers.mojo); LinearSVC adds the class column (FitHistory groups)
comptime _FIT_OPTION_HISTORY = 0
# the penalized intercept and the joint multi-class problem (lane w849): intercept_scaling (0: None),
# penalized_intercept, and LinearSVC's multi_class (1: 'crammer_singer')
comptime _FIT_OPTION_INTERCEPT_SCALING = 1
comptime _FIT_OPTION_PENALIZED = 2
comptime _FIT_OPTION_CRAMMER = 3
comptime _HISTORY_COLUMNS = 4
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]


struct LinearSvmMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var params: List[Float64]
    var fitted: Bool
    var features: Int
    var fits: Int
    var classes: Int
    # The `_w` words (width x fits), and the coef_ / intercept_ rows derived from them.
    var w: List[Float32]
    var coef: List[Float32]
    var intercept: List[Float32]
    # [n_iter]
    var scalars: List[Float64]
    # fits x [objective, retcode]
    var info: List[Float64]
    var history: FitHistory  # store_history (lane w530-t11): the solver's rows, MEMBER_BLOCK_HISTORY

    def __init__(out self):
        self.params = List[Float64]()
        self.fitted = False
        self.features = 0
        self.fits = 0
        self.classes = 0
        self.w = List[Float32]()
        self.coef = List[Float32]()
        self.intercept = List[Float32]()
        self.scalars = List[Float64]()
        self.info = List[Float64]()
        self.history = FitHistory()

    def forget(mut self):
        self.fitted = False
        self.features = 0
        self.fits = 0
        self.classes = 0
        self.w = List[Float32]()
        self.coef = List[Float32]()
        self.intercept = List[Float32]()
        self.scalars = List[Float64]()
        self.info = List[Float64]()
        self.history.clear()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# LinearSvmMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same
# refusals; FREE's state is freed after the unlock). V3: the store became MemberStoreTable[LinearSvmMemberSlot]
# (generation / live moved from the slot to the store's cell); name and version moved together.
# V4 (lane w530-t11, 2026-12-20): the slot gained `history` (store_history).
comptime _STORE = MemberStore[LinearSvmMemberSlot, "MojolearnLinearSvmMemberStoreV4", 4, "linear SVM", _CHUNK, _INDEX_SPAN]
comptime _SlotP = MutPointer[LinearSvmMemberSlot, MutUntrackedOrigin]
comptime _CallP = MutPointer[MemberCall, MutUntrackedOrigin]


def _mint(var params: List[Float64]) raises -> Int:
    """A new state holding the parameter words (built here, outside the store's lock; a default state is forgotten)."""
    var state = LinearSvmMemberSlot()
    state.params = params^
    return _STORE.mint(state^)


def _kind(slot: _SlotP) -> Int:
    return Int(slot[].params[0])


def _name(slot: _SlotP) -> String:
    return String("LinearSVR") if _kind(slot) == LINEAR_SVM_MEMBER_SVR else String("LinearSVC")


def _intercept(slot: _SlotP) -> Bool:
    return slot[].params[1] != 0.0


def _capabilities(kind: Int) -> Int:
    """The bits `kind` honors (kind -1: the family's union)."""
    # MEMBER_GIL_FREE, every kind (THE GIL RULE; fx-gil-RESULT.md, round 4):
    # every operation is calls of the route's LinearSVC entry (the QN
    # operations and the one-vs-rest fit, into a state this call owns) on
    # per-call buffers, and for a score host arithmetic. The
    # entry touches no CPython or GIL and reaches only its locked process
    # context; the store has its own lock.
    var bits = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_SCORE | MEMBER_CAN_WEIGHTED_SCORE | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT
        | MEMBER_CAN_SAMPLE_WEIGHT | MEMBER_CAN_COEF | MEMBER_CAN_X_CSR | MEMBER_GIL_FREE)
    if kind != LINEAR_SVM_MEMBER_SVR:
        bits |= MEMBER_CAN_DECISION | MEMBER_CAN_CLASSIFIER
    return bits


from core.member_refusals import member_dense_f32 as _dense, member_not_fitted as _not_fitted, member_whole_views as _whole, member_score_weights, member_weight_rows
from glm.linear_refusals import linear_codes_view as _codes_view, linear_index_bounds, linear_rows_bound
from core.seam_metrics import seam_score_accuracy_weighted  # lane w1047: score(sample_weight=)
from core.abi.abi_core import MEMBER_CAN_WEIGHTED_SCORE


def _x_view(call: _CallP, estimator: String) raises:
    """X as the solver reads it: dense rows, whose words the door tested, or a CSR block, whose stored values are tested
    here, on the device where they are there (one pass a call given a sparse X)."""
    if not _sparse(call):
        _dense(call[].x, "X", estimator)
    elif not qn_sparse_finite(call):
        raise Error("ValueError: " + admitted_finite_wording(estimator, "X"))


def _from_w(slot: _SlotP):
    """coef_ (fits x features) and intercept_ (fits) from the `_w` words,
    split across the host's workers (the inverse of `linear_svc_pack`)."""
    var fits = slot[].fits
    var features = slot[].features
    var intercept = _intercept(slot)
    var width = features + Int(intercept)
    slot[].coef = List[Float32](length=fits * features, fill=0.0)
    slot[].intercept = List[Float32](length=fits, fill=0.0)
    var source = slot[].w.unsafe_ptr()
    var coef = slot[].coef.unsafe_ptr()
    var bias = slot[].intercept.unsafe_ptr()

    def unpack(index: Int) {imm source, imm coef, imm bias, imm width, imm features, imm fits, imm intercept}:
        var row = index // width
        var column = index % width
        var value = source[unsafe_offset=row + fits * column]
        if column < features:
            coef[unsafe_offset=row * features + column] = value
        elif intercept:
            bias[unsafe_offset=row] = value

    host_items(unpack, fits * width, 4 * fits * width)


def _bias_value(slot: _SlotP, call: _CallP) -> Float32:
    """The value of the synthetic feature a penalized intercept is the weight of: scikit-learn's and liblinear's
    intercept_scaling, 1 by default (0, None: no penalty); cuML's penalized_intercept over it where given (0 False: no
    penalty; 1 True: a feature of ones where intercept_scaling is None; 2 None). 0: the intercept is not penalized. The
    solver takes it as a number (glm/impl/linear_model/qn.mojo THE PENALIZED INTERCEPT): X, on the host or in a device
    slot, is the caller's own. Once per fit."""
    var asked = fit_option(call, _FIT_OPTION_PENALIZED)
    if not _intercept(slot) or asked == 0.0:
        return Float32(0.0)
    var scaling = Float32(fit_option(call, _FIT_OPTION_INTERCEPT_SCALING))
    return scaling if scaling > Float32(0.0) or asked == 2.0 else Float32(1.0)


comptime _FORM_SVR = 0
comptime _FORM_JOINT = 1
comptime _FORM_OVR = 2


struct _Gathered(QnGathered):
    """One member's fit, made ready by `_fit` and NOT run (glm/qn_members_run.mojo; lane w1448): the requests of the lone fit
    (LinearSVR's one, the joint hinge's one, or one a one-vs-rest machine, whose targets the entry makes of the class codes)
    and everything their addresses name, kept until the request of several members returned."""
    var ready: Bool
    var form: Int  # _FORM_*
    var requests: List[QnFitRequest]
    var words: List[Float32]  # the weights the requests write, a request's behind another's
    var info: List[Float32]  # two words a request
    var labels: List[Float32]
    var labels_there: MemberLeft
    var class_rows: List[Float32]
    var rows_there: List[MemberLeft]
    var w_words: List[Float32]
    var first: Int  # the class the first machine separates
    var cols: Int
    var classes: Int
    var bias: Float32

    def __init__(out self):
        self.ready = False
        self.form = _FORM_SVR
        self.requests = List[QnFitRequest]()
        self.words = List[Float32]()
        self.info = List[Float32]()
        self.labels = List[Float32]()
        self.labels_there = MemberLeft(MemberHandoff())
        self.class_rows = List[Float32]()
        self.rows_there = List[MemberLeft]()
        self.w_words = List[Float32]()
        self.first = 0
        self.cols = 0
        self.classes = 0
        self.bias = Float32(0.0)

    @staticmethod
    def name() -> String:
        return String("LinearSVC or LinearSVR")

    @staticmethod
    def entry_tests() -> Bool:
        return False  # (`_rest`)

    @staticmethod
    def shape(call: QnCallP) -> Int:
        """A LinearSVC or a LinearSVR with no stored history, over dense rows. One store lookup."""
        try:
            _ = _STORE.lookup(call[].state)
            if history_asked(call, _FIT_OPTION_HISTORY) or _sparse(call):
                return -1
        except:
            return -1
        return qn_rows_shape(call)

    @staticmethod
    def alike(a: QnCallP, b: QnCallP) raises -> Bool:
        """The same rows, targets or codes, weights and class weights, read in the same form (the kind, and whether the
        classes are fitted jointly)."""
        if not qn_calls_same(a, b) or fit_option(a, _FIT_OPTION_CRAMMER) != fit_option(b, _FIT_OPTION_CRAMMER):
            return False
        var sa = _STORE.state(a[].state)
        var sb = _STORE.state(b[].state)
        return _kind(sa) == _kind(sb) and qn_words_same(sa[].params, sb[].params, LINEAR_SVM_MEMBER_PARAMS)

    @staticmethod
    def make(call: QnCallP, kept: Int) raises:
        _fit(_STORE.state(call[].state), call, kept)

    def made(self) -> Bool:
        return self.ready

    def give_back(mut self, call: QnCallP):
        pass  # (no fit of these starts from the last one)

    def ask(self, mut qn: QnMembers, group: Bool):
        if group:
            qn.fold(self.requests[0], self.form == _FORM_OVR)
        for j in range(len(self.requests)):  # small-loop(the machines)
            qn.member(self.requests[j].copy(), self.first + j)

    def done(mut self, call: QnCallP, qn: QnMembers, first: Int) raises:
        var slot = _STORE.state(call[].state)
        if self.form != _FORM_OVR:
            var w = List[Float32]()
            swap(w, self.words)
            if self.form == _FORM_SVR:
                _svr_done(slot, w^, self.cols, self.bias, qn.iterations[first], Float64(self.info[0]), Int(self.info[1]))
            else:
                _joint_done(slot, w^, self.cols, self.classes, self.bias, qn.iterations[first], Float64(self.info[0]),
                            Int(self.info[1]))
            return
        # one-vs-rest: the answers as `LinearSvcDriver.fit` leaves them
        var fits = len(self.requests)
        var plan = LinearSvcFitPlan(0, 0)
        swap(plan.storage[0].coefficients, self.words)
        plan.storage[0].prepare_info(fits)
        for j in range(fits):  # small-loop(the machines' three metadata words)
            plan.storage[0].info[3 * j] = self.info[2 * j]
            plan.storage[0].info[3 * j + 1] = self.info[2 * j + 1]
            plan.storage[0].info[3 * j + 2] = Float32(qn.iterations[first + j])
            plan.storage[0].max_iterations = max(plan.storage[0].max_iterations, qn.iterations[first + j])
        _ovr_done(slot, plan, self.cols, self.classes, fits, self.bias)


def _svr_done(slot: _SlotP, var w: List[Float32], cols: Int, bias: Float32, iterations: Int, objective: Float64, retcode: Int):
    """What LinearSVR's `_fit` does once the solver wrote its weights `w`. One body for a lone fit and a member of several."""
    if bias != Float32(0.0):
        w[cols] = ftz(w[cols] * bias)
    slot[].scalars = [Float64(iterations)]
    slot[].info = [objective, Float64(retcode)]
    slot[].w = w^
    slot[].features = cols
    slot[].fits = 1
    _from_w(slot)
    slot[].fitted = True


def _joint_done(slot: _SlotP, var w: List[Float32], cols: Int, k: Int, bias: Float32, iterations: Int, objective: Float64,
                retcode: Int):
    """`_svr_done` of the joint hinge's `k` classes."""
    for fit in range(k if bias != Float32(0.0) else 0):  # driver-loop: over the classes' intercepts
        w[fit + k * cols] = ftz(w[fit + k * cols] * bias)
    slot[].info = List[Float64](length=2 * k, fill=0.0)
    for fit in range(k):  # driver-loop: over the classes' two metadata words (one solve's)
        slot[].info[2 * fit] = objective
        slot[].info[2 * fit + 1] = Float64(retcode)
    slot[].scalars = [Float64(iterations)]
    slot[].w = w^
    slot[].features = cols
    slot[].fits = k
    slot[].classes = k
    _from_w(slot)
    slot[].fitted = True


def _ovr_done(slot: _SlotP, mut plan: LinearSvcFitPlan, cols: Int, k: Int, fits: Int, bias: Float32) raises:
    """`_svr_done` of the one-vs-rest machines, whose weights and metadata `plan` holds."""
    var intercept = _intercept(slot)
    var width = cols + Int(intercept)
    for fit in range(fits if bias != Float32(0.0) else 0):  # driver-loop: over the fitted machines' intercepts
        plan.storage[0].coefficients[fit * width + cols] = ftz(plan.storage[0].coefficients[fit * width + cols] * bias)
    slot[].w = List[Float32](length=fits * width, fill=0.0)
    slot[].coef = List[Float32](length=fits * cols, fill=0.0)
    slot[].intercept = List[Float32](length=fits, fill=0.0)
    linear_svc_pack(plan.storage[0], fits, cols, intercept, Int(slot[].w.unsafe_ptr()),
        Int(slot[].coef.unsafe_ptr()), Int(slot[].intercept.unsafe_ptr()))
    slot[].info = List[Float64](length=2 * fits, fill=0.0)
    for fit in range(fits):  # driver-loop: over the fitted machines' two metadata words
        slot[].info[2 * fit] = Float64(plan.storage[0].info[3 * fit])
        slot[].info[2 * fit + 1] = Float64(Int(plan.storage[0].info[3 * fit + 1]))
    slot[].scalars = [Float64(plan.iterations())]
    slot[].features = cols
    slot[].fits = fits
    slot[].classes = k
    slot[].fitted = True


def _fit_joint(slot: _SlotP, call: _CallP, driver: LinearSvcDriver, bias: Float32, sw: Int, k: Int, history: Int, gather: Int) raises:
    """LinearSVC(multi_class='crammer_singer') of three classes or more (lane w849): ONE solve of the joint hinge over
    every class's weights (glm/impl/linear_model/qn.mojo QN_LOSS_CRAMMER_SINGER; liblinear's MCSVM_CS, which reads
    neither the loss nor the penalty's name). `bias`: `_bias_value`. The solver's weights are the `_w` words as they
    stand, a penalized intercept's before its `bias`. `gather`: `_fit`'s."""
    var p = slot[].params.copy()
    var rows = call[].x.rows
    var cols = call[].x.cols
    var intercept = _intercept(slot)
    var labels = List[Float32]()
    var labels_there = MemberLeft(MemberHandoff())
    var y = 0
    if call[].y.data < 0:  # (lane w1090) codes in a slot: their float32 values in a second one, on the device
        labels_there = MemberLeft(member_y_floats(call[].route, call[].y))
        y = member_x_word(labels_there.slot.view())
    else:
        var codes = _I32P(unsafe_from_address=call[].y.data)
        labels = List[Float32](length=rows, fill=0.0)
        y = Int(labels.unsafe_ptr())
        var target = _F32P(unsafe_from_address=y)

        def encode(row: Int) {imm codes, imm target}:
            target[unsafe_offset=row] = Float32(codes[unsafe_offset=row])

        host_items(encode, rows, rows)
    var w = List[Float32](length=k * (cols + Int(intercept)), fill=0.0)
    var request = QnFitRequest(call[].x.data, y, Int(w.unsafe_ptr()), 0, sw, 0, rows,
        cols, k, Int(p[2]), Int(p[3]), Int(p[4]), intercept, p[5] != 0.0, QN_LOSS_CRAMMER_SINGER, 0.0, p[7] + p[8],
        p[9], 0.1 * p[9], 0.0, False, history, Float64(bias), _sparse(call))
    if gather != 0:
        var kept = MutPointer[_Gathered, MutUntrackedOrigin](unsafe_from_address=gather)
        kept[].labels = labels^
        kept[].labels_there = labels_there^
        _keep_one(kept, request^, w^, _FORM_JOINT, cols, k, bias)
        return
    var plan = QnSingleFitPlan()
    plan.run(driver.qn(), request^)
    _ = len(labels)  # read by the fit through its address
    _ = labels_there^
    if history != 0:
        slot[].history.end_group()
        slot[].history.finish_groups(0)
    _joint_done(slot, w^, cols, k, bias, plan.iterations, plan.objective(), plan.retcode())


def _keep_one(kept: MutPointer[_Gathered, MutUntrackedOrigin], var request: QnFitRequest, var w: List[Float32], form: Int,
              cols: Int, k: Int, bias: Float32):
    """A member of one request, which writes the words of `w` and the two of its info."""
    kept[].info = List[Float32](length=2, fill=0.0)
    request.info = Int(kept[].info.unsafe_ptr())
    kept[].requests.append(request^)
    kept[].words = w^
    kept[].form = form
    kept[].cols = cols
    kept[].classes = k
    kept[].bias = bias
    kept[].ready = True


def _fit(slot: _SlotP, call: _CallP, gather: Int = 0) raises:
    """The own fit's request words over the borrowed design. `gather` (lane w1448): 0, a fit. Else the address of a
    `_Gathered`: the fit is made ready by every statement below and its requests are KEPT there, not run
    (glm/qn_members_run.mojo runs them with its set's in one request, and then `_Gathered.done`). One compare a lone fit."""
    var estimator = _name(slot)
    _whole(call, estimator)
    if call[].fit_output != 0:
        member_unsupported(estimator, call[].fit_output)
    _x_view(call, estimator)
    var rows = call[].x.rows
    var cols = call[].x.cols
    var sw = 0
    if call[].weights.rows > 0:
        member_weight_rows(call[].weights, rows, estimator)
        sw = call[].weights.data
    var p = slot[].params.copy()
    var intercept = p[1] != 0.0
    var width = cols + Int(intercept)
    # one-vs-rest solves one class at a time; the joint hinge (`_fit_joint`) every class in one vector
    var joint = Int(p[0]) != LINEAR_SVM_MEMBER_SVR and fit_option(call, _FIT_OPTION_CRAMMER) != 0.0
    linear_index_bounds(estimator, rows, width, call[].classes if joint else 1)
    # a penalized intercept (lane w849): the solver's bias word is the weight of a feature of value `bias`, so times
    # `bias` it is the intercept. One compare for every other fit
    var bias = _bias_value(slot, call)
    var x = call[].x.data
    var driver = LinearSvcDriver(call[].route.entry.call)
    slot[].forget()
    # store_history (lane w530-t11): one read of the option per fit; the table sized once for max_iter rows a machine
    var history = 0
    if history_asked(call, _FIT_OPTION_HISTORY):
        var machines = 1 if (Int(p[0]) == LINEAR_SVM_MEMBER_SVR or call[].classes <= 2) else call[].classes
        slot[].history.begin(_HISTORY_COLUMNS, Int(p[2]) * machines)
        history = slot[].history.address()
    if Int(p[0]) == LINEAR_SVM_MEMBER_SVR:
        _dense(call[].y, "y", estimator)
        if call[].y.cols != 1:
            raise Error("mojolearn LinearSVR requires a 1-D y")
        if call[].y.rows != rows:
            # lane fix-convc: scikit-learn's check_X_y words, as the old package refused (archived
            # test_parity_linear_e3.py test_linear_svr_target_refusal_leaves_no_fit: "inconsistent numbers of samples:
            # [8, 1]"); the refusal path only
            raise Error("ValueError: Found input variables with inconsistent numbers of samples: [" + String(rows)
                + ", " + String(call[].y.rows) + "]")
        var w = List[Float32](length=width, fill=0.0)
        var request = QnFitRequest(x, call[].y.data, Int(w.unsafe_ptr()), 0, sw, 0, rows, cols, 1,
            Int(p[2]), Int(p[3]), Int(p[4]), intercept, p[5] != 0.0, Int(p[6]), p[7], p[8], p[9], 0.1 * p[9], p[10],
            False, history, Float64(bias), _sparse(call))
        if gather != 0:
            _keep_one(MutPointer[_Gathered, MutUntrackedOrigin](unsafe_from_address=gather), request^, w^, _FORM_SVR, cols, 1, bias)
            return
        var plan = QnSingleFitPlan()
        plan.run(driver.qn(), request^)
        _svr_done(slot, w^, cols, bias, plan.iterations, plan.objective(), plan.retcode())
        return
    _codes_view(call[].y, rows, "y", estimator)
    var k = call[].classes
    if k < 2:
        raise Error("mojolearn LinearSVC: y has one class")
    # class_weight (lane mf-adm3): the door's row weights from this fit's
    # codes, held until the fit returned.
    # A DICT on the C path (lane core-owed-d) arrives as MEMBER_CW_GIVEN, the core's table over this fit's classes
    # (core/member_class_weight.mojo `member_cw_given_f64`), through the same rows step; one flag test otherwise.
    var class_rows = List[Float32]()
    var given_held = List[Float64]()
    var given = member_cw_given_f64(call[].flags, call[].y_given, k, estimator, given_held)
    # (lane w1090c) codes in a slot: the row weights are made there by one launch (core/member_class_weight_there.mojo:
    # the same plan, the same product), in a slot the fit owns; lane w1090 brought the codes home for them
    var rows_there = List[MemberLeft]()
    var y_words = List[Float32]()  # (weights in a slot beside host codes: brought home for the host rows step)
    if given != 0 or member_cw_mode(p, LINEAR_SVM_MEMBER_PARAMS) != MEMBER_CW_NONE:
        if call[].y.data < 0:
            sw = member_cw_rows_there(call[].route, p, LINEAR_SVM_MEMBER_PARAMS, call[].y, rows, k, sw,
                "class_weight contains labels absent from y", rows_there, given)
        else:
            if sw < 0:
                member_w_home(call, y_words)
                sw = call[].weights.data
            sw = member_cw_rows(p, LINEAR_SVM_MEMBER_PARAMS, call[].y.data, MEMBER_I32, rows, k, sw,
                "class_weight contains labels absent from y", class_rows, given)
    _ = len(given_held)  # the widened words `given` points at, read by the rows step above
    # The original OVR selection: binary fits class 1 once.
    var first = 1 if k == 2 else 0
    var fits = 1 if k == 2 else k
    if fit_option(call, _FIT_OPTION_CRAMMER) != 0.0:
        if k > 2:
            _fit_joint(slot, call, driver, bias, sw, k, history, gather)
            if gather != 0:
                _keep_rows(gather, class_rows^, rows_there^, y_words^)
                return
            _ = class_rows^
            _ = len(y_words)
            _ = len(rows_there)  # the row weights' slot, read by the fit through its word
            return
        # two classes: the joint problem's weights are opposite, w1 = -w0 = v / 2 (its objective |v|^2 / 4 + C times the
        # hinge of v x), and scikit-learn returns their difference v: the hinge fit with half the penalty
        p[6] = Float64(QN_LOSS_SVC_L1)
        p[8] = 0.5 * (p[7] + p[8])
        p[7] = 0.0
    if gather != 0:
        # the entry's own requests of these machines (glm/estimator.mojo `qn_fit_ovr_host`): one each, over the codes
        var kept = MutPointer[_Gathered, MutUntrackedOrigin](unsafe_from_address=gather)
        kept[].words = List[Float32](length=fits * width, fill=0.0)
        kept[].info = List[Float32](length=2 * fits, fill=0.0)
        var words_at = Int(kept[].words.unsafe_ptr())
        var info_at = Int(kept[].info.unsafe_ptr())
        for fit in range(fits):  # small-loop(the machines: a request each)
            kept[].requests.append(QnFitRequest(x, call[].y.data, words_at + 4 * fit * width, info_at + 8 * fit, sw, 0, rows,
                cols, 2, Int(p[2]), Int(p[3]), Int(p[4]), intercept, p[5] != 0.0, Int(p[6]), p[7], p[8], p[9], 0.1 * p[9],
                0.0, False, 0, Float64(bias)))
        _keep_rows(gather, class_rows^, rows_there^, y_words^)
        kept[].form = _FORM_OVR
        kept[].first = first
        kept[].cols = cols
        kept[].classes = k
        kept[].bias = bias
        kept[].ready = True
        return
    var options = LinearSvcOptions(rows, cols, first, fits, Int(p[2]), Int(p[3]), Int(p[4]), intercept,
        p[5] != 0.0, Int(p[6]), p[7], p[8], p[9], 0.1 * p[9], Float64(bias), _sparse(call))
    var plan = LinearSvcFitPlan(fits, width)
    plan.storage[0].prepare_info(fits)
    plan.storage[0].history = history  # store_history: each machine's solver rows, then its group (lane w530-t11)
    driver.fit(LinearSvcFitRequest(x, call[].y.data, sw, options^), plan)
    if history != 0:
        slot[].history.finish_groups(first)  # the class column: the classes_ index each machine separates
    _ = class_rows^  # the row weights the fit read
    _ = len(y_words)
    _ = len(rows_there)  # the row weights' slot, read by the fit through its word
    _ovr_done(slot, plan, cols, k, fits, bias)


def _keep_rows(gather: Int, var class_rows: List[Float32], var rows_there: List[MemberLeft], var w_words: List[Float32]):
    """The row weights a gathered fit's requests name."""
    var kept = MutPointer[_Gathered, MutUntrackedOrigin](unsafe_from_address=gather)
    kept[].class_rows = class_rows^
    kept[].rows_there = rows_there^
    kept[].w_words = w_words^


def _query(slot: _SlotP, call: _CallP) raises:
    var estimator = _name(slot)
    if not slot[].fitted:
        _not_fitted(estimator)
    _whole(call, estimator)
    _x_view(call, estimator)
    linear_rows_bound(estimator, call[].x.rows)
    if call[].x.cols != slot[].features:
        raise Error("mojolearn " + estimator + " feature count differs from fit")


def _decision_into(slot: _SlotP, call: _CallP, dst: Int) raises:
    """QN_NATIVE_DECISION: rows x fits float32 scores (the own decision query)."""
    var rows = call[].x.rows
    if rows == 0:
        return
    var driver = LinearSvcDriver(call[].route.entry.call)
    driver.qn().query(QN_NATIVE_DECISION, QnQueryRequest(call[].x.data, Int(slot[].w.unsafe_ptr()), dst, 0, rows,
        slot[].features, slot[].fits, _intercept(slot), False, _sparse(call)))


def _codes_query(slot: _SlotP, call: _CallP, dst: Int) raises:
    """The own binary / multiclass class-code query: int64 codes into `dst`."""
    var k = slot[].classes
    var driver = LinearSvcDriver(call[].route.entry.call)
    driver.qn().query(QN_NATIVE_BINARY if k == 2 else QN_NATIVE_MULTICLASS, QnQueryRequest(call[].x.data,
        Int(slot[].w.unsafe_ptr()), dst, 0, call[].x.rows, slot[].features, 1 if k == 2 else k,
        _intercept(slot), False, _sparse(call)))


def _codes_into(slot: _SlotP, call: _CallP, dst: Int) raises:
    """LinearSVC class codes (int32) of each row: the own binary / multiclass
    query (int64 codes), one parallel cast."""
    var rows = call[].x.rows
    if rows == 0:
        return
    var codes = List[Int64](length=rows, fill=0)
    _codes_query(slot, call, Int(codes.unsafe_ptr()))
    var source = _I64P(unsafe_from_address=Int(codes.unsafe_ptr()))
    var target = _I32P(unsafe_from_address=dst)

    def cast(row: Int) {imm source, imm target}:
        target[unsafe_offset=row] = Int32(source[unsafe_offset=row])

    host_items(cast, rows, rows)
    _ = codes^


def _predict(slot: _SlotP, call: _CallP) raises:
    _query(slot, call)
    var rows = call[].x.rows
    if _kind(slot) == LINEAR_SVM_MEMBER_SVR:
        _dense(call[].dst, "the prediction buffer", _name(slot))
        if call[].dst.rows != rows or call[].dst.cols != 1:
            raise Error("ValueError: the prediction buffer holds one value per row of X")
        _decision_into(slot, call, call[].dst.data)
        return
    if (call[].dst.dtype == MEMBER_I64 and call[].dst.dense_host(MEMBER_I64) and call[].dst.cols == 1
            and call[].dst.rows == rows):
        # The public door's int64 code store (lane typed-core-L2, wave 4): the
        # query writes it directly, as the door's own query did (no cast).
        if rows > 0:
            _codes_query(slot, call, call[].dst.data)
        return
    _codes_view(call[].dst, rows, "the prediction buffer", _name(slot))
    _codes_into(slot, call, call[].dst.data)


def _decision(slot: _SlotP, call: _CallP) raises:
    if _kind(slot) == LINEAR_SVM_MEMBER_SVR:
        member_unsupported(_name(slot), MEMBER_OP_DECISION)
    _query(slot, call)
    _dense(call[].dst, "the decision buffer", _name(slot))
    if call[].dst.rows != call[].x.rows or call[].dst.cols != slot[].fits:
        raise Error("ValueError: the decision buffer holds " + String(slot[].fits) + " values per row of X")
    _decision_into(slot, call, call[].dst.data)


def _score(slot: _SlotP, call: _CallP) raises:
    var estimator = _name(slot)
    _query(slot, call)
    var weights = member_score_weights(call, estimator)
    var rows = call[].x.rows
    # one length rule for both kinds, before y's form is read (was the SVR's only: a classifier's y one row short
    # reached _codes_view's member-ABI TypeError; box run 0090, parity_a tail row 16)
    if call[].y.cols != 1 or call[].y.rows != rows:
        raise Error("ValueError: y must be 1-D with one entry per row of X")
    if _kind(slot) == LINEAR_SVM_MEMBER_SVR:
        _dense(call[].y, "y", estimator)
        var prediction = List[Float32](length=max(rows, 1), fill=0.0)
        _decision_into(slot, call, Int(prediction.unsafe_ptr()))
        # the library's one R^2 body, float64 (metricsfn/member_score.mojo)
        call[].value = seam_score_r2_weighted(call[].y.data, Int(prediction.unsafe_ptr()), rows, 1, weights)
        _ = len(prediction)  # read through its address above
        return
    _codes_view(call[].y, rows, "y", estimator)
    if rows == 0:
        raise Error("ValueError: Found array with 0 sample(s) while a minimum of 1 is required.")
    var predicted = List[Int32](length=rows, fill=0)
    _codes_into(slot, call, Int(predicted.unsafe_ptr()))
    if weights != 0:
        call[].value = seam_score_accuracy_weighted(call[].y.data, Int(predicted.unsafe_ptr()), rows, slot[].classes, weights)
    else:
        call[].value = seam_score_accuracy(call[].y.data, Int(predicted.unsafe_ptr()), rows)
    _ = len(predicted)  # read through its address above


def _export(slot: _SlotP, call: _CallP) raises:
    """A view of one fitted block, owned by the slot until its next fit,
    import or free."""
    if not slot[].fitted:
        _not_fitted(_name(slot))
    var block = call[].block
    var count = 5 + history_walk_count(slot[].history)  # a kept history is the walk's last block (lane w530-t11)
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= count:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(slot) + " member state has " + String(count) + " fitted blocks")
        if block == 0:
            block = MEMBER_BLOCK_COEF
        elif block == 1:
            block = MEMBER_BLOCK_INTERCEPT
        elif block == 2:
            block = MEMBER_BLOCK_SCALARS
        elif block == 3:
            block = LINEAR_SVM_BLOCK_INFO
        elif block == 4:
            block = LINEAR_SVM_BLOCK_W
        else:
            block = MEMBER_BLOCK_HISTORY
    var fits = slot[].fits
    if block == MEMBER_BLOCK_HISTORY:
        history_export(slot[].history, call)  # store_history's rows; rows 0 without it (history_ None)
        call[].out_cols = count
        call[].classes = slot[].classes
        return
    if block == MEMBER_BLOCK_COEF:
        call[].dst = MemberMatrix(Int(slot[].coef.unsafe_ptr()), fits, slot[].features)
    elif block == MEMBER_BLOCK_INTERCEPT:
        call[].dst = MemberMatrix(Int(slot[].intercept.unsafe_ptr()), 1, fits)
    elif block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, 1, MEMBER_F64)
    elif block == LINEAR_SVM_BLOCK_INFO:
        call[].dst = MemberMatrix(Int(slot[].info.unsafe_ptr()), fits, 2, MEMBER_F64)
    elif block == LINEAR_SVM_BLOCK_W:
        call[].dst = MemberMatrix(Int(slot[].w.unsafe_ptr()), slot[].features + Int(_intercept(slot)), fits)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(slot) + " member state holds no fitted block " + String(block))
    call[].block = block
    call[].out_cols = count
    call[].classes = slot[].classes


def _import(slot: _SlotP, call: _CallP) raises:
    """W (width x fits), SCALARS [n_iter] and INFO (fits x 2), then DONE
    (with `call.classes` for LinearSVC). The walk's first block (coef_)
    forgets a history; a saved one comes last (MEMBER_BLOCK_HISTORY)."""
    var estimator = _name(slot)
    var width_extra = Int(_intercept(slot))
    if call[].block == MEMBER_BLOCK_HISTORY:
        history_import(slot[].history, call)
    elif call[].block == LINEAR_SVM_BLOCK_W:
        _dense(call[].x, "the W block", estimator)
        var count = call[].x.rows * call[].x.cols
        if call[].x.rows <= width_extra or call[].x.cols < 1:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + estimator + " W block is (features + fit_intercept) x fits float32 words")
        slot[].fitted = False
        slot[].w = List[Float32](length=count, fill=0.0)
        unsafe_memcpy(dest=slot[].w.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
        slot[].features = call[].x.rows - width_extra
        slot[].fits = call[].x.cols
    elif call[].block == MEMBER_BLOCK_SCALARS:
        if not call[].x.dense_host(MEMBER_F64) or call[].x.rows * call[].x.cols != 1:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + estimator + " scalars block is 1 host float64 word [n_iter]")
        slot[].fitted = False
        slot[].scalars = List[Float64](length=1, fill=0.0)
        unsafe_memcpy(dest=slot[].scalars.unsafe_ptr(), src=_F64P(unsafe_from_address=call[].x.data), count=1)
    elif call[].block == LINEAR_SVM_BLOCK_INFO:
        if not call[].x.dense_host(MEMBER_F64) or call[].x.cols != 2:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + estimator + " info block is fits x 2 host float64 words")
        var count = call[].x.rows * 2
        slot[].fitted = False
        slot[].info = List[Float64](length=count, fill=0.0)
        unsafe_memcpy(dest=slot[].info.unsafe_ptr(), src=_F64P(unsafe_from_address=call[].x.data), count=count)
    elif call[].block == MEMBER_BLOCK_COEF or call[].block == MEMBER_BLOCK_INTERCEPT:
        # DERIVED (lane SFIX-RESTORE): the SAVE walk exports coef_ and intercept_ (indices 0, 1) for the adapters
        # that read them by index, but they are `_from_w`'s split of the W block, rebuilt at completion; accepted
        # and not read (before, the walk's restore refused them: "imports no fitted block 1 / 2")
        slot[].fitted = False
        if call[].block == MEMBER_BLOCK_COEF:
            slot[].history.clear()  # the walk's first block: a model saved without a history keeps none
    elif call[].block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member imports no fitted block " + String(call[].block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].w) == 0 or len(slot[].scalars) != 1 or len(slot[].info) != 2 * slot[].fits:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + estimator + " state needs its W, scalars and info blocks")
    if _kind(slot) == LINEAR_SVM_MEMBER_SVR:
        if slot[].fits != 1:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted LinearSVR state has one machine")
        slot[].classes = 0
    else:
        var classes = call[].classes
        if classes < 2 or (1 if classes == 2 else classes) != slot[].fits:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted LinearSVC state needs its class count (one machine for two "
                + "classes, else one per class)")
        slot[].classes = classes
    _from_w(slot)
    slot[].fitted = True


def _linear_svm_member(operation: Int, address: Int) raises -> Int:
    var call = _CallP(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        # (lane w1090) a fit that reads X in a slot reads y there too: LinearSVR's targets, and LinearSVC's class codes, of
        # which the one-vs-rest entry makes each machine's labels on the device
        var fold = _fold_bits(call)
        # (lane w1448) KIND-EXACT, of a live state on a GPU route: several members in one request (glm/qn_members_run.mojo),
        # where the route's image serves it, as LogisticRegression says it
        if call[].state != 0 and call[].route.device == DEVICE_GPU and QnNativeDriver(call[].route.entry.call).members():
            call[].reads |= MEMBER_READS_MEMBERS
        # (lane w1090c) and its sample weights: the QN entries read their word where they read the weights' address
        return _capabilities_of(call) | fold | ((MEMBER_DEVICE_Y_FIT | MEMBER_DEVICE_W_FIT)
                                                if (fold & MEMBER_DEVICE_X_FIT) != 0 else 0)
    if operation == MEMBER_OP_NEW:
        return _new(call)
    return _rest(operation, call)


def _fold_bits(call: _CallP) -> Int:
    """MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE (lane vdf-scope-linear) on a GPU
    route whose image ships the x_prep family store: the LinearSVC entry's
    one-vs-rest fit and its QN operations upload X through THE FOLD X WORD
    (glm/estimator.mojo `fold_x_fill`); `_fold_op`. Every kind."""
    if call[].route.device == DEVICE_GPU and member_fold_store_ready(call):
        # THE DEVICE HAND-OFF (lane w29-device-io): the same entries read a hand-off X at FIT, PREDICT, DECISION and
        # SCORE (`_rest`: core/member_device_io.mojo `member_handoff_enter`), and leave LinearSVR's predictions and
        # LinearSVC's decisions in a hand-off dst (lane w1041)
        return (MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE | MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_X_PREDICT
                | MEMBER_DEVICE_DST_PREDICT)
    return 0


def _capabilities_of(call: _CallP) raises -> Int:
    if call[].state == 0:
        # Without a state the NEW words name the kind when given.
        if call[].params and call[].param_count >= LINEAR_SVM_MEMBER_PARAMS:
            return _capabilities(Int(_F64P(unsafe_from_address=call[].params)[unsafe_offset=0]))
        return _capabilities(-1)
    var asked = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
    # (LinearSVC's predict is the sign, or the first largest, of decision_function's words: `_codes_query`)
    return _capabilities(_kind(asked)) | (MEMBER_CODES_OF_DECISION if _kind(asked) == LINEAR_SVM_MEMBER_SVC else 0)


def _new(call: _CallP) raises -> Int:
    if not call[].params or call[].param_count < 1:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a linear SVM member takes its kind as parameter word 0")
    var words = _F64P(unsafe_from_address=call[].params)
    var kind = Int(words[unsafe_offset=0])
    if Float64(kind) != words[unsafe_offset=0] or kind < 0 or kind > LINEAR_SVM_MEMBER_SVR:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown linear SVM member kind")
    # eleven words; LinearSVC: and a class-weight tail (lane mf-adm3)
    var count = call[].param_count
    if count != LINEAR_SVM_MEMBER_PARAMS and (kind != LINEAR_SVM_MEMBER_SVC
            or count < LINEAR_SVM_MEMBER_PARAMS + MEMBER_CW_HEAD):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a linear SVM member takes " + String(LINEAR_SVM_MEMBER_PARAMS) + " parameters")
    var params = List[Float64](length=count, fill=0.0)
    unsafe_memcpy(dest=params.unsafe_ptr(), src=words, count=count)
    call[].state = _mint(params^)
    return 0


def _rest(operation: Int, call: _CallP) raises -> Int:
    if operation == MEMBER_OP_FREE:
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        # With a state the state answers; without one the NEW words (the
        # kind) and the caller's class count do.
        var asked_kind = -1
        var classes = 0
        if call[].state != 0:
            var held = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
            asked_kind = _kind(held)
            classes = held[].classes
        elif call[].params and call[].param_count >= 1:
            asked_kind = Int(_F64P(unsafe_from_address=call[].params)[unsafe_offset=0])
            classes = call[].classes
        var op = call[].flags
        if op != MEMBER_OP_PREDICT and not (op == MEMBER_OP_DECISION and asked_kind != LINEAR_SVM_MEMBER_SVR):
            # An operation the kind lacks is refused, never sized.
            member_unsupported("a linear SVM member", op)
        call[].out_cols = 1
        call[].classes = 0
        # LinearSVR's predict and every decision: float32; LinearSVC's
        # predict: int32 codes.
        call[].out_dtype = MEMBER_F32
        if op == MEMBER_OP_PREDICT and asked_kind == LINEAR_SVM_MEMBER_SVC:
            call[].out_dtype = MEMBER_I32
        elif op == MEMBER_OP_PREDICT and asked_kind < 0:
            call[].out_dtype = MEMBER_DTYPE_UNSAID  # the kind decides (codes or values)
        if asked_kind == LINEAR_SVM_MEMBER_SVC:
            call[].classes = classes
            if op == MEMBER_OP_DECISION:
                call[].out_cols = max(1, 1 if classes == 2 else classes)
        return 0
    var slot = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
    if member_is_handoff(call[].x) and (operation == MEMBER_OP_FIT or operation == MEMBER_OP_PREDICT
                                        or operation == MEMBER_OP_DECISION or operation == MEMBER_OP_SCORE):
        # THE DEVICE HAND-OFF (lane w29-device-io): the slot's fold word, read by the entries `_fold_op` feeds
        var saved = member_handoff_enter(call, _name(slot))
        try:
            _op(slot, call, operation)
        finally:
            saved.restore(call)
        return 0
    if (call[].row_index.rows > 0 and call[].column_index.rows == 0 and call[].route.device == DEVICE_GPU
            and (operation == MEMBER_OP_FIT or operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_DECISION
                 or operation == MEMBER_OP_SCORE)):
        _fold_op(slot, call, operation)
        return 0
    _op(slot, call, operation)
    return 0


def _fold_op(slot: _SlotP, call: _CallP, operation: Int) raises:
    """An operation over the rows `call.row_index` of the WHOLE host X
    (lane vdf-scope-linear; core/member_fold_x.mojo): X resident in the
    caller's scope, the fold's rows taken on the device and read by the
    entry (THE FOLD X WORD); y (codes or targets) and the weights are the
    base's columns taken bitwise through the index on the host. Views
    restored before this returns or raises."""
    var estimator = _name(slot)
    var x = call[].x
    var y = call[].y
    var weights = call[].weights
    var index = call[].row_index
    var fold = MemberFoldX()
    var host_y = List[Int64]()
    var host_w = List[Float32]()
    var failure = String("")
    try:
        member_fold_x_open(call, fold, estimator)
        call[].x = MemberMatrix(fold.word(), fold.rows, fold.cols)
        if (operation == MEMBER_OP_FIT or operation == MEMBER_OP_SCORE) and y.rows > 0:
            if y.rows != x.rows or y.cols != 1 or y.home != 0 or y.offset != 0 or y.stride != y.cols:
                raise Error("ValueError: X and y have different numbers of rows")
            host_y = List[Int64](length=fold.rows, fill=0)  # 8 bytes a row: room for every dtype
            member_fold_take_view(y, fold.index, fold.rows, Int(host_y.unsafe_ptr()))
            call[].y = MemberMatrix(Int(host_y.unsafe_ptr()), fold.rows, 1, y.dtype)
        if weights.rows > 0:
            member_weight_rows(weights, x.rows, estimator)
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
    member_fold_x_finish(fold, estimator, failure^)
    _ = host_y^
    _ = host_w^


def _op(slot: _SlotP, call: _CallP, operation: Int) raises:
    if operation == MEMBER_OP_FIT and (call[].flags & MEMBER_FIT_MEMBERS) != 0:  # (one bit test a fit; 0 of every lone fit)
        qn_fit_members[_Gathered](call)
    elif operation == MEMBER_OP_FIT:
        _fit(slot, call)
    elif operation == MEMBER_OP_PREDICT:
        _predict(slot, call)
    elif operation == MEMBER_OP_DECISION:
        _decision(slot, call)
    elif operation == MEMBER_OP_SCORE:
        _score(slot, call)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_name(slot), operation)


def linear_svm_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of LinearSVC / LinearSVR (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var given = member_call_at(address)
        var left = MemberHandedDst(given, operation)
        var word = 0
        try:
            if left.given:
                var held = _STORE.state(given[].state)
                left.refuse(_name(held), operation == MEMBER_OP_PREDICT and _kind(held) != LINEAR_SVM_MEMBER_SVR)
                left.open_slot(given)
            word = _linear_svm_member(operation, address)
        finally:
            left.close(given)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
