# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The LinearSvm family as MEMBERS (core/member_abi.mojo, schema v2):
LinearSVC and LinearSVR.

One entry, `linear_svm_member_v2`, published by each estimators image
(`linear_svm_member_publish`, beside the logistic member). It runs the
family's existing typed RUN (core/linear_svc_native_api.mojo
`LinearSvcDriver.fit` (one-vs-rest), the QN queries `QN_NATIVE_DECISION /
BINARY / MULTICLASS`, core/qn_single_fit.mojo `QnSingleFitPlan.run` for
LinearSVR) through the entries of the `DeviceRoute` the estimators' own doors
resolve (bindings/linear_svc_boundary_unpack.mojo `linear_svc_route`):
`entry` the `linear_svc_native_api_v1` driver of the estimator's device;
`flags` its LINEAR_SVC_ROUTE_* words (not read by the admission since lane
mf-lin6: the binary class-code query runs in every image); `fifth` the x_metrics program entry (the estimator's own score program, core/linear_score_run.mojo `member_r2_score`) of the route's tier and device
(LinearSVR score; without it score is not offered). No kernel is touched.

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

Views: X dense row-major host float32, BORROWED (never copied). LinearSVC:
y the caller's int32 class codes 0..classes-1 (rows x 1), `call.classes`
the class count (>= 2) at FIT and at IMPORT-done; PREDICT int32 codes
rows x 1 (or int64 codes rows x 1: the public door's code store, which its
label decode reads, so no cast; lane typed-core-L2, wave 4); DECISION float32
rows x T (T = 1 for two classes, else classes);
SCORE the mean accuracy (an exact count split over the host's workers).
LinearSVR: y host float32 rows x 1; PREDICT float32 rows x 1 (the decision
query); SCORE R^2 of that prediction on the route's fifth entry
(unweighted). Sample weights: host float32 rows x 1, both kinds. A
device-home view, a row or column index and a nonzero `fit_output` are
refused in words; a weighted score is refused in words.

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
from core.host_finite_scan import host_all_finite_f32
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from glm.linear_svc_native_api import LinearSvcDriver, LinearSvcOptions, LinearSvcFitRequest, LinearSvcFitPlan, linear_svc_pack
from glm.logistic_native_api import QnFitRequest, QnQueryRequest, QN_NATIVE_DECISION, QN_NATIVE_BINARY, QN_NATIVE_MULTICLASS
from glm.qn_single_fit import QnSingleFitPlan
from core.device_route import DEVICE_GPU
from core.member_fold_x import MemberFoldX, member_fold_x_open, member_fold_x_close, member_fold_take_view, member_fold_store_ready
from core.member_abi import MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_X_PREDICT
from core.member_device_io import member_is_handoff, member_handoff_enter
from core.member_abi import (
    MEMBER_GIL_FREE,
    MemberCall, MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_DTYPE_UNSAID,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_DECISION,
    MEMBER_OP_SCORE, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT,
    MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_DECISION, MEMBER_CAN_SCORE, MEMBER_CAN_EXPORT,
    MEMBER_CAN_IMPORT, MEMBER_CAN_SAMPLE_WEIGHT, MEMBER_CAN_COEF, MEMBER_CAN_CLASSIFIER,
    MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE,
    MEMBER_BLOCK_COEF, MEMBER_BLOCK_INTERCEPT, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY,
    MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE, MEMBER_BLOCK_HISTORY,
    member_publish, member_call_from_spans, member_unsupported,
)
from core.fit_history import FitHistory
from core.member_history import fit_option, history_asked, history_export, history_import, history_walk_count
# lane w849: a penalized intercept's column, and the joint multi-class loss
from checks.numerics import ftz
from core.fold_x_word import fold_x_slot, fold_x_word
from core.member_fold_x import member_fold_store
from core.prep_entry_table import xp_transport_call
from core.transport_abi import XP_DEV_COLUMNS, XP_DEV_CREATE, XP_DEV_FREE, XP_DEV_PUT
from glm.impl.linear_model.qn import QN_LOSS_SVC_L1, QN_LOSS_CRAMMER_SINGER
from core.member_families import MEMBER_FAMILY_LINEAR_SVM
from core.member_class_weight import MEMBER_CW_HEAD, MEMBER_CW_NONE, member_cw_mode, member_cw_rows, member_cw_given_f64
from glm.linear_score_run import member_r2_score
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


def _capabilities(kind: Int, scored: Bool) -> Int:
    """The bits `kind` honors (kind -1: the family's union); `scored`: the
    route holds the R^2 entry LinearSVR's score reads."""
    # MEMBER_GIL_FREE, every kind (THE GIL RULE; fx-gil-RESULT.md, round 4):
    # every operation is calls of the route's LinearSVC entry (the QN
    # operations and the one-vs-rest fit, into a state this call owns) on
    # per-call buffers, and for LinearSVR's score the metrics R^2 entry. The
    # entry touches no CPython or GIL and reaches only its locked process
    # context; the store has its own lock.
    var bits = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT
        | MEMBER_CAN_SAMPLE_WEIGHT | MEMBER_CAN_COEF | MEMBER_GIL_FREE)
    if kind != LINEAR_SVM_MEMBER_SVR:
        bits |= MEMBER_CAN_DECISION | MEMBER_CAN_CLASSIFIER | MEMBER_CAN_SCORE
    elif scored:
        bits |= MEMBER_CAN_SCORE
    return bits


def _dense(view: MemberMatrix, what: String, estimator: String) raises:
    if not view.dense_host(MEMBER_F32):
        raise Error("TypeError: a " + estimator + " member reads " + what + " as a dense host float32 view")


def _whole(call: _CallP, estimator: String) raises:
    if call[].row_index.rows > 0 or call[].column_index.rows > 0:
        raise Error("TypeError: a " + estimator + " member reads whole host views (no row or column index)")


def _codes_view(view: MemberMatrix, rows: Int, what: String, estimator: String) raises:
    if not view.dense_host(MEMBER_I32) or view.cols != 1 or view.rows != rows:
        raise Error("TypeError: a " + estimator + " member reads " + what
            + " as int32 class codes, one per row of X (a dense host view)")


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
        var value = source[row + fits * column]
        if column < features:
            coef[row * features + column] = value
        elif intercept:
            bias[row] = value

    host_parallelize(unpack, fits * width)


def _bias_value(slot: _SlotP, call: _CallP) -> Float32:
    """The value of the column a penalized intercept is the weight of: scikit-learn's and liblinear's intercept_scaling,
    1 by default (0, None: no penalty); cuML's penalized_intercept over it where given (0 False: no penalty; 1 True: a
    column of ones where intercept_scaling is None; 2 None). 0: the intercept is not penalized. Once per fit."""
    var asked = fit_option(call, _FIT_OPTION_PENALIZED)
    if not _intercept(slot) or asked == 0.0:
        return Float32(0.0)
    var scaling = Float32(fit_option(call, _FIT_OPTION_INTERCEPT_SCALING))
    return scaling if scaling > Float32(0.0) or asked == 2.0 else Float32(1.0)


def _device_with_bias(call: _CallP, bias: Float32) raises -> Int:
    """`_with_bias` of an X resident in a device slot (a fold's or a hand-off's): a new slot of rows x (cols + 1) words,
    X's columns gathered into it on the device and the bias column put beside them; only that column crosses the bus. The
    caller frees the slot. Once per such fit."""
    var store = member_fold_store(call)
    var rows = call[].x.rows
    var cols = call[].x.cols
    var wide = xp_transport_call(store, XP_DEV_CREATE, List[Int](), [rows * (cols + 1)])
    var ones = -1
    try:
        var names = List[Int32](capacity=cols)
        for j in range(cols):  # small-loop(the columns' numbers)
            names.append(Int32(j))
        var from_x: List[Int] = [Int(names.unsafe_ptr())]
        _ = xp_transport_call(store, XP_DEV_COLUMNS, from_x,
            [fold_x_slot(call[].x.data), rows, cols, cols, wide, cols + 1, 0, 0, 0])
        var column = List[Float32](length=rows, fill=bias)
        var from_host: List[Int] = [Int(column.unsafe_ptr())]
        ones = xp_transport_call(store, XP_DEV_PUT, from_host, [rows])
        _ = len(column)
        _ = xp_transport_call(store, XP_DEV_COLUMNS, from_x, [ones, rows, 1, 1, wide, cols + 1, cols, 0, 0])
        _ = len(names)  # read through its address by both gathers
    except error:
        if ones >= 0:
            _ = xp_transport_call(store, XP_DEV_FREE, List[Int](), [ones])
        _ = xp_transport_call(store, XP_DEV_FREE, List[Int](), [wide])
        raise error^
    _ = xp_transport_call(store, XP_DEV_FREE, List[Int](), [ones])
    return wide


def _with_bias(call: _CallP, bias: Float32) raises -> List[Float32]:
    """X with one column more, every word of it `bias` (lane w849: the penalized intercept is that column's weight times
    `bias`, on both columns' solvers alike, and no kernel changes). A copy of X, once per such fit, its rows split over
    the host's cores (an X resident on a device: `_device_with_bias`)."""
    var rows = call[].x.rows
    var cols = call[].x.cols
    var wide = List[Float32](unsafe_uninit_length=rows * (cols + 1))
    var source = _F32P(unsafe_from_address=call[].x.data)
    var target = _F32P(unsafe_from_address=Int(wide.unsafe_ptr()))
    var tasks = max(host_predict_task_count_work(rows, rows * cols), 1)
    var chunk = host_predict_chunk(rows, tasks)

    def copy(task: Int) {imm source, imm target, imm rows, imm cols, imm chunk, imm bias}:
        for row in range(task * chunk, min(task * chunk + chunk, rows)):  # native data loop (this task's rows)
            unsafe_memcpy(dest=target + row * (cols + 1), src=source + row * cols, count=cols)
            target[row * (cols + 1) + cols] = bias

    host_parallelize(copy, tasks)
    return wide^


def _fit_joint(slot: _SlotP, call: _CallP, driver: LinearSvcDriver, x: Int, cols: Int, intercept: Bool, sw: Int, k: Int,
               history: Int) raises:
    """LinearSVC(multi_class='crammer_singer') of three classes or more (lane w849): ONE solve of the joint hinge over
    every class's weights (glm/impl/linear_model/qn.mojo QN_LOSS_CRAMMER_SINGER; liblinear's MCSVM_CS, which reads
    neither the loss nor the penalty's name). `x` is rows x cols, the bias column included. The solver's weights are the
    `_w` words as they stand."""
    var p = slot[].params.copy()
    var rows = call[].x.rows
    var codes = _I32P(unsafe_from_address=call[].y.data)
    var labels = List[Float32](length=rows, fill=0.0)
    var target = _F32P(unsafe_from_address=Int(labels.unsafe_ptr()))

    def encode(row: Int) {imm codes, imm target}:
        target[row] = Float32(codes[row])

    host_parallelize(encode, rows)
    var w = List[Float32](length=k * (cols + Int(intercept)), fill=0.0)
    var plan = QnSingleFitPlan()
    plan.run(driver.qn(), QnFitRequest(x, Int(labels.unsafe_ptr()), Int(w.unsafe_ptr()), 0, sw, 0, rows, cols, k,
        Int(p[2]), Int(p[3]), Int(p[4]), intercept, p[5] != 0.0, QN_LOSS_CRAMMER_SINGER, 0.0, p[7] + p[8], p[9],
        0.1 * p[9], 0.0, False, history))
    _ = len(labels)  # read by the fit through its address
    slot[].info = List[Float64](length=2 * k, fill=0.0)
    for fit in range(k):  # driver-loop: over the classes' two metadata words (one solve's)
        slot[].info[2 * fit] = plan.objective()
        slot[].info[2 * fit + 1] = Float64(plan.retcode())
    slot[].scalars = [Float64(plan.iterations)]
    slot[].w = w^


def _fit(slot: _SlotP, call: _CallP) raises:
    """The own fit, with the bias column of a penalized intercept beside an X resident on a device for its time."""
    var bias = _bias_value(slot, call)
    if bias == Float32(0.0) or call[].x.data >= 0:
        _fit_rows(slot, call, bias, 0)
        return
    var wide = _device_with_bias(call, bias)
    var failure = String("")
    try:
        _fit_rows(slot, call, bias, fold_x_word(wide))
    except error:
        failure = String(error)
    _ = xp_transport_call(member_fold_store(call), XP_DEV_FREE, List[Int](), [wide])
    if failure.byte_length() > 0:
        raise Error(failure)


def _fit_rows(slot: _SlotP, call: _CallP, bias: Float32, resident: Int) raises:
    """The own fit's request words over the borrowed design. `bias`: `_bias_value`; `resident`: the word of X with its
    bias column on the device (0: a host X, widened here where the intercept is penalized)."""
    var estimator = _name(slot)
    _whole(call, estimator)
    if call[].fit_output != 0:
        member_unsupported(estimator, call[].fit_output)
    _dense(call[].x, "X", estimator)
    var rows = call[].x.rows
    var cols = call[].x.cols
    var sw = 0
    if call[].weights.rows > 0:
        _dense(call[].weights, "sample_weight", estimator)
        if call[].weights.rows != rows or call[].weights.cols != 1:
            raise Error("ValueError: sample_weight and X have different numbers of rows")
        sw = call[].weights.data
    var p = slot[].params.copy()
    var intercept = p[1] != 0.0
    var width = cols + Int(intercept)
    # a penalized intercept (lane w849) is the weight of one column more: the solver then fits `solved` columns and no
    # intercept of its own, and its last weight times `bias` is the intercept. One compare for every other fit
    var x = call[].x.data
    var solved = cols
    var own = intercept
    var wide = List[Float32]()
    if bias != Float32(0.0):
        if resident != 0:
            x = resident
        else:
            wide = _with_bias(call, bias)
            x = Int(wide.unsafe_ptr())
        solved = cols + 1
        own = False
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
        var request = QnFitRequest(x, call[].y.data, Int(w.unsafe_ptr()), 0, sw, 0, rows, solved, 1,
            Int(p[2]), Int(p[3]), Int(p[4]), own, p[5] != 0.0, Int(p[6]), p[7], p[8], p[9], 0.1 * p[9], p[10],
            False, history)
        var plan = QnSingleFitPlan()
        plan.run(driver.qn(), request^)
        _ = len(wide)  # read by the fit through `x`
        if solved != cols:
            w[cols] = ftz(w[cols] * bias)
        slot[].scalars = [Float64(plan.iterations)]
        slot[].info = [plan.objective(), Float64(plan.retcode())]
        slot[].w = w^
        slot[].features = cols
        slot[].fits = 1
        _from_w(slot)
        slot[].fitted = True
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
    if given != 0 or member_cw_mode(p, LINEAR_SVM_MEMBER_PARAMS) != MEMBER_CW_NONE:
        sw = member_cw_rows(p, LINEAR_SVM_MEMBER_PARAMS, call[].y.data, MEMBER_I32, rows, k, sw,
            "class_weight contains labels absent from y", class_rows, given)
    _ = len(given_held)  # the widened words `given` points at, read by the rows step above
    # The original OVR selection: binary fits class 1 once.
    var first = 1 if k == 2 else 0
    var fits = 1 if k == 2 else k
    if fit_option(call, _FIT_OPTION_CRAMMER) != 0.0:
        if k > 2:
            _fit_joint(slot, call, driver, x, solved, own, sw, k, history)
            if history != 0:
                slot[].history.end_group()
                slot[].history.finish_groups(0)
            _ = len(wide)  # read by the fit through `x`
            _ = class_rows^
            for fit in range(k if solved != cols else 0):  # driver-loop: over the classes' intercepts
                slot[].w[fit + k * cols] = ftz(slot[].w[fit + k * cols] * bias)
            slot[].features = cols
            slot[].fits = k
            slot[].classes = k
            _from_w(slot)
            slot[].fitted = True
            return
        # two classes: the joint problem's weights are opposite, w1 = -w0 = v / 2 (its objective |v|^2 / 4 + C times the
        # hinge of v x), and scikit-learn returns their difference v: the hinge fit with half the penalty
        p[6] = Float64(QN_LOSS_SVC_L1)
        p[8] = 0.5 * (p[7] + p[8])
        p[7] = 0.0
    var options = LinearSvcOptions(rows, solved, first, fits, Int(p[2]), Int(p[3]), Int(p[4]), own,
        p[5] != 0.0, Int(p[6]), p[7], p[8], p[9], 0.1 * p[9])
    var plan = LinearSvcFitPlan(fits, width)
    plan.storage[0].prepare_info(fits)
    plan.storage[0].history = history  # store_history: each machine's solver rows, then its group (lane w530-t11)
    driver.fit(LinearSvcFitRequest(x, call[].y.data, sw, options^), plan)
    _ = len(wide)  # read by the fit through `x`
    for fit in range(fits if solved != cols else 0):  # driver-loop: over the fitted machines' intercepts
        plan.storage[0].coefficients[fit * width + cols] = ftz(plan.storage[0].coefficients[fit * width + cols] * bias)
    if history != 0:
        slot[].history.finish_groups(first)  # the class column: the classes_ index each machine separates
    _ = class_rows^  # the row weights the fit read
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
    _ = plan^
    slot[].fitted = True


def _query(slot: _SlotP, call: _CallP) raises:
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error("NotFittedError: this " + estimator + " member is not fitted yet")
    _whole(call, estimator)
    _dense(call[].x, "X", estimator)
    if call[].x.cols != slot[].features:
        raise Error("mojolearn " + estimator + " feature count differs from fit")


def _decision_into(slot: _SlotP, call: _CallP, dst: Int) raises:
    """QN_NATIVE_DECISION: rows x fits float32 scores (the own decision query)."""
    var rows = call[].x.rows
    if rows == 0:
        return
    var driver = LinearSvcDriver(call[].route.entry.call)
    driver.qn().query(QN_NATIVE_DECISION, QnQueryRequest(call[].x.data, Int(slot[].w.unsafe_ptr()), dst, 0, rows,
        slot[].features, slot[].fits, _intercept(slot), False))


def _codes_query(slot: _SlotP, call: _CallP, dst: Int) raises:
    """The own binary / multiclass class-code query: int64 codes into `dst`."""
    var k = slot[].classes
    var driver = LinearSvcDriver(call[].route.entry.call)
    driver.qn().query(QN_NATIVE_BINARY if k == 2 else QN_NATIVE_MULTICLASS, QnQueryRequest(call[].x.data,
        Int(slot[].w.unsafe_ptr()), dst, 0, call[].x.rows, slot[].features, 1 if k == 2 else k,
        _intercept(slot), False))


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
        target[row] = Int32(source[row])

    host_parallelize(cast, rows)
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
    if call[].weights.rows > 0:
        raise Error("NotImplementedError: mojolearn: a weighted score of a " + estimator
            + " member is not published; the caller predicts and runs its own weighted metric")
    var rows = call[].x.rows
    # one length rule for both kinds, before y's form is read (was the SVR's only: a classifier's y one row short
    # reached _codes_view's member-ABI TypeError; box run 0090, parity_a tail row 16)
    if call[].y.cols != 1 or call[].y.rows != rows:
        raise Error("ValueError: y must be 1-D with one entry per row of X")
    if _kind(slot) == LINEAR_SVM_MEMBER_SVR:
        var route = call[].route
        _dense(call[].y, "y", estimator)
        if not route.has_fifth:
            raise Error("ImportError: mojolearn: the " + estimator + " member's score needs the metrics program entry on its route")
        var prediction = List[Float32](length=rows, fill=0.0)
        _decision_into(slot, call, Int(prediction.unsafe_ptr()))
        call[].value = member_r2_score(route.fifth, call[].y.data, Int(prediction.unsafe_ptr()), rows)
        _ = prediction^
        return
    _codes_view(call[].y, rows, "y", estimator)
    if rows == 0:
        raise Error("ValueError: Found array with 0 sample(s) while a minimum of 1 is required.")
    var predicted = List[Int32](length=rows, fill=0)
    _codes_into(slot, call, Int(predicted.unsafe_ptr()))
    # The exact count of equal codes (an integer, so the split cannot change it).
    var tasks = host_predict_task_count_work(rows, rows)
    var chunk = host_predict_chunk(rows, tasks)
    var counts = List[Int](length=tasks, fill=0)
    var hits = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(counts.unsafe_ptr()))
    var codes = _I32P(unsafe_from_address=Int(predicted.unsafe_ptr()))
    var truth = _I32P(unsafe_from_address=call[].y.data)

    def task(worker: Int) {imm hits, imm codes, imm truth, imm chunk, imm rows}:
        var begin = worker * chunk
        var end = min(begin + chunk, rows)
        var count = 0
        for r in range(begin, end):
            if truth[r] == codes[r]:
                count += 1
        hits[worker] = count

    host_parallelize(task, tasks)
    var total = 0
    for worker in range(tasks):  # driver-loop: over the workers' partial counts
        total += counts[worker]
    _ = predicted^
    call[].value = Float64(total) / Float64(rows)


def _export(slot: _SlotP, call: _CallP) raises:
    """A view of one fitted block, owned by the slot until its next fit,
    import or free."""
    if not slot[].fitted:
        raise Error("NotFittedError: this " + _name(slot) + " member is not fitted yet")
    var block = call[].block
    var count = 5 + history_walk_count(slot[].history)  # a kept history is the walk's last block (lane w530-t11)
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= count:
            raise Error("member ABI: a " + _name(slot) + " member state has " + String(count) + " fitted blocks")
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
        raise Error("member ABI: a " + _name(slot) + " member state holds no fitted block " + String(block))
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
            raise Error("member ABI: the " + estimator + " W block is (features + fit_intercept) x fits float32 words")
        slot[].fitted = False
        slot[].w = List[Float32](length=count, fill=0.0)
        unsafe_memcpy(dest=slot[].w.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
        slot[].features = call[].x.rows - width_extra
        slot[].fits = call[].x.cols
    elif call[].block == MEMBER_BLOCK_SCALARS:
        if not call[].x.dense_host(MEMBER_F64) or call[].x.rows * call[].x.cols != 1:
            raise Error("member ABI: the " + estimator + " scalars block is 1 host float64 word [n_iter]")
        slot[].fitted = False
        slot[].scalars = List[Float64](length=1, fill=0.0)
        unsafe_memcpy(dest=slot[].scalars.unsafe_ptr(), src=_F64P(unsafe_from_address=call[].x.data), count=1)
    elif call[].block == LINEAR_SVM_BLOCK_INFO:
        if not call[].x.dense_host(MEMBER_F64) or call[].x.cols != 2:
            raise Error("member ABI: the " + estimator + " info block is fits x 2 host float64 words")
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
        raise Error("member ABI: a " + estimator + " member imports no fitted block " + String(call[].block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].w) == 0 or len(slot[].scalars) != 1 or len(slot[].info) != 2 * slot[].fits:
        raise Error("member ABI: a fitted " + estimator + " state needs its W, scalars and info blocks")
    if _kind(slot) == LINEAR_SVM_MEMBER_SVR:
        if slot[].fits != 1:
            raise Error("member ABI: a fitted LinearSVR state has one machine")
        slot[].classes = 0
    else:
        var classes = call[].classes
        if classes < 2 or (1 if classes == 2 else classes) != slot[].fits:
            raise Error("member ABI: a fitted LinearSVC state needs its class count (one machine for two "
                + "classes, else one per class)")
        slot[].classes = classes
    _from_w(slot)
    slot[].fitted = True


def _linear_svm_member(operation: Int, address: Int) raises -> Int:
    var call = _CallP(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        return _capabilities_of(call) | _fold_bits(call)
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
        # SCORE (`_rest`: core/member_device_io.mojo `member_handoff_enter`)
        return MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE | MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_X_PREDICT
    return 0


def _capabilities_of(call: _CallP) raises -> Int:
    if call[].state == 0:
        # Without a state the NEW words name the kind when given.
        if call[].params and call[].param_count >= LINEAR_SVM_MEMBER_PARAMS:
            return _capabilities(Int(_F64P(unsafe_from_address=call[].params)[0]), call[].route.has_fifth)
        return _capabilities(-1, call[].route.has_fifth)
    var asked = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
    return _capabilities(_kind(asked), call[].route.has_fifth)


def _new(call: _CallP) raises -> Int:
    if not call[].params or call[].param_count < 1:
        raise Error("member ABI: a linear SVM member takes its kind as parameter word 0")
    var words = _F64P(unsafe_from_address=call[].params)
    var kind = Int(words[0])
    if Float64(kind) != words[0] or kind < 0 or kind > LINEAR_SVM_MEMBER_SVR:
        raise Error("member ABI: unknown linear SVM member kind")
    # eleven words; LinearSVC: and a class-weight tail (lane mf-adm3)
    var count = call[].param_count
    if count != LINEAR_SVM_MEMBER_PARAMS and (kind != LINEAR_SVM_MEMBER_SVC
            or count < LINEAR_SVM_MEMBER_PARAMS + MEMBER_CW_HEAD):
        raise Error("member ABI: a linear SVM member takes " + String(LINEAR_SVM_MEMBER_PARAMS) + " parameters")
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
            asked_kind = Int(_F64P(unsafe_from_address=call[].params)[0])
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
            _dense(weights, "sample_weight", estimator)
            if weights.rows != x.rows or weights.cols != 1:
                raise Error("ValueError: sample_weight and X have different numbers of rows")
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
    try:
        member_fold_x_close(fold)
    except close_error:
        if failure.byte_length() == 0:
            failure = "RuntimeError: a " + estimator + " member's fold slot was not freed: " + String(close_error)
    _ = host_y^
    _ = host_w^
    if failure.byte_length() > 0:
        raise Error(failure)


def _op(slot: _SlotP, call: _CallP, operation: Int) raises:
    if operation == MEMBER_OP_FIT:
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
        var word = _linear_svm_member(operation, member_call_from_spans(operation, aa, na, np, nf))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1


def linear_svm_member_publish(mode: Int, vendor: Int, publisher: Int) raises:
    """Publish this image's LinearSvm member entry. One line in the image's
    module initialization, after its operations table is published."""
    member_publish[MEMBER_FAMILY_LINEAR_SVM](mode, vendor, publisher, linear_svm_member_v2)
