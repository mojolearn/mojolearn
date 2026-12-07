# SPDX-License-Identifier: Apache-2.0
"""THE MULTI-GPU CLASSICAL DRIVERS' TYPED ENTRIES (lane P1a MULTI-GPU-CLASSICAL, 2026-12-07;
docs/plans/C_LIBRARY_PASS3_SPEC.md 5.4 and row P1a of 7.2): the 22 public functions of
`mojolearn.parallel_classical` (bindings/mojolearn/parallel_classical.py __all__) through the generic C function call
(core/function_call.mojo), reached through the route rows of core/function_rows_p1a.mojo. Python-free; no state of
its own.

WHAT MOVED HERE. The Python drivers were the doors bindings/parallel_public_native_door.mojo
(`parallel_public_operation`, `_cooperative_run`), bindings/kernel_methods_native_door.mojo (`_km_par_*`),
bindings/linalg_native_door.mojo (`_chol_par`), bindings/parallel_shard_native_door.mojo
(`_transform_rbf_sampler`) and bindings/parallel_forecast_native_door.mojo (`_fit_arima`, `_fit_hw`), over the
per-family plan rows of bindings/mojolearn/_parallel_plans_*.py. Their sequence is here, in their order and words:
the estimator's class (Python's first plan row's refusal), the selected devices (`devices` as a VALUE: an int list,
admitted by core/parallel_plan_run.mojo `plan_indices_admit` with the old pool's words, then the vendor's rule), the
driver's numeric-mode policy, the per-driver checks (`gram`, `kmeans`, `gmm_predict`, `posterior`, the kernel
methods' and Cholesky's own), then the plain owner of the estimator run with the thread's DEVICE PLAN bound
(core/device_plan.mojo `device_plan_enter` / `device_plan_exit`, in a `finally`). The split over the devices happens
inside the members' kernels, which read the plan at their family entry (`device_plan_current(<family setting>)`) and
open each rank's context on its device (core/neural_context.mojo `process_ctx`): the same partition, join order and
bits as the Python driver, whose owners read the same plan. ONE DSO: the C library binds the plan once (Python bound
it in each binding its owner reached, a plan being per DSO).

THE ESTIMATOR is a STATE HANDLE of this library (spec 3.3): a fit function FITS THAT STATE IN PLACE (Python returns
the same estimator, fitted: a C caller keeps its handle); a prediction function answers a RESULT this entry mints.
The member's own FIT / call admission runs as it does for `mojolearn_member_fit` / `_call_named`
(core/member_state_ops.mojo `member_state_fit`, core/member_host_door.mojo `member_host_apply`,
`member_host_call_result`): the plain method's words for X, y and the weights.

THE TWO TABLES
  mojolearn.parallel.classical.v1  `parallel_classical_fn_entry_v1`, the 19 drivers that take an estimator (PC_FN_*)
  mojolearn.parallel.resample.v1   `parallel_resample_fn_entry_v1`, bootstrap / permutation_test /
                                   monte_carlo_integrate: the resample function entry (resample/fn_entry.mojo
                                   `resample_fn_entry_v1`, its request words unchanged: this table's request is the
                                   resample request with the devices appended after it) run under the device plan,
                                   with the parallel driver's numeric-mode rule (identical only)

COLUMNS. The cooperative drivers (every function but fit_exponential_smoothing, fit_arima and transform_rbf_sampler)
are GPU only: Python's CPU-only install refuses them ("no CPU implementation of the cooperative multi-GPU driver ...",
core/parallel_plan_run.mojo `plan_vendor_admit`); their schema says `"devices": ["gpu"]`, so the CPU library refuses
them by the column rule (core/function_route.mojo `_column_refusal`) before this entry. The three shard drivers run on
both columns: on the CPU column (Python's CPU pool of logical workers) the plain owner runs ONCE over the whole input,
split over the host's cores by the member itself (the same bits: each output row of RBFSampler.transform and each
fitted series of ARIMA / ExponentialSmoothing is a function of its own row / series alone).

THE SHARD DRIVERS ON A GPU COLUMN.
  transform_rbf_sampler: blocks of `rows_per_shard` rows, block r on device devices[r mod k] (the Python pool's
    placement), each block's output rows written at its offset in input order (`shard_join_rows`). Each device runs a
    TWIN of the fitted state (core/member_host_door.mojo `member_host_clone` + core/member_host_params.mojo
    `member_host_carry_fit`: its fitted blocks copied once), so no device reads another device's resident weights
    (the Python workers each rebuilt the model from its state record, once per call). SERIAL over the blocks: the
    RBFSampler kind is not traced GIL-free (kernel_methods/kernel_approx_member.mojo capability mask: no
    MEMBER_GIL_FREE), so two of its states are not called on two threads at once (core/member_abi.mojo MEMBER_GIL_FREE).
  fit_arima / fit_exponential_smoothing: one device runs the plain fit under a one-device plan (root = that device);
    SEVERAL devices are refused in words (THE C LIMITATION, as core/member_host_surface.mojo
    `member_host_iforest_one_device` refuses IsolationForest's plan): the Python driver fits each shard of series in
    its own worker and places every fitted array at its series offset, and the forecasting members expose no merge of
    fitted shards through the C library yet.

CARE: once per call: the state lookup (one table read), the class compare, the named values the driver reads (a scan
of the state's few named values), the device list (k words), one plan bind and release, ONE member fit or call (the
twins' NEW + carry + FREE once per device per call for RBFSampler, model-sized). Nothing per row or element here: the
member's own RUN is parallel inside as its family is. State: none (no slot, no global): a CPU and a GPU library may
both compile this file.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_abi import (
    MemberCall, MemberMatrix, member_call, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_OP_FREE,
    MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA,
    MEMBER_OP_DECISION, MEMBER_OP_TRANSFORM, MEMBER_OP_PREDICT_STD, MEMBER_OP_SCORE_SAMPLES, MEMBER_CAN_CLASSIFIER,
)
from core.member_labels import MEMBER_CLASSES_LABELS
from core.member_state_table import MemberStatePtr, member_state_find
from core.member_state_ops import member_state_fit
from core.member_host_door import member_host_apply, member_host_call_result, member_host_clone, MemberNamed
from core.member_host_params import member_host_carry_fit
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_run import SchemaAttributeRead, schema_attribute_find, schema_attribute_read
from core.result_store import ResultArray
from core.fn_entry_kit import fields_mint, field_bytes
from core.device_plan import device_plan_enter, device_plan_exit, DEVICE_PLAN_WORKER, DEVICE_PLAN_CHOLESKY
from core.parallel_plan_run import PLAN_DEVICES_REFUSAL, PLAN_VENDOR_REFUSAL, plan_indices_admit, plan_mode_admitted
from core.mode_answer import MODE_FAMILY_LINALG, MODE_FAMILY_KERNEL, MODE_FAMILY_TSA
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from core.device_route import VENDOR_METAL
from resample.fn_entry import resample_fn_entry_v1, RS_FN_ADDRESSES, RS_FN_INTS, RS_FN_FLOATS

comptime PC_FN_ABI = "mojolearn.parallel.classical.v1"
comptime PC_FN_FIT_LOGISTIC = 0
comptime PC_FN_FIT_EXPONENTIAL_SMOOTHING = 1
comptime PC_FN_FIT_GRAM_ESTIMATOR = 2
comptime PC_FN_FIT_ARIMA = 3
comptime PC_FN_FIT_KMEANS = 4
comptime PC_FN_FIT_COORDINATE_DESCENT = 5
comptime PC_FN_FIT_SVM = 6
comptime PC_FN_PREDICT_SVM = 7
comptime PC_FN_FIT_GAUSSIAN_PROCESS = 8
comptime PC_FN_PREDICT_GAUSSIAN_PROCESS = 9
comptime PC_FN_FIT_DBSCAN = 10
comptime PC_FN_FIT_GAUSSIAN_MIXTURE = 11
comptime PC_FN_PREDICT_GAUSSIAN_MIXTURE = 12
comptime PC_FN_FIT_HDBSCAN = 13
comptime PC_FN_FIT_CHOLESKY = 14
comptime PC_FN_SOLVE_CHOLESKY = 15
comptime PC_FN_FIT_KERNEL_METHOD = 16
comptime PC_FN_APPLY_KERNEL_METHOD = 17
comptime PC_FN_TRANSFORM_RBF_SAMPLER = 18
comptime PC_FN_OPERATION_COUNT = 19
comptime PC_FN_ADDRESSES = 4
comptime PC_FN_INTS = 16
comptime PC_FN_FLOATS = 1
#: The operation list a later tool reads (code, public name, the float words' parameter).
comptime PC_FN_OPERATIONS = "0 fit_logistic -;1 fit_exponential_smoothing -;2 fit_gram_estimator -;3 fit_arima -;4 fit_kmeans -;5 fit_coordinate_descent -;6 fit_svm -;7 predict_svm -;8 fit_gaussian_process -;9 predict_gaussian_process -;10 fit_dbscan -;11 fit_gaussian_mixture -;12 predict_gaussian_mixture -;13 fit_hdbscan -;14 fit_cholesky -;15 solve_cholesky -;16 fit_kernel_method -;17 apply_kernel_method -;18 transform_rbf_sampler -"

comptime PR_FN_ABI = "mojolearn.parallel.resample.v1"
comptime PR_FN_BOOTSTRAP = 0
comptime PR_FN_PERMUTATION_TEST = 1
comptime PR_FN_MONTE_CARLO_INTEGRATE = 2
comptime PR_FN_OPERATION_COUNT = 3
#: The resample request (resample/fn_entry.mojo), then the devices: address RS_FN_ADDRESSES, its count at int
#: RS_FN_INTS, the numeric_mode word (its spelling code; read by nothing past the reader) at int RS_FN_INTS + 1.
comptime PR_FN_ADDRESSES = RS_FN_ADDRESSES + 1
comptime PR_FN_INTS = RS_FN_INTS + 2
comptime PR_FN_FLOATS = RS_FN_FLOATS
#: The address slot of the column's resample table (resample/fn_entry.mojo `_A_TABLE`: the route row's companion).
comptime PR_FN_TABLE_SLOT = 11
comptime PR_FN_OPERATIONS = "0 bootstrap confidence_level,q_or_prop;1 permutation_test -;2 monte_carlo_integrate -"

# ---- THE REQUEST of mojolearn.parallel.classical.v1 (core/schema/functions/parallel_classical.json)
# addresses: 0 X (A of fit_cholesky, B of solve_cholesky), 1 y, 2 sample_weight, 3 devices (float64 words)
comptime _A_X = 0
comptime _A_Y = 1
comptime _A_W = 2
comptime _A_DEV = 3
# ints: 0 X's rows, 1 X's columns, 2 B's rank (solve_cholesky), 3 y's rows, 4 y's columns (rank 2), 5 y's rank,
#   6 y's MEMBER dtype (taken as given), 7 sample_weight's length, 8 the device count, 9 the estimator's state handle,
#   10 the method's spelling code, 11 return_std (0 / 1), 12 rows_per_shard / series_per_shard
comptime _I_N = 0
comptime _I_D = 1
comptime _I_XRANK = 2
comptime _I_NY = 3
comptime _I_T = 4
comptime _I_YRANK = 5
comptime _I_YDTYPE = 6
comptime _I_NW = 7
comptime _I_NDEV = 8
comptime _I_HANDLE = 9
comptime _I_METHOD = 10
comptime _I_STD = 11
comptime _I_WIDTH = 12

comptime _IP = MutPointer[Int, MutUntrackedOrigin]
comptime _FP = MutPointer[Float64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]

#: the device families a cooperative driver's plan drives (the old worker's environment: every family but Cholesky,
#: bindings/parallel_plan_specs.mojo `par_spec_families`); the kernel methods and Cholesky add Cholesky's
#: (bindings/kernel_methods_native_door.mojo `_km_par_fit`, bindings/linalg_native_door.mojo `_chol_par`)
comptime _COOPERATIVE = DEVICE_PLAN_WORKER
comptime _DIRECT = DEVICE_PLAN_WORKER | DEVICE_PLAN_CHOLESKY


# ---- the shared steps


def _devices(address: Int, count: Int) raises -> List[Int]:
    """`devices` as typed indices: the reader lent the int list's float64 words (each an integral value: its
    `element_text` refused any other); at least one, none negative, none repeated, in the old pool's words
    (core/parallel_plan_run.mojo `plan_indices_admit`); then the installed vendor's rule (`plan_vendor_admit`: an
    Apple GPU has one device, 0). Once per call, k words."""
    var found = List[Int](capacity=max(count, 0))
    if address != 0:
        var words = _FP(unsafe_from_address=address)
        for k in range(count):  # small-loop(the selected device indices, once per call)
            var value = words[k]
            var index = Int(value)
            if Float64(index) != value:
                raise Error(PLAN_DEVICES_REFUSAL)
            found.append(index)
    plan_indices_admit(found)
    comptime if MEMBER_ROUTE_VENDOR == VENDOR_METAL:
        if len(found) != 1 or found[0] != 0:
            raise Error(PLAN_VENDOR_REFUSAL)
    return found^


def _plan_enter(devices: List[Int], families: Int) raises -> Bool:
    """Bind `devices` to the calling thread for `families` (core/device_plan.mojo); True when a plan was bound. The
    CPU column reads no plan (the host image read none): nothing bound there."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return False
    else:
        device_plan_enter(devices, families)
        return True


def _plan_exit(bound: Bool) raises:
    if bound:
        device_plan_exit()


def _state(handle: Int) raises -> MemberStatePtr:
    """The estimator's live state (a stale or made-up handle refused in the state table's words)."""
    return member_state_find(handle)


def _is(entry: MemberStatePtr, name: StaticString) -> Bool:
    return entry[].record.name == name


def _param(entry: MemberStatePtr, key: String) -> SchemaValue:
    """The state's value of parameter `key` (get_params()[key]: given, else its schema default; NONE when the state
    was not made by name or has no such parameter: Python's `fields.get(key)` of a field it never set). Model-sized
    scans, once per read."""
    ref record = entry[].record
    for k in range(len(record.keys)):  # small-loop(the state's named values)
        if record.keys[k] == key:
            return record.values[k].copy()
    if not record.named():
        return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    ref e = schema_estimator_ref(record.index)[]
    for j in range(len(e.params)):  # small-loop(the estimator's parameters)
        if e.params[j].name == key:
            return e.params[j].default_value.copy()
    return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))


def _identical_word(entry: MemberStatePtr, refusal: String) raises:
    """The drivers' `optional` mode policy (bindings/parallel_public_native_run.mojo `public_identical_admit` of the
    model's own word): absent, or exactly 'identical'."""
    var mode = _param(entry, "numeric_mode")
    if mode.kind == SCHEMA_VALUE_NONE:
        return
    if mode.kind != SCHEMA_VALUE_TEXT or mode.text != "identical":
        raise Error("ValueError: " + refusal)


def _identical_library(refusal: String) raises:
    """The `default` mode policy (fit_coordinate_descent): the process default, which is this library's mode."""
    comptime if MEMBER_ROUTE_MODE != 1:
        raise Error("ValueError: " + refusal)


def _answered_word(entry: MemberStatePtr, refusal: String, family: Int) raises:
    """The direct drivers' rule (bindings/parallel_plan_door.mojo `plan_require_identical`): absent, 'identical', or
    'fast' where the identical set answers it for the door `family` (core/mode_answer.mojo)."""
    var mode = _param(entry, "numeric_mode")
    if mode.kind == SCHEMA_VALUE_NONE:
        return
    if mode.kind != SCHEMA_VALUE_TEXT or not plan_mode_admitted(mode.text, family):
        raise Error("ValueError: " + refusal)


def _x(a: _IP, q: _IP) -> MemberMatrix:
    """X (or A / B) as the call cast it: float32, row-major; a 1-D B is one column."""
    if a[_A_X] == 0:
        return MemberMatrix()
    var cols = q[_I_D] if q[_I_XRANK] != 1 else 1
    return MemberMatrix(a[_A_X], q[_I_N], cols, MEMBER_F32)


def _y(a: _IP, q: _IP) -> MemberMatrix:
    """y as the caller gave it (its MEMBER dtype word; the member casts a float64 or column-major one once and encodes
    labels): a vector is one column, a matrix its columns. Not given: none."""
    if a[_A_Y] == 0:
        return MemberMatrix()
    var cols = q[_I_T] if q[_I_YRANK] == 2 else 1
    return MemberMatrix(a[_A_Y], q[_I_NY], cols, q[_I_YDTYPE])


def _series(a: _IP, q: _IP) -> MemberMatrix:
    """ARIMA's y series-major (core/core_verify.mojo's forecaster form): a matrix is (n_series, n_obs); a vector is
    one series (Python's `_series_major`)."""
    if q[_I_YRANK] == 2:
        return MemberMatrix(a[_A_Y], q[_I_NY], q[_I_T], q[_I_YDTYPE])
    return MemberMatrix(a[_A_Y], 1, q[_I_NY], q[_I_YDTYPE])


def _w(a: _IP, q: _IP) -> MemberMatrix:
    """sample_weight (float32, cast by the call) or none."""
    if a[_A_W] == 0:
        return MemberMatrix()
    return MemberMatrix(a[_A_W], q[_I_NW], 1, MEMBER_F32)


def _fit(entry: MemberStatePtr, x: MemberMatrix, y: MemberMatrix, w: MemberMatrix) raises:
    """The state's plain FIT through the C library's own steps (core/member_state_ops.mojo `member_state_fit`, as
    `mojolearn_member_fit`): a classifier's y is labels the core encodes (MEMBER_CLASSES_LABELS)."""
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.x = x
    call.y = y
    call.weights = w
    call.classes = MEMBER_CLASSES_LABELS if (y.given() and (entry[].record.mask & MEMBER_CAN_CLASSIFIER) != 0) else 0
    call.flags = 0
    call.fit_output = 0
    member_state_fit(entry, call, 0, x.rows, x.cols, List[String](), List[SchemaValue]())


def _fit_planned(entry: MemberStatePtr, x: MemberMatrix, y: MemberMatrix, w: MemberMatrix, devices: List[Int],
                 families: Int) raises:
    """`_fit` with the device plan bound around it (released whatever happens)."""
    var bound = _plan_enter(devices, families)
    try:
        _fit(entry, x, y, w)
    finally:
        _plan_exit(bound)


def _call_planned(entry: MemberStatePtr, operation: Int, x: MemberMatrix, devices: List[Int],
                  families: Int) raises -> List[ResultArray]:
    """One method of the state, its outputs sized and kept by the core (core/member_host_door.mojo
    `member_host_call_result`: a classifier's labels decoded, the method's own dtype), with the plan bound."""
    var kept = List[ResultArray]()
    var bound = _plan_enter(devices, families)
    try:
        var call = MemberCall(entry[].plan.route, entry[].state)
        call.x = x
        call.flags = 0
        member_host_call_result(entry[].plan, entry[].record, operation, call, List[String](), List[SchemaValue](),
                                kept)
    finally:
        _plan_exit(bound)
    return kept^


def _mint_as(var kept: List[ResultArray], name: String) raises -> Int:
    """The method's first output as the function's output `name` (Python returns that value), minted."""
    if len(kept) == 0:
        raise Error("RuntimeError: mojolearn core: the method returned no output")
    var fields = List[ResultArray]()
    var first = kept.pop(0)
    first.name = name.copy()
    fields.append(first^)
    return fields_mint(fields^)


def _refuse_class(ok: Bool, text: StaticString) raises:
    """The public plan's first row's refusal of a class it has no plan for (bindings/parallel_public_native_door.mojo
    `parallel_public_operation`: "TypeError: " + the row's text)."""
    if not ok:
        raise Error(text)


def _attr_int(r: SchemaAttributeRead) -> Int:
    """A fitted integer attribute's one value (n_features_in_: a fitted-shape entry, else its first element)."""
    if r.held:
        return Int(r.value)
    if r.dtype == MEMBER_I64:
        return Int(_I64P(unsafe_from_address=r.data)[0])
    if r.dtype == MEMBER_I32:
        return Int(_I32P(unsafe_from_address=r.data)[0])
    if r.dtype == MEMBER_F64:
        return Int(_FP(unsafe_from_address=r.data)[0])
    return Int(_F32P(unsafe_from_address=r.data)[0])


def _named(entry: MemberStatePtr, name: String) raises:
    """A driver that reads the fitted state by the schema needs a state made by name."""
    if not entry[].record.named():
        raise Error("ValueError: mojolearn core: " + name + " reads the fitted state by the schema: make the state by "
            + "name")


# ---- the cooperative drivers (bindings/parallel_public_native_door.mojo `parallel_public_operation`)


def _fit_logistic(a: _IP, q: _IP, devices: List[Int]) raises:
    var entry = _state(q[_I_HANDLE])
    _refuse_class(_is(entry, "LogisticRegression"), "TypeError: requires mojolearn.LogisticRegression")
    _identical_word(entry, "parallel fit_logistic requires IDENTICAL numeric mode")
    # the owner `fit` with (X, y, None): no weights (bindings/mojolearn/_parallel_plans_linear.py)
    _fit_planned(entry, _x(a, q), _y(a, q), MemberMatrix(), devices, _COOPERATIVE)


def _fit_gram(a: _IP, q: _IP, devices: List[Int]) raises:
    var entry = _state(q[_I_HANDLE])
    var linear = _is(entry, "LinearRegression") or _is(entry, "Ridge")
    var pca = _is(entry, "PCA")
    var decomposition = pca or _is(entry, "TruncatedSVD")
    _refuse_class(linear or decomposition,
                  "TypeError: fit_gram_estimator requires LinearRegression, Ridge, PCA or TruncatedSVD")
    _identical_word(entry, "parallel fit_gram_estimator requires IDENTICAL numeric mode")
    # the `gram` check (bindings/parallel_public_native_door.mojo:415-421, bindings/parallel_public_native_run.mojo
    # `public_gram_*_admit`), in its order
    var x = _x(a, q)
    if x.cols < 1:
        raise Error("ValueError: parallel Gram requires at least one feature")
    if pca:
        # PCA._DENSE_SOLVERS = ("full",) (bindings/mojolearn/decomposition.py:169)
        var solver = _param(entry, "svd_solver")
        if solver.kind == SCHEMA_VALUE_TEXT and solver.text == "full" and x.rows < x.cols:
            raise Error("ValueError: parallel full PCA currently requires the tall TSQR route")
    var w = _w(a, q)
    if w.given() and decomposition:
        raise Error("TypeError: fit() got an unexpected keyword argument 'sample_weight'")
    # LinearRegression / Ridge: (X, y, sample_weight); PCA / TruncatedSVD: (X, y)[:2], y unread by their fit
    _fit_planned(entry, x, _y(a, q) if linear else MemberMatrix(), w if linear else MemberMatrix(), devices,
                 _COOPERATIVE)


def _fit_kmeans(a: _IP, q: _IP, devices: List[Int]) raises:
    var entry = _state(q[_I_HANDLE])
    _refuse_class(_is(entry, "KMeans"), "TypeError: requires mojolearn.KMeans")
    _identical_word(entry, "parallel fit_kmeans requires IDENTICAL numeric mode")
    # the `kmeans` check (bindings/parallel_public_native_door.mojo:422-430): the metric exactly 'euclidean' and the
    # default oversampling factor; the fit then runs identical (this function's schema serves the identical library
    # only: Python set the model's numeric_mode to 'identical' for the fit)
    var metric = _param(entry, "metric")
    if metric.kind != SCHEMA_VALUE_NONE and (metric.kind != SCHEMA_VALUE_TEXT or metric.text != "euclidean"):
        raise Error("ValueError: parallel KMeans requires metric='euclidean'")
    var factor = _param(entry, "oversampling_factor")
    if factor.kind != SCHEMA_VALUE_NONE and factor.number != 2.0:
        raise Error("ValueError: parallel KMeans requires the default oversampling_factor")
    _fit_planned(entry, _x(a, q), MemberMatrix(), _w(a, q), devices, _COOPERATIVE)


def _fit_cd(a: _IP, q: _IP, devices: List[Int]) raises:
    var entry = _state(q[_I_HANDLE])
    _refuse_class(_is(entry, "Lasso") or _is(entry, "ElasticNet"), "TypeError: requires mojolearn.Lasso")
    # mode policy `default`: the process default (bindings/mojolearn/_parallel_plans_linear.py mode='default')
    _identical_library("parallel fit_coordinate_descent requires IDENTICAL numeric mode")
    _fit_planned(entry, _x(a, q), _y(a, q), MemberMatrix(), devices, _COOPERATIVE)


def _fit_svm(a: _IP, q: _IP, devices: List[Int]) raises:
    var entry = _state(q[_I_HANDLE])
    _refuse_class(_is(entry, "SVC") or _is(entry, "SVR"), "TypeError: requires mojolearn.SVC")
    _identical_word(entry, "parallel fit_svm requires IDENTICAL numeric mode")
    _fit_planned(entry, _x(a, q), _y(a, q), _w(a, q), devices, _COOPERATIVE)


def _predict_svm(a: _IP, q: _IP, devices: List[Int]) raises -> Int:
    var entry = _state(q[_I_HANDLE])
    var svc = _is(entry, "SVC")
    _refuse_class(svc or _is(entry, "SVR"), "TypeError: requires mojolearn.SVC")
    _identical_word(entry, "parallel predict_svm requires IDENTICAL numeric mode")
    # method: 0 'predict', 1 'decision_function' (SVC only: the plan's choices, bindings/mojolearn/_parallel_plans_kernel.py)
    var method = q[_I_METHOD]
    if method == 1 and not svc:
        raise Error("ValueError: unsupported parallel prediction method")
    var operation = MEMBER_OP_DECISION if method == 1 else MEMBER_OP_PREDICT
    return _mint_as(_call_planned(entry, operation, _x(a, q), devices, _COOPERATIVE), "result")


def _fit_gp(a: _IP, q: _IP, devices: List[Int]) raises:
    var entry = _state(q[_I_HANDLE])
    _refuse_class(_is(entry, "GaussianProcessRegressor"), "TypeError: requires mojolearn.GaussianProcessRegressor")
    _identical_word(entry, "parallel fit_gaussian_process requires IDENTICAL numeric mode")
    _fit_planned(entry, _x(a, q), _y(a, q), MemberMatrix(), devices, _COOPERATIVE)


def _predict_gp(a: _IP, q: _IP, devices: List[Int]) raises -> Int:
    """mean, or (mean, std): ONE query either way (Python's `family_gp_gpr_predict(X, return_std, False)`): with
    return_std the member's PREDICT_STD writes the std into dst and the same query's mean into `call.y`
    (gaussian_process/gp_member.mojo module note, VIEWS: "PREDICT_STD with `y` given ... also writes the same
    query's mean there")."""
    var entry = _state(q[_I_HANDLE])
    _refuse_class(_is(entry, "GaussianProcessRegressor"), "TypeError: requires mojolearn.GaussianProcessRegressor")
    _identical_word(entry, "parallel predict_gaussian_process requires IDENTICAL numeric mode")
    # the `posterior` check (return_std must be bool) is the schema's: its param refuses every other kind
    var x = _x(a, q)
    if q[_I_STD] == 0:
        return _mint_as(_call_planned(entry, MEMBER_OP_PREDICT, x, devices, _COOPERATIVE), "mean")
    var n = x.rows
    var mean = field_bytes(n, MEMBER_F32)
    var std = field_bytes(n, MEMBER_F32)
    var bound = _plan_enter(devices, _COOPERATIVE)
    try:
        var call = MemberCall(entry[].plan.route, entry[].state)
        call.x = x
        call.y = MemberMatrix(Int(mean.unsafe_ptr()), n, 1, MEMBER_F32)
        call.dst = MemberMatrix(Int(std.unsafe_ptr()), n, 1, MEMBER_F32)
        call.flags = 0
        member_host_apply(entry[].plan, entry[].record, MEMBER_OP_PREDICT_STD, call)
    finally:
        _plan_exit(bound)
    var fields = List[ResultArray]()
    fields.append(ResultArray(String("mean"), MEMBER_F32, 1, n, 0, mean^))
    fields.append(ResultArray(String("std"), MEMBER_F32, 1, n, 0, std^))
    return fields_mint(fields^)


def _fit_dbscan(a: _IP, q: _IP, devices: List[Int]) raises:
    var entry = _state(q[_I_HANDLE])
    _refuse_class(_is(entry, "DBSCAN"), "TypeError: requires mojolearn.DBSCAN")
    _identical_word(entry, "parallel fit_dbscan requires IDENTICAL numeric mode")
    _fit_planned(entry, _x(a, q), MemberMatrix(), _w(a, q), devices, _COOPERATIVE)


def _fit_gmm(a: _IP, q: _IP, devices: List[Int]) raises:
    var entry = _state(q[_I_HANDLE])
    _refuse_class(_is(entry, "GaussianMixture"), "TypeError: requires mojolearn.GaussianMixture")
    _identical_word(entry, "parallel fit_gaussian_mixture requires IDENTICAL numeric mode")
    _fit_planned(entry, _x(a, q), MemberMatrix(), MemberMatrix(), devices, _COOPERATIVE)


def _predict_gmm(a: _IP, q: _IP, devices: List[Int]) raises -> Int:
    var entry = _state(q[_I_HANDLE])
    _refuse_class(_is(entry, "GaussianMixture"), "TypeError: requires mojolearn.GaussianMixture")
    _identical_word(entry, "parallel predict_gaussian_mixture requires IDENTICAL numeric mode")
    # the `gmm_predict` check (bindings/parallel_public_native_door.mojo:431-432): the old ValueError of an unfitted one
    if not entry[].record.fitted:
        raise Error("ValueError: GaussianMixture is not fitted")
    # method: 0 'predict', 1 'predict_proba', 2 'score_samples'
    var method = q[_I_METHOD]
    var operation = MEMBER_OP_PREDICT
    if method == 1:
        operation = MEMBER_OP_PREDICT_PROBA
    elif method == 2:
        operation = MEMBER_OP_SCORE_SAMPLES
    return _mint_as(_call_planned(entry, operation, _x(a, q), devices, _COOPERATIVE), "result")


def _fit_hdbscan(a: _IP, q: _IP, devices: List[Int]) raises:
    var entry = _state(q[_I_HANDLE])
    _refuse_class(_is(entry, "HDBSCAN"), "TypeError: requires mojolearn.HDBSCAN")
    _identical_word(entry, "parallel fit_hdbscan requires IDENTICAL numeric mode")
    _fit_planned(entry, _x(a, q), MemberMatrix(), MemberMatrix(), devices, _COOPERATIVE)


# ---- the direct drivers (bindings/linalg_native_door.mojo `_chol_par`, bindings/kernel_methods_native_door.mojo
#      `_km_par_fit` / `_km_par_apply`): the plan carries Cholesky's family too


def _fit_cholesky(a: _IP, q: _IP, devices: List[Int]) raises:
    var entry = _state(q[_I_HANDLE])
    _refuse_class(_is(entry, "Cholesky"), "TypeError: requires mojolearn.Cholesky")
    _answered_word(entry, "parallel Cholesky requires IDENTICAL numeric mode", MODE_FAMILY_LINALG)
    _fit_planned(entry, _x(a, q), MemberMatrix(), MemberMatrix(), devices, _DIRECT)


def _solve_cholesky(a: _IP, q: _IP, devices: List[Int]) raises -> Int:
    var entry = _state(q[_I_HANDLE])
    _refuse_class(_is(entry, "Cholesky"), "TypeError: requires mojolearn.Cholesky")
    _answered_word(entry, "parallel Cholesky requires IDENTICAL numeric mode", MODE_FAMILY_LINALG)
    if not entry[].record.fitted:
        raise Error("ValueError: Cholesky is not fitted")
    var kept = _call_planned(entry, MEMBER_OP_PREDICT, _x(a, q), devices, _DIRECT)
    if q[_I_XRANK] == 1 and len(kept) > 0:
        # a 1-D B answers a 1-D x, as `estimator.solve(B)` (its one column's elements, the same bytes)
        kept[0].rank = 1
        kept[0].cols = 0
    return _mint_as(kept^, "x")


def _km_admit(entry: MemberStatePtr) raises -> Bool:
    """`parallel_classical._admit_kernel_method` (bindings/kernel_methods_native_door.mojo `_km_par_admit`), after the
    public plan's class row: True for a KernelRidge, False for a Nystroem."""
    var ridge = _is(entry, "KernelRidge")
    _refuse_class(ridge or _is(entry, "Nystroem"), "TypeError: requires mojolearn.KernelRidge")
    _answered_word(entry, "parallel kernel methods require IDENTICAL numeric mode", MODE_FAMILY_KERNEL)
    var kernel = _param(entry, "kernel")
    if kernel.kind == SCHEMA_VALUE_TEXT and kernel.text == "laplacian":
        raise Error("ValueError: parallel kernel methods refuse kernel='laplacian' by name: its L1 "
                    + "distance matrix has no distributed row seam in this lane")
    return ridge


def _fit_kernel_method(a: _IP, q: _IP, devices: List[Int]) raises:
    var entry = _state(q[_I_HANDLE])
    var ridge = _km_admit(entry)
    var y = _y(a, q)
    if ridge and not y.given():
        raise Error("ValueError: KernelRidge fit requires y")
    # a Nystroem fit reads no y (`kernel_approx_public_fit(model, binding, 0, ...)`)
    _fit_planned(entry, _x(a, q), y if ridge else MemberMatrix(), MemberMatrix(), devices, _DIRECT)


def _apply_kernel_method(a: _IP, q: _IP, devices: List[Int]) raises -> Int:
    var entry = _state(q[_I_HANDLE])
    var ridge = _km_admit(entry)
    var operation = MEMBER_OP_PREDICT if ridge else MEMBER_OP_TRANSFORM
    return _mint_as(_call_planned(entry, operation, _x(a, q), devices, _DIRECT), "result")


# ---- the shard drivers


def _twin(entry: MemberStatePtr) raises -> MemberNamed:
    """An unfitted state of the same estimator and values (`member_host_clone`) holding a copy of every fitted block
    of `entry` (`member_host_carry_fit`) and what the fit kept beside them: one device's own model."""
    var made = member_host_clone(entry[].record)
    try:
        member_host_carry_fit(entry[].plan, entry[].state, made.plan, made.state, 0)
    except error:
        _twin_free(made)
        raise error^
    made.record.labels = entry[].record.labels.copy()
    made.record.fitted_shape = entry[].record.fitted_shape.copy()
    made.record.call_refusal = entry[].record.call_refusal.copy()
    made.record.fitted = True
    return made^


def _twin_free(twin: MemberNamed):
    var free = MemberCall(twin.plan.route, twin.state)
    try:
        _ = member_call(twin.plan.member, MEMBER_OP_FREE, free)
    except:
        pass  # a twin's release has nothing to report on: the call's own outcome stands


def _transform_rbf(a: _IP, q: _IP, devices: List[Int]) raises -> Int:
    """bindings/parallel_shard_native_door.mojo `_transform_rbf_sampler`, in its order: the class, the model's own
    mode word, fitted, rows_per_shard (the schema's), X's features, then the blocks (module note)."""
    var entry = _state(q[_I_HANDLE])
    _refuse_class(_is(entry, "RBFSampler"), "TypeError: requires mojolearn.RBFSampler")
    _identical_word(entry, "parallel RBFSampler requires IDENTICAL numeric mode")
    if not entry[].record.fitted:
        raise Error("ValueError: RBFSampler is not fitted")
    _named(entry, "transform_rbf_sampler")
    var x = _x(a, q)
    ref e = schema_estimator_ref(entry[].record.index)[]
    var nf = schema_attribute_read(entry[].plan, entry[].record, entry[].state, e, schema_attribute_find(e,
                                   "n_features_in_"))
    var fitted_d = _attr_int(nf)
    if x.cols != fitted_d:
        raise Error("ValueError: X has " + String(x.cols) + " features, the fit had " + String(fitted_d))
    var weights = schema_attribute_read(entry[].plan, entry[].record, entry[].state, e, schema_attribute_find(e,
                                        "random_weights_"))
    var components = weights.cols
    var n = x.rows
    var out = field_bytes(n * components, MEMBER_F32)
    var at = Int(out.unsafe_ptr())
    var k = len(devices)
    var width = q[_I_WIDTH]
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        # the CPU column: ONE plain transform over every row, split over the host's cores by the member (module note)
        _ = k
        _ = width
        var call = MemberCall(entry[].plan.route, entry[].state)
        call.x = x
        call.dst = MemberMatrix(at, n, components, MEMBER_F32)
        call.flags = 0
        member_host_apply(entry[].plan, entry[].record, MEMBER_OP_TRANSFORM, call)
    else:
        if n > 0:
            var blocks = (n + width - 1) // width
            var used = min(k, blocks)
            var twins = List[MemberNamed](capacity=used)
            try:
                for r in range(used):  # driver-loop: over the devices that receive a block (one twin each)
                    twins.append(_twin(entry))
                for r in range(blocks):  # driver-loop: over the row blocks, serial (module note: not GIL-free)
                    var lo = r * width
                    var hi = min(lo + width, n)
                    var w = r % used
                    var one: List[Int] = [devices[w]]
                    var bound = _plan_enter(one, _COOPERATIVE)
                    try:
                        var call = MemberCall(twins[w].plan.route, twins[w].state)
                        call.x = MemberMatrix(x.data + lo * x.cols * 4, hi - lo, x.cols, MEMBER_F32)
                        call.dst = MemberMatrix(at + lo * components * 4, hi - lo, components, MEMBER_F32)
                        call.flags = 0
                        member_host_apply(twins[w].plan, twins[w].record, MEMBER_OP_TRANSFORM, call)
                    finally:
                        _plan_exit(bound)
            finally:
                for r in range(len(twins)):  # driver-loop: over the twins made for this call
                    _twin_free(twins[r])
    _ = len(out)
    var fields = List[ResultArray]()
    fields.append(ResultArray(String("result"), MEMBER_F32, 2, n, components, out^))
    return fields_mint(fields^)


def _one_device(devices: List[Int], name: String) raises:
    """THE C LIMITATION of the forecasting shard drivers on a GPU column (module note): one device, or refused in
    words. The CPU column runs the plain fit over every series (no device)."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if len(devices) > 1:
            raise Error("NotImplementedError: mojolearn core C API: " + name + " fits its series on one device "
                + "through the C library; devices names " + String(len(devices)) + " (the per-device series shards of "
                + "the Python driver are not served through C yet)")


def _fit_arima(a: _IP, q: _IP, devices: List[Int]) raises:
    """bindings/parallel_forecast_native_door.mojo `_fit_arima`, in its order: the class, exog (the schema's
    refusal), the model's own mode word, series_per_shard (the schema's)."""
    var entry = _state(q[_I_HANDLE])
    _refuse_class(_is(entry, "ARIMA"), "TypeError: fit_arima requires mojolearn.ARIMA")
    # core/parallel_forecast_native_run.mojo `forecast_arima_mode_admit`: absent, 'identical', or 'fast' answered by
    # the identical set for TSA
    var mode = _param(entry, "numeric_mode")
    if mode.kind != SCHEMA_VALUE_NONE and (mode.kind != SCHEMA_VALUE_TEXT or not plan_mode_admitted(mode.text,
                                                                                                    MODE_FAMILY_TSA)):
        raise Error("ValueError: parallel ARIMA requires IDENTICAL numeric mode")
    _one_device(devices, "fit_arima")
    _fit_planned(entry, MemberMatrix(), _series(a, q), MemberMatrix(), devices, _COOPERATIVE)


def _fit_es(a: _IP, q: _IP, devices: List[Int]) raises:
    """bindings/parallel_forecast_native_door.mojo `_fit_hw`: the class; the process default mode (this function's
    schema serves the identical library only); series_per_shard (the schema's); the model's series (its constructor's
    endog, ts_num of them: the member's own fit checks them)."""
    var entry = _state(q[_I_HANDLE])
    _refuse_class(_is(entry, "ExponentialSmoothing"), "TypeError: requires mojolearn.ExponentialSmoothing")
    _one_device(devices, "fit_exponential_smoothing")
    _fit_planned(entry, MemberMatrix(), MemberMatrix(), MemberMatrix(), devices, _COOPERATIVE)


# ---- the entries


def parallel_classical_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                                   result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The 19 drivers that take an estimator (module note); answers 0, or the minted RESULT, in the result word."""
    try:
        if (na != PC_FN_ADDRESSES or np != PC_FN_INTS or nf != PC_FN_FLOATS or aa == 0 or pp == 0 or ff == 0
                or result == 0):
            raise Error("RuntimeError: parallel_classical function entry: the request layout differs")
        if operation < 0 or operation >= PC_FN_OPERATION_COUNT:
            raise Error("RuntimeError: unknown parallel_classical function " + String(operation))
        var a = _IP(unsafe_from_address=aa)
        var q = _IP(unsafe_from_address=pp)
        var devices = _devices(a[_A_DEV], q[_I_NDEV])
        var minted = 0
        if operation == PC_FN_FIT_LOGISTIC:
            _fit_logistic(a, q, devices)
        elif operation == PC_FN_FIT_EXPONENTIAL_SMOOTHING:
            _fit_es(a, q, devices)
        elif operation == PC_FN_FIT_GRAM_ESTIMATOR:
            _fit_gram(a, q, devices)
        elif operation == PC_FN_FIT_ARIMA:
            _fit_arima(a, q, devices)
        elif operation == PC_FN_FIT_KMEANS:
            _fit_kmeans(a, q, devices)
        elif operation == PC_FN_FIT_COORDINATE_DESCENT:
            _fit_cd(a, q, devices)
        elif operation == PC_FN_FIT_SVM:
            _fit_svm(a, q, devices)
        elif operation == PC_FN_PREDICT_SVM:
            minted = _predict_svm(a, q, devices)
        elif operation == PC_FN_FIT_GAUSSIAN_PROCESS:
            _fit_gp(a, q, devices)
        elif operation == PC_FN_PREDICT_GAUSSIAN_PROCESS:
            minted = _predict_gp(a, q, devices)
        elif operation == PC_FN_FIT_DBSCAN:
            _fit_dbscan(a, q, devices)
        elif operation == PC_FN_FIT_GAUSSIAN_MIXTURE:
            _fit_gmm(a, q, devices)
        elif operation == PC_FN_PREDICT_GAUSSIAN_MIXTURE:
            minted = _predict_gmm(a, q, devices)
        elif operation == PC_FN_FIT_HDBSCAN:
            _fit_hdbscan(a, q, devices)
        elif operation == PC_FN_FIT_CHOLESKY:
            _fit_cholesky(a, q, devices)
        elif operation == PC_FN_SOLVE_CHOLESKY:
            minted = _solve_cholesky(a, q, devices)
        elif operation == PC_FN_FIT_KERNEL_METHOD:
            _fit_kernel_method(a, q, devices)
        elif operation == PC_FN_APPLY_KERNEL_METHOD:
            minted = _apply_kernel_method(a, q, devices)
        else:
            minted = _transform_rbf(a, q, devices)
        _IP(unsafe_from_address=result)[] = minted
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def parallel_resample_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                                  result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """bootstrap / permutation_test / monte_carlo_integrate with the replicates spread across GPUs
    (bindings/mojolearn/_parallel_plans_resample.py: the plain resample owner under the cooperative plan, its
    numeric_mode the constant 'identical'). The parallel rule on numeric_mode (None or exactly 'identical', "parallel
    resampling requires IDENTICAL numeric mode") is the schema's; this entry admits the devices, binds the plan and
    runs the resample function entry on the request's resample prefix (its own layout check and refusals), releasing
    the plan whatever happens. The resample entry's operations are this table's (0 bootstrap, 1 permutation_test,
    2 monte_carlo_integrate)."""
    var bound = False
    try:
        if (na != PR_FN_ADDRESSES or np != PR_FN_INTS or nf != PR_FN_FLOATS or aa == 0 or pp == 0 or ff == 0
                or result == 0):
            raise Error("RuntimeError: parallel resample function entry: the request layout differs")
        if operation < 0 or operation >= PR_FN_OPERATION_COUNT:
            raise Error("RuntimeError: unknown parallel resample function " + String(operation))
        var a = _IP(unsafe_from_address=aa)
        var q = _IP(unsafe_from_address=pp)
        var devices = _devices(a[RS_FN_ADDRESSES], q[RS_FN_INTS])
        bound = _plan_enter(devices, _COOPERATIVE)
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
    # the resample entry reports its own refusal into the same sink; its operation codes are this table's
    var status = resample_fn_entry_v1(operation, aa, RS_FN_ADDRESSES, pp, RS_FN_INTS, ff, RS_FN_FLOATS, result,
                                      context, sink)
    try:
        _plan_exit(bound)
    except problem:
        if status == 0:
            native_descriptor_report(problem, context, sink)
            status = 1
    return status
