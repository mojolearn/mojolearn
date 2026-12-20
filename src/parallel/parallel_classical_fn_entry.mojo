# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
                                   with the parallel driver's numeric-mode rule (the library's own word)

COLUMNS. The cooperative estimator drivers (every function of the classical table but fit_exponential_smoothing,
fit_arima and transform_rbf_sampler) are GPU only: Python's CPU-only install refuses them ("no CPU implementation of
the cooperative multi-GPU driver ...", core/parallel_plan_run.mojo `plan_vendor_admit`); their schema says
`"devices": ["gpu"]`, so the CPU library refuses them by the column rule (core/function_route.mojo `_column_refusal`)
before this entry. The three shard drivers run on both columns: on the CPU column (Python's CPU pool of logical
workers) the plain owner runs ONCE over the whole input, split over the host's cores by the member itself (the same
bits: each output row of RBFSampler.transform and each fitted series of ARIMA / ExponentialSmoothing is a function of
its own row / series alone). The resample table's three functions run on both columns too (lane core-owed-c: they were
GPU only by schema, a refusal of what the plain resample functions serve on the CPU): on the CPU column no plan is
bound (`_plan_enter`) and the resample entry runs its host route through the row's host companion
(parallel/function_rows_p1a.mojo: resample/host/resample_native.mojo), the replicates split over the host's cores by
`host_parallelize` with the same counter-based stream (`resample_key`, one draw per replicate position) and the same
fold order as the device kernels, so the CPU column's bits are the GPU columns'; the devices list is admitted in the
same words and read by nothing more there.

THE SHARD DRIVERS ON A GPU COLUMN (lane p1b2: the devices together; the series split).
  transform_rbf_sampler: blocks of `rows_per_shard` rows, block r on device devices[r mod k] (the Python pool's
    placement), each block's output rows written at its offset in input order. Each device runs a TWIN of the fitted
    state placed once per fit and reused by later calls (core/parallel_drive.mojo `par_rows_call`, THE TWIN CACHE), so
    no device reads another device's resident weights; the devices run TOGETHER (each on its own twin: the
    MEMBER_GIL_FREE bit is CPython's, core/parallel_drive.mojo `par_dispatch`). Was: serial, a twin per device per call.
  fit_arima / fit_exponential_smoothing over SEVERAL devices: THE SERIES SPLIT (`_fit_arima_split`, `_fit_es_split`):
    whole series in series_per_shard ranges, range r on device r mod D, each fitted on its device by a fresh copy (the
    old worker's plain fit of its shard; ExponentialSmoothing through the member's series fit), every fitted array
    placed at its series offset and imported into the caller's state. One device: the plain fit under its plan.

CARE: once per call: the state lookup (one table read), the class compare, the named values the driver reads (a scan
of the state's few named values), the device list (k words), one plan bind and release, ONE member fit or call; a
split fit's fresh copies and the join of the fitted arrays (one copy each, the old door's placement); RBFSampler's
device twins once per fit. Nothing per row or element here: the member's own RUN is parallel inside as its family is.
State: none of its own (the twin cache is core/parallel_drive.mojo's): a CPU and a GPU library may both compile this
file.
"""
from std.memory import unsafe_memcpy
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_abi import (
    MemberCall, MemberMatrix, member_call, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_OP_FREE,
    MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA,
    MEMBER_OP_DECISION, MEMBER_OP_TRANSFORM, MEMBER_OP_PREDICT_STD, MEMBER_OP_SCORE_SAMPLES, MEMBER_CAN_CLASSIFIER,
)
from core.member_labels import MEMBER_CLASSES_LABELS
from core.member_state_entry import MemberStatePtr, member_state_find
from core.member_state_ops import member_state_fit
from core.member_host_door import member_host_apply, member_host_call_result, member_host_clone, MemberNamed
from core.member_abi import (
    MEMBER_OP_FIT, MEMBER_OP_IMPORT, MEMBER_OP_EXPORT, MEMBER_IMPORT_DONE, MEMBER_EXPORT_OWN, MEMBER_SERIES_MAJOR,
    MEMBER_SEEDS_LENT, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, member_dtype_bytes,
)
from core.member_host_door import member_host_fit
from core.member_host_door import member_host_fit_checks  # lane audit-wire (audit-par item 12)
from core.member_schema_state import MemberFitKept
from parallel.parallel_drive import (
    par_dispatch, par_unit_enter, par_unit_exit, par_errors_raise, par_shards, par_place_cols, par_rows_call, par_halves,
    par_twin_free,
)
from parallel.parallel_fn_entry import _Blocks, _export_all
from sequence.forecast_x_words import FX_BLOCK_HW_COMPS, FX_BLOCK_HW_STATS, FX_BLOCK_HW_FLAGS, FX_FIT_SERIES_GIVEN
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_run import SchemaAttributeRead, schema_attribute_find, schema_attribute_read
from core.result_store import ResultArray
from core.fn_entry_kit import fields_mint, field_bytes, field_i64, field_vector
from core.device_plan import (
    device_plan_enter, device_plan_exit, device_plan_ranks_take, device_plan_log_take, DEVICE_PLAN_WORKER,
    DEVICE_PLAN_CHOLESKY,
)
from parallel.parallel_plan_run import PLAN_VENDOR_REFUSAL, plan_mode_admitted, plan_one_gpu_admits
from parallel.parallel_classical_plan import pc_devices_admit
from core.mode_answer import MODE_FAMILY_LINALG, MODE_FAMILY_KERNEL, MODE_FAMILY_TSA
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_IDENTICAL_ELSEWHERE_TEXT,
)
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
#: old-python-tools G4 (2026-12-08): the device plans' placement record (no estimator; see `_device_plan_log`)
comptime PC_FN_DEVICE_PLAN_LOG = 19
comptime PC_FN_OPERATION_COUNT = 20
comptime PC_FN_ADDRESSES = 4
comptime PC_FN_INTS = 16
comptime PC_FN_FLOATS = 1
#: The operation list a later tool reads (code, public name, the float words' parameter).
comptime PC_FN_OPERATIONS = "0 fit_logistic -;1 fit_exponential_smoothing -;2 fit_gram_estimator -;3 fit_arima -;4 fit_kmeans -;5 fit_coordinate_descent -;6 fit_svm -;7 predict_svm -;8 fit_gaussian_process -;9 predict_gaussian_process -;10 fit_dbscan -;11 fit_gaussian_mixture -;12 predict_gaussian_mixture -;13 fit_hdbscan -;14 fit_cholesky -;15 solve_cholesky -;16 fit_kernel_method -;17 apply_kernel_method -;18 transform_rbf_sampler -;19 device_plan_log -"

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
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]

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
    var words = List[Float64](capacity=max(count, 0))
    if address != 0:
        var src = _FP(unsafe_from_address=address)
        for k in range(count):  # small-loop(the selected device indices, once per call)
            words.append(src[k])
    var found = pc_devices_admit(words)
    comptime if MEMBER_ROUTE_VENDOR == VENDOR_METAL:
        # (0,), or device 0 once per rank on the thread of the verify's multi-driver check: the one rule of the
        # one-GPU doors (parallel/parallel_plan_run.mojo plan_one_gpu_admits)
        if not plan_one_gpu_admits(found):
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
    try:
        ref e = schema_estimator_ref(record.index)[]
        for j in range(len(e.params)):  # small-loop(the estimator's parameters)
            if e.params[j].name == key:
                return e.params[j].default_value.copy()
    except:
        pass  # an index outside the table: no default (as core/parallel_member.mojo `_param`)
    return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))


# `_fast_word` (a `fast` library's mode rule for every driver) is in parallel/parallel_classical_fn_entry_fast.mojo
# (fast-only), imported inside each `comptime if MEMBER_ROUTE_MODE != 1` branch that calls it.


def _identical_word(entry: MemberStatePtr, refusal: String) raises:
    """The drivers' `optional` mode policy (bindings/parallel_public_native_run.mojo `public_identical_admit` of the
    model's own word): absent, or exactly 'identical'. In a `fast` library (compile time): `_fast_word`."""
    var mode = _param(entry, "numeric_mode")
    comptime if MEMBER_ROUTE_MODE != 1:
        from parallel.parallel_classical_fn_entry_fast import _fast_word
        _fast_word(mode, refusal)
        return
    if mode.kind == SCHEMA_VALUE_NONE:
        return
    if mode.kind != SCHEMA_VALUE_TEXT or mode.text != "identical":
        raise Error("ValueError: " + refusal)


# fast-refusals (2026-12-07): `_identical_library` (the `default` policy of fit_coordinate_descent: refuse in every
# `fast` library) is deleted. Its decision was the bit contract alone. fast-kernels2: in a `fast` library several
# devices run the covariance form (solver/impl/cd.mojo cd_fast_multi_device_fit: the Gram's output rows sharded).


def _answered_word(entry: MemberStatePtr, refusal: String, family: Int) raises:
    """The direct drivers' rule (bindings/parallel_plan_door.mojo `plan_require_identical`): absent, 'identical', or
    'fast' where the identical set answers it for the door `family` (core/mode_answer.mojo). In a `fast` library
    (compile time): `_fast_word`."""
    var mode = _param(entry, "numeric_mode")
    comptime if MEMBER_ROUTE_MODE != 1:
        from parallel.parallel_classical_fn_entry_fast import _fast_word
        _fast_word(mode, refusal)
        return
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
    # default oversampling factor; the fit then runs in this library's mode (fast-refusals 2026-12-07: the schema
    # serves both libraries; the shards run the one-device assignment kernel, cluster/multi_gpu.mojo)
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
    # mode policy `default`: the process default (bindings/mojolearn/_parallel_plans_linear.py mode='default'), which
    # is this library's mode. fast-refusals (2026-12-07): a `fast` library fits on ONE device; its coordinate dot is
    # gemv_n, which reads no plan (solver/impl/cd.mojo), so several devices are refused here rather than run on one.
    comptime if MEMBER_ROUTE_MODE != 1:
        if len(devices) > 1:
            raise Error("NotImplementedError: parallel fit_coordinate_descent: this fast library has no multi-device "
                        + "kernel; pass one device, or load the identical library to shard the fit over several")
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
                    + "distance matrix is not computed across several devices; use another kernel or the "
                    + "single-device estimator")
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


# (audit-par) a twin is released by core/parallel_drive.mojo `par_twin_free`, the one body (was a second copy here,
# `_twin_free`, the same member FREE)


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
            # lane p1b2: the devices TOGETHER (core/parallel_drive.mojo `par_rows_call`: block r on device r mod k,
            # each device's twin of the fit placed once per fit and reused; was: one after the other, a twin per
            # device per call). Every output row is its own row's transform: the bits are the plain transform's.
            var shards = List[Int]()
            var none = List[List[ResultArray]]()
            par_rows_call(entry, q[_I_HANDLE], devices, MEMBER_OP_TRANSFORM, 0, 0, List[String](), List[SchemaValue](),
                          x.data, n, x.cols, MEMBER_F32, MemberMatrix(at, n, components, MEMBER_F32), MemberMatrix(),
                          width, False, shards, none)
    _ = len(out)
    var fields = List[ResultArray]()
    fields.append(ResultArray(String("result"), MEMBER_F32, 2, n, components, out^))
    return fields_mint(fields^)


# ---- the forecasting fits: THE SERIES SPLIT (lane p1b2; was one device only on a GPU column)


def _series_split(devices: List[Int]) -> Bool:
    """Whether the call splits its series over the devices: a GPU column given more than one device. The CPU column
    runs the plain fit over every series ONCE (the member splits it over the host's cores; the old CPU pool's logical
    workers gave the same bits), and one device is the plain fit under that device's plan."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return False
    else:
        return len(devices) > 1


def _join_rows(parts: List[_Blocks], i: Int, widths: List[Int]) raises -> List[UInt8]:
    """Block i of every series range joined: a block of one row per series (rows == the range's series) end to end in
    range order; a 1 x 2w block of two halves per series (ARIMA's [llf, fx], [n_iter, retcode], [aic, bic]) as the
    first halves end to end, then the second halves. One copy of each range's block."""
    var item = member_dtype_bytes(parts[0].dtypes[i])
    var total = 0
    for p in range(len(parts)):  # driver-loop: over the series ranges
        total += parts[p].rows[i] * parts[p].cols[i] * item
    var joined = List[UInt8](length=max(total, 1), fill=UInt8(0))
    var base = Int(joined.unsafe_ptr())
    var halves = parts[0].rows[i] == 1 and parts[0].cols[i] == 2 * widths[0] and widths[0] != 1
    if parts[0].rows[i] == 1 and widths[0] == 1 and parts[0].cols[i] == 2:
        halves = True
    if not halves:
        var at = 0
        for p in range(len(parts)):  # driver-loop: over the series ranges, in series order
            var bytes = parts[p].rows[i] * parts[p].cols[i] * item
            if bytes > 0:
                unsafe_memcpy(dest=_U8P(unsafe_from_address=base + at),
                              src=_U8P(unsafe_from_address=Int(parts[p].data[i].unsafe_ptr())), count=bytes)
            at += bytes
        return joined^
    var series = 0
    for p in range(len(parts)):  # driver-loop: over the series ranges
        series += widths[p]
    var at = 0
    for p in range(len(parts)):  # driver-loop: over the series ranges (their first halves, then their second)
        var w = widths[p]
        par_halves(base, series, at, Int(parts[p].data[i].unsafe_ptr()), w, item)
        at += w
    return joined^


def _fit_arima_split(entry: MemberStatePtr, y: MemberMatrix, devices: List[Int], width: Int) raises:
    """THE SERIES SPLIT of fit_arima (bindings/parallel_forecast_native_door.mojo `_fit_arima`): whole series in
    `width` ranges (series_per_shard), range r on device r mod D, each fitted ON ITS DEVICE by a fresh copy of the
    estimator through the C fit's core steps (the old worker's plain fit of its shard), the devices together; every
    fitted array joined at its series offset (`_join_rows`; the scalars' series word the batch's), imported into the
    caller's state with MEMBER_SERIES_MAJOR (the fit's own form: the state answers the C forms) and then owned
    (MEMBER_EXPORT_OWN copies what the import borrowed). Every series is fitted alone: the batch fit's bits."""
    var batch = y.rows
    var ranges = par_shards(batch, width, len(devices))
    var n_ranges = len(ranges) // 2
    var n_dev = len(devices)
    var units = min(n_dev, n_ranges)
    var parts = List[_Blocks](capacity=n_ranges)
    var widths = List[Int](capacity=n_ranges)
    for r in range(n_ranges):  # driver-loop: one export slot per series range
        parts.append(_Blocks())
        widths.append(ranges[2 * r + 1] - ranges[2 * r])
    var kept = MemberFitKept()
    var errors = List[String](length=max(units, 1), fill=String(""))
    var parts_at = Int(parts.unsafe_ptr())
    var kept_at = Int(MutPointer(to=kept))
    var errors_at = Int(errors.unsafe_ptr())
    var ranges_at = Int(ranges.unsafe_ptr())
    var devices_at = Int(devices.unsafe_ptr())
    var entry_at = Int(entry)

    def _unit(u: Int) {imm parts_at, imm kept_at, imm errors_at, imm ranges_at, imm devices_at, imm entry_at, imm y,
                       imm units, imm n_ranges}:
        try:
            var src = MemberStatePtr(unsafe_from_address=entry_at)
            var b = _IP(unsafe_from_address=ranges_at)
            par_unit_enter(_IP(unsafe_from_address=devices_at)[u])
            try:
                for r in range(u, n_ranges, units):  # driver-loop: over this device's series ranges
                    var lo = b[2 * r]
                    var hi = b[2 * r + 1]
                    var twin = member_host_clone(src[].record)
                    try:
                        var call = MemberCall(twin.plan.route, twin.state)
                        call.y = y.rows_from(lo, hi - lo)
                        call.flags = 0
                        call.fit_output = 0
                        var mine = MemberFitKept()
                        member_host_fit(twin.plan, twin.record, call, List[String](), List[SchemaValue](), mine)
                        (MutPointer[_Blocks, MutUntrackedOrigin](unsafe_from_address=parts_at) + r)[] = _export_all(twin)
                        if r == 0:
                            swap(MutPointer[MemberFitKept, MutUntrackedOrigin](unsafe_from_address=kept_at)[], mine)
                    finally:
                        par_twin_free(twin)
            finally:
                par_unit_exit()
        except error:
            (MutPointer[String, MutUntrackedOrigin](unsafe_from_address=errors_at) + u)[] = String(error)

    par_dispatch(_unit, units)
    _ = len(ranges)
    _ = len(devices)
    par_errors_raise(errors)
    # the joined blocks, imported in the walk's order with MEMBER_SERIES_MAJOR (borrowed: `joined` alive until owned)
    entry[].record.forget_fit()
    var count = len(parts[0].names)
    var joined = List[List[UInt8]](capacity=count)
    for i in range(count):  # driver-loop: over the forecaster's fitted blocks
        if i == 0:
            # SCALARS (float64 [kind, series, observations, n_exog, N]): the batch's series count
            var words = List[UInt8](length=max(len(parts[0].data[0]), 8), fill=UInt8(0))
            unsafe_memcpy(dest=_U8P(unsafe_from_address=Int(words.unsafe_ptr())),
                          src=_U8P(unsafe_from_address=Int(parts[0].data[0].unsafe_ptr())), count=len(parts[0].data[0]))
            (_FP(unsafe_from_address=Int(words.unsafe_ptr())) + 1)[] = Float64(batch)
            joined.append(words^)
        elif parts[0].rows[i] == 0:
            joined.append(List[UInt8](length=8, fill=UInt8(0)))  # no regressors: the empty block as exported
        else:
            joined.append(_join_rows(parts, i, widths))
    for i in range(count):  # driver-loop: over the forecaster's fitted blocks (the import)
        var rows = parts[0].rows[i]
        var cols = parts[0].cols[i]
        if i == 0 or rows == 0:
            pass
        elif rows == 1 and cols == 2 * widths[0]:
            cols = 2 * batch
        else:
            rows = 0
            for p in range(len(parts)):  # driver-loop: over the series ranges (their rows)
                rows += parts[p].rows[i]
        var call = MemberCall(entry[].plan.route, entry[].state)
        call.block = parts[0].names[i]
        call.flags = MEMBER_SERIES_MAJOR | (MEMBER_IMPORT_DONE if i == count - 1 else 0)
        call.classes = 0
        call.x = MemberMatrix(Int(joined[i].unsafe_ptr()), rows, cols, parts[0].dtypes[i])
        _ = member_call(entry[].plan.member, MEMBER_OP_IMPORT, call)
    var own = MemberCall(entry[].plan.route, entry[].state)
    own.flags = MEMBER_EXPORT_OWN
    _ = member_call(entry[].plan.member, MEMBER_OP_EXPORT, own)
    _ = len(joined)  # borrowed by the imports until the state owned its copies
    entry[].record.keep_fit(kept)
    entry[].record.fitted = True


def _fit_es_split(entry: MemberStatePtr, devices: List[Int], width: Int) raises:
    """THE SERIES SPLIT of fit_exponential_smoothing (bindings/parallel_forecast_native_door.mojo `_fit_hw`): the
    constructor's endog (the state's lent float32 copy: series x observations) in `width` series ranges, range r on
    device r mod D, each fitted ON ITS DEVICE by a fresh copy through the member's SERIES FIT (sequence/
    forecast_x_member.mojo FX_FIT_SERIES_GIVEN: `ExponentialSmoothing(data[lo:hi], ts_num=hi - lo)`, the old worker),
    the devices together; each range's series, components, statistics and flags placed at its series (the old
    `forecast_scatter_cols` / `forecast_words_place`) and imported into the caller's state (THE SERIES IMPORT)."""
    # (audit-wire, audit-par item 12) the plain fit's parameter checks, in its order and words, once on the caller's
    # state before any range is fitted: the ranges' member FITs below skip the door (`member_host_fit_checks` is the
    # plain fit's own stage body). Was: no fit-stage check on this path
    member_host_fit_checks(entry[].record, MEMBER_OP_FIT)
    ref aux = entry[].record.aux
    ref aux_parts = entry[].record.aux_parts
    if len(aux_parts) < 4:
        raise Error("ValueError: mojolearn ExponentialSmoothing: endog is empty")
    var batch = aux_parts[2]
    var n_obs = aux_parts[3]
    var endog = MemberMatrix(Int(aux.unsafe_ptr()) + 4 * aux_parts[1], batch, n_obs, MEMBER_F32)
    var ranges = par_shards(batch, width, len(devices))
    var n_ranges = len(ranges) // 2
    var n_dev = len(devices)
    var units = min(n_dev, n_ranges)
    var parts = List[_Blocks](capacity=n_ranges)
    for _ in range(n_ranges):  # driver-loop: one export slot per series range
        parts.append(_Blocks())
    var errors = List[String](length=max(units, 1), fill=String(""))
    var parts_at = Int(parts.unsafe_ptr())
    var errors_at = Int(errors.unsafe_ptr())
    var ranges_at = Int(ranges.unsafe_ptr())
    var devices_at = Int(devices.unsafe_ptr())
    var entry_at = Int(entry)

    def _unit(u: Int) {imm parts_at, imm errors_at, imm ranges_at, imm devices_at, imm entry_at, imm endog,
                       imm units, imm n_ranges}:
        try:
            var src = MemberStatePtr(unsafe_from_address=entry_at)
            var b = _IP(unsafe_from_address=ranges_at)
            par_unit_enter(_IP(unsafe_from_address=devices_at)[u])
            try:
                # (audit-par) the five block names once per unit, not rebuilt per series range
                var names: List[Int] = [MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, FX_BLOCK_HW_COMPS,
                                        FX_BLOCK_HW_STATS, FX_BLOCK_HW_FLAGS]
                for r in range(u, n_ranges, units):  # driver-loop: over this device's series ranges
                    var lo = b[2 * r]
                    var hi = b[2 * r + 1]
                    var twin = member_host_clone(src[].record)
                    try:
                        var call = MemberCall(twin.plan.route, twin.state)
                        call.y = endog.rows_from(lo, hi - lo)
                        call.flags = MEMBER_SEEDS_LENT | FX_FIT_SERIES_GIVEN
                        call.fit_output = 0
                        _ = member_call(twin.plan.member, MEMBER_OP_FIT, call)
                        var blocks = _Blocks()
                        for i in range(len(names)):  # small-loop(the five blocks of a series import)
                            var ask = MemberCall(twin.plan.route, twin.state)
                            ask.block = names[i]
                            ask.flags = 0
                            _ = member_call(twin.plan.member, MEMBER_OP_EXPORT, ask)
                            var bytes = ask.dst.rows * ask.dst.cols * ask.dst.element_bytes()
                            var held = List[UInt8](length=max(bytes, 1), fill=UInt8(0))
                            if bytes > 0:
                                unsafe_memcpy(dest=_U8P(unsafe_from_address=Int(held.unsafe_ptr())),
                                              src=_U8P(unsafe_from_address=ask.dst.data), count=bytes)
                            blocks.names.append(names[i])
                            blocks.rows.append(ask.dst.rows)
                            blocks.cols.append(ask.dst.cols)
                            blocks.dtypes.append(ask.dst.dtype)
                            blocks.data.append(held^)
                        (MutPointer[_Blocks, MutUntrackedOrigin](unsafe_from_address=parts_at) + r)[] = blocks^
                    finally:
                        par_twin_free(twin)
            finally:
                par_unit_exit()
        except error:
            (MutPointer[String, MutUntrackedOrigin](unsafe_from_address=errors_at) + u)[] = String(error)

    par_dispatch(_unit, units)
    _ = len(ranges)
    _ = len(devices)
    _ = len(aux)  # read through `endog` by the units
    par_errors_raise(errors)
    # the batch's blocks: the series rows end to end; the components, statistics and flags (time- / word-major,
    # one column per series) placed at each range's series columns
    var series = List[UInt8](length=max(batch * n_obs * 4, 1), fill=UInt8(0))
    var steps3 = parts[0].rows[2]
    var comps = List[UInt8](length=max(steps3 * batch * 4, 1), fill=UInt8(0))
    var stats = List[UInt8](length=max(4 * batch * 4, 1), fill=UInt8(0))
    var flags = List[UInt8](length=max(2 * batch * 4, 1), fill=UInt8(0))
    for r in range(n_ranges):  # driver-loop: over the series ranges (their placement)
        var lo = ranges[2 * r]
        var w = ranges[2 * r + 1] - lo
        unsafe_memcpy(dest=_U8P(unsafe_from_address=Int(series.unsafe_ptr()) + 4 * lo * n_obs),
                      src=_U8P(unsafe_from_address=Int(parts[r].data[1].unsafe_ptr())), count=4 * w * n_obs)
        par_place_cols(Int(comps.unsafe_ptr()), steps3, batch, lo, Int(parts[r].data[2].unsafe_ptr()), w, 4)
        par_place_cols(Int(stats.unsafe_ptr()), 4, batch, lo, Int(parts[r].data[3].unsafe_ptr()), w, 4)
        par_place_cols(Int(flags.unsafe_ptr()), 2, batch, lo, Int(parts[r].data[4].unsafe_ptr()), w, 4)
    var words = List[Float64](length=max(parts[0].cols[0], 4), fill=0.0)
    var sw = _FP(unsafe_from_address=Int(parts[0].data[0].unsafe_ptr()))
    for i in range(parts[0].cols[0]):  # small-loop(the scalar words)
        words[i] = sw[i]
    words[1] = Float64(batch)
    # (audit-par) the imports below replace the fit: the fit epoch moves, so a device's cached SERIES TWIN of the old
    # fit (core/parallel_fn_entry.mojo `_forecast_run`, keyed by the epoch) is never reused after this refit. Was: no
    # bump on this path (the ARIMA split and every other publish call `forget_fit`), so predict_/forecast_exponential_
    # smoothing answered from the previous fit's twins after a multi-device refit.
    entry[].record.fit_epoch += 1
    _import_to(entry, MEMBER_BLOCK_SCALARS, MemberMatrix(Int(words.unsafe_ptr()), 1, len(words), MEMBER_F64), False)
    _import_to(entry, MEMBER_BLOCK_FAMILY, MemberMatrix(Int(series.unsafe_ptr()), batch, n_obs, MEMBER_F32), False)
    _import_to(entry, FX_BLOCK_HW_COMPS, MemberMatrix(Int(comps.unsafe_ptr()), steps3, batch, MEMBER_F32), False)
    _import_to(entry, FX_BLOCK_HW_STATS, MemberMatrix(Int(stats.unsafe_ptr()), 4, batch, MEMBER_F32), False)
    _import_to(entry, FX_BLOCK_HW_FLAGS, MemberMatrix(Int(flags.unsafe_ptr()), 2, batch, MEMBER_I32), True)
    _ = len(words)
    _ = len(series)
    _ = len(comps)
    _ = len(stats)
    _ = len(flags)
    entry[].record.fitted = True


def _import_to(entry: MemberStatePtr, block: Int, view: MemberMatrix, done: Bool) raises:
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.block = block
    call.flags = MEMBER_IMPORT_DONE if done else 0
    call.classes = 0
    call.x = view
    _ = member_call(entry[].plan.member, MEMBER_OP_IMPORT, call)


def _fit_arima(a: _IP, q: _IP, devices: List[Int]) raises:
    """bindings/parallel_forecast_native_door.mojo `_fit_arima`, in its order: the class, exog (the schema's
    refusal), the model's own mode word, series_per_shard (the schema's); then THE SERIES SPLIT over several devices
    of a GPU column (`_fit_arima_split`), else the plain fit (the CPU column; one device under its plan)."""
    var entry = _state(q[_I_HANDLE])
    _refuse_class(_is(entry, "ARIMA"), "TypeError: fit_arima requires mojolearn.ARIMA")
    # (the identical-only `forecast_arima_mode_admit` was deleted by audit deleted-doors-audit, 2026-12-09: no caller)
    # (fast-refusals 2026-12-07: a `fast` library admits its own word, `_fast_word`; every series is fitted by its
    # own owner, so the split runs in `fast` too)
    var mode = _param(entry, "numeric_mode")
    comptime if MEMBER_ROUTE_MODE != 1:
        from parallel.parallel_classical_fn_entry_fast import _fast_word
        _fast_word(mode, "parallel ARIMA requires IDENTICAL numeric mode")
    else:
        if mode.kind != SCHEMA_VALUE_NONE and (mode.kind != SCHEMA_VALUE_TEXT or not plan_mode_admitted(
                mode.text, MODE_FAMILY_TSA)):
            raise Error("ValueError: parallel ARIMA requires IDENTICAL numeric mode")
    if _series_split(devices):
        _named(entry, "fit_arima")
        _fit_arima_split(entry, _series(a, q), devices, q[_I_WIDTH])
        return
    _fit_planned(entry, MemberMatrix(), _series(a, q), MemberMatrix(), devices, _COOPERATIVE)


def _fit_es(a: _IP, q: _IP, devices: List[Int]) raises:
    """bindings/parallel_forecast_native_door.mojo `_fit_hw`: the class; the process default mode (this function's
    schema serves both libraries since fast-refusals 2026-12-07: each series is its owner's own fit); series_per_shard (the schema's); the model's series (its constructor's
    endog, ts_num of them: the member's own fit checks them); THE SERIES SPLIT over several devices of a GPU column
    (`_fit_es_split`), else the plain fit."""
    var entry = _state(q[_I_HANDLE])
    _refuse_class(_is(entry, "ExponentialSmoothing"), "TypeError: requires mojolearn.ExponentialSmoothing")
    if _series_split(devices):
        _named(entry, "fit_exponential_smoothing")
        _fit_es_split(entry, devices, q[_I_WIDTH])
        return
    _fit_planned(entry, MemberMatrix(), MemberMatrix(), MemberMatrix(), devices, _COOPERATIVE)


# ---- the placement record (old-python-tools G4, 2026-12-08)


def _device_plan_log() raises -> Int:
    """The old bindings' `device_plan_log()` -> (plans, ranks) (bindings/device_plan_binding_pack.mojo
    `device_plan_log_binding` at 78147d0095), served by the core: `ranks` is the number of distinct owner ranks whose
    device an owner loop opened under a bound plan since the last take (core/device_plan.mojo `used`: the devices,
    logical or physical, that received work), `plan_sizes` / `plan_devices` the plans bound since the last take, in
    order (plan i is the next plan_sizes[i] entries of plan_devices). Both records are cleared, in the old order
    (ranks, then the plans). The device plan is ONE table per library (a SharedSlot), so this reads the work of every
    multi-GPU entry of the library (parallel_classical, parallel_ensemble, ...), as the old per-binding take did per
    binding. A public function: the caller reads where its multi-GPU calls ran (its one tool reader, the optional
    two-GPU job tools/dev/multi_gpu_checks.py, went with that job: lane w520-c1). Once per call: 64 rank flags
    and the log's words; no estimator, no device, no floating-point value."""
    var ranks = device_plan_ranks_take()
    var plans = device_plan_log_take()
    var n_plans = len(plans)
    var total = 0
    for i in range(n_plans):  # driver-loop: over the logged plans
        total += len(plans[i])
    var sizes = field_bytes(n_plans, MEMBER_I64)
    var ids = field_bytes(total, MEMBER_I64)
    var sp = _I64P(unsafe_from_address=Int(sizes.unsafe_ptr()))
    var ip = _I64P(unsafe_from_address=Int(ids.unsafe_ptr()))
    var at = 0
    for i in range(n_plans):  # driver-loop: over the logged plans
        sp[i] = Int64(len(plans[i]))
        for r in range(len(plans[i])):  # driver-loop: over a logged plan's ranks
            ip[at] = Int64(plans[i][r])
            at += 1
    var fields = List[ResultArray]()
    fields.append(field_vector(String("plan_sizes"), MEMBER_I64, n_plans, sizes^))
    fields.append(field_vector(String("plan_devices"), MEMBER_I64, total, ids^))
    fields.append(field_i64(String("ranks"), ranks))
    return fields_mint(fields^)


# ---- the entries


def parallel_classical_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                                   result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The 19 drivers that take an estimator (module note), and operation 19 the device plans' placement record
    (`_device_plan_log`); answers 0, or the minted RESULT, in the result word."""
    try:
        if (na != PC_FN_ADDRESSES or np != PC_FN_INTS or nf != PC_FN_FLOATS or aa == 0 or pp == 0 or ff == 0
                or result == 0):
            raise Error("RuntimeError: parallel_classical function entry: the request layout differs")
        if operation < 0 or operation >= PC_FN_OPERATION_COUNT:
            raise Error("RuntimeError: unknown parallel_classical function " + String(operation))
        if operation == PC_FN_DEVICE_PLAN_LOG:
            # no estimator and no devices: the placement record only (`_device_plan_log`)
            _IP(unsafe_from_address=result)[] = _device_plan_log()
            return 0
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
    numeric_mode the constant 'identical'). The parallel rule on numeric_mode (None or the library's own word; the
    identical library's refusal "parallel resampling requires IDENTICAL numeric mode") is checked first here; this entry admits the devices, binds the plan and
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
        # fast-refusals (2026-12-07): the numeric_mode word (int RS_FN_INTS + 1: 1 'identical', 2 'fast', else
        # absent) is this library's own word or absent (compile time). The schema spells both words since the
        # owners run in `fast` too (resample/multi_gpu.mojo); the identical library refuses 'fast' in its old words.
        var word = q[RS_FN_INTS + 1]
        comptime if MEMBER_ROUTE_MODE == 1:
            if word == 2:
                raise Error("ValueError: parallel resampling requires IDENTICAL numeric mode")
        else:
            if word == 1:
                raise Error(String(MEMBER_ROUTE_IDENTICAL_ELSEWHERE_TEXT))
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
