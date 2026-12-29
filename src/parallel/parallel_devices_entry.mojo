# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ESTIMATOR'S `devices`: THE MULTI-DEVICE DRIVERS' ENTRY (lane w520-d2, 2026-12-20; audited and fixed by lane
w520-d2a; Andrew: "I DO NOT WANT DUPLICATES." "things that can should be parameters should be parameters.";
docs/plans/NO_DUPLICATES_2026-12-20.md section 2.1, P1).

WHAT THIS REPLACES. The 35 public functions of `parallel_classical` (19 that took an estimator), `parallel_ensemble`,
`parallel_forecasting`, `parallel_gaussian_process`, `parallel_graph` and `parallel_preprocessing`, served by the
deleted entries `mojolearn.parallel.classical.v1` (parallel/parallel_classical_fn_entry.mojo) and
`mojolearn.parallel.functions.v1` (parallel/parallel_fn_entry.mojo), recoverable at 064887f131. Each was the estimator's
own fit or method run another way. Now the estimator takes `devices` (and its shard width) as constructor parameters,
resolved once into its record (core/member_devices.mojo), and every fit form and method of a state with devices reaches
THIS entry, `mojolearn.parallel.devices.v1`, with the call the front prepared: a fit or partial step and a fit output
from core/member_state_ops.mojo `member_state_fit`, a RESULT fit from `member_state_fit_result`, a method from the C
front (capi/mojolearn_core_capi.mojo) and core/member_host_door.mojo `member_host_call_result`.
`parallel_classical.device_plan_log` stays as the top-level `device_plan_log` (`mojolearn.parallel.plan_log.v1` below).

THE DRIVERS (chosen by the estimator's class and the call's method; every other method of such an estimator runs as
its ordinary call, on one device):
  cooperative: the device list bound to the calling thread (core/device_plan.mojo `device_plan_enter`) around the
    estimator's own fit or call, released whatever happens; the families split their rows, histograms or trees over
    the plan themselves. Fits: LogisticRegression, LinearRegression, Ridge, PCA, TruncatedSVD, Lasso, ElasticNet,
    KMeans, SVC, SVR, NuSVC, NuSVR, GaussianProcessRegressor, DBSCAN, GaussianMixture, HDBSCAN, Cholesky, KernelRidge, Nystroem,
    GradientBoosting(+Classifier, +Regressor), OrderedRMSE, ExperimentalTwoLevelFeatureFreq, IsolationForest,
    AgglomerativeClustering, SpectralClustering, UMAP (and ARIMA / ExponentialSmoothing of one series). Methods: SVC /
    SVR predict and decision_function, the regressor's predict (and its std), the mixture's predict, predict_proba and
    score_samples, Cholesky's solve, KernelRidge's predict, Nystroem's transform, IsolationForest's score_samples,
    decision_function and predict, UMAP's transform. The estimator's own fit runs with ITS OWN call, sample_weight
    included (lane w520-d2a, item 4: the deleted functions dropped it, and w520-d2 refused it; the families weight
    their rows before the planned reduction, so the weighted fit is the one-device weighted fit).
  shard (parallel/parallel_devices_shard.mojo): the forests' fit (tree-ID ranges), the scalers' fit (column blocks,
    StandardScaler's sample_weight carried to every block), the Gaussian process classifier's fit (class ranges),
    RBFSampler's transform, the scalers' transform and inverse_transform and the classifier's predict / predict_proba
    (row blocks), the forecasters' fits over several series and their predict / forecast (series ranges).
  kept (parallel/parallel_devices_kept.mojo; lane w540-p4, NO_DUPLICATES P4: were the classes the retired forest predictor holder,
    the retired parallel query holder, the retired reference-sharded k-NN holder and the retired distributed IVF holder): the forests' predict / predict_proba (a fitted
    copy per fit and device list whose groves pool spans the devices), the neighbors' kneighbors, radius_neighbors,
    predict, predict_proba and KernelDensity's score_samples (row blocks of rows_per_shard rows, or the fitted rows
    split into reference blocks of reference_rows_per_shard rows), IVFIndex's search (the index's parts on the
    devices). Each keeps its per-device state between calls, made once per fit.

ONE DEVICE (lane w520-d2a, item 8) never reaches this entry: a list of one device (device 0) resolves to no `devices`
(core/member_devices.mojo `_one_device`), so the estimator's fit and calls take the ordinary path, the same
instructions as devices=None, no plan bound: the same answer by construction. Every request here has two devices or
more. THE NESTED PLAN (item 2): a meta-estimator whose nested
estimators named devices (core/member_devices.mojo `devices_nested`) runs its own fit and calls with their plan bound,
so every nested fit and call it makes on its thread reads it.

NEVER SILENTLY ON ONE DEVICE (item 4). Where a list of several devices meets a call the drivers cannot spread (a
multi-output forest fit, an ARIMA fit or forecast with regressors, a row-block call whose X or output is not a dense
host matrix, a scaler's partial_fit, a RESULT fit of a shard-split class), the call is refused in words that name the
reason and `devices=None`; it never runs on one device behind the caller's back.

Every other refusal is the deleted drivers' own, in its words and order (the mode rule, the per-driver checks), except
the class check, which the estimator's own call makes unnecessary.

THE CPU LIBRARY never reaches this entry (core/member_devices.mojo: `devices` is resolved to nothing there; the
estimator's ordinary fit and methods run). `fast`: the mode rule of a `fast` library is the marked module
parallel/parallel_devices_fast.mojo, imported only inside `comptime if MEMBER_ROUTE_MODE != 1` branches.

CARE: once per call: the device words (k), one plan bind and release, ONE member fit or call (the cooperative route) or
the shard driver's own units. Nothing per row or element here. State: none of its own (the twin cache is
core/par_twin_cache.mojo's): a CPU and a GPU library may both compile this file.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_OP_FIT, MEMBER_OP_PARTIAL_FIT, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA,
    MEMBER_OP_DECISION, MEMBER_OP_TRANSFORM, MEMBER_OP_INVERSE_TRANSFORM, MEMBER_OP_PREDICT_STD,
    MEMBER_OP_SCORE_SAMPLES, MEMBER_FAMILY_QUERY, MEMBER_I64,
)
from core.member_state_entry import MemberStatePtr
from core.member_state_ops import member_state_fit_here, member_state_fit_result_here
from core.member_host_door import member_host_call
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT
from core.member_schema_cache import schema_estimator_ref
from core.result_store import ResultArray
from core.host_ran import HOST_RAN_REPORTS
from core.result_array import result_ran_on_cpu
from core.fn_entry_kit import fields_mint, field_bytes, field_i64, field_vector
from core.member_devices import (
    MemberDevicesRequest, MEMBER_DEVICES_FIT, MEMBER_DEVICES_CALL, MEMBER_DEVICES_FIT_RESULT, MEMBER_DEVICES_ADDRESSES,
    MEMBER_DEVICES_INTS,
)
from core.device_plan import (
    device_plan_enter, device_plan_exit, device_plan_ranks_take, device_plan_log_take, DEVICE_PLAN_WORKER,
    DEVICE_PLAN_CHOLESKY,
)
from core.kernel_admit_words import kernel_svm_classifier_class, kernel_svm_regressor_class
from core.mode_answer import MODE_FAMILY_LINALG, MODE_FAMILY_KERNEL, MODE_FAMILY_TSA
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from core.device_route import VENDOR_METAL
from parallel.parallel_plan_run import PLAN_VENDOR_REFUSAL, plan_mode_admitted, plan_one_gpu_admits
from parallel.parallel_classical_plan import pc_devices_admit
from parallel.parallel_devices_shard import (
    devices_fit_forest, devices_fit_scaler, devices_fit_gpc, devices_rows_call, devices_fit_arima_split,
    devices_fit_es_split, devices_series_call, devices_int_value, devices_param, devices_forest_unchanged,
)
from parallel.parallel_devices_kept import (
    devices_forest_predict, devices_neighbors_call, devices_ivf_search, devices_forest_class,
    devices_neighbors_class, DEVICES_IVF_SEARCH,
)

#: the drivers' entry table (core/member_devices.mojo MEMBER_DEVICES_TABLE; routed by parallel/function_rows_devices.mojo)
comptime PAR_DEVICES_ABI = "mojolearn.parallel.devices.v1"
comptime PAR_DEVICES_OPERATION_COUNT = 1
comptime PAR_DEVICES_OPERATIONS = "0 devices_call -"  # (the one operation, as text: tools/ops/check_hand_numbers.py)
#: the placement record's table (core/schema/functions/runtime.json `device_plan_log`): one operation, no request
comptime PAR_PLAN_LOG_ABI = "mojolearn.parallel.plan_log.v1"
comptime PAR_PLAN_LOG_OPERATION_COUNT = 1
comptime PAR_PLAN_LOG_OPERATIONS = "0 device_plan_log -"

#: the ARIMA member's forecast query and the ExponentialSmoothing member's (core/schema/forecast.json "forecast"
#: query 0; core/schema/forecast_x.json "forecast" query 1)
comptime _ARIMA_QUERY_FORECAST = 0
comptime _HW_QUERY_FORECAST = 1

comptime _IP = MutPointer[Int, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _ReqP = MutPointer[MemberDevicesRequest, MutUntrackedOrigin]
comptime _CallP = MutPointer[MemberCall, MutUntrackedOrigin]
comptime _KeysP = MutPointer[List[String], MutUntrackedOrigin]
comptime _ValuesP = MutPointer[List[SchemaValue], MutUntrackedOrigin]
comptime _KeptP = MutPointer[List[ResultArray], MutUntrackedOrigin]

#: the device families a cooperative driver's plan drives (every family but Cholesky); the kernel methods and
#: Cholesky add Cholesky's
comptime _COOPERATIVE = DEVICE_PLAN_WORKER
comptime _DIRECT = DEVICE_PLAN_WORKER | DEVICE_PLAN_CHOLESKY


# ---- the shared steps


def _devices(words: List[Float64]) raises -> List[Int]:
    """The state's resolved `devices` as typed indices: each an integral value, at least one, none negative, none
    repeated, in the old pool's words (parallel/parallel_classical_plan.mojo `pc_devices_admit`); then the installed
    vendor's rule (an Apple GPU has one device, 0; device 0 once per rank on the thread of the verify's multi-driver
    check: parallel/parallel_plan_run.mojo `plan_one_gpu_admits`). Once per call, k words."""
    var found = pc_devices_admit(words)
    comptime if MEMBER_ROUTE_VENDOR == VENDOR_METAL:
        if not plan_one_gpu_admits(found):
            raise Error(PLAN_VENDOR_REFUSAL)
    return found^


def _plan_enter(devices: List[Int], families: Int) raises -> Bool:
    """Bind `devices` to the calling thread for `families` (core/device_plan.mojo); True when a plan was bound. The
    CPU column reads no plan: nothing bound there."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return False
    else:
        device_plan_enter(devices, families)
        return True


def _plan_exit(bound: Bool) raises:
    if bound:
        device_plan_exit()


def _identical_word(entry: MemberStatePtr, refusal: String) raises:
    """The drivers' `optional` mode policy of the model's own word: absent, or exactly 'identical'. In a `fast`
    library (compile time): `_fast_word`."""
    var mode = devices_param(entry, "numeric_mode")
    comptime if MEMBER_ROUTE_MODE != 1:
        from parallel.parallel_devices_fast import _fast_word
        _fast_word(mode, refusal)
        return
    if mode.kind == SCHEMA_VALUE_NONE:
        return
    if mode.kind != SCHEMA_VALUE_TEXT or mode.text != "identical":
        raise Error("ValueError: " + refusal)


def _answered_word(entry: MemberStatePtr, refusal: String, family: Int) raises:
    """The direct drivers' rule: absent, 'identical', or 'fast' where the identical set answers it for the door
    `family` (core/mode_answer.mojo). In a `fast` library (compile time): `_fast_word`."""
    var mode = devices_param(entry, "numeric_mode")
    comptime if MEMBER_ROUTE_MODE != 1:
        from parallel.parallel_devices_fast import _fast_word
        _fast_word(mode, refusal)
        return
    if mode.kind == SCHEMA_VALUE_NONE:
        return
    if mode.kind != SCHEMA_VALUE_TEXT or not plan_mode_admitted(mode.text, family):
        raise Error("ValueError: " + refusal)


def _direct_class(name: String) -> Bool:
    """The classes whose plan also drives the multi-device Cholesky (the kernel methods and Cholesky: `_DIRECT`)."""
    return name == "Cholesky" or name == "KernelRidge" or name == "Nystroem"


def _member_reads_devices(name: String) -> Bool:
    """The members that read the device list from their call too (core/member_abi.mojo `MemberCall.devices`):
    IsolationForest keeps it; the boosting and graph families as the deleted `_coop_fit` handed it."""
    return (name == "GradientBoosting" or name == "GradientBoostingClassifier" or name == "GradientBoostingRegressor"
            or name == "OrderedRMSE" or name == "ExperimentalTwoLevelFeatureFreq" or name == "IsolationForest"
            or name == "AgglomerativeClustering" or name == "SpectralClustering" or name == "UMAP")


def _one_device_families(name: String) -> Int:
    return _DIRECT if _direct_class(name) else _COOPERATIVE


def _nested_families(entry: MemberStatePtr) -> Int:
    """THE NESTED PLAN's families: `_DIRECT` when a nested estimator is a kernel method or Cholesky, else
    `_COOPERATIVE`. A scan of the nested estimators' classes, once per call of such a meta-estimator."""
    ref record = entry[].record
    for u in range(len(record.nested_index)):  # small-loop(the nested estimators)
        try:
            if _direct_class(schema_estimator_ref(record.nested_index[u])[].name):
                return _DIRECT
        except:
            pass  # an index outside the table: not a kernel method
    return _COOPERATIVE


def _several(name: String, what: String) -> Error:
    """THE REFUSAL of a call several devices cannot spread (module note NEVER SILENTLY ON ONE DEVICE)."""
    return Error("NotImplementedError: " + name + " " + what + " over several devices; pass devices=None to run it "
        + "on one device")


# ---- the request's call, as the front prepared it


def _plain_fit(entry: MemberStatePtr, r: _ReqP) raises:
    """The state's own fit (or partial step) with the prepared call (core/member_state_ops.mojo
    `member_state_fit_here`, as the named call runs it; never `member_state_fit`, which would route it back here)."""
    ref call = _CallP(unsafe_from_address=r[].call)[]
    ref keys = _KeysP(unsafe_from_address=r[].keys)[]
    ref values = _ValuesP(unsafe_from_address=r[].values)[]
    member_state_fit_here(entry, call, r[].operation, r[].rows, r[].cols, keys, values)


def _plain_call(entry: MemberStatePtr, r: _ReqP) raises:
    """The state's own method with the prepared call (core/member_host_door.mojo `member_host_call`, as the named call
    runs it: its keywords, second output, kept outputs, X written back, outputs decided)."""
    ref call = _CallP(unsafe_from_address=r[].call)[]
    ref keys = _KeysP(unsafe_from_address=r[].keys)[]
    ref values = _ValuesP(unsafe_from_address=r[].values)[]
    ref kept = _KeptP(unsafe_from_address=r[].kept)[]
    member_host_call(entry[].plan, entry[].record, r[].operation, call, keys, values, r[].second, kept, r[].x_inout,
                     r[].decided)


def _plain_fit_result(entry: MemberStatePtr, r: _ReqP) raises:
    """The state's own RESULT fit (core/member_state_ops.mojo `member_state_fit_result_here`), its answer in the
    request."""
    ref call = _CallP(unsafe_from_address=r[].call)[]
    ref keys = _KeysP(unsafe_from_address=r[].keys)[]
    ref values = _ValuesP(unsafe_from_address=r[].values)[]
    ref kept = _KeptP(unsafe_from_address=r[].kept)[]
    r[].noticed = member_state_fit_result_here(entry, call, r[].query, r[].sparse, keys, values, kept)


def _coop(entry: MemberStatePtr, r: _ReqP, form: Int, devices: List[Int], families: Int,
          member_devices: Bool) raises:
    """THE COOPERATIVE ROUTE: the plan bound around the state's own fit, call or RESULT fit (`form`), released in every
    case. `member_devices`: the member reads the list from its call too (`_member_reads_devices`)."""
    ref call = _CallP(unsafe_from_address=r[].call)[]
    var bound = _plan_enter(devices, families)
    try:
        if member_devices:
            call.devices = Int(devices.unsafe_ptr())
            call.device_count = len(devices)
        if form == MEMBER_DEVICES_FIT:
            _plain_fit(entry, r)
        elif form == MEMBER_DEVICES_FIT_RESULT:
            _plain_fit_result(entry, r)
        else:
            _plain_call(entry, r)
    finally:
        if member_devices:
            call.devices = 0
            call.device_count = 0
        _plan_exit(bound)
    _ = len(devices)  # read through call.devices by the member


def _coop_fit(entry: MemberStatePtr, r: _ReqP, devices: List[Int], families: Int, member_devices: Bool) raises:
    _coop(entry, r, MEMBER_DEVICES_FIT, devices, families, member_devices)


def _coop_call(entry: MemberStatePtr, r: _ReqP, devices: List[Int], families: Int, member_devices: Bool) raises:
    _coop(entry, r, MEMBER_DEVICES_CALL, devices, families, member_devices)


# ---- the fits


def _km_admit(entry: MemberStatePtr) raises:
    """The kernel methods' rule (bindings/kernel_methods_native_door.mojo `_km_par_admit`): the mode, then the
    laplacian kernel's refusal."""
    _answered_word(entry, "parallel kernel methods require IDENTICAL numeric mode", MODE_FAMILY_KERNEL)
    var kernel = devices_param(entry, "kernel")
    if kernel.kind == SCHEMA_VALUE_TEXT and kernel.text == "laplacian":
        raise Error("ValueError: parallel kernel methods refuse kernel='laplacian' by name: its L1 "
                    + "distance matrix is not computed across several devices; use another kernel or the "
                    + "single-device estimator")


def _split_fit_class(name: String) -> Bool:
    """The classes whose fit over several devices is a SPLIT of their own fit into fresh copies (the shard drivers):
    no bound plan reaches it, so a partial step or a RESULT fit of theirs cannot be spread."""
    return (name == "StandardScaler" or name == "MinMaxScaler" or name == "RandomForestClassifier"
            or name == "RandomForestRegressor" or name == "ExtraTreesClassifier" or name == "ExtraTreesRegressor"
            or name == "GaussianProcessClassifier")


def _fit_output_split(entry: MemberStatePtr, r: _ReqP, devices: List[Int]) raises -> Bool:
    """A fit OUTPUT (fit_transform) of a class whose transform is split by row blocks (StandardScaler, MinMaxScaler,
    RBFSampler): the fit over the devices with no output (the scalers' column blocks; RBFSampler's own fit, which draws
    its weights), then the transform by row blocks into the fit output's dst (`devices_rows_call`), as the one-device
    fit output is its fit then its transform. False for any other fit."""
    ref call = _CallP(unsafe_from_address=r[].call)[]
    ref name = entry[].record.name
    if call.fit_output == 0 or not (name == "StandardScaler" or name == "MinMaxScaler" or name == "RBFSampler"):
        return False
    if call.dsts != 0 or not call.dst.given():
        raise _several(name, "fit_transform without one output buffer")
    var dst = call.dst
    var x_view = call.x  # the X the C front admitted (the fit door replaces call.x by casts in its own frame)
    var fit_output = call.fit_output
    var keyword_output = call.keyword_output
    call.fit_output = 0
    call.dst = MemberMatrix()
    try:
        if name == "RBFSampler":
            _plain_fit(entry, r)
        else:
            devices_fit_scaler(entry, call, devices)
    finally:
        call.fit_output = fit_output
        call.dst = dst
    var transform = MemberCall(entry[].plan.route, entry[].state)
    transform.x = x_view
    transform.dst = dst
    transform.keyword_output = keyword_output
    # the transform takes no keyword (the fit's keywords are the fit's: the one-device fit output runs the operation
    # with none)
    var keys = List[String]()
    var values = List[SchemaValue]()
    var width = 0
    if name == "RBFSampler":
        _identical_word(entry, "parallel RBFSampler requires IDENTICAL numeric mode")
        width = devices_int_value(entry, "rows_per_shard", 4096)
        if width < 1:
            raise Error("ValueError: rows_per_shard must be a positive int")
    _ = devices_rows_call(entry, entry[].handle, MEMBER_OP_TRANSFORM, transform, keys, values, MemberMatrix(), devices,
                          width)
    return True


def _fit(entry: MemberStatePtr, r: _ReqP, devices: List[Int]) raises:
    """The state's fit over several `devices` (module note), by its class."""
    ref call = _CallP(unsafe_from_address=r[].call)[]
    ref name = entry[].record.name
    if r[].operation == MEMBER_OP_PARTIAL_FIT:
        # a partial step continues the state's own fit: the plan bound around it; a split fit cannot continue in
        # copies (the column blocks were fitted whole), so it is refused rather than run on one device
        if _split_fit_class(name):
            raise _several(name, "partial_fit")
        _coop_fit(entry, r, devices, _one_device_families(name), _member_reads_devices(name))
        return
    if _fit_output_split(entry, r, devices):
        return
    if name == "LogisticRegression":
        _identical_word(entry, "parallel fit_logistic requires IDENTICAL numeric mode")
        _coop_fit(entry, r, devices, _COOPERATIVE, False)
    elif name == "LinearRegression" or name == "Ridge" or name == "PCA" or name == "TruncatedSVD":
        _identical_word(entry, "parallel fit_gram_estimator requires IDENTICAL numeric mode")
        # the `gram` check (bindings/parallel_public_native_door.mojo:415-421), in its order
        if call.x.given() and call.x.cols < 1:
            raise Error("ValueError: parallel Gram requires at least one feature")
        if name == "LinearRegression" and call.y.cols > 1 and len(devices) > 1:
            # (lane w935a: several targets are one singular value decomposition, which reads no device plan)
            raise _several(name, "fit of several targets")
        if name == "LinearRegression" and len(devices) > 1:
            var singular = devices_param(entry, "singular_values")
            if singular.number != 0.0 or singular.integer != 0:
                raise _several(name, "fit with singular_values=True")  # (lane w1107: the same decomposition)
        if name == "PCA":
            # PCA._DENSE_SOLVERS = ("full",) (bindings/mojolearn/decomposition.py:169)
            var solver = devices_param(entry, "svd_solver")
            if solver.kind == SCHEMA_VALUE_TEXT and solver.text == "full" and call.x.rows < call.x.cols:
                raise Error("ValueError: parallel full PCA currently requires the tall TSQR route")
        _coop_fit(entry, r, devices, _COOPERATIVE, False)
    elif name == "KMeans":
        _identical_word(entry, "parallel fit_kmeans requires IDENTICAL numeric mode")
        # the `kmeans` check (bindings/parallel_public_native_door.mojo:422-430)
        var metric = devices_param(entry, "metric")
        if metric.kind != SCHEMA_VALUE_NONE and (metric.kind != SCHEMA_VALUE_TEXT or metric.text != "euclidean"):
            raise Error("ValueError: parallel KMeans requires metric='euclidean'")
        var factor = devices_param(entry, "oversampling_factor")
        if factor.kind != SCHEMA_VALUE_NONE and factor.number != 2.0:
            raise Error("ValueError: parallel KMeans requires the default oversampling_factor")
        _coop_fit(entry, r, devices, _COOPERATIVE, False)
    elif name == "Lasso" or name == "ElasticNet":
        # mode policy `default`: this library's mode. A `fast` library's fit over the plan is its covariance form (the
        # Gram matrix's rows summed over the devices) or, for precompute=False, its row sweeps
        # (solver/impl/cd_fast.mojo `cd_fast_covariance_route`)
        _coop_fit(entry, r, devices, _COOPERATIVE, False)
    elif kernel_svm_classifier_class(name) or kernel_svm_regressor_class(name):
        _identical_word(entry, "parallel fit_svm requires IDENTICAL numeric mode")
        _coop_fit(entry, r, devices, _COOPERATIVE, False)
    elif name == "GaussianProcessRegressor":
        _identical_word(entry, "parallel fit_gaussian_process requires IDENTICAL numeric mode")
        _coop_fit(entry, r, devices, _COOPERATIVE, False)
    elif name == "DBSCAN":
        _identical_word(entry, "parallel fit_dbscan requires IDENTICAL numeric mode")
        _coop_fit(entry, r, devices, _COOPERATIVE, False)
    elif name == "GaussianMixture":
        _identical_word(entry, "parallel fit_gaussian_mixture requires IDENTICAL numeric mode")
        _coop_fit(entry, r, devices, _COOPERATIVE, False)
    elif name == "HDBSCAN":
        _identical_word(entry, "parallel fit_hdbscan requires IDENTICAL numeric mode")
        _coop_fit(entry, r, devices, _COOPERATIVE, False)
    elif name == "Cholesky":
        _answered_word(entry, "parallel Cholesky requires IDENTICAL numeric mode", MODE_FAMILY_LINALG)
        _coop_fit(entry, r, devices, _DIRECT, False)
    elif name == "KernelRidge" or name == "Nystroem":
        _km_admit(entry)
        if name == "KernelRidge" and not call.y.supplied():
            raise Error("ValueError: KernelRidge fit requires y")
        _coop_fit(entry, r, devices, _DIRECT, False)
    elif name == "ARIMA":
        # the mode rule (`_answered_word` of the TSA door: fast-refusals 2026-12-07, a `fast` library admits its own
        # word; every series is fitted by its own owner, so the split runs in `fast` too); then THE SERIES SPLIT over
        # the devices; one series is one unit, fitted under the plan as one call
        _answered_word(entry, "parallel ARIMA requires IDENTICAL numeric mode", MODE_FAMILY_TSA)
        if devices_fit_arima_split(entry, call, devices, _KeysP(unsafe_from_address=r[].keys)[],
                                   _ValuesP(unsafe_from_address=r[].values)[]):
            return
        _coop_fit(entry, r, devices, _COOPERATIVE, False)
    elif name == "ExponentialSmoothing":
        if devices_fit_es_split(entry, devices):
            return
        _coop_fit(entry, r, devices, _COOPERATIVE, False)
    elif (name == "GradientBoosting" or name == "GradientBoostingClassifier" or name == "GradientBoostingRegressor"
          or name == "OrderedRMSE" or name == "ExperimentalTwoLevelFeatureFreq"):
        # the boosting families' cooperative fit (gbdt_fit / ordered_rmse_fit): the fit's keyword arrays (eval_set) and
        # keywords (permutation) are the call's own; the member reads the device list from its call too
        _coop_fit(entry, r, devices, _COOPERATIVE, True)
    elif name == "IsolationForest" or name == "AgglomerativeClustering" or name == "SpectralClustering" or name == "UMAP":
        _coop_fit(entry, r, devices, _COOPERATIVE, True)
    elif (name == "RandomForestClassifier" or name == "RandomForestRegressor" or name == "ExtraTreesClassifier"
          or name == "ExtraTreesRegressor"):
        # the tree-ID ranges split a one-target fit; a forest's fit reads no device plan, so a multi-output fit is
        # refused rather than fitted on one device (lane w520-d2a: w520-d2 ran it under a plan nothing read)
        if devices_forest_unchanged(entry):
            _plain_fit(entry, r)  # (a warm fit that grows no tree)
        elif not devices_fit_forest(entry, call, devices):
            raise _several(name, "fit of several targets")
    elif name == "StandardScaler" or name == "MinMaxScaler":
        devices_fit_scaler(entry, call, devices)
    elif name == "GaussianProcessClassifier":
        if not devices_fit_gpc(entry, call, devices):
            _coop_fit(entry, r, devices, _COOPERATIVE, False)  # (a y of several columns: the member's own refusal)
    else:
        # an estimator whose fit has no multi-device driver (RBFSampler: its transform is split, its fit draws the
        # random weights): its ordinary fit
        _plain_fit(entry, r)


def _fit_result(entry: MemberStatePtr, r: _ReqP, devices: List[Int]) raises:
    """A RESULT fit over several `devices` (core/member_state_ops.mojo `member_state_fit_result`: a fit whose output is a
    RESULT, a sparse X's fit output): the plan bound around the state's own RESULT fit; refused for a class whose fit
    over several devices is a split into copies, which no plan reaches."""
    ref name = entry[].record.name
    if _split_fit_class(name):
        raise _several(name, "fit with a RESULT output")
    _coop(entry, r, MEMBER_DEVICES_FIT_RESULT, devices, _one_device_families(name), _member_reads_devices(name))


# ---- the methods


def _call(entry: MemberStatePtr, r: _ReqP, devices: List[Int]) raises:
    """The state's method over several `devices` (module note), by its class and method; every other method its
    ordinary call."""
    ref call = _CallP(unsafe_from_address=r[].call)[]
    ref keys = _KeysP(unsafe_from_address=r[].keys)[]
    ref values = _ValuesP(unsafe_from_address=r[].values)[]
    ref name = entry[].record.name
    var handle = entry[].handle
    var op = r[].operation
    var query = call.block if (call.flags & MEMBER_FAMILY_QUERY) != 0 else -1
    # lane w540-p4 (NO_DUPLICATES P4): the drivers that keep per-device state between calls
    # (parallel/parallel_devices_kept.mojo; were the retired forest predictor holder, the retired parallel query holder, the retired reference-sharded k-NN holder and
    # the retired distributed IVF holder)
    if devices_forest_class(name) and query < 0 and (op == MEMBER_OP_PREDICT or op == MEMBER_OP_PREDICT_PROBA):
        ref forest_kept = _KeptP(unsafe_from_address=r[].kept)[]
        if devices_forest_predict(entry, handle, op, call, keys, values, r[].second, forest_kept, r[].x_inout,
                                  r[].decided, devices):
            return
    if devices_neighbors_class(name):
        ref query_kept = _KeptP(unsafe_from_address=r[].kept)[]
        if devices_neighbors_call(entry, handle, op, call, keys, values, r[].second, query_kept, devices):
            return
    if name == "IVFIndex" and op == MEMBER_OP_PREDICT and query == DEVICES_IVF_SEARCH:
        if devices_ivf_search(entry, handle, call, r[].second, devices):
            return
    if query < 0:
        if (op == MEMBER_OP_PREDICT and (kernel_svm_classifier_class(name) or kernel_svm_regressor_class(name))) or (
                op == MEMBER_OP_DECISION and kernel_svm_classifier_class(name)):
            _identical_word(entry, "parallel predict_svm requires IDENTICAL numeric mode")
            _coop_call(entry, r, devices, _COOPERATIVE, False)
            return
        if name == "GaussianProcessRegressor" and (op == MEMBER_OP_PREDICT or op == MEMBER_OP_PREDICT_STD):
            _identical_word(entry, "parallel predict_gaussian_process requires IDENTICAL numeric mode")
            _coop_call(entry, r, devices, _COOPERATIVE, False)
            return
        if name == "GaussianMixture" and (op == MEMBER_OP_PREDICT or op == MEMBER_OP_PREDICT_PROBA
                                          or op == MEMBER_OP_SCORE_SAMPLES):
            _identical_word(entry, "parallel predict_gaussian_mixture requires IDENTICAL numeric mode")
            if not entry[].record.fitted:
                raise Error("ValueError: GaussianMixture is not fitted")
            _coop_call(entry, r, devices, _COOPERATIVE, False)
            return
        if name == "Cholesky" and op == MEMBER_OP_PREDICT:
            _answered_word(entry, "parallel Cholesky requires IDENTICAL numeric mode", MODE_FAMILY_LINALG)
            if not entry[].record.fitted:
                raise Error("ValueError: Cholesky is not fitted")
            _coop_call(entry, r, devices, _DIRECT, False)
            return
        if (name == "KernelRidge" and op == MEMBER_OP_PREDICT) or (name == "Nystroem" and op == MEMBER_OP_TRANSFORM):
            _km_admit(entry)
            _coop_call(entry, r, devices, _DIRECT, False)
            return
        if name == "IsolationForest" and (op == MEMBER_OP_SCORE_SAMPLES or op == MEMBER_OP_DECISION
                                          or op == MEMBER_OP_PREDICT):
            _coop_call(entry, r, devices, _COOPERATIVE, True)
            return
        if name == "UMAP" and op == MEMBER_OP_TRANSFORM:
            _coop_call(entry, r, devices, _COOPERATIVE, True)
            return
        if name == "RBFSampler" and op == MEMBER_OP_TRANSFORM:
            _identical_word(entry, "parallel RBFSampler requires IDENTICAL numeric mode")
            var rows = devices_int_value(entry, "rows_per_shard", 4096)
            if rows < 1:
                raise Error("ValueError: rows_per_shard must be a positive int")
            if devices_rows_call(entry, handle, op, call, keys, values, r[].second, devices, rows):
                return
        if (name == "StandardScaler" or name == "MinMaxScaler") and (op == MEMBER_OP_TRANSFORM
                                                                     or op == MEMBER_OP_INVERSE_TRANSFORM):
            # every element's answer is its own column's statistics over its own value: one row block per device
            if devices_rows_call(entry, handle, op, call, keys, values, r[].second, devices, 0):
                return
        if name == "GaussianProcessClassifier" and (op == MEMBER_OP_PREDICT or op == MEMBER_OP_PREDICT_PROBA):
            if devices_rows_call(entry, handle, op, call, keys, values, r[].second, devices, 0):
                return
    var arima = name == "ARIMA"
    if (arima or name == "ExponentialSmoothing") and op == MEMBER_OP_PREDICT and (
            query < 0 or query == (_ARIMA_QUERY_FORECAST if arima else _HW_QUERY_FORECAST)):
        # predict, and the forecast query: THE SERIES SPLIT over the series twins (the deleted functions' two methods);
        # one series is one unit: the forecaster's own call under the plan
        if devices_series_call(entry, handle, call, keys, values, devices, arima):
            return
        _coop_call(entry, r, devices, _COOPERATIVE, False)
        return
    _plain_call(entry, r)


# ---- the entries


def parallel_devices_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                              result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """`mojolearn.parallel.devices.v1` (module note): address 0 the request (core/member_devices.mojo
    `MemberDevicesRequest`), int 0 its form (MEMBER_DEVICES_FIT / _CALL / _FIT_RESULT). The state is fitted in place,
    or the method writes the call's own outputs; the result word is 0."""
    _ = ff
    _ = nf
    try:
        if na != MEMBER_DEVICES_ADDRESSES or np != MEMBER_DEVICES_INTS or aa == 0 or pp == 0 or operation != 0:
            raise Error("RuntimeError: parallel devices entry: the request layout differs")
        var r = _ReqP(unsafe_from_address=_IP(unsafe_from_address=aa)[unsafe_offset=0])
        var form = _IP(unsafe_from_address=pp)[unsafe_offset=0]
        var entry = MemberStatePtr(unsafe_from_address=r[].state)
        var devices = _devices(entry[].record.devices)
        if entry[].record.devices_nested:
            # THE NESTED PLAN: the meta-estimator's own path with its nested estimators' plan bound (module note). (ONE
            # DEVICE never reaches this entry: core/member_devices.mojo `_one_device` resolves it to no devices)
            _coop(entry, r, form, devices, _nested_families(entry), False)
        elif form == MEMBER_DEVICES_FIT:
            _fit(entry, r, devices)
        elif form == MEMBER_DEVICES_FIT_RESULT:
            _fit_result(entry, r, devices)
        else:
            _call(entry, r, devices)
        if result != 0:
            _IP(unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def _device_plan_log() raises -> Int:
    """The placement record (old-python-tools G4, 2026-12-08): `ranks` the number of distinct owner ranks whose device
    an owner loop opened under a bound plan since the last take (core/device_plan.mojo `used`), `plan_sizes` /
    `plan_devices` the plans bound since the last take, in order (plan i is the next plan_sizes[i] entries of
    plan_devices). Both records are cleared, in the old order (ranks, then the plans). The device plan is ONE table per
    library, so this reads the work of every multi-device fit and call of the library. Once per call: 64 rank flags and
    the log's words."""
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
        sp[unsafe_offset=i] = Int64(len(plans[i]))
        for k in range(len(plans[i])):  # driver-loop: over a logged plan's ranks
            ip[unsafe_offset=at] = Int64(plans[i][k])
            at += 1
    var fields = List[ResultArray]()
    fields.append(field_vector(String("plan_sizes"), MEMBER_I64, n_plans, sizes^))
    fields.append(field_vector(String("plan_devices"), MEMBER_I64, total, ids^))
    fields.append(field_i64(String("ranks"), ranks))
    comptime if HOST_RAN_REPORTS:  # (lane w930: the record is read from the host's own words; core/host_ran.mojo THE WORD)
        result_ran_on_cpu(fields, String("the placement record is read from the host's own words"))
    return fields_mint(fields^)


def parallel_plan_log_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                               result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """`mojolearn.parallel.plan_log.v1`: operation 0 the placement record (`_device_plan_log`); no request words are
    read. Answers the minted RESULT in the result word."""
    _ = aa
    _ = na
    _ = pp
    _ = np
    _ = ff
    _ = nf
    try:
        if operation != 0 or result == 0:
            raise Error("RuntimeError: unknown placement record operation " + String(operation))
        _IP(unsafe_from_address=result)[] = _device_plan_log()
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
