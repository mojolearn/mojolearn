# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ESTIMATOR'S `devices`: THE MULTI-DEVICE DRIVERS' ENTRY (lane w520-d2, 2026-12-20; Andrew: "I DO NOT WANT
DUPLICATES." "things that can should be parameters should be parameters."; docs/plans/NO_DUPLICATES_2026-12-20.md
section 2.1, P1).

WHAT THIS REPLACES. The 35 public functions of `parallel_classical` (19 that took an estimator), `parallel_ensemble`,
`parallel_forecasting`, `parallel_gaussian_process`, `parallel_graph` and `parallel_preprocessing`, served by the
deleted entries `mojolearn.parallel.classical.v1` (parallel/parallel_classical_fn_entry.mojo) and
`mojolearn.parallel.functions.v1` (parallel/parallel_fn_entry.mojo), recoverable at the lane's base commit. Each was
the estimator's own fit or method run another way. Now the estimator takes `devices` (and its shard width) as
constructor parameters, and its own fit and methods reach THIS entry, `mojolearn.parallel.devices.v1`, from the C
library's named call when `devices` is given (core/member_devices.mojo: the request carries the call the front
prepared). `parallel_classical.device_plan_log` stays as the top-level `device_plan_log` (`mojolearn.parallel.plan_log.v1`
below): it reports on the library, not on an estimator.

THE DRIVERS (chosen by the estimator's class and the call's method; every other method of such an estimator runs as
its ordinary call, on one device):
  cooperative: the device list bound to the calling thread (core/device_plan.mojo `device_plan_enter`) around the
    estimator's own fit or call, released whatever happens; the families split their rows, histograms or trees over
    the plan themselves. Fits: LogisticRegression, LinearRegression, Ridge, PCA, TruncatedSVD, Lasso, ElasticNet,
    KMeans, SVC, SVR, GaussianProcessRegressor, DBSCAN, GaussianMixture, HDBSCAN, Cholesky, KernelRidge, Nystroem,
    GradientBoosting(+Classifier, +Regressor), OrderedRMSE, ExperimentalTwoLevelFeatureFreq, IsolationForest,
    AgglomerativeClustering, SpectralClustering, UMAP (and ARIMA / ExponentialSmoothing of one series). Methods: SVC /
    SVR predict and decision_function, the regressor's predict (and its std), the mixture's predict, predict_proba and
    score_samples, Cholesky's solve, KernelRidge's predict, Nystroem's transform, IsolationForest's score_samples,
    decision_function and predict, UMAP's transform.
  shard (parallel/parallel_devices_shard.mojo): the forests' fit (tree-ID ranges), the scalers' fit (column blocks),
    the Gaussian process classifier's fit (class ranges), RBFSampler's transform, the scalers' transform and
    inverse_transform and the classifier's predict / predict_proba (row blocks), the forecasters' fits over several
    series and their predict / forecast (series ranges).
Every refusal is the deleted drivers' own, in its words and order (the mode rule, the per-driver checks), except the
class check, which the estimator's own call makes unnecessary. A sample_weight the deleted driver did not pass on is
refused in words rather than dropped.

THE CPU LIBRARY never reaches this entry (core/member_devices.mojo `member_devices_words`: `devices` does not apply
there; the estimator's ordinary fit and methods run). `fast`: the mode rule of a `fast` library is the marked module
parallel/parallel_devices_fast.mojo, imported only inside `comptime if MEMBER_ROUTE_MODE != 1` branches.

CARE: once per call: the state lookup, the device words (k), one plan bind and release, ONE member fit or call (the
cooperative route) or the shard driver's own units. Nothing per row or element here. State: none of its own (the twin
cache is core/par_twin_cache.mojo's): a CPU and a GPU library may both compile this file.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA, MEMBER_OP_DECISION,
    MEMBER_OP_TRANSFORM, MEMBER_OP_INVERSE_TRANSFORM, MEMBER_OP_PREDICT_STD, MEMBER_OP_SCORE_SAMPLES,
    MEMBER_FAMILY_QUERY, MEMBER_I64,
)
from core.member_state_entry import MemberStatePtr, member_state_find
from core.member_state_ops import member_state_fit
from core.member_host_door import member_host_call
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT
from core.member_schema_cache import schema_estimator_ref
from core.result_store import ResultArray
from core.fn_entry_kit import fields_mint, field_bytes, field_i64, field_vector
from core.member_devices import (
    MemberDevicesRequest, MEMBER_DEVICES_FIT, MEMBER_DEVICES_ADDRESSES, MEMBER_DEVICES_INTS,
)
from core.device_plan import (
    device_plan_enter, device_plan_exit, device_plan_ranks_take, device_plan_log_take, DEVICE_PLAN_WORKER,
    DEVICE_PLAN_CHOLESKY,
)
from core.mode_answer import MODE_FAMILY_LINALG, MODE_FAMILY_KERNEL, MODE_FAMILY_TSA
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from core.device_route import VENDOR_METAL
from parallel.parallel_plan_run import PLAN_VENDOR_REFUSAL, plan_mode_admitted, plan_one_gpu_admits
from parallel.parallel_classical_plan import pc_devices_admit
from parallel.parallel_devices_shard import (
    devices_fit_forest, devices_fit_scaler, devices_fit_gpc, devices_rows_call, devices_fit_arima_split,
    devices_fit_es_split, devices_series_call, devices_int_value,
)

#: the drivers' entry table (core/member_devices.mojo MEMBER_DEVICES_TABLE; routed by parallel/function_rows_devices.mojo)
comptime PAR_DEVICES_ABI = "mojolearn.parallel.devices.v1"
comptime PAR_DEVICES_OPERATION_COUNT = 1
#: the placement record's table (core/schema/functions/runtime.json `device_plan_log`): one operation, no request
comptime PAR_PLAN_LOG_ABI = "mojolearn.parallel.plan_log.v1"
comptime PAR_PLAN_LOG_OPERATION_COUNT = 1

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
    """The state's `devices` as typed indices: each an integral value, at least one, none negative, none repeated, in
    the old pool's words (parallel/parallel_classical_plan.mojo `pc_devices_admit`); then the installed vendor's rule
    (an Apple GPU has one device, 0; device 0 once per rank on the thread of the verify's multi-driver check:
    parallel/parallel_plan_run.mojo `plan_one_gpu_admits`). Once per call, k words."""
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


def _is(entry: MemberStatePtr, name: StaticString) -> Bool:
    return entry[].record.name == name


def _param(entry: MemberStatePtr, key: String) -> SchemaValue:
    """The state's value of parameter `key` (given, else its schema default; NONE when the state was not made by name
    or has no such parameter). Model-sized scans, once per read."""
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
        pass  # an index outside the table: no default
    return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))


def _identical_word(entry: MemberStatePtr, refusal: String) raises:
    """The drivers' `optional` mode policy of the model's own word: absent, or exactly 'identical'. In a `fast`
    library (compile time): `_fast_word`."""
    var mode = _param(entry, "numeric_mode")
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
    var mode = _param(entry, "numeric_mode")
    comptime if MEMBER_ROUTE_MODE != 1:
        from parallel.parallel_devices_fast import _fast_word
        _fast_word(mode, refusal)
        return
    if mode.kind == SCHEMA_VALUE_NONE:
        return
    if mode.kind != SCHEMA_VALUE_TEXT or not plan_mode_admitted(mode.text, family):
        raise Error("ValueError: " + refusal)


def _no_weights(call: MemberCall, name: String) raises:
    """A fit whose deleted driver passed no sample_weight on (LogisticRegression, Lasso, ElasticNet,
    GaussianProcessRegressor, GaussianMixture, HDBSCAN, Cholesky, the kernel methods, ARIMA): refused in words, never
    dropped."""
    if call.weights.given():
        raise Error("NotImplementedError: " + name + ".fit over several devices takes no sample_weight; pass "
            + "devices=None to fit the weighted rows on one device")


# ---- the request's call, as the front prepared it


def _plain_fit(entry: MemberStatePtr, r: _ReqP) raises:
    """The state's own fit with the prepared call (core/member_state_ops.mojo `member_state_fit`, as the named call
    runs it)."""
    ref call = _CallP(unsafe_from_address=r[].call)[]
    ref keys = _KeysP(unsafe_from_address=r[].keys)[]
    ref values = _ValuesP(unsafe_from_address=r[].values)[]
    member_state_fit(entry, call, MEMBER_OP_FIT, r[].rows, r[].cols, keys, values)


def _plain_call(entry: MemberStatePtr, r: _ReqP) raises:
    """The state's own method with the prepared call (core/member_host_door.mojo `member_host_call`, as the named call
    runs it: its keywords, second output, kept outputs, X written back, outputs decided)."""
    ref call = _CallP(unsafe_from_address=r[].call)[]
    ref keys = _KeysP(unsafe_from_address=r[].keys)[]
    ref values = _ValuesP(unsafe_from_address=r[].values)[]
    ref kept = _KeptP(unsafe_from_address=r[].kept)[]
    member_host_call(entry[].plan, entry[].record, r[].operation, call, keys, values, r[].second, kept, r[].x_inout,
                     r[].decided)


def _coop_fit(entry: MemberStatePtr, r: _ReqP, devices: List[Int], families: Int, member_devices: Bool) raises:
    """THE COOPERATIVE FIT: the plan bound around the state's own fit, released in every case. `member_devices`: the
    member reads the list from its call too (core/member_abi.mojo `MemberCall.devices`: IsolationForest keeps it; the
    boosting and graph families as the deleted `_coop_fit` handed it)."""
    ref call = _CallP(unsafe_from_address=r[].call)[]
    var bound = _plan_enter(devices, families)
    try:
        if member_devices:
            call.devices = Int(devices.unsafe_ptr())
            call.device_count = len(devices)
        _plain_fit(entry, r)
    finally:
        if member_devices:
            call.devices = 0
            call.device_count = 0
        _plan_exit(bound)
    _ = len(devices)  # read through call.devices by the member's fit


def _coop_call(entry: MemberStatePtr, r: _ReqP, devices: List[Int], families: Int, member_devices: Bool) raises:
    """THE COOPERATIVE METHOD: the plan bound around the state's own call, released in every case."""
    ref call = _CallP(unsafe_from_address=r[].call)[]
    var bound = _plan_enter(devices, families)
    try:
        if member_devices:
            call.devices = Int(devices.unsafe_ptr())
            call.device_count = len(devices)
        _plain_call(entry, r)
    finally:
        if member_devices:
            call.devices = 0
            call.device_count = 0
        _plan_exit(bound)
    _ = len(devices)


# ---- the fits


def _km_admit(entry: MemberStatePtr) raises:
    """The kernel methods' rule (bindings/kernel_methods_native_door.mojo `_km_par_admit`): the mode, then the
    laplacian kernel's refusal."""
    _answered_word(entry, "parallel kernel methods require IDENTICAL numeric mode", MODE_FAMILY_KERNEL)
    var kernel = _param(entry, "kernel")
    if kernel.kind == SCHEMA_VALUE_TEXT and kernel.text == "laplacian":
        raise Error("ValueError: parallel kernel methods refuse kernel='laplacian' by name: its L1 "
                    + "distance matrix is not computed across several devices; use another kernel or the "
                    + "single-device estimator")


def _fit(entry: MemberStatePtr, r: _ReqP, devices: List[Int]) raises:
    """The state's fit over `devices` (module note), by its class."""
    ref call = _CallP(unsafe_from_address=r[].call)[]
    ref name = entry[].record.name
    if name == "LogisticRegression":
        _identical_word(entry, "parallel fit_logistic requires IDENTICAL numeric mode")
        _no_weights(call, name)
        _coop_fit(entry, r, devices, _COOPERATIVE, False)
    elif name == "LinearRegression" or name == "Ridge" or name == "PCA" or name == "TruncatedSVD":
        _identical_word(entry, "parallel fit_gram_estimator requires IDENTICAL numeric mode")
        # the `gram` check (bindings/parallel_public_native_door.mojo:415-421), in its order
        if call.x.given() and call.x.cols < 1:
            raise Error("ValueError: parallel Gram requires at least one feature")
        if name == "PCA":
            # PCA._DENSE_SOLVERS = ("full",) (bindings/mojolearn/decomposition.py:169)
            var solver = _param(entry, "svd_solver")
            if solver.kind == SCHEMA_VALUE_TEXT and solver.text == "full" and call.x.rows < call.x.cols:
                raise Error("ValueError: parallel full PCA currently requires the tall TSQR route")
        if (name == "PCA" or name == "TruncatedSVD") and call.weights.given():
            raise Error("TypeError: fit() got an unexpected keyword argument 'sample_weight'")
        _coop_fit(entry, r, devices, _COOPERATIVE, False)
    elif name == "KMeans":
        _identical_word(entry, "parallel fit_kmeans requires IDENTICAL numeric mode")
        # the `kmeans` check (bindings/parallel_public_native_door.mojo:422-430)
        var metric = _param(entry, "metric")
        if metric.kind != SCHEMA_VALUE_NONE and (metric.kind != SCHEMA_VALUE_TEXT or metric.text != "euclidean"):
            raise Error("ValueError: parallel KMeans requires metric='euclidean'")
        var factor = _param(entry, "oversampling_factor")
        if factor.kind != SCHEMA_VALUE_NONE and factor.number != 2.0:
            raise Error("ValueError: parallel KMeans requires the default oversampling_factor")
        _coop_fit(entry, r, devices, _COOPERATIVE, False)
    elif name == "Lasso" or name == "ElasticNet":
        # mode policy `default`: this library's mode. A `fast` library fits on ONE device (its coordinate dot reads no
        # plan, solver/impl/cd.mojo), so several devices are refused there rather than run on one
        comptime if MEMBER_ROUTE_MODE != 1:
            if len(devices) > 1:
                raise Error("NotImplementedError: " + name + " over several devices: this fast library has no "
                            + "multi-device kernel; pass one device, or load the identical library to shard the fit "
                            + "over several")
        _no_weights(call, name)
        _coop_fit(entry, r, devices, _COOPERATIVE, False)
    elif name == "SVC" or name == "SVR":
        _identical_word(entry, "parallel fit_svm requires IDENTICAL numeric mode")
        _coop_fit(entry, r, devices, _COOPERATIVE, False)
    elif name == "GaussianProcessRegressor":
        _identical_word(entry, "parallel fit_gaussian_process requires IDENTICAL numeric mode")
        _no_weights(call, name)
        _coop_fit(entry, r, devices, _COOPERATIVE, False)
    elif name == "DBSCAN":
        _identical_word(entry, "parallel fit_dbscan requires IDENTICAL numeric mode")
        _coop_fit(entry, r, devices, _COOPERATIVE, False)
    elif name == "GaussianMixture":
        _identical_word(entry, "parallel fit_gaussian_mixture requires IDENTICAL numeric mode")
        _no_weights(call, name)
        _coop_fit(entry, r, devices, _COOPERATIVE, False)
    elif name == "HDBSCAN":
        _identical_word(entry, "parallel fit_hdbscan requires IDENTICAL numeric mode")
        _no_weights(call, name)
        _coop_fit(entry, r, devices, _COOPERATIVE, False)
    elif name == "Cholesky":
        _answered_word(entry, "parallel Cholesky requires IDENTICAL numeric mode", MODE_FAMILY_LINALG)
        _coop_fit(entry, r, devices, _DIRECT, False)
    elif name == "KernelRidge" or name == "Nystroem":
        _km_admit(entry)
        if name == "KernelRidge" and not call.y.supplied():
            raise Error("ValueError: KernelRidge fit requires y")
        _no_weights(call, name)
        _coop_fit(entry, r, devices, _DIRECT, False)
    elif name == "ARIMA":
        # the mode rule (fast-refusals 2026-12-07: a `fast` library admits its own word; every series is fitted by
        # its own owner, so the split runs in `fast` too); then THE SERIES SPLIT over several devices, else the fit
        # under the plan
        var mode = _param(entry, "numeric_mode")
        comptime if MEMBER_ROUTE_MODE != 1:
            from parallel.parallel_devices_fast import _fast_word
            _fast_word(mode, "parallel ARIMA requires IDENTICAL numeric mode")
        else:
            if mode.kind != SCHEMA_VALUE_NONE and (mode.kind != SCHEMA_VALUE_TEXT or not plan_mode_admitted(
                    mode.text, MODE_FAMILY_TSA)):
                raise Error("ValueError: parallel ARIMA requires IDENTICAL numeric mode")
        _no_weights(call, name)
        if len(devices) > 1 and devices_fit_arima_split(entry, call, devices):
            return
        _coop_fit(entry, r, devices, _COOPERATIVE, False)
    elif name == "ExponentialSmoothing":
        if len(devices) > 1 and devices_fit_es_split(entry, devices):
            return
        _coop_fit(entry, r, devices, _COOPERATIVE, False)
    elif (name == "GradientBoosting" or name == "GradientBoostingClassifier" or name == "GradientBoostingRegressor"
          or name == "OrderedRMSE" or name == "ExperimentalTwoLevelFeatureFreq"):
        # the boosting families' cooperative fit (gbdt_fit / ordered_rmse_fit): the fit's keyword arrays (eval_set) and
        # keywords (permutation) are the call's own; the member reads the device list from its call too
        _coop_fit(entry, r, devices, _COOPERATIVE, True)
    elif name == "IsolationForest":
        if call.weights.given():
            raise Error("NotImplementedError: IsolationForest does not support sample_weight")
        _coop_fit(entry, r, devices, _COOPERATIVE, True)
    elif name == "AgglomerativeClustering" or name == "SpectralClustering" or name == "UMAP":
        _coop_fit(entry, r, devices, _COOPERATIVE, True)
    elif (name == "RandomForestClassifier" or name == "RandomForestRegressor" or name == "ExtraTreesClassifier"
          or name == "ExtraTreesRegressor"):
        if not devices_fit_forest(entry, call, devices):
            _coop_fit(entry, r, devices, _COOPERATIVE, False)
    elif name == "StandardScaler" or name == "MinMaxScaler":
        devices_fit_scaler(entry, call, devices)
    elif name == "GaussianProcessClassifier":
        if not devices_fit_gpc(entry, call, devices):
            _coop_fit(entry, r, devices, _COOPERATIVE, False)
    else:
        # an estimator whose fit has no multi-device driver (RBFSampler: its transform is split, its fit draws the
        # random weights): its ordinary fit
        _plain_fit(entry, r)


# ---- the methods


def _call(entry: MemberStatePtr, r: _ReqP, devices: List[Int]) raises:
    """The state's method over `devices` (module note), by its class and method; every other method its ordinary
    call."""
    ref call = _CallP(unsafe_from_address=r[].call)[]
    ref keys = _KeysP(unsafe_from_address=r[].keys)[]
    ref values = _ValuesP(unsafe_from_address=r[].values)[]
    ref name = entry[].record.name
    var op = r[].operation
    var query = call.block if (call.flags & MEMBER_FAMILY_QUERY) != 0 else -1
    if query < 0:
        if (name == "SVC" or name == "SVR") and (op == MEMBER_OP_PREDICT or (op == MEMBER_OP_DECISION
                                                                           and name == "SVC")):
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
            if devices_rows_call(entry, r[].handle, op, call, keys, values, r[].second, devices, rows):
                return
        if (name == "StandardScaler" or name == "MinMaxScaler") and (op == MEMBER_OP_TRANSFORM
                                                                     or op == MEMBER_OP_INVERSE_TRANSFORM):
            # every element's answer is its own column's statistics over its own value: one row block per device
            if devices_rows_call(entry, r[].handle, op, call, keys, values, r[].second, devices, 0):
                return
        if name == "GaussianProcessClassifier" and (op == MEMBER_OP_PREDICT or op == MEMBER_OP_PREDICT_PROBA):
            if devices_rows_call(entry, r[].handle, op, call, keys, values, r[].second, devices, 0):
                return
    var arima = name == "ARIMA"
    if (arima or name == "ExponentialSmoothing") and op == MEMBER_OP_PREDICT and (
            query < 0 or query == (_ARIMA_QUERY_FORECAST if arima else _HW_QUERY_FORECAST)):
        # predict, and the forecast query: THE SERIES SPLIT over the series twins (the deleted functions' two methods)
        if devices_series_call(entry, r[].handle, call, keys, values, devices, arima):
            return
    _plain_call(entry, r)


# ---- the entries


def parallel_devices_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                              result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """`mojolearn.parallel.devices.v1` (module note): address 0 the request (core/member_devices.mojo
    `MemberDevicesRequest`), int 0 its form (MEMBER_DEVICES_FIT / MEMBER_DEVICES_CALL). The state is fitted in place,
    or the method writes the call's own outputs; the result word is 0."""
    _ = ff
    _ = nf
    try:
        if na != MEMBER_DEVICES_ADDRESSES or np != MEMBER_DEVICES_INTS or aa == 0 or pp == 0 or operation != 0:
            raise Error("RuntimeError: parallel devices entry: the request layout differs")
        var r = _ReqP(unsafe_from_address=_IP(unsafe_from_address=aa)[0])
        var form = _IP(unsafe_from_address=pp)[0]
        var entry = member_state_find(r[].handle)
        var devices = _devices(r[].devices)
        if form == MEMBER_DEVICES_FIT:
            _fit(entry, r, devices)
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
        sp[i] = Int64(len(plans[i]))
        for k in range(len(plans[i])):  # driver-loop: over a logged plan's ranks
            ip[at] = Int64(plans[i][k])
            at += 1
    var fields = List[ResultArray]()
    fields.append(field_vector(String("plan_sizes"), MEMBER_I64, n_plans, sizes^))
    fields.append(field_vector(String("plan_devices"), MEMBER_I64, total, ids^))
    fields.append(field_i64(String("ranks"), ranks))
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
