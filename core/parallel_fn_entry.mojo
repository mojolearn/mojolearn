# SPDX-License-Identifier: Apache-2.0
"""THE MULTI-GPU FUNCTIONS' TYPED ENTRY (lane P1b MULTI-GPU-REST, 2026-12-07; docs/plans/C_LIBRARY_PASS3_SPEC.md 5.4 and
row P1b of section 7): the 17 public functions of parallel_ensemble, parallel_forecasting, parallel_gaussian_process,
parallel_graph, parallel_preprocessing and parallel_model_selection, their drivers moved into core (the old doors:
bindings/parallel_public_native_door.mojo, bindings/parallel_shard_native_door.mojo,
bindings/parallel_forecast_native_door.mojo, bindings/parallel_cv_native_door.mojo), the estimator a STATE HANDLE of
this library and `devices` a value (an int list). The generic C call (core/function_call.mojo) reaches it through
core/function_rows_p1b.mojo. The bodies are core/parallel_drive.mojo's (the cooperative plan, the device units with
their twins, the row-block query, the merges) and the estimators' own member operations; every refusal is the old
door's, in its words and order (class, devices, mode, the operation's own checks, then the route).

  op  function                                         route (core/parallel_drive.mojo)
  0   parallel_ensemble.fit_boosting                   cooperative fit (driver gbdt_fit)
  1   parallel_ensemble.fit_forest                     shard: tree-ID ranges, joined, imported into the state
  2   parallel_ensemble.fit_isolation_forest           cooperative fit (iforest_fit; the member reads call.devices)
  3   parallel_ensemble.score_isolation_forest         cooperative query (iforest_score)
  4   parallel_ensemble.fit_ordered_rmse               cooperative fit (ordered_rmse_fit; permutation a fit keyword)
  5   parallel_ensemble.fit_feature_freq               cooperative fit (gbdt_fit)
  6   parallel_forecasting.predict_arima               the batch under the bound plan (see FORECASTING below)
  7   parallel_forecasting.forecast_arima              the same, steps ahead
  8   parallel_forecasting.predict_exponential_smoothing   the same, out of sample
  9   parallel_forecasting.forecast_exponential_smoothing  the same, h ahead
  10  parallel_gaussian_process.fit_gaussian_process_classifier       the fit under the bound plan
  11  parallel_gaussian_process.predict_gaussian_process_classifier   shard: row blocks
  12  parallel_graph.fit_graph                         cooperative fit (graph_fit)
  13  parallel_graph.transform_umap                    cooperative query (umap_transform)
  14  parallel_preprocessing.fit_scaler                shard: column blocks, joined, imported into the state
  15  parallel_preprocessing.transform_scaler          shard: row blocks
  16  parallel_model_selection.cross_val_score         shard: folds, one per device unit at a time

THE REQUEST (descriptor layout: PAR_FN_ADDRESSES, PAR_FN_INTS, PAR_FN_FLOATS; every op the same words):
  a: 0 X (float32 row-major, the call's cast), 1 y (as given; its MEMBER dtype at q 4), 2 sample_weight (float32),
     3 devices (float64 words of the int list, q 3 of them), 4 permutation (int64), 5 groups (as given; dtype q 17),
     6 exog (float32), 7 scoring's UTF-8 bytes when it is a name (q 16 of them)
  q: 0 n (X's rows), 1 d (X's columns), 2 the estimator's state handle, 3 the devices' count, 4 y's dtype,
     5 the shard width (trees_per_shard, columns_per_shard, series_per_shard; 0 none), 6 the method code,
     7 start, 8 end, 9 1: end given, 10 steps / h, 11 index, 12 1: index given, 13 inverse, 14 cv (0 None, an int,
     or a splitter's handle), 15 scoring's handle (0 None), 16 scoring name's byte count, 17 groups' dtype,
     18 exog's rows, 19 1: error_score is 'raise'
  f: 0 error_score's number
THE RESULT WORD: a fit, the estimator's handle (the same state, fitted: Python returns the same estimator); a query,
the RESULT the entry mints (its fields the function's outputs).

FORECASTING: a fitted ARIMA / ExponentialSmoothing state holds its whole batch of series; the old door cut it into
series shards, one worker model per shard. The member forms here do not take a series range, so the batch runs as
ONE member call under the device plan bound to the tuple (every column's bits are the batch's: each series is
independent). The series split per device is owed to the FORECAST and FORECAST_X members (a series-range option
word): lane RESULT, "still not served".

CARE: once per call: the admissions, the plan bound, one twin per device unit (a copy of the fitted state, as the old
door's worker held its snapshot), the merges' byte moves; nothing per row here (row blocks are views of the caller's
X). State: none (the RESULT is the caller's; a fit's state is the caller's).
"""
from std.memory import unsafe_memcpy
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_abi import (
    MemberCall, MemberMatrix, member_call, MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA,
    MEMBER_OP_DECISION, MEMBER_OP_SCORE, MEMBER_OP_TRANSFORM, MEMBER_OP_INVERSE_TRANSFORM, MEMBER_OP_SCORE_SAMPLES,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_BLOCK_BY_INDEX, MEMBER_BLOCK_SCALARS, MEMBER_IMPORT_DONE,
    MEMBER_FAMILY_QUERY, MEMBER_CLASSES_LABELS, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, member_dtype_bytes,
)
from core.member_state_table import MemberStatePtr
from core.member_state_ops import member_state_fit
from core.member_host_door import (
    MemberNamed, member_host_apply, member_host_fit, member_host_call, member_host_outputs, member_host_new_named,
)
from core.member_schema_state import MemberFitKept
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_ARRAY, SCHEMA_ESTIMATOR_CLASSIFIER,
)
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_run import schema_attribute_find, schema_attribute_read, schema_attribute_copy
from core.result_store import ResultArray
from core.fn_entry_kit import FnResult
from core.forest_member_run import FM_FLAG_TREE_START
from core.parallel_drive import (
    ParIntP, ParF64P, ParF32P, ParU8P, ParStrP, par_devices, par_route_admit, par_identical_admit, par_state,
    par_class_admit, par_fitted_admit, par_named_admit, par_width, par_coop_enter, par_coop_exit, par_twin_unfitted,
    par_twin_free, par_parallel_kind, par_dispatch, par_unit_enter, par_unit_exit, par_errors_raise, par_query_rows,
    par_gather_cols, par_place_cols, par_rebase_offsets, par_vendor_name,
)
from core.device_plan import device_plan_enter, device_plan_exit, DEVICE_PLAN_WORKER
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.parallel_shard_common_run import shard_bounds, shard_read_shift
from core.parallel_shard_native_run import (
    shard_positive_admit, shard_features_admit, scaler_weight_admit, forest_count_admit, SHARD_INT32_LIMIT,
)
from core.parallel_forecast_native_run import (
    forecast_exog_admit, forecast_span_admit, forecast_positive_admit, forecast_out_of_sample_admit,
    forecast_index_admit,
)
from core.msel_fn_entry import _descriptor_folds
from core.msel_split_spec_run import MselSides
from core.msel_search_run import msel_all_fits_failed_words, msel_some_fits_failed_words, msel_score_failed_words

comptime PAR_FN_ABI = "mojolearn.parallel.functions.v1"
comptime PAR_FN_FIT_BOOSTING = 0
comptime PAR_FN_FIT_FOREST = 1
comptime PAR_FN_FIT_ISOLATION_FOREST = 2
comptime PAR_FN_SCORE_ISOLATION_FOREST = 3
comptime PAR_FN_FIT_ORDERED_RMSE = 4
comptime PAR_FN_FIT_FEATURE_FREQ = 5
comptime PAR_FN_PREDICT_ARIMA = 6
comptime PAR_FN_FORECAST_ARIMA = 7
comptime PAR_FN_PREDICT_ES = 8
comptime PAR_FN_FORECAST_ES = 9
comptime PAR_FN_FIT_GPC = 10
comptime PAR_FN_PREDICT_GPC = 11
comptime PAR_FN_FIT_GRAPH = 12
comptime PAR_FN_TRANSFORM_UMAP = 13
comptime PAR_FN_FIT_SCALER = 14
comptime PAR_FN_TRANSFORM_SCALER = 15
comptime PAR_FN_CROSS_VAL_SCORE = 16
comptime PAR_FN_OPERATION_COUNT = 17
comptime PAR_FN_ADDRESSES = 10
comptime PAR_FN_INTS = 20
comptime PAR_FN_FLOATS = 1

#: the ARIMA member's forecast query and the ExponentialSmoothing member's (core/schema/forecast.json "forecast"
#: query 0; core/schema/forecast_x.json "forecast" query 1)
comptime _ARIMA_QUERY_FORECAST = 0
#: (THE SAME NUMBER IN core/schema/forecast_x.json; read there by the member)
comptime _HW_QUERY_FORECAST = 1

#: the five model arrays and the scalars of a forest's export, in index order (core/forest_member_run.mojo module note
#: "Fitted-state blocks"): 0 offsets, 1 colid, 2 quesval, 3 left_child (1 x nodes), 4 leaves (nodes x outputs),
#: 5 SCALARS [features, trees, nodes, outputs, classes, n_meta, meta...]
comptime _FOREST_MODEL_BLOCKS = 6

comptime _IntP = ParIntP
comptime _F64P = ParF64P


# ------------------------------------------------------------ the shared reads


def _labels_value(address: Int, n: Int) -> SchemaValue:
    """An int64 array as an INTEGERS value (exact, float64 views beside): a fit keyword's form (OrderedRMSE's
    permutation, core/schema/gbdt.json). Once per call: n words."""
    var src = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)
    var views = List[Float64](capacity=max(n, 1))
    var exact = List[Int64](capacity=max(n, 1))
    for i in range(n):  # driver-loop: over the permutation's ids (the keyword's one copy, as the C fit decodes it)
        views.append(Float64(src[i]))
        exact.append(src[i])
    var whole = SchemaValue(views^)
    whole.exact = exact^
    return whole^


def _value_at(entry: MemberStatePtr, key: String) -> Int:
    """The index of the state's named value `key` (-1: not given, the default)."""
    for i in range(len(entry[].record.keys)):  # small-loop(the estimator's named values, once per call)
        if entry[].record.keys[i] == key:
            return i
    return -1


def _int_value(entry: MemberStatePtr, key: String, default: Int) -> Int:
    """An int named value of the state, else `default` (the constructor's)."""
    var at = _value_at(entry, key)
    if at < 0:
        return default
    return Int(entry[].record.values[at].integer)


def _attr_f64(entry: MemberStatePtr, name: String, default: Float64) raises -> Float64:
    """A scalar attribute of the fitted state (its schema's attribute read, core/member_schema_run.mojo), else
    `default` when the estimator names no such attribute. Once per call."""
    if not entry[].record.named():
        return default
    ref e = schema_estimator_ref(entry[].record.index)[]
    var which = schema_attribute_find(e, name)
    if which < 0:
        return default
    var attr = schema_attribute_read(entry[].plan, entry[].record, entry[].state, e, which)
    var value = Float64(0)
    schema_attribute_copy(attr, Int(MutPointer(to=value)), 8, MEMBER_F64)
    return value


def _fitted_features(entry: MemberStatePtr) -> Int:
    """The features the fit saw (the record's fitted shape [features, outputs, classes]); -1 when it says none."""
    if len(entry[].record.fitted_shape) > 0:
        return entry[].record.fitted_shape[0]
    return -1


def _classifier(entry: MemberStatePtr) -> Bool:
    return entry[].record.role == SCHEMA_ESTIMATOR_CLASSIFIER


def _fit_call(entry: MemberStatePtr, a: _IntP, q: _IntP, with_y: Bool, with_weights: Bool) -> MemberCall:
    """The state's FIT call over the request's X (and y, weights), as the C fit builds it."""
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.x = MemberMatrix(a[0], q[0], q[1], MEMBER_F32)
    if with_y and a[1] != 0:
        call.y = MemberMatrix(a[1], q[0], 1, q[4])
        call.classes = MEMBER_CLASSES_LABELS if _classifier(entry) else 0
    if with_weights and a[2] != 0:
        call.weights = MemberMatrix(a[2], q[0], 1, MEMBER_F32)
    call.flags = 0
    return call^


def _query_result(entry: MemberStatePtr, operation: Int, mut call: MemberCall, rows: Int, cols: Int,
                  fallback_dtype: Int, mut fields: FnResult) raises:
    """Size the answer of `operation` over `rows` rows by the member (core/member_host_door.mojo
    `member_host_outputs`: [columns, dtype, rows]) and lend field 0 of `fields` as `call.dst`."""
    var answer = member_host_outputs(entry[].plan, entry[].record, entry[].state, operation, cols, 0, rows)
    var width = answer[0] if answer[0] > 0 else 1
    var dtype = answer[1] if answer[1] >= 0 else fallback_dtype
    var out_rows = answer[2] if answer[2] > 0 else rows
    fields.dtypes[0] = dtype
    var shape = List[Int]()
    shape.append(out_rows)
    if width > 1:
        shape.append(width)
    var address = fields.alloc(0, shape)
    call.dst = MemberMatrix(address, out_rows, width, dtype)


# ------------------------------------------------------------ THE COOPERATIVE FITS (ops 0, 2, 4, 5, 12)


def _coop_fit(a: _IntP, q: _IntP, var names: List[String], refusal: String, public: String, driver: String,
              with_y: Bool, with_weights: Bool, iforest: Bool, permutation: Bool) raises -> Int:
    """bindings/parallel_public_native_door.mojo `parallel_public_operation` -> `_cooperative_run` / `_run` for a fit:
    the plan's class, the devices, the IDENTICAL rule, the operation's check, the plan bound around the estimator's
    own fit (`member_state_fit`, the C fit's core half), released in every case. The result word: the handle."""
    var entry = par_state(q[2], refusal)
    par_class_admit(entry, names, refusal)
    var devices = par_devices(a[3], q[3])
    par_identical_admit("parallel " + public + " requires IDENTICAL numeric mode")
    if iforest and a[2] != 0:
        # PUBLIC_CHECK_IFOREST (the old door's check after the mode): the estimator has no weighted fit
        raise Error("NotImplementedError: IsolationForest does not support sample_weight")
    var call = _fit_call(entry, a, q, with_y, with_weights)
    # the member's device plan (core/member_abi.mojo `MemberCall.devices`): IsolationForest's admit read it from the
    # bound plan in the old door (bindings/member_isolation_forest_boundary_door.mojo:303-310); every other family
    # reads the thread's plan at its entry
    call.devices = Int(devices.unsafe_ptr())
    call.device_count = len(devices)
    var keys = List[String]()
    var values = List[SchemaValue]()
    if permutation:
        keys.append(String("permutation"))
        values.append(_labels_value(a[4], q[0]))
    par_coop_enter(devices, driver)
    try:
        member_state_fit(entry, call, 0, q[0], q[1], keys, values)
    finally:
        par_coop_exit()
    _ = len(devices)  # read through call.devices by the member's fit
    return q[2]


# ------------------------------------------------------------ THE COOPERATIVE QUERIES (ops 3, 13)


def _coop_query(a: _IntP, q: _IntP, var names: List[String], refusal: String, mode_text: String, driver: String,
                operation: Int, fallback_dtype: Int) raises -> Int:
    """A cooperative query (`score_isolation_forest`, `transform_umap`): admissions as `_coop_fit`, the answer sized
    by the member and minted as the RESULT field "value"."""
    var entry = par_state(q[2], refusal)
    par_class_admit(entry, names, refusal)
    var devices = par_devices(a[3], q[3])
    par_identical_admit(mode_text)
    var names_out: List[String] = [String("value")]
    var dtypes_out: List[Int] = [fallback_dtype]
    var fields = FnResult(names_out^, dtypes_out^)
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.x = MemberMatrix(a[0], q[0], q[1], MEMBER_F32)
    call.devices = Int(devices.unsafe_ptr())
    call.device_count = len(devices)
    _query_result(entry, operation, call, q[0], q[1], fallback_dtype, fields)
    par_coop_enter(devices, driver)
    try:
        member_host_apply(entry[].plan, entry[].record, operation, call)
    finally:
        par_coop_exit()
    _ = len(devices)
    return fields.mint()


def _iforest_method(code: Int) raises -> Int:
    """score_isolation_forest's method (the schema's enum code: 0 score_samples, 1 decision_function, 2 predict)."""
    if code == 0:
        return MEMBER_OP_SCORE_SAMPLES
    if code == 1:
        return MEMBER_OP_DECISION
    if code == 2:
        return MEMBER_OP_PREDICT
    raise Error("ValueError: unsupported parallel prediction method")


# ------------------------------------------------------------ THE WHOLE CALL UNDER THE PLAN (shard drivers whose
# member forms take no shard: the GPC fit, the forecasters)


def _plan_enter(devices: List[Int], operation: String) raises:
    """A shard driver run as one member call: the old pool's (non-cooperative) route rules, then the tuple bound on a
    GPU column (the family entry reads it; the CPU column, a host pool in the old door, binds nothing)."""
    par_route_admit(devices, operation, False)
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        device_plan_enter(devices, DEVICE_PLAN_WORKER)


def _plan_exit() raises:
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        device_plan_exit()


# ------------------------------------------------------------ fit_forest (op 1): tree-ID ranges


struct _Blocks(Movable):
    """One shard's exported fitted blocks, owned (the twin that held them is freed): the block's name (the walk's
    answer), its rows, columns, MEMBER dtype and bytes."""
    var names: List[Int]
    var rows: List[Int]
    var cols: List[Int]
    var dtypes: List[Int]
    var data: List[List[UInt8]]

    def __init__(out self):
        self.names = List[Int]()
        self.rows = List[Int]()
        self.cols = List[Int]()
        self.dtypes = List[Int]()
        self.data = List[List[UInt8]]()


def _export_all(twin: MemberNamed) raises -> _Blocks:
    """Every fitted block of the twin, by index (the save walk of core/meta_admit_result.mojo `meta_fitted_copy`),
    copied out. Once per shard; one copy of the shard's fitted blocks."""
    var out = _Blocks()
    var probe = MemberCall(twin.plan.route, twin.state)
    probe.block = 0
    probe.flags = MEMBER_BLOCK_BY_INDEX
    _ = member_call(twin.plan.member, MEMBER_OP_EXPORT, probe)
    var count = probe.out_cols
    for i in range(count):  # driver-loop: over the shard's fitted blocks
        var ask = MemberCall(twin.plan.route, twin.state)
        ask.block = i
        ask.flags = MEMBER_BLOCK_BY_INDEX
        _ = member_call(twin.plan.member, MEMBER_OP_EXPORT, ask)
        var view = ask.dst
        if view.rows > 1 and (view.stride != view.cols or view.offset != 0):
            raise Error("RuntimeError: mojolearn core C API: a shard's fitted block " + String(i)
                + " is not a dense row-major view")
        var bytes = view.rows * view.cols * view.element_bytes()
        var held = List[UInt8](length=max(bytes, 1), fill=UInt8(0))
        if bytes > 0:
            unsafe_memcpy(dest=ParU8P(unsafe_from_address=Int(held.unsafe_ptr())),
                          src=ParU8P(unsafe_from_address=view.data), count=bytes)
        out.names.append(ask.block)
        out.rows.append(view.rows)
        out.cols.append(view.cols)
        out.dtypes.append(view.dtype)
        out.data.append(held^)
    return out^


def _import_block(entry: MemberStatePtr, name: Int, rows: Int, cols: Int, dtype: Int, data: Int, done: Bool,
                  classes: Int) raises:
    """One block imported into the caller's state by its name (mojolearn_member_import's member call)."""
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.block = name
    call.flags = MEMBER_IMPORT_DONE if done else 0
    call.classes = classes
    call.x = MemberMatrix(data, rows, cols, dtype)
    _ = member_call(entry[].plan.member, MEMBER_OP_IMPORT, call)


def _with_int(entry: MemberStatePtr, key: String, value: Int, mut keys: List[String], mut values: List[SchemaValue]):
    """The state's named values with `key` set to the int `value` (replaced, or added when the default was used)."""
    keys = entry[].record.keys.copy()
    values = entry[].record.values.copy()
    var at = -1
    for i in range(len(keys)):  # small-loop(the estimator's named values, once per shard)
        if keys[i] == key:
            at = i
    var given = SchemaValue(SCHEMA_VALUE_INT, Float64(value), Int64(value), String(""))
    if at < 0:
        keys.append(key)
        values.append(given^)
    else:
        values[at] = given^


def _fit_forest(a: _IntP, q: _IntP) raises -> Int:
    """bindings/parallel_shard_native_door.mojo `_fit_forest`: the class, trees_per_shard, the forest's tree count,
    the devices; whole global tree-ID ranges of trees_per_shard trees, range r on device r mod D, each a fresh forest
    of the estimator's parameters with the range's tree count fitted from its first global tree ID (the forest
    member's tree-start fit, core/forest_member_run.mojo FM_FLAG_TREE_START: a tree is a pure function of its global
    ID); the five model arrays joined in ID order, the node offsets rebased (the old `_rebase_offsets`), the first
    range's metadata with the joined counts, imported into the caller's state (the old `forest_shard_publish`). The
    joined forest is the one-device forest."""
    var refusal = String("TypeError: fit_forest requires a mojolearn RandomForest or ExtraTrees estimator")
    var entry = par_state(q[2], refusal)
    var forests: List[String] = [String("RandomForestClassifier"), String("RandomForestRegressor"),
                                 String("ExtraTreesClassifier"), String("ExtraTreesRegressor")]
    par_class_admit(entry, forests, refusal)
    shard_positive_admit(True, q[5], "trees_per_shard must be a positive integer")
    par_named_admit(entry, "fit_forest")
    var count = _int_value(entry, "n_estimators", 100)
    forest_count_admit(count)
    var bounds = shard_bounds(count, q[5], "")
    var devices = par_devices(a[3], q[3])
    par_route_admit(devices, "fit_forest", False)
    var n_dev = len(devices)
    var n_shards = len(bounds) // 2
    var parts = List[_Blocks](capacity=n_shards)
    for _ in range(n_shards):  # driver-loop: one export slot per tree range
        parts.append(_Blocks())
    var kept = MemberFitKept()
    var errors = List[String](length=n_dev, fill=String(""))
    var parts_at = Int(parts.unsafe_ptr())
    var kept_at = Int(MutPointer(to=kept))
    var errors_at = Int(errors.unsafe_ptr())
    var bounds_at = Int(bounds.unsafe_ptr())
    var devices_at = Int(devices.unsafe_ptr())
    var entry_at = Int(entry)
    var x = a[0]
    var y = a[1]
    var w = a[2]
    var n = q[0]
    var d = q[1]
    var y_dtype = q[4]

    def _unit(dev: Int) {imm parts_at, imm kept_at, imm errors_at, imm bounds_at, imm devices_at, imm entry_at,
                         imm n_dev, imm n_shards, imm x, imm y, imm w, imm n, imm d, imm y_dtype}:
        try:
            if dev >= n_shards:
                return
            var src = MemberStatePtr(unsafe_from_address=entry_at)
            var b = _IntP(unsafe_from_address=bounds_at)
            par_unit_enter(_IntP(unsafe_from_address=devices_at)[dev])
            try:
                for r in range(dev, n_shards, n_dev):  # driver-loop: over this device's tree ranges
                    var lo = b[2 * r]
                    var hi = b[2 * r + 1]
                    var keys = List[String]()
                    var values = List[SchemaValue]()
                    _with_int(src, "n_estimators", hi - lo, keys, values)
                    var twin = member_host_new_named(src[].record.index, keys, values)
                    try:
                        var call = MemberCall(twin.plan.route, twin.state)
                        call.x = MemberMatrix(x, n, d, MEMBER_F32)
                        call.y = MemberMatrix(y, n, 1, y_dtype)
                        call.classes = MEMBER_CLASSES_LABELS if _classifier(src) else 0
                        if w != 0:
                            call.weights = MemberMatrix(w, n, 1, MEMBER_F32)
                        call.flags = FM_FLAG_TREE_START
                        # the driver negative control of the old pool (`shard_read_shift`): off unless armed
                        call.value = Float64(lo - shard_read_shift(r, lo, n_dev))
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
            (ParStrP(unsafe_from_address=errors_at) + dev)[] = String(error)

    par_dispatch(_unit, n_dev, par_parallel_kind(entry))
    _ = len(bounds)
    _ = len(devices)
    par_errors_raise(errors)
    _forest_publish(entry, parts, count)
    entry[].record.keep_fit(kept)
    entry[].record.fitted = True
    return q[2]


def _forest_publish(entry: MemberStatePtr, parts: List[_Blocks], count: Int) raises:
    """The joined model imported into the caller's state: offsets rebased, colid / quesval / left_child (1 x nodes)
    and leaves (nodes x outputs) joined in range order, the first range's SCALARS with the joined tree and node
    counts; the importances, out-of-bag outputs and fit loop of a range are not the forest's (a tree-range fit reports
    none, as the old PACK: `forest_fit_loop_store(fields, -1, 0)`)."""
    if len(parts) == 0 or len(parts[0].names) < _FOREST_MODEL_BLOCKS:
        raise Error("RuntimeError: mojolearn core C API: fit_forest: a tree range exported no model")
    var offsets = List[List[Int32]]()
    var nodes = 0
    for p in range(len(parts)):  # driver-loop: over the tree ranges
        var block = parts[p].cols[0]
        var src = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(parts[p].data[0].unsafe_ptr()))
        var table = List[Int32](capacity=max(block, 1))
        for t in range(block):  # driver-loop: over one range's tree boundaries
            table.append(src[t])
        offsets.append(table^)
        nodes += parts[p].cols[1]
    var joined = par_rebase_offsets(offsets)
    entry[].record.forget_fit()
    _import_block(entry, parts[0].names[0], 1, len(joined), MEMBER_I32, Int(joined.unsafe_ptr()), False, 0)
    _ = len(joined)
    for k in range(1, 4):  # small-loop(the three flat node arrays: colid, quesval, left_child)
        var item = member_dtype_bytes(parts[0].dtypes[k])
        var flat = List[UInt8](length=max(nodes * item, 1), fill=UInt8(0))
        var at = 0
        for p in range(len(parts)):  # driver-loop: over the tree ranges
            var bytes = parts[p].cols[k] * item
            if bytes > 0:
                unsafe_memcpy(dest=ParU8P(unsafe_from_address=Int(flat.unsafe_ptr()) + at),
                              src=ParU8P(unsafe_from_address=Int(parts[p].data[k].unsafe_ptr())), count=bytes)
            at += bytes
        _import_block(entry, parts[0].names[k], 1, nodes, parts[0].dtypes[k], Int(flat.unsafe_ptr()), False, 0)
        _ = len(flat)
    var outputs = parts[0].cols[4]
    var leaf_item = member_dtype_bytes(parts[0].dtypes[4])
    var leaves = List[UInt8](length=max(nodes * outputs * leaf_item, 1), fill=UInt8(0))
    var at = 0
    for p in range(len(parts)):  # driver-loop: over the tree ranges
        var bytes = parts[p].rows[4] * parts[p].cols[4] * leaf_item
        if bytes > 0:
            unsafe_memcpy(dest=ParU8P(unsafe_from_address=Int(leaves.unsafe_ptr()) + at),
                          src=ParU8P(unsafe_from_address=Int(parts[p].data[4].unsafe_ptr())), count=bytes)
        at += bytes
    _import_block(entry, parts[0].names[4], nodes, outputs, parts[0].dtypes[4], Int(leaves.unsafe_ptr()), False, 0)
    _ = len(leaves)
    # SCALARS (float64): word 1 the trees, word 2 the nodes, word 4 the classes (the import's class count)
    var words = parts[0].cols[5]
    var scalars = List[Float64](length=max(words, 1), fill=0.0)
    var src5 = ParF64P(unsafe_from_address=Int(parts[0].data[5].unsafe_ptr()))
    for k in range(words):  # small-loop(the forest's scalar words)
        scalars[k] = src5[k]
    if words > 2:
        scalars[1] = Float64(count)
        scalars[2] = Float64(nodes)
    var classes = Int(scalars[4]) if words > 4 else 0
    _import_block(entry, parts[0].names[5], 1, words, MEMBER_F64, Int(scalars.unsafe_ptr()), True, classes)
    _ = len(scalars)


# ------------------------------------------------------------ fit_scaler (op 14): column blocks


def _scaler_names() -> List[String]:
    var names: List[String] = [String("StandardScaler"), String("MinMaxScaler")]
    return names^


comptime _SCALER_CLASS_TEXT = "TypeError: parallel preprocessing requires MinMaxScaler or StandardScaler"


def _scaler_input_admit(q: _IntP) raises:
    """`_scaler_input`'s refusals the call has not made (float32 or float64 is the schema's; a nonempty 2-D X):
    the native Int32 bound."""
    if q[0] < 1 or q[1] < 1:
        raise Error("ValueError: Scaler requires a nonempty two-dimensional input")
    if q[0] * q[1] > SHARD_INT32_LIMIT:
        raise Error("ValueError: Scaler exceeds the native Int32 indexing bound")


def _fit_scaler(a: _IntP, q: _IntP) raises -> Int:
    """bindings/parallel_shard_native_door.mojo `_fit_scaler`: the class, IDENTICAL, no sample_weight, X's rules, the
    column blocks of columns_per_shard columns, block r on device r mod D fitted by a fresh scaler of the estimator's
    parameters (its columns gathered: the old `_columns`), every per-column statistic placed at its block's column
    offset, the scalars of the first block with n_features_in_ = d, imported into the caller's state. Each statistic
    is per column, so the joined state is the one-device fit."""
    var entry = par_state(q[2], String(_SCALER_CLASS_TEXT))
    par_class_admit(entry, _scaler_names(), String(_SCALER_CLASS_TEXT))
    par_identical_admit("parallel scalers require IDENTICAL numeric mode")
    scaler_weight_admit(a[2] != 0)
    _scaler_input_admit(q)
    var n = q[0]
    var d = q[1]
    var bounds = shard_bounds(d, par_width(q[5], "columns_per_shard"), "")
    var devices = par_devices(a[3], q[3])
    par_route_admit(devices, "fit_scaler", False)
    par_named_admit(entry, "fit_scaler")
    var n_dev = len(devices)
    var n_shards = len(bounds) // 2
    var parts = List[_Blocks](capacity=n_shards)
    for _ in range(n_shards):  # driver-loop: one export slot per column block
        parts.append(_Blocks())
    var kept = MemberFitKept()
    var errors = List[String](length=n_dev, fill=String(""))
    var parts_at = Int(parts.unsafe_ptr())
    var kept_at = Int(MutPointer(to=kept))
    var errors_at = Int(errors.unsafe_ptr())
    var bounds_at = Int(bounds.unsafe_ptr())
    var devices_at = Int(devices.unsafe_ptr())
    var entry_at = Int(entry)
    var x = a[0]

    def _unit(dev: Int) {imm parts_at, imm kept_at, imm errors_at, imm bounds_at, imm devices_at, imm entry_at,
                         imm n_dev, imm n_shards, imm x, imm n, imm d}:
        try:
            if dev >= n_shards:
                return
            var src = MemberStatePtr(unsafe_from_address=entry_at)
            var b = _IntP(unsafe_from_address=bounds_at)
            par_unit_enter(_IntP(unsafe_from_address=devices_at)[dev])
            try:
                for r in range(dev, n_shards, n_dev):  # driver-loop: over this device's column blocks
                    var lo = b[2 * r]
                    var hi = b[2 * r + 1]
                    var shift = shard_read_shift(r, lo, n_dev)
                    var block = par_gather_cols(x, n, d, lo - shift, hi - lo, 4)
                    var twin = par_twin_unfitted(src)
                    try:
                        var call = MemberCall(twin.plan.route, twin.state)
                        call.x = MemberMatrix(Int(block.unsafe_ptr()), n, hi - lo, MEMBER_F32)
                        call.flags = 0
                        var mine = MemberFitKept()
                        member_host_fit(twin.plan, twin.record, call, List[String](), List[SchemaValue](), mine)
                        (MutPointer[_Blocks, MutUntrackedOrigin](unsafe_from_address=parts_at) + r)[] = _export_all(twin)
                        if r == 0:
                            swap(MutPointer[MemberFitKept, MutUntrackedOrigin](unsafe_from_address=kept_at)[], mine)
                    finally:
                        par_twin_free(twin)
                    _ = len(block)  # read through the fit's X view
            finally:
                par_unit_exit()
        except error:
            (ParStrP(unsafe_from_address=errors_at) + dev)[] = String(error)

    par_dispatch(_unit, n_dev, par_parallel_kind(entry))
    _ = len(bounds)
    _ = len(devices)
    par_errors_raise(errors)
    _scaler_publish(entry, parts, bounds, d)
    if kept.shape_set and len(kept.shape) > 0:
        kept.shape[0] = d
    entry[].record.keep_fit(kept)
    entry[].record.fitted = True
    return q[2]


def _scaler_publish(entry: MemberStatePtr, parts: List[_Blocks], bounds: List[Int], d: Int) raises:
    """Every block of the first column block's walk joined: a block whose columns are its column block's width is
    per column (placed at each block's offset: d columns); SCALARS (float64 [n_features_in_, ...]) is the first
    block's with n_features_in_ = d; any other (a 1 x 0 seen row) is the first block's. Imported in walk order, the
    last with MEMBER_IMPORT_DONE."""
    var count = len(parts[0].names)
    entry[].record.forget_fit()
    for i in range(count):  # driver-loop: over the scaler's fitted blocks
        var name = parts[0].names[i]
        var rows = parts[0].rows[i]
        var cols0 = parts[0].cols[i]
        var dtype = parts[0].dtypes[i]
        var item = member_dtype_bytes(dtype)
        var width0 = bounds[1] - bounds[0]
        var last = i == count - 1
        if name == MEMBER_BLOCK_SCALARS:
            var words = List[Float64](length=max(cols0 * max(rows, 1), 1), fill=0.0)
            var src = ParF64P(unsafe_from_address=Int(parts[0].data[i].unsafe_ptr()))
            for k in range(cols0 * max(rows, 1)):  # small-loop(the scaler's scalar words)
                words[k] = src[k]
            words[0] = Float64(d)
            _import_block(entry, name, rows, cols0, dtype, Int(words.unsafe_ptr()), last, 0)
            _ = len(words)
        elif cols0 == width0 and cols0 > 0:
            var joined = List[UInt8](length=max(rows * d * item, 1), fill=UInt8(0))
            for p in range(len(parts)):  # driver-loop: over the column blocks
                var lo = bounds[2 * p]
                var w = bounds[2 * p + 1] - lo
                par_place_cols(Int(joined.unsafe_ptr()), rows, d, lo, Int(parts[p].data[i].unsafe_ptr()), w, item)
            _import_block(entry, name, rows, d, dtype, Int(joined.unsafe_ptr()), last, 0)
            _ = len(joined)
        else:
            _import_block(entry, name, rows, cols0, dtype, Int(parts[0].data[i].unsafe_ptr()), last, 0)


def _transform_scaler(a: _IntP, q: _IntP) raises -> Int:
    """bindings/parallel_shard_native_door.mojo `_transform_scaler`: the class, fitted, the IDENTICAL fit, inverse a
    bool (the schema's), the feature count, columns_per_shard; every element's answer is its own column's statistics
    over its own value, so the blocks are cut by ROWS here (one per device, `par_query_rows`: views, no gather) and the
    answer is the one-device transform."""
    var entry = par_state(q[2], String(_SCALER_CLASS_TEXT))
    par_class_admit(entry, _scaler_names(), String(_SCALER_CLASS_TEXT))
    par_fitted_admit(entry, "ValueError: scaler is not fitted")
    par_identical_admit("parallel scaler transforms require an IDENTICAL fit")
    _scaler_input_admit(q)
    shard_features_admit(q[1], _fitted_features(entry))
    _ = par_width(q[5], "columns_per_shard")
    var devices = par_devices(a[3], q[3])
    par_route_admit(devices, "transform_scaler", False)
    par_named_admit(entry, "transform_scaler")
    var operation = MEMBER_OP_INVERSE_TRANSFORM if q[13] != 0 else MEMBER_OP_TRANSFORM
    var names_out: List[String] = [String("value")]
    var dtypes_out: List[Int] = [MEMBER_F32]
    var fields = FnResult(names_out^, dtypes_out^)
    var address = fields.alloc(0, [q[0], q[1]])
    var shards = List[Int]()
    par_query_rows(entry, devices, operation, a[0], q[0], q[1], MEMBER_F32, address, q[1], MEMBER_F32, 0, shards)
    return fields.mint()


# ------------------------------------------------------------ the Gaussian process classifier (ops 10, 11)


comptime _GPC_CLASS_TEXT = "TypeError: requires mojolearn.GaussianProcessClassifier"


def _fit_gpc(a: _IntP, q: _IntP) raises -> Int:
    """bindings/parallel_shard_native_door.mojo `_fit_gpc`: the class, IDENTICAL, the labels; the one-vs-rest class
    fits of the old door are the member's own fit here (one call over every class column), run under the tuple bound
    on a GPU column (the GP family's entry reads it for its covariance rows)."""
    var entry = par_state(q[2], String(_GPC_CLASS_TEXT))
    var gpc: List[String] = [String("GaussianProcessClassifier")]
    par_class_admit(entry, gpc, String(_GPC_CLASS_TEXT))
    par_identical_admit("parallel GPC requires IDENTICAL numeric mode")
    var devices = par_devices(a[3], q[3])
    var call = _fit_call(entry, a, q, True, False)
    _plan_enter(devices, "fit_gaussian_process_classifier")
    try:
        member_state_fit(entry, call, 0, q[0], q[1], List[String](), List[SchemaValue]())
    finally:
        _plan_exit()
    return q[2]


def _predict_gpc(a: _IntP, q: _IntP) raises -> Int:
    """bindings/parallel_shard_native_door.mojo `_predict_gpc`: the class, IDENTICAL, the method, fitted, the feature
    count; row blocks over the devices (every row's prediction is its own), each device's fitted copy answering its
    blocks."""
    var entry = par_state(q[2], String(_GPC_CLASS_TEXT))
    var gpc: List[String] = [String("GaussianProcessClassifier")]
    par_class_admit(entry, gpc, String(_GPC_CLASS_TEXT))
    par_identical_admit("parallel GPC requires IDENTICAL numeric mode")
    var proba = q[6] == 1
    par_fitted_admit(entry, "ValueError: GaussianProcessClassifier: call fit() or load() first")
    var fitted = _fitted_features(entry)
    if fitted >= 0 and q[1] != fitted:
        raise Error("ValueError: GaussianProcessClassifier: X has " + String(q[1]) + " features, fit saw "
            + String(fitted))
    var devices = par_devices(a[3], q[3])
    par_route_admit(devices, "predict_gaussian_process_classifier", False)
    par_named_admit(entry, "predict_gaussian_process_classifier")
    var operation = MEMBER_OP_PREDICT_PROBA if proba else MEMBER_OP_PREDICT
    var names_out: List[String] = [String("value")]
    var dtypes_out: List[Int] = [MEMBER_F64 if proba else MEMBER_I64]
    var fields = FnResult(names_out^, dtypes_out^)
    var probe = MemberCall(entry[].plan.route, entry[].state)
    _query_result(entry, operation, probe, q[0], q[1], MEMBER_F64 if proba else MEMBER_I64, fields)
    var shards = List[Int]()
    par_query_rows(entry, devices, operation, a[0], q[0], q[1], MEMBER_F32, probe.dst.data, probe.dst.cols,
                   probe.dst.dtype, 0, shards)
    return fields.mint()


# ------------------------------------------------------------ the forecasters (ops 6 - 9)


def _forecast_run(entry: MemberStatePtr, devices: List[Int], driver: String, query: Int, var keys: List[String],
                  var values: List[SchemaValue], rows: Int, cols: Int) raises -> Int:
    """One named call of the forecaster (its predict / forecast method, core/schema/forecast.json and
    forecast_x.json) under the bound plan, its float32 answer (rows x cols) minted as the RESULT field "value"."""
    var names_out: List[String] = [String("value")]
    var dtypes_out: List[Int] = [MEMBER_F32]
    var fields = FnResult(names_out^, dtypes_out^)
    var shape = List[Int]()
    shape.append(rows)
    if cols > 1:
        shape.append(cols)
    var address = fields.alloc(0, shape)
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.dst = MemberMatrix(address, rows, cols, MEMBER_F32)
    call.flags = 0
    if query >= 0:
        call.flags = MEMBER_FAMILY_QUERY
        call.block = query
    var extra = List[ResultArray]()
    _plan_enter(devices, driver)
    try:
        member_host_call(entry[].plan, entry[].record, MEMBER_OP_PREDICT, call, keys, values, MemberMatrix(), extra)
    finally:
        _plan_exit()
    return fields.mint()


def _int_key(value: Int) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_INT, Float64(value), Int64(value), String(""))


def _arima(a: _IntP, q: _IntP, forecast: Bool) raises -> Int:
    """bindings/parallel_forecast_native_door.mojo `_predict_arima` / `_forecast_arima`: the class, fitted, the
    model's mode, the exogenous refusal, the span (end exclusive; None: n_obs), series_per_shard, the devices; the
    batch's predictions series x (end - start), float32."""
    var name = String("forecast_arima") if forecast else String("predict_arima")
    # forecast_arima reaches `_predict_arima`'s class check (bindings/parallel_forecast_native_door.mojo:637): its words
    var refusal = String("TypeError: predict_arima requires mojolearn.ARIMA")
    var entry = par_state(q[2], refusal)
    var arima: List[String] = [String("ARIMA")]
    par_class_admit(entry, arima, refusal)
    var verb = String("forecast") if forecast else String("predict")
    par_fitted_admit(entry, "ValueError: mojolearn ARIMA: call fit() before " + verb)
    par_identical_admit("parallel ARIMA requires IDENTICAL numeric mode")
    var n_obs = Int(_attr_f64(entry, "n_obs_", 0.0))
    var batch = Int(_attr_f64(entry, "batch_size_", 1.0))
    var start = q[7]
    var end = n_obs
    if forecast:
        forecast_positive_admit(q[10], "steps")
        start = n_obs
        end = n_obs + q[10]
    else:
        forecast_exog_admit(Int(_attr_f64(entry, "n_exog_", 0.0)), a[6] != 0)
        if q[9] != 0:
            end = q[8]
        forecast_span_admit(start, end, "need 0 <= start < end; end is exclusive")
    if forecast:
        forecast_exog_admit(Int(_attr_f64(entry, "n_exog_", 0.0)), a[6] != 0)
    _ = par_width(q[5], "series_per_shard")
    if batch < 1:
        raise Error("ValueError: at least one series is required")
    var devices = par_devices(a[3], q[3])
    var keys = List[String]()
    var values = List[SchemaValue]()
    var query = -1
    if forecast:
        keys.append(String("steps"))
        values.append(_int_key(q[10]))
        query = _ARIMA_QUERY_FORECAST
    else:
        keys.append(String("start"))
        values.append(_int_key(start))
        keys.append(String("end"))
        values.append(_int_key(end))
    return _forecast_run(entry, devices, name, query, keys^, values^, batch, end - start)


def _hw(a: _IntP, q: _IntP, forecast: Bool) raises -> Int:
    """bindings/parallel_forecast_native_door.mojo `_predict_hw` / `_forecast_hw`: the class, fitted, the process
    mode, the span (out of sample only), the series index, series_per_shard, the devices; time-major steps x ts_num
    float32 (steps x 1 for one series or an index: Python's flat `(width,)`)."""
    var refusal = String("TypeError: requires mojolearn.ExponentialSmoothing")
    var entry = par_state(q[2], refusal)
    var hw: List[String] = [String("ExponentialSmoothing")]
    par_class_admit(entry, hw, refusal)
    par_fitted_admit(entry, "ValueError: fit the model before prediction")
    par_identical_admit("parallel forecasting requires IDENTICAL numeric mode")
    var batch = _int_value(entry, "ts_num", 1)
    var n = _endog_length(entry, batch)
    var start = n
    var end = n
    if forecast:
        forecast_positive_admit(q[10], "h")
        end = n + q[10]
    else:
        start = q[7]
        end = q[8]
        forecast_span_admit(start, end, "need 0 <= start < end")
        forecast_out_of_sample_admit(start, n)
    if q[12] != 0:
        forecast_index_admit(q[11], batch)
    _ = par_width(q[5], "series_per_shard")
    if batch < 1:
        raise Error("ValueError: at least one series is required")
    var devices = par_devices(a[3], q[3])
    var keys = List[String]()
    var values = List[SchemaValue]()
    var query = -1
    if forecast:
        keys.append(String("h"))
        values.append(_int_key(q[10]))
        query = _HW_QUERY_FORECAST
    else:
        keys.append(String("start"))
        values.append(_int_key(start))
        keys.append(String("end"))
        values.append(_int_key(end))
    if q[12] != 0:
        keys.append(String("index"))
        values.append(_int_key(q[11]))
    var cols = 1 if (q[12] != 0 or batch == 1) else batch
    var name = String("forecast_exponential_smoothing") if forecast else String("predict_exponential_smoothing")
    return _forecast_run(entry, devices, name, query, keys^, values^, end - start, cols)


def _endog_length(entry: MemberStatePtr, batch: Int) -> Int:
    """The fitted series' length (the old door's `n`): the constructor's `endog`, n values per series (an (n, ts_num)
    array or a vector of n)."""
    var at = _value_at(entry, "endog")
    if at < 0:
        return 0
    ref v = entry[].record.values[at]
    var count = v.lent_count if v.lent_data != 0 else len(v.numbers)
    if v.cols > 0:
        return count // v.cols
    return count // batch if batch > 1 else count


# ------------------------------------------------------------ cross_val_score (op 16): folds over the devices


def _cv_devices(a: _IntP, q: _IntP) raises -> List[Int]:
    """bindings/parallel_cv_native_run.mojo `cv_devices_admit` / `cv_vendor_admit`, in their words (the CV route's
    own: a CPU library is the CPU-only install's route, each index one independent unit)."""
    var count = q[3]
    var devices = List[Int](capacity=max(count, 1))
    if a[3] == 0 or count <= 0:
        raise Error("ValueError: devices must not be empty")
    var src = _F64P(unsafe_from_address=a[3])
    for i in range(count):  # small-loop(explicit worker indices, before any fit)
        var w = src[i]
        if w != w or w < 0.0 or w != Float64(Int(w)):
            raise Error("ValueError: devices must contain distinct nonnegative integers")
        var index = Int(w)
        for j in range(len(devices)):  # small-loop(earlier worker indices)
            if devices[j] == index:
                raise Error("ValueError: devices must not repeat a worker index")
        devices.append(index)
    var vendor = par_vendor_name()
    if vendor == "metal" and (len(devices) != 1 or devices[0] != 0):
        raise Error("NotImplementedError: Metal cross-validation supports devices=(0,) only")
    return devices^


def _gather_rows(src: Int, rows: List[Int64], width: Int, item: Int) -> List[UInt8]:
    """The listed rows of a row-major block (`width` elements of `item` bytes each): one row copy per row, the old
    worker's fold gather."""
    var out = List[UInt8](length=max(len(rows) * width * item, 1), fill=UInt8(0))
    var dst = Int(out.unsafe_ptr())
    var row_bytes = width * item
    for i in range(len(rows)):  # driver-loop: over one fold's rows (the fold's gather)
        unsafe_memcpy(dest=ParU8P(unsafe_from_address=dst + i * row_bytes),
                      src=ParU8P(unsafe_from_address=src + Int(rows[i]) * row_bytes), count=row_bytes)
    return out^


def _cross_val_score(a: _IntP, q: _IntP, f: _F64P) raises -> Int:
    """bindings/parallel_cv_native_door.mojo `msel_parallel_score`: the devices, error_score, the folds of
    cross_val_score's fold source (core/msel_fn_entry.mojo `_descriptor_folds`: cv None / int the default folds, a
    classifier's stratified; a splitter handle its split over X, y and groups), every fold a FRESH clone of the
    estimator (scikit-learn's clone) fitted on its train rows and scored on its test rows by the estimator's own score
    (scoring=None), fold f on device f mod D, one fold per unit at a time (the old waves). A failed fit or score is
    raised (error_score='raise': the first in fold order) or scored as error_score with scikit-learn's warning; when
    every fit fails, its ValueError. The scores are float64, in fold order."""
    var devices = _cv_devices(a, q)
    var entry = par_state(q[2], "TypeError: cross_val_score: estimator is a Mojolearn estimator (a state handle of "
        + "this library), got " + String(q[2]))
    par_named_admit(entry, "parallel cross_val_score")
    if q[15] != 0 or q[16] > 0:
        raise Error("NotImplementedError: mojolearn core C API: parallel_model_selection.cross_val_score scores with "
            + "the estimator's own score (scoring=None); a scorer name or a make_scorer specification is served by "
            + "model_selection.cross_val_score's fold scoring, which this driver does not call yet")
    var raise_errors = q[19] != 0
    var error_score = f[0]
    # the fold source's words (core/msel_fn_entry.mojo MSEL_FN request: a 1 y, 2 groups; q 0 n, 3 y's dtype, 4 groups'
    # dtype, 5 the estimator handle, 6 cv)
    var fa = List[Int](length=16, fill=0)
    var fq = List[Int](length=16, fill=0)
    fa[1] = a[1]
    fa[2] = a[5]
    fq[0] = q[0]
    fq[3] = q[4]
    fq[4] = q[17]
    fq[5] = q[2]
    fq[6] = q[14]
    var folds = _descriptor_folds(_IntP(unsafe_from_address=Int(fa.unsafe_ptr())),
                                  _IntP(unsafe_from_address=Int(fq.unsafe_ptr())))
    _ = len(fa)
    _ = len(fq)
    var k = len(folds.test)
    var n_dev = len(devices)
    var scores = List[Float64](length=max(k, 1), fill=0.0)
    var fit_failed = List[String](length=max(k, 1), fill=String(""))
    var score_failed = List[String](length=max(k, 1), fill=String(""))
    var scores_at = Int(scores.unsafe_ptr())
    var fit_at = Int(fit_failed.unsafe_ptr())
    var score_at = Int(score_failed.unsafe_ptr())
    var folds_at = Int(MutPointer(to=folds))
    var devices_at = Int(devices.unsafe_ptr())
    var entry_at = Int(entry)
    var x = a[0]
    var y = a[1]
    var d = q[1]
    var y_dtype = q[4]
    var y_item = member_dtype_bytes(y_dtype)

    def _unit(dev: Int) {imm scores_at, imm fit_at, imm score_at, imm folds_at, imm devices_at, imm entry_at,
                         imm n_dev, imm k, imm x, imm y, imm d, imm y_dtype, imm y_item}:
        var fs = MutPointer[MselSides, MutUntrackedOrigin](unsafe_from_address=folds_at)
        var src = MemberStatePtr(unsafe_from_address=entry_at)
        try:
            if dev >= k:
                return
            par_unit_enter(_IntP(unsafe_from_address=devices_at)[dev])
        except error:
            for fold in range(dev, k, n_dev):  # driver-loop: over this device's folds (each fails alike)
                (ParStrP(unsafe_from_address=fit_at) + fold)[] = String(error)
            return
        for fold in range(dev, k, n_dev):  # driver-loop: over this device's folds, one after another
            try:
                var twin = par_twin_unfitted(src)
                try:
                    var train = _gather_rows(x, fs[].train[fold], d, 4)
                    var train_y = _gather_rows(y, fs[].train[fold], 1, y_item)
                    var n_train = len(fs[].train[fold])
                    var call = MemberCall(twin.plan.route, twin.state)
                    call.x = MemberMatrix(Int(train.unsafe_ptr()), n_train, d, MEMBER_F32)
                    call.y = MemberMatrix(Int(train_y.unsafe_ptr()), n_train, 1, y_dtype)
                    call.classes = MEMBER_CLASSES_LABELS if _classifier(src) else 0
                    call.flags = 0
                    var kept = MemberFitKept()
                    try:
                        member_host_fit(twin.plan, twin.record, call, List[String](), List[SchemaValue](), kept)
                        twin.record.keep_fit(kept)
                        twin.record.fitted = True
                    except fit_error:
                        (ParStrP(unsafe_from_address=fit_at) + fold)[] = String(fit_error)
                    _ = len(train)
                    _ = len(train_y)
                    if (ParStrP(unsafe_from_address=fit_at) + fold)[].byte_length() == 0:
                        var test = _gather_rows(x, fs[].test[fold], d, 4)
                        var test_y = _gather_rows(y, fs[].test[fold], 1, y_item)
                        var n_test = len(fs[].test[fold])
                        var ask = MemberCall(twin.plan.route, twin.state)
                        ask.x = MemberMatrix(Int(test.unsafe_ptr()), n_test, d, MEMBER_F32)
                        ask.y = MemberMatrix(Int(test_y.unsafe_ptr()), n_test, 1, y_dtype)
                        ask.flags = 0
                        try:
                            member_host_apply(twin.plan, twin.record, MEMBER_OP_SCORE, ask)
                            (ParF64P(unsafe_from_address=scores_at) + fold)[] = ask.value
                        except score_error:
                            (ParStrP(unsafe_from_address=score_at) + fold)[] = String(score_error)
                        _ = len(test)
                        _ = len(test_y)
                finally:
                    par_twin_free(twin)
            except error:
                (ParStrP(unsafe_from_address=fit_at) + fold)[] = String(error)
        try:
            par_unit_exit()
        except:
            pass

    par_dispatch(_unit, n_dev, par_parallel_kind(entry))
    _ = len(devices)
    _ = len(folds.test)
    var names_out: List[String] = [String("scores")]
    var dtypes_out: List[Int] = [MEMBER_F64]
    var fields = FnResult(names_out^, dtypes_out^)
    var failed = List[String]()
    for fold in range(k):  # driver-loop: over the folds' outcomes, in fold order
        if fit_failed[fold].byte_length() > 0:
            if raise_errors:
                raise Error(fit_failed[fold])
            failed.append(fit_failed[fold].copy())
            scores[fold] = error_score
        elif score_failed[fold].byte_length() > 0:
            if raise_errors:
                raise Error(score_failed[fold])
            scores[fold] = error_score
            fields.notice(1, msel_score_failed_words(String(error_score), score_failed[fold]))
    if len(failed) > 0:
        if len(failed) == k:
            raise Error(msel_all_fits_failed_words(k, failed))
        # scikit-learn's FitFailedWarning (a RuntimeWarning subclass: category 2)
        fields.notice(2, msel_some_fits_failed_words(k, failed, String(error_score)))
    var address = fields.alloc(0, [k])
    unsafe_memcpy(dest=ParU8P(unsafe_from_address=address), src=ParU8P(unsafe_from_address=Int(scores.unsafe_ptr())),
                  count=8 * k)
    _ = len(scores)
    return fields.mint()


# ------------------------------------------------------------ the entry


def _ensemble_op(operation: Int, a: _IntP, q: _IntP) raises -> Int:
    if operation == PAR_FN_FIT_BOOSTING:
        var boosting: List[String] = [String("GradientBoosting"), String("GradientBoostingClassifier"),
                                      String("GradientBoostingRegressor")]
        return _coop_fit(a, q, boosting^, "TypeError: requires mojolearn.GradientBoosting", "fit_boosting",
                         "gbdt_fit", True, True, False, False)
    if operation == PAR_FN_FIT_FOREST:
        return _fit_forest(a, q)
    if operation == PAR_FN_FIT_ISOLATION_FOREST:
        var iforest: List[String] = [String("IsolationForest")]
        return _coop_fit(a, q, iforest^, "TypeError: requires mojolearn.IsolationForest", "fit_isolation_forest",
                         "iforest_fit", False, False, True, False)
    if operation == PAR_FN_SCORE_ISOLATION_FOREST:
        var iforest: List[String] = [String("IsolationForest")]
        var member_op = _iforest_method(q[6])
        return _coop_query(a, q, iforest^, "TypeError: requires mojolearn.IsolationForest",
                           "parallel score_isolation_forest requires IDENTICAL numeric mode", "iforest_score",
                           member_op, MEMBER_I64 if member_op == MEMBER_OP_PREDICT else MEMBER_F64)
    if operation == PAR_FN_FIT_ORDERED_RMSE:
        var ordered: List[String] = [String("OrderedRMSE")]
        return _coop_fit(a, q, ordered^, "TypeError: requires mojolearn.OrderedRMSE", "fit_ordered_rmse",
                         "ordered_rmse_fit", True, True, False, True)
    var freq: List[String] = [String("ExperimentalTwoLevelFeatureFreq")]
    return _coop_fit(a, q, freq^, "TypeError: requires mojolearn.ExperimentalTwoLevelFeatureFreq", "fit_feature_freq",
                     "gbdt_fit", True, True, False, False)


def _graph_op(operation: Int, a: _IntP, q: _IntP) raises -> Int:
    if operation == PAR_FN_FIT_GRAPH:
        var graph: List[String] = [String("AgglomerativeClustering"), String("SpectralClustering"), String("UMAP")]
        return _coop_fit(a, q, graph^, "TypeError: requires mojolearn.AgglomerativeClustering", "fit_graph",
                         "graph_fit", False, False, False, False)
    var umap: List[String] = [String("UMAP")]
    return _coop_query(a, q, umap^, "TypeError: requires mojolearn.UMAP", "requires an IDENTICAL fitted UMAP",
                       "umap_transform", MEMBER_OP_TRANSFORM, MEMBER_F32)


def parallel_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The typed entry `mojolearn.parallel.functions.v1` (module note): one public call, its result word."""
    try:
        if (na != PAR_FN_ADDRESSES or np != PAR_FN_INTS or nf != PAR_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: parallel function entry: the request layout differs")
        if operation < 0 or operation >= PAR_FN_OPERATION_COUNT:
            raise Error("RuntimeError: unknown parallel function " + String(operation))
        var a = _IntP(unsafe_from_address=aa)
        var q = _IntP(unsafe_from_address=pp)
        var f = _F64P(unsafe_from_address=ff)
        var word = 0
        if operation <= PAR_FN_FIT_FEATURE_FREQ:
            word = _ensemble_op(operation, a, q)
        elif operation == PAR_FN_PREDICT_ARIMA or operation == PAR_FN_FORECAST_ARIMA:
            word = _arima(a, q, operation == PAR_FN_FORECAST_ARIMA)
        elif operation == PAR_FN_PREDICT_ES or operation == PAR_FN_FORECAST_ES:
            word = _hw(a, q, operation == PAR_FN_FORECAST_ES)
        elif operation == PAR_FN_FIT_GPC:
            word = _fit_gpc(a, q)
        elif operation == PAR_FN_PREDICT_GPC:
            word = _predict_gpc(a, q)
        elif operation == PAR_FN_FIT_GRAPH or operation == PAR_FN_TRANSFORM_UMAP:
            word = _graph_op(operation, a, q)
        elif operation == PAR_FN_FIT_SCALER:
            word = _fit_scaler(a, q)
        elif operation == PAR_FN_TRANSFORM_SCALER:
            word = _transform_scaler(a, q)
        else:
            word = _cross_val_score(a, q, f)
        _IntP(unsafe_from_address=result)[] = word
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
