# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
  0   parallel_ensemble.fit_boosting                   cooperative fit (driver gbdt_fit); eval_set the fit's keyword
                                                       arrays (lane lack-a2's core/member_fit_arrays.mojo)
  1   parallel_ensemble.fit_forest                     shard: tree-ID ranges, joined, imported into the state
  2   parallel_ensemble.fit_isolation_forest           cooperative fit (iforest_fit; the member reads call.devices)
  3   parallel_ensemble.score_isolation_forest         cooperative query (iforest_score)
  4   parallel_ensemble.fit_ordered_rmse               cooperative fit (ordered_rmse_fit; permutation a fit keyword)
  5   parallel_ensemble.fit_feature_freq               cooperative fit (gbdt_fit)
  6   parallel_forecasting.predict_arima               shard: series ranges, each a SERIES TWIN on its device
  7   parallel_forecasting.forecast_arima              the same, steps ahead
  8   parallel_forecasting.predict_exponential_smoothing   the same, out of sample
  9   parallel_forecasting.forecast_exponential_smoothing  the same, h ahead
  10  parallel_gaussian_process.fit_gaussian_process_classifier       shard: class ranges (the GP one-class fit form)
  11  parallel_gaussian_process.predict_gaussian_process_classifier   shard: row blocks
  12  parallel_graph.fit_graph                         cooperative fit (graph_fit)
  13  parallel_graph.transform_umap                    cooperative query (umap_transform)
  14  parallel_preprocessing.fit_scaler                shard: column blocks, joined, imported into the state
  15  parallel_preprocessing.transform_scaler          shard: row blocks
  16  parallel_model_selection.cross_val_score         shard: folds, one per device unit at a time (a scorer: misc-a's
                                                       fold scoring, one carrier per fold)

THE REQUEST (descriptor layout: PAR_FN_ADDRESSES, PAR_FN_INTS, PAR_FN_FLOATS; every op the same words):
  a: 0 X (float32 row-major, the call's cast), 1 y (as given; its MEMBER dtype at q 4), 2 sample_weight (float32),
     3 devices (float64 words of the int list, q 3 of them), 4 permutation (int64), 5 groups (as given; dtype q 17),
     6 exog (float32), 7 scoring's UTF-8 bytes when it is a name (q 16 of them), 8 eval_set's X_eval (float32, q 20 x
     d), 9 its y_eval (as given, dtype q 21), 10 its group ids (as given, dtype q 22; 0 none), 11 unused
  q: 0 n (X's rows), 1 d (X's columns), 2 the estimator's state handle, 3 the devices' count, 4 y's dtype,
     5 the shard width (trees_per_shard, columns_per_shard, series_per_shard; 0 none), 6 the method code,
     7 start, 8 end, 9 1: end given, 10 steps / h, 11 index, 12 1: index given, 13 inverse, 14 cv (0 None, an int,
     or a splitter's handle), 15 scoring's handle (0 None), 16 scoring name's byte count, 17 groups' dtype,
     18 exog's rows, 19 1: error_score is 'raise', 20 eval_set's rows, 21 y_eval's dtype, 22 the eval group ids'
     dtype, 23 unused (eval_set is given when its X_eval address is)
  f: 0 error_score's number
THE RESULT WORD: a fit, the estimator's handle (the same state, fitted: Python returns the same estimator); a query,
the RESULT the entry mints (its fields the function's outputs).

FORECASTING (lane p1b2; lane p1b ran the whole batch as one call): the old door's series shards (`_predict_arima`,
`_predict_hw`): whole series in series_per_shard ranges, range r on device r mod D, each answered by that device's
SERIES TWIN of the fit (ARIMA: the range's rows borrowed by IMPORT; ExponentialSmoothing: the range's columns of its
components, by the member's series import), placed once per fit and reused across calls (core/parallel_drive.mojo
THE TWIN CACHE: the old stored generation); every series is its own, so every column's answer is the batch's.

DEVICES RUN TOGETHER (lane p1b2): every shard driver dispatches its device units on the host's workers at once, each
on its own states (core/parallel_drive.mojo `par_dispatch`).

CARE: once per call: the admissions, the plan bound, the cache lookups (one lock each); a device's copy of a fitted
state is made once per FIT of the state and reused by later calls (THE TWIN CACHE), a fit driver's fresh copies once
per call (they are the fit); the merges' byte moves; nothing per row here (row blocks are views of the caller's X).
State: none of its own (the RESULT is the caller's; a fit's state is the caller's; the twin cache is
core/parallel_drive.mojo's).
"""
from std.memory import unsafe_memcpy
from core.nan_canon import nan_f64  # the one float64 NaN word, a constant (never a run-time 0 / 0)
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_abi import (
    MemberCall, MemberMatrix, member_call, MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA,
    MEMBER_OP_DECISION, MEMBER_OP_SCORE, MEMBER_OP_TRANSFORM, MEMBER_OP_INVERSE_TRANSFORM, MEMBER_OP_SCORE_SAMPLES,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_BLOCK_BY_INDEX, MEMBER_BLOCK_SCALARS, MEMBER_IMPORT_DONE,
    MEMBER_FAMILY_QUERY, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, member_dtype_bytes,
)
from core.member_labels import MEMBER_CLASSES_LABELS, MEMBER_LABELS_TEXT
from core.member_state_entry import MemberStatePtr
from core.member_state_ops import member_state_fit
# THE SEED OF EVERY FIT of cross_val_score's folds (core/seed_fit_words.mojo THE RULE): one seeded copy per fold
from core.member_state_ops import member_seed_fold_copies, member_seed_copies_free
from core.member_state_entry import member_state_find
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
from ensemble.forest_member_flags import FM_FLAG_TREE_START  # lane untangle2-meta: the word, not the forest run
from ensemble.forest_member_flags import FM_BLOCK_NODE_COUNTS  # the node counts' block number (the words leaf)
from parallel.parallel_drive import (
    ParIntP, ParF64P, ParF32P, ParU8P, ParStrP, par_devices, par_route_admit, par_state,
    par_class_admit, par_fitted_admit, par_named_admit, par_width, par_coop_enter, par_coop_exit, par_twin_unfitted,
    par_twin_free, par_dispatch, par_unit_enter, par_unit_exit, par_errors_raise, par_query_rows, par_shards,
    par_gather_cols, par_place_cols, par_rebase_offsets, par_vendor_name, par_epoch, par_twin_sweep, par_twin_take,
    par_twin_put, par_twin_give, par_twin_heap, par_cut, PAR_TWIN_SERIES,
)
from core.member_abi import MEMBER_SERIES_MAJOR, MEMBER_BLOCK_FAMILY
from core.member_labels import MemberLabels, member_labels_encode
from core.member_host_door import member_host_clone
from core.member_host_surface import member_host_shape
from core.member_schema_types import SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT
from core.member_schema_types import SCHEMA_VALUE_FLOAT  # audit doors-meta (P2): the carrier's numeric error_score
from core.member_fit_arrays import member_fit_arrays, FitArraysHeld
from model_selection.msel_cv_entry import (
    _Request, _carrier, _free as _cv_free, _explicit_folds, _carrier_fit, _scores, MSEL_CV_ADDRESSES, MSEL_CV_INTS,
    msel_carrier_fit_words, msel_carrier_score_failed,
)
from gaussian_process.gp_class_range_words import GP_FIT_CLASS_RANGE, GP_CLASS_RANGE_SPAN  # lane untangle3: the words leaf
from sequence.forecast_x_words import FX_BLOCK_HW_COMPS, FX_BLOCK_HW_STATS, FX_BLOCK_HW_FLAGS
from core.device_plan import device_plan_enter, device_plan_exit, DEVICE_PLAN_WORKER, device_plan_logical
from parallel.parallel_plan_run import plan_one_gpu_admits
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from parallel.parallel_shard_common_run import shard_bounds, shard_read_shift
from parallel.parallel_shard_native_run import (
    shard_positive_admit, shard_features_admit, scaler_weight_admit, forest_count_admit, SHARD_INT32_LIMIT,
)
from parallel.parallel_forecast_native_run import (
    forecast_exog_admit, forecast_span_admit, forecast_positive_admit, forecast_out_of_sample_admit,
    forecast_index_admit,
)
from model_selection.msel_fn_entry import _descriptor_folds
from model_selection.msel_split_spec_run import MselSides
from model_selection.msel_search_run import msel_all_fits_failed_words, msel_some_fits_failed_words, msel_score_failed_words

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
comptime PAR_FN_ADDRESSES = 12
comptime PAR_FN_INTS = 24
comptime PAR_FN_FLOATS = 1
#: the eval_set words (THE REQUEST above; lane p1b2)
comptime PAR_A_EVAL_X = 8
comptime PAR_A_EVAL_Y = 9
comptime PAR_A_EVAL_GROUPS = 10
comptime PAR_Q_EVAL_ROWS = 20
comptime PAR_Q_EVAL_Y_DTYPE = 21
comptime PAR_Q_EVAL_GROUPS_DTYPE = 22
comptime PAR_Q_EVAL_GIVEN = 23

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
    """The features the fit saw: the record's fitted shape [features, outputs, classes] when the door keeps one, else
    the member's own shape reading (core/member_host_surface.mojo `member_host_shape`: the Scaler's SCALARS[0]); -1
    when neither says. rt-classical: the record keeps no shape for a family with its own reading (the scalers:
    `member_host_shape_from_fit` False), so transform_scaler compared X's columns with -1 and always refused. Once
    per call (one export of a scaler's scalars)."""
    if len(entry[].record.fitted_shape) > 0:
        return entry[].record.fitted_shape[0]
    try:
        var shape = member_host_shape(entry[].plan, entry[].state, entry[].record.mask, entry[].record.fitted_shape)
        if len(shape) > 0:
            return shape[0]
    except:
        pass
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
    # fast-kernels (2026-12-07): every cooperative fit runs in a `fast` library: the plan is bound around the
    # estimator's own fit and each family underneath shards with its one-device fast kernel per owner (GBDT feature
    # shards: gbdt/methods/pointwise_multi_gpu.mojo; hierarchy distance rows: core/gemm.mojo
    # `fast_gram_output_rows`; kNN, KMeans and the IsolationForest trees by fast-refusals), or refuses in its own
    # plain words where `fast` has none (SVM kernel rows). The identical library never raised here (compile time).
    _ = public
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
    # fit_boosting's eval_set (lane p1b2; was refused): the validation data as the estimator's own fit takes it, the
    # fit's keyword arrays (lane lack-a2, core/member_fit_arrays.mojo `member_fit_arrays`: key "eval_set" once per
    # tuple item, X_eval then y_eval then, for a query-wise loss, its group ids; their checks, casts and words are the
    # fit door's), into the member call before the fit. `held` keeps the casts alive past the member's FIT.
    var held = FitArraysHeld()
    if a[PAR_A_EVAL_X] != 0:
        var akeys = List[String]()
        var views = List[MemberMatrix]()
        akeys.append(String("eval_set"))
        views.append(MemberMatrix(a[PAR_A_EVAL_X], q[PAR_Q_EVAL_ROWS], q[1], MEMBER_F32))
        akeys.append(String("eval_set"))
        views.append(MemberMatrix(a[PAR_A_EVAL_Y], q[PAR_Q_EVAL_ROWS], 1, q[PAR_Q_EVAL_Y_DTYPE]))
        if a[PAR_A_EVAL_GROUPS] != 0:
            akeys.append(String("eval_set"))
            views.append(MemberMatrix(a[PAR_A_EVAL_GROUPS], q[PAR_Q_EVAL_ROWS], 1, q[PAR_Q_EVAL_GROUPS_DTYPE]))
        member_fit_arrays(entry[].record, akeys, views, call, held)
    par_coop_enter(devices, driver)
    try:
        member_state_fit(entry, call, 0, q[0], q[1], keys, values)
    finally:
        par_coop_exit()
    _ = len(devices)  # read through call.devices by the member's fit
    _ = len(held.eval_x)  # the eval casts are read by the member's fit through `call`
    return q[2]


# ------------------------------------------------------------ THE COOPERATIVE QUERIES (ops 3, 13)


def _coop_query(a: _IntP, q: _IntP, var names: List[String], refusal: String, mode_text: String, driver: String,
                operation: Int, fallback_dtype: Int) raises -> Int:
    """A cooperative query (`score_isolation_forest`, `transform_umap`): admissions as `_coop_fit`, the answer sized
    by the member and minted as the RESULT field "value"."""
    var entry = par_state(q[2], refusal)
    par_class_admit(entry, names, refusal)
    var devices = par_devices(a[3], q[3])
    # fast-kernels (2026-12-07): as `_coop_fit`: the estimator's own query under the bound plan, in this library's
    # mode (IsolationForest scores, UMAP's transform), as the identical library runs it. The identical library never
    # raised here (compile time).
    _ = mode_text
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
    # The old door's refusal, in its words (bindings/trees_public_forest_door.mojo:1222 forest_shard_prepare): a
    # RandomForest's OOB outputs need the whole forest, so a tree-ID shard never fits with oob_score (the shard
    # fit's own "OOB scoring requires the complete forest", ensemble/randomforest.mojo, came only after shard 0 had
    # fitted). Once per call.
    if entry[].record.name.startswith("RandomForest") and _int_value(entry, "oob_score", 0) != 0:
        raise Error("auxiliary outputs require a complete forest, not a tree-ID shard")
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
    # lane fix-round2: y's spec is the labels form "[n] or [n,t]" (str labels are a TEXT array: n NUL-ended values in
    # t bytes, int 6; core/schema/functions/parallel_ensemble.json). A number y is one value per row, as its "[n]"
    # shape was: a matrix of more than one column is refused in the words that shape gave (each shard reads n values).
    # One compare per call.
    if y_dtype != MEMBER_LABELS_TEXT and q[6] != 1:
        raise Error("ValueError: fit_forest(): y must be 1-dimensional, got 2 dimensions")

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

    par_dispatch(_unit, n_dev)
    _ = len(bounds)
    _ = len(devices)
    par_errors_raise(errors)
    _forest_publish(entry, parts, count)
    entry[].record.keep_fit(kept)
    entry[].record.fitted = True
    return q[2]


def _forest_publish(entry: MemberStatePtr, parts: List[_Blocks], count: Int) raises:
    """The joined model imported into the caller's state: offsets rebased, colid / quesval / left_child (1 x nodes)
    and leaves (nodes x outputs) joined in range order, the node counts joined the same way when the ranges hold them
    (`_join_node_counts`), the first range's SCALARS with the joined tree and node counts; the importances,
    out-of-bag outputs and fit loop of a range are not the forest's (a tree-range fit reports none, as the old PACK:
    `forest_fit_loop_store(fields, -1, 0)`)."""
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
    _join_node_counts(entry, parts, nodes)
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


def _counts_index(part: _Blocks) -> Int:
    """The walk position of a range's node counts block (FM_BLOCK_NODE_COUNTS), or -1 when the range holds none."""
    for i in range(len(part.names)):  # small-loop(one range's fitted blocks: under a dozen)
        if part.names[i] == FM_BLOCK_NODE_COUNTS:
            return i
    return -1


def _join_node_counts(entry: MemberStatePtr, parts: List[_Blocks], nodes: Int) raises:
    """THE NODE COUNTS (2026-12-15): each node's training row count, joined in range order like colid (a tree is a pure
    function of its global ID, so each range's counts are the plain fit's counts of the same trees) and imported before
    the completing scalars, so the joined state holds exactly what `RandomForest*.fit` / `ExtraTrees*.fit` keeps. The
    ranges fit with the caller's parameters and weights, so they hold counts all together: every fit keeps them (a
    fit over a weighted objective keeps weight units, and every range's fit takes the one weight scale of the
    caller's weights, so the joined units are the plain fit's); the all-or-none test below stays for a state that
    holds none. Once per call: one copy of n_nodes int32 words, after the ranges' fits."""
    var first = _counts_index(parts[0])
    for p in range(1, len(parts)):  # driver-loop: over the tree ranges
        if (_counts_index(parts[p]) < 0) != (first < 0):
            var which = String(" holds no node counts while range 0 does")
            if first < 0:
                which = String(" holds node counts while range 0 does not")
            raise Error("RuntimeError: mojolearn core C API: fit_forest: tree range " + String(p) + which)
    if first < 0:
        return
    var flat = List[Int32](length=max(nodes, 1), fill=Int32(0))
    var at = 0
    for p in range(len(parts)):  # driver-loop: over the tree ranges
        var k = _counts_index(parts[p])
        var count = parts[p].rows[k] * parts[p].cols[k]
        if count != parts[p].cols[1] or at + count > nodes:
            raise Error("RuntimeError: mojolearn core C API: fit_forest: tree range " + String(p) + " holds "
                + String(count) + " node counts for " + String(parts[p].cols[1]) + " nodes")
        if count > 0:
            unsafe_memcpy(dest=ParU8P(unsafe_from_address=Int(flat.unsafe_ptr()) + 4 * at),
                          src=ParU8P(unsafe_from_address=Int(parts[p].data[k].unsafe_ptr())), count=4 * count)
        at += count
    _import_block(entry, FM_BLOCK_NODE_COUNTS, 1, nodes, MEMBER_I32, Int(flat.unsafe_ptr()), False, 0)
    _ = len(flat)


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
    # fast-refusals (2026-12-07): no mode refusal; each column block's statistics are its own fresh scaler's fit in
    # this library's mode (was par_identical_admit "parallel scalers require IDENTICAL numeric mode", fast only).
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

    par_dispatch(_unit, n_dev)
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
    # fast-refusals (2026-12-07): no mode refusal; every element's answer is its own column's statistics over its
    # own value, in this library's mode (was par_identical_admit, fast only).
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
    par_query_rows(entry, q[2], devices, operation, a[0], q[0], q[1], MEMBER_F32, address, q[1], MEMBER_F32, 0, shards)
    return fields.mint()


# ------------------------------------------------------------ the Gaussian process classifier (ops 10, 11)


comptime _GPC_CLASS_TEXT = "TypeError: requires mojolearn.GaussianProcessClassifier"


#: GaussianProcessClassifier's fitted blocks by index (gaussian_process/gp_member.mojo CLASSIFIER BLOCKS): 0 scalars
#: (word 4 the binary fits m), 1 X_train_, 2 y_train_ (m x n), 3 L_ (m * n x n), 4 pi_ (m x n), 5 W_sr_ (m x n),
#: 6 / 7 the kernel, 8 the fits' scalars (m x 3): blocks 2, 3, 4, 5 and 8 are per binary fit, end to end in class order
comptime _GPC_PER_FIT_BLOCKS = 316  # bits 2, 3, 4, 5 and 8


def _fit_gpc(a: _IntP, q: _IntP) raises -> Int:
    """bindings/parallel_shard_native_door.mojo `_fit_gpc` (lane p1b2: the class split; was the member's whole fit
    under the bound plan): the class, IDENTICAL, the devices, the labels ENCODED ONCE here (the old door's
    `gp_encode_labels_transport`: core/member_labels.mojo `member_labels_encode`, the same classes and codes the
    member's fit makes); the one-vs-rest binary fits (one for two classes, else one per class: m) cut into contiguous
    class ranges, one per device, each fitted ON ITS DEVICE by a fresh copy of the estimator through the GP member's
    ONE-CLASS FIT FORM (gaussian_process/gp_member.mojo GP_FIT_CLASS_RANGE: only the binary fits [c0, c1), on the codes;
    the old worker's GPC_CLASS_FIT per class column), the devices together; their per-fit blocks joined in class order
    and imported into the caller's state with the first range's scalars (m the whole count), X_train_ and kernel. Each
    binary fit is a function of its class column alone, so the state is the one-device fit (no bit moves)."""
    var entry = par_state(q[2], String(_GPC_CLASS_TEXT))
    var gpc: List[String] = [String("GaussianProcessClassifier")]
    par_class_admit(entry, gpc, String(_GPC_CLASS_TEXT))
    # fast-refusals (2026-12-07): no mode refusal; each class's binary fit and each row's prediction is its own, in
    # this library's mode (was par_identical_admit "parallel GPC requires IDENTICAL numeric mode", fast only).
    var devices = par_devices(a[3], q[3])
    par_route_admit(devices, "fit_gaussian_process_classifier", False)
    par_named_admit(entry, "fit_gaussian_process_classifier")
    var n = q[0]
    var d = q[1]
    var codes = List[Int32]()
    var labels = member_labels_encode(MemberMatrix(a[1], n, 1, q[4]), String("GaussianProcessClassifier"), codes)
    var k = labels.count()
    if k < 2:
        raise Error("ValueError: GaussianProcessClassifier requires 2 or more distinct classes; got " + String(k)
            + " class")
    var m = 1 if k == 2 else k
    var n_dev = len(devices)
    var used = min(n_dev, m)
    var parts = List[_Blocks](capacity=used)
    for _ in range(used):  # driver-loop: one export slot per class range
        parts.append(_Blocks())
    var kept = MemberFitKept()
    var errors = List[String](length=used, fill=String(""))
    var parts_at = Int(parts.unsafe_ptr())
    var kept_at = Int(MutPointer(to=kept))
    var errors_at = Int(errors.unsafe_ptr())
    var devices_at = Int(devices.unsafe_ptr())
    var entry_at = Int(entry)
    var codes_at = Int(codes.unsafe_ptr())
    var x = a[0]

    def _unit(u: Int) {imm parts_at, imm kept_at, imm errors_at, imm devices_at, imm entry_at, imm codes_at, imm x,
                       imm n, imm d, imm k, imm m, imm used}:
        try:
            var c0 = par_cut(u, m, used)
            var c1 = par_cut(u + 1, m, used)
            var src = MemberStatePtr(unsafe_from_address=entry_at)
            par_unit_enter(_IntP(unsafe_from_address=devices_at)[u])
            try:
                var twin = par_twin_unfitted(src)
                try:
                    var call = MemberCall(twin.plan.route, twin.state)
                    call.x = MemberMatrix(x, n, d, MEMBER_F32)
                    call.y = MemberMatrix(codes_at, n, 1, MEMBER_I32)
                    call.classes = k
                    call.flags = GP_FIT_CLASS_RANGE
                    call.value = Float64(c0 * GP_CLASS_RANGE_SPAN + c1)
                    var mine = MemberFitKept()
                    member_host_fit(twin.plan, twin.record, call, List[String](), List[SchemaValue](), mine)
                    (MutPointer[_Blocks, MutUntrackedOrigin](unsafe_from_address=parts_at) + u)[] = _export_all(twin)
                    if u == 0:
                        swap(MutPointer[MemberFitKept, MutUntrackedOrigin](unsafe_from_address=kept_at)[], mine)
                finally:
                    par_twin_free(twin)
            finally:
                par_unit_exit()
        except error:
            (ParStrP(unsafe_from_address=errors_at) + u)[] = String(error)

    par_dispatch(_unit, used)
    _ = len(devices)
    _ = len(codes)
    par_errors_raise(errors)
    _gpc_publish(entry, parts, m)
    # the classes encoded here are the fit's (the twins fitted on their codes)
    kept.labels_set = True
    kept.labels = List[MemberLabels]()
    kept.labels.append(labels^)
    entry[].record.keep_fit(kept)
    entry[].record.fitted = True
    return q[2]


def _gpc_publish(entry: MemberStatePtr, parts: List[_Blocks], m: Int) raises:
    """The class ranges' blocks joined into the caller's state (`_fit_gpc`): every per-fit block (_GPC_PER_FIT_BLOCKS)
    end to end in range order (rows add up: m fits), the scalars of the first range with word 4 = m, X_train_ and the
    kernel of the first; imported in the walk's order, the last with MEMBER_IMPORT_DONE and the class count."""
    var count = len(parts[0].names)
    entry[].record.forget_fit()
    var classes = 0
    for i in range(count):  # driver-loop: over the classifier's fitted blocks
        var last = i == count - 1
        var name = parts[0].names[i]
        var dtype = parts[0].dtypes[i]
        if i == 0:
            var words = List[Float64](length=max(parts[0].cols[0] * max(parts[0].rows[0], 1), 1), fill=0.0)
            var src = ParF64P(unsafe_from_address=Int(parts[0].data[0].unsafe_ptr()))
            for w in range(len(words)):  # small-loop(the sixteen scalar words)
                words[w] = src[w]
            if len(words) > 4:
                words[4] = Float64(m)
            classes = Int(words[3]) if len(words) > 3 else 0
            _import_block(entry, name, parts[0].rows[0], parts[0].cols[0], MEMBER_F64, Int(words.unsafe_ptr()), last,
                          classes)
            _ = len(words)
        elif ((_GPC_PER_FIT_BLOCKS >> i) & 1) != 0:
            var item = member_dtype_bytes(dtype)
            var rows = 0
            for p in range(len(parts)):  # driver-loop: over the class ranges
                rows += parts[p].rows[i]
            var cols = parts[0].cols[i]
            var joined = List[UInt8](length=max(rows * cols * item, 1), fill=UInt8(0))
            var at = 0
            for p in range(len(parts)):  # driver-loop: over the class ranges, in class order
                var bytes = parts[p].rows[i] * parts[p].cols[i] * item
                if bytes > 0:
                    unsafe_memcpy(dest=ParU8P(unsafe_from_address=Int(joined.unsafe_ptr()) + at),
                                  src=ParU8P(unsafe_from_address=Int(parts[p].data[i].unsafe_ptr())), count=bytes)
                at += bytes
            _import_block(entry, name, rows, cols, dtype, Int(joined.unsafe_ptr()), last, classes)
            _ = len(joined)
        else:
            _import_block(entry, name, parts[0].rows[i], parts[0].cols[i], dtype,
                          Int(parts[0].data[i].unsafe_ptr()), last, classes)


def _predict_gpc(a: _IntP, q: _IntP) raises -> Int:
    """bindings/parallel_shard_native_door.mojo `_predict_gpc`: the class, IDENTICAL, the method, fitted, the feature
    count; row blocks over the devices (every row's prediction is its own), each device's fitted copy answering its
    blocks."""
    var entry = par_state(q[2], String(_GPC_CLASS_TEXT))
    var gpc: List[String] = [String("GaussianProcessClassifier")]
    par_class_admit(entry, gpc, String(_GPC_CLASS_TEXT))
    # fast-refusals (2026-12-07): no mode refusal; each class's binary fit and each row's prediction is its own, in
    # this library's mode (was par_identical_admit "parallel GPC requires IDENTICAL numeric mode", fast only).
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
    par_query_rows(entry, q[2], devices, operation, a[0], q[0], q[1], MEMBER_F32, probe.dst.data, probe.dst.cols,
                   probe.dst.dtype, 0, shards)
    return fields.mint()


# ------------------------------------------------------------ the forecasters (ops 6 - 9)

#: the forecasters' fitted blocks by name: ARIMA (tsa/forecast_member.mojo FITTED-STATE BLOCKS: SCALARS [kind, series,
#: observations, n_exog, N], FAMILY the series (series x observations), +1 the regressors ((series * observations) x
#: n_exog), +2 params_ (series x N)); ExponentialSmoothing (sequence/forecast_x_member.mojo, lane p1b2's raw blocks:
#: SCALARS [kind, series, observations, seasonal_periods, ...], FAMILY the series (ts_num x n), FX_BLOCK_HW_COMPS the
#: packed time-major components (3 * steps x ts_num), _STATS (4 x ts_num), _FLAGS (int32 2 x ts_num))
comptime _ARIMA_Y = MEMBER_BLOCK_FAMILY
comptime _ARIMA_EXOG = MEMBER_BLOCK_FAMILY + 1
comptime _ARIMA_PARAMS = MEMBER_BLOCK_FAMILY + 2


struct _SeriesSource(Copyable, Movable):
    """The fitted forecaster's blocks a series twin is cut from (views, exported ONCE per call on the calling thread:
    valid until the state's next fit, import or free; every twin made from them is keyed by the fit epoch)."""
    var arima: Bool
    var scalars: MemberMatrix
    var series: MemberMatrix
    var exog: MemberMatrix
    var params: MemberMatrix
    var comps: MemberMatrix
    var stats: MemberMatrix
    var flags: MemberMatrix

    def __init__(out self, arima: Bool):
        self.arima = arima
        self.scalars = MemberMatrix()
        self.series = MemberMatrix()
        self.exog = MemberMatrix()
        self.params = MemberMatrix()
        self.comps = MemberMatrix()
        self.stats = MemberMatrix()
        self.flags = MemberMatrix()


def _export_named(entry: MemberStatePtr, block: Int) raises -> MemberMatrix:
    var ask = MemberCall(entry[].plan.route, entry[].state)
    ask.block = block
    ask.flags = 0
    _ = member_call(entry[].plan.member, MEMBER_OP_EXPORT, ask)
    return ask.dst


def _series_source(entry: MemberStatePtr, arima: Bool) raises -> _SeriesSource:
    var s = _SeriesSource(arima)
    s.scalars = _export_named(entry, MEMBER_BLOCK_SCALARS)
    s.series = _export_named(entry, MEMBER_BLOCK_FAMILY)
    if arima:
        s.exog = _export_named(entry, _ARIMA_EXOG)
        s.params = _export_named(entry, _ARIMA_PARAMS)
    else:
        s.comps = _export_named(entry, FX_BLOCK_HW_COMPS)
        s.stats = _export_named(entry, FX_BLOCK_HW_STATS)
        s.flags = _export_named(entry, FX_BLOCK_HW_FLAGS)
    return s^


def _twin_import(twin: MemberNamed, block: Int, view: MemberMatrix, flags: Int, done: Bool, classes: Int) raises:
    var call = MemberCall(twin.plan.route, twin.state)
    call.block = block
    call.flags = flags | (MEMBER_IMPORT_DONE if done else 0)
    call.classes = classes
    call.x = view
    _ = member_call(twin.plan.member, MEMBER_OP_IMPORT, call)


def _series_twin(src: MemberStatePtr, s: _SeriesSource, lo: Int, hi: Int) raises -> MemberNamed:
    """THE SERIES TWIN (lane p1b2, the old door's stored generation shard: `_predict_arima` / `_predict_hw`): a fresh
    copy of the forecaster holding only series [lo, hi) of the fit. ARIMA: its series, regressors and params_ rows
    BORROWED in place (IMPORT with MEMBER_SERIES_MAJOR, `classes` 1: frozen until the next fit, so the twin's device
    copy is made once at its first predict: tsa/forecast_member.mojo THE PUBLIC FORM), no copy. ExponentialSmoothing:
    its series rows and the series' columns of the packed components and statistics (one gather each, once per twin:
    the old door's `forecast_gather_cols` per stored generation), imported (sequence/forecast_x_member.mojo THE SERIES
    IMPORT). Made on the unit's thread (its device), once per fit per device and range (THE TWIN CACHE)."""
    var twin = member_host_clone(src[].record)
    try:
        var w = hi - lo
        var words = List[Float64](length=s.scalars.cols * max(s.scalars.rows, 1), fill=0.0)
        var sw = ParF64P(unsafe_from_address=s.scalars.data)
        for i in range(len(words)):  # small-loop(the forecaster's scalar words)
            words[i] = sw[i]
        words[1] = Float64(w)
        var scalars = MemberMatrix(Int(words.unsafe_ptr()), 1, len(words), MEMBER_F64)
        if s.arima:
            var obs = s.series.cols
            _twin_import(twin, MEMBER_BLOCK_SCALARS, scalars, MEMBER_SERIES_MAJOR, False, 0)
            _twin_import(twin, _ARIMA_Y, s.series.rows_from(lo, w), MEMBER_SERIES_MAJOR, False, 0)
            if s.exog.rows > 0:
                _twin_import(twin, _ARIMA_EXOG, s.exog.rows_from(lo * obs, w * obs), MEMBER_SERIES_MAJOR, False, 0)
            _twin_import(twin, _ARIMA_PARAMS, s.params.rows_from(lo, w), MEMBER_SERIES_MAJOR, True, 1)
        else:
            var b = s.series.rows
            var steps3 = s.comps.rows
            var comps = par_gather_cols(s.comps.data, steps3, b, lo, w, 4)
            var stats = par_gather_cols(s.stats.data, s.stats.rows, b, lo, w, 4)
            var flags = par_gather_cols(s.flags.data, s.flags.rows, b, lo, w, 4)
            _twin_import(twin, MEMBER_BLOCK_SCALARS, scalars, 0, False, 0)
            _twin_import(twin, MEMBER_BLOCK_FAMILY, s.series.rows_from(lo, w), 0, False, 0)
            _twin_import(twin, FX_BLOCK_HW_COMPS, MemberMatrix(Int(comps.unsafe_ptr()), steps3, w, MEMBER_F32), 0,
                         False, 0)
            _twin_import(twin, FX_BLOCK_HW_STATS, MemberMatrix(Int(stats.unsafe_ptr()), s.stats.rows, w, MEMBER_F32),
                         0, False, 0)
            _twin_import(twin, FX_BLOCK_HW_FLAGS, MemberMatrix(Int(flags.unsafe_ptr()), s.flags.rows, w, MEMBER_I32),
                         0, True, 0)
            _ = len(comps)  # read by the imports (they copy): alive past them
            _ = len(stats)
            _ = len(flags)
        _ = len(words)
    except error:
        par_twin_free(twin)
        raise error^
    twin.record.fitted = True
    twin.record.fitted_shape = src[].record.fitted_shape.copy()
    return twin^


def _forecast_run(entry: MemberStatePtr, handle: Int, devices: List[Int], width: Int, batch: Int, arima: Bool,
                  query: Int, var keys: List[String], var values: List[SchemaValue], steps: Int,
                  index: Int) raises -> Int:
    """THE SERIES SPLIT (bindings/parallel_forecast_native_door.mojo `_predict_arima` / `_predict_hw`; lane p1b2, was
    one call of the whole batch under the bound plan): whole series in `width` ranges (series_per_shard; 0: one per
    device), range r on device r mod D, each answered by its device's SERIES TWIN (`_series_twin`, placed once per fit
    and reused by every later call: THE TWIN CACHE, the old stored generation) with the call's keywords, the devices
    together; each range's answer placed at its series: ARIMA series x steps (rows, a view: no copy), Holt-Winters
    time-major steps x ts_num (the range's columns, the old `forecast_scatter_cols`). `index` >= 0 (Holt-Winters'
    one series): the one range [index, index + 1) on the first device, steps x 1 (the old `_shaped` gather of that
    column). Every series is its own: the one-device answer, every column. Float32, minted as the RESULT field
    "value" (ARIMA series x steps; Holt-Winters steps x ts_num, steps x 1 for one series or an index)."""
    var cols = 1 if (not arima and (index >= 0 or batch == 1)) else (steps if arima else batch)
    var rows = batch if arima else steps
    var names_out: List[String] = [String("value")]
    var dtypes_out: List[Int] = [MEMBER_F32]
    var fields = FnResult(names_out^, dtypes_out^)
    var shape = List[Int]()
    shape.append(rows)
    if cols > 1:
        shape.append(cols)
    var address = fields.alloc(0, shape)
    var n_dev = len(devices)
    var ranges = List[Int]()
    if index >= 0:
        ranges.append(index)
        ranges.append(index + 1)
    else:
        ranges = par_shards(batch, width, n_dev)
    var n_ranges = len(ranges) // 2
    var units = min(n_dev, n_ranges)
    par_twin_sweep()
    var epoch = par_epoch(entry)
    var source = _series_source(entry, arima)
    var errors = List[String](length=max(units, 1), fill=String(""))
    var errors_at = Int(errors.unsafe_ptr())
    var ranges_at = Int(ranges.unsafe_ptr())
    var devices_at = Int(devices.unsafe_ptr())
    var keys_at = Int(MutPointer(to=keys))
    var values_at = Int(MutPointer(to=values))
    var source_at = Int(MutPointer(to=source))
    var entry_at = Int(entry)
    var one = index >= 0

    def _unit(u: Int) {imm errors_at, imm ranges_at, imm devices_at, imm keys_at, imm values_at, imm source_at,
                       imm entry_at, imm handle, imm epoch, imm units, imm n_ranges, imm arima, imm query, imm steps,
                       imm batch, imm address, imm one}:
        try:
            var device = _IntP(unsafe_from_address=devices_at)[u]
            var b = _IntP(unsafe_from_address=ranges_at)
            ref k = MutPointer[List[String], MutUntrackedOrigin](unsafe_from_address=keys_at)[]
            ref v = MutPointer[List[SchemaValue], MutUntrackedOrigin](unsafe_from_address=values_at)[]
            ref s = MutPointer[_SeriesSource, MutUntrackedOrigin](unsafe_from_address=source_at)[]
            var src = MemberStatePtr(unsafe_from_address=entry_at)
            par_unit_enter(device)
            try:
                for r in range(u, n_ranges, units):  # driver-loop: over this device's series ranges
                    var lo = b[2 * r]
                    var hi = b[2 * r + 1]
                    var w = hi - lo
                    var cached = True
                    var at = par_twin_take(handle, epoch, device, PAR_TWIN_SERIES, lo, hi)
                    if at == 0:
                        at = par_twin_heap(_series_twin(src, s, lo, hi))
                        cached = par_twin_put(handle, epoch, device, PAR_TWIN_SERIES, lo, hi, at)
                    try:
                        ref twin = MutPointer[MemberNamed, MutUntrackedOrigin](unsafe_from_address=at)[]
                        var call = MemberCall(twin.plan.route, twin.state)
                        call.flags = 0
                        if query >= 0:
                            call.flags = MEMBER_FAMILY_QUERY
                            call.block = query
                        var extra = List[ResultArray]()
                        if arima:
                            # series x steps, row-major: the range's rows are a view of the answer
                            call.dst = MemberMatrix(address + lo * steps * 4, w, steps, MEMBER_F32)
                            member_host_call(twin.plan, twin.record, MEMBER_OP_PREDICT, call, k, v, MemberMatrix(),
                                             extra)
                        elif one or batch == 1:
                            call.dst = MemberMatrix(address, steps, 1, MEMBER_F32)
                            member_host_call(twin.plan, twin.record, MEMBER_OP_PREDICT, call, k, v, MemberMatrix(),
                                             extra)
                        else:
                            # time-major steps x w for the range, placed at its columns (the old scatter)
                            var part = List[Float32](length=max(steps * w, 1), fill=Float32(0.0))
                            call.dst = MemberMatrix(Int(part.unsafe_ptr()), steps, w, MEMBER_F32)
                            member_host_call(twin.plan, twin.record, MEMBER_OP_PREDICT, call, k, v, MemberMatrix(),
                                             extra)
                            par_place_cols(address, steps, batch, lo, Int(part.unsafe_ptr()), w, 4)
                            _ = len(part)
                    finally:
                        par_twin_give(at, cached)
            finally:
                par_unit_exit()
        except error:
            (ParStrP(unsafe_from_address=errors_at) + u)[] = String(error)

    par_dispatch(_unit, units)
    _ = len(ranges)
    _ = len(devices)
    _ = len(keys)
    _ = len(values)
    _ = source.arima  # read through source_at by the units: alive past the dispatch
    par_errors_raise(errors)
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
    # fast-refusals (2026-12-07): no mode refusal; each series is its own owner's, in this library's mode (was
    # par_identical_admit "parallel ARIMA requires IDENTICAL numeric mode", fast only).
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
    par_route_admit(devices, name, False)
    par_named_admit(entry, name)
    return _forecast_run(entry, q[2], devices, q[5], batch, True, query, keys^, values^, end - start, -1)


def _hw(a: _IntP, q: _IntP, forecast: Bool) raises -> Int:
    """bindings/parallel_forecast_native_door.mojo `_predict_hw` / `_forecast_hw`: the class, fitted, the process
    mode, the span (out of sample only), the series index, series_per_shard, the devices; time-major steps x ts_num
    float32 (steps x 1 for one series or an index: Python's flat `(width,)`)."""
    var refusal = String("TypeError: requires mojolearn.ExponentialSmoothing")
    var entry = par_state(q[2], refusal)
    var hw: List[String] = [String("ExponentialSmoothing")]
    par_class_admit(entry, hw, refusal)
    par_fitted_admit(entry, "ValueError: fit the model before prediction")
    # fast-refusals (2026-12-07): no mode refusal; each series is its own owner's, in this library's mode (was
    # par_identical_admit "parallel forecasting requires IDENTICAL numeric mode", fast only).
    var batch = _int_value(entry, "ts_num", 1)
    var n = _fitted_length(entry)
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
    var name = String("forecast_exponential_smoothing") if forecast else String("predict_exponential_smoothing")
    par_route_admit(devices, name, False)
    par_named_admit(entry, name)
    # an index: the one series' range alone answers (its twin holds that series: no `index` keyword)
    var index = q[11] if q[12] != 0 else -1
    return _forecast_run(entry, q[2], devices, q[5], batch, False, query, keys^, values^, end - start, index)


def _fitted_length(entry: MemberStatePtr) raises -> Int:
    """The fitted series' length, the old door's fitted `n` (bindings/parallel_forecast_native_door.mojo:662, 786):
    word 2 of the fitted SCALARS block [kind, series, observations, ...] (sequence/forecast_x_member.mojo). (lane rt3:
    was `_endog_length`, the constructor's endog `count // cols`: endog is (ts_num, n), one series per row, so that
    was the series COUNT and the out-of-sample admission compared start with ts_num.) One export, once per call."""
    var scalars = _export_named(entry, MEMBER_BLOCK_SCALARS)
    if scalars.rows * scalars.cols < 3:
        return 0
    return Int(ParF64P(unsafe_from_address=scalars.data)[2])


# ------------------------------------------------------------ cross_val_score (op 16): folds over the devices


def _cv_devices(a: _IntP, q: _IntP) raises -> List[Int]:
    """bindings/parallel_cv_native_run.mojo `cv_devices_admit` / `cv_vendor_admit`, in their words (the CV route's
    own: a CPU library is the CPU-only install's route, each index one independent unit)."""
    var count = q[3]
    var devices = List[Int](capacity=max(count, 1))
    if a[3] == 0 or count <= 0:
        raise Error("ValueError: devices must not be empty")
    var src = _F64P(unsafe_from_address=a[3])
    # (lane w507) a repeat is admitted on the thread of the verify's multi-driver check (core/device_plan.mojo THE
    # MULTI-DRIVER CHECK'S LOGICAL RANKS); one read per call
    var logical = count > 1 and device_plan_logical() > 0
    for i in range(count):  # small-loop(explicit worker indices, before any fit)
        var w = src[i]
        if w != w or w < 0.0 or w != Float64(Int(w)):
            raise Error("ValueError: devices must contain distinct nonnegative integers")
        var index = Int(w)
        for j in range(0 if logical else len(devices)):  # small-loop(earlier worker indices)
            if devices[j] == index:
                raise Error("ValueError: devices must not repeat a worker index")
        devices.append(index)
    var vendor = par_vendor_name()
    # (0,), or device 0 once per rank on the thread of the verify's multi-driver check: the one rule of the one-GPU
    # doors (parallel/parallel_plan_run.mojo plan_one_gpu_admits)
    if vendor == "metal" and not plan_one_gpu_admits(devices):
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


def _cv_scored(a: _IntP, q: _IntP, mut folds: MselSides, devices: List[Int], scores_at: Int, failed_at: Int,
               score_failed_at: Int, fold_copies: List[Int]) raises:
    """cross_val_score WITH A SCORER (lane p1b2; lane p1b refused it): every fold f on device f mod D (the old
    `msel_parallel_score` deal), one fold at a time per device, the devices together, each fold scored by
    model_selection.cross_val_score's own FOLD SCORING (lane misc-a, core/msel_cv_entry.mojo): its CARRIER
    GridSearchCV over the one candidate made by name with the estimator and the scorer (a name, several names joined
    by chr(31), or a make_scorer handle, the request's own words), that ONE fold given as its explicit folds, fitted
    through the C fit's core steps and read back (`_carrier`, `_explicit_folds`, `_carrier_fit`, `_scores`), freed.
    The carrier runs under a numeric error_score and tells a failed fit (raised around the fit's words) from a failed
    score (kept by its search), so the driver's error_score rule (the caller's fold-order loop) decides as for
    scoring=None (audit doors-meta; was doubt 4 of p1b2-RESULT.md). Writes `scores_at[f]` (float64), `failed_at[f]`
    (a failed fit's words) or `score_failed_at[f]` (a failed score's words). Once per fold: one carrier (as the old
    worker built one estimator a fold)."""
    var ca = List[Int](length=MSEL_CV_ADDRESSES, fill=0)
    var cq = List[Int](length=MSEL_CV_INTS, fill=0)
    # misc-a's request words (core/msel_cv_entry.mojo THE REQUEST): X, y, the scorer's text; n, d, y's dtype, the
    # estimator, its scorer handle and text length; groups stay out (the folds are already made from them)
    ca[0] = a[0]
    ca[1] = a[1]
    ca[3] = a[7]
    cq[0] = q[0]
    cq[1] = q[1]
    cq[3] = q[4]
    cq[5] = q[2]
    cq[7] = q[15]
    cq[8] = q[16]
    cq[23] = 1
    var r = _Request(_IntP(unsafe_from_address=Int(ca.unsafe_ptr())), _IntP(unsafe_from_address=Int(cq.unsafe_ptr())))
    var k = len(folds.test)
    var n_dev = len(devices)
    var r_at = Int(MutPointer(to=r))
    var folds_at = Int(MutPointer(to=folds))
    var devices_at = Int(devices.unsafe_ptr())
    # THE SEED OF EVERY FIT: fold f's carrier is over its own seeded copy (`fold_copies[f]`, drawn in fold order by the
    # caller), read from its own request words (empty: every fold's carrier over the estimator, one compare a fold)
    var fold_words = List[List[Int]](capacity=len(fold_copies))
    for f in range(len(fold_copies)):  # small-loop(the folds' copies: their request words, made once here)
        var words = cq.copy()
        words[5] = fold_copies[f]
        fold_words.append(words^)
    var fold_words_at = Int(fold_words.unsafe_ptr())
    var seeded_folds = len(fold_words)
    var ca_at = Int(ca.unsafe_ptr())

    def _unit(dev: Int) {imm r_at, imm folds_at, imm devices_at, imm scores_at, imm failed_at, imm score_failed_at,
                         imm k, imm n_dev, imm fold_words_at, imm seeded_folds, imm ca_at}:
        if dev >= k:
            return
        ref req = MutPointer[_Request, MutUntrackedOrigin](unsafe_from_address=r_at)[]
        ref fs = MutPointer[MselSides, MutUntrackedOrigin](unsafe_from_address=folds_at)[]
        try:
            par_unit_enter(_IntP(unsafe_from_address=devices_at)[dev])
        except error:
            for fold in range(dev, k, n_dev):  # driver-loop: over this device's folds (each fails alike)
                (ParStrP(unsafe_from_address=failed_at) + fold)[] = String(error)
            return
        for fold in range(dev, k, n_dev):  # driver-loop: over this device's folds, one after another
            var carrier = 0
            try:
                # audit doors-meta (doors-audit-ADDITIONS.md P2): the carrier runs under a numeric error_score (NaN)
                # so a failed SCORE is kept by its search (`msel_carrier_score_failed`) and told from a failed FIT,
                # which the one-unit search raises around the fit's own words (`msel_carrier_fit_words`); the
                # caller's fold rule then warns `msel_score_failed_words` and scores error_score for a failed score,
                # as scikit-learn and the deleted door (e8b04101e1^ bindings/parallel_cv_native_door.mojo:548-549)
                # did. Was: error_score 'raise' inside, every failure reported as the fit's
                if fold < seeded_folds:
                    ref words = MutPointer[List[Int], MutUntrackedOrigin](unsafe_from_address=fold_words_at)[fold]
                    var words_at = Int(words.unsafe_ptr())
                    var own = _Request(_IntP(unsafe_from_address=ca_at), _IntP(unsafe_from_address=words_at))
                    carrier = _carrier(own, SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("")),
                                       SchemaValue(SCHEMA_VALUE_FLOAT, nan_f64(), String("")), False)
                else:
                    carrier = _carrier(req, SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("")),
                                       SchemaValue(SCHEMA_VALUE_FLOAT, nan_f64(), String("")), False)
                var one = MselSides()
                one.train.append(fs.train[fold].copy())
                one.test.append(fs.test[fold].copy())
                _explicit_folds(carrier, one)
                var fitted = True
                try:
                    _carrier_fit(carrier, req, List[Float64](), 0)
                except fit_error:
                    fitted = False
                    (ParStrP(unsafe_from_address=failed_at) + fold)[] = msel_carrier_fit_words(String(fit_error))
                if fitted:
                    var lost = msel_carrier_score_failed(carrier)
                    if lost.byte_length() > 0:
                        (ParStrP(unsafe_from_address=score_failed_at) + fold)[] = lost^
                    else:
                        var s = _scores(carrier, False, False)
                        (ParF64P(unsafe_from_address=scores_at) + fold)[] = s.test_scores[0][0]
            except error:
                (ParStrP(unsafe_from_address=failed_at) + fold)[] = String(error)
            _cv_free(carrier)
        try:
            par_unit_exit()
        except:
            pass

    par_dispatch(_unit, n_dev)
    _ = r.n  # read through r_at by the units: alive past the dispatch
    _ = len(fold_words)
    _ = ca^
    _ = cq^
    _ = len(devices)


def _cross_val_score(a: _IntP, q: _IntP, f: _F64P) raises -> Int:
    """bindings/parallel_cv_native_door.mojo `msel_parallel_score`: the devices, error_score, the folds of
    cross_val_score's fold source (core/msel_fn_entry.mojo `_descriptor_folds`: cv None / int the default folds, a
    classifier's stratified; a splitter handle its split over X, y and groups), every fold a FRESH clone of the
    estimator (scikit-learn's clone) fitted on its train rows and scored on its test rows by the estimator's own score
    (scoring=None; a scorer: `_cv_scored`, misc-a's fold scoring), fold f on device f mod D, one fold per unit at a time (the old waves). A failed fit or score is
    raised (error_score='raise': the first in fold order) or scored as error_score with scikit-learn's warning; when
    every fit fails, its ValueError. The scores are float64, in fold order."""
    var devices = _cv_devices(a, q)
    var entry = par_state(q[2], "TypeError: cross_val_score: estimator is a Mojolearn estimator (a state handle of "
        + "this library), got " + String(q[2]))
    par_named_admit(entry, "parallel cross_val_score")
    var scored = q[15] != 0 or q[16] > 0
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
    # THE SEED OF EVERY FIT (core/seed_fit_words.mojo THE RULE): an estimator given a RandomStream fits each fold with
    # seeds of its own, drawn here in fold order before any device unit starts: one copy per fold
    # (core/member_state_ops.mojo `member_seed_fold_copies`; empty for every other estimator: one compare)
    var fold_copies = member_seed_fold_copies(q[2], k)
    var fold_entries = List[Int](capacity=len(fold_copies))
    try:
        for fold in range(len(fold_copies)):  # small-loop(the folds' copies: their entries, read once here)
            fold_entries.append(Int(member_state_find(fold_copies[fold])))
    except error:
        member_seed_copies_free(fold_copies)
        raise error^
    var fold_entries_at = Int(fold_entries.unsafe_ptr())
    var seeded_folds = len(fold_entries)

    def _unit(dev: Int) {imm scores_at, imm fit_at, imm score_at, imm folds_at, imm devices_at, imm entry_at,
                         imm n_dev, imm k, imm x, imm y, imm d, imm y_dtype, imm y_item, imm fold_entries_at,
                         imm seeded_folds}:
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
                # the fold's own copy when its seeds were drawn (one compare otherwise)
                var one = src
                if fold < seeded_folds:
                    var at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=fold_entries_at)[fold]
                    one = MemberStatePtr(unsafe_from_address=at)
                var twin = par_twin_unfitted(one)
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

    try:
        if scored:
            # a scorer (lane p1b2; was refused): model_selection.cross_val_score's FOLD SCORING (lane misc-a,
            # core/msel_cv_entry.mojo), one fold at a time on its device (`_cv_scored`), each fold's carrier over its
            # own seeded copy when there are copies
            _cv_scored(a, q, folds, devices, Int(scores.unsafe_ptr()), Int(fit_failed.unsafe_ptr()),
                       Int(score_failed.unsafe_ptr()), fold_copies)
        else:
            par_dispatch(_unit, n_dev)
    except error:
        member_seed_copies_free(fold_copies)
        raise error^
    member_seed_copies_free(fold_copies)  # (after every unit returned: the units read them)
    _ = len(fold_entries)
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
        # scikit-learn's FitFailedWarning: its own category 8 (core/member_notice_text.mojo
        # MEMBER_NOTICE_CATEGORY_FIT_FAILED; lane deleted-api-audit: it was 2, RuntimeWarning, its base class)
        fields.notice(8, msel_some_fits_failed_words(k, failed, String(error_score)))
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
