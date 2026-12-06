# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPython boundary for the RandomForest estimators (`ensemble/`).

Kept in its OWN extension for the same reason `_mojolearn_trees` is: an
independently changing binding stops being a merge point, and the ensemble
lane changes independently of the extratrees lane. Arrays cross as borrowed
host-buffer addresses; training device buffers and contexts live for one call.
No input pointer is retained. The default fit moves the native tree list into
an export handle; Python allocates Arrays, exports their bytes and releases
the handle in finally. Retained List-returning entries are diagnostics.

THE MODEL CROSSES AS FLAT ARRAYS, exactly the `_mojolearn_trees` protocol
(deviation 146's layout argument): per-node `colid` / `quesval` /
`left_child_id`, the flat `vector_leaf`, and a `tree_offsets` prefix so tree
`t` is the node range `[offsets[t], offsets[t+1])`. The predict bindings
rebuild `RandomForestMetaData` from those arrays and call the IMPLEMENTED
`RandomForest.predict` / `predict_proba` (`randomforest.cuh:382-436`), not a
reimplementation at this boundary. `instance_count` and `best_metric_val`
are not carried: the traversal reads neither.

WHY THIS BINDS `ensemble/` AND NOT `extratrees/impl/randomforest`: the
extratrees surface refuses `bootstrap=True` by name because ITS copy of the
row sampler has no caller; `ensemble/` is the dedicated cuML RandomForest
implementation and its `fit_forest` IS `RandomForest::fit` (`randomforest.cuh:286-370`)
with the with-replacement `RowSampler` wired. This extension is that
sampler's first Python caller.
"""

from core.experiment_guards_trees import TREES_GUARDS_OK
from bindings.device_plan_binding_pack import device_plan_log_binding, device_plan_native_api_v1_binding
from core.hostptr import list_f32
from ensemble.ada_rounds import AdaState
from xtrees.dart_device import DART_SESSIONS
from ensemble.nan_refusal import RF_NONFINITE_REFUSAL

from std.os import abort
from ensemble.device_finite import FOREST_DEVICE_FINITE
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
# THE DEVICE-WORK LOCK (audit-device-lock; core/device_work_lock.mojo): door-level, inside every GIL release here
from bindings.py_device_work_released import DeviceWorkReleased
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_numeric_mode, entry_vendor

from forest_inference_binding_door import (
    forest_prepare_gpu_binding, forest_release_gpu_binding,
    forest_predict_resident_into_gpu_binding,
    forest_predict_resident_labels_gpu_binding,
    forest_stage_input_gpu_binding,
    forest_unstage_input_gpu_binding,
    forest_ordered_resident_binding,
)
from ensemble.forest_inference_run import (
    forest_prepare_gpu_native, forest_predict_resident_into_gpu_native,
    forest_predict_resident_labels_gpu_native, forest_gpu_resident_caps,
    forest_resident_rows_native,
)
from bindings.forest_fit_boundary_unpack import forest_fit_args_py
from core.forest_fit_request import (
    ForestFitArgs,
    fit_loop_put,
    XF_CAP_DEVICE_SCAN,
    XF_CAP_DART,
    XF_CAP_SESSION,
    XF_CAP_ADA,
    XF_CAP_DEV_ROWS,
)
from core.forest_store_transport import (
    forest_store_publish, forest_store_words, forest_store_admit,
)
from ensemble.mojolearn_rf_run import RF_STORE, rf_store_ctx
from core.gbdt_entry_table import gbdt_vendor_word
from x_prep.transport_abi import XP_DEV_PUT, XP_DEV_FREE, XP_DEV_TAKE_ROWS, XP_DEV_LIVE
from xtrees.tree_member import tree_member_publish_image, tree_member_unkeyed_address
from ensemble.forest_member import forest_member_publish_image
from ensemble.forest_entry import (
    ForestImage, forest_entry_dispatch, forest_entry_publish, forest_session_entry_releases, forest_gpu_entry_releases,
)
# the image's bodies, Python-free (lane CAPI-DEVICES: the C library's GPU column runs them too)
from ensemble.mojolearn_rf_gpu_run import (
    RfGpuForest, _rf_fit_native, _rf_regressor_fit_dart, rf_gpu_store_transport_v1,
)
from core.entry_table import ENTRY_OP_GIL_FREE
from core.native_descriptor_call import native_descriptor_report
from core.forest_entry_table import FOREST_TABLE_RF
from core.native_descriptor_abi import NativeDescriptorError
from ensemble.forest_inference_model import (
    resident_prepare,
    resident_release,
    resident_stage_input,
    resident_unstage_input,
)
from checks.vendor import COMPILED_VENDOR
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST


from ensemble.instruments import StageTimes
from ensemble.decisiontree.decisiontree import (
    ENTROPY,
    GAMMA,
    GINI,
    INVERSE_GAUSSIAN,
    MSE,
    POISSON,
    TreeMetaDataNode,
)
from ensemble.randomforest import (
    RandomForest,
    RandomForestMetaData,
    ForestPrep,
    fit_forest,
)
from ensemble.mojolearn_rf_run import (
    DT,
    CLT,
    RLT,
    N_RF_FIT_PARAMS,
    _f32_ptr,
    _i32_ptr,
    _cls_criteria,
    _reg_criteria,
    _check_criterion,
    _rf_params_len_ok,
    _rf_min_weight_fraction,
    _rf_fold_min_weight_count,
    _rf_params_from,
    RFExportTrees,
    RF_EXPORTS,
    _retain_rf_handle,
    _rf_export_into_native,
    _rf_export_verify_native,
    RfDataSession,
    rf_session_keep,
    rf_session_lease,
    rf_session_set_ada,
    rf_session_rows,
    _session_shape_check,
    _rf_session_restore_prep,
    _u64_ptr,
    _f64_ptr,
    _ada_state_of,
    _rf_predict_native,
    _rf_weighted_session_fit,
    _rf_ada_classifier_round,
    _rf_classifier_fit_forest,
    _rf_regressor_fit_forest,
    _rf_keep_forest,
    _rf_dart_member_forest,
    _rf_session_rows_forest,
    _rf_data_session_stage,
    _rf_ada_open_stage,
    _rf_ada_regressor_round,
    _rf_data_session_close,
)


def _forest_out_trees(trees: List[TreeMetaDataNode[DT]], notices: Int) raises -> PythonObject:
    """Retained same-fit diagnostic; RF label dtype does not affect tree storage.
    `notices` is the fit's notice mask (`ensemble/rf_notices.mojo`), the
    third metadata word."""
    var offsets = List[Int64]()
    var colid = List[Int64]()
    var quesval = List[Float64]()
    var left_child = List[Int64]()
    var leaves = List[Float64]()
    var num_outputs = 1
    if len(trees) > 0:
        num_outputs = Int(trees[0].num_outputs)
    rf_flatten_trees(trees, offsets, colid, quesval, left_child, leaves)
    var meta = Python.list()
    meta.append(PythonObject(len(trees)))
    meta.append(PythonObject(num_outputs))
    meta.append(PythonObject(notices))
    var out = Python.list()
    out.append(forest_export_py_list_i64(offsets))
    out.append(forest_export_py_list_i64(colid))
    out.append(forest_export_py_list_f64(quesval))
    out.append(forest_export_py_list_i64(left_child))
    out.append(forest_export_py_list_f64(leaves))
    out.append(meta)
    return out


# DEVIATION 2482: both RF label types own the same typed tree list. Moving it
# into the export registry retains existing native storage without flattening.
from forest_export_binding_unpack import (forest_export_py_list_f64, forest_export_py_list_i64,)
from forest_export_binding_pack import (forest_export_descriptor_py,)
from ensemble.mojolearn_rf_impl import rf_flatten_trees


def rf_forest_export_binding(handle: PythonObject, offsets: PythonObject,
    columns: PythonObject, thresholds: PythonObject, left: PythonObject,
    leaves: PythonObject, counts: PythonObject) raises -> PythonObject:
    if len(counts) != 3:
        raise Error("forest_export requires trees, nodes, outputs capacities")
    var dst: List[Int] = [Int(py=offsets), Int(py=columns), Int(py=thresholds), Int(py=left), Int(py=leaves)]
    _rf_export_into_native(Int(py=handle), dst, Int(py=counts[0]), Int(py=counts[1]), Int(py=counts[2]))
    return PythonObject(None)


def rf_forest_export_legacy_binding(handle: PythonObject) raises -> PythonObject:
    return _kept_forest_out(Int(py=handle))


def rf_forest_export_release_binding(handle: PythonObject) raises -> PythonObject:
    RF_EXPORTS.get_or_create_ptr()[].release(Int(py=handle))
    return PythonObject(None)


# MOVED (lane CAPI-DEVICES, 2026-12-06): the image's native bodies (`_rf_classifier_fit`, `_rf_regressor_fit`,
# `_rf_fit_native`, the data session, DART, AdaBoost and rows fits), `RfGpuForest` and the store transport live in
# ensemble/mojolearn_rf_gpu_run.mojo, Python-free, so the C library's GPU column runs the same forest entry. They run
# bare; this binding releases the GIL around them (`_rf_fit_py`, `rf_regressor_fit_dart_binding`,
# `rf_gpu_forest_entry_v1`).


def _kept_forest_out(handle: Int) raises -> PythonObject:
    # The kept fit's diagnostic lists. A helper of its own so the Dict
    # lookup (DictKeyError) and the list build (Error) both raise Error to
    # the caller's try/finally, which cannot mix the two error types.
    var registry = RF_EXPORTS.get_or_create_ptr()
    # THE LOCK (ensemble/forest_export_run.mojo): the entry is taken out, read with
    # no lock held and put back on every path.
    var entry = registry[].take(handle)
    var out = PythonObject(None)
    var failed = False
    var words = String("")
    try:
        out = _forest_out_trees(entry.model, Int(entry.meta[2]))
    except problem:
        failed = True
        words = String(problem)
    registry[].put_back(handle, entry^)
    if failed:
        raise Error(words)
    return out


def _rf_handle_py(handle: Int, export: Bool) raises -> PythonObject:
    """PACK of a kept fit for the Python entries: the export descriptor
    (`*_export`), or the diagnostic lists of the kept fit, released (the
    plain entries; the same lists `_forest_out` built from the forest)."""
    var registry = RF_EXPORTS.get_or_create_ptr()
    if export:
        try:
            return forest_export_descriptor_py(registry[], handle)
        except error:
            registry[].release(handle)
            raise error^
    var out = PythonObject(None)
    try:
        out = _kept_forest_out(handle)
    finally:
        registry[].release(handle)
    return out


def _rf_fit_py[CLASSIFIER: Bool, ROWMAJOR: Bool](
    x_addr: PythonObject, y_addr: PythonObject, params: PythonObject, criterion: PythonObject,
    export: Bool, weights: Int = 0, tree_start: Int = 0, oob: Int = 0, score: Int = 0, importance: Int = 0,
    weight_max: Float64 = 0,
) raises -> PythonObject:
    """The Python fit entries: UNPACK (`forest_fit_args_py`), the native
    fit, PACK (`_rf_handle_py`)."""
    var args = forest_fit_args_py(x_addr, y_addr, params, criterion)
    args.weights = weights
    args.tree_start = tree_start
    args.oob = oob
    args.score = score
    args.importance = importance
    args.weight_max = weight_max
    # the native fit runs bare (ensemble/mojolearn_rf_gpu_run.mojo): the GIL is released around it here, where the
    # fit body released it before (lane CAPI-DEVICES)
    var handle = 0
    with DeviceWorkReleased():
        handle = _rf_fit_native[CLASSIFIER, ROWMAJOR](args)
    return _rf_handle_py(handle, export)


def rf_classifier_fit_binding[EXPORT: Bool = False](
    x_addr: PythonObject, y_addr: PythonObject,
    params: PythonObject, criterion: PythonObject,
) raises -> PythonObject:
    return _rf_fit_py[True, False](x_addr, y_addr, params, criterion, EXPORT)


def rf_classifier_fit_weighted_binding[EXPORT: Bool = False](
    x_addr: PythonObject, y_addr: PythonObject,
    params: PythonObject, criterion: PythonObject, weights_addr: PythonObject,
) raises -> PythonObject:
    var address = Int(py=weights_addr)
    if address == 0:
        raise Error("weighted RF requires a nonzero Float32 weight pointer")
    return _rf_fit_py[True, False](x_addr, y_addr, params, criterion, EXPORT, weights=address)


def rf_regressor_fit_binding[EXPORT: Bool = False](
    x_addr: PythonObject, y_addr: PythonObject,
    params: PythonObject, criterion: PythonObject,
) raises -> PythonObject:
    return _rf_fit_py[False, False](x_addr, y_addr, params, criterion, EXPORT)


def rf_regressor_fit_weighted_binding[EXPORT: Bool = False](
    x_addr: PythonObject, y_addr: PythonObject,
    params: PythonObject, criterion: PythonObject, weights_addr: PythonObject,
    weight_max: PythonObject,
) raises -> PythonObject:
    """`rf_regressor_fit` with Float32 row weights (scikit-learn's
    `sample_weight`; sk-edges). `weight_max` is the largest weight (the
    caller's native max reduction), which sizes the label_sum plane."""
    var address = Int(py=weights_addr)
    if address == 0:
        raise Error("weighted RF requires a nonzero Float32 weight pointer")
    return _rf_fit_py[False, False](x_addr, y_addr, params, criterion, EXPORT, weights=address,
                                    weight_max=Float64(py=weight_max))


# TOMBSTONE: rf_data_session_open / rf_data_session_close / rf_regressor_fit_session_rows_export / rf_classifier_fit_weighted_session_export / rf_ada_open / rf_classifier_fit_ada_round_export / rf_regressor_fit_ada_round_export (the Python entries of the data session and the AdaBoost rounds: superseded by the forest entry's typed XF_SESSION_OPEN / XF_SESSION_CLOSE / XF_FIT_SESSION / XF_ADA_OPEN / XF_FIT_ADA_ROUND, no caller left) deleted 2026-11-21 by lane dw-trees-boost; code recoverable at cc2c81eb61.
# Restore: git apply experiments/removed/dead_entries_rf_session_ada_calls.patch
# `_rf_session_open_native` moved to ensemble/mojolearn_rf_gpu_run.mojo (lane CAPI-DEVICES).


# TOMBSTONE: the legacy-arm rf fits, rf_regressor_fit_session_export, the forest comparison arms and probes, rf_*_gpu_parallel, rf_fused_bootstrap_gather (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_trees.patch


def rf_regressor_fit_dart_binding(
    dart_handle: PythonObject, cls: PythonObject, rows_addr: PythonObject,
    cols_addr: PythonObject, params: PythonObject, criterion: PythonObject,
) raises -> PythonObject:
    """`rf_regressor_fit_dart_export` (UNPACK of `_rf_regressor_fit_dart`,
    the forest entry's XF_FIT_DART)."""
    var args = forest_fit_args_py(rows_addr, cols_addr, params, criterion)
    args.session = Int(py=dart_handle)
    args.cls = Int(py=cls)
    # the body runs bare (ensemble/mojolearn_rf_gpu_run.mojo): the GIL is released around it here (lane CAPI-DEVICES)
    var handle = 0
    with DeviceWorkReleased():
        handle = _rf_regressor_fit_dart(args)
    return _rf_handle_py(handle, True)


def _rf_predict_py(offsets_addr: PythonObject, colid_addr: PythonObject, quesval_addr: PythonObject,
                   left_child_addr: PythonObject, leaves_addr: PythonObject, x_addr: PythonObject,
                   out_addr: PythonObject, params: PythonObject, regression: Bool) raises -> PythonObject:
    """`rf_predict_proba` / `rf_predict_reg` (UNPACK of `_rf_predict_native`):
    `params` is `[n_rows, n_cols, n_trees, num_outputs]`."""
    if len(params) != 4:
        if regression:
            raise Error("rf_predict_reg: params must hold [n_rows, n_cols, n_trees, 1], got " + String(len(params)))
        raise Error("rf_predict_proba: params must hold [n_rows, n_cols, n_trees, num_outputs], got "
                    + String(len(params)))
    var model: List[Int] = [Int(py=offsets_addr), Int(py=colid_addr), Int(py=quesval_addr),
                            Int(py=left_child_addr), Int(py=leaves_addr)]
    return PythonObject(_rf_predict_native(model, Int(py=x_addr), Int(py=out_addr), Int(py=params[0]),
                                           Int(py=params[1]), Int(py=params[2]), Int(py=params[3]), regression))


def rf_predict_proba_binding(
    offsets_addr: PythonObject, colid_addr: PythonObject, quesval_addr: PythonObject,
    left_child_addr: PythonObject, leaves_addr: PythonObject, x_addr: PythonObject,
    out_addr: PythonObject, params: PythonObject,
) raises -> PythonObject:
    return _rf_predict_py(offsets_addr, colid_addr, quesval_addr, left_child_addr, leaves_addr, x_addr,
                          out_addr, params, False)


def rf_predict_reg_binding(
    offsets_addr: PythonObject, colid_addr: PythonObject, quesval_addr: PythonObject,
    left_child_addr: PythonObject, leaves_addr: PythonObject, x_addr: PythonObject,
    out_addr: PythonObject, params: PythonObject,
) raises -> PythonObject:
    return _rf_predict_py(offsets_addr, colid_addr, quesval_addr, left_child_addr, leaves_addr, x_addr,
                          out_addr, params, True)


def rf_device_finite_scan_binding() raises -> PythonObject:
    """1 when this build's RF fits refuse a non-finite X cell through a
    device scan (FOREST_DEVICE_FINITE, FAST on Apple), so the Python fit
    skips its host scan of the same cells; 0 otherwise."""
    return PythonObject(1 if FOREST_DEVICE_FINITE else 0)


def rf_tree_member_unkeyed_binding() raises -> PythonObject:
    """0 on a build whose vendor word keys the member table; on a build with no vendor word the address of this
    image's image-lifetime Tree member entry (xtrees/tree_member.mojo `TreeMemberUnkeyed`), which the bridge reads
    ONCE at import into `rf_tree_member_unkeyed_key` (wave 6 lane L3e: DecisionTree's get_depth / get_n_leaves on
    such a build)."""
    return PythonObject(tree_member_unkeyed_address(COMPILED_VENDOR))


def rf_classifier_fit_shard_binding(x_addr: PythonObject, y_addr: PythonObject,
    params: PythonObject, criterion: PythonObject, tree_start: PythonObject,
    weights_addr: PythonObject) raises -> PythonObject:
    return _rf_fit_py[True, False](x_addr, y_addr, params, criterion, False, weights=Int(py=weights_addr),
                                   tree_start=Int(py=tree_start))


def rf_regressor_fit_shard_binding(x_addr: PythonObject, y_addr: PythonObject,
    params: PythonObject, criterion: PythonObject, tree_start: PythonObject) raises -> PythonObject:
    return _rf_fit_py[False, False](x_addr, y_addr, params, criterion, False, tree_start=Int(py=tree_start))


def rf_gpu_forest_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """This image's published forest entry (core/forest_entry_table.mojo).

    THE DATA SESSIONS RUN WITHOUT THE GIL (lane mf-ada2, 2026-11-23): a
    door's data session operation (`forest_session_entry_releases`) runs
    with the GIL released around the whole dispatch and the GIL-free bit set,
    so its upload, fits and launches run bare; a typed RUN that holds no GIL
    sends the bit and runs the same dispatch with no release. The session
    registry has its own lock word (core/mojolearn_rf_run.mojo).

    ONE BODY, TWO ENTRIES (lane CAPI-DEVICES, 2026-12-06; the host image's
    pattern): the bodies (`RfGpuForest`, ensemble/mojolearn_rf_gpu_run.mojo)
    never touch the GIL, and the C library calls them through
    `rf_gpu_forest_entry_native` with no Python. This entry releases around
    exactly the operations whose body released before, the fits (XF_FIT,
    XF_FIT_DART, XF_FIT_ROWS) and the data sessions
    (ensemble/forest_entry.mojo `forest_gpu_entry_releases`); every other
    operation, the predicts included (the door decides their GIL), dispatches
    with the GIL held, as before."""
    if not forest_gpu_entry_releases(operation):
        return forest_entry_dispatch[RfGpuForest](operation, aa, na, pp, np, ff, nf, result, context, sink)
    var status = 1
    try:
        with DeviceWorkReleased():
            status = forest_entry_dispatch[RfGpuForest](
                operation + ENTRY_OP_GIL_FREE, aa, na, pp, np, ff, nf, result, context, sink
            )
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
    return status


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_rf.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_rf() -> PythonObject:
    comptime assert TREES_GUARDS_OK, "invalid integrated experiment configuration (trees guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_rf")
        # The native forest entry (core/forest_entry_table.mojo) under this image's key.
        forest_entry_publish["MojolearnForestEntryOwnerRfGpuV1"](FOREST_TABLE_RF, COMPILED_VENDOR, rf_gpu_forest_entry_v1)
        # Its device store's transport entry (XF_CAP_DEV_ROWS; lane vdf-scope-trees).
        var store_vendor = gbdt_vendor_word(COMPILED_VENDOR)
        if store_vendor >= 0:
            forest_store_publish(FOREST_TABLE_RF, Int(GLOBAL_NUMERIC_MODE), store_vendor,
                                 Int(RF_STORE.get_or_create_ptr()), rf_gpu_store_transport_v1)
        # The families' member entries (core/member_abi.mojo) over this forest entry.
        tree_member_publish_image(COMPILED_VENDOR)
        forest_member_publish_image(COMPILED_VENDOR)
        m.def_function[entry_vendor]("rf_vendor")
        m.def_function[device_plan_native_api_v1_binding]("device_plan_native_api_v1")
        m.def_function[device_plan_log_binding]("device_plan_log")
        m.def_function[entry_numeric_mode]("rf_numeric_mode")
        m.def_function[rf_device_finite_scan_binding]("rf_device_finite_scan")
        m.def_function[rf_tree_member_unkeyed_binding]("rf_tree_member_unkeyed")
        # TOMBSTONE: the legacy-arm rf fits, rf_regressor_fit_session_export, the forest comparison arms and probes, rf_*_gpu_parallel, rf_fused_bootstrap_gather (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
        # TOMBSTONE: the legacy-arm rf fits, rf_regressor_fit_session_export, the forest comparison arms and probes, rf_*_gpu_parallel, rf_fused_bootstrap_gather (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
        m.def_function[rf_classifier_fit_binding[True]]("rf_classifier_fit_export")
        # TOMBSTONE: the legacy-arm rf fits, rf_regressor_fit_session_export, the forest comparison arms and probes, rf_*_gpu_parallel, rf_fused_bootstrap_gather (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
        # TOMBSTONE: TREES_LEGACY_PYTHON_ENTRIES (DELETED: no caller; the door fits through the forest entry table) deleted 2026-11-12 by round2-fixes-2; code recoverable at 8c8e62f56b.
        # Restore: git apply experiments/removed/TREES_LEGACY_PYTHON_ENTRIES.patch
        m.def_function[rf_classifier_fit_weighted_binding[False]]("rf_classifier_fit_weighted")
        m.def_function[rf_classifier_fit_weighted_binding[True]]("rf_classifier_fit_weighted_export")
        # TOMBSTONE: the legacy-arm rf fits, rf_regressor_fit_session_export, the forest comparison arms and probes, rf_*_gpu_parallel, rf_fused_bootstrap_gather (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
        m.def_function[rf_regressor_fit_binding[True]]("rf_regressor_fit_export")
        # TOMBSTONE: the legacy-arm rf fits, rf_regressor_fit_session_export, the forest comparison arms and probes, rf_*_gpu_parallel, rf_fused_bootstrap_gather (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
        m.def_function[rf_regressor_fit_weighted_binding[True]]("rf_regressor_fit_weighted_export")
        # TOMBSTONE: the legacy-arm rf fits, rf_regressor_fit_session_export, the forest comparison arms and probes, rf_*_gpu_parallel, rf_fused_bootstrap_gather (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
        m.def_function[rf_predict_proba_binding]("rf_predict_proba")
        m.def_function[rf_predict_reg_binding]("rf_predict_reg")
        # TOMBSTONE: the legacy-arm rf fits, rf_regressor_fit_session_export, the forest comparison arms and probes, rf_*_gpu_parallel, rf_fused_bootstrap_gather (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
        m.def_function[forest_ordered_resident_binding]("forest_ordered_resident")
        # TOMBSTONE: the legacy-arm rf fits, rf_regressor_fit_session_export, the forest comparison arms and probes, rf_*_gpu_parallel, rf_fused_bootstrap_gather (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
        m.def_function[rf_forest_export_binding]("forest_export")
        m.def_function[rf_forest_export_legacy_binding]("forest_export_legacy")
        m.def_function[rf_forest_export_release_binding]("forest_export_release")
        # every snapshot prepared here runs on the registry's process context and
        # borrows its one I/O workspace (ensemble/forest_inference_model.mojo,
        # FOREST_PER_MODEL_IO; gap-fails2 2026-10-02)
        m.def_function[forest_prepare_gpu_binding[True]]("forest_prepare_gpu")
        # TOMBSTONE: the legacy-arm rf fits, rf_regressor_fit_session_export, the forest comparison arms and probes, rf_*_gpu_parallel, rf_fused_bootstrap_gather (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
        m.def_function[forest_release_gpu_binding[True]]("forest_release_gpu")
        # TOMBSTONE: the legacy-arm rf fits, rf_regressor_fit_session_export, the forest comparison arms and probes, rf_*_gpu_parallel, rf_fused_bootstrap_gather (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
        m.def_function[forest_predict_resident_into_gpu_binding[True, True]]("forest_predict_resident_reuse_gpu")
        m.def_function[forest_predict_resident_labels_gpu_binding[True]]("forest_predict_resident_labels_gpu")
        m.def_function[forest_stage_input_gpu_binding[True]]("forest_stage_input_gpu")
        m.def_function[forest_unstage_input_gpu_binding[True]]("forest_unstage_input_gpu")
        # TOMBSTONE: the legacy-arm rf fits, rf_regressor_fit_session_export, the forest comparison arms and probes, rf_*_gpu_parallel, rf_fused_bootstrap_gather (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
        m.def_function[rf_classifier_fit_shard_binding]("rf_classifier_fit_shard")
        return m.finalize()
    except e:
        abort(String("failed to initialize _mojolearn_rf: ") + String(e))
        return PythonObject(None)
