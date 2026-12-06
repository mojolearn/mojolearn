# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPython boundary for the ExtraTrees estimators (`extratrees/`).

Kept in its OWN extension for the same reason `_mojolearn_estimators` and
`_mojolearn_gbdt` are: an independently changing binding stops being a merge
point, and the extratrees lane changes independently of both. Arrays cross as
borrowed host-buffer addresses. Training contexts live for one call; no input
pointer is retained. The default fit returns an owned native export handle and
counts. Python allocates the five model Arrays, exports their bytes and releases
the handle in a finally block. The model then lives in those Python-owned Arrays.

THE MODEL LAYOUT REMAINS FLAT ARRAYS: per-node `colid` / `quesval` /
`left_child_id`, the flat
`vector_leaf`, and a `tree_offsets` prefix so tree `t` is the node range
`[offsets[t], offsets[t+1])`. `et_predict` rebuilds the forest from those
arrays and calls the IMPLEMENTED `forest_vote_host` -- the traversal is
`decisiontree.cuh:394-413` through `flatnode.mojo`, not a reimplementation at
this boundary. `instance_count` and `best_metric_val` are not carried: the
traversal never reads either (`flatnode.mojo` says so of `best_metric_val`
explicitly), and a field the boundary carries but nothing reads is the
present-but-dead state rule 3 forbids.

DEVIATION 2482: caller-buffer export is the default after all-tier same-fit
array/archive gates and a large-data export-only A/B on Metal. Retained List
entrypoints are comparison arms; they do not run on the default fit path.
"""

from core.experiment_guards_trees import TREES_GUARDS_OK
from bindings.device_plan_binding_pack import device_plan_log_binding, device_plan_native_api_v1_binding
from std.os import abort
from ensemble.device_finite import FOREST_DEVICE_FINITE
from ensemble.instruments import StageTimes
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
from core.forest_fit_request import ForestFitArgs, XF_CAP_DEVICE_SCAN, XF_CAP_DEV_ROWS, XF_CAP_ET_CODES, forest_export_verify_lists, fit_loop_put
from core.forest_store_transport import forest_store_publish, forest_store_words, forest_store_admit
from core.gbdt_entry_table import gbdt_vendor_word
from core.native_descriptor_call import native_descriptor_report
from x_prep.transport_abi import XP_DEV_PUT, XP_DEV_FREE, XP_DEV_TAKE_ROWS, XP_DEV_LIVE
from extratrees.extra_trees_member import extra_trees_member_publish_image
from ensemble.forest_entry import ForestImage, forest_entry_dispatch, forest_entry_publish, forest_gpu_entry_releases
# the image's bodies, Python-free (lane fam2-c: the C library's GPU column runs them too)
from extratrees.mojolearn_et_gpu_run import EtGpuForest, _et_fit_native, et_gpu_store_transport_v1
from core.entry_table import ENTRY_OP_GIL_FREE
from core.forest_entry_table import FOREST_TABLE_ET
from core.native_descriptor_abi import NativeDescriptorError
from checks.vendor import COMPILED_VENDOR
from checks.numerics import GLOBAL_NUMERIC_MODE
from extratrees.impl.decisiontree.batched_levelalgo.kernels.builder_kernels_impl import shared_class_counts_mask
from extratrees.estimator import FitResult
from ensemble.forest_inference_model import resident_release, resident_stage_input, resident_unstage_input


# DEVIATION 2482: fit/export ownership is separate from inference residency.
from forest_export_binding_unpack import (forest_export_py_list_f64, forest_export_py_list_i64,)
from forest_export_binding_pack import (forest_export_descriptor_py,)
from xtrees.mojolearn_trees_host_impl import et_forest_lists
# THE IMAGE'S KEPT FITS (lane w6-FW-TB, 2026-12-04): the export registry ET_EXPORTS (same SharedSlot name, so
# the same one process value) and its native writers and readers moved unchanged to the Python-free RUN module;
# this root keeps the publication and the Python entries' UNPACK / PACK.
from extratrees.mojolearn_trees_run import (
    _et_classifier_fit_run,
    _et_regressor_fit_run,
    ET_STORE,
    ET_EXPORTS,
    et_store_ctx,
    et_predict_native,
    et_retain_handle,
    et_export_into_native,
    et_export_verify_native,
)


# TOMBSTONE: the legacy-arm et fits, et_predict_gpu_parallel, trees_shap_pair_count, the forest comparison arms and probes (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_trees.patch


def et_forest_export_binding(handle: PythonObject, offsets: PythonObject,
    columns: PythonObject, thresholds: PythonObject, left: PythonObject,
    leaves: PythonObject, counts: PythonObject) raises -> PythonObject:
    if len(counts) != 3:
        raise Error("forest_export requires trees, nodes, outputs capacities")
    var dst: List[Int] = [Int(py=offsets), Int(py=columns), Int(py=thresholds), Int(py=left), Int(py=leaves)]
    et_export_into_native(Int(py=handle), dst, Int(py=counts[0]), Int(py=counts[1]), Int(py=counts[2]))
    return PythonObject(None)


def et_forest_export_legacy_binding(handle: PythonObject) raises -> PythonObject:
    return _kept_forest_out(Int(py=handle))


def et_forest_export_release_binding(handle: PythonObject) raises -> PythonObject:
    ET_EXPORTS.get_or_create_ptr()[].release(Int(py=handle))
    return PythonObject(None)


def _forest_out(result: FitResult) raises -> PythonObject:
    """The fitted forest as `[offsets, colid, quesval, left_child, leaves,
    meta]`, all Python lists.

    `meta` is `[n_trees, num_outputs, depth_cap_bound, resolved_max_depth,
    max_features_count, n_sampled_rows]` -- the last four are what
    `FitResult`/`FitPlan` exist to report rather than hide (`n_sampled_rows`
    is the bootstrap sample size the fit used, 0 without bootstrap;
    DEVIATION 460)."""
    var offsets = List[Int64]()
    var colid = List[Int64]()
    var quesval = List[Float64]()
    var left_child = List[Int64]()
    var leaves = List[Float64]()
    et_forest_lists(result, offsets, colid, quesval, left_child, leaves)
    var meta = Python.list()
    meta.append(PythonObject(Int(result.forest.n_trees)))
    meta.append(PythonObject(Int(result.forest.num_outputs)))
    meta.append(PythonObject(1 if result.depth_cap_bound else 0))
    meta.append(PythonObject(Int(result.plan.params.max_depth)))
    meta.append(PythonObject(result.plan.max_features_count))
    meta.append(PythonObject(Int(result.plan.n_sampled_rows)))
    var out = Python.list()
    out.append(forest_export_py_list_i64(offsets))
    out.append(forest_export_py_list_i64(colid))
    out.append(forest_export_py_list_f64(quesval))
    out.append(forest_export_py_list_i64(left_child))
    out.append(forest_export_py_list_f64(leaves))
    out.append(meta)
    return out


# MOVED (lane fam2-c, 2026-12-06): the image's native bodies (`_et_classifier_fit`, `_et_regressor_fit`,
# `_et_fit_native`), `EtGpuForest` and the store transport (`_et_store_op`, `et_gpu_store_transport_v1`) live in
# extratrees/mojolearn_et_gpu_run.mojo, Python-free, so the C library's GPU column runs the same forest entry (the
# RandomForest image's move, lane CAPI-DEVICES). They run bare; this binding releases the GIL around them
# (`_et_fit_py`, `et_gpu_forest_entry_v1`).


# TOMBSTONE: the legacy-arm et fits, et_predict_gpu_parallel, trees_shap_pair_count, the forest comparison arms and probes (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_trees.patch


def trees_stage_copy_policy_binding() raises -> PythonObject:
    # TOMBSTONE: MOJOLEARN_ET_SCALAR_STAGE_COMPARE (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-01-base; code recoverable at 337c096a5b.
    # Restore: git apply experiments/removed/MOJOLEARN_ET_SCALAR_STAGE_COMPARE.patch
    return PythonObject("vector_bytes")


def trees_device_finite_scan_binding() raises -> PythonObject:
    """1 when this build's ExtraTrees fits refuse a non-finite X cell through
    a device scan in `upload_dataset` (FOREST_DEVICE_FINITE, FAST on Apple),
    so the Python fit skips its host scan of the same cells; 0 otherwise."""
    return PythonObject(1 if FOREST_DEVICE_FINITE else 0)


def trees_shared_counts_mask_binding() raises -> PythonObject:
    """Compiled score policy: bits0..3 correspond to widths4/8/16/32."""
    return PythonObject(shared_class_counts_mask())


def _kept_forest_out(handle: Int) raises -> PythonObject:
    # The kept fit's diagnostic lists. A helper of its own so the Dict
    # lookup (DictKeyError) and the list build (Error) both raise Error to
    # the caller's try/finally, which cannot mix the two error types.
    var registry = ET_EXPORTS.get_or_create_ptr()
    # THE LOCK (ensemble/forest_export_run.mojo): the entry is taken out, read with
    # no lock held and put back on every path.
    var entry = registry[].take(handle)
    var out = PythonObject(None)
    var failed = False
    var words = String("")
    try:
        out = _forest_out(entry.model)
    except problem:
        failed = True
        words = String(problem)
    registry[].put_back(handle, entry^)
    if failed:
        raise Error(words)
    return out


def _et_handle_py(handle: Int, export: Bool) raises -> PythonObject:
    """PACK of a kept fit for the Python entries: the export descriptor
    (`*_export`), or the diagnostic lists of the kept fit, released (the
    plain entries; the lists `_forest_out` built from the fit)."""
    var registry = ET_EXPORTS.get_or_create_ptr()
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


def _et_fit_py[CLASSIFIER: Bool, ROWMAJOR: Bool](
    x_addr: PythonObject, y_addr: PythonObject, params: PythonObject, export: Bool,
    weights: Int = 0, tree_start: Int = 0,
) raises -> PythonObject:
    """The Python fit entries: UNPACK (`forest_fit_args_py`), the native
    fit, PACK (`_et_handle_py`)."""
    var args = forest_fit_args_py(x_addr, y_addr, params, PythonObject(None))
    args.weights = weights
    args.tree_start = tree_start
    # the native fit runs bare (extratrees/mojolearn_et_gpu_run.mojo): the GIL is released around it here, where the
    # fit body released it before (lane fam2-c, the RandomForest image's `_rf_fit_py`)
    var handle = 0
    with DeviceWorkReleased():
        handle = _et_fit_native[CLASSIFIER, ROWMAJOR](args)
    return _et_handle_py(handle, export)


def et_classifier_fit_binding[EXPORT: Bool = False](
    x_addr: PythonObject, y_addr: PythonObject, params: PythonObject,
) raises -> PythonObject:
    return _et_fit_py[True, False](x_addr, y_addr, params, EXPORT)


def et_regressor_fit_binding[EXPORT: Bool = False](
    x_addr: PythonObject, y_addr: PythonObject, params: PythonObject,
) raises -> PythonObject:
    return _et_fit_py[False, False](x_addr, y_addr, params, EXPORT)


def et_gpu_forest_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """This image's published forest entry (core/forest_entry_table.mojo).

    ONE BODY, TWO ENTRIES (lane fam2-c, 2026-12-06; the RandomForest GPU
    image's pattern, bindings/_mojolearn_rf.mojo `rf_gpu_forest_entry_v1`):
    the bodies (`EtGpuForest`, extratrees/mojolearn_et_gpu_run.mojo) never
    touch the GIL, and the C library calls them through
    `et_gpu_forest_entry_native` with no Python. This entry releases around
    the operations whose body released before, the fits XF_FIT and
    XF_FIT_ROWS (ensemble/forest_entry.mojo `forest_gpu_entry_releases`;
    the DART fit and the data sessions it also names are refused by this
    image at once, in native words); every other operation, the predicts
    included (the door decides their GIL), dispatches with the GIL held, as
    before."""
    if not forest_gpu_entry_releases(operation):
        return forest_entry_dispatch[EtGpuForest](operation, aa, na, pp, np, ff, nf, result, context, sink)
    var status = 1
    try:
        with DeviceWorkReleased():
            status = forest_entry_dispatch[EtGpuForest](
                operation + ENTRY_OP_GIL_FREE, aa, na, pp, np, ff, nf, result, context, sink
            )
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
    return status


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_trees.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_trees() -> PythonObject:
    comptime assert TREES_GUARDS_OK, "invalid integrated experiment configuration (trees guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_trees")
        # The native forest entry (core/forest_entry_table.mojo) under this image's key.
        forest_entry_publish["MojolearnForestEntryOwnerEtGpuV1"](FOREST_TABLE_ET, COMPILED_VENDOR, et_gpu_forest_entry_v1)
        # Its device store's transport entry (XF_CAP_DEV_ROWS; lane vdf-scope-trees2a).
        var store_vendor = gbdt_vendor_word(COMPILED_VENDOR)
        if store_vendor >= 0:
            forest_store_publish(FOREST_TABLE_ET, Int(GLOBAL_NUMERIC_MODE), store_vendor,
                                 Int(ET_STORE.get_or_create_ptr()), et_gpu_store_transport_v1)
        # The families' member entries (core/member_abi.mojo) over this forest entry.
        extra_trees_member_publish_image(COMPILED_VENDOR)
        # TOMBSTONE: the legacy-arm et fits, et_predict_gpu_parallel, trees_shap_pair_count, the forest comparison arms and probes (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
        m.def_function[device_plan_native_api_v1_binding]("device_plan_native_api_v1")
        m.def_function[device_plan_log_binding]("device_plan_log")
        m.def_function[entry_vendor]("trees_vendor")
        m.def_function[entry_numeric_mode]("trees_numeric_mode")
        m.def_function[trees_device_finite_scan_binding]("trees_device_finite_scan")
        m.def_function[trees_stage_copy_policy_binding]("trees_stage_copy_policy")
        m.def_function[trees_shared_counts_mask_binding]("trees_shared_counts_mask")
        m.def_function[et_classifier_fit_binding[False]]("et_classifier_fit")
        m.def_function[et_classifier_fit_binding[True]]("et_classifier_fit_export")
        # TOMBSTONE: the legacy-arm et fits, et_predict_gpu_parallel, trees_shap_pair_count, the forest comparison arms and probes (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
        # TOMBSTONE: TREES_LEGACY_PYTHON_ENTRIES (DELETED: no caller; the door fits through the forest entry table) deleted 2026-11-12 by round2-fixes-2; code recoverable at 8c8e62f56b.
        # Restore: git apply experiments/removed/TREES_LEGACY_PYTHON_ENTRIES.patch
        # TOMBSTONE: the legacy-arm et fits, et_predict_gpu_parallel, trees_shap_pair_count, the forest comparison arms and probes (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
        m.def_function[et_regressor_fit_binding[False]]("et_regressor_fit")
        m.def_function[et_regressor_fit_binding[True]]("et_regressor_fit_export")
        # TOMBSTONE: the legacy-arm et fits, et_predict_gpu_parallel, trees_shap_pair_count, the forest comparison arms and probes (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
        # TOMBSTONE: the legacy-arm et fits, et_predict_gpu_parallel, trees_shap_pair_count, the forest comparison arms and probes (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
        # TOMBSTONE: et_predict (dead native entry: no caller since the typed member calls replaced it) deleted 2026-12-05 by lane PREFIX; code recoverable at 19d9f68e68.
        # TOMBSTONE: the legacy-arm et fits, et_predict_gpu_parallel, trees_shap_pair_count, the forest comparison arms and probes (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
        m.def_function[forest_ordered_resident_binding]("forest_ordered_resident")
        # T38/C50 — NOT COMPILED — NOT TESTED — IDENTITY NOT VERIFIED — QUALITY NOT VERIFIED — NOT MEASURED.
        # TOMBSTONE: the legacy-arm et fits, et_predict_gpu_parallel, trees_shap_pair_count, the forest comparison arms and probes (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
        m.def_function[et_forest_export_binding]("forest_export")
        m.def_function[et_forest_export_legacy_binding]("forest_export_legacy")
        m.def_function[et_forest_export_release_binding]("forest_export_release")
        # every snapshot prepared here runs on the registry's process context and
        # borrows its one I/O workspace (ensemble/forest_inference_model.mojo,
        # FOREST_PER_MODEL_IO; gap-fails2 2026-10-02)
        m.def_function[forest_prepare_gpu_binding[False]]("forest_prepare_gpu")
        # TOMBSTONE: the legacy-arm et fits, et_predict_gpu_parallel, trees_shap_pair_count, the forest comparison arms and probes (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
        m.def_function[forest_release_gpu_binding[False]]("forest_release_gpu")
        # TOMBSTONE: the legacy-arm et fits, et_predict_gpu_parallel, trees_shap_pair_count, the forest comparison arms and probes (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
        m.def_function[forest_predict_resident_into_gpu_binding[False, True]]("forest_predict_resident_reuse_gpu")
        m.def_function[forest_predict_resident_labels_gpu_binding[False]]("forest_predict_resident_labels_gpu")
        m.def_function[forest_stage_input_gpu_binding[False]]("forest_stage_input_gpu")
        m.def_function[forest_unstage_input_gpu_binding[False]]("forest_unstage_input_gpu")
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_trees: ", e))
