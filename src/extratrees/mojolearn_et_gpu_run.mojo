# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE GPU COLUMN'S EXTRATREES ENTRY: `EtGpuForest` (the ForestImage of ensemble/forest_entry.mojo) and the native
bodies it dispatches to, behind `et_gpu_forest_entry_native`, which ensemble/member_route_rows_forest.mojo names.

TWO BINARIES IN ONE PROCESS: the state these bodies touch is
ET_EXPORTS (the kept fits, extratrees/mojolearn_trees_run.mojo, a SharedSlot by name with its own lock word), ET_STORE
(the device store, a SharedSlot by name with its own lock word), the resident snapshots of
ensemble/forest_inference_model.mojo (their registry's lock word) and the process device context slots: one value per
name per process whichever binary creates it, so both reach the same value under the same lock.

SERIAL BY NATURE at this level: one forest operation per call; the forest build and the predict are parallel inside
(extratrees/, the device kernels).
"""
from ensemble.device_finite import FOREST_DEVICE_FINITE
from ensemble.instruments import StageTimes
from ensemble.forest_inference_run import (
    forest_prepare_gpu_native, forest_predict_resident_into_gpu_native,
    forest_predict_resident_labels_gpu_native, forest_gpu_resident_caps,
    forest_resident_rows_native, forest_answer_members_native,
)
from ensemble.forest_fit_request import ForestFitArgs, XF_CAP_DEVICE_SCAN, XF_CAP_DEV_ROWS, XF_CAP_ET_CODES, fit_loop_put
from ensemble.forest_fit_request import XF_CAP_MEMBERS
from extratrees.forest_members import ET_MEMBERS_SERVED, et_fit_members_device  # lane w1443
from ensemble.forest_store_transport import forest_store_words, forest_store_admit
from core.native_descriptor_call import native_descriptor_report
from core.native_descriptor_abi import NativeDescriptorError
from core.transport_abi import XP_DEV_PUT, XP_DEV_FREE, XP_DEV_TAKE_ROWS, XP_DEV_LIVE
from ensemble.forest_entry import ForestImage, forest_entry_dispatch
# (lane w1048) criterion='absolute_error': a regressor fit asking it is the absolute-error grower's (`EtGpuForest.fit`)
from ensemble.forest_absolute_export import forest_absolute_asked
from extratrees.absolute_error_device import et_absolute_device
from ensemble.forest_inference_model import resident_release, resident_stage_input, resident_unstage_input
from extratrees.estimator import FitResult
from extratrees.mojolearn_trees_run import (
    _et_classifier_fit_run,
    _et_regressor_fit_run,
    ET_STORE,
    ET_EXPORTS,
    et_store_ctx,
    et_predict_native,
    et_retain_handle,
    et_export_into_native,
)


def _et_classifier_fit[ROWMAJOR: Bool = False, ROWS: Bool = False](params: ForestFitArgs) raises -> Int:
    """Fit `ExtraTreesClassifier` (`_et_classifier_fit_run`, bare: the binding's entry or Python wrapper released
    the GIL, or the caller holds none) and keep the fit. Returns the export handle (lane calltable-forest: every fit
    is kept in ET_EXPORTS; `_et_handle_py` reads the diagnostic lists)."""
    var times = StageTimes()
    var total_start = 0
    var result: FitResult
    result = _et_classifier_fit_run[ROWMAJOR, ROWS](params, times, total_start)
    # The fit loop words the door asked for (XF_W_LOOP; lane alm-forest).
    fit_loop_put(params.loop, result.forest.fit_loop)
    var stamp = times.start()
    var output = et_retain_handle(result^)
    times.stop_host("boundary_export_handle", stamp)
    times.stop_host("fit_total", total_start)
    times.report()
    return output


def _et_regressor_fit[ROWMAJOR: Bool = False, ROWS: Bool = False](params: ForestFitArgs) raises -> Int:
    """Fit `ExtraTreesRegressor` (`_et_regressor_fit_run`, bare, as above) and keep the fit. Returns the export
    handle."""
    var times = StageTimes()
    var total_start = 0
    var result: FitResult
    result = _et_regressor_fit_run[ROWMAJOR, ROWS](params, times, total_start)
    # The fit loop words the door asked for (XF_W_LOOP; lane alm-forest).
    fit_loop_put(params.loop, result.forest.fit_loop)
    var stamp = times.start()
    var output = et_retain_handle(result^)
    times.stop_host("boundary_export_handle", stamp)
    times.stop_host("fit_total", total_start)
    times.report()
    return output


def _et_fit_native[CLASSIFIER: Bool, ROWMAJOR: Bool](args: ForestFitArgs) raises -> Int:
    """One fit (the forest entry's XF_FIT): the export handle."""
    comptime if CLASSIFIER:
        return _et_classifier_fit[ROWMAJOR](args)
    else:
        return _et_regressor_fit[ROWMAJOR](args)


struct EtGpuForest(ForestImage):
    """This image's forest entry operations (ensemble/forest_entry.mojo; lane
    calltable-forest): the bodies the Python entries unpack into."""

    @staticmethod
    def caps() -> Int:
        # XF_CAP_DEV_ROWS (lane vdf-scope-trees2a): the image's device store,
        # XF_FIT_ROWS and XF_RESIDENT_ROWS. XF_CAP_ET_CODES (lane
        # vdf-scope-trees3): the classifier fits take int32 codes
        # (XF_SHAPE_Y_CODES) and make the class ids on the device.
        var caps = forest_gpu_resident_caps() | XF_CAP_DEV_ROWS | XF_CAP_ET_CODES
        comptime if FOREST_DEVICE_FINITE:
            caps |= XF_CAP_DEVICE_SCAN
        comptime if ET_MEMBERS_SERVED:
            caps |= XF_CAP_MEMBERS
        return caps

    @staticmethod
    def dt_default_bins() -> Int:
        return 128

    @staticmethod
    def fit(classifier: Bool, row_major: Bool, args: ForestFitArgs) raises -> Int:
        # XF_W_OUTPUTS: the ExtraTrees classifier fits several label outputs (lane trees-multi2: the builder's MULTI
        # passes) and the regressor several targets (audit trees-multi2: `_et_regressor_fit_run`'s multi-output arm)
        if classifier:
            if row_major:
                return _et_fit_native[True, True](args)
            return _et_fit_native[True, False](args)
        # (lane w1048) criterion='absolute_error' (extratrees/absolute_error_device.mojo): two compares a regressor
        # fit; its handle is the absolute-error registry's, which the entry's dispatch exports
        if forest_absolute_asked(args):
            return et_absolute_device(args, row_major)
        if row_major:
            return _et_fit_native[False, True](args)
        return _et_fit_native[False, False](args)

    @staticmethod
    def fit_dart(args: ForestFitArgs) raises -> Int:
        raise Error("RuntimeError: the extra-trees binding has no DART member fit")

    @staticmethod
    def export_sizes(handle: Int, out_addr: Int) raises:
        ET_EXPORTS.get_or_create_ptr()[].sizes_into(handle, out_addr)

    @staticmethod
    def export_into(handle: Int, dst: List[Int], trees: Int, nodes: Int, outputs: Int) raises:
        et_export_into_native(handle, dst, trees, nodes, outputs)

    @staticmethod
    def export_release(handle: Int) raises:
        ET_EXPORTS.get_or_create_ptr()[].release(handle)

    @staticmethod
    def predict(model: List[Int], x: Int, out_addr: Int, rows: Int, cols: Int, trees: Int, outputs: Int,
                regression: Bool) raises -> Int:
        return et_predict_native(model, x, out_addr, rows, cols, trees, outputs)

    @staticmethod
    def resident_prepare(model: List[Int], features: Int, trees: Int, outputs: Int, ordered: Int) raises -> Int:
        return forest_prepare_gpu_native[False](model, features, trees, outputs, ordered)

    @staticmethod
    def resident_predict(handle: Int, x: Int, out_addr: Int, rows: Int, cols: Int, outputs: Int) raises -> Int:
        return forest_predict_resident_into_gpu_native[False, True](handle, x, out_addr, rows, cols, outputs)

    @staticmethod
    def resident_labels(handle: Int, x: Int, out_addr: Int, rows: Int, cols: Int, outputs: Int,
                        groups: Int) raises -> Int:
        # `groups` (lane trees-multi2): a multi-output ExtraTrees classifier's per-output codes, argmax on the device
        return forest_predict_resident_labels_gpu_native[False](handle, x, out_addr, rows, cols, outputs, groups)

    @staticmethod
    def resident_release(handle: Int) raises:
        resident_release[False](handle)

    @staticmethod
    def strict_prepare(model: List[Int], features: Int, trees: Int, outputs: Int) raises -> Int:
        raise Error("RuntimeError: rebuild the forest host binding")

    @staticmethod
    def strict_predict(handle: Int, x: Int, out_addr: Int, rows: Int, cols: Int, outputs: Int) raises -> Int:
        raise Error("RuntimeError: rebuild the forest host binding")

    @staticmethod
    def strict_release(handle: Int) raises:
        raise Error("RuntimeError: rebuild the forest host binding")

    @staticmethod
    def session_open(x: Int, rows: Int, cols: Int, row_major: Bool, share_tables: Bool) raises -> Int:
        raise Error("RuntimeError: the extra-trees binding has no forest data session")

    @staticmethod
    def session_close(handle: Int) raises:
        raise Error("RuntimeError: the extra-trees binding has no forest data session")

    @staticmethod
    def fit_session(classifier: Bool, args: ForestFitArgs) raises -> Int:
        raise Error("RuntimeError: the extra-trees binding has no forest data session")

    @staticmethod
    def ada_open(handle: Int, w: Int, y: Int, cw: Int, n: Int, k: Int) raises:
        raise Error("RuntimeError: the extra-trees binding has no AdaBoost device rounds")

    @staticmethod
    def fit_ada_round(classifier: Bool, args: ForestFitArgs) raises -> Int:
        raise Error("RuntimeError: the extra-trees binding has no AdaBoost device rounds")

    @staticmethod
    def stage_input(x: Int, rows: Int, cols: Int) raises -> Int:
        """XF_STAGE_INPUT (lane mf-meta3c): the body of the Python entry
        `forest_stage_input_gpu` (bindings/forest_inference_binding_door.mojo)."""
        var xp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=x)
        return 1 if resident_stage_input[False](xp.unsafe_origin_cast[MutAnyOrigin](), rows * cols) else 0

    @staticmethod
    def unstage_input() raises:
        resident_unstage_input[False]()


    @staticmethod
    def fit_rows(classifier: Bool, args: ForestFitArgs) raises -> Int:
        # XF_FIT_ROWS (lane vdf-scope-trees2a): the plain fit bodies with the
        # rows taken out of the image's store on the device
        # (extratrees/mojolearn_trees_run.mojo `et_store_take`).
        if classifier:
            return _et_classifier_fit[False, True](args)
        if forest_absolute_asked(args):  # as in `fit` above, on the same store's rows (lane w1089c)
            return et_absolute_device[True](args, True)
        return _et_regressor_fit[False, True](args)

    @staticmethod
    def resident_rows(mode: Int, handle: Int, store_id: Int, idx: Int, out_addr: Int, rows: Int,
                      cols: Int, outputs: Int, groups: Int) raises -> Int:
        # XF_RESIDENT_ROWS (lane vdf-scope-trees2a): the rows of the store
        # taken on the device and read there by the snapshot (one context).
        var store = ET_STORE.get_or_create_ptr()
        return forest_resident_rows_native[False](store[], et_store_ctx(), mode, handle, store_id, idx,
                                                  out_addr, rows, cols, outputs, groups)

    @staticmethod
    def fit_members(address: Int) raises -> Int:
        return et_fit_members_device(address)

    @staticmethod
    def answer_members(address: Int) raises -> Int:
        var store = ET_STORE.get_or_create_ptr()
        return forest_answer_members_native[False](store[], et_store_ctx(), address)


def _et_store_op(op: Int, a: List[Int], p: List[Int]) raises -> Int:
    var store = ET_STORE.get_or_create_ptr()
    if op == XP_DEV_PUT:
        return store[].put(et_store_ctx(), a[0], p[0])
    if op == XP_DEV_FREE:
        store[].free(et_store_ctx(), p[0])
        return 0
    if op == XP_DEV_TAKE_ROWS:
        return store[].take_rows(et_store_ctx(), p[0], p[1], a[0], p[2])
    return store[].live_count()


from core.device_work_lock import DeviceWorkHold, device_work_entry


def et_gpu_store_transport_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): held around the body, for every adapter
    (the forest entry below holds it in its dispatch, ensemble/forest_entry.mojo)."""
    var hold = DeviceWorkHold(device_work_entry())
    var status = _et_gpu_store_transport_v1_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _et_gpu_store_transport_v1_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """This image's STORE TRANSPORT entry (core/forest_store_transport.mojo;
    lane vdf-scope-trees2a): put / free / take rows / live of its device
    store (extratrees/mojolearn_trees_run.mojo `ET_STORE`, on the image's one
    context), the x_prep transport numbering. No CPython: callers hold no
    GIL or release it themselves; the store has its own lock word."""
    try:
        forest_store_admit(operation, na, np, nf, result)
        var value = _et_store_op(operation, forest_store_words(aa, na), forest_store_words(pp, np))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = value
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def et_gpu_forest_entry_native(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The image's forest entry for a caller that holds no GIL and no Python (the C library's GPU column,
    core/member_route_rows_fam2c.mojo; a Mojo check). The binding publishes `et_gpu_forest_entry_v1`, which releases
    the GIL around the same dispatch for a door (module note)."""
    return forest_entry_dispatch[EtGpuForest](operation, aa, na, pp, np, ff, nf, result, context, sink)
