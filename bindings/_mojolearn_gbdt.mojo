# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPython boundary for the gradient-boosted oblivious trees.

Built by `bindings/build_gbdt.sh` into `python/mojolearn/_mojolearn_gbdt.so`.
The public Python surface is `python/mojolearn/ensemble.py`.

WHY GBDT HAS ITS OWN EXTENSION
-------------------------------
Mojo 1.0.0 (ed45d567) decides how many kernels it compiles ahead of time from
THE BASENAME OF THE ENTRY FILE -- see the long comment in
`bindings/build.sh`. That is an upstream defect with no fix here, only a
workaround: compile a copy under a measured basename and CHECK the artifact.

The workaround was failing. Measured across this repository's history, with
the same stem list, the GBDT blob count in the COMBINED extension is not
being knocked out by one commit; it is DECLINING AS THE MODULE GROWS:

    shipped .so (older source, works)   gbdt 85   total 113
    at 2cb82ac~1                        gbdt 73   total 101
    at 9ab10bc                          gbdt 58   total  86
    at HEAD 2026-08-21                  gbdt 56   total  84

A continuous decline is not fixed by adding stems and not fixed by removing
one kernel family. It is fixed by making the entry module smaller. So GBDT
gets its own, exactly as `bindings/_mojolearn_estimators.mojo` gave DBSCAN,
PCA, tSVD and OLS theirs -- and for the second reason that file states too:
an independently changing binding stops being a merge point.

The two extensions are independent artifacts. `_mojolearn.so` keeps k-means
and k-NN; nothing here imports `cluster.` or `neighbors.`, and that is the
whole point of the split. Do not add an import from either.

EVERYTHING BELOW MIRRORS `bindings/_mojolearn.mojo`'s GBDT half
----------------------------------------------------------------
Data crosses as raw buffer addresses plus lengths; the model crosses as TEXT
rather than as a handle, because an integer handle into a table of live models
would put object lifetime across the CPython boundary where nothing here can
check it. A `DeviceContext` is constructed per call and that cost is real, not
hidden. Scalars arrive as ONE LIST because `PythonModuleBuilder.def_function`
infers its signature from arity and stops being able to above roughly nine
arguments -- `gbdt_fit` needs far more than nine. The order is written out
beside the unpacking and mirrored in the wrapper, in the same words, because a
silent reordering here is a wrong answer rather than a failure. The GIL is
released around the device work: nothing inside touches a Python object and
the wrapper holds the caller's arrays for the length of the call.
"""

from core.experiment_guards_trees import TREES_GUARDS_OK
from bindings.device_plan_binding_pack import device_plan_log_binding, device_plan_native_api_v1_binding
from bindings.py_lists import py_list_int
from bindings.gbdt_fit_boundary_unpack import gbdt_fit_args_py
from bindings.gbdt_fit_boundary_pack import gbdt_fit_outcome_py
from gbdt.gbdt_entry import gbdt_entry_publish, gbdt_entry_dispatch, gbdt_entry_releases, GbdtImage
from core.native_descriptor_call import native_descriptor_report
from core.native_descriptor_abi import NativeDescriptorError
from gbdt.fit_request import GbdtFitArgs, GbdtFitOutcome
from gbdt.methods.ordered_fast_switches import ordered_doc_count
from std.os import abort
from std.python import Python, PythonObject
from std.sys.compile import is_defined
from std.python._cpython import GILReleased
# THE DEVICE-WORK LOCK (audit-device-lock; core/device_work_lock.mojo): door-level, inside every GIL release here
# (an entry reached inside, gbdt/gbdt_entry.mojo, takes it again as one more level)
from bindings.py_device_work_released import DeviceWorkReleased
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_numeric_mode, entry_vendor
from bindings.image_identity_pack import image_identity_register
from core.image_identity import image_identity_gpu

from checks.vendor import COMPILED_VENDOR
from gbdt.gbdt_member import GbdtMemberImage, gbdt_member_publish_image
# the image's bodies, Python-free (lane fam2-c: the C library's GPU column runs them too)
from gbdt.gbdt_gpu_native_entry import (
    _GbdtGpuImage, _GbdtMemberGpuImage, gbdt_binary_native, gbdt_fit_native, gbdt_fit_rowmajor_native,
    gbdt_resident_prepare_native, _gbdt_registry_release, _gbdt_registry_info,
)
from gbdt.fold_x_scan import fold_x_first_nan
from gbdt.data.category_map_device import fold_x_category_fit_into
from gbdt.gpu_data.sym_feat_switches import GBDT_QUANT_DEVICE
from gbdt.binary_prediction import binary_prediction_device, sigmoid_f64_device
from gbdt.gpu_importance import gbdt_feature_importances_device

from max.gpu.host import DeviceContext
from core.neural_context import process_ctx

from gbdt.estimator import (
    gbdt_fit_row_major_available,
    gbdt_model_dim,
    gbdt_per_round_paths,
    gbdt_predict,
    gbdt_predict_multi,
)
from checks.mode_policy import mode_policy_mask
from checks.numerics import (
    GLOBAL_NUMERIC_MODE,
    NUMERIC_IDENTICAL,
    identical_exp64,
)
from gbdt.resident_model import (
    ResidentGbdtModel,
    gbdt_resident_info,
    gbdt_resident_release,
)
from gbdt.mojolearn_gbdt_run import (
    _DEVCTX_SLOT,
    _f32_ptr,
    _f64_ptr,
    _gbdt_device_plan,
    _gbdt_lock,
    _gbdt_lock_word,
    _gbdt_locked_insert_run,
    _gbdt_locked_predict,
    _gbdt_unlock,
    _i64_ptr,
    _u32_ptr,
    gbdt_fit_native_run,
    gbdt_fit_ordered_rmse_run,
    gbdt_fit_two_level_feature_freq_run,
)


def gbdt_mode_policy_mask_binding() raises -> PythonObject:
    """The mode policy rows this binary was compiled with
    (`checks/mode_policy.mojo`): bit i set = row i relaxed. 0 in every
    identical build. Read by `python -m mojolearn verify`, which refuses an
    identical set that reports anything else."""
    return PythonObject(Int(mode_policy_mask()))


def gbdt_per_round_paths_binding() raises -> PythonObject:
    """Which side of each gbdt speed switch this binary compiled
    (DEVIATIONS 2550, 2551, 2580, 2581), printed by the benchmark beside its timing
    (CONTRIBUTING.md (Non-default paths))."""
    return PythonObject(gbdt_per_round_paths())


# MOVED (lane fam2-c, 2026-12-06): the image's native operation bodies (`gbdt_binary_native`,
# `gbdt_sigmoid_pair_native`, `gbdt_fit_native`, `gbdt_fit_rowmajor_native`, `gbdt_predict_native`,
# `gbdt_predict_multi_native`, `gbdt_resident_prepare_native`, `gbdt_resident_predict_native`,
# `gbdt_fit_two_level_feature_freq_native`, `gbdt_fit_ordered_rmse_native`, the registry steps
# `_gbdt_locked_insert`, `_gbdt_registry_release`, `_gbdt_registry_info`, GBDT_PAIR_SABOTAGE), `_GbdtGpuImage` and
# `_GbdtMemberGpuImage` live in gbdt/gbdt_gpu_native_entry.mojo, Python-free and unchanged, so the C library's GPU
# column can run the same gbdt entry and member once Gbdt is served there (not yet: core/member_route_rows_fam2c.mojo,
# THE GBDT GPU GUARD, lane afam2-c). This binding's Python entries and `gbdt_gpu_entry_v1` release the GIL
# around them exactly as before.


def gbdt_binary_prediction_binding[probabilities: Bool](
    raw_addr: PythonObject, out_addr: PythonObject, params: PythonObject,
) raises -> PythonObject:
    # The Python form of XG_BINARY, kept for the direct kernel check
    # checks/gbdt_binary_prediction_smoke.py (tools/check_gbdt_adapters.sh),
    # which loads this image alone: params=[n]; UNPACK only. No product
    # operation calls it.
    if len(params) != 1:
        raise Error("binary prediction: params must contain n")
    var n = Int(py=params[0])
    var raw = Int(py=raw_addr)
    var dst = Int(py=out_addr)
    var wrote = 0
    with DeviceWorkReleased():
        wrote = gbdt_binary_native(probabilities, raw, dst, n)
    return PythonObject(wrote)


# TOMBSTONE: gbdt_sigmoid_pair, gbdt_predict, gbdt_predict_multi, gbdt_resident_predict, gbdt_resident_binary_classes (Python entries of this image: no caller left, the GBDT door calls the typed operations XG_BINARY, XG_SIGMOID_PAIR, XG_PREDICT, XG_PREDICT_MULTI, XG_RESIDENT_PREDICT of this image's native entry; kernels unchanged) deleted 2026-11-21 by lane/dw-trees-boost; code recoverable at 5544c66aae.
# Restore: git apply experiments/removed/dead_entries_gbdt_predict_calls.patch


# TOMBSTONE: gbdt_sigmoid (dead native entry: no live caller; every tier's link runs gbdt_sigmoid_pair) deleted 2026-10-26 by 7c1201602; code recoverable at 485ba9cc1.
# Restore: git apply experiments/removed/gbdt_sigmoid.patch


def gbdt_fit_binding(
    x_addr: PythonObject,
    y_addr: PythonObject,
    weights_addr: PythonObject,
    cat_flags_addr: PythonObject,
    eval_x_addr: PythonObject,
    eval_y_addr: PythonObject,
    params: PythonObject,
    strs: PythonObject,
) raises -> PythonObject:
    """`gbdt_fit`: X column-major, as documented on `gbdt_fit_native`.
    UNPACK and PACK only (bindings/gbdt_fit_boundary.mojo); the GBDT doors
    call the fit natively through this image's table entry."""
    var args = gbdt_fit_args_py(x_addr, y_addr, weights_addr, cat_flags_addr, eval_x_addr, eval_y_addr, params, strs)
    var outcome: GbdtFitOutcome
    with DeviceWorkReleased():
        outcome = gbdt_fit_native(False, args)
    return gbdt_fit_outcome_py(outcome^)


def gbdt_fit_rowmajor_binding(
    x_addr: PythonObject,
    y_addr: PythonObject,
    weights_addr: PythonObject,
    cat_flags_addr: PythonObject,
    eval_x_addr: PythonObject,
    eval_y_addr: PythonObject,
    params: PythonObject,
    strs: PythonObject,
) raises -> PythonObject:
    """lane/apple-fast-sym-feat: `gbdt_fit` with X ROW-MAJOR (a C-order
    float32 array handed over as it is; the device transposes it under
    `GBDT_QUANT_DEVICE`). Every other argument is `gbdt_fit`'s; the eval
    set stays column-major. Served only when
    `gbdt_fit_row_major_available()` says so (raw float columns only, so
    `params[3]` must be 0); the Python layer asks first."""
    var args = gbdt_fit_args_py(x_addr, y_addr, weights_addr, cat_flags_addr, eval_x_addr, eval_y_addr, params, strs)
    var outcome: GbdtFitOutcome
    with DeviceWorkReleased():
        outcome = gbdt_fit_rowmajor_native(args)
    return gbdt_fit_outcome_py(outcome^)


# TOMBSTONE: MOJOLEARN_GBDT_QUANT_DEVICE (EXP:1303 NEUTRAL; prerequisite of a never-run Apple FAST card) deleted 2026-11-15 by lane/expdel2-38-trees; code recoverable at 52922acecb.
# Restore: git apply experiments/removed/MOJOLEARN_GBDT_QUANT_DEVICE.expdel2-38-trees.patch; record in docs/TOMBSTONES.md.
def gbdt_fit_row_major_available_binding() raises -> PythonObject:
    """lane/apple-fast-sym-feat: 1 when this binary serves
    `gbdt_fit_rowmajor` (FAST + Apple with a switch that implies
    `GBDT_QUANT_DEVICE`), else 0."""
    return PythonObject(1 if gbdt_fit_row_major_available() else 0)


def gbdt_model_dim_binding(model: PythonObject) raises -> PythonObject:
    """The model's approx dimension: 1, or `numClasses - 1` for MultiClass.

    The wrapper calls this once after `fit` to size its output arrays and
    to recover `n_classes` as `dim + 1`. It parses the model text, which
    is the price of the handle-free boundary `gbdt/estimator.mojo`
    argues for.
    """
    return PythonObject(gbdt_model_dim(String(py=model)))


def gbdt_resident_prepare_binding(model: PythonObject) raises -> PythonObject:
    """DEVIATION 2980 (lane/gbdt-resident-predict, 2026-09-17): parse the
    model text once, pack and upload it once, and return the integer
    handle of the process-wide registry entry (`gbdt/resident_model.mojo`).
    The wrapper keeps the handle on the instance beside the sha256 of the
    text it was prepared from, releases it on refit and never pickles it.
    The GIL is held around the registry and released for the parse and
    the uploads, as `gbdt_predict` releases it for its work. Every
    registry step takes the registry lock word (see `_GbdtRegistryLock`)."""
    var text = String(py=model)
    var handle = 0
    with DeviceWorkReleased():
        handle = gbdt_resident_prepare_native(text)
    return PythonObject(handle)


def gbdt_resident_release_binding(handle: PythonObject) raises -> PythonObject:
    """Drop a prepared model. A released or unknown handle raises."""
    var h = Int(py=handle)
    # The lock is taken AND dropped with the GIL released (lane fx-gil): a
    # member's release may run on a thread that holds the GIL
    # (`_GbdtMemberGpuImage.release` at PACK), so no thread may wait for the
    # GIL while it holds the registry lock.
    with DeviceWorkReleased():
        _gbdt_registry_release(h)
    return PythonObject(None)


def gbdt_resident_info_binding(handle: PythonObject) raises -> PythonObject:
    """`[approx_dim, n_input_features, workspace_rows, oblivious, n_trees]`
    of a live handle."""
    var h = Int(py=handle)
    var info: List[Int]
    # Locked and unlocked with the GIL released, as the release above.
    with DeviceWorkReleased():
        info = _gbdt_registry_info(h)
    return py_list_int(info)


# TOMBSTONE: gbdt_fit_ordered_rmse, gbdt_fit_two_level_feature_freq (Python entries of this image: no caller left, the GBDT door calls the typed operations XG_ORDERED_FIT, XG_FEATURE_FREQ_FIT of this image's native entry; fits unchanged) deleted 2026-11-21 by lane/dw-trees-boost; code recoverable at 9c65b76827.
# Restore: git apply experiments/removed/dead_entries_gbdt_text_fit_calls.patch


def gbdt_gpu_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """This image's gbdt entry (`GBDT_ENTRY_ABI`, gbdt/fit_request.mojo).

    ONE BODY, TWO ENTRIES (lane fx-gil, 2026-11-21). The operations of
    `_GbdtGpuImage` never touch the GIL. A door calls on the Python thread
    with the GIL held: the long operations (`gbdt_entry_releases`) run with
    it released around the whole dispatch, as each released it inside
    before. A member's worker (core/gbdt_member.mojo) holds no GIL and says
    so with `ENTRY_OP_GIL_FREE`: the same dispatch runs with no release and
    no CPython call."""
    if not gbdt_entry_releases(operation):
        return gbdt_entry_dispatch[_GbdtGpuImage](operation, aa, na, pp, np, ff, nf, result, context, sink)
    var status = 1
    try:
        with DeviceWorkReleased():
            status = gbdt_entry_dispatch[_GbdtGpuImage](operation, aa, na, pp, np, ff, nf, result, context, sink)
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
    return status


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_gbdt.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_gbdt() -> PythonObject:
    comptime assert TREES_GUARDS_OK, "invalid integrated experiment configuration (trees guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_gbdt")
        # The native gbdt entry (core/gbdt_entry_table.mojo) under this image's key.
        gbdt_entry_publish["MojolearnGbdtEntryOwnerGpuV1"](COMPILED_VENDOR, gbdt_gpu_entry_v1)
        # The Gbdt member (gbdt/gbdt_member.mojo), after the gbdt entry.
        gbdt_member_publish_image[_GbdtMemberGpuImage](COMPILED_VENDOR)
        m.def_function[device_plan_native_api_v1_binding]("device_plan_native_api_v1")
        m.def_function[device_plan_log_binding]("device_plan_log")
        # TOMBSTONE: gbdt_parallel_available, pointwise_parallel_available (dead native entries: constant probes no driver reads) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
        m.def_function[entry_vendor]("gbdt_vendor")
        m.def_function[gbdt_fit_binding]("gbdt_fit")
        # lane/apple-fast-sym-feat: the row-major door and its probe, only
        # in a FAST Apple build with the device quantizer; every other
        # binary registers main's functions (Python treats a missing probe
        # as unavailable)
        comptime if GBDT_QUANT_DEVICE:
            m.def_function[gbdt_fit_rowmajor_binding]("gbdt_fit_rowmajor")
            m.def_function[gbdt_fit_row_major_available_binding](
                "gbdt_fit_row_major_available"
            )
        m.def_function[gbdt_model_dim_binding]("gbdt_model_dim")
        m.def_function[entry_numeric_mode]("gbdt_numeric_mode")
        m.def_function[gbdt_mode_policy_mask_binding]("gbdt_mode_policy_mask")
        m.def_function[gbdt_per_round_paths_binding]("gbdt_per_round_paths")
        # the direct kernel check's two entries (checks/gbdt_binary_prediction_smoke.py)
        m.def_function[gbdt_binary_prediction_binding[True]]("gbdt_binary_probabilities")
        m.def_function[gbdt_binary_prediction_binding[False]]("gbdt_binary_classes")
        # TOMBSTONE: gbdt_sigmoid (dead native entry: no live caller) deleted 2026-10-26 by 7c1201602; code recoverable at 485ba9cc1.
        # Restore: git apply experiments/removed/gbdt_sigmoid.patch
        # DEVIATION 2980: the device-resident parsed model (predict is the
        # typed XG_RESIDENT_PREDICT; release stays a Python entry because
        # the lifetime owner `TreesResident` holds a Python callable)
        m.def_function[gbdt_resident_prepare_binding]("gbdt_resident_prepare")
        m.def_function[gbdt_resident_release_binding]("gbdt_resident_release")
        m.def_function[gbdt_resident_info_binding]("gbdt_resident_info")
        return image_identity_register(m.finalize(), image_identity_gpu("gbdt"))
    except e:
        abort(String("failed to create _mojolearn_gbdt module: ", e))


# TOMBSTONE: gbdt_parallel_available, pointwise_parallel_available (dead native entries: constant probes no driver reads) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_trees.patch

