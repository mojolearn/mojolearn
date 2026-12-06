# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPython boundary for the Isolation Forest lane (release family trees).

IsolationForest left `bindings/_mojolearn_svm.mojo` for this binding (lane
binding-split-1, 2026-11-28): the svm binding held it only because the two
lanes "landed in one slot, not because they share code" (that file's header),
and so a change to either release family (kernel: SVC and SVR; trees:
IsolationForest) rebuilt and re-recorded both. The entry bodies below are the
svm binding's, character for character: the typed iforest entry
(core/iforest_entry.mojo) and its member entry are published here under the
same tier and vendor keys, so the doors that resolve them by (tier, vendor)
(bindings/trees_public_iforest_door.mojo, the member door) find them as before.
The Python-visible names are the svm binding's (`iforest_resident_release`,
`iforest_device_scan`, `iforest_device_finite_scan`, `device_plan_*`); the
read-back probes are this binding's own (`iforest_vendor`,
`iforest_numeric_mode`).

Compiled with the svm binding's flags (not a `darwin_metal1` member, as the
svm binding is not), so every kernel compiles as it did there. Its process
DeviceContext and resident store are the ones the isolation_forest/ modules
name (SharedSlots by name), as before: nothing is held per binary.
"""

from core.experiment_guards_trees import TREES_GUARDS_OK
from bindings.device_plan_binding_pack import device_plan_log_binding, device_plan_native_api_v1_binding
from core.device_plan import DevicePlan, device_plan_current, plan_for_single
from core.hostptr import f32_ptr, f64_ptr, list_f32
from core.shared_slot import SharedSlot
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_numeric_mode, entry_vendor

from checks.vendor import COMPILED_VENDOR
from isolation_forest.isolation_forest_member import isolation_forest_member_publish
from isolation_forest.impl.isolation_forest import (
    IF_DEVICE_TRANSPOSE,
    IDN_IF_QUERY_DEVICE,
    IDN_IF_RESIDENT,
    IDN_IF_SCORES_F64,
)

from isolation_forest.impl.isolation_tree_builder import IF_FAST_ROWMAJOR
from isolation_forest.estimator import (
    IF_WANT_PREDICT,
    IFResidentEntry,
    IFResidentKey,
    if_resident_fit_if_empty,
    if_resident_score,
    IFRunOutputs,
    if_resident_new_token,
    if_resident_put,
    if_resident_release,
    if_resident_take,
    iforest_run_host,
    iforest_run_resident,
)
from isolation_forest.forest_io import (
    IFForestWords,
    if_held_forest_export,
    if_held_forest_sizes,
    if_imported_if_empty,
    if_imported_key,
)
from isolation_forest.iforest_binding_run import iforest_resident_info_run, iforest_outputs_run
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.native_descriptor_abi import NativeDescriptorError
from core.forest_fit_request import fit_loop_put
from core.iforest_entry import (
    IFEntryOwner, IFExportRequest, IFForestRunRequest, IFForestSpans, IFImage, IFRunRequest, IF_CAP_DEVICE_SCAN,
    IF_CAP_RESIDENT, IF_CAP_SCORES_F64, IF_CAP_SLOT_X, IF_CAP_FIT_SLOT_X, if_entry_dispatch, if_entry_publish,
)
# the image's entry and bodies, Python-free (lane fam2-c: the C library's GPU column runs them too)
from isolation_forest.iforest_gpu_native_entry import svm_iforest_entry_v1

# MOVED (lane fam2-c, 2026-12-06): the route constants (_IF_RESIDENT_ROUTE, _IF_WIDE_ROUTE, _IF_WANT_WIDE_BASE),
# `_iforest_plan`, `_iforest_run`, `_SvmIForestImage`, the entry `svm_iforest_entry_v1`, `_forest_words`,
# `_iforest_export` and `_iforest_forest_run` live in isolation_forest/iforest_gpu_native_entry.mojo, Python-free and
# unchanged (none touched the GIL: the doors release around their calls), so the C library's GPU column runs the same
# iforest entry. This binding publishes that same entry below.


# TOMBSTONE: iforest_run (the Python-argument binding; both IsolationForest doors and the host doors now call the native iforest entry, core/iforest_entry.mojo) deleted 2026-11-21 by lane/ma-pub-trees; code recoverable at b7d83c52a9.


# TOMBSTONE: iforest_forest_export, iforest_forest_run (the Python-argument bindings; save, pickle and a loaded model's scores now call IF_OP_EXPORT / IF_OP_FOREST_RUN of the native iforest entry, core/iforest_entry.mojo) deleted 2026-11-21 by lane/ma-pub-trees round 4; code recoverable at 0b76d181f1.

def iforest_device_finite_scan_binding() raises -> PythonObject:
    """1 when this build's IsolationForest fit refuses a non-finite training
    cell through a device scan (IF_FAST_ROWMAJOR, FAST on Apple), so the
    Python layer skips its host scan of the same cells; 0 otherwise."""
    return PythonObject(1 if IF_FAST_ROWMAJOR else 0)


def iforest_resident_release_binding(token: PythonObject) raises -> PythonObject:
    """Drop the resident forest `token` names (the Python estimator was
    refitted or collected). A token nobody holds is a no-op. Returns 0.
    Every route releases: a refit-per-call binary keeps a forest in the
    store between `fit`'s `iforest_run` and its export (lane
    fix-iforest-double-fit), so a refused export never orphans it."""
    if_resident_release(Int(py=token))
    return PythonObject(0)


def iforest_device_scan_binding() raises -> PythonObject:
    """1 when this binary's fit uploads the training matrix as raw row-major
    bytes and scans it for non-finite cells on the device
    (`IF_DEVICE_TRANSPOSE`, lane gap-trees-nv), so the Python layer's host
    scan before the fit is the same refusal twice; 0 otherwise."""
    comptime if IF_DEVICE_TRANSPOSE:
        return PythonObject(1)
    return PythonObject(0)


#: The member entry's publisher word (core/member_abi.mojo `member_publish`:
#: "any stable nonzero address of the image"). The svm binding passed its SVC
#: table's slot; this image holds no SVC table, so it names its own word.
comptime _IFOREST_MEMBER_PUBLISHER = SharedSlot[IFEntryOwner, "MojolearnIForestMemberPublisherV1"]


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_iforest.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_iforest() -> PythonObject:
    comptime assert TREES_GUARDS_OK, "invalid integrated experiment configuration (trees guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_iforest")
        m.def_function[device_plan_native_api_v1_binding]("device_plan_native_api_v1")
        m.def_function[device_plan_log_binding]("device_plan_log")
        m.def_function[entry_vendor]("iforest_vendor")
        m.def_function[entry_numeric_mode]("iforest_numeric_mode")
        m.def_function[iforest_resident_release_binding]("iforest_resident_release")
        m.def_function[iforest_device_scan_binding]("iforest_device_scan")
        m.def_function[iforest_device_finite_scan_binding]("iforest_device_finite_scan")
        # A build with no GPU vendor ("none") publishes nothing (the svm
        # binding's rule, unchanged).
        var member_vendor = (1 if COMPILED_VENDOR == "metal" else 2 if COMPILED_VENDOR == "cuda" else 3 if COMPILED_VENDOR == "hip" else -1)
        if member_vendor > 0:
            # The IsolationForest entry (core/iforest_entry.mojo), the doors'
            # only way to the fit-and-score since iforest_run left.
            if_entry_publish["MojolearnSvmIForestEntryOwnerV1"](Int(GLOBAL_NUMERIC_MODE), member_vendor, svm_iforest_entry_v1)
            # Its member entry (isolation_forest/isolation_forest_member.mojo), over that entry.
            isolation_forest_member_publish(Int(GLOBAL_NUMERIC_MODE), member_vendor, Int(_IFOREST_MEMBER_PUBLISHER.get_or_create_ptr()))
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_iforest: ", e))
