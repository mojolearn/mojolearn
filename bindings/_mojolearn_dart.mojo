# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPython boundary for DARTRegressor and DARTClassifier (release family trees).

The DART entry (xtrees/dart_runs_device.mojo: the boosting round, the predict
and the kept device forest) and the DART member entry (gbdt/dart_member.mojo,
member family 17) left `bindings/_mojolearn_x_trees.mojo` for this binding
(lane binding-split-e-1, 2026-11-28): every tree, forest, boost and meta lane
loads the x_trees image for its glue, so with DART published there an edit of
a DART kernel rebuilt that image and re-recorded every one of those lanes.
The two publication lines below are the x_trees binding's, character for
character, under the same keys (the tier, and the vendor word of the x_trees
glue table, `x_trees_glue_vendor`): the doors and the member resolve the DART
entry by (tier, vendor) (xtrees/dart_calls.mojo `xd_ref`, core/member_abi.mojo),
never by binding name, so they find it as before. The glue table the DART
round reads (positive codes, softmax, the drop thresholds and rescale) stays
the x_trees image's; DART still loads that image.

Compiled with the x_trees binding's flags (bindings/build_dart.sh is
bindings/build_x_trees.sh; a `darwin_metal1` member as that binding is, in its
merged group `_mojolearn_native_trees`), so every kernel compiles as it did
there. Its process DeviceContext (`MojolearnXTreesDartContextV3`), the DART
table and the member store are SharedSlots by name, as before: one per process.
"""
from core.experiment_guards_trees import TREES_GUARDS_OK
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from checks.vendor import COMPILED_VENDOR
from checks.numerics import GLOBAL_NUMERIC_MODE
from xtrees.glue_runs import x_trees_glue_vendor
from xtrees.dart_runs_device import publish_x_trees_dart_device
from gbdt.dart_member import dart_member_publish_image


def dart_numeric_mode_binding() raises -> PythonObject:
    """THE BUILD'S TIER, as the `NUMERIC_*` code itself: 0 FAST, 1
    IDENTICAL, as `x_trees_numeric_mode` answers for the x_trees binding."""
    return PythonObject(Int(GLOBAL_NUMERIC_MODE))


def dart_vendor_binding() raises -> PythonObject:
    return PythonObject(String(COMPILED_VENDOR))


# ---- DART (round, predict and the kept forest): no Python entries since lane
# calltable-gbdt-forest-dart (2026-11-11). Their bodies run through this image's
# native DART entry (xtrees/dart_runs_device.mojo, published at init below;
# callers in bindings/trees_public_boost_door.mojo through xtrees/dart_calls.mojo).
# Removed with them: the x_trees_dart_{open,step,add,close,predict} and
# x_trees_dart_forest_{prepare,predict,release} Python entries and their
# parameter-list unpacking; the DART door was their only caller.


# The module body. Its @export PyInit lives in bindings/entry/entry__mojolearn_dart.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_dart() -> PythonObject:
    comptime assert TREES_GUARDS_OK, "invalid integrated experiment configuration (trees guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_dart")
        m.def_function[dart_numeric_mode_binding]("dart_numeric_mode")
        m.def_function[dart_vendor_binding]("dart_vendor")
        # The DART entry (round under DART_DEVICE, predict and kept forest always).
        publish_x_trees_dart_device(x_trees_glue_vendor(COMPILED_VENDOR))
        dart_member_publish_image(x_trees_glue_vendor(COMPILED_VENDOR))
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_dart: ", e))
