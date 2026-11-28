# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPU binding for the `_mojolearn_dart` family: DARTRegressor and
DARTClassifier on the host column (release family trees).

HOST ONLY: no DeviceContext, no kernel. Moved out of
`bindings/_mojolearn_x_trees_host.mojo` (lane binding-split-e-1, 2026-11-28):
the two publication lines below are that file's, character for character, so
the CPU column publishes the same DART entry (xtrees/dart_runs_host.mojo, the
round under DART_HOST and the predict) and the same DART member entry
(gbdt/dart_member.mojo) under CPU vendor 0.

THE EXPORTED NAMES ARE THE GPU BINDING'S NAMES (`dart_vendor` answering "cpu",
`dart_numeric_mode`), so the DART doors run unchanged on a CPU-only install
through `_backend._HOST_MODULES` (`"_mojolearn_dart": "_mojolearn_dart_host"`).
The read-back probes `dart_host_*` are the host loader's
(`_backend.load_host_module`).

The sabotage probe (`-D MOJOLEARN_HOST_SABOTAGE=1`, `dart_host_sabotage`) is
`xtrees/ops.mojo::XTREES_HOST_SABOTAGE`, the arm the x_trees host binding
answers: the define is the same build flag, read by the same constant.
"""
from core.experiment_guards_trees import TREES_GUARDS_OK
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from checks.kernel_matrix import COLUMN_CPU, TARGET_COLUMN, column_name
from checks.numerics import GLOBAL_NUMERIC_MODE
from xtrees.dart_runs_host import publish_x_trees_dart_host
from gbdt.dart_member import dart_member_publish_image
from xtrees.ops import XTREES_HOST_SABOTAGE


def dart_host_numeric_mode_binding() raises -> PythonObject:
    return PythonObject(Int(GLOBAL_NUMERIC_MODE))


def dart_host_vendor_binding() raises -> PythonObject:
    return PythonObject(String("cpu"))


def dart_host_column_binding() raises -> PythonObject:
    comptime assert TARGET_COLUMN == COLUMN_CPU, (
        "dart host: this binding compiles the CPU column only; pass -D MOJOLEARN_COLUMN_CPU"
        " (bindings/build_dart_host.sh does)"
    )
    return PythonObject(column_name(TARGET_COLUMN))


def dart_host_sabotage_binding() raises -> PythonObject:
    """Whether this binary was built with -D MOJOLEARN_HOST_SABOTAGE=1 (the
    gate's negative control; xtrees/ops.mojo `XTREES_HOST_SABOTAGE`). The GPU
    binding never defines it."""
    return PythonObject(XTREES_HOST_SABOTAGE)


# ---- DART, host twin: no Python entries since lane calltable-gbdt-forest-dart
# (2026-11-11). The round (under DART_HOST) and the predict run through this
# image's native DART entry (xtrees/dart_runs_host.mojo, published at init
# below; callers in bindings/trees_public_boost_door.mojo). Removed with them: the
# x_trees_dart_{open,step,add,close,predict} Python entries and their
# parameter-list unpacking.


# The module body. Its @export PyInit lives in bindings/entry/entry__mojolearn_dart_host.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_dart_host() -> PythonObject:
    comptime assert TREES_GUARDS_OK, "invalid integrated experiment configuration (trees guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_dart_host")
        m.def_function[dart_host_numeric_mode_binding]("dart_host_numeric_mode")
        m.def_function[dart_host_vendor_binding]("dart_host_vendor")
        m.def_function[dart_host_column_binding]("dart_host_column")
        m.def_function[dart_host_sabotage_binding]("dart_host_sabotage")
        m.def_function[dart_host_numeric_mode_binding]("dart_numeric_mode")
        m.def_function[dart_host_vendor_binding]("dart_vendor")
        # The DART entry, the GPU binding's host twin (xtrees/dart_runs_host.mojo).
        publish_x_trees_dart_host(0)
        dart_member_publish_image(0)
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_dart_host: ", e))
