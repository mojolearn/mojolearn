# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SURVIVAL FAMILY'S GPU BINDING (lane survival-3, 2026-11-29; release family survival).

`x_survival_run(words, count)` is RUN of one Cox or survival-metric request on this image's device: the Int64 words
at address `words` that the family's door (bindings/survival_cox_door.mojo, bindings/survival_metrics_door.mojo, in
the host binding `_mojolearn_x_survival_host`) wrote and keeps alive for the call (survival/run.mojo). It runs
survival/survival_device.mojo with the GIL released and returns None, or the error's text (the door raises it in the
family's words). Typed Mojo only: no Python object is read here but the two integers.

The door, Kaplan-Meier and the log-rank tests stay in the host binding: python/mojolearn/_survival_door.py connects
this image once, at import, into the family's context (`survival_gpu_image`), and the door calls it for a Cox or
metric call whose admitted device is the GPU. Module state: the DeviceContext slot of survival/survival_device.mojo.
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from std.python.bindings import PythonModuleBuilder
from checks.vendor import COMPILED_VENDOR
from checks.numerics import GLOBAL_NUMERIC_MODE
from survival.survival_device import run_device


def x_survival_run_binding(words: PythonObject, count: PythonObject) raises -> PythonObject:
    """RUN: the request of `count` Int64 words at address `words`."""
    var address = Int(py=words)
    var n = Int(py=count)
    var failure = String("")
    with GILReleased(Python()):
        try:
            run_device(address, n)
        except error:
            failure = String(error)
    if failure != "":
        return PythonObject(failure)
    return PythonObject(None)


def x_survival_numeric_mode_binding() raises -> PythonObject:
    return PythonObject(Int(GLOBAL_NUMERIC_MODE))


def x_survival_vendor_binding() raises -> PythonObject:
    return PythonObject(String(COMPILED_VENDOR))


# The module body. Its @export PyInit lives in bindings/entry/entry__mojolearn_x_survival.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_x_survival() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_x_survival")
        m.def_function[x_survival_run_binding]("x_survival_run")
        m.def_function[x_survival_numeric_mode_binding]("x_survival_numeric_mode")
        m.def_function[x_survival_vendor_binding]("x_survival_vendor")
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_x_survival: ", e))
