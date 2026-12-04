# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SURVIVAL FAMILY'S GPU BINDING (lane survival-3, 2026-11-29; release family survival).

`x_survival_native_api_v1` (operation 0, survival/native_entry.mojo; was `x_survival_run`) is RUN of one Cox or survival-metric request on this image's device: the Int64 words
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
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_numeric_mode, entry_vendor
from survival.native_entry import SURVIVAL_NATIVE_API
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule


# TOMBSTONE: the by-name `x_survival_run` export (made unnecessary: the doors call operation 0 of this image's typed
# table `x_survival_native_api_v1`, survival/native_entry.mojo, the same body) deleted 2026-12-04 by lane typed-core-L8
# wave 4g; code recoverable at 6e26059c6a.
# Restore: git show 6e26059c6a:bindings/_mojolearn_x_survival.mojo


def x_survival_native_api_v1_binding() raises -> PythonObject:
    """The image's typed table (survival/native_entry.mojo) as a descriptor capsule."""
    var api = SURVIVAL_NATIVE_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_x_survival.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_x_survival() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_x_survival")
        m.def_function[x_survival_native_api_v1_binding]("x_survival_native_api_v1")
        m.def_function[entry_numeric_mode]("x_survival_numeric_mode")
        m.def_function[entry_vendor]("x_survival_vendor")
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_x_survival: ", e))
