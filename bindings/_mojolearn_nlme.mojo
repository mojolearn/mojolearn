# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPython boundary for NonlinearMixedEffects on the GPU (release family nlme;
lane nlme-1, 2026-11-29).

One entry, `nlme_native_call(model, operation, args, context)`
(bindings/nlme_native_door.mojo over nlme/device_column.mojo): every public
method of `mojolearn.NonlinearMixedEffects` is one call of it. The family has
its own binding, door, context slot (`MojolearnNlmeContextIdenticalV1`,
nlme/device_backend.mojo) and source tree (nlme/), so nothing another family
runs reaches this code and nothing here reaches another family's dispatch.

MODULE STATE. The process DeviceContext slot (one SharedSlot by name, created
at the first fit, predict or simulate); nothing else is module-level. The host
column compiled in beside it for `device='cpu'` (nlme/host_column.mojo,
nlme/host_backend.mojo, lane nlme-2) holds no module state. A fit's
device buffers belong to that call and are freed when it returns.

IDENTICAL only (bindings/build_nlme.sh refuses any other tier): the release
ships this binding in the identical set; a process whose default is `fast` is
answered by it.
"""
from std.os import abort
from std.python import PythonObject
from std.python._cpython import PyObjectPtr
from std.python.bindings import PythonModuleBuilder
from checks.vendor import COMPILED_VENDOR
from checks.numerics import GLOBAL_NUMERIC_MODE
from bindings.nlme_native_door import nlme_door
from nlme.device_column import NlmeDeviceColumn
from nlme.host_column import NlmeHostColumn


def nlme_numeric_mode_binding() raises -> PythonObject:
    """THE BUILD'S TIER, as the `NUMERIC_*` code: 1 IDENTICAL."""
    return PythonObject(Int(GLOBAL_NUMERIC_MODE))


def nlme_vendor_binding() raises -> PythonObject:
    return PythonObject(String(COMPILED_VENDOR))


def nlme_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    # device='cpu' runs the host column compiled into this binary (lane nlme-2)
    return nlme_door[NlmeDeviceColumn, NlmeHostColumn, True](args_ptr)


# The module body. Its @export PyInit lives in bindings/entry/entry__mojolearn_nlme.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_nlme() -> PythonObject:
    try:
        var m = PythonModuleBuilder("_mojolearn_nlme")
        m.def_function[nlme_numeric_mode_binding]("nlme_numeric_mode")
        m.def_function[nlme_vendor_binding]("nlme_vendor")
        m.def_py_c_function(nlme_c, "nlme_native_call")
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_nlme: ", e))
