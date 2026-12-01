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

THE UNITS (lane nlme-light-1, nlme/unit_abi.mojo). This binary compiles the
door and the base unit's kernels (MK every method; MK3 FO / FOCE / FOCEI /
SAEM, predict, simulate: nlme/route_device.mojo `NlmeDeviceRoute`). The MK3
Laplace fit, the MKX (extended width) operations and the MKX Laplace fit run
in `_mojolearn_nlme_three_laplace`, `_mojolearn_nlme_ext` and
`_mojolearn_nlme_ext_laplace`, one native call each. `device='cpu'` runs the
host binaries' units (nlme/route_cpu.mojo `NlmeCpuRoute`): this binary
compiles no host body. python/mojolearn/_pmx_estimator.py loads every unit at
import, before this door. Laplace is deferred (lane laplace-defer-1,
2026-11-30; nlme/layout.mojo NLME_LAPLACE_BUILT): without
-D MOJOLEARN_NLME_LAPLACE the two Laplace units are not built and this door
refuses method='laplace' by name.

MODULE STATE. The process DeviceContext slot (one SharedSlot by name, created
at the first fit, predict or simulate; the device units launch on the same
slot); nothing else is module-level. A fit's device buffers belong to that
call and are freed when it returns.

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
from nlme.route_device import NlmeDeviceRoute
from nlme.route_cpu import NlmeCpuRoute


def nlme_numeric_mode_binding() raises -> PythonObject:
    """THE BUILD'S TIER, as the `NUMERIC_*` code: 1 IDENTICAL."""
    return PythonObject(Int(GLOBAL_NUMERIC_MODE))


def nlme_vendor_binding() raises -> PythonObject:
    return PythonObject(String(COMPILED_VENDOR))


def nlme_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    # device='cpu' runs the host binaries' units (lane nlme-light-1; was the host column compiled in, lane nlme-2)
    return nlme_door[NlmeDeviceRoute, NlmeCpuRoute, True](args_ptr)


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
