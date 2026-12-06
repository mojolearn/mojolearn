# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE PDE FAMILY'S GPU BINDING (`mojolearn.pde`, lane nf-pde, 2026-12-01; release family pde). Lands as
bindings/_mojolearn_x_pde.mojo (pde/REGISTRATION.md).

`x_pde_call` is the public functions' door (bindings/pde_door.mojo: UNPACK, the image of the call, PACK);
`pde_native_api_v1` is RUN on this image's column for another image's door (pde/native_entry.mojo, operation 0: the
device sequence of pde/device/pde_device.mojo over the request words the door made: one upload, one launch per stage
over every point, one download), called with the GIL released. `x_pde_run` runs the same body by name for the build
gate (bindings/build_x_pde.sh) only: no door calls it. The host binding `_mojolearn_x_pde_host` exports the same
names with the host column behind them.

Module state: the DeviceContext slot of pde/device/pde_device.mojo (`MojolearnXPdeContext*V1`), and, through the
spectral solvers' FFT passes, the FFT family's device table store (x_fft/device/fft_device.mojo `_DEVICE_TABLES`,
a SharedSlot found by name with its layout word, so this image and `_mojolearn_x_fft` share one store of one
layout under its lock; a table kept for another context is a miss and is made again).
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python._cpython import GILReleased, PyObjectPtr
# THE DEVICE-WORK LOCK (audit-device-lock; core/device_work_lock.mojo): door-level, inside every GIL release here
from bindings.py_device_work_released import DeviceWorkReleased
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_numeric_mode, entry_vendor
from bindings.pde_door import x_pde_prepare, x_pde_finish, x_pde_python_error, x_pde_run_elsewhere
from bindings.admitted_input_unpack import register_admitted_buffer_pin, AdmittedBufferPin
from bindings.admitted_buffer_pin_owner_unpack import admitted_buffer_pin_pins
from bindings.native_owner_registry_unpack import register_native_owner_type
from pde.pde_plan import pde_request_read
from pde.device.pde_device import pde_run_device
from pde.native_entry import PDE_NATIVE_API
from bindings.neural_descriptor_pyapi_door import neural_descriptor_capsule


def x_pde_run_binding(words: PythonObject, count: PythonObject) raises -> PythonObject:
    """RUN: the request of `count` Int64 words at address `words`; None, or the error's text. The build gate's probe
    (bindings/build_x_pde.sh); a door reaches another image through its `pde_native_api_v1` table instead."""
    var address = Int(py=words)
    var n = Int(py=count)
    var failure = String("")
    with DeviceWorkReleased():
        try:
            pde_run_device(pde_request_read(address, n))
        except error:
            failure = String(error)
    if failure != "":
        return PythonObject(failure)
    return PythonObject(None)


def pde_native_api_v1_binding() raises -> PythonObject:
    """The image's typed table (pde/native_entry.mojo) as a descriptor capsule."""
    var api = PDE_NATIVE_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


def x_pde_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`x_pde_call(op, args, context)`: the public functions' one native call (UNPACK, RUN in this image with the
    GIL released, PACK; another image's typed table when the call's device or mode is that image's)."""
    try:
        var job = x_pde_prepare(PythonObject(from_borrowed=args_ptr))
        if job.run_here:
            var request = pde_request_read(job.words_addr(), len(job.words))
            try:
                with DeviceWorkReleased():
                    pde_run_device(request)
            except released_error:
                # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
                _ = job
                raise released_error^
        else:
            x_pde_run_elsewhere(job)
        return x_pde_finish(job^).steal_data()
    except error:
        return x_pde_python_error(error)


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_x_pde.mojo (the per-binding build,
# the per-binding build (`tools/merged_bindings.py entry`)) and in the merged roots tools/merged_bindings.py writes from
# bindings/merged_groups.json.
def build__mojolearn_x_pde() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_x_pde")
        register_admitted_buffer_pin(m)
        m.def_py_c_function(x_pde_c, "x_pde_call")
        m.def_function[x_pde_run_binding]("x_pde_run")
        m.def_function[pde_native_api_v1_binding]("pde_native_api_v1")
        m.def_function[entry_numeric_mode]("x_pde_numeric_mode")
        m.def_function[entry_vendor]("x_pde_vendor")
        var published = m.finalize()
        register_native_owner_type[AdmittedBufferPin[]](published, admitted_buffer_pin_pins)
        return published
    except e:
        abort(String("failed to create _mojolearn_x_pde: ", e))
