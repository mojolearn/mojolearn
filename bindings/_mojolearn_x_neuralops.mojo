# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE NEURAL-OPERATOR FAMILY'S GPU BINDING (`mojolearn.neuralops`, lane nf-neural-ops, 2026-12-01; release family
neuralops). Lands as bindings/_mojolearn_x_neuralops.mojo (neuralops/REGISTRATION.md).

`x_neuralops_call` is the public functions' door (bindings/neuralops_door.mojo: UNPACK, the image of the call,
PACK); `neuralops_native_api_v1` is RUN on this image's column for another image's door (neuralops/native_entry.mojo,
operation 0: the device program of neuralops/device/no_device.mojo over the words the door made: one upload, one
launch per step over every element, one download), called with the GIL released. `x_neuralops_run` runs the same
body by name for the build gate (bindings/build_x_neuralops.sh) only: no door calls it. The host binding
`_mojolearn_x_neuralops_host` exports the same names with the host column behind them.

Module state: the DeviceContext slot of neuralops/device/no_device.mojo (`MojolearnXNeuralopsContext*V1`), and,
through the spectral convolution's FFT passes, the FFT family's device table store (x_fft/device/fft_device.mojo
`_DEVICE_TABLES`, a SharedSlot found by name with its layout word, so this image, `_mojolearn_x_fft` and
the PDE family's GPU image share one store of one layout under its lock; a table kept for another context is a miss and is
made again).
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python._cpython import GILReleased, PyObjectPtr
# THE DEVICE-WORK LOCK (audit-device-lock; core/device_work_lock.mojo): door-level, inside every GIL release here
from bindings.py_device_work_released import DeviceWorkReleased
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_numeric_mode, entry_vendor
from bindings.neuralops_door import (
    x_neuralops_prepare, x_neuralops_finish, x_neuralops_python_error, x_neuralops_run_elsewhere,
)
from bindings.admitted_input_unpack import register_admitted_buffer_pin, AdmittedBufferPin
from bindings.admitted_buffer_pin_owner_unpack import admitted_buffer_pin_pins
from bindings.native_owner_registry_unpack import register_native_owner_type
from neuralops.no_plan import no_program_read
from neuralops.device.no_device import no_run_device
from neuralops.native_entry import NEURALOPS_NATIVE_API
from bindings.neural_descriptor_pyapi_door import neural_descriptor_capsule


def x_neuralops_run_binding(words: PythonObject, count: PythonObject) raises -> PythonObject:
    """RUN: the program of `count` Int64 words at address `words`; None, or the error's text. The build gate's probe
    (bindings/build_x_neuralops.sh); a door reaches another image through its `neuralops_native_api_v1` table
    instead."""
    var address = Int(py=words)
    var n = Int(py=count)
    var failure = String("")
    with DeviceWorkReleased():
        try:
            no_run_device(no_program_read(address, n))
        except error:
            failure = String(error)
    if failure != "":
        return PythonObject(failure)
    return PythonObject(None)


def neuralops_native_api_v1_binding() raises -> PythonObject:
    """The image's typed table (neuralops/native_entry.mojo) as a descriptor capsule."""
    var api = NEURALOPS_NATIVE_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


def x_neuralops_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`x_neuralops_call(op, args, context)`: the public functions' one native call (UNPACK, RUN in this image with the
    GIL released, PACK; another image's typed table when the call's device or mode is that image's)."""
    try:
        var job = x_neuralops_prepare(PythonObject(from_borrowed=args_ptr))
        if job.run_here:
            var program = no_program_read(job.words_addr(), len(job.words))
            try:
                with DeviceWorkReleased():
                    no_run_device(program)
            except released_error:
                # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
                _ = job
                raise released_error^
        else:
            x_neuralops_run_elsewhere(job)
        return x_neuralops_finish(job^).steal_data()
    except error:
        return x_neuralops_python_error(error)


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_x_neuralops.mojo (the per-binding build,
# the per-binding build (`tools/merged_bindings.py entry`)) and in the merged roots tools/merged_bindings.py writes from
# bindings/merged_groups.json.
def build__mojolearn_x_neuralops() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_x_neuralops")
        register_admitted_buffer_pin(m)
        m.def_py_c_function(x_neuralops_c, "x_neuralops_call")
        m.def_function[x_neuralops_run_binding]("x_neuralops_run")
        m.def_function[neuralops_native_api_v1_binding]("neuralops_native_api_v1")
        m.def_function[entry_numeric_mode]("x_neuralops_numeric_mode")
        m.def_function[entry_vendor]("x_neuralops_vendor")
        var published = m.finalize()
        register_native_owner_type[AdmittedBufferPin[]](published, admitted_buffer_pin_pins)
        return published
    except e:
        abort(String("failed to create _mojolearn_x_neuralops: ", e))
