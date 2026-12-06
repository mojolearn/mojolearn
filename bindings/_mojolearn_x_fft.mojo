# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE FFT LANE'S GPU BINDING (`mojolearn.fft`, lane fft-1, 2026-11-29; release family fft).

`x_fft_call` is the public functions' door (bindings/x_fft_door.mojo: UNPACK, the image of the call, PACK);
`fft_native_api_v1` is RUN on this image's column for another image's door (x_fft/native_entry.mojo, operation 0:
the device sequence of x_fft/device/fft_device.mojo over the program words the door made: one upload, one launch per
step over every line, one download), called with the GIL released. `x_fft_run` runs the same body by name for the
build gate (bindings/build_x_fft.sh) only: no door calls it. The host binding `_mojolearn_x_fft_host` exports the same
names with the host column behind them.
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python._cpython import GILReleased, PyObjectPtr
# THE DEVICE-WORK LOCK (audit-device-lock; core/device_work_lock.mojo): door-level, inside every GIL release here
from bindings.py_device_work_released import DeviceWorkReleased
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_numeric_mode, entry_vendor
from bindings.x_fft_door import x_fft_prepare, x_fft_finish, x_fft_python_error, x_fft_run_elsewhere, x_fft_sht_attach
from bindings.admitted_input_unpack import register_admitted_buffer_pin, AdmittedBufferPin
from bindings.admitted_buffer_pin_owner_unpack import admitted_buffer_pin_pins
from bindings.native_owner_registry_unpack import register_native_owner_type
from x_fft.fft_plan import fft_program_read
from x_fft.device.fft_device import fft_run_device, x_fft_sht_lease_open, XFftShtLease
from x_fft.native_entry import FFT_NATIVE_API
from bindings.neural_descriptor_pyapi_door import neural_descriptor_capsule


def x_fft_run_binding(words: PythonObject, count: PythonObject) raises -> PythonObject:
    """RUN: the program of `count` Int64 words at address `words`. The build gate's probe (bindings/build_x_fft.sh); a
    door reaches another image through its `fft_native_api_v1` table instead."""
    var program = fft_program_read(Int(py=words), Int(py=count))
    with DeviceWorkReleased():
        fft_run_device(program)
    return PythonObject(None)


def fft_native_api_v1_binding() raises -> PythonObject:
    """The image's typed table (x_fft/native_entry.mojo) as a descriptor capsule."""
    var api = FFT_NATIVE_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


def x_fft_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`x_fft_call(op, args, context)`: the public functions' one native call (lane fft-2: UNPACK, RUN in this
    image with the GIL released, PACK; another image's typed table when the call's device or mode is that image's).
    A spherical transform object made for this image takes a lease of its device-resident table here."""
    try:
        var job = x_fft_prepare(PythonObject(from_borrowed=args_ptr))
        if len(job.words) > 0:
            if job.run_here:
                var program = fft_program_read(job.words_addr(), len(job.words))
                try:
                    with DeviceWorkReleased():
                        fft_run_device(program)
                except released_error:
                    # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
                    _ = job
                    raise released_error^
            else:
                x_fft_run_elsewhere(job)
        if job.sht_object is not None:
            var lease = x_fft_sht_lease_open()
            x_fft_sht_attach(job, PythonObject(alloc=XFftShtLease(lease)), lease)
        return x_fft_finish(job^).steal_data()
    except error:
        return x_fft_python_error(error)


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_x_fft.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_x_fft() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_x_fft")
        # The borrowed-buffer pin type the door allocates for a foreign exporter (a NumPy input): attached to the
        # process's one type object when the classical host registered it first, added here otherwise
        # (bindings/admitted_input_unpack.mojo `register_admitted_buffer_pin`, once per process either way).
        register_admitted_buffer_pin(m)
        m.def_py_c_function(x_fft_c, "x_fft_call")
        # the spherical transform objects' lease owner: the ONE registration of this type in this tier's image
        # (AGENTS.md part 6; the tier is part of the type, x_fft/device/fft_device.mojo)
        _ = m.add_type[XFftShtLease]("_XFftShtLease")
        m.def_function[x_fft_run_binding]("x_fft_run")
        m.def_function[fft_native_api_v1_binding]("fft_native_api_v1")
        m.def_function[entry_numeric_mode]("x_fft_numeric_mode")
        m.def_function[entry_vendor]("x_fft_vendor")
        # The pin's owner inspection needs the finalized type (bindings/admitted_buffer_pin_owner_unpack.mojo); once per import.
        var published = m.finalize()
        register_native_owner_type[AdmittedBufferPin[]](published, admitted_buffer_pin_pins)
        return published
    except e:
        abort(String("failed to create _mojolearn_x_fft: ", e))
