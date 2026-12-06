# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SIGNAL FAMILY'S GPU BINDING (`mojolearn.signal`, lane nf-signal, 2026-12-01; release family signal).

`x_signal_call` is the public functions' door (bindings/signal_door.mojo: UNPACK, the image of the call, PACK);
`signal_native_api_v1` is RUN on this image's column for another image's door (signal/native_entry.mojo, operation 0:
signal/device/sig_device.mojo over the program words the door made: one upload of each operand, one launch over every
line, one download), called with the GIL released. `x_signal_run` runs the same body by name for the build gate
(bindings/build_x_signal.sh) only: no door calls it. The host binding `_mojolearn_x_signal_host` exports the same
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
from bindings.signal_door import x_signal_prepare, x_signal_finish, x_signal_python_error, x_signal_run_elsewhere
from bindings.admitted_input_unpack import register_admitted_buffer_pin, AdmittedBufferPin
from bindings.admitted_buffer_pin_owner_unpack import admitted_buffer_pin_pins
from bindings.native_owner_registry_unpack import register_native_owner_type
from signal.device.sig_device import sig_run_device_words
from signal.native_entry import SIGNAL_NATIVE_API
from bindings.neural_descriptor_pyapi_door import neural_descriptor_capsule


def x_signal_run_binding(words: PythonObject, count: PythonObject) raises -> PythonObject:
    """RUN: the program of `count` Int64 words at address `words`. The build gate's probe (bindings/build_x_signal.sh);
    a door reaches another image through its `signal_native_api_v1` table instead."""
    var addr = Int(py=words)
    var length = Int(py=count)
    with DeviceWorkReleased():
        sig_run_device_words(addr, length)
    return PythonObject(None)


def signal_native_api_v1_binding() raises -> PythonObject:
    """The image's typed table (signal/native_entry.mojo) as a descriptor capsule."""
    var api = SIGNAL_NATIVE_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


def x_signal_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`x_signal_call(op, args, context)`: the public functions' one native call (UNPACK, RUN in this image with the
    GIL released, PACK; another image's typed table when the call's device or mode is that image's)."""
    try:
        var job = x_signal_prepare(PythonObject(from_borrowed=args_ptr))
        if len(job.words) > 0:
            if job.run_here:
                var addr = job.words_addr()
                var length = len(job.words)
                try:
                    with DeviceWorkReleased():
                        sig_run_device_words(addr, length)
                except released_error:
                    # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
                    _ = job
                    raise released_error^
            else:
                x_signal_run_elsewhere(job)
        return x_signal_finish(job^).steal_data()
    except error:
        return x_signal_python_error(error)


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_x_signal.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_x_signal() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_x_signal")
        # The borrowed-buffer pin type the door allocates for a foreign exporter (a NumPy input): attached to the
        # process's one type object when another binding registered it first, added here otherwise
        # (bindings/admitted_input_unpack.mojo `register_admitted_buffer_pin`, once per process either way).
        register_admitted_buffer_pin(m)
        m.def_py_c_function(x_signal_c, "x_signal_call")
        m.def_function[x_signal_run_binding]("x_signal_run")
        m.def_function[signal_native_api_v1_binding]("signal_native_api_v1")
        m.def_function[entry_numeric_mode]("x_signal_numeric_mode")
        m.def_function[entry_vendor]("x_signal_vendor")
        # The pin's owner inspection needs the finalized type (bindings/admitted_buffer_pin_owner_unpack.mojo); once per import.
        var published = m.finalize()
        register_native_owner_type[AdmittedBufferPin[]](published, admitted_buffer_pin_pins)
        return published
    except e:
        abort(String("failed to create _mojolearn_x_signal: ", e))
