# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SIGNAL FAMILY'S GPU BINDING (`mojolearn.signal`, lane nf-signal, 2026-12-01; release family signal).

`x_signal_call` is the public functions' door (bindings/signal_door.mojo: UNPACK, the image of the call, PACK);
`x_signal_run` is RUN on this image's column: signal/device/sig_device.mojo over the program words the door made
(one upload of each operand, one launch over every line, one download), the GIL released. The host binding
`_mojolearn_x_signal_host` exports the same names with the host column behind `x_signal_run`.
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python._cpython import GILReleased, PyObjectPtr
from std.python.bindings import PythonModuleBuilder
from checks.vendor import COMPILED_VENDOR
from checks.numerics import GLOBAL_NUMERIC_MODE
from bindings.signal_door import x_signal_prepare, x_signal_finish, x_signal_python_error, x_signal_run_elsewhere
from bindings.admitted_input_unpack import register_admitted_buffer_pin, AdmittedBufferPin
from bindings.admitted_buffer_pin_owner_unpack import admitted_buffer_pin_pins
from bindings.native_owner_registry_unpack import register_native_owner_type
from signal.sig_plan import sig_program_read
from signal.device.sig_device import sig_run_device


def x_signal_run_binding(words: PythonObject, count: PythonObject) raises -> PythonObject:
    """RUN: the program of `count` Int64 words at address `words` (the door's, alive for the call)."""
    var program = sig_program_read(Int(py=words), Int(py=count))
    with GILReleased(Python()):
        sig_run_device(program)
    return PythonObject(None)


def x_signal_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`x_signal_call(op, args, context)`: the public functions' one native call (UNPACK, RUN in this image with the
    GIL released, PACK; no second Python call unless the call's device or mode is another image's)."""
    try:
        var job = x_signal_prepare(PythonObject(from_borrowed=args_ptr))
        if len(job.words) > 0:
            if job.run_here:
                var program = sig_program_read(job.words_addr(), len(job.words))
                with GILReleased(Python()):
                    sig_run_device(program)
            else:
                x_signal_run_elsewhere(job)
        return x_signal_finish(job^).steal_data()
    except error:
        return x_signal_python_error(error)


def x_signal_numeric_mode_binding() raises -> PythonObject:
    return PythonObject(Int(GLOBAL_NUMERIC_MODE))


def x_signal_vendor_binding() raises -> PythonObject:
    return PythonObject(String(COMPILED_VENDOR))


# The module body. Its @export PyInit lives in bindings/entry/entry__mojolearn_x_signal.mojo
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
        m.def_function[x_signal_numeric_mode_binding]("x_signal_numeric_mode")
        m.def_function[x_signal_vendor_binding]("x_signal_vendor")
        # The pin's owner inspection needs the finalized type (bindings/admitted_buffer_pin_owner_unpack.mojo); once per import.
        var published = m.finalize()
        register_native_owner_type[AdmittedBufferPin[]](published, admitted_buffer_pin_pins)
        return published
    except e:
        abort(String("failed to create _mojolearn_x_signal: ", e))
