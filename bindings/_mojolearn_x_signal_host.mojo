# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPU binding for `_mojolearn_x_signal` (`mojolearn.signal`, lane nf-signal, 2026-12-01; release family signal).
HOST ONLY: no DeviceContext, no kernel launch. The GPU binding's export names and contract: `x_signal_call` is the
same door (bindings/signal_door.mojo), `x_signal_run` runs the host column (signal/host/sig_host.mojo: the same
bodies, split across the host's cores). It routes `_mojolearn_x_signal` on a CPU-only install and serves
device="cpu" beside a GPU set. The sabotage arm (-D MOJOLEARN_HOST_SABOTAGE=1) is signal/host/sig_host.mojo
`X_SIGNAL_HOST_SABOTAGE`.
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python._cpython import GILReleased, PyObjectPtr
from std.python.bindings import PythonModuleBuilder
from checks.kernel_matrix import COLUMN_CPU, TARGET_COLUMN, column_name
from checks.numerics import GLOBAL_NUMERIC_MODE
from bindings.signal_door import x_signal_prepare, x_signal_finish, x_signal_python_error, x_signal_run_elsewhere
from bindings.admitted_input_unpack import register_admitted_buffer_pin, AdmittedBufferPin
from bindings.admitted_buffer_pin_owner_unpack import admitted_buffer_pin_pins
from bindings.native_owner_registry_unpack import register_native_owner_type
from signal.sig_plan import sig_program_read
from signal.host.sig_host import sig_run_host, X_SIGNAL_HOST_SABOTAGE


def x_signal_run_binding(words: PythonObject, count: PythonObject) raises -> PythonObject:
    """RUN on the host column: the program of `count` Int64 words at address `words`."""
    var program = sig_program_read(Int(py=words), Int(py=count))
    with GILReleased(Python()):
        sig_run_host(program)
    return PythonObject(None)


def x_signal_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`x_signal_call(op, args, context)` on the host column (UNPACK, RUN here with the GIL released, PACK; no
    second Python call unless the call's mode is another image's)."""
    try:
        var job = x_signal_prepare(PythonObject(from_borrowed=args_ptr))
        if len(job.words) > 0:
            if job.run_here:
                var program = sig_program_read(job.words_addr(), len(job.words))
                with GILReleased(Python()):
                    sig_run_host(program)
            else:
                x_signal_run_elsewhere(job)
        return x_signal_finish(job^).steal_data()
    except error:
        return x_signal_python_error(error)


def x_signal_host_numeric_mode_binding() raises -> PythonObject:
    return PythonObject(GLOBAL_NUMERIC_MODE)


def x_signal_host_vendor_binding() raises -> PythonObject:
    return PythonObject(String("cpu"))


def x_signal_host_column_binding() raises -> PythonObject:
    comptime assert TARGET_COLUMN == COLUMN_CPU, "x_signal host: pass -D MOJOLEARN_COLUMN_CPU"
    return PythonObject(column_name(TARGET_COLUMN))


def x_signal_host_sabotage_binding() raises -> PythonObject:
    return PythonObject(X_SIGNAL_HOST_SABOTAGE)


def x_signal_numeric_mode_binding() raises -> PythonObject:
    return PythonObject(Int(GLOBAL_NUMERIC_MODE))


def x_signal_vendor_binding() raises -> PythonObject:
    return PythonObject(String("cpu"))


# The module body. Its @export PyInit lives in bindings/entry/entry__mojolearn_x_signal_host.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_x_signal_host() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_x_signal_host")
        m.def_function[x_signal_host_numeric_mode_binding]("x_signal_host_numeric_mode")
        m.def_function[x_signal_host_vendor_binding]("x_signal_host_vendor")
        m.def_function[x_signal_host_column_binding]("x_signal_host_column")
        m.def_function[x_signal_host_sabotage_binding]("x_signal_host_sabotage")
        register_admitted_buffer_pin(m)
        m.def_py_c_function(x_signal_c, "x_signal_call")
        m.def_function[x_signal_run_binding]("x_signal_run")
        m.def_function[x_signal_numeric_mode_binding]("x_signal_numeric_mode")
        m.def_function[x_signal_vendor_binding]("x_signal_vendor")
        var published = m.finalize()
        register_native_owner_type[AdmittedBufferPin[]](published, admitted_buffer_pin_pins)
        return published
    except e:
        abort(String("failed to create _mojolearn_x_signal_host: ", e))
